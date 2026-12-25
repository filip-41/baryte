//! RowGroup statistics and Parquet Page Index (`ColumnIndex` + `OffsetIndex`) pruning.
//!
//! Evaluates [`ScanPredicate`]s against column-chunk statistics and per-page min/max/null bounds,
//! producing exact surviving [`RowRange`] slices so selective scans skip pruned row groups and
//! data pages without reading or decompressing them.

use alloc::string::String;
use alloc::vec::Vec;

use crate::model::columnar::{
    LogicalType, PredicateOp, ScalarValue, ScanPredicate, eval_between_is_tautology,
    eval_stats_may_match,
};

use super::encoding::decode_be_decimal_i128;
use super::thrift::{ColumnIndex, OffsetIndex, PhysicalType, RowGroup, Statistics};

/// Half-open row interval `[start, end)` relative to a single Parquet row group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowRange {
    /// Inclusive starting row index within the row group.
    pub start: u64,
    /// Exclusive ending row index within the row group.
    pub end: u64,
}

impl RowRange {
    /// Returns the number of rows covered by this range.
    #[inline]
    #[must_use]
    pub const fn len(self) -> u64 {
        self.end.saturating_sub(self.start)
    }

    /// Returns `true` if `self.start >= self.end`.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.start >= self.end
    }
}

/// Resolved leaf column metadata extracted from a Parquet file's schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnMeta {
    /// Column name from `SchemaElement::name`.
    pub name: String,
    /// Zero-based leaf column index in `RowGroup::columns`.
    pub file_col_idx: usize,
    /// Underlying Parquet physical storage type.
    pub physical_type: PhysicalType,
    /// Mapped stury columnar [`LogicalType`].
    pub logical_type: LogicalType,
    /// Fixed byte length for `FIXED_LEN_BYTE_ARRAY` columns.
    pub type_length: Option<i32>,
    /// Maximum definition level (`0` = required, `1` = optional).
    pub max_def_level: u8,
    /// True when an `INT32` physical column carries `UINT_32` logical metadata.
    pub(crate) is_uint32: bool,
    /// True when an `INT64` physical column carries `UINT_64` logical metadata.
    pub(crate) is_uint64: bool,
}

/// Decoded column-chunk statistics for a single projected column inside a row group.
#[derive(Debug, Clone, PartialEq)]
pub struct RowGroupColumnStats {
    /// Minimum column value decoded from statistics, if present and sound.
    pub min: Option<ScalarValue>,
    /// Maximum column value decoded from statistics, if present and sound.
    pub max: Option<ScalarValue>,
    /// Null count declared in column-chunk statistics, if present.
    pub null_count: Option<u64>,
    /// Total number of rows in the row group.
    pub row_count: u64,
}

/// Decodes raw Parquet statistics min/max bytes into a [`ScalarValue`].
pub(crate) fn decode_stat_scalar(bytes: &[u8], col: &ColumnMeta) -> Option<ScalarValue> {
    match col.physical_type {
        PhysicalType::Boolean => {
            if bytes.len() == 1 {
                Some(ScalarValue::Bool(bytes[0] != 0))
            } else {
                None
            }
        }
        PhysicalType::Int32 => {
            if bytes.len() != 4 {
                return None;
            }
            let raw = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            if matches!(col.logical_type, LogicalType::Date32) {
                Some(ScalarValue::Date32(raw))
            } else if col.is_uint32 {
                Some(ScalarValue::Int64(i64::from(raw as u32)))
            } else {
                Some(ScalarValue::Int32(raw))
            }
        }
        PhysicalType::Int64 => {
            if bytes.len() != 8 {
                return None;
            }
            let arr = [
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ];
            if let LogicalType::Timestamp64 { unit, tz_id } = col.logical_type {
                Some(ScalarValue::Timestamp64 {
                    ticks: i64::from_le_bytes(arr),
                    tz_id,
                    unit,
                })
            } else if col.is_uint64 {
                Some(ScalarValue::UInt64(u64::from_le_bytes(arr)))
            } else {
                Some(ScalarValue::Int64(i64::from_le_bytes(arr)))
            }
        }
        PhysicalType::Float => {
            if bytes.len() != 4 {
                return None;
            }
            let v = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            if v.is_nan() {
                None
            } else {
                Some(ScalarValue::Float64(f64::from(v)))
            }
        }
        PhysicalType::Double => {
            if bytes.len() != 8 {
                return None;
            }
            let v = f64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            if v.is_nan() {
                None
            } else {
                Some(ScalarValue::Float64(v))
            }
        }
        PhysicalType::ByteArray => {
            if matches!(col.logical_type, LogicalType::Utf8) {
                core::str::from_utf8(bytes)
                    .ok()
                    .map(|s| ScalarValue::Utf8(String::from(s)))
            } else {
                Some(ScalarValue::Binary(bytes.to_vec()))
            }
        }
        PhysicalType::FixedLenByteArray => match col.logical_type {
            LogicalType::Decimal { precision, .. } => {
                let v = decode_be_decimal_i128(bytes).ok()?;
                if precision <= 9 {
                    i32::try_from(v).ok().map(ScalarValue::Int32)
                } else if precision <= 18 {
                    i64::try_from(v).ok().map(ScalarValue::Int64)
                } else {
                    Some(ScalarValue::Int128(v))
                }
            }
            LogicalType::Utf8 => core::str::from_utf8(bytes)
                .ok()
                .map(|s| ScalarValue::Utf8(String::from(s))),
            _ => Some(ScalarValue::Binary(bytes.to_vec())),
        },
        PhysicalType::Int96 => None,
    }
}

/// Evaluates whether a single `(min, max, null_count)` statistics block may satisfy `pred`.
fn eval_optional_stats(
    pred: &ScanPredicate,
    min: Option<&ScalarValue>,
    max: Option<&ScalarValue>,
    null_count: Option<u64>,
    row_count: u64,
) -> bool {
    if row_count == 0 {
        return false;
    }
    match pred.op {
        PredicateOp::IsNull | PredicateOp::IsNotNull => {
            let Some(nc) = null_count else {
                return true;
            };
            eval_stats_may_match(pred, &ScalarValue::Null, &ScalarValue::Null, nc, row_count)
        }
        _ => {
            let nc = null_count.unwrap_or(0);
            let min_v = min.unwrap_or(&ScalarValue::Null);
            let max_v = max.unwrap_or(&ScalarValue::Null);
            eval_stats_may_match(pred, min_v, max_v, nc, row_count)
        }
    }
}

fn legacy_min_max_is_sound(col: &ColumnMeta) -> bool {
    match col.physical_type {
        PhysicalType::Boolean
        | PhysicalType::Int32
        | PhysicalType::Int64
        | PhysicalType::Float
        | PhysicalType::Double => !col.is_uint32 && !col.is_uint64,
        // Never trust deprecated `Statistics.min`/`max` for `BYTE_ARRAY` or `FIXED_LEN_BYTE_ARRAY`:
        // older writers computed them with signed-byte ordering, which can place valid non-ASCII
        // values outside an ASCII `[min, max]` interval. Only `min_value`/`max_value` are sound.
        PhysicalType::ByteArray | PhysicalType::FixedLenByteArray | PhysicalType::Int96 => false,
    }
}

pub(crate) fn extract_min_max(
    stats: &Statistics,
    col: &ColumnMeta,
) -> (Option<ScalarValue>, Option<ScalarValue>) {
    if let (Some(lo), Some(hi)) = (&stats.min_value, &stats.max_value) {
        return (decode_stat_scalar(lo, col), decode_stat_scalar(hi, col));
    }
    if let (Some(lo), Some(hi)) = (&stats.min, &stats.max)
        && legacy_min_max_is_sound(col)
    {
        return (decode_stat_scalar(lo, col), decode_stat_scalar(hi, col));
    }
    (None, None)
}

/// Returns `true` when RowGroup statistics prove a `Between` predicate is tautologically TRUE
/// for every row in `rg` (`null_count == 0`, `[rg_min, rg_max]` fully inside `[lo, hi]`).
pub(crate) fn row_group_between_is_tautology(
    rg: &RowGroup,
    file_schema: &[ColumnMeta],
    projection: &[usize],
    pred: &ScanPredicate,
) -> bool {
    if rg.num_rows <= 0 || !matches!(pred.op, PredicateOp::Between { .. }) {
        return false;
    }
    let Some(&file_col) = projection.get(pred.col) else {
        return false;
    };
    let Some(col_meta) = file_schema.get(file_col) else {
        return false;
    };
    if matches!(
        col_meta.physical_type,
        PhysicalType::Float | PhysicalType::Double
    ) {
        return false;
    }
    let Some(meta) = rg.columns.get(file_col).and_then(|c| c.meta_data.as_ref()) else {
        return false;
    };
    let Some(stats) = &meta.statistics else {
        return false;
    };
    let Some(nc) = stats.null_count.and_then(|c| u64::try_from(c).ok()) else {
        return false;
    };
    let (Some(min_v), Some(max_v)) = extract_min_max(stats, col_meta) else {
        return false;
    };
    eval_between_is_tautology(pred, &min_v, &max_v, nc, rg.num_rows as u64)
}

/// Evaluates all pushed [`ScanPredicate`]s against a [`RowGroup`]'s column statistics.
///
/// Returns `false` only when the statistics prove no row in `rg` can match every predicate.
pub(crate) fn row_group_may_match(
    rg: &RowGroup,
    file_schema: &[ColumnMeta],
    projection: &[usize],
    predicates: &[ScanPredicate],
) -> bool {
    if rg.num_rows <= 0 {
        return false;
    }
    let rg_rows = rg.num_rows as u64;
    for pred in predicates {
        let Some(&file_col) = projection.get(pred.col) else {
            continue;
        };
        let Some(col_meta) = file_schema.get(file_col) else {
            continue;
        };
        let Some(chunk) = rg.columns.get(file_col) else {
            continue;
        };
        let Some(meta) = &chunk.meta_data else {
            continue;
        };
        let Some(stats) = &meta.statistics else {
            continue;
        };
        let (min_v, max_v) = extract_min_max(stats, col_meta);
        let null_count = stats.null_count.and_then(|c| u64::try_from(c).ok());
        if !eval_optional_stats(pred, min_v.as_ref(), max_v.as_ref(), null_count, rg_rows) {
            return false;
        }
    }
    true
}

/// Evaluates `col_preds` against a column's `ColumnIndex` + `OffsetIndex`, returning
/// `(surviving_ranges, total_pages, pruned_pages)`.
///
/// Returns `None` if the index lengths are inconsistent (caller conservatively scans the full RG).
pub(crate) fn prune_column_pages(
    col_idx: &ColumnIndex,
    off_idx: &OffsetIndex,
    rg_num_rows: u64,
    col: &ColumnMeta,
    col_preds: &[&ScanPredicate],
) -> Option<(Vec<RowRange>, u64, u64)> {
    let n_pages = off_idx.page_locations.len();
    if n_pages == 0
        || col_idx.null_pages.len() != n_pages
        || col_idx.min_values.len() != n_pages
        || col_idx.max_values.len() != n_pages
    {
        return None;
    }
    if let Some(nc) = &col_idx.null_counts
        && nc.len() != n_pages
    {
        return None;
    }

    let mut surviving = Vec::new();
    let mut pruned = 0u64;
    for p in 0..n_pages {
        let start = u64::try_from(off_idx.page_locations[p].first_row_index).ok()?;
        let end = if p + 1 < n_pages {
            u64::try_from(off_idx.page_locations[p + 1].first_row_index).ok()?
        } else {
            rg_num_rows
        };
        if end < start || end > rg_num_rows {
            return None;
        }
        let page_rows = end - start;
        if page_rows == 0 {
            pruned += 1;
            continue;
        }

        let is_null_page = col_idx.null_pages[p];
        let (min_v, max_v, null_count) = if is_null_page {
            (None, None, Some(page_rows))
        } else {
            let min_v = decode_stat_scalar(&col_idx.min_values[p], col);
            let max_v = decode_stat_scalar(&col_idx.max_values[p], col);
            let nc = col_idx
                .null_counts
                .as_ref()
                .and_then(|v| u64::try_from(v[p]).ok());
            (min_v, max_v, nc)
        };

        let mut keep = true;
        for pred in col_preds {
            if !eval_optional_stats(pred, min_v.as_ref(), max_v.as_ref(), null_count, page_rows) {
                keep = false;
                break;
            }
        }
        if keep {
            surviving.push(RowRange { start, end });
        } else {
            pruned += 1;
        }
    }
    coalesce_row_ranges(&mut surviving);
    Some((surviving, n_pages as u64, pruned))
}

/// Coalesces adjacent or overlapping sorted [`RowRange`]s in place.
pub(crate) fn coalesce_row_ranges(ranges: &mut Vec<RowRange>) {
    if ranges.len() <= 1 {
        ranges.retain(|r| !r.is_empty());
        return;
    }
    ranges.sort_unstable_by_key(|r| (r.start, r.end));
    let mut write = 0usize;
    for read in 0..ranges.len() {
        let cur = ranges[read];
        if cur.is_empty() {
            continue;
        }
        if write > 0 && cur.start <= ranges[write - 1].end {
            ranges[write - 1].end = ranges[write - 1].end.max(cur.end);
        } else {
            ranges[write] = cur;
            write += 1;
        }
    }
    ranges.truncate(write);
}

/// Intersects two sorted, disjoint slices of [`RowRange`]s in linear time.
pub(crate) fn intersect_row_ranges(a: &[RowRange], b: &[RowRange]) -> Vec<RowRange> {
    let mut out = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let start = a[i].start.max(b[j].start);
        let end = a[i].end.min(b[j].end);
        if start < end {
            out.push(RowRange { start, end });
        }
        if a[i].end < b[j].end {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}

/// Splits surviving row ranges into balanced sub-morsel range lists of at most `max_rows` rows
/// each so large row groups saturate multi-core executors.
pub(crate) fn split_row_ranges(ranges: &[RowRange], max_rows: u64) -> Vec<Vec<RowRange>> {
    if ranges.is_empty() || max_rows == 0 {
        return Vec::new();
    }
    let mut morsels = Vec::new();
    let mut cur = Vec::new();
    let mut cur_rows = 0u64;
    for &r in ranges {
        let mut pos = r.start;
        while pos < r.end {
            let room = max_rows - cur_rows;
            let take = (r.end - pos).min(room);
            cur.push(RowRange {
                start: pos,
                end: pos + take,
            });
            pos += take;
            cur_rows += take;
            if cur_rows >= max_rows {
                morsels.push(core::mem::take(&mut cur));
                cur_rows = 0;
            }
        }
    }
    if !cur.is_empty() {
        morsels.push(cur);
    }
    morsels
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::parquet::thrift::{
        ColumnChunk, ColumnMetaData, CompressionCodec, PageLocation,
    };
    use crate::model::columnar::CmpOp;
    use alloc::vec;

    fn i64_col() -> ColumnMeta {
        ColumnMeta {
            name: String::from("ts"),
            file_col_idx: 0,
            physical_type: PhysicalType::Int64,
            logical_type: LogicalType::Int64,
            type_length: None,
            max_def_level: 1,
            is_uint32: false,
            is_uint64: false,
        }
    }

    #[test]
    fn page_index_between_pruning_skips_over_90_percent() {
        let col = i64_col();
        let n_pages = 100usize;
        let rows_per_page = 1000i64;
        let mut locations = Vec::with_capacity(n_pages);
        let mut null_pages = Vec::with_capacity(n_pages);
        let mut min_values = Vec::with_capacity(n_pages);
        let mut max_values = Vec::with_capacity(n_pages);
        let mut null_counts = Vec::with_capacity(n_pages);

        for p in 0..n_pages {
            let first = p as i64 * rows_per_page;
            locations.push(PageLocation {
                offset: 1000 + p as i64 * 4096,
                compressed_page_size: 4096,
                first_row_index: first,
            });
            null_pages.push(false);
            min_values.push(first.to_le_bytes().to_vec());
            max_values.push((first + rows_per_page - 1).to_le_bytes().to_vec());
            null_counts.push(0);
        }

        let col_idx = ColumnIndex {
            null_pages,
            min_values,
            max_values,
            null_counts: Some(null_counts),
        };
        let off_idx = OffsetIndex {
            page_locations: locations,
        };

        // Selective Between covering only pages 42..=44 (3% of pages).
        let pred = ScanPredicate {
            col: 0,
            op: PredicateOp::Between {
                lo: ScalarValue::Int64(42_500),
                hi: ScalarValue::Int64(44_100),
                lo_inclusive: true,
                hi_inclusive: true,
            },
        };
        let (ranges, total, pruned) =
            prune_column_pages(&col_idx, &off_idx, 100_000, &col, &[&pred]).unwrap();
        assert_eq!(total, 100);
        assert_eq!(pruned, 97);
        assert_eq!(
            ranges,
            vec![RowRange {
                start: 42_000,
                end: 45_000
            }]
        );

        // IsNull predicate skips all pages since null_counts == 0 everywhere.
        let null_pred = ScanPredicate {
            col: 0,
            op: PredicateOp::IsNull,
        };
        let (ranges2, _, pruned2) =
            prune_column_pages(&col_idx, &off_idx, 100_000, &col, &[&null_pred]).unwrap();
        assert!(ranges2.is_empty());
        assert_eq!(pruned2, 100);
    }

    #[test]
    fn intersect_and_split_row_ranges() {
        let a = vec![
            RowRange { start: 0, end: 100 },
            RowRange {
                start: 200,
                end: 500,
            },
        ];
        let b = vec![
            RowRange {
                start: 50,
                end: 250,
            },
            RowRange {
                start: 400,
                end: 600,
            },
        ];
        let inter = intersect_row_ranges(&a, &b);
        assert_eq!(
            inter,
            vec![
                RowRange {
                    start: 50,
                    end: 100
                },
                RowRange {
                    start: 200,
                    end: 250
                },
                RowRange {
                    start: 400,
                    end: 500
                },
            ]
        );
        let split = split_row_ranges(&inter, 80);
        assert_eq!(split.len(), 3);
        let total: u64 = split.iter().flat_map(|m| m.iter()).map(|r| r.len()).sum();
        assert_eq!(total, 200);

        let eq = ScanPredicate {
            col: 0,
            op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(5)),
        };
        assert_eq!(eq.col, 0);
    }

    #[test]
    fn legacy_byte_array_stats_never_prune_non_ascii() {
        // Legacy writers comparing signed bytes over ["a", "bé", "bz"] can record min="a", max="bz"
        // (since 0xC3 in "bé" is negative as i8). `WHERE col = 'bé'` must NOT be pruned.
        let col = ColumnMeta {
            name: String::from("s"),
            file_col_idx: 0,
            physical_type: PhysicalType::ByteArray,
            logical_type: LogicalType::Utf8,
            type_length: None,
            max_def_level: 1,
            is_uint32: false,
            is_uint64: false,
        };
        let rg = RowGroup {
            num_rows: 3,
            columns: vec![ColumnChunk {
                meta_data: Some(ColumnMetaData {
                    physical_type: PhysicalType::ByteArray,
                    codec: CompressionCodec::Uncompressed,
                    total_compressed_size: 16,
                    data_page_offset: 4,
                    dictionary_page_offset: None,
                    statistics: Some(Statistics {
                        min: Some(b"a".to_vec()),
                        max: Some(b"bz".to_vec()),
                        null_count: Some(0),
                        min_value: None,
                        max_value: None,
                    }),
                }),
                ..ColumnChunk::default()
            }],
        };
        let pred = ScanPredicate {
            col: 0,
            op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Utf8(String::from("bé"))),
        };
        assert!(row_group_may_match(&rg, &[col], &[0], &[pred]));
    }
}
