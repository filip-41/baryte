//! RowGroup statistics and Parquet Page Index (`ColumnIndex` + `OffsetIndex`) pruning.
//!
//! Evaluates [`ScanPredicate`]s against column-chunk statistics and per-page min/max/null bounds,
//! producing exact surviving [`RowRange`] slices so selective scans skip pruned row groups and
//! data pages without reading or decompressing them.

use alloc::string::String;
use alloc::vec::Vec;

use crate::host::ReadAt;
use crate::model::columnar::{
    CmpOp, DynamicFilter, LogicalType, PredicateOp, ScalarValue, ScanPredicate,
    eval_between_is_tautology, eval_stats_may_match,
};

use super::ParquetError;
use super::encoding::decode_be_decimal_i128;
use super::thrift::{
    ColumnIndex, ColumnMetaData, CompactReader, OffsetIndex, PhysicalType, RowGroup, Statistics,
};

/// Half-open row interval `[start, end)` relative to a single Parquet row group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RowRange {
    /// Inclusive starting row index within the row group.
    pub(super) start: u64,
    /// Exclusive ending row index within the row group.
    pub(super) end: u64,
}

impl RowRange {
    /// Returns the number of rows covered by this range.
    #[inline]
    #[must_use]
    pub(super) const fn len(self) -> u64 {
        self.end.saturating_sub(self.start)
    }

    /// Returns `true` if `self.start >= self.end`.
    #[inline]
    #[must_use]
    pub(super) const fn is_empty(self) -> bool {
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
        PhysicalType::Boolean => (bytes.len() == 1).then(|| ScalarValue::Bool(bytes[0] != 0)),
        PhysicalType::Int32 => {
            let raw = i32::from_le_bytes(bytes.try_into().ok()?);
            Some(match col.logical_type {
                LogicalType::Date32 => ScalarValue::Date32(raw),
                LogicalType::Decimal { precision, scale } => ScalarValue::Decimal128 {
                    value: i128::from(raw),
                    precision,
                    scale,
                },
                _ if col.is_uint32 => ScalarValue::Int64(i64::from(raw as u32)),
                _ => ScalarValue::Int32(raw),
            })
        }
        PhysicalType::Int64 => {
            let arr: [u8; 8] = bytes.try_into().ok()?;
            Some(match col.logical_type {
                LogicalType::Timestamp64 { unit, tz_id } => ScalarValue::Timestamp64 {
                    ticks: i64::from_le_bytes(arr),
                    tz_id,
                    unit,
                },
                LogicalType::Decimal { precision, scale } => ScalarValue::Decimal128 {
                    value: i128::from(i64::from_le_bytes(arr)),
                    precision,
                    scale,
                },
                _ if col.is_uint64 => ScalarValue::UInt64(u64::from_le_bytes(arr)),
                _ => ScalarValue::Int64(i64::from_le_bytes(arr)),
            })
        }
        PhysicalType::Float => {
            let v = f32::from_le_bytes(bytes.try_into().ok()?);
            (!v.is_nan()).then(|| ScalarValue::Float64(f64::from(v)))
        }
        PhysicalType::Double => {
            let v = f64::from_le_bytes(bytes.try_into().ok()?);
            (!v.is_nan()).then_some(ScalarValue::Float64(v))
        }
        PhysicalType::ByteArray | PhysicalType::FixedLenByteArray => match col.logical_type {
            LogicalType::Decimal { precision, scale } => Some(ScalarValue::Decimal128 {
                value: decode_be_decimal_i128(bytes).ok()?,
                precision,
                scale,
            }),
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
    col: &ColumnMeta,
    min: Option<&ScalarValue>,
    max: Option<&ScalarValue>,
    null_count: Option<u64>,
    row_count: u64,
) -> bool {
    if row_count == 0 {
        return false;
    }
    match &pred.op {
        PredicateOp::Or(ops) => ops.iter().any(|sub| {
            let sub_pred = ScanPredicate {
                col: pred.col,
                op: sub.clone(),
            };
            eval_optional_stats(&sub_pred, col, min, max, null_count, row_count)
        }),
        PredicateOp::IsNull | PredicateOp::IsNotNull => {
            let Some(nc) = null_count else {
                return true;
            };
            eval_stats_may_match(pred, &ScalarValue::Null, &ScalarValue::Null, nc, row_count)
        }
        op => {
            if null_count.is_some_and(|nc| nc >= row_count) {
                return false;
            }
            // Parquet writers omit `NaN` from Float/Double `min_value`/`max_value`, so any row
            // group or data page with at least one non-null value may still contain `NaN` rows.
            // Guard `!=` (IEEE-754 & SQL: `NaN != x`) and `>`/`>=` (SQL total order: `-inf <
            // finite < +inf < NaN`) against falsely skipping rows containing `NaN`.
            if matches!(
                col.physical_type,
                PhysicalType::Float | PhysicalType::Double
            ) && let PredicateOp::Cmp(CmpOp::Ne | CmpOp::Gt | CmpOp::Ge, target) = op
                && !target.is_null_or_absent()
            {
                return true;
            }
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

fn rg_col_stats<'a>(
    rg: &'a RowGroup,
    file_schema: &'a [ColumnMeta],
    projection: &[usize],
    proj_col: usize,
) -> Option<(&'a ColumnMeta, &'a Statistics)> {
    let &fc = projection.get(proj_col)?;
    let col_meta = file_schema.get(fc)?;
    let stats = rg
        .columns
        .get(fc)?
        .meta_data
        .as_ref()?
        .statistics
        .as_ref()?;
    Some((col_meta, stats))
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
    let Some((col_meta, stats)) = rg_col_stats(rg, file_schema, projection, pred.col) else {
        return false;
    };
    if matches!(
        col_meta.physical_type,
        PhysicalType::Float | PhysicalType::Double
    ) {
        return false;
    }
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
        let Some((col_meta, stats)) = rg_col_stats(rg, file_schema, projection, pred.col) else {
            continue;
        };
        let (min_v, max_v) = extract_min_max(stats, col_meta);
        let null_count = stats.null_count.and_then(|c| u64::try_from(c).ok());
        if !eval_optional_stats(
            pred,
            col_meta,
            min_v.as_ref(),
            max_v.as_ref(),
            null_count,
            rg_rows,
        ) {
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
        || off_idx.page_locations[0].first_row_index != 0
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

        let (min_v, max_v, null_count) = if col_idx.null_pages[p] {
            (None, None, Some(page_rows))
        } else {
            (
                decode_stat_scalar(&col_idx.min_values[p], col),
                decode_stat_scalar(&col_idx.max_values[p], col),
                col_idx
                    .null_counts
                    .as_ref()
                    .and_then(|v| u64::try_from(v[p]).ok()),
            )
        };

        if col_preds.iter().all(|pred| {
            eval_optional_stats(
                pred,
                col,
                min_v.as_ref(),
                max_v.as_ref(),
                null_count,
                page_rows,
            )
        }) {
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

/// Apache Parquet Split Block Bloom Filter (`SBBF`) salt constants (8 lanes × 32 bits).
const PARQUET_SBBF_SALT: [u32; 8] = [
    0x47b6_137b,
    0x4497_4d91,
    0x8824_ad5b,
    0xa2b7_289d,
    0x7054_95c7,
    0x2df1_424b,
    0x9efc_4947,
    0x5c6b_fb31,
];

/// Standard XXH64 (`seed = 0`) defined by the Apache Parquet Bloom Filter specification.
pub(crate) fn parquet_xxh64(input: &[u8]) -> u64 {
    const P1: u64 = 0x9E37_79B1_85EB_CA87;
    const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
    const P3: u64 = 0x1656_67B1_9E37_79F9;
    const P4: u64 = 0x85EB_CA77_C2B2_AE63;
    const P5: u64 = 0x27D4_EB2F_1656_67C5;

    #[inline(always)]
    fn round(acc: u64, lane: u64) -> u64 {
        acc.wrapping_add(lane.wrapping_mul(P2))
            .rotate_left(31)
            .wrapping_mul(P1)
    }

    #[inline(always)]
    fn merge_round(acc: u64, val: u64) -> u64 {
        let v = round(0, val);
        (acc ^ v).wrapping_mul(P1).wrapping_add(P4)
    }

    #[inline(always)]
    fn read_u64_le(s: &[u8], off: usize) -> u64 {
        u64::from_le_bytes(s[off..off + 8].try_into().unwrap())
    }

    let len = input.len();
    let mut pos = 0usize;
    let mut h: u64 = if len >= 32 {
        let mut v1 = P1.wrapping_add(P2);
        let mut v2 = P2;
        let mut v3 = 0u64;
        let mut v4 = 0u64.wrapping_sub(P1);
        while pos + 32 <= len {
            v1 = round(v1, read_u64_le(input, pos));
            v2 = round(v2, read_u64_le(input, pos + 8));
            v3 = round(v3, read_u64_le(input, pos + 16));
            v4 = round(v4, read_u64_le(input, pos + 24));
            pos += 32;
        }
        let mut acc = v1
            .rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18));
        acc = merge_round(acc, v1);
        acc = merge_round(acc, v2);
        acc = merge_round(acc, v3);
        merge_round(acc, v4)
    } else {
        P5
    };

    h = h.wrapping_add(len as u64);
    while pos + 8 <= len {
        let k1 = round(0, read_u64_le(input, pos));
        h = (h ^ k1).rotate_left(27).wrapping_mul(P1).wrapping_add(P4);
        pos += 8;
    }
    if pos + 4 <= len {
        let k1 = u64::from(u32::from_le_bytes(input[pos..pos + 4].try_into().unwrap()));
        h = (h ^ k1.wrapping_mul(P1))
            .rotate_left(23)
            .wrapping_mul(P2)
            .wrapping_add(P3);
        pos += 4;
    }
    while pos < len {
        h = (h ^ u64::from(input[pos]).wrapping_mul(P5))
            .rotate_left(11)
            .wrapping_mul(P1);
        pos += 1;
    }

    h ^= h >> 33;
    h = h.wrapping_mul(P2);
    h ^= h >> 29;
    h = h.wrapping_mul(P3);
    h ^ (h >> 32)
}

#[inline]
fn sbbf_block_contains(block_bytes: &[u8; 32], hash: u64) -> bool {
    let key = hash as u32;
    for (i, &salt) in PARQUET_SBBF_SALT.iter().enumerate() {
        let word = u32::from_le_bytes(block_bytes[i * 4..i * 4 + 4].try_into().unwrap());
        let bit = 1u32 << (key.wrapping_mul(salt) >> 27);
        if (word & bit) == 0 {
            return false;
        }
    }
    true
}

#[inline]
const fn sbbf_block_offset(bitset_offset: u64, num_blocks: u64, hash: u64) -> u64 {
    let block_idx = ((hash >> 32).wrapping_mul(num_blocks)) >> 32;
    bitset_offset + block_idx * 32
}

/// Parses and validates the Parquet Thrift `BloomFilterHeader` (confirming `BLOCK`, `XXHASH`,
/// `UNCOMPRESSED`, power-of-two `numBytes >= 32`, and consistency with `bloom_length` when set),
/// returning `(bitset_offset, num_blocks)`.
fn resolve_sbbf_layout_from_header(
    header_prefix: &[u8],
    bloom_offset: u64,
    bloom_length: Option<i32>,
) -> Option<(u64, u64)> {
    let mut r = CompactReader::new(header_prefix);
    let hdr = r.read_bloom_filter_header().ok()??;
    let header_len = r.position();
    let num_bytes = usize::try_from(hdr.num_bytes).ok()?;
    if let Some(raw_len) = bloom_length {
        let total = usize::try_from(raw_len).ok()?;
        if header_len.checked_add(num_bytes) != Some(total) {
            return None;
        }
    }
    let bitset_offset = bloom_offset.checked_add(header_len as u64)?;
    Some((bitset_offset, (num_bytes / 32) as u64))
}

/// Hashes a [`ScalarValue`] using the exact Apache Parquet physical byte representation for `col`.
/// Returns `None` conservatively for unsupported, ambiguous, cross-type, `NaN`, or `±0.0` scalars.
fn scalar_parquet_bloom_hash(scalar: &ScalarValue, col: &ColumnMeta) -> Option<u64> {
    match col.physical_type {
        PhysicalType::Int32 => match col.logical_type {
            LogicalType::Date32 => match *scalar {
                ScalarValue::Date32(v) => Some(parquet_xxh64(&v.to_le_bytes())),
                _ => None,
            },
            LogicalType::Int32 => match *scalar {
                ScalarValue::Int32(v) => Some(parquet_xxh64(&v.to_le_bytes())),
                ScalarValue::Int64(v) => i32::try_from(v)
                    .ok()
                    .map(|x| parquet_xxh64(&x.to_le_bytes())),
                _ => None,
            },
            LogicalType::Int64 if col.is_uint32 => match *scalar {
                ScalarValue::Int64(v) => u32::try_from(v)
                    .ok()
                    .map(|x| parquet_xxh64(&x.to_le_bytes())),
                ScalarValue::UInt64(v) => u32::try_from(v)
                    .ok()
                    .map(|x| parquet_xxh64(&x.to_le_bytes())),
                _ => None,
            },
            _ => None,
        },
        PhysicalType::Int64 => match col.logical_type {
            LogicalType::Int64 => match *scalar {
                ScalarValue::Int64(v) => Some(parquet_xxh64(&v.to_le_bytes())),
                ScalarValue::Int32(v) => Some(parquet_xxh64(&i64::from(v).to_le_bytes())),
                _ => None,
            },
            LogicalType::UInt64 if col.is_uint64 => match *scalar {
                ScalarValue::UInt64(v) => Some(parquet_xxh64(&v.to_le_bytes())),
                ScalarValue::Int64(v) => u64::try_from(v)
                    .ok()
                    .map(|x| parquet_xxh64(&x.to_le_bytes())),
                _ => None,
            },
            LogicalType::Timestamp64 { unit, .. } => match *scalar {
                ScalarValue::Timestamp64 {
                    ticks, unit: su, ..
                } if su == unit => Some(parquet_xxh64(&ticks.to_le_bytes())),
                _ => None,
            },
            _ => None,
        },
        PhysicalType::Float => match *scalar {
            ScalarValue::Float64(v) if v.is_finite() && v != 0.0 => {
                let f = v as f32;
                (f64::from(f) == v).then(|| parquet_xxh64(&f.to_le_bytes()))
            }
            _ => None,
        },
        PhysicalType::Double => match *scalar {
            ScalarValue::Float64(v) if v.is_finite() && v != 0.0 => {
                Some(parquet_xxh64(&v.to_le_bytes()))
            }
            _ => None,
        },
        PhysicalType::ByteArray => match (&col.logical_type, scalar) {
            (LogicalType::Utf8, ScalarValue::Utf8(s)) => Some(parquet_xxh64(s.as_bytes())),
            (LogicalType::Binary, ScalarValue::Binary(b)) => Some(parquet_xxh64(b.as_slice())),
            _ => None,
        },
        PhysicalType::FixedLenByteArray => match (&col.logical_type, scalar) {
            (LogicalType::Binary, ScalarValue::Binary(b))
                if col.type_length == Some(b.len() as i32) =>
            {
                Some(parquet_xxh64(b.as_slice()))
            }
            _ => None,
        },
        PhysicalType::Boolean | PhysicalType::Int96 => None,
    }
}

enum BloomProbePlan {
    AlwaysFalse,
    Groups(Vec<Vec<u64>>),
}

/// Extracts conjunctive groups of disjunctive SBBF probe hashes from `Eq`/`InList` predicates
/// and Tier-1 `DynamicFilter`s. Returns `None` if `IsNull` is present or no probeable predicate
/// exists.
fn build_bloom_probe_plan(
    col: &ColumnMeta,
    col_preds: &[&ScanPredicate],
    col_dyn_filters: &[&DynamicFilter],
) -> Option<BloomProbePlan> {
    const MAX_INLIST_BLOOM_PROBES: usize = 64;
    if col_preds
        .iter()
        .any(|p| matches!(p.op, PredicateOp::IsNull))
    {
        return None;
    }
    let mut groups: Vec<Vec<u64>> = Vec::new();
    let mut push_op = |op: &PredicateOp| -> bool {
        match op {
            PredicateOp::Cmp(CmpOp::Eq, target) => {
                if target.is_null_or_absent() {
                    return false;
                }
                if let Some(h) = scalar_parquet_bloom_hash(target, col) {
                    groups.push(alloc::vec![h]);
                }
            }
            PredicateOp::InList(list) => {
                if list.is_empty() {
                    return false;
                }
                if list.len() <= MAX_INLIST_BLOOM_PROBES {
                    let mut hashes = Vec::with_capacity(list.len());
                    let mut all_hashable = true;
                    for item in list {
                        if item.is_null_or_absent() {
                            continue;
                        }
                        match scalar_parquet_bloom_hash(item, col) {
                            Some(h) => hashes.push(h),
                            None => {
                                all_hashable = false;
                                break;
                            }
                        }
                    }
                    if all_hashable {
                        if hashes.is_empty() {
                            return false;
                        }
                        groups.push(hashes);
                    }
                }
            }
            PredicateOp::Between {
                lo,
                hi,
                lo_inclusive,
                hi_inclusive,
            } if matches!(col.physical_type, PhysicalType::Int32 | PhysicalType::Int64)
                && matches!(
                    col.logical_type,
                    LogicalType::Int32 | LogicalType::Int64 | LogicalType::Date32
                )
                && !col.is_uint32
                && !col.is_uint64 =>
            {
                let as_i64 = |s: &ScalarValue| match *s {
                    ScalarValue::Int64(v) => Some(v),
                    ScalarValue::Int32(v) => Some(i64::from(v)),
                    ScalarValue::Date32(v) if col.logical_type == LogicalType::Date32 => {
                        Some(i64::from(v))
                    }
                    _ => None,
                };
                if let (Some(lo_raw), Some(hi_raw)) = (as_i64(lo), as_i64(hi)) {
                    let lo_v = if *lo_inclusive {
                        Some(lo_raw)
                    } else {
                        lo_raw.checked_add(1)
                    };
                    let hi_v = if *hi_inclusive {
                        Some(hi_raw)
                    } else {
                        hi_raw.checked_sub(1)
                    };
                    if let (Some(a), Some(b)) = (lo_v, hi_v) {
                        if a > b {
                            return false;
                        }
                        if b.abs_diff(a) < MAX_INLIST_BLOOM_PROBES as u64 {
                            let mut hashes = Vec::with_capacity((b - a + 1) as usize);
                            let mut all_ok = true;
                            for v in a..=b {
                                let sc = match col.logical_type {
                                    LogicalType::Date32 => {
                                        let Ok(d) = i32::try_from(v) else {
                                            all_ok = false;
                                            break;
                                        };
                                        ScalarValue::Date32(d)
                                    }
                                    _ => ScalarValue::Int64(v),
                                };
                                match scalar_parquet_bloom_hash(&sc, col) {
                                    Some(h) => hashes.push(h),
                                    None => {
                                        all_ok = false;
                                        break;
                                    }
                                }
                            }
                            if all_ok && !hashes.is_empty() {
                                groups.push(hashes);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        true
    };

    for pred in col_preds {
        if !push_op(&pred.op) {
            return Some(BloomProbePlan::AlwaysFalse);
        }
    }
    for df in col_dyn_filters {
        if df.is_always_false() {
            return Some(BloomProbePlan::AlwaysFalse);
        }
        for pred in df.to_scan_predicates() {
            if !push_op(&pred.op) {
                return Some(BloomProbePlan::AlwaysFalse);
            }
        }
    }
    (!groups.is_empty()).then_some(BloomProbePlan::Groups(groups))
}

/// Evaluates a column chunk's Parquet SBBF against `col_preds` and `col_dyn_filters` directly on
/// an in-memory file slice. Returns `false` only when the SBBF proves no row can match.
pub(crate) fn column_bloom_may_match_slice(
    file_bytes: &[u8],
    col_md: &ColumnMetaData,
    col: &ColumnMeta,
    col_preds: &[&ScanPredicate],
    col_dyn_filters: &[&DynamicFilter],
) -> bool {
    let Some(raw_off) = col_md.bloom_filter_offset else {
        return true;
    };
    let Ok(bloom_off) = u64::try_from(raw_off) else {
        return true;
    };
    let Some(plan) = build_bloom_probe_plan(col, col_preds, col_dyn_filters) else {
        return true;
    };
    let groups = match plan {
        BloomProbePlan::AlwaysFalse => return false,
        BloomProbePlan::Groups(g) => g,
    };

    let Some(start) = usize::try_from(bloom_off).ok() else {
        return true;
    };
    let Some(prefix) = file_bytes.get(start..start.saturating_add(64).min(file_bytes.len())) else {
        return true;
    };
    let Some((bitset_off, num_blocks)) =
        resolve_sbbf_layout_from_header(prefix, bloom_off, col_md.bloom_filter_length)
    else {
        return true;
    };
    let Some(bitset_end) = bitset_off.checked_add(num_blocks.saturating_mul(32)) else {
        return true;
    };
    if bitset_end > file_bytes.len() as u64 {
        return true;
    }

    for group in &groups {
        let mut group_hit = false;
        for &h in group {
            let off = sbbf_block_offset(bitset_off, num_blocks, h) as usize;
            let Ok(blk) = file_bytes[off..off + 32].try_into() else {
                return true;
            };
            if sbbf_block_contains(&blk, h) {
                group_hit = true;
                break;
            }
        }
        if !group_hit {
            return false;
        }
    }
    true
}

/// Evaluates a column chunk's Parquet SBBF over [`ReadAt`] by validating the tiny Thrift
/// `BloomFilterHeader` before probing individual 32-byte SBBF blocks (zero full-bloom downloads).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn column_bloom_may_match_read_at(
    reader: &dyn ReadAt,
    col_md: &ColumnMetaData,
    col: &ColumnMeta,
    col_preds: &[&ScanPredicate],
    col_dyn_filters: &[&DynamicFilter],
) -> Result<bool, ParquetError> {
    if let Some(full) = reader.as_slice() {
        return Ok(column_bloom_may_match_slice(
            full,
            col_md,
            col,
            col_preds,
            col_dyn_filters,
        ));
    }
    let Some(raw_off) = col_md.bloom_filter_offset else {
        return Ok(true);
    };
    let Ok(bloom_off) = u64::try_from(raw_off) else {
        return Ok(true);
    };
    let Some(plan) = build_bloom_probe_plan(col, col_preds, col_dyn_filters) else {
        return Ok(true);
    };
    let groups = match plan {
        BloomProbePlan::AlwaysFalse => return Ok(false),
        BloomProbePlan::Groups(g) => g,
    };

    let avail = reader.len().saturating_sub(bloom_off).min(64) as usize;
    if avail < 10 {
        return Ok(true);
    }
    let mut hdr_buf = [0u8; 64];
    reader.read_exact_at(bloom_off, &mut hdr_buf[..avail])?;
    let Some((bitset_off, num_blocks)) =
        resolve_sbbf_layout_from_header(&hdr_buf[..avail], bloom_off, col_md.bloom_filter_length)
    else {
        return Ok(true);
    };
    let Some(bitset_end) = bitset_off.checked_add(num_blocks.saturating_mul(32)) else {
        return Ok(true);
    };
    if bitset_end > reader.len() {
        return Ok(true);
    }

    let mut blk = [0u8; 32];
    for group in &groups {
        let mut group_hit = false;
        for &h in group {
            let off = sbbf_block_offset(bitset_off, num_blocks, h);
            reader.read_exact_at(off, &mut blk)?;
            if sbbf_block_contains(&blk, h) {
                group_hit = true;
                break;
            }
        }
        if !group_hit {
            return Ok(false);
        }
    }
    Ok(true)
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
                    bloom_filter_offset: None,
                    bloom_filter_length: None,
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

    #[test]
    fn xxh64_matches_reference_vectors() {
        // Official XXH64(seed = 0) test vectors from xxHash specification.
        assert_eq!(parquet_xxh64(b""), 0xEF46_DB37_51D8_E999);
        assert_eq!(parquet_xxh64(b"a"), 0xD24E_C4F1_A98C_6E5B);
        assert_eq!(parquet_xxh64(b"abc"), 0x44BC_2CF5_AD77_0999);
        assert_eq!(parquet_xxh64(b"hello world"), 0x45AB_6734_B21E_6968);
        let long = b"0123456789abcdef0123456789abcdef0123456789";
        assert_eq!(parquet_xxh64(long), 0xA761_90C3_ACF0_8A1C);
    }

    #[test]
    fn float_double_nan_zone_map_pruning_soundness_rg_and_page_index() {
        for phys in [PhysicalType::Float, PhysicalType::Double] {
            let col = ColumnMeta {
                name: String::from("x"),
                file_col_idx: 0,
                physical_type: phys,
                logical_type: LogicalType::Float64,
                type_length: None,
                max_def_level: 1,
                is_uint32: false,
                is_uint64: false,
            };
            let (min_b, max_b) = match phys {
                PhysicalType::Float => {
                    (1.0f32.to_le_bytes().to_vec(), 5.0f32.to_le_bytes().to_vec())
                }
                PhysicalType::Double => {
                    (1.0f64.to_le_bytes().to_vec(), 5.0f64.to_le_bytes().to_vec())
                }
                _ => unreachable!(),
            };
            let rg_with_finite = RowGroup {
                num_rows: 10,
                columns: vec![ColumnChunk {
                    meta_data: Some(ColumnMetaData {
                        physical_type: phys,
                        codec: CompressionCodec::Uncompressed,
                        total_compressed_size: 80,
                        data_page_offset: 4,
                        dictionary_page_offset: None,
                        statistics: Some(Statistics {
                            min: None,
                            max: None,
                            null_count: Some(0),
                            min_value: Some(min_b.clone()),
                            max_value: Some(max_b.clone()),
                        }),
                        bloom_filter_offset: None,
                        bloom_filter_length: None,
                    }),
                    ..ColumnChunk::default()
                }],
            };

            // Must NOT prune `!=`, `>`, `>=`, `= NaN`, or `IN (99.0, NaN)` because Parquet omits
            // `NaN` from `[min_value, max_value]` (a RG with `[1.0, 5.0]` may still contain `NaN`).
            for op in [
                PredicateOp::Cmp(CmpOp::Ne, ScalarValue::Float64(1.0)),
                PredicateOp::Cmp(CmpOp::Gt, ScalarValue::Float64(5.0)),
                PredicateOp::Cmp(CmpOp::Ge, ScalarValue::Float64(10.0)),
                PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Float64(f64::NAN)),
                PredicateOp::InList(vec![
                    ScalarValue::Float64(99.0),
                    ScalarValue::Float64(f64::NAN),
                ]),
            ] {
                assert!(
                    row_group_may_match(
                        &rg_with_finite,
                        core::slice::from_ref(&col),
                        &[0],
                        &[ScanPredicate {
                            col: 0,
                            op: op.clone()
                        }]
                    ),
                    "phys={phys:?} op={op:?} must not prune RG that may contain NaN"
                );
            }

            // Finite `= 99.0`, `< 0.0`, `BETWEEN 10.0 AND 20.0`, and `IS NULL` (null_count = 0)
            // CAN still safely prune `[1.0, 5.0]` (even with hidden NaN!).
            for op in [
                PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Float64(99.0)),
                PredicateOp::Cmp(CmpOp::Lt, ScalarValue::Float64(0.0)),
                PredicateOp::Between {
                    lo: ScalarValue::Float64(10.0),
                    hi: ScalarValue::Float64(20.0),
                    lo_inclusive: true,
                    hi_inclusive: true,
                },
                PredicateOp::IsNull,
            ] {
                assert!(
                    !row_group_may_match(
                        &rg_with_finite,
                        core::slice::from_ref(&col),
                        &[0],
                        &[ScanPredicate {
                            col: 0,
                            op: op.clone()
                        }]
                    ),
                    "phys={phys:?} op={op:?} should safely prune RG"
                );
            }

            // PageIndex: page 0 has finite [1.0, 5.0] (may have NaN), page 1 is all-NULL (no NaN).
            let ci = ColumnIndex {
                null_pages: vec![false, true],
                min_values: vec![min_b, Vec::new()],
                max_values: vec![max_b, Vec::new()],
                null_counts: Some(vec![0, 5]),
            };
            let oi = OffsetIndex {
                page_locations: vec![
                    PageLocation {
                        offset: 100,
                        compressed_page_size: 40,
                        first_row_index: 0,
                    },
                    PageLocation {
                        offset: 140,
                        compressed_page_size: 20,
                        first_row_index: 5,
                    },
                ],
            };
            let pred_gt = ScanPredicate {
                col: 0,
                op: PredicateOp::Cmp(CmpOp::Gt, ScalarValue::Float64(10.0)),
            };
            let (ranges, total, pruned) =
                prune_column_pages(&ci, &oi, 10, &col, &[&pred_gt]).unwrap();
            assert_eq!(total, 2);
            assert_eq!(
                pruned, 1,
                "all-NULL page 1 pruned, finite page 0 kept for potential NaN"
            );
            assert_eq!(ranges, vec![RowRange { start: 0, end: 5 }]);
        }
    }

    #[test]
    fn sbbf_validates_thrift_header_and_probes_single_32b_block() {
        use crate::host::IoError;
        use core::sync::atomic::{AtomicUsize, Ordering};

        struct CountingReadAt {
            data: Vec<u8>,
            reads: AtomicUsize,
            bytes_read: AtomicUsize,
        }
        impl ReadAt for CountingReadAt {
            fn len(&self) -> u64 {
                self.data.len() as u64
            }
            fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
                let start = usize::try_from(offset).map_err(|_| IoError::UnexpectedEof)?;
                let end = start.checked_add(buf.len()).ok_or(IoError::UnexpectedEof)?;
                buf.copy_from_slice(self.data.get(start..end).ok_or(IoError::UnexpectedEof)?);
                self.reads.fetch_add(1, Ordering::Relaxed);
                self.bytes_read.fetch_add(buf.len(), Ordering::Relaxed);
                Ok(())
            }
        }

        // Build a 16 KiB (512 blocks) Parquet SBBF preceded by a 17-byte Thrift BloomFilterHeader.
        const NUM_BYTES: usize = 16 * 1024;
        const NUM_BLOCKS: u64 = (NUM_BYTES / 32) as u64;
        let mut bitset = vec![0u8; NUM_BYTES];
        let insert_i64 = |bs: &mut [u8], val: i64| {
            let h = parquet_xxh64(&val.to_le_bytes());
            let blk_off = sbbf_block_offset(0, NUM_BLOCKS, h) as usize;
            let key = h as u32;
            for (i, &salt) in PARQUET_SBBF_SALT.iter().enumerate() {
                let mut w = u32::from_le_bytes(
                    bs[blk_off + i * 4..blk_off + i * 4 + 4].try_into().unwrap(),
                );
                w |= 1u32 << (key.wrapping_mul(salt) >> 27);
                bs[blk_off + i * 4..blk_off + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
        };
        for v in [42i64, 1337, -999_999] {
            insert_i64(&mut bitset, v);
        }

        // Standard 17-byte Thrift Compact BloomFilterHeader:
        // field 1 (i32 numBytes = 16384 -> zigzag 32768 = [0x80, 0x80, 0x02]),
        // field 2 (BLOCK), field 3 (XXHASH), field 4 (UNCOMPRESSED), stop.
        let header: [u8; 17] = [
            0x15, 0x80, 0x80, 0x02, // field 1: i32 = 16384
            0x1C, 0x1C, 0x00, 0x00, // field 2: union { 1: struct {} }
            0x1C, 0x1C, 0x00, 0x00, // field 3: union { 1: struct {} }
            0x1C, 0x1C, 0x00, 0x00, // field 4: union { 1: struct {} }
            0x00, // struct stop byte
        ];
        let mut file = vec![0u8; 128]; // prefix padding
        let bloom_off = file.len() as i64;
        file.extend_from_slice(&header);
        let header_len = header.len() as i32;
        file.extend_from_slice(&bitset);
        let bloom_len = header_len + NUM_BYTES as i32;

        let col = i64_col();
        let col_md = ColumnMetaData {
            physical_type: PhysicalType::Int64,
            codec: CompressionCodec::Uncompressed,
            total_compressed_size: 64,
            data_page_offset: 4,
            dictionary_page_offset: None,
            statistics: None,
            bloom_filter_offset: Some(bloom_off),
            bloom_filter_length: Some(bloom_len),
        };
        let reader = CountingReadAt {
            data: file.clone(),
            reads: AtomicUsize::new(0),
            bytes_read: AtomicUsize::new(0),
        };

        // 1. Present key: validates tiny Thrift header + single 32B block (never full 16 KiB!).
        let p_hit = ScanPredicate {
            col: 0,
            op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(1337)),
        };
        assert!(column_bloom_may_match_read_at(&reader, &col_md, &col, &[&p_hit], &[]).unwrap());
        assert_eq!(reader.reads.load(Ordering::Relaxed), 2);
        assert_eq!(reader.bytes_read.load(Ordering::Relaxed), 64 + 32);

        // 2. Absent key: validates header + single 32B block and rejects cleanly.
        reader.reads.store(0, Ordering::Relaxed);
        reader.bytes_read.store(0, Ordering::Relaxed);
        let p_miss = ScanPredicate {
            col: 0,
            op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(99_999_999)),
        };
        assert!(!column_bloom_may_match_read_at(&reader, &col_md, &col, &[&p_miss], &[]).unwrap());
        assert_eq!(reader.reads.load(Ordering::Relaxed), 2);
        assert_eq!(reader.bytes_read.load(Ordering::Relaxed), 64 + 32);

        // 3. Legacy metadata omitting `bloom_filter_length`: validates header + 32B block.
        let mut legacy_md = col_md.clone();
        legacy_md.bloom_filter_length = None;
        reader.reads.store(0, Ordering::Relaxed);
        reader.bytes_read.store(0, Ordering::Relaxed);
        assert!(
            !column_bloom_may_match_read_at(&reader, &legacy_md, &col, &[&p_miss], &[]).unwrap()
        );
        assert_eq!(reader.reads.load(Ordering::Relaxed), 2);
        assert_eq!(reader.bytes_read.load(Ordering::Relaxed), 64 + 32);

        // 4. Unknown bloom header union tag (e.g. non-standard algorithm / hash / compression
        //    with `bloom_filter_length` matching `17 + 16384`): MUST conservatively return `true`!
        for bad_union_byte_idx in [5usize, 9, 13] {
            let mut bad_file = file.clone();
            // Change union field tag 1 (`0x1C`) to unknown field tag 2 (`0x2C`).
            bad_file[bloom_off as usize + bad_union_byte_idx] = 0x2C;
            assert!(
                column_bloom_may_match_slice(&bad_file, &col_md, &col, &[&p_miss], &[]),
                "slice must not prune on unknown bloom union tag at byte {bad_union_byte_idx}"
            );
            let bad_reader = CountingReadAt {
                data: bad_file,
                reads: AtomicUsize::new(0),
                bytes_read: AtomicUsize::new(0),
            };
            assert!(
                column_bloom_may_match_read_at(&bad_reader, &col_md, &col, &[&p_miss], &[])
                    .unwrap(),
                "read_at must not prune on unknown bloom union tag at byte {bad_union_byte_idx}"
            );
            assert_eq!(bad_reader.reads.load(Ordering::Relaxed), 1);
            assert_eq!(bad_reader.bytes_read.load(Ordering::Relaxed), 64);
        }

        // 5. Mismatched `bloom_filter_length` (`header_len + num_bytes != bloom_filter_length`):
        //    MUST conservatively return `true`.
        let mut mismatch_md = col_md.clone();
        mismatch_md.bloom_filter_length = Some(bloom_len + 4);
        assert!(column_bloom_may_match_slice(
            &file,
            &mismatch_md,
            &col,
            &[&p_miss],
            &[]
        ));
    }
}
