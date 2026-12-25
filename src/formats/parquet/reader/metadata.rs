//! Parquet footer parsing, flat schema resolution, Page Index loading, and coalesced `ReadAt`
//! byte-range fetching.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use crate::host::ReadAt;
use crate::model::columnar::{BudgetAccount, LogicalType, TimeUnit, TrackedBuf};

use super::super::ParquetError;
use super::super::prune::{ColumnMeta, RowRange};
use super::super::thrift::{
    ColumnChunk, ColumnIndex, ColumnMetaData, CompactReader, FileMetaData, OffsetIndex,
    ParquetLogicalType, ParquetTimeUnit, PhysicalType, RepetitionType, SchemaElement,
};

/// Single-read tail window size for footer parsing (64 KiB).
const FOOTER_TAIL_BYTES: usize = 65_536;
/// Safety ceiling on Parquet Thrift footer size (64 MiB).
const MAX_FOOTER_BYTES: usize = 64 * 1024 * 1024;
/// Maximum byte gap between adjacent page ranges merged into one coalesced `ReadAt` call (64 KiB).
const COALESCE_GAP_BYTES: u64 = 64 * 1024;

#[derive(Debug)]
pub(super) struct FetchedSpan {
    pub(super) start: u64,
    pub(super) data: TrackedBuf,
}

pub(super) struct MorselBytes<'a> {
    pub(super) full: Option<&'a [u8]>,
    pub(super) spans: &'a [FetchedSpan],
}

impl<'a> MorselBytes<'a> {
    pub(super) fn slice_at(&self, offset: u64, min_len: usize) -> Result<&'a [u8], ParquetError> {
        if let Some(full) = self.full {
            let start = usize::try_from(offset)
                .map_err(|_| ParquetError::Corrupt("file offset overflow"))?;
            let end = start
                .checked_add(min_len)
                .ok_or(ParquetError::Corrupt("file slice overflow"))?;
            if end > full.len() {
                return Err(ParquetError::Corrupt("page slice out of file bounds"));
            }
            return Ok(&full[start..]);
        }
        let idx = self
            .spans
            .partition_point(|s| s.start <= offset)
            .checked_sub(1)
            .ok_or(ParquetError::Corrupt("offset not in fetched spans"))?;
        let span = &self.spans[idx];
        let rel = usize::try_from(offset - span.start)
            .map_err(|_| ParquetError::Corrupt("span relative offset overflow"))?;
        let end = rel
            .checked_add(min_len)
            .ok_or(ParquetError::Corrupt("span slice overflow"))?;
        if end > span.data.len() {
            return Err(ParquetError::Corrupt("page exceeds fetched span"));
        }
        Ok(&span.data.as_slice()[rel..])
    }

    pub(super) fn exact_at(&self, offset: u64, len: usize) -> Result<&'a [u8], ParquetError> {
        let s = self.slice_at(offset, len)?;
        Ok(&s[..len])
    }
}

pub(super) fn read_footer(
    reader: &dyn ReadAt,
    projection: Option<&[usize]>,
    need_stats: bool,
) -> Result<FileMetaData, ParquetError> {
    let file_len = reader.len();
    if file_len < 12 {
        return Err(ParquetError::Corrupt(
            "file shorter than 12-byte Parquet minimum",
        ));
    }

    if let Some(full) = reader.as_slice() {
        if &full[..4] != b"PAR1" || &full[full.len() - 4..] != b"PAR1" {
            return Err(ParquetError::Corrupt("missing PAR1 magic bytes"));
        }
        let footer_len = u32::from_le_bytes([
            full[full.len() - 8],
            full[full.len() - 7],
            full[full.len() - 6],
            full[full.len() - 5],
        ]) as usize;
        if footer_len > MAX_FOOTER_BYTES || footer_len + 12 > full.len() {
            return Err(ParquetError::Corrupt("invalid Parquet footer length"));
        }
        let footer_start = full.len() - 8 - footer_len;
        return CompactReader::new(&full[footer_start..full.len() - 8])
            .read_file_metadata_projected(projection, need_stats);
    }

    // Single 64 KiB tail read via ReadAt.
    let tail_len = file_len.min(FOOTER_TAIL_BYTES as u64) as usize;
    let tail_off = file_len - tail_len as u64;
    let mut tail = Vec::new();
    tail.try_reserve_exact(tail_len)
        .map_err(|_| ParquetError::OutOfMemory)?;
    tail.resize(tail_len, 0);
    reader.read_exact_at(tail_off, &mut tail)?;

    if &tail[tail_len - 4..] != b"PAR1" {
        return Err(ParquetError::Corrupt("missing trailing PAR1 magic"));
    }
    if tail_off == 0 {
        if &tail[..4] != b"PAR1" {
            return Err(ParquetError::Corrupt("missing leading PAR1 magic"));
        }
    } else {
        let mut head = [0u8; 4];
        reader.read_exact_at(0, &mut head)?;
        if &head != b"PAR1" {
            return Err(ParquetError::Corrupt("missing leading PAR1 magic"));
        }
    }

    let footer_len = u32::from_le_bytes([
        tail[tail_len - 8],
        tail[tail_len - 7],
        tail[tail_len - 6],
        tail[tail_len - 5],
    ]) as usize;
    if footer_len > MAX_FOOTER_BYTES || (footer_len as u64) + 12 > file_len {
        return Err(ParquetError::Corrupt("invalid Parquet footer length"));
    }

    if footer_len <= tail_len - 8 {
        let start = tail_len - 8 - footer_len;
        CompactReader::new(&tail[start..tail_len - 8])
            .read_file_metadata_projected(projection, need_stats)
    } else {
        // Footer larger than 65,528 bytes: issue one targeted ReadAt for the full footer.
        let mut full_footer = Vec::new();
        full_footer
            .try_reserve_exact(footer_len)
            .map_err(|_| ParquetError::OutOfMemory)?;
        full_footer.resize(footer_len, 0);
        let footer_off = file_len - 8 - footer_len as u64;
        reader.read_exact_at(footer_off, &mut full_footer)?;
        CompactReader::new(&full_footer).read_file_metadata_projected(projection, need_stats)
    }
}

fn map_logical_type(
    el: &SchemaElement,
    phys: PhysicalType,
) -> Result<(LogicalType, bool, bool), ParquetError> {
    if let Some(lt) = el.logical_type {
        match lt {
            ParquetLogicalType::String | ParquetLogicalType::Json => {
                return Ok((LogicalType::Utf8, false, false));
            }
            ParquetLogicalType::Date => return Ok((LogicalType::Date32, false, false)),
            ParquetLogicalType::Timestamp {
                is_adjusted_to_utc,
                unit,
            } => {
                let u = match unit {
                    ParquetTimeUnit::Millis => TimeUnit::Millisecond,
                    ParquetTimeUnit::Micros => TimeUnit::Microsecond,
                    ParquetTimeUnit::Nanos => TimeUnit::Nanosecond,
                };
                return Ok((
                    LogicalType::Timestamp64 {
                        unit: u,
                        tz_id: u16::from(is_adjusted_to_utc),
                    },
                    false,
                    false,
                ));
            }
            ParquetLogicalType::Decimal { scale, precision } => {
                if !(1..=38).contains(&precision) || !(-128..=127).contains(&scale) {
                    return Err(ParquetError::Corrupt(
                        "invalid Parquet Decimal precision/scale",
                    ));
                }
                return Ok((
                    LogicalType::Decimal {
                        precision: precision as u8,
                        scale: scale as i8,
                    },
                    false,
                    false,
                ));
            }
            ParquetLogicalType::Integer {
                bit_width,
                is_signed,
            } => {
                if is_signed {
                    return if bit_width <= 32 {
                        Ok((LogicalType::Int32, false, false))
                    } else {
                        Ok((LogicalType::Int64, false, false))
                    };
                }
                return match bit_width {
                    8 | 16 => Ok((LogicalType::Int32, false, false)),
                    32 => Ok((LogicalType::Int64, true, false)),
                    64 => Ok((LogicalType::UInt64, false, true)),
                    _ => Err(ParquetError::Corrupt("invalid INTEGER bit_width")),
                };
            }
            ParquetLogicalType::Unknown => return Ok((LogicalType::Null, false, false)),
            ParquetLogicalType::Uuid => return Ok((LogicalType::Binary, false, false)),
            ParquetLogicalType::Other => {}
        }
    }

    // Legacy ConvertedType fallback.
    if let Some(ct) = el.converted_type {
        match ct {
            0 | 4 | 19 => return Ok((LogicalType::Utf8, false, false)), // UTF8 / ENUM / JSON
            5 => {
                let precision = el.precision.unwrap_or(18);
                let scale = el.scale.unwrap_or(0);
                if !(1..=38).contains(&precision) || !(-128..=127).contains(&scale) {
                    return Err(ParquetError::Corrupt("invalid ConvertedType DECIMAL"));
                }
                return Ok((
                    LogicalType::Decimal {
                        precision: precision as u8,
                        scale: scale as i8,
                    },
                    false,
                    false,
                ));
            }
            6 => return Ok((LogicalType::Date32, false, false)),
            9 => {
                return Ok((
                    LogicalType::Timestamp64 {
                        unit: TimeUnit::Millisecond,
                        tz_id: 0,
                    },
                    false,
                    false,
                ));
            }
            10 => {
                return Ok((
                    LogicalType::Timestamp64 {
                        unit: TimeUnit::Microsecond,
                        tz_id: 0,
                    },
                    false,
                    false,
                ));
            }
            11 | 12 | 15 | 16 | 17 => return Ok((LogicalType::Int32, false, false)),
            13 => return Ok((LogicalType::Int64, true, false)),
            14 => return Ok((LogicalType::UInt64, false, true)),
            18 => return Ok((LogicalType::Int64, false, false)),
            _ => {}
        }
    }

    let lt = match phys {
        PhysicalType::Boolean => LogicalType::Bool,
        PhysicalType::Int32 => LogicalType::Int32,
        PhysicalType::Int64 | PhysicalType::Int96 => LogicalType::Int64,
        PhysicalType::Float | PhysicalType::Double => LogicalType::Float64,
        PhysicalType::ByteArray | PhysicalType::FixedLenByteArray => LogicalType::Binary,
    };
    Ok((lt, false, false))
}

pub(super) fn extract_flat_schema(
    schema: &[SchemaElement],
) -> Result<(Vec<ColumnMeta>, Vec<u8>), ParquetError> {
    if schema.is_empty() {
        return Err(ParquetError::Corrupt("empty Parquet schema"));
    }
    let root_children = usize::try_from(schema[0].num_children.unwrap_or(0))
        .map_err(|_| ParquetError::Corrupt("negative root num_children"))?;
    let mut stack: Vec<(usize, u8, u8)> = vec![(root_children, 0, 0)];
    let mut cols = Vec::new();
    let mut max_reps = Vec::new();
    let mut idx = 1usize;

    while let Some((rem, parent_def, parent_rep)) = stack.last_mut() {
        if *rem == 0 {
            stack.pop();
            continue;
        }
        *rem -= 1;
        let el = schema
            .get(idx)
            .ok_or(ParquetError::Corrupt("truncated Parquet schema tree"))?;
        idx += 1;
        let rep = el.repetition_type.unwrap_or(RepetitionType::Optional);
        let def_lvl = parent_def.saturating_add(u8::from(rep != RepetitionType::Required));
        let rep_lvl = parent_rep.saturating_add(u8::from(rep == RepetitionType::Repeated));
        let n_children = el.num_children.unwrap_or(0);
        if n_children > 0 {
            stack.push((n_children as usize, def_lvl, rep_lvl));
        } else {
            let phys = el.physical_type.ok_or(ParquetError::Corrupt(
                "leaf SchemaElement missing physical type",
            ))?;
            let (logical_type, is_uint32, is_uint64) = map_logical_type(el, phys)?;
            let file_col_idx = cols.len();
            cols.push(ColumnMeta {
                name: el.name.clone(),
                file_col_idx,
                physical_type: phys,
                logical_type,
                type_length: el.type_length,
                max_def_level: def_lvl,
                is_uint32,
                is_uint64,
            });
            max_reps.push(rep_lvl);
        }
    }
    Ok((cols, max_reps))
}

fn read_exact_vec(reader: &dyn ReadAt, offset: u64, len: usize) -> Result<Vec<u8>, ParquetError> {
    if len > MAX_FOOTER_BYTES {
        return Err(ParquetError::OutOfMemory);
    }
    let mut buf = Vec::new();
    buf.try_reserve_exact(len)
        .map_err(|_| ParquetError::OutOfMemory)?;
    buf.resize(len, 0);
    reader.read_exact_at(offset, &mut buf)?;
    Ok(buf)
}

fn read_thrift_at<T>(
    reader: &dyn ReadAt,
    offset: i64,
    len: i32,
    parse: impl FnOnce(&[u8]) -> Result<T, ParquetError>,
) -> Result<Option<T>, ParquetError> {
    if offset <= 0 || len <= 0 {
        return Ok(None);
    }
    let (off_u64, len_usize) = (offset as u64, len as usize);
    if let Some(full) = reader.as_slice() {
        let start =
            usize::try_from(off_u64).map_err(|_| ParquetError::Corrupt("index offset overflow"))?;
        let end = start
            .checked_add(len_usize)
            .ok_or(ParquetError::Corrupt("index range overflow"))?;
        let slice = full
            .get(start..end)
            .ok_or(ParquetError::Corrupt("index slice out of bounds"))?;
        return parse(slice).map(Some);
    }
    let buf = read_exact_vec(reader, off_u64, len_usize)?;
    parse(&buf).map(Some)
}

pub(super) fn load_offset_index(
    reader: &dyn ReadAt,
    chunk: &ColumnChunk,
) -> Result<Option<OffsetIndex>, ParquetError> {
    let (Some(off), Some(len)) = (chunk.offset_index_offset, chunk.offset_index_length) else {
        return Ok(None);
    };
    read_thrift_at(reader, off, len, |b| {
        CompactReader::new(b).read_offset_index()
    })
}

pub(super) fn load_page_indexes(
    reader: &dyn ReadAt,
    chunk: &ColumnChunk,
) -> Result<Option<(ColumnIndex, OffsetIndex)>, ParquetError> {
    let (Some(ci_off), Some(ci_len)) = (chunk.column_index_offset, chunk.column_index_length)
    else {
        return Ok(None);
    };
    let Some(oi) = load_offset_index(reader, chunk)? else {
        return Ok(None);
    };
    let Some(ci) = read_thrift_at(reader, ci_off, ci_len, |b| {
        CompactReader::new(b).read_column_index()
    })?
    else {
        return Ok(None);
    };
    Ok(Some((ci, oi)))
}

pub(super) fn column_chunk_bounds(meta: &ColumnMetaData) -> Result<(u64, u64), ParquetError> {
    let data_off = u64::try_from(meta.data_page_offset)
        .map_err(|_| ParquetError::Corrupt("negative data_page_offset"))?;
    let start = match meta.dictionary_page_offset {
        Some(d) if d > 0 && (d as u64) < data_off => d as u64,
        _ => data_off,
    };
    let sz = u64::try_from(meta.total_compressed_size)
        .map_err(|_| ParquetError::Corrupt("negative total_compressed_size"))?;
    let end = start
        .checked_add(sz)
        .ok_or(ParquetError::Corrupt("column chunk end overflow"))?;
    Ok((start, end))
}

pub(super) fn ranges_overlap(ranges: &[RowRange], start: u64, end: u64) -> bool {
    ranges.iter().any(|r| r.start < end && start < r.end)
}

pub(super) fn fetch_coalesced_ranges(
    reader: &dyn ReadAt,
    ranges: &mut [(u64, u64)],
    max_page_bytes: usize,
    budget: &Option<Arc<dyn BudgetAccount>>,
) -> Result<Vec<FetchedSpan>, ParquetError> {
    if ranges.is_empty() {
        return Ok(Vec::new());
    }
    let file_len = reader.len();
    for &(_, e) in ranges.iter() {
        if e > file_len {
            return Err(ParquetError::Corrupt(
                "coalesced fetch range exceeds file length",
            ));
        }
    }
    let max_span = max_page_bytes.max(16 * 1024 * 1024) as u64;

    ranges.sort_unstable_by_key(|&(s, e)| (s, e));
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for &(s, e) in ranges.iter() {
        if s >= e {
            continue;
        }
        if let Some(last) = merged.last_mut()
            && s <= last.1.saturating_add(COALESCE_GAP_BYTES)
            && e.max(last.1).saturating_sub(last.0) <= max_span
        {
            last.1 = last.1.max(e);
        } else {
            merged.push((s, e));
        }
    }

    let mut spans = Vec::with_capacity(merged.len());
    for (s, e) in merged {
        let span_u64 = e - s;
        if span_u64 > max_span {
            return Err(ParquetError::OutOfMemory);
        }
        let len = usize::try_from(span_u64).map_err(|_| ParquetError::OutOfMemory)?;
        if let Some(acct) = budget
            && !acct.try_reserve(len)
        {
            return Err(ParquetError::OutOfMemory);
        }
        let mut data = Vec::new();
        if data.try_reserve_exact(len).is_err() {
            if let Some(acct) = budget {
                acct.release(len);
            }
            return Err(ParquetError::OutOfMemory);
        }
        data.resize(len, 0);
        if let Err(err) = reader.read_exact_at(s, &mut data) {
            if let Some(acct) = budget {
                acct.release(len);
            }
            return Err(err.into());
        }
        let tracked = match budget {
            Some(acct) => TrackedBuf::with_budget(data, len, Arc::clone(acct)),
            None => TrackedBuf::new(data),
        };
        spans.push(FetchedSpan {
            start: s,
            data: tracked,
        });
    }
    Ok(spans)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::OwnedReadAt;

    #[test]
    fn coalesced_fetch_rejects_range_past_file_end() {
        let reader = OwnedReadAt::from_vec(vec![0u8; 64]);
        let mut ranges = vec![(0u64, 128u64)];
        let err = fetch_coalesced_ranges(&reader, &mut ranges, 1024 * 1024, &None).unwrap_err();
        assert!(matches!(err, ParquetError::Corrupt(_)));
    }
}
