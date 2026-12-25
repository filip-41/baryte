//! Binary spill-run serialization and bounded-memory k-way external sort-merge aggregation.

use alloc::collections::BinaryHeap;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::{Ordering, Reverse};
use core::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use crate::host::{SpillHandle, SpillIo};
use crate::model::columnar::hash::f64_to_sortable_u64;
use crate::model::columnar::{
    BATCH_SIZE, BufferBacking, LogicalType, OwnedBatch, ScalarValue, ValidityBitmap, VectorBatch,
};

use super::super::EngineError;
use super::super::sort::{push_default_slot, push_scalar_into_col_data};
use super::state::AggValueState;

// ============================================================================
// Partial Records + Binary Serialization + Spill Runs + K-Way External Merge
// ============================================================================

#[derive(Debug, Clone)]
pub(super) struct PartialRecord {
    pub(super) hash: u64,
    pub(super) keys: Vec<ScalarValue>,
    pub(super) states: Vec<AggValueState>,
}

impl PartialRecord {
    pub(super) fn estimated_bytes(&self) -> usize {
        let key_b: usize = self.keys.iter().map(scalar_bytes).sum();
        let st_b: usize = self.states.iter().map(agg_state_bytes).sum();
        32 + key_b + st_b
    }
}

fn scalar_bytes(s: &ScalarValue) -> usize {
    match s {
        ScalarValue::Utf8(v) => 24 + v.len(),
        ScalarValue::Binary(v) => 24 + v.len(),
        _ => 24,
    }
}

fn agg_state_bytes(s: &AggValueState) -> usize {
    match s {
        AggValueState::MinBytes(Some(b)) | AggValueState::MaxBytes(Some(b)) => 24 + b.len(),
        _ => 24,
    }
}

fn cmp_canonical_scalar(a: &ScalarValue, b: &ScalarValue) -> Ordering {
    match (a, b) {
        (ScalarValue::Null, ScalarValue::Null) => Ordering::Equal,
        (ScalarValue::Null, _) => Ordering::Less,
        (_, ScalarValue::Null) => Ordering::Greater,
        (ScalarValue::Bool(x), ScalarValue::Bool(y)) => x.cmp(y),
        (ScalarValue::Int32(x), ScalarValue::Int32(y)) => x.cmp(y),
        (ScalarValue::Int64(x), ScalarValue::Int64(y)) => x.cmp(y),
        (ScalarValue::Int128(x), ScalarValue::Int128(y)) => x.cmp(y),
        (ScalarValue::Float64(x), ScalarValue::Float64(y)) => {
            f64_to_sortable_u64(*x).cmp(&f64_to_sortable_u64(*y))
        }
        (ScalarValue::Utf8(x), ScalarValue::Utf8(y)) => x.as_bytes().cmp(y.as_bytes()),
        (ScalarValue::Binary(x), ScalarValue::Binary(y)) => x.as_slice().cmp(y.as_slice()),
        _ => Ordering::Equal,
    }
}

fn cmp_partial_keys(a: &PartialRecord, b: &PartialRecord) -> Ordering {
    match a.hash.cmp(&b.hash) {
        Ordering::Equal => {
            for (ka, kb) in a.keys.iter().zip(b.keys.iter()) {
                let ord = cmp_canonical_scalar(ka, kb);
                if ord != Ordering::Equal {
                    return ord;
                }
            }
            Ordering::Equal
        }
        ord => ord,
    }
}

fn encode_scalar(val: &ScalarValue, out: &mut Vec<u8>) {
    match val {
        ScalarValue::Null => out.push(0),
        ScalarValue::Bool(b) => {
            out.push(1);
            out.push(u8::from(*b));
        }
        ScalarValue::Int32(v) => {
            out.push(2);
            out.extend_from_slice(&v.to_le_bytes());
        }
        ScalarValue::Int64(v) => {
            out.push(3);
            out.extend_from_slice(&v.to_le_bytes());
        }
        ScalarValue::Int128(v) => {
            out.push(4);
            out.extend_from_slice(&v.to_le_bytes());
        }
        ScalarValue::Float64(v) => {
            out.push(5);
            out.extend_from_slice(&f64_to_sortable_u64(*v).to_le_bytes());
        }
        ScalarValue::Utf8(s) => {
            out.push(6);
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        ScalarValue::Binary(b) => {
            out.push(7);
            out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            out.extend_from_slice(b);
        }
        ScalarValue::Absent => out.push(8),
        ScalarValue::Date32(d) => {
            out.push(9);
            out.extend_from_slice(&d.to_le_bytes());
        }
        ScalarValue::Timestamp64 { ticks, tz_id, unit } => {
            out.push(10);
            out.extend_from_slice(&ticks.to_le_bytes());
            out.extend_from_slice(&tz_id.to_le_bytes());
            out.push(*unit as u8);
        }
        ScalarValue::Decimal128 {
            value,
            precision,
            scale,
        } => {
            out.push(11);
            out.extend_from_slice(&value.to_le_bytes());
            out.push(*precision);
            out.push(*scale as u8);
        }
        ScalarValue::Variant(b) => {
            out.push(12);
            out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            out.extend_from_slice(b);
        }
    }
}

fn decode_scalar(buf: &[u8], pos: &mut usize) -> Result<ScalarValue, EngineError> {
    let tag = read_u8(buf, pos)?;
    match tag {
        0 => Ok(ScalarValue::Null),
        1 => Ok(ScalarValue::Bool(read_u8(buf, pos)? != 0)),
        2 => Ok(ScalarValue::Int32(i32::from_le_bytes(read_arr(buf, pos)?))),
        3 => Ok(ScalarValue::Int64(i64::from_le_bytes(read_arr(buf, pos)?))),
        4 => Ok(ScalarValue::Int128(i128::from_le_bytes(read_arr(
            buf, pos,
        )?))),
        5 => {
            let bits = u64::from_le_bytes(read_arr(buf, pos)?);
            Ok(ScalarValue::Float64(
                crate::model::columnar::hash::sortable_u64_to_f64(bits),
            ))
        }
        6 => {
            let len = u32::from_le_bytes(read_arr(buf, pos)?) as usize;
            let slice = read_slice(buf, pos, len)?;
            let s = alloc::string::String::from_utf8_lossy(slice).into_owned();
            Ok(ScalarValue::Utf8(s))
        }
        7 => {
            let len = u32::from_le_bytes(read_arr(buf, pos)?) as usize;
            let slice = read_slice(buf, pos, len)?;
            Ok(ScalarValue::Binary(slice.to_vec()))
        }
        8 => Ok(ScalarValue::Absent),
        9 => Ok(ScalarValue::Date32(i32::from_le_bytes(read_arr(buf, pos)?))),
        10 => {
            let ticks = i64::from_le_bytes(read_arr(buf, pos)?);
            let tz_id = u16::from_le_bytes(read_arr(buf, pos)?);
            let unit = match read_u8(buf, pos)? {
                0 => crate::model::columnar::TimeUnit::Second,
                1 => crate::model::columnar::TimeUnit::Millisecond,
                2 => crate::model::columnar::TimeUnit::Microsecond,
                _ => crate::model::columnar::TimeUnit::Nanosecond,
            };
            Ok(ScalarValue::Timestamp64 { ticks, tz_id, unit })
        }
        11 => {
            let value = i128::from_le_bytes(read_arr(buf, pos)?);
            let precision = read_u8(buf, pos)?;
            let scale = read_u8(buf, pos)? as i8;
            Ok(ScalarValue::Decimal128 {
                value,
                precision,
                scale,
            })
        }
        12 => {
            let len = u32::from_le_bytes(read_arr(buf, pos)?) as usize;
            let slice = read_slice(buf, pos, len)?;
            Ok(ScalarValue::Variant(slice.to_vec()))
        }
        _ => Err(EngineError::Io(crate::host::IoError::InvalidInput)),
    }
}

fn encode_agg_state(st: &AggValueState, out: &mut Vec<u8>) {
    match st {
        AggValueState::Count(c) => {
            out.push(0);
            out.extend_from_slice(&c.to_le_bytes());
        }
        AggValueState::SumI128 { sum, has_val } => {
            out.push(1);
            out.push(u8::from(*has_val));
            out.extend_from_slice(&sum.to_le_bytes());
        }
        AggValueState::SumF64 { sum, has_val } => {
            out.push(2);
            out.push(u8::from(*has_val));
            out.extend_from_slice(&sum.to_bits().to_le_bytes());
        }
        AggValueState::AvgI128 { sum, count } => {
            out.push(3);
            out.extend_from_slice(&sum.to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
        }
        AggValueState::AvgF64 { sum, count } => {
            out.push(4);
            out.extend_from_slice(&sum.to_bits().to_le_bytes());
            out.extend_from_slice(&count.to_le_bytes());
        }
        AggValueState::MinI32(v) => {
            encode_opt(5, *v, out, |x, o| o.extend_from_slice(&x.to_le_bytes()))
        }
        AggValueState::MaxI32(v) => {
            encode_opt(6, *v, out, |x, o| o.extend_from_slice(&x.to_le_bytes()))
        }
        AggValueState::MinI64(v) => {
            encode_opt(7, *v, out, |x, o| o.extend_from_slice(&x.to_le_bytes()))
        }
        AggValueState::MaxI64(v) => {
            encode_opt(8, *v, out, |x, o| o.extend_from_slice(&x.to_le_bytes()))
        }
        AggValueState::MinI128(v) => {
            encode_opt(9, *v, out, |x, o| o.extend_from_slice(&x.to_le_bytes()))
        }
        AggValueState::MaxI128(v) => {
            encode_opt(10, *v, out, |x, o| o.extend_from_slice(&x.to_le_bytes()))
        }
        AggValueState::MinF64(v) => encode_opt(11, *v, out, |x, o| {
            o.extend_from_slice(&x.to_bits().to_le_bytes())
        }),
        AggValueState::MaxF64(v) => encode_opt(12, *v, out, |x, o| {
            o.extend_from_slice(&x.to_bits().to_le_bytes())
        }),
        AggValueState::MinBool(v) => encode_opt(13, *v, out, |x, o| o.push(u8::from(x))),
        AggValueState::MaxBool(v) => encode_opt(14, *v, out, |x, o| o.push(u8::from(x))),
        AggValueState::MinBytes(v) => encode_opt(15, v.as_deref(), out, |b, o| {
            o.extend_from_slice(&(b.len() as u32).to_le_bytes());
            o.extend_from_slice(b);
        }),
        AggValueState::MaxBytes(v) => encode_opt(16, v.as_deref(), out, |b, o| {
            o.extend_from_slice(&(b.len() as u32).to_le_bytes());
            o.extend_from_slice(b);
        }),
    }
}

fn encode_opt<T>(tag: u8, v: Option<T>, out: &mut Vec<u8>, write: impl FnOnce(T, &mut Vec<u8>)) {
    out.push(tag);
    match v {
        None => out.push(0),
        Some(x) => {
            out.push(1);
            write(x, out);
        }
    }
}

fn decode_agg_state(buf: &[u8], pos: &mut usize) -> Result<AggValueState, EngineError> {
    let tag = read_u8(buf, pos)?;
    match tag {
        0 => Ok(AggValueState::Count(i64::from_le_bytes(read_arr(
            buf, pos,
        )?))),
        1 => {
            let has_val = read_u8(buf, pos)? != 0;
            let sum = i128::from_le_bytes(read_arr(buf, pos)?);
            Ok(AggValueState::SumI128 { sum, has_val })
        }
        2 => {
            let has_val = read_u8(buf, pos)? != 0;
            let sum = f64::from_bits(u64::from_le_bytes(read_arr(buf, pos)?));
            Ok(AggValueState::SumF64 { sum, has_val })
        }
        3 => {
            let sum = i128::from_le_bytes(read_arr(buf, pos)?);
            let count = u64::from_le_bytes(read_arr(buf, pos)?);
            Ok(AggValueState::AvgI128 { sum, count })
        }
        4 => {
            let sum = f64::from_bits(u64::from_le_bytes(read_arr(buf, pos)?));
            let count = u64::from_le_bytes(read_arr(buf, pos)?);
            Ok(AggValueState::AvgF64 { sum, count })
        }
        5 | 6 => {
            let v = if read_u8(buf, pos)? == 0 {
                None
            } else {
                Some(i32::from_le_bytes(read_arr(buf, pos)?))
            };
            Ok(if tag == 5 {
                AggValueState::MinI32(v)
            } else {
                AggValueState::MaxI32(v)
            })
        }
        7 | 8 => {
            let v = if read_u8(buf, pos)? == 0 {
                None
            } else {
                Some(i64::from_le_bytes(read_arr(buf, pos)?))
            };
            Ok(if tag == 7 {
                AggValueState::MinI64(v)
            } else {
                AggValueState::MaxI64(v)
            })
        }
        9 | 10 => {
            let v = if read_u8(buf, pos)? == 0 {
                None
            } else {
                Some(i128::from_le_bytes(read_arr(buf, pos)?))
            };
            Ok(if tag == 9 {
                AggValueState::MinI128(v)
            } else {
                AggValueState::MaxI128(v)
            })
        }
        11 | 12 => {
            let v = if read_u8(buf, pos)? == 0 {
                None
            } else {
                Some(f64::from_bits(u64::from_le_bytes(read_arr(buf, pos)?)))
            };
            Ok(if tag == 11 {
                AggValueState::MinF64(v)
            } else {
                AggValueState::MaxF64(v)
            })
        }
        13 | 14 => {
            let v = if read_u8(buf, pos)? == 0 {
                None
            } else {
                Some(read_u8(buf, pos)? != 0)
            };
            Ok(if tag == 13 {
                AggValueState::MinBool(v)
            } else {
                AggValueState::MaxBool(v)
            })
        }
        15 | 16 => {
            let v = if read_u8(buf, pos)? == 0 {
                None
            } else {
                let len = u32::from_le_bytes(read_arr(buf, pos)?) as usize;
                Some(read_slice(buf, pos, len)?.to_vec())
            };
            Ok(if tag == 15 {
                AggValueState::MinBytes(v)
            } else {
                AggValueState::MaxBytes(v)
            })
        }
        _ => Err(EngineError::Io(crate::host::IoError::InvalidInput)),
    }
}

#[inline]
fn read_u8(buf: &[u8], pos: &mut usize) -> Result<u8, EngineError> {
    let b = *buf
        .get(*pos)
        .ok_or(EngineError::Io(crate::host::IoError::UnexpectedEof))?;
    *pos += 1;
    Ok(b)
}

#[inline]
fn read_arr<const N: usize>(buf: &[u8], pos: &mut usize) -> Result<[u8; N], EngineError> {
    let end = pos
        .checked_add(N)
        .ok_or(EngineError::Io(crate::host::IoError::UnexpectedEof))?;
    let slice = buf
        .get(*pos..end)
        .ok_or(EngineError::Io(crate::host::IoError::UnexpectedEof))?;
    *pos = end;
    let mut arr = [0u8; N];
    arr.copy_from_slice(slice);
    Ok(arr)
}

#[inline]
fn read_slice<'a>(buf: &'a [u8], pos: &mut usize, len: usize) -> Result<&'a [u8], EngineError> {
    let end = pos
        .checked_add(len)
        .ok_or(EngineError::Io(crate::host::IoError::UnexpectedEof))?;
    let slice = buf
        .get(*pos..end)
        .ok_or(EngineError::Io(crate::host::IoError::UnexpectedEof))?;
    *pos = end;
    Ok(slice)
}

/// RAII handle for a sorted binary run written to [`SpillIo`].
pub(super) struct SpillRun {
    io: Arc<dyn SpillIo>,
    handle: SpillHandle,
    total_len: u64,
}

impl Drop for SpillRun {
    fn drop(&mut self) {
        let _ = self.io.remove(self.handle);
    }
}

/// Sorts `records` by `(hash, keys)`, collapses adjacent identical keys in-place, and writes a
/// compact length-prefixed binary run to `spill_io`.
pub(super) fn write_sorted_spill_run(
    records: &mut Vec<PartialRecord>,
    spill_io: &Arc<dyn SpillIo>,
    spilled_counter: &AtomicU64,
) -> Result<SpillRun, EngineError> {
    records.sort_unstable_by(cmp_partial_keys);

    // Pre-collapse duplicate keys in-place before writing (handles identical-key skew!).
    let mut write_idx = 0usize;
    for read_idx in 0..records.len() {
        if write_idx > 0
            && cmp_partial_keys(&records[write_idx - 1], &records[read_idx]) == Ordering::Equal
        {
            let rhs_states = core::mem::take(&mut records[read_idx].states);
            for (a, b) in records[write_idx - 1]
                .states
                .iter_mut()
                .zip(rhs_states.iter())
            {
                a.merge(b);
            }
        } else {
            if write_idx != read_idx {
                records.swap(write_idx, read_idx);
            }
            write_idx += 1;
        }
    }
    records.truncate(write_idx);

    let handle = spill_io.create()?;
    let mut offset = 0u64;
    let mut chunk = Vec::with_capacity(8192);
    let mut rec_buf = Vec::with_capacity(256);

    for rec in records.iter() {
        rec_buf.clear();
        rec_buf.extend_from_slice(&rec.hash.to_le_bytes());
        rec_buf.extend_from_slice(&(rec.keys.len() as u16).to_le_bytes());
        for k in &rec.keys {
            encode_scalar(k, &mut rec_buf);
        }
        rec_buf.extend_from_slice(&(rec.states.len() as u16).to_le_bytes());
        for s in &rec.states {
            encode_agg_state(s, &mut rec_buf);
        }
        chunk.extend_from_slice(&(rec_buf.len() as u32).to_le_bytes());
        chunk.extend_from_slice(&rec_buf);
        if chunk.len() >= 8192 {
            if let Err(e) = spill_io.write_at(handle, offset, &chunk) {
                let _ = spill_io.remove(handle);
                return Err(e.into());
            }
            offset += chunk.len() as u64;
            spilled_counter.fetch_add(chunk.len() as u64, AtomicOrdering::Relaxed);
            chunk.clear();
        }
    }
    if !chunk.is_empty() {
        if let Err(e) = spill_io.write_at(handle, offset, &chunk) {
            let _ = spill_io.remove(handle);
            return Err(e.into());
        }
        offset += chunk.len() as u64;
        spilled_counter.fetch_add(chunk.len() as u64, AtomicOrdering::Relaxed);
    }

    records.clear();
    Ok(SpillRun {
        io: Arc::clone(spill_io),
        handle,
        total_len: offset,
    })
}

pub(super) struct SpillRunReader<'a> {
    run: &'a SpillRun,
    offset: u64,
    scratch: Vec<u8>,
}

impl<'a> SpillRunReader<'a> {
    fn new(run: &'a SpillRun) -> Self {
        Self {
            run,
            offset: 0,
            scratch: Vec::new(),
        }
    }

    fn next_record(&mut self) -> Result<Option<PartialRecord>, EngineError> {
        if self.offset >= self.run.total_len {
            return Ok(None);
        }
        let mut len_bytes = [0u8; 4];
        self.run
            .io
            .read_exact_at(self.run.handle, self.offset, &mut len_bytes)?;
        self.offset += 4;
        let rec_len = u32::from_le_bytes(len_bytes) as usize;
        self.scratch.resize(rec_len, 0);
        self.run
            .io
            .read_exact_at(self.run.handle, self.offset, &mut self.scratch)?;
        self.offset += rec_len as u64;

        let mut pos = 0usize;
        let hash = u64::from_le_bytes(read_arr(&self.scratch, &mut pos)?);
        let n_keys = u16::from_le_bytes(read_arr(&self.scratch, &mut pos)?) as usize;
        let mut keys = Vec::with_capacity(n_keys);
        for _ in 0..n_keys {
            keys.push(decode_scalar(&self.scratch, &mut pos)?);
        }
        let n_states = u16::from_le_bytes(read_arr(&self.scratch, &mut pos)?) as usize;
        let mut states = Vec::with_capacity(n_states);
        for _ in 0..n_states {
            states.push(decode_agg_state(&self.scratch, &mut pos)?);
        }
        Ok(Some(PartialRecord { hash, keys, states }))
    }
}

struct MergeHeapItem {
    rec: PartialRecord,
    run_idx: usize,
}

impl PartialEq for MergeHeapItem {
    fn eq(&self, other: &Self) -> bool {
        cmp_partial_keys(&self.rec, &other.rec) == Ordering::Equal
    }
}
impl Eq for MergeHeapItem {}
impl PartialOrd for MergeHeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MergeHeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        cmp_partial_keys(&self.rec, &other.rec)
    }
}

/// Bounded-memory `k`-way external sort-merge over sorted [`SpillRun`]s, collapsing consecutive
/// identical keys in `O(1)` memory and flushing output batches every [`BATCH_SIZE`] groups.
pub(super) fn external_sort_merge_runs(
    runs: &[SpillRun],
    out_schema: &[LogicalType],
    n_keys: usize,
) -> Result<Vec<OwnedBatch>, EngineError> {
    let mut readers: Vec<SpillRunReader<'_>> = runs.iter().map(SpillRunReader::new).collect();
    let mut heap: BinaryHeap<Reverse<MergeHeapItem>> = BinaryHeap::with_capacity(runs.len());

    for (idx, reader) in readers.iter_mut().enumerate() {
        if let Some(rec) = reader.next_record()? {
            heap.push(Reverse(MergeHeapItem { rec, run_idx: idx }));
        }
    }

    let mut out_batches: Vec<OwnedBatch> = Vec::new();
    let mut pending_rows: Vec<Vec<ScalarValue>> = Vec::with_capacity(BATCH_SIZE);
    let mut current: Option<PartialRecord> = None;

    while let Some(Reverse(item)) = heap.pop() {
        let run_idx = item.run_idx;
        if let Some(next_rec) = readers[run_idx].next_record()? {
            heap.push(Reverse(MergeHeapItem {
                rec: next_rec,
                run_idx,
            }));
        }

        match &mut current {
            None => current = Some(item.rec),
            Some(cur) => {
                if cmp_partial_keys(cur, &item.rec) == Ordering::Equal {
                    for (a, b) in cur.states.iter_mut().zip(item.rec.states.iter()) {
                        a.merge(b);
                    }
                } else {
                    let finished = core::mem::replace(cur, item.rec);
                    pending_rows.push(partial_to_output_row(&finished, out_schema, n_keys));
                    if pending_rows.len() >= BATCH_SIZE {
                        out_batches.push(rows_to_owned_batch(&pending_rows, out_schema));
                        pending_rows.clear();
                    }
                }
            }
        }
    }

    if let Some(last) = current {
        pending_rows.push(partial_to_output_row(&last, out_schema, n_keys));
    }
    if !pending_rows.is_empty() {
        out_batches.push(rows_to_owned_batch(&pending_rows, out_schema));
    }

    Ok(out_batches)
}

fn partial_to_output_row(
    rec: &PartialRecord,
    out_schema: &[LogicalType],
    n_keys: usize,
) -> Vec<ScalarValue> {
    let mut row = Vec::with_capacity(out_schema.len());
    row.extend(rec.keys.iter().cloned());
    for (st, ty) in rec.states.iter().zip(out_schema[n_keys..].iter()) {
        row.push(st.to_scalar(ty));
    }
    row
}

fn rows_to_owned_batch(rows: &[Vec<ScalarValue>], schema: &[LogicalType]) -> OwnedBatch {
    let n = rows.len();
    let mut batch = VectorBatch::new_with_schema(schema, n);
    let mut valids: Vec<Option<ValidityBitmap>> = vec![None; schema.len()];
    let mut str_arena = Vec::new();
    for (r, row) in rows.iter().enumerate() {
        for (c_idx, val) in row.iter().enumerate() {
            if val.is_null() {
                let bm = valids[c_idx].get_or_insert_with(|| ValidityBitmap::all_valid(n));
                bm.set_null(r);
                push_default_slot(&mut batch.columns[c_idx].data);
            } else {
                push_scalar_into_col_data(val, &mut batch.columns[c_idx].data, &mut str_arena);
            }
        }
    }
    for (c_idx, bm_opt) in valids.into_iter().enumerate() {
        batch.columns[c_idx].set_arrow_validity(bm_opt.filter(|b| !b.all_are_valid()));
    }
    if !str_arena.is_empty() {
        batch.buffers.push(BufferBacking::from_vec(str_arena));
    }
    batch.raw_len = n;
    batch
}
