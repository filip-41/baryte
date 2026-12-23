//! Adaptive vectorized hash aggregation with 4-way ungrouped SIMD paths, specialized integer
//! hash tables, adaptive radix partitioning, and bounded-memory external sort-merge spill.
//!
//! Architecture:
//! - **Ungrouped (`group_by.is_empty()`):** 4-way unrolled accumulators directly over flat
//!   non-null slices (`&[i64]`, `&[f64]`, `&[i32]`) with `O(threads)` final combine.
//! - **Worker-local hash table:** Each worker aggregates into an L2-resident local hash table
//!   (`Int64AggTable` for single integer/date/timestamp keys; `StringAggTable` for single string
//!   keys; `GeneralAggTable` with 8-byte salted directory entries and dense key/string arenas for
//!   multi-key and other key types).
//! - **Radix-partitioned aggregation (`> 16_384` groups or budget pressure):** Workers flush local
//!   state into 64 radix partitions (`hash >> 58`) and scatter subsequent rows; a single outer
//!   [`Executor::run_parallel`] merges disjoint partitions lock-free.
//! - **Spill & identical-key skew fallback:** When [`BudgetPool`] denies a reservation or enters
//!   pressure with [`SpillIo`] configured, records flush as sorted runs to [`SpillIo`] and finish
//!   via a `k`-way external sort-merge folding identical keys in `O(1)` memory.

mod spill;
mod staging;
mod state;
mod table;

use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering as AtomicOrdering};

use crate::host::{CancelToken, Executor, SyncLock};
use crate::ir::{AggOp, AggregateSpec};
use crate::model::columnar::{
    BATCH_SIZE, BufferBacking, ColumnData, LogicalType, OwnedBatch, ValidityBitmap, VectorBatch,
};

use super::budget::{BudgetChunker, BudgetPool};
use super::sort::{col_row_is_null, push_default_slot, push_scalar_into_col_data};
use super::{EngineError, check_col, unwrap_dict_type};
use spill::{PartialRecord, SpillRun, external_sort_merge_runs, write_sorted_spill_run};
use staging::{StagedPartition, scatter_batch_to_partitions};
use state::{
    AggStateKind, AggValueState, agg_state_kind, extract_bool, extract_bytes, extract_f64,
    extract_i32, extract_i64, extract_i128, f64_max, f64_min,
};
use table::LocalTable;

/// Maximum distinct groups held in a worker-local hash table when multiple workers run
/// concurrently before switching to radix-partitioned aggregation.
pub(crate) const LOCAL_HT_LIMIT: usize = 16_384;
/// Higher worker-local hash table cap for single-worker runs without memory pressure so
/// medium-high cardinality queries avoid double-pass staging when the table fits in cache.
pub(crate) const SINGLE_WORKER_HT_LIMIT: usize = 1_048_576;
/// Number of radix partitions (`2^6`) selected by the top 6 bits of the 64-bit group hash.
pub(super) const NUM_PARTITIONS: usize = 64;
pub(super) const EMPTY_GROUP_U32: u32 = u32::MAX;
pub(super) const EMPTY_DIR_U64: u64 = u64::MAX;

/// Computes the output schema of hash aggregation (`group_by` columns followed by `aggs`).
pub fn aggregate_output_schema(
    input_schema: &[LogicalType],
    spec: &AggregateSpec,
) -> Result<Vec<LogicalType>, EngineError> {
    let n = input_schema.len();
    let mut out = Vec::with_capacity(spec.group_by.len() + spec.aggs.len());
    for &c in &spec.group_by {
        if c >= n {
            return Err(EngineError::ColumnOutOfBounds {
                index: c,
                num_columns: n,
            });
        }
        out.push(unwrap_dict_type(&input_schema[c]));
    }
    for &agg in &spec.aggs {
        let ty = match agg {
            AggOp::CountStar => LogicalType::Int64,
            AggOp::Count(c) => {
                check_col(c, n)?;
                LogicalType::Int64
            }
            AggOp::Sum(c) => {
                check_col(c, n)?;
                sum_agg_type(&input_schema[c])?
            }
            AggOp::Avg(c) => {
                check_col(c, n)?;
                let base = unwrap_dict_type(&input_schema[c]);
                if !matches!(
                    base,
                    LogicalType::Int32
                        | LogicalType::Int64
                        | LogicalType::Float64
                        | LogicalType::Decimal { .. }
                ) {
                    return Err(EngineError::TypeMismatch("AVG requires a numeric column"));
                }
                LogicalType::Float64
            }
            AggOp::Min(c) | AggOp::Max(c) => {
                check_col(c, n)?;
                unwrap_dict_type(&input_schema[c])
            }
        };
        out.push(ty);
    }
    Ok(out)
}

fn sum_agg_type(ty: &LogicalType) -> Result<LogicalType, EngineError> {
    match unwrap_dict_type(ty) {
        LogicalType::Int32 | LogicalType::Int64 => Ok(LogicalType::Decimal {
            precision: 38,
            scale: 0,
        }),
        LogicalType::Decimal { scale, .. } => Ok(LogicalType::Decimal {
            precision: 38,
            scale,
        }),
        LogicalType::Float64 => Ok(LogicalType::Float64),
        _ => Err(EngineError::TypeMismatch("SUM requires a numeric column")),
    }
}

// ============================================================================
// Ungrouped 4-way unrolled SIMD fast path
// ============================================================================

/// Worker-local ungrouped aggregate accumulator.
#[derive(Debug, Clone)]
pub(crate) struct UngroupedState {
    ops: Vec<AggOp>,
    slots: Vec<AggValueState>,
}

impl UngroupedState {
    pub(crate) fn new(ops: &[AggOp], input_schema: &[LogicalType]) -> Result<Self, EngineError> {
        let mut slots = Vec::with_capacity(ops.len());
        for &op in ops {
            slots.push(AggValueState::empty(agg_state_kind(op, input_schema)?));
        }
        Ok(Self {
            ops: ops.to_vec(),
            slots,
        })
    }

    pub(crate) fn consume_batch(&mut self, batch: &VectorBatch<'_>) {
        let n = batch.len();
        if n == 0 {
            return;
        }
        let sel = batch.sel.as_deref();
        let raw_len = batch.raw_len;

        for (op, slot) in self.ops.iter().zip(self.slots.iter_mut()) {
            match (*op, slot) {
                (AggOp::CountStar, AggValueState::Count(c)) => {
                    *c += n as i64;
                }
                (AggOp::Count(col_idx), AggValueState::Count(c)) => {
                    let col = &batch.columns[col_idx];
                    if sel.is_none()
                        && col.validity.is_none()
                        && !matches!(
                            col.data,
                            ColumnData::Constant { .. } | ColumnData::Dictionary { .. }
                        )
                    {
                        *c += raw_len as i64;
                    } else if sel.is_none()
                        && let Some(bm) = &col.validity
                        && !matches!(
                            col.data,
                            ColumnData::Constant { .. } | ColumnData::Dictionary { .. }
                        )
                    {
                        *c += bm.count_valid() as i64;
                    } else {
                        for i in 0..n {
                            let phys = sel.map_or(i, |s| s[i] as usize);
                            if !col_row_is_null(col, phys) {
                                *c += 1;
                            }
                        }
                    }
                }
                (AggOp::Sum(col_idx), AggValueState::SumI128 { sum, has_val }) => {
                    let col = &batch.columns[col_idx];
                    if sel.is_none() && col.validity.is_none() {
                        match &col.data {
                            ColumnData::FlatI64(v) => {
                                let (s, cnt) = sum_i64_4way(&v[..raw_len]);
                                if cnt > 0 {
                                    *sum = sum.wrapping_add(s);
                                    *has_val = true;
                                }
                                continue;
                            }
                            ColumnData::FlatI32(v) => {
                                let (s, cnt) = sum_i32_4way(&v[..raw_len]);
                                if cnt > 0 {
                                    *sum = sum.wrapping_add(s);
                                    *has_val = true;
                                }
                                continue;
                            }
                            _ => {}
                        }
                    }
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(v) = extract_i128(col, phys)
                        {
                            *sum = sum.wrapping_add(v);
                            *has_val = true;
                        }
                    }
                }
                (AggOp::Sum(col_idx), AggValueState::SumF64 { sum, has_val }) => {
                    let col = &batch.columns[col_idx];
                    if sel.is_none()
                        && col.validity.is_none()
                        && let ColumnData::FlatF64(v) = &col.data
                    {
                        let (s, cnt) = sum_f64_4way(&v[..raw_len]);
                        if cnt > 0 {
                            *sum += s;
                            *has_val = true;
                        }
                        continue;
                    }
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(v) = extract_f64(col, phys)
                        {
                            *sum += v;
                            *has_val = true;
                        }
                    }
                }
                (AggOp::Avg(col_idx), AggValueState::AvgI128 { sum, count }) => {
                    let col = &batch.columns[col_idx];
                    if sel.is_none() && col.validity.is_none() {
                        match &col.data {
                            ColumnData::FlatI64(v) => {
                                let (s, cnt) = sum_i64_4way(&v[..raw_len]);
                                *sum = sum.wrapping_add(s);
                                *count += cnt;
                                continue;
                            }
                            ColumnData::FlatI32(v) => {
                                let (s, cnt) = sum_i32_4way(&v[..raw_len]);
                                *sum = sum.wrapping_add(s);
                                *count += cnt;
                                continue;
                            }
                            _ => {}
                        }
                    }
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(v) = extract_i128(col, phys)
                        {
                            *sum = sum.wrapping_add(v);
                            *count += 1;
                        }
                    }
                }
                (AggOp::Avg(col_idx), AggValueState::AvgF64 { sum, count }) => {
                    let col = &batch.columns[col_idx];
                    if sel.is_none()
                        && col.validity.is_none()
                        && let ColumnData::FlatF64(v) = &col.data
                    {
                        let (s, cnt) = sum_f64_4way(&v[..raw_len]);
                        *sum += s;
                        *count += cnt;
                        continue;
                    }
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(v) = extract_f64(col, phys)
                        {
                            *sum += v;
                            *count += 1;
                        }
                    }
                }
                (AggOp::Min(col_idx), AggValueState::MinI64(acc)) => {
                    let col = &batch.columns[col_idx];
                    if sel.is_none()
                        && col.validity.is_none()
                        && let ColumnData::FlatI64(v) = &col.data
                    {
                        if let Some(m) = min_i64_4way(&v[..raw_len]) {
                            *acc = Some(acc.map_or(m, |cur| cur.min(m)));
                        }
                        continue;
                    }
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(v) = extract_i64(col, phys)
                        {
                            *acc = Some(acc.map_or(v, |cur| cur.min(v)));
                        }
                    }
                }
                (AggOp::Max(col_idx), AggValueState::MaxI64(acc)) => {
                    let col = &batch.columns[col_idx];
                    if sel.is_none()
                        && col.validity.is_none()
                        && let ColumnData::FlatI64(v) = &col.data
                    {
                        if let Some(m) = max_i64_4way(&v[..raw_len]) {
                            *acc = Some(acc.map_or(m, |cur| cur.max(m)));
                        }
                        continue;
                    }
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(v) = extract_i64(col, phys)
                        {
                            *acc = Some(acc.map_or(v, |cur| cur.max(v)));
                        }
                    }
                }
                (AggOp::Min(col_idx), AggValueState::MinF64(acc)) => {
                    let col = &batch.columns[col_idx];
                    if sel.is_none()
                        && col.validity.is_none()
                        && let ColumnData::FlatF64(v) = &col.data
                    {
                        if let Some(m) = min_f64_4way(&v[..raw_len]) {
                            *acc = Some(acc.map_or(m, |cur| f64_min(cur, m)));
                        }
                        continue;
                    }
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(v) = extract_f64(col, phys)
                        {
                            *acc = Some(acc.map_or(v, |cur| f64_min(cur, v)));
                        }
                    }
                }
                (AggOp::Max(col_idx), AggValueState::MaxF64(acc)) => {
                    let col = &batch.columns[col_idx];
                    if sel.is_none()
                        && col.validity.is_none()
                        && let ColumnData::FlatF64(v) = &col.data
                    {
                        if let Some(m) = max_f64_4way(&v[..raw_len]) {
                            *acc = Some(acc.map_or(m, |cur| f64_max(cur, m)));
                        }
                        continue;
                    }
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(v) = extract_f64(col, phys)
                        {
                            *acc = Some(acc.map_or(v, |cur| f64_max(cur, v)));
                        }
                    }
                }
                (AggOp::Min(col_idx), AggValueState::MinI32(acc)) => {
                    let col = &batch.columns[col_idx];
                    if sel.is_none()
                        && col.validity.is_none()
                        && let ColumnData::FlatI32(v) = &col.data
                    {
                        if let Some(m) = min_i32_4way(&v[..raw_len]) {
                            *acc = Some(acc.map_or(m, |cur| cur.min(m)));
                        }
                        continue;
                    }
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(v) = extract_i32(col, phys)
                        {
                            *acc = Some(acc.map_or(v, |cur| cur.min(v)));
                        }
                    }
                }
                (AggOp::Max(col_idx), AggValueState::MaxI32(acc)) => {
                    let col = &batch.columns[col_idx];
                    if sel.is_none()
                        && col.validity.is_none()
                        && let ColumnData::FlatI32(v) = &col.data
                    {
                        if let Some(m) = max_i32_4way(&v[..raw_len]) {
                            *acc = Some(acc.map_or(m, |cur| cur.max(m)));
                        }
                        continue;
                    }
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(v) = extract_i32(col, phys)
                        {
                            *acc = Some(acc.map_or(v, |cur| cur.max(v)));
                        }
                    }
                }
                (AggOp::Min(col_idx), AggValueState::MinI128(acc)) => {
                    let col = &batch.columns[col_idx];
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(v) = extract_i128(col, phys)
                        {
                            *acc = Some(acc.map_or(v, |cur| cur.min(v)));
                        }
                    }
                }
                (AggOp::Max(col_idx), AggValueState::MaxI128(acc)) => {
                    let col = &batch.columns[col_idx];
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(v) = extract_i128(col, phys)
                        {
                            *acc = Some(acc.map_or(v, |cur| cur.max(v)));
                        }
                    }
                }
                (AggOp::Min(col_idx), AggValueState::MinBool(acc)) => {
                    let col = &batch.columns[col_idx];
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(v) = extract_bool(col, phys)
                        {
                            *acc = Some(acc.map_or(v, |cur| cur & v));
                        }
                    }
                }
                (AggOp::Max(col_idx), AggValueState::MaxBool(acc)) => {
                    let col = &batch.columns[col_idx];
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(v) = extract_bool(col, phys)
                        {
                            *acc = Some(acc.map_or(v, |cur| cur | v));
                        }
                    }
                }
                (AggOp::Min(col_idx), AggValueState::MinBytes(acc)) => {
                    let col = &batch.columns[col_idx];
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(b) = extract_bytes(col, &batch.buffers, phys)
                            && acc.as_ref().is_none_or(|cur| b < cur.as_slice())
                        {
                            *acc = Some(b.to_vec());
                        }
                    }
                }
                (AggOp::Max(col_idx), AggValueState::MaxBytes(acc)) => {
                    let col = &batch.columns[col_idx];
                    for i in 0..n {
                        let phys = sel.map_or(i, |s| s[i] as usize);
                        if !col_row_is_null(col, phys)
                            && let Some(b) = extract_bytes(col, &batch.buffers, phys)
                            && acc.as_ref().is_none_or(|cur| b > cur.as_slice())
                        {
                            *acc = Some(b.to_vec());
                        }
                    }
                }
                _ => {}
            }
        }
    }

    pub(crate) fn merge(&mut self, other: &Self) {
        for (a, b) in self.slots.iter_mut().zip(other.slots.iter()) {
            a.merge(b);
        }
    }

    pub(crate) fn finish(self, out_schema: &[LogicalType]) -> OwnedBatch {
        let mut batch = VectorBatch::new_with_schema(out_schema, 1);
        let mut str_arena = Vec::new();
        for (idx, (slot, ty)) in self.slots.iter().zip(out_schema.iter()).enumerate() {
            let val = slot.to_scalar(ty);
            if val.is_null() {
                batch.columns[idx].validity = Some(ValidityBitmap::all_null(1));
                push_default_slot(&mut batch.columns[idx].data);
            } else {
                push_scalar_into_col_data(&val, &mut batch.columns[idx].data, &mut str_arena);
            }
        }
        if !str_arena.is_empty() {
            batch.buffers.push(BufferBacking::from_vec(str_arena));
        }
        batch.raw_len = 1;
        batch
    }
}

#[inline]
fn sum_i64_4way(slice: &[i64]) -> (i128, u64) {
    let mut s0 = 0i128;
    let mut s1 = 0i128;
    let mut s2 = 0i128;
    let mut s3 = 0i128;
    let mut chunks = slice.chunks_exact(4);
    for c in &mut chunks {
        s0 = s0.wrapping_add(i128::from(c[0]));
        s1 = s1.wrapping_add(i128::from(c[1]));
        s2 = s2.wrapping_add(i128::from(c[2]));
        s3 = s3.wrapping_add(i128::from(c[3]));
    }
    let mut total = s0.wrapping_add(s1).wrapping_add(s2).wrapping_add(s3);
    for &x in chunks.remainder() {
        total = total.wrapping_add(i128::from(x));
    }
    (total, slice.len() as u64)
}

#[inline]
fn sum_i32_4way(slice: &[i32]) -> (i128, u64) {
    let mut s0 = 0i64;
    let mut s1 = 0i64;
    let mut s2 = 0i64;
    let mut s3 = 0i64;
    let mut chunks = slice.chunks_exact(4);
    for c in &mut chunks {
        s0 += i64::from(c[0]);
        s1 += i64::from(c[1]);
        s2 += i64::from(c[2]);
        s3 += i64::from(c[3]);
    }
    let mut total = i128::from(s0) + i128::from(s1) + i128::from(s2) + i128::from(s3);
    for &x in chunks.remainder() {
        total += i128::from(x);
    }
    (total, slice.len() as u64)
}

#[inline]
fn sum_f64_4way(slice: &[f64]) -> (f64, u64) {
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let mut chunks = slice.chunks_exact(4);
    for c in &mut chunks {
        s0 += c[0];
        s1 += c[1];
        s2 += c[2];
        s3 += c[3];
    }
    let mut total = (s0 + s1) + (s2 + s3);
    for &x in chunks.remainder() {
        total += x;
    }
    (total, slice.len() as u64)
}

#[inline]
fn min_i64_4way(slice: &[i64]) -> Option<i64> {
    let first = *slice.first()?;
    let (mut m0, mut m1, mut m2, mut m3) = (first, first, first, first);
    let mut chunks = slice.chunks_exact(4);
    for c in &mut chunks {
        if c[0] < m0 {
            m0 = c[0];
        }
        if c[1] < m1 {
            m1 = c[1];
        }
        if c[2] < m2 {
            m2 = c[2];
        }
        if c[3] < m3 {
            m3 = c[3];
        }
    }
    let mut m = m0.min(m1).min(m2.min(m3));
    for &x in chunks.remainder() {
        if x < m {
            m = x;
        }
    }
    Some(m)
}

#[inline]
fn max_i64_4way(slice: &[i64]) -> Option<i64> {
    let first = *slice.first()?;
    let (mut m0, mut m1, mut m2, mut m3) = (first, first, first, first);
    let mut chunks = slice.chunks_exact(4);
    for c in &mut chunks {
        if c[0] > m0 {
            m0 = c[0];
        }
        if c[1] > m1 {
            m1 = c[1];
        }
        if c[2] > m2 {
            m2 = c[2];
        }
        if c[3] > m3 {
            m3 = c[3];
        }
    }
    let mut m = m0.max(m1).max(m2.max(m3));
    for &x in chunks.remainder() {
        if x > m {
            m = x;
        }
    }
    Some(m)
}

#[inline]
fn min_i32_4way(slice: &[i32]) -> Option<i32> {
    let first = *slice.first()?;
    let (mut m0, mut m1, mut m2, mut m3) = (first, first, first, first);
    let mut chunks = slice.chunks_exact(4);
    for c in &mut chunks {
        if c[0] < m0 {
            m0 = c[0];
        }
        if c[1] < m1 {
            m1 = c[1];
        }
        if c[2] < m2 {
            m2 = c[2];
        }
        if c[3] < m3 {
            m3 = c[3];
        }
    }
    let mut m = m0.min(m1).min(m2.min(m3));
    for &x in chunks.remainder() {
        if x < m {
            m = x;
        }
    }
    Some(m)
}

#[inline]
fn max_i32_4way(slice: &[i32]) -> Option<i32> {
    let first = *slice.first()?;
    let (mut m0, mut m1, mut m2, mut m3) = (first, first, first, first);
    let mut chunks = slice.chunks_exact(4);
    for c in &mut chunks {
        if c[0] > m0 {
            m0 = c[0];
        }
        if c[1] > m1 {
            m1 = c[1];
        }
        if c[2] > m2 {
            m2 = c[2];
        }
        if c[3] > m3 {
            m3 = c[3];
        }
    }
    let mut m = m0.max(m1).max(m2.max(m3));
    for &x in chunks.remainder() {
        if x > m {
            m = x;
        }
    }
    Some(m)
}

#[inline]
fn min_f64_4way(slice: &[f64]) -> Option<f64> {
    let first = *slice.first()?;
    let (mut m0, mut m1, mut m2, mut m3) = (first, first, first, first);
    let mut chunks = slice.chunks_exact(4);
    for c in &mut chunks {
        m0 = f64_min(m0, c[0]);
        m1 = f64_min(m1, c[1]);
        m2 = f64_min(m2, c[2]);
        m3 = f64_min(m3, c[3]);
    }
    let mut m = f64_min(f64_min(m0, m1), f64_min(m2, m3));
    for &x in chunks.remainder() {
        m = f64_min(m, x);
    }
    Some(m)
}

#[inline]
fn max_f64_4way(slice: &[f64]) -> Option<f64> {
    let first = *slice.first()?;
    let (mut m0, mut m1, mut m2, mut m3) = (first, first, first, first);
    let mut chunks = slice.chunks_exact(4);
    for c in &mut chunks {
        m0 = f64_max(m0, c[0]);
        m1 = f64_max(m1, c[1]);
        m2 = f64_max(m2, c[2]);
        m3 = f64_max(m3, c[3]);
    }
    let mut m = f64_max(f64_max(m0, m1), f64_max(m2, m3));
    for &x in chunks.remainder() {
        m = f64_max(m, x);
    }
    Some(m)
}

/// Worker-local grouped aggregation state handed off to the final merge phase.
pub(crate) struct WorkerGroupedState {
    local: Option<LocalTable>,
    local_ht_limit: usize,
    partitioned: bool,
    partitions: Vec<StagedPartition>,
    spilled_runs: Vec<Vec<SpillRun>>,
    group_ids_scratch: Vec<u32>,
    hashes_scratch: Vec<u64>,
    key_types: Vec<LogicalType>,
    ops: Vec<AggOp>,
    agg_kinds: Vec<AggStateKind>,
    staging_bytes: usize,
}

impl WorkerGroupedState {
    pub(crate) fn new(
        spec: &AggregateSpec,
        input_schema: &[LogicalType],
        seed: u64,
        local_ht_limit: usize,
    ) -> Result<Self, EngineError> {
        let mut agg_kinds = Vec::with_capacity(spec.aggs.len());
        for &op in &spec.aggs {
            agg_kinds.push(agg_state_kind(op, input_schema)?);
        }
        let key_types: Vec<LogicalType> = spec
            .group_by
            .iter()
            .map(|&c| unwrap_dict_type(&input_schema[c]))
            .collect();
        Ok(Self {
            local: Some(LocalTable::new(spec, input_schema, seed)?),
            local_ht_limit,
            partitioned: false,
            partitions: Vec::new(),
            spilled_runs: Vec::new(),
            group_ids_scratch: Vec::with_capacity(BATCH_SIZE),
            hashes_scratch: Vec::with_capacity(BATCH_SIZE),
            key_types,
            ops: spec.aggs.clone(),
            agg_kinds,
            staging_bytes: 0,
        })
    }

    fn ensure_partitions(&mut self) {
        if self.partitions.is_empty() {
            self.partitions = (0..NUM_PARTITIONS)
                .map(|_| StagedPartition::new(&self.key_types, &self.ops, &self.agg_kinds))
                .collect();
            self.spilled_runs = (0..NUM_PARTITIONS).map(|_| Vec::new()).collect();
        }
    }

    /// Switches from worker-local hash table to 64 columnar radix partitions, flushing
    /// accumulated partial states into the partitions and spilling if under memory pressure.
    fn transition_to_partitioned(
        &mut self,
        chunker: &mut BudgetChunker<'_>,
        spilled_counter: &AtomicU64,
    ) -> Result<(), EngineError> {
        if self.partitioned {
            return Ok(());
        }
        self.partitioned = true;
        self.ensure_partitions();
        if let Some(mut table) = self.local.take() {
            let recs = table.drain_to_records();
            drop(table);
            // Release local HT reservation before staging into partitions.
            chunker.set_usage(0)?;
            for rec in recs {
                let p = (rec.hash >> 58) as usize;
                self.staging_bytes = self.staging_bytes.saturating_add(rec.estimated_bytes());
                self.partitions[p].push_partial(rec);
            }
            self.track_or_spill_staging(chunker, spilled_counter)?;
        }
        Ok(())
    }

    fn track_or_spill_staging(
        &mut self,
        chunker: &mut BudgetChunker<'_>,
        spilled_counter: &AtomicU64,
    ) -> Result<(), EngineError> {
        let over_budget = chunker.set_usage(self.staging_bytes).is_err();
        let under_pressure = chunker.pool().is_under_pressure();
        if over_budget || (under_pressure && self.staging_bytes > 0) {
            if let Some(spill_io) = chunker.pool().spill_io().cloned() {
                // Spill all non-empty partitions to sorted runs and reclaim staging memory!
                for p in 0..NUM_PARTITIONS {
                    if !self.partitions[p].is_empty() {
                        let mut recs =
                            self.partitions[p].drain_to_records(&self.key_types, &self.agg_kinds);
                        let run = write_sorted_spill_run(&mut recs, &spill_io, spilled_counter)?;
                        self.spilled_runs[p].push(run);
                    }
                }
                self.staging_bytes = 0;
                chunker.set_usage(0)?;
            } else if over_budget {
                return Err(EngineError::OutOfMemory);
            }
        }
        Ok(())
    }

    pub(crate) fn consume_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        spec: &AggregateSpec,
        seed: u64,
        chunker: &mut BudgetChunker<'_>,
        spilled_counter: &AtomicU64,
    ) -> Result<(), EngineError> {
        if batch.is_empty() {
            return Ok(());
        }
        if !self.partitioned {
            if let Some(table) = self.local.as_mut() {
                table.consume_batch(batch, &mut self.group_ids_scratch);
                let est = table.estimated_bytes();
                let over_budget = chunker.set_usage(est).is_err();
                let under_pressure = chunker.pool().is_under_pressure();
                let over_limit = table.num_groups() > self.local_ht_limit;
                if over_budget && chunker.pool().spill_io().is_none() {
                    return Err(EngineError::OutOfMemory);
                }
                if over_limit || over_budget || under_pressure {
                    self.transition_to_partitioned(chunker, spilled_counter)?;
                }
            }
            return Ok(());
        }

        // Radix-partitioned path: vectorized column-at-a-time scatter into 64 partitions.
        let added = scatter_batch_to_partitions(
            batch,
            spec,
            seed,
            &mut self.partitions,
            &mut self.hashes_scratch,
        );
        self.staging_bytes = self.staging_bytes.saturating_add(added);
        self.track_or_spill_staging(chunker, spilled_counter)?;
        Ok(())
    }
}

/// Finalizes all workers' [`WorkerGroupedState`]s into output [`OwnedBatch`]es, running parallel
/// partition merge when radix partitioning was triggered or falling back to bounded-memory
/// external sort-merge when spill runs exist or memory pressure occurs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn merge_grouped_workers(
    mut workers: Vec<WorkerGroupedState>,
    spec: &AggregateSpec,
    input_schema: &[LogicalType],
    out_schema: &[LogicalType],
    seed: u64,
    budget: &BudgetPool,
    spilled_counter: &AtomicU64,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, EngineError> {
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    if workers.is_empty() {
        return Ok(Vec::new());
    }

    let any_partitioned = workers.iter().any(|w| w.partitioned);
    let any_spilled = workers
        .iter()
        .any(|w| w.spilled_runs.iter().any(|r| !r.is_empty()));

    // Fast path: every worker stayed in its local hash table and nothing spilled.
    if !any_partitioned && !any_spilled {
        if workers.len() == 1 {
            let table = workers.pop().and_then(|w| w.local);
            return Ok(table.map_or_else(Vec::new, |t| t.into_batches(out_schema)));
        }
        // Merge all worker local tables into worker 0's local table.
        let mut iter = workers.into_iter();
        let mut target = iter.next().unwrap().local.unwrap();
        let mut chunker = budget.chunker();
        let mut exceeded_for_spill = false;
        let mut leftover_records: Vec<PartialRecord> = Vec::new();

        for mut w in iter {
            if let Some(mut tbl) = w.local.take() {
                let recs = tbl.drain_to_records();
                if !exceeded_for_spill {
                    for r in recs {
                        target.merge_partial(&r);
                    }
                    let est = target.estimated_bytes();
                    if chunker.set_usage(est).is_err() || budget.is_under_pressure() {
                        if budget.spill_io().is_some() {
                            exceeded_for_spill = true;
                        } else if chunker.set_usage(est).is_err() {
                            return Err(EngineError::OutOfMemory);
                        }
                    }
                } else {
                    leftover_records.extend(recs);
                }
            }
        }

        if !exceeded_for_spill {
            return Ok(target.into_batches(out_schema));
        }
        // Spill-merge fallback if combining worker tables exceeded tight memory limit.
        let spill_io = budget.spill_io().cloned().ok_or(EngineError::OutOfMemory)?;
        let mut r1 = target.drain_to_records();
        drop(target);
        chunker.release_all();
        let mut runs = Vec::new();
        if !r1.is_empty() {
            runs.push(write_sorted_spill_run(&mut r1, &spill_io, spilled_counter)?);
        }
        if !leftover_records.is_empty() {
            runs.push(write_sorted_spill_run(
                &mut leftover_records,
                &spill_io,
                spilled_counter,
            )?);
        }
        return external_sort_merge_runs(&runs, out_schema, spec.group_by.len());
    }

    // Radix-partitioned / spill merge path: zero-copy O(1) handoff of per-partition staged chunks
    // across workers without serial row copying.
    let key_types: Vec<LogicalType> = spec
        .group_by
        .iter()
        .map(|&c| unwrap_dict_type(&input_schema[c]))
        .collect();
    let mut agg_kinds = Vec::with_capacity(spec.aggs.len());
    for &op in &spec.aggs {
        agg_kinds.push(agg_state_kind(op, input_schema)?);
    }

    let mut part_chunks: Vec<Vec<StagedPartition>> =
        (0..NUM_PARTITIONS).map(|_| Vec::new()).collect();
    let mut part_partials: Vec<Vec<PartialRecord>> =
        (0..NUM_PARTITIONS).map(|_| Vec::new()).collect();
    let mut part_runs: Vec<Vec<SpillRun>> = (0..NUM_PARTITIONS).map(|_| Vec::new()).collect();

    for mut w in workers {
        if let Some(mut tbl) = w.local.take() {
            for rec in tbl.drain_to_records() {
                let p = (rec.hash >> 58) as usize;
                part_partials[p].push(rec);
            }
        }
        for (p, chunk) in w.partitions.into_iter().enumerate() {
            if !chunk.is_empty() {
                part_chunks[p].push(chunk);
            }
        }
        for (p, runs) in w.spilled_runs.into_iter().enumerate() {
            part_runs[p].extend(runs);
        }
    }

    type PartitionWork = Option<(Vec<StagedPartition>, Vec<PartialRecord>, Vec<SpillRun>)>;
    type PartitionOut = Option<Result<Vec<OwnedBatch>, EngineError>>;

    // Wrap per-partition work in `SyncLock` slots so workers claim disjoint `p in 0..64` lock-free.
    let part_work: Vec<SyncLock<PartitionWork>> = part_chunks
        .into_iter()
        .zip(part_partials)
        .zip(part_runs)
        .map(|((chunks, partials), runs)| {
            if chunks.is_empty() && partials.is_empty() && runs.is_empty() {
                SyncLock::new(None)
            } else {
                SyncLock::new(Some((chunks, partials, runs)))
            }
        })
        .collect();

    let part_outputs: SyncLock<Vec<PartitionOut>> =
        SyncLock::new((0..NUM_PARTITIONS).map(|_| None).collect());

    let merge_one_partition = |p: usize| -> Result<Vec<OwnedBatch>, EngineError> {
        let Some((mut chunks, mut partials, mut runs)) = part_work[p].with(Option::take) else {
            return Ok(Vec::new());
        };
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }

        // If this partition already has spilled runs, spill any remaining in-memory staged chunks
        // and partial records as one final run and run bounded-memory k-way external sort-merge.
        if !runs.is_empty() {
            let spill_io = budget.spill_io().cloned().ok_or(EngineError::OutOfMemory)?;
            for chunk in &mut chunks {
                partials.extend(chunk.drain_to_records(&key_types, &agg_kinds));
            }
            if !partials.is_empty() {
                runs.push(write_sorted_spill_run(
                    &mut partials,
                    &spill_io,
                    spilled_counter,
                )?);
            }
            return external_sort_merge_runs(&runs, out_schema, spec.group_by.len());
        }

        // Build a compact L2-resident partition HT, consuming staged chunks vectorially without
        // re-hashing, falling back to external spill merge on memory pressure or skew.
        let mut table = LocalTable::new(spec, input_schema, seed)?;
        let mut chunker = budget.chunker();
        let mut group_ids = Vec::with_capacity(BATCH_SIZE);

        let spill_remaining = |mut table: LocalTable,
                               mut chunker: BudgetChunker<'_>,
                               mut rem_partials: Vec<PartialRecord>,
                               rem_chunks: &mut [StagedPartition]|
         -> Result<Vec<OwnedBatch>, EngineError> {
            let spill_io = budget.spill_io().cloned().ok_or(EngineError::OutOfMemory)?;
            let mut r1 = table.drain_to_records();
            drop(table);
            chunker.release_all();
            let mut spill_runs = Vec::new();
            if !r1.is_empty() {
                spill_runs.push(write_sorted_spill_run(&mut r1, &spill_io, spilled_counter)?);
            }
            for ch in rem_chunks {
                rem_partials.extend(ch.drain_to_records(&key_types, &agg_kinds));
            }
            if !rem_partials.is_empty() {
                spill_runs.push(write_sorted_spill_run(
                    &mut rem_partials,
                    &spill_io,
                    spilled_counter,
                )?);
            }
            external_sort_merge_runs(&spill_runs, out_schema, spec.group_by.len())
        };

        for (idx, rec) in partials.iter().enumerate() {
            table.merge_partial(rec);
            if (idx & 255) == 255 {
                let est = table.estimated_bytes();
                let over = chunker.set_usage(est).is_err();
                if over || budget.is_under_pressure() {
                    if budget.spill_io().is_some() {
                        let rest = partials.split_off(idx + 1);
                        return spill_remaining(table, chunker, rest, &mut chunks);
                    } else if over {
                        return Err(EngineError::OutOfMemory);
                    }
                }
            }
        }
        drop(partials);

        let mut chunk_iter = chunks.into_iter();
        while let Some(chunk) = chunk_iter.next() {
            for rec in &chunk.partials {
                table.merge_partial(rec);
            }
            table.consume_staged(&chunk, &mut group_ids);
            drop(chunk);
            let est = table.estimated_bytes();
            let over = chunker.set_usage(est).is_err();
            if over || budget.is_under_pressure() {
                if budget.spill_io().is_some() {
                    let mut rem_chunks: Vec<StagedPartition> = chunk_iter.collect();
                    return spill_remaining(table, chunker, Vec::new(), &mut rem_chunks);
                } else if over {
                    return Err(EngineError::OutOfMemory);
                }
            }
        }

        let est = table.estimated_bytes();
        if chunker.set_usage(est).is_err() {
            if budget.spill_io().is_some() {
                return spill_remaining(table, chunker, Vec::new(), &mut []);
            }
            return Err(EngineError::OutOfMemory);
        }
        Ok(table.into_batches(out_schema))
    };

    let n_workers = budget.recommended_workers(exec.parallelism().min(NUM_PARTITIONS));
    if n_workers <= 1 {
        let mut all = Vec::new();
        for p in 0..NUM_PARTITIONS {
            if cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            all.extend(merge_one_partition(p)?);
        }
        for (seq, b) in all.iter_mut().enumerate() {
            b.batch_seq = seq as u64;
        }
        return Ok(all);
    }

    let next_part = AtomicUsize::new(0);
    exec.run_parallel(n_workers, &|_wid, _active| loop {
        if cancel.is_cancelled() {
            break;
        }
        let p = next_part.fetch_add(1, AtomicOrdering::Relaxed);
        if p >= NUM_PARTITIONS {
            break;
        }
        let res = merge_one_partition(p);
        part_outputs.with(|slots| {
            slots[p] = Some(res);
        });
    });

    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }

    let mut all = Vec::new();
    for res in part_outputs.into_inner().into_iter().flatten() {
        all.extend(res?);
    }
    for (seq, b) in all.iter_mut().enumerate() {
        b.batch_seq = seq as u64;
    }
    Ok(all)
}

/// Runs hash aggregation directly over a slice of in-memory [`VectorBatch`]es.
pub fn aggregate_batches(
    batches: &[VectorBatch<'_>],
    input_schema: &[LogicalType],
    spec: &AggregateSpec,
    budget: &BudgetPool,
    hash_seed: u64,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<(Vec<OwnedBatch>, u64), EngineError> {
    let out_schema = aggregate_output_schema(input_schema, spec)?;
    if spec.group_by.is_empty() {
        let mut st = UngroupedState::new(&spec.aggs, input_schema)?;
        for b in batches {
            if cancel.is_cancelled() {
                return Err(EngineError::Cancelled);
            }
            st.consume_batch(b);
        }
        return Ok((vec![st.finish(&out_schema)], 0));
    }

    let spilled = AtomicU64::new(0);
    let mut worker = WorkerGroupedState::new(spec, input_schema, hash_seed, LOCAL_HT_LIMIT)?;
    let mut chunker = budget.chunker();
    for b in batches {
        if cancel.is_cancelled() {
            return Err(EngineError::Cancelled);
        }
        worker.consume_batch(b, spec, hash_seed, &mut chunker, &spilled)?;
    }
    drop(chunker);

    let out = merge_grouped_workers(
        vec![worker],
        spec,
        input_schema,
        &out_schema,
        hash_seed,
        budget,
        &spilled,
        exec,
        cancel,
    )?;
    Ok((out, spilled.load(AtomicOrdering::Relaxed)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::{InlineExecutor, MemSpillIo, NeverCancel, SpillIo};
    use crate::model::columnar::{ColumnVector, ScalarValue, StringView};
    use alloc::sync::Arc;

    fn make_i64_f64_batch(keys: &[Option<i64>], vals: &[Option<f64>]) -> OwnedBatch {
        let n = keys.len();
        let mut b = VectorBatch::new_with_schema(&[LogicalType::Int64, LogicalType::Float64], n);
        let mut kbm = ValidityBitmap::all_valid(n);
        let mut k_null = false;
        let mut vbm = ValidityBitmap::all_valid(n);
        let mut v_null = false;
        if let ColumnData::FlatI64(kv) = &mut b.columns[0].data {
            for (i, k) in keys.iter().enumerate() {
                match k {
                    Some(x) => kv.push(*x),
                    None => {
                        kv.push(0);
                        kbm.set_null(i);
                        k_null = true;
                    }
                }
            }
        }
        if let ColumnData::FlatF64(vv) = &mut b.columns[1].data {
            for (i, v) in vals.iter().enumerate() {
                match v {
                    Some(x) => vv.push(*x),
                    None => {
                        vv.push(0.0);
                        vbm.set_null(i);
                        v_null = true;
                    }
                }
            }
        }
        b.columns[0].validity = k_null.then_some(kbm);
        b.columns[1].validity = v_null.then_some(vbm);
        b.raw_len = n;
        b
    }

    #[test]
    fn ungrouped_empty_and_4way_non_null() {
        let schema = [LogicalType::Int64, LogicalType::Float64];
        let spec = AggregateSpec {
            group_by: Vec::new(),
            aggs: vec![
                AggOp::CountStar,
                AggOp::Count(0),
                AggOp::Sum(0),
                AggOp::Avg(1),
                AggOp::Min(0),
                AggOp::Max(1),
            ],
        };
        let budget = BudgetPool::new(1 << 20, None);

        // Empty ungrouped input -> 1 row with Count=0, Sum/Avg/Min/Max=NULL.
        let (empty_out, _) = aggregate_batches(
            &[],
            &schema,
            &spec,
            &budget,
            42,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(empty_out.len(), 1);
        assert_eq!(empty_out[0].len(), 1);
        assert_eq!(
            empty_out[0].columns[0].slice_row_scalar(0, &empty_out[0].buffers),
            ScalarValue::Int64(0)
        );
        assert_eq!(
            empty_out[0].columns[2].slice_row_scalar(0, &empty_out[0].buffers),
            ScalarValue::Null
        );

        let keys: Vec<Option<i64>> = (1..=100).map(Some).collect();
        let vals: Vec<Option<f64>> = (1..=100).map(|x| Some(x as f64 * 0.5)).collect();
        let batch = make_i64_f64_batch(&keys, &vals);
        let (out, _) = aggregate_batches(
            &[batch],
            &schema,
            &spec,
            &budget,
            42,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(
            out[0].columns[0].slice_row_scalar(0, &out[0].buffers),
            ScalarValue::Int64(100)
        );
        assert_eq!(
            out[0].columns[2].slice_row_scalar(0, &out[0].buffers),
            ScalarValue::Int128(5050)
        );
        assert_eq!(
            out[0].columns[3].slice_row_scalar(0, &out[0].buffers),
            ScalarValue::Float64(25.25)
        );
        assert_eq!(
            out[0].columns[4].slice_row_scalar(0, &out[0].buffers),
            ScalarValue::Int64(1)
        );
        assert_eq!(
            out[0].columns[5].slice_row_scalar(0, &out[0].buffers),
            ScalarValue::Float64(50.0)
        );
    }

    #[test]
    fn grouped_null_nan_neg_zero_and_oom_without_spill() {
        let schema = [LogicalType::Float64, LogicalType::Int64];
        let mut b = VectorBatch::new_with_schema(&schema, 8);
        if let ColumnData::FlatF64(k) = &mut b.columns[0].data {
            k.extend_from_slice(&[
                -0.0,
                0.0,
                f64::NAN,
                f64::from_bits(0xffff_ffff_ffff_ffff), // negative NaN
                0.0,                                   // NULL slot
                0.0,                                   // NULL slot
            ]);
        }
        let mut bm = ValidityBitmap::all_valid(6);
        bm.set_null(4);
        bm.set_null(5);
        b.columns[0].validity = Some(bm);
        if let ColumnData::FlatI64(v) = &mut b.columns[1].data {
            v.extend_from_slice(&[1, 2, 10, 20, 100, 200]);
        }
        b.raw_len = 6;

        let spec = AggregateSpec {
            group_by: vec![0],
            aggs: vec![AggOp::CountStar, AggOp::Sum(1)],
        };
        let budget = BudgetPool::new(1 << 20, None);
        let (out, _) = aggregate_batches(
            &[b.clone()],
            &schema,
            &spec,
            &budget,
            7,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let total_groups: usize = out.iter().map(VectorBatch::len).sum();
        // Exactly 3 groups: +0.0 (sum 3), NaN (sum 30), NULL (sum 300).
        assert_eq!(total_groups, 3);

        // Tiny budget without SpillIo must return OutOfMemory.
        let tiny = BudgetPool::new(128, None);
        let err = aggregate_batches(
            &[b],
            &schema,
            &spec,
            &tiny,
            7,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap_err();
        assert_eq!(err, EngineError::OutOfMemory);
    }

    #[test]
    fn grouped_spill_and_identical_key_skew_fallback_parity() {
        // Skewed identical key (key = 42) + distinct keys split across batches so tight budget
        // forces spills + external k-way merge (smaller row count under Miri for speed).
        let (num_chunks, per_chunk, tight_limit) = if cfg!(miri) {
            (4usize, 100usize, 4 * 1024)
        } else {
            (8usize, 500usize, 24 * 1024)
        };
        let total_rows = num_chunks * per_chunk;
        let expected_groups = 1 + total_rows / 2;

        let schema = [LogicalType::Int64, LogicalType::Float64];
        let mut batches = Vec::new();
        for chunk in 0..num_chunks {
            let mut ks = Vec::with_capacity(per_chunk);
            let mut vs = Vec::with_capacity(per_chunk);
            for i in 0..per_chunk {
                let idx = chunk * per_chunk + i;
                let k = if idx % 2 == 0 {
                    42i64
                } else {
                    1000 + (idx as i64 / 2)
                };
                ks.push(Some(k));
                vs.push(Some((idx % 100) as f64));
            }
            batches.push(make_i64_f64_batch(&ks, &vs));
        }

        let spec = AggregateSpec {
            group_by: vec![0],
            aggs: vec![
                AggOp::CountStar,
                AggOp::Sum(1),
                AggOp::Min(1),
                AggOp::Max(1),
            ],
        };

        // Reference run with generous budget (no spill).
        let big_budget = BudgetPool::new(64 << 20, None);
        let (ref_batches, ref_spilled) = aggregate_batches(
            &batches,
            &schema,
            &spec,
            &big_budget,
            99,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(ref_spilled, 0);

        // Tight budget with MemSpillIo -> MUST spill and match reference bit-for-bit!
        let spill_io = Arc::new(MemSpillIo::new(32 << 20));
        let tight_budget = BudgetPool::new(tight_limit, Some(Arc::clone(&spill_io) as _));
        let (spill_batches, spilled_bytes) = aggregate_batches(
            &batches,
            &schema,
            &spec,
            &tight_budget,
            99,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert!(
            spilled_bytes > 0,
            "expected tight budget to spill bytes via MemSpillIo"
        );
        // All temporary spill handles must be cleaned up on completion!
        assert_eq!(spill_io.spill_bytes(), 0);
        assert_eq!(tight_budget.used(), 0);

        let collect = |bs: &[OwnedBatch]| -> Vec<(i64, i64, f64, f64, f64)> {
            let mut rows = Vec::new();
            for b in bs {
                for r in 0..b.len() {
                    let ScalarValue::Int64(k) = b.columns[0].slice_row_scalar(r, &b.buffers) else {
                        panic!("bad key");
                    };
                    let ScalarValue::Int64(c) = b.columns[1].slice_row_scalar(r, &b.buffers) else {
                        panic!("bad count");
                    };
                    let ScalarValue::Float64(s) = b.columns[2].slice_row_scalar(r, &b.buffers)
                    else {
                        panic!("bad sum");
                    };
                    let ScalarValue::Float64(mn) = b.columns[3].slice_row_scalar(r, &b.buffers)
                    else {
                        panic!("bad min");
                    };
                    let ScalarValue::Float64(mx) = b.columns[4].slice_row_scalar(r, &b.buffers)
                    else {
                        panic!("bad max");
                    };
                    rows.push((k, c, s, mn, mx));
                }
            }
            rows.sort_by_key(|r| r.0);
            rows
        };

        let ref_rows = collect(&ref_batches);
        let spill_rows = collect(&spill_batches);
        assert_eq!(ref_rows.len(), expected_groups);
        assert_eq!(ref_rows, spill_rows);
    }

    #[test]
    fn grouped_string_view_multi_key_and_dictionary_fast_path() {
        use alloc::boxed::Box;
        use alloc::string::String;

        let dict_ty = LogicalType::Dict {
            key_bits: 32,
            value_type: Box::new(LogicalType::Utf8),
        };
        let schema = [dict_ty.clone(), LogicalType::Int64];

        let mut arena = Vec::new();
        let long_a = b"long_dictionary_category_alpha_01";
        let long_b = b"long_dictionary_category_beta__02";
        let off_a = arena.len() as u32;
        arena.extend_from_slice(long_a);
        let off_b = arena.len() as u32;
        arena.extend_from_slice(long_b);

        let dict_vals = ColumnVector {
            logical_type: LogicalType::Utf8,
            data: ColumnData::StringView(vec![
                StringView::new_inline(b"short"),
                StringView::new_outline(long_a, 0, off_a),
                StringView::new_outline(long_b, 0, off_b),
            ]),
            validity: None,
        };
        let dict_col = ColumnVector {
            logical_type: dict_ty,
            data: ColumnData::Dictionary {
                keys: vec![0, 1, 2, 0, 1, 2, 1],
                values: Box::new(dict_vals),
            },
            validity: None,
        };
        let val_col = ColumnVector {
            logical_type: LogicalType::Int64,
            data: ColumnData::FlatI64(vec![10, 20, 30, 40, 50, 60, 70]),
            validity: None,
        };
        let batch = VectorBatch {
            columns: vec![dict_col, val_col],
            buffers: vec![BufferBacking::from_vec(arena)],
            sel: None,
            raw_len: 7,
            batch_seq: 0,
        };

        let spec = AggregateSpec {
            group_by: vec![0],
            aggs: vec![AggOp::CountStar, AggOp::Sum(1)],
        };
        let budget = BudgetPool::new(1 << 20, None);
        let (out, _) = aggregate_batches(
            &[batch],
            &schema,
            &spec,
            &budget,
            13,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();

        let mut rows = Vec::new();
        for b in &out {
            for r in 0..b.len() {
                let ScalarValue::Utf8(k) = b.columns[0].slice_row_scalar(r, &b.buffers) else {
                    panic!("expected utf8 key");
                };
                let ScalarValue::Int64(c) = b.columns[1].slice_row_scalar(r, &b.buffers) else {
                    panic!("expected count");
                };
                let ScalarValue::Int128(s) = b.columns[2].slice_row_scalar(r, &b.buffers) else {
                    panic!("expected sum");
                };
                rows.push((k, c, s));
            }
        }
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(
            rows,
            vec![
                (String::from("long_dictionary_category_alpha_01"), 3, 140),
                (String::from("long_dictionary_category_beta__02"), 2, 90),
                (String::from("short"), 2, 50),
            ]
        );
    }

    #[test]
    fn dictionary_fast_path_skips_unreferenced_entries_no_phantom_groups() {
        use alloc::boxed::Box;
        use alloc::string::String;

        let dict_ty = LogicalType::Dict {
            key_bits: 32,
            value_type: Box::new(LogicalType::Utf8),
        };
        let schema = [dict_ty.clone(), LogicalType::Int64];

        // Dictionary has 4 entries, but surviving compacted rows only reference codes 1 and 3.
        // Codes 0 and 2 have zero rows and must NOT produce phantom `COUNT(*) = 0` groups.
        let dict_vals = ColumnVector {
            logical_type: LogicalType::Utf8,
            data: ColumnData::StringView(vec![
                StringView::new_inline(b"unused_0"),
                StringView::new_inline(b"used_1"),
                StringView::new_inline(b"unused_2"),
                StringView::new_inline(b"used_3"),
            ]),
            validity: None,
        };
        let batch = VectorBatch {
            columns: vec![
                ColumnVector {
                    logical_type: dict_ty,
                    data: ColumnData::Dictionary {
                        keys: vec![1, 3, 1],
                        values: Box::new(dict_vals),
                    },
                    validity: None,
                },
                ColumnVector {
                    logical_type: LogicalType::Int64,
                    data: ColumnData::FlatI64(vec![10, 20, 30]),
                    validity: None,
                },
            ],
            buffers: Vec::new(),
            sel: None,
            raw_len: 3,
            batch_seq: 0,
        };

        let spec = AggregateSpec {
            group_by: vec![0],
            aggs: vec![AggOp::CountStar, AggOp::Sum(1)],
        };
        let budget = BudgetPool::new(1 << 20, None);
        let (out, _) = aggregate_batches(
            &[batch],
            &schema,
            &spec,
            &budget,
            7,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();

        let mut rows = Vec::new();
        for b in &out {
            for r in 0..b.len() {
                let ScalarValue::Utf8(k) = b.columns[0].slice_row_scalar(r, &b.buffers) else {
                    panic!("expected utf8 key");
                };
                let ScalarValue::Int64(c) = b.columns[1].slice_row_scalar(r, &b.buffers) else {
                    panic!("expected count");
                };
                let ScalarValue::Int128(s) = b.columns[2].slice_row_scalar(r, &b.buffers) else {
                    panic!("expected sum");
                };
                rows.push((k, c, s));
            }
        }
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(
            rows,
            vec![
                (String::from("used_1"), 2, 40),
                (String::from("used_3"), 1, 20),
            ]
        );
    }

    #[test]
    fn sum_date32_rejected_by_schema_validation() {
        let schema = [LogicalType::Date32];
        let spec = AggregateSpec {
            group_by: Vec::new(),
            aggs: vec![AggOp::Sum(0)],
        };
        assert!(matches!(
            aggregate_output_schema(&schema, &spec),
            Err(EngineError::TypeMismatch(_))
        ));
    }
}
