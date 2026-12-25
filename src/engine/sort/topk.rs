//! Bounded-heap TopK execution (`ORDER BY ... LIMIT k`).

use alloc::collections::BinaryHeap;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::ir::{CmpMode, SortKey};
use crate::model::columnar::hash::{f64_to_minmax_u64, f64_to_sortable_u64};
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, ColumnData, LogicalType, OwnedBatch, ScalarValue, VectorBatch,
};

use super::super::EngineError;
use super::super::budget::MemoryReservation;
use super::super::unwrap_dict_type;
use super::gather::scalars_rows_to_owned_batch_with_budget;
use super::{check_sort_keys, cmp_col_row_vs_scalar, cmp_scalars, f64_sort_key};

#[derive(Debug, Clone)]
struct TopKEntry {
    row: Vec<ScalarValue>,
    keys: Arc<[SortKey]>,
    cmp_mode: CmpMode,
}

impl AsRef<[ScalarValue]> for TopKEntry {
    #[inline]
    fn as_ref(&self) -> &[ScalarValue] {
        &self.row
    }
}

impl PartialEq for TopKEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for TopKEntry {}
impl PartialOrd for TopKEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for TopKEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        for k in self.keys.iter() {
            let ord = cmp_scalars(&self.row[k.col], &other.row[k.col], k, self.cmp_mode);
            if ord != Ordering::Equal {
                return ord;
            }
        }
        Ordering::Equal
    }
}

#[inline]
fn topk_entry_bytes(row: &[ScalarValue]) -> usize {
    core::mem::size_of::<TopKEntry>().saturating_add(
        row.iter()
            .map(|val| {
                let extra = match val {
                    ScalarValue::Utf8(s) => s.len(),
                    ScalarValue::Binary(b) | ScalarValue::Variant(b) => b.len(),
                    _ => 0,
                };
                core::mem::size_of::<ScalarValue>().saturating_add(extra)
            })
            .fold(0usize, usize::saturating_add),
    )
}

#[inline(always)]
fn prefix4_be(b: &[u8]) -> u32 {
    let mut a = [0u8; 4];
    let n = b.len().min(4);
    a[..n].copy_from_slice(&b[..n]);
    u32::from_be_bytes(a)
}

#[derive(Clone, Copy)]
enum SingleKeyCutoff {
    I64(i64),
    U64(u64),
    I32(i32),
    F64(u64),
    BytesPrefix4(u32),
}

#[inline]
fn extract_single_cutoff(
    ty: &LogicalType,
    data: &ColumnData<'_>,
    worst_val: &ScalarValue,
    cmp_mode: CmpMode,
) -> Option<SingleKeyCutoff> {
    match (ty, data, worst_val) {
        (LogicalType::Int64, ColumnData::FlatI64(_), ScalarValue::Int64(v)) => {
            Some(SingleKeyCutoff::I64(*v))
        }
        (LogicalType::UInt64, ColumnData::FlatU64(_), ScalarValue::UInt64(v)) => {
            Some(SingleKeyCutoff::U64(*v))
        }
        (LogicalType::Int32, ColumnData::FlatI32(_), ScalarValue::Int32(v))
        | (LogicalType::Date32, ColumnData::FlatI32(_), ScalarValue::Date32(v)) => {
            Some(SingleKeyCutoff::I32(*v))
        }
        (LogicalType::Float64, ColumnData::FlatF64(_), ScalarValue::Float64(v)) => {
            Some(SingleKeyCutoff::F64(f64_sort_key(*v, cmp_mode)))
        }
        (LogicalType::Utf8, ColumnData::StringView { .. }, ScalarValue::Utf8(s)) => {
            Some(SingleKeyCutoff::BytesPrefix4(prefix4_be(s.as_bytes())))
        }
        (LogicalType::Binary, ColumnData::StringView { .. }, ScalarValue::Binary(b)) => {
            Some(SingleKeyCutoff::BytesPrefix4(prefix4_be(b.as_slice())))
        }
        _ => None,
    }
}

/// Per-worker bounded binary-heap TopK collector (`ORDER BY ... LIMIT k`).
///
/// Rejects worse rows directly against the heap root without allocating, keeping memory strictly
/// `O(limit)` per worker rather than materializing all `N` input rows. Optionally embeds an RAII
/// [`MemoryReservation`] so worker reservations remain accounted across scan-to-merge handoff.
#[derive(Debug)]
pub struct TopKCollector {
    schema: Vec<LogicalType>,
    keys: Arc<[SortKey]>,
    limit: usize,
    cmp_mode: CmpMode,
    heap: BinaryHeap<TopKEntry>,
    heap_bytes: usize,
    reservation: Option<MemoryReservation>,
}

impl TopKCollector {
    /// Creates a new bounded TopK collector retaining at most `limit` best rows.
    pub fn new(
        schema: Vec<LogicalType>,
        keys: Vec<SortKey>,
        limit: usize,
        cmp_mode: CmpMode,
    ) -> Result<Self, EngineError> {
        Self::new_with_opt_reservation(schema, keys, limit, cmp_mode, None)
    }

    /// Creates a new bounded TopK collector with an embedded RAII [`MemoryReservation`].
    pub fn with_reservation(
        schema: Vec<LogicalType>,
        keys: Vec<SortKey>,
        limit: usize,
        cmp_mode: CmpMode,
        reservation: MemoryReservation,
    ) -> Result<Self, EngineError> {
        Self::new_with_opt_reservation(schema, keys, limit, cmp_mode, Some(reservation))
    }

    fn new_with_opt_reservation(
        schema: Vec<LogicalType>,
        keys: Vec<SortKey>,
        limit: usize,
        cmp_mode: CmpMode,
        reservation: Option<MemoryReservation>,
    ) -> Result<Self, EngineError> {
        check_sort_keys(&keys, schema.len())?;
        Ok(Self {
            schema: schema.iter().map(unwrap_dict_type).collect(),
            keys: Arc::from(keys),
            limit,
            cmp_mode,
            heap: BinaryHeap::with_capacity(limit.min(4096) + 1),
            heap_bytes: 0,
            reservation,
        })
    }

    #[inline]
    fn push_entry(&mut self, entry: TopKEntry, already_better: bool) -> Result<(), EngineError> {
        let entry_bytes = topk_entry_bytes(&entry.row);
        if self.heap.len() < self.limit {
            let next_bytes = self.heap_bytes.saturating_add(entry_bytes);
            if let Some(res) = self.reservation.as_mut() {
                res.set_usage(next_bytes)?;
            }
            self.heap.push(entry);
            self.heap_bytes = next_bytes;
        } else if let Some(mut top) = self.heap.peek_mut()
            && (already_better || entry < *top)
        {
            let next_bytes = self
                .heap_bytes
                .saturating_sub(topk_entry_bytes(&top.row))
                .saturating_add(entry_bytes);
            if let Some(res) = self.reservation.as_mut()
                && next_bytes > self.heap_bytes
            {
                res.set_usage(next_bytes)?;
            }
            *top = entry;
            self.heap_bytes = next_bytes;
        }
        Ok(())
    }

    #[inline]
    fn push_row_from_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        phys: usize,
    ) -> Result<(), EngineError> {
        let row = batch
            .columns
            .iter()
            .map(|c| c.slice_row_typed_scalar(phys))
            .collect();
        self.push_entry(
            TopKEntry {
                row,
                keys: Arc::clone(&self.keys),
                cmp_mode: self.cmp_mode,
            },
            true,
        )
    }

    /// Consumes a batch into this worker's bounded TopK heap, enforcing any embedded
    /// [`MemoryReservation`].
    pub fn push_batch(&mut self, batch: &VectorBatch<'_>) -> Result<(), EngineError> {
        if self.limit == 0 || batch.is_empty() {
            return Ok(());
        }
        check_sort_keys(&self.keys, batch.columns.len())?;

        let n = batch.len();
        let sel = batch.sel.as_deref();

        // Register-cached single-key non-null reject fast path.
        if self.keys.len() == 1 {
            let k0 = self.keys[0];
            let col = &batch.columns[k0.col];
            if col.is_fast_all_valid() {
                let desc = k0.descending;
                let cmp_mode = self.cmp_mode;
                let mut cutoff = (self.heap.len() >= self.limit)
                    .then(|| self.heap.peek())
                    .flatten()
                    .and_then(|w| {
                        extract_single_cutoff(
                            &col.logical_type,
                            &col.data,
                            &w.row[k0.col],
                            cmp_mode,
                        )
                    });

                macro_rules! fast_scalar_loop {
                    ($vals:expr, $variant:ident, $map:expr) => {{
                        for i in 0..n {
                            let phys = sel.map_or(i, |s| s[i] as usize);
                            if let Some(SingleKeyCutoff::$variant(c)) = cutoff {
                                let v = ($map)($vals[phys]);
                                if if desc { v <= c } else { v >= c } {
                                    continue;
                                }
                            } else if self.heap.len() >= self.limit
                                && let Some(worst) = self.heap.peek()
                                && cmp_col_row_vs_scalar(
                                    col,
                                    phys,
                                    &worst.row[k0.col],
                                    &k0,
                                    self.cmp_mode,
                                ) != Ordering::Less
                            {
                                continue;
                            }
                            self.push_row_from_batch(batch, phys)?;
                            if self.heap.len() >= self.limit {
                                cutoff = self.heap.peek().and_then(|w| {
                                    extract_single_cutoff(
                                        &col.logical_type,
                                        &col.data,
                                        &w.row[k0.col],
                                        cmp_mode,
                                    )
                                });
                            }
                        }
                        if let Some(res) = self.reservation.as_mut() {
                            res.set_usage(self.heap_bytes)?;
                        }
                        return Ok(());
                    }};
                }

                match (&col.logical_type, &col.data) {
                    (LogicalType::Int64, ColumnData::FlatI64(vals)) => {
                        fast_scalar_loop!(vals, I64, |x| x);
                    }
                    (LogicalType::UInt64, ColumnData::FlatU64(vals)) => {
                        fast_scalar_loop!(vals, U64, |x| x);
                    }
                    (LogicalType::Int32 | LogicalType::Date32, ColumnData::FlatI32(vals)) => {
                        fast_scalar_loop!(vals, I32, |x| x);
                    }
                    (LogicalType::Float64, ColumnData::FlatF64(vals)) => match cmp_mode {
                        CmpMode::Sql3vl => fast_scalar_loop!(vals, F64, f64_to_minmax_u64),
                        CmpMode::JqTotalOrder => fast_scalar_loop!(vals, F64, f64_to_sortable_u64),
                    },
                    (
                        LogicalType::Utf8 | LogicalType::Binary,
                        ColumnData::StringView { views, buffers },
                    ) => {
                        for i in 0..n {
                            let phys = sel.map_or(i, |s| s[i] as usize);
                            if let Some(SingleKeyCutoff::BytesPrefix4(c_p4)) = cutoff {
                                let sv = views[phys];
                                let r_p4 = u32::from_be_bytes(sv.prefix());
                                if if desc { r_p4 < c_p4 } else { r_p4 > c_p4 } {
                                    continue;
                                }
                                if r_p4 == c_p4
                                    && let Some(worst) = self.heap.peek()
                                {
                                    let w_bytes = match &worst.row[k0.col] {
                                        ScalarValue::Utf8(s) => s.as_bytes(),
                                        ScalarValue::Binary(b) => b.as_slice(),
                                        _ => &[],
                                    };
                                    let r_bytes = sv.as_bytes(buffers);
                                    if if desc {
                                        r_bytes <= w_bytes
                                    } else {
                                        r_bytes >= w_bytes
                                    } {
                                        continue;
                                    }
                                }
                            } else if self.heap.len() >= self.limit
                                && let Some(worst) = self.heap.peek()
                                && cmp_col_row_vs_scalar(
                                    col,
                                    phys,
                                    &worst.row[k0.col],
                                    &k0,
                                    self.cmp_mode,
                                ) != Ordering::Less
                            {
                                continue;
                            }
                            self.push_row_from_batch(batch, phys)?;
                            if self.heap.len() >= self.limit {
                                cutoff = self.heap.peek().and_then(|w| {
                                    extract_single_cutoff(
                                        &col.logical_type,
                                        &col.data,
                                        &w.row[k0.col],
                                        cmp_mode,
                                    )
                                });
                            }
                        }
                        if let Some(res) = self.reservation.as_mut() {
                            res.set_usage(self.heap_bytes)?;
                        }
                        return Ok(());
                    }
                    _ => {}
                }
            }
        }

        for i in 0..n {
            let phys = sel.map_or(i, |s| s[i] as usize);
            if self.heap.len() >= self.limit
                && let Some(worst) = self.heap.peek()
            {
                let ord = self
                    .keys
                    .iter()
                    .find_map(|k| {
                        let o = cmp_col_row_vs_scalar(
                            &batch.columns[k.col],
                            phys,
                            &worst.row[k.col],
                            k,
                            self.cmp_mode,
                        );
                        (o != Ordering::Equal).then_some(o)
                    })
                    .unwrap_or(Ordering::Equal);
                if ord != Ordering::Less {
                    continue;
                }
            }

            self.push_row_from_batch(batch, phys)?;
        }

        if let Some(res) = self.reservation.as_mut() {
            res.set_usage(self.heap_bytes)?;
        }
        Ok(())
    }

    /// Merges another worker's [`TopKCollector`] into `self`, preserving the top `limit` rows.
    pub fn merge(&mut self, other: Self) {
        let _ = self.merge_checked(other);
    }

    /// Merges another worker's [`TopKCollector`] into `self`, enforcing any embedded
    /// [`MemoryReservation`].
    pub(crate) fn merge_checked(&mut self, other: Self) -> Result<(), EngineError> {
        if self.limit == 0 {
            return Ok(());
        }
        for entry in other.heap {
            self.push_entry(entry, false)?;
        }
        if let Some(res) = self.reservation.as_mut() {
            res.set_usage(self.heap_bytes)?;
        }
        Ok(())
    }

    /// Emits the final sorted `<= limit` rows as [`OwnedBatch`]es, tracking newly allocated
    /// string backing buffers against `budget` when provided.
    pub(crate) fn finish_with_budget(
        self,
        budget: Option<&Arc<dyn BudgetAccount>>,
    ) -> Result<Vec<OwnedBatch>, EngineError> {
        let sorted = self.heap.into_sorted_vec();
        if sorted.is_empty() {
            return Ok(Vec::new());
        }
        let mut out_batches = Vec::with_capacity(sorted.len().div_ceil(BATCH_SIZE));
        for (seq, chunk) in sorted.chunks(BATCH_SIZE).enumerate() {
            out_batches.push(scalars_rows_to_owned_batch_with_budget(
                chunk,
                &self.schema,
                seq as u64,
                budget,
            )?);
        }
        Ok(out_batches)
    }

    /// Emits the final sorted `<= limit` rows as [`OwnedBatch`]es.
    #[must_use]
    pub fn finish(self) -> Vec<OwnedBatch> {
        self.finish_with_budget(None)
            .expect("untracked TopK finish cannot fail")
    }
}

/// Computes the sorted top `limit` rows across `batches` using a bounded `O(limit)` heap.
pub fn topk_batches(
    batches: &[VectorBatch<'_>],
    keys: &[SortKey],
    limit: usize,
    cmp_mode: CmpMode,
) -> Result<Vec<OwnedBatch>, EngineError> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    let Some(first) = batches.iter().find(|b| !b.columns.is_empty()) else {
        return Ok(Vec::new());
    };
    let schema: Vec<LogicalType> = first
        .columns
        .iter()
        .map(|c| c.logical_type.clone())
        .collect();
    let mut collector = TopKCollector::new(schema, keys.to_vec(), limit, cmp_mode)?;
    for b in batches {
        collector.push_batch(b)?;
    }
    Ok(collector.finish())
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::model::columnar::{
        BufferBacking, BufferBackingList, ColumnVector, StringView, ValidityBitmap,
    };

    #[test]
    fn topk_single_key_cutoff_matches_full_sort_across_types() {
        let n = 200usize;
        let i64s: Vec<i64> = (0..n).map(|i| ((i * 73 + 19) % 137) as i64 - 50).collect();
        let f64s: Vec<f64> = (0..n)
            .map(|i| {
                if i == 17 {
                    f64::NAN
                } else if i == 33 {
                    -0.0
                } else {
                    ((i * 41 + 7) % 97) as f64 * 0.5 - 20.0
                }
            })
            .collect();
        let mut arena = Vec::new();
        let mut views = Vec::with_capacity(n);
        for i in 0..n {
            let s = alloc::format!("k{:02}_suffix_{:04}", (i * 13) % 11, (i * 37) % 199);
            if let Some(sv) = StringView::try_new_inline(s.as_bytes()) {
                views.push(sv);
            } else {
                let off = arena.len() as u32;
                arena.extend_from_slice(s.as_bytes());
                views.push(StringView::new_outline(s.as_bytes(), 0, off));
            }
        }
        let batch = VectorBatch::dense(
            vec![
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(i64s)),
                ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(f64s)),
                ColumnVector::new(
                    LogicalType::Utf8,
                    ColumnData::StringView {
                        views,
                        buffers: BufferBackingList::One(BufferBacking::from_vec(arena)),
                    },
                ),
            ],
            n,
            0,
        );
        // Also prepend a batch containing NULLs to verify NULL worst-cutoff fallback.
        let mut bm = ValidityBitmap::all_valid(2);
        bm.set_null(0);
        let null_batch = VectorBatch::dense(
            vec![
                ColumnVector::with_validity(
                    LogicalType::Int64,
                    ColumnData::FlatI64(alloc::vec![0, 5]),
                    Some(bm.clone()),
                ),
                ColumnVector::with_validity(
                    LogicalType::Float64,
                    ColumnData::FlatF64(alloc::vec![0.0, 1.0]),
                    Some(bm.clone()),
                ),
                ColumnVector::with_validity(
                    LogicalType::Utf8,
                    ColumnData::StringView {
                        views: alloc::vec![StringView::EMPTY, StringView::new_inline(b"k05_a")],
                        buffers: BufferBackingList::Empty,
                    },
                    Some(bm),
                ),
            ],
            2,
            0,
        );

        for col in [0usize, 1, 2] {
            for desc in [false, true] {
                for nulls_first in [false, true] {
                    let key = SortKey {
                        col,
                        descending: desc,
                        nulls_first,
                    };
                    let got = topk_batches(
                        &[null_batch.clone(), batch.clone()],
                        &[key],
                        7,
                        CmpMode::Sql3vl,
                    )
                    .unwrap();
                    let mut all_vals: Vec<ScalarValue> = [&null_batch, &batch]
                        .iter()
                        .flat_map(|b| {
                            (0..b.len()).map(|r| b.columns[col].slice_row_typed_scalar(r))
                        })
                        .collect();
                    all_vals.sort_by(|a, b| cmp_scalars(a, b, &key, CmpMode::Sql3vl));
                    all_vals.truncate(7);
                    let got_vals: Vec<ScalarValue> = got
                        .iter()
                        .flat_map(|b| {
                            (0..b.len()).map(|r| b.columns[col].slice_row_typed_scalar(r))
                        })
                        .collect();
                    assert_eq!(got_vals.len(), all_vals.len());
                    for (g, w) in got_vals.iter().zip(all_vals.iter()) {
                        assert_eq!(
                            cmp_scalars(g, w, &key, CmpMode::Sql3vl),
                            Ordering::Equal,
                            "TopK mismatch col={col} desc={desc} nf={nulls_first}: got={got_vals:?} want={all_vals:?}"
                        );
                    }
                }
            }
        }
    }
}
