//! Bounded-heap TopK execution (`ORDER BY ... LIMIT k`).

use alloc::collections::BinaryHeap;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::ir::{CmpMode, SortKey};
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, LogicalType, OwnedBatch, ScalarValue, VectorBatch,
};

use super::super::EngineError;
use super::super::budget::MemoryReservation;
use super::super::unwrap_dict_type;
use super::gather::scalars_rows_to_owned_batch_with_budget;
use super::{check_sort_keys, cmp_col_row_vs_scalar, cmp_scalars};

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

    /// Consumes a batch into this worker's bounded TopK heap, enforcing any embedded
    /// [`MemoryReservation`].
    pub fn push_batch(&mut self, batch: &VectorBatch<'_>) -> Result<(), EngineError> {
        if self.limit == 0 || batch.is_empty() {
            return Ok(());
        }
        check_sort_keys(&self.keys, batch.columns.len())?;

        for i in 0..batch.len() {
            let phys = batch.sel.as_ref().map_or(i, |s| s[i] as usize);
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
            )?;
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
