//! Parallel morsel Parquet reader with coalesced [`ReadAt`] fetches, dictionary predicate
//! pushdown, late materialization, and zero-copy [`StringView`] page sharing.

mod cursor;
mod metadata;
mod page;

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::host::{CancelToken, Executor, ReadAt, SyncLock};
use crate::io::compress::BlockDecompressor;
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, LogicalType, OwnedBatch, ScanPredicate, ValidityBitmap, VectorBatch,
    eval_column_predicate,
};

use super::DEFAULT_MAX_PAGE_BYTES;
use super::ParquetError;
use super::prune::{
    ColumnMeta, RowRange, intersect_row_ranges, prune_column_pages, row_group_may_match,
    split_row_ranges,
};
use super::thrift::{FileMetaData, OffsetIndex, PhysicalType};

use cursor::ColumnCursor;
use metadata::{
    FetchedSpan, MorselBytes, column_chunk_bounds, extract_flat_schema, fetch_coalesced_ranges,
    load_offset_index, load_page_indexes, ranges_overlap, read_footer,
};

/// Sub-morsel row targets for splitting large row groups in low-RG files.
const SUB_MORSEL_ROWS_SMALL: u64 = 65_536;
const SUB_MORSEL_ROWS_LARGE: u64 = 131_072;
/// Hard ceiling on sub-morsels created per row group so a corrupt/huge `RowGroup::num_rows`
/// header cannot trigger unbounded sub-morsel allocation.
const MAX_SUB_MORSELS_PER_RG: u64 = 1024;

/// Configuration options for [`ParquetSource::with_options`].
#[derive(Clone)]
pub struct ParquetReadOptions {
    /// Optional list of zero-based file leaf column indices to project (`None` = all columns).
    pub projection: Option<Vec<usize>>,
    /// Filter predicates pushed down to RowGroup stats, Page Index, dictionary codes, and batches.
    ///
    /// Each [`ScanPredicate::col`] indexes into the **projected** column list.
    pub predicates: Vec<ScanPredicate>,
    /// Optional memory-budget account attached to owned [`crate::model::columnar::TrackedBuf`]
    /// page allocations.
    pub budget: Option<Arc<dyn BudgetAccount>>,
    /// Maximum allowed decompressed page size in bytes (guards against decompression bombs).
    pub max_page_bytes: usize,
    /// Target worker parallelism used to decide whether low-RG files are split into page
    /// sub-morsels.
    pub target_parallelism: usize,
}

impl core::fmt::Debug for ParquetReadOptions {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ParquetReadOptions")
            .field("projection", &self.projection)
            .field("predicates", &self.predicates)
            .field("budget", &self.budget.is_some())
            .field("max_page_bytes", &self.max_page_bytes)
            .field("target_parallelism", &self.target_parallelism)
            .finish()
    }
}

impl Default for ParquetReadOptions {
    fn default() -> Self {
        Self {
            projection: None,
            predicates: Vec::new(),
            budget: None,
            max_page_bytes: DEFAULT_MAX_PAGE_BYTES,
            target_parallelism: 16,
        }
    }
}

/// Pruning counters accumulated while opening and planning a [`ParquetSource`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ParquetScanStats {
    /// Total row groups declared in the Parquet footer.
    pub row_groups_total: u64,
    /// Row groups skipped via RowGroup statistics or Page Index pruning.
    pub row_groups_pruned: u64,
    /// Total data pages inspected in Page Index (`ColumnIndex` / `OffsetIndex`) pruning.
    pub pages_total: u64,
    /// Data pages skipped via Page Index pruning without reading or decompressing them.
    pub pages_pruned: u64,
}

/// Claimed unit of parallel work inside a [`ParquetSource`].
#[derive(Debug)]
pub struct ParquetMorsel {
    morsel_idx: usize,
    rg_idx: usize,
    row_ranges: Vec<RowRange>,
    /// Index into `row_ranges`.
    range_idx: usize,
    /// Next row offset (relative to the row group) to decode within `row_ranges[range_idx]`.
    cur_row: u64,
    /// Monotonic local batch counter within this morsel (combined with `morsel_idx` for
    /// `batch_seq`).
    local_batch_idx: u32,
    /// Lazily initialized per-column cursors for this morsel.
    initialized: bool,
    /// Fetched coalesced byte spans (empty when `reader.as_slice()` is `Some`).
    fetched: Vec<FetchedSpan>,
    /// Per-projected-column decode cursor.
    cursors: Vec<ColumnCursor>,
}

/// Reusable worker-local scratch buffers shared across morsels and batches.
#[derive(Debug, Default)]
pub struct ParquetWorkerState {
    /// Reusable decompression buffer for fixed-width pages.
    decompress_scratch: Vec<u8>,
    /// Reusable codec decompressor (caches Zstandard context with `window_log_max(25)`).
    decompressor: BlockDecompressor,
    /// Reusable dictionary-code scratch buffer for `RLE_DICTIONARY` filter batches.
    code_scratch: Vec<u32>,
    /// Reusable selection vector scratch buffers for predicate evaluation.
    sel_a: Vec<u32>,
    sel_b: Vec<u32>,
    /// Reusable buffer for deferred dictionary filter codes per batch.
    deferred_dicts: Vec<Option<DeferredDictCol>>,
}

#[derive(Debug)]
struct DeferredDictCol {
    codes: Vec<u32>,
    validity: Option<ValidityBitmap>,
    raw_len: usize,
}

#[derive(Debug, Clone)]
struct PlannedMorsel {
    morsel_idx: usize,
    rg_idx: usize,
    row_ranges: Vec<RowRange>,
    offset_indices: Vec<Option<OffsetIndex>>,
}

/// `Send + Sync` parallel morsel Apache Parquet reader.
pub struct ParquetSource {
    reader: Arc<dyn ReadAt>,
    file_meta: FileMetaData,
    file_schema: Vec<ColumnMeta>,
    projection: Vec<usize>,
    projected_schema: Vec<ColumnMeta>,
    predicates: Vec<ScanPredicate>,
    /// Projected column indices referenced by at least one predicate (evaluated first).
    filter_cols: Vec<usize>,
    /// Projected column indices not referenced by any predicate (late-materialized).
    payload_cols: Vec<usize>,
    /// Predicates grouped per projected column index.
    preds_by_col: Vec<Vec<usize>>,
    budget: Option<Arc<dyn BudgetAccount>>,
    max_page_bytes: usize,
    morsels: Vec<PlannedMorsel>,
    next_morsel: AtomicUsize,
    stats: ParquetScanStats,
}

impl core::fmt::Debug for ParquetSource {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ParquetSource")
            .field("num_rows", &self.file_meta.num_rows)
            .field("num_row_groups", &self.file_meta.row_groups.len())
            .field("num_morsels", &self.morsels.len())
            .field("projected_cols", &self.projected_schema.len())
            .finish()
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ParquetSource>();
};

impl ParquetSource {
    /// Opens a Parquet file via a single 64 KiB tail footer read, resolves `projection`, prunes
    /// row groups and Page Index ranges against `predicates`, and plans parallel morsels.
    pub fn new(
        reader: Arc<dyn ReadAt>,
        projection: Option<&[usize]>,
        predicates: Vec<ScanPredicate>,
        budget: Option<Arc<dyn BudgetAccount>>,
    ) -> Result<Self, ParquetError> {
        Self::with_options(
            reader,
            ParquetReadOptions {
                projection: projection.map(<[usize]>::to_vec),
                predicates,
                budget,
                ..ParquetReadOptions::default()
            },
        )
    }

    /// Opens a Parquet file with full [`ParquetReadOptions`].
    pub fn with_options(
        reader: Arc<dyn ReadAt>,
        options: ParquetReadOptions,
    ) -> Result<Self, ParquetError> {
        let file_meta = read_footer(
            &*reader,
            options.projection.as_deref(),
            !options.predicates.is_empty(),
        )?;
        let (file_schema, leaf_max_rep) = extract_flat_schema(&file_meta.schema)?;

        let projection: Vec<usize> = match options.projection {
            Some(p) => p,
            None => (0..file_schema.len()).collect(),
        };
        let mut projected_schema = Vec::with_capacity(projection.len());
        for &file_col in &projection {
            let meta = file_schema
                .get(file_col)
                .ok_or(ParquetError::InvalidArgument(
                    "projection column index out of bounds",
                ))?;
            if leaf_max_rep[file_col] > 0 || meta.max_def_level > 1 {
                return Err(ParquetError::Unsupported(
                    "nested/repeated Parquet columns (max_rep_level > 0) are not yet supported",
                ));
            }
            if meta.physical_type == PhysicalType::Int96 {
                return Err(ParquetError::Unsupported(
                    "deprecated INT96 physical type is not supported",
                ));
            }
            projected_schema.push(meta.clone());
        }

        let mut preds_by_col: Vec<Vec<usize>> = vec![Vec::new(); projection.len()];
        for (pi, pred) in options.predicates.iter().enumerate() {
            let Some(slot) = preds_by_col.get_mut(pred.col) else {
                return Err(ParquetError::InvalidArgument(
                    "ScanPredicate column index out of projected bounds",
                ));
            };
            slot.push(pi);
        }
        let mut filter_cols = Vec::new();
        let mut payload_cols = Vec::new();
        for (p_col, preds) in preds_by_col.iter().enumerate() {
            if preds.is_empty() {
                payload_cols.push(p_col);
            } else {
                filter_cols.push(p_col);
            }
        }

        // Validate external column paths and run RowGroup + lazy Page Index pruning.
        let rg_total = file_meta.row_groups.len() as u64;
        let mut rg_pruned = 0u64;
        let mut pages_total = 0u64;
        let mut pages_pruned = 0u64;

        let mut surviving_rgs: Vec<(usize, Vec<RowRange>, Vec<Option<OffsetIndex>>)> = Vec::new();
        for (rg_idx, rg) in file_meta.row_groups.iter().enumerate() {
            if rg.num_rows <= 0 {
                rg_pruned += 1;
                continue;
            }
            if !options.predicates.is_empty()
                && !row_group_may_match(rg, &file_schema, &projection, &options.predicates)
            {
                rg_pruned += 1;
                continue;
            }
            // Validate projected column chunks exist and are not external files.
            for &file_col in &projection {
                let chunk = rg
                    .columns
                    .get(file_col)
                    .ok_or(ParquetError::Corrupt("RowGroup missing projected column"))?;
                if chunk.file_path.as_deref().is_some_and(|p| !p.is_empty()) {
                    return Err(ParquetError::Unsupported(
                        "external ColumnChunk file_path is not supported",
                    ));
                }
                if chunk.meta_data.is_none() {
                    return Err(ParquetError::Corrupt("ColumnChunk missing meta_data"));
                }
            }

            let rg_rows = rg.num_rows as u64;
            let mut surviving = vec![RowRange {
                start: 0,
                end: rg_rows,
            }];
            let mut offset_indices: Vec<Option<OffsetIndex>> = vec![None; projection.len()];

            // Lazy Page Index loading: ONLY read ColumnIndex / OffsetIndex when predicates exist.
            if !options.predicates.is_empty() {
                for &p_col in &filter_cols {
                    let file_col = projection[p_col];
                    let chunk = &rg.columns[file_col];
                    if let Some((ci, oi)) = load_page_indexes(&*reader, chunk)? {
                        let col_preds: Vec<&ScanPredicate> = preds_by_col[p_col]
                            .iter()
                            .map(|&pi| &options.predicates[pi])
                            .collect();
                        if let Some((col_ranges, p_tot, p_pruned)) = prune_column_pages(
                            &ci,
                            &oi,
                            rg_rows,
                            &projected_schema[p_col],
                            &col_preds,
                        ) {
                            pages_total += p_tot;
                            pages_pruned += p_pruned;
                            surviving = intersect_row_ranges(&surviving, &col_ranges);
                        }
                        offset_indices[p_col] = Some(oi);
                        if surviving.is_empty() {
                            break;
                        }
                    }
                }
                if surviving.is_empty() {
                    rg_pruned += 1;
                    continue;
                }
                // If pruning eliminated rows, also load OffsetIndex for payload columns so we skip
                // reading unreferenced payload pages.
                let surviving_rows: u64 = surviving.iter().map(|r| r.len()).sum();
                if surviving_rows < rg_rows {
                    for &p_col in &payload_cols {
                        let file_col = projection[p_col];
                        offset_indices[p_col] = load_offset_index(&*reader, &rg.columns[file_col])?;
                    }
                }
            }

            surviving_rgs.push((rg_idx, surviving, offset_indices));
        }

        // Page-level sub-morsels for low-RG files so multi-core executors stay saturated.
        let target_par = options.target_parallelism.max(1);
        let need_sub_morsels = surviving_rgs.len() < 2 * target_par;
        let mut morsels = Vec::new();
        for (rg_idx, surviving, mut offset_indices) in surviving_rgs {
            let total_rows: u64 = surviving.iter().map(|r| r.len()).sum();
            let rg = &file_meta.row_groups[rg_idx];
            if need_sub_morsels && total_rows > SUB_MORSEL_ROWS_SMALL {
                let mut any_oi = offset_indices.iter().any(Option::is_some);
                if !any_oi {
                    for (p_col, &file_col) in projection.iter().enumerate() {
                        if let Some(oi) = load_offset_index(&*reader, &rg.columns[file_col])? {
                            offset_indices[p_col] = Some(oi);
                            any_oi = true;
                        }
                    }
                }
                if any_oi || total_rows > SUB_MORSEL_ROWS_LARGE {
                    let max_sub_morsels =
                        (target_par.saturating_mul(8) as u64).clamp(16, MAX_SUB_MORSELS_PER_RG);
                    let min_chunk_for_cap = total_rows.div_ceil(max_sub_morsels);
                    let target_chunk = total_rows
                        .div_ceil(target_par as u64)
                        .clamp(SUB_MORSEL_ROWS_SMALL, SUB_MORSEL_ROWS_LARGE)
                        .max(min_chunk_for_cap);
                    for sub_ranges in split_row_ranges(&surviving, target_chunk) {
                        let morsel_idx = morsels.len();
                        morsels.push(PlannedMorsel {
                            morsel_idx,
                            rg_idx,
                            row_ranges: sub_ranges,
                            offset_indices: offset_indices.clone(),
                        });
                    }
                    continue;
                }
            }
            let morsel_idx = morsels.len();
            morsels.push(PlannedMorsel {
                morsel_idx,
                rg_idx,
                row_ranges: surviving,
                offset_indices,
            });
        }

        Ok(Self {
            reader,
            file_meta,
            file_schema,
            projection,
            projected_schema,
            predicates: options.predicates,
            filter_cols,
            payload_cols,
            preds_by_col,
            budget: options.budget,
            max_page_bytes: options.max_page_bytes,
            morsels,
            next_morsel: AtomicUsize::new(0),
            stats: ParquetScanStats {
                row_groups_total: rg_total,
                row_groups_pruned: rg_pruned,
                pages_total,
                pages_pruned,
            },
        })
    }

    /// Returns the projected column metadata.
    #[inline]
    #[must_use]
    pub fn schema(&self) -> &[ColumnMeta] {
        &self.projected_schema
    }

    /// Returns all leaf columns in the Parquet file schema.
    #[inline]
    #[must_use]
    pub fn file_schema(&self) -> &[ColumnMeta] {
        &self.file_schema
    }

    /// Returns the projected [`LogicalType`] schema for constructing [`VectorBatch`] outputs.
    #[must_use]
    pub fn logical_schema(&self) -> Vec<LogicalType> {
        self.projected_schema
            .iter()
            .map(|c| c.logical_type.clone())
            .collect()
    }

    /// Returns the total declared row count in the Parquet footer.
    #[inline]
    #[must_use]
    pub fn num_rows(&self) -> u64 {
        u64::try_from(self.file_meta.num_rows).unwrap_or(0)
    }

    /// Returns the total number of row groups in the Parquet file.
    #[inline]
    #[must_use]
    pub fn num_row_groups(&self) -> usize {
        self.file_meta.row_groups.len()
    }

    /// Returns the number of planned parallel morsels after pruning and sub-morsel splitting.
    #[inline]
    #[must_use]
    pub fn num_morsels(&self) -> usize {
        self.morsels.len()
    }

    /// Returns pruning statistics collected during planning.
    #[inline]
    #[must_use]
    pub const fn stats(&self) -> ParquetScanStats {
        self.stats
    }

    /// Allocates a reusable worker-local scratch state for [`ParquetSource::next_batch`].
    #[must_use]
    pub fn new_worker_state(&self) -> ParquetWorkerState {
        let mut deferred_dicts = Vec::with_capacity(self.projection.len());
        deferred_dicts.resize_with(self.projection.len(), || None);
        ParquetWorkerState {
            decompress_scratch: Vec::new(),
            decompressor: BlockDecompressor::new(),
            code_scratch: Vec::new(),
            sel_a: Vec::with_capacity(BATCH_SIZE),
            sel_b: Vec::with_capacity(BATCH_SIZE),
            deferred_dicts,
        }
    }

    /// Lock-free claims the next parallel [`ParquetMorsel`], returning `None` once all morsels are
    /// claimed.
    pub fn claim_morsel(&self) -> Option<ParquetMorsel> {
        let idx = self.next_morsel.fetch_add(1, Ordering::Relaxed);
        let planned = self.morsels.get(idx)?;
        let start_row = planned.row_ranges.first().map_or(0, |r| r.start);
        Some(ParquetMorsel {
            morsel_idx: planned.morsel_idx,
            rg_idx: planned.rg_idx,
            row_ranges: planned.row_ranges.clone(),
            range_idx: 0,
            cur_row: start_row,
            local_batch_idx: 0,
            initialized: false,
            fetched: Vec::new(),
            cursors: Vec::new(),
        })
    }

    /// Decodes the next non-empty batch of up to 2,048 rows from `morsel` into `out`.
    ///
    /// Returns `Ok(true)` when `out` contains at least 1 surviving row, or `Ok(false)` when
    /// `morsel` is exhausted.
    pub fn next_batch(
        &self,
        morsel: &mut ParquetMorsel,
        state: &mut ParquetWorkerState,
        out: &mut VectorBatch<'static>,
    ) -> Result<bool, ParquetError> {
        if !morsel.initialized {
            self.init_morsel(morsel, state)?;
        }

        if out.columns.len() != self.projected_schema.len() {
            *out = VectorBatch::new_with_schema(&self.logical_schema(), BATCH_SIZE);
        }

        loop {
            // Advance to next non-empty RowRange.
            while morsel.range_idx < morsel.row_ranges.len()
                && morsel.cur_row >= morsel.row_ranges[morsel.range_idx].end
            {
                morsel.range_idx += 1;
                if morsel.range_idx < morsel.row_ranges.len() {
                    morsel.cur_row = morsel.row_ranges[morsel.range_idx].start;
                }
            }
            if morsel.range_idx >= morsel.row_ranges.len() {
                return Ok(false);
            }

            let range = morsel.row_ranges[morsel.range_idx];
            let batch_rows = (range.end - morsel.cur_row).min(BATCH_SIZE as u64) as usize;
            let row_start = morsel.cur_row;
            morsel.cur_row += batch_rows as u64;

            let seq = ((morsel.morsel_idx as u64) << 32) | u64::from(morsel.local_batch_idx);
            morsel.local_batch_idx = morsel.local_batch_idx.wrapping_add(1);

            out.clear_for_reuse();
            out.batch_seq = seq;

            if self.projection.is_empty() {
                out.raw_len = batch_rows;
                return Ok(true);
            }

            let view = MorselBytes {
                full: self.reader.as_slice(),
                spans: &morsel.fetched,
            };

            if self.predicates.is_empty() {
                for p_col in 0..self.projection.len() {
                    morsel.cursors[p_col].advance_to(
                        row_start,
                        &view,
                        &mut state.decompress_scratch,
                        &mut state.decompressor,
                        &self.budget,
                        self.max_page_bytes,
                    )?;
                    morsel.cursors[p_col].decode_rows(
                        batch_rows,
                        &view,
                        &mut state.decompress_scratch,
                        &mut state.decompressor,
                        &self.budget,
                        self.max_page_bytes,
                        &mut out.columns[p_col],
                        &mut out.buffers,
                    )?;
                }
                out.raw_len = batch_rows;
                return Ok(true);
            }

            // Predicate pushdown + dictionary code filtering + late materialization.
            if state.deferred_dicts.len() != self.projection.len() {
                state
                    .deferred_dicts
                    .resize_with(self.projection.len(), || None);
            } else {
                for d in &mut state.deferred_dicts {
                    *d = None;
                }
            }

            let mut have_sel = false;
            state.sel_a.clear();
            let mut decoded_filter_count = 0usize;

            for &fcol in &self.filter_cols {
                morsel.cursors[fcol].advance_to(
                    row_start,
                    &view,
                    &mut state.decompress_scratch,
                    &mut state.decompressor,
                    &self.budget,
                    self.max_page_bytes,
                )?;
                decoded_filter_count += 1;

                // Fast dictionary-level predicate pushdown: filter u32 codes without materializing
                // dictionary values.
                if morsel.cursors[fcol].can_filter_dict_codes(
                    batch_rows,
                    &view,
                    &mut state.decompress_scratch,
                    &mut state.decompressor,
                    &self.budget,
                    self.max_page_bytes,
                )? {
                    let sel_in = if have_sel {
                        Some(state.sel_a.as_slice())
                    } else {
                        None
                    };
                    let mut codes = Vec::new();
                    let mut validity = None;
                    morsel.cursors[fcol].decode_dict_codes_and_filter(
                        batch_rows,
                        sel_in,
                        &mut state.sel_b,
                        &mut codes,
                        &mut validity,
                        &mut state.code_scratch,
                        &mut state.decompress_scratch,
                    )?;
                    core::mem::swap(&mut state.sel_a, &mut state.sel_b);
                    have_sel = true;
                    if state.sel_a.is_empty() {
                        break;
                    }
                    state.deferred_dicts[fcol] = Some(DeferredDictCol {
                        codes,
                        validity,
                        raw_len: batch_rows,
                    });
                } else {
                    morsel.cursors[fcol].decode_rows(
                        batch_rows,
                        &view,
                        &mut state.decompress_scratch,
                        &mut state.decompressor,
                        &self.budget,
                        self.max_page_bytes,
                        &mut out.columns[fcol],
                        &mut out.buffers,
                    )?;
                    for &pi in &self.preds_by_col[fcol] {
                        let sel_in = if have_sel {
                            Some(state.sel_a.as_slice())
                        } else {
                            None
                        };
                        eval_column_predicate(
                            &out.columns[fcol],
                            &out.buffers,
                            &self.predicates[pi].op,
                            sel_in,
                            batch_rows,
                            &mut state.sel_b,
                        );
                        core::mem::swap(&mut state.sel_a, &mut state.sel_b);
                        have_sel = true;
                        if state.sel_a.is_empty() {
                            break;
                        }
                    }
                    if state.sel_a.is_empty() {
                        break;
                    }
                }
            }

            // Late materialization: if 0 rows survived, skip remaining filter & payload columns.
            if have_sel && state.sel_a.is_empty() {
                for &fcol in &self.filter_cols[decoded_filter_count..] {
                    morsel.cursors[fcol].advance_to(
                        row_start + batch_rows as u64,
                        &view,
                        &mut state.decompress_scratch,
                        &mut state.decompressor,
                        &self.budget,
                        self.max_page_bytes,
                    )?;
                }
                for &pcol in &self.payload_cols {
                    morsel.cursors[pcol].advance_to(
                        row_start + batch_rows as u64,
                        &view,
                        &mut state.decompress_scratch,
                        &mut state.decompressor,
                        &self.budget,
                        self.max_page_bytes,
                    )?;
                }
                continue;
            }

            let all_survived = !have_sel || state.sel_a.len() == batch_rows;
            // Finalize filter columns (materialize deferred dicts only for surviving rows).
            for &fcol in &self.filter_cols {
                if let Some(def) = state.deferred_dicts[fcol].take() {
                    let sel_slice = if all_survived {
                        None
                    } else {
                        Some(state.sel_a.as_slice())
                    };
                    morsel.cursors[fcol].materialize_dict_codes(
                        &def.codes,
                        def.validity.as_ref(),
                        def.raw_len,
                        sel_slice,
                        &mut out.columns[fcol],
                        &mut out.buffers,
                    )?;
                } else if !all_survived {
                    out.columns[fcol].compact_by_sel(&state.sel_a);
                }
            }

            // Decode payload columns and compact to surviving rows.
            for &pcol in &self.payload_cols {
                morsel.cursors[pcol].advance_to(
                    row_start,
                    &view,
                    &mut state.decompress_scratch,
                    &mut state.decompressor,
                    &self.budget,
                    self.max_page_bytes,
                )?;
                morsel.cursors[pcol].decode_rows(
                    batch_rows,
                    &view,
                    &mut state.decompress_scratch,
                    &mut state.decompressor,
                    &self.budget,
                    self.max_page_bytes,
                    &mut out.columns[pcol],
                    &mut out.buffers,
                )?;
                if !all_survived {
                    out.columns[pcol].compact_by_sel(&state.sel_a);
                }
            }

            out.raw_len = if all_survived {
                batch_rows
            } else {
                state.sel_a.len()
            };
            out.sel = None;
            return Ok(true);
        }
    }

    fn init_morsel(
        &self,
        morsel: &mut ParquetMorsel,
        state: &mut ParquetWorkerState,
    ) -> Result<(), ParquetError> {
        let planned = &self.morsels[morsel.morsel_idx];
        let rg = &self.file_meta.row_groups[morsel.rg_idx];
        let rg_rows = rg.num_rows as u64;

        // 1. Gather required byte ranges and issue coalesced ReadAt calls (unless in-memory).
        if self.reader.as_slice().is_none() {
            let mut ranges: Vec<(u64, u64)> = Vec::new();
            for (p_col, &file_col) in self.projection.iter().enumerate() {
                let meta = rg.columns[file_col]
                    .meta_data
                    .as_ref()
                    .ok_or(ParquetError::Corrupt("missing ColumnMetaData"))?;
                let (chunk_start, chunk_end) = column_chunk_bounds(meta)?;
                if let Some(oi) = &planned.offset_indices[p_col]
                    && !oi.page_locations.is_empty()
                {
                    let first_data_off = u64::try_from(oi.page_locations[0].offset)
                        .map_err(|_| ParquetError::Corrupt("negative page offset"))?;
                    if chunk_start < first_data_off {
                        ranges.push((chunk_start, first_data_off));
                    }
                    let n_pages = oi.page_locations.len();
                    for p in 0..n_pages {
                        let p_start = u64::try_from(oi.page_locations[p].first_row_index)
                            .map_err(|_| ParquetError::Corrupt("negative first_row_index"))?;
                        let p_end = if p + 1 < n_pages {
                            u64::try_from(oi.page_locations[p + 1].first_row_index)
                                .map_err(|_| ParquetError::Corrupt("negative first_row_index"))?
                        } else {
                            rg_rows
                        };
                        if ranges_overlap(&morsel.row_ranges, p_start, p_end) {
                            let off = u64::try_from(oi.page_locations[p].offset)
                                .map_err(|_| ParquetError::Corrupt("negative page offset"))?;
                            let sz = u64::try_from(oi.page_locations[p].compressed_page_size)
                                .map_err(|_| ParquetError::Corrupt("negative page size"))?;
                            let end = off
                                .checked_add(sz)
                                .ok_or(ParquetError::Corrupt("page byte range overflow"))?;
                            ranges.push((off, end));
                        }
                    }
                } else {
                    ranges.push((chunk_start, chunk_end));
                }
            }
            morsel.fetched = fetch_coalesced_ranges(
                &*self.reader,
                &mut ranges,
                self.max_page_bytes,
                &self.budget,
            )?;
        }

        let view = MorselBytes {
            full: self.reader.as_slice(),
            spans: &morsel.fetched,
        };

        // 2. Build per-column cursors (decoding dictionary pages + dictionary predicate filters).
        let mut cursors = Vec::with_capacity(self.projection.len());
        for (p_col, &file_col) in self.projection.iter().enumerate() {
            let col_meta = self.projected_schema[p_col].clone();
            let chunk = &rg.columns[file_col];
            let meta = chunk
                .meta_data
                .as_ref()
                .ok_or(ParquetError::Corrupt("missing ColumnMetaData"))?;
            let col_preds: Vec<&ScanPredicate> = self.preds_by_col[p_col]
                .iter()
                .map(|&pi| &self.predicates[pi])
                .collect();
            let cursor = ColumnCursor::new(
                col_meta,
                meta,
                rg_rows,
                planned.offset_indices[p_col].as_ref(),
                &morsel.row_ranges,
                &view,
                &col_preds,
                &mut state.decompress_scratch,
                &mut state.decompressor,
                &self.budget,
                self.max_page_bytes,
            )?;
            cursors.push(cursor);
        }

        morsel.cursors = cursors;
        morsel.initialized = true;
        Ok(())
    }
}

/// Convenience helper that reads all surviving batches from `reader` in parallel using `exec`,
/// respecting cooperative cancellation via `cancel`, and returns batches sorted in deterministic
/// file row order.
pub fn read_parquet_batches(
    reader: Arc<dyn ReadAt>,
    projection: Option<&[usize]>,
    predicates: Vec<ScanPredicate>,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, ParquetError> {
    if cancel.is_cancelled() {
        return Err(ParquetError::Cancelled);
    }
    let source = ParquetSource::with_options(
        reader,
        ParquetReadOptions {
            projection: projection.map(<[usize]>::to_vec),
            predicates,
            budget: None,
            max_page_bytes: DEFAULT_MAX_PAGE_BYTES,
            target_parallelism: exec.parallelism(),
        },
    )?;

    let results: SyncLock<Vec<OwnedBatch>> = SyncLock::new(Vec::new());
    let first_err: SyncLock<Option<ParquetError>> = SyncLock::new(None);
    let stop = AtomicBool::new(false);

    exec.run_parallel(exec.parallelism(), &|_, _| {
        let mut state = source.new_worker_state();
        let mut local_batches: Vec<OwnedBatch> = Vec::new();
        let schema = source.logical_schema();
        let mut scratch_batch = VectorBatch::new_with_schema(&schema, BATCH_SIZE);

        while !stop.load(Ordering::Acquire) {
            if cancel.is_cancelled() {
                stop.store(true, Ordering::Release);
                first_err.with(|slot| {
                    if slot.is_none() {
                        *slot = Some(ParquetError::Cancelled);
                    }
                });
                break;
            }
            let Some(mut morsel) = source.claim_morsel() else {
                break;
            };
            loop {
                if cancel.is_cancelled() {
                    stop.store(true, Ordering::Release);
                    first_err.with(|slot| {
                        if slot.is_none() {
                            *slot = Some(ParquetError::Cancelled);
                        }
                    });
                    break;
                }
                match source.next_batch(&mut morsel, &mut state, &mut scratch_batch) {
                    Ok(true) => {
                        let emitted = core::mem::replace(
                            &mut scratch_batch,
                            VectorBatch::new_with_schema(&schema, BATCH_SIZE),
                        );
                        local_batches.push(emitted);
                    }
                    Ok(false) => break,
                    Err(e) => {
                        stop.store(true, Ordering::Release);
                        first_err.with(|slot| {
                            if slot.is_none() {
                                *slot = Some(e);
                            }
                        });
                        break;
                    }
                }
            }
        }
        if !local_batches.is_empty() {
            results.with(|all| all.extend(local_batches));
        }
    });

    if let Some(err) = first_err.into_inner() {
        return Err(err);
    }
    let mut all = results.into_inner();
    all.sort_unstable_by_key(|b| b.batch_seq);
    Ok(all)
}
