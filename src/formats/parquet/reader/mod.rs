//! Parallel morsel Parquet reader with coalesced [`ReadAt`] fetches, dictionary predicate
//! pushdown, late materialization, and zero-copy [`StringView`] page sharing.

mod cursor;
mod metadata;
mod page;

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

use crate::host::{CancelToken, Executor, ReadAt};
use crate::io::compress::BlockDecompressor;
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, ColumnPredicate, DynamicFilter, DynamicFilterSlot, LogicalType,
    OwnedBatch, ScalarValue, ScanPredicate, SelectivityGate, ValidityBitmap, VectorBatch,
    eval_column_predicate,
};

use super::DEFAULT_MAX_PAGE_BYTES;
use super::ParquetError;
use super::prune::{
    ColumnMeta, RowGroupColumnStats, RowRange, extract_min_max, intersect_row_ranges,
    prune_column_pages, row_group_between_is_tautology, row_group_may_match, split_row_ranges,
};
use super::thrift::{CompressionCodec, FileMetaData, OffsetIndex, PhysicalType};

use cursor::ColumnCursor;
use metadata::{
    FetchedSpan, MorselBytes, column_chunk_bounds, extract_flat_schema, fetch_coalesced_ranges,
    for_each_offset_page, load_offset_index, load_page_indexes, pos_u64, read_footer,
};
use page::{PageReadCtx, format_uuid_rfc4122, is_uuid_col};

const SUB_MORSEL_ROWS_SMALL: u64 = 65_536;
const SUB_MORSEL_ROWS_LARGE: u64 = 131_072;
const MAX_SUB_MORSELS_PER_RG: u64 = 1024;

/// Configuration options for [`ParquetSource::with_options`].
#[derive(Clone)]
pub struct ParquetReadOptions {
    /// Optional list of zero-based file leaf column indices to project (`None` = all columns).
    pub projection: Option<Vec<usize>>,
    /// Filter predicates pushed down to RowGroup stats, Page Index, dictionary codes, and batches.
    pub predicates: Vec<ScanPredicate>,
    /// Optional memory-budget account attached to owned page allocations.
    pub budget: Option<Arc<dyn BudgetAccount>>,
    /// Maximum allowed decompressed page size in bytes.
    pub max_page_bytes: usize,
    /// Target worker parallelism used to decide sub-morsel splitting.
    pub target_parallelism: usize,
    /// Optional runtime [`DynamicFilterSlot`] polled for dynamic RowGroup pruning and batch filtering.
    pub dynamic_filter: Option<Arc<DynamicFilterSlot>>,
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
            dynamic_filter: None,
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
    /// Total data pages inspected in Page Index pruning.
    pub pages_total: u64,
    /// Data pages skipped via Page Index pruning without reading or decompressing them.
    pub pages_pruned: u64,
}

/// O(1) metadata summary for one column chunk inside a Parquet row group.
#[derive(Debug, Clone, PartialEq)]
pub struct ParquetColumnChunkMeta {
    /// Column name from the Parquet file schema.
    pub name: String,
    /// Zero-based file leaf column index.
    pub file_col_idx: usize,
    /// Underlying Parquet physical storage type.
    pub physical_type: PhysicalType,
    /// Compression codec applied to pages in this column chunk.
    pub codec: CompressionCodec,
    /// Total compressed byte size of this column chunk.
    pub compressed_size: u64,
    /// Starting byte offset of data pages in the file.
    pub data_page_offset: u64,
    /// Optional dictionary page byte offset in the file.
    pub dictionary_page_offset: Option<u64>,
    /// Whether a Split Block Bloom Filter is attached.
    pub has_bloom_filter: bool,
    /// Whether a Page Index (`ColumnIndex` + `OffsetIndex`) is attached.
    pub has_page_index: bool,
    /// Decoded column-chunk min/max/null statistics, if present.
    pub stats: Option<RowGroupColumnStats>,
}

/// O(1) metadata summary for one Parquet row group (for `stury inspect` and tooling).
#[derive(Debug, Clone, PartialEq)]
pub struct ParquetRowGroupMeta {
    /// Zero-based row group index.
    pub index: usize,
    /// Number of rows declared in this row group.
    pub num_rows: u64,
    /// Sum of compressed byte sizes across decoded column chunks in this row group.
    pub total_compressed_size: u64,
    /// Per-column-chunk metadata in file schema order (for decoded columns).
    pub columns: Vec<ParquetColumnChunkMeta>,
}

fn extract_col_stats(
    stats: &super::thrift::Statistics,
    col: &ColumnMeta,
    row_count: u64,
) -> RowGroupColumnStats {
    let (min, max) = if is_uuid_col(col) {
        let fmt = |b: &Option<Vec<u8>>| -> Option<ScalarValue> {
            let arr: [u8; 16] = b.as_deref()?.try_into().ok()?;
            let mut buf = [0u8; 36];
            format_uuid_rfc4122(&arr, &mut buf);
            core::str::from_utf8(&buf)
                .ok()
                .map(|s| ScalarValue::Utf8(String::from(s)))
        };
        (fmt(&stats.min_value), fmt(&stats.max_value))
    } else {
        extract_min_max(stats, col)
    };
    let null_count = stats.null_count.and_then(|c| u64::try_from(c).ok());
    RowGroupColumnStats {
        min,
        max,
        null_count,
        row_count,
    }
}

fn filter_stat_prunable_preds(
    predicates: &[ScanPredicate],
    projected_schema: &[ColumnMeta],
) -> Vec<ScanPredicate> {
    predicates
        .iter()
        .filter(|p| !projected_schema.get(p.col).is_some_and(is_uuid_col))
        .cloned()
        .collect()
}

#[derive(Debug, Default)]
struct MorselDynState {
    dict_applied_gen: u64,
    cache_gen: u64,
    filter_cols: Vec<usize>,
    payload_cols: Vec<usize>,
    col_has_df: Vec<bool>,
    applied_cols: Vec<bool>,
    tautological_preds: Vec<bool>,
    filters_cache: Option<Arc<[Arc<DynamicFilter>]>>,
    filter_cache: Option<Arc<ColumnPredicate>>,
    pred_from_filters: bool,
}

impl MorselDynState {
    #[inline]
    fn skip_dyn_pred(&self, col: usize, pi: usize) -> bool {
        (self.pred_from_filters && self.col_has_df.get(col).copied().unwrap_or(false))
            || self.tautological_preds.get(pi).copied().unwrap_or(false)
    }
}

/// Claimed unit of parallel work inside a [`ParquetSource`].
#[derive(Debug)]
pub struct ParquetMorsel {
    morsel_idx: usize,
    rg_idx: usize,
    row_ranges: Vec<RowRange>,
    range_idx: usize,
    cur_row: u64,
    local_batch_idx: u32,
    initialized: bool,
    fetched: Vec<FetchedSpan>,
    cursors: Vec<ColumnCursor>,
    tautological_preds: Vec<bool>,
    dyn_state: MorselDynState,
}

impl ParquetMorsel {
    /// Returns the zero-based Parquet row group index this morsel belongs to.
    #[inline]
    #[must_use]
    pub const fn row_group_idx(&self) -> usize {
        self.rg_idx
    }
}

#[derive(Debug, Default)]
struct WorkerDynState {
    filter_gen: u64,
    filter_cache: Option<Arc<ColumnPredicate>>,
    filters_cache: Option<Arc<[Arc<DynamicFilter>]>>,
    always_false: bool,
    pred_from_filters: bool,
    gates: Vec<SelectivityGate>,
}

/// Reusable worker-local scratch buffers shared across morsels and batches.
#[derive(Debug, Default)]
pub struct ParquetWorkerState {
    decompress_scratch: Vec<u8>,
    decompressor: BlockDecompressor,
    code_scratch: Vec<u32>,
    sel_a: Vec<u32>,
    sel_b: Vec<u32>,
    deferred_dicts: Vec<Option<DeferredDictCol>>,
    dyn_state: WorkerDynState,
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
    offset_indices: Arc<[Option<OffsetIndex>]>,
}

/// Pre-parsed Parquet footer metadata and validated flat leaf schema, shareable across opens.
#[derive(Debug)]
pub struct ParquetFileMeta {
    file_meta: FileMetaData,
    file_schema: Vec<ColumnMeta>,
    leaf_max_rep: Vec<u8>,
    /// Sorted, deduplicated file leaf indices whose `ColumnChunk::meta_data` were decoded when
    /// parsing the footer (`None` means all columns were decoded).
    projected_cols: Option<Vec<usize>>,
}

impl ParquetFileMeta {
    fn read(reader: &dyn ReadAt, footer_proj: Option<&[usize]>) -> Result<Self, ParquetError> {
        let file_meta = read_footer(reader, footer_proj, true)?;
        let declared_rows = u64::try_from(file_meta.num_rows)
            .map_err(|_| ParquetError::Corrupt("negative Parquet file_meta num_rows"))?;
        let mut rg_rows_sum = 0u64;
        for rg in &file_meta.row_groups {
            let r = u64::try_from(rg.num_rows)
                .map_err(|_| ParquetError::Corrupt("negative Parquet RowGroup num_rows"))?;
            rg_rows_sum = rg_rows_sum
                .checked_add(r)
                .ok_or(ParquetError::Corrupt("Parquet row count overflow"))?;
        }
        if declared_rows != rg_rows_sum {
            return Err(ParquetError::Corrupt(
                "Parquet file_meta.num_rows does not match sum of row group num_rows",
            ));
        }
        let (file_schema, leaf_max_rep) = extract_flat_schema(&file_meta.schema)?;
        let projected_cols = footer_proj.map(|cols| {
            let mut v = cols.to_vec();
            v.sort_unstable();
            v.dedup();
            v
        });
        Ok(Self {
            file_meta,
            file_schema,
            leaf_max_rep,
            projected_cols,
        })
    }

    #[inline]
    fn covers_projection(&self, projection: &[usize]) -> bool {
        match &self.projected_cols {
            None => true,
            Some(parsed) => projection.iter().all(|c| parsed.binary_search(c).is_ok()),
        }
    }
}

/// `Send + Sync` parallel morsel Apache Parquet reader.
pub struct ParquetSource {
    reader: Arc<dyn ReadAt>,
    meta: Arc<ParquetFileMeta>,
    projection: Vec<usize>,
    projected_schema: Vec<ColumnMeta>,
    predicates: Vec<ScanPredicate>,
    filter_cols: Vec<usize>,
    payload_cols: Vec<usize>,
    preds_by_col: Vec<Vec<usize>>,
    budget: Option<Arc<dyn BudgetAccount>>,
    max_page_bytes: usize,
    morsels: Vec<PlannedMorsel>,
    next_morsel: AtomicUsize,
    stats: ParquetScanStats,
    dynamic_filter: Option<Arc<DynamicFilterSlot>>,
}

impl core::fmt::Debug for ParquetSource {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ParquetSource")
            .field("num_rows", &self.meta.file_meta.num_rows)
            .field("num_row_groups", &self.meta.file_meta.row_groups.len())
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
    /// Opens a Parquet file via a single 64 KiB tail footer read and plans parallel morsels.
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
                ..Default::default()
            },
        )
    }

    /// Opens a Parquet file with full [`ParquetReadOptions`].
    pub fn with_options(
        reader: Arc<dyn ReadAt>,
        options: ParquetReadOptions,
    ) -> Result<Self, ParquetError> {
        const SAFE_FOOTER_PROJ_LIMIT: usize = 65_536;
        let footer_proj = options
            .projection
            .as_deref()
            .filter(|p| p.iter().all(|&c| c < SAFE_FOOTER_PROJ_LIMIT));
        let meta = Arc::new(ParquetFileMeta::read(&*reader, footer_proj)?);
        Self::with_file_meta(reader, meta, options)
    }

    /// Opens a Parquet file reusing pre-parsed [`ParquetFileMeta`] without re-reading the footer
    /// when `meta` covers all requested projected columns (automatically re-reading the full
    /// footer if `options.projection` requests columns omitted from a projection-filtered `meta`).
    pub fn with_file_meta(
        reader: Arc<dyn ReadAt>,
        meta: Arc<ParquetFileMeta>,
        options: ParquetReadOptions,
    ) -> Result<Self, ParquetError> {
        let projection: Vec<usize> = options
            .projection
            .unwrap_or_else(|| (0..meta.file_schema.len()).collect());
        for &fc in &projection {
            if fc >= meta.file_schema.len() {
                return Err(ParquetError::InvalidArgument(
                    "projection column index out of bounds",
                ));
            }
        }
        let meta = if meta.covers_projection(&projection) {
            meta
        } else {
            Arc::new(ParquetFileMeta::read(&*reader, None)?)
        };
        let file_meta = &meta.file_meta;
        let file_schema = &meta.file_schema;
        let leaf_max_rep = &meta.leaf_max_rep;

        let mut projected_schema = Vec::with_capacity(projection.len());
        for &fc in &projection {
            let meta = file_schema.get(fc).ok_or(ParquetError::InvalidArgument(
                "projection column index out of bounds",
            ))?;
            if leaf_max_rep[fc] > 0 || meta.max_def_level > 1 {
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

        let mut preds_by_col = vec![Vec::new(); projection.len()];
        for (pi, pred) in options.predicates.iter().enumerate() {
            preds_by_col
                .get_mut(pred.col)
                .ok_or(ParquetError::InvalidArgument(
                    "ScanPredicate column index out of projected bounds",
                ))?
                .push(pi);
        }
        let (filter_cols, payload_cols): (Vec<usize>, Vec<usize>) =
            (0..projection.len()).partition(|&c| !preds_by_col[c].is_empty());

        let mut stats = ParquetScanStats {
            row_groups_total: file_meta.row_groups.len() as u64,
            ..Default::default()
        };
        let prunable_preds = filter_stat_prunable_preds(&options.predicates, &projected_schema);
        let mut surviving_rgs = Vec::new();
        for (rg_idx, rg) in file_meta.row_groups.iter().enumerate() {
            if rg.num_rows <= 0
                || (!prunable_preds.is_empty()
                    && !row_group_may_match(rg, file_schema, &projection, &prunable_preds))
            {
                stats.row_groups_pruned += 1;
                continue;
            }
            for &fc in &projection {
                let chunk = rg
                    .columns
                    .get(fc)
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
            let mut offset_indices = vec![None; projection.len()];
            if !options.predicates.is_empty() {
                let preds_per_col: Vec<Vec<&ScanPredicate>> = (0..projection.len())
                    .map(|p| {
                        preds_by_col[p]
                            .iter()
                            .map(|&pi| &options.predicates[pi])
                            .collect()
                    })
                    .collect();
                prune_rg_page_indexes(
                    &*reader,
                    rg,
                    &projection,
                    &projected_schema,
                    &preds_per_col,
                    &mut surviving,
                    &mut offset_indices,
                    Some(&mut stats),
                )?;
                if surviving.is_empty() {
                    stats.row_groups_pruned += 1;
                    continue;
                }
                if surviving.iter().map(|r| r.len()).sum::<u64>() < rg_rows {
                    for &p_col in &payload_cols {
                        offset_indices[p_col] =
                            load_offset_index(&*reader, &rg.columns[projection[p_col]])?;
                    }
                }
            }
            surviving_rgs.push((rg_idx, surviving, offset_indices));
        }

        let target_par = options.target_parallelism.max(1);
        let need_sub = surviving_rgs.len() < 2 * target_par;
        let mut morsels = Vec::new();
        for (rg_idx, surviving, mut offset_indices) in surviving_rgs {
            let total_rows: u64 = surviving.iter().map(|r| r.len()).sum();
            let rg = &file_meta.row_groups[rg_idx];
            let sub_chunks = if need_sub && total_rows > SUB_MORSEL_ROWS_SMALL {
                let mut any_oi = offset_indices.iter().any(Option::is_some);
                if !any_oi {
                    for (p_col, &fc) in projection.iter().enumerate() {
                        if let Some(oi) = load_offset_index(&*reader, &rg.columns[fc])? {
                            offset_indices[p_col] = Some(oi);
                            any_oi = true;
                        }
                    }
                }
                (any_oi || total_rows > SUB_MORSEL_ROWS_LARGE).then(|| {
                    let max_sub =
                        (target_par.saturating_mul(8) as u64).clamp(16, MAX_SUB_MORSELS_PER_RG);
                    let target_chunk = total_rows
                        .div_ceil(target_par as u64)
                        .clamp(SUB_MORSEL_ROWS_SMALL, SUB_MORSEL_ROWS_LARGE)
                        .max(total_rows.div_ceil(max_sub));
                    split_row_ranges(&surviving, target_chunk)
                })
            } else {
                None
            };
            let shared_offset_indices: Arc<[Option<OffsetIndex>]> = Arc::from(offset_indices);
            for row_ranges in sub_chunks.unwrap_or_else(|| vec![surviving]) {
                morsels.push(PlannedMorsel {
                    morsel_idx: morsels.len(),
                    rg_idx,
                    row_ranges,
                    offset_indices: Arc::clone(&shared_offset_indices),
                });
            }
        }

        Ok(Self {
            reader,
            meta,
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
            stats,
            dynamic_filter: options.dynamic_filter,
        })
    }

    /// Returns a shared handle to the parsed [`ParquetFileMeta`] for footer-cached re-opens.
    #[inline]
    #[must_use]
    pub fn file_meta(&self) -> Arc<ParquetFileMeta> {
        Arc::clone(&self.meta)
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
        &self.meta.file_schema
    }
    /// Returns the projected [`LogicalType`] schema.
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
        u64::try_from(self.meta.file_meta.num_rows).unwrap_or(0)
    }
    /// Returns the total number of row groups in the Parquet file.
    #[inline]
    #[must_use]
    pub fn num_row_groups(&self) -> usize {
        self.meta.file_meta.row_groups.len()
    }
    /// Returns the number of planned parallel morsels.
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
            decompressor: BlockDecompressor::new(),
            sel_a: Vec::with_capacity(BATCH_SIZE),
            sel_b: Vec::with_capacity(BATCH_SIZE),
            deferred_dicts,
            ..Default::default()
        }
    }

    /// Returns the number of rows declared for row group `rg_idx`.
    #[inline]
    #[must_use]
    pub fn row_group_num_rows(&self, rg_idx: usize) -> Option<u64> {
        u64::try_from(self.meta.file_meta.row_groups.get(rg_idx)?.num_rows).ok()
    }

    /// Returns decoded column-chunk statistics for row group `rg_idx` and projected column `proj_col`.
    #[must_use]
    pub fn row_group_column_stats(
        &self,
        rg_idx: usize,
        proj_col: usize,
    ) -> Option<RowGroupColumnStats> {
        let rg = self.meta.file_meta.row_groups.get(rg_idx)?;
        let row_count = u64::try_from(rg.num_rows).ok()?;
        let &fc = self.projection.get(proj_col)?;
        let stats = rg
            .columns
            .get(fc)?
            .meta_data
            .as_ref()?
            .statistics
            .as_ref()?;
        Some(extract_col_stats(
            stats,
            self.meta.file_schema.get(fc)?,
            row_count,
        ))
    }

    /// Returns O(1) metadata summary for row group `rg_idx` directly from the cached footer.
    #[must_use]
    pub fn row_group_meta(&self, rg_idx: usize) -> Option<ParquetRowGroupMeta> {
        let rg = self.meta.file_meta.row_groups.get(rg_idx)?;
        let num_rows = u64::try_from(rg.num_rows).unwrap_or(0);
        let mut total_compressed_size = 0u64;
        let mut columns = Vec::new();
        for (fc, chunk) in rg.columns.iter().enumerate() {
            let Some(md) = chunk.meta_data.as_ref() else {
                continue;
            };
            let Some(col_meta) = self.meta.file_schema.get(fc) else {
                continue;
            };
            let comp_sz = u64::try_from(md.total_compressed_size).unwrap_or(0);
            total_compressed_size = total_compressed_size.saturating_add(comp_sz);
            let stats = md
                .statistics
                .as_ref()
                .map(|s| extract_col_stats(s, col_meta, num_rows));
            columns.push(ParquetColumnChunkMeta {
                name: col_meta.name.clone(),
                file_col_idx: fc,
                physical_type: md.physical_type,
                codec: md.codec,
                compressed_size: comp_sz,
                data_page_offset: u64::try_from(md.data_page_offset).unwrap_or(0),
                dictionary_page_offset: md
                    .dictionary_page_offset
                    .and_then(|o| u64::try_from(o).ok()),
                has_bloom_filter: md.bloom_filter_offset.is_some_and(|o| o > 0),
                has_page_index: chunk.column_index_offset.is_some_and(|o| o > 0)
                    && chunk.offset_index_offset.is_some_and(|o| o > 0),
                stats,
            });
        }
        Some(ParquetRowGroupMeta {
            index: rg_idx,
            num_rows,
            total_compressed_size,
            columns,
        })
    }

    /// Returns O(1) metadata summaries for every row group declared in the Parquet footer.
    #[must_use]
    pub fn row_groups_meta(&self) -> Vec<ParquetRowGroupMeta> {
        (0..self.num_row_groups())
            .filter_map(|i| self.row_group_meta(i))
            .collect()
    }

    /// Returns the compression codec of row group `rg_idx`, projected column `proj_col`.
    #[inline]
    #[must_use]
    pub fn column_chunk_codec(&self, rg_idx: usize, proj_col: usize) -> Option<CompressionCodec> {
        let &fc = self.projection.get(proj_col)?;
        Some(
            self.meta
                .file_meta
                .row_groups
                .get(rg_idx)?
                .columns
                .get(fc)?
                .meta_data
                .as_ref()?
                .codec,
        )
    }

    /// Returns the total compressed byte size of row group `rg_idx`, projected column `proj_col`.
    #[inline]
    #[must_use]
    pub fn column_chunk_compressed_size(&self, rg_idx: usize, proj_col: usize) -> Option<u64> {
        let &fc = self.projection.get(proj_col)?;
        u64::try_from(
            self.meta
                .file_meta
                .row_groups
                .get(rg_idx)?
                .columns
                .get(fc)?
                .meta_data
                .as_ref()?
                .total_compressed_size,
        )
        .ok()
    }

    /// Evaluates runtime `predicates` against row group `rg_idx`'s retained statistics.
    #[must_use]
    pub fn row_group_may_match(&self, rg_idx: usize, predicates: &[ScanPredicate]) -> bool {
        let Some(rg) = self.meta.file_meta.row_groups.get(rg_idx) else {
            return false;
        };
        let prunable = filter_stat_prunable_preds(predicates, &self.projected_schema);
        if prunable.is_empty() {
            rg.num_rows > 0
        } else {
            row_group_may_match(rg, &self.meta.file_schema, &self.projection, &prunable)
        }
    }

    /// Attaches a runtime [`DynamicFilterSlot`] used for dynamic RowGroup pruning and batch
    /// pushdown.
    #[inline]
    #[must_use]
    pub fn with_dynamic_filter(mut self, slot: Arc<DynamicFilterSlot>) -> Self {
        self.dynamic_filter = Some(slot);
        self
    }

    /// Lock-free claims the next parallel [`ParquetMorsel`], applying any published
    /// [`DynamicFilterSlot`] predicates to prune non-matching RowGroups.
    pub fn claim_morsel(&self) -> Option<ParquetMorsel> {
        if let Some(slot) = &self.dynamic_filter {
            if slot.is_always_false() {
                return None;
            }
            if let Some(pred) = slot.snapshot() {
                return self.claim_morsel_with_filter(pred.predicates());
            }
        }
        self.claim_morsel_with_filter(&[])
    }

    /// Lock-free claims the next [`ParquetMorsel`] whose row group passes `runtime_predicates`.
    pub fn claim_morsel_with_filter(
        &self,
        runtime_predicates: &[ScanPredicate],
    ) -> Option<ParquetMorsel> {
        loop {
            let planned = self
                .morsels
                .get(self.next_morsel.fetch_add(1, Ordering::Relaxed))?;
            if !runtime_predicates.is_empty()
                && !self.row_group_may_match(planned.rg_idx, runtime_predicates)
            {
                continue;
            }
            return Some(ParquetMorsel {
                morsel_idx: planned.morsel_idx,
                rg_idx: planned.rg_idx,
                cur_row: planned.row_ranges.first().map_or(0, |r| r.start),
                row_ranges: planned.row_ranges.clone(),
                range_idx: 0,
                local_batch_idx: 0,
                initialized: false,
                fetched: Vec::new(),
                cursors: Vec::new(),
                tautological_preds: Vec::new(),
                dyn_state: MorselDynState {
                    col_has_df: vec![false; self.projection.len()],
                    applied_cols: vec![false; self.projection.len()],
                    ..Default::default()
                },
            });
        }
    }

    /// Decodes the next non-empty batch of up to 2,048 rows from `morsel` into `out`.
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
            while morsel.range_idx < morsel.row_ranges.len()
                && morsel.cur_row >= morsel.row_ranges[morsel.range_idx].end
            {
                morsel.range_idx += 1;
                if let Some(r) = morsel.row_ranges.get(morsel.range_idx) {
                    morsel.cur_row = r.start;
                }
            }
            if morsel.range_idx >= morsel.row_ranges.len() {
                return Ok(false);
            }

            let row_start = morsel.cur_row;
            let batch_rows = (morsel.row_ranges[morsel.range_idx].end - row_start)
                .min(BATCH_SIZE as u64) as usize;
            morsel.cur_row += batch_rows as u64;
            out.clear_for_reuse();
            out.batch_seq = ((morsel.morsel_idx as u64) << 32) | u64::from(morsel.local_batch_idx);
            morsel.local_batch_idx = morsel.local_batch_idx.wrapping_add(1);

            if self.projection.is_empty() {
                out.raw_len = batch_rows;
                return Ok(true);
            }

            let has_dyn_late = self.refresh_dyn_state(state);
            if state.dyn_state.always_false {
                morsel.range_idx = morsel.row_ranges.len();
                return Ok(false);
            }
            if has_dyn_late && morsel.dyn_state.cache_gen != state.dyn_state.filter_gen {
                self.sync_morsel_dyn_cache(morsel, state);
            }

            let view = MorselBytes {
                full: self.reader.as_slice(),
                spans: &morsel.fetched,
            };
            let mut ctx = PageReadCtx {
                view: &view,
                scratch: &mut state.decompress_scratch,
                decompressor: &mut state.decompressor,
                budget: &self.budget,
                max_page_bytes: self.max_page_bytes,
            };

            if self.predicates.is_empty() && !has_dyn_late {
                for c in 0..self.projection.len() {
                    morsel.cursors[c].advance_to(row_start, &mut ctx)?;
                    morsel.cursors[c].decode_rows(batch_rows, &mut ctx, &mut out.columns[c])?;
                }
                out.raw_len = batch_rows;
                return Ok(true);
            }

            for d in &mut state.deferred_dicts {
                *d = None;
            }
            if state.deferred_dicts.len() < self.projection.len() {
                state
                    .deferred_dicts
                    .resize_with(self.projection.len(), || None);
            }
            let (active_filter_cols, active_payload_cols): (&[usize], &[usize]) = if has_dyn_late {
                (
                    &morsel.dyn_state.filter_cols,
                    &morsel.dyn_state.payload_cols,
                )
            } else {
                (&self.filter_cols, &self.payload_cols)
            };

            let (mut have_sel, mut decoded_filters) = (false, 0usize);
            morsel.dyn_state.applied_cols.fill(false);
            state.sel_a.clear();
            let dyn_gen_matches = morsel.dyn_state.dict_applied_gen == state.dyn_state.filter_gen;
            let dict_valid = morsel.dyn_state.dict_applied_gen == 0 || dyn_gen_matches;

            macro_rules! commit_sel {
                () => {
                    core::mem::swap(&mut state.sel_a, &mut state.sel_b);
                    have_sel = true;
                    if state.sel_a.is_empty() {
                        break;
                    }
                };
            }

            for &fcol in active_filter_cols {
                morsel.cursors[fcol].advance_to(row_start, &mut ctx)?;
                decoded_filters += 1;
                let has_static_for_col = !self.preds_by_col[fcol].is_empty();
                let dyn_already_in_dict = dyn_gen_matches
                    && (morsel.dyn_state.col_has_df[fcol]
                        || morsel
                            .dyn_state
                            .filter_cache
                            .as_deref()
                            .is_some_and(|pred| pred.predicates().iter().any(|p| p.col == fcol)));
                if dict_valid
                    && (has_static_for_col || dyn_already_in_dict)
                    && morsel.cursors[fcol].can_filter_dict_codes(batch_rows, &mut ctx)?
                {
                    let (mut codes, mut validity) = (Vec::new(), None);
                    morsel.cursors[fcol].decode_dict_codes_and_filter(
                        batch_rows,
                        have_sel.then_some(state.sel_a.as_slice()),
                        &mut state.sel_b,
                        &mut codes,
                        &mut validity,
                        &mut state.code_scratch,
                        ctx.scratch,
                    )?;
                    if dyn_gen_matches {
                        morsel.dyn_state.applied_cols[fcol] = true;
                    }
                    commit_sel!();
                    state.deferred_dicts[fcol] = Some(DeferredDictCol {
                        codes,
                        validity,
                        raw_len: batch_rows,
                    });
                } else {
                    morsel.cursors[fcol].decode_rows(
                        batch_rows,
                        &mut ctx,
                        &mut out.columns[fcol],
                    )?;
                    for &pi in &self.preds_by_col[fcol] {
                        if morsel.tautological_preds.get(pi).copied().unwrap_or(false) {
                            continue;
                        }
                        eval_column_predicate(
                            &out.columns[fcol],
                            &self.predicates[pi].op,
                            have_sel.then_some(state.sel_a.as_slice()),
                            batch_rows,
                            &mut state.sel_b,
                        );
                        commit_sel!();
                    }
                    if have_sel && state.sel_a.is_empty() {
                        break;
                    }
                    if let Some(dfs) = morsel.dyn_state.filters_cache.as_deref() {
                        if state.dyn_state.gates.len() != dfs.len() {
                            state
                                .dyn_state
                                .gates
                                .resize(dfs.len(), SelectivityGate::new());
                        }
                        for (di, df) in dfs.iter().enumerate() {
                            if df.col() != fcol {
                                continue;
                            }
                            df.eval_column(
                                &out.columns[fcol],
                                have_sel.then_some(state.sel_a.as_slice()),
                                batch_rows,
                                &mut state.sel_b,
                                Some(&mut state.dyn_state.gates[di]),
                            );
                            commit_sel!();
                        }
                    }
                    if have_sel && state.sel_a.is_empty() {
                        break;
                    }
                    if let Some(pred) = morsel.dyn_state.filter_cache.as_deref() {
                        for (pi, p) in pred.predicates().iter().enumerate() {
                            if p.col != fcol || morsel.dyn_state.skip_dyn_pred(fcol, pi) {
                                continue;
                            }
                            eval_column_predicate(
                                &out.columns[fcol],
                                &p.op,
                                have_sel.then_some(state.sel_a.as_slice()),
                                batch_rows,
                                &mut state.sel_b,
                            );
                            commit_sel!();
                        }
                    }
                    morsel.dyn_state.applied_cols[fcol] = true;
                    if have_sel && state.sel_a.is_empty() {
                        break;
                    }
                }
            }

            if have_sel && state.sel_a.is_empty() {
                for &c in active_filter_cols[decoded_filters..]
                    .iter()
                    .chain(active_payload_cols)
                {
                    morsel.cursors[c].advance_to(row_start + batch_rows as u64, &mut ctx)?;
                }
                continue;
            }

            let all_survived = !have_sel || state.sel_a.len() == batch_rows;
            let sel_slice = (!all_survived).then_some(state.sel_a.as_slice());
            for &fcol in active_filter_cols {
                if let Some(def) = state.deferred_dicts[fcol].take() {
                    morsel.cursors[fcol].materialize_dict_codes(
                        &def.codes,
                        def.validity.as_ref(),
                        def.raw_len,
                        sel_slice,
                        &mut out.columns[fcol],
                    )?;
                } else if !all_survived {
                    out.columns[fcol].compact_by_sel(&state.sel_a);
                }
            }
            for &pcol in active_payload_cols {
                morsel.cursors[pcol].advance_to(row_start, &mut ctx)?;
                if !all_survived
                    && morsel.cursors[pcol].try_decode_rows_selected(
                        batch_rows,
                        &state.sel_a,
                        &mut ctx,
                        &mut out.columns[pcol],
                    )?
                {
                    continue;
                }
                morsel.cursors[pcol].decode_rows(batch_rows, &mut ctx, &mut out.columns[pcol])?;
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
            if morsel.dyn_state.dict_applied_gen != state.dyn_state.filter_gen
                && self.apply_pending_dynamic_filters(out, morsel, state)
            {
                continue;
            }
            return Ok(true);
        }
    }

    #[inline]
    fn refresh_dyn_state(&self, state: &mut ParquetWorkerState) -> bool {
        let Some(slot) = &self.dynamic_filter else {
            return false;
        };
        let ds = &mut state.dyn_state;
        if slot.refresh_all_with_origin(
            &mut ds.filter_gen,
            &mut ds.filter_cache,
            &mut ds.filters_cache,
            &mut ds.always_false,
            &mut ds.pred_from_filters,
        ) {
            ds.gates.clear();
        }
        ds.always_false || ds.filters_cache.is_some() || ds.filter_cache.is_some()
    }

    fn sync_morsel_dyn_cache(&self, morsel: &mut ParquetMorsel, state: &ParquetWorkerState) {
        let ncols = self.projection.len();
        let (md, wd) = (&mut morsel.dyn_state, &state.dyn_state);
        md.filters_cache = wd.filters_cache.clone();
        md.filter_cache = wd.filter_cache.clone();
        md.pred_from_filters = wd.pred_from_filters;
        md.col_has_df.resize(ncols, false);
        md.col_has_df.fill(false);
        let mut is_filter = vec![false; ncols];
        for &c in &self.filter_cols {
            is_filter[c] = true;
        }
        if let Some(dfs) = md.filters_cache.as_deref() {
            for df in dfs {
                if df.col() < ncols {
                    md.col_has_df[df.col()] = true;
                    is_filter[df.col()] = true;
                }
            }
        }
        md.tautological_preds.clear();
        if let Some(pred) = md.filter_cache.as_deref() {
            let rg = &self.meta.file_meta.row_groups[morsel.rg_idx];
            for p in pred.predicates() {
                let taut =
                    row_group_between_is_tautology(rg, &self.meta.file_schema, &self.projection, p);
                md.tautological_preds.push(taut);
                if p.col < ncols && !taut {
                    is_filter[p.col] = true;
                }
            }
        }
        (md.filter_cols, md.payload_cols) = (0..ncols).partition(|&c| is_filter[c]);
        md.cache_gen = wd.filter_gen;
    }

    #[inline]
    fn apply_pending_dynamic_filters(
        &self,
        out: &mut VectorBatch<'static>,
        morsel: &ParquetMorsel,
        state: &mut ParquetWorkerState,
    ) -> bool {
        let md = &morsel.dyn_state;
        macro_rules! push_sel {
            () => {
                if state.sel_b.is_empty() {
                    return true;
                }
                out.sel = Some(state.sel_b.clone());
            };
        }
        if let Some(dfs) = md.filters_cache.as_deref() {
            if state.dyn_state.gates.len() != dfs.len() {
                state
                    .dyn_state
                    .gates
                    .resize(dfs.len(), SelectivityGate::new());
            }
            for (di, df) in dfs.iter().enumerate() {
                if md.applied_cols.get(df.col()).copied().unwrap_or(false) {
                    continue;
                }
                if df.is_always_false() {
                    return true;
                }
                let Some(col) = out.columns.get(df.col()) else {
                    continue;
                };
                df.eval_column(
                    col,
                    out.sel.as_deref(),
                    out.raw_len,
                    &mut state.sel_b,
                    Some(&mut state.dyn_state.gates[di]),
                );
                push_sel!();
            }
        }
        if let Some(pred) = md.filter_cache.as_deref() {
            for (pi, p) in pred.predicates().iter().enumerate() {
                if md.applied_cols.get(p.col).copied().unwrap_or(false)
                    || md.skip_dyn_pred(p.col, pi)
                {
                    continue;
                }
                let Some(col) = out.columns.get(p.col) else {
                    continue;
                };
                eval_column_predicate(
                    col,
                    &p.op,
                    out.sel.as_deref(),
                    out.raw_len,
                    &mut state.sel_b,
                );
                push_sel!();
            }
        }
        if out.sel.is_some() {
            out.compact();
        }
        false
    }

    fn init_morsel(
        &self,
        morsel: &mut ParquetMorsel,
        state: &mut ParquetWorkerState,
    ) -> Result<(), ParquetError> {
        let planned = &self.morsels[morsel.morsel_idx];
        let rg = &self.meta.file_meta.row_groups[morsel.rg_idx];
        let rg_rows = rg.num_rows as u64;

        let _ = self.refresh_dyn_state(state);
        if state.dyn_state.always_false {
            morsel.row_ranges.clear();
            morsel.initialized = true;
            return Ok(());
        }

        // Dynamic PageIndex pruning when runtime predicates were published after `ParquetSource::new`.
        let mut owned_oi: Option<Vec<Option<OffsetIndex>>> = None;
        if let Some(dyn_pred) = &state.dyn_state.filter_cache {
            let mut dyn_by_col: Vec<Vec<&ScanPredicate>> = vec![Vec::new(); self.projection.len()];
            for p in dyn_pred.predicates() {
                if let Some(slot) = dyn_by_col.get_mut(p.col) {
                    slot.push(p);
                }
            }
            let oi_vec = owned_oi.insert(planned.offset_indices.to_vec());
            prune_rg_page_indexes(
                &*self.reader,
                rg,
                &self.projection,
                &self.projected_schema,
                &dyn_by_col,
                &mut morsel.row_ranges,
                oi_vec,
                None,
            )?;
            if morsel.row_ranges.is_empty() {
                morsel.initialized = true;
                return Ok(());
            }
            morsel.cur_row = morsel.row_ranges.first().map_or(0, |r| r.start);
        }
        let eff_offset_indices: &[Option<OffsetIndex>] =
            owned_oi.as_deref().unwrap_or(&planned.offset_indices);

        morsel.tautological_preds = self
            .predicates
            .iter()
            .map(|p| {
                row_group_between_is_tautology(rg, &self.meta.file_schema, &self.projection, p)
            })
            .collect();

        if self.reader.as_slice().is_none() {
            let mut ranges = Vec::new();
            for (p_col, &fc) in self.projection.iter().enumerate() {
                let meta = rg.columns[fc]
                    .meta_data
                    .as_ref()
                    .ok_or(ParquetError::Corrupt("missing ColumnMetaData"))?;
                let (chunk_start, chunk_end) = column_chunk_bounds(meta)?;
                if let Some(oi) = &eff_offset_indices[p_col]
                    && !oi.page_locations.is_empty()
                {
                    let first_off = pos_u64(oi.page_locations[0].offset, "negative page offset")?;
                    if chunk_start < first_off {
                        ranges.push((chunk_start, first_off));
                    }
                    for_each_offset_page(oi, rg_rows, &morsel.row_ranges, false, |loc, _, _| {
                        let off = pos_u64(loc.offset, "negative page offset")?;
                        let sz =
                            pos_u64(i64::from(loc.compressed_page_size), "negative page size")?;
                        ranges.push((
                            off,
                            off.checked_add(sz)
                                .ok_or(ParquetError::Corrupt("page byte range overflow"))?,
                        ));
                        Ok(())
                    })?;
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

        if state.dyn_state.filter_gen != 0 {
            self.sync_morsel_dyn_cache(morsel, state);
        }
        let view = MorselBytes {
            full: self.reader.as_slice(),
            spans: &morsel.fetched,
        };
        let mut ctx = PageReadCtx {
            view: &view,
            scratch: &mut state.decompress_scratch,
            decompressor: &mut state.decompressor,
            budget: &self.budget,
            max_page_bytes: self.max_page_bytes,
        };
        morsel.dyn_state.dict_applied_gen = state.dyn_state.filter_gen;
        morsel.cursors = (0..self.projection.len())
            .map(|p_col| {
                let meta = rg.columns[self.projection[p_col]]
                    .meta_data
                    .as_ref()
                    .ok_or(ParquetError::Corrupt("missing ColumnMetaData"))?;
                let mut col_preds: Vec<&ScanPredicate> = self.preds_by_col[p_col]
                    .iter()
                    .filter(|&&pi| !morsel.tautological_preds[pi])
                    .map(|&pi| &self.predicates[pi])
                    .collect();
                if let Some(dp) = morsel.dyn_state.filter_cache.as_deref() {
                    col_preds.extend(
                        dp.predicates()
                            .iter()
                            .enumerate()
                            .filter(|&(pi, p)| {
                                p.col == p_col && !morsel.dyn_state.skip_dyn_pred(p_col, pi)
                            })
                            .map(|(_, p)| p),
                    );
                }
                let col_dyn: Vec<&DynamicFilter> = morsel
                    .dyn_state
                    .filters_cache
                    .as_deref()
                    .map(|dfs| {
                        dfs.iter()
                            .filter(|df| df.col() == p_col)
                            .map(Arc::as_ref)
                            .collect()
                    })
                    .unwrap_or_default();
                ColumnCursor::new(
                    self.projected_schema[p_col].clone(),
                    meta,
                    rg_rows,
                    eff_offset_indices[p_col].as_ref(),
                    &morsel.row_ranges,
                    &col_preds,
                    &col_dyn,
                    &mut ctx,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        morsel.initialized = true;
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn prune_rg_page_indexes(
    reader: &dyn ReadAt,
    rg: &super::thrift::RowGroup,
    projection: &[usize],
    projected_schema: &[ColumnMeta],
    preds_per_col: &[Vec<&ScanPredicate>],
    surviving: &mut Vec<RowRange>,
    offset_indices: &mut [Option<OffsetIndex>],
    mut stats: Option<&mut ParquetScanStats>,
) -> Result<(), ParquetError> {
    let rg_rows = rg.num_rows as u64;
    for (p_col, col_preds) in preds_per_col.iter().enumerate() {
        if col_preds.is_empty() || is_uuid_col(&projected_schema[p_col]) {
            continue;
        }
        if let Some((ci, oi)) = load_page_indexes(reader, &rg.columns[projection[p_col]])? {
            if let Some((col_ranges, pt, pp)) =
                prune_column_pages(&ci, &oi, rg_rows, &projected_schema[p_col], col_preds)
            {
                if let Some(st) = stats.as_deref_mut() {
                    st.pages_total += pt;
                    st.pages_pruned += pp;
                }
                *surviving = intersect_row_ranges(surviving, &col_ranges);
            }
            offset_indices[p_col] = Some(oi);
            if surviving.is_empty() {
                break;
            }
        }
    }
    Ok(())
}

/// Convenience helper that reads all surviving batches from `reader` in parallel using `exec`.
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
            target_parallelism: exec.parallelism(),
            ..Default::default()
        },
    )?;

    let schema = source.logical_schema();
    <dyn crate::model::columnar::DynMorselSource<'static>>::drain_parallel(
        &schema,
        source.num_morsels(),
        exec,
        cancel,
        || ParquetError::Cancelled,
        || source.new_worker_state(),
        || source.claim_morsel().map(|m| (0, m)),
        |m, s, b| source.next_batch(m, s, b),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::{NeverCancel, OwnedReadAt};
    use crate::model::columnar::ColumnData;

    fn varint(out: &mut Vec<u8>, mut v: u64) {
        while v >= 0x80 {
            out.push((v as u8 & 0x7F) | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }
    fn zigzag(out: &mut Vec<u8>, v: i64) {
        varint(out, ((v << 1) ^ (v >> 63)) as u64);
    }
    fn fhdr(out: &mut Vec<u8>, last: &mut i16, id: i16, ty: u8) {
        let d = id - *last;
        if (1..=15).contains(&d) {
            out.push(((d as u8) << 4) | ty);
        } else {
            out.push(ty);
            zigzag(out, i64::from(id));
        }
        *last = id;
    }
    fn encode_v1_page(vals: &[i64]) -> Vec<u8> {
        let mut payload = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let mut hdr = Vec::new();
        let mut l = 0;
        fhdr(&mut hdr, &mut l, 1, 5);
        zigzag(&mut hdr, 0); // DATA_PAGE
        fhdr(&mut hdr, &mut l, 2, 5);
        zigzag(&mut hdr, payload.len() as i64);
        fhdr(&mut hdr, &mut l, 3, 5);
        zigzag(&mut hdr, payload.len() as i64);
        fhdr(&mut hdr, &mut l, 5, 12);
        {
            let mut dl = 0;
            fhdr(&mut hdr, &mut dl, 1, 5);
            zigzag(&mut hdr, vals.len() as i64);
            fhdr(&mut hdr, &mut dl, 2, 5);
            zigzag(&mut hdr, 0); // PLAIN
            fhdr(&mut hdr, &mut dl, 3, 5);
            zigzag(&mut hdr, 3); // RLE
            fhdr(&mut hdr, &mut dl, 4, 5);
            zigzag(&mut hdr, 3); // RLE
            hdr.push(0);
        }
        hdr.push(0);
        hdr.extend_from_slice(&payload);
        hdr
    }
    fn build_two_i64_col_parquet(c0: &[i64], c1: &[i64]) -> Vec<u8> {
        assert_eq!(c0.len(), c1.len());
        let nrows = c0.len() as i64;
        let p0 = encode_v1_page(c0);
        let p1 = encode_v1_page(c1);
        let mut file = Vec::from(&b"PAR1"[..]);
        let off0 = file.len() as i64;
        file.extend_from_slice(&p0);
        let off1 = file.len() as i64;
        file.extend_from_slice(&p1);

        let mut footer = Vec::new();
        let mut l = 0;
        fhdr(&mut footer, &mut l, 1, 5);
        zigzag(&mut footer, 1); // version
        // schema: list<SchemaElement> of 3 (root, c0, c1)
        fhdr(&mut footer, &mut l, 2, 9);
        footer.push((3u8 << 4) | 12);
        // root
        {
            let mut sl = 0;
            fhdr(&mut footer, &mut sl, 4, 8);
            varint(&mut footer, 4);
            footer.extend_from_slice(b"root");
            fhdr(&mut footer, &mut sl, 5, 5);
            zigzag(&mut footer, 2);
            footer.push(0);
        }
        // leaf cols
        for name in [b"c0", b"c1"] {
            let mut sl = 0;
            fhdr(&mut footer, &mut sl, 1, 5);
            zigzag(&mut footer, 2); // INT64
            fhdr(&mut footer, &mut sl, 3, 5);
            zigzag(&mut footer, 0); // REQUIRED
            fhdr(&mut footer, &mut sl, 4, 8);
            varint(&mut footer, name.len() as u64);
            footer.extend_from_slice(name);
            footer.push(0);
        }
        fhdr(&mut footer, &mut l, 3, 6);
        zigzag(&mut footer, nrows);
        // row_groups: list<RowGroup> of 1
        fhdr(&mut footer, &mut l, 4, 9);
        footer.push((1u8 << 4) | 12);
        {
            let mut rl = 0;
            fhdr(&mut footer, &mut rl, 1, 9);
            footer.push((2u8 << 4) | 12);
            for (name, off, page_len) in [
                (&b"c0"[..], off0, p0.len() as i64),
                (&b"c1"[..], off1, p1.len() as i64),
            ] {
                let mut cl = 0;
                fhdr(&mut footer, &mut cl, 2, 6);
                zigzag(&mut footer, off);
                fhdr(&mut footer, &mut cl, 3, 12);
                {
                    let mut ml = 0;
                    fhdr(&mut footer, &mut ml, 1, 5);
                    zigzag(&mut footer, 2); // INT64
                    fhdr(&mut footer, &mut ml, 2, 9);
                    footer.push((1u8 << 4) | 5);
                    zigzag(&mut footer, 0); // PLAIN
                    fhdr(&mut footer, &mut ml, 3, 9);
                    footer.push((1u8 << 4) | 8);
                    varint(&mut footer, name.len() as u64);
                    footer.extend_from_slice(name);
                    fhdr(&mut footer, &mut ml, 4, 5);
                    zigzag(&mut footer, 0); // UNCOMPRESSED
                    fhdr(&mut footer, &mut ml, 5, 6);
                    zigzag(&mut footer, nrows);
                    fhdr(&mut footer, &mut ml, 6, 6);
                    zigzag(&mut footer, page_len);
                    fhdr(&mut footer, &mut ml, 7, 6);
                    zigzag(&mut footer, page_len);
                    fhdr(&mut footer, &mut ml, 9, 6);
                    zigzag(&mut footer, off);
                    footer.push(0);
                }
                footer.push(0);
            }
            fhdr(&mut footer, &mut rl, 2, 6);
            zigzag(&mut footer, (p0.len() + p1.len()) as i64);
            fhdr(&mut footer, &mut rl, 3, 6);
            zigzag(&mut footer, nrows);
            footer.push(0);
        }
        footer.push(0);

        let flen = footer.len() as u32;
        file.extend_from_slice(&footer);
        file.extend_from_slice(&flen.to_le_bytes());
        file.extend_from_slice(b"PAR1");
        file
    }

    #[test]
    fn with_file_meta_rereads_footer_when_projection_exceeds_cached_cols() {
        let bytes = build_two_i64_col_parquet(&[10, 20, 30], &[100, 200, 300]);
        let reader: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::from_vec(bytes));

        // Open projecting only column 0; its cached `file_meta()` only parsed col 0 metadata.
        let src0 = ParquetSource::new(Arc::clone(&reader), Some(&[0]), Vec::new(), None).unwrap();
        let meta0 = src0.file_meta();
        assert_eq!(meta0.projected_cols.as_deref(), Some(&[0usize][..]));

        // Re-open with `with_file_meta` projecting column 1: must auto-reread footer instead of
        // failing with `Corrupt("ColumnChunk missing meta_data")`.
        let src1 = ParquetSource::with_file_meta(
            Arc::clone(&reader),
            Arc::clone(&meta0),
            ParquetReadOptions {
                projection: Some(vec![1]),
                ..Default::default()
            },
        )
        .unwrap();
        let mut st = src1.new_worker_state();
        let mut m = src1.claim_morsel().unwrap();
        let mut batch = VectorBatch::new_with_schema(&src1.logical_schema(), BATCH_SIZE);
        assert!(src1.next_batch(&mut m, &mut st, &mut batch).unwrap());
        assert_eq!(batch.len(), 3);
        assert!(matches!(
            &batch.columns[0].data,
            ColumnData::FlatI64(v) if v[..3] == [100, 200, 300]
        ));

        // Re-open with `projection: None` (all columns) also works cleanly.
        let src_all = ParquetSource::with_file_meta(
            reader,
            meta0,
            ParquetReadOptions {
                projection: None,
                ..Default::default()
            },
        )
        .unwrap();
        let mut st_all = src_all.new_worker_state();
        let mut m_all = src_all.claim_morsel().unwrap();
        let mut b_all = VectorBatch::new_with_schema(&src_all.logical_schema(), BATCH_SIZE);
        assert!(
            src_all
                .next_batch(&mut m_all, &mut st_all, &mut b_all)
                .unwrap()
        );
        assert_eq!(b_all.columns.len(), 2);
        assert!(matches!(
            &b_all.columns[0].data,
            ColumnData::FlatI64(v) if v[..3] == [10, 20, 30]
        ));
        assert!(matches!(
            &b_all.columns[1].data,
            ColumnData::FlatI64(v) if v[..3] == [100, 200, 300]
        ));

        // O(1) metadata inspection getters for `stury inspect`.
        let rgs = src_all.row_groups_meta();
        assert_eq!(rgs.len(), 1);
        assert_eq!(rgs[0].num_rows, 3);
        assert_eq!(rgs[0].columns.len(), 2);
        assert_eq!(
            src_all.column_chunk_codec(0, 0),
            Some(CompressionCodec::Uncompressed)
        );
        assert!(src_all.column_chunk_compressed_size(0, 0).unwrap() > 0);
        assert_eq!(src_all.row_group_meta(0), Some(rgs[0].clone()));
        let _ = NeverCancel;
    }

    #[test]
    fn parquet_uuid_logical_type_formats_canonical_rfc4122() {
        let u0 = [
            0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF, 0xFE, 0xDC, 0xBA, 0x98, 0x76, 0x54,
            0x32, 0x10,
        ];
        let u1 = [0u8; 16];
        let mut payload = Vec::with_capacity(32);
        payload.extend_from_slice(&u0);
        payload.extend_from_slice(&u1);
        let mut page = Vec::new();
        let mut l = 0;
        fhdr(&mut page, &mut l, 1, 5);
        zigzag(&mut page, 0); // DATA_PAGE
        fhdr(&mut page, &mut l, 2, 5);
        zigzag(&mut page, payload.len() as i64);
        fhdr(&mut page, &mut l, 3, 5);
        zigzag(&mut page, payload.len() as i64);
        fhdr(&mut page, &mut l, 5, 12);
        {
            let mut dl = 0;
            fhdr(&mut page, &mut dl, 1, 5);
            zigzag(&mut page, 2);
            fhdr(&mut page, &mut dl, 2, 5);
            zigzag(&mut page, 0); // PLAIN
            fhdr(&mut page, &mut dl, 3, 5);
            zigzag(&mut page, 3);
            fhdr(&mut page, &mut dl, 4, 5);
            zigzag(&mut page, 3);
            page.push(0);
        }
        page.push(0);
        page.extend_from_slice(&payload);

        let mut file = Vec::from(&b"PAR1"[..]);
        let off = file.len() as i64;
        file.extend_from_slice(&page);

        let mut footer = Vec::new();
        let mut l = 0;
        fhdr(&mut footer, &mut l, 1, 5);
        zigzag(&mut footer, 1);
        fhdr(&mut footer, &mut l, 2, 9);
        footer.push((2u8 << 4) | 12);
        {
            let mut sl = 0;
            fhdr(&mut footer, &mut sl, 4, 8);
            varint(&mut footer, 4);
            footer.extend_from_slice(b"root");
            fhdr(&mut footer, &mut sl, 5, 5);
            zigzag(&mut footer, 1);
            footer.push(0);
        }
        {
            let mut sl = 0;
            fhdr(&mut footer, &mut sl, 1, 5);
            zigzag(&mut footer, 7); // FIXED_LEN_BYTE_ARRAY
            fhdr(&mut footer, &mut sl, 2, 5);
            zigzag(&mut footer, 16); // type_length = 16
            fhdr(&mut footer, &mut sl, 3, 5);
            zigzag(&mut footer, 0); // REQUIRED
            fhdr(&mut footer, &mut sl, 4, 8);
            varint(&mut footer, 2);
            footer.extend_from_slice(b"id");
            fhdr(&mut footer, &mut sl, 10, 12); // logicalType = UUID (field 14)
            {
                let mut ll = 0;
                fhdr(&mut footer, &mut ll, 14, 12);
                footer.push(0);
                footer.push(0);
            }
            footer.push(0);
        }
        fhdr(&mut footer, &mut l, 3, 6);
        zigzag(&mut footer, 2);
        fhdr(&mut footer, &mut l, 4, 9);
        footer.push((1u8 << 4) | 12);
        {
            let mut rl = 0;
            fhdr(&mut footer, &mut rl, 1, 9);
            footer.push((1u8 << 4) | 12);
            {
                let mut cl = 0;
                fhdr(&mut footer, &mut cl, 2, 6);
                zigzag(&mut footer, off);
                fhdr(&mut footer, &mut cl, 3, 12);
                {
                    let mut ml = 0;
                    fhdr(&mut footer, &mut ml, 1, 5);
                    zigzag(&mut footer, 7);
                    fhdr(&mut footer, &mut ml, 2, 9);
                    footer.push((1u8 << 4) | 5);
                    zigzag(&mut footer, 0);
                    fhdr(&mut footer, &mut ml, 3, 9);
                    footer.push((1u8 << 4) | 8);
                    varint(&mut footer, 2);
                    footer.extend_from_slice(b"id");
                    fhdr(&mut footer, &mut ml, 4, 5);
                    zigzag(&mut footer, 0);
                    fhdr(&mut footer, &mut ml, 5, 6);
                    zigzag(&mut footer, 2);
                    fhdr(&mut footer, &mut ml, 6, 6);
                    zigzag(&mut footer, page.len() as i64);
                    fhdr(&mut footer, &mut ml, 7, 6);
                    zigzag(&mut footer, page.len() as i64);
                    fhdr(&mut footer, &mut ml, 9, 6);
                    zigzag(&mut footer, off);
                    footer.push(0);
                }
                footer.push(0);
            }
            fhdr(&mut footer, &mut rl, 2, 6);
            zigzag(&mut footer, page.len() as i64);
            fhdr(&mut footer, &mut rl, 3, 6);
            zigzag(&mut footer, 2);
            footer.push(0);
        }
        footer.push(0);
        let flen = footer.len() as u32;
        file.extend_from_slice(&footer);
        file.extend_from_slice(&flen.to_le_bytes());
        file.extend_from_slice(b"PAR1");

        let reader: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::from_vec(file));
        let src = ParquetSource::new(reader, None, Vec::new(), None).unwrap();
        assert_eq!(src.logical_schema(), vec![LogicalType::Utf8]);
        let mut st = src.new_worker_state();
        let mut m = src.claim_morsel().unwrap();
        let mut batch = VectorBatch::new_with_schema(&src.logical_schema(), BATCH_SIZE);
        assert!(src.next_batch(&mut m, &mut st, &mut batch).unwrap());
        assert_eq!(batch.len(), 2);
        assert_eq!(
            batch.columns[0].slice_row_typed_scalar(0),
            ScalarValue::Utf8(String::from("01234567-89ab-cdef-fedc-ba9876543210"))
        );
        assert_eq!(
            batch.columns[0].slice_row_typed_scalar(1),
            ScalarValue::Utf8(String::from("00000000-0000-0000-0000-000000000000"))
        );
    }
}
