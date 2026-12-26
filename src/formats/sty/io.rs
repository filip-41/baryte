//! Deterministic parallel `.sty` stripe writer (`StyWriter`, `write_sty_batches`), bounded
//! zero-panic reader (`StyReader`, `validate_sty`), and lock-free `ReadAt` [`MorselSource`]
//! (`StyFileSource`, `read_sty_batches`) (`#![forbid(unsafe_code)]`, `no_std + alloc`).

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::any::Any;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use crate::host::{ByteWrite, CancelToken, Executor, NeverCancel, ReadAt, SyncLock};
use crate::io::compress::{BlockDecompressor, compress_block};
use crate::model::SourceError;
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, BufferBacking, BufferBackingList, CmpOp, ColumnData,
    ColumnPredicate, ColumnVector, DictKeys, DynamicFilter, DynamicFilterSlot, LogicalType,
    MorselSource, NumericDriftMode, OwnedBatch, PredicateOp, PruningStats, ScanPredicate,
    SelectivityGate, StringView, ValidityBitmap, VariantColumn, VectorBatch, append_or_promote,
    apply_dynamic_filters_to_batch, eval_column_predicate,
};
use crate::model::format::FormatId;
use crate::model::sketches::UltraLogLog;
use crate::model::write::{
    BatchChunkBuilder, EncodedChunk, FormatBatchWriter, WriteError, WriteOptions, WriteReport,
};

use super::StyError;
use super::cascade::{
    EncodeScratch, EncodedChunkInto, ShredPathInfo, decode_data_page, decode_dict_page,
    decode_shredded_variant_page, encode_column_chunk_into, encode_shred_path, flatten_dict_slice,
};
use super::cst_slab;
use super::footer::{
    DecodedSchema, FooterPageDesc, NONE_IDX, StringPool, StringPoolBuilder, StyAuxSlabEntry,
    StyColumnChunkDesc, StyColumnDesc, StyFooter, StyFooterHeader, StyStripeDesc,
    StyVariantShredNode, encode_schema_cols,
};
use super::stats::{
    SBBF_ALG_PARQUET_256B, SBBF_HASH_XXH64_SEED0, SketchKind, StySbbfDirEntry, StySketchEntry,
    StyZoneMapEntry, ULL_M, ULL_P, ZoneMapAccum, build_sbbf_parquet, decode_sbbf_parquet,
    decode_ull_wire, encode_ull_wire, finish_sbbf_parquet, hash_column_into, hash_dict_slices_into,
    sbbf_may_match, try_hash_small_int_domain, ull_ndv_u32, variant_shred_may_match,
    zone_map_may_match,
};
use super::variant_shred::{SHRED_COL_NONE, SHRED_FLAG_RESIDUAL_ALL_NULL, ShredKind};
use super::wire::{
    BlockCodec, DEFAULT_PAGE_ALIGN_EXP, ENDIAN_TAG_LE, HEADER_LEN, MAJOR_VERSION, MAX_CASCADE,
    MAX_FOOTER_UNCOMPRESSED_BYTES, MAX_PAGE_ALIGN_EXP, MAX_PAGE_UNCOMPRESSED_BYTES, META_ALIGN_EXP,
    MIN_FILE_SIZE, MIN_PAGE_ALIGN_EXP, MINOR_VERSION, PAGE_HEADER_LEN, PageKind, StyHeader,
    StyPageFrameHeader, StyTrailer, TRAILER_LEN, align_up, cap_flags, compute_masked_crc,
    decompress_checked, footer_flags, header_flags, pad_to_align, try_alloc_zeroed, try_vec,
    verify_masked_crc, wire_len_to_usize, xxh64_seed0,
};

const DEFAULT_STRIPE_ROWS: usize = 262_144;
const DEFAULT_STRIPE_BYTES: usize = 32 * 1024 * 1024;
const DEFAULT_PAGE_TARGET_BYTES: usize = 128 * 1024;
const TAIL_PREFETCH_BYTES: usize = 64 * 1024;

#[inline]
fn is_hashable_type(ty: &LogicalType) -> bool {
    !matches!(
        ty.unwrap_dict(),
        LogicalType::Null | LogicalType::List(_) | LogicalType::Struct(_) | LogicalType::Variant
    )
}

// ============================================================================
// Public Options, Scan Stats & File Metadata
// ============================================================================

/// Configuration controlling `.sty` (`STYF v1.0`) container writing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StyWriteOptions {
    /// Target maximum rows per stripe (default `262,144`).
    pub stripe_row_limit: usize,
    /// Target maximum buffered raw bytes per stripe (default `32 MiB`).
    pub stripe_byte_limit: usize,
    /// Target uncompressed page size in bytes (default `128 KiB`).
    pub page_target_bytes: usize,
    /// Power-of-two page alignment exponent (`6..=12`, default `6` => `64 B`).
    pub page_align_exp: u8,
    /// Emit out-of-line Split Block Bloom Filters per stripe column chunk (default `true`).
    pub enable_sbbf: bool,
    /// Emit file-level UltraLogLog sketches in Footer Section 7 (default `true`).
    pub enable_sketches: bool,
    /// Emit per-page zone-map entries in Footer Section 6 (default `true`).
    pub enable_page_zone_maps: bool,
    /// Mark file header with `DETERMINISTIC_BUILD` flag (default `true`).
    pub deterministic: bool,
    /// Mark file header with `SORTED_BY_PK` flag for `.dbsty/` segments (default `false`).
    pub sorted_by_pk: bool,
    /// Mark file header with `IMMUTABLE_DBSTY_SEGMENT` flag (default `false`).
    pub immutable_dbsty_segment: bool,
    /// Optional logical epoch or deterministic seed recorded in `StyHeader` (default `0`).
    pub writer_epoch: u64,
    /// Compress the `STFD` footer with the configured block codec (default `false`).
    pub compress_footer: bool,
    pub(crate) block_codec: BlockCodec,
}

impl Default for StyWriteOptions {
    #[inline]
    fn default() -> Self {
        Self {
            stripe_row_limit: DEFAULT_STRIPE_ROWS,
            stripe_byte_limit: DEFAULT_STRIPE_BYTES,
            page_target_bytes: DEFAULT_PAGE_TARGET_BYTES,
            page_align_exp: DEFAULT_PAGE_ALIGN_EXP,
            enable_sbbf: true,
            enable_sketches: true,
            enable_page_zone_maps: true,
            deterministic: true,
            sorted_by_pk: false,
            immutable_dbsty_segment: false,
            writer_epoch: 0,
            compress_footer: false,
            block_codec: BlockCodec::Lz4Raw,
        }
    }
}

impl StyWriteOptions {
    /// Builds [`StyWriteOptions`] from generic [`WriteOptions`].
    #[must_use]
    pub fn from_write_options(opts: &WriteOptions) -> Self {
        Self {
            stripe_byte_limit: opts.max_row_group_bytes.clamp(64 * 1024, 256 * 1024 * 1024),
            ..Self::default()
        }
    }
    /// Disables Stage-1 block compression.
    #[must_use]
    pub const fn with_uncompressed(mut self) -> Self {
        self.block_codec = BlockCodec::None;
        self
    }
    /// Selects Stage-1 Snappy block compression.
    #[must_use]
    pub const fn with_snappy(mut self) -> Self {
        self.block_codec = BlockCodec::Snappy;
        self
    }
    /// Selects Stage-1 `LZ4_RAW` block compression (default).
    #[must_use]
    pub const fn with_lz4(mut self) -> Self {
        self.block_codec = BlockCodec::Lz4Raw;
        self
    }
    /// Selects Stage-1 Zstandard block compression (requires `io-zstd` or `io-zstd-c`).
    #[must_use]
    pub const fn with_zstd(mut self) -> Self {
        self.block_codec = BlockCodec::Zstd;
        self
    }
    /// Selects Stage-1 Gzip block compression (requires `io-gzip`).
    #[must_use]
    pub const fn with_gzip(mut self) -> Self {
        self.block_codec = BlockCodec::Gzip;
        self
    }
    /// Sets `header_flags::SORTED_BY_PK` on the emitted file header.
    #[must_use]
    pub const fn with_sorted_by_pk(mut self, sorted: bool) -> Self {
        self.sorted_by_pk = sorted;
        self
    }
    /// Sets `header_flags::IMMUTABLE_DBSTY_SEGMENT` on the emitted file header.
    #[must_use]
    pub const fn with_immutable_dbsty_segment(mut self, imm: bool) -> Self {
        self.immutable_dbsty_segment = imm;
        self
    }

    fn validate(&self) -> Result<(), StyError> {
        if !(MIN_PAGE_ALIGN_EXP..=MAX_PAGE_ALIGN_EXP).contains(&self.page_align_exp)
            || self.stripe_row_limit == 0
            || self.stripe_byte_limit == 0
            || self.page_target_bytes == 0
        {
            return Err(StyError::InvalidArgument("invalid StyWriteOptions"));
        }
        Ok(())
    }

    fn footer_codec(&self) -> BlockCodec {
        match (self.compress_footer, self.block_codec) {
            (false, _) | (_, BlockCodec::None) => BlockCodec::None,
            (true, BlockCodec::Zstd) => BlockCodec::Zstd,
            (true, _) => BlockCodec::Lz4Raw,
        }
    }
}

/// Configuration controlling `.sty` reading, projection, predicate pushdown, and memory caps.
#[derive(Clone)]
pub struct StyReadOptions {
    /// Optional zero-based top-level column indices to project (`None` = all columns).
    pub projection: Option<Vec<usize>>,
    /// Pushdown predicates indexed by projected column index (`0..projected_cols`).
    pub predicates: Vec<ScanPredicate>,
    /// Optional memory-budget account for owned decoded buffers.
    pub budget: Option<Arc<dyn BudgetAccount>>,
    /// Optional runtime dynamic filter slot published by hash joins / top-N operators.
    pub dynamic_filter: Option<Arc<DynamicFilterSlot>>,
    /// Maximum allowed uncompressed page size (clamped to `32 MiB`).
    pub max_page_bytes: usize,
    /// Maximum allowed uncompressed footer size (clamped to `64 MiB`).
    pub max_footer_bytes: usize,
    /// Verify masked Castagnoli CRC32C on every page payload (default `true`).
    pub verify_crc: bool,
}

impl core::fmt::Debug for StyReadOptions {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StyReadOptions")
            .field("projection", &self.projection)
            .field("predicates", &self.predicates)
            .field("has_budget", &self.budget.is_some())
            .field("has_dynamic_filter", &self.dynamic_filter.is_some())
            .field("max_page_bytes", &self.max_page_bytes)
            .field("max_footer_bytes", &self.max_footer_bytes)
            .field("verify_crc", &self.verify_crc)
            .finish()
    }
}

impl Default for StyReadOptions {
    #[inline]
    fn default() -> Self {
        Self {
            projection: None,
            predicates: Vec::new(),
            budget: None,
            dynamic_filter: None,
            max_page_bytes: MAX_PAGE_UNCOMPRESSED_BYTES,
            max_footer_bytes: MAX_FOOTER_UNCOMPRESSED_BYTES,
            verify_crc: true,
        }
    }
}

/// Pruning counters accumulated while opening and scanning a [`StyFileSource`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StyScanStats {
    /// Total stripes declared in the `.sty` footer.
    pub stripes_total: u64,
    /// Stripes skipped via chunk zone maps, SBBF bloom filters, or dynamic filters.
    pub stripes_pruned: u64,
    /// Total data pages inspected during scanning.
    pub pages_total: u64,
    /// Data pages skipped via page zone maps or late materialization without reading/decoding.
    pub pages_pruned: u64,
}

/// Validated file-level metadata loaded once when opening a `.sty` container.
#[derive(Debug, Clone)]
pub struct StyFileMeta {
    pub(crate) header: StyHeader,
    pub(crate) trailer: StyTrailer,
    pub(crate) footer: StyFooter,
    pub(crate) schema: DecodedSchema,
}

impl StyFileMeta {
    /// Returns the exact total logical row count recorded in the verified footer.
    #[inline]
    #[must_use]
    pub const fn row_count(&self) -> u64 {
        self.trailer.total_row_count
    }
    /// Returns the number of top-level logical columns.
    #[inline]
    #[must_use]
    pub fn column_count(&self) -> usize {
        self.schema.names.len()
    }
    /// Returns the number of horizontal stripes.
    #[inline]
    #[must_use]
    pub fn stripe_count(&self) -> usize {
        self.footer.stripes.len()
    }
    /// Returns the logical row count of `stripe_idx`, if in bounds.
    #[inline]
    #[must_use]
    pub fn stripe_row_count(&self, i: usize) -> Option<u32> {
        self.footer.stripes.get(i).map(|s| s.row_count)
    }
    /// Returns the starting zero-based file row ordinal of `stripe_idx`, if in bounds.
    #[inline]
    #[must_use]
    pub fn stripe_first_row(&self, i: usize) -> Option<u64> {
        self.footer.stripes.get(i).map(|s| s.first_row_ordinal)
    }
    /// Returns the top-level column names in schema order.
    #[must_use]
    pub fn column_names(&self) -> Vec<String> {
        self.schema.names.clone()
    }
    /// Returns the top-level [`LogicalType`]s in schema order.
    #[must_use]
    pub fn logical_types(&self) -> Vec<LogicalType> {
        self.schema.types.clone()
    }
    /// Returns cumulative uncompressed table byte size recorded in the footer.
    #[inline]
    #[must_use]
    pub const fn table_raw_bytes(&self) -> u64 {
        self.footer.header.table_raw_bytes
    }
    /// Returns cumulative stored table byte size recorded in the footer.
    #[inline]
    #[must_use]
    pub const fn table_stored_bytes(&self) -> u64 {
        self.footer.header.table_stored_bytes
    }
    /// Returns `StyHeader.header_flags`.
    #[inline]
    #[must_use]
    pub const fn header_flags(&self) -> u32 {
        self.header.header_flags
    }
    /// Returns `StyHeader.cap_flags`.
    #[inline]
    #[must_use]
    pub const fn cap_flags(&self) -> u64 {
        self.header.cap_flags
    }
    /// Returns `true` if an auxiliary slab with `key` (such as `"sty.cst"`) is present.
    #[must_use]
    pub fn has_aux_slab(&self, key: &str) -> bool {
        self.footer
            .aux_slabs
            .iter()
            .any(|a| self.footer.string_pool.get_str(a.key_str_id).ok() == Some(key))
    }
    /// Returns `true` if Footer Section 2 contains shredded VARIANT descriptors.
    #[inline]
    #[must_use]
    pub fn has_shredded_variant(&self) -> bool {
        !self.footer.variant_shred.is_empty()
    }
    /// Returns `(field_path, residual_all_null)` pairs recorded in Footer Section 2 for `col_idx`.
    #[must_use]
    pub fn variant_shred_paths(&self, col_idx: usize) -> Vec<(String, bool)> {
        let Some(&rid) = self.schema.top_col_ids.get(col_idx) else {
            return Vec::new();
        };
        self.footer
            .variant_shred
            .iter()
            .filter(|n| n.root_variant_col_id == rid)
            .filter_map(|n| {
                Some((
                    String::from(self.footer.string_pool.get_str(n.field_path_str_id).ok()?),
                    n.is_residual_all_null(),
                ))
            })
            .collect()
    }
    /// Returns hydrated file-level [`PruningStats`] for top-level column `col_idx`.
    #[must_use]
    pub fn column_pruning_stats(&self, col_idx: usize) -> Option<PruningStats> {
        let ty = self.schema.types.get(col_idx)?;
        Some(self.column_zone_map(col_idx)?.to_pruning_stats(
            ty,
            &self.footer.string_pool,
            None,
            None,
            None,
        ))
    }
    /// Returns hydrated stripe-chunk [`PruningStats`] for `(stripe_idx, col_idx)`.
    #[must_use]
    pub fn chunk_pruning_stats(&self, stripe_idx: usize, col_idx: usize) -> Option<PruningStats> {
        let (st, ty) = (
            self.footer.stripes.get(stripe_idx)?,
            self.schema.types.get(col_idx)?,
        );
        let ch = self
            .footer
            .col_chunks
            .get((st.chunk_start_idx as usize).checked_add(col_idx)?)?;
        let zm = (ch.chunk_zone_stat_idx != NONE_IDX)
            .then(|| self.footer.zone_maps.get(ch.chunk_zone_stat_idx as usize))
            .flatten()?;
        let sbbf = (ch.chunk_sbbf_idx != NONE_IDX)
            .then(|| self.footer.sbbf_dir.get(ch.chunk_sbbf_idx as usize))
            .flatten();
        Some(zm.to_pruning_stats(
            ty,
            &self.footer.string_pool,
            Some(ch.stored_byte_len),
            Some(ch.uncompressed_byte_len),
            sbbf,
        ))
    }
    /// Returns the hydrated file-level [`UltraLogLog`] cardinality sketch for `col_idx`, if present.
    #[must_use]
    pub fn column_ull_sketch(&self, col_idx: usize) -> Option<UltraLogLog> {
        decode_ull_wire(self.column_ull_sketch_blob(col_idx)?)
    }
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn column_zone_map(&self, col_idx: usize) -> Option<&StyZoneMapEntry> {
        let d = self
            .footer
            .schema_cols
            .get(*self.schema.top_col_ids.get(col_idx)? as usize)?;
        (d.col_zone_stat_idx != NONE_IDX)
            .then(|| self.footer.zone_maps.get(d.col_zone_stat_idx as usize))
            .flatten()
    }
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn column_ull_sketch_blob(&self, col_idx: usize) -> Option<&[u8]> {
        let d = self
            .footer
            .schema_cols
            .get(*self.schema.top_col_ids.get(col_idx)? as usize)?;
        let (e, b) = (d.col_ull_sketch_idx != NONE_IDX)
            .then(|| self.footer.sketches.get(d.col_ull_sketch_idx as usize))
            .flatten()?;
        (e.sketch_kind == SketchKind::UltraLogLog).then_some(b.as_slice())
    }
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub(crate) const fn string_pool(&self) -> &StringPool {
        &self.footer.string_pool
    }
}

// ============================================================================
// Encoded Stripe Intermediate (Worker-Built, Relocated Deterministically)
// ============================================================================

struct EncodedChunkRel {
    physical_col_id: u32,
    rel_offset: u64,
    stored_len: u64,
    uncompressed_len: u64,
    row_count: u32,
    null_count: u32,
    dict_page: Option<(u64, u32, StyPageFrameHeader)>,
    data_pages: Vec<(u64, u32, StyPageFrameHeader, Option<ZoneMapAccum>)>,
    chunk_zone: ZoneMapAccum,
    sbbf_blob: Option<(Vec<u8>, u32, u32, u32)>,
    ull: Option<UltraLogLog>,
    variant_shred_paths: Vec<ShredPathInfo>,
}

struct EncodedStripe {
    row_count: u32,
    raw_bytes: u64,
    stripe_bytes: Vec<u8>,
    chunks: Vec<EncodedChunkRel>,
}

fn encode_stripe_from_cols(
    cols: &[ColumnVector<'_>],
    raw_len: usize,
    top_col_ids: &[u32],
    schema: &[LogicalType],
    opts: &StyWriteOptions,
    scratch: &mut EncodeScratch,
) -> Result<EncodedStripe, StyError> {
    let align = 1usize << opts.page_align_exp;
    let row_count = u32::try_from(raw_len).map_err(|_| StyError::CorruptFormat("stripe rows"))?;
    let (mut buf, mut chunks, mut total_raw) = (
        Vec::with_capacity(
            raw_len
                .saturating_mul(schema.len())
                .saturating_mul(2)
                .min(4 << 20),
        ),
        try_vec(schema.len())?,
        0u64,
    );
    for (ci, (col, ty)) in cols.iter().zip(schema).enumerate() {
        pad_to_align(&mut buf, align)?;
        let (chunk_start, phys_id) = (buf.len() as u64, top_col_ids[ci]);
        let EncodedChunkInto {
            dict_page,
            data_pages,
            variant_shred_paths,
            dict_vals,
            dense_step1,
        } = encode_column_chunk_into(
            col,
            0,
            phys_id,
            opts.page_target_bytes,
            opts.block_codec,
            align,
            scratch,
            &mut buf,
        )?;
        let (mut uncomp_sum, mut null_sum) = (0u64, 0u32);
        if let Some((_, _, ref dh)) = dict_page {
            uncomp_sum = uncomp_sum.saturating_add(u64::from(dh.uncompressed_logical_len));
        }
        let mut chunk_zone = ZoneMapAccum::new(ty);
        let mut data_rels = try_vec(data_pages.len())?;
        for (off, pad, hdr) in data_pages {
            uncomp_sum = uncomp_sum.saturating_add(u64::from(hdr.uncompressed_logical_len));
            null_sum = null_sum.saturating_add(hdr.null_count);
            let pzone = opts.enable_page_zone_maps.then(|| {
                let mut z = ZoneMapAccum::new(ty);
                let s = hdr.first_row_in_stripe as usize;
                z.observe_column(col, s, s + hdr.row_count as usize);
                chunk_zone.merge(&z);
                z
            });
            data_rels.push((off, pad, hdr, pzone));
        }
        if !opts.enable_page_zone_maps || data_rels.is_empty() {
            chunk_zone.observe_column(col, 0, col.len());
        }
        let hashable = (opts.enable_sbbf || opts.enable_sketches) && is_hashable_type(ty);
        let sbbf_worthy = hashable
            && opts.enable_sbbf
            && !col.is_empty()
            && !dense_step1
            && !matches!(ty.unwrap_dict(), LogicalType::Bool | LogicalType::Float64);
        let mut ull = (hashable && opts.enable_sketches).then(|| {
            if dict_vals.is_none() && col.len() > 512 {
                UltraLogLog::from_registers(ULL_P, &[0u8; ULL_M])
                    .unwrap_or_else(|| UltraLogLog::with_precision(ULL_P))
            } else {
                UltraLogLog::with_precision(ULL_P)
            }
        });
        let sbbf_blob = if !hashable {
            None
        } else if let Some(dvals) = dict_vals.as_deref() {
            let mut sbbf = sbbf_worthy.then(|| build_sbbf_parquet(dvals.len()));
            let ndv = hash_dict_slices_into(dvals, ull.as_mut(), sbbf.as_mut());
            if let Some(mut f) = sbbf
                && ndv > 0
            {
                Some(finish_sbbf_parquet(&mut f, ndv)?)
            } else {
                None
            }
        } else if let Some((ndv, sbbf)) =
            try_hash_small_int_domain(col, &chunk_zone, ull.as_mut(), sbbf_worthy)
        {
            if let Some(mut f) = sbbf
                && ndv > 0
            {
                Some(finish_sbbf_parquet(&mut f, ndv)?)
            } else {
                None
            }
        } else {
            let mut sbbf = sbbf_worthy.then(|| build_sbbf_parquet(col.len().min(65_536)));
            let hashed = hash_column_into(col, ull.as_mut(), sbbf.as_mut());
            if let Some(mut f) = sbbf
                && hashed > 0
            {
                let est = ull
                    .as_ref()
                    .map_or(hashed, |u| (ull_ndv_u32(u) as usize).max(1));
                Some(finish_sbbf_parquet(&mut f, est.min(hashed))?)
            } else {
                None
            }
        };
        total_raw = total_raw.saturating_add(uncomp_sum);
        chunks.push(EncodedChunkRel {
            physical_col_id: phys_id,
            rel_offset: chunk_start,
            stored_len: buf.len() as u64 - chunk_start,
            uncompressed_len: uncomp_sum,
            row_count,
            null_count: null_sum,
            dict_page,
            data_pages: data_rels,
            chunk_zone,
            sbbf_blob,
            ull,
            variant_shred_paths,
        });
    }
    pad_to_align(&mut buf, align)?;
    Ok(EncodedStripe {
        row_count,
        raw_bytes: total_raw,
        stripe_bytes: buf,
        chunks,
    })
}

fn encode_stripe_from_batch(
    batch: &OwnedBatch,
    top_col_ids: &[u32],
    schema: &[LogicalType],
    opts: &StyWriteOptions,
    scratch: &mut EncodeScratch,
) -> Result<EncodedStripe, StyError> {
    encode_stripe_from_cols(
        &batch.columns,
        batch.raw_len,
        top_col_ids,
        schema,
        opts,
        scratch,
    )
}

fn patch_stripe_ordinal(stripe: &mut EncodedStripe, ord: u32) {
    let mut patch = |off: u64, hdr: &mut StyPageFrameHeader| {
        hdr.stripe_ordinal = ord;
        let o = off as usize;
        stripe.stripe_bytes[o..o + PAGE_HEADER_LEN].copy_from_slice(&hdr.encode());
    };
    for ch in &mut stripe.chunks {
        if let Some((o, _, ref mut h)) = ch.dict_page {
            patch(o, h);
        }
        for (o, _, h, _) in &mut ch.data_pages {
            patch(*o, h);
        }
    }
}

// ============================================================================
// Streaming Writer (`StyWriter` implementing `FormatBatchWriter`)
// ============================================================================

#[inline]
fn dict_values_same(dv: &ColumnVector<'static>, sv: &ColumnVector<'_>) -> bool {
    if dv.len() != sv.len() || !dv.is_fast_all_valid() || !sv.is_fast_all_valid() {
        return false;
    }
    match (&dv.data, &sv.data) {
        (
            ColumnData::StringView {
                views: a,
                buffers: ab,
            },
            ColumnData::StringView {
                views: b,
                buffers: bb,
            },
        ) => {
            a == b
                && ab.len() == bb.len()
                && ab.as_slice().iter().zip(bb.as_slice()).all(|(x, y)| {
                    x.as_slice().as_ptr() == y.as_slice().as_ptr() && x.len() == y.len()
                })
        }
        _ => false,
    }
}

#[derive(Default)]
struct StripeAccum {
    cols: Vec<ColumnVector<'static>>,
    str_bufs: Vec<Vec<u8>>,
    str_prev_bytes: Vec<usize>,
    rows: usize,
    bytes: usize,
}

impl StripeAccum {
    fn flush_str_buf(&mut self, ci: usize) {
        if self.str_bufs[ci].is_empty() {
            return;
        }
        let buf = core::mem::take(&mut self.str_bufs[ci]);
        self.str_prev_bytes[ci] = buf.len();
        if let ColumnData::StringView { buffers, .. } = &mut self.cols[ci].data {
            let _ = buffers.push(BufferBacking::from_vec(buf));
        }
    }

    fn flush_all_str_bufs(&mut self) {
        for ci in 0..self.str_bufs.len() {
            self.flush_str_buf(ci);
        }
    }

    fn append_col_fast(&mut self, ci: usize, src: &ColumnVector<'_>) -> Option<usize> {
        let dst = &mut self.cols[ci];
        if !dst.is_fast_all_valid()
            || dst.has_absent()
            || !src.is_fast_all_valid()
            || src.has_absent()
        {
            return None;
        }
        macro_rules! flat_ext {
            ($d:expr, $s:expr, $w:expr) => {{
                $d.extend_from_slice($s);
                Some($s.len() * $w)
            }};
        }
        match (&mut dst.data, &src.data) {
            (ColumnData::FlatBool(d), ColumnData::FlatBool(s)) => flat_ext!(d, s, 1),
            (ColumnData::FlatI32(d), ColumnData::FlatI32(s)) => flat_ext!(d, s, 4),
            (ColumnData::FlatI64(d), ColumnData::FlatI64(s)) => flat_ext!(d, s, 8),
            (ColumnData::FlatU64(d), ColumnData::FlatU64(s)) => flat_ext!(d, s, 8),
            (ColumnData::FlatI128(d), ColumnData::FlatI128(s)) => flat_ext!(d, s, 16),
            (ColumnData::FlatF64(d), ColumnData::FlatF64(s)) => flat_ext!(d, s, 8),
            (
                ColumnData::Dictionary {
                    keys: dk,
                    values: dv,
                },
                ColumnData::Dictionary {
                    keys: sk,
                    values: sv,
                },
            ) if dict_values_same(dv, sv) => {
                let add = match sk {
                    DictKeys::U16(v) => v.len() * 2,
                    DictKeys::U32(v) => v.len() * 4,
                };
                dk.extend_from(sk);
                Some(add)
            }
            (
                ColumnData::StringView {
                    views: dv,
                    buffers: db,
                },
                ColumnData::StringView {
                    views: sv,
                    buffers: sb,
                },
            ) => {
                if sb.is_empty() {
                    dv.extend_from_slice(sv);
                    return Some(sv.len() * 16);
                }
                if self.str_bufs[ci].is_empty()
                    && sb
                        .as_slice()
                        .iter()
                        .all(|b| matches!(b, BufferBacking::Owned { .. }))
                {
                    let mut map = Vec::with_capacity(sb.len());
                    let mut identity = true;
                    for (i, b) in sb.as_slice().iter().enumerate() {
                        let (ptr, len) = (b.as_slice().as_ptr(), b.len());
                        let dst_idx = if let Some(pos) = db
                            .as_slice()
                            .iter()
                            .position(|e| e.as_slice().as_ptr() == ptr && e.len() == len)
                        {
                            pos as u32
                        } else if let BufferBacking::Owned { buf, offset, len } = b {
                            db.push(BufferBacking::Owned {
                                buf: Arc::clone(buf),
                                offset: *offset,
                                len: *len,
                            })
                        } else {
                            unreachable!()
                        };
                        if dst_idx as usize != i {
                            identity = false;
                        }
                        map.push(dst_idx);
                    }
                    let mut add_bytes = sv.len() * 16;
                    if identity {
                        dv.extend_from_slice(sv);
                        for v in sv {
                            if !v.is_inline() {
                                add_bytes = add_bytes.saturating_add(v.len());
                            }
                        }
                    } else {
                        dv.reserve(sv.len());
                        for &v in sv {
                            if v.is_inline() {
                                dv.push(v);
                            } else {
                                add_bytes = add_bytes.saturating_add(v.len());
                                let bidx = map[v.buf_idx().unwrap_or(0) as usize];
                                dv.push(v.with_loc(bidx, v.offset().unwrap_or(0)));
                            }
                        }
                    }
                    return Some(add_bytes);
                }
                if !db.is_empty() {
                    return None;
                }
                let sbuf = &mut self.str_bufs[ci];
                let mut add_bytes = 0usize;
                for v in sv {
                    if !v.is_inline() {
                        add_bytes = add_bytes.saturating_add(v.len());
                    }
                }
                if sbuf.len().saturating_add(add_bytes) > i32::MAX as usize {
                    return None;
                }
                if sbuf.is_empty() && self.str_prev_bytes[ci] > add_bytes {
                    sbuf.reserve(self.str_prev_bytes[ci]);
                } else {
                    sbuf.reserve(add_bytes);
                }
                dv.reserve(sv.len());
                let sbs = sb.as_slice();
                for &v in sv {
                    if v.is_inline() {
                        dv.push(v);
                    } else {
                        let b = v.as_bytes(sbs);
                        let off = sbuf.len() as u32;
                        sbuf.extend_from_slice(b);
                        dv.push(StringView::new_outline(b, 0, off));
                    }
                }
                Some(sv.len() * 16 + add_bytes)
            }
            _ => None,
        }
    }

    fn push(&mut self, batch: &VectorBatch<'_>, opts: &StyWriteOptions) -> bool {
        if batch.is_empty() {
            return false;
        }
        let n = batch.len();
        let dense_src = batch.sel.is_none();
        if self.cols.is_empty() {
            let nc = batch.columns.len();
            self.cols = Vec::with_capacity(nc);
            self.str_bufs = (0..nc).map(|_| Vec::new()).collect();
            self.str_prev_bytes = vec![0; nc];
            for col in &batch.columns {
                self.cols
                    .push(ColumnVector::new_empty(col.logical_type.clone(), n));
            }
        }
        let mut bb = 0usize;
        let compacted_batch = (!dense_src).then(|| {
            let mut b = batch.clone();
            b.compact();
            b
        });
        let src_cols = compacted_batch
            .as_ref()
            .map_or(batch.columns.as_slice(), |b| b.columns.as_slice());
        for (ci, src) in src_cols.iter().enumerate() {
            if let Some(added) = self.append_col_fast(ci, src) {
                bb = bb.saturating_add(added);
                continue;
            }
            self.flush_str_buf(ci);
            let dst = &mut self.cols[ci];
            if dst.is_empty() && self.rows == 0 {
                *dst = src.clone().into_owned();
            } else {
                let owned = src.clone().into_owned();
                let mixed_dict = matches!(dst.data, ColumnData::Dictionary { .. })
                    != matches!(owned.data, ColumnData::Dictionary { .. });
                if mixed_dict {
                    if matches!(dst.data, ColumnData::Dictionary { .. })
                        && let Ok(flat) = flatten_dict_slice(dst, 0, dst.len())
                    {
                        *dst = flat;
                    }
                    let rhs = if matches!(owned.data, ColumnData::Dictionary { .. })
                        && let Ok(flat) = flatten_dict_slice(&owned, 0, owned.len())
                    {
                        flat
                    } else {
                        owned
                    };
                    append_or_promote(dst, &rhs, NumericDriftMode::Sql3vl, None);
                } else {
                    append_or_promote(dst, &owned, NumericDriftMode::Sql3vl, None);
                }
            }
            let est = match &src.data {
                ColumnData::StringView { views, .. } => {
                    views.iter().fold(views.len() * 16, |a, sv| {
                        a + if sv.is_inline() { 0 } else { sv.len() }
                    })
                }
                _ => src.estimated_bytes(),
            };
            bb = bb.saturating_add(est);
        }
        self.rows = self.rows.saturating_add(n);
        self.bytes = self.bytes.saturating_add(bb.max(n.saturating_mul(8)));
        self.rows >= opts.stripe_row_limit || self.bytes >= opts.stripe_byte_limit
    }

    fn encode_and_clear(
        &mut self,
        top_col_ids: &[u32],
        schema: &[LogicalType],
        opts: &StyWriteOptions,
        scratch: &mut EncodeScratch,
    ) -> Result<Option<EncodedStripe>, StyError> {
        if self.rows == 0 {
            return Ok(None);
        }
        self.flush_all_str_bufs();
        let rows = self.rows;
        let res = encode_stripe_from_cols(&self.cols, rows, top_col_ids, schema, opts, scratch);
        for (ci, col) in self.cols.iter_mut().enumerate() {
            if matches!(col.data, ColumnData::StringView { .. }) {
                col.clear_for_reuse();
                if let ColumnData::StringView { buffers, .. } = &mut col.data {
                    *buffers = BufferBackingList::Empty;
                }
            } else if matches!(
                col.data,
                ColumnData::FlatBool(_)
                    | ColumnData::FlatI32(_)
                    | ColumnData::FlatI64(_)
                    | ColumnData::FlatU64(_)
                    | ColumnData::FlatI128(_)
                    | ColumnData::FlatF64(_)
            ) {
                col.clear_for_reuse();
            } else {
                *col = ColumnVector::new_empty(schema[ci].clone(), 0);
            }
        }
        (self.rows, self.bytes) = (0, 0);
        res.map(Some)
    }

    fn take_merged(&mut self, schema: &[LogicalType]) -> Result<Option<OwnedBatch>, StyError> {
        if self.rows == 0 {
            return Ok(None);
        }
        self.flush_all_str_bufs();
        let rows = self.rows;
        let cols = core::mem::take(&mut self.cols);
        self.str_bufs.clear();
        self.str_prev_bytes.clear();
        (self.rows, self.bytes) = (0, 0);
        let _ = schema;
        Ok(Some(VectorBatch::dense(cols, rows, 0)))
    }
}

/// Streaming `.sty` (`STYF v1.0`) container writer implementing [`FormatBatchWriter`].
#[derive(Default)]
pub struct StyWriter {
    opts: StyWriteOptions,
    begun: bool,
    finished: bool,
    bytes_written: u64,
    schema: Vec<LogicalType>,
    top_col_ids: Vec<u32>,
    schema_cols: Vec<StyColumnDesc>,
    pool: StringPoolBuilder,
    file_zones: Vec<ZoneMapAccum>,
    file_ulls: Vec<Option<UltraLogLog>>,
    stripes: Vec<StyStripeDesc>,
    col_chunks: Vec<StyColumnChunkDesc>,
    pages: Vec<FooterPageDesc>,
    zone_maps: Vec<StyZoneMapEntry>,
    sketches: Vec<(StySketchEntry, Vec<u8>)>,
    pending_sbbfs: Vec<(Vec<u8>, u32, u32, u32)>,
    pending_aux_slabs: Vec<(String, u16, u16, Vec<u8>)>,
    variant_shred_accum: BTreeMap<(u32, String), (ShredKind, bool, usize)>,
    accum: StripeAccum,
    scratch: EncodeScratch,
    total_rows: u64,
    total_raw_bytes: u64,
    total_stored_bytes: u64,
}

impl StyWriter {
    /// Creates a new [`StyWriter`] with explicit [`StyWriteOptions`].
    #[must_use]
    pub fn new(opts: StyWriteOptions) -> Self {
        Self {
            opts,
            pool: StringPoolBuilder::new(),
            ..Self::default()
        }
    }
    /// Creates a [`StyWriter`] from generic [`WriteOptions`].
    pub fn from_write_options(opts: WriteOptions) -> Result<Self, WriteError> {
        let so = StyWriteOptions::from_write_options(&opts);
        so.validate().map_err(WriteError::from)?;
        Ok(Self::new(so))
    }
    /// Attaches a custom named auxiliary slab (for example, `.dbsty/` index/meta slabs) to be
    /// written in Footer Section 9 before finalizing.
    pub fn add_aux_slab(&mut self, key: String, kind: u16, flags: u16, bytes: Vec<u8>) {
        self.pending_aux_slabs.push((key, kind, flags, bytes));
    }
    /// Attaches a lossless [`crate::model::cst::CstTree`] as an ancillary `"sty.cst"` slab
    /// (must be called before [`FormatBatchWriter::begin`]).
    #[cfg(feature = "cst")]
    pub fn attach_cst_tree(&mut self, tree: &crate::model::cst::CstTree) -> Result<(), StyError> {
        if self.begun {
            return Err(StyError::InvalidArgument("attach_cst_tree before begin"));
        }
        let codec = match self.opts.block_codec {
            BlockCodec::None => BlockCodec::None,
            BlockCodec::Zstd => BlockCodec::Zstd,
            _ => BlockCodec::Lz4Raw,
        };
        let mut blob = Vec::new();
        cst_slab::encode_ancillary_cst_tree(tree, codec, &mut blob)?;
        self.add_aux_slab(
            String::from("sty.cst"),
            PageKind::CstSlab as u16,
            cst_slab::CST_SLAB_FLAG_ANCILLARY,
            blob,
        );
        Ok(())
    }

    fn write_all(&mut self, out: &mut dyn ByteWrite, data: &[u8]) -> Result<(), StyError> {
        out.write_all(data)?;
        self.bytes_written = self
            .bytes_written
            .checked_add(data.len() as u64)
            .ok_or(StyError::CorruptFormat("file size overflow"))?;
        Ok(())
    }
    fn write_pad(&mut self, out: &mut dyn ByteWrite, align: u64) -> Result<(), StyError> {
        let mut rem = (align_up(self.bytes_written, align)? - self.bytes_written) as usize;
        let z = [0u8; 64];
        while rem > 0 {
            let s = rem.min(64);
            self.write_all(out, &z[..s])?;
            rem -= s;
        }
        Ok(())
    }
    fn flush_pending(&mut self, out: &mut dyn ByteWrite) -> Result<(), StyError> {
        if let Some(enc) = self.accum.encode_and_clear(
            &self.top_col_ids,
            &self.schema,
            &self.opts,
            &mut self.scratch,
        )? {
            self.commit_encoded_stripe(enc, out)?;
        }
        Ok(())
    }
    fn push_footer_page(
        &mut self,
        start: u64,
        rel: u64,
        pad: u32,
        h: &StyPageFrameHeader,
        kind: PageKind,
        zone_stat_idx: u32,
    ) -> u32 {
        let idx = self.pages.len() as u32;
        self.pages.push(FooterPageDesc {
            frame_offset: start + rel,
            frame_padded_len: pad,
            stored_payload_len: h.stored_payload_len,
            uncompressed_len: h.uncompressed_logical_len,
            first_row_in_stripe: if kind == PageKind::Dict {
                0
            } else {
                h.first_row_in_stripe
            },
            row_count: h.row_count,
            null_count: if kind == PageKind::Dict {
                0
            } else {
                h.null_count
            },
            page_kind: kind,
            cascade_depth: h.cascade_depth,
            stage0_codec: h.stage0_codec,
            stage1_codec: h.stage1_codec,
            payload_crc32c_masked: h.payload_crc32c_masked,
            zone_stat_idx,
        });
        idx
    }

    fn commit_encoded_stripe(
        &mut self,
        mut stripe: EncodedStripe,
        out: &mut dyn ByteWrite,
    ) -> Result<(), StyError> {
        if stripe.row_count == 0 {
            return Ok(());
        }
        self.write_pad(out, 1u64 << self.opts.page_align_exp)?;
        let sord =
            u32::try_from(self.stripes.len()).map_err(|_| StyError::CorruptFormat("stripes"))?;
        patch_stripe_ordinal(&mut stripe, sord);
        let (sstart, cstart, slen) = (
            self.bytes_written,
            u32::try_from(self.col_chunks.len()).map_err(|_| StyError::CorruptFormat("chunks"))?,
            stripe.stripe_bytes.len() as u64,
        );
        self.write_all(out, &stripe.stripe_bytes)?;
        for (ci, ch) in stripe.chunks.into_iter().enumerate() {
            for info in ch.variant_shred_paths {
                let e = self
                    .variant_shred_accum
                    .entry((ch.physical_col_id, info.path))
                    .or_insert((info.kind, info.residual_all_null, 0));
                e.1 &= info.residual_all_null;
                e.2 += 1;
            }
            self.file_zones[ci].merge(&ch.chunk_zone);
            if let (Some(dst), Some(src)) = (&mut self.file_ulls[ci], &ch.ull) {
                dst.merge(src);
            }
            let dict_page_idx = ch.dict_page.map_or(NONE_IDX, |(r, p, h)| {
                self.push_footer_page(sstart, r, p, &h, PageKind::Dict, NONE_IDX)
            });
            let (first_dp, dp_cnt) = (self.pages.len() as u32, ch.data_pages.len() as u32);
            for (r, p, h, pz) in ch.data_pages {
                let zi = match pz {
                    Some(z) => {
                        let i = self.zone_maps.len() as u32;
                        self.zone_maps.push(z.finish(&mut self.pool, None)?);
                        i
                    }
                    None => NONE_IDX,
                };
                self.push_footer_page(sstart, r, p, &h, PageKind::Data, zi);
            }
            let czi = self.zone_maps.len() as u32;
            let ndv = ch.ull.as_ref().map(|u| (ull_ndv_u32(u), false));
            self.zone_maps
                .push(ch.chunk_zone.finish(&mut self.pool, ndv)?);
            let sbi = ch.sbbf_blob.map_or(NONE_IDX, |sb| {
                let i = self.pending_sbbfs.len() as u32;
                self.pending_sbbfs.push(sb);
                i
            });
            self.col_chunks.push(StyColumnChunkDesc {
                stripe_ordinal: sord,
                physical_col_id: ch.physical_col_id,
                chunk_byte_offset: sstart + ch.rel_offset,
                stored_byte_len: ch.stored_len,
                uncompressed_byte_len: ch.uncompressed_len,
                row_count: ch.row_count,
                null_count: ch.null_count,
                dict_page_idx,
                first_data_page_idx: first_dp,
                data_page_count: dp_cnt,
                chunk_zone_stat_idx: czi,
                chunk_sbbf_idx: sbi,
                chunk_sketch_idx: NONE_IDX,
            });
        }
        self.stripes.push(StyStripeDesc {
            first_row_ordinal: self.total_rows,
            byte_offset_start: sstart,
            byte_len_total: slen,
            row_count: stripe.row_count,
            chunk_start_idx: cstart,
        });
        self.total_rows = self
            .total_rows
            .checked_add(u64::from(stripe.row_count))
            .ok_or(StyError::CorruptFormat("total_rows"))?;
        self.total_raw_bytes = self.total_raw_bytes.saturating_add(stripe.raw_bytes);
        self.total_stored_bytes = self.total_stored_bytes.saturating_add(slen);
        Ok(())
    }

    fn begin_inner(
        &mut self,
        names: &[&str],
        schema: &[LogicalType],
        out: &mut dyn ByteWrite,
    ) -> Result<(), StyError> {
        self.opts.validate()?;
        if self.begun {
            return Err(StyError::InvalidArgument("StyWriter::begin twice"));
        }
        let (mut cols, top_idx) = encode_schema_cols(names, schema, &mut self.pool)?;
        self.zone_maps.clear();
        self.sketches.clear();
        self.file_zones = schema.iter().map(ZoneMapAccum::new).collect();
        self.file_ulls = Vec::with_capacity(top_idx.len());
        let mut nsk = 0u32;
        for (ci, (&cid, ty)) in top_idx.iter().zip(schema).enumerate() {
            cols[cid].col_zone_stat_idx = ci as u32;
            self.zone_maps
                .push(StyZoneMapEntry::empty(cols[cid].physical_type));
            if self.opts.enable_sketches && is_hashable_type(ty) {
                cols[cid].col_ull_sketch_idx = nsk;
                self.file_ulls
                    .push(Some(UltraLogLog::with_precision(ULL_P)));
                self.sketches.push((
                    StySketchEntry {
                        target_col_id: cid as u32,
                        target_stripe_id: NONE_IDX,
                        sketch_kind: SketchKind::UltraLogLog,
                        sketch_flags: 0,
                        sketch_param: u16::from(ULL_P),
                        blob_rel_offset: 0,
                        blob_byte_len: 0,
                        blob_crc32c_masked: 0,
                    },
                    Vec::new(),
                ));
                nsk += 1;
            } else {
                self.file_ulls.push(None);
            }
        }
        let mut raw_schema = Vec::with_capacity(cols.len() * StyColumnDesc::STRIDE);
        cols.iter().for_each(|c| c.encode(&mut raw_schema));
        let mut cflags = 0u64;
        if schema_has(schema, |t| matches!(t, LogicalType::Float64)) {
            cflags |= cap_flags::HAS_ALP_FLOAT;
        }
        if schema_has(schema, |t| matches!(t, LogicalType::Variant)) {
            cflags |= cap_flags::HAS_SHREDDED_VARIANT;
        }
        if self.opts.footer_codec() != BlockCodec::None {
            cflags |= cap_flags::HAS_COMPRESSED_FOOTER;
        }
        if self.opts.enable_sbbf {
            cflags |= cap_flags::HAS_SBBF_FILTERS;
        }
        if self.opts.enable_sketches && nsk > 0 {
            cflags |= cap_flags::HAS_SKETCHES;
        }
        if self.pending_aux_slabs.iter().any(|(k, ..)| k == "sty.cst") {
            cflags |= cap_flags::HAS_AUX_STY_CST_SLAB;
        }
        let hflags = (if self.opts.deterministic {
            header_flags::DETERMINISTIC_BUILD
        } else {
            0
        }) | (if self.opts.sorted_by_pk {
            header_flags::SORTED_BY_PK
        } else {
            0
        }) | (if self.opts.immutable_dbsty_segment {
            header_flags::IMMUTABLE_DBSTY_SEGMENT
        } else {
            0
        });
        let header = StyHeader {
            major_version: MAJOR_VERSION,
            minor_version: MINOR_VERSION,
            cap_flags: cflags,
            header_flags: hflags,
            page_align_exp: self.opts.page_align_exp,
            meta_align_exp: META_ALIGN_EXP,
            endian_tag: ENDIAN_TAG_LE,
            max_cascade: MAX_CASCADE,
            writer_epoch_or_seed: self.opts.writer_epoch,
            schema_fingerprint_xxh64: xxh64_seed0(&raw_schema),
        };
        self.write_all(out, &header.encode())?;
        self.schema = schema.to_vec();
        self.top_col_ids = top_idx.into_iter().map(|i| i as u32).collect();
        self.schema_cols = cols;
        self.begun = true;
        Ok(())
    }

    fn finish_inner(&mut self, out: &mut dyn ByteWrite) -> Result<WriteReport, StyError> {
        if !self.begun || self.finished {
            return Err(StyError::InvalidArgument("StyWriter::finish inactive"));
        }
        self.flush_pending(out)?;
        let align = 1u64 << self.opts.page_align_exp;

        let psbbfs = core::mem::take(&mut self.pending_sbbfs);
        let mut sbbf_dir = try_vec(psbbfs.len())?;
        for (bytes, num_blocks, ndv_target, crc) in psbbfs {
            self.write_pad(out, align)?;
            let off = self.bytes_written;
            let blen =
                u32::try_from(bytes.len()).map_err(|_| StyError::CorruptFormat("SBBF len"))?;
            self.write_all(out, &bytes)?;
            sbbf_dir.push(StySbbfDirEntry {
                file_offset: off,
                byte_len: blen,
                num_blocks,
                ndv_target,
                fpp_ppm: 10_000,
                hash_alg: SBBF_HASH_XXH64_SEED0,
                filter_alg: SBBF_ALG_PARQUET_256B,
                codec: 0,
                _reserved: 0,
                bitset_crc32c_masked: crc,
            });
        }
        let paux = core::mem::take(&mut self.pending_aux_slabs);
        let mut aux_slabs = try_vec(paux.len())?;
        for (key, slab_kind, slab_flags, bytes) in paux {
            let key_str_id = self.pool.intern_str(&key)?;
            self.write_pad(out, align)?;
            let (off, crc, blen) = (
                self.bytes_written,
                compute_masked_crc(&bytes),
                bytes.len() as u64,
            );
            self.write_all(out, &bytes)?;
            aux_slabs.push(StyAuxSlabEntry {
                key_str_id,
                slab_kind,
                slab_flags,
                file_offset: off,
                stored_byte_len: blen,
                slab_crc32c_masked: crc,
            });
        }
        let mut sk_cur = 0usize;
        for ci in 0..self.top_col_ids.len() {
            let ndv = self.file_ulls[ci].as_ref().map(|u| (ull_ndv_u32(u), false));
            self.zone_maps[ci] = self.file_zones[ci].finish(&mut self.pool, ndv)?;
            if let Some(ref u) = self.file_ulls[ci] {
                self.sketches[sk_cur].1 = encode_ull_wire(u)?;
                sk_cur += 1;
            }
        }
        let (nstr, accum) = (
            self.stripes.len(),
            core::mem::take(&mut self.variant_shred_accum),
        );
        let mut variant_shred = try_vec(accum.len())?;
        for ((rid, path), (kind, all_null, hits)) in accum {
            let pure = all_null && hits == nstr && nstr > 0;
            variant_shred.push(StyVariantShredNode {
                root_variant_col_id: rid,
                metadata_col_id: rid,
                residual_value_col_id: if pure { SHRED_COL_NONE } else { rid },
                typed_value_col_id: rid,
                field_path_str_id: self.pool.intern_str(&path)?,
                shred_kind: kind,
                shred_flags: if pure {
                    SHRED_FLAG_RESIDUAL_ALL_NULL
                } else {
                    0
                },
            });
        }
        self.write_pad(out, 8)?;
        let footer_offset = self.bytes_written;
        let footer = StyFooter {
            header: StyFooterHeader {
                format_version: MAJOR_VERSION,
                section_count: 10,
                table_row_count: self.total_rows,
                table_raw_bytes: self.total_raw_bytes,
                table_stored_bytes: self.total_stored_bytes,
                sections: Default::default(),
            },
            string_pool: core::mem::take(&mut self.pool).finish(),
            schema_cols: core::mem::take(&mut self.schema_cols),
            variant_shred,
            stripes: core::mem::take(&mut self.stripes),
            col_chunks: core::mem::take(&mut self.col_chunks),
            pages: core::mem::take(&mut self.pages),
            zone_maps: core::mem::take(&mut self.zone_maps),
            sketches: core::mem::take(&mut self.sketches),
            sbbf_dir,
            aux_slabs,
            schema_raw_xxh64: 0,
        };
        let (uncomp, _) = footer.encode()?;
        let uncomp_len =
            u32::try_from(uncomp.len()).map_err(|_| StyError::CorruptFormat("footer len"))?;
        let fcodec = self.opts.footer_codec();
        let stored = if fcodec != BlockCodec::None {
            let mut c = Vec::new();
            compress_block(fcodec.to_io_codec(), &uncomp, &mut c)?;
            c
        } else {
            uncomp
        };
        let stored_len =
            u32::try_from(stored.len()).map_err(|_| StyError::CorruptFormat("stored footer"))?;
        let fcrc = compute_masked_crc(&stored);
        self.write_all(out, &stored)?;
        self.write_pad(out, 8)?;
        let fsize = self
            .bytes_written
            .checked_add(TRAILER_LEN as u64)
            .ok_or(StyError::CorruptFormat("file size"))?;
        let trailer = StyTrailer {
            footer_offset,
            footer_stored_len: stored_len,
            footer_uncompressed_len: uncomp_len,
            footer_codec: fcodec,
            footer_flags: if self.opts.enable_page_zone_maps {
                footer_flags::HAS_PAGE_ZONE_MAPS
            } else {
                0
            },
            major_version: MAJOR_VERSION,
            stripe_count: footer.stripes.len() as u32,
            column_count: footer.schema_cols.len() as u32,
            total_row_count: self.total_rows,
            aux_slab_count: footer.aux_slabs.len() as u32,
            footer_crc32c_masked: fcrc,
            file_size_bytes: fsize,
        };
        self.write_all(out, &trailer.encode())?;
        out.flush()?;
        self.finished = true;
        Ok(WriteReport {
            bytes_written: self.bytes_written,
            dropped_facts: Default::default(),
        })
    }
}

struct StyChunkBuilder {
    opts: StyWriteOptions,
    schema: Vec<LogicalType>,
    top_col_ids: Vec<u32>,
    accum: StripeAccum,
    scratch: EncodeScratch,
}

impl BatchChunkBuilder for StyChunkBuilder {
    fn push_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        done: &mut Vec<EncodedChunk>,
    ) -> Result<(), WriteError> {
        if self.accum.push(batch, &self.opts)
            && let Some(c) = self.finish_chunk()?
        {
            done.push(c);
        }
        Ok(())
    }
    fn finish_chunk(&mut self) -> Result<Option<EncodedChunk>, WriteError> {
        let Some(st) = self
            .accum
            .encode_and_clear(
                &self.top_col_ids,
                &self.schema,
                &self.opts,
                &mut self.scratch,
            )
            .map_err(WriteError::from)?
        else {
            return Ok(None);
        };
        Ok(Some(EncodedChunk {
            rows: st.row_count as usize,
            payload: Box::new(st) as Box<dyn Any + Send>,
        }))
    }
}

impl FormatBatchWriter for StyWriter {
    #[inline]
    fn format(&self) -> FormatId {
        FormatId::Sty
    }
    fn begin(
        &mut self,
        names: &[&str],
        schema: &[LogicalType],
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        self.begin_inner(names, schema, out)
            .map_err(WriteError::from)
    }
    fn write_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        if !self.begun || self.finished {
            return Err(WriteError::BadOption("write_batch before begin"));
        }
        if batch.columns.len() != self.schema.len() {
            return Err(WriteError::BadOption("batch cols mismatch"));
        }
        if self.accum.push(batch, &self.opts) {
            self.flush_pending(out).map_err(WriteError::from)?;
        }
        Ok(())
    }
    fn finish(&mut self, out: &mut dyn ByteWrite) -> Result<WriteReport, WriteError> {
        self.finish_inner(out).map_err(WriteError::from)
    }
    fn new_chunk_builder(&self) -> Option<Box<dyn BatchChunkBuilder>> {
        self.begun.then(|| {
            Box::new(StyChunkBuilder {
                opts: self.opts.clone(),
                schema: self.schema.clone(),
                top_col_ids: self.top_col_ids.clone(),
                accum: StripeAccum::default(),
                scratch: EncodeScratch::default(),
            }) as Box<dyn BatchChunkBuilder>
        })
    }
    fn commit_chunk(
        &mut self,
        chunk: EncodedChunk,
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        if !self.begun || self.finished {
            return Err(WriteError::BadOption("commit_chunk inactive"));
        }
        self.flush_pending(out).map_err(WriteError::from)?;
        let st = chunk
            .payload
            .downcast::<EncodedStripe>()
            .map_err(|_| WriteError::BadOption("bad chunk"))?;
        self.commit_encoded_stripe(*st, out)
            .map_err(WriteError::from)
    }
}

#[allow(clippy::too_many_arguments)]
fn commit_wave(
    wave: &mut Vec<OwnedBatch>,
    writer: &mut StyWriter,
    top_ids: &[u32],
    schema: &[LogicalType],
    opts: &StyWriteOptions,
    workers: usize,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    out: &mut Vec<u8>,
) -> Result<(), StyError> {
    if wave.is_empty() {
        return Ok(());
    }
    if cancel.is_cancelled() {
        return Err(StyError::Cancelled);
    }
    if workers <= 1 || wave.len() == 1 {
        let mut scratch = EncodeScratch::default();
        for sb in wave.drain(..) {
            if cancel.is_cancelled() {
                return Err(StyError::Cancelled);
            }
            let enc = encode_stripe_from_batch(&sb, top_ids, schema, opts, &mut scratch)?;
            writer.commit_encoded_stripe(enc, out)?;
        }
        return Ok(());
    }
    let slots: Vec<SyncLock<Option<Result<EncodedStripe, StyError>>>> =
        wave.iter().map(|_| SyncLock::new(None)).collect();
    let (next, stopped) = (AtomicUsize::new(0), AtomicBool::new(false));
    exec.run_parallel(wave.len(), &|_, _| {
        let mut scratch = EncodeScratch::default();
        loop {
            if stopped.load(Ordering::Acquire) || cancel.is_cancelled() {
                stopped.store(true, Ordering::Release);
                break;
            }
            let idx = next.fetch_add(1, Ordering::Relaxed);
            if idx >= wave.len() {
                break;
            }
            let res = encode_stripe_from_batch(&wave[idx], top_ids, schema, opts, &mut scratch);
            if res.is_err() {
                stopped.store(true, Ordering::Release);
            }
            slots[idx].with(|s| *s = Some(res));
        }
    });
    wave.clear();
    let mut results: Vec<_> = slots.into_iter().map(SyncLock::into_inner).collect();
    for r in &mut results {
        if matches!(r, Some(Err(_))) {
            return Err(r.take().unwrap().err().unwrap());
        }
    }
    if cancel.is_cancelled() {
        return Err(StyError::Cancelled);
    }
    for r in results {
        writer.commit_encoded_stripe(r.ok_or(StyError::Cancelled)??, out)?;
    }
    Ok(())
}

/// Writes `batches` into a complete `.sty` byte buffer using bounded streaming parallel waves
/// over `exec` (O(workers) stripe RAM, byte-identical output independent of worker count).
pub fn write_sty_batches(
    column_names: &[&str],
    schema: &[LogicalType],
    batches: &[VectorBatch<'_>],
    opts: StyWriteOptions,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<u8>, StyError> {
    if cancel.is_cancelled() {
        return Err(StyError::Cancelled);
    }
    opts.validate()?;
    let (mut writer, mut out) = (StyWriter::new(opts.clone()), Vec::new());
    writer.begin_inner(column_names, schema, &mut out)?;
    let top_ids = writer.top_col_ids.clone();
    let workers = exec.parallelism().clamp(1, 16);
    let (mut wave, mut accum) = (Vec::with_capacity(workers), StripeAccum::default());
    for b in batches {
        if cancel.is_cancelled() {
            return Err(StyError::Cancelled);
        }
        if b.columns.len() != schema.len() {
            return Err(StyError::InvalidArgument("batch cols mismatch"));
        }
        if accum.push(b, &opts)
            && let Some(m) = accum.take_merged(schema)?
        {
            wave.push(m);
            if wave.len() >= workers {
                commit_wave(
                    &mut wave,
                    &mut writer,
                    &top_ids,
                    schema,
                    &opts,
                    workers,
                    exec,
                    cancel,
                    &mut out,
                )?;
            }
        }
    }
    if let Some(m) = accum.take_merged(schema)? {
        wave.push(m);
    }
    commit_wave(
        &mut wave,
        &mut writer,
        &top_ids,
        schema,
        &opts,
        workers,
        exec,
        cancel,
        &mut out,
    )?;
    let _ = writer.finish_inner(&mut out)?;
    Ok(out)
}

// ============================================================================
// Bounded Zero-Panic Reader (`StyReader`) & `StyFileSource` (`MorselSource`)
// ============================================================================

fn read_checked_blob(
    reader: &Arc<dyn ReadAt>,
    off: u64,
    len: u64,
    crc: u32,
    ctx: &'static str,
) -> Result<Vec<u8>, StyError> {
    let n = wire_len_to_usize(len)?;
    if let Some(all) = reader.as_slice() {
        let s = wire_len_to_usize(off)?;
        let e = s.checked_add(n).ok_or(StyError::AddressSpaceOverflow)?;
        let sl = all.get(s..e).ok_or(StyError::CorruptFormat(ctx))?;
        verify_masked_crc(sl, crc, ctx)?;
        let mut owned = try_vec(n)?;
        owned.extend_from_slice(sl);
        return Ok(owned);
    }
    let mut buf = try_alloc_zeroed(n)?;
    if n > 0 {
        reader.read_exact_at(off, &mut buf)?;
    }
    verify_masked_crc(&buf, crc, ctx)?;
    Ok(buf)
}

fn read_aux_slab_raw(
    reader: &Arc<dyn ReadAt>,
    meta: &StyFileMeta,
    key: &str,
) -> Result<Option<Vec<u8>>, StyError> {
    let Some(a) = meta
        .footer
        .aux_slabs
        .iter()
        .find(|a| meta.footer.string_pool.get_str(a.key_str_id).ok() == Some(key))
    else {
        return Ok(None);
    };
    Ok(Some(read_checked_blob(
        reader,
        a.file_offset,
        a.stored_byte_len,
        a.slab_crc32c_masked,
        "aux slab",
    )?))
}

/// Bounded zero-panic `.sty` (`STYF v1.0`) container reader over [`ReadAt`].
#[derive(Clone)]
pub struct StyReader {
    reader: Arc<dyn ReadAt>,
    meta: Arc<StyFileMeta>,
    max_page_bytes: usize,
    budget: Option<Arc<dyn BudgetAccount>>,
}

impl StyReader {
    /// Opens and fully audits a `.sty` container (header, trailer, footer, intervals, CRCs).
    pub fn open(reader: Arc<dyn ReadAt>, opts: &StyReadOptions) -> Result<Self, StyError> {
        let flen = reader.len();
        if flen < MIN_FILE_SIZE {
            return Err(StyError::CorruptFormat("file < 320B"));
        }
        let mut hbuf = [0u8; HEADER_LEN];
        reader.read_exact_at(0, &mut hbuf)?;
        let header = StyHeader::decode(&hbuf)?;

        let tlen = usize::try_from(flen)
            .unwrap_or(TAIL_PREFETCH_BYTES)
            .clamp(TRAILER_LEN, TAIL_PREFETCH_BYTES);
        let toff = flen - (tlen as u64);
        let mut tbuf = try_alloc_zeroed(tlen)?;
        reader.read_exact_at(toff, &mut tbuf)?;
        let trailer = StyTrailer::decode(&tbuf[tlen - TRAILER_LEN..], opts.max_footer_bytes)?;
        if trailer.file_size_bytes != flen {
            return Err(StyError::CorruptFormat("trailer file_size"));
        }

        let (slen, ulen) = (
            wire_len_to_usize(u64::from(trailer.footer_stored_len))?,
            wire_len_to_usize(u64::from(trailer.footer_uncompressed_len))?,
        );
        let owned;
        let fslice: &[u8] = if trailer.footer_offset >= toff {
            let rel = wire_len_to_usize(trailer.footer_offset - toff)?;
            tbuf.get(
                rel..rel
                    .checked_add(slen)
                    .ok_or(StyError::AddressSpaceOverflow)?,
            )
            .ok_or(StyError::CorruptFormat("footer slice OOB"))?
        } else {
            let mut fb = try_alloc_zeroed(slen)?;
            reader.read_exact_at(trailer.footer_offset, &mut fb)?;
            owned = fb;
            &owned
        };
        verify_masked_crc(fslice, trailer.footer_crc32c_masked, "STFD footer")?;
        let (mut dec, mut ubuf) = (BlockDecompressor::new(), Vec::new());
        let fbytes = decompress_checked(
            trailer.footer_codec,
            fslice,
            ulen,
            opts.max_footer_bytes.min(MAX_FOOTER_UNCOMPRESSED_BYTES),
            &mut dec,
            &mut ubuf,
            "sty footer",
        )?;
        let footer = StyFooter::decode(fbytes)?;
        let schema = footer.validate_layout(&header, &trailer, flen)?;
        Ok(Self {
            reader,
            meta: Arc::new(StyFileMeta {
                header,
                trailer,
                footer,
                schema,
            }),
            max_page_bytes: opts.max_page_bytes.min(MAX_PAGE_UNCOMPRESSED_BYTES),
            budget: opts.budget.clone(),
        })
    }

    /// Returns shared validated [`StyFileMeta`].
    #[inline]
    #[must_use]
    pub fn meta(&self) -> &StyFileMeta {
        &self.meta
    }
    /// Returns an `Arc` clone of the validated [`StyFileMeta`].
    #[inline]
    #[must_use]
    pub fn meta_arc(&self) -> Arc<StyFileMeta> {
        Arc::clone(&self.meta)
    }
    /// Reads and CRC-verifies an out-of-line auxiliary slab by key (such as `"sty.cst"`).
    pub fn read_aux_slab(&self, key: &str) -> Result<Option<Vec<u8>>, StyError> {
        read_aux_slab_raw(&self.reader, &self.meta, key)
    }
    /// Reads, verifies, and decodes the ancillary `"sty.cst"` [`crate::model::cst::CstTree`].
    #[cfg(feature = "cst")]
    pub fn read_cst_tree(&self) -> Result<Option<crate::model::cst::CstTree>, StyError> {
        self.read_aux_slab("sty.cst")?
            .map(|b| cst_slab::decode_ancillary_cst_tree(&b))
            .transpose()
    }

    /// Evaluates the sound 4-state VARIANT predicate-skip gate for `field_path` on `stripe_idx`.
    pub fn variant_field_may_match(
        &self,
        col_idx: usize,
        stripe_idx: usize,
        field_path: &[&str],
        pred: &PredicateOp,
    ) -> Result<bool, StyError> {
        let f = &self.meta.footer;
        let &rid = self
            .meta
            .schema
            .top_col_ids
            .get(col_idx)
            .ok_or(StyError::InvalidArgument("col_idx OOB"))?;
        let stripe = f
            .stripes
            .get(stripe_idx)
            .ok_or(StyError::InvalidArgument("stripe_idx OOB"))?;
        let joined = encode_shred_path(field_path);
        let Some(node) = f.variant_shred.iter().find(|n| {
            n.root_variant_col_id == rid
                && f.string_pool.get_str(n.field_path_str_id).ok() == Some(joined.as_str())
        }) else {
            return Ok(true);
        };
        if !node.is_residual_all_null() {
            return Ok(true);
        }
        let ch = &f.col_chunks[(stripe.chunk_start_idx as usize) + col_idx];
        let ps = ch.first_data_page_idx as usize;
        let (mut dec, mut io_b, mut dec_b) = (BlockDecompressor::new(), Vec::new(), Vec::new());
        for pd in &f.pages[ps..ps + ch.data_page_count as usize] {
            let (hdr, pay) = read_page_frame_borrowed(
                &self.reader,
                pd,
                stripe_idx,
                ch.physical_col_id,
                self.meta.header.max_cascade,
                self.max_page_bytes,
                &mut io_b,
            )?;
            let Some((sh, onulls, orows)) = decode_shredded_variant_page(
                &hdr,
                pay,
                &mut dec,
                &mut dec_b,
                self.max_page_bytes,
                true,
            )?
            else {
                return Ok(true);
            };
            if variant_shred_may_match(
                node,
                &sh,
                u64::from(onulls),
                u64::from(orows),
                field_path,
                pred,
            ) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Reads one complete stripe with an optional column projection (M4.2 `.dbsty/` seam).
    pub fn read_stripe(
        &self,
        stripe_idx: usize,
        projection: Option<&[usize]>,
        opts: &StyReadOptions,
        cancel: &dyn CancelToken,
    ) -> Result<OwnedBatch, StyError> {
        let st = self
            .meta
            .footer
            .stripes
            .get(stripe_idx)
            .ok_or(StyError::InvalidArgument("stripe_idx OOB"))?;
        let proj = resolve_projection(&self.meta, projection)?;
        let (mut state, cap, bud) = (
            StyWorkerState::new(),
            opts.max_page_bytes.min(self.max_page_bytes),
            opts.budget.as_ref().or(self.budget.as_ref()),
        );
        let mut cols = try_vec(proj.len())?;
        for &c in &proj {
            cols.push(read_column_chunk_pages(
                &self.reader,
                &self.meta,
                stripe_idx,
                c,
                None,
                None,
                &mut state,
                bud,
                cap,
                opts.verify_crc,
                cancel,
                None,
            )?);
        }
        Ok(VectorBatch::dense(
            cols,
            st.row_count as usize,
            stripe_idx as u64,
        ))
    }

    /// Point-fetches exact file row ordinals in caller-supplied order, reading ONLY touched pages.
    pub fn fetch_rows(
        &self,
        row_ordinals: &[u64],
        projection: Option<&[usize]>,
        opts: &StyReadOptions,
        cancel: &dyn CancelToken,
    ) -> Result<OwnedBatch, StyError> {
        if cancel.is_cancelled() {
            return Err(StyError::Cancelled);
        }
        let proj = resolve_projection(&self.meta, projection)?;
        if row_ordinals.iter().any(|&r| r >= self.meta.row_count()) {
            return Err(StyError::InvalidArgument("row_ordinal OOB"));
        }
        if row_ordinals.is_empty() {
            let cols = proj
                .iter()
                .map(|&c| ColumnVector::new_empty(self.meta.schema.types[c].clone(), 0))
                .collect();
            return Ok(VectorBatch::dense(cols, 0, 0));
        }
        let stripes = &self.meta.footer.stripes;
        let mut grp: Vec<(usize, u32, usize)> = try_vec(row_ordinals.len())?;
        for (pos, &ord) in row_ordinals.iter().enumerate() {
            let si = stripes
                .partition_point(|s| s.first_row_ordinal <= ord)
                .saturating_sub(1);
            grp.push((si, (ord - stripes[si].first_row_ordinal) as u32, pos));
        }
        let ordered = grp.windows(2).all(|w| (w[0].0, w[0].1) <= (w[1].0, w[1].1));
        if !ordered {
            grp.sort_unstable_by_key(|&(s, r, p)| (s, r, p));
        }
        let (cap, bud, mut state) = (
            opts.max_page_bytes.min(self.max_page_bytes),
            opts.budget.as_ref().or(self.budget.as_ref()),
            StyWorkerState::new(),
        );
        let mut parts: Vec<Vec<ColumnVector<'static>>> =
            (0..proj.len()).map(|_| Vec::new()).collect();
        let (mut opos, mut i) = (try_vec::<usize>(grp.len())?, 0usize);
        while i < grp.len() {
            if cancel.is_cancelled() {
                return Err(StyError::Cancelled);
            }
            let si = grp[i].0;
            let mut sel = Vec::new();
            while i < grp.len() && grp[i].0 == si {
                sel.push(grp[i].1);
                opos.push(grp[i].2);
                i += 1;
            }
            for (pi, &ci) in proj.iter().enumerate() {
                parts[pi].push(read_column_chunk_pages(
                    &self.reader,
                    &self.meta,
                    si,
                    ci,
                    Some(&sel),
                    None,
                    &mut state,
                    bud,
                    cap,
                    opts.verify_crc,
                    cancel,
                    None,
                )?);
            }
        }
        let perm = (!ordered).then(|| {
            let mut inv = vec![0u32; opos.len()];
            opos.iter()
                .enumerate()
                .for_each(|(si, &oi)| inv[oi] = si as u32);
            inv
        });
        let mut cols = try_vec(proj.len())?;
        for (pi, ps) in parts.into_iter().enumerate() {
            let refs: Vec<_> = ps.iter().collect();
            let mut c = concat_column_vectors(&refs, &self.meta.schema.types[proj[pi]], bud)?;
            if let Some(ref p) = perm {
                c = take_column_sel(&c, p);
            }
            cols.push(c);
        }
        Ok(VectorBatch::dense(cols, row_ordinals.len(), 0))
    }

    /// Creates a [`StyFileSource`] streaming projected batches with pruning and late materialization.
    pub fn into_source(self, opts: StyReadOptions) -> Result<StyFileSource, StyError> {
        StyFileSource::with_meta(self.reader, self.meta, opts)
    }
    /// Reads and decodes all surviving batches in deterministic stripe order using `exec`.
    pub fn read_all_batches(
        &self,
        opts: StyReadOptions,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
    ) -> Result<Vec<OwnedBatch>, StyError> {
        let src = StyFileSource::with_meta_cancel(
            Arc::clone(&self.reader),
            Arc::clone(&self.meta),
            opts,
            cancel,
        )?;
        drain_sty_source(&src, exec, cancel)
    }
    /// Validates all SBBF bitsets, auxiliary slabs, and every page frame across every stripe.
    pub fn validate(&self, exec: &dyn Executor, cancel: &dyn CancelToken) -> Result<(), StyError> {
        for sb in &self.meta.footer.sbbf_dir {
            if cancel.is_cancelled() {
                return Err(StyError::Cancelled);
            }
            let b = read_checked_blob(
                &self.reader,
                sb.file_offset,
                u64::from(sb.byte_len),
                sb.bitset_crc32c_masked,
                "SBBF",
            )?;
            let _ = decode_sbbf_parquet(&b, sb)?;
        }
        for a in &self.meta.footer.aux_slabs {
            if cancel.is_cancelled() {
                return Err(StyError::Cancelled);
            }
            let blob = read_checked_blob(
                &self.reader,
                a.file_offset,
                a.stored_byte_len,
                a.slab_crc32c_masked,
                "aux slab",
            )?;
            if a.slab_kind == PageKind::CstSlab as u16
                || self.meta.footer.string_pool.get_str(a.key_str_id).ok() == Some("sty.cst")
            {
                #[cfg(feature = "cst")]
                {
                    let _ = cst_slab::decode_cst_slab(&blob)?;
                }
                #[cfg(not(feature = "cst"))]
                {
                    let ch = cst_slab::CstSlabHeader::parse_and_verify(&blob)?;
                    let p = blob
                        .get(cst_slab::CST_SLAB_HEADER_LEN..)
                        .ok_or(StyError::CorruptFormat("CST pay"))?;
                    verify_masked_crc(p, ch.payload_crc32c_masked, "CST payload")?;
                }
            }
        }
        let _ = self.read_all_batches(
            StyReadOptions {
                max_page_bytes: self.max_page_bytes,
                budget: self.budget.clone(),
                verify_crc: true,
                ..Default::default()
            },
            exec,
            cancel,
        )?;
        Ok(())
    }
}

fn resolve_projection(meta: &StyFileMeta, proj: Option<&[usize]>) -> Result<Vec<usize>, StyError> {
    match proj {
        Some(p) if p.iter().any(|&c| c >= meta.column_count()) => {
            Err(StyError::InvalidArgument("projection OOB"))
        }
        Some(p) => Ok(p.to_vec()),
        None => Ok((0..meta.column_count()).collect()),
    }
}

/// Opaque morsel unit representing one surviving `.sty` stripe.
#[doc(hidden)]
pub struct StyMorsel {
    stripe_idx: usize,
    row_cursor: usize,
    active_rows: usize,
    sub_batch: u32,
    loaded_cols: Vec<Option<ColumnVector<'static>>>,
    page_cache_loaded: bool,
}

/// Reusable worker-local scratch state for [`StyFileSource`].
#[doc(hidden)]
pub struct StyWorkerState {
    decompressor: BlockDecompressor,
    io_buf: Vec<u8>,
    decomp_buf: Vec<u8>,
    sel_scratch: Vec<u32>,
    dyn_gen: u64,
    dyn_pred: Option<Arc<ColumnPredicate>>,
    dyn_filters: Option<Arc<[Arc<DynamicFilter>]>>,
    dyn_always_false: bool,
    dyn_gates: Vec<SelectivityGate>,
}

impl StyWorkerState {
    fn new() -> Self {
        Self {
            decompressor: BlockDecompressor::new(),
            io_buf: Vec::new(),
            decomp_buf: Vec::new(),
            sel_scratch: Vec::new(),
            dyn_gen: 0,
            dyn_pred: None,
            dyn_filters: None,
            dyn_always_false: false,
            dyn_gates: Vec::new(),
        }
    }
}

struct AtomicScanStats {
    stripes_total: u64,
    stripes_pruned: AtomicU64,
    pages_total: AtomicU64,
    pages_pruned: AtomicU64,
}

/// Lock-free parallel [`MorselSource`] scanning a `.sty` file over [`ReadAt`] with zone-map/SBBF
/// pruning, scattered projected range reads, and late materialization.
pub struct StyFileSource {
    reader: Arc<dyn ReadAt>,
    meta: Arc<StyFileMeta>,
    projection: Vec<usize>,
    projected_types: Vec<LogicalType>,
    predicates: Vec<ScanPredicate>,
    pred_proj_cols: Vec<usize>,
    budget: Option<Arc<dyn BudgetAccount>>,
    dynamic_filter: Option<Arc<DynamicFilterSlot>>,
    max_page_bytes: usize,
    verify_crc: bool,
    surviving_stripes: Vec<usize>,
    next_morsel: AtomicUsize,
    stats: AtomicScanStats,
}

impl StyFileSource {
    /// Opens a `.sty` container from `reader` and builds a parallel [`StyFileSource`].
    pub fn open(reader: Arc<dyn ReadAt>, opts: StyReadOptions) -> Result<Self, StyError> {
        let r = StyReader::open(Arc::clone(&reader), &opts)?;
        Self::with_meta(reader, r.meta_arc(), opts)
    }
    /// Builds a [`StyFileSource`] reusing already-validated [`StyFileMeta`].
    pub fn with_meta(
        reader: Arc<dyn ReadAt>,
        meta: Arc<StyFileMeta>,
        opts: StyReadOptions,
    ) -> Result<Self, StyError> {
        Self::with_meta_cancel(reader, meta, opts, &NeverCancel)
    }
    pub(crate) fn with_meta_cancel(
        reader: Arc<dyn ReadAt>,
        meta: Arc<StyFileMeta>,
        opts: StyReadOptions,
        cancel: &dyn CancelToken,
    ) -> Result<Self, StyError> {
        let projection = resolve_projection(&meta, opts.projection.as_deref())?;
        if opts.predicates.iter().any(|p| p.col >= projection.len()) {
            return Err(StyError::InvalidArgument("predicate col OOB"));
        }
        let projected_types = projection
            .iter()
            .map(|&c| meta.schema.types[c].clone())
            .collect();
        let mut pred_proj_cols: Vec<usize> = opts.predicates.iter().map(|p| p.col).collect();
        pred_proj_cols.sort_unstable();
        pred_proj_cols.dedup();
        let total_stripes = meta.footer.stripes.len();
        let mut surviving_stripes = Vec::new();
        for s in 0..total_stripes {
            if cancel.is_cancelled() {
                return Err(StyError::Cancelled);
            }
            if stripe_may_match(&reader, &meta, s, &projection, &opts.predicates)? {
                surviving_stripes.push(s);
            }
        }
        let pruned = (total_stripes - surviving_stripes.len()) as u64;
        Ok(Self {
            reader,
            meta,
            projection,
            projected_types,
            predicates: opts.predicates,
            pred_proj_cols,
            budget: opts.budget,
            dynamic_filter: opts.dynamic_filter,
            max_page_bytes: opts.max_page_bytes.min(MAX_PAGE_UNCOMPRESSED_BYTES),
            verify_crc: opts.verify_crc,
            surviving_stripes,
            next_morsel: AtomicUsize::new(0),
            stats: AtomicScanStats {
                stripes_total: total_stripes as u64,
                stripes_pruned: AtomicU64::new(pruned),
                pages_total: AtomicU64::new(0),
                pages_pruned: AtomicU64::new(0),
            },
        })
    }

    /// Returns the validated [`StyFileMeta`].
    #[inline]
    #[must_use]
    pub fn meta(&self) -> &StyFileMeta {
        &self.meta
    }
    /// Returns the number of stripes surviving zone-map + SBBF pruning.
    #[inline]
    #[must_use]
    pub fn surviving_stripe_count(&self) -> usize {
        self.surviving_stripes.len()
    }
    /// Returns accumulated stripe and page pruning counters for this scan.
    #[inline]
    #[must_use]
    pub fn scan_stats(&self) -> StyScanStats {
        StyScanStats {
            stripes_total: self.stats.stripes_total,
            stripes_pruned: self.stats.stripes_pruned.load(Ordering::Relaxed),
            pages_total: self.stats.pages_total.load(Ordering::Relaxed),
            pages_pruned: self.stats.pages_pruned.load(Ordering::Relaxed),
        }
    }
    /// Reads, verifies, and decodes the ancillary `"sty.cst"` [`crate::model::cst::CstTree`].
    #[cfg(feature = "cst")]
    pub fn read_cst_tree(&self) -> Result<Option<crate::model::cst::CstTree>, StyError> {
        read_aux_slab_raw(&self.reader, &self.meta, "sty.cst")?
            .map(|b| cst_slab::decode_ancillary_cst_tree(&b))
            .transpose()
    }

    fn next_batch_inner(
        &self,
        morsel: &mut StyMorsel,
        state: &mut StyWorkerState,
        out: &mut VectorBatch<'static>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, StyError> {
        if cancel.is_cancelled() {
            return Err(StyError::Cancelled);
        }
        if let Some(slot) = &self.dynamic_filter {
            if slot.refresh_all(
                &mut state.dyn_gen,
                &mut state.dyn_pred,
                &mut state.dyn_filters,
                &mut state.dyn_always_false,
            ) {
                state.dyn_gates.clear();
            }
            if state.dyn_always_false {
                return Ok(false);
            }
        }
        if morsel.row_cursor >= morsel.active_rows {
            return Ok(false);
        }
        if !morsel.page_cache_loaded
            && let Some(ref dp) = state.dyn_pred
            && !stripe_may_match(
                &self.reader,
                &self.meta,
                morsel.stripe_idx,
                &self.projection,
                dp.predicates(),
            )?
        {
            self.stats.stripes_pruned.fetch_add(1, Ordering::Relaxed);
            morsel.row_cursor = morsel.active_rows;
            return Ok(false);
        }
        if self.projection.is_empty() {
            let take = (morsel.active_rows - morsel.row_cursor).min(BATCH_SIZE);
            morsel.row_cursor += take;
            let seq = ((morsel.stripe_idx as u64) << 24) | u64::from(morsel.sub_batch);
            morsel.sub_batch += 1;
            *out = VectorBatch::dense(Vec::new(), take, seq);
            return Ok(true);
        }
        if !morsel.page_cache_loaded {
            let stripe_rows = morsel.active_rows;
            morsel.loaded_cols = vec![None; self.projection.len()];
            let mut surv: Option<Vec<u32>> = None;
            for &pc in &self.pred_proj_cols {
                if cancel.is_cancelled() {
                    return Err(StyError::Cancelled);
                }
                let cpreds: Vec<ScanPredicate> = self
                    .predicates
                    .iter()
                    .filter(|p| p.col == pc)
                    .cloned()
                    .collect();
                let mut page_surv = Vec::new();
                let col = read_column_chunk_pages(
                    &self.reader,
                    &self.meta,
                    morsel.stripe_idx,
                    self.projection[pc],
                    surv.as_deref(),
                    Some((&cpreds, &mut page_surv)),
                    state,
                    self.budget.as_ref(),
                    self.max_page_bytes,
                    self.verify_crc,
                    cancel,
                    Some(&self.stats),
                )?;
                if page_surv.is_empty() {
                    morsel.active_rows = 0;
                    morsel.page_cache_loaded = true;
                    return Ok(false);
                }
                let mut lsel: Option<Vec<u32>> = None;
                for pred in &cpreds {
                    eval_column_predicate(
                        &col,
                        &pred.op,
                        lsel.as_deref(),
                        col.len(),
                        &mut state.sel_scratch,
                    );
                    if state.sel_scratch.is_empty() {
                        morsel.active_rows = 0;
                        morsel.page_cache_loaded = true;
                        return Ok(false);
                    }
                    lsel = Some(core::mem::take(&mut state.sel_scratch));
                }
                let ls = lsel.unwrap();
                let sel_prev: Vec<u32> = ls.iter().map(|&i| page_surv[i as usize]).collect();
                let next_surv = if let Some(ref prev) = surv {
                    for &prev_pc in &self.pred_proj_cols {
                        if prev_pc == pc {
                            break;
                        }
                        if let Some(ref mut pcol) = morsel.loaded_cols[prev_pc] {
                            *pcol = take_column_sel(pcol, &sel_prev);
                        }
                    }
                    sel_prev.iter().map(|&j| prev[j as usize]).collect()
                } else {
                    sel_prev
                };
                morsel.loaded_cols[pc] = Some(take_column_sel(&col, &ls));
                surv = Some(next_surv);
            }
            for pi in 0..self.projection.len() {
                if morsel.loaded_cols[pi].is_some() {
                    continue;
                }
                if cancel.is_cancelled() {
                    return Err(StyError::Cancelled);
                }
                morsel.loaded_cols[pi] = Some(read_column_chunk_pages(
                    &self.reader,
                    &self.meta,
                    morsel.stripe_idx,
                    self.projection[pi],
                    surv.as_deref(),
                    None,
                    state,
                    self.budget.as_ref(),
                    self.max_page_bytes,
                    self.verify_crc,
                    cancel,
                    Some(&self.stats),
                )?);
            }
            morsel.active_rows = surv.as_ref().map_or(stripe_rows, Vec::len);
            morsel.page_cache_loaded = true;
        }
        while morsel.row_cursor < morsel.active_rows {
            if cancel.is_cancelled() {
                return Err(StyError::Cancelled);
            }
            let start = morsel.row_cursor;
            let end = start.saturating_add(BATCH_SIZE).min(morsel.active_rows);
            morsel.row_cursor = end;
            let cols: Vec<_> = if start == 0 && end == morsel.active_rows {
                morsel
                    .loaded_cols
                    .iter_mut()
                    .map(|c| c.take().unwrap())
                    .collect()
            } else {
                morsel
                    .loaded_cols
                    .iter()
                    .map(|c| slice_column_range(c.as_ref().unwrap(), start, end))
                    .collect()
            };
            let seq = ((morsel.stripe_idx as u64) << 24) | u64::from(morsel.sub_batch);
            morsel.sub_batch += 1;
            let mut batch = VectorBatch::dense(cols, end - start, seq);
            if let Some(ref f) = state.dyn_filters {
                apply_dynamic_filters_to_batch(
                    f,
                    &mut batch,
                    &mut state.sel_scratch,
                    &mut state.dyn_gates,
                );
            } else if let Some(ref dp) = state.dyn_pred {
                dp.apply_to_batch(&mut batch, &mut state.sel_scratch);
            }
            if !batch.is_empty() {
                *out = batch;
                return Ok(true);
            }
        }
        Ok(false)
    }
}

impl MorselSource<'static> for StyFileSource {
    type Morsel = StyMorsel;
    type WorkerState = StyWorkerState;
    #[inline]
    fn schema(&self) -> &[LogicalType] {
        &self.projected_types
    }
    #[inline]
    fn suggested_parallelism(&self) -> usize {
        self.surviving_stripes.len().max(1)
    }
    #[inline]
    fn claim_morsel(&self) -> Option<Self::Morsel> {
        if self
            .dynamic_filter
            .as_ref()
            .is_some_and(|s| s.is_always_false())
        {
            return None;
        }
        let &si = self
            .surviving_stripes
            .get(self.next_morsel.fetch_add(1, Ordering::Relaxed))?;
        Some(StyMorsel {
            stripe_idx: si,
            row_cursor: 0,
            active_rows: self.meta.footer.stripes[si].row_count as usize,
            sub_batch: 0,
            loaded_cols: Vec::new(),
            page_cache_loaded: false,
        })
    }
    #[inline]
    fn new_worker_state(&self) -> Self::WorkerState {
        StyWorkerState::new()
    }
    #[inline]
    fn next_batch(
        &self,
        morsel: &mut Self::Morsel,
        state: &mut Self::WorkerState,
        out: &mut VectorBatch<'static>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, SourceError> {
        self.next_batch_inner(morsel, state, out, cancel)
            .map_err(Into::into)
    }
}

fn read_page_frame_borrowed<'a>(
    reader: &'a Arc<dyn ReadAt>,
    pdesc: &FooterPageDesc,
    exp_stripe: usize,
    exp_col: u32,
    max_cascade: u8,
    max_page_bytes: usize,
    io_buf: &'a mut Vec<u8>,
) -> Result<(StyPageFrameHeader, &'a [u8]), StyError> {
    let pay_len = wire_len_to_usize(u64::from(pdesc.stored_payload_len))?;
    let need = PAGE_HEADER_LEN
        .checked_add(pay_len)
        .ok_or(StyError::AddressSpaceOverflow)?;
    let frame: &[u8] = if let Some(all) = reader.as_slice() {
        let s = wire_len_to_usize(pdesc.frame_offset)?;
        all.get(s..s.checked_add(need).ok_or(StyError::AddressSpaceOverflow)?)
            .ok_or(StyError::CorruptFormat("page frame OOB"))?
    } else {
        if io_buf.len() < need {
            io_buf.clear();
            io_buf
                .try_reserve_exact(need)
                .map_err(|_| StyError::OutOfMemory)?;
            io_buf.resize(need, 0);
        }
        reader.read_exact_at(pdesc.frame_offset, &mut io_buf[..need])?;
        &io_buf[..need]
    };
    let hdr = StyPageFrameHeader::decode(&frame[..PAGE_HEADER_LEN], max_cascade, max_page_bytes)?;
    if hdr.stripe_ordinal as usize != exp_stripe
        || hdr.physical_col_id != exp_col
        || hdr.page_kind != pdesc.page_kind
        || hdr.cascade_depth != pdesc.cascade_depth
        || hdr.stage0_codec != pdesc.stage0_codec
        || hdr.stage1_codec != pdesc.stage1_codec
        || hdr.first_row_in_stripe != pdesc.first_row_in_stripe
        || hdr.row_count != pdesc.row_count
        || hdr.null_count != pdesc.null_count
        || hdr.stored_payload_len != pdesc.stored_payload_len
        || hdr.uncompressed_logical_len != pdesc.uncompressed_len
        || hdr.payload_crc32c_masked != pdesc.payload_crc32c_masked
    {
        return Err(StyError::CorruptFormat("page header mismatches footer"));
    }
    Ok((hdr, &frame[PAGE_HEADER_LEN..need]))
}

#[allow(clippy::too_many_arguments)]
fn read_column_chunk_pages(
    reader: &Arc<dyn ReadAt>,
    meta: &StyFileMeta,
    stripe_idx: usize,
    top_col_idx: usize,
    surv_rows: Option<&[u32]>,
    mut page_preds: Option<(&[ScanPredicate], &mut Vec<u32>)>,
    state: &mut StyWorkerState,
    budget: Option<&Arc<dyn BudgetAccount>>,
    max_page_bytes: usize,
    verify_crc: bool,
    cancel: &dyn CancelToken,
    stats: Option<&AtomicScanStats>,
) -> Result<ColumnVector<'static>, StyError> {
    let chunk = &meta.footer.col_chunks
        [(meta.footer.stripes[stripe_idx].chunk_start_idx as usize) + top_col_idx];
    let (ty, max_c) = (&meta.schema.types[top_col_idx], meta.header.max_cascade);
    let (ps, pn) = (
        chunk.first_data_page_idx as usize,
        chunk.data_page_count as usize,
    );
    if pn == 0 || surv_rows.is_some_and(<[u32]>::is_empty) {
        return Ok(ColumnVector::new_empty(ty.clone(), 0));
    }
    let (mut dict_arc, mut decoded, mut local_sel) = (None, Vec::new(), Vec::new());
    for pi in ps..ps + pn {
        if cancel.is_cancelled() {
            return Err(StyError::Cancelled);
        }
        if let Some(st) = stats {
            st.pages_total.fetch_add(1, Ordering::Relaxed);
        }
        let pdesc = &meta.footer.pages[pi];
        let (p_lo, p_hi) = (
            pdesc.first_row_in_stripe,
            pdesc.first_row_in_stripe.saturating_add(pdesc.row_count),
        );
        let page_sel = if let Some(sr) = surv_rows {
            let lo = sr.partition_point(|&r| r < p_lo);
            let hi = lo + sr[lo..].partition_point(|&r| r < p_hi);
            if lo == hi {
                if let Some(st) = stats {
                    st.pages_pruned.fetch_add(1, Ordering::Relaxed);
                }
                continue;
            }
            Some((lo, hi, &sr[lo..hi]))
        } else {
            None
        };
        if let Some((preds, _)) = &page_preds
            && pdesc.zone_stat_idx != NONE_IDX
            && preds.iter().any(|p| {
                !zone_map_may_match(
                    &meta.footer.zone_maps[pdesc.zone_stat_idx as usize],
                    ty,
                    &meta.footer.string_pool,
                    p,
                )
            })
        {
            if let Some(st) = stats {
                st.pages_pruned.fetch_add(1, Ordering::Relaxed);
            }
            continue;
        }
        if dict_arc.is_none() && chunk.dict_page_idx != NONE_IDX {
            let dp = &meta.footer.pages[chunk.dict_page_idx as usize];
            let (dh, dpay) = read_page_frame_borrowed(
                reader,
                dp,
                stripe_idx,
                chunk.physical_col_id,
                max_c,
                max_page_bytes,
                &mut state.io_buf,
            )?;
            dict_arc = Some(decode_dict_page(
                &dh,
                dpay,
                ty,
                &mut state.decompressor,
                &mut state.decomp_buf,
                budget,
                max_page_bytes,
                verify_crc,
            )?);
        }
        let (hdr, pay) = read_page_frame_borrowed(
            reader,
            pdesc,
            stripe_idx,
            chunk.physical_col_id,
            max_c,
            max_page_bytes,
            &mut state.io_buf,
        )?;
        let col = decode_data_page(
            &hdr,
            pay,
            ty,
            dict_arc.as_ref(),
            &mut state.decompressor,
            &mut state.decomp_buf,
            budget,
            max_page_bytes,
            verify_crc,
        )?;
        if col.len() != pdesc.row_count as usize {
            return Err(StyError::CorruptFormat("decoded page len != row_count"));
        }
        if let Some((lo, hi, psel)) = page_sel {
            if let Some((_, ref mut surv_out)) = page_preds {
                surv_out.extend(lo as u32..hi as u32);
            }
            local_sel.clear();
            local_sel.extend(psel.iter().map(|&r| r - p_lo));
            decoded.push(take_column_sel(&col, &local_sel));
        } else {
            if let Some((_, ref mut surv_out)) = page_preds {
                surv_out.extend(p_lo..p_hi);
            }
            decoded.push(col);
        }
    }
    if decoded.is_empty() {
        Ok(ColumnVector::new_empty(ty.clone(), 0))
    } else if decoded.len() == 1 {
        Ok(decoded.pop().unwrap())
    } else {
        let refs: Vec<_> = decoded.iter().collect();
        concat_column_vectors(&refs, ty, budget)
    }
}

fn stripe_may_match(
    reader: &Arc<dyn ReadAt>,
    meta: &StyFileMeta,
    stripe_idx: usize,
    projection: &[usize],
    predicates: &[ScanPredicate],
) -> Result<bool, StyError> {
    let cs = meta.footer.stripes[stripe_idx].chunk_start_idx as usize;
    for pred in predicates {
        let Some(&tc) = projection.get(pred.col) else {
            continue;
        };
        let ch = &meta.footer.col_chunks[cs + tc];
        let ty = &meta.schema.types[tc];
        if ch.chunk_zone_stat_idx != NONE_IDX
            && !zone_map_may_match(
                &meta.footer.zone_maps[ch.chunk_zone_stat_idx as usize],
                ty,
                &meta.footer.string_pool,
                pred,
            )
        {
            return Ok(false);
        }
        if ch.chunk_sbbf_idx != NONE_IDX && op_uses_sbbf(&pred.op) {
            let sb = &meta.footer.sbbf_dir[ch.chunk_sbbf_idx as usize];
            let raw = read_checked_blob(
                reader,
                sb.file_offset,
                u64::from(sb.byte_len),
                sb.bitset_crc32c_masked,
                "SBBF",
            )?;
            if !sbbf_may_match(&decode_sbbf_parquet(&raw, sb)?, ty, pred) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn op_uses_sbbf(op: &PredicateOp) -> bool {
    match op {
        PredicateOp::Cmp(CmpOp::Eq, _) | PredicateOp::InList(_) => true,
        PredicateOp::Or(bs) => bs.iter().all(op_uses_sbbf),
        _ => false,
    }
}

// ============================================================================
// Unified O(BATCH_SIZE) Column Slicing & Selection Gather
// ============================================================================

#[derive(Clone, Copy)]
enum RowPick<'a> {
    Range(usize, usize),
    Sel(&'a [u32]),
}

fn pick_vec<T: Copy>(v: &[T], pick: RowPick<'_>) -> Vec<T> {
    match pick {
        RowPick::Range(s, e) => v[s..e].to_vec(),
        RowPick::Sel(sel) => sel.iter().map(|&r| v[r as usize]).collect(),
    }
}

fn pick_column(col: &ColumnVector<'static>, pick: RowPick<'_>) -> ColumnVector<'static> {
    let n = match pick {
        RowPick::Range(s, e) => {
            if s == 0 && e == col.len() {
                return col.clone();
            }
            e - s
        }
        RowPick::Sel(sel) => {
            if sel.len() == col.len() && sel.iter().enumerate().all(|(i, &r)| r as usize == i) {
                return col.clone();
            }
            sel.len()
        }
    };
    let data = match &col.data {
        ColumnData::FlatBool(v) => ColumnData::FlatBool(pick_vec(v, pick)),
        ColumnData::FlatI32(v) => ColumnData::FlatI32(pick_vec(v, pick)),
        ColumnData::FlatI64(v) => ColumnData::FlatI64(pick_vec(v, pick)),
        ColumnData::FlatU64(v) => ColumnData::FlatU64(pick_vec(v, pick)),
        ColumnData::FlatI128(v) => ColumnData::FlatI128(pick_vec(v, pick)),
        ColumnData::FlatF64(v) => ColumnData::FlatF64(pick_vec(v, pick)),
        ColumnData::StringView { views, buffers } => ColumnData::StringView {
            views: pick_vec(views, pick),
            buffers: buffers.clone(),
        },
        ColumnData::Dictionary { keys, values } => ColumnData::Dictionary {
            keys: match keys {
                DictKeys::U16(v) => DictKeys::U16(pick_vec(v, pick)),
                DictKeys::U32(v) => DictKeys::U32(pick_vec(v, pick)),
            },
            values: Arc::clone(values),
        },
        ColumnData::Constant { value, .. } => ColumnData::Constant {
            value: value.clone(),
            len: n,
        },
        ColumnData::Variant(vc) => {
            let mut sub = VariantColumn::with_capacity(n);
            sub.buffers = vc.buffers.clone();
            if vc.metadata.is_shared() {
                sub.metadata = vc.metadata.clone();
            }
            match pick {
                RowPick::Range(s, e) => {
                    if !vc.metadata.is_shared() {
                        for (d, r) in (s..e).enumerate() {
                            sub.metadata.push_row_meta(d, vc.metadata.meta_for_row(r));
                        }
                    }
                    sub.values.extend_from_slice(&vc.values[s..e]);
                }
                RowPick::Sel(sel) => {
                    if !vc.metadata.is_shared() {
                        for (d, &r) in sel.iter().enumerate() {
                            sub.metadata
                                .push_row_meta(d, vc.metadata.meta_for_row(r as usize));
                        }
                    }
                    sel.iter()
                        .for_each(|&r| sub.values.push(vc.values[r as usize]));
                }
            }
            ColumnData::Variant(Box::new(sub))
        }
        ColumnData::Struct { fields, .. } => ColumnData::Struct {
            fields: fields
                .iter()
                .map(|(nm, f)| (nm.clone(), pick_column(f, pick)))
                .collect(),
            len: n,
        },
        ColumnData::List { offsets, values } => match pick {
            RowPick::Range(s, e) => {
                let base = offsets[s];
                ColumnData::List {
                    offsets: offsets[s..=e].iter().map(|&o| o - base).collect(),
                    values: Box::new(pick_column(
                        values,
                        RowPick::Range(base as usize, offsets[e] as usize),
                    )),
                }
            }
            RowPick::Sel(sel) => {
                let (mut noffs, mut esel) = (Vec::with_capacity(n + 1), Vec::new());
                noffs.push(0u32);
                for &r in sel {
                    esel.extend(offsets[r as usize]..offsets[r as usize + 1]);
                    noffs.push(esel.len() as u32);
                }
                ColumnData::List {
                    offsets: noffs,
                    values: Box::new(pick_column(values, RowPick::Sel(&esel))),
                }
            }
        },
    };
    let pick_bm = |bm: &ValidityBitmap| match pick {
        RowPick::Range(s, e) => {
            let mut o = ValidityBitmap::with_capacity(n);
            (s..e).for_each(|r| o.push(bm.is_valid(r)));
            o
        }
        RowPick::Sel(sel) => bm.compact_by_sel(sel),
    };
    let val = col.validity().and_then(|bm| {
        let s = pick_bm(bm);
        (!s.all_are_valid()).then_some(s)
    });
    let abs = col.absent().and_then(|ab| {
        let s = pick_bm(ab);
        (s.count_valid() > 0).then(|| Box::new(s))
    });
    ColumnVector::with_validity_and_absent(col.logical_type.clone(), data, val, abs)
}

fn slice_column_range(
    col: &ColumnVector<'static>,
    start: usize,
    end: usize,
) -> ColumnVector<'static> {
    pick_column(col, RowPick::Range(start, end))
}

fn take_column_sel(col: &ColumnVector<'static>, sel: &[u32]) -> ColumnVector<'static> {
    pick_column(col, RowPick::Sel(sel))
}

// ============================================================================
// Top-Level Helpers (`read_sty_batches`, `validate_sty`) & Linear O(N) Concat
// ============================================================================

fn drain_sty_source(
    src: &StyFileSource,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, StyError> {
    if cancel.is_cancelled() {
        return Err(StyError::Cancelled);
    }
    let n = src.surviving_stripe_count();
    if n == 0 {
        return Ok(Vec::new());
    }
    let (collected, first_err, stop) = (
        SyncLock::new(Vec::<OwnedBatch>::new()),
        SyncLock::new(None::<(usize, StyError)>),
        AtomicUsize::new(usize::MAX),
    );
    exec.run_parallel(exec.parallelism().min(n).max(1), &|_, _| {
        let (mut state, mut local) = (src.new_worker_state(), Vec::new());
        let mut scratch = VectorBatch::new_with_schema(src.schema(), BATCH_SIZE);
        while let Some(mut m) = src.claim_morsel() {
            let si = m.stripe_idx;
            while si < stop.load(Ordering::Acquire) {
                match src.next_batch_inner(&mut m, &mut state, &mut scratch, cancel) {
                    Ok(true) => local.push(core::mem::replace(
                        &mut scratch,
                        VectorBatch::new_with_schema(src.schema(), BATCH_SIZE),
                    )),
                    Ok(false) => break,
                    Err(e) => {
                        stop.fetch_min(si, Ordering::AcqRel);
                        first_err.with(|s| {
                            if !matches!(s, Some((p, _)) if *p <= si) {
                                *s = Some((si, e));
                            }
                        });
                        return;
                    }
                }
            }
            if si >= stop.load(Ordering::Acquire) {
                break;
            }
        }
        if !local.is_empty() {
            collected.with(|all| all.extend(local));
        }
    });
    if let Some((_, e)) = first_err.into_inner() {
        return Err(e);
    }
    if cancel.is_cancelled() {
        return Err(StyError::Cancelled);
    }
    let mut batches = collected.into_inner();
    batches.sort_unstable_by_key(|b| b.batch_seq);
    Ok(batches)
}

/// Opens a `.sty` file, reads all surviving projected batches in deterministic order, and
/// returns `(StyFileMeta, batches)`.
pub fn read_sty_batches(
    reader: Arc<dyn ReadAt>,
    opts: StyReadOptions,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<(StyFileMeta, Vec<OwnedBatch>), StyError> {
    if cancel.is_cancelled() {
        return Err(StyError::Cancelled);
    }
    let r = StyReader::open(Arc::clone(&reader), &opts)?;
    let meta = r.meta().clone();
    Ok((meta, r.read_all_batches(opts, exec, cancel)?))
}

/// Fully validates a `.sty` container (header, trailer, footer directory, monotonic intervals,
/// section/SBBF/aux-slab CRCs, and every page payload across all stripes).
pub fn validate_sty(
    reader: Arc<dyn ReadAt>,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<StyFileMeta, StyError> {
    if cancel.is_cancelled() {
        return Err(StyError::Cancelled);
    }
    let r = StyReader::open(reader, &StyReadOptions::default())?;
    r.validate(exec, cancel)?;
    Ok(r.meta().clone())
}

fn schema_has(schema: &[LogicalType], pred: fn(&LogicalType) -> bool) -> bool {
    schema.iter().any(|ty| match ty.unwrap_dict() {
        t if pred(t) => true,
        LogicalType::List(e) => schema_has(core::slice::from_ref(e), pred),
        LogicalType::Struct(fs) => fs
            .iter()
            .any(|(_, t)| schema_has(core::slice::from_ref(t), pred)),
        _ => false,
    })
}

fn concat_column_vectors(
    cols: &[&ColumnVector<'static>],
    ty: &LogicalType,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Result<ColumnVector<'static>, StyError> {
    if cols.is_empty() {
        return Ok(ColumnVector::new_empty(ty.clone(), 0));
    }
    if cols.len() == 1 {
        return Ok(cols[0].clone());
    }
    let mixed = cols
        .iter()
        .any(|c| matches!(c.data, ColumnData::Dictionary { .. }))
        && cols
            .iter()
            .any(|c| !matches!(c.data, ColumnData::Dictionary { .. }));
    let mut acc = if mixed && matches!(cols[0].data, ColumnData::Dictionary { .. }) {
        flatten_dict_slice(cols[0], 0, cols[0].len())?
    } else {
        cols[0].clone()
    };
    for &c in &cols[1..] {
        if mixed && matches!(c.data, ColumnData::Dictionary { .. }) {
            let flat = flatten_dict_slice(c, 0, c.len())?;
            append_or_promote(&mut acc, &flat, NumericDriftMode::Sql3vl, budget);
        } else {
            append_or_promote(&mut acc, c, NumericDriftMode::Sql3vl, budget);
        }
    }
    Ok(acc)
}
