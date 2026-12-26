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
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::host::{ByteWrite, CancelToken, Executor, ReadAt, SyncLock};
use crate::io::compress::{BlockDecompressor, compress_block};
use crate::model::SourceError;
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, BufferBacking, CmpOp, ColumnData, ColumnPredicate, ColumnVector,
    DynamicFilter, DynamicFilterSlot, LogicalType, MorselSource, NumericDriftMode, OwnedBatch,
    PredicateOp, ScanPredicate, SelectivityGate, VectorBatch, apply_dynamic_filters_to_batch,
    eval_column_predicate, merge_and_promote,
};
use crate::model::format::FormatId;
use crate::model::write::{
    BatchChunkBuilder, EncodedChunk, FormatBatchWriter, WriteError, WriteOptions, WriteReport,
};

use super::StyError;
use super::cascade::{
    EncodedChunkPages, ShredPathInfo, decode_data_page, decode_dict_page,
    decode_shredded_variant_page, encode_column_chunk, flatten_dict_slice,
};
use super::cst_slab;
use super::footer::{
    DecodedSchema, FooterPageDesc, NONE_IDX, StringPool, StringPoolBuilder, StyAuxSlabEntry,
    StyColumnChunkDesc, StyColumnDesc, StyFooter, StyFooterHeader, StyStripeDesc,
    StyVariantShredNode, encode_schema_cols,
};
use super::stats::{
    SBBF_ALG_PARQUET_256B, SBBF_HASH_XXH64_SEED0, SketchKind, StySbbfBuilder, StySbbfDirEntry,
    StySbbfFilter, StySketchEntry, StyZoneMapEntry, UllWireBuilder, ZoneMapAccum,
    hash_col_row_xxh64, sbbf_may_match, variant_shred_may_match, zone_map_may_match,
};
use super::variant_shred::{SHRED_COL_NONE, SHRED_FLAG_RESIDUAL_ALL_NULL, ShredKind};
use super::wire::{
    BlockCodec, DEFAULT_PAGE_ALIGN_EXP, ENDIAN_TAG_LE, HEADER_LEN, MAJOR_VERSION, MAX_CASCADE,
    MAX_FOOTER_UNCOMPRESSED_BYTES, MAX_PAGE_ALIGN_EXP, MAX_PAGE_UNCOMPRESSED_BYTES, META_ALIGN_EXP,
    MIN_FILE_SIZE, MIN_PAGE_ALIGN_EXP, MINOR_VERSION, PAGE_HEADER_LEN, PageKind, StyHeader,
    StyPageFrameHeader, StyTrailer, TRAILER_LEN, align_up, cap_flags, check_decompression_budget,
    compute_masked_crc, footer_flags, header_flags, pad_to_align, try_alloc_zeroed,
    try_reserve_bytes, try_vec, verify_masked_crc, wire_len_to_usize, xxh64,
};

const DEFAULT_STRIPE_ROWS: usize = 65_536;
const DEFAULT_STRIPE_BYTES: usize = 32 * 1024 * 1024;
const DEFAULT_PAGE_TARGET_BYTES: usize = 128 * 1024;
const TAIL_PREFETCH_BYTES: usize = 64 * 1024;

// ============================================================================
// Public Options & File Metadata
// ============================================================================

/// Configuration controlling `.sty` (`STYF v1.0`) container writing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StyWriteOptions {
    /// Target maximum rows per stripe (default `65,536`).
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
    /// Selects Stage-1 Zstandard block compression.
    #[must_use]
    pub const fn with_zstd(mut self) -> Self {
        self.block_codec = BlockCodec::Zstd;
        self
    }
    /// Selects Stage-1 Gzip block compression.
    #[must_use]
    pub const fn with_gzip(mut self) -> Self {
        self.block_codec = BlockCodec::Gzip;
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
        if !self.compress_footer {
            BlockCodec::None
        } else if self.block_codec == BlockCodec::Zstd {
            BlockCodec::Zstd
        } else if self.block_codec == BlockCodec::None {
            BlockCodec::None
        } else {
            BlockCodec::Lz4Raw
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
    /// Optional memory-budget account for owned decoded string/binary backing buffers.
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
        let Some(&root_id) = self.schema.top_col_ids.get(col_idx) else {
            return Vec::new();
        };
        self.footer
            .variant_shred
            .iter()
            .filter(|n| n.root_variant_col_id == root_id)
            .filter_map(|n| {
                let p = self.footer.string_pool.get_str(n.field_path_str_id).ok()?;
                Some((String::from(p), n.is_residual_all_null()))
            })
            .collect()
    }
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn column_zone_map(&self, col_idx: usize) -> Option<&StyZoneMapEntry> {
        let desc = self
            .footer
            .schema_cols
            .get(*self.schema.top_col_ids.get(col_idx)? as usize)?;
        (desc.col_zone_stat_idx != NONE_IDX)
            .then(|| self.footer.zone_maps.get(desc.col_zone_stat_idx as usize))
            .flatten()
    }
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn column_ull_sketch_blob(&self, col_idx: usize) -> Option<&[u8]> {
        let desc = self
            .footer
            .schema_cols
            .get(*self.schema.top_col_ids.get(col_idx)? as usize)?;
        let (e, b) = (desc.col_ull_sketch_idx != NONE_IDX)
            .then(|| self.footer.sketches.get(desc.col_ull_sketch_idx as usize))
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
    ull: Option<UllWireBuilder>,
    variant_shred_paths: Vec<ShredPathInfo>,
}

struct EncodedStripe {
    row_count: u32,
    raw_bytes: u64,
    stripe_bytes: Vec<u8>,
    chunks: Vec<EncodedChunkRel>,
}

fn encode_stripe_from_batch(
    batch: &OwnedBatch,
    top_col_ids: &[u32],
    schema: &[LogicalType],
    opts: &StyWriteOptions,
) -> Result<EncodedStripe, StyError> {
    let align = 1usize << opts.page_align_exp;
    let row_count = u32::try_from(batch.raw_len)
        .map_err(|_| StyError::CorruptFormat("stripe row_count overflow"))?;
    let (mut stripe_bytes, mut chunks, mut total_raw) = (Vec::new(), try_vec(schema.len())?, 0u64);

    for (ci, (col, ty)) in batch.columns.iter().zip(schema).enumerate() {
        pad_to_align(&mut stripe_bytes, align)?;
        let (chunk_rel_start, phys_id) = (stripe_bytes.len() as u64, top_col_ids[ci]);
        let mut chunk_zone = ZoneMapAccum::new(ty);
        chunk_zone.observe_column(col, 0, col.len());

        let hashable = (opts.enable_sbbf || opts.enable_sketches)
            && !matches!(
                ty.unwrap_dict(),
                LogicalType::Null
                    | LogicalType::List(_)
                    | LogicalType::Struct(_)
                    | LogicalType::Variant
            );
        let mut ull = (hashable && opts.enable_sketches).then(UllWireBuilder::new);
        let mut sbbf = (hashable && opts.enable_sbbf && !col.is_empty())
            .then(|| StySbbfBuilder::with_ndv(col.len().min(65_536)));
        let mut hashed = 0usize;
        if hashable {
            for r in 0..col.len() {
                if let Some(h) = hash_col_row_xxh64(col, r) {
                    hashed += 1;
                    if let Some(ref mut u) = ull {
                        u.insert_hash(h);
                    }
                    if let Some(ref mut f) = sbbf {
                        f.insert_hash(h);
                    }
                }
            }
        }
        let sbbf_blob = if let Some(mut f) = sbbf
            && hashed > 0
        {
            let est = ull
                .as_ref()
                .map_or(hashed, |u| (u.quick_ndv_estimate() as usize).max(1));
            f.fold_to_observed_ndv(est.min(hashed));
            Some(f.finish_bytes()?)
        } else {
            None
        };

        let EncodedChunkPages {
            dict_page,
            data_pages,
            variant_shred_paths,
        } = encode_column_chunk(col, 0, phys_id, opts.page_target_bytes, opts.block_codec)?;
        let (mut uncomp_sum, mut null_sum) = (0u64, 0u32);

        let dict_rel = if let Some(dp) = dict_page {
            pad_to_align(&mut stripe_bytes, align)?;
            let off = stripe_bytes.len() as u64;
            uncomp_sum = uncomp_sum.saturating_add(u64::from(dp.header.uncompressed_logical_len));
            stripe_bytes.extend_from_slice(&dp.header.encode());
            stripe_bytes.extend_from_slice(&dp.payload);
            pad_to_align(&mut stripe_bytes, align)?;
            Some((off, (stripe_bytes.len() as u64 - off) as u32, dp.header))
        } else {
            None
        };

        let mut data_rels = try_vec(data_pages.len())?;
        for dp in data_pages {
            pad_to_align(&mut stripe_bytes, align)?;
            let off = stripe_bytes.len() as u64;
            uncomp_sum = uncomp_sum.saturating_add(u64::from(dp.header.uncompressed_logical_len));
            null_sum = null_sum.saturating_add(dp.header.null_count);
            let pzone = opts.enable_page_zone_maps.then(|| {
                let mut z = ZoneMapAccum::new(ty);
                let s = dp.header.first_row_in_stripe as usize;
                z.observe_column(col, s, s + dp.header.row_count as usize);
                z
            });
            stripe_bytes.extend_from_slice(&dp.header.encode());
            stripe_bytes.extend_from_slice(&dp.payload);
            pad_to_align(&mut stripe_bytes, align)?;
            data_rels.push((
                off,
                (stripe_bytes.len() as u64 - off) as u32,
                dp.header,
                pzone,
            ));
        }
        total_raw = total_raw.saturating_add(uncomp_sum);
        chunks.push(EncodedChunkRel {
            physical_col_id: phys_id,
            rel_offset: chunk_rel_start,
            stored_len: stripe_bytes.len() as u64 - chunk_rel_start,
            uncompressed_len: uncomp_sum,
            row_count,
            null_count: null_sum,
            dict_page: dict_rel,
            data_pages: data_rels,
            chunk_zone,
            sbbf_blob,
            ull,
            variant_shred_paths,
        });
    }
    pad_to_align(&mut stripe_bytes, align)?;
    Ok(EncodedStripe {
        row_count,
        raw_bytes: total_raw,
        stripe_bytes,
        chunks,
    })
}

fn patch_stripe_ordinal(stripe: &mut EncodedStripe, stripe_ordinal: u32) {
    let mut patch = |rel_off: u64, hdr: &mut StyPageFrameHeader| {
        hdr.stripe_ordinal = stripe_ordinal;
        let off = rel_off as usize;
        stripe.stripe_bytes[off..off + PAGE_HEADER_LEN].copy_from_slice(&hdr.encode());
    };
    for ch in &mut stripe.chunks {
        if let Some((off, _, ref mut hdr)) = ch.dict_page {
            patch(off, hdr);
        }
        for (off, _, hdr, _) in &mut ch.data_pages {
            patch(*off, hdr);
        }
    }
}

// ============================================================================
// Streaming Writer (`StyWriter` implementing `FormatBatchWriter`)
// ============================================================================

#[derive(Default)]
struct StripeAccum {
    batches: Vec<OwnedBatch>,
    rows: usize,
    bytes: usize,
}

impl StripeAccum {
    fn push(&mut self, batch: &VectorBatch<'_>, opts: &StyWriteOptions) -> bool {
        if batch.is_empty() {
            return false;
        }
        let owned = compact_and_own(batch);
        self.rows = self.rows.saturating_add(owned.raw_len);
        self.bytes = self.bytes.saturating_add(estimate_batch_bytes(&owned));
        self.batches.push(owned);
        self.rows >= opts.stripe_row_limit || self.bytes >= opts.stripe_byte_limit
    }

    fn take_merged(&mut self, schema: &[LogicalType]) -> Result<Option<OwnedBatch>, StyError> {
        if self.batches.is_empty() {
            return Ok(None);
        }
        let batches = core::mem::take(&mut self.batches);
        (self.rows, self.bytes) = (0, 0);
        let merged = concat_owned_batches(&batches, schema)?;
        Ok((merged.raw_len > 0).then_some(merged))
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
    file_ulls: Vec<Option<UllWireBuilder>>,
    stripes: Vec<StyStripeDesc>,
    col_chunks: Vec<StyColumnChunkDesc>,
    pages: Vec<FooterPageDesc>,
    zone_maps: Vec<StyZoneMapEntry>,
    sketches: Vec<(StySketchEntry, Vec<u8>)>,
    pending_sbbfs: Vec<(Vec<u8>, u32, u32, u32)>,
    pending_aux_slabs: Vec<(String, u16, u16, Vec<u8>)>,
    variant_shred_accum: BTreeMap<(u32, String), (ShredKind, bool, usize)>,
    accum: StripeAccum,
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

    #[allow(dead_code)]
    pub(crate) fn add_aux_slab(&mut self, key: String, kind: u16, flags: u16, bytes: Vec<u8>) {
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
            BlockCodec::None => cst_slab::CstSlabCodec::None,
            BlockCodec::Zstd => cst_slab::CstSlabCodec::Zstd,
            _ => cst_slab::CstSlabCodec::Lz4Raw,
        };
        let mut blob = Vec::new();
        cst_slab::encode_ancillary_cst_tree(tree, codec, &mut blob)?;
        self.pending_aux_slabs.push((
            String::from("sty.cst"),
            PageKind::CstSlab as u16,
            cst_slab::CST_SLAB_FLAG_ANCILLARY,
            blob,
        ));
        Ok(())
    }

    fn write_all_counted(&mut self, out: &mut dyn ByteWrite, data: &[u8]) -> Result<(), StyError> {
        out.write_all(data)?;
        self.bytes_written = self
            .bytes_written
            .checked_add(data.len() as u64)
            .ok_or(StyError::CorruptFormat("file size overflow"))?;
        Ok(())
    }

    fn write_pad(&mut self, out: &mut dyn ByteWrite, align: u64) -> Result<(), StyError> {
        let mut rem = (align_up(self.bytes_written, align)? - self.bytes_written) as usize;
        let zeros = [0u8; 64];
        while rem > 0 {
            let step = rem.min(64);
            self.write_all_counted(out, &zeros[..step])?;
            rem -= step;
        }
        Ok(())
    }

    fn flush_pending(&mut self, out: &mut dyn ByteWrite) -> Result<(), StyError> {
        let Some(merged) = self.accum.take_merged(&self.schema)? else {
            return Ok(());
        };
        let enc = encode_stripe_from_batch(&merged, &self.top_col_ids, &self.schema, &self.opts)?;
        self.commit_encoded_stripe(enc, out)
    }

    fn push_footer_page(
        &mut self,
        stripe_start: u64,
        rel: u64,
        pad: u32,
        hdr: &StyPageFrameHeader,
        kind: PageKind,
        zone_stat_idx: u32,
    ) -> u32 {
        let idx = self.pages.len() as u32;
        self.pages.push(FooterPageDesc {
            frame_offset: stripe_start + rel,
            frame_padded_len: pad,
            stored_payload_len: hdr.stored_payload_len,
            uncompressed_len: hdr.uncompressed_logical_len,
            first_row_in_stripe: if kind == PageKind::Dict {
                0
            } else {
                hdr.first_row_in_stripe
            },
            row_count: hdr.row_count,
            null_count: if kind == PageKind::Dict {
                0
            } else {
                hdr.null_count
            },
            page_kind: kind,
            cascade_depth: hdr.cascade_depth,
            stage0_codec: hdr.stage0_codec,
            stage1_codec: hdr.stage1_codec,
            payload_crc32c_masked: hdr.payload_crc32c_masked,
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
        let stripe_ordinal = u32::try_from(self.stripes.len())
            .map_err(|_| StyError::CorruptFormat("stripe count overflow"))?;
        patch_stripe_ordinal(&mut stripe, stripe_ordinal);
        let (stripe_start, chunk_start_idx, stripe_len) = (
            self.bytes_written,
            u32::try_from(self.col_chunks.len())
                .map_err(|_| StyError::CorruptFormat("chunk count overflow"))?,
            stripe.stripe_bytes.len() as u64,
        );
        self.write_all_counted(out, &stripe.stripe_bytes)?;

        for (ci, ch) in stripe.chunks.into_iter().enumerate() {
            for info in ch.variant_shred_paths {
                let entry = self
                    .variant_shred_accum
                    .entry((ch.physical_col_id, info.path))
                    .or_insert((info.kind, info.residual_all_null, 0));
                entry.1 &= info.residual_all_null;
                entry.2 += 1;
            }
            self.file_zones[ci].merge(&ch.chunk_zone);
            if let (Some(dst), Some(src)) = (&mut self.file_ulls[ci], &ch.ull) {
                dst.merge(src);
            }
            let dict_page_idx = ch.dict_page.map_or(NONE_IDX, |(rel, pad, hdr)| {
                self.push_footer_page(stripe_start, rel, pad, &hdr, PageKind::Dict, NONE_IDX)
            });
            let (first_dp, dp_cnt) = (self.pages.len() as u32, ch.data_pages.len() as u32);
            for (rel, pad, hdr, pzone) in ch.data_pages {
                let z_idx = match pzone {
                    Some(pz) => {
                        let zi = self.zone_maps.len() as u32;
                        self.zone_maps.push(pz.finish(&mut self.pool, None)?);
                        zi
                    }
                    None => NONE_IDX,
                };
                self.push_footer_page(stripe_start, rel, pad, &hdr, PageKind::Data, z_idx);
            }
            let chunk_zone_idx = self.zone_maps.len() as u32;
            let ndv_hint = ch.ull.as_ref().map(|u| (u.quick_ndv_estimate(), false));
            self.zone_maps
                .push(ch.chunk_zone.finish(&mut self.pool, ndv_hint)?);
            let chunk_sbbf_idx = ch.sbbf_blob.map_or(NONE_IDX, |sb| {
                let si = self.pending_sbbfs.len() as u32;
                self.pending_sbbfs.push(sb);
                si
            });
            self.col_chunks.push(StyColumnChunkDesc {
                stripe_ordinal,
                physical_col_id: ch.physical_col_id,
                chunk_byte_offset: stripe_start + ch.rel_offset,
                stored_byte_len: ch.stored_len,
                uncompressed_byte_len: ch.uncompressed_len,
                row_count: ch.row_count,
                null_count: ch.null_count,
                dict_page_idx,
                first_data_page_idx: first_dp,
                data_page_count: dp_cnt,
                chunk_zone_stat_idx: chunk_zone_idx,
                chunk_sbbf_idx,
                chunk_sketch_idx: NONE_IDX,
            });
        }
        self.stripes.push(StyStripeDesc {
            first_row_ordinal: self.total_rows,
            byte_offset_start: stripe_start,
            byte_len_total: stripe_len,
            row_count: stripe.row_count,
            chunk_start_idx,
        });
        self.total_rows = self
            .total_rows
            .checked_add(u64::from(stripe.row_count))
            .ok_or(StyError::CorruptFormat("total_rows overflow"))?;
        self.total_raw_bytes = self.total_raw_bytes.saturating_add(stripe.raw_bytes);
        self.total_stored_bytes = self.total_stored_bytes.saturating_add(stripe_len);
        Ok(())
    }

    fn begin_inner(
        &mut self,
        column_names: &[&str],
        schema: &[LogicalType],
        out: &mut dyn ByteWrite,
    ) -> Result<(), StyError> {
        self.opts.validate()?;
        if self.begun {
            return Err(StyError::InvalidArgument("StyWriter::begin called twice"));
        }
        let (mut cols, top_indices) = encode_schema_cols(column_names, schema, &mut self.pool)?;
        self.zone_maps.clear();
        self.sketches.clear();
        self.file_zones = schema.iter().map(ZoneMapAccum::new).collect();
        self.file_ulls = Vec::with_capacity(top_indices.len());
        let mut next_sk = 0u32;
        for (ci, (&col_idx, ty)) in top_indices.iter().zip(schema).enumerate() {
            cols[col_idx].col_zone_stat_idx = ci as u32;
            self.zone_maps
                .push(StyZoneMapEntry::empty(cols[col_idx].physical_type));
            let has_ull = self.opts.enable_sketches
                && !matches!(
                    ty.unwrap_dict(),
                    LogicalType::Null
                        | LogicalType::List(_)
                        | LogicalType::Struct(_)
                        | LogicalType::Variant
                );
            if has_ull {
                cols[col_idx].col_ull_sketch_idx = next_sk;
                self.file_ulls.push(Some(UllWireBuilder::new()));
                self.sketches.push((
                    StySketchEntry {
                        target_col_id: col_idx as u32,
                        target_stripe_id: NONE_IDX,
                        sketch_kind: SketchKind::UltraLogLog,
                        sketch_flags: 0,
                        sketch_param: 12,
                        blob_rel_offset: 0,
                        blob_byte_len: 0,
                        blob_crc32c_masked: 0,
                    },
                    Vec::new(),
                ));
                next_sk += 1;
            } else {
                self.file_ulls.push(None);
            }
        }
        let mut raw_schema = Vec::with_capacity(cols.len() * StyColumnDesc::STRIDE);
        for c in &cols {
            c.encode(&mut raw_schema);
        }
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
        if self.opts.enable_sketches && next_sk > 0 {
            cflags |= cap_flags::HAS_SKETCHES;
        }
        if self.pending_aux_slabs.iter().any(|(k, ..)| k == "sty.cst") {
            cflags |= cap_flags::HAS_AUX_STY_CST_SLAB;
        }
        let header = StyHeader {
            major_version: MAJOR_VERSION,
            minor_version: MINOR_VERSION,
            cap_flags: cflags,
            header_flags: if self.opts.deterministic {
                header_flags::DETERMINISTIC_BUILD
            } else {
                0
            },
            page_align_exp: self.opts.page_align_exp,
            meta_align_exp: META_ALIGN_EXP,
            endian_tag: ENDIAN_TAG_LE,
            max_cascade: MAX_CASCADE,
            writer_epoch_or_seed: self.opts.writer_epoch,
            schema_fingerprint_xxh64: xxh64(&raw_schema, 0),
        };
        self.write_all_counted(out, &header.encode())?;
        self.schema = schema.to_vec();
        self.top_col_ids = top_indices.into_iter().map(|i| i as u32).collect();
        self.schema_cols = cols;
        self.begun = true;
        Ok(())
    }

    fn finish_inner(&mut self, out: &mut dyn ByteWrite) -> Result<WriteReport, StyError> {
        if !self.begun || self.finished {
            return Err(StyError::InvalidArgument(
                "StyWriter::finish requires active writer",
            ));
        }
        self.flush_pending(out)?;
        let align = 1u64 << self.opts.page_align_exp;

        let pending_sbbfs = core::mem::take(&mut self.pending_sbbfs);
        let mut sbbf_dir = try_vec(pending_sbbfs.len())?;
        for (bytes, num_blocks, ndv_target, crc) in pending_sbbfs {
            self.write_pad(out, align)?;
            let off = self.bytes_written;
            let blen = u32::try_from(bytes.len())
                .map_err(|_| StyError::CorruptFormat("SBBF len overflow"))?;
            self.write_all_counted(out, &bytes)?;
            sbbf_dir.push(StySbbfDirEntry {
                file_offset: off,
                byte_len: blen,
                num_blocks,
                ndv_target,
                fpp_ppm: 10_000,
                hash_alg: SBBF_HASH_XXH64_SEED0,
                filter_alg: SBBF_ALG_PARQUET_256B,
                codec: 0,
                bitset_crc32c_masked: crc,
            });
        }
        let pending_aux = core::mem::take(&mut self.pending_aux_slabs);
        let mut aux_slabs = try_vec(pending_aux.len())?;
        for (key, slab_kind, slab_flags, bytes) in pending_aux {
            let key_str_id = self.pool.intern_str(&key)?;
            self.write_pad(out, align)?;
            let off = self.bytes_written;
            let crc = compute_masked_crc(&bytes);
            let blen = bytes.len() as u64;
            self.write_all_counted(out, &bytes)?;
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
            let ndv_hint = self.file_ulls[ci]
                .as_ref()
                .map(|u| (u.quick_ndv_estimate(), false));
            self.zone_maps[ci] = self.file_zones[ci].finish(&mut self.pool, ndv_hint)?;
            if let Some(ref u) = self.file_ulls[ci] {
                self.sketches[sk_cur].1 = u.encode_wire()?;
                sk_cur += 1;
            }
        }
        let (n_str, accum) = (
            self.stripes.len(),
            core::mem::take(&mut self.variant_shred_accum),
        );
        let mut variant_shred = try_vec(accum.len())?;
        for ((root_id, path), (kind, all_null, hits)) in accum {
            let pure = all_null && hits == n_str && n_str > 0;
            variant_shred.push(StyVariantShredNode {
                root_variant_col_id: root_id,
                metadata_col_id: root_id,
                residual_value_col_id: if pure { SHRED_COL_NONE } else { root_id },
                typed_value_col_id: root_id,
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
        let (uncomp_footer, _) = footer.encode()?;
        let uncomp_len = u32::try_from(uncomp_footer.len())
            .map_err(|_| StyError::CorruptFormat("footer len overflow"))?;
        let fcodec = self.opts.footer_codec();
        let stored_footer = if fcodec != BlockCodec::None {
            let mut comp = Vec::new();
            compress_block(fcodec.to_io_codec(), &uncomp_footer, &mut comp)?;
            comp
        } else {
            uncomp_footer
        };
        let stored_len = u32::try_from(stored_footer.len())
            .map_err(|_| StyError::CorruptFormat("stored footer len overflow"))?;
        let footer_crc = compute_masked_crc(&stored_footer);
        self.write_all_counted(out, &stored_footer)?;
        self.write_pad(out, 8)?;

        let file_size_bytes = self
            .bytes_written
            .checked_add(TRAILER_LEN as u64)
            .ok_or(StyError::CorruptFormat("file size overflow"))?;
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
            footer_crc32c_masked: footer_crc,
            file_size_bytes,
        };
        self.write_all_counted(out, &trailer.encode())?;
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
}

impl BatchChunkBuilder for StyChunkBuilder {
    fn push_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        done: &mut Vec<EncodedChunk>,
    ) -> Result<(), WriteError> {
        if self.accum.push(batch, &self.opts)
            && let Some(chunk) = self.finish_chunk()?
        {
            done.push(chunk);
        }
        Ok(())
    }

    fn finish_chunk(&mut self) -> Result<Option<EncodedChunk>, WriteError> {
        let Some(merged) = self
            .accum
            .take_merged(&self.schema)
            .map_err(WriteError::from)?
        else {
            return Ok(None);
        };
        let stripe = encode_stripe_from_batch(&merged, &self.top_col_ids, &self.schema, &self.opts)
            .map_err(WriteError::from)?;
        Ok(Some(EncodedChunk {
            rows: stripe.row_count as usize,
            payload: Box::new(stripe) as Box<dyn Any + Send>,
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
        column_names: &[&str],
        schema: &[LogicalType],
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        self.begin_inner(column_names, schema, out)
            .map_err(WriteError::from)
    }
    fn write_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        if !self.begun || self.finished {
            return Err(WriteError::BadOption("StyWriter::write_batch before begin"));
        }
        if batch.columns.len() != self.schema.len() {
            return Err(WriteError::BadOption("batch column count mismatch"));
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
            }) as Box<dyn BatchChunkBuilder>
        })
    }
    fn commit_chunk(
        &mut self,
        chunk: EncodedChunk,
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        if !self.begun || self.finished {
            return Err(WriteError::BadOption(
                "StyWriter::commit_chunk before begin",
            ));
        }
        self.flush_pending(out).map_err(WriteError::from)?;
        let stripe = chunk
            .payload
            .downcast::<EncodedStripe>()
            .map_err(|_| WriteError::BadOption("invalid StyWriter chunk payload"))?;
        self.commit_encoded_stripe(*stripe, out)
            .map_err(WriteError::from)
    }
}

/// Writes `batches` into a complete `.sty` byte buffer using deterministic bounded parallel waves
/// over `exec` (byte-identical output independent of worker count).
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

    let (mut stripe_batches, mut accum) = (Vec::new(), StripeAccum::default());
    for b in batches {
        if cancel.is_cancelled() {
            return Err(StyError::Cancelled);
        }
        if b.columns.len() != schema.len() {
            return Err(StyError::InvalidArgument("batch column count mismatch"));
        }
        if accum.push(b, &opts)
            && let Some(m) = accum.take_merged(schema)?
        {
            stripe_batches.push(m);
        }
    }
    if let Some(m) = accum.take_merged(schema)? {
        stripe_batches.push(m);
    }

    let workers = exec.parallelism().clamp(1, 16);
    if workers <= 1 || stripe_batches.len() <= 1 {
        for sb in &stripe_batches {
            if cancel.is_cancelled() {
                return Err(StyError::Cancelled);
            }
            let enc = encode_stripe_from_batch(sb, &writer.top_col_ids, schema, &opts)?;
            writer.commit_encoded_stripe(enc, &mut out)?;
        }
    } else {
        let top_ids = writer.top_col_ids.clone();
        for wave in stripe_batches.chunks(workers) {
            if cancel.is_cancelled() {
                return Err(StyError::Cancelled);
            }
            let slots: Vec<SyncLock<Option<Result<EncodedStripe, StyError>>>> =
                wave.iter().map(|_| SyncLock::new(None)).collect();
            let (next, stopped) = (AtomicUsize::new(0), AtomicBool::new(false));
            exec.run_parallel(wave.len(), &|_, _| loop {
                if stopped.load(Ordering::Acquire) || cancel.is_cancelled() {
                    stopped.store(true, Ordering::Release);
                    break;
                }
                let idx = next.fetch_add(1, Ordering::Relaxed);
                if idx >= wave.len() {
                    break;
                }
                let res = encode_stripe_from_batch(&wave[idx], &top_ids, schema, &opts);
                if res.is_err() {
                    stopped.store(true, Ordering::Release);
                }
                slots[idx].with(|s| *s = Some(res));
            });
            if cancel.is_cancelled() {
                return Err(StyError::Cancelled);
            }
            for slot in slots {
                let enc = slot.into_inner().ok_or(StyError::Cancelled)??;
                writer.commit_encoded_stripe(enc, &mut out)?;
            }
        }
    }
    let _ = writer.finish_inner(&mut out)?;
    Ok(out)
}

// ============================================================================
// Bounded Zero-Panic Reader (`StyReader`) & `StyFileSource` (`MorselSource`)
// ============================================================================

/// Bounded zero-panic `.sty` (`STYF v1.0`) container reader over [`ReadAt`].
#[derive(Clone)]
pub struct StyReader {
    reader: Arc<dyn ReadAt>,
    meta: Arc<StyFileMeta>,
    max_page_bytes: usize,
}

impl StyReader {
    /// Opens and fully audits a `.sty` container (header, trailer, footer, intervals, CRCs).
    pub fn open(reader: Arc<dyn ReadAt>, opts: &StyReadOptions) -> Result<Self, StyError> {
        let file_len = reader.len();
        if file_len < MIN_FILE_SIZE {
            return Err(StyError::CorruptFormat(
                "file smaller than 320-byte minimum",
            ));
        }
        let mut hdr_buf = [0u8; HEADER_LEN];
        reader.read_exact_at(0, &mut hdr_buf)?;
        let header = StyHeader::decode(&hdr_buf)?;

        let tail_len = (file_len as usize).clamp(TRAILER_LEN, TAIL_PREFETCH_BYTES);
        let tail_off = file_len - (tail_len as u64);
        let mut tail_buf = try_alloc_zeroed(tail_len)?;
        reader.read_exact_at(tail_off, &mut tail_buf)?;
        let trailer =
            StyTrailer::decode(&tail_buf[tail_len - TRAILER_LEN..], opts.max_footer_bytes)?;
        if trailer.file_size_bytes != file_len {
            return Err(StyError::CorruptFormat("trailer file_size_bytes mismatch"));
        }

        let stored_len = wire_len_to_usize(u64::from(trailer.footer_stored_len))?;
        let uncomp_len = wire_len_to_usize(u64::from(trailer.footer_uncompressed_len))?;
        let fcap = opts.max_footer_bytes.min(MAX_FOOTER_UNCOMPRESSED_BYTES);
        check_decompression_budget(stored_len, uncomp_len, fcap, "sty footer")?;

        let owned_footer;
        let stored_slice: &[u8] = if trailer.footer_offset >= tail_off {
            let rel = wire_len_to_usize(trailer.footer_offset - tail_off)?;
            tail_buf
                .get(
                    rel..rel
                        .checked_add(stored_len)
                        .ok_or(StyError::AddressSpaceOverflow)?,
                )
                .ok_or(StyError::CorruptFormat("footer slice OOB"))?
        } else {
            let mut fbuf = try_alloc_zeroed(stored_len)?;
            reader.read_exact_at(trailer.footer_offset, &mut fbuf)?;
            owned_footer = fbuf;
            &owned_footer
        };
        verify_masked_crc(stored_slice, trailer.footer_crc32c_masked, "STFD footer")?;

        let (mut decomp, mut uncomp_buf) = (BlockDecompressor::new(), Vec::new());
        let footer_bytes: &[u8] = if trailer.footer_codec == BlockCodec::None {
            stored_slice
        } else {
            decomp.decompress_block(
                trailer.footer_codec.to_io_codec(),
                stored_slice,
                uncomp_len,
                &mut uncomp_buf,
                fcap,
            )?;
            &uncomp_buf
        };
        let footer = StyFooter::decode(footer_bytes)?;
        let schema = footer.validate_layout(&header, &trailer, file_len)?;
        Ok(Self {
            reader,
            meta: Arc::new(StyFileMeta {
                header,
                trailer,
                footer,
                schema,
            }),
            max_page_bytes: opts.max_page_bytes.min(MAX_PAGE_UNCOMPRESSED_BYTES),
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

    fn read_checked_blob(
        &self,
        off: u64,
        len: u64,
        crc: u32,
        ctx: &'static str,
    ) -> Result<Vec<u8>, StyError> {
        let n = wire_len_to_usize(len)?;
        let mut buf = try_alloc_zeroed(n)?;
        if n > 0 {
            self.reader.read_exact_at(off, &mut buf)?;
        }
        verify_masked_crc(&buf, crc, ctx)?;
        Ok(buf)
    }

    /// Reads and CRC-verifies an out-of-line auxiliary slab by key (such as `"sty.cst"`).
    pub fn read_aux_slab(&self, key: &str) -> Result<Option<Vec<u8>>, StyError> {
        let Some(a) = self
            .meta
            .footer
            .aux_slabs
            .iter()
            .find(|a| self.meta.footer.string_pool.get_str(a.key_str_id).ok() == Some(key))
        else {
            return Ok(None);
        };
        Ok(Some(self.read_checked_blob(
            a.file_offset,
            a.stored_byte_len,
            a.slab_crc32c_masked,
            "aux slab",
        )?))
    }

    /// Reads, verifies, and decodes the ancillary `"sty.cst"` [`crate::model::cst::CstTree`].
    #[cfg(feature = "cst")]
    pub fn read_cst_tree(&self) -> Result<Option<crate::model::cst::CstTree>, StyError> {
        self.read_aux_slab("sty.cst")?
            .map(|b| Ok(cst_slab::decode_ancillary_cst_tree(&b)?))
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
        let &root_id = self
            .meta
            .schema
            .top_col_ids
            .get(col_idx)
            .ok_or(StyError::InvalidArgument("col_idx out of bounds"))?;
        let stripe = f
            .stripes
            .get(stripe_idx)
            .ok_or(StyError::InvalidArgument("stripe_idx out of bounds"))?;
        let joined = field_path.join(".");
        let Some(node) = f.variant_shred.iter().find(|n| {
            n.root_variant_col_id == root_id
                && f.string_pool.get_str(n.field_path_str_id).ok() == Some(joined.as_str())
        }) else {
            return Ok(true);
        };
        if !node.is_residual_all_null() {
            return Ok(true);
        }
        let ch = &f.col_chunks[(stripe.chunk_start_idx as usize) + col_idx];
        let ps = ch.first_data_page_idx as usize;
        let (mut decomp, mut buf) = (BlockDecompressor::new(), Vec::new());
        for pd in &f.pages[ps..ps + ch.data_page_count as usize] {
            let (hdr, plen) = read_page_frame_raw(
                &self.reader,
                pd,
                self.meta.header.max_cascade,
                self.max_page_bytes,
                &mut buf,
            )?;
            let pay = &buf[PAGE_HEADER_LEN..PAGE_HEADER_LEN + plen];
            let Some(sh) =
                decode_shredded_variant_page(&hdr, pay, &mut decomp, self.max_page_bytes, true)?
            else {
                return Ok(true);
            };
            if variant_shred_may_match(node, &sh, field_path, pred) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Creates a [`StyFileSource`] streaming projected batches with pruning and late
    /// materialization.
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
        let src = StyFileSource::with_meta(Arc::clone(&self.reader), Arc::clone(&self.meta), opts)?;
        drain_sty_source(&src, exec, cancel)
    }

    /// Validates all SBBF bitsets, auxiliary slabs, and every page frame across every stripe.
    pub fn validate(&self, exec: &dyn Executor, cancel: &dyn CancelToken) -> Result<(), StyError> {
        for sb in &self.meta.footer.sbbf_dir {
            if cancel.is_cancelled() {
                return Err(StyError::Cancelled);
            }
            let buf = self.read_checked_blob(
                sb.file_offset,
                u64::from(sb.byte_len),
                sb.bitset_crc32c_masked,
                "SBBF bitset",
            )?;
            let _ = StySbbfFilter::decode(&buf, sb)?;
        }
        for a in &self.meta.footer.aux_slabs {
            if cancel.is_cancelled() {
                return Err(StyError::Cancelled);
            }
            let blob = self.read_checked_blob(
                a.file_offset,
                a.stored_byte_len,
                a.slab_crc32c_masked,
                "aux slab",
            )?;
            let is_cst = a.slab_kind == PageKind::CstSlab as u16
                || self.meta.footer.string_pool.get_str(a.key_str_id).ok() == Some("sty.cst");
            if is_cst {
                #[cfg(feature = "cst")]
                {
                    let _ = cst_slab::decode_cst_slab(&blob)?;
                }
                #[cfg(not(feature = "cst"))]
                {
                    let chdr = cst_slab::CstSlabHeader::parse_and_verify(&blob)?;
                    let pay = blob
                        .get(cst_slab::CST_SLAB_HEADER_LEN..)
                        .ok_or(StyError::CorruptFormat("truncated CST slab payload"))?;
                    verify_masked_crc(pay, chdr.payload_crc32c_masked, "CST slab payload")?;
                }
            }
        }
        let _ = self.read_all_batches(
            StyReadOptions {
                max_page_bytes: self.max_page_bytes,
                verify_crc: true,
                ..Default::default()
            },
            exec,
            cancel,
        )?;
        Ok(())
    }
}

/// Opaque morsel unit representing one surviving `.sty` stripe.
#[doc(hidden)]
pub struct StyMorsel {
    stripe_idx: usize,
    row_cursor: usize,
    stripe_rows: usize,
    sub_batch: u32,
    loaded_cols: Vec<Option<ColumnVector<'static>>>,
    page_cache_loaded: bool,
}

/// Reusable worker-local scratch state for [`StyFileSource`].
#[doc(hidden)]
pub struct StyWorkerState {
    decompressor: BlockDecompressor,
    io_buf: Vec<u8>,
    sel_scratch: Vec<u32>,
    dyn_gen: u64,
    dyn_pred: Option<Arc<ColumnPredicate>>,
    dyn_filters: Option<Arc<[Arc<DynamicFilter>]>>,
    dyn_always_false: bool,
    dyn_gates: Vec<SelectivityGate>,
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
        let n_cols = meta.column_count();
        let projection: Vec<usize> = match opts.projection {
            Some(p) => {
                if p.iter().any(|&c| c >= n_cols) {
                    return Err(StyError::InvalidArgument("projection index out of bounds"));
                }
                p
            }
            None => (0..n_cols).collect(),
        };
        if opts.predicates.iter().any(|p| p.col >= projection.len()) {
            return Err(StyError::InvalidArgument(
                "predicate column index out of bounds",
            ));
        }
        let projected_types = projection
            .iter()
            .map(|&c| meta.schema.types[c].clone())
            .collect();
        let mut pred_proj_cols: Vec<usize> = opts.predicates.iter().map(|p| p.col).collect();
        pred_proj_cols.sort_unstable();
        pred_proj_cols.dedup();

        let mut surviving_stripes = Vec::new();
        for s_idx in 0..meta.footer.stripes.len() {
            if stripe_may_match(&reader, &meta, s_idx, &projection, &opts.predicates)? {
                surviving_stripes.push(s_idx);
            }
        }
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

    /// Reads, verifies, and decodes the ancillary `"sty.cst"` [`crate::model::cst::CstTree`].
    #[cfg(feature = "cst")]
    pub fn read_cst_tree(&self) -> Result<Option<crate::model::cst::CstTree>, StyError> {
        let reader = StyReader {
            reader: Arc::clone(&self.reader),
            meta: Arc::clone(&self.meta),
            max_page_bytes: self.max_page_bytes,
        };
        reader.read_cst_tree()
    }

    fn read_column_chunk(
        &self,
        stripe_idx: usize,
        top_col_idx: usize,
        state: &mut StyWorkerState,
    ) -> Result<ColumnVector<'static>, StyError> {
        let stripe = &self.meta.footer.stripes[stripe_idx];
        let chunk = &self.meta.footer.col_chunks[(stripe.chunk_start_idx as usize) + top_col_idx];
        let (ty, max_c) = (
            &self.meta.schema.types[top_col_idx],
            self.meta.header.max_cascade,
        );

        let dict_arc = if chunk.dict_page_idx != NONE_IDX {
            let dp = &self.meta.footer.pages[chunk.dict_page_idx as usize];
            let (hdr, plen) =
                self.read_page_frame_into(dp, stripe_idx, chunk.physical_col_id, max_c, state)?;
            Some(decode_dict_page(
                &hdr,
                &state.io_buf[PAGE_HEADER_LEN..PAGE_HEADER_LEN + plen],
                ty,
                &mut state.decompressor,
                self.budget.as_ref(),
                self.max_page_bytes,
            )?)
        } else {
            None
        };
        let (p_s, p_n) = (
            chunk.first_data_page_idx as usize,
            chunk.data_page_count as usize,
        );
        if p_n == 0 {
            return Ok(ColumnVector::new_empty(ty.clone(), 0));
        }
        let mut decoded = try_vec(p_n)?;
        for pi in p_s..p_s + p_n {
            let pdesc = &self.meta.footer.pages[pi];
            let (hdr, plen) =
                self.read_page_frame_into(pdesc, stripe_idx, chunk.physical_col_id, max_c, state)?;
            decoded.push(decode_data_page(
                &hdr,
                &state.io_buf[PAGE_HEADER_LEN..PAGE_HEADER_LEN + plen],
                ty,
                dict_arc.as_ref(),
                &mut state.decompressor,
                self.budget.as_ref(),
                self.max_page_bytes,
                self.verify_crc,
            )?);
        }
        if decoded.len() == 1 {
            Ok(decoded.pop().unwrap())
        } else {
            concat_column_vectors(&decoded.iter().collect::<Vec<_>>(), ty)
        }
    }

    fn read_page_frame_into(
        &self,
        pdesc: &FooterPageDesc,
        expected_stripe: usize,
        expected_phys_col: u32,
        max_cascade: u8,
        state: &mut StyWorkerState,
    ) -> Result<(StyPageFrameHeader, usize), StyError> {
        let (hdr, pay_len) = read_page_frame_raw(
            &self.reader,
            pdesc,
            max_cascade,
            self.max_page_bytes,
            &mut state.io_buf,
        )?;
        if hdr.stripe_ordinal as usize != expected_stripe
            || hdr.physical_col_id != expected_phys_col
            || hdr.stored_payload_len != pdesc.stored_payload_len
            || hdr.row_count != pdesc.row_count
        {
            return Err(StyError::CorruptFormat("page header mismatches footer"));
        }
        Ok((hdr, pay_len))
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
        if morsel.row_cursor >= morsel.stripe_rows {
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
            morsel.row_cursor = morsel.stripe_rows;
            return Ok(false);
        }
        if self.projection.is_empty() {
            let take = (morsel.stripe_rows - morsel.row_cursor).min(BATCH_SIZE);
            morsel.row_cursor += take;
            let seq = ((morsel.stripe_idx as u64) << 24) | u64::from(morsel.sub_batch);
            morsel.sub_batch += 1;
            *out = VectorBatch::dense(Vec::new(), take, seq);
            return Ok(true);
        }
        if !morsel.page_cache_loaded {
            morsel.loaded_cols = vec![None; self.projection.len()];
            for &pc in &self.pred_proj_cols {
                if cancel.is_cancelled() {
                    return Err(StyError::Cancelled);
                }
                morsel.loaded_cols[pc] =
                    Some(self.read_column_chunk(morsel.stripe_idx, self.projection[pc], state)?);
            }
            if !self.predicates.is_empty() {
                let mut surv: Option<Vec<u32>> = None;
                for pred in &self.predicates {
                    if let Some(ref col) = morsel.loaded_cols[pred.col] {
                        eval_column_predicate(
                            col,
                            &pred.op,
                            surv.as_deref(),
                            morsel.stripe_rows,
                            &mut state.sel_scratch,
                        );
                        if state.sel_scratch.is_empty() {
                            morsel.row_cursor = morsel.stripe_rows;
                            morsel.page_cache_loaded = true;
                            return Ok(false);
                        }
                        surv = Some(core::mem::take(&mut state.sel_scratch));
                    }
                }
            }
            for p_idx in 0..self.projection.len() {
                if morsel.loaded_cols[p_idx].is_some() {
                    continue;
                }
                if cancel.is_cancelled() {
                    return Err(StyError::Cancelled);
                }
                morsel.loaded_cols[p_idx] = Some(self.read_column_chunk(
                    morsel.stripe_idx,
                    self.projection[p_idx],
                    state,
                )?);
            }
            morsel.page_cache_loaded = true;
        }
        while morsel.row_cursor < morsel.stripe_rows {
            if cancel.is_cancelled() {
                return Err(StyError::Cancelled);
            }
            let (start, end) = (
                morsel.row_cursor,
                (morsel.row_cursor + BATCH_SIZE).min(morsel.stripe_rows),
            );
            morsel.row_cursor = end;
            let sel: Vec<u32> = (start as u32..end as u32).collect();
            let cols = morsel
                .loaded_cols
                .iter()
                .map(|c| {
                    let mut v = c.as_ref().unwrap().clone();
                    if start != 0 || end != morsel.stripe_rows {
                        v.compact_by_sel(&sel);
                    }
                    v
                })
                .collect();
            let seq = ((morsel.stripe_idx as u64) << 24) | u64::from(morsel.sub_batch);
            morsel.sub_batch += 1;
            let mut batch = VectorBatch::dense(cols, end - start, seq);
            for pred in &self.predicates {
                if let Some(col) = batch.columns.get(pred.col) {
                    eval_column_predicate(
                        col,
                        &pred.op,
                        batch.sel.as_deref(),
                        batch.raw_len,
                        &mut state.sel_scratch,
                    );
                    batch.apply_selection(core::mem::take(&mut state.sel_scratch));
                    if batch.is_empty() {
                        break;
                    }
                }
            }
            if !batch.is_empty() {
                if let Some(ref filters) = state.dyn_filters {
                    apply_dynamic_filters_to_batch(
                        filters,
                        &mut batch,
                        &mut state.sel_scratch,
                        &mut state.dyn_gates,
                    );
                } else if let Some(ref dp) = state.dyn_pred {
                    dp.apply_to_batch(&mut batch, &mut state.sel_scratch);
                }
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
        let &stripe_idx = self
            .surviving_stripes
            .get(self.next_morsel.fetch_add(1, Ordering::Relaxed))?;
        Some(StyMorsel {
            stripe_idx,
            row_cursor: 0,
            stripe_rows: self.meta.footer.stripes[stripe_idx].row_count as usize,
            sub_batch: 0,
            loaded_cols: Vec::new(),
            page_cache_loaded: false,
        })
    }
    #[inline]
    fn new_worker_state(&self) -> Self::WorkerState {
        StyWorkerState {
            decompressor: BlockDecompressor::new(),
            io_buf: Vec::new(),
            sel_scratch: Vec::new(),
            dyn_gen: 0,
            dyn_pred: None,
            dyn_filters: None,
            dyn_always_false: false,
            dyn_gates: Vec::new(),
        }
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

fn read_page_frame_raw(
    reader: &Arc<dyn ReadAt>,
    pdesc: &FooterPageDesc,
    max_cascade: u8,
    max_page_bytes: usize,
    buf: &mut Vec<u8>,
) -> Result<(StyPageFrameHeader, usize), StyError> {
    let pay_len = wire_len_to_usize(u64::from(pdesc.stored_payload_len))?;
    let frame_read = PAGE_HEADER_LEN
        .checked_add(pay_len)
        .ok_or(StyError::AddressSpaceOverflow)?;
    if buf.len() < frame_read {
        buf.clear();
        try_reserve_bytes(buf, frame_read)?;
        buf.resize(frame_read, 0);
    }
    reader.read_exact_at(pdesc.frame_offset, &mut buf[..frame_read])?;
    let hdr = StyPageFrameHeader::decode(&buf[..PAGE_HEADER_LEN], max_cascade, max_page_bytes)?;
    Ok((hdr, pay_len))
}

fn stripe_may_match(
    reader: &Arc<dyn ReadAt>,
    meta: &StyFileMeta,
    stripe_idx: usize,
    projection: &[usize],
    predicates: &[ScanPredicate],
) -> Result<bool, StyError> {
    let stripe = &meta.footer.stripes[stripe_idx];
    for pred in predicates {
        let Some(&top_col) = projection.get(pred.col) else {
            continue;
        };
        let chunk = &meta.footer.col_chunks[(stripe.chunk_start_idx as usize) + top_col];
        let ty = &meta.schema.types[top_col];
        if chunk.chunk_zone_stat_idx != NONE_IDX
            && !zone_map_may_match(
                &meta.footer.zone_maps[chunk.chunk_zone_stat_idx as usize],
                ty,
                &meta.footer.string_pool,
                pred,
            )
        {
            return Ok(false);
        }
        if chunk.chunk_sbbf_idx != NONE_IDX && op_uses_sbbf(&pred.op) {
            let sb = &meta.footer.sbbf_dir[chunk.chunk_sbbf_idx as usize];
            let mut raw = try_alloc_zeroed(wire_len_to_usize(u64::from(sb.byte_len))?)?;
            reader.read_exact_at(sb.file_offset, &mut raw)?;
            if !sbbf_may_match(&StySbbfFilter::decode(&raw, sb)?, ty, pred) {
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
// Top-Level Helpers (`read_sty_batches`, `validate_sty`) & Concatenation
// ============================================================================

fn drain_sty_source(
    source: &StyFileSource,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<OwnedBatch>, StyError> {
    if cancel.is_cancelled() {
        return Err(StyError::Cancelled);
    }
    let n = source.surviving_stripe_count();
    if n == 0 {
        return Ok(Vec::new());
    }
    let (collected, first_err, stop) = (
        SyncLock::new(Vec::<OwnedBatch>::new()),
        SyncLock::new(None::<(usize, StyError)>),
        AtomicUsize::new(usize::MAX),
    );
    exec.run_parallel(exec.parallelism().min(n).max(1), &|_, _| {
        let (mut state, mut local) = (source.new_worker_state(), Vec::new());
        let mut scratch = VectorBatch::new_with_schema(source.schema(), BATCH_SIZE);
        while let Some(mut morsel) = source.claim_morsel() {
            let s_idx = morsel.stripe_idx;
            while s_idx < stop.load(Ordering::Acquire) {
                match source.next_batch_inner(&mut morsel, &mut state, &mut scratch, cancel) {
                    Ok(true) => {
                        let next = VectorBatch::new_with_schema(source.schema(), BATCH_SIZE);
                        local.push(core::mem::replace(&mut scratch, next));
                    }
                    Ok(false) => break,
                    Err(e) => {
                        stop.fetch_min(s_idx, Ordering::AcqRel);
                        first_err.with(|slot| {
                            if !matches!(slot, Some((p, _)) if *p <= s_idx) {
                                *slot = Some((s_idx, e));
                            }
                        });
                        return;
                    }
                }
            }
            if s_idx >= stop.load(Ordering::Acquire) {
                break;
            }
        }
        if !local.is_empty() {
            collected.with(|all| all.extend(local));
        }
    });
    if let Some((_, err)) = first_err.into_inner() {
        return Err(err);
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
    let batches = r.read_all_batches(opts, exec, cancel)?;
    Ok((meta, batches))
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

fn compact_and_own(batch: &VectorBatch<'_>) -> OwnedBatch {
    let mut b = batch.clone();
    if b.sel.is_some() {
        b.compact();
    }
    b.into_owned()
}

fn estimate_batch_bytes(batch: &OwnedBatch) -> usize {
    batch
        .columns
        .iter()
        .fold(batch.raw_len.saturating_mul(8), |acc, c| {
            acc.saturating_add(match &c.data {
                ColumnData::FlatBool(v) => v.len(),
                ColumnData::FlatI32(v) => v.len() * 4,
                ColumnData::FlatI64(v) => v.len() * 8,
                ColumnData::FlatU64(v) => v.len() * 8,
                ColumnData::FlatI128(v) => v.len() * 16,
                ColumnData::FlatF64(v) => v.len() * 8,
                ColumnData::StringView { views, buffers } => {
                    views.len() * 16 + buffers.iter().map(BufferBacking::len).sum::<usize>()
                }
                ColumnData::Dictionary { keys, .. } => keys.estimated_bytes(),
                ColumnData::Constant { .. } => 16,
                ColumnData::Variant(vc) => {
                    vc.values.len() * 16 + vc.buffers.iter().map(BufferBacking::len).sum::<usize>()
                }
                ColumnData::List { offsets, .. } => offsets.len() * 8,
                ColumnData::Struct { len, fields } => len.saturating_mul(fields.len().max(1) * 8),
            })
        })
}

fn concat_owned_batches(
    batches: &[OwnedBatch],
    schema: &[LogicalType],
) -> Result<OwnedBatch, StyError> {
    if batches.len() == 1 {
        return Ok(batches[0].clone());
    }
    let total_rows = batches
        .iter()
        .try_fold(0usize, |a, b| a.checked_add(b.raw_len))
        .ok_or(StyError::AddressSpaceOverflow)?;
    let mut cols = Vec::with_capacity(schema.len());
    for (ci, ty) in schema.iter().enumerate() {
        let refs: Vec<&ColumnVector<'static>> = batches.iter().map(|b| &b.columns[ci]).collect();
        cols.push(concat_column_vectors(&refs, ty)?);
    }
    Ok(VectorBatch::dense(cols, total_rows, 0))
}

fn reduce_merge(cols: &[ColumnVector<'static>]) -> ColumnVector<'static> {
    if cols.len() == 1 {
        return cols[0].clone();
    }
    let mid = cols.len() / 2;
    let left = reduce_merge(&cols[..mid]);
    let right = reduce_merge(&cols[mid..]);
    merge_and_promote(&left, &right, NumericDriftMode::Sql3vl)
}

fn concat_column_vectors(
    cols: &[&ColumnVector<'static>],
    ty: &LogicalType,
) -> Result<ColumnVector<'static>, StyError> {
    if cols.is_empty() {
        return Ok(ColumnVector::new_empty(ty.clone(), 0));
    }
    if cols.len() == 1 {
        return Ok(cols[0].clone());
    }
    match ty.unwrap_dict() {
        LogicalType::List(elem_ty) => {
            let total = cols
                .iter()
                .try_fold(0usize, |a, c| a.checked_add(c.len()))
                .ok_or(StyError::AddressSpaceOverflow)?;
            let (mut offsets, mut child_cols, mut cur) =
                (Vec::with_capacity(total + 1), Vec::new(), 0u32);
            offsets.push(0);
            for c in cols {
                if let ColumnData::List {
                    offsets: co,
                    values,
                } = &c.data
                {
                    for w in co.windows(2) {
                        cur = cur.saturating_add(w[1] - w[0]);
                        offsets.push(cur);
                    }
                    if !values.is_empty() {
                        child_cols.push(values.as_ref());
                    }
                } else {
                    offsets.resize(offsets.len() + c.len(), cur);
                }
            }
            let mut merged = ColumnVector::new(
                ty.clone(),
                ColumnData::List {
                    offsets,
                    values: Box::new(concat_column_vectors(&child_cols, elem_ty)?),
                },
            );
            copy_merged_bitmaps(cols, &mut merged);
            Ok(merged)
        }
        LogicalType::Struct(schema_fields) => {
            let total = cols
                .iter()
                .try_fold(0usize, |a, c| a.checked_add(c.len()))
                .ok_or(StyError::AddressSpaceOverflow)?;
            let mut fields = Vec::with_capacity(schema_fields.len());
            for (fi, (fname, fty)) in schema_fields.iter().enumerate() {
                let owned: Vec<ColumnVector<'static>> = cols
                    .iter()
                    .map(|c| match &c.data {
                        ColumnData::Struct { fields: fs, .. } if fi < fs.len() => fs[fi].1.clone(),
                        _ => ColumnVector::new_empty(fty.clone(), c.len()),
                    })
                    .collect();
                let refs: Vec<&ColumnVector<'static>> = owned.iter().collect();
                fields.push((fname.clone(), concat_column_vectors(&refs, fty)?));
            }
            let mut merged =
                ColumnVector::new(ty.clone(), ColumnData::Struct { fields, len: total });
            copy_merged_bitmaps(cols, &mut merged);
            Ok(merged)
        }
        _ => {
            let mixed_dict = cols
                .iter()
                .any(|c| matches!(c.data, ColumnData::Dictionary { .. }))
                && cols
                    .iter()
                    .any(|c| !matches!(c.data, ColumnData::Dictionary { .. }));
            let owned: Vec<ColumnVector<'static>> = cols
                .iter()
                .map(|c| {
                    if mixed_dict && matches!(c.data, ColumnData::Dictionary { .. }) {
                        flatten_dict_slice(c, 0, c.len())
                    } else {
                        Ok((*c).clone())
                    }
                })
                .collect::<Result<_, _>>()?;
            Ok(reduce_merge(&owned))
        }
    }
}

fn copy_merged_bitmaps(cols: &[&ColumnVector<'static>], dst: &mut ColumnVector<'static>) {
    let total = dst.len();
    let val = cols.iter().any(|c| !c.is_fast_all_valid()).then(|| {
        let mut bm = crate::model::columnar::ValidityBitmap::with_capacity(total);
        for c in cols {
            for r in 0..c.len() {
                bm.push(c.is_valid(r));
            }
        }
        bm
    });
    let abs = cols.iter().any(|c| c.has_absent()).then(|| {
        let mut bm = crate::model::columnar::ValidityBitmap::with_capacity(total);
        for c in cols {
            for r in 0..c.len() {
                bm.push(c.is_absent(r));
            }
        }
        Box::new(bm)
    });
    dst.set_validity_and_absent(val, abs);
}
