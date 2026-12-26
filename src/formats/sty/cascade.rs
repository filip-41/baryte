//! Two-stage `.sty` encoding cascade planner and zero-panic decoder (`MAX_CASCADE = 2`,
//! `#![forbid(unsafe_code)]`, `no_std + alloc`).

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::io::compress::{BlockDecompressor, compress_block};
use crate::model::columnar::encoding::{bit_width, bit_width_u32, pack32_u32, pack32_u64};
use crate::model::columnar::hash::hash_bytes;
use crate::model::columnar::{
    BudgetAccount, BufferBacking, BufferBackingList, ColumnData, ColumnVector, DictKeys,
    LogicalType, MAX_VARIANT_DEPTH, ScalarValue, StringView, VARIANT_EMPTY_METADATA,
    ValidityBitmap, VariantColumn, VariantMeta, VariantMetadata, VariantRef,
};

use super::StyError;
use super::alp;
use super::footer::PhysicalType;
use super::variant_shred::{
    self, ResidualColumn, ShredConfig, ShredKind, ShredPrimType, ShredSchema, ShredTypedData,
    ShreddedNode, ShreddedVariant, TypedPrimBuf, TypedPrimValues, VarBytesBuf,
};
use super::wire::{
    BlockCodec, LeCursor, MAX_PAGE_UNCOMPRESSED_BYTES, PAGE_HEADER_LEN, PageKind, Stage0Codec,
    StyPageFrameHeader, align_up_usize, check_all_zero, checked_subslice, compute_cascade_depth,
    compute_masked_crc, decode_le_vec, decode_varbytes_table, decompress_checked,
    encode_varbytes_table, pack_u32_groups, pad_to_align, page_flags, push_le, read_u32_le,
    time_unit_from_u8, try_alloc_vec, try_alloc_zeroed, try_bitmap_filled, try_reserve_bytes,
    try_vec, unpack_u32_groups, unpack_u64_groups, verify_masked_crc, wire_len_to_usize,
};

const MAX_DICT_CARDINALITY: usize = 1_048_576;
const MAX_CONTAINER_DEPTH: usize = 64;
const SHRED_MAGIC: [u8; 4] = *b"SVS1";
const MAX_SHRED_OBJECT_FIELDS: usize = 4_096;
const DICT_HASH_SEED: u64 = 0x5354_5944_4943_5431;

#[derive(Default)]
pub(crate) struct EncodeScratch {
    pub(crate) logical: Vec<u8>,
    pub(crate) comp: Vec<u8>,
    pub(crate) alp_buf: Vec<u8>,
    pub(crate) dict_slots: Vec<u32>,
    pub(crate) dict_codes: Vec<u32>,
}

#[derive(Debug, Clone)]
pub(crate) struct ShredPathInfo {
    pub(crate) path: String,
    pub(crate) kind: ShredKind,
    pub(crate) residual_all_null: bool,
}

pub(crate) type EncodedPageFrame = (u64, u32, StyPageFrameHeader);

pub(crate) struct EncodedChunkInto<'a> {
    pub(crate) dict_page: Option<EncodedPageFrame>,
    pub(crate) data_pages: Vec<EncodedPageFrame>,
    pub(crate) variant_shred_paths: Vec<ShredPathInfo>,
    pub(crate) dict_vals: Option<Vec<&'a [u8]>>,
    pub(crate) dense_step1: bool,
}

/// Escapes `\` and `.` in a VARIANT shred path segment so literal keys like `"a.b"` never collide
/// with nested paths `["a", "b"]` (P2-1).
pub(crate) fn append_shred_segment(prefix: &str, seg: &str) -> String {
    let mut out = String::with_capacity(prefix.len() + seg.len() + 2);
    if !prefix.is_empty() {
        out.push_str(prefix);
        out.push('.');
    }
    for ch in seg.chars() {
        if ch == '\\' || ch == '.' {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

pub(crate) fn encode_shred_path(segments: &[&str]) -> String {
    segments
        .iter()
        .fold(String::new(), |acc, &s| append_shred_segment(&acc, s))
}

struct BudgetGuard<'a>(Option<&'a Arc<dyn BudgetAccount>>, usize);

impl<'a> BudgetGuard<'a> {
    fn reserve(b: Option<&'a Arc<dyn BudgetAccount>>, n: usize) -> Result<Self, StyError> {
        if n > 0
            && let Some(acc) = b
            && !acc.try_reserve(n)
        {
            return Err(StyError::OutOfMemory);
        }
        Ok(Self(b, if b.is_some() { n } else { 0 }))
    }
}
impl Drop for BudgetGuard<'_> {
    fn drop(&mut self) {
        if self.1 > 0
            && let Some(acc) = self.0
        {
            acc.release(self.1);
        }
    }
}

fn encode_bitmap_words(bm: &ValidityBitmap, out: &mut Vec<u8>) -> Result<u32, StyError> {
    let nw = bm.len().div_ceil(64);
    let bytes = nw.checked_mul(8).ok_or(StyError::AddressSpaceOverflow)?;
    try_reserve_bytes(out, bytes)?;
    bm.words()[..nw].iter().for_each(|&w| push_le!(out, w));
    u32::try_from(bytes).map_err(|_| StyError::CorruptFormat("bitmap len"))
}

fn encode_bitmap_fn(
    n: usize,
    mut bit: impl FnMut(usize) -> bool,
    out: &mut Vec<u8>,
) -> Result<u32, StyError> {
    let aligned = align_up_usize(n.div_ceil(8), 8)?;
    let start = out.len();
    try_reserve_bytes(out, aligned)?;
    out.resize(start + aligned, 0);
    for i in 0..n {
        if bit(i) {
            out[start + (i >> 3)] |= 1u8 << (i & 7);
        }
    }
    u32::try_from(aligned).map_err(|_| StyError::CorruptFormat("bitmap len"))
}

fn decode_bitmap_strict(
    src: &[u8],
    n: usize,
    exp_ones: Option<usize>,
    ctx: &'static str,
) -> Result<ValidityBitmap, StyError> {
    if src.len() != align_up_usize(n.div_ceil(8), 8)? {
        return Err(StyError::CorruptFormat(ctx));
    }
    let used = n.div_ceil(8);
    if !n.is_multiple_of(8) && used > 0 && (src[used - 1] & !((1u8 << (n & 7)) - 1)) != 0 {
        return Err(StyError::CorruptFormat("bitmap pad bits"));
    }
    check_all_zero(&src[used..], "bitmap pad bytes")?;
    let nw = n.div_ceil(64);
    let (mut words, mut ones) = (try_vec(nw)?, 0usize);
    for &c in src.as_chunks::<8>().0.iter().take(nw) {
        let w = u64::from_le_bytes(c);
        ones += w.count_ones() as usize;
        words.push(w);
    }
    if exp_ones.is_some_and(|e| ones != e) {
        return Err(StyError::CorruptFormat("bitmap popcount"));
    }
    Ok(ValidityBitmap::from_words(words, n))
}

fn init_page_bitmaps(
    col: &ColumnVector<'_>,
    start: usize,
    end: usize,
    out: &mut Vec<u8>,
) -> Result<(u32, u32, usize), StyError> {
    let n = end - start;
    let nulls = if col.is_fast_all_valid() {
        0
    } else {
        (start..end).filter(|&r| !col.is_valid(r)).count()
    };
    let has_abs = col.has_absent() && (start..end).any(|r| col.is_absent(r));
    let mut flags = if has_abs {
        page_flags::HAS_ABSENT_BITMAP
    } else {
        0
    };
    let val_len = if nulls == 0 {
        flags |= page_flags::NO_NULLS;
        0
    } else if nulls == n {
        flags |= page_flags::ALL_NULL;
        0
    } else if start == 0
        && end == col.len()
        && let Some(bm) = col.validity()
    {
        encode_bitmap_words(bm, out)?
    } else {
        encode_bitmap_fn(n, |i| col.is_valid(start + i), out)?
    };
    if has_abs {
        if start == 0
            && end == col.len()
            && let Some(ab) = col.absent()
        {
            let _ = encode_bitmap_words(ab, out)?;
        } else {
            let _ = encode_bitmap_fn(n, |i| col.is_absent(start + i), out)?;
        }
    }
    Ok((flags, val_len, nulls))
}

#[derive(Clone, Copy)]
struct PageEncCtx {
    stripe: u32,
    col: u32,
    s1: BlockCodec,
    depth: usize,
}

#[allow(clippy::too_many_arguments)]
fn finalize_page_into(
    ctx: PageEncCtx,
    kind: PageKind,
    s0: Stage0Codec,
    first_row: u32,
    rows: u32,
    nulls: u32,
    uncomp_len: u32,
    val_len: u32,
    aux_off: u32,
    flags: u32,
    logical_buf: &[u8],
    comp_buf: &mut Vec<u8>,
    align: usize,
    out: &mut Vec<u8>,
) -> Result<(u64, u32, StyPageFrameHeader), StyError> {
    let logical_stage_len =
        u32::try_from(logical_buf.len()).map_err(|_| StyError::CorruptFormat("page len"))?;
    let (stage1_codec, payload): (BlockCodec, &[u8]) =
        if ctx.s1 != BlockCodec::None && logical_buf.len() >= 64 {
            comp_buf.clear();
            compress_block(ctx.s1.to_io_codec(), logical_buf, comp_buf)?;
            if comp_buf.len().saturating_add(comp_buf.len() >> 4) < logical_buf.len() {
                (ctx.s1, comp_buf.as_slice())
            } else {
                (BlockCodec::None, logical_buf)
            }
        } else {
            (BlockCodec::None, logical_buf)
        };
    let stored_payload_len =
        u32::try_from(payload.len()).map_err(|_| StyError::CorruptFormat("stored len"))?;
    let payload_crc32c_masked = compute_masked_crc(payload);
    let hdr = StyPageFrameHeader {
        page_kind: kind,
        cascade_depth: compute_cascade_depth(s0, stage1_codec),
        stage0_codec: s0,
        stage1_codec,
        stripe_ordinal: ctx.stripe,
        physical_col_id: ctx.col,
        first_row_in_stripe: first_row,
        row_count: rows,
        null_count: nulls,
        stored_payload_len,
        logical_stage_len,
        uncompressed_logical_len: uncomp_len,
        validity_byte_len: val_len,
        aux_buffer_offset: aux_off,
        page_flags: flags,
        _reserved: 0,
        payload_crc32c_masked,
    };
    pad_to_align(out, align)?;
    let off = out.len() as u64;
    try_reserve_bytes(out, PAGE_HEADER_LEN + payload.len())?;
    out.extend_from_slice(&hdr.encode());
    out.extend_from_slice(payload);
    pad_to_align(out, align)?;
    Ok((off, (out.len() as u64 - off) as u32, hdr))
}

// ============================================================================
// Column Chunk Encoder (Dict + Data Pages, MAX_CASCADE = 2)
// ============================================================================

#[inline]
fn boundary_step_matches(col: &ColumnVector<'_>, idx: usize, step: i8) -> bool {
    match &col.data {
        ColumnData::FlatI32(v) => i64::from(v[idx]) - i64::from(v[idx - 1]) == i64::from(step),
        ColumnData::FlatI64(v) => i128::from(v[idx]) - i128::from(v[idx - 1]) == i128::from(step),
        ColumnData::FlatU64(v) => i128::from(v[idx]) - i128::from(v[idx - 1]) == i128::from(step),
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_column_chunk_into<'a>(
    col: &'a ColumnVector<'_>,
    stripe_ordinal: u32,
    physical_col_id: u32,
    page_target_bytes: usize,
    desired_stage1: BlockCodec,
    align: usize,
    scratch: &mut EncodeScratch,
    out: &mut Vec<u8>,
) -> Result<EncodedChunkInto<'a>, StyError> {
    let total_rows = col.len();
    if total_rows == 0 {
        return Ok(EncodedChunkInto {
            dict_page: None,
            data_pages: Vec::new(),
            variant_shred_paths: Vec::new(),
            dict_vals: None,
            dense_step1: false,
        });
    }
    let ctx = PageEncCtx {
        stripe: stripe_ordinal,
        col: physical_col_id,
        s1: desired_stage1,
        depth: 0,
    };
    if let Some(cp) =
        try_encode_chunk_dictionary_into(col, ctx, page_target_bytes, align, scratch, out)?
    {
        return Ok(cp);
    }
    let row_b = match PhysicalType::from_logical(&col.logical_type) {
        PhysicalType::Null | PhysicalType::Bool => 1,
        PhysicalType::Int32 | PhysicalType::Float32 => 4,
        PhysicalType::Int64 | PhysicalType::UInt64 | PhysicalType::Float64 => 8,
        PhysicalType::Int128 => 16,
        PhysicalType::Utf8 | PhysicalType::Binary => 16,
        _ => 64,
    };
    let rpp =
        (page_target_bytes.clamp(4096, MAX_PAGE_UNCOMPRESSED_BYTES / 2) / row_b).clamp(256, 65_536);
    let (mut data_pages, mut shred_accum, mut start) = (Vec::new(), BTreeMap::new(), 0usize);
    let mut chunk_step: Option<i8> = None;
    let mut step_valid = col.is_fast_all_valid() && total_rows >= 2;
    let mut skip_s1 = false;
    let mut page_idx = 0usize;
    while start < total_rows {
        let end = (start + rpp).min(total_rows);
        let mut psh = Vec::new();
        let page_ctx = if skip_s1 && (page_idx & 7) != 0 {
            PageEncCtx {
                s1: BlockCodec::None,
                ..ctx
            }
        } else {
            ctx
        };
        let (frame, pstep) = encode_data_page_into(
            col,
            start,
            end,
            start as u32,
            page_ctx,
            align,
            scratch,
            &mut psh,
            out,
        )?;
        if matches!(
            frame.2.stage0_codec,
            Stage0Codec::BitPackFoR | Stage0Codec::DeltaBitPackFoR
        ) && frame.2.logical_stage_len >= 4096
        {
            skip_s1 = frame.2.stage1_codec == BlockCodec::None;
        }
        if step_valid {
            match (chunk_step, pstep) {
                (_, None) => step_valid = false,
                (None, Some(s)) if s == 1 || s == -1 => chunk_step = Some(s),
                (None, Some(_)) => step_valid = false,
                (Some(cs), Some(0)) => {
                    if !boundary_step_matches(col, start, cs) {
                        step_valid = false;
                    }
                }
                (Some(cs), Some(ps)) => {
                    if cs != ps || !boundary_step_matches(col, start, cs) {
                        step_valid = false;
                    }
                }
            }
        }
        data_pages.push(frame);
        for info in psh {
            let e =
                shred_accum
                    .entry(info.path)
                    .or_insert((info.kind, info.residual_all_null, 0usize));
            e.1 &= info.residual_all_null;
            e.2 += 1;
        }
        start = end;
        page_idx += 1;
    }
    let pc = data_pages.len();
    let variant_shred_paths = shred_accum
        .into_iter()
        .map(|(path, (kind, all_null, hits))| ShredPathInfo {
            path,
            kind,
            residual_all_null: all_null && hits == pc,
        })
        .collect();
    Ok(EncodedChunkInto {
        dict_page: None,
        data_pages,
        variant_shred_paths,
        dict_vals: None,
        dense_step1: step_valid && chunk_step.is_some(),
    })
}

struct DictTable<'a, 's> {
    slots: &'s mut Vec<u32>,
    mask: usize,
    vals: Vec<&'a [u8]>,
    max: usize,
}

impl<'a, 's> DictTable<'a, 's> {
    fn new(slots: &'s mut Vec<u32>, max: usize) -> Result<Self, StyError> {
        let cap = (max.saturating_mul(2)).next_power_of_two().clamp(64, 512);
        slots.clear();
        if slots.capacity() < cap {
            slots.try_reserve(cap).map_err(|_| StyError::OutOfMemory)?;
        }
        slots.resize(cap, u32::MAX);
        Ok(Self {
            slots,
            mask: cap - 1,
            vals: Vec::new(),
            max,
        })
    }
    fn grow(&mut self) -> Result<(), StyError> {
        let new_cap = self.slots.len().saturating_mul(2);
        let new_mask = new_cap - 1;
        self.slots.clear();
        if self.slots.capacity() < new_cap {
            self.slots
                .try_reserve(new_cap)
                .map_err(|_| StyError::OutOfMemory)?;
        }
        self.slots.resize(new_cap, u32::MAX);
        self.mask = new_mask;
        for (code, &b) in self.vals.iter().enumerate() {
            let mut idx = (hash_bytes(b, DICT_HASH_SEED) as usize) & new_mask;
            while self.slots[idx] != u32::MAX {
                idx = (idx + 1) & new_mask;
            }
            self.slots[idx] = code as u32;
        }
        Ok(())
    }
    #[inline]
    fn intern(&mut self, b: &'a [u8]) -> Result<Option<u32>, StyError> {
        let mut idx = (hash_bytes(b, DICT_HASH_SEED) as usize) & self.mask;
        loop {
            let e = self.slots[idx];
            if e == u32::MAX {
                if self.vals.len() >= self.max {
                    return Ok(None);
                }
                if self.vals.len().saturating_mul(2) >= self.slots.len() {
                    self.grow()?;
                    return self.intern(b);
                }
                let code = self.vals.len() as u32;
                self.slots[idx] = code;
                self.vals.push(b);
                return Ok(Some(code));
            }
            if self.vals[e as usize] == b {
                return Ok(Some(e));
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

fn try_encode_chunk_dictionary_into<'a>(
    col: &'a ColumnVector<'_>,
    ctx: PageEncCtx,
    page_target_bytes: usize,
    align: usize,
    scratch: &mut EncodeScratch,
    out: &mut Vec<u8>,
) -> Result<Option<EncodedChunkInto<'a>>, StyError> {
    let n = col.len();
    if n < 32
        || !matches!(
            col.logical_type.unwrap_dict(),
            LogicalType::Utf8 | LogicalType::Binary
        )
    {
        return Ok(None);
    }
    let max_card = (n / 2).clamp(1, 65_535);
    let mut table = DictTable::new(&mut scratch.dict_slots, max_card)?;
    scratch.dict_codes.clear();
    if scratch.dict_codes.capacity() < n {
        scratch
            .dict_codes
            .try_reserve(n - scratch.dict_codes.capacity())
            .map_err(|_| StyError::OutOfMemory)?;
    }
    let all_valid = col.is_fast_all_valid();
    let bail = |seen: usize, uniq: usize| {
        (seen == 256 && n >= 2048 && uniq > 224) || (seen == 2048 && n >= 8192 && uniq > 1536)
    };
    match &col.data {
        ColumnData::StringView { views, buffers } => {
            let bufs = buffers.as_slice();
            let mut seen = 0usize;
            for (r, sv) in views.iter().enumerate() {
                if all_valid || col.is_valid(r) {
                    let Some(c) = table.intern(sv.as_bytes(bufs))? else {
                        return Ok(None);
                    };
                    scratch.dict_codes.push(c);
                    seen += 1;
                    if bail(seen, table.vals.len()) {
                        return Ok(None);
                    }
                }
            }
        }
        ColumnData::Dictionary { keys, values } => {
            let ColumnData::StringView { views, buffers } = &values.data else {
                return Ok(None);
            };
            let bufs = buffers.as_slice();
            let mut remap = try_alloc_vec(views.len(), u32::MAX)?;
            let mut seen = 0usize;
            for r in 0..n {
                if all_valid || col.is_valid(r) {
                    let k = keys.get(r);
                    let mut c = remap[k];
                    if c == u32::MAX {
                        let Some(nc) = table.intern(views[k].as_bytes(bufs))? else {
                            return Ok(None);
                        };
                        remap[k] = nc;
                        c = nc;
                    }
                    scratch.dict_codes.push(c);
                    seen += 1;
                    if bail(seen, table.vals.len()) {
                        return Ok(None);
                    }
                }
            }
        }
        _ => return Ok(None),
    }
    let dict_vals = table.vals;
    if dict_vals.len() <= 1 {
        return Ok(None);
    }
    scratch.logical.clear();
    let (dict_aux, dict_raw) = encode_varbytes_table(&dict_vals, true, &mut scratch.logical)?;
    let dcard = dict_vals.len() as u32;
    let dict_page = finalize_page_into(
        ctx,
        PageKind::Dict,
        Stage0Codec::Plain,
        0,
        dcard,
        0,
        dict_raw,
        0,
        dict_aux,
        page_flags::NO_NULLS,
        &scratch.logical,
        &mut scratch.comp,
        align,
        out,
    )?;
    let ibw = bit_width_u32(dcard - 1);
    let rpp = (page_target_bytes / 4).clamp(1024, 65_536);
    let (mut data_pages, mut start, mut cur) = (Vec::new(), 0usize, 0usize);
    while start < n {
        let end = (start + rpp).min(n);
        scratch.logical.clear();
        let (flags, val_len, nulls) = init_page_bitmaps(col, start, end, &mut scratch.logical)?;
        let vn = (end - start) - nulls;
        let pcodes = &scratch.dict_codes[cur..cur + vn];
        cur += vn;
        let (s0, ulen) = if vn == 0 {
            (Stage0Codec::Plain, scratch.logical.len() as u32)
        } else {
            push_le!(scratch.logical, vn as u32, dcard);
            scratch
                .logical
                .extend_from_slice(&[ibw, 0, 0, 0, 0, 0, 0, 0]);
            pack_u32_groups(pcodes, ibw, &mut scratch.logical)?;
            pad_to_align(&mut scratch.logical, 8)?;
            (
                Stage0Codec::Dictionary,
                u32::try_from(scratch.logical.len().max((end - start) * 4)).unwrap_or(u32::MAX),
            )
        };
        data_pages.push(finalize_page_into(
            ctx,
            PageKind::Data,
            s0,
            start as u32,
            (end - start) as u32,
            nulls as u32,
            ulen,
            val_len,
            0,
            flags,
            &scratch.logical,
            &mut scratch.comp,
            align,
            out,
        )?);
        start = end;
    }
    Ok(Some(EncodedChunkInto {
        dict_page: Some(dict_page),
        data_pages,
        variant_shred_paths: Vec::new(),
        dict_vals: Some(dict_vals),
        dense_step1: false,
    }))
}

/// Unified single-pass integer Stage-0 planner (RunEnd / DeltaBitPackFoR / BitPackFoR / Plain)
/// with zero-allocation stack-chunk packing for `i32`, `i64`, and `u64`.
macro_rules! encode_int_stage0 {
    ($slice:expr, $col:expr, $start:expr, $all_valid:expr, $out:expr, $signed:expr,
     $src_ty:ty, $u:ty, $s:ty, $w:expr, $ftag:expr, $dtag:expr, $bw:ident, $p32:ident, $blen:expr) => {{
        let (n, plain_b) = ($slice.len(), $slice.len() * $w);
        let owned_dense: Vec<$src_ty>;
        let vals: &[$src_ty] = if $all_valid {
            $slice
        } else {
            let anchor = (0..n)
                .find(|&i| $col.is_valid($start + i))
                .map_or(0 as $src_ty, |i| $slice[i]);
            let mut d = try_vec::<$src_ty>(n)?;
            for (i, &v) in $slice.iter().enumerate() {
                d.push(if $col.is_valid($start + i) { v } else { anchor });
            }
            owned_dense = d;
            &owned_dense
        };
        let mut runs = 1usize;
        let mut prev = vals[0];
        let (mut lo_s, mut hi_s) = (prev as $s, prev as $s);
        let (mut lo_u, mut hi_u) = (prev as $u, prev as $u);
        let (mut d_lo_s, mut d_hi_s) = (<$s>::MAX, <$s>::MIN);
        for &cur in &vals[1..] {
            if cur != prev {
                runs += 1;
            }
            if $signed {
                let cs = cur as $s;
                lo_s = lo_s.min(cs);
                hi_s = hi_s.max(cs);
            } else {
                let cu = cur as $u;
                lo_u = lo_u.min(cu);
                hi_u = hi_u.max(cu);
            }
            let d = (cur as $s).wrapping_sub(prev as $s);
            d_lo_s = d_lo_s.min(d);
            d_hi_s = d_hi_s.max(d);
            prev = cur;
        }
        let (f_base, f_bw) = if $signed {
            (lo_s as $u, $bw((hi_s as $u).wrapping_sub(lo_s as $u)))
        } else {
            (lo_u, $bw(hi_u - lo_u))
        };
        let f_b = 24 + n.div_ceil(32) * usize::from(f_bw) * 4;
        let (d_lo, d_bw) = if n <= 1 {
            (0 as $u, 0u8)
        } else {
            (d_lo_s as $u, $bw((d_hi_s as $u).wrapping_sub(d_lo_s as $u)))
        };
        let d_b = if n <= 1 {
            24
        } else {
            24 + (n - 1).div_ceil(32) * usize::from(d_bw) * 4
        };
        let page_step: Option<i8> = if !$all_valid {
            None
        } else if n == 1 {
            Some(0)
        } else if d_bw == 0 && (d_lo_s == 1 || d_lo_s == -1) {
            let step = i128::from(d_lo_s as i8);
            let span = i128::from(vals[n - 1]) - i128::from(vals[0]);
            (span == ((n - 1) as i128) * step).then_some(d_lo_s as i8)
        } else {
            None
        };
        macro_rules! pack_stream {
            ($cnt:expr, $bw_val:expr, |$idx:ident| $expr:expr) => {
                if $cnt > 0 && $bw_val > 0 {
                    let gb = usize::from($bw_val) * 4;
                    try_reserve_bytes($out, $cnt.div_ceil(32).saturating_mul(gb))?;
                    let (mut tin, mut tout) = ([0 as $u; 32], [0u8; $blen]);
                    let mut pos = 0usize;
                    while pos < $cnt {
                        let take = ($cnt - pos).min(32);
                        for k in 0..take {
                            let $idx = pos + k;
                            tin[k] = $expr;
                        }
                        for slot in &mut tin[take..32] {
                            *slot = 0 as $u;
                        }
                        $p32(&tin, $bw_val, &mut tout[..gb]);
                        $out.extend_from_slice(&tout[..gb]);
                        pos += take;
                    }
                }
            };
        }
        let ew = if n <= u16::MAX as usize { 2 } else { 4 };
        let codec = if $all_valid && n >= 16 && (16 + runs * (ew + $w)).saturating_mul(2) <= plain_b
        {
            encode_run_end_slice(vals, |v, o| push_le!(o, v), $out)?;
            Stage0Codec::RunEnd
        } else if d_b < f_b && d_b < plain_b {
            $out.extend_from_slice(&[$dtag, d_bw, $w as u8, 0]);
            push_le!($out, n as u32, u64::from(d_lo), u64::from(vals[0] as $u));
            pack_stream!(n.saturating_sub(1), d_bw, |i| {
                (vals[i + 1] as $u)
                    .wrapping_sub(vals[i] as $u)
                    .wrapping_sub(d_lo)
            });
            Stage0Codec::DeltaBitPackFoR
        } else if f_b < plain_b {
            $out.extend_from_slice(&[$ftag, f_bw, $w as u8, 0]);
            push_le!($out, n as u32, u64::from(f_base), 0u64);
            pack_stream!(n, f_bw, |i| (vals[i] as $u).wrapping_sub(f_base));
            Stage0Codec::BitPackFoR
        } else {
            enc_le(vals, <$src_ty>::to_le_bytes, $out)?;
            Stage0Codec::Plain
        };
        (codec, page_step)
    }};
}

fn encode_string_views_direct(
    views: &[StringView],
    bufs: &[BufferBacking<'_>],
    out: &mut Vec<u8>,
) -> Result<(u32, u32), StyError> {
    let off_b = views
        .len()
        .checked_add(1)
        .and_then(|n| n.checked_mul(4))
        .ok_or(StyError::AddressSpaceOverflow)?;
    let data_off = align_up_usize(off_b, 8)?;
    let pay_len = views
        .iter()
        .try_fold(0usize, |a, sv| a.checked_add(sv.len()))
        .ok_or(StyError::AddressSpaceOverflow)?;
    let total = data_off
        .checked_add(pay_len)
        .ok_or(StyError::AddressSpaceOverflow)?;
    let start = out.len();
    try_reserve_bytes(out, total)?;
    let mut cur = 0u32;
    push_le!(out, 0u32);
    for sv in views {
        cur = cur
            .checked_add(sv.len() as u32)
            .ok_or(StyError::CorruptFormat("varbytes off"))?;
        push_le!(out, cur);
    }
    out.resize(start + data_off, 0);
    for sv in views {
        out.extend_from_slice(sv.as_bytes(bufs));
    }
    Ok((
        u32::try_from(data_off).map_err(|_| StyError::CorruptFormat("aux_off"))?,
        u32::try_from(total).map_err(|_| StyError::CorruptFormat("varbytes total"))?,
    ))
}

#[allow(clippy::too_many_arguments)]
fn encode_data_page_into(
    col: &ColumnVector<'_>,
    start: usize,
    end: usize,
    first_row: u32,
    ctx: PageEncCtx,
    align: usize,
    scratch: &mut EncodeScratch,
    shred_paths_out: &mut Vec<ShredPathInfo>,
    out: &mut Vec<u8>,
) -> Result<(EncodedPageFrame, Option<i8>), StyError> {
    let depth = ctx.depth;
    if depth > MAX_CONTAINER_DEPTH {
        return Err(StyError::CorruptFormat("container depth exceeded"));
    }
    let n = end - start;
    let row_count = u32::try_from(n).map_err(|_| StyError::CorruptFormat("row_count"))?;
    scratch.logical.clear();
    let (mut flags, val_len, nulls) = init_page_bitmaps(col, start, end, &mut scratch.logical)?;
    if nulls == n {
        let ulen = scratch.logical.len() as u32;
        let f = finalize_page_into(
            PageEncCtx {
                s1: BlockCodec::None,
                ..ctx
            },
            PageKind::Data,
            Stage0Codec::Plain,
            first_row,
            row_count,
            row_count,
            ulen,
            0,
            0,
            flags,
            &scratch.logical,
            &mut scratch.comp,
            align,
            out,
        )?;
        return Ok((f, None));
    }
    let mut aux_off = 0u32;
    let mut page_step: Option<i8> = None;
    let child_s1 = BlockCodec::None;
    let (s0, uncomp_len) = match &col.data {
        ColumnData::FlatBool(v) => {
            flags |= page_flags::DENSE_NULL_SLOTS;
            let _ = encode_bitmap_fn(
                n,
                |i| (nulls == 0 || col.is_valid(start + i)) && v[start + i] != 0,
                &mut scratch.logical,
            )?;
            (Stage0Codec::Plain, scratch.logical.len().max(n) as u32)
        }
        ColumnData::FlatI32(v) => {
            flags |= page_flags::DENSE_NULL_SLOTS;
            let (s0, st) = encode_int_stage0!(
                &v[start..end],
                col,
                start,
                nulls == 0,
                &mut scratch.logical,
                true,
                i32,
                u32,
                i32,
                4,
                2,
                3,
                bit_width_u32,
                pack32_u32,
                128
            );
            page_step = st;
            (s0, n.saturating_mul(4).max(scratch.logical.len()) as u32)
        }
        ColumnData::FlatI64(v) => {
            flags |= page_flags::DENSE_NULL_SLOTS;
            let (s0, st) = encode_int_stage0!(
                &v[start..end],
                col,
                start,
                nulls == 0,
                &mut scratch.logical,
                true,
                i64,
                u64,
                i64,
                8,
                0,
                1,
                bit_width,
                pack32_u64,
                256
            );
            page_step = st;
            (s0, n.saturating_mul(8).max(scratch.logical.len()) as u32)
        }
        ColumnData::FlatU64(v) => {
            flags |= page_flags::DENSE_NULL_SLOTS;
            let (s0, st) = encode_int_stage0!(
                &v[start..end],
                col,
                start,
                nulls == 0,
                &mut scratch.logical,
                false,
                u64,
                u64,
                i64,
                8,
                0,
                1,
                bit_width,
                pack32_u64,
                256
            );
            page_step = st;
            (s0, n.saturating_mul(8).max(scratch.logical.len()) as u32)
        }
        ColumnData::FlatI128(v) => {
            flags |= page_flags::DENSE_NULL_SLOTS;
            try_reserve_bytes(&mut scratch.logical, n.saturating_mul(16))?;
            for (i, &val) in v[start..end].iter().enumerate() {
                push_le!(
                    scratch.logical,
                    if nulls == 0 || col.is_valid(start + i) {
                        val
                    } else {
                        0i128
                    }
                );
            }
            (Stage0Codec::Plain, scratch.logical.len() as u32)
        }
        ColumnData::FlatF64(v) => {
            flags |= page_flags::DENSE_NULL_SLOTS;
            let owned_dense: Vec<f64>;
            let dense: &[f64] = if nulls == 0 {
                &v[start..end]
            } else {
                let anchor = v[start..end]
                    .iter()
                    .enumerate()
                    .find(|&(i, &x)| {
                        col.is_valid(start + i)
                            && x.is_finite()
                            && x.to_bits() != (-0.0f64).to_bits()
                    })
                    .map_or(0.0, |(_, &x)| x);
                owned_dense = v[start..end]
                    .iter()
                    .enumerate()
                    .map(|(i, &val)| if col.is_valid(start + i) { val } else { anchor })
                    .collect();
                &owned_dense
            };
            if n >= 8
                && let Ok(sc) = alp::encode_auto_f64(dense, &mut scratch.alp_buf)
                && scratch.alp_buf.len() < n * 8
            {
                scratch.logical.extend_from_slice(&scratch.alp_buf);
                let s0 = if sc == alp::AlpScheme::Alp {
                    Stage0Codec::Alp
                } else {
                    Stage0Codec::AlpRd
                };
                (s0, (n * 8).max(scratch.logical.len()) as u32)
            } else {
                enc_le(dense, f64::to_le_bytes, &mut scratch.logical)?;
                (Stage0Codec::Plain, scratch.logical.len() as u32)
            }
        }
        ColumnData::StringView { views, buffers } => {
            let bufs = buffers.as_slice();
            let sub = &views[start..end];
            if nulls == 0 {
                let try_re = n >= 16 && {
                    let mut r = 1usize;
                    let mut p = sub[0].as_bytes(bufs);
                    for sv in &sub[1..16] {
                        let c = sv.as_bytes(bufs);
                        if c != p {
                            r += 1;
                            p = c;
                        }
                    }
                    r <= 4
                };
                let mut re_codec = None;
                if try_re {
                    let mut slices = try_vec(n)?;
                    for sv in sub {
                        slices.push(sv.as_bytes(bufs));
                    }
                    re_codec = try_encode_run_end_bytes(&slices, &mut scratch.logical)?;
                }
                if let Some(c) = re_codec {
                    (c, scratch.logical.len() as u32)
                } else {
                    let pfx = scratch.logical.len();
                    let (rel_aux, raw_len) =
                        encode_string_views_direct(sub, bufs, &mut scratch.logical)?;
                    aux_off = u32::try_from(pfx + rel_aux as usize)
                        .map_err(|_| StyError::CorruptFormat("aux_off"))?;
                    (
                        Stage0Codec::Plain,
                        raw_len.max(scratch.logical.len() as u32),
                    )
                }
            } else {
                let mut slices = try_vec(n - nulls)?;
                for (i, sv) in sub.iter().enumerate() {
                    if col.is_valid(start + i) {
                        slices.push(sv.as_bytes(bufs));
                    }
                }
                if let Some(c) = try_encode_run_end_bytes(&slices, &mut scratch.logical)? {
                    (c, scratch.logical.len() as u32)
                } else {
                    let pfx = scratch.logical.len();
                    let (rel_aux, raw_len) =
                        encode_varbytes_table(&slices, true, &mut scratch.logical)?;
                    aux_off = u32::try_from(pfx + rel_aux as usize)
                        .map_err(|_| StyError::CorruptFormat("aux_off"))?;
                    (
                        Stage0Codec::Plain,
                        raw_len.max(scratch.logical.len() as u32),
                    )
                }
            }
        }
        ColumnData::Constant { value, .. } => {
            encode_constant_scalar(value, &mut scratch.logical)?;
            (Stage0Codec::Constant, scratch.logical.len() as u32)
        }
        ColumnData::Dictionary { .. } => {
            let flat = flatten_dict_slice(col, start, end)?;
            return encode_data_page_into(
                &flat,
                0,
                flat.len(),
                first_row,
                PageEncCtx {
                    depth: depth + 1,
                    ..ctx
                },
                align,
                scratch,
                shred_paths_out,
                out,
            );
        }
        ColumnData::List { offsets, values } => {
            encode_list_body(
                offsets,
                values,
                col,
                start,
                end,
                child_s1,
                depth,
                &mut scratch.logical,
            )?;
            (Stage0Codec::Plain, scratch.logical.len() as u32)
        }
        ColumnData::Struct { fields, .. } => {
            encode_struct_body(fields, start, end, child_s1, depth, &mut scratch.logical)?;
            (Stage0Codec::Plain, scratch.logical.len() as u32)
        }
        ColumnData::Variant(vc) => {
            if let Some(s0) = try_encode_shredded_variant_body(
                col,
                vc,
                start,
                end,
                n - nulls,
                depth == 0,
                &mut scratch.logical,
                shred_paths_out,
            )? {
                (s0, scratch.logical.len() as u32)
            } else {
                encode_variant_body(vc, col, start, end, &mut scratch.logical)?;
                (Stage0Codec::Plain, scratch.logical.len() as u32)
            }
        }
    };
    pad_to_align(&mut scratch.logical, 8)?;
    let ulen = uncomp_len.max(scratch.logical.len() as u32);
    let f = finalize_page_into(
        ctx,
        PageKind::Data,
        s0,
        first_row,
        row_count,
        nulls as u32,
        ulen,
        val_len,
        aux_off,
        flags,
        &scratch.logical,
        &mut scratch.comp,
        align,
        out,
    )?;
    Ok((f, page_step))
}

pub(crate) fn flatten_dict_slice(
    col: &ColumnVector<'_>,
    start: usize,
    end: usize,
) -> Result<ColumnVector<'static>, StyError> {
    let n = end - start;
    let ColumnData::Dictionary { keys, values } = &col.data else {
        let mut c = col.clone();
        c.compact_by_sel(&(start as u32..end as u32).collect::<Vec<_>>());
        return Ok(c.into_owned());
    };
    let mut val_bm = col
        .validity()
        .is_some()
        .then(|| try_bitmap_filled(n, true))
        .transpose()?;
    let mut abs_bm = col
        .absent()
        .is_some()
        .then(|| try_bitmap_filled(n, false))
        .transpose()?;
    let mut sel = try_vec(n)?;
    for (dst, r) in (start..end).enumerate() {
        let ok = col.is_valid(r);
        if let Some(bm) = &mut val_bm
            && !ok
        {
            bm.set_null(dst);
        }
        if let Some(ab) = &mut abs_bm
            && col.is_absent(r)
        {
            ab.set_valid(dst);
        }
        sel.push(if ok { keys.get(r) as u32 } else { 0 });
    }
    if values.is_empty() {
        return Ok(ColumnVector::with_validity_and_absent(
            col.logical_type.unwrap_dict().clone(),
            ColumnData::Constant {
                value: ScalarValue::Null,
                len: n,
            },
            Some(try_bitmap_filled(n, false)?),
            abs_bm.map(Box::new),
        ));
    }
    let mut flat = (**values).clone();
    flat.compact_by_sel(&sel);
    flat.set_validity_and_absent(val_bm, abs_bm.map(Box::new));
    Ok(flat.into_owned())
}

// ============================================================================
// RunEnd, Constant, Embedded List/Struct, Variant Encoders
// ============================================================================

fn write_run_ends(ends: &[u32], llen: usize, out: &mut Vec<u8>) -> Result<(), StyError> {
    let ew: u8 = if llen <= u16::MAX as usize { 2 } else { 4 };
    push_le!(out, ends.len() as u32, llen as u32);
    out.extend_from_slice(&[ew, 0, 0, 0, 0, 0, 0, 0]);
    for &e in ends {
        if ew == 2 {
            push_le!(out, e as u16);
        } else {
            push_le!(out, e);
        }
    }
    pad_to_align(out, 8)
}

fn encode_run_end_slice<T: Copy + PartialEq>(
    vals: &[T],
    mut emit: impl FnMut(T, &mut Vec<u8>),
    out: &mut Vec<u8>,
) -> Result<(), StyError> {
    let (mut ends, mut rvals, mut i) = (Vec::new(), Vec::new(), 0usize);
    while i < vals.len() {
        let mut j = i + 1;
        while j < vals.len() && vals[j] == vals[i] {
            j += 1;
        }
        ends.push(j as u32);
        rvals.push(vals[i]);
        i = j;
    }
    write_run_ends(&ends, vals.len(), out)?;
    rvals.into_iter().for_each(|v| emit(v, out));
    Ok(())
}

fn try_encode_run_end_bytes(
    slices: &[&[u8]],
    out: &mut Vec<u8>,
) -> Result<Option<Stage0Codec>, StyError> {
    if slices.len() < 16 {
        return Ok(None);
    }
    let (mut ends, mut rvals, mut i) = (Vec::new(), Vec::new(), 0usize);
    while i < slices.len() {
        let mut j = i + 1;
        while j < slices.len() && slices[j] == slices[i] {
            j += 1;
        }
        ends.push(j as u32);
        rvals.push(slices[i]);
        if ends.len() * 4 > slices.len() {
            return Ok(None);
        }
        i = j;
    }
    write_run_ends(&ends, slices.len(), out)?;
    let _ = encode_varbytes_table(&rvals, true, out)?;
    Ok(Some(Stage0Codec::RunEnd))
}

fn encode_constant_scalar(val: &ScalarValue, out: &mut Vec<u8>) -> Result<(), StyError> {
    let mut blob = |tag: u8, b: &[u8]| -> Result<(), StyError> {
        out.push(tag);
        push_le!(
            out,
            u32::try_from(b.len()).map_err(|_| StyError::CorruptFormat("const blob"))?
        );
        out.extend_from_slice(b);
        Ok(())
    };
    macro_rules! tl { ($t:expr, $($v:expr),+) => {{ out.push($t); push_le!(out, $($v),+); }}; }
    match val {
        ScalarValue::Null => out.push(0),
        ScalarValue::Absent => out.push(1),
        ScalarValue::Bool(b) => out.extend_from_slice(&[2, u8::from(*b)]),
        ScalarValue::Int32(x) => tl!(3, *x),
        ScalarValue::Int64(x) => tl!(4, *x),
        ScalarValue::UInt64(x) => tl!(5, *x),
        ScalarValue::Int128(x) => tl!(6, *x),
        ScalarValue::Float64(x) => tl!(7, *x),
        ScalarValue::Date32(x) => tl!(8, *x),
        ScalarValue::Timestamp64 { ticks, tz_id, unit } => {
            out.extend_from_slice(&[9, *unit as u8]);
            push_le!(out, *tz_id, *ticks);
        }
        ScalarValue::Decimal128 {
            value,
            precision,
            scale,
        } => {
            out.extend_from_slice(&[10, *precision, *scale as u8]);
            push_le!(out, *value);
        }
        ScalarValue::Utf8(s) => blob(11, s.as_bytes())?,
        ScalarValue::Binary(b) => blob(12, b)?,
        ScalarValue::Variant(b) => blob(13, b)?,
        ScalarValue::List(_) | ScalarValue::Struct(_) => {
            return Err(StyError::UnsupportedCapability("constant nested"));
        }
    }
    Ok(())
}

fn decode_constant_scalar(src: &[u8], ty: &LogicalType) -> Result<ScalarValue, StyError> {
    fn rblob<'a>(c: &mut LeCursor<'a>) -> Result<&'a [u8], StyError> {
        let len = wire_len_to_usize(u64::from(c.u32()?))?;
        c.take(len, "trunc const blob")
    }
    let mut c = LeCursor::new(src);
    let val = match c.u8()? {
        0 => ScalarValue::Null,
        1 => ScalarValue::Absent,
        2 => ScalarValue::Bool(c.u8()? != 0),
        3 => ScalarValue::Int32(c.u32()? as i32),
        4 => ScalarValue::Int64(c.i64()?),
        5 => ScalarValue::UInt64(c.u64()?),
        6 => ScalarValue::Int128(c.i128()?),
        7 => ScalarValue::Float64(f64::from_bits(c.u64()?)),
        8 => ScalarValue::Date32(c.u32()? as i32),
        9 => {
            let (unit, tz_id) = (time_unit_from_u8(c.u8()?)?, c.u16()?);
            ScalarValue::Timestamp64 {
                ticks: c.i64()?,
                tz_id,
                unit,
            }
        }
        10 => {
            let (precision, scale) = (c.u8()?, c.u8()? as i8);
            if precision == 0 || precision > 38 {
                return Err(StyError::CorruptFormat("const Decimal precision"));
            }
            ScalarValue::Decimal128 {
                precision,
                scale,
                value: c.i128()?,
            }
        }
        11 => ScalarValue::Utf8(String::from(
            core::str::from_utf8(rblob(&mut c)?)
                .map_err(|_| StyError::CorruptFormat("const utf8"))?,
        )),
        12 => ScalarValue::Binary(rblob(&mut c)?.to_vec()),
        13 => ScalarValue::Variant(rblob(&mut c)?.to_vec()),
        _ => return Err(StyError::CorruptFormat("unknown const tag")),
    };
    if c.0.len() >= 8 {
        return Err(StyError::CorruptFormat("trailing const bytes"));
    }
    check_all_zero(c.0, "const pad")?;
    let ok = matches!(val, ScalarValue::Null | ScalarValue::Absent)
        || matches!(
            (ty.unwrap_dict(), &val),
            (LogicalType::Bool, ScalarValue::Bool(_))
                | (LogicalType::Int32, ScalarValue::Int32(_))
                | (LogicalType::Int64, ScalarValue::Int64(_))
                | (LogicalType::UInt64, ScalarValue::UInt64(_))
                | (LogicalType::Float64, ScalarValue::Float64(_))
                | (LogicalType::Date32, ScalarValue::Date32(_))
                | (
                    LogicalType::Timestamp64 { .. },
                    ScalarValue::Timestamp64 { .. }
                )
                | (
                    LogicalType::Decimal { .. },
                    ScalarValue::Decimal128 { .. } | ScalarValue::Int128(_)
                )
                | (LogicalType::Utf8, ScalarValue::Utf8(_))
                | (LogicalType::Binary, ScalarValue::Binary(_))
                | (LogicalType::Variant, ScalarValue::Variant(_))
        );
    if !ok {
        return Err(StyError::CorruptFormat("const type mismatch"));
    }
    Ok(val)
}

fn encode_embedded_page(
    col: &ColumnVector<'_>,
    start: usize,
    end: usize,
    s1: BlockCodec,
    depth: usize,
    out: &mut Vec<u8>,
) -> Result<(), StyError> {
    let (mut dummy, mut scratch, mut frame) = (Vec::new(), EncodeScratch::default(), Vec::new());
    let ((_, _, hdr), _) = encode_data_page_into(
        col,
        start,
        end,
        start as u32,
        PageEncCtx {
            stripe: 0,
            col: 0,
            s1,
            depth: depth + 1,
        },
        1,
        &mut scratch,
        &mut dummy,
        &mut frame,
    )?;
    let used = PAGE_HEADER_LEN + hdr.stored_payload_len as usize;
    push_le!(out, used as u32, 0u32);
    out.extend_from_slice(&frame[..used]);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_list_body(
    offsets: &[u32],
    values: &ColumnVector<'_>,
    parent: &ColumnVector<'_>,
    start: usize,
    end: usize,
    s1: BlockCodec,
    depth: usize,
    out: &mut Vec<u8>,
) -> Result<(), StyError> {
    let (es, ee, mut cur) = (offsets[start] as usize, offsets[end] as usize, 0u32);
    push_le!(out, 0u32);
    for r in start..end {
        let len = if parent.is_valid(r) {
            offsets[r + 1].saturating_sub(offsets[r])
        } else {
            0
        };
        cur = cur
            .checked_add(len)
            .ok_or(StyError::CorruptFormat("list offset"))?;
        push_le!(out, cur);
    }
    pad_to_align(out, 8)?;
    if es < ee && cur > 0 {
        if (cur as usize) == (ee - es) {
            encode_embedded_page(values, es, ee, s1, depth, out)?;
        } else {
            let mut sel = try_vec(cur as usize)?;
            for r in start..end {
                if parent.is_valid(r) {
                    sel.extend(offsets[r]..offsets[r + 1]);
                }
            }
            let mut comp = values.clone();
            comp.compact_by_sel(&sel);
            encode_embedded_page(&comp, 0, comp.len(), s1, depth, out)?;
        }
    } else {
        push_le!(out, 0u32, 0u32);
    }
    Ok(())
}

fn encode_struct_body(
    fields: &[(Box<str>, ColumnVector<'_>)],
    start: usize,
    end: usize,
    s1: BlockCodec,
    depth: usize,
    out: &mut Vec<u8>,
) -> Result<(), StyError> {
    push_le!(out, fields.len() as u32, 0u32);
    for (_, fcol) in fields {
        encode_embedded_page(fcol, start, end, s1, depth, out)?;
        pad_to_align(out, 8)?;
    }
    Ok(())
}

fn encode_variant_body(
    vc: &VariantColumn<'_>,
    parent: &ColumnVector<'_>,
    start: usize,
    end: usize,
    out: &mut Vec<u8>,
) -> Result<(), StyError> {
    let (mut vals, mut metas, mut uniform, mut same) = (Vec::new(), Vec::new(), None, true);
    for r in start..end {
        if !parent.is_valid(r) {
            continue;
        }
        let m = vc.metadata.meta_for_row(r);
        if let Some(p) = uniform {
            same &= p == m;
        } else {
            uniform = Some(m);
        }
        metas.push(m);
        vals.push(vc.values[r].as_bytes(&vc.buffers));
    }
    if same {
        let m = uniform.unwrap_or(&VARIANT_EMPTY_METADATA);
        out.extend_from_slice(&[0, 0, 0, 0]);
        push_le!(out, m.len() as u32);
        out.extend_from_slice(m);
    } else {
        let mut mb = Vec::new();
        let _ = encode_varbytes_table(&metas, true, &mut mb)?;
        out.extend_from_slice(&[1, 0, 0, 0]);
        push_le!(out, mb.len() as u32);
        out.extend_from_slice(&mb);
    }
    pad_to_align(out, 8)?;
    let _ = encode_varbytes_table(&vals, true, out)?;
    Ok(())
}

// ============================================================================
// Zero-Panic Bounded Page Decoder
// ============================================================================

fn min_row_bytes(ty: &LogicalType) -> usize {
    match ty.unwrap_dict() {
        LogicalType::List(_) => 4,
        LogicalType::Struct(fs) => fs.len().max(1),
        _ => match PhysicalType::from_logical(ty) {
            PhysicalType::Null | PhysicalType::Bool => 1,
            PhysicalType::Int32 | PhysicalType::Float32 => 4,
            PhysicalType::Int64 | PhysicalType::UInt64 | PhysicalType::Float64 => 8,
            _ => 16,
        },
    }
}

struct DecodeCtx<'a> {
    decompressor: &'a mut BlockDecompressor,
    budget: Option<&'a Arc<dyn BudgetAccount>>,
    rem_bytes: usize,
    max_page_bytes: usize,
    in_compressed_parent: bool,
    verify_crc: bool,
    depth: usize,
}

impl DecodeCtx<'_> {
    fn charge(&mut self, bytes: usize) -> Result<(), StyError> {
        self.rem_bytes =
            self.rem_bytes
                .checked_sub(bytes)
                .ok_or(StyError::DecompressionBombOrMismatch(
                    "cumulative decode cap",
                ))?;
        Ok(())
    }
}

struct PageRows {
    row_count: usize,
    valid_count: usize,
    validity: Option<ValidityBitmap>,
    absent: Option<Box<ValidityBitmap>>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_dict_page(
    hdr: &StyPageFrameHeader,
    payload: &[u8],
    value_type: &LogicalType,
    decompressor: &mut BlockDecompressor,
    scratch: &mut Vec<u8>,
    budget: Option<&Arc<dyn BudgetAccount>>,
    max_page_bytes: usize,
    verify_crc: bool,
) -> Result<Arc<ColumnVector<'static>>, StyError> {
    if hdr.page_kind != PageKind::Dict
        || hdr.stage0_codec != Stage0Codec::Plain
        || hdr.null_count != 0
        || payload.len() != wire_len_to_usize(u64::from(hdr.stored_payload_len))?
    {
        return Err(StyError::CorruptFormat("invalid Dict page header"));
    }
    if verify_crc {
        verify_masked_crc(payload, hdr.payload_crc32c_masked, "dict page")?;
    }
    let dcard = wire_len_to_usize(u64::from(hdr.row_count))?;
    let cap = max_page_bytes.min(MAX_PAGE_UNCOMPRESSED_BYTES);
    if dcard == 0 || dcard > MAX_DICT_CARDINALITY || dcard.saturating_mul(16) > cap {
        return Err(StyError::CorruptFormat("invalid dict cardinality"));
    }
    let expected = wire_len_to_usize(u64::from(hdr.logical_stage_len))?;
    let _g = BudgetGuard::reserve(
        budget,
        if hdr.stage1_codec == BlockCodec::None {
            0
        } else {
            expected
        },
    )?;
    let logical = decompress_checked(
        hdr.stage1_codec,
        payload,
        expected,
        cap,
        decompressor,
        scratch,
        "dict page",
    )?;
    let (views, buffers) = decode_plain_varbytes(
        logical,
        dcard,
        matches!(value_type.unwrap_dict(), LogicalType::Utf8),
        budget,
    )?;
    Ok(Arc::new(ColumnVector::new(
        value_type.unwrap_dict().clone(),
        ColumnData::StringView { views, buffers },
    )))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_data_page(
    hdr: &StyPageFrameHeader,
    payload: &[u8],
    logical_type: &LogicalType,
    dict_values: Option<&Arc<ColumnVector<'static>>>,
    decompressor: &mut BlockDecompressor,
    scratch: &mut Vec<u8>,
    budget: Option<&Arc<dyn BudgetAccount>>,
    max_page_bytes: usize,
    verify_crc: bool,
) -> Result<ColumnVector<'static>, StyError> {
    let cap = max_page_bytes.min(MAX_PAGE_UNCOMPRESSED_BYTES);
    let mut ctx = DecodeCtx {
        decompressor,
        budget,
        rem_bytes: cap,
        max_page_bytes: cap,
        in_compressed_parent: false,
        verify_crc,
        depth: 0,
    };
    decode_data_page_depth(hdr, payload, logical_type, dict_values, scratch, &mut ctx)
}

fn decode_frame_bitmaps<'a>(
    hdr: &StyPageFrameHeader,
    payload: &'a [u8],
    decompressor: &mut BlockDecompressor,
    scratch: &'a mut Vec<u8>,
    max_page_bytes: usize,
    verify_crc: bool,
) -> Result<(&'a [u8], usize, PageRows), StyError> {
    if hdr.page_kind != PageKind::Data
        || payload.len() != wire_len_to_usize(u64::from(hdr.stored_payload_len))?
    {
        return Err(StyError::CorruptFormat("invalid Data page"));
    }
    if verify_crc {
        verify_masked_crc(payload, hdr.payload_crc32c_masked, "page payload")?;
    }
    let expected = wire_len_to_usize(u64::from(hdr.logical_stage_len))?;
    let logical = decompress_checked(
        hdr.stage1_codec,
        payload,
        expected,
        max_page_bytes.min(MAX_PAGE_UNCOMPRESSED_BYTES),
        decompressor,
        scratch,
        "page stage1",
    )?;
    let (row_count, null_count) = (
        wire_len_to_usize(u64::from(hdr.row_count))?,
        wire_len_to_usize(u64::from(hdr.null_count))?,
    );
    let valid_count = row_count
        .checked_sub(null_count)
        .ok_or(StyError::CorruptFormat("nulls > rows"))?;
    let mut pos = 0usize;
    let validity = if null_count == 0 {
        None
    } else if null_count == row_count {
        Some(try_bitmap_filled(row_count, false)?)
    } else {
        let vl = wire_len_to_usize(u64::from(hdr.validity_byte_len))?;
        pos = vl;
        Some(decode_bitmap_strict(
            checked_subslice(logical, 0, vl, "validity bitmap")?,
            row_count,
            Some(valid_count),
            "validity",
        )?)
    };
    let absent = if (hdr.page_flags & page_flags::HAS_ABSENT_BITMAP) != 0 {
        let al = align_up_usize(row_count.div_ceil(8), 8)?;
        let ab = decode_bitmap_strict(
            checked_subslice(logical, pos, al, "absent bitmap")?,
            row_count,
            None,
            "absent",
        )?;
        pos += al;
        if let Some(ref vb) = validity {
            if (0..row_count).any(|r| ab.is_valid(r) && vb.is_valid(r)) {
                return Err(StyError::CorruptFormat("absent row marked valid"));
            }
        } else if ab.count_valid() > 0 {
            return Err(StyError::CorruptFormat("absent row with null_count == 0"));
        }
        Some(Box::new(ab))
    } else {
        None
    };
    Ok((
        logical,
        pos,
        PageRows {
            row_count,
            valid_count,
            validity,
            absent,
        },
    ))
}

fn decode_data_page_depth(
    hdr: &StyPageFrameHeader,
    payload: &[u8],
    ty: &LogicalType,
    dict_values: Option<&Arc<ColumnVector<'static>>>,
    scratch: &mut Vec<u8>,
    ctx: &mut DecodeCtx<'_>,
) -> Result<ColumnVector<'static>, StyError> {
    if ctx.depth > MAX_CONTAINER_DEPTH {
        return Err(StyError::CorruptFormat("container decode depth"));
    }
    if ctx.in_compressed_parent && hdr.stage1_codec != BlockCodec::None {
        return Err(StyError::InvalidCascadeSpec("nested Stage-1 disallowed"));
    }
    let s1_b = if hdr.stage1_codec != BlockCodec::None {
        wire_len_to_usize(u64::from(hdr.logical_stage_len))?
    } else {
        0
    };
    if s1_b > 0 {
        ctx.charge(s1_b)?;
    }
    let _g = BudgetGuard::reserve(ctx.budget, s1_b)?;
    let (logical, pos, rows) = decode_frame_bitmaps(
        hdr,
        payload,
        ctx.decompressor,
        scratch,
        ctx.max_page_bytes,
        ctx.verify_crc,
    )?;
    let mat_b = if hdr.stage0_codec == Stage0Codec::Constant
        || matches!(ty.unwrap_dict(), LogicalType::Null | LogicalType::Struct(_))
    {
        rows.row_count.div_ceil(8)
    } else {
        rows.row_count
            .checked_mul(min_row_bytes(ty))
            .ok_or(StyError::AddressSpaceOverflow)?
    };
    ctx.charge(mat_b)?;

    if rows.valid_count == 0 {
        if let Some(dict) = dict_values {
            let keys = if dict.len() <= u16::MAX as usize {
                DictKeys::U16(try_alloc_vec(rows.row_count, 0u16)?)
            } else {
                DictKeys::U32(try_alloc_vec(rows.row_count, 0u32)?)
            };
            return Ok(ColumnVector::with_validity_and_absent(
                ty.clone(),
                ColumnData::Dictionary {
                    keys,
                    values: Arc::clone(dict),
                },
                rows.validity,
                rows.absent,
            ));
        }
        return make_all_null_column(ty, rows.row_count, rows.validity, rows.absent, ctx);
    }
    let body = logical
        .get(pos..)
        .ok_or(StyError::CorruptFormat("page body OOB"))?;
    match hdr.stage0_codec {
        Stage0Codec::Alp | Stage0Codec::AlpRd => {
            let exp = if hdr.stage0_codec == Stage0Codec::Alp {
                alp::ALP_SCHEME_DECIMAL
            } else {
                alp::ALP_SCHEME_RD
            };
            if !matches!(ty.unwrap_dict(), LogicalType::Float64)
                || body.first().copied() != Some(exp)
            {
                return Err(StyError::CorruptFormat("ALP type/scheme mismatch"));
            }
            let mut vals = Vec::new();
            alp::decode_alp_page_f64(body, rows.row_count, &mut vals)?;
            if vals.len() != rows.row_count {
                return Err(StyError::CorruptFormat("ALP row_count mismatch"));
            }
            Ok(ColumnVector::with_validity_and_absent(
                ty.clone(),
                ColumnData::FlatF64(vals),
                rows.validity,
                rows.absent,
            ))
        }
        Stage0Codec::VariantShredded => {
            if !matches!(ty.unwrap_dict(), LogicalType::Variant) {
                return Err(StyError::CorruptFormat("VariantShredded on non-Variant"));
            }
            let sh = decode_shredded_variant(
                body,
                rows.valid_count,
                ctx.rem_bytes.max(ctx.max_page_bytes),
            )?;
            let mut vc = variant_shred::reconstruct_variant_column(&sh, ctx.budget)?;
            if rows.validity.is_some() {
                vc.values = scatter_views(vc.values, rows.row_count, rows.validity.as_ref())?;
            }
            Ok(ColumnVector::with_validity_and_absent(
                LogicalType::Variant,
                ColumnData::Variant(Box::new(vc)),
                rows.validity,
                rows.absent,
            ))
        }
        Stage0Codec::Constant => Ok(ColumnVector::with_validity_and_absent(
            ty.clone(),
            ColumnData::Constant {
                value: decode_constant_scalar(body, ty)?,
                len: rows.row_count,
            },
            rows.validity,
            rows.absent,
        )),
        Stage0Codec::Dictionary => decode_dict_data_page(
            body,
            ty,
            Arc::clone(dict_values.ok_or(StyError::CorruptFormat("missing Dict"))?),
            rows,
        ),
        Stage0Codec::BitPackFoR | Stage0Codec::DeltaBitPackFoR => {
            decode_bp_for_page(hdr.stage0_codec, body, ty, rows)
        }
        Stage0Codec::RunEnd => decode_run_end_page(body, ty, rows, ctx.budget),
        Stage0Codec::Plain => {
            let prev = ctx.in_compressed_parent;
            ctx.in_compressed_parent |= hdr.stage1_codec != BlockCodec::None;
            let res = decode_plain_page(body, ty, rows, ctx);
            ctx.in_compressed_parent = prev;
            res
        }
    }
}

fn make_all_null_column(
    ty: &LogicalType,
    n: usize,
    validity: Option<ValidityBitmap>,
    absent: Option<Box<ValidityBitmap>>,
    ctx: &mut DecodeCtx<'_>,
) -> Result<ColumnVector<'static>, StyError> {
    let data = match ty {
        LogicalType::Dict {
            key_bits,
            value_type,
        } => ColumnData::Dictionary {
            keys: if *key_bits <= 16 {
                DictKeys::U16(try_alloc_vec(n, 0u16)?)
            } else {
                DictKeys::U32(try_alloc_vec(n, 0u32)?)
            },
            values: Arc::new(ColumnVector::new_empty((**value_type).clone(), 0)),
        },
        LogicalType::List(et) => ColumnData::List {
            offsets: try_alloc_vec(
                n.checked_add(1).ok_or(StyError::AddressSpaceOverflow)?,
                0u32,
            )?,
            values: Box::new(ColumnVector::new_empty((**et).clone(), 0)),
        },
        LogicalType::Struct(fs) => {
            let mut fields = try_vec(fs.len())?;
            for (nm, ft) in fs.iter() {
                ctx.charge(
                    n.checked_mul(min_row_bytes(ft))
                        .ok_or(StyError::AddressSpaceOverflow)?,
                )?;
                fields.push((
                    nm.clone(),
                    make_all_null_column(ft, n, Some(try_bitmap_filled(n, false)?), None, ctx)?,
                ));
            }
            ColumnData::Struct { fields, len: n }
        }
        _ => match PhysicalType::from_logical(ty) {
            PhysicalType::Null => ColumnData::Constant {
                value: ScalarValue::Null,
                len: n,
            },
            PhysicalType::Bool => ColumnData::FlatBool(try_alloc_vec(n, 0u8)?),
            PhysicalType::Int32 => ColumnData::FlatI32(try_alloc_vec(n, 0i32)?),
            PhysicalType::Int64 => ColumnData::FlatI64(try_alloc_vec(n, 0i64)?),
            PhysicalType::UInt64 => ColumnData::FlatU64(try_alloc_vec(n, 0u64)?),
            PhysicalType::Float64 | PhysicalType::Float32 => {
                ColumnData::FlatF64(try_alloc_vec(n, 0.0f64)?)
            }
            PhysicalType::Int128 => ColumnData::FlatI128(try_alloc_vec(n, 0i128)?),
            PhysicalType::Utf8 | PhysicalType::Binary => ColumnData::StringView {
                views: try_alloc_vec(n, StringView::EMPTY)?,
                buffers: BufferBackingList::Empty,
            },
            PhysicalType::Container => ColumnData::Variant(Box::new(VariantColumn::from_parts(
                Arc::<[u8]>::from(&VARIANT_EMPTY_METADATA[..]),
                try_alloc_vec(n, VariantColumn::null_view())?,
                BufferBackingList::Empty,
            ))),
        },
    };
    Ok(ColumnVector::with_validity_and_absent(
        ty.clone(),
        data,
        validity,
        absent,
    ))
}

fn decode_plain_nums<T, const N: usize>(
    body: &[u8],
    count: usize,
    from_le: fn([u8; N]) -> T,
    ctx: &'static str,
) -> Result<Vec<T>, StyError> {
    let bytes = count.checked_mul(N).ok_or(StyError::AddressSpaceOverflow)?;
    decode_le_vec(checked_subslice(body, 0, bytes, ctx)?, from_le)
}

fn decode_dict_data_page(
    body: &[u8],
    ty: &LogicalType,
    dict: Arc<ColumnVector<'static>>,
    rows: PageRows,
) -> Result<ColumnVector<'static>, StyError> {
    let mut c = LeCursor::new(body);
    let (idx_cnt, dcard, bw) = (
        wire_len_to_usize(u64::from(c.u32()?))?,
        wire_len_to_usize(u64::from(c.u32()?))?,
        c.u8()?,
    );
    c.check_zeros(7, "Dict header reserved")?;
    if idx_cnt != rows.valid_count || dcard != dict.len() || bw > 20 {
        return Err(StyError::CorruptFormat("invalid Dict header"));
    }
    let packed = unpack_u32_groups(c.0, rows.valid_count, bw)?;
    if packed.iter().any(|&code| (code as usize) >= dcard) {
        return Err(StyError::CorruptFormat("dict code OOB"));
    }
    let full = if let Some(ref bm) = rows.validity {
        let (mut out, mut ci) = (try_vec(rows.row_count)?, 0usize);
        for r in 0..rows.row_count {
            out.push(if bm.is_valid(r) {
                ci += 1;
                packed[ci - 1]
            } else {
                0
            });
        }
        out
    } else {
        packed
    };
    Ok(ColumnVector::with_validity_and_absent(
        ty.clone(),
        ColumnData::Dictionary {
            keys: DictKeys::from_u32_vec(full, dcard),
            values: dict,
        },
        rows.validity,
        rows.absent,
    ))
}

fn decode_bp_for_page(
    codec: Stage0Codec,
    body: &[u8],
    ty: &LogicalType,
    rows: PageRows,
) -> Result<ColumnVector<'static>, StyError> {
    let mut c = LeCursor::new(body);
    let [tag, bw, pw, res] = c.arr::<4>()?;
    if res != 0 {
        return Err(StyError::InvalidReservedBytes("BitPackFoR reserved"));
    }
    let count = wire_len_to_usize(u64::from(c.u32()?))?;
    let (for_base, delta_base) = (c.u64()?, c.u64()?);
    let phys = PhysicalType::from_logical(ty);
    let exp_w: u8 = match phys {
        PhysicalType::Int32 => 4,
        PhysicalType::Int64 | PhysicalType::UInt64 => 8,
        _ => return Err(StyError::CorruptFormat("BitPackFoR non-int")),
    };
    let exp_tag = u8::from(codec == Stage0Codec::DeltaBitPackFoR) + if exp_w == 4 { 2 } else { 0 };
    if tag != exp_tag
        || pw != exp_w
        || count != rows.row_count
        || usize::from(bw) > usize::from(pw) * 8
    {
        return Err(StyError::CorruptFormat("invalid BitPackFoR header"));
    }
    macro_rules! dec_bp {
        ($u:ty, $unpack:ident, $fb:expr, $db:expr) => {{
            if codec == Stage0Codec::BitPackFoR {
                let mut raw = $unpack(c.0, count, bw)?;
                raw.iter_mut().for_each(|x| *x = x.wrapping_add($fb));
                raw
            } else {
                let mut out = try_vec::<$u>(count)?;
                if count > 0 {
                    let mut acc = $db;
                    out.push(acc);
                    if count > 1 {
                        for d in $unpack(c.0, count - 1, bw)? {
                            acc = acc.wrapping_add(d.wrapping_add($fb));
                            out.push(acc);
                        }
                    }
                }
                out
            }
        }};
    }
    let data = match phys {
        PhysicalType::Int32 => ColumnData::FlatI32(
            dec_bp!(u32, unpack_u32_groups, for_base as u32, delta_base as u32)
                .into_iter()
                .map(|x| x as i32)
                .collect(),
        ),
        PhysicalType::UInt64 => {
            ColumnData::FlatU64(dec_bp!(u64, unpack_u64_groups, for_base, delta_base))
        }
        PhysicalType::Int64 => ColumnData::FlatI64(
            dec_bp!(u64, unpack_u64_groups, for_base, delta_base)
                .into_iter()
                .map(|x| x as i64)
                .collect(),
        ),
        _ => unreachable!(),
    };
    Ok(ColumnVector::with_validity_and_absent(
        ty.clone(),
        data,
        rows.validity,
        rows.absent,
    ))
}

fn expand_runs<T: Copy>(ends: &[u32], rvals: &[T], total: usize) -> Result<Vec<T>, StyError> {
    let (mut out, mut prev) = (try_vec(total)?, 0usize);
    for (&e, &v) in ends.iter().zip(rvals) {
        out.resize(out.len() + ((e as usize) - prev), v);
        prev = e as usize;
    }
    Ok(out)
}

fn decode_run_end_page(
    body: &[u8],
    ty: &LogicalType,
    rows: PageRows,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Result<ColumnVector<'static>, StyError> {
    let mut c = LeCursor::new(body);
    let (rcnt, llen, ew) = (
        wire_len_to_usize(u64::from(c.u32()?))?,
        wire_len_to_usize(u64::from(c.u32()?))?,
        c.u8()?,
    );
    c.check_zeros(7, "RunEnd reserved")?;
    if rcnt == 0 || llen != rows.valid_count || !matches!(ew, 2 | 4) {
        return Err(StyError::CorruptFormat("invalid RunEnd header"));
    }
    let eraw = rcnt
        .checked_mul(usize::from(ew))
        .ok_or(StyError::AddressSpaceOverflow)?;
    let epad = align_up_usize(eraw, 8)?;
    let efull = c.take(epad, "trunc RunEnd ends")?;
    check_all_zero(&efull[eraw..], "RunEnd pad")?;
    let ends = if ew == 2 {
        decode_le_vec(&efull[..eraw], |b| u32::from(u16::from_le_bytes(b)))?
    } else {
        decode_le_vec(&efull[..eraw], u32::from_le_bytes)?
    };
    if ends.windows(2).any(|w| w[1] <= w[0])
        || ends.first().copied().unwrap_or(0) == 0
        || *ends.last().unwrap() as usize != llen
    {
        return Err(StyError::CorruptFormat("invalid RunEnd ends"));
    }
    let phys = PhysicalType::from_logical(ty);
    if matches!(
        phys,
        PhysicalType::Int32 | PhysicalType::Int64 | PhysicalType::UInt64
    ) && rows.validity.is_some()
    {
        return Err(StyError::CorruptFormat("RunEnd integer page with nulls"));
    }
    let data = match phys {
        PhysicalType::Int32 => ColumnData::FlatI32(expand_runs(
            &ends,
            &decode_plain_nums(c.0, rcnt, i32::from_le_bytes, "RunEnd i32")?,
            rows.row_count,
        )?),
        PhysicalType::Int64 => ColumnData::FlatI64(expand_runs(
            &ends,
            &decode_plain_nums(c.0, rcnt, i64::from_le_bytes, "RunEnd i64")?,
            rows.row_count,
        )?),
        PhysicalType::UInt64 => ColumnData::FlatU64(expand_runs(
            &ends,
            &decode_plain_nums(c.0, rcnt, u64::from_le_bytes, "RunEnd u64")?,
            rows.row_count,
        )?),
        PhysicalType::Utf8 | PhysicalType::Binary => {
            let (rv, buffers) =
                decode_plain_varbytes(c.0, rcnt, phys == PhysicalType::Utf8, budget)?;
            ColumnData::StringView {
                views: scatter_views(
                    expand_runs(&ends, &rv, rows.valid_count)?,
                    rows.row_count,
                    rows.validity.as_ref(),
                )?,
                buffers,
            }
        }
        _ => return Err(StyError::CorruptFormat("unsupported RunEnd type")),
    };
    Ok(ColumnVector::with_validity_and_absent(
        ty.clone(),
        data,
        rows.validity,
        rows.absent,
    ))
}

fn scatter_views(
    packed: Vec<StringView>,
    row_count: usize,
    validity: Option<&ValidityBitmap>,
) -> Result<Vec<StringView>, StyError> {
    let Some(bm) = validity else {
        return Ok(packed);
    };
    let (mut out, mut ci) = (try_vec(row_count)?, 0usize);
    for r in 0..row_count {
        out.push(if bm.is_valid(r) {
            ci += 1;
            packed[ci - 1]
        } else {
            StringView::EMPTY
        });
    }
    Ok(out)
}

fn decode_plain_varbytes(
    body: &[u8],
    count: usize,
    is_utf8: bool,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Result<(Vec<StringView>, BufferBackingList<'static>), StyError> {
    let (offsets, payload, _) = decode_varbytes_table(body, count, true, is_utf8)?;
    let needs_buf = offsets.windows(2).any(|w| (w[1] - w[0]) as usize > 12);
    let mut buffers = BufferBackingList::Empty;
    let buf_idx = if needs_buf {
        let mut owned = try_alloc_zeroed(payload.len())?;
        owned.copy_from_slice(payload);
        buffers
            .push(BufferBacking::from_vec_with_budget(owned, budget).ok_or(StyError::OutOfMemory)?)
    } else {
        0
    };
    let mut views = try_vec(count)?;
    for w in offsets.windows(2) {
        views.push(
            StringView::try_from_slice(&payload[w[0] as usize..w[1] as usize], buf_idx, w[0])
                .ok_or(StyError::CorruptFormat("StringView limit"))?,
        );
    }
    Ok((views, buffers))
}

fn decode_plain_page(
    body: &[u8],
    ty: &LogicalType,
    rows: PageRows,
    ctx: &mut DecodeCtx<'_>,
) -> Result<ColumnVector<'static>, StyError> {
    let n = rows.row_count;
    match ty.unwrap_dict() {
        LogicalType::List(et) => return decode_list_body(body, ty, et, rows, ctx),
        LogicalType::Struct(fs) => return decode_struct_body(body, ty, fs, rows, ctx),
        LogicalType::Variant => return decode_variant_body(body, rows, ctx.budget),
        _ => {}
    }
    let data = match PhysicalType::from_logical(ty) {
        PhysicalType::Null => ColumnData::Constant {
            value: ScalarValue::Null,
            len: n,
        },
        PhysicalType::Bool => {
            let need = align_up_usize(n.div_ceil(8), 8)?;
            let bm = decode_bitmap_strict(
                checked_subslice(body, 0, need, "Plain Bool")?,
                n,
                None,
                "Plain Bool",
            )?;
            let mut out = try_vec(n)?;
            (0..n).for_each(|r| out.push(u8::from(bm.is_valid(r))));
            ColumnData::FlatBool(out)
        }
        PhysicalType::Int32 => {
            ColumnData::FlatI32(decode_plain_nums(body, n, i32::from_le_bytes, "i32")?)
        }
        PhysicalType::Int64 => {
            ColumnData::FlatI64(decode_plain_nums(body, n, i64::from_le_bytes, "i64")?)
        }
        PhysicalType::UInt64 => {
            ColumnData::FlatU64(decode_plain_nums(body, n, u64::from_le_bytes, "u64")?)
        }
        PhysicalType::Int128 => {
            ColumnData::FlatI128(decode_plain_nums(body, n, i128::from_le_bytes, "i128")?)
        }
        PhysicalType::Float64 | PhysicalType::Float32 => {
            ColumnData::FlatF64(decode_plain_nums(body, n, f64::from_le_bytes, "f64")?)
        }
        PhysicalType::Utf8 | PhysicalType::Binary => {
            let (views, buffers) = decode_plain_varbytes(
                body,
                rows.valid_count,
                matches!(ty.unwrap_dict(), LogicalType::Utf8),
                ctx.budget,
            )?;
            ColumnData::StringView {
                views: scatter_views(views, n, rows.validity.as_ref())?,
                buffers,
            }
        }
        _ => unreachable!(),
    };
    Ok(ColumnVector::with_validity_and_absent(
        ty.clone(),
        data,
        rows.validity,
        rows.absent,
    ))
}

fn decode_embedded_page(
    frame: &[u8],
    ty: &LogicalType,
    expected_len: usize,
    ctx: &mut DecodeCtx<'_>,
) -> Result<ColumnVector<'static>, StyError> {
    let chdr = StyPageFrameHeader::decode(frame, 2, ctx.max_page_bytes)?;
    let pay = frame
        .get(PAGE_HEADER_LEN..)
        .ok_or(StyError::CorruptFormat("embedded frame"))?;
    let mut sub = Vec::new();
    ctx.depth += 1;
    let col = decode_data_page_depth(&chdr, pay, ty, None, &mut sub, ctx);
    ctx.depth -= 1;
    let col = col?;
    if col.len() != expected_len {
        return Err(StyError::CorruptFormat("embedded len mismatch"));
    }
    Ok(col)
}

fn decode_list_body(
    body: &[u8],
    ty: &LogicalType,
    elem_ty: &LogicalType,
    rows: PageRows,
    ctx: &mut DecodeCtx<'_>,
) -> Result<ColumnVector<'static>, StyError> {
    let off_b = rows
        .row_count
        .checked_add(1)
        .and_then(|n| n.checked_mul(4))
        .ok_or(StyError::AddressSpaceOverflow)?;
    let offsets = decode_le_vec(
        checked_subslice(body, 0, off_b, "List offs")?,
        u32::from_le_bytes,
    )?;
    if offsets.first().copied() != Some(0) || offsets.windows(2).any(|w| w[1] < w[0]) {
        return Err(StyError::CorruptFormat("invalid List offsets"));
    }
    let total_elems = wire_len_to_usize(u64::from(*offsets.last().unwrap_or(&0)))?;
    let lo = align_up_usize(off_b, 8)?;
    let clen = wire_len_to_usize(u64::from(read_u32_le(body, lo)?))?;
    check_all_zero(checked_subslice(body, lo + 4, 4, "List pad")?, "List pad")?;
    let values = if clen == 0 {
        if total_elems != 0 {
            return Err(StyError::CorruptFormat("missing List child"));
        }
        ColumnVector::new_empty(elem_ty.clone(), 0)
    } else {
        decode_embedded_page(
            checked_subslice(body, lo + 8, clen, "List child")?,
            elem_ty,
            total_elems,
            ctx,
        )?
    };
    Ok(ColumnVector::with_validity_and_absent(
        ty.clone(),
        ColumnData::List {
            offsets,
            values: Box::new(values),
        },
        rows.validity,
        rows.absent,
    ))
}

fn decode_struct_body(
    body: &[u8],
    ty: &LogicalType,
    schema_fields: &[(Box<str>, LogicalType)],
    rows: PageRows,
    ctx: &mut DecodeCtx<'_>,
) -> Result<ColumnVector<'static>, StyError> {
    if wire_len_to_usize(u64::from(read_u32_le(body, 0)?))? != schema_fields.len() {
        return Err(StyError::CorruptFormat("Struct field count"));
    }
    check_all_zero(checked_subslice(body, 4, 4, "Struct pad")?, "Struct pad")?;
    let (mut pos, mut fields) = (8usize, try_vec(schema_fields.len())?);
    for (nm, ft) in schema_fields {
        let flen = wire_len_to_usize(u64::from(read_u32_le(body, pos)?))?;
        check_all_zero(
            checked_subslice(body, pos + 4, 4, "Struct pad")?,
            "Struct pad",
        )?;
        let frame = checked_subslice(body, pos + 8, flen, "Struct field")?;
        fields.push((
            nm.clone(),
            decode_embedded_page(frame, ft, rows.row_count, ctx)?,
        ));
        pos = align_up_usize(pos + 8 + flen, 8)?;
    }
    Ok(ColumnVector::with_validity_and_absent(
        ty.clone(),
        ColumnData::Struct {
            fields,
            len: rows.row_count,
        },
        rows.validity,
        rows.absent,
    ))
}

fn decode_variant_body(
    body: &[u8],
    rows: PageRows,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Result<ColumnVector<'static>, StyError> {
    let mut c = LeCursor::new(body);
    let mode = c.u8()?;
    c.check_zeros(3, "Variant reserved")?;
    let mlen = wire_len_to_usize(u64::from(c.u32()?))?;
    let mslice = checked_subslice(body, 8, mlen, "Variant metadata")?;
    let voff = align_up_usize(
        8usize
            .checked_add(mlen)
            .ok_or(StyError::AddressSpaceOverflow)?,
        8,
    )?;
    let vslice = body
        .get(voff..)
        .ok_or(StyError::CorruptFormat("Variant values"))?;
    let metadata = match mode {
        0 => {
            if VariantMetadata::parse(mslice).is_none() {
                return Err(StyError::CorruptFormat("bad VariantMetadata"));
            }
            VariantMeta::from_shared(mslice)
        }
        1 => {
            let (views, buffers) = decode_plain_varbytes(mslice, rows.valid_count, false, budget)?;
            let (mut m, mut ci) = (VariantMeta::empty(), 0usize);
            for r in 0..rows.row_count {
                let rm = if rows.validity.as_ref().is_none_or(|bm| bm.is_valid(r)) {
                    ci += 1;
                    let mb = views[ci - 1].as_bytes(&buffers);
                    if VariantMetadata::parse(mb).is_none() {
                        return Err(StyError::CorruptFormat("bad row VariantMetadata"));
                    }
                    mb
                } else {
                    &VARIANT_EMPTY_METADATA[..]
                };
                m.push_row_meta(r, rm);
            }
            m
        }
        _ => return Err(StyError::CorruptFormat("Variant metadata mode")),
    };
    let (views, buffers) = decode_plain_varbytes(vslice, rows.valid_count, false, budget)?;
    let scattered = scatter_views(views, rows.row_count, rows.validity.as_ref())?;
    for (r, sv) in scattered.iter().enumerate() {
        if rows.validity.as_ref().is_none_or(|bm| bm.is_valid(r))
            && VariantRef::decode(metadata.meta_for_row(r), sv.as_bytes(&buffers)).is_none()
        {
            return Err(StyError::CorruptFormat("corrupt plain VARIANT"));
        }
    }
    Ok(ColumnVector::with_validity_and_absent(
        LogicalType::Variant,
        ColumnData::Variant(Box::new(VariantColumn {
            metadata,
            values: scattered,
            buffers,
        })),
        rows.validity,
        rows.absent,
    ))
}

// ============================================================================
// Stage0Codec::VariantShredded Wire Codec (`SVS1`)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn try_encode_shredded_variant_body(
    col: &ColumnVector<'_>,
    vc: &VariantColumn<'_>,
    start: usize,
    end: usize,
    valid_count: usize,
    collect: bool,
    out: &mut Vec<u8>,
    paths: &mut Vec<ShredPathInfo>,
) -> Result<Option<Stage0Codec>, StyError> {
    if valid_count == 0 {
        return Ok(None);
    }
    let compacted;
    let sub_vc = if start == 0 && end == vc.len() && valid_count == vc.len() {
        vc
    } else {
        let sel: Vec<u32> = (start..end)
            .filter_map(|r| col.is_valid(r).then_some(r as u32))
            .collect();
        let mut c = col.clone();
        c.compact_by_sel(&sel);
        compacted = c;
        let ColumnData::Variant(sub) = &compacted.data else {
            return Ok(None);
        };
        sub.as_ref()
    };
    let (schema, sh) = variant_shred::auto_shred_variant_column(sub_vc, &ShredConfig::default())?;
    if matches!(schema, ShredSchema::Unshredded) {
        return Ok(None);
    }
    out.extend_from_slice(&SHRED_MAGIC);
    push_le!(out, sh.root.row_count as u32, sh.metadata.len() as u32);
    out.extend_from_slice(&sh.metadata);
    encode_shredded_node(&sh.root, 0, out)?;
    if collect {
        collect_shred_paths(&sh.root, "", true, true, paths);
    }
    Ok(Some(Stage0Codec::VariantShredded))
}

fn collect_shred_paths(
    node: &ShreddedNode,
    pfx: &str,
    root: bool,
    ok: bool,
    out: &mut Vec<ShredPathInfo>,
) {
    let kind = match (root, &node.typed_value) {
        (true, _) => ShredKind::Root,
        (_, Some(ShredTypedData::Object { .. })) => ShredKind::ObjectGroup,
        (_, Some(ShredTypedData::Array { .. })) => ShredKind::Array3Level,
        _ => ShredKind::PrimitiveLeaf,
    };
    out.push(ShredPathInfo {
        path: String::from(pfx),
        kind,
        residual_all_null: ok && node.is_residual_all_null(),
    });
    match &node.typed_value {
        Some(ShredTypedData::Object { validity, fields }) => {
            let next = ok && validity.all_are_valid();
            fields.iter().for_each(|(nm, ch)| {
                collect_shred_paths(ch, &append_shred_segment(pfx, nm), false, next, out)
            });
        }
        Some(ShredTypedData::Array {
            validity, elements, ..
        }) => {
            collect_shred_paths(
                elements,
                &alloc::format!("{pfx}[]"),
                false,
                ok && validity.all_are_valid(),
                out,
            );
        }
        _ => {}
    }
}

fn enc_le<T: Copy, const N: usize>(
    vals: &[T],
    f: fn(T) -> [u8; N],
    out: &mut Vec<u8>,
) -> Result<(), StyError> {
    try_reserve_bytes(out, vals.len().saturating_mul(N))?;
    vals.iter().for_each(|&v| out.extend_from_slice(&f(v)));
    Ok(())
}

fn enc_bm(bm: &ValidityBitmap, out: &mut Vec<u8>) -> Result<(), StyError> {
    match bm.count_nulls() {
        0 => out.push(0),
        n if n == bm.len() => out.push(1),
        _ => {
            out.push(2);
            let _ = encode_bitmap_words(bm, out)?;
        }
    }
    Ok(())
}

const SIMPLE_SHRED_PRIMS: [ShredPrimType; 10] = {
    use ShredPrimType as P;
    [
        P::Bool,
        P::Int8,
        P::Int16,
        P::Int32,
        P::Int64,
        P::Float32,
        P::Float64,
        P::Date32,
        P::Utf8,
        P::Binary,
    ]
};

fn encode_shredded_node(
    node: &ShreddedNode,
    depth: usize,
    out: &mut Vec<u8>,
) -> Result<(), StyError> {
    use {ShredPrimType as P, ShredTypedData as T, TypedPrimBuf as B};
    if depth > MAX_VARIANT_DEPTH {
        return Err(StyError::CorruptFormat("shred depth"));
    }
    let tag: u8 = match &node.typed_value {
        None => 0,
        Some(T::Primitive { .. }) => 1,
        Some(T::Object { .. }) => 2,
        Some(T::Array { .. }) => 3,
    };
    out.push(u8::from(node.residual_value.is_some()) | (tag << 1));
    if let Some(res) = &node.residual_value {
        enc_bm(&res.validity, out)?;
        enc_le(&res.var.offsets, u32::to_le_bytes, out)?;
        out.extend_from_slice(&res.var.data);
    }
    match &node.typed_value {
        None => {}
        Some(T::Primitive { validity, values }) => {
            let tb = match values.prim_type {
                P::Decimal4 { scale } => [10, scale as u8, 0, 0],
                P::Decimal8 { scale } => [11, scale as u8, 0, 0],
                P::Decimal16 { scale } => [12, scale as u8, 0, 0],
                P::Timestamp64 { tz_id, unit } => {
                    let [lo, hi] = tz_id.to_le_bytes();
                    [13, unit as u8, lo, hi]
                }
                p => [
                    SIMPLE_SHRED_PRIMS.iter().position(|&q| q == p).unwrap() as u8,
                    0,
                    0,
                    0,
                ],
            };
            out.extend_from_slice(&tb);
            enc_bm(validity, out)?;
            match &values.buf {
                B::Bool(v) => {
                    let _ = encode_bitmap_fn(v.len(), |i| v[i] != 0, out)?;
                }
                B::I32(v) => enc_le(v, i32::to_le_bytes, out)?,
                B::I64(v) => enc_le(v, i64::to_le_bytes, out)?,
                B::I128(v) => enc_le(v, i128::to_le_bytes, out)?,
                B::F32(v) => enc_le(v, f32::to_le_bytes, out)?,
                B::F64(v) => enc_le(v, f64::to_le_bytes, out)?,
                B::Var(v) => {
                    enc_le(&v.offsets, u32::to_le_bytes, out)?;
                    out.extend_from_slice(&v.data);
                }
            }
        }
        Some(T::Object { validity, fields }) => {
            push_le!(out, fields.len() as u32);
            enc_bm(validity, out)?;
            for (nm, ch) in fields {
                push_le!(out, nm.len() as u32);
                out.extend_from_slice(nm.as_bytes());
                encode_shredded_node(ch, depth + 1, out)?;
            }
        }
        Some(T::Array {
            validity,
            offsets,
            elements,
        }) => {
            enc_bm(validity, out)?;
            enc_le(offsets, u32::to_le_bytes, out)?;
            encode_shredded_node(elements, depth + 1, out)?;
        }
    }
    Ok(())
}

fn shred_charge(rem: &mut usize, bytes: usize) -> Result<(), StyError> {
    *rem = rem
        .checked_sub(bytes)
        .ok_or(StyError::DecompressionBombOrMismatch("SVS1 budget"))?;
    Ok(())
}

fn decode_shred_bm(
    cur: &mut LeCursor<'_>,
    n: usize,
    rem: &mut usize,
) -> Result<ValidityBitmap, StyError> {
    let bm_b = align_up_usize(n.div_ceil(8), 8)?;
    shred_charge(rem, bm_b.max(8))?;
    match cur.u8()? {
        0 => try_bitmap_filled(n, true),
        1 => try_bitmap_filled(n, false),
        2 => decode_bitmap_strict(cur.take(bm_b, "shred bm")?, n, None, "shred bm"),
        _ => Err(StyError::CorruptFormat("shred bm mode")),
    }
}

fn decode_shred_var(
    cur: &mut LeCursor<'_>,
    n: usize,
    utf8: bool,
    rem: &mut usize,
) -> Result<VarBytesBuf, StyError> {
    let (offsets, payload, consumed) = decode_varbytes_table(cur.0, n, false, utf8)?;
    cur.0 = &cur.0[consumed..];
    shred_charge(
        rem,
        offsets
            .len()
            .saturating_mul(4)
            .saturating_add(payload.len()),
    )?;
    let mut data = try_vec(payload.len())?;
    data.extend_from_slice(payload);
    Ok(VarBytesBuf { offsets, data })
}

pub(crate) fn decode_shredded_variant(
    body: &[u8],
    expected_rows: usize,
    max_bytes: usize,
) -> Result<ShreddedVariant, StyError> {
    let (mut cur, mut rem) = (
        LeCursor::new(body),
        max_bytes.min(MAX_PAGE_UNCOMPRESSED_BYTES),
    );
    if cur.arr::<4>()? != SHRED_MAGIC || wire_len_to_usize(u64::from(cur.u32()?))? != expected_rows
    {
        return Err(StyError::CorruptFormat("invalid SVS1 header"));
    }
    let mlen = wire_len_to_usize(u64::from(cur.u32()?))?;
    let mslice = cur.take(mlen, "SVS1 metadata")?;
    shred_charge(&mut rem, mlen)?;
    let mut metadata = try_vec(mlen)?;
    metadata.extend_from_slice(mslice);
    let root = decode_shredded_node(&mut cur, expected_rows, 0, &mut rem)?;
    if cur.0.len() >= 8 {
        return Err(StyError::CorruptFormat("SVS1 trailing"));
    }
    check_all_zero(cur.0, "SVS1 pad")?;
    Ok(ShreddedVariant { metadata, root })
}

fn decode_shredded_node(
    cur: &mut LeCursor<'_>,
    n: usize,
    depth: usize,
    rem: &mut usize,
) -> Result<ShreddedNode, StyError> {
    use {ShredPrimType as P, ShredTypedData as T, TypedPrimBuf as B};
    if depth > MAX_VARIANT_DEPTH {
        return Err(StyError::CorruptFormat("shred decode depth"));
    }
    shred_charge(rem, 64)?;
    let flags = cur.u8()?;
    if (flags & !0x07) != 0 {
        return Err(StyError::InvalidReservedBytes("shred node flags"));
    }
    let residual_value = if (flags & 1) != 0 {
        let validity = decode_shred_bm(cur, n, rem)?;
        let var = decode_shred_var(cur, n, false, rem)?;
        let null_count = validity.count_nulls();
        Some(ResidualColumn {
            validity,
            var,
            null_count,
        })
    } else {
        None
    };
    let typed_value = match (flags >> 1) & 0x03 {
        0 => None,
        1 => {
            let h = cur.arr::<4>()?;
            let pt = match h[0] {
                0..=9 if h[1..4] == [0; 3] => SIMPLE_SHRED_PRIMS[usize::from(h[0])],
                10..=12 if h[2..4] == [0, 0] => [
                    P::Decimal4 { scale: h[1] as i8 },
                    P::Decimal8 { scale: h[1] as i8 },
                    P::Decimal16 { scale: h[1] as i8 },
                ][usize::from(h[0] - 10)],
                13 => P::Timestamp64 {
                    tz_id: u16::from_le_bytes([h[2], h[3]]),
                    unit: time_unit_from_u8(h[1])?,
                },
                0..=12 => return Err(StyError::InvalidReservedBytes("shred prim reserved")),
                _ => return Err(StyError::CorruptFormat("shred prim tag")),
            };
            let validity = decode_shred_bm(cur, n, rem)?;
            macro_rules! dec_p {
                ($w:expr, $f:expr) => {{
                    let b = n.checked_mul($w).ok_or(StyError::AddressSpaceOverflow)?;
                    shred_charge(rem, b)?;
                    decode_le_vec(cur.take(b, "SVS1 prim")?, $f)?
                }};
            }
            let buf = match pt {
                P::Bool => {
                    shred_charge(rem, n)?;
                    let bm = decode_bitmap_strict(
                        cur.take(align_up_usize(n.div_ceil(8), 8)?, "shred bool")?,
                        n,
                        None,
                        "shred bool",
                    )?;
                    let mut out = try_vec(n)?;
                    (0..n).for_each(|r| out.push(u8::from(bm.is_valid(r))));
                    B::Bool(out)
                }
                P::Int8 | P::Int16 | P::Int32 | P::Decimal4 { .. } | P::Date32 => {
                    B::I32(dec_p!(4, i32::from_le_bytes))
                }
                P::Int64 | P::Decimal8 { .. } | P::Timestamp64 { .. } => {
                    B::I64(dec_p!(8, i64::from_le_bytes))
                }
                P::Decimal16 { .. } => B::I128(dec_p!(16, i128::from_le_bytes)),
                P::Float32 => B::F32(dec_p!(4, f32::from_le_bytes)),
                P::Float64 => B::F64(dec_p!(8, f64::from_le_bytes)),
                P::Utf8 | P::Binary => B::Var(decode_shred_var(cur, n, pt == P::Utf8, rem)?),
            };
            Some(T::Primitive {
                validity,
                values: TypedPrimValues::new(pt, buf),
            })
        }
        2 => {
            let fcnt = wire_len_to_usize(u64::from(cur.u32()?))?;
            if fcnt > MAX_SHRED_OBJECT_FIELDS {
                return Err(StyError::CorruptFormat("shred fields OOB"));
            }
            let validity = decode_shred_bm(cur, n, rem)?;
            shred_charge(rem, fcnt.saturating_mul(16))?;
            let mut fields = try_vec(fcnt)?;
            for _ in 0..fcnt {
                let nlen = wire_len_to_usize(u64::from(cur.u32()?))?;
                let name = core::str::from_utf8(cur.take(nlen, "shred field")?)
                    .map_err(|_| StyError::CorruptFormat("shred field UTF-8"))?;
                shred_charge(rem, nlen)?;
                fields.push((
                    Box::from(name),
                    decode_shredded_node(cur, n, depth + 1, rem)?,
                ));
            }
            Some(T::Object { validity, fields })
        }
        3 => {
            let validity = decode_shred_bm(cur, n, rem)?;
            let ob = n
                .checked_add(1)
                .and_then(|x| x.checked_mul(4))
                .ok_or(StyError::AddressSpaceOverflow)?;
            shred_charge(rem, ob)?;
            let offsets = decode_le_vec(cur.take(ob, "shred arr offs")?, u32::from_le_bytes)?;
            if offsets.first().copied() != Some(0) || offsets.windows(2).any(|w| w[1] < w[0]) {
                return Err(StyError::CorruptFormat("shred arr offs"));
            }
            let elems = wire_len_to_usize(u64::from(*offsets.last().unwrap_or(&0)))?;
            shred_charge(rem, elems.saturating_mul(8))?;
            Some(T::Array {
                validity,
                offsets,
                elements: Box::new(decode_shredded_node(cur, elems, depth + 1, rem)?),
            })
        }
        _ => unreachable!(),
    };
    Ok(ShreddedNode {
        row_count: n,
        residual_value,
        typed_value,
    })
}

/// Returns `Ok(Some((shredded, outer_null_count, outer_row_count)))` (P0-7).
pub(crate) fn decode_shredded_variant_page(
    hdr: &StyPageFrameHeader,
    payload: &[u8],
    decompressor: &mut BlockDecompressor,
    scratch: &mut Vec<u8>,
    max_page_bytes: usize,
    verify_crc: bool,
) -> Result<Option<(ShreddedVariant, u32, u32)>, StyError> {
    if hdr.stage0_codec != Stage0Codec::VariantShredded || hdr.null_count == hdr.row_count {
        return Ok(None);
    }
    let (logical, pos, rows) = decode_frame_bitmaps(
        hdr,
        payload,
        decompressor,
        scratch,
        max_page_bytes,
        verify_crc,
    )?;
    let body = logical
        .get(pos..)
        .ok_or(StyError::CorruptFormat("page body OOB"))?;
    Ok(Some((
        decode_shredded_variant(body, rows.valid_count, max_page_bytes)?,
        hdr.null_count,
        hdr.row_count,
    )))
}
