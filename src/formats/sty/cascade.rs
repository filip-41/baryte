//! Two-stage `.sty` encoding cascade planner and zero-panic decoder (`MAX_CASCADE = 2`,
//! `#![forbid(unsafe_code)]`, `no_std + alloc`).

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

use crate::io::compress::{BlockDecompressor, compress_block};
use crate::model::columnar::encoding::{
    bit_width, bit_width_u32, pack32_u32, pack32_u64, unpack32_u32, unpack32_u64,
};
use crate::model::columnar::{
    BudgetAccount, BufferBacking, BufferBackingList, ColumnData, ColumnVector, DictKeys,
    LogicalType, MAX_VARIANT_DEPTH, ScalarValue, StringView, TimeUnit, ValidityBitmap,
    VariantColumn, VariantMeta,
};

use super::StyError;
use super::alp;
use super::variant_shred::{
    self, ResidualColumn, ShredConfig, ShredKind, ShredPrimType, ShredSchema, ShredTypedData,
    ShreddedNode, ShreddedVariant, TypedPrimBuf, TypedPrimValues,
};
use super::wire::{
    BlockCodec, MAX_PAGE_UNCOMPRESSED_BYTES, PageKind, Stage0Codec, StyPageFrameHeader,
    align_up_usize, check_decompression_budget, checked_subslice, compute_cascade_depth,
    compute_masked_crc, decode_le_vec, pad_to_align, page_flags, push_le, read_i128_le,
    read_u16_le, read_u32_le, read_u64_le, try_alloc_zeroed, try_reserve_bytes, try_vec,
    verify_masked_crc, wire_len_to_usize,
};

const MAX_DICT_CARDINALITY: usize = 1_048_576;
const MAX_CONTAINER_DEPTH: usize = 64;

#[derive(Debug, Clone)]
pub(crate) struct EncodedPage {
    pub(crate) header: StyPageFrameHeader,
    pub(crate) payload: Vec<u8>,
}

#[derive(Debug, Clone)]
pub(crate) struct ShredPathInfo {
    pub(crate) path: String,
    pub(crate) kind: ShredKind,
    pub(crate) residual_all_null: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct EncodedChunkPages {
    pub(crate) dict_page: Option<EncodedPage>,
    pub(crate) data_pages: Vec<EncodedPage>,
    pub(crate) variant_shred_paths: Vec<ShredPathInfo>,
}

// ============================================================================
// Validity & Absent Bitmap Helpers (LSB-First, 8B-Aligned)
// ============================================================================

fn encode_bitmap_aligned(bits: &[bool], out: &mut Vec<u8>) -> Result<u32, StyError> {
    let aligned = align_up_usize(bits.len().div_ceil(8), 8)?;
    let start = out.len();
    try_reserve_bytes(out, aligned)?;
    out.resize(start + aligned, 0);
    for (i, &b) in bits.iter().enumerate() {
        if b {
            out[start + (i >> 3)] |= 1u8 << (i & 7);
        }
    }
    u32::try_from(aligned).map_err(|_| StyError::CorruptFormat("bitmap len overflow"))
}

fn decode_bitmap_strict(
    src: &[u8],
    row_count: usize,
    expected_ones: Option<usize>,
    ctx: &'static str,
) -> Result<ValidityBitmap, StyError> {
    let expected_bytes = align_up_usize(row_count.div_ceil(8), 8)?;
    if src.len() != expected_bytes {
        return Err(StyError::CorruptFormat(ctx));
    }
    let used = row_count.div_ceil(8);
    if !row_count.is_multiple_of(8)
        && used > 0
        && (src[used - 1] & !((1u8 << (row_count & 7)) - 1)) != 0
    {
        return Err(StyError::CorruptFormat("non-zero trailing bitmap pad bits"));
    }
    if src[used..].iter().any(|&b| b != 0) {
        return Err(StyError::CorruptFormat(
            "non-zero trailing bitmap pad bytes",
        ));
    }
    let n_words = row_count.div_ceil(64);
    let mut words = try_vec(n_words)?;
    let (chunks, _) = src.as_chunks::<8>();
    let mut ones = 0usize;
    for &c in chunks.iter().take(n_words) {
        let w = u64::from_le_bytes(c);
        ones += w.count_ones() as usize;
        words.push(w);
    }
    if expected_ones.is_some_and(|exp| ones != exp) {
        return Err(StyError::CorruptFormat("bitmap popcount mismatch"));
    }
    Ok(ValidityBitmap::from_words(words, row_count))
}

fn extract_row_flags(
    col: &ColumnVector<'_>,
    start: usize,
    end: usize,
) -> (Vec<bool>, Vec<bool>, usize, bool) {
    let n = end - start;
    let (mut valid, mut absent, mut nulls, mut any_absent) =
        (Vec::with_capacity(n), Vec::with_capacity(n), 0usize, false);
    for r in start..end {
        let (v, a) = (col.is_valid(r), col.is_absent(r));
        valid.push(v);
        absent.push(a);
        nulls += usize::from(!v);
        any_absent |= a;
    }
    (valid, absent, nulls, any_absent)
}

struct FrameMeta {
    kind: PageKind,
    s0: Stage0Codec,
    s1: BlockCodec,
    stripe: u32,
    col: u32,
    first_row: u32,
    rows: u32,
    nulls: u32,
    uncomp: u32,
    val_len: u32,
    aux_off: u32,
    flags: u32,
}

fn finalize_page_frame(m: FrameMeta, logical_buf: Vec<u8>) -> Result<EncodedPage, StyError> {
    let logical_stage_len = u32::try_from(logical_buf.len())
        .map_err(|_| StyError::CorruptFormat("page len overflow"))?;
    let (stage1_codec, payload) = if m.s1 != BlockCodec::None && logical_buf.len() >= 64 {
        let mut comp = Vec::new();
        compress_block(m.s1.to_io_codec(), &logical_buf, &mut comp)?;
        if comp.len().saturating_add(comp.len() >> 4) < logical_buf.len() {
            (m.s1, comp)
        } else {
            (BlockCodec::None, logical_buf)
        }
    } else {
        (BlockCodec::None, logical_buf)
    };
    let stored_payload_len =
        u32::try_from(payload.len()).map_err(|_| StyError::CorruptFormat("stored len overflow"))?;
    let header = StyPageFrameHeader {
        page_kind: m.kind,
        cascade_depth: compute_cascade_depth(m.s0, stage1_codec),
        stage0_codec: m.s0,
        stage1_codec,
        stripe_ordinal: m.stripe,
        physical_col_id: m.col,
        first_row_in_stripe: m.first_row,
        row_count: m.rows,
        null_count: m.nulls,
        stored_payload_len,
        logical_stage_len,
        uncompressed_logical_len: m.uncomp,
        validity_byte_len: m.val_len,
        aux_buffer_offset: m.aux_off,
        page_flags: m.flags,
        payload_crc32c_masked: compute_masked_crc(&payload),
    };
    Ok(EncodedPage { header, payload })
}

// ============================================================================
// Column Chunk Encoder (Dict + Data Pages, MAX_CASCADE = 2)
// ============================================================================

pub(crate) fn encode_column_chunk(
    col: &ColumnVector<'_>,
    stripe_ordinal: u32,
    physical_col_id: u32,
    page_target_bytes: usize,
    desired_stage1: BlockCodec,
) -> Result<EncodedChunkPages, StyError> {
    let total_rows = col.len();
    if total_rows == 0 {
        return Ok(EncodedChunkPages {
            dict_page: None,
            data_pages: Vec::new(),
            variant_shred_paths: Vec::new(),
        });
    }
    if let Some(cp) = try_encode_chunk_dictionary(
        col,
        stripe_ordinal,
        physical_col_id,
        page_target_bytes,
        desired_stage1,
    )? {
        return Ok(cp);
    }
    let rows_per_page = estimate_rows_per_page(&col.logical_type, page_target_bytes).max(1);
    let (mut data_pages, mut shred_accum, mut start) = (Vec::new(), BTreeMap::new(), 0usize);
    while start < total_rows {
        let end = (start + rows_per_page).min(total_rows);
        let mut page_shred = Vec::new();
        data_pages.push(encode_data_page(
            col,
            start,
            end,
            stripe_ordinal,
            physical_col_id,
            desired_stage1,
            0,
            &mut page_shred,
        )?);
        for info in page_shred {
            let e =
                shred_accum
                    .entry(info.path)
                    .or_insert((info.kind, info.residual_all_null, 0usize));
            e.1 &= info.residual_all_null;
            e.2 += 1;
        }
        start = end;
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
    Ok(EncodedChunkPages {
        dict_page: None,
        data_pages,
        variant_shred_paths,
    })
}

fn estimate_rows_per_page(ty: &LogicalType, target_bytes: usize) -> usize {
    let row_bytes = match ty.unwrap_dict() {
        LogicalType::Null | LogicalType::Bool => 1,
        LogicalType::Int32
        | LogicalType::Date32
        | LogicalType::Decimal {
            precision: 0..=9, ..
        } => 4,
        LogicalType::Int64
        | LogicalType::UInt64
        | LogicalType::Float64
        | LogicalType::Timestamp64 { .. }
        | LogicalType::Decimal {
            precision: 10..=18, ..
        } => 8,
        LogicalType::Decimal { .. } => 16,
        LogicalType::Utf8 | LogicalType::Binary => 32,
        LogicalType::Variant | LogicalType::List(_) | LogicalType::Struct(_) => 64,
        LogicalType::Dict { .. } => 8,
    };
    (target_bytes.clamp(4096, MAX_PAGE_UNCOMPRESSED_BYTES / 2) / row_bytes).clamp(256, 65_536)
}

fn intern_dict_slice<'a>(
    b: &'a [u8],
    max_dict: usize,
    dict_map: &mut BTreeMap<&'a [u8], u32>,
    dict_vals: &mut Vec<&'a [u8]>,
    codes: &mut Vec<u32>,
) -> bool {
    let code = if let Some(&c) = dict_map.get(b) {
        c
    } else {
        if dict_vals.len() >= max_dict {
            return false;
        }
        let c = dict_vals.len() as u32;
        dict_map.insert(b, c);
        dict_vals.push(b);
        c
    };
    codes.push(code);
    true
}

fn init_page_flags_and_bitmaps(
    valid_bits: &[bool],
    absent_bits: &[bool],
    nulls: usize,
    any_absent: bool,
    logical: &mut Vec<u8>,
) -> Result<(u32, u32), StyError> {
    let mut flags = if any_absent {
        page_flags::HAS_ABSENT_BITMAP
    } else {
        0
    };
    let val_len = if nulls == 0 {
        flags |= page_flags::NO_NULLS;
        0
    } else if nulls == valid_bits.len() {
        flags |= page_flags::ALL_NULL;
        0
    } else {
        encode_bitmap_aligned(valid_bits, logical)?
    };
    if any_absent {
        let _ = encode_bitmap_aligned(absent_bits, logical)?;
    }
    Ok((flags, val_len))
}

fn try_encode_chunk_dictionary(
    col: &ColumnVector<'_>,
    stripe_ordinal: u32,
    physical_col_id: u32,
    page_target_bytes: usize,
    desired_stage1: BlockCodec,
) -> Result<Option<EncodedChunkPages>, StyError> {
    let n = col.len();
    if n < 32
        || !matches!(
            col.logical_type.unwrap_dict(),
            LogicalType::Utf8 | LogicalType::Binary
        )
    {
        return Ok(None);
    }
    let (mut dict_map, mut dict_vals, mut codes) = (BTreeMap::new(), Vec::new(), try_vec(n)?);
    let max_dict = (n / 2).clamp(1, 65_535);
    match &col.data {
        ColumnData::StringView { views, buffers } => {
            for (r, sv) in views.iter().enumerate() {
                if col.is_valid(r)
                    && !intern_dict_slice(
                        sv.as_bytes(buffers),
                        max_dict,
                        &mut dict_map,
                        &mut dict_vals,
                        &mut codes,
                    )
                {
                    return Ok(None);
                }
            }
        }
        ColumnData::Dictionary { keys, values } => {
            let ColumnData::StringView { views, buffers } = &values.data else {
                return Ok(None);
            };
            for r in 0..n {
                if col.is_valid(r)
                    && !intern_dict_slice(
                        views[keys.get(r)].as_bytes(buffers),
                        max_dict,
                        &mut dict_map,
                        &mut dict_vals,
                        &mut codes,
                    )
                {
                    return Ok(None);
                }
            }
        }
        _ => return Ok(None),
    }
    if dict_vals.len() <= 1 {
        return Ok(None);
    }

    let (dict_buf, dict_aux_off, dict_raw_len) = encode_plain_varbytes_slices(&dict_vals)?;
    let dict_card = dict_vals.len() as u32;
    let dict_page = finalize_page_frame(
        FrameMeta {
            kind: PageKind::Dict,
            s0: Stage0Codec::Plain,
            s1: desired_stage1,
            stripe: stripe_ordinal,
            col: physical_col_id,
            first_row: 0,
            rows: dict_card,
            nulls: 0,
            uncomp: dict_raw_len,
            val_len: 0,
            aux_off: dict_aux_off,
            flags: page_flags::NO_NULLS,
        },
        dict_buf,
    )?;

    let index_bw = bit_width_u32(dict_card.saturating_sub(1));
    let rows_per_page = (page_target_bytes / 4).clamp(1024, 65_536);
    let (mut data_pages, mut start, mut code_cur) = (Vec::new(), 0usize, 0usize);
    while start < n {
        let end = (start + rows_per_page).min(n);
        let (valid_bits, absent_bits, nulls, any_absent) = extract_row_flags(col, start, end);
        let valid_n = (end - start) - nulls;
        let page_codes = &codes[code_cur..code_cur + valid_n];
        code_cur += valid_n;
        let mut logical = Vec::new();
        let (flags, val_len) = init_page_flags_and_bitmaps(
            &valid_bits,
            &absent_bits,
            nulls,
            any_absent,
            &mut logical,
        )?;
        let (s0, ulen) = if nulls == end - start {
            (Stage0Codec::Plain, logical.len() as u32)
        } else {
            push_le!(logical, valid_n as u32, dict_card);
            logical.push(index_bw);
            logical.extend_from_slice(&[0u8; 7]);
            pack_u32_groups(page_codes, index_bw, &mut logical)?;
            pad_to_align(&mut logical, 8)?;
            (
                Stage0Codec::Dictionary,
                u32::try_from(logical.len().max((end - start).saturating_mul(4)))
                    .unwrap_or(u32::MAX),
            )
        };
        data_pages.push(finalize_page_frame(
            FrameMeta {
                kind: PageKind::Data,
                s0,
                s1: desired_stage1,
                stripe: stripe_ordinal,
                col: physical_col_id,
                first_row: start as u32,
                rows: (end - start) as u32,
                nulls: nulls as u32,
                uncomp: ulen,
                val_len,
                aux_off: 0,
                flags,
            },
            logical,
        )?);
        start = end;
    }
    Ok(Some(EncodedChunkPages {
        dict_page: Some(dict_page),
        data_pages,
        variant_shred_paths: Vec::new(),
    }))
}

#[allow(clippy::too_many_arguments)]
fn encode_data_page(
    col: &ColumnVector<'_>,
    start: usize,
    end: usize,
    stripe_ordinal: u32,
    physical_col_id: u32,
    desired_stage1: BlockCodec,
    depth: usize,
    shred_paths_out: &mut Vec<ShredPathInfo>,
) -> Result<EncodedPage, StyError> {
    if depth > MAX_CONTAINER_DEPTH {
        return Err(StyError::CorruptFormat("container nesting depth exceeded"));
    }
    let n = end - start;
    let row_count = u32::try_from(n).map_err(|_| StyError::CorruptFormat("row_count overflow"))?;
    let (valid_bits, absent_bits, nulls, any_absent) = extract_row_flags(col, start, end);
    let mut logical = Vec::new();
    let (mut flags, val_len) =
        init_page_flags_and_bitmaps(&valid_bits, &absent_bits, nulls, any_absent, &mut logical)?;
    if nulls == n {
        return finalize_page_frame(
            FrameMeta {
                kind: PageKind::Data,
                s0: Stage0Codec::Plain,
                s1: BlockCodec::None,
                stripe: stripe_ordinal,
                col: physical_col_id,
                first_row: start as u32,
                rows: row_count,
                nulls: row_count,
                uncomp: logical.len() as u32,
                val_len: 0,
                aux_off: 0,
                flags,
            },
            logical,
        );
    }

    let mut aux_off = 0u32;
    macro_rules! enc_int {
        ($v:expr, $w:expr, $signed:expr, $conv:expr) => {{
            flags |= page_flags::DENSE_NULL_SLOTS;
            let vals: Vec<u64> = $v[start..end]
                .iter()
                .enumerate()
                .map(|(i, &x)| if valid_bits[i] { $conv(x) } else { 0 })
                .collect();
            (
                encode_int_stage0(&vals, $w, $signed, &valid_bits, &mut logical)?,
                n.saturating_mul($w as usize).max(logical.len()) as u32,
            )
        }};
    }
    let (s0, uncomp_len) = match &col.data {
        ColumnData::FlatBool(v) => {
            flags |= page_flags::DENSE_NULL_SLOTS;
            let bits: Vec<bool> = v[start..end]
                .iter()
                .enumerate()
                .map(|(i, &b)| valid_bits[i] && b != 0)
                .collect();
            let _ = encode_bitmap_aligned(&bits, &mut logical)?;
            (Stage0Codec::Plain, logical.len().max(n) as u32)
        }
        ColumnData::FlatI32(v) => enc_int!(v, 4, true, |x: i32| x as i64 as u64),
        ColumnData::FlatI64(v) => enc_int!(v, 8, true, |x: i64| x as u64),
        ColumnData::FlatU64(v) => enc_int!(v, 8, false, |x: u64| x),
        ColumnData::FlatI128(v) => {
            flags |= page_flags::DENSE_NULL_SLOTS;
            try_reserve_bytes(&mut logical, n.saturating_mul(16))?;
            for (i, &val) in v[start..end].iter().enumerate() {
                push_le!(logical, if valid_bits[i] { val } else { 0i128 });
            }
            (Stage0Codec::Plain, logical.len() as u32)
        }
        ColumnData::FlatF64(v) => {
            flags |= page_flags::DENSE_NULL_SLOTS;
            let anchor = v[start..end]
                .iter()
                .enumerate()
                .find(|&(i, &x)| {
                    valid_bits[i] && x.is_finite() && x.to_bits() != (-0.0f64).to_bits()
                })
                .map_or(0.0, |(_, &x)| x);
            let dense: Vec<f64> = v[start..end]
                .iter()
                .enumerate()
                .map(|(i, &val)| if valid_bits[i] { val } else { anchor })
                .collect();
            let plain_bytes = n.saturating_mul(8);
            let mut alp_buf = Vec::new();
            if n >= 8
                && let Ok(scheme) = alp::encode_auto_f64(&dense, &mut alp_buf)
                && alp_buf.len() < plain_bytes
            {
                logical.extend_from_slice(&alp_buf);
                let s0 = if scheme == alp::AlpScheme::Alp {
                    Stage0Codec::Alp
                } else {
                    Stage0Codec::AlpRd
                };
                (s0, plain_bytes.max(logical.len()) as u32)
            } else {
                enc_le(&dense, f64::to_le_bytes, &mut logical)?;
                (Stage0Codec::Plain, logical.len() as u32)
            }
        }
        ColumnData::StringView { views, buffers } => {
            let mut slices = try_vec(n - nulls)?;
            for (i, sv) in views[start..end].iter().enumerate() {
                if valid_bits[i] {
                    slices.push(sv.as_bytes(buffers));
                }
            }
            if let Some(c) = try_encode_run_end_bytes(&slices, &mut logical)? {
                (c, logical.len() as u32)
            } else {
                let pfx = logical.len();
                let (vb, rel_aux, raw_len) = encode_plain_varbytes_slices(&slices)?;
                aux_off = u32::try_from(pfx + rel_aux as usize)
                    .map_err(|_| StyError::CorruptFormat("aux_buffer_offset overflow"))?;
                logical.extend_from_slice(&vb);
                (Stage0Codec::Plain, raw_len.max(logical.len() as u32))
            }
        }
        ColumnData::Constant { value, .. } => {
            encode_constant_scalar(value, &mut logical)?;
            (Stage0Codec::Constant, logical.len() as u32)
        }
        ColumnData::Dictionary { .. } => {
            let flat = flatten_dict_slice(col, start, end)?;
            return encode_data_page(
                &flat,
                0,
                flat.len(),
                stripe_ordinal,
                physical_col_id,
                desired_stage1,
                depth + 1,
                shred_paths_out,
            );
        }
        ColumnData::List { offsets, values } => {
            encode_list_body(
                offsets,
                values,
                start,
                end,
                &valid_bits,
                desired_stage1,
                depth,
                &mut logical,
            )?;
            (Stage0Codec::Plain, logical.len() as u32)
        }
        ColumnData::Struct { fields, .. } => {
            encode_struct_body(fields, start, end, desired_stage1, depth, &mut logical)?;
            (Stage0Codec::Plain, logical.len() as u32)
        }
        ColumnData::Variant(vc) => {
            if let Some(s0) = try_encode_shredded_variant_body(
                col,
                vc,
                start,
                end,
                &valid_bits,
                depth == 0,
                &mut logical,
                shred_paths_out,
            )? {
                (s0, logical.len() as u32)
            } else {
                encode_variant_body(vc, start, end, &valid_bits, &mut logical)?;
                (Stage0Codec::Plain, logical.len() as u32)
            }
        }
    };
    pad_to_align(&mut logical, 8)?;
    finalize_page_frame(
        FrameMeta {
            kind: PageKind::Data,
            s0,
            s1: desired_stage1,
            stripe: stripe_ordinal,
            col: physical_col_id,
            first_row: start as u32,
            rows: row_count,
            nulls: nulls as u32,
            uncomp: uncomp_len.max(logical.len() as u32),
            val_len,
            aux_off,
            flags,
        },
        logical,
    )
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
        .then(|| ValidityBitmap::all_valid(n));
    let mut abs_bm = col.absent().is_some().then(|| ValidityBitmap::all_null(n));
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
            Some(ValidityBitmap::all_null(n)),
            abs_bm.map(Box::new),
        ));
    }
    let mut flat = (**values).clone();
    flat.compact_by_sel(&sel);
    flat.set_validity_and_absent(val_bm, abs_bm.map(Box::new));
    Ok(flat.into_owned())
}

// ============================================================================
// Integer Stage-0 Planner: Plain / BitPackFoR / DeltaBitPackFoR / RunEnd
// ============================================================================

fn encode_int_stage0(
    vals: &[u64],
    phys_w: u8,
    signed: bool,
    valid_bits: &[bool],
    out: &mut Vec<u8>,
) -> Result<Stage0Codec, StyError> {
    let (n, plain_bytes) = (vals.len(), vals.len() * usize::from(phys_w));
    if valid_bits.iter().all(|&b| b) && n >= 16 {
        let runs = 1 + vals.windows(2).filter(|w| w[0] != w[1]).count();
        let end_w = if n <= u16::MAX as usize { 2 } else { 4 };
        if (16 + runs * (end_w + usize::from(phys_w))).saturating_mul(2) <= plain_bytes {
            encode_run_end_ints(vals, phys_w, out)?;
            return Ok(Stage0Codec::RunEnd);
        }
    }
    let anchor = valid_bits.iter().position(|&b| b).map_or(0, |i| vals[i]);
    let mut dense = try_vec(n)?;
    for (i, &v) in vals.iter().enumerate() {
        dense.push(if valid_bits[i] { v } else { anchor });
    }
    let (for_base, for_bw) = compute_for_params(&dense, phys_w, signed);
    let for_bytes = 24 + n.div_ceil(32) * usize::from(for_bw) * 4;
    let (delta_base, delta_min, delta_bw) = compute_delta_params(&dense, phys_w);
    let delta_bytes = if n <= 1 {
        24
    } else {
        24 + (n - 1).div_ceil(32) * usize::from(delta_bw) * 4
    };

    if delta_bytes < for_bytes && delta_bytes < plain_bytes {
        out.extend_from_slice(&[if phys_w == 4 { 3 } else { 1 }, delta_bw, phys_w, 0]);
        push_le!(out, n as u32, delta_min, delta_base);
        if n > 1 {
            let mut deltas = try_vec(n - 1)?;
            for w in dense.windows(2) {
                let d = if phys_w == 4 {
                    u64::from(
                        (w[1] as u32)
                            .wrapping_sub(w[0] as u32)
                            .wrapping_sub(delta_min as u32),
                    )
                } else {
                    w[1].wrapping_sub(w[0]).wrapping_sub(delta_min)
                };
                deltas.push(d);
            }
            pack_u64_groups(&deltas, delta_bw, out)?;
        }
        return Ok(Stage0Codec::DeltaBitPackFoR);
    }
    if for_bytes < plain_bytes {
        out.extend_from_slice(&[if phys_w == 4 { 2 } else { 0 }, for_bw, phys_w, 0]);
        push_le!(out, n as u32, for_base, 0u64);
        let mut shifted = try_vec(n)?;
        for &v in &dense {
            shifted.push(if phys_w == 4 {
                u64::from((v as u32).wrapping_sub(for_base as u32))
            } else {
                v.wrapping_sub(for_base)
            });
        }
        pack_u64_groups(&shifted, for_bw, out)?;
        return Ok(Stage0Codec::BitPackFoR);
    }
    try_reserve_bytes(out, plain_bytes)?;
    for &v in &dense {
        if phys_w == 4 {
            push_le!(out, v as u32);
        } else {
            push_le!(out, v);
        }
    }
    Ok(Stage0Codec::Plain)
}

fn compute_for_params(vals: &[u64], phys_w: u8, signed: bool) -> (u64, u8) {
    if vals.is_empty() {
        return (0, 0);
    }
    if phys_w == 4 {
        let (lo, hi) = vals.iter().fold((i32::MAX, i32::MIN), |(a, b), &v| {
            (a.min(v as i32), b.max(v as i32))
        });
        (
            u64::from(lo as u32),
            bit_width_u32((hi as u32).wrapping_sub(lo as u32)),
        )
    } else if signed {
        let (lo, hi) = vals.iter().fold((i64::MAX, i64::MIN), |(a, b), &v| {
            (a.min(v as i64), b.max(v as i64))
        });
        (lo as u64, bit_width((hi as u64).wrapping_sub(lo as u64)))
    } else {
        let (lo, hi) = vals
            .iter()
            .fold((u64::MAX, 0u64), |(a, b), &v| (a.min(v), b.max(v)));
        (lo, bit_width(hi - lo))
    }
}

fn compute_delta_params(vals: &[u64], phys_w: u8) -> (u64, u64, u8) {
    if vals.len() <= 1 {
        return (vals.first().copied().unwrap_or(0), 0, 0);
    }
    if phys_w == 4 {
        let (lo, hi) = vals.windows(2).fold((i32::MAX, i32::MIN), |(a, b), w| {
            let d = (w[1] as i32).wrapping_sub(w[0] as i32);
            (a.min(d), b.max(d))
        });
        (
            u64::from(vals[0] as u32),
            u64::from(lo as u32),
            bit_width_u32((hi as u32).wrapping_sub(lo as u32)),
        )
    } else {
        let (lo, hi) = vals.windows(2).fold((i64::MAX, i64::MIN), |(a, b), w| {
            let d = (w[1] as i64).wrapping_sub(w[0] as i64);
            (a.min(d), b.max(d))
        });
        (
            vals[0],
            lo as u64,
            bit_width((hi as u64).wrapping_sub(lo as u64)),
        )
    }
}

macro_rules! impl_bitpack_groups {
    ($pack_fn:ident, $unpack_fn:ident, $ty:ty, $max_bw:expr, $buf_len:expr, $p32:ident, $u32:ident) => {
        fn $pack_fn(vals: &[$ty], bw: u8, out: &mut Vec<u8>) -> Result<(), StyError> {
            if vals.is_empty() || bw == 0 {
                return Ok(());
            }
            let grp_bytes = usize::from(bw) * 4;
            try_reserve_bytes(
                out,
                vals.len()
                    .div_ceil(32)
                    .checked_mul(grp_bytes)
                    .ok_or(StyError::AddressSpaceOverflow)?,
            )?;
            let (mut tmp_in, mut tmp_out) = ([0 as $ty; 32], [0u8; $buf_len]);
            let (chunks, rem) = vals.as_chunks::<32>();
            for ch in chunks {
                $p32(ch, bw, &mut tmp_out[..grp_bytes]);
                out.extend_from_slice(&tmp_out[..grp_bytes]);
            }
            if !rem.is_empty() {
                tmp_in[..rem.len()].copy_from_slice(rem);
                $p32(&tmp_in, bw, &mut tmp_out[..grp_bytes]);
                out.extend_from_slice(&tmp_out[..grp_bytes]);
            }
            Ok(())
        }
        fn $unpack_fn(src: &[u8], count: usize, bw: u8) -> Result<Vec<$ty>, StyError> {
            if bw > $max_bw {
                return Err(StyError::CorruptFormat("bit_width exceeds type width"));
            }
            let mut out = try_vec(count)?;
            if bw == 0 {
                out.resize(count, 0);
                return Ok(out);
            }
            let (groups, grp_bytes) = (count.div_ceil(32), usize::from(bw) * 4);
            if src.len()
                < groups
                    .checked_mul(grp_bytes)
                    .ok_or(StyError::AddressSpaceOverflow)?
            {
                return Err(StyError::CorruptFormat("truncated bitpacked stream"));
            }
            let mut tmp = [0 as $ty; 32];
            for g in 0..groups {
                $u32(&src[g * grp_bytes..(g + 1) * grp_bytes], bw, &mut tmp);
                out.extend_from_slice(&tmp[..(count - g * 32).min(32)]);
            }
            Ok(out)
        }
    };
}

impl_bitpack_groups!(
    pack_u32_groups,
    unpack_u32_groups,
    u32,
    32,
    128,
    pack32_u32,
    unpack32_u32
);
impl_bitpack_groups!(
    pack_u64_groups,
    unpack_u64_groups,
    u64,
    64,
    256,
    pack32_u64,
    unpack32_u64
);

// ============================================================================
// RunEnd, VarBytes, Constant, List, Struct, Variant Encoders
// ============================================================================

fn write_run_ends(ends: &[u32], logical_len: usize, out: &mut Vec<u8>) -> Result<(), StyError> {
    let end_w: u8 = if logical_len <= u16::MAX as usize {
        2
    } else {
        4
    };
    push_le!(out, ends.len() as u32, logical_len as u32);
    out.push(end_w);
    out.extend_from_slice(&[0u8; 7]);
    for &e in ends {
        if end_w == 2 {
            push_le!(out, e as u16);
        } else {
            push_le!(out, e);
        }
    }
    pad_to_align(out, 8)
}

fn encode_run_end_ints(vals: &[u64], phys_w: u8, out: &mut Vec<u8>) -> Result<(), StyError> {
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
    for &v in &rvals {
        if phys_w == 4 {
            push_le!(out, v as u32);
        } else {
            push_le!(out, v);
        }
    }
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
    out.extend_from_slice(&encode_plain_varbytes_slices(&rvals)?.0);
    Ok(Some(Stage0Codec::RunEnd))
}

fn encode_plain_varbytes_slices(slices: &[&[u8]]) -> Result<(Vec<u8>, u32, u32), StyError> {
    let off_bytes = slices
        .len()
        .checked_add(1)
        .and_then(|n| n.checked_mul(4))
        .ok_or(StyError::AddressSpaceOverflow)?;
    let aux_off = align_up_usize(off_bytes, 8)?;
    let pay_len: usize = slices
        .iter()
        .try_fold(0usize, |a, s| a.checked_add(s.len()))
        .ok_or(StyError::AddressSpaceOverflow)?;
    let total = aux_off
        .checked_add(pay_len)
        .ok_or(StyError::AddressSpaceOverflow)?;
    let mut out = try_vec(total)?;
    let mut cur = 0u32;
    push_le!(out, 0u32);
    for s in slices {
        cur = cur
            .checked_add(
                u32::try_from(s.len()).map_err(|_| StyError::CorruptFormat("str overflow"))?,
            )
            .ok_or(StyError::CorruptFormat("varbytes offset overflow"))?;
        push_le!(out, cur);
    }
    out.resize(aux_off, 0);
    for s in slices {
        out.extend_from_slice(s);
    }
    Ok((
        out,
        u32::try_from(aux_off).map_err(|_| StyError::CorruptFormat("aux_off overflow"))?,
        u32::try_from(total).map_err(|_| StyError::CorruptFormat("varbytes len overflow"))?,
    ))
}

fn push_const_blob(tag: u8, b: &[u8], out: &mut Vec<u8>) -> Result<(), StyError> {
    out.push(tag);
    push_le!(
        out,
        u32::try_from(b.len()).map_err(|_| StyError::CorruptFormat("const blob overflow"))?
    );
    out.extend_from_slice(b);
    Ok(())
}

fn encode_constant_scalar(val: &ScalarValue, out: &mut Vec<u8>) -> Result<(), StyError> {
    macro_rules! tag_le {
        ($t:expr, $($v:expr),+) => {{ out.push($t); push_le!(out, $($v),+); }};
    }
    match val {
        ScalarValue::Null => out.push(0),
        ScalarValue::Absent => out.push(1),
        ScalarValue::Bool(b) => out.extend_from_slice(&[2, u8::from(*b)]),
        ScalarValue::Int32(x) => tag_le!(3, *x),
        ScalarValue::Int64(x) => tag_le!(4, *x),
        ScalarValue::UInt64(x) => tag_le!(5, *x),
        ScalarValue::Int128(x) => tag_le!(6, *x),
        ScalarValue::Float64(x) => tag_le!(7, *x),
        ScalarValue::Date32(x) => tag_le!(8, *x),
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
        ScalarValue::Utf8(s) => push_const_blob(11, s.as_bytes(), out)?,
        ScalarValue::Binary(b) => push_const_blob(12, b, out)?,
        ScalarValue::Variant(b) => push_const_blob(13, b, out)?,
        ScalarValue::List(_) | ScalarValue::Struct(_) => {
            return Err(StyError::UnsupportedCapability("constant nested"));
        }
    }
    Ok(())
}

fn decode_constant_scalar(src: &[u8]) -> Result<ScalarValue, StyError> {
    let &tag = src
        .first()
        .ok_or(StyError::CorruptFormat("empty constant scalar"))?;
    let read_blob = || -> Result<&[u8], StyError> {
        let len = wire_len_to_usize(u64::from(read_u32_le(src, 1)?))?;
        checked_subslice(src, 5, len, "truncated constant blob")
    };
    match tag {
        0 => Ok(ScalarValue::Null),
        1 => Ok(ScalarValue::Absent),
        2 => Ok(ScalarValue::Bool(
            *src.get(1)
                .ok_or(StyError::CorruptFormat("trunc const bool"))?
                != 0,
        )),
        3 => Ok(ScalarValue::Int32(read_u32_le(src, 1)? as i32)),
        4 => Ok(ScalarValue::Int64(read_u64_le(src, 1)? as i64)),
        5 => Ok(ScalarValue::UInt64(read_u64_le(src, 1)?)),
        6 => Ok(ScalarValue::Int128(read_i128_le(src, 1)?)),
        7 => Ok(ScalarValue::Float64(f64::from_bits(read_u64_le(src, 1)?))),
        8 => Ok(ScalarValue::Date32(read_u32_le(src, 1)? as i32)),
        9 => {
            let unit = match *src.get(1).ok_or(StyError::CorruptFormat("trunc ts unit"))? {
                0 => TimeUnit::Second,
                1 => TimeUnit::Millisecond,
                2 => TimeUnit::Microsecond,
                3 => TimeUnit::Nanosecond,
                _ => return Err(StyError::CorruptFormat("invalid ts unit")),
            };
            Ok(ScalarValue::Timestamp64 {
                ticks: read_u64_le(src, 4)? as i64,
                tz_id: read_u16_le(src, 2)?,
                unit,
            })
        }
        10 => Ok(ScalarValue::Decimal128 {
            precision: *src.get(1).ok_or(StyError::CorruptFormat("trunc dec"))?,
            scale: *src.get(2).ok_or(StyError::CorruptFormat("trunc dec"))? as i8,
            value: read_i128_le(src, 3)?,
        }),
        11 => Ok(ScalarValue::Utf8(String::from(
            core::str::from_utf8(read_blob()?)
                .map_err(|_| StyError::CorruptFormat("bad const utf8"))?,
        ))),
        12 => Ok(ScalarValue::Binary(read_blob()?.to_vec())),
        13 => Ok(ScalarValue::Variant(read_blob()?.to_vec())),
        _ => Err(StyError::CorruptFormat("unknown constant scalar tag")),
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_list_body(
    offsets: &[u32],
    values: &ColumnVector<'_>,
    start: usize,
    end: usize,
    valid_bits: &[bool],
    desired_stage1: BlockCodec,
    depth: usize,
    out: &mut Vec<u8>,
) -> Result<(), StyError> {
    let (elem_start, elem_end) = (offsets[start] as usize, offsets[end] as usize);
    let mut cur = 0u32;
    push_le!(out, 0u32);
    for (i, r) in (start..end).enumerate() {
        let len = if valid_bits[i] {
            offsets[r + 1].saturating_sub(offsets[r])
        } else {
            0
        };
        cur = cur
            .checked_add(len)
            .ok_or(StyError::CorruptFormat("list offset overflow"))?;
        push_le!(out, cur);
    }
    pad_to_align(out, 8)?;
    if elem_start < elem_end && cur > 0 {
        let mut child_shred = Vec::new();
        let cp = if (cur as usize) == (elem_end - elem_start) {
            encode_data_page(
                values,
                elem_start,
                elem_end,
                0,
                0,
                desired_stage1,
                depth + 1,
                &mut child_shred,
            )?
        } else {
            let mut sel = try_vec(cur as usize)?;
            for (i, r) in (start..end).enumerate() {
                if valid_bits[i] {
                    sel.extend(offsets[r]..offsets[r + 1]);
                }
            }
            let mut compacted = values.clone();
            compacted.compact_by_sel(&sel);
            encode_data_page(
                &compacted,
                0,
                compacted.len(),
                0,
                0,
                desired_stage1,
                depth + 1,
                &mut child_shred,
            )?
        };
        let hdr = cp.header.encode();
        push_le!(out, (hdr.len() + cp.payload.len()) as u32, 0u32);
        out.extend_from_slice(&hdr);
        out.extend_from_slice(&cp.payload);
    } else {
        push_le!(out, 0u32, 0u32);
    }
    Ok(())
}

fn encode_struct_body(
    fields: &[(Box<str>, ColumnVector<'_>)],
    start: usize,
    end: usize,
    desired_stage1: BlockCodec,
    depth: usize,
    out: &mut Vec<u8>,
) -> Result<(), StyError> {
    push_le!(out, fields.len() as u32, 0u32);
    let mut field_shred = Vec::new();
    for (_, fcol) in fields {
        field_shred.clear();
        let fp = encode_data_page(
            fcol,
            start,
            end,
            0,
            0,
            desired_stage1,
            depth + 1,
            &mut field_shred,
        )?;
        let hdr = fp.header.encode();
        push_le!(out, (hdr.len() + fp.payload.len()) as u32, 0u32);
        out.extend_from_slice(&hdr);
        out.extend_from_slice(&fp.payload);
        pad_to_align(out, 8)?;
    }
    Ok(())
}

fn encode_variant_body(
    vc: &VariantColumn<'_>,
    start: usize,
    end: usize,
    valid_bits: &[bool],
    out: &mut Vec<u8>,
) -> Result<(), StyError> {
    let (mut val_slices, mut meta_slices, mut uniform, mut is_uniform) =
        (Vec::new(), Vec::new(), None, true);
    for (i, r) in (start..end).enumerate() {
        if !valid_bits[i] {
            continue;
        }
        let m = vc.metadata.meta_for_row(r);
        if let Some(prev) = uniform {
            is_uniform &= prev == m;
        } else {
            uniform = Some(m);
        }
        meta_slices.push(m);
        val_slices.push(vc.values[r].as_bytes(&vc.buffers));
    }
    if is_uniform {
        let m = uniform.unwrap_or(&crate::model::columnar::VARIANT_EMPTY_METADATA);
        out.extend_from_slice(&[0, 0, 0, 0]);
        push_le!(out, m.len() as u32);
        out.extend_from_slice(m);
    } else {
        let mb = encode_plain_varbytes_slices(&meta_slices)?.0;
        out.extend_from_slice(&[1, 0, 0, 0]);
        push_le!(out, mb.len() as u32);
        out.extend_from_slice(&mb);
    }
    pad_to_align(out, 8)?;
    out.extend_from_slice(&encode_plain_varbytes_slices(&val_slices)?.0);
    Ok(())
}

// ============================================================================
// Zero-Panic Page Decoder
// ============================================================================

pub(crate) fn decode_dict_page(
    hdr: &StyPageFrameHeader,
    payload: &[u8],
    value_type: &LogicalType,
    decompressor: &mut BlockDecompressor,
    budget: Option<&Arc<dyn BudgetAccount>>,
    max_page_bytes: usize,
) -> Result<Arc<ColumnVector<'static>>, StyError> {
    if hdr.page_kind != PageKind::Dict {
        return Err(StyError::CorruptFormat("expected PageKind::Dict"));
    }
    let d_card = wire_len_to_usize(u64::from(hdr.row_count))?;
    if d_card == 0 || d_card > MAX_DICT_CARDINALITY {
        return Err(StyError::CorruptFormat("invalid dict page cardinality"));
    }
    let logical = decompress_page_stage1(hdr, payload, decompressor, max_page_bytes)?;
    Ok(Arc::new(decode_plain_varbytes_column(
        &logical,
        d_card,
        value_type.unwrap_dict(),
        None,
        None,
        budget,
    )?))
}

struct DecodeCtx<'a> {
    decompressor: &'a mut BlockDecompressor,
    budget: Option<&'a Arc<dyn BudgetAccount>>,
    max_page_bytes: usize,
    verify_crc: bool,
    depth: usize,
}

struct PageRows {
    row_count: usize,
    valid_count: usize,
    validity: Option<ValidityBitmap>,
    absent: Option<Box<ValidityBitmap>>,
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_data_page(
    hdr: &StyPageFrameHeader,
    payload: &[u8],
    logical_type: &LogicalType,
    dict_values: Option<&Arc<ColumnVector<'static>>>,
    decompressor: &mut BlockDecompressor,
    budget: Option<&Arc<dyn BudgetAccount>>,
    max_page_bytes: usize,
    verify_crc: bool,
) -> Result<ColumnVector<'static>, StyError> {
    let mut ctx = DecodeCtx {
        decompressor,
        budget,
        max_page_bytes,
        verify_crc,
        depth: 0,
    };
    decode_data_page_depth(hdr, payload, logical_type, dict_values, &mut ctx)
}

fn decode_page_frame_header_and_bitmaps(
    hdr: &StyPageFrameHeader,
    payload: &[u8],
    decompressor: &mut BlockDecompressor,
    max_page_bytes: usize,
    verify_crc: bool,
) -> Result<(Vec<u8>, usize, PageRows), StyError> {
    if hdr.page_kind != PageKind::Data
        || payload.len() != wire_len_to_usize(u64::from(hdr.stored_payload_len))?
    {
        return Err(StyError::CorruptFormat(
            "invalid Data page kind or payload len",
        ));
    }
    if verify_crc {
        verify_masked_crc(payload, hdr.payload_crc32c_masked, "page payload")?;
    }
    let logical = decompress_page_stage1(hdr, payload, decompressor, max_page_bytes)?;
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
        Some(ValidityBitmap::all_null(row_count))
    } else {
        let vl = wire_len_to_usize(u64::from(hdr.validity_byte_len))?;
        pos = vl;
        Some(decode_bitmap_strict(
            checked_subslice(&logical, 0, vl, "truncated validity bitmap")?,
            row_count,
            Some(valid_count),
            "validity bitmap mismatch",
        )?)
    };
    let absent = if (hdr.page_flags & page_flags::HAS_ABSENT_BITMAP) != 0 {
        let al = align_up_usize(row_count.div_ceil(8), 8)?;
        let ab = decode_bitmap_strict(
            checked_subslice(&logical, pos, al, "truncated absent bitmap")?,
            row_count,
            None,
            "absent bitmap mismatch",
        )?;
        pos += al;
        if let Some(ref vb) = validity {
            if (0..row_count).any(|r| ab.is_valid(r) && vb.is_valid(r)) {
                return Err(StyError::CorruptFormat("absent row marked valid"));
            }
        } else if ab.count_valid() > 0 {
            return Err(StyError::CorruptFormat("absent row when null_count == 0"));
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
    logical_type: &LogicalType,
    dict_values: Option<&Arc<ColumnVector<'static>>>,
    ctx: &mut DecodeCtx<'_>,
) -> Result<ColumnVector<'static>, StyError> {
    if ctx.depth > MAX_CONTAINER_DEPTH {
        return Err(StyError::CorruptFormat("container decode depth exceeded"));
    }
    let (logical, pos, rows) = decode_page_frame_header_and_bitmaps(
        hdr,
        payload,
        ctx.decompressor,
        ctx.max_page_bytes,
        ctx.verify_crc,
    )?;
    if rows.valid_count == 0 {
        if let Some(dict) = dict_values {
            return Ok(ColumnVector::with_validity_and_absent(
                logical_type.clone(),
                ColumnData::Dictionary {
                    keys: if dict.len() <= u16::MAX as usize {
                        DictKeys::U16(vec![0; rows.row_count])
                    } else {
                        DictKeys::U32(vec![0; rows.row_count])
                    },
                    values: Arc::clone(dict),
                },
                rows.validity,
                rows.absent,
            ));
        }
        return Ok(make_all_null_column(
            logical_type,
            rows.row_count,
            rows.validity,
            rows.absent,
        ));
    }
    let body = logical
        .get(pos..)
        .ok_or(StyError::CorruptFormat("page body offset OOB"))?;
    match hdr.stage0_codec {
        Stage0Codec::Alp | Stage0Codec::AlpRd => {
            let exp = if hdr.stage0_codec == Stage0Codec::Alp {
                alp::ALP_SCHEME_DECIMAL
            } else {
                alp::ALP_SCHEME_RD
            };
            if !matches!(logical_type.unwrap_dict(), LogicalType::Float64)
                || body.first().copied() != Some(exp)
            {
                return Err(StyError::CorruptFormat(
                    "ALP column type or scheme mismatch",
                ));
            }
            let mut vals = Vec::new();
            alp::decode_alp_page_f64(body, rows.row_count, &mut vals)?;
            if vals.len() != rows.row_count {
                return Err(StyError::CorruptFormat("ALP decoded row_count mismatch"));
            }
            Ok(ColumnVector::with_validity_and_absent(
                logical_type.clone(),
                ColumnData::FlatF64(vals),
                rows.validity,
                rows.absent,
            ))
        }
        Stage0Codec::VariantShredded => {
            if !matches!(logical_type.unwrap_dict(), LogicalType::Variant) {
                return Err(StyError::CorruptFormat("VariantShredded on non-Variant"));
            }
            let mut vc = variant_shred::reconstruct_variant_column(&decode_shredded_variant(
                body,
                rows.valid_count,
            )?)?;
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
            logical_type.clone(),
            ColumnData::Constant {
                value: decode_constant_scalar(body)?,
                len: rows.row_count,
            },
            rows.validity,
            rows.absent,
        )),
        Stage0Codec::Dictionary => decode_dict_data_page(
            body,
            logical_type,
            Arc::clone(dict_values.ok_or(StyError::CorruptFormat("missing Dict frame"))?),
            rows,
        ),
        Stage0Codec::BitPackFoR | Stage0Codec::DeltaBitPackFoR => {
            decode_bp_for_page(hdr.stage0_codec, body, logical_type, rows)
        }
        Stage0Codec::RunEnd => decode_run_end_page(body, logical_type, rows, ctx.budget),
        Stage0Codec::Plain => decode_plain_page(body, logical_type, rows, ctx),
    }
}

fn make_all_null_column(
    ty: &LogicalType,
    n: usize,
    validity: Option<ValidityBitmap>,
    absent: Option<Box<ValidityBitmap>>,
) -> ColumnVector<'static> {
    let data = match ty {
        LogicalType::Null => ColumnData::Constant {
            value: ScalarValue::Null,
            len: n,
        },
        LogicalType::Bool => ColumnData::FlatBool(vec![0u8; n]),
        LogicalType::Int32
        | LogicalType::Date32
        | LogicalType::Decimal {
            precision: 0..=9, ..
        } => ColumnData::FlatI32(vec![0i32; n]),
        LogicalType::Int64
        | LogicalType::Timestamp64 { .. }
        | LogicalType::Decimal {
            precision: 10..=18, ..
        } => ColumnData::FlatI64(vec![0i64; n]),
        LogicalType::UInt64 => ColumnData::FlatU64(vec![0u64; n]),
        LogicalType::Float64 => ColumnData::FlatF64(vec![0.0; n]),
        LogicalType::Decimal { .. } => ColumnData::FlatI128(vec![0i128; n]),
        LogicalType::Utf8 | LogicalType::Binary => ColumnData::StringView {
            views: vec![StringView::EMPTY; n],
            buffers: BufferBackingList::Empty,
        },
        LogicalType::Dict {
            key_bits,
            value_type,
        } => ColumnData::Dictionary {
            keys: if *key_bits <= 16 {
                DictKeys::U16(vec![0; n])
            } else {
                DictKeys::U32(vec![0; n])
            },
            values: Arc::new(ColumnVector::new_empty((**value_type).clone(), 0)),
        },
        LogicalType::Variant => {
            let mut vc = VariantColumn::with_capacity(n);
            for _ in 0..n {
                vc.push_null_row();
            }
            ColumnData::Variant(Box::new(vc))
        }
        LogicalType::List(et) => ColumnData::List {
            offsets: vec![0; n + 1],
            values: Box::new(ColumnVector::new_empty((**et).clone(), 0)),
        },
        LogicalType::Struct(fs) => ColumnData::Struct {
            fields: fs
                .iter()
                .map(|(nm, ft)| {
                    (
                        nm.clone(),
                        make_all_null_column(ft, n, Some(ValidityBitmap::all_null(n)), None),
                    )
                })
                .collect(),
            len: n,
        },
    };
    ColumnVector::with_validity_and_absent(ty.clone(), data, validity, absent)
}

fn decompress_page_stage1(
    hdr: &StyPageFrameHeader,
    payload: &[u8],
    decompressor: &mut BlockDecompressor,
    max_page_bytes: usize,
) -> Result<Vec<u8>, StyError> {
    let expected = wire_len_to_usize(u64::from(hdr.logical_stage_len))?;
    let cap = max_page_bytes.min(MAX_PAGE_UNCOMPRESSED_BYTES);
    check_decompression_budget(payload.len(), expected, cap, "page stage1")?;
    let mut out = Vec::new();
    decompressor.decompress_block(
        hdr.stage1_codec.to_io_codec(),
        payload,
        expected,
        &mut out,
        cap,
    )?;
    if out.len() != expected {
        return Err(StyError::DecompressionBombOrMismatch(
            "decompressed len mismatch",
        ));
    }
    Ok(out)
}

fn decode_dict_data_page(
    body: &[u8],
    logical_type: &LogicalType,
    dict: Arc<ColumnVector<'static>>,
    rows: PageRows,
) -> Result<ColumnVector<'static>, StyError> {
    if body.len() < 16 {
        return Err(StyError::CorruptFormat("truncated Dictionary header"));
    }
    if body[9..16].iter().any(|&b| b != 0) {
        return Err(StyError::InvalidReservedBytes(
            "Dictionary header reserved != 0",
        ));
    }
    let (idx_cnt, dict_card, bw) = (
        wire_len_to_usize(u64::from(read_u32_le(body, 0)?))?,
        wire_len_to_usize(u64::from(read_u32_le(body, 4)?))?,
        body[8],
    );
    if idx_cnt != rows.valid_count || dict_card != dict.len() || bw > 20 {
        return Err(StyError::CorruptFormat("invalid Dictionary page header"));
    }
    let packed = unpack_u32_groups(&body[16..], rows.valid_count, bw)?;
    if packed.iter().any(|&c| (c as usize) >= dict_card) {
        return Err(StyError::CorruptFormat("dictionary code out of bounds"));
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
        logical_type.clone(),
        ColumnData::Dictionary {
            keys: DictKeys::from_u32_vec(full, dict_card),
            values: dict,
        },
        rows.validity,
        rows.absent,
    ))
}

fn decode_bp_for_page(
    codec: Stage0Codec,
    body: &[u8],
    logical_type: &LogicalType,
    rows: PageRows,
) -> Result<ColumnVector<'static>, StyError> {
    if body.len() < 24 {
        return Err(StyError::CorruptFormat("truncated BitPackFoR header"));
    }
    let (bw, phys_w) = (body[1], body[2]);
    let count = wire_len_to_usize(u64::from(read_u32_le(body, 4)?))?;
    let (for_base, delta_base) = (read_u64_le(body, 8)?, read_u64_le(body, 16)?);
    if count != rows.row_count
        || !matches!(phys_w, 4 | 8)
        || usize::from(bw) > usize::from(phys_w) * 8
    {
        return Err(StyError::CorruptFormat("invalid BitPackFoR header"));
    }
    let vals = if codec == Stage0Codec::BitPackFoR {
        let mut raw = unpack_u64_groups(&body[24..], count, bw)?;
        raw.iter_mut().for_each(|x| *x = x.wrapping_add(for_base));
        raw
    } else {
        let mut out = try_vec(count)?;
        if count > 0 {
            let mut acc = delta_base;
            out.push(acc);
            if count > 1 {
                for d in unpack_u64_groups(&body[24..], count - 1, bw)? {
                    acc = acc.wrapping_add(d.wrapping_add(for_base));
                    out.push(acc);
                }
            }
        }
        out
    };
    let data = match logical_type.unwrap_dict() {
        LogicalType::Int32
        | LogicalType::Date32
        | LogicalType::Decimal {
            precision: 0..=9, ..
        } => ColumnData::FlatI32(vals.into_iter().map(|x| x as u32 as i32).collect()),
        LogicalType::Int64
        | LogicalType::Timestamp64 { .. }
        | LogicalType::Decimal {
            precision: 10..=18, ..
        } => ColumnData::FlatI64(vals.into_iter().map(|x| x as i64).collect()),
        LogicalType::UInt64 => ColumnData::FlatU64(vals),
        _ => return Err(StyError::CorruptFormat("BitPackFoR on non-integer type")),
    };
    Ok(ColumnVector::with_validity_and_absent(
        logical_type.clone(),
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
    logical_type: &LogicalType,
    rows: PageRows,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Result<ColumnVector<'static>, StyError> {
    if body.len() < 16 {
        return Err(StyError::CorruptFormat("truncated RunEnd header"));
    }
    if body[9..16].iter().any(|&b| b != 0) {
        return Err(StyError::InvalidReservedBytes(
            "RunEnd header reserved != 0",
        ));
    }
    let (rcnt, llen, ew) = (
        wire_len_to_usize(u64::from(read_u32_le(body, 0)?))?,
        wire_len_to_usize(u64::from(read_u32_le(body, 4)?))?,
        body[8],
    );
    if rcnt == 0 || llen != rows.valid_count || !matches!(ew, 2 | 4) {
        return Err(StyError::CorruptFormat("invalid RunEnd header"));
    }
    let ends_raw = rcnt
        .checked_mul(usize::from(ew))
        .ok_or(StyError::AddressSpaceOverflow)?;
    let ends_slice = checked_subslice(body, 16, ends_raw, "truncated RunEnd ends")?;
    let vals_slice = body
        .get(
            16usize
                .checked_add(align_up_usize(ends_raw, 8)?)
                .ok_or(StyError::AddressSpaceOverflow)?..,
        )
        .ok_or(StyError::CorruptFormat("truncated RunEnd values"))?;
    let ends: Vec<u32> = if ew == 2 {
        decode_le_vec(ends_slice, |c| u32::from(u16::from_le_bytes(c)))?
    } else {
        decode_le_vec(ends_slice, u32::from_le_bytes)?
    };
    if ends.windows(2).any(|w| w[1] <= w[0])
        || ends.first().copied().unwrap_or(0) == 0
        || *ends.last().unwrap() as usize != llen
    {
        return Err(StyError::CorruptFormat("invalid RunEnd cumulative ends"));
    }
    let data = match logical_type.unwrap_dict() {
        LogicalType::Int32
        | LogicalType::Date32
        | LogicalType::Decimal {
            precision: 0..=9, ..
        } => {
            let rv = decode_plain_nums(vals_slice, rcnt, i32::from_le_bytes, "trunc RunEnd i32")?;
            ColumnData::FlatI32(expand_runs(&ends, &rv, rows.row_count)?)
        }
        LogicalType::Int64
        | LogicalType::Timestamp64 { .. }
        | LogicalType::Decimal {
            precision: 10..=18, ..
        } => {
            let rv = decode_plain_nums(vals_slice, rcnt, i64::from_le_bytes, "trunc RunEnd i64")?;
            ColumnData::FlatI64(expand_runs(&ends, &rv, rows.row_count)?)
        }
        LogicalType::UInt64 => {
            let rv = decode_plain_nums(vals_slice, rcnt, u64::from_le_bytes, "trunc RunEnd u64")?;
            ColumnData::FlatU64(expand_runs(&ends, &rv, rows.row_count)?)
        }
        LogicalType::Utf8 | LogicalType::Binary => {
            let ColumnData::StringView { views: rv, buffers } = decode_plain_varbytes_column(
                vals_slice,
                rcnt,
                logical_type.unwrap_dict(),
                None,
                None,
                budget,
            )?
            .data
            else {
                unreachable!()
            };
            ColumnData::StringView {
                views: scatter_views(
                    expand_runs(&ends, &rv, rows.valid_count)?,
                    rows.row_count,
                    rows.validity.as_ref(),
                )?,
                buffers,
            }
        }
        _ => return Err(StyError::CorruptFormat("unsupported RunEnd logical type")),
    };
    Ok(ColumnVector::with_validity_and_absent(
        logical_type.clone(),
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

fn decode_plain_page(
    body: &[u8],
    logical_type: &LogicalType,
    rows: PageRows,
    ctx: &mut DecodeCtx<'_>,
) -> Result<ColumnVector<'static>, StyError> {
    let n = rows.row_count;
    let data = match logical_type.unwrap_dict() {
        LogicalType::Null => ColumnData::Constant {
            value: ScalarValue::Null,
            len: n,
        },
        LogicalType::Bool => {
            let need = align_up_usize(n.div_ceil(8), 8)?;
            let bm = decode_bitmap_strict(
                checked_subslice(body, 0, need, "trunc Plain Bool")?,
                n,
                None,
                "Plain Bool",
            )?;
            ColumnData::FlatBool((0..n).map(|r| u8::from(bm.is_valid(r))).collect())
        }
        LogicalType::Int32
        | LogicalType::Date32
        | LogicalType::Decimal {
            precision: 0..=9, ..
        } => ColumnData::FlatI32(decode_plain_nums(body, n, i32::from_le_bytes, "trunc i32")?),
        LogicalType::Int64
        | LogicalType::Timestamp64 { .. }
        | LogicalType::Decimal {
            precision: 10..=18, ..
        } => ColumnData::FlatI64(decode_plain_nums(body, n, i64::from_le_bytes, "trunc i64")?),
        LogicalType::UInt64 => {
            ColumnData::FlatU64(decode_plain_nums(body, n, u64::from_le_bytes, "trunc u64")?)
        }
        LogicalType::Decimal { .. } => ColumnData::FlatI128(decode_plain_nums(
            body,
            n,
            i128::from_le_bytes,
            "trunc i128",
        )?),
        LogicalType::Float64 => {
            ColumnData::FlatF64(decode_plain_nums(body, n, f64::from_le_bytes, "trunc f64")?)
        }
        LogicalType::Utf8 | LogicalType::Binary => {
            let ColumnData::StringView { views, buffers } = decode_plain_varbytes_column(
                body,
                rows.valid_count,
                logical_type,
                None,
                None,
                ctx.budget,
            )?
            .data
            else {
                unreachable!()
            };
            ColumnData::StringView {
                views: scatter_views(views, n, rows.validity.as_ref())?,
                buffers,
            }
        }
        LogicalType::List(et) => return decode_list_body(body, logical_type, et, rows, ctx),
        LogicalType::Struct(fs) => return decode_struct_body(body, logical_type, fs, rows, ctx),
        LogicalType::Variant => return decode_variant_body(body, rows, ctx.budget),
        LogicalType::Dict { .. } => unreachable!(),
    };
    Ok(ColumnVector::with_validity_and_absent(
        logical_type.clone(),
        data,
        rows.validity,
        rows.absent,
    ))
}

fn decode_plain_varbytes_column(
    body: &[u8],
    count: usize,
    logical_type: &LogicalType,
    validity: Option<ValidityBitmap>,
    absent: Option<Box<ValidityBitmap>>,
    budget: Option<&Arc<dyn BudgetAccount>>,
) -> Result<ColumnVector<'static>, StyError> {
    let off_bytes = count
        .checked_add(1)
        .and_then(|n| n.checked_mul(4))
        .ok_or(StyError::AddressSpaceOverflow)?;
    let data_start = align_up_usize(off_bytes, 8)?;
    let offsets = decode_le_vec(
        checked_subslice(body, 0, off_bytes, "trunc varbytes offs")?,
        u32::from_le_bytes,
    )?;
    if offsets.first().copied() != Some(0) {
        return Err(StyError::CorruptFormat("varbytes offsets[0] != 0"));
    }
    let total_bytes = wire_len_to_usize(u64::from(*offsets.last().unwrap_or(&0)))?;
    let payload = checked_subslice(body, data_start, total_bytes, "trunc varbytes payload")?;
    if matches!(logical_type.unwrap_dict(), LogicalType::Utf8) {
        let s =
            core::str::from_utf8(payload).map_err(|_| StyError::CorruptFormat("invalid UTF-8"))?;
        if offsets.iter().any(|&o| !s.is_char_boundary(o as usize)) {
            return Err(StyError::CorruptFormat("UTF-8 offset splits code point"));
        }
    }
    let mut needs_buf = false;
    for w in offsets.windows(2) {
        if w[1] < w[0] || (w[1] as usize) > total_bytes {
            return Err(StyError::CorruptFormat("non-monotonic varbytes offsets"));
        }
        needs_buf |= (w[1] - w[0]) as usize > 12;
    }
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
                .ok_or(StyError::CorruptFormat("StringView exceeds Arrow limit"))?,
        );
    }
    Ok(ColumnVector::with_validity_and_absent(
        logical_type.clone(),
        ColumnData::StringView { views, buffers },
        validity,
        absent,
    ))
}

fn decode_list_body(
    body: &[u8],
    logical_type: &LogicalType,
    elem_ty: &LogicalType,
    rows: PageRows,
    ctx: &mut DecodeCtx<'_>,
) -> Result<ColumnVector<'static>, StyError> {
    let off_bytes = rows
        .row_count
        .checked_add(1)
        .and_then(|n| n.checked_mul(4))
        .ok_or(StyError::AddressSpaceOverflow)?;
    let offsets = decode_le_vec(
        checked_subslice(body, 0, off_bytes, "trunc List offs")?,
        u32::from_le_bytes,
    )?;
    if offsets.first().copied() != Some(0) || offsets.windows(2).any(|w| w[1] < w[0]) {
        return Err(StyError::CorruptFormat("invalid List offsets"));
    }
    let total_elems = wire_len_to_usize(u64::from(*offsets.last().unwrap_or(&0)))?;
    let len_off = align_up_usize(off_bytes, 8)?;
    let child_len = wire_len_to_usize(u64::from(read_u32_le(body, len_off)?))?;
    let child_col = if child_len == 0 {
        if total_elems != 0 {
            return Err(StyError::CorruptFormat("missing List child frame"));
        }
        ColumnVector::new_empty(elem_ty.clone(), 0)
    } else {
        let frame = checked_subslice(body, len_off + 8, child_len, "trunc List child")?;
        let chdr = StyPageFrameHeader::decode(frame, 2, ctx.max_page_bytes)?;
        ctx.depth += 1;
        let col = decode_data_page_depth(
            &chdr,
            frame
                .get(64..)
                .ok_or(StyError::CorruptFormat("trunc child"))?,
            elem_ty,
            None,
            ctx,
        );
        ctx.depth -= 1;
        let col = col?;
        if col.len() != total_elems {
            return Err(StyError::CorruptFormat("List child len mismatch"));
        }
        col
    };
    Ok(ColumnVector::with_validity_and_absent(
        logical_type.clone(),
        ColumnData::List {
            offsets,
            values: Box::new(child_col),
        },
        rows.validity,
        rows.absent,
    ))
}

fn decode_struct_body(
    body: &[u8],
    logical_type: &LogicalType,
    schema_fields: &[(Box<str>, LogicalType)],
    rows: PageRows,
    ctx: &mut DecodeCtx<'_>,
) -> Result<ColumnVector<'static>, StyError> {
    if wire_len_to_usize(u64::from(read_u32_le(body, 0)?))? != schema_fields.len() {
        return Err(StyError::CorruptFormat("Struct field count mismatch"));
    }
    let (mut pos, mut fields) = (8usize, try_vec(schema_fields.len())?);
    for (fname, fty) in schema_fields {
        let flen = wire_len_to_usize(u64::from(read_u32_le(body, pos)?))?;
        let frame = checked_subslice(body, pos + 8, flen, "trunc Struct field")?;
        let fhdr = StyPageFrameHeader::decode(frame, 2, ctx.max_page_bytes)?;
        ctx.depth += 1;
        let fcol = decode_data_page_depth(
            &fhdr,
            frame
                .get(64..)
                .ok_or(StyError::CorruptFormat("trunc field"))?,
            fty,
            None,
            ctx,
        );
        ctx.depth -= 1;
        let fcol = fcol?;
        if fcol.len() != rows.row_count {
            return Err(StyError::CorruptFormat("Struct field len mismatch"));
        }
        fields.push((fname.clone(), fcol));
        pos = align_up_usize(pos + 8 + flen, 8)?;
    }
    Ok(ColumnVector::with_validity_and_absent(
        logical_type.clone(),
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
    let &mode = body
        .first()
        .ok_or(StyError::CorruptFormat("trunc Variant body"))?;
    let meta_len = wire_len_to_usize(u64::from(read_u32_le(body, 4)?))?;
    let meta_slice = checked_subslice(body, 8, meta_len, "trunc Variant metadata")?;
    let val_slice = body
        .get(
            align_up_usize(
                8usize
                    .checked_add(meta_len)
                    .ok_or(StyError::AddressSpaceOverflow)?,
                8,
            )?..,
        )
        .ok_or(StyError::CorruptFormat("trunc Variant values"))?;
    let metadata = match mode {
        0 => VariantMeta::from_shared(meta_slice),
        1 => {
            let ColumnData::StringView { views, buffers } = decode_plain_varbytes_column(
                meta_slice,
                rows.valid_count,
                &LogicalType::Binary,
                None,
                None,
                budget,
            )?
            .data
            else {
                unreachable!()
            };
            let (mut m, mut ci) = (VariantMeta::empty(), 0usize);
            for r in 0..rows.row_count {
                let row_m = if rows.validity.as_ref().is_none_or(|bm| bm.is_valid(r)) {
                    ci += 1;
                    views[ci - 1].as_bytes(&buffers)
                } else {
                    &crate::model::columnar::VARIANT_EMPTY_METADATA[..]
                };
                m.push_row_meta(r, row_m);
            }
            m
        }
        _ => return Err(StyError::CorruptFormat("unknown Variant metadata mode")),
    };
    let ColumnData::StringView { views, buffers } = decode_plain_varbytes_column(
        val_slice,
        rows.valid_count,
        &LogicalType::Binary,
        None,
        None,
        budget,
    )?
    .data
    else {
        unreachable!()
    };
    Ok(ColumnVector::with_validity_and_absent(
        LogicalType::Variant,
        ColumnData::Variant(Box::new(VariantColumn {
            metadata,
            values: scatter_views(views, rows.row_count, rows.validity.as_ref())?,
            buffers,
        })),
        rows.validity,
        rows.absent,
    ))
}

// ============================================================================
// Stage0Codec::VariantShredded Wire Codec (`SVS1`)
// ============================================================================

const SHRED_MAGIC: [u8; 4] = *b"SVS1";
const MAX_SHRED_OBJECT_FIELDS: usize = 4_096;

#[allow(clippy::too_many_arguments)]
fn try_encode_shredded_variant_body(
    col: &ColumnVector<'_>,
    vc: &VariantColumn<'_>,
    start: usize,
    end: usize,
    valid_bits: &[bool],
    collect: bool,
    out: &mut Vec<u8>,
    paths: &mut Vec<ShredPathInfo>,
) -> Result<Option<Stage0Codec>, StyError> {
    let valid_count = valid_bits.iter().filter(|&&b| b).count();
    if valid_count == 0 {
        return Ok(None);
    }
    let compacted;
    let sub_vc = if start == 0 && end == vc.len() && valid_count == vc.len() {
        vc
    } else {
        let sel: Vec<u32> = (start..end)
            .enumerate()
            .filter_map(|(i, r)| valid_bits[i].then_some(r as u32))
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
            for (nm, ch) in fields {
                let p = if pfx.is_empty() {
                    String::from(nm.as_ref())
                } else {
                    alloc::format!("{pfx}.{nm}")
                };
                collect_shred_paths(ch, &p, false, next, out);
            }
        }
        Some(ShredTypedData::Array {
            validity, elements, ..
        }) => collect_shred_paths(
            elements,
            &alloc::format!("{pfx}[]"),
            false,
            ok && validity.all_are_valid(),
            out,
        ),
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
            let _ = encode_bitmap_aligned(
                &(0..bm.len()).map(|i| bm.is_valid(i)).collect::<Vec<_>>(),
                out,
            )?;
        }
    }
    Ok(())
}

struct ShredCur<'a>(&'a [u8]);

impl<'a> ShredCur<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], StyError> {
        let (h, t) = self
            .0
            .split_at_checked(n)
            .ok_or(StyError::CorruptFormat("truncated SVS1 payload"))?;
        self.0 = t;
        Ok(h)
    }
    fn u32(&mut self) -> Result<usize, StyError> {
        wire_len_to_usize(u64::from(u32::from_le_bytes(
            self.take(4)?.try_into().unwrap(),
        )))
    }
    fn le<T, const N: usize>(&mut self, n: usize, f: fn([u8; N]) -> T) -> Result<Vec<T>, StyError> {
        decode_le_vec(
            self.take(n.checked_mul(N).ok_or(StyError::AddressSpaceOverflow)?)?,
            f,
        )
    }
    fn bm(&mut self, n: usize) -> Result<ValidityBitmap, StyError> {
        match self.take(1)?[0] {
            0 => Ok(ValidityBitmap::all_valid(n)),
            1 => Ok(ValidityBitmap::all_null(n)),
            2 => decode_bitmap_strict(
                self.take(align_up_usize(n.div_ceil(8), 8)?)?,
                n,
                None,
                "shred bm",
            ),
            _ => Err(StyError::CorruptFormat("unknown shred bm mode")),
        }
    }
    fn var(&mut self, n: usize, utf8: bool) -> Result<(Vec<u32>, Vec<u8>), StyError> {
        let offs = self.le(
            n.checked_add(1).ok_or(StyError::AddressSpaceOverflow)?,
            u32::from_le_bytes,
        )?;
        if offs.first().copied() != Some(0) || offs.windows(2).any(|w| w[1] < w[0]) {
            return Err(StyError::CorruptFormat("invalid shred offsets"));
        }
        let raw = self.take(wire_len_to_usize(u64::from(*offs.last().unwrap_or(&0)))?)?;
        if utf8 {
            let s = core::str::from_utf8(raw)
                .map_err(|_| StyError::CorruptFormat("bad shred UTF-8"))?;
            if offs.iter().any(|&o| !s.is_char_boundary(o as usize)) {
                return Err(StyError::CorruptFormat("shred UTF-8 split"));
            }
        }
        let mut data = try_vec(raw.len())?;
        data.extend_from_slice(raw);
        Ok((offs, data))
    }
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
        return Err(StyError::CorruptFormat("shred depth exceeded"));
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
        enc_le(&res.offsets, u32::to_le_bytes, out)?;
        out.extend_from_slice(&res.data);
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
                    let _ =
                        encode_bitmap_aligned(&v.iter().map(|&b| b != 0).collect::<Vec<_>>(), out)?;
                }
                B::I32(v) => enc_le(v, i32::to_le_bytes, out)?,
                B::I64(v) => enc_le(v, i64::to_le_bytes, out)?,
                B::I128(v) => enc_le(v, i128::to_le_bytes, out)?,
                B::F32(v) => enc_le(v, f32::to_le_bytes, out)?,
                B::F64(v) => enc_le(v, f64::to_le_bytes, out)?,
                B::Var { offsets, data } => {
                    enc_le(offsets, u32::to_le_bytes, out)?;
                    out.extend_from_slice(data);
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

fn decode_shredded_variant(body: &[u8], expected_rows: usize) -> Result<ShreddedVariant, StyError> {
    let mut cur = ShredCur(body);
    if cur.take(4)? != SHRED_MAGIC || cur.u32()? != expected_rows {
        return Err(StyError::CorruptFormat("invalid SVS1 header"));
    }
    let mlen = cur.u32()?;
    let mut metadata = try_vec(mlen)?;
    metadata.extend_from_slice(cur.take(mlen)?);
    let root = decode_shredded_node(&mut cur, expected_rows, 0)?;
    if cur.0.len() >= 8 || cur.0.iter().any(|&b| b != 0) {
        return Err(StyError::CorruptFormat("SVS1 trailing bytes"));
    }
    Ok(ShreddedVariant { metadata, root })
}

fn decode_shredded_node(
    cur: &mut ShredCur<'_>,
    n: usize,
    depth: usize,
) -> Result<ShreddedNode, StyError> {
    use {ShredPrimType as P, ShredTypedData as T, TypedPrimBuf as B};
    if depth > MAX_VARIANT_DEPTH {
        return Err(StyError::CorruptFormat("shred decode depth exceeded"));
    }
    let flags = cur.take(1)?[0];
    if (flags & !0x07) != 0 {
        return Err(StyError::InvalidReservedBytes("shred node flags"));
    }
    let residual_value = if (flags & 1) != 0 {
        let validity = cur.bm(n)?;
        let (offsets, data) = cur.var(n, false)?;
        let null_count = validity.count_nulls();
        Some(ResidualColumn {
            validity,
            offsets,
            data,
            null_count,
        })
    } else {
        None
    };
    let typed_value = match (flags >> 1) & 0x03 {
        0 => None,
        1 => {
            let h = cur.take(4)?;
            let pt = match h[0] {
                0..=9 if h[1..4] == [0; 3] => SIMPLE_SHRED_PRIMS[usize::from(h[0])],
                10..=12 if h[2..4] == [0, 0] => [
                    P::Decimal4 { scale: h[1] as i8 },
                    P::Decimal8 { scale: h[1] as i8 },
                    P::Decimal16 { scale: h[1] as i8 },
                ][usize::from(h[0] - 10)],
                13 => P::Timestamp64 {
                    tz_id: u16::from_le_bytes([h[2], h[3]]),
                    unit: match h[1] {
                        0 => TimeUnit::Second,
                        1 => TimeUnit::Millisecond,
                        2 => TimeUnit::Microsecond,
                        3 => TimeUnit::Nanosecond,
                        _ => return Err(StyError::CorruptFormat("invalid shred Timestamp64 unit")),
                    },
                },
                0..=12 => return Err(StyError::InvalidReservedBytes("shred prim reserved")),
                _ => return Err(StyError::CorruptFormat("unknown shred prim tag")),
            };
            let validity = cur.bm(n)?;
            let buf = match pt {
                P::Bool => {
                    let s = cur.take(align_up_usize(n.div_ceil(8), 8)?)?;
                    let bm = decode_bitmap_strict(s, n, None, "shred bool")?;
                    B::Bool((0..n).map(|r| u8::from(bm.is_valid(r))).collect())
                }
                P::Int8 | P::Int16 | P::Int32 | P::Decimal4 { .. } | P::Date32 => {
                    B::I32(cur.le(n, i32::from_le_bytes)?)
                }
                P::Int64 | P::Decimal8 { .. } | P::Timestamp64 { .. } => {
                    B::I64(cur.le(n, i64::from_le_bytes)?)
                }
                P::Decimal16 { .. } => B::I128(cur.le(n, i128::from_le_bytes)?),
                P::Float32 => B::F32(cur.le(n, f32::from_le_bytes)?),
                P::Float64 => B::F64(cur.le(n, f64::from_le_bytes)?),
                P::Utf8 | P::Binary => {
                    let (offsets, data) = cur.var(n, pt == P::Utf8)?;
                    B::Var { offsets, data }
                }
            };
            Some(T::Primitive {
                validity,
                values: TypedPrimValues::new(pt, buf),
            })
        }
        2 => {
            let fcnt = cur.u32()?;
            if fcnt > MAX_SHRED_OBJECT_FIELDS {
                return Err(StyError::CorruptFormat("shred object field count OOB"));
            }
            let validity = cur.bm(n)?;
            let mut fields = try_vec(fcnt)?;
            for _ in 0..fcnt {
                let nlen = cur.u32()?;
                let name = core::str::from_utf8(cur.take(nlen)?)
                    .map_err(|_| StyError::CorruptFormat("invalid UTF-8 shred field name"))?;
                fields.push((Box::from(name), decode_shredded_node(cur, n, depth + 1)?));
            }
            Some(T::Object { validity, fields })
        }
        3 => {
            let validity = cur.bm(n)?;
            let offsets = cur.le(
                n.checked_add(1).ok_or(StyError::AddressSpaceOverflow)?,
                u32::from_le_bytes,
            )?;
            if offsets.first().copied() != Some(0) || offsets.windows(2).any(|w| w[1] < w[0]) {
                return Err(StyError::CorruptFormat("invalid shred array offsets"));
            }
            let elems = wire_len_to_usize(u64::from(*offsets.last().unwrap_or(&0)))?;
            Some(T::Array {
                validity,
                offsets,
                elements: Box::new(decode_shredded_node(cur, elems, depth + 1)?),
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

pub(crate) fn decode_shredded_variant_page(
    hdr: &StyPageFrameHeader,
    payload: &[u8],
    decompressor: &mut BlockDecompressor,
    max_page_bytes: usize,
    verify_crc: bool,
) -> Result<Option<ShreddedVariant>, StyError> {
    if hdr.stage0_codec != Stage0Codec::VariantShredded || hdr.null_count == hdr.row_count {
        return Ok(None);
    }
    let (logical, pos, rows) = decode_page_frame_header_and_bitmaps(
        hdr,
        payload,
        decompressor,
        max_page_bytes,
        verify_crc,
    )?;
    let body = logical
        .get(pos..)
        .ok_or(StyError::CorruptFormat("page body OOB"))?;
    Ok(Some(decode_shredded_variant(body, rows.valid_count)?))
}
