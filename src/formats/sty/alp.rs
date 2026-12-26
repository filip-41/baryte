//! SIGMOD '24 Adaptive Lossless Floating-Point (ALP and ALPrd) `f64` vector codec
//! (`no_std + alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::model::columnar::encoding::{bit_width, bit_width_u32, unpack32_u32, unpack32_u64};

use super::StyError;
use super::wire::{
    LeCursor, align_up_usize, check_all_zero, pack_u32_groups, pack_u64_groups, pad_to_align,
    push_le, try_reserve_bytes,
};

pub(crate) const ALP_SCHEME_DECIMAL: u8 = 1;
pub(crate) const ALP_SCHEME_RD: u8 = 2;
const ALP_VEC_LOG2: u8 = 10;
const ALP_VECTOR_SIZE: usize = 1 << ALP_VEC_LOG2;
const ALP_VECTOR_HEADER_LEN: usize = 24;
const ALPRD_HEADER_LEN: usize = 24;
const ALPRD_VEC_HEADER_LEN: usize = 8;
const ALP_MODE_COMPRESSED: u8 = 1;
const ALP_MODE_RAW_FALLBACK: u8 = 0xFF;
const ALPRD_RAW_FALLBACK_EXC: u16 = 0xFFFF;
const PAGE_SAMPLE_SIZE: usize = 64;
const VEC_SAMPLE_SIZE: usize = 32;
const TOP_K_CANDIDATES: usize = 5;
const RD_MAX_DICT: usize = 8;
const MAX_EXP: usize = 18;
const F64_SWEET: f64 = ((1u64 << 51) + (1u64 << 52)) as f64;
const F64_FAST_ROUND_LIMIT: f64 = (1u64 << 50) as f64;

const F64_POW10: [f64; 19] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18,
];
const F64_INV_POW10: [f64; 19] = [
    1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13, 1e-14,
    1e-15, 1e-16, 1e-17, 1e-18,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum AlpScheme {
    Alp,
    AlpRd,
}

#[inline(always)]
fn try_encode_lane(v: f64, exp: usize, fac: usize) -> Option<i64> {
    let x = v * F64_POW10[exp] * F64_INV_POW10[fac];
    if !x.is_finite() || x.abs() >= F64_FAST_ROUND_LIMIT {
        return None;
    }
    let iv = ((x + F64_SWEET) - F64_SWEET) as i64;
    let decoded = ((iv as f64) * F64_POW10[fac]) * F64_INV_POW10[exp];
    (decoded.to_bits() == v.to_bits()).then_some(iv)
}

fn fill_sample<const N: usize>(src: &[f64], dst: &mut [f64; N]) -> usize {
    if src.len() <= N {
        dst[..src.len()].copy_from_slice(src);
        return src.len();
    }
    let step = src.len() / N;
    for (i, slot) in dst.iter_mut().enumerate() {
        *slot = src[i * step];
    }
    N
}

#[inline]
fn eval_candidate(sample: &[f64], e: usize, f: usize) -> (usize, usize) {
    let (mut min_v, mut max_v, mut exc) = (i64::MAX, i64::MIN, 0usize);
    for &v in sample {
        if let Some(iv) = try_encode_lane(v, e, f) {
            (min_v, max_v) = (min_v.min(iv), max_v.max(iv));
        } else {
            exc += 1;
        }
    }
    let bw = if exc == sample.len() {
        64
    } else {
        usize::from(bit_width(max_v.wrapping_sub(min_v) as u64))
    };
    (sample.len() * bw + exc * 80, exc)
}

fn find_top_k_candidates(values: &[f64]) -> ([(u8, u8); TOP_K_CANDIDATES], usize, usize) {
    let mut sample = [0.0f64; PAGE_SAMPLE_SIZE];
    let slen = fill_sample(values, &mut sample);
    let sample = &sample[..slen];
    let mut top = [(usize::MAX, slen, 0u8, 0u8); TOP_K_CANDIDATES];
    for e in 0..=MAX_EXP {
        for f in 0..=e {
            let (bits, exc) = eval_candidate(sample, e, f);
            let cand = (bits, exc, e as u8, f as u8);
            if cand < top[TOP_K_CANDIDATES - 1] {
                top[TOP_K_CANDIDATES - 1] = cand;
                let mut i = TOP_K_CANDIDATES - 1;
                while i > 0 && top[i] < top[i - 1] {
                    top.swap(i, i - 1);
                    i -= 1;
                }
            }
        }
    }
    (
        core::array::from_fn(|i| (top[i].2, top[i].3)),
        top[0].1,
        slen,
    )
}

fn pick_best(chunk: &[f64], cands: &[(u8, u8); TOP_K_CANDIDATES]) -> (u8, u8) {
    let mut sample = [0.0f64; VEC_SAMPLE_SIZE];
    let slen = fill_sample(chunk, &mut sample);
    let mut best = (usize::MAX, slen, cands[0].0, cands[0].1);
    for &(e, f) in cands {
        let (bits, exc) = eval_candidate(&sample[..slen], usize::from(e), usize::from(f));
        let cur = (bits, exc, e, f);
        if cur < best {
            best = cur;
        }
    }
    (best.2, best.3)
}

fn write_page_header(out: &mut Vec<u8>, scheme: u8, total: u32) {
    out.extend_from_slice(&[scheme, 8, ALP_VEC_LOG2, 0]);
    push_le!(out, total, total.div_ceil(ALP_VECTOR_SIZE as u32), 0u32);
}

#[allow(clippy::too_many_arguments)]
fn write_alp_vec_hdr(
    out: &mut Vec<u8>,
    mode: u8,
    e: u8,
    f: u8,
    bw: u8,
    n: u16,
    exc: u16,
    base: i64,
    plen: u32,
) {
    out.extend_from_slice(&[mode, e, f, bw]);
    push_le!(out, n, exc, base, plen, 0u32);
}

fn emit_alp_raw(chunk: &[f64], out: &mut Vec<u8>) -> Result<(), StyError> {
    write_alp_vec_hdr(
        out,
        ALP_MODE_RAW_FALLBACK,
        0,
        0,
        0,
        chunk.len() as u16,
        0,
        0,
        (chunk.len() * 8) as u32,
    );
    chunk.iter().for_each(|&v| push_le!(out, v.to_bits()));
    pad_to_align(out, 8)
}

fn encode_alp_with_cands(
    values: &[f64],
    cands: &[(u8, u8); TOP_K_CANDIDATES],
    out: &mut Vec<u8>,
) -> Result<(), StyError> {
    let total_u32 = u32::try_from(values.len()).map_err(|_| StyError::OutOfMemory)?;
    out.clear();
    try_reserve_bytes(out, 16usize.saturating_add(values.len().saturating_mul(4)))?;
    write_page_header(out, ALP_SCHEME_DECIMAL, total_u32);
    let (mut ints, mut shifted) = ([0i64; ALP_VECTOR_SIZE], [0u64; ALP_VECTOR_SIZE]);
    let (mut exc_vals, mut exc_pos) = (Vec::<f64>::new(), Vec::<u16>::new());

    for chunk in values.chunks(ALP_VECTOR_SIZE) {
        let n = chunk.len();
        let (exp_e, fac_f) = pick_best(chunk, cands);
        let (e, f) = (usize::from(exp_e), usize::from(fac_f));
        exc_vals.clear();
        exc_pos.clear();
        let (mut min_v, mut max_v, mut first_valid) = (i64::MAX, i64::MIN, None);
        for (i, &v) in chunk.iter().enumerate() {
            if let Some(iv) = try_encode_lane(v, e, f) {
                ints[i] = iv;
                first_valid.get_or_insert(iv);
                (min_v, max_v) = (min_v.min(iv), max_v.max(iv));
            } else {
                ints[i] = 0;
                exc_vals.push(v);
                exc_pos.push(i as u16);
            }
        }
        let Some(fill_v) = first_valid else {
            emit_alp_raw(chunk, out)?;
            continue;
        };
        exc_pos.iter().for_each(|&p| ints[usize::from(p)] = fill_v);
        let bw = bit_width(max_v.wrapping_sub(min_v) as u64);
        let packed_len = n.div_ceil(32) * 4 * usize::from(bw);
        if align_up_usize(packed_len, 8)? + align_up_usize(exc_vals.len() * 10, 8)?
            >= align_up_usize(n * 8, 8)?
        {
            emit_alp_raw(chunk, out)?;
            continue;
        }
        write_alp_vec_hdr(
            out,
            ALP_MODE_COMPRESSED,
            exp_e,
            fac_f,
            bw,
            n as u16,
            exc_vals.len() as u16,
            min_v,
            packed_len as u32,
        );
        for k in 0..n {
            shifted[k] = ints[k].wrapping_sub(min_v) as u64;
        }
        pack_u64_groups(&shifted[..n], bw, out)?;
        pad_to_align(out, 8)?;
        exc_vals.iter().for_each(|&v| push_le!(out, v.to_bits()));
        exc_pos.iter().for_each(|&p| push_le!(out, p));
        pad_to_align(out, 8)?;
    }
    Ok(())
}

fn find_alprd_params(sample_bits: &[u64]) -> (u8, u8, u8, [u16; RD_MAX_DICT]) {
    let (mut best_r, mut best_l, mut best_d, mut best_dict, mut best_cost) =
        (63u8, 0u8, 1u8, [0u16; RD_MAX_DICT], usize::MAX);
    if sample_bits.is_empty() {
        return (best_r, best_l, best_d, best_dict);
    }
    let mut counts: Vec<(u16, usize)> = Vec::with_capacity(VEC_SAMPLE_SIZE);
    for r in 48u8..64u8 {
        counts.clear();
        for &b in sample_bits {
            let left = (b >> r) as u16;
            if let Some(e) = counts.iter_mut().find(|(k, _)| *k == left) {
                e.1 += 1;
            } else {
                counts.push((left, 1));
            }
        }
        counts.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut covered = 0usize;
        for (idx, &(_, cnt)) in counts.iter().take(RD_MAX_DICT).enumerate() {
            covered += cnt;
            let (ds, lbw) = ((idx + 1) as u8, bit_width_u32(idx as u32));
            let cost = sample_bits.len() * (usize::from(lbw) + usize::from(r))
                + (sample_bits.len() - covered) * 32;
            if cost < best_cost {
                (best_cost, best_r, best_l, best_d, best_dict) =
                    (cost, r, lbw, ds, [0u16; RD_MAX_DICT]);
                for (j, &(k, _)) in counts.iter().take(ds as usize).enumerate() {
                    best_dict[j] = k;
                }
            }
        }
    }
    (best_r, best_l, best_d, best_dict)
}

pub(crate) fn encode_alprd_f64(values: &[f64], out: &mut Vec<u8>) -> Result<(), StyError> {
    let total_u32 = u32::try_from(values.len()).map_err(|_| StyError::OutOfMemory)?;
    out.clear();
    try_reserve_bytes(out, 40usize.saturating_add(values.len().saturating_mul(6)))?;
    write_page_header(out, ALP_SCHEME_RD, total_u32);
    let mut sample_f = [0.0f64; VEC_SAMPLE_SIZE];
    let slen = fill_sample(values, &mut sample_f);
    let sample_bits: [u64; VEC_SAMPLE_SIZE] = core::array::from_fn(|i| sample_f[i].to_bits());
    let (r, l, dict_size, left_dict) = find_alprd_params(&sample_bits[..slen]);
    out.extend_from_slice(&[r, l, dict_size, 0, 0, 0, 0, 0]);
    left_dict.iter().for_each(|&e| push_le!(out, e));

    let (active_dict, right_mask) = (&left_dict[..usize::from(dict_size)], (1u64 << r) - 1);
    let (mut left_idx, mut right_parts) = ([0u32; ALP_VECTOR_SIZE], [0u64; ALP_VECTOR_SIZE]);
    let (mut exc_left, mut exc_pos) = (Vec::<u16>::new(), Vec::<u16>::new());

    for chunk in values.chunks(ALP_VECTOR_SIZE) {
        let n = chunk.len();
        exc_left.clear();
        exc_pos.clear();
        for (i, &v) in chunk.iter().enumerate() {
            let bits = v.to_bits();
            let left = (bits >> r) as u16;
            right_parts[i] = bits & right_mask;
            if let Some(pos) = active_dict.iter().position(|&k| k == left) {
                left_idx[i] = pos as u32;
            } else {
                left_idx[i] = 0;
                exc_left.push(left);
                exc_pos.push(i as u16);
            }
        }
        let g = n.div_ceil(32);
        let comp = align_up_usize(g * 4 * usize::from(l), 8)?
            + align_up_usize(g * 4 * usize::from(r), 8)?
            + align_up_usize(exc_left.len() * 4, 8)?;
        if comp >= align_up_usize(n * 8, 8)? {
            push_le!(out, ALPRD_RAW_FALLBACK_EXC, n as u16, 0u32);
            chunk.iter().for_each(|&v| push_le!(out, v.to_bits()));
            pad_to_align(out, 8)?;
            continue;
        }
        push_le!(out, exc_left.len() as u16, n as u16, 0u32);
        if l > 0 {
            pack_u32_groups(&left_idx[..n], l, out)?;
            pad_to_align(out, 8)?;
        }
        pack_u64_groups(&right_parts[..n], r, out)?;
        pad_to_align(out, 8)?;
        exc_left.iter().for_each(|&lv| push_le!(out, lv));
        exc_pos.iter().for_each(|&p| push_le!(out, p));
        pad_to_align(out, 8)?;
    }
    Ok(())
}

pub(crate) fn encode_auto_f64(values: &[f64], out: &mut Vec<u8>) -> Result<AlpScheme, StyError> {
    if values.is_empty() {
        encode_alp_with_cands(values, &[(0, 0); TOP_K_CANDIDATES], out)?;
        return Ok(AlpScheme::Alp);
    }
    let (cands, best_exc, slen) = find_top_k_candidates(values);
    if best_exc * 10 > slen {
        encode_alprd_f64(values, out)?;
        return Ok(AlpScheme::AlpRd);
    }
    encode_alp_with_cands(values, &cands, out)?;
    Ok(AlpScheme::Alp)
}

fn validate_exc_positions(
    pos_bytes: &[u8],
    exc_count: usize,
    elem_count: usize,
) -> Result<(), StyError> {
    if pos_bytes.len()
        != exc_count
            .checked_mul(2)
            .ok_or(StyError::AddressSpaceOverflow)?
    {
        return Err(StyError::CorruptFormat("truncated ALP exception positions"));
    }
    let mut prev: Option<u16> = None;
    for &c in pos_bytes.as_chunks::<2>().0 {
        let p = u16::from_le_bytes(c);
        if usize::from(p) >= elem_count || prev.is_some_and(|last| p <= last) {
            return Err(StyError::CorruptFormat("invalid ALP exception position"));
        }
        prev = Some(p);
    }
    Ok(())
}

fn take_aligned<'a>(
    cur: &mut LeCursor<'a>,
    raw_len: usize,
    label: &'static str,
) -> Result<&'a [u8], StyError> {
    let full = cur.take(align_up_usize(raw_len, 8)?, label)?;
    check_all_zero(&full[raw_len..], "ALP alignment padding")?;
    Ok(&full[..raw_len])
}

#[inline]
fn decode_raw_f64s(raw: &[u8], out: &mut Vec<f64>) {
    raw.as_chunks::<8>()
        .0
        .iter()
        .for_each(|&c| out.push(f64::from_bits(u64::from_le_bytes(c))));
}

fn check_vec_count(n: usize, decoded: usize, total: usize) -> Result<usize, StyError> {
    if n == 0 || n > ALP_VECTOR_SIZE {
        return Err(StyError::CorruptFormat("invalid ALP elem_count"));
    }
    let next = decoded
        .checked_add(n)
        .ok_or(StyError::CorruptFormat("ALP row overflow"))?;
    if next > total {
        return Err(StyError::CorruptFormat("ALP vectors exceed total"));
    }
    Ok(next)
}

pub(crate) fn decode_alp_page_f64(
    src: &[u8],
    max_rows: usize,
    out: &mut Vec<f64>,
) -> Result<(), StyError> {
    let mut cur = LeCursor::new(src);
    let [scheme, width, vec_log2, res0] = cur.arr::<4>()?;
    if (scheme != ALP_SCHEME_DECIMAL && scheme != ALP_SCHEME_RD) || vec_log2 != ALP_VEC_LOG2 {
        return Err(StyError::UnsupportedCapability(
            "unsupported ALP scheme/vec_log2",
        ));
    }
    if width != 8 {
        return Err(StyError::CorruptFormat("ALP float width != 8"));
    }
    if res0 != 0 {
        return Err(StyError::InvalidReservedBytes("ALP header reserved"));
    }
    let (total_u32, vec_u32) = (cur.u32()?, cur.u32()?);
    cur.check_zeros(4, "ALP page header reserved")?;
    if vec_u32 != total_u32.div_ceil(ALP_VECTOR_SIZE as u32) {
        return Err(StyError::CorruptFormat("ALP vector_count mismatch"));
    }
    let (total_values, vector_count) = (
        usize::try_from(total_u32).map_err(|_| StyError::OutOfMemory)?,
        usize::try_from(vec_u32).map_err(|_| StyError::OutOfMemory)?,
    );
    if total_values > max_rows {
        return Err(StyError::OutOfMemory);
    }
    let min_body = if scheme == ALP_SCHEME_DECIMAL {
        vector_count
            .checked_mul(ALP_VECTOR_HEADER_LEN)
            .ok_or(StyError::AddressSpaceOverflow)?
    } else {
        ALPRD_HEADER_LEN
            .checked_add(
                vector_count
                    .checked_mul(ALPRD_VEC_HEADER_LEN)
                    .ok_or(StyError::AddressSpaceOverflow)?,
            )
            .ok_or(StyError::AddressSpaceOverflow)?
    };
    if cur.0.len() < min_body {
        return Err(StyError::CorruptFormat("truncated ALP page body"));
    }

    out.clear();
    out.try_reserve_exact(total_values)
        .map_err(|_| StyError::OutOfMemory)?;
    if scheme == ALP_SCHEME_DECIMAL {
        decode_alp_body(&mut cur, total_values, vector_count, out)?;
    } else {
        decode_alprd_body(&mut cur, total_values, vector_count, out)?;
    }
    if out.len() != total_values || !cur.0.is_empty() {
        return Err(StyError::CorruptFormat("ALP trailing bytes or row count"));
    }
    Ok(())
}

fn decode_alp_body(
    cur: &mut LeCursor<'_>,
    total: usize,
    vecs: usize,
    out: &mut Vec<f64>,
) -> Result<(), StyError> {
    let mut decoded = 0usize;
    for _ in 0..vecs {
        let [mode, exp_u, fac_u, bw] = cur.arr::<4>()?;
        let (n, exc) = (usize::from(cur.u16()?), usize::from(cur.u16()?));
        let for_base = cur.i64()?;
        let plen = usize::try_from(cur.u32()?).map_err(|_| StyError::OutOfMemory)?;
        cur.check_zeros(4, "AlpVectorHeader reserved")?;
        decoded = check_vec_count(n, decoded, total)?;
        let vec_start = out.len();
        if mode == ALP_MODE_RAW_FALLBACK {
            if plen != n * 8 || exc != 0 {
                return Err(StyError::CorruptFormat("invalid ALP raw"));
            }
            decode_raw_f64s(take_aligned(cur, n * 8, "ALP raw")?, out);
        } else if mode == ALP_MODE_COMPRESSED {
            let (e, f) = (usize::from(exp_u), usize::from(fac_u));
            let groups = n.div_ceil(32);
            if e > MAX_EXP || f > e || bw > 64 || exc > n || plen != groups * 4 * usize::from(bw) {
                return Err(StyError::CorruptFormat("invalid ALP parameters"));
            }
            let packed = take_aligned(cur, plen, "ALP packed")?;
            let (gb, mul_fac, mul_inv) = (usize::from(bw) * 4, F64_POW10[f], F64_INV_POW10[e]);
            let (mut lanes, mut rem) = ([0u64; 32], n);
            for g in 0..groups {
                if bw == 0 {
                    lanes = [0u64; 32];
                } else {
                    unpack32_u64(&packed[g * gb..], bw, &mut lanes);
                }
                let take = rem.min(32);
                lanes[..take].iter().for_each(|&l| {
                    out.push((((l as i64).wrapping_add(for_base) as f64) * mul_fac) * mul_inv)
                });
                rem -= take;
            }
            let (vb, pb) = take_aligned(cur, exc * 10, "ALP exc")?.split_at(exc * 8);
            validate_exc_positions(pb, exc, n)?;
            for (&v, &p) in vb.as_chunks::<8>().0.iter().zip(pb.as_chunks::<2>().0) {
                if let Some(slot) = out.get_mut(vec_start + usize::from(u16::from_le_bytes(p))) {
                    *slot = f64::from_bits(u64::from_le_bytes(v));
                }
            }
        } else {
            return Err(StyError::CorruptFormat("unknown ALP vector mode"));
        }
    }
    Ok(())
}

fn decode_alprd_body(
    cur: &mut LeCursor<'_>,
    total: usize,
    vecs: usize,
    out: &mut Vec<f64>,
) -> Result<(), StyError> {
    let [r, l, ds_u] = cur.arr::<3>()?;
    cur.check_zeros(5, "AlpRdHeader reserved")?;
    let ds = usize::from(ds_u);
    if !(48..64).contains(&r) || l > 3 || ds == 0 || ds > RD_MAX_DICT {
        return Err(StyError::CorruptFormat("invalid AlpRdHeader"));
    }
    let mut dict = [0u16; RD_MAX_DICT];
    for s in &mut dict {
        *s = cur.u16()?;
    }
    let (rmask, mut decoded) = ((1u64 << r) - 1, 0usize);
    for _ in 0..vecs {
        let (exc_raw, n) = (cur.u16()?, usize::from(cur.u16()?));
        cur.check_zeros(4, "ALPrd mini-header reserved")?;
        decoded = check_vec_count(n, decoded, total)?;
        let vec_start = out.len();
        if exc_raw == ALPRD_RAW_FALLBACK_EXC {
            decode_raw_f64s(take_aligned(cur, n * 8, "ALPrd raw")?, out);
            continue;
        }
        let exc = usize::from(exc_raw);
        if exc > n {
            return Err(StyError::CorruptFormat("ALPrd exc > n"));
        }
        let g = n.div_ceil(32);
        let lb = take_aligned(cur, g * 4 * usize::from(l), "ALPrd left")?;
        let rb = take_aligned(cur, g * 4 * usize::from(r), "ALPrd right")?;
        let (lgb, rgb) = (usize::from(l) * 4, usize::from(r) * 4);
        let (mut ll, mut rl, mut rem) = ([0u32; 32], [0u64; 32], n);
        for gi in 0..g {
            if l == 0 {
                ll = [0u32; 32];
            } else {
                unpack32_u32(&lb[gi * lgb..], l, &mut ll);
            }
            unpack32_u64(&rb[gi * rgb..], r, &mut rl);
            let take = rem.min(32);
            for k in 0..take {
                let idx = ll[k] as usize;
                if idx >= ds {
                    return Err(StyError::CorruptFormat("ALPrd dict OOB"));
                }
                out.push(f64::from_bits((u64::from(dict[idx]) << r) | rl[k]));
            }
            rem -= take;
        }
        let (el, ep) = take_aligned(cur, exc * 4, "ALPrd exc")?.split_at(exc * 2);
        validate_exc_positions(ep, exc, n)?;
        for (&lv, &pv) in el.as_chunks::<2>().0.iter().zip(ep.as_chunks::<2>().0) {
            if let Some(slot) = out.get_mut(vec_start + usize::from(u16::from_le_bytes(pv))) {
                *slot = f64::from_bits(
                    (u64::from(u16::from_le_bytes(lv)) << r) | (slot.to_bits() & rmask),
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn encode_alp_f64(values: &[f64], out: &mut Vec<u8>) -> Result<(), StyError> {
        let (cands, _, _) = find_top_k_candidates(values);
        encode_alp_with_cands(values, &cands, out)
    }

    fn assert_f64_bit_exact(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(a.to_bits(), e.to_bits(), "f64 bit mismatch at index {i}");
        }
    }

    #[test]
    fn financial_decimals_compress_and_roundtrip() {
        let prices: Vec<f64> = (0..2048)
            .map(|i| ((10_000 + (i as i64 % 373) - 180) as f64) / 100.0)
            .collect();
        let mut encoded = Vec::new();
        assert_eq!(
            encode_auto_f64(&prices, &mut encoded).unwrap(),
            AlpScheme::Alp
        );
        assert!(
            encoded.len() < prices.len() * 8 / 3,
            "len={}",
            encoded.len()
        );
        let mut decoded = Vec::new();
        decode_alp_page_f64(&encoded, 4096, &mut decoded).unwrap();
        assert_f64_bit_exact(&decoded, &prices);
    }

    #[test]
    fn ieee754_special_bit_patterns_exact_roundtrip() {
        let mut special = vec![
            0.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            f64::from_bits(0x7FF8_0000_0000_0001),
            f64::from_bits(0x7FF8_DEAD_BEEF_CAFE),
            f64::from_bits(0xFFF8_1234_5678_9ABC),
            f64::from_bits(0x7FF0_0000_0000_0001),
            f64::from_bits(0x0000_0000_0000_0001),
            f64::from_bits(0x8000_0000_0000_0001),
            f64::from_bits(0x000F_FFFF_FFFF_FFFF),
            f64::MIN,
            f64::MAX,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
        ];
        special.extend((0..1024).map(|i| (i as f64) * 0.25));
        let (mut buf, mut out) = (Vec::new(), Vec::new());
        encode_alp_f64(&special, &mut buf).unwrap();
        decode_alp_page_f64(&buf, 4096, &mut out).unwrap();
        assert_f64_bit_exact(&out, &special);
        encode_alprd_f64(&special, &mut buf).unwrap();
        decode_alp_page_f64(&buf, 4096, &mut out).unwrap();
        assert_f64_bit_exact(&out, &special);
    }

    #[test]
    fn high_entropy_scientific_floats_fall_back_to_alprd() {
        let sci: Vec<f64> = (1..=2048)
            .map(|i| 1.0 / (1.0 + (i as f64) * 1.0e-5 + 0.333_333_333_333_333_3))
            .collect();
        let (mut buf, mut out) = (Vec::new(), Vec::new());
        assert_eq!(encode_auto_f64(&sci, &mut buf).unwrap(), AlpScheme::AlpRd);
        assert!(buf.len() < sci.len() * 8);
        decode_alp_page_f64(&buf, 4096, &mut out).unwrap();
        assert_f64_bit_exact(&out, &sci);
    }

    #[test]
    fn boundary_vector_lengths_and_raw_fallback_roundtrip() {
        let (mut buf, mut out) = (Vec::new(), Vec::new());
        for len in [0usize, 1, 31, 32, 33, 1023, 1024, 1025, 2048] {
            let v: Vec<f64> = (0..len).map(|i| (i as f64) * 0.125 - 50.0).collect();
            encode_alp_f64(&v, &mut buf).unwrap();
            decode_alp_page_f64(&buf, len, &mut out).unwrap();
            assert_f64_bit_exact(&out, &v);
            encode_alprd_f64(&v, &mut buf).unwrap();
            decode_alp_page_f64(&buf, len, &mut out).unwrap();
            assert_f64_bit_exact(&out, &v);
        }
        let all_nans: Vec<f64> = (0..64)
            .map(|i| f64::from_bits(0x7FF8_0000_0000_0001 + i))
            .collect();
        encode_alp_f64(&all_nans, &mut buf).unwrap();
        assert_eq!(buf[16], ALP_MODE_RAW_FALLBACK);
        decode_alp_page_f64(&buf, 64, &mut out).unwrap();
        assert_f64_bit_exact(&out, &all_nans);
    }

    #[test]
    fn corrupt_truncated_and_oom_bomb_inputs_rejected() {
        let data: Vec<f64> = (0..100).map(|i| (i as f64) * 0.1).collect();
        let (mut valid_alp, mut valid_rd, mut out) = (Vec::new(), Vec::new(), Vec::new());
        encode_alp_f64(&data, &mut valid_alp).unwrap();
        encode_alprd_f64(&data, &mut valid_rd).unwrap();
        for cut in 0..valid_alp.len() {
            assert!(decode_alp_page_f64(&valid_alp[..cut], 1024, &mut out).is_err());
        }
        for cut in 0..valid_rd.len() {
            assert!(decode_alp_page_f64(&valid_rd[..cut], 1024, &mut out).is_err());
        }
        assert_eq!(
            decode_alp_page_f64(&valid_alp, 99, &mut out),
            Err(StyError::OutOfMemory)
        );
        let mut bomb = Vec::new();
        write_page_header(&mut bomb, ALP_SCHEME_DECIMAL, 1_000_000_000);
        assert!(decode_alp_page_f64(&bomb, usize::MAX, &mut out).is_err());
    }
}
