//! SIGMOD '24 Adaptive Lossless Floating-Point (ALP and ALPrd) `f32`/`f64` vector codec
//! (`no_std + alloc`, `#![forbid(unsafe_code)]`).
//!
//! Implements the `.sty` Stage-0 `Alp` (`0x03`) and `AlpRd` (`0x04`) wire formats over
//! 1,024-element vectors and 32-lane LSB bit-packing from `crate::model::columnar::encoding`,
//! guaranteeing bit-for-bit IEEE-754 roundtrips including `-0.0`, arbitrary `NaN` bit payloads,
//! subnormals, and `±Inf`.

#![forbid(unsafe_code)]
#![allow(dead_code)]

use alloc::vec::Vec;
use core::fmt;

use crate::model::columnar::encoding::{
    bit_width, bit_width_u32, pack32_u32, pack32_u64, unpack32_u32, unpack32_u64,
};

/// Stage-0 `alp_scheme` tag for decimal-scaled ALP (`Stage0::Alp = 0x03`).
pub(crate) const ALP_SCHEME_DECIMAL: u8 = 1;
/// Stage-0 `alp_scheme` tag for high-entropy ALPrd (`Stage0::AlpRd = 0x04`).
pub(crate) const ALP_SCHEME_RD: u8 = 2;
/// Fixed 1,024-element ALP/ALPrd vector size exponent (`1 << 10`).
pub(crate) const ALP_VEC_LOG2: u8 = 10;
/// Fixed 1,024-element ALP/ALPrd vector length.
pub(crate) const ALP_VECTOR_SIZE: usize = 1 << ALP_VEC_LOG2;
/// Fixed `AlpPageHeader` byte length.
pub(crate) const ALP_PAGE_HEADER_LEN: usize = 16;
/// Fixed `AlpVectorHeader` byte length.
pub(crate) const ALP_VECTOR_HEADER_LEN: usize = 24;
/// Fixed `AlpRdHeader` byte length.
pub(crate) const ALPRD_HEADER_LEN: usize = 24;
/// Fixed per-vector ALPrd mini-header byte length.
pub(crate) const ALPRD_VEC_HEADER_LEN: usize = 8;

const ALP_MODE_COMPRESSED: u8 = 1;
const ALP_MODE_RAW_FALLBACK: u8 = 0xFF;
const ALPRD_RAW_FALLBACK_EXC: u16 = 0xFFFF;
const SAMPLE_SIZE: usize = 32;
const RD_MAX_DICT: usize = 8;

const F64_SWEET: f64 = ((1u64 << 51) + (1u64 << 52)) as f64;
const F64_FAST_ROUND_LIMIT: f64 = (1u64 << 50) as f64;
const F32_SWEET: f32 = ((1u32 << 22) + (1u32 << 23)) as f32;
const F32_FAST_ROUND_LIMIT: f32 = (1u32 << 21) as f32;

const F64_POW10: [f64; 19] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18,
];
const F64_INV_POW10: [f64; 19] = [
    1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13, 1e-14,
    1e-15, 1e-16, 1e-17, 1e-18,
];
const F32_POW10: [f32; 11] = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10];
const F32_INV_POW10: [f32; 11] = [
    1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10,
];

/// Error returned when encoding or decoding an ALP / ALPrd page.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum AlpError {
    /// Input buffer ended before the declared header, vector, or exception payload completed.
    Truncated(&'static str),
    /// Header field, bit width, vector geometry, or exception position violated format invariants.
    Corrupt(&'static str),
    /// Allocation failed or decoded row count exceeded the caller's bounded ceiling.
    OutOfMemory,
    /// Float width or scheme tag is not supported by this codec.
    Unsupported(&'static str),
}

impl fmt::Display for AlpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated(msg) => write!(f, "truncated ALP stream: {msg}"),
            Self::Corrupt(msg) => write!(f, "corrupt ALP stream: {msg}"),
            Self::OutOfMemory => f.write_str("ALP codec memory or row limit exceeded"),
            Self::Unsupported(msg) => write!(f, "unsupported ALP configuration: {msg}"),
        }
    }
}

impl core::error::Error for AlpError {}

/// Selected ALP encoding scheme returned by adaptive encoders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum AlpScheme {
    /// Decimal-scaled ALP (`stage0_logical_codec = 0x03`, `alp_scheme = 1`).
    Alp,
    /// High-entropy split-bits ALPrd (`stage0_logical_codec = 0x04`, `alp_scheme = 2`).
    AlpRd,
}

#[inline(always)]
const fn align8(n: usize) -> Option<usize> {
    match n.checked_add(7) {
        Some(v) => Some(v & !7),
        None => None,
    }
}

#[inline]
fn pad_to_8(out: &mut Vec<u8>) {
    let rem = out.len() & 7;
    if rem != 0 {
        out.resize(out.len() + (8 - rem), 0);
    }
}

#[inline]
fn rd_u16(src: &[u8], off: usize) -> Result<u16, AlpError> {
    let b: [u8; 2] = src
        .get(off..off.checked_add(2).ok_or(AlpError::Truncated("u16"))?)
        .ok_or(AlpError::Truncated("u16"))?
        .try_into()
        .map_err(|_| AlpError::Truncated("u16"))?;
    Ok(u16::from_le_bytes(b))
}

#[inline]
fn rd_u32(src: &[u8], off: usize) -> Result<u32, AlpError> {
    let b: [u8; 4] = src
        .get(off..off.checked_add(4).ok_or(AlpError::Truncated("u32"))?)
        .ok_or(AlpError::Truncated("u32"))?
        .try_into()
        .map_err(|_| AlpError::Truncated("u32"))?;
    Ok(u32::from_le_bytes(b))
}

#[inline]
fn rd_i64(src: &[u8], off: usize) -> Result<i64, AlpError> {
    let b: [u8; 8] = src
        .get(off..off.checked_add(8).ok_or(AlpError::Truncated("i64"))?)
        .ok_or(AlpError::Truncated("i64"))?
        .try_into()
        .map_err(|_| AlpError::Truncated("i64"))?;
    Ok(i64::from_le_bytes(b))
}

/// Sealed monomorphization trait unifying `f64` and `f32` ALP / ALPrd hot loops with zero overhead.
trait AlpFloat: Copy {
    const WIDTH: usize;
    const BIT_SIZE: u8;
    const MAX_EXP: usize;
    const ZERO: Self;

    fn to_u64_bits(self) -> u64;
    fn from_u64_bits(bits: u64) -> Self;
    fn push_le(self, out: &mut Vec<u8>);
    fn decode_raw_slice(raw: &[u8], out: &mut Vec<Self>);
    fn patch_exceptions(out: &mut [Self], vec_start: usize, val_bytes: &[u8], pos_bytes: &[u8]);
    fn try_encode_lane(self, exp: usize, fac: usize) -> Option<i64>;
    fn decode_group(
        packed: &[u64; 32],
        take: usize,
        for_base: i64,
        exp: usize,
        fac: usize,
        out: &mut Vec<Self>,
    );
    fn check_for_base(for_base: i64) -> Result<(), AlpError>;
    fn pack_u64_group(lanes: &[u64; 32], bw: u8, dst: &mut [u8]);
    fn unpack_u64_group(src: &[u8], bw: u8, dst: &mut [u64; 32]);
}

impl AlpFloat for f64 {
    const WIDTH: usize = 8;
    const BIT_SIZE: u8 = 64;
    const MAX_EXP: usize = 18;
    const ZERO: Self = 0.0;

    #[inline(always)]
    fn to_u64_bits(self) -> u64 {
        self.to_bits()
    }
    #[inline(always)]
    fn from_u64_bits(bits: u64) -> Self {
        Self::from_bits(bits)
    }
    #[inline(always)]
    fn push_le(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_bits().to_le_bytes());
    }
    #[inline]
    fn decode_raw_slice(raw: &[u8], out: &mut Vec<Self>) {
        let (chunks, _) = raw.as_chunks::<8>();
        for &c in chunks {
            out.push(Self::from_bits(u64::from_le_bytes(c)));
        }
    }
    #[inline]
    fn patch_exceptions(out: &mut [Self], vec_start: usize, val_bytes: &[u8], pos_bytes: &[u8]) {
        let (vals, _) = val_bytes.as_chunks::<8>();
        let (poss, _) = pos_bytes.as_chunks::<2>();
        for (&vb, &pb) in vals.iter().zip(poss.iter()) {
            if let Some(slot) = out.get_mut(vec_start + usize::from(u16::from_le_bytes(pb))) {
                *slot = Self::from_bits(u64::from_le_bytes(vb));
            }
        }
    }
    #[inline(always)]
    fn try_encode_lane(self, exp: usize, fac: usize) -> Option<i64> {
        let x = self * F64_POW10[exp] * F64_INV_POW10[fac];
        if !x.is_finite() || x.abs() >= F64_FAST_ROUND_LIMIT {
            return None;
        }
        let iv = ((x + F64_SWEET) - F64_SWEET) as i64;
        let decoded = ((iv as f64) * F64_POW10[fac]) * F64_INV_POW10[exp];
        (decoded.to_bits() == self.to_bits()).then_some(iv)
    }
    #[inline(always)]
    fn decode_group(
        packed: &[u64; 32],
        take: usize,
        for_base: i64,
        exp: usize,
        fac: usize,
        out: &mut Vec<Self>,
    ) {
        let (mul_fac, mul_inv) = (F64_POW10[fac], F64_INV_POW10[exp]);
        for &lane in &packed[..take] {
            let iv = (lane as i64).wrapping_add(for_base);
            out.push(((iv as f64) * mul_fac) * mul_inv);
        }
    }
    #[inline(always)]
    fn check_for_base(_for_base: i64) -> Result<(), AlpError> {
        Ok(())
    }
    #[inline(always)]
    fn pack_u64_group(lanes: &[u64; 32], bw: u8, dst: &mut [u8]) {
        pack32_u64(lanes, bw, dst);
    }
    #[inline(always)]
    fn unpack_u64_group(src: &[u8], bw: u8, dst: &mut [u64; 32]) {
        unpack32_u64(src, bw, dst);
    }
}

impl AlpFloat for f32 {
    const WIDTH: usize = 4;
    const BIT_SIZE: u8 = 32;
    const MAX_EXP: usize = 10;
    const ZERO: Self = 0.0;

    #[inline(always)]
    fn to_u64_bits(self) -> u64 {
        u64::from(self.to_bits())
    }
    #[inline(always)]
    fn from_u64_bits(bits: u64) -> Self {
        Self::from_bits(bits as u32)
    }
    #[inline(always)]
    fn push_le(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_bits().to_le_bytes());
    }
    #[inline]
    fn decode_raw_slice(raw: &[u8], out: &mut Vec<Self>) {
        let (chunks, _) = raw.as_chunks::<4>();
        for &c in chunks {
            out.push(Self::from_bits(u32::from_le_bytes(c)));
        }
    }
    #[inline]
    fn patch_exceptions(out: &mut [Self], vec_start: usize, val_bytes: &[u8], pos_bytes: &[u8]) {
        let (vals, _) = val_bytes.as_chunks::<4>();
        let (poss, _) = pos_bytes.as_chunks::<2>();
        for (&vb, &pb) in vals.iter().zip(poss.iter()) {
            if let Some(slot) = out.get_mut(vec_start + usize::from(u16::from_le_bytes(pb))) {
                *slot = Self::from_bits(u32::from_le_bytes(vb));
            }
        }
    }
    #[inline(always)]
    fn try_encode_lane(self, exp: usize, fac: usize) -> Option<i64> {
        let x = self * F32_POW10[exp] * F32_INV_POW10[fac];
        if !x.is_finite() || x.abs() >= F32_FAST_ROUND_LIMIT {
            return None;
        }
        let iv = ((x + F32_SWEET) - F32_SWEET) as i32;
        let decoded = ((iv as f32) * F32_POW10[fac]) * F32_INV_POW10[exp];
        (decoded.to_bits() == self.to_bits()).then_some(i64::from(iv))
    }
    #[inline(always)]
    fn decode_group(
        packed: &[u64; 32],
        take: usize,
        for_base: i64,
        exp: usize,
        fac: usize,
        out: &mut Vec<Self>,
    ) {
        let (base, mul_fac, mul_inv) = (for_base as i32, F32_POW10[fac], F32_INV_POW10[exp]);
        for &lane in &packed[..take] {
            let iv = (lane as i32).wrapping_add(base);
            out.push(((iv as f32) * mul_fac) * mul_inv);
        }
    }
    #[inline(always)]
    fn check_for_base(for_base: i64) -> Result<(), AlpError> {
        i32::try_from(for_base)
            .map(|_| ())
            .map_err(|_| AlpError::Corrupt("f32 for_base out of i32 range"))
    }
    #[inline(always)]
    fn pack_u64_group(lanes: &[u64; 32], bw: u8, dst: &mut [u8]) {
        let mut u32_lanes = [0u32; 32];
        for (d, &s) in u32_lanes.iter_mut().zip(lanes.iter()) {
            *d = s as u32;
        }
        pack32_u32(&u32_lanes, bw, dst);
    }
    #[inline(always)]
    fn unpack_u64_group(src: &[u8], bw: u8, dst: &mut [u64; 32]) {
        let mut u32_lanes = [0u32; 32];
        unpack32_u32(src, bw, &mut u32_lanes);
        for (d, &s) in dst.iter_mut().zip(u32_lanes.iter()) {
            *d = u64::from(s);
        }
    }
}

fn fill_sample<T: Copy>(src: &[T], dst: &mut [T; SAMPLE_SIZE]) -> usize {
    if src.len() <= SAMPLE_SIZE {
        dst[..src.len()].copy_from_slice(src);
        return src.len();
    }
    let step = src.len() / SAMPLE_SIZE;
    for (i, slot) in dst.iter_mut().enumerate() {
        *slot = src[i * step];
    }
    SAMPLE_SIZE
}

fn search_best_exp_fac<F: AlpFloat>(chunk: &[F]) -> (u8, u8, usize, usize) {
    let mut sample = [F::ZERO; SAMPLE_SIZE];
    let sample_len = fill_sample(chunk, &mut sample);
    let sample = &sample[..sample_len];
    let exc_cost = usize::from(F::BIT_SIZE) + 16;

    let (mut best_e, mut best_f, mut best_bits, mut best_exc) = (0u8, 0u8, usize::MAX, sample_len);
    for e in 0..=F::MAX_EXP {
        for f in 0..=e {
            let (mut min_v, mut max_v, mut exc) = (i64::MAX, i64::MIN, 0usize);
            for &v in sample {
                if let Some(iv) = v.try_encode_lane(e, f) {
                    min_v = min_v.min(iv);
                    max_v = max_v.max(iv);
                } else {
                    exc += 1;
                }
            }
            let bw = if exc == sample_len {
                usize::from(F::BIT_SIZE)
            } else {
                usize::from(bit_width(max_v.wrapping_sub(min_v) as u64))
            };
            let est_bits = sample_len * bw + exc * exc_cost;
            if est_bits < best_bits || (est_bits == best_bits && exc < best_exc) {
                (best_bits, best_exc, best_e, best_f) = (est_bits, exc, e as u8, f as u8);
            }
        }
    }
    (best_e, best_f, best_exc, sample_len)
}

fn write_page_header(out: &mut Vec<u8>, scheme: u8, width: u8, total_values: u32) {
    let vec_cnt = total_values.div_ceil(ALP_VECTOR_SIZE as u32);
    out.extend_from_slice(&[scheme, width, ALP_VEC_LOG2, 0]);
    out.extend_from_slice(&total_values.to_le_bytes());
    out.extend_from_slice(&vec_cnt.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
}

#[allow(clippy::too_many_arguments)]
fn write_alp_vec_header(
    out: &mut Vec<u8>,
    mode: u8,
    exp_e: u8,
    fac_f: u8,
    bw: u8,
    elem_count: u16,
    exc_count: u16,
    for_base: i64,
    packed_len: u32,
) {
    out.extend_from_slice(&[mode, exp_e, fac_f, bw]);
    out.extend_from_slice(&elem_count.to_le_bytes());
    out.extend_from_slice(&exc_count.to_le_bytes());
    out.extend_from_slice(&for_base.to_le_bytes());
    out.extend_from_slice(&packed_len.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
}

fn emit_raw_fallback<F: AlpFloat>(chunk: &[F], out: &mut Vec<u8>) {
    write_alp_vec_header(
        out,
        ALP_MODE_RAW_FALLBACK,
        0,
        0,
        0,
        chunk.len() as u16,
        0,
        0,
        (chunk.len() * F::WIDTH) as u32,
    );
    for &v in chunk {
        v.push_le(out);
    }
    pad_to_8(out);
}

fn encode_alp_impl<F: AlpFloat>(values: &[F], out: &mut Vec<u8>) -> Result<(), AlpError> {
    let total_u32 = u32::try_from(values.len()).map_err(|_| AlpError::OutOfMemory)?;
    out.clear();
    write_page_header(out, ALP_SCHEME_DECIMAL, F::WIDTH as u8, total_u32);

    let mut ints = [0i64; ALP_VECTOR_SIZE];
    let (mut exc_vals, mut exc_pos, mut packed_buf) =
        (Vec::<F>::new(), Vec::<u16>::new(), Vec::new());

    for chunk in values.chunks(ALP_VECTOR_SIZE) {
        let elem_count = chunk.len();
        let (exp_e, fac_f, _, _) = search_best_exp_fac(chunk);
        let (e, f) = (usize::from(exp_e), usize::from(fac_f));

        exc_vals.clear();
        exc_pos.clear();
        let (mut min_v, mut max_v, mut first_valid) = (i64::MAX, i64::MIN, None);

        for (i, &v) in chunk.iter().enumerate() {
            if let Some(iv) = v.try_encode_lane(e, f) {
                ints[i] = iv;
                if first_valid.is_none() {
                    first_valid = Some(iv);
                }
                min_v = min_v.min(iv);
                max_v = max_v.max(iv);
            } else {
                ints[i] = 0;
                exc_vals.push(v);
                exc_pos.push(i as u16);
            }
        }

        let Some(fill_v) = first_valid else {
            emit_raw_fallback(chunk, out);
            continue;
        };
        for &p in &exc_pos {
            ints[usize::from(p)] = fill_v;
        }

        let bw = bit_width(max_v.wrapping_sub(min_v) as u64);
        let groups = elem_count.div_ceil(32);
        let packed_len = groups * 4 * usize::from(bw);
        let alp_body = align8(packed_len).ok_or(AlpError::OutOfMemory)?
            + align8(exc_vals.len() * (F::WIDTH + 2)).ok_or(AlpError::OutOfMemory)?;
        let raw_body = align8(elem_count * F::WIDTH).ok_or(AlpError::OutOfMemory)?;
        if alp_body >= raw_body {
            emit_raw_fallback(chunk, out);
            continue;
        }

        write_alp_vec_header(
            out,
            ALP_MODE_COMPRESSED,
            exp_e,
            fac_f,
            bw,
            elem_count as u16,
            exc_vals.len() as u16,
            min_v,
            packed_len as u32,
        );
        packed_buf.resize(packed_len, 0);
        let gb = usize::from(bw) * 4;
        for g in 0..groups {
            let mut lanes = [0u64; 32];
            let base = g * 32;
            let take = (elem_count - base).min(32);
            for k in 0..take {
                lanes[k] = ints[base + k].wrapping_sub(min_v) as u64;
            }
            if bw > 0 {
                F::pack_u64_group(&lanes, bw, &mut packed_buf[g * gb..]);
            }
        }
        out.extend_from_slice(&packed_buf);
        pad_to_8(out);
        for &v in &exc_vals {
            v.push_le(out);
        }
        for &p in &exc_pos {
            out.extend_from_slice(&p.to_le_bytes());
        }
        pad_to_8(out);
    }
    Ok(())
}

fn find_alprd_params(sample_bits: &[u64], total_bits: u8) -> (u8, u8, u8, [u16; RD_MAX_DICT]) {
    let (mut best_r, mut best_l, mut best_d, mut best_dict, mut best_cost) =
        (total_bits - 1, 0u8, 1u8, [0u16; RD_MAX_DICT], usize::MAX);
    if sample_bits.is_empty() {
        return (best_r, best_l, best_d, best_dict);
    }
    let min_r = total_bits.saturating_sub(16).max(1);
    let mut counts: Vec<(u16, usize)> = Vec::with_capacity(SAMPLE_SIZE);
    for r in min_r..total_bits {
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
            let ds = (idx + 1) as u8;
            let lbw = bit_width_u32(u32::from(ds - 1));
            let exc = sample_bits.len() - covered;
            let cost = sample_bits.len() * (usize::from(lbw) + usize::from(r)) + exc * 32;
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

fn encode_alprd_impl<F: AlpFloat>(values: &[F], out: &mut Vec<u8>) -> Result<(), AlpError> {
    let total_u32 = u32::try_from(values.len()).map_err(|_| AlpError::OutOfMemory)?;
    out.clear();
    write_page_header(out, ALP_SCHEME_RD, F::WIDTH as u8, total_u32);

    let mut sample_f = [F::ZERO; SAMPLE_SIZE];
    let sample_len = fill_sample(values, &mut sample_f);
    let mut sample_bits = [0u64; SAMPLE_SIZE];
    for i in 0..sample_len {
        sample_bits[i] = sample_f[i].to_u64_bits();
    }
    let (r, l, dict_size, left_dict) = find_alprd_params(&sample_bits[..sample_len], F::BIT_SIZE);
    out.extend_from_slice(&[r, l, dict_size, 0, 0, 0, 0, 0]);
    for &entry in &left_dict {
        out.extend_from_slice(&entry.to_le_bytes());
    }

    let active_dict = &left_dict[..usize::from(dict_size)];
    let right_mask = (1u64 << r) - 1;
    let mut left_idx = [0u32; ALP_VECTOR_SIZE];
    let mut right_parts = [0u64; ALP_VECTOR_SIZE];
    let (mut exc_left, mut exc_pos, mut packed_buf) =
        (Vec::<u16>::new(), Vec::<u16>::new(), Vec::new());

    for chunk in values.chunks(ALP_VECTOR_SIZE) {
        let elem_count = chunk.len();
        exc_left.clear();
        exc_pos.clear();
        for (i, &v) in chunk.iter().enumerate() {
            let bits = v.to_u64_bits();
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

        let groups = elem_count.div_ceil(32);
        let (left_bytes, right_bytes) = (groups * 4 * usize::from(l), groups * 4 * usize::from(r));
        let comp_body = align8(left_bytes).ok_or(AlpError::OutOfMemory)?
            + align8(right_bytes).ok_or(AlpError::OutOfMemory)?
            + align8(exc_left.len() * 4).ok_or(AlpError::OutOfMemory)?;
        let raw_body = align8(elem_count * F::WIDTH).ok_or(AlpError::OutOfMemory)?;

        if comp_body >= raw_body {
            out.extend_from_slice(&ALPRD_RAW_FALLBACK_EXC.to_le_bytes());
            out.extend_from_slice(&(elem_count as u16).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            for &v in chunk {
                v.push_le(out);
            }
            pad_to_8(out);
            continue;
        }

        out.extend_from_slice(&(exc_left.len() as u16).to_le_bytes());
        out.extend_from_slice(&(elem_count as u16).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());

        if l > 0 {
            packed_buf.resize(left_bytes, 0);
            let gb = usize::from(l) * 4;
            for g in 0..groups {
                let mut lanes = [0u32; 32];
                let base = g * 32;
                let take = (elem_count - base).min(32);
                lanes[..take].copy_from_slice(&left_idx[base..base + take]);
                pack32_u32(&lanes, l, &mut packed_buf[g * gb..]);
            }
            out.extend_from_slice(&packed_buf);
            pad_to_8(out);
        }

        packed_buf.resize(right_bytes, 0);
        let gb = usize::from(r) * 4;
        for g in 0..groups {
            let mut lanes = [0u64; 32];
            let base = g * 32;
            let take = (elem_count - base).min(32);
            lanes[..take].copy_from_slice(&right_parts[base..base + take]);
            F::pack_u64_group(&lanes, r, &mut packed_buf[g * gb..]);
        }
        out.extend_from_slice(&packed_buf);
        pad_to_8(out);

        for &lv in &exc_left {
            out.extend_from_slice(&lv.to_le_bytes());
        }
        for &p in &exc_pos {
            out.extend_from_slice(&p.to_le_bytes());
        }
        pad_to_8(out);
    }
    Ok(())
}

fn validate_exc_positions(
    pos_bytes: &[u8],
    exc_count: usize,
    elem_count: usize,
) -> Result<(), AlpError> {
    let expected = exc_count
        .checked_mul(2)
        .ok_or(AlpError::Corrupt("exception pos overflow"))?;
    if pos_bytes.len() != expected {
        return Err(AlpError::Truncated("exception positions"));
    }
    let (chunks, _) = pos_bytes.as_chunks::<2>();
    let mut prev: Option<u16> = None;
    for &c in chunks {
        let p = u16::from_le_bytes(c);
        if usize::from(p) >= elem_count {
            return Err(AlpError::Corrupt("exception position out of bounds"));
        }
        if prev.is_some_and(|last| p <= last) {
            return Err(AlpError::Corrupt(
                "exception positions not strictly ascending",
            ));
        }
        prev = Some(p);
    }
    Ok(())
}

fn take_aligned_slice<'a>(
    src: &'a [u8],
    pos: &mut usize,
    raw_len: usize,
    label: &'static str,
) -> Result<&'a [u8], AlpError> {
    let aligned = align8(raw_len).ok_or(AlpError::Corrupt("aligned len overflow"))?;
    let end = pos.checked_add(aligned).ok_or(AlpError::Truncated(label))?;
    let slice = src
        .get(*pos..pos.checked_add(raw_len).ok_or(AlpError::Truncated(label))?)
        .ok_or(AlpError::Truncated(label))?;
    if src.len() < end {
        return Err(AlpError::Truncated(label));
    }
    *pos = end;
    Ok(slice)
}

fn decode_page_impl<F: AlpFloat>(
    src: &[u8],
    max_rows: usize,
    out: &mut Vec<F>,
) -> Result<(), AlpError> {
    if src.len() < ALP_PAGE_HEADER_LEN {
        return Err(AlpError::Truncated("AlpPageHeader"));
    }
    let scheme = src[0];
    if scheme != ALP_SCHEME_DECIMAL && scheme != ALP_SCHEME_RD {
        return Err(AlpError::Unsupported("unknown ALP scheme"));
    }
    if src[1] != F::WIDTH as u8 {
        return Err(AlpError::Corrupt("ALP float width mismatch"));
    }
    if src[2] != ALP_VEC_LOG2 {
        return Err(AlpError::Unsupported("ALP vec_log2 must be 10"));
    }
    if src[3] != 0 || rd_u32(src, 12)? != 0 {
        return Err(AlpError::Corrupt("non-zero ALP page header reserved"));
    }
    let total_u32 = rd_u32(src, 4)?;
    let vec_u32 = rd_u32(src, 8)?;
    if vec_u32 != total_u32.div_ceil(ALP_VECTOR_SIZE as u32) {
        return Err(AlpError::Corrupt("ALP vector_count mismatch"));
    }
    let total_values = usize::try_from(total_u32).map_err(|_| AlpError::OutOfMemory)?;
    if total_values > max_rows {
        return Err(AlpError::OutOfMemory);
    }
    let vector_count = usize::try_from(vec_u32).map_err(|_| AlpError::OutOfMemory)?;

    out.clear();
    out.try_reserve_exact(total_values)
        .map_err(|_| AlpError::OutOfMemory)?;

    if scheme == ALP_SCHEME_DECIMAL {
        decode_alp_body(src, total_values, vector_count, out)
    } else {
        decode_alprd_body(src, total_values, vector_count, out)
    }
}

fn decode_alp_body<F: AlpFloat>(
    src: &[u8],
    total_values: usize,
    vector_count: usize,
    out: &mut Vec<F>,
) -> Result<(), AlpError> {
    let (mut pos, mut decoded_total) = (ALP_PAGE_HEADER_LEN, 0usize);
    for _ in 0..vector_count {
        let vh = src
            .get(
                pos..pos
                    .checked_add(ALP_VECTOR_HEADER_LEN)
                    .ok_or(AlpError::Truncated("AlpVectorHeader"))?,
            )
            .ok_or(AlpError::Truncated("AlpVectorHeader"))?;
        pos += ALP_VECTOR_HEADER_LEN;

        let (mode, exp_e, fac_f, bw) = (vh[0], usize::from(vh[1]), usize::from(vh[2]), vh[3]);
        let elem_count = usize::from(rd_u16(vh, 4)?);
        let exc_count = usize::from(rd_u16(vh, 6)?);
        let for_base = rd_i64(vh, 8)?;
        let packed_len = usize::try_from(rd_u32(vh, 16)?).map_err(|_| AlpError::OutOfMemory)?;
        if rd_u32(vh, 20)? != 0 || elem_count == 0 || elem_count > ALP_VECTOR_SIZE {
            return Err(AlpError::Corrupt("invalid AlpVectorHeader"));
        }
        let next_total = decoded_total
            .checked_add(elem_count)
            .ok_or(AlpError::Corrupt("ALP row overflow"))?;
        if next_total > total_values {
            return Err(AlpError::Corrupt("ALP vectors exceed total_values"));
        }

        let vec_start = out.len();
        if mode == ALP_MODE_RAW_FALLBACK {
            let raw_bytes = elem_count * F::WIDTH;
            if packed_len != raw_bytes || exc_count != 0 {
                return Err(AlpError::Corrupt("invalid raw fallback header"));
            }
            let raw = take_aligned_slice(src, &mut pos, raw_bytes, "raw payload")?;
            F::decode_raw_slice(raw, out);
        } else if mode == ALP_MODE_COMPRESSED {
            F::check_for_base(for_base)?;
            if exp_e > F::MAX_EXP || fac_f > exp_e || bw > F::BIT_SIZE || exc_count > elem_count {
                return Err(AlpError::Corrupt("invalid ALP parameters"));
            }
            let groups = elem_count.div_ceil(32);
            if packed_len != groups * 4 * usize::from(bw) {
                return Err(AlpError::Corrupt("ALP packed_byte_len mismatch"));
            }
            let packed = take_aligned_slice(src, &mut pos, packed_len, "packed ints")?;
            let (gb, mut lanes, mut rem) = (usize::from(bw) * 4, [0u64; 32], elem_count);
            for g in 0..groups {
                if bw == 0 {
                    lanes = [0u64; 32];
                } else {
                    F::unpack_u64_group(&packed[g * gb..], bw, &mut lanes);
                }
                let take = rem.min(32);
                F::decode_group(&lanes, take, for_base, exp_e, fac_f, out);
                rem -= take;
            }
            let exc_vals_len = exc_count * F::WIDTH;
            let exc_pos_len = exc_count * 2;
            let exc_all =
                take_aligned_slice(src, &mut pos, exc_vals_len + exc_pos_len, "exceptions")?;
            let (val_bytes, pos_bytes) = exc_all.split_at(exc_vals_len);
            validate_exc_positions(pos_bytes, exc_count, elem_count)?;
            F::patch_exceptions(out, vec_start, val_bytes, pos_bytes);
        } else {
            return Err(AlpError::Corrupt("unknown ALP vector mode"));
        }
        decoded_total = next_total;
    }

    if decoded_total != total_values || pos != src.len() {
        return Err(AlpError::Corrupt(
            "ALP trailing bytes or row count mismatch",
        ));
    }
    Ok(())
}

fn decode_alprd_body<F: AlpFloat>(
    src: &[u8],
    total_values: usize,
    vector_count: usize,
    out: &mut Vec<F>,
) -> Result<(), AlpError> {
    let h = src
        .get(ALP_PAGE_HEADER_LEN..ALP_PAGE_HEADER_LEN + ALPRD_HEADER_LEN)
        .ok_or(AlpError::Truncated("AlpRdHeader"))?;
    let (r, l, dict_size) = (h[0], h[1], usize::from(h[2]));
    let min_r = F::BIT_SIZE.saturating_sub(16).max(1);
    if h[3..8] != [0u8; 5]
        || r < min_r
        || r >= F::BIT_SIZE
        || l > 3
        || dict_size == 0
        || dict_size > RD_MAX_DICT
    {
        return Err(AlpError::Corrupt("invalid AlpRdHeader"));
    }
    let mut left_dict = [0u16; RD_MAX_DICT];
    for (i, slot) in left_dict.iter_mut().enumerate() {
        *slot = rd_u16(h, 8 + i * 2)?;
    }

    let (mut pos, mut decoded_total) = (ALP_PAGE_HEADER_LEN + ALPRD_HEADER_LEN, 0usize);
    let right_mask = (1u64 << r) - 1;

    for _ in 0..vector_count {
        let mh = src
            .get(
                pos..pos
                    .checked_add(ALPRD_VEC_HEADER_LEN)
                    .ok_or(AlpError::Truncated("AlpRd mini-header"))?,
            )
            .ok_or(AlpError::Truncated("AlpRd mini-header"))?;
        pos += ALPRD_VEC_HEADER_LEN;

        let exc_raw = rd_u16(mh, 0)?;
        let elem_count = usize::from(rd_u16(mh, 2)?);
        if rd_u32(mh, 4)? != 0 || elem_count == 0 || elem_count > ALP_VECTOR_SIZE {
            return Err(AlpError::Corrupt("invalid ALPrd mini-header"));
        }
        let next_total = decoded_total
            .checked_add(elem_count)
            .ok_or(AlpError::Corrupt("ALPrd row overflow"))?;
        if next_total > total_values {
            return Err(AlpError::Corrupt("ALPrd vectors exceed total_values"));
        }

        let vec_start = out.len();
        if exc_raw == ALPRD_RAW_FALLBACK_EXC {
            let raw = take_aligned_slice(src, &mut pos, elem_count * F::WIDTH, "ALPrd raw")?;
            F::decode_raw_slice(raw, out);
        } else {
            let exc_count = usize::from(exc_raw);
            if exc_count > elem_count {
                return Err(AlpError::Corrupt("ALPrd exc_count > elem_count"));
            }
            let groups = elem_count.div_ceil(32);
            let left_bytes =
                take_aligned_slice(src, &mut pos, groups * 4 * usize::from(l), "left idx")?;
            let right_bytes =
                take_aligned_slice(src, &mut pos, groups * 4 * usize::from(r), "right bits")?;

            let (l_gb, r_gb) = (usize::from(l) * 4, usize::from(r) * 4);
            let (mut l_lanes, mut r_lanes, mut rem) = ([0u32; 32], [0u64; 32], elem_count);
            for g in 0..groups {
                if l == 0 {
                    l_lanes = [0u32; 32];
                } else {
                    unpack32_u32(&left_bytes[g * l_gb..], l, &mut l_lanes);
                }
                F::unpack_u64_group(&right_bytes[g * r_gb..], r, &mut r_lanes);
                let take = rem.min(32);
                for k in 0..take {
                    let idx = l_lanes[k] as usize;
                    if idx >= dict_size {
                        return Err(AlpError::Corrupt("ALPrd dictionary index out of bounds"));
                    }
                    out.push(F::from_u64_bits(
                        (u64::from(left_dict[idx]) << r) | r_lanes[k],
                    ));
                }
                rem -= take;
            }

            let exc_all = take_aligned_slice(src, &mut pos, exc_count * 4, "ALPrd exceptions")?;
            let (exc_left_bytes, exc_pos_bytes) = exc_all.split_at(exc_count * 2);
            validate_exc_positions(exc_pos_bytes, exc_count, elem_count)?;
            let (l_chunks, _) = exc_left_bytes.as_chunks::<2>();
            let (p_chunks, _) = exc_pos_bytes.as_chunks::<2>();
            for (&lb, &pb) in l_chunks.iter().zip(p_chunks.iter()) {
                let idx = vec_start + usize::from(u16::from_le_bytes(pb));
                if let Some(slot) = out.get_mut(idx) {
                    let right = slot.to_u64_bits() & right_mask;
                    let left = u64::from(u16::from_le_bytes(lb));
                    *slot = F::from_u64_bits((left << r) | right);
                }
            }
        }
        decoded_total = next_total;
    }

    if decoded_total != total_values || pos != src.len() {
        return Err(AlpError::Corrupt(
            "ALPrd trailing bytes or row count mismatch",
        ));
    }
    Ok(())
}

/// Encodes `f64` values using decimal-scaled ALP (`alp_scheme = 1`).
pub(crate) fn encode_alp_f64(values: &[f64], out: &mut Vec<u8>) -> Result<(), AlpError> {
    encode_alp_impl(values, out)
}

/// Encodes `f32` values using decimal-scaled ALP (`alp_scheme = 1`).
pub(crate) fn encode_alp_f32(values: &[f32], out: &mut Vec<u8>) -> Result<(), AlpError> {
    encode_alp_impl(values, out)
}

/// Encodes `f64` values using high-entropy ALPrd (`alp_scheme = 2`).
pub(crate) fn encode_alprd_f64(values: &[f64], out: &mut Vec<u8>) -> Result<(), AlpError> {
    encode_alprd_impl(values, out)
}

/// Encodes `f32` values using high-entropy ALPrd (`alp_scheme = 2`).
pub(crate) fn encode_alprd_f32(values: &[f32], out: &mut Vec<u8>) -> Result<(), AlpError> {
    encode_alprd_impl(values, out)
}

/// Adaptively encodes `f64` values with ALP or falls back to ALPrd when exception rate exceeds 10%.
pub(crate) fn encode_auto_f64(values: &[f64], out: &mut Vec<u8>) -> Result<AlpScheme, AlpError> {
    if !values.is_empty() {
        let (_, _, exc, sample_len) = search_best_exp_fac(values);
        if exc * 10 > sample_len {
            encode_alprd_f64(values, out)?;
            return Ok(AlpScheme::AlpRd);
        }
    }
    encode_alp_f64(values, out)?;
    Ok(AlpScheme::Alp)
}

/// Adaptively encodes `f32` values with ALP or falls back to ALPrd when exception rate exceeds 10%.
pub(crate) fn encode_auto_f32(values: &[f32], out: &mut Vec<u8>) -> Result<AlpScheme, AlpError> {
    if !values.is_empty() {
        let (_, _, exc, sample_len) = search_best_exp_fac(values);
        if exc * 10 > sample_len {
            encode_alprd_f32(values, out)?;
            return Ok(AlpScheme::AlpRd);
        }
    }
    encode_alp_f32(values, out)?;
    Ok(AlpScheme::Alp)
}

/// Decodes either an `Alp` (`0x03`) or `AlpRd` (`0x04`) `f64` Stage-0 payload into `out`,
/// enforcing `max_rows` and strict bounds/ordering checks with zero panics.
pub(crate) fn decode_alp_page_f64(
    src: &[u8],
    max_rows: usize,
    out: &mut Vec<f64>,
) -> Result<(), AlpError> {
    decode_page_impl(src, max_rows, out)
}

/// Decodes either an `Alp` (`0x03`) or `AlpRd` (`0x04`) `f32` Stage-0 payload into `out`,
/// enforcing `max_rows` and strict bounds/ordering checks with zero panics.
pub(crate) fn decode_alp_page_f32(
    src: &[u8],
    max_rows: usize,
    out: &mut Vec<f32>,
) -> Result<(), AlpError> {
    decode_page_impl(src, max_rows, out)
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;

    fn assert_f64_bit_exact(actual: &[f64], expected: &[f64]) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(a.to_bits(), e.to_bits(), "f64 bit mismatch at index {i}");
        }
    }

    fn assert_f32_bit_exact(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(a.to_bits(), e.to_bits(), "f32 bit mismatch at index {i}");
        }
    }

    #[test]
    fn financial_decimals_f64_and_f32_compress_and_roundtrip() {
        let prices_f64: Vec<f64> = (0..2048)
            .map(|i| ((10_000 + (i as i64 % 373) - 180) as f64) / 100.0)
            .collect();
        let mut encoded = Vec::new();
        assert_eq!(
            encode_auto_f64(&prices_f64, &mut encoded).unwrap(),
            AlpScheme::Alp
        );
        assert!(encoded.len() < prices_f64.len() * 8 / 3);
        let mut decoded = Vec::new();
        decode_alp_page_f64(&encoded, 4096, &mut decoded).unwrap();
        assert_f64_bit_exact(&decoded, &prices_f64);

        let prices_f32: Vec<f32> = (0..2048)
            .map(|i| ((5000 + (i as i32 % 211) - 100) as f32) / 100.0)
            .collect();
        assert_eq!(
            encode_auto_f32(&prices_f32, &mut encoded).unwrap(),
            AlpScheme::Alp
        );
        assert!(encoded.len() < prices_f32.len() * 4 / 2);
        let mut decoded32 = Vec::new();
        decode_alp_page_f32(&encoded, 4096, &mut decoded32).unwrap();
        assert_f32_bit_exact(&decoded32, &prices_f32);
    }

    #[test]
    fn ieee754_special_bit_patterns_exact_roundtrip() {
        let mut special_f64 = vec![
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
        for i in 0..1024 {
            special_f64.push((i as f64) * 0.25);
        }
        let (mut buf, mut out) = (Vec::new(), Vec::new());
        encode_alp_f64(&special_f64, &mut buf).unwrap();
        decode_alp_page_f64(&buf, 4096, &mut out).unwrap();
        assert_f64_bit_exact(&out, &special_f64);

        encode_alprd_f64(&special_f64, &mut buf).unwrap();
        decode_alp_page_f64(&buf, 4096, &mut out).unwrap();
        assert_f64_bit_exact(&out, &special_f64);

        let special_f32 = vec![
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0x7FC0_0001),
            f32::from_bits(0xFFC1_2345),
            f32::from_bits(0x7F80_0001),
            f32::from_bits(0x0000_0001),
            f32::from_bits(0x8000_0001),
            f32::MIN,
            f32::MAX,
            1.25,
            -3.5,
        ];
        let mut out32 = Vec::new();
        encode_alp_f32(&special_f32, &mut buf).unwrap();
        decode_alp_page_f32(&buf, 64, &mut out32).unwrap();
        assert_f32_bit_exact(&out32, &special_f32);

        encode_alprd_f32(&special_f32, &mut buf).unwrap();
        decode_alp_page_f32(&buf, 64, &mut out32).unwrap();
        assert_f32_bit_exact(&out32, &special_f32);
    }

    #[test]
    fn high_entropy_scientific_floats_fall_back_to_alprd() {
        let sci_f64: Vec<f64> = (1..=2048)
            .map(|i| 1.0 / (1.0 + (i as f64) * 1.0e-5 + 0.333_333_333_333_333_3))
            .collect();
        let (mut buf, mut out) = (Vec::new(), Vec::new());
        assert_eq!(
            encode_auto_f64(&sci_f64, &mut buf).unwrap(),
            AlpScheme::AlpRd
        );
        assert!(buf.len() < sci_f64.len() * 8);
        decode_alp_page_f64(&buf, 4096, &mut out).unwrap();
        assert_f64_bit_exact(&out, &sci_f64);

        let sci_f32: Vec<f32> = (1..=2048)
            .map(|i| 1.0f32 / (1.0f32 + (i as f32) * 1.0e-5 + 0.333_333_34))
            .collect();
        let mut out32 = Vec::new();
        assert_eq!(
            encode_auto_f32(&sci_f32, &mut buf).unwrap(),
            AlpScheme::AlpRd
        );
        decode_alp_page_f32(&buf, 4096, &mut out32).unwrap();
        assert_f32_bit_exact(&out32, &sci_f32);
    }

    #[test]
    fn boundary_vector_lengths_roundtrip() {
        let (mut buf, mut out64, mut out32) = (Vec::new(), Vec::new(), Vec::new());
        for len in [0usize, 1, 31, 32, 33, 1023, 1024, 1025, 2048] {
            let v64: Vec<f64> = (0..len).map(|i| (i as f64) * 0.125 - 50.0).collect();
            encode_alp_f64(&v64, &mut buf).unwrap();
            decode_alp_page_f64(&buf, len, &mut out64).unwrap();
            assert_f64_bit_exact(&out64, &v64);
            encode_alprd_f64(&v64, &mut buf).unwrap();
            decode_alp_page_f64(&buf, len, &mut out64).unwrap();
            assert_f64_bit_exact(&out64, &v64);

            let v32: Vec<f32> = (0..len).map(|i| (i as f32) * 0.125 - 50.0).collect();
            encode_alp_f32(&v32, &mut buf).unwrap();
            decode_alp_page_f32(&buf, len, &mut out32).unwrap();
            assert_f32_bit_exact(&out32, &v32);
            encode_alprd_f32(&v32, &mut buf).unwrap();
            decode_alp_page_f32(&buf, len, &mut out32).unwrap();
            assert_f32_bit_exact(&out32, &v32);
        }
    }

    #[test]
    fn all_exception_vector_falls_back_to_raw_cleanly() {
        let all_nans: Vec<f64> = (0..64)
            .map(|i| f64::from_bits(0x7FF8_0000_0000_0001 + i))
            .collect();
        let (mut buf, mut out) = (Vec::new(), Vec::new());
        encode_alp_f64(&all_nans, &mut buf).unwrap();
        assert_eq!(buf[ALP_PAGE_HEADER_LEN], ALP_MODE_RAW_FALLBACK);
        decode_alp_page_f64(&buf, 64, &mut out).unwrap();
        assert_f64_bit_exact(&out, &all_nans);
    }

    #[test]
    fn corrupt_and_truncated_inputs_rejected_without_panic() {
        let data: Vec<f64> = (0..100).map(|i| (i as f64) * 0.1).collect();
        let (mut valid_alp, mut valid_rd) = (Vec::new(), Vec::new());
        encode_alp_f64(&data, &mut valid_alp).unwrap();
        encode_alprd_f64(&data, &mut valid_rd).unwrap();

        let (mut out, mut out32) = (Vec::new(), Vec::new());
        for cut in 0..valid_alp.len() {
            assert!(decode_alp_page_f64(&valid_alp[..cut], 1024, &mut out).is_err());
        }
        for cut in 0..valid_rd.len() {
            assert!(decode_alp_page_f64(&valid_rd[..cut], 1024, &mut out).is_err());
        }
        assert_eq!(
            decode_alp_page_f64(&valid_alp, 99, &mut out),
            Err(AlpError::OutOfMemory)
        );
        assert!(decode_alp_page_f32(&valid_alp, 1024, &mut out32).is_err());

        let mut bad = valid_alp.clone();
        bad[3] = 1;
        assert!(decode_alp_page_f64(&bad, 1024, &mut out).is_err());

        let mut bad_exp = valid_alp;
        bad_exp[ALP_PAGE_HEADER_LEN + 1] = 25;
        assert!(decode_alp_page_f64(&bad_exp, 1024, &mut out).is_err());

        let mut bad_rd = valid_rd;
        bad_rd[ALP_PAGE_HEADER_LEN + 2] = 0;
        assert!(decode_alp_page_f64(&bad_rd, 1024, &mut out).is_err());
        bad_rd[ALP_PAGE_HEADER_LEN + 2] = 9;
        assert!(decode_alp_page_f64(&bad_rd, 1024, &mut out).is_err());

        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut fuzz = vec![0u8; 256];
        for len in [0usize, 1, 15, 16, 24, 40, 64, 128, 256] {
            for _ in 0..32 {
                for b in &mut fuzz[..len] {
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    *b = rng as u8;
                }
                let _ = decode_alp_page_f64(&fuzz[..len], 2048, &mut out);
                let _ = decode_alp_page_f32(&fuzz[..len], 2048, &mut out32);
            }
        }
    }
}
