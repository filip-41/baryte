//! SIMD-accelerated UTF-8 validation across all supported [`IsaTier`]s.
//!
//! Uses the Keiser-Lemire byte-transition lookup algorithm with a pure-ASCII 64-byte fast skip
//! across ARM64 NEON, x86-64 SSE4.2 (`X86V2`), AVX2 (`X86V3`/`X86V4`), WebAssembly SIMD128, and
//! a portable SWAR/scalar fallback. Tails shorter than 64 bytes are stack-copied or validated
//! via `core::str::from_utf8` so no SIMD load ever reads past `bytes.len()`.

use crate::kern::{IsaTier, detect_tier};

#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
mod kl_lut {
    pub(crate) static KL_BEFORE_HIGH: [u8; 16] =
        [2, 2, 2, 2, 2, 2, 2, 2, 128, 128, 128, 128, 33, 1, 21, 73];
    pub(crate) static KL_BEFORE_LOW: [u8; 16] = [
        231, 163, 131, 131, 139, 203, 203, 203, 203, 203, 203, 203, 203, 219, 203, 203,
    ];
    pub(crate) static KL_OWN_HIGH: [u8; 16] =
        [1, 1, 1, 1, 1, 1, 1, 1, 230, 174, 186, 186, 1, 1, 1, 1];
    pub(crate) static KL_OPEN_LIMIT: [u8; 16] = [
        255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 0xEF, 0xDF, 0xBF,
    ];
}
#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
pub(crate) use kl_lut::{KL_BEFORE_HIGH, KL_BEFORE_LOW, KL_OPEN_LIMIT, KL_OWN_HIGH};

/// Fast inline pure-ASCII check for short slices (`< 64 B`) using 8-byte SWAR loads.
#[inline(always)]
fn is_ascii_short(bytes: &[u8]) -> bool {
    let mut i = 0usize;
    let len = bytes.len();
    let ptr = bytes.as_ptr();
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len` guards the unaligned 8-byte load within `bytes`.
        let w = unsafe { ptr.add(i).cast::<u64>().read_unaligned() };
        if (w & 0x8080_8080_8080_8080) != 0 {
            return false;
        }
        i += 8;
    }
    let mut acc = 0u8;
    while i < len {
        // SAFETY: `i < len`.
        acc |= unsafe { *ptr.add(i) };
        i += 1;
    }
    acc < 0x80
}

#[inline]
fn validate_utf8_portable(bytes: &[u8]) -> bool {
    core::str::from_utf8(bytes).is_ok()
}

#[allow(dead_code)]
#[inline(always)]
fn scan_ascii_shufti_scalar(src: &[u8], lo_lut: &[u8; 16], hi_lut: &[u8; 16]) -> usize {
    let mut i = 0usize;
    let len = src.len();
    while i < len {
        let b = src[i];
        if (lo_lut[(b & 0x0F) as usize] & hi_lut[(b >> 4) as usize]) == 0 {
            return i;
        }
        i += 1;
    }
    len
}

#[cfg(target_arch = "aarch64")]
pub(crate) mod neon_impl {
    use core::arch::aarch64::*;

    use super::{KL_BEFORE_HIGH, KL_BEFORE_LOW, KL_OPEN_LIMIT, KL_OWN_HIGH};

    #[cfg_attr(target_feature = "neon", inline(always))]
    #[cfg_attr(not(target_feature = "neon"), inline, target_feature(enable = "neon"))]
    pub(crate) unsafe fn kl_step_16(
        prev: uint8x16_t,
        prev_lead: uint8x16_t,
        v: uint8x16_t,
        bh: uint8x16_t,
        bl: uint8x16_t,
        oh: uint8x16_t,
    ) -> (uint8x16_t, uint8x16_t) {
        // SAFETY: NEON support verified by caller.
        unsafe {
            let p1 = vextq_u8::<15>(prev, v);
            let cur_lead = vorrq_u8(
                vqsubq_u8(v, vdupq_n_u8(0xE0 - 0x80)),
                vqsubq_u8(p1, vdupq_n_u8(0xF0 - 0x80)),
            );
            let ext = vextq_u8::<14>(prev_lead, cur_lead);
            let mask_0f = vdupq_n_u8(0x0F);
            let pairs = vandq_u8(
                vandq_u8(
                    vqtbl1q_u8(bh, vshrq_n_u8::<4>(p1)),
                    vqtbl1q_u8(bl, vandq_u8(p1, mask_0f)),
                ),
                vqtbl1q_u8(oh, vshrq_n_u8::<4>(v)),
            );
            #[cfg(all(target_feature = "sha3", not(miri)))]
            let err = vbcaxq_u8(pairs, ext, vdupq_n_u8(0x7F));
            #[cfg(not(all(target_feature = "sha3", not(miri))))]
            let err = veorq_u8(vandq_u8(ext, vdupq_n_u8(0x80)), pairs);
            (err, cur_lead)
        }
    }

    #[cfg_attr(target_feature = "neon", inline(always))]
    #[cfg_attr(not(target_feature = "neon"), inline, target_feature(enable = "neon"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn kl_validate_tail_64(
        p: *const u8,
        copy_len: usize,
        pr: uint8x16_t,
        pl: uint8x16_t,
        bh: uint8x16_t,
        bl: uint8x16_t,
        oh: uint8x16_t,
        lim: uint8x16_t,
        check_open_tail: bool,
    ) -> (uint8x16_t, bool) {
        let mut tail = [0u8; 64];
        // SAFETY: Caller guarantees `copy_len <= 64` and `copy_len` readable bytes at `p`.
        unsafe {
            if copy_len > 0 {
                core::ptr::copy_nonoverlapping(p, tail.as_mut_ptr(), copy_len);
            }
            let t0 = vld1q_u8(tail.as_ptr());
            let t1 = vld1q_u8(tail.as_ptr().add(16));
            let t2 = vld1q_u8(tail.as_ptr().add(32));
            let t3 = vld1q_u8(tail.as_ptr().add(48));
            let has_hi = vmaxvq_u8(vorrq_u8(vorrq_u8(t0, t1), vorrq_u8(t2, t3))) >= 0x80;
            let (e0, l0) = kl_step_16(pr, pl, t0, bh, bl, oh);
            let (e1, l1) = kl_step_16(t0, l0, t1, bh, bl, oh);
            let (e2, l2) = kl_step_16(t1, l1, t2, bh, bl, oh);
            let (e3, _) = kl_step_16(t2, l2, t3, bh, bl, oh);
            let mut e = vorrq_u8(vorrq_u8(e0, e1), vorrq_u8(e2, e3));
            if check_open_tail {
                e = vorrq_u8(e, vqsubq_u8(t3, lim));
            }
            (e, has_hi)
        }
    }

    #[cfg_attr(target_feature = "neon", inline)]
    #[cfg_attr(not(target_feature = "neon"), inline, target_feature(enable = "neon"))]
    pub(super) unsafe fn validate_utf8_neon(bytes: &[u8]) -> bool {
        let mut p = bytes.as_ptr();
        let len = bytes.len();
        // SAFETY: Static 16-byte LUTs and NEON support verified by caller; all loads bounded by `end`.
        unsafe {
            let end = p.add(len);
            let bh = vld1q_u8(KL_BEFORE_HIGH.as_ptr());
            let bl = vld1q_u8(KL_BEFORE_LOW.as_ptr());
            let oh = vld1q_u8(KL_OWN_HIGH.as_ptr());
            let lim = vld1q_u8(KL_OPEN_LIMIT.as_ptr());
            let zero = vdupq_n_u8(0);

            let mut pr = zero;
            let mut pl = zero;
            let mut err = zero;
            let mut high = false;

            if len >= 64 {
                let end64 = end.sub(64);
                while p <= end64 {
                    let v0 = vld1q_u8(p);
                    let v1 = vld1q_u8(p.add(16));
                    let v2 = vld1q_u8(p.add(32));
                    let v3 = vld1q_u8(p.add(48));
                    let v_or = vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3));
                    let is_ascii =
                        (vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpmaxq_u8(v_or, v_or)))
                            & 0x8080_8080_8080_8080)
                            == 0;
                    if is_ascii {
                        if high {
                            err = vorrq_u8(err, vqsubq_u8(pr, lim));
                            pr = zero;
                            pl = zero;
                            high = false;
                        }
                    } else {
                        let (e0, l0) = kl_step_16(pr, pl, v0, bh, bl, oh);
                        let (e1, l1) = kl_step_16(v0, l0, v1, bh, bl, oh);
                        let (e2, l2) = kl_step_16(v1, l1, v2, bh, bl, oh);
                        let (e3, l3) = kl_step_16(v2, l2, v3, bh, bl, oh);
                        err = vorrq_u8(err, vorrq_u8(vorrq_u8(e0, e1), vorrq_u8(e2, e3)));
                        pr = v3;
                        pl = l3;
                        high = true;
                    }
                    p = p.add(64);
                }
            }

            let rem = end.offset_from(p) as usize;
            if rem > 0 {
                if super::is_ascii_short(core::slice::from_raw_parts(p, rem)) {
                    if high {
                        err = vorrq_u8(err, vqsubq_u8(pr, lim));
                    }
                } else {
                    let (e, _) = kl_validate_tail_64(p, rem, pr, pl, bh, bl, oh, lim, true);
                    err = vorrq_u8(err, e);
                }
            } else if high {
                err = vorrq_u8(err, vqsubq_u8(pr, lim));
            }

            vmaxvq_u8(err) == 0
        }
    }

    #[allow(dead_code)]
    #[cfg_attr(target_feature = "neon", inline(always))]
    #[cfg_attr(not(target_feature = "neon"), inline, target_feature(enable = "neon"))]
    pub(super) unsafe fn scan_ascii_shufti_neon(
        src: &[u8],
        lo_lut: &[u8; 16],
        hi_lut: &[u8; 16],
    ) -> usize {
        let len = src.len();
        let ptr = src.as_ptr();
        let mut off = 0usize;
        // SAFETY: NEON support verified by caller; `lo_lut`/`hi_lut` are 16-byte arrays;
        // every 16-byte load is bounded by `off + 16 <= len`.
        unsafe {
            let lo_v = vld1q_u8(lo_lut.as_ptr());
            let hi_v = vld1q_u8(hi_lut.as_ptr());
            let mask_0f = vdupq_n_u8(0x0F);
            while off + 16 <= len {
                let v = vld1q_u8(ptr.add(off));
                let lo_res = vqtbl1q_u8(lo_v, vandq_u8(v, mask_0f));
                let hi_res = vqtbl1q_u8(hi_v, vshrq_n_u8::<4>(v));
                let non_match = vmvnq_u8(vtstq_u8(lo_res, hi_res));
                let nib = vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(
                    vreinterpretq_u16_u8(non_match),
                )));
                if nib != 0 {
                    return off + (nib.trailing_zeros() as usize >> 2);
                }
                off += 16;
            }
        }
        off + super::scan_ascii_shufti_scalar(&src[off..], lo_lut, hi_lut)
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod x86_impl {
    use core::arch::x86_64::*;

    use super::{KL_BEFORE_HIGH, KL_BEFORE_LOW, KL_OPEN_LIMIT, KL_OWN_HIGH};

    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt")]
    pub(crate) unsafe fn kl_step_16_sse(
        prev: __m128i,
        prev_lead: __m128i,
        v: __m128i,
        bh: __m128i,
        bl: __m128i,
        oh: __m128i,
    ) -> (__m128i, __m128i) {
        let p1 = _mm_alignr_epi8(v, prev, 15);
        let cur_lead = _mm_or_si128(
            _mm_subs_epu8(v, _mm_set1_epi8((0xE0u8 - 0x80u8) as i8)),
            _mm_subs_epu8(p1, _mm_set1_epi8((0xF0u8 - 0x80u8) as i8)),
        );
        let must = _mm_and_si128(
            _mm_alignr_epi8(cur_lead, prev_lead, 14),
            _mm_set1_epi8(0x80u8 as i8),
        );
        let mask_0f = _mm_set1_epi8(0x0F);
        let p1_hi = _mm_and_si128(_mm_srli_epi16(p1, 4), mask_0f);
        let p1_lo = _mm_and_si128(p1, mask_0f);
        let v_hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask_0f);
        let pairs = _mm_and_si128(
            _mm_and_si128(_mm_shuffle_epi8(bh, p1_hi), _mm_shuffle_epi8(bl, p1_lo)),
            _mm_shuffle_epi8(oh, v_hi),
        );
        (_mm_xor_si128(must, pairs), cur_lead)
    }

    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn kl_validate_tail_64_sse(
        p: *const u8,
        copy_len: usize,
        pr: __m128i,
        pl: __m128i,
        bh: __m128i,
        bl: __m128i,
        oh: __m128i,
        lim: __m128i,
        check_open_tail: bool,
    ) -> (__m128i, bool) {
        let mut tail = [0u8; 64];
        // SAFETY: Caller guarantees `copy_len <= 64` and `copy_len` readable bytes at `p`.
        unsafe {
            if copy_len > 0 {
                core::ptr::copy_nonoverlapping(p, tail.as_mut_ptr(), copy_len);
            }
            let t0 = _mm_loadu_si128(tail.as_ptr().cast());
            let t1 = _mm_loadu_si128(tail.as_ptr().add(16).cast());
            let t2 = _mm_loadu_si128(tail.as_ptr().add(32).cast());
            let t3 = _mm_loadu_si128(tail.as_ptr().add(48).cast());
            let has_hi =
                _mm_movemask_epi8(_mm_or_si128(_mm_or_si128(t0, t1), _mm_or_si128(t2, t3))) != 0;
            let (e0, l0) = kl_step_16_sse(pr, pl, t0, bh, bl, oh);
            let (e1, l1) = kl_step_16_sse(t0, l0, t1, bh, bl, oh);
            let (e2, l2) = kl_step_16_sse(t1, l1, t2, bh, bl, oh);
            let (e3, _) = kl_step_16_sse(t2, l2, t3, bh, bl, oh);
            let mut e = _mm_or_si128(_mm_or_si128(e0, e1), _mm_or_si128(e2, e3));
            if check_open_tail {
                e = _mm_or_si128(e, _mm_subs_epu8(t3, lim));
            }
            (e, has_hi)
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt")]
    pub(super) unsafe fn validate_utf8_sse(bytes: &[u8]) -> bool {
        let mut p = bytes.as_ptr();
        let len = bytes.len();
        // SAFETY: Static 16-byte LUTs and SSE4.2 support verified by caller; loads bounded by `end`.
        unsafe {
            let end = p.add(len);
            let bh = _mm_loadu_si128(KL_BEFORE_HIGH.as_ptr().cast());
            let bl = _mm_loadu_si128(KL_BEFORE_LOW.as_ptr().cast());
            let oh = _mm_loadu_si128(KL_OWN_HIGH.as_ptr().cast());
            let lim = _mm_loadu_si128(KL_OPEN_LIMIT.as_ptr().cast());
            let zero = _mm_setzero_si128();

            let mut pr = zero;
            let mut pl = zero;
            let mut err = zero;
            let mut high = false;

            while end.offset_from(p) >= 64 {
                let v0 = _mm_loadu_si128(p.cast());
                let v1 = _mm_loadu_si128(p.add(16).cast());
                let v2 = _mm_loadu_si128(p.add(32).cast());
                let v3 = _mm_loadu_si128(p.add(48).cast());
                let v_or = _mm_or_si128(_mm_or_si128(v0, v1), _mm_or_si128(v2, v3));
                if _mm_movemask_epi8(v_or) == 0 {
                    if high {
                        err = _mm_or_si128(err, _mm_subs_epu8(pr, lim));
                        pr = zero;
                        pl = zero;
                        high = false;
                    }
                } else {
                    let (e0, l0) = kl_step_16_sse(pr, pl, v0, bh, bl, oh);
                    let (e1, l1) = kl_step_16_sse(v0, l0, v1, bh, bl, oh);
                    let (e2, l2) = kl_step_16_sse(v1, l1, v2, bh, bl, oh);
                    let (e3, l3) = kl_step_16_sse(v2, l2, v3, bh, bl, oh);
                    err = _mm_or_si128(
                        err,
                        _mm_or_si128(_mm_or_si128(e0, e1), _mm_or_si128(e2, e3)),
                    );
                    pr = v3;
                    pl = l3;
                    high = true;
                }
                p = p.add(64);
            }

            let rem = end.offset_from(p) as usize;
            if rem > 0 {
                if super::is_ascii_short(core::slice::from_raw_parts(p, rem)) {
                    if high {
                        err = _mm_or_si128(err, _mm_subs_epu8(pr, lim));
                    }
                } else {
                    let (e, _) = kl_validate_tail_64_sse(p, rem, pr, pl, bh, bl, oh, lim, true);
                    err = _mm_or_si128(err, e);
                }
            } else if high {
                err = _mm_or_si128(err, _mm_subs_epu8(pr, lim));
            }

            _mm_testz_si128(err, err) != 0
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq")]
    pub(crate) unsafe fn kl_step_32_avx2(
        prev: __m256i,
        prev_lead: __m256i,
        v: __m256i,
        bh: __m256i,
        bl: __m256i,
        oh: __m256i,
    ) -> (__m256i, __m256i) {
        let prev_hi_v_lo = _mm256_permute2x128_si256::<0x21>(prev, v);
        let p1 = _mm256_alignr_epi8::<15>(v, prev_hi_v_lo);
        let cur_lead = _mm256_or_si256(
            _mm256_subs_epu8(v, _mm256_set1_epi8((0xE0u8 - 0x80u8) as i8)),
            _mm256_subs_epu8(p1, _mm256_set1_epi8((0xF0u8 - 0x80u8) as i8)),
        );
        let lead_join = _mm256_permute2x128_si256::<0x21>(prev_lead, cur_lead);
        let must = _mm256_and_si256(
            _mm256_alignr_epi8::<14>(cur_lead, lead_join),
            _mm256_set1_epi8(0x80u8 as i8),
        );
        let mask_0f = _mm256_set1_epi8(0x0F);
        let p1_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(p1), mask_0f);
        let p1_lo = _mm256_and_si256(p1, mask_0f);
        let v_hi = _mm256_and_si256(_mm256_srli_epi16::<4>(v), mask_0f);
        let pairs = _mm256_and_si256(
            _mm256_and_si256(
                _mm256_shuffle_epi8(bh, p1_hi),
                _mm256_shuffle_epi8(bl, p1_lo),
            ),
            _mm256_shuffle_epi8(oh, v_hi),
        );
        (_mm256_xor_si256(must, pairs), cur_lead)
    }

    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn kl_validate_tail_64_avx2(
        p: *const u8,
        copy_len: usize,
        pr: __m256i,
        pl: __m256i,
        bh: __m256i,
        bl: __m256i,
        oh: __m256i,
        lim: __m128i,
        check_open_tail: bool,
    ) -> (__m256i, bool) {
        let mut tail = [0u8; 64];
        // SAFETY: Caller guarantees `copy_len <= 64` and `copy_len` readable bytes at `p`.
        unsafe {
            if copy_len > 0 {
                core::ptr::copy_nonoverlapping(p, tail.as_mut_ptr(), copy_len);
            }
            let t0 = _mm256_loadu_si256(tail.as_ptr().cast());
            let t1 = _mm256_loadu_si256(tail.as_ptr().add(32).cast());
            let has_hi = _mm256_movemask_epi8(_mm256_or_si256(t0, t1)) != 0;
            let (e0, l0) = kl_step_32_avx2(pr, pl, t0, bh, bl, oh);
            let (e1, _) = kl_step_32_avx2(t0, l0, t1, bh, bl, oh);
            let mut e = _mm256_or_si256(e0, e1);
            if check_open_tail {
                let open = _mm_subs_epu8(_mm256_extracti128_si256::<1>(t1), lim);
                e = _mm256_or_si256(e, _mm256_zextsi128_si256(open));
            }
            (e, has_hi)
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq")]
    pub(super) unsafe fn validate_utf8_avx2(bytes: &[u8]) -> bool {
        let mut p = bytes.as_ptr();
        let len = bytes.len();
        // SAFETY: Static 16-byte LUTs and AVX2 support verified by caller; loads bounded by `end`.
        unsafe {
            let end = p.add(len);
            let bh = _mm256_broadcastsi128_si256(_mm_loadu_si128(KL_BEFORE_HIGH.as_ptr().cast()));
            let bl = _mm256_broadcastsi128_si256(_mm_loadu_si128(KL_BEFORE_LOW.as_ptr().cast()));
            let oh = _mm256_broadcastsi128_si256(_mm_loadu_si128(KL_OWN_HIGH.as_ptr().cast()));
            let lim = _mm_loadu_si128(KL_OPEN_LIMIT.as_ptr().cast());
            let zero = _mm256_setzero_si256();

            let mut pr = zero;
            let mut pl = zero;
            let mut err = zero;
            let mut high = false;

            while end.offset_from(p) >= 64 {
                let v0 = _mm256_loadu_si256(p.cast());
                let v1 = _mm256_loadu_si256(p.add(32).cast());
                if _mm256_movemask_epi8(_mm256_or_si256(v0, v1)) == 0 {
                    if high {
                        let open = _mm_subs_epu8(_mm256_extracti128_si256::<1>(pr), lim);
                        err = _mm256_or_si256(err, _mm256_zextsi128_si256(open));
                        pr = zero;
                        pl = zero;
                        high = false;
                    }
                } else {
                    let (e0, l0) = kl_step_32_avx2(pr, pl, v0, bh, bl, oh);
                    let (e1, l1) = kl_step_32_avx2(v0, l0, v1, bh, bl, oh);
                    err = _mm256_or_si256(err, _mm256_or_si256(e0, e1));
                    pr = v1;
                    pl = l1;
                    high = true;
                }
                p = p.add(64);
            }

            let rem = end.offset_from(p) as usize;
            if rem > 0 {
                if super::is_ascii_short(core::slice::from_raw_parts(p, rem)) {
                    if high {
                        let open = _mm_subs_epu8(_mm256_extracti128_si256::<1>(pr), lim);
                        err = _mm256_or_si256(err, _mm256_zextsi128_si256(open));
                    }
                } else {
                    let (e, _) = kl_validate_tail_64_avx2(p, rem, pr, pl, bh, bl, oh, lim, true);
                    err = _mm256_or_si256(err, e);
                }
            } else if high {
                let open = _mm_subs_epu8(_mm256_extracti128_si256::<1>(pr), lim);
                err = _mm256_or_si256(err, _mm256_zextsi128_si256(open));
            }

            _mm256_testz_si256(err, err) != 0
        }
    }

    #[allow(dead_code)]
    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt")]
    pub(super) unsafe fn scan_ascii_shufti_sse(
        src: &[u8],
        lo_lut: &[u8; 16],
        hi_lut: &[u8; 16],
    ) -> usize {
        let len = src.len();
        let ptr = src.as_ptr();
        let mut off = 0usize;
        // SAFETY: SSSE3/SSE4.2 support verified by caller; `lo_lut`/`hi_lut` are 16-byte arrays;
        // every 16-byte load is bounded by `off + 16 <= len`.
        unsafe {
            let lo_v = _mm_loadu_si128(lo_lut.as_ptr().cast());
            let hi_v = _mm_loadu_si128(hi_lut.as_ptr().cast());
            let mask_0f = _mm_set1_epi8(0x0F);
            let zero = _mm_setzero_si128();
            while off + 16 <= len {
                let v = _mm_loadu_si128(ptr.add(off).cast());
                let lo_res = _mm_shuffle_epi8(lo_v, _mm_and_si128(v, mask_0f));
                let hi_res = _mm_shuffle_epi8(hi_v, _mm_and_si128(_mm_srli_epi16(v, 4), mask_0f));
                let zero_lanes = _mm_cmpeq_epi8(_mm_and_si128(lo_res, hi_res), zero);
                let mask = _mm_movemask_epi8(zero_lanes) as u32;
                if mask != 0 {
                    return off + mask.trailing_zeros() as usize;
                }
                off += 16;
            }
        }
        off + super::scan_ascii_shufti_scalar(&src[off..], lo_lut, hi_lut)
    }

    #[allow(dead_code)]
    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq")]
    pub(super) unsafe fn scan_ascii_shufti_avx2(
        src: &[u8],
        lo_lut: &[u8; 16],
        hi_lut: &[u8; 16],
    ) -> usize {
        let len = src.len();
        let ptr = src.as_ptr();
        let mut off = 0usize;
        // SAFETY: AVX2 support verified by caller; `lo_lut`/`hi_lut` are 16-byte arrays;
        // every 32-byte and 16-byte load is bounds-checked against `len`.
        unsafe {
            let lo_128 = _mm_loadu_si128(lo_lut.as_ptr().cast());
            let hi_128 = _mm_loadu_si128(hi_lut.as_ptr().cast());
            let lo_v = _mm256_broadcastsi128_si256(lo_128);
            let hi_v = _mm256_broadcastsi128_si256(hi_128);
            let mask_0f = _mm256_set1_epi8(0x0F);
            let zero = _mm256_setzero_si256();
            while off + 32 <= len {
                let v = _mm256_loadu_si256(ptr.add(off).cast());
                let lo_res = _mm256_shuffle_epi8(lo_v, _mm256_and_si256(v, mask_0f));
                let hi_res =
                    _mm256_shuffle_epi8(hi_v, _mm256_and_si256(_mm256_srli_epi16::<4>(v), mask_0f));
                let zero_lanes = _mm256_cmpeq_epi8(_mm256_and_si256(lo_res, hi_res), zero);
                let mask = _mm256_movemask_epi8(zero_lanes) as u32;
                if mask != 0 {
                    return off + mask.trailing_zeros() as usize;
                }
                off += 32;
            }
            if off + 16 <= len {
                let mask_128 = _mm_set1_epi8(0x0F);
                let zero_128 = _mm_setzero_si128();
                let v = _mm_loadu_si128(ptr.add(off).cast());
                let lo_res = _mm_shuffle_epi8(lo_128, _mm_and_si128(v, mask_128));
                let hi_res =
                    _mm_shuffle_epi8(hi_128, _mm_and_si128(_mm_srli_epi16(v, 4), mask_128));
                let zero_lanes = _mm_cmpeq_epi8(_mm_and_si128(lo_res, hi_res), zero_128);
                let mask = _mm_movemask_epi8(zero_lanes) as u32;
                if mask != 0 {
                    return off + mask.trailing_zeros() as usize;
                }
                off += 16;
            }
        }
        off + super::scan_ascii_shufti_scalar(&src[off..], lo_lut, hi_lut)
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod wasm_impl {
    use core::arch::wasm32::*;

    use super::{KL_BEFORE_HIGH, KL_BEFORE_LOW, KL_OPEN_LIMIT, KL_OWN_HIGH};

    #[inline(always)]
    fn kl_step_16_wasm(
        prev: v128,
        prev_lead: v128,
        v: v128,
        bh: v128,
        bl: v128,
        oh: v128,
    ) -> (v128, v128) {
        let p1 = u8x16_shuffle::<15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30>(
            prev, v,
        );
        let cur_lead = v128_or(
            u8x16_sub_sat(v, u8x16_splat(0xE0 - 0x80)),
            u8x16_sub_sat(p1, u8x16_splat(0xF0 - 0x80)),
        );
        let ext = u8x16_shuffle::<14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29>(
            prev_lead, cur_lead,
        );
        let mask_0f = u8x16_splat(0x0F);
        let pairs = v128_and(
            v128_and(
                i8x16_swizzle(bh, u8x16_shr(p1, 4)),
                i8x16_swizzle(bl, v128_and(p1, mask_0f)),
            ),
            i8x16_swizzle(oh, u8x16_shr(v, 4)),
        );
        (v128_xor(v128_and(ext, u8x16_splat(0x80)), pairs), cur_lead)
    }

    #[inline]
    pub(super) fn validate_utf8_wasm(bytes: &[u8]) -> bool {
        let mut p = bytes.as_ptr();
        let len = bytes.len();
        // SAFETY: Static 16-byte LUTs and `+simd128` enabled; every 64-byte load is bounds-checked.
        unsafe {
            let end = p.add(len);
            let bh = v128_load(KL_BEFORE_HIGH.as_ptr().cast());
            let bl = v128_load(KL_BEFORE_LOW.as_ptr().cast());
            let oh = v128_load(KL_OWN_HIGH.as_ptr().cast());
            let lim = v128_load(KL_OPEN_LIMIT.as_ptr().cast());
            let zero = u8x16_splat(0);

            let mut pr = zero;
            let mut pl = zero;
            let mut err = zero;
            let mut high = false;

            while end.offset_from(p) >= 64 {
                let v0 = v128_load(p.cast());
                let v1 = v128_load(p.add(16).cast());
                let v2 = v128_load(p.add(32).cast());
                let v3 = v128_load(p.add(48).cast());
                let v_or = v128_or(v128_or(v0, v1), v128_or(v2, v3));
                if u8x16_bitmask(v_or) == 0 {
                    if high {
                        err = v128_or(err, u8x16_sub_sat(pr, lim));
                        pr = zero;
                        pl = zero;
                        high = false;
                    }
                } else {
                    let (e0, l0) = kl_step_16_wasm(pr, pl, v0, bh, bl, oh);
                    let (e1, l1) = kl_step_16_wasm(v0, l0, v1, bh, bl, oh);
                    let (e2, l2) = kl_step_16_wasm(v1, l1, v2, bh, bl, oh);
                    let (e3, l3) = kl_step_16_wasm(v2, l2, v3, bh, bl, oh);
                    err = v128_or(err, v128_or(v128_or(e0, e1), v128_or(e2, e3)));
                    pr = v3;
                    pl = l3;
                    high = true;
                }
                p = p.add(64);
            }

            let rem = end.offset_from(p) as usize;
            if rem > 0 {
                if super::is_ascii_short(core::slice::from_raw_parts(p, rem)) {
                    if high {
                        err = v128_or(err, u8x16_sub_sat(pr, lim));
                    }
                } else {
                    let mut tail = [0u8; 64];
                    core::ptr::copy_nonoverlapping(p, tail.as_mut_ptr(), rem);
                    let (t0, t1, t2, t3) = (
                        v128_load(tail.as_ptr().cast()),
                        v128_load(tail.as_ptr().add(16).cast()),
                        v128_load(tail.as_ptr().add(32).cast()),
                        v128_load(tail.as_ptr().add(48).cast()),
                    );
                    let (e0, l0) = kl_step_16_wasm(pr, pl, t0, bh, bl, oh);
                    let (e1, l1) = kl_step_16_wasm(t0, l0, t1, bh, bl, oh);
                    let (e2, l2) = kl_step_16_wasm(t1, l1, t2, bh, bl, oh);
                    let (e3, _) = kl_step_16_wasm(t2, l2, t3, bh, bl, oh);
                    err = v128_or(
                        err,
                        v128_or(
                            v128_or(v128_or(e0, e1), v128_or(e2, e3)),
                            u8x16_sub_sat(t3, lim),
                        ),
                    );
                }
            } else if high {
                err = v128_or(err, u8x16_sub_sat(pr, lim));
            }

            !v128_any_true(err)
        }
    }

    #[allow(dead_code)]
    #[inline]
    pub(super) fn scan_ascii_shufti_wasm(
        src: &[u8],
        lo_lut: &[u8; 16],
        hi_lut: &[u8; 16],
    ) -> usize {
        let len = src.len();
        let ptr = src.as_ptr();
        let mut off = 0usize;
        // SAFETY: `+simd128` enabled; `lo_lut`/`hi_lut` are 16-byte arrays;
        // every 16-byte load is bounded by `off + 16 <= len`.
        unsafe {
            let lo_v = v128_load(lo_lut.as_ptr().cast());
            let hi_v = v128_load(hi_lut.as_ptr().cast());
            let mask_0f = u8x16_splat(0x0F);
            let zero = u8x16_splat(0);
            while off + 16 <= len {
                let v = v128_load(ptr.add(off).cast());
                let lo_res = i8x16_swizzle(lo_v, v128_and(v, mask_0f));
                let hi_res = i8x16_swizzle(hi_v, u8x16_shr(v, 4));
                let zero_lanes = u8x16_eq(v128_and(lo_res, hi_res), zero);
                let mask = u8x16_bitmask(zero_lanes);
                if mask != 0 {
                    return off + mask.trailing_zeros() as usize;
                }
                off += 16;
            }
        }
        off + super::scan_ascii_shufti_scalar(&src[off..], lo_lut, hi_lut)
    }
}

/// Returns `true` iff `bytes` is valid UTF-8, dispatching to the given [`IsaTier`] (clamped to
/// CPU capabilities).
#[inline]
#[must_use]
pub fn validate_utf8_with_tier(bytes: &[u8], tier: IsaTier) -> bool {
    if bytes.len() < 64 {
        return is_ascii_short(bytes) || validate_utf8_portable(bytes);
    }
    let tier = tier.clamp_supported();
    #[cfg(target_arch = "aarch64")]
    if tier == IsaTier::Arm64Neon {
        // SAFETY: `tier` was clamped to CPU-supported capabilities above.
        return unsafe { neon_impl::validate_utf8_neon(bytes) };
    }
    #[cfg(target_arch = "x86_64")]
    match tier {
        IsaTier::X86V4 | IsaTier::X86V3 => {
            // SAFETY: `tier` was clamped to CPU-supported capabilities above (`X86V4` implies `X86V3`).
            return unsafe { x86_impl::validate_utf8_avx2(bytes) };
        }
        IsaTier::X86V2 => {
            // SAFETY: `tier` was clamped to CPU-supported capabilities above.
            return unsafe { x86_impl::validate_utf8_sse(bytes) };
        }
        _ => {}
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if tier == IsaTier::WasmSimd128 {
        return wasm_impl::validate_utf8_wasm(bytes);
    }
    let _ = tier;
    validate_utf8_portable(bytes)
}

/// Returns `true` iff `bytes` is valid UTF-8 using the highest CPU-supported [`IsaTier`].
#[inline]
#[must_use]
pub fn validate_utf8(bytes: &[u8]) -> bool {
    if bytes.len() < 64 {
        return is_ascii_short(bytes) || validate_utf8_portable(bytes);
    }
    validate_utf8_with_tier(bytes, detect_tier())
}

/// Returns `true` iff every byte in `bytes` is pure ASCII (`< 0x80`), using SIMD acceleration
/// across NEON, AVX2, SSE2, and WebAssembly SIMD128.
#[inline]
#[must_use]
pub fn is_all_ascii(bytes: &[u8]) -> bool {
    if bytes.len() < 32 {
        return is_ascii_short(bytes);
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon", not(miri)))]
    {
        // SAFETY: `target_feature = "neon"` is enabled at compile time.
        unsafe {
            use core::arch::aarch64::*;
            let (ptr, len) = (bytes.as_ptr(), bytes.len());
            let mut i = 0usize;
            while i + 64 <= len {
                let mut acc = vdupq_n_u8(0);
                let stop = (i + 512).min(len - (len - i) % 64);
                while i < stop {
                    let a = vorrq_u8(vld1q_u8(ptr.add(i)), vld1q_u8(ptr.add(i + 16)));
                    let b = vorrq_u8(vld1q_u8(ptr.add(i + 32)), vld1q_u8(ptr.add(i + 48)));
                    acc = vorrq_u8(acc, vorrq_u8(a, b));
                    i += 64;
                }
                if vmaxvq_u8(acc) >= 0x80 {
                    return false;
                }
            }
            return is_ascii_short(&bytes[i..]);
        }
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    {
        match detect_tier() {
            IsaTier::X86V3 | IsaTier::X86V4 => {
                #[target_feature(enable = "avx2")]
                unsafe fn check_avx2(bytes: &[u8]) -> bool {
                    use core::arch::x86_64::*;
                    let (ptr, len) = (bytes.as_ptr(), bytes.len());
                    let mut i = 0usize;
                    while i + 64 <= len {
                        let mut acc = _mm256_setzero_si256();
                        let stop = (i + 512).min(len - (len - i) % 64);
                        while i < stop {
                            // SAFETY: `i + 64 <= len` guards both 32-byte unaligned loads.
                            let (v0, v1) = unsafe {
                                (
                                    _mm256_loadu_si256(ptr.add(i).cast()),
                                    _mm256_loadu_si256(ptr.add(i + 32).cast()),
                                )
                            };
                            acc = _mm256_or_si256(acc, _mm256_or_si256(v0, v1));
                            i += 64;
                        }
                        if _mm256_movemask_epi8(acc) != 0 {
                            return false;
                        }
                    }
                    is_ascii_short(&bytes[i..])
                }
                // SAFETY: `detect_tier()` verified AVX2 support.
                return unsafe { check_avx2(bytes) };
            }
            IsaTier::X86V2 => {
                // SAFETY: SSE2 is baseline on x86_64.
                unsafe {
                    use core::arch::x86_64::*;
                    let (ptr, len) = (bytes.as_ptr(), bytes.len());
                    let mut i = 0usize;
                    while i + 32 <= len {
                        let mut acc = _mm_setzero_si128();
                        let stop = (i + 512).min(len - (len - i) % 32);
                        while i < stop {
                            let v0 = _mm_loadu_si128(ptr.add(i).cast());
                            let v1 = _mm_loadu_si128(ptr.add(i + 16).cast());
                            acc = _mm_or_si128(acc, _mm_or_si128(v0, v1));
                            i += 32;
                        }
                        if _mm_movemask_epi8(acc) != 0 {
                            return false;
                        }
                    }
                    return is_ascii_short(&bytes[i..]);
                }
            }
            _ => {}
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", not(miri)))]
    {
        use core::arch::wasm32::*;
        let (ptr, len) = (bytes.as_ptr(), bytes.len());
        let mut i = 0usize;
        // SAFETY: Every load is bounds-checked by `i + 32 <= len`.
        unsafe {
            while i + 32 <= len {
                let mut acc = u8x16_splat(0);
                let stop = (i + 512).min(len - (len - i) % 32);
                while i < stop {
                    let v0 = v128_load(ptr.add(i).cast());
                    let v1 = v128_load(ptr.add(i + 16).cast());
                    acc = v128_or(acc, v128_or(v0, v1));
                    i += 32;
                }
                if i8x16_bitmask(acc) != 0 {
                    return false;
                }
            }
        }
        return is_ascii_short(&bytes[i..]);
    }
    #[allow(unreachable_code)]
    bytes.is_ascii()
}

/// Scans the leading prefix of `src` whose bytes satisfy `(lo_lut[b & 0x0F] & hi_lut[b >> 4]) != 0`,
/// returning the index of the first non-matching byte (or `src.len()` if all bytes match),
/// dispatching to the given [`IsaTier`] (clamped to CPU capabilities).
#[allow(dead_code)]
#[inline]
#[must_use]
fn scan_ascii_shufti_with_tier(
    src: &[u8],
    lo_lut: &[u8; 16],
    hi_lut: &[u8; 16],
    tier: IsaTier,
) -> usize {
    if src.len() < 16 {
        return scan_ascii_shufti_scalar(src, lo_lut, hi_lut);
    }
    let tier = tier.clamp_supported();
    #[cfg(target_arch = "aarch64")]
    if tier == IsaTier::Arm64Neon {
        // SAFETY: `tier` was clamped to CPU-supported capabilities above.
        return unsafe { neon_impl::scan_ascii_shufti_neon(src, lo_lut, hi_lut) };
    }
    #[cfg(target_arch = "x86_64")]
    match tier {
        IsaTier::X86V4 | IsaTier::X86V3 => {
            // SAFETY: `tier` was clamped to CPU-supported capabilities above (`X86V4` implies `X86V3`).
            return unsafe { x86_impl::scan_ascii_shufti_avx2(src, lo_lut, hi_lut) };
        }
        IsaTier::X86V2 => {
            // SAFETY: `tier` was clamped to CPU-supported capabilities above.
            return unsafe { x86_impl::scan_ascii_shufti_sse(src, lo_lut, hi_lut) };
        }
        _ => {}
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if tier == IsaTier::WasmSimd128 {
        return wasm_impl::scan_ascii_shufti_wasm(src, lo_lut, hi_lut);
    }
    let _ = tier;
    scan_ascii_shufti_scalar(src, lo_lut, hi_lut)
}

/// Scans the leading prefix of `src` matching the Shufti nibble LUTs `(lo_lut, hi_lut)` using the
/// highest CPU-supported [`IsaTier`].
#[allow(dead_code)]
#[inline(always)]
#[must_use]
pub(crate) fn scan_ascii_shufti(src: &[u8], lo_lut: &[u8; 16], hi_lut: &[u8; 16]) -> usize {
    if src.len() < 16 {
        return scan_ascii_shufti_scalar(src, lo_lut, hi_lut);
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: Target compiles with mandatory `neon` feature enabled.
        unsafe { neon_impl::scan_ascii_shufti_neon(src, lo_lut, hi_lut) }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        scan_ascii_shufti_with_tier(src, lo_lut, hi_lut, detect_tier())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    #[test]
    fn validate_utf8_all_tiers_valid_and_boundary_lengths() {
        let samples: &[&[u8]] = &[
            b"",
            b"hello world",
            "café naïve résumé 日本語 🦀".as_bytes(),
            "αβγδεζηθικλμνξοπρστυφχψω🎉🚀🔥✨".as_bytes(),
            "\u{007F}\u{0080}\u{07FF}\u{0800}\u{D7FF}\u{E000}\u{FFFF}\u{10000}\u{10FFFF}"
                .as_bytes(),
        ];

        for tier in IsaTier::ALL.into_iter().filter(|t| t.is_supported()) {
            for &sample in samples {
                for pad in [
                    0usize, 1, 7, 15, 16, 31, 32, 60, 61, 62, 63, 64, 65, 127, 128, 130,
                ] {
                    let mut buf = vec![b'a'; pad];
                    buf.extend_from_slice(sample);
                    assert_eq!(
                        validate_utf8_with_tier(&buf, tier),
                        core::str::from_utf8(&buf).is_ok(),
                        "valid mismatch tier={tier:?} pad={pad} len={}",
                        buf.len()
                    );
                    assert!(validate_utf8_with_tier(&buf, tier));
                }
            }

            // Pure ASCII across every length 0..=260.
            for len in 0..=260 {
                let buf = vec![b'x'; len];
                assert!(
                    validate_utf8_with_tier(&buf, tier),
                    "ascii failed tier={tier:?} len={len}"
                );
            }

            // Multi-byte UTF-8 alternating with 64-byte ASCII runs (exercises ASCII-after-high).
            let mut mixed = Vec::new();
            mixed.extend_from_slice(&[b'a'; 62]);
            mixed.extend_from_slice("é".as_bytes()); // ends exactly at byte 64
            mixed.extend_from_slice(&[b'b'; 64]); // pure ASCII block after high block
            mixed.extend_from_slice(&[b'c'; 63]);
            mixed.extend_from_slice("🦀".as_bytes()); // straddles 64 B boundary
            mixed.extend_from_slice(&[b'd'; 64]);
            assert!(validate_utf8_with_tier(&mixed, tier));
        }
    }

    #[test]
    fn validate_utf8_all_tiers_rejects_invalid_and_truncated_sequences() {
        let bad_seqs: &[&[u8]] = &[
            &[0x80],
            &[0xBF],
            &[0xC0, 0xAF],             // overlong 2-byte
            &[0xC1, 0xBF],             // overlong 2-byte
            &[0xE0, 0x80, 0x80],       // overlong 3-byte
            &[0xE0, 0x9F, 0xBF],       // overlong 3-byte
            &[0xED, 0xA0, 0x80],       // UTF-16 high surrogate U+D800
            &[0xED, 0xBF, 0xBF],       // UTF-16 low surrogate U+DFFF
            &[0xF0, 0x80, 0x80, 0x80], // overlong 4-byte
            &[0xF0, 0x8F, 0xBF, 0xBF], // overlong 4-byte
            &[0xF4, 0x90, 0x80, 0x80], // > U+10FFFF
            &[0xF5, 0x80, 0x80, 0x80], // invalid lead
            &[0xFF],                   // invalid byte
            &[0xC2, b'a'],             // missing continuation
            &[0xE2, 0x82, b'a'],       // missing continuation
            &[0xF0, 0x9F, 0x98, b'a'], // missing continuation
            // Truncated valid lead prefixes at end of buffer:
            &[0xC3],
            &[0xE0, 0xA0],
            &[0xED, 0x9F],
            &[0xF0, 0x9F, 0x98],
        ];

        for tier in IsaTier::ALL.into_iter().filter(|t| t.is_supported()) {
            for &bad in bad_seqs {
                // Standalone + placed at every critical boundary offset + at exact EOF (64/128 B).
                assert!(!validate_utf8_with_tier(bad, tier));
                for &at in &[0usize, 1, 15, 31, 61, 62, 63, 64, 65, 126, 127, 128] {
                    // Case A: bad sequence followed by ASCII tail.
                    let mut buf = vec![b'a'; at + bad.len() + 64];
                    buf[at..at + bad.len()].copy_from_slice(bad);
                    assert_eq!(
                        validate_utf8_with_tier(&buf, tier),
                        core::str::from_utf8(&buf).is_ok(),
                        "tier={tier:?} bad={bad:?} at={at} (with tail)"
                    );
                    assert!(!validate_utf8_with_tier(&buf, tier));

                    // Case B: bad sequence right at EOF (exercises truncated-at-64-byte-boundary).
                    let mut eof_buf = vec![b'a'; at];
                    eof_buf.extend_from_slice(bad);
                    assert_eq!(
                        validate_utf8_with_tier(&eof_buf, tier),
                        core::str::from_utf8(&eof_buf).is_ok(),
                        "tier={tier:?} bad={bad:?} at={at} (at EOF)"
                    );
                    assert!(!validate_utf8_with_tier(&eof_buf, tier));
                }
            }
        }
    }

    #[test]
    fn scan_ascii_shufti_all_tiers_exact_across_lengths_and_non_ascii() {
        // Build exact Shufti LUT for `[0-9a-zA-Z._/-]`.
        let pred = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'/' | b'-');
        let mut lo_lut = [0u8; 16];
        let hi_lut: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 0, 0, 0, 0, 0, 0, 0, 0];
        for b in 0u8..128 {
            if pred(b) {
                lo_lut[(b & 0x0F) as usize] |= 1u8 << (b >> 4);
            }
        }

        // Verify single-byte classification across all 256 byte values.
        for b in 0u8..=255 {
            let want = usize::from(pred(b));
            for tier in IsaTier::ALL.into_iter().filter(|t| t.is_supported()) {
                assert_eq!(
                    scan_ascii_shufti_with_tier(&[b], &lo_lut, &hi_lut, tier),
                    want
                );
            }
        }

        // Verify stop position across boundary lengths 0..=80 natively (key boundaries under Miri).
        #[cfg(miri)]
        let lens: &[usize] = &[0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 65, 80];
        #[cfg(not(miri))]
        let lens: [usize; 81] = core::array::from_fn(|i| i);
        for &len in lens.iter() {
            let mut buf = vec![b'a'; len];
            for tier in IsaTier::ALL.into_iter().filter(|t| t.is_supported()) {
                assert_eq!(
                    scan_ascii_shufti_with_tier(&buf, &lo_lut, &hi_lut, tier),
                    len
                );
            }
            for &stop_byte in &[b' ', b':', 0x00, 0x7F, 0x80, 0xC3, 0xFF] {
                #[cfg(miri)]
                let positions = [0, 1, 7, 8, 15, 16, 31, 32, 63, 64, len.saturating_sub(1)];
                #[cfg(not(miri))]
                let positions = 0..len;
                for stop_pos in positions {
                    if stop_pos >= len {
                        continue;
                    }
                    buf[stop_pos] = stop_byte;
                    for tier in IsaTier::ALL.into_iter().filter(|t| t.is_supported()) {
                        assert_eq!(
                            scan_ascii_shufti_with_tier(&buf, &lo_lut, &hi_lut, tier),
                            stop_pos,
                            "tier={tier:?} len={len} stop_pos={stop_pos} stop_byte={stop_byte:#x}"
                        );
                    }
                    buf[stop_pos] = b'a';
                }
            }
        }
    }
}
