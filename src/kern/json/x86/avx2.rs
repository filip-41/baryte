use core::arch::x86_64::*;

use super::X86V3;
use super::sse::{scan_non_ws_16_sse, scan_string_16_sse};
use crate::kern::json::{
    ESC_D, ESC_HEX, ESC_LETTER, ESC_LUT_HI, ESC_LUT_LO, ESC_U, EscapedState, JsonKernel,
    KL_BEFORE_HIGH, KL_BEFORE_LOW, KL_OPEN_LIMIT, KL_OWN_HIGH, LEAD_MASK, ScanEscaped64, Utf8Scan,
    escaped_mask, eval_u_escape_masks, find_utf8_tail_stop, finish_escaped_block, memchr_tail,
    scan_utf8_string_loop_scalar,
};

#[inline]
#[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq")]
unsafe fn pack64_avx2(m0: __m256i, m1: __m256i) -> u64 {
    let lo = (_mm256_movemask_epi8(m0) as u32) as u64;
    let hi = (_mm256_movemask_epi8(m1) as u32) as u64;
    lo | (hi << 32)
}

#[inline]
#[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq")]
unsafe fn kl_step_32_avx2(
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
unsafe fn kl_validate_tail_64_avx2(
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
pub(super) unsafe fn scan_utf8_string_loop_avx2(
    mut p: *const u8,
    end: *const u8,
    try_short: bool,
) -> Utf8Scan {
    let orig_p = p;
    // SAFETY: Static 16-byte LUTs; all loads guarded against `end`.
    unsafe {
        let bh16 = _mm_loadu_si128(KL_BEFORE_HIGH.as_ptr().cast());
        let bl16 = _mm_loadu_si128(KL_BEFORE_LOW.as_ptr().cast());
        let oh16 = _mm_loadu_si128(KL_OWN_HIGH.as_ptr().cast());
        let lim16 = _mm_loadu_si128(KL_OPEN_LIMIT.as_ptr().cast());
        let bh = _mm256_broadcastsi128_si256(bh16);
        let bl = _mm256_broadcastsi128_si256(bl16);
        let oh = _mm256_broadcastsi128_si256(oh16);
        let vq = _mm256_set1_epi8(b'"' as i8);
        let vbs = _mm256_set1_epi8(b'\\' as i8);
        let bias = _mm256_set1_epi8(0x80u8 as i8);
        let v20_b = _mm256_set1_epi8((0x20u8 ^ 0x80u8) as i8);
        let zero = _mm256_setzero_si256();

        // Register-masked 32 B short-UTF-8 fast path.
        if try_short && end.offset_from(p) >= 32 {
            let v = _mm256_loadu_si256(p.cast());
            let sv = _mm256_or_si256(
                _mm256_or_si256(_mm256_cmpeq_epi8(v, vq), _mm256_cmpeq_epi8(v, vbs)),
                _mm256_cmpgt_epi8(v20_b, _mm256_xor_si256(v, bias)),
            );
            let m = _mm256_movemask_epi8(sv) as u32;
            if m != 0 {
                let k = m.trailing_zeros() as usize;
                if k == 0 {
                    return Utf8Scan::Stop {
                        ptr: p,
                        saw_non_ascii: false,
                    };
                }
                let w =
                    _mm256_and_si256(v, _mm256_loadu_si256(LEAD_MASK.as_ptr().add(32 - k).cast()));
                let (e, _) = kl_step_32_avx2(zero, zero, w, bh, bl, oh);
                if _mm256_testz_si256(e, e) == 0 {
                    return scan_utf8_string_loop_scalar(orig_p, end);
                }
                return Utf8Scan::Stop {
                    ptr: p.add(k),
                    saw_non_ascii: _mm256_movemask_epi8(w) != 0,
                };
            }
        }

        let mut pr = zero;
        let mut pl = zero;
        let mut err = zero;
        let mut high = false;
        let mut saw_non_ascii = false;

        while end.offset_from(p) >= 64 {
            let v0 = _mm256_loadu_si256(p.cast());
            let v1 = _mm256_loadu_si256(p.add(32).cast());
            let s0 = _mm256_or_si256(
                _mm256_or_si256(_mm256_cmpeq_epi8(v0, vq), _mm256_cmpeq_epi8(v0, vbs)),
                _mm256_cmpgt_epi8(v20_b, _mm256_xor_si256(v0, bias)),
            );
            let s1 = _mm256_or_si256(
                _mm256_or_si256(_mm256_cmpeq_epi8(v1, vq), _mm256_cmpeq_epi8(v1, vbs)),
                _mm256_cmpgt_epi8(v20_b, _mm256_xor_si256(v1, bias)),
            );
            let any_stop = _mm256_or_si256(s0, s1);
            let is_ascii = _mm256_movemask_epi8(_mm256_or_si256(v0, v1)) == 0;

            if _mm256_testz_si256(any_stop, any_stop) == 0 {
                let stop = pack64_avx2(s0, s1).trailing_zeros() as usize;
                if !is_ascii {
                    let (tail_err, has_hi) =
                        kl_validate_tail_64_avx2(p, stop + 1, pr, pl, bh, bl, oh, lim16, false);
                    saw_non_ascii |= has_hi;
                    err = _mm256_or_si256(err, tail_err);
                } else if high {
                    let open = _mm_subs_epu8(_mm256_extracti128_si256::<1>(pr), lim16);
                    err = _mm256_or_si256(err, _mm256_zextsi128_si256(open));
                }
                if _mm256_testz_si256(err, err) == 0 {
                    return scan_utf8_string_loop_scalar(orig_p, end);
                }
                return Utf8Scan::Stop {
                    ptr: p.add(stop),
                    saw_non_ascii,
                };
            }

            if is_ascii {
                if high {
                    let open = _mm_subs_epu8(_mm256_extracti128_si256::<1>(pr), lim16);
                    err = _mm256_or_si256(err, _mm256_zextsi128_si256(open));
                    pr = zero;
                    pl = zero;
                    high = false;
                }
            } else {
                saw_non_ascii = true;
                let (e0, l0) = kl_step_32_avx2(pr, pl, v0, bh, bl, oh);
                let (e1, l1) = kl_step_32_avx2(v0, l0, v1, bh, bl, oh);
                err = _mm256_or_si256(err, _mm256_or_si256(e0, e1));
                pr = v1;
                pl = l1;
                high = true;
            }
            p = p.add(64);
        }

        let stop = find_utf8_tail_stop(p, end, &mut saw_non_ascii);
        if stop > 0 || high {
            let (tail_err, _) = kl_validate_tail_64_avx2(p, stop, pr, pl, bh, bl, oh, lim16, true);
            err = _mm256_or_si256(err, tail_err);
        }
        if _mm256_testz_si256(err, err) == 0 {
            return scan_utf8_string_loop_scalar(orig_p, end);
        }
        Utf8Scan::Stop {
            ptr: p.add(stop),
            saw_non_ascii,
        }
    }
}

#[inline]
#[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq")]
unsafe fn scan_escaped_string_64_avx2(p: *const u8, end: *const u8) -> ScanEscaped64 {
    // SAFETY: Static 16-byte tables; loop bounds every 64-byte load against `end`.
    unsafe {
        let lut_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(ESC_LUT_LO.as_ptr().cast()));
        let lut_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(ESC_LUT_HI.as_ptr().cast()));
        let mask_0f = _mm256_set1_epi8(0x0F);
        let vq = _mm256_set1_epi8(b'"' as i8);
        let vbs = _mm256_set1_epi8(b'\\' as i8);
        let v20 = _mm256_set1_epi8(0x20);
        let v_let_u = _mm256_set1_epi8((ESC_LETTER | ESC_U) as i8);
        let v_u = _mm256_set1_epi8(ESC_U as i8);
        let v_hex = _mm256_set1_epi8(ESC_HEX as i8);
        let v_d = _mm256_set1_epi8(ESC_D as i8);
        let v_or20 = _mm256_set1_epi8(0x20);
        let v_8 = _mm256_set1_epi8(b'8' as i8);
        let v_c = _mm256_set1_epi8(b'c' as i8);
        let v_0 = _mm256_set1_epi8(b'0' as i8);
        let zero = _mm256_setzero_si256();

        let mut st = EscapedState::new(p);

        let tst2 = |c0: __m256i, c1: __m256i, mask: __m256i| -> u64 {
            let t0 = _mm256_cmpeq_epi8(_mm256_and_si256(c0, mask), zero);
            let t1 = _mm256_cmpeq_epi8(_mm256_and_si256(c1, mask), zero);
            !pack64_avx2(t0, t1)
        };

        while end.offset_from(st.p) >= 64 {
            let v0 = _mm256_loadu_si256(st.p.cast());
            let v1 = _mm256_loadu_si256(st.p.add(32).cast());

            let quotes = pack64_avx2(_mm256_cmpeq_epi8(v0, vq), _mm256_cmpeq_epi8(v1, vq));
            let slash = pack64_avx2(_mm256_cmpeq_epi8(v0, vbs), _mm256_cmpeq_epi8(v1, vbs));
            let ctl = pack64_avx2(_mm256_cmpgt_epi8(v20, v0), _mm256_cmpgt_epi8(v20, v1));

            if (quotes | slash | ctl | st.odd) == 0 {
                st.p = st.p.add(64);
                st.safe_p = st.p;
                st.safe_non_ascii = st.has_non_ascii;
                continue;
            }

            let mut next_odd = st.odd;
            let escaped = escaped_mask(slash, &mut next_odd);

            let cls = |v: __m256i| {
                let lo = _mm256_shuffle_epi8(lut_lo, _mm256_and_si256(v, mask_0f));
                let hi = _mm256_shuffle_epi8(
                    lut_hi,
                    _mm256_and_si256(_mm256_srli_epi16::<4>(v), mask_0f),
                );
                _mm256_and_si256(lo, hi)
            };
            let (c0, c1) = (cls(v0), cls(v1));

            let letter = tst2(c0, c1, v_let_u);
            let u = tst2(c0, c1, v_u) & escaped;
            let hex = tst2(c0, c1, v_hex);
            let d = tst2(c0, c1, v_d);

            let digits = (u << 1) | (u << 2) | (u << 3) | (u << 4);
            let mut esc_bad = (escaped & !letter) | (digits & !hex) | ((u >> 60) << 60);
            let mut non_ascii_u = 0u64;
            let mut high = 0u64;

            if u != 0 {
                let b0 = _mm256_or_si256(v0, v_or20);
                let b1 = _mm256_or_si256(v1, v_or20);
                let lt8 = pack64_avx2(_mm256_cmpgt_epi8(v_8, b0), _mm256_cmpgt_epi8(v_8, b1));
                let ltc = pack64_avx2(_mm256_cmpgt_epi8(v_c, b0), _mm256_cmpgt_epi8(v_c, b1));
                let zero_m = pack64_avx2(_mm256_cmpeq_epi8(v0, v_0), _mm256_cmpeq_epi8(v1, v_0));
                let (surr_bad, h, nau) = eval_u_escape_masks(u, d, lt8, ltc, zero_m);
                esc_bad |= surr_bad;
                high = h;
                non_ascii_u = nau;
            }

            if let Some(res) = finish_escaped_block(
                &mut st,
                end,
                quotes,
                escaped,
                next_odd,
                digits,
                u,
                high,
                esc_bad | ctl,
                non_ascii_u,
            ) {
                return res;
            }
        }

        st.fallback()
    }
}

impl JsonKernel for X86V3 {
    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq")]
    unsafe fn scan_string_16(p: *const u8) -> usize {
        // SAFETY: X86V3 implies SSE4.2; caller guarantees 16 readable bytes.
        unsafe { scan_string_16_sse(p) }
    }

    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq")]
    unsafe fn scan_non_ws_16(p: *const u8) -> usize {
        // SAFETY: X86V3 implies SSE4.2; caller guarantees 16 readable bytes.
        unsafe { scan_non_ws_16_sse(p) }
    }

    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq")]
    unsafe fn all_eq_byte_prefix(p: *const u8, k: usize, b: u8) -> bool {
        // SAFETY: Caller guarantees `k < 32` and 32 readable bytes at `p`.
        unsafe {
            let v = _mm256_loadu_si256(p.cast());
            let m = _mm256_loadu_si256(LEAD_MASK.as_ptr().add(32 - k).cast());
            let diff = _mm256_and_si256(_mm256_xor_si256(v, _mm256_set1_epi8(b as i8)), m);
            _mm256_testz_si256(diff, diff) != 0
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq")]
    unsafe fn scan_number_block_masks(p: *const u8) -> [u64; 7] {
        // SAFETY: Caller guarantees 64 readable bytes at `p`.
        unsafe {
            let v0 = _mm256_loadu_si256(p.cast());
            let v1 = _mm256_loadu_si256(p.add(32).cast());
            let bias = _mm256_set1_epi8((b'0'.wrapping_add(0x80)) as i8);
            let ten = _mm256_set1_epi8((10u8.wrapping_add(0x80)) as i8);
            let dg = pack64_avx2(
                _mm256_cmpgt_epi8(ten, _mm256_sub_epi8(v0, bias)),
                _mm256_cmpgt_epi8(ten, _mm256_sub_epi8(v1, bias)),
            );
            let eq = |c: u8| {
                let vc = _mm256_set1_epi8(c as i8);
                pack64_avx2(_mm256_cmpeq_epi8(v0, vc), _mm256_cmpeq_epi8(v1, vc))
            };
            [
                dg,
                eq(b'-'),
                eq(b'.'),
                eq(b','),
                eq(b'['),
                eq(b']'),
                eq(b'0'),
            ]
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq")]
    unsafe fn scan_ascii_string_64_loop(mut p: *const u8, end: *const u8) -> *const u8 {
        let vq = _mm256_set1_epi8(b'"' as i8);
        let vbs = _mm256_set1_epi8(b'\\' as i8);
        let v20 = _mm256_set1_epi8(0x20);
        // SAFETY: Loop checks `end.offset_from(p) >= 64` before loading 64 bytes.
        unsafe {
            while end.offset_from(p) >= 64 {
                let v0 = _mm256_loadu_si256(p.cast());
                let v1 = _mm256_loadu_si256(p.add(32).cast());
                let s0 = _mm256_or_si256(
                    _mm256_or_si256(_mm256_cmpeq_epi8(v0, vq), _mm256_cmpeq_epi8(v0, vbs)),
                    _mm256_cmpgt_epi8(v20, v0),
                );
                let s1 = _mm256_or_si256(
                    _mm256_or_si256(_mm256_cmpeq_epi8(v1, vq), _mm256_cmpeq_epi8(v1, vbs)),
                    _mm256_cmpgt_epi8(v20, v1),
                );
                let any = _mm256_or_si256(s0, s1);
                if _mm256_testz_si256(any, any) == 0 {
                    return p.add(pack64_avx2(s0, s1).trailing_zeros() as usize);
                }
                p = p.add(64);
            }
        }
        p
    }

    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq")]
    unsafe fn scan_escaped_string_64(p: *const u8, end: *const u8) -> ScanEscaped64 {
        // SAFETY: Caller guarantees AVX2 and `p <= end`.
        unsafe { scan_escaped_string_64_avx2(p, end) }
    }

    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq")]
    unsafe fn scan_utf8_string_loop(p: *const u8, end: *const u8, try_short: bool) -> Utf8Scan {
        // SAFETY: Caller guarantees AVX2 and `p <= end`.
        unsafe { scan_utf8_string_loop_avx2(p, end, try_short) }
    }

    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq")]
    unsafe fn eq_bytes_up_to_64(a: *const u8, b: *const u8, n: usize) -> bool {
        // SAFETY: Caller guarantees `3 <= n <= 64` and 64 readable bytes at `a` and `b`.
        unsafe {
            if n <= 32 {
                let va = _mm256_loadu_si256(a.cast());
                let vb = _mm256_loadu_si256(b.cast());
                let mask = _mm256_loadu_si256(LEAD_MASK.as_ptr().add(32 - n).cast());
                return _mm256_testz_si256(_mm256_xor_si256(va, vb), mask) != 0;
            }
            let d0 = _mm256_xor_si256(_mm256_loadu_si256(a.cast()), _mm256_loadu_si256(b.cast()));
            let d1 = _mm256_xor_si256(
                _mm256_loadu_si256(a.add(n - 32).cast()),
                _mm256_loadu_si256(b.add(n - 32).cast()),
            );
            let diff = _mm256_or_si256(d0, d1);
            _mm256_testz_si256(diff, diff) != 0
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq")]
    unsafe fn memchr_delim(src: &[u8], delim: u8) -> Option<usize> {
        let vd = _mm256_set1_epi8(delim as i8);
        let len = src.len();
        let ptr = src.as_ptr();
        let mut i = 0usize;
        // SAFETY: Loop checks `i + 64 <= len` / `i + 32 <= len` before loading.
        unsafe {
            while i + 64 <= len {
                let m0 = _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i).cast()), vd);
                let m1 = _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i + 32).cast()), vd);
                let any = _mm256_or_si256(m0, m1);
                if _mm256_testz_si256(any, any) == 0 {
                    return Some(i + pack64_avx2(m0, m1).trailing_zeros() as usize);
                }
                i += 64;
            }
            while i + 32 <= len {
                let m = _mm256_movemask_epi8(_mm256_cmpeq_epi8(
                    _mm256_loadu_si256(ptr.add(i).cast()),
                    vd,
                )) as u32;
                if m != 0 {
                    return Some(i + m.trailing_zeros() as usize);
                }
                i += 32;
            }
        }
        memchr_tail(src, i, delim)
    }
}
