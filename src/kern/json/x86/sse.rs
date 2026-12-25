use core::arch::x86_64::*;
use core::mem::MaybeUninit;

use super::X86V2;
use crate::kern::json::{
    BlockMasks, ChunkSummary, ESC_D, ESC_HEX, ESC_LETTER, ESC_LUT_HI, ESC_LUT_LO, ESC_U,
    EscapedState, JsonKernel, KL_BEFORE_HIGH, KL_BEFORE_LOW, KL_OPEN_LIMIT, KL_OWN_HIGH, LEAD_MASK,
    PAR_CLS_HI_LUT, PAR_CLS_LO_LUT, ParChunkAcc, ScanEscaped64, Utf8Scan, eq_bytes_up_to_16_gpr,
    escaped_mask, eval_u_escape_masks, fill_prechunk_utf8_tail, find_utf8_tail_stop,
    finish_escaped_block, load_par_block_ptr, prefix_xor_portable, scan_utf8_string_loop_scalar,
};

#[inline]
#[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt")]
unsafe fn pack64_sse(m0: __m128i, m1: __m128i, m2: __m128i, m3: __m128i) -> u64 {
    let b0 = (_mm_movemask_epi8(m0) as u32) as u64;
    let b1 = (_mm_movemask_epi8(m1) as u32) as u64;
    let b2 = (_mm_movemask_epi8(m2) as u32) as u64;
    let b3 = (_mm_movemask_epi8(m3) as u32) as u64;
    b0 | (b1 << 16) | (b2 << 32) | (b3 << 48)
}

#[inline]
#[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt")]
pub(super) unsafe fn scan_string_16_sse(p: *const u8) -> usize {
    // SAFETY: Caller guarantees 16 readable bytes at `p`.
    let v = unsafe { _mm_loadu_si128(p.cast()) };
    let q = _mm_cmpeq_epi8(v, _mm_set1_epi8(b'"' as i8));
    let bs = _mm_cmpeq_epi8(v, _mm_set1_epi8(b'\\' as i8));
    let lo_or_hi = _mm_cmplt_epi8(v, _mm_set1_epi8(0x20));
    let stop = _mm_or_si128(_mm_or_si128(q, bs), lo_or_hi);
    let m = (_mm_movemask_epi8(stop) as u32) | 0x1_0000;
    m.trailing_zeros() as usize
}

#[inline]
#[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt")]
pub(super) unsafe fn scan_non_ws_16_sse(p: *const u8) -> usize {
    // SAFETY: Caller guarantees 16 readable bytes at `p`.
    let v = unsafe { _mm_loadu_si128(p.cast()) };
    let w = _mm_or_si128(
        _mm_or_si128(
            _mm_cmpeq_epi8(v, _mm_set1_epi8(b' ' as i8)),
            _mm_cmpeq_epi8(v, _mm_set1_epi8(b'\n' as i8)),
        ),
        _mm_or_si128(
            _mm_cmpeq_epi8(v, _mm_set1_epi8(b'\r' as i8)),
            _mm_cmpeq_epi8(v, _mm_set1_epi8(b'\t' as i8)),
        ),
    );
    let m = ((!(_mm_movemask_epi8(w) as u32)) & 0xFFFF) | 0x1_0000;
    m.trailing_zeros() as usize
}

macro_rules! pack_eq4_sse {
    ($v0:expr, $v1:expr, $v2:expr, $v3:expr, $needle:expr) => {{
        let vn = _mm_set1_epi8($needle as i8);
        pack64_sse(
            _mm_cmpeq_epi8($v0, vn),
            _mm_cmpeq_epi8($v1, vn),
            _mm_cmpeq_epi8($v2, vn),
            _mm_cmpeq_epi8($v3, vn),
        )
    }};
}

use crate::kern::utf8::x86_impl::{kl_step_16_sse, kl_validate_tail_64_sse};

macro_rules! utf8_stop_16_sse {
    ($v:expr, $vq:expr, $vbs:expr, $bias:expr, $v20_b:expr) => {
        _mm_or_si128(
            _mm_or_si128(_mm_cmpeq_epi8($v, $vq), _mm_cmpeq_epi8($v, $vbs)),
            _mm_cmplt_epi8(_mm_xor_si128($v, $bias), $v20_b),
        )
    };
}

macro_rules! ascii_stop_16_sse {
    ($v:expr, $vq:expr, $vbs:expr, $v20:expr) => {
        _mm_or_si128(
            _mm_or_si128(_mm_cmpeq_epi8($v, $vq), _mm_cmpeq_epi8($v, $vbs)),
            _mm_cmplt_epi8($v, $v20),
        )
    };
}

impl JsonKernel for X86V2 {
    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt")]
    unsafe fn scan_string_16(p: *const u8) -> usize {
        // SAFETY: Caller guarantees SSE4.2 and 16 readable bytes at `p`.
        unsafe { scan_string_16_sse(p) }
    }

    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt")]
    unsafe fn scan_non_ws_16(p: *const u8) -> usize {
        // SAFETY: Caller guarantees SSE4.2 and 16 readable bytes at `p`.
        unsafe { scan_non_ws_16_sse(p) }
    }

    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt")]
    unsafe fn all_eq_byte_prefix(p: *const u8, k: usize, b: u8) -> bool {
        // SAFETY: Caller guarantees `k < 32` and 32 readable bytes at `p`.
        unsafe {
            let v0 = _mm_loadu_si128(p.cast());
            let v1 = _mm_loadu_si128(p.add(16).cast());
            let mp = LEAD_MASK.as_ptr().add(32 - k);
            let m0 = _mm_loadu_si128(mp.cast());
            let m1 = _mm_loadu_si128(mp.add(16).cast());
            let vb = _mm_set1_epi8(b as i8);
            let diff = _mm_or_si128(
                _mm_and_si128(_mm_xor_si128(v0, vb), m0),
                _mm_and_si128(_mm_xor_si128(v1, vb), m1),
            );
            _mm_testz_si128(diff, diff) != 0
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt")]
    unsafe fn scan_number_block_masks(p: *const u8) -> [u64; 7] {
        // SAFETY: Caller guarantees 64 readable bytes at `p`.
        unsafe {
            let v0 = _mm_loadu_si128(p.cast());
            let v1 = _mm_loadu_si128(p.add(16).cast());
            let v2 = _mm_loadu_si128(p.add(32).cast());
            let v3 = _mm_loadu_si128(p.add(48).cast());

            let bias = _mm_set1_epi8((b'0'.wrapping_add(0x80)) as i8);
            let ten = _mm_set1_epi8((10u8.wrapping_add(0x80)) as i8);
            let dg = pack64_sse(
                _mm_cmplt_epi8(_mm_sub_epi8(v0, bias), ten),
                _mm_cmplt_epi8(_mm_sub_epi8(v1, bias), ten),
                _mm_cmplt_epi8(_mm_sub_epi8(v2, bias), ten),
                _mm_cmplt_epi8(_mm_sub_epi8(v3, bias), ten),
            );
            [
                dg,
                pack_eq4_sse!(v0, v1, v2, v3, b'-'),
                pack_eq4_sse!(v0, v1, v2, v3, b'.'),
                pack_eq4_sse!(v0, v1, v2, v3, b','),
                pack_eq4_sse!(v0, v1, v2, v3, b'['),
                pack_eq4_sse!(v0, v1, v2, v3, b']'),
                pack_eq4_sse!(v0, v1, v2, v3, b'0'),
            ]
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt")]
    unsafe fn scan_ascii_string_64_loop(mut p: *const u8, end: *const u8) -> *const u8 {
        let vq = _mm_set1_epi8(b'"' as i8);
        let vbs = _mm_set1_epi8(b'\\' as i8);
        let v20 = _mm_set1_epi8(0x20);
        // SAFETY: Loop checks `end.offset_from(p) >= 64` before loading 64 bytes.
        unsafe {
            while end.offset_from(p) >= 64 {
                let s0 = ascii_stop_16_sse!(_mm_loadu_si128(p.cast()), vq, vbs, v20);
                let s1 = ascii_stop_16_sse!(_mm_loadu_si128(p.add(16).cast()), vq, vbs, v20);
                let s2 = ascii_stop_16_sse!(_mm_loadu_si128(p.add(32).cast()), vq, vbs, v20);
                let s3 = ascii_stop_16_sse!(_mm_loadu_si128(p.add(48).cast()), vq, vbs, v20);
                let any = _mm_or_si128(_mm_or_si128(s0, s1), _mm_or_si128(s2, s3));
                if _mm_testz_si128(any, any) == 0 {
                    return p.add(pack64_sse(s0, s1, s2, s3).trailing_zeros() as usize);
                }
                p = p.add(64);
            }
        }
        p
    }

    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt")]
    unsafe fn scan_escaped_string_64(p: *const u8, end: *const u8) -> ScanEscaped64 {
        // SAFETY: Static 16-byte tables; loop bounds every 64-byte load against `end`.
        unsafe {
            let lut_lo = _mm_loadu_si128(ESC_LUT_LO.as_ptr().cast());
            let lut_hi = _mm_loadu_si128(ESC_LUT_HI.as_ptr().cast());
            let mask_0f = _mm_set1_epi8(0x0F);
            let v20 = _mm_set1_epi8(0x20);
            let v_let_u = _mm_set1_epi8((ESC_LETTER | ESC_U) as i8);
            let v_u = _mm_set1_epi8(ESC_U as i8);
            let v_hex = _mm_set1_epi8(ESC_HEX as i8);
            let v_d = _mm_set1_epi8(ESC_D as i8);
            let v_8 = _mm_set1_epi8(b'8' as i8);
            let v_c = _mm_set1_epi8(b'c' as i8);
            let v_0 = _mm_set1_epi8(b'0' as i8);
            let zero = _mm_setzero_si128();
            let mut st = EscapedState::new(p);

            let tst4 = |c0, c1, c2, c3, mask| -> u64 {
                !pack64_sse(
                    _mm_cmpeq_epi8(_mm_and_si128(c0, mask), zero),
                    _mm_cmpeq_epi8(_mm_and_si128(c1, mask), zero),
                    _mm_cmpeq_epi8(_mm_and_si128(c2, mask), zero),
                    _mm_cmpeq_epi8(_mm_and_si128(c3, mask), zero),
                )
            };

            while end.offset_from(st.p) >= 64 {
                let (v0, v1, v2, v3) = (
                    _mm_loadu_si128(st.p.cast()),
                    _mm_loadu_si128(st.p.add(16).cast()),
                    _mm_loadu_si128(st.p.add(32).cast()),
                    _mm_loadu_si128(st.p.add(48).cast()),
                );
                let quotes = pack_eq4_sse!(v0, v1, v2, v3, b'"');
                let slash = pack_eq4_sse!(v0, v1, v2, v3, b'\\');
                let ctl = pack64_sse(
                    _mm_cmplt_epi8(v0, v20),
                    _mm_cmplt_epi8(v1, v20),
                    _mm_cmplt_epi8(v2, v20),
                    _mm_cmplt_epi8(v3, v20),
                );
                if (quotes | slash | ctl | st.odd) == 0 {
                    st.p = st.p.add(64);
                    st.safe_p = st.p;
                    st.safe_non_ascii = st.has_non_ascii;
                    continue;
                }
                let mut next_odd = st.odd;
                let escaped = escaped_mask(slash, &mut next_odd);
                let cls = |v| {
                    let lo = _mm_shuffle_epi8(lut_lo, _mm_and_si128(v, mask_0f));
                    let hi = _mm_shuffle_epi8(lut_hi, _mm_and_si128(_mm_srli_epi16(v, 4), mask_0f));
                    _mm_and_si128(lo, hi)
                };
                let (c0, c1, c2, c3) = (cls(v0), cls(v1), cls(v2), cls(v3));
                let letter = tst4(c0, c1, c2, c3, v_let_u);
                let u = tst4(c0, c1, c2, c3, v_u) & escaped;
                let (mut esc_bad, mut digits, mut non_ascii_u, mut high) =
                    (escaped & !letter, 0, 0, 0);

                if u != 0 {
                    let hex = tst4(c0, c1, c2, c3, v_hex);
                    let d = tst4(c0, c1, c2, c3, v_d);
                    digits = (u << 1) | (u << 2) | (u << 3) | (u << 4);
                    esc_bad |= (digits & !hex) | ((u >> 60) << 60);
                    let (b0, b1, b2, b3) = (
                        _mm_or_si128(v0, v20),
                        _mm_or_si128(v1, v20),
                        _mm_or_si128(v2, v20),
                        _mm_or_si128(v3, v20),
                    );
                    let lt8 = pack64_sse(
                        _mm_cmplt_epi8(b0, v_8),
                        _mm_cmplt_epi8(b1, v_8),
                        _mm_cmplt_epi8(b2, v_8),
                        _mm_cmplt_epi8(b3, v_8),
                    );
                    let ltc = pack64_sse(
                        _mm_cmplt_epi8(b0, v_c),
                        _mm_cmplt_epi8(b1, v_c),
                        _mm_cmplt_epi8(b2, v_c),
                        _mm_cmplt_epi8(b3, v_c),
                    );
                    let zero_m = pack64_sse(
                        _mm_cmpeq_epi8(v0, v_0),
                        _mm_cmpeq_epi8(v1, v_0),
                        _mm_cmpeq_epi8(v2, v_0),
                        _mm_cmpeq_epi8(v3, v_0),
                    );
                    let (surr_bad, h, nau) = eval_u_escape_masks(u, d, lt8, ltc, zero_m);
                    esc_bad |= surr_bad;
                    (high, non_ascii_u) = (h, nau);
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

    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt")]
    unsafe fn scan_utf8_string_loop(mut p: *const u8, end: *const u8, try_short: bool) -> Utf8Scan {
        let orig_p = p;
        // SAFETY: Static 16-byte LUTs; all loads guarded against `end`.
        unsafe {
            let bh = _mm_loadu_si128(KL_BEFORE_HIGH.as_ptr().cast());
            let bl = _mm_loadu_si128(KL_BEFORE_LOW.as_ptr().cast());
            let oh = _mm_loadu_si128(KL_OWN_HIGH.as_ptr().cast());
            let lim = _mm_loadu_si128(KL_OPEN_LIMIT.as_ptr().cast());
            let (vq, vbs) = (_mm_set1_epi8(b'"' as i8), _mm_set1_epi8(b'\\' as i8));
            let (bias, v20_b) = (
                _mm_set1_epi8(0x80u8 as i8),
                _mm_set1_epi8((0x20u8 ^ 0x80u8) as i8),
            );
            let zero = _mm_setzero_si128();

            if try_short && end.offset_from(p) >= 16 {
                let v0 = _mm_loadu_si128(p.cast());
                let m0 = _mm_movemask_epi8(utf8_stop_16_sse!(v0, vq, vbs, bias, v20_b)) as u32;
                if m0 != 0 {
                    let k0 = m0.trailing_zeros() as usize;
                    if k0 == 0 {
                        return Utf8Scan::Stop {
                            ptr: p,
                            saw_non_ascii: false,
                        };
                    }
                    let w0 =
                        _mm_and_si128(v0, _mm_loadu_si128(LEAD_MASK.as_ptr().add(32 - k0).cast()));
                    let (e0, _) = kl_step_16_sse(zero, zero, w0, bh, bl, oh);
                    if _mm_testz_si128(e0, e0) == 0 {
                        return scan_utf8_string_loop_scalar(orig_p, end);
                    }
                    return Utf8Scan::Stop {
                        ptr: p.add(k0),
                        saw_non_ascii: _mm_movemask_epi8(w0) != 0,
                    };
                }
                if end.offset_from(p) >= 32 {
                    let v1 = _mm_loadu_si128(p.add(16).cast());
                    let m1 = _mm_movemask_epi8(utf8_stop_16_sse!(v1, vq, vbs, bias, v20_b)) as u32;
                    if m1 != 0 {
                        let k1 = m1.trailing_zeros() as usize;
                        let w1 = _mm_and_si128(
                            v1,
                            _mm_loadu_si128(LEAD_MASK.as_ptr().add(32 - k1).cast()),
                        );
                        let (e0, l0) = kl_step_16_sse(zero, zero, v0, bh, bl, oh);
                        let (e1, _) = kl_step_16_sse(v0, l0, w1, bh, bl, oh);
                        let e = _mm_or_si128(e0, e1);
                        if _mm_testz_si128(e, e) == 0 {
                            return scan_utf8_string_loop_scalar(orig_p, end);
                        }
                        return Utf8Scan::Stop {
                            ptr: p.add(16 + k1),
                            saw_non_ascii: _mm_movemask_epi8(_mm_or_si128(v0, w1)) != 0,
                        };
                    }
                }
            }

            let (mut pr, mut pl, mut err, mut high, mut saw_non_ascii) =
                (zero, zero, zero, false, false);
            while end.offset_from(p) >= 64 {
                let (v0, v1, v2, v3) = (
                    _mm_loadu_si128(p.cast()),
                    _mm_loadu_si128(p.add(16).cast()),
                    _mm_loadu_si128(p.add(32).cast()),
                    _mm_loadu_si128(p.add(48).cast()),
                );
                let s0 = utf8_stop_16_sse!(v0, vq, vbs, bias, v20_b);
                let s1 = utf8_stop_16_sse!(v1, vq, vbs, bias, v20_b);
                let s2 = utf8_stop_16_sse!(v2, vq, vbs, bias, v20_b);
                let s3 = utf8_stop_16_sse!(v3, vq, vbs, bias, v20_b);
                let any_stop = _mm_or_si128(_mm_or_si128(s0, s1), _mm_or_si128(s2, s3));
                let is_ascii =
                    _mm_movemask_epi8(_mm_or_si128(_mm_or_si128(v0, v1), _mm_or_si128(v2, v3)))
                        == 0;
                if _mm_testz_si128(any_stop, any_stop) == 0 {
                    let stop = pack64_sse(s0, s1, s2, s3).trailing_zeros() as usize;
                    if !is_ascii {
                        let (tail_err, has_hi) =
                            kl_validate_tail_64_sse(p, stop + 1, pr, pl, bh, bl, oh, lim, false);
                        saw_non_ascii |= has_hi;
                        err = _mm_or_si128(err, tail_err);
                    } else if high {
                        err = _mm_or_si128(err, _mm_subs_epu8(pr, lim));
                    }
                    if _mm_testz_si128(err, err) == 0 {
                        return scan_utf8_string_loop_scalar(orig_p, end);
                    }
                    return Utf8Scan::Stop {
                        ptr: p.add(stop),
                        saw_non_ascii,
                    };
                }
                if is_ascii {
                    if high {
                        err = _mm_or_si128(err, _mm_subs_epu8(pr, lim));
                        (pr, pl, high) = (zero, zero, false);
                    }
                } else {
                    saw_non_ascii = true;
                    let (e0, l0) = kl_step_16_sse(pr, pl, v0, bh, bl, oh);
                    let (e1, l1) = kl_step_16_sse(v0, l0, v1, bh, bl, oh);
                    let (e2, l2) = kl_step_16_sse(v1, l1, v2, bh, bl, oh);
                    let (e3, l3) = kl_step_16_sse(v2, l2, v3, bh, bl, oh);
                    err = _mm_or_si128(
                        err,
                        _mm_or_si128(_mm_or_si128(e0, e1), _mm_or_si128(e2, e3)),
                    );
                    (pr, pl, high) = (v3, l3, true);
                }
                p = p.add(64);
            }

            let stop = find_utf8_tail_stop(p, end, &mut saw_non_ascii);
            if stop > 0 || high {
                let (tail_err, _) = kl_validate_tail_64_sse(p, stop, pr, pl, bh, bl, oh, lim, true);
                err = _mm_or_si128(err, tail_err);
            }
            if _mm_testz_si128(err, err) == 0 {
                return scan_utf8_string_loop_scalar(orig_p, end);
            }
            Utf8Scan::Stop {
                ptr: p.add(stop),
                saw_non_ascii,
            }
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt")]
    unsafe fn eq_bytes_up_to_64(a: *const u8, b: *const u8, n: usize) -> bool {
        // SAFETY: Caller guarantees `3 <= n <= 64` and 64 readable bytes at `a` and `b`.
        unsafe {
            if n <= 16 {
                return eq_bytes_up_to_16_gpr(a, b, n);
            }
            if n <= 32 {
                let d0 = _mm_xor_si128(_mm_loadu_si128(a.cast()), _mm_loadu_si128(b.cast()));
                let d1 = _mm_xor_si128(
                    _mm_loadu_si128(a.add(n - 16).cast()),
                    _mm_loadu_si128(b.add(n - 16).cast()),
                );
                let diff = _mm_or_si128(d0, d1);
                return _mm_testz_si128(diff, diff) != 0;
            }
            let d0 = _mm_xor_si128(_mm_loadu_si128(a.cast()), _mm_loadu_si128(b.cast()));
            let d1 = _mm_xor_si128(
                _mm_loadu_si128(a.add(16).cast()),
                _mm_loadu_si128(b.add(16).cast()),
            );
            let d2 = _mm_xor_si128(
                _mm_loadu_si128(a.add(n - 32).cast()),
                _mm_loadu_si128(b.add(n - 32).cast()),
            );
            let d3 = _mm_xor_si128(
                _mm_loadu_si128(a.add(n - 16).cast()),
                _mm_loadu_si128(b.add(n - 16).cast()),
            );
            let diff = _mm_or_si128(_mm_or_si128(d0, d1), _mm_or_si128(d2, d3));
            _mm_testz_si128(diff, diff) != 0
        }
    }

    #[inline]
    #[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt")]
    unsafe fn scan_parallel_chunk<const BUILD: bool>(
        src: &[u8],
        chunk_start: usize,
        chunk_end: usize,
        doc_start: usize,
        is_last_chunk: bool,
        init_esc_in: u64,
        out_masks: &mut [MaybeUninit<BlockMasks>],
        out_bs_ctrl_bits: &mut [u64],
    ) -> ChunkSummary {
        let chunk_len = chunk_end - chunk_start;
        let num_blocks = chunk_len.div_ceil(64);
        debug_assert_eq!(out_masks.len(), num_blocks);

        // SAFETY: All static LUTs are 16 bytes; all loads are bounds-checked against `chunk_end`.
        unsafe {
            let lo_lut = _mm_loadu_si128(PAR_CLS_LO_LUT.as_ptr().cast());
            let hi_lut = _mm_loadu_si128(PAR_CLS_HI_LUT.as_ptr().cast());
            let bh = _mm_loadu_si128(KL_BEFORE_HIGH.as_ptr().cast());
            let bl = _mm_loadu_si128(KL_BEFORE_LOW.as_ptr().cast());
            let oh = _mm_loadu_si128(KL_OWN_HIGH.as_ptr().cast());
            let mask_0f = _mm_set1_epi8(0x0F);
            let zero = _mm_setzero_si128();
            let v20 = _mm_set1_epi8(0x20);
            let v1f = _mm_set1_epi8(0x1F);
            let v_st_other = _mm_set1_epi8(0x38);
            let v_st_all = _mm_set1_epi8(0x3C);
            let v_ws = _mm_set1_epi8(0x03);

            let mut kl_prev = zero;
            let mut kl_prev_lead = zero;
            let mut prev_has_hi = false;
            if let Some(pre) = fill_prechunk_utf8_tail::<16>(src, chunk_start, doc_start) {
                prev_has_hi = true;
                kl_prev = _mm_loadu_si128(pre.as_ptr().cast());
                let p1 = _mm_alignr_epi8(kl_prev, zero, 15);
                kl_prev_lead = _mm_or_si128(
                    _mm_subs_epu8(kl_prev, _mm_set1_epi8((0xE0u8 - 0x80u8) as i8)),
                    _mm_subs_epu8(p1, _mm_set1_epi8((0xF0u8 - 0x80u8) as i8)),
                );
            }
            let mut kl_err_acc = zero;
            let mut acc = ParChunkAcc::<BUILD>::new(chunk_len, init_esc_in);
            let base_ptr = src.as_ptr().add(chunk_start);
            let full_blocks = chunk_len / 64;
            let mut pad_buf = [b' '; 64];

            for b_idx in 0..num_blocks {
                let (blk_ptr, valid_len, is_partial) =
                    load_par_block_ptr(base_ptr, chunk_len, full_blocks, b_idx, &mut pad_buf);

                let v0 = _mm_loadu_si128(blk_ptr.cast());
                let v1 = _mm_loadu_si128(blk_ptr.add(16).cast());
                let v2 = _mm_loadu_si128(blk_ptr.add(32).cast());
                let v3 = _mm_loadu_si128(blk_ptr.add(48).cast());

                macro_rules! cls16 {
                    ($v:expr) => {
                        _mm_and_si128(
                            _mm_shuffle_epi8(lo_lut, _mm_and_si128($v, mask_0f)),
                            _mm_shuffle_epi8(hi_lut, _mm_and_si128(_mm_srli_epi16($v, 4), mask_0f)),
                        )
                    };
                }
                let c0 = cls16!(v0);
                let c1 = cls16!(v1);
                let c2 = cls16!(v2);
                let c3 = cls16!(v3);

                macro_rules! pack_and4 {
                    ($m:expr) => {
                        pack64_sse(
                            _mm_cmpgt_epi8(_mm_and_si128(c0, $m), zero),
                            _mm_cmpgt_epi8(_mm_and_si128(c1, $m), zero),
                            _mm_cmpgt_epi8(_mm_and_si128(c2, $m), zero),
                            _mm_cmpgt_epi8(_mm_and_si128(c3, $m), zero),
                        )
                    };
                }
                let bs = pack64_sse(c0, c1, c2, c3);
                let qt = pack64_sse(
                    _mm_slli_epi16(c0, 1),
                    _mm_slli_epi16(c1, 1),
                    _mm_slli_epi16(c2, 1),
                    _mm_slli_epi16(c3, 1),
                );
                let (op, st_other) = if BUILD {
                    (
                        pack64_sse(
                            _mm_slli_epi16(c0, 5),
                            _mm_slli_epi16(c1, 5),
                            _mm_slli_epi16(c2, 5),
                            _mm_slli_epi16(c3, 5),
                        ),
                        pack_and4!(v_st_other),
                    )
                } else {
                    (pack_and4!(v_st_all), 0)
                };
                let ws = pack_and4!(v_ws);
                let ctl_or_hi = pack64_sse(
                    _mm_cmplt_epi8(v0, v20),
                    _mm_cmplt_epi8(v1, v20),
                    _mm_cmplt_epi8(v2, v20),
                    _mm_cmplt_epi8(v3, v20),
                );
                let special = ctl_or_hi | bs;

                let has_hi = if (ctl_or_hi & !ws) != 0 {
                    let or_all = _mm_or_si128(_mm_or_si128(v0, v1), _mm_or_si128(v2, v3));
                    _mm_movemask_epi8(or_all) != 0
                } else {
                    false
                };
                if has_hi || prev_has_hi {
                    let (e0, l0) = kl_step_16_sse(kl_prev, kl_prev_lead, v0, bh, bl, oh);
                    if has_hi {
                        let (e1, l1) = kl_step_16_sse(v0, l0, v1, bh, bl, oh);
                        let (e2, l2) = kl_step_16_sse(v1, l1, v2, bh, bl, oh);
                        let (e3, l3) = kl_step_16_sse(v2, l2, v3, bh, bl, oh);
                        kl_err_acc = _mm_or_si128(
                            kl_err_acc,
                            _mm_or_si128(_mm_or_si128(e0, e1), _mm_or_si128(e2, e3)),
                        );
                        kl_prev = v3;
                        kl_prev_lead = l3;
                        prev_has_hi = _mm_movemask_epi8(v3) != 0;
                    } else {
                        kl_err_acc = _mm_or_si128(kl_err_acc, e0);
                        kl_prev = zero;
                        kl_prev_lead = zero;
                        prev_has_hi = false;
                    }
                }

                let has_bs_ctrl = if special == 0 {
                    false
                } else if !has_hi || bs != 0 || (ctl_or_hi & ws) != 0 {
                    true
                } else {
                    let bc0 = _mm_cmpeq_epi8(_mm_subs_epu8(v0, v1f), zero);
                    let bc1 = _mm_cmpeq_epi8(_mm_subs_epu8(v1, v1f), zero);
                    let bc2 = _mm_cmpeq_epi8(_mm_subs_epu8(v2, v1f), zero);
                    let bc3 = _mm_cmpeq_epi8(_mm_subs_epu8(v3, v1f), zero);
                    _mm_movemask_epi8(_mm_or_si128(_mm_or_si128(bc0, bc1), _mm_or_si128(bc2, bc3)))
                        != 0
                };

                acc.push_block(
                    b_idx,
                    valid_len,
                    is_partial,
                    bs,
                    qt,
                    op,
                    st_other,
                    ws,
                    special,
                    has_bs_ctrl,
                    prefix_xor_portable,
                    out_masks,
                    out_bs_ctrl_bits,
                );
            }

            if is_last_chunk && prev_has_hi {
                let lim = _mm_loadu_si128(KL_OPEN_LIMIT.as_ptr().cast());
                kl_err_acc = _mm_or_si128(kl_err_acc, _mm_subs_epu8(kl_prev, lim));
            }
            acc.finish(
                src,
                chunk_start,
                chunk_end,
                num_blocks,
                _mm_testz_si128(kl_err_acc, kl_err_acc) == 0,
                out_bs_ctrl_bits,
            )
        }
    }
}
