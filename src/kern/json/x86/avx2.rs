use core::arch::x86_64::*;
use core::mem::MaybeUninit;

use super::X86V3;
use super::sse::{scan_non_ws_16_sse, scan_string_16_sse};
use crate::kern::json::{
    BlockMasks, ChunkSummary, ESC_D, ESC_HEX, ESC_LETTER, ESC_LUT_HI, ESC_LUT_LO, ESC_U,
    EscapedState, JsonKernel, KL_BEFORE_HIGH, KL_BEFORE_LOW, KL_OPEN_LIMIT, KL_OWN_HIGH, LEAD_MASK,
    PAR_CLS_HI_LUT, PAR_CLS_LO_LUT, ParChunkAcc, ScanEscaped64, Utf8Scan, escaped_mask,
    eval_u_escape_masks, fill_prechunk_utf8_tail, find_utf8_tail_stop, finish_escaped_block,
    load_par_block_ptr, scan_utf8_string_loop_scalar,
};

#[inline]
#[target_feature(enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq")]
unsafe fn pack64_avx2(m0: __m256i, m1: __m256i) -> u64 {
    let lo = (_mm256_movemask_epi8(m0) as u32) as u64;
    let hi = (_mm256_movemask_epi8(m1) as u32) as u64;
    lo | (hi << 32)
}

use crate::kern::utf8::x86_impl::{kl_step_32_avx2, kl_validate_tail_64_avx2};

macro_rules! utf8_stop_32_avx2 {
    ($v:expr, $vq:expr, $vbs:expr, $bias:expr, $v20_b:expr) => {
        _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8($v, $vq), _mm256_cmpeq_epi8($v, $vbs)),
            _mm256_cmpgt_epi8($v20_b, _mm256_xor_si256($v, $bias)),
        )
    };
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
        let bh = _mm256_broadcastsi128_si256(_mm_loadu_si128(KL_BEFORE_HIGH.as_ptr().cast()));
        let bl = _mm256_broadcastsi128_si256(_mm_loadu_si128(KL_BEFORE_LOW.as_ptr().cast()));
        let oh = _mm256_broadcastsi128_si256(_mm_loadu_si128(KL_OWN_HIGH.as_ptr().cast()));
        let lim16 = _mm_loadu_si128(KL_OPEN_LIMIT.as_ptr().cast());
        let (vq, vbs) = (_mm256_set1_epi8(b'"' as i8), _mm256_set1_epi8(b'\\' as i8));
        let (bias, v20_b) = (
            _mm256_set1_epi8(0x80u8 as i8),
            _mm256_set1_epi8((0x20u8 ^ 0x80u8) as i8),
        );
        let zero = _mm256_setzero_si256();

        if try_short && end.offset_from(p) >= 32 {
            let v = _mm256_loadu_si256(p.cast());
            let m = _mm256_movemask_epi8(utf8_stop_32_avx2!(v, vq, vbs, bias, v20_b)) as u32;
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

        let (mut pr, mut pl, mut err, mut high, mut saw_non_ascii) =
            (zero, zero, zero, false, false);
        while end.offset_from(p) >= 64 {
            let (v0, v1) = (
                _mm256_loadu_si256(p.cast()),
                _mm256_loadu_si256(p.add(32).cast()),
            );
            let s0 = utf8_stop_32_avx2!(v0, vq, vbs, bias, v20_b);
            let s1 = utf8_stop_32_avx2!(v1, vq, vbs, bias, v20_b);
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
                    err = _mm256_or_si256(
                        err,
                        _mm256_zextsi128_si256(_mm_subs_epu8(
                            _mm256_extracti128_si256::<1>(pr),
                            lim16,
                        )),
                    );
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
                    err = _mm256_or_si256(
                        err,
                        _mm256_zextsi128_si256(_mm_subs_epu8(
                            _mm256_extracti128_si256::<1>(pr),
                            lim16,
                        )),
                    );
                    (pr, pl, high) = (zero, zero, false);
                }
            } else {
                saw_non_ascii = true;
                let (e0, l0) = kl_step_32_avx2(pr, pl, v0, bh, bl, oh);
                let (e1, l1) = kl_step_32_avx2(v0, l0, v1, bh, bl, oh);
                err = _mm256_or_si256(err, _mm256_or_si256(e0, e1));
                (pr, pl, high) = (v1, l1, true);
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
            let (v0, v1) = (
                _mm256_loadu_si256(p.cast()),
                _mm256_loadu_si256(p.add(32).cast()),
            );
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
        let (vq, vbs, v20) = (
            _mm256_set1_epi8(b'"' as i8),
            _mm256_set1_epi8(b'\\' as i8),
            _mm256_set1_epi8(0x20),
        );
        // SAFETY: Loop checks `end.offset_from(p) >= 64` before loading 64 bytes.
        unsafe {
            let stop32 = |v| {
                _mm256_or_si256(
                    _mm256_or_si256(_mm256_cmpeq_epi8(v, vq), _mm256_cmpeq_epi8(v, vbs)),
                    _mm256_cmpgt_epi8(v20, v),
                )
            };
            while end.offset_from(p) >= 64 {
                let (s0, s1) = (
                    stop32(_mm256_loadu_si256(p.cast())),
                    stop32(_mm256_loadu_si256(p.add(32).cast())),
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
        // SAFETY: Static 16-byte tables; loop bounds every 64-byte load against `end`.
        unsafe {
            let lut_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(ESC_LUT_LO.as_ptr().cast()));
            let lut_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(ESC_LUT_HI.as_ptr().cast()));
            let (mask_0f, zero) = (_mm256_set1_epi8(0x0F), _mm256_setzero_si256());
            let (vq, vbs, v20) = (
                _mm256_set1_epi8(b'"' as i8),
                _mm256_set1_epi8(b'\\' as i8),
                _mm256_set1_epi8(0x20),
            );
            let (v_let_u, v_u) = (
                _mm256_set1_epi8((ESC_LETTER | ESC_U) as i8),
                _mm256_set1_epi8(ESC_U as i8),
            );
            let (v_hex, v_d) = (
                _mm256_set1_epi8(ESC_HEX as i8),
                _mm256_set1_epi8(ESC_D as i8),
            );
            let (v_8, v_c, v_0) = (
                _mm256_set1_epi8(b'8' as i8),
                _mm256_set1_epi8(b'c' as i8),
                _mm256_set1_epi8(b'0' as i8),
            );
            let mut st = EscapedState::new(p);
            let tst2 = |c0, c1, mask| -> u64 {
                !pack64_avx2(
                    _mm256_cmpeq_epi8(_mm256_and_si256(c0, mask), zero),
                    _mm256_cmpeq_epi8(_mm256_and_si256(c1, mask), zero),
                )
            };
            while end.offset_from(st.p) >= 64 {
                let (v0, v1) = (
                    _mm256_loadu_si256(st.p.cast()),
                    _mm256_loadu_si256(st.p.add(32).cast()),
                );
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
                let cls = |v| {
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
                let (mut esc_bad, mut digits, mut non_ascii_u, mut high) =
                    (escaped & !letter, 0, 0, 0);
                if u != 0 {
                    let (hex, d) = (tst2(c0, c1, v_hex), tst2(c0, c1, v_d));
                    digits = (u << 1) | (u << 2) | (u << 3) | (u << 4);
                    esc_bad |= (digits & !hex) | ((u >> 60) << 60);
                    let (b0, b1) = (_mm256_or_si256(v0, v20), _mm256_or_si256(v1, v20));
                    let lt8 = pack64_avx2(_mm256_cmpgt_epi8(v_8, b0), _mm256_cmpgt_epi8(v_8, b1));
                    let ltc = pack64_avx2(_mm256_cmpgt_epi8(v_c, b0), _mm256_cmpgt_epi8(v_c, b1));
                    let zero_m =
                        pack64_avx2(_mm256_cmpeq_epi8(v0, v_0), _mm256_cmpeq_epi8(v1, v_0));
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
            let lo16 = _mm_loadu_si128(PAR_CLS_LO_LUT.as_ptr().cast());
            let hi16 = _mm_loadu_si128(PAR_CLS_HI_LUT.as_ptr().cast());
            let lo_lut = _mm256_broadcastsi128_si256(lo16);
            let hi_lut = _mm256_broadcastsi128_si256(hi16);
            let bh = _mm256_broadcastsi128_si256(_mm_loadu_si128(KL_BEFORE_HIGH.as_ptr().cast()));
            let bl = _mm256_broadcastsi128_si256(_mm_loadu_si128(KL_BEFORE_LOW.as_ptr().cast()));
            let oh = _mm256_broadcastsi128_si256(_mm_loadu_si128(KL_OWN_HIGH.as_ptr().cast()));
            let mask_0f = _mm256_set1_epi8(0x0F);
            let zero = _mm256_setzero_si256();
            let v20 = _mm256_set1_epi8(0x20);
            let v1f = _mm256_set1_epi8(0x1F);
            let v_st_other = _mm256_set1_epi8(0x38);
            let v_st_all = _mm256_set1_epi8(0x3C);
            let v_ws = _mm256_set1_epi8(0x03);
            let all_ones_128 = _mm_set1_epi8(-1);

            let mut kl_prev = zero;
            let mut kl_prev_lead = zero;
            let mut prev_has_hi = false;
            if let Some(pre) = fill_prechunk_utf8_tail::<32>(src, chunk_start, doc_start) {
                prev_has_hi = true;
                kl_prev = _mm256_loadu_si256(pre.as_ptr().cast());
                let prev_hi = _mm256_permute2x128_si256::<0x21>(zero, kl_prev);
                let p1 = _mm256_alignr_epi8::<15>(kl_prev, prev_hi);
                kl_prev_lead = _mm256_or_si256(
                    _mm256_subs_epu8(kl_prev, _mm256_set1_epi8((0xE0u8 - 0x80u8) as i8)),
                    _mm256_subs_epu8(p1, _mm256_set1_epi8((0xF0u8 - 0x80u8) as i8)),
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

                let v0 = _mm256_loadu_si256(blk_ptr.cast());
                let v1 = _mm256_loadu_si256(blk_ptr.add(32).cast());

                macro_rules! cls32 {
                    ($v:expr) => {
                        _mm256_and_si256(
                            _mm256_shuffle_epi8(lo_lut, _mm256_and_si256($v, mask_0f)),
                            _mm256_shuffle_epi8(
                                hi_lut,
                                _mm256_and_si256(_mm256_srli_epi16::<4>($v), mask_0f),
                            ),
                        )
                    };
                }
                let c0 = cls32!(v0);
                let c1 = cls32!(v1);

                macro_rules! pack_and2 {
                    ($m:expr) => {
                        pack64_avx2(
                            _mm256_cmpgt_epi8(_mm256_and_si256(c0, $m), zero),
                            _mm256_cmpgt_epi8(_mm256_and_si256(c1, $m), zero),
                        )
                    };
                }
                let bs = pack64_avx2(c0, c1);
                let qt = pack64_avx2(_mm256_slli_epi16::<1>(c0), _mm256_slli_epi16::<1>(c1));
                let (op, st_other) = if BUILD {
                    (
                        pack64_avx2(_mm256_slli_epi16::<5>(c0), _mm256_slli_epi16::<5>(c1)),
                        pack_and2!(v_st_other),
                    )
                } else {
                    (pack_and2!(v_st_all), 0)
                };
                let ws = pack_and2!(v_ws);
                let ctl_or_hi = pack64_avx2(_mm256_cmpgt_epi8(v20, v0), _mm256_cmpgt_epi8(v20, v1));
                let special = ctl_or_hi | bs;

                let has_hi = if (ctl_or_hi & !ws) != 0 {
                    _mm256_movemask_epi8(_mm256_or_si256(v0, v1)) != 0
                } else {
                    false
                };
                if has_hi || prev_has_hi {
                    let (e0, l0) = kl_step_32_avx2(kl_prev, kl_prev_lead, v0, bh, bl, oh);
                    if has_hi {
                        let (e1, l1) = kl_step_32_avx2(v0, l0, v1, bh, bl, oh);
                        kl_err_acc = _mm256_or_si256(kl_err_acc, _mm256_or_si256(e0, e1));
                        kl_prev = v1;
                        kl_prev_lead = l1;
                        prev_has_hi = _mm256_movemask_epi8(v1) != 0;
                    } else {
                        kl_err_acc = _mm256_or_si256(kl_err_acc, e0);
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
                    let bc0 = _mm256_cmpeq_epi8(_mm256_subs_epu8(v0, v1f), zero);
                    let bc1 = _mm256_cmpeq_epi8(_mm256_subs_epu8(v1, v1f), zero);
                    _mm256_movemask_epi8(_mm256_or_si256(bc0, bc1)) != 0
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
                    |x| {
                        _mm_cvtsi128_si64(_mm_clmulepi64_si128::<0x00>(
                            _mm_cvtsi64_si128(x as i64),
                            all_ones_128,
                        )) as u64
                    },
                    out_masks,
                    out_bs_ctrl_bits,
                );
            }

            if is_last_chunk && prev_has_hi {
                let lim = _mm_loadu_si128(KL_OPEN_LIMIT.as_ptr().cast());
                let open = _mm_subs_epu8(_mm256_extracti128_si256::<1>(kl_prev), lim);
                kl_err_acc = _mm256_or_si256(kl_err_acc, _mm256_zextsi128_si256(open));
            }
            acc.finish(
                src,
                chunk_start,
                chunk_end,
                num_blocks,
                _mm256_testz_si256(kl_err_acc, kl_err_acc) == 0,
                out_bs_ctrl_bits,
            )
        }
    }
}
