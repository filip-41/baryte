use core::arch::x86_64::*;
use core::mem::MaybeUninit;

use super::avx2::scan_utf8_string_loop_avx2;
use super::sse::{scan_non_ws_16_sse, scan_string_16_sse};
use super::{X86V3, X86V4};
use crate::kern::json::{
    BlockMasks, ChunkSummary, ESC_D, ESC_HEX, ESC_LETTER, ESC_LUT_HI, ESC_LUT_LO, ESC_U,
    EscapedState, JsonKernel, ScanEscaped64, Utf8Scan, escaped_mask, eval_u_escape_masks,
    finish_escaped_block, memchr_tail,
};

impl JsonKernel for X86V4 {
    #[inline]
    #[target_feature(
        enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq,avx512f,avx512cd,avx512bw,avx512vl,avx512dq,avx512vbmi,vpclmulqdq"
    )]
    unsafe fn scan_string_16(p: *const u8) -> usize {
        // SAFETY: X86V4 implies SSE4.2; caller guarantees 16 readable bytes.
        unsafe { scan_string_16_sse(p) }
    }

    #[inline]
    #[target_feature(
        enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq,avx512f,avx512cd,avx512bw,avx512vl,avx512dq,avx512vbmi,vpclmulqdq"
    )]
    unsafe fn scan_non_ws_16(p: *const u8) -> usize {
        // SAFETY: X86V4 implies SSE4.2; caller guarantees 16 readable bytes.
        unsafe { scan_non_ws_16_sse(p) }
    }

    #[inline]
    #[target_feature(
        enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq,avx512f,avx512cd,avx512bw,avx512vl,avx512dq,avx512vbmi,vpclmulqdq"
    )]
    unsafe fn all_eq_byte_prefix(p: *const u8, k: usize, b: u8) -> bool {
        // SAFETY: Caller guarantees `k < 32` and 32 readable bytes at `p`.
        unsafe {
            let v = _mm256_loadu_si256(p.cast());
            let eq = _mm256_cmpeq_epi8_mask(v, _mm256_set1_epi8(b as i8));
            let need = (1u32 << k) - 1;
            (eq & need) == need
        }
    }

    #[inline]
    #[target_feature(
        enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq,avx512f,avx512cd,avx512bw,avx512vl,avx512dq,avx512vbmi,vpclmulqdq"
    )]
    unsafe fn scan_number_block_masks(p: *const u8) -> [u64; 7] {
        // SAFETY: Caller guarantees 64 readable bytes at `p`.
        unsafe {
            let v = _mm512_loadu_si512(p.cast());
            let v0 = _mm512_set1_epi8(b'0' as i8);
            let dg = _mm512_cmplt_epu8_mask(_mm512_sub_epi8(v, v0), _mm512_set1_epi8(10));
            [
                dg,
                _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8(b'-' as i8)),
                _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8(b'.' as i8)),
                _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8(b',' as i8)),
                _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8(b'[' as i8)),
                _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8(b']' as i8)),
                _mm512_cmpeq_epi8_mask(v, v0),
            ]
        }
    }

    #[inline]
    #[target_feature(
        enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq,avx512f,avx512cd,avx512bw,avx512vl,avx512dq,avx512vbmi,vpclmulqdq"
    )]
    unsafe fn scan_ascii_string_64_loop(mut p: *const u8, end: *const u8) -> *const u8 {
        let vq = _mm512_set1_epi8(b'"' as i8);
        let vbs = _mm512_set1_epi8(b'\\' as i8);
        let v20 = _mm512_set1_epi8(0x20);
        // SAFETY: Strictly bounded `end.offset_from(p) >= 64`; zero masked reads past `end`.
        unsafe {
            while end.offset_from(p) >= 64 {
                let v = _mm512_loadu_si512(p.cast());
                let stop = _mm512_cmpeq_epi8_mask(v, vq)
                    | _mm512_cmpeq_epi8_mask(v, vbs)
                    | _mm512_cmplt_epi8_mask(v, v20);
                if stop != 0 {
                    return p.add(stop.trailing_zeros() as usize);
                }
                p = p.add(64);
            }
        }
        p
    }

    #[inline]
    #[target_feature(
        enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq,avx512f,avx512cd,avx512bw,avx512vl,avx512dq,avx512vbmi,vpclmulqdq"
    )]
    unsafe fn scan_escaped_string_64(p: *const u8, end: *const u8) -> ScanEscaped64 {
        // Native 64-byte AVX-512BW escape scan: one ZMM load + native `u64` opmasks per block.
        // SAFETY: Static 16-byte tables; loop bounds every 64-byte load against `end`.
        unsafe {
            let lut_lo = _mm512_broadcast_i32x4(_mm_loadu_si128(ESC_LUT_LO.as_ptr().cast()));
            let lut_hi = _mm512_broadcast_i32x4(_mm_loadu_si128(ESC_LUT_HI.as_ptr().cast()));
            let mask_0f = _mm512_set1_epi8(0x0F);
            let vq = _mm512_set1_epi8(b'"' as i8);
            let vbs = _mm512_set1_epi8(b'\\' as i8);
            let v20 = _mm512_set1_epi8(0x20);
            let v_let_u = _mm512_set1_epi8((ESC_LETTER | ESC_U) as i8);
            let v_u = _mm512_set1_epi8(ESC_U as i8);
            let v_hex = _mm512_set1_epi8(ESC_HEX as i8);
            let v_d = _mm512_set1_epi8(ESC_D as i8);
            let v_or20 = _mm512_set1_epi8(0x20);
            let v_8 = _mm512_set1_epi8(b'8' as i8);
            let v_c = _mm512_set1_epi8(b'c' as i8);
            let v_0 = _mm512_set1_epi8(b'0' as i8);

            let mut st = EscapedState::new(p);

            while end.offset_from(st.p) >= 64 {
                let v = _mm512_loadu_si512(st.p.cast());
                let quotes = _mm512_cmpeq_epi8_mask(v, vq);
                let slash = _mm512_cmpeq_epi8_mask(v, vbs);
                let ctl = _mm512_cmplt_epi8_mask(v, v20);

                if (quotes | slash | ctl | st.odd) == 0 {
                    st.p = st.p.add(64);
                    st.safe_p = st.p;
                    st.safe_non_ascii = st.has_non_ascii;
                    continue;
                }

                let mut next_odd = st.odd;
                let escaped = escaped_mask(slash, &mut next_odd);

                let lo = _mm512_shuffle_epi8(lut_lo, _mm512_and_si512(v, mask_0f));
                let hi = _mm512_shuffle_epi8(
                    lut_hi,
                    _mm512_and_si512(_mm512_srli_epi16::<4>(v), mask_0f),
                );
                let c = _mm512_and_si512(lo, hi);

                let letter = _mm512_test_epi8_mask(c, v_let_u);
                let u = _mm512_test_epi8_mask(c, v_u) & escaped;
                let hex = _mm512_test_epi8_mask(c, v_hex);
                let d = _mm512_test_epi8_mask(c, v_d);

                let digits = (u << 1) | (u << 2) | (u << 3) | (u << 4);
                let mut esc_bad = (escaped & !letter) | (digits & !hex) | ((u >> 60) << 60);
                let mut non_ascii_u = 0u64;
                let mut high = 0u64;

                if u != 0 {
                    let b = _mm512_or_si512(v, v_or20);
                    let lt8 = _mm512_cmplt_epu8_mask(b, v_8);
                    let ltc = _mm512_cmplt_epu8_mask(b, v_c);
                    let zero_m = _mm512_cmpeq_epi8_mask(v, v_0);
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

    #[inline]
    #[target_feature(
        enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq,avx512f,avx512cd,avx512bw,avx512vl,avx512dq,avx512vbmi,vpclmulqdq"
    )]
    unsafe fn scan_utf8_string_loop(p: *const u8, end: *const u8, try_short: bool) -> Utf8Scan {
        // SAFETY: X86V4 implies AVX2; caller guarantees `p <= end`.
        unsafe { scan_utf8_string_loop_avx2(p, end, try_short) }
    }

    #[inline]
    #[target_feature(
        enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq,avx512f,avx512cd,avx512bw,avx512vl,avx512dq,avx512vbmi,vpclmulqdq"
    )]
    unsafe fn eq_bytes_up_to_64(a: *const u8, b: *const u8, n: usize) -> bool {
        // SAFETY: Caller guarantees `3 <= n <= 64` and 64 readable bytes at `a` and `b`.
        unsafe {
            let mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
            let neq =
                _mm512_cmpneq_epi8_mask(_mm512_loadu_si512(a.cast()), _mm512_loadu_si512(b.cast()));
            (neq & mask) == 0
        }
    }

    #[inline]
    #[target_feature(
        enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq,avx512f,avx512cd,avx512bw,avx512vl,avx512dq,avx512vbmi,vpclmulqdq"
    )]
    unsafe fn memchr_delim(src: &[u8], delim: u8) -> Option<usize> {
        let vd = _mm512_set1_epi8(delim as i8);
        let len = src.len();
        let ptr = src.as_ptr();
        let mut i = 0usize;
        // SAFETY: Strictly bounded `i + 64 <= len`; scalar tail avoids masked over-reads.
        unsafe {
            while i + 64 <= len {
                let m = _mm512_cmpeq_epi8_mask(_mm512_loadu_si512(ptr.add(i).cast()), vd);
                if m != 0 {
                    return Some(i + m.trailing_zeros() as usize);
                }
                i += 64;
            }
        }
        memchr_tail(src, i, delim)
    }

    #[inline]
    #[target_feature(
        enable = "ssse3,sse4.1,sse4.2,popcnt,avx2,bmi1,bmi2,lzcnt,pclmulqdq,avx512f,avx512cd,avx512bw,avx512vl,avx512dq,avx512vbmi,vpclmulqdq"
    )]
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
        // SAFETY: `X86V4` is a strict superset of `X86V3`.
        unsafe {
            X86V3::scan_parallel_chunk::<BUILD>(
                src,
                chunk_start,
                chunk_end,
                doc_start,
                is_last_chunk,
                init_esc_in,
                out_masks,
                out_bs_ctrl_bits,
            )
        }
    }
}
