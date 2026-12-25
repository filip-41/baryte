use core::arch::aarch64::*;
use core::mem::MaybeUninit;

#[cfg(not(all(target_feature = "aes", not(miri))))]
use super::prefix_xor_portable;
use super::{
    BlockMasks, ChunkSummary, ESC_D, ESC_HEX, ESC_LETTER, ESC_LUT_HI, ESC_LUT_LO, ESC_U,
    EscapedState, JsonKernel, KL_BEFORE_HIGH, KL_BEFORE_LOW, KL_OPEN_LIMIT, KL_OWN_HIGH, LEAD_MASK,
    PAR_CLS_HI_LUT, PAR_CLS_LO_LUT, ParChunkAcc, ScanEscaped64, Utf8Scan, eq_bytes_up_to_16_gpr,
    escaped_mask, eval_u_escape_masks, fill_prechunk_utf8_tail, find_utf8_tail_stop,
    finish_escaped_block, load_par_block_ptr, scan_utf8_string_loop_scalar, string_stop_bytes_8,
};

pub(crate) struct Arm64Neon;

// All lookup tables are `static` so SIMD loads never materialize stack copies.
static BIT_MASK: [u8; 16] = [
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
];

#[inline(always)]
unsafe fn scan_string_16_swar(p: *const u8) -> usize {
    // Parallel 2x8 B GPR SWAR avoids Apple Silicon NEON->GPR cross-domain stalls on short strings.
    // SAFETY: Caller guarantees 16 readable bytes at `p`.
    unsafe {
        let m0 = string_stop_bytes_8(p.cast::<u64>().read_unaligned());
        let m1 = string_stop_bytes_8(p.add(8).cast::<u64>().read_unaligned());
        if m0 != 0 {
            return (m0.trailing_zeros() >> 3) as usize;
        }
        if m1 != 0 {
            return 8 + (m1.trailing_zeros() >> 3) as usize;
        }
        16
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn fold64_neon(
    m0: uint8x16_t,
    m1: uint8x16_t,
    m2: uint8x16_t,
    m3: uint8x16_t,
    bits: uint8x16_t,
) -> uint8x16_t {
    let s0 = vpaddq_u8(vminq_u8(m0, bits), vminq_u8(m1, bits));
    let s1 = vpaddq_u8(vminq_u8(m2, bits), vminq_u8(m3, bits));
    vpaddq_u8(s0, s1)
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn pack64_neon(
    m0: uint8x16_t,
    m1: uint8x16_t,
    m2: uint8x16_t,
    m3: uint8x16_t,
    bits: uint8x16_t,
) -> u64 {
    // SAFETY: Caller runs under `#[target_feature(enable = "neon")]`.
    let s2 = unsafe { fold64_neon(m0, m1, m2, m3, bits) };
    let s3 = vpadd_u8(vget_low_u8(s2), vget_high_u8(s2));
    vget_lane_u64::<0>(vreinterpret_u64_u8(s3))
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn pack2_neon(a: uint8x16_t, b: uint8x16_t) -> (u64, u64) {
    let ab = vreinterpretq_u64_u8(vpaddq_u8(a, b));
    (vgetq_lane_u64::<0>(ab), vgetq_lane_u64::<1>(ab))
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn first_nonzero_16(stop: uint8x16_t) -> usize {
    let nibbles = vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(
        stop,
    ))));
    (nibbles.trailing_zeros() >> 2) as usize
}

/// Combines three mutually disjoint 16-byte masks; uses 1-uop `EOR3` when `+sha3` is enabled.
#[inline(always)]
unsafe fn or3_disjoint(a: uint8x16_t, b: uint8x16_t, c: uint8x16_t) -> uint8x16_t {
    // SAFETY: Caller runs under NEON (and `+sha3` is compile-time enabled in the cfg branch).
    unsafe {
        #[cfg(all(target_feature = "sha3", not(miri)))]
        {
            veor3q_u8(a, b, c)
        }
        #[cfg(not(all(target_feature = "sha3", not(miri))))]
        {
            vorrq_u8(vorrq_u8(a, b), c)
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn ascii_stop_16_neon(
    v: uint8x16_t,
    vq: uint8x16_t,
    vbs: uint8x16_t,
    v20: int8x16_t,
) -> uint8x16_t {
    // SAFETY: `v == '"'`, `v == '\\'`, and `(v as i8) < 0x20` are pairwise disjoint for all u8.
    unsafe {
        or3_disjoint(
            vceqq_u8(v, vq),
            vceqq_u8(v, vbs),
            vcltq_s8(vreinterpretq_s8_u8(v), v20),
        )
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn utf8_stop_16_neon(
    v: uint8x16_t,
    vq: uint8x16_t,
    vbs: uint8x16_t,
    v20: uint8x16_t,
) -> uint8x16_t {
    // SAFETY: `v == '"'`, `v == '\\'`, and `v < 0x20` are pairwise disjoint for all u8.
    unsafe { or3_disjoint(vceqq_u8(v, vq), vceqq_u8(v, vbs), vcltq_u8(v, v20)) }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn skip_clean_ascii_64_neon(
    mut p: *const u8,
    end: *const u8,
    vq: uint8x16_t,
    vbs: uint8x16_t,
    v20: int8x16_t,
) -> *const u8 {
    // SAFETY: Checks `end.offset_from(p) >= 64` before every 64-byte load.
    unsafe {
        while end.offset_from(p) >= 64 {
            let s0 = ascii_stop_16_neon(vld1q_u8(p), vq, vbs, v20);
            let s1 = ascii_stop_16_neon(vld1q_u8(p.add(16)), vq, vbs, v20);
            let s2 = ascii_stop_16_neon(vld1q_u8(p.add(32)), vq, vbs, v20);
            let s3 = ascii_stop_16_neon(vld1q_u8(p.add(48)), vq, vbs, v20);
            let any = vorrq_u8(vorrq_u8(s0, s1), vorrq_u8(s2, s3));
            // Every lane is 0x00 or 0xFF, so the lowest non-zero byte sums to 0xFF or 0xFE (never 0).
            if vpaddd_u64(vreinterpretq_u64_u8(any)) != 0 {
                break;
            }
            p = p.add(64);
        }
    }
    p
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn first_nonzero_64(
    m0: uint8x16_t,
    m1: uint8x16_t,
    m2: uint8x16_t,
    m3: uint8x16_t,
) -> usize {
    // Branchless 64-byte stop-bit extraction: avoids up to 3 Apple Silicon NEON->GPR stalls and
    // 3 unpredictable length branches on 33..96-byte strings (e.g. `logs`, `twitter`).
    // SAFETY: Caller runs under `#[target_feature(enable = "neon")]`; `BIT_MASK` is static 16 B.
    unsafe {
        let bits = vld1q_u8(BIT_MASK.as_ptr());
        pack64_neon(m0, m1, m2, m3, bits).trailing_zeros() as usize
    }
}

use crate::kern::utf8::neon_impl::{kl_step_16, kl_validate_tail_64};

macro_rules! fold_eq4_neon {
    ($v0:expr, $v1:expr, $v2:expr, $v3:expr, $needle:expr, $bits:expr) => {{
        let vn = vdupq_n_u8($needle);
        fold64_neon(
            vceqq_u8($v0, vn),
            vceqq_u8($v1, vn),
            vceqq_u8($v2, vn),
            vceqq_u8($v3, vn),
            $bits,
        )
    }};
}

macro_rules! cls16_neon {
    ($v:expr, $lo:expr, $hi:expr, $m0f:expr) => {
        vandq_u8(
            vqtbl1q_u8($lo, vandq_u8($v, $m0f)),
            vqtbl1q_u8($hi, vshrq_n_u8::<4>($v)),
        )
    };
}

macro_rules! fold_tst4_neon {
    ($c0:expr, $c1:expr, $c2:expr, $c3:expr, $mask:expr, $bits:expr) => {
        fold64_neon(
            vtstq_u8($c0, $mask),
            vtstq_u8($c1, $mask),
            vtstq_u8($c2, $mask),
            vtstq_u8($c3, $mask),
            $bits,
        )
    };
}

impl JsonKernel for Arm64Neon {
    #[cfg_attr(target_feature = "neon", inline(always))]
    #[cfg_attr(not(target_feature = "neon"), inline, target_feature(enable = "neon"))]
    unsafe fn scan_string_16(p: *const u8) -> usize {
        // SAFETY: Caller guarantees 16 readable bytes at `p`.
        unsafe { scan_string_16_swar(p) }
    }

    #[cfg_attr(target_feature = "neon", inline(always))]
    #[cfg_attr(not(target_feature = "neon"), inline, target_feature(enable = "neon"))]
    unsafe fn scan_non_ws_16(p: *const u8) -> usize {
        // SAFETY: Caller guarantees 16 readable bytes at `p` and NEON support.
        unsafe {
            let v = vld1q_u8(p);
            let w3 = or3_disjoint(
                vceqq_u8(v, vdupq_n_u8(b' ')),
                vceqq_u8(v, vdupq_n_u8(b'\n')),
                vceqq_u8(v, vdupq_n_u8(b'\r')),
            );
            let w = vorrq_u8(w3, vceqq_u8(v, vdupq_n_u8(b'\t')));
            first_nonzero_16(vmvnq_u8(w))
        }
    }

    #[cfg_attr(target_feature = "neon", inline(always))]
    #[cfg_attr(not(target_feature = "neon"), inline, target_feature(enable = "neon"))]
    unsafe fn all_eq_byte_prefix(p: *const u8, k: usize, b: u8) -> bool {
        // SAFETY: Caller guarantees `k < 32` and 32 readable bytes at `p`.
        // Pure-GPR overlapping loads avoid Apple Silicon NEON->GPR cross-domain stalls on
        // pretty-printed 2-16 space indents.
        unsafe {
            let dup = u64::from(b).wrapping_mul(0x0101_0101_0101_0101);
            if k <= 8 {
                if k == 0 {
                    return true;
                }
                let shift = (8 - k) << 3;
                return ((u64::from_le(p.cast::<u64>().read_unaligned()) ^ dup) << shift) == 0;
            }
            if k <= 16 {
                let d0 = u64::from_le(p.cast::<u64>().read_unaligned()) ^ dup;
                let d1 = u64::from_le(p.add(k - 8).cast::<u64>().read_unaligned()) ^ dup;
                return (d0 | d1) == 0;
            }
            let d0 = u64::from_le(p.cast::<u64>().read_unaligned()) ^ dup;
            let d1 = u64::from_le(p.add(8).cast::<u64>().read_unaligned()) ^ dup;
            let d2 = u64::from_le(p.add(k - 16).cast::<u64>().read_unaligned()) ^ dup;
            let d3 = u64::from_le(p.add(k - 8).cast::<u64>().read_unaligned()) ^ dup;
            ((d0 | d1) | (d2 | d3)) == 0
        }
    }

    #[cfg_attr(target_feature = "neon", inline(always))]
    #[cfg_attr(not(target_feature = "neon"), inline, target_feature(enable = "neon"))]
    unsafe fn scan_number_block_masks(p: *const u8) -> [u64; 7] {
        // SAFETY: Caller guarantees 64 readable bytes at `p`; `BIT_MASK` is static 16 B.
        unsafe {
            let v0 = vld1q_u8(p);
            let v1 = vld1q_u8(p.add(16));
            let v2 = vld1q_u8(p.add(32));
            let v3 = vld1q_u8(p.add(48));
            let bits = vld1q_u8(BIT_MASK.as_ptr());

            let v0_c = vdupq_n_u8(b'0');
            let v10 = vdupq_n_u8(10);
            let f_dg = fold64_neon(
                vcltq_u8(vsubq_u8(v0, v0_c), v10),
                vcltq_u8(vsubq_u8(v1, v0_c), v10),
                vcltq_u8(vsubq_u8(v2, v0_c), v10),
                vcltq_u8(vsubq_u8(v3, v0_c), v10),
                bits,
            );
            let (dg, mi) = pack2_neon(f_dg, fold_eq4_neon!(v0, v1, v2, v3, b'-', bits));
            let (dot, comma) = pack2_neon(
                fold_eq4_neon!(v0, v1, v2, v3, b'.', bits),
                fold_eq4_neon!(v0, v1, v2, v3, b',', bits),
            );
            let (open, close) = pack2_neon(
                fold_eq4_neon!(v0, v1, v2, v3, b'[', bits),
                fold_eq4_neon!(v0, v1, v2, v3, b']', bits),
            );
            let zero = pack64_neon(
                vceqq_u8(v0, v0_c),
                vceqq_u8(v1, v0_c),
                vceqq_u8(v2, v0_c),
                vceqq_u8(v3, v0_c),
                bits,
            );
            [dg, mi, dot, comma, open, close, zero]
        }
    }

    #[cfg_attr(target_feature = "neon", inline(always))]
    #[cfg_attr(not(target_feature = "neon"), inline, target_feature(enable = "neon"))]
    unsafe fn scan_escaped_string_64(p: *const u8, end: *const u8) -> ScanEscaped64 {
        // SAFETY: Static 16-byte tables; loop bounds every 64-byte load against `end`.
        unsafe {
            let bits = vld1q_u8(BIT_MASK.as_ptr());
            let lut_lo = vld1q_u8(ESC_LUT_LO.as_ptr());
            let lut_hi = vld1q_u8(ESC_LUT_HI.as_ptr());
            let mask_0f = vdupq_n_u8(0x0F);
            let vq = vdupq_n_u8(b'"');
            let vbs = vdupq_n_u8(b'\\');
            let v20 = vdupq_n_s8(0x20);
            let v_let_u = vdupq_n_u8(ESC_LETTER | ESC_U);
            let v_u = vdupq_n_u8(ESC_U);
            let v_hex = vdupq_n_u8(ESC_HEX);
            let v_d = vdupq_n_u8(ESC_D);
            let v_or20 = vdupq_n_u8(0x20);
            let v_8 = vdupq_n_u8(b'8');
            let v_c = vdupq_n_u8(b'c');
            let v_0 = vdupq_n_u8(b'0');

            let mut st = EscapedState::new(p);

            while end.offset_from(st.p) >= 64 {
                let v0 = vld1q_u8(st.p);
                let v1 = vld1q_u8(st.p.add(16));
                let v2 = vld1q_u8(st.p.add(32));
                let v3 = vld1q_u8(st.p.add(48));

                let (quotes, slash) = pack2_neon(
                    fold_eq4_neon!(v0, v1, v2, v3, b'"', bits),
                    fold_eq4_neon!(v0, v1, v2, v3, b'\\', bits),
                );
                let ctl = pack64_neon(
                    vcltq_s8(vreinterpretq_s8_u8(v0), v20),
                    vcltq_s8(vreinterpretq_s8_u8(v1), v20),
                    vcltq_s8(vreinterpretq_s8_u8(v2), v20),
                    vcltq_s8(vreinterpretq_s8_u8(v3), v20),
                    bits,
                );

                if (quotes | slash | ctl | st.odd) == 0 {
                    let p_fast = skip_clean_ascii_64_neon(st.p.add(64), end, vq, vbs, v20);
                    st.p = p_fast;
                    st.safe_p = p_fast;
                    st.safe_non_ascii = st.has_non_ascii;
                    continue;
                }

                let mut next_odd = st.odd;
                let escaped = escaped_mask(slash, &mut next_odd);

                let c0 = cls16_neon!(v0, lut_lo, lut_hi, mask_0f);
                let c1 = cls16_neon!(v1, lut_lo, lut_hi, mask_0f);
                let c2 = cls16_neon!(v2, lut_lo, lut_hi, mask_0f);
                let c3 = cls16_neon!(v3, lut_lo, lut_hi, mask_0f);

                let (letter, u_raw) = pack2_neon(
                    fold_tst4_neon!(c0, c1, c2, c3, v_let_u, bits),
                    fold_tst4_neon!(c0, c1, c2, c3, v_u, bits),
                );

                let u = u_raw & escaped;
                let mut esc_bad = escaped & !letter;
                let mut digits = 0u64;
                let mut non_ascii_u = 0u64;
                let mut high = 0u64;

                if u != 0 {
                    let (hex, d) = pack2_neon(
                        fold_tst4_neon!(c0, c1, c2, c3, v_hex, bits),
                        fold_tst4_neon!(c0, c1, c2, c3, v_d, bits),
                    );
                    digits = (u << 1) | (u << 2) | (u << 3) | (u << 4);
                    esc_bad |= (digits & !hex) | ((u >> 60) << 60);
                    let b0 = vorrq_u8(v0, v_or20);
                    let b1 = vorrq_u8(v1, v_or20);
                    let b2 = vorrq_u8(v2, v_or20);
                    let b3 = vorrq_u8(v3, v_or20);
                    let (lt8, ltc) = pack2_neon(
                        fold64_neon(
                            vcltq_u8(b0, v_8),
                            vcltq_u8(b1, v_8),
                            vcltq_u8(b2, v_8),
                            vcltq_u8(b3, v_8),
                            bits,
                        ),
                        fold64_neon(
                            vcltq_u8(b0, v_c),
                            vcltq_u8(b1, v_c),
                            vcltq_u8(b2, v_c),
                            vcltq_u8(b3, v_c),
                            bits,
                        ),
                    );
                    let zero_m = pack64_neon(
                        vceqq_u8(v0, v_0),
                        vceqq_u8(v1, v_0),
                        vceqq_u8(v2, v_0),
                        vceqq_u8(v3, v_0),
                        bits,
                    );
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

    #[cfg_attr(target_feature = "neon", inline(always))]
    #[cfg_attr(not(target_feature = "neon"), inline, target_feature(enable = "neon"))]
    unsafe fn scan_ascii_string_64_loop(mut p: *const u8, end: *const u8) -> *const u8 {
        // Check one 64 B block first so 33..96 B strings (`logs`, `twitter`) never waste a second
        // 64 B scan, then run a 2x-unrolled 128 B/iter loop for long strings (`longtext`).
        // SAFETY: Loops check remaining distance >= 64 / >= 128 before loads and NEON is enabled.
        unsafe {
            let vq = vdupq_n_u8(b'"');
            let vbs = vdupq_n_u8(b'\\');
            let v20 = vdupq_n_s8(0x20);
            if end.offset_from(p) >= 64 {
                let s0 = ascii_stop_16_neon(vld1q_u8(p), vq, vbs, v20);
                let s1 = ascii_stop_16_neon(vld1q_u8(p.add(16)), vq, vbs, v20);
                let s2 = ascii_stop_16_neon(vld1q_u8(p.add(32)), vq, vbs, v20);
                let s3 = ascii_stop_16_neon(vld1q_u8(p.add(48)), vq, vbs, v20);
                let any = vorrq_u8(vorrq_u8(s0, s1), vorrq_u8(s2, s3));
                // Every lane is 0x00 or 0xFF, so `addp.2d` == 0 iff all 16 lanes are 0.
                if vpaddd_u64(vreinterpretq_u64_u8(any)) != 0 {
                    return p.add(first_nonzero_64(s0, s1, s2, s3));
                }
                p = p.add(64);
            }
            while end.offset_from(p) >= 128 {
                let s0 = ascii_stop_16_neon(vld1q_u8(p), vq, vbs, v20);
                let s1 = ascii_stop_16_neon(vld1q_u8(p.add(16)), vq, vbs, v20);
                let s2 = ascii_stop_16_neon(vld1q_u8(p.add(32)), vq, vbs, v20);
                let s3 = ascii_stop_16_neon(vld1q_u8(p.add(48)), vq, vbs, v20);
                let any_a = vorrq_u8(vorrq_u8(s0, s1), vorrq_u8(s2, s3));
                let s4 = ascii_stop_16_neon(vld1q_u8(p.add(64)), vq, vbs, v20);
                let s5 = ascii_stop_16_neon(vld1q_u8(p.add(80)), vq, vbs, v20);
                let s6 = ascii_stop_16_neon(vld1q_u8(p.add(96)), vq, vbs, v20);
                let s7 = ascii_stop_16_neon(vld1q_u8(p.add(112)), vq, vbs, v20);
                let any_b = vorrq_u8(vorrq_u8(s4, s5), vorrq_u8(s6, s7));
                let any = vorrq_u8(any_a, any_b);
                if vpaddd_u64(vreinterpretq_u64_u8(any)) != 0 {
                    if vpaddd_u64(vreinterpretq_u64_u8(any_a)) != 0 {
                        return p.add(first_nonzero_64(s0, s1, s2, s3));
                    }
                    return p.add(64 + first_nonzero_64(s4, s5, s6, s7));
                }
                p = p.add(128);
            }
            while end.offset_from(p) >= 64 {
                let s0 = ascii_stop_16_neon(vld1q_u8(p), vq, vbs, v20);
                let s1 = ascii_stop_16_neon(vld1q_u8(p.add(16)), vq, vbs, v20);
                let s2 = ascii_stop_16_neon(vld1q_u8(p.add(32)), vq, vbs, v20);
                let s3 = ascii_stop_16_neon(vld1q_u8(p.add(48)), vq, vbs, v20);
                let any = vorrq_u8(vorrq_u8(s0, s1), vorrq_u8(s2, s3));
                if vpaddd_u64(vreinterpretq_u64_u8(any)) != 0 {
                    return p.add(first_nonzero_64(s0, s1, s2, s3));
                }
                p = p.add(64);
            }
        }
        p
    }

    #[cfg_attr(target_feature = "neon", inline(always))]
    #[cfg_attr(not(target_feature = "neon"), inline, target_feature(enable = "neon"))]
    unsafe fn scan_utf8_string_loop(mut p: *const u8, end: *const u8, try_short: bool) -> Utf8Scan {
        let orig_p = p;
        // SAFETY: Static 16-byte LUTs and NEON support verified by caller.
        let (bh, bl, oh, lim, vq, vbs, v20, zero) = unsafe {
            (
                vld1q_u8(KL_BEFORE_HIGH.as_ptr()),
                vld1q_u8(KL_BEFORE_LOW.as_ptr()),
                vld1q_u8(KL_OWN_HIGH.as_ptr()),
                vld1q_u8(KL_OPEN_LIMIT.as_ptr()),
                vdupq_n_u8(b'"'),
                vdupq_n_u8(b'\\'),
                vdupq_n_u8(0x20),
                vdupq_n_u8(0),
            )
        };

        // Register-masked 16/32 B short-UTF-8 fast path: zero stack copy and zero store-forwarding
        // stall for short non-ASCII strings (skipped on long-string continuation after escapes).
        // SAFETY: Checks `end.offset_from(p) >= 16` / `>= 32` before loading.
        unsafe {
            if try_short && end.offset_from(p) >= 16 {
                let v0 = vld1q_u8(p);
                let s0 = utf8_stop_16_neon(v0, vq, vbs, v20);
                let k0 = first_nonzero_16(s0);
                if k0 < 16 {
                    if k0 == 0 {
                        return Utf8Scan::Stop {
                            ptr: p,
                            saw_non_ascii: false,
                        };
                    }
                    // Lanes `0..k0` keep `v0`; lanes `k0..16` (including lane 15) are zeroed, so
                    // one `kl_step_16` catches any truncated UTF-8 sequence ending at `k0 - 1`.
                    let w0 = vandq_u8(v0, vld1q_u8(LEAD_MASK.as_ptr().add(32 - k0)));
                    let (e0, _) = kl_step_16(zero, zero, w0, bh, bl, oh);
                    if vmaxvq_u8(e0) != 0 {
                        return scan_utf8_string_loop_scalar(orig_p, end);
                    }
                    return Utf8Scan::Stop {
                        ptr: p.add(k0),
                        saw_non_ascii: vmaxvq_u8(w0) >= 0x80,
                    };
                }
                if end.offset_from(p) >= 32 {
                    let v1 = vld1q_u8(p.add(16));
                    let s1 = utf8_stop_16_neon(v1, vq, vbs, v20);
                    let k1 = first_nonzero_16(s1);
                    if k1 < 16 {
                        let w1 = vandq_u8(v1, vld1q_u8(LEAD_MASK.as_ptr().add(32 - k1)));
                        let (e0, l0) = kl_step_16(zero, zero, v0, bh, bl, oh);
                        let (e1, _) = kl_step_16(v0, l0, w1, bh, bl, oh);
                        if vmaxvq_u8(vorrq_u8(e0, e1)) != 0 {
                            return scan_utf8_string_loop_scalar(orig_p, end);
                        }
                        return Utf8Scan::Stop {
                            ptr: p.add(16 + k1),
                            saw_non_ascii: vmaxvq_u8(vorrq_u8(v0, w1)) >= 0x80,
                        };
                    }
                }
            }
        }

        let mut pr = zero;
        let mut pl = zero;
        let mut err = zero;
        let mut high = false;
        let mut saw_non_ascii = false;

        // SAFETY: Checks `end.offset_from(p) >= 64` so `end64 = end.sub(64)` is in-bounds and
        // `p <= end64` guarantees 64 readable bytes on every iteration.
        unsafe {
            if end.offset_from(p) >= 64 {
                let end64 = end.sub(64);
                while p <= end64 {
                    let v0 = vld1q_u8(p);
                    let v1 = vld1q_u8(p.add(16));
                    let v2 = vld1q_u8(p.add(32));
                    let v3 = vld1q_u8(p.add(48));

                    let s0 = utf8_stop_16_neon(v0, vq, vbs, v20);
                    let s1 = utf8_stop_16_neon(v1, vq, vbs, v20);
                    let s2 = utf8_stop_16_neon(v2, vq, vbs, v20);
                    let s3 = utf8_stop_16_neon(v3, vq, vbs, v20);
                    let any_stop = vorrq_u8(vorrq_u8(s0, s1), vorrq_u8(s2, s3));
                    let v_or = vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3));
                    let mm = vreinterpretq_u64_u8(vpmaxq_u8(any_stop, v_or));
                    let has_stop = vgetq_lane_u64::<0>(mm) != 0;
                    let is_ascii = (vgetq_lane_u64::<1>(mm) & 0x8080_8080_8080_8080) == 0;

                    if has_stop {
                        let stop = first_nonzero_64(s0, s1, s2, s3);
                        if !is_ascii {
                            let (tail_err, has_hi) =
                                kl_validate_tail_64(p, stop + 1, pr, pl, bh, bl, oh, lim, false);
                            saw_non_ascii |= has_hi;
                            err = vorrq_u8(err, tail_err);
                        } else if high {
                            err = vorrq_u8(err, vqsubq_u8(pr, lim));
                        }
                        if vmaxvq_u8(err) != 0 {
                            return scan_utf8_string_loop_scalar(orig_p, end);
                        }
                        return Utf8Scan::Stop {
                            ptr: p.add(stop),
                            saw_non_ascii,
                        };
                    }

                    if is_ascii {
                        if high {
                            err = vorrq_u8(err, vqsubq_u8(pr, lim));
                            pr = zero;
                            pl = zero;
                            high = false;
                        }
                    } else {
                        saw_non_ascii = true;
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

            let stop = find_utf8_tail_stop(p, end, &mut saw_non_ascii);
            if stop > 0 || high {
                let (tail_err, _) = kl_validate_tail_64(p, stop, pr, pl, bh, bl, oh, lim, true);
                err = vorrq_u8(err, tail_err);
            }
            if vmaxvq_u8(err) != 0 {
                return scan_utf8_string_loop_scalar(orig_p, end);
            }
            Utf8Scan::Stop {
                ptr: p.add(stop),
                saw_non_ascii,
            }
        }
    }

    #[cfg_attr(target_feature = "neon", inline(always))]
    #[cfg_attr(not(target_feature = "neon"), inline, target_feature(enable = "neon"))]
    unsafe fn eq_bytes_up_to_64(a: *const u8, b: *const u8, n: usize) -> bool {
        // SAFETY: Caller guarantees `3 <= n <= 64` and 64 readable bytes at `a` and `b`.
        // Pure-GPR overlapping loads for `3..=32` avoid both `LEAD_MASK` loads and Apple Silicon
        // NEON->GPR cross-domain stalls on gap matches; `33..=64` uses 4x16 B overlapping NEON.
        unsafe {
            if n <= 16 {
                return eq_bytes_up_to_16_gpr(a, b, n);
            }
            if n <= 32 {
                let d0 = a.cast::<u64>().read_unaligned() ^ b.cast::<u64>().read_unaligned();
                let d1 = a.add(8).cast::<u64>().read_unaligned()
                    ^ b.add(8).cast::<u64>().read_unaligned();
                let d2 = a.add(n - 16).cast::<u64>().read_unaligned()
                    ^ b.add(n - 16).cast::<u64>().read_unaligned();
                let d3 = a.add(n - 8).cast::<u64>().read_unaligned()
                    ^ b.add(n - 8).cast::<u64>().read_unaligned();
                return ((d0 | d1) | (d2 | d3)) == 0;
            }
            let d0 = veorq_u8(vld1q_u8(a), vld1q_u8(b));
            let d1 = veorq_u8(vld1q_u8(a.add(16)), vld1q_u8(b.add(16)));
            let d2 = veorq_u8(vld1q_u8(a.add(n - 32)), vld1q_u8(b.add(n - 32)));
            let d3 = veorq_u8(vld1q_u8(a.add(n - 16)), vld1q_u8(b.add(n - 16)));
            let diff = vorrq_u8(vorrq_u8(d0, d1), vorrq_u8(d2, d3));
            vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpmaxq_u8(diff, diff))) == 0
        }
    }

    // Unaligned 64 B NEON `vpmaxq_u8` override: avoids `memchr`'s 16 B alignment prologue
    // and branch mispredictions on short NDJSON lines on Apple Silicon.
    #[cfg_attr(target_feature = "neon", inline(always))]
    #[cfg_attr(not(target_feature = "neon"), inline, target_feature(enable = "neon"))]
    unsafe fn memchr_delim(src: &[u8], delim: u8) -> Option<usize> {
        let len = src.len();
        let base = src.as_ptr();
        let mut p = base;
        // SAFETY: `end` is one past `src`; loops check remaining distance before every 64 B / 16 B load.
        unsafe {
            let end = base.add(len);
            let vd = vdupq_n_u8(delim);
            while end.offset_from(p) >= 64 {
                let m0 = vceqq_u8(vld1q_u8(p), vd);
                let m1 = vceqq_u8(vld1q_u8(p.add(16)), vd);
                let m2 = vceqq_u8(vld1q_u8(p.add(32)), vd);
                let m3 = vceqq_u8(vld1q_u8(p.add(48)), vd);
                let any = vorrq_u8(vorrq_u8(m0, m1), vorrq_u8(m2, m3));
                if vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpmaxq_u8(any, any))) != 0 {
                    return Some(p.offset_from(base) as usize + first_nonzero_64(m0, m1, m2, m3));
                }
                p = p.add(64);
            }
            while end.offset_from(p) >= 16 {
                let m = vceqq_u8(vld1q_u8(p), vd);
                if vmaxvq_u8(m) != 0 {
                    return Some(p.offset_from(base) as usize + first_nonzero_16(m));
                }
                p = p.add(16);
            }
            let off = p.offset_from(base) as usize;
            memchr::memchr(delim, &src[off..]).map(|rel| off + rel)
        }
    }

    #[cfg_attr(target_feature = "neon", inline)]
    #[cfg_attr(not(target_feature = "neon"), inline, target_feature(enable = "neon"))]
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

        #[inline(always)]
        fn prefix_xor(x: u64) -> u64 {
            #[cfg(all(target_feature = "aes", not(miri)))]
            {
                // SAFETY: `+aes` (PMULL) is compile-time enabled in this `cfg` branch.
                unsafe { vmull_p64(x, !0u64) as u64 }
            }
            #[cfg(not(all(target_feature = "aes", not(miri))))]
            {
                prefix_xor_portable(x)
            }
        }

        // SAFETY: All static LUTs are 16 bytes; all loads are bounds-checked against `chunk_end`.
        unsafe {
            let bits = vld1q_u8(BIT_MASK.as_ptr());
            let lo_lut = vld1q_u8(PAR_CLS_LO_LUT.as_ptr());
            let hi_lut = vld1q_u8(PAR_CLS_HI_LUT.as_ptr());
            let bh = vld1q_u8(KL_BEFORE_HIGH.as_ptr());
            let bl = vld1q_u8(KL_BEFORE_LOW.as_ptr());
            let oh = vld1q_u8(KL_OWN_HIGH.as_ptr());
            let mask_0f = vdupq_n_u8(0x0F);
            let v20_s = vdupq_n_s8(0x20);
            let v_op = vdupq_n_u8(0x04);
            let v_st_other = vdupq_n_u8(0x38);
            let v_st_all = vdupq_n_u8(0x3C);
            let v_ws = vdupq_n_u8(0x03);
            let v_qt = vdupq_n_u8(0x40);
            let v_bs = vdupq_n_u8(0x80);

            let mut kl_prev = vdupq_n_u8(0);
            let mut kl_prev_lead = vdupq_n_u8(0);
            let mut prev_has_hi = false;
            if let Some(pre) = fill_prechunk_utf8_tail::<16>(src, chunk_start, doc_start) {
                prev_has_hi = true;
                kl_prev = vld1q_u8(pre.as_ptr());
                let p1 = vextq_u8::<15>(vdupq_n_u8(0), kl_prev);
                kl_prev_lead = vorrq_u8(
                    vqsubq_u8(kl_prev, vdupq_n_u8(0xE0 - 0x80)),
                    vqsubq_u8(p1, vdupq_n_u8(0xF0 - 0x80)),
                );
            }
            let mut kl_err_acc = vdupq_n_u8(0);
            let mut prev_odd_end = init_esc_in;
            // Dual-candidate NEON state (`[cand0 (str_in=0), cand1 (str_in=1)]`).
            let mut prev_in_str_v = vcombine_u64(vdup_n_u64(0), vdup_n_u64(!0u64));
            let mut prev_in_scalar_v = vdupq_n_u64(0);
            let mut all_scalar_and = vdup_n_u64(!0u64);
            let mut node_cnt_u8 = vdupq_n_u8(0);
            let mut node_cnt_u16 = vdupq_n_u16(0);
            let mut node_cnt_u32 = vdupq_n_u32(0);
            let mut first_q_blk = u32::MAX;
            let mut first_q_mask = 0u64;
            let mut last_q_blk = u32::MAX;
            let mut last_q_mask = 0u64;
            let mut starts_scalar_0 = false;
            let mut any_bs_or_ctrl = false;
            let mut cur_bs_word = 0u64;
            #[cfg(all(target_feature = "aes", not(miri)))]
            let all_ones_v = vdupq_n_u64(!0u64);

            let base_ptr = src.as_ptr().add(chunk_start);
            let full_blocks = chunk_len / 64;
            let mut pad_buf = [b' '; 64];

            for b_idx in 0..num_blocks {
                let (blk_ptr, valid_len, is_partial) =
                    load_par_block_ptr(base_ptr, chunk_len, full_blocks, b_idx, &mut pad_buf);

                let v0 = vld1q_u8(blk_ptr);
                let v1 = vld1q_u8(blk_ptr.add(16));
                let v2 = vld1q_u8(blk_ptr.add(32));
                let v3 = vld1q_u8(blk_ptr.add(48));

                let c0 = cls16_neon!(v0, lo_lut, hi_lut, mask_0f);
                let c1 = cls16_neon!(v1, lo_lut, hi_lut, mask_0f);
                let c2 = cls16_neon!(v2, lo_lut, hi_lut, mask_0f);
                let c3 = cls16_neon!(v3, lo_lut, hi_lut, mask_0f);

                let bs_qt = vreinterpretq_u64_u8(vpaddq_u8(
                    fold_tst4_neon!(c0, c1, c2, c3, v_bs, bits),
                    fold_tst4_neon!(c0, c1, c2, c3, v_qt, bits),
                ));
                let bs = vgetq_lane_u64::<0>(bs_qt);
                let qt = vgetq_lane_u64::<1>(bs_qt);

                // Signed `< 0x20` captures both `< 0x20` controls and `>= 0x80` high bytes;
                // keep `op`, `struct_all`, `ws`, and `struct_or_ws` inside NEON to avoid GPR bounces.
                let f_ctl_hi = fold64_neon(
                    vcltq_s8(vreinterpretq_s8_u8(v0), v20_s),
                    vcltq_s8(vreinterpretq_s8_u8(v1), v20_s),
                    vcltq_s8(vreinterpretq_s8_u8(v2), v20_s),
                    vcltq_s8(vreinterpretq_s8_u8(v3), v20_s),
                    bits,
                );
                let (op_v, st_all_v, ws_v, ws, ctl_or_hi) = if BUILD {
                    let op_sto = vreinterpretq_u64_u8(vpaddq_u8(
                        fold_tst4_neon!(c0, c1, c2, c3, v_op, bits),
                        fold_tst4_neon!(c0, c1, c2, c3, v_st_other, bits),
                    ));
                    let ws_ctl = vreinterpretq_u64_u8(vpaddq_u8(
                        fold_tst4_neon!(c0, c1, c2, c3, v_ws, bits),
                        f_ctl_hi,
                    ));
                    let op_v = vdupq_laneq_u64::<0>(op_sto);
                    let st_all_v = vorrq_u64(op_v, vdupq_laneq_u64::<1>(op_sto));
                    (
                        op_v,
                        st_all_v,
                        vdupq_laneq_u64::<0>(ws_ctl),
                        vgetq_lane_u64::<0>(ws_ctl),
                        vgetq_lane_u64::<1>(ws_ctl),
                    )
                } else {
                    let st_ws = vreinterpretq_u64_u8(vpaddq_u8(
                        fold_tst4_neon!(c0, c1, c2, c3, v_st_all, bits),
                        fold_tst4_neon!(c0, c1, c2, c3, v_ws, bits),
                    ));
                    let s3 = vpadd_u8(vget_low_u8(f_ctl_hi), vget_high_u8(f_ctl_hi));
                    let ctl_or_hi = vget_lane_u64::<0>(vreinterpret_u64_u8(s3));
                    (
                        vdupq_n_u64(0),
                        vdupq_laneq_u64::<0>(st_ws),
                        vdupq_laneq_u64::<1>(st_ws),
                        vgetq_lane_u64::<1>(st_ws),
                        ctl_or_hi,
                    )
                };
                let special = ctl_or_hi | bs;

                // Because `ws` (`\t\n\r `) contains zero `>= 0x80` bytes, `(ctl_or_hi & !ws) == 0`
                // guarantees all 64 bytes are ASCII — skipping `or_all` + `umaxv` on ASCII JSON.
                let has_hi = if (ctl_or_hi & !ws) != 0 {
                    let or_all = vorrq_u8(vorrq_u8(v0, v1), vorrq_u8(v2, v3));
                    vmaxvq_u8(or_all) >= 0x80
                } else {
                    false
                };
                if has_hi || prev_has_hi {
                    let (e0, l0) = kl_step_16(kl_prev, kl_prev_lead, v0, bh, bl, oh);
                    if has_hi {
                        let (e1, l1) = kl_step_16(v0, l0, v1, bh, bl, oh);
                        let (e2, l2) = kl_step_16(v1, l1, v2, bh, bl, oh);
                        let (e3, l3) = kl_step_16(v2, l2, v3, bh, bl, oh);
                        kl_err_acc =
                            vorrq_u8(kl_err_acc, vorrq_u8(vorrq_u8(e0, e1), vorrq_u8(e2, e3)));
                        kl_prev = v3;
                        kl_prev_lead = l3;
                        prev_has_hi = vmaxvq_u8(v3) >= 0x80;
                    } else {
                        kl_err_acc = vorrq_u8(kl_err_acc, e0);
                        kl_prev = vdupq_n_u8(0);
                        kl_prev_lead = vdupq_n_u8(0);
                        prev_has_hi = false;
                    }
                }

                let has_bs_ctrl = if special == 0 {
                    false
                } else if !has_hi || bs != 0 || (ctl_or_hi & ws) != 0 {
                    true
                } else {
                    let min_all = vminq_u8(vminq_u8(v0, v1), vminq_u8(v2, v3));
                    vminvq_u8(min_all) < 0x20
                };
                let bit_in_word = b_idx & 63;
                if has_bs_ctrl {
                    any_bs_or_ctrl = true;
                    cur_bs_word |= 1u64 << bit_in_word;
                }
                if bit_in_word == 63 {
                    *out_bs_ctrl_bits.get_unchecked_mut(b_idx >> 6) = cur_bs_word;
                    cur_bs_word = 0;
                }

                // On backslash-free blocks (`bs == 0 && prev_odd_end == 0`), keep `q_unesc` in
                // NEON and run fused in-SIMD `pmull2 + dup + eor + sshr` with zero GPR bounce
                // (skipping `pmull2` entirely when `qt == 0` so quote-free blocks have 0-cycle carry).
                let (q_v, m_str) = if (bs | prev_odd_end) == 0 {
                    if qt != 0 {
                        let blk_idx = b_idx as u32;
                        if first_q_blk == u32::MAX {
                            first_q_blk = blk_idx;
                            first_q_mask = qt;
                        }
                        last_q_blk = blk_idx;
                        last_q_mask = qt;
                        #[cfg(all(target_feature = "aes", not(miri)))]
                        let m_raw = {
                            let prod: uint64x2_t;
                            // SAFETY: `+aes` (PMULL2) is compile-time enabled in this `cfg` branch.
                            core::arch::asm!(
                                "pmull2 {out:v}.1q, {q:v}.2d, {ones:v}.2d",
                                out = lateout(vreg) prod,
                                q = in(vreg) bs_qt,
                                ones = in(vreg) all_ones_v,
                                options(pure, nomem, nostack, preserves_flags),
                            );
                            vdupq_laneq_u64::<0>(prod)
                        };
                        #[cfg(not(all(target_feature = "aes", not(miri))))]
                        let m_raw = vdupq_n_u64(prefix_xor(qt));
                        let m = veorq_u64(m_raw, prev_in_str_v);
                        prev_in_str_v =
                            vreinterpretq_u64_s64(vshrq_n_s64::<63>(vreinterpretq_s64_u64(m)));
                        (vdupq_laneq_u64::<1>(bs_qt), m)
                    } else {
                        (vdupq_n_u64(0), prev_in_str_v)
                    }
                } else {
                    let escaped = escaped_mask(bs, &mut prev_odd_end);
                    let qu = qt & !escaped;
                    if qu != 0 {
                        let blk_idx = b_idx as u32;
                        if first_q_blk == u32::MAX {
                            first_q_blk = blk_idx;
                            first_q_mask = qu;
                        }
                        last_q_blk = blk_idx;
                        last_q_mask = qu;
                        let m_raw = vdupq_n_u64(prefix_xor(qu));
                        let m = veorq_u64(m_raw, prev_in_str_v);
                        prev_in_str_v =
                            vreinterpretq_u64_s64(vshrq_n_s64::<63>(vreinterpretq_s64_u64(m)));
                        (vdupq_n_u64(qu), m)
                    } else {
                        (vdupq_n_u64(0), prev_in_str_v)
                    }
                };

                // Dual-candidate (`[str_in = 0, str_in = 1]`) token & node bitmasks in NEON.
                let struct_or_ws_v = vorrq_u64(st_all_v, ws_v);
                let open_quotes = vandq_u64(q_v, m_str);
                let outside =
                    vreinterpretq_u64_u8(vmvnq_u8(vreinterpretq_u8_u64(vorrq_u64(m_str, q_v))));
                let scalar_bytes = vbicq_u64(outside, struct_or_ws_v);
                let scalar_starts = vbicq_u64(
                    scalar_bytes,
                    vorrq_u64(vshlq_n_u64::<1>(scalar_bytes), prev_in_scalar_v),
                );
                prev_in_scalar_v = vshrq_n_u64::<63>(scalar_bytes);
                let tok01 = vreinterpretq_u64_u8(or3_disjoint(
                    vreinterpretq_u8_u64(open_quotes),
                    vreinterpretq_u8_u64(vandq_u64(st_all_v, outside)),
                    vreinterpretq_u8_u64(scalar_starts),
                ));

                if b_idx == 0 {
                    starts_scalar_0 = (vgetq_lane_u64::<0>(scalar_bytes) & 1) != 0;
                }
                if is_partial {
                    let inv_valid = if valid_len == 64 {
                        0u64
                    } else {
                        !((1u64 << valid_len) - 1)
                    };
                    all_scalar_and = vand_u64(
                        all_scalar_and,
                        vorr_u64(vget_low_u64(scalar_bytes), vdup_n_u64(inv_valid)),
                    );
                } else {
                    all_scalar_and = vand_u64(all_scalar_and, vget_low_u64(scalar_bytes));
                }

                if BUILD {
                    let nodes01 = vreinterpretq_u64_u8(or3_disjoint(
                        vreinterpretq_u8_u64(open_quotes),
                        vreinterpretq_u8_u64(vandq_u64(op_v, outside)),
                        vreinterpretq_u8_u64(scalar_starts),
                    ));
                    node_cnt_u8 = vaddq_u8(node_cnt_u8, vcntq_u8(vreinterpretq_u8_u64(nodes01)));
                    if (b_idx & 15) == 15 {
                        node_cnt_u16 = vpadalq_u8(node_cnt_u16, node_cnt_u8);
                        node_cnt_u8 = vdupq_n_u8(0);
                        if (b_idx & 255) == 255 {
                            node_cnt_u32 = vpadalq_u16(node_cnt_u32, node_cnt_u16);
                            node_cnt_u16 = vdupq_n_u16(0);
                        }
                    }
                }

                // Store 32-byte aligned `BlockMasks { q_unesc, tok0, tok1, special }` directly
                // from NEON registers without moving `tok0`/`tok1` through GPRs.
                let dst = out_masks
                    .get_unchecked_mut(b_idx)
                    .as_mut_ptr()
                    .cast::<u64>();
                vst1q_u64(dst, vcombine_u64(vget_low_u64(q_v), vget_low_u64(tok01)));
                vst1q_u64(
                    dst.add(2),
                    vcombine_u64(vget_high_u64(tok01), vdup_n_u64(special)),
                );
            }

            if is_last_chunk && prev_has_hi {
                let lim = vld1q_u8(KL_OPEN_LIMIT.as_ptr());
                kl_err_acc = vorrq_u8(kl_err_acc, vqsubq_u8(kl_prev, lim));
            }
            let (nodes_if_str0, nodes_if_str1) = if BUILD {
                node_cnt_u16 = vpadalq_u8(node_cnt_u16, node_cnt_u8);
                node_cnt_u32 = vpadalq_u16(node_cnt_u32, node_cnt_u16);
                (
                    vgetq_lane_u32::<0>(node_cnt_u32) + vgetq_lane_u32::<1>(node_cnt_u32),
                    vgetq_lane_u32::<2>(node_cnt_u32) + vgetq_lane_u32::<3>(node_cnt_u32),
                )
            } else {
                (0, 0)
            };
            ParChunkAcc::<BUILD>::finish_raw(
                src,
                chunk_start,
                chunk_end,
                num_blocks,
                vmaxvq_u8(kl_err_acc) != 0,
                out_bs_ctrl_bits,
                cur_bs_word,
                vgetq_lane_u64::<0>(prev_in_str_v),
                vgetq_lane_u64::<0>(prev_in_scalar_v),
                vgetq_lane_u64::<1>(prev_in_scalar_v),
                nodes_if_str0,
                nodes_if_str1,
                first_q_blk,
                first_q_mask,
                last_q_blk,
                last_q_mask,
                starts_scalar_0,
                chunk_len > 0 && vget_lane_u64::<0>(all_scalar_and) == !0u64,
                any_bs_or_ctrl,
            )
        }
    }
}
