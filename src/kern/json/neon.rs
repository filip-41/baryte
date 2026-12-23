use core::arch::aarch64::*;

use super::{
    ESC_D, ESC_HEX, ESC_LETTER, ESC_LUT_HI, ESC_LUT_LO, ESC_U, EscapedState, JsonKernel,
    KL_BEFORE_HIGH, KL_BEFORE_LOW, KL_OPEN_LIMIT, KL_OWN_HIGH, LEAD_MASK, ScanEscaped64, Utf8Scan,
    eq_bytes_up_to_16_gpr, escaped_mask, eval_u_escape_masks, find_utf8_tail_stop,
    finish_escaped_block, memchr_tail, scan_utf8_string_loop_scalar, string_stop_bytes_8,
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

#[inline]
#[target_feature(enable = "neon")]
unsafe fn ascii_stop_16_neon(
    v: uint8x16_t,
    vq: uint8x16_t,
    vbs: uint8x16_t,
    v20: int8x16_t,
) -> uint8x16_t {
    vorrq_u8(
        vorrq_u8(vceqq_u8(v, vq), vceqq_u8(v, vbs)),
        vcltq_s8(vreinterpretq_s8_u8(v), v20),
    )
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
            if vmaxvq_u8(vorrq_u8(vorrq_u8(s0, s1), vorrq_u8(s2, s3))) != 0 {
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
    // SAFETY: Caller runs under `#[target_feature(enable = "neon")]`.
    unsafe {
        if vmaxvq_u8(m0) != 0 {
            first_nonzero_16(m0)
        } else if vmaxvq_u8(m1) != 0 {
            16 + first_nonzero_16(m1)
        } else if vmaxvq_u8(m2) != 0 {
            32 + first_nonzero_16(m2)
        } else {
            48 + first_nonzero_16(m3)
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn kl_step_16(
    prev: uint8x16_t,
    prev_lead: uint8x16_t,
    v: uint8x16_t,
    bh: uint8x16_t,
    bl: uint8x16_t,
    oh: uint8x16_t,
) -> (uint8x16_t, uint8x16_t) {
    let p1 = vextq_u8::<15>(prev, v);
    let cur_lead = vorrq_u8(
        vqsubq_u8(v, vdupq_n_u8(0xE0 - 0x80)),
        vqsubq_u8(p1, vdupq_n_u8(0xF0 - 0x80)),
    );
    let must = vandq_u8(vextq_u8::<14>(prev_lead, cur_lead), vdupq_n_u8(0x80));
    let mask_0f = vdupq_n_u8(0x0F);
    let pairs = vandq_u8(
        vandq_u8(
            vqtbl1q_u8(bh, vshrq_n_u8::<4>(p1)),
            vqtbl1q_u8(bl, vandq_u8(p1, mask_0f)),
        ),
        vqtbl1q_u8(oh, vshrq_n_u8::<4>(v)),
    );
    (veorq_u8(must, pairs), cur_lead)
}

#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn kl_validate_tail_64(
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
            let w = vorrq_u8(
                vorrq_u8(
                    vceqq_u8(v, vdupq_n_u8(b' ')),
                    vceqq_u8(v, vdupq_n_u8(b'\n')),
                ),
                vorrq_u8(
                    vceqq_u8(v, vdupq_n_u8(b'\r')),
                    vceqq_u8(v, vdupq_n_u8(b'\t')),
                ),
            );
            first_nonzero_16(vmvnq_u8(w))
        }
    }

    #[cfg_attr(target_feature = "neon", inline(always))]
    #[cfg_attr(not(target_feature = "neon"), inline, target_feature(enable = "neon"))]
    unsafe fn all_eq_byte_prefix(p: *const u8, k: usize, b: u8) -> bool {
        // SAFETY: Caller guarantees `k < 32` and 32 readable bytes at `p`.
        unsafe {
            let v0 = vld1q_u8(p);
            let v1 = vld1q_u8(p.add(16));
            let mp = LEAD_MASK.as_ptr().add(32 - k);
            let m0 = vld1q_u8(mp);
            let m1 = vld1q_u8(mp.add(16));
            let vb = vdupq_n_u8(b);
            let diff = vorrq_u8(
                vandq_u8(veorq_u8(v0, vb), m0),
                vandq_u8(veorq_u8(v1, vb), m1),
            );
            vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpmaxq_u8(diff, diff))) == 0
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
                    st.p = st.p.add(64);
                    st.safe_p = st.p;
                    st.safe_non_ascii = st.has_non_ascii;
                    continue;
                }

                let mut next_odd = st.odd;
                let escaped = escaped_mask(slash, &mut next_odd);

                let c0 = vandq_u8(
                    vqtbl1q_u8(lut_lo, vandq_u8(v0, mask_0f)),
                    vqtbl1q_u8(lut_hi, vshrq_n_u8::<4>(v0)),
                );
                let c1 = vandq_u8(
                    vqtbl1q_u8(lut_lo, vandq_u8(v1, mask_0f)),
                    vqtbl1q_u8(lut_hi, vshrq_n_u8::<4>(v1)),
                );
                let c2 = vandq_u8(
                    vqtbl1q_u8(lut_lo, vandq_u8(v2, mask_0f)),
                    vqtbl1q_u8(lut_hi, vshrq_n_u8::<4>(v2)),
                );
                let c3 = vandq_u8(
                    vqtbl1q_u8(lut_lo, vandq_u8(v3, mask_0f)),
                    vqtbl1q_u8(lut_hi, vshrq_n_u8::<4>(v3)),
                );

                let (letter, u_raw) = pack2_neon(
                    fold_tst4_neon!(c0, c1, c2, c3, v_let_u, bits),
                    fold_tst4_neon!(c0, c1, c2, c3, v_u, bits),
                );
                let (hex, d) = pack2_neon(
                    fold_tst4_neon!(c0, c1, c2, c3, v_hex, bits),
                    fold_tst4_neon!(c0, c1, c2, c3, v_d, bits),
                );

                let u = u_raw & escaped;
                let digits = (u << 1) | (u << 2) | (u << 3) | (u << 4);
                let mut esc_bad = (escaped & !letter) | (digits & !hex) | ((u >> 60) << 60);
                let mut non_ascii_u = 0u64;
                let mut high = 0u64;

                if u != 0 {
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

                // After any completed block with no trailing odd backslash, skip runs of clean
                // 64 B ASCII blocks via `umaxv` with zero bitmask packing.
                if st.odd == 0 {
                    let p_fast = skip_clean_ascii_64_neon(st.p, end, vq, vbs, v20);
                    if p_fast != st.p {
                        st.p = p_fast;
                        st.safe_p = p_fast;
                        st.safe_non_ascii = st.has_non_ascii;
                    }
                }
            }

            st.fallback()
        }
    }

    #[cfg_attr(target_feature = "neon", inline(always))]
    #[cfg_attr(not(target_feature = "neon"), inline, target_feature(enable = "neon"))]
    unsafe fn scan_ascii_string_64_loop(mut p: *const u8, end: *const u8) -> *const u8 {
        // SAFETY: Loop checks `end.offset_from(p) >= 64` before loading 64 bytes and NEON is enabled.
        unsafe {
            let vq = vdupq_n_u8(b'"');
            let vbs = vdupq_n_u8(b'\\');
            let v20 = vdupq_n_s8(0x20);
            while end.offset_from(p) >= 64 {
                let s0 = ascii_stop_16_neon(vld1q_u8(p), vq, vbs, v20);
                let s1 = ascii_stop_16_neon(vld1q_u8(p.add(16)), vq, vbs, v20);
                let s2 = ascii_stop_16_neon(vld1q_u8(p.add(32)), vq, vbs, v20);
                let s3 = ascii_stop_16_neon(vld1q_u8(p.add(48)), vq, vbs, v20);
                if vmaxvq_u8(vorrq_u8(vorrq_u8(s0, s1), vorrq_u8(s2, s3))) != 0 {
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
                let s0 = vorrq_u8(
                    vorrq_u8(vceqq_u8(v0, vq), vceqq_u8(v0, vbs)),
                    vcltq_u8(v0, v20),
                );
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
                    let s1 = vorrq_u8(
                        vorrq_u8(vceqq_u8(v1, vq), vceqq_u8(v1, vbs)),
                        vcltq_u8(v1, v20),
                    );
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

                    let s0 = vorrq_u8(
                        vorrq_u8(vceqq_u8(v0, vq), vceqq_u8(v0, vbs)),
                        vcltq_u8(v0, v20),
                    );
                    let s1 = vorrq_u8(
                        vorrq_u8(vceqq_u8(v1, vq), vceqq_u8(v1, vbs)),
                        vcltq_u8(v1, v20),
                    );
                    let s2 = vorrq_u8(
                        vorrq_u8(vceqq_u8(v2, vq), vceqq_u8(v2, vbs)),
                        vcltq_u8(v2, v20),
                    );
                    let s3 = vorrq_u8(
                        vorrq_u8(vceqq_u8(v3, vq), vceqq_u8(v3, vbs)),
                        vcltq_u8(v3, v20),
                    );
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
            memchr_tail(src, p.offset_from(base) as usize, delim)
        }
    }
}
