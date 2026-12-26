//! Zero-dependency, `#![no_std]`, `#![forbid(unsafe_code)]` shortest-roundtrip IEEE-754 decimal
//! formatter combining Raffaello Giulietti's Schubfach algorithm with Xiang JunBo's `dec_exp + 1`
//! formulation (no `div10` on the critical path) and branchless SWAR 8-digit BCD conversion.
//!
//! Converts any finite `f64` or `f32` into its unique shortest round-trip decimal representation
//! (round-to-nearest ties-to-even) via a single 64x128 multiply and a compile-time generated
//! 618-entry `POW10_CACHE` (~9.9 KiB in `.rodata`).

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use super::write::{AsciiSink, put_pair};

const K_MIN: i32 = -293;
const K_MAX: i32 = 324;
const CACHE_LEN: usize = (K_MAX - K_MIN + 1) as usize;
const EXTRA_SHIFT: u32 = 6;
const BIASED_HALF: u64 = (1u64 << 63) + 6;
const THRESHOLD_F64: u64 = 1_000_000_000_000_000;
const ASCII_ZEROS: u64 = 0x3030_3030_3030_3030;
const DIV10K_SIG: u64 = (1u64 << 40) / 10_000 + 1;
const NEG10K: u64 = (1u64 << 32) - 10_000;
const DIV100_SIG: u64 = (1u64 << 19) / 100 + 1;
const NEG100: u64 = (1u64 << 16) - 100;
const DIV10_SIG: u64 = (1u64 << 10) / 10 + 1;
const NEG10: u64 = (1u64 << 8) - 10;

/// Compile-time exact 128-bit pow10 significand cache (`floor(10^k * 2^(127 - floor_log2_pow10(k)))`
/// for `k in -293..=324`). Every entry satisfies `2^63 <= hi < 2^64`.
static POW10_CACHE: [(u64, u64); CACHE_LEN] = build_pow10_cache();

/// Compile-time regular-case shift table mapping `f64` biased exponent (`0..2048`) to
/// `bin_exp + floor_log2_pow10(-dec_exp - 1) + 1 + EXTRA_SHIFT`.
static EXP_SHIFT_F64: [u8; 2048] = build_exp_shift_f64();

const fn build_pow10_cache() -> [(u64, u64); CACHE_LEN] {
    let mut table = [(0u64, 0u64); CACHE_LEN];
    // k = 0..=324: exact 5^k in 13 limbs (5^324 < 2^753 < 2^832).
    let (mut pos, mut hi_idx, mut k) = ([0u64; 13], 0usize, 0i32);
    pos[0] = 1;
    while k <= K_MAX {
        let (sh, w2) = (pos[hi_idx].leading_zeros(), pos[hi_idx]);
        let w1 = if hi_idx >= 1 { pos[hi_idx - 1] } else { 0 };
        let w0 = if hi_idx >= 2 { pos[hi_idx - 2] } else { 0 };
        table[(k - K_MIN) as usize] = if sh == 0 {
            (w2, w1)
        } else {
            (
                (w2 << sh) | (w1 >> (64 - sh)),
                (w1 << sh) | (w0 >> (64 - sh)),
            )
        };
        if k < K_MAX {
            let (mut carry, mut i) = (0u128, 0usize);
            while i < 13 {
                let prod = (pos[i] as u128) * 5 + carry;
                pos[i] = prod as u64;
                carry = prod >> 64;
                i += 1;
            }
            while hi_idx + 1 < 13 && pos[hi_idx + 1] != 0 {
                hi_idx += 1;
            }
        }
        k += 1;
    }
    // k = -1..-293: normalized floor(2^B / 5^m) in 16 limbs (1024 bits, MSB at bit 1023).
    let (mut neg, mut m) = ([0u64; 16], 1i32);
    neg[15] = 1u64 << 63;
    while m <= -K_MIN {
        let (mut rem, mut i) = (0u128, 16usize);
        while i > 0 {
            i -= 1;
            let cur = (rem << 64) | (neg[i] as u128);
            neg[i] = (cur / 5) as u64;
            rem = cur % 5;
        }
        let lz = neg[15].leading_zeros();
        let mut j = 15;
        while j > 0 {
            neg[j] = (neg[j] << lz) | (neg[j - 1] >> (64 - lz));
            j -= 1;
        }
        neg[0] <<= lz;
        table[(-m - K_MIN) as usize] = (neg[15], neg[14]);
        m += 1;
    }
    table
}

#[inline(always)]
const fn floor_log10_pow2(q: i32) -> i32 {
    (q * 315_653) >> 20
}
#[inline(always)]
const fn floor_log2_pow10(k: i32) -> i32 {
    (k * 1_741_647) >> 19
}

const fn build_exp_shift_f64() -> [u8; 2048] {
    let (mut tbl, mut raw_exp) = ([0u8; 2048], 0usize);
    while raw_exp < 2048 {
        let bin_exp = if raw_exp == 0 {
            -1074
        } else {
            (raw_exp as i32) - 1075
        };
        let dec_exp = floor_log10_pow2(bin_exp);
        tbl[raw_exp] = (bin_exp + floor_log2_pow10(-dec_exp - 1) + 1 + (EXTRA_SHIFT as i32)) as u8;
        raw_exp += 1;
    }
    tbl
}

#[inline(always)]
const fn umul192_hi128(g1: u64, g0: u64, y: u64) -> (u64, u64) {
    let p = (g1 as u128) * (y as u128);
    let p_lo = p as u64;
    let lo = p_lo.wrapping_add((((g0 as u128) * (y as u128)) >> 64) as u64);
    (((p >> 64) as u64) + ((lo < p_lo) as u64), lo)
}

#[inline(always)]
const fn umul128_add_hi64(x: u64, y: u64, c: u64) -> u64 {
    (((x as u128) * (y as u128) + (c as u128)) >> 64) as u64
}

/// Converts `0..100_000_000` into 8 packed BCD bytes (most-significant digit in bits `0..8`).
#[inline(always)]
const fn to_bcd8(abcdefgh: u64) -> u64 {
    let s1 = abcdefgh + NEG10K * ((abcdefgh * DIV10K_SIG) >> 40);
    let s2 = s1 + NEG100 * (((s1 * DIV100_SIG) >> 19) & 0x7F_0000_007F);
    (s2 + NEG10 * (((s2 * DIV10_SIG) >> 10) & 0x0F_000F_000F_000F)).swap_bytes()
}

/// Xiang JunBo `dec_exp + 1` scaling for regular rounding intervals (`[c - 1/2, c + 1/2] * 2^q`).
#[inline(always)]
fn scale_regular(bin_sig: u64, dec_exp: i32, shift: u32) -> (u64, u8, bool) {
    let (g1, g0) = POW10_CACHE[((-dec_exp - 1 - K_MIN) as usize).min(CACHE_LEN - 1)];
    let (p_hi, p_lo) = umul192_hi128(g1, g0, bin_sig << shift);
    let mut integral = p_hi >> EXTRA_SHIFT;
    let fractional = (p_hi << (64 - EXTRA_SHIFT)) | (p_lo >> EXTRA_SHIFT);
    let half_ulp = (g1 >> (EXTRA_SHIFT + 1 - shift)) + (1 - (bin_sig & 1));
    let round_up = fractional.wrapping_add(half_ulp) < fractional;
    let round_down = half_ulp > fractional;
    integral += u64::from(round_up);
    let mut digit = umul128_add_hi64(fractional, 10, BIASED_HALF) as u8;
    if fractional == (1u64 << 62) {
        digit = 2;
    }
    (integral, digit, !(round_up | round_down))
}

/// Xiang JunBo `dec_exp + 1` scaling for irregular power-of-2 boundaries (`[c - 1/4, c + 1/2]`).
#[inline(always)]
fn scale_irregular(bin_sig: u64, bin_exp: i32) -> (u64, u8, bool, i32) {
    let dec_exp = (bin_exp * 315_653 - 131_072) >> 20;
    let k = -dec_exp - 1;
    let shift = ((bin_exp + floor_log2_pow10(k) + 1 + (EXTRA_SHIFT as i32)) as u32) & 7;
    let (g1, g0) = POW10_CACHE[((k - K_MIN) as usize).min(CACHE_LEN - 1)];
    let (p_hi, p_lo) = umul192_hi128(g1, g0, bin_sig << shift);
    let mut integral = p_hi >> EXTRA_SHIFT;
    let fractional = (p_hi << (64 - EXTRA_SHIFT)) | (p_lo >> EXTRA_SHIFT);
    let half_ulp = g1 >> (EXTRA_SHIFT + 1 - shift);
    let round_up = half_ulp > u64::MAX - fractional;
    let round_down = (half_ulp >> 1) > fractional;
    integral += u64::from(round_up);
    let digit = (umul128_add_hi64(fractional, 10, (1u64 << 63) - 1) as u8).max(umul128_add_hi64(
        fractional.wrapping_sub(half_ulp >> 1),
        10,
        u64::MAX,
    ) as u8);
    (integral, digit, !(round_up | round_down), dec_exp)
}

/// Unpacks 15-or-16-digit `integral` + optional `last_digit` into left-aligned BCD `(d_hi, d_lo,
/// d16, num_digits, e10)`.
#[inline(always)]
fn unpack_f64_bcd(
    integral: u64,
    last_digit: u8,
    has_last: bool,
    dec_exp: i32,
) -> (u64, u64, u8, usize, i32) {
    let has_16 = integral >= THRESHOLD_F64;
    // ceil(2^90 / 10^8) = 0xABCC_7711_8461_CEFD (exact for all u64 < 10^16).
    let hi = ((u128::from(integral) * 0xABCC_7711_8461_CEFD) >> 90) as u64;
    let (hi_bcd, lo_bcd) = (to_bcd8(hi), to_bcd8(integral - hi * 100_000_000));
    let (d_hi, mut d_lo) = if has_16 {
        (hi_bcd, lo_bcd)
    } else {
        ((hi_bcd >> 8) | (lo_bcd << 56), lo_bcd >> 8)
    };
    let num_digits = if has_last {
        if !has_16 {
            d_lo |= u64::from(last_digit) << 56;
        }
        16 + usize::from(has_16)
    } else if d_lo != 0 {
        16 - (d_lo.leading_zeros() as usize >> 3)
    } else {
        8 - (d_hi.leading_zeros() as usize >> 3)
    };
    (
        d_hi,
        d_lo,
        b'0' + last_digit,
        num_digits,
        dec_exp + 15 + i32::from(has_16),
    )
}

#[inline(always)]
fn write_raw_17(a_hi: u64, a_lo: u64, d16: u8, buf: &mut [u8; 32], p: usize) {
    buf[p..p + 8].copy_from_slice(&a_hi.to_le_bytes());
    buf[p + 8..p + 16].copy_from_slice(&a_lo.to_le_bytes());
    buf[p + 16] = d16;
}

/// Inserts `'.'` into 1..=17 ASCII digits `(a_hi, a_lo, d16)` after `int_digits` (`1..=16`).
#[inline(always)]
fn write_dotted_17(a_hi: u64, a_lo: u64, d16: u8, int_digits: usize, buf: &mut [u8; 32], p: usize) {
    if int_digits < 8 {
        let sh = (int_digits as u32) * 8;
        let mask = (1u64 << sh) - 1;
        let w0 = (a_hi & mask) | (u64::from(b'.') << sh) | ((a_hi & !mask) << 8);
        write_raw_17(w0, (a_hi >> 56) | (a_lo << 8), (a_lo >> 56) as u8, buf, p);
        buf[p + 17] = d16;
    } else if int_digits == 8 {
        buf[p..p + 8].copy_from_slice(&a_hi.to_le_bytes());
        buf[p + 8] = b'.';
        buf[p + 9..p + 17].copy_from_slice(&a_lo.to_le_bytes());
        buf[p + 17] = d16;
    } else if int_digits < 16 {
        let sh = ((int_digits - 8) as u32) * 8;
        let mask = (1u64 << sh) - 1;
        let w1 = (a_lo & mask) | (u64::from(b'.') << sh) | ((a_lo & !mask) << 8);
        write_raw_17(a_hi, w1, (a_lo >> 56) as u8, buf, p);
        buf[p + 17] = d16;
    } else {
        write_raw_17(a_hi, a_lo, b'.', buf, p);
        buf[p + 17] = d16;
    }
}

/// Formats left-aligned BCD into `out` in canonical JSON/jq notation (fixed-point for
/// `1e-4 <= |v| < 1e21`, scientific with `e+`/`e-` outside) with zero `memcpy`.
#[inline(always)]
fn emit_json_bcd<S: AsciiSink>(
    neg: bool,
    d_hi: u64,
    d_lo: u64,
    d16: u8,
    num_digits: usize,
    e10: i32,
    out: &mut S,
) {
    let (a_hi, a_lo, mut buf, p) = (
        d_hi + ASCII_ZEROS,
        d_lo + ASCII_ZEROS,
        [0u8; 32],
        usize::from(neg),
    );
    buf[0] = b'-';
    let total_len = if (-4..21).contains(&e10) {
        if e10 >= 0 {
            let int_digits = (e10 + 1) as usize;
            if int_digits < num_digits {
                write_dotted_17(a_hi, a_lo, d16, int_digits, &mut buf, p);
                p + num_digits + 1
            } else {
                write_raw_17(a_hi, a_lo, d16, &mut buf, p);
                if int_digits > num_digits {
                    buf[p + num_digits..p + int_digits].fill(b'0');
                }
                p + int_digits
            }
        } else {
            let d = p + 2 + ((-1 - e10) as usize);
            buf[p] = b'0';
            buf[p + 1] = b'.';
            buf[p + 2..p + 5].fill(b'0');
            write_raw_17(a_hi, a_lo, d16, &mut buf, d);
            d + num_digits
        }
    } else {
        let ep = if num_digits > 1 {
            write_dotted_17(a_hi, a_lo, d16, 1, &mut buf, p);
            p + num_digits + 1
        } else {
            buf[p] = a_hi as u8;
            p + 1
        };
        buf[ep] = b'e';
        buf[ep + 1] = if e10 < 0 { b'-' } else { b'+' };
        let ae = e10.unsigned_abs();
        if ae < 10 {
            buf[ep + 2] = b'0' + (ae as u8);
            ep + 3
        } else if ae < 100 {
            put_pair(ae as usize, &mut buf, ep + 2);
            ep + 4
        } else {
            let h = ae / 100;
            buf[ep + 2] = b'0' + (h as u8);
            put_pair((ae - h * 100) as usize, &mut buf, ep + 3);
            ep + 5
        }
    };
    out.extend_short_32(&buf, total_len);
}

/// Emits left-aligned BCD in Rust `Display` format (always fixed-point) directly into `out`.
#[inline]
fn emit_display_bcd(
    neg: bool,
    d_hi: u64,
    d_lo: u64,
    d16: u8,
    num_digits: usize,
    e10: i32,
    out: &mut Vec<u8>,
) {
    let (a_hi, a_lo, mut buf, p) = (
        d_hi + ASCII_ZEROS,
        d_lo + ASCII_ZEROS,
        [0u8; 32],
        usize::from(neg),
    );
    buf[0] = b'-';
    if e10 >= 0 {
        let int_digits = (e10 + 1) as usize;
        if int_digits < num_digits {
            write_dotted_17(a_hi, a_lo, d16, int_digits, &mut buf, p);
            out.extend_short_32(&buf, p + num_digits + 1);
        } else {
            write_raw_17(a_hi, a_lo, d16, &mut buf, p);
            let trailing = int_digits - num_digits;
            if p + int_digits <= 32 {
                buf[p + num_digits..p + int_digits].fill(b'0');
                out.extend_short_32(&buf, p + int_digits);
            } else {
                out.reserve(p + int_digits);
                out.extend_from_slice(&buf[..p + num_digits]);
                out.resize(out.len() + trailing, b'0');
            }
        }
    } else {
        let zeros = (-1 - e10) as usize;
        if p + 2 + zeros + 17 <= 32 {
            let d = p + 2 + zeros;
            buf[p] = b'0';
            buf[p + 1] = b'.';
            buf[p + 2..d].fill(b'0');
            write_raw_17(a_hi, a_lo, d16, &mut buf, d);
            out.extend_short_32(&buf, d + num_digits);
        } else {
            write_raw_17(a_hi, a_lo, d16, &mut buf, 0);
            out.reserve(p + 2 + zeros + num_digits);
            if neg {
                out.push(b'-');
            }
            out.extend_from_slice(b"0.");
            out.resize(out.len() + zeros, b'0');
            out.extend_from_slice(&buf[..num_digits]);
        }
    }
}

/// Cold path for normal power-of-2 boundaries (`sig_bits == 0 && raw_exp > 1`) and subnormals.
#[cold]
#[inline(never)]
fn to_decimal_f64_cold(raw_exp: u32, sig_bits: u64) -> (u64, u8, bool, i32) {
    if raw_exp == 0 {
        let dec_exp = floor_log10_pow2(-1074);
        let (integral, digit, has_last) =
            scale_regular(sig_bits, dec_exp, u32::from(EXP_SHIFT_F64[0]));
        let mut dec_sig = integral * 10 + if has_last { u64::from(digit) } else { 0 };
        let mut exp = dec_exp;
        while dec_sig < THRESHOLD_F64 {
            dec_sig *= 10;
            exp -= 1;
        }
        let q = dec_sig / 10;
        let rem = (dec_sig - q * 10) as u8;
        (q, rem, rem != 0, exp)
    } else {
        scale_irregular(1u64 << 52, (raw_exp as i32) - 1075)
    }
}

#[cold]
#[inline(never)]
fn write_f64_json_special<S: AsciiSink>(bits: u64, raw_exp: u32, out: &mut S) {
    if raw_exp == 0x7FF {
        out.extend_ascii(b"null");
        return;
    }
    let sig_bits = bits & ((1u64 << 52) - 1);
    if sig_bits == 0 {
        out.push_ascii(b'0');
        return;
    }
    let (i, d, h, de) = to_decimal_f64_cold(0, sig_bits);
    let (d_hi, d_lo, d16, n, e10) = unpack_f64_bcd(i, d, h, de);
    emit_json_bcd((bits >> 63) != 0, d_hi, d_lo, d16, n, e10, out);
}

/// Appends an IEEE-754 `f64` in canonical JSON/jq notation (zero heap alloc).
#[inline(always)]
pub(crate) fn write_f64_json<S: AsciiSink>(f: f64, out: &mut S) {
    let bits = f.to_bits();
    let raw_exp = ((bits >> 52) & 0x7FF) as u32;
    if raw_exp.wrapping_sub(1) >= 0x7FE {
        write_f64_json_special(bits, raw_exp, out);
        return;
    }
    let sig_bits = bits & ((1u64 << 52) - 1);
    let (i, d, h, de) = if sig_bits != 0 || raw_exp == 1 {
        let de = floor_log10_pow2((raw_exp as i32) - 1075);
        let (i, d, h) = scale_regular(
            (1u64 << 52) | sig_bits,
            de,
            u32::from(EXP_SHIFT_F64[(raw_exp as usize) & 0x7FF]),
        );
        (i, d, h, de)
    } else {
        to_decimal_f64_cold(raw_exp, 0)
    };
    let (d_hi, d_lo, d16, n, e10) = unpack_f64_bcd(i, d, h, de);
    emit_json_bcd((bits >> 63) != 0, d_hi, d_lo, d16, n, e10, out);
}

/// Appends an IEEE-754 `f64` matching Rust's `Display` (`{f}`, always fixed-point) into `out`.
#[inline]
pub(crate) fn write_f64_display(f: f64, out: &mut Vec<u8>) {
    let (bits, neg) = (f.to_bits(), f.to_bits() >> 63 != 0);
    let (raw_exp, sig_bits) = (((bits >> 52) & 0x7FF) as u32, bits & ((1u64 << 52) - 1));
    if raw_exp == 0x7FF {
        out.extend_from_slice(if sig_bits != 0 {
            b"NaN"
        } else if neg {
            b"-inf"
        } else {
            b"inf"
        });
        return;
    }
    if raw_exp == 0 && sig_bits == 0 {
        out.extend_from_slice(if neg { b"-0" } else { b"0" });
        return;
    }
    let (i, d, h, de) = if raw_exp != 0 && (sig_bits != 0 || raw_exp == 1) {
        let de = floor_log10_pow2((raw_exp as i32) - 1075);
        let (i, d, h) = scale_regular(
            (1u64 << 52) | sig_bits,
            de,
            u32::from(EXP_SHIFT_F64[(raw_exp as usize) & 0x7FF]),
        );
        (i, d, h, de)
    } else {
        to_decimal_f64_cold(raw_exp, sig_bits)
    };
    let (d_hi, d_lo, d16, n, e10) = unpack_f64_bcd(i, d, h, de);
    emit_display_bcd(neg, d_hi, d_lo, d16, n, e10, out);
}

/// Converts a positive finite `f32` into left-aligned `(d_hi, d_lo, num_digits, e10)`.
#[allow(dead_code)]
#[inline]
fn to_decimal_f32_bcd(raw_exp: u32, sig_bits: u32) -> (u64, u64, usize, i32) {
    let (bin_sig, bin_exp, regular) = if raw_exp != 0 {
        (
            (1u64 << 23) | u64::from(sig_bits),
            (raw_exp as i32) - 150,
            sig_bits != 0 || raw_exp == 1,
        )
    } else {
        (u64::from(sig_bits), -149, true)
    };
    let (i, d, h, de) = if regular {
        let de = floor_log10_pow2(bin_exp);
        let sh = ((bin_exp + floor_log2_pow10(-de - 1) + 1 + (EXTRA_SHIFT as i32)) as u32) & 7;
        let (i, d, h) = scale_regular(bin_sig, de, sh);
        (i, d, h, de)
    } else {
        scale_irregular(bin_sig, bin_exp)
    };
    let mut sig = if h { i * 10 + u64::from(d) } else { i };
    let mut exp = de + i32::from(!h);
    while sig >= 10 {
        let q = sig / 10;
        if q * 10 != sig {
            break;
        }
        sig = q;
        exp += 1;
    }
    if sig >= 100_000_000 {
        let top = sig / 100_000_000;
        let lo8 = to_bcd8(sig - top * 100_000_000);
        (top | (lo8 << 8), lo8 >> 56, 9, exp + 8)
    } else {
        let bcd = to_bcd8(sig);
        let lz = (bcd.trailing_zeros() >> 3) as usize;
        let n = 8 - lz;
        (bcd >> (lz * 8), 0, n, exp + (n as i32) - 1)
    }
}

/// Appends an IEEE-754 `f32` in canonical JSON/jq notation (zero heap alloc).
#[allow(dead_code)]
#[inline]
pub(crate) fn write_f32_json<S: AsciiSink>(f: f32, out: &mut S) {
    let (bits, raw_exp) = (f.to_bits(), (f.to_bits() >> 23) & 0xFF);
    if raw_exp == 0xFF {
        out.extend_ascii(b"null");
        return;
    }
    if (bits << 1) == 0 {
        out.push_ascii(b'0');
        return;
    }
    let (d_hi, d_lo, n, e10) = to_decimal_f32_bcd(raw_exp, bits & ((1u32 << 23) - 1));
    emit_json_bcd((bits >> 31) != 0, d_hi, d_lo, b'0', n, e10, out);
}

/// Appends an IEEE-754 `f32` matching Rust's `Display` (`{f}`) directly into `out`.
#[allow(dead_code)]
#[inline]
pub(crate) fn write_f32_display(f: f32, out: &mut Vec<u8>) {
    let (bits, neg) = (f.to_bits(), f.to_bits() >> 31 != 0);
    let (raw_exp, sig_bits) = ((bits >> 23) & 0xFF, bits & ((1u32 << 23) - 1));
    if raw_exp == 0xFF {
        out.extend_from_slice(if sig_bits != 0 {
            b"NaN"
        } else if neg {
            b"-inf"
        } else {
            b"inf"
        });
        return;
    }
    if raw_exp == 0 && sig_bits == 0 {
        out.extend_from_slice(if neg { b"-0" } else { b"0" });
        return;
    }
    let (d_hi, d_lo, n, e10) = to_decimal_f32_bcd(raw_exp, sig_bits);
    emit_display_bcd(neg, d_hi, d_lo, b'0', n, e10, out);
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;
    use alloc::string::String;

    struct SplitMix64(u64);
    impl SplitMix64 {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
    }

    fn is_exact_halfway_tie_diff(ours: &str, rust_std: &str) -> bool {
        let (a, b) = (ours.as_bytes(), rust_std.as_bytes());
        if a.len() != b.len() {
            return false;
        }
        let a_end = a.iter().position(|&c| c == b'e').unwrap_or(a.len());
        let b_end = b.iter().position(|&c| c == b'e').unwrap_or(b.len());
        if a_end != b_end || a[a_end..] != b[b_end..] {
            return false;
        }
        let mut idx = a_end;
        while idx > 0 && a[idx - 1] == b'0' && b[idx - 1] == b'0' {
            idx -= 1;
        }
        if idx == 0 {
            return false;
        }
        let last = idx - 1;
        a[..last] == b[..last]
            && a[last].is_ascii_digit()
            && b[last] == a[last] + 1
            && ((a[last] - b'0') & 1) == 0
    }

    fn verify_f64(f: f64) {
        let mut disp = Vec::new();
        write_f64_display(f, &mut disp);
        let disp_s = core::str::from_utf8(&disp).unwrap();
        let std_disp = format!("{f}");
        assert!(
            disp_s == std_disp || is_exact_halfway_tie_diff(disp_s, &std_disp),
            "Display mismatch for {f:?} (bits={:#018x}): ours={disp_s:?} std={std_disp:?}",
            f.to_bits()
        );

        let mut json = Vec::new();
        write_f64_json(f, &mut json);
        let json_s = core::str::from_utf8(&json).unwrap();

        if !f.is_finite() {
            assert_eq!(json_s, "null");
            return;
        }
        if f == 0.0 {
            assert_eq!(json_s, "0");
            assert_eq!(disp_s.parse::<f64>().unwrap().to_bits(), f.to_bits());
            return;
        }
        assert_eq!(
            disp_s.parse::<f64>().unwrap().to_bits(),
            f.to_bits(),
            "Display roundtrip mismatch for {f:?} ({disp_s})"
        );
        assert_eq!(
            json_s.parse::<f64>().unwrap().to_bits(),
            f.to_bits(),
            "JSON roundtrip mismatch for {f:?} ({json_s})"
        );
        let abs = f.abs();
        let want_json = if !(1e-4..1e21).contains(&abs) {
            let s = format!("{f:e}");
            let (m, e) = s.split_once('e').unwrap();
            let sign = if e.starts_with('-') { "" } else { "+" };
            format!("{m}e{sign}{e}")
        } else {
            std_disp
        };
        assert!(
            json_s == want_json || is_exact_halfway_tie_diff(json_s, &want_json),
            "JSON parity mismatch for {f:?} (bits={:#018x}): ours={json_s:?} want={want_json:?}",
            f.to_bits()
        );
    }

    fn verify_f32(f: f32) {
        let mut disp = Vec::new();
        write_f32_display(f, &mut disp);
        let disp_s = core::str::from_utf8(&disp).unwrap();
        let std_disp = format!("{f}");
        assert!(
            disp_s == std_disp || is_exact_halfway_tie_diff(disp_s, &std_disp),
            "f32 Display mismatch for {f:?} (bits={:#010x}): ours={disp_s:?} std={std_disp:?}",
            f.to_bits()
        );

        let mut json = Vec::new();
        write_f32_json(f, &mut json);
        let json_s = core::str::from_utf8(&json).unwrap();
        if !f.is_finite() {
            assert_eq!(json_s, "null");
            return;
        }
        if f == 0.0 {
            assert_eq!(json_s, "0");
            assert_eq!(disp_s.parse::<f32>().unwrap().to_bits(), f.to_bits());
            return;
        }
        assert_eq!(disp_s.parse::<f32>().unwrap().to_bits(), f.to_bits());
        assert_eq!(json_s.parse::<f32>().unwrap().to_bits(), f.to_bits());
    }

    #[test]
    fn pow10_cache_spot_checks() {
        assert_eq!(POW10_CACHE[(0 - K_MIN) as usize], (1u64 << 63, 0));
        assert_eq!(
            POW10_CACHE[(5 - K_MIN) as usize],
            (0xC350_0000_0000_0000, 0)
        );
        assert_eq!(
            POW10_CACHE[(-1 - K_MIN) as usize],
            (0xCCCC_CCCC_CCCC_CCCC, 0xCCCC_CCCC_CCCC_CCCC)
        );
        for &(hi, _) in &POW10_CACHE {
            assert!(hi >= (1u64 << 63));
        }
    }

    #[test]
    fn exhaustive_edge_cases_powers_and_ties_f64() {
        let specials: &[f64] = &[
            0.0,
            -0.0,
            f64::NAN,
            -f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            f64::MAX,
            f64::MIN,
            f64::from_bits(1),
            f64::from_bits((1u64 << 63) | 1),
            f64::from_bits((1u64 << 52) - 1),
            f64::from_bits(0x6ccf_92ba_cb3c_b40c),
            f64::from_bits(0x3e60_0000_0000_0000),
            f64::from_bits(0x42eb_04f1_c12a_e464),
            0.1,
            0.2,
            0.3,
            0.1 + 0.2,
            1e-4_f64.next_down(),
            1e-4,
            1e-4_f64.next_up(),
            1e21_f64.next_down(),
            1e21,
            1e21_f64.next_up(),
            9_007_199_254_740_991.0,
            9_007_199_254_740_992.0,
            9_007_199_254_740_994.0,
            -65.613_616_999_999_98,
            43.420_273_000_000_01,
            -65.625,
            12_345_678.901_234_567,
            123_456_789.012_345_67,
            1_234_567_890_123_456.5,
            core::f64::consts::PI,
            core::f64::consts::E,
            core::f64::consts::SQRT_2,
        ];
        for &f in specials {
            verify_f64(f);
        }

        for e in -1074i32..=1023 {
            let base = if e >= -1022 {
                ((e + 1023) as u64) << 52
            } else {
                1u64 << (e + 1074)
            };
            for d in -2i64..=2 {
                let b = base.wrapping_add(d as u64);
                if b > 0 && b < (0x7FFu64 << 52) {
                    verify_f64(f64::from_bits(b));
                    verify_f64(f64::from_bits(b | (1u64 << 63)));
                }
            }
        }

        for p in -324i32..=308 {
            let f: f64 = format!("1e{p}").parse().unwrap();
            if f > 0.0 && f.is_finite() {
                let base = f.to_bits();
                for d in -2i64..=2 {
                    let b = base.wrapping_add(d as u64);
                    if b > 0 && b < (0x7FFu64 << 52) {
                        verify_f64(f64::from_bits(b));
                    }
                }
            }
        }
    }

    #[test]
    fn random_120k_f64_and_50k_f32_roundtrip_and_display_parity() {
        let mut rng = SplitMix64(0xDEAD_BEEF_CAFE_BABE);
        let mut s = String::new();

        for _ in 0..100_000 {
            verify_f64(f64::from_bits(rng.next()));
        }
        for _ in 0..10_000 {
            let bits = (rng.next() & ((1u64 << 63) | ((1u64 << 52) - 1))) | 1;
            verify_f64(f64::from_bits(bits));
        }
        for _ in 0..10_000 {
            let u = (rng.next() >> 11) as f64 / ((1u64 << 53) as f64);
            let f = (u - 0.5) * 2000.0;
            verify_f64(f);
            s.clear();
            write_f64_json(f, &mut s);
            assert_eq!(s.parse::<f64>().unwrap().to_bits(), f.to_bits());
        }

        for &f in &[
            0.0f32,
            -0.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::MIN,
            f32::from_bits(1),
            f32::from_bits((1u32 << 23) - 1),
            0.1f32,
            1e-4f32,
            1e21f32,
        ] {
            verify_f32(f);
        }
        for _ in 0..45_000 {
            verify_f32(f32::from_bits(rng.next() as u32));
        }
        for _ in 0..5_000 {
            let bits = ((rng.next() as u32) & ((1u32 << 31) | ((1u32 << 23) - 1))) | 1;
            verify_f32(f32::from_bits(bits));
        }
    }
}
