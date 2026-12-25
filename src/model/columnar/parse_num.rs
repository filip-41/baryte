//! Fast, exact `no_std` numeric, boolean, temporal, and decimal parsers for columnar scans.
//!
//! Zero external dependencies: uses SWAR 8-digit integer decoding, Clinger's exact `<= 15`-digit
//! `f64` fast path with `str::parse::<f64>()` fallback for 100% IEEE-754 correctness, Howard
//! Hinnant's exact civil-date formula for `Date32`/`Timestamp64`, and exact `i128` decimal scaling.

use super::TimeUnit;

/// Exact powers of 10 representable with zero rounding error in IEEE-754 `f64` (`10^0..=10^22`).
static POW10_F64: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

/// Parses 8 ASCII decimal digits into `0..=99_999_999` using branchless SWAR arithmetic.
#[inline(always)]
fn parse_8_digits_swar(chunk: [u8; 8]) -> Option<u64> {
    let v = u64::from_le_bytes(chunk);
    let hi_err = (v & 0xF0F0_F0F0_F0F0_F0F0) ^ 0x3030_3030_3030_3030;
    let lo = v & 0x0F0F_0F0F_0F0F_0F0F;
    // Each byte of `lo` is in `0..=15`, so `+ 6` never carries across lanes; bit 4 is set iff > 9.
    let gt9_err = (lo + 0x0606_0606_0606_0606) & 0x1010_1010_1010_1010;
    if (hi_err | gt9_err) != 0 {
        return None;
    }
    let v2 = ((lo & 0x00FF_00FF_00FF_00FF) * 10) + ((lo >> 8) & 0x00FF_00FF_00FF_00FF);
    let v4 = ((v2 & 0x0000_FFFF_0000_FFFF) * 100) + ((v2 >> 16) & 0x0000_FFFF_0000_FFFF);
    Some(((v4 & 0x0000_0000_FFFF_FFFF) * 10_000) + (v4 >> 32))
}

/// Parses an ASCII signed 64-bit decimal integer with exact overflow checking (including
/// [`i64::MIN`]). Rejects empty slices, whitespace, and non-digit bytes.
#[inline]
#[must_use]
pub(crate) fn parse_i64_fast(bytes: &[u8]) -> Option<i64> {
    if bytes.is_empty() {
        return None;
    }
    let (neg, digits) = match bytes[0] {
        b'-' => (true, &bytes[1..]),
        b'+' => (false, &bytes[1..]),
        _ => (false, bytes),
    };
    if digits.is_empty() {
        return None;
    }

    let acc: u64 = if digits.len() <= 18 {
        // <= 18 decimal digits cannot overflow `u64` or `i64::MAX` (max 999_999_999_999_999_999).
        let mut val = 0u64;
        let mut rest = digits;
        while rest.len() >= 8 {
            let chunk: [u8; 8] = [
                rest[0], rest[1], rest[2], rest[3], rest[4], rest[5], rest[6], rest[7],
            ];
            val = val * 100_000_000 + parse_8_digits_swar(chunk)?;
            rest = &rest[8..];
        }
        for &b in rest {
            let d = b.wrapping_sub(b'0');
            if d > 9 {
                return None;
            }
            val = val * 10 + u64::from(d);
        }
        val
    } else {
        let mut val = 0u64;
        for &b in digits {
            let d = b.wrapping_sub(b'0');
            if d > 9 {
                return None;
            }
            val = val.checked_mul(10)?.checked_add(u64::from(d))?;
        }
        val
    };

    if neg {
        const NEG_LIMIT: u64 = (i64::MAX as u64) + 1;
        if acc <= NEG_LIMIT {
            Some(0u64.wrapping_sub(acc) as i64)
        } else {
            None
        }
    } else if acc <= i64::MAX as u64 {
        Some(acc as i64)
    } else {
        None
    }
}

/// Parses an ASCII IEEE-754 `f64` with a fast exact path for `<= 15`-digit mantissas and small
/// exponents (`-22..=22`), falling back to `str::parse::<f64>()` for long mantissas, extreme
/// exponents, subnormals, and `inf`/`NaN` literals.
#[inline]
#[must_use]
pub(crate) fn parse_f64_fast(bytes: &[u8]) -> Option<f64> {
    if bytes.is_empty() {
        return None;
    }
    let mut i = 0usize;
    let neg = match bytes[0] {
        b'-' => {
            i = 1;
            true
        }
        b'+' => {
            i = 1;
            false
        }
        _ => false,
    };
    if i >= bytes.len() {
        return None;
    }
    // Branch-lean exact fast path for short plain decimals (`<= 15` bytes, no exponent):
    // `<= 15` digits guarantees `m < 10^15 < 2^53` (exact in `f64`) and `frac <= 14 <= 22`
    // (exact `POW10_F64` divisor), so a single IEEE-754 division is bit-exact.
    if bytes.len() <= 15 && bytes[i].wrapping_sub(b'0') <= 9 {
        let mut m = u64::from(bytes[i] - b'0');
        let mut j = i + 1;
        while j < bytes.len() {
            let d = bytes[j].wrapping_sub(b'0');
            if d > 9 {
                break;
            }
            m = m * 10 + u64::from(d);
            j += 1;
        }
        if j == bytes.len() {
            let v = m as f64;
            return Some(if neg { -v } else { v });
        }
        if bytes[j] == b'.' {
            j += 1;
            let frac_start = j;
            while j < bytes.len() {
                let d = bytes[j].wrapping_sub(b'0');
                if d > 9 {
                    break;
                }
                m = m * 10 + u64::from(d);
                j += 1;
            }
            if j == bytes.len() {
                let frac = j - frac_start;
                let v = if m == 0 {
                    0.0
                } else if frac == 0 {
                    m as f64
                } else {
                    (m as f64) / POW10_F64[frac]
                };
                return Some(if neg { -v } else { v });
            }
        }
    }
    // Delegate symbolic floats (`inf`, `Infinity`, `NaN`) directly to std/core `str::parse`.
    if bytes[i].is_ascii_alphabetic() {
        return core::str::from_utf8(bytes).ok()?.parse::<f64>().ok();
    }

    let mut mantissa = 0u64;
    let mut sig_digits = 0u32;
    let mut any_digit = false;
    let mut overflowed_fast = false;
    let mut exp10: i32 = 0;

    // Integer part.
    while i < bytes.len() {
        let d = bytes[i].wrapping_sub(b'0');
        if d > 9 {
            break;
        }
        any_digit = true;
        if mantissa != 0 || d != 0 {
            sig_digits += 1;
            if sig_digits <= 15 {
                mantissa = mantissa * 10 + u64::from(d);
            } else {
                overflowed_fast = true;
            }
        }
        i += 1;
    }

    // Optional fractional part.
    if i < bytes.len() && bytes[i] == b'.' {
        i += 1;
        while i < bytes.len() {
            let d = bytes[i].wrapping_sub(b'0');
            if d > 9 {
                break;
            }
            any_digit = true;
            if mantissa != 0 || d != 0 {
                sig_digits += 1;
                if sig_digits <= 15 {
                    mantissa = mantissa * 10 + u64::from(d);
                    exp10 = exp10.saturating_sub(1);
                } else {
                    overflowed_fast = true;
                }
            } else {
                exp10 = exp10.saturating_sub(1);
            }
            i += 1;
        }
    }

    if !any_digit {
        return None;
    }

    // Optional exponent part (`e` / `E`).
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        i += 1;
        let exp_neg = if i < bytes.len() && bytes[i] == b'-' {
            i += 1;
            true
        } else if i < bytes.len() && bytes[i] == b'+' {
            i += 1;
            false
        } else {
            false
        };
        let mut exp_digits = 0u32;
        let mut parsed_exp: i32 = 0;
        while i < bytes.len() {
            let d = bytes[i].wrapping_sub(b'0');
            if d > 9 {
                return None;
            }
            exp_digits += 1;
            if parsed_exp < 10_000 {
                parsed_exp = parsed_exp * 10 + i32::from(d);
            } else {
                overflowed_fast = true;
            }
            i += 1;
        }
        if exp_digits == 0 {
            return None;
        }
        if parsed_exp >= 10_000 {
            overflowed_fast = true;
        }
        if exp_neg {
            exp10 = exp10.saturating_sub(parsed_exp);
        } else {
            exp10 = exp10.saturating_add(parsed_exp);
        }
    }

    if i != bytes.len() {
        return None;
    }

    if !overflowed_fast && (-22..=22).contains(&exp10) {
        let val = if mantissa == 0 {
            0.0f64
        } else if exp10 == 0 {
            mantissa as f64
        } else if exp10 > 0 {
            (mantissa as f64) * POW10_F64[exp10 as usize]
        } else {
            (mantissa as f64) / POW10_F64[(-exp10) as usize]
        };
        return Some(if neg { -val } else { val });
    }

    // Fallback to Rust's exact Eisel-Lemire + arbitrary-precision decimal parser.
    core::str::from_utf8(bytes).ok()?.parse::<f64>().ok()
}

const MONTH_DAYS: [u8; 16] = [0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31, 0, 0, 0];

/// Validates Gregorian `(year, month, day)` (`year` in `0..=9999`) and converts to days since
/// `1970-01-01` via Howard Hinnant's civil-date formula using unsigned division.
#[inline(always)]
const fn civil_days_valid(year: i32, month: u32, day: u32) -> Option<i32> {
    if month.wrapping_sub(1) > 11 {
        return None;
    }
    let is_leap = (year & 3 == 0) && (year % 100 != 0 || year % 400 == 0);
    let max_day = (MONTH_DAYS[month as usize] as u32) + if month == 2 && is_leap { 1 } else { 0 };
    if day == 0 || day > max_day {
        return None;
    }
    let ya = (year + 400 - if month <= 2 { 1 } else { 0 }) as u32;
    let era = (ya / 400) as i32 - 1;
    let yoe = ya % 400;
    let mp = if month > 2 { month - 3 } else { month + 9 };
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + (153 * mp + 2) / 5 + day - 1;
    Some(era * 146_097 + doe as i32 - 719_468)
}

/// Parses an ISO-8601 `YYYY-MM-DD` calendar date into days since `1970-01-01` (`Date32`).
///
/// Validates Gregorian month lengths and leap years exactly and converts via Howard Hinnant's
/// `days_from_civil` algorithm.
#[inline]
#[must_use]
pub(crate) fn parse_date32_ymd(bytes: &[u8]) -> Option<i32> {
    if bytes.len() != 10 {
        return None;
    }
    let w0 = u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    let delim_err = (w0 & 0xFF00_00FF_0000_0000) ^ 0x2D00_002D_0000_0000;
    let d0 = (w0 & 0x00FF_FF00_FFFF_FFFF) | 0x3000_0030_0000_0000;
    let hi_err = (d0 & 0xF0F0_F0F0_F0F0_F0F0) ^ 0x3030_3030_3030_3030;
    let lo0 = d0 & 0x0F0F_0F0F_0F0F_0F0F;
    let gt9_err = (lo0 + 0x0606_0606_0606_0606) & 0x1010_1010_1010_1010;
    let dd0 = bytes[8].wrapping_sub(b'0');
    let dd1 = bytes[9].wrapping_sub(b'0');
    if (delim_err | hi_err | gt9_err) != 0 || dd0 > 9 || dd1 > 9 {
        return None;
    }
    let y_pairs = ((lo0 & 0x00FF_00FF_00FF_00FF) * 10) + ((lo0 >> 8) & 0x00FF_00FF_00FF_00FF);
    let year = (((y_pairs & 0xFFFF) * 100) + ((y_pairs >> 16) & 0xFFFF)) as i32;
    let month = (((lo0 >> 40) & 0xFF) * 10 + ((lo0 >> 48) & 0xFF)) as u32;
    let day = u32::from(dd0) * 10 + u32::from(dd1);
    civil_days_valid(year, month, day)
}

#[inline(always)]
fn parse_2_digits(a: u8, b: u8) -> Option<u32> {
    let d0 = a.wrapping_sub(b'0');
    let d1 = b.wrapping_sub(b'0');
    if d0 > 9 || d1 > 9 {
        return None;
    }
    Some(u32::from(d0) * 10 + u32::from(d1))
}

/// Branch-lean SWAR parser for the 19-byte `YYYY-MM-DD[T|t| ]HH:MM:SS` ISO-8601 prefix.
#[inline(always)]
fn parse_iso8601_prefix_swar(bytes: &[u8]) -> Option<(i32, u32)> {
    let w0 = u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]);
    let w1 = u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    let sep = bytes[10];
    let s0 = bytes[17].wrapping_sub(b'0');
    let s1 = bytes[18].wrapping_sub(b'0');
    let delim_err = ((w0 & 0xFF00_00FF_0000_0000) ^ 0x2D00_002D_0000_0000)
        | ((w1 & 0x0000_FF00_0000_0000) ^ 0x0000_3A00_0000_0000)
        | u64::from(bytes[16] ^ b':');
    let d0 = (w0 & 0x00FF_FF00_FFFF_FFFF) | 0x3000_0030_0000_0000;
    let d1 = (w1 & 0xFFFF_00FF_FF00_FFFF) | 0x0000_3000_0030_0000;
    let hi_err = ((d0 & 0xF0F0_F0F0_F0F0_F0F0) ^ 0x3030_3030_3030_3030)
        | ((d1 & 0xF0F0_F0F0_F0F0_F0F0) ^ 0x3030_3030_3030_3030);
    let lo0 = d0 & 0x0F0F_0F0F_0F0F_0F0F;
    let lo1 = d1 & 0x0F0F_0F0F_0F0F_0F0F;
    let gt9_err =
        ((lo0 + 0x0606_0606_0606_0606) | (lo1 + 0x0606_0606_0606_0606)) & 0x1010_1010_1010_1010;
    if (delim_err | hi_err | gt9_err) != 0
        || ((sep | 0x20) != b't' && sep != b' ')
        || s0 > 9
        || s1 > 9
    {
        return None;
    }
    let y_pairs = ((lo0 & 0x00FF_00FF_00FF_00FF) * 10) + ((lo0 >> 8) & 0x00FF_00FF_00FF_00FF);
    let year = (((y_pairs & 0xFFFF) * 100) + ((y_pairs >> 16) & 0xFFFF)) as i32;
    let month = (((lo0 >> 40) & 0xFF) * 10 + ((lo0 >> 48) & 0xFF)) as u32;
    let day = ((lo1 & 0xFF) * 10 + ((lo1 >> 8) & 0xFF)) as u32;
    let hour = (((lo1 >> 24) & 0xFF) * 10 + ((lo1 >> 32) & 0xFF)) as u32;
    let min = (((lo1 >> 48) & 0xFF) * 10 + ((lo1 >> 56) & 0xFF)) as u32;
    let sec = u32::from(s0) * 10 + u32::from(s1);
    if hour > 23 || min > 59 || sec > 59 {
        return None;
    }
    let days = civil_days_valid(year, month, day)?;
    Some((days, hour * 3600 + min * 60 + sec))
}

/// Parses an ISO-8601 / RFC 3339 timestamp (`YYYY-MM-DD[T|t| ]HH:MM:SS[.f{1..9}][Z|±HH[:]MM]`)
/// into exact `i64` ticks in `unit` since the Unix epoch (`1970-01-01T00:00:00Z`).
#[inline]
#[must_use]
pub(crate) fn parse_timestamp64_iso8601(
    bytes: &[u8],
    unit: TimeUnit,
    require_tz: bool,
) -> Option<i64> {
    if bytes.len() < 19 {
        return None;
    }
    let (days, tod_secs) = parse_iso8601_prefix_swar(bytes)?;
    // Canonical 20-byte RFC 3339 (`...Z`/`...z`) and 19-byte naive fast path: avoids `i128` math.
    if (bytes.len() == 20 && (bytes[19] | 0x20) == b'z') || (bytes.len() == 19 && !require_tz) {
        let secs = i64::from(days) * 86_400 + i64::from(tod_secs);
        return secs.checked_mul(unit.ticks_per_sec() as i64);
    }
    let (mut pos, mut nanos) = (19usize, 0u32);
    if bytes.get(pos) == Some(&b'.') {
        pos += 1;
        let (frac_start, mut mul) = (pos, 100_000_000u32);
        while let Some(&b) = bytes.get(pos) {
            let d = b.wrapping_sub(b'0');
            if d > 9 {
                break;
            }
            if mul == 0 {
                return None;
            }
            nanos += u32::from(d) * mul;
            mul /= 10;
            pos += 1;
        }
        if pos == frac_start {
            return None;
        }
    }
    let tz_secs: i64 = match bytes.get(pos..) {
        Some(&[]) if !require_tz => 0,
        Some(&[b'Z' | b'z']) => 0,
        Some([sign @ (b'+' | b'-'), rest @ ..]) => {
            let (th, tm) = match rest {
                [a, b, b':', c, d] | [a, b, c, d] => {
                    (parse_2_digits(*a, *b)?, parse_2_digits(*c, *d)?)
                }
                _ => return None,
            };
            if th > 23 || tm > 59 {
                return None;
            }
            let off = i64::from(th) * 3600 + i64::from(tm) * 60;
            if *sign == b'-' { -off } else { off }
        }
        _ => return None,
    };
    let secs = i128::from(days) * 86_400 + i128::from(tod_secs) - i128::from(tz_secs);
    let tps = unit.ticks_per_sec();
    let ticks = secs
        .checked_mul(tps)?
        .checked_add(i128::from(nanos) / (1_000_000_000 / tps))?;
    i64::try_from(ticks).ok()
}

/// Parses an exact base-10 decimal (`[+|-]digits[.digits][e|E[+|-]digits]`) scaled to
/// `(precision, scale)` with zero floating-point rounding and strict overflow/precision checks.
#[inline]
#[must_use]
pub(crate) fn parse_decimal128_exact(bytes: &[u8], precision: u8, scale: i8) -> Option<i128> {
    if !(1..=38).contains(&precision) || bytes.is_empty() {
        return None;
    }
    let (neg, mut i) = match bytes[0] {
        b'-' => (true, 1usize),
        b'+' => (false, 1usize),
        _ => (false, 0usize),
    };
    let (mut mantissa, mut exp10, mut any_digit) = (0u128, 0i32, false);
    while let Some(&b) = bytes.get(i) {
        let d = b.wrapping_sub(b'0');
        if d > 9 {
            break;
        }
        any_digit = true;
        mantissa = mantissa.checked_mul(10)?.checked_add(u128::from(d))?;
        i += 1;
    }
    if bytes.get(i) == Some(&b'.') {
        i += 1;
        let mut tz = 0i32;
        while let Some(&b) = bytes.get(i) {
            let d = b.wrapping_sub(b'0');
            if d > 9 {
                break;
            }
            any_digit = true;
            if d == 0 {
                tz = tz.checked_add(1)?;
            } else {
                if tz > 0 {
                    if mantissa != 0 {
                        mantissa =
                            mantissa.checked_mul(10u128.checked_pow(u32::try_from(tz).ok()?)?)?;
                    }
                    exp10 = exp10.checked_sub(tz)?;
                    tz = 0;
                }
                mantissa = mantissa.checked_mul(10)?.checked_add(u128::from(d))?;
                exp10 = exp10.checked_sub(1)?;
            }
            i += 1;
        }
    }
    if !any_digit {
        return None;
    }
    if matches!(bytes.get(i), Some(b'e' | b'E')) {
        i += 1;
        let exp_neg = match bytes.get(i) {
            Some(b'-') => {
                i += 1;
                true
            }
            Some(b'+') => {
                i += 1;
                false
            }
            _ => false,
        };
        let (exp_start, mut parsed_exp) = (i, 0i32);
        while let Some(&b) = bytes.get(i) {
            let d = b.wrapping_sub(b'0');
            if d > 9 {
                return None;
            }
            parsed_exp = parsed_exp.checked_mul(10)?.checked_add(i32::from(d))?;
            i += 1;
        }
        if i == exp_start {
            return None;
        }
        exp10 = if exp_neg {
            exp10.checked_sub(parsed_exp)?
        } else {
            exp10.checked_add(parsed_exp)?
        };
    }
    if i != bytes.len() {
        return None;
    }
    let shift = exp10.checked_add(i32::from(scale))?;
    scale_decimal128_exact(neg, mantissa, shift, precision)
}

/// Scales an unsigned base-10 `mantissa` by `10^shift` with exact division and `precision` check.
#[inline]
#[must_use]
pub(crate) fn scale_decimal128_exact(
    neg: bool,
    mut mag: u128,
    shift: i32,
    precision: u8,
) -> Option<i128> {
    if !(1..=38).contains(&precision) {
        return None;
    }
    if mag == 0 {
        return Some(0);
    }
    if shift > 0 {
        mag = mag.checked_mul(10u128.checked_pow(u32::try_from(shift).ok()?)?)?;
    } else if shift < 0 {
        for _ in 0..u32::try_from(shift.checked_neg()?).ok()? {
            if !mag.is_multiple_of(10) {
                return None;
            }
            mag /= 10;
        }
    }
    if mag >= 10u128.pow(u32::from(precision)) {
        return None;
    }
    let val = i128::try_from(mag).ok()?;
    Some(if neg { -val } else { val })
}

/// Parses a CSV boolean literal (`true`/`false`, ASCII case-insensitive, or `1`/`0`).
#[allow(dead_code)]
#[inline]
#[must_use]
pub(crate) fn parse_bool(bytes: &[u8]) -> Option<bool> {
    match bytes.len() {
        1 => match bytes[0] {
            b'1' => Some(true),
            b'0' => Some(false),
            _ => None,
        },
        4 => {
            let w = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) | 0x2020_2020;
            if w == u32::from_le_bytes(*b"true") {
                Some(true)
            } else {
                None
            }
        }
        5 => {
            if (bytes[0] | 0x20) == b'f' {
                let w = u32::from_le_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]) | 0x2020_2020;
                if w == u32::from_le_bytes(*b"alse") {
                    return Some(false);
                }
            }
            None
        }
        _ => None,
    }
}

/// Parses strictly word-form boolean literals (`true`/`false`, ASCII case-insensitive) for schema
/// sniffing so integer `0`/`1` columns are inferred as `Int64` rather than `Bool`.
#[allow(dead_code)]
#[inline]
#[must_use]
pub(crate) fn parse_bool_word(bytes: &[u8]) -> Option<bool> {
    if bytes.len() == 4 || bytes.len() == 5 {
        parse_bool(bytes)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn i64_edges_and_swar() {
        assert_eq!(parse_i64_fast(b"0"), Some(0));
        assert_eq!(parse_i64_fast(b"-0"), Some(0));
        assert_eq!(parse_i64_fast(b"+42"), Some(42));
        assert_eq!(parse_i64_fast(b"12345678"), Some(12345678));
        assert_eq!(
            parse_i64_fast(b"-1234567890123456"),
            Some(-1234567890123456)
        );
        assert_eq!(parse_i64_fast(b"9223372036854775807"), Some(i64::MAX));
        assert_eq!(parse_i64_fast(b"-9223372036854775808"), Some(i64::MIN));
        assert_eq!(parse_i64_fast(b"9223372036854775808"), None);
        assert_eq!(parse_i64_fast(b"-9223372036854775809"), None);
        assert_eq!(parse_i64_fast(b"0000000000000000000042"), Some(42));
        assert_eq!(parse_i64_fast(b""), None);
        assert_eq!(parse_i64_fast(b"-"), None);
        assert_eq!(parse_i64_fast(b"123a5678"), None);
        assert_eq!(parse_i64_fast(b" 42"), None);
    }

    #[test]
    fn f64_fast_matches_std_parse_bitwise() {
        let cases: &[&[u8]] = &[
            b"0",
            b"-0.0",
            b"1",
            b"-1.5",
            b".25",
            b"3.",
            b"3.14159265358979",
            b"3.14159265358979323846",
            b"1e-22",
            b"1e22",
            b"1e-308",
            b"5e-324",
            b"1.7976931348623157e308",
            b"1e309",
            b"-1e309",
            b"123456789012345e-5",
            b"0.000000000000000012345",
            b"-0",
            b"-0.0",
            b"+0.0",
            b"5.",
            b".5",
            b"123.45",
            b"-123.45",
            b"999999999999999",
            b"-99999999999999",
            b"1234567890.1234",
            b"0.0000000000001",
            b"12.34e2",
            b"inf",
            b"-inf",
        ];
        for &c in cases {
            let want = core::str::from_utf8(c).unwrap().parse::<f64>().unwrap();
            let got = parse_f64_fast(c).expect("should parse");
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "f64 mismatch for {:?}",
                core::str::from_utf8(c)
            );
        }
        assert!(parse_f64_fast(b"NaN").unwrap().is_nan());
        // Regression: exponent >= 10_000 must fall back to exact `str::parse::<f64>()` rather than
        // clamping `parsed_exp` and cancelling out long fractional leading zeros.
        let mut huge_exp = alloc::vec![b'0', b'.'];
        huge_exp.resize(2 + 10_000, b'0');
        huge_exp.extend_from_slice(b"1e100005");
        let want_huge = core::str::from_utf8(&huge_exp)
            .unwrap()
            .parse::<f64>()
            .unwrap();
        assert_eq!(
            parse_f64_fast(&huge_exp).unwrap().to_bits(),
            want_huge.to_bits()
        );
        let mut cancel_exp = alloc::vec![b'0', b'.'];
        cancel_exp.resize(2 + 10_000, b'0');
        cancel_exp.extend_from_slice(b"1e10005");
        let want_cancel = core::str::from_utf8(&cancel_exp)
            .unwrap()
            .parse::<f64>()
            .unwrap();
        assert_eq!(
            parse_f64_fast(&cancel_exp).unwrap().to_bits(),
            want_cancel.to_bits()
        );
        for &bad in &[b"" as &[u8], b".", b"-", b"1e", b"1e+", b"1.2.3", b"abc"] {
            assert_eq!(parse_f64_fast(bad), None, "should fail for {bad:?}");
        }
    }

    #[test]
    fn date32_leap_years_and_epoch() {
        assert_eq!(parse_date32_ymd(b"1970-01-01"), Some(0));
        assert_eq!(parse_date32_ymd(b"1969-12-31"), Some(-1));
        assert_eq!(parse_date32_ymd(b"1970-01-02"), Some(1));
        assert_eq!(parse_date32_ymd(b"2000-02-29"), Some(11016));
        assert_eq!(parse_date32_ymd(b"2024-02-29"), Some(19782));
        assert_eq!(parse_date32_ymd(b"1900-02-29"), None);
        assert_eq!(parse_date32_ymd(b"2023-02-29"), None);
        assert_eq!(parse_date32_ymd(b"2024-00-10"), None);
        assert_eq!(parse_date32_ymd(b"2024-13-10"), None);
        assert_eq!(parse_date32_ymd(b"2024-04-31"), None);
        assert_eq!(parse_date32_ymd(b"2024-4-10"), None);
    }

    #[test]
    fn timestamp64_iso8601_and_decimal128_exact_edges() {
        assert_eq!(
            parse_timestamp64_iso8601(b"1970-01-01T00:00:00Z", TimeUnit::Microsecond, true),
            Some(0)
        );
        assert_eq!(
            parse_timestamp64_iso8601(b"1969-12-31T23:59:59.500Z", TimeUnit::Millisecond, true),
            Some(-500)
        );
        assert_eq!(
            parse_timestamp64_iso8601(
                b"2024-02-29T12:30:45.123456+02:00",
                TimeUnit::Microsecond,
                true
            ),
            Some((19782i64 * 86_400 + 10 * 3600 + 30 * 60 + 45) * 1_000_000 + 123_456)
        );
        assert_eq!(
            parse_timestamp64_iso8601(b"2024-02-29 12:30:45", TimeUnit::Second, false),
            Some(19782i64 * 86_400 + 12 * 3600 + 30 * 60 + 45)
        );
        assert_eq!(
            parse_timestamp64_iso8601(b"2024-02-29T12:30:45", TimeUnit::Second, true),
            None
        );
        assert_eq!(
            parse_timestamp64_iso8601(b"2024-02-29T12:30:45.Z", TimeUnit::Second, true),
            None
        );
        // SWAR canonical 20B RFC 3339 & boundary validation checks.
        assert_eq!(
            parse_timestamp64_iso8601(b"1970-01-01t00:00:00z", TimeUnit::Nanosecond, true),
            Some(0)
        );
        assert_eq!(
            parse_timestamp64_iso8601(b"0000-01-01T00:00:00Z", TimeUnit::Second, true),
            Some(-62_167_219_200)
        );
        assert_eq!(
            parse_timestamp64_iso8601(b"9999-12-31T23:59:59Z", TimeUnit::Second, true),
            Some(253_402_300_799)
        );
        // Nanosecond overflow outside ~1677..2262 must return None rather than wrap.
        assert_eq!(
            parse_timestamp64_iso8601(b"9999-12-31T23:59:59Z", TimeUnit::Nanosecond, true),
            None
        );
        // Leap-year, month-bound, and HMS bounds rejections.
        for bad in [
            b"1900-02-29T00:00:00Z" as &[u8],
            b"2023-02-29T00:00:00Z",
            b"2024-04-31T00:00:00Z",
            b"2024-00-01T00:00:00Z",
            b"2024-13-01T00:00:00Z",
            b"2024-01-00T00:00:00Z",
            b"2024-01-01T24:00:00Z",
            b"2024-01-01T00:60:00Z",
            b"2024-01-01T00:00:60Z",
            b"2024/01/01T00:00:00Z",
            b"2024-01-01X00:00:00Z",
            b"2024-01-01T00-00:00Z",
            b"2024-01-01T00:00:00Q",
        ] {
            assert_eq!(
                parse_timestamp64_iso8601(bad, TimeUnit::Microsecond, true),
                None,
                "expected None for {:?}",
                core::str::from_utf8(bad)
            );
        }

        assert_eq!(parse_decimal128_exact(b"123.45", 10, 2), Some(12345));
        assert_eq!(parse_decimal128_exact(b"-0.0500", 10, 2), Some(-5));
        assert_eq!(parse_decimal128_exact(b"1.5e2", 10, 2), Some(15000));
        assert_eq!(parse_decimal128_exact(b"12300", 10, -2), Some(123));
        assert_eq!(parse_decimal128_exact(b"1.234", 10, 2), None);
        assert_eq!(parse_decimal128_exact(b"10000000000", 10, 0), None);
        assert_eq!(parse_decimal128_exact(b"0.000", 1, 2), Some(0));
        assert_eq!(
            parse_decimal128_exact(b"0.0000000000000000000000000000000000000001e40", 10, 0),
            Some(1)
        );
        assert_eq!(
            parse_decimal128_exact(b"1.0000000000000000000000000000000000000001e40", 38, 0),
            None
        );
        assert_eq!(parse_decimal128_exact(b"1e99999999999999", 38, 0), None);
        assert_eq!(parse_decimal128_exact(b"1e-99999999999999", 38, 0), None);
    }

    #[cfg(feature = "fmt-csv")]
    #[test]
    fn bool_parsing() {
        assert_eq!(parse_bool(b"true"), Some(true));
        assert_eq!(parse_bool(b"TRUE"), Some(true));
        assert_eq!(parse_bool(b"True"), Some(true));
        assert_eq!(parse_bool(b"false"), Some(false));
        assert_eq!(parse_bool(b"FALSE"), Some(false));
        assert_eq!(parse_bool(b"False"), Some(false));
        assert_eq!(parse_bool(b"1"), Some(true));
        assert_eq!(parse_bool(b"0"), Some(false));
        assert_eq!(parse_bool(b"yes"), None);
        assert_eq!(parse_bool(b"2"), None);
        assert_eq!(parse_bool_word(b"1"), None);
        assert_eq!(parse_bool_word(b"TRUE"), Some(true));
    }
}
