//! Proleptic Gregorian calendar, Excel 1900/1904 serial date conversion, and ISO-8601 parsing.
//!
//! All routines are `no_std + alloc`, allocation-free on hot paths, and use Howard Hinnant's
//! Euclidean civil-calendar identity.

#![forbid(unsafe_code)]

use alloc::format;
use alloc::string::String;

use super::CellValue;

/// Days from Unix epoch (`1970-01-01`) to `1899-12-31` (`-25_568`).
const EXCEL_1900_EPOCH_DAYS: i64 = -25_568;
/// Days from Unix epoch (`1970-01-01`) to `1904-01-01` (`-24_107`).
const EXCEL_1904_EPOCH_DAYS: i64 = -24_107;
/// Microseconds in one 24-hour day.
pub(crate) const MICROS_PER_DAY: i64 = 86_400_000_000;
/// Seconds in one 24-hour day.
pub(crate) const SECS_PER_DAY: f64 = 86_400.0;

/// Converts a proleptic Gregorian civil date `(year, month 1..=12, day 1..=31)` to days since
/// `1970-01-01`.
#[inline]
#[must_use]
pub const fn days_from_civil(mut y: i64, m: u32, d: u32) -> i64 {
    if m <= 2 {
        y -= 1;
    }
    let era = y.div_euclid(400);
    let yoe = (y - era * 400) as u64;
    let mp = if m > 2 { m - 3 } else { m + 9 } as u64;
    let doy = (153 * mp + 2) / 5 + (d as u64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

/// Converts days since `1970-01-01` to proleptic Gregorian `(year, month 1..=12, day 1..=31)`.
#[inline]
#[must_use]
pub const fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let mut y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    if m <= 2 {
        y += 1;
    }
    (y, m as u32, d as u32)
}

#[inline]
const fn is_leap_year(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || y % 400 == 0
}

#[inline]
const fn days_in_month(y: i64, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(y) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Pure `no_std` IEEE-754 `floor(f64)`.
#[inline]
#[must_use]
pub(crate) fn f64_floor(x: f64) -> f64 {
    let t = f64_trunc(x);
    if x < t { t - 1.0 } else { t }
}

/// Pure `no_std` IEEE-754 `ceil(f64)`.
#[inline]
#[must_use]
pub(crate) fn f64_ceil(x: f64) -> f64 {
    let t = f64_trunc(x);
    if x > t { t + 1.0 } else { t }
}

/// Pure `no_std` IEEE-754 `trunc(f64)`.
#[inline]
#[must_use]
pub(crate) fn f64_trunc(x: f64) -> f64 {
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7FF) as i32 - 1023;
    if exp >= 52 {
        return x;
    }
    if exp < 0 {
        return f64::from_bits(bits & (1u64 << 63));
    }
    let frac_mask = (1u64 << (52 - exp)) - 1;
    f64::from_bits(bits & !frac_mask)
}

/// Pure `no_std` IEEE-754 round-half-away-from-zero (`round(f64)`).
#[inline]
#[must_use]
pub(crate) fn f64_round(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    if x >= 0.0 {
        f64_floor(x + 0.5)
    } else {
        f64_ceil(x - 0.5)
    }
}

/// Converts an Excel serial day number into Unix epoch days (`Date32`).
///
/// In 1900 mode, accounts for Lotus 1-2-3's fictitious `1900-02-29` (serial `60`):
/// serial `1` = `1900-01-01`, serial `59` = `1900-02-28`, serial `61` = `1900-03-01`.
/// In 1904 mode, serial `0` = `1904-01-01`.
#[inline]
#[must_use]
pub fn excel_serial_to_date32(serial: f64, date_1904: bool) -> Option<i32> {
    if !serial.is_finite() {
        return None;
    }
    let whole = f64_floor(serial) as i64;
    let unix_days = if date_1904 {
        EXCEL_1904_EPOCH_DAYS.checked_add(whole)?
    } else if whole >= 60 {
        // Serial 61 = 1900-03-01 => 1899-12-31 + 60 days.
        EXCEL_1900_EPOCH_DAYS.checked_add(whole - 1)?
    } else {
        // Serial 1 = 1900-01-01 => 1899-12-31 + 1 day.
        EXCEL_1900_EPOCH_DAYS.checked_add(whole)?
    };
    i32::try_from(unix_days).ok()
}

/// Converts an Excel serial date-time number into UTC microseconds since `1970-01-01T00:00:00`.
#[inline]
#[must_use]
pub fn excel_serial_to_timestamp_us(serial: f64, date_1904: bool) -> Option<i64> {
    if !serial.is_finite() {
        return None;
    }
    let whole = f64_floor(serial);
    let frac = serial - whole;
    let days = i64::from(excel_serial_to_date32(whole, date_1904)?);
    let frac_us = f64_round(frac * (MICROS_PER_DAY as f64)) as i64;
    days.checked_mul(MICROS_PER_DAY)?.checked_add(frac_us)
}

/// Converts Unix epoch days (`Date32`) to an Excel serial number (1900 or 1904 epoch).
#[inline]
#[must_use]
pub fn date32_to_excel_serial(days: i32, date_1904: bool) -> f64 {
    let d = i64::from(days);
    if date_1904 {
        (d - EXCEL_1904_EPOCH_DAYS) as f64
    } else {
        let mut serial = d - EXCEL_1900_EPOCH_DAYS;
        // Dates on or after 1900-03-01 (`days >= -25_508`) add +1 for fictitious 1900-02-29.
        if serial >= 60 {
            serial += 1;
        }
        serial as f64
    }
}

/// Converts UTC microseconds since `1970-01-01` to an Excel serial number (1900 or 1904 epoch).
#[inline]
#[must_use]
pub fn timestamp_us_to_excel_serial(us: i64, date_1904: bool) -> f64 {
    let days = us.div_euclid(MICROS_PER_DAY);
    let rem = us.rem_euclid(MICROS_PER_DAY);
    let base = date32_to_excel_serial(days as i32, date_1904);
    base + (rem as f64) / (MICROS_PER_DAY as f64)
}

fn parse_ascii_digits(bytes: &[u8]) -> Option<i64> {
    if bytes.is_empty() {
        return None;
    }
    let mut acc = 0i64;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add(i64::from(b - b'0'))?;
    }
    Some(acc)
}

/// Parses an ISO-8601 date (`YYYY-MM-DD`) or timestamp (`YYYY-MM-DD[T ]HH:MM:SS[.frac][Z|±HH:MM]`)
/// into [`CellValue::Date`] or [`CellValue::Timestamp`].
#[must_use]
pub fn parse_iso_date_or_datetime(s: &str) -> Option<CellValue> {
    let b = s.as_bytes();
    if b.len() < 10 || b[4] != b'-' || b[7] != b'-' {
        return None;
    }
    let y = parse_ascii_digits(&b[0..4])?;
    let m = parse_ascii_digits(&b[5..7])? as u32;
    let d = parse_ascii_digits(&b[8..10])? as u32;
    if !(1..=12).contains(&m) || d == 0 || d > days_in_month(y, m) {
        return None;
    }
    let days = days_from_civil(y, m, d);
    if b.len() == 10 {
        return i32::try_from(days).ok().map(CellValue::Date);
    }
    if b[10] != b'T' && b[10] != b't' && b[10] != b' ' {
        return None;
    }
    if b.len() < 19 || b[13] != b':' || b[16] != b':' {
        return None;
    }
    let hh = parse_ascii_digits(&b[11..13])?;
    let mm = parse_ascii_digits(&b[14..16])?;
    let ss = parse_ascii_digits(&b[17..19])?;
    if hh > 23 || mm > 59 || ss > 59 {
        return None;
    }
    let mut pos = 19usize;
    let mut frac_us = 0i64;
    if pos < b.len() && b[pos] == b'.' {
        pos += 1;
        let fstart = pos;
        let mut scale = 100_000i64;
        while pos < b.len() && b[pos].is_ascii_digit() {
            if scale > 0 {
                frac_us += i64::from(b[pos] - b'0') * scale;
                scale /= 10;
            }
            pos += 1;
        }
        if pos == fstart {
            return None;
        }
    }
    let mut tz_offset_secs = 0i64;
    if pos < b.len() {
        let rest = &b[pos..];
        if rest == b"Z" || rest == b"z" {
            // UTC
        } else if (rest[0] == b'+' || rest[0] == b'-') && rest.len() >= 3 {
            let sign = if rest[0] == b'-' { -1 } else { 1 };
            let oh = parse_ascii_digits(&rest[1..3])?;
            let om = match rest.len() {
                3 => 0,
                5 => parse_ascii_digits(&rest[3..5])?,
                6 if rest[3] == b':' => parse_ascii_digits(&rest[4..6])?,
                _ => return None,
            };
            if oh > 23 || om > 59 {
                return None;
            }
            tz_offset_secs = sign * (oh * 3600 + om * 60);
        } else {
            return None;
        }
    }
    let total_secs = days
        .checked_mul(86_400)?
        .checked_add(hh * 3600 + mm * 60 + ss)?
        .checked_sub(tz_offset_secs)?;
    let us = total_secs.checked_mul(1_000_000)?.checked_add(frac_us)?;
    Some(CellValue::Timestamp(us))
}

/// Formats Unix epoch days (`Date32`) as `YYYY-MM-DD`.
#[must_use]
pub fn format_date32_iso(days: i32) -> String {
    let (y, m, d) = civil_from_days(i64::from(days));
    if y < 0 {
        format!("-{:04}-{m:02}-{d:02}", -y)
    } else {
        format!("{y:04}-{m:02}-{d:02}")
    }
}

/// Formats UTC microseconds since Unix epoch as `YYYY-MM-DDTHH:MM:SS[.ffffff]`.
#[must_use]
pub fn format_timestamp_us_iso(us: i64) -> String {
    let days = us.div_euclid(MICROS_PER_DAY);
    let rem_us = us.rem_euclid(MICROS_PER_DAY);
    let secs = rem_us / 1_000_000;
    let sub_us = rem_us % 1_000_000;
    let hh = secs / 3600;
    let mm = (secs % 3600) / 60;
    let ss = secs % 60;
    let date = format_date32_iso(days as i32);
    if sub_us == 0 {
        format!("{date}T{hh:02}:{mm:02}:{ss:02}")
    } else {
        let mut frac = format!("{sub_us:06}");
        while frac.ends_with('0') {
            frac.pop();
        }
        format!("{date}T{hh:02}:{mm:02}:{ss:02}.{frac}")
    }
}

/// Parses an ODF ISO-8601 duration (`[-]PT[H]H[M]M[S[.f]]S`) into fractional days (matching Excel
/// time serial representation).
#[must_use]
pub fn parse_ods_time_duration_days(s: &str) -> Option<f64> {
    let mut b = s.as_bytes();
    let neg = if b.first() == Some(&b'-') {
        b = &b[1..];
        true
    } else {
        false
    };
    if !b.starts_with(b"PT") && !b.starts_with(b"P") {
        return None;
    }
    let mut i = 1usize;
    let mut in_time = false;
    let mut total_secs = 0.0f64;
    let mut saw_any = false;
    while i < b.len() {
        if b[i] == b'T' {
            in_time = true;
            i += 1;
            continue;
        }
        let start = i;
        while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.' || b[i] == b',') {
            i += 1;
        }
        if i == start || i >= b.len() {
            return None;
        }
        let num_str = core::str::from_utf8(&b[start..i]).ok()?;
        let val: f64 = if num_str.contains(',') {
            num_str.replace(',', ".").parse().ok()?
        } else {
            num_str.parse().ok()?
        };
        let unit = b[i];
        i += 1;
        saw_any = true;
        match (in_time, unit) {
            (false, b'D') => total_secs += val * SECS_PER_DAY,
            (true, b'H') => total_secs += val * 3600.0,
            (true, b'M') => total_secs += val * 60.0,
            (true, b'S') => total_secs += val,
            _ => return None,
        }
    }
    if !saw_any {
        return None;
    }
    let days = total_secs / SECS_PER_DAY;
    Some(if neg { -days } else { days })
}
