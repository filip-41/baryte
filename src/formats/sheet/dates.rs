//! Proleptic Gregorian calendar, Excel 1900/1904 serial date conversion, and ISO-8601 parsing.
//!
//! All routines are `no_std + alloc`, allocation-free on hot paths, and use Howard Hinnant's
//! Euclidean civil-calendar identity.

#![forbid(unsafe_code)]

use alloc::format;
use alloc::string::String;

use super::CellValue;

const EXCEL_1900_EPOCH_DAYS: i64 = -25_568;
const EXCEL_1904_EPOCH_DAYS: i64 = -24_107;
pub(crate) const MICROS_PER_DAY: i64 = 86_400_000_000;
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
    crate::model::write::civil_from_days_i64(z)
}

#[inline]
const fn days_in_month(y: i64, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => 28 + ((y % 4 == 0 && y % 100 != 0) || y % 400 == 0) as u32,
        _ => 0,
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
    let whole = libm::floor(serial) as i64;
    let unix_days = if date_1904 {
        EXCEL_1904_EPOCH_DAYS.checked_add(whole)?
    } else {
        EXCEL_1900_EPOCH_DAYS.checked_add(whole - i64::from(whole >= 60))?
    };
    i32::try_from(unix_days).ok()
}

/// Converts an Excel serial date-time number into UTC microseconds since `1970-01-01T00:00:00`.
#[inline]
#[must_use]
pub(super) fn excel_serial_to_timestamp_us(serial: f64, date_1904: bool) -> Option<i64> {
    if !serial.is_finite() {
        return None;
    }
    let whole = libm::floor(serial);
    let days = i64::from(excel_serial_to_date32(whole, date_1904)?);
    let frac_us = libm::round((serial - whole) * (MICROS_PER_DAY as f64)) as i64;
    days.checked_mul(MICROS_PER_DAY)?.checked_add(frac_us)
}

/// Converts Unix epoch days (`Date32`) to an Excel serial number (1900 or 1904 epoch).
#[inline]
#[must_use]
pub(super) fn date32_to_excel_serial(days: i32, date_1904: bool) -> f64 {
    let d = i64::from(days);
    if date_1904 {
        return (d - EXCEL_1904_EPOCH_DAYS) as f64;
    }
    let serial = d - EXCEL_1900_EPOCH_DAYS;
    (serial + i64::from(serial >= 60)) as f64
}

/// Converts UTC microseconds since `1970-01-01` to an Excel serial number (1900 or 1904 epoch).
#[inline]
#[must_use]
pub(super) fn timestamp_us_to_excel_serial(us: i64, date_1904: bool) -> f64 {
    let (days, rem) = (us.div_euclid(MICROS_PER_DAY), us.rem_euclid(MICROS_PER_DAY));
    date32_to_excel_serial(days as i32, date_1904) + (rem as f64) / (MICROS_PER_DAY as f64)
}

fn parse_ascii_digits(bytes: &[u8]) -> Option<i64> {
    (!bytes.is_empty()).then_some(())?;
    bytes.iter().try_fold(0i64, |acc, &b| {
        b.is_ascii_digit()
            .then(|| acc.checked_mul(10)?.checked_add(i64::from(b - b'0')))
            .flatten()
    })
}

/// Parses an ISO-8601 date (`YYYY-MM-DD`) or timestamp (`YYYY-MM-DD[T ]HH:MM:SS[.frac][Z|±HH:MM]`)
/// into [`CellValue::Date`] or [`CellValue::Timestamp`].
#[must_use]
pub(super) fn parse_iso_date_or_datetime(s: &str) -> Option<CellValue> {
    let b = s.as_bytes();
    if b.len() < 10 || b[4] != b'-' || b[7] != b'-' {
        return None;
    }
    let (y, m, d) = (
        parse_ascii_digits(&b[0..4])?,
        parse_ascii_digits(&b[5..7])? as u32,
        parse_ascii_digits(&b[8..10])? as u32,
    );
    if !(1..=12).contains(&m) || d == 0 || d > days_in_month(y, m) {
        return None;
    }
    let days = days_from_civil(y, m, d);
    if b.len() == 10 {
        return i32::try_from(days).ok().map(CellValue::Date);
    }
    if !matches!(b[10], b'T' | b't' | b' ') || b.len() < 19 || b[13] != b':' || b[16] != b':' {
        return None;
    }
    let (hh, mm, ss) = (
        parse_ascii_digits(&b[11..13])?,
        parse_ascii_digits(&b[14..16])?,
        parse_ascii_digits(&b[17..19])?,
    );
    if hh > 23 || mm > 59 || ss > 59 {
        return None;
    }
    let (mut pos, mut frac_us) = (19usize, 0i64);
    if b.get(pos) == Some(&b'.') {
        pos += 1;
        let (fstart, mut scale) = (pos, 100_000i64);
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
    let tz_offset_secs = match &b[pos..] {
        b"" | b"Z" | b"z" => 0,
        rest if (rest[0] == b'+' || rest[0] == b'-') && rest.len() >= 3 => {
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
            sign * (oh * 3600 + om * 60)
        }
        _ => return None,
    };
    let total_secs = days
        .checked_mul(86_400)?
        .checked_add(hh * 3600 + mm * 60 + ss)?
        .checked_sub(tz_offset_secs)?;
    Some(CellValue::Timestamp(
        total_secs.checked_mul(1_000_000)?.checked_add(frac_us)?,
    ))
}

/// Formats Unix epoch days (`Date32`) as `YYYY-MM-DD`.
#[must_use]
pub(super) fn format_date32_iso(days: i32) -> String {
    let (y, m, d) = civil_from_days(i64::from(days));
    if y < 0 {
        format!("-{:04}-{m:02}-{d:02}", -y)
    } else {
        format!("{y:04}-{m:02}-{d:02}")
    }
}

/// Formats UTC microseconds since Unix epoch as `YYYY-MM-DDTHH:MM:SS[.ffffff]`.
#[must_use]
pub(super) fn format_timestamp_us_iso(us: i64) -> String {
    let (days, rem_us) = (us.div_euclid(MICROS_PER_DAY), us.rem_euclid(MICROS_PER_DAY));
    let (secs, sub_us) = (rem_us / 1_000_000, rem_us % 1_000_000);
    let (hh, mm, ss) = (secs / 3600, (secs % 3600) / 60, secs % 60);
    let date = format_date32_iso(days as i32);
    if sub_us == 0 {
        format!("{date}T{hh:02}:{mm:02}:{ss:02}")
    } else {
        let frac = format!("{sub_us:06}");
        format!(
            "{date}T{hh:02}:{mm:02}:{ss:02}.{}",
            frac.trim_end_matches('0')
        )
    }
}

/// Outcome of parsing an ODF ISO-8601 duration (`[-]PT...`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum OdsDuration {
    /// Valid finite duration in fractional days.
    Days(f64),
    /// Syntactically valid duration whose numeric magnitude overflowed `f64`.
    Overflow,
    /// Not a valid ODF ISO-8601 duration string.
    Invalid,
}

/// Parses an ODF ISO-8601 duration (`[-]PT[H]H[M]M[S[.f]]S`), distinguishing numeric overflow
/// from malformed syntax.
#[must_use]
pub(crate) fn parse_ods_time_duration_days_checked(s: &str) -> OdsDuration {
    let (neg, b) = s
        .as_bytes()
        .strip_prefix(b"-")
        .map_or((false, s.as_bytes()), |r| (true, r));
    if !b.starts_with(b"P") {
        return OdsDuration::Invalid;
    }
    let (mut i, mut in_time, mut total_secs, mut saw_any) = (1usize, false, 0.0f64, false);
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
            return OdsDuration::Invalid;
        }
        let Ok(num_str) = core::str::from_utf8(&b[start..i]) else {
            return OdsDuration::Invalid;
        };
        let Ok(val) = (if num_str.contains(',') {
            num_str.replace(',', ".").parse::<f64>()
        } else {
            num_str.parse::<f64>()
        }) else {
            return OdsDuration::Invalid;
        };
        let scale = match (in_time, b[i]) {
            (false, b'D') => SECS_PER_DAY,
            (true, b'H') => 3600.0,
            (true, b'M') => 60.0,
            (true, b'S') => 1.0,
            _ => return OdsDuration::Invalid,
        };
        total_secs += val * scale;
        i += 1;
        saw_any = true;
    }
    if !saw_any {
        return OdsDuration::Invalid;
    }
    let days = if neg { -total_secs } else { total_secs } / SECS_PER_DAY;
    if days.is_finite() {
        OdsDuration::Days(days)
    } else {
        OdsDuration::Overflow
    }
}

/// Parses an ODF ISO-8601 duration (`[-]PT[H]H[M]M[S[.f]]S`) into fractional days (matching Excel
/// time serial representation).
#[must_use]
pub fn parse_ods_time_duration_days(s: &str) -> Option<f64> {
    match parse_ods_time_duration_days_checked(s) {
        OdsDuration::Days(d) => Some(d),
        OdsDuration::Overflow | OdsDuration::Invalid => None,
    }
}
