//! Zero-dependency `no_std` UTC civil date/time math using Howard Hinnant's proleptic Gregorian
//! calendar algorithms, `strftime`/`strptime`, `extract`, `date_trunc`, `date_add`, `date_diff`,
//! and `INTERVAL` arithmetic.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::ir::FrameInterval;
use crate::model::columnar::{ColumnData, ColumnVector, LogicalType, ScalarValue, TimeUnit};

use super::{
    EvalContext, check_args_valid, eval_bytes_rows, eval_i32_rows, eval_i64_rows, mark_null,
    row_f64, row_i64, row_str,
};
use crate::engine::EngineError;
use crate::engine::filter::{ErrorPolicy, EvalErrorCode};
use crate::engine::unwrap_dict_type;

const MICROS_PER_SEC: i64 = 1_000_000;
const MICROS_PER_MIN: i64 = 60 * MICROS_PER_SEC;
const MICROS_PER_HOUR: i64 = 60 * MICROS_PER_MIN;
const MICROS_PER_DAY: i64 = 24 * MICROS_PER_HOUR;
const TS_US: LogicalType = LogicalType::Timestamp64 {
    unit: TimeUnit::Microsecond,
    tz_id: 0,
};

/// Howard Hinnant `days_from_civil` in full `i64` range (supports extreme years and month overflow).
#[inline]
#[must_use]
pub(crate) const fn days_from_civil_i64(year: i64, month: i64, day: i64) -> i64 {
    let adj_m = month - 1;
    let y = year + adj_m.div_euclid(12);
    let m = (adj_m.rem_euclid(12) + 1) as u32;
    let y1 = y as i128 - if m <= 2 { 1 } else { 0 };
    let era = if y1 >= 0 { y1 } else { y1 - 399 } / 400;
    let yoe = (y1 - era * 400) as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) as u64 + 2) / 5;
    (era * 146_097 + (yoe * 365 + yoe / 4 - yoe / 100 + doy) as i128 + day as i128 - 1 - 719_468)
        as i64
}

/// Howard Hinnant `civil_from_days` in full `i64` range without `i32` truncation.
#[inline]
#[must_use]
pub(crate) const fn civil_from_days_i64(z: i64) -> (i64, u32, u32) {
    let z = z as i128 + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    (
        (yoe as i128 + era * 400 + if m <= 2 { 1 } else { 0 }) as i64,
        m,
        d,
    )
}

/// Howard Hinnant `days_from_civil`: converts `(year, month, day)` into days since `1970-01-01`.
#[inline]
#[must_use]
pub const fn days_from_civil(year: i64, month: u32, day: u32) -> i32 {
    days_from_civil_i64(year, month as i64, day as i64) as i32
}

/// Howard Hinnant `civil_from_days`: converts days since `1970-01-01` into `(year, month, day)`.
#[inline]
#[must_use]
pub const fn civil_from_days(z: i32) -> (i64, u32, u32) {
    civil_from_days_i64(z as i64)
}

/// Day of week (`0 = Sun ..= 6 = Sat`) from `i64` days since `1970-01-01`.
#[inline]
#[must_use]
pub(crate) const fn weekday_from_days_i64(z: i64) -> u32 {
    (z as i128 + 4).rem_euclid(7) as u32
}

/// Day of week (`0 = Sun ..= 6 = Sat`) from days since `1970-01-01`.
#[inline]
#[must_use]
pub const fn weekday_from_days(z: i32) -> u32 {
    weekday_from_days_i64(z as i64)
}

const fn is_leap(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || y % 400 == 0
}

pub(crate) const fn days_in_month(y: i64, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap(y) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// 1-based day of year (`1..=366`).
#[inline]
#[must_use]
pub const fn day_of_year(year: i64, month: u32, day: u32) -> u32 {
    const CUM: [u32; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
    if month < 1 || month > 12 {
        return 0;
    }
    CUM[(month - 1) as usize] + day + if month > 2 && is_leap(year) { 1 } else { 0 }
}

/// ISO-8601 `(iso_year, iso_week)` (`1..=53`) computed in `i64` without `i32` truncation.
#[must_use]
pub(crate) const fn iso_week_i64(days: i64) -> (i64, u32) {
    let dow = weekday_from_days_i64(days);
    let thursday = days.saturating_add(4 - if dow == 0 { 7 } else { dow } as i64);
    let (ty, tm, td) = civil_from_days_i64(thursday);
    (ty, (day_of_year(ty, tm, td) - 1) / 7 + 1)
}

/// ISO-8601 week number (`1..=53`).
#[must_use]
pub const fn iso_week(days: i32) -> u32 {
    iso_week_i64(days as i64).1
}

#[inline]
pub(super) const fn ticks_to_us(ticks: i64, unit: TimeUnit) -> i64 {
    match unit {
        TimeUnit::Second => ticks.saturating_mul(1_000_000),
        TimeUnit::Millisecond => ticks.saturating_mul(1_000),
        TimeUnit::Microsecond => ticks,
        TimeUnit::Nanosecond => ticks.div_euclid(1_000),
    }
}

#[inline]
fn split_us(us: i64) -> (i32, u32, u32, u32, u32) {
    let (days, rem) = (
        us.div_euclid(MICROS_PER_DAY) as i32,
        us.rem_euclid(MICROS_PER_DAY),
    );
    let (h, rem) = ((rem / MICROS_PER_HOUR) as u32, rem % MICROS_PER_HOUR);
    let (m, rem) = ((rem / MICROS_PER_MIN) as u32, rem % MICROS_PER_MIN);
    (
        days,
        h,
        m,
        (rem / MICROS_PER_SEC) as u32,
        (rem % MICROS_PER_SEC) as u32,
    )
}

#[inline]
fn compose_us(days: i32, h: u32, m: u32, s: u32, micro: u32) -> i64 {
    i64::from(days)
        .saturating_mul(MICROS_PER_DAY)
        .saturating_add(i64::from(h).saturating_mul(MICROS_PER_HOUR))
        .saturating_add(i64::from(m).saturating_mul(MICROS_PER_MIN))
        .saturating_add(i64::from(s).saturating_mul(MICROS_PER_SEC))
        .saturating_add(i64::from(micro))
}

pub(super) fn format_iso_timestamp_us(us: i64) -> String {
    let (days, h, m, s, micro) = split_us(us);
    let (y, mo, d) = civil_from_days(days);
    let mut out = alloc::format!("{y:04}-{mo:02}-{d:02} {h:02}:{m:02}:{s:02}");
    if micro != 0 {
        let (mut frac, mut w) = (micro, 6usize);
        while frac % 10 == 0 && w > 1 {
            frac /= 10;
            w -= 1;
        }
        let _ = write!(out, ".{frac:0w$}");
    }
    out
}

fn parse_u32(b: &[u8]) -> Option<u32> {
    if b.is_empty() || !b.iter().all(u8::is_ascii_digit) {
        return None;
    }
    b.iter().try_fold(0u32, |v, &c| {
        v.checked_mul(10)?.checked_add(u32::from(c - b'0'))
    })
}

/// Parses ISO-8601 `YYYY-MM-DD` into `Date32` days since `1970-01-01`.
#[must_use]
pub fn parse_iso_date32(s: &str) -> Option<i32> {
    let b = s.trim().as_bytes();
    let (neg, rest) = b.strip_prefix(b"-").map_or((false, b), |r| (true, r));
    let d1 = rest.iter().position(|&c| c == b'-')?;
    let y = parse_u32(&rest[..d1])? as i64 * if neg { -1 } else { 1 };
    let after = &rest[d1 + 1..];
    let d2 = after.iter().position(|&c| c == b'-')?;
    let (mo, day) = (parse_u32(&after[..d2])?, parse_u32(&after[d2 + 1..])?);
    ((1..=12).contains(&mo) && day >= 1 && day <= days_in_month(y, mo))
        .then(|| days_from_civil(y, mo, day))
}

/// Parses ISO-8601 date or timestamp into UTC microseconds since epoch.
#[must_use]
pub fn parse_iso_timestamp_us(s: &str) -> Option<i64> {
    let s = s.trim();
    if let Some(d) = parse_iso_date32(s) {
        return Some(i64::from(d) * MICROS_PER_DAY);
    }
    let sep = s.find(['T', 't', ' '])?;
    let days = parse_iso_date32(&s[..sep])?;
    let (mut t, mut tz_sec) = (s[sep + 1..].trim(), 0i64);
    if let Some(st) = t.strip_suffix(['Z', 'z']) {
        t = st;
    } else if let Some(pos) = t.rfind(['+', '-']) {
        let (tz, used) = parse_tz_offset(&t[pos..], true)?;
        if pos + used != t.len() {
            return None;
        }
        (tz_sec, t) = (tz, &t[..pos]);
    }
    let (hms, frac) = t
        .find('.')
        .map_or((t, None), |dot| (&t[..dot], Some(&t[dot + 1..])));
    let mut parts = hms.split(':');
    let (h, m, sec) = (
        parse_u32(parts.next()?.as_bytes())?,
        parse_u32(parts.next()?.as_bytes())?,
        parts.next().map_or(Some(0), |x| parse_u32(x.as_bytes()))?,
    );
    if parts.next().is_some() || h > 23 || m > 59 || sec > 59 {
        return None;
    }
    let mut micro = 0u32;
    if let Some(f) = frac {
        if f.is_empty() || !f.bytes().all(|c| c.is_ascii_digit()) {
            return None;
        }
        let mut mul = 100_000u32;
        for c in f.bytes().take(6) {
            micro += u32::from(c - b'0') * mul;
            mul /= 10;
        }
    }
    Some(compose_us(days, h, m, sec, micro) - tz_sec * MICROS_PER_SEC)
}

/// Adds a [`FrameInterval`] to a UTC microsecond `Timestamp64`.
#[must_use]
pub fn add_interval_timestamp_us(us: i64, iv: FrameInterval) -> i64 {
    let (days, h, mi, s, micro) = split_us(us);
    let (y, m, d) = civil_from_days(days);
    let tm = y * 12 + i64::from(m - 1) + i64::from(iv.months);
    let (ny, nm) = (tm.div_euclid(12), (tm.rem_euclid(12) + 1) as u32);
    let ndays = days_from_civil(ny, nm, d.min(days_in_month(ny, nm))).saturating_add(iv.days);
    compose_us(ndays, h, mi, s, micro).saturating_add(iv.nanos / 1_000)
}

fn row_as_us(col: &ColumnVector<'_>, row: usize) -> Option<i64> {
    match col.slice_row_typed_scalar(row) {
        ScalarValue::Date32(d) => Some(i64::from(d) * MICROS_PER_DAY),
        ScalarValue::Timestamp64 { ticks, unit, .. } => Some(ticks_to_us(ticks, unit)),
        ScalarValue::Utf8(s) => parse_iso_timestamp_us(&s),
        _ => None,
    }
}

pub(super) fn eval_parse_date(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_i32_rows(a, c, p, LogicalType::Date32, |r| {
        match a[0].slice_row_typed_scalar(r) {
            ScalarValue::Date32(d) => Ok(d),
            ScalarValue::Timestamp64 { ticks, unit, .. } => {
                Ok(ticks_to_us(ticks, unit).div_euclid(MICROS_PER_DAY) as i32)
            }
            ScalarValue::Utf8(s) => parse_iso_date32(&s).ok_or(EvalErrorCode::InvalidCast),
            _ => Err(EvalErrorCode::InvalidCast),
        }
    })
}

pub(super) fn eval_parse_timestamp(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_i64_rows(a, c, p, TS_US, |r| {
        row_as_us(&a[0], r).ok_or(EvalErrorCode::InvalidCast)
    })
}

/// Broken-down UTC civil time shared between SQL `strftime`/`strptime` and jq `gmtime`/`strftime`/`strptime`.
#[derive(Clone, Copy)]
pub(crate) struct CivilTm {
    pub year: i64,
    pub month0: i64,
    pub mday: i64,
    pub hour: i64,
    pub min: i64,
    pub sec: f64,
    pub wday: i64,
    pub yday: i64,
    pub micro: u32,
}

pub(crate) fn epoch_secs_to_tm(secs: f64) -> CivilTm {
    let whole = libm::floor(secs) as i64;
    let (days, rem) = (whole.div_euclid(86_400), whole.rem_euclid(86_400));
    let (y, m, d) = civil_from_days_i64(days);
    CivilTm {
        year: y,
        month0: i64::from(m) - 1,
        mday: i64::from(d),
        hour: rem / 3600,
        min: (rem % 3600) / 60,
        sec: ((rem % 60) as f64) + (secs - whole as f64),
        wday: i64::from(weekday_from_days_i64(days)),
        yday: i64::from(day_of_year(y, m, d)) - 1,
        micro: 0,
    }
}

const SHORT_MON: [&str; 12] = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
];
const LONG_MON: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];
const SHORT_DAY: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const LONG_DAY: [&str; 7] = [
    "Sunday",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
];

pub(crate) fn format_strftime_tm(tm: &CivilTm, fmt: &str, jq_mode: bool) -> String {
    let mut out = String::with_capacity(fmt.len() + 16);
    let (b, mut i) = (fmt.as_bytes(), 0usize);
    let (m0, wd, h) = (
        tm.month0.clamp(0, 11) as usize,
        tm.wday.rem_euclid(7) as usize,
        tm.hour.clamp(0, 23),
    );
    let (h12, sec_i, doy) = (
        if h % 12 == 0 { 12 } else { h % 12 },
        libm::floor(tm.sec) as i64,
        tm.yday + 1,
    );
    let days = days_from_civil_i64(tm.year, (m0 + 1) as i64, tm.mday.clamp(1, 31));

    while i < b.len() {
        if b[i] != b'%' {
            let ch = fmt[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        let pct_start = i;
        i += 1;
        let (mut no_pad, mut space_pad, mut zero_pad, mut upper, mut swap_case) =
            (false, false, false, false, false);
        let mut width: Option<usize> = None;
        if jq_mode {
            while i < b.len() {
                match b[i] {
                    b'-' => no_pad = true,
                    b'_' => space_pad = true,
                    b'0' => zero_pad = true,
                    b'^' => upper = true,
                    b'#' => swap_case = true,
                    _ => break,
                }
                i += 1;
            }
            while i < b.len() && b[i].is_ascii_digit() {
                width = Some((width.unwrap_or(0) * 10 + usize::from(b[i] - b'0')).min(64));
                i += 1;
            }
        }
        if i >= b.len() {
            out.push_str(&fmt[pct_start..]);
            break;
        }
        let spec = b[i];
        i += 1;
        let mut piece = String::new();
        let pad_num = |buf: &mut String, val: i64, def_w: usize, def_pad: char| {
            let w = width.unwrap_or(def_w);
            let pad = if zero_pad {
                '0'
            } else if space_pad {
                ' '
            } else {
                def_pad
            };
            let _ = if no_pad && width.is_none() {
                write!(buf, "{val}")
            } else if pad == '0' {
                write!(buf, "{val:0w$}")
            } else {
                write!(buf, "{val:w$}")
            };
        };
        match spec {
            b'Y' => pad_num(&mut piece, tm.year, 4, '0'),
            b'y' => pad_num(&mut piece, tm.year.rem_euclid(100), 2, '0'),
            b'C' => pad_num(&mut piece, tm.year.div_euclid(100), 2, '0'),
            b'm' => pad_num(&mut piece, (m0 + 1) as i64, 2, '0'),
            b'd' => pad_num(&mut piece, tm.mday, 2, '0'),
            b'e' => pad_num(&mut piece, tm.mday, 2, ' '),
            b'H' => pad_num(&mut piece, h, 2, '0'),
            b'k' => pad_num(&mut piece, h, 2, ' '),
            b'I' => pad_num(&mut piece, h12, 2, '0'),
            b'l' => pad_num(&mut piece, h12, 2, ' '),
            b'M' => pad_num(&mut piece, tm.min, 2, '0'),
            b'S' => pad_num(&mut piece, sec_i, 2, '0'),
            b'f' if !jq_mode => pad_num(&mut piece, i64::from(tm.micro), 6, '0'),
            b'j' => pad_num(&mut piece, doy, 3, '0'),
            b'w' => pad_num(&mut piece, wd as i64, 1, '0'),
            b'u' => pad_num(&mut piece, if wd == 0 { 7 } else { wd as i64 }, 1, '0'),
            b'V' => pad_num(&mut piece, i64::from(iso_week_i64(days).1), 2, '0'),
            b'U' => pad_num(&mut piece, ((doy + 6 - wd as i64) / 7).max(0), 2, '0'),
            b'W' => {
                let mon_wd = if wd == 0 { 6 } else { wd as i64 - 1 };
                pad_num(&mut piece, ((doy + 6 - mon_wd) / 7).max(0), 2, '0');
            }
            b'G' | b'g' => {
                let ty = iso_week_i64(days).0;
                if spec == b'G' {
                    pad_num(&mut piece, ty, 4, '0');
                } else {
                    pad_num(&mut piece, ty.rem_euclid(100), 2, '0');
                }
            }
            b'a' => piece.push_str(SHORT_DAY[wd]),
            b'A' => piece.push_str(LONG_DAY[wd]),
            b'b' | b'h' => piece.push_str(SHORT_MON[m0]),
            b'B' => piece.push_str(LONG_MON[m0]),
            b'p' => piece.push_str(if h < 12 { "AM" } else { "PM" }),
            b'P' => piece.push_str(if h < 12 { "am" } else { "pm" }),
            b'F' => {
                let _ = write!(piece, "{:04}-{:02}-{:02}", tm.year, m0 + 1, tm.mday);
            }
            b'D' | b'x' => {
                let _ = write!(
                    piece,
                    "{:02}/{:02}/{:02}",
                    m0 + 1,
                    tm.mday,
                    tm.year.rem_euclid(100)
                );
            }
            b'T' | b'X' => {
                let _ = write!(piece, "{h:02}:{:02}:{sec_i:02}", tm.min);
            }
            b'R' => {
                let _ = write!(piece, "{h:02}:{:02}", tm.min);
            }
            b'r' => {
                let _ = write!(
                    piece,
                    "{h12:02}:{:02}:{sec_i:02} {}",
                    tm.min,
                    if h < 12 { "AM" } else { "PM" }
                );
            }
            b'c' => {
                let _ = write!(
                    piece,
                    "{} {} {:2} {h:02}:{:02}:{sec_i:02} {:04}",
                    SHORT_DAY[wd], SHORT_MON[m0], tm.mday, tm.min, tm.year
                );
            }
            b'z' => piece.push_str("+0000"),
            b'Z' => piece.push_str("UTC"),
            b's' => {
                let epoch = i128::from(days_from_civil_i64(tm.year, tm.month0 + 1, tm.mday))
                    * 86_400
                    + i128::from(h) * 3600
                    + i128::from(tm.min) * 60
                    + i128::from(sec_i);
                let _ = write!(piece, "{epoch}");
            }
            b'n' => piece.push('\n'),
            b't' => piece.push('\t'),
            b'%' => piece.push('%'),
            _ => {
                out.push_str(&fmt[pct_start..i]);
                continue;
            }
        }
        if upper {
            piece = piece.to_ascii_uppercase();
        } else if swap_case {
            piece = if matches!(spec, b'p' | b'Z') {
                piece.to_ascii_lowercase()
            } else {
                piece.to_ascii_uppercase()
            };
        }
        out.push_str(&piece);
    }
    out
}

fn format_strftime(us: i64, fmt: &str) -> String {
    let (days, h, mi, s, micro) = split_us(us);
    let (y, mo, d) = civil_from_days(days);
    let tm = CivilTm {
        year: y,
        month0: i64::from(mo) - 1,
        mday: i64::from(d),
        hour: i64::from(h),
        min: i64::from(mi),
        sec: f64::from(s),
        wday: i64::from(weekday_from_days(days)),
        yday: i64::from(day_of_year(y, mo, d)) - 1,
        micro,
    };
    format_strftime_tm(&tm, fmt, false)
}

pub(crate) fn parse_digits_i64(s: &str, max: usize) -> Option<(i64, usize)> {
    let b = s.as_bytes();
    let n = b
        .iter()
        .take(max)
        .take_while(|c| c.is_ascii_digit())
        .count();
    (n > 0)
        .then(|| {
            b[..n].iter().try_fold(0i64, |v, &c| {
                v.checked_mul(10)?.checked_add(i64::from(c - b'0'))
            })
        })?
        .map(|v| (v, n))
}

fn match_cal_name(rest: &str, short: &[&str], long: &[&str]) -> Option<(usize, usize)> {
    for (idx, (sh, lg)) in short.iter().zip(long).enumerate() {
        for cand in [lg, sh] {
            if rest.len() >= cand.len()
                && rest.is_char_boundary(cand.len())
                && rest[..cand.len()].eq_ignore_ascii_case(cand)
            {
                return Some((idx, cand.len()));
            }
        }
    }
    None
}

fn parse_ranged_i64(
    input: &str,
    ii: &mut usize,
    max: usize,
    lo: i64,
    hi: i64,
    trim_sp: bool,
) -> Option<i64> {
    if trim_sp {
        while input.as_bytes().get(*ii) == Some(&b' ') {
            *ii += 1;
        }
    }
    let (v, n) = parse_digits_i64(&input[*ii..], max)?;
    (lo..=hi).contains(&v).then(|| {
        *ii += n;
        v
    })
}

fn parse_tz_offset(rest: &str, allow_2digit: bool) -> Option<(i64, usize)> {
    if rest.starts_with(['Z', 'z']) {
        return Some((0, 1));
    }
    if !rest.starts_with(['+', '-']) {
        return None;
    }
    let sign = if rest.starts_with('-') { -1i64 } else { 1i64 };
    let after = &rest[1..];
    let (th, tm, used) = if after.len() >= 5 && after.as_bytes()[2] == b':' {
        (
            parse_digits_i64(&after[..2], 2)?.0,
            parse_digits_i64(&after[3..5], 2)?.0,
            6,
        )
    } else if after.len() >= 4 {
        (
            parse_digits_i64(&after[..2], 2)?.0,
            parse_digits_i64(&after[2..4], 2)?.0,
            5,
        )
    } else if allow_2digit && after.len() >= 2 {
        (parse_digits_i64(&after[..2], 2)?.0, 0, 3)
    } else {
        return None;
    };
    if th > 23 || tm > 59 {
        return None;
    }
    Some((sign * (th * 3600 + tm * 60), used))
}

pub(crate) fn parse_strptime_tm(input: &str, fmt: &str, jq_mode: bool) -> Option<CivilTm> {
    let (mut year, mut month0, mut mday, mut hour, mut min, mut sec, mut micro) = if jq_mode {
        (1900i64, 0i64, 0i64, 0i64, 0i64, 0i64, 0u32)
    } else {
        (1970i64, 0i64, 1i64, 0i64, 0i64, 0i64, 0u32)
    };
    let max_sec = if jq_mode { 60 } else { 59 };
    let (mut hour12, mut am_pm, mut doy_set, mut tz_sec, mut epoch) =
        (false, None, None, 0i64, None);
    let (fb, mut fi, mut ii) = (fmt.as_bytes(), 0usize, 0usize);

    while fi < fb.len() {
        if jq_mode && fb[fi].is_ascii_whitespace() {
            while fi < fb.len() && fb[fi].is_ascii_whitespace() {
                fi += 1;
            }
            while ii < input.len() && input.as_bytes()[ii].is_ascii_whitespace() {
                ii += 1;
            }
            continue;
        }
        if fb[fi] == b'%' && fi + 1 < fb.len() {
            let rest = &input[ii..];
            match fb[fi + 1] {
                b'Y' => {
                    let neg = jq_mode && rest.starts_with('-');
                    let (v, n) = parse_digits_i64(if neg { &rest[1..] } else { rest }, 4)?;
                    year = if neg { -v } else { v };
                    ii += n + usize::from(neg);
                }
                b'y' => {
                    let (v, n) = parse_digits_i64(rest, 2)?;
                    year = if v >= 69 { 1900 + v } else { 2000 + v };
                    ii += n;
                }
                b'm' => month0 = parse_ranged_i64(input, &mut ii, 2, 1, 12, false)? - 1,
                b'b' | b'B' | b'h' => {
                    let (m, n) = if jq_mode || fb[fi + 1] == b'h' {
                        match_cal_name(rest, &SHORT_MON, &LONG_MON)?
                    } else if fb[fi + 1] == b'b' {
                        match_cal_name(rest, &SHORT_MON, &SHORT_MON)?
                    } else {
                        match_cal_name(rest, &LONG_MON, &LONG_MON)?
                    };
                    month0 = m as i64;
                    ii += n;
                }
                b'a' | b'A' if jq_mode => {
                    let (_, n) = match_cal_name(rest, &SHORT_DAY, &LONG_DAY)?;
                    ii += n;
                }
                b'd' | b'e' => mday = parse_ranged_i64(input, &mut ii, 2, 1, 31, true)?,
                b'H' | b'k' => {
                    hour = parse_ranged_i64(input, &mut ii, 2, 0, 23, true)?;
                    hour12 = false;
                }
                b'I' | b'l' => {
                    hour = parse_ranged_i64(input, &mut ii, 2, 1, 12, true)?;
                    hour12 = true;
                }
                b'p' | b'P' => {
                    if rest.len() >= 2 && rest.is_char_boundary(2) {
                        am_pm = if rest[..2].eq_ignore_ascii_case("am") {
                            Some(false)
                        } else if rest[..2].eq_ignore_ascii_case("pm") {
                            Some(true)
                        } else {
                            return None;
                        };
                        ii += 2;
                    } else {
                        return None;
                    }
                }
                b'M' => min = parse_ranged_i64(input, &mut ii, 2, 0, 59, false)?,
                b'S' => sec = parse_ranged_i64(input, &mut ii, 2, 0, max_sec, false)?,
                b'f' if !jq_mode => {
                    let (v, n) = parse_digits_i64(rest, 6)?;
                    micro = u32::try_from(v)
                        .ok()?
                        .checked_mul(10u32.pow((6 - n) as u32))?;
                    ii += n;
                }
                b's' if !jq_mode => {
                    let neg = rest.starts_with('-');
                    let r2 = if neg { &rest[1..] } else { rest };
                    let n = r2.bytes().take_while(u8::is_ascii_digit).count();
                    if n == 0 {
                        return None;
                    }
                    let val: i64 = r2[..n].parse().ok()?;
                    epoch = Some(if neg { val.checked_neg()? } else { val });
                    ii += n + usize::from(neg);
                }
                b'j' => doy_set = Some(parse_ranged_i64(input, &mut ii, 3, 1, 366, false)?),
                b'F' | b'T' => {
                    let (sep, w1, hi1, hi2, hi3) = if fb[fi + 1] == b'F' {
                        ('-', 4, i64::MAX, 12, 31)
                    } else {
                        (':', 2, 23, 59, max_sec)
                    };
                    let (a, an) = parse_digits_i64(rest, w1)?;
                    let r1 = rest.get(an..)?.strip_prefix(sep)?;
                    let (b, bn) = parse_digits_i64(r1, 2)?;
                    let r2 = r1.get(bn..)?.strip_prefix(sep)?;
                    let (c, cn) = parse_digits_i64(r2, 2)?;
                    if fb[fi + 1] == b'F' {
                        if !(1..=hi2).contains(&b) || !(1..=hi3).contains(&c) {
                            return None;
                        }
                        (year, month0, mday) = (a, b - 1, c);
                    } else {
                        if a > hi1 || b > hi2 || c > hi3 {
                            return None;
                        }
                        (hour, min, sec, hour12) = (a, b, c, false);
                    }
                    ii += an + 1 + bn + 1 + cn;
                }
                b'z' => {
                    let (tz, used) = parse_tz_offset(rest, !jq_mode)?;
                    tz_sec = tz;
                    ii += used;
                }
                b'Z' => {
                    let n = rest.bytes().take_while(u8::is_ascii_alphabetic).count();
                    if jq_mode && n == 0 {
                        return None;
                    }
                    ii += n;
                }
                b'%' => {
                    if !rest.starts_with('%') {
                        return None;
                    }
                    ii += 1;
                }
                _ => return None,
            }
            fi += 2;
        } else {
            let (fch, ich) = (fmt[fi..].chars().next()?, input[ii..].chars().next()?);
            if fch != ich {
                return None;
            }
            fi += fch.len_utf8();
            ii += ich.len_utf8();
        }
    }
    if ii != input.len() {
        return None;
    }
    if let Some(es) = epoch {
        let mut tm = epoch_secs_to_tm(es as f64);
        tm.micro = micro;
        return Some(tm);
    }
    if let Some(is_pm) = am_pm {
        if hour12 {
            hour = match (hour, is_pm) {
                (12, false) => 0,
                (12, true) => 12,
                (v, true) => v + 12,
                (v, false) => v,
            };
        } else if !jq_mode {
            if is_pm && hour < 12 {
                hour += 12;
            } else if !is_pm && hour == 12 {
                hour = 0;
            }
        }
    }
    if let Some(doy) = doy_set {
        let max_doy = if is_leap(year) { 366 } else { 365 };
        if !jq_mode && doy > max_doy {
            return None;
        }
        let (y2, m2, d2) = civil_from_days_i64(days_from_civil_i64(year, 1, 1) + doy - 1);
        (year, month0, mday) = (y2, i64::from(m2) - 1, i64::from(d2));
    }
    if !jq_mode {
        let mo = (month0 + 1) as u32;
        if !(1..=12).contains(&mo)
            || mday <= 0
            || mday > i64::from(days_in_month(year, mo))
            || !(0..=23).contains(&hour)
            || !(0..=59).contains(&min)
            || !(0..=59).contains(&sec)
        {
            return None;
        }
    }
    let days = days_from_civil_i64(year, month0 + 1, mday);
    if tz_sec != 0 {
        let adj = days
            .saturating_mul(86_400)
            .saturating_add(hour * 3600 + min * 60 + sec - tz_sec);
        let mut tm = epoch_secs_to_tm(adj as f64);
        tm.micro = micro;
        return Some(tm);
    }
    let wday = if jq_mode && year == 1900 && month0 == 0 && mday == 0 {
        6
    } else {
        i64::from(weekday_from_days_i64(days))
    };
    let yday = if mday <= 0 {
        -1
    } else {
        i64::from(day_of_year(year, (month0 + 1) as u32, mday as u32)) - 1
    };
    Some(CivilTm {
        year,
        month0,
        mday,
        hour,
        min,
        sec: sec as f64,
        wday,
        yday,
        micro,
    })
}

fn parse_strptime(input: &str, fmt: &str) -> Option<i64> {
    let tm = parse_strptime_tm(input, fmt, false)?;
    let days = days_from_civil_i64(tm.year, tm.month0 + 1, tm.mday);
    days.checked_mul(MICROS_PER_DAY)?
        .checked_add(tm.hour * MICROS_PER_HOUR)?
        .checked_add(tm.min * MICROS_PER_MIN)?
        .checked_add((tm.sec as i64) * MICROS_PER_SEC)?
        .checked_add(i64::from(tm.micro))
}

pub(super) fn eval_strftime(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, LogicalType::Utf8, |r| {
        Ok(format_strftime(
            row_as_us(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?,
            row_str(&a[1], r).ok_or(EvalErrorCode::TypeMismatch)?,
        )
        .into_bytes())
    })
}

pub(super) fn eval_strptime(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_i64_rows(a, c, p, TS_US, |r| {
        let (s, f) = (
            row_str(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?,
            row_str(&a[1], r).ok_or(EvalErrorCode::TypeMismatch)?,
        );
        parse_strptime(s, f).ok_or(EvalErrorCode::InvalidCast)
    })
}

pub(super) fn eval_extract(
    args: &[ColumnVector<'_>],
    ctx: &EvalContext<'_>,
    policy: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    let is_epoch = match &args[0].data {
        ColumnData::Constant {
            value: ScalarValue::Utf8(s),
            ..
        } => s.eq_ignore_ascii_case("epoch"),
        _ => {
            ctx.row_count > 0
                && row_str(&args[0], 0).is_some_and(|s| s.eq_ignore_ascii_case("epoch"))
        }
    };
    if is_epoch {
        let (len, mut out, mut val_bm, mut abs_bm) =
            (ctx.row_count, Vec::with_capacity(ctx.row_count), None, None);
        for r in 0..len {
            if !check_args_valid(args, ctx, r, policy, &mut val_bm, &mut abs_bm)? {
                out.push(0.0);
            } else if let Some(us) = row_as_us(&args[1], r) {
                out.push(us as f64 / 1_000_000.0);
            } else {
                policy.record(r, EvalErrorCode::TypeMismatch)?;
                mark_null(&mut val_bm, len, r);
                out.push(0.0);
            }
        }
        return Ok(ColumnVector::with_validity_and_absent(
            LogicalType::Float64,
            ColumnData::FlatF64(out),
            val_bm,
            abs_bm,
        ));
    }
    eval_i64_rows(args, ctx, policy, LogicalType::Int64, |r| {
        let (part, us) = (
            row_str(&args[0], r).ok_or(EvalErrorCode::TypeMismatch)?,
            row_as_us(&args[1], r).ok_or(EvalErrorCode::TypeMismatch)?,
        );
        let ((days, h, mi, s, micro), dow) = (
            split_us(us),
            weekday_from_days(us.div_euclid(MICROS_PER_DAY) as i32),
        );
        let (y, mo, d) = civil_from_days(days);
        Ok(match part.to_ascii_lowercase().as_str() {
            "year" | "years" => y,
            "month" | "months" => i64::from(mo),
            "day" | "days" => i64::from(d),
            "hour" | "hours" => i64::from(h),
            "minute" | "minutes" => i64::from(mi),
            "second" | "seconds" => i64::from(s),
            "millisecond" | "milliseconds" => i64::from(s) * 1000 + i64::from(micro / 1000),
            "microsecond" | "microseconds" => i64::from(s) * 1_000_000 + i64::from(micro),
            "dow" | "dayofweek" => i64::from(dow),
            "isodow" => i64::from(if dow == 0 { 7 } else { dow }),
            "doy" | "dayofyear" => i64::from(day_of_year(y, mo, d)),
            "quarter" => i64::from((mo - 1) / 3 + 1),
            "week" => i64::from(iso_week(days)),
            "epoch" => us.div_euclid(MICROS_PER_SEC),
            "decade" => y / 10,
            "century" => (y - 1).div_euclid(100) + 1,
            "millennium" => (y - 1).div_euclid(1000) + 1,
            _ => return Err(EvalErrorCode::TypeMismatch),
        })
    })
}

fn finish_temporal(us_col: ColumnVector<'static>, as_date: bool) -> ColumnVector<'static> {
    if !as_date {
        return us_col;
    }
    let (val, abs) = (
        us_col.validity().cloned(),
        us_col.absent().cloned().map(alloc::boxed::Box::new),
    );
    let ColumnData::FlatI64(v) = us_col.data else {
        return us_col;
    };
    ColumnVector::with_validity_and_absent(
        LogicalType::Date32,
        ColumnData::FlatI32(
            v.into_iter()
                .map(|u| u.div_euclid(MICROS_PER_DAY) as i32)
                .collect(),
        ),
        val,
        abs,
    )
}

pub(super) fn eval_date_trunc(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    let as_date = unwrap_dict_type(&a[1].logical_type) == LogicalType::Date32;
    let col = eval_i64_rows(a, c, p, TS_US, |r| {
        let (part, us) = (
            row_str(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?,
            row_as_us(&a[1], r).ok_or(EvalErrorCode::TypeMismatch)?,
        );
        let (days, h, mi, s, micro) = split_us(us);
        let (y, mo, d) = civil_from_days(days);
        Ok(match part.to_ascii_lowercase().as_str() {
            "year" => i64::from(days_from_civil(y, 1, 1)) * MICROS_PER_DAY,
            "quarter" => i64::from(days_from_civil(y, ((mo - 1) / 3) * 3 + 1, 1)) * MICROS_PER_DAY,
            "month" => i64::from(days_from_civil(y, mo, 1)) * MICROS_PER_DAY,
            "week" => {
                let dow = weekday_from_days(days);
                i64::from(days - if dow == 0 { 6 } else { dow - 1 } as i32) * MICROS_PER_DAY
            }
            "day" => i64::from(days_from_civil(y, mo, d)) * MICROS_PER_DAY,
            "hour" => compose_us(days, h, 0, 0, 0),
            "minute" => compose_us(days, h, mi, 0, 0),
            "second" => compose_us(days, h, mi, s, 0),
            "millisecond" => compose_us(days, h, mi, s, (micro / 1000) * 1000),
            "microsecond" => us,
            _ => return Err(EvalErrorCode::TypeMismatch),
        })
    })?;
    Ok(finish_temporal(col, as_date))
}

#[inline]
const fn clamp_i32(v: i64) -> i32 {
    if v > i32::MAX as i64 {
        i32::MAX
    } else if v < i32::MIN as i64 {
        i32::MIN
    } else {
        v as i32
    }
}

fn interval_from_unit(unit: &str, cnt: i64) -> Option<FrameInterval> {
    Some(match unit.to_ascii_lowercase().as_str() {
        "year" | "years" => FrameInterval::from_months(clamp_i32(cnt.saturating_mul(12))),
        "quarter" | "quarters" => FrameInterval::from_months(clamp_i32(cnt.saturating_mul(3))),
        "month" | "months" => FrameInterval::from_months(clamp_i32(cnt)),
        "week" | "weeks" => FrameInterval::from_days(clamp_i32(cnt.saturating_mul(7))),
        "day" | "days" => FrameInterval::from_days(clamp_i32(cnt)),
        "hour" | "hours" => FrameInterval::from_nanos(cnt.saturating_mul(3_600_000_000_000)),
        "minute" | "minutes" => FrameInterval::from_nanos(cnt.saturating_mul(60_000_000_000)),
        "second" | "seconds" => FrameInterval::from_nanos(cnt.saturating_mul(1_000_000_000)),
        "millisecond" | "milliseconds" => FrameInterval::from_nanos(cnt.saturating_mul(1_000_000)),
        "microsecond" | "microseconds" => FrameInterval::from_nanos(cnt.saturating_mul(1_000)),
        "nanosecond" | "nanoseconds" => FrameInterval::from_nanos(cnt),
        _ => return None,
    })
}

pub(super) fn eval_date_add(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    if a.len() == 2 {
        return eval_interval_arith(a, c, p, false);
    }
    let as_date = unwrap_dict_type(&a[2].logical_type) == LogicalType::Date32;
    let col = eval_i64_rows(a, c, p, TS_US, |r| {
        let iv = interval_from_unit(
            row_str(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?,
            row_i64(&a[1], r).ok_or(EvalErrorCode::TypeMismatch)?,
        )
        .ok_or(EvalErrorCode::TypeMismatch)?;
        Ok(add_interval_timestamp_us(
            row_as_us(&a[2], r).ok_or(EvalErrorCode::TypeMismatch)?,
            iv,
        ))
    })?;
    Ok(finish_temporal(col, as_date))
}

pub(super) fn eval_interval_add(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_interval_arith(a, c, p, false)
}
pub(super) fn eval_interval_sub(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_interval_arith(a, c, p, true)
}

fn eval_interval_arith(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
    sub: bool,
) -> Result<ColumnVector<'static>, EngineError> {
    let raw_iv = c.intervals.get(1).copied().flatten();
    let as_date = unwrap_dict_type(&a[0].logical_type) == LogicalType::Date32
        && raw_iv.is_none_or(|iv| iv.nanos == 0);
    let valid_args = if raw_iv.is_some() { &a[..1] } else { a };
    let col = eval_i64_rows(valid_args, c, p, TS_US, |r| {
        let us = row_as_us(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?;
        let mut iv = raw_iv
            .or_else(|| row_i64(&a[1], r).map(|d| FrameInterval::from_days(clamp_i32(d))))
            .ok_or(EvalErrorCode::TypeMismatch)?;
        if sub {
            iv = FrameInterval::new(
                iv.months.saturating_neg(),
                iv.days.saturating_neg(),
                iv.nanos.saturating_neg(),
            );
        }
        Ok(add_interval_timestamp_us(us, iv))
    })?;
    Ok(finish_temporal(col, as_date))
}

pub(super) fn eval_date_diff(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_i64_rows(a, c, p, LogicalType::Int64, |r| {
        let (unit, ua, ub) = (
            row_str(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?,
            row_as_us(&a[1], r).ok_or(EvalErrorCode::TypeMismatch)?,
            row_as_us(&a[2], r).ok_or(EvalErrorCode::TypeMismatch)?,
        );
        let (da, db) = (
            ua.div_euclid(MICROS_PER_DAY) as i32,
            ub.div_euclid(MICROS_PER_DAY) as i32,
        );
        let ((ya, ma, _), (yb, mb, _)) = (civil_from_days(da), civil_from_days(db));
        let day_diff = i64::from(db) - i64::from(da);
        Ok(match unit.to_ascii_lowercase().as_str() {
            "year" | "years" => yb.saturating_sub(ya),
            "quarter" | "quarters" => (yb.saturating_mul(4) + i64::from((mb - 1) / 3))
                .saturating_sub(ya.saturating_mul(4) + i64::from((ma - 1) / 3)),
            "month" | "months" => (yb.saturating_mul(12) + i64::from(mb))
                .saturating_sub(ya.saturating_mul(12) + i64::from(ma)),
            "week" | "weeks" => day_diff / 7,
            "day" | "days" => day_diff,
            "hour" | "hours" => ub
                .div_euclid(MICROS_PER_HOUR)
                .saturating_sub(ua.div_euclid(MICROS_PER_HOUR)),
            "minute" | "minutes" => ub
                .div_euclid(MICROS_PER_MIN)
                .saturating_sub(ua.div_euclid(MICROS_PER_MIN)),
            "second" | "seconds" => ub
                .div_euclid(MICROS_PER_SEC)
                .saturating_sub(ua.div_euclid(MICROS_PER_SEC)),
            "millisecond" | "milliseconds" => {
                ub.div_euclid(1_000).saturating_sub(ua.div_euclid(1_000))
            }
            "microsecond" | "microseconds" => ub.saturating_sub(ua),
            _ => return Err(EvalErrorCode::TypeMismatch),
        })
    })
}

pub(super) fn eval_to_timestamp(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_i64_rows(a, c, p, TS_US, |r| {
        let secs = row_f64(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?;
        if !secs.is_finite() {
            return Err(EvalErrorCode::InvalidCast);
        }
        let us = libm::round(secs * 1_000_000.0);
        if !us.is_finite() || us < (i64::MIN as f64) || us >= (i64::MAX as f64) {
            return Err(EvalErrorCode::InvalidCast);
        }
        Ok(us as i64)
    })
}

pub(super) fn eval_make_date(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_i32_rows(a, c, p, LogicalType::Date32, |r| {
        let (y, m, d) = (
            row_i64(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?,
            row_i64(&a[1], r).ok_or(EvalErrorCode::TypeMismatch)?,
            row_i64(&a[2], r).ok_or(EvalErrorCode::TypeMismatch)?,
        );
        if !(1..=12).contains(&m) || d < 1 || d > i64::from(days_in_month(y, m as u32)) {
            return Err(EvalErrorCode::InvalidCast);
        }
        Ok(days_from_civil(y, m as u32, d as u32))
    })
}

pub(super) fn eval_make_timestamp(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_i64_rows(a, c, p, TS_US, |r| {
        let (y, m, d, h, mi, sf) = (
            row_i64(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?,
            row_i64(&a[1], r).ok_or(EvalErrorCode::TypeMismatch)?,
            row_i64(&a[2], r).ok_or(EvalErrorCode::TypeMismatch)?,
            row_i64(&a[3], r).ok_or(EvalErrorCode::TypeMismatch)?,
            row_i64(&a[4], r).ok_or(EvalErrorCode::TypeMismatch)?,
            row_f64(&a[5], r).ok_or(EvalErrorCode::TypeMismatch)?,
        );
        if !sf.is_finite() || !(0.0..60.0).contains(&sf) {
            return Err(EvalErrorCode::InvalidCast);
        }
        let sec_floor = libm::floor(sf) as i64;
        let mut micro = libm::round((sf - libm::floor(sf)) * 1_000_000.0) as i64;
        let mut carry_sec = 0i64;
        if micro == 1_000_000 {
            micro = 0;
            carry_sec = 1;
        }
        if !(1..=12).contains(&m)
            || d < 1
            || d > i64::from(days_in_month(y, m as u32))
            || !(0..=23).contains(&h)
            || !(0..=59).contains(&mi)
            || !(0..=59).contains(&sec_floor)
            || !(0..=999_999).contains(&micro)
        {
            return Err(EvalErrorCode::InvalidCast);
        }
        Ok(compose_us(
            days_from_civil(y, m as u32, d as u32),
            h as u32,
            mi as u32,
            sec_floor as u32,
            micro as u32,
        )
        .saturating_add(carry_sec * MICROS_PER_SEC))
    })
}
