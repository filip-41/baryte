//! Zero-dependency `no_std` UTC civil date/time math using Howard Hinnant's proleptic Gregorian
//! calendar algorithms, `strftime`/`strptime`, `extract`, `date_trunc`, `date_add`, `date_diff`,
//! and `INTERVAL` arithmetic.

use alloc::string::String;
use core::fmt::Write as _;

use crate::ir::FrameInterval;
use crate::model::columnar::parse_num::{parse_date32_ymd, parse_timestamp64_iso8601};
use crate::model::columnar::{ColumnData, ColumnVector, LogicalType, ScalarValue, TimeUnit};
use crate::model::write::civil_from_days_i64;

use super::{
    EvalContext, RowState, eval_bytes_rows, eval_flat_rows, eval_i32_rows, eval_i64_rows, req_f64,
    req_i64, req_str, row_i64, row_state, row_str,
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

/// Howard Hinnant `days_from_civil` in full `i128` range (zero overflow for any `i64` inputs).
#[inline]
#[must_use]
const fn days_from_civil_i128(year: i64, month: i64, day: i64) -> i128 {
    let adj_m = month as i128 - 1;
    let y = year as i128 + adj_m.div_euclid(12);
    let m = (adj_m.rem_euclid(12) + 1) as u32;
    let y1 = y - if m <= 2 { 1 } else { 0 };
    let era = if y1 >= 0 { y1 } else { y1 - 399 } / 400;
    let yoe = (y1 - era * 400) as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) as u64 + 2) / 5;
    era * 146_097 + (yoe * 365 + yoe / 4 - yoe / 100 + doy) as i128 + day as i128 - 1 - 719_468
}

#[inline]
const fn clamp_i32(d: i128) -> i32 {
    if d > i32::MAX as i128 {
        i32::MAX
    } else if d < i32::MIN as i128 {
        i32::MIN
    } else {
        d as i32
    }
}

/// Checked conversion of `(year, month, day)` to `Date32` (`i32` days since `1970-01-01`).
#[inline]
#[must_use]
const fn checked_days_from_civil_i32(year: i64, month: u32, day: u32) -> Option<i32> {
    let d = days_from_civil_i128(year, month as i64, day as i64);
    if d < i32::MIN as i128 || d > i32::MAX as i128 {
        None
    } else {
        Some(d as i32)
    }
}

/// Howard Hinnant `days_from_civil` in full `i64` range (supports extreme years and month overflow).
#[inline]
#[must_use]
pub(crate) const fn days_from_civil_i64(year: i64, month: i64, day: i64) -> i64 {
    let d = days_from_civil_i128(year, month, day);
    if d > i64::MAX as i128 {
        i64::MAX
    } else if d < i64::MIN as i128 {
        i64::MIN
    } else {
        d as i64
    }
}

/// Howard Hinnant `days_from_civil`: converts `(year, month, day)` into days since `1970-01-01`
/// (saturating to `i32::MIN..=i32::MAX` for out-of-range years).
#[inline]
#[must_use]
pub(crate) const fn days_from_civil(year: i64, month: u32, day: u32) -> i32 {
    clamp_i32(days_from_civil_i128(year, month as i64, day as i64))
}

/// Howard Hinnant `civil_from_days`: converts days since `1970-01-01` into `(year, month, day)`.
#[inline]
#[must_use]
pub(crate) const fn civil_from_days(z: i32) -> (i64, u32, u32) {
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
pub(crate) const fn weekday_from_days(z: i32) -> u32 {
    weekday_from_days_i64(z as i64)
}

const fn is_leap(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || y % 400 == 0
}

pub(crate) const fn days_in_month(y: i64, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => 28 + is_leap(y) as u32,
        _ => 0,
    }
}

/// 1-based day of year (`1..=366`).
#[inline]
#[must_use]
pub(crate) const fn day_of_year(year: i64, month: u32, day: u32) -> u32 {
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
    let delta = 4 - if dow == 0 { 7 } else { dow } as i64;
    let thursday = match days.checked_add(delta) {
        Some(t) => t,
        None => days.saturating_add(delta),
    };
    let (ty, tm, td) = civil_from_days_i64(thursday);
    (ty, day_of_year(ty, tm, td).saturating_sub(1) / 7 + 1)
}

/// ISO-8601 week number (`1..=53`).
#[must_use]
pub(crate) const fn iso_week(days: i32) -> u32 {
    iso_week_i64(days as i64).1
}

#[inline]
pub(super) fn ticks_to_us(ticks: i64, unit: TimeUnit) -> i64 {
    unit.convert_ticks(ticks, TimeUnit::Microsecond)
        .unwrap_or(if ticks < 0 { i64::MIN } else { i64::MAX })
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
fn checked_compose_us_i64(days: i64, h: u32, m: u32, s: u32, micro: u32) -> Option<i64> {
    days.checked_mul(MICROS_PER_DAY)?
        .checked_add(i64::from(h) * MICROS_PER_HOUR)?
        .checked_add(i64::from(m) * MICROS_PER_MIN)?
        .checked_add(i64::from(s) * MICROS_PER_SEC)?
        .checked_add(i64::from(micro))
}

#[inline]
fn write_year4(out: &mut String, y: i64) {
    if y < 0 {
        let _ = write!(out, "-{:04}", y.unsigned_abs());
    } else {
        let _ = write!(out, "{y:04}");
    }
}

pub(super) fn format_iso_timestamp_us(us: i64) -> String {
    let (days, h, m, s, micro) = split_us(us);
    let mut out = String::with_capacity(27);
    crate::model::write::format_date32(days, &mut out);
    let _ = write!(out, " {h:02}:{m:02}:{s:02}");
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

#[inline]
const fn valid_ymd(y: i64, m: i64, d: i64) -> Option<(u32, u32)> {
    if m >= 1 && m <= 12 && d >= 1 && d <= days_in_month(y, m as u32) as i64 {
        Some((m as u32, d as u32))
    } else {
        None
    }
}

/// Parses ISO-8601 `YYYY-MM-DD` into `Date32` days since `1970-01-01`.
#[must_use]
pub(crate) fn parse_iso_date32(s: &str) -> Option<i32> {
    let s = s.trim();
    if let Some(d) = parse_date32_ymd(s.as_bytes()) {
        return Some(d);
    }
    let (neg, rest) = s.strip_prefix('-').map_or((false, s), |r| (true, r));
    let (y_s, after) = rest.split_once('-')?;
    let (m_s, d_s) = after.split_once('-')?;
    let y = i64::from(parse_u32(y_s.as_bytes())?) * if neg { -1 } else { 1 };
    let (mo, day) = valid_ymd(
        y,
        i64::from(parse_u32(m_s.as_bytes())?),
        i64::from(parse_u32(d_s.as_bytes())?),
    )?;
    checked_days_from_civil_i32(y, mo, day)
}

/// Parses ISO-8601 date or timestamp into UTC microseconds since epoch.
#[must_use]
pub(crate) fn parse_iso_timestamp_us(s: &str) -> Option<i64> {
    let s = s.trim();
    if let Some(us) = parse_timestamp64_iso8601(s.as_bytes(), TimeUnit::Microsecond, false) {
        return Some(us);
    }
    if let Some(d) = parse_iso_date32(s) {
        return i64::from(d).checked_mul(MICROS_PER_DAY);
    }
    let (date_s, time_s) = s.split_once(['T', 't', ' '])?;
    let days = parse_iso_date32(date_s)?;
    let (mut t, mut tz_sec) = (time_s.trim(), 0i64);
    if let Some(st) = t.strip_suffix(['Z', 'z']) {
        t = st;
    } else if let Some(pos) = t.rfind(['+', '-']) {
        let (tz, used) = parse_tz_offset(&t[pos..], true)?;
        if pos + used != t.len() {
            return None;
        }
        (tz_sec, t) = (tz, &t[..pos]);
    }
    let (hms, frac) = t.split_once('.').map_or((t, None), |(a, b)| (a, Some(b)));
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
    let tz_us = tz_sec.checked_mul(MICROS_PER_SEC)?;
    checked_compose_us_i64(i64::from(days), h, m, sec, micro)?.checked_sub(tz_us)
}

/// Adds a [`FrameInterval`] to a UTC microsecond `Timestamp64`.
#[must_use]
pub(crate) fn add_interval_timestamp_us(us: i64, iv: FrameInterval) -> i64 {
    let (days, h, mi, s, micro) = split_us(us);
    let (y, m, d) = civil_from_days(days);
    let tm = y
        .saturating_mul(12)
        .saturating_add(i64::from(m - 1))
        .saturating_add(i64::from(iv.months));
    let (ny, nm) = (tm.div_euclid(12), (tm.rem_euclid(12) + 1) as u32);
    let ndays = days_from_civil(ny, nm, d.min(days_in_month(ny, nm))).saturating_add(iv.days);
    i64::from(ndays)
        .saturating_mul(MICROS_PER_DAY)
        .saturating_add(i64::from(h) * MICROS_PER_HOUR)
        .saturating_add(i64::from(mi) * MICROS_PER_MIN)
        .saturating_add(i64::from(s) * MICROS_PER_SEC)
        .saturating_add(i64::from(micro))
        .saturating_add(iv.nanos / 1_000)
}

fn row_as_us(col: &ColumnVector<'_>, row: usize) -> Option<i64> {
    match col.slice_row_typed_scalar(row) {
        ScalarValue::Date32(d) => i64::from(d).checked_mul(MICROS_PER_DAY),
        ScalarValue::Timestamp64 { ticks, unit, .. } => Some(ticks_to_us(ticks, unit)),
        ScalarValue::Utf8(s) => parse_iso_timestamp_us(&s),
        _ => None,
    }
}

#[inline]
fn req_us(col: &ColumnVector<'_>, row: usize) -> Result<i64, EvalErrorCode> {
    row_as_us(col, row).ok_or(EvalErrorCode::TypeMismatch)
}

macro_rules! dt_eval {
    ($($name:ident => $driver:ident($ty:expr) |$a:ident, $r:ident| $body:expr),* $(,)?) => {
        $(pub(super) fn $name(
            $a: &[ColumnVector<'_>],
            c: &EvalContext<'_>,
            p: &mut ErrorPolicy<'_>,
        ) -> Result<ColumnVector<'static>, EngineError> {
            $driver($a, c, p, $ty, |$r| $body)
        })*
    };
}

dt_eval! {
    eval_parse_date => eval_i32_rows(LogicalType::Date32) |a, r| match a[0].slice_row_typed_scalar(r) {
        ScalarValue::Date32(d) => Ok(d),
        ScalarValue::Timestamp64 { ticks, unit, .. } => Ok(ticks_to_us(ticks, unit).div_euclid(MICROS_PER_DAY) as i32),
        ScalarValue::Utf8(s) => parse_iso_date32(&s).ok_or(EvalErrorCode::InvalidCast),
        _ => Err(EvalErrorCode::InvalidCast),
    },
    eval_parse_timestamp => eval_i64_rows(TS_US) |a, r| row_as_us(&a[0], r).ok_or(EvalErrorCode::InvalidCast),
    eval_strftime => eval_bytes_rows(LogicalType::Utf8) |a, r| Ok(format_strftime(req_us(&a[0], r)?, req_str(&a[1], r)?).into_bytes()),
    eval_strptime => eval_i64_rows(TS_US) |a, r| parse_strptime(req_str(&a[0], r)?, req_str(&a[1], r)?).ok_or(EvalErrorCode::InvalidCast),
    eval_to_timestamp => eval_i64_rows(TS_US) |a, r| {
        let secs = req_f64(&a[0], r)?;
        if !secs.is_finite() {
            return Err(EvalErrorCode::InvalidCast);
        }
        let us = libm::round(secs * 1_000_000.0);
        if !us.is_finite() || us < (i64::MIN as f64) || us >= (i64::MAX as f64) {
            return Err(EvalErrorCode::InvalidCast);
        }
        Ok(us as i64)
    },
    eval_make_date => eval_i32_rows(LogicalType::Date32) |a, r| {
        let (y, m, d) = (req_i64(&a[0], r)?, req_i64(&a[1], r)?, req_i64(&a[2], r)?);
        let (mo, day) = valid_ymd(y, m, d).ok_or(EvalErrorCode::InvalidCast)?;
        checked_days_from_civil_i32(y, mo, day).ok_or(EvalErrorCode::InvalidCast)
    },
    eval_date_diff => eval_i64_rows(LogicalType::Int64) |a, r| {
        let (unit, ua, ub) = (req_str(&a[0], r)?, req_us(&a[1], r)?, req_us(&a[2], r)?);
        let lower = unit.to_ascii_lowercase();
        let u = lower.strip_suffix('s').unwrap_or(&lower);
        if let Some(scale) = subday_unit_us(u) {
            return Ok(ub.div_euclid(scale).saturating_sub(ua.div_euclid(scale)));
        }
        let (da, db) = (ua.div_euclid(MICROS_PER_DAY) as i32, ub.div_euclid(MICROS_PER_DAY) as i32);
        let ((ya, ma, _), (yb, mb, _)) = (civil_from_days(da), civil_from_days(db));
        let day_diff = i64::from(db) - i64::from(da);
        Ok(match u {
            "year" => yb.saturating_sub(ya),
            "quarter" => (yb.saturating_mul(4) + i64::from((mb - 1) / 3))
                .saturating_sub(ya.saturating_mul(4) + i64::from((ma - 1) / 3)),
            "month" => (yb.saturating_mul(12) + i64::from(mb))
                .saturating_sub(ya.saturating_mul(12) + i64::from(ma)),
            "week" => day_diff / 7,
            "day" => day_diff,
            _ => return Err(EvalErrorCode::TypeMismatch),
        })
    },
    eval_make_timestamp => eval_i64_rows(TS_US) |a, r| {
        let (y, m, d, h, mi, sf) = (
            req_i64(&a[0], r)?, req_i64(&a[1], r)?, req_i64(&a[2], r)?,
            req_i64(&a[3], r)?, req_i64(&a[4], r)?, req_f64(&a[5], r)?,
        );
        if !sf.is_finite() || !(0.0..60.0).contains(&sf) {
            return Err(EvalErrorCode::InvalidCast);
        }
        let sec_floor = libm::floor(sf) as i64;
        let raw_micro = libm::round((sf - libm::floor(sf)) * 1_000_000.0) as i64;
        let (micro, carry_sec) = if raw_micro == 1_000_000 { (0, 1i64) } else { (raw_micro, 0i64) };
        if valid_ymd(y, m, d).is_none()
            || !(0..=23).contains(&h)
            || !(0..=59).contains(&mi)
            || !(0..=59).contains(&sec_floor)
            || !(0..=999_999).contains(&micro)
        {
            return Err(EvalErrorCode::InvalidCast);
        }
        let days = i64::try_from(days_from_civil_i128(y, m, d)).map_err(|_| EvalErrorCode::InvalidCast)?;
        checked_compose_us_i64(days, h as u32, mi as u32, sec_floor as u32, micro as u32)
            .and_then(|us| us.checked_add(carry_sec * MICROS_PER_SEC))
            .ok_or(EvalErrorCode::InvalidCast)
    },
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

#[inline]
pub(crate) fn epoch_i64_to_tm(whole: i64, frac_sec: f64, micro: u32) -> CivilTm {
    let (days, rem) = (whole.div_euclid(86_400), whole.rem_euclid(86_400));
    let (y, m, d) = civil_from_days_i64(days);
    CivilTm {
        year: y,
        month0: i64::from(m) - 1,
        mday: i64::from(d),
        hour: rem / 3600,
        min: (rem % 3600) / 60,
        sec: ((rem % 60) as f64) + frac_sec,
        wday: i64::from(weekday_from_days_i64(days)),
        yday: i64::from(day_of_year(y, m, d)) - 1,
        micro,
    }
}

pub(crate) fn epoch_secs_to_tm(secs: f64) -> CivilTm {
    let whole_f = libm::floor(secs);
    epoch_i64_to_tm(whole_f as i64, secs - whole_f, 0)
}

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
        let spec_ch = fmt[i..].chars().next().unwrap();
        i += spec_ch.len_utf8();
        if !spec_ch.is_ascii() {
            out.push_str(&fmt[pct_start..i]);
            continue;
        }
        let spec = spec_ch as u8;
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
            } else if pad == '0' && val < 0 {
                write!(buf, "-{:0w$}", val.unsigned_abs())
            } else if pad == '0' {
                write!(buf, "{val:0w$}")
            } else {
                write!(buf, "{val:w$}")
            };
        };
        let ampm_u = if h < 12 { "AM" } else { "PM" };
        if let Some((val, w, pad)) = match spec {
            b'Y' => Some((tm.year, 4, '0')),
            b'y' => Some((tm.year.rem_euclid(100), 2, '0')),
            b'C' => Some((tm.year.div_euclid(100), 2, '0')),
            b'm' => Some(((m0 + 1) as i64, 2, '0')),
            b'd' => Some((tm.mday, 2, '0')),
            b'e' => Some((tm.mday, 2, ' ')),
            b'H' => Some((h, 2, '0')),
            b'k' => Some((h, 2, ' ')),
            b'I' => Some((h12, 2, '0')),
            b'l' => Some((h12, 2, ' ')),
            b'M' => Some((tm.min, 2, '0')),
            b'S' => Some((sec_i, 2, '0')),
            b'f' if !jq_mode => Some((i64::from(tm.micro), 6, '0')),
            b'j' => Some((doy, 3, '0')),
            b'w' => Some((wd as i64, 1, '0')),
            b'u' => Some((if wd == 0 { 7 } else { wd as i64 }, 1, '0')),
            b'V' => Some((i64::from(iso_week_i64(days).1), 2, '0')),
            b'U' => Some((((doy + 6 - wd as i64) / 7).max(0), 2, '0')),
            b'W' => Some((
                ((doy + 6 - if wd == 0 { 6 } else { wd as i64 - 1 }) / 7).max(0),
                2,
                '0',
            )),
            b'G' => Some((iso_week_i64(days).0, 4, '0')),
            b'g' => Some((iso_week_i64(days).0.rem_euclid(100), 2, '0')),
            _ => None,
        } {
            pad_num(&mut piece, val, w, pad);
        } else if let Some(lit) = match spec {
            b'a' => Some(&LONG_DAY[wd][..3]),
            b'A' => Some(LONG_DAY[wd]),
            b'b' | b'h' => Some(&LONG_MON[m0][..3]),
            b'B' => Some(LONG_MON[m0]),
            b'p' => Some(ampm_u),
            b'P' => Some(if h < 12 { "am" } else { "pm" }),
            b'z' => Some("+0000"),
            b'Z' => Some("UTC"),
            b'n' => Some("\n"),
            b't' => Some("\t"),
            b'%' => Some("%"),
            _ => None,
        } {
            piece.push_str(lit);
        } else {
            let _ = match spec {
                b'F' => {
                    write_year4(&mut piece, tm.year);
                    write!(piece, "-{:02}-{:02}", m0 + 1, tm.mday)
                }
                b'D' | b'x' => write!(
                    piece,
                    "{:02}/{:02}/{:02}",
                    m0 + 1,
                    tm.mday,
                    tm.year.rem_euclid(100)
                ),
                b'T' | b'X' => write!(piece, "{h:02}:{:02}:{sec_i:02}", tm.min),
                b'R' => write!(piece, "{h:02}:{:02}", tm.min),
                b'r' => write!(piece, "{h12:02}:{:02}:{sec_i:02} {ampm_u}", tm.min),
                b'c' => {
                    let _ = write!(
                        piece,
                        "{} {} {:2} {h:02}:{:02}:{sec_i:02} ",
                        &LONG_DAY[wd][..3],
                        &LONG_MON[m0][..3],
                        tm.mday,
                        tm.min
                    );
                    write_year4(&mut piece, tm.year);
                    Ok(())
                }
                b's' => {
                    let epoch = i128::from(days_from_civil_i64(tm.year, tm.month0 + 1, tm.mday))
                        * 86_400
                        + i128::from(h) * 3600
                        + i128::from(tm.min) * 60
                        + i128::from(sec_i);
                    write!(piece, "{epoch}")
                }
                _ => {
                    out.push_str(&fmt[pct_start..i]);
                    continue;
                }
            };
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
    let tm = epoch_i64_to_tm(
        us.div_euclid(MICROS_PER_SEC),
        0.0,
        us.rem_euclid(MICROS_PER_SEC) as u32,
    );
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

fn match_cal_name(rest: &str, names: &[&str], short: bool, long: bool) -> Option<(usize, usize)> {
    for (idx, &lg) in names.iter().enumerate() {
        for (ok, cand) in [(long, lg), (short, &lg[..3])] {
            if ok
                && rest
                    .get(..cand.len())
                    .is_some_and(|s| s.eq_ignore_ascii_case(cand))
            {
                return Some((idx, cand.len()));
            }
        }
    }
    None
}

fn parse_triplet(
    input: &str,
    ii: &mut usize,
    sep: char,
    specs: [(usize, i64, i64); 3],
) -> Option<[i64; 3]> {
    let (mut out, mut pos) = ([0; 3], *ii);
    for (k, (w, lo, hi)) in specs.into_iter().enumerate() {
        if k > 0 {
            input.get(pos..)?.strip_prefix(sep)?;
            pos += 1;
        }
        out[k] = parse_ranged_i64(input, &mut pos, w, lo, hi, false)?;
    }
    *ii = pos;
    Some(out)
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

#[inline]
fn parse_2_ascii_digits(a: u8, b: u8) -> Option<i64> {
    (a.is_ascii_digit() && b.is_ascii_digit())
        .then(|| i64::from(a - b'0') * 10 + i64::from(b - b'0'))
}

fn parse_tz_offset(rest: &str, allow_2digit: bool) -> Option<(i64, usize)> {
    let b = rest.as_bytes();
    match *b.first()? {
        b'Z' | b'z' => return Some((0, 1)),
        b'+' | b'-' => {}
        _ => return None,
    }
    let sign = if b[0] == b'-' { -1i64 } else { 1i64 };
    let after = &b[1..];
    let (th, tm, used) = if after.len() >= 5 && after[2] == b':' {
        (
            parse_2_ascii_digits(after[0], after[1])?,
            parse_2_ascii_digits(after[3], after[4])?,
            6,
        )
    } else if after.len() >= 4 && (!allow_2digit || after[2].is_ascii_digit()) {
        (
            parse_2_ascii_digits(after[0], after[1])?,
            parse_2_ascii_digits(after[2], after[3])?,
            5,
        )
    } else if allow_2digit && after.len() >= 2 {
        (parse_2_ascii_digits(after[0], after[1])?, 0, 3)
    } else {
        return None;
    };
    (th <= 23 && tm <= 59).then_some((sign * (th * 3600 + tm * 60), used))
}

pub(crate) fn parse_strptime_tm(input: &str, fmt: &str, jq_mode: bool) -> Option<CivilTm> {
    let (mut year, mut month0, mut mday, mut hour, mut min, mut sec, mut micro) = (
        if jq_mode { 1900i64 } else { 1970i64 },
        0i64,
        i64::from(!jq_mode),
        0i64,
        0i64,
        0i64,
        0u32,
    );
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
                    let (sh, lg) = (jq_mode || fb[fi + 1] != b'B', jq_mode || fb[fi + 1] != b'b');
                    let (m, n) = match_cal_name(rest, &LONG_MON, sh, lg)?;
                    month0 = m as i64;
                    ii += n;
                }
                b'a' | b'A' if jq_mode => ii += match_cal_name(rest, &LONG_DAY, true, true)?.1,
                b'd' | b'e' => mday = parse_ranged_i64(input, &mut ii, 2, 1, 31, true)?,
                b'H' | b'k' => {
                    (hour, hour12) = (parse_ranged_i64(input, &mut ii, 2, 0, 23, true)?, false)
                }
                b'I' | b'l' => {
                    (hour, hour12) = (parse_ranged_i64(input, &mut ii, 2, 1, 12, true)?, true)
                }
                b'p' | b'P' => {
                    let tok = rest.get(..2)?;
                    am_pm = Some(if tok.eq_ignore_ascii_case("am") {
                        false
                    } else if tok.eq_ignore_ascii_case("pm") {
                        true
                    } else {
                        return None;
                    });
                    ii += 2;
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
                    let (neg, r2) = rest.strip_prefix('-').map_or((false, rest), |r| (true, r));
                    let n = r2.bytes().take_while(u8::is_ascii_digit).count();
                    let val: i64 = (n > 0).then(|| r2[..n].parse().ok())??;
                    epoch = Some(if neg { val.checked_neg()? } else { val });
                    ii += n + usize::from(neg);
                }
                b'j' => doy_set = Some(parse_ranged_i64(input, &mut ii, 3, 1, 366, false)?),
                b'F' => {
                    let [y, m, d] = parse_triplet(
                        input,
                        &mut ii,
                        '-',
                        [(4, 0, i64::MAX), (2, 1, 12), (2, 1, 31)],
                    )?;
                    (year, month0, mday) = (y, m - 1, d);
                }
                b'T' => {
                    let [h, m, s] = parse_triplet(
                        input,
                        &mut ii,
                        ':',
                        [(2, 0, 23), (2, 0, 59), (2, 0, max_sec)],
                    )?;
                    (hour, min, sec, hour12) = (h, m, s, false);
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
                    rest.strip_prefix('%')?;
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
        return Some(epoch_i64_to_tm(es, 0.0, micro));
    }
    if let Some(is_pm) = am_pm
        && (hour12 || !jq_mode)
    {
        if is_pm && hour < 12 {
            hour += 12;
        } else if !is_pm && hour == 12 {
            hour = 0;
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
    if !jq_mode
        && (valid_ymd(year, month0 + 1, mday).is_none()
            || !(0..=23).contains(&hour)
            || !(0..=59).contains(&min)
            || !(0..=59).contains(&sec))
    {
        return None;
    }
    let days = days_from_civil_i64(year, month0 + 1, mday);
    if tz_sec != 0 {
        let adj = days
            .saturating_mul(86_400)
            .saturating_add(hour * 3600 + min * 60 + sec - tz_sec);
        return Some(epoch_i64_to_tm(adj, 0.0, micro));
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
    checked_compose_us_i64(
        days_from_civil_i64(tm.year, tm.month0 + 1, tm.mday),
        tm.hour as u32,
        tm.min as u32,
        tm.sec as u32,
        tm.micro,
    )
}

/// Extracts a calendar or epoch component (`year`, `month`, `day`, `hour`, `minute`, `second`,
/// `millisecond`, `microsecond`, `dow`/`dayofweek`/`weekday`, `isodow`, `doy`/`dayofyear`,
/// `quarter`, `week`, `epoch`, `decade`, `century`, `millennium`) from Unix epoch microseconds.
pub(crate) fn extract_date_part(us: i64, unit: &str) -> Option<i64> {
    let (days, h, mi, s, micro) = split_us(us);
    extract_date_part_from_parts(days, h, mi, s, micro, unit)
}

/// Extracts a calendar or epoch component from pre-split Unix days and time-of-day parts without
/// multiplying days into microseconds (avoiding overflow across the full `Date32` range).
pub(crate) fn extract_date_part_from_parts(
    days: i32,
    h: u32,
    mi: u32,
    s: u32,
    micro: u32,
    unit: &str,
) -> Option<i64> {
    let (dow, (y, mo, d)) = (weekday_from_days(days), civil_from_days(days));
    Some(match unit.to_ascii_lowercase().as_str() {
        "year" | "years" => y,
        "month" | "months" => i64::from(mo),
        "day" | "days" => i64::from(d),
        "hour" | "hours" => i64::from(h),
        "minute" | "minutes" => i64::from(mi),
        "second" | "seconds" => i64::from(s),
        "millisecond" | "milliseconds" => i64::from(s) * 1000 + i64::from(micro / 1000),
        "microsecond" | "microseconds" => i64::from(s) * 1_000_000 + i64::from(micro),
        "dow" | "dayofweek" | "weekday" => i64::from(dow),
        "isodow" => i64::from(if dow == 0 { 7 } else { dow }),
        "doy" | "dayofyear" => i64::from(day_of_year(y, mo, d)),
        "quarter" => i64::from((mo - 1) / 3 + 1),
        "week" => i64::from(iso_week(days)),
        "epoch" => {
            i64::from(days) * 86_400 + i64::from(h) * 3_600 + i64::from(mi) * 60 + i64::from(s)
        }
        "decade" => y / 10,
        "century" => (y - 1).div_euclid(100) + 1,
        "millennium" => (y - 1).div_euclid(1000) + 1,
        _ => return None,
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
            (0..ctx.row_count).any(|r| row_state(&args[0], r) == RowState::Valid)
                && (0..ctx.row_count).all(|r| {
                    row_state(&args[0], r) != RowState::Valid
                        || row_str(&args[0], r).is_some_and(|s| s.eq_ignore_ascii_case("epoch"))
                })
        }
    };
    if is_epoch {
        return eval_flat_rows(
            args,
            ctx,
            policy,
            LogicalType::Float64,
            ColumnData::FlatF64,
            |r| Ok(req_us(&args[1], r)? as f64 / 1_000_000.0),
        );
    }
    eval_i64_rows(args, ctx, policy, LogicalType::Int64, |r| {
        extract_date_part(req_us(&args[1], r)?, req_str(&args[0], r)?)
            .ok_or(EvalErrorCode::TypeMismatch)
    })
}

fn eval_temporal_rows(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
    as_date: bool,
    f: impl FnMut(usize) -> Result<i64, EvalErrorCode>,
) -> Result<ColumnVector<'static>, EngineError> {
    let us_col = eval_i64_rows(a, c, p, TS_US, f)?;
    if !as_date {
        return Ok(us_col);
    }
    let (val, abs) = (
        us_col.validity().cloned(),
        us_col.absent().cloned().map(alloc::boxed::Box::new),
    );
    let ColumnData::FlatI64(v) = us_col.data else {
        return Ok(us_col);
    };
    Ok(ColumnVector::with_validity_and_absent(
        LogicalType::Date32,
        ColumnData::FlatI32(
            v.into_iter()
                .map(|u| u.div_euclid(MICROS_PER_DAY) as i32)
                .collect(),
        ),
        val,
        abs,
    ))
}

#[inline]
fn subday_unit_us(unit: &str) -> Option<i64> {
    match unit {
        "hour" => Some(MICROS_PER_HOUR),
        "minute" => Some(MICROS_PER_MIN),
        "second" => Some(MICROS_PER_SEC),
        "millisecond" => Some(1_000),
        "microsecond" => Some(1),
        _ => None,
    }
}

pub(super) fn eval_date_trunc(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    let as_date = unwrap_dict_type(&a[1].logical_type) == LogicalType::Date32;
    eval_temporal_rows(a, c, p, as_date, |r| {
        let (part, us) = (req_str(&a[0], r)?, req_us(&a[1], r)?);
        let u = part.to_ascii_lowercase();
        if let Some(scale) = subday_unit_us(&u).or_else(|| (u == "day").then_some(MICROS_PER_DAY)) {
            return us
                .checked_sub(us.rem_euclid(scale))
                .ok_or(EvalErrorCode::Overflow);
        }
        let days = us.div_euclid(MICROS_PER_DAY) as i32;
        let (y, mo, _) = civil_from_days(days);
        let trunc_days = match u.as_str() {
            "year" => days_from_civil_i64(y, 1, 1),
            "quarter" => days_from_civil_i64(y, i64::from(((mo - 1) / 3) * 3 + 1), 1),
            "month" => days_from_civil_i64(y, i64::from(mo), 1),
            "week" => {
                let dow = weekday_from_days(days);
                i64::from(days) - i64::from(if dow == 0 { 6 } else { dow - 1 })
            }
            _ => return Err(EvalErrorCode::TypeMismatch),
        };
        trunc_days
            .checked_mul(MICROS_PER_DAY)
            .ok_or(EvalErrorCode::Overflow)
    })
}

fn interval_from_unit(unit: &str, cnt: i64) -> Option<FrameInterval> {
    let lower = unit.to_ascii_lowercase();
    let u = lower.strip_suffix('s').unwrap_or(&lower);
    if let Some(scale) = subday_unit_us(u) {
        return Some(FrameInterval::from_nanos(cnt.saturating_mul(scale * 1_000)));
    }
    Some(match u {
        "year" => FrameInterval::from_months(clamp_i32(i128::from(cnt.saturating_mul(12)))),
        "quarter" => FrameInterval::from_months(clamp_i32(i128::from(cnt.saturating_mul(3)))),
        "month" => FrameInterval::from_months(clamp_i32(i128::from(cnt))),
        "week" => FrameInterval::from_days(clamp_i32(i128::from(cnt.saturating_mul(7)))),
        "day" => FrameInterval::from_days(clamp_i32(i128::from(cnt))),
        "nanosecond" => FrameInterval::from_nanos(cnt),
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
    eval_temporal_rows(a, c, p, as_date, |r| {
        let iv = interval_from_unit(req_str(&a[0], r)?, req_i64(&a[1], r)?)
            .ok_or(EvalErrorCode::TypeMismatch)?;
        Ok(add_interval_timestamp_us(req_us(&a[2], r)?, iv))
    })
}

builtin_fns! {
    pub(super) eval_interval_arith;
    eval_interval_add => (false), eval_interval_sub => (true),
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
    eval_temporal_rows(valid_args, c, p, as_date, |r| {
        let us = req_us(&a[0], r)?;
        let mut iv = raw_iv
            .or_else(|| {
                row_i64(&a[1], r).map(|d| FrameInterval::from_days(clamp_i32(i128::from(d))))
            })
            .ok_or(EvalErrorCode::TypeMismatch)?;
        if sub {
            iv = FrameInterval::new(
                iv.months.saturating_neg(),
                iv.days.saturating_neg(),
                iv.nanos.saturating_neg(),
            );
        }
        Ok(add_interval_timestamp_us(us, iv))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::EvalDialect;

    #[test]
    fn strftime_utf8_and_extreme_year_overflow_safety() {
        assert_eq!(format_strftime(0, "%Y-%é-%m"), "1970-%é-01");
        assert_eq!(format_strftime(0, "%🦀"), "%🦀");
        assert!(parse_iso_date32("999999999-01-01").is_none());
        assert!(parse_iso_timestamp_us("300000-01-01 00:00:00").is_none());
        assert_eq!(days_from_civil(i64::MIN, 1, 1), i32::MIN);
        assert_eq!(days_from_civil(i64::MAX, 1, 1), i32::MAX);
        assert!(iso_week(i32::MIN) >= 1 && iso_week(i32::MAX) <= 53);

        // `make_date(i64::MIN, 1, 1)` returns clean InvalidCast (no debug panic or truncation).
        let args = [
            ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(alloc::vec![i64::MIN]),
            ),
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(alloc::vec![1])),
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(alloc::vec![1])),
        ];
        let ctx = EvalContext {
            dialect: EvalDialect::Sql3vl,
            row_count: 1,
            arg_errors: &[],
            intervals: &[],
        };
        let mut pol = ErrorPolicy::FailFast;
        assert!(eval_make_date(&args, &ctx, &mut pol).is_err());

        // `row_as_us` on extreme Date32 does not overflow i64.
        let extreme_date = ColumnVector::new(
            LogicalType::Date32,
            ColumnData::FlatI32(alloc::vec![i32::MAX]),
        );
        assert!(row_as_us(&extreme_date, 0).is_none());
    }

    #[test]
    fn parse_tz_offset_utf8_and_strict_digits() {
        assert!(parse_iso_timestamp_us("2024-01-01T00:00:00+🦀").is_none());
        assert!(parse_iso_timestamp_us("2024-01-01T00:00:00+00:🦀").is_none());
        assert!(parse_iso_timestamp_us("2024-01-01T00:00:00+1a:2b").is_none());
        assert!(parse_strptime_tm("+🦀", "%z", false).is_none());
        assert!(parse_strptime_tm("+00:🦀", "%z", false).is_none());
        assert!(parse_strptime_tm("+1a:2b", "%z", false).is_none());
        assert!(parse_iso_timestamp_us("2024-01-01T00:00:00+02:30").is_some());
        assert!(parse_iso_timestamp_us("2024-01-01T00:00:00+0230").is_some());
        assert!(parse_iso_timestamp_us("2024-01-01T00:00:00+02").is_some());
    }

    #[test]
    fn epoch_i64_precision_bce_year_and_dynamic_extract() {
        // Beyond 2^53 seconds: integer conversion preserves exact odd second.
        let big_epoch = (1i64 << 54) + 1;
        let tm = parse_strptime_tm(&alloc::format!("{big_epoch}"), "%s", false).unwrap();
        assert_eq!(tm.sec as i64, big_epoch.rem_euclid(60));

        // BCE year -1 formats with 4 digits after minus sign.
        let bce_days = days_from_civil(-1, 1, 1);
        let bce_us = i64::from(bce_days) * MICROS_PER_DAY;
        assert_eq!(format_iso_timestamp_us(bce_us), "-0001-01-01 00:00:00");
        assert_eq!(format_strftime(bce_us, "%Y %F"), "-0001 -0001-01-01");

        // Dynamic part column mixing "epoch" and "year" evaluates each row's part.
        let part_col = ColumnVector::new(
            LogicalType::Utf8,
            ColumnData::StringView {
                views: alloc::vec![
                    crate::model::columnar::StringView::new_inline(b"epoch"),
                    crate::model::columnar::StringView::new_inline(b"year"),
                ],
                buffers: crate::model::columnar::BufferBackingList::Empty,
            },
        );
        let ts_col = ColumnVector::new(TS_US, ColumnData::FlatI64(alloc::vec![0, 0]));
        let ctx = EvalContext {
            dialect: EvalDialect::Sql3vl,
            row_count: 2,
            arg_errors: &[],
            intervals: &[],
        };
        let mut pol = ErrorPolicy::FailFast;
        let out = eval_extract(&[part_col, ts_col], &ctx, &mut pol).unwrap();
        let ColumnData::FlatI64(vals) = out.data else {
            panic!("expected FlatI64 for mixed dynamic part column");
        };
        assert_eq!(vals, [0, 1970]);
    }
}
