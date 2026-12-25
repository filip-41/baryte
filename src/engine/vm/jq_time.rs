//! Deterministic `no_std` jq 1.8.2 UTC date/time builtins delegating to [`crate::engine::stdlib`].

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec;

use crate::engine::stdlib::{
    CivilTm, day_of_year, days_from_civil_i64, days_in_month, epoch_secs_to_tm, format_strftime_tm,
    parse_digits_i64, parse_strptime_tm,
};

use super::jq_builtins::{array_elements, err_val};
use super::jq_math::handle_as_f64;
use super::store::VmStore;
use super::value::ValueHandle;

fn tm_to_handle(tm: CivilTm, store: &mut VmStore<'_>) -> ValueHandle {
    let sec_h =
        if libm::trunc(tm.sec) == tm.sec && (i64::MIN as f64..=i64::MAX as f64).contains(&tm.sec) {
            ValueHandle::from_i64(tm.sec as i64)
        } else {
            ValueHandle::from_f64(tm.sec)
        };
    store.alloc_array(vec![
        ValueHandle::from_i64(tm.year),
        ValueHandle::from_i64(tm.month0),
        ValueHandle::from_i64(tm.mday),
        ValueHandle::from_i64(tm.hour),
        ValueHandle::from_i64(tm.min),
        sec_h,
        ValueHandle::from_i64(tm.wday),
        ValueHandle::from_i64(tm.yday),
    ])
}

fn handle_to_tm(h: ValueHandle, store: &VmStore<'_>, fn_name: &str) -> Result<CivilTm, String> {
    if let Some(secs) = handle_as_f64(h, store) {
        return secs
            .is_finite()
            .then(|| epoch_secs_to_tm(secs))
            .ok_or_else(|| alloc::format!("{fn_name}/1 requires a finite timestamp"));
    }
    let bad = || alloc::format!("{fn_name}/1 requires parsed datetime inputs");
    let elems = array_elements(h, store)
        .filter(|v| !v.is_empty())
        .ok_or_else(bad)?;
    let mut n = [0.0f64, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    for (i, &e) in elems.iter().take(8).enumerate() {
        n[i] = handle_as_f64(e, store)
            .filter(|x| x.is_finite())
            .ok_or_else(bad)?;
    }
    let (year, month0, mday) = (n[0] as i64, n[1] as i64, n[2] as i64);
    let days = days_from_civil_i64(year, month0 + 1, mday);
    let wday = if elems.len() > 6 {
        n[6] as i64
    } else {
        (days as i128 + 4).rem_euclid(7) as i64
    };
    let yday = if elems.len() > 7 {
        n[7] as i64
    } else if mday <= 0 {
        -1
    } else {
        i64::from(day_of_year(
            year,
            (month0.clamp(0, 11) + 1) as u32,
            mday.clamp(1, 31) as u32,
        )) - 1
    };
    Ok(CivilTm {
        year,
        month0,
        mday,
        hour: n[3] as i64,
        min: n[4] as i64,
        sec: n[5],
        wday,
        yday,
        micro: 0,
    })
}

pub(super) fn eval_gmtime(
    input: ValueHandle,
    store: &mut VmStore<'_>,
) -> Result<ValueHandle, String> {
    let s = handle_as_f64(input, store)
        .ok_or_else(|| err_val(input, store, "cannot be converted to broken-down time"))?;
    s.is_finite()
        .then(|| tm_to_handle(epoch_secs_to_tm(s), store))
        .ok_or_else(|| String::from("gmtime/0 requires a finite number"))
}

pub(super) fn eval_mktime(
    input: ValueHandle,
    store: &mut VmStore<'_>,
) -> Result<ValueHandle, String> {
    let bad = || String::from("mktime requires parsed datetime inputs");
    let elems = array_elements(input, store).ok_or_else(bad)?;
    if elems.len() < 3 {
        return Err(String::from("invalid gmtime representation"));
    }
    let mut v = [0.0f64; 6];
    for (i, &e) in elems.iter().take(6).enumerate() {
        v[i] = handle_as_f64(e, store).ok_or_else(bad)?;
    }
    let days = days_from_civil_i64(v[0] as i64, v[1] as i64 + 1, v[2] as i64);
    Ok(ValueHandle::from_i64(
        days.saturating_mul(86_400)
            .saturating_add((v[3] as i64).saturating_mul(3600))
            .saturating_add((v[4] as i64).saturating_mul(60))
            .saturating_add(v[5] as i64),
    ))
}

pub(super) fn eval_strftime(
    input: ValueHandle,
    fmt_h: ValueHandle,
    store: &mut VmStore<'_>,
    fn_name: &str,
) -> Result<ValueHandle, String> {
    let fmt = store
        .str_ref(&fmt_h)
        .ok_or_else(|| alloc::format!("{fn_name}/1 requires a string format"))?;
    let formatted = format_strftime_tm(&handle_to_tm(input, store, fn_name)?, fmt, true);
    if !fmt.is_empty() && formatted.len() > fmt.len().saturating_mul(10).max(100) {
        return Err(alloc::format!("{fn_name}/1: unknown system failure"));
    }
    Ok(store.alloc_owned_str(formatted.as_bytes()))
}

pub(super) fn eval_strptime(
    input: ValueHandle,
    fmt_h: ValueHandle,
    store: &mut VmStore<'_>,
) -> Result<ValueHandle, String> {
    let err = || String::from("strptime/1 requires string inputs and arguments");
    let (s, fmt) = (
        store.str_ref(&input).ok_or_else(err)?,
        store.str_ref(&fmt_h).ok_or_else(err)?,
    );
    let tm = parse_strptime_tm(s, fmt, true)
        .ok_or_else(|| alloc::format!("date \"{s}\" does not match format \"{fmt}\""))?;
    Ok(tm_to_handle(tm, store))
}

pub(super) fn eval_fromrfc3339(
    input: ValueHandle,
    store: &mut VmStore<'_>,
) -> Result<ValueHandle, String> {
    let s = store
        .str_ref(&input)
        .ok_or_else(|| String::from("fromrfc3339 requires string input"))?;
    let b = s.as_bytes();
    let bad = || alloc::format!("invalid RFC 3339 timestamp: \"{s}\"");
    if b.len() < 20
        || !matches!(b[10], b'T' | b't' | b' ')
        || b[4] != b'-'
        || b[7] != b'-'
        || b[13] != b':'
        || b[16] != b':'
    {
        return Err(bad());
    }
    let exact = |sl: &str, w: usize, lo: i64, hi: i64| {
        parse_digits_i64(sl, w)
            .filter(|x| x.1 == w && (lo..=hi).contains(&x.0))
            .map(|x| x.0)
            .ok_or_else(bad)
    };
    let y = exact(&s[0..4], 4, 0, 9999)?;
    let m = exact(&s[5..7], 2, 1, 12)?;
    let (d, hr, mn, sc) = (
        exact(&s[8..10], 2, 1, i64::from(days_in_month(y, m as u32)))?,
        exact(&s[11..13], 2, 0, 23)?,
        exact(&s[14..16], 2, 0, 59)?,
        exact(&s[17..19], 2, 0, 60)?,
    );
    let (mut pos, mut frac) = (19usize, 0.0f64);
    if b.get(pos) == Some(&b'.') {
        pos += 1;
        let fstart = pos;
        while b.get(pos).is_some_and(u8::is_ascii_digit) {
            pos += 1;
        }
        if pos == fstart {
            return Err(bad());
        }
        frac = alloc::format!("0.{}", &s[fstart..pos])
            .parse::<f64>()
            .unwrap_or(0.0);
    }
    let tz_sec = match b.get(pos) {
        Some(b'Z' | b'z') if pos + 1 == b.len() => 0i64,
        Some(&sb @ (b'+' | b'-')) if pos + 6 == b.len() && b[pos + 3] == b':' => {
            (if sb == b'-' { -1 } else { 1 })
                * (exact(&s[pos + 1..pos + 3], 2, 0, 23)? * 3600
                    + exact(&s[pos + 4..pos + 6], 2, 0, 59)? * 60)
        }
        _ => return Err(bad()),
    };
    let whole = days_from_civil_i64(y, m, d)
        .saturating_mul(86_400)
        .saturating_add(hr * 3600 + mn * 60 + sc - tz_sec);
    Ok(if frac == 0.0 {
        ValueHandle::from_i64(whole)
    } else {
        ValueHandle::from_f64(whole as f64 + frac)
    })
}

pub(super) fn eval_torfc3339(
    input: ValueHandle,
    store: &mut VmStore<'_>,
) -> Result<ValueHandle, String> {
    let secs = handle_as_f64(input, store)
        .filter(|x| x.is_finite())
        .ok_or_else(|| String::from("torfc3339 requires finite numeric input"))?;
    let whole = libm::floor(secs) as i64;
    let micros = libm::round((secs - whole as f64) * 1_000_000.0) as i64;
    let (aw, am) = if micros >= 1_000_000 {
        (whole.saturating_add(1), 0)
    } else {
        (whole, micros.max(0))
    };
    let tm = epoch_secs_to_tm(aw as f64);
    let mut out = alloc::format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}",
        tm.year,
        tm.month0 + 1,
        tm.mday,
        tm.hour,
        tm.min,
        tm.sec as i64
    );
    if am > 0 {
        let fstr = alloc::format!("{am:06}");
        out.push('.');
        out.push_str(fstr.trim_end_matches('0'));
    }
    out.push('Z');
    Ok(store.alloc_owned_str(out.as_bytes()))
}
