//! Shared conversions between Python objects, raw byte buffers, formats, and `stury` values.

use std::sync::Arc;
use std::time::Duration;

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyByteArray, PyBytes, PyDict, PyFloat, PyInt, PyList, PySequence, PyString, PyTuple,
};
use stury::host::AtomicCancelToken;
use stury::model::columnar::{ScalarValue, TimeUnit};
use stury::model::write::{FactsPolicy, WriteOptions};
use stury::{FormatId, ValueSpec};
use stury_c::ops::scalar_to_json_bytes;

use crate::error::{SturyError, SturySyntaxError, ffi_err};

/// Polling interval used to check Python signals (Ctrl-C) during blocking Rust operations.
pub const SIGNAL_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Input byte threshold above which non-query operations run on a cancellable worker thread so
/// Ctrl-C interrupts large inputs within [`SIGNAL_POLL_INTERVAL`].
const CANCELLABLE_THRESHOLD_BYTES: usize = 64 * 1024;

/// Runs `work` off-GIL with periodic `py.check_signals()` polling and an [`AtomicCancelToken`].
pub fn run_cancellable<T: Send + 'static>(
    py: Python<'_>,
    work: impl FnOnce(Arc<AtomicCancelToken>) -> PyResult<T> + Send + 'static,
) -> PyResult<T> {
    py.check_signals()?;
    #[cfg(target_family = "wasm")]
    {
        let res = work(Arc::new(AtomicCancelToken::new()));
        py.check_signals()?;
        res
    }
    #[cfg(not(target_family = "wasm"))]
    {
        let cancel = Arc::new(AtomicCancelToken::new());
        let cancel_bg = Arc::clone(&cancel);
        let (tx, mut rx) = std::sync::mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name(String::from("stury-py-op"))
            .spawn(move || {
                let res = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    work(cancel_bg)
                })) {
                    Ok(r) => r,
                    Err(_) => Err(SturyError::new_err("internal panic in stury operation")),
                };
                let _ = tx.send(res);
            })
            .map_err(|e| SturyError::new_err(format!("failed to spawn worker thread: {e}")))?;

        loop {
            let rx_mut = &mut rx;
            match py.detach(move || rx_mut.recv_timeout(SIGNAL_POLL_INTERVAL)) {
                Ok(res) => {
                    py.check_signals()?;
                    return res;
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if let Err(sig_err) = py.check_signals() {
                        cancel.cancel();
                        return Err(sig_err);
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(SturyError::new_err("worker thread terminated unexpectedly"));
                }
            }
        }
    }
}

/// Runs `work` directly inside `py.detach` for small inputs, or via [`run_cancellable`] above
/// [`CANCELLABLE_THRESHOLD_BYTES`].
pub fn run_detach_or_cancellable<T: Send + 'static>(
    py: Python<'_>,
    input_len: usize,
    work: impl FnOnce(Arc<AtomicCancelToken>) -> PyResult<T> + Send + 'static,
) -> PyResult<T> {
    if input_len >= CANCELLABLE_THRESHOLD_BYTES {
        return run_cancellable(py, work);
    }
    py.check_signals()?;
    let res = py.detach(|| work(Arc::new(AtomicCancelToken::new())));
    py.check_signals()?;
    res
}

/// Extracts an owned byte vector from Python `bytes`, `bytearray`, `memoryview`, or `str` (UTF-8).
pub fn extract_bytes(obj: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    if let Ok(b) = obj.cast::<PyBytes>() {
        return Ok(b.as_bytes().to_vec());
    }
    if let Ok(s) = obj.cast::<PyString>() {
        return Ok(s.to_cow()?.as_bytes().to_vec());
    }
    if let Ok(ba) = obj.cast::<PyByteArray>() {
        return Ok(ba.to_vec());
    }
    if let Ok(mv) = obj.call_method0("tobytes")
        && let Ok(b) = mv.cast::<PyBytes>()
    {
        return Ok(b.as_bytes().to_vec());
    }
    Err(PyTypeError::new_err(
        "expected bytes, bytearray, memoryview, or str",
    ))
}

/// Parses an explicit format name (e.g. `"json"`, `"parquet"`, `"ndjson"`, `"arrow"`).
pub fn parse_format(name: &str) -> PyResult<FormatId> {
    FormatId::from_name(name).ok_or_else(|| SturyError::new_err(format!("unknown format `{name}`")))
}

/// Resolves an optional format name, sniffing `bytes` when `format` is `None`.
pub fn resolve_format(bytes: &[u8], format: Option<&str>) -> PyResult<FormatId> {
    match format {
        Some(name) => parse_format(name),
        None => stury::sniff(bytes)
            .format
            .ok_or_else(|| SturyError::new_err("could not auto-detect input format")),
    }
}

/// Builds [`WriteOptions`] from Python keyword flags.
pub fn make_write_options(
    compact: bool,
    sort_keys: bool,
    ascii: bool,
    tab: bool,
    refuse_facts: bool,
) -> WriteOptions {
    WriteOptions {
        compact,
        sort_keys,
        ascii,
        tab,
        facts_policy: if refuse_facts {
            FactsPolicy::Refuse
        } else {
            FactsPolicy::Drop
        },
        ..WriteOptions::default()
    }
}

/// Formats an unscaled `Decimal128` as a decimal string for `decimal.Decimal`.
fn format_decimal(value: i128, scale: i8) -> String {
    if scale == 0 {
        return value.to_string();
    }
    let neg = value < 0;
    let abs = value.unsigned_abs().to_string();
    if scale < 0 {
        let zeros = "0".repeat((-scale) as usize);
        return if neg {
            format!("-{abs}{zeros}")
        } else {
            format!("{abs}{zeros}")
        };
    }
    let s = scale as usize;
    let body = if abs.len() <= s {
        format!("0.{}{abs}", "0".repeat(s - abs.len()))
    } else {
        let split = abs.len() - s;
        format!("{}.{}", &abs[..split], &abs[split..])
    };
    if neg { format!("-{body}") } else { body }
}

/// Converts a [`ScalarValue`] into a native Python object.
pub fn scalar_to_py(py: Python<'_>, val: &ScalarValue) -> PyResult<Py<PyAny>> {
    match val {
        ScalarValue::Null | ScalarValue::Absent => Ok(py.None()),
        ScalarValue::Bool(b) => Ok(b.into_pyobject(py)?.to_owned().into_any().unbind()),
        ScalarValue::Int32(n) => Ok(n.into_pyobject(py)?.into_any().unbind()),
        ScalarValue::Int64(n) => Ok(n.into_pyobject(py)?.into_any().unbind()),
        ScalarValue::UInt64(n) => Ok(n.into_pyobject(py)?.into_any().unbind()),
        ScalarValue::Int128(n) => Ok(n.into_pyobject(py)?.into_any().unbind()),
        ScalarValue::Float64(f) => Ok(f.into_pyobject(py)?.into_any().unbind()),
        ScalarValue::Utf8(s) => Ok(s.into_pyobject(py)?.into_any().unbind()),
        ScalarValue::Binary(b) => Ok(PyBytes::new(py, b).into_any().unbind()),
        ScalarValue::Decimal128 { value, scale, .. } => {
            let dec_cls = py.import("decimal")?.getattr("Decimal")?;
            let dec = dec_cls.call1((format_decimal(*value, *scale),))?;
            Ok(dec.unbind())
        }
        ScalarValue::Date32(days) => {
            let dt = py.import("datetime")?;
            let epoch = dt.getattr("date")?.call1((1970, 1, 1))?;
            let delta = dt.getattr("timedelta")?.call1((*days,))?;
            Ok(epoch.call_method1("__add__", (delta,))?.unbind())
        }
        ScalarValue::Timestamp64 { ticks, unit, tz_id } => {
            let dt = py.import("datetime")?;
            let tz = if *tz_id != 0 {
                dt.getattr("timezone")?.getattr("utc")?
            } else {
                py.None().into_bound(py)
            };
            let epoch = dt
                .getattr("datetime")?
                .call1((1970, 1, 1, 0, 0, 0, 0, tz))?;
            let us: i128 = match unit {
                TimeUnit::Second => i128::from(*ticks) * 1_000_000,
                TimeUnit::Millisecond => i128::from(*ticks) * 1_000,
                TimeUnit::Microsecond => i128::from(*ticks),
                TimeUnit::Nanosecond => i128::from(*ticks).div_euclid(1_000),
            };
            let days = us.div_euclid(86_400_000_000);
            let rem_us = us.rem_euclid(86_400_000_000);
            let secs = rem_us / 1_000_000;
            let micros = rem_us % 1_000_000;
            let delta = dt.getattr("timedelta")?.call1((days, secs, micros))?;
            Ok(epoch.call_method1("__add__", (delta,))?.unbind())
        }
        ScalarValue::Variant(_) => {
            let json_bytes = scalar_to_json_bytes(val).map_err(ffi_err)?;
            let json_str =
                std::str::from_utf8(&json_bytes).map_err(|e| SturyError::new_err(e.to_string()))?;
            let loads = py.import("json")?.getattr("loads")?;
            Ok(loads.call1((json_str,))?.unbind())
        }
        ScalarValue::Struct(fields) => {
            let dict = PyDict::new(py);
            for (k, v) in fields {
                dict.set_item(k.as_ref(), scalar_to_py(py, v)?)?;
            }
            Ok(dict.into_any().unbind())
        }
        ScalarValue::List(items) => {
            let list = PyList::empty(py);
            for item in items {
                list.append(scalar_to_py(py, item)?)?;
            }
            Ok(list.into_any().unbind())
        }
        _ => Ok(py.None()),
    }
}

fn decimal_py_to_scalar(obj: &Bound<'_, PyAny>) -> PyResult<ScalarValue> {
    if !obj.call_method0("is_finite")?.extract::<bool>()? {
        return Err(SturyError::new_err(
            "non-finite decimal.Decimal cannot be converted to Decimal128",
        ));
    }
    let formatted: String = obj.call_method1("__format__", ("f",))?.extract()?;
    let (neg, rest) = match formatted.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, formatted.as_str()),
    };
    let (digits, scale_usize) = match rest.split_once('.') {
        Some((int_part, frac_part)) => (format!("{int_part}{frac_part}"), frac_part.len()),
        None => (rest.to_owned(), 0usize),
    };
    let scale = i8::try_from(scale_usize)
        .map_err(|_| SturyError::new_err("decimal.Decimal scale exceeds i8 range"))?;
    let abs_val: i128 = digits
        .parse()
        .map_err(|_| SturyError::new_err("decimal.Decimal exceeds 128-bit integer range"))?;
    let value = if neg { -abs_val } else { abs_val };
    let sig_digits = digits.trim_start_matches('0').len().max(1);
    let precision = sig_digits.max(scale_usize).min(38) as u8;
    Ok(ScalarValue::Decimal128 {
        value,
        precision,
        scale,
    })
}

/// Converts a Python object (`None`, `bool`, `int`, `float`, `str`, `bytes`, `bytearray`,
/// `datetime.datetime`, `datetime.date`, `decimal.Decimal`, `dict`, or `Sequence`) into a
/// [`ScalarValue`].
pub fn py_to_scalar(obj: &Bound<'_, PyAny>) -> PyResult<ScalarValue> {
    if obj.is_none() {
        return Ok(ScalarValue::Null);
    }
    // Check `bool` BEFORE `int` because `bool` is a subclass of `int` in Python.
    if let Ok(b) = obj.cast::<PyBool>() {
        return Ok(ScalarValue::Bool(b.is_true()));
    }
    if let Ok(i) = obj.cast::<PyInt>() {
        if let Ok(v) = i.extract::<i64>() {
            return Ok(ScalarValue::Int64(v));
        }
        if let Ok(v) = i.extract::<u64>() {
            return Ok(ScalarValue::UInt64(v));
        }
        if let Ok(v) = i.extract::<i128>() {
            return Ok(ScalarValue::Int128(v));
        }
        return Err(SturyError::new_err("integer out of 128-bit range"));
    }
    if let Ok(f) = obj.cast::<PyFloat>() {
        return Ok(ScalarValue::Float64(f.value()));
    }
    if let Ok(s) = obj.cast::<PyString>() {
        return Ok(ScalarValue::Utf8(s.to_cow()?.into_owned()));
    }
    if let Ok(b) = obj.cast::<PyBytes>() {
        return Ok(ScalarValue::Binary(b.as_bytes().to_vec()));
    }
    if let Ok(ba) = obj.cast::<PyByteArray>() {
        return Ok(ScalarValue::Binary(ba.to_vec()));
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let mut out = Vec::with_capacity(dict.len());
        for (k, v) in dict.iter() {
            let key: String = k.extract()?;
            out.push((key.into_boxed_str(), py_to_scalar(&v)?));
        }
        return Ok(ScalarValue::Struct(out));
    }
    if let Ok(list) = obj.cast::<PyList>() {
        let mut out = Vec::with_capacity(list.len());
        for item in list.iter() {
            out.push(py_to_scalar(&item)?);
        }
        return Ok(ScalarValue::List(out));
    }
    if let Ok(tup) = obj.cast::<PyTuple>() {
        let mut out = Vec::with_capacity(tup.len());
        for item in tup.iter() {
            out.push(py_to_scalar(&item)?);
        }
        return Ok(ScalarValue::List(out));
    }

    let py = obj.py();
    let dt_mod = py.import("datetime")?;
    let datetime_cls = dt_mod.getattr("datetime")?;
    // Check `datetime.datetime` BEFORE `datetime.date` because `datetime` subclasses `date`.
    if obj.is_instance(&datetime_cls)? {
        let tzinfo = obj.getattr("tzinfo")?;
        let (norm, tz_id, epoch_tz) = if !tzinfo.is_none() {
            let utc = dt_mod.getattr("timezone")?.getattr("utc")?;
            (obj.call_method1("astimezone", (&utc,))?, 1u16, utc)
        } else {
            (obj.clone(), 0u16, py.None().into_bound(py))
        };
        let epoch = datetime_cls.call1((1970, 1, 1, 0, 0, 0, 0, epoch_tz))?;
        let delta = norm.call_method1("__sub__", (epoch,))?;
        let days: i128 = delta.getattr("days")?.extract()?;
        let secs: i128 = delta.getattr("seconds")?.extract()?;
        let micros: i128 = delta.getattr("microseconds")?.extract()?;
        let ticks = i64::try_from(days * 86_400_000_000 + secs * 1_000_000 + micros)
            .map_err(|_| SturyError::new_err("datetime timestamp exceeds i64 microsecond range"))?;
        return Ok(ScalarValue::Timestamp64 {
            ticks,
            unit: TimeUnit::Microsecond,
            tz_id,
        });
    }
    let date_cls = dt_mod.getattr("date")?;
    if obj.is_instance(&date_cls)? {
        let epoch = date_cls.call1((1970, 1, 1))?;
        let delta = obj.call_method1("__sub__", (epoch,))?;
        let days: i32 = delta.getattr("days")?.extract()?;
        return Ok(ScalarValue::Date32(days));
    }
    let dec_cls = py.import("decimal")?.getattr("Decimal")?;
    if obj.is_instance(&dec_cls)? {
        return decimal_py_to_scalar(obj);
    }
    if let Ok(seq) = obj.cast::<PySequence>() {
        let len = seq.len()?;
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            out.push(py_to_scalar(&seq.get_item(i)?)?);
        }
        return Ok(ScalarValue::List(out));
    }
    Err(PyTypeError::new_err(format!(
        "unsupported Python value type `{}` for stury scalar",
        obj.get_type().name()?
    )))
}

/// Converts a Python value (or raw JSON bytes/str when `raw_json` is true) into a [`ValueSpec`].
pub fn py_to_value_spec(obj: &Bound<'_, PyAny>, raw_json: bool) -> PyResult<ValueSpec> {
    if raw_json {
        let bytes = extract_bytes(obj)?;
        let tape = stury::formats::json::build(&bytes)
            .map_err(|e| SturySyntaxError::new_err(format!("invalid JSON value: {e}")))?;
        return Ok(ValueSpec::from_scalar(&tape.to_scalar(0)));
    }
    let scalar = py_to_scalar(obj)?;
    if let ScalarValue::Decimal128 { value, scale, .. } = scalar {
        let s = format_decimal(value, scale);
        let tape = stury::formats::json::build(s.as_bytes())
            .map_err(|e| SturySyntaxError::new_err(format!("invalid Decimal value: {e}")))?;
        return Ok(ValueSpec::from_scalar(&tape.to_scalar(0)));
    }
    Ok(ValueSpec::from_scalar(&scalar))
}
