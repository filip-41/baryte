//! Core top-level functions: `version`, `sniff`, `validate`, `convert`, `diff`, `query`, and
//! `query_arrow` (all releasing the GIL and polling Python signals for cooperative Ctrl-C).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use stury::DiffOptions;
use stury::model::columnar::ScalarValue;
use stury_c::ops::{
    parse_lang_name, query_scalars_cancel, query_stream_with_cancel, scalar_to_json_bytes,
};

use crate::arrow::RecordBatchStream;
use crate::convert::{
    extract_bytes, make_write_options, parse_format, resolve_format, run_cancellable,
    run_detach_or_cancellable, scalar_to_py,
};
use crate::error::{ffi_err, stury_err};

/// Format sniffing metadata returned by [`sniff`].
#[pyclass(frozen, module = "stury")]
pub struct SniffResult {
    #[pyo3(get)]
    pub format: Option<String>,
    #[pyo3(get)]
    pub compression: String,
    #[pyo3(get)]
    pub encoding: String,
    #[pyo3(get)]
    pub confidence: String,
}

#[pymethods]
impl SniffResult {
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let d = PyDict::new(py);
        d.set_item("format", self.format.as_deref())?;
        d.set_item("compression", self.compression.as_str())?;
        d.set_item("encoding", self.encoding.as_str())?;
        d.set_item("confidence", self.confidence.as_str())?;
        Ok(d.into_any().unbind())
    }
    fn __repr__(&self) -> String {
        format!(
            "SniffResult(format={:?}, compression={:?}, encoding={:?}, confidence={:?})",
            self.format, self.compression, self.encoding, self.confidence
        )
    }
    fn __str__(&self) -> String {
        self.format
            .clone()
            .unwrap_or_else(|| String::from("unknown"))
    }
}

/// Returns the `stury` engine version string.
#[pyfunction]
pub fn version() -> &'static str {
    stury::VERSION
}

/// Non-destructively sniffs format, outer compression, text encoding, and confidence from `data`.
#[pyfunction]
pub fn sniff(py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<SniffResult> {
    let bytes = extract_bytes(data)?;
    let res = py.detach(|| stury::sniff(&bytes));
    Ok(SniffResult {
        format: res.format.map(|f| f.to_string()),
        compression: format!("{:?}", res.compression).to_ascii_lowercase(),
        encoding: format!("{:?}", res.encoding).to_ascii_lowercase(),
        confidence: format!("{:?}", res.confidence).to_ascii_lowercase(),
    })
}

/// Strictly validates `data` in `format` (auto-detected via `sniff` when `None`).
#[pyfunction]
#[pyo3(signature = (data, format=None))]
pub fn validate(py: Python<'_>, data: &Bound<'_, PyAny>, format: Option<&str>) -> PyResult<()> {
    let bytes = extract_bytes(data)?;
    let fmt_opt = format.map(str::to_owned);
    run_detach_or_cancellable(py, bytes.len(), move |_cancel| {
        let fmt = resolve_format(&bytes, fmt_opt.as_deref())?;
        stury::validate(&bytes, fmt).map_err(stury_err)
    })
}

/// Converts `data` from `from_format` (auto-detected when `None`) into target format `to`.
#[pyfunction]
#[pyo3(signature = (data, to, from_format=None, *, compact=false, sort_keys=false, ascii=false, tab=false, refuse_facts=false))]
#[allow(clippy::too_many_arguments)]
pub fn convert<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    to: &str,
    from_format: Option<&str>,
    compact: bool,
    sort_keys: bool,
    ascii: bool,
    tab: bool,
    refuse_facts: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let bytes = extract_bytes(data)?;
    let to_fmt = parse_format(to)?;
    let from_opt = from_format.map(str::to_owned);
    let opts = make_write_options(compact, sort_keys, ascii, tab, refuse_facts);
    let out = run_detach_or_cancellable(py, bytes.len(), move |_cancel| {
        let from_fmt = resolve_format(&bytes, from_opt.as_deref())?;
        stury::convert(&bytes, from_fmt, to_fmt, &opts).map_err(stury_err)
    })?;
    Ok(PyBytes::new(py, &out))
}

/// Computes a semantic structural diff between `old` and `new`.
#[pyfunction]
#[pyo3(signature = (old, new, format=None, emit_patch=false, *, new_format=None))]
pub fn diff(
    py: Python<'_>,
    old: &Bound<'_, PyAny>,
    new: &Bound<'_, PyAny>,
    format: Option<&str>,
    emit_patch: bool,
    new_format: Option<&str>,
) -> PyResult<Py<PyAny>> {
    let (old_bytes, new_bytes) = (extract_bytes(old)?, extract_bytes(new)?);
    let (fmt_opt, new_fmt_opt) = (format.map(str::to_owned), new_format.map(str::to_owned));
    let total_len = old_bytes.len().saturating_add(new_bytes.len());

    let patch_str = run_detach_or_cancellable(py, total_len, move |_cancel| {
        let ofmt = resolve_format(&old_bytes, fmt_opt.as_deref())?;
        let nfmt = match new_fmt_opt.as_deref() {
            Some(nf) => parse_format(nf)?,
            None if fmt_opt.is_some() => ofmt,
            None => resolve_format(&new_bytes, None)?,
        };
        stury::diff_formats(&old_bytes, ofmt, &new_bytes, nfmt, &DiffOptions::default())
            .and_then(|res| res.to_json_patch())
            .map_err(stury_err)
    })?;

    if emit_patch {
        return Ok(patch_str.into_pyobject(py)?.into_any().unbind());
    }
    Ok(py
        .import("json")?
        .getattr("loads")?
        .call1((patch_str,))?
        .unbind())
}

/// Evaluates query `expr` in `lang` (`sq`, `jq`, `sql`, `jsonpath`, `xpath`, `css`, `peg`).
#[pyfunction]
#[pyo3(signature = (data, expr, lang="sq", format=None, *, as_arrow=false, as_json=false))]
pub fn query(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    expr: &str,
    lang: &str,
    format: Option<&str>,
    as_arrow: bool,
    as_json: bool,
) -> PyResult<Py<PyAny>> {
    if as_arrow && as_json {
        return Err(PyValueError::new_err(
            "as_arrow and as_json are mutually exclusive",
        ));
    }
    if as_arrow {
        return Ok(Py::new(py, query_arrow(py, data, expr, lang, format)?)?.into_any());
    }
    let bytes = extract_bytes(data)?;
    let lang_id = parse_lang_name(lang).map_err(ffi_err)?;
    let fmt_opt = format.map(parse_format).transpose()?;
    let expr_owned = expr.to_owned();

    let values = run_cancellable(py, move |cancel| {
        query_scalars_cancel(&bytes, fmt_opt, lang_id, &expr_owned, &*cancel).map_err(ffi_err)
    })?;

    if as_json {
        let json_bytes = scalar_to_json_bytes(&ScalarValue::List(values)).map_err(ffi_err)?;
        return Ok(PyBytes::new(py, &json_bytes).into_any().unbind());
    }
    let list = PyList::empty(py);
    for v in &values {
        list.append(scalar_to_py(py, v)?)?;
    }
    Ok(list.into_any().unbind())
}

/// Evaluates query `expr` in `lang` (default `"sql"`) and returns a zero-copy [`RecordBatchStream`].
#[pyfunction]
#[pyo3(signature = (data, expr, lang="sql", format=None))]
pub fn query_arrow(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    expr: &str,
    lang: &str,
    format: Option<&str>,
) -> PyResult<RecordBatchStream> {
    let bytes = extract_bytes(data)?;
    let lang_id = parse_lang_name(lang).map_err(ffi_err)?;
    let fmt_opt = format.map(parse_format).transpose()?;
    let expr_owned = expr.to_owned();

    py.detach(move || {
        let (stream, cancel) =
            query_stream_with_cancel(&bytes, fmt_opt, lang_id, &expr_owned).map_err(ffi_err)?;
        Ok(RecordBatchStream::new(stream, cancel))
    })
}
