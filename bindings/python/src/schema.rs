//! Unified Schema Engine bindings (`Schema`, `ValidationResult`, `compile_schema`, `infer_schema`).

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use stury::ops::schema::{EmptyResolver, SchemaDialect, SchemaDoc, SchemaLoadOptions, load_schema};
use stury_c::schema::{check_schema_doc, infer_schema_doc};

use crate::convert::{extract_bytes, resolve_format, run_detach_or_cancellable};
use crate::error::{SturyError, SturySchemaError, ffi_err, stury_err};

type Finding = (String, String, String);

/// Result of `Schema.check(data)` (truthy when valid; inspects `.valid` and `.errors`).
#[pyclass(frozen, module = "stury")]
pub struct ValidationResult {
    #[pyo3(get)]
    pub valid: bool,
    findings: Vec<Finding>,
}

#[pymethods]
impl ValidationResult {
    #[getter]
    fn errors(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let out = PyList::empty(py);
        for (path, schema_path, msg) in &self.findings {
            let d = PyDict::new(py);
            d.set_item("path", path.as_str())?;
            d.set_item("schema_path", schema_path.as_str())?;
            d.set_item("message", msg.as_str())?;
            out.append(d)?;
        }
        Ok(out.into_any().unbind())
    }
    fn __bool__(&self) -> bool {
        self.valid
    }
    fn __repr__(&self) -> String {
        format!(
            "ValidationResult(valid={}, errors={})",
            self.valid,
            self.findings.len()
        )
    }
}

/// Immutable compiled schema (JSON Schema, SQL DDL, or XSD 1.0), safe to share across threads.
#[pyclass(frozen, module = "stury")]
pub struct Schema {
    doc: Arc<SchemaDoc>,
}

fn resolve_dialect(src: &[u8], format: Option<&str>) -> PyResult<SchemaDialect> {
    if let Some(name) = format {
        return match name.to_ascii_lowercase().as_str() {
            "json" | "jsonschema" | "json-schema" => Ok(SchemaDialect::JsonDraft202012),
            "ddl" | "sql" | "sqlddl" => Ok(SchemaDialect::SqlDdl),
            "xsd" | "xml" => Ok(SchemaDialect::Xsd10),
            other => Err(SturyError::new_err(format!(
                "unknown schema dialect `{other}`"
            ))),
        };
    }
    let clean = src.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(src);
    let head: Vec<u8> = clean
        .iter()
        .copied()
        .skip_while(u8::is_ascii_whitespace)
        .take(8)
        .collect();
    if head.starts_with(b"<") {
        Ok(SchemaDialect::Xsd10)
    } else if head.starts_with(b"{") || head.starts_with(b"true") || head.starts_with(b"false") {
        Ok(SchemaDialect::JsonDraft202012)
    } else {
        Ok(SchemaDialect::SqlDdl)
    }
}

/// Compiles a schema source (`json` / JSON Schema, `ddl` / SQL DDL, or `xsd` / XML Schema).
#[pyfunction]
#[pyo3(signature = (src, format=None))]
pub fn compile_schema(
    py: Python<'_>,
    src: &Bound<'_, PyAny>,
    format: Option<&str>,
) -> PyResult<Schema> {
    let bytes = extract_bytes(src)?;
    let fmt_opt = format.map(str::to_owned);
    let doc = py.detach(move || {
        let dialect = resolve_dialect(&bytes, fmt_opt.as_deref())?;
        load_schema(
            &bytes,
            dialect,
            &SchemaLoadOptions::default(),
            &EmptyResolver,
        )
        .map_err(|e| stury_err(stury::Error::from(e)))
    })?;
    Ok(Schema { doc: Arc::new(doc) })
}

#[pymethods]
impl Schema {
    #[pyo3(signature = (data, format=None, *, raise_on_error=false))]
    fn check(
        &self,
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        format: Option<&str>,
        raise_on_error: bool,
    ) -> PyResult<ValidationResult> {
        let bytes = extract_bytes(data)?;
        let fmt_opt = format.map(str::to_owned);
        let doc = Arc::clone(&self.doc);

        let (valid, findings) = run_detach_or_cancellable(py, bytes.len(), move |cancel| {
            let fmt = resolve_format(&bytes, fmt_opt.as_deref())?;
            check_schema_doc(&doc, &bytes, fmt, false, &*cancel).map_err(ffi_err)
        })?;

        if !valid && raise_on_error {
            let msg = findings.first().map_or_else(
                || String::from("schema validation failed"),
                |(_, _, m)| m.clone(),
            );
            return Err(SturySchemaError::new_err(msg));
        }
        Ok(ValidationResult { valid, findings })
    }
}

/// Infers a JSON Schema Draft 2020-12 string from `data`.
#[pyfunction]
#[pyo3(signature = (data, format=None))]
pub fn infer_schema(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    format: Option<&str>,
) -> PyResult<String> {
    let bytes = extract_bytes(data)?;
    let fmt_opt = format.map(str::to_owned);
    run_detach_or_cancellable(py, bytes.len(), move |cancel| {
        let fmt = resolve_format(&bytes, fmt_opt.as_deref())?;
        infer_schema_doc(&bytes, fmt, &*cancel).map_err(ffi_err)
    })
}
