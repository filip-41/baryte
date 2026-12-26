//! Zero-copy Apache Arrow PyCapsule Interface (`__arrow_c_schema__`, `__arrow_c_array__`,
//! `__arrow_c_stream__`) and `from_arrow()` importer, reusing `stury_c::arrow` directly.

use std::ffi::{CStr, c_void};
use std::ptr;
use std::sync::{Arc, Mutex};

use pyo3::exceptions::{PyNotImplementedError, PyTypeError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::sync::critical_section::with_critical_section;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};
use stury::host::{AtomicCancelToken, CancelToken, InlineExecutor, NeverCancel};
use stury::lang::sql::{ColumnDef, TableSchema};
use stury::model::columnar::{ColumnData, ColumnVector, LogicalType, OwnedBatch, ScalarValue};
use stury::ops::query::{BatchTableSource, QueryEngine, TableSource};
use stury_c::arrow::export::{export_batch, export_batch_schema};
use stury_c::arrow::import::import_batch;
use stury_c::arrow::stream::{
    StreamNext, extract_schema_names, stream_from_batches, stream_from_query_plan_with_cancel,
};
use stury_c::arrow::{ArrowArray, ArrowArrayStream, ArrowSchema};
use stury_c::ops::{query_table_batches_stream, serialize_batches_to_format};

use crate::convert::{SIGNAL_POLL_INTERVAL, make_write_options, parse_format, scalar_to_py};
use crate::error::{SturyError, arrow_err, ffi_err};

const ARROW_SCHEMA_NAME: &CStr = c"arrow_schema";
const ARROW_ARRAY_NAME: &CStr = c"arrow_array";
const ARROW_STREAM_NAME: &CStr = c"arrow_array_stream";

trait ArrowCapsuleItem: Sized {
    const NAME: &'static CStr;
    fn release(&mut self);
}

impl ArrowCapsuleItem for ArrowSchema {
    const NAME: &'static CStr = ARROW_SCHEMA_NAME;
    fn release(&mut self) {
        self.release_in_place();
    }
}

impl ArrowCapsuleItem for ArrowArray {
    const NAME: &'static CStr = ARROW_ARRAY_NAME;
    fn release(&mut self) {
        self.release_in_place();
    }
}

impl ArrowCapsuleItem for ArrowArrayStream {
    const NAME: &'static CStr = ARROW_STREAM_NAME;
    fn release(&mut self) {
        self.release_in_place();
    }
}

/// Generic PyCapsule destructor calling `release` ONLY if the Arrow struct was not consumed.
///
/// Queries the capsule's current name so consumers renaming consumed capsules (e.g.
/// `"used_arrow_array"`) never leak `Box<T>` or leave a pending exception inside `tp_dealloc`.
///
/// # Safety
/// Invoked by CPython when garbage-collecting a `PyCapsule` created by [`into_capsule`].
unsafe extern "C" fn capsule_destructor<T: ArrowCapsuleItem>(capsule: *mut ffi::PyObject) {
    // SAFETY: CPython passes the live `PyCapsule` being finalized.
    let name = unsafe { ffi::PyCapsule_GetName(capsule) };
    // SAFETY: Checking/clearing thread error state is safe with the GIL / during `tp_dealloc`.
    if unsafe { !ffi::PyErr_Occurred().is_null() } {
        // SAFETY: Clearing pending error prevents `SystemError` inside `tp_dealloc`.
        unsafe { ffi::PyErr_Clear() };
        return;
    }
    // SAFETY: `name` matches the capsule's current name (including renamed `"used_arrow_*"`).
    let ptr = unsafe { ffi::PyCapsule_GetPointer(capsule, name) };
    if ptr.is_null() {
        // SAFETY: Clear any error set by `PyCapsule_GetPointer` inside `tp_dealloc`.
        unsafe { ffi::PyErr_Clear() };
        return;
    }
    // SAFETY: `ptr` came from `Box::into_raw(Box::new(val))` in `into_capsule`.
    let mut boxed = unsafe { Box::from_raw(ptr.cast::<T>()) };
    boxed.release();
}

/// Wraps an owned Arrow C Data/Stream struct in a spec-compliant `PyCapsule`.
fn into_capsule<T: ArrowCapsuleItem>(py: Python<'_>, val: T) -> PyResult<Py<PyAny>> {
    let raw = Box::into_raw(Box::new(val));
    // SAFETY: `raw` is a valid heap allocation; on failure we reclaim and release it below.
    let cap_ptr = unsafe {
        ffi::PyCapsule_New(
            raw.cast::<c_void>(),
            T::NAME.as_ptr(),
            Some(capsule_destructor::<T>),
        )
    };
    if cap_ptr.is_null() {
        // SAFETY: `PyCapsule_New` failed, so ownership of `raw` remains with us.
        let mut boxed = unsafe { Box::from_raw(raw) };
        boxed.release();
        return Err(PyErr::fetch(py));
    }
    // SAFETY: `cap_ptr` is a newly created owned `PyCapsule` reference.
    Ok(unsafe { Bound::from_owned_ptr(py, cap_ptr) }.unbind())
}

/// `Send` RAII owner for Arrow C Data/Stream structs moved across `py.detach` or held in `Mutex`.
struct OwnedArrow<T: ArrowCapsuleItem>(T);

// SAFETY: Inner Arrow C struct is exclusively owned and never aliased concurrently.
unsafe impl<T: ArrowCapsuleItem> Send for OwnedArrow<T> {}

impl<T: ArrowCapsuleItem> Drop for OwnedArrow<T> {
    fn drop(&mut self) {
        self.0.release();
    }
}

impl<T: ArrowCapsuleItem> OwnedArrow<T> {
    fn into_inner(mut self, empty: T) -> T {
        std::mem::replace(&mut self.0, empty)
    }
}

fn reject_requested_schema(requested_schema: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
    if requested_schema.is_some() {
        return Err(PyNotImplementedError::new_err(
            "requested_schema casting is not supported",
        ));
    }
    Ok(())
}

fn export_schema_capsule(
    py: Python<'_>,
    names: &[String],
    schema: &[LogicalType],
) -> PyResult<Py<PyAny>> {
    into_capsule(py, export_batch_schema(names, schema).map_err(arrow_err)?)
}

fn export_stream_capsule(
    py: Python<'_>,
    names: &[String],
    schema: &[LogicalType],
    batches: Vec<OwnedBatch>,
    requested_schema: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    reject_requested_schema(requested_schema)?;
    let stream =
        stream_from_batches(names.to_vec(), schema.to_vec(), batches).map_err(arrow_err)?;
    into_capsule(py, stream)
}

#[allow(clippy::too_many_arguments)]
fn batches_to_bytes<'py>(
    py: Python<'py>,
    names: Arc<[String]>,
    schema: Arc<[LogicalType]>,
    batches: Arc<[OwnedBatch]>,
    format: &str,
    compact: bool,
    sort_keys: bool,
    ascii: bool,
    tab: bool,
    refuse_facts: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let to = parse_format(format)?;
    let opts = make_write_options(compact, sort_keys, ascii, tab, refuse_facts);
    let bytes = py.detach(|| {
        serialize_batches_to_format(&names, &schema, &batches, to, opts, None).map_err(ffi_err)
    })?;
    Ok(PyBytes::new(py, &bytes))
}

fn query_batches_arrow(
    py: Python<'_>,
    names: Arc<[String]>,
    schema: Arc<[LogicalType]>,
    batches: Arc<[OwnedBatch]>,
    expr: &str,
    lang: &str,
) -> PyResult<RecordBatchStream> {
    let (e, l) = (expr.to_owned(), lang.to_owned());
    py.detach(|| {
        let (stream, cancel) =
            query_table_batches_stream(&names, &schema, &batches, &e, &l).map_err(ffi_err)?;
        Ok(RecordBatchStream::new(stream, cancel))
    })
}

fn batches_to_pydict(
    py: Python<'_>,
    names: &[String],
    batches: &[OwnedBatch],
) -> PyResult<Py<PyAny>> {
    let dict = PyDict::new(py);
    for (ci, name) in names.iter().enumerate() {
        let col = PyList::empty(py);
        for b in batches {
            for i in 0..b.len() {
                let p = b.sel.as_ref().map_or(i, |s| s[i] as usize);
                col.append(scalar_to_py(py, &b.columns[ci].slice_row_typed_scalar(p))?)?;
            }
        }
        dict.set_item(name.as_str(), col)?;
    }
    Ok(dict.into_any().unbind())
}

fn batches_to_pylist(
    py: Python<'_>,
    names: &[String],
    batches: &[OwnedBatch],
) -> PyResult<Py<PyAny>> {
    let out = PyList::empty(py);
    for b in batches {
        for i in 0..b.len() {
            let p = b.sel.as_ref().map_or(i, |s| s[i] as usize);
            let row = PyDict::new(py);
            for (ci, name) in names.iter().enumerate() {
                row.set_item(
                    name.as_str(),
                    scalar_to_py(py, &b.columns[ci].slice_row_typed_scalar(p))?,
                )?;
            }
            out.append(row)?;
        }
    }
    Ok(out.into_any().unbind())
}

fn build_empty_batch(schema: &[LogicalType]) -> OwnedBatch {
    let columns = schema
        .iter()
        .map(|ty| {
            ColumnVector::new(
                ty.clone(),
                ColumnData::Constant {
                    value: ScalarValue::Null,
                    len: 0,
                },
            )
        })
        .collect();
    OwnedBatch {
        columns,
        sel: None,
        raw_len: 0,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    }
}

/// Immutable columnar record batch implementing the Apache Arrow PyCapsule Interface.
#[pyclass(frozen, module = "stury")]
pub struct RecordBatch {
    names: Arc<[String]>,
    schema: Arc<[LogicalType]>,
    batch: OwnedBatch,
}

impl RecordBatch {
    pub fn from_parts(names: Vec<String>, batch: OwnedBatch) -> Self {
        let schema: Vec<LogicalType> = batch
            .columns
            .iter()
            .map(|c| c.logical_type.clone())
            .collect();
        Self {
            names: Arc::from(names),
            schema: Arc::from(schema),
            batch,
        }
    }
}

#[pymethods]
impl RecordBatch {
    #[getter]
    fn num_rows(&self) -> usize {
        self.batch.len()
    }
    #[getter]
    fn num_columns(&self) -> usize {
        self.names.len()
    }
    #[getter]
    fn column_names(&self) -> Vec<String> {
        self.names.to_vec()
    }
    fn __len__(&self) -> usize {
        self.batch.len()
    }
    fn __repr__(&self) -> String {
        format!(
            "RecordBatch(rows={}, columns={:?})",
            self.batch.len(),
            &*self.names
        )
    }

    fn __arrow_c_schema__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        export_schema_capsule(py, &self.names, &self.schema)
    }

    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_array__(
        &self,
        py: Python<'_>,
        requested_schema: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        reject_requested_schema(requested_schema)?;
        let (schema, array) = export_batch(&self.names, self.batch.clone()).map_err(arrow_err)?;
        Ok(
            PyTuple::new(py, [into_capsule(py, schema)?, into_capsule(py, array)?])?
                .into_any()
                .unbind(),
        )
    }

    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_stream__(
        &self,
        py: Python<'_>,
        requested_schema: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        export_stream_capsule(
            py,
            &self.names,
            &self.schema,
            vec![self.batch.clone()],
            requested_schema,
        )
    }

    fn to_pydict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        batches_to_pydict(py, &self.names, std::slice::from_ref(&self.batch))
    }

    fn to_pylist(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        batches_to_pylist(py, &self.names, std::slice::from_ref(&self.batch))
    }

    #[pyo3(signature = (format, *, compact=false, sort_keys=false, ascii=false, tab=false, refuse_facts=false))]
    #[allow(clippy::too_many_arguments)]
    fn to_bytes<'py>(
        &self,
        py: Python<'py>,
        format: &str,
        compact: bool,
        sort_keys: bool,
        ascii: bool,
        tab: bool,
        refuse_facts: bool,
    ) -> PyResult<Bound<'py, PyBytes>> {
        batches_to_bytes(
            py,
            Arc::clone(&self.names),
            Arc::clone(&self.schema),
            Arc::from([self.batch.clone()]),
            format,
            compact,
            sort_keys,
            ascii,
            tab,
            refuse_facts,
        )
    }

    #[pyo3(signature = (expr, lang="sql"))]
    fn query_arrow(&self, py: Python<'_>, expr: &str, lang: &str) -> PyResult<RecordBatchStream> {
        query_batches_arrow(
            py,
            Arc::clone(&self.names),
            Arc::clone(&self.schema),
            Arc::from([self.batch.clone()]),
            expr,
            lang,
        )
    }
}

/// Immutable multi-batch columnar table implementing the Apache Arrow PyCapsule Interface.
#[pyclass(frozen, module = "stury")]
pub struct Table {
    names: Arc<[String]>,
    schema: Arc<[LogicalType]>,
    batches: Arc<[OwnedBatch]>,
}

impl Table {
    pub fn from_parts(
        names: Vec<String>,
        schema: Vec<LogicalType>,
        batches: Vec<OwnedBatch>,
    ) -> Self {
        Self {
            names: Arc::from(names),
            schema: Arc::from(schema),
            batches: Arc::from(batches),
        }
    }
}

#[pymethods]
impl Table {
    #[getter]
    fn num_rows(&self) -> usize {
        self.batches.iter().map(OwnedBatch::len).sum()
    }
    #[getter]
    fn num_columns(&self) -> usize {
        self.names.len()
    }
    #[getter]
    fn column_names(&self) -> Vec<String> {
        self.names.to_vec()
    }
    #[getter]
    fn num_batches(&self) -> usize {
        self.batches.len()
    }
    fn to_batches(&self) -> Vec<RecordBatch> {
        self.batches
            .iter()
            .map(|b| RecordBatch {
                names: Arc::clone(&self.names),
                schema: Arc::clone(&self.schema),
                batch: b.clone(),
            })
            .collect()
    }
    fn __len__(&self) -> usize {
        self.num_rows()
    }
    fn __repr__(&self) -> String {
        format!(
            "Table(rows={}, batches={}, columns={:?})",
            self.num_rows(),
            self.batches.len(),
            &*self.names
        )
    }

    fn __arrow_c_schema__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        export_schema_capsule(py, &self.names, &self.schema)
    }

    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_stream__(
        &self,
        py: Python<'_>,
        requested_schema: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        export_stream_capsule(
            py,
            &self.names,
            &self.schema,
            self.batches.to_vec(),
            requested_schema,
        )
    }

    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_array__(
        &self,
        py: Python<'_>,
        requested_schema: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        reject_requested_schema(requested_schema)?;
        let (names, schema, batches) = (
            Arc::clone(&self.names),
            Arc::clone(&self.schema),
            Arc::clone(&self.batches),
        );
        let (exp_schema, exp_array) = py.detach(move || {
            let single = match batches.len() {
                0 => build_empty_batch(&schema),
                1 => batches[0].clone(),
                _ => {
                    let total_rows: usize = batches.iter().map(OwnedBatch::len).sum();
                    let mut rows = Vec::with_capacity(total_rows);
                    for b in batches.iter() {
                        for i in 0..b.len() {
                            let p = b.sel.as_ref().map_or(i, |s| s[i] as usize);
                            rows.push(
                                (0..names.len())
                                    .map(|c| b.columns[c].slice_row_typed_scalar(p))
                                    .collect(),
                            );
                        }
                    }
                    let cols: Vec<ColumnDef> = names
                        .iter()
                        .zip(schema.iter())
                        .map(|(n, ty)| ColumnDef::new(n.clone(), ty.clone()))
                        .collect();
                    let src = BatchTableSource::from_rows(TableSchema { columns: cols }, &rows)
                        .map_err(|e| SturyError::new_err(e.to_string()))?;
                    src.scan(None, &[], &InlineExecutor, &NeverCancel)
                        .map_err(|e| SturyError::new_err(e.to_string()))?
                        .into_iter()
                        .next()
                        .unwrap_or_else(|| build_empty_batch(&schema))
                }
            };
            let (s, a) = export_batch(&names, single).map_err(arrow_err)?;
            Ok::<_, PyErr>((OwnedArrow(s), OwnedArrow(a)))
        })?;
        Ok(PyTuple::new(
            py,
            [
                into_capsule(py, exp_schema.into_inner(ArrowSchema::empty()))?,
                into_capsule(py, exp_array.into_inner(ArrowArray::empty()))?,
            ],
        )?
        .into_any()
        .unbind())
    }

    fn to_pydict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        batches_to_pydict(py, &self.names, &self.batches)
    }

    pub fn to_pylist(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        batches_to_pylist(py, &self.names, &self.batches)
    }

    #[pyo3(signature = (format, *, compact=false, sort_keys=false, ascii=false, tab=false, refuse_facts=false))]
    #[allow(clippy::too_many_arguments)]
    fn to_bytes<'py>(
        &self,
        py: Python<'py>,
        format: &str,
        compact: bool,
        sort_keys: bool,
        ascii: bool,
        tab: bool,
        refuse_facts: bool,
    ) -> PyResult<Bound<'py, PyBytes>> {
        batches_to_bytes(
            py,
            Arc::clone(&self.names),
            Arc::clone(&self.schema),
            Arc::clone(&self.batches),
            format,
            compact,
            sort_keys,
            ascii,
            tab,
            refuse_facts,
        )
    }

    #[pyo3(signature = (expr, lang="sql"))]
    fn query(&self, py: Python<'_>, expr: &str, lang: &str) -> PyResult<Py<PyAny>> {
        self.query_arrow(py, expr, lang)?
            .read_all(py)?
            .to_pylist(py)
    }

    #[pyo3(signature = (expr, lang="sql"))]
    fn query_arrow(&self, py: Python<'_>, expr: &str, lang: &str) -> PyResult<RecordBatchStream> {
        query_batches_arrow(
            py,
            Arc::clone(&self.names),
            Arc::clone(&self.schema),
            Arc::clone(&self.batches),
            expr,
            lang,
        )
    }
}

struct StreamInner {
    stream: Option<OwnedArrow<ArrowArrayStream>>,
    cancel: Option<Arc<AtomicCancelToken>>,
    cached_schema: Option<OwnedArrow<ArrowSchema>>,
}

enum PullStep {
    Batch(RecordBatch),
    Pending,
    Eos,
}

/// Streaming zero-copy Apache Arrow record batch stream (`__arrow_c_stream__`, iterator,
/// context manager, and cooperative Ctrl-C / `AtomicCancelToken` cancellation).
#[pyclass(frozen, module = "stury")]
pub struct RecordBatchStream {
    inner: Mutex<StreamInner>,
}

impl RecordBatchStream {
    pub fn new(stream: ArrowArrayStream, cancel: Option<Arc<AtomicCancelToken>>) -> Self {
        Self {
            inner: Mutex::new(StreamInner {
                stream: Some(OwnedArrow(stream)),
                cancel,
                cached_schema: None,
            }),
        }
    }

    pub fn from_query_plan(
        engine: QueryEngine,
        plan: stury::ops::query::QueryPlan,
    ) -> PyResult<Self> {
        let cancel = Arc::new(AtomicCancelToken::new());
        let stream = stream_from_query_plan_with_cancel(engine, plan, Arc::clone(&cancel))
            .map_err(arrow_err)?;
        Ok(Self::new(stream, Some(cancel)))
    }

    fn pull_next_batch(&self, py: Python<'_>) -> PyResult<Option<RecordBatch>> {
        loop {
            if let Err(sig_err) = py.check_signals() {
                self.cancel_and_close(py);
                return Err(sig_err);
            }
            let step = py.detach(|| -> PyResult<PullStep> {
                let mut guard = self
                    .inner
                    .lock()
                    .map_err(|_| SturyError::new_err("Arrow stream lock poisoned"))?;
                let inner = &mut *guard;
                let Some(ss) = inner.stream.as_mut() else {
                    return Ok(PullStep::Eos);
                };
                if inner.cached_schema.is_none() {
                    match ss
                        .0
                        .get_schema_timeout(SIGNAL_POLL_INTERVAL)
                        .map_err(arrow_err)?
                    {
                        Some(schema) => inner.cached_schema = Some(OwnedArrow(schema)),
                        None => return Ok(PullStep::Pending),
                    }
                }
                match ss
                    .0
                    .get_next_timeout(SIGNAL_POLL_INTERVAL)
                    .map_err(arrow_err)?
                {
                    StreamNext::Pending => Ok(PullStep::Pending),
                    StreamNext::Eos => {
                        let old_stream = inner.stream.take();
                        drop(guard);
                        drop(old_stream);
                        Ok(PullStep::Eos)
                    }
                    StreamNext::Batch(array) => {
                        let array_guard = OwnedArrow(array);
                        let schema_ref = &inner
                            .cached_schema
                            .as_ref()
                            .ok_or_else(|| SturyError::new_err("missing cached Arrow schema"))?
                            .0;
                        // SAFETY: `schema_ref` and `array_guard.0` are valid live Arrow C structs.
                        let (names, batch) = unsafe { import_batch(schema_ref, &array_guard.0) }
                            .map_err(arrow_err)?;
                        Ok(PullStep::Batch(RecordBatch::from_parts(names, batch)))
                    }
                }
            })?;
            match step {
                PullStep::Pending => continue,
                PullStep::Eos => return Ok(None),
                PullStep::Batch(rb) => {
                    if let Err(sig_err) = py.check_signals() {
                        self.cancel_and_close(py);
                        return Err(sig_err);
                    }
                    return Ok(Some(rb));
                }
            }
        }
    }

    fn cancel_and_close(&self, py: Python<'_>) {
        py.detach(|| {
            if let Ok(mut guard) = self.inner.lock() {
                if let Some(c) = &guard.cancel {
                    c.cancel();
                }
                let old_stream = guard.stream.take();
                let old_schema = guard.cached_schema.take();
                // Drop mutex guard BEFORE joining the producer thread inside `OwnedArrow::drop`.
                drop(guard);
                drop(old_stream);
                drop(old_schema);
            }
        });
    }
}

#[pymethods]
impl RecordBatchStream {
    fn __arrow_c_schema__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        loop {
            if let Err(sig_err) = py.check_signals() {
                self.cancel_and_close(py);
                return Err(sig_err);
            }
            let maybe = py.detach(|| -> PyResult<Option<OwnedArrow<ArrowSchema>>> {
                let mut guard = self
                    .inner
                    .lock()
                    .map_err(|_| SturyError::new_err("Arrow stream lock poisoned"))?;
                let ss = guard.stream.as_mut().ok_or_else(|| {
                    SturyError::new_err("Arrow stream already consumed or closed")
                })?;
                ss.0.get_schema_timeout(SIGNAL_POLL_INTERVAL)
                    .map(|opt| opt.map(OwnedArrow))
                    .map_err(arrow_err)
            })?;
            if let Some(schema) = maybe {
                return into_capsule(py, schema.into_inner(ArrowSchema::empty()));
            }
        }
    }

    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_stream__(
        &self,
        py: Python<'_>,
        requested_schema: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        reject_requested_schema(requested_schema)?;
        let (owned, old_schema) = {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| SturyError::new_err("Arrow stream lock poisoned"))?;
            let ss = guard
                .stream
                .take()
                .ok_or_else(|| SturyError::new_err("Arrow stream already consumed or closed"))?;
            // Detach cancel token so subsequent `close()` / `__exit__` never cancels the exported capsule.
            guard.cancel = None;
            let old_schema = guard.cached_schema.take();
            (ss.into_inner(ArrowArrayStream::empty()), old_schema)
        };
        drop(old_schema);
        into_capsule(py, owned)
    }

    pub fn read_all(&self, py: Python<'_>) -> PyResult<Table> {
        let is_open = self
            .inner
            .lock()
            .map_err(|_| SturyError::new_err("Arrow stream lock poisoned"))?
            .stream
            .is_some();
        if !is_open {
            return Err(SturyError::new_err(
                "Arrow stream already consumed or closed",
            ));
        }

        let (mut names, mut types, mut batches) = (None, None, Vec::new());
        while let Some(rb) = self.pull_next_batch(py)? {
            if names.is_none() {
                names = Some(rb.names.to_vec());
                types = Some(rb.schema.to_vec());
            }
            batches.push(rb.batch);
        }
        let final_names = match names {
            Some(n) => n,
            None => self
                .inner
                .lock()
                .ok()
                .and_then(|g| g.cached_schema.as_ref().map(|s| extract_schema_names(&s.0)))
                .unwrap_or_default(),
        };
        let final_types = types.unwrap_or_else(|| vec![LogicalType::Null; final_names.len()]);
        Ok(Table::from_parts(final_names, final_types, batches))
    }

    fn cancel(&self, py: Python<'_>) {
        self.cancel_and_close(py);
    }
    fn close(&self, py: Python<'_>) {
        self.cancel_and_close(py);
    }
    #[getter]
    fn is_cancelled(&self) -> bool {
        self.inner
            .lock()
            .ok()
            .and_then(|g| g.cancel.as_ref().map(|c| c.is_cancelled()))
            .unwrap_or(false)
    }
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __next__(&self, py: Python<'_>) -> PyResult<Option<RecordBatch>> {
        self.pull_next_batch(py)
    }
    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    #[pyo3(signature = (exc_type=None, exc_val=None, exc_tb=None))]
    fn __exit__(
        &self,
        py: Python<'_>,
        exc_type: Option<&Bound<'_, PyAny>>,
        exc_val: Option<&Bound<'_, PyAny>>,
        exc_tb: Option<&Bound<'_, PyAny>>,
    ) -> bool {
        let _ = (exc_type, exc_val, exc_tb);
        self.cancel_and_close(py);
        false
    }
    fn __repr__(&self) -> String {
        let open = self
            .inner
            .lock()
            .map(|g| g.stream.is_some())
            .unwrap_or(false);
        format!("RecordBatchStream(open={open})")
    }
}

/// Atomically takes ownership of an Arrow C Data/Stream struct from a `PyCapsule` inside a
/// free-threaded PyO3 critical section so concurrent callers cannot double-consume/double-free.
fn take_from_capsule<T: ArrowCapsuleItem>(
    cap: &Bound<'_, PyAny>,
    empty: T,
    label: &str,
) -> PyResult<OwnedArrow<T>> {
    with_critical_section(cap, || {
        let raw_obj = cap.as_ptr();
        // SAFETY: `raw_obj` is a valid Python object owned by `cap`; `PyCapsule_IsValid` checks type & name.
        if unsafe { ffi::PyCapsule_IsValid(raw_obj, T::NAME.as_ptr()) } == 0 {
            return Err(PyTypeError::new_err(format!(
                "expected a valid PyCapsule named `{label}`"
            )));
        }
        // SAFETY: `PyCapsule_IsValid` succeeded above under `with_critical_section`.
        let ptr = unsafe { ffi::PyCapsule_GetPointer(raw_obj, T::NAME.as_ptr()) };
        if ptr.is_null() {
            return Err(SturyError::new_err(format!(
                "Arrow PyCapsule `{label}` is NULL"
            )));
        }
        // SAFETY: `ptr` points to a valid `T` owned by `cap`; serialized by `with_critical_section`.
        Ok(OwnedArrow(unsafe { ptr::replace(ptr.cast::<T>(), empty) }))
    })
}

/// Imports ANY Python object implementing the Apache Arrow PyCapsule Interface
/// (`__arrow_c_stream__` or `__arrow_c_array__`) into a zero-copy stury [`Table`].
#[pyfunction]
pub fn from_arrow(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Table> {
    if obj.hasattr("__arrow_c_stream__")? {
        let cap = obj.call_method0("__arrow_c_stream__")?;
        let owned = take_from_capsule(&cap, ArrowArrayStream::empty(), "arrow_array_stream")?;
        if owned.0.release.is_none() {
            return Err(SturyError::new_err(
                "Arrow stream capsule was already consumed",
            ));
        }
        return RecordBatchStream::new(owned.into_inner(ArrowArrayStream::empty()), None)
            .read_all(py);
    }

    if obj.hasattr("__arrow_c_array__")? {
        let (schema_cap, array_cap): (Bound<'_, PyAny>, Bound<'_, PyAny>) =
            obj.call_method0("__arrow_c_array__")?.extract()?;
        let schema = take_from_capsule(&schema_cap, ArrowSchema::empty(), "arrow_schema")?;
        let array = take_from_capsule(&array_cap, ArrowArray::empty(), "arrow_array")?;

        let (names, batch) = py.detach(move || {
            if schema.0.release.is_none() || array.0.release.is_none() {
                return Err(SturyError::new_err(
                    "Arrow schema or array capsule was already consumed",
                ));
            }
            // SAFETY: Both structs are valid live Arrow C Data structures owned by `OwnedArrow`.
            unsafe { import_batch(&schema.0, &array.0) }.map_err(arrow_err)
        })?;
        let types: Vec<LogicalType> = batch
            .columns
            .iter()
            .map(|c| c.logical_type.clone())
            .collect();
        return Ok(Table::from_parts(names, types, vec![batch]));
    }

    Err(PyTypeError::new_err(
        "object does not implement the Arrow PyCapsule Interface (__arrow_c_stream__ or __arrow_c_array__)",
    ))
}
