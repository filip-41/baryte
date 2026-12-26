//! Lossless byte-preserving CST edit session (`EditSession`, `open_edit`).

use std::sync::Mutex;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use stury::{EditOptions, EditTarget, InsertSpec, Position};
use stury_c::edit::{OwnedStep, parse_json_pointer, with_owned_pointer_retry};

use crate::convert::{extract_bytes, parse_format, py_to_value_spec, resolve_format};
use crate::error::{SturyError, ffi_err, stury_err};

/// Thread-safe lossless CST edit session preserving comments, formatting, and untouched bytes.
#[pyclass(frozen, module = "stury")]
pub struct EditSession {
    inner: Mutex<Option<stury::EditSession>>,
}

impl EditSession {
    fn with_session<T>(
        &self,
        f: impl FnOnce(&mut stury::EditSession) -> PyResult<T>,
    ) -> PyResult<T> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| SturyError::new_err("EditSession lock poisoned"))?;
        let sess = guard
            .as_mut()
            .ok_or_else(|| SturyError::new_err("EditSession is closed"))?;
        f(sess)
    }
}

/// Opens a lossless byte-preserving CST edit session over `data`.
#[pyfunction]
#[pyo3(signature = (data, format=None))]
pub fn open_edit(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    format: Option<&str>,
) -> PyResult<EditSession> {
    let bytes = extract_bytes(data)?;
    let fmt_opt = format.map(str::to_owned);
    let session = py.detach(move || {
        stury::edit(&bytes, resolve_format(&bytes, fmt_opt.as_deref())?).map_err(stury_err)
    })?;
    Ok(EditSession {
        inner: Mutex::new(Some(session)),
    })
}

#[pymethods]
impl EditSession {
    #[pyo3(signature = (ptr, value, *, raw_json=false))]
    fn set(
        &self,
        py: Python<'_>,
        ptr: &str,
        value: &Bound<'_, PyAny>,
        raw_json: bool,
    ) -> PyResult<()> {
        let owned = parse_json_pointer(ptr).map_err(ffi_err)?;
        let spec = py_to_value_spec(value, raw_json)?;
        py.detach(move || {
            self.with_session(|s| {
                with_owned_pointer_retry(&owned, |steps| {
                    s.set(EditTarget::Path(steps), spec.clone())
                })
                .map_err(ffi_err)
            })
        })
    }

    fn delete(&self, py: Python<'_>, ptr: &str) -> PyResult<()> {
        let owned = parse_json_pointer(ptr).map_err(ffi_err)?;
        py.detach(move || {
            self.with_session(|s| {
                with_owned_pointer_retry(&owned, |steps| s.delete(EditTarget::Path(steps)))
                    .map_err(ffi_err)
            })
        })
    }

    #[pyo3(signature = (ptr, value, *, key=None, index=None, raw_json=false))]
    fn insert(
        &self,
        py: Python<'_>,
        ptr: &str,
        value: &Bound<'_, PyAny>,
        key: Option<&str>,
        index: Option<i64>,
        raw_json: bool,
    ) -> PyResult<()> {
        let pos = match index {
            None | Some(-1) => Position::Last,
            Some(0) => Position::First,
            Some(i) if i > 0 => Position::At(i as usize),
            Some(i) => {
                return Err(PyValueError::new_err(format!(
                    "insert index must be >= -1, got {i}"
                )));
            }
        };
        let owned = parse_json_pointer(ptr).map_err(ffi_err)?;
        let spec_val = py_to_value_spec(value, raw_json)?;
        let key_owned = key.map(str::to_owned);
        py.detach(move || {
            self.with_session(|sess| {
                if let Some(k) = key_owned {
                    return with_owned_pointer_retry(&owned, |steps| {
                        sess.insert(
                            EditTarget::Path(steps),
                            pos,
                            InsertSpec::Member {
                                key: k.clone(),
                                value: spec_val.clone(),
                            },
                        )
                    })
                    .map(|_| ())
                    .map_err(ffi_err);
                }
                match with_owned_pointer_retry(&owned, |steps| {
                    sess.insert(
                        EditTarget::Path(steps),
                        pos,
                        InsertSpec::Item(spec_val.clone()),
                    )
                }) {
                    Ok(_) => Ok(()),
                    Err(err) if index.is_none() && !owned.is_empty() => {
                        let (parent, last) = owned.split_at(owned.len() - 1);
                        let member_key = match &last[0] {
                            OwnedStep::Key(k) => k.clone(),
                            OwnedStep::Index(i) => i.to_string(),
                        };
                        with_owned_pointer_retry(parent, |psteps| {
                            sess.insert(
                                EditTarget::Path(psteps),
                                Position::Last,
                                InsertSpec::Member {
                                    key: member_key.clone(),
                                    value: spec_val.clone(),
                                },
                            )
                        })
                        .map(|_| ())
                        .map_err(|_| ffi_err(err))
                    }
                    Err(err) => Err(ffi_err(err)),
                }
            })
        })
    }

    #[pyo3(signature = (target_format=None, *, reflow=false, edit_anchors=false, verify=false))]
    fn commit<'py>(
        &self,
        py: Python<'py>,
        target_format: Option<&str>,
        reflow: bool,
        edit_anchors: bool,
        verify: bool,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let target_format = target_format.map(parse_format).transpose()?;
        let out = py.detach(move || {
            self.with_session(|sess| {
                let opts = EditOptions {
                    reflow,
                    edit_anchors,
                    verify,
                    target_format,
                    ..EditOptions::default()
                };
                Ok(sess
                    .commit(opts)
                    .map_err(|e| stury_err(stury::Error::from(e)))?
                    .bytes)
            })
        })?;
        Ok(PyBytes::new(py, &out))
    }

    fn close(&self, py: Python<'_>) {
        py.detach(|| {
            if let Ok(mut guard) = self.inner.lock() {
                let old = guard.take();
                drop(guard);
                drop(old);
            }
        });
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
        self.close(py);
        false
    }
}
