//! Embedded ACID/MVCC `.dbsty/` directory database bindings (`Database`, `ReadTx`, `WriteTx`, `open_db`).

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use stury::host::OsStoreVfs;
use stury::model::columnar::ScalarValue;
use stury::ops::query::QueryEngine;
use stury::ops::store::{ColumnSpec, DbEngine, DbOptions, TableDef, attach_db_tables};
use stury_c::db::{decode_pk_scalar, decode_row_scalar, parse_logical_type_name};

use crate::arrow::RecordBatchStream;
use crate::convert::{py_to_scalar, scalar_to_py};
use crate::error::{SturyError, SturyIoError, SturyQueryError, db_err, ffi_err, tx_err};

fn row_to_pydict(py: Python<'_>, def: &TableDef, row: &[ScalarValue]) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    for (col, val) in def.columns.iter().zip(row) {
        d.set_item(col.name.as_str(), scalar_to_py(py, val)?)?;
    }
    Ok(d.into_any().unbind())
}

/// Embedded `.dbsty/` ACID/MVCC database handle (`Send + Sync`, thread-safe).
#[pyclass(frozen, module = "stury")]
pub struct Database {
    engine: Arc<DbEngine>,
}

/// Opens (or creates when `create=True`) a `.dbsty/` directory database at `path`.
#[pyfunction]
#[pyo3(signature = (path, *, create=true, read_only=false))]
pub fn open_db(
    py: Python<'_>,
    path: &Bound<'_, PyAny>,
    create: bool,
    read_only: bool,
) -> PyResult<Database> {
    let path_buf: PathBuf = path.extract()?;
    let engine = py.detach(move || {
        if create && !read_only {
            std::fs::create_dir_all(&path_buf).map_err(|e| SturyIoError::new_err(e.to_string()))?;
        }
        let vfs = Arc::new(OsStoreVfs::new(path_buf));
        if read_only {
            DbEngine::open_read_only(vfs, DbOptions::read_only()).map_err(db_err)
        } else {
            let mut opts = DbOptions::read_write();
            opts.create_if_missing = create;
            DbEngine::open(vfs, opts).map_err(db_err)
        }
    })?;
    Ok(Database { engine })
}

#[pymethods]
impl Database {
    fn read(&self, py: Python<'_>) -> PyResult<ReadTx> {
        let eng = Arc::clone(&self.engine);
        Ok(ReadTx {
            inner: Mutex::new(Some(py.detach(move || eng.begin_read().map_err(db_err))?)),
        })
    }

    fn write(&self, py: Python<'_>) -> PyResult<WriteTx> {
        let eng = Arc::clone(&self.engine);
        let tx = py.detach(move || eng.begin_write().map_err(tx_err))?;
        Ok(WriteTx::new(Arc::clone(&self.engine), tx))
    }

    fn try_write(&self, py: Python<'_>) -> PyResult<WriteTx> {
        let eng = Arc::clone(&self.engine);
        let tx = py.detach(move || eng.try_begin_write().map_err(tx_err))?;
        Ok(WriteTx::new(Arc::clone(&self.engine), tx))
    }

    fn tables(&self, py: Python<'_>) -> Vec<String> {
        let eng = Arc::clone(&self.engine);
        py.detach(move || eng.list_tables().into_iter().map(|t| t.name).collect())
    }

    fn query_arrow(&self, py: Python<'_>, sql: &str) -> PyResult<RecordBatchStream> {
        let (eng, sql_owned) = (Arc::clone(&self.engine), sql.to_owned());
        py.detach(move || {
            let qeng = attach_db_tables(QueryEngine::new(), eng).map_err(db_err)?;
            let plan = qeng
                .compile_sql(&sql_owned)
                .map_err(|e| SturyQueryError::new_err(e.to_string()))?;
            RecordBatchStream::from_query_plan(qeng, plan)
        })
    }

    fn query(&self, py: Python<'_>, sql: &str) -> PyResult<Py<PyAny>> {
        self.query_arrow(py, sql)?.read_all(py)?.to_pylist(py)
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let eng = Arc::clone(&self.engine);
        py.detach(move || eng.close().map_err(db_err))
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
    ) -> PyResult<bool> {
        let _ = (exc_type, exc_val, exc_tb);
        self.close(py)?;
        Ok(false)
    }
}

/// Snapshot Isolation MVCC read transaction (`with db.read() as r:`).
#[pyclass(frozen, module = "stury")]
pub struct ReadTx {
    inner: Mutex<Option<stury::ops::store::ReadTx>>,
}

#[pymethods]
impl ReadTx {
    fn get(
        &self,
        py: Python<'_>,
        table: &str,
        pk: &Bound<'_, PyAny>,
    ) -> PyResult<Option<Py<PyAny>>> {
        let (pk_raw, table_owned) = (py_to_scalar(pk)?, table.to_owned());
        let res = py.detach(move || -> PyResult<Option<(TableDef, Vec<ScalarValue>)>> {
            let guard = self
                .inner
                .lock()
                .map_err(|_| SturyError::new_err("ReadTx lock poisoned"))?;
            let tx = guard
                .as_ref()
                .ok_or_else(|| SturyError::new_err("ReadTx is closed"))?;
            let def = tx
                .table_def(&table_owned)
                .ok_or_else(|| SturyError::new_err(format!("table `{table_owned}` not found")))?;
            let row = tx
                .get(
                    &table_owned,
                    &decode_pk_scalar(&def, pk_raw).map_err(ffi_err)?,
                )
                .map_err(db_err)?;
            Ok(row.map(|r| (def, r)))
        })?;
        res.map(|(def, row)| row_to_pydict(py, &def, &row))
            .transpose()
    }

    fn scan(&self, py: Python<'_>, table: &str) -> PyResult<Py<PyAny>> {
        let table_owned = table.to_owned();
        let (def, rows) = py.detach(move || -> PyResult<(TableDef, Vec<Vec<ScalarValue>>)> {
            let guard = self
                .inner
                .lock()
                .map_err(|_| SturyError::new_err("ReadTx lock poisoned"))?;
            let tx = guard
                .as_ref()
                .ok_or_else(|| SturyError::new_err("ReadTx is closed"))?;
            let def = tx
                .table_def(&table_owned)
                .ok_or_else(|| SturyError::new_err(format!("table `{table_owned}` not found")))?;
            Ok((def, tx.scan_rows(&table_owned).map_err(db_err)?.collect()))
        })?;
        let list = PyList::empty(py);
        for row in &rows {
            list.append(row_to_pydict(py, &def, row)?)?;
        }
        Ok(list.into_any().unbind())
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

struct WriteTxState {
    engine: Arc<DbEngine>,
    tx: stury::ops::store::WriteTx,
    created_tables: Vec<TableDef>,
}

impl WriteTxState {
    fn resolve_table(&self, name: &str) -> PyResult<TableDef> {
        if let Some(def) = self.created_tables.iter().rev().find(|t| t.name == name) {
            return Ok(def.clone());
        }
        self.engine
            .table_def(name)
            .ok_or_else(|| SturyError::new_err(format!("table `{name}` not found")))
    }
}

/// Exclusive read-write transaction (`with db.write() as w:` / `with db.try_write() as w:`).
#[pyclass(frozen, module = "stury")]
pub struct WriteTx {
    inner: Mutex<Option<WriteTxState>>,
}

impl WriteTx {
    fn new(engine: Arc<DbEngine>, tx: stury::ops::store::WriteTx) -> Self {
        Self {
            inner: Mutex::new(Some(WriteTxState {
                engine,
                tx,
                created_tables: Vec::new(),
            })),
        }
    }

    fn with_state<T>(&self, f: impl FnOnce(&mut WriteTxState) -> PyResult<T>) -> PyResult<T> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| SturyError::new_err("WriteTx lock poisoned"))?;
        f(guard
            .as_mut()
            .ok_or_else(|| SturyError::new_err("WriteTx already finished"))?)
    }
}

#[pymethods]
impl WriteTx {
    fn create_table(
        &self,
        py: Python<'_>,
        table: &str,
        columns: &Bound<'_, PyList>,
    ) -> PyResult<()> {
        let (mut specs, mut pk_cols) = (Vec::with_capacity(columns.len()), Vec::new());
        for (idx, item) in columns.iter().enumerate() {
            let dict = item.cast::<PyDict>()?;
            let name: String = dict
                .get_item("name")?
                .ok_or_else(|| SturyError::new_err("column missing `name`"))?
                .extract()?;
            let ty_str: String = dict
                .get_item("type")?
                .ok_or_else(|| SturyError::new_err("column missing `type`"))?
                .extract()?;
            let is_pk: bool = dict
                .get_item("pk")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or(false);
            let mut nullable: bool = dict
                .get_item("nullable")?
                .map(|v| v.extract())
                .transpose()?
                .unwrap_or(true);
            if is_pk {
                nullable = false;
                pk_cols.push(idx);
            }
            specs.push(ColumnSpec {
                name,
                logical_type: parse_logical_type_name(&ty_str).map_err(ffi_err)?,
                nullable,
            });
        }
        if pk_cols.is_empty() && !specs.is_empty() {
            specs[0].nullable = false;
            pk_cols.push(0);
        }
        let table_owned = table.to_owned();
        py.detach(move || {
            self.with_state(|st| {
                let table_id = st
                    .tx
                    .create_table(&table_owned, specs.clone(), pk_cols.clone())
                    .map_err(tx_err)?;
                st.created_tables.push(TableDef {
                    table_id,
                    name: table_owned,
                    columns: specs,
                    pk_cols,
                });
                Ok(())
            })
        })
    }

    fn drop_table(&self, py: Python<'_>, table: &str) -> PyResult<()> {
        let table_owned = table.to_owned();
        py.detach(move || {
            self.with_state(|st| {
                st.tx.drop_table(&table_owned).map_err(tx_err)?;
                st.created_tables.retain(|t| t.name != table_owned);
                Ok(())
            })
        })
    }

    fn put(&self, py: Python<'_>, table: &str, row: &Bound<'_, PyAny>) -> PyResult<()> {
        let (raw, table_owned) = (py_to_scalar(row)?, table.to_owned());
        py.detach(move || {
            self.with_state(|st| {
                let def = st.resolve_table(&table_owned)?;
                st.tx
                    .put(&table_owned, decode_row_scalar(&def, raw).map_err(ffi_err)?)
                    .map_err(tx_err)
            })
        })
    }

    fn delete(&self, py: Python<'_>, table: &str, pk: &Bound<'_, PyAny>) -> PyResult<()> {
        let (pk_raw, table_owned) = (py_to_scalar(pk)?, table.to_owned());
        py.detach(move || {
            self.with_state(|st| {
                let def = st.resolve_table(&table_owned)?;
                st.tx
                    .delete(
                        &table_owned,
                        &decode_pk_scalar(&def, pk_raw).map_err(ffi_err)?,
                    )
                    .map_err(tx_err)
            })
        })
    }

    fn get(
        &self,
        py: Python<'_>,
        table: &str,
        pk: &Bound<'_, PyAny>,
    ) -> PyResult<Option<Py<PyAny>>> {
        let (pk_raw, table_owned) = (py_to_scalar(pk)?, table.to_owned());
        let res = py.detach(move || -> PyResult<Option<(TableDef, Vec<ScalarValue>)>> {
            self.with_state(|st| {
                let def = st.resolve_table(&table_owned)?;
                let row = st
                    .tx
                    .get(
                        &table_owned,
                        &decode_pk_scalar(&def, pk_raw).map_err(ffi_err)?,
                    )
                    .map_err(db_err)?;
                Ok(row.map(|r| (def, r)))
            })
        })?;
        res.map(|(def, row)| row_to_pydict(py, &def, &row))
            .transpose()
    }

    fn commit(&self, py: Python<'_>) -> PyResult<u64> {
        py.detach(|| {
            let mut guard = self
                .inner
                .lock()
                .map_err(|_| SturyError::new_err("WriteTx lock poisoned"))?;
            guard
                .take()
                .ok_or_else(|| SturyError::new_err("WriteTx already finished"))?
                .tx
                .commit()
                .map_err(tx_err)
        })
    }

    fn abort(&self, py: Python<'_>) {
        py.detach(|| {
            if let Ok(mut guard) = self.inner.lock()
                && let Some(st) = guard.take()
            {
                drop(guard);
                st.tx.abort();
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
    ) -> PyResult<bool> {
        let _ = (exc_val, exc_tb);
        let has_exc = exc_type.is_some();
        py.detach(|| -> PyResult<()> {
            let taken = self
                .inner
                .lock()
                .map_err(|_| SturyError::new_err("WriteTx lock poisoned"))?
                .take();
            if let Some(st) = taken {
                if has_exc {
                    st.tx.abort();
                } else {
                    st.tx.commit().map_err(tx_err)?;
                }
            }
            Ok(())
        })?;
        Ok(false)
    }
}
