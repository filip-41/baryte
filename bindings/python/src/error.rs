//! Python exception hierarchy and Rust-to-PyErr conversions.

use pyo3::create_exception;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use stury::ErrorKind;
use stury::ops::store::{DbError, TxError};
use stury_c::arrow::ArrowFfiError;
use stury_c::error::{
    FfiError, STURY_ERR_BUSY, STURY_ERR_IO, STURY_ERR_QUERY, STURY_ERR_SCHEMA,
    STURY_ERR_SCHEMA_INVALID, STURY_ERR_SYNTAX,
};

create_exception!(
    stury,
    SturyError,
    PyException,
    "Base exception for all stury errors."
);
create_exception!(
    stury,
    SturySyntaxError,
    SturyError,
    "Input syntax or structural parse error."
);
create_exception!(
    stury,
    SturyQueryError,
    SturyError,
    "Query compilation or execution error."
);
create_exception!(
    stury,
    SturySchemaError,
    SturyError,
    "Schema compilation or validation error."
);
create_exception!(
    stury,
    SturyBusyError,
    SturyError,
    "Exclusive .dbsty/ write transaction is already active."
);
create_exception!(
    stury,
    SturyIoError,
    SturyError,
    "Underlying I/O or filesystem error."
);

/// Registers all stury exception types on the Python module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("SturyError", py.get_type::<SturyError>())?;
    m.add("SturySyntaxError", py.get_type::<SturySyntaxError>())?;
    m.add("SturyQueryError", py.get_type::<SturyQueryError>())?;
    m.add("SturySchemaError", py.get_type::<SturySchemaError>())?;
    m.add("SturyBusyError", py.get_type::<SturyBusyError>())?;
    m.add("SturyIoError", py.get_type::<SturyIoError>())?;
    Ok(())
}

/// Maps a unified [`stury::Error`] into the appropriate Python exception subclass.
pub fn stury_err(err: stury::Error) -> PyErr {
    let msg = err.to_string();
    match err.kind() {
        ErrorKind::Syntax => SturySyntaxError::new_err(msg),
        ErrorKind::Query => SturyQueryError::new_err(msg),
        ErrorKind::Schema => SturySchemaError::new_err(msg),
        ErrorKind::Io => SturyIoError::new_err(msg),
        _ => SturyError::new_err(msg),
    }
}

/// Maps a `stury_c::error::FfiError` into the matching Python exception subclass.
pub fn ffi_err(err: FfiError) -> PyErr {
    match err.code {
        STURY_ERR_SYNTAX => SturySyntaxError::new_err(err.message),
        STURY_ERR_QUERY => SturyQueryError::new_err(err.message),
        STURY_ERR_SCHEMA | STURY_ERR_SCHEMA_INVALID => SturySchemaError::new_err(err.message),
        STURY_ERR_BUSY => SturyBusyError::new_err(err.message),
        STURY_ERR_IO => SturyIoError::new_err(err.message),
        _ => SturyError::new_err(err.message),
    }
}

/// Maps a `.dbsty/` [`DbError`] into a Python exception.
pub fn db_err(err: DbError) -> PyErr {
    let msg = err.to_string();
    match err {
        DbError::Locked => SturyBusyError::new_err(msg),
        DbError::Io(_) | DbError::IoPoisoned => SturyIoError::new_err(msg),
        _ => SturyError::new_err(msg),
    }
}

/// Maps a `.dbsty/` [`TxError`] into a Python exception (`TxError::Busy` -> [`SturyBusyError`]).
pub fn tx_err(err: TxError) -> PyErr {
    match err {
        TxError::Busy => SturyBusyError::new_err("exclusive write transaction already active"),
        TxError::IoPoisoned => SturyIoError::new_err("database engine is I/O poisoned"),
        TxError::Db(d) => db_err(d),
        other => SturyError::new_err(other.to_string()),
    }
}

/// Maps an [`ArrowFfiError`] from `stury-c` into a Python exception.
pub fn arrow_err(err: ArrowFfiError) -> PyErr {
    let msg = err.to_string();
    match err {
        ArrowFfiError::Runtime(_) => SturyQueryError::new_err(msg),
        ArrowFfiError::InvalidArgument(_) | ArrowFfiError::Unsupported(_) => {
            SturyError::new_err(msg)
        }
    }
}
