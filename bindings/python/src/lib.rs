//! Free-threaded PyO3 extension module (`stury._stury`) with zero-copy Apache Arrow PyCapsule
//! interop, lossless CST editing, schema validation/inference, and `.dbsty/` MVCC database.

mod arrow;
mod convert;
mod db;
mod edit;
mod error;
mod ops;
mod schema;

use pyo3::prelude::*;

/// Free-threaded Python extension module (`gil_used = false`).
#[pymodule(gil_used = false)]
fn _stury(m: &Bound<'_, PyModule>) -> PyResult<()> {
    error::register(m)?;

    // Core functions
    m.add_function(wrap_pyfunction!(ops::version, m)?)?;
    m.add_function(wrap_pyfunction!(ops::sniff, m)?)?;
    m.add_function(wrap_pyfunction!(ops::validate, m)?)?;
    m.add_function(wrap_pyfunction!(ops::convert, m)?)?;
    m.add_function(wrap_pyfunction!(ops::diff, m)?)?;
    m.add_function(wrap_pyfunction!(ops::query, m)?)?;
    m.add_function(wrap_pyfunction!(ops::query_arrow, m)?)?;

    // Arrow PyCapsule import & classes
    m.add_function(wrap_pyfunction!(arrow::from_arrow, m)?)?;
    m.add_class::<ops::SniffResult>()?;
    m.add_class::<arrow::RecordBatch>()?;
    m.add_class::<arrow::Table>()?;
    m.add_class::<arrow::RecordBatchStream>()?;

    // Lossless CST editing
    m.add_function(wrap_pyfunction!(edit::open_edit, m)?)?;
    m.add_class::<edit::EditSession>()?;

    // Schema engine
    m.add_function(wrap_pyfunction!(schema::compile_schema, m)?)?;
    m.add_function(wrap_pyfunction!(schema::infer_schema, m)?)?;
    m.add_class::<schema::Schema>()?;
    m.add_class::<schema::ValidationResult>()?;

    // Embedded `.dbsty/` ACID/MVCC database
    m.add_function(wrap_pyfunction!(db::open_db, m)?)?;
    m.add_class::<db::Database>()?;
    m.add_class::<db::ReadTx>()?;
    m.add_class::<db::WriteTx>()?;

    Ok(())
}
