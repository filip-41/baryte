//! Embedded ACID/MVCC `.dbsty/` directory database C ABI (`stury_db_*`).
//!
//! Uses owned `'static` `DbEngine`, `ReadTx`, and `WriteTx` handles (zero self-referential hacks)
//! and supports non-blocking `stury_db_try_begin_write` returning `STURY_ERR_BUSY`.

use std::ffi::c_char;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use stury::host::OsStoreVfs;
use stury::model::columnar::{LogicalType, ScalarValue, TimeUnit, coerce_scalar_to_type};
use stury::ops::query::QueryEngine;
use stury::ops::store::{
    ColumnSpec, DbEngine, DbOptions, ReadTx, TableDef, TxError, WriteTx, attach_db_tables,
};

use crate::arrow::ArrowArrayStream;
use crate::arrow::stream::stream_from_query_plan;
use crate::bytes::{SturyBytes, check_out_ptr, req_bytes, req_str, write_out};
use crate::error::{FfiError, PoisonableHandle, STURY_ERR_SYNTAX, SturyErr};
use crate::ffi_guard;
use crate::ops::scalar_to_json_bytes;

/// Open flags for [`stury_db_open`].
pub const STURY_DB_CREATE: u32 = 1 << 0;
pub const STURY_DB_READ_ONLY: u32 = 1 << 1;

/// Opaque `.dbsty/` database engine handle (`stury_db_t`).
pub struct SturyDb {
    engine: Arc<DbEngine>,
    poisoned: AtomicBool,
}

impl PoisonableHandle for SturyDb {
    #[inline]
    fn poison_flag(&self) -> &AtomicBool {
        &self.poisoned
    }
}

/// Opaque Snapshot Isolation read transaction handle (`stury_db_read_t`).
pub struct SturyDbRead {
    tx: ReadTx,
    poisoned: AtomicBool,
}

impl PoisonableHandle for SturyDbRead {
    #[inline]
    fn poison_flag(&self) -> &AtomicBool {
        &self.poisoned
    }
}

/// Opaque exclusive write transaction handle (`stury_db_write_t`), owning `'static` [`WriteTx`].
pub struct SturyDbWrite {
    engine: Arc<DbEngine>,
    tx: WriteTx,
    created_tables: Vec<TableDef>,
    poisoned: AtomicBool,
}

impl PoisonableHandle for SturyDbWrite {
    #[inline]
    fn poison_flag(&self) -> &AtomicBool {
        &self.poisoned
    }
}

fn parse_json_scalar(bytes: &[u8]) -> Result<ScalarValue, FfiError> {
    let tape = stury::formats::json::build(bytes)
        .map_err(|e| FfiError::new(STURY_ERR_SYNTAX, format!("invalid JSON argument: {e}")))?;
    Ok(tape.to_scalar(0))
}

fn ts_unit_ns(unit: TimeUnit) -> i128 {
    match unit {
        TimeUnit::Second => 1_000_000_000,
        TimeUnit::Millisecond => 1_000_000,
        TimeUnit::Microsecond => 1_000,
        TimeUnit::Nanosecond => 1,
    }
}

pub fn coerce_scalar_to_col(val: ScalarValue, col: &ColumnSpec) -> Result<ScalarValue, FfiError> {
    use LogicalType as LT;
    use ScalarValue as SV;
    if val.is_null_or_absent() {
        return col.nullable.then_some(SV::Null).ok_or_else(|| {
            FfiError::type_mismatch(format!("non-nullable column `{}` received null", col.name))
        });
    }
    let ty = col.logical_type.unwrap_dict();
    let coerced = coerce_scalar_to_type(ty, val);
    match (ty, coerced) {
        (LT::Variant, v @ SV::Variant(_)) => Ok(v),
        (LT::Variant, other) => stury::model::columnar::ColumnVector::try_from_scalars(
            LT::Variant,
            std::slice::from_ref(&other),
        )
        .map(|col| col.slice_row_typed_scalar(0))
        .ok_or_else(|| {
            FfiError::type_mismatch(format!("failed to encode variant for `{}`", col.name))
        }),
        (
            LT::Decimal { precision, scale },
            SV::Decimal128 {
                value,
                scale: v_scale,
                ..
            },
        ) => {
            let scaled = if v_scale == *scale {
                value
            } else if *scale > v_scale {
                let factor = 10_i128
                    .checked_pow((*scale - v_scale) as u32)
                    .ok_or_else(|| FfiError::type_mismatch("decimal scale overflow"))?;
                value
                    .checked_mul(factor)
                    .ok_or_else(|| FfiError::type_mismatch("decimal value overflow"))?
            } else {
                let factor = 10_i128
                    .checked_pow((v_scale - *scale) as u32)
                    .ok_or_else(|| FfiError::type_mismatch("decimal scale overflow"))?;
                value / factor
            };
            Ok(SV::Decimal128 {
                value: scaled,
                precision: *precision,
                scale: *scale,
            })
        }
        (LT::Bool, v @ SV::Bool(_))
        | (LT::Int32, v @ SV::Int32(_))
        | (LT::Int64, v @ SV::Int64(_))
        | (LT::UInt64, v @ SV::UInt64(_))
        | (LT::Float64, v @ SV::Float64(_))
        | (LT::Utf8, v @ SV::Utf8(_))
        | (LT::Binary, v @ SV::Binary(_))
        | (LT::Date32, v @ SV::Date32(_))
        | (LT::List(_), v @ SV::List(_))
        | (LT::Struct(_), v @ SV::Struct(_)) => Ok(v),
        (LT::Int32, SV::Int64(n)) => i32::try_from(n)
            .map(SV::Int32)
            .map_err(|_| FfiError::type_mismatch(format!("column `{}` overflows i32", col.name))),
        (LT::Int32, SV::UInt64(n)) => i32::try_from(n)
            .map(SV::Int32)
            .map_err(|_| FfiError::type_mismatch(format!("column `{}` overflows i32", col.name))),
        (LT::Int64, SV::UInt64(n)) => i64::try_from(n)
            .map(SV::Int64)
            .map_err(|_| FfiError::type_mismatch(format!("column `{}` overflows i64", col.name))),
        (LT::UInt64, SV::Int64(n)) if n >= 0 => Ok(SV::UInt64(n as u64)),
        (LT::UInt64, SV::Int32(n)) if n >= 0 => Ok(SV::UInt64(n as u64)),
        (LT::Date32, SV::Int64(n)) => i32::try_from(n)
            .map(SV::Date32)
            .map_err(|_| FfiError::type_mismatch("date32 overflows i32")),
        (LT::Timestamp64 { unit, tz_id }, SV::Int64(ticks)) => Ok(SV::Timestamp64 {
            ticks,
            unit: *unit,
            tz_id: *tz_id,
        }),
        (
            LT::Timestamp64 { unit, tz_id },
            SV::Timestamp64 {
                ticks,
                unit: v_unit,
                ..
            },
        ) => {
            let scaled = if v_unit == *unit {
                ticks
            } else {
                let ns = i128::from(ticks) * ts_unit_ns(v_unit);
                i64::try_from(ns.div_euclid(ts_unit_ns(*unit)))
                    .map_err(|_| FfiError::type_mismatch("timestamp64 overflows i64"))?
            };
            Ok(SV::Timestamp64 {
                ticks: scaled,
                unit: *unit,
                tz_id: *tz_id,
            })
        }
        (LT::Binary, SV::Utf8(s)) => Ok(SV::Binary(s.into_bytes())),
        (_, other) => Err(FfiError::type_mismatch(format!(
            "cannot coerce {other:?} for column `{}` ({:?})",
            col.name, col.logical_type
        ))),
    }
}

pub fn decode_pk_scalar(def: &TableDef, raw: ScalarValue) -> Result<Vec<ScalarValue>, FfiError> {
    let elems = match raw {
        ScalarValue::List(xs) => xs,
        single if def.pk_cols.len() == 1 => vec![single],
        _ => {
            return Err(FfiError::invalid_arg(format!(
                "table `{}` has composite primary key ({} columns); pass an array/sequence",
                def.name,
                def.pk_cols.len()
            )));
        }
    };
    if elems.len() != def.pk_cols.len() {
        return Err(FfiError::invalid_arg(format!(
            "PK length {} != expected {}",
            elems.len(),
            def.pk_cols.len()
        )));
    }
    let mut pk = Vec::with_capacity(elems.len());
    for (val, &col_idx) in elems.into_iter().zip(&def.pk_cols) {
        pk.push(coerce_scalar_to_col(val, &def.columns[col_idx])?);
    }
    Ok(pk)
}

fn decode_pk_values(def: &TableDef, pk_json: &[u8]) -> Result<Vec<ScalarValue>, FfiError> {
    decode_pk_scalar(def, parse_json_scalar(pk_json)?)
}

pub fn decode_row_scalar(def: &TableDef, raw: ScalarValue) -> Result<Vec<ScalarValue>, FfiError> {
    match raw {
        ScalarValue::List(xs) => {
            if xs.len() != def.columns.len() {
                return Err(FfiError::invalid_arg(format!(
                    "row array length {} != table columns {}",
                    xs.len(),
                    def.columns.len()
                )));
            }
            xs.into_iter()
                .zip(&def.columns)
                .map(|(v, c)| coerce_scalar_to_col(v, c))
                .collect()
        }
        ScalarValue::Struct(fields) => {
            let mut row = Vec::with_capacity(def.columns.len());
            for col in &def.columns {
                let found = fields
                    .iter()
                    .rev()
                    .find(|(k, _)| k.as_ref() == col.name.as_str())
                    .map(|(_, v)| v.clone())
                    .unwrap_or(ScalarValue::Null);
                row.push(coerce_scalar_to_col(found, col)?);
            }
            Ok(row)
        }
        _ => Err(FfiError::invalid_arg(
            "row must be a mapping/object or sequence/array",
        )),
    }
}

fn decode_row_values(def: &TableDef, row_json: &[u8]) -> Result<Vec<ScalarValue>, FfiError> {
    decode_row_scalar(def, parse_json_scalar(row_json)?)
}

pub fn parse_logical_type_name(name: &str) -> Result<LogicalType, FfiError> {
    match name.to_ascii_lowercase().as_str() {
        "bool" | "boolean" => Ok(LogicalType::Bool),
        "i32" | "int32" | "int" => Ok(LogicalType::Int32),
        "i64" | "int64" | "bigint" => Ok(LogicalType::Int64),
        "u64" | "uint64" => Ok(LogicalType::UInt64),
        "f64" | "float64" | "double" | "float" => Ok(LogicalType::Float64),
        "utf8" | "string" | "text" | "str" => Ok(LogicalType::Utf8),
        "binary" | "bytes" | "blob" => Ok(LogicalType::Binary),
        "date32" | "date" => Ok(LogicalType::Date32),
        "timestamp" | "timestamp_us" => Ok(LogicalType::Timestamp64 {
            unit: TimeUnit::Microsecond,
            tz_id: 1,
        }),
        "decimal" => Ok(LogicalType::Decimal {
            precision: 38,
            scale: 6,
        }),
        "variant" | "json" => Ok(LogicalType::Variant),
        other => {
            if let Some(inner) = other
                .strip_prefix("decimal(")
                .and_then(|s| s.strip_suffix(')'))
                && let Some((p_str, s_str)) = inner.split_once(',')
                && let (Ok(precision), Ok(scale)) =
                    (p_str.trim().parse::<u8>(), s_str.trim().parse::<i8>())
                && (1..=38).contains(&precision)
            {
                return Ok(LogicalType::Decimal { precision, scale });
            }
            Err(FfiError::invalid_arg(format!(
                "unsupported column type `{other}`"
            )))
        }
    }
}

/// Opens (or creates if `STURY_DB_CREATE` is set) a `.dbsty/` directory database at `path`.
///
/// # Safety
/// `path` must point to `path_len` readable UTF-8 bytes; `out_db` must be a valid non-NULL pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stury_db_open(
    path: *const c_char,
    path_len: usize,
    flags: u32,
    out_db: *mut *mut SturyDb,
) -> SturyErr {
    ffi_guard!({
        check_out_ptr(out_db, "out_db")?;
        // SAFETY: Caller guarantees `path` is readable for `path_len` bytes.
        let path_str = unsafe { req_str(path, path_len, "path")? };
        if path_str.is_empty() {
            return Err(FfiError::invalid_arg("database path must not be empty"));
        }
        let read_only = (flags & STURY_DB_READ_ONLY) != 0;
        let create_if_missing = (flags & STURY_DB_CREATE) != 0;
        if create_if_missing && !read_only {
            std::fs::create_dir_all(path_str)
                .map_err(|e| FfiError::new(crate::error::STURY_ERR_IO, e.to_string()))?;
        }
        let vfs = Arc::new(OsStoreVfs::new(PathBuf::from(path_str)));
        let engine = if read_only {
            DbEngine::open_read_only(vfs, DbOptions::read_only())?
        } else {
            let mut opts = DbOptions::read_write();
            opts.create_if_missing = create_if_missing;
            DbEngine::open(vfs, opts)?
        };
        let handle = Box::new(SturyDb {
            engine,
            poisoned: AtomicBool::new(false),
        });
        // SAFETY: `out_db` was validated non-NULL above.
        unsafe { write_out(out_db, Box::into_raw(handle), "out_db") }
    })
}

/// Cleanly closes and frees a `stury_db_t` handle. NULL-safe.
///
/// # Safety
/// `db` must be NULL or a live pointer returned by `stury_db_open`, closed at most once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stury_db_close(db: *mut SturyDb) -> SturyErr {
    ffi_guard!({
        if db.is_null() {
            return Ok(());
        }
        // SAFETY: `db` was allocated via `Box::into_raw` in `stury_db_open`.
        let handle = unsafe { Box::from_raw(db) };
        handle.engine.close()?;
        Ok(())
    })
}

/// Begins a lock-free MVCC Snapshot Isolation read transaction on `db`.
///
/// # Safety
/// `db` and `out_tx` must be valid non-NULL pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stury_db_begin_read(
    db: *const SturyDb,
    out_tx: *mut *mut SturyDbRead,
) -> SturyErr {
    ffi_guard!(ref db, |d| {
        check_out_ptr(out_tx, "out_tx")?;
        let tx = d.engine.begin_read()?;
        let handle = Box::new(SturyDbRead {
            tx,
            poisoned: AtomicBool::new(false),
        });
        // SAFETY: `out_tx` was validated non-NULL above.
        unsafe { write_out(out_tx, Box::into_raw(handle), "out_tx") }
    })
}

/// Point-fetches a row by primary key (`pk_json`: single JSON scalar or JSON array of PK values)
/// from `table` at `tx`'s MVCC snapshot.
///
/// Sets `*out_found` to `true` and writes a JSON object into `*out_row_json` (if non-NULL) when
/// present; sets `*out_found = false` and clears `*out_row_json` when absent.
///
/// # Safety
/// `tx`, `table`, `pk_json`, and `out_found` must be valid pointers; `out_row_json` may be NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stury_db_read_get(
    tx: *const SturyDbRead,
    table: *const c_char,
    table_len: usize,
    pk_json: *const u8,
    pk_json_len: usize,
    out_found: *mut bool,
    out_row_json: *mut SturyBytes,
) -> SturyErr {
    ffi_guard!(ref tx, |r| {
        check_out_ptr(out_found, "out_found")?;
        // SAFETY: Caller guarantees `table` and `pk_json` are readable for their lengths.
        let table_name = unsafe { req_str(table, table_len, "table")? };
        // SAFETY: Same as above.
        let pk_bytes = unsafe { req_bytes(pk_json, pk_json_len, "pk_json")? };
        let def =
            r.tx.table_def(table_name)
                .ok_or_else(|| FfiError::not_found(format!("table `{table_name}` not found")))?;
        let pk = decode_pk_values(&def, pk_bytes)?;
        match r.tx.get(table_name, &pk)? {
            Some(row) => {
                // Serialize row JSON before writing any out-param so errors leave outputs untouched.
                let json = if !out_row_json.is_null() {
                    let obj = ScalarValue::Struct(
                        def.columns
                            .iter()
                            .zip(row)
                            .map(|(c, v)| (c.name.as_str().into(), v))
                            .collect(),
                    );
                    Some(scalar_to_json_bytes(&obj)?)
                } else {
                    None
                };
                // SAFETY: `out_found` was validated non-NULL above.
                unsafe { out_found.write(true) };
                if let Some(bytes) = json {
                    // SAFETY: Caller guarantees non-NULL `out_row_json` is writable.
                    unsafe { out_row_json.write(SturyBytes::from_vec(bytes)) };
                }
                Ok(())
            }
            None => {
                // SAFETY: `out_found` was validated non-NULL above.
                unsafe { out_found.write(false) };
                if !out_row_json.is_null() {
                    // SAFETY: Caller guarantees non-NULL `out_row_json` is writable.
                    unsafe { out_row_json.write(SturyBytes::empty()) };
                }
                Ok(())
            }
        }
    })
}

/// Releases a `stury_db_read_t` snapshot handle. NULL-safe.
///
/// # Safety
/// `tx` must be NULL or a live pointer returned by `stury_db_begin_read`, freed at most once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stury_db_read_free(tx: *mut SturyDbRead) {
    ffi_guard!(ret: (), {
        if !tx.is_null() {
            // SAFETY: `tx` was allocated via `Box::into_raw` in `stury_db_begin_read`.
            let _ = unsafe { Box::from_raw(tx) };
        }
    })
}

unsafe fn begin_write_with(
    db: *const SturyDb,
    out_tx: *mut *mut SturyDbWrite,
    open_tx: impl FnOnce(&Arc<DbEngine>) -> Result<WriteTx, TxError>,
) -> SturyErr {
    ffi_guard!(ref db, |d| {
        check_out_ptr(out_tx, "out_tx")?;
        let tx = open_tx(&d.engine)?;
        let handle = Box::new(SturyDbWrite {
            engine: Arc::clone(&d.engine),
            tx,
            created_tables: Vec::new(),
            poisoned: AtomicBool::new(false),
        });
        // SAFETY: `out_tx` was validated non-NULL above.
        unsafe { write_out(out_tx, Box::into_raw(handle), "out_tx") }
    })
}

/// Begins an exclusive read-write transaction on `db` (blocks until any prior writer finishes).
///
/// # Safety
/// `db` and `out_tx` must be valid non-NULL pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stury_db_begin_write(
    db: *const SturyDb,
    out_tx: *mut *mut SturyDbWrite,
) -> SturyErr {
    // SAFETY: Forwarding pointer validity contract from caller.
    unsafe { begin_write_with(db, out_tx, DbEngine::begin_write) }
}

/// Non-blocking variant of [`stury_db_begin_write`]: returns `STURY_ERR_BUSY` immediately if
/// another exclusive write transaction is already active.
///
/// # Safety
/// `db` and `out_tx` must be valid non-NULL pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stury_db_try_begin_write(
    db: *const SturyDb,
    out_tx: *mut *mut SturyDbWrite,
) -> SturyErr {
    // SAFETY: Forwarding pointer validity contract from caller.
    unsafe { begin_write_with(db, out_tx, DbEngine::try_begin_write) }
}

/// Creates a table inside `tx` from a JSON column specification array:
/// `[{"name":"id","type":"int64","pk":true,"nullable":false}, ...]`.
///
/// # Safety
/// `tx`, `table`, and `cols_json` must be valid pointers for their declared lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stury_db_write_create_table(
    tx: *mut SturyDbWrite,
    table: *const c_char,
    table_len: usize,
    cols_json: *const u8,
    cols_json_len: usize,
) -> SturyErr {
    ffi_guard!(mut tx, |w| {
        // SAFETY: Caller guarantees `table` and `cols_json` are readable for their lengths.
        let table_name = unsafe { req_str(table, table_len, "table")? };
        // SAFETY: Same as above.
        let spec_bytes = unsafe { req_bytes(cols_json, cols_json_len, "cols_json")? };
        let parsed = parse_json_scalar(spec_bytes)?;
        let ScalarValue::List(items) = parsed else {
            return Err(FfiError::invalid_arg(
                "cols_json must be a JSON array of column objects",
            ));
        };
        let mut cols = Vec::with_capacity(items.len());
        let mut pk_cols = Vec::new();
        for (idx, item) in items.into_iter().enumerate() {
            let ScalarValue::Struct(fields) = item else {
                return Err(FfiError::invalid_arg("each column spec must be an object"));
            };
            let mut cname: Option<String> = None;
            let mut ctype: Option<String> = None;
            let mut nullable = true;
            let mut is_pk = false;
            for (k, v) in fields {
                match (k.as_ref(), v) {
                    ("name", ScalarValue::Utf8(s)) => cname = Some(s),
                    ("type", ScalarValue::Utf8(s)) => ctype = Some(s),
                    ("nullable", ScalarValue::Bool(b)) => nullable = b,
                    ("pk", ScalarValue::Bool(b)) => is_pk = b,
                    _ => {}
                }
            }
            let name = cname.ok_or_else(|| FfiError::invalid_arg("column missing `name`"))?;
            let ty_str = ctype.ok_or_else(|| FfiError::invalid_arg("column missing `type`"))?;
            let logical_type = parse_logical_type_name(&ty_str)?;
            if is_pk {
                nullable = false;
                pk_cols.push(idx);
            }
            cols.push(ColumnSpec {
                name,
                logical_type,
                nullable,
            });
        }
        if pk_cols.is_empty() && !cols.is_empty() {
            pk_cols.push(0);
        }
        let table_id =
            w.tx.create_table(table_name, cols.clone(), pk_cols.clone())?;
        w.created_tables.push(TableDef {
            table_id,
            name: table_name.to_owned(),
            columns: cols,
            pk_cols,
        });
        Ok(())
    })
}

/// Inserts or replaces a row in `table` inside `tx` (`row_json`: JSON object or JSON array).
///
/// # Safety
/// `tx`, `table`, and `row_json` must be valid pointers for their declared lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stury_db_write_put(
    tx: *mut SturyDbWrite,
    table: *const c_char,
    table_len: usize,
    row_json: *const u8,
    row_json_len: usize,
) -> SturyErr {
    ffi_guard!(mut tx, |w| {
        // SAFETY: Caller guarantees `table` and `row_json` are readable for their lengths.
        let table_name = unsafe { req_str(table, table_len, "table")? };
        // SAFETY: Same as above.
        let row_bytes = unsafe { req_bytes(row_json, row_json_len, "row_json")? };
        // Look up the table definition (checking both committed catalog and RYOW uncommitted tables).
        let def = resolve_write_table_def(w, table_name)?;
        let row = decode_row_values(&def, row_bytes)?;
        w.tx.put(table_name, row)?;
        Ok(())
    })
}

/// Deletes the row identified by `pk_json` from `table` inside `tx`.
///
/// # Safety
/// `tx`, `table`, and `pk_json` must be valid pointers for their declared lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stury_db_write_delete(
    tx: *mut SturyDbWrite,
    table: *const c_char,
    table_len: usize,
    pk_json: *const u8,
    pk_json_len: usize,
) -> SturyErr {
    ffi_guard!(mut tx, |w| {
        // SAFETY: Caller guarantees `table` and `pk_json` are readable for their lengths.
        let table_name = unsafe { req_str(table, table_len, "table")? };
        // SAFETY: Same as above.
        let pk_bytes = unsafe { req_bytes(pk_json, pk_json_len, "pk_json")? };
        let def = resolve_write_table_def(w, table_name)?;
        let pk = decode_pk_values(&def, pk_bytes)?;
        w.tx.delete(table_name, &pk)?;
        Ok(())
    })
}

/// Resolves a table's [`TableDef`] inside a write transaction, checking uncommitted tables
/// created in the current transaction before falling back to the committed catalog.
fn resolve_write_table_def(w: &SturyDbWrite, table_name: &str) -> Result<TableDef, FfiError> {
    if let Some(def) = w.created_tables.iter().rev().find(|t| t.name == table_name) {
        return Ok(def.clone());
    }
    w.engine
        .table_def(table_name)
        .ok_or_else(|| FfiError::not_found(format!("table `{table_name}` not found")))
}

/// Commits and consumes `tx` (always frees `tx`, even if commit returns an error).
///
/// # Safety
/// `tx` must be a valid non-NULL pointer returned by `stury_db_begin_write` /
/// `stury_db_try_begin_write` and must not be used after this call. `out_commit_seq_opt` may be NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stury_db_write_commit(
    tx: *mut SturyDbWrite,
    out_commit_seq_opt: *mut u64,
) -> SturyErr {
    ffi_guard!({
        if tx.is_null() {
            return Err(FfiError::invalid_arg("NULL write transaction handle"));
        }
        // SAFETY: Caller transfers sole ownership of `tx` to `stury_db_write_commit`.
        let handle = unsafe { Box::from_raw(tx) };
        if handle.is_poisoned() {
            return Err(FfiError::new(
                crate::error::STURY_ERR_POISONED,
                "write transaction handle is poisoned",
            ));
        }
        let seq = handle.tx.commit()?;
        if !out_commit_seq_opt.is_null() {
            // SAFETY: Caller guarantees non-NULL `out_commit_seq_opt` is writable.
            unsafe { out_commit_seq_opt.write(seq) };
        }
        Ok(())
    })
}

/// Aborts and frees `tx`, discarding all uncommitted mutations. NULL-safe.
///
/// # Safety
/// `tx` must be NULL or a live pointer returned by `stury_db_begin_write` /
/// `stury_db_try_begin_write`, freed at most once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stury_db_write_abort(tx: *mut SturyDbWrite) {
    ffi_guard!(ret: (), {
        if !tx.is_null() {
            // SAFETY: `tx` was allocated via `Box::into_raw` in `stury_db_*begin_write`.
            let handle = unsafe { Box::from_raw(tx) };
            handle.tx.abort();
        }
    })
}

/// Executes a SQL query against all visible tables in `db` (pinned to a single MVCC snapshot) and
/// streams results as a zero-copy Apache Arrow `ArrowArrayStream`.
///
/// # Safety
/// `db`, `sql`, and `out_stream` must be valid pointers for their declared lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn stury_db_query_stream(
    db: *const SturyDb,
    sql: *const c_char,
    sql_len: usize,
    out_stream: *mut ArrowArrayStream,
) -> SturyErr {
    ffi_guard!(ref db, |d| {
        check_out_ptr(out_stream, "out_stream")?;
        // SAFETY: Caller guarantees `sql` is readable for `sql_len` bytes.
        let sql_str = unsafe { req_str(sql, sql_len, "sql")? };
        let eng = attach_db_tables(QueryEngine::new(), Arc::clone(&d.engine))?;
        let plan = eng
            .compile_sql(sql_str)
            .map_err(|e| FfiError::query(e.to_string()))?;
        let stream = stream_from_query_plan(eng, plan)?;
        // SAFETY: `out_stream` was validated non-NULL above.
        unsafe { write_out(out_stream, stream, "out_stream") }
    })
}
