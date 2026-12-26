//! First-class `.dbsty/` directory database CLI integration (`stury db <subcmd>`,
//! `stury inspect <DB_DIR>`, and automatic catalog attachment for SQL/`sq` queries).

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use stury::engine::{BatchSink, EngineError};
use stury::host::{IoError, NeverCancel, OsStoreVfs};
use stury::lang::sql::TableSchema;
use stury::model::columnar::{LogicalType, ScalarValue, VectorBatch};
use stury::ops::query::TableSource;
use stury::ops::store::{
    ColumnSpec, DbEngine, DbOptions, DbStatus, DbTableSource, EngineState, TableDef,
};

use super::RunExit;
use super::args::{CliOptions, DbSubcmd, OutputFormat};
use super::diag::{CliError as E, EXIT_OK};
use super::input::{Res, finish_out, load_table, map_write_err, table_source_from_input};
use super::inspect::logical_type_str;
use super::io::{LazyExecutor, open_input_bounded};
use super::out::{OutWriter, check_binary_stdout_tty};
use super::render::{CliBatchSink, SqValueSink};

/// Returns `true` when `path` points to a `.dbsty/` database directory (named `*.dbsty` or
/// containing a `CURRENT` superblock file).
pub(crate) fn is_dbsty_dir(path: &str) -> bool {
    let p = Path::new(path);
    p.is_dir()
        && (path.trim_end_matches(['/', '\\']).ends_with(".dbsty") || p.join("CURRENT").is_file())
}

/// Opens an existing `.dbsty/` directory strictly read-only without acquiring `LOCK`.
pub(crate) fn open_db_ro(path: &str) -> Result<Arc<DbEngine>, E> {
    if !Path::new(path).is_dir() {
        return Err(E::rt_at(path, "not a .dbsty database directory"));
    }
    let vfs = Arc::new(OsStoreVfs::new(PathBuf::from(path)));
    DbEngine::open_read_only(vfs, DbOptions::read_only()).map_err(|e| E::rt_at(path, e))
}

fn open_db_rw(path: &str, create_if_missing: bool) -> Result<Arc<DbEngine>, E> {
    if !create_if_missing && !Path::new(path).is_dir() {
        return Err(E::rt_at(path, "not a .dbsty database directory"));
    }
    let mut opts = DbOptions::read_write();
    opts.create_if_missing = create_if_missing;
    let vfs = Arc::new(OsStoreVfs::new(PathBuf::from(path)));
    DbEngine::open(vfs, opts).map_err(|e| E::rt_at(path, e))
}

#[inline]
fn sf(k: &str, v: ScalarValue) -> (Box<str>, ScalarValue) {
    (Box::from(k), v)
}
#[inline]
fn ss(k: &str, v: impl Into<String>) -> (Box<str>, ScalarValue) {
    sf(k, ScalarValue::Utf8(v.into()))
}
#[inline]
fn su(k: &str, v: u64) -> (Box<str>, ScalarValue) {
    sf(k, ScalarValue::UInt64(v))
}

fn format_uuid_hex(uuid: &[u8; 16]) -> String {
    let mut out = String::with_capacity(32);
    for b in uuid {
        let _ = write!(out, "{b:02x}");
    }
    out
}

const fn state_name(state: EngineState) -> &'static str {
    match state {
        EngineState::Ready => "ready",
        EngineState::ReadOnly => "read_only",
        EngineState::IoPoisoned => "io_poisoned",
        EngineState::Closed => "closed",
    }
}

fn status_to_scalar(path: &str, st: &DbStatus, inspect: bool) -> ScalarValue {
    let mut f = Vec::with_capacity(16);
    if inspect {
        f.push(ss("file", path));
        f.push(ss("format", "dbsty"));
    } else {
        f.push(ss("path", path));
    }
    f.extend([
        ss("db_uuid", format_uuid_hex(&st.db_uuid)),
        ss("state", state_name(st.state)),
        su("generation", st.generation),
        su("checkpoint_commit_seq", st.checkpoint_commit_seq),
        su("published_commit_seq", st.published_commit_seq),
        su("active_snapshots", st.active_snapshots as u64),
    ]);
    if let Some(min_s) = st.min_active_snapshot_seq {
        f.push(su("min_active_snapshot_seq", min_s));
    }
    f.extend([
        su("live_rows_estimate", st.live_rows_estimate),
        su("live_sty_segments", st.live_sty_segments as u64),
        su("live_wal_segments", st.live_wal_segments as u64),
        su("live_vlog_segments", st.live_vlog_segments as u64),
        su("index_allocated_pages", st.index_allocated_pages),
        su("vlog_total_bytes", st.vlog_total_bytes),
        su("vlog_dead_bytes", st.vlog_dead_bytes),
    ]);
    let tables = st
        .tables
        .iter()
        .map(|ts| {
            let pks = ts
                .def
                .pk_cols
                .iter()
                .filter_map(|&i| {
                    ts.def
                        .columns
                        .get(i)
                        .map(|c| ScalarValue::Utf8(c.name.clone()))
                })
                .collect();
            let cols = ts
                .def
                .columns
                .iter()
                .map(|c| {
                    ScalarValue::Struct(vec![
                        ss("name", &c.name),
                        ss("type", logical_type_str(&c.logical_type)),
                        sf("nullable", ScalarValue::Bool(c.nullable)),
                    ])
                })
                .collect();
            ScalarValue::Struct(vec![
                su("table_id", u64::from(ts.def.table_id)),
                ss("name", &ts.def.name),
                sf("primary_key", ScalarValue::List(pks)),
                su("segment_count", ts.segment_count as u64),
                su("row_count_estimate", ts.row_count_estimate),
                sf("columns", ScalarValue::List(cols)),
            ])
        })
        .collect();
    f.push(sf("tables", ScalarValue::List(tables)));
    ScalarValue::Struct(f)
}

/// Zero-scan O(1) metadata report for `stury inspect <DB_DIR>`.
pub(crate) fn inspect_dbsty(path: &str) -> Result<ScalarValue, E> {
    Ok(status_to_scalar(path, &open_db_ro(path)?.status(), true))
}

fn emit_report(o: &CliOptions, val: ScalarValue) -> Res {
    if let Some(OutputFormat::Format(out_f)) = o.to {
        check_binary_stdout_tty(o, out_f)?;
    }
    let mut out = OutWriter::for_options(o)?;
    let mut sink = SqValueSink::for_cli(o).map_err(E::use_err)?;
    let (mut em, mut tr) = (0u64, None);
    if let Err(e) = sink.emit_values(&[val], &mut out, &mut em, &mut tr) {
        return map_write_err(e);
    }
    if let Err(e) = sink.finish(&mut out) {
        return map_write_err(e);
    }
    finish_out(&mut out, o.exit_status, em, tr)
}

/// Dispatches `stury db <subcmd>`.
pub(crate) fn run_db(o: &CliOptions, sub: DbSubcmd) -> Res {
    match sub {
        DbSubcmd::Init => run_db_init(o),
        DbSubcmd::Import => run_db_import(o),
        DbSubcmd::Export => run_db_export(o),
        DbSubcmd::Compact => run_db_compact(o),
        DbSubcmd::Verify => run_db_verify(o),
        DbSubcmd::Status => run_db_status(o),
    }
}

fn run_db_init(o: &CliOptions) -> Res {
    let [db_dir] = o.files.as_slice() else {
        return Err(E::usage("stury: usage: stury db init <DB_DIR>"));
    };
    let p = Path::new(db_dir);
    if p.exists() && !p.is_dir() {
        return Err(E::rt_at(db_dir, "path exists and is not a directory"));
    }
    if p.join("CURRENT").exists() {
        return Err(E::rt_at(db_dir, "database is already initialized"));
    }
    fs::create_dir_all(p).map_err(|e| E::rt_at(db_dir, e))?;
    let db = open_db_rw(db_dir, true)?;
    let st = db.status();
    db.close().map_err(|e| E::rt_at(db_dir, e))?;
    emit_report(
        o,
        ScalarValue::Struct(vec![
            ss("path", db_dir),
            ss("status", "initialized"),
            ss("db_uuid", format_uuid_hex(&st.db_uuid)),
            su("generation", st.generation),
        ]),
    )
}

fn coerce_import_scalar(val: ScalarValue, target: &LogicalType) -> ScalarValue {
    if val.is_null_or_absent() {
        return ScalarValue::Null;
    }
    match (target.unwrap_dict(), &val) {
        (LogicalType::Int64, ScalarValue::Int32(n)) => ScalarValue::Int64(i64::from(*n)),
        (LogicalType::Int32, ScalarValue::Int64(n)) => {
            i32::try_from(*n).map_or(val, ScalarValue::Int32)
        }
        (LogicalType::UInt64, ScalarValue::Int32(n)) => {
            u64::try_from(*n).map_or(val, ScalarValue::UInt64)
        }
        (LogicalType::UInt64, ScalarValue::Int64(n)) => {
            u64::try_from(*n).map_or(val, ScalarValue::UInt64)
        }
        (LogicalType::Int64, ScalarValue::UInt64(n)) => {
            i64::try_from(*n).map_or(val, ScalarValue::Int64)
        }
        (LogicalType::Float64, ScalarValue::Int32(n)) => ScalarValue::Float64(f64::from(*n)),
        (LogicalType::Float64, ScalarValue::Int64(n)) => ScalarValue::Float64(*n as f64),
        (LogicalType::Float64, ScalarValue::UInt64(n)) => ScalarValue::Float64(*n as f64),
        (
            LogicalType::Decimal {
                precision,
                scale: 0,
            },
            ScalarValue::Int32(n),
        ) => ScalarValue::Decimal128 {
            value: i128::from(*n),
            precision: *precision,
            scale: 0,
        },
        (
            LogicalType::Decimal {
                precision,
                scale: 0,
            },
            ScalarValue::Int64(n),
        ) => ScalarValue::Decimal128 {
            value: i128::from(*n),
            precision: *precision,
            scale: 0,
        },
        _ => val,
    }
}

fn find_col_pos(schema: &TableSchema, name: &str) -> Option<usize> {
    schema
        .columns
        .iter()
        .position(|c| c.name == name)
        .or_else(|| {
            schema
                .columns
                .iter()
                .position(|c| c.name.eq_ignore_ascii_case(name))
        })
}

fn infer_columns_and_pk(
    schema: &TableSchema,
    keys: &[String],
) -> Result<(Vec<ColumnSpec>, Vec<usize>), E> {
    if schema.columns.is_empty() {
        return Err(E::runtime("stury: cannot import input with 0 columns"));
    }
    let pk_cols = if keys.is_empty() {
        vec![0]
    } else {
        let mut idx = Vec::with_capacity(keys.len());
        for k in keys {
            let pos = find_col_pos(schema, k).ok_or_else(|| {
                let avail: Vec<&str> = schema.columns.iter().map(|c| c.name.as_str()).collect();
                E::usage(format!(
                    "stury: --key column '{k}' not found (available: {})",
                    avail.join(", ")
                ))
            })?;
            if idx.contains(&pos) {
                return Err(E::usage(format!("stury: duplicate --key column '{k}'")));
            }
            idx.push(pos);
        }
        idx
    };
    let cols = schema
        .columns
        .iter()
        .enumerate()
        .map(|(i, c)| ColumnSpec {
            name: c.name.clone(),
            logical_type: match c.logical_type.unwrap_dict() {
                LogicalType::Null => LogicalType::Utf8,
                other => other.clone(),
            },
            nullable: !pk_cols.contains(&i),
        })
        .collect();
    Ok((cols, pk_cols))
}

fn resolve_col_order(src_schema: &TableSchema, def: &TableDef) -> Result<Vec<usize>, E> {
    if src_schema.columns.len() != def.columns.len() {
        return Err(E::runtime(format!(
            "stury: import column count ({}) does not match existing table '{}' ({})",
            src_schema.columns.len(),
            def.name,
            def.columns.len()
        )));
    }
    let by_name: Option<Vec<usize>> = def
        .columns
        .iter()
        .map(|tc| find_col_pos(src_schema, &tc.name))
        .collect();
    Ok(by_name.unwrap_or_else(|| (0..def.columns.len()).collect()))
}

fn run_db_import(o: &CliOptions) -> Res {
    let [db_dir, table, file_path] = o.files.as_slice() else {
        return Err(E::usage(
            "stury: usage: stury db import <DB_DIR> <TABLE> <FILE> [--key COL[,COL...]] [--from FORMAT]",
        ));
    };
    if table.is_empty() {
        return Err(E::usage("stury: table name cannot be empty"));
    }
    let src: Arc<dyn TableSource> = if file_path == "-" {
        let mut inp = open_input_bounded(None, o.max_memory, o.from)?;
        let fmt = inp.detect_format(o.from, None);
        table_source_from_input(inp, fmt, o)?
    } else {
        load_table(file_path, o.from, o)?
    };
    let src_schema = src.table_schema();
    let db = open_db_rw(db_dir, false)?;
    let existing = db.table_def(table);

    let mut tx = db.begin_write().map_err(|e| E::rt_at(db_dir, e))?;
    let (created_table, target_def, col_order) = if let Some(def) = existing {
        let order = resolve_col_order(&src_schema, &def)?;
        (false, def, order)
    } else {
        let (cols, pk_cols) = infer_columns_and_pk(&src_schema, &o.keys)?;
        let tid = tx
            .create_table(table, cols.clone(), pk_cols.clone())
            .map_err(|e| E::rt_at(db_dir, e))?;
        let def = TableDef {
            table_id: tid,
            name: table.clone(),
            columns: cols,
            pk_cols,
        };
        let order: Vec<usize> = (0..def.columns.len()).collect();
        (true, def, order)
    };

    let ex = LazyExecutor::new(o.threads);
    let ms = src
        .open_source(None, &[], None, None, ex.select(None), &NeverCancel)
        .map_err(|e| E::rt_at(file_path, e))?;
    let mut cursor = ms.new_cursor();
    let mut batch = VectorBatch::new_with_schema(ms.schema(), 0);
    let mut rows_imported = 0u64;
    while cursor
        .next_batch(&mut batch, &NeverCancel)
        .map_err(|e| E::rt_at(file_path, e))?
    {
        for r in 0..batch.len() {
            let phys = batch.sel.as_ref().map_or(r, |s| s[r] as usize);
            let row = col_order
                .iter()
                .enumerate()
                .map(|(di, &si)| {
                    coerce_import_scalar(
                        batch.columns[si].slice_row_typed_scalar(phys),
                        &target_def.columns[di].logical_type,
                    )
                })
                .collect();
            tx.put(table, row).map_err(|e| E::rt_at(db_dir, e))?;
            rows_imported = rows_imported.saturating_add(1);
        }
    }

    let commit_seq = tx.commit().map_err(|e| E::rt_at(db_dir, e))?;
    db.close().map_err(|e| E::rt_at(db_dir, e))?;
    emit_report(
        o,
        ScalarValue::Struct(vec![
            ss("path", db_dir),
            ss("table", table),
            su("rows_imported", rows_imported),
            su("commit_seq", commit_seq),
            sf("created_table", ScalarValue::Bool(created_table)),
        ]),
    )
}

fn run_db_export(o: &CliOptions) -> Res {
    let [db_dir, table] = o.files.as_slice() else {
        return Err(E::usage(
            "stury: usage: stury db export <DB_DIR> <TABLE> [-o FILE] [--to FORMAT]",
        ));
    };
    if let Some(OutputFormat::Format(out_f)) = o.to {
        check_binary_stdout_tty(o, out_f)?;
    }
    let src = DbTableSource::new(open_db_ro(db_dir)?, table).map_err(|e| E::rt_at(db_dir, e))?;
    let schema = src.table_schema();
    let names: Vec<String> = schema.columns.iter().map(|c| c.name.clone()).collect();
    let types: Vec<LogicalType> = schema
        .columns
        .iter()
        .map(|c| c.logical_type.clone())
        .collect();

    let mut sink = CliBatchSink::new(o, OutWriter::for_options(o)?, names, types.clone(), false)
        .map_err(E::use_err)?;
    let ex = LazyExecutor::new(o.threads);
    let ms = src
        .open_source(None, &[], None, None, ex.select(None), &NeverCancel)
        .map_err(|e| E::rt_at(db_dir, e))?;
    let mut cursor = ms.new_cursor();
    let mut batch = VectorBatch::new_with_schema(&types, 0);
    while cursor
        .next_batch(&mut batch, &NeverCancel)
        .map_err(|e| E::rt_at(db_dir, e))?
    {
        if batch.is_empty() {
            continue;
        }
        let owned = core::mem::replace(&mut batch, VectorBatch::new_with_schema(&types, 0));
        match sink.push_batch(owned) {
            Ok(()) => {}
            Err(EngineError::Io(IoError::BrokenPipe)) => return Ok(RunExit::BrokenPipe),
            Err(e) => return Err(E::rt(e)),
        }
    }
    match sink.finish() {
        Ok(()) => Ok(RunExit::Code(EXIT_OK)),
        Err(EngineError::Io(IoError::BrokenPipe)) => Ok(RunExit::BrokenPipe),
        Err(e) => Err(E::rt(e)),
    }
}

fn run_db_compact(o: &CliOptions) -> Res {
    let [db_dir] = o.files.as_slice() else {
        return Err(E::usage(
            "stury: usage: stury db compact <DB_DIR> [--budget-bytes N]",
        ));
    };
    let db = open_db_rw(db_dir, false)?;
    let s = match o.budget_bytes {
        Some(budget) => db.step_maintenance(budget),
        None => db.compact_all(),
    }
    .map_err(|e| E::rt_at(db_dir, e))?;
    db.close().map_err(|e| E::rt_at(db_dir, e))?;
    emit_report(
        o,
        ScalarValue::Struct(vec![
            ss("path", db_dir),
            su("flushed_rows", s.flushed_rows),
            su("merged_segments", s.merged_segments as u64),
            su("reclaimed_pages", s.reclaimed_pages),
            su("vlog_relocated_bytes", s.vlog_relocated_bytes),
            su("unlinked_files", s.unlinked_files as u64),
        ]),
    )
}

fn run_db_verify(o: &CliOptions) -> Res {
    let [db_dir] = o.files.as_slice() else {
        return Err(E::usage("stury: usage: stury db verify <DB_DIR>"));
    };
    let r = open_db_ro(db_dir)?
        .verify()
        .map_err(|e| E::rt_at(db_dir, e))?;
    emit_report(
        o,
        ScalarValue::Struct(vec![
            ss("path", db_dir),
            ss("status", "ok"),
            su("generation", r.generation),
            su("verified_sty_segments", r.verified_sty_segments as u64),
            su("verified_vlog_segments", r.verified_vlog_segments as u64),
            su("verified_index_pages", r.verified_index_pages),
            su("free_index_pages", r.free_index_pages),
            su("live_tables", r.live_tables as u64),
        ]),
    )
}

fn run_db_status(o: &CliOptions) -> Res {
    let [db_dir] = o.files.as_slice() else {
        return Err(E::usage("stury: usage: stury db status <DB_DIR>"));
    };
    let st = open_db_ro(db_dir)?.status();
    emit_report(o, status_to_scalar(db_dir, &st, false))
}
