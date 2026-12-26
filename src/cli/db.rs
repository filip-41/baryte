//! First-class `.dbsty/` directory database CLI integration (`stury db <subcmd>`,
//! `stury inspect <DB_DIR>`, and automatic catalog attachment for SQL/`sq` queries).

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use stury::host::{IoError, OsStoreVfs};
use stury::lang::sql::TableSchema;
use stury::model::columnar::{LogicalType, ScalarValue, VectorBatch};
use stury::ops::query::TableSource;
use stury::ops::store::{
    ColumnSpec, DbEngine, DbError, DbOptions, DbStatus, DbTableSource, EngineState, IndexDef,
    IndexKind, TableDef,
};

use super::args::{CliOptions, DbIndexKindArg, DbIndexSubcmd, DbSubcmd, OutputFormat};
use super::cancel;
use super::diag::CliError as E;
use super::input::{Res, emit_scalar_report, load_table, sf, ss, su};
use super::inspect::{col_meta_scalar, logical_type_str};
use super::io::LazyExecutor;
use super::out::{OutWriter, check_binary_stdout_tty};
use super::render::CliBatchSink;

const SUPERBLOCK_MAGIC: [u8; 8] = *b"DBSTYSB1";
const SUPERBLOCK_SLOT_LEN: u64 = 4096;
const SUPERBLOCK_FILE_LEN: u64 = 8192;
const IMPORT_CHUNK_MAX_ROWS: usize = 4_096;
const IMPORT_CHUNK_MAX_BYTES: usize = 8 * 1024 * 1024;

fn has_dbsty_superblock(current: &Path) -> bool {
    let Ok(mut f) = fs::File::open(current) else {
        return false;
    };
    if !f
        .metadata()
        .is_ok_and(|m| m.is_file() && m.len() == SUPERBLOCK_FILE_LEN)
    {
        return false;
    }
    let mut magic = [0u8; 8];
    (f.read_exact(&mut magic).is_ok() && magic == SUPERBLOCK_MAGIC)
        || (f.seek(SeekFrom::Start(SUPERBLOCK_SLOT_LEN)).is_ok()
            && f.read_exact(&mut magic).is_ok()
            && magic == SUPERBLOCK_MAGIC)
}

/// Returns `true` when `path` points to a `.dbsty/` database directory (case-insensitive `*.dbsty`
/// suffix, or a directory containing a valid 8 KiB `DBSTYSB1` `CURRENT` superblock).
pub(crate) fn is_dbsty_dir(path: &str) -> bool {
    let p = Path::new(path);
    p.is_dir()
        && (path
            .trim_end_matches(['/', '\\'])
            .rsplit_once('.')
            .is_some_and(|(_, ext)| ext.eq_ignore_ascii_case("dbsty"))
            || has_dbsty_superblock(&p.join("CURRENT")))
}

/// Opens a `.dbsty/` directory read-only (`rw == false`) or read-write (`rw == true`).
/// Returns exit code 2 (usage / I/O open error) when `<DB_DIR>` is missing or not a directory.
pub(crate) fn open_db(path: &str, rw: bool, create_if_missing: bool) -> Result<Arc<DbEngine>, E> {
    if !create_if_missing {
        let p = Path::new(path);
        if !p.is_dir() {
            let msg = if p.exists() {
                "not a .dbsty database directory"
            } else {
                "no such database directory"
            };
            return Err(E::usage(format!("stury: {path}: {msg}")));
        }
    }
    let vfs = Arc::new(OsStoreVfs::new(PathBuf::from(path)));
    let res = if rw {
        let mut opts = DbOptions::read_write();
        opts.create_if_missing = create_if_missing;
        DbEngine::open(vfs, opts)
    } else {
        DbEngine::open_read_only(vfs, DbOptions::read_only())
    };
    res.map_err(|e| match e {
        DbError::Io(IoError::NotFound) => E::usage(format!("stury: {path}: {e}")),
        other => E::rt_at(path, other),
    })
}

/// Loads a single table from a `.dbsty/` directory for `--with NAME=DB_DIR` or `load_table`.
pub(crate) fn load_dbsty_table(
    path: &str,
    preferred: Option<&str>,
) -> Result<Arc<dyn TableSource>, E> {
    let db = open_db(path, false, false)?;
    let tables = db.status().tables;
    let chosen = preferred
        .and_then(|w| tables.iter().find(|t| t.def.name.eq_ignore_ascii_case(w)))
        .map(|t| t.def.name.as_str())
        .or_else(|| (tables.len() == 1).then(|| tables[0].def.name.as_str()));
    if let Some(tbl) = chosen {
        return Ok(Arc::new(
            DbTableSource::new(db, tbl).map_err(|e| E::rt_at(path, e))?,
        ));
    }
    if tables.is_empty() {
        return Err(E::usage(format!(
            "stury: {path}: .dbsty/ database contains no tables"
        )));
    }
    let names: Vec<&str> = tables.iter().map(|t| t.def.name.as_str()).collect();
    Err(E::usage(format!(
        "stury: {path}: .dbsty/ database has multiple tables [{}]",
        names.join(", ")
    ))
    .with_hint(format!(
        "pass '{path}' as a positional argument to attach all tables, or match --with <TABLE>={path}"
    )))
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

const fn index_kind_name(kind: IndexKind) -> &'static str {
    match kind {
        IndexKind::Unique => "unique",
        IndexKind::Secondary => "secondary",
        IndexKind::Search => "search",
    }
}

fn index_def_to_scalar(idx: &IndexDef, table: Option<&TableDef>) -> ScalarValue {
    let cols = idx
        .cols
        .iter()
        .filter_map(|&i| {
            table
                .and_then(|t| t.columns.get(i))
                .map(|c| ScalarValue::Utf8(c.name.clone()))
        })
        .collect();
    let mut f = vec![
        su("index_id", u64::from(idx.index_id)),
        su("table_id", u64::from(idx.table_id)),
        ss("table", table.map_or("", |t| t.name.as_str())),
        ss("name", &idx.name),
        ss("kind", index_kind_name(idx.kind)),
        sf("columns", ScalarValue::List(cols)),
    ];
    if !idx.col_weights.is_empty() {
        let ws = idx
            .col_weights
            .iter()
            .map(|&w| ScalarValue::Float64(f64::from(w) / 16.0))
            .collect();
        f.push(sf("weights", ScalarValue::List(ws)));
    }
    ScalarValue::Struct(f)
}

fn status_to_scalar(path: &str, st: &DbStatus, inspect: bool) -> ScalarValue {
    let mut f = Vec::with_capacity(16);
    if inspect {
        f.extend([ss("file", path), ss("format", "dbsty")]);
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
                .map(|c| col_meta_scalar(&c.name, &c.logical_type, Some(c.nullable)))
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
    let indexes = st
        .indexes
        .iter()
        .map(|idx| {
            let tbl = st
                .tables
                .iter()
                .find(|t| t.def.table_id == idx.table_id)
                .map(|t| &t.def);
            index_def_to_scalar(idx, tbl)
        })
        .collect();
    f.extend([
        su("live_rows_estimate", st.live_rows_estimate),
        su("live_sty_segments", st.live_sty_segments as u64),
        su("live_sidx_segments", st.live_sidx_segments as u64),
        su("live_wal_segments", st.live_wal_segments as u64),
        su("live_vlog_segments", st.live_vlog_segments as u64),
        su("index_allocated_pages", st.index_allocated_pages),
        su("vlog_total_bytes", st.vlog_total_bytes),
        su("vlog_dead_bytes", st.vlog_dead_bytes),
        sf("tables", ScalarValue::List(tables)),
        sf("indexes", ScalarValue::List(indexes)),
    ]);
    ScalarValue::Struct(f)
}

/// Zero-scan O(1) metadata report for `stury inspect <DB_DIR>`.
pub(crate) fn inspect_dbsty(path: &str) -> Result<ScalarValue, E> {
    Ok(status_to_scalar(
        path,
        &open_db(path, false, false)?.status(),
        true,
    ))
}

fn emit_obj(o: &CliOptions, fs: Vec<(Box<str>, ScalarValue)>) -> Res {
    emit_scalar_report(o, &[ScalarValue::Struct(fs)])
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
        DbSubcmd::Index(Some(DbIndexSubcmd::Create)) => run_db_index_create(o),
        DbSubcmd::Index(Some(DbIndexSubcmd::List)) => run_db_index_list(o),
        DbSubcmd::Index(Some(DbIndexSubcmd::Drop)) => run_db_index_drop(o),
        DbSubcmd::Index(None) => unreachable!("validated in args::validate_option_matrix"),
    }
}

fn run_db_init(o: &CliOptions) -> Res {
    let [db_dir] = o.files.as_slice() else {
        return Err(E::usage("stury: usage: stury db init <DB_DIR>"));
    };
    let p = Path::new(db_dir);
    if p.exists() && !p.is_dir() {
        return Err(E::usage(format!(
            "stury: {db_dir}: path exists and is not a directory"
        )));
    }
    if p.join("CURRENT").exists() {
        return Err(E::rt_at(db_dir, "database is already initialized"));
    }
    fs::create_dir_all(p).map_err(|e| E::usage(format!("stury: {db_dir}: {e}")))?;
    let db = open_db(db_dir, true, true)?;
    let st = db.status();
    db.close().map_err(|e| E::rt_at(db_dir, e))?;
    emit_obj(
        o,
        vec![
            ss("path", db_dir),
            ss("status", "initialized"),
            ss("db_uuid", format_uuid_hex(&st.db_uuid)),
            su("generation", st.generation),
        ],
    )
}

fn rescale_decimal(val: i128, src_scale: i8, prec: u8, dst_scale: i8) -> Option<ScalarValue> {
    if prec == 0 || prec > 38 {
        return None;
    }
    let diff = i32::from(dst_scale) - i32::from(src_scale);
    let scaled = if diff >= 0 {
        if val == 0 {
            0
        } else {
            val.checked_mul(10i128.checked_pow(u32::try_from(diff).ok()?)?)?
        }
    } else {
        let f = 10i128.checked_pow(u32::try_from(-diff).ok()?)?;
        (val % f == 0).then_some(val / f)?
    };
    (scaled.unsigned_abs() < 10u128.pow(u32::from(prec))).then_some(ScalarValue::Decimal128 {
        value: scaled,
        precision: prec,
        scale: dst_scale,
    })
}

fn as_int128(v: &ScalarValue) -> Option<i128> {
    match *v {
        ScalarValue::Int32(n) => Some(i128::from(n)),
        ScalarValue::Int64(n) => Some(i128::from(n)),
        ScalarValue::UInt64(n) => Some(i128::from(n)),
        ScalarValue::Int128(n) => Some(n),
        _ => None,
    }
}

fn coerce_import_scalar(
    val: ScalarValue,
    target: &LogicalType,
    col: &str,
) -> Result<ScalarValue, E> {
    if val.is_null_or_absent() {
        return Ok(ScalarValue::Null);
    }
    use LogicalType as LT;
    use ScalarValue as SV;
    if let Some(n) = as_int128(&val) {
        return Ok(match *target.unwrap_dict() {
            LT::Int32 => i32::try_from(n).map_or(val, SV::Int32),
            LT::Int64 => i64::try_from(n).map_or(val, SV::Int64),
            LT::UInt64 => u64::try_from(n).map_or(val, SV::UInt64),
            LT::Float64 => SV::Float64(n as f64),
            LT::Decimal { precision, scale } => rescale_decimal(n, 0, precision, scale)
                .ok_or_else(|| {
                    E::runtime(format!(
                        "stury: column '{col}': value overflows decimal({precision},{scale})"
                    ))
                })?,
            _ => val,
        });
    }
    if let (
        LT::Decimal { precision, scale },
        SV::Decimal128 {
            value,
            scale: src_scale,
            ..
        },
    ) = (target.unwrap_dict(), &val)
    {
        return rescale_decimal(*value, *src_scale, *precision, *scale).ok_or_else(|| {
            E::runtime(format!(
                "stury: column '{col}': value cannot be losslessly coerced to decimal({precision},{scale})"
            ))
        });
    }
    Ok(val)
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

fn prepare_existing_import(
    src_schema: &TableSchema,
    def: &TableDef,
    keys: &[String],
    no_header: bool,
) -> Result<Vec<usize>, E> {
    if !keys.is_empty() {
        let existing_pk: Vec<&str> = def
            .pk_cols
            .iter()
            .filter_map(|&i| def.columns.get(i).map(|c| c.name.as_str()))
            .collect();
        if existing_pk.len() != keys.len()
            || !existing_pk
                .iter()
                .zip(keys)
                .all(|(a, b)| a.eq_ignore_ascii_case(b))
        {
            return Err(E::usage(format!(
                "stury: --key [{}] does not match existing table '{}' primary key [{}]",
                keys.join(", "),
                def.name,
                existing_pk.join(", ")
            )));
        }
    }
    if src_schema.columns.len() != def.columns.len() {
        return Err(E::runtime(format!(
            "stury: import column count ({}) does not match existing table '{}' ({})",
            src_schema.columns.len(),
            def.name,
            def.columns.len()
        )));
    }
    let order = if let Some(by_name) = def
        .columns
        .iter()
        .map(|tc| find_col_pos(src_schema, &tc.name))
        .collect::<Option<Vec<usize>>>()
    {
        by_name
    } else if no_header {
        (0..def.columns.len()).collect()
    } else {
        let missing: Vec<&str> = def
            .columns
            .iter()
            .filter(|tc| find_col_pos(src_schema, &tc.name).is_none())
            .map(|tc| tc.name.as_str())
            .collect();
        let got: Vec<&str> = src_schema.columns.iter().map(|c| c.name.as_str()).collect();
        return Err(E::runtime(format!(
            "stury: import column mismatch for existing table '{}': missing column(s) [{}] (input has [{}])",
            def.name,
            missing.join(", "),
            got.join(", ")
        ))
        .with_hint("pass --no-header to map columns by position"));
    };
    use LogicalType as LT;
    for (di, &si) in order.iter().enumerate() {
        let (sc, dc) = (&src_schema.columns[si], &def.columns[di]);
        let (s, d) = (sc.logical_type.unwrap_dict(), dc.logical_type.unwrap_dict());
        let compat = s == d
            || matches!(s, LT::Null)
            || matches!(
                (s, d),
                (
                    LT::Int32 | LT::Int64 | LT::UInt64,
                    LT::Int32 | LT::Int64 | LT::UInt64 | LT::Float64 | LT::Decimal { .. }
                ) | (LT::Decimal { .. }, LT::Decimal { .. })
            );
        if !compat {
            return Err(E::runtime(format!(
                "stury: import column '{}' has type '{}', incompatible with existing table '{}' column '{}' type '{}'",
                sc.name,
                logical_type_str(&sc.logical_type),
                def.name,
                dc.name,
                logical_type_str(&dc.logical_type),
            )));
        }
    }
    Ok(order)
}

fn estimate_row_bytes(row: &[ScalarValue]) -> usize {
    fn scalar_bytes(v: &ScalarValue) -> usize {
        match v {
            ScalarValue::Utf8(s) => 16 + s.len(),
            ScalarValue::Binary(b) | ScalarValue::Variant(b) => 16 + b.len(),
            ScalarValue::List(xs) => 16 + xs.iter().map(scalar_bytes).sum::<usize>(),
            ScalarValue::Struct(fs) => {
                16 + fs
                    .iter()
                    .map(|(k, v)| k.len() + scalar_bytes(v))
                    .sum::<usize>()
            }
            _ => 16,
        }
    }
    32 + row.iter().map(scalar_bytes).sum::<usize>()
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
    let src = load_table(file_path, o.from, o)?;
    let src_schema = src.table_schema();
    let db = open_db(db_dir, true, false)?;
    let (created_table, target_def, col_order, mut tx) = if let Some(def) = db.table_def(table) {
        let order = prepare_existing_import(&src_schema, &def, &o.keys, o.no_header)?;
        let tx = db.begin_write().map_err(|e| E::rt_at(db_dir, e))?;
        (false, def, order, tx)
    } else {
        let (cols, pk_cols) = infer_columns_and_pk(&src_schema, &o.keys)?;
        let mut tx = db.begin_write().map_err(|e| E::rt_at(db_dir, e))?;
        let tid = tx
            .create_table(table, cols.clone(), pk_cols.clone())
            .map_err(|e| E::rt_at(db_dir, e))?;
        let def = TableDef {
            table_id: tid,
            name: table.clone(),
            columns: cols,
            pk_cols,
        };
        let order = (0..def.columns.len()).collect();
        (true, def, order, tx)
    };

    let ex = LazyExecutor::new(o.threads);
    let ms = src
        .open_source(None, &[], None, None, ex.select(None), cancel::token())
        .map_err(|e| {
            if cancel::is_engine_cancelled(&e) {
                cancel::cancelled_error()
            } else {
                E::rt_at(file_path, e)
            }
        })?;
    let mut cursor = ms.new_cursor();
    let mut batch = VectorBatch::new_with_schema(ms.schema(), 0);
    let (mut rows_imported, mut chunk_rows, mut chunk_bytes) = (0u64, 0usize, 0usize);
    while cursor
        .next_batch(&mut batch, cancel::token())
        .map_err(|e| {
            if cancel::is_source_cancelled(&e) {
                cancel::cancelled_error()
            } else {
                E::rt_at(file_path, e)
            }
        })?
    {
        for r in 0..batch.len() {
            let phys = batch.sel.as_ref().map_or(r, |s| s[r] as usize);
            let mut row = Vec::with_capacity(col_order.len());
            for (di, &si) in col_order.iter().enumerate() {
                row.push(coerce_import_scalar(
                    batch.columns[si].slice_row_typed_scalar(phys),
                    &target_def.columns[di].logical_type,
                    &target_def.columns[di].name,
                )?);
            }
            let est = estimate_row_bytes(&row);
            if chunk_rows > 0
                && (chunk_rows >= IMPORT_CHUNK_MAX_ROWS
                    || chunk_bytes.saturating_add(est) > IMPORT_CHUNK_MAX_BYTES)
            {
                tx.commit().map_err(|e| E::rt_at(db_dir, e))?;
                tx = db.begin_write().map_err(|e| E::rt_at(db_dir, e))?;
                (chunk_rows, chunk_bytes) = (0, 0);
            }
            tx.put(table, row).map_err(|e| E::rt_at(db_dir, e))?;
            rows_imported = rows_imported.saturating_add(1);
            chunk_rows += 1;
            chunk_bytes = chunk_bytes.saturating_add(est);
        }
    }

    let commit_seq = tx.commit().map_err(|e| E::rt_at(db_dir, e))?;
    db.close().map_err(|e| E::rt_at(db_dir, e))?;
    emit_obj(
        o,
        vec![
            ss("path", db_dir),
            ss("table", table),
            su("rows_imported", rows_imported),
            su("commit_seq", commit_seq),
            sf("created_table", ScalarValue::Bool(created_table)),
        ],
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
    let src = DbTableSource::new(open_db(db_dir, false, false)?, table)
        .map_err(|e| E::rt_at(db_dir, e))?;
    let schema = src.table_schema();
    let names = schema.columns.iter().map(|c| c.name.clone()).collect();
    let types = schema
        .columns
        .iter()
        .map(|c| c.logical_type.clone())
        .collect();
    let sink = CliBatchSink::new(o, OutWriter::for_options(o)?, names, types, false)
        .map_err(E::use_err)?;
    let ex = LazyExecutor::new(o.threads);
    sink.drain_source(&src, ex.select(None), db_dir, o.exit_status)
}

fn run_db_compact(o: &CliOptions) -> Res {
    let [db_dir] = o.files.as_slice() else {
        return Err(E::usage(
            "stury: usage: stury db compact <DB_DIR> [--budget-bytes N]",
        ));
    };
    let db = open_db(db_dir, true, false)?;
    let s = match o.budget_bytes {
        Some(budget) => db.step_maintenance(budget),
        None => db.compact_all(),
    }
    .map_err(|e| E::rt_at(db_dir, e))?;
    db.close().map_err(|e| E::rt_at(db_dir, e))?;
    emit_obj(
        o,
        vec![
            ss("path", db_dir),
            su("flushed_rows", s.flushed_rows),
            su("merged_segments", s.merged_segments as u64),
            su("reclaimed_pages", s.reclaimed_pages),
            su("vlog_relocated_bytes", s.vlog_relocated_bytes),
            su("unlinked_files", s.unlinked_files as u64),
        ],
    )
}

fn run_db_verify(o: &CliOptions) -> Res {
    let [db_dir] = o.files.as_slice() else {
        return Err(E::usage("stury: usage: stury db verify <DB_DIR>"));
    };
    let r = open_db(db_dir, false, false)?
        .verify()
        .map_err(|e| E::rt_at(db_dir, e))?;
    emit_obj(
        o,
        vec![
            ss("path", db_dir),
            ss("status", "ok"),
            su("generation", r.generation),
            su("verified_sty_segments", r.verified_sty_segments as u64),
            su("verified_sidx_segments", r.verified_sidx_segments as u64),
            su("verified_vlog_segments", r.verified_vlog_segments as u64),
            su("verified_index_pages", r.verified_index_pages),
            su("free_index_pages", r.free_index_pages),
            su("live_tables", r.live_tables as u64),
        ],
    )
}

fn run_db_status(o: &CliOptions) -> Res {
    let [db_dir] = o.files.as_slice() else {
        return Err(E::usage("stury: usage: stury db status <DB_DIR>"));
    };
    let st = open_db(db_dir, false, false)?.status();
    emit_scalar_report(o, &[status_to_scalar(db_dir, &st, false)])
}

fn resolve_table_col(def: &TableDef, name: &str) -> Option<usize> {
    def.columns.iter().position(|c| c.name == name).or_else(|| {
        def.columns
            .iter()
            .position(|c| c.name.eq_ignore_ascii_case(name))
    })
}

fn run_db_index_create(o: &CliOptions) -> Res {
    let [db_dir, table, name] = o.files.as_slice() else {
        return Err(E::usage(
            "stury: usage: stury db index create <DB_DIR> <TABLE> <NAME> --cols COL[,COL...] [--unique | --secondary | --search] [--weights W[,W...]]",
        ));
    };
    if table.is_empty() || name.is_empty() {
        return Err(E::usage("stury: table and index name cannot be empty"));
    }
    if o.index_cols.is_empty() {
        return Err(E::usage(
            "stury: 'db index create' requires --cols COL[,COL...]",
        ));
    }
    let kind = match o.index_kind {
        None | Some(DbIndexKindArg::Unique) => IndexKind::Unique,
        Some(DbIndexKindArg::Secondary) => IndexKind::Secondary,
        Some(DbIndexKindArg::Search) => IndexKind::Search,
    };
    let db = open_db(db_dir, true, false)?;
    let def = db
        .table_def(table)
        .ok_or_else(|| E::rt_at(db_dir, DbError::NotFound(format!("table '{table}'"))))?;
    let mut col_ids = Vec::with_capacity(o.index_cols.len());
    let mut col_names = Vec::with_capacity(o.index_cols.len());
    for col in &o.index_cols {
        let pos = resolve_table_col(&def, col).ok_or_else(|| {
            let avail: Vec<&str> = def.columns.iter().map(|c| c.name.as_str()).collect();
            E::usage(format!(
                "stury: --cols column '{col}' not found in table '{}' (available: {})",
                def.name,
                avail.join(", ")
            ))
        })?;
        if col_ids.contains(&pos) {
            return Err(E::usage(format!("stury: duplicate --cols column '{col}'")));
        }
        col_ids.push(pos);
        col_names.push(ScalarValue::Utf8(def.columns[pos].name.clone()));
    }
    let mut weights = Vec::with_capacity(o.index_weights.len());
    if !o.index_weights.is_empty() {
        if o.index_weights.len() != col_ids.len() {
            return Err(E::usage(format!(
                "stury: --weights count ({}) must match --cols count ({})",
                o.index_weights.len(),
                col_ids.len()
            )));
        }
        for &w in &o.index_weights {
            let q = (w * 16.0).round();
            if !(1.0..=f64::from(u16::MAX)).contains(&q) {
                return Err(E::usage(format!(
                    "stury: --weights value {w} out of representable fixed-point range"
                )));
            }
            weights.push(q as u16);
        }
    }
    let id = db
        .create_index_with_weights(&def.name, name, col_ids, kind, weights.clone())
        .map_err(|e| E::rt_at(db_dir, e))?;
    db.close().map_err(|e| E::rt_at(db_dir, e))?;
    let mut fields = vec![
        ss("path", db_dir),
        ss("status", "created"),
        su("index_id", u64::from(id)),
        ss("table", &def.name),
        ss("name", name),
        ss("kind", index_kind_name(kind)),
        sf("columns", ScalarValue::List(col_names)),
    ];
    if !weights.is_empty() {
        let ws = weights
            .iter()
            .map(|&w| ScalarValue::Float64(f64::from(w) / 16.0))
            .collect();
        fields.push(sf("weights", ScalarValue::List(ws)));
    }
    emit_obj(o, fields)
}

fn run_db_index_list(o: &CliOptions) -> Res {
    let (db_dir, table_filter) = match o.files.as_slice() {
        [db_dir] => (db_dir.as_str(), None),
        [db_dir, table] => (db_dir.as_str(), Some(table.as_str())),
        _ => {
            return Err(E::usage(
                "stury: usage: stury db index list <DB_DIR> [TABLE]",
            ));
        }
    };
    let st = open_db(db_dir, false, false)?.status();
    let filter_tid = match table_filter {
        Some(tbl) => Some(
            st.tables
                .iter()
                .find(|t| t.def.name == tbl)
                .ok_or_else(|| E::rt_at(db_dir, DbError::NotFound(format!("table '{tbl}'"))))?
                .def
                .table_id,
        ),
        None => None,
    };
    let items: Vec<ScalarValue> = st
        .indexes
        .iter()
        .filter(|idx| filter_tid.is_none_or(|tid| idx.table_id == tid))
        .map(|idx| {
            let tbl = st
                .tables
                .iter()
                .find(|t| t.def.table_id == idx.table_id)
                .map(|t| &t.def);
            index_def_to_scalar(idx, tbl)
        })
        .collect();
    let mut fields = vec![ss("path", db_dir)];
    if let Some(tbl) = table_filter {
        fields.push(ss("table", tbl));
    }
    fields.push(sf("indexes", ScalarValue::List(items)));
    emit_obj(o, fields)
}

fn run_db_index_drop(o: &CliOptions) -> Res {
    let [db_dir, name] = o.files.as_slice() else {
        return Err(E::usage(
            "stury: usage: stury db index drop <DB_DIR> <NAME>",
        ));
    };
    if name.is_empty() {
        return Err(E::usage("stury: index name cannot be empty"));
    }
    let db = open_db(db_dir, true, false)?;
    db.drop_index(name).map_err(|e| E::rt_at(db_dir, e))?;
    db.close().map_err(|e| E::rt_at(db_dir, e))?;
    emit_obj(
        o,
        vec![
            ss("path", db_dir),
            ss("name", name),
            ss("status", "dropped"),
        ],
    )
}
