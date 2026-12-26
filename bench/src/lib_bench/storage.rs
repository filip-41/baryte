//! Embedded storage (`.dbsty/` vs SQLite WAL + FTS5 via `rusqlite`) and native `.sty` vs
//! Parquet / Arrow IPC benchmarks (write speed, scan speed, predicate pruning, file size).

use std::fs;
use std::path::Path;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use bytes::Bytes;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::file::statistics::Statistics;
use rusqlite::{Connection, params};
use serde::Deserialize;

use stury::formats::arrow::{
    ArrowBatchWriter, ArrowReadOptions, ArrowWriteOptions, read_arrow_file,
};
use stury::formats::csv::{CsvOptions, read_csv_batches};
use stury::formats::parquet::{
    CompressionCodec, ParquetBatchWriter, ParquetWriteOptions, read_parquet_batches,
};
use stury::formats::sty::{StyReadOptions, StyWriteOptions, read_sty_batches, write_sty_batches};
use stury::host::{InlineExecutor, NeverCancel, OsStoreVfs, OwnedReadAt, StoreVfs};
use stury::model::columnar::{
    CmpOp, ColumnData, LogicalType, PredicateOp, ScalarValue, ScanPredicate,
};
use stury::model::write::FormatBatchWriter;
use stury::ops::query::{QueryEngine, TableSource};
use stury::ops::store::{
    ColumnSpec, DbEngine, DbOptions, DbTableSource, Durability, IndexKind, SearchOptions,
};

use crate::model::CaseRecord;
use crate::timing::{BenchConfig, ProbeOutcome, check_case_parity, measure_lib};

#[derive(Debug, Deserialize)]
struct SeedDoc {
    id: i64,
    category: String,
    score: i64,
    title: String,
    body: String,
}

fn temp_bench_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("stury_bench_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp bench dir");
    dir
}

pub fn run(fixtures_dir: &Path, cfg: BenchConfig) -> Result<Vec<CaseRecord>, String> {
    let mut cases = Vec::new();
    let stury_ver = stury::VERSION;

    // =========================================================================
    // Part A: Native `.sty` vs Parquet vs Arrow IPC (write, file size, scan, pruning)
    // =========================================================================
    let csv_bytes =
        fs::read(fixtures_dir.join("table.csv")).map_err(|e| format!("read table.csv: {e}"))?;
    let (csv_schema, csv_batches) = read_csv_batches(
        &csv_bytes,
        CsvOptions::default(),
        None,
        Vec::new(),
        &InlineExecutor,
        &NeverCancel,
    )
    .map_err(|e| format!("csv scan: {e}"))?;
    let col_names: Vec<&str> = csv_schema.columns.iter().map(|c| c.name.as_str()).collect();
    let logical_types: Vec<LogicalType> = csv_schema
        .columns
        .iter()
        .map(|c| c.logical_type.clone())
        .collect();
    let csv_len = csv_bytes.len() as u64;

    // A1. Write speed & output size: .sty (Snappy) vs Parquet (Snappy) vs Arrow IPC
    {
        let mut entries = Vec::new();
        entries.push(measure_lib(
            "stury-sty",
            Some(stury_ver),
            csv_len,
            cfg,
            || {
                let out = write_sty_batches(
                    &col_names,
                    &logical_types,
                    &csv_batches,
                    StyWriteOptions::default().with_snappy(),
                    &InlineExecutor,
                    &NeverCancel,
                )
                .expect("write sty");
                ProbeOutcome::count(50_000).with_bytes(out.len() as u64)
            },
        ));
        entries.push(measure_lib(
            "stury-parquet",
            Some(stury_ver),
            csv_len,
            cfg,
            || {
                let mut out = Vec::new();
                let mut w = ParquetBatchWriter::with_options(ParquetWriteOptions {
                    compression: CompressionCodec::Snappy,
                    ..ParquetWriteOptions::default()
                })
                .expect("pq writer");
                w.begin(&col_names, &logical_types, &mut out)
                    .expect("pq begin");
                for b in &csv_batches {
                    w.write_batch(b, &mut out).expect("pq batch");
                }
                w.finish(&mut out).expect("pq finish");
                ProbeOutcome::count(50_000).with_bytes(out.len() as u64)
            },
        ));
        entries.push(measure_lib(
            "stury-arrow",
            Some(stury_ver),
            csv_len,
            cfg,
            || {
                let mut out = Vec::new();
                let mut w = ArrowBatchWriter::new(ArrowWriteOptions {
                    use_string_view: false,
                    ..ArrowWriteOptions::default()
                });
                w.begin(&col_names, &logical_types, &mut out)
                    .expect("arrow begin");
                for b in &csv_batches {
                    w.write_batch(b, &mut out).expect("arrow batch");
                }
                w.finish(&mut out).expect("arrow finish");
                ProbeOutcome::count(50_000).with_bytes(out.len() as u64)
            },
        ));
        let parity = check_case_parity(&entries);
        cases.push(CaseRecord {
            suite: "storage".into(),
            case_id: "container_write_50k".into(),
            description: "Columnar write speed & encoded size: .sty vs Parquet (Snappy) vs Arrow IPC (50k rows)".into(),
            input_bytes: csv_len,
            parity,
            extra_note: Some("Tool label shows output file size in KiB".into()),
            entries,
        });
    }

    // A2. Full scan & Selective predicate pruning: .sty vs Parquet vs Arrow IPC
    let sty_bytes =
        fs::read(fixtures_dir.join("table.sty")).map_err(|e| format!("read table.sty: {e}"))?;
    let pq_bytes = fs::read(fixtures_dir.join("table.parquet"))
        .map_err(|e| format!("read table.parquet: {e}"))?;
    let arrow_bytes =
        fs::read(fixtures_dir.join("table.arrow")).map_err(|e| format!("read table.arrow: {e}"))?;

    let sty_ra: Arc<dyn stury::host::ReadAt> =
        Arc::new(OwnedReadAt::new(Arc::from(sty_bytes.as_slice())));
    let pq_ra: Arc<dyn stury::host::ReadAt> =
        Arc::new(OwnedReadAt::new(Arc::from(pq_bytes.as_slice())));
    let arrow_ra: Arc<dyn stury::host::ReadAt> =
        Arc::new(OwnedReadAt::new(Arc::from(arrow_bytes.as_slice())));
    let pq_shared = Bytes::from(pq_bytes.clone());

    {
        let mut entries = Vec::new();
        entries.push(measure_lib(
            "stury-sty",
            Some(stury_ver),
            sty_bytes.len() as u64,
            cfg,
            || {
                let (_, batches) = read_sty_batches(
                    Arc::clone(&sty_ra),
                    StyReadOptions::default(),
                    &InlineExecutor,
                    &NeverCancel,
                )
                .expect("read sty");
                let rows: u64 = batches.iter().map(|b| b.len() as u64).sum();
                ProbeOutcome::count(rows).with_bytes(sty_bytes.len() as u64)
            },
        ));
        entries.push(measure_lib(
            "stury-parquet",
            Some(stury_ver),
            pq_bytes.len() as u64,
            cfg,
            || {
                let batches = read_parquet_batches(
                    Arc::clone(&pq_ra),
                    None,
                    Vec::new(),
                    &InlineExecutor,
                    &NeverCancel,
                )
                .expect("read parquet");
                let rows: u64 = batches.iter().map(|b| b.len() as u64).sum();
                ProbeOutcome::count(rows).with_bytes(pq_bytes.len() as u64)
            },
        ));
        entries.push(measure_lib(
            "stury-arrow",
            Some(stury_ver),
            arrow_bytes.len() as u64,
            cfg,
            || {
                let (_, batches) = read_arrow_file(
                    Arc::clone(&arrow_ra),
                    ArrowReadOptions::default(),
                    &InlineExecutor,
                    &NeverCancel,
                )
                .expect("read arrow");
                let rows: u64 = batches.iter().map(|b| b.len() as u64).sum();
                ProbeOutcome::count(rows).with_bytes(arrow_bytes.len() as u64)
            },
        ));
        entries.push(measure_lib(
            "parquet-rs",
            Some("51"),
            pq_bytes.len() as u64,
            cfg,
            || {
                let reader = ParquetRecordBatchReaderBuilder::try_new(pq_shared.clone())
                    .expect("pq builder")
                    .build()
                    .expect("pq build");
                let mut rows = 0u64;
                for b in reader {
                    rows += b.expect("pq batch").num_rows() as u64;
                }
                ProbeOutcome::count(rows).with_bytes(pq_bytes.len() as u64)
            },
        ));
        let parity = check_case_parity(&entries);
        cases.push(CaseRecord {
            suite: "storage".into(),
            case_id: "container_full_scan_50k".into(),
            description:
                "Full 8-column scan: .sty vs stury Parquet vs stury Arrow vs parquet-rs (50k rows)"
                    .into(),
            input_bytes: csv_len,
            parity,
            extra_note: None,
            entries,
        });
    }

    // A3. Selective predicate pruning (`id == 42000` with projection of `[id, score]`)
    {
        let mut entries = Vec::new();
        entries.push(measure_lib(
            "stury-sty",
            Some(stury_ver),
            sty_bytes.len() as u64,
            cfg,
            || {
                let opts = StyReadOptions {
                    projection: Some(vec![0, 3]),
                    predicates: vec![ScanPredicate {
                        col: 0,
                        op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(42_000)),
                    }],
                    ..StyReadOptions::default()
                };
                let (_, batches) =
                    read_sty_batches(Arc::clone(&sty_ra), opts, &InlineExecutor, &NeverCancel)
                        .expect("sty prune");
                let mut score = 0u64;
                for vb in &batches {
                    if let (ColumnData::FlatI64(ids), ColumnData::FlatI64(scores)) =
                        (&vb.columns[0].data, &vb.columns[1].data)
                    {
                        for row_idx in 0..vb.len() {
                            let phys = vb.sel.as_ref().map_or(row_idx, |s| s[row_idx] as usize);
                            if ids[phys] == 42_000 {
                                score += scores[phys] as u64;
                            }
                        }
                    }
                }
                ProbeOutcome::count(score)
            },
        ));
        entries.push(measure_lib(
            "stury-parquet",
            Some(stury_ver),
            pq_bytes.len() as u64,
            cfg,
            || {
                let batches = read_parquet_batches(
                    Arc::clone(&pq_ra),
                    Some(&[0, 3]),
                    vec![ScanPredicate {
                        col: 0,
                        op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(42_000)),
                    }],
                    &InlineExecutor,
                    &NeverCancel,
                )
                .expect("parquet prune");
                let mut score = 0u64;
                for vb in &batches {
                    if let (ColumnData::FlatI64(ids), ColumnData::FlatI64(scores)) =
                        (&vb.columns[0].data, &vb.columns[1].data)
                    {
                        for row_idx in 0..vb.len() {
                            let phys = vb.sel.as_ref().map_or(row_idx, |s| s[row_idx] as usize);
                            if ids[phys] == 42_000 {
                                score += scores[phys] as u64;
                            }
                        }
                    }
                }
                ProbeOutcome::count(score)
            },
        ));
        entries.push(measure_lib(
            "parquet-rs",
            Some("51"),
            pq_bytes.len() as u64,
            cfg,
            || {
                let builder = ParquetRecordBatchReaderBuilder::try_new(pq_shared.clone())
                    .expect("pq builder");
                let mask = ProjectionMask::roots(builder.parquet_schema(), [0, 3]);
                let matching_rgs: Vec<usize> = builder
                    .metadata()
                    .row_groups()
                    .iter()
                    .enumerate()
                    .filter(|(_, rg)| match rg.column(0).statistics() {
                        Some(Statistics::Int64(s)) if s.has_min_max_set() => {
                            *s.min() <= 42_000 && 42_000 <= *s.max()
                        }
                        _ => true,
                    })
                    .map(|(idx, _)| idx)
                    .collect();
                let reader = builder
                    .with_projection(mask)
                    .with_row_groups(matching_rgs)
                    .build()
                    .expect("pq build");
                let mut score = 0u64;
                for b in reader {
                    let b = b.expect("pq batch");
                    let ids = b.column(0).as_primitive::<Int64Type>();
                    let scores = b.column(1).as_primitive::<Int64Type>();
                    for i in 0..b.num_rows() {
                        if ids.value(i) == 42_000 {
                            score += scores.value(i) as u64;
                        }
                    }
                }
                ProbeOutcome::count(score)
            },
        ));
        let parity = check_case_parity(&entries);
        cases.push(CaseRecord {
            suite: "storage".into(),
            case_id: "container_selective_prune".into(),
            description: "Selective point predicate (id=42000) with SBBF/zone-map/Page-Index pruning: .sty vs Parquet".into(),
            input_bytes: sty_bytes.len() as u64,
            parity,
            extra_note: None,
            entries,
        });
    }

    // =========================================================================
    // Part B: Embedded `.dbsty/` vs SQLite WAL + FTS5 (`rusqlite`)
    // =========================================================================
    let seed_raw = fs::read(fixtures_dir.join("dbsty_seed.ndjson"))
        .map_err(|e| format!("read dbsty_seed.ndjson: {e}"))?;
    let seed_len = seed_raw.len() as u64;
    let docs: Vec<SeedDoc> = seed_raw
        .split(|&b| b == b'\n')
        .filter(|l| !l.is_empty())
        .map(|l| serde_json::from_slice(l).expect("parse seed doc"))
        .collect();
    let doc_count = docs.len() as u64;

    let bench_dir = temp_bench_dir("dbsty_vs_sqlite");
    let dbsty_path = bench_dir.join("bench.dbsty");
    let sqlite_path = bench_dir.join("bench.sqlite");

    let doc_cols = || {
        vec![
            ColumnSpec {
                name: "id".into(),
                logical_type: LogicalType::Int64,
                nullable: false,
            },
            ColumnSpec {
                name: "category".into(),
                logical_type: LogicalType::Utf8,
                nullable: false,
            },
            ColumnSpec {
                name: "score".into(),
                logical_type: LogicalType::Int64,
                nullable: false,
            },
            ColumnSpec {
                name: "title".into(),
                logical_type: LogicalType::Utf8,
                nullable: false,
            },
            ColumnSpec {
                name: "body".into(),
                logical_type: LogicalType::Utf8,
                nullable: false,
            },
        ]
    };

    // B1. Batch insert (5,000 rows in one transaction): .dbsty/ (Buffered WAL) vs SQLite WAL (SYNCHRONOUS=NORMAL)
    {
        let insert_cfg = BenchConfig {
            warmups: 1,
            rounds: 3,
            min_round_ms: 10,
            max_iters: 1,
        };
        let mut entries = Vec::new();
        let ins_dir = bench_dir.join("ins_dbsty");
        entries.push(measure_lib(
            "stury-dbsty",
            Some(stury_ver),
            seed_len,
            insert_cfg,
            || {
                let _ = fs::remove_dir_all(&ins_dir);
                fs::create_dir_all(&ins_dir).expect("mkdir");
                let vfs: Arc<dyn StoreVfs> = Arc::new(OsStoreVfs::new(ins_dir.clone()));
                let opts = DbOptions {
                    durability: Durability::Buffered,
                    ..DbOptions::default()
                };
                let db = DbEngine::open(vfs, opts).expect("dbsty open");
                let mut tx = db.begin_write().expect("begin write");
                tx.create_table("docs", doc_cols(), vec![0])
                    .expect("create table");
                for d in &docs {
                    tx.put(
                        "docs",
                        vec![
                            ScalarValue::Int64(d.id),
                            ScalarValue::Utf8(d.category.clone()),
                            ScalarValue::Int64(d.score),
                            ScalarValue::Utf8(d.title.clone()),
                            ScalarValue::Utf8(d.body.clone()),
                        ],
                    )
                    .expect("put");
                }
                tx.commit().expect("commit");
                db.close().expect("close");
                ProbeOutcome::count(doc_count)
            },
        ));

        let ins_sq = bench_dir.join("ins.sqlite");
        entries.push(measure_lib(
            "sqlite3-wal",
            Some("3.46-bundled"),
            seed_len,
            insert_cfg,
            || {
                let _ = fs::remove_file(&ins_sq);
                let _ = fs::remove_file(ins_sq.with_extension("sqlite-wal"));
                let _ = fs::remove_file(ins_sq.with_extension("sqlite-shm"));
                let mut conn = Connection::open(&ins_sq).expect("sqlite open");
                conn.execute_batch(
                    "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;
                     CREATE TABLE docs (id INTEGER PRIMARY KEY, category TEXT NOT NULL, score INTEGER NOT NULL, title TEXT NOT NULL, body TEXT NOT NULL);",
                )
                .expect("sqlite setup");
                let tx = conn.transaction().expect("tx");
                {
                    let mut stmt = tx
                        .prepare_cached(
                            "INSERT INTO docs (id, category, score, title, body) VALUES (?1, ?2, ?3, ?4, ?5)",
                        )
                        .expect("prep");
                    for d in &docs {
                        stmt.execute(params![d.id, d.category, d.score, d.title, d.body])
                            .expect("insert");
                    }
                }
                tx.commit().expect("commit");
                ProbeOutcome::count(doc_count)
            },
        ));
        let parity = check_case_parity(&entries);
        cases.push(CaseRecord {
            suite: "storage".into(),
            case_id: "db_batch_insert_5k".into(),
            description:
                "Embedded DB transactional batch insert of 5,000 rows (.dbsty/ Buffered vs SQLite WAL synchronous=NORMAL)"
                    .into(),
            input_bytes: seed_len,
            parity,
            extra_note: None,
            entries,
        });
    }

    // Prepare persistent populated `.dbsty/` (with `.sidx` BM25F search index) and SQLite WAL + FTS5
    fs::create_dir_all(&dbsty_path).expect("mkdir dbsty");
    let vfs: Arc<dyn StoreVfs> = Arc::new(OsStoreVfs::new(dbsty_path.clone()));
    let db = DbEngine::open(
        vfs,
        DbOptions {
            durability: Durability::Buffered,
            ..DbOptions::default()
        },
    )
    .map_err(|e| format!("dbsty open: {e}"))?;
    {
        let mut tx = db.begin_write().map_err(|e| format!("begin write: {e}"))?;
        tx.create_table("docs", doc_cols(), vec![0])
            .map_err(|e| format!("create table: {e}"))?;
        for d in &docs {
            tx.put(
                "docs",
                vec![
                    ScalarValue::Int64(d.id),
                    ScalarValue::Utf8(d.category.clone()),
                    ScalarValue::Int64(d.score),
                    ScalarValue::Utf8(d.title.clone()),
                    ScalarValue::Utf8(d.body.clone()),
                ],
            )
            .map_err(|e| format!("put: {e}"))?;
        }
        tx.commit().map_err(|e| format!("commit: {e}"))?;
        db.create_index("docs", "docs_fts", vec![3, 4], IndexKind::Search)
            .map_err(|e| format!("create search index: {e}"))?;
        db.flush_and_checkpoint()
            .map_err(|e| format!("flush_and_checkpoint: {e}"))?;
    }

    let mut sq_conn = Connection::open(&sqlite_path).map_err(|e| format!("sqlite open: {e}"))?;
    sq_conn
        .execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;
             CREATE TABLE docs (id INTEGER PRIMARY KEY, category TEXT NOT NULL, score INTEGER NOT NULL, title TEXT NOT NULL, body TEXT NOT NULL);
             CREATE VIRTUAL TABLE docs_fts USING fts5(title, body, content='docs', content_rowid='id');",
        )
        .map_err(|e| format!("sqlite ddl: {e}"))?;
    {
        let tx = sq_conn
            .transaction()
            .map_err(|e| format!("sqlite tx: {e}"))?;
        {
            let mut stmt = tx
                .prepare("INSERT INTO docs (id, category, score, title, body) VALUES (?1, ?2, ?3, ?4, ?5)")
                .map_err(|e| format!("prep: {e}"))?;
            for d in &docs {
                stmt.execute(params![d.id, d.category, d.score, d.title, d.body])
                    .map_err(|e| format!("ins: {e}"))?;
            }
        }
        tx.execute("INSERT INTO docs_fts(docs_fts) VALUES('rebuild')", [])
            .map_err(|e| format!("fts5 rebuild: {e}"))?;
        tx.commit().map_err(|e| format!("sqlite commit: {e}"))?;
    }

    // B2. Point lookups by primary key (1,000 lookups)
    {
        let keys: Vec<i64> = (0..1000).map(|i| (i * 5) as i64).collect();
        let mut entries = Vec::new();
        entries.push(measure_lib("stury-dbsty", Some(stury_ver), 0, cfg, || {
            let rtx = db.begin_read().expect("begin_read");
            let mut sum = 0i64;
            for &k in &keys {
                if let Some(row) = rtx.get("docs", &[ScalarValue::Int64(k)]).expect("get")
                    && let ScalarValue::Int64(s) = row[2]
                {
                    sum += s;
                }
            }
            ProbeOutcome::count(sum as u64)
        }));
        entries.push(measure_lib(
            "sqlite3-wal",
            Some("3.46-bundled"),
            0,
            cfg,
            || {
                let mut stmt = sq_conn
                    .prepare_cached("SELECT score FROM docs WHERE id = ?1")
                    .expect("prep");
                let mut sum = 0i64;
                for &k in &keys {
                    let s: i64 = stmt.query_row([k], |r| r.get(0)).expect("row");
                    sum += s;
                }
                ProbeOutcome::count(sum as u64)
            },
        ));
        let parity = check_case_parity(&entries);
        cases.push(CaseRecord {
            suite: "storage".into(),
            case_id: "db_point_lookup_1000".into(),
            description: "1,000 primary-key point lookups (.dbsty/ CoW B+Tree vs SQLite WAL)"
                .into(),
            input_bytes: 0,
            parity,
            extra_note: None,
            entries,
        });
    }

    // B3. Full table scan & SQL GROUP BY aggregation
    {
        let mut entries = Vec::new();
        entries.push(measure_lib(
            "stury-dbsty",
            Some(stury_ver),
            seed_len,
            cfg,
            || {
                let src: Arc<dyn TableSource> =
                    Arc::new(DbTableSource::new(Arc::clone(&db), "docs").expect("db table source"));
                let res = QueryEngine::new()
                    .with_primary(src)
                    .query_sql_serial("SELECT SUM(score) FROM input")
                    .expect("dbsty sql");
                let sum = match res.rows().first().and_then(|r| r.first()) {
                    Some(ScalarValue::Int64(v)) => *v as u64,
                    Some(ScalarValue::Int128(v)) => *v as u64,
                    Some(ScalarValue::UInt64(v)) => *v,
                    Some(ScalarValue::Decimal128 {
                        value, scale: 0, ..
                    }) => *value as u64,
                    Some(ScalarValue::Float64(v)) => v.round() as u64,
                    _ => 0,
                };
                ProbeOutcome::count(sum)
            },
        ));
        entries.push(measure_lib(
            "sqlite3-wal",
            Some("3.46-bundled"),
            seed_len,
            cfg,
            || {
                let mut stmt = sq_conn
                    .prepare_cached("SELECT SUM(score) FROM docs")
                    .expect("prep");
                let sum: i64 = stmt.query_row([], |r| r.get(0)).expect("row");
                ProbeOutcome::count(sum as u64)
            },
        ));
        let parity = check_case_parity(&entries);
        cases.push(CaseRecord {
            suite: "storage".into(),
            case_id: "db_sql_scan_sum_5k".into(),
            description: "SQL full-table scan SUM(score) over 5,000 rows (.dbsty/ vs SQLite WAL)"
                .into(),
            input_bytes: seed_len,
            parity,
            extra_note: None,
            entries,
        });
    }

    // B4. Full-text search: `.dbsty/` `.sidx` BM25F vs SQLite FTS5
    {
        let search_opts = SearchOptions {
            require_all_terms: true,
            ..SearchOptions::default()
        };
        let mut entries = Vec::new();
        entries.push(measure_lib(
            "stury-dbsty-bm25f",
            Some(stury_ver),
            seed_len,
            cfg,
            || {
                let rtx = db.begin_read().expect("begin_read");
                let hits = rtx
                    .search("docs", "docs_fts", "vectorized columnar", &search_opts)
                    .expect("bm25f search");
                ProbeOutcome::count(hits.len() as u64)
            },
        ));
        entries.push(measure_lib(
            "sqlite3-fts5",
            Some("3.46-bundled"),
            seed_len,
            cfg,
            || {
                let mut stmt = sq_conn
                    .prepare_cached(
                        "SELECT rowid FROM docs_fts WHERE docs_fts MATCH 'vectorized AND columnar' ORDER BY bm25(docs_fts)",
                    )
                    .expect("prep fts5");
                let count = stmt
                    .query_map([], |r| r.get::<_, i64>(0))
                    .expect("fts5 query")
                    .count() as u64;
                ProbeOutcome::count(count)
            },
        ));
        let parity = check_case_parity(&entries);
        cases.push(CaseRecord {
            suite: "storage".into(),
            case_id: "db_fts_search_5k".into(),
            description: "Full-text BM25 search ('vectorized AND columnar') over 5,000 docs (.dbsty/ .sidx vs SQLite FTS5)".into(),
            input_bytes: seed_len,
            parity,
            extra_note: None,
            entries,
        });
    }

    let _ = db.close();
    drop(sq_conn);
    let _ = fs::remove_dir_all(&bench_dir);

    Ok(cases)
}
