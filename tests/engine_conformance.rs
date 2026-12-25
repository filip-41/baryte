//! End-to-end differential conformance tests for the query IR (`ir`) and vectorized engine
//! (`engine`) against DuckDB across both CSV and Apache Parquet sources.
//!
//! Covers:
//! - Q1: Filtered ungrouped `COUNT(*)`, `SUM`, `AVG`, `MIN`, `MAX` (CSV + Parquet).
//! - Q2: Low-cardinality `GROUP BY` including `NULL`s and `StringView` (CSV + Parquet).
//! - Q3: High-cardinality `GROUP BY` (>25,000 distinct groups triggering adaptive radix-partitioned
//!   aggregation) on both `Int64` and `StringView` (inline `<= 12 B` and out-of-line `> 12 B`).
//! - Q4: Sliding window `SUM`, `AVG`, `MIN`, `MAX`, `ROW_NUMBER`, `RANK`, `DENSE_RANK`, `LAG`,
//!   `LEAD` across both `ROWS BETWEEN 10 PRECEDING AND CURRENT ROW` and `RANGE BETWEEN`, plus
//!   single-partition parallel (`>= 16_384` rows) vs serial exact parity.
//! - Q5: Selective Parquet Page-Index pushdown + residual filter + `TopK`
//!   (`ORDER BY ... DESC NULLS LAST LIMIT 25`).
//! - Exact 4-thread `ThreadPoolExecutor` vs `InlineExecutor` parity on every query.

#![cfg(all(
    feature = "std",
    feature = "fmt-csv",
    feature = "fmt-parquet",
    feature = "query-core"
))]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use stury::engine::{EngineConfig, PipelineGraph, Sink};
use stury::formats::csv::{CsvOptions, CsvSource, sniff_csv};
use stury::formats::parquet::{ParquetMorselSource, ParquetReadOptions, ParquetSource};
use stury::host::{
    Executor, FileReadAt, InlineExecutor, MonotonicClock, NeverCancel, ReadAt, ThreadPoolExecutor,
};
use stury::ir::{
    AggOp, AggregateSpec, BinaryOp, ColId, EvalDialect, ExprArena, FrameBound, FrameKind, SortKey,
    UnaryOp, WindowFrame, WindowOp, WindowSpec,
};
use stury::model::columnar::{OwnedBatch, ScalarValue};

fn duckdb_bin() -> Option<PathBuf> {
    let brew = Path::new("/opt/homebrew/bin/duckdb");
    if brew.exists() {
        return Some(brew.to_path_buf());
    }
    if Command::new("duckdb")
        .arg("--version")
        .output()
        .is_ok_and(|out| out.status.success())
    {
        return Some(PathBuf::from("duckdb"));
    }
    assert!(
        std::env::var("STURY_REQUIRE_DUCKDB").as_deref() != Ok("1"),
        "STURY_REQUIRE_DUCKDB=1 set, but `duckdb` CLI was not found on PATH"
    );
    None
}

struct TempFileGuard(PathBuf);

impl TempFileGuard {
    fn new(tag: &str, ext: &str) -> Self {
        let pid = std::process::id();
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("stury_engine_{tag}_{pid}_{seq}.{ext}"));
        let _ = std::fs::remove_file(&path);
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn run_duckdb(sql: &str) -> String {
    let bin = duckdb_bin().expect("duckdb binary must be present");
    let out = Command::new(bin)
        .arg("-csv")
        .arg("-noheader")
        .arg("-nullvalue")
        .arg("__NULL__")
        .arg("-c")
        .arg(sql)
        .output()
        .expect("failed to execute duckdb");
    assert!(
        out.status.success(),
        "duckdb failed:\nSQL: {sql}\nstderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("duckdb utf8 stdout")
}

fn collect_rows(batches: &[OwnedBatch]) -> Vec<Vec<ScalarValue>> {
    let mut rows = Vec::new();
    for b in batches {
        for r in 0..b.len() {
            let mut row = Vec::with_capacity(b.columns.len());
            for c in &b.columns {
                row.push(c.slice_row_scalar(r));
            }
            rows.push(row);
        }
    }
    rows
}

fn assert_f64_close(got: f64, want: f64, ctx: &str) {
    let diff = (got - want).abs();
    let tol = 1e-6 * want.abs().max(1.0);
    assert!(
        diff <= tol,
        "{ctx}: f64 mismatch got={got} want={want} diff={diff} tol={tol}"
    );
}

fn parse_opt_i64(s: &str) -> Option<i64> {
    if s == "__NULL__" || s.is_empty() {
        None
    } else {
        Some(s.parse().expect("parse i64"))
    }
}

fn parse_opt_i128(s: &str) -> Option<i128> {
    if s == "__NULL__" || s.is_empty() {
        None
    } else {
        Some(s.parse().expect("parse i128"))
    }
}

fn parse_opt_f64(s: &str) -> Option<f64> {
    if s == "__NULL__" || s.is_empty() {
        None
    } else {
        Some(s.parse().expect("parse f64"))
    }
}

fn parse_opt_str(s: &str) -> Option<String> {
    if s == "__NULL__" {
        None
    } else {
        Some(s.to_owned())
    }
}

#[test]
fn q1_filtered_ungrouped_agg_csv_and_parquet_matches_duckdb() {
    if duckdb_bin().is_none() {
        return;
    }
    let pq_tmp = TempFileGuard::new("q1", "parquet");
    let csv_tmp = TempFileGuard::new("q1", "csv");
    let pq_path = pq_tmp.path().to_str().unwrap();
    let csv_path = csv_tmp.path().to_str().unwrap();

    let gen_sql = format!(
        "CREATE TABLE t AS
         SELECT
            i::BIGINT AS id,
            (i % 7)::BIGINT AS grp,
            CASE WHEN i % 11 = 0 THEN NULL ELSE ((i * 37) % 1000)::DOUBLE / 10.0 - 25.0 END AS val
         FROM range(20000) r(i);
         COPY t TO '{pq_path}' (FORMAT PARQUET, COMPRESSION SNAPPY);
         COPY t TO '{csv_path}' (FORMAT CSV, HEADER TRUE);"
    );
    run_duckdb(&gen_sql);

    // Filter: id >= 5000 AND id < 17500 AND (val IS NOT NULL OR grp = 3)
    // Top-level id predicates push down to CsvSource/ParquetSource; OR stays residual!
    let mut arena = ExprArena::new();
    let (c0, c1, c2) = (
        arena.col(ColId(0)),
        arena.col(ColId(1)),
        arena.col(ColId(2)),
    );
    let l5k = arena.lit_expr(ScalarValue::Int64(5000));
    let l17k = arena.lit_expr(ScalarValue::Int64(17500));
    let l3 = arena.lit_expr(ScalarValue::Int64(3));
    let ge5k = arena.binary(BinaryOp::Ge, c0, l5k);
    let lt17k = arena.binary(BinaryOp::Lt, c0, l17k);
    let id_range = arena.binary(BinaryOp::And, ge5k, lt17k);
    let not_null = arena.unary(UnaryOp::IsNotNull, c2);
    let eq3 = arena.binary(BinaryOp::Eq, c1, l3);
    let or_rhs = arena.binary(BinaryOp::Or, not_null, eq3);
    let filter_expr = arena.binary(BinaryOp::And, id_range, or_rhs);
    let (pushed, residual) =
        arena.extract_scan_predicates_arena(filter_expr, None, EvalDialect::Sql3vl);
    assert_eq!(pushed.len(), 2);
    assert!(residual.is_some());

    let duck_out = run_duckdb(&format!(
        "SELECT COUNT(*), SUM(val), AVG(val), MIN(val), MAX(val)
         FROM read_parquet('{pq_path}')
         WHERE id >= 5000 AND id < 17500 AND (val IS NOT NULL OR grp = 3);"
    ));
    let parts: Vec<&str> = duck_out.trim().split(',').collect();
    assert_eq!(parts.len(), 5);
    let want_cnt: i64 = parts[0].parse().unwrap();
    let want_sum: f64 = parts[1].parse().unwrap();
    let want_avg: f64 = parts[2].parse().unwrap();
    let want_min: f64 = parts[3].parse().unwrap();
    let want_max: f64 = parts[4].parse().unwrap();

    let agg_spec = AggregateSpec {
        group_by: Vec::new(),
        aggs: vec![
            AggOp::CountStar,
            AggOp::Sum(2),
            AggOp::Avg(2),
            AggOp::Min(2),
            AggOp::Max(2),
        ],
        grouping_sets: Vec::new(),
    };

    let mut pipe = PipelineGraph::new().with_sink(Sink::HashAggregate(agg_spec));
    if let Some(f) = residual {
        pipe = pipe.with_filter_arena(Arc::new(arena), f);
    }

    let clock = MonotonicClock::new();
    let pool4 = ThreadPoolExecutor::new(4);
    let csv_bytes = std::fs::read(csv_tmp.path()).unwrap();
    let csv_schema = sniff_csv(&csv_bytes, &CsvOptions::default()).unwrap();

    let check_result = |rows: &[Vec<ScalarValue>], label: &str| {
        assert_eq!(rows.len(), 1, "{label}");
        assert_eq!(rows[0][0], ScalarValue::Int64(want_cnt), "{label} count");
        let ScalarValue::Float64(s) = rows[0][1] else {
            panic!("{label} sum type");
        };
        let ScalarValue::Float64(a) = rows[0][2] else {
            panic!("{label} avg type");
        };
        let ScalarValue::Float64(mn) = rows[0][3] else {
            panic!("{label} min type");
        };
        let ScalarValue::Float64(mx) = rows[0][4] else {
            panic!("{label} max type");
        };
        assert_f64_close(s, want_sum, &format!("{label} sum"));
        assert_f64_close(a, want_avg, &format!("{label} avg"));
        assert_f64_close(mn, want_min, &format!("{label} min"));
        assert_f64_close(mx, want_max, &format!("{label} max"));
    };

    // Parquet 1t & 4t
    let mut pq_1t_rows = Vec::new();
    for (label, exec) in [
        ("pq-1t", &InlineExecutor as &dyn Executor),
        ("pq-4t", &pool4 as &dyn Executor),
    ] {
        let reader: Arc<dyn ReadAt> = Arc::new(FileReadAt::open(pq_tmp.path()).unwrap());
        let src = ParquetMorselSource::new(
            ParquetSource::new(reader, None, pushed.clone(), None).unwrap(),
        );
        let (batches, prof) = pipe.execute(&src, exec, &NeverCancel, &clock).unwrap();
        assert!(!prof.format_explain_analyze().is_empty());
        let rows = collect_rows(&batches);
        check_result(&rows, label);
        if label == "pq-1t" {
            pq_1t_rows = rows;
        } else {
            assert_eq!(rows[0][0], pq_1t_rows[0][0]);
        }
    }

    // CSV 1t & 4t (force small chunk_size so 4t splits across multiple chunks)
    for (label, exec) in [
        ("csv-1t", &InlineExecutor as &dyn Executor),
        ("csv-4t", &pool4 as &dyn Executor),
    ] {
        let opts = CsvOptions {
            chunk_size: 32 * 1024,
            ..CsvOptions::default()
        };
        let src = CsvSource::new(
            &csv_bytes,
            csv_schema.clone(),
            opts,
            None,
            pushed.clone(),
            exec,
            &NeverCancel,
        )
        .unwrap();
        let (batches, _) = pipe.execute(&src, exec, &NeverCancel, &clock).unwrap();
        let rows = collect_rows(&batches);
        check_result(&rows, label);
    }
}

#[test]
fn q2_low_cardinality_group_by_nulls_and_string_view_csv_and_parquet() {
    if duckdb_bin().is_none() {
        return;
    }
    let pq_tmp = TempFileGuard::new("q2", "parquet");
    let csv_tmp = TempFileGuard::new("q2", "csv");
    let pq_path = pq_tmp.path().to_str().unwrap();
    let csv_path = csv_tmp.path().to_str().unwrap();

    run_duckdb(&format!(
        "CREATE TABLE t AS
         SELECT
            CASE
                WHEN i % 10 = 0 THEN NULL
                WHEN i % 4 = 0 THEN 'short_a'
                WHEN i % 4 = 1 THEN 'short_b'
                WHEN i % 4 = 2 THEN 'out_of_line_category_region_north_america'
                ELSE 'out_of_line_category_region_europe_west_1'
            END AS cat,
            (i % 100 - 40)::BIGINT AS amt,
            CASE WHEN i % 7 = 0 THEN NULL ELSE (i % 50)::DOUBLE * 0.25 END AS score
         FROM range(12000) r(i);
         COPY t TO '{pq_path}' (FORMAT PARQUET, COMPRESSION ZSTD);
         COPY t TO '{csv_path}' (FORMAT CSV, HEADER TRUE);"
    ));

    let duck_csv = run_duckdb(&format!(
        "SELECT cat, COUNT(*), COUNT(score), SUM(amt), AVG(score), MIN(amt), MAX(amt)
         FROM read_parquet('{pq_path}')
         GROUP BY cat
         ORDER BY cat NULLS FIRST;"
    ));
    let mut want = Vec::new();
    for line in duck_csv.lines() {
        let p: Vec<&str> = line.split(',').collect();
        want.push((
            parse_opt_str(p[0]),
            p[1].parse::<i64>().unwrap(),
            p[2].parse::<i64>().unwrap(),
            p[3].parse::<i128>().unwrap(),
            parse_opt_f64(p[4]),
            p[5].parse::<i64>().unwrap(),
            p[6].parse::<i64>().unwrap(),
        ));
    }

    let spec = AggregateSpec {
        group_by: vec![0],
        aggs: vec![
            AggOp::CountStar,
            AggOp::Count(2),
            AggOp::Sum(1),
            AggOp::Avg(2),
            AggOp::Min(1),
            AggOp::Max(1),
        ],
        grouping_sets: Vec::new(),
    };
    let pipe = PipelineGraph::new().with_sink(Sink::HashAggregate(spec));
    let clock = MonotonicClock::new();
    let pool4 = ThreadPoolExecutor::new(4);
    let csv_bytes = std::fs::read(csv_tmp.path()).unwrap();
    let csv_schema = sniff_csv(&csv_bytes, &CsvOptions::default()).unwrap();

    let verify = |batches: &[OwnedBatch], label: &str| {
        let raw = collect_rows(batches);
        let mut got = Vec::with_capacity(raw.len());
        for r in raw {
            let k = match &r[0] {
                ScalarValue::Null => None,
                ScalarValue::Utf8(s) => Some(s.clone()),
                other => panic!("{label} unexpected key {other:?}"),
            };
            let ScalarValue::Int64(c_star) = r[1] else {
                panic!("{label} c_star")
            };
            let ScalarValue::Int64(c_sc) = r[2] else {
                panic!("{label} c_sc")
            };
            let ScalarValue::Int128(s_amt) = r[3] else {
                panic!("{label} s_amt")
            };
            let avg_sc = match r[4] {
                ScalarValue::Null => None,
                ScalarValue::Float64(v) => Some(v),
                _ => panic!("{label} avg_sc"),
            };
            let ScalarValue::Int64(mn) = r[5] else {
                panic!("{label} mn")
            };
            let ScalarValue::Int64(mx) = r[6] else {
                panic!("{label} mx")
            };
            got.push((k, c_star, c_sc, s_amt, avg_sc, mn, mx));
        }
        got.sort_by(|a, b| a.0.cmp(&b.0));
        assert_eq!(got.len(), want.len(), "{label} group count");
        for (g, w) in got.iter().zip(want.iter()) {
            assert_eq!(g.0, w.0, "{label} key");
            assert_eq!(g.1, w.1, "{label} count(*)");
            assert_eq!(g.2, w.2, "{label} count(score)");
            assert_eq!(g.3, w.3, "{label} sum(amt)");
            match (g.4, w.4) {
                (Some(ga), Some(wa)) => assert_f64_close(ga, wa, label),
                (None, None) => {}
                _ => panic!("{label} avg nullability mismatch"),
            }
            assert_eq!(g.5, w.5, "{label} min");
            assert_eq!(g.6, w.6, "{label} max");
        }
    };

    for (label, exec) in [
        ("q2-pq-1t", &InlineExecutor as &dyn Executor),
        ("q2-pq-4t", &pool4 as &dyn Executor),
    ] {
        let reader: Arc<dyn ReadAt> = Arc::new(FileReadAt::open(pq_tmp.path()).unwrap());
        let src =
            ParquetMorselSource::new(ParquetSource::new(reader, None, Vec::new(), None).unwrap());
        let (batches, _) = pipe.execute(&src, exec, &NeverCancel, &clock).unwrap();
        verify(&batches, label);
    }

    for (label, exec) in [
        ("q2-csv-1t", &InlineExecutor as &dyn Executor),
        ("q2-csv-4t", &pool4 as &dyn Executor),
    ] {
        let opts = CsvOptions {
            chunk_size: 32 * 1024,
            ..CsvOptions::default()
        };
        let src = CsvSource::new(
            &csv_bytes,
            csv_schema.clone(),
            opts,
            None,
            Vec::new(),
            exec,
            &NeverCancel,
        )
        .unwrap();
        let (batches, _) = pipe.execute(&src, exec, &NeverCancel, &clock).unwrap();
        verify(&batches, label);
    }
}

#[test]
fn q3_high_cardinality_partitioned_int64_and_string_view_csv_and_parquet() {
    if duckdb_bin().is_none() {
        return;
    }
    let pq_tmp = TempFileGuard::new("q3", "parquet");
    let csv_tmp = TempFileGuard::new("q3", "csv");
    let pq_path = pq_tmp.path().to_str().unwrap();
    let csv_path = csv_tmp.path().to_str().unwrap();

    // 60,000 rows with 26,000 distinct groups (> LOCAL_HT_LIMIT = 16,384) for both Int64 and
    // mixed inline (<= 12 B) + out-of-line (> 12 B) StringView keys!
    run_duckdb(&format!(
        "CREATE TABLE t AS
         SELECT
            (i % 26000)::BIGINT AS k_int,
            CASE
                WHEN (i % 26000) % 2 = 0 THEN 'k_' || (i % 26000)::VARCHAR
                ELSE 'long_group_key_exceeding_12b_' || (i % 26000)::VARCHAR
            END AS k_str,
            ((i * 13) % 500)::BIGINT AS v
         FROM range(60000) r(i);
         COPY t TO '{pq_path}' (FORMAT PARQUET, COMPRESSION LZ4_RAW);
         COPY t TO '{csv_path}' (FORMAT CSV, HEADER TRUE);"
    ));

    // Check DuckDB reference aggregates of the grouped results (checksum + group count).
    let duck_int = run_duckdb(&format!(
        "WITH g AS (
            SELECT k_int, COUNT(*) AS c, SUM(v) AS s, MIN(v) AS mn, MAX(v) AS mx
            FROM read_parquet('{pq_path}') GROUP BY k_int
         )
         SELECT COUNT(*), SUM(c), SUM(s), SUM(mn), SUM(mx) FROM g;"
    ));
    let p_int: Vec<i128> = duck_int
        .trim()
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect();
    assert_eq!(p_int[0], 26_000);

    let duck_str = run_duckdb(&format!(
        "WITH g AS (
            SELECT k_str, COUNT(*) AS c, SUM(v) AS s
            FROM read_parquet('{pq_path}') GROUP BY k_str
         )
         SELECT COUNT(*), SUM(c), SUM(s) FROM g;"
    ));
    let p_str: Vec<i128> = duck_str
        .trim()
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect();
    assert_eq!(p_str[0], 26_000);

    let spec_int = AggregateSpec {
        group_by: vec![0],
        aggs: vec![
            AggOp::CountStar,
            AggOp::Sum(2),
            AggOp::Min(2),
            AggOp::Max(2),
        ],
        grouping_sets: Vec::new(),
    };
    let spec_str = AggregateSpec {
        group_by: vec![1],
        aggs: vec![AggOp::CountStar, AggOp::Sum(2)],
        grouping_sets: Vec::new(),
    };

    let pipe_int = PipelineGraph::new().with_sink(Sink::HashAggregate(spec_int));
    let pipe_str = PipelineGraph::new().with_sink(Sink::HashAggregate(spec_str));
    let clock = MonotonicClock::new();
    let pool4 = ThreadPoolExecutor::new(4);
    let csv_bytes = std::fs::read(csv_tmp.path()).unwrap();
    let csv_schema = sniff_csv(&csv_bytes, &CsvOptions::default()).unwrap();

    let summarize_int = |bs: &[OwnedBatch]| -> Vec<(i64, i64, i128, i64, i64)> {
        let mut rows = Vec::new();
        for b in bs {
            for r in 0..b.len() {
                let ScalarValue::Int64(k) = b.columns[0].slice_row_scalar(r) else {
                    panic!()
                };
                let ScalarValue::Int64(c) = b.columns[1].slice_row_scalar(r) else {
                    panic!()
                };
                let ScalarValue::Int128(s) = b.columns[2].slice_row_scalar(r) else {
                    panic!()
                };
                let ScalarValue::Int64(mn) = b.columns[3].slice_row_scalar(r) else {
                    panic!()
                };
                let ScalarValue::Int64(mx) = b.columns[4].slice_row_scalar(r) else {
                    panic!()
                };
                rows.push((k, c, s, mn, mx));
            }
        }
        rows.sort_by_key(|r| r.0);
        rows
    };

    let summarize_str = |bs: &[OwnedBatch]| -> Vec<(String, i64, i128)> {
        let mut rows = Vec::new();
        for b in bs {
            for r in 0..b.len() {
                let ScalarValue::Utf8(k) = b.columns[0].slice_row_scalar(r) else {
                    panic!()
                };
                let ScalarValue::Int64(c) = b.columns[1].slice_row_scalar(r) else {
                    panic!()
                };
                let ScalarValue::Int128(s) = b.columns[2].slice_row_scalar(r) else {
                    panic!()
                };
                rows.push((k, c, s));
            }
        }
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        rows
    };

    // Int64 group-by: Parquet 1t/4t + CSV 1t/4t exact parity & DuckDB checksums
    let mut ref_int = Vec::new();
    for (is_csv, exec) in [
        (false, &InlineExecutor as &dyn Executor),
        (false, &pool4 as &dyn Executor),
        (true, &InlineExecutor as &dyn Executor),
        (true, &pool4 as &dyn Executor),
    ] {
        let batches = if is_csv {
            let opts = CsvOptions {
                chunk_size: 128 * 1024,
                ..CsvOptions::default()
            };
            let src = CsvSource::new(
                &csv_bytes,
                csv_schema.clone(),
                opts,
                None,
                Vec::new(),
                exec,
                &NeverCancel,
            )
            .unwrap();
            pipe_int
                .execute(&src, exec, &NeverCancel, &clock)
                .unwrap()
                .0
        } else {
            let reader: Arc<dyn ReadAt> = Arc::new(FileReadAt::open(pq_tmp.path()).unwrap());
            let src = ParquetMorselSource::new(
                ParquetSource::new(reader, None, Vec::new(), None).unwrap(),
            );
            pipe_int
                .execute(&src, exec, &NeverCancel, &clock)
                .unwrap()
                .0
        };
        let rows = summarize_int(&batches);
        assert_eq!(rows.len() as i128, p_int[0]);
        assert_eq!(rows.iter().map(|r| i128::from(r.1)).sum::<i128>(), p_int[1]);
        assert_eq!(rows.iter().map(|r| r.2).sum::<i128>(), p_int[2]);
        assert_eq!(rows.iter().map(|r| i128::from(r.3)).sum::<i128>(), p_int[3]);
        assert_eq!(rows.iter().map(|r| i128::from(r.4)).sum::<i128>(), p_int[4]);
        if ref_int.is_empty() {
            ref_int = rows;
        } else {
            assert_eq!(rows, ref_int);
        }
    }

    // StringView group-by (inline + out-of-line > 12 B): Parquet 1t/4t + CSV 4t exact parity
    let mut ref_str = Vec::new();
    for (is_csv, exec) in [
        (false, &InlineExecutor as &dyn Executor),
        (false, &pool4 as &dyn Executor),
        (true, &pool4 as &dyn Executor),
    ] {
        let batches = if is_csv {
            let opts = CsvOptions {
                chunk_size: 128 * 1024,
                ..CsvOptions::default()
            };
            let src = CsvSource::new(
                &csv_bytes,
                csv_schema.clone(),
                opts,
                None,
                Vec::new(),
                exec,
                &NeverCancel,
            )
            .unwrap();
            pipe_str
                .execute(&src, exec, &NeverCancel, &clock)
                .unwrap()
                .0
        } else {
            let reader: Arc<dyn ReadAt> = Arc::new(FileReadAt::open(pq_tmp.path()).unwrap());
            let src = ParquetMorselSource::new(
                ParquetSource::new(reader, None, Vec::new(), None).unwrap(),
            );
            pipe_str
                .execute(&src, exec, &NeverCancel, &clock)
                .unwrap()
                .0
        };
        let rows = summarize_str(&batches);
        assert_eq!(rows.len() as i128, p_str[0]);
        assert_eq!(rows.iter().map(|r| i128::from(r.1)).sum::<i128>(), p_str[1]);
        assert_eq!(rows.iter().map(|r| r.2).sum::<i128>(), p_str[2]);
        if ref_str.is_empty() {
            ref_str = rows;
        } else {
            assert_eq!(rows, ref_str);
        }
    }
}

#[test]
fn q4_sliding_window_rows_range_and_single_partition_parallel_parity() {
    if duckdb_bin().is_none() {
        return;
    }
    let pq_tmp = TempFileGuard::new("q4_part", "parquet");
    let csv_tmp = TempFileGuard::new("q4_part", "csv");
    let pq_path = pq_tmp.path().to_str().unwrap();
    let csv_path = csv_tmp.path().to_str().unwrap();

    // Multi-partition dataset with ties (for RANK / DENSE_RANK / RANGE) and NULLs.
    run_duckdb(&format!(
        "CREATE TABLE t AS
         SELECT
            (i % 5)::BIGINT AS part_k,
            ((i / 5) % 40)::BIGINT AS ord_k,
            i::BIGINT AS row_id,
            CASE WHEN i % 13 = 0 THEN NULL ELSE ((i * 19) % 200)::DOUBLE - 50.0 END AS val
         FROM range(600) r(i);
         COPY t TO '{pq_path}' (FORMAT PARQUET, COMPRESSION SNAPPY);
         COPY t TO '{csv_path}' (FORMAT CSV, HEADER TRUE);"
    ));

    // Part A: ROWS BETWEEN 10 PRECEDING AND CURRENT ROW with full window function suite.
    let duck_rows = run_duckdb(&format!(
        "SELECT
            part_k, ord_k, row_id,
            ROW_NUMBER() OVER w,
            RANK() OVER w,
            DENSE_RANK() OVER w,
            LAG(val, 2) OVER w,
            LEAD(val, 2) OVER w,
            SUM(val) OVER (PARTITION BY part_k ORDER BY ord_k, row_id ROWS BETWEEN 10 PRECEDING AND CURRENT ROW),
            AVG(val) OVER (PARTITION BY part_k ORDER BY ord_k, row_id ROWS BETWEEN 10 PRECEDING AND CURRENT ROW),
            MIN(val) OVER (PARTITION BY part_k ORDER BY ord_k, row_id ROWS BETWEEN 10 PRECEDING AND CURRENT ROW),
            MAX(val) OVER (PARTITION BY part_k ORDER BY ord_k, row_id ROWS BETWEEN 10 PRECEDING AND CURRENT ROW)
         FROM read_parquet('{pq_path}')
         WINDOW w AS (PARTITION BY part_k ORDER BY ord_k, row_id)
         ORDER BY part_k, ord_k, row_id;"
    ));

    let spec_rows = WindowSpec::new(
        vec![0],
        vec![SortKey::asc(1), SortKey::asc(2)],
        WindowFrame {
            kind: FrameKind::Rows,
            start: FrameBound::Preceding(10),
            end: FrameBound::CurrentRow,
            exclude: stury::ir::FrameExclude::NoOthers,
        },
        vec![
            WindowOp::RowNumber,
            WindowOp::Rank,
            WindowOp::DenseRank,
            WindowOp::Lag {
                col: 3,
                offset: 2,
                default: None,
                null_treatment: stury::ir::NullTreatment::RespectNulls,
            },
            WindowOp::Lead {
                col: 3,
                offset: 2,
                default: None,
                null_treatment: stury::ir::NullTreatment::RespectNulls,
            },
            WindowOp::Sum(3),
            WindowOp::Avg(3),
            WindowOp::Min(3),
            WindowOp::Max(3),
        ],
    );

    let pipe_rows = PipelineGraph::new().with_sink(Sink::Window(spec_rows));
    let clock = MonotonicClock::new();
    let pool4 = ThreadPoolExecutor::new(4);
    let csv_bytes = std::fs::read(csv_tmp.path()).unwrap();
    let csv_schema = sniff_csv(&csv_bytes, &CsvOptions::default()).unwrap();

    for (label, is_csv, exec) in [
        ("q4-rows-pq-1t", false, &InlineExecutor as &dyn Executor),
        ("q4-rows-pq-4t", false, &pool4 as &dyn Executor),
        ("q4-rows-csv-4t", true, &pool4 as &dyn Executor),
    ] {
        let batches = if is_csv {
            let src = CsvSource::new(
                &csv_bytes,
                csv_schema.clone(),
                CsvOptions::default(),
                None,
                Vec::new(),
                exec,
                &NeverCancel,
            )
            .unwrap();
            pipe_rows
                .execute(&src, exec, &NeverCancel, &clock)
                .unwrap()
                .0
        } else {
            let reader: Arc<dyn ReadAt> = Arc::new(FileReadAt::open(pq_tmp.path()).unwrap());
            let src = ParquetMorselSource::new(
                ParquetSource::new(reader, None, Vec::new(), None).unwrap(),
            );
            pipe_rows
                .execute(&src, exec, &NeverCancel, &clock)
                .unwrap()
                .0
        };

        let mut got = collect_rows(&batches);
        got.sort_by_key(|r| {
            let ScalarValue::Int64(p) = r[0] else {
                panic!()
            };
            let ScalarValue::Int64(o) = r[1] else {
                panic!()
            };
            let ScalarValue::Int64(id) = r[2] else {
                panic!()
            };
            (p, o, id)
        });

        let want_lines: Vec<&str> = duck_rows.lines().collect();
        assert_eq!(got.len(), want_lines.len(), "{label} row count");
        for (i, (g, line)) in got.iter().zip(want_lines.iter()).enumerate() {
            let w: Vec<&str> = line.split(',').collect();
            assert_eq!(
                g[4],
                ScalarValue::Int64(w[3].parse().unwrap()),
                "{label} rn {i}"
            );
            assert_eq!(
                g[5],
                ScalarValue::Int64(w[4].parse().unwrap()),
                "{label} rank {i}"
            );
            assert_eq!(
                g[6],
                ScalarValue::Int64(w[5].parse().unwrap()),
                "{label} dense {i}"
            );
            for (col_i, duck_i) in [(7, 6), (8, 7), (9, 8), (10, 9), (11, 10), (12, 11)] {
                match (&g[col_i], parse_opt_f64(w[duck_i])) {
                    (ScalarValue::Null, None) => {}
                    (ScalarValue::Float64(gv), Some(wv)) => {
                        assert_f64_close(*gv, wv, &format!("{label} row={i} col={col_i}"));
                    }
                    (got_v, want_v) => {
                        panic!("{label} row={i} col={col_i}: {got_v:?} vs {want_v:?}")
                    }
                }
            }
        }
    }

    // Part B: RANGE BETWEEN 3 PRECEDING AND CURRENT ROW (with peer ties on ord_k!).
    let duck_range = run_duckdb(&format!(
        "SELECT
            part_k, ord_k,
            RANK() OVER (PARTITION BY part_k ORDER BY ord_k),
            DENSE_RANK() OVER (PARTITION BY part_k ORDER BY ord_k),
            SUM(row_id) OVER (PARTITION BY part_k ORDER BY ord_k RANGE BETWEEN 3 PRECEDING AND CURRENT ROW),
            COUNT(val) OVER (PARTITION BY part_k ORDER BY ord_k RANGE BETWEEN 3 PRECEDING AND CURRENT ROW)
         FROM read_parquet('{pq_path}')
         ORDER BY part_k, ord_k, row_id;"
    ));
    let spec_range = WindowSpec::new(
        vec![0],
        vec![SortKey::asc(1)],
        WindowFrame {
            kind: FrameKind::Range,
            start: FrameBound::Preceding(3),
            end: FrameBound::CurrentRow,
            exclude: stury::ir::FrameExclude::NoOthers,
        },
        vec![
            WindowOp::Rank,
            WindowOp::DenseRank,
            WindowOp::Sum(2),
            WindowOp::Count(3),
        ],
    );
    let pipe_range = PipelineGraph::new().with_sink(Sink::Window(spec_range));
    let reader: Arc<dyn ReadAt> = Arc::new(FileReadAt::open(pq_tmp.path()).unwrap());
    let src = ParquetMorselSource::new(ParquetSource::new(reader, None, Vec::new(), None).unwrap());
    let (range_batches, _) = pipe_range
        .execute(&src, &pool4, &NeverCancel, &clock)
        .unwrap();
    let mut range_got = collect_rows(&range_batches);
    range_got.sort_by_key(|r| {
        let ScalarValue::Int64(p) = r[0] else {
            panic!()
        };
        let ScalarValue::Int64(o) = r[1] else {
            panic!()
        };
        let ScalarValue::Int64(id) = r[2] else {
            panic!()
        };
        (p, o, id)
    });
    let want_range: Vec<&str> = duck_range.lines().collect();
    assert_eq!(range_got.len(), want_range.len());
    for (i, (g, line)) in range_got.iter().zip(want_range.iter()).enumerate() {
        let w: Vec<&str> = line.split(',').collect();
        assert_eq!(
            g[4],
            ScalarValue::Int64(w[2].parse().unwrap()),
            "range rank {i}"
        );
        assert_eq!(
            g[5],
            ScalarValue::Int64(w[3].parse().unwrap()),
            "range dense {i}"
        );
        assert_eq!(
            g[6],
            parse_opt_i128(w[4]).map_or(ScalarValue::Null, ScalarValue::Int128),
            "range sum {i}"
        );
        assert_eq!(
            g[7],
            ScalarValue::Int64(parse_opt_i64(w[5]).unwrap()),
            "range count {i}"
        );
    }

    // Part C: Single-partition parallel (>= 16,384 rows) vs serial exact parity (both bounded halo
    // and unbounded prefix reduction!).
    let big_pq = TempFileGuard::new("q4_single_par", "parquet");
    let big_path = big_pq.path().to_str().unwrap();
    run_duckdb(&format!(
        "COPY (
            SELECT i::BIGINT AS ts, ((i * 29) % 1000)::DOUBLE / 10.0 AS x
            FROM range(20000) r(i)
         ) TO '{big_path}' (FORMAT PARQUET, COMPRESSION SNAPPY);"
    ));

    for frame in [
        WindowFrame {
            kind: FrameKind::Rows,
            start: FrameBound::Preceding(10),
            end: FrameBound::CurrentRow,
            exclude: stury::ir::FrameExclude::NoOthers,
        },
        WindowFrame {
            kind: FrameKind::Rows,
            start: FrameBound::UnboundedPreceding,
            end: FrameBound::CurrentRow,
            exclude: stury::ir::FrameExclude::NoOthers,
        },
    ] {
        let spec_single = WindowSpec::new(
            Vec::new(),
            vec![SortKey::asc(0)],
            frame,
            vec![
                WindowOp::RowNumber,
                WindowOp::Sum(1),
                WindowOp::Avg(1),
                WindowOp::Min(1),
                WindowOp::Max(1),
                WindowOp::Lag {
                    col: 1,
                    offset: 3,
                    default: Some(ScalarValue::Float64(-1.0)),
                    null_treatment: stury::ir::NullTreatment::RespectNulls,
                },
            ],
        );
        let pipe = PipelineGraph::new().with_sink(Sink::Window(spec_single));

        let r1: Arc<dyn ReadAt> = Arc::new(FileReadAt::open(big_pq.path()).unwrap());
        let s1 = ParquetMorselSource::new(ParquetSource::new(r1, None, Vec::new(), None).unwrap());
        let (b1, _) = pipe
            .execute(&s1, &InlineExecutor, &NeverCancel, &clock)
            .unwrap();

        let r4: Arc<dyn ReadAt> = Arc::new(FileReadAt::open(big_pq.path()).unwrap());
        let s4 = ParquetMorselSource::new(ParquetSource::new(r4, None, Vec::new(), None).unwrap());
        let (b4, _) = pipe.execute(&s4, &pool4, &NeverCancel, &clock).unwrap();

        let rows1 = collect_rows(&b1);
        let rows4 = collect_rows(&b4);
        assert_eq!(rows1.len(), 20_000);
        assert_eq!(rows4.len(), 20_000);
        for i in 0..20_000 {
            assert_eq!(rows1[i][0], rows4[i][0]);
            assert_eq!(rows1[i][2], rows4[i][2]);
            for col_i in [3, 4, 5, 6, 7] {
                match (&rows1[i][col_i], &rows4[i][col_i]) {
                    (ScalarValue::Float64(a), ScalarValue::Float64(b)) => {
                        assert_f64_close(
                            *a,
                            *b,
                            &format!("single-part frame={frame:?} row={i} col={col_i}"),
                        );
                    }
                    (a, b) => assert_eq!(a, b),
                }
            }
        }
    }
}

#[test]
fn q5_parquet_page_index_pushdown_residual_filter_and_topk() {
    if duckdb_bin().is_none() {
        return;
    }
    let pq_tmp = TempFileGuard::new("q5", "parquet");
    let pq_path = pq_tmp.path().to_str().unwrap();

    // Sorted `k` across many small pages -> selective predicate prunes >80% of pages via Page Index!
    run_duckdb(&format!(
        "COPY (
            SELECT
                i::BIGINT AS k,
                CASE WHEN i % 50 = 0 THEN NULL ELSE ((i * 73) % 10000)::BIGINT END AS score,
                (i % 5)::BIGINT AS tag,
                'item_' || i::VARCHAR AS label
            FROM range(100000) r(i)
         ) TO '{pq_path}' (FORMAT PARQUET, COMPRESSION SNAPPY, ROW_GROUP_SIZE 100000);"
    ));

    // Selective pushed predicate `k BETWEEN 92000 AND 95999` + residual `(score % 2 = 0) OR (tag = 0)`
    // -> ORDER BY score DESC NULLS LAST, k ASC LIMIT 25.
    let mut arena = ExprArena::new();
    let (c0, c1, c2) = (
        arena.col(ColId(0)),
        arena.col(ColId(1)),
        arena.col(ColId(2)),
    );
    let l92k = arena.lit_expr(ScalarValue::Int64(92_000));
    let l95k = arena.lit_expr(ScalarValue::Int64(95_999));
    let l2 = arena.lit_expr(ScalarValue::Int64(2));
    let l0 = arena.lit_expr(ScalarValue::Int64(0));
    let btw = arena.between(c0, l92k, l95k, true, true);
    let mod2 = arena.binary(BinaryOp::Mod, c1, l2);
    let mod_eq0 = arena.binary(BinaryOp::Eq, mod2, l0);
    let tag_eq0 = arena.binary(BinaryOp::Eq, c2, l0);
    let or_rhs = arena.binary(BinaryOp::Or, mod_eq0, tag_eq0);
    let full_filter = arena.binary(BinaryOp::And, btw, or_rhs);
    let (pushed, residual) =
        arena.extract_scan_predicates_arena(full_filter, None, EvalDialect::Sql3vl);
    assert_eq!(pushed.len(), 1);
    assert!(residual.is_some());

    let duck_out = run_duckdb(&format!(
        "SELECT k, score, tag, label
         FROM read_parquet('{pq_path}')
         WHERE (k BETWEEN 92000 AND 95999) AND ((score % 2 = 0) OR (tag = 0))
         ORDER BY score DESC NULLS LAST, k ASC
         LIMIT 25;"
    ));
    let mut want = Vec::new();
    for line in duck_out.lines() {
        let p: Vec<&str> = line.split(',').collect();
        want.push(vec![
            ScalarValue::Int64(p[0].parse().unwrap()),
            parse_opt_i64(p[1]).map_or(ScalarValue::Null, ScalarValue::Int64),
            ScalarValue::Int64(p[2].parse().unwrap()),
            ScalarValue::Utf8(p[3].to_owned()),
        ]);
    }
    assert_eq!(want.len(), 25);

    let keys = vec![
        SortKey {
            col: 1,
            descending: true,
            nulls_first: false,
        },
        SortKey::asc(0),
    ];

    let mut pipe = PipelineGraph::new().with_sink(Sink::TopK { keys, limit: 25 });
    if let Some(f) = residual {
        pipe = pipe.with_filter_arena(Arc::new(arena), f);
    }

    let clock = MonotonicClock::new();
    let pool4 = ThreadPoolExecutor::new(4);

    for (label, exec) in [
        ("q5-1t", &InlineExecutor as &dyn Executor),
        ("q5-4t", &pool4 as &dyn Executor),
    ] {
        let reader: Arc<dyn ReadAt> = Arc::new(FileReadAt::open(pq_tmp.path()).unwrap());
        let pq_src = ParquetSource::with_options(
            reader,
            ParquetReadOptions {
                projection: None,
                predicates: pushed.clone(),
                budget: None,
                target_parallelism: 4,
                ..ParquetReadOptions::default()
            },
        )
        .unwrap();
        let stats = pq_src.stats();
        if stats.pages_total > 0 {
            assert!(
                stats.pages_pruned > 0,
                "{label}: expected Page Index pruning on selective range predicate, stats={stats:?}"
            );
        }
        let src = ParquetMorselSource::new(pq_src);
        let (batches, _) = pipe.execute(&src, exec, &NeverCancel, &clock).unwrap();
        let got = collect_rows(&batches);
        assert_eq!(got, want, "{label} TopK mismatch");
    }
}

#[test]
fn shared_budget_pool_between_parquet_source_and_hash_aggregate() {
    if duckdb_bin().is_none() {
        return;
    }
    use stury::engine::{BudgetPool, aggregate_batches};
    use stury::formats::parquet::ParquetError;
    use stury::model::columnar::{BudgetAccount, VectorBatch};

    let pq_tmp = TempFileGuard::new("shared_budget", "parquet");
    let pq_path = pq_tmp.path().to_str().unwrap();
    run_duckdb(&format!(
        "COPY (
            SELECT
                'budget_shared_group_key_' || (i % 500)::VARCHAR AS grp,
                (i % 100)::BIGINT AS val
            FROM range(4000) t(i)
        ) TO '{pq_path}' (FORMAT PARQUET, COMPRESSION UNCOMPRESSED);"
    ));

    // 1. Generous shared pool: ParquetSource reserves page buffers, HashAggregate shares the same
    //    pool, and `pool.used()` returns to exact 0 after all batches drop without underflow.
    let pool = Arc::new(BudgetPool::new(64 * 1024 * 1024, None));
    let reader: Arc<dyn ReadAt> = Arc::new(FileReadAt::open(pq_tmp.path()).unwrap());
    let pq_src = ParquetSource::new(
        Arc::clone(&reader),
        None,
        Vec::new(),
        Some(Arc::clone(&pool) as Arc<dyn BudgetAccount>),
    )
    .unwrap();
    let schema = pq_src.logical_schema();
    let mut batches = Vec::new();
    let mut st = pq_src.new_worker_state();
    while let Some(mut m) = pq_src.claim_morsel() {
        loop {
            let mut b = VectorBatch::new_with_schema(&schema, 2048);
            if pq_src.next_batch(&mut m, &mut st, &mut b).unwrap() {
                batches.push(b);
            } else {
                break;
            }
        }
    }
    assert!(
        pool.used() > 0 && pool.peak() >= pool.used(),
        "expected positive live reservation from ParquetSource pages, used={} peak={}",
        pool.used(),
        pool.peak()
    );
    let spec = AggregateSpec {
        group_by: vec![0],
        aggs: vec![AggOp::CountStar, AggOp::Sum(1)],
        grouping_sets: Vec::new(),
    };
    let (agg_out, _) = aggregate_batches(
        &batches,
        &schema,
        &spec,
        &pool,
        42,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let total_groups: usize = agg_out.iter().map(OwnedBatch::len).sum();
    assert_eq!(total_groups, 500);
    drop(agg_out);
    drop(batches);
    drop(pq_src);
    assert_eq!(
        pool.used(),
        0,
        "shared BudgetPool must return to exact 0 after drop"
    );

    // 2. Tiny budget pool denies ParquetSource page reservation with ParquetError::OutOfMemory.
    let tiny = Arc::new(BudgetPool::new(16, None));
    let pq_tiny = ParquetSource::new(
        reader,
        None,
        Vec::new(),
        Some(Arc::clone(&tiny) as Arc<dyn BudgetAccount>),
    )
    .unwrap();
    let mut tiny_st = pq_tiny.new_worker_state();
    let mut tiny_batch = VectorBatch::new_with_schema(&schema, 2048);
    let mut m = pq_tiny.claim_morsel().unwrap();
    assert_eq!(
        pq_tiny.next_batch(&mut m, &mut tiny_st, &mut tiny_batch),
        Err(ParquetError::OutOfMemory)
    );
    assert_eq!(tiny.used(), 0);
}

// ============================================================================
// Pure-Rust deterministic CI conformance suite (runs unconditionally without DuckDB!)
// ============================================================================

struct MinimalThriftWriter(Vec<u8>);

impl MinimalThriftWriter {
    fn new() -> Self {
        Self(Vec::new())
    }
    fn uleb(&mut self, mut v: u64) {
        loop {
            let mut b = (v & 0x7F) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            self.0.push(b);
            if v == 0 {
                break;
            }
        }
    }
    fn zigzag_i32(&mut self, v: i32) {
        self.uleb(((v << 1) ^ (v >> 31)) as u32 as u64);
    }
    fn zigzag_i64(&mut self, v: i64) {
        self.uleb(((v << 1) ^ (v >> 63)) as u64);
    }
    fn field(&mut self, last: &mut i16, id: i16, ty: u8) {
        let delta = id - *last;
        assert!(delta > 0 && delta <= 15);
        self.0.push(((delta as u8) << 4) | (ty & 0x0F));
        *last = id;
    }
    fn field_i32(&mut self, last: &mut i16, id: i16, v: i32) {
        self.field(last, id, 5);
        self.zigzag_i32(v);
    }
    fn field_i64(&mut self, last: &mut i16, id: i16, v: i64) {
        self.field(last, id, 6);
        self.zigzag_i64(v);
    }
    fn field_bytes(&mut self, last: &mut i16, id: i16, b: &[u8]) {
        self.field(last, id, 8);
        self.uleb(b.len() as u64);
        self.0.extend_from_slice(b);
    }
    fn list_hdr(&mut self, elem_ty: u8, len: usize) {
        if len < 15 {
            self.0.push(((len as u8) << 4) | (elem_ty & 0x0F));
        } else {
            self.0.push(0xF0 | (elem_ty & 0x0F));
            self.uleb(len as u64);
        }
    }
    fn stop(&mut self) {
        self.0.push(0);
    }
}

/// Builds a pure-Rust Parquet file with 2 REQUIRED INT64 columns (`ts`, `val`), `n_pages` sorted
/// data pages of `rows_per_page` rows, and Thrift Compact `ColumnIndex` + `OffsetIndex`.
fn build_pure_rust_indexed_parquet(n_pages: usize, rows_per_page: usize) -> Vec<u8> {
    let mut file = Vec::new();
    file.extend_from_slice(b"PAR1");
    let total_rows = (n_pages * rows_per_page) as i64;

    struct ColBuild {
        data_offset: i64,
        total_bytes: i64,
        locs: Vec<(i64, i32, i64)>,
        mins: Vec<Vec<u8>>,
        maxs: Vec<Vec<u8>>,
        ci_offset: i64,
        ci_len: i32,
        oi_offset: i64,
        oi_len: i32,
        rg_min: Vec<u8>,
        rg_max: Vec<u8>,
    }

    let mut cols = Vec::new();
    for col_id in 0..2 {
        let data_offset = file.len() as i64;
        let (mut locs, mut mins, mut maxs) = (Vec::new(), Vec::new(), Vec::new());
        let (mut rg_min, mut rg_max) = (i64::MAX, i64::MIN);
        for p in 0..n_pages {
            let first_row = (p * rows_per_page) as i64;
            let mut payload = Vec::with_capacity(rows_per_page * 8);
            let (mut pmin, mut pmax) = (i64::MAX, i64::MIN);
            for r in 0..rows_per_page {
                let row = first_row + r as i64;
                let v = if col_id == 0 {
                    row * 10
                } else {
                    (row * 7) % 1000
                };
                pmin = pmin.min(v);
                pmax = pmax.max(v);
                payload.extend_from_slice(&v.to_le_bytes());
            }
            rg_min = rg_min.min(pmin);
            rg_max = rg_max.max(pmax);

            let page_offset = file.len() as i64;
            let mut ph = MinimalThriftWriter::new();
            let mut last = 0i16;
            ph.field_i32(&mut last, 1, 0); // DATA_PAGE
            ph.field_i32(&mut last, 2, payload.len() as i32);
            ph.field_i32(&mut last, 3, payload.len() as i32);
            ph.field(&mut last, 5, 12);
            {
                let mut dl = 0i16;
                ph.field_i32(&mut dl, 1, rows_per_page as i32);
                ph.field_i32(&mut dl, 2, 0); // PLAIN
                ph.field_i32(&mut dl, 3, 3); // RLE
                ph.field_i32(&mut dl, 4, 3); // RLE
                ph.stop();
            }
            ph.stop();
            let page_bytes = (ph.0.len() + payload.len()) as i32;
            file.extend_from_slice(&ph.0);
            file.extend_from_slice(&payload);
            locs.push((page_offset, page_bytes, first_row));
            mins.push(pmin.to_le_bytes().to_vec());
            maxs.push(pmax.to_le_bytes().to_vec());
        }
        let total_bytes = file.len() as i64 - data_offset;
        cols.push(ColBuild {
            data_offset,
            total_bytes,
            locs,
            mins,
            maxs,
            ci_offset: 0,
            ci_len: 0,
            oi_offset: 0,
            oi_len: 0,
            rg_min: rg_min.to_le_bytes().to_vec(),
            rg_max: rg_max.to_le_bytes().to_vec(),
        });
    }

    for col in &mut cols {
        let mut ci = MinimalThriftWriter::new();
        let mut last = 0i16;
        ci.field(&mut last, 1, 9);
        ci.list_hdr(2, col.locs.len());
        for _ in 0..col.locs.len() {
            ci.0.push(2); // CT_BOOL_FALSE
        }
        ci.field(&mut last, 2, 9);
        ci.list_hdr(8, col.mins.len());
        for m in &col.mins {
            ci.uleb(m.len() as u64);
            ci.0.extend_from_slice(m);
        }
        ci.field(&mut last, 3, 9);
        ci.list_hdr(8, col.maxs.len());
        for m in &col.maxs {
            ci.uleb(m.len() as u64);
            ci.0.extend_from_slice(m);
        }
        ci.field_i32(&mut last, 4, 1);
        ci.field(&mut last, 5, 9);
        ci.list_hdr(6, col.locs.len());
        for _ in 0..col.locs.len() {
            ci.zigzag_i64(0);
        }
        ci.stop();
        col.ci_offset = file.len() as i64;
        col.ci_len = ci.0.len() as i32;
        file.extend_from_slice(&ci.0);

        let mut oi = MinimalThriftWriter::new();
        let mut ol = 0i16;
        oi.field(&mut ol, 1, 9);
        oi.list_hdr(12, col.locs.len());
        for &(off, sz, first_row) in &col.locs {
            let mut pl = 0i16;
            oi.field_i64(&mut pl, 1, off);
            oi.field_i32(&mut pl, 2, sz);
            oi.field_i64(&mut pl, 3, first_row);
            oi.stop();
        }
        oi.stop();
        col.oi_offset = file.len() as i64;
        col.oi_len = oi.0.len() as i32;
        file.extend_from_slice(&oi.0);
    }

    let mut fm = MinimalThriftWriter::new();
    let mut fl = 0i16;
    fm.field_i32(&mut fl, 1, 2);
    fm.field(&mut fl, 2, 9);
    fm.list_hdr(12, 3);
    {
        let mut sl = 0i16;
        fm.field_bytes(&mut sl, 4, b"schema");
        fm.field_i32(&mut sl, 5, 2);
        fm.stop();
    }
    for name in [b"ts".as_slice(), b"val".as_slice()] {
        let mut sl = 0i16;
        fm.field_i32(&mut sl, 1, 2); // INT64
        fm.field_i32(&mut sl, 3, 0); // REQUIRED
        fm.field_bytes(&mut sl, 4, name);
        fm.stop();
    }
    fm.field_i64(&mut fl, 3, total_rows);
    fm.field(&mut fl, 4, 9);
    fm.list_hdr(12, 1);
    {
        let mut rgl = 0i16;
        fm.field(&mut rgl, 1, 9);
        fm.list_hdr(12, 2);
        for (idx, col) in cols.iter().enumerate() {
            let cname = if idx == 0 {
                b"ts".as_slice()
            } else {
                b"val".as_slice()
            };
            let mut ccl = 0i16;
            fm.field_i64(&mut ccl, 2, col.data_offset);
            fm.field(&mut ccl, 3, 12);
            {
                let mut ml = 0i16;
                fm.field_i32(&mut ml, 1, 2);
                fm.field(&mut ml, 2, 9);
                fm.list_hdr(5, 1);
                fm.zigzag_i32(0);
                fm.field(&mut ml, 3, 9);
                fm.list_hdr(8, 1);
                fm.uleb(cname.len() as u64);
                fm.0.extend_from_slice(cname);
                fm.field_i32(&mut ml, 4, 0);
                fm.field_i64(&mut ml, 5, total_rows);
                fm.field_i64(&mut ml, 6, col.total_bytes);
                fm.field_i64(&mut ml, 7, col.total_bytes);
                fm.field_i64(&mut ml, 9, col.data_offset);
                fm.field(&mut ml, 12, 12);
                {
                    let mut stl = 0i16;
                    fm.field_i64(&mut stl, 3, 0);
                    fm.field_bytes(&mut stl, 5, &col.rg_max);
                    fm.field_bytes(&mut stl, 6, &col.rg_min);
                    fm.stop();
                }
                fm.stop();
            }
            fm.field_i64(&mut ccl, 4, col.oi_offset);
            fm.field_i32(&mut ccl, 5, col.oi_len);
            fm.field_i64(&mut ccl, 6, col.ci_offset);
            fm.field_i32(&mut ccl, 7, col.ci_len);
            fm.stop();
        }
        let total_rg_bytes: i64 = cols.iter().map(|c| c.total_bytes).sum();
        fm.field_i64(&mut rgl, 2, total_rg_bytes);
        fm.field_i64(&mut rgl, 3, total_rows);
        fm.stop();
    }
    fm.stop();

    let footer_len = fm.0.len() as u32;
    file.extend_from_slice(&fm.0);
    file.extend_from_slice(&footer_len.to_le_bytes());
    file.extend_from_slice(b"PAR1");
    file
}

#[test]
fn pure_rust_csv_read_at_filtered_ungrouped_agg_1t_vs_4t() {
    use stury::formats::csv::{CsvReadAtSource, sniff_csv_read_at};
    use stury::host::OwnedReadAt;

    let mut csv = String::from("id,grp,val\n");
    let mut want_cnt = 0i64;
    let mut want_sum = 0.0f64;
    let mut want_min = f64::INFINITY;
    let mut want_max = f64::NEG_INFINITY;
    for i in 0..8_000i64 {
        let grp = i % 7;
        let is_null = i % 11 == 0;
        let val = ((i * 37) % 1000) as f64 / 10.0 - 25.0;
        if is_null {
            csv.push_str(&format!("{i},{grp},\n"));
        } else {
            csv.push_str(&format!("{i},{grp},{val:.1}\n"));
        }
        if (2000..6500).contains(&i) && (!is_null || grp == 3) {
            want_cnt += 1;
            if !is_null {
                want_sum += val;
                want_min = want_min.min(val);
                want_max = want_max.max(val);
            }
        }
    }

    let mut arena = ExprArena::new();
    let (c0, c1, c2) = (
        arena.col(ColId(0)),
        arena.col(ColId(1)),
        arena.col(ColId(2)),
    );
    let l2k = arena.lit_expr(ScalarValue::Int64(2000));
    let l6500 = arena.lit_expr(ScalarValue::Int64(6500));
    let l3 = arena.lit_expr(ScalarValue::Int64(3));
    let ge2k = arena.binary(BinaryOp::Ge, c0, l2k);
    let lt6500 = arena.binary(BinaryOp::Lt, c0, l6500);
    let id_range = arena.binary(BinaryOp::And, ge2k, lt6500);
    let not_null = arena.unary(UnaryOp::IsNotNull, c2);
    let eq3 = arena.binary(BinaryOp::Eq, c1, l3);
    let or_rhs = arena.binary(BinaryOp::Or, not_null, eq3);
    let filter = arena.binary(BinaryOp::And, id_range, or_rhs);
    let (pushed, residual) = arena.extract_scan_predicates_arena(filter, None, EvalDialect::Sql3vl);
    assert_eq!(pushed.len(), 2);
    assert!(residual.is_some());

    let agg = AggregateSpec {
        group_by: Vec::new(),
        aggs: vec![
            AggOp::CountStar,
            AggOp::Sum(2),
            AggOp::Min(2),
            AggOp::Max(2),
        ],
        grouping_sets: Vec::new(),
    };
    let mut pipe = PipelineGraph::new().with_sink(Sink::HashAggregate(agg));
    if let Some(f) = residual {
        pipe = pipe.with_filter_arena(Arc::new(arena), f);
    }

    let raw = csv.into_bytes();
    let opts = CsvOptions {
        chunk_size: 8192,
        ..CsvOptions::default()
    };
    let clock = MonotonicClock::new();
    let pool4 = ThreadPoolExecutor::new(4);

    let run = |exec: &dyn Executor| {
        let reader: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::from_vec(raw.clone()));
        let schema = sniff_csv_read_at(reader.as_ref(), &opts).unwrap();
        let src = CsvReadAtSource::new(
            reader,
            schema,
            opts.clone(),
            None,
            pushed.clone(),
            exec,
            &NeverCancel,
        )
        .unwrap();
        let (out, _) = pipe.execute(&src, exec, &NeverCancel, &clock).unwrap();
        collect_rows(&out)
    };

    let r1 = run(&InlineExecutor);
    let r4 = run(&pool4);
    assert_eq!(r1.len(), 1);
    assert_eq!(r4.len(), 1);
    assert_eq!(r1[0][0], ScalarValue::Int64(want_cnt));
    assert_eq!(r4[0][0], ScalarValue::Int64(want_cnt));
    let (ScalarValue::Float64(s1), ScalarValue::Float64(s4)) = (&r1[0][1], &r4[0][1]) else {
        panic!("expected Float64 sum");
    };
    assert_f64_close(*s1, want_sum, "csv_read_at 1t sum");
    assert_f64_close(*s4, want_sum, "csv_read_at 4t sum");
    assert_eq!(r1[0][2], ScalarValue::Float64(want_min));
    assert_eq!(r4[0][2], ScalarValue::Float64(want_min));
    assert_eq!(r1[0][3], ScalarValue::Float64(want_max));
    assert_eq!(r4[0][3], ScalarValue::Float64(want_max));
}

#[test]
fn pure_rust_batch_slice_group_by_low_and_high_card_1t_vs_4t() {
    use stury::engine::BatchSliceSource;
    use stury::model::columnar::{
        BufferBacking, ColumnData, LogicalType, StringView, ValidityBitmap, VectorBatch,
    };

    // 52,000 rows spanning 26,000 distinct Int64 and StringView keys (inline + out-of-line)
    // triggering adaptive radix-partitioned aggregation, plus a low-card nullable group key.
    let schema = vec![
        LogicalType::Int64,
        LogicalType::Int64,
        LogicalType::Utf8,
        LogicalType::Int64,
    ];
    let mut batches = Vec::new();
    let total_rows = 52_000usize;
    let batch_sz = 2048usize;
    for base in (0..total_rows).step_by(batch_sz) {
        let len = (total_rows - base).min(batch_sz);
        let mut b = VectorBatch::new_with_schema(&schema, len);
        let mut arena = Vec::new();
        let mut low_bm = ValidityBitmap::all_valid(len);
        for local in 0..len {
            let i = (base + local) as i64;
            let low_k = i % 5;
            if let ColumnData::FlatI64(v) = &mut b.columns[0].data {
                if i % 13 == 0 {
                    low_bm.set_null(local);
                    v.push(0);
                } else {
                    v.push(low_k);
                }
            }
            let hi_k = i % 26_000;
            if let ColumnData::FlatI64(v) = &mut b.columns[1].data {
                v.push(hi_k);
            }
            let s = if hi_k % 2 == 0 {
                format!("k{hi_k}") // inline <= 12 B
            } else {
                format!("long_group_key_{hi_k:06}") // out-of-line > 12 B
            };
            if let ColumnData::StringView { views: v, .. } = &mut b.columns[2].data {
                let bytes = s.as_bytes();
                if let Some(inl) = StringView::try_new_inline(bytes) {
                    v.push(inl);
                } else {
                    let off = arena.len() as u32;
                    arena.extend_from_slice(bytes);
                    v.push(StringView::new_outline(bytes, 0, off));
                }
            }
            if let ColumnData::FlatI64(v) = &mut b.columns[3].data {
                v.push((i % 100) + 1);
            }
        }
        b.columns[0].set_arrow_validity(Some(low_bm));
        if !arena.is_empty()
            && let ColumnData::StringView { buffers, .. } = &mut b.columns[2].data
        {
            let _ = buffers.push(BufferBacking::from_vec(arena));
        }
        b.raw_len = len;
        b.batch_seq = batches.len() as u64;
        batches.push(b);
    }

    let pool4 = ThreadPoolExecutor::new(4);
    let clock = MonotonicClock::new();

    for (label, group_by, expected_groups) in [
        ("low_card_nullable", vec![0], 6usize),
        ("high_card_i64", vec![1], 26_000usize),
        ("high_card_str", vec![2], 26_000usize),
    ] {
        let pipe = PipelineGraph::new().with_sink(Sink::HashAggregate(AggregateSpec {
            group_by,
            aggs: vec![AggOp::CountStar, AggOp::Sum(3)],
            grouping_sets: Vec::new(),
        }));
        let src1 = BatchSliceSource::new(schema.clone(), &batches);
        let (o1, _) = pipe
            .execute(&src1, &InlineExecutor, &NeverCancel, &clock)
            .unwrap();
        let src4 = BatchSliceSource::new(schema.clone(), &batches);
        let (o4, _) = pipe.execute(&src4, &pool4, &NeverCancel, &clock).unwrap();

        let mut r1 = collect_rows(&o1);
        let mut r4 = collect_rows(&o4);
        assert_eq!(r1.len(), expected_groups, "{label} 1t group count");
        assert_eq!(r4.len(), expected_groups, "{label} 4t group count");
        r1.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));
        r4.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));
        assert_eq!(r1, r4, "{label} 1t vs 4t parity");
    }
}

#[test]
fn pure_rust_batch_slice_windows_rows_range_and_single_partition_parallel() {
    use stury::engine::BatchSliceSource;
    use stury::model::columnar::{ColumnData, LogicalType, VectorBatch};

    let pool4 = ThreadPoolExecutor::new(4);
    let clock = MonotonicClock::new();

    // 1. Multi-partition ROWS + RANGE parity (1t vs 4t).
    let schema = vec![LogicalType::Int64, LogicalType::Int64, LogicalType::Float64];
    let mut batch = VectorBatch::new_with_schema(&schema, 200);
    for i in 0..200i64 {
        if let ColumnData::FlatI64(v) = &mut batch.columns[0].data {
            v.push(i % 4);
        }
        if let ColumnData::FlatI64(v) = &mut batch.columns[1].data {
            v.push((i / 4) * 2);
        }
        if let ColumnData::FlatF64(v) = &mut batch.columns[2].data {
            v.push((i % 17) as f64 + 0.5);
        }
    }
    batch.raw_len = 200;

    for frame in [
        WindowFrame {
            kind: FrameKind::Rows,
            start: FrameBound::Preceding(5),
            end: FrameBound::CurrentRow,
            exclude: stury::ir::FrameExclude::NoOthers,
        },
        WindowFrame {
            kind: FrameKind::Range,
            start: FrameBound::Preceding(6),
            end: FrameBound::CurrentRow,
            exclude: stury::ir::FrameExclude::NoOthers,
        },
    ] {
        let spec = WindowSpec::new(
            vec![0],
            vec![SortKey::asc(1)],
            frame,
            vec![
                WindowOp::RowNumber,
                WindowOp::Rank,
                WindowOp::Sum(2),
                WindowOp::Min(2),
                WindowOp::Max(2),
            ],
        );
        let pipe = PipelineGraph::new().with_sink(Sink::Window(spec));
        let s1 = BatchSliceSource::new(schema.clone(), std::slice::from_ref(&batch));
        let (o1, _) = pipe
            .execute(&s1, &InlineExecutor, &NeverCancel, &clock)
            .unwrap();
        let s4 = BatchSliceSource::new(schema.clone(), std::slice::from_ref(&batch));
        let (o4, _) = pipe.execute(&s4, &pool4, &NeverCancel, &clock).unwrap();
        let mut r1 = collect_rows(&o1);
        let mut r4 = collect_rows(&o4);
        r1.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));
        r4.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));
        assert_eq!(r1, r4);
    }

    // 2. Single-partition parallel (>= 16,384 rows) vs serial exact parity.
    let n = 20_000usize;
    let sp_schema = vec![LogicalType::Int64, LogicalType::Float64];
    let mut sp = VectorBatch::new_with_schema(&sp_schema, n);
    if let ColumnData::FlatI64(v) = &mut sp.columns[0].data {
        v.extend(0..n as i64);
    }
    if let ColumnData::FlatF64(v) = &mut sp.columns[1].data {
        v.extend((0..n).map(|i| ((i * 19) % 100) as f64 / 4.0));
    }
    sp.raw_len = n;

    let sp_spec = WindowSpec::new(
        Vec::new(),
        vec![SortKey::asc(0)],
        WindowFrame {
            kind: FrameKind::Rows,
            start: FrameBound::Preceding(10),
            end: FrameBound::CurrentRow,
            exclude: stury::ir::FrameExclude::NoOthers,
        },
        vec![WindowOp::RowNumber, WindowOp::Sum(1), WindowOp::Max(1)],
    );
    let sp_pipe = PipelineGraph::new().with_sink(Sink::Window(sp_spec));
    let sp1 = BatchSliceSource::new(sp_schema.clone(), std::slice::from_ref(&sp));
    let (b1, _) = sp_pipe
        .execute(&sp1, &InlineExecutor, &NeverCancel, &clock)
        .unwrap();
    let sp4 = BatchSliceSource::new(sp_schema, std::slice::from_ref(&sp));
    let (b4, _) = sp_pipe.execute(&sp4, &pool4, &NeverCancel, &clock).unwrap();
    let r1 = collect_rows(&b1);
    let r4 = collect_rows(&b4);
    assert_eq!(r1.len(), n);
    assert_eq!(r1, r4);
}

#[test]
fn pure_rust_parquet_page_index_topk_and_shared_budget_pool() {
    use stury::engine::{BudgetPool, EngineError};
    use stury::host::OwnedReadAt;
    use stury::model::columnar::BudgetAccount;

    // 1. 100 sorted pages * 1,000 rows = 100,000 rows; pushdown BETWEEN prunes 97% of pages and
    //    TopK returns exact top 25 rows ordered by `val DESC, ts DESC`.
    let bytes = build_pure_rust_indexed_parquet(100, 1000);
    let lo_ts = 57_500 * 10i64;
    let hi_ts = 59_250 * 10i64;
    let mut arena = ExprArena::new();
    let c0 = arena.col(ColId(0));
    let lo = arena.lit_expr(ScalarValue::Int64(lo_ts));
    let hi = arena.lit_expr(ScalarValue::Int64(hi_ts));
    let filter = arena.between(c0, lo, hi, true, true);
    let (pushed, residual) = arena.extract_scan_predicates_arena(filter, None, EvalDialect::Sql3vl);
    assert_eq!(pushed.len(), 1);
    assert!(residual.is_none());

    let budget = Arc::new(BudgetPool::new(64 * 1024 * 1024, None));
    let reader: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::from_vec(bytes.clone()));
    let pq = ParquetSource::new(
        reader,
        None,
        pushed,
        Some(Arc::clone(&budget) as Arc<dyn BudgetAccount>),
    )
    .unwrap();
    assert_eq!(pq.stats().pages_total, 100);
    assert_eq!(pq.stats().pages_pruned, 97);

    let keys = vec![SortKey::desc(1), SortKey::desc(0)];
    let pipe = PipelineGraph::new().with_sink(Sink::TopK {
        keys: keys.clone(),
        limit: 25,
    });
    let pool4 = ThreadPoolExecutor::new(4);
    let clock = MonotonicClock::new();
    let (top_batches, _) = pipe
        .execute(&ParquetMorselSource::new(pq), &pool4, &NeverCancel, &clock)
        .unwrap();
    let top_rows = collect_rows(&top_batches);
    assert_eq!(top_rows.len(), 25);

    let mut expected: Vec<(i64, i64)> = (57_500i64..=59_250i64)
        .map(|r| (r * 10, (r * 7) % 1000))
        .collect();
    expected.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.cmp(&a.0)));
    expected.truncate(25);
    let want_rows: Vec<Vec<ScalarValue>> = expected
        .into_iter()
        .map(|(ts, val)| vec![ScalarValue::Int64(ts), ScalarValue::Int64(val)])
        .collect();
    assert_eq!(top_rows, want_rows);
    assert_eq!(budget.used(), 0);

    // 2. Verify `Sink::Sort` respects `EngineConfig::memory_limit` via shared `BudgetPool`.
    let reader2: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::from_vec(bytes));
    let pq2 = ParquetSource::new(reader2, None, Vec::new(), None).unwrap();
    let tight_pipe = PipelineGraph::with_config(EngineConfig {
        memory_limit: 1024, // far below 100k rows (~2 MB)
        ..EngineConfig::default()
    })
    .with_sink(Sink::Sort(keys));
    let err = tight_pipe
        .execute(
            &ParquetMorselSource::new(pq2),
            &InlineExecutor,
            &NeverCancel,
            &clock,
        )
        .unwrap_err();
    assert_eq!(err, EngineError::OutOfMemory);
}

#[test]
#[allow(clippy::manual_is_multiple_of)]
fn high_card_string_view_radix_hash_agg_widths_and_spill_parity() {
    use stury::engine::{BatchSliceSource, BudgetPool};
    use stury::host::SpillIo;
    use stury::model::columnar::{
        BufferBacking, ColumnData, LogicalType, StringView, ValidityBitmap, VectorBatch,
    };

    // Exercise inline (<=12 B), short outline (13..=16 B), medium outline (17..=32 B),
    // long outline (>32 B), multi-buffer StringView, NULLs, multi-chunk radix buckets,
    // retained hashes, and tight-budget spill parity (1t vs 4t vs spilled 4t).
    let schema = vec![LogicalType::Utf8, LogicalType::Float64];
    let n_groups = 20_000usize;
    let total_rows = 180_000usize;
    let chunk_rows = 2_048usize;
    let mut batches = Vec::new();
    let mut row = 0usize;
    while row < total_rows {
        let len = (total_rows - row).min(chunk_rows);
        let mut b = VectorBatch::new_with_schema(&schema, len);
        let mut arena0 = Vec::new();
        let mut arena1 = Vec::new();
        let mut bm = ValidityBitmap::all_valid(len);
        let mut any_null = false;
        for j in 0..len {
            let idx = row + j;
            if idx % 9_973 == 0 {
                bm.set_null(j);
                any_null = true;
                if let ColumnData::StringView { views, .. } = &mut b.columns[0].data {
                    views.push(StringView::EMPTY);
                }
            } else {
                let g = idx % n_groups;
                let s = match g & 3 {
                    0 => format!("in_{g:05}"),
                    1 => format!("user_key_{g:06}"),
                    2 => format!("medium_outline_group_key_{g:06}"),
                    _ => format!("long_outline_group_key_exceeding_32_bytes_{g:06}"),
                };
                let bytes = s.as_bytes();
                let sv = if let Some(inl) = StringView::try_new_inline(bytes) {
                    inl
                } else if (batches.len() & 1) == 1 && (j & 1) == 1 {
                    let off = arena1.len() as u32;
                    arena1.extend_from_slice(bytes);
                    StringView::new_outline(bytes, 1, off)
                } else {
                    let off = arena0.len() as u32;
                    arena0.extend_from_slice(bytes);
                    StringView::new_outline(bytes, 0, off)
                };
                if let ColumnData::StringView { views, .. } = &mut b.columns[0].data {
                    views.push(sv);
                }
            }
            if let ColumnData::FlatF64(vals) = &mut b.columns[1].data {
                vals.push(((idx % 37) + 1) as f64);
            }
        }
        if any_null {
            b.columns[0].set_arrow_validity(Some(bm));
        }
        if let ColumnData::StringView { buffers, .. } = &mut b.columns[0].data {
            let _ = buffers.push(BufferBacking::from_vec(arena0));
            if !arena1.is_empty() {
                let _ = buffers.push(BufferBacking::from_vec(arena1));
            }
        }
        b.raw_len = len;
        b.batch_seq = batches.len() as u64;
        batches.push(b);
        row += len;
    }

    let spec = AggregateSpec {
        group_by: vec![0],
        aggs: vec![AggOp::CountStar, AggOp::Sum(1)],
        grouping_sets: Vec::new(),
    };
    let pool4 = ThreadPoolExecutor::new(4);
    let clock = MonotonicClock::new();

    let run = |cfg: EngineConfig, exec: &dyn stury::host::Executor| {
        let pipe = PipelineGraph::with_config(cfg).with_sink(Sink::HashAggregate(spec.clone()));
        let src = BatchSliceSource::new(schema.clone(), &batches);
        let (out, prof) = pipe.execute(&src, exec, &NeverCancel, &clock).unwrap();
        let mut rows = collect_rows(&out);
        rows.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));
        (rows, prof)
    };

    let (r1, _) = run(EngineConfig::default(), &InlineExecutor);
    let (r4, _) = run(EngineConfig::default(), &pool4);
    assert_eq!(r1.len(), n_groups + 1);
    assert_eq!(r1, r4, "4t in-memory parity");

    let spill_io: Arc<dyn SpillIo> = Arc::new(stury::host::MemSpillIo::new(64 * 1024 * 1024));
    let spill_cfg = EngineConfig {
        budget_pool: Some(Arc::new(BudgetPool::new(2 * 1024 * 1024, Some(spill_io)))),
        ..EngineConfig::default()
    };
    let (rs, prof) = run(spill_cfg, &pool4);
    let spilled: u64 = prof.ops.iter().map(|o| o.spilled_bytes).sum();
    assert!(spilled > 0, "expected tight budget spill");
    assert_eq!(r1, rs, "4t spilled parity");
}

#[test]
fn scaled_decimal_mul_div_mod_cast_utf8_tz_variant_and_jq2vl_div() {
    use stury::engine::{EngineError, eval_expr_arena};
    use stury::ir::{BinaryOp, ColId, EvalDialect, ExprArena, UnaryOp};
    use stury::model::columnar::{
        BufferBacking, BufferBackingList, ColumnData, ColumnVector, LogicalType, ScalarValue,
        StringView, TimeUnit, VariantColumn, VectorBatch, variant_enc,
    };

    // 1. Scaled Decimal32 / Decimal64 / Decimal128 Mul / Div / Mod + div-by-zero + overflow.
    let dec5_2 = LogicalType::Decimal {
        precision: 5,
        scale: 2,
    };
    let dec10_1 = LogicalType::Decimal {
        precision: 10,
        scale: 1,
    };
    let dec38_20 = LogicalType::Decimal {
        precision: 38,
        scale: 20,
    };
    let mk_batch = |columns: Vec<ColumnVector<'static>>, raw_len: usize| VectorBatch {
        columns,
        sel: None,
        raw_len,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let batch = mk_batch(
        vec![
            ColumnVector::new(dec5_2, ColumnData::FlatI32(vec![125, -550, 500])),
            ColumnVector::new(dec10_1, ColumnData::FlatI64(vec![25, 20, 0])),
            ColumnVector::new(dec38_20, ColumnData::FlatI128(vec![1, 1, 1])),
        ],
        3,
    );

    let mut a = ExprArena::new();
    let (c0, c1, c2, c3) = (
        a.col(ColId(0)),
        a.col(ColId(1)),
        a.col(ColId(2)),
        a.col(ColId(3)),
    );
    let e_mul01 = a.binary(BinaryOp::Mul, c0, c1);
    let e_mul22 = a.binary(BinaryOp::Mul, c2, c2);
    let e_div01 = a.binary(BinaryOp::Div, c0, c1);
    let e_mod01 = a.binary(BinaryOp::Mod, c0, c1);

    let mul = eval_expr_arena(&batch, &a, e_mul01, EvalDialect::Sql3vl).unwrap();
    assert_eq!(
        mul.slice_row_typed_scalar(0),
        ScalarValue::Decimal128 {
            value: 3125,
            precision: 15,
            scale: 3,
        }
    );
    assert_eq!(
        mul.slice_row_typed_scalar(1),
        ScalarValue::Decimal128 {
            value: -11_000,
            precision: 15,
            scale: 3,
        }
    );

    // Overflow when sum of scales > 38 (20 + 20 = 40).
    assert_eq!(
        eval_expr_arena(&batch, &a, e_mul22, EvalDialect::Sql3vl).unwrap_err(),
        EngineError::Overflow
    );

    // Div by zero in Sql3vl fails; SqSafeDiv yields NULL on row 2.
    assert_eq!(
        eval_expr_arena(&batch, &a, e_div01, EvalDialect::Sql3vl).unwrap_err(),
        EngineError::DivisionByZero
    );
    let sq_div = eval_expr_arena(&batch, &a, e_div01, EvalDialect::Sq).unwrap();
    assert_eq!(
        sq_div.slice_row_typed_scalar(0),
        ScalarValue::Decimal128 {
            value: 500_000,
            precision: 10,
            scale: 6,
        }
    );
    assert_eq!(
        sq_div.slice_row_typed_scalar(1),
        ScalarValue::Decimal128 {
            value: -2_750_000,
            precision: 10,
            scale: 6,
        }
    );
    assert_eq!(sq_div.slice_row_typed_scalar(2), ScalarValue::Null);

    // Mod aligns scales (Decimal(5,2) % Decimal(10,1) -> scale 2): -5.50 % 2.0 = -1.50.
    let sq_mod = eval_expr_arena(&batch, &a, e_mod01, EvalDialect::Sq).unwrap();
    assert_eq!(
        sq_mod.slice_row_typed_scalar(1),
        ScalarValue::Decimal128 {
            value: -150,
            precision: 11,
            scale: 2,
        }
    );
    assert_eq!(sq_mod.slice_row_typed_scalar(2), ScalarValue::Null);

    // 2. CAST(Binary AS VARCHAR) rejects invalid UTF-8; preserves TZ on Timestamp64; Variant CAST & unary neg.
    let mut bin_arena = Vec::new();
    let ok_b = b"valid_utf8";
    let bad_b: &[u8] = &[0xff, 0xfe, 0x80];
    let ok_sv = StringView::try_new_inline(ok_b).unwrap();
    let bad_sv = StringView::try_new_inline(bad_b).unwrap();
    let bin_col = ColumnVector::new(
        LogicalType::Binary,
        ColumnData::StringView {
            views: vec![ok_sv, bad_sv],
            buffers: BufferBackingList::Empty,
        },
    );
    let ts_utc_col = ColumnVector::new(
        LogicalType::Timestamp64 {
            unit: TimeUnit::Second,
            tz_id: 1,
        },
        ColumnData::FlatI64(vec![1_704_067_200, 0]),
    );
    let mut vc = VariantColumn::with_capacity(2);
    let mut raw = Vec::new();
    for val in [ScalarValue::Int64(5), ScalarValue::Null] {
        raw.clear();
        variant_enc::encode_scalar(&mut raw, &val);
        vc.metadata.push_row_meta(
            vc.values.len(),
            &stury::model::columnar::VARIANT_EMPTY_METADATA,
        );
        let off = bin_arena.len() as u32;
        bin_arena.extend_from_slice(&raw);
        let sv = StringView::try_new_inline(&raw)
            .unwrap_or_else(|| StringView::new_outline(&raw, 0, off));
        vc.values.push(sv);
    }
    vc.buffers = BufferBackingList::One(BufferBacking::from_vec(bin_arena));
    let var_col = ColumnVector::new(LogicalType::Variant, ColumnData::Variant(Box::new(vc)));

    let mut vc2 = VariantColumn::with_capacity(2);
    raw.clear();
    variant_enc::encode_i64(&mut raw, 2);
    for idx in 0..2 {
        vc2.metadata
            .push_row_meta(idx, &stury::model::columnar::VARIANT_EMPTY_METADATA);
        vc2.values.push(StringView::try_new_inline(&raw).unwrap());
    }
    let var_two = ColumnVector::new(LogicalType::Variant, ColumnData::Variant(Box::new(vc2)));

    let cast_batch = mk_batch(vec![bin_col, ts_utc_col, var_col, var_two], 2);

    // Invalid UTF-8 Binary -> Utf8 errors in strict CAST, yields NULL in TRY_CAST.
    let cast_c0_str = a.cast(c0, LogicalType::Utf8);
    let try_cast_c0_str = a.try_cast(c0, LogicalType::Utf8);
    let cast_c1_str = a.cast(c1, LogicalType::Utf8);
    let cast_c2_i64 = a.cast(c2, LogicalType::Int64);
    let cast_c2_f64 = a.cast(c2, LogicalType::Float64);
    let cast_c2_bool = a.cast(c2, LogicalType::Bool);
    let cast_c2_str = a.cast(c2, LogicalType::Utf8);
    let neg_c2 = a.unary(UnaryOp::Neg, c2);
    let cast_c0_i64 = a.cast(c0, LogicalType::Int64);
    let div_c2_c3 = a.binary(BinaryOp::Div, c2, c3);
    let cast_c0_f64 = a.cast(c0, LogicalType::Float64);

    assert!(eval_expr_arena(&cast_batch, &a, cast_c0_str, EvalDialect::Sql3vl).is_err());
    let try_bin = eval_expr_arena(&cast_batch, &a, try_cast_c0_str, EvalDialect::Sql3vl).unwrap();
    assert_eq!(
        try_bin.slice_row_typed_scalar(0),
        ScalarValue::Utf8("valid_utf8".into())
    );
    assert_eq!(try_bin.slice_row_typed_scalar(1), ScalarValue::Null);

    // TZ preserved on CAST(Timestamp64 { tz_id: 1 } AS VARCHAR).
    let ts_str = eval_expr_arena(&cast_batch, &a, cast_c1_str, EvalDialect::Sql3vl).unwrap();
    assert_eq!(
        ts_str.slice_row_typed_scalar(0),
        ScalarValue::Utf8("2024-01-01 00:00:00Z".into())
    );

    // Variant CAST & unary negation preserve values and NULLs cleanly.
    let v_i64 = eval_expr_arena(&cast_batch, &a, cast_c2_i64, EvalDialect::Sql3vl).unwrap();
    assert_eq!(v_i64.slice_row_typed_scalar(0), ScalarValue::Int64(5));
    assert_eq!(v_i64.slice_row_typed_scalar(1), ScalarValue::Null);

    let v_f64 = eval_expr_arena(&cast_batch, &a, cast_c2_f64, EvalDialect::Sql3vl).unwrap();
    assert_eq!(v_f64.slice_row_typed_scalar(0), ScalarValue::Float64(5.0));

    let v_bool = eval_expr_arena(&cast_batch, &a, cast_c2_bool, EvalDialect::Sql3vl).unwrap();
    assert_eq!(v_bool.slice_row_typed_scalar(0), ScalarValue::Bool(true));

    let v_str = eval_expr_arena(&cast_batch, &a, cast_c2_str, EvalDialect::Sql3vl).unwrap();
    assert_eq!(
        v_str.slice_row_typed_scalar(0),
        ScalarValue::Utf8("5".into())
    );

    let v_neg = eval_expr_arena(&cast_batch, &a, neg_c2, EvalDialect::Sql3vl).unwrap();
    let v_neg_i64 = eval_expr_arena(
        &mk_batch(vec![v_neg], 2),
        &a,
        cast_c0_i64,
        EvalDialect::Sql3vl,
    )
    .unwrap();
    assert_eq!(v_neg_i64.slice_row_typed_scalar(0), ScalarValue::Int64(-5));
    assert_eq!(v_neg_i64.slice_row_typed_scalar(1), ScalarValue::Null);

    // 3. Variant Int / Int in Jq2vl produces floating-point 2.5 (5 / 2 = 2.5), while Sql3vl stays int 2.
    let jq_div = eval_expr_arena(&cast_batch, &a, div_c2_c3, EvalDialect::Jq2vl).unwrap();
    let jq_div_f64 = eval_expr_arena(
        &mk_batch(vec![jq_div], 2),
        &a,
        cast_c0_f64,
        EvalDialect::Sql3vl,
    )
    .unwrap();
    assert_eq!(
        jq_div_f64.slice_row_typed_scalar(0),
        ScalarValue::Float64(2.5)
    );

    // 4. Static PIVOT with ApproxCountDistinct & ApproxQuantile lowers to CASE + sketch aggs, not COUNT(*).
    {
        use stury::engine::BatchSliceSource;
        use stury::engine::opt::{OptimizerConfig, optimize_plan};
        use stury::ir::{PlanArena, PlanOp, ScanSourceId};

        let mut plan = PlanArena::new();
        let scan = plan.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Scan {
                source: ScanSourceId::Named("t".into()),
                projection: None,
                pushed_predicates: Vec::new(),
                limit: None,
            },
            vec![LogicalType::Utf8, LogicalType::Utf8, LogicalType::Int64],
            vec!["grp".into(), "cat".into(), "val".into()],
        );
        let pivot = plan.add_named_node(
            EvalDialect::Sql3vl,
            PlanOp::Pivot {
                input: scan,
                on_col: 1,
                in_values: vec![ScalarValue::Utf8("a".into()), ScalarValue::Utf8("b".into())],
                aggs: vec![
                    (AggOp::ApproxCountDistinct(2), "acd".into()),
                    (AggOp::ApproxQuantile { col: 2, q: 0.5 }, "aq".into()),
                ],
                group_by: vec![0],
                dynamic: false,
            },
            vec![
                LogicalType::Utf8,
                LogicalType::Int64,
                LogicalType::Float64,
                LogicalType::Int64,
                LogicalType::Float64,
            ],
            vec![
                "grp".into(),
                "a_acd".into(),
                "a_aq".into(),
                "b_acd".into(),
                "b_aq".into(),
            ],
        );
        plan.set_root(pivot);
        let plan = optimize_plan(plan, &OptimizerConfig::default())
            .unwrap()
            .plan;
        let root = plan.node(plan.root().unwrap()).unwrap();
        let PlanOp::HashAggregate {
            input: proj_id,
            spec,
        } = &root.op
        else {
            panic!(
                "expected static pivot lowered to HashAggregate, got {:?}",
                root.op
            );
        };
        assert!(matches!(spec.aggs[0], AggOp::ApproxCountDistinct(_)));
        assert!(matches!(spec.aggs[1], AggOp::ApproxQuantile { .. }));
        assert!(matches!(spec.aggs[2], AggOp::ApproxCountDistinct(_)));
        assert!(matches!(spec.aggs[3], AggOp::ApproxQuantile { .. }));
        let PlanOp::Project { exprs, .. } = &plan.node(*proj_id).unwrap().op else {
            panic!("expected Project beneath HashAggregate");
        };

        // Execute the lowered Project -> HashAggregate pipeline on 7 rows:
        // 'a' has 4 rows with only 2 distinct values (10, 10, 10, 20) — COUNT(*) would wrongly return 4!
        let schema = vec![LogicalType::Utf8, LogicalType::Utf8, LogicalType::Int64];
        let mut batch = VectorBatch::new_with_schema(&schema, 7);
        for (g, c, v) in [
            ("g1", "a", 10),
            ("g1", "a", 10),
            ("g1", "a", 10),
            ("g1", "a", 20),
            ("g1", "b", 100),
            ("g1", "b", 200),
            ("g1", "b", 300),
        ] {
            if let ColumnData::StringView { views, .. } = &mut batch.columns[0].data {
                views.push(StringView::try_new_inline(g.as_bytes()).unwrap());
            }
            if let ColumnData::StringView { views, .. } = &mut batch.columns[1].data {
                views.push(StringView::try_new_inline(c.as_bytes()).unwrap());
            }
            if let ColumnData::FlatI64(vals) = &mut batch.columns[2].data {
                vals.push(v);
            }
        }
        batch.raw_len = 7;

        let mut proj_cols = Vec::with_capacity(exprs.len());
        for &eid in exprs {
            proj_cols.push(
                stury::engine::eval_expr_arena(&batch, plan.exprs(), eid, EvalDialect::Sql3vl)
                    .unwrap(),
            );
        }
        let proj_schema: Vec<LogicalType> =
            proj_cols.iter().map(|c| c.logical_type.clone()).collect();
        let proj_batch = mk_batch(proj_cols, 7);
        let pipe = PipelineGraph::new().with_sink(Sink::HashAggregate(spec.clone()));
        let src = BatchSliceSource::new(proj_schema, core::slice::from_ref(&proj_batch));
        let (out_batches, _) = pipe
            .execute(&src, &InlineExecutor, &NeverCancel, &MonotonicClock::new())
            .unwrap();
        let rows: Vec<Vec<ScalarValue>> = out_batches
            .iter()
            .flat_map(|b| {
                (0..b.len()).map(|r| {
                    let p = b.sel.as_ref().map_or(r, |s| s[r] as usize);
                    b.columns
                        .iter()
                        .map(|c| c.slice_row_typed_scalar(p))
                        .collect()
                })
            })
            .collect();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0][0], ScalarValue::Utf8("g1".into()));
        assert_eq!(rows[0][1], ScalarValue::Int64(2));
        assert_eq!(rows[0][3], ScalarValue::Int64(3));
        assert!(
            matches!(rows[0][2], ScalarValue::Int64(10 | 20)),
            "expected Int64 quantile in 10..=20 for 'a', got {:?}",
            rows[0][2]
        );
        assert!(
            matches!(rows[0][4], ScalarValue::Int64(100..=300)),
            "expected Int64 quantile in 100..=300 for 'b', got {:?}",
            rows[0][4]
        );
    }
}

#[test]
fn cast_struct_and_list_to_variant_preserves_nested_fields_and_metadata() {
    use stury::engine::eval_expr_arena;
    use stury::ir::EvalDialect;
    use stury::model::columnar::{
        BufferBacking, BufferBackingList, ColumnData, ColumnVector, LogicalType, StringView,
        ValidityBitmap, VariantColumn, VariantRef, VariantSubtreeEncoder, VectorBatch, variant_enc,
    };

    let mk_batch = |columns: Vec<ColumnVector<'static>>, raw_len: usize| VectorBatch {
        columns,
        sel: None,
        raw_len,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };

    // 1. Struct column (row 0 valid with all fields, row 1 null struct, row 2 valid with null field).
    let id_col = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![10, 20, 30]));
    let mut name_bm = ValidityBitmap::all_valid(3);
    name_bm.set_null(2);
    let name_col = ColumnVector::with_validity(
        LogicalType::Utf8,
        ColumnData::StringView {
            views: vec![
                StringView::try_new_inline(b"alice").unwrap(),
                StringView::try_new_inline(b"bob").unwrap(),
                StringView::EMPTY,
            ],
            buffers: BufferBackingList::Empty,
        },
        Some(name_bm),
    );
    let mut struct_bm = ValidityBitmap::all_valid(3);
    struct_bm.set_null(1);
    let struct_ty = LogicalType::Struct(
        vec![
            ("id".into(), LogicalType::Int64),
            ("name".into(), LogicalType::Utf8),
        ]
        .into(),
    );
    let struct_col = ColumnVector::with_validity(
        struct_ty.clone(),
        ColumnData::Struct {
            fields: vec![("id".into(), id_col), ("name".into(), name_col)],
            len: 3,
        },
        Some(struct_bm),
    );

    // 2. List<Struct> column: row 0 = [{k: 1}, {k: 2}], row 1 = [], row 2 = [{k: 3}].
    let elem_struct = ColumnVector::new(
        LogicalType::Struct(vec![("k".into(), LogicalType::Int64)].into()),
        ColumnData::Struct {
            fields: vec![(
                "k".into(),
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1, 2, 3])),
            )],
            len: 3,
        },
    );
    let list_struct_col = ColumnVector::new(
        LogicalType::List(Box::new(elem_struct.logical_type.clone())),
        ColumnData::List {
            offsets: vec![0, 2, 2, 3],
            values: Box::new(elem_struct),
        },
    );

    // 3. List<Variant(Object)> column where each element has its own metadata dictionary.
    let mut elem_vc = VariantColumn::with_capacity(2);
    let mut arena = Vec::new();
    for (key, val) in [("alpha", 11i64), ("beta", 22i64)] {
        let mut enc = VariantSubtreeEncoder::new();
        assert!(enc.open_container(true));
        enc.push_key(key.as_bytes());
        enc.push_scalar_with(|o| variant_enc::encode_i64(o, val));
        enc.close_container();
        let (mut meta, mut raw) = (Vec::new(), Vec::new());
        assert!(enc.finish_into(&mut meta, &mut raw));
        elem_vc.metadata.push_row_meta(elem_vc.values.len(), &meta);
        let sv = StringView::try_new_inline(&raw).unwrap_or_else(|| {
            let off = arena.len() as u32;
            arena.extend_from_slice(&raw);
            StringView::new_outline(&raw, 0, off)
        });
        elem_vc.values.push(sv);
    }
    if !arena.is_empty() {
        elem_vc.buffers = BufferBackingList::One(BufferBacking::from_vec(arena));
    }
    let elem_var_col =
        ColumnVector::new(LogicalType::Variant, ColumnData::Variant(Box::new(elem_vc)));
    let list_var_col = ColumnVector::new(
        LogicalType::List(Box::new(LogicalType::Variant)),
        ColumnData::List {
            offsets: vec![0, 2, 2, 2],
            values: Box::new(elem_var_col),
        },
    );

    fn variant_at<'a>(col: &'a ColumnVector<'a>, row: usize) -> Option<VariantRef<'a>> {
        match &col.data {
            ColumnData::Variant(vc) => vc.value_ref(row),
            other => panic!("expected ColumnData::Variant, got {other:?}"),
        }
    }
    fn as_i64(v: Option<VariantRef<'_>>) -> Option<i64> {
        match v {
            Some(VariantRef::Int8(x)) => Some(i64::from(x)),
            Some(VariantRef::Int16(x)) => Some(i64::from(x)),
            Some(VariantRef::Int32(x)) => Some(i64::from(x)),
            Some(VariantRef::Int64(x)) => Some(x),
            _ => None,
        }
    }
    fn as_str<'a>(v: Option<VariantRef<'a>>) -> Option<&'a [u8]> {
        match v {
            Some(VariantRef::Str(b)) => Some(b),
            _ => None,
        }
    }

    let batch = mk_batch(vec![struct_col, list_struct_col, list_var_col], 3);
    let mut ea = ExprArena::new();
    let (c0, c1, c2) = (ea.col(ColId(0)), ea.col(ColId(1)), ea.col(ColId(2)));
    let e_struct = ea.cast(c0, LogicalType::Variant);
    let e_list_struct = ea.cast(c1, LogicalType::Variant);
    let e_list_var = ea.cast(c2, LogicalType::Variant);

    // CAST(Struct AS VARIANT) preserves fields and nulls (never turns Struct into VariantRef::Null).
    let cast_struct = eval_expr_arena(&batch, &ea, e_struct, EvalDialect::Sql3vl).unwrap();
    assert!(cast_struct.is_valid(0));
    let Some(VariantRef::Object(obj0)) = variant_at(&cast_struct, 0) else {
        panic!(
            "expected VariantRef::Object at row 0, got {:?}",
            variant_at(&cast_struct, 0)
        );
    };
    assert_eq!(as_i64(obj0.get(b"id")), Some(10));
    assert_eq!(as_str(obj0.get(b"name")), Some(b"alice".as_slice()));
    assert!(!cast_struct.is_valid(1));
    assert!(cast_struct.is_valid(2));
    let Some(VariantRef::Object(obj2)) = variant_at(&cast_struct, 2) else {
        panic!(
            "expected VariantRef::Object at row 2, got {:?}",
            variant_at(&cast_struct, 2)
        );
    };
    assert_eq!(as_i64(obj2.get(b"id")), Some(30));
    assert!(matches!(obj2.get(b"name"), Some(VariantRef::Null)));

    // CAST(List<Struct> AS VARIANT) preserves array elements and nested object keys.
    let cast_list_struct =
        eval_expr_arena(&batch, &ea, e_list_struct, EvalDialect::Sql3vl).unwrap();
    let Some(VariantRef::Array(arr0)) = variant_at(&cast_list_struct, 0) else {
        panic!("expected VariantRef::Array at row 0");
    };
    assert_eq!(arr0.len(), 2);
    let Some(VariantRef::Object(e0)) = arr0.get(0) else {
        panic!("expected VariantRef::Object for elem 0");
    };
    let Some(VariantRef::Object(e1)) = arr0.get(1) else {
        panic!("expected VariantRef::Object for elem 1");
    };
    assert_eq!(as_i64(e0.get(b"k")), Some(1));
    assert_eq!(as_i64(e1.get(b"k")), Some(2));

    // CAST(List<Variant(Object)> AS VARIANT) re-interns per-element object metadata properly.
    let cast_list_var = eval_expr_arena(&batch, &ea, e_list_var, EvalDialect::Sql3vl).unwrap();
    let Some(VariantRef::Array(varr0)) = variant_at(&cast_list_var, 0) else {
        panic!("expected VariantRef::Array for List<Variant(Object)>");
    };
    assert_eq!(varr0.len(), 2);
    let Some(VariantRef::Object(vo0)) = varr0.get(0) else {
        panic!("expected VariantRef::Object for varr0[0]");
    };
    let Some(VariantRef::Object(vo1)) = varr0.get(1) else {
        panic!("expected VariantRef::Object for varr0[1]");
    };
    assert_eq!(as_i64(vo0.get(b"alpha")), Some(11));
    assert_eq!(as_i64(vo1.get(b"beta")), Some(22));

    // CAST(Constant(Struct) AS VARIANT) also preserves object keys and values.
    let const_struct = ScalarValue::Struct(vec![
        ("x".into(), ScalarValue::Int64(99)),
        ("y".into(), ScalarValue::Utf8("ok".into())),
    ]);
    let lc = ea.lit_expr(const_struct);
    let e_const = ea.cast(lc, LogicalType::Variant);
    let cast_const = eval_expr_arena(&batch, &ea, e_const, EvalDialect::Sql3vl).unwrap();
    let Some(VariantRef::Object(cobj)) = variant_at(&cast_const, 0) else {
        panic!("expected VariantRef::Object for constant struct cast");
    };
    assert_eq!(as_i64(cobj.get(b"x")), Some(99));
    assert_eq!(as_str(cobj.get(b"y")), Some(b"ok".as_slice()));
}

#[test]
fn unary_neg_constant_variant_null_yields_null() {
    use stury::engine::eval_expr_arena;
    use stury::ir::EvalDialect;
    use stury::model::columnar::{
        ColumnData, ColumnVector, LogicalType, VARIANT_EMPTY_METADATA, VectorBatch,
    };

    let batch = VectorBatch {
        columns: vec![ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(vec![1, 2, 3]),
        )],
        sel: None,
        raw_len: 3,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let framed_null = ScalarValue::variant(&VARIANT_EMPTY_METADATA, &[0x00]);
    let mut a = ExprArena::new();
    let c0 = a.col(ColId(0));
    let ln = a.lit_expr(framed_null);
    let neg_expr = a.unary(UnaryOp::Neg, ln);
    let is_null_expr = a.unary(UnaryOp::IsNull, ln);
    let is_not_null_expr = a.unary(UnaryOp::IsNotNull, ln);
    let add_expr = a.binary(BinaryOp::Add, ln, c0);

    for dialect in [EvalDialect::Sql3vl, EvalDialect::Jq2vl, EvalDialect::Sq] {
        let neg = eval_expr_arena(&batch, &a, neg_expr, dialect)
            .unwrap_or_else(|e| panic!("-variant(NULL) must not fail under {dialect:?}: {e:?}"));
        assert_eq!(neg.logical_type, LogicalType::Variant);
        for r in 0..3 {
            assert!(!neg.is_valid(r), "row {r} must be NULL under {dialect:?}");
            assert_eq!(neg.slice_row_typed_scalar(r), ScalarValue::Null);
        }

        let isn = eval_expr_arena(&batch, &a, is_null_expr, dialect).unwrap();
        let isnn = eval_expr_arena(&batch, &a, is_not_null_expr, dialect).unwrap();
        for r in 0..3 {
            assert_eq!(isn.slice_row_typed_scalar(r), ScalarValue::Bool(true));
            assert_eq!(isnn.slice_row_typed_scalar(r), ScalarValue::Bool(false));
        }
    }

    // Binary arithmetic with constant Variant NULL yields NULL in Sql3vl (not TypeMismatch).
    let added = eval_expr_arena(&batch, &a, add_expr, EvalDialect::Sql3vl).unwrap();
    for r in 0..3 {
        assert!(!added.is_valid(r));
        assert_eq!(added.slice_row_typed_scalar(r), ScalarValue::Null);
    }
}

#[test]
fn parallel_write_sink_and_streaming_collect_order_parity() {
    use stury::engine::{BatchSink, PipelineGraph, Sink, WriterBatchSink};
    use stury::formats::csv::write::CsvBatchWriter;
    use stury::formats::parquet::write::{ParquetBatchWriter, ParquetWriteOptions};
    use stury::formats::parquet::{CompressionCodec, read_parquet_batches};
    use stury::host::{ByteWrite, IoError, OwnedReadAt};
    use stury::model::columnar::LogicalType;
    use stury::model::format::FormatId;
    use stury::model::write::WriteOptions;

    #[derive(Clone, Default)]
    struct SharedBuf(Arc<std::sync::Mutex<Vec<u8>>>);
    impl ByteWrite for SharedBuf {
        fn write(&mut self, buf: &[u8]) -> Result<usize, IoError> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn write_all(&mut self, buf: &[u8]) -> Result<(), IoError> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(())
        }
        fn flush(&mut self) -> Result<(), IoError> {
            Ok(())
        }
    }

    // Build a multi-morsel CSV (~600 KiB, 12,000 rows) so 4 workers process morsels concurrently.
    let mut csv = String::from("id,cat,tag,val\n");
    for i in 0..12_000i64 {
        let tag = ["alpha", "beta", "gamma", "delta", "epsilon"][(i % 5) as usize];
        use std::fmt::Write as _;
        let _ = writeln!(csv, "{i},{},{tag},{:.2}", i % 17, (i as f64) * 0.25);
    }
    let csv_bytes = csv.into_bytes();
    let csv_schema = sniff_csv(&csv_bytes, &CsvOptions::default()).unwrap();
    let col_names: Vec<String> = csv_schema.columns.iter().map(|c| c.name.clone()).collect();
    let schema: Vec<LogicalType> = csv_schema
        .columns
        .iter()
        .map(|c| c.logical_type.clone())
        .collect();
    let clock = MonotonicClock::new();
    let pool4 = ThreadPoolExecutor::new(4);

    // 1. ParallelWriteSink with ParquetBatchWriter (chunk-builder path): 1t vs 4t exact row order!
    let mut pq_1t = Vec::new();
    let mut pq_4t = Vec::new();
    for (is_4t, dst) in [(false, &mut pq_1t), (true, &mut pq_4t)] {
        let exec: &dyn Executor = if is_4t { &pool4 } else { &InlineExecutor };
        let src = CsvSource::new(
            &csv_bytes,
            csv_schema.clone(),
            CsvOptions::default(),
            None,
            Vec::new(),
            exec,
            &NeverCancel,
        )
        .unwrap();
        let buf = SharedBuf::default();
        let writer = ParquetBatchWriter::with_options(ParquetWriteOptions {
            row_group_rows: 2_000,
            page_rows: 1_000,
            compression: CompressionCodec::Snappy,
            ..ParquetWriteOptions::default()
        })
        .unwrap();
        let sink = WriterBatchSink::new(writer, buf.clone(), col_names.clone(), schema.clone())
            .into_parallel_sink();
        let pipe = PipelineGraph::new().with_sink(Sink::Custom(sink));
        let _ = pipe.execute(&src, exec, &NeverCancel, &clock).unwrap();
        *dst = buf.0.lock().unwrap().clone();
    }

    for (label, bytes) in [("1t", &pq_1t), ("4t", &pq_4t)] {
        let reader: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::new(bytes.clone().into()));
        let batches =
            read_parquet_batches(reader, None, Vec::new(), &InlineExecutor, &NeverCancel).unwrap();
        let rows = collect_rows(&batches);
        assert_eq!(rows.len(), 12_000, "parquet {label} row count");
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(
                row[0],
                ScalarValue::Int64(i as i64),
                "parquet {label} order row {i}"
            );
            assert_eq!(row[1], ScalarValue::Int64((i % 17) as i64));
        }
    }

    // 2. Streaming Sink::Collect via execute_dag_into_sink (4t) into WriterBatchSink preserves order.
    let src_collect = CsvSource::new(
        &csv_bytes,
        csv_schema.clone(),
        CsvOptions::default(),
        None,
        Vec::new(),
        &pool4,
        &NeverCancel,
    )
    .unwrap();
    let collect_buf = SharedBuf::default();
    let mut collect_sink = WriterBatchSink::new(
        ParquetBatchWriter::with_options(ParquetWriteOptions {
            row_group_rows: 3_000,
            page_rows: 1_000,
            compression: CompressionCodec::Snappy,
            ..ParquetWriteOptions::default()
        })
        .unwrap(),
        collect_buf.clone(),
        col_names.clone(),
        schema.clone(),
    );
    PipelineGraph::new()
        .with_sink(Sink::Collect)
        .execute_dag_into_sink(
            &[&src_collect],
            &pool4,
            &NeverCancel,
            &clock,
            &mut collect_sink,
        )
        .unwrap();
    collect_sink.finish().unwrap();
    assert_eq!(collect_sink.rows_written(), 12_000);
    let reader: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::new(
        collect_buf.0.lock().unwrap().clone().into(),
    ));
    let rows = collect_rows(
        &read_parquet_batches(reader, None, Vec::new(), &InlineExecutor, &NeverCancel).unwrap(),
    );
    assert_eq!(rows.len(), 12_000);
    for (i, row) in rows.iter().enumerate() {
        assert_eq!(
            row[0],
            ScalarValue::Int64(i as i64),
            "stream collect row {i}"
        );
    }

    // 3. ParallelWriteSink fallback for non-chunked writer (CsvBatchWriter) under 4t preserves order.
    let src_csv = CsvSource::new(
        &csv_bytes,
        csv_schema,
        CsvOptions::default(),
        None,
        Vec::new(),
        &pool4,
        &NeverCancel,
    )
    .unwrap();
    let csv_out = SharedBuf::default();
    let csv_sink = WriterBatchSink::new(
        CsvBatchWriter::new(FormatId::Csv, WriteOptions::default()).unwrap(),
        csv_out.clone(),
        col_names,
        schema,
    )
    .into_parallel_sink();
    PipelineGraph::new()
        .with_sink(Sink::Custom(csv_sink))
        .execute(&src_csv, &pool4, &NeverCancel, &clock)
        .unwrap();
    let out_str = String::from_utf8(csv_out.0.lock().unwrap().clone()).unwrap();
    let lines: Vec<&str> = out_str.lines().collect();
    assert_eq!(lines.len(), 12_001);
    assert_eq!(lines[0], "id,cat,tag,val");
    assert!(lines[1].starts_with("0,0,alpha,"));
    assert!(lines[12_000].starts_with("11999,"));

    // 4. Optional DuckDB read-back check on 4t parallel Parquet output.
    if duckdb_bin().is_some() {
        let tmp = TempFileGuard::new("parallel_write_4t", "parquet");
        std::fs::write(tmp.path(), &pq_4t).unwrap();
        let p = tmp.path().to_str().unwrap();
        let res = run_duckdb(&format!(
            "SELECT COUNT(*), MIN(id), MAX(id), SUM(id) FROM read_parquet('{p}');"
        ));
        let expected_sum: i64 = (0..12_000i64).sum();
        assert_eq!(res.trim(), format!("12000,0,11999,{expected_sum}"));
    }
}

#[cfg(all(
    feature = "query-core",
    feature = "fmt-binary",
    feature = "fmt-xml",
    feature = "fmt-config",
    feature = "cst"
))]
#[test]
fn vm_fact_steps_cover_cbor_msgpack_xml_pi_comment_and_placement_filtering() {
    use stury::engine::vm::{
        JqRunConfig, JqRuntimeHooks, ValueHandle, VmStore, eval_jq_program, handle_to_json,
    };
    use stury::formats::toml::{TomlSpec, parse_toml_cst_with_spec, project_toml_tape};
    use stury::lang::sq::compile_sq;
    use stury::model::cst::source::SourceBuf;

    let eval_sq_on = |tape: &stury::model::TreeTape<'_>,
                      facts: Option<&stury::model::facts::TreeFacts>,
                      query: &str|
     -> String {
        let compiled = compile_sq(query).expect("compile sq");
        let prog = compiled.bytecode.expect("sq bytecode");
        let mut st = VmStore::new(tape.src());
        let tid = st.attach_tape_with_facts(tape, facts);
        let mut hooks = JqRuntimeHooks::default();
        let out = eval_jq_program(
            &prog,
            ValueHandle::from_tree_node(tid, 0),
            &mut st,
            JqRunConfig::default(),
            &mut hooks,
        );
        assert!(
            out.error.is_none(),
            "query `{query}` failed: {:?}",
            out.error
        );
        handle_to_json(out.outputs[0], &st)
    };

    // 1. CBOR tag number, RawBigInt (tag 2), and RawDecimal (tag 4).
    // Tag 2 (positive bignum) with 9-byte big-endian payload > u64::MAX: 0xC2 0x49 0x01 0x00..0x00
    let cbor_bigint = [0xC2u8, 0x49, 1, 0, 0, 0, 0, 0, 0, 0, 0];
    let cdoc_bi = stury::formats::cbor::parse(&cbor_bigint).unwrap();
    assert_eq!(
        eval_sq_on(&cdoc_bi.tape, Some(&cdoc_bi.facts), "input.@tag_number"),
        "2"
    );
    assert!(eval_sq_on(&cdoc_bi.tape, Some(&cdoc_bi.facts), "input.@raw_bigint") != "null");

    // Tag 4 (decimal fraction): [-2, 12345] -> 0xC4 0x82 0x21 0x19 0x30 0x39
    let cbor_dec = [0xC4u8, 0x82, 0x21, 0x19, 0x30, 0x39];
    let cdoc_dec = stury::formats::cbor::parse(&cbor_dec).unwrap();
    assert_eq!(
        eval_sq_on(&cdoc_dec.tape, Some(&cdoc_dec.facts), "input.@tag_number"),
        "4"
    );
    assert!(eval_sq_on(&cdoc_dec.tape, Some(&cdoc_dec.facts), "input.@raw_decimal") != "null");

    // 2. MsgPack extension type + data accessors.
    // fixext 2: 0xD5, ext_type=7, payload=[0xCA, 0xFE]
    let mp_ext = [0xD5u8, 7, 0xCA, 0xFE];
    let mdoc = stury::formats::msgpack::parse(&mp_ext).unwrap();
    assert_eq!(
        eval_sq_on(&mdoc.tape, Some(&mdoc.facts), "input.@ext_type"),
        "7"
    );
    assert_eq!(
        eval_sq_on(&mdoc.tape, Some(&mdoc.facts), "input.@msgpack_ext.type"),
        "7"
    );
    assert!(eval_sq_on(&mdoc.tape, Some(&mdoc.facts), "input.@ext_data") != "null");

    // 3. XML NodeKind::Pi and NodeKind::Comment.
    let xml = b"<?xml-stylesheet href=\"s.xsl\"?><!-- doc note --><root><!-- elem note --><?app ping?></root>";
    let (xtape, xfacts) = stury::formats::xml::parse_xml_to_tape(xml).unwrap();
    assert_eq!(
        eval_sq_on(&xtape, xfacts.as_ref(), "input.@pi"),
        r#"[{"target":"xml-stylesheet","data":"href=\"s.xsl\""}]"#
    );
    assert_eq!(
        eval_sq_on(&xtape, xfacts.as_ref(), "input.@comment"),
        r#"[" doc note "]"#
    );

    // 4. Distinct head (`@comment`), inline (`@comment_inline`), and footer (`@comment_foot`) filtering.
    let toml_src = b"# head a\na = 1 # inline a\n# footer doc\n";
    let ttree = parse_toml_cst_with_spec(
        SourceBuf::from_utf8(toml_src.to_vec()).unwrap(),
        TomlSpec::V1_1,
    )
    .unwrap();
    let (ttape, tfacts, _) = project_toml_tape(&ttree).unwrap();
    assert_eq!(
        eval_sq_on(&ttape, tfacts.as_ref(), "input.a.@comment"),
        r##"["# head a"]"##
    );
    assert_eq!(
        eval_sq_on(&ttape, tfacts.as_ref(), "input.a.@comment_inline"),
        r##"["# inline a"]"##
    );
    assert_eq!(
        eval_sq_on(&ttape, tfacts.as_ref(), "input.a.@comment_foot"),
        "[]"
    );
    assert_eq!(
        eval_sq_on(&ttape, tfacts.as_ref(), "input.@comment_foot"),
        r##"["# footer doc"]"##
    );
}

#[cfg(feature = "query-core")]
#[test]
fn cross_dialect_embeds_propagate_depth_context_and_format_tag_guards() {
    use stury::host::{AtomicCancelToken, MonotonicClock};
    use stury::lang::is_format_tag;
    use stury::lang::sql::TableSchema;
    use stury::model::columnar::LogicalType;
    use stury::ops::query::{BatchTableSource, QueryEngine, validate_embed_tag};

    // 1. Format tags include lua/properties/xlsm/jsonl and validate_embed_tag mentions ~sq.
    for tag in ["lua", "properties", "xlsm", "jsonl", "LUA", "JSONL"] {
        assert!(is_format_tag(tag), "expected format tag: {tag}");
    }
    let tag_err = format!("{}", validate_embed_tag("lua").unwrap_err());
    assert!(
        tag_err.contains("~sq"),
        "error should mention ~sq: {tag_err}"
    );

    // 2. Mutual jq <-> sql recursion strictly enforces MAX_EMBED_DEPTH = 8.
    let mut expr = String::from(".");
    for hop in 0..9 {
        expr = if hop % 2 == 0 {
            format!("~sql{{ SELECT * FROM ~jq{{ {expr} }} }}")
        } else {
            format!("~jq{{ {expr} }}")
        };
    }
    let eng = QueryEngine::new();
    let res = eng
        .query_jq_json(&expr, b"42")
        .expect("query_jq_json returns result struct");
    assert!(
        res.error
            .as_ref()
            .is_some_and(|e| e.message.contains("nesting depth limit exceeded")),
        "expected depth limit error across jq<->sql hops, got: {:?}",
        res
    );

    // 3. jq -> ~sq{...} preserves arg2 bindings, registered tables, and cancel token.
    let ref_tbl = BatchTableSource::from_rows(
        TableSchema::from_pairs([("k", LogicalType::Int64), ("v", LogicalType::Int64)]),
        &[vec![ScalarValue::Int64(1), ScalarValue::Int64(100)]],
    )
    .unwrap();
    let eng_ctx = QueryEngine::new()
        .with_table("ref", Arc::new(ref_tbl))
        .with_param("p", ScalarValue::Int64(7));
    let sq_out = eng_ctx
        .query_jq_json(
            r#"~sq{ input + args.p + args.bonus + sources.ref[0].v }({"bonus": 3})"#,
            b"5",
        )
        .unwrap();
    assert!(sq_out.error.is_none(), "{:?}", sq_out.error);
    assert_eq!(sq_out.values, vec![ScalarValue::Int64(115)]);

    // 4. sql -> ~sql{...} preserves params, registered tables, input column names, and cancel.
    let prim = BatchTableSource::from_rows(
        TableSchema::from_pairs([("id", LogicalType::Int64), ("amt", LogicalType::Int64)]),
        &[vec![ScalarValue::Int64(1), ScalarValue::Int64(10)]],
    )
    .unwrap();
    let ref_tbl2 = BatchTableSource::from_rows(
        TableSchema::from_pairs([("k", LogicalType::Int64), ("v", LogicalType::Int64)]),
        &[vec![ScalarValue::Int64(1), ScalarValue::Int64(20)]],
    )
    .unwrap();
    let eng_sql = QueryEngine::new()
        .with_primary(Arc::new(prim))
        .with_table("lookup", Arc::new(ref_tbl2))
        .with_param("mult", ScalarValue::Int64(3));
    let nested_sql = eng_sql
        .query_sql_serial(
            "SELECT * FROM ~sql(SELECT id, amt FROM input){ SELECT i.amt * $mult + l.v AS total FROM input i JOIN lookup l ON i.id = l.k }",
        )
        .unwrap();
    assert_eq!(nested_sql.column_names, vec!["total"]);
    assert_eq!(
        collect_rows(&nested_sql.batches),
        vec![vec![ScalarValue::Int64(50)]]
    );

    // Pre-cancelled token is observed inside sql -> ~sql{...}.
    let cancel = AtomicCancelToken::new();
    cancel.cancel();
    let plan = eng_sql
        .compile_sql("SELECT * FROM ~sql{ SELECT 1 }")
        .unwrap();
    assert!(
        eng_sql
            .execute(&plan, &InlineExecutor, &cancel, &MonotonicClock::new())
            .is_err()
    );
}

#[cfg(feature = "query-core")]
#[test]
fn optimizer_table_stats_and_unpartitioned_window_spill_under_tight_budget() {
    use stury::engine::{BatchSliceSource, BudgetPool, EngineError};
    use stury::host::SpillIo;
    use stury::lang::sql::TableSchema;
    use stury::model::columnar::{ColumnData, LogicalType, VectorBatch};
    use stury::ops::query::{BatchTableSource, QueryEngine, SqRunOptions};

    // 1. QueryEngine populates OptimizerConfig::table_stats from TableSource and passes it in both SQL and sq.
    let small_rows: Vec<Vec<ScalarValue>> = (0..20i64)
        .map(|i| vec![ScalarValue::Int64(i), ScalarValue::Int64(i * 10)])
        .collect();
    let big_rows: Vec<Vec<ScalarValue>> = (0..2_000i64)
        .map(|i| vec![ScalarValue::Int64(i), ScalarValue::Int64(i * 2)])
        .collect();
    let small = Arc::new(
        BatchTableSource::from_rows(
            TableSchema::from_pairs([("id", LogicalType::Int64), ("sv", LogicalType::Int64)]),
            &small_rows,
        )
        .unwrap(),
    );
    let big = Arc::new(
        BatchTableSource::from_rows(
            TableSchema::from_pairs([("id", LogicalType::Int64), ("bv", LogicalType::Int64)]),
            &big_rows,
        )
        .unwrap(),
    );
    let eng = QueryEngine::new()
        .with_table("small", Arc::clone(&small) as _)
        .with_table("big", Arc::clone(&big) as _);
    let join_plan = eng
        .compile_sql("SELECT small.id, big.bv FROM small JOIN big ON small.id = big.id")
        .unwrap();
    assert!(
        join_plan.optimized.stats.joins_reordered >= 1,
        "expected small-left / big-right join reorder driven by table_stats, stats={:?}",
        join_plan.optimized.stats
    );

    // sq query over named table (`sources.small`) with primary=None uses relational plan + optimizer stats.
    let sq_res = eng
        .query_sq_with_options(
            "for r in sources.small { where r.id < 3; order by r.id; yield r.sv }",
            &SqRunOptions::default(),
        )
        .unwrap();
    assert!(sq_res.used_relational_plan);
    assert_eq!(
        sq_res.values,
        vec![
            ScalarValue::Int64(0),
            ScalarValue::Int64(10),
            ScalarValue::Int64(20)
        ]
    );

    // 2. Unpartitioned Window spills cleanly when SpillIo is available under tight budget,
    //    and matches unbounded in-memory output row-for-row.
    let n = 8_192usize;
    let schema = vec![LogicalType::Int64, LogicalType::Int64];
    let mut batches = Vec::new();
    for chunk in 0..8 {
        let len = n / 8;
        let base = (chunk * len) as i64;
        let mut b = VectorBatch::new_with_schema(&schema, len);
        if let ColumnData::FlatI64(v) = &mut b.columns[0].data {
            v.extend((0..len as i64).map(|i| n as i64 - 1 - (base + i)));
        }
        if let ColumnData::FlatI64(v) = &mut b.columns[1].data {
            v.extend((0..len as i64).map(|i| (base + i) % 17));
        }
        b.raw_len = len;
        b.batch_seq = chunk as u64;
        batches.push(b);
    }
    let spec = WindowSpec::new(
        Vec::new(),
        vec![SortKey::asc(0)],
        WindowFrame {
            kind: FrameKind::Rows,
            start: FrameBound::Preceding(3),
            end: FrameBound::CurrentRow,
            exclude: stury::ir::FrameExclude::NoOthers,
        },
        vec![WindowOp::RowNumber, WindowOp::Sum(1)],
    );
    let clock = MonotonicClock::new();

    // Unbounded baseline.
    let base_src = BatchSliceSource::new(schema.clone(), &batches);
    let (base_out, _) = PipelineGraph::new()
        .with_sink(Sink::Window(spec.clone()))
        .execute(&base_src, &InlineExecutor, &NeverCancel, &clock)
        .unwrap();
    let base_rows = collect_rows(&base_out);
    assert_eq!(base_rows.len(), n);

    // Tight budget without SpillIo must return OutOfMemory.
    let oom_cfg = EngineConfig {
        budget_pool: Some(Arc::new(BudgetPool::new(48 * 1024, None))),
        ..EngineConfig::default()
    };
    let oom_src = BatchSliceSource::new(schema.clone(), &batches);
    assert!(matches!(
        PipelineGraph::with_config(oom_cfg)
            .with_sink(Sink::Window(spec.clone()))
            .execute(&oom_src, &InlineExecutor, &NeverCancel, &clock),
        Err(EngineError::OutOfMemory)
    ));

    // Same tight budget WITH SpillIo spills cleanly and matches baseline row-for-row!
    let spill_io: Arc<dyn SpillIo> = Arc::new(stury::host::MemSpillIo::new(16 * 1024 * 1024));
    let spill_cfg = EngineConfig {
        budget_pool: Some(Arc::new(BudgetPool::new(48 * 1024, Some(spill_io)))),
        ..EngineConfig::default()
    };
    let spill_src = BatchSliceSource::new(schema, &batches);
    let (spill_out, prof) = PipelineGraph::with_config(spill_cfg)
        .with_sink(Sink::Window(spec))
        .execute(&spill_src, &InlineExecutor, &NeverCancel, &clock)
        .unwrap();
    let spilled: u64 = prof.ops.iter().map(|o| o.spilled_bytes).sum();
    assert!(spilled > 0, "expected unpartitioned window to spill");
    assert_eq!(collect_rows(&spill_out), base_rows);
}
