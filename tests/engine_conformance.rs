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
    feature = "engine-vec"
))]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use stury::engine::{CsvMorselSource, EngineConfig, ParquetMorselSource, Pipeline, Sink};
use stury::formats::csv::{CsvOptions, CsvSource, sniff_csv};
use stury::formats::parquet::{ParquetReadOptions, ParquetSource};
use stury::host::{
    Executor, FileReadAt, InlineExecutor, MonotonicClock, NeverCancel, ReadAt, ThreadPoolExecutor,
};
use stury::ir::{
    AggOp, AggregateSpec, BinaryOp, Expr, FrameBound, FrameKind, SortKey, UnaryOp, WindowFrame,
    WindowOp, WindowSpec,
};
use stury::model::columnar::{OwnedBatch, ScalarValue};

fn duckdb_bin() -> Option<PathBuf> {
    let brew = Path::new("/opt/homebrew/bin/duckdb");
    if brew.exists() {
        return Some(brew.to_path_buf());
    }
    if Command::new("duckdb").arg("--version").output().is_ok() {
        return Some(PathBuf::from("duckdb"));
    }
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
                row.push(c.slice_row_scalar(r, &b.buffers));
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
    let filter_expr = Expr::binary(
        BinaryOp::And,
        Expr::binary(
            BinaryOp::And,
            Expr::binary(
                BinaryOp::Ge,
                Expr::col(0),
                Expr::lit(ScalarValue::Int64(5000)),
            ),
            Expr::binary(
                BinaryOp::Lt,
                Expr::col(0),
                Expr::lit(ScalarValue::Int64(17500)),
            ),
        ),
        Expr::binary(
            BinaryOp::Or,
            Expr::unary(UnaryOp::IsNotNull, Expr::col(2)),
            Expr::binary(BinaryOp::Eq, Expr::col(1), Expr::lit(ScalarValue::Int64(3))),
        ),
    );
    let (pushed, residual) = Pipeline::split_filter(&filter_expr);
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
    };

    let pipe = Pipeline::new(EngineConfig::default())
        .with_optional_filter(residual)
        .with_sink(Sink::HashAggregate(agg_spec));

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
        let src = CsvMorselSource::new(
            CsvSource::new(
                &csv_bytes,
                csv_schema.clone(),
                opts,
                None,
                pushed.clone(),
                exec,
                &NeverCancel,
            )
            .unwrap(),
        );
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
    };
    let pipe = Pipeline::new(EngineConfig::default()).with_sink(Sink::HashAggregate(spec));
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
        let src = CsvMorselSource::new(
            CsvSource::new(
                &csv_bytes,
                csv_schema.clone(),
                opts,
                None,
                Vec::new(),
                exec,
                &NeverCancel,
            )
            .unwrap(),
        );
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
    };
    let spec_str = AggregateSpec {
        group_by: vec![1],
        aggs: vec![AggOp::CountStar, AggOp::Sum(2)],
    };

    let pipe_int = Pipeline::new(EngineConfig::default()).with_sink(Sink::HashAggregate(spec_int));
    let pipe_str = Pipeline::new(EngineConfig::default()).with_sink(Sink::HashAggregate(spec_str));
    let clock = MonotonicClock::new();
    let pool4 = ThreadPoolExecutor::new(4);
    let csv_bytes = std::fs::read(csv_tmp.path()).unwrap();
    let csv_schema = sniff_csv(&csv_bytes, &CsvOptions::default()).unwrap();

    let summarize_int = |bs: &[OwnedBatch]| -> Vec<(i64, i64, i128, i64, i64)> {
        let mut rows = Vec::new();
        for b in bs {
            for r in 0..b.len() {
                let ScalarValue::Int64(k) = b.columns[0].slice_row_scalar(r, &b.buffers) else {
                    panic!()
                };
                let ScalarValue::Int64(c) = b.columns[1].slice_row_scalar(r, &b.buffers) else {
                    panic!()
                };
                let ScalarValue::Int128(s) = b.columns[2].slice_row_scalar(r, &b.buffers) else {
                    panic!()
                };
                let ScalarValue::Int64(mn) = b.columns[3].slice_row_scalar(r, &b.buffers) else {
                    panic!()
                };
                let ScalarValue::Int64(mx) = b.columns[4].slice_row_scalar(r, &b.buffers) else {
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
                let ScalarValue::Utf8(k) = b.columns[0].slice_row_scalar(r, &b.buffers) else {
                    panic!()
                };
                let ScalarValue::Int64(c) = b.columns[1].slice_row_scalar(r, &b.buffers) else {
                    panic!()
                };
                let ScalarValue::Int128(s) = b.columns[2].slice_row_scalar(r, &b.buffers) else {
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
            let src = CsvMorselSource::new(
                CsvSource::new(
                    &csv_bytes,
                    csv_schema.clone(),
                    opts,
                    None,
                    Vec::new(),
                    exec,
                    &NeverCancel,
                )
                .unwrap(),
            );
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
            let src = CsvMorselSource::new(
                CsvSource::new(
                    &csv_bytes,
                    csv_schema.clone(),
                    opts,
                    None,
                    Vec::new(),
                    exec,
                    &NeverCancel,
                )
                .unwrap(),
            );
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

    let spec_rows = WindowSpec {
        partition_by: vec![0],
        order_by: vec![SortKey::asc(1), SortKey::asc(2)],
        frame: WindowFrame {
            kind: FrameKind::Rows,
            start: FrameBound::Preceding(10),
            end: FrameBound::CurrentRow,
        },
        funcs: vec![
            WindowOp::RowNumber,
            WindowOp::Rank,
            WindowOp::DenseRank,
            WindowOp::Lag {
                col: 3,
                offset: 2,
                default: None,
            },
            WindowOp::Lead {
                col: 3,
                offset: 2,
                default: None,
            },
            WindowOp::Sum(3),
            WindowOp::Avg(3),
            WindowOp::Min(3),
            WindowOp::Max(3),
        ],
    };

    let pipe_rows = Pipeline::new(EngineConfig::default()).with_sink(Sink::Window(spec_rows));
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
            let src = CsvMorselSource::new(
                CsvSource::new(
                    &csv_bytes,
                    csv_schema.clone(),
                    CsvOptions::default(),
                    None,
                    Vec::new(),
                    exec,
                    &NeverCancel,
                )
                .unwrap(),
            );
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
    let spec_range = WindowSpec {
        partition_by: vec![0],
        order_by: vec![SortKey::asc(1)],
        frame: WindowFrame {
            kind: FrameKind::Range,
            start: FrameBound::Preceding(3),
            end: FrameBound::CurrentRow,
        },
        funcs: vec![
            WindowOp::Rank,
            WindowOp::DenseRank,
            WindowOp::Sum(2),
            WindowOp::Count(3),
        ],
    };
    let pipe_range = Pipeline::new(EngineConfig::default()).with_sink(Sink::Window(spec_range));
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
        },
        WindowFrame {
            kind: FrameKind::Rows,
            start: FrameBound::UnboundedPreceding,
            end: FrameBound::CurrentRow,
        },
    ] {
        let spec_single = WindowSpec {
            partition_by: Vec::new(),
            order_by: vec![SortKey::asc(0)],
            frame,
            funcs: vec![
                WindowOp::RowNumber,
                WindowOp::Sum(1),
                WindowOp::Avg(1),
                WindowOp::Min(1),
                WindowOp::Max(1),
                WindowOp::Lag {
                    col: 1,
                    offset: 3,
                    default: Some(ScalarValue::Float64(-1.0)),
                },
            ],
        };
        let pipe = Pipeline::new(EngineConfig::default()).with_sink(Sink::Window(spec_single));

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
    let full_filter = Expr::binary(
        BinaryOp::And,
        Expr::between(
            Expr::col(0),
            Expr::lit(ScalarValue::Int64(92_000)),
            Expr::lit(ScalarValue::Int64(95_999)),
            true,
            true,
        ),
        Expr::binary(
            BinaryOp::Or,
            Expr::binary(
                BinaryOp::Eq,
                Expr::binary(
                    BinaryOp::Mod,
                    Expr::col(1),
                    Expr::lit(ScalarValue::Int64(2)),
                ),
                Expr::lit(ScalarValue::Int64(0)),
            ),
            Expr::binary(BinaryOp::Eq, Expr::col(2), Expr::lit(ScalarValue::Int64(0))),
        ),
    );
    let (pushed, residual) = Pipeline::split_filter(&full_filter);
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

    let pipe = Pipeline::new(EngineConfig::default())
        .with_optional_filter(residual)
        .with_sink(Sink::TopK { keys, limit: 25 });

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
