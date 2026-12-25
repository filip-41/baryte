//! End-to-end Apache Parquet conformance tests cross-checked against DuckDB.
//!
//! Covers all supported codecs (`UNCOMPRESSED`, `SNAPPY`, `GZIP`, `ZSTD`, `LZ4_RAW`), physical &
//! logical types (`INT32`, `INT64`, `FLOAT`, `DOUBLE`, `BOOLEAN`, short/long/UTF-8 `VARCHAR`,
//! `DATE`, `TIMESTAMP`, `DECIMAL` 32/64/128), V1 + V2 encodings (`PLAIN`, `RLE_DICTIONARY`,
//! `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`), 0%/50%/100% nulls, dictionary predicate
//! pushdown + late materialization, Page Index (`ColumnIndex` + `OffsetIndex`) >90% page pruning,
//! coalesced `ReadAt` skipping unread pages, `BudgetAccount` tracking, and `ThreadPoolExecutor`
//! vs `InlineExecutor` exact parity.

#![cfg(all(feature = "std", feature = "fmt-parquet"))]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use stury::formats::parquet::{
    ParquetError, ParquetReadOptions, ParquetSource, read_parquet_batches,
};
use stury::host::{
    AtomicCancelToken, FileReadAt, InlineExecutor, IoError, NeverCancel, OwnedReadAt, ReadAt,
    ThreadPoolExecutor,
};
use stury::model::columnar::{
    BATCH_SIZE, BudgetAccount, CmpOp, ColumnData, ColumnPredicate, DynamicFilter,
    DynamicFilterConfig, DynamicFilterSlot, LogicalType, OwnedBatch, PredicateOp, ScalarValue,
    ScanPredicate, TimeUnit, VectorBatch,
};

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
    fn new(tag: &str) -> Self {
        let pid = std::process::id();
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("stury_parquet_{tag}_{pid}_{seq}.parquet"));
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

fn total_rows(batches: &[OwnedBatch]) -> usize {
    batches.iter().map(OwnedBatch::len).sum()
}

fn collect_rows(batches: &[OwnedBatch]) -> Vec<Vec<ScalarValue>> {
    let mut rows = Vec::new();
    for b in batches {
        for r in 0..b.len() {
            let mut row = Vec::with_capacity(b.columns.len());
            for col in &b.columns {
                row.push(col.slice_row_scalar(r));
            }
            rows.push(row);
        }
    }
    rows
}

#[test]
fn all_codecs_and_all_types_match_duckdb() {
    if duckdb_bin().is_none() {
        return;
    }

    for codec in ["UNCOMPRESSED", "SNAPPY", "GZIP", "ZSTD", "LZ4_RAW"] {
        // V1: all 11 types (INT32, INT64, FLOAT, DOUBLE, BOOLEAN, short/long/UTF-8 VARCHAR,
        // DATE, TIMESTAMP, DECIMAL 32/64/128) across every codec.
        {
            let tmp = TempFileGuard::new(&format!("types_{codec}_V1"));
            let p = tmp.path().to_str().unwrap();
            let sql = format!(
                "COPY (
                    SELECT
                        (i - 50)::INTEGER AS c_i32,
                        (i * 1000000 - 50000000)::BIGINT AS c_i64,
                        (i * 0.5)::FLOAT AS c_f32,
                        (i * 0.125 - 10.0)::DOUBLE AS c_f64,
                        (i % 3 = 0)::BOOLEAN AS c_bool,
                        CASE
                            WHEN i % 4 = 0 THEN 'hi'
                            WHEN i % 4 = 1 THEN 'café_🚀_123'
                            WHEN i % 4 = 2 THEN 'a_very_long_string_exceeding_12_bytes_idx_' || i::VARCHAR
                            ELSE '日本語テスト_long_utf8_payload_' || i::VARCHAR
                        END AS c_str,
                        DATE '2020-01-01' + i::INTEGER AS c_date,
                        TIMESTAMP '2020-01-01 00:00:00' + INTERVAL (i * 5) SECOND AS c_ts,
                        ((i - 100)::DECIMAL(8, 2) / 100)::DECIMAL(8, 2) AS c_dec32,
                        ((i * 1000 - 50000)::DECIMAL(14, 3) / 1000)::DECIMAL(14, 3) AS c_dec64,
                        ((i * 100000 - 5000000)::DECIMAL(24, 4) / 10000)::DECIMAL(24, 4) AS c_dec128
                    FROM range(500) t(i)
                ) TO '{p}' (FORMAT PARQUET, COMPRESSION {codec}, PARQUET_VERSION V1);"
            );
            run_duckdb(&sql);

            // Test via FileReadAt (exercises coalesced ReadAt + single 64 KiB tail footer read).
            let file_reader: Arc<dyn ReadAt> = Arc::new(FileReadAt::open(tmp.path()).unwrap());
            let source =
                ParquetSource::new(Arc::clone(&file_reader), None, Vec::new(), None).unwrap();
            assert_eq!(source.num_rows(), 500);
            let logical = source.logical_schema();
            assert_eq!(logical[0], LogicalType::Int32);
            assert_eq!(logical[1], LogicalType::Int64);
            assert_eq!(logical[2], LogicalType::Float64);
            assert_eq!(logical[3], LogicalType::Float64);
            assert_eq!(logical[4], LogicalType::Bool);
            assert_eq!(logical[5], LogicalType::Utf8);
            assert_eq!(logical[6], LogicalType::Date32);
            assert!(matches!(
                logical[7],
                LogicalType::Timestamp64 {
                    unit: TimeUnit::Microsecond,
                    ..
                }
            ));
            assert_eq!(
                logical[8],
                LogicalType::Decimal {
                    precision: 8,
                    scale: 2
                }
            );
            assert_eq!(
                logical[9],
                LogicalType::Decimal {
                    precision: 14,
                    scale: 3
                }
            );
            assert_eq!(
                logical[10],
                LogicalType::Decimal {
                    precision: 24,
                    scale: 4
                }
            );

            let batches =
                read_parquet_batches(file_reader, None, Vec::new(), &InlineExecutor, &NeverCancel)
                    .unwrap();
            assert_eq!(total_rows(&batches), 500, "codec={codec} V1");

            let rows = collect_rows(&batches);
            for (i, row) in rows.iter().enumerate() {
                let ii = i as i64;
                assert_eq!(row[0], ScalarValue::Int32((ii - 50) as i32));
                assert_eq!(row[1], ScalarValue::Int64(ii * 1_000_000 - 50_000_000));
                assert_eq!(row[2], ScalarValue::Float64(f64::from((ii as f32) * 0.5)));
                assert_eq!(row[3], ScalarValue::Float64((ii as f64) * 0.125 - 10.0));
                assert_eq!(row[4], ScalarValue::Bool(ii % 3 == 0));
                let expected_str = match ii % 4 {
                    0 => String::from("hi"),
                    1 => String::from("café_🚀_123"),
                    2 => format!("a_very_long_string_exceeding_12_bytes_idx_{ii}"),
                    _ => format!("日本語テスト_long_utf8_payload_{ii}"),
                };
                assert_eq!(row[5], ScalarValue::Utf8(expected_str));
                // 2020-01-01 is 18262 days since 1970-01-01.
                assert_eq!(row[6], ScalarValue::Int32(18262 + ii as i32));
                // 2020-01-01 00:00:00 UTC in microseconds = 1577836800_000_000.
                assert_eq!(
                    row[7],
                    ScalarValue::Int64(1_577_836_800_000_000 + ii * 5_000_000)
                );
                assert_eq!(row[8], ScalarValue::Int32((ii - 100) as i32));
                assert_eq!(row[9], ScalarValue::Int64(ii * 1000 - 50_000));
                assert_eq!(
                    row[10],
                    ScalarValue::Int128(i128::from(ii) * 100_000 - 5_000_000)
                );
            }
        }

        // V2: exercises DATA_PAGE_V2 + DELTA_BINARY_PACKED + DELTA_LENGTH_BYTE_ARRAY across all 5
        // codecs, and verifies BYTE_STREAM_SPLIT cleanly returns ParquetError::Unsupported.
        {
            let tmp = TempFileGuard::new(&format!("types_{codec}_V2"));
            let p = tmp.path().to_str().unwrap();
            let sql = format!(
                "COPY (
                    SELECT
                        (i - 50)::INTEGER AS c_i32,
                        (i * 1000000 - 50000000)::BIGINT AS c_i64,
                        (i % 3 = 0)::BOOLEAN AS c_bool,
                        CASE
                            WHEN i % 2 = 0 THEN 'short'
                            ELSE 'long_v2_delta_string_payload_' || i::VARCHAR
                        END AS c_str,
                        DATE '2020-01-01' + i::INTEGER AS c_date,
                        TIMESTAMP '2020-01-01 00:00:00' + INTERVAL (i * 5) SECOND AS c_ts,
                        (i * 0.5)::DOUBLE AS c_bss_f64
                    FROM range(500) t(i)
                ) TO '{p}' (FORMAT PARQUET, COMPRESSION {codec}, PARQUET_VERSION V2);"
            );
            run_duckdb(&sql);

            let file_reader: Arc<dyn ReadAt> = Arc::new(FileReadAt::open(tmp.path()).unwrap());
            // Projecting columns 0..=5 decodes V2 DELTA_BINARY_PACKED / DELTA_LENGTH_BYTE_ARRAY.
            let batches = read_parquet_batches(
                Arc::clone(&file_reader),
                Some(&[0, 1, 2, 3, 4, 5]),
                Vec::new(),
                &InlineExecutor,
                &NeverCancel,
            )
            .unwrap();
            assert_eq!(total_rows(&batches), 500, "codec={codec} V2");
            let rows = collect_rows(&batches);
            for (i, row) in rows.iter().enumerate() {
                let ii = i as i64;
                assert_eq!(row[0], ScalarValue::Int32((ii - 50) as i32));
                assert_eq!(row[1], ScalarValue::Int64(ii * 1_000_000 - 50_000_000));
                assert_eq!(row[2], ScalarValue::Bool(ii % 3 == 0));
                let expected = if ii % 2 == 0 {
                    String::from("short")
                } else {
                    format!("long_v2_delta_string_payload_{ii}")
                };
                assert_eq!(row[3], ScalarValue::Utf8(expected));
                assert_eq!(row[4], ScalarValue::Int32(18262 + ii as i32));
                assert_eq!(
                    row[5],
                    ScalarValue::Int64(1_577_836_800_000_000 + ii * 5_000_000)
                );
            }

            // Reading the BYTE_STREAM_SPLIT column returns clean Unsupported error.
            let bss_err = read_parquet_batches(
                file_reader,
                Some(&[6]),
                Vec::new(),
                &InlineExecutor,
                &NeverCancel,
            );
            assert!(
                matches!(bss_err, Err(ParquetError::Unsupported(_))),
                "expected Unsupported for BYTE_STREAM_SPLIT, got {bss_err:?}"
            );
        }
    }
}

#[test]
fn null_densities_zero_fifty_and_hundred_percent() {
    if duckdb_bin().is_none() {
        return;
    }
    for version in ["V1", "V2"] {
        let tmp = TempFileGuard::new(&format!("nulls_{version}"));
        let p = tmp.path().to_str().unwrap();
        let sql = format!(
            "COPY (
                SELECT
                    i::INTEGER AS no_nulls,
                    CASE WHEN i % 2 = 0 THEN i::BIGINT ELSE NULL END AS half_null_i64,
                    CASE WHEN i % 2 = 0 THEN 'long_string_payload_' || i::VARCHAR ELSE NULL END AS half_null_str,
                    CAST(NULL AS INTEGER) AS all_null_i32,
                    CAST(NULL AS VARCHAR) AS all_null_str
                FROM range(5000) t(i)
            ) TO '{p}' (FORMAT PARQUET, COMPRESSION ZSTD, PARQUET_VERSION {version});"
        );
        run_duckdb(&sql);

        let reader: Arc<dyn ReadAt> = Arc::new(FileReadAt::open(tmp.path()).unwrap());
        let batches = read_parquet_batches(
            Arc::clone(&reader),
            None,
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(total_rows(&batches), 5000);
        let rows = collect_rows(&batches);
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row[0], ScalarValue::Int32(i as i32));
            if i % 2 == 0 {
                assert_eq!(row[1], ScalarValue::Int64(i as i64));
                assert_eq!(
                    row[2],
                    ScalarValue::Utf8(format!("long_string_payload_{i}"))
                );
            } else {
                assert_eq!(row[1], ScalarValue::Null);
                assert_eq!(row[2], ScalarValue::Null);
            }
            assert_eq!(row[3], ScalarValue::Null);
            assert_eq!(row[4], ScalarValue::Null);
        }

        // Predicate IsNull / IsNotNull on 50% and 100% null columns.
        let half_nulls = read_parquet_batches(
            Arc::clone(&reader),
            Some(&[0, 1]),
            vec![ScanPredicate {
                col: 1,
                op: PredicateOp::IsNull,
            }],
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(total_rows(&half_nulls), 2500);

        let all_null_not_null = read_parquet_batches(
            Arc::clone(&reader),
            Some(&[0, 3]),
            vec![ScanPredicate {
                col: 1,
                op: PredicateOp::IsNotNull,
            }],
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(total_rows(&all_null_not_null), 0);
    }
}

#[test]
fn dictionary_pushdown_and_late_materialization_match_duckdb() {
    if duckdb_bin().is_none() {
        return;
    }
    let tmp = TempFileGuard::new("dict_pushdown");
    let p = tmp.path().to_str().unwrap();
    let sql = format!(
        "COPY (
            SELECT
                CASE WHEN i % 11 = 0 THEN NULL
                     ELSE 'category_long_label_' || (i % 10)::VARCHAR END AS cat,
                i::BIGINT AS id,
                'heavy_payload_string_not_touched_when_filtered_' || i::VARCHAR AS payload
            FROM range(50000) t(i)
        ) TO '{p}' (FORMAT PARQUET, COMPRESSION SNAPPY, ROW_GROUP_SIZE 50000);"
    );
    run_duckdb(&sql);

    let duck_check = run_duckdb(&format!(
        "SELECT COUNT(*), SUM(id) FROM read_parquet('{p}') WHERE cat = 'category_long_label_7';"
    ));
    let parts: Vec<&str> = duck_check.trim().split(',').collect();
    let expected_cnt: usize = parts[0].parse().unwrap();
    let expected_sum: i64 = parts[1].parse().unwrap();

    let reader: Arc<dyn ReadAt> = Arc::new(FileReadAt::open(tmp.path()).unwrap());
    let pred = ScanPredicate {
        col: 0,
        op: PredicateOp::Cmp(
            CmpOp::Eq,
            ScalarValue::Utf8(String::from("category_long_label_7")),
        ),
    };
    let batches = read_parquet_batches(
        Arc::clone(&reader),
        None,
        vec![pred],
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();

    let mut cnt = 0usize;
    let mut sum = 0i64;
    for b in &batches {
        cnt += b.len();
        if let ColumnData::FlatI64(ids) = &b.columns[1].data {
            for (r, &id) in ids.iter().enumerate() {
                sum += id;
                assert_eq!(
                    b.columns[0].slice_row_scalar(r),
                    ScalarValue::Utf8(String::from("category_long_label_7"))
                );
                assert_eq!(
                    b.columns[2].slice_row_scalar(r),
                    ScalarValue::Utf8(format!(
                        "heavy_payload_string_not_touched_when_filtered_{id}"
                    ))
                );
            }
        } else {
            panic!("expected FlatI64");
        }
    }
    assert_eq!(cnt, expected_cnt);
    assert_eq!(sum, expected_sum);

    // Also test a predicate matching 0 dictionary values -> late materialization skips all payloads.
    let zero_batches = read_parquet_batches(
        reader,
        None,
        vec![ScanPredicate {
            col: 0,
            op: PredicateOp::Cmp(
                CmpOp::Eq,
                ScalarValue::Utf8(String::from("category_does_not_exist")),
            ),
        }],
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(total_rows(&zero_batches), 0);
}

#[test]
fn delta_v2_and_parallel_threadpool_vs_inline_exact_parity() {
    if duckdb_bin().is_none() {
        return;
    }
    let tmp = TempFileGuard::new("parallel_parity");
    let p = tmp.path().to_str().unwrap();
    // Single large row group (200,000 rows) forces sub-morsel splitting across ThreadPoolExecutor(4)!
    let sql = format!(
        "COPY (
            SELECT
                (i * 17 + (i % 13))::BIGINT AS ts,
                (i % 100)::INTEGER AS bucket,
                'delta_str_val_' || (i % 997)::VARCHAR || '_' || i::VARCHAR AS text_col
            FROM range(200000) t(i)
        ) TO '{p}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 200000, PARQUET_VERSION V2);"
    );
    run_duckdb(&sql);

    let reader: Arc<dyn ReadAt> = Arc::new(FileReadAt::open(tmp.path()).unwrap());
    let pred = ScanPredicate {
        col: 1,
        op: PredicateOp::Between {
            lo: ScalarValue::Int32(10),
            hi: ScalarValue::Int32(19),
            lo_inclusive: true,
            hi_inclusive: true,
        },
    };

    let inline_batches = read_parquet_batches(
        Arc::clone(&reader),
        None,
        vec![pred.clone()],
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();

    let pool = ThreadPoolExecutor::new(4);
    let par_batches =
        read_parquet_batches(Arc::clone(&reader), None, vec![pred], &pool, &NeverCancel).unwrap();

    // Verify sub-morsels were actually created (>1 morsel on 1-RG 200k-row file).
    let src_check = ParquetSource::with_options(
        reader,
        ParquetReadOptions {
            target_parallelism: 4,
            ..ParquetReadOptions::default()
        },
    )
    .unwrap();
    assert_eq!(src_check.num_row_groups(), 1);
    assert!(
        src_check.num_morsels() >= 2,
        "expected sub-morsel splitting on 200k-row single-RG file, got {}",
        src_check.num_morsels()
    );

    // Exact parity between InlineExecutor and ThreadPoolExecutor(4) AND DuckDB!
    let duck_check = run_duckdb(&format!(
        "SELECT COUNT(*), SUM(ts) FROM read_parquet('{p}') WHERE bucket BETWEEN 10 AND 19;"
    ));
    let parts: Vec<&str> = duck_check.trim().split(',').collect();
    let expected_cnt: usize = parts[0].parse().unwrap();
    let expected_sum: i64 = parts[1].parse().unwrap();

    assert_eq!(total_rows(&inline_batches), expected_cnt);
    assert_eq!(total_rows(&par_batches), expected_cnt);

    let sum_col0 = |batches: &[OwnedBatch]| -> i64 {
        batches
            .iter()
            .map(|b| match &b.columns[0].data {
                ColumnData::FlatI64(v) => v.iter().copied().sum::<i64>(),
                _ => panic!("expected FlatI64"),
            })
            .sum()
    };
    assert_eq!(sum_col0(&inline_batches), expected_sum);
    assert_eq!(sum_col0(&par_batches), expected_sum);

    // Row-by-row exact ordering parity between inline and 4-thread parallel execution.
    let inline_rows = collect_rows(&inline_batches);
    let par_rows = collect_rows(&par_batches);
    assert_eq!(inline_rows.len(), par_rows.len());
    for (a, b) in inline_rows.iter().zip(par_rows.iter()) {
        assert_eq!(a, b);
    }
}

// ---------------------------------------------------------------------------
// Multi-Page Sorted Timestamp + Page Index (ColumnIndex + OffsetIndex) Test
// ---------------------------------------------------------------------------

/// Wraps a `ReadAt` without exposing `as_slice()` to count total bytes read via `read_exact_at`.
struct CountingReadAt {
    inner: OwnedReadAt,
    bytes_read: AtomicU64,
    calls: AtomicU64,
}

impl ReadAt for CountingReadAt {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
        self.bytes_read
            .fetch_add(buf.len() as u64, Ordering::Relaxed);
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.inner.read_exact_at(offset, buf)
    }
}

// Minimal Thrift Compact writer for constructing a spec-compliant multi-page Parquet file with
// full ColumnIndex + OffsetIndex (which we ALSO cross-verify directly with DuckDB!).
struct ThriftWriter(Vec<u8>);

impl ThriftWriter {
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
    fn field(&mut self, last: &mut i16, fid: i16, ty: u8) {
        let d = fid - *last;
        assert!(d > 0 && d < 16);
        self.0.push(((d as u8) << 4) | ty);
        *last = fid;
    }
    fn field_i32(&mut self, last: &mut i16, fid: i16, v: i32) {
        self.field(last, fid, 5);
        self.zigzag_i32(v);
    }
    fn field_i64(&mut self, last: &mut i16, fid: i16, v: i64) {
        self.field(last, fid, 6);
        self.zigzag_i64(v);
    }
    fn field_bytes(&mut self, last: &mut i16, fid: i16, b: &[u8]) {
        self.field(last, fid, 8);
        self.uleb(b.len() as u64);
        self.0.extend_from_slice(b);
    }
    fn list_hdr(&mut self, elem_ty: u8, len: usize) {
        if len < 15 {
            self.0.push(((len as u8) << 4) | elem_ty);
        } else {
            self.0.push(0xF0 | elem_ty);
            self.uleb(len as u64);
        }
    }
    fn stop(&mut self) {
        self.0.push(0);
    }
}

/// Builds a real Apache Parquet file with 1 row group, 2 required columns (`ts: INT64`,
/// `val: INT64`), `n_pages` data pages of `rows_per_page` sorted rows each, and full
/// `ColumnIndex` + `OffsetIndex` metadata!
fn build_indexed_parquet_fixture(n_pages: usize, rows_per_page: usize) -> Vec<u8> {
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
        let mut locs = Vec::new();
        let mut mins = Vec::new();
        let mut maxs = Vec::new();
        let mut rg_min = i64::MAX;
        let mut rg_max = i64::MIN;

        for p in 0..n_pages {
            let first_row = (p * rows_per_page) as i64;
            let mut payload = Vec::with_capacity(rows_per_page * 8);
            let mut pmin = i64::MAX;
            let mut pmax = i64::MIN;
            for r in 0..rows_per_page {
                let row = first_row + r as i64;
                let v = if col_id == 0 {
                    // Sorted timestamp in microseconds (1_000_000_000 + row * 1000).
                    1_000_000_000 + row * 1000
                } else {
                    row * 3 + 7
                };
                pmin = pmin.min(v);
                pmax = pmax.max(v);
                payload.extend_from_slice(&v.to_le_bytes());
            }
            rg_min = rg_min.min(pmin);
            rg_max = rg_max.max(pmax);

            // PageHeader (V1 DATA_PAGE, UNCOMPRESSED, PLAIN)
            let page_offset = file.len() as i64;
            let mut ph = ThriftWriter::new();
            let mut last = 0i16;
            ph.field_i32(&mut last, 1, 0); // DATA_PAGE
            ph.field_i32(&mut last, 2, payload.len() as i32);
            ph.field_i32(&mut last, 3, payload.len() as i32);
            ph.field(&mut last, 5, 12); // DataPageHeader struct
            {
                let mut dlast = 0i16;
                ph.field_i32(&mut dlast, 1, rows_per_page as i32);
                ph.field_i32(&mut dlast, 2, 0); // PLAIN
                ph.field_i32(&mut dlast, 3, 3); // RLE
                ph.field_i32(&mut dlast, 4, 3); // RLE
                ph.stop();
            }
            ph.stop();

            let total_page_bytes = (ph.0.len() + payload.len()) as i32;
            file.extend_from_slice(&ph.0);
            file.extend_from_slice(&payload);
            locs.push((page_offset, total_page_bytes, first_row));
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

    // Write ColumnIndex + OffsetIndex for each column before the footer.
    for col in &mut cols {
        let mut ci = ThriftWriter::new();
        let mut last = 0i16;
        ci.field(&mut last, 1, 9); // null_pages
        ci.list_hdr(2, col.locs.len());
        for _ in 0..col.locs.len() {
            ci.0.push(2); // Thrift Compact CT_BOOL_FALSE = 0x02
        }
        ci.field(&mut last, 2, 9); // min_values
        ci.list_hdr(8, col.mins.len());
        for m in &col.mins {
            ci.uleb(m.len() as u64);
            ci.0.extend_from_slice(m);
        }
        ci.field(&mut last, 3, 9); // max_values
        ci.list_hdr(8, col.maxs.len());
        for m in &col.maxs {
            ci.uleb(m.len() as u64);
            ci.0.extend_from_slice(m);
        }
        ci.field_i32(&mut last, 4, 1); // ASCENDING
        ci.field(&mut last, 5, 9); // null_counts
        ci.list_hdr(6, col.locs.len());
        for _ in 0..col.locs.len() {
            ci.zigzag_i64(0);
        }
        ci.stop();
        col.ci_offset = file.len() as i64;
        col.ci_len = ci.0.len() as i32;
        file.extend_from_slice(&ci.0);

        let mut oi = ThriftWriter::new();
        let mut olast = 0i16;
        oi.field(&mut olast, 1, 9); // page_locations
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

    // Write FileMetaData footer.
    let mut fm = ThriftWriter::new();
    let mut flast = 0i16;
    fm.field_i32(&mut flast, 1, 2); // version
    fm.field(&mut flast, 2, 9); // schema
    fm.list_hdr(12, 3);
    // Root schema element
    {
        let mut sl = 0i16;
        fm.field_bytes(&mut sl, 4, b"schema");
        fm.field_i32(&mut sl, 5, 2);
        fm.stop();
    }
    // Leaf columns: ts, val (REQUIRED INT64)
    for name in [b"ts".as_slice(), b"val".as_slice()] {
        let mut sl = 0i16;
        fm.field_i32(&mut sl, 1, 2); // INT64
        fm.field_i32(&mut sl, 3, 0); // REQUIRED
        fm.field_bytes(&mut sl, 4, name);
        fm.stop();
    }
    fm.field_i64(&mut flast, 3, total_rows);
    fm.field(&mut flast, 4, 9); // row_groups
    fm.list_hdr(12, 1);
    {
        let mut rgl = 0i16;
        fm.field(&mut rgl, 1, 9); // columns
        fm.list_hdr(12, 2);
        for (idx, col) in cols.iter().enumerate() {
            let cname = if idx == 0 {
                b"ts".as_slice()
            } else {
                b"val".as_slice()
            };
            let mut ccl = 0i16;
            fm.field_i64(&mut ccl, 2, col.data_offset);
            fm.field(&mut ccl, 3, 12); // ColumnMetaData
            {
                let mut ml = 0i16;
                fm.field_i32(&mut ml, 1, 2); // INT64
                fm.field(&mut ml, 2, 9); // encodings
                fm.list_hdr(5, 1);
                fm.zigzag_i32(0); // PLAIN
                fm.field(&mut ml, 3, 9); // path_in_schema
                fm.list_hdr(8, 1);
                fm.uleb(cname.len() as u64);
                fm.0.extend_from_slice(cname);
                fm.field_i32(&mut ml, 4, 0); // UNCOMPRESSED
                fm.field_i64(&mut ml, 5, total_rows);
                fm.field_i64(&mut ml, 6, col.total_bytes);
                fm.field_i64(&mut ml, 7, col.total_bytes);
                fm.field_i64(&mut ml, 9, col.data_offset);
                fm.field(&mut ml, 12, 12); // Statistics
                {
                    let mut stl = 0i16;
                    fm.field_i64(&mut stl, 3, 0); // null_count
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
fn page_index_between_prunes_over_90_percent_and_matches_duckdb() {
    // 100 sorted pages * 1,000 rows/page = 100,000 rows (~1.6 MiB).
    let bytes = build_indexed_parquet_fixture(100, 1000);

    // Selective Between hitting only pages 57..=59 (3 out of 100 pages -> 97% pruned!).
    let lo_row = 57_500i64;
    let hi_row = 59_250i64;
    let lo_ts = 1_000_000_000i64 + lo_row * 1000;
    let hi_ts = 1_000_000_000i64 + hi_row * 1000;
    let expected_rows = (hi_row - lo_row + 1) as usize;
    let expected_sum_ts: i64 = (lo_row..=hi_row).map(|r| 1_000_000_000 + r * 1000).sum();
    let expected_sum_val: i64 = (lo_row..=hi_row).map(|r| r * 3 + 7).sum();

    // Deterministic pure-Rust stury verification (ALWAYS runs in CI, even without DuckDB).
    let counting = Arc::new(CountingReadAt {
        inner: OwnedReadAt::from_vec(bytes.clone()),
        bytes_read: AtomicU64::new(0),
        calls: AtomicU64::new(0),
    });
    let reader: Arc<dyn ReadAt> = Arc::clone(&counting) as Arc<dyn ReadAt>;

    let pred = ScanPredicate {
        col: 0,
        op: PredicateOp::Between {
            lo: ScalarValue::Int64(lo_ts),
            hi: ScalarValue::Int64(hi_ts),
            lo_inclusive: true,
            hi_inclusive: true,
        },
    };
    let source = ParquetSource::new(Arc::clone(&reader), None, vec![pred.clone()], None).unwrap();
    let stats = source.stats();
    assert_eq!(stats.pages_total, 100);
    assert_eq!(
        stats.pages_pruned, 97,
        "expected 97% page pruning, got {stats:?}"
    );

    let batches =
        read_parquet_batches(reader, None, vec![pred], &InlineExecutor, &NeverCancel).unwrap();
    assert_eq!(total_rows(&batches), expected_rows);

    let mut got_ts = 0i64;
    let mut got_val = 0i64;
    for b in &batches {
        if let (ColumnData::FlatI64(ts), ColumnData::FlatI64(val)) =
            (&b.columns[0].data, &b.columns[1].data)
        {
            got_ts += ts.iter().copied().sum::<i64>();
            got_val += val.iter().copied().sum::<i64>();
        }
    }
    assert_eq!(got_ts, expected_sum_ts);
    assert_eq!(got_val, expected_sum_val);

    // Verify coalesced ReadAt read far less than the 1.6 MiB file (only footer + indexes + 3 pages per col!).
    let bytes_read = counting.bytes_read.load(Ordering::Relaxed);
    assert!(
        bytes_read < (bytes.len() as u64) / 4,
        "expected <25% of file bytes read due to Page Index skip, read {bytes_read} / {}",
        bytes.len()
    );

    // Cross-validate exact rows/count/sum with DuckDB on the exact same file when present.
    if duckdb_bin().is_some() {
        let tmp = TempFileGuard::new("page_index_100pages");
        std::fs::write(tmp.path(), &bytes).unwrap();
        let p = tmp.path().to_str().unwrap();
        let duck = run_duckdb(&format!(
            "SELECT COUNT(*), SUM(ts), SUM(val) FROM read_parquet('{p}') WHERE ts BETWEEN {lo_ts} AND {hi_ts};"
        ));
        let parts: Vec<&str> = duck.trim().split(',').collect();
        assert_eq!(parts[0].parse::<usize>().unwrap(), expected_rows);
        assert_eq!(parts[1].parse::<i64>().unwrap(), expected_sum_ts);
        assert_eq!(parts[2].parse::<i64>().unwrap(), expected_sum_val);
    }
}

#[test]
fn cancellation_and_budget_account_release() {
    struct TrackBudget {
        reserved: AtomicUsize,
        released: AtomicUsize,
    }
    impl BudgetAccount for TrackBudget {
        fn try_reserve(&self, bytes: usize) -> bool {
            self.reserved.fetch_add(bytes, Ordering::Relaxed);
            true
        }

        fn release(&self, bytes: usize) {
            self.released.fetch_add(bytes, Ordering::Relaxed);
        }
    }

    let bytes = build_indexed_parquet_fixture(4, 100);
    let reader: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::from_vec(bytes));

    // Pre-cancelled token returns ParquetError::Cancelled cleanly.
    let cancel = AtomicCancelToken::new();
    cancel.cancel();
    assert_eq!(
        read_parquet_batches(
            Arc::clone(&reader),
            None,
            Vec::new(),
            &InlineExecutor,
            &cancel
        )
        .unwrap_err(),
        ParquetError::Cancelled
    );

    // BudgetAccount reserves and releases exact bytes when string batches from DuckDB drop.
    if duckdb_bin().is_some() {
        let tmp = TempFileGuard::new("budget_acct");
        let p = tmp.path().to_str().unwrap();
        run_duckdb(&format!(
            "COPY (SELECT 'budget_long_string_payload_' || i::VARCHAR AS s FROM range(500) t(i))
             TO '{p}' (FORMAT PARQUET, COMPRESSION UNCOMPRESSED);"
        ));
        let acct = Arc::new(TrackBudget {
            reserved: AtomicUsize::new(0),
            released: AtomicUsize::new(0),
        });
        let freader: Arc<dyn ReadAt> = Arc::new(FileReadAt::open(tmp.path()).unwrap());
        let src = ParquetSource::new(
            freader,
            None,
            Vec::new(),
            Some(Arc::clone(&acct) as Arc<dyn BudgetAccount>),
        )
        .unwrap();
        let mut st = src.new_worker_state();
        let mut batch =
            stury::model::columnar::VectorBatch::new_with_schema(&src.logical_schema(), 2048);
        while let Some(mut m) = src.claim_morsel() {
            while src.next_batch(&mut m, &mut st, &mut batch).unwrap() {}
        }
        drop(batch);
        let reserved = acct.reserved.load(Ordering::Relaxed);
        let released = acct.released.load(Ordering::Relaxed);
        assert!(
            reserved > 0 && reserved == released,
            "expected exact 1:1 BudgetAccount reserve/release, reserved={reserved} released={released}"
        );
    }
}

#[test]
fn multi_row_group_pruning_and_nested_column_rejection() {
    if duckdb_bin().is_none() {
        return;
    }

    // 1. Multi-row-group sorted table: verify RowGroup stats prune >80% of row groups and exact
    //    parity with DuckDB.
    {
        let tmp = TempFileGuard::new("multi_rg_prune");
        let p = tmp.path().to_str().unwrap();
        run_duckdb(&format!(
            "COPY (
                SELECT i::BIGINT AS ts, (i % 7)::INTEGER AS tag, 'row_' || i::VARCHAR AS label
                FROM range(50000) t(i)
            ) TO '{p}' (FORMAT PARQUET, COMPRESSION SNAPPY, ROW_GROUP_SIZE 2500);"
        ));

        let duck = run_duckdb(&format!(
            "SELECT COUNT(*), SUM(ts) FROM read_parquet('{p}') WHERE ts BETWEEN 31000 AND 33999;"
        ));
        let parts: Vec<&str> = duck.trim().split(',').collect();
        let expected_cnt: usize = parts[0].parse().unwrap();
        let expected_sum: i64 = parts[1].parse().unwrap();

        let reader: Arc<dyn ReadAt> = Arc::new(FileReadAt::open(tmp.path()).unwrap());
        let pred = ScanPredicate {
            col: 0,
            op: PredicateOp::Between {
                lo: ScalarValue::Int64(31_000),
                hi: ScalarValue::Int64(33_999),
                lo_inclusive: true,
                hi_inclusive: true,
            },
        };
        let src = ParquetSource::new(Arc::clone(&reader), None, vec![pred.clone()], None).unwrap();
        let st = src.stats();
        assert!(st.row_groups_total >= 10, "expected >=10 RGs, got {st:?}");
        assert!(
            st.row_groups_pruned * 5 >= st.row_groups_total * 4,
            "expected >=80% RG pruning, got {st:?}"
        );

        let pool = ThreadPoolExecutor::new(4);
        let batches = read_parquet_batches(reader, None, vec![pred], &pool, &NeverCancel).unwrap();
        assert_eq!(total_rows(&batches), expected_cnt);
        let got_sum: i64 = batches
            .iter()
            .map(|b| match &b.columns[0].data {
                ColumnData::FlatI64(v) => v.iter().copied().sum::<i64>(),
                _ => panic!("expected FlatI64"),
            })
            .sum();
        assert_eq!(got_sum, expected_sum);
    }

    // 2. Nested LIST / STRUCT columns cleanly return ParquetError::Unsupported.
    {
        let tmp = TempFileGuard::new("nested_unsupported");
        let p = tmp.path().to_str().unwrap();
        run_duckdb(&format!(
            "COPY (SELECT [1, 2, 3] AS arr, {{'a': 1, 'b': 'x'}} AS st FROM range(10))
             TO '{p}' (FORMAT PARQUET);"
        ));
        let reader: Arc<dyn ReadAt> = Arc::new(FileReadAt::open(tmp.path()).unwrap());
        let err = ParquetSource::new(reader, None, Vec::new(), None);
        assert!(
            matches!(err, Err(ParquetError::Unsupported(_))),
            "expected Unsupported for nested LIST/STRUCT, got {err:?}"
        );
    }
}

#[test]
fn corrupt_rle_dictionary_after_skipped_batch_returns_err() {
    // 2 columns, 2,500 rows:
    // - col 0 (`id`: REQUIRED INT64, PLAIN) = 0..2500
    // - col 1 (`tag`: REQUIRED BYTE_ARRAY UTF8, RLE_DICTIONARY) with 2 dict entries ["a", "b"],
    //   where rows 0..2048 use code 0 and rows 2048..2500 use corrupt code 5 >= dict_len (2).
    // Filtering `id >= 2048` skips batch 0 (triggering `skip_rows_in_page` on col 1) and decodes
    // batch 1; validation must reject the corrupt dictionary code cleanly with zero panic.
    let total_rows = 2500i64;
    let mut file = Vec::new();
    file.extend_from_slice(b"PAR1");

    // Column 0: PLAIN INT64 0..2500
    let col0_off = file.len() as i64;
    let mut col0_payload = Vec::with_capacity(total_rows as usize * 8);
    for i in 0..total_rows {
        col0_payload.extend_from_slice(&i.to_le_bytes());
    }
    let mut ph0 = ThriftWriter::new();
    let mut last = 0i16;
    ph0.field_i32(&mut last, 1, 0); // DATA_PAGE
    ph0.field_i32(&mut last, 2, col0_payload.len() as i32);
    ph0.field_i32(&mut last, 3, col0_payload.len() as i32);
    ph0.field(&mut last, 5, 12);
    {
        let mut dl = 0i16;
        ph0.field_i32(&mut dl, 1, total_rows as i32);
        ph0.field_i32(&mut dl, 2, 0); // PLAIN
        ph0.field_i32(&mut dl, 3, 3); // RLE
        ph0.field_i32(&mut dl, 4, 3); // RLE
        ph0.stop();
    }
    ph0.stop();
    file.extend_from_slice(&ph0.0);
    file.extend_from_slice(&col0_payload);
    let col0_total = file.len() as i64 - col0_off;

    // Column 1: DictionaryPage (2 entries: "a", "b") + RLE_DICTIONARY DataPage (2048x0, 452x5)
    let col1_dict_off = file.len() as i64;
    let mut dict_payload = Vec::new();
    for s in [b"a".as_slice(), b"b".as_slice()] {
        dict_payload.extend_from_slice(&(s.len() as u32).to_le_bytes());
        dict_payload.extend_from_slice(s);
    }
    let mut dph = ThriftWriter::new();
    let mut dlast = 0i16;
    dph.field_i32(&mut dlast, 1, 2); // DICTIONARY_PAGE
    dph.field_i32(&mut dlast, 2, dict_payload.len() as i32);
    dph.field_i32(&mut dlast, 3, dict_payload.len() as i32);
    dph.field(&mut dlast, 7, 12);
    {
        let mut dl = 0i16;
        dph.field_i32(&mut dl, 1, 2); // num_values = 2
        dph.field_i32(&mut dl, 2, 0); // PLAIN
        dph.stop();
    }
    dph.stop();
    file.extend_from_slice(&dph.0);
    file.extend_from_slice(&dict_payload);

    let col1_data_off = file.len() as i64;
    let mut rle_payload = Vec::new();
    rle_payload.push(3); // bit_width = 3 (allows codes 0..7)
    // RLE repeat run: 2048 copies of value 0
    {
        let mut tw = ThriftWriter::new();
        tw.uleb(2048 << 1);
        rle_payload.extend_from_slice(&tw.0);
        rle_payload.push(0);
    }
    // RLE repeat run: 452 copies of corrupt value 5 (>= dict_len 2!)
    {
        let mut tw = ThriftWriter::new();
        tw.uleb(452 << 1);
        rle_payload.extend_from_slice(&tw.0);
        rle_payload.push(5);
    }
    let mut ph1 = ThriftWriter::new();
    let mut p1last = 0i16;
    ph1.field_i32(&mut p1last, 1, 0); // DATA_PAGE
    ph1.field_i32(&mut p1last, 2, rle_payload.len() as i32);
    ph1.field_i32(&mut p1last, 3, rle_payload.len() as i32);
    ph1.field(&mut p1last, 5, 12);
    {
        let mut dl = 0i16;
        ph1.field_i32(&mut dl, 1, total_rows as i32);
        ph1.field_i32(&mut dl, 2, 8); // RLE_DICTIONARY
        ph1.field_i32(&mut dl, 3, 3);
        ph1.field_i32(&mut dl, 4, 3);
        ph1.stop();
    }
    ph1.stop();
    file.extend_from_slice(&ph1.0);
    file.extend_from_slice(&rle_payload);
    let col1_total = file.len() as i64 - col1_dict_off;

    // FileMetaData footer
    let mut fm = ThriftWriter::new();
    let mut flast = 0i16;
    fm.field_i32(&mut flast, 1, 2);
    fm.field(&mut flast, 2, 9);
    fm.list_hdr(12, 3);
    {
        let mut sl = 0i16;
        fm.field_bytes(&mut sl, 4, b"schema");
        fm.field_i32(&mut sl, 5, 2);
        fm.stop();
    }
    {
        let mut sl = 0i16;
        fm.field_i32(&mut sl, 1, 2); // INT64
        fm.field_i32(&mut sl, 3, 0); // REQUIRED
        fm.field_bytes(&mut sl, 4, b"id");
        fm.stop();
    }
    {
        let mut sl = 0i16;
        fm.field_i32(&mut sl, 1, 6); // BYTE_ARRAY
        fm.field_i32(&mut sl, 3, 0); // REQUIRED
        fm.field_bytes(&mut sl, 4, b"tag");
        fm.field_i32(&mut sl, 6, 0); // ConvertedType::UTF8
        fm.stop();
    }
    fm.field_i64(&mut flast, 3, total_rows);
    fm.field(&mut flast, 4, 9);
    fm.list_hdr(12, 1);
    {
        let mut rgl = 0i16;
        fm.field(&mut rgl, 1, 9);
        fm.list_hdr(12, 2);
        // ColumnChunk 0
        {
            let mut ccl = 0i16;
            fm.field_i64(&mut ccl, 2, col0_off);
            fm.field(&mut ccl, 3, 12);
            {
                let mut ml = 0i16;
                fm.field_i32(&mut ml, 1, 2);
                fm.field(&mut ml, 2, 9);
                fm.list_hdr(5, 1);
                fm.zigzag_i32(0);
                fm.field(&mut ml, 3, 9);
                fm.list_hdr(8, 1);
                fm.uleb(2);
                fm.0.extend_from_slice(b"id");
                fm.field_i32(&mut ml, 4, 0);
                fm.field_i64(&mut ml, 5, total_rows);
                fm.field_i64(&mut ml, 6, col0_total);
                fm.field_i64(&mut ml, 7, col0_total);
                fm.field_i64(&mut ml, 9, col0_off);
                fm.stop();
            }
            fm.stop();
        }
        // ColumnChunk 1
        {
            let mut ccl = 0i16;
            fm.field_i64(&mut ccl, 2, col1_dict_off);
            fm.field(&mut ccl, 3, 12);
            {
                let mut ml = 0i16;
                fm.field_i32(&mut ml, 1, 6);
                fm.field(&mut ml, 2, 9);
                fm.list_hdr(5, 2);
                fm.zigzag_i32(8);
                fm.zigzag_i32(0);
                fm.field(&mut ml, 3, 9);
                fm.list_hdr(8, 1);
                fm.uleb(3);
                fm.0.extend_from_slice(b"tag");
                fm.field_i32(&mut ml, 4, 0);
                fm.field_i64(&mut ml, 5, total_rows);
                fm.field_i64(&mut ml, 6, col1_total);
                fm.field_i64(&mut ml, 7, col1_total);
                fm.field_i64(&mut ml, 9, col1_data_off);
                fm.field_i64(&mut ml, 11, col1_dict_off);
                fm.stop();
            }
            fm.stop();
        }
        fm.field_i64(&mut rgl, 2, col0_total + col1_total);
        fm.field_i64(&mut rgl, 3, total_rows);
        fm.stop();
    }
    fm.stop();
    let footer_len = fm.0.len() as u32;
    file.extend_from_slice(&fm.0);
    file.extend_from_slice(&footer_len.to_le_bytes());
    file.extend_from_slice(b"PAR1");

    let reader: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::from_vec(file));
    let pred = ScanPredicate {
        col: 0,
        op: PredicateOp::Cmp(CmpOp::Ge, ScalarValue::Int64(2048)),
    };
    let err =
        read_parquet_batches(reader, None, vec![pred], &InlineExecutor, &NeverCancel).unwrap_err();
    assert!(
        matches!(err, ParquetError::Corrupt(_)),
        "expected Corrupt on OOB dictionary code after skip, got {err:?}"
    );
}

#[test]
fn malicious_i32_max_num_values_returns_err_cleanly() {
    fn build_single_col_file(page_header: &[u8], page_payload: &[u8], is_dict: bool) -> Vec<u8> {
        let mut file = Vec::new();
        file.extend_from_slice(b"PAR1");
        let off = file.len() as i64;
        file.extend_from_slice(page_header);
        file.extend_from_slice(page_payload);
        let total = file.len() as i64 - off;

        let mut fm = ThriftWriter::new();
        let mut flast = 0i16;
        fm.field_i32(&mut flast, 1, 2);
        fm.field(&mut flast, 2, 9);
        fm.list_hdr(12, 2);
        {
            let mut sl = 0i16;
            fm.field_bytes(&mut sl, 4, b"schema");
            fm.field_i32(&mut sl, 5, 1);
            fm.stop();
        }
        {
            let mut sl = 0i16;
            fm.field_i32(&mut sl, 1, 1); // INT32
            fm.field_i32(&mut sl, 3, 1); // OPTIONAL
            fm.field_bytes(&mut sl, 4, b"x");
            fm.stop();
        }
        fm.field_i64(&mut flast, 3, 1);
        fm.field(&mut flast, 4, 9);
        fm.list_hdr(12, 1);
        {
            let mut rgl = 0i16;
            fm.field(&mut rgl, 1, 9);
            fm.list_hdr(12, 1);
            {
                let mut ccl = 0i16;
                fm.field_i64(&mut ccl, 2, off);
                fm.field(&mut ccl, 3, 12);
                {
                    let mut ml = 0i16;
                    fm.field_i32(&mut ml, 1, 1);
                    fm.field(&mut ml, 2, 9);
                    fm.list_hdr(5, 1);
                    fm.zigzag_i32(0);
                    fm.field(&mut ml, 3, 9);
                    fm.list_hdr(8, 1);
                    fm.uleb(1);
                    fm.0.push(b'x');
                    fm.field_i32(&mut ml, 4, 0);
                    fm.field_i64(&mut ml, 5, 1);
                    fm.field_i64(&mut ml, 6, total);
                    fm.field_i64(&mut ml, 7, total);
                    fm.field_i64(&mut ml, 9, off);
                    if is_dict {
                        fm.field_i64(&mut ml, 11, off);
                    }
                    fm.stop();
                }
                fm.stop();
            }
            fm.field_i64(&mut rgl, 2, total);
            fm.field_i64(&mut rgl, 3, 1);
            fm.stop();
        }
        fm.stop();
        let footer_len = fm.0.len() as u32;
        file.extend_from_slice(&fm.0);
        file.extend_from_slice(&footer_len.to_le_bytes());
        file.extend_from_slice(b"PAR1");
        file
    }

    // 1. Malicious DataPage with num_values = i32::MAX (must not abort with OOM).
    let payload = [4u8, 0, 0, 0, 0x03, 0xAA, 0, 0, 0, 0, 0, 0];
    let mut dph = ThriftWriter::new();
    let mut last = 0i16;
    dph.field_i32(&mut last, 1, 0); // DATA_PAGE
    dph.field_i32(&mut last, 2, payload.len() as i32);
    dph.field_i32(&mut last, 3, payload.len() as i32);
    dph.field(&mut last, 5, 12);
    {
        let mut dl = 0i16;
        dph.field_i32(&mut dl, 1, i32::MAX);
        dph.field_i32(&mut dl, 2, 0); // PLAIN
        dph.field_i32(&mut dl, 3, 3); // RLE
        dph.field_i32(&mut dl, 4, 3); // RLE
        dph.stop();
    }
    dph.stop();
    let bad_data = build_single_col_file(&dph.0, &payload, false);
    let r1: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::from_vec(bad_data));
    let e1 = read_parquet_batches(r1, None, Vec::new(), &InlineExecutor, &NeverCancel).unwrap_err();
    assert!(
        matches!(e1, ParquetError::OutOfMemory | ParquetError::Corrupt(_)),
        "expected OutOfMemory or Corrupt for i32::MAX DataPage, got {e1:?}"
    );

    // 2. Malicious DictionaryPage with num_values = i32::MAX (must not abort with OOM).
    let dict_payload = [0u8; 8];
    let mut dict_hdr = ThriftWriter::new();
    let mut dlast = 0i16;
    dict_hdr.field_i32(&mut dlast, 1, 2); // DICTIONARY_PAGE
    dict_hdr.field_i32(&mut dlast, 2, dict_payload.len() as i32);
    dict_hdr.field_i32(&mut dlast, 3, dict_payload.len() as i32);
    dict_hdr.field(&mut dlast, 7, 12);
    {
        let mut dl = 0i16;
        dict_hdr.field_i32(&mut dl, 1, i32::MAX);
        dict_hdr.field_i32(&mut dl, 2, 0); // PLAIN
        dict_hdr.stop();
    }
    dict_hdr.stop();
    let bad_dict = build_single_col_file(&dict_hdr.0, &dict_payload, true);
    let r2: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::from_vec(bad_dict));
    let e2 = read_parquet_batches(r2, None, Vec::new(), &InlineExecutor, &NeverCancel).unwrap_err();
    assert!(
        matches!(e2, ParquetError::OutOfMemory | ParquetError::Corrupt(_)),
        "expected OutOfMemory or Corrupt for i32::MAX DictionaryPage, got {e2:?}"
    );
}

#[test]
fn malicious_huge_row_group_num_rows_caps_sub_morsels() {
    // Regression test for ASan fuzzer finding: a corrupt Parquet footer declaring trillions of
    // rows in a single RowGroup previously caused `split_row_ranges` to allocate millions of
    // sub-morsels and OOM inside `ParquetSource::with_options`.
    let mut file = Vec::new();
    file.extend_from_slice(b"PAR1");
    let off = file.len() as i64;
    // Minimal 1-value PLAIN INT32 DataPage (non-null, value = 42).
    let payload = [2u8, 0, 0, 0, 0x02, 0x01, 42, 0, 0, 0];
    let mut dph = ThriftWriter::new();
    let mut last = 0i16;
    dph.field_i32(&mut last, 1, 0); // DATA_PAGE
    dph.field_i32(&mut last, 2, payload.len() as i32);
    dph.field_i32(&mut last, 3, payload.len() as i32);
    dph.field(&mut last, 5, 12);
    {
        let mut dl = 0i16;
        dph.field_i32(&mut dl, 1, 1);
        dph.field_i32(&mut dl, 2, 0); // PLAIN
        dph.field_i32(&mut dl, 3, 3); // RLE
        dph.field_i32(&mut dl, 4, 3); // RLE
        dph.stop();
    }
    dph.stop();
    file.extend_from_slice(&dph.0);
    file.extend_from_slice(&payload);
    let total = file.len() as i64 - off;

    let forged_rows: i64 = 10_000_000_000_000;
    let mut fm = ThriftWriter::new();
    let mut flast = 0i16;
    fm.field_i32(&mut flast, 1, 2);
    fm.field(&mut flast, 2, 9);
    fm.list_hdr(12, 2);
    {
        let mut sl = 0i16;
        fm.field_bytes(&mut sl, 4, b"schema");
        fm.field_i32(&mut sl, 5, 1);
        fm.stop();
    }
    {
        let mut sl = 0i16;
        fm.field_i32(&mut sl, 1, 1); // INT32
        fm.field_i32(&mut sl, 3, 1); // OPTIONAL
        fm.field_bytes(&mut sl, 4, b"x");
        fm.stop();
    }
    fm.field_i64(&mut flast, 3, forged_rows);
    fm.field(&mut flast, 4, 9);
    fm.list_hdr(12, 1);
    {
        let mut rgl = 0i16;
        fm.field(&mut rgl, 1, 9);
        fm.list_hdr(12, 1);
        {
            let mut ccl = 0i16;
            fm.field_i64(&mut ccl, 2, off);
            fm.field(&mut ccl, 3, 12);
            {
                let mut ml = 0i16;
                fm.field_i32(&mut ml, 1, 1);
                fm.field(&mut ml, 2, 9);
                fm.list_hdr(5, 1);
                fm.zigzag_i32(0);
                fm.field(&mut ml, 3, 9);
                fm.list_hdr(8, 1);
                fm.uleb(1);
                fm.0.push(b'x');
                fm.field_i32(&mut ml, 4, 0);
                fm.field_i64(&mut ml, 5, forged_rows);
                fm.field_i64(&mut ml, 6, total);
                fm.field_i64(&mut ml, 7, total);
                fm.field_i64(&mut ml, 9, off);
                fm.stop();
            }
            fm.stop();
        }
        fm.field_i64(&mut rgl, 2, total);
        fm.field_i64(&mut rgl, 3, forged_rows);
        fm.stop();
    }
    fm.stop();
    let footer_len = fm.0.len() as u32;
    file.extend_from_slice(&fm.0);
    file.extend_from_slice(&footer_len.to_le_bytes());
    file.extend_from_slice(b"PAR1");

    let reader: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::from_vec(file));
    let source = ParquetSource::with_options(
        Arc::clone(&reader),
        ParquetReadOptions {
            target_parallelism: 2,
            ..ParquetReadOptions::default()
        },
    )
    .expect("opening forged row-count file must stay bounded and not OOM");
    assert!(
        source.num_morsels() <= 16,
        "sub-morsel count must be capped, got {}",
        source.num_morsels()
    );

    let err =
        read_parquet_batches(reader, None, Vec::new(), &InlineExecutor, &NeverCancel).unwrap_err();
    assert!(
        matches!(err, ParquetError::Corrupt(_)),
        "expected Corrupt when forged RowGroup runs out of page data, got {err:?}"
    );
}

#[test]
fn invalid_utf8_rejected_in_plain_and_dictionary_string_pages_but_allowed_in_binary() {
    fn build_byte_array_parquet(
        is_utf8: bool,
        dict_entries: Option<&[&[u8]]>,
        plain_entries: Option<&[&[u8]]>,
    ) -> Vec<u8> {
        let mut file = Vec::new();
        file.extend_from_slice(b"PAR1");
        let chunk_start = file.len() as i64;
        let mut dict_off = None;

        if let Some(entries) = dict_entries {
            dict_off = Some(file.len() as i64);
            let mut payload = Vec::new();
            for &e in entries {
                payload.extend_from_slice(&(e.len() as u32).to_le_bytes());
                payload.extend_from_slice(e);
            }
            let mut dh = ThriftWriter::new();
            let mut last = 0i16;
            dh.field_i32(&mut last, 1, 2); // DICTIONARY_PAGE
            dh.field_i32(&mut last, 2, payload.len() as i32);
            dh.field_i32(&mut last, 3, payload.len() as i32);
            dh.field(&mut last, 7, 12);
            {
                let mut dl = 0i16;
                dh.field_i32(&mut dl, 1, entries.len() as i32);
                dh.field_i32(&mut dl, 2, 0); // PLAIN
                dh.stop();
            }
            dh.stop();
            file.extend_from_slice(&dh.0);
            file.extend_from_slice(&payload);
        }

        let data_off = file.len() as i64;
        let num_rows: i64 = if let Some(entries) = plain_entries {
            let mut payload = Vec::new();
            for &e in entries {
                payload.extend_from_slice(&(e.len() as u32).to_le_bytes());
                payload.extend_from_slice(e);
            }
            let mut dph = ThriftWriter::new();
            let mut last = 0i16;
            dph.field_i32(&mut last, 1, 0); // DATA_PAGE
            dph.field_i32(&mut last, 2, payload.len() as i32);
            dph.field_i32(&mut last, 3, payload.len() as i32);
            dph.field(&mut last, 5, 12);
            {
                let mut dl = 0i16;
                dph.field_i32(&mut dl, 1, entries.len() as i32);
                dph.field_i32(&mut dl, 2, 0); // PLAIN
                dph.field_i32(&mut dl, 3, 3); // RLE
                dph.field_i32(&mut dl, 4, 3); // RLE
                dph.stop();
            }
            dph.stop();
            file.extend_from_slice(&dph.0);
            file.extend_from_slice(&payload);
            entries.len() as i64
        } else {
            // RLE_DICTIONARY data page referencing dict code 0 for 2 rows:
            // bit_width = 1, RLE repeat count=2 (header = 2<<1 = 4), value = 0
            let payload = [1u8, 4u8, 0u8];
            let mut dph = ThriftWriter::new();
            let mut last = 0i16;
            dph.field_i32(&mut last, 1, 0); // DATA_PAGE
            dph.field_i32(&mut last, 2, payload.len() as i32);
            dph.field_i32(&mut last, 3, payload.len() as i32);
            dph.field(&mut last, 5, 12);
            {
                let mut dl = 0i16;
                dph.field_i32(&mut dl, 1, 2);
                dph.field_i32(&mut dl, 2, 8); // RLE_DICTIONARY
                dph.field_i32(&mut dl, 3, 3); // RLE
                dph.field_i32(&mut dl, 4, 3); // RLE
                dph.stop();
            }
            dph.stop();
            file.extend_from_slice(&dph.0);
            file.extend_from_slice(&payload);
            2
        };

        let total = file.len() as i64 - chunk_start;
        let mut fm = ThriftWriter::new();
        let mut flast = 0i16;
        fm.field_i32(&mut flast, 1, 2);
        fm.field(&mut flast, 2, 9);
        fm.list_hdr(12, 2);
        {
            let mut sl = 0i16;
            fm.field_bytes(&mut sl, 4, b"schema");
            fm.field_i32(&mut sl, 5, 1);
            fm.stop();
        }
        {
            let mut sl = 0i16;
            fm.field_i32(&mut sl, 1, 6); // BYTE_ARRAY
            fm.field_i32(&mut sl, 3, 0); // REQUIRED
            fm.field_bytes(&mut sl, 4, b"s");
            if is_utf8 {
                fm.field_i32(&mut sl, 6, 0); // ConvertedType::UTF8
                fm.field(&mut sl, 10, 12); // LogicalType::String
                {
                    let mut ll = 0i16;
                    fm.field(&mut ll, 1, 12);
                    fm.stop(); // empty StringType struct
                    fm.stop(); // end LogicalType union
                }
            }
            fm.stop();
        }
        fm.field_i64(&mut flast, 3, num_rows);
        fm.field(&mut flast, 4, 9);
        fm.list_hdr(12, 1);
        {
            let mut rgl = 0i16;
            fm.field(&mut rgl, 1, 9);
            fm.list_hdr(12, 1);
            {
                let mut ccl = 0i16;
                fm.field_i64(&mut ccl, 2, chunk_start);
                fm.field(&mut ccl, 3, 12);
                {
                    let mut ml = 0i16;
                    fm.field_i32(&mut ml, 1, 6); // BYTE_ARRAY
                    fm.field(&mut ml, 2, 9);
                    fm.list_hdr(5, 1);
                    fm.zigzag_i32(if dict_off.is_some() { 8 } else { 0 });
                    fm.field(&mut ml, 3, 9);
                    fm.list_hdr(8, 1);
                    fm.uleb(1);
                    fm.0.push(b's');
                    fm.field_i32(&mut ml, 4, 0); // UNCOMPRESSED
                    fm.field_i64(&mut ml, 5, num_rows);
                    fm.field_i64(&mut ml, 6, total);
                    fm.field_i64(&mut ml, 7, total);
                    fm.field_i64(&mut ml, 9, data_off);
                    if let Some(doff) = dict_off {
                        fm.field_i64(&mut ml, 11, doff);
                    }
                    fm.stop();
                }
                fm.stop();
            }
            fm.field_i64(&mut rgl, 2, total);
            fm.field_i64(&mut rgl, 3, num_rows);
            fm.stop();
        }
        fm.stop();
        let footer_len = fm.0.len() as u32;
        file.extend_from_slice(&fm.0);
        file.extend_from_slice(&footer_len.to_le_bytes());
        file.extend_from_slice(b"PAR1");
        file
    }

    let bad_slices: &[&[&[u8]]] = &[
        &[b"good", &[0xFF, 0xFE]],
        &[b"good", &[0xED, 0xA0, 0x80]], // UTF-16 surrogate
        &[&[0xC3], &[0xA9]],             // split multi-byte sequence across adjacent rows
    ];

    for &entries in bad_slices {
        // 1. PLAIN STRING page MUST reject invalid UTF-8.
        let plain_utf8 = build_byte_array_parquet(true, None, Some(entries));
        let r1: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::from_vec(plain_utf8));
        let err1 =
            read_parquet_batches(r1, None, Vec::new(), &InlineExecutor, &NeverCancel).unwrap_err();
        assert!(
            matches!(err1, ParquetError::Corrupt(_)),
            "PLAIN STRING must reject invalid UTF-8 {entries:?}, got {err1:?}"
        );

        // 2. DICTIONARY STRING page MUST reject invalid UTF-8 even if the invalid entry is unused.
        let dict_utf8 = build_byte_array_parquet(true, Some(entries), None);
        let r2: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::from_vec(dict_utf8));
        let err2 =
            read_parquet_batches(r2, None, Vec::new(), &InlineExecutor, &NeverCancel).unwrap_err();
        assert!(
            matches!(err2, ParquetError::Corrupt(_)),
            "DICT STRING must reject invalid UTF-8 {entries:?}, got {err2:?}"
        );

        // 3. Raw BINARY column with the exact same bytes MUST succeed.
        let plain_bin = build_byte_array_parquet(false, None, Some(entries));
        let r3: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::from_vec(plain_bin));
        let batches =
            read_parquet_batches(r3, None, Vec::new(), &InlineExecutor, &NeverCancel).unwrap();
        assert_eq!(total_rows(&batches), entries.len());
    }
}

#[test]
fn dictionary_state_caches_arc_column_vector_across_batches() {
    use stury::model::columnar::{ColumnData, VectorBatch};

    // Build a 1-column RLE_DICTIONARY UTF-8 Parquet file with 6,000 rows (> 2 batches of 2,048).
    let num_rows = 6_000usize;
    let dict_entries: &[&[u8]] = &[
        b"alpha_long_dict_entry_000",
        b"beta_long_dict_entry_0001",
        b"gamma_long_dict_entry_002",
    ];
    let mut dict_payload = Vec::new();
    for &e in dict_entries {
        dict_payload.extend_from_slice(&(e.len() as u32).to_le_bytes());
        dict_payload.extend_from_slice(e);
    }

    // RLE_DICTIONARY data page: bit_width = 2, single repeat run of value 1 for `num_rows` rows.
    let mut data_payload = Vec::new();
    data_payload.push(2u8); // bit_width = 2
    let mut hdr = (num_rows as u64) << 1; // RLE run header (LSB 0 = repeat)
    loop {
        let mut b = (hdr & 0x7F) as u8;
        hdr >>= 7;
        if hdr != 0 {
            b |= 0x80;
        }
        data_payload.push(b);
        if hdr == 0 {
            break;
        }
    }
    data_payload.push(1u8); // repeated value = dict code 1

    let mut file = Vec::new();
    file.extend_from_slice(b"PAR1");
    let dict_off = file.len() as i64;
    let mut dh = ThriftWriter::new();
    let mut last = 0i16;
    dh.field_i32(&mut last, 1, 2); // DICTIONARY_PAGE
    dh.field_i32(&mut last, 2, dict_payload.len() as i32);
    dh.field_i32(&mut last, 3, dict_payload.len() as i32);
    dh.field(&mut last, 7, 12);
    {
        let mut dl = 0i16;
        dh.field_i32(&mut dl, 1, dict_entries.len() as i32);
        dh.field_i32(&mut dl, 2, 0);
        dh.stop();
    }
    dh.stop();
    file.extend_from_slice(&dh.0);
    file.extend_from_slice(&dict_payload);

    let data_off = file.len() as i64;
    let mut dph = ThriftWriter::new();
    let mut last = 0i16;
    dph.field_i32(&mut last, 1, 0); // DATA_PAGE
    dph.field_i32(&mut last, 2, data_payload.len() as i32);
    dph.field_i32(&mut last, 3, data_payload.len() as i32);
    dph.field(&mut last, 5, 12);
    {
        let mut dl = 0i16;
        dph.field_i32(&mut dl, 1, num_rows as i32);
        dph.field_i32(&mut dl, 2, 8); // RLE_DICTIONARY
        dph.field_i32(&mut dl, 3, 3);
        dph.field_i32(&mut dl, 4, 3);
        dph.stop();
    }
    dph.stop();
    file.extend_from_slice(&dph.0);
    file.extend_from_slice(&data_payload);

    let total = file.len() as i64 - dict_off;
    let mut fm = ThriftWriter::new();
    let mut flast = 0i16;
    fm.field_i32(&mut flast, 1, 2);
    fm.field(&mut flast, 2, 9);
    fm.list_hdr(12, 2);
    {
        let mut sl = 0i16;
        fm.field_bytes(&mut sl, 4, b"schema");
        fm.field_i32(&mut sl, 5, 1);
        fm.stop();
    }
    {
        let mut sl = 0i16;
        fm.field_i32(&mut sl, 1, 6); // BYTE_ARRAY
        fm.field_i32(&mut sl, 3, 0); // REQUIRED
        fm.field_bytes(&mut sl, 4, b"tag");
        fm.field_i32(&mut sl, 6, 0); // UTF8
        fm.stop();
    }
    fm.field_i64(&mut flast, 3, num_rows as i64);
    fm.field(&mut flast, 4, 9);
    fm.list_hdr(12, 1);
    {
        let mut rgl = 0i16;
        fm.field(&mut rgl, 1, 9);
        fm.list_hdr(12, 1);
        {
            let mut ccl = 0i16;
            fm.field_i64(&mut ccl, 2, dict_off);
            fm.field(&mut ccl, 3, 12);
            {
                let mut ml = 0i16;
                fm.field_i32(&mut ml, 1, 6);
                fm.field(&mut ml, 2, 9);
                fm.list_hdr(5, 1);
                fm.zigzag_i32(8);
                fm.field(&mut ml, 3, 9);
                fm.list_hdr(8, 1);
                fm.uleb(3);
                fm.0.extend_from_slice(b"tag");
                fm.field_i32(&mut ml, 4, 0);
                fm.field_i64(&mut ml, 5, num_rows as i64);
                fm.field_i64(&mut ml, 6, total);
                fm.field_i64(&mut ml, 7, total);
                fm.field_i64(&mut ml, 9, data_off);
                fm.field_i64(&mut ml, 11, dict_off);
                fm.stop();
            }
            fm.stop();
        }
        fm.field_i64(&mut rgl, 2, total);
        fm.field_i64(&mut rgl, 3, num_rows as i64);
        fm.stop();
    }
    fm.stop();
    let footer_len = fm.0.len() as u32;
    file.extend_from_slice(&fm.0);
    file.extend_from_slice(&footer_len.to_le_bytes());
    file.extend_from_slice(b"PAR1");

    let reader: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::from_vec(file));
    let src = ParquetSource::new(reader, None, Vec::new(), None).unwrap();
    let mut m = src.claim_morsel().unwrap();
    let mut st = src.new_worker_state();
    let schema = src.logical_schema();
    let mut dict_arcs = Vec::new();
    let mut rows = 0usize;
    loop {
        let mut batch = VectorBatch::new_with_schema(&schema, 2048);
        if !src.next_batch(&mut m, &mut st, &mut batch).unwrap() {
            break;
        }
        rows += batch.len();
        match &batch.columns[0].data {
            ColumnData::Dictionary { values, .. } => dict_arcs.push(Arc::clone(values)),
            other => panic!("expected Dictionary column, got {other:?}"),
        }
    }
    assert_eq!(rows, num_rows);
    assert_eq!(dict_arcs.len(), 3);
    assert!(Arc::ptr_eq(&dict_arcs[0], &dict_arcs[1]));
    assert!(Arc::ptr_eq(&dict_arcs[1], &dict_arcs[2]));
}

#[test]
fn runtime_row_group_stats_retained_without_static_predicates_and_prunes_before_io() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use stury::model::columnar::VectorBatch;

    // Build a 2-row-group INT64 Parquet file: RG0 has [10, 20], RG1 has [100, 200].
    let mut file = Vec::new();
    file.extend_from_slice(b"PAR1");
    let mut rg_info = Vec::new();
    for &(v0, v1) in &[(10i64, 20i64), (100i64, 200i64)] {
        let off = file.len() as i64;
        let mut payload = Vec::new();
        payload.extend_from_slice(&v0.to_le_bytes());
        payload.extend_from_slice(&v1.to_le_bytes());
        let mut dph = ThriftWriter::new();
        let mut last = 0i16;
        dph.field_i32(&mut last, 1, 0);
        dph.field_i32(&mut last, 2, payload.len() as i32);
        dph.field_i32(&mut last, 3, payload.len() as i32);
        dph.field(&mut last, 5, 12);
        {
            let mut dl = 0i16;
            dph.field_i32(&mut dl, 1, 2);
            dph.field_i32(&mut dl, 2, 0);
            dph.field_i32(&mut dl, 3, 3);
            dph.field_i32(&mut dl, 4, 3);
            dph.stop();
        }
        dph.stop();
        file.extend_from_slice(&dph.0);
        file.extend_from_slice(&payload);
        let sz = file.len() as i64 - off;
        rg_info.push((off, sz, v0, v1));
    }

    let mut fm = ThriftWriter::new();
    let mut flast = 0i16;
    fm.field_i32(&mut flast, 1, 2);
    fm.field(&mut flast, 2, 9);
    fm.list_hdr(12, 2);
    {
        let mut sl = 0i16;
        fm.field_bytes(&mut sl, 4, b"schema");
        fm.field_i32(&mut sl, 5, 1);
        fm.stop();
    }
    {
        let mut sl = 0i16;
        fm.field_i32(&mut sl, 1, 2); // INT64
        fm.field_i32(&mut sl, 3, 0); // REQUIRED
        fm.field_bytes(&mut sl, 4, b"k");
        fm.stop();
    }
    fm.field_i64(&mut flast, 3, 4);
    fm.field(&mut flast, 4, 9);
    fm.list_hdr(12, 2);
    for &(off, sz, lo, hi) in &rg_info {
        let mut rgl = 0i16;
        fm.field(&mut rgl, 1, 9);
        fm.list_hdr(12, 1);
        {
            let mut ccl = 0i16;
            fm.field_i64(&mut ccl, 2, off);
            fm.field(&mut ccl, 3, 12);
            {
                let mut ml = 0i16;
                fm.field_i32(&mut ml, 1, 2); // INT64
                fm.field(&mut ml, 2, 9);
                fm.list_hdr(5, 1);
                fm.zigzag_i32(0);
                fm.field(&mut ml, 3, 9);
                fm.list_hdr(8, 1);
                fm.uleb(1);
                fm.0.push(b'k');
                fm.field_i32(&mut ml, 4, 0);
                fm.field_i64(&mut ml, 5, 2);
                fm.field_i64(&mut ml, 6, sz);
                fm.field_i64(&mut ml, 7, sz);
                fm.field_i64(&mut ml, 9, off);
                fm.field(&mut ml, 12, 12); // Statistics
                {
                    let mut st = 0i16;
                    fm.field_i64(&mut st, 3, 0); // null_count = 0
                    fm.field_bytes(&mut st, 5, &hi.to_le_bytes()); // max_value
                    fm.field_bytes(&mut st, 6, &lo.to_le_bytes()); // min_value
                    fm.stop();
                }
                fm.stop();
            }
            fm.stop();
        }
        fm.field_i64(&mut rgl, 2, sz);
        fm.field_i64(&mut rgl, 3, 2);
        fm.stop();
    }
    fm.stop();
    let footer_len = fm.0.len() as u32;
    file.extend_from_slice(&fm.0);
    file.extend_from_slice(&footer_len.to_le_bytes());
    file.extend_from_slice(b"PAR1");

    struct TrackedReadAt {
        data: Vec<u8>,
        rg0_reads: AtomicUsize,
        rg0_end: u64,
    }
    impl ReadAt for TrackedReadAt {
        fn len(&self) -> u64 {
            self.data.len() as u64
        }
        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
            // Note: footer read checks tail + 4-byte magic at offset 0; page reads touch >= 4.
            if offset >= 4 && offset < self.rg0_end {
                self.rg0_reads.fetch_add(1, Ordering::Relaxed);
            }
            let s = usize::try_from(offset).map_err(|_| IoError::UnexpectedEof)?;
            let e = s.checked_add(buf.len()).ok_or(IoError::UnexpectedEof)?;
            buf.copy_from_slice(self.data.get(s..e).ok_or(IoError::UnexpectedEof)?);
            Ok(())
        }
    }

    let tracked = Arc::new(TrackedReadAt {
        data: file,
        rg0_reads: AtomicUsize::new(0),
        rg0_end: (rg_info[0].0 + rg_info[0].1) as u64,
    });
    // Open with EMPTY static predicates — stats MUST still be retained!
    let src = ParquetSource::new(
        Arc::clone(&tracked) as Arc<dyn ReadAt>,
        None,
        Vec::new(),
        None,
    )
    .unwrap();
    let st0 = src
        .row_group_column_stats(0, 0)
        .expect("RG0 stats retained");
    assert_eq!(st0.min, Some(ScalarValue::Int64(10)));
    assert_eq!(st0.max, Some(ScalarValue::Int64(20)));
    assert_eq!(st0.null_count, Some(0));
    assert_eq!(st0.row_count, 2);

    let runtime_pred = [ScanPredicate {
        col: 0,
        op: PredicateOp::Cmp(CmpOp::Ge, ScalarValue::Int64(100)),
    }];
    assert!(!src.row_group_may_match(0, &runtime_pred));
    assert!(src.row_group_may_match(1, &runtime_pred));

    tracked.rg0_reads.store(0, Ordering::SeqCst);
    let mut ws = src.new_worker_state();
    let schema = src.logical_schema();
    let mut out = VectorBatch::new_with_schema(&schema, 16);
    let mut m = src
        .claim_morsel_with_filter(&runtime_pred)
        .expect("RG1 survives");
    assert_eq!(m.row_group_idx(), 1);
    assert!(src.claim_morsel_with_filter(&runtime_pred).is_none());
    assert!(src.next_batch(&mut m, &mut ws, &mut out).unwrap());
    assert_eq!(
        collect_rows(&[out]),
        vec![vec![ScalarValue::Int64(100)], vec![ScalarValue::Int64(200)]]
    );
    assert_eq!(
        tracked.rg0_reads.load(Ordering::SeqCst),
        0,
        "pruned RG0 must never be read from ReadAt"
    );
}

#[test]
fn data_page_v2_does_not_blindly_trust_num_nulls_zero_when_def_levels_present() {
    fn build_v2_int32_page(
        num_values: i32,
        header_num_nulls: i32,
        def_levels: &[u8],
        non_null_vals: &[i32],
    ) -> Vec<u8> {
        let mut payload = Vec::new();
        payload.extend_from_slice(def_levels);
        for &v in non_null_vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }

        let mut file = Vec::new();
        file.extend_from_slice(b"PAR1");
        let off = file.len() as i64;
        let mut dph = ThriftWriter::new();
        let mut last = 0i16;
        dph.field_i32(&mut last, 1, 3); // DATA_PAGE_V2
        dph.field_i32(&mut last, 2, payload.len() as i32);
        dph.field_i32(&mut last, 3, payload.len() as i32);
        dph.field(&mut last, 8, 12); // DataPageHeaderV2
        {
            let mut h2 = 0i16;
            dph.field_i32(&mut h2, 1, num_values);
            dph.field_i32(&mut h2, 2, header_num_nulls);
            dph.field_i32(&mut h2, 3, num_values);
            dph.field_i32(&mut h2, 4, 0); // PLAIN
            dph.field_i32(&mut h2, 5, def_levels.len() as i32);
            dph.field_i32(&mut h2, 6, 0); // rep_len = 0
            dph.field(&mut h2, 7, 2); // is_compressed = false (CT_BOOL_FALSE)
            dph.stop();
        }
        dph.stop();
        file.extend_from_slice(&dph.0);
        file.extend_from_slice(&payload);
        let sz = file.len() as i64 - off;

        let mut fm = ThriftWriter::new();
        let mut flast = 0i16;
        fm.field_i32(&mut flast, 1, 2);
        fm.field(&mut flast, 2, 9);
        fm.list_hdr(12, 2);
        {
            let mut sl = 0i16;
            fm.field_bytes(&mut sl, 4, b"schema");
            fm.field_i32(&mut sl, 5, 1);
            fm.stop();
        }
        {
            let mut sl = 0i16;
            fm.field_i32(&mut sl, 1, 1); // INT32
            fm.field_i32(&mut sl, 3, 1); // OPTIONAL (max_def_level = 1)
            fm.field_bytes(&mut sl, 4, b"x");
            fm.stop();
        }
        fm.field_i64(&mut flast, 3, i64::from(num_values));
        fm.field(&mut flast, 4, 9);
        fm.list_hdr(12, 1);
        {
            let mut rgl = 0i16;
            fm.field(&mut rgl, 1, 9);
            fm.list_hdr(12, 1);
            {
                let mut ccl = 0i16;
                fm.field_i64(&mut ccl, 2, off);
                fm.field(&mut ccl, 3, 12);
                {
                    let mut ml = 0i16;
                    fm.field_i32(&mut ml, 1, 1); // INT32
                    fm.field(&mut ml, 2, 9);
                    fm.list_hdr(5, 1);
                    fm.zigzag_i32(0);
                    fm.field(&mut ml, 3, 9);
                    fm.list_hdr(8, 1);
                    fm.uleb(1);
                    fm.0.push(b'x');
                    fm.field_i32(&mut ml, 4, 0);
                    fm.field_i64(&mut ml, 5, i64::from(num_values));
                    fm.field_i64(&mut ml, 6, sz);
                    fm.field_i64(&mut ml, 7, sz);
                    fm.field_i64(&mut ml, 9, off);
                    fm.stop();
                }
                fm.stop();
            }
            fm.field_i64(&mut rgl, 2, sz);
            fm.field_i64(&mut rgl, 3, i64::from(num_values));
            fm.stop();
        }
        fm.stop();
        let footer_len = fm.0.len() as u32;
        file.extend_from_slice(&fm.0);
        file.extend_from_slice(&footer_len.to_le_bytes());
        file.extend_from_slice(b"PAR1");
        file
    }

    // 1. Lying header claims `num_nulls = 0`, while bit-packed def_levels encode `[1, 0, 1, 0]`
    //    (header = (1 << 1) | 1 = 3 for 1 group of 8 bits, byte = 0b0000_0101 = 0x05) with only
    //    2 non-null values `[10, 30]`. Must decode exact nulls safely rather than failing or reading OOB.
    let lying = build_v2_int32_page(4, 0, &[0x03, 0x05], &[10, 30]);
    let batches = read_parquet_batches(
        Arc::new(OwnedReadAt::from_vec(lying)),
        None,
        Vec::new(),
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(
        collect_rows(&batches),
        vec![
            vec![ScalarValue::Int32(10)],
            vec![ScalarValue::Null],
            vec![ScalarValue::Int32(30)],
            vec![ScalarValue::Null],
        ]
    );

    // 2. Lying header claims `num_nulls = 0` with corrupt/truncated def_levels -> Corrupt error.
    let corrupt_def = build_v2_int32_page(4, 0, &[0x03], &[10, 20, 30, 40]);
    let err = read_parquet_batches(
        Arc::new(OwnedReadAt::from_vec(corrupt_def)),
        None,
        Vec::new(),
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap_err();
    assert!(matches!(err, ParquetError::Corrupt(_)));

    // 3. Header claims `num_nulls = 2` with empty def_levels (`def_len == 0`) -> Corrupt error.
    let missing_def = build_v2_int32_page(4, 2, &[], &[10, 20]);
    let err2 = read_parquet_batches(
        Arc::new(OwnedReadAt::from_vec(missing_def)),
        None,
        Vec::new(),
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap_err();
    assert!(matches!(err2, ParquetError::Corrupt(_)));
}

#[test]
fn dict_column_honors_dynamic_predicate_and_float_between_excludes_nan() {
    // 1. Dictionary-encoded UTF-8 column ["a", "b", "c"] (3 rows: codes 0, 1, 2) with BOTH
    //    a static predicate (`s >= "a"`) and a `DynamicFilterSlot::publish` predicate (`s == "b"`)
    //    published before `init_morsel`.
    let dict_entries: [&[u8]; 3] = [b"a", b"b", b"c"];
    let mut dict_file = Vec::new();
    dict_file.extend_from_slice(b"PAR1");
    let dict_off = dict_file.len() as i64;
    let mut dict_payload = Vec::new();
    for &e in &dict_entries {
        dict_payload.extend_from_slice(&(e.len() as u32).to_le_bytes());
        dict_payload.extend_from_slice(e);
    }
    let mut dh = ThriftWriter::new();
    let mut dl = 0i16;
    dh.field_i32(&mut dl, 1, 2); // DICTIONARY_PAGE
    dh.field_i32(&mut dl, 2, dict_payload.len() as i32);
    dh.field_i32(&mut dl, 3, dict_payload.len() as i32);
    dh.field(&mut dl, 7, 12);
    {
        let mut inner = 0i16;
        dh.field_i32(&mut inner, 1, dict_entries.len() as i32);
        dh.field_i32(&mut inner, 2, 0); // PLAIN
        dh.stop();
    }
    dh.stop();
    dict_file.extend_from_slice(&dh.0);
    dict_file.extend_from_slice(&dict_payload);

    // RLE_DICTIONARY data page: bit_width=2, 1 bit-packed group of 8 values [0, 1, 2, 0, ...]:
    // header = (1 << 1) | 1 = 3; packed 2-bit codes for [0, 1, 2, 0] = 0b00_10_01_00 = 0x24, 0x00.
    let data_off = dict_file.len() as i64;
    let data_payload = [2u8, 3u8, 0x24u8, 0x00u8];
    let mut dph = ThriftWriter::new();
    let mut pl = 0i16;
    dph.field_i32(&mut pl, 1, 0); // DATA_PAGE
    dph.field_i32(&mut pl, 2, data_payload.len() as i32);
    dph.field_i32(&mut pl, 3, data_payload.len() as i32);
    dph.field(&mut pl, 5, 12);
    {
        let mut inner = 0i16;
        dph.field_i32(&mut inner, 1, 3);
        dph.field_i32(&mut inner, 2, 8); // RLE_DICTIONARY
        dph.field_i32(&mut inner, 3, 3);
        dph.field_i32(&mut inner, 4, 3);
        dph.stop();
    }
    dph.stop();
    dict_file.extend_from_slice(&dph.0);
    dict_file.extend_from_slice(&data_payload);
    let total = dict_file.len() as i64 - dict_off;

    let mut fm = ThriftWriter::new();
    let mut fl = 0i16;
    fm.field_i32(&mut fl, 1, 2);
    fm.field(&mut fl, 2, 9);
    fm.list_hdr(12, 2);
    {
        let mut sl = 0i16;
        fm.field_bytes(&mut sl, 4, b"schema");
        fm.field_i32(&mut sl, 5, 1);
        fm.stop();
    }
    {
        let mut sl = 0i16;
        fm.field_i32(&mut sl, 1, 6); // BYTE_ARRAY
        fm.field_i32(&mut sl, 3, 0); // REQUIRED
        fm.field_bytes(&mut sl, 4, b"s");
        fm.field_i32(&mut sl, 6, 0); // UTF8
        fm.stop();
    }
    fm.field_i64(&mut fl, 3, 3);
    fm.field(&mut fl, 4, 9);
    fm.list_hdr(12, 1);
    {
        let mut rgl = 0i16;
        fm.field(&mut rgl, 1, 9);
        fm.list_hdr(12, 1);
        {
            let mut ccl = 0i16;
            fm.field_i64(&mut ccl, 2, dict_off);
            fm.field(&mut ccl, 3, 12);
            {
                let mut ml = 0i16;
                fm.field_i32(&mut ml, 1, 6);
                fm.field(&mut ml, 2, 9);
                fm.list_hdr(5, 1);
                fm.zigzag_i32(8);
                fm.field(&mut ml, 3, 9);
                fm.list_hdr(8, 1);
                fm.uleb(1);
                fm.0.push(b's');
                fm.field_i32(&mut ml, 4, 0);
                fm.field_i64(&mut ml, 5, 3);
                fm.field_i64(&mut ml, 6, total);
                fm.field_i64(&mut ml, 7, total);
                fm.field_i64(&mut ml, 9, data_off);
                fm.field_i64(&mut ml, 11, dict_off);
                fm.stop();
            }
            fm.stop();
        }
        fm.field_i64(&mut rgl, 2, total);
        fm.field_i64(&mut rgl, 3, 3);
        fm.stop();
    }
    fm.stop();
    let flen = fm.0.len() as u32;
    dict_file.extend_from_slice(&fm.0);
    dict_file.extend_from_slice(&flen.to_le_bytes());
    dict_file.extend_from_slice(b"PAR1");

    let slot = Arc::new(DynamicFilterSlot::new());
    slot.publish(Arc::new(ColumnPredicate::new(vec![ScanPredicate {
        col: 0,
        op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Utf8("b".into())),
    }])));
    let src = ParquetSource::with_options(
        Arc::new(OwnedReadAt::from_vec(dict_file.clone())),
        ParquetReadOptions {
            predicates: vec![ScanPredicate {
                col: 0,
                op: PredicateOp::Cmp(CmpOp::Ge, ScalarValue::Utf8("a".into())),
            }],
            dynamic_filter: Some(Arc::clone(&slot)),
            ..Default::default()
        },
    )
    .unwrap();
    let mut state = src.new_worker_state();
    let mut out = VectorBatch::new_with_schema(&src.logical_schema(), BATCH_SIZE);
    let mut morsel = src.claim_morsel().unwrap();
    let mut got = Vec::new();
    while src.next_batch(&mut morsel, &mut state, &mut out).unwrap() {
        for r in 0..out.len() {
            got.push(out.columns[0].slice_row_typed_scalar(r));
        }
    }
    assert_eq!(got, vec![ScalarValue::Utf8("b".into())]);

    // 2. Float64 column with [1.0, NaN, 5.0] and Parquet stats min=1.0, max=5.0, null_count=0:
    //    `Between { lo: 0.0, hi: 10.0 }` must NOT be treated as tautological, so NaN is filtered.
    let mut dbl_file = Vec::new();
    dbl_file.extend_from_slice(b"PAR1");
    let dbl_off = dbl_file.len() as i64;
    let mut dbl_payload = Vec::new();
    for v in [1.0f64, f64::NAN, 5.0f64] {
        dbl_payload.extend_from_slice(&v.to_le_bytes());
    }
    let mut ph = ThriftWriter::new();
    let mut l = 0i16;
    ph.field_i32(&mut l, 1, 0);
    ph.field_i32(&mut l, 2, dbl_payload.len() as i32);
    ph.field_i32(&mut l, 3, dbl_payload.len() as i32);
    ph.field(&mut l, 5, 12);
    {
        let mut inner = 0i16;
        ph.field_i32(&mut inner, 1, 3);
        ph.field_i32(&mut inner, 2, 0); // PLAIN
        ph.field_i32(&mut inner, 3, 3);
        ph.field_i32(&mut inner, 4, 3);
        ph.stop();
    }
    ph.stop();
    dbl_file.extend_from_slice(&ph.0);
    dbl_file.extend_from_slice(&dbl_payload);
    let dbl_total = dbl_file.len() as i64 - dbl_off;

    let mut fm = ThriftWriter::new();
    let mut fl = 0i16;
    fm.field_i32(&mut fl, 1, 2);
    fm.field(&mut fl, 2, 9);
    fm.list_hdr(12, 2);
    {
        let mut sl = 0i16;
        fm.field_bytes(&mut sl, 4, b"schema");
        fm.field_i32(&mut sl, 5, 1);
        fm.stop();
    }
    {
        let mut sl = 0i16;
        fm.field_i32(&mut sl, 1, 5); // DOUBLE
        fm.field_i32(&mut sl, 3, 0); // REQUIRED
        fm.field_bytes(&mut sl, 4, b"x");
        fm.stop();
    }
    fm.field_i64(&mut fl, 3, 3);
    fm.field(&mut fl, 4, 9);
    fm.list_hdr(12, 1);
    {
        let mut rgl = 0i16;
        fm.field(&mut rgl, 1, 9);
        fm.list_hdr(12, 1);
        {
            let mut ccl = 0i16;
            fm.field_i64(&mut ccl, 2, dbl_off);
            fm.field(&mut ccl, 3, 12);
            {
                let mut ml = 0i16;
                fm.field_i32(&mut ml, 1, 5); // DOUBLE
                fm.field(&mut ml, 2, 9);
                fm.list_hdr(5, 1);
                fm.zigzag_i32(0);
                fm.field(&mut ml, 3, 9);
                fm.list_hdr(8, 1);
                fm.uleb(1);
                fm.0.push(b'x');
                fm.field_i32(&mut ml, 4, 0);
                fm.field_i64(&mut ml, 5, 3);
                fm.field_i64(&mut ml, 6, dbl_total);
                fm.field_i64(&mut ml, 7, dbl_total);
                fm.field_i64(&mut ml, 9, dbl_off);
                fm.field(&mut ml, 12, 12);
                {
                    let mut stl = 0i16;
                    fm.field_i64(&mut stl, 3, 0); // null_count = 0
                    fm.field_bytes(&mut stl, 5, &5.0f64.to_le_bytes()); // max_value = 5.0
                    fm.field_bytes(&mut stl, 6, &1.0f64.to_le_bytes()); // min_value = 1.0
                    fm.stop();
                }
                fm.stop();
            }
            fm.stop();
        }
        fm.field_i64(&mut rgl, 2, dbl_total);
        fm.field_i64(&mut rgl, 3, 3);
        fm.stop();
    }
    fm.stop();
    let flen = fm.0.len() as u32;
    dbl_file.extend_from_slice(&fm.0);
    dbl_file.extend_from_slice(&flen.to_le_bytes());
    dbl_file.extend_from_slice(b"PAR1");

    let batches = read_parquet_batches(
        Arc::new(OwnedReadAt::from_vec(dbl_file)),
        None,
        vec![ScanPredicate {
            col: 0,
            op: PredicateOp::Between {
                lo: ScalarValue::Float64(0.0),
                hi: ScalarValue::Float64(10.0),
                lo_inclusive: true,
                hi_inclusive: true,
            },
        }],
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(
        collect_rows(&batches),
        vec![
            vec![ScalarValue::Float64(1.0)],
            vec![ScalarValue::Float64(5.0)],
        ]
    );

    // 3. Mid-morsel `DynamicFilterSlot::publish_filters` applies cleanly to subsequent batches
    //    even on a dict-encoded column that already had a static predicate.
    let mid_slot = Arc::new(DynamicFilterSlot::new());
    let mid_src = ParquetSource::with_options(
        Arc::new(OwnedReadAt::from_vec(dict_file)),
        ParquetReadOptions {
            predicates: vec![ScanPredicate {
                col: 0,
                op: PredicateOp::Cmp(CmpOp::Ge, ScalarValue::Utf8("a".into())),
            }],
            dynamic_filter: Some(Arc::clone(&mid_slot)),
            ..Default::default()
        },
    )
    .unwrap();
    let mut mid_state = mid_src.new_worker_state();
    let mut mid_out = VectorBatch::new_with_schema(&mid_src.logical_schema(), BATCH_SIZE);
    let mut mid_morsel = mid_src.claim_morsel().unwrap();
    // Publish after claim_morsel (still before init_morsel) with BOTH filters + predicate.
    let df_c = Arc::new(DynamicFilter::build_from_hashes(
        0,
        vec![stury::model::columnar::hash::hash_bytes(b"c", 7)],
        Some((ScalarValue::Utf8("c".into()), ScalarValue::Utf8("c".into()))),
        Some(vec![ScalarValue::Utf8("c".into())]),
        7,
        DynamicFilterConfig::default(),
        None,
    ));
    mid_slot.publish_filters(vec![df_c]);
    let mut mid_rows = Vec::new();
    while mid_src
        .next_batch(&mut mid_morsel, &mut mid_state, &mut mid_out)
        .unwrap()
    {
        for r in 0..mid_out.len() {
            mid_rows.push(mid_out.columns[0].slice_row_typed_scalar(r));
        }
    }
    assert_eq!(mid_rows, vec![ScalarValue::Utf8("c".into())]);

    // 4. Stale gen-1 baked DF in `DictPredicateFilter` must NOT be reused after a gen-2 update
    //    changes the dynamic filter mid-morsel across multiple batches.
    let mut dict2_file = Vec::new();
    dict2_file.extend_from_slice(b"PAR1");
    let d2_off = dict2_file.len() as i64;
    let mut d2_payload = Vec::new();
    for s in [b"a", b"b"] {
        d2_payload.extend_from_slice(&(s.len() as u32).to_le_bytes());
        d2_payload.extend_from_slice(s);
    }
    let mut dh2 = ThriftWriter::new();
    let mut dl2 = 0i16;
    dh2.field_i32(&mut dl2, 1, 2); // DICTIONARY_PAGE
    dh2.field_i32(&mut dl2, 2, d2_payload.len() as i32);
    dh2.field_i32(&mut dl2, 3, d2_payload.len() as i32);
    dh2.field(&mut dl2, 7, 12);
    {
        let mut inner = 0i16;
        dh2.field_i32(&mut inner, 1, 2);
        dh2.field_i32(&mut inner, 2, 0);
        dh2.stop();
    }
    dh2.stop();
    dict2_file.extend_from_slice(&dh2.0);
    dict2_file.extend_from_slice(&d2_payload);

    // RLE_DICTIONARY data page with 2048 x 0 ("a") followed by 2048 x 1 ("b") = 4096 rows.
    let data2_off = dict2_file.len() as i64;
    let mut data2_payload = vec![1u8]; // bit_width = 1
    // RLE run header = (count << 1) | 0 = 4096 = 0x1000 -> uleb128 [0x80, 0x20], value byte.
    data2_payload.extend_from_slice(&[0x80, 0x20, 0x00]); // 2048 x 0 ("a")
    data2_payload.extend_from_slice(&[0x80, 0x20, 0x01]); // 2048 x 1 ("b")
    let mut dph2 = ThriftWriter::new();
    let mut pl2 = 0i16;
    dph2.field_i32(&mut pl2, 1, 0); // DATA_PAGE
    dph2.field_i32(&mut pl2, 2, data2_payload.len() as i32);
    dph2.field_i32(&mut pl2, 3, data2_payload.len() as i32);
    dph2.field(&mut pl2, 5, 12);
    {
        let mut inner = 0i16;
        dph2.field_i32(&mut inner, 1, 4096);
        dph2.field_i32(&mut inner, 2, 8); // RLE_DICTIONARY
        dph2.field_i32(&mut inner, 3, 3);
        dph2.field_i32(&mut inner, 4, 3);
        dph2.stop();
    }
    dph2.stop();
    dict2_file.extend_from_slice(&dph2.0);
    dict2_file.extend_from_slice(&data2_payload);
    let total2 = dict2_file.len() as i64 - d2_off;

    let mut fm2 = ThriftWriter::new();
    let mut fl2 = 0i16;
    fm2.field_i32(&mut fl2, 1, 2);
    fm2.field(&mut fl2, 2, 9);
    fm2.list_hdr(12, 2);
    {
        let mut sl = 0i16;
        fm2.field_bytes(&mut sl, 4, b"schema");
        fm2.field_i32(&mut sl, 5, 1);
        fm2.stop();
    }
    {
        let mut sl = 0i16;
        fm2.field_i32(&mut sl, 1, 6);
        fm2.field_i32(&mut sl, 3, 0);
        fm2.field_bytes(&mut sl, 4, b"s");
        fm2.field_i32(&mut sl, 6, 0);
        fm2.stop();
    }
    fm2.field_i64(&mut fl2, 3, 4096);
    fm2.field(&mut fl2, 4, 9);
    fm2.list_hdr(12, 1);
    {
        let mut rgl = 0i16;
        fm2.field(&mut rgl, 1, 9);
        fm2.list_hdr(12, 1);
        {
            let mut ccl = 0i16;
            fm2.field_i64(&mut ccl, 2, d2_off);
            fm2.field(&mut ccl, 3, 12);
            {
                let mut ml = 0i16;
                fm2.field_i32(&mut ml, 1, 6);
                fm2.field(&mut ml, 2, 9);
                fm2.list_hdr(5, 1);
                fm2.zigzag_i32(8);
                fm2.field(&mut ml, 3, 9);
                fm2.list_hdr(8, 1);
                fm2.uleb(1);
                fm2.0.push(b's');
                fm2.field_i32(&mut ml, 4, 0);
                fm2.field_i64(&mut ml, 5, 4096);
                fm2.field_i64(&mut ml, 6, total2);
                fm2.field_i64(&mut ml, 7, total2);
                fm2.field_i64(&mut ml, 9, data2_off);
                fm2.field_i64(&mut ml, 11, d2_off);
                fm2.stop();
            }
            fm2.stop();
        }
        fm2.field_i64(&mut rgl, 2, total2);
        fm2.field_i64(&mut rgl, 3, 4096);
        fm2.stop();
    }
    fm2.stop();
    let flen2 = fm2.0.len() as u32;
    dict2_file.extend_from_slice(&fm2.0);
    dict2_file.extend_from_slice(&flen2.to_le_bytes());
    dict2_file.extend_from_slice(b"PAR1");

    let gen_slot = Arc::new(DynamicFilterSlot::new());
    let df_a = Arc::new(DynamicFilter::build_from_hashes(
        0,
        vec![stury::model::columnar::hash::hash_bytes(b"a", 7)],
        Some((ScalarValue::Utf8("a".into()), ScalarValue::Utf8("a".into()))),
        Some(vec![ScalarValue::Utf8("a".into())]),
        7,
        DynamicFilterConfig::default(),
        None,
    ));
    let df_b = Arc::new(DynamicFilter::build_from_hashes(
        0,
        vec![stury::model::columnar::hash::hash_bytes(b"b", 7)],
        Some((ScalarValue::Utf8("b".into()), ScalarValue::Utf8("b".into()))),
        Some(vec![ScalarValue::Utf8("b".into())]),
        7,
        DynamicFilterConfig::default(),
        None,
    ));
    // Gen 1: baked into `DictPredicateFilter` during `init_morsel` (excludes "b").
    gen_slot.publish_filters(vec![df_a]);
    let gen_src = ParquetSource::with_options(
        Arc::new(OwnedReadAt::from_vec(dict2_file)),
        ParquetReadOptions {
            predicates: vec![ScanPredicate {
                col: 0,
                op: PredicateOp::Cmp(CmpOp::Ge, ScalarValue::Utf8("a".into())),
            }],
            dynamic_filter: Some(Arc::clone(&gen_slot)),
            ..Default::default()
        },
    )
    .unwrap();
    let mut gs = gen_src.new_worker_state();
    let mut go = VectorBatch::new_with_schema(&gen_src.logical_schema(), BATCH_SIZE);
    let mut gm = gen_src.claim_morsel().unwrap();
    assert!(gen_src.next_batch(&mut gm, &mut gs, &mut go).unwrap());
    assert_eq!(go.len(), 2048);
    assert_eq!(
        go.columns[0].slice_row_typed_scalar(0),
        ScalarValue::Utf8("a".into())
    );

    // Gen 2: switches filter to "b" mid-morsel; stale gen-1 dict bitset MUST NOT drop "b"!
    gen_slot.publish_filters(vec![df_b]);
    assert!(gen_src.next_batch(&mut gm, &mut gs, &mut go).unwrap());
    assert_eq!(go.len(), 2048);
    assert_eq!(
        go.columns[0].slice_row_typed_scalar(0),
        ScalarValue::Utf8("b".into())
    );
    assert!(!gen_src.next_batch(&mut gm, &mut gs, &mut go).unwrap());
}
