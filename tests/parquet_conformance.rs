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

fn build_decimal_stats_parquet(
    phys_type: i32,
    precision: i32,
    scale: i32,
    vals: &[i128],
) -> Vec<u8> {
    let mut file = Vec::new();
    file.extend_from_slice(b"PAR1");
    let data_off = file.len() as i64;

    let encode_val = |v: i128| -> Vec<u8> {
        match phys_type {
            1 => (v as i32).to_le_bytes().to_vec(),
            2 => (v as i64).to_le_bytes().to_vec(),
            7 => v.to_be_bytes().to_vec(),
            _ => unreachable!(),
        }
    };
    let mut payload = Vec::new();
    for &v in vals {
        payload.extend_from_slice(&encode_val(v));
    }
    let min_bytes = encode_val(*vals.iter().min().unwrap());
    let max_bytes = encode_val(*vals.iter().max().unwrap());

    let mut ph = ThriftWriter::new();
    let mut pl = 0i16;
    ph.field_i32(&mut pl, 1, 0); // DATA_PAGE
    ph.field_i32(&mut pl, 2, payload.len() as i32);
    ph.field_i32(&mut pl, 3, payload.len() as i32);
    ph.field(&mut pl, 5, 12);
    {
        let mut inner = 0i16;
        ph.field_i32(&mut inner, 1, vals.len() as i32);
        ph.field_i32(&mut inner, 2, 0); // PLAIN
        ph.field_i32(&mut inner, 3, 3);
        ph.field_i32(&mut inner, 4, 3);
        ph.stop();
    }
    ph.stop();
    file.extend_from_slice(&ph.0);
    file.extend_from_slice(&payload);
    let total_bytes = file.len() as i64 - data_off;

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
        fm.field_i32(&mut sl, 1, phys_type);
        if phys_type == 7 {
            fm.field_i32(&mut sl, 2, 16); // type_length = 16
        }
        fm.field_i32(&mut sl, 3, 0); // REQUIRED
        fm.field_bytes(&mut sl, 4, b"price");
        fm.field_i32(&mut sl, 6, 5); // ConvertedType::DECIMAL = 5
        fm.field_i32(&mut sl, 7, scale);
        fm.field_i32(&mut sl, 8, precision);
        fm.stop();
    }
    fm.field_i64(&mut fl, 3, vals.len() as i64);
    fm.field(&mut fl, 4, 9);
    fm.list_hdr(12, 1);
    {
        let mut rgl = 0i16;
        fm.field(&mut rgl, 1, 9);
        fm.list_hdr(12, 1);
        {
            let mut ccl = 0i16;
            fm.field_i64(&mut ccl, 2, data_off);
            fm.field(&mut ccl, 3, 12);
            {
                let mut ml = 0i16;
                fm.field_i32(&mut ml, 1, phys_type);
                fm.field(&mut ml, 2, 9);
                fm.list_hdr(5, 1);
                fm.zigzag_i32(0);
                fm.field(&mut ml, 3, 9);
                fm.list_hdr(8, 1);
                fm.uleb(5);
                fm.0.extend_from_slice(b"price");
                fm.field_i32(&mut ml, 4, 0);
                fm.field_i64(&mut ml, 5, vals.len() as i64);
                fm.field_i64(&mut ml, 6, total_bytes);
                fm.field_i64(&mut ml, 7, total_bytes);
                fm.field_i64(&mut ml, 9, data_off);
                fm.field(&mut ml, 12, 12); // Statistics
                {
                    let mut stl = 0i16;
                    fm.field_i64(&mut stl, 3, 0); // null_count = 0
                    fm.field_bytes(&mut stl, 5, &max_bytes); // max_value
                    fm.field_bytes(&mut stl, 6, &min_bytes); // min_value
                    fm.stop();
                }
                fm.stop();
            }
            fm.stop();
        }
        fm.field_i64(&mut rgl, 2, total_bytes);
        fm.field_i64(&mut rgl, 3, vals.len() as i64);
        fm.stop();
    }
    fm.stop();
    let flen = fm.0.len() as u32;
    file.extend_from_slice(&fm.0);
    file.extend_from_slice(&flen.to_le_bytes());
    file.extend_from_slice(b"PAR1");
    file
}

#[test]
fn decimal_stats_preserve_scale_for_pruning_and_between_tautology() {
    // Values 10.00, 15.00, 20.00 encoded as unscaled [1000, 1500, 2000] with scale=2 across
    // INT32 (precision=7), INT64 (precision=14), and FIXED_LEN_BYTE_ARRAY (precision=22).
    for (phys, precision) in [(1i32, 7u8), (2i32, 14u8), (7i32, 22u8)] {
        let bytes = build_decimal_stats_parquet(phys, i32::from(precision), 2, &[1000, 1500, 2000]);
        let reader: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::from_vec(bytes));

        // 1. `WHERE price = 15.00` must NOT be falsely pruned.
        let eq_dec = vec![ScanPredicate {
            col: 0,
            op: PredicateOp::Cmp(
                CmpOp::Eq,
                ScalarValue::Decimal128 {
                    value: 1500,
                    precision,
                    scale: 2,
                },
            ),
        }];
        let src_eq = ParquetSource::new(Arc::clone(&reader), None, eq_dec.clone(), None).unwrap();
        assert_eq!(src_eq.stats().row_groups_pruned, 0);
        let batches = read_parquet_batches(
            Arc::clone(&reader),
            None,
            eq_dec,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(batches.iter().map(VectorBatch::len).sum::<usize>(), 1);
        assert_eq!(
            batches[0].columns[0].slice_row_typed_scalar(0),
            ScalarValue::Decimal128 {
                value: 1500,
                precision,
                scale: 2,
            }
        );

        // 2. `WHERE price = 15` (integer scalar) also matches 15.00 and must not be pruned.
        let eq_int = vec![ScanPredicate {
            col: 0,
            op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(15)),
        }];
        let batches_int = read_parquet_batches(
            Arc::clone(&reader),
            None,
            eq_int,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(batches_int.iter().map(VectorBatch::len).sum::<usize>(), 1);

        // 3. `WHERE price = 1500` MUST prune the row group ([10.00, 20.00] excludes 1500).
        let eq_unscaled = vec![ScanPredicate {
            col: 0,
            op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(1500)),
        }];
        let src_pruned = ParquetSource::new(Arc::clone(&reader), None, eq_unscaled, None).unwrap();
        assert_eq!(src_pruned.stats().row_groups_pruned, 1);

        // 4. `WHERE price BETWEEN 100 AND 2000` must NOT be treated as a false tautology on
        //    unscaled `[1000, 2000]`: true decimal range `[10.00, 20.00]` has 0 matching rows.
        let between_bad = vec![ScanPredicate {
            col: 0,
            op: PredicateOp::Between {
                lo: ScalarValue::Int64(100),
                hi: ScalarValue::Int64(2000),
                lo_inclusive: true,
                hi_inclusive: true,
            },
        }];
        let batches_btw = read_parquet_batches(
            Arc::clone(&reader),
            None,
            between_bad,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(batches_btw.iter().map(VectorBatch::len).sum::<usize>(), 0);
    }
}

#[test]
fn malformed_offset_index_returns_corrupt_error() {
    let build_crafted_oi = |page_header_rows: i32, rg_rows: i64, first_rows: &[i64]| -> Vec<u8> {
        let mut file = Vec::new();
        file.extend_from_slice(b"PAR1");
        let data_off = file.len() as i64;
        let mut locs = Vec::new();
        for (p_idx, &fr) in first_rows.iter().enumerate() {
            let p_off = file.len() as i64;
            let mut payload = Vec::new();
            for r in 0..page_header_rows {
                payload.extend_from_slice(&((p_idx as i64) * 100 + i64::from(r)).to_le_bytes());
            }
            let mut ph = ThriftWriter::new();
            let mut pl = 0i16;
            ph.field_i32(&mut pl, 1, 0);
            ph.field_i32(&mut pl, 2, payload.len() as i32);
            ph.field_i32(&mut pl, 3, payload.len() as i32);
            ph.field(&mut pl, 5, 12);
            {
                let mut inner = 0i16;
                ph.field_i32(&mut inner, 1, page_header_rows);
                ph.field_i32(&mut inner, 2, 0);
                ph.field_i32(&mut inner, 3, 3);
                ph.field_i32(&mut inner, 4, 3);
                ph.stop();
            }
            ph.stop();
            let sz = (ph.0.len() + payload.len()) as i32;
            file.extend_from_slice(&ph.0);
            file.extend_from_slice(&payload);
            locs.push((p_off, sz, fr));
        }
        let total_bytes = file.len() as i64 - data_off;

        let oi_off = file.len() as i64;
        let mut oi = ThriftWriter::new();
        let mut ol = 0i16;
        oi.field(&mut ol, 1, 9);
        oi.list_hdr(12, locs.len());
        for &(off, sz, fr) in &locs {
            let mut ll = 0i16;
            oi.field_i64(&mut ll, 1, off);
            oi.field_i32(&mut ll, 2, sz);
            oi.field_i64(&mut ll, 3, fr);
            oi.stop();
        }
        oi.stop();
        let oi_len = oi.0.len() as i32;
        file.extend_from_slice(&oi.0);

        // Minimal matching ColumnIndex so load_page_indexes succeeds when predicates exist.
        let ci_off = file.len() as i64;
        let mut ci = ThriftWriter::new();
        let mut cl = 0i16;
        ci.field(&mut cl, 1, 9);
        ci.list_hdr(2, locs.len());
        for _ in &locs {
            ci.0.push(2);
        }
        ci.field(&mut cl, 2, 9);
        ci.list_hdr(8, locs.len());
        for _ in &locs {
            ci.uleb(8);
            ci.0.extend_from_slice(&0i64.to_le_bytes());
        }
        ci.field(&mut cl, 3, 9);
        ci.list_hdr(8, locs.len());
        for _ in &locs {
            ci.uleb(8);
            ci.0.extend_from_slice(&10_000i64.to_le_bytes());
        }
        ci.field_i32(&mut cl, 4, 0);
        ci.stop();
        let ci_len = ci.0.len() as i32;
        file.extend_from_slice(&ci.0);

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
            fm.field_i32(&mut sl, 1, 2); // INT64
            fm.field_i32(&mut sl, 3, 0);
            fm.field_bytes(&mut sl, 4, b"id");
            fm.stop();
        }
        fm.field_i64(&mut fl, 3, rg_rows);
        fm.field(&mut fl, 4, 9);
        fm.list_hdr(12, 1);
        {
            let mut rgl = 0i16;
            fm.field(&mut rgl, 1, 9);
            fm.list_hdr(12, 1);
            {
                let mut ccl = 0i16;
                fm.field_i64(&mut ccl, 2, data_off);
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
                    fm.field_i64(&mut ml, 5, rg_rows);
                    fm.field_i64(&mut ml, 6, total_bytes);
                    fm.field_i64(&mut ml, 7, total_bytes);
                    fm.field_i64(&mut ml, 9, data_off);
                    fm.stop();
                }
                fm.field_i64(&mut ccl, 4, oi_off);
                fm.field_i32(&mut ccl, 5, oi_len);
                fm.field_i64(&mut ccl, 6, ci_off);
                fm.field_i32(&mut ccl, 7, ci_len);
                fm.stop();
            }
            fm.field_i64(&mut rgl, 2, total_bytes);
            fm.field_i64(&mut rgl, 3, rg_rows);
            fm.stop();
        }
        fm.stop();
        let flen = fm.0.len() as u32;
        file.extend_from_slice(&fm.0);
        file.extend_from_slice(&flen.to_le_bytes());
        file.extend_from_slice(b"PAR1");
        file
    };

    let pred = vec![ScanPredicate {
        col: 0,
        op: PredicateOp::Cmp(CmpOp::Ge, ScalarValue::Int64(0)),
    }];

    // Case 1: Non-monotonic first_row_index (`p_start > p_end`: page 0 starts at 6, page 1 at 2).
    let bad_decreasing = build_crafted_oi(4, 8, &[6, 2]);
    let res1 = read_parquet_batches(
        Arc::new(OwnedReadAt::from_vec(bad_decreasing)),
        None,
        pred.clone(),
        &InlineExecutor,
        &NeverCancel,
    );
    assert!(matches!(res1, Err(ParquetError::Corrupt(_))));

    // Case 2: Out-of-bounds `p_end > rg_rows` (`first_row_index = [0, 99]`, `rg_rows = 8`).
    let bad_oob = build_crafted_oi(4, 8, &[0, 99]);
    let res2 = read_parquet_batches(
        Arc::new(OwnedReadAt::from_vec(bad_oob)),
        None,
        pred.clone(),
        &InlineExecutor,
        &NeverCancel,
    );
    assert!(matches!(res2, Err(ParquetError::Corrupt(_))));

    // Case 3: PageHeader row count (4) disagrees with OffsetIndex span (`0..6` = 6 rows).
    let bad_mismatch = build_crafted_oi(4, 8, &[0, 6]);
    let res3 = read_parquet_batches(
        Arc::new(OwnedReadAt::from_vec(bad_mismatch)),
        None,
        pred.clone(),
        &InlineExecutor,
        &NeverCancel,
    );
    assert!(matches!(res3, Err(ParquetError::Corrupt(_))));

    // Case 4: Corrupt OffsetIndex with page_locations[0].first_row_index > 0 (`[4]`, `rg_rows = 8`).
    let bad_nonzero_start = build_crafted_oi(4, 8, &[4]);
    let res4 = read_parquet_batches(
        Arc::new(OwnedReadAt::from_vec(bad_nonzero_start)),
        None,
        pred,
        &InlineExecutor,
        &NeverCancel,
    );
    assert!(matches!(res4, Err(ParquetError::Corrupt(_))));
}

#[test]
fn parquet_v2_rle_bool_decimals_oob_proj_all_null_delta1_and_legacy_ts() {
    // Helper to write a single-column Parquet file with customizable schema element, codec,
    // page header + payload, and optional column-chunk statistics.
    #[allow(clippy::too_many_arguments)]
    fn build_single_col_parquet(
        phys_type: i32,
        rep_type: i32,
        converted_type: Option<i32>,
        scale: Option<i32>,
        precision: Option<i32>,
        codec: i32,
        page_header: &[u8],
        page_payload: &[u8],
        num_rows: i64,
        stats_min_max: Option<(&[u8], &[u8])>,
    ) -> Vec<u8> {
        let mut file = Vec::new();
        file.extend_from_slice(b"PAR1");
        let data_off = file.len() as i64;
        file.extend_from_slice(page_header);
        file.extend_from_slice(page_payload);
        let total_bytes = file.len() as i64 - data_off;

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
            fm.field_i32(&mut sl, 1, phys_type);
            fm.field_i32(&mut sl, 3, rep_type);
            fm.field_bytes(&mut sl, 4, b"c");
            if let Some(ct) = converted_type {
                fm.field_i32(&mut sl, 6, ct);
            }
            if let Some(sc) = scale {
                fm.field_i32(&mut sl, 7, sc);
            }
            if let Some(pr) = precision {
                fm.field_i32(&mut sl, 8, pr);
            }
            fm.stop();
        }
        fm.field_i64(&mut fl, 3, num_rows);
        fm.field(&mut fl, 4, 9);
        fm.list_hdr(12, 1);
        {
            let mut rgl = 0i16;
            fm.field(&mut rgl, 1, 9);
            fm.list_hdr(12, 1);
            {
                let mut ccl = 0i16;
                fm.field_i64(&mut ccl, 2, data_off);
                fm.field(&mut ccl, 3, 12);
                {
                    let mut ml = 0i16;
                    fm.field_i32(&mut ml, 1, phys_type);
                    fm.field(&mut ml, 2, 9);
                    fm.list_hdr(5, 1);
                    fm.zigzag_i32(0);
                    fm.field(&mut ml, 3, 9);
                    fm.list_hdr(8, 1);
                    fm.uleb(1);
                    fm.0.extend_from_slice(b"c");
                    fm.field_i32(&mut ml, 4, codec);
                    fm.field_i64(&mut ml, 5, num_rows);
                    fm.field_i64(&mut ml, 6, total_bytes);
                    fm.field_i64(&mut ml, 7, total_bytes);
                    fm.field_i64(&mut ml, 9, data_off);
                    if let Some((min_v, max_v)) = stats_min_max {
                        fm.field(&mut ml, 12, 12);
                        {
                            let mut stl = 0i16;
                            fm.field_i64(&mut stl, 3, 0);
                            fm.field_bytes(&mut stl, 5, max_v);
                            fm.field_bytes(&mut stl, 6, min_v);
                            fm.stop();
                        }
                    }
                    fm.stop();
                }
                fm.stop();
            }
            fm.field_i64(&mut rgl, 2, total_bytes);
            fm.field_i64(&mut rgl, 3, num_rows);
            fm.stop();
        }
        fm.stop();
        let flen = fm.0.len() as u32;
        file.extend_from_slice(&fm.0);
        file.extend_from_slice(&flen.to_le_bytes());
        file.extend_from_slice(b"PAR1");
        file
    }

    fn make_v2_header(
        size: i32,
        num_values: i32,
        num_nulls: i32,
        encoding: i32,
        def_len: i32,
        is_compressed: bool,
    ) -> Vec<u8> {
        let mut ph = ThriftWriter::new();
        let mut pl = 0i16;
        ph.field_i32(&mut pl, 1, 3); // DATA_PAGE_V2
        ph.field_i32(&mut pl, 2, size);
        ph.field_i32(&mut pl, 3, size);
        ph.field(&mut pl, 8, 12);
        {
            let mut h2 = 0i16;
            ph.field_i32(&mut h2, 1, num_values);
            ph.field_i32(&mut h2, 2, num_nulls);
            ph.field_i32(&mut h2, 3, num_values);
            ph.field_i32(&mut h2, 4, encoding);
            ph.field_i32(&mut h2, 5, def_len);
            ph.field_i32(&mut h2, 6, 0);
            ph.field(&mut h2, 7, if is_compressed { 1 } else { 2 });
            ph.stop();
        }
        ph.stop();
        ph.0
    }

    fn make_v1_header(uncomp: i32, comp: i32, num_values: i32, encoding: i32) -> Vec<u8> {
        let mut ph = ThriftWriter::new();
        let mut pl = 0i16;
        ph.field_i32(&mut pl, 1, 0); // DATA_PAGE
        ph.field_i32(&mut pl, 2, uncomp);
        ph.field_i32(&mut pl, 3, comp);
        ph.field(&mut pl, 5, 12);
        {
            let mut h1 = 0i16;
            ph.field_i32(&mut h1, 1, num_values);
            ph.field_i32(&mut h1, 2, encoding);
            ph.field_i32(&mut h1, 3, 3);
            ph.field_i32(&mut h1, 4, 3);
            ph.stop();
        }
        ph.stop();
        ph.0
    }

    // 1. DataPageV2 BOOLEAN with Encoding::Rle (4-byte LE length prefix + 4 × true).
    let bool_payload = [0x02u8, 0x00, 0x00, 0x00, 0x08, 0x01];
    let v2_bool_hdr = make_v2_header(6, 4, 0, 3 /* RLE */, 0, false);
    let f_bool = build_single_col_parquet(
        0, // BOOLEAN
        0, // REQUIRED
        None,
        None,
        None,
        0, // UNCOMPRESSED
        &v2_bool_hdr,
        &bool_payload,
        4,
        None,
    );
    let batches = read_parquet_batches(
        Arc::new(OwnedReadAt::from_vec(f_bool.clone())),
        None,
        vec![],
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(
        collect_rows(&batches),
        vec![
            vec![ScalarValue::Bool(true)],
            vec![ScalarValue::Bool(true)],
            vec![ScalarValue::Bool(true)],
            vec![ScalarValue::Bool(true)],
        ]
    );

    // 2. OOB projection `Some(&[usize::MAX])` returns InvalidArgument cleanly (no panic/OOM).
    let oob_res = ParquetSource::new(
        Arc::new(OwnedReadAt::from_vec(f_bool)),
        Some(&[usize::MAX]),
        vec![],
        None,
    );
    assert!(matches!(oob_res, Err(ParquetError::InvalidArgument(_))));

    // 3. All-null compressed DataPageV2 with 0-byte value payload (ZSTD) + RLE BOOLEAN.
    // Def levels: 4 × 0 (repeat run: header 0x08, value 0x00).
    let all_null_def = [0x08u8, 0x00];
    let v2_all_null_hdr = make_v2_header(2, 4, 4, 3 /* RLE */, 2, true);
    let f_all_null = build_single_col_parquet(
        0, // BOOLEAN
        1, // OPTIONAL
        None,
        None,
        None,
        6, // ZSTD
        &v2_all_null_hdr,
        &all_null_def,
        4,
        None,
    );
    let an_batches = read_parquet_batches(
        Arc::new(OwnedReadAt::from_vec(f_all_null)),
        None,
        vec![],
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(
        collect_rows(&an_batches),
        vec![
            vec![ScalarValue::Null],
            vec![ScalarValue::Null],
            vec![ScalarValue::Null],
            vec![ScalarValue::Null],
        ]
    );

    // 4. DECIMAL on Int64 (precision <= 9) and ByteArray (with Decimal128 stats pruning).
    let mut i64_dec_payload = Vec::new();
    i64_dec_payload.extend_from_slice(&12345i64.to_le_bytes());
    i64_dec_payload.extend_from_slice(&(-6789i64).to_le_bytes());
    let i64_dec_hdr = make_v1_header(16, 16, 2, 0 /* PLAIN */);
    let f_i64_dec = build_single_col_parquet(
        2,       // INT64
        0,       // REQUIRED
        Some(5), // DECIMAL
        Some(2),
        Some(7), // p <= 9 -> FlatI32
        0,
        &i64_dec_hdr,
        &i64_dec_payload,
        2,
        None,
    );
    let d1 = read_parquet_batches(
        Arc::new(OwnedReadAt::from_vec(f_i64_dec)),
        None,
        vec![],
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(
        d1[0].columns[0].logical_type,
        LogicalType::Decimal {
            precision: 7,
            scale: 2,
        }
    );
    assert_eq!(
        collect_rows(&d1),
        vec![
            vec![ScalarValue::Int32(12345)],
            vec![ScalarValue::Int32(-6789)],
        ]
    );

    // ByteArray DECIMAL(20, 2): values 1000 (0x03E8) and 2000 (0x07D0) with BE stats.
    let mut ba_payload = Vec::new();
    for v in [&[0x03u8, 0xE8u8], &[0x07u8, 0xD0u8]] {
        ba_payload.extend_from_slice(&(v.len() as u32).to_le_bytes());
        ba_payload.extend_from_slice(v);
    }
    let ba_hdr = make_v1_header(ba_payload.len() as i32, ba_payload.len() as i32, 2, 0);
    let f_ba_dec = build_single_col_parquet(
        6,       // BYTE_ARRAY
        0,       // REQUIRED
        Some(5), // DECIMAL
        Some(2),
        Some(20),
        0,
        &ba_hdr,
        &ba_payload,
        2,
        Some((&[0x03u8, 0xE8u8], &[0x07u8, 0xD0u8])),
    );
    let ba_reader: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::from_vec(f_ba_dec));
    let ba_batches = read_parquet_batches(
        Arc::clone(&ba_reader),
        None,
        vec![],
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(
        ba_batches[0].columns[0].logical_type,
        LogicalType::Decimal {
            precision: 20,
            scale: 2,
        }
    );
    assert_eq!(
        collect_rows(&ba_batches),
        vec![
            vec![ScalarValue::Int128(1000)],
            vec![ScalarValue::Int128(2000)],
        ]
    );
    // Pruning against ByteArray Decimal128 stats: 50.00 (unscaled 5000) > max 20.00 -> pruned.
    let pruned_src = ParquetSource::new(
        ba_reader,
        None,
        vec![ScanPredicate {
            col: 0,
            op: PredicateOp::Cmp(CmpOp::Gt, ScalarValue::Int64(50)),
        }],
        None,
    )
    .unwrap();
    assert_eq!(pruned_src.stats().row_groups_pruned, 1);

    // 5. 1-value DELTA_BINARY_PACKED with miniblocks_per_block (8) > data.len() (5).
    // Header: block_size=256 (0x80, 0x02), miniblocks=8 (0x08), total_values=1 (0x01), first=42 (zigzag 84 = 0x54).
    let delta1_payload = [0x80u8, 0x02, 0x08, 0x01, 0x54];
    let delta1_hdr = make_v2_header(5, 1, 0, 5 /* DELTA_BINARY_PACKED */, 0, false);
    let f_delta1 = build_single_col_parquet(
        1, // INT32
        0,
        None,
        None,
        None,
        0,
        &delta1_hdr,
        &delta1_payload,
        1,
        None,
    );
    let d1_batches = read_parquet_batches(
        Arc::new(OwnedReadAt::from_vec(f_delta1)),
        None,
        vec![],
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(
        collect_rows(&d1_batches),
        vec![vec![ScalarValue::Int32(42)]]
    );

    // 6. Legacy ConvertedType::TIMESTAMP_MILLIS (9) and TIMESTAMP_MICROS (10) map to UTC (tz_id: 1).
    for (ct, expected_unit) in [(9, TimeUnit::Millisecond), (10, TimeUnit::Microsecond)] {
        let ts_payload = 1_700_000_000_000i64.to_le_bytes();
        let ts_hdr = make_v1_header(8, 8, 1, 0);
        let f_ts = build_single_col_parquet(
            2, // INT64
            0,
            Some(ct),
            None,
            None,
            0,
            &ts_hdr,
            &ts_payload,
            1,
            None,
        );
        let src =
            ParquetSource::new(Arc::new(OwnedReadAt::from_vec(f_ts)), None, vec![], None).unwrap();
        assert_eq!(
            src.logical_schema()[0],
            LogicalType::Timestamp64 {
                unit: expected_unit,
                tz_id: 1,
            }
        );
    }
}

fn make_plain_v1_page_hdr(uncomp: i32, comp: i32, num_values: i32) -> Vec<u8> {
    let mut ph = ThriftWriter::new();
    let mut l = 0i16;
    ph.field_i32(&mut l, 1, 0); // DATA_PAGE
    ph.field_i32(&mut l, 2, uncomp);
    ph.field_i32(&mut l, 3, comp);
    ph.field(&mut l, 5, 12); // DataPageHeader
    {
        let mut dl = 0i16;
        ph.field_i32(&mut dl, 1, num_values);
        ph.field_i32(&mut dl, 2, 0); // PLAIN
        ph.field_i32(&mut dl, 3, 3); // RLE def
        ph.field_i32(&mut dl, 4, 3); // RLE rep
        ph.stop();
    }
    ph.stop();
    ph.0
}

#[test]
fn float_double_nan_zone_map_never_falsely_prunes_row_group() {
    // Build a real DOUBLE Parquet file with values [1.0, NaN, 5.0] and spec-compliant Parquet
    // statistics that omit NaN from min_value/max_value (min = 1.0, max = 5.0, null_count = 0).
    let mut file = Vec::from(&b"PAR1"[..]);
    let data_off = file.len() as i64;
    let mut payload = Vec::with_capacity(24);
    for v in [1.0f64, f64::NAN, 5.0f64] {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    let hdr = make_plain_v1_page_hdr(payload.len() as i32, payload.len() as i32, 3);
    file.extend_from_slice(&hdr);
    file.extend_from_slice(&payload);
    let total_bytes = file.len() as i64 - data_off;

    let min_b = 1.0f64.to_le_bytes();
    let max_b = 5.0f64.to_le_bytes();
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
            fm.field_i64(&mut ccl, 2, data_off);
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
                fm.0.extend_from_slice(b"x");
                fm.field_i32(&mut ml, 4, 0); // UNCOMPRESSED
                fm.field_i64(&mut ml, 5, 3);
                fm.field_i64(&mut ml, 6, total_bytes);
                fm.field_i64(&mut ml, 7, total_bytes);
                fm.field_i64(&mut ml, 9, data_off);
                fm.field(&mut ml, 12, 12);
                {
                    let mut stl = 0i16;
                    fm.field_i64(&mut stl, 3, 0);
                    fm.field_bytes(&mut stl, 5, &max_b);
                    fm.field_bytes(&mut stl, 6, &min_b);
                    fm.stop();
                }
                fm.stop();
            }
            fm.stop();
        }
        fm.field_i64(&mut rgl, 2, total_bytes);
        fm.field_i64(&mut rgl, 3, 3);
        fm.stop();
    }
    fm.stop();
    let flen = fm.0.len() as u32;
    file.extend_from_slice(&fm.0);
    file.extend_from_slice(&flen.to_le_bytes());
    file.extend_from_slice(b"PAR1");
    let reader: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::from_vec(file));

    // `!= 1.0`, `> 5.0`, `>= 10.0`, and `= NaN` MUST NOT prune the row group!
    for op in [
        PredicateOp::Cmp(CmpOp::Ne, ScalarValue::Float64(1.0)),
        PredicateOp::Cmp(CmpOp::Gt, ScalarValue::Float64(5.0)),
        PredicateOp::Cmp(CmpOp::Ge, ScalarValue::Float64(10.0)),
        PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Float64(f64::NAN)),
    ] {
        let src = ParquetSource::new(
            Arc::clone(&reader),
            None,
            vec![ScanPredicate {
                col: 0,
                op: op.clone(),
            }],
            None,
        )
        .unwrap();
        assert_eq!(
            src.stats().row_groups_pruned,
            0,
            "op={op:?} must not prune DOUBLE RG that may contain NaN"
        );
    }

    // `!= 1.0` end-to-end returns both `NaN` and `5.0` (exact IEEE-754 + SQL parity).
    let ne_batches = read_parquet_batches(
        Arc::clone(&reader),
        None,
        vec![ScanPredicate {
            col: 0,
            op: PredicateOp::Cmp(CmpOp::Ne, ScalarValue::Float64(1.0)),
        }],
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let ne_rows = collect_rows(&ne_batches);
    assert_eq!(ne_rows.len(), 2);
    assert!(matches!(ne_rows[0][0], ScalarValue::Float64(v) if v.is_nan()));
    assert_eq!(ne_rows[1][0], ScalarValue::Float64(5.0));

    // Finite out-of-range equality `= 99.0` CAN safely prune `[1.0, 5.0]`.
    let eq_src = ParquetSource::new(
        Arc::clone(&reader),
        None,
        vec![ScanPredicate {
            col: 0,
            op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Float64(99.0)),
        }],
        None,
    )
    .unwrap();
    assert_eq!(eq_src.stats().row_groups_pruned, 1);
}

#[test]
fn parquet_algebraic_sbbf_prunes_eq_inlist_and_dynamic_filter_without_reading_pages() {
    // Helper: XXH64(seed = 0) + SBBF block insertion per Apache Parquet BloomFilter spec.
    fn xxh64(input: &[u8]) -> u64 {
        const P1: u64 = 0x9E37_79B1_85EB_CA87;
        const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
        const P3: u64 = 0x1656_67B1_9E37_79F9;
        const P4: u64 = 0x85EB_CA77_C2B2_AE63;
        const P5: u64 = 0x27D4_EB2F_1656_67C5;
        let round = |acc: u64, lane: u64| {
            acc.wrapping_add(lane.wrapping_mul(P2))
                .rotate_left(31)
                .wrapping_mul(P1)
        };
        let mut h = P5.wrapping_add(input.len() as u64);
        let mut pos = 0usize;
        while pos + 8 <= input.len() {
            let k1 = round(
                0,
                u64::from_le_bytes(input[pos..pos + 8].try_into().unwrap()),
            );
            h = (h ^ k1).rotate_left(27).wrapping_mul(P1).wrapping_add(P4);
            pos += 8;
        }
        while pos < input.len() {
            h = (h ^ u64::from(input[pos]).wrapping_mul(P5))
                .rotate_left(11)
                .wrapping_mul(P1);
            pos += 1;
        }
        h ^= h >> 33;
        h = h.wrapping_mul(P2);
        h ^= h >> 29;
        h = h.wrapping_mul(P3);
        h ^ (h >> 32)
    }

    const SALT: [u32; 8] = [
        0x47b6_137b,
        0x4497_4d91,
        0x8824_ad5b,
        0xa2b7_289d,
        0x7054_95c7,
        0x2df1_424b,
        0x9efc_4947,
        0x5c6b_fb31,
    ];
    let build_sbbf_parquet = |values: &[i64], corrupt_page_for_prune_proof: bool| -> Vec<u8> {
        let mut file = Vec::from(&b"PAR1"[..]);
        let data_off = file.len() as i64;
        let mut payload = Vec::new();
        for &v in values {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        if corrupt_page_for_prune_proof {
            // Invalid Thrift PageHeader: if SBBF failed to prune, opening the page would fail!
            file.extend_from_slice(&[0xFF; 32]);
        } else {
            let hdr = make_plain_v1_page_hdr(
                payload.len() as i32,
                payload.len() as i32,
                values.len() as i32,
            );
            file.extend_from_slice(&hdr);
            file.extend_from_slice(&payload);
        }
        let total_bytes = file.len() as i64 - data_off;

        // Write 1024-byte (32-block) Parquet SBBF with Thrift BloomFilterHeader.
        let bloom_off = file.len() as i64;
        let mut bh = ThriftWriter::new();
        let mut bl = 0i16;
        bh.field_i32(&mut bl, 1, 1024); // numBytes = 1024
        for fid in [2i16, 3, 4] {
            bh.field(&mut bl, fid, 12); // union { 1: struct {} }
            let mut ul = 0i16;
            bh.field(&mut ul, 1, 12);
            bh.stop();
            bh.stop();
        }
        bh.stop();
        let mut bitset = vec![0u8; 1024];
        for &v in values {
            let h = xxh64(&v.to_le_bytes());
            let blk = ((((h >> 32) * 32) >> 32) as usize) * 32;
            let key = h as u32;
            for (i, &s) in SALT.iter().enumerate() {
                let mut w =
                    u32::from_le_bytes(bitset[blk + i * 4..blk + i * 4 + 4].try_into().unwrap());
                w |= 1u32 << (key.wrapping_mul(s) >> 27);
                bitset[blk + i * 4..blk + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        file.extend_from_slice(&bh.0);
        file.extend_from_slice(&bitset);
        let bloom_len = (file.len() as i64 - bloom_off) as i32;

        // Footer with wide stats [0, 1_000_000] (so zone-map alone CANNOT prune 500_000!)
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
            fm.field_i32(&mut sl, 1, 2); // INT64
            fm.field_i32(&mut sl, 3, 0); // REQUIRED
            fm.field_bytes(&mut sl, 4, b"id");
            fm.stop();
        }
        fm.field_i64(&mut fl, 3, values.len() as i64);
        fm.field(&mut fl, 4, 9);
        fm.list_hdr(12, 1);
        {
            let mut rgl = 0i16;
            fm.field(&mut rgl, 1, 9);
            fm.list_hdr(12, 1);
            {
                let mut ccl = 0i16;
                fm.field_i64(&mut ccl, 2, data_off);
                fm.field(&mut ccl, 3, 12);
                {
                    let mut ml = 0i16;
                    fm.field_i32(&mut ml, 1, 2); // INT64
                    fm.field(&mut ml, 2, 9);
                    fm.list_hdr(5, 1);
                    fm.zigzag_i32(0);
                    fm.field(&mut ml, 3, 9);
                    fm.list_hdr(8, 1);
                    fm.uleb(2);
                    fm.0.extend_from_slice(b"id");
                    fm.field_i32(&mut ml, 4, 0); // UNCOMPRESSED
                    fm.field_i64(&mut ml, 5, values.len() as i64);
                    fm.field_i64(&mut ml, 6, total_bytes);
                    fm.field_i64(&mut ml, 7, total_bytes);
                    fm.field_i64(&mut ml, 9, data_off);
                    fm.field(&mut ml, 12, 12);
                    {
                        let mut stl = 0i16;
                        fm.field_i64(&mut stl, 3, 0);
                        fm.field_bytes(&mut stl, 5, &1_000_000i64.to_le_bytes());
                        fm.field_bytes(&mut stl, 6, &0i64.to_le_bytes());
                        fm.stop();
                    }
                    fm.field_i64(&mut ml, 14, bloom_off);
                    fm.field_i32(&mut ml, 15, bloom_len);
                    fm.stop();
                }
                fm.stop();
            }
            fm.field_i64(&mut rgl, 2, total_bytes);
            fm.field_i64(&mut rgl, 3, values.len() as i64);
            fm.stop();
        }
        fm.stop();
        let flen = fm.0.len() as u32;
        file.extend_from_slice(&fm.0);
        file.extend_from_slice(&flen.to_le_bytes());
        file.extend_from_slice(b"PAR1");
        file
    };

    let vals = [10i64, 42, 999_999];
    // 1. Valid page: present key matches cleanly; absent key returns 0 rows.
    let valid_reader: Arc<dyn ReadAt> =
        Arc::new(OwnedReadAt::from_vec(build_sbbf_parquet(&vals, false)));
    let hit = read_parquet_batches(
        Arc::clone(&valid_reader),
        None,
        vec![ScanPredicate {
            col: 0,
            op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(42)),
        }],
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(collect_rows(&hit), vec![vec![ScalarValue::Int64(42)]]);

    // 2. Corrupt page proof: absent `Eq`, `InList`, and `DynamicFilter` MUST prune via SBBF
    //    WITHOUT ever reading or decoding the page!
    let proof_reader: Arc<dyn ReadAt> =
        Arc::new(OwnedReadAt::from_vec(build_sbbf_parquet(&vals, true)));
    let miss_eq = read_parquet_batches(
        Arc::clone(&proof_reader),
        None,
        vec![ScanPredicate {
            col: 0,
            op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(500_000)),
        }],
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert!(collect_rows(&miss_eq).is_empty());

    let miss_in = read_parquet_batches(
        Arc::clone(&proof_reader),
        None,
        vec![ScanPredicate {
            col: 0,
            op: PredicateOp::InList(vec![
                ScalarValue::Int64(123_456),
                ScalarValue::Int64(654_321),
            ]),
        }],
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert!(collect_rows(&miss_in).is_empty());

    let slot = Arc::new(DynamicFilterSlot::new());
    let df = DynamicFilter::build_from_i64(
        0,
        vec![500_001, 500_002],
        0x1234,
        DynamicFilterConfig::default(),
        None,
    );
    slot.publish_filters(vec![Arc::new(df)]);
    let pq_df = ParquetSource::with_options(
        Arc::clone(&proof_reader),
        ParquetReadOptions {
            dynamic_filter: Some(slot),
            ..Default::default()
        },
    )
    .unwrap();
    let mut ws = pq_df.new_worker_state();
    let mut batch = VectorBatch::new_with_schema(&pq_df.logical_schema(), BATCH_SIZE);
    let mut out_rows = 0usize;
    while let Some(mut m) = pq_df.claim_morsel() {
        while pq_df.next_batch(&mut m, &mut ws, &mut batch).unwrap() {
            out_rows += batch.len();
        }
    }
    assert_eq!(
        out_rows, 0,
        "Tier-1 DynamicFilter must prune via Parquet SBBF"
    );

    // 3. Unknown BloomFilterHeader union tags (non-standard algorithm / hash / compression) with
    //    an all-zero bitset and `bloom_filter_length` in `10 <= L - (1 << ilog2(L)) <= 32` MUST
    //    conservatively return `true` (never prune present rows!), on both slice & non-slice ReadAt.
    struct NonSliceReadAt(Vec<u8>);
    impl ReadAt for NonSliceReadAt {
        fn len(&self) -> u64 {
            self.0.len() as u64
        }
        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), stury::host::IoError> {
            let start = usize::try_from(offset).map_err(|_| stury::host::IoError::UnexpectedEof)?;
            let end = start
                .checked_add(buf.len())
                .ok_or(stury::host::IoError::UnexpectedEof)?;
            buf.copy_from_slice(
                self.0
                    .get(start..end)
                    .ok_or(stury::host::IoError::UnexpectedEof)?,
            );
            Ok(())
        }
    }

    let build_unknown_bloom_parquet = |values: &[i64], bad_union_fid: i16| -> Vec<u8> {
        let mut file = Vec::from(&b"PAR1"[..]);
        let data_off = file.len() as i64;
        let mut payload = Vec::new();
        for &v in values {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let hdr = make_plain_v1_page_hdr(
            payload.len() as i32,
            payload.len() as i32,
            values.len() as i32,
        );
        file.extend_from_slice(&hdr);
        file.extend_from_slice(&payload);
        let total_bytes = file.len() as i64 - data_off;

        let bloom_off = file.len() as i64;
        let mut bh = ThriftWriter::new();
        let mut bl = 0i16;
        bh.field_i32(&mut bl, 1, 1024); // numBytes = 1024
        for fid in [2i16, 3, 4] {
            bh.field(&mut bl, fid, 12); // union
            let mut ul = 0i16;
            // Use unknown union tag 2 for `bad_union_fid`, standard tag 1 otherwise.
            let union_tag = if fid == bad_union_fid { 2 } else { 1 };
            bh.field(&mut ul, union_tag, 12);
            bh.stop();
            bh.stop();
        }
        bh.stop();
        // Deliberately all-zero bitset: if header validation were bypassed, `id = 42` would be
        // falsely pruned!
        let bitset = vec![0u8; 1024];
        file.extend_from_slice(&bh.0);
        file.extend_from_slice(&bitset);
        let bloom_len = (file.len() as i64 - bloom_off) as i32;
        assert!(
            (10..=32).contains(&(bloom_len as usize - (1usize << (bloom_len as usize).ilog2()))),
            "bloom_len={bloom_len} should fall in algebraic header window"
        );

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
            fm.field_i32(&mut sl, 1, 2);
            fm.field_i32(&mut sl, 3, 0);
            fm.field_bytes(&mut sl, 4, b"id");
            fm.stop();
        }
        fm.field_i64(&mut fl, 3, values.len() as i64);
        fm.field(&mut fl, 4, 9);
        fm.list_hdr(12, 1);
        {
            let mut rgl = 0i16;
            fm.field(&mut rgl, 1, 9);
            fm.list_hdr(12, 1);
            {
                let mut ccl = 0i16;
                fm.field_i64(&mut ccl, 2, data_off);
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
                    fm.field_i64(&mut ml, 5, values.len() as i64);
                    fm.field_i64(&mut ml, 6, total_bytes);
                    fm.field_i64(&mut ml, 7, total_bytes);
                    fm.field_i64(&mut ml, 9, data_off);
                    fm.field(&mut ml, 12, 12);
                    {
                        let mut stl = 0i16;
                        fm.field_i64(&mut stl, 3, 0);
                        fm.field_bytes(&mut stl, 5, &1_000_000i64.to_le_bytes());
                        fm.field_bytes(&mut stl, 6, &0i64.to_le_bytes());
                        fm.stop();
                    }
                    fm.field_i64(&mut ml, 14, bloom_off);
                    fm.field_i32(&mut ml, 15, bloom_len);
                    fm.stop();
                }
                fm.stop();
            }
            fm.field_i64(&mut rgl, 2, total_bytes);
            fm.field_i64(&mut rgl, 3, values.len() as i64);
            fm.stop();
        }
        fm.stop();
        let flen = fm.0.len() as u32;
        file.extend_from_slice(&fm.0);
        file.extend_from_slice(&flen.to_le_bytes());
        file.extend_from_slice(b"PAR1");
        file
    };

    for bad_fid in [2i16, 3, 4] {
        let raw = build_unknown_bloom_parquet(&vals, bad_fid);
        let pred = vec![ScanPredicate {
            col: 0,
            op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(42)),
        }];
        let slice_reader: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::from_vec(raw.clone()));
        let got_slice = read_parquet_batches(
            slice_reader,
            None,
            pred.clone(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(
            collect_rows(&got_slice),
            vec![vec![ScalarValue::Int64(42)]],
            "slice reader must not prune present row on unknown bloom union field {bad_fid}"
        );

        let ra_reader: Arc<dyn ReadAt> = Arc::new(NonSliceReadAt(raw));
        let got_ra =
            read_parquet_batches(ra_reader, None, pred, &InlineExecutor, &NeverCancel).unwrap();
        assert_eq!(
            collect_rows(&got_ra),
            vec![vec![ScalarValue::Int64(42)]],
            "non-slice ReadAt must not prune present row on unknown bloom union field {bad_fid}"
        );
    }
}

#[cfg(all(feature = "fmt-json", feature = "fmt-csv"))]
#[test]
fn deep_variant_json_and_csv_writers_avoid_stack_overflow_and_enforce_depth_limit() {
    use stury::formats::csv::write::CsvBatchWriter;
    use stury::formats::json::write::{JsonBatchWriter, JsonWriter};
    use stury::model::columnar::{
        BufferBacking, BufferBackingList, ColumnData, ColumnVector, LogicalType, ScalarValue,
        StringView, VARIANT_EMPTY_METADATA, VariantColumn, VectorBatch,
    };
    use stury::model::format::FormatId;
    use stury::model::write::{
        FormatBatchWriter, FormatWriter, WriteError, WriteOptions, format_decimal128,
    };

    fn build_nested_variant_object(depth: usize) -> (Vec<u8>, Vec<u8>) {
        // Metadata with 1 key "a": v1, off_size=1, dict_size=1, offsets=[0, 1], "a".
        let meta = vec![0x01, 0x01, 0x00, 0x01, b'a'];
        let mut val = Vec::with_capacity(depth * 11 + 1);
        for level in 0..depth {
            let child_len = ((depth - 1 - level) * 11 + 1) as u32;
            // BASIC_OBJECT (2), off_size=4 (3), id_size=1 (0), is_large=0 => hdr = (3 << 2) | 2 = 0x0E
            val.push(0x0E);
            val.push(1); // len = 1
            val.push(0); // field_id = 0 ("a")
            val.extend_from_slice(&0u32.to_le_bytes());
            val.extend_from_slice(&child_len.to_le_bytes());
        }
        val.push(0x00); // PRIM_NULL
        (meta, val)
    }

    fn build_nested_variant_array(depth: usize) -> (Vec<u8>, Vec<u8>) {
        let meta = VARIANT_EMPTY_METADATA.to_vec();
        let mut val = Vec::with_capacity(depth * 10 + 1);
        for level in 0..depth {
            let child_len = ((depth - 1 - level) * 10 + 1) as u32;
            // BASIC_ARRAY (3), off_size=4 (3), is_large=0 => hdr = (3 << 2) | 3 = 0x0F
            val.push(0x0F);
            val.push(1); // len = 1
            val.extend_from_slice(&0u32.to_le_bytes());
            val.extend_from_slice(&child_len.to_le_bytes());
        }
        val.push(0x00); // PRIM_NULL
        (meta, val)
    }

    fn make_variant_batch(meta: Vec<u8>, val: Vec<u8>) -> VectorBatch<'static> {
        let mut bufs = BufferBackingList::new();
        let _ = bufs.push(BufferBacking::from_vec(val.clone()));
        let view = StringView::try_from_slice(&val, 0, 0).unwrap();
        let vc = VariantColumn::from_parts(meta, vec![view], bufs);
        VectorBatch {
            columns: vec![ColumnVector::new(
                LogicalType::Variant,
                ColumnData::Variant(Box::new(vc)),
            )],
            sel: None,
            raw_len: 1,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        }
    }

    let handle = std::thread::Builder::new()
        .stack_size(1024 * 1024)
        .spawn(move || {
            let depth = 2_500usize;
            for (is_obj, (meta, val)) in [
                (true, build_nested_variant_object(depth)),
                (false, build_nested_variant_array(depth)),
            ] {
                let sv = ScalarValue::variant(&meta, &val);
                let opts = WriteOptions {
                    compact: true,
                    ..WriteOptions::default()
                };

                // 1. JsonWriter::write_scalar
                let mut out_jw = Vec::new();
                let mut jw = JsonWriter::new(FormatId::Json, opts.clone()).unwrap();
                jw.write_scalar(&sv, &mut out_jw).unwrap();
                jw.finish(&mut out_jw).unwrap();
                let s = std::str::from_utf8(&out_jw).unwrap().trim();
                if is_obj {
                    assert_eq!(s.len(), depth * 6 + 4);
                    assert!(s.starts_with(r#"{"a":{"a":"#));
                    assert!(s.contains(r#"{"a":null}"#));
                    assert!(s.ends_with("}}"));
                } else {
                    assert_eq!(s.len(), depth * 2 + 4);
                    assert!(s.starts_with("[[["));
                    assert!(s.contains("[null]"));
                    assert!(s.ends_with("]]"));
                }

                // 2. JsonBatchWriter::write_batch
                let batch = make_variant_batch(meta.clone(), val.clone());
                let mut out_jbw = Vec::new();
                let mut jbw = JsonBatchWriter::new(FormatId::Ndjson, opts.clone()).unwrap();
                jbw.begin(&["v"], &[LogicalType::Variant], &mut out_jbw)
                    .unwrap();
                jbw.write_batch(&batch, &mut out_jbw).unwrap();
                jbw.finish(&mut out_jbw).unwrap();
                let s_jbw = std::str::from_utf8(&out_jbw).unwrap().trim();
                assert!(s_jbw.starts_with(r#"{"v":"#) && s_jbw.ends_with('}'));

                // 3. CsvBatchWriter::write_batch
                let mut out_csv = Vec::new();
                let mut cbw = CsvBatchWriter::new(FormatId::Csv, opts).unwrap();
                cbw.begin(&["v"], &[LogicalType::Variant], &mut out_csv)
                    .unwrap();
                cbw.write_batch(&batch, &mut out_csv).unwrap();
                cbw.finish(&mut out_csv).unwrap();
                assert!(std::str::from_utf8(&out_csv).unwrap().contains("null"));
            }

            // Depth > MAX_JSON_WRITE_DEPTH (10_000) returns clean Err(UnsupportedValue) without crashing.
            let (too_meta, too_val) = build_nested_variant_object(10_005);
            let too_sv = ScalarValue::variant(&too_meta, &too_val);
            let opts = WriteOptions {
                compact: true,
                ..WriteOptions::default()
            };
            let mut sink = Vec::new();
            let mut jw = JsonWriter::new(FormatId::Json, opts.clone()).unwrap();
            assert!(matches!(
                jw.write_scalar(&too_sv, &mut sink),
                Err(WriteError::UnsupportedValue(_))
            ));
            let too_batch = make_variant_batch(too_meta, too_val);
            let mut jbw = JsonBatchWriter::new(FormatId::Ndjson, opts).unwrap();
            jbw.begin(&["v"], &[LogicalType::Variant], &mut sink)
                .unwrap();
            assert!(matches!(
                jbw.write_batch(&too_batch, &mut sink),
                Err(WriteError::UnsupportedValue(_))
            ));
        })
        .expect("spawn 1 MiB stack thread");
    handle
        .join()
        .expect("deep variant formatting thread panicked");

    // Decimal zero with negative scale must emit valid RFC 8259 JSON `"0"` across all writers.
    let mut dec_s = String::new();
    format_decimal128(0, -2, &mut dec_s);
    assert_eq!(dec_s, "0");
    stury::formats::json::validate(dec_s.as_bytes()).unwrap();
    dec_s.clear();
    format_decimal128(0, 2, &mut dec_s);
    assert_eq!(dec_s, "0.00");

    let dec_ty = LogicalType::Decimal {
        precision: 18,
        scale: -2,
    };
    let dec_batch = VectorBatch {
        columns: vec![ColumnVector::new(
            dec_ty.clone(),
            ColumnData::FlatI64(vec![0, 5, -5]),
        )],
        sel: None,
        raw_len: 3,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let opts = WriteOptions {
        compact: true,
        ..WriteOptions::default()
    };
    let mut jb_out = Vec::new();
    let mut jbw = JsonBatchWriter::new(FormatId::Ndjson, opts.clone()).unwrap();
    jbw.begin(&["d"], core::slice::from_ref(&dec_ty), &mut jb_out)
        .unwrap();
    jbw.write_batch(&dec_batch, &mut jb_out).unwrap();
    jbw.finish(&mut jb_out).unwrap();
    let jb_str = std::str::from_utf8(&jb_out).unwrap();
    assert_eq!(jb_str, "{\"d\":0}\n{\"d\":500}\n{\"d\":-500}\n");
    for line in jb_str.lines() {
        stury::formats::json::validate(line.as_bytes()).unwrap();
    }

    let mut cb_out = Vec::new();
    let mut cbw = CsvBatchWriter::new(FormatId::Csv, opts.clone()).unwrap();
    cbw.begin(&["d"], &[dec_ty], &mut cb_out).unwrap();
    cbw.write_batch(&dec_batch, &mut cb_out).unwrap();
    cbw.finish(&mut cb_out).unwrap();
    assert_eq!(std::str::from_utf8(&cb_out).unwrap(), "d\n0\n500\n-500\n");

    // VariantRef::Decimal4 { value: 0, scale: -2 }
    let mut dec4_val = vec![8u8 << 2, (-2i8) as u8];
    dec4_val.extend_from_slice(&0i32.to_le_bytes());
    let dec4_sv = ScalarValue::variant(&VARIANT_EMPTY_METADATA, &dec4_val);
    let mut vw_out = Vec::new();
    let mut jw = JsonWriter::new(FormatId::Json, opts).unwrap();
    jw.write_scalar(&dec4_sv, &mut vw_out).unwrap();
    jw.finish(&mut vw_out).unwrap();
    assert_eq!(std::str::from_utf8(&vw_out).unwrap(), "0\n");
    stury::formats::json::validate(vw_out.trim_ascii()).unwrap();
}

#[cfg(all(feature = "fmt-json", feature = "fmt-yaml", feature = "cst"))]
#[test]
fn yaml_non_string_keys_render_consistently_across_json_writer_and_converter() {
    use stury::formats::json::write::JsonWriter;
    use stury::formats::yaml::cst::convert_yaml_to_json;
    use stury::model::format::FormatId;
    use stury::model::write::{FormatWriter, WriteOptions};
    use stury::ops::edit::{EditSession, FormatId as CstFormatId};

    let yaml_src = b"null: from_null\n\"\": from_empty\nTrue: from_bool\nFalse: from_false\n";
    let session = EditSession::parse(yaml_src, CstFormatId::Yaml).unwrap();
    let (conv_bytes, _) = convert_yaml_to_json(session.tree()).unwrap();
    let conv_str = std::str::from_utf8(&conv_bytes).unwrap();
    stury::formats::json::validate(&conv_bytes).unwrap();

    let (tape, _, _) = session.project_tape().unwrap();
    for sort_keys in [false, true] {
        let mut out = Vec::new();
        let mut w = JsonWriter::new(
            FormatId::Json,
            WriteOptions {
                compact: true,
                sort_keys,
                ..WriteOptions::default()
            },
        )
        .unwrap();
        w.write_tree(&tape, None, &mut out).unwrap();
        w.finish(&mut out).unwrap();
        let got = std::str::from_utf8(&out).unwrap().trim();
        stury::formats::json::validate(got.as_bytes()).unwrap();
        if !sort_keys {
            assert_eq!(
                got,
                r#"{"null":"from_null","":"from_empty","true":"from_bool","false":"from_false"}"#
            );
        } else {
            assert_eq!(
                got,
                r#"{"":"from_empty","false":"from_false","null":"from_null","true":"from_bool"}"#
            );
        }
        assert!(conv_str.contains(r#""null""#));
        assert!(conv_str.contains(r#""""#));
        assert!(conv_str.contains(r#""true""#));
        assert!(conv_str.contains(r#""false""#));
    }
}

#[test]
fn parquet_delta_rle_compression_and_offset_index_security_guards() {
    fn build_single_page_parquet(
        phys_ty: i32,
        codec: i32,
        enc: i32,
        num_rows: i32,
        uncomp_size: i32,
        payload: &[u8],
    ) -> Vec<u8> {
        let mut file = Vec::new();
        file.extend_from_slice(b"PAR1");
        let off = file.len() as i64;
        let mut dph = ThriftWriter::new();
        let mut l = 0i16;
        dph.field_i32(&mut l, 1, 0); // DATA_PAGE
        dph.field_i32(&mut l, 2, uncomp_size);
        dph.field_i32(&mut l, 3, payload.len() as i32);
        dph.field(&mut l, 5, 12);
        {
            let mut h1 = 0i16;
            dph.field_i32(&mut h1, 1, num_rows);
            dph.field_i32(&mut h1, 2, enc);
            dph.field_i32(&mut h1, 3, 3);
            dph.field_i32(&mut h1, 4, 3);
            dph.stop();
        }
        dph.stop();
        file.extend_from_slice(&dph.0);
        file.extend_from_slice(payload);
        let total = file.len() as i64 - off;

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
            fm.field_i32(&mut sl, 1, phys_ty);
            fm.field_i32(&mut sl, 3, 0); // REQUIRED
            fm.field_bytes(&mut sl, 4, b"c");
            fm.stop();
        }
        fm.field_i64(&mut fl, 3, i64::from(num_rows));
        fm.field(&mut fl, 4, 9);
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
                    fm.field_i32(&mut ml, 1, phys_ty);
                    fm.field(&mut ml, 2, 9);
                    fm.list_hdr(5, 1);
                    fm.zigzag_i32(enc);
                    fm.field(&mut ml, 3, 9);
                    fm.list_hdr(8, 1);
                    fm.uleb(1);
                    fm.0.push(b'c');
                    fm.field_i32(&mut ml, 4, codec);
                    fm.field_i64(&mut ml, 5, i64::from(num_rows));
                    fm.field_i64(&mut ml, 6, i64::from(uncomp_size));
                    fm.field_i64(&mut ml, 7, total);
                    fm.field_i64(&mut ml, 9, off);
                    fm.stop();
                }
                fm.stop();
            }
            fm.field_i64(&mut rgl, 2, total);
            fm.field_i64(&mut rgl, 3, i64::from(num_rows));
            fm.stop();
        }
        fm.stop();
        let flen = fm.0.len() as u32;
        file.extend_from_slice(&fm.0);
        file.extend_from_slice(&flen.to_le_bytes());
        file.extend_from_slice(b"PAR1");
        file
    }

    // 1. 12-byte DELTA_BINARY_PACKED bomb (block_size = 1<<30, miniblocks=1, total_values=33.5M)
    //    rejected immediately without allocating 256 MiB.
    let mut delta_bomb = Vec::new();
    let push_uleb = |mut v: u64, dst: &mut Vec<u8>| loop {
        let mut b = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        dst.push(b);
        if v == 0 {
            break;
        }
    };
    push_uleb(1 << 30, &mut delta_bomb);
    push_uleb(1, &mut delta_bomb);
    push_uleb(33_554_432, &mut delta_bomb);
    delta_bomb.extend_from_slice(&[0, 0, 0]);
    let pq_delta = build_single_page_parquet(
        2, // INT64
        0, // UNCOMPRESSED
        5, // DELTA_BINARY_PACKED
        1,
        delta_bomb.len() as i32,
        &delta_bomb,
    );
    let err = read_parquet_batches(
        Arc::new(OwnedReadAt::from_vec(pq_delta)),
        None,
        Vec::new(),
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap_err();
    assert!(matches!(err, ParquetError::Corrupt(_)));

    // 2. 1-byte compressed payloads claiming 256 MiB fail immediately without preallocating 256 MiB.
    for codec in [1, 2, 6, 7] {
        // SNAPPY=1, GZIP=2, ZSTD=6, LZ4_RAW=7
        let pq_comp = build_single_page_parquet(
            1, // INT32
            codec,
            0, // PLAIN
            4,
            256 * 1024 * 1024,
            &[0xFF],
        );
        let err = read_parquet_batches(
            Arc::new(OwnedReadAt::from_vec(pq_comp)),
            None,
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap_err();
        assert!(
            matches!(err, ParquetError::Corrupt(_)),
            "codec={codec} expected Corrupt error, got {err:?}"
        );
    }

    // 3. Tiny RLE boolean page declaring 20M rows rejected by per-page row cap.
    let rle_bool = [4u8, 0, 0, 0, 0x80, 0x80, 0x80, 0x10];
    let pq_rle = build_single_page_parquet(
        0, // BOOLEAN
        0, // UNCOMPRESSED
        3, // RLE
        20_000_000,
        rle_bool.len() as i32,
        &rle_bool,
    );
    let err = read_parquet_batches(
        Arc::new(OwnedReadAt::from_vec(pq_rle)),
        None,
        Vec::new(),
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap_err();
    assert!(matches!(err, ParquetError::OutOfMemory));

    // 4. Duplicate DictionaryPage in a single column chunk rejected cleanly.
    let mut dup_dict = Vec::new();
    dup_dict.extend_from_slice(b"PAR1");
    let d_off = dup_dict.len() as i64;
    let dict_val = 42i32.to_le_bytes();
    for _ in 0..2 {
        let mut dh = ThriftWriter::new();
        let mut l = 0i16;
        dh.field_i32(&mut l, 1, 2); // DICTIONARY_PAGE
        dh.field_i32(&mut l, 2, 4);
        dh.field_i32(&mut l, 3, 4);
        dh.field(&mut l, 7, 12);
        {
            let mut inner = 0i16;
            dh.field_i32(&mut inner, 1, 1);
            dh.field_i32(&mut inner, 2, 0);
            dh.stop();
        }
        dh.stop();
        dup_dict.extend_from_slice(&dh.0);
        dup_dict.extend_from_slice(&dict_val);
    }
    let data_off = dup_dict.len() as i64;
    let rle_codes = [0u8];
    let mut dph = ThriftWriter::new();
    let mut l = 0i16;
    dph.field_i32(&mut l, 1, 0);
    dph.field_i32(&mut l, 2, 1);
    dph.field_i32(&mut l, 3, 1);
    dph.field(&mut l, 5, 12);
    {
        let mut h1 = 0i16;
        dph.field_i32(&mut h1, 1, 1);
        dph.field_i32(&mut h1, 2, 8);
        dph.field_i32(&mut h1, 3, 3);
        dph.field_i32(&mut h1, 4, 3);
        dph.stop();
    }
    dph.stop();
    dup_dict.extend_from_slice(&dph.0);
    dup_dict.extend_from_slice(&rle_codes);
    let total = dup_dict.len() as i64 - d_off;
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
        fm.field_i32(&mut sl, 1, 1); // INT32
        fm.field_i32(&mut sl, 3, 0);
        fm.field_bytes(&mut sl, 4, b"c");
        fm.stop();
    }
    fm.field_i64(&mut fl, 3, 1);
    fm.field(&mut fl, 4, 9);
    fm.list_hdr(12, 1);
    {
        let mut rgl = 0i16;
        fm.field(&mut rgl, 1, 9);
        fm.list_hdr(12, 1);
        {
            let mut ccl = 0i16;
            fm.field_i64(&mut ccl, 2, d_off);
            fm.field(&mut ccl, 3, 12);
            {
                let mut ml = 0i16;
                fm.field_i32(&mut ml, 1, 1);
                fm.field(&mut ml, 2, 9);
                fm.list_hdr(5, 1);
                fm.zigzag_i32(8);
                fm.field(&mut ml, 3, 9);
                fm.list_hdr(8, 1);
                fm.uleb(1);
                fm.0.push(b'c');
                fm.field_i32(&mut ml, 4, 0);
                fm.field_i64(&mut ml, 5, 1);
                fm.field_i64(&mut ml, 6, total);
                fm.field_i64(&mut ml, 7, total);
                fm.field_i64(&mut ml, 9, data_off);
                fm.field_i64(&mut ml, 11, d_off);
                fm.stop();
            }
            fm.stop();
        }
        fm.field_i64(&mut rgl, 2, total);
        fm.field_i64(&mut rgl, 3, 1);
        fm.stop();
    }
    fm.stop();
    let flen = fm.0.len() as u32;
    dup_dict.extend_from_slice(&fm.0);
    dup_dict.extend_from_slice(&flen.to_le_bytes());
    dup_dict.extend_from_slice(b"PAR1");
    let err = read_parquet_batches(
        Arc::new(OwnedReadAt::from_vec(dup_dict)),
        None,
        Vec::new(),
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap_err();
    assert!(matches!(err, ParquetError::Corrupt(_)));
}

#[test]
fn parquet_zstd_corrupt_high_expansion_page_rejects_without_eager_alloc() {
    // 8 KiB corrupt Zstd frame (valid 128 KiB window header + 2,048 fake 1-byte compressed blocks)
    // inside a Parquet DATA_PAGE declaring 256 MiB uncompressed_page_size must fail immediately
    // through incremental Zstd decompression without allocating 256 MiB.
    let mut zstd_corrupt = Vec::new();
    zstd_corrupt.extend_from_slice(&0xFD2F_B528u32.to_le_bytes());
    zstd_corrupt.push(0x00); // no FCS, single_segment = 0
    zstd_corrupt.push(7u8 << 3); // 128 KiB window
    for i in 0..2048usize {
        let last = u32::from(i + 1 == 2048);
        let hdr: u32 = (1u32 << 3) | (2u32 << 1) | last;
        zstd_corrupt.extend_from_slice(&hdr.to_le_bytes()[..3]);
        zstd_corrupt.push(0xFF);
    }

    let mut file = Vec::new();
    file.extend_from_slice(b"PAR1");
    let page_off = file.len() as i64;
    let mut ph = ThriftWriter::new();
    let mut l = 0i16;
    ph.field_i32(&mut l, 1, 0); // DATA_PAGE
    ph.field_i32(&mut l, 2, 256 * 1024 * 1024); // uncompressed_page_size = 256 MiB
    ph.field_i32(&mut l, 3, zstd_corrupt.len() as i32); // compressed_page_size = ~8 KiB
    ph.field(&mut l, 5, 12);
    {
        let mut h1 = 0i16;
        ph.field_i32(&mut h1, 1, 1);
        ph.field_i32(&mut h1, 2, 0); // PLAIN
        ph.field_i32(&mut h1, 3, 3);
        ph.field_i32(&mut h1, 4, 3);
        ph.stop();
    }
    ph.stop();
    file.extend_from_slice(&ph.0);
    file.extend_from_slice(&zstd_corrupt);
    let total = file.len() as i64 - page_off;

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
        fm.field_i32(&mut sl, 1, 1); // INT32
        fm.field_i32(&mut sl, 3, 0);
        fm.field_bytes(&mut sl, 4, b"c");
        fm.stop();
    }
    fm.field_i64(&mut fl, 3, 1);
    fm.field(&mut fl, 4, 9);
    fm.list_hdr(12, 1);
    {
        let mut rgl = 0i16;
        fm.field(&mut rgl, 1, 9);
        fm.list_hdr(12, 1);
        {
            let mut ccl = 0i16;
            fm.field_i64(&mut ccl, 2, page_off);
            fm.field(&mut ccl, 3, 12);
            {
                let mut ml = 0i16;
                fm.field_i32(&mut ml, 1, 1); // INT32
                fm.field(&mut ml, 2, 9);
                fm.list_hdr(5, 1);
                fm.zigzag_i32(0); // PLAIN
                fm.field(&mut ml, 3, 9);
                fm.list_hdr(8, 1);
                fm.uleb(1);
                fm.0.push(b'c');
                fm.field_i32(&mut ml, 4, 6); // CompressionCodec::ZSTD
                fm.field_i64(&mut ml, 5, 1);
                fm.field_i64(&mut ml, 6, 256 * 1024 * 1024);
                fm.field_i64(&mut ml, 7, total);
                fm.field_i64(&mut ml, 9, page_off);
                fm.stop();
            }
            fm.stop();
        }
        fm.field_i64(&mut rgl, 2, total);
        fm.field_i64(&mut rgl, 3, 1);
        fm.stop();
    }
    fm.stop();
    let flen = fm.0.len() as u32;
    file.extend_from_slice(&fm.0);
    file.extend_from_slice(&flen.to_le_bytes());
    file.extend_from_slice(b"PAR1");

    let err = read_parquet_batches(
        Arc::new(OwnedReadAt::from_vec(file)),
        None,
        Vec::new(),
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap_err();
    assert!(matches!(err, ParquetError::Corrupt(_)));
}
