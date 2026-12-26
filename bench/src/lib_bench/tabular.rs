//! Tabular & analytical library benchmarks (CSV, TSV, Parquet, Arrow IPC, SQL Group-By,
//! Join, Window) comparing `stury` (1t & multi-thread) against `csv`, `parquet`, and `arrow-ipc`.

use std::fs;
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_ipc::reader::FileReader as ArrowIpcFileReader;
use bytes::Bytes;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use stury::formats::arrow::{ArrowReadOptions, read_arrow_file};
use stury::formats::csv::{CsvOptions, read_csv_batches};
use stury::formats::parquet::read_parquet_batches;
use stury::host::{InlineExecutor, NeverCancel, NoopClock, OwnedReadAt, ThreadPoolExecutor};
use stury::model::columnar::{ColumnData, ScalarValue, VectorBatch};
use stury::ops::query::{CsvTableSource, ParquetTableSource, QueryEngine};

use crate::model::CaseRecord;
use crate::timing::{BenchConfig, ProbeOutcome, check_case_parity, measure_lib};

fn sum_i64_col(batches: &[VectorBatch<'_>], col: usize) -> (u64, i64) {
    let mut rows = 0u64;
    let mut sum = 0i64;
    for vb in batches {
        rows += vb.len() as u64;
        if let ColumnData::FlatI64(vals) = &vb.columns[col].data {
            for &v in vals {
                sum = sum.wrapping_add(v);
            }
        }
    }
    (rows, sum)
}

pub fn run(fixtures_dir: &Path, cfg: BenchConfig) -> Result<Vec<CaseRecord>, String> {
    let mut cases = Vec::new();
    let stury_ver = stury::VERSION;
    let pool = ThreadPoolExecutor::new(0);

    // 1. CSV scan & sum (1t and parallel) vs `csv` crate
    let csv_bytes =
        fs::read(fixtures_dir.join("table.csv")).map_err(|e| format!("read table.csv: {e}"))?;
    let csv_len = csv_bytes.len() as u64;
    {
        let mut entries = Vec::new();
        entries.push(measure_lib(
            "stury-1t",
            Some(stury_ver),
            csv_len,
            cfg,
            || {
                let (_, batches) = read_csv_batches(
                    &csv_bytes,
                    CsvOptions::default(),
                    Some(&[3]),
                    Vec::new(),
                    &InlineExecutor,
                    &NeverCancel,
                )
                .expect("stury csv 1t");
                let (rows, sum) = sum_i64_col(&batches, 0);
                ProbeOutcome::checksum(rows ^ (sum as u64))
            },
        ));
        entries.push(measure_lib("stury", Some(stury_ver), csv_len, cfg, || {
            let (_, batches) = read_csv_batches(
                &csv_bytes,
                CsvOptions::default(),
                Some(&[3]),
                Vec::new(),
                &pool,
                &NeverCancel,
            )
            .expect("stury csv mt");
            let (rows, sum) = sum_i64_col(&batches, 0);
            ProbeOutcome::checksum(rows ^ (sum as u64))
        }));
        entries.push(measure_lib("csv", Some("1"), csv_len, cfg, || {
            let mut rdr = csv::ReaderBuilder::new().from_reader(csv_bytes.as_slice());
            let mut rows = 0u64;
            let mut sum = 0i64;
            let mut rec = csv::ByteRecord::new();
            while rdr.read_byte_record(&mut rec).expect("csv record") {
                rows += 1;
                if let Some(f) = rec.get(3) {
                    let s = std::str::from_utf8(f).expect("utf8");
                    sum = sum.wrapping_add(s.parse::<i64>().expect("i64"));
                }
            }
            ProbeOutcome::checksum(rows ^ (sum as u64))
        }));
        let parity = check_case_parity(&entries);
        cases.push(CaseRecord {
            suite: "tabular".into(),
            case_id: "csv_scan_50k".into(),
            description: "Typed CSV scan + score sum over 50,000 rows (stury 1t/mt vs csv crate)"
                .into(),
            input_bytes: csv_len,
            parity,
            extra_note: None,
            entries,
        });
    }

    // 2. TSV scan & sum vs `csv` crate
    {
        let tsv_bytes =
            fs::read(fixtures_dir.join("table.tsv")).map_err(|e| format!("read table.tsv: {e}"))?;
        let tsv_len = tsv_bytes.len() as u64;
        let mut entries = Vec::new();
        entries.push(measure_lib(
            "stury-1t",
            Some(stury_ver),
            tsv_len,
            cfg,
            || {
                let opts = CsvOptions {
                    delimiter: Some(b'\t'),
                    ..CsvOptions::default()
                };
                let (_, batches) = read_csv_batches(
                    &tsv_bytes,
                    opts,
                    Some(&[3]),
                    Vec::new(),
                    &InlineExecutor,
                    &NeverCancel,
                )
                .expect("stury tsv 1t");
                let (rows, sum) = sum_i64_col(&batches, 0);
                ProbeOutcome::checksum(rows ^ (sum as u64))
            },
        ));
        entries.push(measure_lib("stury", Some(stury_ver), tsv_len, cfg, || {
            let opts = CsvOptions {
                delimiter: Some(b'\t'),
                ..CsvOptions::default()
            };
            let (_, batches) = read_csv_batches(
                &tsv_bytes,
                opts,
                Some(&[3]),
                Vec::new(),
                &pool,
                &NeverCancel,
            )
            .expect("stury tsv");
            let (rows, sum) = sum_i64_col(&batches, 0);
            ProbeOutcome::checksum(rows ^ (sum as u64))
        }));
        entries.push(measure_lib("csv", Some("1"), tsv_len, cfg, || {
            let mut rdr = csv::ReaderBuilder::new()
                .delimiter(b'\t')
                .from_reader(tsv_bytes.as_slice());
            let mut rows = 0u64;
            let mut sum = 0i64;
            let mut rec = csv::ByteRecord::new();
            while rdr.read_byte_record(&mut rec).expect("tsv record") {
                rows += 1;
                if let Some(f) = rec.get(3) {
                    let s = std::str::from_utf8(f).expect("utf8");
                    sum = sum.wrapping_add(s.parse::<i64>().expect("i64"));
                }
            }
            ProbeOutcome::checksum(rows ^ (sum as u64))
        }));
        let parity = check_case_parity(&entries);
        cases.push(CaseRecord {
            suite: "tabular".into(),
            case_id: "tsv_scan_50k".into(),
            description: "Typed TSV scan + score sum over 50,000 rows".into(),
            input_bytes: tsv_len,
            parity,
            extra_note: None,
            entries,
        });
    }

    // 3. Parquet read & sum (1t & mt) vs Apache `parquet` crate
    let pq_bytes = fs::read(fixtures_dir.join("table.parquet"))
        .map_err(|e| format!("read table.parquet: {e}"))?;
    let pq_len = pq_bytes.len() as u64;
    {
        let pq_shared = Bytes::from(pq_bytes.clone());
        let pq_read_at: Arc<dyn stury::host::ReadAt> =
            Arc::new(OwnedReadAt::new(Arc::from(pq_bytes.as_slice())));
        let mut entries = Vec::new();
        entries.push(measure_lib(
            "stury-1t",
            Some(stury_ver),
            pq_len,
            cfg,
            || {
                let batches = read_parquet_batches(
                    Arc::clone(&pq_read_at),
                    None,
                    Vec::new(),
                    &InlineExecutor,
                    &NeverCancel,
                )
                .expect("stury parquet 1t");
                let (rows, sum) = sum_i64_col(&batches, 3);
                ProbeOutcome::checksum(rows ^ (sum as u64))
            },
        ));
        entries.push(measure_lib("stury", Some(stury_ver), pq_len, cfg, || {
            let batches = read_parquet_batches(
                Arc::clone(&pq_read_at),
                None,
                Vec::new(),
                &pool,
                &NeverCancel,
            )
            .expect("stury parquet mt");
            let (rows, sum) = sum_i64_col(&batches, 3);
            ProbeOutcome::checksum(rows ^ (sum as u64))
        }));
        entries.push(measure_lib("parquet-rs", Some("51"), pq_len, cfg, || {
            let reader = ParquetRecordBatchReaderBuilder::try_new(pq_shared.clone())
                .expect("pq builder")
                .build()
                .expect("pq build");
            let mut rows = 0u64;
            let mut sum = 0i64;
            for batch in reader {
                let batch = batch.expect("pq batch");
                rows += batch.num_rows() as u64;
                let col = batch.column(3).as_primitive::<Int64Type>();
                for v in col.values() {
                    sum = sum.wrapping_add(*v);
                }
            }
            ProbeOutcome::checksum(rows ^ (sum as u64))
        }));
        let parity = check_case_parity(&entries);
        cases.push(CaseRecord {
            suite: "tabular".into(),
            case_id: "parquet_read_50k".into(),
            description: "Parquet full decode + score sum over 50,000 rows (stury vs parquet-rs)"
                .into(),
            input_bytes: pq_len,
            parity,
            extra_note: None,
            entries,
        });
    }

    // 4. Arrow IPC read & sum vs `arrow-ipc` crate
    {
        let arrow_bytes = fs::read(fixtures_dir.join("table.arrow"))
            .map_err(|e| format!("read table.arrow: {e}"))?;
        let arrow_len = arrow_bytes.len() as u64;
        let arrow_read_at: Arc<dyn stury::host::ReadAt> =
            Arc::new(OwnedReadAt::new(Arc::from(arrow_bytes.as_slice())));
        let mut entries = Vec::new();
        entries.push(measure_lib(
            "stury",
            Some(stury_ver),
            arrow_len,
            cfg,
            || {
                let (_, batches) = read_arrow_file(
                    Arc::clone(&arrow_read_at),
                    ArrowReadOptions::default(),
                    &InlineExecutor,
                    &NeverCancel,
                )
                .expect("stury arrow");
                let (rows, sum) = sum_i64_col(&batches, 3);
                ProbeOutcome::checksum(rows ^ (sum as u64))
            },
        ));
        entries.push(measure_lib("arrow-ipc", Some("51"), arrow_len, cfg, || {
            let reader = ArrowIpcFileReader::try_new(Cursor::new(arrow_bytes.as_slice()), None)
                .expect("arrow-ipc reader");
            let mut rows = 0u64;
            let mut sum = 0i64;
            for batch in reader {
                let batch = batch.expect("arrow batch");
                rows += batch.num_rows() as u64;
                let col = batch.column(3).as_primitive::<Int64Type>();
                for v in col.values() {
                    sum = sum.wrapping_add(*v);
                }
            }
            ProbeOutcome::checksum(rows ^ (sum as u64))
        }));
        let parity = check_case_parity(&entries);
        cases.push(CaseRecord {
            suite: "tabular".into(),
            case_id: "arrow_ipc_read_50k".into(),
            description: "Arrow IPC File decode + score sum over 50,000 rows (stury vs arrow-ipc)"
                .into(),
            input_bytes: arrow_len,
            parity,
            extra_note: None,
            entries,
        });
    }

    // 5. SQL Group-By, Hash Join, and Window Functions (1t & parallel)
    {
        let dim_bytes = fs::read(fixtures_dir.join("dim_dept.csv"))
            .map_err(|e| format!("read dim_dept.csv: {e}"))?;
        let pq_src: Arc<dyn stury::ops::query::TableSource> = Arc::new(
            ParquetTableSource::from_read_at(Arc::new(OwnedReadAt::new(Arc::from(
                pq_bytes.as_slice(),
            ))))
            .expect("pq table source"),
        );
        let dim_src: Arc<dyn stury::ops::query::TableSource> =
            Arc::new(CsvTableSource::from_bytes(dim_bytes).expect("dim source"));

        let queries = [
            (
                "sql_groupby_parquet",
                "SQL GROUP BY aggregation on 50k Parquet rows (1t vs parallel)",
                "SELECT dept, region, COUNT(*), SUM(score) FROM input GROUP BY dept, region ORDER BY dept, region",
            ),
            (
                "sql_join_parquet",
                "SQL Hash Join + GROUP BY (50k Parquet x dim_dept CSV, 1t vs parallel)",
                "SELECT i.dept, SUM(i.score), MAX(d.budget) FROM input i JOIN dim d ON i.dept = d.dept GROUP BY i.dept ORDER BY i.dept",
            ),
            (
                "sql_window_parquet",
                "SQL Window ROW_NUMBER() PARTITION BY dept ORDER BY score DESC",
                "SELECT id, dept, ROW_NUMBER() OVER (PARTITION BY dept ORDER BY score DESC, id ASC) AS rn FROM input WHERE score > 900",
            ),
        ];

        for (case_id, desc, sql) in queries {
            let mut entries = Vec::new();
            entries.push(measure_lib(
                "stury-1t",
                Some(stury_ver),
                pq_len,
                cfg,
                || {
                    let res = QueryEngine::new()
                        .with_primary(Arc::clone(&pq_src))
                        .with_table("dim", Arc::clone(&dim_src))
                        .query_sql_serial(sql)
                        .expect("sql 1t");
                    ProbeOutcome::checksum(hash_sql_rows(&res.rows()))
                },
            ));
            entries.push(measure_lib("stury", Some(stury_ver), pq_len, cfg, || {
                let res = QueryEngine::new()
                    .with_primary(Arc::clone(&pq_src))
                    .with_table("dim", Arc::clone(&dim_src))
                    .query_sql(sql, &pool, &NeverCancel, &NoopClock)
                    .expect("sql mt");
                ProbeOutcome::checksum(hash_sql_rows(&res.rows()))
            }));
            let parity = check_case_parity(&entries);
            cases.push(CaseRecord {
                suite: "tabular".into(),
                case_id: case_id.into(),
                description: desc.into(),
                input_bytes: pq_len,
                parity,
                extra_note: None,
                entries,
            });
        }
    }

    Ok(cases)
}

fn hash_sql_rows(rows: &[Vec<ScalarValue>]) -> u64 {
    let mut h = rows.len() as u64;
    for r in rows {
        for v in r {
            h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(match v {
                ScalarValue::Null => 1,
                ScalarValue::Bool(b) => u64::from(*b) + 2,
                ScalarValue::Int64(n) => *n as u64,
                ScalarValue::UInt64(n) => *n,
                ScalarValue::Float64(f) => f.to_bits(),
                ScalarValue::Utf8(s) => {
                    s.len() as u64 ^ s.bytes().fold(0u64, |a, b| a.wrapping_add(u64::from(b)))
                }
                other => format!("{other:?}").len() as u64,
            });
        }
    }
    h
}
