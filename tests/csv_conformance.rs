//! Integration conformance tests for the parallel SIMD CSV/TSV reader:
//! - Exhaustive chunk-boundary embedded-newline and quote-parity sweeps (`chunk_size = 64, 128, 256`
//!   on 1t and 4t `ThreadPoolExecutor`).
//! - Large-file (`> 256 KiB`) parallel quote-free and quoted filter-before-parse parity + batch
//!   capacity reuse.
//! - Differential test against the `duckdb` CLI when installed.

#![cfg(all(feature = "std", feature = "fmt-csv"))]

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use stury::formats::csv::{CsvOptions, CsvSource, read_csv_batches, sniff_csv};
use stury::host::{Executor, InlineExecutor, NeverCancel, ThreadPoolExecutor};
use stury::model::columnar::{
    CmpOp, LogicalType, PredicateOp, ScalarValue, ScanPredicate, VectorBatch,
};

fn collect_rows(batches: &[VectorBatch<'_>]) -> Vec<Vec<ScalarValue>> {
    let mut rows = Vec::new();
    for b in batches {
        assert!(
            b.sel.is_none(),
            "CsvSource should emit dense compacted batches"
        );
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

#[test]
fn exhaustive_chunk_boundary_embedded_newlines_1t_and_4t() {
    let pool1 = ThreadPoolExecutor::new(1);
    let pool4 = ThreadPoolExecutor::new(4);

    // Sweep prefix padding across 0..=140 so the opening `"`, embedded `\n`, embedded `\r\n`,
    // doubled `""`, and closing `"` land on EVERY offset modulo 64, 128, and 256.
    for pad in 0..=140usize {
        let filler = "a".repeat(pad);
        let csv = format!(
            "id,note,val\n\
             1,{filler},10\n\
             2,\"open\nembedded\r\nwith \"\"quotes\"\" and,commas\",20\n\
             3,\"second\nmultiline\nspanning\nchunks\",30\n\
             4,tail_row,40\n"
        );
        let bytes = csv.as_bytes();

        let (schema_ref, ref_batches) = read_csv_batches(
            bytes,
            CsvOptions::default(),
            None,
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        )
        .expect("baseline read");
        assert_eq!(schema_ref.columns.len(), 3);
        let want = collect_rows(&ref_batches);
        assert_eq!(want.len(), 4);

        for chunk_size in [64usize, 128, 256] {
            for (label, exec) in [
                ("1t", &pool1 as &dyn Executor),
                ("4t", &pool4 as &dyn Executor),
            ] {
                let (_, batches) = read_csv_batches(
                    bytes,
                    CsvOptions {
                        chunk_size,
                        ..CsvOptions::default()
                    },
                    None,
                    Vec::new(),
                    exec,
                    &NeverCancel,
                )
                .expect("chunked read");
                let got = collect_rows(&batches);
                assert_eq!(
                    got, want,
                    "mismatch at pad={pad} chunk_size={chunk_size} exec={label}"
                );
            }
        }
    }

    // Multi-chunk quoted field spanning > 4 consecutive 64-byte chunks with multiple embedded `\n`.
    let long_quoted = format!(
        "k,text,n\n1,\"{}\n{}\n{}\n{}\",100\n2,after,200\n",
        "A".repeat(70),
        "B".repeat(70),
        "C".repeat(70),
        "D".repeat(70),
    );
    let bytes = long_quoted.as_bytes();
    let (_, want_b) = read_csv_batches(
        bytes,
        CsvOptions::default(),
        None,
        Vec::new(),
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let want = collect_rows(&want_b);
    for chunk_size in [64usize, 128, 256] {
        let (_, b4) = read_csv_batches(
            bytes,
            CsvOptions {
                chunk_size,
                ..CsvOptions::default()
            },
            None,
            Vec::new(),
            &pool4,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(
            collect_rows(&b4),
            want,
            "multi-chunk span chunk_size={chunk_size}"
        );
    }
}

#[test]
fn large_file_parallel_quote_free_quoted_filter_and_batch_reuse() {
    let pool4 = ThreadPoolExecutor::new(4);

    // 1. Quote-free > 320 KiB CSV (6,000 rows -> spans multiple 2,048-row batches and multiple chunks).
    let mut csv_qf = String::with_capacity(400_000);
    csv_qf.push_str("id,region,price,flag,day\n");
    for i in 0..6_000i64 {
        let region = match i % 4 {
            0 => "us-east-1-long-region-name",
            1 => "eu-west",
            2 => "ap-south-1-long-region-name",
            _ => "sa-east",
        };
        let price = format!("{}.{:02}", i / 3, (i * 7) % 100);
        let flag = if i % 2 == 0 { "true" } else { "false" };
        let day = format!("2024-{:02}-{:02}", (i % 12) + 1, (i % 28) + 1);
        csv_qf.push_str(&format!("{i},{region},{price},{flag},{day}\n"));
    }
    assert!(csv_qf.len() > 256 * 1024);

    // Push predicates on projected columns (projection `[0, 1, 2, 3]`, filter `id >= 4000` & `flag == true`).
    let proj = [0usize, 1, 2, 3];
    let preds = vec![
        ScanPredicate {
            col: 0,
            op: PredicateOp::Cmp(CmpOp::Ge, ScalarValue::Int64(4_000)),
        },
        ScanPredicate {
            col: 3,
            op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Bool(true)),
        },
    ];

    let (_, b_inline) = read_csv_batches(
        csv_qf.as_bytes(),
        CsvOptions::default(),
        Some(&proj),
        Vec::new(),
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let expected: Vec<Vec<ScalarValue>> = collect_rows(&b_inline)
        .into_iter()
        .filter(|r| {
            matches!(r[0], ScalarValue::Int64(v) if v >= 4_000)
                && matches!(r[3], ScalarValue::Bool(true))
        })
        .collect();
    assert_eq!(expected.len(), 1_000);

    let (_, b_par) = read_csv_batches(
        csv_qf.as_bytes(),
        CsvOptions::default(),
        Some(&proj),
        preds.clone(),
        &pool4,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(collect_rows(&b_par), expected);

    // Verify zero-reallocation batch reuse via direct CsvSource worker API.
    let schema = sniff_csv(csv_qf.as_bytes(), &CsvOptions::default()).unwrap();
    let source = CsvSource::new(
        csv_qf.as_bytes(),
        schema,
        CsvOptions::default(),
        Some(&proj),
        preds,
        &pool4,
        &NeverCancel,
    )
    .unwrap();
    assert!(
        source.num_morsels() >= 2,
        "expected multiple parallel morsels on >256 KiB"
    );
    let mut state = source.new_worker_state();
    let mut batch = source.new_batch();
    let init_cap = match &batch.columns[0].data {
        stury::model::columnar::ColumnData::FlatI64(v) => v.capacity(),
        _ => unreachable!(),
    };
    let mut total_reused_rows = 0usize;
    while let Some(mut morsel) = source.claim_morsel() {
        assert!(
            !morsel.has_quotes(),
            "quote-free CSV should take quote-free path"
        );
        while source
            .next_batch(&mut morsel, &mut state, &mut batch)
            .unwrap()
        {
            total_reused_rows += batch.len();
            let cur_cap = match &batch.columns[0].data {
                stury::model::columnar::ColumnData::FlatI64(v) => v.capacity(),
                _ => unreachable!(),
            };
            assert_eq!(
                cur_cap, init_cap,
                "batch column capacity should be reused without realloc"
            );
        }
    }
    assert_eq!(total_reused_rows, 1_000);

    // 2. Quoted > 300 KiB CSV with embedded `\n` and `""`.
    let mut csv_q = String::with_capacity(350_000);
    csv_q.push_str("id,desc,amount\n");
    for i in 0..4_500i64 {
        csv_q.push_str(&format!(
            "{i},\"item #{i}\n\"\"special\"\" payload_text_0123456789\",{}.5\n",
            i % 500
        ));
    }
    assert!(csv_q.len() > 256 * 1024);

    let (_, q_1t) = read_csv_batches(
        csv_q.as_bytes(),
        CsvOptions::default(),
        None,
        Vec::new(),
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let (_, q_4t) = read_csv_batches(
        csv_q.as_bytes(),
        CsvOptions::default(),
        None,
        Vec::new(),
        &pool4,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(collect_rows(&q_4t), collect_rows(&q_1t));
}

fn find_duckdb() -> Option<PathBuf> {
    let brew = PathBuf::from("/opt/homebrew/bin/duckdb");
    if brew.is_file() {
        return Some(brew);
    }
    let out = Command::new("which").arg("duckdb").output().ok()?;
    if out.status.success() {
        let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        if !s.is_empty() {
            return Some(PathBuf::from(s));
        }
    }
    None
}

#[test]
fn differential_against_duckdb_cli() {
    let Some(duckdb) = find_duckdb() else {
        return;
    };

    let csv_data = "\
id,name,score,active,dt\n\
1,\"Alice, \"\"A\"\"\",95.25,true,2024-02-29\n\
2,\"Bob\nSecondLine\",12.5,false,1970-01-01\n\
3,Charlie,,true,2023-12-31\n\
4,\"Dana, Long String Exceeding Twelve Bytes\",10.5,true,2000-02-29\n\
5,Eve,-4.75,true,1999-01-15\n\
6,\"Frank \"\"Quoted\"\" Long Name\",100.0,true,2025-06-01\n\
7,Grace,10.5,false,2024-07-04\n";

    let tmp_path = std::env::temp_dir().join(format!("stury_csv_diff_{}.csv", std::process::id()));
    fs::write(&tmp_path, csv_data).expect("write temp csv");

    let sql = format!(
        "SELECT id, replace(name, chr(10), '<LF>'), CAST(score AS VARCHAR), active, \
         CAST(dt - DATE '1970-01-01' AS BIGINT) \
         FROM read_csv('{}', header=true) \
         WHERE score >= 10.5 AND active = true \
         ORDER BY id",
        tmp_path.display()
    );

    let output = Command::new(&duckdb)
        .args(["-list", "-noheader", "-separator", "\t", "-c", &sql])
        .output()
        .expect("run duckdb");
    let _ = fs::remove_file(&tmp_path);
    assert!(
        output.status.success(),
        "duckdb failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let duck_lines: Vec<String> = String::from_utf8(output.stdout)
        .expect("duckdb utf8")
        .lines()
        .filter(|l| !l.is_empty())
        .map(str::to_owned)
        .collect();

    let pool4 = ThreadPoolExecutor::new(4);
    let preds = vec![
        ScanPredicate {
            col: 2,
            op: PredicateOp::Cmp(CmpOp::Ge, ScalarValue::Float64(10.5)),
        },
        ScanPredicate {
            col: 3,
            op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Bool(true)),
        },
    ];
    let (schema, batches) = read_csv_batches(
        csv_data.as_bytes(),
        CsvOptions {
            chunk_size: 64,
            ..CsvOptions::default()
        },
        None,
        preds,
        &pool4,
        &NeverCancel,
    )
    .expect("stury read csv");

    assert_eq!(schema.columns[0].logical_type, LogicalType::Int64);
    assert_eq!(schema.columns[1].logical_type, LogicalType::Utf8);
    assert_eq!(schema.columns[2].logical_type, LogicalType::Float64);
    assert_eq!(schema.columns[3].logical_type, LogicalType::Bool);
    assert_eq!(schema.columns[4].logical_type, LogicalType::Date32);

    let stury_rows = collect_rows(&batches);
    assert_eq!(stury_rows.len(), duck_lines.len());

    for (row, duck_line) in stury_rows.iter().zip(duck_lines.iter()) {
        let parts: Vec<&str> = duck_line.split('\t').collect();
        assert_eq!(parts.len(), 5, "unexpected duckdb line: {duck_line}");

        let want_id: i64 = parts[0].parse().unwrap();
        let want_name = parts[1].replace("<LF>", "\n");
        let want_score: f64 = parts[2].parse().unwrap();
        let want_active: bool = parts[3].parse().unwrap();
        let want_days: i32 = parts[4].parse().unwrap();

        assert_eq!(row[0], ScalarValue::Int64(want_id));
        assert_eq!(row[1], ScalarValue::Utf8(want_name));
        assert_eq!(row[2], ScalarValue::Float64(want_score));
        assert_eq!(row[3], ScalarValue::Bool(want_active));
        assert_eq!(row[4], ScalarValue::Int32(want_days));
    }
}
