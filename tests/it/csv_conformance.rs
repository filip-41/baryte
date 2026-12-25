//! Integration conformance tests for the parallel SIMD CSV/TSV reader:
//! - Exhaustive chunk-boundary embedded-newline and quote-parity sweeps (`chunk_size = 64, 128, 256`
//!   on 1t and 4t `ThreadPoolExecutor`).
//! - Large-file (`> 256 KiB`) parallel quote-free and quoted filter-before-parse parity + batch
//!   capacity reuse.
//! - Differential test against the `duckdb` CLI when installed.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;

use stury::formats::csv::{
    CsvOptions, CsvReadAtSource, CsvSource, read_csv_batches, read_csv_read_at_batches, sniff_csv,
    sniff_csv_read_at,
};
use stury::host::{
    Executor, FileReadAt, InlineExecutor, IoError, NeverCancel, ReadAt, ThreadPoolExecutor,
};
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
                row.push(c.slice_row_scalar(r));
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
    let ok = Command::new("duckdb")
        .arg("--version")
        .output()
        .is_ok_and(|out| out.status.success());
    if ok {
        return Some(PathBuf::from("duckdb"));
    }
    assert!(
        std::env::var("STURY_REQUIRE_DUCKDB").as_deref() != Ok("1"),
        "STURY_REQUIRE_DUCKDB=1 set, but `duckdb` CLI was not found on PATH"
    );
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

/// Non-slice `ReadAt` wrapper to force true streaming/chunked `ReadAt` execution on any buffer.
struct StreamingReadAt(Vec<u8>);

impl ReadAt for StreamingReadAt {
    fn len(&self) -> u64 {
        self.0.len() as u64
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
        let start = usize::try_from(offset).map_err(|_| IoError::UnexpectedEof)?;
        let end = start.checked_add(buf.len()).ok_or(IoError::UnexpectedEof)?;
        let slice = self.0.get(start..end).ok_or(IoError::UnexpectedEof)?;
        buf.copy_from_slice(slice);
        Ok(())
    }
}

#[test]
fn read_at_exhaustive_chunk_boundary_sweep_1t_and_4t() {
    let pool1 = ThreadPoolExecutor::new(1);
    let pool4 = ThreadPoolExecutor::new(4);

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
        let want = collect_rows(&ref_batches);
        let reader: Arc<dyn ReadAt> = Arc::new(StreamingReadAt(bytes.to_vec()));
        assert_eq!(
            sniff_csv_read_at(reader.as_ref(), &CsvOptions::default()).unwrap(),
            schema_ref
        );

        for chunk_size in [64usize, 128, 256] {
            for (label, exec) in [
                ("1t", &pool1 as &dyn Executor),
                ("4t", &pool4 as &dyn Executor),
            ] {
                let (_, batches) = read_csv_read_at_batches(
                    Arc::clone(&reader),
                    CsvOptions {
                        chunk_size,
                        ..CsvOptions::default()
                    },
                    None,
                    Vec::new(),
                    exec,
                    &NeverCancel,
                )
                .expect("read_at chunked read");
                assert_eq!(
                    collect_rows(&batches),
                    want,
                    "read_at mismatch pad={pad} chunk_size={chunk_size} exec={label}"
                );
            }
        }
    }

    // Multi-chunk quoted field spanning > 4 consecutive 64-byte chunks with embedded `\n`.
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
    let reader: Arc<dyn ReadAt> = Arc::new(StreamingReadAt(bytes.to_vec()));
    for chunk_size in [64usize, 128, 256] {
        let (_, b4) = read_csv_read_at_batches(
            Arc::clone(&reader),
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
            "read_at multi-chunk span chunk_size={chunk_size}"
        );
    }
}

#[test]
fn read_at_file_large_outline_strings_filter_pushdown_and_duckdb_parity() {
    let pool1 = ThreadPoolExecutor::new(1);
    let pool4 = ThreadPoolExecutor::new(4);

    // > 320 KiB CSV exercising both 1t StreamingSingle and 4t parallel Chunks with >12 B strings,
    // embedded newlines, doubled quotes, and filter-before-parse pushdown.
    let mut csv = String::with_capacity(420_000);
    csv.push_str("id,tag,note,score,active\n");
    for i in 0..5_000i64 {
        let tag = format!("tag_{:02}", i % 50);
        let note = if i % 7 == 0 {
            format!("\"row_{i}\n\"\"quoted\"\"_long_payload_exceeding_12_bytes\"")
        } else {
            format!("plain_long_note_payload_{i:06}")
        };
        let score = format!("{}.{:02}", i % 200, (i * 13) % 100);
        let active = if i % 3 == 0 { "true" } else { "false" };
        csv.push_str(&format!("{i},{tag},{note},{score},{active}\n"));
    }
    assert!(csv.len() > 256 * 1024);

    let tmp_path =
        std::env::temp_dir().join(format!("stury_csv_read_at_{}.csv", std::process::id()));
    fs::write(&tmp_path, &csv).expect("write temp csv");

    let file_reader: Arc<dyn ReadAt> = Arc::new(FileReadAt::open(&tmp_path).expect("open file"));
    let proj = [0usize, 1, 2, 3, 4];
    let preds = vec![
        ScanPredicate {
            col: 3,
            op: PredicateOp::Cmp(CmpOp::Ge, ScalarValue::Float64(150.0)),
        },
        ScanPredicate {
            col: 4,
            op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Bool(true)),
        },
    ];

    let (schema_mem, mem_batches) = read_csv_batches(
        csv.as_bytes(),
        CsvOptions::default(),
        Some(&proj),
        preds.clone(),
        &pool4,
        &NeverCancel,
    )
    .unwrap();
    let want = collect_rows(&mem_batches);
    assert!(!want.is_empty());

    let (schema_1t, batches_1t) = read_csv_read_at_batches(
        Arc::clone(&file_reader),
        CsvOptions::default(),
        Some(&proj),
        preds.clone(),
        &pool1,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(schema_1t, schema_mem);
    assert_eq!(collect_rows(&batches_1t), want, "1t StreamingSingle parity");

    let (schema_4t, batches_4t) = read_csv_read_at_batches(
        Arc::clone(&file_reader),
        CsvOptions::default(),
        Some(&proj),
        preds.clone(),
        &pool4,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(schema_4t, schema_mem);
    assert_eq!(collect_rows(&batches_4t), want, "4t parallel Chunks parity");

    // Verify numeric + inline-only projection allocates ZERO TrackedBufs per batch via FileReadAt.
    let src_inline = CsvReadAtSource::new(
        Arc::clone(&file_reader),
        schema_4t,
        CsvOptions::default(),
        Some(&[0, 1, 3]),
        Vec::new(),
        &pool4,
        &NeverCancel,
    )
    .unwrap();
    assert!(src_inline.num_morsels() >= 2);
    let mut st = src_inline.new_worker_state();
    let mut batch = src_inline.new_batch();
    let mut counted = 0usize;
    while let Some(mut m) = src_inline.claim_morsel() {
        while src_inline
            .next_batch(&mut m, &mut st, &mut batch, &NeverCancel)
            .unwrap()
        {
            assert!(
                batch.columns.iter().all(|c| match &c.data {
                    stury::model::columnar::ColumnData::StringView { buffers, .. } =>
                        buffers.is_empty(),
                    _ => true,
                }),
                "inline <=12B strings + numerics must allocate zero TrackedBufs"
            );
            counted += batch.len();
        }
    }
    assert_eq!(counted, 5_000);
    drop(src_inline);
    drop(file_reader);

    // Exact differential test against DuckDB CLI if available.
    if let Some(duckdb) = find_duckdb() {
        let sql = format!(
            "SELECT COUNT(*), SUM(id), ROUND(SUM(score), 2) \
             FROM read_csv('{}', header=true) \
             WHERE score >= 150.0 AND active = true",
            tmp_path.display()
        );
        let output = Command::new(&duckdb)
            .args(["-list", "-noheader", "-separator", "\t", "-c", &sql])
            .output()
            .expect("run duckdb");
        assert!(
            output.status.success(),
            "duckdb failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let line = String::from_utf8(output.stdout).unwrap();
        let parts: Vec<&str> = line.trim().split('\t').collect();
        let duck_cnt: usize = parts[0].parse().unwrap();
        let duck_sum_id: i64 = parts[1].parse().unwrap();
        let duck_sum_score: f64 = parts[2].parse().unwrap();

        let mut got_sum_id = 0i64;
        let mut got_sum_score = 0.0f64;
        for r in &want {
            if let ScalarValue::Int64(id) = r[0] {
                got_sum_id += id;
            }
            if let ScalarValue::Float64(s) = r[3] {
                got_sum_score += s;
            }
        }
        assert_eq!(want.len(), duck_cnt);
        assert_eq!(got_sum_id, duck_sum_id);
        assert!((got_sum_score - duck_sum_score).abs() < 1e-2);
    }

    let _ = fs::remove_file(&tmp_path);
}

#[test]
fn read_at_single_pass_speculative_reads_approx_1x_file_bytes() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingReadAt {
        data: Vec<u8>,
        bytes_read: AtomicUsize,
    }

    impl ReadAt for CountingReadAt {
        fn len(&self) -> u64 {
            self.data.len() as u64
        }

        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
            self.bytes_read.fetch_add(buf.len(), Ordering::Relaxed);
            let start = usize::try_from(offset).map_err(|_| IoError::UnexpectedEof)?;
            let end = start.checked_add(buf.len()).ok_or(IoError::UnexpectedEof)?;
            let slice = self.data.get(start..end).ok_or(IoError::UnexpectedEof)?;
            buf.copy_from_slice(slice);
            Ok(())
        }
    }

    // Build a ~1.1 MiB clean multi-chunk CSV (25,000 rows).
    let mut csv = String::with_capacity(1_200_000);
    csv.push_str("id,tag,note,score\n");
    for i in 0..25_000i64 {
        csv.push_str(&format!(
            "{i},tag_{:02},clean_payload_row_{i:06},{}.5\n",
            i % 64,
            i % 1000
        ));
    }
    let file_len = csv.len();
    assert!(file_len > 900_000);

    let counter = Arc::new(CountingReadAt {
        data: csv.as_bytes().to_vec(),
        bytes_read: AtomicUsize::new(0),
    });
    let reader: Arc<dyn ReadAt> = Arc::clone(&counter) as Arc<dyn ReadAt>;
    let opts = CsvOptions {
        chunk_size: 128 * 1024,
        ..CsvOptions::default()
    };
    let schema = sniff_csv_read_at(reader.as_ref(), &opts).unwrap();

    // Reset counter after sniff so we measure pure scan I/O of `CsvReadAtSource`.
    counter.bytes_read.store(0, Ordering::SeqCst);

    let pool4 = ThreadPoolExecutor::new(4);
    let src = CsvReadAtSource::new(
        Arc::clone(&reader),
        schema.clone(),
        opts.clone(),
        None,
        Vec::new(),
        &pool4,
        &NeverCancel,
    )
    .unwrap();
    // `new()` itself performs zero file reads on multi-chunk inputs!
    assert_eq!(
        counter.bytes_read.load(Ordering::SeqCst),
        0,
        "CsvReadAtSource::new must not pre-read the file"
    );
    assert!(src.num_morsels() >= 6);

    let (_, batches) = read_csv_read_at_batches(
        Arc::clone(&reader),
        opts.clone(),
        None,
        Vec::new(),
        &pool4,
        &NeverCancel,
    )
    .unwrap();
    let total_rows: usize = batches.iter().map(VectorBatch::len).sum();
    assert_eq!(total_rows, 25_000);

    // Total bytes read across sniff (~32 KiB) + single-pass parallel scan (~1× file_len plus at
    // most a couple preempted chunk boundary lookaheads under slow CI scheduling) must stay well
    // below 1.5× file_len (old 2-pass was >2.0×).
    let bytes_read = counter.bytes_read.load(Ordering::SeqCst);
    assert!(
        bytes_read < file_len + file_len / 2,
        "expected <1.5x file bytes read (file_len={file_len}), got {bytes_read} ({:.2}x)",
        bytes_read as f64 / file_len as f64
    );

    // Out-of-order single-thread draining (morsel N-1 before morsel 0) must stay deadlock-free
    // and produce exact parity with ~1x I/O.
    let counter_ooo = Arc::new(CountingReadAt {
        data: csv.as_bytes().to_vec(),
        bytes_read: AtomicUsize::new(0),
    });
    let src_ooo = CsvReadAtSource::new(
        Arc::clone(&counter_ooo) as Arc<dyn ReadAt>,
        schema,
        opts,
        None,
        Vec::new(),
        &pool4,
        &NeverCancel,
    )
    .unwrap();
    let mut morsels = Vec::new();
    while let Some(m) = src_ooo.claim_morsel() {
        morsels.push(m);
    }
    morsels.reverse();
    let mut st = src_ooo.new_worker_state();
    let mut batch = src_ooo.new_batch();
    let mut ooo_rows = 0usize;
    for mut m in morsels {
        while src_ooo
            .next_batch(&mut m, &mut st, &mut batch, &NeverCancel)
            .unwrap()
        {
            ooo_rows += batch.len();
        }
    }
    assert_eq!(ooo_rows, 25_000);
    let ooo_bytes = counter_ooo.bytes_read.load(Ordering::SeqCst);
    assert!(
        ooo_bytes < file_len + file_len / 10,
        "out-of-order drain should still read ~1x file bytes, got {ooo_bytes} vs {file_len}"
    );

    // Concurrent reverse-order draining exercises `resolve_entry_in_quote` vs `load_raw_chunk`
    // CAS contention with budgeted slabs and must release exact budget on drop.
    struct AtomicBudget {
        used: AtomicUsize,
    }
    impl stury::model::columnar::BudgetAccount for AtomicBudget {
        fn try_reserve(&self, bytes: usize) -> bool {
            self.used.fetch_add(bytes, Ordering::AcqRel);
            true
        }
        fn release(&self, bytes: usize) {
            self.used.fetch_sub(bytes, Ordering::AcqRel);
        }
    }
    let race_budget = Arc::new(AtomicBudget {
        used: AtomicUsize::new(0),
    });
    {
        let src_race =
            Arc::new(
                CsvReadAtSource::new(
                    Arc::clone(&counter_ooo) as Arc<dyn ReadAt>,
                    sniff_csv_read_at(counter_ooo.as_ref(), &CsvOptions::default()).unwrap(),
                    CsvOptions {
                        chunk_size: 128 * 1024,
                        ..CsvOptions::default()
                    },
                    None,
                    Vec::new(),
                    &pool4,
                    &NeverCancel,
                )
                .unwrap()
                .with_budget(
                    Arc::clone(&race_budget) as Arc<dyn stury::model::columnar::BudgetAccount>
                ),
            );
        let mut all_morsels = Vec::new();
        while let Some(m) = src_race.claim_morsel() {
            all_morsels.push(m);
        }
        all_morsels.reverse();
        let queue = std::sync::Mutex::new(all_morsels);
        let total = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    let mut ws = src_race.new_worker_state();
                    let mut b = src_race.new_batch();
                    loop {
                        let next = queue.lock().unwrap().pop();
                        let Some(mut m) = next else { break };
                        while src_race
                            .next_batch(&mut m, &mut ws, &mut b, &NeverCancel)
                            .unwrap()
                        {
                            total.fetch_add(b.len(), Ordering::Relaxed);
                        }
                    }
                });
            }
        });
        assert_eq!(total.load(Ordering::Acquire), 25_000);
    }
    assert_eq!(race_budget.used.load(Ordering::Acquire), 0);

    // Speculative hit error must return directly without performing tail lookahead I/O past chunk.
    struct MaxOffsetReadAt {
        data: Vec<u8>,
        max_end: AtomicUsize,
    }
    impl ReadAt for MaxOffsetReadAt {
        fn len(&self) -> u64 {
            self.data.len() as u64
        }
        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
            let s = usize::try_from(offset).map_err(|_| IoError::UnexpectedEof)?;
            let e = s.checked_add(buf.len()).ok_or(IoError::UnexpectedEof)?;
            self.max_end.fetch_max(e, Ordering::SeqCst);
            buf.copy_from_slice(self.data.get(s..e).ok_or(IoError::UnexpectedEof)?);
            Ok(())
        }
    }
    // Insert a malformed column-count row inside chunk 1 (at ~128..256 B) with chunk 2 trailing.
    let err_chunk_size = 128usize;
    let mut bad_bytes = b"a,b\n".to_vec();
    while bad_bytes.len() < err_chunk_size + 16 {
        bad_bytes.extend_from_slice(b"1,2\n");
    }
    bad_bytes.extend_from_slice(b"1,2,EXTRA_COL\n");
    while bad_bytes.len() < err_chunk_size * 3 + 64 {
        bad_bytes.extend_from_slice(b"3,4\n");
    }
    let err_reader = Arc::new(MaxOffsetReadAt {
        data: bad_bytes,
        max_end: AtomicUsize::new(0),
    });
    let err_opts = CsvOptions {
        chunk_size: err_chunk_size,
        reject_errors: true,
        ..CsvOptions::default()
    };
    let err_schema = sniff_csv_read_at(err_reader.as_ref(), &err_opts).unwrap();
    let chunk1_end = err_schema.data_start + err_chunk_size * 2;
    err_reader.max_end.store(0, Ordering::SeqCst);
    let err_src = CsvReadAtSource::new(
        Arc::clone(&err_reader) as Arc<dyn ReadAt>,
        err_schema,
        err_opts,
        None,
        Vec::new(),
        &pool4,
        &NeverCancel,
    )
    .unwrap();
    let _m0 = err_src.claim_morsel().unwrap();
    let mut m1 = err_src.claim_morsel().unwrap();
    let mut ws = err_src.new_worker_state();
    let mut b = err_src.new_batch();
    // Claiming chunk 1 before chunk 0 enters the speculative decode path and hits ColumnCountMismatch.
    let err = err_src
        .next_batch(&mut m1, &mut ws, &mut b, &NeverCancel)
        .unwrap_err();
    assert!(matches!(
        err,
        stury::formats::csv::CsvError::ColumnCountMismatch { .. }
    ));
    assert!(
        err_reader.max_end.load(Ordering::SeqCst) <= chunk1_end,
        "speculative hit error should not read tail past chunk 1 ({} > {})",
        err_reader.max_end.load(Ordering::SeqCst),
        chunk1_end
    );
}

#[test]
fn read_at_never_spins_on_stalled_worker_and_bounds_out_of_order_slabs() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Condvar, Mutex};
    use std::time::Duration;
    use stury::model::columnar::BudgetAccount;

    // 1. Adversarial ReadAt mock: stalls the FIRST read of offset `data_start` (chunk 0) until
    //    another worker finishes chunk 1! If chunk 1's worker spun waiting on chunk 0's worker,
    //    this test would deadlock/timeout; with lock-free non-blocking resolution, chunk 1
    //    computes chunk 0's parity independently and unblocks chunk 0 immediately.
    struct StallingFirstChunkReadAt {
        data: Vec<u8>,
        data_start: u64,
        first_chunk0_stalled: AtomicBool,
        chunk1_done: (Mutex<bool>, Condvar),
    }

    impl ReadAt for StallingFirstChunkReadAt {
        fn len(&self) -> u64 {
            self.data.len() as u64
        }

        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
            if offset == self.data_start && !self.first_chunk0_stalled.swap(true, Ordering::AcqRel)
            {
                let (lock, cv) = &self.chunk1_done;
                let mut done = lock.lock().unwrap();
                let wait_res = cv
                    .wait_timeout_while(done, Duration::from_secs(5), |d| !*d)
                    .unwrap();
                done = wait_res.0;
                assert!(
                    *done,
                    "chunk 1 worker blocked on chunk 0 worker (inter-worker wait detected)"
                );
            }
            let s = usize::try_from(offset).map_err(|_| IoError::UnexpectedEof)?;
            let e = s.checked_add(buf.len()).ok_or(IoError::UnexpectedEof)?;
            buf.copy_from_slice(self.data.get(s..e).ok_or(IoError::UnexpectedEof)?);
            Ok(())
        }
    }

    let mut csv = String::with_capacity(64 * 1024);
    csv.push_str("id,val\n");
    for i in 0..2_000i64 {
        csv.push_str(&format!("{i},row_{i:06}\n"));
    }
    let bytes = csv.as_bytes().to_vec();
    let opts = CsvOptions {
        chunk_size: 2048,
        ..CsvOptions::default()
    };
    let schema = sniff_csv(&bytes, &opts).unwrap();
    let mock = Arc::new(StallingFirstChunkReadAt {
        data: bytes.clone(),
        data_start: schema.data_start as u64,
        first_chunk0_stalled: AtomicBool::new(false),
        chunk1_done: (Mutex::new(false), Condvar::new()),
    });
    let pool2 = ThreadPoolExecutor::new(2);
    let src = Arc::new(
        CsvReadAtSource::new(
            Arc::clone(&mock) as Arc<dyn ReadAt>,
            schema.clone(),
            opts.clone(),
            None,
            Vec::new(),
            &pool2,
            &NeverCancel,
        )
        .unwrap(),
    );
    assert!(src.num_morsels() >= 4);

    let mut m0 = src.claim_morsel().unwrap();
    let mut m1 = src.claim_morsel().unwrap();
    assert_eq!(m0.chunk_idx(), 0);
    assert_eq!(m1.chunk_idx(), 1);

    let src0 = Arc::clone(&src);
    let src1 = Arc::clone(&src);
    let mock1 = Arc::clone(&mock);
    let (r0, r1) = std::thread::scope(|s| {
        let t0 = s.spawn(move || {
            let mut ws = src0.new_worker_state();
            let mut b = src0.new_batch();
            let mut rows = 0usize;
            while src0
                .next_batch(&mut m0, &mut ws, &mut b, &NeverCancel)
                .unwrap()
            {
                rows += b.len();
            }
            rows
        });
        // Give thread 0 a brief head start to enter its stalled read of chunk 0, then run chunk 1.
        std::thread::sleep(Duration::from_millis(10));
        let t1 = s.spawn(move || {
            let mut ws = src1.new_worker_state();
            let mut b = src1.new_batch();
            let mut rows = 0usize;
            while src1
                .next_batch(&mut m1, &mut ws, &mut b, &NeverCancel)
                .unwrap()
            {
                rows += b.len();
            }
            let (lock, cv) = &mock1.chunk1_done;
            *lock.lock().unwrap() = true;
            cv.notify_all();
            rows
        });
        (t0.join().unwrap(), t1.join().unwrap())
    });
    assert!(r0 > 0 && r1 > 0);

    // 2. Bounded slab memory on reverse-order draining across many chunks (`num_chunks >> 2W + 2`)
    //    with a tight `BudgetAccount` that only allows 2 chunk slabs + tiny tail slack!
    struct CappedBudget {
        limit: usize,
        used: AtomicUsize,
        peak: AtomicUsize,
    }
    impl BudgetAccount for CappedBudget {
        fn try_reserve(&self, bytes: usize) -> bool {
            let mut cur = self.used.load(Ordering::Relaxed);
            loop {
                let next = cur.saturating_add(bytes);
                if next > self.limit {
                    return false;
                }
                match self.used.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        self.peak.fetch_max(next, Ordering::Relaxed);
                        return true;
                    }
                    Err(actual) => cur = actual,
                }
            }
        }
        fn release(&self, bytes: usize) {
            self.used.fetch_sub(bytes, Ordering::AcqRel);
        }
    }
    struct PlainReadAt(Vec<u8>);
    impl ReadAt for PlainReadAt {
        fn len(&self) -> u64 {
            self.0.len() as u64
        }
        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
            let s = usize::try_from(offset).map_err(|_| IoError::UnexpectedEof)?;
            let e = s.checked_add(buf.len()).ok_or(IoError::UnexpectedEof)?;
            buf.copy_from_slice(self.0.get(s..e).ok_or(IoError::UnexpectedEof)?);
            Ok(())
        }
    }

    // 2048 B chunks across ~30 KiB => ~15 chunks, while budget only allows 2 slabs (4096 B).
    let tight_budget = Arc::new(CappedBudget {
        limit: 4096,
        used: AtomicUsize::new(0),
        peak: AtomicUsize::new(0),
    });
    {
        let src_bounded = CsvReadAtSource::new(
            Arc::new(PlainReadAt(bytes.clone())) as Arc<dyn ReadAt>,
            schema,
            opts,
            Some(&[0]), // numeric-only so slabs stay strictly bounded to chunk slabs
            Vec::new(),
            &pool2,
            &NeverCancel,
        )
        .unwrap()
        .with_budget(Arc::clone(&tight_budget) as Arc<dyn BudgetAccount>);
        assert!(src_bounded.num_morsels() >= 12);

        let mut morsels = Vec::new();
        while let Some(m) = src_bounded.claim_morsel() {
            morsels.push(m);
        }
        morsels.reverse();

        let mut ws = src_bounded.new_worker_state();
        let mut b = src_bounded.new_batch();
        let mut total = 0usize;
        for mut m in morsels {
            while src_bounded
                .next_batch(&mut m, &mut ws, &mut b, &NeverCancel)
                .unwrap()
            {
                total += b.len();
            }
        }
        assert_eq!(total, 2_000);
        assert!(tight_budget.peak.load(Ordering::Relaxed) <= 4096);
    }
    assert_eq!(tight_budget.used.load(Ordering::Acquire), 0);
}

#[test]
fn read_at_shares_chunk_slab_zero_copy_for_long_unescaped_strings_and_raw_prefilter() {
    use std::sync::atomic::{AtomicI64, Ordering};
    use stury::formats::csv::CsvRawPrefilter;
    use stury::model::columnar::BufferBacking;

    struct PlainReadAt(Vec<u8>);
    impl ReadAt for PlainReadAt {
        fn len(&self) -> u64 {
            self.0.len() as u64
        }
        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
            let s = usize::try_from(offset).map_err(|_| IoError::UnexpectedEof)?;
            let e = s.checked_add(buf.len()).ok_or(IoError::UnexpectedEof)?;
            buf.copy_from_slice(self.0.get(s..e).ok_or(IoError::UnexpectedEof)?);
            Ok(())
        }
    }

    // Build 5,000 rows (> 2 batches of 2,048 rows inside one chunk) with >12 B unescaped strings
    // plus occasional escaped `""` strings so both zero-copy slab sharing and unescape paths run.
    let mut csv = String::with_capacity(512 * 1024);
    csv.push_str("id,region,payload\n");
    for i in 0..5_000i64 {
        let region = if i % 4 == 0 {
            "north_america_west_region"
        } else if i % 4 == 1 {
            "europe_central_region"
        } else if i % 4 == 2 {
            "asia_pacific_south_region"
        } else {
            ""
        };
        if i % 500 == 0 {
            csv.push_str(&format!(
                "{i},{region},\"escaped_\"\"quoted\"\"_payload_row_{i:06}\"\n"
            ));
        } else {
            csv.push_str(&format!(
                "{i},{region},long_unescaped_zero_copy_payload_row_{i:06}\n"
            ));
        }
    }
    let bytes = csv.as_bytes().to_vec();
    let opts = CsvOptions {
        chunk_size: 512 * 1024,
        ..CsvOptions::default()
    };
    let schema = sniff_csv(&bytes, &opts).unwrap();
    let reader: Arc<dyn ReadAt> = Arc::new(PlainReadAt(bytes.clone()));

    let src = CsvReadAtSource::new(
        Arc::clone(&reader),
        schema.clone(),
        opts.clone(),
        None,
        Vec::new(),
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let mut m = src.claim_morsel().unwrap();
    let mut ws = src.new_worker_state();
    let mut batches = Vec::new();
    loop {
        let mut b = src.new_batch();
        if !src
            .next_batch(&mut m, &mut ws, &mut b, &NeverCancel)
            .unwrap()
        {
            break;
        }
        batches.push(b);
    }
    assert!(batches.len() >= 3);
    // All batches decoded from the same chunk MUST share the exact same `Arc<TrackedBuf>` slab at
    // column 1's `buffers[0]` via pointer identity (zero copies of >12 B unescaped strings!).
    fn col_buf0<'a, 'src>(
        b: &'a stury::model::columnar::VectorBatch<'src>,
    ) -> &'a BufferBacking<'src> {
        match &b.columns[1].data {
            stury::model::columnar::ColumnData::StringView { buffers, .. } => &buffers[0],
            other => panic!("expected StringView column 1, got {other:?}"),
        }
    }
    let first_arc = match col_buf0(&batches[0]) {
        BufferBacking::Owned { buf, .. } => Arc::clone(buf),
        other => panic!("expected Owned chunk slab at buffers[0], got {other:?}"),
    };
    for (bi, b) in batches.iter().enumerate() {
        match col_buf0(b) {
            BufferBacking::Owned { buf, .. } => {
                assert!(
                    Arc::ptr_eq(&first_arc, buf),
                    "batch {bi} must share the exact same chunk slab Arc"
                );
            }
            other => panic!("batch {bi} expected Owned chunk slab, got {other:?}"),
        }
    }
    let want_all = collect_rows(
        &read_csv_batches(
            &bytes,
            opts.clone(),
            None,
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap()
        .1,
    );
    assert_eq!(collect_rows(&batches), want_all);

    // Raw-slice pre-filter hook: reject non-matching rows before decoding, including dynamic
    // runtime tightening, on both `CsvSource` and `CsvReadAtSource`.
    struct DynamicRegionAndIdPrefilter {
        col: usize,
        target: &'static [u8],
    }
    impl CsvRawPrefilter for DynamicRegionAndIdPrefilter {
        fn projected_col(&self) -> usize {
            self.col
        }
        fn matches_raw(&self, field: Option<&[u8]>) -> bool {
            field == Some(self.target)
        }
    }

    struct DynamicMinIdPrefilter {
        col: usize,
        min_id: AtomicI64,
    }
    impl CsvRawPrefilter for DynamicMinIdPrefilter {
        fn projected_col(&self) -> usize {
            self.col
        }
        fn matches_raw(&self, field: Option<&[u8]>) -> bool {
            let Some(raw) = field else { return false };
            let Ok(s) = core::str::from_utf8(raw) else {
                return false;
            };
            s.parse::<i64>()
                .is_ok_and(|v| v >= self.min_id.load(Ordering::Acquire))
        }
    }

    // Out-of-bounds projected column is rejected cleanly.
    let bad_pf = Arc::new(DynamicRegionAndIdPrefilter {
        col: 9,
        target: b"x",
    });
    let err = CsvSource::new(
        &bytes,
        schema.clone(),
        opts.clone(),
        None,
        Vec::new(),
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap()
    .with_raw_prefilter(bad_pf)
    .err()
    .expect("out-of-bounds prefilter col should fail");
    assert!(matches!(
        err,
        stury::formats::csv::CsvError::InvalidColumnIndex { index: 9, .. }
    ));

    let region_pf = Arc::new(DynamicRegionAndIdPrefilter {
        col: 1,
        target: b"europe_central_region",
    });
    let id_pf = Arc::new(DynamicMinIdPrefilter {
        col: 0,
        min_id: AtomicI64::new(4000),
    });

    // Combine raw prefilters with a pushed `ScanPredicate` (`id < 4500`).
    let pred = ScanPredicate {
        col: 0,
        op: PredicateOp::Cmp(CmpOp::Lt, ScalarValue::Int64(4500)),
    };
    let slice_src = CsvSource::new(
        &bytes,
        schema.clone(),
        opts.clone(),
        None,
        vec![pred.clone()],
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap()
    .with_raw_prefilters(vec![
        Arc::clone(&region_pf) as Arc<dyn CsvRawPrefilter>,
        Arc::clone(&id_pf) as Arc<dyn CsvRawPrefilter>,
    ])
    .unwrap();
    let mut slice_rows = Vec::new();
    let mut sws = slice_src.new_worker_state();
    let mut sb = slice_src.new_batch();
    while let Some(mut sm) = slice_src.claim_morsel() {
        while slice_src.next_batch(&mut sm, &mut sws, &mut sb).unwrap() {
            slice_rows.extend(collect_rows(core::slice::from_ref(&sb)));
        }
    }

    let ra_src = CsvReadAtSource::new(
        reader,
        schema,
        opts,
        None,
        vec![pred],
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap()
    .with_raw_prefilters(vec![
        region_pf as Arc<dyn CsvRawPrefilter>,
        id_pf as Arc<dyn CsvRawPrefilter>,
    ])
    .unwrap();
    let mut ra_rows = Vec::new();
    let mut rws = ra_src.new_worker_state();
    let mut rb = ra_src.new_batch();
    while let Some(mut rm) = ra_src.claim_morsel() {
        while ra_src
            .next_batch(&mut rm, &mut rws, &mut rb, &NeverCancel)
            .unwrap()
        {
            ra_rows.extend(collect_rows(core::slice::from_ref(&rb)));
        }
    }

    let expected: Vec<_> = want_all
        .into_iter()
        .filter(|r| {
            matches!(&r[0], ScalarValue::Int64(v) if (4000..4500).contains(v))
                && matches!(&r[1], ScalarValue::Utf8(s) if s == "europe_central_region")
        })
        .collect();
    assert!(!expected.is_empty());
    assert_eq!(slice_rows, expected);
    assert_eq!(ra_rows, expected);
}

#[test]
fn csv_wide_row0_cr_before_delim_strict_row0_quotes_budget_and_leading_blanks() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use stury::formats::csv::CsvError;
    use stury::model::columnar::BudgetAccount;

    struct VecReadAt(Vec<u8>);
    impl ReadAt for VecReadAt {
        fn len(&self) -> u64 {
            self.0.len() as u64
        }
        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
            let start = offset as usize;
            let end = start + buf.len();
            if end > self.0.len() {
                return Err(IoError::UnexpectedEof);
            }
            buf.copy_from_slice(&self.0[start..end]);
            Ok(())
        }
    }

    struct TightBudget {
        limit: usize,
        used: AtomicUsize,
    }
    impl BudgetAccount for TightBudget {
        fn try_reserve(&self, bytes: usize) -> bool {
            let mut cur = self.used.load(Ordering::Acquire);
            loop {
                let next = cur.saturating_add(bytes);
                if next > self.limit {
                    return false;
                }
                match self.used.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return true,
                    Err(actual) => cur = actual,
                }
            }
        }
        fn release(&self, bytes: usize) {
            self.used.fetch_sub(bytes, Ordering::AcqRel);
        }
    }

    // 1. >32 KiB Row 0 header & delimiter classification (CSV + TSV, slice + ReadAt).
    for delim in *b",\t" {
        let sep = delim as char;
        let mut data = String::new();
        for i in 0..4000usize {
            if i > 0 {
                data.push(sep);
            }
            data.push_str(&format!("col_{i:06}"));
        }
        data.push('\n');
        for i in 0..4000usize {
            if i > 0 {
                data.push(sep);
            }
            data.push_str(&format!("{i}"));
        }
        data.push('\n');
        assert!(data.find('\n').unwrap() > 32 * 1024);

        let s_slice = sniff_csv(data.as_bytes(), &CsvOptions::default()).unwrap();
        let s_ra = sniff_csv_read_at(&VecReadAt(data.as_bytes().to_vec()), &CsvOptions::default())
            .unwrap();
        for s in [&s_slice, &s_ra] {
            assert_eq!(s.delimiter, delim);
            assert!(s.has_header);
            assert_eq!(s.columns.len(), 4000);
            assert_eq!(s.columns[0].name, "col_000000");
            assert_eq!(s.columns[0].logical_type, LogicalType::Int64);
        }
    }

    // 2. `\r` before delim keeps sniffer and scanner consistent (`123\r` -> Utf8, no TypeParseError).
    let cr_delim = b"a,b\n123\r,ok\n456,ok\n";
    let (cr_schema, cr_batches) = read_csv_batches(
        cr_delim,
        CsvOptions::default(),
        None,
        vec![],
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(cr_schema.columns[0].logical_type, LogicalType::Utf8);
    assert_eq!(collect_rows(&cr_batches).len(), 2);

    // 3. Strict mode (`reject_errors: true`) rejects malformed quotes in Row 0.
    assert!(matches!(
        sniff_csv(b"\"id\"garbage,val\n1,2\n", &CsvOptions::default()),
        Err(CsvError::MalformedQuote { .. })
    ));
    assert!(matches!(
        sniff_csv(b"a\"b,val\n1,2\n", &CsvOptions::default()),
        Err(CsvError::MalformedQuote { .. })
    ));

    // 4. CsvReadAtSource releases previous slab/window before acquiring next under tight BudgetAccount.
    let mut multi = String::from("id,payload\n");
    for i in 0..40usize {
        multi.push_str(&format!("{i},long_outline_string_payload_value_{i:04}\n"));
    }
    let multi_bytes = multi.into_bytes();
    let multi_schema = sniff_csv(&multi_bytes, &CsvOptions::default()).unwrap();
    let eff_chunk = 128usize;

    // Speculative mode with tight budget = 1 * eff_chunk + small headroom (no 2x slab overlap).
    let budget_spec = Arc::new(TightBudget {
        limit: eff_chunk + 64,
        used: AtomicUsize::new(0),
    });
    let src_spec = CsvReadAtSource::new(
        Arc::new(VecReadAt(multi_bytes)),
        multi_schema,
        CsvOptions {
            chunk_size: eff_chunk,
            ..CsvOptions::default()
        },
        None,
        vec![],
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap()
    .with_budget(Arc::clone(&budget_spec) as Arc<dyn BudgetAccount>);
    let mut ws = src_spec.new_worker_state();
    let mut batch = src_spec.new_batch();
    let mut spec_rows = 0usize;
    while let Some(mut m) = src_spec.claim_morsel() {
        while src_spec
            .next_batch(&mut m, &mut ws, &mut batch, &NeverCancel)
            .unwrap()
        {
            spec_rows += batch.len();
        }
    }
    assert_eq!(spec_rows, 40);

    // StreamingSingle mode (>=256 KiB data with 1 worker) under tight budget (1 window + headroom).
    let mut big = String::from("id,payload\n");
    let big_rows = 7000usize;
    for i in 0..big_rows {
        big.push_str(&format!("{i},long_streaming_single_payload_row_{i:06}\n"));
    }
    let big_bytes = big.into_bytes();
    assert!(big_bytes.len() > 256 * 1024);
    let big_schema = sniff_csv(&big_bytes, &CsvOptions::default()).unwrap();
    let stream_chunk = 256 * 1024usize;
    let budget_stream = Arc::new(TightBudget {
        limit: stream_chunk + 4096,
        used: AtomicUsize::new(0),
    });
    let src_stream = CsvReadAtSource::new(
        Arc::new(VecReadAt(big_bytes)),
        big_schema,
        CsvOptions {
            chunk_size: stream_chunk,
            ..CsvOptions::default()
        },
        None,
        vec![],
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap()
    .with_budget(Arc::clone(&budget_stream) as Arc<dyn BudgetAccount>);
    let mut sws = src_stream.new_worker_state();
    let mut sbatch = src_stream.new_batch();
    let mut stream_rows = 0usize;
    while let Some(mut m) = src_stream.claim_morsel() {
        while src_stream
            .next_batch(&mut m, &mut sws, &mut sbatch, &NeverCancel)
            .unwrap()
        {
            stream_rows += sbatch.len();
        }
    }
    assert_eq!(stream_rows, big_rows);

    // 5. sniff_csv_read_at handles >=32 KiB of leading blank lines with exact parity.
    let mut blank_prefixed = vec![b'\n'; 33_000];
    blank_prefixed.extend_from_slice(b"a,b\n1,2\n3,4\n");
    let bs_slice = sniff_csv(&blank_prefixed, &CsvOptions::default()).unwrap();
    let bs_ra =
        sniff_csv_read_at(&VecReadAt(blank_prefixed.clone()), &CsvOptions::default()).unwrap();
    assert_eq!(bs_ra.columns.len(), 2);
    assert_eq!(bs_ra.data_start, bs_slice.data_start);
    assert_eq!(bs_ra.columns[0].name, "a");
    assert_eq!(bs_ra.columns[0].logical_type, LogicalType::Int64);
}

#[test]
fn speculative_chunking_boundary_refutation_late_quote_and_fused_predicates() {
    let pool4 = ThreadPoolExecutor::new(4);

    // 1. Boundary-inside-quote refutation on >256 KiB parallel slice CSV:
    //    Place a multiline quoted field straddling the exact 64 KiB boundary so speculative
    //    `in_quote = false` MUST refute and rewind to exact parity without losing or splitting rows.
    let mut csv_refute = String::with_capacity(320 * 1024);
    csv_refute.push_str("id,tag,val\n");
    let mut id = 0i64;
    while csv_refute.len() < 64 * 1024 - 24 {
        csv_refute.push_str(&format!("{id},plain_{:04},{}.5\n", id % 50, id % 100));
        id += 1;
    }
    // Insert a multiline quoted field that straddles the 64 KiB chunk boundary!
    csv_refute.push_str(&format!(
        "{id},\"straddle_open\nembedded_line_1\r\nwith_\"\"doubled\"\"_quote\nstraddle_close\",999.25\n"
    ));
    id += 1;
    while csv_refute.len() < 280 * 1024 {
        csv_refute.push_str(&format!("{id},plain_{:04},{}.5\n", id % 50, id % 100));
        id += 1;
    }
    let bytes = csv_refute.as_bytes();
    let (_, ref_1t) = read_csv_batches(
        bytes,
        CsvOptions::default(),
        None,
        Vec::new(),
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let (_, par_4t) = read_csv_batches(
        bytes,
        CsvOptions::default(),
        None,
        Vec::new(),
        &pool4,
        &NeverCancel,
    )
    .unwrap();
    let want_all = collect_rows(&ref_1t);
    assert_eq!(collect_rows(&par_4t), want_all);

    // 2. Late quote inside a speculatively quote-free chunk (0 quotes in head or boundaries,
    //    single quoted field with embedded comma + doubled quotes buried mid-chunk!).
    let mut csv_late_q = String::with_capacity(320 * 1024);
    csv_late_q.push_str("id,tag,val\n");
    for i in 0..8_000i64 {
        if i == 2_500 {
            csv_late_q.push_str("2500,\"late, \"\"quoted\"\" cell\",42.5\n");
        } else {
            csv_late_q.push_str(&format!("{i},tag_{:03},{}.5\n", i % 100, i % 50));
        }
    }
    let lq_bytes = csv_late_q.as_bytes();
    let (_, lq_1t) = read_csv_batches(
        lq_bytes,
        CsvOptions::default(),
        None,
        Vec::new(),
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let (_, lq_4t) = read_csv_batches(
        lq_bytes,
        CsvOptions::default(),
        None,
        Vec::new(),
        &pool4,
        &NeverCancel,
    )
    .unwrap();
    let lq_rows = collect_rows(&lq_4t);
    assert_eq!(lq_rows, collect_rows(&lq_1t));
    assert_eq!(
        lq_rows[2_500][1],
        ScalarValue::Utf8(String::from("late, \"quoted\" cell"))
    );

    // 3. Fused raw-slice `ScanPredicate` parity across Eq, Between, InList, and Float64 on both
    //    strict (`reject_errors = true`) and lenient (`reject_errors = false`) modes.
    for reject_errors in [true, false] {
        let preds = vec![
            ScanPredicate {
                col: 0,
                op: PredicateOp::Between {
                    lo: ScalarValue::Int64(100),
                    hi: ScalarValue::Int64(5_000),
                    lo_inclusive: true,
                    hi_inclusive: true,
                },
            },
            ScanPredicate {
                col: 1,
                op: PredicateOp::InList(vec![
                    ScalarValue::Utf8(String::from("tag_042")),
                    ScalarValue::Utf8(String::from("late, \"quoted\" cell")),
                ]),
            },
            ScanPredicate {
                col: 2,
                op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Float64(42.5)),
            },
        ];
        let opts = CsvOptions {
            reject_errors,
            ..CsvOptions::default()
        };
        let (_, filt) =
            read_csv_batches(lq_bytes, opts, None, preds, &pool4, &NeverCancel).unwrap();
        let got = collect_rows(&filt);
        let expected: Vec<Vec<ScalarValue>> = lq_rows
            .iter()
            .filter(|r| {
                matches!(r[0], ScalarValue::Int64(v) if (100..=5_000).contains(&v))
                    && matches!(&r[1], ScalarValue::Utf8(s) if s == "tag_042" || s == "late, \"quoted\" cell")
                    && matches!(r[2], ScalarValue::Float64(v) if v == 42.5)
            })
            .cloned()
            .collect();
        assert_eq!(
            got, expected,
            "fused predicate mismatch reject_errors={reject_errors}"
        );
        assert!(!expected.is_empty());
    }
}

#[test]
fn multi_offset_sniffing_catches_late_schema_drift_without_quote_corruption() {
    struct NonSliceReadAt(Vec<u8>);
    impl ReadAt for NonSliceReadAt {
        fn len(&self) -> u64 {
            self.0.len() as u64
        }
        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
            let start = usize::try_from(offset).map_err(|_| IoError::UnexpectedEof)?;
            let end = start.checked_add(buf.len()).ok_or(IoError::UnexpectedEof)?;
            buf.copy_from_slice(self.0.get(start..end).ok_or(IoError::UnexpectedEof)?);
            Ok(())
        }
    }

    // 1. Late-file schema drift (> 80 KiB): first 32 KiB looks like (Int64, Int64, Date32),
    //    middle drifts col 1 to Float64 (`12.75`), tail drifts col 2 to Utf8 (`not_a_date`).
    let mut drift = String::with_capacity(112 * 1024);
    drift.push_str("id,amount,dt\n");
    for i in 0..5_000usize {
        if i == 2_600 {
            drift.push_str(&format!("{i},12.75,2024-01-15\n"));
        } else if i == 4_990 {
            drift.push_str(&format!("{i},99,not_a_date\n"));
        } else {
            drift.push_str(&format!("{i},{},2024-01-15\n", i % 100));
        }
    }
    let drift_bytes = drift.into_bytes();
    assert!(drift_bytes.len() > 80 * 1024);

    let s_slice = sniff_csv(&drift_bytes, &CsvOptions::default()).unwrap();
    let s_ra =
        sniff_csv_read_at(&NonSliceReadAt(drift_bytes.clone()), &CsvOptions::default()).unwrap();
    assert_eq!(s_slice, s_ra);
    assert_eq!(s_ra.columns[0].logical_type, LogicalType::Int64);
    assert_eq!(s_ra.columns[1].logical_type, LogicalType::Float64);
    assert_eq!(s_ra.columns[2].logical_type, LogicalType::Utf8);

    // Must parse cleanly in strict mode without TypeParseError!
    let (_, batches) = read_csv_read_at_batches(
        Arc::new(NonSliceReadAt(drift_bytes)),
        CsvOptions {
            reject_errors: true,
            ..CsvOptions::default()
        },
        None,
        Vec::new(),
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let total: usize = batches.iter().map(VectorBatch::len).sum();
    assert_eq!(total, 5_000);

    // 2. Multiline quoted field landing at the middle seek offset must NOT falsely widen Int64 col.
    let mut quoted_mid = String::with_capacity(96 * 1024);
    quoted_mid.push_str("id,note,score\n");
    for i in 0..1_500usize {
        quoted_mid.push_str(&format!("{i},normal_text_payload_{i:04},42\n"));
    }
    // Insert a large multiline quoted cell covering the middle of the file.
    quoted_mid.push_str("1500,\"");
    for j in 0..400usize {
        quoted_mid.push_str(&format!("embedded_line_{j}_no_commas\n"));
    }
    quoted_mid.push_str("\",42\n");
    for i in 1_501..3_000usize {
        quoted_mid.push_str(&format!("{i},normal_text_payload_{i:04},42\n"));
    }
    let qm_bytes = quoted_mid.into_bytes();
    let s_qm = sniff_csv_read_at(&NonSliceReadAt(qm_bytes), &CsvOptions::default()).unwrap();
    assert_eq!(s_qm.columns[0].logical_type, LogicalType::Int64);
    assert_eq!(s_qm.columns[1].logical_type, LogicalType::Utf8);
    assert_eq!(s_qm.columns[2].logical_type, LogicalType::Int64);
}

#[test]
fn speculative_slice_chunking_sound_on_multiline_quoted_field_with_fake_rows() {
    use stury::host::OwnedReadAt;

    let pool4 = ThreadPoolExecutor::new(4);
    // Construct a >260 KiB CSV with a valid RFC 4180 multiline quoted field straddling the first
    // parallel chunk boundary (~64-96 KiB) whose interior contains 30 fake valid-arity lines
    // (`id,tag,val` with no quotes) that would fool heuristic boundary-only speculation.
    let mut csv = String::with_capacity(320 * 1024);
    csv.push_str("id,note,score\n");
    let mut id = 0i64;
    while csv.len() < 63 * 1024 {
        csv.push_str(&format!("{id},plain_{:04},{}.5\n", id % 100, id % 50));
        id += 1;
    }
    let multiline_row_idx = id as usize;
    csv.push_str(&format!("{id},\"header_line\n"));
    let mut expected_note = String::from("header_line\n");
    // 30 fake valid-arity lines (~6 KiB) crossing chunk boundaries at 64 KiB, 66 KiB, etc.
    for fake in 0..30usize {
        let line = format!(
            "{},fake_valid_arity_row_{fake:03}_padding_to_cross_boundary_cleanly,{}.5\n",
            10_000 + fake,
            fake % 50
        );
        csv.push_str(&line);
        expected_note.push_str(&line);
    }
    csv.push_str("tail_line\",99.5\n");
    expected_note.push_str("tail_line");
    id += 1;
    while csv.len() < 280 * 1024 {
        csv.push_str(&format!("{id},plain_{:04},{}.5\n", id % 100, id % 50));
        id += 1;
    }
    let total_expected_rows = id as usize;
    let bytes = csv.as_bytes();

    for reject_errors in [true, false] {
        for chunk_size in [64 * 1024usize, stury::formats::csv::DEFAULT_CHUNK_SIZE] {
            let opts = CsvOptions {
                reject_errors,
                chunk_size,
                ..CsvOptions::default()
            };
            let (_, ref_1t) = read_csv_batches(
                bytes,
                opts.clone(),
                None,
                Vec::new(),
                &InlineExecutor,
                &NeverCancel,
            )
            .unwrap();
            let (_, par_4t) =
                read_csv_batches(bytes, opts.clone(), None, Vec::new(), &pool4, &NeverCancel)
                    .unwrap();
            let want = collect_rows(&ref_1t);
            let got = collect_rows(&par_4t);
            assert_eq!(
                want.len(),
                total_expected_rows,
                "1T row count mismatch reject_errors={reject_errors} chunk_size={chunk_size}"
            );
            assert_eq!(
                got, want,
                "4T CsvSource mismatch reject_errors={reject_errors} chunk_size={chunk_size}"
            );
            assert_eq!(
                got[multiline_row_idx][1],
                ScalarValue::Utf8(expected_note.clone())
            );

            // Also verify slice-backed `CsvReadAtSource` (`ReadAtMode::Slice`) under 4T.
            let reader: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::from_vec(bytes.to_vec()));
            let (_, ra_4t) =
                read_csv_read_at_batches(reader, opts, None, Vec::new(), &pool4, &NeverCancel)
                    .unwrap();
            assert_eq!(
                collect_rows(&ra_4t),
                want,
                "4T CsvReadAtSource(Slice) mismatch reject_errors={reject_errors} chunk_size={chunk_size}"
            );
        }
    }
}

#[test]
fn csv_column_cap_dialect_validation_budget_and_nested_dict_writer() {
    use core::sync::atomic::{AtomicUsize, Ordering};
    use stury::formats::csv::write::CsvBatchWriter;
    use stury::formats::csv::{CsvColumn, CsvError, CsvSchema};
    use stury::model::columnar::{
        BudgetAccount, BufferBackingList, ColumnData, ColumnVector, DictKeys, StringView,
    };
    use stury::model::format::FormatId;
    use stury::model::write::{FormatBatchWriter, WriteOptions};

    struct VecReadAt(Vec<u8>);
    impl ReadAt for VecReadAt {
        fn len(&self) -> u64 {
            self.0.len() as u64
        }
        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
            let s = usize::try_from(offset).map_err(|_| IoError::UnexpectedEof)?;
            let e = s.checked_add(buf.len()).ok_or(IoError::UnexpectedEof)?;
            buf.copy_from_slice(self.0.get(s..e).ok_or(IoError::UnexpectedEof)?);
            Ok(())
        }
    }

    struct TightBudget {
        limit: usize,
        used: AtomicUsize,
    }
    impl BudgetAccount for TightBudget {
        fn try_reserve(&self, bytes: usize) -> bool {
            let prev = self.used.fetch_add(bytes, Ordering::SeqCst);
            if prev.saturating_add(bytes) > self.limit {
                self.used.fetch_sub(bytes, Ordering::SeqCst);
                false
            } else {
                true
            }
        }
        fn release(&self, bytes: usize) {
            self.used.fetch_sub(bytes, Ordering::SeqCst);
        }
    }

    // 1. Column count cap rejects >16,384 columns in sniffer and explicit CsvSource.
    let mut wide_row = vec![b','; 16_384];
    wide_row.push(b'\n');
    assert_eq!(
        sniff_csv(&wide_row, &CsvOptions::default()),
        Err(CsvError::Io(IoError::InvalidInput))
    );
    assert_eq!(
        sniff_csv_read_at(&VecReadAt(wide_row), &CsvOptions::default()),
        Err(CsvError::Io(IoError::InvalidInput))
    );
    let huge_schema = CsvSchema {
        columns: (0..16_385)
            .map(|i| CsvColumn {
                name: format!("c{i}"),
                logical_type: LogicalType::Int64,
            })
            .collect(),
        delimiter: b',',
        quote: b'"',
        has_header: false,
        data_start: 0,
    };
    assert!(matches!(
        CsvSource::new(
            b"1\n",
            huge_schema,
            CsvOptions::default(),
            None,
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        ),
        Err(CsvError::Io(IoError::InvalidInput))
    ));

    // 2. Dialect validation rejects delimiter == quote and CR/LF delimiters or quotes.
    for (delim, quote) in [
        (Some(b'"'), b'"'),
        (Some(b'\n'), b'"'),
        (Some(b'\r'), b'"'),
        (Some(b','), b'\n'),
        (Some(b','), b'\r'),
        (None, b'\n'),
        (None, b'\r'),
    ] {
        let opts = CsvOptions {
            delimiter: delim,
            quote,
            ..CsvOptions::default()
        };
        assert_eq!(
            sniff_csv(b"a,b\n1,2\n", &opts),
            Err(CsvError::Io(IoError::InvalidInput))
        );
        assert_eq!(
            sniff_csv_read_at(&VecReadAt(b"a,b\n1,2\n".to_vec()), &opts),
            Err(CsvError::Io(IoError::InvalidInput))
        );
    }
    let bad_schema = CsvSchema {
        columns: vec![CsvColumn {
            name: String::from("a"),
            logical_type: LogicalType::Utf8,
        }],
        delimiter: b'"',
        quote: b'"',
        has_header: false,
        data_start: 0,
    };
    assert!(matches!(
        CsvSource::new(
            b"a\n",
            bad_schema,
            CsvOptions::default(),
            None,
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        ),
        Err(CsvError::Io(IoError::InvalidInput))
    ));
    let comma_quote = sniff_csv(
        b"a\tb\n1\t2\n",
        &CsvOptions {
            quote: b',',
            ..CsvOptions::default()
        },
    )
    .unwrap();
    assert_eq!(comma_quote.delimiter, b'\t');

    // 3. Incremental col_unescape budget enforcement (both plain and fused-predicate paths).
    let mut esc_csv = String::from("k,v\n");
    let cell = format!("\"\"{}\"", "a".repeat(256));
    for i in 0..40usize {
        esc_csv.push_str(&format!("{i},\"{cell}\n"));
    }
    let esc_bytes = esc_csv.into_bytes();
    let esc_schema = sniff_csv(&esc_bytes, &CsvOptions::default()).unwrap();
    for preds in [
        Vec::new(),
        vec![ScanPredicate {
            col: 1,
            op: PredicateOp::Cmp(CmpOp::Ne, ScalarValue::Utf8(String::from("nope"))),
        }],
    ] {
        let budget = Arc::new(TightBudget {
            limit: 1024,
            used: AtomicUsize::new(0),
        });
        let src = CsvReadAtSource::new(
            Arc::new(VecReadAt(esc_bytes.clone())),
            esc_schema.clone(),
            CsvOptions::default(),
            None,
            preds,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap()
        .with_budget(Arc::clone(&budget) as Arc<dyn BudgetAccount>);
        let mut ws = src.new_worker_state();
        let mut batch = src.new_batch();
        let mut m = src.claim_morsel().unwrap();
        let err = src
            .next_batch(&mut m, &mut ws, &mut batch, &NeverCancel)
            .unwrap_err();
        assert_eq!(err, CsvError::OutOfMemory);
        assert_eq!(budget.used.load(Ordering::Acquire), 0);
    }

    // 4. Speculative mode clamps huge chunk_size and StreamingSingle enforces base_len budget.
    let mut big_csv = String::with_capacity(300 * 1024);
    big_csv.push_str("id,val\n");
    for i in 0..10_000usize {
        big_csv.push_str(&format!("{i},row_payload_{i:06}\n"));
    }
    let big_bytes = big_csv.into_bytes();
    let big_schema = sniff_csv(&big_bytes, &CsvOptions::default()).unwrap();
    let pool2 = ThreadPoolExecutor::new(2);
    let (_, spec_batches) = read_csv_read_at_batches(
        Arc::new(VecReadAt(big_bytes.clone())),
        CsvOptions {
            chunk_size: usize::MAX,
            ..CsvOptions::default()
        },
        None,
        Vec::new(),
        &pool2,
        &NeverCancel,
    )
    .unwrap();
    let total_spec: usize = spec_batches.iter().map(VectorBatch::len).sum();
    assert_eq!(total_spec, 10_000);

    let tiny_budget = Arc::new(TightBudget {
        limit: 4096,
        used: AtomicUsize::new(0),
    });
    let stream_src = CsvReadAtSource::new(
        Arc::new(VecReadAt(big_bytes)),
        big_schema,
        CsvOptions {
            chunk_size: 256 * 1024,
            ..CsvOptions::default()
        },
        None,
        Vec::new(),
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap()
    .with_budget(Arc::clone(&tiny_budget) as Arc<dyn BudgetAccount>);
    let mut sws = stream_src.new_worker_state();
    let mut sbatch = stream_src.new_batch();
    let mut sm = stream_src.claim_morsel().unwrap();
    assert_eq!(
        stream_src
            .next_batch(&mut sm, &mut sws, &mut sbatch, &NeverCancel)
            .unwrap_err(),
        CsvError::OutOfMemory
    );
    assert_eq!(tiny_budget.used.load(Ordering::Acquire), 0);

    // 5. CsvBatchWriter unwraps deeply nested Dictionary columns iteratively without stack overflow.
    let mut col = Arc::new(ColumnVector::new(
        LogicalType::Utf8,
        ColumnData::StringView {
            views: vec![StringView::new_inline(b"ok")],
            buffers: BufferBackingList::Empty,
        },
    ));
    for _ in 0..512 {
        col = Arc::new(ColumnVector::new(
            LogicalType::Dict {
                key_bits: 8,
                value_type: Box::new(col.logical_type.clone()),
            },
            ColumnData::Dictionary {
                keys: DictKeys::U16(vec![0]),
                values: col,
            },
        ));
    }
    let nested_batch = VectorBatch {
        columns: vec![(*col).clone()],
        sel: None,
        raw_len: 1,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let mut out = Vec::new();
    let mut writer = CsvBatchWriter::new(
        FormatId::Csv,
        WriteOptions {
            write_header: false,
            ..WriteOptions::default()
        },
    )
    .unwrap();
    writer.write_batch(&nested_batch, &mut out).unwrap();
    writer.finish(&mut out).unwrap();
    assert_eq!(out, b"ok\n");
}

#[test]
fn wide_schema_multi_batch_scan_preserves_values_under_bounded_spans() {
    // 4,096 columns -> batch_rows = 65_536 / 4_096 = 16 rows/batch; 40 rows spans 3 batches.
    let ncols = 4_096usize;
    let nrows = 40usize;
    let mut csv = String::with_capacity(ncols * (nrows + 1) * 4);
    for c in 0..ncols {
        if c > 0 {
            csv.push(',');
        }
        csv.push_str(&format!("c{c}"));
    }
    csv.push('\n');
    for r in 0..nrows {
        for c in 0..ncols {
            if c > 0 {
                csv.push(',');
            }
            csv.push_str(&format!("{}", r * 10_000 + c));
        }
        csv.push('\n');
    }

    let (schema, batches) = read_csv_batches(
        csv.as_bytes(),
        CsvOptions::default(),
        None,
        Vec::new(),
        &InlineExecutor,
        &NeverCancel,
    )
    .expect("wide schema scan");
    assert_eq!(schema.columns.len(), ncols);
    assert!(
        batches.len() >= 3,
        "expected wide schema to split into bounded batches, got {}",
        batches.len()
    );
    assert!(
        batches.iter().all(|b| b.len() <= 16),
        "each wide-schema batch must stay within scaled batch_rows"
    );
    let rows = collect_rows(&batches);
    assert_eq!(rows.len(), nrows);
    for (r, row) in rows.iter().enumerate() {
        assert_eq!(row[0], ScalarValue::Int64((r * 10_000) as i64));
        assert_eq!(
            row[ncols - 1],
            ScalarValue::Int64((r * 10_000 + ncols - 1) as i64)
        );
    }

    // Quoted path exercises `scan_batch_quoted_core` across multiple scaled batches too.
    let mut quoted_csv = csv.clone();
    quoted_csv.push_str("\"999999\"");
    for c in 1..ncols {
        quoted_csv.push_str(&format!(",{c}"));
    }
    quoted_csv.push('\n');
    let (_, q_batches) = read_csv_batches(
        quoted_csv.as_bytes(),
        CsvOptions::default(),
        None,
        Vec::new(),
        &InlineExecutor,
        &NeverCancel,
    )
    .expect("wide schema quoted scan");
    let q_rows = collect_rows(&q_batches);
    assert_eq!(q_rows.len(), nrows + 1);
    assert_eq!(q_rows[nrows][0], ScalarValue::Int64(999_999));
}
