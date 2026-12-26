#![no_main]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use libfuzzer_sys::fuzz_target;
use stury::formats::csv::{
    CsvOptions, CsvReadAtSource, CsvSource, read_csv_batches, read_csv_read_at_batches, sniff_csv,
    sniff_csv_read_at,
};
use stury::host::{InlineExecutor, IoError, NeverCancel, ReadAt, ThreadPoolExecutor};
use stury::model::columnar::{
    BudgetAccount, CmpOp, LogicalType, PredicateOp, ScalarValue, ScanPredicate, VectorBatch,
};

fn shared_pool() -> &'static ThreadPoolExecutor {
    static POOL: OnceLock<ThreadPoolExecutor> = OnceLock::new();
    POOL.get_or_init(|| ThreadPoolExecutor::new(2))
}

struct NonSliceReadAt(Vec<u8>);

impl ReadAt for NonSliceReadAt {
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

struct TrackingBudget {
    limit: usize,
    used: AtomicUsize,
}

impl TrackingBudget {
    fn new(limit: usize) -> Self {
        Self {
            limit,
            used: AtomicUsize::new(0),
        }
    }

    fn net_reserved(&self) -> usize {
        self.used.load(Ordering::SeqCst)
    }
}

impl BudgetAccount for TrackingBudget {
    fn try_reserve(&self, bytes: usize) -> bool {
        let mut cur = self.used.load(Ordering::SeqCst);
        loop {
            let Some(next) = cur.checked_add(bytes) else {
                return false;
            };
            if next > self.limit {
                return false;
            }
            match self
                .used
                .compare_exchange(cur, next, Ordering::SeqCst, Ordering::SeqCst)
            {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }

    fn release(&self, bytes: usize) {
        let prev = self.used.fetch_sub(bytes, Ordering::SeqCst);
        assert!(
            prev >= bytes,
            "BudgetAccount::release underflow: prev={prev}, bytes={bytes}"
        );
    }
}

fn scalar_bits_eq(a: &ScalarValue, b: &ScalarValue) -> bool {
    match (a, b) {
        (ScalarValue::Float64(x), ScalarValue::Float64(y)) => {
            (x.is_nan() && y.is_nan()) || x.to_bits() == y.to_bits()
        }
        _ => a == b,
    }
}

fn batch_row_count(batches: &[VectorBatch<'_>]) -> usize {
    batches.iter().map(VectorBatch::len).sum()
}

fn collect_rows(batches: &[VectorBatch<'_>]) -> Vec<Vec<ScalarValue>> {
    let mut rows = Vec::new();
    for b in batches {
        for r in 0..b.len() {
            let phys = b.sel.as_ref().map_or(r, |s| s[r] as usize);
            let mut row = Vec::with_capacity(b.columns.len());
            for c in &b.columns {
                row.push(c.slice_row_scalar(phys));
            }
            rows.push(row);
        }
    }
    rows
}

fn make_col0_predicate(b1: u8, ty: &LogicalType) -> ScanPredicate {
    if (b1 & 1) == 0 {
        return ScanPredicate {
            col: 0,
            op: PredicateOp::IsNotNull,
        };
    }
    let cmp = match (b1 >> 1) & 7 {
        0 => CmpOp::Eq,
        1 => CmpOp::Ne,
        2 => CmpOp::Lt,
        3 => CmpOp::Le,
        4 => CmpOp::Gt,
        _ => CmpOp::Ge,
    };
    let val = match ty {
        LogicalType::Int64 => ScalarValue::Int64(i64::from((b1 as i8) >> 4)),
        LogicalType::Float64 => ScalarValue::Float64(f64::from((b1 as i8) >> 4) * 0.5),
        LogicalType::Bool => ScalarValue::Bool((b1 & 0x10) != 0),
        LogicalType::Date32 => ScalarValue::Int32(18_262 + i32::from((b1 as i8) >> 4)),
        LogicalType::Utf8 | LogicalType::Binary => ScalarValue::Utf8(String::from("a")),
        _ => ScalarValue::Int64(0),
    };
    ScanPredicate {
        col: 0,
        op: PredicateOp::Cmp(cmp, val),
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 2 || data.len() > 65_536 {
        return;
    }

    let b0 = data[0];
    let b1 = data[1];
    let src = &data[2..];

    let reject_errors = (b0 & 1) != 0;
    let chunk_size = match (b0 >> 1) & 3 {
        0 => 64,
        1 => 128,
        2 => 256,
        _ => 4096,
    };
    let delimiter = match (b0 >> 3) & 3 {
        0 => None,
        1 => Some(b','),
        2 => Some(b'\t'),
        _ => None,
    };
    let has_header = match (b0 >> 5) & 3 {
        0 => None,
        1 => Some(true),
        2 => Some(false),
        _ => None,
    };

    let opts = CsvOptions {
        delimiter,
        quote: b'"',
        has_header,
        reject_errors,
        chunk_size,
        ..CsvOptions::default()
    };

    let reader: Arc<dyn ReadAt> = Arc::new(NonSliceReadAt(src.to_vec()));

    // 1. Sniffer exact parity: slice vs non-slice ReadAt.
    let sniff_slice = sniff_csv(src, &opts);
    let sniff_read_at = sniff_csv_read_at(reader.as_ref(), &opts);
    assert_eq!(
        sniff_slice, sniff_read_at,
        "sniff_csv vs sniff_csv_read_at mismatch (opts={opts:?})"
    );

    // 2. Full batch reader parity: read_csv_batches vs read_csv_read_at_batches.
    let res_slice = read_csv_batches(
        src,
        opts.clone(),
        None,
        Vec::new(),
        &InlineExecutor,
        &NeverCancel,
    );
    let res_read_at = read_csv_read_at_batches(
        Arc::clone(&reader),
        opts.clone(),
        None,
        Vec::new(),
        &InlineExecutor,
        &NeverCancel,
    );

    let ok_schema_and_rows = match (&res_slice, &res_read_at) {
        (Ok((sa, ba)), Ok((sb, bb))) => {
            assert_eq!(sa, sb, "read_csv schema mismatch (opts={opts:?})");
            let rows_a = batch_row_count(ba);
            let rows_b = batch_row_count(bb);
            assert_eq!(
                rows_a, rows_b,
                "read_csv row count mismatch (opts={opts:?})"
            );
            let vals_a = collect_rows(ba);
            let vals_b = collect_rows(bb);
            assert_eq!(vals_a.len(), vals_b.len());
            for (ri, (ra, rb)) in vals_a.iter().zip(vals_b.iter()).enumerate() {
                assert_eq!(ra.len(), rb.len(), "row {ri} col count mismatch");
                for (ci, (va, vb)) in ra.iter().zip(rb.iter()).enumerate() {
                    assert!(
                        scalar_bits_eq(va, vb),
                        "row {ri} col {ci} mismatch: slice={va:?} vs read_at={vb:?}"
                    );
                }
            }
            Some((sa.clone(), rows_a))
        }
        (Err(ea), Err(eb)) => {
            assert_eq!(ea, eb, "read_csv error mismatch (opts={opts:?})");
            None
        }
        _ => panic!(
            "read_csv Ok/Err mismatch (opts={opts:?}): slice={:?}, read_at={:?}",
            res_slice.as_ref().map(|(s, b)| (s.columns.len(), b.len())),
            res_read_at
                .as_ref()
                .map(|(s, b)| (s.columns.len(), b.len()))
        ),
    };

    // 2b. Multi-threaded 2-worker speculative slice chunking parity (`ThreadPoolExecutor` vs
    //     single-threaded `InlineExecutor`) on non-trivial inputs.
    if src.len() >= 16 {
        let res_mt = read_csv_batches(
            src,
            opts.clone(),
            None,
            Vec::new(),
            shared_pool(),
            &NeverCancel,
        );
        match (&res_slice, &res_mt) {
            (Ok((sa, ba)), Ok((sb, bb))) => {
                assert_eq!(sa, sb, "read_csv MT schema mismatch (opts={opts:?})");
                let vals_a = collect_rows(ba);
                let vals_b = collect_rows(bb);
                assert_eq!(
                    vals_a.len(),
                    vals_b.len(),
                    "read_csv MT row count mismatch (opts={opts:?})"
                );
                for (ri, (ra, rb)) in vals_a.iter().zip(vals_b.iter()).enumerate() {
                    assert_eq!(ra.len(), rb.len(), "MT row {ri} col count mismatch");
                    for (ci, (va, vb)) in ra.iter().zip(rb.iter()).enumerate() {
                        assert!(
                            scalar_bits_eq(va, vb),
                            "MT row {ri} col {ci} mismatch: 1T={va:?} vs 2T={vb:?}"
                        );
                    }
                }
            }
            (Err(ea), Err(eb)) => {
                assert_eq!(ea, eb, "read_csv MT error mismatch (opts={opts:?})");
            }
            _ => panic!(
                "read_csv 1T vs 2T Ok/Err mismatch (opts={opts:?}): 1T={:?}, 2T={:?}",
                res_slice.as_ref().map(|(s, b)| (s.columns.len(), b.len())),
                res_mt.as_ref().map(|(s, b)| (s.columns.len(), b.len()))
            ),
        }
    }

    // 3. Exercise CsvSource::new with a ScanPredicate on column 0 when ncols > 0.
    if let Ok(schema) = sniff_slice {
        if !schema.columns.is_empty() {
            let pred = make_col0_predicate(b1, &schema.columns[0].logical_type);
            if let Ok(csv_src) = CsvSource::new(
                src,
                schema.clone(),
                opts.clone(),
                None,
                vec![pred],
                &InlineExecutor,
                &NeverCancel,
            ) {
                let mut st = csv_src.new_worker_state();
                let mut batch = csv_src.new_batch();
                let mut filtered_rows = 0usize;
                let mut filtered_ok = true;
                while let Some(mut m) = csv_src.claim_morsel() {
                    loop {
                        match csv_src.next_batch(&mut m, &mut st, &mut batch) {
                            Ok(true) => {
                                filtered_rows += batch.len();
                                if !batch.is_empty() {
                                    let phys = batch.sel.as_ref().map_or(0, |s| s[0] as usize);
                                    for c in &batch.columns {
                                        let _ = c.slice_row_scalar(phys);
                                    }
                                }
                            }
                            Ok(false) => break,
                            Err(_) => {
                                filtered_ok = false;
                                break;
                            }
                        }
                    }
                    if !filtered_ok {
                        break;
                    }
                }
                if filtered_ok && let Some((_, total_rows)) = &ok_schema_and_rows {
                    assert!(
                        filtered_rows <= *total_rows,
                        "filtered_rows ({filtered_rows}) > total_rows ({total_rows})"
                    );
                }
            }
        }

        // 4. Verify exact 1:1 BudgetAccount accounting on CsvReadAtSource.
        let budget_limit = match (b1 >> 6) & 3 {
            0 => 0,
            1 => 128,
            2 => 4096,
            _ => 256 * 1024,
        };
        let budget = Arc::new(TrackingBudget::new(budget_limit));
        {
            let budget_dyn: Arc<dyn BudgetAccount> = Arc::clone(&budget) as Arc<dyn BudgetAccount>;
            if let Ok(read_at_src) = CsvReadAtSource::new(
                Arc::clone(&reader),
                schema,
                opts,
                None,
                Vec::new(),
                &InlineExecutor,
                &NeverCancel,
            ) {
                let read_at_src = read_at_src.with_budget(budget_dyn);
                let mut st = read_at_src.new_worker_state();
                let mut batch = read_at_src.new_batch();
                while let Some(mut m) = read_at_src.claim_morsel() {
                    while let Ok(true) =
                        read_at_src.next_batch(&mut m, &mut st, &mut batch, &NeverCancel)
                    {
                        if !batch.is_empty() {
                            let phys = batch.sel.as_ref().map_or(0, |s| s[0] as usize);
                            for c in &batch.columns {
                                let _ = c.slice_row_scalar(phys);
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(
            budget.net_reserved(),
            0,
            "CsvReadAtSource leaked budget bytes (limit={budget_limit})"
        );
    }
});
