#![no_main]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use libfuzzer_sys::fuzz_target;
use stury::formats::parquet::{ParquetReadOptions, ParquetSource, read_parquet_batches};
use stury::host::{InlineExecutor, IoError, NeverCancel, OwnedReadAt, ReadAt};
use stury::model::columnar::{
    BATCH_SIZE, BudgetAccount, CmpOp, LogicalType, PredicateOp, ScalarValue, ScanPredicate,
    VectorBatch,
};

const MAX_FUZZ_INPUT: usize = 65_536;
const FUZZ_BUDGET_BYTES: usize = 256 * 1024;
const FUZZ_MAX_PAGE_BYTES: usize = 64 * 1024;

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

fn make_col0_predicate(mode: u8, ty: &LogicalType) -> ScanPredicate {
    match (mode >> 1) & 3 {
        0 => ScanPredicate {
            col: 0,
            op: PredicateOp::IsNotNull,
        },
        1 => ScanPredicate {
            col: 0,
            op: PredicateOp::IsNull,
        },
        _ => {
            let cmp = match (mode >> 3) & 7 {
                0 => CmpOp::Eq,
                1 => CmpOp::Ne,
                2 => CmpOp::Lt,
                3 => CmpOp::Le,
                4 => CmpOp::Gt,
                _ => CmpOp::Ge,
            };
            let val = match ty {
                LogicalType::Int32 | LogicalType::Date32 => ScalarValue::Int32(0),
                LogicalType::Int64 | LogicalType::Timestamp64 { .. } => ScalarValue::Int64(0),
                LogicalType::Decimal { .. } => ScalarValue::Int128(0),
                LogicalType::Float64 => ScalarValue::Float64(0.0),
                LogicalType::Bool => ScalarValue::Bool((mode & 0x40) != 0),
                LogicalType::Utf8 => ScalarValue::Utf8(String::from("a")),
                LogicalType::Binary => ScalarValue::Binary(vec![b'a']),
                LogicalType::Null | LogicalType::Dict { .. } | _ => ScalarValue::Null,
            };
            ScanPredicate {
                col: 0,
                op: PredicateOp::Cmp(cmp, val),
            }
        }
    }
}

fn drain_source(source: &ParquetSource) -> Result<usize, stury::formats::parquet::ParquetError> {
    let mut state = source.new_worker_state();
    let schema = source.logical_schema();
    let mut batch = VectorBatch::new_with_schema(&schema, BATCH_SIZE);
    let mut total_rows = 0usize;

    while let Some(mut morsel) = source.claim_morsel() {
        while source.next_batch(&mut morsel, &mut state, &mut batch)? {
            let n = batch.len();
            assert!(n <= BATCH_SIZE, "batch length {n} > BATCH_SIZE");
            if n > 0 {
                let first = batch.sel.as_ref().map_or(0, |s| s[0] as usize);
                let last = batch.sel.as_ref().map_or(n - 1, |s| s[n - 1] as usize);
                for c in &batch.columns {
                    let _ = c.slice_row_scalar(first);
                    if last != first {
                        let _ = c.slice_row_scalar(last);
                    }
                }
            }
            total_rows = total_rows.saturating_add(n);
        }
    }
    Ok(total_rows)
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 4 || data.len() > MAX_FUZZ_INPUT {
        return;
    }

    // Allow seeding raw `PAR1...` files directly while still letting byte 0 steer mode/predicate
    // when mutated away from `PAR1`.
    let (mode, bytes) = if data.starts_with(b"PAR1") {
        ((data.len() as u8) & 1, data)
    } else {
        (data[0], &data[1..])
    };

    let reader: Arc<dyn ReadAt> = if (mode & 1) == 0 {
        Arc::new(OwnedReadAt::from_vec(bytes.to_vec()))
    } else {
        Arc::new(NonSliceReadAt(bytes.to_vec()))
    };

    // 1. Unfiltered bounded scan with strict TrackingBudget + max_page_bytes.
    let budget = Arc::new(TrackingBudget::new(FUZZ_BUDGET_BYTES));
    let mut logical_schema: Vec<LogicalType> = Vec::new();
    let mut unfiltered_rows: Option<usize> = None;
    {
        let opts = ParquetReadOptions {
            projection: None,
            predicates: Vec::new(),
            budget: Some(Arc::clone(&budget) as Arc<dyn BudgetAccount>),
            max_page_bytes: FUZZ_MAX_PAGE_BYTES,
            target_parallelism: 2,
            dynamic_filter: None,
        };
        if let Ok(source) = ParquetSource::with_options(Arc::clone(&reader), opts) {
            logical_schema = source.logical_schema();
            if let Ok(rows) = drain_source(&source) {
                unfiltered_rows = Some(rows);
            }
        }
    }
    assert_eq!(
        budget.net_reserved(),
        0,
        "unfiltered ParquetSource leaked budget bytes"
    );

    // 2. When the bounded scan succeeded, also verify `read_parquet_batches` (safe since pages
    // already decoded within 64 KiB) and slice-vs-non-slice parity.
    if let Some(expected_rows) = unfiltered_rows {
        let batches = read_parquet_batches(
            Arc::clone(&reader),
            None,
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        )
        .expect("read_parquet_batches failed after bounded ParquetSource succeeded");
        let got_rows: usize = batches.iter().map(VectorBatch::len).sum();
        assert_eq!(
            got_rows, expected_rows,
            "read_parquet_batches row count mismatch"
        );
        drop(batches);
    }

    // 3. Filtered scan with pushed ScanPredicate on column 0 when ncols > 0.
    if !logical_schema.is_empty() {
        let pred = make_col0_predicate(mode, &logical_schema[0]);
        let budget_f = Arc::new(TrackingBudget::new(FUZZ_BUDGET_BYTES));
        let mut filtered_rows: Option<usize> = None;
        {
            let opts = ParquetReadOptions {
                projection: None,
                predicates: vec![pred],
                budget: Some(Arc::clone(&budget_f) as Arc<dyn BudgetAccount>),
                max_page_bytes: FUZZ_MAX_PAGE_BYTES,
                target_parallelism: 2,
                dynamic_filter: None,
            };
            if let Ok(source) = ParquetSource::with_options(Arc::clone(&reader), opts)
                && let Ok(rows) = drain_source(&source)
            {
                filtered_rows = Some(rows);
            }
        }
        assert_eq!(
            budget_f.net_reserved(),
            0,
            "filtered ParquetSource leaked budget bytes"
        );
        if let (Some(u), Some(f)) = (unfiltered_rows, filtered_rows) {
            assert!(
                f <= u,
                "filtered Parquet rows ({f}) exceeded unfiltered rows ({u})"
            );
        }
    }
});
