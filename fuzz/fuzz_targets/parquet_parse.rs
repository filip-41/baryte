#![no_main]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use libfuzzer_sys::fuzz_target;
use stury::formats::parquet::{ParquetReadOptions, ParquetSource, read_parquet_batches};
use stury::host::{InlineExecutor, IoError, NeverCancel, OwnedReadAt, ReadAt};
use stury::model::columnar::hash::hash_scalar;
use stury::model::columnar::{
    BATCH_SIZE, BudgetAccount, CmpOp, ColumnPredicate, DynamicFilter, DynamicFilterConfig,
    DynamicFilterSlot, LogicalType, PredicateOp, ScalarValue, ScanPredicate, VectorBatch,
    apply_dynamic_filters_to_batch, eval_column_predicate,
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

fn typed_scalar_for(raw_n: i32, mode: u8, ty: &LogicalType) -> ScalarValue {
    match ty {
        LogicalType::Int32 => ScalarValue::Int32(raw_n),
        LogicalType::Date32 => ScalarValue::Date32(raw_n),
        LogicalType::Int64 => ScalarValue::Int64(i64::from(raw_n)),
        LogicalType::UInt64 => ScalarValue::UInt64(raw_n.unsigned_abs() as u64),
        LogicalType::Timestamp64 { unit, tz_id } => ScalarValue::Timestamp64 {
            ticks: i64::from(raw_n) * 1_000,
            unit: *unit,
            tz_id: *tz_id,
        },
        LogicalType::Decimal { precision, scale } => ScalarValue::Decimal128 {
            value: i128::from(raw_n) * 25,
            precision: *precision,
            scale: *scale,
        },
        LogicalType::Float64 => ScalarValue::Float64(f64::from(raw_n) * 0.5),
        LogicalType::Bool => ScalarValue::Bool((mode & 0x40) != 0),
        LogicalType::Utf8 => {
            let s = match raw_n.rem_euclid(4) {
                0 => "a",
                1 => "b",
                2 => "alice",
                _ => "z",
            };
            ScalarValue::Utf8(String::from(s))
        }
        LogicalType::Binary => ScalarValue::Binary(vec![b'a' + (raw_n.rem_euclid(4) as u8)]),
        LogicalType::Null | LogicalType::Dict { .. } | _ => ScalarValue::Null,
    }
}

fn make_col0_predicate(mode: u8, ty: &LogicalType) -> ScanPredicate {
    let raw_n = i32::from((mode >> 4) as i8);
    match (mode >> 1) & 7 {
        0 => ScanPredicate {
            col: 0,
            op: PredicateOp::IsNotNull,
        },
        1 => ScanPredicate {
            col: 0,
            op: PredicateOp::IsNull,
        },
        2 => {
            let v0 = typed_scalar_for(raw_n, mode, ty);
            let v1 = typed_scalar_for(raw_n.wrapping_add(1), mode ^ 0x40, ty);
            let v2 = typed_scalar_for(raw_n.wrapping_add(2), mode, ty);
            ScanPredicate {
                col: 0,
                op: PredicateOp::InList(vec![v0, v1, v2]),
            }
        }
        3 => {
            let a = raw_n.min(raw_n.wrapping_add(3));
            let b = raw_n.max(raw_n.wrapping_add(3));
            ScanPredicate {
                col: 0,
                op: PredicateOp::Between {
                    lo: typed_scalar_for(a, mode, ty),
                    hi: typed_scalar_for(b, mode | 0x40, ty),
                    lo_inclusive: (mode & 0x20) != 0,
                    hi_inclusive: (mode & 0x40) != 0,
                },
            }
        }
        _ => {
            let cmp = match (mode >> 3) & 7 {
                0 => CmpOp::Eq,
                1 => CmpOp::Ne,
                2 => CmpOp::Lt,
                3 => CmpOp::Le,
                4 => CmpOp::Gt,
                _ => CmpOp::Ge,
            };
            let val = typed_scalar_for(raw_n, mode, ty);
            ScanPredicate {
                col: 0,
                op: PredicateOp::Cmp(cmp, val),
            }
        }
    }
}

fn drain_rows_with_dynamic(
    source: &ParquetSource,
    dyn_filters: &[Arc<DynamicFilter>],
) -> Result<Vec<Vec<String>>, stury::formats::parquet::ParquetError> {
    let mut state = source.new_worker_state();
    let schema = source.logical_schema();
    let mut batch = VectorBatch::new_with_schema(&schema, BATCH_SIZE);
    let mut rows = Vec::new();
    let mut sel_scratch = Vec::new();
    let mut gates = Vec::new();

    while let Some(mut morsel) = source.claim_morsel() {
        while source.next_batch(&mut morsel, &mut state, &mut batch)? {
            apply_dynamic_filters_to_batch(dyn_filters, &mut batch, &mut sel_scratch, &mut gates);
            for i in 0..batch.len() {
                let phys = batch.sel.as_ref().map_or(i, |s| s[i] as usize);
                rows.push(
                    batch
                        .columns
                        .iter()
                        .map(|c| canonical_scalar(&c.slice_row_typed_scalar(phys)))
                        .collect(),
                );
            }
        }
    }
    rows.sort();
    Ok(rows)
}

fn canonical_scalar(s: &ScalarValue) -> String {
    match s {
        ScalarValue::Float64(f) if f.is_nan() => String::from("Float64(NaN)"),
        ScalarValue::Float64(f) if *f == 0.0 => String::from("Float64(0.0)"),
        _ => format!("{s:?}"),
    }
}

fn drain_rows(
    source: &ParquetSource,
    in_memory_pred: Option<&ScanPredicate>,
) -> Result<Vec<Vec<String>>, stury::formats::parquet::ParquetError> {
    let mut state = source.new_worker_state();
    let schema = source.logical_schema();
    let mut batch = VectorBatch::new_with_schema(&schema, BATCH_SIZE);
    let mut rows = Vec::new();
    let mut sel_scratch = Vec::new();

    while let Some(mut morsel) = source.claim_morsel() {
        while source.next_batch(&mut morsel, &mut state, &mut batch)? {
            let n = batch.len();
            assert!(n <= BATCH_SIZE, "batch length {n} > BATCH_SIZE");
            if let Some(pred) = in_memory_pred {
                eval_column_predicate(
                    &batch.columns[pred.col],
                    &pred.op,
                    batch.sel.as_deref(),
                    batch.raw_len,
                    &mut sel_scratch,
                );
                for &phys in &sel_scratch {
                    rows.push(
                        batch
                            .columns
                            .iter()
                            .map(|c| canonical_scalar(&c.slice_row_typed_scalar(phys as usize)))
                            .collect(),
                    );
                }
            } else {
                for i in 0..n {
                    let phys = batch.sel.as_ref().map_or(i, |s| s[i] as usize);
                    rows.push(
                        batch
                            .columns
                            .iter()
                            .map(|c| canonical_scalar(&c.slice_row_typed_scalar(phys)))
                            .collect(),
                    );
                }
            }
        }
    }
    rows.sort();
    Ok(rows)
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
    let mut unfiltered_rows: Option<Vec<Vec<String>>> = None;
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
            if let Ok(rows) = drain_rows(&source, None) {
                unfiltered_rows = Some(rows);
            }
        }
    }
    assert_eq!(
        budget.net_reserved(),
        0,
        "unfiltered ParquetSource leaked budget bytes"
    );

    // 2. When the bounded scan succeeded, verify `read_parquet_batches` parity.
    if let Some(ref exp_all) = unfiltered_rows {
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
            got_rows,
            exp_all.len(),
            "read_parquet_batches row count mismatch"
        );
        drop(batches);
    }

    // 3. Exact filtered-vs-unfiltered row parity with pushed ScanPredicate on column 0.
    if !logical_schema.is_empty() {
        let pred = make_col0_predicate(mode, &logical_schema[0]);
        let budget_f = Arc::new(TrackingBudget::new(FUZZ_BUDGET_BYTES));
        let mut filtered_rows: Option<Vec<Vec<String>>> = None;
        {
            let opts = ParquetReadOptions {
                projection: None,
                predicates: vec![pred.clone()],
                budget: Some(Arc::clone(&budget_f) as Arc<dyn BudgetAccount>),
                max_page_bytes: FUZZ_MAX_PAGE_BYTES,
                target_parallelism: 2,
                dynamic_filter: None,
            };
            if let Ok(source) = ParquetSource::with_options(Arc::clone(&reader), opts)
                && let Ok(rows) = drain_rows(&source, None)
            {
                filtered_rows = Some(rows);
            }
        }
        assert_eq!(
            budget_f.net_reserved(),
            0,
            "filtered ParquetSource leaked budget bytes"
        );

        // Re-scan unfiltered and evaluate `pred` in-memory to assert EXACT row-for-row parity!
        if let Some(got_filtered) = filtered_rows
            && unfiltered_rows.is_some()
        {
            let opts_ref = ParquetReadOptions {
                projection: None,
                predicates: Vec::new(),
                budget: None,
                max_page_bytes: FUZZ_MAX_PAGE_BYTES,
                target_parallelism: 1,
                dynamic_filter: None,
            };
            if let Ok(src_ref) = ParquetSource::with_options(Arc::clone(&reader), opts_ref)
                && let Ok(exp_filtered) = drain_rows(&src_ref, Some(&pred))
            {
                assert_eq!(
                    got_filtered, exp_filtered,
                    "Parquet pushed predicate exact row parity mismatch for {pred:?}"
                );
            }
        }
        // 4. Exercise `dynamic_filter: Some(...)` pushdown (ColumnPredicate, AlwaysFalse,
        //    Tier 1 exact, and Tier 2 SBBF-256) with budget-leak and row-parity verification.
        let slot = Arc::new(DynamicFilterSlot::new());
        let seed = 0x517c_c1b7_2722_0a95u64;
        let col0_ty = &logical_schema[0];
        let raw_n = i32::from((mode >> 4) as i8);
        let dyn_mode = (mode >> 6) & 3;
        let dyn_filter_for_ref: Option<Arc<DynamicFilter>> = match dyn_mode {
            0 => {
                slot.publish(Arc::new(ColumnPredicate::single(pred.clone())));
                None
            }
            1 => {
                let df = Arc::new(DynamicFilter::always_false(0, seed));
                slot.publish_filters(vec![Arc::clone(&df)]);
                Some(df)
            }
            2 => {
                let df = match col0_ty {
                    LogicalType::Int32 | LogicalType::Int64 | LogicalType::Date32 => {
                        let base = i64::from(raw_n);
                        DynamicFilter::build_from_i64(
                            0,
                            vec![base, base.wrapping_add(1), base.wrapping_add(2)],
                            seed,
                            DynamicFilterConfig::default(),
                            None,
                        )
                    }
                    _ => {
                        let s0 = typed_scalar_for(raw_n, mode, col0_ty);
                        let s1 = typed_scalar_for(raw_n.wrapping_add(1), mode ^ 0x40, col0_ty);
                        let h0 = hash_scalar(&s0, seed);
                        let h1 = hash_scalar(&s1, seed);
                        DynamicFilter::build_from_hashes(
                            0,
                            vec![h0, h1],
                            None,
                            Some(vec![s0, s1]),
                            seed,
                            DynamicFilterConfig::default(),
                            None,
                        )
                    }
                };
                let df = Arc::new(df);
                slot.publish_filters(vec![Arc::clone(&df)]);
                Some(df)
            }
            _ => {
                // > TIER1_MAX_KEYS (150) keys to exercise Tier 2 SBBF-256 pushdown.
                let base = i64::from(raw_n);
                let keys: Vec<i64> = (0..160i64).map(|k| base.wrapping_add(k * 3)).collect();
                let df = Arc::new(DynamicFilter::build_from_i64(
                    0,
                    keys,
                    seed,
                    DynamicFilterConfig {
                        high_penalty_pushdown: true,
                        ..DynamicFilterConfig::default()
                    },
                    None,
                ));
                slot.publish_filters(vec![Arc::clone(&df)]);
                Some(df)
            }
        };

        let budget_df = Arc::new(TrackingBudget::new(FUZZ_BUDGET_BYTES));
        let mut df_rows: Option<Vec<Vec<String>>> = None;
        {
            let opts = ParquetReadOptions {
                projection: None,
                predicates: Vec::new(),
                budget: Some(Arc::clone(&budget_df) as Arc<dyn BudgetAccount>),
                max_page_bytes: FUZZ_MAX_PAGE_BYTES,
                target_parallelism: 2,
                dynamic_filter: Some(Arc::clone(&slot)),
            };
            if let Ok(source) = ParquetSource::with_options(Arc::clone(&reader), opts)
                && let Ok(rows) = drain_rows(&source, None)
            {
                df_rows = Some(rows);
            }
        }
        assert_eq!(
            budget_df.net_reserved(),
            0,
            "dynamic_filter ParquetSource leaked budget bytes"
        );

        if let Some(got_df) = df_rows
            && unfiltered_rows.is_some()
        {
            let opts_ref = ParquetReadOptions {
                projection: None,
                predicates: Vec::new(),
                budget: None,
                max_page_bytes: FUZZ_MAX_PAGE_BYTES,
                target_parallelism: 1,
                dynamic_filter: None,
            };
            if let Ok(src_ref) = ParquetSource::with_options(Arc::clone(&reader), opts_ref) {
                match dyn_filter_for_ref {
                    None => {
                        if let Ok(exp_df) = drain_rows(&src_ref, Some(&pred)) {
                            assert_eq!(
                                got_df, exp_df,
                                "Parquet dynamic ColumnPredicate row parity mismatch for {pred:?}"
                            );
                        }
                    }
                    Some(df) => {
                        if let Ok(exp_df) = drain_rows_with_dynamic(&src_ref, &[df]) {
                            assert_eq!(
                                got_df, exp_df,
                                "Parquet dynamic_filter row parity mismatch (dyn_mode={dyn_mode})"
                            );
                        }
                    }
                }
            }
        }
    }
});
