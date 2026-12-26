#![no_main]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use libfuzzer_sys::fuzz_target;
use stury::formats::sty::{StyReadOptions, StyReader};
use stury::host::{InlineExecutor, NeverCancel, OwnedReadAt, ReadAt};
use stury::model::columnar::{
    BudgetAccount, CmpOp, LogicalType, PredicateOp, ScalarValue, ScanPredicate,
};

const MAX_FUZZ_INPUT: usize = 65_536;
const FUZZ_BUDGET_BYTES: usize = 256 * 1024;
const FUZZ_MAX_PAGE_BYTES: usize = 64 * 1024;
const FUZZ_MAX_FOOTER_BYTES: usize = 128 * 1024;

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

fn predicate_for(seed: u8, ty: &LogicalType) -> Option<PredicateOp> {
    let cmp = match seed & 3 {
        0 => CmpOp::Eq,
        1 => CmpOp::Lt,
        2 => CmpOp::Ge,
        _ => CmpOp::Ne,
    };
    let v = i32::from(seed as i8);
    let scalar = match ty.unwrap_dict() {
        LogicalType::Int32 => ScalarValue::Int32(v),
        LogicalType::Int64 => ScalarValue::Int64(i64::from(v)),
        LogicalType::UInt64 => ScalarValue::UInt64(u64::from(seed)),
        LogicalType::Float64 => ScalarValue::Float64(f64::from(v) * 0.5),
        LogicalType::Bool => ScalarValue::Bool((seed & 4) != 0),
        LogicalType::Date32 => ScalarValue::Date32(19_000 + v),
        LogicalType::Utf8 => ScalarValue::Utf8(format!("s{}", seed & 7)),
        _ => return None,
    };
    Some(PredicateOp::Cmp(cmp, scalar))
}

fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_FUZZ_INPUT {
        return;
    }
    let ra: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::new(data.to_vec().into()));
    let budget = Arc::new(TrackingBudget::new(FUZZ_BUDGET_BYTES));
    let base_opts = StyReadOptions {
        max_page_bytes: FUZZ_MAX_PAGE_BYTES,
        max_footer_bytes: FUZZ_MAX_FOOTER_BYTES,
        budget: Some(Arc::clone(&budget) as Arc<dyn BudgetAccount>),
        verify_crc: true,
        ..StyReadOptions::default()
    };

    let Ok(reader) = StyReader::open(Arc::clone(&ra), &base_opts) else {
        assert_eq!(budget.net_reserved(), 0);
        return;
    };

    // 1. Bounded structural validation (SBBFs, aux slabs, CST slabs, and every page frame).
    let _ = reader.validate(&InlineExecutor, &NeverCancel);

    // 2. Full decode under bounded memory budget.
    {
        let _ = reader.read_all_batches(base_opts.clone(), &InlineExecutor, &NeverCancel);
    }
    assert_eq!(budget.net_reserved(), 0, "budget leak after full decode");

    // 3. Projected scan with predicate pushdown on col 0 (if present).
    let types = reader.meta().logical_types();
    if let Some(ty0) = types.first() {
        let seed = data.last().copied().unwrap_or(0);
        let preds = predicate_for(seed, ty0)
            .map(|op| vec![ScanPredicate { col: 0, op }])
            .unwrap_or_default();
        let proj_opts = StyReadOptions {
            projection: Some(vec![0]),
            predicates: preds,
            ..base_opts.clone()
        };
        let _ = reader.read_all_batches(proj_opts, &InlineExecutor, &NeverCancel);
        assert_eq!(budget.net_reserved(), 0, "budget leak after projected scan");
    }

    // 4. Aux slab & CST slab decode.
    let _ = reader.read_aux_slab("sty.cst");
    let _ = reader.read_cst_tree();

    // 5. Shredded VARIANT predicate-skip gate probe.
    if reader.meta().has_shredded_variant() && reader.meta().stripe_count() > 0 {
        for (ci, ty) in types.iter().enumerate() {
            if matches!(ty, LogicalType::Variant) {
                let paths = reader.meta().variant_shred_paths(ci);
                if let Some((p, _)) = paths.iter().find(|(p, _)| !p.is_empty()) {
                    let segs: Vec<&str> = p.split('.').collect();
                    let _ = reader.variant_field_may_match(
                        ci,
                        0,
                        &segs,
                        &PredicateOp::Cmp(CmpOp::Gt, ScalarValue::Int64(100)),
                    );
                }
            }
        }
    }
});
