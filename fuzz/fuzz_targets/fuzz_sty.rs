#![no_main]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use libfuzzer_sys::fuzz_target;
use stury::formats::sty::{
    StyReadOptions, StyReader, StyWriteOptions, fuzz_probe_internal, write_sty_batches,
};
use stury::host::{InlineExecutor, NeverCancel, OwnedReadAt, ReadAt};
use stury::model::columnar::{
    BudgetAccount, BufferBacking, BufferBackingList, CmpOp, ColumnData, ColumnPredicate,
    ColumnVector, DynamicFilterSlot, LogicalType, OwnedBatch, PredicateOp, ScalarValue,
    ScanPredicate, StringView, TimeUnit, ValidityBitmap, VectorBatch, eval_column_predicate,
};
use stury::ops::query::{StyTableSource, TableSource};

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

fn rich_predicate(seed: u8, col: usize, ty: &LogicalType) -> ScanPredicate {
    let v = i32::from(seed as i8);
    let mk_scalar = |delta: i32| match ty.unwrap_dict() {
        LogicalType::Int32 => ScalarValue::Int32(v.saturating_add(delta)),
        LogicalType::Int64 => ScalarValue::Int64(i64::from(v) + i64::from(delta)),
        LogicalType::UInt64 => ScalarValue::UInt64(u64::from(seed.wrapping_add(delta as u8))),
        LogicalType::Float64 => ScalarValue::Float64(f64::from(v + delta) * 0.5),
        LogicalType::Bool => ScalarValue::Bool(((seed ^ (delta as u8)) & 1) != 0),
        LogicalType::Date32 => ScalarValue::Date32(19_000 + v + delta),
        LogicalType::Timestamp64 { unit, tz_id } => ScalarValue::Timestamp64 {
            ticks: i64::from(v + delta) * 1_000,
            tz_id: *tz_id,
            unit: *unit,
        },
        LogicalType::Decimal { precision, scale } => ScalarValue::Decimal128 {
            value: i128::from(v + delta) * 25,
            precision: *precision,
            scale: *scale,
        },
        LogicalType::Utf8 => {
            ScalarValue::Utf8(format!("k{}", (seed.wrapping_add(delta as u8)) & 7))
        }
        LogicalType::Binary => {
            ScalarValue::Binary(vec![b'a' + (seed.wrapping_add(delta as u8) & 7)])
        }
        _ => ScalarValue::Null,
    };
    let op = match (seed >> 4) & 7 {
        0 => PredicateOp::IsNull,
        1 => PredicateOp::IsNotNull,
        2 => PredicateOp::Cmp(CmpOp::Eq, mk_scalar(0)),
        3 => PredicateOp::Cmp(CmpOp::Ne, mk_scalar(0)),
        4 => PredicateOp::Cmp(CmpOp::Lt, mk_scalar(0)),
        5 => PredicateOp::Between {
            lo: mk_scalar(-2),
            hi: mk_scalar(2),
            lo_inclusive: (seed & 1) != 0,
            hi_inclusive: (seed & 2) != 0,
        },
        6 => PredicateOp::InList(vec![mk_scalar(0), mk_scalar(1), mk_scalar(3)]),
        _ => match ty.unwrap_dict() {
            LogicalType::Utf8 => PredicateOp::Prefix(format!("k{}", seed & 3)),
            _ => PredicateOp::Or(vec![
                PredicateOp::Cmp(CmpOp::Eq, mk_scalar(0)),
                PredicateOp::Cmp(CmpOp::Ge, mk_scalar(4)),
            ]),
        },
    };
    ScanPredicate { col, op }
}

fn flatten_rows(batches: &[OwnedBatch]) -> Vec<Vec<ScalarValue>> {
    let mut rows = Vec::new();
    for b in batches {
        if let Some(ref sel) = b.sel {
            for &r in sel {
                rows.push(
                    b.columns
                        .iter()
                        .map(|c| c.slice_row_typed_scalar(r as usize))
                        .collect(),
                );
            }
        } else {
            for r in 0..b.raw_len {
                rows.push(
                    b.columns
                        .iter()
                        .map(|c| c.slice_row_typed_scalar(r))
                        .collect(),
                );
            }
        }
    }
    rows
}

fn scalar_bit_eq(a: &ScalarValue, b: &ScalarValue) -> bool {
    match (a, b) {
        (ScalarValue::Float64(x), ScalarValue::Float64(y)) => x.to_bits() == y.to_bits(),
        _ => a == b,
    }
}

fn fuzz_container_reader(data: &[u8]) {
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

    let _ = reader.validate(&InlineExecutor, &NeverCancel);
    assert_eq!(budget.net_reserved(), 0, "budget leak after validate");

    {
        let _ = reader.read_all_batches(base_opts.clone(), &InlineExecutor, &NeverCancel);
    }
    assert_eq!(budget.net_reserved(), 0, "budget leak after full decode");

    let types = reader.meta().logical_types();
    if let Some(ty0) = types.first() {
        let seed = data.last().copied().unwrap_or(0);
        let pred = rich_predicate(seed, 0, ty0);
        let proj_opts = StyReadOptions {
            projection: Some(vec![0]),
            predicates: vec![pred],
            ..base_opts.clone()
        };
        let _ = reader.read_all_batches(proj_opts, &InlineExecutor, &NeverCancel);
        assert_eq!(budget.net_reserved(), 0, "budget leak after projected scan");
    }

    if reader.meta().row_count() > 0 {
        let ord = u64::from(data.first().copied().unwrap_or(0)) % reader.meta().row_count();
        let _ = reader.fetch_rows(&[ord], None, &base_opts, &NeverCancel);
        assert_eq!(budget.net_reserved(), 0, "budget leak after fetch_rows");
    }

    // Exercise StyTableSource metadata, table_stats, and empty-projection COUNT(*) scan.
    if let Ok(tsrc) = StyTableSource::from_read_at(Arc::clone(&ra)) {
        let _ = tsrc.table_stats();
        let _ = tsrc.exact_row_count();
        let _ = tsrc.open_source(Some(&[]), &[], None, None, &InlineExecutor, &NeverCancel);
    }

    let _ = reader.read_aux_slab("sty.cst");
    let _ = reader.read_cst_tree();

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
}

fn fuzz_differential_pruning(data: &[u8]) {
    if data.len() < 8 {
        return;
    }
    let rows = ((data[0] as usize) % 96) + 1;
    let stripe_rows = ((data[1] as usize) % 24) + 4;
    let pred_seed0 = data[2];
    let pred_seed1 = data[3];
    let use_two_preds = (data[4] & 1) != 0;
    let use_dyn_filter = (data[4] & 2) != 0;
    let codec_sel = data[4] >> 2;
    let payload = &data[5..];

    let mut i64_vals = Vec::with_capacity(rows);
    let mut i64_bm = ValidityBitmap::all_valid(rows);
    let mut f64_vals = Vec::with_capacity(rows);
    let mut f64_bm = ValidityBitmap::all_valid(rows);
    let mut str_views = Vec::with_capacity(rows);
    let mut str_buf = Vec::new();
    let mut str_bm = ValidityBitmap::all_valid(rows);
    let mut dec_vals = Vec::with_capacity(rows);
    let mut ts_vals = Vec::with_capacity(rows);

    for r in 0..rows {
        let b = payload[r % payload.len()];
        let b2 = payload[(r * 3 + 1) % payload.len()];
        if (b & 0x07) == 0 {
            i64_bm.set_null(r);
            i64_vals.push(0);
        } else {
            i64_vals.push(i64::from(b as i8));
        }
        if (b2 & 0x0F) == 0 {
            f64_bm.set_null(r);
            f64_vals.push(0.0);
        } else if (b2 & 0x0F) == 1 {
            f64_vals.push(f64::NAN);
        } else if (b2 & 0x0F) == 2 {
            f64_vals.push(-0.0);
        } else {
            f64_vals.push(f64::from(b2 as i8) * 0.5);
        }
        if (b & 0x18) == 0x18 {
            str_bm.set_null(r);
            str_views.push(StringView::EMPTY);
        } else {
            let s = format!("k{}", b & 7);
            let sb = s.as_bytes();
            let sv = StringView::try_new_inline(sb).unwrap_or_else(|| {
                let off = str_buf.len() as u32;
                str_buf.extend_from_slice(sb);
                StringView::new_outline(sb, 0, off)
            });
            str_views.push(sv);
        }
        dec_vals.push(i64::from(b as i8) * 25);
        ts_vals.push(i64::from(b2 as i8) * 1_000);
    }

    let str_bufs = if str_buf.is_empty() {
        BufferBackingList::Empty
    } else {
        BufferBackingList::One(BufferBacking::from_vec(str_buf))
    };
    let schema = [
        LogicalType::Int64,
        LogicalType::Float64,
        LogicalType::Utf8,
        LogicalType::Decimal {
            precision: 12,
            scale: 2,
        },
        LogicalType::Timestamp64 {
            unit: TimeUnit::Millisecond,
            tz_id: 0,
        },
    ];
    let batch = VectorBatch {
        columns: vec![
            ColumnVector::with_validity(
                schema[0].clone(),
                ColumnData::FlatI64(i64_vals),
                Some(i64_bm),
            ),
            ColumnVector::with_validity(
                schema[1].clone(),
                ColumnData::FlatF64(f64_vals),
                Some(f64_bm),
            ),
            ColumnVector::with_validity(
                schema[2].clone(),
                ColumnData::StringView {
                    views: str_views,
                    buffers: str_bufs,
                },
                Some(str_bm),
            ),
            ColumnVector::new(schema[3].clone(), ColumnData::FlatI64(dec_vals)),
            ColumnVector::new(schema[4].clone(), ColumnData::FlatI64(ts_vals)),
        ],
        sel: None,
        raw_len: rows,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };

    let mut wopts = match codec_sel & 3 {
        0 => StyWriteOptions::default().with_uncompressed(),
        1 => StyWriteOptions::default().with_lz4(),
        2 => StyWriteOptions::default().with_snappy(),
        _ => StyWriteOptions::default().with_zstd(),
    };
    wopts.stripe_row_limit = stripe_rows;
    wopts.page_target_bytes = 4096;
    wopts.compress_footer = (codec_sel & 4) != 0;

    let Ok(bytes) = write_sty_batches(
        &["i", "f", "s", "d", "t"],
        &schema,
        &[batch],
        wopts,
        &InlineExecutor,
        &NeverCancel,
    ) else {
        return;
    };

    let ra: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::new(bytes.into()));
    let reader = StyReader::open(Arc::clone(&ra), &StyReadOptions::default())
        .expect("freshly written sty must open");
    reader
        .validate(&InlineExecutor, &NeverCancel)
        .expect("freshly written sty must validate");

    let full = reader
        .read_all_batches(StyReadOptions::default(), &InlineExecutor, &NeverCancel)
        .expect("full scan");
    let full_rows = flatten_rows(&full);
    assert_eq!(full_rows.len(), rows);

    // Build 1 or 2 predicates over distinct projected columns and compare pruned scan vs in-memory filter!
    let c0 = (pred_seed0 as usize) % schema.len();
    let c1 = (c0 + 1 + ((pred_seed1 as usize) % (schema.len() - 1))) % schema.len();
    let mut preds = vec![rich_predicate(pred_seed0, c0, &schema[c0])];
    if use_two_preds {
        preds.push(rich_predicate(pred_seed1, c1, &schema[c1]));
    }

    let dyn_slot = if use_dyn_filter {
        let slot = Arc::new(DynamicFilterSlot::new());
        slot.publish(Arc::new(ColumnPredicate::single(rich_predicate(
            pred_seed0.wrapping_add(7),
            0,
            &schema[0],
        ))));
        Some(slot)
    } else {
        None
    };

    let pruned = reader
        .read_all_batches(
            StyReadOptions {
                predicates: preds.clone(),
                dynamic_filter: dyn_slot.clone(),
                ..StyReadOptions::default()
            },
            &InlineExecutor,
            &NeverCancel,
        )
        .expect("pruned scan");
    let pruned_rows = flatten_rows(&pruned);

    // Compute ground truth by applying the exact same predicates in memory to `full`.
    let mut expected_rows = Vec::new();
    let mut scratch = Vec::new();
    let dyn_pred = dyn_slot
        .as_ref()
        .map(|_| rich_predicate(pred_seed0.wrapping_add(7), 0, &schema[0]));
    for b in &full {
        let mut sel: Option<Vec<u32>> = None;
        for p in preds.iter().chain(dyn_pred.iter()) {
            eval_column_predicate(
                &b.columns[p.col],
                &p.op,
                sel.as_deref(),
                b.raw_len,
                &mut scratch,
            );
            sel = Some(std::mem::take(&mut scratch));
        }
        for r in sel.unwrap_or_default() {
            expected_rows.push(
                b.columns
                    .iter()
                    .map(|c| c.slice_row_typed_scalar(r as usize))
                    .collect::<Vec<_>>(),
            );
        }
    }

    assert_eq!(
        pruned_rows.len(),
        expected_rows.len(),
        "pruning row count mismatch (preds={preds:?})"
    );
    for (i, (a, b)) in pruned_rows.iter().zip(expected_rows.iter()).enumerate() {
        for (c, (sa, sb)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                scalar_bit_eq(sa, sb),
                "pruning value mismatch at row {i} col {c}: {sa:?} vs {sb:?}"
            );
        }
    }

    // Verify `fetch_rows` point lookup parity (including unsorted + duplicate ordinals).
    let lookup_ords: Vec<u64> = payload
        .iter()
        .take(12)
        .map(|&b| u64::from(b) % (rows as u64))
        .collect();
    let fetched = reader
        .fetch_rows(&lookup_ords, None, &StyReadOptions::default(), &NeverCancel)
        .expect("fetch_rows");
    let fetched_rows = flatten_rows(&[fetched]);
    assert_eq!(fetched_rows.len(), lookup_ords.len());
    for (i, &ord) in lookup_ords.iter().enumerate() {
        for (c, (sa, sb)) in fetched_rows[i]
            .iter()
            .zip(full_rows[ord as usize].iter())
            .enumerate()
        {
            assert!(
                scalar_bit_eq(sa, sb),
                "fetch_rows mismatch at pos {i} ord {ord} col {c}: {sa:?} vs {sb:?}"
            );
        }
    }
}

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > MAX_FUZZ_INPUT {
        return;
    }
    let mode = data[0] & 7;
    let body = &data[1..];
    match mode {
        0 => fuzz_container_reader(body),
        1..=5 => fuzz_probe_internal(mode, body),
        _ => fuzz_differential_pruning(body),
    }
});
