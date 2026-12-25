use super::super::budget::BudgetPool;
use super::super::pipeline::CollectBatchSink;
use super::merge::{kway_merge_spill_runs_into_sink, spill_batches_multiplexed};
use super::*;
use crate::host::{InlineExecutor, NeverCancel, SpillFile};
use crate::model::columnar::{
    OwnedBatch, StringView, ValidityBitmap, VariantColumn, VariantMetadataBuilder, variant_enc,
};
use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

#[test]
fn bit_skipping_radix_sort_and_topk_nulls_and_ties() {
    let mut batch = VectorBatch::new_with_schema(&[LogicalType::Int64, LogicalType::Int64], 200);
    let mut bm = ValidityBitmap::all_valid(200);
    // Populate 200 rows with ties, negative values, and nulls.
    for i in 0..200i64 {
        let k0 = if i % 25 == 0 {
            bm.set_null(i as usize);
            0
        } else {
            ((i * 37) % 19) - 9
        };
        if let ColumnData::FlatI64(v) = &mut batch.columns[0].data {
            v.push(k0);
        }
        if let ColumnData::FlatI64(v) = &mut batch.columns[1].data {
            v.push(i);
        }
    }
    batch.columns[0].set_arrow_validity(Some(bm));
    batch.raw_len = 200;

    let keys = [
        SortKey {
            col: 0,
            descending: true,
            nulls_first: false,
        },
        SortKey::asc(1),
    ];

    let sorted = sort_batches(
        &[batch.clone()],
        &keys,
        CmpMode::Sql3vl,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let top15 = topk_batches(&[batch], &keys, 15, CmpMode::Sql3vl).unwrap();

    let mut all_rows = Vec::new();
    for b in &sorted {
        for r in 0..b.len() {
            all_rows.push((
                b.columns[0].slice_row_scalar(r),
                b.columns[1].slice_row_scalar(r),
            ));
        }
    }
    assert_eq!(all_rows.len(), 200);
    // Last 8 rows must be NULL (nulls_first == false) ordered ascending by col 1.
    for r in &all_rows[192..] {
        assert_eq!(r.0, ScalarValue::Null);
    }
    // First 15 rows of full sort must match topk(15) exactly!
    let mut top_rows = Vec::new();
    for b in &top15 {
        for r in 0..b.len() {
            top_rows.push((
                b.columns[0].slice_row_scalar(r),
                b.columns[1].slice_row_scalar(r),
            ));
        }
    }
    assert_eq!(top_rows, all_rows[..15]);
}

#[test]
fn cmp_scalars_cross_type_numerics_are_exact() {
    let asc = SortKey::asc(0);
    assert_eq!(
        cmp_scalars(
            &ScalarValue::Int64(2),
            &ScalarValue::Float64(1.5),
            &asc,
            CmpMode::JqTotalOrder
        ),
        Ordering::Greater
    );
    assert_eq!(
        cmp_scalars(
            &ScalarValue::Int64(1),
            &ScalarValue::Float64(1.5),
            &asc,
            CmpMode::JqTotalOrder
        ),
        Ordering::Less
    );
    assert_eq!(
        cmp_scalars(
            &ScalarValue::Int64(-1),
            &ScalarValue::Float64(-1.5),
            &asc,
            CmpMode::JqTotalOrder
        ),
        Ordering::Greater
    );
    assert_eq!(
        cmp_scalars(
            &ScalarValue::Int64(-2),
            &ScalarValue::Float64(-1.5),
            &asc,
            CmpMode::JqTotalOrder
        ),
        Ordering::Less
    );
    assert_eq!(
        cmp_scalars(
            &ScalarValue::Int64((1i64 << 54) + 1),
            &ScalarValue::Float64((1i64 << 54) as f64),
            &asc,
            CmpMode::JqTotalOrder
        ),
        Ordering::Greater
    );
    assert_eq!(
        cmp_scalars(
            &ScalarValue::Int32(42),
            &ScalarValue::Int64(42),
            &asc,
            CmpMode::Sql3vl
        ),
        Ordering::Equal
    );
    assert_eq!(
        cmp_scalars(
            &ScalarValue::Int128(i128::MAX),
            &ScalarValue::Float64(170_141_183_460_469_231_731_687_303_715_884_105_728.0),
            &asc,
            CmpMode::Sql3vl
        ),
        Ordering::Less
    );
    assert_eq!(
        cmp_scalars(
            &ScalarValue::Int64(0),
            &ScalarValue::Float64(f64::NAN),
            &asc,
            CmpMode::Sql3vl
        ),
        Ordering::Less
    );
    assert_eq!(
        cmp_scalars(
            &ScalarValue::Int64(0),
            &ScalarValue::Float64(f64::NAN),
            &asc,
            CmpMode::JqTotalOrder
        ),
        Ordering::Greater
    );
}

#[test]
fn external_kway_sort_spill_with_variant_keys_matches_in_memory() {
    use crate::engine::{BatchSliceSource, EngineConfig, PipelineGraph, Sink};
    use crate::host::{MemSpillIo, NoopClock, SpillIo};

    let n_batches = if cfg!(miri) { 4usize } else { 10usize };
    let per_batch = if cfg!(miri) { 32usize } else { 200usize };

    let mut mb = VariantMetadataBuilder::with_seed(5);
    let k_n = mb.intern(b"n");
    let (meta, rm) = mb.finish();

    let mut batches = Vec::with_capacity(n_batches);
    for bi in 0..n_batches {
        let mut arena = Vec::new();
        let mut v_views = Vec::with_capacity(per_batch);
        let mut ids = Vec::with_capacity(per_batch);
        let mut bm = ValidityBitmap::all_valid(per_batch);
        let mut any_null = false;

        for i in 0..per_batch {
            let g = (bi * per_batch + i) as i64;
            ids.push(g);
            if g % 19 == 0 {
                bm.set_null(i);
                any_null = true;
                v_views.push(VariantColumn::null_view());
            } else {
                let mut raw = Vec::new();
                match g % 4 {
                    0 => variant_enc::encode_i64(&mut raw, ((g * 37) % 101) - 50),
                    1 => variant_enc::encode_f64(&mut raw, (((g * 13) % 97) as f64) * 0.5),
                    2 => variant_enc::encode_str(
                        &mut raw,
                        alloc::format!("var_sort_str_{:04}", (g * 29) % 100).as_bytes(),
                    ),
                    _ => {
                        let mut inner = Vec::new();
                        variant_enc::encode_i64(&mut inner, (g * 7) % 41);
                        variant_enc::encode_object(&mut raw, &[(rm[k_n as usize], &inner)]);
                    }
                }
                if let Some(inl) = StringView::try_new_inline(&raw) {
                    v_views.push(inl);
                } else {
                    let off = arena.len() as u32;
                    arena.extend_from_slice(&raw);
                    v_views.push(StringView::new_outline(&raw, 0, off));
                }
            }
        }

        let var_bufs = if arena.is_empty() {
            crate::model::columnar::BufferBackingList::Empty
        } else {
            crate::model::columnar::BufferBackingList::One(
                crate::model::columnar::BufferBacking::from_vec(arena),
            )
        };
        let mut var_col = ColumnVector::new(
            LogicalType::Variant,
            ColumnData::Variant(Box::new(VariantColumn::from_parts(
                meta.clone(),
                v_views,
                var_bufs,
            ))),
        );
        var_col.set_arrow_validity(any_null.then_some(bm));

        batches.push(VectorBatch {
            columns: vec![
                var_col,
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(ids)),
            ],
            sel: None,
            raw_len: per_batch,
            batch_seq: bi as u64,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        });
    }

    let keys = vec![
        SortKey {
            col: 0,
            descending: true,
            nulls_first: false,
        },
        SortKey::asc(1),
    ];

    // Unspilled reference sort.
    let src_ref = BatchSliceSource::from_batches(&batches);
    let (ref_out, _) = PipelineGraph::new()
        .with_sink(Sink::Sort(keys.clone()))
        .execute(&src_ref, &InlineExecutor, &NeverCancel, &NoopClock)
        .unwrap();

    // Tight-budget external k-way spill sort.
    let spill = Arc::new(MemSpillIo::new(32 << 20));
    let tight_limit = if cfg!(miri) { 2 * 1024 } else { 12 * 1024 };
    let pool = Arc::new(BudgetPool::new(tight_limit, Some(Arc::clone(&spill) as _)));
    let cfg = EngineConfig {
        budget_pool: Some(Arc::clone(&pool)),
        ..EngineConfig::default()
    };
    let src_spill = BatchSliceSource::from_batches(&batches);
    let (spill_out, prof) = PipelineGraph::with_config(cfg)
        .with_sink(Sink::Sort(keys))
        .execute(&src_spill, &InlineExecutor, &NeverCancel, &NoopClock)
        .unwrap();

    assert!(
        prof.ops.last().unwrap().spilled_bytes > 0,
        "expected tight budget sort to spill sorted runs"
    );
    assert_eq!(spill.spill_bytes(), 0);
    assert_eq!(pool.used(), 0);

    let collect = |bs: &[OwnedBatch]| -> Vec<(ScalarValue, ScalarValue)> {
        let mut rows = Vec::new();
        for b in bs {
            for r in 0..b.len() {
                rows.push((
                    b.columns[0].slice_row_typed_scalar(r),
                    b.columns[1].slice_row_scalar(r),
                ));
            }
        }
        rows
    };
    let ref_rows = collect(&ref_out);
    let spill_rows = collect(&spill_out);
    assert_eq!(ref_rows.len(), n_batches * per_batch);
    assert_eq!(ref_rows, spill_rows);
}

#[test]
fn decimal_date32_timestamp64_external_sort_and_topk_preserve_values_and_order() {
    use crate::engine::{BatchSliceSource, EngineConfig, PipelineGraph, Sink};
    use crate::host::{MemSpillIo, NoopClock, SpillIo};
    use crate::model::columnar::TimeUnit;

    // Exercise Decimal(p <= 9) in FlatI32, Decimal(p <= 18) in FlatI64, Date32, and Timestamp64.
    let schema = [
        LogicalType::Decimal {
            precision: 9,
            scale: 2,
        },
        LogicalType::Decimal {
            precision: 18,
            scale: 4,
        },
        LogicalType::Date32,
        LogicalType::Timestamp64 {
            unit: TimeUnit::Microsecond,
            tz_id: 0,
        },
    ];

    let mut batches = Vec::new();
    let n_batches = if cfg!(miri) { 3usize } else { 8usize };
    let per_batch = if cfg!(miri) { 16usize } else { 128usize };
    for bi in 0..n_batches {
        let mut d9 = Vec::with_capacity(per_batch);
        let mut d18 = Vec::with_capacity(per_batch);
        let mut dt = Vec::with_capacity(per_batch);
        let mut ts = Vec::with_capacity(per_batch);
        for i in 0..per_batch {
            let g = (bi * per_batch + i) as i64;
            let key = ((g * 73 + 17) % 1000) - 500;
            d9.push((key * 100) as i32);
            d18.push(key * 10_000 + g);
            dt.push(19_000 + (key as i32));
            ts.push(1_700_000_000_000_000i64 + key * 1_000 + g);
        }
        batches.push(VectorBatch {
            columns: vec![
                ColumnVector::new(schema[0].clone(), ColumnData::FlatI32(d9)),
                ColumnVector::new(schema[1].clone(), ColumnData::FlatI64(d18)),
                ColumnVector::new(schema[2].clone(), ColumnData::FlatI32(dt)),
                ColumnVector::new(schema[3].clone(), ColumnData::FlatI64(ts)),
            ],
            sel: None,
            raw_len: per_batch,
            batch_seq: bi as u64,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        });
    }

    let keys = vec![SortKey::asc(0), SortKey::desc(1)];

    // External Sort under tight budget forces spill + k-way merge through scalars_rows_to_owned_batch.
    let spill = Arc::new(MemSpillIo::new(16 << 20));
    let budget_bytes = if cfg!(miri) { 512 } else { 4 * 1024 };
    let tight = Arc::new(BudgetPool::new(budget_bytes, Some(Arc::clone(&spill) as _)));
    let cfg = EngineConfig {
        budget_pool: Some(Arc::clone(&tight)),
        ..EngineConfig::default()
    };
    let src_sort = BatchSliceSource::from_batches(&batches);
    let (sorted_out, prof) = PipelineGraph::with_config(cfg)
        .with_sink(Sink::Sort(keys.clone()))
        .execute(&src_sort, &InlineExecutor, &NeverCancel, &NoopClock)
        .unwrap();
    assert!(prof.ops.last().unwrap().spilled_bytes > 0);
    assert_eq!(spill.spill_bytes(), 0);
    assert_eq!(tight.used(), 0);

    // TopK over the same batches exercises `cmp_col_row_vs_scalar` + `TopKCollector::finish_with_budget`.
    let k_limit = 15usize;
    let topk_out = topk_batches(&batches, &keys, k_limit, CmpMode::Sql3vl).unwrap();

    let extract = |bs: &[OwnedBatch]| -> Vec<(i128, i128, i32, i64)> {
        let mut out = Vec::new();
        for b in bs {
            for r in 0..b.len() {
                let ScalarValue::Decimal128 { value: v9, .. } =
                    b.columns[0].slice_row_typed_scalar(r)
                else {
                    panic!("expected Decimal128 for p=9");
                };
                let ScalarValue::Decimal128 { value: v18, .. } =
                    b.columns[1].slice_row_typed_scalar(r)
                else {
                    panic!("expected Decimal128 for p=18");
                };
                let ScalarValue::Date32(d) = b.columns[2].slice_row_typed_scalar(r) else {
                    panic!("expected Date32");
                };
                let ScalarValue::Timestamp64 { ticks, .. } = b.columns[3].slice_row_typed_scalar(r)
                else {
                    panic!("expected Timestamp64");
                };
                out.push((v9, v18, d, ticks));
            }
        }
        out
    };

    let sorted_rows = extract(&sorted_out);
    let topk_rows = extract(&topk_out);
    assert_eq!(sorted_rows.len(), n_batches * per_batch);
    assert_eq!(topk_rows.len(), k_limit);
    // Decimals must not be zeroed and TopK must match the first K sorted rows identically.
    assert!(sorted_rows.iter().any(|r| r.0 != 0 && r.1 != 0));
    assert_eq!(&sorted_rows[..k_limit], &topk_rows[..]);
    for w in sorted_rows.windows(2) {
        assert!(w[0].0 < w[1].0 || (w[0].0 == w[1].0 && w[0].1 >= w[1].1));
    }

    // Verify cross-scale Decimal and distinct Date32 < Timestamp64 ordering in cmp_scalars.
    let asc = SortKey::asc(0);
    assert_eq!(
        cmp_scalars(
            &ScalarValue::Decimal128 {
                value: 150,
                precision: 9,
                scale: 2,
            },
            &ScalarValue::Decimal128 {
                value: 15_000,
                precision: 18,
                scale: 4,
            },
            &asc,
            CmpMode::JqTotalOrder,
        ),
        Ordering::Equal
    );
    assert_eq!(
        cmp_scalars(
            &ScalarValue::Int64(2),
            &ScalarValue::Decimal128 {
                value: 150,
                precision: 9,
                scale: 2,
            },
            &asc,
            CmpMode::JqTotalOrder,
        ),
        Ordering::Greater
    );
    assert_eq!(
        cmp_scalars(
            &ScalarValue::Date32(100),
            &ScalarValue::Timestamp64 {
                ticks: 0,
                tz_id: 0,
                unit: TimeUnit::Nanosecond,
            },
            &asc,
            CmpMode::JqTotalOrder,
        ),
        Ordering::Less
    );
}

#[test]
fn sort_fallback_multiplexes_runs_into_single_spill_file() {
    use crate::host::{IoError, MemSpillIo, SpillIo};

    struct CountingSpillIo {
        inner: MemSpillIo,
        created: AtomicUsize,
    }
    impl SpillIo for CountingSpillIo {
        fn create_file(&self) -> Result<Box<dyn SpillFile>, IoError> {
            self.created.fetch_add(1, AtomicOrdering::Relaxed);
            self.inner.create_file()
        }
        fn spill_bytes(&self) -> u64 {
            self.inner.spill_bytes()
        }
    }

    let spill = Arc::new(CountingSpillIo {
        inner: MemSpillIo::new(32 << 20),
        created: AtomicUsize::new(0),
    });
    let schema = vec![LogicalType::Int64];
    let mut batches = Vec::new();
    for bi in 0..8u64 {
        let vals: Vec<i64> = (0..128i64)
            .map(|i| 10_000 - (bi as i64 * 128 + i))
            .collect();
        batches.push(VectorBatch {
            columns: vec![ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vals),
            )],
            sel: None,
            raw_len: 128,
            batch_seq: bi,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        });
    }
    let runs = spill_batches_multiplexed(
        batches,
        &schema,
        &[SortKey::asc(0)],
        CmpMode::Sql3vl,
        2 * 1024,
        128,
        &(Arc::clone(&spill) as Arc<dyn SpillIo>),
        None,
        &NeverCancel,
    )
    .unwrap();
    assert!(runs.len() >= 2, "expected multiple runs");
    assert_eq!(
        spill.created.load(AtomicOrdering::Relaxed),
        1,
        "all runs in one flush must share 1 SpillFile"
    );
    let pool = BudgetPool::new(64 * 1024, Some(Arc::clone(&spill) as _));
    let mut out_sink = CollectBatchSink::new();
    kway_merge_spill_runs_into_sink(
        runs,
        &schema,
        &Arc::from(vec![SortKey::asc(0)]),
        CmpMode::Sql3vl,
        &pool,
        None,
        &NeverCancel,
        &mut out_sink,
    )
    .unwrap();
    assert_eq!(out_sink.rows(), 8 * 128);
    assert_eq!(spill.spill_bytes(), 0);
    assert_eq!(pool.used(), 0);
}
