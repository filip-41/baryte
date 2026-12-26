use super::*;
use crate::host::{InlineExecutor, MemSpillIo, NeverCancel, SpillIo};
use crate::model::columnar::{ColumnVector, ScalarValue, StringView, ValidityBitmap};
use alloc::sync::Arc;
use core::cmp::Ordering;

fn make_i64_f64_batch(keys: &[Option<i64>], vals: &[Option<f64>]) -> OwnedBatch {
    let n = keys.len();
    let mut b = VectorBatch::new_with_schema(&[LogicalType::Int64, LogicalType::Float64], n);
    let mut kbm = ValidityBitmap::all_valid(n);
    let mut k_null = false;
    let mut vbm = ValidityBitmap::all_valid(n);
    let mut v_null = false;
    if let ColumnData::FlatI64(kv) = &mut b.columns[0].data {
        for (i, k) in keys.iter().enumerate() {
            match k {
                Some(x) => kv.push(*x),
                None => {
                    kv.push(0);
                    kbm.set_null(i);
                    k_null = true;
                }
            }
        }
    }
    if let ColumnData::FlatF64(vv) = &mut b.columns[1].data {
        for (i, v) in vals.iter().enumerate() {
            match v {
                Some(x) => vv.push(*x),
                None => {
                    vv.push(0.0);
                    vbm.set_null(i);
                    v_null = true;
                }
            }
        }
    }
    b.columns[0].set_arrow_validity(k_null.then_some(kbm));
    b.columns[1].set_arrow_validity(v_null.then_some(vbm));
    b.raw_len = n;
    b
}

#[test]
fn ungrouped_empty_and_4way_non_null() {
    let schema = [LogicalType::Int64, LogicalType::Float64];
    let spec = AggregateSpec {
        group_by: Vec::new(),
        aggs: vec![
            AggOp::CountStar,
            AggOp::Count(0),
            AggOp::Sum(0),
            AggOp::Avg(1),
            AggOp::Min(0),
            AggOp::Max(1),
        ],
        grouping_sets: Vec::new(),
    };
    let budget = BudgetPool::new(1 << 20, None);

    // Empty ungrouped input -> 1 row with Count=0, Sum/Avg/Min/Max=NULL.
    let (empty_out, _) = aggregate_batches(
        &[],
        &schema,
        &spec,
        &budget,
        42,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(empty_out.len(), 1);
    assert_eq!(empty_out[0].len(), 1);
    assert_eq!(
        empty_out[0].columns[0].slice_row_scalar(0),
        ScalarValue::Int64(0)
    );
    assert_eq!(
        empty_out[0].columns[2].slice_row_scalar(0),
        ScalarValue::Null
    );

    let keys: Vec<Option<i64>> = (1..=100).map(Some).collect();
    let vals: Vec<Option<f64>> = (1..=100).map(|x| Some(x as f64 * 0.5)).collect();
    let batch = make_i64_f64_batch(&keys, &vals);
    let (out, _) = aggregate_batches(
        &[batch],
        &schema,
        &spec,
        &budget,
        42,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(
        out[0].columns[0].slice_row_scalar(0),
        ScalarValue::Int64(100)
    );
    assert_eq!(
        out[0].columns[2].slice_row_scalar(0),
        ScalarValue::Int128(5050)
    );
    assert_eq!(
        out[0].columns[3].slice_row_scalar(0),
        ScalarValue::Float64(25.25)
    );
    assert_eq!(out[0].columns[4].slice_row_scalar(0), ScalarValue::Int64(1));
    assert_eq!(
        out[0].columns[5].slice_row_scalar(0),
        ScalarValue::Float64(50.0)
    );
}

#[test]
fn grouped_null_nan_neg_zero_and_oom_without_spill() {
    let schema = [LogicalType::Float64, LogicalType::Int64];
    let mut b = VectorBatch::new_with_schema(&schema, 8);
    if let ColumnData::FlatF64(k) = &mut b.columns[0].data {
        k.extend_from_slice(&[
            -0.0,
            0.0,
            f64::NAN,
            f64::from_bits(0xffff_ffff_ffff_ffff), // negative NaN
            0.0,                                   // NULL slot
            0.0,                                   // NULL slot
        ]);
    }
    let mut bm = ValidityBitmap::all_valid(6);
    bm.set_null(4);
    bm.set_null(5);
    b.columns[0].set_arrow_validity(Some(bm));
    if let ColumnData::FlatI64(v) = &mut b.columns[1].data {
        v.extend_from_slice(&[1, 2, 10, 20, 100, 200]);
    }
    b.raw_len = 6;

    let spec = AggregateSpec {
        group_by: vec![0],
        aggs: vec![AggOp::CountStar, AggOp::Sum(1)],
        grouping_sets: Vec::new(),
    };
    let budget = BudgetPool::new(1 << 20, None);
    let (out, _) = aggregate_batches(
        &[b.clone()],
        &schema,
        &spec,
        &budget,
        7,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let total_groups: usize = out.iter().map(VectorBatch::len).sum();
    // Exactly 3 groups: +0.0 (sum 3), NaN (sum 30), NULL (sum 300).
    assert_eq!(total_groups, 3);

    // Tiny budget without SpillIo must return OutOfMemory.
    let tiny = BudgetPool::new(128, None);
    let err = aggregate_batches(
        &[b],
        &schema,
        &spec,
        &tiny,
        7,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap_err();
    assert_eq!(err, EngineError::OutOfMemory);
}

#[test]
fn grouped_spill_and_identical_key_skew_fallback_parity() {
    // Skewed identical key (key = 42) + distinct keys split across batches so tight budget
    // forces spills + external k-way merge (smaller row count under Miri for speed).
    let (num_chunks, per_chunk, tight_limit) = if cfg!(miri) {
        (4usize, 100usize, 4 * 1024)
    } else {
        (8usize, 500usize, 24 * 1024)
    };
    let total_rows = num_chunks * per_chunk;
    let expected_groups = 1 + total_rows / 2;

    let schema = [LogicalType::Int64, LogicalType::Float64];
    let mut batches = Vec::new();
    for chunk in 0..num_chunks {
        let mut ks = Vec::with_capacity(per_chunk);
        let mut vs = Vec::with_capacity(per_chunk);
        for i in 0..per_chunk {
            let idx = chunk * per_chunk + i;
            let k = if idx % 2 == 0 {
                42i64
            } else {
                1000 + (idx as i64 / 2)
            };
            ks.push(Some(k));
            vs.push(Some((idx % 100) as f64));
        }
        batches.push(make_i64_f64_batch(&ks, &vs));
    }

    let spec = AggregateSpec {
        group_by: vec![0],
        aggs: vec![
            AggOp::CountStar,
            AggOp::Sum(1),
            AggOp::Min(1),
            AggOp::Max(1),
        ],
        grouping_sets: Vec::new(),
    };

    // Reference run with generous budget (no spill).
    let big_budget = BudgetPool::new(64 << 20, None);
    let (ref_batches, ref_spilled) = aggregate_batches(
        &batches,
        &schema,
        &spec,
        &big_budget,
        99,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(ref_spilled, 0);

    // Tight budget with MemSpillIo -> MUST spill and match reference bit-for-bit!
    let spill_io = Arc::new(MemSpillIo::new(32 << 20));
    let tight_budget = BudgetPool::new(tight_limit, Some(Arc::clone(&spill_io) as _));
    let (spill_batches, spilled_bytes) = aggregate_batches(
        &batches,
        &schema,
        &spec,
        &tight_budget,
        99,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert!(
        spilled_bytes > 0,
        "expected tight budget to spill bytes via MemSpillIo"
    );
    // All temporary spill handles must be cleaned up on completion!
    assert_eq!(spill_io.spill_bytes(), 0);
    assert_eq!(tight_budget.used(), 0);

    let collect = |bs: &[OwnedBatch]| -> Vec<(i64, i64, f64, f64, f64)> {
        let mut rows = Vec::new();
        for b in bs {
            for r in 0..b.len() {
                let ScalarValue::Int64(k) = b.columns[0].slice_row_scalar(r) else {
                    panic!("bad key");
                };
                let ScalarValue::Int64(c) = b.columns[1].slice_row_scalar(r) else {
                    panic!("bad count");
                };
                let ScalarValue::Float64(s) = b.columns[2].slice_row_scalar(r) else {
                    panic!("bad sum");
                };
                let ScalarValue::Float64(mn) = b.columns[3].slice_row_scalar(r) else {
                    panic!("bad min");
                };
                let ScalarValue::Float64(mx) = b.columns[4].slice_row_scalar(r) else {
                    panic!("bad max");
                };
                rows.push((k, c, s, mn, mx));
            }
        }
        rows.sort_by_key(|r| r.0);
        rows
    };

    let ref_rows = collect(&ref_batches);
    let spill_rows = collect(&spill_batches);
    assert_eq!(ref_rows.len(), expected_groups);
    assert_eq!(ref_rows, spill_rows);
}

#[test]
fn grouped_string_view_multi_key_and_dictionary_fast_path() {
    use crate::model::columnar::{BufferBacking, BufferBackingList, DictKeys};
    use alloc::boxed::Box;
    use alloc::string::String;

    let dict_ty = LogicalType::Dict {
        key_bits: 32,
        value_type: Box::new(LogicalType::Utf8),
    };
    let schema = [dict_ty.clone(), LogicalType::Int64];

    let mut arena = Vec::new();
    let long_a = b"long_dictionary_category_alpha_01";
    let long_b = b"long_dictionary_category_beta__02";
    let off_a = arena.len() as u32;
    arena.extend_from_slice(long_a);
    let off_b = arena.len() as u32;
    arena.extend_from_slice(long_b);

    let dict_vals = ColumnVector::new(
        LogicalType::Utf8,
        ColumnData::StringView {
            views: vec![
                StringView::new_inline(b"short"),
                StringView::new_outline(long_a, 0, off_a),
                StringView::new_outline(long_b, 0, off_b),
            ],
            buffers: BufferBackingList::One(BufferBacking::from_vec(arena)),
        },
    );
    let dict_col = ColumnVector::new(
        dict_ty,
        ColumnData::Dictionary {
            keys: DictKeys::U32(vec![0, 1, 2, 0, 1, 2, 1]),
            values: Arc::new(dict_vals),
        },
    );
    let val_col = ColumnVector::new(
        LogicalType::Int64,
        ColumnData::FlatI64(vec![10, 20, 30, 40, 50, 60, 70]),
    );
    let batch = VectorBatch {
        columns: vec![dict_col, val_col],
        sel: None,
        raw_len: 7,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };

    let spec = AggregateSpec {
        group_by: vec![0],
        aggs: vec![AggOp::CountStar, AggOp::Sum(1)],
        grouping_sets: Vec::new(),
    };
    let budget = BudgetPool::new(1 << 20, None);
    let (out, _) = aggregate_batches(
        &[batch],
        &schema,
        &spec,
        &budget,
        13,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();

    let mut rows = Vec::new();
    for b in &out {
        for r in 0..b.len() {
            let ScalarValue::Utf8(k) = b.columns[0].slice_row_scalar(r) else {
                panic!("expected utf8 key");
            };
            let ScalarValue::Int64(c) = b.columns[1].slice_row_scalar(r) else {
                panic!("expected count");
            };
            let ScalarValue::Int128(s) = b.columns[2].slice_row_scalar(r) else {
                panic!("expected sum");
            };
            rows.push((k, c, s));
        }
    }
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(
        rows,
        vec![
            (String::from("long_dictionary_category_alpha_01"), 3, 140),
            (String::from("long_dictionary_category_beta__02"), 2, 90),
            (String::from("short"), 2, 50),
        ]
    );
}

#[test]
fn dictionary_fast_path_skips_unreferenced_entries_no_phantom_groups() {
    use crate::model::columnar::{BufferBackingList, DictKeys};
    use alloc::boxed::Box;
    use alloc::string::String;

    let dict_ty = LogicalType::Dict {
        key_bits: 32,
        value_type: Box::new(LogicalType::Utf8),
    };
    let schema = [dict_ty.clone(), LogicalType::Int64];

    // Dictionary has 4 entries, but surviving compacted rows only reference codes 1 and 3.
    // Codes 0 and 2 have zero rows and must NOT produce phantom `COUNT(*) = 0` groups.
    let dict_vals = ColumnVector::new(
        LogicalType::Utf8,
        ColumnData::StringView {
            views: vec![
                StringView::new_inline(b"unused_0"),
                StringView::new_inline(b"used_1"),
                StringView::new_inline(b"unused_2"),
                StringView::new_inline(b"used_3"),
            ],
            buffers: BufferBackingList::Empty,
        },
    );
    let batch = VectorBatch {
        columns: vec![
            ColumnVector::new(
                dict_ty,
                ColumnData::Dictionary {
                    keys: DictKeys::U32(vec![1, 3, 1]),
                    values: Arc::new(dict_vals),
                },
            ),
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![10, 20, 30])),
        ],
        sel: None,
        raw_len: 3,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };

    let spec = AggregateSpec {
        group_by: vec![0],
        aggs: vec![AggOp::CountStar, AggOp::Sum(1)],
        grouping_sets: Vec::new(),
    };
    let budget = BudgetPool::new(1 << 20, None);
    let (out, _) = aggregate_batches(
        &[batch],
        &schema,
        &spec,
        &budget,
        7,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();

    let mut rows = Vec::new();
    for b in &out {
        for r in 0..b.len() {
            let ScalarValue::Utf8(k) = b.columns[0].slice_row_scalar(r) else {
                panic!("expected utf8 key");
            };
            let ScalarValue::Int64(c) = b.columns[1].slice_row_scalar(r) else {
                panic!("expected count");
            };
            let ScalarValue::Int128(s) = b.columns[2].slice_row_scalar(r) else {
                panic!("expected sum");
            };
            rows.push((k, c, s));
        }
    }
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(
        rows,
        vec![
            (String::from("used_1"), 2, 40),
            (String::from("used_3"), 1, 20),
        ]
    );
}

#[test]
fn sum_date32_rejected_by_schema_validation() {
    let schema = [LogicalType::Date32];
    let spec = AggregateSpec {
        group_by: Vec::new(),
        aggs: vec![AggOp::Sum(0)],
        grouping_sets: Vec::new(),
    };
    assert!(matches!(
        aggregate_output_schema(&schema, &spec),
        Err(EngineError::TypeMismatch(_))
    ));
}

#[test]
fn grouped_variant_keys_and_variant_aggregates_with_spill_parity() {
    use crate::model::columnar::{
        BufferBacking, BufferBackingList, VariantColumn, VariantMetadataBuilder, VariantRef,
        decode_variant_framed, variant_enc,
    };
    use alloc::boxed::Box;

    // Batch 1 has metadata dictionary {"k": 0}; Batch 2 has {"a": 0, "k": 1} (different ID for "k"!).
    // Also tests cross-type numeric unification (`Int64(1)` == `Float64(1.0)`), distinct strings,
    // distinct objects, and `PRIM_NULL` inside a Variant column.
    let mut mb1 = VariantMetadataBuilder::with_seed(1);
    let k1 = mb1.intern(b"k");
    let (meta1, rm1) = mb1.finish();

    let mut mb2 = VariantMetadataBuilder::with_seed(2);
    let _a2 = mb2.intern(b"a");
    let k2 = mb2.intern(b"k");
    let (meta2, rm2) = mb2.finish();

    let make_batch = |meta: Vec<u8>, k_id: u32, use_float_one: bool| -> OwnedBatch {
        let mut arena = Vec::new();
        let mut push_v = |raw: &[u8]| -> StringView {
            if let Some(inl) = StringView::try_new_inline(raw) {
                inl
            } else {
                let off = arena.len() as u32;
                arena.extend_from_slice(raw);
                StringView::new_outline(raw, 0, off)
            }
        };

        let mut v_one = Vec::new();
        if use_float_one {
            variant_enc::encode_f64(&mut v_one, 1.0);
        } else {
            variant_enc::encode_i64(&mut v_one, 1);
        }
        let mut v_two = Vec::new();
        variant_enc::encode_i64(&mut v_two, 2);
        let mut v_str = Vec::new();
        variant_enc::encode_str(&mut v_str, b"long_variant_string_group_key_value");
        let mut v_obj = Vec::new();
        variant_enc::encode_object(&mut v_obj, &[(k_id, &v_two)]);
        let mut v_ten = Vec::new();
        variant_enc::encode_i64(&mut v_ten, 10);
        let mut v_twenty = Vec::new();
        variant_enc::encode_f64(&mut v_twenty, 20.5);

        let key_views = vec![
            push_v(&v_one),
            push_v(&v_str),
            push_v(&v_obj),
            VariantColumn::null_view(),
        ];
        let val_views = vec![
            push_v(&v_ten),
            push_v(&v_twenty),
            push_v(&v_one),
            VariantColumn::null_view(),
        ];
        let bufs = if arena.is_empty() {
            BufferBackingList::Empty
        } else {
            BufferBackingList::One(BufferBacking::from_vec(arena))
        };
        VectorBatch {
            columns: vec![
                ColumnVector::new(
                    LogicalType::Variant,
                    ColumnData::Variant(Box::new(VariantColumn::from_parts(
                        meta.clone(),
                        key_views,
                        bufs.clone(),
                    ))),
                ),
                ColumnVector::new(
                    LogicalType::Variant,
                    ColumnData::Variant(Box::new(VariantColumn::from_parts(meta, val_views, bufs))),
                ),
            ],
            sel: None,
            raw_len: 4,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        }
    };

    let b1 = make_batch(meta1, rm1[k1 as usize], false);
    let b2 = make_batch(meta2, rm2[k2 as usize], true);
    let batches = [b1, b2];
    let schema = [LogicalType::Variant, LogicalType::Variant];
    let spec = AggregateSpec {
        group_by: vec![0],
        aggs: vec![
            AggOp::CountStar,
            AggOp::Count(1),
            AggOp::Sum(1),
            AggOp::Avg(1),
            AggOp::Min(1),
            AggOp::Max(1),
        ],
        grouping_sets: Vec::new(),
    };

    let big_budget = BudgetPool::new(16 << 20, None);
    let (ref_out, _) = aggregate_batches(
        &batches,
        &schema,
        &spec,
        &big_budget,
        77,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();

    let spill = Arc::new(MemSpillIo::new(16 << 20));
    let tight_budget = BudgetPool::new(512, Some(Arc::clone(&spill) as _));
    let (spill_out, spilled) = aggregate_batches(
        &batches,
        &schema,
        &spec,
        &tight_budget,
        77,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert!(spilled > 0);
    assert_eq!(spill.spill_bytes(), 0);
    assert_eq!(tight_budget.used(), 0);

    let extract_groups = |bs: &[OwnedBatch]| -> Vec<(i64, i64, Option<f64>, Option<f64>)> {
        let mut rows = Vec::new();
        for b in bs {
            for r in 0..b.len() {
                let ScalarValue::Int64(cs) = b.columns[1].slice_row_scalar(r) else {
                    panic!("expected count*");
                };
                let ScalarValue::Int64(cn) = b.columns[2].slice_row_scalar(r) else {
                    panic!("expected count(col)");
                };
                let sum = match b.columns[3].slice_row_scalar(r) {
                    ScalarValue::Float64(v) => Some(v),
                    ScalarValue::Null => None,
                    other => panic!("unexpected sum {other:?}"),
                };
                let avg = match b.columns[4].slice_row_scalar(r) {
                    ScalarValue::Float64(v) => Some(v),
                    ScalarValue::Null => None,
                    other => panic!("unexpected avg {other:?}"),
                };
                // Validate Variant key and Min/Max decode cleanly without corruption.
                if let ScalarValue::Variant(ref f) = b.columns[0].slice_row_typed_scalar(r) {
                    let (m, v) = decode_variant_framed(f).expect("valid framed variant");
                    assert!(VariantRef::decode(m, v).is_some());
                }
                rows.push((cs, cn, sum, avg));
            }
        }
        rows.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then(a.1.cmp(&b.1))
                .then_with(|| match (a.2, b.2) {
                    (None, None) => Ordering::Equal,
                    (None, Some(_)) => Ordering::Less,
                    (Some(_), None) => Ordering::Greater,
                    (Some(x), Some(y)) => x.total_cmp(&y),
                })
        });
        rows
    };

    let ref_rows = extract_groups(&ref_out);
    let spill_rows = extract_groups(&spill_out);
    // Must have exactly 4 distinct groups: {1/1.0, string, {"k":2}, null} — never collapsed!
    assert_eq!(ref_rows.len(), 4);
    assert_eq!(
        ref_rows,
        vec![
            (2, 0, None, None),             // NULL group: 2 rows, 0 non-null vals
            (2, 2, Some(2.0), Some(1.0)),   // {"k": 2} group: vals 1 + 1.0 = 2.0
            (2, 2, Some(20.0), Some(10.0)), // 1 / 1.0 unified group: vals 10 + 10 = 20.0
            (2, 2, Some(41.0), Some(20.5)), // string group: vals 20.5 + 20.5 = 41.0
        ]
    );
    assert_eq!(ref_rows, spill_rows);
}

#[test]
fn variant_sum_avg_preserves_i64_precision_minmax_nan_aligns_and_spill_uses_1fd_per_flush() {
    use crate::host::{InlineExecutor, IoError, MemSpillIo, NeverCancel, SpillFile, SpillIo};
    use crate::model::columnar::{
        BufferBacking, BufferBackingList, ColumnVector, ScalarValue, StringView,
        VARIANT_EMPTY_METADATA, VariantColumn, VariantRef, variant_enc,
    };
    use alloc::boxed::Box;
    use alloc::sync::Arc;
    use core::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    // 1. Exact i64 accumulation past 2^53: (1<<55)+1 + -(1<<55) == 1.0 (not 0.0!).
    let big = 1i64 << 55;
    let mut arena = Vec::new();
    let mut views = Vec::new();
    let mut keys = Vec::new();
    for &(k, v) in &[(1i64, big + 1), (1, -big), (2, 10)] {
        keys.push(k);
        let mut raw = Vec::new();
        variant_enc::encode_i64(&mut raw, v);
        if let Some(inl) = StringView::try_new_inline(&raw) {
            views.push(inl);
        } else {
            let off = arena.len() as u32;
            arena.extend_from_slice(&raw);
            views.push(StringView::new_outline(&raw, 0, off));
        }
    }
    // Add NaN to group 2 to verify SQL MIN=10, MAX=NaN alignment with Float64.
    keys.push(2);
    let mut nan_raw = Vec::new();
    variant_enc::encode_f64(&mut nan_raw, f64::NAN);
    views.push(StringView::try_new_inline(&nan_raw).unwrap());

    let var_bufs = if arena.is_empty() {
        BufferBackingList::Empty
    } else {
        BufferBackingList::One(BufferBacking::from_vec(arena))
    };
    let batch = VectorBatch {
        columns: vec![
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(keys)),
            ColumnVector::new(
                LogicalType::Variant,
                ColumnData::Variant(Box::new(VariantColumn::from_parts(
                    VARIANT_EMPTY_METADATA.to_vec(),
                    views,
                    var_bufs,
                ))),
            ),
        ],
        sel: None,
        raw_len: 4,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let schema = [LogicalType::Int64, LogicalType::Variant];
    let spec = AggregateSpec {
        group_by: vec![0],
        aggs: vec![AggOp::Sum(1), AggOp::Avg(1), AggOp::Min(1), AggOp::Max(1)],
        grouping_sets: Vec::new(),
    };
    let budget = BudgetPool::new(usize::MAX, None);
    let (out, _) = aggregate_batches(
        &[batch],
        &schema,
        &spec,
        &budget,
        19,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let ob = &out[0];
    for r in 0..ob.len() {
        let ScalarValue::Int64(k) = ob.columns[0].slice_row_scalar(r) else {
            panic!("expected i64 key");
        };
        if k == 1 {
            assert_eq!(ob.columns[1].slice_row_scalar(r), ScalarValue::Float64(1.0));
            assert_eq!(ob.columns[2].slice_row_scalar(r), ScalarValue::Float64(0.5));
        } else if k == 2 {
            let ColumnData::Variant(min_vc) = &ob.columns[3].data else {
                panic!("expected variant min column");
            };
            assert!(matches!(min_vc.value_ref(r), Some(VariantRef::Int64(10))));
            let ColumnData::Variant(max_vc) = &ob.columns[4].data else {
                panic!("expected variant max column");
            };
            assert!(matches!(
                max_vc.value_ref(r),
                Some(VariantRef::Float64(v)) if v.is_nan()
            ));
        }
    }

    // 2. decimal_to_f64_wide handles |scale| > 308 safely without NaN or premature underflow.
    assert_eq!(state::decimal_to_f64_wide(0, 400), 0.0);
    assert_eq!(state::decimal_to_f64_wide(0, -400), 0.0);
    let tiny = state::decimal_to_f64_wide(1_000_000_000_000_000_000_000_000_000_000i128, 320);
    assert!(tiny > 0.0 && tiny.is_finite());

    // 3. Multiplexed 1-FD-per-flush spill across all 64 HashAgg partitions.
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
    let c_spill = Arc::new(CountingSpillIo {
        inner: MemSpillIo::new(32 << 20),
        created: AtomicUsize::new(0),
    });
    let budget_bytes = if cfg!(miri) { 2 * 1024 } else { 8 * 1024 };
    let tight = BudgetPool::new(budget_bytes, Some(Arc::clone(&c_spill) as _));
    let p_schema = [LogicalType::Int64, LogicalType::Int64];
    let p_spec = AggregateSpec {
        group_by: vec![0],
        aggs: vec![AggOp::Sum(1)],
        grouping_sets: Vec::new(),
    };
    let n_rows = if cfg!(miri) { 128i64 } else { 512i64 };
    let big_batch = VectorBatch {
        columns: vec![
            ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64((0..n_rows).collect()),
            ),
            ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![1; n_rows as usize]),
            ),
        ],
        sel: None,
        raw_len: n_rows as usize,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let mut w = WorkerGroupedState::new(
        &p_spec,
        &p_schema,
        55,
        16,
        tight.register_default_reservation(),
    )
    .unwrap();
    let spilled_bytes = AtomicU64::new(0);
    w.consume_batch(&big_batch, &p_spec, 55, &spilled_bytes)
        .unwrap();
    // Single flush across all 64 partitions must create 1 SpillFile, NOT 64!
    assert_eq!(
        c_spill.created.load(AtomicOrdering::Relaxed),
        1,
        "worker partition flush must multiplex all 64 partitions into 1 SpillFile"
    );
    let out_schema = aggregate_output_schema(&p_schema, &p_spec).unwrap();
    let mut sink = CollectBatchSink::new();
    merge_grouped_workers_into_sink(
        vec![w],
        &p_spec,
        &p_schema,
        &out_schema,
        55,
        &tight,
        &spilled_bytes,
        &InlineExecutor,
        &NeverCancel,
        &mut sink,
    )
    .unwrap();
    assert_eq!(sink.rows() as i64, n_rows);
    assert_eq!(c_spill.spill_bytes(), 0);
    assert_eq!(tight.used(), 0);
}

#[test]
fn hash_agg_multipass_bounded_merge_fanin_parity() {
    use crate::host::MemSpillIo;
    use crate::model::columnar::hash::hash_i64;

    // Create 40 spilled runs (> MAX_AGG_MERGE_FANIN = 32) sharing overlapping keys to verify
    // multi-pass bounded fan-in merge produces exact merged totals with zero leaked RAM/spill.
    let spill = Arc::new(MemSpillIo::new(32 << 20));
    let budget = BudgetPool::new(4 * 1024 * 1024, Some(Arc::clone(&spill) as _));
    let spilled = AtomicU64::new(0);
    let n_runs = if cfg!(miri) { 34usize } else { 40usize };
    let mut runs = Vec::with_capacity(n_runs);
    let spill_io: Arc<dyn SpillIo> = Arc::clone(&spill) as _;
    let mut appender = MultiplexedSpillAppender::new();
    let dec38 = LogicalType::Decimal {
        precision: 38,
        scale: 0,
    };
    for r in 0..n_runs {
        let pb = VectorBatch {
            columns: vec![
                ColumnVector::new(
                    LogicalType::UInt64,
                    ColumnData::FlatU64(vec![hash_i64(1, 7), hash_i64(2, 7)]),
                ),
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1, 2])),
                ColumnVector::new(
                    dec38.clone(),
                    ColumnData::FlatI128(vec![(r as i128) + 1, 10]),
                ),
                ColumnVector::new(LogicalType::UInt64, ColumnData::FlatU64(vec![1, 1])),
            ],
            sel: None,
            raw_len: 2,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        if let Some(seg) =
            write_sorted_partial_run(pb, 1, BATCH_SIZE, &mut appender, &spill_io, &spilled).unwrap()
        {
            runs.push(seg);
        }
    }
    drop(appender);
    let out_schema = [LogicalType::Int64, dec38];
    let mut sink = CollectBatchSink::new();
    let mut seq = 0u64;
    external_sort_merge_runs_into_sink(
        runs,
        &[LogicalType::Int64],
        &[AggOp::Sum(1)],
        &[AggStateKind::SumAvgI128(false, 0)],
        &out_schema,
        &budget,
        &spilled,
        &NeverCancel,
        &mut seq,
        &mut sink,
    )
    .unwrap();
    let mut got = Vec::new();
    for b in sink.batches() {
        for i in 0..b.len() {
            got.push((
                b.columns[0].slice_row_scalar(i),
                b.columns[1].slice_row_scalar(i),
            ));
        }
    }
    got.sort_by_key(|(k, _)| match k {
        ScalarValue::Int64(x) => *x,
        _ => 0,
    });
    let want_sum1 = ((n_runs * (n_runs + 1)) / 2) as i128;
    assert_eq!(
        got,
        vec![
            (ScalarValue::Int64(1), ScalarValue::Int128(want_sum1)),
            (
                ScalarValue::Int64(2),
                ScalarValue::Int128(10 * n_runs as i128)
            ),
        ]
    );
    assert_eq!(budget.used(), 0);
    assert_eq!(spill.spill_bytes(), 0);
}

#[test]
fn scaled_decimal_avg_timestamp64_parallel_hash_and_nested_group_keys() {
    use crate::model::columnar::{ColumnVector, ScalarValue};

    // 1. Ungrouped & grouped AVG on scaled Decimal (both FlatI64 and FlatI128) + FlatI128 MIN/MAX.
    let d18 = LogicalType::Decimal {
        precision: 18,
        scale: 2,
    };
    let d38 = LogicalType::Decimal {
        precision: 38,
        scale: 2,
    };
    let b_dec = VectorBatch {
        columns: vec![
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1, 1, 2, 2])),
            ColumnVector::new(d18.clone(), ColumnData::FlatI128(vec![150, 250, 300, 500])),
            ColumnVector::new(d38.clone(), ColumnData::FlatI128(vec![150, 250, 300, 500])),
        ],
        sel: None,
        raw_len: 4,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let dec_schema = [LogicalType::Int64, d18.clone(), d38.clone()];
    let mut ug = UngroupedState::new(&[AggOp::Avg(1), AggOp::Avg(2)], &dec_schema).unwrap();
    ug.consume_batch(&b_dec).unwrap();
    let ug_out = ug.finish(&[LogicalType::Float64, LogicalType::Float64]);
    assert_eq!(
        ug_out.columns[0].slice_row_scalar(0),
        ScalarValue::Float64(3.0)
    );
    assert_eq!(
        ug_out.columns[1].slice_row_scalar(0),
        ScalarValue::Float64(3.0)
    );

    let g_spec = AggregateSpec {
        group_by: vec![0],
        aggs: vec![AggOp::Avg(1), AggOp::Avg(2), AggOp::Min(1), AggOp::Max(1)],
        grouping_sets: Vec::new(),
    };
    let pool = BudgetPool::new(1 << 20, None);
    let (g_out, _) = aggregate_batches(
        &[b_dec],
        &dec_schema,
        &g_spec,
        &pool,
        0,
        &crate::host::InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let mut rows: Vec<_> = g_out
        .iter()
        .flat_map(|b| {
            (0..b.len()).map(|r| {
                (
                    b.columns[0].slice_row_scalar(r),
                    b.columns[1].slice_row_scalar(r),
                    b.columns[2].slice_row_scalar(r),
                    b.columns[3].slice_row_scalar(r),
                    b.columns[4].slice_row_scalar(r),
                )
            })
        })
        .collect();
    rows.sort_by_key(|(k, ..)| match *k {
        ScalarValue::Int64(x) => x,
        _ => 0,
    });
    assert_eq!(
        rows,
        vec![
            (
                ScalarValue::Int64(1),
                ScalarValue::Float64(2.0),
                ScalarValue::Float64(2.0),
                ScalarValue::Int64(150),
                ScalarValue::Int64(250),
            ),
            (
                ScalarValue::Int64(2),
                ScalarValue::Float64(4.0),
                ScalarValue::Float64(4.0),
                ScalarValue::Int64(300),
                ScalarValue::Int64(500),
            ),
        ]
    );

    // 2. Parallel Timestamp64 group-by across partial-batch radix merge has no split groups.
    #[cfg(feature = "std")]
    {
        use crate::model::columnar::TimeUnit;
        let ts_ty = LogicalType::Timestamp64 {
            unit: TimeUnit::Millisecond,
            tz_id: 0,
        };
        let ts_batches: Vec<_> = (0..4)
            .map(|_| VectorBatch {
                columns: vec![
                    ColumnVector::new(ts_ty.clone(), ColumnData::FlatI64(vec![1000, 2000, 1000])),
                    ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1, 1, 1])),
                ],
                sel: None,
                raw_len: 3,
                batch_seq: 0,
                batch_sub_seq: 0,
                outlier_mask: None,
                outlier_rows: None,
            })
            .collect();
        let exec = crate::host::ThreadPoolExecutor::new(4);
        let ts_src = crate::engine::BatchSliceSource::from_batches(&ts_batches);
        let (ts_out, _) = crate::engine::PipelineGraph::new()
            .with_sink(crate::engine::Sink::HashAggregate(AggregateSpec {
                group_by: vec![0],
                aggs: vec![AggOp::Sum(1)],
                grouping_sets: Vec::new(),
            }))
            .execute(&ts_src, &exec, &NeverCancel, &crate::host::NoopClock)
            .unwrap();
        let total_groups: usize = ts_out.iter().map(VectorBatch::len).sum();
        assert_eq!(total_groups, 2);
    }

    // 3. GROUP BY on Struct and List columns preserves distinct groups.
    let st_ty = LogicalType::Struct(Arc::from(
        vec![(alloc::boxed::Box::from("k"), LogicalType::Int64)].into_boxed_slice(),
    ));
    let ls_ty = LogicalType::List(alloc::boxed::Box::new(LogicalType::Int64));
    let nested_schema = [st_ty.clone(), ls_ty.clone(), LogicalType::Int64];
    let b_nested = VectorBatch {
        columns: vec![
            ColumnVector::new(
                st_ty,
                ColumnData::Struct {
                    fields: vec![(
                        alloc::boxed::Box::from("k"),
                        ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1, 2, 1])),
                    )],
                    len: 3,
                },
            ),
            ColumnVector::new(
                ls_ty,
                ColumnData::List {
                    offsets: vec![0, 1, 2, 3],
                    values: alloc::boxed::Box::new(ColumnVector::new(
                        LogicalType::Int64,
                        ColumnData::FlatI64(vec![10, 20, 10]),
                    )),
                },
            ),
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![5, 7, 3])),
        ],
        sel: None,
        raw_len: 3,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let (n_out, _) = aggregate_batches(
        &[b_nested],
        &nested_schema,
        &AggregateSpec {
            group_by: vec![0, 1],
            aggs: vec![AggOp::Sum(2)],
            grouping_sets: Vec::new(),
        },
        &pool,
        0,
        &crate::host::InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(n_out.iter().map(VectorBatch::len).sum::<usize>(), 2);
    let sums: Vec<i128> = n_out
        .iter()
        .flat_map(|b| {
            (0..b.len()).map(|r| match b.columns[2].slice_row_scalar(r) {
                ScalarValue::Int128(v) => v,
                _ => panic!("expected i128"),
            })
        })
        .collect();
    assert!(sums.contains(&8) && sums.contains(&7));
}
