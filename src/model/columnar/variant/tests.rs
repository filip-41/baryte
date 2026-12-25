use super::super::{
    BufferBacking, BufferBackingList, ColumnData, ColumnVector, DictKeys, LogicalType, ScalarValue,
    StringView, TimeUnit, ValidityBitmap,
};
use super::promote::try_append_same_type;
use super::*;
use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

#[test]
fn variant_hash_commutes_unsorted_objects_and_normalizes_timestamp_units() {
    let seed = 0x1234_5678_9abc_def0u64;

    // Build two unsorted metadata dictionaries with reversed key orders: ["beta", "alpha"] vs ["alpha", "beta"].
    let build_unsorted_meta = |keys: &[&[u8]]| -> Vec<u8> {
        let mut out = Vec::new();
        out.push(0x01); // version=1, sorted=0, offset_size=1
        out.push(keys.len() as u8);
        let mut off = 0u8;
        out.push(off);
        for k in keys {
            off += k.len() as u8;
            out.push(off);
        }
        for k in keys {
            out.extend_from_slice(k);
        }
        out
    };

    let meta_ab = build_unsorted_meta(&[b"alpha", b"beta"]);
    let meta_ba = build_unsorted_meta(&[b"beta", b"alpha"]);

    let mut v1 = Vec::new();
    variant_enc::encode_i64(&mut v1, 10);
    let mut v2 = Vec::new();
    variant_enc::encode_str(&mut v2, b"hello");

    let mut obj_ab = Vec::new();
    variant_enc::encode_object(&mut obj_ab, &[(0, &v1), (1, &v2)]);
    let mut obj_ba = Vec::new();
    variant_enc::encode_object(&mut obj_ba, &[(0, &v2), (1, &v1)]);

    let ref_ab = VariantRef::decode(&meta_ab, &obj_ab).unwrap();
    let ref_ba = VariantRef::decode(&meta_ba, &obj_ba).unwrap();
    assert_eq!(ref_ab.cmp_jq_total(&ref_ba), Ordering::Equal);
    assert_eq!(ref_ab.hash(seed), ref_ba.hash(seed));

    // Cross-unit equal Timestamp64 instants must hash identically.
    let ts_us = VariantRef::Timestamp64 {
        ticks: 1_000,
        unit: TimeUnit::Microsecond,
        tz_id: 0,
    };
    let ts_ns = VariantRef::Timestamp64 {
        ticks: 1_000_000,
        unit: TimeUnit::Nanosecond,
        tz_id: 0,
    };
    let ts_ms = VariantRef::Timestamp64 {
        ticks: 1,
        unit: TimeUnit::Millisecond,
        tz_id: 0,
    };
    assert_eq!(ts_us.cmp_jq_total(&ts_ns), Ordering::Equal);
    assert_eq!(ts_ms.cmp_jq_total(&ts_ns), Ordering::Equal);
    assert_eq!(ts_us.hash(seed), ts_ns.hash(seed));
    assert_eq!(ts_ms.hash(seed), ts_ns.hash(seed));

    // Temporal VariantRef must not compare numerically against Int32 / Int64 scalars.
    assert_eq!(
        VariantRef::Date32(10).cmp_vs_scalar(&ScalarValue::Int32(10)),
        None
    );
    assert_eq!(
        VariantRef::Date32(10).cmp_vs_scalar(&ScalarValue::Int64(10)),
        None
    );
    assert_eq!(ts_ns.cmp_vs_scalar(&ScalarValue::Int64(1_000_000)), None);
    assert_eq!(
        ts_us.cmp_vs_scalar(&ScalarValue::Timestamp64 {
            ticks: 1_000_000,
            tz_id: 0,
            unit: TimeUnit::Nanosecond,
        }),
        Some(Ordering::Equal)
    );
}

#[test]
fn dictionary_variant_promote_framing_timestamp_hash_and_validity_invariants() {
    use crate::model::columnar::hash::{hash_col_row, hash_scalar};
    use crate::model::columnar::{ColumnData, ColumnVector, LogicalType, ValidityBitmap};
    use alloc::sync::Arc;

    // 1. Strict decode_variant_framed rejects unframed bytes.
    assert!(decode_variant_framed(&[0x00]).is_none());
    assert!(decode_variant_framed(&[0xFF, 0xFF, 0xFF, 0x7F]).is_none());

    // 2. encode_timestamp64 checked overflow returns false instead of saturating.
    let mut raw_ts = Vec::new();
    assert!(!variant_enc::encode_timestamp64(
        &mut raw_ts,
        i64::MAX,
        0,
        TimeUnit::Second,
    ));

    // 3. Dictionary validity/absent lifting + Constant Null/Absent predicates never lie.
    let mut inner = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![10, 0, 0]));
    let mut vbm = ValidityBitmap::all_valid(3);
    vbm.set_null(1);
    vbm.set_null(2);
    let mut abm = ValidityBitmap::all_null(3);
    abm.set_valid(2);
    inner.set_validity_and_absent(Some(vbm), Some(Box::new(abm)));
    let dict = ColumnVector::wrap_dictionary_arc(vec![0, 1, 2, 0], Arc::new(inner));
    assert!(!dict.is_fast_all_valid());
    assert!(dict.is_valid(0));
    assert!(dict.is_null(1) && !dict.is_absent(1));
    assert!(dict.is_absent(2) && !dict.is_null(2));
    assert!(dict.is_valid(3));

    let c_null = ColumnVector::new(
        LogicalType::Null,
        ColumnData::Constant {
            value: ScalarValue::Null,
            len: 2,
        },
    );
    assert!(!c_null.is_fast_all_valid());
    assert!(c_null.is_null(0) && !c_null.is_valid(0));
    let c_abs = ColumnVector::new(
        LogicalType::Null,
        ColumnData::Constant {
            value: ScalarValue::Absent,
            len: 2,
        },
    );
    assert!(!c_abs.is_fast_all_valid());
    assert!(c_abs.is_absent(0) && !c_abs.is_null(0));

    // 4. hash_col_row and hash_scalar normalize Timestamp64 across units to match VariantRef::hash.
    let seed = 0xCAFE_BABEu64;
    let col_s = ColumnVector::new(
        LogicalType::Timestamp64 {
            unit: TimeUnit::Second,
            tz_id: 0,
        },
        ColumnData::FlatI64(vec![1]),
    );
    let col_ns = ColumnVector::new(
        LogicalType::Timestamp64 {
            unit: TimeUnit::Nanosecond,
            tz_id: 0,
        },
        ColumnData::FlatI64(vec![1_000_000_000]),
    );
    let h_s = hash_col_row(&col_s, 0, seed);
    let h_ns = hash_col_row(&col_ns, 0, seed);
    let h_var = VariantRef::Timestamp64 {
        ticks: 1_000,
        unit: TimeUnit::Millisecond,
        tz_id: 0,
    }
    .hash(seed);
    assert_eq!(h_s, h_ns);
    assert_eq!(h_s, h_var);
    assert_eq!(
        hash_scalar(
            &ScalarValue::Timestamp64 {
                ticks: 1,
                tz_id: 0,
                unit: TimeUnit::Second,
            },
            seed,
        ),
        h_ns
    );

    // 5. merge_and_promote_into with Dictionary<Variant> transitions metadata cleanly.
    let make_dict_var = |key: &[u8], val: i64| -> ColumnVector<'static> {
        let mut mb = VariantMetadataBuilder::with_seed(11);
        let kid = mb.intern(key);
        let (meta, rm) = mb.finish();
        let mut iv = Vec::new();
        variant_enc::encode_i64(&mut iv, val);
        let mut obj = Vec::new();
        variant_enc::encode_object(&mut obj, &[(rm[kid as usize], &iv)]);
        let mut bufs = BufferBackingList::Empty;
        let sv = StringView::try_new_inline(&obj).unwrap_or_else(|| {
            let idx = bufs.push(BufferBacking::from_vec(obj.clone()));
            StringView::new_outline(&obj, idx, 0)
        });
        let inner_v = ColumnVector::new(
            LogicalType::Variant,
            ColumnData::Variant(Box::new(VariantColumn::from_parts(meta, vec![sv], bufs))),
        );
        ColumnVector::wrap_dictionary_arc(vec![0, 0], Arc::new(inner_v))
    };
    let dst_col = make_dict_var(b"first_key", 11);
    let src_col = make_dict_var(b"second_key", 22);
    let merged_dict = merge_and_promote(&dst_col, &src_col, NumericDriftMode::Sql3vl);
    let ColumnData::Dictionary { keys, values } = &merged_dict.data else {
        panic!("expected Dictionary<Variant>");
    };
    let ColumnData::Variant(vc) = &values.data else {
        panic!("expected inner Variant column");
    };
    assert!(!vc.metadata.is_shared());
    let VariantRef::Object(o0) = vc.value_ref(keys.get(0)).unwrap() else {
        panic!("expected Object at row 0");
    };
    let VariantRef::Object(o2) = vc.value_ref(keys.get(2)).unwrap() else {
        panic!("expected Object at row 2");
    };
    assert!(matches!(
        o0.get(b"first_key"),
        Some(VariantRef::Int8(11) | VariantRef::Int64(11))
    ));
    assert!(matches!(
        o2.get(b"second_key"),
        Some(VariantRef::Int8(22) | VariantRef::Int64(22))
    ));

    let int_col = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![77]));
    let promoted = merge_and_promote(&dst_col, &int_col, NumericDriftMode::Sql3vl);
    let ColumnData::Variant(vc2) = &promoted.data else {
        panic!("expected promoted flat Variant column");
    };
    let VariantRef::Object(p0) = vc2.value_ref(0).unwrap() else {
        panic!("expected Object at row 0");
    };
    assert!(matches!(
        p0.get(b"first_key"),
        Some(VariantRef::Int8(11) | VariantRef::Int64(11))
    ));
    assert!(matches!(
        vc2.value_ref(2),
        Some(VariantRef::Int8(77) | VariantRef::Int64(77))
    ));
}

#[test]
fn try_append_same_type_is_atomic_on_struct_and_list_failure() {
    let make_dict_col = |vals: Vec<i64>, keys: Vec<u16>| {
        let inner = Arc::new(ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(vals),
        ));
        ColumnVector::new(
            LogicalType::Dict {
                key_bits: 16,
                value_type: Box::new(LogicalType::Int64),
            },
            ColumnData::Dictionary {
                keys: DictKeys::U16(keys),
                values: inner,
            },
        )
    };
    let struct_ty = LogicalType::Struct(Arc::from([
        (Box::from("a"), LogicalType::Int64),
        (
            Box::from("b"),
            LogicalType::Dict {
                key_bits: 16,
                value_type: Box::new(LogicalType::Int64),
            },
        ),
    ]));
    let make_struct = |a: Vec<i64>, b_vals: Vec<i64>, b_keys: Vec<u16>| {
        let len = a.len();
        ColumnVector::new(
            struct_ty.clone(),
            ColumnData::Struct {
                fields: vec![
                    (
                        Box::from("a"),
                        ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(a)),
                    ),
                    (Box::from("b"), make_dict_col(b_vals, b_keys)),
                ],
                len,
            },
        )
    };
    let mut dst = make_struct(vec![1, 2], vec![10], vec![0, 0]);
    let src = make_struct(vec![3], vec![20], vec![0]);
    // Distinct dictionary Arcs force failure on field 1; field 0 must stay untouched.
    assert!(!try_append_same_type(&mut dst, &src));
    assert_eq!(dst.len(), 2);
    let ColumnData::Struct { fields, .. } = &dst.data else {
        panic!("expected Struct");
    };
    assert_eq!(fields[0].1.len(), 2);
    assert_eq!(fields[1].1.len(), 2);

    // Same atomicity for List<Struct>.
    let list_ty = LogicalType::List(Box::new(struct_ty));
    let mut ldst = ColumnVector::new(
        list_ty.clone(),
        ColumnData::List {
            offsets: vec![0, 2],
            values: Box::new(dst.clone()),
        },
    );
    let lsrc = ColumnVector::new(
        list_ty,
        ColumnData::List {
            offsets: vec![0, 1],
            values: Box::new(src),
        },
    );
    assert!(!try_append_same_type(&mut ldst, &lsrc));
    assert_eq!(ldst.len(), 1);
    let ColumnData::List { offsets, values } = &ldst.data else {
        panic!("expected List");
    };
    assert_eq!(offsets, &[0, 2]);
    let ColumnData::Struct { fields, .. } = &values.data else {
        panic!("expected inner Struct");
    };
    assert_eq!(fields[0].1.len(), 2);
}

#[test]
fn null_merge_and_variant_promotion_preserve_struct_list_and_nested_variant_meta() {
    use crate::model::columnar::hash::{hash_col_row, hash_scalar};

    let make_var_obj = |key: &[u8], val: i64| -> Vec<u8> {
        let mut mb = VariantMetadataBuilder::with_seed(5);
        let kid = mb.intern(key);
        let (meta, rm) = mb.finish();
        let mut iv = Vec::new();
        variant_enc::encode_i64(&mut iv, val);
        let mut obj = Vec::new();
        variant_enc::encode_object(&mut obj, &[(rm[kid as usize], &iv)]);
        let mut framed = Vec::with_capacity(4 + meta.len() + obj.len());
        framed.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        framed.extend_from_slice(&meta);
        framed.extend_from_slice(&obj);
        framed
    };

    let struct_ty = LogicalType::Struct(Arc::from([
        (Box::from("x"), LogicalType::Int64),
        (Box::from("y"), LogicalType::Utf8),
    ]));
    let s_col = ColumnVector::new(
        struct_ty.clone(),
        ColumnData::Struct {
            fields: vec![
                (
                    Box::from("x"),
                    ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![10, 20])),
                ),
                (
                    Box::from("y"),
                    ColumnVector::new(
                        LogicalType::Utf8,
                        ColumnData::StringView {
                            views: vec![
                                StringView::new_inline(b"hi"),
                                StringView::new_inline(b"yo"),
                            ],
                            buffers: BufferBackingList::Empty,
                        },
                    ),
                ),
            ],
            len: 2,
        },
    );
    let null_col = ColumnVector::new(
        LogicalType::Null,
        ColumnData::Constant {
            value: ScalarValue::Null,
            len: 2,
        },
    );

    // Null + Struct and Struct + Null both preserve typed Struct columns.
    let ns = merge_and_promote(&null_col, &s_col, NumericDriftMode::Sql3vl);
    assert_eq!(ns.logical_type, struct_ty);
    assert!(ns.is_null(0) && ns.is_null(1) && ns.is_valid(2) && ns.is_valid(3));
    assert_eq!(
        ns.slice_row_typed_scalar(2),
        s_col.slice_row_typed_scalar(0)
    );
    let sn = merge_and_promote(&s_col, &null_col, NumericDriftMode::Sql3vl);
    assert_eq!(sn.logical_type, struct_ty);
    assert!(sn.is_valid(0) && sn.is_valid(1) && sn.is_null(2) && sn.is_null(3));
    assert_eq!(
        sn.slice_row_typed_scalar(1),
        s_col.slice_row_typed_scalar(1)
    );

    // Null + List and List + Null preserve typed List columns.
    let l_col = ColumnVector::new(
        LogicalType::List(Box::new(LogicalType::Int64)),
        ColumnData::List {
            offsets: vec![0, 2, 3],
            values: Box::new(ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![1, 2, 3]),
            )),
        },
    );
    let nl = merge_and_promote(&null_col, &l_col, NumericDriftMode::Sql3vl);
    assert_eq!(nl.logical_type, l_col.logical_type);
    assert!(nl.is_null(0) && nl.is_null(1));
    assert_eq!(
        nl.slice_row_typed_scalar(2),
        ScalarValue::List(vec![ScalarValue::Int64(1), ScalarValue::Int64(2)])
    );
    let ln = merge_and_promote(&l_col, &null_col, NumericDriftMode::Sql3vl);
    assert_eq!(ln.logical_type, l_col.logical_type);
    assert_eq!(
        ln.slice_row_typed_scalar(1),
        ScalarValue::List(vec![ScalarValue::Int64(3)])
    );
    assert!(ln.is_null(2) && ln.is_null(3));

    // Struct promoted to Variant encodes objects with full metadata and matches hash_col_row.
    let int_col = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![99]));
    let promoted_s = merge_and_promote(&s_col, &int_col, NumericDriftMode::Sql3vl);
    let ColumnData::Variant(vc_s) = &promoted_s.data else {
        panic!("expected Variant");
    };
    let VariantRef::Object(o0) = vc_s.value_ref(0).unwrap() else {
        panic!("expected Object at row 0");
    };
    assert!(matches!(o0.get(b"x"), Some(VariantRef::Int64(10))));
    assert!(matches!(o0.get(b"y"), Some(VariantRef::Str(b"hi"))));

    // Hash parity across typed Struct/List, ScalarValue::Struct/List, and promoted Variant.
    let seed = 0x517c_c1b7_2722_0a95u64;
    assert_eq!(
        hash_col_row(&s_col, 0, seed),
        hash_col_row(&promoted_s, 0, seed)
    );
    assert_eq!(
        hash_col_row(&s_col, 0, seed),
        hash_scalar(&s_col.slice_row_typed_scalar(0), seed)
    );
    // Reversed field order in Struct must hash identically to Variant Object.
    let s_rev = ScalarValue::Struct(vec![
        (Box::from("y"), ScalarValue::Utf8(String::from("hi"))),
        (Box::from("x"), ScalarValue::Int64(10)),
    ]);
    assert_eq!(
        hash_scalar(&s_rev, seed),
        hash_col_row(&promoted_s, 0, seed)
    );

    // Nested List<Struct> hash parity with promoted Variant.
    let ls_col = ColumnVector::new(
        LogicalType::List(Box::new(struct_ty)),
        ColumnData::List {
            offsets: vec![0, 2],
            values: Box::new(s_col),
        },
    );
    let promoted_ls = merge_and_promote(&ls_col, &int_col, NumericDriftMode::Sql3vl);
    assert_eq!(
        hash_col_row(&ls_col, 0, seed),
        hash_col_row(&promoted_ls, 0, seed)
    );
    assert_eq!(
        hash_col_row(&ls_col, 0, seed),
        hash_scalar(&ls_col.slice_row_typed_scalar(0), seed)
    );

    // List<Variant> and Constant(List<Variant>) preserve nested object metadata.
    let framed_a = make_var_obj(b"alpha", 1);
    let framed_b = make_var_obj(b"beta", 2);
    let (ma, ra) = decode_variant_framed(&framed_a).unwrap();
    let (mb, rb) = decode_variant_framed(&framed_b).unwrap();
    let mut inner_vc = VariantColumn::with_capacity(2);
    inner_vc.metadata.push_row_meta(0, ma);
    let mut b0 = BufferBackingList::Empty;
    let sv_a = StringView::try_new_inline(ra).unwrap_or_else(|| {
        let i = b0.push(BufferBacking::from_vec(ra.to_vec()));
        StringView::new_outline(ra, i, 0)
    });
    inner_vc.values.push(sv_a);
    inner_vc.metadata.push_row_meta(1, mb);
    let sv_b = StringView::try_new_inline(rb).unwrap_or_else(|| {
        let i = b0.push(BufferBacking::from_vec(rb.to_vec()));
        StringView::new_outline(rb, i, 0)
    });
    inner_vc.values.push(sv_b);
    inner_vc.buffers = b0;
    let list_var = ColumnVector::new(
        LogicalType::List(Box::new(LogicalType::Variant)),
        ColumnData::List {
            offsets: vec![0, 2],
            values: Box::new(ColumnVector::new(
                LogicalType::Variant,
                ColumnData::Variant(Box::new(inner_vc)),
            )),
        },
    );
    let prom_lv = merge_and_promote(&list_var, &int_col, NumericDriftMode::Sql3vl);
    let ColumnData::Variant(vc_lv) = &prom_lv.data else {
        panic!("expected Variant");
    };
    let VariantRef::Array(arr) = vc_lv.value_ref(0).unwrap() else {
        panic!("expected Array");
    };
    let VariantRef::Object(e0) = arr.get(0).unwrap() else {
        panic!("expected Object 0");
    };
    let VariantRef::Object(e1) = arr.get(1).unwrap() else {
        panic!("expected Object 1");
    };
    assert!(matches!(e0.get(b"alpha"), Some(VariantRef::Int64(1))));
    assert!(matches!(e1.get(b"beta"), Some(VariantRef::Int64(2))));

    let const_lv = ColumnVector::new(
        LogicalType::List(Box::new(LogicalType::Variant)),
        ColumnData::Constant {
            value: ScalarValue::List(vec![
                ScalarValue::Variant(framed_a),
                ScalarValue::Variant(framed_b),
            ]),
            len: 2,
        },
    );
    let prom_clv = merge_and_promote(&const_lv, &int_col, NumericDriftMode::Sql3vl);
    let ColumnData::Variant(vc_clv) = &prom_clv.data else {
        panic!("expected Variant");
    };
    let VariantRef::Array(carr) = vc_clv.value_ref(1).unwrap() else {
        panic!("expected Array");
    };
    let VariantRef::Object(ce1) = carr.get(1).unwrap() else {
        panic!("expected Object");
    };
    assert!(matches!(ce1.get(b"beta"), Some(VariantRef::Int64(2))));
}

#[test]
fn dict_outer_null_stays_null_and_empty_dict_null_merge_is_safe() {
    // Inner dict entry 0 is Absent; outer row 0 is explicit Null with dummy key 0.
    let mut inner = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![0, 42]));
    inner.set_absent(0);
    let dict = ColumnVector::with_validity_and_absent(
        LogicalType::Dict {
            key_bits: 16,
            value_type: Box::new(LogicalType::Int64),
        },
        ColumnData::Dictionary {
            keys: DictKeys::U16(vec![0, 0, 1]),
            values: Arc::new(inner),
        },
        Some({
            let mut bm = ValidityBitmap::all_valid(3);
            bm.set_null(0);
            bm
        }),
        None,
    );
    assert!(dict.is_null(0) && !dict.is_absent(0));
    assert!(dict.is_absent(1) && !dict.is_null(1));
    assert!(dict.is_valid(2));

    // Merging non-empty Null batch with 0-row empty Dictionary must not emit OOB key 0.
    let empty_dict = ColumnVector::new(
        LogicalType::Dict {
            key_bits: 16,
            value_type: Box::new(LogicalType::Int64),
        },
        ColumnData::Dictionary {
            keys: DictKeys::U16(Vec::new()),
            values: Arc::new(ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(Vec::new()),
            )),
        },
    );
    let nulls = ColumnVector::new(
        LogicalType::Null,
        ColumnData::Constant {
            value: ScalarValue::Null,
            len: 2,
        },
    );
    let merged = merge_and_promote(&nulls, &empty_dict, NumericDriftMode::Sql3vl);
    assert_eq!(merged.len(), 2);
    assert!(merged.is_null(0) && merged.is_null(1));
    assert_eq!(merged.slice_row_typed_scalar(0), ScalarValue::Null);
}

#[test]
fn subtree_encoder_wide_dedup_and_dead_subtree_skip() {
    let mut enc = VariantSubtreeEncoder::with_seed(99);
    for keep_first in [false, true] {
        enc.reset(keep_first);
        assert!(enc.open_container(true));
        for i in 0..32u32 {
            let k = alloc::format!("k{i:02}");
            enc.push_key(k.as_bytes());
            if i == 5 {
                // Large nested array overwritten (or retained) by duplicate "k05".
                assert!(enc.open_container(false));
                for j in 0..20i64 {
                    enc.push_i64(j);
                }
                assert!(!enc.close_container());
            } else {
                enc.push_i64(i64::from(i));
            }
        }
        enc.push_key(b"k05");
        enc.push_i64(777);
        assert!(enc.close_container());

        let (mut meta, mut val) = (Vec::new(), Vec::new());
        assert!(enc.finish_into(&mut meta, &mut val));
        let VariantRef::Object(obj) = VariantRef::decode(&meta, &val).unwrap() else {
            panic!("expected Object");
        };
        assert_eq!(obj.len(), 32);
        if keep_first {
            assert!(matches!(obj.get(b"k05"), Some(VariantRef::Array(a)) if a.len() == 20));
        } else {
            assert!(matches!(obj.get(b"k05"), Some(VariantRef::Int16(777))));
            // Dead 20-element array must not be serialized into val_slab.
            assert!(enc.val_slab.len() <= val.len() + 4);
        }
    }
}
