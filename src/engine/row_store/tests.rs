use super::*;
use crate::engine::BudgetPool;
use crate::host::MemSpillIo;
use crate::model::columnar::{VariantColumn, VariantMetadataBuilder};

#[test]
fn row_block_store_roundtrip_eq_cmp_gather_and_multi_block() {
    let schema = [
        LogicalType::Int64,
        LogicalType::Utf8,
        LogicalType::Variant,
        LogicalType::Bool,
    ];
    let mut mb1 = VariantMetadataBuilder::with_seed(1);
    let k1 = mb1.intern(b"alpha");
    let (meta1, rm1) = mb1.finish();
    let mut mb2 = VariantMetadataBuilder::with_seed(2);
    let k2 = mb2.intern(b"beta");
    let (meta2, rm2) = mb2.finish();

    let make_batch = |meta: Vec<u8>, key_id: u32, base: i64| {
        let (mut str_arena, mut var_arena, mut svs, mut vvs, mut ids, mut bools) = (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        let (mut valid, mut absent) = (ValidityBitmap::all_valid(8), ValidityBitmap::all_null(8));
        for i in 0..8usize {
            ids.push(base + i as i64);
            bools.push((i & 1) as u8);
            if i == 1 {
                valid.set_null(i);
                svs.push(StringView::EMPTY);
            } else if i == 2 {
                valid.set_null(i);
                absent.set_valid(i);
                svs.push(StringView::EMPTY);
            } else {
                let s = alloc::format!("long_string_payload_{}_{}", base, i);
                let off = str_arena.len() as u32;
                str_arena.extend_from_slice(s.as_bytes());
                svs.push(StringView::new_outline(s.as_bytes(), 0, off));
            }
            let (mut raw, mut vval) = (Vec::new(), Vec::new());
            variant_enc::encode_i64(&mut vval, base + i as i64);
            variant_enc::encode_object(&mut raw, &[(key_id, vval.as_slice())]);
            let voff = var_arena.len() as u32;
            var_arena.extend_from_slice(&raw);
            vvs.push(StringView::new_outline(&raw, 0, voff));
        }
        let vc = VariantColumn::from_meta_parts(
            VariantMeta::from_shared(meta),
            vvs,
            BufferBackingList::One(BufferBacking::from_vec(var_arena)),
        );
        VectorBatch {
            columns: vec![
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(ids)),
                ColumnVector::with_validity_and_absent(
                    LogicalType::Utf8,
                    ColumnData::StringView {
                        views: svs,
                        buffers: BufferBackingList::One(BufferBacking::from_vec(str_arena)),
                    },
                    Some(valid),
                    Some(Box::new(absent)),
                ),
                ColumnVector::new(LogicalType::Variant, ColumnData::Variant(Box::new(vc))),
                ColumnVector::new(LogicalType::Bool, ColumnData::FlatBool(bools)),
            ],
            sel: None,
            raw_len: 8,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        }
    };

    let b1 = make_batch(meta1, rm1[k1 as usize], 10);
    let b2 = make_batch(meta2, rm2[k2 as usize], 20);
    let layout = RowLayout::new(&schema);
    let mut store = RowBlockStore::new(layout.clone());
    assert_eq!(store.append_batch(&b1).unwrap(), RowId(0));
    assert_eq!(
        store.append_rows(&b2, &[0, 1, 2, 3, 4, 5, 6, 7]).unwrap(),
        RowId(8)
    );
    assert_eq!(store.len(), 16);

    assert!(store.eq_row_vs_batch(RowId(0), &b1, 0, &[0, 1, 2, 3]));
    assert!(store.eq_row_vs_batch(RowId(1), &b1, 1, &[0, 1, 2, 3]));
    assert!(!store.eq_row_vs_batch(RowId(0), &b2, 0, &[0]));
    assert!(store.eq_row_vs_batch(RowId(8), &b2, 0, &[0, 1, 2, 3]));

    let keys = [SortKey::asc(0)];
    assert_eq!(
        store.cmp_rows(RowId(0), RowId(8), &keys, CmpMode::Sql3vl),
        Ordering::Less
    );
    assert_eq!(
        store.cmp_rows(RowId(8), RowId(0), &keys, CmpMode::Sql3vl),
        Ordering::Greater
    );
    assert_eq!(
        store.cmp_rows(RowId(3), RowId(3), &keys, CmpMode::Sql3vl),
        Ordering::Equal
    );

    let rev = store
        .gather_to_batch(&[RowId(15), RowId(2), RowId(1), RowId(0)], 7, None)
        .unwrap();
    assert_eq!(rev.batch_seq, 7);
    assert_eq!(rev.columns[0].slice_row_scalar(0), ScalarValue::Int64(27));
    assert!(rev.columns[1].is_absent(1));
    assert!(rev.columns[1].is_null(2));
    assert_eq!(rev.columns[0].slice_row_scalar(3), ScalarValue::Int64(10));

    let decoded = store.drain_to_batch(0, None).unwrap();
    assert_eq!(decoded.len(), 16);
    assert!(decoded.columns[1].is_null(1) && !decoded.columns[1].is_absent(1));
    assert!(decoded.columns[1].is_absent(2));
    let ColumnData::Variant(vc) = &decoded.columns[2].data else {
        panic!("expected variant column");
    };
    assert!(matches!(vc.value_ref(0), Some(VariantRef::Object(_))));
    assert!(matches!(vc.value_ref(8), Some(VariantRef::Object(_))));

    // Multi-block boundary crossing (`> slots_per_block` rows).
    let mut multi = RowBlockStore::new(RowLayout::new(&[LogicalType::Int64]));
    let n_rows = multi.layout.slots_per_block() + 17;
    let mut mb = VectorBatch::new_with_schema(&[LogicalType::Int64], n_rows);
    if let ColumnData::FlatI64(v) = &mut mb.columns[0].data {
        v.extend((0..n_rows as i64).map(|i| i * 3));
    }
    mb.raw_len = n_rows;
    multi.append_batch(&mb).unwrap();
    assert!(multi.num_blocks() >= 2 && layout.slots_per_block() >= 1);
    assert!(multi.eq_row_vs_batch(RowId((n_rows - 1) as u32), &mb, n_rows - 1, &[0]));
    let out_m = multi.drain_to_batch(1, None).unwrap();
    assert_eq!(
        out_m.columns[0].slice_row_scalar(n_rows - 1),
        ScalarValue::Int64(((n_rows - 1) * 3) as i64)
    );

    let spill_io: Arc<dyn SpillIo> = Arc::new(MemSpillIo::new(4 << 20));
    let mut appender = MultiplexedSpillAppender::new();
    let s1 = appender.append_batches(&[b1], &spill_io, None).unwrap();
    let s2 = appender.append_batches(&[b2], &spill_io, None).unwrap();
    assert!(Arc::ptr_eq(&s1.file, &s2.file));
    let pool = BudgetPool::new(4 << 20, None);
    let mut res = pool.register_reservation(0);
    let reloaded = reload_segments_tracked(&[s1, s2], None, &mut res).unwrap();
    assert_eq!(reloaded[0].len() + reloaded[1].len(), 16);
    assert!(res.used() > 0);
    drop(res);
    assert_eq!(pool.used(), 0);
}

#[test]
fn row_block_store_flat_i128_decimal_atomic_rollback_dict_null_and_nested() {
    use crate::model::columnar::DictKeys;

    let d4_ty = LogicalType::Decimal {
        precision: 8,
        scale: 2,
    };
    let d8_ty = LogicalType::Decimal {
        precision: 16,
        scale: 2,
    };
    let struct_ty = LogicalType::Struct(alloc::sync::Arc::from(
        vec![(alloc::boxed::Box::from("k"), LogicalType::Int64)].into_boxed_slice(),
    ));
    let list_ty = LogicalType::List(Box::new(LogicalType::Int64));
    let schema = [
        LogicalType::Utf8,
        d4_ty.clone(),
        d8_ty.clone(),
        LogicalType::Int64,
        struct_ty.clone(),
        list_ty.clone(),
    ];
    let mut store = RowBlockStore::new(RowLayout::new(&schema));

    // Inner-dict null and absent with all-valid outer dictionary column.
    let mut inner_valid = ValidityBitmap::all_valid(3);
    inner_valid.set_null(1);
    inner_valid.set_null(2);
    let mut inner_abs = ValidityBitmap::all_null(3);
    inner_abs.set_valid(2);
    let dict_vals = alloc::sync::Arc::new(ColumnVector::with_validity_and_absent(
        LogicalType::Int64,
        ColumnData::FlatI64(vec![77, 0, 0]),
        Some(inner_valid),
        Some(Box::new(inner_abs)),
    ));
    let dict_col = ColumnVector::new(
        LogicalType::Dict {
            key_bits: 16,
            value_type: Box::new(LogicalType::Int64),
        },
        ColumnData::Dictionary {
            keys: DictKeys::U16(vec![0, 1, 2]),
            values: dict_vals,
        },
    );
    let struct_col = ColumnVector::new(
        struct_ty,
        ColumnData::Struct {
            fields: vec![(
                alloc::boxed::Box::from("k"),
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![10, 20, 30])),
            )],
            len: 3,
        },
    );
    let list_col = ColumnVector::new(
        list_ty,
        ColumnData::List {
            offsets: vec![0, 2, 3, 4],
            values: Box::new(ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![1, 2, 3, 4]),
            )),
        },
    );
    let s_buf = b"row0_long_string_payload_aaaa";
    let batch = VectorBatch {
        columns: vec![
            ColumnVector::new(
                LogicalType::Utf8,
                ColumnData::StringView {
                    views: vec![
                        StringView::new_outline(s_buf, 0, 0),
                        StringView::new_inline(b"r1"),
                        StringView::new_inline(b"r2"),
                    ],
                    buffers: BufferBackingList::One(BufferBacking::from_vec(s_buf.to_vec())),
                },
            ),
            ColumnVector::new(
                d4_ty.clone(),
                ColumnData::FlatI128(vec![12_345, i128::from(i32::MAX) + 10, 67_890]),
            ),
            ColumnVector::new(
                d8_ty.clone(),
                ColumnData::FlatI128(vec![987_654_321_000, 1, 2]),
            ),
            dict_col,
            struct_col,
            list_col,
        ],
        sel: None,
        raw_len: 3,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };

    let r0 = store.append_row(&batch, 0).unwrap();
    assert_eq!(store.len(), 1);
    assert!(store.eq_row_vs_batch(r0, &batch, 0, &[0, 1, 2, 3, 4, 5]));
    // Row 1 overflows 4-byte Decimal(8, 2) slot: must return Err(Overflow) without mutating store.
    assert!(matches!(
        store.append_row(&batch, 1),
        Err(EngineError::Overflow)
    ));
    assert_eq!(store.len(), 1);
    // Row 2 succeeds cleanly after failed row 1; inner-dict absent is preserved.
    let r2 = store.append_row(&batch, 2).unwrap();
    assert_eq!(r2, RowId(1));
    assert_eq!(store.len(), 2);

    let out = store.drain_to_batch(0, None).unwrap();
    assert_eq!(out.len(), 2);
    assert_eq!(
        out.columns[1].slice_row_scalar(0),
        ScalarValue::Int32(12_345)
    );
    assert_eq!(
        out.columns[2].slice_row_scalar(0),
        ScalarValue::Int64(987_654_321_000)
    );
    assert_eq!(out.columns[3].slice_row_scalar(0), ScalarValue::Int64(77));
    assert!(out.columns[3].is_absent(1));
    assert_eq!(
        out.columns[4].slice_row_typed_scalar(0),
        ScalarValue::Struct(vec![(alloc::boxed::Box::from("k"), ScalarValue::Int64(10))])
    );
    assert_eq!(
        out.columns[5].slice_row_typed_scalar(0),
        ScalarValue::List(vec![ScalarValue::Int64(1), ScalarValue::Int64(2)])
    );
}
