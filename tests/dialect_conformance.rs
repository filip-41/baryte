//! Conformance test suite driving `stury` engine, VM, columnar, and streaming projection paths:
//! - Pure Arrow `ColumnVector` (`validity` + optional 8 B `absent`) and transient `ErrorPolicy`
//!   (`FailFast` vs `Capture`/`TryCatch`) across `Sql3vl`, `Jq2vl`, and `Sq`
//! - Parquet VARIANT v1 `VariantColumn` encoding, zero-alloc `VariantRef` predicate/sort/hash
//!   parity, `compact_by_sel` + `compact_dead_buffers`, and cross-batch schema-drift promotion
//! - `Arc<ColumnVector>` `Dictionary` sharing & key composition (preventing `Dict<Dict<T>>`),
//!   engine-private 16 B `ValueHandle`, unified `BufferBacking` `VmStore`, lazy hash-indexed
//!   `ArenaObject` (`> 16` keys), lossless VM -> VARIANT v1 output, and `consts` detach
//! - Layer-3 `ColumnarProjectSink` (`Duplicates::First`/`Last`, sparse `outlier_rows`, `> i64::MAX`
//!   and `1e500` outlier flagging, hash-indexed wide `> 8` trie edges, `pending_decode` overwrite)
//! - On-demand `NdjsonSource` / `NdjsonReadAtSource` (`Framing::Concatenated` rejection, BOM,
//!   RFC 7464, tight budget, linear tail reads, pipeline parity)
//! - Generic arena-indexed `PlanGraph<PlanOp>` DAG

#![cfg(all(feature = "std", feature = "fmt-json", feature = "engine-vec"))]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use stury::engine::vm::{
    ArenaSlotKind, BigIntVal, ForkFrame, ValueHandle, ValueTag, VectorVmOperator, VmStore,
};
use stury::engine::{
    BatchSliceSource, BudgetPool, CoalesceBatches, EngineError, EvalErrorCode, NdjsonMorselSource,
    NdjsonReadAtMorselSource, PipelineGraph, PushOperator, Sink, StageCancel, TopKCollector,
    VmPushOp, aggregate_batches, apply_filter, apply_filter_arena, apply_project,
    apply_project_arena, eval_expr, eval_expr_arena, eval_expr_capturing, project_schema_arena,
    sort_batches,
};
use stury::formats::json::{
    Framing, NdjsonReadAtSource, NdjsonScanOptions, NdjsonSource, ParseOptions,
    build as json_build, parse,
};
use stury::host::{InlineExecutor, IoError, NeverCancel, NoopClock, OwnedReadAt, ReadAt};
use stury::ir::{
    ACC_STEP_BACKTRACK, AggOp, AggregateSpec, BinaryOp, BuiltinId, CmpMode, ColId, DialectConfig,
    EvalDialect, Expr, ExprArena, Instr, JqProgram, LogicMode, LogicPlanes, Op, PlanArena, PlanOp,
    ScanSourceId, SortKey, UnaryOp, extract_scan_predicates_for, on_backtrack,
};
use stury::model::SourceErrorKind;
use stury::model::columnar::hash::{hash_col_row, hash_scalar};
use stury::model::columnar::{
    BATCH_SIZE, BudgetAccount, BufferBacking, BufferBackingList, CmpOp, ColSpec, ColumnData,
    ColumnVector, ColumnarProjectSink, ColumnarProjectState, DictKeys, Duplicates, LogicalType,
    NumericDriftMode, OutlierRows, PredicateOp, ProjectionPlan, ScalarValue, StringView, TimeUnit,
    VARIANT_EMPTY_METADATA, ValidityBitmap, VariantColumn, VariantMetadataBuilder, VariantRef,
    VectorBatch, eval_column_predicate, hash_numeric_decimal128, hash_numeric_f64,
    hash_numeric_i64, merge_and_promote, mersenne_residue_decimal128, mersenne_residue_f64,
    mersenne_residue_i64, variant_enc,
};

fn one_row_batch(cols: Vec<ColumnVector<'static>>) -> VectorBatch<'static> {
    VectorBatch {
        columns: cols,
        sel: None,
        raw_len: 1,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    }
}

fn col_i64_valid(v: i64) -> ColumnVector<'static> {
    ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![v]))
}

fn col_i64_null() -> ColumnVector<'static> {
    let mut c = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![0]));
    c.set_null(0);
    c
}

fn col_i64_absent() -> ColumnVector<'static> {
    let mut c = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![0]));
    c.set_absent(0);
    c
}

fn col_bool_null() -> ColumnVector<'static> {
    let mut c = ColumnVector::new(LogicalType::Bool, ColumnData::FlatBool(vec![0]));
    c.set_null(0);
    c
}

fn col_f64(v: f64) -> ColumnVector<'static> {
    ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(vec![v]))
}

// ============================================================================
// 1. Pure Arrow ColumnVector, FailFast ErrorPolicy & TryCatch Dialect Matrix
// ============================================================================

#[test]
fn three_dialect_matrix_fail_fast_and_try_catch_semantics() {
    // Column 0: [Absent, Null, Valid(10), Valid(20)]
    // Column 1: [Null,   Null, Valid(0),  Valid(5)]
    let mut c0 = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![0, 0, 10, 20]));
    c0.set_absent(0);
    c0.set_null(1);
    assert!(c0.has_absent());
    assert!(c0.is_absent(0) && !c0.is_null(0) && !c0.is_valid(0));
    assert!(!c0.is_absent(1) && c0.is_null(1) && !c0.is_valid(1));
    assert!(c0.is_valid(2) && !c0.is_null(2) && !c0.is_absent(2));

    let mut c1 = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![0, 0, 0, 5]));
    c1.set_null(0);
    c1.set_null(1);
    assert!(!c1.has_absent());

    let batch = VectorBatch {
        columns: vec![c0.clone(), c1.clone()],
        sel: None,
        raw_len: 4,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };

    // 1. `present(null) == true`, `present(absent) == false`, `IS NULL`, `IS NOT NULL`
    let pres = eval_expr(
        &batch,
        &Expr::unary(UnaryOp::IsPresent, Expr::col(0)),
        EvalDialect::Sq,
    )
    .unwrap();
    assert_eq!(pres.slice_row_scalar(0), ScalarValue::Bool(false)); // present(absent) == false
    assert_eq!(pres.slice_row_scalar(1), ScalarValue::Bool(true)); // present(null) == true
    assert_eq!(pres.slice_row_scalar(2), ScalarValue::Bool(true));

    for (dialect, expect_is_null_row0) in [
        (EvalDialect::Sql3vl, true),
        (EvalDialect::Jq2vl, true),
        (EvalDialect::Sq, false),
    ] {
        let is_n = eval_expr(&batch, &Expr::unary(UnaryOp::IsNull, Expr::col(0)), dialect).unwrap();
        assert_eq!(
            is_n.slice_row_scalar(0),
            ScalarValue::Bool(expect_is_null_row0),
            "IS NULL on absent for {dialect:?}"
        );
        assert_eq!(is_n.slice_row_scalar(1), ScalarValue::Bool(true));
        assert_eq!(is_n.slice_row_scalar(2), ScalarValue::Bool(false));

        let is_nn = eval_expr(
            &batch,
            &Expr::unary(UnaryOp::IsNotNull, Expr::col(0)),
            dialect,
        )
        .unwrap();
        assert_eq!(
            is_nn.slice_row_scalar(0),
            ScalarValue::Bool(false),
            "IS NOT NULL must never match absent for {dialect:?}"
        );
        assert_eq!(is_nn.slice_row_scalar(1), ScalarValue::Bool(false));
        assert_eq!(is_nn.slice_row_scalar(2), ScalarValue::Bool(true));
    }

    // 2. FailFast: `WHERE 1/0 = 1` MUST fail immediately (never silently drop rows!).
    let mut b_div = batch.clone();
    let div_eq_one = Expr::binary(
        BinaryOp::Eq,
        Expr::binary(BinaryOp::Div, Expr::col(0), Expr::col(1)),
        Expr::lit(ScalarValue::Int64(1)),
    );
    let mut scratch = Vec::new();
    assert_eq!(
        apply_filter(&mut b_div, &div_eq_one, EvalDialect::Sql3vl, &mut scratch).unwrap_err(),
        EngineError::DivisionByZero
    );
    assert_eq!(
        eval_expr(&batch, &div_eq_one, EvalDialect::Jq2vl).unwrap_err(),
        EngineError::DivisionByZero
    );

    // 3. FailFast: `Sq` strict `absent` arithmetic/ordering & non-bool filter predicate MUST fail!
    let add_01 = Expr::binary(BinaryOp::Add, Expr::col(0), Expr::col(1));
    let lt_01 = Expr::binary(BinaryOp::Lt, Expr::col(0), Expr::col(1));
    assert!(matches!(
        eval_expr(&batch, &add_01, EvalDialect::Sq),
        Err(EngineError::TypeMismatch(_))
    ));
    assert!(matches!(
        eval_expr(&batch, &lt_01, EvalDialect::Sq),
        Err(EngineError::TypeMismatch(_))
    ));
    let mut b_sq_ord = batch.clone();
    assert!(matches!(
        apply_filter(
            &mut b_sq_ord,
            &Expr::binary(BinaryOp::Gt, Expr::col(0), Expr::lit(ScalarValue::Int64(5))),
            EvalDialect::Sq,
            &mut scratch,
        ),
        Err(EngineError::TypeMismatch(_))
    ));
    let mut b_nonbool = one_row_batch(vec![col_i64_valid(0)]);
    assert!(matches!(
        apply_filter(
            &mut b_nonbool,
            &Expr::lit(ScalarValue::Int64(0)),
            EvalDialect::Sq,
            &mut scratch
        ),
        Err(EngineError::TypeMismatch(_))
    ));
    assert!(matches!(
        apply_filter(&mut b_nonbool, &Expr::col(0), EvalDialect::Sq, &mut scratch),
        Err(EngineError::TypeMismatch(_))
    ));

    // 4. FailFast integer overflow (`i64::MAX + 1`, `-i64::MIN`).
    let ovf_batch = one_row_batch(vec![col_i64_valid(i64::MAX), col_i64_valid(i64::MIN)]);
    assert_eq!(
        eval_expr(
            &ovf_batch,
            &Expr::binary(
                BinaryOp::Add,
                Expr::col(0),
                Expr::lit(ScalarValue::Int64(1))
            ),
            EvalDialect::Sql3vl
        )
        .unwrap_err(),
        EngineError::Overflow
    );
    assert_eq!(
        eval_expr(
            &ovf_batch,
            &Expr::unary(UnaryOp::Neg, Expr::col(1)),
            EvalDialect::Sq
        )
        .unwrap_err(),
        EngineError::Overflow
    );

    // 5. `eval_expr_capturing` captures per-row errors into transient `ErrorMask`!
    let div_01 = Expr::binary(BinaryOp::Div, Expr::col(0), Expr::col(1));
    let (cap_div, div_mask) = eval_expr_capturing(&batch, &div_01, EvalDialect::Sql3vl).unwrap();
    assert!(div_mask.is_error(2));
    assert_eq!(div_mask.code_at(2), Some(EvalErrorCode::DivisionByZero));
    assert!(!div_mask.is_error(3));
    assert_eq!(cap_div.slice_row_scalar(3), ScalarValue::Int64(4));

    let (_, sq_abs_mask) = eval_expr_capturing(&batch, &add_01, EvalDialect::Sq).unwrap();
    assert_eq!(
        sq_abs_mask.code_at(0),
        Some(EvalErrorCode::AbsentInStrictOp)
    );
    assert!(!sq_abs_mask.is_error(1));

    // 6. `Expr::TryCatch` resolves errored rows cleanly without leaking errors onto ColumnVector!
    let try_div = Expr::try_catch(div_01.clone(), Expr::lit(ScalarValue::Int64(-1)));
    let resolved = eval_expr(&batch, &try_div, EvalDialect::Sql3vl).unwrap();
    assert!(resolved.is_null(0));
    assert!(resolved.is_null(1));
    assert_eq!(resolved.slice_row_scalar(2), ScalarValue::Int64(-1));
    assert_eq!(resolved.slice_row_scalar(3), ScalarValue::Int64(4));

    // Fallback error on non-errored row does NOT fire!
    let try_safe_fb = Expr::try_catch(
        Expr::binary(
            BinaryOp::Div,
            Expr::col(0),
            Expr::lit(ScalarValue::Int64(2)),
        ),
        Expr::binary(
            BinaryOp::Div,
            Expr::lit(ScalarValue::Int64(1)),
            Expr::lit(ScalarValue::Int64(0)),
        ),
    );
    let ok_fb = eval_expr(&batch, &try_safe_fb, EvalDialect::Sql3vl).unwrap();
    assert_eq!(ok_fb.slice_row_scalar(2), ScalarValue::Int64(5));
    assert_eq!(ok_fb.slice_row_scalar(3), ScalarValue::Int64(10));

    // TryCatch with mixed fallback type produces clean Parquet VARIANT v1 column!
    let try_mixed = Expr::try_catch(
        div_01,
        Expr::lit(ScalarValue::Utf8(String::from("div_zero_fallback"))),
    );
    let mixed_col = eval_expr(&batch, &try_mixed, EvalDialect::Sql3vl).unwrap();
    assert_eq!(
        mixed_col.slice_row_scalar(2),
        ScalarValue::Utf8(String::from("div_zero_fallback"))
    );
    assert_eq!(mixed_col.slice_row_scalar(3), ScalarValue::Int64(4));

    // 7. Dialect null/absent comparisons & short-circuit logic.
    let eq_01 = Expr::binary(BinaryOp::Eq, Expr::col(0), Expr::col(1));
    let ne_01 = Expr::binary(BinaryOp::Ne, Expr::col(0), Expr::col(1));
    let sql_eq = eval_expr(&batch, &eq_01, EvalDialect::Sql3vl).unwrap();
    assert!(sql_eq.is_null(0) && sql_eq.is_null(1));
    let jq_eq = eval_expr(&batch, &eq_01, EvalDialect::Jq2vl).unwrap();
    assert_eq!(jq_eq.slice_row_scalar(0), ScalarValue::Bool(true)); // absent == null in jq
    assert_eq!(jq_eq.slice_row_scalar(1), ScalarValue::Bool(true));
    let sq_eq = eval_expr(&batch, &eq_01, EvalDialect::Sq).unwrap();
    assert_eq!(sq_eq.slice_row_scalar(0), ScalarValue::Bool(false)); // absent != null in sq
    assert_eq!(sq_eq.slice_row_scalar(1), ScalarValue::Bool(true));
    let sq_ne = eval_expr(&batch, &ne_01, EvalDialect::Sq).unwrap();
    assert_eq!(sq_ne.slice_row_scalar(0), ScalarValue::Bool(true));

    // Jq2vl short-circuit: `false AND (1/0 = 1)` does NOT error!
    let sc_expr = Expr::binary(
        BinaryOp::And,
        Expr::lit(ScalarValue::Bool(false)),
        div_eq_one,
    );
    let sc_jq = eval_expr(&batch, &sc_expr, EvalDialect::Jq2vl).unwrap();
    assert_eq!(sc_jq.slice_row_scalar(2), ScalarValue::Bool(false));

    // Jq2vl `1 + null == 1`, `NOT null == true`, `NOT 0 == false`.
    let b_jq_add = one_row_batch(vec![col_i64_valid(7), col_i64_null()]);
    let r_jq = eval_expr(&b_jq_add, &add_01, EvalDialect::Jq2vl).unwrap();
    assert_eq!(r_jq.slice_row_scalar(0), ScalarValue::Int64(7));
    let b_logic = one_row_batch(vec![col_bool_null(), col_i64_valid(0)]);
    let not_null_sql = eval_expr(
        &b_logic,
        &Expr::unary(UnaryOp::Not, Expr::col(0)),
        EvalDialect::Sql3vl,
    )
    .unwrap();
    assert!(not_null_sql.is_null(0));
    let not_null_sq = eval_expr(
        &b_logic,
        &Expr::unary(UnaryOp::Not, Expr::col(0)),
        EvalDialect::Sq,
    )
    .unwrap();
    assert_eq!(not_null_sq.slice_row_scalar(0), ScalarValue::Bool(true));
    assert!(matches!(
        eval_expr(
            &b_logic,
            &Expr::unary(UnaryOp::Not, Expr::col(1)),
            EvalDialect::Sq
        ),
        Err(EngineError::TypeMismatch(_))
    ));

    // Exact cross-type `Int64` vs `Float64` above 2^53.
    let b_big = one_row_batch(vec![
        col_i64_valid((1i64 << 53) + 1),
        col_f64((1i64 << 53) as f64),
    ]);
    for d in [EvalDialect::Sql3vl, EvalDialect::Jq2vl, EvalDialect::Sq] {
        let r = eval_expr(&b_big, &eq_01, d).unwrap();
        assert_eq!(r.slice_row_scalar(0), ScalarValue::Bool(false));
    }

    // Sq safe division by zero returns Null.
    let b_div0 = one_row_batch(vec![col_i64_valid(10), col_i64_valid(0)]);
    let sq_div = eval_expr(
        &b_div0,
        &Expr::binary(BinaryOp::Div, Expr::col(0), Expr::col(1)),
        EvalDialect::Sq,
    )
    .unwrap();
    assert!(sq_div.is_null(0));

    // `apply_filter` preserves outlier rows under `Jq2vl` / `Sq` and handles `Constant::Absent`.
    for d in [EvalDialect::Jq2vl, EvalDialect::Sq] {
        let mut b_abs = one_row_batch(vec![col_i64_valid(1)]);
        apply_filter(&mut b_abs, &Expr::lit(ScalarValue::Absent), d, &mut scratch).unwrap();
        assert_eq!(b_abs.len(), 0);

        let mut c_out = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1, 100, 0]));
        c_out.set_null(2);
        let mut b_out = VectorBatch {
            columns: vec![c_out],
            sel: None,
            raw_len: 3,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        b_out.mark_outlier(2);
        apply_filter(
            &mut b_out,
            &Expr::binary(
                BinaryOp::Gt,
                Expr::col(0),
                Expr::lit(ScalarValue::Int64(50)),
            ),
            d,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(b_out.len(), 2);
        assert!(b_out.has_outliers());
    }

    // `normalize_absent_to_null` drops optional absent bitmap in O(1) while preserving invalid bits.
    let mut norm = col_i64_absent();
    assert!(norm.has_absent() && norm.is_absent(0) && !norm.is_valid(0));
    norm.normalize_absent_to_null();
    assert!(!norm.has_absent() && norm.is_null(0) && !norm.is_valid(0));
}

// ============================================================================
// 2. Parquet VARIANT v1 Round-Trip, Zero-Alloc Predicate/Sort/Hash & Compaction
// ============================================================================

#[test]
fn parquet_variant_v1_round_trip_predicate_sort_hash_and_dead_buffer_compaction() {
    let mut meta_b = VariantMetadataBuilder::new();
    let id_z = meta_b.intern(b"zebra");
    let id_a = meta_b.intern(b"alpha");
    let (metadata, to_sorted) = meta_b.finish();
    assert_ne!(metadata.as_slice(), &VARIANT_EMPTY_METADATA);
    let sid_a = to_sorted[id_a as usize];
    let sid_z = to_sorted[id_z as usize];
    assert!(sid_a < sid_z, "metadata dictionary keys must be sorted");

    let mut enc_rows: Vec<Vec<u8>> = Vec::new();
    let push_enc = |rows: &mut Vec<Vec<u8>>, f: fn(&mut Vec<u8>)| {
        let mut v = Vec::new();
        f(&mut v);
        rows.push(v);
    };
    push_enc(&mut enc_rows, variant_enc::encode_null); // 0: Null
    push_enc(&mut enc_rows, |o| variant_enc::encode_bool(o, false)); // 1: false
    push_enc(&mut enc_rows, |o| variant_enc::encode_bool(o, true)); // 2: true
    push_enc(&mut enc_rows, |o| variant_enc::encode_i8(o, -7)); // 3: Int8
    push_enc(&mut enc_rows, |o| variant_enc::encode_i16(o, 1024)); // 4: Int16
    push_enc(&mut enc_rows, |o| variant_enc::encode_i32(o, 100_000)); // 5: Int32
    push_enc(&mut enc_rows, |o| {
        variant_enc::encode_i64(o, (1i64 << 53) + 1)
    }); // 6: Int64 > 2^53
    push_enc(&mut enc_rows, |o| variant_enc::encode_f64(o, 42.5)); // 7: Float64
    push_enc(&mut enc_rows, |o| variant_enc::encode_f64(o, f64::NAN)); // 8: NaN
    push_enc(&mut enc_rows, |o| variant_enc::encode_decimal4(o, 12345, 2)); // 9: Decimal4 (123.45)
    push_enc(&mut enc_rows, |o| {
        variant_enc::encode_decimal8(o, 9_000_000_000, 2)
    }); // 10: Decimal8
    push_enc(&mut enc_rows, |o| {
        variant_enc::encode_decimal16(o, (1i128 << 80) + 1, 2)
    }); // 11: Decimal16 (> 12 B)
    push_enc(&mut enc_rows, |o| variant_enc::encode_date32(o, 19_782)); // 12: Date32
    push_enc(&mut enc_rows, |o| {
        assert!(variant_enc::encode_timestamp64(
            o,
            1_700_000_000_000_000,
            1,
            TimeUnit::Microsecond
        ));
    }); // 13: Timestamp UTC
    push_enc(&mut enc_rows, |o| {
        assert!(variant_enc::encode_timestamp64(
            o,
            1_700_000_000_000_000,
            0,
            TimeUnit::Nanosecond
        ));
    }); // 14: Timestamp NTZ nanos
    push_enc(&mut enc_rows, |o| variant_enc::encode_str(o, b"short_str")); // 15: ShortString (inline)
    let long_s = "L".repeat(80);
    {
        let mut v = Vec::new();
        variant_enc::encode_str(&mut v, long_s.as_bytes());
        enc_rows.push(v); // 16: LongString (> 63 B)
    }
    push_enc(&mut enc_rows, |o| {
        variant_enc::encode_binary(o, b"binary_payload_0123456789")
    }); // 17: Binary
    // 18: Array([42, "ok"])
    {
        let (mut e0, mut e1, mut arr) = (Vec::new(), Vec::new(), Vec::new());
        variant_enc::encode_i64(&mut e0, 42);
        variant_enc::encode_str(&mut e1, b"ok");
        variant_enc::encode_array(&mut arr, &[&e0, &e1]);
        enc_rows.push(arr);
    }
    // 19: Object({"alpha": 1, "zebra": "long_object_value_payload"})
    {
        let (mut v_a, mut v_z, mut obj) = (Vec::new(), Vec::new(), Vec::new());
        variant_enc::encode_i64(&mut v_a, 1);
        variant_enc::encode_str(&mut v_z, b"long_object_value_payload");
        variant_enc::encode_object(&mut obj, &[(sid_a, &v_a), (sid_z, &v_z)]);
        enc_rows.push(obj);
    }

    let mut pack = Vec::new();
    let mut views = Vec::with_capacity(enc_rows.len());
    for bytes in &enc_rows {
        let sv = StringView::try_new_inline(bytes).unwrap_or_else(|| {
            let off = pack.len() as u32;
            pack.extend_from_slice(bytes);
            StringView::new_outline(bytes, 0, off)
        });
        views.push(sv);
    }
    // Pad extra dead bytes onto backing buffer so we can verify compact_dead_buffers.
    pack.resize(pack.len() + 2048, b'X');
    let vc = VariantColumn::from_parts(
        metadata.clone(),
        views,
        BufferBackingList::One(BufferBacking::from_vec(pack)),
    );
    let col = ColumnVector::new(LogicalType::Variant, ColumnData::Variant(Box::new(vc)));

    // Verify lossless VariantRef cursor decode across every type.
    let ColumnData::Variant(vcref) = &col.data else {
        unreachable!()
    };
    assert!(matches!(vcref.value_ref(0), Some(VariantRef::Null)));
    assert!(matches!(vcref.value_ref(1), Some(VariantRef::Bool(false))));
    assert!(matches!(vcref.value_ref(2), Some(VariantRef::Bool(true))));
    assert!(matches!(vcref.value_ref(3), Some(VariantRef::Int8(-7))));
    assert!(matches!(vcref.value_ref(4), Some(VariantRef::Int16(1024))));
    assert!(matches!(
        vcref.value_ref(5),
        Some(VariantRef::Int32(100_000))
    ));
    assert!(matches!(
        vcref.value_ref(6),
        Some(VariantRef::Int64(v)) if v == (1i64 << 53) + 1
    ));
    assert!(matches!(
        vcref.value_ref(9),
        Some(VariantRef::Decimal4 {
            value: 12345,
            scale: 2
        })
    ));
    assert!(matches!(
        vcref.value_ref(10),
        Some(VariantRef::Decimal8 {
            value: 9_000_000_000,
            scale: 2
        })
    ));
    assert!(matches!(
        vcref.value_ref(11),
        Some(VariantRef::Decimal16 { value, scale: 2 }) if value == (1i128 << 80) + 1
    ));
    assert!(matches!(
        vcref.value_ref(12),
        Some(VariantRef::Date32(19_782))
    ));
    assert!(matches!(
        vcref.value_ref(13),
        Some(VariantRef::Timestamp64 {
            ticks: 1_700_000_000_000_000,
            tz_id: 1,
            unit: TimeUnit::Microsecond
        })
    ));
    assert!(matches!(
        vcref.value_ref(14),
        Some(VariantRef::Timestamp64 {
            ticks: 1_700_000_000_000_000,
            tz_id: 0,
            unit: TimeUnit::Nanosecond
        })
    ));
    assert!(matches!(
        vcref.value_ref(16),
        Some(VariantRef::Str(s)) if s == long_s.as_bytes()
    ));
    assert!(matches!(
        vcref.value_ref(17),
        Some(VariantRef::Binary(b)) if b == b"binary_payload_0123456789"
    ));
    let Some(VariantRef::Array(arr_ref)) = vcref.value_ref(18) else {
        panic!("expected VariantRef::Array");
    };
    assert_eq!(arr_ref.len(), 2);
    assert!(matches!(arr_ref.get(0), Some(VariantRef::Int64(42))));
    assert!(matches!(arr_ref.get(1), Some(VariantRef::Str(b"ok"))));
    let Some(VariantRef::Object(obj_ref)) = vcref.value_ref(19) else {
        panic!("expected VariantRef::Object");
    };
    assert_eq!(obj_ref.len(), 2);
    assert!(matches!(obj_ref.get(b"alpha"), Some(VariantRef::Int64(1))));
    assert!(matches!(
        obj_ref.get(b"zebra"),
        Some(VariantRef::Str(b"long_object_value_payload"))
    ));
    assert!(obj_ref.get(b"missing").is_none());

    // Zero-alloc VariantRef predicate parity (exact >2^53, Decimal scale, NaN != x).
    let mut sel = Vec::new();
    eval_column_predicate(
        &col,
        &PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Float64((1i64 << 53) as f64)),
        None,
        col.len(),
        &mut sel,
    );
    assert!(sel.is_empty(), "2^53+1 must NOT equal 2^53 as f64");
    eval_column_predicate(
        &col,
        &PredicateOp::Cmp(
            CmpOp::Eq,
            ScalarValue::Decimal128 {
                value: 12345,
                precision: 9,
                scale: 2,
            },
        ),
        None,
        col.len(),
        &mut sel,
    );
    assert_eq!(sel, vec![9]);
    eval_column_predicate(
        &col,
        &PredicateOp::Cmp(CmpOp::Ne, ScalarValue::Int64(999)),
        None,
        col.len(),
        &mut sel,
    );
    assert!(sel.contains(&8), "NaN != 999 must be true");
    eval_column_predicate(&col, &PredicateOp::IsNull, None, col.len(), &mut sel);
    assert_eq!(sel, vec![0]);

    // Unified Mersenne hash parity across VariantRef, FlatI32/I64/I128/F64, and ScalarValue.
    let seed = 0xfeed_face_cafe_babe;
    assert_eq!(
        hash_col_row(&col, 9, seed),
        hash_numeric_decimal128(12345, 2, seed)
    );
    assert_eq!(hash_col_row(&col, 7, seed), hash_numeric_f64(42.5, seed));
    assert_eq!(
        hash_col_row(&col, 6, seed),
        hash_numeric_i64((1i64 << 53) + 1, seed)
    );
    assert_eq!(
        hash_col_row(&col, 5, seed),
        hash_scalar(&ScalarValue::Int32(100_000), seed)
    );

    // Sort & TopK on VariantColumn preserve JqTotalOrder and metadata losslessly!
    let batch = VectorBatch {
        columns: vec![col.clone()],
        sel: None,
        raw_len: col.len(),
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let sorted = sort_batches(
        std::slice::from_ref(&batch),
        &[SortKey::asc(0)],
        CmpMode::JqTotalOrder,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let s0 = &sorted[0];
    assert_eq!(s0.len(), col.len());
    // JqTotalOrder: Null (0) < false (1) < true (2) < NaN (3) < -7 (4) < ... < Object (last)
    assert_eq!(s0.columns[0].slice_row_scalar(0), ScalarValue::Null);
    assert_eq!(s0.columns[0].slice_row_scalar(1), ScalarValue::Bool(false));
    assert_eq!(s0.columns[0].slice_row_scalar(2), ScalarValue::Bool(true));
    assert!(matches!(
        s0.columns[0].slice_row_scalar(3),
        ScalarValue::Float64(f) if f.is_nan()
    ));
    let ColumnData::Variant(sorted_vc) = &s0.columns[0].data else {
        panic!("expected VariantColumn after sort");
    };
    let Some(VariantRef::Object(last_obj)) = sorted_vc.value_ref(s0.len() - 1) else {
        panic!("expected Object last in JqTotalOrder");
    };
    assert!(matches!(last_obj.get(b"alpha"), Some(VariantRef::Int64(1))));

    // TopK descending retains Object, Array, Binary, LongString losslessly!
    let mut topk = TopKCollector::new(
        vec![LogicalType::Variant],
        vec![SortKey::desc(0)],
        2,
        CmpMode::JqTotalOrder,
    )
    .unwrap();
    topk.push_batch(&batch).unwrap();
    let top = topk.finish();
    assert_eq!(top[0].len(), 2);
    let ColumnData::Variant(top_vc) = &top[0].columns[0].data else {
        panic!("expected VariantColumn from TopK");
    };
    let Some(VariantRef::Object(top_obj)) = top_vc.value_ref(0) else {
        panic!("expected Object first in descending TopK");
    };
    assert!(matches!(
        top_obj.get(b"zebra"),
        Some(VariantRef::Str(b"long_object_value_payload"))
    ));
    assert!(matches!(top_vc.value_ref(1), Some(VariantRef::Array(_))));

    // `compact_by_sel` + `compact_dead_buffers` on VariantColumn reclaims dead bytes cleanly!
    let mut compacted = batch;
    compacted.apply_selection(vec![16, 19]);
    compacted.compact();
    assert_eq!(compacted.raw_len(), 2);
    assert!(
        compacted.compact_dead_buffers(),
        "dead padding + dropped rows must compact out of column buffers"
    );
    assert_eq!(
        compacted.columns[0].slice_row_scalar(0),
        ScalarValue::Utf8(long_s)
    );
    let ColumnData::Variant(c_vc) = &compacted.columns[0].data else {
        unreachable!()
    };
    assert!(c_vc.buffers.as_slice()[0].len() < 256);
    let Some(VariantRef::Object(c_obj)) = c_vc.value_ref(1) else {
        panic!("expected compacted Object");
    };
    assert!(matches!(
        c_obj.get(b"zebra"),
        Some(VariantRef::Str(b"long_object_value_payload"))
    ));
}

// ============================================================================
// 3. Mersenne Boundaries, Unified Hashing & Cross-Batch Promotion
// ============================================================================

#[test]
fn mersenne_boundaries_unified_hashing_and_cross_batch_promotion() {
    let seed = 0xfeed_face_cafe_babe;

    let r_min = mersenne_residue_decimal128(i128::MIN, 0);
    assert!(r_min < stury::model::columnar::MERSENNE_P);
    assert!(mersenne_residue_decimal128(i128::MIN, 38) < stury::model::columnar::MERSENNE_P);
    assert!(mersenne_residue_decimal128(i128::MIN, -38) < stury::model::columnar::MERSENNE_P);
    assert!(mersenne_residue_decimal128(i128::MIN, i8::MIN) < stury::model::columnar::MERSENNE_P);
    assert_eq!(
        mersenne_residue_decimal128(10, 50),
        mersenne_residue_decimal128(1, 49)
    );
    assert_eq!(
        mersenne_residue_decimal128(1, i8::MIN),
        mersenne_residue_decimal128(10, -127)
    );

    let c_i32 = ColumnVector::new(LogicalType::Int32, ColumnData::FlatI32(vec![42]));
    let c_i64 = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![42]));
    let c_f64 = ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(vec![42.0]));
    let c_var = merge_and_promote(
        &c_i64,
        &ColumnVector::new(LogicalType::Bool, ColumnData::FlatBool(vec![1])),
        NumericDriftMode::StrictExact,
    );
    let h_scalar = hash_scalar(&ScalarValue::Int64(42), seed);
    assert_eq!(hash_col_row(&c_i32, 0, seed), h_scalar);
    assert_eq!(hash_col_row(&c_i64, 0, seed), h_scalar);
    assert_eq!(hash_col_row(&c_f64, 0, seed), h_scalar);
    assert_eq!(hash_col_row(&c_var, 0, seed), h_scalar);
    assert_eq!(
        mersenne_residue_i64(42),
        mersenne_residue_f64(42.0).unwrap()
    );
    assert_eq!(hash_numeric_i64(0, seed), hash_numeric_f64(-0.0, seed));
    assert_eq!(
        hash_numeric_f64(12.5, seed),
        hash_numeric_decimal128(1250, 2, seed)
    );

    // Cross-batch numeric drift promotion (`> 2^53` + >12 B string preservation).
    let safe_ints = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1, 1i64 << 53]));
    let big_ints = ColumnVector::new(
        LogicalType::Int64,
        ColumnData::FlatI64(vec![(1i64 << 53) + 1, i64::MAX]),
    );
    let floats = ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(vec![1.5, -0.0]));
    assert!(matches!(
        merge_and_promote(&safe_ints, &floats, NumericDriftMode::Sql3vl).data,
        ColumnData::FlatF64(_)
    ));
    let sql_big = merge_and_promote(&big_ints, &floats, NumericDriftMode::Sql3vl);
    assert!(matches!(sql_big.data, ColumnData::Variant(_)));
    assert_eq!(
        sql_big.slice_row_scalar(0),
        ScalarValue::Int64((1i64 << 53) + 1)
    );

    // Promoting `> 12 B` Utf8 Constant + Int64 preserves exact `Utf8` type (never corrupts to Variant blob!).
    let long_const = ColumnVector::new(
        LogicalType::Utf8,
        ColumnData::Constant {
            value: ScalarValue::Utf8(String::from("long_utf8_string_preserved_verbatim")),
            len: 2,
        },
    );
    let merged_str = merge_and_promote(&long_const, &c_i64, NumericDriftMode::StrictExact);
    assert_eq!(
        merged_str.slice_row_scalar(0),
        ScalarValue::Utf8(String::from("long_utf8_string_preserved_verbatim"))
    );
    assert_eq!(merged_str.slice_row_scalar(2), ScalarValue::Int64(42));

    // Decimal scale pushdown guard.
    let dec_schema = [LogicalType::Decimal {
        precision: 10,
        scale: 2,
    }];
    let bad_push = Expr::binary(BinaryOp::Eq, Expr::col(0), Expr::lit(ScalarValue::Int64(5)));
    let (pushed, residual) =
        extract_scan_predicates_for(&bad_push, &dec_schema, EvalDialect::Sql3vl);
    assert!(pushed.is_empty() && residual.is_some());
    let ok_push = Expr::binary(
        BinaryOp::Eq,
        Expr::col(0),
        Expr::lit(ScalarValue::Decimal128 {
            value: 500,
            precision: 10,
            scale: 2,
        }),
    );
    let (pushed_ok, res_ok) =
        extract_scan_predicates_for(&ok_push, &dec_schema, EvalDialect::Sql3vl);
    assert_eq!(pushed_ok.len(), 1);
    assert!(res_ok.is_none());
}

// ============================================================================
// 4. Arc Dictionary, Unified VmStore, O(1) ArenaObject & Lossless VM Output
// ============================================================================

#[test]
fn arc_dictionary_composition_and_lossless_vm_variant_output() {
    // 1. `ColumnVector::wrap_dictionary` composes keys instead of creating `Dict<Dict<T>>`!
    let base_vals = Arc::new(ColumnVector::new(
        LogicalType::Utf8,
        ColumnData::StringView {
            views: vec![
                StringView::new_inline(b"zero"),
                StringView::new_inline(b"one"),
                StringView::new_inline(b"two"),
            ],
            buffers: BufferBackingList::Empty,
        },
    ));
    let inner_dict = ColumnVector::wrap_dictionary_arc(vec![2, 0, 1], Arc::clone(&base_vals));
    let outer_dict = ColumnVector::wrap_dictionary(vec![1, 0, 2, 1], &inner_dict);
    let ColumnData::Dictionary { keys, values } = &outer_dict.data else {
        panic!("expected Dictionary");
    };
    assert_eq!(keys, &DictKeys::U16(vec![0, 2, 1, 0]));
    assert!(
        !matches!(values.data, ColumnData::Dictionary { .. }),
        "must never nest Dict<Dict<T>>"
    );
    assert!(Arc::ptr_eq(values, &base_vals));
    assert_eq!(
        outer_dict.slice_row_scalar(1),
        ScalarValue::Utf8(String::from("two"))
    );

    // 2. Lossless `VmStore::from_scalar` + `materialize_vm_output` across Date32, Timestamp64,
    //    Decimal64, ArenaDecimal128, ArenaBigInt, ArenaArr, and ArenaObj!
    let mut store = VmStore::new(b"");
    let h_date = store.from_scalar(&ScalarValue::Date32(19_782));
    assert_eq!(h_date.tag(), ValueTag::Date32);
    let h_ts = store.from_scalar(&ScalarValue::Timestamp64 {
        ticks: 1_700_000_000_000_000,
        tz_id: 1,
        unit: TimeUnit::Microsecond,
    });
    assert_eq!(h_ts.tag(), ValueTag::Timestamp64);
    let h_dec128 = store.from_scalar(&ScalarValue::Decimal128 {
        value: (1i128 << 80) + 7,
        precision: 30,
        scale: 4,
    });
    assert_eq!(h_dec128.tag(), ValueTag::ArenaDecimal128);
    let h_big = store.alloc_bigint(BigIntVal::from_i128((1i128 << 90) + 3));
    assert_eq!(h_big.tag(), ValueTag::ArenaBigInt);
    let h_arr = store.alloc_array(vec![ValueHandle::from_i64(7), ValueHandle::from_bool(true)]);
    let k_x = store.alloc_owned_str(b"x");
    let k_y = store.alloc_owned_str(b"y");
    let v_x = store.alloc_owned_str(b"hello_world_longer_than_12b");
    let h_obj = store.alloc_object(vec![(k_y, ValueHandle::from_i64(2)), (k_x, v_x)]);

    let prog_id = JqProgram::new(
        vec![Instr::new(Op::LoadInput, 0), Instr::new(Op::Ret, 0)],
        Vec::new(),
        Vec::new(),
        EvalDialect::Jq2vl,
    );
    let mut vm_op = VectorVmOperator::from_program(&prog_id, store);
    let in_batch = VectorBatch {
        columns: vec![ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(vec![0, 1, 2, 3, 4, 5]),
        )],
        sel: None,
        raw_len: 6,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    vm_op.push_input(in_batch, vec![h_date, h_ts, h_dec128, h_big, h_arr, h_obj]);
    let out = vm_op.get_output().unwrap().unwrap();
    let out_col = out.columns.last().unwrap();
    assert_eq!(
        out_col.slice_row_typed_scalar(0),
        ScalarValue::Date32(19_782)
    );
    assert_eq!(
        out_col.slice_row_typed_scalar(1),
        ScalarValue::Timestamp64 {
            ticks: 1_700_000_000_000_000,
            tz_id: 1,
            unit: TimeUnit::Microsecond
        }
    );
    assert_eq!(
        out_col.slice_row_typed_scalar(2),
        ScalarValue::Decimal128 {
            value: (1i128 << 80) + 7,
            precision: 38,
            scale: 4
        }
    );
    assert_eq!(
        out_col.slice_row_scalar(3),
        ScalarValue::Int128((1i128 << 90) + 3)
    );
    let ColumnData::Variant(vc) = &out_col.data else {
        panic!("expected Parquet VARIANT v1 VariantColumn");
    };
    let Some(VariantRef::Array(a_ref)) = vc.value_ref(4) else {
        panic!("expected VariantRef::Array");
    };
    assert_eq!(a_ref.len(), 2);
    assert!(matches!(a_ref.get(0), Some(VariantRef::Int64(7))));
    let Some(VariantRef::Object(o_ref)) = vc.value_ref(5) else {
        panic!("expected VariantRef::Object");
    };
    assert!(matches!(
        o_ref.get(b"x"),
        Some(VariantRef::Str(b"hello_world_longer_than_12b"))
    ));
    assert!(matches!(o_ref.get(b"y"), Some(VariantRef::Int64(2))));

    // 3. Lazy open-addressed hash index on `ArenaObject` (`> 16` keys) + zero-copy `BufIdxRemap`!
    let mut st_obj = VmStore::new(b"");
    let mut entries = Vec::new();
    for i in 0..40usize {
        let k = st_obj.alloc_owned_str(format!("field_key_{i:03}_long").as_bytes());
        entries.push((k, ValueHandle::from_i64(i as i64)));
    }
    let big_obj = st_obj.alloc_object(entries);
    let slot = big_obj.arena_slot().unwrap();
    // Lookup triggers lazy O(1) hash index creation (> 16 entries).
    assert_eq!(
        st_obj.get_object_field(slot, b"field_key_039_long"),
        Some(ValueHandle::from_i64(39))
    );
    let Some(ArenaSlotKind::Object(obj_ref)) = st_obj.arena.slot(slot).map(|s| &s.kind) else {
        unreachable!()
    };
    assert!(
        obj_ref.has_hash_index(),
        "hash index must be built for >16 keys"
    );
    let k_upd = st_obj.alloc_owned_str(b"field_key_020_long");
    let upd_h = st_obj.set_object_field(slot, k_upd, ValueHandle::from_i64(999));
    assert_eq!(
        st_obj.get_object_field(upd_h.arena_slot().unwrap(), b"field_key_020_long"),
        Some(ValueHandle::from_i64(999))
    );

    // Zero-copy `VectorBatch <-> VmStore` string transfer via `register_batch_buffers` + `from_string_view`!
    let backing = BufferBacking::from_vec(b"zero_copy_payload_longer_than_12_bytes".to_vec());
    let sv_in = StringView::new_outline(backing.as_slice(), 0, 0);
    let mut st_zc = VmStore::new(b"");
    let remap = st_zc.register_batch_buffers(std::slice::from_ref(&backing));
    let h_zc = st_zc.from_string_view(sv_in, &remap, false);
    assert_eq!(st_zc.str_bytes(&h_zc), backing.as_slice());
    let mut op_zc = VectorVmOperator::from_program(&prog_id, st_zc);
    let zc_batch = VectorBatch {
        columns: vec![ColumnVector::new(
            LogicalType::Utf8,
            ColumnData::StringView {
                views: vec![sv_in],
                buffers: BufferBackingList::One(backing),
            },
        )],
        sel: None,
        raw_len: 1,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    op_zc.push_input(zc_batch, vec![h_zc]);
    let zc_out = op_zc.get_output().unwrap().unwrap();
    assert_eq!(
        zc_out.columns[1].slice_row_scalar(0),
        ScalarValue::Utf8(String::from("zero_copy_payload_longer_than_12_bytes"))
    );
}

#[test]
fn jqvm_multi_chunk_detach_including_consts_compaction_and_safety() {
    // Multi-chunk dirty-old-slot detach across 3 chunks + chunk-borrowed `consts` detach!
    let c1 = b"chunk1_initial_long_string_val_0001".to_vec();
    let mut store = VmStore::new(&c1);
    let key = store.alloc_owned_str(b"key");
    let v1 = store.alloc_chunk_str(0, c1.len() as u32);
    let obj = store.alloc_object(vec![(key, v1)]);
    let mut roots = [obj];

    let c2 = b"chunk2_mutated_long_string_val_0002".to_vec();
    let mut store = store.detach_and_rebind_with_visitor(&c2, |visit| {
        roots.iter_mut().for_each(&mut *visit);
    });
    drop(c1);
    assert!(store.scratch_bytes() >= 35);

    let v2 = store.alloc_chunk_str(0, c2.len() as u32);
    let same_obj = store.set_object_field(roots[0].arena_slot().unwrap(), key, v2);
    assert_eq!(same_obj, roots[0]);

    let c3 = b"chunk3_mutated_again_long_str__0003".to_vec();
    let mut store = store.detach_and_rebind_with_visitor(&c3, |visit| {
        roots.iter_mut().for_each(&mut *visit);
    });
    drop(c2);
    let v3 = store.alloc_chunk_str(0, c3.len() as u32);
    let same_obj3 = store.set_object_field(roots[0].arena_slot().unwrap(), key, v3);
    assert_eq!(same_obj3, roots[0]);

    let store = store.detach_and_rebind_with_visitor(b"", |visit| {
        roots.iter_mut().for_each(&mut *visit);
    });
    drop(c3);
    let slot = store.arena.slot(roots[0].arena_slot().unwrap()).unwrap();
    let ArenaSlotKind::Object(obj_view) = &slot.kind else {
        panic!("expected ArenaObj");
    };
    assert_eq!(
        store.str_bytes(&obj_view.entries[0].1),
        b"chunk3_mutated_again_long_str__0003"
    );

    // Mid-batch budget compaction rewrites `yielded`, `cur_inputs`, `consts`, and `forks`!
    let prog_compact = JqProgram::new(
        vec![
            Instr::new(Op::LoadInput, 0),
            Instr::new(Op::Iter, 0),
            Instr::new(Op::PushConst, 0),
            Instr::new(Op::Add, 0),
            Instr::new(Op::Ret, 0),
        ],
        vec![ScalarValue::Utf8(String::from(
            "_const_suffix_longer_than_12b",
        ))],
        Vec::new(),
        EvalDialect::Jq2vl,
    );
    let mut st = VmStore::new(b"");
    let junk = vec![b'Z'; 4096];
    for _ in 0..64 {
        let _ = st.alloc_owned_str(&junk);
    }
    let s_a = st.alloc_owned_str(b"row0_payload_longer_than_12b");
    let s_b = st.alloc_owned_str(b"row1_payload_longer_than_12b");
    let arr0 = st.alloc_array(vec![s_a; BATCH_SIZE + 1]);
    let arr1 = st.alloc_array(vec![s_b; 2]);

    let out_pool = Arc::new(BudgetPool::new(512 * 1024, None));
    let mut op = VectorVmOperator::from_program(&prog_compact, st)
        .with_output_budget(Arc::clone(&out_pool) as Arc<dyn BudgetAccount>);
    let in_batch = VectorBatch {
        columns: vec![ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(vec![10, 20]),
        )],
        sel: None,
        raw_len: 2,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    op.push_input(in_batch, vec![arr0, arr1]);

    let tight_pool = BudgetPool::new(256 * 1024, None);
    let mut res = tight_pool.register_default_reservation();
    let b_first = op
        .get_output_with_reservation(Some(&mut res))
        .unwrap()
        .unwrap();
    assert!(op.store.compactions_run >= 1);
    assert!(out_pool.used() > 0);
    assert_eq!(b_first.raw_len(), BATCH_SIZE);
    assert_eq!(
        b_first.columns[1].slice_row_scalar(0),
        ScalarValue::Utf8(String::from(
            "row0_payload_longer_than_12b_const_suffix_longer_than_12b"
        ))
    );
    let b_second = op.get_output().unwrap().unwrap();
    assert_eq!(b_second.raw_len(), 3);
    assert_eq!(
        b_second.columns[1].slice_row_scalar(1),
        ScalarValue::Utf8(String::from(
            "row1_payload_longer_than_12b_const_suffix_longer_than_12b"
        ))
    );
    // Pass-through columns across both suspensions share the exact same `Arc<ColumnVector>`!
    let (ColumnData::Dictionary { values: v1, .. }, ColumnData::Dictionary { values: v2, .. }) =
        (&b_first.columns[0].data, &b_second.columns[0].data)
    else {
        panic!("expected Dictionary pass-through columns");
    };
    assert!(Arc::ptr_eq(v1, v2));
    drop(b_first);
    drop(b_second);
    drop(op);
    assert_eq!(out_pool.used(), 0);

    // Safety caps, Sq Op::Select, ArenaObj Op::Iter, and Jq2vl Op::Gt + NaN under Sql3vl/Sq.
    let inf_prog = JqProgram::new(
        vec![Instr::new(Op::Jump, 0)],
        vec![],
        vec![],
        EvalDialect::Jq2vl,
    );
    let mut op_inf = VectorVmOperator::from_program(&inf_prog, VmStore::new(b""));
    op_inf.max_steps = 100;
    op_inf.push_input(
        one_row_batch(vec![col_i64_valid(0)]),
        vec![ValueHandle::NULL],
    );
    assert!(matches!(
        op_inf.get_output(),
        Err(EngineError::InvalidPlan(_))
    ));

    let sel_prog = JqProgram::new(
        vec![
            Instr::new(Op::PushConst, 0),
            Instr::new(Op::Select, 0),
            Instr::new(Op::LoadInput, 0),
            Instr::new(Op::Ret, 0),
        ],
        vec![ScalarValue::Int64(1)],
        vec![],
        EvalDialect::Sq,
    );
    let mut op_sel = VectorVmOperator::from_program(&sel_prog, VmStore::new(b""));
    op_sel.push_input(
        one_row_batch(vec![col_i64_valid(0)]),
        vec![ValueHandle::from_i64(7)],
    );
    assert!(matches!(
        op_sel.get_output(),
        Err(EngineError::TypeMismatch(_))
    ));

    for dialect in [EvalDialect::Sql3vl, EvalDialect::Sq] {
        let prog = JqProgram::new(
            vec![
                Instr::new(Op::LoadInput, 0),
                Instr::new(Op::PushConst, 0),
                Instr::new(Op::Gt, 0),
                Instr::new(Op::Ret, 0),
            ],
            vec![ScalarValue::Float64(1.0)],
            Vec::new(),
            dialect,
        );
        let mut op = VectorVmOperator::from_program(&prog, VmStore::new(b""));
        op.push_input(
            one_row_batch(vec![col_f64(f64::NAN)]),
            vec![ValueHandle::from_f64(f64::NAN)],
        );
        let out = op.get_output().unwrap().unwrap();
        assert_eq!(
            out.columns.last().unwrap().slice_row_scalar(0),
            ScalarValue::Bool(false)
        );
    }

    // Operator detach_and_rebind preserves `consts` cleanly across chunks.
    let chunk_a = b"chunk_a_owned_const_check_000001".to_vec();
    let const_prog = JqProgram::new(
        vec![Instr::new(Op::PushConst, 0), Instr::new(Op::Ret, 0)],
        vec![ScalarValue::Utf8(String::from("long_const_value_survives"))],
        vec![],
        EvalDialect::Jq2vl,
    );
    let op_a = VectorVmOperator::from_program(&const_prog, VmStore::new(&chunk_a));
    let mut op_b = op_a.detach_and_rebind(b"chunk_b");
    drop(chunk_a);
    op_b.push_input(
        one_row_batch(vec![col_i64_valid(0)]),
        vec![ValueHandle::NULL],
    );
    let res_b = op_b.get_output().unwrap().unwrap();
    assert_eq!(
        res_b.columns[1].slice_row_scalar(0),
        ScalarValue::Utf8(String::from("long_const_value_survives"))
    );

    let _ = ForkFrame::new(0, on_backtrack(Op::Comma), 0, ValueHandle::NULL, 0);
}

// ============================================================================
// 5. Layer-3 ColumnarProjectSink & On-Demand NdjsonSource / NdjsonReadAtSource
// ============================================================================

#[test]
fn columnar_project_outlier_capture_overflow_wide_trie_and_pending_decode() {
    // Plan validation rejects duplicates, prefix-overlaps, empty paths, Refuse/All.
    for bad_paths in [
        vec![(&["a"][..], ColSpec::Int64), (&["a"][..], ColSpec::Int64)],
        vec![
            (&["a"][..], ColSpec::Int64),
            (&["a", "b"][..], ColSpec::Int64),
        ],
        vec![
            (&["a", "b"][..], ColSpec::Int64),
            (&["a"][..], ColSpec::Int64),
        ],
        vec![(&[][..], ColSpec::Int64)],
    ] {
        assert_eq!(
            ProjectionPlan::compile(&bad_paths, Duplicates::Last, NumericDriftMode::Sql3vl)
                .unwrap_err()
                .kind,
            SourceErrorKind::InvalidArgument
        );
    }
    assert_eq!(
        ProjectionPlan::compile(
            &[(&["a"], ColSpec::Int64)],
            Duplicates::Refuse,
            NumericDriftMode::Sql3vl
        )
        .unwrap_err()
        .kind,
        SourceErrorKind::InvalidArgument
    );

    // Sparse `outlier_rows` capture + `> i64::MAX` under StrictExact + `1e500` outlier flagging!
    let plan_strict = ProjectionPlan::compile(
        &[(&["n"], ColSpec::AdaptiveNumeric)],
        Duplicates::Last,
        NumericDriftMode::StrictExact,
    )
    .unwrap();
    let chunk = concat!(
        "{\"n\":42}\n",
        "{\"n\":9223372036854775808}\n",
        "{\"n\":1e500}\n",
        "{\"n\":[1,2,3]}\n",
    )
    .as_bytes();
    let src = NdjsonSource::new(chunk, plan_strict, NdjsonScanOptions::default()).unwrap();
    let mut ws = src.new_worker_state();
    let mut batch = VectorBatch::new_with_schema(src.projected_types(), 16);
    let mut m = src.claim_morsel().unwrap();
    assert!(
        src.next_batch(&mut m, &mut ws, &mut batch, &NeverCancel)
            .unwrap()
    );
    assert_eq!(batch.raw_len(), 4);
    assert!(!batch.is_outlier(0));
    assert!(
        batch.is_outlier(1),
        "> i64::MAX under StrictExact must flag outlier"
    );
    assert!(
        batch.is_outlier(2),
        "1e500 overflow must flag outlier (never Null)"
    );
    assert!(
        batch.is_outlier(3),
        "array on scalar leaf must flag outlier"
    );
    // Sparse raw outlier views point directly into chunk buffer with exact raw JSON bytes!
    assert_eq!(batch.outlier_raw_bytes(0), None);
    assert_eq!(
        batch.outlier_raw_bytes(1),
        Some(br#"{"n":9223372036854775808}"#.as_slice())
    );
    assert_eq!(
        batch.outlier_raw_bytes(2),
        Some(br#"{"n":1e500}"#.as_slice())
    );
    assert_eq!(
        batch.outlier_raw_bytes(3),
        Some(br#"{"n":[1,2,3]}"#.as_slice())
    );

    // Verify `1e500` ALSO flags outlier under `Sql3vl` (never silently Null!).
    let plan_sql = ProjectionPlan::compile(
        &[(&["n"], ColSpec::AdaptiveNumeric)],
        Duplicates::Last,
        NumericDriftMode::Sql3vl,
    )
    .unwrap();
    let rec_huge = br#"{"n":1e500}"#;
    let mut b_sql = VectorBatch::new_with_schema(plan_sql.schema(), 1);
    let mut s_sql = ColumnarProjectState::new(&plan_sql);
    let chunk_huge = BufferBacking::Borrowed(rec_huge);
    let mut sink = ColumnarProjectSink::new(
        &plan_sql,
        &mut b_sql,
        &mut s_sql,
        rec_huge,
        Some(rec_huge),
        Some(&chunk_huge),
        0,
    );
    parse(rec_huge, &mut sink).unwrap();
    assert!(b_sql.is_outlier(0));
    assert_eq!(b_sql.outlier_raw_bytes(0), Some(rec_huge.as_slice()));

    // Clean batch keeps `outlier_rows == None` (0 B overhead).
    let rec_clean = br#"{"n":7}"#;
    let mut b_clean = VectorBatch::new_with_schema(plan_sql.schema(), 1);
    let mut s_clean = ColumnarProjectState::new(&plan_sql);
    let chunk_clean = BufferBacking::Borrowed(rec_clean);
    let mut sink_c = ColumnarProjectSink::new(
        &plan_sql,
        &mut b_clean,
        &mut s_clean,
        rec_clean,
        Some(rec_clean),
        Some(&chunk_clean),
        0,
    );
    parse(rec_clean, &mut sink_c).unwrap();
    assert!(b_clean.outlier_mask.is_none() && b_clean.outlier_rows.is_none());

    // `Duplicates::Last` escaped >12 B string overwritten by short/null/parent-reset.
    let plan_dec = ProjectionPlan::compile(
        &[(&["u", "s"], ColSpec::Utf8)],
        Duplicates::Last,
        NumericDriftMode::Sql3vl,
    )
    .unwrap();
    let recs: &[&[u8]] = &[
        br#"{"u":{"s":"escaped_long_string_\n_must_not_survive","s":"short"}}"#,
        br#"{"u":{"s":"escaped_long_string_\n_overwrite_null","s":null}}"#,
        br#"{"u":{"s":"escaped_long_string_\n_reset_by_parent"},"u":{}}"#,
        br#"{"u":{"s":"first_\n_long_val_123456","s":"second_\n_long_val_987654"}}"#,
    ];
    let mut b_dec = VectorBatch::new_with_schema(plan_dec.schema(), recs.len());
    let mut s_dec = ColumnarProjectState::new(&plan_dec);
    for &rec in recs {
        let chunk = BufferBacking::Borrowed(rec);
        let mut sink = ColumnarProjectSink::new(
            &plan_dec,
            &mut b_dec,
            &mut s_dec,
            rec,
            Some(rec),
            Some(&chunk),
            0,
        );
        parse(rec, &mut sink).unwrap();
    }
    s_dec.finish_batch(&mut b_dec, None).unwrap();
    assert_eq!(
        b_dec.columns[0].slice_row_scalar(0),
        ScalarValue::Utf8(String::from("short"))
    );
    assert!(b_dec.columns[0].is_null(1));
    assert!(b_dec.columns[0].is_absent(2));
    assert_eq!(
        b_dec.columns[0].slice_row_scalar(3),
        ScalarValue::Utf8(String::from("second_\n_long_val_987654"))
    );

    // Wide `> 8` trie edge hash index (70 columns) + `Duplicates::First` no deep-merge.
    let names: Vec<String> = (0..70).map(|i| format!("c{i}")).collect();
    let slices: Vec<[&str; 1]> = names.iter().map(|s| [s.as_str()]).collect();
    let paths: Vec<(&[&str], ColSpec)> = slices
        .iter()
        .map(|s| (s.as_slice(), ColSpec::Int64))
        .collect();
    let plan70 =
        ProjectionPlan::compile(&paths, Duplicates::First, NumericDriftMode::Sql3vl).unwrap();
    let rec70 = br#"{"c0":10,"c33":330,"c69":690,"ignored":999}"#;
    let mut b70 = VectorBatch::new_with_schema(plan70.schema(), 1);
    let mut s70 = ColumnarProjectState::new(&plan70);
    let chunk70 = BufferBacking::Borrowed(rec70);
    let mut sink70 = ColumnarProjectSink::new(
        &plan70,
        &mut b70,
        &mut s70,
        rec70,
        Some(rec70),
        Some(&chunk70),
        0,
    );
    parse(rec70, &mut sink70).unwrap();
    assert_eq!(b70.columns[0].slice_row_scalar(0), ScalarValue::Int64(10));
    assert_eq!(b70.columns[33].slice_row_scalar(0), ScalarValue::Int64(330));
    assert_eq!(b70.columns[69].slice_row_scalar(0), ScalarValue::Int64(690));
    assert!(b70.columns[1].is_absent(0));
}

#[test]
fn ndjson_sources_reject_concatenated_and_preserve_streaming_invariants() {
    let plan = ProjectionPlan::compile(
        &[(&["a"], ColSpec::Int64)],
        Duplicates::First,
        NumericDriftMode::Sql3vl,
    )
    .unwrap();

    // Reject `Framing::Concatenated` cleanly with `SourceErrorKind::Unsupported`!
    let concat_opts = NdjsonScanOptions {
        framing: Framing::Concatenated,
        ..NdjsonScanOptions::default()
    };
    let err_mem = NdjsonSource::new(b"{\"a\":1}{\"a\":2}", plan.clone(), concat_opts)
        .err()
        .expect("NdjsonSource must reject Concatenated framing");
    assert_eq!(err_mem.kind, SourceErrorKind::Unsupported);

    let reader_c: Arc<dyn ReadAt> =
        Arc::new(OwnedReadAt::new(Arc::from(&b"{\"a\":1}{\"a\":2}"[..])));
    let err_ra = NdjsonReadAtSource::new(reader_c, plan.clone(), concat_opts, None)
        .err()
        .expect("NdjsonReadAtSource must reject Concatenated framing");
    assert_eq!(err_ra.kind, SourceErrorKind::Unsupported);

    // allow_bom = false must reject UTF-8 BOM at offset 0.
    let mut bom_bytes = vec![0xEF, 0xBB, 0xBF];
    bom_bytes.extend_from_slice(b"{\"a\":1}\n");
    let reader: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::new(Arc::from(bom_bytes.as_slice())));
    let ra_nobom = NdjsonReadAtSource::new(
        reader,
        plan.clone(),
        NdjsonScanOptions {
            parse: ParseOptions {
                allow_bom: false,
                ..ParseOptions::default()
            },
            ..NdjsonScanOptions::default()
        },
        None,
    )
    .unwrap();
    let mut ws = ra_nobom.new_worker_state();
    let mut b = VectorBatch::new_with_schema(ra_nobom.projected_types(), 16);
    let mut m = ra_nobom.claim_morsel().unwrap();
    assert!(
        ra_nobom
            .next_batch(&mut m, &mut ws, &mut b, &NeverCancel)
            .is_err()
    );

    // RFC 7464 missing leading 0x1E must error.
    let unframed = b"  {\"a\":1}\n\x1E{\"a\":2}\n";
    let reader_u: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::new(Arc::from(unframed.as_slice())));
    let ra_7464 = NdjsonReadAtSource::new(
        reader_u,
        plan.clone(),
        NdjsonScanOptions {
            framing: Framing::Rfc7464,
            ..NdjsonScanOptions::default()
        },
        None,
    )
    .unwrap();
    let mut ws2 = ra_7464.new_worker_state();
    let mut m2 = ra_7464.claim_morsel().unwrap();
    assert!(
        ra_7464
            .next_batch(&mut m2, &mut ws2, &mut b, &NeverCancel)
            .is_err()
    );

    // Tight BudgetPool rejects >64 KiB single line before allocating.
    let mut huge_line = String::from("{\"s\":\"");
    huge_line.push_str(&"x".repeat(80 * 1024));
    huge_line.push_str("\"}\n");
    let pool = Arc::new(BudgetPool::new(32 * 1024, None));
    let acct: Arc<dyn BudgetAccount> = Arc::clone(&pool) as Arc<dyn BudgetAccount>;
    let reader_h: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::new(Arc::from(huge_line.as_bytes())));
    let plan_s = ProjectionPlan::compile(
        &[(&["s"], ColSpec::Utf8)],
        Duplicates::First,
        NumericDriftMode::Sql3vl,
    )
    .unwrap();
    let ra_tight = NdjsonReadAtSource::new(
        reader_h,
        plan_s,
        NdjsonScanOptions {
            chunk_size: 4096,
            ..NdjsonScanOptions::default()
        },
        Some(acct),
    )
    .unwrap();
    let mut ws3 = ra_tight.new_worker_state();
    let mut b3 = VectorBatch::new_with_schema(ra_tight.projected_types(), 16);
    let mut m3 = ra_tight.claim_morsel().unwrap();
    let err = ra_tight
        .next_batch(&mut m3, &mut ws3, &mut b3, &NeverCancel)
        .unwrap_err();
    assert_eq!(err.kind, SourceErrorKind::OutOfMemory);
    assert_eq!(pool.used(), 0);

    // Linear O(L) tail reads on giant single-line ReadAt record.
    struct CountingReadAt {
        data: Vec<u8>,
        bytes_read: Arc<AtomicUsize>,
    }
    impl ReadAt for CountingReadAt {
        fn len(&self) -> u64 {
            self.data.len() as u64
        }
        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
            let start = offset as usize;
            let end = start + buf.len();
            if end > self.data.len() {
                return Err(IoError::UnexpectedEof);
            }
            buf.copy_from_slice(&self.data[start..end]);
            self.bytes_read.fetch_add(buf.len(), Ordering::Relaxed);
            Ok(())
        }
    }
    let long_val = "x".repeat(200_000);
    let line = format!("{{\"a\":\"{long_val}\"}}\n");
    let total_bytes = line.len();
    let counter = Arc::new(AtomicUsize::new(0));
    let reader_cnt = Arc::new(CountingReadAt {
        data: line.into_bytes(),
        bytes_read: Arc::clone(&counter),
    });
    let plan_a = ProjectionPlan::compile(
        &[(&["a"], ColSpec::Utf8)],
        Duplicates::Last,
        NumericDriftMode::Sql3vl,
    )
    .unwrap();
    let src_cnt = NdjsonReadAtSource::new(
        reader_cnt,
        plan_a,
        NdjsonScanOptions {
            chunk_size: 4096,
            ..NdjsonScanOptions::default()
        },
        None,
    )
    .unwrap();
    let mut st = src_cnt.new_worker_state();
    let mut out_batch = VectorBatch::new_with_schema(src_cnt.projected_types(), 16);
    let mut rows = 0usize;
    while let Some(mut m) = src_cnt.claim_morsel() {
        while src_cnt
            .next_batch(&mut m, &mut st, &mut out_batch, &NeverCancel)
            .unwrap()
        {
            rows += out_batch.raw_len;
        }
    }
    assert_eq!(rows, 1);
    assert!(counter.load(Ordering::Relaxed) <= total_bytes * 2);

    // Pipeline parity between on-demand NdjsonMorselSource and NdjsonReadAtMorselSource.
    let mut ndjson = String::new();
    for i in 0..200i64 {
        let region = if i % 2 == 0 {
            "us-east-long-region-name"
        } else {
            "eu-west-long-region-name"
        };
        ndjson.push_str(&format!(
            "{{\"cat\":{},\"val\":{}.5,\"meta\":{{\"region\":\"{}\"}}}}\n",
            i % 10,
            i,
            region
        ));
    }
    let bytes = ndjson.as_bytes();
    let p_pipe = ProjectionPlan::compile(
        &[
            (&["cat"], ColSpec::Int64),
            (&["val"], ColSpec::Float64),
            (&["meta", "region"], ColSpec::Utf8),
        ],
        Duplicates::First,
        NumericDriftMode::Sql3vl,
    )
    .unwrap();
    let opts = NdjsonScanOptions {
        chunk_size: 512,
        ..NdjsonScanOptions::default()
    };
    let src_mem = NdjsonMorselSource::new(NdjsonSource::new(bytes, p_pipe.clone(), opts).unwrap());
    let reader_p: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::new(Arc::from(bytes)));
    let src_ra = NdjsonReadAtMorselSource::new(
        NdjsonReadAtSource::new(reader_p, p_pipe, opts, None).unwrap(),
    );
    let pipe = PipelineGraph::new()
        .with_filter(Expr::binary(
            BinaryOp::Lt,
            Expr::col(0),
            Expr::lit(ScalarValue::Int64(5)),
        ))
        .with_sink(Sink::HashAggregate(AggregateSpec {
            group_by: vec![2],
            aggs: vec![AggOp::CountStar, AggOp::Sum(1)],
            grouping_sets: Vec::new(),
        }));
    let (out_mem, _) = pipe
        .execute(&src_mem, &InlineExecutor, &NeverCancel, &NoopClock)
        .unwrap();
    let (out_ra, _) = pipe
        .execute(&src_ra, &InlineExecutor, &NeverCancel, &NoopClock)
        .unwrap();
    let collect = |bs: &[stury::model::columnar::OwnedBatch]| {
        let mut rows = Vec::new();
        for b in bs {
            for r in 0..b.len() {
                rows.push((
                    b.columns[0].slice_row_scalar(r),
                    b.columns[1].slice_row_scalar(r),
                    b.columns[2].slice_row_scalar(r),
                ));
            }
        }
        rows.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));
        rows
    };
    assert_eq!(collect(&out_mem).len(), 2);
    assert_eq!(collect(&out_mem), collect(&out_ra));
}

// ============================================================================
// 6. CoalesceBatches Mixed ColumnData, Outlier Rows & Variant Metadata Merge
// ============================================================================

#[test]
fn coalesce_mixed_column_data_outlier_rows_and_variant_metadata_merge() {
    let mut coal = CoalesceBatches::with_target_rows(4, NumericDriftMode::StrictExact);
    let dict_ty = LogicalType::Dict {
        key_bits: 32,
        value_type: Box::new(LogicalType::Utf8),
    };
    let mut mb1 = VariantMetadataBuilder::new();
    let k1 = mb1.intern(b"first_key");
    let (meta1, m1) = mb1.finish();
    let mut o1 = Vec::new();
    let mut v1 = Vec::new();
    variant_enc::encode_i64(&mut v1, 11);
    variant_enc::encode_object(&mut o1, &[(m1[k1 as usize], &v1)]);

    let mut mb2 = VariantMetadataBuilder::new();
    let k2 = mb2.intern(b"alpha_key");
    let (meta2, m2) = mb2.finish();
    let mut o2 = Vec::new();
    let mut v2 = Vec::new();
    variant_enc::encode_i64(&mut v2, 22);
    variant_enc::encode_object(&mut o2, &[(m2[k2 as usize], &v2)]);

    let raw_out1 = b"{\"bad\":1e500_row_one}";
    let mut b1 = VectorBatch {
        columns: vec![
            ColumnVector::new(
                dict_ty.clone(),
                ColumnData::Dictionary {
                    keys: DictKeys::U16(vec![0, 1]),
                    values: Arc::new(ColumnVector::new(
                        LogicalType::Utf8,
                        ColumnData::StringView {
                            views: vec![
                                StringView::new_inline(b"alpha"),
                                StringView::new_inline(b"beta"),
                            ],
                            buffers: BufferBackingList::Empty,
                        },
                    )),
                },
            ),
            ColumnVector::new(LogicalType::Bool, ColumnData::FlatBool(vec![1, 0])),
            ColumnVector::new(
                LogicalType::Variant,
                ColumnData::Variant(Box::new(VariantColumn::from_parts(
                    meta1,
                    vec![
                        StringView::try_new_inline(&o1)
                            .unwrap_or_else(|| StringView::new_outline(&o1, 0, 0)),
                        VariantColumn::null_view(),
                    ],
                    BufferBackingList::One(BufferBacking::from_vec(o1.clone())),
                ))),
            ),
        ],
        sel: None,
        raw_len: 2,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: Some(OutlierRows {
            entries: vec![(1, StringView::new_outline(raw_out1, 0, 0))],
            buffers: BufferBackingList::One(BufferBacking::from_vec(raw_out1.to_vec())),
        }),
    };
    b1.mark_outlier(1);

    let b2 = VectorBatch {
        columns: vec![
            ColumnVector::new(
                dict_ty,
                ColumnData::Dictionary {
                    keys: DictKeys::U16(vec![0, 1]),
                    values: Arc::new(ColumnVector::new(
                        LogicalType::Utf8,
                        ColumnData::StringView {
                            views: vec![
                                StringView::new_inline(b"gamma"),
                                StringView::new_inline(b"delta"),
                            ],
                            buffers: BufferBackingList::Empty,
                        },
                    )),
                },
            ),
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![10, 20])),
            ColumnVector::new(
                LogicalType::Variant,
                ColumnData::Variant(Box::new(VariantColumn::from_parts(
                    meta2,
                    vec![
                        StringView::try_new_inline(&o2)
                            .unwrap_or_else(|| StringView::new_outline(&o2, 0, 0)),
                        VariantColumn::null_view(),
                    ],
                    BufferBackingList::One(BufferBacking::from_vec(o2.clone())),
                ))),
            ),
        ],
        sel: None,
        raw_len: 2,
        batch_seq: 1,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };

    assert!(coal.push(b1).is_empty());
    let out = coal.push(b2);
    assert_eq!(out.len(), 1);
    let m = &out[0];
    assert_eq!(m.raw_len(), 4);
    assert_eq!(
        m.columns[0].slice_row_scalar(0),
        ScalarValue::Utf8(String::from("alpha"))
    );
    assert_eq!(
        m.columns[0].slice_row_scalar(3),
        ScalarValue::Utf8(String::from("delta"))
    );
    assert_eq!(m.columns[1].slice_row_scalar(0), ScalarValue::Bool(true));
    assert_eq!(m.columns[1].slice_row_scalar(3), ScalarValue::Int64(20));
    assert_eq!(m.outlier_raw_bytes(1), Some(raw_out1.as_slice()));

    // Merged VariantColumn remapped field IDs across different metadata dictionaries!
    let ColumnData::Variant(mvc) = &m.columns[2].data else {
        panic!("expected VariantColumn");
    };
    let Some(VariantRef::Object(mo1)) = mvc.value_ref(0) else {
        panic!("expected Object at row 0");
    };
    assert!(matches!(mo1.get(b"first_key"), Some(VariantRef::Int64(11))));
    let Some(VariantRef::Object(mo2)) = mvc.value_ref(2) else {
        panic!("expected Object at row 2");
    };
    assert!(matches!(mo2.get(b"alpha_key"), Some(VariantRef::Int64(22))));
}

// ============================================================================
// 7. Generic Arena-Indexed PlanGraph<PlanOp> DAG
// ============================================================================

#[test]
fn ir_plan_graph_dag_construction() {
    let mut g = PlanArena::new();
    let scan = g.add_node(
        EvalDialect::Sql3vl,
        PlanOp::Scan {
            source: ScanSourceId::Input(0),
            projection: Some(vec![0, 1]),
            pushed_predicates: Vec::new(),
        },
        vec![LogicalType::Int64, LogicalType::Utf8],
    );
    let pred_id = g.exprs_mut().lower_expr(&Expr::binary(
        BinaryOp::Gt,
        Expr::col(0),
        Expr::lit(ScalarValue::Int64(0)),
    ));
    let flt = g.add_node(
        EvalDialect::Sql3vl,
        PlanOp::Filter {
            input: scan,
            predicate: pred_id,
        },
        vec![LogicalType::Int64, LogicalType::Utf8],
    );
    let coal = g.add_node(
        EvalDialect::Sq,
        PlanOp::Coalesce {
            input: flt,
            target_batch_size: BATCH_SIZE,
        },
        vec![LogicalType::Int64, LogicalType::Utf8],
    );
    let topk = g.add_node(
        EvalDialect::Sq,
        PlanOp::TopK {
            input: coal,
            keys: vec![SortKey::desc(0)],
            limit: 10,
        },
        vec![LogicalType::Int64, LogicalType::Utf8],
    );
    let sink = g.add_node(
        EvalDialect::Sq,
        PlanOp::Sink {
            input: topk,
            maintain_order: true,
        },
        vec![LogicalType::Int64, LogicalType::Utf8],
    );
    assert_eq!(g.len(), 5);
    assert_eq!(g.root(), Some(sink));
    assert_eq!(g.node(coal).unwrap().dialect, EvalDialect::Sq);
}

// ============================================================================
// 8. Behavioral Correctness: Outliers, Variant Dialects, Metadata, VM & Casts
// ============================================================================

#[test]
fn outlier_preservation_under_fail_fast_filter_and_project() {
    let make_batch = |mark_row0_outlier: bool| {
        let mut c0 = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![0, 2, 5]));
        c0.set_absent(0);
        let mut batch = VectorBatch {
            columns: vec![c0],
            sel: None,
            raw_len: 3,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        if mark_row0_outlier {
            batch.mark_outlier(0);
        }
        batch
    };

    // Strict `Sq` ordering on absent triggers AbsentInStrictOp on non-outlier rows,
    // but must preserve outlier rows cleanly under both `apply_filter` and `apply_project`.
    let ord_pred = Expr::binary(BinaryOp::Gt, Expr::col(0), Expr::lit(ScalarValue::Int64(3)));
    let mut scratch = Vec::new();
    let mut b_ok = make_batch(true);
    apply_filter(&mut b_ok, &ord_pred, EvalDialect::Sq, &mut scratch).unwrap();
    assert_eq!(b_ok.len(), 2); // row 0 (outlier preserved) + row 2 (5 > 3)
    assert!(b_ok.is_outlier(0));

    let mut b_err = make_batch(false);
    assert!(matches!(
        apply_filter(&mut b_err, &ord_pred, EvalDialect::Sq, &mut scratch),
        Err(EngineError::TypeMismatch(_))
    ));

    // Division by zero on an outlier row under Jq2vl must not abort filter or project,
    // whereas division by zero on a clean row must fail fast.
    let mut b_div_out = VectorBatch {
        columns: vec![ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(vec![0, 2, 5]),
        )],
        sel: None,
        raw_len: 3,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    b_div_out.mark_outlier(0);
    let div_expr = Expr::binary(
        BinaryOp::Div,
        Expr::lit(ScalarValue::Int64(10)),
        Expr::col(0),
    );
    let div_pred = Expr::binary(
        BinaryOp::Gt,
        div_expr.clone(),
        Expr::lit(ScalarValue::Int64(3)),
    );
    let proj = apply_project(
        &b_div_out,
        std::slice::from_ref(&div_expr),
        EvalDialect::Jq2vl,
    )
    .unwrap();
    assert_eq!(proj.len(), 3);
    assert!(proj.is_outlier(0));
    assert_eq!(proj.columns[0].slice_row_scalar(1), ScalarValue::Int64(5));
    assert_eq!(proj.columns[0].slice_row_scalar(2), ScalarValue::Int64(2));

    let mut b_div_flt = b_div_out.clone();
    apply_filter(&mut b_div_flt, &div_pred, EvalDialect::Jq2vl, &mut scratch).unwrap();
    assert_eq!(b_div_flt.len(), 2); // outlier row 0 + row 1 (10/2=5 > 3)

    // Non-outlier row with 0 still fails fast in both filter and project.
    let mut b_div_clean = b_div_out;
    b_div_clean.columns[0] =
        ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![0, 0, 5]));
    assert!(matches!(
        apply_project(&b_div_clean, &[div_expr], EvalDialect::Jq2vl),
        Err(EngineError::DivisionByZero)
    ));
    assert!(matches!(
        apply_filter(
            &mut b_div_clean,
            &div_pred,
            EvalDialect::Jq2vl,
            &mut scratch
        ),
        Err(EngineError::DivisionByZero)
    ));
}

#[test]
fn variant_comparisons_across_all_three_dialects() {
    let enc_row = |f: fn(&mut Vec<u8>)| {
        let mut tmp = Vec::new();
        f(&mut tmp);
        StringView::try_new_inline(&tmp).unwrap()
    };
    let vc_a = VariantColumn::from_parts(
        VARIANT_EMPTY_METADATA.to_vec(),
        vec![
            enc_row(|o| variant_enc::encode_i64(o, 10)),
            enc_row(|o| variant_enc::encode_i64(o, 20)),
            VariantColumn::null_view(),
            enc_row(|o| variant_enc::encode_str(o, b"abc")),
        ],
        BufferBackingList::Empty,
    );
    let vc_b = VariantColumn::from_parts(
        VARIANT_EMPTY_METADATA.to_vec(),
        vec![
            enc_row(|o| variant_enc::encode_i64(o, 10)),
            enc_row(|o| variant_enc::encode_i64(o, 15)),
            VariantColumn::null_view(),
            enc_row(|o| variant_enc::encode_i64(o, 10)),
        ],
        BufferBackingList::Empty,
    );
    let batch = VectorBatch {
        columns: vec![
            ColumnVector::new(LogicalType::Variant, ColumnData::Variant(Box::new(vc_a))),
            ColumnVector::new(LogicalType::Variant, ColumnData::Variant(Box::new(vc_b))),
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![10, 15, 0, 10])),
        ],
        sel: None,
        raw_len: 4,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };

    let eq_vv = Expr::binary(BinaryOp::Eq, Expr::col(0), Expr::col(1));
    let gt_vv = Expr::binary(BinaryOp::Gt, Expr::col(0), Expr::col(1));
    let eq_vf = Expr::binary(BinaryOp::Eq, Expr::col(0), Expr::col(2));

    // Sq: Variant == Variant and Variant == FlatI64 work accurately (not hardcoded false/true).
    let sq_eq = eval_expr(&batch, &eq_vv, EvalDialect::Sq).unwrap();
    assert_eq!(sq_eq.slice_row_scalar(0), ScalarValue::Bool(true)); // 10 == 10
    assert_eq!(sq_eq.slice_row_scalar(1), ScalarValue::Bool(false)); // 20 == 15
    assert_eq!(sq_eq.slice_row_scalar(2), ScalarValue::Bool(true)); // null == null
    assert_eq!(sq_eq.slice_row_scalar(3), ScalarValue::Bool(false)); // "abc" == 10

    let sq_vf = eval_expr(&batch, &eq_vf, EvalDialect::Sq).unwrap();
    assert_eq!(sq_vf.slice_row_scalar(0), ScalarValue::Bool(true)); // 10 == 10
    assert_eq!(sq_vf.slice_row_scalar(2), ScalarValue::Bool(false)); // null == 0

    // Sq ordering on mismatched types fails fast, while matching rows succeed via slice.
    assert!(matches!(
        eval_expr(&batch, &gt_vv, EvalDialect::Sq),
        Err(EngineError::TypeMismatch(_))
    ));
    let mut sub = batch.clone();
    sub.apply_selection(vec![0, 1, 2]);
    let sq_gt = eval_expr(&sub, &gt_vv, EvalDialect::Sq).unwrap();
    assert_eq!(sq_gt.slice_row_scalar(0), ScalarValue::Bool(false)); // 10 > 10
    assert_eq!(sq_gt.slice_row_scalar(1), ScalarValue::Bool(true)); // 20 > 15
    assert_eq!(sq_gt.slice_row_scalar(2), ScalarValue::Bool(false)); // null > null

    // Sql3vl on compatible Variant rows yields SQL 3VL NULL on inline Variant::Null.
    let sql_eq = eval_expr(&sub, &eq_vv, EvalDialect::Sql3vl).unwrap();
    assert_eq!(sql_eq.slice_row_scalar(0), ScalarValue::Bool(true));
    assert_eq!(sql_eq.slice_row_scalar(1), ScalarValue::Bool(false));
    assert_eq!(sql_eq.slice_row_scalar(2), ScalarValue::Null);
    assert!(matches!(
        eval_expr(&batch, &eq_vv, EvalDialect::Sql3vl),
        Err(EngineError::TypeMismatch(_))
    ));

    // Jq2vl total order handles mixed types cleanly ("abc" > 10).
    let jq_gt = eval_expr(&batch, &gt_vv, EvalDialect::Jq2vl).unwrap();
    assert_eq!(jq_gt.slice_row_scalar(0), ScalarValue::Bool(false));
    assert_eq!(jq_gt.slice_row_scalar(1), ScalarValue::Bool(true));
    assert_eq!(jq_gt.slice_row_scalar(2), ScalarValue::Bool(false));
    assert_eq!(jq_gt.slice_row_scalar(3), ScalarValue::Bool(true));
}

#[test]
fn cross_batch_variant_object_metadata_merge_sort_topk_and_try_catch() {
    let make_obj_batch = |key: &[u8], val: i64, id: i64| {
        let mut mb = VariantMetadataBuilder::new();
        let fid = mb.intern(key);
        let (meta, remap) = mb.finish();
        let mut v_enc = Vec::new();
        variant_enc::encode_i64(&mut v_enc, val);
        let mut obj = Vec::new();
        variant_enc::encode_object(&mut obj, &[(remap[fid as usize], &v_enc)]);
        let sv =
            StringView::try_new_inline(&obj).unwrap_or_else(|| StringView::new_outline(&obj, 0, 0));
        let v_bufs = if sv.is_inline() {
            BufferBackingList::Empty
        } else {
            BufferBackingList::One(BufferBacking::from_vec(obj))
        };
        VectorBatch {
            columns: vec![
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![id])),
                ColumnVector::new(
                    LogicalType::Variant,
                    ColumnData::Variant(Box::new(VariantColumn::from_parts(
                        meta,
                        vec![sv],
                        v_bufs,
                    ))),
                ),
            ],
            sel: None,
            raw_len: 1,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        }
    };

    let b1 = make_obj_batch(b"zeta_field_name", 101, 2);
    let b2 = make_obj_batch(b"alpha_field_name", 202, 1);

    // 1. Multi-batch sort_batches merges object metadata and remaps field IDs.
    let sorted = sort_batches(
        &[b1.clone(), b2.clone()],
        &[SortKey::asc(0)],
        CmpMode::JqTotalOrder,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let s0 = &sorted[0];
    let ColumnData::Variant(svc) = &s0.columns[1].data else {
        panic!("expected VariantColumn");
    };
    let Some(VariantRef::Object(o0)) = svc.value_ref(0) else {
        panic!("expected object at sorted row 0");
    };
    assert!(matches!(
        o0.get(b"alpha_field_name"),
        Some(VariantRef::Int64(202))
    ));
    let Some(VariantRef::Object(o1)) = svc.value_ref(1) else {
        panic!("expected object at sorted row 1");
    };
    assert!(matches!(
        o1.get(b"zeta_field_name"),
        Some(VariantRef::Int64(101))
    ));

    // 2. Multi-worker TopKCollector merge + finish preserves distinct object dictionaries.
    let schema = vec![LogicalType::Int64, LogicalType::Variant];
    let mut t1 = TopKCollector::new(
        schema.clone(),
        vec![SortKey::asc(0)],
        4,
        CmpMode::JqTotalOrder,
    )
    .unwrap();
    let mut t2 =
        TopKCollector::new(schema, vec![SortKey::asc(0)], 4, CmpMode::JqTotalOrder).unwrap();
    t1.push_batch(&b1).unwrap();
    t2.push_batch(&b2).unwrap();
    t1.merge(t2);
    let top = t1.finish();
    let ColumnData::Variant(tvc) = &top[0].columns[1].data else {
        panic!("expected VariantColumn from TopK");
    };
    let Some(VariantRef::Object(to0)) = tvc.value_ref(0) else {
        panic!("expected object at TopK row 0");
    };
    let Some(VariantRef::Object(to1)) = tvc.value_ref(1) else {
        panic!("expected object at TopK row 1");
    };
    assert!(matches!(
        to0.get(b"alpha_field_name"),
        Some(VariantRef::Int64(202))
    ));
    assert!(matches!(
        to1.get(b"zeta_field_name"),
        Some(VariantRef::Int64(101))
    ));

    // 3. TryCatch splicing a Variant fallback preserves object metadata.
    let sc1 = b1.columns[1].slice_row_typed_scalar(0);
    let sc2 = b2.columns[1].slice_row_typed_scalar(0);
    let tc_batch = VectorBatch {
        columns: vec![ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(vec![1, 0]),
        )],
        sel: None,
        raw_len: 2,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let tc_expr = Expr::try_catch(
        Expr::binary(
            BinaryOp::Div,
            Expr::lit(ScalarValue::Int64(10)),
            Expr::col(0),
        ),
        Expr::lit(sc1.clone()),
    );
    let tc_col = eval_expr(&tc_batch, &tc_expr, EvalDialect::Jq2vl).unwrap();
    let ColumnData::Variant(tcvc) = &tc_col.data else {
        panic!("expected VariantColumn from TryCatch");
    };
    assert!(matches!(tcvc.value_ref(0), Some(VariantRef::Int64(10))));
    let Some(VariantRef::Object(tc_obj)) = tcvc.value_ref(1) else {
        panic!("expected fallback object at row 1");
    };
    assert!(matches!(
        tc_obj.get(b"zeta_field_name"),
        Some(VariantRef::Int64(101))
    ));

    // 4. JqVm materialization + Op::Field + Op::Iter over framed VariantRef objects.
    let mut store = VmStore::new(b"");
    let h1 = store.from_scalar(&sc1);
    let h2 = store.from_scalar(&sc2);
    assert_eq!(h1.tag(), ValueTag::VariantRef);
    let id_prog = JqProgram::new(
        vec![Instr::new(Op::LoadInput, 0), Instr::new(Op::Ret, 0)],
        vec![],
        vec![],
        EvalDialect::Jq2vl,
    );
    let mut vm_id = VectorVmOperator::from_program(&id_prog, store);
    vm_id.push_input(
        VectorBatch {
            columns: vec![ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![1, 2]),
            )],
            sel: None,
            raw_len: 2,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        },
        vec![h1, h2],
    );
    let vm_out = vm_id.get_output().unwrap().unwrap();
    let ColumnData::Variant(vm_vc) = &vm_out.columns[1].data else {
        panic!("expected VariantColumn from VM");
    };
    let Some(VariantRef::Object(vo0)) = vm_vc.value_ref(0) else {
        panic!("expected Variant Object 0");
    };
    let Some(VariantRef::Object(vo1)) = vm_vc.value_ref(1) else {
        panic!("expected Variant Object 1");
    };
    assert!(matches!(
        vo0.get(b"zeta_field_name"),
        Some(VariantRef::Int64(101))
    ));
    assert!(matches!(
        vo1.get(b"alpha_field_name"),
        Some(VariantRef::Int64(202))
    ));

    // Op::Field and Op::Iter directly on VariantRef handles.
    let mut store2 = VmStore::new(b"");
    let hv1 = store2.from_scalar(&sc1);
    let field_prog = JqProgram::new(
        vec![
            Instr::new(Op::LoadInput, 0),
            Instr::new(Op::Field, 0),
            Instr::new(Op::Ret, 0),
        ],
        vec![],
        vec![String::from("zeta_field_name")],
        EvalDialect::Jq2vl,
    );
    let mut vm_field = VectorVmOperator::from_program(&field_prog, store2);
    vm_field.push_input(one_row_batch(vec![col_i64_valid(0)]), vec![hv1]);
    let f_out = vm_field.get_output().unwrap().unwrap();
    assert_eq!(
        f_out.columns[1].slice_row_scalar(0),
        ScalarValue::Int64(101)
    );

    let mut store3 = VmStore::new(b"");
    let hv2 = store3.from_scalar(&sc2);
    let iter_prog = JqProgram::new(
        vec![
            Instr::new(Op::LoadInput, 0),
            Instr::new(Op::Iter, 0),
            Instr::new(Op::Ret, 0),
        ],
        vec![],
        vec![],
        EvalDialect::Jq2vl,
    );
    let mut vm_iter = VectorVmOperator::from_program(&iter_prog, store3);
    vm_iter.push_input(one_row_batch(vec![col_i64_valid(0)]), vec![hv2]);
    let i_out = vm_iter.get_output().unwrap().unwrap();
    assert_eq!(
        i_out.columns[1].slice_row_scalar(0),
        ScalarValue::Int64(202)
    );
}

#[test]
fn sq_absent_equality_and_predicate_pushdown_guard() {
    let eq_abs = Expr::binary(BinaryOp::Eq, Expr::col(0), Expr::lit(ScalarValue::Absent));
    let (pushed, residual) =
        extract_scan_predicates_for(&eq_abs, &[LogicalType::Int64], EvalDialect::Sq);
    assert!(pushed.is_empty());
    assert_eq!(residual, Some(eq_abs.clone()));

    let (pushed_null_col, residual_null_col) =
        extract_scan_predicates_for(&eq_abs, &[LogicalType::Null], EvalDialect::Sq);
    assert!(pushed_null_col.is_empty());
    assert_eq!(residual_null_col, Some(eq_abs.clone()));

    let mut col = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1, 0, 0]));
    col.set_null(1);
    col.set_absent(2);
    let mut batch = VectorBatch {
        columns: vec![col],
        sel: None,
        raw_len: 3,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let mut scratch = Vec::new();
    apply_filter(&mut batch, &eq_abs, EvalDialect::Sq, &mut scratch).unwrap();
    assert_eq!(batch.len(), 1);
    let phys = batch.sel.as_ref().map_or(0, |s| s[0] as usize);
    assert!(batch.columns[0].is_absent(phys));
}

#[test]
fn jq_object_key_first_ordering_and_timestamp_unit_normalization() {
    // C jq 1.8.2 compares all sorted keys first, then values only if key sets are identical.
    let mut mb = VariantMetadataBuilder::new();
    let ka = mb.intern(b"a");
    let kb = mb.intern(b"b");
    let kc = mb.intern(b"c");
    let (meta, remap) = mb.finish();
    let (mut v0, mut v1, mut v2) = (Vec::new(), Vec::new(), Vec::new());
    variant_enc::encode_i64(&mut v0, 0);
    variant_enc::encode_i64(&mut v1, 1);
    variant_enc::encode_i64(&mut v2, 2);

    let mut obj_ab = Vec::new();
    variant_enc::encode_object(
        &mut obj_ab,
        &[(remap[ka as usize], &v2), (remap[kb as usize], &v1)],
    );
    let mut obj_ac = Vec::new();
    variant_enc::encode_object(
        &mut obj_ac,
        &[(remap[ka as usize], &v1), (remap[kc as usize], &v0)],
    );
    let mut obj_a = Vec::new();
    variant_enc::encode_object(&mut obj_a, &[(remap[ka as usize], &v2)]);

    let rab = VariantRef::decode(&meta, &obj_ab).unwrap();
    let rac = VariantRef::decode(&meta, &obj_ac).unwrap();
    let ra = VariantRef::decode(&meta, &obj_a).unwrap();
    assert_eq!(rab.cmp_jq_total(&rac), std::cmp::Ordering::Less);
    assert_eq!(ra.cmp_jq_total(&rab), std::cmp::Ordering::Less);

    // Timestamp64 unit normalization across VariantRef, filter.rs, and JqVm Op::Gt.
    let ts_s = VariantRef::Timestamp64 {
        ticks: 2,
        tz_id: 1,
        unit: TimeUnit::Second,
    };
    let ts_ms = VariantRef::Timestamp64 {
        ticks: 2_000,
        tz_id: 1,
        unit: TimeUnit::Millisecond,
    };
    let ts_ns = VariantRef::Timestamp64 {
        ticks: 1_500_000_000,
        tz_id: 1,
        unit: TimeUnit::Nanosecond,
    };
    assert_eq!(ts_s.cmp_jq_total(&ts_ms), std::cmp::Ordering::Equal);
    assert_eq!(ts_s.cmp_jq_total(&ts_ns), std::cmp::Ordering::Greater);
    assert_eq!(
        ts_s.cmp_vs_scalar(&ScalarValue::Timestamp64 {
            ticks: 2_000_000,
            tz_id: 1,
            unit: TimeUnit::Microsecond,
        }),
        Some(std::cmp::Ordering::Equal)
    );

    let ts_batch = VectorBatch {
        columns: vec![
            ColumnVector::new(
                LogicalType::Timestamp64 {
                    unit: TimeUnit::Second,
                    tz_id: 1,
                },
                ColumnData::FlatI64(vec![2]),
            ),
            ColumnVector::new(
                LogicalType::Timestamp64 {
                    unit: TimeUnit::Microsecond,
                    tz_id: 1,
                },
                ColumnData::FlatI64(vec![1_500_000]),
            ),
        ],
        sel: None,
        raw_len: 1,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let ts_gt = eval_expr(
        &ts_batch,
        &Expr::binary(BinaryOp::Gt, Expr::col(0), Expr::col(1)),
        EvalDialect::Sql3vl,
    )
    .unwrap();
    assert_eq!(ts_gt.slice_row_scalar(0), ScalarValue::Bool(true));

    let vm_gt_prog = JqProgram::new(
        vec![
            Instr::new(Op::LoadInput, 0),
            Instr::new(Op::PushConst, 0),
            Instr::new(Op::Gt, 0),
            Instr::new(Op::Ret, 0),
        ],
        vec![ScalarValue::Timestamp64 {
            ticks: 1_500_000,
            tz_id: 1,
            unit: TimeUnit::Microsecond,
        }],
        vec![],
        EvalDialect::Jq2vl,
    );
    let mut vm_ts = VectorVmOperator::from_program(&vm_gt_prog, VmStore::new(b""));
    vm_ts.push_input(
        one_row_batch(vec![col_i64_valid(0)]),
        vec![ValueHandle::from_timestamp64(2, 1, TimeUnit::Second)],
    );
    let vm_ts_out = vm_ts.get_output().unwrap().unwrap();
    assert_eq!(
        vm_ts_out.columns[1].slice_row_scalar(0),
        ScalarValue::Bool(true)
    );
}

#[test]
fn logical_type_decimal_scale_and_temporal_comparisons() {
    // Decimal(9, 2) value 100 (= 1.00) compared against Int64(1) and Int64(50).
    let dec_batch = VectorBatch {
        columns: vec![
            ColumnVector::new(
                LogicalType::Decimal {
                    precision: 9,
                    scale: 2,
                },
                ColumnData::FlatI32(vec![100]),
            ),
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1])),
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![50])),
            ColumnVector::new(
                LogicalType::Decimal {
                    precision: 18,
                    scale: 18,
                },
                ColumnData::FlatI64(vec![1_234_567_890_123_456_789]),
            ),
            ColumnVector::new(
                LogicalType::Float64,
                ColumnData::FlatF64(vec![1.234_567_890_123_456_7]),
            ),
            ColumnVector::new(LogicalType::Date32, ColumnData::FlatI32(vec![100])),
            ColumnVector::new(LogicalType::Int32, ColumnData::FlatI32(vec![100])),
        ],
        sel: None,
        raw_len: 1,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };

    let eq_1 = eval_expr(
        &dec_batch,
        &Expr::binary(BinaryOp::Eq, Expr::col(0), Expr::col(1)),
        EvalDialect::Sql3vl,
    )
    .unwrap();
    assert_eq!(eq_1.slice_row_scalar(0), ScalarValue::Bool(true));

    let lt_50 = eval_expr(
        &dec_batch,
        &Expr::binary(BinaryOp::Lt, Expr::col(0), Expr::col(2)),
        EvalDialect::Sql3vl,
    )
    .unwrap();
    assert_eq!(lt_50.slice_row_scalar(0), ScalarValue::Bool(true));

    // Exact decimal vs fractional f64 with |v| > 2^53 (1.234567890123456789 > 1.2345678901234567).
    let gt_frac = eval_expr(
        &dec_batch,
        &Expr::binary(BinaryOp::Gt, Expr::col(3), Expr::col(4)),
        EvalDialect::Sql3vl,
    )
    .unwrap();
    assert_eq!(gt_frac.slice_row_scalar(0), ScalarValue::Bool(true));

    // Date32 vs Int32 must NOT compare raw backing i32s under Sql3vl.
    assert!(matches!(
        eval_expr(
            &dec_batch,
            &Expr::binary(BinaryOp::Eq, Expr::col(5), Expr::col(6)),
            EvalDialect::Sql3vl,
        ),
        Err(EngineError::TypeMismatch(_))
    ));

    // Negative decimal scale normalizes cleanly in Parquet VARIANT v1 encoder.
    let mut neg_enc = Vec::new();
    variant_enc::encode_decimal(&mut neg_enc, 42, 10, -2);
    assert!(matches!(
        VariantRef::decode(&VARIANT_EMPTY_METADATA, &neg_enc),
        Some(VariantRef::Decimal16 {
            value: 4200,
            scale: 0
        })
    ));
    let mut huge_neg = Vec::new();
    variant_enc::encode_decimal(&mut huge_neg, 42, 10, -40);
    let Some(VariantRef::Str(s)) = VariantRef::decode(&VARIANT_EMPTY_METADATA, &huge_neg) else {
        panic!("expected canonical decimal string fallback for > i128 negative scale");
    };
    assert_eq!(s.len(), 42);
    assert!(s.starts_with(b"42"));
}

#[test]
fn bigint_over_128_bit_and_decimal64_overflow_materialization() {
    let mut store = VmStore::new(b"");
    // 2^130 + 7 (exceeds i128::MAX).
    let big = BigIntVal {
        neg: false,
        limbs: vec![7, 0, 4],
    };
    let h_big = store.alloc_bigint(big.clone());
    let id_prog = JqProgram::new(
        vec![Instr::new(Op::LoadInput, 0), Instr::new(Op::Ret, 0)],
        vec![],
        vec![],
        EvalDialect::Jq2vl,
    );
    let mut vm = VectorVmOperator::from_program(&id_prog, store);
    vm.push_input(one_row_batch(vec![col_i64_valid(0)]), vec![h_big]);
    assert!(matches!(vm.get_output(), Err(EngineError::Overflow)));
    assert_eq!(
        big.to_decimal_string(),
        "1361129467683753853853498429727072845831"
    );

    // Decimal64 with precision <= 9 whose value overflows i32 must widen to FlatI64 (never truncate).
    let mut vm_dec = VectorVmOperator::from_program(&id_prog, VmStore::new(b""));
    vm_dec.push_input(
        one_row_batch(vec![col_i64_valid(0)]),
        vec![ValueHandle::from_decimal64(5_000_000_000, 9, 2)],
    );
    let dec_out = vm_dec.get_output().unwrap().unwrap();
    assert!(matches!(dec_out.columns[1].data, ColumnData::FlatI64(_)));
    assert_eq!(
        dec_out.columns[1].slice_row_typed_scalar(0),
        ScalarValue::Decimal128 {
            value: 5_000_000_000,
            precision: 18,
            scale: 2,
        }
    );

    // VM Op::Add and Op::Gt on Decimal64 and ArenaBigInt.
    let add_prog = JqProgram::new(
        vec![
            Instr::new(Op::LoadInput, 0),
            Instr::new(Op::PushConst, 0),
            Instr::new(Op::Add, 0),
            Instr::new(Op::Ret, 0),
        ],
        vec![ScalarValue::Decimal128 {
            value: 250,
            precision: 9,
            scale: 2,
        }],
        vec![],
        EvalDialect::Sql3vl,
    );
    let mut vm_add = VectorVmOperator::from_program(&add_prog, VmStore::new(b""));
    vm_add.push_input(
        one_row_batch(vec![col_i64_valid(0)]),
        vec![ValueHandle::from_decimal64(150, 9, 2)],
    );
    let add_out = vm_add.get_output().unwrap().unwrap();
    assert_eq!(
        add_out.columns[1].slice_row_typed_scalar(0),
        ScalarValue::Decimal128 {
            value: 400,
            precision: 9,
            scale: 2,
        }
    );
}

#[test]
fn topk_absent_preservation_and_ungrouped_variant_null_count() {
    let mut col = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![30, 0, 10]));
    col.set_absent(1);
    let batch = VectorBatch {
        columns: vec![col],
        sel: None,
        raw_len: 3,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let mut topk = TopKCollector::new(
        vec![LogicalType::Int64],
        vec![SortKey::asc(0)],
        3,
        CmpMode::Sql3vl,
    )
    .unwrap();
    topk.push_batch(&batch).unwrap();
    let res = topk.finish();
    assert_eq!(res[0].len(), 3);
    assert_eq!(
        res[0].columns[0].slice_row_scalar(0),
        ScalarValue::Int64(10)
    );
    assert_eq!(
        res[0].columns[0].slice_row_scalar(1),
        ScalarValue::Int64(30)
    );
    assert!(res[0].columns[0].is_absent(2));
    assert_eq!(res[0].columns[0].slice_row_scalar(2), ScalarValue::Absent);

    // Ungrouped COUNT(col) on a VariantColumn with validity == None and inline Variant::Null rows.
    let mut v1 = Vec::new();
    variant_enc::encode_i64(&mut v1, 7);
    let vc = VariantColumn::from_parts(
        VARIANT_EMPTY_METADATA.to_vec(),
        vec![
            StringView::try_new_inline(&v1).unwrap(),
            VariantColumn::null_view(),
            VariantColumn::null_view(),
            StringView::try_new_inline(&v1).unwrap(),
        ],
        BufferBackingList::Empty,
    );
    let var_batch = VectorBatch {
        columns: vec![ColumnVector::new(
            LogicalType::Variant,
            ColumnData::Variant(Box::new(vc)),
        )],
        sel: None,
        raw_len: 4,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    // Single-source invariant: top-level Variant::Null rows are lifted to outer `validity[r] == 0`.
    assert!(!var_batch.columns[0].is_fast_all_valid());
    assert!(var_batch.columns[0].is_valid(0));
    assert!(var_batch.columns[0].is_null(1));
    assert!(var_batch.columns[0].is_null(2));
    assert!(var_batch.columns[0].is_valid(3));
    let spec = AggregateSpec {
        group_by: Vec::new(),
        aggs: vec![AggOp::CountStar, AggOp::Count(0)],
        grouping_sets: Vec::new(),
    };
    let budget = BudgetPool::new(1 << 20, None);
    let (agg_out, _) = aggregate_batches(
        &[var_batch],
        &[LogicalType::Variant],
        &spec,
        &budget,
        99,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(
        agg_out[0].columns[0].slice_row_scalar(0),
        ScalarValue::Int64(4)
    );
    assert_eq!(
        agg_out[0].columns[1].slice_row_scalar(0),
        ScalarValue::Int64(2)
    );
}

#[test]
fn vm_push_input_selection_vector_and_mid_row_detach() {
    let prog = JqProgram::new(
        vec![
            Instr::new(Op::LoadInput, 0),
            Instr::new(Op::PushConst, 0),
            Instr::new(Op::Add, 0),
            Instr::new(Op::Ret, 0),
        ],
        vec![ScalarValue::Int64(100)],
        vec![],
        EvalDialect::Jq2vl,
    );
    let mut batch = VectorBatch {
        columns: vec![ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(vec![10, 20, 30, 40]),
        )],
        sel: Some(vec![1, 3]),
        raw_len: 4,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let mut vm = VectorVmOperator::from_program(&prog, VmStore::new(b""));
    vm.push_input(
        batch.clone(),
        vec![ValueHandle::from_i64(20), ValueHandle::from_i64(40)],
    );
    let out = vm.get_output().unwrap().unwrap();
    assert_eq!(out.len(), 2);
    assert_eq!(out.columns[0].slice_row_scalar(0), ScalarValue::Int64(20));
    assert_eq!(out.columns[0].slice_row_scalar(1), ScalarValue::Int64(40));
    assert_eq!(out.columns[1].slice_row_scalar(0), ScalarValue::Int64(120));
    assert_eq!(out.columns[1].slice_row_scalar(1), ScalarValue::Int64(140));

    // Passing physical-length row_inputs with active batch.sel also selects active rows cleanly.
    let mut vm2 = VectorVmOperator::from_program(&prog, VmStore::new(b"chunk_one_payload"));
    let chunk_ref = vm2.store.alloc_chunk_str(0, 17);
    let empty_vref = vm2.store.alloc_variant_ref(b"");
    let _ = empty_vref;
    batch.sel = Some(vec![3]);
    vm2.push_input(
        batch,
        vec![
            ValueHandle::from_i64(10),
            ValueHandle::from_i64(20),
            ValueHandle::from_i64(30),
            ValueHandle::from_i64(40),
        ],
    );
    let mut vm2 = vm2.detach_and_rebind(b"chunk_two");
    let _ = chunk_ref;
    let out2 = vm2.get_output().unwrap().unwrap();
    assert_eq!(out2.len(), 1);
    assert_eq!(out2.columns[0].slice_row_scalar(0), ScalarValue::Int64(40));
    assert_eq!(out2.columns[1].slice_row_scalar(0), ScalarValue::Int64(140));
}

#[test]
fn sql3vl_short_circuit_jq_nan_parity_and_null_promotion() {
    // 1. Sql3vl short-circuit suppresses RHS errors on dominant LHS.
    let sc_batch = VectorBatch {
        columns: vec![
            ColumnVector::new(LogicalType::Bool, ColumnData::FlatBool(vec![0, 1])),
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![0, 0])),
        ],
        sel: None,
        raw_len: 2,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let div_eq = Expr::binary(
        BinaryOp::Eq,
        Expr::binary(
            BinaryOp::Div,
            Expr::lit(ScalarValue::Int64(1)),
            Expr::col(1),
        ),
        Expr::lit(ScalarValue::Int64(1)),
    );
    let mut b_false = sc_batch.clone();
    b_false.apply_selection(vec![0]);
    let and_res = eval_expr(
        &b_false,
        &Expr::binary(BinaryOp::And, Expr::col(0), div_eq.clone()),
        EvalDialect::Sql3vl,
    )
    .unwrap();
    assert_eq!(and_res.slice_row_scalar(0), ScalarValue::Bool(false));

    let mut b_true = sc_batch;
    b_true.apply_selection(vec![1]);
    let or_res = eval_expr(
        &b_true,
        &Expr::binary(BinaryOp::Or, Expr::col(0), div_eq),
        EvalDialect::Sql3vl,
    )
    .unwrap();
    assert_eq!(or_res.slice_row_scalar(0), ScalarValue::Bool(true));

    // 2. Jq2vl NaN parity between FlatF64 and Variant(Float64).
    let mut enc_nan = Vec::new();
    variant_enc::encode_f64(&mut enc_nan, f64::NAN);
    let mut enc_zero = Vec::new();
    variant_enc::encode_f64(&mut enc_zero, 0.0);
    let nan_batch = VectorBatch {
        columns: vec![
            ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(vec![f64::NAN])),
            ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(vec![0.0])),
            ColumnVector::new(
                LogicalType::Variant,
                ColumnData::Variant(Box::new(VariantColumn::from_parts(
                    VARIANT_EMPTY_METADATA.to_vec(),
                    vec![StringView::try_new_inline(&enc_nan).unwrap()],
                    BufferBackingList::Empty,
                ))),
            ),
            ColumnVector::new(
                LogicalType::Variant,
                ColumnData::Variant(Box::new(VariantColumn::from_parts(
                    VARIANT_EMPTY_METADATA.to_vec(),
                    vec![StringView::try_new_inline(&enc_zero).unwrap()],
                    BufferBackingList::Empty,
                ))),
            ),
        ],
        sel: None,
        raw_len: 1,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    for (op, expected) in [
        (BinaryOp::Eq, false), // NaN == NaN
        (BinaryOp::Ne, true),  // NaN != NaN
    ] {
        let f_res = eval_expr(
            &nan_batch,
            &Expr::binary(op, Expr::col(0), Expr::col(0)),
            EvalDialect::Jq2vl,
        )
        .unwrap();
        let v_res = eval_expr(
            &nan_batch,
            &Expr::binary(op, Expr::col(2), Expr::col(2)),
            EvalDialect::Jq2vl,
        )
        .unwrap();
        assert_eq!(f_res.slice_row_scalar(0), ScalarValue::Bool(expected));
        assert_eq!(v_res.slice_row_scalar(0), ScalarValue::Bool(expected));
    }
    let f_lt = eval_expr(
        &nan_batch,
        &Expr::binary(BinaryOp::Lt, Expr::col(0), Expr::col(1)),
        EvalDialect::Jq2vl,
    )
    .unwrap();
    let v_lt = eval_expr(
        &nan_batch,
        &Expr::binary(BinaryOp::Lt, Expr::col(2), Expr::col(3)),
        EvalDialect::Jq2vl,
    )
    .unwrap();
    assert_eq!(f_lt.slice_row_scalar(0), ScalarValue::Bool(true));
    assert_eq!(v_lt.slice_row_scalar(0), ScalarValue::Bool(true));

    // 3. merge_and_promote: Null + Int64 -> Int64, FlatI64 + Constant(Int64) -> FlatI64, no flat buffer clones.
    let null_col = ColumnVector::with_validity(
        LogicalType::Null,
        ColumnData::Constant {
            value: ScalarValue::Null,
            len: 2,
        },
        Some(ValidityBitmap::all_null(2)),
    );
    let i64_col = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![10, 20]));
    let const_i64 = ColumnVector::new(
        LogicalType::Int64,
        ColumnData::Constant {
            value: ScalarValue::Int64(30),
            len: 2,
        },
    );
    let m1 = merge_and_promote(&null_col, &i64_col, NumericDriftMode::StrictExact);
    assert_eq!(m1.logical_type, LogicalType::Int64);
    assert!(matches!(m1.data, ColumnData::FlatI64(_)));
    assert_eq!(m1.slice_row_scalar(0), ScalarValue::Null);
    assert_eq!(m1.slice_row_scalar(2), ScalarValue::Int64(10));

    let m2 = merge_and_promote(&i64_col, &const_i64, NumericDriftMode::StrictExact);
    assert_eq!(m2.logical_type, LogicalType::Int64);
    assert!(matches!(m2.data, ColumnData::FlatI64(_)));
    assert_eq!(m2.slice_row_scalar(3), ScalarValue::Int64(30));

    // 4. ColumnVector::set_validity_and_absent enforces invariant and pads short bitmaps safely.
    let mut cv = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1, 2, 3]));
    let mut short_abs = ValidityBitmap::all_null(1);
    short_abs.set_valid(0);
    cv.set_validity_and_absent(None, Some(Box::new(short_abs)));
    assert!(!cv.is_valid(0));
    assert!(cv.is_absent(0));
    assert!(cv.is_valid(2));
    cv.compact_by_sel(&[0, 2]);
    assert!(cv.is_absent(0));
    assert!(cv.is_valid(1));

    // 5. ColumnarProjectSink under StrictExact aligns intermediate `{"a": null}` with root `null`.
    let plan = ProjectionPlan::compile(
        &[(&["a", "b"], ColSpec::Int64)],
        Duplicates::Last,
        NumericDriftMode::StrictExact,
    )
    .unwrap();
    let mut state = ColumnarProjectState::new(&plan);
    let mut proj_batch = VectorBatch::new_with_schema(plan.schema(), 4);
    let rec1 = b"{\"a\": null}";
    let rec2 = b"null";
    for rec in [&rec1[..], &rec2[..]] {
        let mut sink =
            ColumnarProjectSink::new(&plan, &mut proj_batch, &mut state, rec, Some(rec), None, 0);
        parse(rec, &mut sink).unwrap();
    }
    state.finish_batch(&mut proj_batch, None).unwrap();
    assert!(proj_batch.columns[0].is_null(0));
    assert!(!proj_batch.columns[0].is_absent(0));
    assert!(proj_batch.columns[0].is_null(1));
    assert!(!proj_batch.columns[0].is_absent(1));

    // 6. eval_cast preserves absent bitmap, enforces checked bounds, and supports Utf8 -> Int32.
    let mut c_str = ColumnVector::new(
        LogicalType::Utf8,
        ColumnData::StringView {
            views: vec![StringView::new_inline(b"42"), StringView::EMPTY],
            buffers: BufferBackingList::Empty,
        },
    );
    c_str.set_absent(1);
    let cast_batch = VectorBatch {
        columns: vec![
            c_str,
            ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![i64::from(i32::MAX) + 1, 5]),
            ),
        ],
        sel: None,
        raw_len: 2,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let c32 = eval_expr(
        &cast_batch,
        &Expr::cast(Expr::col(0), LogicalType::Int32),
        EvalDialect::Sq,
    )
    .unwrap();
    assert_eq!(c32.slice_row_scalar(0), ScalarValue::Int32(42));
    assert!(c32.is_absent(1));
    assert!(matches!(
        eval_expr(
            &cast_batch,
            &Expr::cast(Expr::col(1), LogicalType::Int32),
            EvalDialect::Sql3vl,
        ),
        Err(EngineError::TypeMismatch(_))
    ));
}

#[test]
fn columnar_uint64_struct_list_dict_keys_and_per_row_variant_meta() {
    use stury::model::columnar::{VariantMeta, hash_numeric_u64};

    // 1. UInt64 end-to-end: Mersenne hash parity, predicate, sort, hash_agg, VM.
    let seed = 0x1234_5678_9abc_def0;
    assert_eq!(hash_numeric_u64(42, seed), hash_numeric_i64(42, seed));
    assert_eq!(hash_numeric_u64(0, seed), hash_numeric_f64(-0.0, seed));
    let ucol = ColumnVector::new(
        LogicalType::UInt64,
        ColumnData::FlatU64(vec![u64::MAX, 10, (i64::MAX as u64) + 1]),
    );
    let mut sel = Vec::new();
    eval_column_predicate(
        &ucol,
        &PredicateOp::Cmp(CmpOp::Gt, ScalarValue::UInt64(i64::MAX as u64)),
        None,
        ucol.len(),
        &mut sel,
    );
    assert_eq!(sel, vec![0, 2]);
    let ubatch = VectorBatch {
        columns: vec![ucol.clone()],
        sel: None,
        raw_len: 3,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let sorted = sort_batches(
        std::slice::from_ref(&ubatch),
        &[SortKey::asc(0)],
        CmpMode::JqTotalOrder,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(
        sorted[0].columns[0].slice_row_scalar(0),
        ScalarValue::UInt64(10)
    );
    assert_eq!(
        sorted[0].columns[0].slice_row_scalar(2),
        ScalarValue::UInt64(u64::MAX)
    );
    let budget = BudgetPool::new(1 << 20, None);
    let (agg, _) = aggregate_batches(
        std::slice::from_ref(&ubatch),
        &[LogicalType::UInt64],
        &AggregateSpec {
            group_by: Vec::new(),
            aggs: vec![AggOp::Min(0), AggOp::Max(0)],
            grouping_sets: Vec::new(),
        },
        &budget,
        7,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(
        agg[0].columns[0].slice_row_scalar(0),
        ScalarValue::UInt64(10)
    );
    assert_eq!(
        agg[0].columns[1].slice_row_scalar(0),
        ScalarValue::UInt64(u64::MAX)
    );

    // 2. Struct & List: compact_by_sel, spill roundtrip, and VM unboxing (Field / Iter).
    let struct_ty = LogicalType::Struct(Arc::from([
        (Box::<str>::from("id"), LogicalType::UInt64),
        (Box::<str>::from("tag"), LogicalType::Utf8),
    ]));
    let s_col = ColumnVector::new(
        struct_ty,
        ColumnData::Struct {
            fields: vec![
                (
                    Box::from("id"),
                    ColumnVector::new(
                        LogicalType::UInt64,
                        ColumnData::FlatU64(vec![100, u64::MAX]),
                    ),
                ),
                (
                    Box::from("tag"),
                    ColumnVector::new(
                        LogicalType::Utf8,
                        ColumnData::StringView {
                            views: vec![
                                StringView::new_inline(b"first"),
                                StringView::new_inline(b"second"),
                            ],
                            buffers: BufferBackingList::Empty,
                        },
                    ),
                ),
            ],
            len: 2,
        },
    );
    let list_ty = LogicalType::List(Box::new(LogicalType::UInt64));
    let l_col = ColumnVector::new(
        list_ty,
        ColumnData::List {
            offsets: vec![0, 2, 3],
            values: Box::new(ColumnVector::new(
                LogicalType::UInt64,
                ColumnData::FlatU64(vec![1, 2, u64::MAX]),
            )),
        },
    );
    let mut nested_batch = VectorBatch {
        columns: vec![s_col, l_col],
        sel: None,
        raw_len: 2,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let mut compacted_nested = nested_batch.clone();
    compacted_nested.apply_selection(vec![1]);
    compacted_nested.compact();
    assert_eq!(
        compacted_nested.columns[0].slice_row_scalar(0),
        nested_batch.columns[0].slice_row_scalar(1)
    );
    assert_eq!(
        compacted_nested.columns[1].slice_row_scalar(0),
        ScalarValue::List(vec![ScalarValue::UInt64(u64::MAX)])
    );
    nested_batch.columns[0] = nested_batch.columns[0].clone().into_owned();
    let rt = nested_batch;

    // VM unboxing of Struct -> Op::Field("id") emits FlatU64!
    let mut store = VmStore::new(b"");
    let h0 = store.from_column_row(&rt.columns[0], 0);
    let h1 = store.from_column_row(&rt.columns[0], 1);
    let prog = JqProgram::new(
        vec![
            Instr::new(Op::LoadInput, 0),
            Instr::new(Op::Field, 0),
            Instr::new(Op::Ret, 0),
        ],
        vec![],
        vec![String::from("id")],
        EvalDialect::Jq2vl,
    );
    let mut vm = VectorVmOperator::from_program(&prog, store);
    vm.push_input(rt, vec![h0, h1]);
    let vm_out = vm.get_output().unwrap().unwrap();
    assert_eq!(vm_out.columns[2].logical_type, LogicalType::UInt64);
    assert_eq!(
        vm_out.columns[2].slice_row_scalar(1),
        ScalarValue::UInt64(u64::MAX)
    );

    // 3. DictKeys::U16 auto-selection + widening to U32 + zero-copy Arc sharing in CoalesceBatches.
    let shared_vals = Arc::new(ColumnVector::new(
        LogicalType::Utf8,
        ColumnData::StringView {
            views: vec![StringView::new_inline(b"x"), StringView::new_inline(b"y")],
            buffers: BufferBackingList::Empty,
        },
    ));
    let d1 = ColumnVector::wrap_dictionary_arc(vec![0, 1], Arc::clone(&shared_vals));
    let d2 = ColumnVector::wrap_dictionary_arc(vec![1, 0], Arc::clone(&shared_vals));
    let merged_d = merge_and_promote(&d1, &d2, NumericDriftMode::StrictExact);
    let ColumnData::Dictionary { keys, values } = &merged_d.data else {
        panic!("expected Dictionary");
    };
    assert!(matches!(keys, DictKeys::U16(_)));
    assert!(Arc::ptr_eq(values, &shared_vals));
    let mut widened = DictKeys::U16(vec![1, 2]);
    widened.push(u32::from(u16::MAX) + 1);
    assert!(matches!(widened, DictKeys::U32(ref v) if v == &[1, 2, 65536]));

    // 4. VariantMeta Shared -> PerRow transition preserves distinct object dicts without rewrite.
    let mut mb1 = VariantMetadataBuilder::new();
    let k1 = mb1.intern(b"first_long_key_name");
    let (m1, r1) = mb1.finish();
    let mut mb2 = VariantMetadataBuilder::new();
    let k2 = mb2.intern(b"second_long_key_name");
    let (m2, r2) = mb2.finish();
    let (mut v1, mut v2, mut o1, mut o2) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    variant_enc::encode_i64(&mut v1, 1);
    variant_enc::encode_i64(&mut v2, 2);
    variant_enc::encode_object(&mut o1, &[(r1[k1 as usize], &v1)]);
    variant_enc::encode_object(&mut o2, &[(r2[k2 as usize], &v2)]);
    let vc1 = VariantColumn::from_parts(
        m1,
        vec![StringView::try_new_inline(&o1).unwrap_or_else(|| StringView::new_outline(&o1, 0, 0))],
        BufferBackingList::One(BufferBacking::from_vec(o1)),
    );
    let vc2 = VariantColumn::from_parts(
        m2,
        vec![StringView::try_new_inline(&o2).unwrap_or_else(|| StringView::new_outline(&o2, 0, 0))],
        BufferBackingList::One(BufferBacking::from_vec(o2)),
    );
    let mut combined = vc1;
    assert!(matches!(combined.metadata, VariantMeta::Shared(_)));
    combined.append(&vc2);
    assert!(matches!(combined.metadata, VariantMeta::PerRow { .. }));
    let Some(VariantRef::Object(obj0)) = combined.value_ref(0) else {
        panic!()
    };
    let Some(VariantRef::Object(obj1)) = combined.value_ref(1) else {
        panic!()
    };
    assert!(matches!(
        obj0.get(b"first_long_key_name"),
        Some(VariantRef::Int64(1))
    ));
    assert!(matches!(
        obj1.get(b"second_long_key_name"),
        Some(VariantRef::Int64(2))
    ));
}

#[test]
fn dual_arena_builtins_path_get_and_multi_chunk_logic_planes() {
    assert_eq!(core::mem::size_of::<DialectConfig>(), 4);
    assert_eq!(core::mem::size_of::<Instr>(), 8);

    // 1. Multi-chunk (> 64 rows) boolean logic across all 3 dialects driven by LogicPlanes.
    let n = 130usize;
    let mut c_a = ColumnVector::new(LogicalType::Bool, ColumnData::FlatBool(vec![0; n]));
    let mut c_b = ColumnVector::new(LogicalType::Bool, ColumnData::FlatBool(vec![0; n]));
    for i in 0..n {
        if let ColumnData::FlatBool(v) = &mut c_a.data {
            v[i] = u8::from(i % 4 == 3);
        }
        if let ColumnData::FlatBool(v) = &mut c_b.data {
            v[i] = u8::from((i / 4) % 4 == 3);
        }
        match i % 4 {
            1 => c_a.set_absent(i),
            2 => c_a.set_null(i),
            _ => {}
        }
        match (i / 4) % 4 {
            1 => c_b.set_absent(i),
            2 => c_b.set_null(i),
            _ => {}
        }
    }
    let logic_batch = VectorBatch {
        columns: vec![c_a, c_b],
        sel: None,
        raw_len: n,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let mut la = ExprArena::new();
    let e_c0 = la.col(ColId(0));
    let e_c1 = la.col(ColId(1));
    let e_and = la.binary(BinaryOp::And, e_c0, e_c1);
    let e_or = la.binary(BinaryOp::Or, e_c0, e_c1);
    let e_not = la.unary(UnaryOp::Not, e_c0);

    for dialect in [EvalDialect::Sql3vl, EvalDialect::Jq2vl, EvalDialect::Sq] {
        let r_and = eval_expr_arena(&logic_batch, &la, e_and, dialect).unwrap();
        let r_or = eval_expr_arena(&logic_batch, &la, e_or, dialect).unwrap();
        let r_not = eval_expr_arena(&logic_batch, &la, e_not, dialect).unwrap();
        let mode = dialect.config().logic;
        for i in 0..n {
            let (at, ak, ap) = match i % 4 {
                0 => (0, 1, 1),
                1 => (0, 0, 0),
                2 => (0, 0, 1),
                _ => (1, 1, 1),
            };
            let (bt, bk, bp) = match (i / 4) % 4 {
                0 => (0, 1, 1),
                1 => (0, 0, 0),
                2 => (0, 0, 1),
                _ => (1, 1, 1),
            };
            let pa = LogicPlanes::from_column_planes(at, ak, ap, mode);
            let pb = LogicPlanes::from_column_planes(bt, bk, bp, mode);
            let exp_and = pa.and(pb);
            let exp_or = pa.or(pb);
            if mode == LogicMode::Sql3vl {
                assert_eq!(r_and.is_null(i), exp_and.k == 0);
                assert_eq!(r_or.is_null(i), exp_or.k == 0);
                assert_eq!(r_not.is_null(i), pa.not().k == 0);
            } else {
                assert_eq!(
                    r_and.slice_row_scalar(i),
                    ScalarValue::Bool(exp_and.to_truthy_mask() == 1)
                );
                assert_eq!(
                    r_or.slice_row_scalar(i),
                    ScalarValue::Bool(exp_or.to_truthy_mask() == 1)
                );
                assert_eq!(
                    r_not.slice_row_scalar(i),
                    ScalarValue::Bool(pa.to_truthy_mask() == 0)
                );
            }
        }
    }

    // 2. PlanArena + ExprArena with BuiltinId (StrLen, Lower, Upper, Abs, Coalesce) + PathGet
    //    over both Struct (zero-copy columnar) and Variant (binary navigation).
    let mut plan = PlanArena::new();
    let sym_user = plan.exprs_mut().intern_sym("user");
    let sym_name = plan.exprs_mut().intern_sym("name");
    let sym_missing = plan.exprs_mut().intern_sym("missing");

    let c_struct = plan.exprs_mut().col(ColId(0));
    let c_var = plan.exprs_mut().col(ColId(1));
    let c_num = plan.exprs_mut().col(ColId(2));
    let c_opt = plan.exprs_mut().col(ColId(3));

    let p_struct = plan.exprs_mut().path_get(c_struct, &[sym_user, sym_name]);
    let p_var = plan.exprs_mut().path_get(c_var, &[sym_user, sym_name]);
    let p_var_miss = plan.exprs_mut().path_get(c_var, &[sym_missing]);
    let b_len = plan.exprs_mut().call(BuiltinId::StrLen, &[p_struct]);
    let b_low = plan.exprs_mut().call(BuiltinId::Lower, &[p_struct]);
    let b_up = plan.exprs_mut().call(BuiltinId::Upper, &[p_var]);
    let b_abs = plan.exprs_mut().call(BuiltinId::Abs, &[c_num]);
    let lit_def = plan.exprs_mut().lit_expr(ScalarValue::Int64(99));
    let b_coal = plan
        .exprs_mut()
        .call(BuiltinId::Coalesce, &[c_opt, lit_def]);

    let proj_ids = vec![
        p_struct, p_var, p_var_miss, b_len, b_low, b_up, b_abs, b_coal,
    ];
    let inner_struct_ty = LogicalType::Struct(Arc::from([("name".into(), LogicalType::Utf8)]));
    let outer_struct_ty =
        LogicalType::Struct(Arc::from([("user".into(), inner_struct_ty.clone())]));
    let in_schema = vec![
        outer_struct_ty.clone(),
        LogicalType::Variant,
        LogicalType::Int64,
        LogicalType::Int64,
    ];
    let out_schema = project_schema_arena(&in_schema, plan.exprs(), &proj_ids).unwrap();
    assert_eq!(
        out_schema,
        vec![
            LogicalType::Utf8,
            LogicalType::Variant,
            LogicalType::Variant,
            LogicalType::Int64,
            LogicalType::Utf8,
            LogicalType::Utf8,
            LogicalType::Int64,
            LogicalType::Int64,
        ]
    );
    let scan = plan.add_node(
        EvalDialect::Sq,
        PlanOp::Scan {
            source: ScanSourceId::Input(0),
            projection: None,
            pushed_predicates: Vec::new(),
        },
        in_schema,
    );
    let proj_node = plan.add_node(
        EvalDialect::Sq,
        PlanOp::Project {
            input: scan,
            exprs: proj_ids.clone(),
        },
        out_schema,
    );
    assert_eq!(plan.root(), Some(proj_node));

    // Build Struct column + Variant column + Int64 columns.
    let name_col = ColumnVector::new(
        LogicalType::Utf8,
        ColumnData::StringView {
            views: vec![
                StringView::new_inline(b"Alice"),
                StringView::new_inline(b"Bob"),
            ],
            buffers: BufferBackingList::Empty,
        },
    );
    let inner_col = ColumnVector::new(
        inner_struct_ty,
        ColumnData::Struct {
            fields: vec![("name".into(), name_col)],
            len: 2,
        },
    );
    let struct_col = ColumnVector::new(
        outer_struct_ty,
        ColumnData::Struct {
            fields: vec![("user".into(), inner_col)],
            len: 2,
        },
    );
    let mut mb = VariantMetadataBuilder::new();
    let ku = mb.intern(b"user");
    let kn = mb.intern(b"name");
    let (vmeta, vrm) = mb.finish();
    let make_var_row = |s: &[u8]| {
        let (mut vs, mut inner, mut outer) = (Vec::new(), Vec::new(), Vec::new());
        variant_enc::encode_str(&mut vs, s);
        variant_enc::encode_object(&mut inner, &[(vrm[kn as usize], &vs)]);
        variant_enc::encode_object(&mut outer, &[(vrm[ku as usize], &inner)]);
        outer
    };
    let r0 = make_var_row(b"ada");
    let r1 = make_var_row(b"grace");
    let mut vpack = Vec::new();
    let sv0 = StringView::new_outline(&r0, 0, 0);
    vpack.extend_from_slice(&r0);
    let sv1 = StringView::new_outline(&r1, 0, vpack.len() as u32);
    vpack.extend_from_slice(&r1);
    let var_col = ColumnVector::new(
        LogicalType::Variant,
        ColumnData::Variant(Box::new(VariantColumn::from_parts(
            vmeta,
            vec![sv0, sv1],
            BufferBackingList::One(BufferBacking::from_vec(vpack)),
        ))),
    );
    let num_col = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![-42, 7]));
    let mut opt_col = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![0, 55]));
    opt_col.set_null(0);
    let batch = VectorBatch {
        columns: vec![struct_col, var_col, num_col, opt_col],
        sel: None,
        raw_len: 2,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };

    let out = apply_project_arena(&batch, plan.exprs(), &proj_ids, EvalDialect::Sq).unwrap();
    assert_eq!(
        out.columns[0].slice_row_scalar(0),
        ScalarValue::Utf8("Alice".into())
    );
    assert_eq!(
        out.columns[1].slice_row_scalar(1),
        ScalarValue::Utf8("grace".into())
    );
    assert!(out.columns[2].is_absent(0));
    assert_eq!(out.columns[3].slice_row_scalar(0), ScalarValue::Int64(5));
    assert_eq!(
        out.columns[4].slice_row_scalar(0),
        ScalarValue::Utf8("alice".into())
    );
    assert_eq!(
        out.columns[5].slice_row_scalar(1),
        ScalarValue::Utf8("GRACE".into())
    );
    assert_eq!(out.columns[6].slice_row_scalar(0), ScalarValue::Int64(42));
    assert_eq!(out.columns[7].slice_row_scalar(0), ScalarValue::Int64(99));
    assert_eq!(out.columns[7].slice_row_scalar(1), ScalarValue::Int64(55));

    // Filter using arena BuiltinId::StrLen > 3 keeps only "Alice".
    let mut f_batch = batch.clone();
    let lit3 = plan.exprs_mut().lit_expr(ScalarValue::Int64(3));
    let pred = plan.exprs_mut().binary(BinaryOp::Gt, b_len, lit3);
    let mut scratch = Vec::new();
    apply_filter_arena(
        &mut f_batch,
        plan.exprs(),
        pred,
        EvalDialect::Sql3vl,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(f_batch.len(), 1);
}

#[test]
fn jqvm_reduce_foreach_path_locals_schema_drift_passthrough_cancel_and_tree_tape() {
    // 1. Reduce over `.[]` (`AccInit`/`AccStep`/`AccLoad` + `StoreLocal`/`LoadLocal` surviving BACKTRACK).
    let reduce_prog = JqProgram::new(
        vec![
            Instr::new(Op::PushConst, 0),                             // 0: 0
            Instr::with_reg(Op::AccInit, 0, 0),                       // 1: acc[0] = 0
            Instr::new(Op::LoadInput, 0),                             // 2: push input array
            Instr::new(Op::Comma, 11),                                // 3: on exhaust -> PC 11
            Instr::new(Op::Iter, 0),                                  // 4: emit elem
            Instr::with_reg(Op::StoreLocal, 0, 0),                    // 5: $x = elem
            Instr::with_reg(Op::AccLoad, 0, 0),                       // 6: push acc[0]
            Instr::with_reg(Op::LoadLocal, 0, 0),                     // 7: push $x
            Instr::new(Op::Add, 0),                                   // 8: acc[0] + $x
            Instr::with_flags(Op::AccStep, ACC_STEP_BACKTRACK, 0, 0), // 9: acc[0] = sum; backtrack!
            Instr::new(Op::Jump, 11),                                 // 10: unreachable
            Instr::with_reg(Op::AccLoad, 0, 0),                       // 11: push final acc[0]
            Instr::new(Op::Ret, 0),                                   // 12: yield 15
        ],
        vec![ScalarValue::Int64(0)],
        vec![],
        EvalDialect::Jq2vl,
    );
    let mut st_red = VmStore::new(b"");
    let arr = st_red.alloc_array(vec![
        ValueHandle::from_i64(1),
        ValueHandle::from_i64(2),
        ValueHandle::from_i64(3),
        ValueHandle::from_i64(4),
        ValueHandle::from_i64(5),
    ]);
    let mut vm_red = VectorVmOperator::from_program(&reduce_prog, st_red);
    vm_red.push_input(one_row_batch(vec![col_i64_valid(0)]), vec![arr]);
    let out_red = vm_red.get_output().unwrap().unwrap();
    assert_eq!(out_red.len(), 1);
    assert_eq!(
        out_red.columns[1].slice_row_scalar(0),
        ScalarValue::Int64(15)
    );

    // 2. Foreach running totals (`AccStep` without ACC_STEP_BACKTRACK yields every step!).
    let foreach_prog = JqProgram::new(
        vec![
            Instr::new(Op::PushConst, 0),            // 0: 0
            Instr::with_reg(Op::AccInit, 0, 0),      // 1: acc[0] = 0
            Instr::new(Op::LoadInput, 0),            // 2: input array
            Instr::new(Op::Iter, 0),                 // 3: elem
            Instr::with_reg(Op::AccLoad, 0, 0),      // 4: acc[0]
            Instr::new(Op::Add, 0),                  // 5: elem + acc[0]
            Instr::with_flags(Op::AccStep, 0, 0, 0), // 6: store acc[0] (keep going)
            Instr::with_reg(Op::AccLoad, 0, 0),      // 7: push updated acc[0]
            Instr::new(Op::Ret, 0),                  // 8: yield running sum
        ],
        vec![ScalarValue::Int64(0)],
        vec![],
        EvalDialect::Jq2vl,
    );
    let mut st_fe = VmStore::new(b"");
    let arr_fe = st_fe.alloc_array(vec![
        ValueHandle::from_i64(10),
        ValueHandle::from_i64(20),
        ValueHandle::from_i64(30),
    ]);
    let mut vm_fe = VectorVmOperator::from_program(&foreach_prog, st_fe);
    vm_fe.push_input(one_row_batch(vec![col_i64_valid(0)]), vec![arr_fe]);
    let out_fe = vm_fe.get_output().unwrap().unwrap();
    assert_eq!(out_fe.len(), 3);
    let fe_vals: Vec<_> = (0..3)
        .map(|r| out_fe.columns[1].slice_row_scalar(r))
        .collect();
    assert_eq!(
        fe_vals,
        vec![
            ScalarValue::Int64(10),
            ScalarValue::Int64(30),
            ScalarValue::Int64(60),
        ]
    );

    // 3. PathBegin / PathEnd across forks: `path(.items[] | .val)` over a zero-copy TreeTape!
    let json_src = br#"{"items":[{"val":10,"tag":"a"},{"val":25,"tag":"b"},{"val":5,"tag":"c"}]}"#;
    let tape = json_build(json_src).unwrap();
    let path_prog = JqProgram::new(
        vec![
            Instr::new(Op::PathBegin, 0),
            Instr::new(Op::LoadInput, 0),
            Instr::new(Op::Field, 0), // "items"
            Instr::new(Op::Iter, 0),  // 0, 1, 2
            Instr::new(Op::Field, 1), // "val"
            Instr::new(Op::PathEnd, 0),
            Instr::new(Op::Ret, 0),
        ],
        vec![],
        vec![String::from("items"), String::from("val")],
        EvalDialect::Jq2vl,
    );
    let mut st_path = VmStore::new(json_src);
    let tid = st_path.attach_tape(&tape);
    let mut vm_path = VectorVmOperator::from_program(&path_prog, st_path);
    vm_path.push_input(
        one_row_batch(vec![col_i64_valid(0)]),
        vec![ValueHandle::from_tree_node(tid, 0)],
    );
    let out_path = vm_path.get_output().unwrap().unwrap();
    assert_eq!(out_path.len(), 3);
    let ColumnData::Variant(vc_p) = &out_path.columns[1].data else {
        panic!("expected Variant path arrays");
    };
    for idx in 0..3usize {
        let Some(VariantRef::Array(a)) = vc_p.value_ref(idx) else {
            panic!("expected Array path");
        };
        assert_eq!(a.len(), 3);
        assert!(matches!(a.get(0), Some(VariantRef::Str(b"items"))));
        assert!(matches!(a.get(1), Some(VariantRef::Int64(v)) if v == idx as i64));
        assert!(matches!(a.get(2), Some(VariantRef::Str(b"val"))));
    }

    // 4. Zero-copy TreeTape traversal (`Field`, `Iter`, `Gt`, `Select`, `Add`, `Ret`) allocates
    //    ZERO container slots in `ValueArena`!
    let tree_query = JqProgram::new(
        vec![
            Instr::new(Op::LoadInput, 0),
            Instr::new(Op::Field, 0), // .items
            Instr::new(Op::Iter, 0),  // .[]
            Instr::new(Op::Field, 1), // .val
            Instr::new(Op::Dup, 0),
            Instr::new(Op::PushConst, 0), // 7
            Instr::new(Op::Gt, 0),        // .val > 7
            Instr::new(Op::Select, 0),
            Instr::new(Op::PushConst, 1), // 100
            Instr::new(Op::Add, 0),       // .val + 100
            Instr::new(Op::Ret, 0),
        ],
        vec![ScalarValue::Int64(7), ScalarValue::Int64(100)],
        vec![String::from("items"), String::from("val")],
        EvalDialect::Jq2vl,
    );
    let mut st_tree = VmStore::new(json_src);
    let tid2 = st_tree.attach_tape(&tape);
    let mut vm_tree = VectorVmOperator::from_program(&tree_query, st_tree);
    vm_tree.push_input(
        one_row_batch(vec![col_i64_valid(0)]),
        vec![ValueHandle::from_tree_node(tid2, 0)],
    );
    let out_tree = vm_tree.get_output().unwrap().unwrap();
    assert!(
        vm_tree.store.arena.is_empty(),
        "TreeTape traversal must not clone DOM containers into ValueArena"
    );
    assert_eq!(out_tree.columns[1].logical_type, LogicalType::Int64);
    assert_eq!(out_tree.len(), 2);
    assert_eq!(
        out_tree.columns[1].slice_row_scalar(0),
        ScalarValue::Int64(110)
    );
    assert_eq!(
        out_tree.columns[1].slice_row_scalar(1),
        ScalarValue::Int64(125)
    );

    // Also verify direct TreeNode container materialization -> VariantColumn without ValueArena clone.
    let tree_obj_prog = JqProgram::new(
        vec![
            Instr::new(Op::LoadInput, 0),
            Instr::new(Op::Field, 0),
            Instr::new(Op::Iter, 0),
            Instr::new(Op::Ret, 0),
        ],
        vec![],
        vec![String::from("items")],
        EvalDialect::Jq2vl,
    );
    let mut st_tobj = VmStore::new(json_src);
    let tid3 = st_tobj.attach_tape(&tape);
    let mut vm_tobj = VectorVmOperator::from_program(&tree_obj_prog, st_tobj);
    vm_tobj.push_input(
        one_row_batch(vec![col_i64_valid(0)]),
        vec![ValueHandle::from_tree_node(tid3, 0)],
    );
    let out_tobj = vm_tobj.get_output().unwrap().unwrap();
    assert!(vm_tobj.store.arena.is_empty());
    let ColumnData::Variant(vc_tobj) = &out_tobj.columns[1].data else {
        panic!("expected Variant objects from TreeNode");
    };
    let Some(VariantRef::Object(item1)) = vc_tobj.value_ref(1) else {
        panic!()
    };
    assert!(matches!(item1.get(b"val"), Some(VariantRef::Int64(25))));
    assert!(matches!(item1.get(b"tag"), Some(VariantRef::Str(b"b"))));

    // 5. Schema-drift fix + passthrough_cols across mixed-type batches into Collect, Sort, HashAgg.
    let make_var_batch = |vals: &[ScalarValue], ids: &[i64], scores: &[i64], seq: u64| {
        let mut vc = VariantColumn::with_capacity(vals.len());
        let mut pack = Vec::new();
        for (i, v) in vals.iter().enumerate() {
            let mut raw = Vec::new();
            variant_enc::encode_scalar(&mut raw, v);
            vc.metadata.push_row_meta(i, &VARIANT_EMPTY_METADATA);
            let sv = StringView::try_new_inline(&raw).unwrap_or_else(|| {
                let off = pack.len() as u32;
                pack.extend_from_slice(&raw);
                StringView::new_outline(&raw, 0, off)
            });
            vc.values.push(sv);
        }
        if !pack.is_empty() {
            let _ = vc.buffers.push(BufferBacking::from_vec(pack));
        }
        VectorBatch {
            columns: vec![
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(ids.to_vec())),
                ColumnVector::new(LogicalType::Variant, ColumnData::Variant(Box::new(vc))),
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(scores.to_vec())),
            ],
            sel: None,
            raw_len: vals.len(),
            batch_seq: seq,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        }
    };
    let mixed_batches = vec![
        make_var_batch(
            &[ScalarValue::Int64(10), ScalarValue::Int64(20)],
            &[1, 2],
            &[100, 200],
            0,
        ),
        make_var_batch(
            &[
                ScalarValue::Utf8("alpha".into()),
                ScalarValue::Utf8("beta".into()),
            ],
            &[1, 2],
            &[300, 400],
            1,
        ),
        make_var_batch(&[ScalarValue::Null], &[1], &[500], 2),
    ];
    let pinned_prog = Arc::new(
        JqProgram::new(
            vec![Instr::new(Op::LoadInput, 0), Instr::new(Op::Ret, 0)],
            vec![],
            vec![],
            EvalDialect::Jq2vl,
        )
        .with_output_type(LogicalType::Variant)
        .with_passthrough_cols(vec![0, 2]),
    );
    // Collect: exact 3 columns ([col0, col2, Variant_vm_out]) with zero schema drift!
    let p1 = Arc::clone(&pinned_prog);
    let (collected, _) = PipelineGraph::new()
        .with_dialect(EvalDialect::Jq2vl)
        .with_operator_factory(Arc::new(move || Box::new(VmPushOp::new(&p1, 1))))
        .with_sink(Sink::Collect)
        .execute(
            &BatchSliceSource::from_batches(&mixed_batches),
            &InlineExecutor,
            &NeverCancel,
            &NoopClock,
        )
        .unwrap();
    assert_eq!(collected.len(), 3);
    for b in &collected {
        assert_eq!(b.columns.len(), 3, "passthrough_cols=[0, 2] + 1 VM col");
        assert!(matches!(
            &b.columns[0].logical_type,
            LogicalType::Dict { value_type, .. } if **value_type == LogicalType::Int64
        ));
        assert!(matches!(
            &b.columns[1].logical_type,
            LogicalType::Dict { value_type, .. } if **value_type == LogicalType::Int64
        ));
        assert_eq!(b.columns[2].logical_type, LogicalType::Variant);
    }

    // Sort on the Variant VM output column across mixed batches succeeds without schema drift!
    let p2 = Arc::clone(&pinned_prog);
    let (sorted, _) = PipelineGraph::new()
        .with_dialect(EvalDialect::Jq2vl)
        .with_operator_factory(Arc::new(move || Box::new(VmPushOp::new(&p2, 1))))
        .with_sink(Sink::Sort(vec![SortKey::asc(2)]))
        .execute(
            &BatchSliceSource::from_batches(&mixed_batches),
            &InlineExecutor,
            &NeverCancel,
            &NoopClock,
        )
        .unwrap();
    let sorted_vals: Vec<_> = sorted
        .iter()
        .flat_map(|b| (0..b.len()).map(|r| b.columns[2].slice_row_scalar(r)))
        .collect();
    assert_eq!(
        sorted_vals,
        vec![
            ScalarValue::Null,
            ScalarValue::Int64(10),
            ScalarValue::Int64(20),
            ScalarValue::Utf8("alpha".into()),
            ScalarValue::Utf8("beta".into()),
        ]
    );

    // HashAgg grouped by passthrough col 0 counting VM Variant output column!
    let p3 = Arc::clone(&pinned_prog);
    let (agged, _) = PipelineGraph::new()
        .with_dialect(EvalDialect::Jq2vl)
        .with_operator_factory(Arc::new(move || Box::new(VmPushOp::new(&p3, 1))))
        .with_sink(Sink::HashAggregate(AggregateSpec {
            group_by: vec![0],
            aggs: vec![AggOp::CountStar, AggOp::Count(2), AggOp::Sum(1)],
            grouping_sets: Vec::new(),
        }))
        .execute(
            &BatchSliceSource::from_batches(&mixed_batches),
            &InlineExecutor,
            &NeverCancel,
            &NoopClock,
        )
        .unwrap();
    let total_groups: usize = agged.iter().map(VectorBatch::len).sum();
    assert_eq!(total_groups, 2);

    // Unpinned program rejects cross-batch schema drift instead of corrupting downstream sinks.
    let unpinned = JqProgram::new(
        vec![Instr::new(Op::LoadInput, 0), Instr::new(Op::Ret, 0)],
        vec![],
        vec![],
        EvalDialect::Jq2vl,
    );
    let mut vm_drift = VectorVmOperator::from_program(&unpinned, VmStore::new(b""));
    vm_drift.push_input(
        one_row_batch(vec![col_i64_valid(1)]),
        vec![ValueHandle::from_i64(7)],
    );
    assert_eq!(
        vm_drift.get_output().unwrap().unwrap().columns[1].logical_type,
        LogicalType::Int64
    );
    let s_h = vm_drift.store.alloc_owned_str(b"drift");
    vm_drift.push_input(one_row_batch(vec![col_i64_valid(2)]), vec![s_h]);
    assert!(matches!(
        vm_drift.get_output(),
        Err(EngineError::TypeMismatch(_))
    ));

    // 6. Cooperative CancelToken / StageCancel stops runaway VM generator promptly.
    let runaway = JqProgram::new(
        vec![Instr::new(Op::Jump, 0)],
        vec![],
        vec![],
        EvalDialect::Jq2vl,
    );
    let cancel = Arc::new(StageCancel::new());
    cancel.cancel();
    let mut vm_runaway = VmPushOp::new(&runaway, 0).with_cancel(Arc::clone(&cancel) as _);
    let mut out_opt = None;
    assert_eq!(
        vm_runaway.execute(Some(one_row_batch(vec![col_i64_valid(1)])), &mut out_opt),
        Err(EngineError::Cancelled)
    );
    // Also verify PipelineGraph cancels runaway VmPushOp through combined CancelToken.
    let rw_arc = Arc::new(runaway);
    let one_b = vec![one_row_batch(vec![col_i64_valid(1)])];
    let err = PipelineGraph::new()
        .with_operator_factory(Arc::new(move || Box::new(VmPushOp::new(&rw_arc, 0))))
        .with_sink(Sink::Collect)
        .execute(
            &BatchSliceSource::from_batches(&one_b),
            &InlineExecutor,
            cancel.as_ref(),
            &NoopClock,
        )
        .unwrap_err();
    assert_eq!(err, EngineError::Cancelled);
}
