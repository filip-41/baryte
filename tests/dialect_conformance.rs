//! Conformance test suite driving `stury` engine, VM, columnar, and JSON projection paths:
//! - `eval_expr` / `apply_filter` / `VectorVmOperator` 3-dialect (`Sql3vl`, `Jq2vl`, `Sq`) matrix
//! - 4-state `PlanarState` lattice operations, `ArrowValidity`, stale-error clearing
//! - `DenseUnionData` / `merge_and_promote`, Mersenne `P = 2^61 - 1` boundaries & unified hashing
//! - `ColumnarProjectSink` (`Duplicates::First`/`Last`, `pending_decode` overwrite/reset, non-scalar
//!   leaf & mismatched scalar drift/outlier, >64 cols, `ProjectionPlan::compile` duplicate/prefix rejection)
//! - `NdjsonSource` / `NdjsonReadAtSource` inside `Pipeline` + BOM/RFC7464/tight-budget adversarial tests
//! - `CoalesceBatches` (`Dictionary + Dictionary`, `FlatBool + FlatI64`, `Constant + Constant`, `ErrorVector`)
//! - `JqVm` (`VectorVmOperator` / `VmStore`) 3-chunk dirty-old-slot detach, mid-batch compaction of
//!   all live roots, step/depth/OOB safety, `ArenaObj` iteration, `Sq` `Op::Select`, `Jq2vl` `Op::Gt`
//! - Generic arena-indexed `PlanGraph<PlanOp>` DAG

#![cfg(all(feature = "std", feature = "fmt-json", feature = "engine-vec"))]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use stury::engine::vm::{ForkFrame, VectorVmOperator, VmStore};
use stury::engine::{
    BudgetPool, CoalesceBatches, EngineConfig, EngineError, NdjsonMorselSource,
    NdjsonReadAtMorselSource, Pipeline, Sink, apply_filter, eval_expr,
};
use stury::formats::json::{
    ColSpec, ColumnarProjectSink, ColumnarProjectState, Duplicates, Framing, NdjsonReadAtSource,
    NdjsonScanOptions, NdjsonSource, ParseOptions, ProjectionPlan, parse,
};
use stury::host::{InlineExecutor, NeverCancel, NoopClock, OwnedReadAt, ReadAt};
use stury::ir::{
    AggOp, AggregateSpec, BinaryOp, CmpMode, EvalDialect, Expr, Instr, JqProgram, Op, PlanGraph,
    PlanOp, ScanSourceId, SortKey, UnaryOp, extract_scan_predicates_for, on_backtrack,
};
use stury::model::columnar::hash::{hash_col_row, hash_scalar};
use stury::model::columnar::{
    ArrowValidity, BATCH_SIZE, BudgetAccount, BufferBacking, BufferTable, CmpOp, ColumnData,
    ColumnVector, DenseUnionData, EvalErrorCode, LogicalType, NumericDriftMode, PlanarState,
    PredicateOp, ScalarValue, State4, StringView, UNION_MAX_TYPED_CHILDREN,
    UNION_TAG_BINARY_OVERFLOW, VectorBatch, eval_column_predicate, hash_numeric_decimal128,
    hash_numeric_f64, hash_numeric_i64, merge_and_promote, mersenne_residue_decimal128,
    mersenne_residue_f64, mersenne_residue_i64,
};
use stury::model::{SourceErrorKind, ValueHandle, ValueTag};

fn one_row_batch(cols: Vec<ColumnVector>) -> VectorBatch<'static> {
    VectorBatch {
        columns: cols,
        buffers: Vec::new(),
        sel: None,
        raw_len: 1,
        batch_seq: 0,
        outlier_mask: None,
    }
}

fn col_i64_state(v: i64, st: State4) -> ColumnVector {
    let mut ps = PlanarState::all_valid(1);
    if st == State4::Error {
        ps.set_error(0, EvalErrorCode::DivisionByZero);
    } else {
        ps.set(0, st);
    }
    ColumnVector::with_state(LogicalType::Int64, ColumnData::FlatI64(vec![v]), ps)
}

fn col_bool_state(v: bool, st: State4) -> ColumnVector {
    let mut ps = PlanarState::all_valid(1);
    if st == State4::Error {
        ps.set_error(0, EvalErrorCode::DivisionByZero);
    } else {
        ps.set(0, st);
    }
    ColumnVector::with_state(
        LogicalType::Bool,
        ColumnData::FlatBool(vec![u8::from(v)]),
        ps,
    )
}

fn col_f64(v: f64) -> ColumnVector {
    ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(vec![v]))
}

// ============================================================================
// 1. REAL Engine & VM 3-Dialect Conformance Matrix (Sql3vl / Jq2vl / Sq)
// ============================================================================

#[test]
fn real_engine_three_dialect_matrix_and_planar_error_absent_semantics() {
    // 1. Comparisons with Null, Absent, Error across Sql3vl, Jq2vl, Sq via REAL `eval_expr`!
    let batch_null_absent_err = VectorBatch {
        columns: vec![
            ColumnVector::with_state(LogicalType::Int64, ColumnData::FlatI64(vec![0, 0, 0, 1]), {
                let mut s = PlanarState::from_states(&[
                    State4::Absent,
                    State4::Null,
                    State4::Error,
                    State4::Valid,
                ]);
                s.set_error(2, EvalErrorCode::DivisionByZero);
                s
            }),
            ColumnVector::with_state(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![0, 0, 1, 1]),
                PlanarState::from_states(&[
                    State4::Null,
                    State4::Null,
                    State4::Valid,
                    State4::Valid,
                ]),
            ),
        ],
        buffers: Vec::new(),
        sel: None,
        raw_len: 4,
        batch_seq: 0,
        outlier_mask: None,
    };

    let eq_01 = Expr::binary(BinaryOp::Eq, Expr::col(0), Expr::col(1));
    let ne_01 = Expr::binary(BinaryOp::Ne, Expr::col(0), Expr::col(1));
    let lt_01 = Expr::binary(BinaryOp::Lt, Expr::col(0), Expr::col(1));
    let add_01 = Expr::binary(BinaryOp::Add, Expr::col(0), Expr::col(1));

    // --- Sql3vl ---
    let (sql_eq, _) = eval_expr(&batch_null_absent_err, &eq_01, EvalDialect::Sql3vl).unwrap();
    assert_eq!(sql_eq.state_at(0), State4::Null); // Absent == Null -> Null
    assert_eq!(sql_eq.state_at(1), State4::Null); // Null == Null -> Null
    assert_eq!(sql_eq.state_at(2), State4::Error); // Error NEVER becomes Valid!
    assert_eq!(
        sql_eq.state().error_at(2),
        Some(EvalErrorCode::DivisionByZero)
    );
    assert_eq!(sql_eq.slice_row_scalar(3, &[]), ScalarValue::Bool(true));

    let (sql_add, _) = eval_expr(&batch_null_absent_err, &add_01, EvalDialect::Sql3vl).unwrap();
    assert_eq!(sql_add.state_at(0), State4::Null);
    assert_eq!(sql_add.state_at(1), State4::Null);
    assert_eq!(sql_add.state_at(2), State4::Error);
    assert_eq!(sql_add.slice_row_scalar(3, &[]), ScalarValue::Int64(2));

    // --- Jq2vl ---
    let (jq_eq, _) = eval_expr(&batch_null_absent_err, &eq_01, EvalDialect::Jq2vl).unwrap();
    assert_eq!(jq_eq.slice_row_scalar(0, &[]), ScalarValue::Bool(true)); // Absent == Null -> true
    assert_eq!(jq_eq.slice_row_scalar(1, &[]), ScalarValue::Bool(true)); // Null == Null -> true
    assert_eq!(jq_eq.state_at(2), State4::Error); // Error propagates!
    assert_eq!(jq_eq.slice_row_scalar(3, &[]), ScalarValue::Bool(true));

    let (jq_add, _) = eval_expr(&batch_null_absent_err, &add_01, EvalDialect::Jq2vl).unwrap();
    assert_eq!(jq_add.state_at(2), State4::Error);
    assert_eq!(jq_add.slice_row_scalar(3, &[]), ScalarValue::Int64(2));
    // Jq2vl `1 + null == 1`
    let b_jq_add = one_row_batch(vec![
        col_i64_state(7, State4::Valid),
        col_i64_state(0, State4::Null),
    ]);
    let (r_jq_add, _) = eval_expr(&b_jq_add, &add_01, EvalDialect::Jq2vl).unwrap();
    assert_eq!(r_jq_add.slice_row_scalar(0, &[]), ScalarValue::Int64(7));

    // --- Sq ---
    let (sq_eq, _) = eval_expr(&batch_null_absent_err, &eq_01, EvalDialect::Sq).unwrap();
    assert_eq!(sq_eq.slice_row_scalar(0, &[]), ScalarValue::Bool(false)); // Absent == Null -> false
    assert_eq!(sq_eq.slice_row_scalar(1, &[]), ScalarValue::Bool(true)); // Null == Null -> true
    assert_eq!(sq_eq.state_at(2), State4::Error); // Error stays Error
    assert_eq!(sq_eq.slice_row_scalar(3, &[]), ScalarValue::Bool(true));

    let (sq_ne, _) = eval_expr(&batch_null_absent_err, &ne_01, EvalDialect::Sq).unwrap();
    assert_eq!(sq_ne.slice_row_scalar(0, &[]), ScalarValue::Bool(true)); // Absent != Null -> true
    assert_eq!(sq_ne.slice_row_scalar(1, &[]), ScalarValue::Bool(false));

    let (sq_lt, _) = eval_expr(&batch_null_absent_err, &lt_01, EvalDialect::Sq).unwrap();
    assert_eq!(sq_lt.state_at(0), State4::Error);
    assert_eq!(
        sq_lt.state().error_at(0),
        Some(EvalErrorCode::AbsentInStrictOp)
    );
    assert_eq!(sq_lt.slice_row_scalar(1, &[]), ScalarValue::Bool(false)); // Null < Null -> false
    assert_eq!(sq_lt.state_at(2), State4::Error);

    let (sq_add, _) = eval_expr(&batch_null_absent_err, &add_01, EvalDialect::Sq).unwrap();
    assert_eq!(sq_add.state_at(0), State4::Error);
    assert_eq!(
        sq_add.state().error_at(0),
        Some(EvalErrorCode::AbsentInStrictOp)
    );
    assert_eq!(sq_add.state_at(1), State4::Null);
    assert_eq!(sq_add.state_at(2), State4::Error);

    // 2. Boolean logic (`And`/`Or`/`Not`) with Error, Null, Absent across all 3 dialects!
    let b_logic = one_row_batch(vec![
        col_bool_state(false, State4::Valid),
        col_bool_state(true, State4::Error),
        col_bool_state(false, State4::Null),
    ]);
    let and_01 = Expr::binary(BinaryOp::And, Expr::col(0), Expr::col(1));
    let and_20 = Expr::binary(BinaryOp::And, Expr::col(2), Expr::col(0));
    let not_2 = Expr::unary(UnaryOp::Not, Expr::col(2));
    // Sql3vl: Error dominates in `And`; `Null AND false -> false`; `NOT Null -> Null`.
    let (r, _) = eval_expr(&b_logic, &and_01, EvalDialect::Sql3vl).unwrap();
    assert_eq!(r.state_at(0), State4::Error);
    let (r, _) = eval_expr(&b_logic, &and_20, EvalDialect::Sql3vl).unwrap();
    assert_eq!(r.slice_row_scalar(0, &[]), ScalarValue::Bool(false));
    let (r, _) = eval_expr(&b_logic, &not_2, EvalDialect::Sql3vl).unwrap();
    assert_eq!(r.state_at(0), State4::Null);

    // Jq2vl: `false AND Error -> false` (short-circuit), `NOT Null -> true`, `NOT 0 -> false`.
    let (r, _) = eval_expr(&b_logic, &and_01, EvalDialect::Jq2vl).unwrap();
    assert_eq!(r.slice_row_scalar(0, &[]), ScalarValue::Bool(false));
    let (r, _) = eval_expr(&b_logic, &not_2, EvalDialect::Jq2vl).unwrap();
    assert_eq!(r.slice_row_scalar(0, &[]), ScalarValue::Bool(true));
    let b_int0 = one_row_batch(vec![col_i64_state(0, State4::Valid)]);
    let not_0 = Expr::unary(UnaryOp::Not, Expr::col(0));
    let (r, _) = eval_expr(&b_int0, &not_0, EvalDialect::Jq2vl).unwrap();
    assert_eq!(r.slice_row_scalar(0, &[]), ScalarValue::Bool(false));
    // Sq: `NOT 0` -> TypeMismatch; `NOT Null` -> true!
    assert!(matches!(
        eval_expr(&b_int0, &not_0, EvalDialect::Sq),
        Err(EngineError::TypeMismatch(_))
    ));
    let (r, _) = eval_expr(&b_logic, &not_2, EvalDialect::Sq).unwrap();
    assert_eq!(r.slice_row_scalar(0, &[]), ScalarValue::Bool(true));

    // 3. Exact cross-type `Int64` vs `Float64` above 2^53 in `eval_expr`!
    let b_big = one_row_batch(vec![
        col_i64_state((1i64 << 53) + 1, State4::Valid),
        col_f64((1i64 << 53) as f64),
    ]);
    for d in [EvalDialect::Sql3vl, EvalDialect::Jq2vl, EvalDialect::Sq] {
        let (r, _) = eval_expr(&b_big, &eq_01, d).unwrap();
        assert_eq!(
            r.slice_row_scalar(0, &[]),
            ScalarValue::Bool(false),
            "{d:?}"
        );
    }

    // 4. Division by zero across dialects: Sql3vl/Jq2vl error on int div0, Sq safe-returns Null.
    let b_div0 = one_row_batch(vec![
        col_i64_state(10, State4::Valid),
        col_i64_state(0, State4::Valid),
    ]);
    let div_01 = Expr::binary(BinaryOp::Div, Expr::col(0), Expr::col(1));
    assert_eq!(
        eval_expr(&b_div0, &div_01, EvalDialect::Sql3vl).unwrap_err(),
        EngineError::DivisionByZero
    );
    assert_eq!(
        eval_expr(&b_div0, &div_01, EvalDialect::Jq2vl).unwrap_err(),
        EngineError::DivisionByZero
    );
    let (sq_div, _) = eval_expr(&b_div0, &div_01, EvalDialect::Sq).unwrap();
    assert_eq!(sq_div.state_at(0), State4::Null);

    // 5. `apply_filter` on `Variant(Bool(false))`, `ScalarValue::Absent`, and
    //    `outlier_mask` preservation under `Jq2vl` / `Sq`!
    let mut union = DenseUnionData::with_capacity(3);
    union.children.push(ColumnVector::new(
        LogicalType::Bool,
        ColumnData::FlatBool(vec![0, 1]),
    ));
    union.children.push(ColumnVector::new(
        LogicalType::Int64,
        ColumnData::FlatI64(vec![0]),
    ));
    union.tags = vec![0, 0, 1];
    union.offsets = vec![0, 1, 0];
    let mut b_var = VectorBatch {
        columns: vec![ColumnVector::new(
            LogicalType::Variant,
            ColumnData::Variant(Box::new(union)),
        )],
        buffers: Vec::new(),
        sel: None,
        raw_len: 3,
        batch_seq: 0,
        outlier_mask: None,
    };
    let mut scratch = Vec::new();
    apply_filter(&mut b_var, &Expr::col(0), EvalDialect::Jq2vl, &mut scratch).unwrap();
    // Row 0 = Variant(Bool(false)) MUST be filtered out; rows 1 (true) & 2 (Int64(0)) survive!
    assert_eq!(b_var.len(), 2);
    let phys0 = b_var.sel.as_ref().map_or(0, |s| s[0] as usize);
    let phys1 = b_var.sel.as_ref().map_or(1, |s| s[1] as usize);
    assert_eq!(
        b_var.columns[0].slice_row_scalar(phys0, &[]),
        ScalarValue::Bool(true)
    );
    assert_eq!(
        b_var.columns[0].slice_row_scalar(phys1, &[]),
        ScalarValue::Int64(0)
    );

    // ScalarValue::Absent constant filter MUST be falsy (0 rows kept) under Jq2vl and Sq!
    for d in [EvalDialect::Jq2vl, EvalDialect::Sq] {
        let mut b_abs = one_row_batch(vec![col_i64_state(1, State4::Valid)]);
        apply_filter(&mut b_abs, &Expr::lit(ScalarValue::Absent), d, &mut scratch).unwrap();
        assert_eq!(b_abs.len(), 0, "Absent must be falsy under {d:?}");
    }

    // Batch with outlier_mask: pushed predicate MUST NOT drop outlier row under Jq2vl / Sq!
    for d in [EvalDialect::Jq2vl, EvalDialect::Sq] {
        let mut b_out = VectorBatch {
            columns: vec![ColumnVector::with_state(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![1, 100, 0]),
                PlanarState::from_states(&[State4::Valid, State4::Valid, State4::Absent]),
            )],
            buffers: Vec::new(),
            sel: None,
            raw_len: 3,
            batch_seq: 0,
            outlier_mask: None,
        };
        b_out.mark_outlier(2);
        let pred = Expr::binary(
            BinaryOp::Gt,
            Expr::col(0),
            Expr::lit(ScalarValue::Int64(50)),
        );
        apply_filter(&mut b_out, &pred, d, &mut scratch).unwrap();
        // Row 1 (100 > 50) AND outlier row 2 MUST both survive!
        assert_eq!(b_out.len(), 2, "outlier row must survive under {d:?}");
        assert!(b_out.has_outliers());
    }
}

// ============================================================================
// 2. PlanarState, ArrowValidity & Predicate Cross-Type / Decimal Scale Tests
// ============================================================================

#[test]
fn planar_state_predicate_cross_type_and_decimal_scale_pushdown() {
    let n = 130usize;
    let states_a: Vec<State4> = (0..n)
        .map(|i| match i % 4 {
            0 => State4::Absent,
            1 => State4::Null,
            2 => State4::Error,
            _ => State4::Valid,
        })
        .collect();
    let states_b: Vec<State4> = (0..n)
        .map(|i| match (i / 4) % 4 {
            0 => State4::Valid,
            1 => State4::Null,
            2 => State4::Absent,
            _ => State4::Error,
        })
        .collect();
    let a = PlanarState::from_states(&states_a);
    let b = PlanarState::from_states(&states_b);
    assert_eq!(a.arrow_validity(), ArrowValidity::HasPlanar);

    let strict = PlanarState::strict_binary(&a, &b);
    for i in 0..n {
        let want = match (states_a[i], states_b[i]) {
            (State4::Error, _) | (_, State4::Error) => State4::Error,
            (State4::Absent, _) | (_, State4::Absent) => State4::Absent,
            (State4::Null, _) | (_, State4::Null) => State4::Null,
            (State4::Valid, State4::Valid) => State4::Valid,
        };
        assert_eq!(strict.get(i), want);
    }

    let mut clean_a = a.clone();
    for i in 0..n {
        if clean_a.get(i) == State4::Error {
            clean_a.set(i, State4::Null);
        }
    }
    let arrow = clean_a.absent_to_null();
    assert!(arrow.is_arrow_compatible());
    assert!(matches!(arrow.arrow_validity(), ArrowValidity::Bitmap(_)));

    // eval_column_predicate: Absent/Error guard + Variant IsNull + cross-type Int64/Float64!
    let col = ColumnVector::with_state(
        LogicalType::Int64,
        ColumnData::FlatI64(vec![10, 20, 30, (1i64 << 53) + 1]),
        PlanarState::from_states(&[State4::Absent, State4::Null, State4::Error, State4::Valid]),
    );
    let mut sel = Vec::new();
    eval_column_predicate(&col, &[], &PredicateOp::IsNull, None, 4, &mut sel);
    assert_eq!(sel, vec![1]);
    eval_column_predicate(&col, &[], &PredicateOp::IsNotNull, None, 4, &mut sel);
    assert_eq!(sel, vec![3]);

    // Cross-type FlatI64 vs Float64 (exact > 2^53) and FlatF64 vs Int64.
    eval_column_predicate(
        &col,
        &[],
        &PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Float64((1i64 << 53) as f64)),
        None,
        4,
        &mut sel,
    );
    assert!(sel.is_empty(), "2^53+1 must NOT equal 2^53 as f64");
    eval_column_predicate(
        &col,
        &[],
        &PredicateOp::Cmp(CmpOp::Gt, ScalarValue::Float64((1i64 << 53) as f64)),
        None,
        4,
        &mut sel,
    );
    assert_eq!(sel, vec![3]);

    let fcol = ColumnVector::new(
        LogicalType::Float64,
        ColumnData::FlatF64(vec![42.0, (1i64 << 53) as f64, f64::NAN]),
    );
    eval_column_predicate(
        &fcol,
        &[],
        &PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(42)),
        None,
        3,
        &mut sel,
    );
    assert_eq!(sel, vec![0]);
    eval_column_predicate(
        &fcol,
        &[],
        &PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64((1i64 << 53) + 1)),
        None,
        3,
        &mut sel,
    );
    assert!(sel.is_empty());

    // Variant IsNull / IsNotNull.
    let mut u = DenseUnionData::with_capacity(3);
    u.children.push(ColumnVector::new(
        LogicalType::Int64,
        ColumnData::FlatI64(vec![7]),
    ));
    u.tags = vec![
        stury::model::columnar::UNION_TAG_NON_VALUE,
        0,
        stury::model::columnar::UNION_TAG_NON_VALUE,
    ];
    u.offsets = vec![0, 0, 0];
    let vcol = ColumnVector::with_state(
        LogicalType::Variant,
        ColumnData::Variant(Box::new(u)),
        PlanarState::from_states(&[State4::Null, State4::Valid, State4::Absent]),
    );
    eval_column_predicate(&vcol, &[], &PredicateOp::IsNull, None, 3, &mut sel);
    assert_eq!(sel, vec![0]);
    eval_column_predicate(&vcol, &[], &PredicateOp::IsNotNull, None, 3, &mut sel);
    assert_eq!(sel, vec![1]);

    // Decimal scale mismatch must not be pushed down.
    let dec_schema = [LogicalType::Decimal {
        precision: 10,
        scale: 2,
    }];
    let bad_push = Expr::binary(BinaryOp::Eq, Expr::col(0), Expr::lit(ScalarValue::Int64(5)));
    let (pushed, residual) =
        extract_scan_predicates_for(&bad_push, &dec_schema, EvalDialect::Sql3vl);
    assert!(
        pushed.is_empty(),
        "unscaled Int64 must not push to Decimal(10,2)"
    );
    assert!(residual.is_some());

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
// 3. Mersenne Boundaries, Unified Hashing, Promotion & Bloom LUT
// ============================================================================

#[test]
fn mersenne_boundaries_unified_hashing_promotion_and_bloom_lut() {
    let seed = 0xfeed_face_cafe_babe;

    // mersenne_residue_decimal128 edge cases (no panic on i128::MIN or extreme scales).
    let r_min = mersenne_residue_decimal128(i128::MIN, 0);
    assert!(r_min < stury::model::columnar::MERSENNE_P);
    assert!(mersenne_residue_decimal128(i128::MIN, 38) < stury::model::columnar::MERSENNE_P);
    assert!(mersenne_residue_decimal128(i128::MIN, -38) < stury::model::columnar::MERSENNE_P);
    assert!(mersenne_residue_decimal128(i128::MIN, i8::MIN) < stury::model::columnar::MERSENNE_P);
    assert!(mersenne_residue_decimal128(42, 50) < stury::model::columnar::MERSENNE_P);
    // 10 * 10^(-50) == 1 * 10^(-49) mod P
    assert_eq!(
        mersenne_residue_decimal128(10, 50),
        mersenne_residue_decimal128(1, 49)
    );
    // 1 * 10^(128) == 10 * 10^(127) mod P
    assert_eq!(
        mersenne_residue_decimal128(1, i8::MIN),
        mersenne_residue_decimal128(10, -127)
    );

    // Unified numeric hash space across FlatI32 / FlatI64 / FlatF64 / Variant / ScalarValue.
    let c_i32 = ColumnVector::new(LogicalType::Int32, ColumnData::FlatI32(vec![42]));
    let c_i64 = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![42]));
    let c_f64 = ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(vec![42.0]));
    let c_var = merge_and_promote(
        &c_i64,
        &ColumnVector::new(LogicalType::Bool, ColumnData::FlatBool(vec![1])),
        NumericDriftMode::StrictExact,
    );
    let h_scalar = hash_scalar(&ScalarValue::Int64(42), seed);
    assert_eq!(hash_col_row(&c_i32, &[], 0, seed), h_scalar);
    assert_eq!(hash_col_row(&c_i64, &[], 0, seed), h_scalar);
    assert_eq!(hash_col_row(&c_f64, &[], 0, seed), h_scalar);
    assert_eq!(hash_col_row(&c_var, &[], 0, seed), h_scalar);
    assert_eq!(
        hash_scalar(
            &ScalarValue::Decimal128 {
                value: 4200,
                precision: 10,
                scale: 2,
            },
            seed
        ),
        h_scalar
    );
    assert_eq!(
        mersenne_residue_i64(42),
        mersenne_residue_f64(42.0).unwrap()
    );
    assert_eq!(hash_numeric_i64(0, seed), hash_numeric_f64(-0.0, seed));
    assert_eq!(
        hash_numeric_f64(12.5, seed),
        hash_numeric_decimal128(1250, 2, seed)
    );

    // Cross-batch numeric drift promotion:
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
        sql_big.slice_row_scalar(0, &[]),
        ScalarValue::Int64((1i64 << 53) + 1)
    );
    assert_eq!(
        sql_big.slice_row_scalar(1, &[]),
        ScalarValue::Int64(i64::MAX)
    );
    assert!(matches!(
        merge_and_promote(&safe_ints, &floats, NumericDriftMode::StrictExact).data,
        ColumnData::Variant(_)
    ));
}

// ============================================================================
// 4. ColumnarProjectSink & NdjsonReadAtSource Edge Cases
// ============================================================================

#[test]
fn columnar_project_adversarial_pending_decode_leaf_outliers_and_plan_validation() {
    // ProjectionPlan::compile rejects duplicates, prefix-overlaps, empty, Refuse/All.
    assert_eq!(
        ProjectionPlan::compile(
            &[(&["a"], ColSpec::Int64), (&["a"], ColSpec::Int64)],
            Duplicates::Last,
            NumericDriftMode::Sql3vl,
        )
        .unwrap_err()
        .kind,
        SourceErrorKind::InvalidArgument
    );
    assert_eq!(
        ProjectionPlan::compile(
            &[(&["a"], ColSpec::Int64), (&["a", "b"], ColSpec::Int64)],
            Duplicates::Last,
            NumericDriftMode::Sql3vl,
        )
        .unwrap_err()
        .kind,
        SourceErrorKind::InvalidArgument
    );
    assert_eq!(
        ProjectionPlan::compile(
            &[(&["a", "b"], ColSpec::Int64), (&["a"], ColSpec::Int64)],
            Duplicates::Last,
            NumericDriftMode::Sql3vl,
        )
        .unwrap_err()
        .kind,
        SourceErrorKind::InvalidArgument
    );
    assert_eq!(
        ProjectionPlan::compile(
            &[(&[], ColSpec::Int64)],
            Duplicates::Last,
            NumericDriftMode::Sql3vl
        )
        .unwrap_err()
        .kind,
        SourceErrorKind::InvalidArgument
    );
    assert_eq!(
        ProjectionPlan::compile(
            &[(&["a"], ColSpec::Int64)],
            Duplicates::Refuse,
            NumericDriftMode::Sql3vl,
        )
        .unwrap_err()
        .kind,
        SourceErrorKind::InvalidArgument
    );

    // `Duplicates::Last` escaped >12 B string overwritten by short string /
    // null / repeated parent object reset MUST NOT be clobbered at `finish_batch`!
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
    let mut batch = VectorBatch::new_with_schema(plan_dec.schema(), recs.len());
    let mut state = ColumnarProjectState::new(&plan_dec);
    for &rec in recs {
        let bidx = batch.push_buffer(BufferBacking::Borrowed(rec));
        let mut sink =
            ColumnarProjectSink::new(&plan_dec, &mut batch, &mut state, rec, Some(rec), bidx, 0);
        parse(rec, &mut sink).unwrap();
    }
    state.finish_batch(&mut batch, None).unwrap();
    assert_eq!(
        batch.columns[0].slice_row_scalar(0, &batch.buffers),
        ScalarValue::Utf8(String::from("short"))
    );
    assert_eq!(batch.columns[0].state_at(1), State4::Null);
    assert_eq!(batch.columns[0].state_at(2), State4::Absent);
    assert_eq!(
        batch.columns[0].slice_row_scalar(3, &batch.buffers),
        ScalarValue::Utf8(String::from("second_\n_long_val_987654"))
    );

    // Object/array/string/float on projected `Int64` leaf sets outlier_mask
    // and never keeps stale 42 or silently truncates 3.9 -> 3!
    let plan_int = ProjectionPlan::compile(
        &[(&["a"], ColSpec::Int64)],
        Duplicates::Last,
        NumericDriftMode::StrictExact,
    )
    .unwrap();
    let recs2: &[&[u8]] = &[
        br#"{"a":42,"a":{"nested":1}}"#,
        br#"{"a":[1,2,3]}"#,
        br#"{"a":"oops"}"#,
        br#"{"a":3.9}"#,
        br#"{"a":100}"#,
    ];
    let mut b2 = VectorBatch::new_with_schema(plan_int.schema(), recs2.len());
    let mut s2 = ColumnarProjectState::new(&plan_int);
    for &rec in recs2 {
        let bidx = b2.push_buffer(BufferBacking::Borrowed(rec));
        let mut sink =
            ColumnarProjectSink::new(&plan_int, &mut b2, &mut s2, rec, Some(rec), bidx, 0);
        parse(rec, &mut sink).unwrap();
    }
    s2.finish_batch(&mut b2, None).unwrap();
    assert!(b2.is_outlier(0), "object on leaf must flag outlier");
    assert_eq!(
        b2.columns[0].state_at(0),
        State4::Absent,
        "must not keep stale 42"
    );
    assert!(b2.is_outlier(1), "array on leaf must flag outlier");
    assert_eq!(b2.columns[0].state_at(1), State4::Absent);
    assert!(b2.is_outlier(2), "string on Int64 leaf must flag outlier");
    assert_eq!(
        b2.columns[0].slice_row_scalar(2, &b2.buffers),
        ScalarValue::Utf8(String::from("oops"))
    );
    assert!(b2.is_outlier(3), "float on Int64 leaf must flag outlier");
    assert_eq!(
        b2.columns[0].slice_row_scalar(3, &b2.buffers),
        ScalarValue::Float64(3.9)
    );
    assert!(!b2.is_outlier(4));
    assert_eq!(
        b2.columns[0].slice_row_scalar(4, &b2.buffers),
        ScalarValue::Int64(100)
    );

    // Duplicates::First MUST NOT deep-merge repeated intermediate objects + >64 columns work.
    let plan_first = ProjectionPlan::compile(
        &[(&["a", "b"], ColSpec::Int64), (&["a", "c"], ColSpec::Int64)],
        Duplicates::First,
        NumericDriftMode::Sql3vl,
    )
    .unwrap();
    let rec = br#"{"a":{"b":1},"a":{"c":2}}"#;
    let mut bf = VectorBatch::new_with_schema(plan_first.schema(), 1);
    let mut sf = ColumnarProjectState::new(&plan_first);
    let bidx = bf.push_buffer(BufferBacking::Borrowed(rec));
    let mut sink = ColumnarProjectSink::new(&plan_first, &mut bf, &mut sf, rec, Some(rec), bidx, 0);
    parse(rec, &mut sink).unwrap();
    assert_eq!(
        bf.columns[0].slice_row_scalar(0, &bf.buffers),
        ScalarValue::Int64(1)
    );
    assert_eq!(bf.columns[1].state_at(0), State4::Absent);

    let names: Vec<String> = (0..70).map(|i| format!("c{i}")).collect();
    let slices: Vec<[&str; 1]> = names.iter().map(|s| [s.as_str()]).collect();
    let paths: Vec<(&[&str], ColSpec)> = slices
        .iter()
        .map(|s| (s.as_slice(), ColSpec::Int64))
        .collect();
    let plan70 =
        ProjectionPlan::compile(&paths, Duplicates::First, NumericDriftMode::Sql3vl).unwrap();
    let rec70 = br#"{"c0":10,"c69":690}"#;
    let mut b70 = VectorBatch::new_with_schema(plan70.schema(), 1);
    let mut s70 = ColumnarProjectState::new(&plan70);
    let bidx = b70.push_buffer(BufferBacking::Borrowed(rec70));
    let mut sink =
        ColumnarProjectSink::new(&plan70, &mut b70, &mut s70, rec70, Some(rec70), bidx, 0);
    parse(rec70, &mut sink).unwrap();
    assert_eq!(
        b70.columns[0].slice_row_scalar(0, &b70.buffers),
        ScalarValue::Int64(10)
    );
    assert_eq!(
        b70.columns[69].slice_row_scalar(0, &b70.buffers),
        ScalarValue::Int64(690)
    );
    assert_eq!(b70.columns[1].state_at(0), State4::Absent);
}

#[test]
fn ndjson_readat_adversarial_bom_rfc7464_budget_and_pipeline_parity() {
    let plan = ProjectionPlan::compile(
        &[(&["a"], ColSpec::Int64)],
        Duplicates::First,
        NumericDriftMode::Sql3vl,
    )
    .unwrap();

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
    );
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
    );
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
    );
    let mut ws3 = ra_tight.new_worker_state();
    let mut b3 = VectorBatch::new_with_schema(ra_tight.projected_types(), 16);
    let mut m3 = ra_tight.claim_morsel().unwrap();
    let err = ra_tight
        .next_batch(&mut m3, &mut ws3, &mut b3, &NeverCancel)
        .unwrap_err();
    assert_eq!(err.kind, SourceErrorKind::OutOfMemory);
    assert_eq!(pool.used(), 0, "failed budget reserve must release cleanly");

    // Pipeline parity between NdjsonMorselSource and NdjsonReadAtMorselSource.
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
        chunk_size: 4096,
        ..NdjsonScanOptions::default()
    };
    let src_mem = NdjsonMorselSource::new(NdjsonSource::new(bytes, p_pipe.clone(), opts).unwrap());
    let reader_p: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::new(Arc::from(bytes)));
    let src_ra =
        NdjsonReadAtMorselSource::new(NdjsonReadAtSource::new(reader_p, p_pipe, opts, None));
    let pipe = Pipeline::new(EngineConfig::default())
        .with_filter(Expr::binary(
            BinaryOp::Lt,
            Expr::col(0),
            Expr::lit(ScalarValue::Int64(5)),
        ))
        .with_sink(Sink::HashAggregate(AggregateSpec {
            group_by: vec![2],
            aggs: vec![AggOp::CountStar, AggOp::Sum(1)],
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
                    b.columns[0].slice_row_scalar(r, &b.buffers),
                    b.columns[1].slice_row_scalar(r, &b.buffers),
                    b.columns[2].slice_row_scalar(r, &b.buffers),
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
// 5. CoalesceBatches Mixed ColumnData & ErrorVector Preservation
// ============================================================================

#[test]
fn coalesce_adversarial_all_column_data_variants_and_error_vector() {
    let mut coal = CoalesceBatches::with_target_rows(4, NumericDriftMode::StrictExact);

    let dict_ty = LogicalType::Dict {
        key_bits: 32,
        value_type: Box::new(LogicalType::Utf8),
    };
    let mut err_state1 = PlanarState::all_valid(2);
    err_state1.set_error(1, EvalErrorCode::DivisionByZero);
    let mut err_state2 = PlanarState::all_valid(2);
    err_state2.set_error(0, EvalErrorCode::Overflow);

    let b1 = VectorBatch {
        columns: vec![
            ColumnVector::new(
                dict_ty.clone(),
                ColumnData::Dictionary {
                    keys: vec![0, 1],
                    values: Box::new(ColumnVector::new(
                        LogicalType::Utf8,
                        ColumnData::StringView(vec![
                            StringView::new_inline(b"alpha"),
                            StringView::new_inline(b"beta"),
                        ]),
                    )),
                },
            ),
            ColumnVector::with_state(
                LogicalType::Bool,
                ColumnData::FlatBool(vec![1, 0]),
                err_state1,
            ),
            ColumnVector::new(
                LogicalType::Int64,
                ColumnData::Constant {
                    value: ScalarValue::Int64(1),
                    len: 2,
                },
            ),
        ],
        buffers: Vec::new(),
        sel: None,
        raw_len: 2,
        batch_seq: 0,
        outlier_mask: None,
    };

    let b2 = VectorBatch {
        columns: vec![
            ColumnVector::new(
                dict_ty,
                ColumnData::Dictionary {
                    keys: vec![0, 1],
                    values: Box::new(ColumnVector::new(
                        LogicalType::Utf8,
                        ColumnData::StringView(vec![
                            StringView::new_inline(b"gamma"),
                            StringView::new_inline(b"delta"),
                        ]),
                    )),
                },
            ),
            ColumnVector::with_state(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![10, 20]),
                err_state2,
            ),
            ColumnVector::new(
                LogicalType::Int64,
                ColumnData::Constant {
                    value: ScalarValue::Int64(2),
                    len: 2,
                },
            ),
        ],
        buffers: Vec::new(),
        sel: None,
        raw_len: 2,
        batch_seq: 1,
        outlier_mask: None,
    };

    assert!(coal.push(b1).is_empty());
    let out = coal.push(b2);
    assert_eq!(out.len(), 1);
    let m = &out[0];
    assert_eq!(m.raw_len(), 4);
    // Dictionary + Dictionary preserved verbatim!
    assert_eq!(
        m.columns[0].slice_row_scalar(0, &m.buffers),
        ScalarValue::Utf8(String::from("alpha"))
    );
    assert_eq!(
        m.columns[0].slice_row_scalar(3, &m.buffers),
        ScalarValue::Utf8(String::from("delta"))
    );
    // FlatBool + FlatI64 promoted to DenseUnion AND preserved ErrorVector codes on rows 1 & 2!
    assert_eq!(
        m.columns[1].slice_row_scalar(0, &m.buffers),
        ScalarValue::Bool(true)
    );
    assert_eq!(m.columns[1].state_at(1), State4::Error);
    assert_eq!(
        m.columns[1].state().error_at(1),
        Some(EvalErrorCode::DivisionByZero)
    );
    assert_eq!(m.columns[1].state_at(2), State4::Error);
    assert_eq!(
        m.columns[1].state().error_at(2),
        Some(EvalErrorCode::Overflow)
    );
    assert_eq!(
        m.columns[1].slice_row_scalar(3, &m.buffers),
        ScalarValue::Int64(20)
    );
    // Constant(1) + Constant(2) preserved without dropping!
    assert_eq!(
        m.columns[2].slice_row_scalar(0, &m.buffers),
        ScalarValue::Int64(1)
    );
    assert_eq!(
        m.columns[2].slice_row_scalar(2, &m.buffers),
        ScalarValue::Int64(2)
    );
}

// ============================================================================
// 6. JqVm Multi-Chunk Detach, Mid-Batch Compaction & Safety Caps
// ============================================================================

#[test]
fn jqvm_adversarial_3chunk_dirty_detach_mid_batch_compaction_and_safety() {
    // Mutate the same old slot across chunk 2 and chunk 3, drop
    // previous chunks, verify scratch_bytes() stays accurate across chunks and values survive!
    let c1 = b"chunk1_initial_long_string_val_0001".to_vec();
    let mut store = VmStore::new(&c1);
    let key = store.alloc_owned_str(b"key");
    let v1 = store.alloc_chunk_str(0, c1.len() as u32);
    let obj = store.alloc_object(vec![(key, v1)]);
    let mut roots = vec![obj];
    let mut forks = Vec::new();

    // Chunk 1 -> Chunk 2
    let c2 = b"chunk2_mutated_long_string_val_0002".to_vec();
    let mut store = store.detach_and_rebind(&c2, &mut roots, &mut forks);
    drop(c1);
    let scratch_after_c1 = store.buffers.scratch_bytes();
    assert!(
        scratch_after_c1 >= 35,
        "scratch_bytes must remain accurate across chunks"
    );

    let v2 = store.alloc_chunk_str(0, c2.len() as u32);
    let same_obj = store.set_object_field(roots[0].arena_slot().unwrap(), key, v2);
    assert_eq!(same_obj, roots[0]);

    // Chunk 2 -> Chunk 3 (same old slot mutated AGAIN in chunk 3!)
    let c3 = b"chunk3_mutated_again_long_str__0003".to_vec();
    let mut store = store.detach_and_rebind(&c3, &mut roots, &mut forks);
    drop(c2);
    let v3 = store.alloc_chunk_str(0, c3.len() as u32);
    let same_obj3 = store.set_object_field(roots[0].arena_slot().unwrap(), key, v3);
    assert_eq!(same_obj3, roots[0]);

    // Chunk 3 -> Chunk 4: ARENA_FLAG_DIRTY MUST have been cleared so chunk 3's write detached!
    let store = store.detach_and_rebind(b"", &mut roots, &mut forks);
    drop(c3);
    let slot = store.arena.slot(roots[0].arena_slot().unwrap()).unwrap();
    let stury::model::value::ArenaSlotKind::Object(entries) = &slot.kind else {
        panic!("expected ArenaObj");
    };
    assert_eq!(
        store.str_bytes(&entries[0].1),
        b"chunk3_mutated_again_long_str__0003"
    );

    // Mid-batch budget-triggered compaction rewrites `yielded`,
    // remaining `cur_inputs[cur_row..]`, `consts`, AND `forks`!
    let prog_compact = JqProgram::new(
        vec![
            Instr::new(Op::LoadInput, 0),
            Instr::new(Op::Iter, 0),
            Instr::new(Op::PushConst, 0),
            Instr::new(Op::Add, 0),
            Instr::new(Op::Ret, 0),
        ],
        vec![ScalarValue::Utf8(String::from(
            "_const_suffix_longer_than_14b",
        ))],
        Vec::new(),
        EvalDialect::Jq2vl,
    );
    let mut st = VmStore::new(b"");
    // Allocate 256 KiB of dead garbage so mid-batch sync_budget fails, triggers compact_if_needed,
    // reclaims garbage, and succeeds with all live roots rewritten!
    let junk = vec![b'Z'; 4096];
    for _ in 0..64 {
        let _ = st.alloc_owned_str(&junk);
    }
    let s_a = st.alloc_owned_str(b"row0_payload_longer_than_14b");
    let s_b = st.alloc_owned_str(b"row1_payload_longer_than_14b");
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
        buffers: Vec::new(),
        sel: None,
        raw_len: 2,
        batch_seq: 0,
        outlier_mask: None,
    };
    op.push_input(in_batch, vec![arr0, arr1]);

    // Pre-compaction footprint is ~262 KiB garbage + ~152 KiB live (~414 KiB);
    // post-compaction live footprint is ~152 KiB -> 256 KiB ceiling triggers compaction & succeeds!
    let tight_pool = BudgetPool::new(256 * 1024, None);
    let mut chunker = tight_pool.chunker();
    let b_first = op
        .get_output_with_budget(Some(&mut chunker))
        .unwrap()
        .unwrap();
    assert!(
        op.store.compactions_run >= 1,
        "mid-batch compaction must run"
    );
    assert!(
        out_pool.used() > 0,
        "output string arena must be budget-tracked"
    );
    assert_eq!(b_first.raw_len(), BATCH_SIZE);
    assert_eq!(
        b_first.columns[1].slice_row_scalar(0, &b_first.buffers),
        ScalarValue::Utf8(String::from(
            "row0_payload_longer_than_14b_const_suffix_longer_than_14b"
        ))
    );
    // Second batch resumes from compacted `forks` AND then processes compacted `cur_inputs[1]`!
    let b_second = op.get_output().unwrap().unwrap();
    assert_eq!(b_second.raw_len(), 3);
    assert_eq!(
        b_second.columns[1].slice_row_scalar(0, &b_second.buffers),
        ScalarValue::Utf8(String::from(
            "row0_payload_longer_than_14b_const_suffix_longer_than_14b"
        ))
    );
    assert_eq!(
        b_second.columns[1].slice_row_scalar(1, &b_second.buffers),
        ScalarValue::Utf8(String::from(
            "row1_payload_longer_than_14b_const_suffix_longer_than_14b"
        ))
    );
    drop(b_first);
    drop(b_second);
    assert_eq!(
        out_pool.used(),
        0,
        "output budget must release cleanly on drop"
    );

    // VM safety caps & dialect semantics:
    // 1. Infinite Jump loop hits max_steps cleanly instead of hanging.
    let inf_prog = JqProgram::new(
        vec![Instr::new(Op::Jump, 0)],
        vec![],
        vec![],
        EvalDialect::Jq2vl,
    );
    let mut op_inf = VectorVmOperator::from_program(&inf_prog, VmStore::new(b""));
    op_inf.max_steps = 100;
    op_inf.push_input(
        one_row_batch(vec![col_i64_state(0, State4::Valid)]),
        vec![ValueHandle::NULL],
    );
    assert!(matches!(
        op_inf.get_output(),
        Err(EngineError::InvalidPlan(_))
    ));

    // 2. Sq Op::Select rejects non-bool Int(1).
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
        one_row_batch(vec![col_i64_state(0, State4::Valid)]),
        vec![ValueHandle::from_i64(7)],
    );
    assert!(matches!(
        op_sel.get_output(),
        Err(EngineError::TypeMismatch(_))
    ));

    // 3. Op::Iter over ArenaObj yields object values in order!
    let obj_iter_prog = JqProgram::new(
        vec![
            Instr::new(Op::LoadInput, 0),
            Instr::new(Op::Iter, 0),
            Instr::new(Op::Ret, 0),
        ],
        vec![],
        vec![],
        EvalDialect::Jq2vl,
    );
    let mut st_obj = VmStore::new(b"");
    let ka = st_obj.alloc_owned_str(b"a");
    let kb = st_obj.alloc_owned_str(b"b");
    let obj_h = st_obj.alloc_object(vec![
        (ka, ValueHandle::from_i64(11)),
        (kb, ValueHandle::from_i64(22)),
    ]);
    let mut op_obj = VectorVmOperator::from_program(&obj_iter_prog, st_obj);
    op_obj.push_input(
        one_row_batch(vec![col_i64_state(0, State4::Valid)]),
        vec![obj_h],
    );
    let out_obj = op_obj.get_output().unwrap().unwrap();
    assert_eq!(out_obj.raw_len(), 2);
    assert_eq!(
        out_obj.columns[1].slice_row_scalar(0, &out_obj.buffers),
        ScalarValue::Int64(11)
    );
    assert_eq!(
        out_obj.columns[1].slice_row_scalar(1, &out_obj.buffers),
        ScalarValue::Int64(22)
    );

    // 4. Op::Gt uses JqTotalOrder under Jq2vl ("a" > 1 is true!).
    let gt_prog = JqProgram::new(
        vec![
            Instr::new(Op::PushConst, 0),
            Instr::new(Op::PushConst, 1),
            Instr::new(Op::Gt, 0),
            Instr::new(Op::Ret, 0),
        ],
        vec![ScalarValue::Utf8(String::from("a")), ScalarValue::Int64(1)],
        vec![],
        EvalDialect::Jq2vl,
    );
    let mut op_gt = VectorVmOperator::from_program(&gt_prog, VmStore::new(b""));
    op_gt.push_input(
        one_row_batch(vec![col_i64_state(0, State4::Valid)]),
        vec![ValueHandle::NULL],
    );
    let out_gt = op_gt.get_output().unwrap().unwrap();
    assert_eq!(
        out_gt.columns[1].slice_row_scalar(0, &out_gt.buffers),
        ScalarValue::Bool(true)
    );

    // BufferTable::default() initializes scratch growth cleanly.
    let mut bt = BufferTable::default();
    let (id, off) = bt.alloc_scratch(b"hello");
    assert_eq!(bt.get_span(id, off, 5), Some(b"hello".as_slice()));
    let _ = ForkFrame {
        pc: 0,
        backtrack_opcode: on_backtrack(Op::Comma),
        saved_sp: 0,
        saved_val: ValueHandle::NULL,
        next_idx: 0,
    };
    assert_eq!(ValueHandle::NULL.tag(), ValueTag::Null);
}

// ============================================================================
// 7. Generic Arena-Indexed PlanGraph<PlanOp> DAG
// ============================================================================

#[test]
fn ir_plan_graph_dag_construction() {
    let mut g = PlanGraph::new();
    let scan = g.add_node(
        EvalDialect::Sql3vl,
        PlanOp::Scan {
            source: ScanSourceId::Input(0),
            projection: Some(vec![0, 1]),
            pushed_predicates: Vec::new(),
        },
        vec![LogicalType::Int64, LogicalType::Utf8],
    );
    let flt = g.add_node(
        EvalDialect::Sql3vl,
        PlanOp::Filter {
            input: scan,
            predicate: Expr::binary(BinaryOp::Gt, Expr::col(0), Expr::lit(ScalarValue::Int64(0))),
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
            cmp_mode: CmpMode::Sql3vl,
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

#[test]
fn absent_is_null_error_prop_decimal_union_variant_pred_and_vm_nan() {
    // 1. `apply_filter` `IS NULL` keeps `State4::Absent` under Sql3vl & Jq2vl, excludes under Sq.
    let mut st = PlanarState::all_valid(3);
    st.set(0, State4::Absent);
    st.set(1, State4::Null);
    let col = ColumnVector::with_state(LogicalType::Int64, ColumnData::FlatI64(vec![0, 0, 7]), st);
    for (dialect, expected) in [
        (EvalDialect::Sql3vl, vec![0u32, 1]),
        (EvalDialect::Jq2vl, vec![0u32, 1]),
        (EvalDialect::Sq, vec![1u32]),
    ] {
        let mut b = VectorBatch {
            columns: vec![col.clone()],
            sel: None,
            raw_len: 3,
            batch_seq: 0,
            buffers: Vec::new(),
            outlier_mask: None,
        };
        let mut scratch = Vec::new();
        apply_filter(
            &mut b,
            &Expr::unary(UnaryOp::IsNull, Expr::col(0)),
            dialect,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(
            b.sel.as_deref().unwrap_or(&[]),
            expected.as_slice(),
            "{dialect:?}"
        );
    }

    // 2. `materialize_flat_if_needed` & `Jq2vl` `Add` preserve `State4::Error` + `ErrorVector`
    //    across `Constant::Null` and `Dictionary` columns.
    let mut err_st = PlanarState::all_null(2);
    err_st.set_error(0, EvalErrorCode::DivisionByZero);
    let err_null = ColumnVector::with_state(
        LogicalType::Null,
        ColumnData::Constant {
            value: ScalarValue::Null,
            len: 2,
        },
        err_st,
    );
    let dict_vals =
        ColumnVector::with_state(LogicalType::Int64, ColumnData::FlatI64(vec![10, 20]), {
            let mut s = PlanarState::all_valid(2);
            s.set_error(1, EvalErrorCode::Overflow);
            s
        });
    let dict_col = ColumnVector::new(
        LogicalType::Int64,
        ColumnData::Dictionary {
            keys: vec![0, 1],
            values: Box::new(dict_vals),
        },
    );
    let batch = VectorBatch {
        columns: vec![err_null, dict_col],
        sel: None,
        raw_len: 2,
        batch_seq: 0,
        buffers: Vec::new(),
        outlier_mask: None,
    };
    let (out_jq, _) = eval_expr(
        &batch,
        &Expr::binary(BinaryOp::Add, Expr::col(0), Expr::col(1)),
        EvalDialect::Jq2vl,
    )
    .unwrap();
    assert_eq!(out_jq.state_at(0), State4::Error);
    assert_eq!(
        out_jq.state().error_at(0),
        Some(EvalErrorCode::DivisionByZero)
    );
    assert_eq!(out_jq.state_at(1), State4::Error);
    assert_eq!(out_jq.state().error_at(1), Some(EvalErrorCode::Overflow));

    // 3. `merge_and_promote` with narrow `Decimal128` (`precision <= 9` and `<= 18`) preserves len.
    let dec9 = ColumnVector::new(
        LogicalType::Decimal {
            precision: 9,
            scale: 2,
        },
        ColumnData::Constant {
            value: ScalarValue::Decimal128 {
                value: 12345,
                precision: 9,
                scale: 2,
            },
            len: 2,
        },
    );
    let dec18 = ColumnVector::new(
        LogicalType::Decimal {
            precision: 18,
            scale: 2,
        },
        ColumnData::Constant {
            value: ScalarValue::Decimal128 {
                value: 9_000_000_000,
                precision: 18,
                scale: 2,
            },
            len: 2,
        },
    );
    let merged = merge_and_promote(&dec9, &dec18, NumericDriftMode::StrictExact);
    assert_eq!(merged.len(), 4);
    assert_eq!(
        merged.slice_row_typed_scalar(0, &[]),
        ScalarValue::Decimal128 {
            value: 12345,
            precision: 9,
            scale: 2
        }
    );
    assert_eq!(
        merged.slice_row_typed_scalar(2, &[]),
        ScalarValue::Decimal128 {
            value: 9_000_000_000,
            precision: 18,
            scale: 2
        }
    );

    // 4. `eval_column_predicate` cross-type Int64/Float64 & NaN != x on Variant.
    let a = ColumnVector::new(
        LogicalType::Float64,
        ColumnData::FlatF64(vec![42.0, f64::NAN]),
    );
    let b = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![100]));
    let var = merge_and_promote(&a, &b, NumericDriftMode::StrictExact);
    let mut sel = Vec::new();
    eval_column_predicate(
        &var,
        &[],
        &PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(42)),
        None,
        3,
        &mut sel,
    );
    assert_eq!(sel, vec![0]);
    eval_column_predicate(
        &var,
        &[],
        &PredicateOp::Cmp(CmpOp::Gt, ScalarValue::Float64(50.0)),
        None,
        3,
        &mut sel,
    );
    assert_eq!(sel, vec![2]);
    eval_column_predicate(
        &var,
        &[],
        &PredicateOp::Cmp(CmpOp::Ne, ScalarValue::Int64(5)),
        None,
        3,
        &mut sel,
    );
    assert_eq!(sel, vec![0, 1, 2]);

    // 5. `JqVm` `Op::Gt` with `NaN` returns `false` (not `TypeMismatch`) under Sql3vl & Sq.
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
        let in_batch = one_row_batch(vec![ColumnVector::new(
            LogicalType::Float64,
            ColumnData::FlatF64(vec![f64::NAN]),
        )]);
        op.push_input(in_batch, vec![ValueHandle::from_f64(f64::NAN)]);
        let out = op.get_output().unwrap().unwrap();
        assert_eq!(
            out.columns
                .last()
                .unwrap()
                .slice_row_scalar(0, &out.buffers),
            ScalarValue::Bool(false)
        );
    }
}

#[test]
fn null_absent_literals_overflow_union_variant_decimal_and_checked_arith() {
    use stury::host::IoError;

    // Fix #1: `NOT (col = NULL)` is Null (not Valid(true)) in Sql3vl; `col + Absent` is Error in Sq.
    let batch = one_row_batch(vec![ColumnVector::new(
        LogicalType::Int64,
        ColumnData::FlatI64(vec![42]),
    )]);
    let not_eq_null = Expr::unary(
        UnaryOp::Not,
        Expr::binary(BinaryOp::Eq, Expr::col(0), Expr::lit(ScalarValue::Null)),
    );
    let (out, _) = eval_expr(&batch, &not_eq_null, EvalDialect::Sql3vl).unwrap();
    assert_eq!(out.state().get(0), State4::Null);

    let add_absent = Expr::binary(BinaryOp::Add, Expr::col(0), Expr::lit(ScalarValue::Absent));
    let (out_sq, _) = eval_expr(&batch, &add_absent, EvalDialect::Sq).unwrap();
    assert_eq!(out_sq.state().get(0), State4::Error);
    assert_eq!(
        out_sq.state().error_at(0),
        Some(EvalErrorCode::AbsentInStrictOp)
    );

    // Raw Constant::Null with AllValid state still materializes as Null (overlaying only Errors).
    let const_null_batch = one_row_batch(vec![ColumnVector::new(
        LogicalType::Null,
        ColumnData::Constant {
            value: ScalarValue::Null,
            len: 1,
        },
    )]);
    let (out_cn, _) = eval_expr(
        &const_null_batch,
        &Expr::unary(UnaryOp::Not, Expr::col(0)),
        EvalDialect::Sql3vl,
    )
    .unwrap();
    assert_eq!(out_cn.state().get(0), State4::Null);

    // Fix #2: `Constant::Absent` with `IsNull` and `IsNotNull` across all 3 dialects + predicate.
    let absent_col = ColumnVector::with_state(
        LogicalType::Null,
        ColumnData::Constant {
            value: ScalarValue::Absent,
            len: 2,
        },
        PlanarState::all_absent(2),
    );
    let mut sel = Vec::new();
    eval_column_predicate(&absent_col, &[], &PredicateOp::IsNotNull, None, 2, &mut sel);
    assert!(
        sel.is_empty(),
        "IsNotNull must never match Constant::Absent"
    );
    let absent_batch = VectorBatch {
        columns: vec![absent_col.clone()],
        buffers: Vec::new(),
        sel: None,
        raw_len: 2,
        batch_seq: 0,
        outlier_mask: None,
    };
    let is_null_expr = Expr::unary(UnaryOp::IsNull, Expr::col(0));
    let is_not_null_expr = Expr::unary(UnaryOp::IsNotNull, Expr::col(0));
    let mut scratch = Vec::new();
    for dialect in [EvalDialect::Sql3vl, EvalDialect::Jq2vl, EvalDialect::Sq] {
        let mut b1 = absent_batch.clone();
        apply_filter(&mut b1, &is_null_expr, dialect, &mut scratch).unwrap();
        let expected_null = if dialect == EvalDialect::Sq { 0 } else { 2 };
        assert_eq!(b1.len(), expected_null, "IsNull on Absent for {dialect:?}");

        let mut b2 = absent_batch.clone();
        apply_filter(&mut b2, &is_not_null_expr, dialect, &mut scratch).unwrap();
        assert_eq!(b2.len(), 0, "IsNotNull on Absent for {dialect:?}");
    }

    // Fix #3: `DenseUnionData` with > UNION_MAX_TYPED_CHILDREN distinct children overflows cleanly.
    let mut merged = ColumnVector::new(LogicalType::Variant, ColumnData::Variant(Box::default()));
    for s in 1..=(UNION_MAX_TYPED_CHILDREN as i8 + 1) {
        let col = ColumnVector::new(
            LogicalType::Decimal {
                precision: 38,
                scale: s,
            },
            ColumnData::FlatI128(vec![100 + s as i128]),
        );
        merged = merge_and_promote(&merged, &col, NumericDriftMode::Sql3vl);
    }
    let ColumnData::Variant(u) = &merged.data else {
        panic!("expected Variant after merging 33 distinct decimal scales");
    };
    assert_eq!(u.len(), UNION_MAX_TYPED_CHILDREN + 1);
    assert_eq!(u.tags[UNION_MAX_TYPED_CHILDREN], UNION_TAG_BINARY_OVERFLOW);
    let ScalarValue::Variant(bytes) = u.slice_row_scalar(UNION_MAX_TYPED_CHILDREN, &[]) else {
        panic!("expected non-empty Variant overflow payload for 33rd distinct child");
    };
    assert!(!bytes.is_empty());

    // Fix #4: exact i128 vs f64 comparison & Variant Decimal scale preservation.
    let big_i128 = (1i128 << 80) + 1;
    let rounded_f64 = (1i128 << 80) as f64;
    let i128_col = ColumnVector::new(
        LogicalType::Decimal {
            precision: 38,
            scale: 0,
        },
        ColumnData::FlatI128(vec![big_i128]),
    );
    eval_column_predicate(
        &i128_col,
        &[],
        &PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Float64(rounded_f64)),
        None,
        1,
        &mut sel,
    );
    assert!(sel.is_empty(), "(1<<80)+1 must not equal (1<<80) as f64");

    let dec_col = ColumnVector::new(
        LogicalType::Decimal {
            precision: 9,
            scale: 2,
        },
        ColumnData::FlatI128(vec![12_345]),
    );
    let dec_var = merge_and_promote(
        &ColumnVector::new(LogicalType::Variant, ColumnData::Variant(Box::default())),
        &dec_col,
        NumericDriftMode::Sql3vl,
    );
    eval_column_predicate(
        &dec_var,
        &[],
        &PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(12_345)),
        None,
        1,
        &mut sel,
    );
    assert!(
        sel.is_empty(),
        "Decimal(9,2)=123.45 must not equal Int64(12345)"
    );
    eval_column_predicate(
        &dec_var,
        &[],
        &PredicateOp::Cmp(
            CmpOp::Eq,
            ScalarValue::Decimal128 {
                value: 12_345,
                precision: 9,
                scale: 2,
            },
        ),
        None,
        1,
        &mut sel,
    );
    assert_eq!(sel, vec![0]);

    // Fix #5a: JqVm ArenaArr / ArenaObj yields distinct non-empty tagged bytes (not empty `&[]`).
    let prog_arr = JqProgram::new(
        vec![Instr::new(Op::LoadInput, 0), Instr::new(Op::Ret, 0)],
        Vec::new(),
        Vec::new(),
        EvalDialect::Jq2vl,
    );
    let mut store = VmStore::new(b"");
    let arr_a = store.alloc_array(vec![ValueHandle::from_i64(7), ValueHandle::from_bool(true)]);
    let arr_b = store.alloc_array(vec![ValueHandle::from_i64(8), ValueHandle::from_bool(true)]);
    let mut vm_op = VectorVmOperator::from_program(&prog_arr, store);
    let two_batch = VectorBatch {
        columns: vec![ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(vec![1, 2]),
        )],
        buffers: Vec::new(),
        sel: None,
        raw_len: 2,
        batch_seq: 0,
        outlier_mask: None,
    };
    vm_op.push_input(two_batch, vec![arr_a, arr_b]);
    let vm_out = vm_op.get_output().unwrap().unwrap();
    let out_col = vm_out.columns.last().unwrap();
    let (ScalarValue::Variant(bytes_a), ScalarValue::Variant(bytes_b)) = (
        out_col.slice_row_scalar(0, &vm_out.buffers),
        out_col.slice_row_scalar(1, &vm_out.buffers),
    ) else {
        panic!("expected Variant bytes for yielded ArenaArr");
    };
    assert!(!bytes_a.is_empty() && !bytes_b.is_empty() && bytes_a != bytes_b);

    // Fix #5b: NdjsonReadAtSource tail expansion reads O(L) bytes (not O(L log L) prefix re-reads).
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
    let reader = Arc::new(CountingReadAt {
        data: line.into_bytes(),
        bytes_read: Arc::clone(&counter),
    });
    let plan = ProjectionPlan::compile(
        &[(&["a"], ColSpec::Utf8)],
        Duplicates::Last,
        NumericDriftMode::Sql3vl,
    )
    .unwrap();
    let opts = NdjsonScanOptions {
        chunk_size: 4096,
        ..NdjsonScanOptions::default()
    };
    let src = NdjsonReadAtSource::new(reader, plan, opts, None);
    let mut st = src.new_worker_state();
    let mut out_batch = VectorBatch::new_with_schema(src.projected_types(), 16);
    let mut rows = 0usize;
    while let Some(mut m) = src.claim_morsel() {
        while src
            .next_batch(&mut m, &mut st, &mut out_batch, &NeverCancel)
            .unwrap()
        {
            rows += out_batch.raw_len;
        }
    }
    assert_eq!(rows, 1);
    assert!(
        counter.load(Ordering::Relaxed) <= total_bytes * 2,
        "expected linear tail reads, read {} bytes for {} byte input",
        counter.load(Ordering::Relaxed),
        total_bytes
    );

    // Fix #5c: BufferTable::rebind_chunk reuses slot in-place without leaking empty slots.
    let mut bt = BufferTable::new();
    let _ = bt.alloc_scratch(b"scratch");
    let (init_base, mut count) = bt.register_slice_chunked(b"init");
    let mut base = init_base;
    let chunks: Vec<Vec<u8>> = (0..100u8).map(|i| vec![i; 4]).collect();
    for ch in &chunks {
        let (next_bt, nb, nc) = bt.rebind_chunk(base, count, ch);
        bt = next_bt;
        base = nb;
        count = nc;
    }
    assert_eq!(
        base, init_base,
        "rebind_chunk should reuse slot {init_base} in-place, got {base}"
    );
    assert_eq!(bt.get_span(base, 0, 4), Some(&[99u8; 4][..]));

    // Fix #5d: filter.rs integer Add/Sub/Mul overflow sets State4::Error(Overflow).
    let max_batch = one_row_batch(vec![ColumnVector::new(
        LogicalType::Int64,
        ColumnData::FlatI64(vec![i64::MAX]),
    )]);
    let ovf_add = Expr::binary(
        BinaryOp::Add,
        Expr::col(0),
        Expr::lit(ScalarValue::Int64(1)),
    );
    let (ovf_out, _) = eval_expr(&max_batch, &ovf_add, EvalDialect::Sq).unwrap();
    assert_eq!(ovf_out.state().get(0), State4::Error);
    assert_eq!(ovf_out.state().error_at(0), Some(EvalErrorCode::Overflow));
}
