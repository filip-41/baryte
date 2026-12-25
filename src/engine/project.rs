//! Vectorized column projection with zero-copy pass-through and arithmetic/cast evaluation.

use alloc::vec::Vec;

use crate::ir::{BinaryOp, EvalDialect, Expr, ExprArena, ExprId, ExprNode, UnaryOp};
use crate::model::columnar::{ColumnVector, LogicalType, OutlierRows, ValidityBitmap, VectorBatch};

use super::eval_ops::scalar_logical_type;
use super::filter::{decimal_add_sub_type, eval_expr_arena, eval_expr_arena_capturing};
use super::{EngineError, unwrap_dict_type};

/// Computes the output schema produced by applying `exprs` to an `input_schema`.
pub fn project_schema(
    input_schema: &[LogicalType],
    exprs: &[Expr],
) -> Result<Vec<LogicalType>, EngineError> {
    let mut arena = ExprArena::new();
    let ids: Vec<ExprId> = exprs.iter().map(|e| arena.lower_expr(e)).collect();
    project_schema_arena(input_schema, &arena, &ids)
}

/// Computes the output schema produced by applying arena-indexed `exprs` to an `input_schema`.
pub fn project_schema_arena(
    input_schema: &[LogicalType],
    arena: &ExprArena,
    exprs: &[ExprId],
) -> Result<Vec<LogicalType>, EngineError> {
    exprs
        .iter()
        .map(|&e| infer_arena_expr_type(input_schema, arena, e))
        .collect()
}

fn infer_arena_expr_type(
    input_schema: &[LogicalType],
    arena: &ExprArena,
    expr: ExprId,
) -> Result<LogicalType, EngineError> {
    let node = arena
        .node(expr)
        .ok_or(EngineError::InvalidPlan("ExprId out of bounds"))?;
    match node {
        ExprNode::Col(col_id) => {
            let idx = col_id.0 as usize;
            input_schema
                .get(idx)
                .cloned()
                .ok_or(EngineError::ColumnOutOfBounds {
                    index: idx,
                    num_columns: input_schema.len(),
                })
        }
        ExprNode::Lit(lit_idx) => {
            let v = arena
                .lit(lit_idx)
                .ok_or(EngineError::InvalidPlan("literal index out of bounds"))?;
            Ok(scalar_logical_type(v))
        }
        ExprNode::Cast(_, ty_idx) => arena
            .logical_type(ty_idx)
            .cloned()
            .ok_or(EngineError::InvalidPlan("type index out of bounds")),
        ExprNode::Between(..) | ExprNode::InList(..) => Ok(LogicalType::Bool),
        ExprNode::Unary(op, arg) => match op {
            UnaryOp::IsNull | UnaryOp::IsNotNull | UnaryOp::IsPresent | UnaryOp::Not => {
                Ok(LogicalType::Bool)
            }
            UnaryOp::Neg => {
                match unwrap_dict_type(&infer_arena_expr_type(input_schema, arena, arg)?) {
                    LogicalType::UInt64 => Ok(LogicalType::Decimal {
                        precision: 38,
                        scale: 0,
                    }),
                    ty => Ok(ty),
                }
            }
        },
        ExprNode::TryCatch(body, fallback) => {
            let ft = infer_arena_expr_type(input_schema, arena, fallback)?;
            match infer_arena_expr_type(input_schema, arena, body) {
                Ok(bt) if bt == ft => Ok(bt),
                Ok(LogicalType::Null) | Err(EngineError::TypeMismatch(_)) => Ok(ft),
                Ok(_) => Ok(LogicalType::Variant),
                Err(e) => Err(e),
            }
        }
        ExprNode::Call(builtin, start, n) => {
            let args = arena.args(start, n);
            let mut arg_types = Vec::with_capacity(args.len());
            for &a in args {
                arg_types.push(infer_arena_expr_type(input_schema, arena, a)?);
            }
            super::stdlib::infer_builtin_type(builtin, &arg_types, arena, args)
        }
        ExprNode::Case(start, pair_count, else_expr) => {
            let pairs = arena.args(start, pair_count * 2);
            let mut val_types = Vec::with_capacity(pair_count as usize + 1);
            for ch in pairs.chunks_exact(2) {
                val_types.push(infer_arena_expr_type(input_schema, arena, ch[1])?);
            }
            if let Some(eid) = else_expr {
                val_types.push(infer_arena_expr_type(input_schema, arena, eid)?);
            }
            Ok(super::stdlib::common_type(&val_types))
        }
        ExprNode::IsDistinctFrom(..) => Ok(LogicalType::Bool),
        ExprNode::Interval(_) | ExprNode::Param(_) => Ok(LogicalType::Null),
        ExprNode::OuterCol(..) | ExprNode::Subquery(_) => Ok(LogicalType::Variant),
        ExprNode::PathGet(base, start, n) => {
            let mut cur = unwrap_dict_type(&infer_arena_expr_type(input_schema, arena, base)?);
            for &sym in arena.path(start, n) {
                let name = arena
                    .sym(sym)
                    .ok_or(EngineError::InvalidPlan("SymId out of bounds"))?;
                cur = match cur {
                    LogicalType::Struct(fields) => fields
                        .iter()
                        .find(|(k, _)| k.as_ref() == name)
                        .map_or(LogicalType::Null, |(_, ty)| ty.clone()),
                    LogicalType::Variant => return Ok(LogicalType::Variant),
                    LogicalType::Null => return Ok(LogicalType::Null),
                    _ => {
                        return Err(EngineError::TypeMismatch(
                            "PathGet requires Struct or Variant",
                        ));
                    }
                };
            }
            Ok(cur)
        }
        ExprNode::Binary(op, lhs, rhs) => {
            if op.to_cmp_op().is_some() || matches!(op, BinaryOp::And | BinaryOp::Or) {
                return Ok(LogicalType::Bool);
            }
            let lt = unwrap_dict_type(&infer_arena_expr_type(input_schema, arena, lhs)?);
            let rt = unwrap_dict_type(&infer_arena_expr_type(input_schema, arena, rhs)?);
            if matches!(lt, LogicalType::Null) || matches!(rt, LogicalType::Null) {
                return Ok(LogicalType::Null);
            }
            if matches!(lt, LogicalType::Variant) || matches!(rt, LogicalType::Variant) {
                return Ok(LogicalType::Variant);
            }
            if matches!(op, BinaryOp::Add)
                && matches!(lt, LogicalType::Utf8)
                && matches!(rt, LogicalType::Utf8)
            {
                return Ok(LogicalType::Utf8);
            }
            if matches!(op, BinaryOp::Add | BinaryOp::Sub)
                && let Some((precision, scale, _, _)) = decimal_add_sub_type(&lt, &rt)
            {
                return Ok(LogicalType::Decimal { precision, scale });
            }
            let rank = |t: &LogicalType| match t {
                LogicalType::Int32
                | LogicalType::Decimal {
                    precision: 0..=9, ..
                } => Some(0u8),
                LogicalType::Int64
                | LogicalType::Decimal {
                    precision: 10..=18, ..
                } => Some(1),
                LogicalType::UInt64 => Some(2),
                LogicalType::Decimal { .. } => Some(3),
                LogicalType::Float64 => Some(4),
                _ => None,
            };
            let (Some(lr), Some(rr)) = (rank(&lt), rank(&rt)) else {
                return Err(EngineError::TypeMismatch(
                    "arithmetic expression requires numeric operands",
                ));
            };
            Ok(match lr.max(rr) {
                4 => LogicalType::Float64,
                3 => LogicalType::Decimal {
                    precision: 38,
                    scale: 0,
                },
                2 if lr == 2 && rr == 2 => LogicalType::UInt64,
                2 => LogicalType::Decimal {
                    precision: 38,
                    scale: 0,
                },
                1 => LogicalType::Int64,
                _ => LogicalType::Int32,
            })
        }
    }
}

pub(crate) fn compact_outliers_by_sel<'src>(
    mask: Option<&ValidityBitmap>,
    rows: Option<&OutlierRows<'src>>,
    sel: &[u32],
) -> (Option<ValidityBitmap>, Option<OutlierRows<'src>>) {
    let outlier_mask = mask.and_then(|bm| {
        let c = bm.compact_by_sel(sel);
        (c.count_valid() > 0).then_some(c)
    });
    let outlier_rows = rows.and_then(|rs| rs.compact_by_sel(sel));
    (outlier_mask, outlier_rows)
}

/// Evaluates projection `exprs` over `batch`, emitting a dense projected [`VectorBatch`].
///
/// [`Expr::Col`] entries pass columns through directly (zero-copy for backing buffers) when no
/// selection vector is active, and materialize arithmetic/cast expressions via vectorized loops.
/// Backing buffers are owned per column and compacted when dead buffer memory dominates.
pub fn apply_project<'src>(
    batch: &VectorBatch<'src>,
    exprs: &[Expr],
    dialect: EvalDialect,
) -> Result<VectorBatch<'src>, EngineError> {
    let mut arena = ExprArena::new();
    let ids: Vec<ExprId> = exprs.iter().map(|e| arena.lower_expr(e)).collect();
    apply_project_arena(batch, &arena, &ids, dialect)
}

/// Evaluates arena-indexed projection `exprs` inside `arena` over `batch`, emitting a dense
/// projected [`VectorBatch`].
pub fn apply_project_arena<'src>(
    batch: &VectorBatch<'src>,
    arena: &ExprArena,
    exprs: &[ExprId],
    dialect: EvalDialect,
) -> Result<VectorBatch<'src>, EngineError> {
    let preserve_outliers =
        batch.has_outliers() && matches!(dialect, EvalDialect::Jq2vl | EvalDialect::Sq);
    let mut columns = Vec::with_capacity(exprs.len());
    for &expr in exprs {
        let col = match arena.node(expr) {
            Some(ExprNode::Col(col_id)) => {
                let idx = col_id.0 as usize;
                let mut cloned = batch
                    .columns
                    .get(idx)
                    .ok_or(EngineError::ColumnOutOfBounds {
                        index: idx,
                        num_columns: batch.columns.len(),
                    })?
                    .clone();
                if let Some(sel) = &batch.sel {
                    cloned.compact_by_sel(sel);
                }
                cloned
            }
            Some(_) => eval_project_expr(batch, arena, expr, dialect, preserve_outliers)?,
            None => return Err(EngineError::InvalidPlan("ExprId out of bounds")),
        };
        columns.push(col);
    }
    let outliers = match &batch.sel {
        Some(sel) => compact_outliers_by_sel(
            batch.outlier_mask.as_ref(),
            batch.outlier_rows.as_ref(),
            sel,
        ),
        None => (batch.outlier_mask.clone(), batch.outlier_rows.clone()),
    };
    Ok(finish_project_batch(
        columns,
        batch.len(),
        batch.batch_seq,
        batch.batch_sub_seq,
        outliers,
    ))
}

/// Evaluates arena-indexed projection `exprs` over an owned `batch`, moving passthrough columns
/// directly without cloning whenever each source column is referenced at most once.
pub fn apply_project_arena_owned<'src>(
    mut batch: VectorBatch<'src>,
    arena: &ExprArena,
    exprs: &[ExprId],
    dialect: EvalDialect,
) -> Result<VectorBatch<'src>, EngineError> {
    let preserve_outliers =
        batch.has_outliers() && matches!(dialect, EvalDialect::Jq2vl | EvalDialect::Sq);
    let ncols = batch.columns.len();
    let mut col_refs = alloc::vec![0u32; ncols];
    let mut computed = Vec::with_capacity(exprs.len());
    for &expr in exprs {
        match arena.node(expr) {
            Some(ExprNode::Col(col_id)) => {
                let idx = col_id.0 as usize;
                super::check_col(idx, ncols)?;
                col_refs[idx] += 1;
                computed.push(None);
            }
            Some(_) => computed.push(Some(eval_project_expr(
                &batch,
                arena,
                expr,
                dialect,
                preserve_outliers,
            )?)),
            None => return Err(EngineError::InvalidPlan("ExprId out of bounds")),
        }
    }
    let (raw_len, batch_seq, batch_sub_seq, sel) = (
        batch.len(),
        batch.batch_seq,
        batch.batch_sub_seq,
        batch.sel.take(),
    );
    let outliers = match &sel {
        Some(s) => {
            compact_outliers_by_sel(batch.outlier_mask.as_ref(), batch.outlier_rows.as_ref(), s)
        }
        None => (batch.outlier_mask.take(), batch.outlier_rows.take()),
    };
    let mut slots: Vec<Option<ColumnVector<'src>>> = batch.columns.into_iter().map(Some).collect();
    let columns = exprs
        .iter()
        .zip(computed)
        .map(|(&expr, comp)| {
            comp.unwrap_or_else(|| {
                let Some(ExprNode::Col(col_id)) = arena.node(expr) else {
                    unreachable!()
                };
                let idx = col_id.0 as usize;
                col_refs[idx] -= 1;
                let mut c = if col_refs[idx] == 0 {
                    slots[idx].take().expect("passthrough column slot")
                } else {
                    slots[idx]
                        .as_ref()
                        .expect("passthrough column slot")
                        .clone()
                };
                if let Some(s) = &sel {
                    c.compact_by_sel(s);
                }
                c
            })
        })
        .collect();
    Ok(finish_project_batch(
        columns,
        raw_len,
        batch_seq,
        batch_sub_seq,
        outliers,
    ))
}

fn finish_project_batch<'src>(
    columns: Vec<ColumnVector<'src>>,
    raw_len: usize,
    batch_seq: u64,
    batch_sub_seq: u32,
    (outlier_mask, outlier_rows): (Option<ValidityBitmap>, Option<OutlierRows<'src>>),
) -> VectorBatch<'src> {
    let mut out = VectorBatch {
        columns,
        sel: None,
        raw_len,
        batch_seq,
        batch_sub_seq,
        outlier_mask,
        outlier_rows,
    };
    out.compact_dead_buffers();
    out
}

fn eval_project_expr<'src>(
    batch: &VectorBatch<'src>,
    arena: &ExprArena,
    expr: ExprId,
    dialect: EvalDialect,
    preserve_outliers: bool,
) -> Result<ColumnVector<'src>, EngineError> {
    if preserve_outliers {
        let (col, err_mask) = eval_expr_arena_capturing(batch, arena, expr, dialect)?;
        for &(r, code) in err_mask.entries() {
            let phys = batch
                .sel
                .as_ref()
                .map_or(r as usize, |s| s[r as usize] as usize);
            if !batch.is_outlier(phys) {
                return Err(code.into_engine_error());
            }
        }
        Ok(col)
    } else {
        eval_expr_arena(batch, arena, expr, dialect)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::columnar::{ColumnData, ScalarValue};
    use alloc::vec;

    #[test]
    fn project_passthrough_arithmetic_and_cast() {
        let mut batch =
            VectorBatch::new_with_schema(&[LogicalType::Int64, LogicalType::Float64], 4);
        if let ColumnData::FlatI64(v) = &mut batch.columns[0].data {
            v.extend_from_slice(&[2, 4, 6]);
        }
        if let ColumnData::FlatF64(v) = &mut batch.columns[1].data {
            v.extend_from_slice(&[1.5, 2.5, 3.5]);
        }
        batch.raw_len = 3;

        let exprs = vec![
            Expr::col(0),
            Expr::binary(BinaryOp::Mul, Expr::col(0), Expr::col(1)),
            Expr::cast(Expr::col(0), LogicalType::Utf8),
        ];
        let schema = project_schema(&[LogicalType::Int64, LogicalType::Float64], &exprs).unwrap();
        assert_eq!(
            schema,
            vec![LogicalType::Int64, LogicalType::Float64, LogicalType::Utf8]
        );

        let out = apply_project(&batch, &exprs, EvalDialect::Sql3vl).unwrap();
        assert_eq!(out.len(), 3);
        assert_eq!(
            out.columns[1].slice_row_scalar(0),
            ScalarValue::Float64(3.0)
        );
        assert_eq!(
            out.columns[1].slice_row_scalar(2),
            ScalarValue::Float64(21.0)
        );
        assert_eq!(
            out.columns[2].slice_row_scalar(1),
            ScalarValue::Utf8(alloc::string::String::from("4"))
        );
    }

    #[test]
    fn project_decimal_10_to_18_preserves_scale_and_feeds_topk() {
        use crate::ir::{CmpMode, SortKey};

        let dec_ty = LogicalType::Decimal {
            precision: 12,
            scale: 2,
        };
        let dec_out = LogicalType::Decimal {
            precision: 13,
            scale: 2,
        };
        let mut batch = VectorBatch::new_with_schema(&[dec_ty.clone(), dec_ty.clone()], 4);
        if let ColumnData::FlatI64(v) = &mut batch.columns[0].data {
            v.extend_from_slice(&[100_000_000_000, 250_000_000_000, 50_000_000_000]);
        }
        if let ColumnData::FlatI64(v) = &mut batch.columns[1].data {
            v.extend_from_slice(&[25_000_000_000, 75_000_000_000, 10_000_000_000]);
        }
        batch.raw_len = 3;

        let exprs = vec![Expr::binary(BinaryOp::Add, Expr::col(0), Expr::col(1))];
        let out_schema = project_schema(&[dec_ty.clone(), dec_ty], &exprs).unwrap();
        assert_eq!(out_schema, vec![dec_out.clone()]);

        let projected = apply_project(&batch, &exprs, EvalDialect::Sql3vl).unwrap();
        assert_eq!(projected.columns[0].logical_type, dec_out);
        let mut topk = super::super::TopKCollector::new(
            out_schema,
            vec![SortKey::desc(0)],
            2,
            CmpMode::Sql3vl,
        )
        .unwrap();
        topk.push_batch(&projected).unwrap();
        let top = topk.finish();
        assert_eq!(top.len(), 1);
        assert_eq!(top[0].len(), 2);
        assert_eq!(
            top[0].columns[0].slice_row_typed_scalar(0),
            ScalarValue::Decimal128 {
                value: 325_000_000_000,
                precision: 13,
                scale: 2,
            }
        );
        assert_eq!(
            top[0].columns[0].slice_row_typed_scalar(1),
            ScalarValue::Decimal128 {
                value: 125_000_000_000,
                precision: 13,
                scale: 2,
            }
        );

        // Mixed-scale Decimal(10, 2) + Decimal(10, 4) infers Decimal(13, 4) and matches apply_project.
        let d2 = LogicalType::Decimal {
            precision: 10,
            scale: 2,
        };
        let d4 = LogicalType::Decimal {
            precision: 10,
            scale: 4,
        };
        let mixed_batch = VectorBatch {
            columns: vec![
                ColumnVector::new(d2.clone(), ColumnData::FlatI128(vec![1050])),
                ColumnVector::new(d4.clone(), ColumnData::FlatI128(vec![12500])),
            ],
            sel: None,
            raw_len: 1,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        let mixed_schema = project_schema(&[d2, d4], &exprs).unwrap();
        let mixed_proj = apply_project(&mixed_batch, &exprs, EvalDialect::Sql3vl).unwrap();
        assert_eq!(
            mixed_schema,
            vec![LogicalType::Decimal {
                precision: 13,
                scale: 4,
            }]
        );
        assert_eq!(mixed_proj.columns[0].logical_type, mixed_schema[0]);
        assert_eq!(
            mixed_proj.columns[0].slice_row_typed_scalar(0),
            ScalarValue::Decimal128 {
                value: 117_500,
                precision: 13,
                scale: 4,
            }
        );
    }

    #[test]
    fn infer_expr_type_handles_variant_and_utf8_and_project_sink_avoids_dead_buffers() {
        use crate::model::columnar::{
            BufferBacking, ColSpec, ColumnarProjectSink, ColumnarProjectState, Duplicates,
            NumericDriftMode, ProjectionPlan, TrackedBuf,
        };
        use crate::model::{DemandSink, NodeKind, NodeRole};

        // 1. infer_expr_type returns Variant for Variant arithmetic and Utf8 for Utf8 + Utf8.
        let s_var = [LogicalType::Variant, LogicalType::Int64];
        assert_eq!(
            project_schema(
                &s_var,
                &[Expr::binary(BinaryOp::Add, Expr::col(0), Expr::col(1))]
            )
            .unwrap(),
            vec![LogicalType::Variant]
        );
        let s_str = [LogicalType::Utf8, LogicalType::Utf8];
        assert_eq!(
            project_schema(
                &s_str,
                &[Expr::binary(BinaryOp::Add, Expr::col(0), Expr::col(1))]
            )
            .unwrap(),
            vec![LogicalType::Utf8]
        );
        assert!(
            project_schema(
                &s_str,
                &[Expr::binary(BinaryOp::Sub, Expr::col(0), Expr::col(1))]
            )
            .is_err()
        );

        // 2. ColumnarProjectSink drops unused chunk buffers on pure-numeric batches and supports
        //    on_scalar_bytes / on_typed_scalar without aborting.
        let plan = ProjectionPlan::compile(
            &[(&["n"], ColSpec::Int64), (&["v"], ColSpec::AdaptiveNumeric)],
            Duplicates::First,
            NumericDriftMode::Sql3vl,
        )
        .unwrap();
        let mut batch = VectorBatch::new_with_schema(plan.schema(), 4);
        let dummy_chunk = BufferBacking::from_tracked(alloc::sync::Arc::new(TrackedBuf::new(
            alloc::vec![0u8; 4096],
        )));
        let mut state = ColumnarProjectState::new(&plan);
        {
            let mut sink = ColumnarProjectSink::new(
                &plan,
                &mut batch,
                &mut state,
                b"",
                None,
                Some(&dummy_chunk),
                0,
            );
            let mut regs = sink.init_regs();
            (regs, _) = sink.on_open(regs, 0, NodeKind::Object, NodeRole::Value);
            (regs, _) = sink.on_scalar_bytes(regs, b"n", NodeKind::String, NodeRole::Key, 0);
            (regs, _) = sink.on_typed_scalar(regs, 42, 0, NodeKind::Int, NodeRole::Value, 0);
            (regs, _) = sink.on_scalar_bytes(regs, b"v", NodeKind::String, NodeRole::Key, 0);
            (regs, _) = sink.on_scalar_bytes(
                regs,
                b"variant_string_longer_than_inline_twelve_bytes",
                NodeKind::String,
                NodeRole::Value,
                0,
            );
            let _ = sink.on_close(regs, 0, NodeKind::Object);
        }
        state.finish_batch(&mut batch, None).unwrap();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch.columns[0].slice_row_scalar(0), ScalarValue::Int64(42));
        // Only the variant pack buffer should be attached — not the unused 4 KiB raw chunk!
        if let ColumnData::Variant(vc) = &batch.columns[1].data {
            assert!(vc.buffers.iter().all(|b| b.len() < 4096));
        }
    }

    #[test]
    fn project_schema_matches_apply_project_for_neg_u64_utf8_add_and_variant_arith() {
        use crate::model::columnar::{
            BufferBackingList, ColumnData, ScalarValue, StringView, VARIANT_EMPTY_METADATA,
            VariantColumn, variant_enc,
        };

        let mut vraw = Vec::new();
        variant_enc::encode_i64(&mut vraw, 30);
        let vc = VariantColumn::from_parts(
            VARIANT_EMPTY_METADATA.to_vec(),
            vec![StringView::new_inline(&vraw)],
            BufferBackingList::Empty,
        );
        let schema = [LogicalType::UInt64, LogicalType::Utf8, LogicalType::Variant];
        let batch = VectorBatch {
            columns: vec![
                ColumnVector::new(LogicalType::UInt64, ColumnData::FlatU64(vec![10])),
                ColumnVector::new(
                    LogicalType::Utf8,
                    ColumnData::StringView {
                        views: vec![StringView::new_inline(b"hi")],
                        buffers: BufferBackingList::Empty,
                    },
                ),
                ColumnVector::new(
                    LogicalType::Variant,
                    ColumnData::Variant(alloc::boxed::Box::new(vc)),
                ),
            ],
            sel: None,
            raw_len: 1,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        let exprs = [
            Expr::unary(UnaryOp::Neg, Expr::col(0)),
            Expr::binary(BinaryOp::Add, Expr::col(1), Expr::col(1)),
            Expr::binary(
                BinaryOp::Add,
                Expr::col(2),
                Expr::lit(ScalarValue::Int64(12)),
            ),
        ];
        let inferred = project_schema(&schema, &exprs).unwrap();
        let projected = apply_project(&batch, &exprs, EvalDialect::Sql3vl).unwrap();
        let actual: Vec<LogicalType> = projected
            .columns
            .iter()
            .map(|c| c.logical_type.clone())
            .collect();
        assert_eq!(inferred, actual);
        assert_eq!(
            projected.columns[0].slice_row_scalar(0),
            ScalarValue::Int128(-10)
        );
        assert_eq!(
            projected.columns[1].slice_row_scalar(0),
            ScalarValue::Utf8(alloc::string::String::from("hihi"))
        );
        assert_eq!(
            projected.columns[2].slice_row_scalar(0),
            ScalarValue::Int64(42)
        );
    }
}
