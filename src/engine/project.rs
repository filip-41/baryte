//! Vectorized column projection with zero-copy pass-through and arithmetic/cast evaluation.

use alloc::vec::Vec;

use crate::ir::{BinaryOp, BuiltinId, EvalDialect, Expr, ExprArena, ExprId, ExprNode, UnaryOp};
use crate::model::columnar::{ColumnVector, LogicalType, OutlierRows, ValidityBitmap, VectorBatch};

use super::eval_ops::scalar_logical_type;
use super::filter::{eval_expr_arena, eval_expr_arena_capturing};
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
            match builtin {
                BuiltinId::StrLen if args.len() == 1 => Ok(LogicalType::Int64),
                BuiltinId::Lower | BuiltinId::Upper if args.len() == 1 => Ok(LogicalType::Utf8),
                BuiltinId::Abs if args.len() == 1 => {
                    infer_arena_expr_type(input_schema, arena, args[0])
                }
                BuiltinId::Coalesce if !args.is_empty() => {
                    let mut common: Option<LogicalType> = None;
                    for &a in args {
                        let ty = unwrap_dict_type(&infer_arena_expr_type(input_schema, arena, a)?);
                        if !matches!(ty, LogicalType::Null) {
                            match &common {
                                None => common = Some(ty),
                                Some(prev) if prev != &ty => return Ok(LogicalType::Variant),
                                _ => {}
                            }
                        }
                    }
                    Ok(common.unwrap_or(LogicalType::Null))
                }
                _ => Err(EngineError::InvalidPlan("invalid builtin argument count")),
            }
        }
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
    let mut columns: Vec<ColumnVector<'src>> = Vec::with_capacity(exprs.len());

    for &expr in exprs {
        match arena.node(expr) {
            Some(ExprNode::Col(col_id)) => {
                let idx = col_id.0 as usize;
                let col = batch
                    .columns
                    .get(idx)
                    .ok_or(EngineError::ColumnOutOfBounds {
                        index: idx,
                        num_columns: batch.columns.len(),
                    })?;
                let mut cloned = col.clone();
                if let Some(sel) = &batch.sel {
                    cloned.compact_by_sel(sel);
                }
                columns.push(cloned);
            }
            Some(_) if preserve_outliers => {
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
                columns.push(col);
            }
            Some(_) => {
                columns.push(eval_expr_arena(batch, arena, expr, dialect)?);
            }
            None => return Err(EngineError::InvalidPlan("ExprId out of bounds")),
        }
    }

    let (outlier_mask, outlier_rows) = match &batch.sel {
        Some(sel) => compact_outliers_by_sel(
            batch.outlier_mask.as_ref(),
            batch.outlier_rows.as_ref(),
            sel,
        ),
        None => (batch.outlier_mask.clone(), batch.outlier_rows.clone()),
    };

    let mut out = VectorBatch {
        columns,
        sel: None,
        raw_len: batch.len(),
        batch_seq: batch.batch_seq,
        batch_sub_seq: batch.batch_sub_seq,
        outlier_mask,
        outlier_rows,
    };
    out.compact_dead_buffers();
    Ok(out)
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
    fn project_decimal_10_to_18_infers_int64_and_feeds_topk() {
        use crate::ir::{CmpMode, SortKey};

        let dec_ty = LogicalType::Decimal {
            precision: 12,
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
        assert_eq!(out_schema, vec![LogicalType::Int64]);

        let projected = apply_project(&batch, &exprs, EvalDialect::Sql3vl).unwrap();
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
            top[0].columns[0].slice_row_scalar(0),
            ScalarValue::Int64(325_000_000_000)
        );
        assert_eq!(
            top[0].columns[0].slice_row_scalar(1),
            ScalarValue::Int64(125_000_000_000)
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
