//! Vectorized column projection with zero-copy pass-through and arithmetic/cast evaluation.

use alloc::vec::Vec;

use crate::ir::{BinaryOp, EvalDialect, Expr, UnaryOp};
use crate::model::columnar::{LogicalType, VectorBatch};

use super::EngineError;
use super::filter::{eval_expr_with_bufs, scalar_logical_type};

/// Computes the output schema produced by applying `exprs` to an `input_schema`.
pub fn project_schema(
    input_schema: &[LogicalType],
    exprs: &[Expr],
) -> Result<Vec<LogicalType>, EngineError> {
    let mut out = Vec::with_capacity(exprs.len());
    for e in exprs {
        out.push(infer_expr_type(input_schema, e)?);
    }
    Ok(out)
}

fn infer_expr_type(input_schema: &[LogicalType], expr: &Expr) -> Result<LogicalType, EngineError> {
    match expr {
        Expr::Col(idx) => input_schema
            .get(*idx)
            .cloned()
            .ok_or(EngineError::ColumnOutOfBounds {
                index: *idx,
                num_columns: input_schema.len(),
            }),
        Expr::Lit(v) => Ok(scalar_logical_type(v)),
        Expr::Cast { to, .. } => Ok(to.clone()),
        Expr::Between { .. } | Expr::InList { .. } => Ok(LogicalType::Bool),
        Expr::Unary { op, arg } => match op {
            UnaryOp::IsNull | UnaryOp::IsNotNull | UnaryOp::Not => Ok(LogicalType::Bool),
            UnaryOp::Neg => infer_expr_type(input_schema, arg),
        },
        Expr::Binary { op, lhs, rhs } => {
            if op.to_cmp_op().is_some() || matches!(op, BinaryOp::And | BinaryOp::Or) {
                return Ok(LogicalType::Bool);
            }
            let lt = unwrap_dict(infer_expr_type(input_schema, lhs)?);
            let rt = unwrap_dict(infer_expr_type(input_schema, rhs)?);
            if matches!(lt, LogicalType::Null) || matches!(rt, LogicalType::Null) {
                return Ok(LogicalType::Null);
            }
            if matches!(lt, LogicalType::Float64) || matches!(rt, LogicalType::Float64) {
                Ok(LogicalType::Float64)
            } else if matches!(lt, LogicalType::Decimal { precision, .. } if precision > 18)
                || matches!(rt, LogicalType::Decimal { precision, .. } if precision > 18)
            {
                Ok(LogicalType::Decimal {
                    precision: 38,
                    scale: 0,
                })
            } else if matches!(
                lt,
                LogicalType::Int64
                    | LogicalType::Timestamp64 { .. }
                    | LogicalType::Decimal {
                        precision: 10..=18,
                        ..
                    }
            ) || matches!(
                rt,
                LogicalType::Int64
                    | LogicalType::Timestamp64 { .. }
                    | LogicalType::Decimal {
                        precision: 10..=18,
                        ..
                    }
            ) {
                Ok(LogicalType::Int64)
            } else {
                Ok(LogicalType::Int32)
            }
        }
    }
}

fn unwrap_dict(ty: LogicalType) -> LogicalType {
    match ty {
        LogicalType::Dict { value_type, .. } => *value_type,
        other => other,
    }
}

fn column_uses_string_buffers(col: &crate::model::columnar::ColumnVector) -> bool {
    match &col.data {
        crate::model::columnar::ColumnData::StringView(_) => true,
        crate::model::columnar::ColumnData::Dictionary { values, .. } => {
            column_uses_string_buffers(values)
        }
        crate::model::columnar::ColumnData::Variant(_) => true,
        _ => false,
    }
}

/// Evaluates projection `exprs` over `batch`, emitting a dense projected [`VectorBatch`].
///
/// [`Expr::Col`] entries pass columns through directly (zero-copy for backing buffers) when no
/// selection vector is active, and materialize arithmetic/cast expressions via vectorized loops.
/// Backing buffers are omitted when no projected output column contains [`crate::model::columnar::StringView`]
/// data and compacted when dead buffer memory dominates.
pub fn apply_project<'src>(
    batch: &VectorBatch<'src>,
    exprs: &[Expr],
    dialect: EvalDialect,
) -> Result<VectorBatch<'src>, EngineError> {
    let may_need_input_bufs = !batch.buffers.is_empty()
        && exprs.iter().any(|expr| match expr {
            Expr::Col(idx) => batch
                .columns
                .get(*idx)
                .is_some_and(column_uses_string_buffers),
            _ => true,
        });
    let mut buffers = if may_need_input_bufs {
        batch.buffers.clone()
    } else {
        Vec::new()
    };
    let mut columns = Vec::with_capacity(exprs.len());

    for expr in exprs {
        match expr {
            Expr::Col(idx) => {
                let col = batch
                    .columns
                    .get(*idx)
                    .ok_or(EngineError::ColumnOutOfBounds {
                        index: *idx,
                        num_columns: batch.columns.len(),
                    })?;
                let mut cloned = col.clone();
                if let Some(sel) = &batch.sel {
                    cloned.compact_by_sel(sel);
                }
                columns.push(cloned);
            }
            other => {
                columns.push(eval_expr_with_bufs(batch, other, dialect, &mut buffers)?);
            }
        }
    }

    let out_uses_bufs = columns.iter().any(column_uses_string_buffers);
    if !out_uses_bufs {
        buffers.clear();
    }

    let outlier_mask = match (&batch.outlier_mask, &batch.sel) {
        (Some(bm), Some(sel)) => {
            let c = bm.compact_by_sel(sel);
            (c.count_valid() > 0).then_some(c)
        }
        (Some(bm), None) => Some(bm.clone()),
        (None, _) => None,
    };

    let mut out = VectorBatch {
        columns,
        buffers,
        sel: None,
        raw_len: batch.len(),
        batch_seq: batch.batch_seq,
        outlier_mask,
    };
    if out_uses_bufs && !out.buffers.is_empty() {
        out.compact_dead_buffers();
    }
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
            out.columns[1].slice_row_scalar(0, &out.buffers),
            ScalarValue::Float64(3.0)
        );
        assert_eq!(
            out.columns[1].slice_row_scalar(2, &out.buffers),
            ScalarValue::Float64(21.0)
        );
        assert_eq!(
            out.columns[2].slice_row_scalar(1, &out.buffers),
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
            top[0].columns[0].slice_row_scalar(0, &top[0].buffers),
            ScalarValue::Int64(325_000_000_000)
        );
        assert_eq!(
            top[0].columns[0].slice_row_scalar(1, &top[0].buffers),
            ScalarValue::Int64(125_000_000_000)
        );
    }
}
