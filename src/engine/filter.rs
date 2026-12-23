//! Vectorized expression evaluation and selection-vector filtering.
//!
//! Fast paths delegate single-column predicates directly to
//! [`crate::model::columnar::eval_column_predicate`] and run tight flat-slice loops on non-null
//! columns so LLVM auto-vectorizes comparisons and arithmetic.

use alloc::string::ToString;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::ir::{
    BinaryOp, CmpMode, EvalDialect, Expr, SortKey, UnaryOp, try_lower_compatible_conjunct_with,
};
use crate::model::columnar::{
    BufferBacking, CmpOp, ColumnData, ColumnVector, LogicalType, ScalarValue, StringView,
    ValidityBitmap, VectorBatch, eval_column_predicate,
};

use super::EngineError;
use super::sort::{cmp_scalars, col_row_is_null};

#[inline(always)]
fn eval_ord(ord: Ordering, cmp: CmpOp) -> bool {
    match cmp {
        CmpOp::Eq => ord == Ordering::Equal,
        CmpOp::Ne => ord != Ordering::Equal,
        CmpOp::Lt => ord == Ordering::Less,
        CmpOp::Le => ord != Ordering::Greater,
        CmpOp::Gt => ord == Ordering::Greater,
        CmpOp::Ge => ord != Ordering::Less,
    }
}

#[inline(always)]
fn eval_f64_cmp(a: f64, b: f64, cmp: CmpOp) -> bool {
    match cmp {
        CmpOp::Eq => a == b,
        CmpOp::Ne => a != b,
        CmpOp::Lt => a < b,
        CmpOp::Le => a <= b,
        CmpOp::Gt => a > b,
        CmpOp::Ge => a >= b,
    }
}

fn try_fast_col_col_cmp(
    batch: &VectorBatch<'_>,
    lhs_idx: usize,
    rhs_idx: usize,
    cmp: CmpOp,
    sel_out: &mut Vec<u32>,
) -> bool {
    let (Some(lc), Some(rc)) = (batch.columns.get(lhs_idx), batch.columns.get(rhs_idx)) else {
        return false;
    };
    if lc.validity.is_some() || rc.validity.is_some() {
        return false;
    }
    let raw_len = batch.raw_len;
    let sel_in = batch.sel.as_deref();
    sel_out.clear();

    match (&lc.data, &rc.data) {
        (ColumnData::FlatI64(a), ColumnData::FlatI64(b)) => {
            match sel_in {
                None => {
                    for i in 0..raw_len {
                        if eval_ord(a[i].cmp(&b[i]), cmp) {
                            sel_out.push(i as u32);
                        }
                    }
                }
                Some(sel) => {
                    for &r in sel {
                        let i = r as usize;
                        if eval_ord(a[i].cmp(&b[i]), cmp) {
                            sel_out.push(r);
                        }
                    }
                }
            }
            true
        }
        (ColumnData::FlatI32(a), ColumnData::FlatI32(b)) => {
            match sel_in {
                None => {
                    for i in 0..raw_len {
                        if eval_ord(a[i].cmp(&b[i]), cmp) {
                            sel_out.push(i as u32);
                        }
                    }
                }
                Some(sel) => {
                    for &r in sel {
                        let i = r as usize;
                        if eval_ord(a[i].cmp(&b[i]), cmp) {
                            sel_out.push(r);
                        }
                    }
                }
            }
            true
        }
        (ColumnData::FlatF64(a), ColumnData::FlatF64(b)) => {
            match sel_in {
                None => {
                    for i in 0..raw_len {
                        if eval_f64_cmp(a[i], b[i], cmp) {
                            sel_out.push(i as u32);
                        }
                    }
                }
                Some(sel) => {
                    for &r in sel {
                        let i = r as usize;
                        if eval_f64_cmp(a[i], b[i], cmp) {
                            sel_out.push(r);
                        }
                    }
                }
            }
            true
        }
        (ColumnData::FlatBool(a), ColumnData::FlatBool(b)) => {
            match sel_in {
                None => {
                    for i in 0..raw_len {
                        if eval_ord((a[i] != 0).cmp(&(b[i] != 0)), cmp) {
                            sel_out.push(i as u32);
                        }
                    }
                }
                Some(sel) => {
                    for &r in sel {
                        let i = r as usize;
                        if eval_ord((a[i] != 0).cmp(&(b[i] != 0)), cmp) {
                            sel_out.push(r);
                        }
                    }
                }
            }
            true
        }
        (ColumnData::StringView(a), ColumnData::StringView(b)) => {
            let bufs = &batch.buffers;
            match sel_in {
                None => {
                    for i in 0..raw_len {
                        let m = match cmp {
                            CmpOp::Eq => a[i].eq_with_buffers(&b[i], bufs, bufs),
                            CmpOp::Ne => !a[i].eq_with_buffers(&b[i], bufs, bufs),
                            _ => eval_ord(a[i].cmp_with_buffers(&b[i], bufs, bufs), cmp),
                        };
                        if m {
                            sel_out.push(i as u32);
                        }
                    }
                }
                Some(sel) => {
                    for &r in sel {
                        let i = r as usize;
                        let m = match cmp {
                            CmpOp::Eq => a[i].eq_with_buffers(&b[i], bufs, bufs),
                            CmpOp::Ne => !a[i].eq_with_buffers(&b[i], bufs, bufs),
                            _ => eval_ord(a[i].cmp_with_buffers(&b[i], bufs, bufs), cmp),
                        };
                        if m {
                            sel_out.push(r);
                        }
                    }
                }
            }
            true
        }
        _ => false,
    }
}

/// Evaluates `expr` as a filter predicate over `batch`, updating `batch.sel`, compacting when
/// fewer than 25% of rows remain active, and compacting dead string backing buffers.
pub fn apply_filter(
    batch: &mut VectorBatch<'_>,
    expr: &Expr,
    dialect: EvalDialect,
    sel_scratch: &mut Vec<u32>,
) -> Result<(), EngineError> {
    if batch.is_empty() {
        return Ok(());
    }

    apply_filter_inner(batch, expr, dialect, sel_scratch)?;
    batch.compact_if_sparse(1, 4);
    batch.compact_dead_buffers();
    Ok(())
}

fn apply_filter_inner(
    batch: &mut VectorBatch<'_>,
    expr: &Expr,
    dialect: EvalDialect,
    sel_scratch: &mut Vec<u32>,
) -> Result<(), EngineError> {
    if batch.is_empty() {
        return Ok(());
    }

    if let Expr::Binary {
        op: BinaryOp::And,
        lhs,
        rhs,
    } = expr
    {
        apply_filter_inner(batch, lhs, dialect, sel_scratch)?;
        if !batch.is_empty() {
            apply_filter_inner(batch, rhs, dialect, sel_scratch)?;
        }
        return Ok(());
    }

    // Fast path 1: tight column predicate when semantics match SQL 3VL `eval_column_predicate`.
    if let Some(pred) = try_lower_compatible_conjunct_with(
        expr,
        |idx| batch.columns.get(idx).map(|c| &c.logical_type),
        dialect,
    ) {
        let col = &batch.columns[pred.col];
        eval_column_predicate(
            col,
            &batch.buffers,
            &pred.op,
            batch.sel.as_deref(),
            batch.raw_len,
            sel_scratch,
        );
        batch.apply_selection(sel_scratch.clone());
        return Ok(());
    }

    // Fast path 2: Direct flat non-null `Col op Col` comparison.
    if let Expr::Binary { op, lhs, rhs } = expr
        && let Some(cmp) = op.to_cmp_op()
        && let (Expr::Col(l), Expr::Col(r)) = (lhs.as_ref(), rhs.as_ref())
        && try_fast_col_col_cmp(batch, *l, *r, cmp, sel_scratch)
    {
        batch.apply_selection(sel_scratch.clone());
        return Ok(());
    }

    // General path: evaluate expression over active rows and filter truthy rows.
    let mut extra_bufs: Vec<BufferBacking<'_>> = batch.buffers.clone();
    let evaluated = eval_expr_with_bufs(batch, expr, dialect, &mut extra_bufs)?;
    let n = batch.len();
    sel_scratch.clear();
    sel_scratch.reserve(n);

    match &evaluated.data {
        ColumnData::FlatBool(vals) => {
            if let Some(sel) = &batch.sel {
                for (i, &phys) in sel.iter().enumerate() {
                    if evaluated.is_valid(i) && vals[i] != 0 {
                        sel_scratch.push(phys);
                    }
                }
            } else {
                for (i, &val) in vals.iter().enumerate().take(n) {
                    if evaluated.is_valid(i) && val != 0 {
                        sel_scratch.push(i as u32);
                    }
                }
            }
        }
        ColumnData::Constant { value, .. } => {
            let keep = match dialect {
                EvalDialect::Sql3vl | EvalDialect::Sq => matches!(value, ScalarValue::Bool(true)),
                EvalDialect::Jq2vl => {
                    !matches!(value, ScalarValue::Null | ScalarValue::Bool(false))
                }
            };
            if keep {
                return Ok(());
            }
        }
        _ => {
            if dialect == EvalDialect::Jq2vl {
                if let Some(sel) = &batch.sel {
                    for (i, &phys) in sel.iter().enumerate() {
                        if evaluated.is_valid(i) {
                            sel_scratch.push(phys);
                        }
                    }
                } else {
                    for i in 0..n {
                        if evaluated.is_valid(i) {
                            sel_scratch.push(i as u32);
                        }
                    }
                }
            } else {
                return Err(EngineError::TypeMismatch(
                    "filter expression must evaluate to Bool",
                ));
            }
        }
    }

    batch.apply_selection(sel_scratch.clone());
    Ok(())
}

/// Evaluates `expr` over the active rows of `batch`, returning a dense [`ColumnVector`] of length
/// `batch.len()` paired with the [`BufferBacking`] slice required to resolve any out-of-line
/// [`StringView`]s in the returned column.
pub fn eval_expr<'src>(
    batch: &VectorBatch<'src>,
    expr: &Expr,
    dialect: EvalDialect,
) -> Result<(ColumnVector, Vec<BufferBacking<'src>>), EngineError> {
    let mut bufs = batch.buffers.clone();
    let col = eval_expr_with_bufs(batch, expr, dialect, &mut bufs)?;
    Ok((col, bufs))
}

/// Evaluates `expr` over the active rows of `batch`, appending any newly allocated string backing
/// buffers into `out_bufs` (which is initialized with or already contains `batch.buffers`).
pub(crate) fn eval_expr_with_bufs<'src>(
    batch: &VectorBatch<'src>,
    expr: &Expr,
    dialect: EvalDialect,
    out_bufs: &mut Vec<BufferBacking<'src>>,
) -> Result<ColumnVector, EngineError> {
    let len = batch.len();
    match expr {
        Expr::Col(idx) => {
            let col = batch
                .columns
                .get(*idx)
                .ok_or(EngineError::ColumnOutOfBounds {
                    index: *idx,
                    num_columns: batch.columns.len(),
                })?;
            let mut out = col.clone();
            if let Some(sel) = &batch.sel {
                out.compact_by_sel(sel);
            }
            Ok(out)
        }
        Expr::Lit(val) => Ok(ColumnVector {
            logical_type: scalar_logical_type(val),
            data: ColumnData::Constant {
                value: val.clone(),
                len,
            },
            validity: None,
        }),
        Expr::Unary { op, arg } => {
            let v = eval_expr_with_bufs(batch, arg, dialect, out_bufs)?;
            eval_unary(*op, &v, len, dialect)
        }
        Expr::Binary { op, lhs, rhs } => {
            let l = eval_expr_with_bufs(batch, lhs, dialect, out_bufs)?;
            let r = eval_expr_with_bufs(batch, rhs, dialect, out_bufs)?;
            eval_binary(*op, &l, &r, out_bufs, len, dialect)
        }
        Expr::Between {
            arg,
            lo,
            hi,
            lo_inclusive,
            hi_inclusive,
        } => {
            let a = eval_expr_with_bufs(batch, arg, dialect, out_bufs)?;
            let l = eval_expr_with_bufs(batch, lo, dialect, out_bufs)?;
            let h = eval_expr_with_bufs(batch, hi, dialect, out_bufs)?;
            let lo_op = if *lo_inclusive {
                BinaryOp::Ge
            } else {
                BinaryOp::Gt
            };
            let hi_op = if *hi_inclusive {
                BinaryOp::Le
            } else {
                BinaryOp::Lt
            };
            let c1 = eval_binary(lo_op, &a, &l, out_bufs, len, dialect)?;
            let c2 = eval_binary(hi_op, &a, &h, out_bufs, len, dialect)?;
            eval_binary(BinaryOp::And, &c1, &c2, out_bufs, len, dialect)
        }
        Expr::InList { arg, list } => {
            let a = eval_expr_with_bufs(batch, arg, dialect, out_bufs)?;
            if list.is_empty() {
                return Ok(ColumnVector {
                    logical_type: LogicalType::Bool,
                    data: ColumnData::FlatBool(vec![0u8; len]),
                    validity: None,
                });
            }
            let first = eval_expr_with_bufs(batch, &list[0], dialect, out_bufs)?;
            let mut acc = eval_binary(BinaryOp::Eq, &a, &first, out_bufs, len, dialect)?;
            for item in &list[1..] {
                let rhs = eval_expr_with_bufs(batch, item, dialect, out_bufs)?;
                let eq = eval_binary(BinaryOp::Eq, &a, &rhs, out_bufs, len, dialect)?;
                acc = eval_binary(BinaryOp::Or, &acc, &eq, out_bufs, len, dialect)?;
            }
            Ok(acc)
        }
        Expr::Cast { arg, to } => {
            let v = eval_expr_with_bufs(batch, arg, dialect, out_bufs)?;
            eval_cast(&v, to, out_bufs, len)
        }
    }
}

pub(crate) fn scalar_logical_type(v: &ScalarValue) -> LogicalType {
    match v {
        ScalarValue::Null => LogicalType::Null,
        ScalarValue::Bool(_) => LogicalType::Bool,
        ScalarValue::Int32(_) => LogicalType::Int32,
        ScalarValue::Int64(_) => LogicalType::Int64,
        ScalarValue::Int128(_) => LogicalType::Decimal {
            precision: 38,
            scale: 0,
        },
        ScalarValue::Float64(_) => LogicalType::Float64,
        ScalarValue::Utf8(_) => LogicalType::Utf8,
        ScalarValue::Binary(_) => LogicalType::Binary,
    }
}

fn eval_unary(
    op: UnaryOp,
    arg: &ColumnVector,
    len: usize,
    dialect: EvalDialect,
) -> Result<ColumnVector, EngineError> {
    match op {
        UnaryOp::IsNull | UnaryOp::IsNotNull => {
            let want_null = matches!(op, UnaryOp::IsNull);
            let mut out = Vec::with_capacity(len);
            for i in 0..len {
                let is_n = col_row_is_null(arg, i);
                out.push(u8::from(if want_null { is_n } else { !is_n }));
            }
            Ok(ColumnVector {
                logical_type: LogicalType::Bool,
                data: ColumnData::FlatBool(out),
                validity: None,
            })
        }
        UnaryOp::Not => {
            let two_valued = matches!(dialect, EvalDialect::Jq2vl | EvalDialect::Sq);
            let mut out = Vec::with_capacity(len);
            let mut bm = if two_valued {
                None
            } else {
                Some(ValidityBitmap::all_valid(len))
            };
            for i in 0..len {
                if col_row_is_null(arg, i) {
                    if two_valued {
                        out.push(1);
                    } else {
                        out.push(0);
                        if let Some(b) = &mut bm {
                            b.set_null(i);
                        }
                    }
                    continue;
                }
                let truthy = col_as_bool(arg, i, dialect)?;
                out.push(u8::from(!truthy));
            }
            let validity = bm.filter(|b| !b.all_are_valid());
            Ok(ColumnVector {
                logical_type: LogicalType::Bool,
                data: ColumnData::FlatBool(out),
                validity,
            })
        }
        UnaryOp::Neg => {
            let materialized = materialize_flat_if_needed(arg, len);
            let validity = materialized.validity.clone();
            match &materialized.data {
                ColumnData::FlatI32(v) => Ok(ColumnVector {
                    logical_type: materialized.logical_type.clone(),
                    data: ColumnData::FlatI32(v.iter().map(|&x| x.wrapping_neg()).collect()),
                    validity,
                }),
                ColumnData::FlatI64(v) => Ok(ColumnVector {
                    logical_type: materialized.logical_type.clone(),
                    data: ColumnData::FlatI64(v.iter().map(|&x| x.wrapping_neg()).collect()),
                    validity,
                }),
                ColumnData::FlatI128(v) => Ok(ColumnVector {
                    logical_type: materialized.logical_type.clone(),
                    data: ColumnData::FlatI128(v.iter().map(|&x| x.wrapping_neg()).collect()),
                    validity,
                }),
                ColumnData::FlatF64(v) => Ok(ColumnVector {
                    logical_type: LogicalType::Float64,
                    data: ColumnData::FlatF64(v.iter().map(|&x| -x).collect()),
                    validity,
                }),
                _ => Err(EngineError::TypeMismatch("Neg requires a numeric operand")),
            }
        }
    }
}

fn col_as_bool(col: &ColumnVector, row: usize, dialect: EvalDialect) -> Result<bool, EngineError> {
    match &col.data {
        ColumnData::FlatBool(v) => Ok(v[row] != 0),
        ColumnData::Constant { value, .. } => match value {
            ScalarValue::Bool(b) => Ok(*b),
            ScalarValue::Null => Ok(false),
            _ if dialect == EvalDialect::Jq2vl => Ok(true),
            _ => Err(EngineError::TypeMismatch("expected Bool operand")),
        },
        ColumnData::Dictionary { keys, values } => col_as_bool(values, keys[row] as usize, dialect),
        _ if dialect == EvalDialect::Jq2vl => Ok(true),
        _ => Err(EngineError::TypeMismatch("expected Bool operand")),
    }
}

fn gather_dict_slice<T: Copy>(
    col: &ColumnVector,
    keys: &[u32],
    values: &ColumnVector,
    src: &[T],
    len: usize,
    zero: T,
) -> (Vec<T>, Option<ValidityBitmap>) {
    let mut bm = ValidityBitmap::all_valid(len);
    let mut any_null = false;
    let mut out = Vec::with_capacity(len);
    for (i, &key) in keys.iter().enumerate().take(len) {
        let k = key as usize;
        if !col.is_valid(i) || !values.is_valid(k) {
            bm.set_null(i);
            any_null = true;
            out.push(zero);
        } else {
            out.push(src[k]);
        }
    }
    (out, any_null.then_some(bm))
}

fn materialize_flat_if_needed(col: &ColumnVector, len: usize) -> ColumnVector {
    match &col.data {
        ColumnData::Constant { value, .. } => match value {
            ScalarValue::Null => ColumnVector {
                logical_type: LogicalType::Null,
                data: ColumnData::Constant {
                    value: ScalarValue::Null,
                    len,
                },
                validity: Some(ValidityBitmap::all_null(len)),
            },
            ScalarValue::Bool(b) => ColumnVector {
                logical_type: LogicalType::Bool,
                data: ColumnData::FlatBool(vec![u8::from(*b); len]),
                validity: None,
            },
            ScalarValue::Int32(v) => ColumnVector {
                logical_type: LogicalType::Int32,
                data: ColumnData::FlatI32(vec![*v; len]),
                validity: None,
            },
            ScalarValue::Int64(v) => ColumnVector {
                logical_type: LogicalType::Int64,
                data: ColumnData::FlatI64(vec![*v; len]),
                validity: None,
            },
            ScalarValue::Int128(v) => ColumnVector {
                logical_type: LogicalType::Decimal {
                    precision: 38,
                    scale: 0,
                },
                data: ColumnData::FlatI128(vec![*v; len]),
                validity: None,
            },
            ScalarValue::Float64(v) => ColumnVector {
                logical_type: LogicalType::Float64,
                data: ColumnData::FlatF64(vec![*v; len]),
                validity: None,
            },
            ScalarValue::Utf8(_) | ScalarValue::Binary(_) => col.clone(),
        },
        ColumnData::Dictionary { keys, values } => match &values.data {
            ColumnData::FlatI32(v) => {
                let (data, validity) = gather_dict_slice(col, keys, values, v, len, 0);
                ColumnVector {
                    logical_type: values.logical_type.clone(),
                    data: ColumnData::FlatI32(data),
                    validity,
                }
            }
            ColumnData::FlatI64(v) => {
                let (data, validity) = gather_dict_slice(col, keys, values, v, len, 0);
                ColumnVector {
                    logical_type: values.logical_type.clone(),
                    data: ColumnData::FlatI64(data),
                    validity,
                }
            }
            ColumnData::FlatI128(v) => {
                let (data, validity) = gather_dict_slice(col, keys, values, v, len, 0);
                ColumnVector {
                    logical_type: values.logical_type.clone(),
                    data: ColumnData::FlatI128(data),
                    validity,
                }
            }
            ColumnData::FlatF64(v) => {
                let (data, validity) = gather_dict_slice(col, keys, values, v, len, 0.0);
                ColumnVector {
                    logical_type: values.logical_type.clone(),
                    data: ColumnData::FlatF64(data),
                    validity,
                }
            }
            ColumnData::FlatBool(v) => {
                let (data, validity) = gather_dict_slice(col, keys, values, v, len, 0);
                ColumnVector {
                    logical_type: values.logical_type.clone(),
                    data: ColumnData::FlatBool(data),
                    validity,
                }
            }
            ColumnData::StringView(v) => {
                let (data, validity) =
                    gather_dict_slice(col, keys, values, v, len, StringView::EMPTY);
                ColumnVector {
                    logical_type: values.logical_type.clone(),
                    data: ColumnData::StringView(data),
                    validity,
                }
            }
            _ => col.clone(),
        },
        _ => col.clone(),
    }
}

fn combine_validity(
    a: Option<&ValidityBitmap>,
    b: Option<&ValidityBitmap>,
    len: usize,
) -> Option<ValidityBitmap> {
    match (a, b) {
        (None, None) => None,
        (Some(va), None) => Some(va.clone()),
        (None, Some(vb)) => Some(vb.clone()),
        (Some(va), Some(vb)) => {
            let mut out = ValidityBitmap::with_capacity(len);
            for i in 0..len {
                out.push(va.is_valid(i) && vb.is_valid(i));
            }
            if out.all_are_valid() { None } else { Some(out) }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NumKind {
    I32,
    I64,
    I128,
    F64,
}

fn num_kind(col: &ColumnVector) -> Option<NumKind> {
    match &col.data {
        ColumnData::FlatI32(_) => Some(NumKind::I32),
        ColumnData::FlatI64(_) => Some(NumKind::I64),
        ColumnData::FlatI128(_) => Some(NumKind::I128),
        ColumnData::FlatF64(_) => Some(NumKind::F64),
        ColumnData::Constant { value, .. } => match value {
            ScalarValue::Int32(_) => Some(NumKind::I32),
            ScalarValue::Int64(_) => Some(NumKind::I64),
            ScalarValue::Int128(_) => Some(NumKind::I128),
            ScalarValue::Float64(_) => Some(NumKind::F64),
            _ => None,
        },
        ColumnData::Dictionary { values, .. } => num_kind(values),
        _ => None,
    }
}

fn promote_num(a: NumKind, b: NumKind) -> NumKind {
    if a == NumKind::F64 || b == NumKind::F64 {
        NumKind::F64
    } else if a == NumKind::I128 || b == NumKind::I128 {
        NumKind::I128
    } else if a == NumKind::I64 || b == NumKind::I64 {
        NumKind::I64
    } else {
        NumKind::I32
    }
}

fn to_f64_vec(col: &ColumnVector, len: usize) -> Vec<f64> {
    match &col.data {
        ColumnData::FlatF64(v) => v.clone(),
        ColumnData::FlatI64(v) => v.iter().map(|&x| x as f64).collect(),
        ColumnData::FlatI32(v) => v.iter().map(|&x| f64::from(x)).collect(),
        ColumnData::FlatI128(v) => v.iter().map(|&x| x as f64).collect(),
        _ => vec![0.0; len],
    }
}

fn to_i64_vec(col: &ColumnVector, len: usize) -> Vec<i64> {
    match &col.data {
        ColumnData::FlatI64(v) => v.clone(),
        ColumnData::FlatI32(v) => v.iter().map(|&x| i64::from(x)).collect(),
        _ => vec![0; len],
    }
}

fn to_i128_vec(col: &ColumnVector, len: usize) -> Vec<i128> {
    match &col.data {
        ColumnData::FlatI128(v) => v.clone(),
        ColumnData::FlatI64(v) => v.iter().map(|&x| i128::from(x)).collect(),
        ColumnData::FlatI32(v) => v.iter().map(|&x| i128::from(x)).collect(),
        _ => vec![0; len],
    }
}

fn eval_binary(
    op: BinaryOp,
    lhs: &ColumnVector,
    rhs: &ColumnVector,
    bufs: &[BufferBacking<'_>],
    len: usize,
    dialect: EvalDialect,
) -> Result<ColumnVector, EngineError> {
    if matches!(op, BinaryOp::And | BinaryOp::Or) {
        return eval_logic(op, lhs, rhs, len, dialect);
    }

    // Handle Null constant short-circuit for SQL 3VL comparisons and all arithmetic ops.
    let lhs_const_null = matches!(
        lhs.data,
        ColumnData::Constant {
            value: ScalarValue::Null,
            ..
        }
    );
    let rhs_const_null = matches!(
        rhs.data,
        ColumnData::Constant {
            value: ScalarValue::Null,
            ..
        }
    );
    if lhs_const_null || rhs_const_null {
        if let Some(cmp) = op.to_cmp_op() {
            if dialect == EvalDialect::Sql3vl {
                return Ok(ColumnVector {
                    logical_type: LogicalType::Bool,
                    data: ColumnData::FlatBool(vec![0u8; len]),
                    validity: Some(ValidityBitmap::all_null(len)),
                });
            }
            let l = materialize_flat_if_needed(lhs, len);
            let r = materialize_flat_if_needed(rhs, len);
            return eval_cmp_vectors(cmp, &l, &r, bufs, None, len, dialect);
        }
        return Ok(ColumnVector {
            logical_type: LogicalType::Null,
            data: ColumnData::Constant {
                value: ScalarValue::Null,
                len,
            },
            validity: Some(ValidityBitmap::all_null(len)),
        });
    }

    let l = materialize_flat_if_needed(lhs, len);
    let r = materialize_flat_if_needed(rhs, len);
    let mut validity = combine_validity(l.validity.as_ref(), r.validity.as_ref(), len);

    if let Some(cmp) = op.to_cmp_op() {
        return eval_cmp_vectors(cmp, &l, &r, bufs, validity, len, dialect);
    }

    // Arithmetic ops (+, -, *, /, %).
    let (Some(lk), Some(rk)) = (num_kind(&l), num_kind(&r)) else {
        return Err(EngineError::TypeMismatch(
            "arithmetic operator requires numeric operands",
        ));
    };
    let kind = promote_num(lk, rk);
    macro_rules! eval_int_arith {
        ($ty:ty, $a:expr, $b:expr, $lt:expr, $variant:ident) => {{
            let a = $a;
            let b = $b;
            let mut out: Vec<$ty> = vec![0; len];
            match op {
                BinaryOp::Add => {
                    for i in 0..len {
                        out[i] = a[i].wrapping_add(b[i]);
                    }
                }
                BinaryOp::Sub => {
                    for i in 0..len {
                        out[i] = a[i].wrapping_sub(b[i]);
                    }
                }
                BinaryOp::Mul => {
                    for i in 0..len {
                        out[i] = a[i].wrapping_mul(b[i]);
                    }
                }
                BinaryOp::Div | BinaryOp::Mod => {
                    for i in 0..len {
                        let valid = validity.as_ref().is_none_or(|bm| bm.is_valid(i));
                        if !valid {
                            continue;
                        }
                        if b[i] == 0 {
                            if dialect == EvalDialect::Sq {
                                let bm =
                                    validity.get_or_insert_with(|| ValidityBitmap::all_valid(len));
                                bm.set_null(i);
                                continue;
                            }
                            return Err(EngineError::DivisionByZero);
                        }
                        out[i] = if op == BinaryOp::Div {
                            a[i].wrapping_div(b[i])
                        } else {
                            a[i].wrapping_rem(b[i])
                        };
                    }
                }
                _ => unreachable!(),
            }
            Ok(ColumnVector {
                logical_type: $lt,
                data: ColumnData::$variant(out),
                validity,
            })
        }};
    }

    match kind {
        NumKind::F64 => {
            let a = to_f64_vec(&l, len);
            let b = to_f64_vec(&r, len);
            let mut out = vec![0.0f64; len];
            match op {
                BinaryOp::Add => {
                    for i in 0..len {
                        out[i] = a[i] + b[i];
                    }
                }
                BinaryOp::Sub => {
                    for i in 0..len {
                        out[i] = a[i] - b[i];
                    }
                }
                BinaryOp::Mul => {
                    for i in 0..len {
                        out[i] = a[i] * b[i];
                    }
                }
                BinaryOp::Div => {
                    for i in 0..len {
                        if dialect == EvalDialect::Sq && b[i] == 0.0 {
                            let bm = validity.get_or_insert_with(|| ValidityBitmap::all_valid(len));
                            bm.set_null(i);
                            out[i] = 0.0;
                        } else {
                            out[i] = a[i] / b[i];
                        }
                    }
                }
                BinaryOp::Mod => {
                    for i in 0..len {
                        if dialect == EvalDialect::Sq && b[i] == 0.0 {
                            let bm = validity.get_or_insert_with(|| ValidityBitmap::all_valid(len));
                            bm.set_null(i);
                            out[i] = 0.0;
                        } else {
                            out[i] = a[i] % b[i];
                        }
                    }
                }
                _ => unreachable!(),
            }
            Ok(ColumnVector {
                logical_type: LogicalType::Float64,
                data: ColumnData::FlatF64(out),
                validity,
            })
        }
        NumKind::I64 => eval_int_arith!(
            i64,
            to_i64_vec(&l, len),
            to_i64_vec(&r, len),
            LogicalType::Int64,
            FlatI64
        ),
        NumKind::I32 => {
            let (ColumnData::FlatI32(a), ColumnData::FlatI32(b)) = (&l.data, &r.data) else {
                unreachable!()
            };
            eval_int_arith!(i32, a.as_slice(), b.as_slice(), LogicalType::Int32, FlatI32)
        }
        NumKind::I128 => eval_int_arith!(
            i128,
            to_i128_vec(&l, len),
            to_i128_vec(&r, len),
            LogicalType::Decimal {
                precision: 38,
                scale: 0,
            },
            FlatI128
        ),
    }
}

fn eval_logic(
    op: BinaryOp,
    lhs: &ColumnVector,
    rhs: &ColumnVector,
    len: usize,
    dialect: EvalDialect,
) -> Result<ColumnVector, EngineError> {
    let mut out = Vec::with_capacity(len);
    let mut bm = ValidityBitmap::all_valid(len);
    let mut any_null = false;

    for i in 0..len {
        let ln = col_row_is_null(lhs, i);
        let rn = col_row_is_null(rhs, i);
        if matches!(dialect, EvalDialect::Jq2vl | EvalDialect::Sq) {
            let lv = if ln {
                false
            } else {
                col_as_bool(lhs, i, dialect)?
            };
            let rv = if rn {
                false
            } else {
                col_as_bool(rhs, i, dialect)?
            };
            let res = if op == BinaryOp::And {
                lv && rv
            } else {
                lv || rv
            };
            out.push(u8::from(res));
            continue;
        }

        let lv = if ln {
            None
        } else {
            Some(col_as_bool(lhs, i, dialect)?)
        };
        let rv = if rn {
            None
        } else {
            Some(col_as_bool(rhs, i, dialect)?)
        };
        let res = if op == BinaryOp::And {
            match (lv, rv) {
                (Some(false), _) | (_, Some(false)) => Some(false),
                (Some(true), Some(true)) => Some(true),
                _ => None,
            }
        } else {
            match (lv, rv) {
                (Some(true), _) | (_, Some(true)) => Some(true),
                (Some(false), Some(false)) => Some(false),
                _ => None,
            }
        };
        match res {
            Some(b) => out.push(u8::from(b)),
            None => {
                out.push(0);
                bm.set_null(i);
                any_null = true;
            }
        }
    }

    Ok(ColumnVector {
        logical_type: LogicalType::Bool,
        data: ColumnData::FlatBool(out),
        validity: any_null.then_some(bm),
    })
}

fn apply_non_3vl_null_cmp(
    out: &mut [u8],
    cmp: CmpOp,
    l: &ColumnVector,
    r: &ColumnVector,
    dialect: EvalDialect,
) {
    for (i, slot) in out.iter_mut().enumerate() {
        let ln = col_row_is_null(l, i);
        let rn = col_row_is_null(r, i);
        if !ln && !rn {
            continue;
        }
        *slot = match dialect {
            EvalDialect::Jq2vl => {
                let ord = match (ln, rn) {
                    (true, true) => Ordering::Equal,
                    (true, false) => Ordering::Less,
                    (false, true) => Ordering::Greater,
                    (false, false) => unreachable!(),
                };
                u8::from(eval_ord(ord, cmp))
            }
            EvalDialect::Sq => match cmp {
                CmpOp::Eq => u8::from(ln && rn),
                CmpOp::Ne => u8::from(ln != rn),
                CmpOp::Lt | CmpOp::Le | CmpOp::Gt | CmpOp::Ge => 0,
            },
            EvalDialect::Sql3vl => unreachable!(),
        };
    }
}

fn eval_cmp_vectors(
    cmp: CmpOp,
    l: &ColumnVector,
    r: &ColumnVector,
    bufs: &[BufferBacking<'_>],
    validity: Option<ValidityBitmap>,
    len: usize,
    dialect: EvalDialect,
) -> Result<ColumnVector, EngineError> {
    let mut out = vec![0u8; len];
    let out_validity = if dialect == EvalDialect::Sql3vl {
        validity
    } else {
        None
    };
    let fix_nulls = |out: &mut [u8]| {
        if dialect != EvalDialect::Sql3vl {
            apply_non_3vl_null_cmp(out, cmp, l, r, dialect);
        }
    };

    if let (Some(lk), Some(rk)) = (num_kind(l), num_kind(r)) {
        match promote_num(lk, rk) {
            NumKind::F64 => {
                let a = to_f64_vec(l, len);
                let b = to_f64_vec(r, len);
                for i in 0..len {
                    out[i] = u8::from(eval_f64_cmp(a[i], b[i], cmp));
                }
            }
            NumKind::I64 => {
                let a = to_i64_vec(l, len);
                let b = to_i64_vec(r, len);
                for i in 0..len {
                    out[i] = u8::from(eval_ord(a[i].cmp(&b[i]), cmp));
                }
            }
            NumKind::I32 => {
                let (ColumnData::FlatI32(a), ColumnData::FlatI32(b)) = (&l.data, &r.data) else {
                    unreachable!()
                };
                for i in 0..len {
                    out[i] = u8::from(eval_ord(a[i].cmp(&b[i]), cmp));
                }
            }
            NumKind::I128 => {
                let a = to_i128_vec(l, len);
                let b = to_i128_vec(r, len);
                for i in 0..len {
                    out[i] = u8::from(eval_ord(a[i].cmp(&b[i]), cmp));
                }
            }
        }
        fix_nulls(&mut out);
        return Ok(ColumnVector {
            logical_type: LogicalType::Bool,
            data: ColumnData::FlatBool(out),
            validity: out_validity,
        });
    }

    match (&l.data, &r.data) {
        (ColumnData::FlatBool(a), ColumnData::FlatBool(b)) => {
            for i in 0..len {
                out[i] = u8::from(eval_ord((a[i] != 0).cmp(&(b[i] != 0)), cmp));
            }
        }
        (ColumnData::StringView(a), ColumnData::StringView(b)) => {
            for i in 0..len {
                let m = match cmp {
                    CmpOp::Eq => a[i].eq_with_buffers(&b[i], bufs, bufs),
                    CmpOp::Ne => !a[i].eq_with_buffers(&b[i], bufs, bufs),
                    _ => eval_ord(a[i].cmp_with_buffers(&b[i], bufs, bufs), cmp),
                };
                out[i] = u8::from(m);
            }
        }
        (ColumnData::StringView(a), ColumnData::Constant { value, .. })
            if matches!(value, ScalarValue::Utf8(_) | ScalarValue::Binary(_)) =>
        {
            let rhs = match value {
                ScalarValue::Utf8(s) => s.as_bytes(),
                ScalarValue::Binary(b) => b.as_slice(),
                _ => unreachable!(),
            };
            for i in 0..len {
                let m = match cmp {
                    CmpOp::Eq => a[i].eq_bytes(rhs, bufs),
                    CmpOp::Ne => !a[i].eq_bytes(rhs, bufs),
                    _ => eval_ord(a[i].as_bytes(bufs).cmp(rhs), cmp),
                };
                out[i] = u8::from(m);
            }
        }
        (ColumnData::Constant { value, .. }, ColumnData::StringView(b))
            if matches!(value, ScalarValue::Utf8(_) | ScalarValue::Binary(_)) =>
        {
            let lhs_b = match value {
                ScalarValue::Utf8(s) => s.as_bytes(),
                ScalarValue::Binary(b) => b.as_slice(),
                _ => unreachable!(),
            };
            for i in 0..len {
                let m = match cmp {
                    CmpOp::Eq => b[i].eq_bytes(lhs_b, bufs),
                    CmpOp::Ne => !b[i].eq_bytes(lhs_b, bufs),
                    _ => eval_ord(lhs_b.cmp(b[i].as_bytes(bufs)), cmp),
                };
                out[i] = u8::from(m);
            }
        }
        (ColumnData::Constant { value: va, .. }, ColumnData::Constant { value: vb, .. })
            if matches!(va, ScalarValue::Utf8(_) | ScalarValue::Binary(_))
                && matches!(vb, ScalarValue::Utf8(_) | ScalarValue::Binary(_)) =>
        {
            let ab = match va {
                ScalarValue::Utf8(s) => s.as_bytes(),
                ScalarValue::Binary(b) => b.as_slice(),
                _ => unreachable!(),
            };
            let bb = match vb {
                ScalarValue::Utf8(s) => s.as_bytes(),
                ScalarValue::Binary(b) => b.as_slice(),
                _ => unreachable!(),
            };
            let m = u8::from(eval_ord(ab.cmp(bb), cmp));
            out.fill(m);
        }
        _ => match dialect {
            EvalDialect::Jq2vl => {
                let key = SortKey::asc(0);
                for (i, slot) in out.iter_mut().enumerate() {
                    let la = l.slice_row_scalar(i, bufs);
                    let rb = r.slice_row_scalar(i, bufs);
                    let ord = cmp_scalars(&la, &rb, &key, CmpMode::JqTotalOrder);
                    *slot = u8::from(eval_ord(ord, cmp));
                }
                return Ok(ColumnVector {
                    logical_type: LogicalType::Bool,
                    data: ColumnData::FlatBool(out),
                    validity: None,
                });
            }
            EvalDialect::Sq => {
                let any_null_col = matches!(l.logical_type, LogicalType::Null)
                    || matches!(r.logical_type, LogicalType::Null);
                if matches!(cmp, CmpOp::Eq | CmpOp::Ne) {
                    // Incompatible non-null values are unequal; nulls handled below.
                    out.fill(u8::from(cmp == CmpOp::Ne));
                    apply_non_3vl_null_cmp(&mut out, cmp, l, r, dialect);
                    return Ok(ColumnVector {
                        logical_type: LogicalType::Bool,
                        data: ColumnData::FlatBool(out),
                        validity: None,
                    });
                }
                if any_null_col {
                    // Ordered comparison against NULL always returns false in `Sq`.
                    return Ok(ColumnVector {
                        logical_type: LogicalType::Bool,
                        data: ColumnData::FlatBool(out),
                        validity: None,
                    });
                }
                return Err(EngineError::TypeMismatch(
                    "incompatible types for comparison",
                ));
            }
            EvalDialect::Sql3vl => {
                return Err(EngineError::TypeMismatch(
                    "incompatible types for comparison",
                ));
            }
        },
    }

    fix_nulls(&mut out);
    Ok(ColumnVector {
        logical_type: LogicalType::Bool,
        data: ColumnData::FlatBool(out),
        validity: out_validity,
    })
}

fn eval_cast<'src>(
    src: &ColumnVector,
    to: &LogicalType,
    out_bufs: &mut Vec<BufferBacking<'src>>,
    len: usize,
) -> Result<ColumnVector, EngineError> {
    if &src.logical_type == to && !matches!(src.data, ColumnData::Dictionary { .. }) {
        return Ok(src.clone());
    }
    let flat = materialize_flat_if_needed(src, len);
    let mut validity = flat.validity.clone();

    match to {
        LogicalType::Int64 | LogicalType::Timestamp64 { .. } => {
            let mut out = Vec::with_capacity(len);
            match &flat.data {
                ColumnData::FlatI64(v) => out.extend_from_slice(v),
                ColumnData::FlatI32(v) => out.extend(v.iter().map(|&x| i64::from(x))),
                ColumnData::FlatI128(v) => out.extend(v.iter().map(|&x| x as i64)),
                ColumnData::FlatF64(v) => out.extend(v.iter().map(|&x| x as i64)),
                ColumnData::FlatBool(v) => out.extend(v.iter().map(|&x| i64::from(x != 0))),
                ColumnData::StringView(views) => {
                    for (i, sv) in views.iter().enumerate() {
                        if validity.as_ref().is_some_and(|bm| !bm.is_valid(i)) {
                            out.push(0);
                            continue;
                        }
                        let s = core::str::from_utf8(sv.as_bytes(out_bufs))
                            .map_err(|_| EngineError::TypeMismatch("invalid UTF-8 in cast"))?;
                        let parsed = s.trim().parse::<i64>().map_err(|_| {
                            EngineError::TypeMismatch("cannot cast string to Int64")
                        })?;
                        out.push(parsed);
                    }
                }
                ColumnData::Constant {
                    value: ScalarValue::Utf8(s),
                    ..
                } => {
                    let parsed = s
                        .trim()
                        .parse::<i64>()
                        .map_err(|_| EngineError::TypeMismatch("cannot cast string to Int64"))?;
                    out.resize(len, parsed);
                }
                ColumnData::Constant {
                    value: ScalarValue::Null,
                    ..
                } => {
                    out.resize(len, 0);
                    validity = Some(ValidityBitmap::all_null(len));
                }
                _ => return Err(EngineError::TypeMismatch("unsupported cast to Int64")),
            }
            Ok(ColumnVector {
                logical_type: to.clone(),
                data: ColumnData::FlatI64(out),
                validity,
            })
        }
        LogicalType::Int32 | LogicalType::Date32 => {
            let mut out = Vec::with_capacity(len);
            match &flat.data {
                ColumnData::FlatI32(v) => out.extend_from_slice(v),
                ColumnData::FlatI64(v) => out.extend(v.iter().map(|&x| x as i32)),
                ColumnData::FlatI128(v) => out.extend(v.iter().map(|&x| x as i32)),
                ColumnData::FlatF64(v) => out.extend(v.iter().map(|&x| x as i32)),
                ColumnData::FlatBool(v) => out.extend(v.iter().map(|&x| i32::from(x != 0))),
                ColumnData::Constant {
                    value: ScalarValue::Null,
                    ..
                } => {
                    out.resize(len, 0);
                    validity = Some(ValidityBitmap::all_null(len));
                }
                _ => return Err(EngineError::TypeMismatch("unsupported cast to Int32")),
            }
            Ok(ColumnVector {
                logical_type: to.clone(),
                data: ColumnData::FlatI32(out),
                validity,
            })
        }
        LogicalType::Float64 => {
            let mut out = Vec::with_capacity(len);
            match &flat.data {
                ColumnData::FlatF64(v) => out.extend_from_slice(v),
                ColumnData::FlatI64(v) => out.extend(v.iter().map(|&x| x as f64)),
                ColumnData::FlatI32(v) => out.extend(v.iter().map(|&x| f64::from(x))),
                ColumnData::FlatI128(v) => out.extend(v.iter().map(|&x| x as f64)),
                ColumnData::FlatBool(v) => {
                    out.extend(v.iter().map(|&x| if x != 0 { 1.0 } else { 0.0 }))
                }
                ColumnData::StringView(views) => {
                    for (i, sv) in views.iter().enumerate() {
                        if validity.as_ref().is_some_and(|bm| !bm.is_valid(i)) {
                            out.push(0.0);
                            continue;
                        }
                        let s = core::str::from_utf8(sv.as_bytes(out_bufs))
                            .map_err(|_| EngineError::TypeMismatch("invalid UTF-8 in cast"))?;
                        let parsed = s.trim().parse::<f64>().map_err(|_| {
                            EngineError::TypeMismatch("cannot cast string to Float64")
                        })?;
                        out.push(parsed);
                    }
                }
                ColumnData::Constant {
                    value: ScalarValue::Utf8(s),
                    ..
                } => {
                    let parsed = s
                        .trim()
                        .parse::<f64>()
                        .map_err(|_| EngineError::TypeMismatch("cannot cast string to Float64"))?;
                    out.resize(len, parsed);
                }
                ColumnData::Constant {
                    value: ScalarValue::Null,
                    ..
                } => {
                    out.resize(len, 0.0);
                    validity = Some(ValidityBitmap::all_null(len));
                }
                _ => return Err(EngineError::TypeMismatch("unsupported cast to Float64")),
            }
            Ok(ColumnVector {
                logical_type: LogicalType::Float64,
                data: ColumnData::FlatF64(out),
                validity,
            })
        }
        LogicalType::Bool => {
            let mut out = Vec::with_capacity(len);
            match &flat.data {
                ColumnData::FlatBool(v) => out.extend_from_slice(v),
                ColumnData::FlatI64(v) => out.extend(v.iter().map(|&x| u8::from(x != 0))),
                ColumnData::FlatI32(v) => out.extend(v.iter().map(|&x| u8::from(x != 0))),
                ColumnData::FlatF64(v) => out.extend(v.iter().map(|&x| u8::from(x != 0.0))),
                ColumnData::Constant {
                    value: ScalarValue::Null,
                    ..
                } => {
                    out.resize(len, 0);
                    validity = Some(ValidityBitmap::all_null(len));
                }
                _ => return Err(EngineError::TypeMismatch("unsupported cast to Bool")),
            }
            Ok(ColumnVector {
                logical_type: LogicalType::Bool,
                data: ColumnData::FlatBool(out),
                validity,
            })
        }
        LogicalType::Utf8 => {
            let mut views = Vec::with_capacity(len);
            let mut owned = Vec::new();
            let buf_idx = out_bufs.len() as u32;
            for i in 0..len {
                if validity.as_ref().is_some_and(|bm| !bm.is_valid(i)) {
                    views.push(StringView::EMPTY);
                    continue;
                }
                let s = match &flat.data {
                    ColumnData::FlatI32(v) => v[i].to_string(),
                    ColumnData::FlatI64(v) => v[i].to_string(),
                    ColumnData::FlatI128(v) => v[i].to_string(),
                    ColumnData::FlatF64(v) => v[i].to_string(),
                    ColumnData::FlatBool(v) => {
                        if v[i] != 0 {
                            alloc::string::String::from("true")
                        } else {
                            alloc::string::String::from("false")
                        }
                    }
                    ColumnData::StringView(v) => {
                        views.push(v[i]);
                        continue;
                    }
                    ColumnData::Constant {
                        value: ScalarValue::Utf8(s),
                        ..
                    } => s.clone(),
                    _ => return Err(EngineError::TypeMismatch("unsupported cast to Utf8")),
                };
                let b = s.as_bytes();
                if let Some(inline) = StringView::try_new_inline(b) {
                    views.push(inline);
                } else {
                    let off = owned.len() as u32;
                    owned.extend_from_slice(b);
                    views.push(StringView::new_outline(b, buf_idx, off));
                }
            }
            if !owned.is_empty() {
                out_bufs.push(BufferBacking::from_vec(owned));
            }
            Ok(ColumnVector {
                logical_type: LogicalType::Utf8,
                data: ColumnData::StringView(views),
                validity,
            })
        }
        _ => Err(EngineError::TypeMismatch("unsupported target cast type")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_fast_paths_compaction_and_3vl() {
        let mut batch =
            VectorBatch::new_with_schema(&[LogicalType::Int64, LogicalType::Float64], 16);
        if let ColumnData::FlatI64(v) = &mut batch.columns[0].data {
            v.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
        }
        if let ColumnData::FlatF64(v) = &mut batch.columns[1].data {
            v.extend_from_slice(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]);
        }
        let mut bm = ValidityBitmap::all_valid(10);
        bm.set_null(7); // row 7 (id=8) has null float
        batch.columns[1].validity = Some(bm);
        batch.raw_len = 10;

        // Compound filter: id >= 7 AND (val > 75.0 OR id = 9) -> keeps id=9 (val=90) and id=10 (val=100)
        // Row 7 (id=8, val=NULL): (NULL > 75.0) OR (8 = 9) => NULL OR false => NULL (filtered out!)
        let expr = Expr::binary(
            BinaryOp::And,
            Expr::binary(BinaryOp::Ge, Expr::col(0), Expr::lit(ScalarValue::Int64(7))),
            Expr::binary(
                BinaryOp::Or,
                Expr::binary(
                    BinaryOp::Gt,
                    Expr::col(1),
                    Expr::lit(ScalarValue::Float64(75.0)),
                ),
                Expr::binary(BinaryOp::Eq, Expr::col(0), Expr::lit(ScalarValue::Int64(9))),
            ),
        );

        let mut scratch = Vec::new();
        apply_filter(&mut batch, &expr, EvalDialect::Sql3vl, &mut scratch).unwrap();
        // 2/10 = 20% < 25% => compact_if_sparse(1, 4) compacted `batch.sel` to `None`.
        assert!(batch.sel.is_none());
        assert_eq!(batch.len(), 2);
        assert_eq!(
            batch.columns[0].slice_row_scalar(0, &batch.buffers),
            ScalarValue::Int64(9)
        );
        assert_eq!(
            batch.columns[0].slice_row_scalar(1, &batch.buffers),
            ScalarValue::Int64(10)
        );
    }

    #[test]
    fn filter_general_path_out_of_line_string_view_or_not_cast() {
        let s0 = b"long_string_alpha_0001";
        let s1 = b"long_string_beta__0002";
        let s2 = b"long_string_gamma_0003";
        let n0 = b"0000000000000042";
        let n1 = b"0000000000000100";
        let n2 = b"0000000000000007";
        let mut arena = Vec::new();
        let mut add = |b: &[u8]| -> StringView {
            let off = arena.len() as u32;
            arena.extend_from_slice(b);
            StringView::new_outline(b, 0, off)
        };
        let col0 = vec![add(s0), add(s1), add(s2)];
        let col1 = vec![add(n0), add(n1), add(n2)];

        let mk_batch = || VectorBatch {
            columns: vec![
                ColumnVector {
                    logical_type: LogicalType::Utf8,
                    data: ColumnData::StringView(col0.clone()),
                    validity: None,
                },
                ColumnVector {
                    logical_type: LogicalType::Utf8,
                    data: ColumnData::StringView(col1.clone()),
                    validity: None,
                },
            ],
            buffers: vec![BufferBacking::from_vec(arena.clone())],
            sel: None,
            raw_len: 3,
            batch_seq: 0,
        };

        let mut scratch = Vec::new();

        // OR over out-of-line StringView (takes general apply_filter_inner path).
        let mut b_or = mk_batch();
        let expr_or = Expr::binary(
            BinaryOp::Or,
            Expr::binary(
                BinaryOp::Eq,
                Expr::col(0),
                Expr::lit(ScalarValue::Utf8(alloc::string::String::from(
                    "long_string_alpha_0001",
                ))),
            ),
            Expr::binary(
                BinaryOp::Eq,
                Expr::col(0),
                Expr::lit(ScalarValue::Utf8(alloc::string::String::from(
                    "long_string_gamma_0003",
                ))),
            ),
        );
        apply_filter(&mut b_or, &expr_or, EvalDialect::Sql3vl, &mut scratch).unwrap();
        assert_eq!(b_or.len(), 2);

        // NOT over out-of-line StringView.
        let mut b_not = mk_batch();
        let expr_not = Expr::unary(
            UnaryOp::Not,
            Expr::binary(
                BinaryOp::Eq,
                Expr::col(0),
                Expr::lit(ScalarValue::Utf8(alloc::string::String::from(
                    "long_string_beta__0002",
                ))),
            ),
        );
        apply_filter(&mut b_not, &expr_not, EvalDialect::Sql3vl, &mut scratch).unwrap();
        assert_eq!(b_not.len(), 2);

        // CAST(out-of-line StringView AS Int64) > 50 -> only row 1 ("...0100") survives.
        let mut b_cast = mk_batch();
        let expr_cast = Expr::binary(
            BinaryOp::Gt,
            Expr::cast(Expr::col(1), LogicalType::Int64),
            Expr::lit(ScalarValue::Int64(50)),
        );
        apply_filter(&mut b_cast, &expr_cast, EvalDialect::Sql3vl, &mut scratch).unwrap();
        assert_eq!(b_cast.len(), 1);
        let phys = b_cast.sel.as_ref().map_or(0, |s| s[0] as usize);
        assert_eq!(
            b_cast.columns[0].slice_row_scalar(phys, &b_cast.buffers),
            ScalarValue::Utf8(alloc::string::String::from("long_string_beta__0002"))
        );
    }

    #[test]
    fn eval_binary_const_cmp_and_const_utf8_cast() {
        let payload = b"binary_payload_longer_than_12_bytes";
        let batch = VectorBatch {
            columns: vec![ColumnVector {
                logical_type: LogicalType::Binary,
                data: ColumnData::StringView(vec![
                    StringView::new_outline(payload, 0, 0),
                    StringView::new_inline(b"short"),
                ]),
                validity: None,
            }],
            buffers: vec![BufferBacking::from_vec(payload.to_vec())],
            sel: None,
            raw_len: 2,
            batch_seq: 0,
        };

        // Constant(Binary) vs StringView (both operand orders).
        let (cmp_r, _) = eval_expr(
            &batch,
            &Expr::binary(
                BinaryOp::Eq,
                Expr::col(0),
                Expr::lit(ScalarValue::Binary(payload.to_vec())),
            ),
            EvalDialect::Sql3vl,
        )
        .unwrap();
        assert!(matches!(cmp_r.data, ColumnData::FlatBool(ref v) if v == &[1, 0]));

        let (cmp_l, _) = eval_expr(
            &batch,
            &Expr::binary(
                BinaryOp::Eq,
                Expr::lit(ScalarValue::Binary(b"short".to_vec())),
                Expr::col(0),
            ),
            EvalDialect::Sql3vl,
        )
        .unwrap();
        assert!(matches!(cmp_l.data, ColumnData::FlatBool(ref v) if v == &[0, 1]));

        // Constant(Utf8) -> Int64 and Float64 casts.
        let (cast_i64, _) = eval_expr(
            &batch,
            &Expr::cast(
                Expr::lit(ScalarValue::Utf8(alloc::string::String::from(" -42 "))),
                LogicalType::Int64,
            ),
            EvalDialect::Sql3vl,
        )
        .unwrap();
        assert!(matches!(cast_i64.data, ColumnData::FlatI64(ref v) if v == &[-42, -42]));

        let (cast_f64, _) = eval_expr(
            &batch,
            &Expr::cast(
                Expr::lit(ScalarValue::Utf8(alloc::string::String::from(" 3.5 "))),
                LogicalType::Float64,
            ),
            EvalDialect::Sql3vl,
        )
        .unwrap();
        assert!(matches!(cast_f64.data, ColumnData::FlatF64(ref v) if v == &[3.5, 3.5]));
    }

    #[test]
    fn eval_expr_cast_int64_to_out_of_line_utf8_preserves_backing_buffers() {
        let mut batch = VectorBatch::new_with_schema(&[LogicalType::Int64], 2);
        if let ColumnData::FlatI64(v) = &mut batch.columns[0].data {
            v.extend_from_slice(&[123_456_789_012_345, -987_654_321_098_765]);
        }
        batch.raw_len = 2;

        let (col, bufs) = eval_expr(
            &batch,
            &Expr::cast(Expr::col(0), LogicalType::Utf8),
            EvalDialect::Sql3vl,
        )
        .unwrap();
        let ColumnData::StringView(views) = &col.data else {
            panic!("expected StringView column");
        };
        assert!(!views[0].is_inline());
        assert!(!views[1].is_inline());
        assert_eq!(views[0].as_bytes(&bufs), b"123456789012345");
        assert_eq!(views[1].as_bytes(&bufs), b"-987654321098765");
        assert_eq!(
            col.slice_row_scalar(0, &bufs),
            ScalarValue::Utf8(alloc::string::String::from("123456789012345"))
        );
    }

    #[test]
    fn dialect_semantics_sql3vl_jq2vl_sq() {
        // Row 0: (NULL, "a"), Row 1: (1, "b")
        let mut batch = VectorBatch::new_with_schema(&[LogicalType::Int64, LogicalType::Utf8], 2);
        if let ColumnData::FlatI64(v) = &mut batch.columns[0].data {
            v.extend_from_slice(&[0, 1]);
        }
        let mut bm = ValidityBitmap::all_valid(2);
        bm.set_null(0);
        batch.columns[0].validity = Some(bm);
        if let ColumnData::StringView(v) = &mut batch.columns[1].data {
            v.push(StringView::new_inline(b"a"));
            v.push(StringView::new_inline(b"b"));
        }
        batch.raw_len = 2;

        let eq_null = Expr::binary(BinaryOp::Eq, Expr::col(0), Expr::lit(ScalarValue::Null));
        let ne_one = Expr::binary(BinaryOp::Ne, Expr::col(0), Expr::lit(ScalarValue::Int64(1)));
        let lt_one = Expr::binary(BinaryOp::Lt, Expr::col(0), Expr::lit(ScalarValue::Int64(1)));
        let not_null = Expr::unary(UnaryOp::Not, Expr::lit(ScalarValue::Null));
        let cross_lt = Expr::binary(BinaryOp::Lt, Expr::col(0), Expr::col(1));

        // 1. Sql3vl: NULL propagates everywhere; cross-type compare is TypeMismatch.
        let (r, bufs) = eval_expr(&batch, &eq_null, EvalDialect::Sql3vl).unwrap();
        assert_eq!(r.slice_row_scalar(0, &bufs), ScalarValue::Null);
        assert_eq!(r.slice_row_scalar(1, &bufs), ScalarValue::Null);

        let (r, bufs) = eval_expr(&batch, &ne_one, EvalDialect::Sql3vl).unwrap();
        assert_eq!(r.slice_row_scalar(0, &bufs), ScalarValue::Null);
        assert_eq!(r.slice_row_scalar(1, &bufs), ScalarValue::Bool(false));

        let (r, bufs) = eval_expr(&batch, &lt_one, EvalDialect::Sql3vl).unwrap();
        assert_eq!(r.slice_row_scalar(0, &bufs), ScalarValue::Null);

        let (r, bufs) = eval_expr(&batch, &not_null, EvalDialect::Sql3vl).unwrap();
        assert_eq!(r.slice_row_scalar(0, &bufs), ScalarValue::Null);
        assert!(matches!(
            eval_expr(&batch, &cross_lt, EvalDialect::Sql3vl),
            Err(EngineError::TypeMismatch(_))
        ));

        // 2. Jq2vl: 2-valued total order (null == null -> true, null != 1 -> true, null < 1 -> true,
        //    not null -> true, number < string -> true).
        let (r, bufs) = eval_expr(&batch, &eq_null, EvalDialect::Jq2vl).unwrap();
        assert!(r.validity.is_none());
        assert_eq!(r.slice_row_scalar(0, &bufs), ScalarValue::Bool(true));
        assert_eq!(r.slice_row_scalar(1, &bufs), ScalarValue::Bool(false));

        let (r, bufs) = eval_expr(&batch, &ne_one, EvalDialect::Jq2vl).unwrap();
        assert!(r.validity.is_none());
        assert_eq!(r.slice_row_scalar(0, &bufs), ScalarValue::Bool(true));
        assert_eq!(r.slice_row_scalar(1, &bufs), ScalarValue::Bool(false));

        let (r, bufs) = eval_expr(&batch, &lt_one, EvalDialect::Jq2vl).unwrap();
        assert!(r.validity.is_none());
        assert_eq!(r.slice_row_scalar(0, &bufs), ScalarValue::Bool(true));
        assert_eq!(r.slice_row_scalar(1, &bufs), ScalarValue::Bool(false));

        let (r, bufs) = eval_expr(&batch, &not_null, EvalDialect::Jq2vl).unwrap();
        assert!(r.validity.is_none());
        assert_eq!(r.slice_row_scalar(0, &bufs), ScalarValue::Bool(true));

        let (r, bufs) = eval_expr(&batch, &cross_lt, EvalDialect::Jq2vl).unwrap();
        assert!(r.validity.is_none());
        assert_eq!(r.slice_row_scalar(0, &bufs), ScalarValue::Bool(true));
        assert_eq!(r.slice_row_scalar(1, &bufs), ScalarValue::Bool(true));

        // 3. Sq: 2VL ==/!=, < returns false on null and requires compatible types, not null -> true.
        let (r, bufs) = eval_expr(&batch, &eq_null, EvalDialect::Sq).unwrap();
        assert!(r.validity.is_none());
        assert_eq!(r.slice_row_scalar(0, &bufs), ScalarValue::Bool(true));
        assert_eq!(r.slice_row_scalar(1, &bufs), ScalarValue::Bool(false));

        let (r, bufs) = eval_expr(&batch, &ne_one, EvalDialect::Sq).unwrap();
        assert!(r.validity.is_none());
        assert_eq!(r.slice_row_scalar(0, &bufs), ScalarValue::Bool(true));
        assert_eq!(r.slice_row_scalar(1, &bufs), ScalarValue::Bool(false));

        let (r, bufs) = eval_expr(&batch, &lt_one, EvalDialect::Sq).unwrap();
        assert!(r.validity.is_none());
        assert_eq!(r.slice_row_scalar(0, &bufs), ScalarValue::Bool(false));
        assert_eq!(r.slice_row_scalar(1, &bufs), ScalarValue::Bool(false));

        let (r, bufs) = eval_expr(&batch, &not_null, EvalDialect::Sq).unwrap();
        assert!(r.validity.is_none());
        assert_eq!(r.slice_row_scalar(0, &bufs), ScalarValue::Bool(true));
        assert!(matches!(
            eval_expr(&batch, &cross_lt, EvalDialect::Sq),
            Err(EngineError::TypeMismatch(_))
        ));

        // Verify `apply_filter` respects `Sq` and `Jq2vl` without wrongly pushing `col != 1` to 3VL.
        let mut b_sq = batch.clone();
        let mut scratch = Vec::new();
        apply_filter(&mut b_sq, &ne_one, EvalDialect::Sq, &mut scratch).unwrap();
        assert_eq!(b_sq.len(), 1);
        assert_eq!(
            b_sq.columns[1].slice_row_scalar(0, &b_sq.buffers),
            ScalarValue::Utf8(alloc::string::String::from("a"))
        );

        let mut b_jq = batch;
        apply_filter(&mut b_jq, &lt_one, EvalDialect::Jq2vl, &mut scratch).unwrap();
        assert_eq!(b_jq.len(), 1);
    }
}
