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
    ArrowValidity, BufferBacking, CmpOp, ColumnData, ColumnVector, EvalErrorCode, LogicalType,
    PlanarState, PredicateOp, ScalarValue, State4, StringView, UNION_TAG_NON_VALUE, ValidityBitmap,
    VectorBatch, cmp_i64_f64, eval_column_predicate,
};

use super::EngineError;
use super::sort::cmp_scalars;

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

#[inline(always)]
fn scalar_bytes(v: &ScalarValue) -> Option<&[u8]> {
    match v {
        ScalarValue::Utf8(s) => Some(s.as_bytes()),
        ScalarValue::Binary(b) => Some(b.as_slice()),
        _ => None,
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
    if !lc.is_fast_all_valid() || !rc.is_fast_all_valid() {
        return false;
    }
    let (raw_len, sel_in) = (batch.raw_len, batch.sel.as_deref());
    sel_out.clear();

    macro_rules! scan_sel {
        (|$i:ident| $pred:expr) => {{
            match sel_in {
                None => {
                    for $i in 0..raw_len {
                        if $pred {
                            sel_out.push($i as u32);
                        }
                    }
                }
                Some(sel) => {
                    for &r in sel {
                        let $i = r as usize;
                        if $pred {
                            sel_out.push(r);
                        }
                    }
                }
            }
            true
        }};
    }

    match (&lc.data, &rc.data) {
        (ColumnData::FlatI64(a), ColumnData::FlatI64(b)) => {
            scan_sel!(|i| eval_ord(a[i].cmp(&b[i]), cmp))
        }
        (ColumnData::FlatI32(a), ColumnData::FlatI32(b)) => {
            scan_sel!(|i| eval_ord(a[i].cmp(&b[i]), cmp))
        }
        (ColumnData::FlatF64(a), ColumnData::FlatF64(b)) => {
            scan_sel!(|i| eval_f64_cmp(a[i], b[i], cmp))
        }
        (ColumnData::FlatBool(a), ColumnData::FlatBool(b)) => {
            scan_sel!(|i| eval_ord((a[i] != 0).cmp(&(b[i] != 0)), cmp))
        }
        (ColumnData::StringView(a), ColumnData::StringView(b)) => {
            let bufs = &batch.buffers;
            scan_sel!(|i| match cmp {
                CmpOp::Eq => a[i].eq_with_buffers(&b[i], bufs, bufs),
                CmpOp::Ne => !a[i].eq_with_buffers(&b[i], bufs, bufs),
                _ => eval_ord(a[i].cmp_with_buffers(&b[i], bufs, bufs), cmp),
            })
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

    let preserve_outliers =
        batch.has_outliers() && matches!(dialect, EvalDialect::Jq2vl | EvalDialect::Sq);

    // Fast path 1: tight column predicate when semantics match SQL 3VL `eval_column_predicate`.
    // Never drop outlier rows under `Jq2vl`/`Sq`, and never bypass `eval_unary` for `IsNull`/
    // `IsNotNull` when `Constant::Absent` or planar/dictionary/variant `Absent` rows may occur.
    if !preserve_outliers
        && let Some(pred) = try_lower_compatible_conjunct_with(
            expr,
            |idx| batch.columns.get(idx).map(|c| &c.logical_type),
            dialect,
        )
    {
        let col = &batch.columns[pred.col];
        let skip_fast_null = matches!(pred.op, PredicateOp::IsNull | PredicateOp::IsNotNull)
            && (matches!(
                col.data,
                ColumnData::Constant {
                    value: ScalarValue::Absent,
                    ..
                }
            ) || (dialect != EvalDialect::Sq
                && (col.arrow_validity() == ArrowValidity::HasPlanar
                    || matches!(
                        col.data,
                        ColumnData::Dictionary { .. } | ColumnData::Variant(_)
                    ))));
        if !skip_fast_null {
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
    }

    // Fast path 2: Direct flat non-null `Col op Col` comparison.
    if !preserve_outliers
        && let Expr::Binary { op, lhs, rhs } = expr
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

    let mut push_matching =
        |keep: &mut dyn FnMut(usize) -> Result<bool, EngineError>| -> Result<(), EngineError> {
            if let Some(sel) = &batch.sel {
                for (i, &phys) in sel.iter().enumerate() {
                    if (preserve_outliers && batch.is_outlier(phys as usize)) || keep(i)? {
                        sel_scratch.push(phys);
                    }
                }
            } else {
                for i in 0..n {
                    if (preserve_outliers && batch.is_outlier(i)) || keep(i)? {
                        sel_scratch.push(i as u32);
                    }
                }
            }
            Ok(())
        };

    match &evaluated.data {
        ColumnData::FlatBool(vals) => {
            push_matching(&mut |i| Ok(evaluated.is_valid(i) && vals[i] != 0))?;
        }
        ColumnData::Constant { value, .. } => {
            let keep = match dialect {
                EvalDialect::Sql3vl | EvalDialect::Sq => matches!(value, ScalarValue::Bool(true)),
                EvalDialect::Jq2vl => !matches!(
                    value,
                    ScalarValue::Null | ScalarValue::Absent | ScalarValue::Bool(false)
                ),
            };
            if keep {
                return Ok(());
            }
            if preserve_outliers {
                push_matching(&mut |_| Ok(false))?;
            }
        }
        _ => {
            push_matching(&mut |i| {
                Ok(evaluated.is_valid(i) && col_as_bool(&evaluated, i, dialect)?)
            })?;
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
        Expr::Lit(val) => {
            let state = match val {
                ScalarValue::Null => PlanarState::all_null(len),
                ScalarValue::Absent => PlanarState::all_absent(len),
                _ => PlanarState::all_valid(len),
            };
            Ok(ColumnVector::with_state(
                scalar_logical_type(val),
                ColumnData::Constant {
                    value: val.clone(),
                    len,
                },
                state,
            ))
        }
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
            let (a, l, h) = (
                eval_expr_with_bufs(batch, arg, dialect, out_bufs)?,
                eval_expr_with_bufs(batch, lo, dialect, out_bufs)?,
                eval_expr_with_bufs(batch, hi, dialect, out_bufs)?,
            );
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
                return Ok(ColumnVector::new(
                    LogicalType::Bool,
                    ColumnData::FlatBool(vec![0u8; len]),
                ));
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
        ScalarValue::Null | ScalarValue::Absent => LogicalType::Null,
        ScalarValue::Bool(_) => LogicalType::Bool,
        ScalarValue::Int32(_) => LogicalType::Int32,
        ScalarValue::Date32(_) => LogicalType::Date32,
        ScalarValue::Int64(_) => LogicalType::Int64,
        ScalarValue::Timestamp64 { unit, tz_id, .. } => LogicalType::Timestamp64 {
            unit: *unit,
            tz_id: *tz_id,
        },
        ScalarValue::Int128(_) => LogicalType::Decimal {
            precision: 38,
            scale: 0,
        },
        ScalarValue::Decimal128 {
            precision, scale, ..
        } => LogicalType::Decimal {
            precision: *precision,
            scale: *scale,
        },
        ScalarValue::Float64(_) => LogicalType::Float64,
        ScalarValue::Utf8(_) => LogicalType::Utf8,
        ScalarValue::Binary(_) => LogicalType::Binary,
        ScalarValue::Variant(_) => LogicalType::Variant,
    }
}

#[inline]
fn col_row_state(col: &ColumnVector, row: usize) -> State4 {
    let st = col.state_at(row);
    if st != State4::Valid {
        return st;
    }
    match &col.data {
        ColumnData::Constant {
            value: ScalarValue::Null,
            ..
        } => State4::Null,
        ColumnData::Constant {
            value: ScalarValue::Absent,
            ..
        } => State4::Absent,
        ColumnData::Dictionary { keys, values } => col_row_state(values, keys[row] as usize),
        ColumnData::Variant(d) => {
            let tag = d.tags[row];
            if tag == UNION_TAG_NON_VALUE {
                State4::Null
            } else if (tag as usize) < d.children.len() {
                col_row_state(&d.children[tag as usize], d.offsets[row] as usize)
            } else {
                State4::Valid
            }
        }
        _ => State4::Valid,
    }
}

#[inline]
fn copy_err(dst: &mut PlanarState, row: usize, a: &ColumnVector, b: Option<&ColumnVector>) {
    let code = a
        .state()
        .error_at(row)
        .or_else(|| b.and_then(|c| c.state().error_at(row)));
    if let Some(c) = code {
        dst.set_error(row, c);
    } else {
        dst.set(row, State4::Error);
    }
}

fn eval_unary(
    op: UnaryOp,
    arg: &ColumnVector,
    len: usize,
    dialect: EvalDialect,
) -> Result<ColumnVector, EngineError> {
    match op {
        UnaryOp::IsNull | UnaryOp::IsNotNull | UnaryOp::Not => {
            let two_val = matches!(dialect, EvalDialect::Jq2vl | EvalDialect::Sq);
            let mut out = Vec::with_capacity(len);
            let mut out_state = PlanarState::all_valid(len);
            for i in 0..len {
                let st = col_row_state(arg, i);
                if st == State4::Error {
                    out.push(0);
                    copy_err(&mut out_state, i, arg, None);
                    continue;
                }
                match op {
                    UnaryOp::IsNull => out.push(u8::from(
                        st == State4::Null || (dialect != EvalDialect::Sq && st == State4::Absent),
                    )),
                    UnaryOp::IsNotNull => out.push(u8::from(st == State4::Valid)),
                    UnaryOp::Not if st == State4::Valid => {
                        out.push(u8::from(!col_as_bool(arg, i, dialect)?))
                    }
                    UnaryOp::Not => {
                        out.push(u8::from(two_val));
                        if !two_val {
                            out_state.set(i, State4::Null);
                        }
                    }
                    UnaryOp::Neg => unreachable!(),
                }
            }
            Ok(ColumnVector::with_state(
                LogicalType::Bool,
                ColumnData::FlatBool(out),
                out_state,
            ))
        }
        UnaryOp::Neg => {
            let m = materialize_flat_if_needed(arg, len);
            let state = m.state().clone();
            let data = match &m.data {
                ColumnData::FlatI32(v) => {
                    ColumnData::FlatI32(v.iter().map(|&x| x.wrapping_neg()).collect())
                }
                ColumnData::FlatI64(v) => {
                    ColumnData::FlatI64(v.iter().map(|&x| x.wrapping_neg()).collect())
                }
                ColumnData::FlatI128(v) => {
                    ColumnData::FlatI128(v.iter().map(|&x| x.wrapping_neg()).collect())
                }
                ColumnData::FlatF64(v) => ColumnData::FlatF64(v.iter().map(|&x| -x).collect()),
                _ => return Err(EngineError::TypeMismatch("Neg requires a numeric operand")),
            };
            Ok(ColumnVector::with_state(m.logical_type, data, state))
        }
    }
}

fn col_as_bool(col: &ColumnVector, row: usize, dialect: EvalDialect) -> Result<bool, EngineError> {
    match &col.data {
        ColumnData::FlatBool(v) => Ok(v[row] != 0),
        ColumnData::Constant { value, .. } => match value {
            ScalarValue::Bool(b) => Ok(*b),
            ScalarValue::Null | ScalarValue::Absent => Ok(false),
            _ if dialect == EvalDialect::Jq2vl => Ok(true),
            _ => Err(EngineError::TypeMismatch("expected Bool operand")),
        },
        ColumnData::Dictionary { keys, values } => col_as_bool(values, keys[row] as usize, dialect),
        ColumnData::Variant(d) => {
            let (tag, off) = (d.tags[row], d.offsets[row] as usize);
            if tag == UNION_TAG_NON_VALUE {
                Ok(false)
            } else if (tag as usize) < d.children.len() {
                col_as_bool(&d.children[tag as usize], off, dialect)
            } else if dialect == EvalDialect::Jq2vl {
                Ok(true)
            } else {
                Err(EngineError::TypeMismatch("expected Bool operand"))
            }
        }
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
) -> (Vec<T>, PlanarState) {
    let mut out = Vec::with_capacity(len);
    let need_planar = col.arrow_validity() == ArrowValidity::HasPlanar
        || values.arrow_validity() == ArrowValidity::HasPlanar;
    if !need_planar {
        let mut bm = ValidityBitmap::all_valid(len);
        let mut any_null = false;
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
        return (
            out,
            PlanarState::from_arrow_validity(any_null.then_some(bm), len),
        );
    }
    let mut state = PlanarState::all_valid(len);
    for (i, &key) in keys.iter().enumerate().take(len) {
        let k = key as usize;
        match col.state_at(i) {
            State4::Error => {
                copy_err(&mut state, i, col, None);
                out.push(zero);
            }
            State4::Valid => match values.state_at(k) {
                State4::Valid => out.push(src[k]),
                State4::Error => {
                    let c = values
                        .state()
                        .error_at(k)
                        .unwrap_or(EvalErrorCode::TypeMismatch);
                    state.set_error(i, c);
                    out.push(zero);
                }
                vs => {
                    state.set(i, vs);
                    out.push(zero);
                }
            },
            cs => {
                state.set(i, cs);
                out.push(zero);
            }
        }
    }
    (out, state)
}

fn constant_nullish_state(col: &ColumnVector, is_absent: bool, len: usize) -> PlanarState {
    let mut st = if is_absent {
        PlanarState::all_absent(len)
    } else {
        PlanarState::all_null(len)
    };
    if col.arrow_validity() == ArrowValidity::HasPlanar {
        for i in 0..len.min(col.state().len) {
            if col.state_at(i) == State4::Error {
                copy_err(&mut st, i, col, None);
            }
        }
    }
    st
}

fn materialize_flat_if_needed(col: &ColumnVector, len: usize) -> ColumnVector {
    match &col.data {
        ColumnData::Constant { value, .. } => {
            if matches!(value, ScalarValue::Null | ScalarValue::Absent) {
                return ColumnVector::with_state(
                    LogicalType::Null,
                    ColumnData::Constant {
                        value: value.clone(),
                        len,
                    },
                    constant_nullish_state(col, value.is_absent(), len),
                );
            }
            let st = if col.state().len == len && !col.state().is_fast_all_valid() {
                col.state().clone()
            } else {
                PlanarState::all_valid(len)
            };
            let data = match *value {
                ScalarValue::Bool(b) => ColumnData::FlatBool(vec![u8::from(b); len]),
                ScalarValue::Int32(v) | ScalarValue::Date32(v) => ColumnData::FlatI32(vec![v; len]),
                ScalarValue::Int64(v) | ScalarValue::Timestamp64 { ticks: v, .. } => {
                    ColumnData::FlatI64(vec![v; len])
                }
                ScalarValue::Int128(v) | ScalarValue::Decimal128 { value: v, .. } => {
                    ColumnData::FlatI128(vec![v; len])
                }
                ScalarValue::Float64(v) => ColumnData::FlatF64(vec![v; len]),
                _ => return col.clone(),
            };
            ColumnVector::with_state(scalar_logical_type(value), data, st)
        }
        ColumnData::Dictionary { keys, values } => {
            macro_rules! gather_flat {
                ($var:ident, $src:expr, $zero:expr) => {{
                    let (data, state) = gather_dict_slice(col, keys, values, $src, len, $zero);
                    ColumnVector::with_state(
                        values.logical_type.clone(),
                        ColumnData::$var(data),
                        state,
                    )
                }};
            }
            match &values.data {
                ColumnData::FlatI32(v) => gather_flat!(FlatI32, v, 0),
                ColumnData::FlatI64(v) => gather_flat!(FlatI64, v, 0),
                ColumnData::FlatI128(v) => gather_flat!(FlatI128, v, 0),
                ColumnData::FlatF64(v) => gather_flat!(FlatF64, v, 0.0),
                ColumnData::FlatBool(v) => gather_flat!(FlatBool, v, 0),
                ColumnData::StringView(v) => gather_flat!(StringView, v, StringView::EMPTY),
                _ => col.clone(),
            }
        }
        _ => col.clone(),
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

macro_rules! to_num_vec {
    ($col:expr, $len:expr, $ty:ty, $zero:expr) => {
        match &$col.data {
            ColumnData::FlatF64(v) => v.iter().map(|&x| x as $ty).collect::<Vec<$ty>>(),
            ColumnData::FlatI64(v) => v.iter().map(|&x| x as $ty).collect::<Vec<$ty>>(),
            ColumnData::FlatI32(v) => v.iter().map(|&x| x as $ty).collect::<Vec<$ty>>(),
            ColumnData::FlatI128(v) => v.iter().map(|&x| x as $ty).collect::<Vec<$ty>>(),
            _ => vec![$zero; $len],
        }
    };
}

fn combine_binary_state(
    l: &ColumnVector,
    r: &ColumnVector,
    len: usize,
    dialect: EvalDialect,
) -> PlanarState {
    match (l.arrow_validity(), r.arrow_validity()) {
        (ArrowValidity::AllValid, ArrowValidity::AllValid) => PlanarState::all_valid(len),
        (ArrowValidity::Bitmap(bm), ArrowValidity::AllValid)
        | (ArrowValidity::AllValid, ArrowValidity::Bitmap(bm)) => {
            PlanarState::from_arrow_validity(Some(bm.clone()), len)
        }
        (ArrowValidity::Bitmap(_), ArrowValidity::Bitmap(_)) => {
            PlanarState::strict_binary(l.state(), r.state())
        }
        _ => {
            let mut strict = PlanarState::strict_binary(l.state(), r.state());
            match dialect {
                EvalDialect::Sql3vl => strict.absent_to_null(),
                EvalDialect::Sq => {
                    for i in 0..len {
                        if strict.get(i) == State4::Absent {
                            strict.set_error(i, EvalErrorCode::AbsentInStrictOp);
                        }
                    }
                    strict
                }
                EvalDialect::Jq2vl => strict,
            }
        }
    }
}

#[inline(always)]
fn checked_int_bin<T: Copy>(
    a: &[T],
    b: &[T],
    out: &mut [T],
    st: &mut PlanarState,
    f: impl Fn(T, T) -> Option<T>,
) {
    let all = st.is_fast_all_valid();
    for i in 0..out.len() {
        if all || st.is_valid(i) {
            match f(a[i], b[i]) {
                Some(v) => out[i] = v,
                None => st.set_error(i, EvalErrorCode::Overflow),
            }
        }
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

    let is_const_nullish = |c: &ColumnVector| {
        matches!(
            c.data,
            ColumnData::Constant {
                value: ScalarValue::Null | ScalarValue::Absent,
                ..
            }
        )
    };
    let (lhs_nullish, rhs_nullish) = (is_const_nullish(lhs), is_const_nullish(rhs));
    if lhs_nullish || rhs_nullish {
        let l = materialize_flat_if_needed(lhs, len);
        let r = materialize_flat_if_needed(rhs, len);
        if let Some(cmp) = op.to_cmp_op() {
            let out_state = combine_binary_state(&l, &r, len, dialect);
            if dialect == EvalDialect::Sql3vl {
                return Ok(ColumnVector::with_state(
                    LogicalType::Bool,
                    ColumnData::FlatBool(vec![0u8; len]),
                    out_state,
                ));
            }
            return eval_cmp_vectors(cmp, &l, &r, bufs, out_state, len, dialect);
        }
        if dialect == EvalDialect::Jq2vl && op == BinaryOp::Add {
            let overlay = |dst: &mut ColumnVector, src: &ColumnVector| {
                if src.arrow_validity() == ArrowValidity::HasPlanar {
                    for i in 0..len {
                        if src.state_at(i) == State4::Error && dst.state_at(i) != State4::Error {
                            copy_err(dst.state_mut(), i, src, None);
                        }
                    }
                }
            };
            let (mut out, other) = if lhs_nullish && !rhs_nullish {
                (r, l)
            } else if rhs_nullish && !lhs_nullish {
                (l, r)
            } else {
                let mut o = ColumnVector::with_state(
                    LogicalType::Null,
                    ColumnData::Constant {
                        value: ScalarValue::Null,
                        len,
                    },
                    PlanarState::all_null(len),
                );
                overlay(&mut o, &l);
                overlay(&mut o, &r);
                return Ok(o);
            };
            overlay(&mut out, &other);
            return Ok(out);
        }
        let out_state = combine_binary_state(&l, &r, len, dialect);
        return Ok(ColumnVector::with_state(
            LogicalType::Null,
            ColumnData::Constant {
                value: ScalarValue::Null,
                len,
            },
            out_state,
        ));
    }

    let l = materialize_flat_if_needed(lhs, len);
    let r = materialize_flat_if_needed(rhs, len);
    let mut out_state = combine_binary_state(&l, &r, len, dialect);

    if let Some(cmp) = op.to_cmp_op() {
        return eval_cmp_vectors(cmp, &l, &r, bufs, out_state, len, dialect);
    }

    let (Some(lk), Some(rk)) = (num_kind(&l), num_kind(&r)) else {
        return Err(EngineError::TypeMismatch(
            "arithmetic operator requires numeric operands",
        ));
    };
    let kind = promote_num(lk, rk);
    macro_rules! jq_add_loop {
        ($a:expr, $b:expr, $out:expr, |$av:ident, $bv:ident, $i:ident| $sum:expr) => {
            for $i in 0..len {
                match (col_row_state(&l, $i), col_row_state(&r, $i)) {
                    (State4::Error, _) | (_, State4::Error) => {}
                    (State4::Valid, State4::Valid) => {
                        let ($av, $bv) = ($a[$i], $b[$i]);
                        $sum;
                    }
                    (State4::Valid, State4::Null | State4::Absent) => {
                        $out[$i] = $a[$i];
                        out_state.set($i, State4::Valid);
                    }
                    (State4::Null | State4::Absent, State4::Valid) => {
                        $out[$i] = $b[$i];
                        out_state.set($i, State4::Valid);
                    }
                    _ => out_state.set($i, State4::Null),
                }
            }
        };
    }
    macro_rules! eval_int_arith {
        ($ty:ty, $a:expr, $b:expr, $lt:expr, $variant:ident) => {{
            let (a, b) = ($a, $b);
            let mut out: Vec<$ty> = vec![0; len];
            match op {
                BinaryOp::Add
                    if dialect == EvalDialect::Jq2vl && !out_state.is_fast_all_valid() =>
                {
                    jq_add_loop!(a, b, out, |av, bv, i| match av.checked_add(bv) {
                        Some(v) => out[i] = v,
                        None => out_state.set_error(i, EvalErrorCode::Overflow),
                    });
                }
                BinaryOp::Add => {
                    checked_int_bin(&a, &b, &mut out, &mut out_state, <$ty>::checked_add)
                }
                BinaryOp::Sub => {
                    checked_int_bin(&a, &b, &mut out, &mut out_state, <$ty>::checked_sub)
                }
                BinaryOp::Mul => {
                    checked_int_bin(&a, &b, &mut out, &mut out_state, <$ty>::checked_mul)
                }
                BinaryOp::Div | BinaryOp::Mod => {
                    for i in 0..len {
                        if !out_state.is_valid(i) {
                            continue;
                        }
                        if b[i] == 0 {
                            if dialect == EvalDialect::Sq {
                                out_state.set(i, State4::Null);
                                continue;
                            }
                            return Err(EngineError::DivisionByZero);
                        }
                        let res = if op == BinaryOp::Div {
                            a[i].checked_div(b[i])
                        } else {
                            a[i].checked_rem(b[i])
                        };
                        match res {
                            Some(v) => out[i] = v,
                            None => out_state.set_error(i, EvalErrorCode::Overflow),
                        }
                    }
                }
                _ => unreachable!(),
            }
            Ok(ColumnVector::with_state(
                $lt,
                ColumnData::$variant(out),
                out_state,
            ))
        }};
    }

    match kind {
        NumKind::F64 => {
            let (a, b) = (to_num_vec!(l, len, f64, 0.0), to_num_vec!(r, len, f64, 0.0));
            let mut out = vec![0.0f64; len];
            match op {
                BinaryOp::Add
                    if dialect == EvalDialect::Jq2vl && !out_state.is_fast_all_valid() =>
                {
                    jq_add_loop!(a, b, out, |av, bv, i| out[i] = av + bv);
                }
                BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul => {
                    for i in 0..len {
                        out[i] = match op {
                            BinaryOp::Add => a[i] + b[i],
                            BinaryOp::Sub => a[i] - b[i],
                            _ => a[i] * b[i],
                        };
                    }
                }
                BinaryOp::Div | BinaryOp::Mod => {
                    let is_div = op == BinaryOp::Div;
                    for i in 0..len {
                        if !out_state.is_valid(i) {
                            continue;
                        }
                        if b[i] == 0.0 {
                            if dialect == EvalDialect::Sq {
                                out_state.set(i, State4::Null);
                                continue;
                            }
                            if dialect == EvalDialect::Jq2vl {
                                return Err(EngineError::DivisionByZero);
                            }
                        }
                        out[i] = if is_div { a[i] / b[i] } else { a[i] % b[i] };
                    }
                }
                _ => unreachable!(),
            }
            Ok(ColumnVector::with_state(
                LogicalType::Float64,
                ColumnData::FlatF64(out),
                out_state,
            ))
        }
        NumKind::I64 => eval_int_arith!(
            i64,
            to_num_vec!(l, len, i64, 0),
            to_num_vec!(r, len, i64, 0),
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
            to_num_vec!(l, len, i128, 0),
            to_num_vec!(r, len, i128, 0),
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
    let is_and = op == BinaryOp::And;
    let mut out = Vec::with_capacity(len);
    let mut out_state = PlanarState::all_valid(len);

    for i in 0..len {
        let (ls, rs) = (col_row_state(lhs, i), col_row_state(rhs, i));
        if dialect != EvalDialect::Sql3vl {
            if ls == State4::Error {
                out.push(0);
                copy_err(&mut out_state, i, lhs, None);
            } else {
                let lv = ls == State4::Valid && col_as_bool(lhs, i, dialect)?;
                if lv != is_and {
                    out.push(u8::from(lv));
                } else if rs == State4::Error {
                    out.push(0);
                    copy_err(&mut out_state, i, rhs, None);
                } else {
                    out.push(u8::from(
                        rs == State4::Valid && col_as_bool(rhs, i, dialect)?,
                    ));
                }
            }
            continue;
        }
        if ls == State4::Error || rs == State4::Error {
            out.push(0);
            copy_err(&mut out_state, i, lhs, Some(rhs));
            continue;
        }
        let lv = (ls == State4::Valid)
            .then(|| col_as_bool(lhs, i, dialect))
            .transpose()?;
        let rv = (rs == State4::Valid)
            .then(|| col_as_bool(rhs, i, dialect))
            .transpose()?;
        let dom = !is_and;
        let res = match (lv, rv) {
            (Some(v), _) | (_, Some(v)) if v == dom => Some(dom),
            (Some(a), Some(b)) => Some(if is_and { a && b } else { a || b }),
            _ => None,
        };
        out.push(u8::from(res.unwrap_or(false)));
        if res.is_none() {
            out_state.set(i, State4::Null);
        }
    }
    Ok(ColumnVector::with_state(
        LogicalType::Bool,
        ColumnData::FlatBool(out),
        out_state,
    ))
}

fn apply_non_3vl_null_cmp(
    out: &mut [u8],
    out_state: &mut PlanarState,
    cmp: CmpOp,
    l: &ColumnVector,
    r: &ColumnVector,
    dialect: EvalDialect,
) {
    for (i, slot) in out.iter_mut().enumerate() {
        let (ls, rs) = (col_row_state(l, i), col_row_state(r, i));
        if ls == State4::Valid && rs == State4::Valid {
            continue;
        }
        if ls == State4::Error || rs == State4::Error {
            *slot = 0;
            copy_err(out_state, i, l, Some(r));
            continue;
        }
        match dialect {
            EvalDialect::Jq2vl => {
                let ord = (ls != State4::Valid).cmp(&(rs != State4::Valid)).reverse();
                *slot = u8::from(eval_ord(ord, cmp));
                out_state.set(i, State4::Valid);
            }
            EvalDialect::Sq => match cmp {
                CmpOp::Eq | CmpOp::Ne => {
                    *slot = u8::from((ls == rs) == (cmp == CmpOp::Eq));
                    out_state.set(i, State4::Valid);
                }
                _ => {
                    *slot = 0;
                    if ls == State4::Absent || rs == State4::Absent {
                        out_state.set_error(i, EvalErrorCode::AbsentInStrictOp);
                    } else {
                        out_state.set(i, State4::Valid);
                    }
                }
            },
            EvalDialect::Sql3vl => unreachable!(),
        }
    }
}

fn eval_cmp_vectors(
    cmp: CmpOp,
    l: &ColumnVector,
    r: &ColumnVector,
    bufs: &[BufferBacking<'_>],
    mut out_state: PlanarState,
    len: usize,
    dialect: EvalDialect,
) -> Result<ColumnVector, EngineError> {
    let mut out = vec![0u8; len];
    if dialect != EvalDialect::Sql3vl {
        out_state = PlanarState::all_valid(len);
    }

    macro_rules! fill_cmp {
        (|$i:ident| $expr:expr) => {
            for $i in 0..len {
                out[$i] = u8::from($expr);
            }
        };
    }

    if let (Some(lk), Some(rk)) = (num_kind(l), num_kind(r)) {
        match (lk, rk) {
            (NumKind::I64, NumKind::F64) | (NumKind::F64, NumKind::I64) => {
                let flip = lk == NumKind::F64;
                let (iv, fv) = if flip {
                    (to_num_vec!(r, len, i64, 0), to_num_vec!(l, len, f64, 0.0))
                } else {
                    (to_num_vec!(l, len, i64, 0), to_num_vec!(r, len, f64, 0.0))
                };
                fill_cmp!(
                    |i| cmp_i64_f64(iv[i], fv[i]).map_or(cmp == CmpOp::Ne, |o| eval_ord(
                        if flip { o.reverse() } else { o },
                        cmp
                    ))
                );
            }
            _ => match promote_num(lk, rk) {
                NumKind::F64 => {
                    let (a, b) = (to_num_vec!(l, len, f64, 0.0), to_num_vec!(r, len, f64, 0.0));
                    fill_cmp!(|i| eval_f64_cmp(a[i], b[i], cmp));
                }
                NumKind::I64 => {
                    let (a, b) = (to_num_vec!(l, len, i64, 0), to_num_vec!(r, len, i64, 0));
                    fill_cmp!(|i| eval_ord(a[i].cmp(&b[i]), cmp));
                }
                NumKind::I32 => {
                    let (a, b) = (to_num_vec!(l, len, i32, 0), to_num_vec!(r, len, i32, 0));
                    fill_cmp!(|i| eval_ord(a[i].cmp(&b[i]), cmp));
                }
                NumKind::I128 => {
                    let (a, b) = (to_num_vec!(l, len, i128, 0), to_num_vec!(r, len, i128, 0));
                    fill_cmp!(|i| eval_ord(a[i].cmp(&b[i]), cmp));
                }
            },
        }
    } else {
        match (&l.data, &r.data) {
            (ColumnData::FlatBool(a), ColumnData::FlatBool(b)) => {
                fill_cmp!(|i| eval_ord((a[i] != 0).cmp(&(b[i] != 0)), cmp));
            }
            (ColumnData::StringView(a), ColumnData::StringView(b)) => {
                fill_cmp!(|i| match cmp {
                    CmpOp::Eq => a[i].eq_with_buffers(&b[i], bufs, bufs),
                    CmpOp::Ne => !a[i].eq_with_buffers(&b[i], bufs, bufs),
                    _ => eval_ord(a[i].cmp_with_buffers(&b[i], bufs, bufs), cmp),
                });
            }
            (ColumnData::StringView(views), ColumnData::Constant { value, .. })
            | (ColumnData::Constant { value, .. }, ColumnData::StringView(views))
                if scalar_bytes(value).is_some() =>
            {
                let rhs = scalar_bytes(value).unwrap();
                let flipped = matches!(l.data, ColumnData::Constant { .. });
                fill_cmp!(|i| match cmp {
                    CmpOp::Eq => views[i].eq_bytes(rhs, bufs),
                    CmpOp::Ne => !views[i].eq_bytes(rhs, bufs),
                    _ => {
                        let ord = views[i].as_bytes(bufs).cmp(rhs);
                        eval_ord(if flipped { ord.reverse() } else { ord }, cmp)
                    }
                });
            }
            (ColumnData::Constant { value: va, .. }, ColumnData::Constant { value: vb, .. })
                if scalar_bytes(va).is_some() && scalar_bytes(vb).is_some() =>
            {
                let ord = scalar_bytes(va).unwrap().cmp(scalar_bytes(vb).unwrap());
                out.fill(u8::from(eval_ord(ord, cmp)));
            }
            _ => match dialect {
                EvalDialect::Jq2vl => {
                    let key = SortKey::asc(0);
                    for (i, slot) in out.iter_mut().enumerate() {
                        if col_row_state(l, i) == State4::Error
                            || col_row_state(r, i) == State4::Error
                        {
                            copy_err(&mut out_state, i, l, Some(r));
                            continue;
                        }
                        let (la, rb) = (l.slice_row_scalar(i, bufs), r.slice_row_scalar(i, bufs));
                        *slot = u8::from(eval_ord(
                            cmp_scalars(&la, &rb, &key, CmpMode::JqTotalOrder),
                            cmp,
                        ));
                    }
                    return Ok(ColumnVector::with_state(
                        LogicalType::Bool,
                        ColumnData::FlatBool(out),
                        out_state,
                    ));
                }
                EvalDialect::Sq
                    if matches!(cmp, CmpOp::Eq | CmpOp::Ne)
                        || matches!(l.logical_type, LogicalType::Null)
                        || matches!(r.logical_type, LogicalType::Null) =>
                {
                    if cmp == CmpOp::Ne {
                        out.fill(1);
                    }
                }
                _ => {
                    return Err(EngineError::TypeMismatch(
                        "incompatible types for comparison",
                    ));
                }
            },
        }
    }

    if dialect != EvalDialect::Sql3vl {
        apply_non_3vl_null_cmp(&mut out, &mut out_state, cmp, l, r, dialect);
    }
    Ok(ColumnVector::with_state(
        LogicalType::Bool,
        ColumnData::FlatBool(out),
        out_state,
    ))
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
    let out_state = match flat.arrow_validity() {
        ArrowValidity::AllValid => PlanarState::all_valid(len),
        ArrowValidity::Bitmap(bm) => PlanarState::from_arrow_validity(Some(bm.clone()), len),
        ArrowValidity::HasPlanar => flat.state().absent_to_null(),
    };

    if matches!(
        flat.data,
        ColumnData::Constant {
            value: ScalarValue::Null | ScalarValue::Absent,
            ..
        }
    ) {
        let data = match to {
            LogicalType::Int64 | LogicalType::Timestamp64 { .. } => {
                ColumnData::FlatI64(vec![0; len])
            }
            LogicalType::Int32 | LogicalType::Date32 => ColumnData::FlatI32(vec![0; len]),
            LogicalType::Float64 => ColumnData::FlatF64(vec![0.0; len]),
            LogicalType::Bool => ColumnData::FlatBool(vec![0; len]),
            LogicalType::Utf8 => ColumnData::StringView(vec![StringView::EMPTY; len]),
            _ => return Err(EngineError::TypeMismatch("unsupported target cast type")),
        };
        return Ok(ColumnVector::with_state(
            to.clone(),
            data,
            PlanarState::all_null(len),
        ));
    }

    macro_rules! cast_num {
        ($ty:ty, $var:ident, $zero:expr, $parse_str:expr, $err_str:literal, $err_unsup:literal) => {{
            let mut out = Vec::with_capacity(len);
            match &flat.data {
                ColumnData::FlatI64(v) => out.extend(v.iter().map(|&x| x as $ty)),
                ColumnData::FlatI32(v) => out.extend(v.iter().map(|&x| x as $ty)),
                ColumnData::FlatI128(v) => out.extend(v.iter().map(|&x| x as $ty)),
                ColumnData::FlatF64(v) => out.extend(v.iter().map(|&x| x as $ty)),
                ColumnData::FlatBool(v) => out.extend(v.iter().map(|&x| u8::from(x != 0) as $ty)),
                ColumnData::StringView(views) if $parse_str => {
                    for (i, sv) in views.iter().enumerate() {
                        if !out_state.is_valid(i) {
                            out.push($zero);
                            continue;
                        }
                        let s = core::str::from_utf8(sv.as_bytes(out_bufs))
                            .map_err(|_| EngineError::TypeMismatch("invalid UTF-8 in cast"))?;
                        out.push(
                            s.trim()
                                .parse::<$ty>()
                                .map_err(|_| EngineError::TypeMismatch($err_str))?,
                        );
                    }
                }
                ColumnData::Constant {
                    value: ScalarValue::Utf8(s),
                    ..
                } if $parse_str => {
                    let parsed = s
                        .trim()
                        .parse::<$ty>()
                        .map_err(|_| EngineError::TypeMismatch($err_str))?;
                    out.resize(len, parsed);
                }
                _ => return Err(EngineError::TypeMismatch($err_unsup)),
            }
            Ok(ColumnVector::with_state(
                to.clone(),
                ColumnData::$var(out),
                out_state,
            ))
        }};
    }

    match to {
        LogicalType::Int64 | LogicalType::Timestamp64 { .. } => {
            cast_num!(
                i64,
                FlatI64,
                0,
                true,
                "cannot cast string to Int64",
                "unsupported cast to Int64"
            )
        }
        LogicalType::Int32 | LogicalType::Date32 => {
            cast_num!(
                i32,
                FlatI32,
                0,
                false,
                "cannot cast string to Int32",
                "unsupported cast to Int32"
            )
        }
        LogicalType::Float64 => {
            cast_num!(
                f64,
                FlatF64,
                0.0,
                true,
                "cannot cast string to Float64",
                "unsupported cast to Float64"
            )
        }
        LogicalType::Bool => {
            let out = match &flat.data {
                ColumnData::FlatBool(v) => v.clone(),
                ColumnData::FlatI64(v) => v.iter().map(|&x| u8::from(x != 0)).collect(),
                ColumnData::FlatI32(v) => v.iter().map(|&x| u8::from(x != 0)).collect(),
                ColumnData::FlatF64(v) => v.iter().map(|&x| u8::from(x != 0.0)).collect(),
                _ => return Err(EngineError::TypeMismatch("unsupported cast to Bool")),
            };
            Ok(ColumnVector::with_state(
                LogicalType::Bool,
                ColumnData::FlatBool(out),
                out_state,
            ))
        }
        LogicalType::Utf8 => {
            let (mut views, mut owned, buf_idx) =
                (Vec::with_capacity(len), Vec::new(), out_bufs.len() as u32);
            for i in 0..len {
                if !out_state.is_valid(i) {
                    views.push(StringView::EMPTY);
                    continue;
                }
                let s = match &flat.data {
                    ColumnData::FlatI32(v) => v[i].to_string(),
                    ColumnData::FlatI64(v) => v[i].to_string(),
                    ColumnData::FlatI128(v) => v[i].to_string(),
                    ColumnData::FlatF64(v) => v[i].to_string(),
                    ColumnData::FlatBool(v) => (if v[i] != 0 { "true" } else { "false" }).into(),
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
                views.push(StringView::try_new_inline(b).unwrap_or_else(|| {
                    let off = owned.len() as u32;
                    owned.extend_from_slice(b);
                    StringView::new_outline(b, buf_idx, off)
                }));
            }
            if !owned.is_empty() {
                out_bufs.push(BufferBacking::from_vec(owned));
            }
            Ok(ColumnVector::with_state(
                LogicalType::Utf8,
                ColumnData::StringView(views),
                out_state,
            ))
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
        bm.set_null(7);
        batch.columns[1].set_arrow_validity(Some(bm));
        batch.raw_len = 10;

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
                ColumnVector::new(LogicalType::Utf8, ColumnData::StringView(col0.clone())),
                ColumnVector::new(LogicalType::Utf8, ColumnData::StringView(col1.clone())),
            ],
            buffers: vec![BufferBacking::from_vec(arena.clone())],
            sel: None,
            raw_len: 3,
            batch_seq: 0,
            outlier_mask: None,
        };

        let mut scratch = Vec::new();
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
            columns: vec![ColumnVector::new(
                LogicalType::Binary,
                ColumnData::StringView(vec![
                    StringView::new_outline(payload, 0, 0),
                    StringView::new_inline(b"short"),
                ]),
            )],
            buffers: vec![BufferBacking::from_vec(payload.to_vec())],
            sel: None,
            raw_len: 2,
            batch_seq: 0,
            outlier_mask: None,
        };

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
}
