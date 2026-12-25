//! Vectorized expression evaluation, transient [`ErrorPolicy`] / [`ErrorMask`] error handling,
//! and selection-vector filtering.
//!
//! No [`ColumnVector`] or [`VectorBatch`] ever stores an unthrown error state. Default expression
//! evaluation ([`eval_expr`], [`apply_filter`]) runs under [`ErrorPolicy::FailFast`] and
//! immediately propagates any active-row runtime error (`DivisionByZero`, `Overflow`, strict `Sq`
//! `absent` arithmetic/ordering, invalid non-bool `Sq` filter predicates). Scoped `try ... catch`
//! ([`Expr::TryCatch`] and [`eval_expr_capturing`]) evaluates under [`ErrorPolicy::Capture`] into
//! a transient [`ErrorMask`] and resolves errored rows before returning a clean [`ColumnVector`].

use alloc::boxed::Box;
use alloc::string::ToString;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::ir::{
    BinaryOp, BuiltinId, CmpMode, ErrorMode, EvalDialect, Expr, ExprArena, ExprId, ExprNode,
    LogicMode, LogicPlanes, NumMode, SortKey, UnaryOp, try_lower_arena_conjunct_with,
};
use crate::model::columnar::hash::f64_to_sortable_u64;
use crate::model::columnar::{
    BufferBackingList, CmpOp, ColumnData, ColumnVector, LogicalType, PredicateOp, ScalarValue,
    StringView, VARIANT_EMPTY_METADATA, ValidityBitmap, VariantColumn, VariantRef, VectorBatch,
    cmp_decimal_vs_f64, cmp_i64_f64, cmp_u64_f64, decode_variant_framed, eval_column_predicate,
    timestamp_to_nanos, variant_enc,
};

use super::EngineError;
use super::eval_ops::{VariantNum, decode_variant_num, scalar_logical_type};
use super::row_store::{append_arena_view, flush_arena_chunk};
use super::sort::cmp_scalars;

/// Compact per-row runtime error discriminant captured transiently by [`ErrorMask`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[repr(u8)]
pub enum EvalErrorCode {
    /// Division or modulo by zero.
    DivisionByZero = 1,
    /// Incompatible operand types in a strict expression.
    TypeMismatch = 2,
    /// Strict `Sq` operator received an `absent` value.
    AbsentInStrictOp = 3,
    /// Signed integer or decimal arithmetic overflow.
    Overflow = 4,
    /// Invalid type cast or parse error.
    InvalidCast = 5,
}

impl EvalErrorCode {
    /// Converts this row error code into a fail-fast [`EngineError`].
    #[inline]
    #[must_use]
    pub const fn into_engine_error(self) -> EngineError {
        match self {
            Self::DivisionByZero => EngineError::DivisionByZero,
            Self::Overflow => EngineError::Overflow,
            Self::AbsentInStrictOp => {
                EngineError::TypeMismatch("absent operand in strict operation")
            }
            Self::TypeMismatch => EngineError::TypeMismatch("incompatible operand types"),
            Self::InvalidCast => EngineError::TypeMismatch("invalid cast"),
        }
    }
}

/// Transient per-row error mask used strictly during [`ErrorPolicy::Capture`] evaluation
/// (`try ... catch`). Never stored on [`ColumnVector`] or [`VectorBatch`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ErrorMask {
    bitmap: Option<ValidityBitmap>,
    entries: Vec<(u32, EvalErrorCode)>,
    len: usize,
}

impl ErrorMask {
    /// Creates an empty [`ErrorMask`] sized for `len` rows with zero heap allocation.
    #[inline]
    #[must_use]
    pub const fn new(len: usize) -> Self {
        Self {
            bitmap: None,
            entries: Vec::new(),
            len,
        }
    }

    /// Returns the number of rows covered by this mask.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if `self.len() == 0`.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns `true` if at least one row recorded an error.
    #[inline]
    #[must_use]
    pub fn any_error(&self) -> bool {
        !self.entries.is_empty()
    }

    /// Returns `true` if `row` recorded an error.
    #[inline(always)]
    #[must_use]
    pub fn is_error(&self, row: usize) -> bool {
        self.bitmap
            .as_ref()
            .is_some_and(|bm| row < bm.len() && bm.is_valid(row))
    }

    /// Returns the error code recorded for `row`, if any.
    #[inline]
    #[must_use]
    pub fn code_at(&self, row: usize) -> Option<EvalErrorCode> {
        self.is_error(row)
            .then(|| {
                self.entries
                    .binary_search_by_key(&(row as u32), |&(r, _)| r)
                    .ok()
                    .map(|p| self.entries[p].1)
            })
            .flatten()
    }

    /// Returns all sorted `(row, code)` error entries.
    #[inline]
    #[must_use]
    pub fn entries(&self) -> &[(u32, EvalErrorCode)] {
        &self.entries
    }

    /// Records `code` for `row` (keeping existing error code if `row` already errored).
    pub fn set_error(&mut self, row: usize, code: EvalErrorCode) {
        self.len = self.len.max(row + 1);
        let bm = self
            .bitmap
            .get_or_insert_with(|| ValidityBitmap::all_null(self.len));
        while bm.len() < self.len {
            bm.push(false);
        }
        bm.set_valid(row);
        if let Err(pos) = self
            .entries
            .binary_search_by_key(&(row as u32), |&(r, _)| r)
        {
            self.entries.insert(pos, (row as u32, code));
        }
    }

    /// Marks every row in `0..self.len` as errored with `code` (used for whole-column type
    /// mismatches inside `try ... catch`).
    pub fn set_all_errors(&mut self, code: EvalErrorCode) {
        for r in 0..self.len {
            self.set_error(r, code);
        }
    }
}

/// Error-handling policy threaded transiently through vectorized expression evaluation.
#[derive(Debug)]
pub enum ErrorPolicy<'a> {
    /// Fail immediately on the first active-row runtime error (default).
    FailFast,
    /// Record per-row errors into a transient [`ErrorMask`] so `try ... catch` can resolve them.
    Capture(&'a mut ErrorMask),
}

impl ErrorPolicy<'_> {
    #[inline]
    pub(crate) fn record(&mut self, row: usize, code: EvalErrorCode) -> Result<(), EngineError> {
        match self {
            Self::FailFast => Err(code.into_engine_error()),
            Self::Capture(mask) => {
                mask.set_error(row, code);
                Ok(())
            }
        }
    }

    #[inline]
    pub(crate) fn record_all(
        &mut self,
        len: usize,
        code: EvalErrorCode,
    ) -> Result<(), EngineError> {
        match self {
            Self::FailFast => Err(code.into_engine_error()),
            Self::Capture(mask) => {
                mask.len = mask.len.max(len);
                mask.set_all_errors(code);
                Ok(())
            }
        }
    }

    #[inline]
    fn is_error(&self, row: usize) -> bool {
        matches!(self, Self::Capture(mask) if mask.is_error(row))
    }
}

#[inline]
fn mark_null_at(bm: &mut Option<ValidityBitmap>, len: usize, idx: usize) {
    bm.get_or_insert_with(|| ValidityBitmap::all_valid(len))
        .set_null(idx);
}

#[inline]
fn mark_absent_at(bm: &mut Option<Box<ValidityBitmap>>, len: usize, idx: usize) {
    bm.get_or_insert_with(|| Box::new(ValidityBitmap::all_null(len)))
        .set_valid(idx);
}

#[inline]
fn const_col_for_scalar<'src>(val: ScalarValue, len: usize) -> ColumnVector<'src> {
    let (validity, absent) = match val {
        ScalarValue::Null => ((len > 0).then(|| ValidityBitmap::all_null(len)), None),
        ScalarValue::Absent => (
            (len > 0).then(|| ValidityBitmap::all_null(len)),
            (len > 0).then(|| Box::new(ValidityBitmap::all_valid(len))),
        ),
        _ => (None, None),
    };
    ColumnVector::with_validity_and_absent(
        scalar_logical_type(&val),
        ColumnData::Constant { value: val, len },
        validity,
        absent,
    )
}

#[inline]
fn null_const_col<'src>(len: usize) -> ColumnVector<'src> {
    const_col_for_scalar(ScalarValue::Null, len)
}

#[allow(clippy::too_many_arguments)]
fn eval_cmp_rhs<'src>(
    op: BinaryOp,
    lhs: &ColumnVector<'src>,
    l_err: &ErrorMask,
    batch: &VectorBatch<'src>,
    arena: &ExprArena,
    rhs_id: ExprId,
    len: usize,
    dialect: EvalDialect,
    capture_only: bool,
    policy: &mut ErrorPolicy<'_>,
) -> Result<(ColumnVector<'src>, ErrorMask), EngineError> {
    let (mut r_err, mut err) = (ErrorMask::new(len), ErrorMask::new(len));
    let (rhs, r_err) = if capture_only {
        let r = eval_expr_arena_with_policy(
            batch,
            arena,
            rhs_id,
            dialect,
            ErrorPolicy::Capture(&mut r_err),
        )?;
        (r, r_err)
    } else {
        eval_child(batch, arena, rhs_id, dialect, policy)?
    };
    let p = if capture_only || matches!(policy, ErrorPolicy::Capture(_)) {
        ErrorPolicy::Capture(&mut err)
    } else {
        ErrorPolicy::FailFast
    };
    Ok((
        eval_binary(op, lhs, l_err, &rhs, &r_err, len, dialect, p)?,
        err,
    ))
}

#[inline]
fn eval_child<'src>(
    batch: &VectorBatch<'src>,
    arena: &ExprArena,
    expr: ExprId,
    dialect: EvalDialect,
    policy: &mut ErrorPolicy<'_>,
) -> Result<(ColumnVector<'src>, ErrorMask), EngineError> {
    let mut err = ErrorMask::new(batch.len());
    let child_policy = match policy {
        ErrorPolicy::FailFast => ErrorPolicy::FailFast,
        ErrorPolicy::Capture(_) => ErrorPolicy::Capture(&mut err),
    };
    let col = eval_expr_arena_with_policy(batch, arena, expr, dialect, child_policy)?;
    Ok((col, err))
}

#[inline]
fn eval_const_truthy(value: &ScalarValue, dialect: EvalDialect) -> Result<bool, EngineError> {
    match dialect {
        EvalDialect::Sql3vl => Ok(matches!(value, ScalarValue::Bool(true))),
        EvalDialect::Sq => match value {
            ScalarValue::Bool(true) => Ok(true),
            ScalarValue::Bool(false) | ScalarValue::Null | ScalarValue::Absent => Ok(false),
            _ => Err(EngineError::TypeMismatch(
                "expected Bool or nullish filter predicate",
            )),
        },
        EvalDialect::Jq2vl => Ok(!matches!(
            value,
            ScalarValue::Null | ScalarValue::Absent | ScalarValue::Bool(false)
        )),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RowKind {
    Valid,
    Null,
    Absent,
}

#[inline(always)]
fn col_row_kind(col: &ColumnVector<'_>, row: usize) -> RowKind {
    if !col.is_valid(row) {
        return if col.is_absent(row) {
            RowKind::Absent
        } else {
            RowKind::Null
        };
    }
    match &col.data {
        ColumnData::Constant {
            value: ScalarValue::Null,
            ..
        } => RowKind::Null,
        ColumnData::Constant {
            value: ScalarValue::Absent,
            ..
        } => RowKind::Absent,
        ColumnData::Dictionary { keys, values } => col_row_kind(values, keys.get(row)),
        ColumnData::Variant(vc) => {
            let sv = vc.values[row];
            if sv.is_empty() || sv.inline_bytes() == Some(&[0x00]) {
                RowKind::Null
            } else {
                RowKind::Valid
            }
        }
        _ => RowKind::Valid,
    }
}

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
fn eval_f64_cmp_dialect(a: f64, b: f64, cmp: CmpOp, dialect: EvalDialect) -> bool {
    if dialect == EvalDialect::Jq2vl && (a.is_nan() || b.is_nan()) {
        return match cmp {
            CmpOp::Eq => false,
            CmpOp::Ne => true,
            _ => eval_ord(f64_to_sortable_u64(a).cmp(&f64_to_sortable_u64(b)), cmp),
        };
    }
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
    dialect: EvalDialect,
    sel_out: &mut Vec<u32>,
) -> bool {
    let (Some(lc), Some(rc)) = (batch.columns.get(lhs_idx), batch.columns.get(rhs_idx)) else {
        return false;
    };
    if lc.logical_type != rc.logical_type || !lc.is_fast_all_valid() || !rc.is_fast_all_valid() {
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
        (ColumnData::FlatU64(a), ColumnData::FlatU64(b)) => {
            scan_sel!(|i| eval_ord(a[i].cmp(&b[i]), cmp))
        }
        (ColumnData::FlatI32(a), ColumnData::FlatI32(b)) => {
            scan_sel!(|i| eval_ord(a[i].cmp(&b[i]), cmp))
        }
        (ColumnData::FlatF64(a), ColumnData::FlatF64(b)) => {
            scan_sel!(|i| eval_f64_cmp_dialect(a[i], b[i], cmp, dialect))
        }
        (ColumnData::FlatBool(a), ColumnData::FlatBool(b)) => {
            scan_sel!(|i| eval_ord((a[i] != 0).cmp(&(b[i] != 0)), cmp))
        }
        (
            ColumnData::StringView {
                views: a,
                buffers: ba,
            },
            ColumnData::StringView {
                views: b,
                buffers: bb,
            },
        ) if lc.logical_type == rc.logical_type => {
            scan_sel!(|i| match cmp {
                CmpOp::Eq => a[i].eq_with_buffers(&b[i], ba, bb),
                CmpOp::Ne => !a[i].eq_with_buffers(&b[i], ba, bb),
                _ => eval_ord(a[i].cmp_with_buffers(&b[i], ba, bb), cmp),
            })
        }
        _ => false,
    }
}

/// Evaluates `expr` as a filter predicate over `batch` under [`ErrorPolicy::FailFast`], updating
/// `batch.sel`, compacting when fewer than 25% of rows remain active, and compacting dead string
/// backing buffers.
pub fn apply_filter(
    batch: &mut VectorBatch<'_>,
    expr: &Expr,
    dialect: EvalDialect,
    sel_scratch: &mut Vec<u32>,
) -> Result<(), EngineError> {
    if batch.is_empty() {
        return Ok(());
    }
    let mut arena = ExprArena::new();
    let root = arena.lower_expr(expr);
    apply_filter_arena(batch, &arena, root, dialect, sel_scratch)
}

/// Evaluates arena-indexed predicate `expr` inside `arena` over `batch` under
/// [`ErrorPolicy::FailFast`], updating `batch.sel` and compacting sparse batches and dead buffers.
pub fn apply_filter_arena(
    batch: &mut VectorBatch<'_>,
    arena: &ExprArena,
    expr: ExprId,
    dialect: EvalDialect,
    sel_scratch: &mut Vec<u32>,
) -> Result<(), EngineError> {
    if batch.is_empty() {
        return Ok(());
    }
    apply_filter_arena_inner(batch, arena, expr, dialect, sel_scratch)?;
    batch.compact_if_sparse(1, 4);
    batch.compact_dead_buffers();
    Ok(())
}

fn apply_filter_arena_inner(
    batch: &mut VectorBatch<'_>,
    arena: &ExprArena,
    expr: ExprId,
    dialect: EvalDialect,
    sel_scratch: &mut Vec<u32>,
) -> Result<(), EngineError> {
    if batch.is_empty() {
        return Ok(());
    }
    let node = arena
        .node(expr)
        .ok_or(EngineError::InvalidPlan("ExprId out of bounds"))?;
    if let ExprNode::Binary(BinaryOp::And, lhs, rhs) = node {
        apply_filter_arena_inner(batch, arena, lhs, dialect, sel_scratch)?;
        if !batch.is_empty() {
            apply_filter_arena_inner(batch, arena, rhs, dialect, sel_scratch)?;
        }
        return Ok(());
    }

    let preserve_outliers =
        batch.has_outliers() && matches!(dialect, EvalDialect::Jq2vl | EvalDialect::Sq);

    // Fast path 1: tight column predicate when semantics match SQL 3VL `eval_column_predicate`.
    if !preserve_outliers
        && let Some(pred) = try_lower_arena_conjunct_with(
            arena,
            expr,
            |idx| batch.columns.get(idx).map(|c| &c.logical_type),
            dialect,
        )
    {
        let col = &batch.columns[pred.col];
        let may_have_absent = col.has_absent()
            || matches!(
                col.data,
                ColumnData::Constant {
                    value: ScalarValue::Absent,
                    ..
                }
            )
            || matches!(&col.data, ColumnData::Dictionary { values, .. } if values.has_absent());
        let skip_fast_null =
            matches!(pred.op, PredicateOp::IsNull) && dialect == EvalDialect::Sq && may_have_absent;
        let skip_sq_absent_ord = dialect == EvalDialect::Sq
            && may_have_absent
            && matches!(
                pred.op,
                PredicateOp::Cmp(CmpOp::Lt | CmpOp::Le | CmpOp::Gt | CmpOp::Ge, _)
                    | PredicateOp::Between { .. }
            );
        let skip_binary_utf8 = matches!(col.logical_type, LogicalType::Binary)
            && matches!(
                &pred.op,
                PredicateOp::Cmp(_, ScalarValue::Utf8(_))
                    | PredicateOp::Between {
                        lo: ScalarValue::Utf8(_),
                        ..
                    }
                    | PredicateOp::Between {
                        hi: ScalarValue::Utf8(_),
                        ..
                    }
            )
            || matches!(col.logical_type, LogicalType::Utf8)
                && matches!(
                    &pred.op,
                    PredicateOp::Cmp(_, ScalarValue::Binary(_))
                        | PredicateOp::Between {
                            lo: ScalarValue::Binary(_),
                            ..
                        }
                        | PredicateOp::Between {
                            hi: ScalarValue::Binary(_),
                            ..
                        }
                );
        if !skip_fast_null && !skip_sq_absent_ord && !skip_binary_utf8 {
            eval_column_predicate(
                col,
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
        && let ExprNode::Binary(op, lhs, rhs) = node
        && let Some(cmp) = op.to_cmp_op()
        && let (Some(ExprNode::Col(l)), Some(ExprNode::Col(r))) = (arena.node(lhs), arena.node(rhs))
        && try_fast_col_col_cmp(batch, l.0 as usize, r.0 as usize, cmp, dialect, sel_scratch)
    {
        batch.apply_selection(sel_scratch.clone());
        return Ok(());
    }

    let n = batch.len();
    let mut err_mask = ErrorMask::new(n);
    let policy = if preserve_outliers {
        ErrorPolicy::Capture(&mut err_mask)
    } else {
        ErrorPolicy::FailFast
    };
    let evaluated = eval_expr_arena_with_policy(batch, arena, expr, dialect, policy)?;
    sel_scratch.clear();
    sel_scratch.reserve(n);

    let sel = batch.sel.as_deref();
    let mut push_matching =
        |keep: &mut dyn FnMut(usize) -> Result<bool, EngineError>| -> Result<(), EngineError> {
            for i in 0..n {
                let phys = sel.map_or(i as u32, |s| s[i]);
                if preserve_outliers && batch.is_outlier(phys as usize) {
                    sel_scratch.push(phys);
                    continue;
                }
                if preserve_outliers && let Some(code) = err_mask.code_at(i) {
                    return Err(code.into_engine_error());
                }
                if keep(i)? {
                    sel_scratch.push(phys);
                }
            }
            Ok(())
        };

    match &evaluated.data {
        ColumnData::FlatBool(vals) => {
            push_matching(&mut |i| Ok(evaluated.is_valid(i) && vals[i] != 0))?;
        }
        ColumnData::Constant { value, .. } => {
            if preserve_outliers {
                push_matching(&mut |_| eval_const_truthy(value, dialect))?;
            } else if eval_const_truthy(value, dialect)? {
                return Ok(());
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

/// Evaluates `expr` over the active rows of `batch` under [`ErrorPolicy::FailFast`], returning a
/// clean dense [`ColumnVector`] of length `batch.len()` owning its own backing buffers.
pub fn eval_expr<'src>(
    batch: &VectorBatch<'src>,
    expr: &Expr,
    dialect: EvalDialect,
) -> Result<ColumnVector<'src>, EngineError> {
    let mut arena = ExprArena::new();
    let root = arena.lower_expr(expr);
    eval_expr_arena(batch, &arena, root, dialect)
}

/// Evaluates arena-indexed `expr` inside `arena` over the active rows of `batch` under
/// [`ErrorPolicy::FailFast`].
pub fn eval_expr_arena<'src>(
    batch: &VectorBatch<'src>,
    arena: &ExprArena,
    expr: ExprId,
    dialect: EvalDialect,
) -> Result<ColumnVector<'src>, EngineError> {
    eval_expr_arena_with_policy(batch, arena, expr, dialect, ErrorPolicy::FailFast)
}

/// Evaluates `expr` over the active rows of `batch` under [`ErrorPolicy::Capture`], returning a
/// clean [`ColumnVector`] and the transient [`ErrorMask`] recording any errored rows.
pub fn eval_expr_capturing<'src>(
    batch: &VectorBatch<'src>,
    expr: &Expr,
    dialect: EvalDialect,
) -> Result<(ColumnVector<'src>, ErrorMask), EngineError> {
    let mut arena = ExprArena::new();
    let root = arena.lower_expr(expr);
    eval_expr_arena_capturing(batch, &arena, root, dialect)
}

/// Evaluates arena-indexed `expr` inside `arena` over the active rows of `batch` under
/// [`ErrorPolicy::Capture`].
pub fn eval_expr_arena_capturing<'src>(
    batch: &VectorBatch<'src>,
    arena: &ExprArena,
    expr: ExprId,
    dialect: EvalDialect,
) -> Result<(ColumnVector<'src>, ErrorMask), EngineError> {
    let mut mask = ErrorMask::new(batch.len());
    let col =
        eval_expr_arena_with_policy(batch, arena, expr, dialect, ErrorPolicy::Capture(&mut mask))?;
    Ok((col, mask))
}

fn eval_expr_arena_with_policy<'src>(
    batch: &VectorBatch<'src>,
    arena: &ExprArena,
    expr: ExprId,
    dialect: EvalDialect,
    mut policy: ErrorPolicy<'_>,
) -> Result<ColumnVector<'src>, EngineError> {
    let len = batch.len();
    let node = arena
        .node(expr)
        .ok_or(EngineError::InvalidPlan("ExprId out of bounds"))?;
    match node {
        ExprNode::Col(col_id) => {
            let idx = col_id.0 as usize;
            let col = batch
                .columns
                .get(idx)
                .ok_or(EngineError::ColumnOutOfBounds {
                    index: idx,
                    num_columns: batch.columns.len(),
                })?;
            let mut out = col.clone();
            if let Some(sel) = &batch.sel {
                out.compact_by_sel(sel);
            }
            Ok(out)
        }
        ExprNode::Lit(lit_idx) => {
            let val = arena
                .lit(lit_idx)
                .ok_or(EngineError::InvalidPlan("literal index out of bounds"))?;
            Ok(const_col_for_scalar(val.clone(), len))
        }
        ExprNode::Unary(op, arg) => {
            let (v, arg_err) = eval_child(batch, arena, arg, dialect, &mut policy)?;
            eval_unary(op, &v, &arg_err, len, dialect, policy)
        }
        ExprNode::Binary(op, lhs, rhs) => {
            if matches!(op, BinaryOp::And | BinaryOp::Or) {
                return eval_logic_expr(op, batch, arena, lhs, rhs, dialect, len, policy);
            }
            let (l, l_err) = eval_child(batch, arena, lhs, dialect, &mut policy)?;
            let (r, r_err) = eval_child(batch, arena, rhs, dialect, &mut policy)?;
            eval_binary(op, &l, &l_err, &r, &r_err, len, dialect, policy)
        }
        ExprNode::Between(arg, lo, hi, lo_inc, hi_inc) => {
            let (a, ae) = eval_child(batch, arena, arg, dialect, &mut policy)?;
            let lop = if lo_inc { BinaryOp::Ge } else { BinaryOp::Gt };
            let hop = if hi_inc { BinaryOp::Le } else { BinaryOp::Lt };
            let (c1, e1) = eval_cmp_rhs(
                lop,
                &a,
                &ae,
                batch,
                arena,
                lo,
                len,
                dialect,
                false,
                &mut policy,
            )?;
            let (c2, e2) = eval_cmp_rhs(
                hop,
                &a,
                &ae,
                batch,
                arena,
                hi,
                len,
                dialect,
                true,
                &mut policy,
            )?;
            eval_logic_cols(BinaryOp::And, &c1, &e1, &c2, &e2, dialect, len, policy)
        }
        ExprNode::InList(arg, start, n) => {
            let items = arena.args(start, n);
            if items.is_empty() {
                return Ok(ColumnVector::new(
                    LogicalType::Bool,
                    ColumnData::FlatBool(vec![0u8; len]),
                ));
            }
            let (a, ae) = eval_child(batch, arena, arg, dialect, &mut policy)?;
            let (mut acc, mut acc_err) = eval_cmp_rhs(
                BinaryOp::Eq,
                &a,
                &ae,
                batch,
                arena,
                items[0],
                len,
                dialect,
                false,
                &mut policy,
            )?;
            for &id in &items[1..] {
                let (eq, ee) = eval_cmp_rhs(
                    BinaryOp::Eq,
                    &a,
                    &ae,
                    batch,
                    arena,
                    id,
                    len,
                    dialect,
                    true,
                    &mut policy,
                )?;
                let mut ne = ErrorMask::new(len);
                let p = match policy {
                    ErrorPolicy::FailFast => ErrorPolicy::FailFast,
                    ErrorPolicy::Capture(_) => ErrorPolicy::Capture(&mut ne),
                };
                acc = eval_logic_cols(BinaryOp::Or, &acc, &acc_err, &eq, &ee, dialect, len, p)?;
                acc_err = ne;
            }
            if let ErrorPolicy::Capture(dst) = policy {
                acc_err
                    .entries()
                    .iter()
                    .for_each(|&(r, c)| dst.set_error(r as usize, c));
            }
            Ok(acc)
        }
        ExprNode::Cast(arg, ty_idx) => {
            let to = arena
                .logical_type(ty_idx)
                .ok_or(EngineError::InvalidPlan("type index out of bounds"))?;
            let (v, arg_err) = eval_child(batch, arena, arg, dialect, &mut policy)?;
            eval_cast(&v, &arg_err, to, len, policy)
        }
        ExprNode::TryCatch(body, fallback) => {
            let mut body_err = ErrorMask::new(len);
            let body_col = eval_expr_arena_with_policy(
                batch,
                arena,
                body,
                dialect,
                ErrorPolicy::Capture(&mut body_err),
            )?;
            if !body_err.any_error() {
                return Ok(body_col);
            }
            let mut fb_err = ErrorMask::new(len);
            let fb_col = eval_expr_arena_with_policy(
                batch,
                arena,
                fallback,
                dialect,
                ErrorPolicy::Capture(&mut fb_err),
            )?;
            for &(r, _) in body_err.entries() {
                if let Some(code) = fb_err.code_at(r as usize) {
                    policy.record(r as usize, code)?;
                }
            }
            Ok(splice_try_catch(
                &body_col, &fb_col, &body_err, &fb_err, len,
            ))
        }
        ExprNode::Call(builtin, start, n) => eval_builtin(
            builtin,
            batch,
            arena,
            arena.args(start, n),
            len,
            dialect,
            policy,
        ),
        ExprNode::PathGet(base, start, n) => {
            let (v, base_err) = eval_child(batch, arena, base, dialect, &mut policy)?;
            eval_path_get(
                &v,
                &base_err,
                arena,
                arena.path(start, n),
                len,
                dialect,
                policy,
            )
        }
        ExprNode::Case(start, pair_count, else_expr) => eval_case_expr(
            batch,
            arena,
            arena.args(start, pair_count * 2),
            else_expr,
            len,
            dialect,
            policy,
        ),
        ExprNode::IsDistinctFrom(lhs, rhs, negated) => {
            let (l, l_err) = eval_child(batch, arena, lhs, dialect, &mut policy)?;
            let (r, r_err) = eval_child(batch, arena, rhs, dialect, &mut policy)?;
            eval_is_distinct_from(&l, &l_err, &r, &r_err, negated, len, dialect, policy)
        }
        ExprNode::Interval(_) => Ok(null_const_col(len)),
        ExprNode::Param(_) => Err(EngineError::InvalidPlan("unbound query parameter")),
        ExprNode::OuterCol(..) | ExprNode::Subquery(_) => Err(EngineError::InvalidPlan(
            "correlated subquery must be decorrelated before execution",
        )),
    }
}

fn splice_try_catch<'src>(
    body: &ColumnVector<'src>,
    fallback: &ColumnVector<'src>,
    body_err: &ErrorMask,
    fb_err: &ErrorMask,
    len: usize,
) -> ColumnVector<'src> {
    let b_flat = materialize_flat_if_needed(body, len);
    let f_flat = materialize_flat_if_needed(fallback, len);

    let mut val_bm = ValidityBitmap::all_valid(len);
    let mut abs_bm = ValidityBitmap::all_null(len);
    let (mut any_null, mut any_abs) = (false, false);

    let mut set_meta = |i: usize, src: &ColumnVector<'_>, errored: bool| {
        let mut set_null = |i: usize| {
            val_bm.set_null(i);
            any_null = true;
            false
        };
        if errored {
            return set_null(i);
        }
        match col_row_kind(src, i) {
            RowKind::Valid => true,
            RowKind::Null => set_null(i),
            RowKind::Absent => {
                abs_bm.set_valid(i);
                any_abs = true;
                set_null(i)
            }
        }
    };

    if b_flat.logical_type == f_flat.logical_type {
        macro_rules! splice_flat_arms {
            ($($var:ident : $zero:expr),+) => {
                match (&b_flat.data, &f_flat.data) {
                    $((ColumnData::$var(ba), ColumnData::$var(fa)) => {
                        let mut out = Vec::with_capacity(len);
                        for i in 0..len {
                            let v = if body_err.is_error(i) {
                                if set_meta(i, &f_flat, fb_err.is_error(i)) { fa[i] } else { $zero }
                            } else if set_meta(i, &b_flat, false) {
                                ba[i]
                            } else {
                                $zero
                            };
                            out.push(v);
                        }
                        return ColumnVector::with_validity_and_absent(
                            b_flat.logical_type.clone(),
                            ColumnData::$var(out),
                            any_null.then_some(val_bm),
                            any_abs.then(|| Box::new(abs_bm)),
                        );
                    })+
                    (
                        ColumnData::StringView { views: ba, buffers: b_bufs },
                        ColumnData::StringView { views: fa, buffers: f_bufs },
                    ) => {
                        let mut buffers = b_bufs.clone();
                        let f_base = buffers.len() as u32;
                        for b in f_bufs.as_slice() {
                            let _ = buffers.push(b.clone());
                        }
                        let mut views = Vec::with_capacity(len);
                        for i in 0..len {
                            let v = if body_err.is_error(i) {
                                if set_meta(i, &f_flat, fb_err.is_error(i)) {
                                    let sv = fa[i];
                                    if f_base == 0 || sv.is_inline() {
                                        sv
                                    } else {
                                        sv.with_loc(sv.buf_idx().unwrap_or(0) + f_base, sv.offset().unwrap_or(0))
                                    }
                                } else {
                                    StringView::EMPTY
                                }
                            } else if set_meta(i, &b_flat, false) {
                                ba[i]
                            } else {
                                StringView::EMPTY
                            };
                            views.push(v);
                        }
                        return ColumnVector::with_validity_and_absent(
                            b_flat.logical_type.clone(),
                            ColumnData::StringView { views, buffers },
                            any_null.then_some(val_bm),
                            any_abs.then(|| Box::new(abs_bm)),
                        );
                    }
                    _ => {}
                }
            };
        }
        splice_flat_arms!(
            FlatI32: 0,
            FlatI64: 0,
            FlatU64: 0,
            FlatI128: 0,
            FlatF64: 0.0,
            FlatBool: 0
        );
    }

    if body_err.entries().len() == len {
        let mut out = f_flat;
        for &(r, _) in fb_err.entries() {
            out.set_null(r as usize);
        }
        return out;
    }

    let mut vc = VariantColumn::with_capacity(len);
    let (mut owned, mut extra_bufs, mut scratch) =
        (Vec::new(), BufferBackingList::Empty, Vec::with_capacity(32));
    for i in 0..len {
        let (src, errored) = if body_err.is_error(i) {
            (&f_flat, fb_err.is_error(i))
        } else {
            (&b_flat, false)
        };
        if !set_meta(i, src, errored) {
            vc.metadata.push_row_meta(i, &VARIANT_EMPTY_METADATA);
            vc.values.push(VariantColumn::null_view());
            continue;
        }
        scratch.clear();
        let (row_meta, raw_bytes): (&[u8], &[u8]) = match &src.data {
            ColumnData::Variant(v) => {
                let raw = v.raw_value(i);
                if raw.is_empty() {
                    variant_enc::encode_null(&mut scratch);
                    (&VARIANT_EMPTY_METADATA[..], &scratch)
                } else {
                    (v.meta_for_row(i), raw)
                }
            }
            ColumnData::Constant {
                value: ScalarValue::Variant(f),
                ..
            } => match decode_variant_framed(f) {
                Some((m, r)) if !r.is_empty() => (m, r),
                _ => {
                    variant_enc::encode_null(&mut scratch);
                    (&VARIANT_EMPTY_METADATA[..], scratch.as_slice())
                }
            },
            _ => {
                variant_enc::encode_scalar(&mut scratch, &src.slice_row_typed_scalar(i));
                (&VARIANT_EMPTY_METADATA[..], &scratch)
            }
        };
        vc.metadata.push_row_meta(i, row_meta);
        vc.values.push(
            append_arena_view(raw_bytes, &mut owned, &mut extra_bufs, None)
                .unwrap_or_else(|_| VariantColumn::null_view()),
        );
    }
    let _ = flush_arena_chunk(&mut owned, &mut extra_bufs, None);
    vc.buffers = extra_bufs.into_owned();
    ColumnVector::with_validity_and_absent(
        LogicalType::Variant,
        ColumnData::Variant(Box::new(vc)),
        any_null.then_some(val_bm),
        any_abs.then(|| Box::new(abs_bm)),
    )
}

fn decode_logic_chunk(
    col: &ColumnVector<'_>,
    err: &ErrorMask,
    start: usize,
    count: usize,
    active_mask: u64,
    dialect: EvalDialect,
    policy: &mut ErrorPolicy<'_>,
) -> Result<(LogicPlanes, u64), EngineError> {
    let (mut t, mut k, mut p, mut em) = (0u64, 0u64, 0u64, 0u64);
    for lane in 0..count {
        let bit = 1u64 << lane;
        if (active_mask & bit) == 0 {
            continue;
        }
        let i = start + lane;
        if let Some(code) = err.code_at(i) {
            policy.record(i, code)?;
            em |= bit;
            continue;
        }
        match col_row_kind(col, i) {
            RowKind::Absent => {}
            RowKind::Null => p |= bit,
            RowKind::Valid => {
                p |= bit;
                match col_as_bool(col, i, dialect) {
                    Ok(b) => {
                        k |= bit;
                        if b {
                            t |= bit;
                        }
                    }
                    Err(_) => {
                        policy.record(i, EvalErrorCode::TypeMismatch)?;
                        em |= bit;
                    }
                }
            }
        }
    }
    Ok((
        LogicPlanes::from_column_planes(t, k, p, dialect.config().logic),
        em,
    ))
}

#[inline]
fn emit_logic_chunk(
    out_t: u64,
    null_mask: u64,
    start: usize,
    count: usize,
    len: usize,
    out: &mut Vec<u8>,
    val_bm: &mut Option<ValidityBitmap>,
) {
    for lane in 0..count {
        let bit = 1u64 << lane;
        if (null_mask & bit) != 0 {
            out.push(0);
            mark_null_at(val_bm, len, start + lane);
        } else {
            out.push(u8::from((out_t & bit) != 0));
        }
    }
}

fn eval_unary_num<'src>(
    arg: &ColumnVector<'src>,
    arg_err: &ErrorMask,
    len: usize,
    dialect: EvalDialect,
    mut policy: ErrorPolicy<'_>,
    is_abs: bool,
) -> Result<ColumnVector<'src>, EngineError> {
    let cfg = dialect.config();
    let m = materialize_flat_if_needed(arg, len);
    let mut val_bm = m.validity().cloned();
    let mut abs_bm = m.absent().cloned().map(Box::new);
    if cfg.err_mode == ErrorMode::ErrorOnAbsent && abs_bm.is_some() {
        for i in 0..len {
            if m.is_absent(i) && !arg_err.is_error(i) {
                policy.record(i, EvalErrorCode::AbsentInStrictOp)?;
            }
        }
        abs_bm = None;
    } else if cfg.logic == LogicMode::Sql3vl {
        abs_bm = None;
    }
    macro_rules! signed_un {
        ($v:expr, $var:ident) => {{
            let mut out = vec![0; len];
            for i in 0..len {
                if let Some(code) = arg_err.code_at(i) {
                    policy.record(i, code)?;
                    mark_null_at(&mut val_bm, len, i);
                } else if m.is_valid(i) {
                    let res = if is_abs {
                        $v[i].checked_abs()
                    } else {
                        $v[i].checked_neg()
                    };
                    match res {
                        Some(x) => out[i] = x,
                        None => {
                            policy.record(i, EvalErrorCode::Overflow)?;
                            mark_null_at(&mut val_bm, len, i);
                        }
                    }
                }
            }
            ColumnData::$var(out)
        }};
    }
    let (out_ty, data) = match (&m.logical_type, &m.data) {
        (LogicalType::Int32 | LogicalType::Decimal { .. }, ColumnData::FlatI32(v)) => {
            (m.logical_type.clone(), signed_un!(v, FlatI32))
        }
        (LogicalType::Int64 | LogicalType::Decimal { .. }, ColumnData::FlatI64(v)) => {
            (m.logical_type.clone(), signed_un!(v, FlatI64))
        }
        (LogicalType::Decimal { .. }, ColumnData::FlatI128(v)) => {
            (m.logical_type.clone(), signed_un!(v, FlatI128))
        }
        (LogicalType::UInt64, ColumnData::FlatU64(v)) => {
            for &(r, code) in arg_err.entries() {
                policy.record(r as usize, code)?;
                mark_null_at(&mut val_bm, len, r as usize);
            }
            if is_abs {
                (LogicalType::UInt64, ColumnData::FlatU64(v.clone()))
            } else {
                let mut out = vec![0i128; len];
                for i in 0..len {
                    if m.is_valid(i) && !arg_err.is_error(i) {
                        out[i] = -(i128::from(v[i]));
                    }
                }
                (
                    LogicalType::Decimal {
                        precision: 38,
                        scale: 0,
                    },
                    ColumnData::FlatI128(out),
                )
            }
        }
        (LogicalType::Float64, ColumnData::FlatF64(v)) => {
            for &(r, code) in arg_err.entries() {
                policy.record(r as usize, code)?;
                mark_null_at(&mut val_bm, len, r as usize);
            }
            let out = v
                .iter()
                .map(|&x| if is_abs { x.abs() } else { -x })
                .collect();
            (LogicalType::Float64, ColumnData::FlatF64(out))
        }
        _ => {
            policy.record_all(len, EvalErrorCode::TypeMismatch)?;
            return Ok(null_const_col(len));
        }
    };
    Ok(ColumnVector::with_validity_and_absent(
        out_ty, data, val_bm, abs_bm,
    ))
}

fn eval_unary<'src>(
    op: UnaryOp,
    arg: &ColumnVector<'src>,
    arg_err: &ErrorMask,
    len: usize,
    dialect: EvalDialect,
    mut policy: ErrorPolicy<'_>,
) -> Result<ColumnVector<'src>, EngineError> {
    if op == UnaryOp::Neg {
        return eval_unary_num(arg, arg_err, len, dialect, policy, false);
    }
    let cfg = dialect.config();
    let (mut out, mut val_bm) = (Vec::with_capacity(len), None);
    if op == UnaryOp::Not {
        let mut start = 0;
        while start < len {
            let count = (len - start).min(64);
            let mask = if count == 64 { !0 } else { (1u64 << count) - 1 };
            let (lp, em) =
                decode_logic_chunk(arg, arg_err, start, count, mask, dialect, &mut policy)?;
            let r = lp.not_for(cfg.logic);
            let (out_t, null_mask) = match cfg.logic {
                LogicMode::Sql3vl => (r.to_truthy_mask(), (!r.k & mask) | em),
                LogicMode::Jq2vl | LogicMode::Sq4vl => (r.to_truthy_mask() & !em, em),
            };
            emit_logic_chunk(out_t, null_mask, start, count, len, &mut out, &mut val_bm);
            start += count;
        }
        return Ok(ColumnVector::with_validity(
            LogicalType::Bool,
            ColumnData::FlatBool(out),
            val_bm,
        ));
    }
    for i in 0..len {
        if let Some(code) = arg_err.code_at(i) {
            policy.record(i, code)?;
            out.push(0);
            mark_null_at(&mut val_bm, len, i);
            continue;
        }
        let rk = col_row_kind(arg, i);
        out.push(u8::from(match op {
            UnaryOp::IsPresent => rk != RowKind::Absent,
            UnaryOp::IsNull => {
                rk == RowKind::Null || (cfg.logic != LogicMode::Sq4vl && rk == RowKind::Absent)
            }
            UnaryOp::IsNotNull => rk == RowKind::Valid,
            UnaryOp::Neg | UnaryOp::Not => unreachable!(),
        }));
    }
    Ok(ColumnVector::with_validity(
        LogicalType::Bool,
        ColumnData::FlatBool(out),
        val_bm,
    ))
}

fn col_as_bool(
    col: &ColumnVector<'_>,
    row: usize,
    dialect: EvalDialect,
) -> Result<bool, EngineError> {
    let err = || Err(EngineError::TypeMismatch("expected Bool operand"));
    match &col.data {
        ColumnData::FlatBool(v) => Ok(v[row] != 0),
        ColumnData::Constant { value, .. } => match value {
            ScalarValue::Bool(b) => Ok(*b),
            ScalarValue::Null | ScalarValue::Absent => Ok(false),
            _ if dialect == EvalDialect::Jq2vl => Ok(true),
            _ => err(),
        },
        ColumnData::Dictionary { keys, values } => col_as_bool(values, keys.get(row), dialect),
        ColumnData::Variant(vc) => match vc.value_ref(row) {
            None | Some(VariantRef::Null) => Ok(false),
            Some(VariantRef::Bool(b)) => Ok(b),
            Some(_) if dialect == EvalDialect::Jq2vl => Ok(true),
            Some(_) => err(),
        },
        _ if dialect == EvalDialect::Jq2vl => Ok(true),
        _ => err(),
    }
}

fn gather_dict_slice<T: Copy>(
    col: &ColumnVector<'_>,
    keys: &crate::model::columnar::DictKeys,
    src: &[T],
    len: usize,
    zero: T,
) -> (Vec<T>, Option<ValidityBitmap>, Option<Box<ValidityBitmap>>) {
    let mut out = Vec::with_capacity(len);
    let (mut val_bm, mut abs_bm) = (None, None);
    for i in 0..len {
        match col_row_kind(col, i) {
            RowKind::Valid => out.push(src[keys.get(i)]),
            RowKind::Null => {
                mark_null_at(&mut val_bm, len, i);
                out.push(zero);
            }
            RowKind::Absent => {
                mark_null_at(&mut val_bm, len, i);
                mark_absent_at(&mut abs_bm, len, i);
                out.push(zero);
            }
        }
    }
    (out, val_bm, abs_bm)
}

fn materialize_flat_if_needed<'src>(col: &ColumnVector<'src>, len: usize) -> ColumnVector<'src> {
    match &col.data {
        ColumnData::Constant { value, .. } => {
            if value.is_null_or_absent() {
                return const_col_for_scalar(value.clone(), len);
            }
            let data = match *value {
                ScalarValue::Bool(b) => ColumnData::FlatBool(vec![u8::from(b); len]),
                ScalarValue::Int32(v) | ScalarValue::Date32(v) => ColumnData::FlatI32(vec![v; len]),
                ScalarValue::Int64(v) | ScalarValue::Timestamp64 { ticks: v, .. } => {
                    ColumnData::FlatI64(vec![v; len])
                }
                ScalarValue::UInt64(v) => ColumnData::FlatU64(vec![v; len]),
                ScalarValue::Int128(v) | ScalarValue::Decimal128 { value: v, .. } => {
                    ColumnData::FlatI128(vec![v; len])
                }
                ScalarValue::Float64(v) => ColumnData::FlatF64(vec![v; len]),
                _ => return col.clone(),
            };
            ColumnVector::with_validity_and_absent(
                scalar_logical_type(value),
                data,
                col.validity().cloned(),
                col.absent().cloned().map(Box::new),
            )
        }
        ColumnData::Dictionary { keys, values } => {
            macro_rules! gather_flat_arms {
                ($($var:ident : $zero:expr),+) => {
                    match &values.data {
                        $(ColumnData::$var(v) => {
                            let (data, val_bm, abs_bm) = gather_dict_slice(col, keys, v, len, $zero);
                            ColumnVector::with_validity_and_absent(
                                values.logical_type.clone(),
                                ColumnData::$var(data),
                                val_bm,
                                abs_bm,
                            )
                        })+
                        ColumnData::StringView { views, buffers } => {
                            let (data, val_bm, abs_bm) =
                                gather_dict_slice(col, keys, views, len, StringView::EMPTY);
                            ColumnVector::with_validity_and_absent(
                                values.logical_type.clone(),
                                ColumnData::StringView {
                                    views: data,
                                    buffers: buffers.clone(),
                                },
                                val_bm,
                                abs_bm,
                            )
                        }
                        _ => col.clone(),
                    }
                };
            }
            gather_flat_arms!(
                FlatI32: 0,
                FlatI64: 0,
                FlatU64: 0,
                FlatI128: 0,
                FlatF64: 0.0,
                FlatBool: 0
            )
        }
        _ => col.clone(),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NumKind {
    I32,
    I64,
    U64,
    I128,
    F64,
}

fn base_logical_type(ty: &LogicalType) -> &LogicalType {
    match ty {
        LogicalType::Dict { value_type, .. } => value_type.as_ref(),
        other => other,
    }
}

fn flat_num_kind(data: &ColumnData<'_>) -> Option<NumKind> {
    match data {
        ColumnData::FlatI32(_)
        | ColumnData::Constant {
            value: ScalarValue::Int32(_),
            ..
        } => Some(NumKind::I32),
        ColumnData::FlatI64(_)
        | ColumnData::Constant {
            value: ScalarValue::Int64(_),
            ..
        } => Some(NumKind::I64),
        ColumnData::FlatU64(_)
        | ColumnData::Constant {
            value: ScalarValue::UInt64(_),
            ..
        } => Some(NumKind::U64),
        ColumnData::FlatI128(_)
        | ColumnData::Constant {
            value: ScalarValue::Int128(_) | ScalarValue::Decimal128 { .. },
            ..
        } => Some(NumKind::I128),
        ColumnData::FlatF64(_)
        | ColumnData::Constant {
            value: ScalarValue::Float64(_),
            ..
        } => Some(NumKind::F64),
        _ => None,
    }
}

fn num_kind(col: &ColumnVector<'_>) -> Option<NumKind> {
    if let ColumnData::Dictionary { values, .. } = &col.data {
        return num_kind(values);
    }
    matches!(
        base_logical_type(&col.logical_type),
        LogicalType::Int32
            | LogicalType::Int64
            | LogicalType::UInt64
            | LogicalType::Float64
            | LogicalType::Decimal { scale: 0, .. }
    )
    .then(|| flat_num_kind(&col.data))
    .flatten()
}

fn same_scale_decimal_num_kind(
    l: &ColumnVector<'_>,
    r: &ColumnVector<'_>,
) -> Option<(NumKind, NumKind)> {
    match (
        base_logical_type(&l.logical_type),
        base_logical_type(&r.logical_type),
    ) {
        (LogicalType::Decimal { scale: sl, .. }, LogicalType::Decimal { scale: sr, .. })
            if sl == sr =>
        {
            flat_num_kind(&l.data).zip(flat_num_kind(&r.data))
        }
        _ => None,
    }
}

#[inline]
fn col_is_guaranteed_all_valid(col: &ColumnVector<'_>) -> bool {
    col.is_fast_all_valid() && !matches!(col.data, ColumnData::Variant(_))
}

fn promote_num(a: NumKind, b: NumKind) -> NumKind {
    if a == NumKind::F64 || b == NumKind::F64 {
        NumKind::F64
    } else if a == NumKind::U64 && b == NumKind::U64 {
        NumKind::U64
    } else if a == NumKind::I128 || b == NumKind::I128 || a == NumKind::U64 || b == NumKind::U64 {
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
            ColumnData::FlatU64(v) => v.iter().map(|&x| x as $ty).collect::<Vec<$ty>>(),
            ColumnData::FlatI32(v) => v.iter().map(|&x| x as $ty).collect::<Vec<$ty>>(),
            ColumnData::FlatI128(v) => v.iter().map(|&x| x as $ty).collect::<Vec<$ty>>(),
            _ => vec![$zero; $len],
        }
    };
}

fn combine_binary_validity(
    l: &ColumnVector<'_>,
    l_err: &ErrorMask,
    r: &ColumnVector<'_>,
    r_err: &ErrorMask,
    len: usize,
    dialect: EvalDialect,
    policy: &mut ErrorPolicy<'_>,
) -> Result<(Option<ValidityBitmap>, Option<Box<ValidityBitmap>>), EngineError> {
    if col_is_guaranteed_all_valid(l)
        && col_is_guaranteed_all_valid(r)
        && !l_err.any_error()
        && !r_err.any_error()
    {
        return Ok((None, None));
    }
    let (mut val_bm, mut abs_bm) = (None, None);
    for i in 0..len {
        if let Some(code) = l_err.code_at(i).or_else(|| r_err.code_at(i)) {
            policy.record(i, code)?;
            mark_null_at(&mut val_bm, len, i);
            continue;
        }
        match (col_row_kind(l, i), col_row_kind(r, i)) {
            (RowKind::Valid, RowKind::Valid) => {}
            (RowKind::Absent, _) | (_, RowKind::Absent) => {
                mark_null_at(&mut val_bm, len, i);
                match dialect {
                    EvalDialect::Sq => policy.record(i, EvalErrorCode::AbsentInStrictOp)?,
                    EvalDialect::Sql3vl => {}
                    EvalDialect::Jq2vl => mark_absent_at(&mut abs_bm, len, i),
                }
            }
            _ => mark_null_at(&mut val_bm, len, i),
        }
    }
    Ok((val_bm, abs_bm))
}

#[inline(always)]
fn checked_int_bin<T: Copy>(
    a: &[T],
    b: &[T],
    out: &mut [T],
    val_bm: &mut Option<ValidityBitmap>,
    policy: &mut ErrorPolicy<'_>,
    f: impl Fn(T, T) -> Option<T>,
) -> Result<(), EngineError> {
    let n = out.len();
    for i in 0..n {
        if val_bm.as_ref().is_none_or(|bm| bm.is_valid(i)) {
            match f(a[i], b[i]) {
                Some(v) => out[i] = v,
                None => {
                    policy.record(i, EvalErrorCode::Overflow)?;
                    mark_null_at(val_bm, n, i);
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_binary<'src>(
    op: BinaryOp,
    lhs: &ColumnVector<'src>,
    l_err: &ErrorMask,
    rhs: &ColumnVector<'src>,
    r_err: &ErrorMask,
    len: usize,
    dialect: EvalDialect,
    mut policy: ErrorPolicy<'_>,
) -> Result<ColumnVector<'src>, EngineError> {
    let is_const_nullish = |c: &ColumnVector<'_>| matches!(c.data, ColumnData::Constant { ref value, .. } if value.is_null_or_absent());
    let (lhs_nullish, rhs_nullish) = (is_const_nullish(lhs), is_const_nullish(rhs));
    let l = materialize_flat_if_needed(lhs, len);
    let r = materialize_flat_if_needed(rhs, len);

    if let Some(cmp) = op.to_cmp_op() {
        if (lhs_nullish || rhs_nullish) && dialect == EvalDialect::Sql3vl {
            let (val_bm, _) =
                combine_binary_validity(&l, l_err, &r, r_err, len, dialect, &mut policy)?;
            return Ok(ColumnVector::with_validity(
                LogicalType::Bool,
                ColumnData::FlatBool(vec![0u8; len]),
                val_bm,
            ));
        }
        return eval_cmp_vectors(cmp, &l, l_err, &r, r_err, len, dialect, policy);
    }

    if lhs_nullish || rhs_nullish {
        if dialect == EvalDialect::Jq2vl && op == BinaryOp::Add {
            let mut out = if lhs_nullish && !rhs_nullish {
                r
            } else if rhs_nullish && !lhs_nullish {
                l
            } else {
                null_const_col(len)
            };
            for i in 0..len {
                if let Some(code) = l_err.code_at(i).or_else(|| r_err.code_at(i)) {
                    policy.record(i, code)?;
                    out.set_null(i);
                }
            }
            return Ok(out);
        }
        let (val_bm, abs_bm) =
            combine_binary_validity(&l, l_err, &r, r_err, len, dialect, &mut policy)?;
        return Ok(ColumnVector::with_validity_and_absent(
            LogicalType::Null,
            ColumnData::Constant {
                value: ScalarValue::Null,
                len,
            },
            val_bm,
            abs_bm,
        ));
    }

    let (mut val_bm, mut abs_bm) =
        combine_binary_validity(&l, l_err, &r, r_err, len, dialect, &mut policy)?;

    let (lt_base, rt_base) = (
        base_logical_type(&l.logical_type),
        base_logical_type(&r.logical_type),
    );
    if op == BinaryOp::Add
        && matches!(lt_base, LogicalType::Utf8)
        && matches!(rt_base, LogicalType::Utf8)
    {
        return eval_utf8_add(&l, &r, len, dialect, val_bm, abs_bm, &mut policy);
    }
    if matches!(lt_base, LogicalType::Variant) || matches!(rt_base, LogicalType::Variant) {
        return eval_variant_arith(op, &l, &r, len, dialect, val_bm, abs_bm, &mut policy);
    }

    let Some((lk, rk)) = num_kind(&l).zip(num_kind(&r)).or_else(|| {
        matches!(op, BinaryOp::Add | BinaryOp::Sub)
            .then(|| same_scale_decimal_num_kind(&l, &r))
            .flatten()
    }) else {
        policy.record_all(len, EvalErrorCode::TypeMismatch)?;
        return Ok(null_const_col(len));
    };

    macro_rules! jq_add_loop {
        ($a:expr, $b:expr, $out:expr, |$av:ident, $bv:ident, $i:ident| $sum:expr) => {{
            abs_bm = None;
            for $i in 0..len {
                if policy.is_error($i) {
                    continue;
                }
                match (col_row_kind(&l, $i), col_row_kind(&r, $i)) {
                    (RowKind::Valid, RowKind::Valid) => {
                        let ($av, $bv) = ($a[$i], $b[$i]);
                        $sum;
                    }
                    (RowKind::Valid, _) => {
                        $out[$i] = $a[$i];
                        if let Some(bm) = &mut val_bm {
                            bm.set_valid($i);
                        }
                    }
                    (_, RowKind::Valid) => {
                        $out[$i] = $b[$i];
                        if let Some(bm) = &mut val_bm {
                            bm.set_valid($i);
                        }
                    }
                    _ => mark_null_at(&mut val_bm, len, $i),
                }
            }
        }};
    }

    macro_rules! eval_int_arith {
        ($ty:ty, $a:expr, $b:expr, $lt:expr, $variant:ident) => {{
            let (a, b) = ($a, $b);
            let mut out: Vec<$ty> = vec![0; len];
            match op {
                BinaryOp::Add if dialect == EvalDialect::Jq2vl && val_bm.is_some() => {
                    jq_add_loop!(a, b, out, |av, bv, i| match av.checked_add(bv) {
                        Some(v) => out[i] = v,
                        None => {
                            policy.record(i, EvalErrorCode::Overflow)?;
                            mark_null_at(&mut val_bm, len, i);
                        }
                    });
                }
                BinaryOp::Add => checked_int_bin(
                    &a,
                    &b,
                    &mut out,
                    &mut val_bm,
                    &mut policy,
                    <$ty>::checked_add,
                )?,
                BinaryOp::Sub => checked_int_bin(
                    &a,
                    &b,
                    &mut out,
                    &mut val_bm,
                    &mut policy,
                    <$ty>::checked_sub,
                )?,
                BinaryOp::Mul => checked_int_bin(
                    &a,
                    &b,
                    &mut out,
                    &mut val_bm,
                    &mut policy,
                    <$ty>::checked_mul,
                )?,
                BinaryOp::Div | BinaryOp::Mod => {
                    for i in 0..len {
                        if val_bm.as_ref().is_some_and(|bm| !bm.is_valid(i)) {
                            continue;
                        }
                        if b[i] == 0 {
                            if dialect.config().num_mode != NumMode::SqSafeDiv {
                                policy.record(i, EvalErrorCode::DivisionByZero)?;
                            }
                            mark_null_at(&mut val_bm, len, i);
                        } else if let Some(v) = if op == BinaryOp::Div {
                            a[i].checked_div(b[i])
                        } else {
                            a[i].checked_rem(b[i])
                        } {
                            out[i] = v;
                        } else {
                            policy.record(i, EvalErrorCode::Overflow)?;
                            mark_null_at(&mut val_bm, len, i);
                        }
                    }
                }
                _ => unreachable!(),
            }
            Ok(ColumnVector::with_validity_and_absent(
                $lt,
                ColumnData::$variant(out),
                val_bm,
                abs_bm,
            ))
        }};
    }

    match promote_num(lk, rk) {
        NumKind::F64 => {
            let (a, b) = (to_num_vec!(l, len, f64, 0.0), to_num_vec!(r, len, f64, 0.0));
            let mut out = vec![0.0f64; len];
            match op {
                BinaryOp::Add if dialect == EvalDialect::Jq2vl && val_bm.is_some() => {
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
                    for i in 0..len {
                        if val_bm.as_ref().is_some_and(|bm| !bm.is_valid(i)) {
                            continue;
                        }
                        if b[i] == 0.0 && dialect != EvalDialect::Sql3vl {
                            if dialect == EvalDialect::Jq2vl {
                                policy.record(i, EvalErrorCode::DivisionByZero)?;
                            }
                            mark_null_at(&mut val_bm, len, i);
                            continue;
                        }
                        out[i] = if op == BinaryOp::Div {
                            a[i] / b[i]
                        } else {
                            a[i] % b[i]
                        };
                    }
                }
                _ => unreachable!(),
            }
            Ok(ColumnVector::with_validity_and_absent(
                LogicalType::Float64,
                ColumnData::FlatF64(out),
                val_bm,
                abs_bm,
            ))
        }
        NumKind::I64 => eval_int_arith!(
            i64,
            to_num_vec!(l, len, i64, 0),
            to_num_vec!(r, len, i64, 0),
            LogicalType::Int64,
            FlatI64
        ),
        NumKind::U64 => {
            let (ColumnData::FlatU64(a), ColumnData::FlatU64(b)) = (&l.data, &r.data) else {
                unreachable!()
            };
            eval_int_arith!(
                u64,
                a.as_slice(),
                b.as_slice(),
                LogicalType::UInt64,
                FlatU64
            )
        }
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
                scale: 0
            },
            FlatI128
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_logic_expr<'src>(
    op: BinaryOp,
    batch: &VectorBatch<'src>,
    arena: &ExprArena,
    lhs_expr: ExprId,
    rhs_expr: ExprId,
    dialect: EvalDialect,
    len: usize,
    mut policy: ErrorPolicy<'_>,
) -> Result<ColumnVector<'src>, EngineError> {
    let (lhs, l_err) = eval_child(batch, arena, lhs_expr, dialect, &mut policy)?;
    let mut r_err = ErrorMask::new(len);
    let rhs = eval_expr_arena_with_policy(
        batch,
        arena,
        rhs_expr,
        dialect,
        ErrorPolicy::Capture(&mut r_err),
    )?;
    eval_logic_cols(op, &lhs, &l_err, &rhs, &r_err, dialect, len, policy)
}

#[allow(clippy::too_many_arguments)]
fn eval_logic_cols<'src>(
    op: BinaryOp,
    lhs: &ColumnVector<'src>,
    l_err: &ErrorMask,
    rhs: &ColumnVector<'src>,
    r_err: &ErrorMask,
    dialect: EvalDialect,
    len: usize,
    mut policy: ErrorPolicy<'_>,
) -> Result<ColumnVector<'src>, EngineError> {
    let cfg = dialect.config();
    let is_and = op == BinaryOp::And;
    let mut out = Vec::with_capacity(len);
    let mut val_bm: Option<ValidityBitmap> = None;

    let mut start = 0;
    while start < len {
        let count = (len - start).min(64);
        let mask = if count == 64 { !0 } else { (1u64 << count) - 1 };
        let (lp, l_em) = decode_logic_chunk(lhs, l_err, start, count, mask, dialect, &mut policy)?;
        let dom_mask = if is_and {
            match cfg.logic {
                LogicMode::Sql3vl => !lp.t & lp.k,
                LogicMode::Jq2vl | LogicMode::Sq4vl => !lp.to_truthy_mask(),
            }
        } else {
            lp.to_truthy_mask()
        };
        let need_rhs = mask & !dom_mask & !l_em;
        let (rp, r_em) = if need_rhs != 0 {
            decode_logic_chunk(rhs, r_err, start, count, need_rhs, dialect, &mut policy)?
        } else {
            (LogicPlanes::default(), 0)
        };
        let res = if is_and { lp.and(rp) } else { lp.or(rp) };
        let err_mask = l_em | r_em;
        let null_mask = match cfg.logic {
            LogicMode::Sql3vl => (!res.k & mask) | err_mask,
            LogicMode::Jq2vl | LogicMode::Sq4vl => err_mask,
        };
        emit_logic_chunk(
            res.to_truthy_mask(),
            null_mask,
            start,
            count,
            len,
            &mut out,
            &mut val_bm,
        );
        start += count;
    }
    Ok(ColumnVector::with_validity(
        LogicalType::Bool,
        ColumnData::FlatBool(out),
        val_bm,
    ))
}

fn row_str_or_bin<'a>(col: &'a ColumnVector<'_>, i: usize) -> Option<(&'a [u8], bool)> {
    match &col.data {
        ColumnData::StringView { views, buffers } => Some((
            views[i].as_bytes(buffers),
            matches!(col.logical_type, LogicalType::Binary),
        )),
        ColumnData::Constant {
            value: ScalarValue::Utf8(s),
            ..
        } => Some((s.as_bytes(), false)),
        ColumnData::Constant {
            value: ScalarValue::Binary(b),
            ..
        } => Some((b.as_slice(), true)),
        ColumnData::Variant(vc) => match vc.value_ref(i) {
            Some(VariantRef::Str(b)) => Some((b, false)),
            Some(VariantRef::Binary(b)) => Some((b, true)),
            _ => None,
        },
        _ => None,
    }
}

fn eval_case_expr<'src>(
    batch: &VectorBatch<'src>,
    arena: &ExprArena,
    pairs: &[ExprId],
    else_expr: Option<ExprId>,
    len: usize,
    dialect: EvalDialect,
    mut policy: ErrorPolicy<'_>,
) -> Result<ColumnVector<'src>, EngineError> {
    let mut conds = Vec::with_capacity(pairs.len() / 2);
    let mut vals = Vec::with_capacity(pairs.len() / 2);
    let mut val_types = Vec::with_capacity(pairs.len() / 2 + 1);
    for ch in pairs.chunks_exact(2) {
        let mut cerr = ErrorMask::new(len);
        let ccol = eval_expr_arena_with_policy(
            batch,
            arena,
            ch[0],
            dialect,
            ErrorPolicy::Capture(&mut cerr),
        )?;
        let mut verr = ErrorMask::new(len);
        let vcol = eval_expr_arena_with_policy(
            batch,
            arena,
            ch[1],
            dialect,
            ErrorPolicy::Capture(&mut verr),
        )?;
        val_types.push(vcol.logical_type.clone());
        conds.push((ccol, cerr));
        vals.push((vcol, verr));
    }
    let else_eval = if let Some(eid) = else_expr {
        let mut eerr = ErrorMask::new(len);
        let ecol = eval_expr_arena_with_policy(
            batch,
            arena,
            eid,
            dialect,
            ErrorPolicy::Capture(&mut eerr),
        )?;
        val_types.push(ecol.logical_type.clone());
        Some((ecol, eerr))
    } else {
        None
    };
    let out_ty = super::stdlib::common_type(&val_types);
    let mut out = Vec::with_capacity(len);
    for row in 0..len {
        let mut matched = false;
        for (i, (ccol, cerr)) in conds.iter().enumerate() {
            if let Some(code) = cerr.code_at(row) {
                policy.record(row, code)?;
                out.push(ScalarValue::Null);
                matched = true;
                break;
            }
            if ccol.is_valid(row) && col_as_bool(ccol, row, dialect)? {
                let (vcol, verr) = &vals[i];
                if let Some(code) = verr.code_at(row) {
                    policy.record(row, code)?;
                    out.push(ScalarValue::Null);
                } else {
                    out.push(vcol.slice_row_typed_scalar(row));
                }
                matched = true;
                break;
            }
        }
        if !matched {
            if let Some((ecol, eerr)) = &else_eval {
                if let Some(code) = eerr.code_at(row) {
                    policy.record(row, code)?;
                    out.push(ScalarValue::Null);
                } else {
                    out.push(ecol.slice_row_typed_scalar(row));
                }
            } else {
                out.push(ScalarValue::Null);
            }
        }
    }
    super::stdlib::scalars_to_column(out_ty, &out)
}

#[allow(clippy::too_many_arguments)]
fn eval_is_distinct_from<'src>(
    l: &ColumnVector<'src>,
    l_err: &ErrorMask,
    r: &ColumnVector<'src>,
    r_err: &ErrorMask,
    negated: bool,
    len: usize,
    dialect: EvalDialect,
    mut policy: ErrorPolicy<'_>,
) -> Result<ColumnVector<'src>, EngineError> {
    let key = SortKey::asc(0);
    let cmp_mode = dialect.cmp_mode();
    let mut out = Vec::with_capacity(len);
    let mut val_bm = None;
    for i in 0..len {
        if let Some(code) = l_err.code_at(i).or_else(|| r_err.code_at(i)) {
            policy.record(i, code)?;
            mark_null_at(&mut val_bm, len, i);
            out.push(0u8);
            continue;
        }
        let ls = l.slice_row_typed_scalar(i);
        let rs = r.slice_row_typed_scalar(i);
        let equal = if ls.is_null_or_absent() && rs.is_null_or_absent() {
            true
        } else if ls.is_null_or_absent() || rs.is_null_or_absent() {
            false
        } else {
            cmp_scalars(&ls, &rs, &key, cmp_mode) == Ordering::Equal
        };
        let is_distinct = !equal;
        out.push(u8::from(if negated { !is_distinct } else { is_distinct }));
    }
    Ok(ColumnVector::with_validity(
        LogicalType::Bool,
        ColumnData::FlatBool(out),
        val_bm,
    ))
}

fn eval_builtin<'src>(
    builtin: BuiltinId,
    batch: &VectorBatch<'src>,
    arena: &ExprArena,
    args: &[ExprId],
    len: usize,
    dialect: EvalDialect,
    mut policy: ErrorPolicy<'_>,
) -> Result<ColumnVector<'src>, EngineError> {
    // Short-circuit `COALESCE` / `IFNULL` so later arguments are never evaluated for valid rows.
    if matches!(builtin, BuiltinId::Coalesce | BuiltinId::IfNull) {
        if args.is_empty() || (builtin == BuiltinId::IfNull && args.len() != 2) {
            return Err(EngineError::InvalidPlan("invalid coalesce argument count"));
        }
        let (mut acc, mut acc_err) = eval_child(batch, arena, args[0], dialect, &mut policy)?;
        for &(r, code) in acc_err.entries() {
            policy.record(r as usize, code)?;
        }
        for &id in &args[1..] {
            let mut missing = ErrorMask::new(len);
            for i in 0..len {
                if !acc_err.is_error(i) && col_row_kind(&acc, i) != RowKind::Valid {
                    missing.set_error(i, EvalErrorCode::TypeMismatch);
                }
            }
            if !missing.any_error() {
                break;
            }
            let mut next_err = ErrorMask::new(len);
            let next = eval_expr_arena_with_policy(
                batch,
                arena,
                id,
                dialect,
                ErrorPolicy::Capture(&mut next_err),
            )?;
            let mut masked_next_err = ErrorMask::new(len);
            for &(r, _) in missing.entries() {
                if let Some(code) = next_err.code_at(r as usize) {
                    policy.record(r as usize, code)?;
                    acc_err.set_error(r as usize, code);
                    masked_next_err.set_error(r as usize, code);
                }
            }
            acc = splice_try_catch(&acc, &next, &missing, &masked_next_err, len);
        }
        return Ok(acc);
    }

    let mut eval_cols = Vec::with_capacity(args.len());
    let mut arg_errs = Vec::with_capacity(args.len());
    let mut intervals = Vec::with_capacity(args.len());
    for &arg_id in args {
        if let Some(ExprNode::Interval(iv_idx)) = arena.node(arg_id) {
            intervals.push(arena.interval(iv_idx));
            eval_cols.push(null_const_col(len));
            arg_errs.push(ErrorMask::new(len));
        } else {
            intervals.push(None);
            let (col, err) = eval_child(batch, arena, arg_id, dialect, &mut policy)?;
            eval_cols.push(col);
            arg_errs.push(err);
        }
    }
    let ctx = super::stdlib::EvalContext {
        dialect,
        row_count: len,
        arg_errors: &arg_errs,
        intervals: &intervals,
    };
    super::stdlib::dispatch_builtin(builtin, &eval_cols, &ctx, &mut policy)
}

fn eval_utf8_add<'src>(
    l: &ColumnVector<'src>,
    r: &ColumnVector<'src>,
    len: usize,
    dialect: EvalDialect,
    mut val_bm: Option<ValidityBitmap>,
    mut abs_bm: Option<Box<ValidityBitmap>>,
    policy: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'src>, EngineError> {
    let (mut views, mut owned, mut buffers, mut scratch) = (
        Vec::with_capacity(len),
        Vec::new(),
        BufferBackingList::Empty,
        Vec::new(),
    );
    if dialect == EvalDialect::Jq2vl {
        abs_bm = None;
    }
    for i in 0..len {
        if policy.is_error(i) {
            views.push(StringView::EMPTY);
            continue;
        }
        let (lk, rk) = (col_row_kind(l, i), col_row_kind(r, i));
        let bytes_opt: Option<&[u8]> = match (lk, rk) {
            (RowKind::Valid, RowKind::Valid) => {
                if let (Some((lb, false)), Some((rb, false))) =
                    (row_str_or_bin(l, i), row_str_or_bin(r, i))
                {
                    scratch.clear();
                    scratch.extend_from_slice(lb);
                    scratch.extend_from_slice(rb);
                    Some(&scratch)
                } else {
                    policy.record(i, EvalErrorCode::TypeMismatch)?;
                    mark_null_at(&mut val_bm, len, i);
                    None
                }
            }
            (RowKind::Valid, _) if dialect == EvalDialect::Jq2vl => {
                if let Some(bm) = &mut val_bm {
                    bm.set_valid(i);
                }
                row_str_or_bin(l, i).map(|(b, _)| b)
            }
            (_, RowKind::Valid) if dialect == EvalDialect::Jq2vl => {
                if let Some(bm) = &mut val_bm {
                    bm.set_valid(i);
                }
                row_str_or_bin(r, i).map(|(b, _)| b)
            }
            _ => None,
        };
        if let Some(b) = bytes_opt {
            views.push(append_arena_view(b, &mut owned, &mut buffers, None)?);
        } else {
            views.push(StringView::EMPTY);
        }
    }
    flush_arena_chunk(&mut owned, &mut buffers, None)?;
    Ok(ColumnVector::with_validity_and_absent(
        LogicalType::Utf8,
        ColumnData::StringView {
            views,
            buffers: buffers.into_owned(),
        },
        val_bm,
        abs_bm,
    ))
}

#[allow(clippy::too_many_arguments)]
fn eval_variant_arith<'src>(
    op: BinaryOp,
    l: &ColumnVector<'src>,
    r: &ColumnVector<'src>,
    len: usize,
    dialect: EvalDialect,
    mut val_bm: Option<ValidityBitmap>,
    mut abs_bm: Option<Box<ValidityBitmap>>,
    policy: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'src>, EngineError> {
    let (mut out_vc, mut owned, mut buffers, mut raw) = (
        VariantColumn::with_capacity(len),
        Vec::new(),
        BufferBackingList::Empty,
        Vec::with_capacity(32),
    );
    if dialect == EvalDialect::Jq2vl && op == BinaryOp::Add {
        abs_bm = None;
    }
    let to_f64 = |n: VariantNum| match n {
        VariantNum::Int(x) => x as f64,
        VariantNum::Float(x) => x,
    };
    for i in 0..len {
        let mut emitted = false;
        if !policy.is_error(i) {
            let (lk, rk) = (col_row_kind(l, i), col_row_kind(r, i));
            if lk != RowKind::Valid || rk != RowKind::Valid {
                if dialect == EvalDialect::Jq2vl
                    && op == BinaryOp::Add
                    && (lk == RowKind::Valid || rk == RowKind::Valid)
                {
                    let side = if lk == RowKind::Valid { l } else { r };
                    if let Some(bm) = &mut val_bm {
                        bm.set_valid(i);
                    }
                    let (meta, bytes): (&[u8], &[u8]) = if let ColumnData::Variant(vc) = &side.data
                    {
                        (vc.meta_for_row(i), vc.raw_value(i))
                    } else {
                        raw.clear();
                        variant_enc::encode_scalar(&mut raw, &side.slice_row_typed_scalar(i));
                        (&VARIANT_EMPTY_METADATA, &raw)
                    };
                    out_vc.metadata.push_row_meta(i, meta);
                    out_vc
                        .values
                        .push(append_arena_view(bytes, &mut owned, &mut buffers, None)?);
                    emitted = true;
                }
            } else {
                let (va, vb) = (col_row_as_variant_ref(l, i), col_row_as_variant_ref(r, i));
                raw.clear();
                let ok = match (decode_variant_num(va), decode_variant_num(vb)) {
                    (Some(VariantNum::Int(a)), Some(VariantNum::Int(b))) => {
                        let res = match op {
                            BinaryOp::Add => a.checked_add(b).ok_or(EvalErrorCode::Overflow),
                            BinaryOp::Sub => a.checked_sub(b).ok_or(EvalErrorCode::Overflow),
                            BinaryOp::Mul => a.checked_mul(b).ok_or(EvalErrorCode::Overflow),
                            BinaryOp::Div | BinaryOp::Mod if b == 0 => {
                                if dialect.config().num_mode != NumMode::SqSafeDiv {
                                    Err(EvalErrorCode::DivisionByZero)
                                } else {
                                    Ok(i64::MIN) // sentinel skipped below
                                }
                            }
                            BinaryOp::Div => a.checked_div(b).ok_or(EvalErrorCode::Overflow),
                            BinaryOp::Mod => a.checked_rem(b).ok_or(EvalErrorCode::Overflow),
                            _ => Err(EvalErrorCode::TypeMismatch),
                        };
                        if matches!(op, BinaryOp::Div | BinaryOp::Mod)
                            && b == 0
                            && dialect.config().num_mode == NumMode::SqSafeDiv
                        {
                            false
                        } else {
                            match res {
                                Ok(v) => {
                                    variant_enc::encode_i64(&mut raw, v);
                                    true
                                }
                                Err(code) => {
                                    policy.record(i, code)?;
                                    false
                                }
                            }
                        }
                    }
                    (Some(na), Some(nb)) => {
                        let (a, b) = (to_f64(na), to_f64(nb));
                        if matches!(op, BinaryOp::Div | BinaryOp::Mod)
                            && b == 0.0
                            && dialect != EvalDialect::Sql3vl
                        {
                            if dialect == EvalDialect::Jq2vl {
                                policy.record(i, EvalErrorCode::DivisionByZero)?;
                            }
                            false
                        } else {
                            let res = match op {
                                BinaryOp::Add => a + b,
                                BinaryOp::Sub => a - b,
                                BinaryOp::Mul => a * b,
                                BinaryOp::Div => a / b,
                                _ => a % b,
                            };
                            variant_enc::encode_f64(&mut raw, res);
                            true
                        }
                    }
                    _ if op == BinaryOp::Add => {
                        if let (VariantRef::Str(sa), VariantRef::Str(sb)) = (va, vb) {
                            let mut cat = Vec::with_capacity(sa.len() + sb.len());
                            cat.extend_from_slice(sa);
                            cat.extend_from_slice(sb);
                            variant_enc::encode_str(&mut raw, &cat);
                            true
                        } else {
                            policy.record(i, EvalErrorCode::TypeMismatch)?;
                            false
                        }
                    }
                    _ => {
                        policy.record(i, EvalErrorCode::TypeMismatch)?;
                        false
                    }
                };
                if ok {
                    out_vc.metadata.push_row_meta(i, &VARIANT_EMPTY_METADATA);
                    out_vc
                        .values
                        .push(append_arena_view(&raw, &mut owned, &mut buffers, None)?);
                    emitted = true;
                } else {
                    mark_null_at(&mut val_bm, len, i);
                }
            }
        }
        if !emitted {
            out_vc.metadata.push_row_meta(i, &VARIANT_EMPTY_METADATA);
            out_vc.values.push(VariantColumn::null_view());
        }
    }
    flush_arena_chunk(&mut owned, &mut buffers, None)?;
    out_vc.buffers = buffers.into_owned();
    Ok(ColumnVector::with_validity_and_absent(
        LogicalType::Variant,
        ColumnData::Variant(Box::new(out_vc)),
        val_bm,
        abs_bm,
    ))
}

fn apply_outer_nulls_and_errs(
    out: &mut ColumnVector<'_>,
    outer_nulls: &[ValidityBitmap],
    base_err: &ErrorMask,
    len: usize,
    dialect: EvalDialect,
) {
    if outer_nulls.is_empty() && !base_err.any_error() {
        return;
    }
    let mut val_bm = out.validity().cloned();
    let mut abs_bm = out.absent().cloned().map(Box::new);
    for bm in outer_nulls {
        for i in 0..len {
            if !bm.is_valid(i) {
                mark_null_at(&mut val_bm, len, i);
                if dialect == EvalDialect::Sq && !base_err.is_error(i) {
                    mark_absent_at(&mut abs_bm, len, i);
                }
            }
        }
    }
    for &(r, _) in base_err.entries() {
        let i = r as usize;
        mark_null_at(&mut val_bm, len, i);
        if let Some(ab) = abs_bm.as_mut() {
            ab.set_null(i);
        }
    }
    out.set_validity_and_absent(val_bm, abs_bm);
}

fn eval_variant_raw_path<'a>(meta: &'a [u8], raw: &'a [u8], names: &[&str]) -> Option<&'a [u8]> {
    let mut cur = Some(raw);
    for &name in names {
        cur = cur.and_then(|bytes| match VariantRef::decode(meta, bytes) {
            Some(VariantRef::Object(o)) => o.get_raw_by_key(name.as_bytes()),
            _ => None,
        });
    }
    cur.filter(|r| !r.is_empty())
}

fn eval_scalar_path(val: &ScalarValue, names: &[&str], missing: &ScalarValue) -> ScalarValue {
    let mut cur = val;
    for (step, &name) in names.iter().enumerate() {
        match cur {
            ScalarValue::Struct(fields) => {
                let Some((_, next)) = fields.iter().find(|(k, _)| k.as_ref() == name) else {
                    return missing.clone();
                };
                cur = next;
            }
            ScalarValue::Variant(framed) => {
                let Some((meta, raw)) = decode_variant_framed(framed) else {
                    return missing.clone();
                };
                let Some(found) = eval_variant_raw_path(meta, raw, &names[step..]) else {
                    return missing.clone();
                };
                let mut out = Vec::with_capacity(4 + meta.len() + found.len());
                out.extend_from_slice(&(meta.len() as u32).to_le_bytes());
                out.extend_from_slice(meta);
                out.extend_from_slice(found);
                return ScalarValue::Variant(out);
            }
            _ => return missing.clone(),
        }
    }
    cur.clone()
}

fn eval_path_get<'src>(
    base: &ColumnVector<'src>,
    base_err: &ErrorMask,
    arena: &ExprArena,
    path: &[crate::ir::SymId],
    len: usize,
    dialect: EvalDialect,
    mut policy: ErrorPolicy<'_>,
) -> Result<ColumnVector<'src>, EngineError> {
    for &(r, code) in base_err.entries() {
        policy.record(r as usize, code)?;
    }
    let names = path
        .iter()
        .map(|&s| {
            arena
                .sym(s)
                .ok_or(EngineError::InvalidPlan("SymId out of bounds"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    eval_path_get_names(base, base_err, &names, len, dialect, policy)
}

fn eval_path_get_names<'src>(
    base: &ColumnVector<'src>,
    base_err: &ErrorMask,
    names: &[&str],
    len: usize,
    dialect: EvalDialect,
    mut policy: ErrorPolicy<'_>,
) -> Result<ColumnVector<'src>, EngineError> {
    let missing = if dialect == EvalDialect::Sq {
        ScalarValue::Absent
    } else {
        ScalarValue::Null
    };
    if names.is_empty() {
        let mut out = base.clone();
        apply_outer_nulls_and_errs(&mut out, &[], base_err, len, dialect);
        return Ok(out);
    }
    if let ColumnData::Dictionary { keys, values } = &base.data
        && matches!(
            values.data,
            ColumnData::Struct { .. } | ColumnData::Variant(_)
        )
    {
        let sub = eval_path_get_names(
            values,
            &ErrorMask::new(values.len()),
            names,
            values.len(),
            dialect,
            ErrorPolicy::FailFast,
        )?;
        let out_ty = LogicalType::Dict {
            key_bits: match keys {
                crate::model::columnar::DictKeys::U16(_) => 16,
                crate::model::columnar::DictKeys::U32(_) => 32,
            },
            value_type: Box::new(sub.logical_type.clone()),
        };
        let mut out = ColumnVector::new(
            out_ty,
            ColumnData::Dictionary {
                keys: keys.clone(),
                values: Arc::new(sub),
            },
        );
        let outer: Vec<ValidityBitmap> = base.validity().cloned().into_iter().collect();
        apply_outer_nulls_and_errs(&mut out, &outer, base_err, len, dialect);
        return Ok(out);
    }
    let flat = materialize_flat_if_needed(base, len);
    if let ColumnData::Constant { value, .. } = &flat.data {
        if value.is_null_or_absent() || matches!(flat.logical_type, LogicalType::Null) {
            let mut out = const_col_for_scalar(missing, len);
            apply_outer_nulls_and_errs(&mut out, &[], base_err, len, dialect);
            return Ok(out);
        }
        if matches!(value, ScalarValue::Struct(_) | ScalarValue::Variant(_)) {
            let resolved = eval_scalar_path(value, names, &missing);
            let mut out = const_col_for_scalar(resolved, len);
            let outer: Vec<ValidityBitmap> = flat.validity().cloned().into_iter().collect();
            apply_outer_nulls_and_errs(&mut out, &outer, base_err, len, dialect);
            return Ok(out);
        }
    }
    if matches!(flat.data, ColumnData::Struct { .. }) {
        let (mut cur, mut outer_nulls) = (&flat, Vec::new());
        let mut tail_step: Option<usize> = None;
        for (step, &name) in names.iter().enumerate() {
            if let Some(bm) = cur.validity() {
                outer_nulls.push(bm.clone());
            }
            match &cur.data {
                ColumnData::Struct { fields, .. } => {
                    let Some((_, next)) = fields.iter().find(|(k, _)| k.as_ref() == name) else {
                        let mut out = const_col_for_scalar(missing, len);
                        apply_outer_nulls_and_errs(&mut out, &[], base_err, len, dialect);
                        return Ok(out);
                    };
                    cur = next;
                }
                ColumnData::Variant(_)
                | ColumnData::Dictionary { .. }
                | ColumnData::Constant {
                    value: ScalarValue::Variant(_) | ScalarValue::Struct(_),
                    ..
                } => {
                    tail_step = Some(step);
                    break;
                }
                _ => {
                    let mut out = const_col_for_scalar(missing, len);
                    apply_outer_nulls_and_errs(&mut out, &[], base_err, len, dialect);
                    return Ok(out);
                }
            }
        }
        let mut out = if let Some(step) = tail_step {
            eval_path_get_names(
                cur,
                &ErrorMask::new(len),
                &names[step..],
                len,
                dialect,
                policy,
            )?
        } else {
            cur.clone()
        };
        apply_outer_nulls_and_errs(&mut out, &outer_nulls, base_err, len, dialect);
        return Ok(out);
    }
    if let ColumnData::Variant(vc) = &flat.data {
        let (mut out_vc, mut owned, mut buffers, mut val_bm, mut abs_bm) = (
            VariantColumn::with_capacity(len),
            Vec::new(),
            BufferBackingList::Empty,
            None,
            None,
        );
        for i in 0..len {
            let mut found = None;
            if !base_err.is_error(i) && col_row_kind(&flat, i) == RowKind::Valid {
                let meta = vc.meta_for_row(i);
                if let Some(raw) = eval_variant_raw_path(meta, vc.raw_value(i), names) {
                    found = Some((meta, raw));
                }
            }
            if let Some((meta, raw)) = found {
                out_vc.metadata.push_row_meta(i, meta);
                out_vc
                    .values
                    .push(append_arena_view(raw, &mut owned, &mut buffers, None)?);
            } else {
                out_vc.metadata.push_row_meta(i, &VARIANT_EMPTY_METADATA);
                out_vc.values.push(VariantColumn::null_view());
                mark_null_at(&mut val_bm, len, i);
                if dialect == EvalDialect::Sq && !base_err.is_error(i) {
                    mark_absent_at(&mut abs_bm, len, i);
                }
            }
        }
        flush_arena_chunk(&mut owned, &mut buffers, None)?;
        out_vc.buffers = buffers.into_owned();
        return Ok(ColumnVector::with_validity_and_absent(
            LogicalType::Variant,
            ColumnData::Variant(Box::new(out_vc)),
            val_bm,
            abs_bm,
        ));
    }
    if matches!(flat.logical_type, LogicalType::Null) {
        let mut out = const_col_for_scalar(missing, len);
        apply_outer_nulls_and_errs(&mut out, &[], base_err, len, dialect);
        return Ok(out);
    }
    policy.record_all(len, EvalErrorCode::TypeMismatch)?;
    Ok(null_const_col(len))
}

#[allow(clippy::too_many_arguments)]
fn eval_non_valid_cmp_row(
    slot: &mut u8,
    val_bm: &mut Option<ValidityBitmap>,
    len: usize,
    i: usize,
    ls: RowKind,
    rs: RowKind,
    cmp: CmpOp,
    dialect: EvalDialect,
    policy: &mut ErrorPolicy<'_>,
) -> Result<(), EngineError> {
    match dialect {
        EvalDialect::Sql3vl => mark_null_at(val_bm, len, i),
        EvalDialect::Jq2vl => {
            *slot = u8::from(eval_ord(
                (ls != RowKind::Valid)
                    .cmp(&(rs != RowKind::Valid))
                    .reverse(),
                cmp,
            ));
        }
        EvalDialect::Sq => match cmp {
            CmpOp::Eq | CmpOp::Ne => *slot = u8::from((ls == rs) == (cmp == CmpOp::Eq)),
            _ => {
                *slot = 0;
                if ls == RowKind::Absent || rs == RowKind::Absent {
                    policy.record(i, EvalErrorCode::AbsentInStrictOp)?;
                    mark_null_at(val_bm, len, i);
                }
            }
        },
    }
    Ok(())
}

fn col_row_as_variant_ref<'a>(col: &'a ColumnVector<'_>, row: usize) -> VariantRef<'a> {
    match &col.data {
        ColumnData::FlatBool(v) => VariantRef::Bool(v[row] != 0),
        ColumnData::FlatI32(v) => match col.logical_type {
            LogicalType::Date32 => VariantRef::Date32(v[row]),
            LogicalType::Decimal { scale, .. } => VariantRef::Decimal4 {
                value: v[row],
                scale,
            },
            _ => VariantRef::Int32(v[row]),
        },
        ColumnData::FlatI64(v) => match col.logical_type {
            LogicalType::Timestamp64 { unit, tz_id } => VariantRef::Timestamp64 {
                ticks: v[row],
                tz_id,
                unit,
            },
            LogicalType::Decimal { scale, .. } => VariantRef::Decimal8 {
                value: v[row],
                scale,
            },
            _ => VariantRef::Int64(v[row]),
        },
        ColumnData::FlatU64(v) => VariantRef::Decimal16 {
            value: i128::from(v[row]),
            scale: 0,
        },
        ColumnData::FlatI128(v) => VariantRef::Decimal16 {
            value: v[row],
            scale: match col.logical_type {
                LogicalType::Decimal { scale, .. } => scale,
                _ => 0,
            },
        },
        ColumnData::FlatF64(v) => VariantRef::Float64(v[row]),
        ColumnData::StringView { views, buffers } => {
            let bytes = views[row].as_bytes(buffers);
            if matches!(col.logical_type, LogicalType::Binary) {
                VariantRef::Binary(bytes)
            } else {
                VariantRef::Str(bytes)
            }
        }
        ColumnData::Dictionary { keys, values } => col_row_as_variant_ref(values, keys.get(row)),
        ColumnData::Constant { value, .. } => match value {
            ScalarValue::Null | ScalarValue::Absent => VariantRef::Null,
            ScalarValue::Bool(b) => VariantRef::Bool(*b),
            ScalarValue::Int32(v) => VariantRef::Int32(*v),
            ScalarValue::Int64(v) => VariantRef::Int64(*v),
            ScalarValue::UInt64(v) => VariantRef::Decimal16 {
                value: i128::from(*v),
                scale: 0,
            },
            ScalarValue::Int128(v) => VariantRef::Decimal16 {
                value: *v,
                scale: 0,
            },
            ScalarValue::Decimal128 { value, scale, .. } => VariantRef::Decimal16 {
                value: *value,
                scale: *scale,
            },
            ScalarValue::Date32(d) => VariantRef::Date32(*d),
            ScalarValue::Timestamp64 { ticks, tz_id, unit } => VariantRef::Timestamp64 {
                ticks: *ticks,
                tz_id: *tz_id,
                unit: *unit,
            },
            ScalarValue::Float64(f) => VariantRef::Float64(*f),
            ScalarValue::Utf8(s) => VariantRef::Str(s.as_bytes()),
            ScalarValue::Binary(b) => VariantRef::Binary(b.as_slice()),
            ScalarValue::Variant(framed) => decode_variant_framed(framed)
                .and_then(|(meta, raw)| VariantRef::decode(meta, raw))
                .unwrap_or(VariantRef::Null),
            ScalarValue::Struct(_) | ScalarValue::List(_) => VariantRef::Null,
        },
        ColumnData::Variant(vc) => vc.value_ref(row).unwrap_or(VariantRef::Null),
        ColumnData::Struct { .. } | ColumnData::List { .. } => VariantRef::Null,
    }
}

fn eval_variant_ref_pair(
    va: &VariantRef<'_>,
    vb: &VariantRef<'_>,
    cmp: CmpOp,
    dialect: EvalDialect,
) -> Result<bool, EvalErrorCode> {
    if dialect == EvalDialect::Jq2vl {
        return Ok(if matches!(cmp, CmpOp::Eq | CmpOp::Ne) {
            va.eq_jq(vb) == (cmp == CmpOp::Eq)
        } else {
            eval_ord(va.cmp_jq_total(vb), cmp)
        });
    }
    match va.cmp_strict(vb) {
        Ok(Some(ord)) => Ok(eval_ord(ord, cmp)),
        Ok(None) => Ok(cmp == CmpOp::Ne),
        Err(()) => {
            let same_container = matches!(
                (va, vb),
                (VariantRef::Array(_), VariantRef::Array(_))
                    | (VariantRef::Object(_), VariantRef::Object(_))
            );
            if matches!(cmp, CmpOp::Eq | CmpOp::Ne)
                && (dialect == EvalDialect::Sq || same_container)
            {
                Ok((same_container && va.eq_jq(vb)) == (cmp == CmpOp::Eq))
            } else {
                Err(EvalErrorCode::TypeMismatch)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_variant_cmp_vectors<'src>(
    cmp: CmpOp,
    l: &ColumnVector<'src>,
    l_err: &ErrorMask,
    r: &ColumnVector<'src>,
    r_err: &ErrorMask,
    len: usize,
    dialect: EvalDialect,
    mut policy: ErrorPolicy<'_>,
) -> Result<ColumnVector<'src>, EngineError> {
    let mut out = vec![0u8; len];
    let mut val_bm: Option<ValidityBitmap> = None;

    for (i, slot) in out.iter_mut().enumerate() {
        if let Some(code) = l_err.code_at(i).or_else(|| r_err.code_at(i)) {
            policy.record(i, code)?;
            mark_null_at(&mut val_bm, len, i);
            continue;
        }
        let (ls, rs) = (col_row_kind(l, i), col_row_kind(r, i));
        if ls != RowKind::Valid || rs != RowKind::Valid {
            eval_non_valid_cmp_row(slot, &mut val_bm, len, i, ls, rs, cmp, dialect, &mut policy)?;
            continue;
        }
        match eval_variant_ref_pair(
            &col_row_as_variant_ref(l, i),
            &col_row_as_variant_ref(r, i),
            cmp,
            dialect,
        ) {
            Ok(b) => *slot = u8::from(b),
            Err(code) => {
                policy.record(i, code)?;
                mark_null_at(&mut val_bm, len, i);
            }
        }
    }

    Ok(ColumnVector::with_validity(
        LogicalType::Bool,
        ColumnData::FlatBool(out),
        val_bm,
    ))
}

fn is_numeric_logical_type(ty: &LogicalType) -> bool {
    matches!(
        base_logical_type(ty),
        LogicalType::Int32
            | LogicalType::Int64
            | LogicalType::UInt64
            | LogicalType::Float64
            | LogicalType::Decimal { .. }
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_cmp_vectors<'src>(
    cmp: CmpOp,
    l: &ColumnVector<'src>,
    l_err: &ErrorMask,
    r: &ColumnVector<'src>,
    r_err: &ErrorMask,
    len: usize,
    dialect: EvalDialect,
    mut policy: ErrorPolicy<'_>,
) -> Result<ColumnVector<'src>, EngineError> {
    let is_var = |c: &ColumnVector<'_>| {
        matches!(
            c.data,
            ColumnData::Variant(_)
                | ColumnData::Constant {
                    value: ScalarValue::Variant(_),
                    ..
                }
        )
    };
    if is_var(l) || is_var(r) {
        return eval_variant_cmp_vectors(cmp, l, l_err, r, r_err, len, dialect, policy);
    }

    let mut out = vec![0u8; len];
    let mut val_bm = if dialect == EvalDialect::Sql3vl {
        combine_binary_validity(l, l_err, r, r_err, len, dialect, &mut policy)?.0
    } else {
        None
    };

    macro_rules! fill_cmp {
        (|$i:ident| $expr:expr) => {
            for $i in 0..len {
                out[$i] = u8::from($expr);
            }
        };
    }
    macro_rules! cmp_int_vecs {
        ($ty:ty) => {{
            let (a, b) = (to_num_vec!(l, len, $ty, 0), to_num_vec!(r, len, $ty, 0));
            fill_cmp!(|i| eval_ord(a[i].cmp(&b[i]), cmp));
        }};
    }

    let (lt, rt) = (
        base_logical_type(&l.logical_type),
        base_logical_type(&r.logical_type),
    );
    if let (Some(lk), Some(rk)) = (num_kind(l), num_kind(r)) {
        match (lk, rk) {
            (NumKind::I64, NumKind::F64) | (NumKind::F64, NumKind::I64) => {
                let flip = lk == NumKind::F64;
                let (iv, fv) = if flip {
                    (to_num_vec!(r, len, i64, 0), to_num_vec!(l, len, f64, 0.0))
                } else {
                    (to_num_vec!(l, len, i64, 0), to_num_vec!(r, len, f64, 0.0))
                };
                fill_cmp!(|i| match cmp_i64_f64(iv[i], fv[i]) {
                    Some(o) => eval_ord(if flip { o.reverse() } else { o }, cmp),
                    None if dialect == EvalDialect::Jq2vl => match cmp {
                        CmpOp::Eq => false,
                        CmpOp::Ne => true,
                        _ => eval_ord(
                            if flip {
                                Ordering::Less
                            } else {
                                Ordering::Greater
                            },
                            cmp
                        ),
                    },
                    None => cmp == CmpOp::Ne,
                });
            }
            (NumKind::U64, NumKind::F64) | (NumKind::F64, NumKind::U64) => {
                let flip = lk == NumKind::F64;
                let (uv, fv) = if flip {
                    (to_num_vec!(r, len, u64, 0), to_num_vec!(l, len, f64, 0.0))
                } else {
                    (to_num_vec!(l, len, u64, 0), to_num_vec!(r, len, f64, 0.0))
                };
                fill_cmp!(|i| match cmp_u64_f64(uv[i], fv[i]) {
                    Some(o) => eval_ord(if flip { o.reverse() } else { o }, cmp),
                    None if dialect == EvalDialect::Jq2vl => match cmp {
                        CmpOp::Eq => false,
                        CmpOp::Ne => true,
                        _ => eval_ord(
                            if flip {
                                Ordering::Less
                            } else {
                                Ordering::Greater
                            },
                            cmp
                        ),
                    },
                    None => cmp == CmpOp::Ne,
                });
            }
            (NumKind::I128, NumKind::F64) | (NumKind::F64, NumKind::I128) => {
                let flip = lk == NumKind::F64;
                let dec_col = if flip { r } else { l };
                let scale = match base_logical_type(&dec_col.logical_type) {
                    LogicalType::Decimal { scale, .. } => *scale,
                    _ => 0,
                };
                let (iv, fv) = if flip {
                    (to_num_vec!(r, len, i128, 0), to_num_vec!(l, len, f64, 0.0))
                } else {
                    (to_num_vec!(l, len, i128, 0), to_num_vec!(r, len, f64, 0.0))
                };
                fill_cmp!(|i| match cmp_decimal_vs_f64(iv[i], scale, fv[i]) {
                    Some(o) => eval_ord(if flip { o.reverse() } else { o }, cmp),
                    None if dialect == EvalDialect::Jq2vl => match cmp {
                        CmpOp::Eq => false,
                        CmpOp::Ne => true,
                        _ => eval_ord(
                            if flip {
                                Ordering::Less
                            } else {
                                Ordering::Greater
                            },
                            cmp
                        ),
                    },
                    None => cmp == CmpOp::Ne,
                });
            }
            _ => match promote_num(lk, rk) {
                NumKind::F64 => {
                    let (a, b) = (to_num_vec!(l, len, f64, 0.0), to_num_vec!(r, len, f64, 0.0));
                    fill_cmp!(|i| eval_f64_cmp_dialect(a[i], b[i], cmp, dialect));
                }
                NumKind::I64 => cmp_int_vecs!(i64),
                NumKind::U64 => cmp_int_vecs!(u64),
                NumKind::I32 => cmp_int_vecs!(i32),
                NumKind::I128 => cmp_int_vecs!(i128),
            },
        }
    } else if is_numeric_logical_type(lt) && is_numeric_logical_type(rt) {
        return eval_variant_cmp_vectors(cmp, l, l_err, r, r_err, len, dialect, policy);
    } else if matches!((lt, rt), (LogicalType::Date32, LogicalType::Date32)) {
        cmp_int_vecs!(i32);
    } else if let (
        LogicalType::Timestamp64 { unit: ua, .. },
        LogicalType::Timestamp64 { unit: ub, .. },
    ) = (lt, rt)
    {
        let (a, b) = (to_num_vec!(l, len, i64, 0), to_num_vec!(r, len, i64, 0));
        if ua == ub {
            fill_cmp!(|i| eval_ord(a[i].cmp(&b[i]), cmp));
        } else {
            fill_cmp!(|i| eval_ord(
                timestamp_to_nanos(a[i], *ua).cmp(&timestamp_to_nanos(b[i], *ub)),
                cmp
            ));
        }
    } else {
        macro_rules! cmp_bytes {
            ($a:expr, $b:expr, $flip:expr) => {
                match cmp {
                    CmpOp::Eq => $a == $b,
                    CmpOp::Ne => $a != $b,
                    _ => {
                        let ord = $a.cmp($b);
                        eval_ord(if $flip { ord.reverse() } else { ord }, cmp)
                    }
                }
            };
        }
        match (&l.data, &r.data) {
            (ColumnData::FlatBool(a), ColumnData::FlatBool(b)) => {
                fill_cmp!(|i| eval_ord((a[i] != 0).cmp(&(b[i] != 0)), cmp));
            }
            (
                ColumnData::StringView {
                    views: a,
                    buffers: ba,
                },
                ColumnData::StringView {
                    views: b,
                    buffers: bb,
                },
            ) if lt == rt => {
                fill_cmp!(|i| match cmp {
                    CmpOp::Eq => a[i].eq_with_buffers(&b[i], ba, bb),
                    CmpOp::Ne => !a[i].eq_with_buffers(&b[i], ba, bb),
                    _ => eval_ord(a[i].cmp_with_buffers(&b[i], ba, bb), cmp),
                });
            }
            (ColumnData::StringView { views, buffers }, ColumnData::Constant { value, .. })
            | (ColumnData::Constant { value, .. }, ColumnData::StringView { views, buffers })
                if lt == rt
                    && let Some(rhs) = scalar_bytes(value) =>
            {
                let flipped = matches!(l.data, ColumnData::Constant { .. });
                fill_cmp!(|i| match cmp {
                    CmpOp::Eq => views[i].eq_bytes(rhs, buffers),
                    CmpOp::Ne => !views[i].eq_bytes(rhs, buffers),
                    _ => cmp_bytes!(views[i].as_bytes(buffers), rhs, flipped),
                });
            }
            (ColumnData::Constant { value: va, .. }, ColumnData::Constant { value: vb, .. })
                if lt == rt
                    && let (Some(ba), Some(bb)) = (scalar_bytes(va), scalar_bytes(vb)) =>
            {
                out.fill(u8::from(cmp_bytes!(ba, bb, false)));
            }
            _ => match dialect {
                EvalDialect::Jq2vl => {
                    let key = SortKey::asc(0);
                    for (i, slot) in out.iter_mut().enumerate() {
                        if let Some(code) = l_err.code_at(i).or_else(|| r_err.code_at(i)) {
                            policy.record(i, code)?;
                            mark_null_at(&mut val_bm, len, i);
                            continue;
                        }
                        let (la, rb) = (l.slice_row_typed_scalar(i), r.slice_row_typed_scalar(i));
                        *slot = u8::from(eval_ord(
                            cmp_scalars(&la, &rb, &key, CmpMode::JqTotalOrder),
                            cmp,
                        ));
                    }
                    return Ok(ColumnVector::with_validity(
                        LogicalType::Bool,
                        ColumnData::FlatBool(out),
                        val_bm,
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
                    policy.record_all(len, EvalErrorCode::TypeMismatch)?;
                    return Ok(ColumnVector::with_validity(
                        LogicalType::Bool,
                        ColumnData::FlatBool(out),
                        (len > 0).then(|| ValidityBitmap::all_null(len)),
                    ));
                }
            },
        }
    }

    if dialect != EvalDialect::Sql3vl {
        for (i, slot) in out.iter_mut().enumerate() {
            if let Some(code) = l_err.code_at(i).or_else(|| r_err.code_at(i)) {
                policy.record(i, code)?;
                *slot = 0;
                mark_null_at(&mut val_bm, len, i);
                continue;
            }
            let (ls, rs) = (col_row_kind(l, i), col_row_kind(r, i));
            if ls != RowKind::Valid || rs != RowKind::Valid {
                eval_non_valid_cmp_row(
                    slot,
                    &mut val_bm,
                    len,
                    i,
                    ls,
                    rs,
                    cmp,
                    dialect,
                    &mut policy,
                )?;
            }
        }
    }
    Ok(ColumnVector::with_validity(
        LogicalType::Bool,
        ColumnData::FlatBool(out),
        val_bm,
    ))
}

fn parse_decimal_str(raw: &str, target_scale: i8) -> Option<i128> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
        (true, r)
    } else if let Some(r) = s.strip_prefix('+') {
        (false, r)
    } else {
        (false, s)
    };
    let (int_part, frac_part) = match rest.find('.') {
        Some(dot) => (&rest[..dot], &rest[dot + 1..]),
        None => (rest, ""),
    };
    if int_part.is_empty() && frac_part.is_empty() {
        return None;
    }
    let mut digits: i128 = 0;
    for b in int_part.bytes() {
        if !b.is_ascii_digit() {
            return None;
        }
        digits = digits.checked_mul(10)?.checked_add(i128::from(b - b'0'))?;
    }
    let mut frac_len = 0i32;
    for b in frac_part.bytes() {
        if !b.is_ascii_digit() {
            return None;
        }
        digits = digits.checked_mul(10)?.checked_add(i128::from(b - b'0'))?;
        frac_len += 1;
    }
    let diff = i32::from(target_scale) - frac_len;
    let scaled = if diff >= 0 {
        digits.checked_mul(10i128.checked_pow(diff as u32)?)?
    } else {
        let div = 10i128.checked_pow((-diff) as u32)?;
        let q = digits / div;
        let rem = digits % div;
        if rem * 2 >= div { q + 1 } else { q }
    };
    Some(if neg { -scaled } else { scaled })
}

fn eval_cast<'src>(
    src: &ColumnVector<'src>,
    src_err: &ErrorMask,
    to: &LogicalType,
    len: usize,
    mut policy: ErrorPolicy<'_>,
) -> Result<ColumnVector<'src>, EngineError> {
    if &src.logical_type == to
        && !matches!(src.data, ColumnData::Dictionary { .. })
        && !src_err.any_error()
    {
        return Ok(src.clone());
    }
    let flat = materialize_flat_if_needed(src, len);
    let mut val_bm = flat.validity().cloned();
    let mut abs_bm = flat.absent().cloned().map(Box::new);
    for &(r, code) in src_err.entries() {
        policy.record(r as usize, code)?;
        mark_null_at(&mut val_bm, len, r as usize);
        if let Some(ab) = &mut abs_bm
            && (r as usize) < ab.len()
        {
            ab.set_null(r as usize);
        }
    }

    if let ColumnData::Constant { value, .. } = &flat.data
        && value.is_null_or_absent()
    {
        let data = match to {
            LogicalType::Int64 | LogicalType::Timestamp64 { .. } => {
                ColumnData::FlatI64(vec![0; len])
            }
            LogicalType::UInt64 => ColumnData::FlatU64(vec![0; len]),
            LogicalType::Int32 | LogicalType::Date32 => ColumnData::FlatI32(vec![0; len]),
            LogicalType::Float64 => ColumnData::FlatF64(vec![0.0; len]),
            LogicalType::Bool => ColumnData::FlatBool(vec![0; len]),
            LogicalType::Utf8 => ColumnData::StringView {
                views: vec![StringView::EMPTY; len],
                buffers: BufferBackingList::Empty,
            },
            LogicalType::Decimal { .. } => ColumnData::FlatI128(vec![0; len]),
            _ => {
                policy.record_all(len, EvalErrorCode::InvalidCast)?;
                return Ok(null_const_col(len));
            }
        };
        return Ok(ColumnVector::with_validity_and_absent(
            to.clone(),
            data,
            (len > 0).then(|| ValidityBitmap::all_null(len)),
            if value.is_absent() && len > 0 {
                Some(Box::new(ValidityBitmap::all_valid(len)))
            } else {
                abs_bm
            },
        ));
    }

    macro_rules! cast_checked_iter {
        ($v:expr, $zero:expr, $conv:expr) => {{
            let mut out = Vec::with_capacity(len);
            for (i, x) in $v.iter().enumerate() {
                if val_bm.as_ref().is_some_and(|bm| !bm.is_valid(i)) {
                    out.push($zero);
                } else if let Some(val) = ($conv)(*x) {
                    out.push(val);
                } else {
                    policy.record(i, EvalErrorCode::InvalidCast)?;
                    mark_null_at(&mut val_bm, len, i);
                    out.push($zero);
                }
            }
            out
        }};
    }

    macro_rules! finish_cast {
        ($var:ident, $out:expr) => {
            Ok(ColumnVector::with_validity_and_absent(
                to.clone(),
                ColumnData::$var($out),
                val_bm,
                abs_bm,
            ))
        };
    }

    macro_rules! cast_fail {
        ($target_ty:expr, $var:ident, $zero:expr) => {{
            policy.record_all(len, EvalErrorCode::InvalidCast)?;
            return Ok(ColumnVector::with_validity(
                $target_ty,
                ColumnData::$var(vec![$zero; len]),
                (len > 0).then(|| ValidityBitmap::all_null(len)),
            ));
        }};
    }

    macro_rules! cast_num_arm {
        ($ty:ty, $zero:expr, $var:ident, |$v32:ident| $e32:expr, |$v64:ident| $e64:expr, |$vu64:ident| $eu64:expr, |$v128:ident| $e128:expr, |$vf64:ident| $ef64:expr) => {{
            let out = match &flat.data {
                ColumnData::FlatI32($v32) => $e32,
                ColumnData::FlatI64($v64) => $e64,
                ColumnData::FlatU64($vu64) => $eu64,
                ColumnData::FlatI128($v128) => $e128,
                ColumnData::FlatF64($vf64) => $ef64,
                ColumnData::FlatBool(v) => v.iter().map(|&x| (x != 0) as u8 as $ty).collect(),
                ColumnData::StringView { views, buffers } => {
                    cast_checked_iter!(views, $zero, |sv: StringView| {
                        core::str::from_utf8(sv.as_bytes(buffers))
                            .ok()
                            .and_then(|s| s.trim().parse::<$ty>().ok())
                    })
                }
                ColumnData::Constant {
                    value: ScalarValue::Utf8(s),
                    ..
                } => match s.trim().parse::<$ty>() {
                    Ok(parsed) => vec![parsed; len],
                    Err(_) => {
                        policy.record_all(len, EvalErrorCode::InvalidCast)?;
                        val_bm = (len > 0).then(|| ValidityBitmap::all_null(len));
                        abs_bm = None;
                        vec![$zero; len]
                    }
                },
                _ => cast_fail!(to.clone(), $var, $zero),
            };
            finish_cast!($var, out)
        }};
    }

    match to {
        LogicalType::Int64 => cast_num_arm!(
            i64,
            0i64,
            FlatI64,
            |v| v.iter().map(|&x| i64::from(x)).collect(),
            |v| v.clone(),
            |v| cast_checked_iter!(v, 0i64, |x| i64::try_from(x).ok()),
            |v| cast_checked_iter!(v, 0i64, |x| i64::try_from(x).ok()),
            |v| cast_checked_iter!(v, 0i64, |f: f64| {
                (-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0)
                    .contains(&f)
                    .then_some(f as i64)
            })
        ),
        LogicalType::Timestamp64 { .. } => {
            let mut out = Vec::with_capacity(len);
            for i in 0..len {
                if val_bm.as_ref().is_some_and(|bm| !bm.is_valid(i)) {
                    out.push(0i64);
                    continue;
                }
                let parsed = match flat.slice_row_typed_scalar(i) {
                    ScalarValue::Timestamp64 { ticks, .. } | ScalarValue::Int64(ticks) => {
                        Some(ticks)
                    }
                    ScalarValue::Date32(d) => Some(i64::from(d) * 86_400_000_000),
                    ScalarValue::Utf8(s) => super::stdlib::parse_iso_timestamp_us(&s),
                    _ => None,
                };
                if let Some(v) = parsed {
                    out.push(v);
                } else {
                    policy.record(i, EvalErrorCode::InvalidCast)?;
                    mark_null_at(&mut val_bm, len, i);
                    out.push(0);
                }
            }
            finish_cast!(FlatI64, out)
        }
        LogicalType::Date32 => {
            let mut out = Vec::with_capacity(len);
            for i in 0..len {
                if val_bm.as_ref().is_some_and(|bm| !bm.is_valid(i)) {
                    out.push(0i32);
                    continue;
                }
                let parsed = match flat.slice_row_typed_scalar(i) {
                    ScalarValue::Date32(d) | ScalarValue::Int32(d) => Some(d),
                    ScalarValue::Timestamp64 { ticks, .. } => {
                        Some(ticks.div_euclid(86_400_000_000) as i32)
                    }
                    ScalarValue::Utf8(s) => super::stdlib::parse_iso_date32(&s),
                    _ => None,
                };
                if let Some(v) = parsed {
                    out.push(v);
                } else {
                    policy.record(i, EvalErrorCode::InvalidCast)?;
                    mark_null_at(&mut val_bm, len, i);
                    out.push(0);
                }
            }
            finish_cast!(FlatI32, out)
        }
        LogicalType::Decimal { precision, scale } => {
            let mut out = Vec::with_capacity(len);
            let scale_i8 = *scale;
            let mul = 10i128
                .checked_pow(scale_i8.unsigned_abs() as u32)
                .unwrap_or(1);
            for i in 0..len {
                if val_bm.as_ref().is_some_and(|bm| !bm.is_valid(i)) {
                    out.push(0i128);
                    continue;
                }
                let parsed = match flat.slice_row_typed_scalar(i) {
                    ScalarValue::Int32(x) => {
                        if scale_i8 >= 0 {
                            i128::from(x).checked_mul(mul)
                        } else {
                            Some(i128::from(x) / mul)
                        }
                    }
                    ScalarValue::Int64(x) => {
                        if scale_i8 >= 0 {
                            i128::from(x).checked_mul(mul)
                        } else {
                            Some(i128::from(x) / mul)
                        }
                    }
                    ScalarValue::UInt64(x) => {
                        if scale_i8 >= 0 {
                            i128::from(x).checked_mul(mul)
                        } else {
                            Some(i128::from(x) / mul)
                        }
                    }
                    ScalarValue::Float64(f) => f.is_finite().then(|| {
                        if scale_i8 >= 0 {
                            libm::round(f * (mul as f64)) as i128
                        } else {
                            libm::round(f / (mul as f64)) as i128
                        }
                    }),
                    ScalarValue::Decimal128 {
                        value, scale: s, ..
                    } => {
                        let diff = i32::from(scale_i8) - i32::from(s);
                        if diff == 0 {
                            Some(value)
                        } else if diff > 0 {
                            10i128
                                .checked_pow(diff as u32)
                                .and_then(|f| value.checked_mul(f))
                        } else {
                            10i128.checked_pow((-diff) as u32).map(|f| value / f)
                        }
                    }
                    ScalarValue::Utf8(s) => parse_decimal_str(&s, scale_i8),
                    _ => None,
                };
                if let Some(v) = parsed {
                    out.push(v);
                } else {
                    policy.record(i, EvalErrorCode::InvalidCast)?;
                    mark_null_at(&mut val_bm, len, i);
                    out.push(0);
                }
            }
            let _ = precision;
            finish_cast!(FlatI128, out)
        }
        LogicalType::UInt64 => cast_num_arm!(
            u64,
            0u64,
            FlatU64,
            |v| cast_checked_iter!(v, 0u64, |x| u64::try_from(x).ok()),
            |v| cast_checked_iter!(v, 0u64, |x| u64::try_from(x).ok()),
            |v| v.clone(),
            |v| cast_checked_iter!(v, 0u64, |x| u64::try_from(x).ok()),
            |v| cast_checked_iter!(v, 0u64, |f: f64| {
                (0.0..18_446_744_073_709_551_616.0)
                    .contains(&f)
                    .then_some(f as u64)
            })
        ),
        LogicalType::Int32 => cast_num_arm!(
            i32,
            0i32,
            FlatI32,
            |v| v.clone(),
            |v| cast_checked_iter!(v, 0i32, |x| i32::try_from(x).ok()),
            |v| cast_checked_iter!(v, 0i32, |x| i32::try_from(x).ok()),
            |v| cast_checked_iter!(v, 0i32, |x| i32::try_from(x).ok()),
            |v| cast_checked_iter!(v, 0i32, |f: f64| {
                (f64::from(i32::MIN)..=f64::from(i32::MAX))
                    .contains(&f)
                    .then_some(f as i32)
            })
        ),
        LogicalType::Float64 => cast_num_arm!(
            f64,
            0.0f64,
            FlatF64,
            |v| v.iter().map(|&x| f64::from(x)).collect(),
            |v| v.iter().map(|&x| x as f64).collect(),
            |v| v.iter().map(|&x| x as f64).collect(),
            |v| v.iter().map(|&x| x as f64).collect(),
            |v| v.clone()
        ),
        LogicalType::Bool => {
            let out = match &flat.data {
                ColumnData::FlatBool(v) => v.clone(),
                ColumnData::FlatI64(v) => v.iter().map(|&x| u8::from(x != 0)).collect(),
                ColumnData::FlatU64(v) => v.iter().map(|&x| u8::from(x != 0)).collect(),
                ColumnData::FlatI32(v) => v.iter().map(|&x| u8::from(x != 0)).collect(),
                ColumnData::FlatF64(v) => v.iter().map(|&x| u8::from(x != 0.0)).collect(),
                ColumnData::StringView { views, buffers } => {
                    cast_checked_iter!(views, 0u8, |sv: StringView| {
                        let s = core::str::from_utf8(sv.as_bytes(buffers)).ok()?.trim();
                        if s.eq_ignore_ascii_case("true") || s == "1" || s.eq_ignore_ascii_case("t")
                        {
                            Some(1u8)
                        } else if s.eq_ignore_ascii_case("false")
                            || s == "0"
                            || s.eq_ignore_ascii_case("f")
                        {
                            Some(0u8)
                        } else {
                            None
                        }
                    })
                }
                _ => cast_fail!(LogicalType::Bool, FlatBool, 0),
            };
            finish_cast!(FlatBool, out)
        }
        LogicalType::Utf8 => {
            if let ColumnData::StringView { views, buffers } = &flat.data {
                let mut out_views = views.clone();
                if let Some(bm) = &val_bm {
                    for (i, sv) in out_views.iter_mut().enumerate() {
                        if !bm.is_valid(i) {
                            *sv = StringView::EMPTY;
                        }
                    }
                }
                return Ok(ColumnVector::with_validity_and_absent(
                    to.clone(),
                    ColumnData::StringView {
                        views: out_views,
                        buffers: buffers.clone(),
                    },
                    val_bm,
                    abs_bm,
                ));
            }
            let mut views = Vec::with_capacity(len);
            let (mut owned, mut extra) = (Vec::new(), BufferBackingList::Empty);
            for i in 0..len {
                if val_bm.as_ref().is_some_and(|bm| !bm.is_valid(i)) {
                    views.push(StringView::EMPTY);
                    continue;
                }
                let s = match &flat.data {
                    ColumnData::FlatI32(v) => v[i].to_string(),
                    ColumnData::FlatI64(v) => v[i].to_string(),
                    ColumnData::FlatU64(v) => v[i].to_string(),
                    ColumnData::FlatI128(v) => v[i].to_string(),
                    ColumnData::FlatF64(v) => v[i].to_string(),
                    ColumnData::FlatBool(v) => (if v[i] != 0 { "true" } else { "false" }).into(),
                    ColumnData::Constant {
                        value: ScalarValue::Utf8(s),
                        ..
                    } => s.clone(),
                    _ => {
                        policy.record(i, EvalErrorCode::InvalidCast)?;
                        mark_null_at(&mut val_bm, len, i);
                        views.push(StringView::EMPTY);
                        continue;
                    }
                };
                views.push(append_arena_view(
                    s.as_bytes(),
                    &mut owned,
                    &mut extra,
                    None,
                )?);
            }
            flush_arena_chunk(&mut owned, &mut extra, None)?;
            Ok(ColumnVector::with_validity_and_absent(
                to.clone(),
                ColumnData::StringView {
                    views,
                    buffers: extra.into_owned(),
                },
                val_bm,
                abs_bm,
            ))
        }
        _ => {
            policy.record_all(len, EvalErrorCode::InvalidCast)?;
            Ok(null_const_col(len))
        }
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
        assert_eq!(batch.columns[0].slice_row_scalar(0), ScalarValue::Int64(9));
        assert_eq!(batch.columns[0].slice_row_scalar(1), ScalarValue::Int64(10));
    }

    #[test]
    fn filter_general_path_out_of_line_string_view_or_not_cast() {
        use crate::model::columnar::BufferBacking;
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
                ColumnVector::new(
                    LogicalType::Utf8,
                    ColumnData::StringView {
                        views: col0.clone(),
                        buffers: BufferBackingList::One(BufferBacking::from_vec(arena.clone())),
                    },
                ),
                ColumnVector::new(
                    LogicalType::Utf8,
                    ColumnData::StringView {
                        views: col1.clone(),
                        buffers: BufferBackingList::One(BufferBacking::from_vec(arena.clone())),
                    },
                ),
            ],
            sel: None,
            raw_len: 3,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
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
            b_cast.columns[0].slice_row_scalar(phys),
            ScalarValue::Utf8(alloc::string::String::from("long_string_beta__0002"))
        );
    }

    #[test]
    fn eval_binary_const_cmp_and_const_utf8_cast() {
        use crate::model::columnar::BufferBacking;
        let payload = b"binary_payload_longer_than_12_bytes";
        let batch = VectorBatch {
            columns: vec![ColumnVector::new(
                LogicalType::Binary,
                ColumnData::StringView {
                    views: vec![
                        StringView::new_outline(payload, 0, 0),
                        StringView::new_inline(b"short"),
                    ],
                    buffers: BufferBackingList::One(BufferBacking::from_vec(payload.to_vec())),
                },
            )],
            sel: None,
            raw_len: 2,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };

        let cmp_r = eval_expr(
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

        let cmp_l = eval_expr(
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
    }

    #[test]
    fn sq_is_null_excludes_absent_and_string_builtins_preserve_absent_error() {
        let mut valid = ValidityBitmap::all_valid(3);
        valid.set_null(1);
        valid.set_null(2);
        let mut absent = ValidityBitmap::all_null(3);
        absent.set_valid(2);
        let mut b = VectorBatch {
            columns: vec![ColumnVector::with_validity_and_absent(
                LogicalType::Utf8,
                ColumnData::StringView {
                    views: vec![
                        StringView::new_inline(b"AbC"),
                        StringView::EMPTY,
                        StringView::EMPTY,
                    ],
                    buffers: BufferBackingList::Empty,
                },
                Some(valid),
                Some(Box::new(absent)),
            )],
            sel: None,
            raw_len: 3,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        let mut b_flt = b.clone();
        let mut scratch = Vec::new();
        apply_filter(
            &mut b_flt,
            &Expr::unary(UnaryOp::IsNull, Expr::col(0)),
            EvalDialect::Sq,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(b_flt.sel.as_deref(), Some(&[1u32][..]));

        let mut arena = ExprArena::new();
        let c0 = arena.col(crate::ir::ColId(0));
        let lower_id = arena.call(BuiltinId::Lower, &[c0]);
        let len_id = arena.call(BuiltinId::StrLen, &[c0]);
        assert!(eval_expr_arena(&b, &arena, lower_id, EvalDialect::Sq).is_err());
        assert!(eval_expr_arena(&b, &arena, len_id, EvalDialect::Sq).is_err());

        let (low_col, low_err) =
            eval_expr_arena_capturing(&b, &arena, lower_id, EvalDialect::Sq).unwrap();
        assert_eq!(low_err.code_at(2), Some(EvalErrorCode::AbsentInStrictOp));
        assert!(low_col.is_absent(2));
        assert!(low_col.is_null(1) && !low_col.is_absent(1));
        assert_eq!(
            low_col.slice_row_scalar(0),
            ScalarValue::Utf8(alloc::string::String::from("abc"))
        );

        let jq_len = eval_expr_arena(&b, &arena, len_id, EvalDialect::Jq2vl).unwrap();
        assert_eq!(jq_len.slice_row_scalar(0), ScalarValue::Int64(3));
        assert!(jq_len.is_absent(2));
        b.raw_len = 3;
    }

    #[test]
    fn coalesce_short_circuits_resolved_rows_and_masks_errors() {
        let mut valid = ValidityBitmap::all_valid(2);
        valid.set_null(1);
        let batch = VectorBatch {
            columns: vec![
                ColumnVector::with_validity(
                    LogicalType::Int64,
                    ColumnData::FlatI64(vec![42, 0]),
                    Some(valid),
                ),
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![0, 2])),
            ],
            sel: None,
            raw_len: 2,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        let mut arena = ExprArena::new();
        let c0 = arena.col(crate::ir::ColId(0));
        let c1 = arena.col(crate::ir::ColId(1));
        let ten = arena.lower_expr(&Expr::lit(ScalarValue::Int64(10)));
        let div = arena.binary(BinaryOp::Div, ten, c1);
        let coal = arena.call(BuiltinId::Coalesce, &[c0, div]);

        // Row 0 is already valid (42), so 10 / 0 on row 0 must not fail or leak errors.
        let out_ff = eval_expr_arena(&batch, &arena, coal, EvalDialect::Sql3vl).unwrap();
        assert_eq!(out_ff.slice_row_scalar(0), ScalarValue::Int64(42));
        assert_eq!(out_ff.slice_row_scalar(1), ScalarValue::Int64(5));

        let (out_cap, err_cap) =
            eval_expr_arena_capturing(&batch, &arena, coal, EvalDialect::Sql3vl).unwrap();
        assert!(!err_cap.any_error());
        assert_eq!(out_cap.slice_row_scalar(0), ScalarValue::Int64(42));
        assert_eq!(out_cap.slice_row_scalar(1), ScalarValue::Int64(5));

        // When the unresolved row 1 divides by zero, FailFast errors and Capture records only row 1.
        let mut batch_err = batch;
        batch_err.columns[1] =
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![0, 0]));
        assert!(matches!(
            eval_expr_arena(&batch_err, &arena, coal, EvalDialect::Sql3vl),
            Err(EngineError::DivisionByZero)
        ));
        let (_, err_mask) =
            eval_expr_arena_capturing(&batch_err, &arena, coal, EvalDialect::Sql3vl).unwrap();
        assert_eq!(err_mask.code_at(0), None);
        assert_eq!(err_mask.code_at(1), Some(EvalErrorCode::DivisionByZero));
    }

    #[test]
    fn path_get_handles_constant_dict_struct_variant_chain_and_sq_absent() {
        use crate::model::columnar::{DictKeys, VariantMetadataBuilder};

        let mut mb = VariantMetadataBuilder::new();
        let k_x = mb.intern(b"x");
        let (meta, rm) = mb.finish();
        let (mut v1, mut o1) = (Vec::new(), Vec::new());
        variant_enc::encode_i64(&mut v1, 99);
        variant_enc::encode_object(&mut o1, &[(rm[k_x as usize], v1.as_slice())]);
        let mut framed = Vec::new();
        framed.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        framed.extend_from_slice(&meta);
        framed.extend_from_slice(&o1);

        let var_col = ColumnVector::new(
            LogicalType::Variant,
            ColumnData::Variant(Box::new(VariantColumn::from_parts(
                meta.clone(),
                vec![
                    StringView::try_new_inline(&o1)
                        .unwrap_or_else(|| StringView::new_outline(&o1, 0, 0)),
                    StringView::try_new_inline(&o1)
                        .unwrap_or_else(|| StringView::new_outline(&o1, 0, 0)),
                ],
                crate::model::columnar::BufferBackingList::One(
                    crate::model::columnar::BufferBacking::from_vec(o1.clone()),
                ),
            ))),
        );
        let mut s_valid = ValidityBitmap::all_valid(2);
        s_valid.set_null(1);
        let struct_col = ColumnVector::with_validity(
            LogicalType::Struct(Arc::from(
                vec![(Box::from("payload"), LogicalType::Variant)].into_boxed_slice(),
            )),
            ColumnData::Struct {
                fields: vec![(Box::from("payload"), var_col.clone())],
                len: 2,
            },
            Some(s_valid),
        );
        let const_var = ColumnVector::new(
            LogicalType::Variant,
            ColumnData::Constant {
                value: ScalarValue::Variant(framed),
                len: 2,
            },
        );
        let dict_var = ColumnVector::new(
            LogicalType::Dict {
                key_bits: 16,
                value_type: Box::new(LogicalType::Variant),
            },
            ColumnData::Dictionary {
                keys: DictKeys::U16(vec![0, 1]),
                values: Arc::new(var_col),
            },
        );
        let batch = VectorBatch {
            columns: vec![struct_col, const_var, dict_var],
            sel: None,
            raw_len: 2,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };

        let mut arena = ExprArena::new();
        let s_payload = arena.intern_sym("payload");
        let s_x = arena.intern_sym("x");
        let c0 = arena.col(crate::ir::ColId(0));
        let c1 = arena.col(crate::ir::ColId(1));
        let c2 = arena.col(crate::ir::ColId(2));
        let p_chain = arena.path_get(c0, &[s_payload, s_x]);
        let p_const = arena.path_get(c1, &[s_x]);
        let p_dict = arena.path_get(c2, &[s_x]);

        let out_chain = eval_expr_arena(&batch, &arena, p_chain, EvalDialect::Sq).unwrap();
        assert_eq!(out_chain.slice_row_scalar(0), ScalarValue::Int64(99));
        assert!(out_chain.is_absent(1));

        let out_const = eval_expr_arena(&batch, &arena, p_const, EvalDialect::Sql3vl).unwrap();
        let ScalarValue::Variant(const_framed) = out_const.slice_row_scalar(0) else {
            panic!("expected Constant Variant output");
        };
        let (cm, cr) = decode_variant_framed(&const_framed).unwrap();
        assert!(matches!(
            VariantRef::decode(cm, cr),
            Some(VariantRef::Int64(99))
        ));

        let out_dict = eval_expr_arena(&batch, &arena, p_dict, EvalDialect::Sql3vl).unwrap();
        assert_eq!(out_dict.slice_row_scalar(0), ScalarValue::Int64(99));
    }

    #[test]
    fn i128_vs_f64_comparison_preserves_precision_above_two_pow_53() {
        let dec_ty = LogicalType::Decimal {
            precision: 38,
            scale: 0,
        };
        let batch = VectorBatch {
            columns: vec![
                ColumnVector::new(
                    dec_ty,
                    ColumnData::FlatI128(vec![9_007_199_254_740_993, 9_007_199_254_740_992]),
                ),
                ColumnVector::new(
                    LogicalType::Float64,
                    ColumnData::FlatF64(vec![9_007_199_254_740_992.0, 9_007_199_254_740_992.0]),
                ),
            ],
            sel: None,
            raw_len: 2,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        let gt = eval_expr(
            &batch,
            &Expr::binary(BinaryOp::Gt, Expr::col(0), Expr::col(1)),
            EvalDialect::Sql3vl,
        )
        .unwrap();
        let eq = eval_expr(
            &batch,
            &Expr::binary(BinaryOp::Eq, Expr::col(0), Expr::col(1)),
            EvalDialect::Sql3vl,
        )
        .unwrap();
        assert!(matches!(gt.data, ColumnData::FlatBool(ref v) if v == &[1, 0]));
        assert!(matches!(eq.data, ColumnData::FlatBool(ref v) if v == &[0, 1]));
    }
}
