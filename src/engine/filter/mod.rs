//! Vectorized expression evaluation, transient [`ErrorPolicy`] / [`ErrorMask`] error handling,
//! and selection-vector filtering.
//!
//! No [`ColumnVector`] or [`VectorBatch`] ever stores an unthrown error state. Default expression
//! evaluation ([`eval_expr`], [`apply_filter`]) runs under [`ErrorPolicy::FailFast`] and
//! immediately propagates any active-row runtime error (`DivisionByZero`, `Overflow`, strict `Sq`
//! `absent` arithmetic/ordering, invalid non-bool `Sq` filter predicates). Scoped `try ... catch`
//! ([`Expr::TryCatch`] and [`eval_expr_capturing`]) evaluates under [`ErrorPolicy::Capture`] into
//! a transient [`ErrorMask`] and resolves errored rows before returning a clean [`ColumnVector`].

mod arith;
mod cast;
mod cmp;

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::ir::{
    BinaryOp, BuiltinId, EvalDialect, Expr, ExprArena, ExprId, ExprNode, LogicMode, LogicPlanes,
    SortKey, UnaryOp, try_lower_arena_conjunct_with,
};
use crate::model::columnar::{
    BufferBackingList, CmpOp, ColumnData, ColumnVector, DictKeys, LogicalType, PredicateOp,
    ScalarValue, StringView, VARIANT_EMPTY_METADATA, ValidityBitmap, VariantColumn, VariantRef,
    VectorBatch, decode_variant_framed, eval_column_predicate, variant_enc,
};

use super::EngineError;
use super::eval_ops::scalar_logical_type;
use super::row_store::{append_arena_view, flush_arena_chunk};
use super::sort::cmp_scalars;
use super::stdlib::{mark_absent, mark_null};

pub(crate) use arith::decimal_add_sub_type;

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
    crate::model::ref_getters! {
        /// Returns `true` if at least one row recorded an error.
        fn any_error -> bool = |s| !s.entries.is_empty();
        /// Returns all sorted `(row, code)` error entries.
        fn entries -> &[(u32, EvalErrorCode)] = |s| &s.entries;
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
    /// Marks every row in `0..self.len` as errored with `code`.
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
    pub(super) fn is_error(&self, row: usize) -> bool {
        matches!(self, Self::Capture(mask) if mask.is_error(row))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum RowKind {
    Valid,
    Null,
    Absent,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum NumKind {
    I32,
    I64,
    U64,
    I128,
    F64,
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
pub(super) use to_num_vec;

#[inline]
pub(super) fn propagate_arg_errors(
    err: &ErrorMask,
    len: usize,
    val_bm: &mut Option<ValidityBitmap>,
    abs_bm: &mut Option<Box<ValidityBitmap>>,
    policy: &mut ErrorPolicy<'_>,
) -> Result<(), EngineError> {
    for &(r, code) in err.entries() {
        let i = r as usize;
        policy.record(i, code)?;
        mark_null(val_bm, len, i);
        if let Some(ab) = abs_bm
            && i < ab.len()
        {
            ab.set_null(i);
        }
    }
    Ok(())
}

#[inline]
pub(crate) fn const_col_for_scalar<'src>(val: ScalarValue, len: usize) -> ColumnVector<'src> {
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
pub(super) fn null_const_col<'src>(len: usize) -> ColumnVector<'src> {
    const_col_for_scalar(ScalarValue::Null, len)
}

#[inline(always)]
pub(super) fn col_row_kind(col: &ColumnVector<'_>, row: usize) -> RowKind {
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

#[inline]
pub(super) fn base_logical_type(ty: &LogicalType) -> &LogicalType {
    match ty {
        LogicalType::Dict { value_type, .. } => value_type.as_ref(),
        other => other,
    }
}

#[inline]
pub(super) fn num_kind(col: &ColumnVector<'_>) -> Option<NumKind> {
    if !matches!(
        base_logical_type(&col.logical_type),
        LogicalType::Int32
            | LogicalType::Int64
            | LogicalType::UInt64
            | LogicalType::Float64
            | LogicalType::Decimal { scale: 0, .. }
    ) {
        return None;
    }
    match &col.data {
        ColumnData::FlatI32(_) => Some(NumKind::I32),
        ColumnData::FlatI64(_) => Some(NumKind::I64),
        ColumnData::FlatU64(_) => Some(NumKind::U64),
        ColumnData::FlatI128(_) => Some(NumKind::I128),
        ColumnData::FlatF64(_) => Some(NumKind::F64),
        _ => None,
    }
}

#[inline]
pub(super) fn promote_num(a: NumKind, b: NumKind) -> NumKind {
    match (a, b) {
        (NumKind::F64, _) | (_, NumKind::F64) => NumKind::F64,
        (NumKind::U64, NumKind::U64) => NumKind::U64,
        (NumKind::I128 | NumKind::U64, _) | (_, NumKind::I128 | NumKind::U64) => NumKind::I128,
        (NumKind::I64, _) | (_, NumKind::I64) => NumKind::I64,
        _ => NumKind::I32,
    }
}

#[inline]
pub(super) fn combine_binary_validity(
    l: &ColumnVector<'_>,
    l_err: &ErrorMask,
    r: &ColumnVector<'_>,
    r_err: &ErrorMask,
    len: usize,
    dialect: EvalDialect,
    policy: &mut ErrorPolicy<'_>,
) -> Result<(Option<ValidityBitmap>, Option<Box<ValidityBitmap>>), EngineError> {
    if l.is_fast_all_valid()
        && !matches!(l.data, ColumnData::Variant(_))
        && r.is_fast_all_valid()
        && !matches!(r.data, ColumnData::Variant(_))
        && !l_err.any_error()
        && !r_err.any_error()
    {
        return Ok((None, None));
    }
    let (mut val_bm, mut abs_bm) = (None, None);
    for i in 0..len {
        if let Some(code) = l_err.code_at(i).or_else(|| r_err.code_at(i)) {
            policy.record(i, code)?;
            mark_null(&mut val_bm, len, i);
            continue;
        }
        match (col_row_kind(l, i), col_row_kind(r, i)) {
            (RowKind::Valid, RowKind::Valid) => {}
            (RowKind::Absent, _) | (_, RowKind::Absent) => {
                mark_null(&mut val_bm, len, i);
                match dialect {
                    EvalDialect::Sq => policy.record(i, EvalErrorCode::AbsentInStrictOp)?,
                    EvalDialect::Sql3vl => {}
                    EvalDialect::Jq2vl => mark_absent(&mut abs_bm, len, i),
                }
            }
            _ => mark_null(&mut val_bm, len, i),
        }
    }
    Ok((val_bm, abs_bm))
}

pub(super) use super::stdlib::row_bytes;

pub(super) fn push_col_row_as_variant(
    out_vc: &mut VariantColumn,
    src: &ColumnVector<'_>,
    row: usize,
    owned: &mut Vec<u8>,
    extra_bufs: &mut BufferBackingList<'static>,
    scratch: &mut Vec<u8>,
) -> Result<(), EngineError> {
    scratch.clear();
    let (meta, raw): (&[u8], &[u8]) = match &src.data {
        ColumnData::Variant(v) if !v.raw_value(row).is_empty() => {
            (v.meta_for_row(row), v.raw_value(row))
        }
        ColumnData::Constant {
            value: ScalarValue::Variant(f),
            ..
        } => match decode_variant_framed(f) {
            Some((m, r)) if !r.is_empty() => (m, r),
            _ => {
                variant_enc::encode_null(scratch);
                (&VARIANT_EMPTY_METADATA, scratch)
            }
        },
        ColumnData::Variant(_) => {
            variant_enc::encode_null(scratch);
            (&VARIANT_EMPTY_METADATA, scratch)
        }
        _ => {
            variant_enc::encode_scalar(scratch, &src.slice_row_typed_scalar(row));
            (&VARIANT_EMPTY_METADATA, scratch)
        }
    };
    out_vc.metadata.push_row_meta(row, meta);
    out_vc
        .values
        .push(append_arena_view(raw, owned, extra_bufs, None)?);
    Ok(())
}

pub(super) fn col_row_as_variant_ref<'a>(col: &'a ColumnVector<'_>, row: usize) -> VariantRef<'a> {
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
            let b = views[row].as_bytes(buffers);
            if matches!(col.logical_type, LogicalType::Binary) {
                VariantRef::Binary(b)
            } else {
                VariantRef::Str(b)
            }
        }
        ColumnData::Constant {
            value: ScalarValue::Utf8(s),
            ..
        } => VariantRef::Str(s.as_bytes()),
        ColumnData::Constant {
            value: ScalarValue::Binary(b),
            ..
        } => VariantRef::Binary(b),
        ColumnData::Constant {
            value: ScalarValue::Variant(_),
            ..
        }
        | ColumnData::Variant(_) => col.variant_ref_at(row).unwrap_or(VariantRef::Null),
        _ => VariantRef::Null,
    }
}

#[inline]
fn record_row_validity(
    col: &ColumnVector<'_>,
    row: usize,
    errored: bool,
    len: usize,
    val_bm: &mut Option<ValidityBitmap>,
    abs_bm: &mut Option<Box<ValidityBitmap>>,
) -> bool {
    if errored {
        mark_null(val_bm, len, row);
        return false;
    }
    match col_row_kind(col, row) {
        RowKind::Valid => true,
        RowKind::Null => {
            mark_null(val_bm, len, row);
            false
        }
        RowKind::Absent => {
            mark_null(val_bm, len, row);
            mark_absent(abs_bm, len, row);
            false
        }
    }
}

fn gather_dict<'src, T: Copy>(
    col: &ColumnVector<'_>,
    keys: &crate::model::columnar::DictKeys,
    src: &[T],
    len: usize,
    zero: T,
    lt: LogicalType,
    wrap: impl FnOnce(Vec<T>) -> ColumnData<'src>,
) -> ColumnVector<'src> {
    let (mut val_bm, mut abs_bm) = (None, None);
    let out = (0..len)
        .map(|i| {
            if record_row_validity(col, i, false, len, &mut val_bm, &mut abs_bm) {
                src[keys.get(i)]
            } else {
                zero
            }
        })
        .collect();
    ColumnVector::with_validity_and_absent(lt, wrap(out), val_bm, abs_bm)
}

pub(super) fn materialize_flat_if_needed<'src>(
    col: &ColumnVector<'src>,
    len: usize,
) -> ColumnVector<'src> {
    match &col.data {
        ColumnData::Constant { value, .. } if value.is_null_or_absent() => {
            const_col_for_scalar(value.clone(), len)
        }
        ColumnData::Constant { value, .. } => {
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
            macro_rules! gather_flat {
                ($($var:ident : $z:expr),+) => {
                    match &values.data {
                        $(ColumnData::$var(src) => gather_dict(col, keys, src, len, $z, values.logical_type.clone(), ColumnData::$var),)+
                        ColumnData::StringView { views, buffers } => gather_dict(
                            col, keys, views, len, StringView::EMPTY, values.logical_type.clone(),
                            |views| ColumnData::StringView { views, buffers: buffers.clone() },
                        ),
                        _ => col.clone(),
                    }
                };
            }
            gather_flat!(FlatI32: 0, FlatI64: 0, FlatU64: 0, FlatI128: 0, FlatF64: 0.0, FlatBool: 0)
        }
        _ => col.clone(),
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

#[inline]
fn apply_sel_scratch(batch: &mut VectorBatch<'_>, sel_scratch: &mut Vec<u32>) {
    match &mut batch.sel {
        Some(dst) => core::mem::swap(dst, sel_scratch),
        None => batch.apply_selection(core::mem::take(sel_scratch)),
    }
}

fn eval_const_truthy(value: &ScalarValue, dialect: EvalDialect) -> Result<bool, EngineError> {
    match (dialect, value) {
        (EvalDialect::Sql3vl | EvalDialect::Sq, ScalarValue::Bool(true)) => Ok(true),
        (EvalDialect::Sql3vl, _)
        | (_, ScalarValue::Bool(false) | ScalarValue::Null | ScalarValue::Absent) => Ok(false),
        (EvalDialect::Sq, _) => Err(EngineError::TypeMismatch(
            "expected Bool or nullish filter predicate",
        )),
        (EvalDialect::Jq2vl, _) => Ok(true),
    }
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
        let has_abs = col.has_absent()
            || matches!(
                col.data,
                ColumnData::Constant {
                    value: ScalarValue::Absent,
                    ..
                }
            )
            || matches!(&col.data, ColumnData::Dictionary { values, .. } if values.has_absent());
        let skip_sq = dialect == EvalDialect::Sq
            && has_abs
            && !matches!(
                pred.op,
                PredicateOp::IsNotNull | PredicateOp::Cmp(CmpOp::Eq | CmpOp::Ne, _)
            );
        let bad_bytes = |v: &ScalarValue| {
            matches!(
                (&col.logical_type, v),
                (LogicalType::Binary, ScalarValue::Utf8(_))
                    | (LogicalType::Utf8, ScalarValue::Binary(_))
            )
        };
        let skip_bin = match &pred.op {
            PredicateOp::Cmp(_, v) => bad_bytes(v),
            PredicateOp::Between { lo, hi, .. } => bad_bytes(lo) || bad_bytes(hi),
            _ => false,
        };
        if !skip_sq && !skip_bin {
            eval_column_predicate(
                col,
                &pred.op,
                batch.sel.as_deref(),
                batch.raw_len,
                sel_scratch,
            );
            apply_sel_scratch(batch, sel_scratch);
            return Ok(());
        }
    }

    // Fast path 2: Direct flat non-null `Col op Col` comparison.
    if !preserve_outliers
        && let ExprNode::Binary(op, lhs, rhs) = node
        && let Some(cmp) = op.to_cmp_op()
        && let (Some(ExprNode::Col(l)), Some(ExprNode::Col(r))) = (arena.node(lhs), arena.node(rhs))
        && cmp::try_fast_col_col_cmp(batch, l.0 as usize, r.0 as usize, cmp, dialect, sel_scratch)
    {
        apply_sel_scratch(batch, sel_scratch);
        return Ok(());
    }

    // Fast path 3: Direct UTF-8 `Col =~ Lit(spec)` regex test without materializing `FlatBool`.
    #[cfg(feature = "engine-peg")]
    if !preserve_outliers
        && let ExprNode::Binary(BinaryOp::RegexMatch, lhs, rhs) = node
        && let (Some(ExprNode::Col(c)), Some(ExprNode::Lit(li))) =
            (arena.node(lhs), arena.node(rhs))
        && let Some(ScalarValue::Utf8(spec)) = arena.lit(li)
        && let Some(col) = batch.columns.get(c.0 as usize)
        && col.logical_type == LogicalType::Utf8
        && let ColumnData::StringView { views, buffers } = &col.data
    {
        let re = compile_regex_spec(spec)?;
        let mut scratch = re.new_scratch();
        let n = batch.len();
        let sel = batch.sel.as_deref();
        let bufs = buffers.as_slice();
        sel_scratch.clear();
        sel_scratch.reserve(n);
        if col.is_fast_all_valid() {
            match sel {
                None => {
                    for (i, sv) in views.iter().take(n).enumerate() {
                        if re.is_match(sv.as_bytes(bufs), &mut scratch) {
                            sel_scratch.push(i as u32);
                        }
                    }
                }
                Some(s) => {
                    for &phys in s {
                        if re.is_match(views[phys as usize].as_bytes(bufs), &mut scratch) {
                            sel_scratch.push(phys);
                        }
                    }
                }
            }
        } else {
            for i in 0..n {
                let phys = sel.map_or(i as u32, |s| s[i]);
                let p = phys as usize;
                match col_row_kind(col, p) {
                    RowKind::Valid => {
                        if re.is_match(views[p].as_bytes(bufs), &mut scratch) {
                            sel_scratch.push(phys);
                        }
                    }
                    RowKind::Null | RowKind::Absent if dialect == EvalDialect::Jq2vl => {
                        return Err(EngineError::TypeMismatch(
                            "cannot be matched, as it is not a string",
                        ));
                    }
                    RowKind::Absent if dialect == EvalDialect::Sq => {
                        return Err(EvalErrorCode::AbsentInStrictOp.into_engine_error());
                    }
                    RowKind::Null | RowKind::Absent => {}
                }
            }
        }
        apply_sel_scratch(batch, sel_scratch);
        return Ok(());
    }

    let n = batch.len();
    let mut err_mask = ErrorMask::new(n);
    let evaluated = EvalEnv {
        batch,
        arena,
        dialect,
        len: n,
    }
    .eval(expr, policy_for(preserve_outliers, &mut err_mask))?;
    if !preserve_outliers
        && let ColumnData::Constant { value, .. } = &evaluated.data
        && evaluated.validity().is_none()
        && eval_const_truthy(value, dialect)?
    {
        return Ok(());
    }
    sel_scratch.clear();
    sel_scratch.reserve(n);
    let sel = batch.sel.as_deref();
    if !preserve_outliers {
        match &evaluated.data {
            ColumnData::FlatBool(vals) => {
                match (sel, evaluated.validity()) {
                    (None, None) => {
                        for (i, &v) in vals.iter().enumerate() {
                            if v != 0 {
                                sel_scratch.push(i as u32);
                            }
                        }
                    }
                    (Some(s), None) => {
                        for (&phys, &v) in s.iter().zip(vals.iter()) {
                            if v != 0 {
                                sel_scratch.push(phys);
                            }
                        }
                    }
                    (None, Some(bm)) => {
                        for (i, &v) in vals.iter().enumerate() {
                            if v != 0 && bm.is_valid(i) {
                                sel_scratch.push(i as u32);
                            }
                        }
                    }
                    (Some(s), Some(bm)) => {
                        for (i, (&phys, &v)) in s.iter().zip(vals.iter()).enumerate() {
                            if v != 0 && bm.is_valid(i) {
                                sel_scratch.push(phys);
                            }
                        }
                    }
                }
                apply_sel_scratch(batch, sel_scratch);
                return Ok(());
            }
            ColumnData::Constant { value, .. } => {
                match evaluated.validity() {
                    None => {
                        if eval_const_truthy(value, dialect)? {
                            return Ok(());
                        }
                    }
                    Some(bm) => {
                        let mut truthy = None;
                        for i in 0..n {
                            if bm.is_valid(i) {
                                let keep = match truthy {
                                    Some(t) => t,
                                    None => {
                                        let t = eval_const_truthy(value, dialect)?;
                                        truthy = Some(t);
                                        t
                                    }
                                };
                                if keep {
                                    sel_scratch.push(sel.map_or(i as u32, |s| s[i]));
                                } else {
                                    break;
                                }
                            }
                        }
                    }
                }
                apply_sel_scratch(batch, sel_scratch);
                return Ok(());
            }
            _ => {}
        }
    }
    for i in 0..n {
        let phys = sel.map_or(i as u32, |s| s[i]);
        if preserve_outliers && batch.is_outlier(phys as usize) {
            sel_scratch.push(phys);
            continue;
        }
        if preserve_outliers && let Some(code) = err_mask.code_at(i) {
            return Err(code.into_engine_error());
        }
        let keep = match &evaluated.data {
            ColumnData::FlatBool(vals) => evaluated.is_valid(i) && vals[i] != 0,
            ColumnData::Constant { value, .. } => {
                evaluated.is_valid(i) && eval_const_truthy(value, dialect)?
            }
            _ => evaluated.is_valid(i) && col_as_bool(&evaluated, i, dialect)?,
        };
        if keep {
            sel_scratch.push(phys);
        }
    }
    apply_sel_scratch(batch, sel_scratch);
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
    EvalEnv {
        batch,
        arena,
        dialect,
        len: batch.len(),
    }
    .eval(expr, ErrorPolicy::FailFast)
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
    let col = EvalEnv {
        batch,
        arena,
        dialect,
        len: batch.len(),
    }
    .eval(expr, ErrorPolicy::Capture(&mut mask))?;
    Ok((col, mask))
}

#[inline]
fn policy_for(capture: bool, err: &mut ErrorMask) -> ErrorPolicy<'_> {
    if capture {
        ErrorPolicy::Capture(err)
    } else {
        ErrorPolicy::FailFast
    }
}

#[inline]
fn peelable_dict<'a, 'src>(
    col: &'a ColumnVector<'src>,
    err: &ErrorMask,
    len: usize,
) -> Option<(&'a DictKeys, &'a Arc<ColumnVector<'src>>)> {
    if err.any_error() {
        return None;
    }
    if let ColumnData::Dictionary { keys, values } = &col.data {
        let dlen = values.len();
        if dlen > 0 && dlen < len / 2 && keys.len() == len {
            return Some((keys, values));
        }
    }
    None
}

#[inline]
fn is_uniform_const(col: &ColumnVector<'_>) -> bool {
    match &col.data {
        ColumnData::Constant { value, .. } => col.validity().is_none() || value.is_null_or_absent(),
        _ => false,
    }
}

#[inline]
fn resize_const_col<'src>(col: &ColumnVector<'src>, new_len: usize) -> ColumnVector<'src> {
    let ColumnData::Constant { value, .. } = &col.data else {
        unreachable!("resize_const_col called on non-Constant column");
    };
    let (validity, absent) = match value {
        ScalarValue::Null => (
            (new_len > 0).then(|| ValidityBitmap::all_null(new_len)),
            None,
        ),
        ScalarValue::Absent => (
            (new_len > 0).then(|| ValidityBitmap::all_null(new_len)),
            (new_len > 0).then(|| Box::new(ValidityBitmap::all_valid(new_len))),
        ),
        _ => (None, None),
    };
    ColumnVector::with_validity_and_absent(
        col.logical_type.clone(),
        ColumnData::Constant {
            value: value.clone(),
            len: new_len,
        },
        validity,
        absent,
    )
}

#[inline]
const fn builtin_propagates_null(builtin: BuiltinId) -> bool {
    !matches!(
        builtin,
        BuiltinId::Coalesce
            | BuiltinId::IfNull
            | BuiltinId::Concat
            | BuiltinId::ConcatWs
            | BuiltinId::ConcatStrict
            | BuiltinId::NullIf
            | BuiltinId::TypeOf
            | BuiltinId::Greatest
            | BuiltinId::Least
    )
}

/// Remaps a peeled dictionary evaluation result (`dict_out` / `dict_err` of length `values.len()`)
/// back onto `len` rows via `keys`, preserving exact outer NULL/absent semantics and checking
/// errors strictly on referenced valid rows so unreferenced dictionary entries never fail.
fn finish_peeled_dict<'src>(
    dict_col: &ColumnVector<'src>,
    keys: &DictKeys,
    mut dict_out: ColumnVector<'src>,
    dict_err: &ErrorMask,
    len: usize,
    preserve_absent: bool,
    policy: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'src>, EngineError> {
    let outer_valid = dict_col.validity();
    let has_err = dict_err.any_error();

    if let ColumnData::FlatBool(ref bools) = dict_out.data {
        if dict_out.is_fast_all_valid() && !has_err {
            let out: Vec<u8> = match (outer_valid, keys) {
                (None, DictKeys::U16(ks)) => ks.iter().map(|&k| bools[k as usize]).collect(),
                (None, DictKeys::U32(ks)) => ks.iter().map(|&k| bools[k as usize]).collect(),
                (Some(bm), DictKeys::U16(ks)) => ks
                    .iter()
                    .enumerate()
                    .map(|(i, &k)| if bm.is_valid(i) { bools[k as usize] } else { 0 })
                    .collect(),
                (Some(bm), DictKeys::U32(ks)) => ks
                    .iter()
                    .enumerate()
                    .map(|(i, &k)| if bm.is_valid(i) { bools[k as usize] } else { 0 })
                    .collect(),
            };
            let out_abs = if preserve_absent {
                dict_col.absent().cloned().map(Box::new)
            } else {
                None
            };
            return Ok(ColumnVector::with_validity_and_absent(
                LogicalType::Bool,
                ColumnData::FlatBool(out),
                outer_valid.cloned(),
                out_abs,
            ));
        }
        let inner_valid = dict_out.validity();
        let outer_abs = preserve_absent.then(|| dict_col.absent()).flatten();
        let inner_abs = preserve_absent.then(|| dict_out.absent()).flatten();
        let mut out = Vec::with_capacity(len);
        let mut val_bm = None;
        let mut abs_bm = None;
        for i in 0..len {
            if outer_valid.is_some_and(|bm| !bm.is_valid(i)) {
                out.push(0);
                mark_null(&mut val_bm, len, i);
                if outer_abs.is_some_and(|bm| i < bm.len() && bm.is_valid(i)) {
                    mark_absent(&mut abs_bm, len, i);
                }
                continue;
            }
            let k = keys.get(i);
            if has_err && let Some(code) = dict_err.code_at(k) {
                policy.record(i, code)?;
                out.push(0);
                mark_null(&mut val_bm, len, i);
            } else if inner_valid.is_some_and(|bm| !bm.is_valid(k)) {
                out.push(0);
                mark_null(&mut val_bm, len, i);
                if inner_abs.is_some_and(|bm| k < bm.len() && bm.is_valid(k)) {
                    mark_absent(&mut abs_bm, len, i);
                }
            } else {
                out.push(bools[k]);
            }
        }
        return Ok(ColumnVector::with_validity_and_absent(
            LogicalType::Bool,
            ColumnData::FlatBool(out),
            val_bm,
            abs_bm,
        ));
    }

    let mut out_val_bm = outer_valid.cloned();
    let mut out_abs_bm = if preserve_absent {
        dict_col.absent().cloned().map(Box::new)
    } else {
        None
    };

    if has_err {
        for i in 0..len {
            if outer_valid.is_some_and(|bm| !bm.is_valid(i)) {
                continue;
            }
            let k = keys.get(i);
            if let Some(code) = dict_err.code_at(k) {
                policy.record(i, code)?;
                mark_null(&mut out_val_bm, len, i);
                if let Some(ab) = out_abs_bm.as_mut()
                    && i < ab.len()
                {
                    ab.set_null(i);
                }
            }
        }
    }

    if let ColumnData::Constant { value, .. } = &dict_out.data {
        if out_val_bm.is_none() && out_abs_bm.is_none() {
            return Ok(ColumnVector::with_validity_and_absent(
                dict_out.logical_type.clone(),
                ColumnData::Constant {
                    value: value.clone(),
                    len,
                },
                (value.is_null_or_absent() && len > 0).then(|| ValidityBitmap::all_null(len)),
                (value.is_absent() && len > 0).then(|| Box::new(ValidityBitmap::all_valid(len))),
            ));
        }
        if value.is_null_or_absent() {
            if value.is_absent() && preserve_absent && len > 0 {
                out_abs_bm = Some(Box::new(ValidityBitmap::all_valid(len)));
            }
            return Ok(ColumnVector::with_validity_and_absent(
                dict_out.logical_type.clone(),
                ColumnData::Constant {
                    value: value.clone(),
                    len,
                },
                (len > 0).then(|| ValidityBitmap::all_null(len)),
                out_abs_bm,
            ));
        }
        return Ok(ColumnVector::with_validity_and_absent(
            dict_out.logical_type.clone(),
            ColumnData::Constant {
                value: value.clone(),
                len,
            },
            out_val_bm,
            out_abs_bm,
        ));
    }

    if matches!(dict_out.data, ColumnData::Dictionary { .. }) {
        let dlen = dict_out.len();
        dict_out = materialize_flat_if_needed(&dict_out, dlen);
    }

    let lt = LogicalType::Dict {
        key_bits: keys.key_bits(),
        value_type: Box::new(dict_out.logical_type.clone()),
    };
    Ok(ColumnVector::with_validity_and_absent(
        lt,
        ColumnData::Dictionary {
            keys: keys.clone(),
            values: Arc::new(dict_out),
        },
        out_val_bm,
        out_abs_bm,
    ))
}

#[derive(Clone, Copy)]
struct EvalEnv<'a, 'src> {
    batch: &'a VectorBatch<'src>,
    arena: &'a ExprArena,
    dialect: EvalDialect,
    len: usize,
}

impl<'src> EvalEnv<'_, 'src> {
    #[inline]
    fn child(
        &self,
        expr: ExprId,
        capture: bool,
    ) -> Result<(ColumnVector<'src>, ErrorMask), EngineError> {
        let mut err = ErrorMask::new(self.len);
        Ok((self.eval(expr, policy_for(capture, &mut err))?, err))
    }

    #[inline]
    fn cmp_rhs(
        &self,
        op: BinaryOp,
        lhs: &ColumnVector<'src>,
        l_err: &ErrorMask,
        rhs_id: ExprId,
        capture: bool,
    ) -> Result<(ColumnVector<'src>, ErrorMask), EngineError> {
        let (rhs, r_err) = self.child(rhs_id, capture)?;
        let mut err = ErrorMask::new(self.len);
        Ok((
            arith::eval_binary(
                op,
                lhs,
                l_err,
                &rhs,
                &r_err,
                self.len,
                self.dialect,
                policy_for(capture, &mut err),
            )?,
            err,
        ))
    }

    fn eval(
        &self,
        expr: ExprId,
        mut policy: ErrorPolicy<'_>,
    ) -> Result<ColumnVector<'src>, EngineError> {
        let (len, dialect, cap) = (
            self.len,
            self.dialect,
            matches!(policy, ErrorPolicy::Capture(_)),
        );
        let node = self
            .arena
            .node(expr)
            .ok_or(EngineError::InvalidPlan("ExprId out of bounds"))?;
        match node {
            ExprNode::Col(col_id) => {
                let idx = col_id.0 as usize;
                let mut out = self
                    .batch
                    .columns
                    .get(idx)
                    .ok_or(EngineError::ColumnOutOfBounds {
                        index: idx,
                        num_columns: self.batch.columns.len(),
                    })?
                    .clone();
                if let Some(sel) = &self.batch.sel {
                    out.compact_by_sel(sel);
                }
                Ok(out)
            }
            ExprNode::Lit(lit_idx) => {
                let val = self
                    .arena
                    .lit(lit_idx)
                    .ok_or(EngineError::InvalidPlan("literal index out of bounds"))?;
                Ok(const_col_for_scalar(val.clone(), len))
            }
            ExprNode::Unary(op, arg) => {
                let (v, err) = self.child(arg, cap)?;
                if let Some((keys, values)) = peelable_dict(&v, &err, len)
                    && (v.is_fast_all_valid() || (op == UnaryOp::Neg && !v.has_absent()))
                {
                    let dlen = values.len();
                    let empty = ErrorMask::new(dlen);
                    let mut de = ErrorMask::new(dlen);
                    if let Ok(dict_out) = eval_unary(
                        op,
                        values,
                        &empty,
                        dlen,
                        dialect,
                        ErrorPolicy::Capture(&mut de),
                    ) {
                        return finish_peeled_dict(
                            &v,
                            keys,
                            dict_out,
                            &de,
                            len,
                            dialect != EvalDialect::Sql3vl,
                            &mut policy,
                        );
                    }
                }
                eval_unary(op, &v, &err, len, dialect, policy)
            }
            ExprNode::Binary(op, lhs, rhs) => {
                let (l, le) = self.child(lhs, cap)?;
                if matches!(op, BinaryOp::And | BinaryOp::Or) {
                    let (r, re) = self.child(rhs, true)?;
                    return eval_logic_cols(op, &l, &le, &r, &re, dialect, len, policy);
                }
                let (r, re) = self.child(rhs, cap)?;
                if op == BinaryOp::RegexMatch {
                    return eval_regex_match(&l, &le, &r, &re, len, dialect, policy);
                }
                if !le.any_error() && !re.any_error() {
                    let peeled = if let Some((keys, values)) = peelable_dict(&l, &le, len)
                        && is_uniform_const(&r)
                        && (l.is_fast_all_valid()
                            || (!l.has_absent() && dialect == EvalDialect::Sql3vl))
                    {
                        Some((&l, keys, values, &r, true))
                    } else if let Some((keys, values)) = peelable_dict(&r, &re, len)
                        && is_uniform_const(&l)
                        && (r.is_fast_all_valid()
                            || (!r.has_absent() && dialect == EvalDialect::Sql3vl))
                    {
                        Some((&r, keys, values, &l, false))
                    } else {
                        None
                    };
                    if let Some((dict_col, keys, values, const_col, dict_on_lhs)) = peeled {
                        let dlen = values.len();
                        let empty = ErrorMask::new(dlen);
                        let c_resized = resize_const_col(const_col, dlen);
                        let (pl, pr) = if dict_on_lhs {
                            (values.as_ref(), &c_resized)
                        } else {
                            (&c_resized, values.as_ref())
                        };
                        let mut de = ErrorMask::new(dlen);
                        if let Ok(dict_out) = arith::eval_binary(
                            op,
                            pl,
                            &empty,
                            pr,
                            &empty,
                            dlen,
                            dialect,
                            ErrorPolicy::Capture(&mut de),
                        ) {
                            return finish_peeled_dict(
                                dict_col,
                                keys,
                                dict_out,
                                &de,
                                len,
                                dialect != EvalDialect::Sql3vl,
                                &mut policy,
                            );
                        }
                    }
                }
                arith::eval_binary(op, &l, &le, &r, &re, len, dialect, policy)
            }
            ExprNode::Between(arg, lo, hi, lo_inc, hi_inc) => {
                let (a, ae) = self.child(arg, cap)?;
                if let Some((keys, values)) = peelable_dict(&a, &ae, len)
                    && (a.is_fast_all_valid()
                        || (!a.has_absent() && dialect == EvalDialect::Sql3vl))
                    && matches!(self.arena.node(lo), Some(ExprNode::Lit(_)))
                    && matches!(self.arena.node(hi), Some(ExprNode::Lit(_)))
                    && let (Some(ExprNode::Lit(lo_i)), Some(ExprNode::Lit(hi_i))) =
                        (self.arena.node(lo), self.arena.node(hi))
                    && let (Some(lo_v), Some(hi_v)) = (self.arena.lit(lo_i), self.arena.lit(hi_i))
                {
                    let dlen = values.len();
                    let empty = ErrorMask::new(dlen);
                    let lo_d = const_col_for_scalar(lo_v.clone(), dlen);
                    let hi_d = const_col_for_scalar(hi_v.clone(), dlen);
                    let (mut e1, mut e2, mut de) = (
                        ErrorMask::new(dlen),
                        ErrorMask::new(dlen),
                        ErrorMask::new(dlen),
                    );
                    let peeled_res: Result<ColumnVector<'src>, EngineError> = (|| {
                        let c1 = arith::eval_binary(
                            if lo_inc { BinaryOp::Ge } else { BinaryOp::Gt },
                            values,
                            &empty,
                            &lo_d,
                            &empty,
                            dlen,
                            dialect,
                            ErrorPolicy::Capture(&mut e1),
                        )?;
                        let c2 = arith::eval_binary(
                            if hi_inc { BinaryOp::Le } else { BinaryOp::Lt },
                            values,
                            &empty,
                            &hi_d,
                            &empty,
                            dlen,
                            dialect,
                            ErrorPolicy::Capture(&mut e2),
                        )?;
                        eval_logic_cols(
                            BinaryOp::And,
                            &c1,
                            &e1,
                            &c2,
                            &e2,
                            dialect,
                            dlen,
                            ErrorPolicy::Capture(&mut de),
                        )
                    })(
                    );
                    if let Ok(dict_out) = peeled_res {
                        return finish_peeled_dict(
                            &a,
                            keys,
                            dict_out,
                            &de,
                            len,
                            false,
                            &mut policy,
                        );
                    }
                }
                let (c1, e1) = self.cmp_rhs(
                    if lo_inc { BinaryOp::Ge } else { BinaryOp::Gt },
                    &a,
                    &ae,
                    lo,
                    cap,
                )?;
                let (c2, e2) = self.cmp_rhs(
                    if hi_inc { BinaryOp::Le } else { BinaryOp::Lt },
                    &a,
                    &ae,
                    hi,
                    true,
                )?;
                eval_logic_cols(BinaryOp::And, &c1, &e1, &c2, &e2, dialect, len, policy)
            }
            ExprNode::InList(arg, start, n) => {
                let items = self.arena.args(start, n);
                if items.is_empty() {
                    return Ok(ColumnVector::new(
                        LogicalType::Bool,
                        ColumnData::FlatBool(vec![0; len]),
                    ));
                }
                let (a, ae) = self.child(arg, cap)?;
                if let Some((keys, values)) = peelable_dict(&a, &ae, len)
                    && (a.is_fast_all_valid()
                        || (!a.has_absent() && dialect == EvalDialect::Sql3vl))
                    && items
                        .iter()
                        .all(|&id| matches!(self.arena.node(id), Some(ExprNode::Lit(_))))
                {
                    let dlen = values.len();
                    let empty = ErrorMask::new(dlen);
                    let eval_item =
                        |id: ExprId| -> Result<(ColumnVector<'src>, ErrorMask), EngineError> {
                            let Some(ExprNode::Lit(li)) = self.arena.node(id) else {
                                return Err(EngineError::InvalidPlan(
                                    "literal index out of bounds",
                                ));
                            };
                            let val = self
                                .arena
                                .lit(li)
                                .ok_or(EngineError::InvalidPlan("literal index out of bounds"))?;
                            let rhs = const_col_for_scalar(val.clone(), dlen);
                            let mut ee = ErrorMask::new(dlen);
                            let eq = arith::eval_binary(
                                BinaryOp::Eq,
                                values,
                                &empty,
                                &rhs,
                                &empty,
                                dlen,
                                dialect,
                                ErrorPolicy::Capture(&mut ee),
                            )?;
                            Ok((eq, ee))
                        };
                    let peeled_res: Result<(ColumnVector<'src>, ErrorMask), EngineError> = (|| {
                        let (mut acc, mut acc_err) = eval_item(items[0])?;
                        for &id in &items[1..] {
                            let (eq, ee) = eval_item(id)?;
                            let mut ne = ErrorMask::new(dlen);
                            acc = eval_logic_cols(
                                BinaryOp::Or,
                                &acc,
                                &acc_err,
                                &eq,
                                &ee,
                                dialect,
                                dlen,
                                ErrorPolicy::Capture(&mut ne),
                            )?;
                            acc_err = ne;
                        }
                        Ok((acc, acc_err))
                    })(
                    );
                    if let Ok((acc, acc_err)) = peeled_res {
                        return finish_peeled_dict(
                            &a,
                            keys,
                            acc,
                            &acc_err,
                            len,
                            false,
                            &mut policy,
                        );
                    }
                }
                let (mut acc, mut acc_err) = self.cmp_rhs(BinaryOp::Eq, &a, &ae, items[0], cap)?;
                for &id in &items[1..] {
                    let (eq, ee) = self.cmp_rhs(BinaryOp::Eq, &a, &ae, id, true)?;
                    let mut ne = ErrorMask::new(len);
                    acc = eval_logic_cols(
                        BinaryOp::Or,
                        &acc,
                        &acc_err,
                        &eq,
                        &ee,
                        dialect,
                        len,
                        policy_for(cap, &mut ne),
                    )?;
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
                let to = self
                    .arena
                    .logical_type(ty_idx)
                    .ok_or(EngineError::InvalidPlan("type index out of bounds"))?;
                let (v, err) = self.child(arg, cap)?;
                if let Some((keys, values)) = peelable_dict(&v, &err, len) {
                    let dlen = values.len();
                    let empty = ErrorMask::new(dlen);
                    let mut de = ErrorMask::new(dlen);
                    if let Ok(dict_out) =
                        cast::eval_cast(values, &empty, to, dlen, ErrorPolicy::Capture(&mut de))
                    {
                        return finish_peeled_dict(&v, keys, dict_out, &de, len, true, &mut policy);
                    }
                }
                cast::eval_cast(&v, &err, to, len, policy)
            }
            ExprNode::TryCatch(body, fallback) => {
                let (bcol, berr) = self.child(body, true)?;
                if !berr.any_error() {
                    return Ok(bcol);
                }
                let (fcol, ferr) = self.child(fallback, true)?;
                for &(r, _) in berr.entries() {
                    if let Some(code) = ferr.code_at(r as usize) {
                        policy.record(r as usize, code)?;
                    }
                }
                Ok(splice_try_catch(&bcol, &fcol, &berr, &ferr, len))
            }
            ExprNode::Call(builtin, start, n) => {
                eval_builtin(self, builtin, self.arena.args(start, n), policy)
            }
            ExprNode::PathGet(base, start, n) => {
                let (v, err) = self.child(base, cap)?;
                for &(r, code) in err.entries() {
                    policy.record(r as usize, code)?;
                }
                let names = self
                    .arena
                    .path(start, n)
                    .iter()
                    .map(|&s| {
                        self.arena
                            .sym(s)
                            .ok_or(EngineError::InvalidPlan("SymId out of bounds"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                eval_path_get_names(&v, &err, &names, len, dialect, policy)
            }
            ExprNode::Case(start, pair_count, else_expr) => eval_case_expr(
                self,
                self.arena.args(start, pair_count * 2),
                else_expr,
                policy,
            ),
            ExprNode::IsDistinctFrom(lhs, rhs, negated) => {
                let ((l, le), (r, re)) = (self.child(lhs, cap)?, self.child(rhs, cap)?);
                let (key, cmp_mode) = (SortKey::asc(0), dialect.cmp_mode());
                eval_bool_rows(
                    len,
                    &mut policy,
                    |i| le.code_at(i).or_else(|| re.code_at(i)),
                    |i| {
                        let (ls, rs) = (l.slice_row_typed_scalar(i), r.slice_row_typed_scalar(i));
                        let eq = match (ls.is_null_or_absent(), rs.is_null_or_absent()) {
                            (true, true) => true,
                            (true, false) | (false, true) => false,
                            (false, false) => {
                                cmp_scalars(&ls, &rs, &key, cmp_mode) == Ordering::Equal
                            }
                        };
                        eq == negated
                    },
                )
            }
            ExprNode::Interval(_) => Ok(null_const_col(len)),
            ExprNode::Param(_) => Err(EngineError::InvalidPlan("unbound query parameter")),
            ExprNode::OuterCol(..) | ExprNode::Subquery(_) => Err(EngineError::InvalidPlan(
                "correlated subquery must be decorrelated before execution",
            )),
        }
    }
}

#[cfg(feature = "engine-peg")]
fn compile_regex_spec(
    spec: &str,
) -> Result<crate::engine::auto::regex::CompiledRegex, EngineError> {
    let (flags, pat) = BinaryOp::decode_regex_spec(spec)
        .ok_or(EngineError::InvalidPlan("invalid regex match spec"))?;
    let opts = crate::engine::auto::regex::RegexOptions {
        unicode: (flags & BinaryOp::REGEX_FLAG_UNICODE) != 0,
        case_insensitive: (flags & BinaryOp::REGEX_FLAG_CI) != 0,
        multi_line: false,
        dot_matches_new_line: (flags & BinaryOp::REGEX_FLAG_DOT_ALL) != 0,
        ..crate::engine::auto::regex::RegexOptions::default()
    };
    crate::engine::auto::regex::CompiledRegex::compile(pat, &opts)
        .map_err(|_| EngineError::InvalidPlan("regex compile error"))
}

#[cfg(feature = "engine-peg")]
fn col_row_utf8_bytes<'a>(col: &'a ColumnVector<'_>, row: usize) -> Option<&'a [u8]> {
    match &col.data {
        ColumnData::StringView { views, buffers }
            if matches!(base_logical_type(&col.logical_type), LogicalType::Utf8) =>
        {
            Some(views[row].as_bytes(buffers.as_slice()))
        }
        ColumnData::Constant {
            value: ScalarValue::Utf8(s),
            ..
        } => Some(s.as_bytes()),
        ColumnData::Dictionary { keys, values } => col_row_utf8_bytes(values, keys.get(row)),
        ColumnData::Variant(vc) => match vc.value_ref(row) {
            Some(VariantRef::Str(b)) => Some(b),
            _ => None,
        },
        _ => None,
    }
}

#[cfg(feature = "engine-peg")]
#[allow(clippy::too_many_arguments)]
fn eval_regex_match<'src>(
    lhs: &ColumnVector<'_>,
    l_err: &ErrorMask,
    rhs: &ColumnVector<'_>,
    r_err: &ErrorMask,
    len: usize,
    dialect: EvalDialect,
    mut policy: ErrorPolicy<'_>,
) -> Result<ColumnVector<'src>, EngineError> {
    let spec = match &rhs.data {
        ColumnData::Constant {
            value: ScalarValue::Utf8(s),
            ..
        } if !r_err.any_error() => s.as_str(),
        _ => return Err(EngineError::InvalidPlan("regex pattern must be a constant")),
    };
    let compiled = compile_regex_spec(spec)?;
    let mut scratch = compiled.new_scratch();
    let (mut out, mut val_bm, mut abs_bm) = (Vec::with_capacity(len), None, None);
    for i in 0..len {
        if let Some(code) = l_err.code_at(i).or_else(|| r_err.code_at(i)) {
            policy.record(i, code)?;
            mark_null(&mut val_bm, len, i);
            out.push(0);
            continue;
        }
        match col_row_kind(lhs, i) {
            RowKind::Valid => {
                if let Some(bytes) = col_row_utf8_bytes(lhs, i) {
                    out.push(u8::from(compiled.is_match(bytes, &mut scratch)));
                } else {
                    policy.record(i, EvalErrorCode::TypeMismatch)?;
                    mark_null(&mut val_bm, len, i);
                    out.push(0);
                }
            }
            RowKind::Null | RowKind::Absent if dialect == EvalDialect::Jq2vl => {
                policy.record(i, EvalErrorCode::TypeMismatch)?;
                mark_null(&mut val_bm, len, i);
                out.push(0);
            }
            RowKind::Absent => {
                if dialect == EvalDialect::Sq {
                    policy.record(i, EvalErrorCode::AbsentInStrictOp)?;
                    mark_absent(&mut abs_bm, len, i);
                }
                mark_null(&mut val_bm, len, i);
                out.push(0);
            }
            RowKind::Null => {
                mark_null(&mut val_bm, len, i);
                out.push(0);
            }
        }
    }
    Ok(ColumnVector::with_validity_and_absent(
        LogicalType::Bool,
        ColumnData::FlatBool(out),
        val_bm,
        abs_bm,
    ))
}

#[cfg(not(feature = "engine-peg"))]
#[allow(clippy::too_many_arguments)]
fn eval_regex_match<'src>(
    _: &ColumnVector<'_>,
    _: &ErrorMask,
    _: &ColumnVector<'_>,
    _: &ErrorMask,
    _: usize,
    _: EvalDialect,
    _: ErrorPolicy<'_>,
) -> Result<ColumnVector<'src>, EngineError> {
    Err(EngineError::InvalidPlan(
        "regex match requires the `engine-peg` crate feature",
    ))
}

fn splice_try_catch<'src>(
    body: &ColumnVector<'src>,
    fallback: &ColumnVector<'src>,
    body_err: &ErrorMask,
    fb_err: &ErrorMask,
    len: usize,
) -> ColumnVector<'src> {
    let (b_flat, f_flat) = (
        materialize_flat_if_needed(body, len),
        materialize_flat_if_needed(fallback, len),
    );
    macro_rules! splice_slice {
        ($ba:expr, $fa:expr, $zero:expr, $wrap:expr) => {{
            let (mut val_bm, mut abs_bm) = (None, None);
            let out = (0..len)
                .map(|i| {
                    let (src, err, val) = if body_err.is_error(i) {
                        (&f_flat, fb_err.is_error(i), $fa[i])
                    } else {
                        (&b_flat, false, $ba[i])
                    };
                    if record_row_validity(src, i, err, len, &mut val_bm, &mut abs_bm) {
                        val
                    } else {
                        $zero
                    }
                })
                .collect();
            return ColumnVector::with_validity_and_absent(
                b_flat.logical_type.clone(),
                $wrap(out),
                val_bm,
                abs_bm,
            );
        }};
    }
    if b_flat.logical_type == f_flat.logical_type {
        macro_rules! splice_flat_arms {
            ($($var:ident : $z:expr),+) => {
                match (&b_flat.data, &f_flat.data) {
                    $((ColumnData::$var(ba), ColumnData::$var(fa)) => splice_slice!(ba, fa, $z, ColumnData::$var),)+
                    (
                        ColumnData::StringView { views: ba, buffers: b_bufs },
                        ColumnData::StringView { views: fa, buffers: f_bufs },
                    ) => {
                        let mut buffers = b_bufs.clone();
                        let f_base = StringView::merge_buffer_lists(&mut buffers, f_bufs);
                        let sfa: Vec<StringView> = fa.iter().map(|&sv| sv.shift_buf_idx(f_base)).collect();
                        splice_slice!(ba, sfa, StringView::EMPTY, |views| ColumnData::StringView { views, buffers });
                    }
                    _ => {}
                }
            };
        }
        splice_flat_arms!(FlatI32: 0, FlatI64: 0, FlatU64: 0, FlatI128: 0, FlatF64: 0.0, FlatBool: 0);
    }

    if body_err.entries().len() == len {
        let mut out = f_flat;
        for &(r, _) in fb_err.entries() {
            out.set_null(r as usize);
        }
        return out;
    }

    let (mut vc, mut owned, mut extra_bufs, mut scratch, mut val_bm, mut abs_bm) = (
        VariantColumn::with_capacity(len),
        Vec::new(),
        BufferBackingList::Empty,
        Vec::with_capacity(32),
        None,
        None,
    );
    for i in 0..len {
        let (src, err) = if body_err.is_error(i) {
            (&f_flat, fb_err.is_error(i))
        } else {
            (&b_flat, false)
        };
        if !record_row_validity(src, i, err, len, &mut val_bm, &mut abs_bm)
            || push_col_row_as_variant(&mut vc, src, i, &mut owned, &mut extra_bufs, &mut scratch)
                .is_err()
        {
            vc.push_null_row();
        }
    }
    let _ = flush_arena_chunk(&mut owned, &mut extra_bufs, None);
    vc.buffers = extra_bufs.into_owned();
    ColumnVector::with_validity_and_absent(
        LogicalType::Variant,
        ColumnData::Variant(Box::new(vc)),
        val_bm,
        abs_bm,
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

fn eval_logic_chunks<'src>(
    len: usize,
    mut f: impl FnMut(usize, usize, u64) -> Result<(u64, u64), EngineError>,
) -> Result<ColumnVector<'src>, EngineError> {
    let (mut out, mut val_bm, mut start) = (Vec::with_capacity(len), None, 0);
    while start < len {
        let count = (len - start).min(64);
        let mask = if count == 64 { !0 } else { (1u64 << count) - 1 };
        let (out_t, null_mask) = f(start, count, mask)?;
        for lane in 0..count {
            let bit = 1u64 << lane;
            if (null_mask & bit) != 0 {
                out.push(0);
                mark_null(&mut val_bm, len, start + lane);
            } else {
                out.push(u8::from((out_t & bit) != 0));
            }
        }
        start += count;
    }
    Ok(ColumnVector::with_validity(
        LogicalType::Bool,
        ColumnData::FlatBool(out),
        val_bm,
    ))
}

fn eval_bool_rows<'src>(
    len: usize,
    policy: &mut ErrorPolicy<'_>,
    mut err_at: impl FnMut(usize) -> Option<EvalErrorCode>,
    mut f: impl FnMut(usize) -> bool,
) -> Result<ColumnVector<'src>, EngineError> {
    let (mut out, mut val_bm) = (Vec::with_capacity(len), None);
    for i in 0..len {
        if let Some(code) = err_at(i) {
            policy.record(i, code)?;
            out.push(0);
            mark_null(&mut val_bm, len, i);
        } else {
            out.push(u8::from(f(i)));
        }
    }
    Ok(ColumnVector::with_validity(
        LogicalType::Bool,
        ColumnData::FlatBool(out),
        val_bm,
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
        return arith::eval_unary_neg(arg, arg_err, len, dialect, policy);
    }
    let logic = dialect.config().logic;
    if op == UnaryOp::Not {
        return eval_logic_chunks(len, |start, count, mask| {
            let (lp, em) =
                decode_logic_chunk(arg, arg_err, start, count, mask, dialect, &mut policy)?;
            let r = lp.not_for(logic);
            Ok((
                r.to_truthy_mask(),
                if logic == LogicMode::Sql3vl {
                    (!r.k & mask) | em
                } else {
                    em
                },
            ))
        });
    }
    eval_bool_rows(
        len,
        &mut policy,
        |i| arg_err.code_at(i),
        |i| {
            let rk = col_row_kind(arg, i);
            match op {
                UnaryOp::IsPresent => rk != RowKind::Absent,
                UnaryOp::IsNull => {
                    rk == RowKind::Null || (logic != LogicMode::Sq4vl && rk == RowKind::Absent)
                }
                UnaryOp::IsNotNull => rk == RowKind::Valid,
                UnaryOp::Neg | UnaryOp::Not => unreachable!(),
            }
        },
    )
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
    let logic = dialect.config().logic;
    let is_and = op == BinaryOp::And;
    eval_logic_chunks(len, |start, count, mask| {
        let (lp, l_em) = decode_logic_chunk(lhs, l_err, start, count, mask, dialect, &mut policy)?;
        let dom_mask = if is_and {
            match logic {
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
        Ok((
            res.to_truthy_mask(),
            if logic == LogicMode::Sql3vl {
                (!res.k & mask) | err_mask
            } else {
                err_mask
            },
        ))
    })
}

fn eval_case_expr<'src>(
    env: &EvalEnv<'_, 'src>,
    pairs: &[ExprId],
    else_expr: Option<ExprId>,
    mut policy: ErrorPolicy<'_>,
) -> Result<ColumnVector<'src>, EngineError> {
    let mut conds = Vec::with_capacity(pairs.len() / 2);
    let mut vals = Vec::with_capacity(pairs.len() / 2 + 1);
    for ch in pairs.chunks_exact(2) {
        conds.push(env.child(ch[0], true)?);
        vals.push(env.child(ch[1], true)?);
    }
    let else_eval = else_expr.map(|id| env.child(id, true)).transpose()?;
    let val_types: Vec<LogicalType> = vals
        .iter()
        .chain(else_eval.iter())
        .map(|(c, _)| c.logical_type.clone())
        .collect();
    let out_ty = super::stdlib::common_type(&val_types);
    let mut out = Vec::with_capacity(env.len);
    for row in 0..env.len {
        let mut branch: Option<&(ColumnVector<'src>, ErrorMask)> = None;
        let mut cond_errored = false;
        for (i, (ccol, cerr)) in conds.iter().enumerate() {
            if let Some(code) = cerr.code_at(row) {
                policy.record(row, code)?;
                cond_errored = true;
                break;
            }
            if ccol.is_valid(row) && col_as_bool(ccol, row, env.dialect)? {
                branch = Some(&vals[i]);
                break;
            }
        }
        out.push(if cond_errored {
            ScalarValue::Null
        } else if let Some((col, err)) = branch.or(else_eval.as_ref()) {
            if let Some(code) = err.code_at(row) {
                policy.record(row, code)?;
                ScalarValue::Null
            } else {
                col.slice_row_typed_scalar(row)
            }
        } else {
            ScalarValue::Null
        });
    }
    super::stdlib::scalars_to_column(out_ty, &out)
}

fn eval_builtin<'src>(
    env: &EvalEnv<'_, 'src>,
    builtin: BuiltinId,
    args: &[ExprId],
    mut policy: ErrorPolicy<'_>,
) -> Result<ColumnVector<'src>, EngineError> {
    let (len, cap) = (env.len, matches!(policy, ErrorPolicy::Capture(_)));
    if matches!(builtin, BuiltinId::Coalesce | BuiltinId::IfNull) {
        if args.is_empty() || (builtin == BuiltinId::IfNull && args.len() != 2) {
            return Err(EngineError::InvalidPlan("invalid coalesce argument count"));
        }
        let (mut acc, mut acc_err) = env.child(args[0], cap)?;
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
            let (next, next_err) = env.child(id, true)?;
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

    let (mut eval_cols, mut arg_errs, mut intervals) = (
        Vec::with_capacity(args.len()),
        Vec::with_capacity(args.len()),
        Vec::with_capacity(args.len()),
    );
    for &arg_id in args {
        let iv = match env.arena.node(arg_id) {
            Some(ExprNode::Interval(idx)) => env.arena.interval(idx),
            _ => None,
        };
        intervals.push(iv);
        let (col, err) = if iv.is_some() {
            (null_const_col(len), ErrorMask::new(len))
        } else {
            env.child(arg_id, cap)?
        };
        eval_cols.push(col);
        arg_errs.push(err);
    }
    if !eval_cols.is_empty() && arg_errs.iter().all(|e| !e.any_error()) {
        let mut dict_idx: Option<usize> = None;
        let mut all_others_const = true;
        let mut other_has_absent = false;
        for (i, col) in eval_cols.iter().enumerate() {
            if intervals[i].is_some() {
                continue;
            }
            if peelable_dict(col, &arg_errs[i], len).is_some() {
                if dict_idx.is_some() {
                    all_others_const = false;
                    break;
                }
                dict_idx = Some(i);
            } else if is_uniform_const(col) {
                if matches!(
                    &col.data,
                    ColumnData::Constant {
                        value: ScalarValue::Absent,
                        ..
                    }
                ) {
                    other_has_absent = true;
                }
            } else {
                all_others_const = false;
                break;
            }
        }
        if all_others_const
            && let Some(di) = dict_idx
            && let Some((keys, values)) = peelable_dict(&eval_cols[di], &arg_errs[di], len)
        {
            let dict_col = &eval_cols[di];
            let valid_ok = dict_col.is_fast_all_valid()
                || (!dict_col.has_absent()
                    && builtin_propagates_null(builtin)
                    && (env.dialect != EvalDialect::Sq || !other_has_absent));
            if valid_ok {
                let dlen = values.len();
                let mut peeled_cols = Vec::with_capacity(eval_cols.len());
                let mut peeled_errs = Vec::with_capacity(eval_cols.len());
                for (i, col) in eval_cols.iter().enumerate() {
                    peeled_errs.push(ErrorMask::new(dlen));
                    if i == di {
                        peeled_cols.push((**values).clone());
                    } else if intervals[i].is_some() {
                        peeled_cols.push(null_const_col(dlen));
                    } else {
                        peeled_cols.push(resize_const_col(col, dlen));
                    }
                }
                let peeled_ctx = super::stdlib::EvalContext {
                    dialect: env.dialect,
                    row_count: dlen,
                    arg_errors: &peeled_errs,
                    intervals: &intervals,
                };
                let mut de = ErrorMask::new(dlen);
                if let Ok(dict_out) = super::stdlib::dispatch_builtin(
                    builtin,
                    &peeled_cols,
                    &peeled_ctx,
                    &mut ErrorPolicy::Capture(&mut de),
                ) {
                    return finish_peeled_dict(
                        dict_col,
                        keys,
                        dict_out,
                        &de,
                        len,
                        env.dialect != EvalDialect::Sql3vl,
                        &mut policy,
                    );
                }
            }
        }
    }

    let ctx = super::stdlib::EvalContext {
        dialect: env.dialect,
        row_count: len,
        arg_errors: &arg_errs,
        intervals: &intervals,
    };
    super::stdlib::dispatch_builtin(builtin, &eval_cols, &ctx, &mut policy)
}

fn eval_variant_raw_path<'a>(meta: &'a [u8], raw: &'a [u8], names: &[&str]) -> Option<&'a [u8]> {
    names
        .iter()
        .try_fold(raw, |bytes, &name| match VariantRef::decode(meta, bytes) {
            Some(VariantRef::Object(o)) => o.get_raw_by_key(name.as_bytes()),
            _ => None,
        })
        .filter(|r| !r.is_empty())
}

fn eval_scalar_path(mut cur: &ScalarValue, names: &[&str], missing: &ScalarValue) -> ScalarValue {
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
                return ScalarValue::variant(meta, found);
            }
            _ => return missing.clone(),
        }
    }
    cur.clone()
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
    let finish = |mut out: ColumnVector<'src>, outer: &[ValidityBitmap]| {
        if !outer.is_empty() || base_err.any_error() {
            let (mut vbm, mut abm) = (out.validity().cloned(), out.absent().cloned().map(Box::new));
            for bm in outer {
                for i in 0..len {
                    if !bm.is_valid(i) {
                        mark_null(&mut vbm, len, i);
                        if dialect == EvalDialect::Sq && !base_err.is_error(i) {
                            mark_absent(&mut abm, len, i);
                        }
                    }
                }
            }
            for &(r, _) in base_err.entries() {
                mark_null(&mut vbm, len, r as usize);
                if let Some(ab) = abm.as_mut() {
                    ab.set_null(r as usize);
                }
            }
            out.set_validity_and_absent(vbm, abm);
        }
        Ok(out)
    };
    if names.is_empty() {
        return finish(base.clone(), &[]);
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
        let key_bits = keys.key_bits();
        let out = ColumnVector::new(
            LogicalType::Dict {
                key_bits,
                value_type: Box::new(sub.logical_type.clone()),
            },
            ColumnData::Dictionary {
                keys: keys.clone(),
                values: Arc::new(sub),
            },
        );
        return finish(out, base.validity().map_or(&[], core::slice::from_ref));
    }
    let flat = materialize_flat_if_needed(base, len);
    match &flat.data {
        ColumnData::Constant { value, .. }
            if matches!(value, ScalarValue::Struct(_) | ScalarValue::Variant(_)) =>
        {
            finish(
                const_col_for_scalar(eval_scalar_path(value, names, &missing), len),
                flat.validity().map_or(&[], core::slice::from_ref),
            )
        }
        ColumnData::Constant { value, .. } if value.is_null_or_absent() => {
            finish(const_col_for_scalar(missing, len), &[])
        }
        _ if matches!(flat.logical_type, LogicalType::Null) => {
            finish(const_col_for_scalar(missing, len), &[])
        }
        ColumnData::Struct { .. } => {
            let (mut cur, mut outer, mut tail) = (&flat, Vec::new(), None);
            for (step, &name) in names.iter().enumerate() {
                outer.extend(cur.validity().cloned());
                match &cur.data {
                    ColumnData::Struct { fields, .. } => {
                        match fields.iter().find(|(k, _)| k.as_ref() == name) {
                            Some((_, next)) => cur = next,
                            None => return finish(const_col_for_scalar(missing, len), &[]),
                        }
                    }
                    ColumnData::Variant(_)
                    | ColumnData::Dictionary { .. }
                    | ColumnData::Constant {
                        value: ScalarValue::Variant(_) | ScalarValue::Struct(_),
                        ..
                    } => {
                        tail = Some(step);
                        break;
                    }
                    _ => return finish(const_col_for_scalar(missing, len), &[]),
                }
            }
            let out = match tail {
                Some(s) => eval_path_get_names(
                    cur,
                    &ErrorMask::new(len),
                    &names[s..],
                    len,
                    dialect,
                    policy,
                )?,
                None => cur.clone(),
            };
            finish(out, &outer)
        }
        ColumnData::Variant(vc) => {
            let (mut out_vc, mut owned, mut buffers, mut val_bm, mut abs_bm) = (
                VariantColumn::with_capacity(len),
                Vec::new(),
                BufferBackingList::Empty,
                None,
                None,
            );
            for i in 0..len {
                let found = (!base_err.is_error(i) && col_row_kind(&flat, i) == RowKind::Valid)
                    .then(|| {
                        eval_variant_raw_path(vc.meta_for_row(i), vc.raw_value(i), names)
                            .map(|r| (vc.meta_for_row(i), r))
                    })
                    .flatten();
                if let Some((meta, raw)) = found {
                    out_vc.metadata.push_row_meta(i, meta);
                    out_vc
                        .values
                        .push(append_arena_view(raw, &mut owned, &mut buffers, None)?);
                } else {
                    out_vc.push_null_row();
                    mark_null(&mut val_bm, len, i);
                    if dialect == EvalDialect::Sq && !base_err.is_error(i) {
                        mark_absent(&mut abs_bm, len, i);
                    }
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
        _ => {
            policy.record_all(len, EvalErrorCode::TypeMismatch)?;
            Ok(null_const_col(len))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::columnar::TimeUnit;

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

        let out_ff = eval_expr_arena(&batch, &arena, coal, EvalDialect::Sql3vl).unwrap();
        assert_eq!(out_ff.slice_row_scalar(0), ScalarValue::Int64(42));
        assert_eq!(out_ff.slice_row_scalar(1), ScalarValue::Int64(5));

        let (out_cap, err_cap) =
            eval_expr_arena_capturing(&batch, &arena, coal, EvalDialect::Sql3vl).unwrap();
        assert!(!err_cap.any_error());
        assert_eq!(out_cap.slice_row_scalar(0), ScalarValue::Int64(42));
        assert_eq!(out_cap.slice_row_scalar(1), ScalarValue::Int64(5));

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

    #[test]
    fn cast_timestamp_and_date_respects_source_and_target_time_unit() {
        let day_ms: i64 = 86_400_000;
        let day_ns: i64 = 86_400_000_000_000;
        let ts_ms = LogicalType::Timestamp64 {
            unit: TimeUnit::Millisecond,
            tz_id: 0,
        };
        let ts_us = LogicalType::Timestamp64 {
            unit: TimeUnit::Microsecond,
            tz_id: 0,
        };
        let ts_ns = LogicalType::Timestamp64 {
            unit: TimeUnit::Nanosecond,
            tz_id: 0,
        };
        let ts_s = LogicalType::Timestamp64 {
            unit: TimeUnit::Second,
            tz_id: 0,
        };
        let batch = VectorBatch {
            columns: vec![
                ColumnVector::new(ts_ms, ColumnData::FlatI64(vec![2 * day_ms + 500, -1])),
                ColumnVector::new(ts_ns.clone(), ColumnData::FlatI64(vec![3 * day_ns, 1_500])),
                ColumnVector::new(LogicalType::Date32, ColumnData::FlatI32(vec![1, -1])),
                ColumnVector::new(
                    LogicalType::Utf8,
                    ColumnData::StringView {
                        views: vec![
                            StringView::new_inline(b"1970-01-02"),
                            StringView::new_inline(b"1970-01-01"),
                        ],
                        buffers: BufferBackingList::Empty,
                    },
                ),
            ],
            sel: None,
            raw_len: 2,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };

        // CAST(ts_millis AS DATE): 2 days + 500ms -> day 2; -1ms (1969-12-31 23:59:59.999) -> day -1.
        let as_date = eval_expr(
            &batch,
            &Expr::cast(Expr::col(0), LogicalType::Date32),
            EvalDialect::Sql3vl,
        )
        .unwrap();
        assert_eq!(as_date.slice_row_typed_scalar(0), ScalarValue::Date32(2));
        assert_eq!(as_date.slice_row_typed_scalar(1), ScalarValue::Date32(-1));

        // CAST(ts_nanos AS TIMESTAMP(us)): divides by 1000.
        let ns_to_us = eval_expr(
            &batch,
            &Expr::cast(Expr::col(1), ts_us.clone()),
            EvalDialect::Sql3vl,
        )
        .unwrap();
        assert_eq!(
            ns_to_us.slice_row_typed_scalar(0),
            ScalarValue::Timestamp64 {
                ticks: 3 * 86_400_000_000,
                unit: TimeUnit::Microsecond,
                tz_id: 0,
            }
        );
        assert_eq!(
            ns_to_us.slice_row_typed_scalar(1),
            ScalarValue::Timestamp64 {
                ticks: 1,
                unit: TimeUnit::Microsecond,
                tz_id: 0,
            }
        );

        // CAST(Date32 AS TIMESTAMP(s)) and CAST(Utf8 AS TIMESTAMP(ms)).
        let d_to_s =
            eval_expr(&batch, &Expr::cast(Expr::col(2), ts_s), EvalDialect::Sql3vl).unwrap();
        assert_eq!(
            d_to_s.slice_row_typed_scalar(0),
            ScalarValue::Timestamp64 {
                ticks: 86_400,
                unit: TimeUnit::Second,
                tz_id: 0,
            }
        );
        assert_eq!(
            d_to_s.slice_row_typed_scalar(1),
            ScalarValue::Timestamp64 {
                ticks: -86_400,
                unit: TimeUnit::Second,
                tz_id: 0,
            }
        );

        let str_to_ms = eval_expr(
            &batch,
            &Expr::cast(
                Expr::col(3),
                LogicalType::Timestamp64 {
                    unit: TimeUnit::Millisecond,
                    tz_id: 0,
                },
            ),
            EvalDialect::Sql3vl,
        )
        .unwrap();
        assert_eq!(
            str_to_ms.slice_row_typed_scalar(0),
            ScalarValue::Timestamp64 {
                ticks: 86_400_000,
                unit: TimeUnit::Millisecond,
                tz_id: 0,
            }
        );
    }

    #[test]
    fn decimal_add_sub_preserves_and_rescales_scale_and_filters_accurately() {
        let dec10_2 = LogicalType::Decimal {
            precision: 10,
            scale: 2,
        };
        let dec10_3 = LogicalType::Decimal {
            precision: 10,
            scale: 3,
        };
        let mut batch = VectorBatch {
            columns: vec![
                ColumnVector::new(dec10_2.clone(), ColumnData::FlatI128(vec![1050, 1950])),
                ColumnVector::new(dec10_2.clone(), ColumnData::FlatI128(vec![125, 125])),
                ColumnVector::new(dec10_3, ColumnData::FlatI128(vec![1255, 500])),
            ],
            sel: None,
            raw_len: 2,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };

        // CAST('10.50' AS DECIMAL(10,2)) + CAST('1.25' AS DECIMAL(10,2)) == 11.75 (Decimal(11,2)).
        let sum = eval_expr(
            &batch,
            &Expr::binary(
                BinaryOp::Add,
                Expr::cast(
                    Expr::lit(ScalarValue::Utf8(alloc::string::String::from("10.50"))),
                    dec10_2.clone(),
                ),
                Expr::cast(
                    Expr::lit(ScalarValue::Utf8(alloc::string::String::from("1.25"))),
                    dec10_2,
                ),
            ),
            EvalDialect::Sql3vl,
        )
        .unwrap();
        assert_eq!(
            sum.logical_type,
            LogicalType::Decimal {
                precision: 11,
                scale: 2,
            }
        );
        assert_eq!(
            sum.slice_row_typed_scalar(0),
            ScalarValue::Decimal128 {
                value: 1175,
                precision: 11,
                scale: 2,
            }
        );

        // Mixed-scale Decimal(10, 2) + Decimal(10, 3): 10.50 + 1.255 = 11.755 (Decimal(12, 3)).
        let mixed = eval_expr(
            &batch,
            &Expr::binary(BinaryOp::Add, Expr::col(0), Expr::col(2)),
            EvalDialect::Sql3vl,
        )
        .unwrap();
        assert_eq!(
            mixed.logical_type,
            LogicalType::Decimal {
                precision: 12,
                scale: 3,
            }
        );
        assert_eq!(
            mixed.slice_row_typed_scalar(0),
            ScalarValue::Decimal128 {
                value: 11_755,
                precision: 12,
                scale: 3,
            }
        );

        // WHERE price + tax > 20: row 0 (11.75) filtered out, row 1 (20.75) kept!
        let mut scratch = Vec::new();
        apply_filter(
            &mut batch,
            &Expr::binary(
                BinaryOp::Gt,
                Expr::binary(BinaryOp::Add, Expr::col(0), Expr::col(1)),
                Expr::lit(ScalarValue::Int64(20)),
            ),
            EvalDialect::Sql3vl,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(batch.len(), 1);
        let phys = batch.sel.as_ref().map_or(0, |s| s[0] as usize);
        assert_eq!(
            batch.columns[0].slice_row_typed_scalar(phys),
            ScalarValue::Decimal128 {
                value: 1950,
                precision: 10,
                scale: 2,
            }
        );
    }

    #[test]
    fn peel_dict_ignores_unreferenced_errors_and_matches_flat_eval() {
        use crate::model::columnar::BufferBacking;

        // Dictionary has 4 entries (index 3 is unreferenced `"bad_int"` and `0` divisor);
        // batch has 24 rows (> 2 * 4) so peeling engages.
        let mut arena_bytes = Vec::new();
        let mut views = Vec::new();
        for s in ["  Alpha_01  ", "Beta_02", "GAMMA_03", "not_a_number"] {
            let off = arena_bytes.len() as u32;
            arena_bytes.extend_from_slice(s.as_bytes());
            let sv = StringView::try_new_inline(s.as_bytes())
                .unwrap_or_else(|| StringView::new_outline(s.as_bytes(), 0, off));
            views.push(sv);
        }
        let str_vals = Arc::new(ColumnVector::new(
            LogicalType::Utf8,
            ColumnData::StringView {
                views,
                buffers: BufferBackingList::One(BufferBacking::from_vec(arena_bytes)),
            },
        ));
        let num_str_vals = Arc::new(ColumnVector::new(
            LogicalType::Utf8,
            ColumnData::StringView {
                views: vec![
                    StringView::new_inline(b"10"),
                    StringView::new_inline(b"20"),
                    StringView::new_inline(b"30"),
                    StringView::new_inline(b"not_an_int"),
                ],
                buffers: BufferBackingList::Empty,
            },
        ));
        // Entry 3 is 0 (div-by-zero) and entry 2 is i64::MIN (neg overflow), unreferenced!
        let int_vals = Arc::new(ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(vec![2, 5, i64::MIN, 0]),
        ));

        let n = 24usize;
        // Only reference dict codes 0 and 1 on valid rows; put code 3 on NULL rows to ensure
        // outer-null rows never inspect or fail on their dummy dictionary index.
        let mut str_keys = Vec::with_capacity(n);
        let mut int_keys = Vec::with_capacity(n);
        let mut bm = ValidityBitmap::all_valid(n);
        for i in 0..n {
            if i % 6 == 5 {
                bm.set_null(i);
                str_keys.push(3u16); // points at "not_a_number" / "not_an_int"
                int_keys.push(3u16); // points at 0
            } else {
                str_keys.push((i % 3) as u16);
                int_keys.push((i % 2) as u16);
            }
        }
        let mk_dict =
            |keys: Vec<u16>, vals: Arc<ColumnVector<'static>>, val: Option<ValidityBitmap>| {
                ColumnVector::with_validity(
                    LogicalType::Dict {
                        key_bits: 16,
                        value_type: Box::new(vals.logical_type.clone()),
                    },
                    ColumnData::Dictionary {
                        keys: DictKeys::U16(keys),
                        values: vals,
                    },
                    val,
                )
            };
        let dict_batch = VectorBatch {
            columns: vec![
                mk_dict(str_keys.clone(), str_vals, Some(bm.clone())),
                mk_dict(str_keys, num_str_vals, Some(bm.clone())),
                mk_dict(int_keys, int_vals, Some(bm)),
            ],
            sel: None,
            raw_len: n,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        // Materialized flat reference batch for exact row-by-row parity checks.
        let flat_batch = VectorBatch {
            columns: dict_batch
                .columns
                .iter()
                .map(|c| materialize_flat_if_needed(c, n))
                .collect(),
            sel: None,
            raw_len: n,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };

        let mut arena = ExprArena::new();
        let (c0, c1, c2) = (
            arena.col(crate::ir::ColId(0)),
            arena.col(crate::ir::ColId(1)),
            arena.col(crate::ir::ColId(2)),
        );
        let lower_c0 = arena.call(BuiltinId::Lower, &[c0]);
        let trim_c0 = arena.call(BuiltinId::Trim, &[c0]);
        let upper_trim = arena.call(BuiltinId::Upper, &[trim_c0]);
        let len_c0 = arena.call(BuiltinId::StrLen, &[c0]);
        let lit_like = arena.lower_expr(&Expr::lit(ScalarValue::Utf8("%beta%".into())));
        let ilike_c0 = arena.call(BuiltinId::ILike, &[c0, lit_like]);
        let lit_a = arena.lower_expr(&Expr::lit(ScalarValue::Utf8("  alpha_01  ".into())));
        let lit_b = arena.lower_expr(&Expr::lit(ScalarValue::Utf8("gamma_03".into())));
        let lower_eq = arena.binary(BinaryOp::Eq, lower_c0, lit_a);
        let lower_in = arena.in_list(lower_c0, &[lit_a, lit_b]);
        let cast_c1 = arena.cast(c1, LogicalType::Int64);
        let lit_10 = arena.lower_expr(&Expr::lit(ScalarValue::Int64(10)));
        let lit_25 = arena.lower_expr(&Expr::lit(ScalarValue::Int64(25)));
        let cast_between = arena.between(cast_c1, lit_10, lit_25, true, true);
        let div_100 = {
            let l100 = arena.lower_expr(&Expr::lit(ScalarValue::Int64(100)));
            arena.binary(BinaryOp::Div, l100, c2)
        };
        let neg_c2 = arena.unary(UnaryOp::Neg, c2);

        for expr in [
            lower_c0,
            upper_trim,
            len_c0,
            ilike_c0,
            lower_eq,
            lower_in,
            cast_c1,
            cast_between,
            div_100,
            neg_c2,
        ] {
            let got = eval_expr_arena(&dict_batch, &arena, expr, EvalDialect::Sql3vl).unwrap();
            let exp = eval_expr_arena(&flat_batch, &arena, expr, EvalDialect::Sql3vl).unwrap();
            assert_eq!(got.len(), exp.len());
            for r in 0..n {
                assert_eq!(
                    got.is_valid(r),
                    exp.is_valid(r),
                    "row {r} validity mismatch"
                );
                if exp.is_valid(r) {
                    assert_eq!(
                        got.slice_row_typed_scalar(r),
                        exp.slice_row_typed_scalar(r),
                        "row {r} value mismatch"
                    );
                }
            }
        }
        // Projections stay Dictionary-encoded while predicates materialize FlatBool.
        let low_out = eval_expr_arena(&dict_batch, &arena, lower_c0, EvalDialect::Sql3vl).unwrap();
        assert!(matches!(low_out.data, ColumnData::Dictionary { .. }));
        let eq_out = eval_expr_arena(&dict_batch, &arena, lower_eq, EvalDialect::Sql3vl).unwrap();
        assert!(matches!(eq_out.data, ColumnData::FlatBool(_)));

        // When a valid row DOES reference dict entry 3 ("not_an_int"), FailFast errors and
        // Capture records ONLY the referencing row(s).
        let mut bad_batch = dict_batch.clone();
        if let ColumnData::Dictionary {
            keys: DictKeys::U16(ks),
            ..
        } = &mut bad_batch.columns[1].data
        {
            ks[2] = 3; // row 2 is valid -> must fail!
        }
        assert!(eval_expr_arena(&bad_batch, &arena, cast_c1, EvalDialect::Sql3vl).is_err());
        let (cap_col, cap_err) =
            eval_expr_arena_capturing(&bad_batch, &arena, cast_c1, EvalDialect::Sql3vl).unwrap();
        assert_eq!(cap_err.entries(), &[(2, EvalErrorCode::InvalidCast)]);
        assert!(!cap_col.is_valid(2));
        assert_eq!(cap_col.slice_row_typed_scalar(0), ScalarValue::Int64(10));
    }

    #[test]
    fn peeled_dict_constant_filter_respects_outer_nulls() {
        // Dictionary values all satisfy the predicate (finish_peeled_dict emits Constant(Bool(true))
        // with validity = Some(outer_bm)), while outer rows 1 and 4 are NULL.
        let n = 6usize;
        let dict_vals = Arc::new(ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(vec![10, 20]),
        ));
        let mut bm = ValidityBitmap::all_valid(n);
        bm.set_null(1);
        bm.set_null(4);
        let dict_col = ColumnVector::with_validity(
            LogicalType::Dict {
                key_bits: 16,
                value_type: Box::new(LogicalType::Int64),
            },
            ColumnData::Dictionary {
                keys: DictKeys::U16(vec![0, 0, 1, 0, 1, 1]),
                values: dict_vals,
            },
            Some(bm),
        );
        // Builtin `ABS(col0) > 0` bypasses direct ScanPredicate fast path, peels the dict,
        // and produces a Constant(Bool(true)) with outer validity bitmap on `eval_expr`.
        // Also test direct `BinaryOp::Eq` on a peeled builtin returning a uniform constant.
        let mut arena = ExprArena::new();
        let c0 = arena.col(crate::ir::ColId(0));
        let zero = arena.lower_expr(&Expr::lit(ScalarValue::Int64(0)));
        let sign = arena.call(BuiltinId::Sign, &[c0]);
        let one = arena.lower_expr(&Expr::lit(ScalarValue::Int64(1)));
        let pred = arena.binary(BinaryOp::Eq, sign, one);
        let pred_gt = arena.binary(BinaryOp::Gt, sign, zero);

        for dialect in [EvalDialect::Sql3vl, EvalDialect::Jq2vl, EvalDialect::Sq] {
            for expr in [pred, pred_gt] {
                for use_sel in [false, true] {
                    let mut batch = VectorBatch {
                        columns: vec![dict_col.clone()],
                        sel: use_sel.then(|| vec![0, 1, 2, 3, 4, 5]),
                        raw_len: n,
                        batch_seq: 0,
                        batch_sub_seq: 0,
                        outlier_mask: None,
                        outlier_rows: None,
                    };
                    let mut flat_batch = VectorBatch {
                        columns: vec![materialize_flat_if_needed(&dict_col, n)],
                        sel: batch.sel.clone(),
                        raw_len: n,
                        batch_seq: 0,
                        batch_sub_seq: 0,
                        outlier_mask: None,
                        outlier_rows: None,
                    };
                    let mut scratch = Vec::new();
                    apply_filter_arena(&mut batch, &arena, expr, dialect, &mut scratch).unwrap();
                    apply_filter_arena(&mut flat_batch, &arena, expr, dialect, &mut scratch)
                        .unwrap();
                    assert_eq!(
                        batch.len(),
                        4,
                        "outer-NULL rows leaked under {dialect:?} (use_sel={use_sel})"
                    );
                    assert_eq!(batch.len(), flat_batch.len());
                    for r in 0..batch.len() {
                        let bp = batch.sel.as_ref().map_or(r, |s| s[r] as usize);
                        let fp = flat_batch.sel.as_ref().map_or(r, |s| s[r] as usize);
                        assert!(batch.columns[0].is_valid(bp));
                        assert_eq!(
                            batch.columns[0].slice_row_typed_scalar(bp),
                            flat_batch.columns[0].slice_row_typed_scalar(fp)
                        );
                    }
                }
            }
        }

        // Also test preserve_outliers path (`has_outliers() == true`) with Constant + outer NULLs.
        let mut outlier_mask = ValidityBitmap::all_null(n);
        outlier_mask.set_valid(0);
        let mut outlier_batch = VectorBatch {
            columns: vec![dict_col.clone()],
            sel: None,
            raw_len: n,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: Some(outlier_mask),
            outlier_rows: None,
        };
        let mut scratch = Vec::new();
        apply_filter_arena(
            &mut outlier_batch,
            &arena,
            pred,
            EvalDialect::Jq2vl,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(outlier_batch.len(), 4);
    }

    #[test]
    fn peeled_dict_builtin_falls_back_on_unreferenced_poison_entry() {
        let n = 24usize;
        let poison = "a".repeat(100_000);
        let dict_vals = Arc::new(
            crate::engine::stdlib::scalars_to_column(
                LogicalType::Utf8,
                &[
                    ScalarValue::Utf8("hi".into()),
                    ScalarValue::Utf8("ok".into()),
                    ScalarValue::Utf8("yo".into()),
                    ScalarValue::Utf8(poison),
                ],
            )
            .unwrap(),
        );
        // Only entries 0, 1, 2 are referenced; entry 3 ("a" * 100_000) is unreferenced.
        let keys: Vec<u16> = (0..n).map(|i| (i % 3) as u16).collect();
        let dict_col = ColumnVector::new(
            LogicalType::Dict {
                key_bits: 16,
                value_type: Box::new(LogicalType::Utf8),
            },
            ColumnData::Dictionary {
                keys: DictKeys::U16(keys),
                values: dict_vals,
            },
        );
        let dict_batch = VectorBatch {
            columns: vec![dict_col.clone()],
            sel: None,
            raw_len: n,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        let flat_batch = VectorBatch {
            columns: vec![materialize_flat_if_needed(&dict_col, n)],
            sel: None,
            raw_len: n,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        let mut arena = ExprArena::new();
        let c0 = arena.col(crate::ir::ColId(0));
        let pat = arena.lower_expr(&Expr::lit(ScalarValue::Utf8("a".into())));
        let rep = arena.lower_expr(&Expr::lit(ScalarValue::Utf8("b".repeat(100_000))));
        let replace_expr = arena.call(BuiltinId::Replace, &[c0, pat, rep]);

        let got = eval_expr_arena(&dict_batch, &arena, replace_expr, EvalDialect::Sql3vl)
            .expect("unreferenced poison dict entry must not fail batch");
        let exp = eval_expr_arena(&flat_batch, &arena, replace_expr, EvalDialect::Sql3vl).unwrap();
        assert_eq!(got.len(), exp.len());
        for r in 0..n {
            assert_eq!(got.slice_row_typed_scalar(r), exp.slice_row_typed_scalar(r));
        }

        // If a referenced row actually points at entry 3, OOM must still be returned.
        let mut bad_batch = dict_batch;
        if let ColumnData::Dictionary {
            keys: DictKeys::U16(ks),
            ..
        } = &mut bad_batch.columns[0].data
        {
            ks[0] = 3;
        }
        assert_eq!(
            eval_expr_arena(&bad_batch, &arena, replace_expr, EvalDialect::Sql3vl).unwrap_err(),
            EngineError::OutOfMemory
        );
    }
}
