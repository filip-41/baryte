//! Vectorized arithmetic, unary negation, UTF-8 concatenation, and variant arithmetic.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::ir::{BinaryOp, ErrorMode, EvalDialect, LogicMode, NumMode};
use crate::model::columnar::{
    BufferBackingList, ColumnData, ColumnVector, LogicalType, ScalarValue, StringView,
    VARIANT_EMPTY_METADATA, ValidityBitmap, VariantColumn, VariantRef, variant_enc,
};

use super::super::EngineError;
use super::super::eval_ops::{VariantNum, decode_variant_num};
use super::super::row_store::{append_arena_view, flush_arena_chunk};
use super::super::stdlib::mark_null;
use super::{
    ErrorMask, ErrorPolicy, EvalErrorCode, NumKind, RowKind, base_logical_type,
    cmp::eval_cmp_vectors, col_row_as_variant_ref, col_row_kind, combine_binary_validity,
    materialize_flat_if_needed, null_const_col, num_kind, promote_num, propagate_arg_errors,
    push_col_row_as_variant, row_bytes, to_num_vec,
};

/// Computes the widened `(precision, scale, lhs_scale, rhs_scale)` for decimal `Add`/`Sub` when
/// at least one operand is [`LogicalType::Decimal`] and the other is `Decimal` or an integer type.
#[inline]
pub(crate) fn decimal_add_sub_type(lt: &LogicalType, rt: &LogicalType) -> Option<(u8, i8, i8, i8)> {
    let as_dec = |t: &LogicalType| match t {
        LogicalType::Decimal { precision, scale } => Some((*precision, *scale, true)),
        LogicalType::Int32 => Some((10, 0, false)),
        LogicalType::Int64 => Some((19, 0, false)),
        LogicalType::UInt64 => Some((20, 0, false)),
        _ => None,
    };
    let ((p1, s1, d1), (p2, s2, d2)) = (as_dec(lt)?, as_dec(rt)?);
    if !d1 && !d2 {
        return None;
    }
    let out_scale = s1.max(s2);
    let int_d = (i16::from(p1) - i16::from(s1)).max(i16::from(p2) - i16::from(s2));
    Some((
        (int_d + i16::from(out_scale) + 1).clamp(1, 38) as u8,
        out_scale,
        s1,
        s2,
    ))
}

struct BinCtx<'a, 'b, 'src> {
    l: &'a ColumnVector<'src>,
    r: &'a ColumnVector<'src>,
    len: usize,
    dialect: EvalDialect,
    val_bm: Option<ValidityBitmap>,
    abs_bm: Option<Box<ValidityBitmap>>,
    policy: &'a mut ErrorPolicy<'b>,
}

#[inline(always)]
fn eval_f64_pair(
    op: BinaryOp,
    a: f64,
    b: f64,
    dialect: EvalDialect,
) -> Result<Option<f64>, EvalErrorCode> {
    if matches!(op, BinaryOp::Div | BinaryOp::Mod) && b == 0.0 && dialect != EvalDialect::Sql3vl {
        return if dialect == EvalDialect::Jq2vl {
            Err(EvalErrorCode::DivisionByZero)
        } else {
            Ok(None)
        };
    }
    Ok(Some(match op {
        BinaryOp::Add => a + b,
        BinaryOp::Sub => a - b,
        BinaryOp::Mul => a * b,
        BinaryOp::Div => a / b,
        _ => a % b,
    }))
}

#[inline(always)]
fn eval_int_pair<T: IntArith>(
    op: BinaryOp,
    a: T,
    b: T,
    safe_div: bool,
) -> Result<Option<T>, EvalErrorCode> {
    if matches!(op, BinaryOp::Div | BinaryOp::Mod) && b == T::ZERO {
        return if safe_div {
            Ok(None)
        } else {
            Err(EvalErrorCode::DivisionByZero)
        };
    }
    T::checked(op, a, b)
        .map(Some)
        .ok_or(EvalErrorCode::Overflow)
}

impl BinCtx<'_, '_, '_> {
    #[inline]
    fn finish<'src>(&mut self, lt: LogicalType, data: ColumnData<'src>) -> ColumnVector<'src> {
        ColumnVector::with_validity_and_absent(lt, data, self.val_bm.take(), self.abs_bm.take())
    }

    #[inline]
    fn eval_num_loop<T: Copy>(
        &mut self,
        op: BinaryOp,
        a: &[T],
        b: &[T],
        zero: T,
        jq_add: impl Fn(T, T) -> Option<T>,
        pair: impl Fn(T, T) -> Result<Option<T>, EvalErrorCode>,
    ) -> Result<Vec<T>, EngineError> {
        let mut out = vec![zero; self.len];
        if op == BinaryOp::Add && self.dialect == EvalDialect::Jq2vl && self.val_bm.is_some() {
            self.abs_bm = None;
            for i in 0..self.len {
                if self.policy.is_error(i) {
                    continue;
                }
                match (col_row_kind(self.l, i), col_row_kind(self.r, i)) {
                    (RowKind::Valid, RowKind::Valid) => match jq_add(a[i], b[i]) {
                        Some(v) => out[i] = v,
                        None => {
                            self.policy.record(i, EvalErrorCode::Overflow)?;
                            mark_null(&mut self.val_bm, self.len, i);
                        }
                    },
                    (lk, rk) if lk == RowKind::Valid || rk == RowKind::Valid => {
                        out[i] = if lk == RowKind::Valid { a[i] } else { b[i] };
                        if let Some(bm) = &mut self.val_bm {
                            bm.set_valid(i);
                        }
                    }
                    _ => mark_null(&mut self.val_bm, self.len, i),
                }
            }
            return Ok(out);
        }
        for i in 0..self.len {
            if self.val_bm.as_ref().is_some_and(|bm| !bm.is_valid(i)) {
                continue;
            }
            match pair(a[i], b[i]) {
                Ok(Some(v)) => out[i] = v,
                Ok(None) => mark_null(&mut self.val_bm, self.len, i),
                Err(code) => {
                    self.policy.record(i, code)?;
                    mark_null(&mut self.val_bm, self.len, i);
                }
            }
        }
        Ok(out)
    }

    fn rescale_i128(
        &mut self,
        col: &ColumnVector<'_>,
        shift: i32,
        jq_add: bool,
    ) -> Result<Vec<i128>, EngineError> {
        let mut out = to_num_vec!(col, self.len, i128, 0);
        if shift == 0 {
            return Ok(out);
        }
        let mul = u32::try_from(shift)
            .ok()
            .and_then(|e| 10i128.checked_pow(e));
        for (i, slot) in out.iter_mut().enumerate() {
            let active = !self.policy.is_error(i)
                && if jq_add {
                    col_row_kind(col, i) == RowKind::Valid
                } else {
                    self.val_bm.as_ref().is_none_or(|bm| bm.is_valid(i))
                };
            if active {
                match mul.and_then(|f| slot.checked_mul(f)) {
                    Some(v) => *slot = v,
                    None => {
                        self.policy.record(i, EvalErrorCode::Overflow)?;
                        mark_null(&mut self.val_bm, self.len, i);
                        *slot = 0;
                    }
                }
            }
        }
        Ok(out)
    }

    #[inline]
    fn eval_int<'src, T: IntArith>(
        &mut self,
        op: BinaryOp,
        a: &[T],
        b: &[T],
        lt: LogicalType,
    ) -> Result<ColumnVector<'src>, EngineError> {
        let safe_div = self.dialect.config().num_mode == NumMode::SqSafeDiv;
        let out = self.eval_num_loop(
            op,
            a,
            b,
            T::ZERO,
            |x, y| T::checked(BinaryOp::Add, x, y),
            |x, y| eval_int_pair(op, x, y, safe_div),
        )?;
        Ok(self.finish(lt, T::wrap(out)))
    }
}

trait IntArith: Copy + Eq {
    const ZERO: Self;
    fn checked(op: BinaryOp, a: Self, b: Self) -> Option<Self>;
    fn wrap<'src>(v: Vec<Self>) -> ColumnData<'src>;
}

macro_rules! impl_int_arith {
    ($($ty:ty => $var:ident),+) => {$(
        impl IntArith for $ty {
            const ZERO: Self = 0;
            #[inline(always)]
            fn checked(op: BinaryOp, a: Self, b: Self) -> Option<Self> {
                match op {
                    BinaryOp::Add => a.checked_add(b),
                    BinaryOp::Sub => a.checked_sub(b),
                    BinaryOp::Mul => a.checked_mul(b),
                    BinaryOp::Div => a.checked_div(b),
                    _ => a.checked_rem(b),
                }
            }
            #[inline(always)]
            fn wrap<'src>(v: Vec<Self>) -> ColumnData<'src> { ColumnData::$var(v) }
        }
    )+};
}
impl_int_arith!(i32 => FlatI32, i64 => FlatI64, u64 => FlatU64, i128 => FlatI128);

fn to_f64_vec(col: &ColumnVector<'_>, len: usize) -> Vec<f64> {
    let mut v = to_num_vec!(col, len, f64, 0.0);
    if let LogicalType::Decimal { scale, .. } = base_logical_type(&col.logical_type)
        && *scale != 0
    {
        let f = libm::pow(10.0, f64::from(*scale));
        v.iter_mut().for_each(|x| *x /= f);
    }
    v
}

pub(super) fn eval_unary_neg<'src>(
    arg: &ColumnVector<'src>,
    arg_err: &ErrorMask,
    len: usize,
    dialect: EvalDialect,
    mut policy: ErrorPolicy<'_>,
) -> Result<ColumnVector<'src>, EngineError> {
    let cfg = dialect.config();
    let m = materialize_flat_if_needed(arg, len);
    let (mut val_bm, mut abs_bm) = (m.validity().cloned(), m.absent().cloned().map(Box::new));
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
    propagate_arg_errors(arg_err, len, &mut val_bm, &mut abs_bm, &mut policy)?;

    macro_rules! neg_signed {
        ($($var:ident),+) => {
            match (&m.logical_type, &m.data) {
                $((LogicalType::Int32 | LogicalType::Int64 | LogicalType::Decimal { .. }, ColumnData::$var(v)) => {
                    let mut out = vec![0; len];
                    for i in 0..len {
                        if val_bm.as_ref().is_none_or(|bm| bm.is_valid(i)) {
                            match v[i].checked_neg() {
                                Some(x) => out[i] = x,
                                None => { policy.record(i, EvalErrorCode::Overflow)?; mark_null(&mut val_bm, len, i); }
                            }
                        }
                    }
                    (m.logical_type.clone(), ColumnData::$var(out))
                })+
                (LogicalType::UInt64, ColumnData::FlatU64(v)) => (
                    LogicalType::Decimal { precision: 38, scale: 0 },
                    ColumnData::FlatI128((0..len).map(|i| if val_bm.as_ref().is_none_or(|bm| bm.is_valid(i)) { -(i128::from(v[i])) } else { 0 }).collect()),
                ),
                (LogicalType::Float64, ColumnData::FlatF64(v)) => (LogicalType::Float64, ColumnData::FlatF64(v.iter().map(|&x| -x).collect())),
                _ => {
                    policy.record_all(len, EvalErrorCode::TypeMismatch)?;
                    return Ok(null_const_col(len));
                }
            }
        };
    }
    let (out_ty, data) = neg_signed!(FlatI32, FlatI64, FlatI128);
    Ok(ColumnVector::with_validity_and_absent(
        out_ty, data, val_bm, abs_bm,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_binary<'src>(
    op: BinaryOp,
    lhs: &ColumnVector<'src>,
    l_err: &ErrorMask,
    rhs: &ColumnVector<'src>,
    r_err: &ErrorMask,
    len: usize,
    dialect: EvalDialect,
    mut policy: ErrorPolicy<'_>,
) -> Result<ColumnVector<'src>, EngineError> {
    let is_nullish = |c: &ColumnVector<'_>| matches!(c.data, ColumnData::Constant { ref value, .. } if value.is_null_or_absent());
    let (ln, rn) = (is_nullish(lhs), is_nullish(rhs));
    let (l, r) = (
        materialize_flat_if_needed(lhs, len),
        materialize_flat_if_needed(rhs, len),
    );

    if let Some(cmp) = op.to_cmp_op() {
        if (ln || rn) && dialect == EvalDialect::Sql3vl {
            let (bm, _) = combine_binary_validity(&l, l_err, &r, r_err, len, dialect, &mut policy)?;
            return Ok(ColumnVector::with_validity(
                LogicalType::Bool,
                ColumnData::FlatBool(vec![0; len]),
                bm,
            ));
        }
        return eval_cmp_vectors(cmp, &l, l_err, &r, r_err, len, dialect, policy);
    }
    if ln || rn {
        if dialect == EvalDialect::Jq2vl && op == BinaryOp::Add {
            let mut out = if ln && !rn {
                r
            } else if rn && !ln {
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
        let (bm, ab) = combine_binary_validity(&l, l_err, &r, r_err, len, dialect, &mut policy)?;
        return Ok(ColumnVector::with_validity_and_absent(
            LogicalType::Null,
            ColumnData::Constant {
                value: ScalarValue::Null,
                len,
            },
            bm,
            ab,
        ));
    }

    let (val_bm, abs_bm) =
        combine_binary_validity(&l, l_err, &r, r_err, len, dialect, &mut policy)?;
    let (lt_base, rt_base) = (
        base_logical_type(&l.logical_type),
        base_logical_type(&r.logical_type),
    );
    let mut ctx = BinCtx {
        l: &l,
        r: &r,
        len,
        dialect,
        val_bm,
        abs_bm,
        policy: &mut policy,
    };

    if op == BinaryOp::Add && matches!((lt_base, rt_base), (LogicalType::Utf8, LogicalType::Utf8)) {
        return eval_utf8_add(&mut ctx);
    }
    if matches!(lt_base, LogicalType::Variant) || matches!(rt_base, LogicalType::Variant) {
        return eval_variant_arith(op, &mut ctx);
    }
    if matches!(op, BinaryOp::Add | BinaryOp::Sub)
        && let Some((prec, scale, sl, sr)) = decimal_add_sub_type(lt_base, rt_base)
    {
        let out_ty = LogicalType::Decimal {
            precision: prec,
            scale,
        };
        let narrow = sl == sr
            && prec <= 18
            && !matches!(l.data, ColumnData::FlatI128(_) | ColumnData::FlatU64(_))
            && !matches!(r.data, ColumnData::FlatI128(_) | ColumnData::FlatU64(_));
        if narrow
            && prec <= 9
            && let (ColumnData::FlatI32(a), ColumnData::FlatI32(b)) = (&l.data, &r.data)
        {
            return ctx.eval_int(op, a, b, out_ty);
        }
        if narrow {
            return ctx.eval_int(
                op,
                &to_num_vec!(l, len, i64, 0),
                &to_num_vec!(r, len, i64, 0),
                out_ty,
            );
        }
        let jq_add = dialect == EvalDialect::Jq2vl && op == BinaryOp::Add;
        let a = ctx.rescale_i128(&l, i32::from(scale) - i32::from(sl), jq_add)?;
        let b = ctx.rescale_i128(&r, i32::from(scale) - i32::from(sr), jq_add)?;
        return ctx.eval_int(op, &a, &b, out_ty);
    }

    let promoted = if let Some((lk, rk)) = num_kind(&l).zip(num_kind(&r)) {
        promote_num(lk, rk)
    } else if matches!(
        (lt_base, rt_base),
        (LogicalType::Float64, LogicalType::Decimal { .. })
            | (LogicalType::Decimal { .. }, LogicalType::Float64)
    ) {
        NumKind::F64
    } else {
        ctx.policy.record_all(len, EvalErrorCode::TypeMismatch)?;
        return Ok(null_const_col(len));
    };

    match promoted {
        NumKind::F64 => {
            let (a, b) = (to_f64_vec(&l, len), to_f64_vec(&r, len));
            let out = ctx.eval_num_loop(
                op,
                &a,
                &b,
                0.0,
                |x, y| Some(x + y),
                |x, y| eval_f64_pair(op, x, y, dialect),
            )?;
            Ok(ctx.finish(LogicalType::Float64, ColumnData::FlatF64(out)))
        }
        NumKind::I64 => ctx.eval_int(
            op,
            &to_num_vec!(l, len, i64, 0),
            &to_num_vec!(r, len, i64, 0),
            LogicalType::Int64,
        ),
        NumKind::U64 => match (&l.data, &r.data) {
            (ColumnData::FlatU64(a), ColumnData::FlatU64(b)) => {
                ctx.eval_int(op, a, b, LogicalType::UInt64)
            }
            _ => unreachable!(),
        },
        NumKind::I32 => match (&l.data, &r.data) {
            (ColumnData::FlatI32(a), ColumnData::FlatI32(b)) => {
                ctx.eval_int(op, a, b, LogicalType::Int32)
            }
            _ => unreachable!(),
        },
        NumKind::I128 => ctx.eval_int(
            op,
            &to_num_vec!(l, len, i128, 0),
            &to_num_vec!(r, len, i128, 0),
            LogicalType::Decimal {
                precision: 38,
                scale: 0,
            },
        ),
    }
}

fn eval_utf8_add<'src>(ctx: &mut BinCtx<'_, '_, '_>) -> Result<ColumnVector<'src>, EngineError> {
    let (mut views, mut owned, mut buffers, mut scratch) = (
        Vec::with_capacity(ctx.len),
        Vec::new(),
        BufferBackingList::Empty,
        Vec::new(),
    );
    if ctx.dialect == EvalDialect::Jq2vl {
        ctx.abs_bm = None;
    }
    for i in 0..ctx.len {
        let bytes = if ctx.policy.is_error(i) {
            None
        } else {
            match (col_row_kind(ctx.l, i), col_row_kind(ctx.r, i)) {
                (RowKind::Valid, RowKind::Valid) => {
                    scratch.clear();
                    if let (Some(lb), Some(rb)) = (row_bytes(ctx.l, i), row_bytes(ctx.r, i)) {
                        scratch.extend_from_slice(lb);
                        scratch.extend_from_slice(rb);
                        Some(scratch.as_slice())
                    } else {
                        None
                    }
                }
                (lk, rk)
                    if ctx.dialect == EvalDialect::Jq2vl
                        && (lk == RowKind::Valid || rk == RowKind::Valid) =>
                {
                    if let Some(bm) = &mut ctx.val_bm {
                        bm.set_valid(i);
                    }
                    row_bytes(if lk == RowKind::Valid { ctx.l } else { ctx.r }, i)
                }
                _ => None,
            }
        };
        views.push(match bytes {
            Some(b) => append_arena_view(b, &mut owned, &mut buffers, None)?,
            None => StringView::EMPTY,
        });
    }
    flush_arena_chunk(&mut owned, &mut buffers, None)?;
    Ok(ctx.finish(
        LogicalType::Utf8,
        ColumnData::StringView {
            views,
            buffers: buffers.into_owned(),
        },
    ))
}

fn eval_variant_arith<'src>(
    op: BinaryOp,
    ctx: &mut BinCtx<'_, '_, '_>,
) -> Result<ColumnVector<'src>, EngineError> {
    let (mut out_vc, mut owned, mut buffers, mut raw, mut cat) = (
        VariantColumn::with_capacity(ctx.len),
        Vec::new(),
        BufferBackingList::Empty,
        Vec::with_capacity(32),
        Vec::new(),
    );
    let safe_div = ctx.dialect.config().num_mode == NumMode::SqSafeDiv;
    if ctx.dialect == EvalDialect::Jq2vl && op == BinaryOp::Add {
        ctx.abs_bm = None;
    }
    let to_f64 = |n: VariantNum| match n {
        VariantNum::Int(x) => x as f64,
        VariantNum::Float(x) => x,
    };
    for i in 0..ctx.len {
        let mut emitted = false;
        if !ctx.policy.is_error(i) {
            match (col_row_kind(ctx.l, i), col_row_kind(ctx.r, i)) {
                (RowKind::Valid, RowKind::Valid) => {
                    raw.clear();
                    let (va, vb) = (
                        col_row_as_variant_ref(ctx.l, i),
                        col_row_as_variant_ref(ctx.r, i),
                    );
                    let res = match (decode_variant_num(va), decode_variant_num(vb)) {
                        (Some(VariantNum::Int(a)), Some(VariantNum::Int(b))) => {
                            eval_int_pair(op, a, b, safe_div).map(|o| {
                                if let Some(v) = o {
                                    variant_enc::encode_i64(&mut raw, v);
                                }
                                o.is_some()
                            })
                        }
                        (Some(na), Some(nb)) => {
                            eval_f64_pair(op, to_f64(na), to_f64(nb), ctx.dialect).map(|o| {
                                if let Some(v) = o {
                                    variant_enc::encode_f64(&mut raw, v);
                                }
                                o.is_some()
                            })
                        }
                        _ if op == BinaryOp::Add => match (va, vb) {
                            (VariantRef::Str(sa), VariantRef::Str(sb)) => {
                                cat.clear();
                                cat.extend_from_slice(sa);
                                cat.extend_from_slice(sb);
                                variant_enc::encode_str(&mut raw, &cat);
                                Ok(true)
                            }
                            _ => Err(EvalErrorCode::TypeMismatch),
                        },
                        _ => Err(EvalErrorCode::TypeMismatch),
                    };
                    match res {
                        Ok(true) => {
                            out_vc.metadata.push_row_meta(i, &VARIANT_EMPTY_METADATA);
                            out_vc.values.push(append_arena_view(
                                &raw,
                                &mut owned,
                                &mut buffers,
                                None,
                            )?);
                            emitted = true;
                        }
                        Ok(false) => mark_null(&mut ctx.val_bm, ctx.len, i),
                        Err(code) => {
                            ctx.policy.record(i, code)?;
                            mark_null(&mut ctx.val_bm, ctx.len, i);
                        }
                    }
                }
                (lk, rk)
                    if ctx.dialect == EvalDialect::Jq2vl
                        && op == BinaryOp::Add
                        && (lk == RowKind::Valid || rk == RowKind::Valid) =>
                {
                    if let Some(bm) = &mut ctx.val_bm {
                        bm.set_valid(i);
                    }
                    let side = if lk == RowKind::Valid { ctx.l } else { ctx.r };
                    push_col_row_as_variant(
                        &mut out_vc,
                        side,
                        i,
                        &mut owned,
                        &mut buffers,
                        &mut raw,
                    )?;
                    emitted = true;
                }
                _ => {}
            }
        }
        if !emitted {
            out_vc.push_null_row();
        }
    }
    flush_arena_chunk(&mut owned, &mut buffers, None)?;
    out_vc.buffers = buffers.into_owned();
    Ok(ctx.finish(LogicalType::Variant, ColumnData::Variant(Box::new(out_vc))))
}
