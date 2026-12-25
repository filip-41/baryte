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
    push_col_row_as_variant, row_bytes,
};

const DEC128_BOUND: u128 = 100_000_000_000_000_000_000_000_000_000_000_000_000;

#[inline]
fn decimal_operands(lt: &LogicalType, rt: &LogicalType) -> Option<((u8, i8), (u8, i8))> {
    let as_dec = |t: &LogicalType| match t {
        LogicalType::Decimal { precision, scale } => Some((*precision, *scale, true)),
        LogicalType::Int32 => Some((10, 0, false)),
        LogicalType::Int64 => Some((19, 0, false)),
        LogicalType::UInt64 => Some((20, 0, false)),
        _ => None,
    };
    let ((p1, s1, d1), (p2, s2, d2)) = (as_dec(lt)?, as_dec(rt)?);
    (d1 || d2).then_some(((p1, s1), (p2, s2)))
}

/// Computes the output `(precision, scale, lhs_scale, rhs_scale)` for decimal binary arithmetic
/// (`Add`, `Sub`, `Mul`, `Div`, `Mod`) when at least one operand is [`LogicalType::Decimal`] and
/// the other is `Decimal` or an integer type.
#[inline]
pub(crate) fn decimal_binop_type(
    op: BinaryOp,
    lt: &LogicalType,
    rt: &LogicalType,
) -> Option<(u8, i8, i8, i8)> {
    let ((p1, s1), (p2, s2)) = decimal_operands(lt, rt)?;
    let (prec, scale) = match op {
        BinaryOp::Add | BinaryOp::Sub => {
            let out_scale = s1.max(s2);
            let int_d = (i16::from(p1) - i16::from(s1)).max(i16::from(p2) - i16::from(s2));
            (
                (int_d + i16::from(out_scale) + 1).clamp(1, 38) as u8,
                out_scale,
            )
        }
        BinaryOp::Mod => {
            let out_scale = s1.max(s2);
            let int_d = (i16::from(p1) - i16::from(s1)).max(i16::from(p2) - i16::from(s2));
            (
                (int_d + i16::from(out_scale)).clamp(i16::from(out_scale).max(1), 38) as u8,
                out_scale,
            )
        }
        BinaryOp::Mul => {
            let sc = (i16::from(s1) + i16::from(s2)).clamp(-38, 38) as i8;
            (
                (i16::from(p1) + i16::from(p2)).clamp(i16::from(sc).max(1), 38) as u8,
                sc,
            )
        }
        BinaryOp::Div => {
            let out_scale = if s1 == 0 && s2 == 0 && p1.max(p2) >= 38 {
                0i8
            } else {
                i16::from(s1).max(i16::from(s2)).clamp(6, 38) as i8
            };
            let int_d = (i16::from(p1) - i16::from(s1)) + i16::from(s2.max(0));
            (
                (int_d + i16::from(out_scale)).clamp(i16::from(out_scale).max(1), 38) as u8,
                out_scale,
            )
        }
        _ => return None,
    };
    Some((prec, scale, s1, s2))
}

/// Exact `round((a * 10^shift) / b)` for `b > 0` without intermediate `u128` overflow, returning
/// `None` if the rounded result exceeds `Decimal(38, _)` (`>= 10^38`).
fn div_round_scaled_u128(a: u128, b: u128, shift: i32) -> Option<u128> {
    if a == 0 {
        return Some(0);
    }
    if shift < 0 {
        let Some(denom) = u32::try_from(-shift)
            .ok()
            .and_then(|e| 10u128.checked_pow(e))
            .and_then(|p| b.checked_mul(p))
        else {
            return Some(0);
        };
        let q = a / denom + u128::from(a % denom >= denom - a % denom);
        return (q < DEC128_BOUND).then_some(q);
    }
    let (mut q, mut rem, mut left) = (a / b, a % b, shift as u32);
    while left > 0 {
        if rem <= u128::MAX / 10 {
            let k = if rem <= u128::MAX / 1_000_000_000 {
                left.min(9)
            } else {
                1
            };
            let p10 = 10u128.pow(k);
            let num = rem * p10;
            q = q.checked_mul(p10)?.checked_add(num / b)?;
            rem = num % b;
            left -= k;
        } else {
            let (lo1, c1) = rem.overflowing_add(rem);
            let (lo2, c2) = lo1.overflowing_add(lo1);
            let (lo3, c3) = lo2.overflowing_add(lo2);
            let (mut cur_lo, c4) = lo3.overflowing_add(lo1);
            let mut hi = u128::from(c1) * 5 + u128::from(c2) * 2 + u128::from(c3) + u128::from(c4);
            let mut digit = 0u128;
            while hi > 0 || cur_lo >= b {
                let (next_lo, borrow) = cur_lo.overflowing_sub(b);
                cur_lo = next_lo;
                hi -= u128::from(borrow);
                digit += 1;
            }
            q = q.checked_mul(10)?.checked_add(digit)?;
            rem = cur_lo;
            left -= 1;
        }
    }
    if rem >= b - rem {
        q = q.checked_add(1)?;
    }
    (q < DEC128_BOUND).then_some(q)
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
    fn jq_identity_side(&mut self, i: usize, lk: RowKind, rk: RowKind) -> Option<bool> {
        (lk == RowKind::Valid || rk == RowKind::Valid).then(|| {
            if let Some(bm) = &mut self.val_bm {
                bm.set_valid(i);
            }
            lk == RowKind::Valid
        })
    }

    #[cold]
    #[inline(never)]
    fn eval_jq_add_loop<T: Copy>(
        &mut self,
        a: &[T],
        b: &[T],
        zero: T,
        jq_add: fn(T, T) -> Option<T>,
    ) -> Result<Vec<T>, EngineError> {
        let mut out = vec![zero; self.len];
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
                (lk, rk) => match self.jq_identity_side(i, lk, rk) {
                    Some(is_l) => out[i] = if is_l { a[i] } else { b[i] },
                    None => mark_null(&mut self.val_bm, self.len, i),
                },
            }
        }
        Ok(out)
    }

    #[inline]
    fn eval_num_loop<T: Copy>(
        &mut self,
        op: BinaryOp,
        a: &[T],
        b: &[T],
        zero: T,
        jq_add: fn(T, T) -> Option<T>,
        pair: impl Fn(T, T) -> Result<Option<T>, EvalErrorCode>,
    ) -> Result<Vec<T>, EngineError> {
        if op == BinaryOp::Add && self.dialect == EvalDialect::Jq2vl && self.val_bm.is_some() {
            return self.eval_jq_add_loop(a, b, zero, jq_add);
        }
        let mut out = vec![zero; self.len];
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

    #[inline(never)]
    fn rescale_i128(
        &mut self,
        col: &ColumnVector<'_>,
        shift: i32,
        jq_add: bool,
    ) -> Result<Vec<i128>, EngineError> {
        let mut out = col.decode().as_i128_cow(self.len).into_owned();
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

    #[inline(never)]
    fn eval_int<'src, T: IntArith>(
        &mut self,
        op: BinaryOp,
        a: &[T],
        b: &[T],
        lt: LogicalType,
    ) -> Result<ColumnVector<'src>, EngineError> {
        let safe_div = self.dialect.config().num_mode == NumMode::SqSafeDiv;
        let out = self.eval_num_loop(op, a, b, T::ZERO, T::checked_add_op, |x, y| {
            eval_int_pair(op, x, y, safe_div)
        })?;
        Ok(self.finish(lt, T::wrap(out)))
    }
}

trait IntArith: Copy + Eq {
    const ZERO: Self;
    fn checked(op: BinaryOp, a: Self, b: Self) -> Option<Self>;
    fn checked_add_op(a: Self, b: Self) -> Option<Self> {
        Self::checked(BinaryOp::Add, a, b)
    }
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

#[inline(never)]
fn to_f64_cow<'a>(col: &'a ColumnVector<'a>, len: usize) -> alloc::borrow::Cow<'a, [f64]> {
    let mut cow = col.decode().as_f64_cow(len);
    if let LogicalType::Decimal { scale, .. } = base_logical_type(&col.logical_type)
        && *scale != 0
    {
        let f = libm::pow(10.0, f64::from(*scale));
        cow.to_mut().iter_mut().for_each(|x| *x /= f);
    }
    cow
}

#[inline(never)]
fn eval_unary_neg_variant<'src>(
    m: &ColumnVector<'src>,
    len: usize,
    mut val_bm: Option<ValidityBitmap>,
    abs_bm: Option<Box<ValidityBitmap>>,
    policy: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'src>, EngineError> {
    let (mut out_vc, mut owned, mut buffers, mut raw) = (
        VariantColumn::with_capacity(len),
        Vec::new(),
        BufferBackingList::Empty,
        Vec::with_capacity(32),
    );
    for i in 0..len {
        let mut emitted = false;
        if !policy.is_error(i) && val_bm.as_ref().is_none_or(|bm| bm.is_valid(i)) {
            if col_row_kind(m, i) != RowKind::Valid {
                mark_null(&mut val_bm, len, i);
            } else {
                raw.clear();
                let res = match col_row_as_variant_ref(m, i) {
                    VariantRef::Null => Ok(false),
                    VariantRef::Int8(x) => {
                        variant_enc::encode_i64(&mut raw, -i64::from(x));
                        Ok(true)
                    }
                    VariantRef::Int16(x) => {
                        variant_enc::encode_i64(&mut raw, -i64::from(x));
                        Ok(true)
                    }
                    VariantRef::Int32(x) => {
                        variant_enc::encode_i64(&mut raw, -i64::from(x));
                        Ok(true)
                    }
                    VariantRef::Int64(x) => {
                        x.checked_neg().map_or(Err(EvalErrorCode::Overflow), |v| {
                            variant_enc::encode_i64(&mut raw, v);
                            Ok(true)
                        })
                    }
                    VariantRef::Float64(x) => {
                        variant_enc::encode_f64(&mut raw, -x);
                        Ok(true)
                    }
                    VariantRef::Decimal4 { value, scale } => {
                        variant_enc::encode_decimal(&mut raw, -i128::from(value), 9, scale);
                        Ok(true)
                    }
                    VariantRef::Decimal8 { value, scale } => {
                        variant_enc::encode_decimal(&mut raw, -i128::from(value), 18, scale);
                        Ok(true)
                    }
                    VariantRef::Decimal16 { value, scale } => {
                        value
                            .checked_neg()
                            .map_or(Err(EvalErrorCode::Overflow), |v| {
                                variant_enc::encode_decimal(&mut raw, v, 38, scale);
                                Ok(true)
                            })
                    }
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
                    Ok(false) => mark_null(&mut val_bm, len, i),
                    Err(code) => {
                        policy.record(i, code)?;
                        mark_null(&mut val_bm, len, i);
                    }
                }
            }
        }
        if !emitted {
            out_vc.push_null_row();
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

#[inline(never)]
fn neg_signed_slice<T: Copy>(
    v: &[T],
    len: usize,
    zero: T,
    checked_neg: fn(T) -> Option<T>,
    val_bm: &mut Option<ValidityBitmap>,
    policy: &mut ErrorPolicy<'_>,
) -> Result<Vec<T>, EngineError> {
    let mut out = vec![zero; len];
    for (i, &x) in v[..len].iter().enumerate() {
        if val_bm.as_ref().is_none_or(|bm| bm.is_valid(i)) {
            match checked_neg(x) {
                Some(n) => out[i] = n,
                None => {
                    policy.record(i, EvalErrorCode::Overflow)?;
                    mark_null(val_bm, len, i);
                }
            }
        }
    }
    Ok(out)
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

    if matches!(base_logical_type(&m.logical_type), LogicalType::Variant) {
        return eval_unary_neg_variant(&m, len, val_bm, abs_bm, &mut policy);
    }

    let (out_ty, data) = match (&m.logical_type, &m.data) {
        (
            LogicalType::Int32 | LogicalType::Int64 | LogicalType::Decimal { .. },
            ColumnData::FlatI32(v),
        ) => (
            m.logical_type.clone(),
            ColumnData::FlatI32(neg_signed_slice(
                v,
                len,
                0,
                i32::checked_neg,
                &mut val_bm,
                &mut policy,
            )?),
        ),
        (
            LogicalType::Int32 | LogicalType::Int64 | LogicalType::Decimal { .. },
            ColumnData::FlatI64(v),
        ) => (
            m.logical_type.clone(),
            ColumnData::FlatI64(neg_signed_slice(
                v,
                len,
                0,
                i64::checked_neg,
                &mut val_bm,
                &mut policy,
            )?),
        ),
        (
            LogicalType::Int32 | LogicalType::Int64 | LogicalType::Decimal { .. },
            ColumnData::FlatI128(v),
        ) => (
            m.logical_type.clone(),
            ColumnData::FlatI128(neg_signed_slice(
                v,
                len,
                0,
                i128::checked_neg,
                &mut val_bm,
                &mut policy,
            )?),
        ),
        (LogicalType::UInt64, ColumnData::FlatU64(v)) => (
            LogicalType::Decimal {
                precision: 38,
                scale: 0,
            },
            ColumnData::FlatI128(
                (0..len)
                    .map(|i| {
                        if val_bm.as_ref().is_none_or(|bm| bm.is_valid(i)) {
                            -(i128::from(v[i]))
                        } else {
                            0
                        }
                    })
                    .collect(),
            ),
        ),
        (LogicalType::Float64, ColumnData::FlatF64(v)) => (
            LogicalType::Float64,
            ColumnData::FlatF64(v.iter().map(|&x| -x).collect()),
        ),
        _ => {
            policy.record_all(len, EvalErrorCode::TypeMismatch)?;
            return Ok(null_const_col(len));
        }
    };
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
    let (ld, rd) = (l.decode(), r.decode());
    if let Some((prec, scale, sl, sr)) = decimal_binop_type(op, lt_base, rt_base) {
        return eval_decimal_binary(op, &mut ctx, prec, scale, sl, sr);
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
            let (a, b) = (to_f64_cow(&l, len), to_f64_cow(&r, len));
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
        NumKind::I64 => {
            let (a, b) = (ld.as_i64_cow(len), rd.as_i64_cow(len));
            ctx.eval_int(op, &a, &b, LogicalType::Int64)
        }
        NumKind::U64 => {
            let (a, b) = (ld.as_u64_cow(len), rd.as_u64_cow(len));
            ctx.eval_int(op, &a, &b, LogicalType::UInt64)
        }
        NumKind::I32 => {
            let (a, b) = (ld.as_i32_cow(len), rd.as_i32_cow(len));
            ctx.eval_int(op, &a, &b, LogicalType::Int32)
        }
        NumKind::I128 => {
            let (a, b) = (ld.as_i128_cow(len), rd.as_i128_cow(len));
            ctx.eval_int(
                op,
                &a,
                &b,
                LogicalType::Decimal {
                    precision: 38,
                    scale: 0,
                },
            )
        }
    }
}

#[inline(never)]
fn eval_decimal_binary<'src>(
    op: BinaryOp,
    ctx: &mut BinCtx<'_, '_, '_>,
    prec: u8,
    scale: i8,
    sl: i8,
    sr: i8,
) -> Result<ColumnVector<'src>, EngineError> {
    let (l, r, len, dialect) = (ctx.l, ctx.r, ctx.len, ctx.dialect);
    let (ld, rd) = (l.decode(), r.decode());
    let out_ty = LogicalType::Decimal {
        precision: prec,
        scale,
    };
    if matches!(op, BinaryOp::Add | BinaryOp::Sub) {
        let narrow = sl == sr
            && prec <= 18
            && !matches!(l.data, ColumnData::FlatI128(_) | ColumnData::FlatU64(_))
            && !matches!(r.data, ColumnData::FlatI128(_) | ColumnData::FlatU64(_));
        if narrow {
            return if prec <= 9
                && matches!(
                    (&l.data, &r.data),
                    (ColumnData::FlatI32(_), ColumnData::FlatI32(_))
                ) {
                let (a, b) = (ld.as_i32_cow(len), rd.as_i32_cow(len));
                ctx.eval_int(op, &a, &b, out_ty)
            } else {
                let (a, b) = (ld.as_i64_cow(len), rd.as_i64_cow(len));
                ctx.eval_int(op, &a, &b, out_ty)
            };
        }
        let jq_add = dialect == EvalDialect::Jq2vl && op == BinaryOp::Add;
        let a = ctx.rescale_i128(l, i32::from(scale) - i32::from(sl), jq_add)?;
        let b = ctx.rescale_i128(r, i32::from(scale) - i32::from(sr), jq_add)?;
        return ctx.eval_int(op, &a, &b, out_ty);
    }
    if op == BinaryOp::Mod {
        let a = ctx.rescale_i128(l, i32::from(scale) - i32::from(sl), false)?;
        let b = ctx.rescale_i128(r, i32::from(scale) - i32::from(sr), false)?;
        return ctx.eval_int(op, &a, &b, out_ty);
    }
    let safe_div = dialect.config().num_mode == NumMode::SqSafeDiv;
    let (a, b) = (ld.as_i128_cow(len), rd.as_i128_cow(len));
    let out = if op == BinaryOp::Mul {
        let raw_sc = i16::from(sl) + i16::from(sr);
        ctx.eval_num_loop(op, &a, &b, 0i128, i128::checked_add, |x, y| {
            if !(-38..=38).contains(&raw_sc) {
                return Err(EvalErrorCode::Overflow);
            }
            x.checked_mul(y)
                .filter(|v| v.unsigned_abs() < DEC128_BOUND)
                .map(Some)
                .ok_or(EvalErrorCode::Overflow)
        })?
    } else {
        let shift = i32::from(scale) + i32::from(sr) - i32::from(sl);
        ctx.eval_num_loop(op, &a, &b, 0i128, i128::checked_add, |x, y| {
            if y == 0 {
                return if safe_div {
                    Ok(None)
                } else {
                    Err(EvalErrorCode::DivisionByZero)
                };
            }
            let mag = div_round_scaled_u128(x.unsigned_abs(), y.unsigned_abs(), shift)
                .ok_or(EvalErrorCode::Overflow)?;
            let signed = i128::try_from(mag).map_err(|_| EvalErrorCode::Overflow)?;
            Ok(Some(if (x < 0) ^ (y < 0) { -signed } else { signed }))
        })?
    };
    Ok(ctx.finish(out_ty, ColumnData::FlatI128(out)))
}

#[inline(never)]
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
                    row_bytes(ctx.l, i)
                        .zip(row_bytes(ctx.r, i))
                        .map(|(lb, rb)| {
                            scratch.extend_from_slice(lb);
                            scratch.extend_from_slice(rb);
                            scratch.as_slice()
                        })
                }
                (lk, rk) if ctx.dialect == EvalDialect::Jq2vl => ctx
                    .jq_identity_side(i, lk, rk)
                    .and_then(|is_l| row_bytes(if is_l { ctx.l } else { ctx.r }, i)),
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

#[inline(never)]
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
    let jq_add = ctx.dialect == EvalDialect::Jq2vl && op == BinaryOp::Add;
    if jq_add {
        ctx.abs_bm = None;
    }
    let to_f64 = |n: VariantNum| match n {
        VariantNum::Int(x) => x as f64,
        VariantNum::Float(x) => x,
    };
    macro_rules! enc_opt {
        ($res:expr, $enc:path) => {
            $res.map(|o| {
                if let Some(v) = o {
                    $enc(&mut raw, v);
                }
                o.is_some()
            })
        };
    }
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
                        (Some(VariantNum::Int(a)), Some(VariantNum::Int(b)))
                            if !(op == BinaryOp::Div && ctx.dialect == EvalDialect::Jq2vl) =>
                        {
                            enc_opt!(eval_int_pair(op, a, b, safe_div), variant_enc::encode_i64)
                        }
                        (Some(na), Some(nb)) => enc_opt!(
                            eval_f64_pair(op, to_f64(na), to_f64(nb), ctx.dialect),
                            variant_enc::encode_f64
                        ),
                        _ if op == BinaryOp::Add
                            && matches!((va, vb), (VariantRef::Str(_), VariantRef::Str(_))) =>
                        {
                            if let (VariantRef::Str(sa), VariantRef::Str(sb)) = (va, vb) {
                                cat.clear();
                                cat.extend_from_slice(sa);
                                cat.extend_from_slice(sb);
                                variant_enc::encode_str(&mut raw, &cat);
                            }
                            Ok(true)
                        }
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
                (lk, rk) if jq_add => {
                    if let Some(is_l) = ctx.jq_identity_side(i, lk, rk) {
                        let side = if is_l { ctx.l } else { ctx.r };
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
