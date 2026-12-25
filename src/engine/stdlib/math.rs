//! Cross-platform deterministic `no_std` mathematical kernels powered by `libm`.

use alloc::vec::Vec;

use crate::ir::NumMode;
use crate::model::columnar::{ColumnData, ColumnVector, LogicalType, ScalarValue};

use super::{
    EvalContext, check_args_valid, eval_bool_rows, eval_i32_rows, eval_i64_rows, mark_null,
    row_f64, row_i64,
};
use crate::engine::EngineError;
use crate::engine::filter::{ErrorPolicy, EvalErrorCode};
use crate::engine::unwrap_dict_type;

fn eval_unary_f64(
    args: &[ColumnVector<'_>],
    ctx: &EvalContext<'_>,
    policy: &mut ErrorPolicy<'_>,
    f: fn(f64) -> f64,
) -> Result<ColumnVector<'static>, EngineError> {
    let (len, mut out, mut val_bm, mut abs_bm) =
        (ctx.row_count, Vec::with_capacity(ctx.row_count), None, None);
    for row in 0..len {
        if !check_args_valid(args, ctx, row, policy, &mut val_bm, &mut abs_bm)? {
            out.push(0.0);
            continue;
        }
        if let Some(x) = row_f64(&args[0], row) {
            out.push(f(x));
        } else {
            policy.record(row, EvalErrorCode::TypeMismatch)?;
            mark_null(&mut val_bm, len, row);
            out.push(0.0);
        }
    }
    Ok(ColumnVector::with_validity_and_absent(
        LogicalType::Float64,
        ColumnData::FlatF64(out),
        val_bm,
        abs_bm,
    ))
}

fn eval_binary_f64(
    args: &[ColumnVector<'_>],
    ctx: &EvalContext<'_>,
    policy: &mut ErrorPolicy<'_>,
    f: fn(f64, f64) -> f64,
) -> Result<ColumnVector<'static>, EngineError> {
    let (len, mut out, mut val_bm, mut abs_bm) =
        (ctx.row_count, Vec::with_capacity(ctx.row_count), None, None);
    for row in 0..len {
        if !check_args_valid(args, ctx, row, policy, &mut val_bm, &mut abs_bm)? {
            out.push(0.0);
            continue;
        }
        if let (Some(a), Some(b)) = (row_f64(&args[0], row), row_f64(&args[1], row)) {
            out.push(f(a, b));
        } else {
            policy.record(row, EvalErrorCode::TypeMismatch)?;
            mark_null(&mut val_bm, len, row);
            out.push(0.0);
        }
    }
    Ok(ColumnVector::with_validity_and_absent(
        LogicalType::Float64,
        ColumnData::FlatF64(out),
        val_bm,
        abs_bm,
    ))
}

macro_rules! unary_math {
    ($($name:ident => $f:expr),* $(,)?) => {
        $(pub(super) fn $name(a: &[ColumnVector<'_>], c: &EvalContext<'_>, p: &mut ErrorPolicy<'_>) -> Result<ColumnVector<'static>, EngineError> {
            eval_unary_f64(a, c, p, $f)
        })*
    };
}

macro_rules! binary_math {
    ($($name:ident => $f:expr),* $(,)?) => {
        $(pub(super) fn $name(a: &[ColumnVector<'_>], c: &EvalContext<'_>, p: &mut ErrorPolicy<'_>) -> Result<ColumnVector<'static>, EngineError> {
            eval_binary_f64(a, c, p, $f)
        })*
    };
}

unary_math! {
    eval_ceil => libm::ceil, eval_floor => libm::floor, eval_sqrt => libm::sqrt,
    eval_cbrt => libm::cbrt, eval_exp => libm::exp, eval_exp2 => libm::exp2,
    eval_ln => libm::log, eval_log10 => libm::log10, eval_log2 => libm::log2,
    eval_sin => libm::sin, eval_cos => libm::cos, eval_tan => libm::tan,
    eval_asin => libm::asin, eval_acos => libm::acos, eval_atan => libm::atan,
    eval_sinh => libm::sinh, eval_cosh => libm::cosh, eval_tanh => libm::tanh,
    eval_erf => libm::erf, eval_erfc => libm::erfc, eval_lgamma => |x| libm::lgamma_r(x).0,
    eval_j0 => libm::j0, eval_j1 => libm::j1, eval_y0 => libm::y0, eval_y1 => libm::y1,
}

binary_math! {
    eval_pow => libm::pow, eval_atan2 => libm::atan2, eval_hypot => libm::hypot,
    eval_jn => |n, x| libm::jn(n as i32, x), eval_yn => |n, x| libm::yn(n as i32, x),
}

pub(super) fn eval_abs(
    args: &[ColumnVector<'_>],
    ctx: &EvalContext<'_>,
    policy: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    match unwrap_dict_type(&args[0].logical_type) {
        LogicalType::Int32 => eval_i32_rows(args, ctx, policy, LogicalType::Int32, |r| {
            (row_i64(&args[0], r).unwrap_or(0) as i32)
                .checked_abs()
                .ok_or(EvalErrorCode::Overflow)
        }),
        LogicalType::Int64 => eval_i64_rows(args, ctx, policy, LogicalType::Int64, |r| {
            row_i64(&args[0], r)
                .unwrap_or(0)
                .checked_abs()
                .ok_or(EvalErrorCode::Overflow)
        }),
        LogicalType::UInt64 => {
            let (len, mut out, mut val_bm, mut abs_bm) =
                (ctx.row_count, Vec::with_capacity(ctx.row_count), None, None);
            for r in 0..len {
                if !check_args_valid(args, ctx, r, policy, &mut val_bm, &mut abs_bm)? {
                    out.push(0);
                } else if let ScalarValue::UInt64(u) = args[0].slice_row_scalar(r) {
                    out.push(u);
                } else {
                    policy.record(r, EvalErrorCode::TypeMismatch)?;
                    mark_null(&mut val_bm, len, r);
                    out.push(0);
                }
            }
            Ok(ColumnVector::with_validity_and_absent(
                LogicalType::UInt64,
                ColumnData::FlatU64(out),
                val_bm,
                abs_bm,
            ))
        }
        LogicalType::Decimal { precision, scale } => {
            let (len, mut out, mut val_bm, mut abs_bm) =
                (ctx.row_count, Vec::with_capacity(ctx.row_count), None, None);
            for r in 0..len {
                if !check_args_valid(args, ctx, r, policy, &mut val_bm, &mut abs_bm)? {
                    out.push(0);
                } else if let Some(a) = crate::engine::eval_ops::extract_col_i128(&args[0], r)
                    .unwrap_or(0)
                    .checked_abs()
                {
                    out.push(a);
                } else {
                    policy.record(r, EvalErrorCode::Overflow)?;
                    mark_null(&mut val_bm, len, r);
                    out.push(0);
                }
            }
            Ok(ColumnVector::with_validity_and_absent(
                LogicalType::Decimal { precision, scale },
                ColumnData::FlatI128(out),
                val_bm,
                abs_bm,
            ))
        }
        _ => eval_unary_f64(args, ctx, policy, libm::fabs),
    }
}

pub(super) fn eval_round(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    if a.len() == 1 {
        return eval_unary_f64(a, c, p, libm::round);
    }
    eval_binary_f64(a, c, p, |x, d| {
        if x.is_nan() || d.is_nan() {
            return f64::NAN;
        }
        if !x.is_finite() {
            return x;
        }
        let f = libm::pow(10.0, libm::trunc(d).clamp(-300.0, 300.0));
        if f == 0.0 || !f.is_finite() {
            x
        } else {
            libm::round(x * f) / f
        }
    })
}

pub(super) fn eval_trunc(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    if a.len() == 1 {
        return eval_unary_f64(a, c, p, libm::trunc);
    }
    eval_binary_f64(a, c, p, |x, d| {
        if x.is_nan() || d.is_nan() {
            return f64::NAN;
        }
        if !x.is_finite() {
            return x;
        }
        let f = libm::pow(10.0, libm::trunc(d).clamp(-300.0, 300.0));
        if f == 0.0 || !f.is_finite() {
            x
        } else {
            libm::trunc(x * f) / f
        }
    })
}

pub(super) fn eval_sign(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    match unwrap_dict_type(&a[0].logical_type) {
        LogicalType::Int32 | LogicalType::Int64 => {
            eval_i64_rows(a, c, p, LogicalType::Int64, |r| {
                Ok(row_i64(&a[0], r).unwrap_or(0).signum())
            })
        }
        LogicalType::UInt64 => eval_i64_rows(a, c, p, LogicalType::Int64, |r| {
            let u = match a[0].slice_row_typed_scalar(r) {
                ScalarValue::UInt64(v) => v,
                ScalarValue::Int64(v) => v as u64,
                ScalarValue::Int32(v) => v as u64,
                _ => return Err(EvalErrorCode::TypeMismatch),
            };
            Ok(if u > 0 { 1 } else { 0 })
        }),
        _ => eval_unary_f64(a, c, p, |x| {
            if x.is_nan() {
                f64::NAN
            } else if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        }),
    }
}

pub(super) fn eval_mod(
    args: &[ColumnVector<'_>],
    ctx: &EvalContext<'_>,
    policy: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    let safe_div = ctx.dialect.config().num_mode == NumMode::SqSafeDiv;
    let (len, mut val_bm, mut abs_bm) = (ctx.row_count, None, None);
    if matches!(
        unwrap_dict_type(&args[0].logical_type),
        LogicalType::Int32 | LogicalType::Int64
    ) && matches!(
        unwrap_dict_type(&args[1].logical_type),
        LogicalType::Int32 | LogicalType::Int64
    ) {
        let mut out = Vec::with_capacity(len);
        for row in 0..len {
            if !check_args_valid(args, ctx, row, policy, &mut val_bm, &mut abs_bm)? {
                out.push(0);
                continue;
            }
            let (Some(a), Some(b)) = (row_i64(&args[0], row), row_i64(&args[1], row)) else {
                policy.record(row, EvalErrorCode::TypeMismatch)?;
                mark_null(&mut val_bm, len, row);
                out.push(0);
                continue;
            };
            if b == 0 {
                if !safe_div {
                    policy.record(row, EvalErrorCode::DivisionByZero)?;
                }
                mark_null(&mut val_bm, len, row);
                out.push(0);
            } else {
                out.push(if a == i64::MIN && b == -1 { 0 } else { a % b });
            }
        }
        return Ok(ColumnVector::with_validity_and_absent(
            LogicalType::Int64,
            ColumnData::FlatI64(out),
            val_bm,
            abs_bm,
        ));
    }
    let mut out = Vec::with_capacity(len);
    for row in 0..len {
        if !check_args_valid(args, ctx, row, policy, &mut val_bm, &mut abs_bm)? {
            out.push(0.0);
            continue;
        }
        let (Some(a), Some(b)) = (row_f64(&args[0], row), row_f64(&args[1], row)) else {
            policy.record(row, EvalErrorCode::TypeMismatch)?;
            mark_null(&mut val_bm, len, row);
            out.push(0.0);
            continue;
        };
        if b == 0.0 {
            if !safe_div {
                policy.record(row, EvalErrorCode::DivisionByZero)?;
            }
            mark_null(&mut val_bm, len, row);
            out.push(0.0);
        } else {
            out.push(libm::fmod(a, b));
        }
    }
    Ok(ColumnVector::with_validity_and_absent(
        LogicalType::Float64,
        ColumnData::FlatF64(out),
        val_bm,
        abs_bm,
    ))
}

pub(super) fn eval_pi(
    _: &[ColumnVector<'_>],
    ctx: &EvalContext<'_>,
    _: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    Ok(ColumnVector::new(
        LogicalType::Float64,
        ColumnData::Constant {
            value: ScalarValue::Float64(core::f64::consts::PI),
            len: ctx.row_count,
        },
    ))
}

pub(super) fn eval_isnan(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bool_rows(a, c, p, |r| {
        row_f64(&a[0], r)
            .map(f64::is_nan)
            .ok_or(EvalErrorCode::TypeMismatch)
    })
}

pub(super) fn eval_isinfinite(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bool_rows(a, c, p, |r| {
        row_f64(&a[0], r)
            .map(f64::is_infinite)
            .ok_or(EvalErrorCode::TypeMismatch)
    })
}
