//! Cross-platform deterministic `no_std` mathematical kernels powered by `libm`.

use crate::ir::NumMode;
use crate::model::columnar::{ColumnData, ColumnVector, LogicalType, ScalarValue};

use super::{
    EvalContext, eval_bool_rows, eval_flat_opt_rows, eval_flat_rows, eval_i32_rows, eval_i64_rows,
    is_signed_int, req_f64, req_i64, row_i64,
};
use crate::engine::EngineError;
use crate::engine::filter::{ErrorPolicy, EvalErrorCode};

fn eval_unary_f64(
    args: &[ColumnVector<'_>],
    ctx: &EvalContext<'_>,
    policy: &mut ErrorPolicy<'_>,
    f: fn(f64) -> f64,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_flat_rows(
        args,
        ctx,
        policy,
        LogicalType::Float64,
        ColumnData::FlatF64,
        |r| req_f64(&args[0], r).map(f),
    )
}

fn eval_binary_f64(
    args: &[ColumnVector<'_>],
    ctx: &EvalContext<'_>,
    policy: &mut ErrorPolicy<'_>,
    f: fn(f64, f64) -> f64,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_flat_rows(
        args,
        ctx,
        policy,
        LogicalType::Float64,
        ColumnData::FlatF64,
        |r| Ok(f(req_f64(&args[0], r)?, req_f64(&args[1], r)?)),
    )
}

builtin_fns! {
    pub(super) eval_unary_f64;
    eval_ceil => (libm::ceil), eval_floor => (libm::floor), eval_sqrt => (libm::sqrt),
    eval_cbrt => (libm::cbrt), eval_exp => (libm::exp), eval_exp2 => (libm::exp2),
    eval_ln => (libm::log), eval_log10 => (libm::log10), eval_log2 => (libm::log2),
    eval_sin => (libm::sin), eval_cos => (libm::cos), eval_tan => (libm::tan),
    eval_asin => (libm::asin), eval_acos => (libm::acos), eval_atan => (libm::atan),
    eval_sinh => (libm::sinh), eval_cosh => (libm::cosh), eval_tanh => (libm::tanh),
    eval_erf => (libm::erf), eval_erfc => (libm::erfc), eval_lgamma => (|x| libm::lgamma_r(x).0),
    eval_j0 => (libm::j0), eval_j1 => (libm::j1), eval_y0 => (libm::y0), eval_y1 => (libm::y1),
}

const MAX_BESSEL_ORDER: f64 = 10_000.0;

#[inline]
fn bounded_bessel(n: f64, x: f64, f: fn(i32, f64) -> f64) -> f64 {
    if !n.is_finite() || n.abs() > MAX_BESSEL_ORDER {
        f64::NAN
    } else {
        f(n as i32, x)
    }
}

builtin_fns! {
    pub(super) eval_binary_f64;
    eval_pow => (libm::pow), eval_atan2 => (libm::atan2), eval_hypot => (libm::hypot),
    eval_jn => (|n, x| bounded_bessel(n, x, libm::jn)),
    eval_yn => (|n, x| bounded_bessel(n, x, libm::yn)),
}

pub(super) fn eval_abs(
    args: &[ColumnVector<'_>],
    ctx: &EvalContext<'_>,
    policy: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    match *args[0].logical_type.unwrap_dict() {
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
        LogicalType::UInt64 => eval_flat_rows(
            args,
            ctx,
            policy,
            LogicalType::UInt64,
            ColumnData::FlatU64,
            |r| match args[0].slice_row_scalar(r) {
                ScalarValue::UInt64(u) => Ok(u),
                _ => Err(EvalErrorCode::TypeMismatch),
            },
        ),
        LogicalType::Decimal { precision, scale } => eval_flat_rows(
            args,
            ctx,
            policy,
            LogicalType::Decimal { precision, scale },
            ColumnData::FlatI128,
            |r| {
                crate::engine::eval_ops::extract_col_i128(&args[0], r)
                    .unwrap_or(0)
                    .checked_abs()
                    .ok_or(EvalErrorCode::Overflow)
            },
        ),
        _ => eval_unary_f64(args, ctx, policy, libm::fabs),
    }
}

fn eval_scaled_f64(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
    op: fn(f64) -> f64,
) -> Result<ColumnVector<'static>, EngineError> {
    if a.len() == 1 {
        return eval_unary_f64(a, c, p, op);
    }
    eval_flat_rows(a, c, p, LogicalType::Float64, ColumnData::FlatF64, |r| {
        let (x, d) = (req_f64(&a[0], r)?, req_f64(&a[1], r)?);
        if x.is_nan() || d.is_nan() {
            return Ok(f64::NAN);
        }
        if !x.is_finite() {
            return Ok(x);
        }
        let f = libm::pow(10.0, libm::trunc(d).clamp(-300.0, 300.0));
        let scaled = x * f;
        Ok(if f == 0.0 || !f.is_finite() || !scaled.is_finite() {
            x
        } else {
            op(scaled) / f
        })
    })
}

builtin_fns! {
    pub(super) eval_scaled_f64;
    eval_round => (libm::round), eval_trunc => (libm::trunc),
}

pub(super) fn eval_sign(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    match a[0].logical_type.unwrap_dict() {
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
            Ok(i64::from(u > 0))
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
    fn div_zero<T>(safe: bool) -> Result<Option<T>, EvalErrorCode> {
        if safe {
            Ok(None)
        } else {
            Err(EvalErrorCode::DivisionByZero)
        }
    }
    if is_signed_int(args[0].logical_type.unwrap_dict())
        && is_signed_int(args[1].logical_type.unwrap_dict())
    {
        return eval_flat_opt_rows(
            args,
            ctx,
            policy,
            LogicalType::Int64,
            ColumnData::FlatI64,
            |r| {
                let (a, b) = (req_i64(&args[0], r)?, req_i64(&args[1], r)?);
                if b == 0 {
                    div_zero(safe_div)
                } else {
                    Ok(Some(if a == i64::MIN && b == -1 { 0 } else { a % b }))
                }
            },
        );
    }
    eval_flat_opt_rows(
        args,
        ctx,
        policy,
        LogicalType::Float64,
        ColumnData::FlatF64,
        |r| {
            let (a, b) = (req_f64(&args[0], r)?, req_f64(&args[1], r)?);
            if b == 0.0 {
                div_zero(safe_div)
            } else {
                Ok(Some(libm::fmod(a, b)))
            }
        },
    )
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

fn eval_f64_pred(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
    f: fn(f64) -> bool,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bool_rows(a, c, p, |r| req_f64(&a[0], r).map(f))
}

builtin_fns! {
    pub(super) eval_f64_pred;
    eval_isnan => (f64::is_nan), eval_isinfinite => (f64::is_infinite),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::EvalDialect;

    fn f64_col(vals: &[f64]) -> ColumnVector<'static> {
        ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(vals.to_vec()))
    }

    #[test]
    fn bessel_nan_and_large_order_return_nan() {
        let ctx = EvalContext {
            dialect: EvalDialect::Sql3vl,
            row_count: 4,
            arg_errors: &[],
            intervals: &[],
        };
        let n_col = f64_col(&[f64::NAN, f64::INFINITY, 1e9, -20_000.0]);
        let x_col = f64_col(&[1.0, 1e9, 1e9, 1.0]);
        let mut pol = ErrorPolicy::FailFast;
        for f in [eval_jn, eval_yn] {
            let out = f(&[n_col.clone(), x_col.clone()], &ctx, &mut pol).unwrap();
            let ColumnData::FlatF64(vals) = out.data else {
                panic!("expected FlatF64");
            };
            assert!(
                vals.iter().all(|v| v.is_nan()),
                "expected all NaN: {vals:?}"
            );
        }
    }

    #[test]
    fn round_and_trunc_preserve_large_finite_values() {
        let ctx = EvalContext {
            dialect: EvalDialect::Sql3vl,
            row_count: 2,
            arg_errors: &[],
            intervals: &[],
        };
        let x_col = f64_col(&[1e200, -1e200]);
        let d_col = f64_col(&[200.0, 200.0]);
        let mut pol = ErrorPolicy::FailFast;
        for f in [eval_round, eval_trunc] {
            let out = f(&[x_col.clone(), d_col.clone()], &ctx, &mut pol).unwrap();
            let ColumnData::FlatF64(vals) = out.data else {
                panic!("expected FlatF64");
            };
            assert_eq!(vals, [1e200, -1e200]);
        }
    }
}
