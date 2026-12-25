//! Deterministic `no_std` jq 1.8.2 math builtins backed by `libm`.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec;

use crate::ir::Op;

use super::jq::err_val;
use super::store::VmStore;
use super::value::{ArenaSlotKind, BigIntVal, ValueHandle, ValueTag};

pub(super) fn try_eval_math_builtin_id(
    id: u16,
    input: ValueHandle,
    args: &[ValueHandle],
    store: &mut VmStore<'_>,
) -> Result<Option<ValueHandle>, String> {
    match args.len() {
        0 => eval_math0(id, input, store),
        2 => eval_math2(id, args[0], args[1], store),
        3 if id == Op::JQ_BI_FMA => Ok(Some(ValueHandle::from_f64(libm::fma(
            need_f64(args[0], store)?,
            need_f64(args[1], store)?,
            need_f64(args[2], store)?,
        )))),
        _ => Ok(None),
    }
}

pub(super) fn handle_as_f64(h: ValueHandle, store: &VmStore<'_>) -> Option<f64> {
    match h.tag() {
        ValueTag::Int => Some(h.as_i64()? as f64),
        ValueTag::UInt => Some(h.as_u64()? as f64),
        ValueTag::Float => h.as_f64(),
        ValueTag::Decimal64 => h
            .as_decimal64()
            .map(|(v, _, s)| crate::engine::eval_ops::decimal_to_f64(i128::from(v), s)),
        ValueTag::ArenaDecimal128 => match store.arena.slot(h.arena_slot()?)?.kind {
            ArenaSlotKind::Decimal128 { value, scale, .. } => {
                Some(crate::engine::eval_ops::decimal_to_f64(value, scale))
            }
            _ => None,
        },
        ValueTag::ArenaBigInt => match &store.arena.slot(h.arena_slot()?)?.kind {
            ArenaSlotKind::BigInt(bi) => Some(bi.to_f64()),
            _ => None,
        },
        _ => None,
    }
}

/// Exact absolute value for `Int`/`UInt`/`BigInt`/`Float` (shared by `fabs` and `length`).
pub(super) fn abs_exact(h: ValueHandle, store: &mut VmStore<'_>) -> Option<ValueHandle> {
    match h.tag() {
        ValueTag::Int => {
            let v = h.as_i64()?;
            Some(v.checked_abs().map_or_else(
                || store.alloc_bigint(BigIntVal::from_i128(i128::from(v).abs())),
                ValueHandle::from_i64,
            ))
        }
        ValueTag::UInt => Some(h),
        ValueTag::Float => Some(ValueHandle::from_f64(libm::fabs(h.as_f64()?))),
        ValueTag::ArenaBigInt => {
            let ArenaSlotKind::BigInt(bi) = &store.arena.slot(h.arena_slot()?)?.kind else {
                return None;
            };
            if !bi.neg {
                return Some(h);
            }
            let pos = bi.negate();
            Some(
                pos.to_i64()
                    .map_or_else(|| store.alloc_bigint(pos), ValueHandle::from_i64),
            )
        }
        _ => None,
    }
}

#[inline]
fn need_f64(h: ValueHandle, store: &VmStore<'_>) -> Result<f64, String> {
    handle_as_f64(h, store).ok_or_else(|| err_val(h, store, "number required"))
}

#[inline]
fn alloc_pair(store: &mut VmStore<'_>, a: ValueHandle, b: ValueHandle) -> Option<ValueHandle> {
    Some(store.alloc_array(vec![a, b]))
}

#[inline]
fn clamped_ldexp(x: f64, n: f64) -> f64 {
    let r = libm::ldexp(x, libm::trunc(n).clamp(-100_000.0, 100_000.0) as i32);
    if !r.is_infinite() {
        r
    } else if r.is_sign_negative() {
        -f64::MAX
    } else {
        f64::MAX
    }
}

fn eval_math0(
    id: u16,
    input: ValueHandle,
    store: &mut VmStore<'_>,
) -> Result<Option<ValueHandle>, String> {
    let f: fn(f64) -> f64 = match id {
        Op::JQ_BI_ACOS => libm::acos,
        Op::JQ_BI_ACOSH => libm::acosh,
        Op::JQ_BI_ASIN => libm::asin,
        Op::JQ_BI_ASINH => libm::asinh,
        Op::JQ_BI_ATAN => libm::atan,
        Op::JQ_BI_ATANH => libm::atanh,
        Op::JQ_BI_CBRT => libm::cbrt,
        Op::JQ_BI_CEIL => libm::ceil,
        Op::JQ_BI_COS => libm::cos,
        Op::JQ_BI_COSH => libm::cosh,
        Op::JQ_BI_ERF => libm::erf,
        Op::JQ_BI_ERFC => libm::erfc,
        Op::JQ_BI_EXP => libm::exp,
        Op::JQ_BI_EXP10 => |x| libm::pow(10.0, x),
        Op::JQ_BI_EXP2 => libm::exp2,
        Op::JQ_BI_EXPM1 => libm::expm1,
        Op::JQ_BI_FABS => libm::fabs,
        Op::JQ_BI_FLOOR => libm::floor,
        Op::JQ_BI_GAMMA | Op::JQ_BI_LGAMMA => |x| libm::lgamma_r(x).0,
        Op::JQ_BI_J0 => libm::j0,
        Op::JQ_BI_J1 => libm::j1,
        Op::JQ_BI_LOG => libm::log,
        Op::JQ_BI_LOG10 => libm::log10,
        Op::JQ_BI_LOG1P => libm::log1p,
        Op::JQ_BI_LOG2 => libm::log2,
        Op::JQ_BI_LOGB => |x| {
            if x.is_nan() {
                f64::NAN
            } else if x == 0.0 {
                f64::NEG_INFINITY
            } else if x.is_infinite() {
                f64::INFINITY
            } else {
                f64::from(libm::frexp(x).1 - 1)
            }
        },
        Op::JQ_BI_NEARBYINT | Op::JQ_BI_RINT => libm::rint,
        Op::JQ_BI_ROUND => libm::round,
        Op::JQ_BI_SIGNIFICAND => |x| {
            if x == 0.0 || !x.is_finite() {
                x
            } else {
                libm::frexp(x).0 * 2.0
            }
        },
        Op::JQ_BI_SIN => libm::sin,
        Op::JQ_BI_SINH => libm::sinh,
        Op::JQ_BI_SQRT => libm::sqrt,
        Op::JQ_BI_TAN => libm::tan,
        Op::JQ_BI_TANH => libm::tanh,
        Op::JQ_BI_TGAMMA => libm::tgamma,
        Op::JQ_BI_TRUNC => libm::trunc,
        Op::JQ_BI_Y0 => libm::y0,
        Op::JQ_BI_Y1 => libm::y1,
        Op::JQ_BI_FREXP => {
            let (m, e) = libm::frexp(need_f64(input, store)?);
            return Ok(alloc_pair(
                store,
                ValueHandle::from_f64(m),
                ValueHandle::from_i64(i64::from(e)),
            ));
        }
        Op::JQ_BI_MODF => {
            let (frac, intg) = libm::modf(need_f64(input, store)?);
            return Ok(alloc_pair(
                store,
                ValueHandle::from_f64(frac),
                ValueHandle::from_f64(intg),
            ));
        }
        Op::JQ_BI_LGAMMA_R => {
            let (v, s) = libm::lgamma_r(need_f64(input, store)?);
            return Ok(alloc_pair(
                store,
                ValueHandle::from_f64(v),
                ValueHandle::from_i64(i64::from(s)),
            ));
        }
        _ => return Ok(None),
    };
    if matches!(
        id,
        Op::JQ_BI_FLOOR
            | Op::JQ_BI_CEIL
            | Op::JQ_BI_TRUNC
            | Op::JQ_BI_ROUND
            | Op::JQ_BI_RINT
            | Op::JQ_BI_NEARBYINT
    ) && matches!(
        input.tag(),
        ValueTag::Int | ValueTag::UInt | ValueTag::ArenaBigInt
    ) {
        return Ok(Some(input));
    }
    if id == Op::JQ_BI_FABS
        && let Some(abs) = abs_exact(input, store)
    {
        return Ok(Some(abs));
    }
    Ok(Some(ValueHandle::from_f64(f(need_f64(input, store)?))))
}

fn eval_math2(
    id: u16,
    a0: ValueHandle,
    a1: ValueHandle,
    store: &mut VmStore<'_>,
) -> Result<Option<ValueHandle>, String> {
    let f: fn(f64, f64) -> f64 = match id {
        Op::JQ_BI_ATAN2 => libm::atan2,
        Op::JQ_BI_COPYSIGN => libm::copysign,
        Op::JQ_BI_DREM | Op::JQ_BI_REMAINDER => libm::remainder,
        Op::JQ_BI_FDIM => libm::fdim,
        Op::JQ_BI_FMAX => libm::fmax,
        Op::JQ_BI_FMIN => libm::fmin,
        Op::JQ_BI_FMOD => libm::fmod,
        Op::JQ_BI_HYPOT => libm::hypot,
        Op::JQ_BI_JN => |n, x| libm::jn(n as i32, x),
        Op::JQ_BI_LDEXP | Op::JQ_BI_SCALBLN => clamped_ldexp,
        Op::JQ_BI_NEXTAFTER | Op::JQ_BI_NEXTTOWARD => libm::nextafter,
        Op::JQ_BI_POW => libm::pow,
        Op::JQ_BI_YN => |n, x| libm::yn(n as i32, x),
        Op::JQ_BI_SCALB => |x, n| {
            if x.is_nan() || n.is_nan() {
                f64::NAN
            } else if x == 0.0 {
                if n == f64::INFINITY { 0.0 } else { x }
            } else {
                clamped_ldexp(x, n)
            }
        },
        _ => return Ok(None),
    };
    Ok(Some(ValueHandle::from_f64(f(
        need_f64(a0, store)?,
        need_f64(a1, store)?,
    ))))
}
