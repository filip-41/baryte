//! Deterministic `no_std` jq 1.8.2 math builtins backed by `libm`.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec;

use super::jq_builtins::err_val;
use super::store::VmStore;
use super::value::{ArenaSlotKind, BigIntVal, ValueHandle, ValueTag};

pub(super) fn try_eval_math_builtin(
    name: &str,
    input: ValueHandle,
    args: &[ValueHandle],
    store: &mut VmStore<'_>,
) -> Result<Option<ValueHandle>, String> {
    match args.len() {
        0 => eval_math0(name, input, store),
        2 => eval_math2(name, args[0], args[1], store),
        3 if name == "fma" => Ok(Some(ValueHandle::from_f64(libm::fma(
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
    name: &str,
    input: ValueHandle,
    store: &mut VmStore<'_>,
) -> Result<Option<ValueHandle>, String> {
    let f: fn(f64) -> f64 = match name {
        "acos" => libm::acos,
        "acosh" => libm::acosh,
        "asin" => libm::asin,
        "asinh" => libm::asinh,
        "atan" => libm::atan,
        "atanh" => libm::atanh,
        "cbrt" => libm::cbrt,
        "ceil" => libm::ceil,
        "cos" => libm::cos,
        "cosh" => libm::cosh,
        "erf" => libm::erf,
        "erfc" => libm::erfc,
        "exp" => libm::exp,
        "exp10" => |x| libm::pow(10.0, x),
        "exp2" => libm::exp2,
        "expm1" => libm::expm1,
        "fabs" => libm::fabs,
        "floor" => libm::floor,
        "gamma" | "lgamma" => |x| libm::lgamma_r(x).0,
        "j0" => libm::j0,
        "j1" => libm::j1,
        "log" => libm::log,
        "log10" => libm::log10,
        "log1p" => libm::log1p,
        "log2" => libm::log2,
        "logb" => |x| {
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
        "nearbyint" | "rint" => libm::rint,
        "round" => libm::round,
        "significand" => |x| {
            if x == 0.0 || !x.is_finite() {
                x
            } else {
                libm::frexp(x).0 * 2.0
            }
        },
        "sin" => libm::sin,
        "sinh" => libm::sinh,
        "sqrt" => libm::sqrt,
        "tan" => libm::tan,
        "tanh" => libm::tanh,
        "tgamma" => libm::tgamma,
        "trunc" => libm::trunc,
        "y0" => libm::y0,
        "y1" => libm::y1,
        "frexp" => {
            let (m, e) = libm::frexp(need_f64(input, store)?);
            return Ok(alloc_pair(
                store,
                ValueHandle::from_f64(m),
                ValueHandle::from_i64(i64::from(e)),
            ));
        }
        "modf" => {
            let (frac, intg) = libm::modf(need_f64(input, store)?);
            return Ok(alloc_pair(
                store,
                ValueHandle::from_f64(frac),
                ValueHandle::from_f64(intg),
            ));
        }
        "lgamma_r" => {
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
        name,
        "floor" | "ceil" | "trunc" | "round" | "rint" | "nearbyint"
    ) && matches!(
        input.tag(),
        ValueTag::Int | ValueTag::UInt | ValueTag::ArenaBigInt
    ) {
        return Ok(Some(input));
    }
    if name == "fabs"
        && let Some(abs) = abs_exact(input, store)
    {
        return Ok(Some(abs));
    }
    Ok(Some(ValueHandle::from_f64(f(need_f64(input, store)?))))
}

fn eval_math2(
    name: &str,
    a0: ValueHandle,
    a1: ValueHandle,
    store: &mut VmStore<'_>,
) -> Result<Option<ValueHandle>, String> {
    let f: fn(f64, f64) -> f64 = match name {
        "atan2" => libm::atan2,
        "copysign" => libm::copysign,
        "drem" | "remainder" => libm::remainder,
        "fdim" => libm::fdim,
        "fmax" => libm::fmax,
        "fmin" => libm::fmin,
        "fmod" => libm::fmod,
        "hypot" => libm::hypot,
        "jn" => |n, x| libm::jn(n as i32, x),
        "ldexp" | "scalbln" => clamped_ldexp,
        "nextafter" | "nexttoward" => libm::nextafter,
        "pow" => libm::pow,
        "yn" => |n, x| libm::yn(n as i32, x),
        "scalb" => |x, n| {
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
