//! SQL binder type inference, dictionary unwrapping, and type unification helpers.

use crate::ir::BuiltinId;
use crate::model::columnar::{LogicalType, ScalarValue, TimeUnit};

use super::super::ast::{ExprKind, SqlExpr};

pub(super) fn scalar_type(v: &ScalarValue) -> LogicalType {
    match v {
        ScalarValue::Struct(_) => LogicalType::Variant,
        other => other.logical_type(),
    }
}

pub(super) fn unwrap_dict(ty: &LogicalType) -> &LogicalType {
    ty.unwrap_dict()
}

pub(super) fn is_numeric_type(ty: &LogicalType) -> bool {
    ty.is_numeric()
}

pub(super) fn is_string_vs_number(a: &LogicalType, b: &LogicalType) -> bool {
    let (a, b) = (unwrap_dict(a), unwrap_dict(b));
    (matches!(a, LogicalType::Utf8) && is_numeric_type(b))
        || (is_numeric_type(a) && matches!(b, LogicalType::Utf8))
}

pub(super) fn unify_types(a: &LogicalType, b: &LogicalType) -> LogicalType {
    let (a, b) = (unwrap_dict(a), unwrap_dict(b));
    if matches!(a, LogicalType::Null) {
        return b.clone();
    }
    if matches!(b, LogicalType::Null) || a == b {
        return a.clone();
    }
    match (a, b) {
        (LogicalType::Int32, LogicalType::Int64) | (LogicalType::Int64, LogicalType::Int32) => {
            LogicalType::Int64
        }
        (x, LogicalType::Float64) | (LogicalType::Float64, x) if is_numeric_type(x) => {
            LogicalType::Float64
        }
        (LogicalType::Decimal { scale: s1, .. }, LogicalType::Decimal { scale: s2, .. }) => {
            LogicalType::Decimal {
                precision: 38,
                scale: (*s1).max(*s2),
            }
        }
        (
            LogicalType::Int32 | LogicalType::Int64 | LogicalType::UInt64,
            LogicalType::Decimal { scale, .. },
        )
        | (
            LogicalType::Decimal { scale, .. },
            LogicalType::Int32 | LogicalType::Int64 | LogicalType::UInt64,
        ) => LogicalType::Decimal {
            precision: 38,
            scale: *scale,
        },
        (LogicalType::Date32, ts @ LogicalType::Timestamp64 { .. })
        | (ts @ LogicalType::Timestamp64 { .. }, LogicalType::Date32) => ts.clone(),
        _ => LogicalType::Variant,
    }
}

pub(super) fn infer_sql_builtin_type(
    bi: BuiltinId,
    arg_types: &[LogicalType],
    args: &[SqlExpr],
) -> LogicalType {
    if let Some(fixed) = bi.fixed_return_type() {
        return fixed;
    }
    match bi {
        BuiltinId::Abs | BuiltinId::NullIf => {
            arg_types.first().cloned().unwrap_or(LogicalType::Float64)
        }
        BuiltinId::Sign => match arg_types.first() {
            Some(LogicalType::Int32 | LogicalType::Int64 | LogicalType::UInt64) => {
                LogicalType::Int64
            }
            _ => LogicalType::Float64,
        },
        BuiltinId::Mod => {
            if matches!(
                arg_types.first(),
                Some(LogicalType::Int32 | LogicalType::Int64)
            ) && matches!(
                arg_types.get(1),
                Some(LogicalType::Int32 | LogicalType::Int64)
            ) {
                LogicalType::Int64
            } else {
                LogicalType::Float64
            }
        }
        BuiltinId::Extract => {
            if args.first().is_some_and(|e| {
                matches!(&e.kind, ExprKind::Lit(ScalarValue::Utf8(s)) if s.eq_ignore_ascii_case("epoch"))
            }) {
                LogicalType::Float64
            } else {
                LogicalType::Int64
            }
        }
        BuiltinId::DateTrunc => {
            if matches!(arg_types.get(1), Some(LogicalType::Date32)) {
                LogicalType::Date32
            } else {
                LogicalType::Timestamp64 {
                    unit: TimeUnit::Microsecond,
                    tz_id: 0,
                }
            }
        }
        BuiltinId::DateAdd | BuiltinId::IntervalAdd | BuiltinId::IntervalSub => {
            let ti = if bi == BuiltinId::DateAdd && arg_types.len() == 3 {
                2
            } else {
                0
            };
            if matches!(arg_types.get(ti), Some(LogicalType::Date32)) {
                LogicalType::Date32
            } else {
                LogicalType::Timestamp64 {
                    unit: TimeUnit::Microsecond,
                    tz_id: 0,
                }
            }
        }
        BuiltinId::Coalesce | BuiltinId::IfNull | BuiltinId::Greatest | BuiltinId::Least => {
            arg_types
                .iter()
                .fold(LogicalType::Null, |acc, t| unify_types(&acc, t))
        }
        _ => LogicalType::Float64,
    }
}
