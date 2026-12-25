//! SQL binder type helpers delegating shared type unification to [`crate::ir`].

use crate::model::columnar::{LogicalType, ScalarValue};

pub(super) use crate::ir::unify_logical_types as unify_types;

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
