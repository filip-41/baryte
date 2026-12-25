//! Single shared `no_std + alloc` scalar standard library serving SQL, `jq`, and `sq`
//! through a flat function-pointer dispatch table ([`STDLIB_TABLE`]).

/// Generates uniform [`BuiltinFn`] wrappers forwarding `(args, ctx, policy)` to a helper.
macro_rules! builtin_fns {
    ($vis:vis $helper:path; $($name:ident => ($($arg:expr),* $(,)?)),* $(,)?) => {
        $($vis fn $name(
            a: &[ColumnVector<'_>],
            c: &EvalContext<'_>,
            p: &mut ErrorPolicy<'_>,
        ) -> Result<ColumnVector<'static>, EngineError> {
            $helper(a, c, p, $($arg),*)
        })*
    };
}

mod datetime;
mod encoding;
mod math;
mod string;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use crate::ir::{
    BuiltinId, CmpMode, ErrorMode, EvalDialect, ExprArena, ExprId, ExprNode, FrameInterval,
    LogicMode, SortKey,
};
use crate::model::columnar::{
    BufferBackingList, ColumnData, ColumnVector, LogicalType, ScalarValue, StringView, TimeUnit,
    ValidityBitmap,
};

use super::EngineError;
use super::eval_ops::{cmp_scalars, extract_col_f64, extract_col_i64};
use super::filter::{ErrorMask, ErrorPolicy, EvalErrorCode};
use super::row_store::{append_arena_view, flush_arena_chunk};

pub(crate) use datetime::{
    CivilTm, days_from_civil_i64, days_in_month, epoch_secs_to_tm, format_strftime_tm,
    parse_digits_i64, parse_strptime_tm,
};
pub use datetime::{
    add_interval_timestamp_us, civil_from_days, day_of_year, days_from_civil, iso_week,
    parse_iso_date32, parse_iso_timestamp_us, weekday_from_days,
};
pub(crate) use encoding::{
    bytes_to_hex, hex_decode_bytes, html_escape_str, url_decode_bytes, url_encode_bytes,
};
pub use encoding::{fnv1a64_bytes, md5_bytes, sha256_bytes};
pub use string::{match_like, match_similar_to};

#[cfg(feature = "ops-query")]
pub(crate) fn scalar_type_of(v: &ScalarValue) -> LogicalType {
    v.logical_type()
}

/// Transient evaluation context passed to every batch built-in kernel.
#[derive(Debug)]
pub struct EvalContext<'a> {
    /// Active evaluation dialect (`Sql3vl`, `Jq2vl`, `Sq`).
    pub dialect: EvalDialect,
    /// Number of logical rows in the current batch.
    pub row_count: usize,
    /// Per-argument transient error masks captured under [`ErrorPolicy::Capture`].
    pub arg_errors: &'a [ErrorMask],
    /// Optional per-argument [`FrameInterval`] literals for temporal interval arithmetic.
    pub intervals: &'a [Option<FrameInterval>],
}

/// Uniform batch function pointer for all built-in scalar kernels.
pub type BuiltinFn = fn(
    &[ColumnVector<'_>],
    &EvalContext<'_>,
    &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError>;

/// Metadata + batch kernel entry inside [`STDLIB_TABLE`].
#[derive(Clone, Copy)]
pub struct BuiltinEntry {
    /// Built-in identifier matching its index in [`STDLIB_TABLE`].
    pub id: BuiltinId,
    /// Minimum accepted argument count.
    pub min_args: u8,
    /// Maximum accepted argument count (`u8::MAX` for variadic).
    pub max_args: u8,
    /// Batch evaluation kernel.
    pub eval: BuiltinFn,
}

macro_rules! e {
    ($id:ident, $min:expr, $max:expr, $f:path) => {
        BuiltinEntry {
            id: BuiltinId::$id,
            min_args: $min,
            max_args: $max,
            eval: $f,
        }
    };
}

/// Static flat dispatch table indexed directly by `BuiltinId as usize`.
pub const STDLIB_TABLE: [BuiltinEntry; BuiltinId::COUNT] = [
    e!(StrLen, 1, 1, string::eval_str_len),
    e!(Lower, 1, 1, string::eval_lower),
    e!(Upper, 1, 1, string::eval_upper),
    e!(Abs, 1, 1, math::eval_abs),
    e!(Coalesce, 1, 255, eval_coalesce_vec),
    e!(OctetLen, 1, 1, string::eval_octet_len),
    e!(Trim, 1, 2, string::eval_trim),
    e!(LTrim, 1, 2, string::eval_ltrim),
    e!(RTrim, 1, 2, string::eval_rtrim),
    e!(Substr, 2, 3, string::eval_substr),
    e!(Replace, 3, 3, string::eval_replace),
    e!(SplitPart, 3, 3, string::eval_split_part),
    e!(StringSplit, 2, 2, string::eval_string_split),
    e!(Concat, 0, 255, string::eval_concat),
    e!(ConcatWs, 1, 255, string::eval_concat_ws),
    e!(Instr, 2, 2, string::eval_instr),
    e!(StartsWith, 2, 2, string::eval_starts_with),
    e!(EndsWith, 2, 2, string::eval_ends_with),
    e!(Contains, 2, 2, string::eval_contains),
    e!(Left, 2, 2, string::eval_left),
    e!(Right, 2, 2, string::eval_right),
    e!(LPad, 2, 3, string::eval_lpad),
    e!(RPad, 2, 3, string::eval_rpad),
    e!(Reverse, 1, 1, string::eval_reverse),
    e!(Repeat, 2, 2, string::eval_repeat),
    e!(Like, 2, 3, string::eval_like),
    e!(ILike, 2, 3, string::eval_ilike),
    e!(SimilarTo, 2, 3, string::eval_similar_to),
    e!(Ceil, 1, 1, math::eval_ceil),
    e!(Floor, 1, 1, math::eval_floor),
    e!(Round, 1, 2, math::eval_round),
    e!(Trunc, 1, 2, math::eval_trunc),
    e!(Sqrt, 1, 1, math::eval_sqrt),
    e!(Cbrt, 1, 1, math::eval_cbrt),
    e!(Pow, 2, 2, math::eval_pow),
    e!(Exp, 1, 1, math::eval_exp),
    e!(Exp2, 1, 1, math::eval_exp2),
    e!(Ln, 1, 1, math::eval_ln),
    e!(Log10, 1, 1, math::eval_log10),
    e!(Log2, 1, 1, math::eval_log2),
    e!(Sin, 1, 1, math::eval_sin),
    e!(Cos, 1, 1, math::eval_cos),
    e!(Tan, 1, 1, math::eval_tan),
    e!(Asin, 1, 1, math::eval_asin),
    e!(Acos, 1, 1, math::eval_acos),
    e!(Atan, 1, 1, math::eval_atan),
    e!(Atan2, 2, 2, math::eval_atan2),
    e!(Sinh, 1, 1, math::eval_sinh),
    e!(Cosh, 1, 1, math::eval_cosh),
    e!(Tanh, 1, 1, math::eval_tanh),
    e!(Hypot, 2, 2, math::eval_hypot),
    e!(Sign, 1, 1, math::eval_sign),
    e!(Mod, 2, 2, math::eval_mod),
    e!(Pi, 0, 0, math::eval_pi),
    e!(IsNan, 1, 1, math::eval_isnan),
    e!(IsInfinite, 1, 1, math::eval_isinfinite),
    e!(Erf, 1, 1, math::eval_erf),
    e!(Erfc, 1, 1, math::eval_erfc),
    e!(Lgamma, 1, 1, math::eval_lgamma),
    e!(J0, 1, 1, math::eval_j0),
    e!(J1, 1, 1, math::eval_j1),
    e!(Jn, 2, 2, math::eval_jn),
    e!(Y0, 1, 1, math::eval_y0),
    e!(Y1, 1, 1, math::eval_y1),
    e!(Yn, 2, 2, math::eval_yn),
    e!(ParseDate, 1, 1, datetime::eval_parse_date),
    e!(ParseTimestamp, 1, 1, datetime::eval_parse_timestamp),
    e!(Strftime, 2, 2, datetime::eval_strftime),
    e!(Strptime, 2, 2, datetime::eval_strptime),
    e!(Extract, 2, 2, datetime::eval_extract),
    e!(DateTrunc, 2, 2, datetime::eval_date_trunc),
    e!(DateAdd, 2, 3, datetime::eval_date_add),
    e!(DateDiff, 3, 3, datetime::eval_date_diff),
    e!(ToTimestamp, 1, 1, datetime::eval_to_timestamp),
    e!(MakeDate, 3, 3, datetime::eval_make_date),
    e!(MakeTimestamp, 6, 6, datetime::eval_make_timestamp),
    e!(IntervalAdd, 2, 2, datetime::eval_interval_add),
    e!(IntervalSub, 2, 2, datetime::eval_interval_sub),
    e!(ToHex, 1, 1, encoding::eval_to_hex),
    e!(FromHex, 1, 1, encoding::eval_from_hex),
    e!(Base64Encode, 1, 1, encoding::eval_base64_encode),
    e!(Base64Decode, 1, 1, encoding::eval_base64_decode),
    e!(Base64UrlEncode, 1, 1, encoding::eval_base64url_encode),
    e!(Base64UrlDecode, 1, 1, encoding::eval_base64url_decode),
    e!(UrlEncode, 1, 1, encoding::eval_url_encode),
    e!(UrlDecode, 1, 1, encoding::eval_url_decode),
    e!(HtmlEscape, 1, 1, encoding::eval_html_escape),
    e!(Sha256, 1, 1, encoding::eval_sha256),
    e!(Md5, 1, 1, encoding::eval_md5),
    e!(Fnv1a64, 1, 1, encoding::eval_fnv1a64),
    e!(NullIf, 2, 2, eval_nullif),
    e!(IfNull, 2, 2, eval_coalesce_vec),
    e!(TypeOf, 1, 1, eval_typeof),
    e!(Greatest, 1, 255, eval_greatest),
    e!(Least, 1, 255, eval_least),
    e!(ConcatStrict, 0, 255, string::eval_concat_strict),
];

/// Dispatches `builtin` over evaluated `args` through [`STDLIB_TABLE`].
pub fn dispatch_builtin(
    builtin: BuiltinId,
    args: &[ColumnVector<'_>],
    ctx: &EvalContext<'_>,
    policy: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    let entry = &STDLIB_TABLE[builtin as usize];
    debug_assert_eq!(entry.id, builtin);
    if args.len() < entry.min_args as usize || args.len() > entry.max_args as usize {
        return Err(EngineError::InvalidPlan("invalid builtin argument count"));
    }
    (entry.eval)(args, ctx, policy)
}

#[inline]
pub(super) const fn is_signed_int(ty: &LogicalType) -> bool {
    matches!(ty, LogicalType::Int32 | LogicalType::Int64)
}

#[inline]
const fn is_num_int(ty: &LogicalType) -> bool {
    matches!(
        ty,
        LogicalType::Int32 | LogicalType::Int64 | LogicalType::UInt64
    )
}

/// Infers the output [`LogicalType`] of a [`BuiltinId`] call from its argument types.
pub fn infer_builtin_type(
    builtin: BuiltinId,
    arg_types: &[LogicalType],
    arena: &ExprArena,
    arg_ids: &[ExprId],
) -> Result<LogicalType, EngineError> {
    let entry = &STDLIB_TABLE[builtin as usize];
    if arg_types.len() < entry.min_args as usize || arg_types.len() > entry.max_args as usize {
        return Err(EngineError::InvalidPlan("invalid builtin argument count"));
    }
    if let Some(fixed) = builtin.fixed_return_type() {
        return Ok(fixed);
    }
    Ok(match builtin {
        BuiltinId::Abs | BuiltinId::NullIf => arg_types[0].unwrap_dict().clone(),
        BuiltinId::Sign => {
            if is_num_int(arg_types[0].unwrap_dict()) {
                LogicalType::Int64
            } else {
                LogicalType::Float64
            }
        }
        BuiltinId::Mod => {
            if is_signed_int(arg_types[0].unwrap_dict())
                && is_signed_int(arg_types[1].unwrap_dict())
            {
                LogicalType::Int64
            } else {
                LogicalType::Float64
            }
        }
        BuiltinId::Extract => {
            let is_epoch = arg_ids
                .first()
                .and_then(|&id| match arena.node(id)? {
                    ExprNode::Lit(i) => arena.lit(i),
                    _ => None,
                })
                .is_some_and(
                    |v| matches!(v, ScalarValue::Utf8(s) if s.eq_ignore_ascii_case("epoch")),
                );
            if is_epoch {
                LogicalType::Float64
            } else {
                LogicalType::Int64
            }
        }
        BuiltinId::DateTrunc
        | BuiltinId::DateAdd
        | BuiltinId::IntervalAdd
        | BuiltinId::IntervalSub => {
            let idx = match builtin {
                BuiltinId::DateTrunc => 1,
                BuiltinId::DateAdd if arg_types.len() == 3 => 2,
                _ => 0,
            };
            let is_date = arg_types[idx].unwrap_dict() == &LogicalType::Date32;
            let has_subday = matches!(builtin, BuiltinId::IntervalAdd | BuiltinId::IntervalSub)
                && arg_ids
                    .get(1)
                    .and_then(|&id| match arena.node(id)? {
                        ExprNode::Interval(iv_idx) => arena.interval(iv_idx),
                        _ => None,
                    })
                    .is_some_and(|iv| iv.nanos != 0);
            if is_date && !has_subday {
                LogicalType::Date32
            } else {
                LogicalType::Timestamp64 {
                    unit: TimeUnit::Microsecond,
                    tz_id: 0,
                }
            }
        }
        _ => common_type(arg_types),
    })
}

pub(crate) fn common_type(types: &[LogicalType]) -> LogicalType {
    use LogicalType as T;
    let mut acc: Option<LogicalType> = None;
    for raw in types {
        let ty = raw.unwrap_dict();
        if matches!(ty, T::Null) {
            continue;
        }
        acc = Some(match acc {
            None => ty.clone(),
            Some(prev) if &prev == ty => prev,
            Some(T::Int32) if *ty == T::Int64 => T::Int64,
            Some(T::Int64) if *ty == T::Int32 => T::Int64,
            Some(ref p)
                if (*p == T::Float64 && is_num_int(ty)) || (is_num_int(p) && *ty == T::Float64) =>
            {
                T::Float64
            }
            Some(_) => return T::Variant,
        });
    }
    acc.unwrap_or(T::Null)
}

#[inline]
pub(crate) fn mark_null(bm: &mut Option<ValidityBitmap>, len: usize, row: usize) {
    bm.get_or_insert_with(|| ValidityBitmap::all_valid(len))
        .set_null(row);
}

#[inline]
pub(crate) fn mark_absent(bm: &mut Option<Box<ValidityBitmap>>, len: usize, row: usize) {
    bm.get_or_insert_with(|| Box::new(ValidityBitmap::all_null(len)))
        .set_valid(row);
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum RowState {
    Valid,
    Null,
    Absent,
}

#[inline]
pub(crate) fn row_state(col: &ColumnVector<'_>, row: usize) -> RowState {
    if !col.is_valid(row) {
        return if col.is_absent(row) {
            RowState::Absent
        } else {
            RowState::Null
        };
    }
    match &col.data {
        ColumnData::Constant {
            value: ScalarValue::Null,
            ..
        } => RowState::Null,
        ColumnData::Constant {
            value: ScalarValue::Absent,
            ..
        } => RowState::Absent,
        ColumnData::Dictionary { keys, values } => row_state(values, keys.get(row)),
        _ => RowState::Valid,
    }
}

pub(crate) fn check_args_valid(
    args: &[ColumnVector<'_>],
    ctx: &EvalContext<'_>,
    row: usize,
    policy: &mut ErrorPolicy<'_>,
    val_bm: &mut Option<ValidityBitmap>,
    abs_bm: &mut Option<Box<ValidityBitmap>>,
) -> Result<bool, EngineError> {
    let cfg = ctx.dialect.config();
    for (ai, col) in args.iter().enumerate() {
        if let Some(code) = ctx.arg_errors.get(ai).and_then(|m| m.code_at(row)) {
            policy.record(row, code)?;
            mark_null(val_bm, ctx.row_count, row);
            return Ok(false);
        }
        match row_state(col, row) {
            RowState::Valid => {}
            RowState::Null => {
                mark_null(val_bm, ctx.row_count, row);
                return Ok(false);
            }
            RowState::Absent => {
                if cfg.err_mode == ErrorMode::ErrorOnAbsent {
                    policy.record(row, EvalErrorCode::AbsentInStrictOp)?;
                }
                if cfg.logic != LogicMode::Sql3vl {
                    mark_absent(abs_bm, ctx.row_count, row);
                }
                mark_null(val_bm, ctx.row_count, row);
                return Ok(false);
            }
        }
    }
    Ok(true)
}

#[inline]
pub(crate) fn row_str<'a>(col: &'a ColumnVector<'_>, row: usize) -> Option<&'a str> {
    core::str::from_utf8(row_bytes(col, row)?).ok()
}

#[inline]
pub(crate) fn row_bytes<'a>(col: &'a ColumnVector<'_>, row: usize) -> Option<&'a [u8]> {
    match &col.data {
        ColumnData::StringView { views, buffers } => Some(views[row].as_bytes(buffers.as_slice())),
        ColumnData::Dictionary { keys, values } => row_bytes(values, keys.get(row)),
        ColumnData::Constant {
            value: ScalarValue::Utf8(s),
            ..
        } => Some(s.as_bytes()),
        ColumnData::Constant {
            value: ScalarValue::Binary(b),
            ..
        } => Some(b.as_slice()),
        ColumnData::Variant(vc) => match vc.value_ref(row) {
            Some(crate::model::columnar::VariantRef::Str(b))
            | Some(crate::model::columnar::VariantRef::Binary(b)) => Some(b),
            _ => None,
        },
        _ => None,
    }
}

#[inline]
pub(crate) fn row_f64(col: &ColumnVector<'_>, row: usize) -> Option<f64> {
    extract_col_f64(col, row)
}

#[inline]
fn f64_to_i64_checked(f: f64) -> Option<i64> {
    // `i64::MAX as f64` rounds up to 2^63 (9_223_372_036_854_775_808.0), so strict `<` excludes it.
    (f.is_finite() && f >= (i64::MIN as f64) && f < 9_223_372_036_854_775_808.0).then_some(f as i64)
}

#[inline]
pub(crate) fn row_i64(col: &ColumnVector<'_>, row: usize) -> Option<i64> {
    extract_col_i64(col, row).or_else(|| match &col.data {
        ColumnData::FlatU64(v) => i64::try_from(v[row]).ok(),
        ColumnData::FlatF64(v) => f64_to_i64_checked(v[row]),
        ColumnData::Constant {
            value: ScalarValue::UInt64(u),
            ..
        } => i64::try_from(*u).ok(),
        ColumnData::Constant {
            value: ScalarValue::Float64(f),
            ..
        } => f64_to_i64_checked(*f),
        ColumnData::Dictionary { keys, values } => row_i64(values, keys.get(row)),
        _ => None,
    })
}

macro_rules! req_row {
    ($name:ident, $f:ident, $lt:lifetime, $ret:ty) => {
        #[inline]
        pub(super) fn $name<$lt>(
            col: &$lt ColumnVector<'_>,
            row: usize,
        ) -> Result<$ret, EvalErrorCode> {
            $f(col, row).ok_or(EvalErrorCode::TypeMismatch)
        }
    };
    ($name:ident, $f:ident, $ret:ty) => {
        #[inline]
        pub(super) fn $name(col: &ColumnVector<'_>, row: usize) -> Result<$ret, EvalErrorCode> {
            $f(col, row).ok_or(EvalErrorCode::TypeMismatch)
        }
    };
}
req_row!(req_str, row_str, 'a, &'a str);
req_row!(req_bytes, row_bytes, 'a, &'a [u8]);
req_row!(req_i64, row_i64, i64);
req_row!(req_f64, row_f64, f64);

#[inline]
pub(crate) fn scalar_to_f64(s: &ScalarValue) -> Option<f64> {
    match *s {
        ScalarValue::Float64(x) => Some(x),
        ScalarValue::Int64(x) => Some(x as f64),
        ScalarValue::Int32(x) => Some(f64::from(x)),
        ScalarValue::UInt64(x) => Some(x as f64),
        ScalarValue::Decimal128 { value, scale, .. } => {
            Some(super::eval_ops::decimal_to_f64(value, scale))
        }
        _ => None,
    }
}

/// Shared row-kernel builder for `Utf8` or `Binary` columns.
pub(crate) fn eval_bytes_rows(
    args: &[ColumnVector<'_>],
    ctx: &EvalContext<'_>,
    policy: &mut ErrorPolicy<'_>,
    logical_type: LogicalType,
    mut f: impl FnMut(usize) -> Result<Vec<u8>, EvalErrorCode>,
) -> Result<ColumnVector<'static>, EngineError> {
    let len = ctx.row_count;
    let (mut views, mut owned, mut buffers, mut val_bm, mut abs_bm) = (
        Vec::with_capacity(len),
        Vec::new(),
        BufferBackingList::Empty,
        None,
        None,
    );
    for row in 0..len {
        if !check_args_valid(args, ctx, row, policy, &mut val_bm, &mut abs_bm)? {
            views.push(StringView::EMPTY);
            continue;
        }
        match f(row) {
            Ok(bytes) => views.push(append_arena_view(&bytes, &mut owned, &mut buffers, None)?),
            Err(code) => {
                policy.record(row, code)?;
                mark_null(&mut val_bm, len, row);
                views.push(StringView::EMPTY);
            }
        }
    }
    flush_arena_chunk(&mut owned, &mut buffers, None)?;
    Ok(ColumnVector::with_validity_and_absent(
        logical_type,
        ColumnData::StringView {
            views,
            buffers: buffers.into_owned(),
        },
        val_bm,
        abs_bm,
    ))
}

/// Shared generic row-kernel builder for flat primitive columns where `Ok(None)` yields NULL.
pub(crate) fn eval_flat_opt_rows<T: Default>(
    args: &[ColumnVector<'_>],
    ctx: &EvalContext<'_>,
    policy: &mut ErrorPolicy<'_>,
    ty: LogicalType,
    wrap: fn(Vec<T>) -> ColumnData<'static>,
    mut f: impl FnMut(usize) -> Result<Option<T>, EvalErrorCode>,
) -> Result<ColumnVector<'static>, EngineError> {
    let len = ctx.row_count;
    let (mut out, mut val_bm, mut abs_bm) = (Vec::with_capacity(len), None, None);
    for row in 0..len {
        if !check_args_valid(args, ctx, row, policy, &mut val_bm, &mut abs_bm)? {
            out.push(T::default());
            continue;
        }
        match f(row) {
            Ok(Some(v)) => out.push(v),
            Ok(None) => {
                mark_null(&mut val_bm, len, row);
                out.push(T::default());
            }
            Err(code) => {
                policy.record(row, code)?;
                mark_null(&mut val_bm, len, row);
                out.push(T::default());
            }
        }
    }
    Ok(ColumnVector::with_validity_and_absent(
        ty,
        wrap(out),
        val_bm,
        abs_bm,
    ))
}

/// Shared generic row-kernel builder for flat primitive columns.
pub(crate) fn eval_flat_rows<T: Default>(
    args: &[ColumnVector<'_>],
    ctx: &EvalContext<'_>,
    policy: &mut ErrorPolicy<'_>,
    ty: LogicalType,
    wrap: fn(Vec<T>) -> ColumnData<'static>,
    mut f: impl FnMut(usize) -> Result<T, EvalErrorCode>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_flat_opt_rows(args, ctx, policy, ty, wrap, |row| f(row).map(Some))
}

/// Shared row-kernel builder for `FlatBool` columns.
pub(crate) fn eval_bool_rows(
    args: &[ColumnVector<'_>],
    ctx: &EvalContext<'_>,
    policy: &mut ErrorPolicy<'_>,
    mut f: impl FnMut(usize) -> Result<bool, EvalErrorCode>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_flat_rows(
        args,
        ctx,
        policy,
        LogicalType::Bool,
        ColumnData::FlatBool,
        |r| f(r).map(u8::from),
    )
}

macro_rules! flat_typed_rows {
    ($($name:ident, $elem:ty, $var:ident);* $(;)?) => {
        $(pub(crate) fn $name(
            a: &[ColumnVector<'_>],
            c: &EvalContext<'_>,
            p: &mut ErrorPolicy<'_>,
            ty: LogicalType,
            f: impl FnMut(usize) -> Result<$elem, EvalErrorCode>,
        ) -> Result<ColumnVector<'static>, EngineError> {
            eval_flat_rows(a, c, p, ty, ColumnData::$var, f)
        })*
    };
}
flat_typed_rows!(eval_i64_rows, i64, FlatI64; eval_i32_rows, i32, FlatI32;);

/// Converts a slice of owned [`ScalarValue`]s into a dense typed [`ColumnVector<'static>`].
pub(crate) fn scalars_to_column(
    target_ty: LogicalType,
    scalars: &[ScalarValue],
) -> Result<ColumnVector<'static>, EngineError> {
    use LogicalType as T;
    use ScalarValue as S;
    let len = scalars.len();
    let (mut val_bm, mut abs_bm) = (None, None);
    for (i, s) in scalars.iter().enumerate() {
        match s {
            S::Null => mark_null(&mut val_bm, len, i),
            S::Absent => {
                mark_null(&mut val_bm, len, i);
                mark_absent(&mut abs_bm, len, i);
            }
            _ => {}
        }
    }
    macro_rules! flat {
        ($var:ident, |$s:ident| $e:expr) => {
            ColumnData::$var(scalars.iter().map(|$s| $e).collect())
        };
    }
    let (out_ty, data) = match target_ty {
        T::Null => (
            T::Null,
            ColumnData::Constant {
                value: S::Null,
                len,
            },
        ),
        T::Bool => (
            T::Bool,
            flat!(FlatBool, |s| u8::from(matches!(s, S::Bool(true)))),
        ),
        ty @ (T::Int32 | T::Date32) => (
            ty,
            flat!(FlatI32, |s| match *s {
                S::Int32(x) | S::Date32(x) => x,
                S::Int64(x) => x as i32,
                _ => 0,
            }),
        ),
        T::Int64 => (
            T::Int64,
            flat!(FlatI64, |s| match *s {
                S::Int64(x) | S::Timestamp64 { ticks: x, .. } => x,
                S::Int32(x) | S::Date32(x) => i64::from(x),
                S::UInt64(x) => x as i64,
                _ => 0,
            }),
        ),
        ty @ T::Timestamp64 { unit, .. } => (
            ty,
            flat!(FlatI64, |s| match *s {
                S::Timestamp64 {
                    ticks, unit: su, ..
                } => convert_ts_ticks(ticks, su, unit),
                S::Date32(d) => date32_to_ticks(d, unit),
                S::Int64(x) => x,
                S::Int32(x) => i64::from(x),
                S::UInt64(x) => x as i64,
                _ => 0,
            }),
        ),
        T::UInt64 => (
            T::UInt64,
            flat!(FlatU64, |s| match *s {
                S::UInt64(x) => x,
                S::Int64(x) => x as u64,
                S::Int32(x) => x as u64,
                _ => 0,
            }),
        ),
        T::Float64 => (
            T::Float64,
            flat!(FlatF64, |s| scalar_to_f64(s).unwrap_or(0.0)),
        ),
        ty @ T::Decimal { scale, .. } => (
            ty,
            flat!(FlatI128, |s| {
                let (v, ss) = match *s {
                    S::Decimal128 {
                        value, scale: ss, ..
                    } => (value, ss),
                    S::Int128(v) => (v, 0),
                    S::Int64(x) => (i128::from(x), 0),
                    S::Int32(x) => (i128::from(x), 0),
                    S::UInt64(x) => (i128::from(x), 0),
                    _ => return 0,
                };
                rescale_decimal_i128(v, ss, scale)
            }),
        ),
        ty @ (T::Utf8 | T::Binary) => {
            let (mut views, mut owned, mut buffers) = (
                Vec::with_capacity(len),
                Vec::new(),
                BufferBackingList::Empty,
            );
            for s in scalars {
                let b: &[u8] = match s {
                    S::Utf8(st) => st.as_bytes(),
                    S::Binary(b) => b.as_slice(),
                    _ => b"",
                };
                views.push(append_arena_view(b, &mut owned, &mut buffers, None)?);
            }
            flush_arena_chunk(&mut owned, &mut buffers, None)?;
            (
                ty,
                ColumnData::StringView {
                    views,
                    buffers: buffers.into_owned(),
                },
            )
        }
        T::List(elem_ty) => {
            let (mut offsets, mut flat) = (Vec::with_capacity(len + 1), Vec::new());
            offsets.push(0u32);
            for s in scalars {
                if let S::List(xs) = s {
                    flat.extend(xs.iter().cloned());
                }
                offsets.push(flat.len() as u32);
            }
            let values = scalars_to_column((*elem_ty).clone(), &flat)?;
            (
                T::List(elem_ty),
                ColumnData::List {
                    offsets,
                    values: Box::new(values),
                },
            )
        }
        _ => (
            T::Variant,
            ColumnData::Variant(Box::new(
                crate::model::columnar::variant_column_from_scalars(scalars),
            )),
        ),
    };
    Ok(ColumnVector::with_validity_and_absent(
        out_ty, data, val_bm, abs_bm,
    ))
}

#[inline]
const fn date32_to_ticks(days: i32, unit: TimeUnit) -> i64 {
    let mul = match unit {
        TimeUnit::Second => 86_400i64,
        TimeUnit::Millisecond => 86_400_000i64,
        TimeUnit::Microsecond => 86_400_000_000i64,
        TimeUnit::Nanosecond => 86_400_000_000_000i64,
    };
    (days as i64).saturating_mul(mul)
}

#[inline]
const fn convert_ts_ticks(ticks: i64, src: TimeUnit, dst: TimeUnit) -> i64 {
    let us = datetime::ticks_to_us(ticks, src);
    match dst {
        TimeUnit::Second => us.div_euclid(1_000_000),
        TimeUnit::Millisecond => us.div_euclid(1_000),
        TimeUnit::Microsecond => us,
        TimeUnit::Nanosecond => match src {
            TimeUnit::Nanosecond => ticks,
            _ => us.saturating_mul(1_000),
        },
    }
}

#[inline]
fn rescale_decimal_i128(val: i128, src_scale: i8, dst_scale: i8) -> i128 {
    let diff = i32::from(dst_scale) - i32::from(src_scale);
    if diff == 0 || val == 0 {
        val
    } else if diff > 0 {
        let sat = if val < 0 { i128::MIN } else { i128::MAX };
        10i128
            .checked_pow(diff as u32)
            .map_or(sat, |f| val.saturating_mul(f))
    } else {
        10i128.checked_pow((-diff) as u32).map_or(0, |f| val / f)
    }
}

fn eval_variadic_fold(
    args: &[ColumnVector<'_>],
    ctx: &EvalContext<'_>,
    policy: &mut ErrorPolicy<'_>,
    short_circuit: bool,
    mut combine: impl FnMut(ScalarValue, ScalarValue) -> ScalarValue,
) -> Result<ColumnVector<'static>, EngineError> {
    let types: Vec<LogicalType> = args.iter().map(|c| c.logical_type.clone()).collect();
    let mut out = Vec::with_capacity(ctx.row_count);
    for row in 0..ctx.row_count {
        let (mut acc, mut errored) = (None, false);
        for (ai, col) in args.iter().enumerate() {
            if let Some(code) = ctx.arg_errors.get(ai).and_then(|m| m.code_at(row)) {
                policy.record(row, code)?;
                errored = true;
                break;
            }
            if row_state(col, row) != RowState::Valid {
                continue;
            }
            let val = col.slice_row_typed_scalar(row);
            acc = Some(match acc {
                None => val,
                Some(cur) => combine(cur, val),
            });
            if short_circuit {
                break;
            }
        }
        out.push(if errored {
            ScalarValue::Null
        } else {
            acc.unwrap_or(ScalarValue::Null)
        });
    }
    scalars_to_column(common_type(&types), &out)
}

builtin_fns! {
    eval_variadic_fold;
    eval_coalesce_vec => (true, |cur, _| cur),
}

fn eval_nullif(
    args: &[ColumnVector<'_>],
    ctx: &EvalContext<'_>,
    policy: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    let key = SortKey::asc(0);
    let mut out = Vec::with_capacity(ctx.row_count);
    for row in 0..ctx.row_count {
        if let Some(code) = (0..2).find_map(|i| ctx.arg_errors.get(i)?.code_at(row)) {
            policy.record(row, code)?;
            out.push(ScalarValue::Null);
            continue;
        }
        let (a, b) = (
            args[0].slice_row_typed_scalar(row),
            args[1].slice_row_typed_scalar(row),
        );
        let is_nan = |v: &ScalarValue| matches!(*v, ScalarValue::Float64(f) if f.is_nan());
        let eq = !(ctx.dialect == EvalDialect::Sql3vl && (is_nan(&a) || is_nan(&b)))
            && !a.is_null_or_absent()
            && !b.is_null_or_absent()
            && cmp_scalars(&a, &b, &key, ctx.dialect.cmp_mode()) == core::cmp::Ordering::Equal;
        out.push(if a.is_null_or_absent() || eq {
            ScalarValue::Null
        } else {
            a
        });
    }
    scalars_to_column(args[0].logical_type.unwrap_dict().clone(), &out)
}

fn eval_typeof(
    args: &[ColumnVector<'_>],
    ctx: &EvalContext<'_>,
    policy: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    use ScalarValue as S;
    let (len, mut views, mut val_bm) = (ctx.row_count, Vec::with_capacity(ctx.row_count), None);
    for row in 0..len {
        if let Some(code) = ctx.arg_errors.first().and_then(|m| m.code_at(row)) {
            policy.record(row, code)?;
            mark_null(&mut val_bm, len, row);
            views.push(StringView::EMPTY);
            continue;
        }
        let label = match args[0].slice_row_typed_scalar(row) {
            S::Null => "NULL",
            S::Absent => "ABSENT",
            S::Bool(_) => "BOOLEAN",
            S::Int32(_) => "INTEGER",
            S::Int64(_) => "BIGINT",
            S::UInt64(_) => "UBIGINT",
            S::Int128(_) => "HUGEINT",
            S::Decimal128 { .. } => "DECIMAL",
            S::Float64(_) => "DOUBLE",
            S::Date32(_) => "DATE",
            S::Timestamp64 { .. } => "TIMESTAMP",
            S::Utf8(_) => "VARCHAR",
            S::Binary(_) => "BLOB",
            S::Variant(_) => "VARIANT",
            S::List(_) => "LIST",
            S::Struct(_) => "STRUCT",
        };
        views.push(StringView::new_inline(label.as_bytes()));
    }
    Ok(ColumnVector::with_validity(
        LogicalType::Utf8,
        ColumnData::StringView {
            views,
            buffers: BufferBackingList::Empty,
        },
        val_bm,
    ))
}

fn eval_extremum(
    args: &[ColumnVector<'_>],
    ctx: &EvalContext<'_>,
    policy: &mut ErrorPolicy<'_>,
    want_max: bool,
) -> Result<ColumnVector<'static>, EngineError> {
    let (key, cmp_mode, target) = (
        SortKey::asc(0),
        if ctx.dialect == EvalDialect::Jq2vl {
            CmpMode::JqTotalOrder
        } else {
            CmpMode::Sql3vl
        },
        if want_max {
            core::cmp::Ordering::Greater
        } else {
            core::cmp::Ordering::Less
        },
    );
    eval_variadic_fold(args, ctx, policy, false, |cur, val| {
        if cmp_scalars(&val, &cur, &key, cmp_mode) == target {
            val
        } else {
            cur
        }
    })
}

builtin_fns! {
    eval_extremum;
    eval_greatest => (true),
    eval_least => (false),
}

/// Evaluates a single constant-argument built-in call for compile-time constant folding.
#[must_use]
pub fn fold_const_builtin(
    builtin: BuiltinId,
    args: &[ScalarValue],
    dialect: EvalDialect,
) -> Option<ScalarValue> {
    let cols: Vec<ColumnVector<'static>> = args
        .iter()
        .map(|s| {
            let (v, a) = match s {
                ScalarValue::Null => (Some(ValidityBitmap::all_null(1)), None),
                ScalarValue::Absent => (
                    Some(ValidityBitmap::all_null(1)),
                    Some(Box::new(ValidityBitmap::all_valid(1))),
                ),
                _ => (None, None),
            };
            ColumnVector::with_validity_and_absent(
                s.logical_type(),
                ColumnData::Constant {
                    value: s.clone(),
                    len: 1,
                },
                v,
                a,
            )
        })
        .collect();
    let ctx = EvalContext {
        dialect,
        row_count: 1,
        arg_errors: &[],
        intervals: &[],
    };
    let mut policy = ErrorPolicy::FailFast;
    let val = dispatch_builtin(builtin, &cols, &ctx, &mut policy)
        .ok()?
        .slice_row_typed_scalar(0);
    (!matches!(val, ScalarValue::Float64(f) if f.is_nan())).then_some(val)
}

pub(crate) fn scalar_to_string(v: &ScalarValue) -> String {
    use ScalarValue as S;
    match v {
        S::Null | S::Absent => String::new(),
        S::Bool(b) => String::from(if *b { "true" } else { "false" }),
        S::Int32(x) => alloc::format!("{x}"),
        S::Int64(x) => alloc::format!("{x}"),
        S::UInt64(x) => alloc::format!("{x}"),
        S::Int128(x) => alloc::format!("{x}"),
        S::Float64(x) => alloc::format!("{x}"),
        S::Decimal128 { value, scale, .. } if *scale == 0 => alloc::format!("{value}"),
        S::Decimal128 { value, scale, .. } if *scale < 0 => {
            if *value == 0 {
                String::from("0")
            } else {
                alloc::format!("{value}{}", "0".repeat((-i32::from(*scale)) as usize))
            }
        }
        S::Decimal128 { value, scale, .. } => {
            let (s, sign, digits) = (
                *scale as usize,
                if *value < 0 { "-" } else { "" },
                alloc::format!("{}", value.unsigned_abs()),
            );
            if digits.len() <= s {
                alloc::format!("{sign}0.{}{digits}", "0".repeat(s - digits.len()))
            } else {
                let (hi, lo) = digits.split_at(digits.len() - s);
                alloc::format!("{sign}{hi}.{lo}")
            }
        }
        S::Date32(d) => {
            let (y, m, day) = civil_from_days(*d);
            let mut out = String::with_capacity(11);
            datetime::write_year4(&mut out, y);
            let _ = core::fmt::Write::write_fmt(&mut out, format_args!("-{m:02}-{day:02}"));
            out
        }
        S::Timestamp64 { ticks, unit, .. } => {
            datetime::format_iso_timestamp_us(datetime::ticks_to_us(*ticks, *unit))
        }
        S::Utf8(s) => s.clone(),
        S::Binary(b) => encoding::bytes_to_hex(b),
        S::Variant(v) => alloc::format!("<variant:{}B>", v.len()),
        S::List(xs) => alloc::format!(
            "[{}]",
            xs.iter()
                .map(scalar_to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        S::Struct(fs) => alloc::format!(
            "{{{}}}",
            fs.iter()
                .map(|(k, v)| alloc::format!("{k}: {}", scalar_to_string(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::columnar::DictKeys;

    #[test]
    fn row_i64_rejects_non_finite_and_handles_dict_f64_u64() {
        let f64_col = ColumnVector::new(
            LogicalType::Float64,
            ColumnData::FlatF64(alloc::vec![
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
                1e30,
                42.0
            ]),
        );
        assert_eq!(row_i64(&f64_col, 0), None);
        assert_eq!(row_i64(&f64_col, 1), None);
        assert_eq!(row_i64(&f64_col, 2), None);
        assert_eq!(row_i64(&f64_col, 3), None);
        assert_eq!(row_i64(&f64_col, 4), Some(42));

        let const_nan = ColumnVector::new(
            LogicalType::Float64,
            ColumnData::Constant {
                value: ScalarValue::Float64(f64::NAN),
                len: 1,
            },
        );
        assert_eq!(row_i64(&const_nan, 0), None);

        let dict_f64 = ColumnVector::new(
            LogicalType::Dict {
                key_bits: 8,
                value_type: Box::new(LogicalType::Float64),
            },
            ColumnData::Dictionary {
                keys: DictKeys::from_u32_vec(alloc::vec![0, 1], 2),
                values: alloc::sync::Arc::new(ColumnVector::new(
                    LogicalType::Float64,
                    ColumnData::FlatF64(alloc::vec![7.0, f64::NAN]),
                )),
            },
        );
        assert_eq!(row_i64(&dict_f64, 0), Some(7));
        assert_eq!(row_i64(&dict_f64, 1), None);

        let dict_u64 = ColumnVector::new(
            LogicalType::Dict {
                key_bits: 8,
                value_type: Box::new(LogicalType::UInt64),
            },
            ColumnData::Dictionary {
                keys: DictKeys::from_u32_vec(alloc::vec![0, 1], 2),
                values: alloc::sync::Arc::new(ColumnVector::new(
                    LogicalType::UInt64,
                    ColumnData::FlatU64(alloc::vec![99, u64::MAX]),
                )),
            },
        );
        assert_eq!(row_i64(&dict_u64, 0), Some(99));
        assert_eq!(row_i64(&dict_u64, 1), None);
    }

    #[test]
    fn rescale_decimal_and_scalar_to_string_edge_cases() {
        assert_eq!(rescale_decimal_i128(-5, 0, 50), i128::MIN);
        assert_eq!(rescale_decimal_i128(0, 0, 50), 0);
        assert_eq!(rescale_decimal_i128(5, 0, 50), i128::MAX);

        assert_eq!(
            scalar_to_string(&ScalarValue::Decimal128 {
                value: 5,
                precision: 10,
                scale: -2,
            }),
            "500"
        );
        assert_eq!(
            scalar_to_string(&ScalarValue::Decimal128 {
                value: -5,
                precision: 10,
                scale: -2,
            }),
            "-500"
        );
        assert_eq!(
            scalar_to_string(&ScalarValue::Decimal128 {
                value: 123,
                precision: 38,
                scale: 40,
            }),
            "0.0000000000000000000000000000000000000123"
        );
    }
}
