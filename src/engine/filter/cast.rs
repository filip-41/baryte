//! Vectorized `CAST` evaluation with exact `TimeUnit` temporal conversion and decimal parsing.

use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::model::columnar::{
    BufferBackingList, ColumnData, ColumnVector, LogicalType, ScalarValue, StringView, TimeUnit,
    ValidityBitmap,
};

use super::super::EngineError;
use super::super::row_store::{append_arena_view, flush_arena_chunk};
use super::super::stdlib::{mark_null, parse_iso_date32, parse_iso_timestamp_us, scalar_to_string};
use super::{
    ErrorMask, ErrorPolicy, EvalErrorCode, materialize_flat_if_needed, null_const_col,
    propagate_arg_errors,
};

#[inline]
fn decimal_scale_to_int(raw: i128, scale: i8) -> Option<i128> {
    if scale == 0 {
        return Some(raw);
    }
    if scale > 0 {
        let Some(div) = 10u128.checked_pow(scale as u32) else {
            return Some(0);
        };
        let abs = raw.unsigned_abs();
        let rounded = abs / div + u128::from((abs % div) >= div / 2);
        let mag = i128::try_from(rounded).ok()?;
        Some(if raw < 0 { -mag } else { mag })
    } else {
        let mul = 10i128.checked_pow((-i32::from(scale)) as u32)?;
        raw.checked_mul(mul)
    }
}

#[inline]
fn decimal_scale_to_f64(raw: i128, scale: i8) -> f64 {
    if scale == 0 {
        return raw as f64;
    }
    let factor = libm::pow(10.0, f64::from(scale.unsigned_abs()));
    if scale > 0 {
        (raw as f64) / factor
    } else {
        (raw as f64) * factor
    }
}

#[inline]
fn fits_decimal_precision(val: i128, precision: u8) -> Option<i128> {
    if precision == 0 || precision > 38 {
        return Some(val);
    }
    let lim = 10u128.pow(u32::from(precision));
    (val.unsigned_abs() < lim).then_some(val)
}

fn format_decimal(raw: i128, scale: i8) -> String {
    if scale == 0 {
        return raw.to_string();
    }
    if scale < 0 {
        if raw == 0 {
            return String::from("0");
        }
        let mut s = raw.to_string();
        for _ in 0..(-i32::from(scale)) {
            s.push('0');
        }
        return s;
    }
    let sc = scale as usize;
    let abs = raw.unsigned_abs();
    let sign = if raw < 0 { "-" } else { "" };
    if let Some(div) = 10u128.checked_pow(scale as u32) {
        let int_p = abs / div;
        let frac_p = abs % div;
        alloc::format!("{sign}{int_p}.{frac_p:0>sc$}")
    } else {
        let digits = abs.to_string();
        let pad = sc.saturating_sub(digits.len());
        let mut s = String::with_capacity(sign.len() + 2 + pad + digits.len());
        s.push_str(sign);
        s.push_str("0.");
        for _ in 0..pad {
            s.push('0');
        }
        s.push_str(&digits);
        s
    }
}

fn parse_decimal_str(raw: &str, target_scale: i8) -> Option<i128> {
    let s = raw.trim();
    let (neg, rest) = s
        .strip_prefix('-')
        .map_or_else(|| (false, s.strip_prefix('+').unwrap_or(s)), |r| (true, r));
    let (int_p, frac_p) = rest.split_once('.').unwrap_or((rest, ""));
    if int_p.is_empty() && frac_p.is_empty() {
        return None;
    }
    let mut digits = 0i128;
    for b in int_p.bytes().chain(frac_p.bytes()) {
        if !b.is_ascii_digit() {
            return None;
        }
        digits = digits.checked_mul(10)?.checked_add(i128::from(b - b'0'))?;
    }
    let diff = i32::from(target_scale) - frac_p.len() as i32;
    let scaled = if diff >= 0 {
        digits.checked_mul(10i128.checked_pow(diff as u32)?)?
    } else {
        let div = 10i128.checked_pow((-diff) as u32)?;
        digits / div + i128::from((digits % div) * 2 >= div)
    };
    Some(if neg { -scaled } else { scaled })
}

struct CastCtx<'a, 'b, 'src> {
    flat: &'a ColumnVector<'src>,
    to: &'a LogicalType,
    len: usize,
    val_bm: Option<ValidityBitmap>,
    abs_bm: Option<Box<ValidityBitmap>>,
    policy: &'a mut ErrorPolicy<'b>,
}

impl CastCtx<'_, '_, '_> {
    #[inline]
    fn all_null(&self) -> Option<ValidityBitmap> {
        (self.len > 0).then(|| ValidityBitmap::all_null(self.len))
    }

    #[inline]
    fn finish<'src>(&mut self, data: ColumnData<'src>) -> ColumnVector<'src> {
        ColumnVector::with_validity_and_absent(
            self.to.clone(),
            data,
            self.val_bm.take(),
            self.abs_bm.take(),
        )
    }

    #[inline]
    fn rows<T: Copy>(
        &mut self,
        zero: T,
        mut f: impl FnMut(usize) -> Option<T>,
    ) -> Result<Vec<T>, EngineError> {
        let mut out = Vec::with_capacity(self.len);
        for i in 0..self.len {
            if self.val_bm.as_ref().is_some_and(|bm| !bm.is_valid(i)) {
                out.push(zero);
            } else if let Some(v) = f(i) {
                out.push(v);
            } else {
                self.policy.record(i, EvalErrorCode::InvalidCast)?;
                mark_null(&mut self.val_bm, self.len, i);
                out.push(zero);
            }
        }
        Ok(out)
    }

    fn scalar_rows<'src, T: Copy>(
        &mut self,
        zero: T,
        wrap: fn(Vec<T>) -> ColumnData<'src>,
        mut f: impl FnMut(ScalarValue) -> Option<T>,
    ) -> Result<ColumnVector<'src>, EngineError> {
        let flat = self.flat;
        let out = self.rows(zero, |i| f(flat.slice_row_typed_scalar(i)))?;
        Ok(self.finish(wrap(out)))
    }

    fn num<'src, T: Copy + core::str::FromStr>(
        &mut self,
        zero: T,
        from_int: fn(i128) -> Option<T>,
        from_f64: fn(f64) -> Option<T>,
        from_dec: fn(i128, i8) -> Option<T>,
        wrap: fn(Vec<T>) -> ColumnData<'src>,
    ) -> Result<ColumnVector<'src>, EngineError> {
        let src_dec_scale = match self.flat.logical_type {
            LogicalType::Decimal { scale, .. } if scale != 0 => Some(scale),
            _ => None,
        };
        macro_rules! ints {
            ($($v:ident),+) => {
                match &self.flat.data {
                    $(ColumnData::$v(v) => match src_dec_scale {
                        Some(sc) => self.rows(zero, |i| from_dec(i128::from(v[i]), sc))?,
                        None => self.rows(zero, |i| from_int(i128::from(v[i])))?,
                    },)+
                    ColumnData::FlatF64(v) => self.rows(zero, |i| from_f64(v[i]))?,
                    ColumnData::FlatBool(v) => self.rows(zero, |i| from_int(i128::from(v[i] != 0)))?,
                    ColumnData::StringView { views, buffers } => self.rows(zero, |i| {
                        core::str::from_utf8(views[i].as_bytes(buffers)).ok()?.trim().parse::<T>().ok()
                    })?,
                    ColumnData::Constant { value, .. } if value.is_null_or_absent() => vec![zero; self.len],
                    ColumnData::Constant {
                        value: ScalarValue::Decimal128 { value, scale, .. },
                        ..
                    } => match from_dec(*value, *scale) {
                        Some(p) => vec![p; self.len],
                        None => {
                            self.policy.record_all(self.len, EvalErrorCode::InvalidCast)?;
                            self.val_bm = self.all_null();
                            self.abs_bm = None;
                            vec![zero; self.len]
                        }
                    },
                    ColumnData::Constant { value: ScalarValue::Utf8(s), .. } => match s.trim().parse::<T>() {
                        Ok(p) => vec![p; self.len],
                        Err(_) => {
                            self.policy.record_all(self.len, EvalErrorCode::InvalidCast)?;
                            self.val_bm = self.all_null();
                            self.abs_bm = None;
                            vec![zero; self.len]
                        }
                    },
                    _ => {
                        self.policy.record_all(self.len, EvalErrorCode::InvalidCast)?;
                        return Ok(ColumnVector::with_validity(self.to.clone(), wrap(vec![zero; self.len]), self.all_null()));
                    }
                }
            };
        }
        let out = ints!(FlatI32, FlatI64, FlatU64, FlatI128);
        Ok(self.finish(wrap(out)))
    }
}

pub(super) fn eval_cast<'src>(
    src: &ColumnVector<'src>,
    src_err: &ErrorMask,
    to: &LogicalType,
    len: usize,
    mut policy: ErrorPolicy<'_>,
) -> Result<ColumnVector<'src>, EngineError> {
    if &src.logical_type == to
        && !matches!(src.data, ColumnData::Dictionary { .. })
        && !src_err.any_error()
    {
        return Ok(src.clone());
    }
    let flat = materialize_flat_if_needed(src, len);
    let (mut val_bm, mut abs_bm) = (
        flat.validity().cloned(),
        flat.absent().cloned().map(Box::new),
    );
    if let ColumnData::Constant { value, .. } = &flat.data
        && value.is_null_or_absent()
        && len > 0
    {
        val_bm = Some(ValidityBitmap::all_null(len));
        if value.is_absent() {
            abs_bm = Some(Box::new(ValidityBitmap::all_valid(len)));
        }
    }
    propagate_arg_errors(src_err, len, &mut val_bm, &mut abs_bm, &mut policy)?;
    let mut ctx = CastCtx {
        flat: &flat,
        to,
        len,
        val_bm,
        abs_bm,
        policy: &mut policy,
    };

    match to {
        LogicalType::Int64 => ctx.num(
            0i64,
            |x| i64::try_from(x).ok(),
            |f| {
                (-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0)
                    .contains(&f)
                    .then_some(f as i64)
            },
            |x, sc| decimal_scale_to_int(x, sc).and_then(|v| i64::try_from(v).ok()),
            ColumnData::FlatI64,
        ),
        LogicalType::UInt64 => ctx.num(
            0u64,
            |x| u64::try_from(x).ok(),
            |f| {
                (0.0..18_446_744_073_709_551_616.0)
                    .contains(&f)
                    .then_some(f as u64)
            },
            |x, sc| decimal_scale_to_int(x, sc).and_then(|v| u64::try_from(v).ok()),
            ColumnData::FlatU64,
        ),
        LogicalType::Int32 => ctx.num(
            0i32,
            |x| i32::try_from(x).ok(),
            |f| {
                (f64::from(i32::MIN)..=f64::from(i32::MAX))
                    .contains(&f)
                    .then_some(f as i32)
            },
            |x, sc| decimal_scale_to_int(x, sc).and_then(|v| i32::try_from(v).ok()),
            ColumnData::FlatI32,
        ),
        LogicalType::Float64 => ctx.num(
            0.0f64,
            |x| Some(x as f64),
            Some,
            |x, sc| Some(decimal_scale_to_f64(x, sc)),
            ColumnData::FlatF64,
        ),
        LogicalType::Timestamp64 { unit: du, .. } => {
            let day = 86_400i128 * du.ticks_per_sec();
            ctx.scalar_rows(0i64, ColumnData::FlatI64, |s| match s {
                ScalarValue::Timestamp64 { ticks, unit, .. } => unit.convert_ticks(ticks, *du),
                ScalarValue::Int64(ticks) => Some(ticks),
                ScalarValue::Date32(d) => i128::from(d)
                    .checked_mul(day)
                    .and_then(|v| i64::try_from(v).ok()),
                ScalarValue::Utf8(s) => parse_iso_timestamp_us(&s)
                    .and_then(|us| TimeUnit::Microsecond.convert_ticks(us, *du)),
                _ => None,
            })
        }
        LogicalType::Date32 => ctx.scalar_rows(0i32, ColumnData::FlatI32, |s| match s {
            ScalarValue::Date32(d) | ScalarValue::Int32(d) => Some(d),
            ScalarValue::Timestamp64 { ticks, unit, .. } => {
                i32::try_from(i128::from(ticks).div_euclid(86_400i128 * unit.ticks_per_sec())).ok()
            }
            ScalarValue::Utf8(s) => parse_iso_date32(&s),
            _ => None,
        }),
        LogicalType::Decimal { precision, scale } => {
            let (prec, sc) = (*precision, *scale);
            let mul_opt = 10i128.checked_pow(sc.unsigned_abs() as u32);
            let mul_f = libm::pow(10.0, f64::from(sc.unsigned_abs()));
            let scale_i = |x: i128| {
                let mul = mul_opt?;
                let scaled = if sc >= 0 {
                    x.checked_mul(mul)?
                } else {
                    x / mul
                };
                fits_decimal_precision(scaled, prec)
            };
            ctx.scalar_rows(0i128, ColumnData::FlatI128, |s| match s {
                ScalarValue::Int32(x) => scale_i(i128::from(x)),
                ScalarValue::Int64(x) => scale_i(i128::from(x)),
                ScalarValue::UInt64(x) => scale_i(i128::from(x)),
                ScalarValue::Float64(f) => {
                    if !f.is_finite() {
                        return None;
                    }
                    let scaled = if sc >= 0 { f * mul_f } else { f / mul_f };
                    if !scaled.is_finite() {
                        return None;
                    }
                    let rounded = libm::round(scaled);
                    const I128_BOUND: f64 = 170_141_183_460_469_231_731_687_303_715_884_105_728.0;
                    if !(-I128_BOUND..I128_BOUND).contains(&rounded) {
                        return None;
                    }
                    fits_decimal_precision(rounded as i128, prec)
                }
                ScalarValue::Decimal128 {
                    value, scale: s, ..
                } => {
                    let res = match i32::from(sc) - i32::from(s) {
                        0 => Some(value),
                        d if d > 0 => 10i128
                            .checked_pow(d as u32)
                            .and_then(|f| value.checked_mul(f)),
                        d => 10i128.checked_pow((-d) as u32).map(|f| value / f),
                    }?;
                    fits_decimal_precision(res, prec)
                }
                ScalarValue::Utf8(s) => {
                    parse_decimal_str(&s, sc).and_then(|v| fits_decimal_precision(v, prec))
                }
                _ => None,
            })
        }
        LogicalType::Bool => {
            macro_rules! nz { ($($v:ident : $z:expr),+) => { match &flat.data {
                ColumnData::FlatBool(v) => v.clone(),
                $(ColumnData::$v(v) => v.iter().map(|&x| u8::from(x != $z)).collect(),)+
                ColumnData::Constant { value, .. } if value.is_null_or_absent() => vec![0; len],
                ColumnData::StringView { views, buffers } => ctx.rows(0u8, |i| {
                    match core::str::from_utf8(views[i].as_bytes(buffers)).ok()?.trim().to_ascii_lowercase().as_str() {
                        "true" | "1" | "t" => Some(1),
                        "false" | "0" | "f" => Some(0),
                        _ => None,
                    }
                })?,
                _ => {
                    ctx.policy.record_all(len, EvalErrorCode::InvalidCast)?;
                    return Ok(ColumnVector::with_validity(LogicalType::Bool, ColumnData::FlatBool(vec![0; len]), ctx.all_null()));
                }
            }};}
            let out = nz!(FlatI64: 0, FlatU64: 0, FlatI32: 0, FlatI128: 0, FlatF64: 0.0);
            Ok(ctx.finish(ColumnData::FlatBool(out)))
        }
        LogicalType::Utf8 => {
            if let ColumnData::StringView { views, buffers } = &flat.data {
                let mut out_views = views.clone();
                if let Some(bm) = &ctx.val_bm {
                    out_views.iter_mut().enumerate().for_each(|(i, sv)| {
                        if !bm.is_valid(i) {
                            *sv = StringView::EMPTY;
                        }
                    });
                }
                return Ok(ctx.finish(ColumnData::StringView {
                    views: out_views,
                    buffers: buffers.clone(),
                }));
            }
            let (mut views, mut owned, mut extra) = (
                Vec::with_capacity(len),
                Vec::new(),
                BufferBackingList::Empty,
            );
            let src_dec_scale = match flat.logical_type {
                LogicalType::Decimal { scale, .. } if scale != 0 => Some(scale),
                _ => None,
            };
            macro_rules! fmt_row { ($i:expr, $($v:ident),+) => { match &flat.data {
                ColumnData::FlatI32(v) => Some(if flat.logical_type == LogicalType::Date32 {
                    scalar_to_string(&ScalarValue::Date32(v[$i]))
                } else {
                    match src_dec_scale {
                        Some(sc) => format_decimal(i128::from(v[$i]), sc),
                        None => v[$i].to_string(),
                    }
                }),
                ColumnData::FlatI64(v) => Some(
                    if let LogicalType::Timestamp64 { unit, .. } = flat.logical_type {
                        scalar_to_string(&ScalarValue::Timestamp64 {
                            ticks: v[$i],
                            tz_id: 0,
                            unit,
                        })
                    } else {
                        match src_dec_scale {
                            Some(sc) => format_decimal(i128::from(v[$i]), sc),
                            None => v[$i].to_string(),
                        }
                    },
                ),
                ColumnData::FlatI128(v) => Some(match src_dec_scale {
                    Some(sc) => format_decimal(v[$i], sc),
                    None => v[$i].to_string(),
                }),
                $(ColumnData::$v(v) => Some(v[$i].to_string()),)+
                ColumnData::FlatBool(v) => Some((if v[$i] != 0 { "true" } else { "false" }).into()),
                ColumnData::Constant { value: ScalarValue::Decimal128 { value, scale, .. }, .. } => {
                    Some(format_decimal(*value, *scale))
                }
                ColumnData::Constant {
                    value: v @ (ScalarValue::Utf8(_) | ScalarValue::Date32(_) | ScalarValue::Timestamp64 { .. }),
                    ..
                } => Some(scalar_to_string(v)),
                _ => None,
            }};}
            for i in 0..len {
                if ctx.val_bm.as_ref().is_some_and(|bm| !bm.is_valid(i)) {
                    views.push(StringView::EMPTY);
                } else if let Some(s) = fmt_row!(i, FlatU64, FlatF64) {
                    views.push(append_arena_view(
                        s.as_bytes(),
                        &mut owned,
                        &mut extra,
                        None,
                    )?);
                } else {
                    ctx.policy.record(i, EvalErrorCode::InvalidCast)?;
                    mark_null(&mut ctx.val_bm, len, i);
                    views.push(StringView::EMPTY);
                }
            }
            flush_arena_chunk(&mut owned, &mut extra, None)?;
            Ok(ctx.finish(ColumnData::StringView {
                views,
                buffers: extra.into_owned(),
            }))
        }
        _ => {
            ctx.policy.record_all(len, EvalErrorCode::InvalidCast)?;
            Ok(null_const_col(len))
        }
    }
}
