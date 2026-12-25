//! Vectorized `CAST` evaluation with exact `TimeUnit` temporal conversion, decimal parsing,
//! zero-allocation [`ValueView`] row decoding, and stack/scratch UTF-8 formatting.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::model::columnar::{
    BufferBackingList, ColumnData, ColumnVector, DecodedSlice, LogicalType, PhysData, ScalarValue,
    StringView, TimeUnit, ValidityBitmap, VariantColumn, VariantRef, promote_flat_to_variant,
};
use crate::model::value_view::ValueView;
use crate::model::write::{
    write_date32_bytes, write_decimal128_bytes, write_f64_display_bytes, write_i64_bytes,
    write_i128_bytes, write_u64_bytes,
};

use super::super::EngineError;
use super::super::eval_ops::{decimal_to_f64, rescale_decimal128_checked};
use super::super::row_store::{append_arena_view, flush_arena_chunk};
use super::super::stdlib::{mark_null, parse_iso_date32, parse_iso_timestamp_us, scalar_to_string};
use super::{
    ErrorMask, ErrorPolicy, EvalErrorCode, RowKind, col_row_as_variant_ref, col_row_kind,
    materialize_flat_if_needed, null_const_col, propagate_arg_errors, push_col_row_as_variant,
};

#[inline]
fn parse_bool_bytes(b: &[u8]) -> Option<u8> {
    let s = core::str::from_utf8(b).ok()?.trim();
    if s.eq_ignore_ascii_case("true") || s == "1" || s.eq_ignore_ascii_case("t") {
        Some(1)
    } else if s.eq_ignore_ascii_case("false") || s == "0" || s.eq_ignore_ascii_case("f") {
        Some(0)
    } else {
        None
    }
}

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
        raw.checked_mul(10i128.checked_pow((-i32::from(scale)) as u32)?)
    }
}

#[inline]
fn fits_decimal_precision(val: i128, precision: u8) -> Option<i128> {
    if precision == 0 || precision > 38 {
        return Some(val);
    }
    (val.unsigned_abs() < 10u128.pow(u32::from(precision))).then_some(val)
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

#[inline]
fn row_cast_view<'a>(dec: DecodedSlice<'a>, row: usize) -> Option<ValueView<'a>> {
    match dec.row_view(row)? {
        ValueView::Variant(_) => dec.row_variant_ref(row)?.as_value_view(),
        other => Some(other),
    }
}

#[inline(never)]
fn format_view_cast_bytes(view: ValueView<'_>, out: &mut Vec<u8>) -> bool {
    match view {
        ValueView::Null | ValueView::Absent => return false,
        ValueView::Bool(b) => out.extend_from_slice(if b { b"true" } else { b"false" }),
        ValueView::Int32(v) => write_i64_bytes(i64::from(v), out),
        ValueView::Int64(v) => write_i64_bytes(v, out),
        ValueView::UInt64(v) => write_u64_bytes(v, out),
        ValueView::Int128(v) => write_i128_bytes(v.get(), out),
        ValueView::Decimal128 { value, scale, .. } => {
            if value.get() == 0 && scale < 0 {
                out.push(b'0');
            } else {
                write_decimal128_bytes(value.get(), scale, out);
            }
        }
        ValueView::Date32(d) => write_date32_bytes(d, out),
        ValueView::Timestamp64 { ticks, unit, tz_id } => {
            let s = scalar_to_string(&ScalarValue::Timestamp64 { ticks, tz_id, unit });
            out.extend_from_slice(s.as_bytes());
            if tz_id != 0 {
                out.push(b'Z');
            }
        }
        ValueView::Float64(f) => {
            if f.is_nan() {
                out.extend_from_slice(b"NaN");
            } else if f.is_infinite() {
                out.extend_from_slice(if f.is_sign_negative() {
                    b"-inf"
                } else {
                    b"inf"
                });
            } else {
                write_f64_display_bytes(f, out);
            }
        }
        ValueView::Utf8(b) => out.extend_from_slice(b),
        ValueView::Binary(b) => {
            if !crate::kern::utf8::validate_utf8(b) {
                return false;
            }
            out.extend_from_slice(b);
        }
        _ => return false,
    }
    true
}

struct CastCtx<'a, 'b, 'src> {
    flat: &'a ColumnVector<'src>,
    dec: DecodedSlice<'a>,
    to: &'a LogicalType,
    len: usize,
    val_bm: Option<ValidityBitmap>,
    abs_bm: Option<Box<ValidityBitmap>>,
    policy: &'a mut ErrorPolicy<'b>,
}

impl<'src> CastCtx<'_, '_, 'src> {
    #[inline]
    fn finish(&mut self, data: ColumnData<'src>) -> ColumnVector<'src> {
        ColumnVector::with_validity_and_absent(
            self.to.clone(),
            data,
            self.val_bm.take(),
            self.abs_bm.take(),
        )
    }

    #[inline(never)]
    fn fail_all<T: Copy>(&mut self, zero: T) -> Result<Vec<T>, EngineError> {
        self.policy
            .record_all(self.len, EvalErrorCode::InvalidCast)?;
        self.val_bm = (self.len > 0).then(|| ValidityBitmap::all_null(self.len));
        self.abs_bm = None;
        Ok(vec![zero; self.len])
    }

    #[inline(never)]
    fn view_rows<T: Copy>(
        &mut self,
        zero: T,
        wrap: fn(Vec<T>) -> ColumnData<'src>,
        f: &mut dyn FnMut(ValueView<'_>) -> Option<T>,
    ) -> Result<ColumnVector<'src>, EngineError> {
        let dec = self.dec;
        let mut out = Vec::with_capacity(self.len);
        for i in 0..self.len {
            if self.val_bm.as_ref().is_some_and(|bm| !bm.is_valid(i)) {
                out.push(zero);
            } else if let Some(v) = row_cast_view(dec, i).and_then(&mut *f) {
                out.push(v);
            } else {
                self.policy.record(i, EvalErrorCode::InvalidCast)?;
                mark_null(&mut self.val_bm, self.len, i);
                out.push(zero);
            }
        }
        Ok(self.finish(wrap(out)))
    }

    #[inline(never)]
    fn cast_num<T: Copy + core::str::FromStr>(
        &mut self,
        zero: T,
        from_int: fn(i128) -> Option<T>,
        from_f64: fn(f64) -> Option<T>,
        from_dec: fn(i128, i8) -> Option<T>,
        wrap: fn(Vec<T>) -> ColumnData<'src>,
    ) -> Result<ColumnVector<'src>, EngineError> {
        // Fast flat F64 -> T path (hot in `CAST(price AS BIGINT)`).
        if self.dec.encoding.is_flat()
            && let PhysData::F64(vals) = self.dec.data
        {
            let mut out = Vec::with_capacity(self.len);
            for (i, &x) in vals[..self.len].iter().enumerate() {
                if self.val_bm.as_ref().is_some_and(|bm| !bm.is_valid(i)) {
                    out.push(zero);
                } else if let Some(v) = from_f64(x) {
                    out.push(v);
                } else {
                    self.policy.record(i, EvalErrorCode::InvalidCast)?;
                    mark_null(&mut self.val_bm, self.len, i);
                    out.push(zero);
                }
            }
            return Ok(self.finish(wrap(out)));
        }
        if let PhysData::Constant(val) = self.dec.data {
            if val.is_null_or_absent() {
                return Ok(self.finish(wrap(vec![zero; self.len])));
            }
            if let ScalarValue::Utf8(s) = val {
                let out = match s.trim().parse::<T>() {
                    Ok(p) => vec![p; self.len],
                    Err(_) => self.fail_all(zero)?,
                };
                return Ok(self.finish(wrap(out)));
            }
        }
        self.view_rows(zero, wrap, &mut |v| match v {
            ValueView::Int32(x) | ValueView::Date32(x) => from_int(i128::from(x)),
            ValueView::Int64(x) | ValueView::Timestamp64 { ticks: x, .. } => {
                from_int(i128::from(x))
            }
            ValueView::UInt64(x) => from_int(i128::from(x)),
            ValueView::Int128(x) => from_int(x.get()),
            ValueView::Decimal128 { value, scale, .. } => from_dec(value.get(), scale),
            ValueView::Float64(x) => from_f64(x),
            ValueView::Bool(b) => from_int(i128::from(b)),
            ValueView::Utf8(b) | ValueView::Binary(b) => {
                core::str::from_utf8(b).ok()?.trim().parse::<T>().ok()
            }
            _ => None,
        })
    }

    #[inline(never)]
    fn cast_to_utf8(&mut self) -> Result<ColumnVector<'src>, EngineError> {
        let len = self.len;
        if let ColumnData::StringView { views, buffers } = &self.flat.data {
            let mut out_views = views.clone();
            if self.flat.logical_type == LogicalType::Utf8 {
                if let Some(bm) = &self.val_bm {
                    for (i, sv) in out_views.iter_mut().enumerate() {
                        if !bm.is_valid(i) {
                            *sv = StringView::EMPTY;
                        }
                    }
                }
            } else {
                for (i, sv) in out_views.iter_mut().enumerate() {
                    if self.val_bm.as_ref().is_some_and(|bm| !bm.is_valid(i)) {
                        *sv = StringView::EMPTY;
                    } else if !crate::kern::utf8::validate_utf8(sv.as_bytes(buffers)) {
                        self.policy.record(i, EvalErrorCode::InvalidCast)?;
                        mark_null(&mut self.val_bm, len, i);
                        *sv = StringView::EMPTY;
                    }
                }
            }
            return Ok(self.finish(ColumnData::StringView {
                views: out_views,
                buffers: buffers.clone(),
            }));
        }
        let (mut views, mut owned, mut extra, mut scratch) = (
            Vec::with_capacity(len),
            Vec::new(),
            BufferBackingList::Empty,
            Vec::with_capacity(32),
        );
        let dec = self.dec;
        for i in 0..len {
            if self.val_bm.as_ref().is_some_and(|bm| !bm.is_valid(i)) {
                views.push(StringView::EMPTY);
                continue;
            }
            scratch.clear();
            let ok = if let Some(v) = row_cast_view(dec, i) {
                format_view_cast_bytes(v, &mut scratch)
            } else if let Some(vref) = dec.row_variant_ref(i) {
                let mut sink = crate::model::write::JsonSink::compact_direct(&mut scratch);
                crate::model::write::write_variant_ref_json(vref, 0, &mut sink).is_ok()
                    && sink.flush_buf().is_ok()
                    && crate::kern::utf8::validate_utf8(&scratch)
            } else {
                false
            };
            if ok {
                views.push(append_arena_view(&scratch, &mut owned, &mut extra, None)?);
            } else {
                self.policy.record(i, EvalErrorCode::InvalidCast)?;
                mark_null(&mut self.val_bm, len, i);
                views.push(StringView::EMPTY);
            }
        }
        flush_arena_chunk(&mut owned, &mut extra, None)?;
        Ok(self.finish(ColumnData::StringView {
            views,
            buffers: extra.into_owned(),
        }))
    }

    #[inline(never)]
    fn cast_to_variant(&mut self) -> Result<ColumnVector<'src>, EngineError> {
        let len = self.len;
        if matches!(
            &self.flat.data,
            ColumnData::Dictionary { values, .. } if matches!(values.data, ColumnData::Variant(_))
        ) {
            let (mut out_vc, mut owned, mut buffers, mut raw) = (
                VariantColumn::with_capacity(len),
                Vec::new(),
                BufferBackingList::Empty,
                Vec::with_capacity(32),
            );
            for i in 0..len {
                if self.val_bm.as_ref().is_some_and(|bm| !bm.is_valid(i)) {
                    out_vc.push_null_row();
                } else {
                    push_col_row_as_variant(
                        &mut out_vc,
                        self.flat,
                        i,
                        &mut owned,
                        &mut buffers,
                        &mut raw,
                    )?;
                }
            }
            flush_arena_chunk(&mut owned, &mut buffers, None)?;
            out_vc.buffers = buffers.into_owned();
            return Ok(self.finish(ColumnData::Variant(Box::new(out_vc))));
        }
        let (val_bm, abs_bm) = (self.val_bm.take(), self.abs_bm.take());
        let mut promoted = self.flat.clone();
        if let ColumnData::Variant(ref mut vc) = promoted.data {
            if let Some(ref bm) = val_bm {
                for (i, slot) in vc.values[..len].iter_mut().enumerate() {
                    if !bm.is_valid(i) {
                        *slot = VariantColumn::null_view();
                    }
                }
            }
            promoted.set_validity_and_absent(val_bm, abs_bm);
        } else {
            promoted.set_validity_and_absent(val_bm, abs_bm);
            promote_flat_to_variant(&mut promoted, usize::MAX);
        }
        Ok(promoted)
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
    } else if matches!(
        &flat.data,
        ColumnData::Variant(_)
            | ColumnData::Constant {
                value: ScalarValue::Variant(_),
                ..
            }
    ) {
        for i in 0..len {
            if val_bm.as_ref().is_none_or(|bm| bm.is_valid(i))
                && (col_row_kind(&flat, i) != RowKind::Valid
                    || matches!(col_row_as_variant_ref(&flat, i), VariantRef::Null))
            {
                mark_null(&mut val_bm, len, i);
            }
        }
    }
    propagate_arg_errors(src_err, len, &mut val_bm, &mut abs_bm, &mut policy)?;
    let mut ctx = CastCtx {
        flat: &flat,
        dec: flat.decode(),
        to,
        len,
        val_bm,
        abs_bm,
        policy: &mut policy,
    };

    match to {
        LogicalType::Int64 => ctx.cast_num(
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
        LogicalType::UInt64 => ctx.cast_num(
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
        LogicalType::Int32 => ctx.cast_num(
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
        LogicalType::Float64 => ctx.cast_num(
            0.0f64,
            |x| Some(x as f64),
            Some,
            |x, sc| Some(decimal_to_f64(x, sc)),
            ColumnData::FlatF64,
        ),
        LogicalType::Timestamp64 { unit: du, .. } => {
            let day = 86_400i128 * du.ticks_per_sec();
            let du = *du;
            ctx.view_rows(0i64, ColumnData::FlatI64, &mut |v| match v {
                ValueView::Timestamp64 { ticks, unit, .. } => unit.convert_ticks(ticks, du),
                ValueView::Int64(ticks) => Some(ticks),
                ValueView::Date32(d) => i128::from(d)
                    .checked_mul(day)
                    .and_then(|t| i64::try_from(t).ok()),
                ValueView::Utf8(b) => parse_iso_timestamp_us(core::str::from_utf8(b).ok()?)
                    .and_then(|us| TimeUnit::Microsecond.convert_ticks(us, du)),
                _ => None,
            })
        }
        LogicalType::Date32 => ctx.view_rows(0i32, ColumnData::FlatI32, &mut |v| match v {
            ValueView::Date32(d) | ValueView::Int32(d) => Some(d),
            ValueView::Timestamp64 { ticks, unit, .. } => {
                i32::try_from(i128::from(ticks).div_euclid(86_400i128 * unit.ticks_per_sec())).ok()
            }
            ValueView::Utf8(b) => parse_iso_date32(core::str::from_utf8(b).ok()?),
            _ => None,
        }),
        LogicalType::Decimal { precision, scale } => {
            let (prec, sc) = (*precision, *scale);
            let mul_f = libm::pow(10.0, f64::from(sc.unsigned_abs()));
            ctx.view_rows(0i128, ColumnData::FlatI128, &mut |v| {
                let val = match v {
                    ValueView::Int32(x) => rescale_decimal128_checked(i128::from(x), 0, sc)?,
                    ValueView::Int64(x) => rescale_decimal128_checked(i128::from(x), 0, sc)?,
                    ValueView::UInt64(x) => rescale_decimal128_checked(i128::from(x), 0, sc)?,
                    ValueView::Int128(x) => rescale_decimal128_checked(x.get(), 0, sc)?,
                    ValueView::Decimal128 {
                        value, scale: s, ..
                    } => rescale_decimal128_checked(value.get(), s, sc)?,
                    ValueView::Float64(f) => {
                        let rounded = libm::round(if sc >= 0 { f * mul_f } else { f / mul_f });
                        const I128_BOUND: f64 =
                            170_141_183_460_469_231_731_687_303_715_884_105_728.0;
                        if !f.is_finite() || !(-I128_BOUND..I128_BOUND).contains(&rounded) {
                            return None;
                        }
                        rounded as i128
                    }
                    ValueView::Utf8(b) => parse_decimal_str(core::str::from_utf8(b).ok()?, sc)?,
                    _ => return None,
                };
                fits_decimal_precision(val, prec)
            })
        }
        LogicalType::Bool => {
            if let ColumnData::FlatBool(v) = &flat.data {
                return Ok(ctx.finish(ColumnData::FlatBool(v.clone())));
            }
            ctx.view_rows(0u8, ColumnData::FlatBool, &mut |v| match v {
                ValueView::Bool(b) => Some(u8::from(b)),
                ValueView::Int32(x) | ValueView::Date32(x) => Some(u8::from(x != 0)),
                ValueView::Int64(x) | ValueView::Timestamp64 { ticks: x, .. } => {
                    Some(u8::from(x != 0))
                }
                ValueView::UInt64(x) => Some(u8::from(x != 0)),
                ValueView::Int128(x) => Some(u8::from(x.get() != 0)),
                ValueView::Decimal128 { value, .. } => Some(u8::from(value.get() != 0)),
                ValueView::Float64(f) => Some(u8::from(f != 0.0)),
                ValueView::Utf8(b) | ValueView::Binary(b) => parse_bool_bytes(b),
                _ => None,
            })
        }
        LogicalType::Utf8 => ctx.cast_to_utf8(),
        LogicalType::Variant => ctx.cast_to_variant(),
        _ => {
            ctx.policy.record_all(len, EvalErrorCode::InvalidCast)?;
            Ok(null_const_col(len))
        }
    }
}
