//! Compact 24-byte `Copy` borrowed scalar view ([`ValueView`]) with 8-byte-aligned 128-bit
//! storage ([`AlignedI128`]), zero heap allocation, and lossless `BigInt`/`Timestamp64`/`Decimal128`
//! fidelity (`no_std + alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]
#![allow(dead_code)]

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::model::columnar::{
    LogicalType, ScalarValue, TimeUnit, VariantRef, cmp_decimal_vs_f64, cmp_decimal128_exact,
    decode_variant_framed, timestamp_to_nanos,
};

/// 8-byte-aligned little-endian `i128` keeping [`ValueView`] at 24 bytes without `unsafe`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(C, align(8))]
pub(crate) struct AlignedI128(pub(crate) [u8; 16]);

impl AlignedI128 {
    /// Packs `v` into an 8-byte-aligned [`AlignedI128`].
    #[inline(always)]
    #[must_use]
    pub(crate) const fn new(v: i128) -> Self {
        Self(v.to_le_bytes())
    }

    /// Unpacks the stored `i128`.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn get(self) -> i128 {
        i128::from_le_bytes(self.0)
    }
}

/// Zero-allocation 24-byte `Copy` borrowed view over scalar and semi-structured values.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub(crate) enum ValueView<'a> {
    /// Explicit `null`.
    Null,
    /// Missing / absent value (`Sq` 4VL).
    Absent,
    /// Boolean scalar.
    Bool(bool),
    /// 32-bit signed integer.
    Int32(i32),
    /// 64-bit signed integer.
    Int64(i64),
    /// 64-bit unsigned integer.
    UInt64(u64),
    /// 128-bit signed integer (8-byte aligned).
    Int128(AlignedI128),
    /// Exact 128-bit scaled decimal (`value * 10^(-scale)`).
    Decimal128 {
        /// Unscaled 128-bit mantissa.
        value: AlignedI128,
        /// Total decimal precision (`1..=38`).
        precision: u8,
        /// Fractional scale.
        scale: i8,
    },
    /// Arbitrary-precision signed integer (`limbs` in little-endian base `2^64`).
    BigInt {
        /// `true` when strictly negative.
        neg: bool,
        /// Little-endian 64-bit magnitude limbs.
        limbs: &'a [u64],
    },
    /// Days since Unix epoch (`1970-01-01`).
    Date32(i32),
    /// 64-bit timestamp ticks with unit and interned timezone identifier (`tz_id`).
    Timestamp64 {
        /// Ticks since Unix epoch in `unit`.
        ticks: i64,
        /// Tick resolution unit.
        unit: TimeUnit,
        /// Interned timezone identifier (`0` = naive).
        tz_id: u16,
    },
    /// IEEE-754 64-bit float (preserves `NaN`/`±Inf`/`-0.0`).
    Float64(f64),
    /// Borrowed UTF-8 string bytes.
    Utf8(&'a [u8]),
    /// Borrowed raw binary bytes.
    Binary(&'a [u8]),
    /// Borrowed length-prefixed Parquet VARIANT v1 payload.
    Variant(&'a [u8]),
    /// Borrowed slice of nested list elements.
    List(&'a [ScalarValue]),
    /// Borrowed slice of nested struct `(name, value)` fields.
    Struct(&'a [(Box<str>, ScalarValue)]),
}

const _: () = {
    assert!(core::mem::size_of::<AlignedI128>() == 16);
    assert!(core::mem::align_of::<AlignedI128>() == 8);
    assert!(core::mem::size_of::<ValueView<'_>>() == 24);
};

impl<'a> ValueView<'a> {
    /// Constructs a [`ValueView::Int128`].
    #[inline(always)]
    #[must_use]
    pub(crate) const fn int128(v: i128) -> Self {
        Self::Int128(AlignedI128::new(v))
    }

    /// Constructs a [`ValueView::Decimal128`].
    #[inline(always)]
    #[must_use]
    pub(crate) const fn decimal128(value: i128, precision: u8, scale: i8) -> Self {
        Self::Decimal128 {
            value: AlignedI128::new(value),
            precision,
            scale,
        }
    }

    /// Returns `true` if `self` is [`ValueView::Null`].
    #[inline(always)]
    #[must_use]
    pub(crate) const fn is_null(self) -> bool {
        matches!(self, Self::Null)
    }

    /// Returns `true` if `self` is [`ValueView::Absent`].
    #[inline(always)]
    #[must_use]
    pub(crate) const fn is_absent(self) -> bool {
        matches!(self, Self::Absent)
    }

    /// Returns `true` if `self` is [`ValueView::Null`] or [`ValueView::Absent`].
    #[inline(always)]
    #[must_use]
    pub(crate) const fn is_null_or_absent(self) -> bool {
        matches!(self, Self::Null | Self::Absent)
    }

    /// Extracts an exact integer `i128` for integer or zero-scale decimal views.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn as_i128(self) -> Option<i128> {
        match self {
            Self::Int32(v) => Some(v as i128),
            Self::Int64(v) => Some(v as i128),
            Self::UInt64(v) => Some(v as i128),
            Self::Int128(v)
            | Self::Decimal128 {
                value: v, scale: 0, ..
            } => Some(v.get()),
            _ => None,
        }
    }

    /// Extracts `(unscaled, scale)` for integer or decimal views.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn as_decimal(self) -> Option<(i128, i8)> {
        match self {
            Self::Decimal128 { value, scale, .. } => Some((value.get(), scale)),
            _ => match self.as_i128() {
                Some(v) => Some((v, 0)),
                None => None,
            },
        }
    }

    /// Extracts an `f64` from `Float64` or losslessly widened `Int32`.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn as_f64_or_i32(self) -> Option<f64> {
        match self {
            Self::Float64(v) => Some(v),
            Self::Int32(v) => Some(v as f64),
            _ => None,
        }
    }

    /// Returns borrowed raw bytes for `Utf8` or `Binary` views.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn as_bytes(self) -> Option<&'a [u8]> {
        match self {
            Self::Utf8(b) | Self::Binary(b) => Some(b),
            _ => None,
        }
    }

    /// Returns a borrowed `&str` for valid UTF-8 `Utf8` views.
    #[inline(always)]
    #[must_use]
    pub(crate) fn as_str(self) -> Option<&'a str> {
        match self {
            Self::Utf8(b) => core::str::from_utf8(b).ok(),
            _ => None,
        }
    }

    /// Returns `true` if `self` is numeric (`Float64`, integer, or `Decimal128`).
    #[inline(always)]
    #[must_use]
    pub(crate) const fn is_numeric(self) -> bool {
        matches!(self, Self::Float64(_)) || self.as_decimal().is_some()
    }

    /// Decodes a framed `Variant` view into a [`VariantRef`], if valid.
    #[allow(dead_code)]
    #[inline]
    #[must_use]
    pub(crate) fn as_variant_ref(self) -> Option<VariantRef<'a>> {
        match self {
            Self::Variant(framed) => {
                decode_variant_framed(framed).and_then(|(m, v)| VariantRef::decode(m, v))
            }
            _ => None,
        }
    }

    /// Strict same-family comparison for statistics pruning.
    #[inline(never)]
    #[must_use]
    pub(crate) fn cmp_stats(self, other: ValueView<'_>) -> Option<Ordering> {
        match (self, other) {
            (Self::Bool(x), ValueView::Bool(y)) => Some(x.cmp(&y)),
            (Self::Float64(x), ValueView::Float64(y)) => x.partial_cmp(&y),
            (Self::Utf8(x), ValueView::Utf8(y)) | (Self::Binary(x), ValueView::Binary(y)) => {
                Some(x.cmp(y))
            }
            (Self::Date32(x), ValueView::Date32(y)) => Some(x.cmp(&y)),
            (
                Self::Timestamp64 {
                    ticks: tx,
                    unit: ux,
                    ..
                },
                ValueView::Timestamp64 {
                    ticks: ty,
                    unit: uy,
                    ..
                },
            ) => Some(timestamp_to_nanos(tx, ux).cmp(&timestamp_to_nanos(ty, uy))),
            _ => self
                .as_decimal()
                .zip(other.as_decimal())
                .map(|((x, sx), (y, sy))| cmp_decimal128_exact(x, sx, y, sy)),
        }
    }

    /// Exact cross-type scalar comparison (`Float64 <-> Decimal/Int` exact).
    #[inline(never)]
    #[must_use]
    pub(crate) fn cmp_exact(self, other: ValueView<'_>) -> Option<Ordering> {
        self.cmp_stats(other).or_else(|| match (self, other) {
            (Self::Float64(fa), _) => other
                .as_decimal()
                .and_then(|(v, s)| cmp_decimal_vs_f64(v, s, fa).map(Ordering::reverse)),
            (_, ValueView::Float64(fb)) => self
                .as_decimal()
                .and_then(|(v, s)| cmp_decimal_vs_f64(v, s, fb)),
            _ => None,
        })
    }

    /// Maps this borrowed view to its [`LogicalType`].
    #[inline(never)]
    #[must_use]
    pub(crate) fn logical_type(self) -> LogicalType {
        match self {
            Self::Null | Self::Absent => LogicalType::Null,
            Self::Bool(_) => LogicalType::Bool,
            Self::Int32(_) => LogicalType::Int32,
            Self::Date32(_) => LogicalType::Date32,
            Self::Int64(_) => LogicalType::Int64,
            Self::UInt64(_) => LogicalType::UInt64,
            Self::Timestamp64 { unit, tz_id, .. } => LogicalType::Timestamp64 { unit, tz_id },
            Self::Int128(_) => LogicalType::Decimal {
                precision: 38,
                scale: 0,
            },
            Self::Decimal128 {
                precision, scale, ..
            } => LogicalType::Decimal { precision, scale },
            Self::BigInt { .. } | Self::Variant(_) => LogicalType::Variant,
            Self::Float64(_) => LogicalType::Float64,
            Self::Utf8(_) => LogicalType::Utf8,
            Self::Binary(_) => LogicalType::Binary,
            Self::List(items) => LogicalType::List(Box::new(
                items
                    .iter()
                    .find(|x| !x.is_null_or_absent())
                    .map_or(LogicalType::Null, ScalarValue::logical_type),
            )),
            Self::Struct(fields) => LogicalType::Struct(
                fields
                    .iter()
                    .map(|(n, fv)| (n.clone(), fv.logical_type()))
                    .collect(),
            ),
        }
    }

    /// Materializes this view as an owned [`ScalarValue`].
    #[inline(never)]
    #[must_use]
    pub(crate) fn to_owned_scalar(self) -> ScalarValue {
        match self {
            Self::Null => ScalarValue::Null,
            Self::Absent => ScalarValue::Absent,
            Self::Bool(b) => ScalarValue::Bool(b),
            Self::Int32(v) => ScalarValue::Int32(v),
            Self::Int64(v) => ScalarValue::Int64(v),
            Self::UInt64(v) => ScalarValue::UInt64(v),
            Self::Int128(v) => ScalarValue::Int128(v.get()),
            Self::Decimal128 {
                value,
                precision,
                scale,
            } => ScalarValue::Decimal128 {
                value: value.get(),
                precision,
                scale,
            },
            Self::BigInt { neg, limbs } => match limbs {
                [] => ScalarValue::Int64(0),
                &[lo] if !neg => ScalarValue::UInt64(lo),
                &[lo] if lo <= (i64::MIN as u64) => {
                    ScalarValue::Int64(0i64.wrapping_sub(lo as i64))
                }
                &[lo] => ScalarValue::Int128(-(i128::from(lo))),
                &[lo, hi] => {
                    let mag = u128::from(lo) | (u128::from(hi) << 64);
                    if neg && mag <= (i128::MIN as u128) {
                        ScalarValue::Int128(0i128.wrapping_sub(mag as i128))
                    } else if !neg && let Ok(v) = i128::try_from(mag) {
                        ScalarValue::Int128(v)
                    } else {
                        ScalarValue::Float64(if neg { -(mag as f64) } else { mag as f64 })
                    }
                }
                _ => {
                    let f = limbs.iter().rev().fold(0.0f64, |acc, &w| {
                        acc * 18_446_744_073_709_551_616.0 + (w as f64)
                    });
                    ScalarValue::Float64(if neg { -f } else { f })
                }
            },
            Self::Date32(d) => ScalarValue::Date32(d),
            Self::Timestamp64 { ticks, unit, tz_id } => {
                ScalarValue::Timestamp64 { ticks, tz_id, unit }
            }
            Self::Float64(f) => ScalarValue::Float64(f),
            Self::Utf8(b) => ScalarValue::Utf8(String::from_utf8_lossy(b).into_owned()),
            Self::Binary(b) => ScalarValue::Binary(b.to_vec()),
            Self::Variant(b) => ScalarValue::Variant(b.to_vec()),
            Self::List(items) => ScalarValue::List(items.to_vec()),
            Self::Struct(fields) => ScalarValue::Struct(Vec::from(fields)),
        }
    }
}
