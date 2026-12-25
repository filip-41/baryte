//! Zero-allocation Parquet VARIANT v1 value, array, and object cursors plus comparison and hashing.

use alloc::string::String;
use alloc::vec::Vec;
use core::cmp::Ordering;

use super::super::hash::{
    self, cmp_i64_f64, cmp_u64_f64, f64_to_sortable_u64, hash_array_init, hash_array_step,
    hash_bool, hash_bytes, hash_null_key, hash_numeric_decimal128, hash_numeric_f64,
    hash_numeric_i64, hash_object_init, hash_object_step,
};
use super::super::predicate::{self, CmpOp, PredicateOp, cmp_decimal_vs_f64, cmp_decimal128_exact};
use super::super::{ScalarValue, TimeUnit, timestamp_to_nanos};
use super::{
    BASIC_ARRAY, BASIC_OBJECT, BASIC_PRIMITIVE, BASIC_SHORT_STRING, MAX_VARIANT_DEPTH, PRIM_BINARY,
    PRIM_DATE, PRIM_DECIMAL4, PRIM_DECIMAL8, PRIM_DECIMAL16, PRIM_DOUBLE, PRIM_FALSE, PRIM_FLOAT,
    PRIM_INT8, PRIM_INT16, PRIM_INT32, PRIM_INT64, PRIM_LONG_STRING, PRIM_NULL,
    PRIM_TIMESTAMP_NTZ_MICROS, PRIM_TIMESTAMP_NTZ_NANOS, PRIM_TIMESTAMP_UTC_MICROS,
    PRIM_TIMESTAMP_UTC_NANOS, PRIM_TRUE, VariantMetadata, read_le_uint, read_offset_slice,
};

/// Zero-allocation cursor over a Parquet VARIANT v1 array value.
#[derive(Debug, Clone, Copy)]
pub struct VariantArrayRef<'a> {
    metadata: &'a [u8],
    data: &'a [u8],
    len: usize,
    off_size: u8,
    values_start: usize,
}

impl<'a> VariantArrayRef<'a> {
    /// Returns the number of elements in this array.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if this array has zero elements.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the raw VARIANT value bytes for element `idx`.
    #[inline]
    #[must_use]
    pub fn get_raw(&self, idx: usize) -> Option<&'a [u8]> {
        (idx < self.len).then_some(())?;
        read_offset_slice(self.data, 0, idx, self.off_size, self.values_start)
    }

    /// Decodes element `idx` as a zero-allocation [`VariantRef`].
    #[inline]
    #[must_use]
    pub fn get(&self, idx: usize) -> Option<VariantRef<'a>> {
        VariantRef::decode(self.metadata, self.get_raw(idx)?)
    }
}

/// Zero-allocation cursor over a Parquet VARIANT v1 object value.
#[derive(Debug, Clone, Copy)]
pub struct VariantObjectRef<'a> {
    metadata: &'a [u8],
    data: &'a [u8],
    len: usize,
    id_size: u8,
    off_size: u8,
    offsets_start: usize,
    values_start: usize,
}

impl<'a> VariantObjectRef<'a> {
    /// Returns the number of key-value fields in this object.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if this object has zero fields.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the `(field_id, raw_value_bytes)` of field `idx`.
    #[inline]
    #[must_use]
    pub fn get_raw_at(&self, idx: usize) -> Option<(u32, &'a [u8])> {
        (idx < self.len).then_some(())?;
        let fid = read_le_uint(
            self.data,
            idx.checked_mul(self.id_size as usize)?,
            self.id_size,
        )?;
        let raw = read_offset_slice(
            self.data,
            self.offsets_start,
            idx,
            self.off_size,
            self.values_start,
        )?;
        Some((fid, raw))
    }

    /// Returns the UTF-8 key bytes of field `idx` without decoding its value.
    #[inline]
    #[must_use]
    pub fn get_key_at(&self, idx: usize) -> Option<&'a [u8]> {
        let fid = read_le_uint(
            self.data,
            idx.checked_mul(self.id_size as usize)?,
            self.id_size,
        )?;
        VariantMetadata::parse(self.metadata)?.get_key(fid)
    }

    /// Looks up the raw VARIANT value bytes for `key` without decoding the child value.
    #[must_use]
    pub fn get_raw_by_key(&self, key: &[u8]) -> Option<&'a [u8]> {
        let meta = VariantMetadata::parse(self.metadata)?;
        if meta.is_sorted() {
            let (mut lo, mut hi) = (0usize, self.len);
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let (fid, raw) = self.get_raw_at(mid)?;
                match meta.get_key(fid)?.cmp(key) {
                    Ordering::Equal => return Some(raw),
                    Ordering::Less => lo = mid + 1,
                    Ordering::Greater => hi = mid,
                }
            }
            None
        } else {
            (0..self.len).find_map(|i| {
                let (fid, raw) = self.get_raw_at(i)?;
                (meta.get_key(fid) == Some(key)).then_some(raw)
            })
        }
    }

    /// Decodes field `idx` as `(key_bytes, VariantRef)` without allocating.
    #[inline]
    #[must_use]
    pub fn get_at(&self, idx: usize) -> Option<(&'a [u8], VariantRef<'a>)> {
        let meta = VariantMetadata::parse(self.metadata)?;
        let (fid, raw) = self.get_raw_at(idx)?;
        Some((meta.get_key(fid)?, VariantRef::decode(self.metadata, raw)?))
    }

    /// Looks up `key` in this object without allocating (binary search when metadata is sorted).
    #[inline]
    #[must_use]
    pub fn get(&self, key: &[u8]) -> Option<VariantRef<'a>> {
        VariantRef::decode(self.metadata, self.get_raw_by_key(key)?)
    }
}

/// Zero-allocation decoded Parquet VARIANT v1 value cursor.
#[derive(Debug, Clone, Copy)]
pub enum VariantRef<'a> {
    /// Explicit `null`.
    Null,
    /// Boolean scalar.
    Bool(bool),
    /// Signed 8-bit integer.
    Int8(i8),
    /// Signed 16-bit integer.
    Int16(i16),
    /// Signed 32-bit integer.
    Int32(i32),
    /// Signed 64-bit integer.
    Int64(i64),
    /// IEEE-754 64-bit float (`f32` widens losslessly to `f64`).
    Float64(f64),
    /// 32-bit scaled decimal (`precision <= 9`).
    Decimal4 {
        /// Unscaled 32-bit mantissa.
        value: i32,
        /// Decimal scale.
        scale: i8,
    },
    /// 64-bit scaled decimal (`precision <= 18`).
    Decimal8 {
        /// Unscaled 64-bit mantissa.
        value: i64,
        /// Decimal scale.
        scale: i8,
    },
    /// 128-bit scaled decimal (`precision <= 38`).
    Decimal16 {
        /// Unscaled 128-bit mantissa.
        value: i128,
        /// Decimal scale.
        scale: i8,
    },
    /// Days since Unix epoch (`1970-01-01`).
    Date32(i32),
    /// 64-bit timestamp ticks with timezone indicator and unit.
    Timestamp64 {
        /// Ticks since Unix epoch.
        ticks: i64,
        /// Timezone identifier (`0` = NTZ, `1` = UTC).
        tz_id: u16,
        /// Tick resolution.
        unit: TimeUnit,
    },
    /// UTF-8 string bytes.
    Str(&'a [u8]),
    /// Raw binary bytes.
    Binary(&'a [u8]),
    /// Nested VARIANT array cursor.
    Array(VariantArrayRef<'a>),
    /// Nested VARIANT object cursor.
    Object(VariantObjectRef<'a>),
}

#[inline(always)]
fn parse_container_len(value: &[u8], is_large: bool) -> Option<(usize, &[u8])> {
    if is_large {
        let len = u32::from_le_bytes(value.get(1..5)?.try_into().ok()?) as usize;
        Some((len, value.get(5..)?))
    } else {
        Some((usize::from(*value.get(1)?), value.get(2..)?))
    }
}

fn cmp_obj_entries<'a>(
    len_a: usize,
    len_b: usize,
    get_ka: impl Fn(usize) -> &'a [u8],
    get_kb: impl Fn(usize) -> &'a [u8],
    get_va: impl Fn(usize) -> VariantRef<'a>,
    get_vb: impl Fn(usize) -> VariantRef<'a>,
    depth: usize,
) -> Ordering {
    let min_len = len_a.min(len_b);
    for i in 0..min_len {
        let kord = get_ka(i).cmp(get_kb(i));
        if kord != Ordering::Equal {
            return kord;
        }
    }
    let lord = len_a.cmp(&len_b);
    if lord != Ordering::Equal {
        return lord;
    }
    for i in 0..min_len {
        let vord = get_va(i).cmp_jq_total_depth(&get_vb(i), depth + 1);
        if vord != Ordering::Equal {
            return vord;
        }
    }
    Ordering::Equal
}

#[allow(dead_code)]
fn cmp_numeric_refs(a: VariantRef<'_>, b: VariantRef<'_>) -> Result<Option<Ordering>, ()> {
    match (a, b) {
        (VariantRef::Float64(x), VariantRef::Float64(y)) => Ok(x.partial_cmp(&y)),
        (VariantRef::Float64(x), y) => y
            .as_decimal()
            .map(|(v, s)| cmp_decimal_vs_f64(v, s, x).map(Ordering::reverse))
            .ok_or(()),
        (x, VariantRef::Float64(y)) => x
            .as_decimal()
            .map(|(v, s)| cmp_decimal_vs_f64(v, s, y))
            .ok_or(()),
        (x, y) => match (x.as_decimal(), y.as_decimal()) {
            (Some((va, sa)), Some((vb, sb))) => Ok(Some(cmp_decimal128_exact(va, sa, vb, sb))),
            _ => Err(()),
        },
    }
}

impl<'a> VariantRef<'a> {
    /// Decodes a Parquet VARIANT v1 value from `(metadata, value)` with zero heap allocations.
    #[inline]
    #[must_use]
    pub fn decode(metadata: &'a [u8], value: &'a [u8]) -> Option<Self> {
        macro_rules! le {
            ($ty:ty, $s:expr, $e:expr) => {
                <$ty>::from_le_bytes(value.get($s..$e)?.try_into().ok()?)
            };
        }
        let hdr = *value.first()?;
        let (basic, vh) = (hdr & 0x03, hdr >> 2);
        match basic {
            BASIC_SHORT_STRING => Some(Self::Str(value.get(1..1 + vh as usize)?)),
            BASIC_PRIMITIVE => match vh {
                PRIM_NULL => Some(Self::Null),
                PRIM_TRUE | PRIM_FALSE => Some(Self::Bool(vh == PRIM_TRUE)),
                PRIM_INT8 => Some(Self::Int8(*value.get(1)? as i8)),
                PRIM_INT16 => Some(Self::Int16(le!(i16, 1, 3))),
                PRIM_INT32 => Some(Self::Int32(le!(i32, 1, 5))),
                PRIM_INT64 => Some(Self::Int64(le!(i64, 1, 9))),
                PRIM_DOUBLE => Some(Self::Float64(le!(f64, 1, 9))),
                PRIM_FLOAT => Some(Self::Float64(f64::from(le!(f32, 1, 5)))),
                PRIM_DECIMAL4 => Some(Self::Decimal4 {
                    scale: *value.get(1)? as i8,
                    value: le!(i32, 2, 6),
                }),
                PRIM_DECIMAL8 => Some(Self::Decimal8 {
                    scale: *value.get(1)? as i8,
                    value: le!(i64, 2, 10),
                }),
                PRIM_DECIMAL16 => Some(Self::Decimal16 {
                    scale: *value.get(1)? as i8,
                    value: le!(i128, 2, 18),
                }),
                PRIM_DATE => Some(Self::Date32(le!(i32, 1, 5))),
                PRIM_TIMESTAMP_UTC_MICROS
                | PRIM_TIMESTAMP_NTZ_MICROS
                | PRIM_TIMESTAMP_UTC_NANOS
                | PRIM_TIMESTAMP_NTZ_NANOS => Some(Self::Timestamp64 {
                    ticks: le!(i64, 1, 9),
                    tz_id: u16::from(matches!(
                        vh,
                        PRIM_TIMESTAMP_UTC_MICROS | PRIM_TIMESTAMP_UTC_NANOS
                    )),
                    unit: if matches!(vh, PRIM_TIMESTAMP_UTC_MICROS | PRIM_TIMESTAMP_NTZ_MICROS) {
                        TimeUnit::Microsecond
                    } else {
                        TimeUnit::Nanosecond
                    },
                }),
                PRIM_BINARY | PRIM_LONG_STRING => {
                    let len = le!(u32, 1, 5) as usize;
                    let slice = value.get(5..5usize.checked_add(len)?)?;
                    Some(if vh == PRIM_BINARY {
                        Self::Binary(slice)
                    } else {
                        Self::Str(slice)
                    })
                }
                _ => None,
            },
            BASIC_ARRAY => {
                let off_size = (vh & 3) + 1;
                let (len, data) = parse_container_len(value, ((vh >> 2) & 1) != 0)?;
                let values_start = len.checked_add(1)?.checked_mul(off_size as usize)?;
                (values_start <= data.len()).then_some(Self::Array(VariantArrayRef {
                    metadata,
                    data,
                    len,
                    off_size,
                    values_start,
                }))
            }
            BASIC_OBJECT => {
                let (off_size, id_size) = ((vh & 3) + 1, ((vh >> 2) & 3) + 1);
                let (len, data) = parse_container_len(value, ((vh >> 4) & 1) != 0)?;
                let offsets_start = len.checked_mul(id_size as usize)?;
                let values_start = offsets_start
                    .checked_add(len.checked_add(1)?.checked_mul(off_size as usize)?)?;
                (values_start <= data.len()).then_some(Self::Object(VariantObjectRef {
                    metadata,
                    data,
                    len,
                    id_size,
                    off_size,
                    offsets_start,
                    values_start,
                }))
            }
            _ => None,
        }
    }

    /// Returns `true` if this value is [`VariantRef::Null`].
    #[inline]
    #[must_use]
    pub const fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    /// Extracts `(unscaled, scale)` for integer or decimal variants without allocating.
    #[inline]
    #[must_use]
    pub const fn as_decimal(&self) -> Option<(i128, i8)> {
        match *self {
            Self::Int8(v) => Some((v as i128, 0)),
            Self::Int16(v) => Some((v as i128, 0)),
            Self::Int32(v) => Some((v as i128, 0)),
            Self::Int64(v) => Some((v as i128, 0)),
            Self::Decimal4 { value, scale } => Some((value as i128, scale)),
            Self::Decimal8 { value, scale } => Some((value as i128, scale)),
            Self::Decimal16 { value, scale } => Some((value, scale)),
            _ => None,
        }
    }

    /// Zero-allocation hash in the unified Mersenne `2^61 - 1` cross-type numeric hash space.
    #[must_use]
    pub fn hash(&self, seed: u64) -> u64 {
        self.hash_depth(seed, 0)
    }

    fn hash_depth(&self, seed: u64, depth: usize) -> u64 {
        if depth >= MAX_VARIANT_DEPTH {
            return hash_null_key(seed);
        }
        match *self {
            Self::Null => hash_null_key(seed),
            Self::Bool(b) => hash_bool(b, seed),
            Self::Int8(v) => hash_numeric_i64(i64::from(v), seed),
            Self::Int16(v) => hash_numeric_i64(i64::from(v), seed),
            Self::Int32(v) | Self::Date32(v) => hash_numeric_i64(i64::from(v), seed),
            Self::Int64(v) => hash_numeric_i64(v, seed),
            Self::Timestamp64 { ticks, unit, .. } => {
                hash_numeric_decimal128(timestamp_to_nanos(ticks, unit), 0, seed)
            }
            Self::Float64(f) => hash_numeric_f64(f, seed),
            Self::Decimal4 { .. } | Self::Decimal8 { .. } | Self::Decimal16 { .. } => {
                let (v, s) = self.as_decimal().unwrap();
                hash_numeric_decimal128(v, s, seed)
            }
            Self::Str(s) | Self::Binary(s) => hash_bytes(s, seed),
            Self::Array(arr) => {
                let mut acc = hash_array_init(arr.len(), seed);
                for i in 0..arr.len() {
                    let eh = arr
                        .get(i)
                        .map_or_else(|| hash_null_key(seed), |v| v.hash_depth(seed, depth + 1));
                    acc = hash_array_step(acc, i, eh);
                }
                acc
            }
            Self::Object(obj) => {
                let mut acc = hash_object_init(obj.len(), seed);
                for i in 0..obj.len() {
                    if let Some((k, v)) = obj.get_at(i) {
                        acc = hash_object_step(acc, k, v.hash_depth(seed, depth + 1), seed);
                    }
                }
                acc
            }
        }
    }

    #[inline]
    const fn jq_rank(&self) -> u8 {
        match self {
            Self::Null => 0,
            Self::Bool(false) => 1,
            Self::Bool(true) => 2,
            Self::Int8(_)
            | Self::Int16(_)
            | Self::Int32(_)
            | Self::Int64(_)
            | Self::Float64(_)
            | Self::Decimal4 { .. }
            | Self::Decimal8 { .. }
            | Self::Decimal16 { .. } => 3,
            Self::Str(_) => 4,
            Self::Binary(_) => 5,
            Self::Date32(_) | Self::Timestamp64 { .. } => 6,
            Self::Array(_) => 7,
            Self::Object(_) => 8,
        }
    }

    /// Zero-allocation total order matching `CmpMode::JqTotalOrder`.
    #[must_use]
    pub fn cmp_jq_total(&self, other: &VariantRef<'_>) -> Ordering {
        self.cmp_jq_total_depth(other, 0)
    }

    /// Zero-allocation total order aligning `Float64(NaN)` with SQL `MIN`/`MAX` semantics.
    #[must_use]
    pub fn cmp_sql_minmax(&self, other: &VariantRef<'_>) -> Ordering {
        let (ra, rb) = (self.jq_rank(), other.jq_rank());
        if ra != rb {
            return ra.cmp(&rb);
        }
        if ra == 3 {
            return match (*self, *other) {
                (Self::Float64(a), VariantRef::Float64(b)) => {
                    hash::f64_to_minmax_u64(a).cmp(&hash::f64_to_minmax_u64(b))
                }
                (Self::Float64(a), _) if a.is_nan() => Ordering::Greater,
                (_, VariantRef::Float64(b)) if b.is_nan() => Ordering::Less,
                _ => self.cmp_jq_total(other),
            };
        }
        self.cmp_jq_total(other)
    }

    fn cmp_jq_total_depth(&self, other: &VariantRef<'_>, depth: usize) -> Ordering {
        let (ra, rb) = (self.jq_rank(), other.jq_rank());
        if ra != rb {
            return ra.cmp(&rb);
        }
        if depth >= MAX_VARIANT_DEPTH {
            return Ordering::Equal;
        }
        match (*self, *other) {
            (Self::Null, VariantRef::Null) | (Self::Bool(_), VariantRef::Bool(_)) => {
                Ordering::Equal
            }
            (Self::Float64(a), VariantRef::Float64(b)) => {
                f64_to_sortable_u64(a).cmp(&f64_to_sortable_u64(b))
            }
            (Self::Float64(a), b) => b.as_decimal().map_or(Ordering::Equal, |(v, s)| {
                cmp_decimal_vs_f64_total(v, s, a).reverse()
            }),
            (a, VariantRef::Float64(b)) => a
                .as_decimal()
                .map_or(Ordering::Equal, |(v, s)| cmp_decimal_vs_f64_total(v, s, b)),
            (a, b) if ra == 3 => a
                .as_decimal()
                .zip(b.as_decimal())
                .map_or(Ordering::Equal, |((va, sa), (vb, sb))| {
                    cmp_decimal128_exact(va, sa, vb, sb)
                }),
            (Self::Str(a), VariantRef::Str(b)) | (Self::Binary(a), VariantRef::Binary(b)) => {
                a.cmp(b)
            }
            (Self::Date32(a), VariantRef::Date32(b)) => a.cmp(&b),
            (
                Self::Timestamp64 {
                    ticks: a, unit: ua, ..
                },
                VariantRef::Timestamp64 {
                    ticks: b, unit: ub, ..
                },
            ) => timestamp_to_nanos(a, ua).cmp(&timestamp_to_nanos(b, ub)),
            (Self::Date32(_), VariantRef::Timestamp64 { .. }) => Ordering::Less,
            (Self::Timestamp64 { .. }, VariantRef::Date32(_)) => Ordering::Greater,
            (Self::Array(a), VariantRef::Array(b)) => {
                for i in 0..a.len().min(b.len()) {
                    let ord = a
                        .get(i)
                        .unwrap_or(VariantRef::Null)
                        .cmp_jq_total_depth(&b.get(i).unwrap_or(VariantRef::Null), depth + 1);
                    if ord != Ordering::Equal {
                        return ord;
                    }
                }
                a.len().cmp(&b.len())
            }
            (Self::Object(a), VariantRef::Object(b)) => {
                let sorted_a = VariantMetadata::parse(a.metadata).is_some_and(|m| m.is_sorted());
                let sorted_b = VariantMetadata::parse(b.metadata).is_some_and(|m| m.is_sorted());
                if sorted_a && sorted_b {
                    cmp_obj_entries(
                        a.len(),
                        b.len(),
                        |i| a.get_key_at(i).unwrap_or(&[]),
                        |i| b.get_key_at(i).unwrap_or(&[]),
                        |i| a.get_at(i).map_or(VariantRef::Null, |(_, v)| v),
                        |i| b.get_at(i).map_or(VariantRef::Null, |(_, v)| v),
                        depth,
                    )
                } else {
                    let mut ea: Vec<_> = (0..a.len()).filter_map(|i| a.get_at(i)).collect();
                    let mut eb: Vec<_> = (0..b.len()).filter_map(|i| b.get_at(i)).collect();
                    ea.sort_unstable_by(|x, y| x.0.cmp(y.0));
                    eb.sort_unstable_by(|x, y| x.0.cmp(y.0));
                    cmp_obj_entries(
                        ea.len(),
                        eb.len(),
                        |i| ea[i].0,
                        |i| eb[i].0,
                        |i| ea[i].1,
                        |i| eb[i].1,
                        depth,
                    )
                }
            }
            _ => Ordering::Equal,
        }
    }

    /// Strict same-family comparison for `Sql3vl` and `Sq` dialects.
    #[allow(dead_code)]
    pub(crate) fn cmp_strict(&self, other: &VariantRef<'_>) -> Result<Option<Ordering>, ()> {
        match (*self, *other) {
            (Self::Bool(a), VariantRef::Bool(b)) => Ok(Some(a.cmp(&b))),
            (Self::Str(a), VariantRef::Str(b)) | (Self::Binary(a), VariantRef::Binary(b)) => {
                Ok(Some(a.cmp(b)))
            }
            (Self::Date32(a), VariantRef::Date32(b)) => Ok(Some(a.cmp(&b))),
            (
                Self::Timestamp64 {
                    ticks: a, unit: ua, ..
                },
                VariantRef::Timestamp64 {
                    ticks: b, unit: ub, ..
                },
            ) => Ok(Some(
                timestamp_to_nanos(a, ua).cmp(&timestamp_to_nanos(b, ub)),
            )),
            (a, b) => cmp_numeric_refs(a, b),
        }
    }

    /// Deep structural equality matching `jq 1.8.2`.
    #[allow(dead_code)]
    #[must_use]
    pub(crate) fn eq_jq(&self, other: &VariantRef<'_>) -> bool {
        self.eq_jq_depth(other, 0)
    }

    #[allow(dead_code)]
    fn eq_jq_depth(&self, other: &VariantRef<'_>, depth: usize) -> bool {
        if depth >= MAX_VARIANT_DEPTH {
            return false;
        }
        match (*self, *other) {
            (Self::Null, VariantRef::Null) => true,
            (Self::Array(a), VariantRef::Array(b)) => {
                a.len() == b.len()
                    && (0..a.len()).all(|i| {
                        a.get(i)
                            .unwrap_or(VariantRef::Null)
                            .eq_jq_depth(&b.get(i).unwrap_or(VariantRef::Null), depth + 1)
                    })
            }
            (Self::Object(a), VariantRef::Object(b)) => {
                a.len() == b.len()
                    && (0..a.len()).all(|i| {
                        a.get_at(i).is_some_and(|(ka, va)| {
                            b.get(ka).is_some_and(|vb| va.eq_jq_depth(&vb, depth + 1))
                        })
                    })
            }
            _ => self.cmp_strict(other) == Ok(Some(Ordering::Equal)),
        }
    }

    /// Zero-allocation comparison against a [`ScalarValue`].
    #[must_use]
    pub fn cmp_vs_scalar(&self, rhs: &ScalarValue) -> Option<Ordering> {
        match (*self, rhs) {
            (Self::Bool(a), ScalarValue::Bool(b)) => Some(a.cmp(b)),
            (Self::Str(a), ScalarValue::Utf8(b)) => Some(a.cmp(b.as_bytes())),
            (Self::Binary(a), ScalarValue::Binary(b)) => Some(a.cmp(b.as_slice())),
            (Self::Date32(a), ScalarValue::Date32(b)) => Some(a.cmp(b)),
            (
                Self::Timestamp64 {
                    ticks: a, unit: ua, ..
                },
                ScalarValue::Timestamp64 {
                    ticks: b, unit: ub, ..
                },
            ) => Some(timestamp_to_nanos(a, ua).cmp(&timestamp_to_nanos(*b, *ub))),
            (Self::Float64(a), ScalarValue::Float64(b)) => a.partial_cmp(b),
            (Self::Float64(a), ScalarValue::Int32(b)) => a.partial_cmp(&f64::from(*b)),
            (Self::Float64(a), ScalarValue::Int64(b)) => cmp_i64_f64(*b, a).map(Ordering::reverse),
            (Self::Float64(a), ScalarValue::UInt64(b)) => cmp_u64_f64(*b, a).map(Ordering::reverse),
            (Self::Float64(a), r) => {
                let (v, s) = predicate::scalar_as_decimal(r)?;
                cmp_decimal_vs_f64(v, s, a).map(Ordering::reverse)
            }
            (v, ScalarValue::Float64(b)) => {
                let (val, scale) = v.as_decimal()?;
                cmp_decimal_vs_f64(val, scale, *b)
            }
            (v, r) => {
                let ((va, sa), (vb, sb)) = (v.as_decimal()?, predicate::scalar_as_decimal(r)?);
                Some(cmp_decimal128_exact(va, sa, vb, sb))
            }
        }
    }

    /// Zero-allocation predicate evaluation supporting exact cross-type numeric comparisons.
    #[must_use]
    pub fn eval_predicate(&self, op: &PredicateOp) -> bool {
        if let PredicateOp::Or(ops) = op {
            return ops.iter().any(|sub| self.eval_predicate(sub));
        }
        if self.is_null() {
            return matches!(op, PredicateOp::IsNull);
        }
        match op {
            PredicateOp::IsNull => false,
            PredicateOp::IsNotNull => true,
            PredicateOp::Cmp(cmp, target) => self.eval_cmp_scalar(*cmp, target),
            PredicateOp::Between {
                lo,
                hi,
                lo_inclusive,
                hi_inclusive,
            } => {
                let (lo_op, hi_op) = predicate::bound_ops(*lo_inclusive, *hi_inclusive);
                self.eval_cmp_scalar(lo_op, lo) && self.eval_cmp_scalar(hi_op, hi)
            }
            PredicateOp::InList(list) => list
                .iter()
                .any(|item| self.eval_cmp_scalar(CmpOp::Eq, item)),
            PredicateOp::Prefix(prefix) => match self {
                Self::Str(b) | Self::Binary(b) => b.starts_with(prefix.as_bytes()),
                _ => false,
            },
            PredicateOp::Or(_) => unreachable!(),
        }
    }

    #[inline]
    fn eval_cmp_scalar(&self, cmp: CmpOp, target: &ScalarValue) -> bool {
        let lhs_num = matches!(self, Self::Float64(_)) || self.as_decimal().is_some();
        let rhs_num = matches!(target, ScalarValue::Float64(_))
            || predicate::scalar_as_decimal(target).is_some();
        if lhs_num
            && rhs_num
            && (matches!(self, Self::Float64(f) if f.is_nan())
                || matches!(target, ScalarValue::Float64(f) if f.is_nan()))
        {
            return cmp == CmpOp::Ne;
        }
        self.cmp_vs_scalar(target)
            .is_some_and(|ord| cmp.matches(ord))
    }

    /// Materializes this [`VariantRef`] as an owned [`ScalarValue`].
    #[must_use]
    pub fn to_scalar(&self, raw_value: &[u8], typed: bool) -> ScalarValue {
        match *self {
            Self::Null => ScalarValue::Null,
            Self::Bool(b) => ScalarValue::Bool(b),
            Self::Int8(v) => ScalarValue::Int32(i32::from(v)),
            Self::Int16(v) => ScalarValue::Int32(i32::from(v)),
            Self::Int32(v) => ScalarValue::Int32(v),
            Self::Int64(v) => ScalarValue::Int64(v),
            Self::Float64(f) => ScalarValue::Float64(f),
            Self::Decimal4 { value, scale } if typed || scale != 0 => ScalarValue::Decimal128 {
                value: i128::from(value),
                precision: 9,
                scale,
            },
            Self::Decimal4 { value, .. } => ScalarValue::Int32(value),
            Self::Decimal8 { value, scale } if typed || scale != 0 => ScalarValue::Decimal128 {
                value: i128::from(value),
                precision: 18,
                scale,
            },
            Self::Decimal8 { value, .. } => ScalarValue::Int64(value),
            Self::Decimal16 { value, scale } if typed || scale != 0 => ScalarValue::Decimal128 {
                value,
                precision: 38,
                scale,
            },
            Self::Decimal16 { value, .. } => ScalarValue::Int128(value),
            Self::Date32(d) if typed => ScalarValue::Date32(d),
            Self::Date32(d) => ScalarValue::Int32(d),
            Self::Timestamp64 { ticks, tz_id, unit } if typed => {
                ScalarValue::Timestamp64 { ticks, tz_id, unit }
            }
            Self::Timestamp64 { ticks, .. } => ScalarValue::Int64(ticks),
            Self::Str(s) => ScalarValue::Utf8(String::from_utf8_lossy(s).into_owned()),
            Self::Binary(b) => ScalarValue::Binary(b.to_vec()),
            Self::Array(arr) => ScalarValue::variant(arr.metadata, raw_value),
            Self::Object(obj) => ScalarValue::variant(obj.metadata, raw_value),
        }
    }
}

#[inline]
fn cmp_decimal_vs_f64_total(v: i128, scale: i8, f: f64) -> Ordering {
    if f.is_nan() {
        Ordering::Greater
    } else {
        cmp_decimal_vs_f64(v, scale, f).unwrap_or(Ordering::Equal)
    }
}
