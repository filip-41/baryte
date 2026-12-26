//! Typed `.sty` zone-map statistics (`StyZoneMapEntry`), Split Block Bloom Filter (`Sbbf256`)
//! serialization/pruning adapter, Paper E sketch wire descriptors (`UltraLogLog`, `KllSketch`,
//! `DdSketch`), and sound predicate pruning (`#![forbid(unsafe_code)]`, `no_std`).

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::model::columnar::{
    CmpOp, ColumnData, ColumnVector, LogicalType, PredicateOp, Sbbf256, ScalarValue, ScanPredicate,
    eval_stats_may_match, hash::mix64,
};

use super::StyError;
use super::footer::{PhysicalType, StringPool, StringPoolBuilder};
use super::variant_shred::{
    ShreddedVariant, StyVariantShredNode, can_skip_shredded_unit, compute_shred_skip_stats,
};
use super::wire::{
    compute_masked_crc, push_le, read_u16_le, read_u32_le, read_u64_le, try_reserve_bytes, try_vec,
    u8_enum, verify_masked_crc, wire_len_to_usize, xxh64,
};

const MAX_BOUND_PREFIX: usize = 64;
pub(crate) const MAX_SBBF_BLOCKS: u32 = 524_288;
pub(crate) const SBBF_HASH_XXH64_SEED0: u8 = 1;
pub(crate) const SBBF_ALG_PARQUET_256B: u8 = 1;

pub(crate) mod stat_flags {
    pub(crate) const HAS_MIN: u16 = 1 << 0;
    pub(crate) const HAS_MAX: u16 = 1 << 1;
    pub(crate) const MIN_TRUNCATED: u16 = 1 << 2;
    pub(crate) const MAX_TRUNCATED: u16 = 1 << 3;
    pub(crate) const INLINE_BOUNDS: u16 = 1 << 4;
    pub(crate) const ALL_NULL: u16 = 1 << 5;
    pub(crate) const EXACT_NDV: u16 = 1 << 6;
}

u8_enum!(
    pub(crate) enum SketchKind (StyError::CorruptFormat("unknown sketch kind tag")) {
        UltraLogLog = 1, KllF64 = 2, KllI64 = 3, DdSketch = 4,
    }
);

// ============================================================================
// Section 6: StyZoneMapEntry (48 Bytes)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StyZoneMapEntry {
    pub(crate) value_count: u64,
    pub(crate) null_count: u64,
    pub(crate) nan_count: u64,
    pub(crate) min_repr: u64,
    pub(crate) max_repr: u64,
    pub(crate) distinct_count_exact_or_est: u32,
    pub(crate) stat_flags: u16,
    pub(crate) phys_type: PhysicalType,
}

impl StyZoneMapEntry {
    pub(crate) const STRIDE: usize = 48;

    #[must_use]
    pub(crate) const fn empty(phys_type: PhysicalType) -> Self {
        Self {
            value_count: 0,
            null_count: 0,
            nan_count: 0,
            min_repr: 0,
            max_repr: 0,
            distinct_count_exact_or_est: u32::MAX,
            stat_flags: 0,
            phys_type,
        }
    }

    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        push_le!(
            out,
            self.value_count,
            self.null_count,
            self.nan_count,
            self.min_repr,
            self.max_repr,
            self.distinct_count_exact_or_est,
            self.stat_flags
        );
        out.extend_from_slice(&[self.phys_type as u8, 0]);
    }

    pub(crate) fn decode(src: &[u8; Self::STRIDE]) -> Result<Self, StyError> {
        if src[47] != 0 {
            return Err(StyError::InvalidReservedBytes("zone map reserved != 0"));
        }
        let (value_count, null_count) = (read_u64_le(src, 0)?, read_u64_le(src, 8)?);
        if null_count > value_count {
            return Err(StyError::CorruptFormat("zone map null_count > value_count"));
        }
        Ok(Self {
            value_count,
            null_count,
            nan_count: read_u64_le(src, 16)?,
            min_repr: read_u64_le(src, 24)?,
            max_repr: read_u64_le(src, 32)?,
            distinct_count_exact_or_est: read_u32_le(src, 40)?,
            stat_flags: read_u16_le(src, 44)?,
            phys_type: PhysicalType::from_u8(src[46])?,
        })
    }

    #[inline]
    #[must_use]
    pub(crate) const fn has_min_max(&self) -> bool {
        (self.stat_flags & (stat_flags::HAS_MIN | stat_flags::HAS_MAX))
            == (stat_flags::HAS_MIN | stat_flags::HAS_MAX)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_all_null(&self) -> bool {
        (self.stat_flags & stat_flags::ALL_NULL) != 0
            || (self.value_count > 0 && self.null_count == self.value_count)
    }

    #[must_use]
    pub(crate) fn to_min_max_scalars(
        self,
        logical_type: &LogicalType,
        pool: &StringPool,
    ) -> (Option<ScalarValue>, Option<ScalarValue>) {
        if !self.has_min_max() {
            return (None, None);
        }
        let inline = (self.stat_flags & stat_flags::INLINE_BOUNDS) != 0;
        let dec = |repr: u64| -> Option<ScalarValue> {
            match logical_type.unwrap_dict() {
                LogicalType::Bool if inline => Some(ScalarValue::Bool(repr != 0)),
                LogicalType::Int32 if inline => Some(ScalarValue::Int32(repr as u32 as i32)),
                LogicalType::Date32 if inline => Some(ScalarValue::Date32(repr as u32 as i32)),
                LogicalType::Int64 if inline => Some(ScalarValue::Int64(repr as i64)),
                LogicalType::Timestamp64 { unit, tz_id } if inline => {
                    Some(ScalarValue::Timestamp64 {
                        ticks: repr as i64,
                        tz_id: *tz_id,
                        unit: *unit,
                    })
                }
                LogicalType::UInt64 if inline => Some(ScalarValue::UInt64(repr)),
                LogicalType::Float64 if inline => Some(ScalarValue::Float64(f64::from_bits(repr))),
                LogicalType::Decimal { precision, scale } => {
                    let value = if inline {
                        if *precision <= 9 {
                            i128::from(repr as u32 as i32)
                        } else {
                            i128::from(repr as i64)
                        }
                    } else {
                        i128::from_le_bytes(pool.get_bytes(repr as u32).ok()?.try_into().ok()?)
                    };
                    Some(ScalarValue::Decimal128 {
                        value,
                        precision: *precision,
                        scale: *scale,
                    })
                }
                LogicalType::Utf8 if !inline => Some(ScalarValue::Utf8(String::from(
                    pool.get_str(repr as u32).ok()?,
                ))),
                LogicalType::Binary if !inline => Some(ScalarValue::Binary(
                    pool.get_bytes(repr as u32).ok()?.to_vec(),
                )),
                _ => None,
            }
        };
        (dec(self.min_repr), dec(self.max_repr))
    }
}

#[inline]
fn cmp_f64_signed_zero(a: f64, b: f64) -> Ordering {
    if a == 0.0 && b == 0.0 {
        b.is_sign_negative().cmp(&a.is_sign_negative())
    } else if a < b {
        Ordering::Less
    } else if a > b {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

fn truncate_min(b: &[u8], is_utf8: bool) -> (&[u8], bool) {
    if b.len() <= MAX_BOUND_PREFIX {
        return (b, false);
    }
    if !is_utf8 {
        return (&b[..MAX_BOUND_PREFIX], true);
    }
    let s = core::str::from_utf8(b).unwrap_or("");
    let mut end = MAX_BOUND_PREFIX.min(s.len());
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    (&s.as_bytes()[..end], true)
}

fn truncate_max(b: &[u8], is_utf8: bool) -> Option<(Vec<u8>, bool)> {
    if b.len() <= MAX_BOUND_PREFIX {
        return Some((b.to_vec(), false));
    }
    if !is_utf8 {
        let p = &b[..MAX_BOUND_PREFIX];
        let pos = p.iter().rposition(|&x| x < u8::MAX)?;
        let mut out = p[..=pos].to_vec();
        out[pos] += 1;
        return Some((out, true));
    }
    let s = core::str::from_utf8(b).ok()?;
    let mut end = MAX_BOUND_PREFIX;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    for (idx, ch) in s[..end].char_indices().rev() {
        let mut next = (ch as u32).saturating_add(1);
        if (0xD800..=0xDFFF).contains(&next) {
            next = 0xE000;
        }
        if let Some(nc) = char::from_u32(next)
            && idx + nc.len_utf8() <= MAX_BOUND_PREFIX
        {
            let mut out = String::with_capacity(idx + nc.len_utf8());
            out.push_str(&s[..idx]);
            out.push(nc);
            return Some((out.into_bytes(), true));
        }
    }
    None
}

#[derive(Debug, Clone)]
pub(crate) struct ZoneMapAccum {
    logical_type: LogicalType,
    phys_type: PhysicalType,
    value_count: u64,
    null_count: u64,
    nan_count: u64,
    mm_i64: Option<(i64, i64)>,
    mm_u64: Option<(u64, u64)>,
    mm_i128: Option<(i128, i128)>,
    mm_f64: Option<(f64, f64)>,
    min_bytes: Option<Vec<u8>>,
    max_bytes: Option<Vec<u8>>,
    min_trunc: bool,
    max_trunc: bool,
    max_overflowed: bool,
}

impl ZoneMapAccum {
    #[must_use]
    pub(crate) fn new(logical_type: &LogicalType) -> Self {
        Self {
            logical_type: logical_type.clone(),
            phys_type: PhysicalType::from_logical(logical_type),
            value_count: 0,
            null_count: 0,
            nan_count: 0,
            mm_i64: None,
            mm_u64: None,
            mm_i128: None,
            mm_f64: None,
            min_bytes: None,
            max_bytes: None,
            min_trunc: false,
            max_trunc: false,
            max_overflowed: false,
        }
    }

    fn upd_i64(&mut self, v: i64) {
        self.mm_i64 = Some(self.mm_i64.map_or((v, v), |(a, b)| (a.min(v), b.max(v))));
    }
    fn upd_u64(&mut self, v: u64) {
        self.mm_u64 = Some(self.mm_u64.map_or((v, v), |(a, b)| (a.min(v), b.max(v))));
    }
    fn upd_i128(&mut self, v: i128) {
        self.mm_i128 = Some(self.mm_i128.map_or((v, v), |(a, b)| (a.min(v), b.max(v))));
    }
    fn upd_f64(&mut self, v: f64) {
        if v.is_nan() {
            self.nan_count += 1;
            return;
        }
        self.mm_f64 = Some(match self.mm_f64 {
            None => (v, v),
            Some((a, b)) => (
                if cmp_f64_signed_zero(v, a) == Ordering::Less {
                    v
                } else {
                    a
                },
                if cmp_f64_signed_zero(v, b) == Ordering::Greater {
                    v
                } else {
                    b
                },
            ),
        });
    }
    fn upd_bytes(&mut self, b: &[u8], is_utf8: bool) {
        let (lo, lo_tr) = truncate_min(b, is_utf8);
        if self.min_bytes.as_deref().is_none_or(|cur| lo < cur) {
            self.min_bytes = Some(lo.to_vec());
            self.min_trunc = lo_tr;
        }
        if !self.max_overflowed {
            match truncate_max(b, is_utf8) {
                Some((hi, hi_tr)) => {
                    if self
                        .max_bytes
                        .as_deref()
                        .is_none_or(|cur| hi.as_slice() > cur)
                    {
                        self.max_bytes = Some(hi);
                        self.max_trunc = hi_tr;
                    }
                }
                None => {
                    self.max_overflowed = true;
                    self.max_bytes = None;
                }
            }
        }
    }

    pub(crate) fn observe_column(&mut self, col: &ColumnVector<'_>, start: usize, end: usize) {
        let end = end.min(col.len());
        if start >= end {
            return;
        }
        self.value_count += (end - start) as u64;
        let is_utf8 = matches!(self.logical_type.unwrap_dict(), LogicalType::Utf8);
        macro_rules! scan_flat {
            ($slice:expr, |$x:ident| $body:expr) => {
                for (i, &$x) in $slice[start..end].iter().enumerate() {
                    if !col.is_valid(start + i) {
                        self.null_count += 1;
                    } else {
                        $body;
                    }
                }
            };
        }
        match &col.data {
            ColumnData::FlatBool(v) => scan_flat!(v, |x| self.upd_u64(u64::from(x != 0))),
            ColumnData::FlatI32(v) => scan_flat!(v, |x| self.upd_i64(i64::from(x))),
            ColumnData::FlatI64(v) => scan_flat!(v, |x| self.upd_i64(x)),
            ColumnData::FlatU64(v) => scan_flat!(v, |x| self.upd_u64(x)),
            ColumnData::FlatI128(v) => scan_flat!(v, |x| self.upd_i128(x)),
            ColumnData::FlatF64(v) => scan_flat!(v, |x| self.upd_f64(x)),
            ColumnData::StringView { views, buffers } => {
                let bufs = buffers.as_slice();
                scan_flat!(views, |sv| self.upd_bytes(sv.as_bytes(bufs), is_utf8));
            }
            ColumnData::Dictionary { keys, values } => {
                for r in start..end {
                    if !col.is_valid(r) {
                        self.null_count += 1;
                    } else {
                        self.observe_scalar(
                            &values.slice_row_typed_scalar(keys.get(r)),
                            is_utf8,
                            1,
                        );
                    }
                }
            }
            ColumnData::Constant { value, .. } => {
                let mut valid_n = 0u64;
                for r in start..end {
                    if !col.is_valid(r) || value.is_null_or_absent() {
                        self.null_count += 1;
                    } else {
                        valid_n += 1;
                    }
                }
                if valid_n > 0 {
                    self.observe_scalar(value, is_utf8, valid_n);
                }
            }
            ColumnData::Variant(_) | ColumnData::Struct { .. } | ColumnData::List { .. } => {
                for r in start..end {
                    if !col.is_valid(r) {
                        self.null_count += 1;
                    }
                }
            }
        }
    }

    fn observe_scalar(&mut self, val: &ScalarValue, is_utf8: bool, repeat: u64) {
        match val {
            ScalarValue::Bool(b) => self.upd_u64(u64::from(*b)),
            ScalarValue::Int32(x) | ScalarValue::Date32(x) => self.upd_i64(i64::from(*x)),
            ScalarValue::Int64(x) | ScalarValue::Timestamp64 { ticks: x, .. } => self.upd_i64(*x),
            ScalarValue::UInt64(x) => self.upd_u64(*x),
            ScalarValue::Int128(x) | ScalarValue::Decimal128 { value: x, .. } => self.upd_i128(*x),
            ScalarValue::Float64(x) if x.is_nan() => self.nan_count += repeat,
            ScalarValue::Float64(x) => self.upd_f64(*x),
            ScalarValue::Utf8(s) => self.upd_bytes(s.as_bytes(), is_utf8),
            ScalarValue::Binary(b) => self.upd_bytes(b.as_slice(), false),
            _ => {}
        }
    }

    pub(crate) fn merge(&mut self, other: &Self) {
        self.value_count = self.value_count.saturating_add(other.value_count);
        self.null_count = self.null_count.saturating_add(other.null_count);
        self.nan_count = self.nan_count.saturating_add(other.nan_count);
        if let Some((a, b)) = other.mm_i64 {
            self.upd_i64(a);
            self.upd_i64(b);
        }
        if let Some((a, b)) = other.mm_u64 {
            self.upd_u64(a);
            self.upd_u64(b);
        }
        if let Some((a, b)) = other.mm_i128 {
            self.upd_i128(a);
            self.upd_i128(b);
        }
        if let Some((a, b)) = other.mm_f64 {
            self.upd_f64(a);
            self.upd_f64(b);
        }
        if let Some(ref b) = other.min_bytes
            && self.min_bytes.as_deref().is_none_or(|c| b.as_slice() < c)
        {
            (self.min_bytes, self.min_trunc) = (Some(b.clone()), other.min_trunc);
        }
        if other.max_overflowed {
            (self.max_overflowed, self.max_bytes) = (true, None);
        } else if !self.max_overflowed
            && let Some(ref b) = other.max_bytes
            && self.max_bytes.as_deref().is_none_or(|c| b.as_slice() > c)
        {
            (self.max_bytes, self.max_trunc) = (Some(b.clone()), other.max_trunc);
        }
    }

    pub(crate) fn finish(
        &self,
        pool: &mut StringPoolBuilder,
        ndv_est: Option<(u32, bool)>,
    ) -> Result<StyZoneMapEntry, StyError> {
        let mut e = StyZoneMapEntry::empty(self.phys_type);
        (e.value_count, e.null_count, e.nan_count) =
            (self.value_count, self.null_count, self.nan_count);
        if let Some((ndv, exact)) = ndv_est {
            e.distinct_count_exact_or_est = ndv;
            if exact {
                e.stat_flags |= stat_flags::EXACT_NDV;
            }
        }
        if self.value_count > 0 && self.null_count == self.value_count {
            e.stat_flags |= stat_flags::ALL_NULL;
            return Ok(e);
        }
        let inline_bits = stat_flags::HAS_MIN | stat_flags::HAS_MAX | stat_flags::INLINE_BOUNDS;
        match self.phys_type {
            PhysicalType::Bool | PhysicalType::UInt64 => {
                if let Some((lo, hi)) = self.mm_u64 {
                    (e.min_repr, e.max_repr) = (lo, hi);
                    e.stat_flags |= inline_bits;
                }
            }
            PhysicalType::Int32 => {
                if let Some((lo, hi)) = self.mm_i64 {
                    (e.min_repr, e.max_repr) =
                        (u64::from((lo as i32) as u32), u64::from((hi as i32) as u32));
                    e.stat_flags |= inline_bits;
                }
            }
            PhysicalType::Int64 => {
                if let Some((lo, hi)) = self.mm_i64 {
                    (e.min_repr, e.max_repr) = (lo as u64, hi as u64);
                    e.stat_flags |= inline_bits;
                }
            }
            PhysicalType::Float64 | PhysicalType::Float32 => {
                if let Some((lo, hi)) = self.mm_f64 {
                    (e.min_repr, e.max_repr) = (lo.to_bits(), hi.to_bits());
                    e.stat_flags |= inline_bits;
                }
            }
            PhysicalType::Int128 => {
                if let Some((lo, hi)) = self.mm_i128 {
                    e.min_repr = u64::from(pool.intern_bytes(&lo.to_le_bytes())?) | (16u64 << 32);
                    e.max_repr = u64::from(pool.intern_bytes(&hi.to_le_bytes())?) | (16u64 << 32);
                    e.stat_flags |= stat_flags::HAS_MIN | stat_flags::HAS_MAX;
                }
            }
            PhysicalType::Utf8 | PhysicalType::Binary => {
                if let Some(ref lo) = self.min_bytes {
                    e.min_repr = u64::from(pool.intern_bytes(lo)?) | ((lo.len() as u64) << 32);
                    e.stat_flags |= stat_flags::HAS_MIN
                        | if self.min_trunc {
                            stat_flags::MIN_TRUNCATED
                        } else {
                            0
                        };
                }
                if let Some(ref hi) = self.max_bytes {
                    e.max_repr = u64::from(pool.intern_bytes(hi)?) | ((hi.len() as u64) << 32);
                    e.stat_flags |= stat_flags::HAS_MAX
                        | if self.max_trunc {
                            stat_flags::MAX_TRUNCATED
                        } else {
                            0
                        };
                }
            }
            PhysicalType::Null | PhysicalType::Container => {}
        }
        Ok(e)
    }
}

// ============================================================================
// Section 8: Split Block Bloom Filters (StySbbfDirEntry + Sbbf256 Adapter)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StySbbfDirEntry {
    pub(crate) file_offset: u64,
    pub(crate) byte_len: u32,
    pub(crate) num_blocks: u32,
    pub(crate) ndv_target: u32,
    pub(crate) fpp_ppm: u32,
    pub(crate) hash_alg: u8,
    pub(crate) filter_alg: u8,
    pub(crate) codec: u8,
    pub(crate) bitset_crc32c_masked: u32,
}

impl StySbbfDirEntry {
    pub(crate) const STRIDE: usize = 32;

    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        push_le!(
            out,
            self.file_offset,
            self.byte_len,
            self.num_blocks,
            self.ndv_target,
            self.fpp_ppm
        );
        out.extend_from_slice(&[self.hash_alg, self.filter_alg, self.codec, 0]);
        push_le!(out, self.bitset_crc32c_masked);
    }

    pub(crate) fn decode(src: &[u8; Self::STRIDE]) -> Result<Self, StyError> {
        if src[27] != 0 {
            return Err(StyError::InvalidReservedBytes("SBBF dir reserved != 0"));
        }
        let (byte_len, num_blocks) = (read_u32_le(src, 8)?, read_u32_le(src, 12)?);
        if num_blocks == 0
            || !num_blocks.is_power_of_two()
            || num_blocks > MAX_SBBF_BLOCKS
            || u64::from(byte_len) != u64::from(num_blocks) * 32
        {
            return Err(StyError::CorruptFormat("invalid SBBF block geometry"));
        }
        if src[24] != SBBF_HASH_XXH64_SEED0 || src[25] != SBBF_ALG_PARQUET_256B || src[26] != 0 {
            return Err(StyError::UnsupportedCapability(
                "unsupported SBBF algorithm",
            ));
        }
        Ok(Self {
            file_offset: read_u64_le(src, 0)?,
            byte_len,
            num_blocks,
            ndv_target: read_u32_le(src, 16)?,
            fpp_ppm: read_u32_le(src, 20)?,
            hash_alg: src[24],
            filter_alg: src[25],
            codec: src[26],
            bitset_crc32c_masked: read_u32_le(src, 28)?,
        })
    }
}

#[must_use]
pub(crate) fn hash_scalar_xxh64(val: &ScalarValue, logical_type: &LogicalType) -> Option<u64> {
    match (logical_type.unwrap_dict(), val) {
        (LogicalType::Bool, ScalarValue::Bool(b)) => Some(xxh64(&[u8::from(*b)], 0)),
        (LogicalType::Int32, ScalarValue::Int32(x))
        | (LogicalType::Date32, ScalarValue::Date32(x)) => Some(xxh64(&x.to_le_bytes(), 0)),
        (LogicalType::Int32, ScalarValue::Int64(x)) => {
            i32::try_from(*x).ok().map(|v| xxh64(&v.to_le_bytes(), 0))
        }
        (LogicalType::Int64, ScalarValue::Int64(x)) => Some(xxh64(&x.to_le_bytes(), 0)),
        (LogicalType::Int64, ScalarValue::Int32(x)) => Some(xxh64(&i64::from(*x).to_le_bytes(), 0)),
        (LogicalType::UInt64, ScalarValue::UInt64(x)) => Some(xxh64(&x.to_le_bytes(), 0)),
        (LogicalType::UInt64, ScalarValue::Int64(x)) => {
            u64::try_from(*x).ok().map(|v| xxh64(&v.to_le_bytes(), 0))
        }
        (LogicalType::UInt64, ScalarValue::Int32(x)) => {
            u64::try_from(*x).ok().map(|v| xxh64(&v.to_le_bytes(), 0))
        }
        (
            LogicalType::Timestamp64 { unit, .. },
            ScalarValue::Timestamp64 {
                ticks, unit: su, ..
            },
        ) if su == unit => Some(xxh64(&ticks.to_le_bytes(), 0)),
        (LogicalType::Float64, ScalarValue::Float64(x)) if !x.is_nan() => {
            let norm = if *x == 0.0 { 0.0f64 } else { *x };
            Some(xxh64(&norm.to_bits().to_le_bytes(), 0))
        }
        (
            LogicalType::Decimal { precision, scale },
            ScalarValue::Decimal128 {
                value, scale: ss, ..
            },
        ) if ss == scale => match *precision {
            0..=9 => i32::try_from(*value)
                .ok()
                .map(|v| xxh64(&v.to_le_bytes(), 0)),
            10..=18 => i64::try_from(*value)
                .ok()
                .map(|v| xxh64(&v.to_le_bytes(), 0)),
            _ => Some(xxh64(&value.to_le_bytes(), 0)),
        },
        (LogicalType::Utf8, ScalarValue::Utf8(s)) => Some(xxh64(s.as_bytes(), 0)),
        (LogicalType::Binary, ScalarValue::Binary(b)) => Some(xxh64(b.as_slice(), 0)),
        _ => None,
    }
}

#[must_use]
pub(crate) fn hash_col_row_xxh64(col: &ColumnVector<'_>, row: usize) -> Option<u64> {
    if !col.is_valid(row) {
        return None;
    }
    match &col.data {
        ColumnData::FlatBool(v) => Some(xxh64(&[u8::from(v[row] != 0)], 0)),
        ColumnData::FlatI32(v) => Some(xxh64(&v[row].to_le_bytes(), 0)),
        ColumnData::FlatI64(v) => Some(xxh64(&v[row].to_le_bytes(), 0)),
        ColumnData::FlatU64(v) => Some(xxh64(&v[row].to_le_bytes(), 0)),
        ColumnData::FlatI128(v) => Some(xxh64(&v[row].to_le_bytes(), 0)),
        ColumnData::FlatF64(v) if !v[row].is_nan() => {
            let norm = if v[row] == 0.0 { 0.0f64 } else { v[row] };
            Some(xxh64(&norm.to_bits().to_le_bytes(), 0))
        }
        ColumnData::StringView { views, buffers } => Some(xxh64(views[row].as_bytes(buffers), 0)),
        ColumnData::Dictionary { keys, values } => hash_col_row_xxh64(values, keys.get(row)),
        ColumnData::Constant { value, .. } => hash_scalar_xxh64(value, &col.logical_type),
        _ => None,
    }
}

#[derive(Debug, Clone)]
pub(crate) struct StySbbfBuilder {
    blocks: Vec<[u32; 8]>,
    shift: u32,
    ndv_target: u32,
}

impl StySbbfBuilder {
    #[must_use]
    pub(crate) fn with_ndv(expected_ndv: usize) -> Self {
        let num_blocks = Sbbf256::layout_for_ndv(expected_ndv.max(1))
            .0
            .min(MAX_SBBF_BLOCKS as usize);
        Self {
            blocks: vec![[0u32; 8]; num_blocks],
            shift: 64 - num_blocks.trailing_zeros().min(63),
            ndv_target: u32::try_from(expected_ndv.max(1)).unwrap_or(u32::MAX),
        }
    }

    #[inline]
    pub(crate) fn insert_hash(&mut self, h: u64) {
        let bi = if self.blocks.len() == 1 {
            0
        } else {
            (h >> self.shift) as usize
        };
        let (_, mask) = Sbbf256::block_index_and_mask(0, 0, h);
        for (dst, &m) in self.blocks[bi].iter_mut().zip(&mask) {
            *dst |= m;
        }
    }

    pub(crate) fn fold_to_observed_ndv(&mut self, observed_ndv: usize) {
        let target = Sbbf256::layout_for_ndv(observed_ndv.max(1))
            .0
            .min(self.blocks.len())
            .max(1);
        while self.blocks.len() > target && self.blocks.len() >= 2 {
            let half = self.blocks.len() / 2;
            let mut next = Vec::with_capacity(half);
            for i in 0..half {
                let (a, b) = (self.blocks[i * 2], self.blocks[i * 2 + 1]);
                next.push(core::array::from_fn(|k| a[k] | b[k]));
            }
            self.blocks = next;
            self.shift = 64 - self.blocks.len().trailing_zeros().min(63);
        }
        self.ndv_target = u32::try_from(observed_ndv.max(1)).unwrap_or(u32::MAX);
    }

    pub(crate) fn finish_bytes(&self) -> Result<(Vec<u8>, u32, u32, u32), StyError> {
        let byte_len = self
            .blocks
            .len()
            .checked_mul(32)
            .ok_or(StyError::AddressSpaceOverflow)?;
        let mut out = try_vec(byte_len)?;
        for blk in &self.blocks {
            for &w in blk {
                push_le!(out, w);
            }
        }
        let crc = compute_masked_crc(&out);
        Ok((out, self.blocks.len() as u32, self.ndv_target, crc))
    }
}

#[derive(Debug, Clone)]
pub(crate) struct StySbbfFilter {
    inner: Sbbf256,
}

impl StySbbfFilter {
    pub(crate) fn decode(raw: &[u8], entry: &StySbbfDirEntry) -> Result<Self, StyError> {
        if raw.len() != wire_len_to_usize(u64::from(entry.byte_len))? {
            return Err(StyError::CorruptFormat("SBBF payload length mismatch"));
        }
        verify_masked_crc(raw, entry.bitset_crc32c_masked, "SBBF bitset")?;
        let (block_chunks, rem) = raw.as_chunks::<32>();
        if !rem.is_empty() || block_chunks.len() != entry.num_blocks as usize {
            return Err(StyError::CorruptFormat("SBBF block chunk count mismatch"));
        }
        let mut blocks = try_vec(block_chunks.len())?;
        for chunk in block_chunks {
            let (words, _) = chunk.as_chunks::<4>();
            blocks.push(core::array::from_fn(|i| u32::from_le_bytes(words[i])));
        }
        Ok(Self {
            inner: Sbbf256::from_blocks(blocks),
        })
    }

    #[inline]
    #[must_use]
    pub(crate) fn contains_hash(&self, h: u64) -> bool {
        self.inner.contains_hash(h)
    }
}

// ============================================================================
// Section 7: Sketches (`StySketchEntry` + Wire UltraLogLog `p = 12`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StySketchEntry {
    pub(crate) target_col_id: u32,
    pub(crate) target_stripe_id: u32,
    pub(crate) sketch_kind: SketchKind,
    pub(crate) sketch_flags: u8,
    pub(crate) sketch_param: u16,
    pub(crate) blob_rel_offset: u32,
    pub(crate) blob_byte_len: u32,
    pub(crate) blob_crc32c_masked: u32,
}

impl StySketchEntry {
    pub(crate) const STRIDE: usize = 24;

    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        push_le!(out, self.target_col_id, self.target_stripe_id);
        out.extend_from_slice(&[self.sketch_kind as u8, self.sketch_flags]);
        push_le!(
            out,
            self.sketch_param,
            self.blob_rel_offset,
            self.blob_byte_len,
            self.blob_crc32c_masked
        );
    }

    pub(crate) fn decode(src: &[u8; Self::STRIDE]) -> Result<Self, StyError> {
        Ok(Self {
            target_col_id: read_u32_le(src, 0)?,
            target_stripe_id: read_u32_le(src, 4)?,
            sketch_kind: SketchKind::from_u8(src[8])?,
            sketch_flags: src[9],
            sketch_param: read_u16_le(src, 10)?,
            blob_rel_offset: read_u32_le(src, 12)?,
            blob_byte_len: read_u32_le(src, 16)?,
            blob_crc32c_masked: read_u32_le(src, 20)?,
        })
    }
}

pub(crate) const ULL_WIRE_MAGIC: u8 = 0x55;
pub(crate) const ULL_WIRE_VER: u8 = 1;
pub(crate) const ULL_P: u32 = 12;
pub(crate) const ULL_M: usize = 1 << ULL_P;
const ULL_MAX_NLZ: u8 = (64 - ULL_P + 1) as u8;

#[derive(Debug, Clone)]
pub(crate) struct UllWireBuilder {
    regs: Box<[u8; ULL_M]>,
}

impl UllWireBuilder {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            regs: Box::new([0u8; ULL_M]),
        }
    }

    #[inline(always)]
    const fn update_reg(r: u8, nlz: u8) -> u8 {
        let k = r >> 2;
        if nlz > k {
            let diff = nlz - k;
            let low = if k == 0 || diff >= 3 {
                0
            } else {
                ((0b100 | (r & 0b11)) >> diff) & 0b11
            };
            (nlz << 2) | low
        } else if nlz < k {
            match k - nlz {
                1 => r | 0b10,
                2 => r | 0b01,
                _ => r,
            }
        } else {
            r
        }
    }

    #[inline(always)]
    const fn merge_reg(a: u8, b: u8) -> u8 {
        let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
        let (kh, kl) = (hi >> 2, lo >> 2);
        let diff = kh - kl;
        let nz = ((kl != 0) as u8).wrapping_neg();
        let m0 = ((diff == 0) as u8).wrapping_neg();
        let m1 = ((diff == 1) as u8).wrapping_neg();
        let m2 = ((diff == 2) as u8).wrapping_neg();
        hi | (nz & ((m0 & (lo & 0b11)) | (m1 & (0b10 | ((lo >> 1) & 1))) | (m2 & 1)))
    }

    #[inline]
    pub(crate) fn insert_hash(&mut self, hash: u64) {
        let h = mix64(hash);
        let idx = (h >> (64 - ULL_P)) as usize;
        let nlz = ((h << ULL_P).leading_zeros() as u8 + 1).min(ULL_MAX_NLZ);
        self.regs[idx] = Self::update_reg(self.regs[idx], nlz);
    }

    pub(crate) fn merge(&mut self, other: &Self) {
        for i in 0..ULL_M {
            self.regs[i] = Self::merge_reg(self.regs[i], other.regs[i]);
        }
    }

    #[must_use]
    pub(crate) fn non_zero_count(&self) -> u32 {
        self.regs.iter().filter(|&&r| r != 0).count() as u32
    }

    #[must_use]
    pub(crate) fn quick_ndv_estimate(&self) -> u32 {
        let nz = self.non_zero_count() as usize;
        if nz < ULL_M / 4 {
            return nz as u32;
        }
        let sum_k: u64 = self.regs.iter().map(|&r| u64::from(r >> 2)).sum();
        let avg_k = (sum_k / (ULL_M as u64)).min(30);
        u32::try_from((((ULL_M as u64) << (avg_k as u32)) / 2).max(nz as u64)).unwrap_or(u32::MAX)
    }

    pub(crate) fn encode_wire(&self) -> Result<Vec<u8>, StyError> {
        let mut out = Vec::new();
        try_reserve_bytes(&mut out, 8 + ULL_M)?;
        out.extend_from_slice(&[ULL_WIRE_MAGIC, ULL_WIRE_VER, ULL_P as u8, 0]);
        push_le!(out, self.non_zero_count());
        out.extend_from_slice(self.regs.as_slice());
        Ok(out)
    }
}

#[allow(dead_code)]
#[must_use]
pub(crate) fn parse_ull_wire_registers(blob: &[u8]) -> Option<&[u8]> {
    (blob.len() == 8 + ULL_M
        && blob[0] == ULL_WIRE_MAGIC
        && blob[1] == ULL_WIRE_VER
        && blob[2] == ULL_P as u8
        && blob[3] == 0)
        .then_some(&blob[8..])
}

// ============================================================================
// Sound Zone-Map + SBBF Predicate Pruning
// ============================================================================

#[must_use]
pub(crate) fn zone_map_may_match(
    entry: &StyZoneMapEntry,
    logical_type: &LogicalType,
    pool: &StringPool,
    pred: &ScanPredicate,
) -> bool {
    if entry.value_count == 0 {
        return false;
    }
    if entry.is_all_null() {
        return op_matches_all_null(&pred.op);
    }
    if matches!(pred.op, PredicateOp::IsNull) {
        return entry.null_count > 0;
    }
    if matches!(pred.op, PredicateOp::IsNotNull) {
        return entry.null_count < entry.value_count;
    }
    if entry.nan_count > 0 && op_may_match_nan(&pred.op) {
        return true;
    }
    let (Some(min), Some(max)) = entry.to_min_max_scalars(logical_type, pool) else {
        return true;
    };
    eval_stats_may_match(pred, &min, &max, entry.null_count, entry.value_count)
}

fn op_matches_all_null(op: &PredicateOp) -> bool {
    match op {
        PredicateOp::IsNull => true,
        PredicateOp::Or(bs) => bs.iter().any(op_matches_all_null),
        _ => false,
    }
}

fn op_may_match_nan(op: &PredicateOp) -> bool {
    match op {
        PredicateOp::Cmp(CmpOp::Ne, _) => true,
        PredicateOp::Or(bs) => bs.iter().any(op_may_match_nan),
        _ => false,
    }
}

#[must_use]
pub(crate) fn sbbf_may_match(
    filter: &StySbbfFilter,
    logical_type: &LogicalType,
    pred: &ScanPredicate,
) -> bool {
    sbbf_op_may_match(filter, logical_type, &pred.op)
}

fn sbbf_op_may_match(filter: &StySbbfFilter, logical_type: &LogicalType, op: &PredicateOp) -> bool {
    match op {
        PredicateOp::Cmp(CmpOp::Eq, lit) => {
            hash_scalar_xxh64(lit, logical_type).is_none_or(|h| filter.contains_hash(h))
        }
        PredicateOp::InList(lits) => lits.iter().any(|lit| {
            !lit.is_null_or_absent()
                && hash_scalar_xxh64(lit, logical_type).is_none_or(|h| filter.contains_hash(h))
        }),
        PredicateOp::Or(bs) => bs
            .iter()
            .any(|b| sbbf_op_may_match(filter, logical_type, b)),
        _ => true,
    }
}

/// Sound 4-state predicate-skipping gate for a shredded Parquet VARIANT v1 leaf path.
///
/// Returns `true` if the stripe/page may match `pred` (must read), and `false` ONLY when
/// `node.is_residual_all_null()`, all ancestor object nodes are purely shredded, and the typed
/// leaf stats prove zero rows can match.
#[must_use]
pub(crate) fn variant_shred_may_match(
    node: &StyVariantShredNode,
    shredded: &ShreddedVariant,
    field_path: &[&str],
    pred: &PredicateOp,
) -> bool {
    if !node.is_residual_all_null() {
        return true;
    }
    let Some((meta, stats)) = compute_shred_skip_stats(shredded, field_path) else {
        return true;
    };
    !can_skip_shredded_unit(&meta, &stats, shredded.root.row_count as u64, pred)
}
