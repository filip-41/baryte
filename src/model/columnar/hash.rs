//! Seeded 64-bit hashing, order-preserving radix-sortable scalar encodings, and exact Mersenne
//! `P = 2^61 - 1` cross-type numeric hashing.
//!
//! All functions are `no_std`, zero-`unsafe`, and deterministic for a given seed. Float encodings
//! follow `stury`'s canonical total order: canonical `NaN` maps to `0`, `-0.0` normalizes to `+0.0`,
//! and `NaN < -inf < -1.0 < -0.0 == +0.0 < +1.0 < +inf`.

const WY_K0: u64 = 0xa076_1d64_78bd_642f;
const WY_K1: u64 = 0xe703_7ed1_a0b4_28db;
const WY_K2: u64 = 0x8ebc_6af0_9c88_c6e3;

#[inline(always)]
const fn wymix(a: u64, b: u64) -> u64 {
    let wide = (a as u128).wrapping_mul(b as u128);
    (wide as u64) ^ ((wide >> 64) as u64)
}

#[inline(always)]
fn read_u64_le(bytes: &[u8]) -> u64 {
    u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ])
}

/// Full-avalanche 64-bit bijective bit mixer (SplitMix64 finalizer).
#[inline]
#[must_use]
#[allow(dead_code)]
pub(crate) const fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Fast canonical 64-bit hash of an inline `StringView`'s two `u64` words (`len <= 12`).
#[inline(always)]
#[must_use]
#[allow(dead_code)]
pub(crate) const fn hash_inline_words(lo: u64, hi: u64, seed: u64) -> u64 {
    wymix(lo ^ WY_K0, hi ^ (seed ^ WY_K1))
}

/// Fast word-at-a-time seeded 64-bit hash for byte slices strictly longer than 12 bytes.
#[inline]
#[must_use]
#[allow(dead_code)]
pub(crate) fn hash_bytes_long(bytes: &[u8], seed: u64) -> u64 {
    let len = bytes.len();
    if len <= 16 {
        let w0 = read_u64_le(&bytes[0..8]);
        let w1 = read_u64_le(&bytes[len - 8..]);
        return wymix(w0 ^ WY_K0, w1 ^ (seed ^ WY_K2 ^ (len as u64)));
    }
    let mut state = seed ^ wymix(seed ^ WY_K0, WY_K1);
    let (chunks, rem) = bytes.as_chunks::<16>();
    for chunk in chunks {
        let w0 = read_u64_le(&chunk[0..8]);
        let w1 = read_u64_le(&chunk[8..16]);
        state = wymix(w0 ^ WY_K1, w1 ^ state);
    }
    if rem.len() > 8 {
        let w0 = read_u64_le(&rem[0..8]);
        state = wymix(w0 ^ WY_K2, state ^ WY_K0);
    }
    let a = read_u64_le(&bytes[len - 16..len - 8]);
    let b = read_u64_le(&bytes[len - 8..]);
    wymix(WY_K1 ^ (len as u64), wymix(a ^ WY_K1, b ^ state))
}

/// Fast word-at-a-time seeded 64-bit byte-slice hash (`wyhash`-style multiply-xor, zero `unsafe`).
///
/// Produces identical hashes to `hash_string_view` for every byte length.
#[inline]
#[must_use]
pub fn hash_bytes(bytes: &[u8], seed: u64) -> u64 {
    let len = bytes.len();
    if len <= 12 {
        let mut tail = [0u8; 12];
        tail[..len].copy_from_slice(bytes);
        let p = u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]);
        let lo = (len as u64) | ((p as u64) << 32);
        let hi = u64::from_le_bytes([
            tail[4], tail[5], tail[6], tail[7], tail[8], tail[9], tail[10], tail[11],
        ]);
        return hash_inline_words(lo, hi, seed);
    }
    hash_bytes_long(bytes, seed)
}

/// Default deterministic 64-bit hash seed used when callers do not supply an explicit seed.
#[allow(dead_code)]
pub(crate) const DEFAULT_HASH_SEED: u64 = 0x517c_c1b7_2722_0a95;

/// Mersenne prime `P = 2^61 - 1` used for exact rational cross-type numeric hashing.
pub const MERSENNE_P: u64 = (1u64 << 61) - 1;

#[inline(always)]
const fn mul_mod_p(a: u64, b: u64) -> u64 {
    let prod = (a as u128) * (b as u128);
    let r = ((prod as u64) & MERSENNE_P) + ((prod >> 61) as u64);
    if r >= MERSENNE_P { r - MERSENNE_P } else { r }
}

const fn pow_mod_p(mut base: u64, mut exp: u32) -> u64 {
    let mut acc = 1u64;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = mul_mod_p(acc, base);
        }
        base = mul_mod_p(base, base);
        exp >>= 1;
    }
    acc
}

const fn build_pow_table(base: u64) -> [u64; 39] {
    let mut t = [0u64; 39];
    t[0] = 1;
    let mut i = 1;
    while i < 39 {
        t[i] = mul_mod_p(t[i - 1], base);
        i += 1;
    }
    t
}

const INV_10_POW: [u64; 39] = build_pow_table(MERSENNE_P - (MERSENNE_P - 1) / 10);
const POW_10_MOD_P: [u64; 39] = build_pow_table(10);

const _: () = {
    let mut i = 0;
    while i < 39 {
        assert!(mul_mod_p(POW_10_MOD_P[i], INV_10_POW[i]) == 1);
        i += 1;
    }
};

/// Exact canonical residue of a `u64` modulo `P = 2^61 - 1` (`0..P`).
#[inline(always)]
#[must_use]
#[allow(dead_code)]
pub(crate) const fn mersenne_residue_u64(v: u64) -> u64 {
    let r = (v & MERSENNE_P) + (v >> 61);
    if r >= MERSENNE_P { r - MERSENNE_P } else { r }
}

/// Exact canonical residue of an `i64` modulo `P = 2^61 - 1` (`0..P`).
#[inline(always)]
#[must_use]
pub const fn mersenne_residue_i64(v: i64) -> u64 {
    let r = mersenne_residue_u64(v.unsigned_abs());
    if v < 0 && r != 0 { MERSENNE_P - r } else { r }
}

/// Exact canonical residue of a finite `f64` modulo `P = 2^61 - 1` using branchless 61-bit cyclic
/// rotation (`2^61 == 1 (mod P)`). `-0.0` and `+0.0` both map to `0`.
///
/// Returns `None` for non-finite values (`NaN`, `±inf`).
#[inline(always)]
#[must_use]
pub const fn mersenne_residue_f64(v: f64) -> Option<u64> {
    let bits = v.to_bits();
    let abs = bits & 0x7fff_ffff_ffff_ffff;
    if abs >= 0x7ff0_0000_0000_0000 {
        return None;
    }
    if abs == 0 {
        return Some(0);
    }
    let sign = bits >> 63;
    let exp_raw = ((abs >> 52) & 0x7ff) as i32;
    let frac = abs & ((1u64 << 52) - 1);
    let is_sub = (exp_raw == 0) as i32;
    let mant = if exp_raw == 0 {
        frac
    } else {
        (1u64 << 52) | frac
    };
    let exp2 = (exp_raw + is_sub) - 1075;
    let shift = ((exp2 + 1220) as u32) % 61;
    let shifted = (mant as u128) << shift;
    let rot = ((shifted as u64) & MERSENNE_P) | ((shifted >> 61) as u64);
    let res = if sign != 0 { MERSENNE_P - rot } else { rot };
    Some(res)
}

/// Exact canonical residue of a `Decimal128(unscaled, scale)` (`value = unscaled * 10^(-scale)`)
/// modulo `P = 2^61 - 1`, safe for every `(i128, i8)` including `i128::MIN` and `i8::MIN`.
#[inline(always)]
#[must_use]
pub const fn mersenne_residue_decimal128(unscaled: i128, scale: i8) -> u64 {
    if unscaled == 0 {
        return 0;
    }
    let neg = unscaled < 0;
    let mag = unscaled.unsigned_abs();
    let l0 = (mag as u64) & MERSENNE_P;
    let l1 = ((mag >> 61) as u64) & MERSENNE_P;
    let l2 = (mag >> 122) as u64;
    let r = mersenne_residue_u64(l0 + l1 + l2);
    let (tbl, base) = if scale >= 0 {
        (&INV_10_POW, INV_10_POW[1])
    } else {
        (&POW_10_MOD_P, 10)
    };
    let s = (scale as i32).unsigned_abs();
    let factor = if s <= 38 {
        tbl[s as usize]
    } else {
        pow_mod_p(base, s)
    };
    let scaled = mul_mod_p(r, factor);
    if neg && scaled != 0 {
        MERSENNE_P - scaled
    } else {
        scaled
    }
}

macro_rules! impl_cmp_int_f64 {
    ($(#[$doc:meta])* $name:ident, $ty:ty, $min:expr, $max_excl:expr) => {
        $(#[$doc])*
        #[inline]
        #[must_use]
        pub fn $name(n: $ty, f: f64) -> Option<core::cmp::Ordering> {
            use core::cmp::Ordering;
            if f.is_nan() {
                return None;
            }
            if f < $min {
                return Some(Ordering::Greater);
            }
            if f >= $max_excl {
                return Some(Ordering::Less);
            }
            let trunc = f as $ty;
            Some(match n.cmp(&trunc) {
                Ordering::Equal => {
                    let frac = f - (trunc as f64);
                    if frac > 0.0 {
                        Ordering::Less
                    } else if frac < 0.0 {
                        Ordering::Greater
                    } else {
                        Ordering::Equal
                    }
                }
                ord => ord,
            })
        }
    };
}

impl_cmp_int_f64!(
    /// Exact cross-type numeric comparison (`u64` vs `f64`) without precision loss above `2^53`.
    cmp_u64_f64,
    u64,
    0.0,
    18_446_744_073_709_551_616.0
);
impl_cmp_int_f64!(
    /// Exact cross-type numeric comparison (`i64` vs `f64`) without precision loss above `2^53`.
    cmp_i64_f64,
    i64,
    -9_223_372_036_854_775_808.0,
    9_223_372_036_854_775_808.0
);

#[cfg(feature = "__columnar")]
mod columnar {
    use super::{
        WY_K0, hash_bytes, hash_bytes_long, hash_inline_words, mersenne_residue_decimal128,
        mersenne_residue_f64, mersenne_residue_i64, mersenne_residue_u64, mix64, wymix,
    };
    use crate::model::columnar::{
        BufferBacking, ColumnData, ColumnVector, LogicalType, ScalarValue, StringView, VariantRef,
        decode_variant_framed, timestamp_to_nanos, variant::MAX_VARIANT_DEPTH,
    };

    const HASH_TAG_BOOL: u64 = 0x2222_3333_4444_5555;
    const HASH_TAG_NUM: u64 = 0x3333_4444_5555_6666;
    const HASH_TAG_NAN: u64 = 0x4444_5555_6666_7777;
    const HASH_TAG_POS_INF: u64 = 0x5555_6666_7777_8888;
    const HASH_TAG_NEG_INF: u64 = 0x6666_7777_8888_9999;
    const HASH_TAG_ARRAY: u64 = 0x7777_8888_9999_aaaa;
    const HASH_TAG_OBJECT: u64 = 0x8888_9999_aaaa_bbbb;

    #[inline(always)]
    pub(crate) const fn hash_array_init(len: usize, seed: u64) -> u64 {
        mix64(seed ^ HASH_TAG_ARRAY ^ (len as u64))
    }

    #[inline(always)]
    pub(crate) const fn hash_array_step(acc: u64, idx: usize, elem_hash: u64) -> u64 {
        mix64(acc.wrapping_add(elem_hash ^ ((idx as u64).wrapping_mul(0x9e37_79b9))))
    }

    #[inline(always)]
    pub(crate) const fn hash_object_init(len: usize, seed: u64) -> u64 {
        mix64(seed ^ HASH_TAG_OBJECT ^ (len as u64))
    }

    #[inline(always)]
    pub(crate) fn hash_object_step(acc: u64, key: &[u8], val_hash: u64, seed: u64) -> u64 {
        acc.wrapping_add(mix64(hash_bytes(key, seed) ^ mix64(val_hash)))
    }

    /// Exact canonical hash of a `u64` in the unified cross-type numeric hash space.
    #[inline(always)]
    #[must_use]
    pub const fn hash_numeric_u64(v: u64, seed: u64) -> u64 {
        wymix(mersenne_residue_u64(v) ^ WY_K0, seed ^ HASH_TAG_NUM)
    }

    /// Exact canonical hash of an `i64` in the unified cross-type numeric hash space.
    #[inline(always)]
    #[must_use]
    pub const fn hash_numeric_i64(v: i64, seed: u64) -> u64 {
        wymix(mersenne_residue_i64(v) ^ WY_K0, seed ^ HASH_TAG_NUM)
    }

    /// Exact canonical hash of an `f64` in the unified cross-type numeric hash space.
    #[inline(always)]
    #[must_use]
    pub const fn hash_numeric_f64(v: f64, seed: u64) -> u64 {
        match mersenne_residue_f64(v) {
            Some(r) => wymix(r ^ WY_K0, seed ^ HASH_TAG_NUM),
            None => {
                if v.is_nan() {
                    mix64(seed ^ HASH_TAG_NAN)
                } else if v.is_sign_negative() {
                    mix64(seed ^ HASH_TAG_NEG_INF)
                } else {
                    mix64(seed ^ HASH_TAG_POS_INF)
                }
            }
        }
    }

    /// Exact canonical hash of a `Decimal128` in the unified cross-type numeric hash space.
    #[inline(always)]
    #[must_use]
    pub const fn hash_numeric_decimal128(unscaled: i128, scale: i8, seed: u64) -> u64 {
        wymix(
            mersenne_residue_decimal128(unscaled, scale) ^ WY_K0,
            seed ^ HASH_TAG_NUM,
        )
    }

    /// Seeded 64-bit hash of a signed 64-bit integer in the unified cross-type numeric hash space.
    #[inline(always)]
    #[must_use]
    pub const fn hash_i64(v: i64, seed: u64) -> u64 {
        hash_numeric_i64(v, seed)
    }

    /// Seeded 64-bit hash of a [`StringView`], hashing inline views (`<= 12 B`) directly from
    /// their two `u64` words with zero slice construction.
    #[inline(always)]
    #[must_use]
    pub fn hash_string_view(sv: StringView, buffers: &[BufferBacking<'_>], seed: u64) -> u64 {
        if sv.is_inline() {
            let (lo, hi) = sv.words_u64();
            return hash_inline_words(lo, hi, seed);
        }
        hash_bytes_long(sv.as_bytes(buffers), seed)
    }

    /// Maps an `f64` into an order-preserving `u64` key for radix sort, total ordering, and hashing.
    #[inline]
    #[must_use]
    pub const fn f64_to_sortable_u64(v: f64) -> u64 {
        let raw = v.to_bits();
        let abs = raw & 0x7fff_ffff_ffff_ffff;
        if abs > 0x7ff0_0000_0000_0000 {
            return 0;
        }
        if abs == 0 {
            return 1u64 << 63;
        }
        if (raw & (1u64 << 63)) != 0 {
            !raw
        } else {
            raw ^ (1u64 << 63)
        }
    }

    /// Inverse of [`f64_to_sortable_u64`].
    #[inline]
    #[must_use]
    pub const fn sortable_u64_to_f64(u: u64) -> f64 {
        if u == 0 {
            return f64::NAN;
        }
        if (u & (1u64 << 63)) != 0 {
            f64::from_bits(u ^ (1u64 << 63))
        } else {
            f64::from_bits(!u)
        }
    }

    /// Maps a signed `i64` to an unsigned order-preserving `u64` key.
    #[inline]
    #[must_use]
    pub const fn i64_to_sortable_u64(v: i64) -> u64 {
        (v as u64) ^ (1u64 << 63)
    }

    /// Maps a signed `i32` to an unsigned order-preserving `u32` key.
    #[inline]
    #[must_use]
    pub const fn i32_to_sortable_u32(v: i32) -> u32 {
        (v as u32) ^ (1u32 << 31)
    }

    /// Seeded 64-bit hash of a boolean value in the unified hash space.
    #[inline(always)]
    #[must_use]
    pub(crate) const fn hash_bool(b: bool, seed: u64) -> u64 {
        mix64(b as u64 ^ seed ^ HASH_TAG_BOOL)
    }

    /// Seeded 64-bit hash of a `NULL` key value.
    #[inline]
    #[must_use]
    pub const fn hash_null_key(seed: u64) -> u64 {
        mix64(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    /// Maps an `f64` to an order-preserving `u64` key for `MIN`/`MAX` aggregation matching DuckDB
    /// (`-inf < finite < +inf < NaN`, with `-0.0 == +0.0`).
    #[inline(always)]
    #[must_use]
    pub const fn f64_to_minmax_u64(v: f64) -> u64 {
        if v.is_nan() {
            u64::MAX
        } else {
            f64_to_sortable_u64(v)
        }
    }

    /// Seeded 64-bit hash of a [`crate::model::value_view::ValueView`] in the unified
    /// Mersenne `P = 2^61 - 1` cross-type hash space.
    #[inline]
    #[must_use]
    #[allow(dead_code)]
    pub(crate) fn hash_value_view(val: crate::model::value_view::ValueView<'_>, seed: u64) -> u64 {
        hash_value_view_depth(val, seed, 0)
    }

    fn hash_value_view_depth(
        val: crate::model::value_view::ValueView<'_>,
        seed: u64,
        depth: usize,
    ) -> u64 {
        use crate::model::value_view::ValueView;
        if depth >= MAX_VARIANT_DEPTH {
            return hash_null_key(seed);
        }
        match val {
            ValueView::Null | ValueView::Absent => hash_null_key(seed),
            ValueView::Bool(b) => hash_bool(b, seed),
            ValueView::Int32(v) | ValueView::Date32(v) => hash_numeric_i64(i64::from(v), seed),
            ValueView::Int64(v) => hash_numeric_i64(v, seed),
            ValueView::UInt64(v) => hash_numeric_u64(v, seed),
            ValueView::Timestamp64 { ticks, unit, .. } => {
                hash_numeric_decimal128(timestamp_to_nanos(ticks, unit), 0, seed)
            }
            ValueView::Int128(v) => hash_numeric_decimal128(v.get(), 0, seed),
            ValueView::Decimal128 { value, scale, .. } => {
                hash_numeric_decimal128(value.get(), scale, seed)
            }
            ValueView::BigInt { neg, limbs } => {
                let mut acc = 0u64;
                let mut pow2_64 = 1u64;
                for &w in limbs {
                    let r = mersenne_residue_u64(w);
                    let term = super::mul_mod_p(r, pow2_64);
                    acc += term;
                    if acc >= super::MERSENNE_P {
                        acc -= super::MERSENNE_P;
                    }
                    pow2_64 = super::mul_mod_p(pow2_64, 8);
                }
                let res = if neg && acc != 0 {
                    super::MERSENNE_P - acc
                } else {
                    acc
                };
                wymix(res ^ WY_K0, seed ^ HASH_TAG_NUM)
            }
            ValueView::Float64(v) => hash_numeric_f64(v, seed),
            ValueView::Utf8(s) | ValueView::Binary(s) => hash_bytes(s, seed),
            ValueView::Variant(b) => decode_variant_framed(b)
                .and_then(|(meta, raw)| VariantRef::decode(meta, raw))
                .map_or_else(|| hash_bytes(b, seed), |v| v.hash(seed)),
            ValueView::List(items) => {
                let mut acc = hash_array_init(items.len(), seed);
                for (i, it) in items.iter().enumerate() {
                    acc = hash_array_step(
                        acc,
                        i,
                        hash_value_view_depth(it.as_view(), seed, depth + 1),
                    );
                }
                acc
            }
            ValueView::Struct(fields) => {
                let mut acc = hash_object_init(fields.len(), seed);
                for (name, val) in fields {
                    acc = hash_object_step(
                        acc,
                        name.as_bytes(),
                        hash_value_view_depth(val.as_view(), seed, depth + 1),
                        seed,
                    );
                }
                acc
            }
        }
    }

    /// Seeded 64-bit hash of a [`ScalarValue`] in the unified cross-type hash space.
    #[inline]
    #[must_use]
    pub fn hash_scalar(val: &ScalarValue, seed: u64) -> u64 {
        hash_value_view_depth(val.as_view(), seed, 0)
    }

    /// Seeded 64-bit hash of one row inside a [`ColumnVector`] in the unified cross-type hash
    /// space (guaranteeing identical hashes for equal values across `Flat*`, `Constant`, `Dictionary`,
    /// `Variant`, `Struct`, and `List`).
    #[inline]
    #[must_use]
    pub fn hash_col_row(col: &ColumnVector<'_>, row: usize, seed: u64) -> u64 {
        hash_col_row_depth(col, row, seed, 0)
    }

    fn hash_col_row_depth(col: &ColumnVector<'_>, row: usize, seed: u64, depth: usize) -> u64 {
        if !col.is_valid(row) || depth >= MAX_VARIANT_DEPTH {
            return hash_null_key(seed);
        }
        let scale = match col.logical_type {
            LogicalType::Decimal { scale, .. } => Some(scale),
            _ => None,
        };
        let hi = |v: i64| {
            scale.map_or_else(
                || hash_numeric_i64(v, seed),
                |s| hash_numeric_decimal128(i128::from(v), s, seed),
            )
        };
        match &col.data {
            ColumnData::FlatI32(v) => hi(i64::from(v[row])),
            ColumnData::FlatI64(v) => match col.logical_type {
                LogicalType::Timestamp64 { unit, .. } => {
                    hash_numeric_decimal128(timestamp_to_nanos(v[row], unit), 0, seed)
                }
                _ => hi(v[row]),
            },
            ColumnData::FlatU64(v) => hash_numeric_u64(v[row], seed),
            ColumnData::FlatI128(v) => hash_numeric_decimal128(v[row], scale.unwrap_or(0), seed),
            ColumnData::FlatF64(v) => hash_numeric_f64(v[row], seed),
            ColumnData::FlatBool(v) => hash_bool(v[row] != 0, seed),
            ColumnData::StringView { views, buffers } => {
                hash_string_view(views[row], buffers.as_slice(), seed)
            }
            ColumnData::Dictionary { keys, values } => {
                hash_col_row_depth(values, keys.get(row), seed, depth)
            }
            ColumnData::Variant(d) => d.hash_valid_row(row, seed),
            ColumnData::Constant { value, .. } => {
                hash_value_view_depth(value.as_view(), seed, depth)
            }
            ColumnData::List { offsets, values } => {
                let (s, e) = (offsets[row] as usize, offsets[row + 1] as usize);
                let mut acc = hash_array_init(e - s, seed);
                for (i, elem_idx) in (s..e).enumerate() {
                    acc = hash_array_step(
                        acc,
                        i,
                        hash_col_row_depth(values, elem_idx, seed, depth + 1),
                    );
                }
                acc
            }
            ColumnData::Struct { fields, .. } => {
                let mut acc = hash_object_init(fields.len(), seed);
                for (name, fcol) in fields {
                    acc = hash_object_step(
                        acc,
                        name.as_bytes(),
                        hash_col_row_depth(fcol, row, seed, depth + 1),
                        seed,
                    );
                }
                acc
            }
        }
    }
}

#[cfg(feature = "__columnar")]
pub use columnar::*;
#[cfg(feature = "__columnar")]
pub(crate) use columnar::{
    hash_array_init, hash_array_step, hash_bool, hash_object_init, hash_object_step,
};

#[cfg(all(test, feature = "__columnar"))]
mod tests {
    use super::*;

    #[test]
    fn f64_sortable_total_order_and_round_trip() {
        let neg_nan = f64::from_bits(0xffff_ffff_ffff_ffff);
        let q_nan = f64::NAN;
        let ordered = [
            f64::NEG_INFINITY,
            -f64::MAX,
            -100.5,
            -1.0,
            -f64::MIN_POSITIVE,
            f64::from_bits(0x8000_0000_0000_0001),
            0.0,
            f64::from_bits(0x0000_0000_0000_0001),
            f64::MIN_POSITIVE,
            1.0,
            100.5,
            f64::MAX,
            f64::INFINITY,
        ];

        assert_eq!(f64_to_sortable_u64(q_nan), 0);
        assert_eq!(f64_to_sortable_u64(neg_nan), 0);
        assert!(sortable_u64_to_f64(0).is_nan());
        assert_eq!(f64_to_sortable_u64(-0.0), f64_to_sortable_u64(0.0));
        assert_eq!(
            sortable_u64_to_f64(f64_to_sortable_u64(-0.0)).to_bits(),
            0.0f64.to_bits()
        );

        let mut prev = f64_to_sortable_u64(q_nan);
        for &v in &ordered {
            let k = f64_to_sortable_u64(v);
            assert!(k > prev, "order broken at {v}: {k:#x} <= {prev:#x}");
            assert_eq!(sortable_u64_to_f64(k).to_bits(), v.to_bits());
            prev = k;
        }

        let seed = 0x1234_5678_9abc_def0;
        assert_eq!(
            hash_numeric_f64(q_nan, seed),
            hash_numeric_f64(neg_nan, seed)
        );
        assert_eq!(hash_numeric_f64(-0.0, seed), hash_numeric_f64(0.0, seed));
    }

    #[test]
    fn int_sortable_and_byte_hashing() {
        let i64s = [i64::MIN, -100, -1, 0, 1, 100, i64::MAX];
        for w in i64s.windows(2) {
            assert!(i64_to_sortable_u64(w[0]) < i64_to_sortable_u64(w[1]));
        }

        let i32s = [i32::MIN, -5, -1, 0, 1, 5, i32::MAX];
        for w in i32s.windows(2) {
            assert!(i32_to_sortable_u32(w[0]) < i32_to_sortable_u32(w[1]));
        }

        let seed = 0xfeed_face_cafe_babe;
        let buf: alloc::vec::Vec<u8> = (0u8..64).collect();
        let mut prev = hash_bytes(&buf[..0], seed);
        for len in 1..=64 {
            let h = hash_bytes(&buf[..len], seed);
            assert_eq!(h, hash_bytes(&buf[..len], seed));
            assert_ne!(h, prev);
            prev = h;
        }
    }
}
