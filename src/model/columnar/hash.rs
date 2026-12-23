//! Seeded 64-bit hashing and order-preserving radix-sortable scalar encodings.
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
pub const fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Seeded 64-bit hash of a signed 64-bit integer.
#[inline]
#[must_use]
pub const fn hash_i64(v: i64, seed: u64) -> u64 {
    wymix((v as u64) ^ WY_K0, seed ^ WY_K1)
}

/// Fast canonical 64-bit hash of an inline `StringView`'s two `u64` words (`len <= 12`).
#[inline(always)]
#[must_use]
pub const fn hash_inline_words(lo: u64, hi: u64, seed: u64) -> u64 {
    wymix(lo ^ WY_K0, hi ^ (seed ^ WY_K1))
}

/// Fast word-at-a-time seeded 64-bit hash for byte slices strictly longer than 12 bytes.
#[inline]
#[must_use]
pub fn hash_bytes_long(bytes: &[u8], seed: u64) -> u64 {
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
/// Produces identical hashes to [`hash_string_view`] for every byte length.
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

/// Seeded 64-bit hash of a [`super::StringView`], hashing inline views (`<= 12 B`) directly from
/// their two `u64` words with zero slice construction.
#[inline(always)]
#[must_use]
pub fn hash_string_view(
    sv: super::StringView,
    buffers: &[super::BufferBacking<'_>],
    seed: u64,
) -> u64 {
    if sv.is_inline() {
        let (lo, hi) = sv.words_u64();
        return hash_inline_words(lo, hi, seed);
    }
    hash_bytes_long(sv.as_bytes(buffers), seed)
}

/// Maps an `f64` into an order-preserving `u64` key for radix sort, total ordering, and hashing.
///
/// - Any `NaN` maps canonically to `0`.
/// - `-0.0` normalizes to `+0.0` (`0x8000_0000_0000_0000`).
/// - Ordering: `NaN < -inf < -1.0 < -0.0 == +0.0 < +1.0 < +inf`.
#[inline]
#[must_use]
pub const fn f64_to_sortable_u64(v: f64) -> u64 {
    let raw = v.to_bits();
    let abs = raw & 0x7fff_ffff_ffff_ffff;
    if abs > 0x7ff0_0000_0000_0000 {
        // Any NaN (quiet, signaling, positive, negative) -> canonical 0.
        return 0;
    }
    if abs == 0 {
        // Normalize -0.0 and +0.0 identically.
        return 1u64 << 63;
    }
    if (raw & (1u64 << 63)) != 0 {
        !raw
    } else {
        raw ^ (1u64 << 63)
    }
}

/// Inverse of [`f64_to_sortable_u64`].
///
/// Decodes `0` to `f64::NAN`, `0x8000_0000_0000_0000` to `+0.0`, and every other value bit-for-bit.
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

/// Seeded 64-bit hash of a signed 128-bit integer.
#[inline]
#[must_use]
pub const fn hash_i128(v: i128, seed: u64) -> u64 {
    let lo = hash_i64(v as i64, seed);
    let hi = hash_i64((v >> 64) as i64, seed ^ 0x517c_c1b7_2722_0a95);
    mix64(lo ^ hi.rotate_left(17))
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

/// Seeded 64-bit hash of a [`super::ScalarValue`].
#[inline]
#[must_use]
pub fn hash_scalar(val: &super::ScalarValue, seed: u64) -> u64 {
    match val {
        super::ScalarValue::Null => hash_null_key(seed),
        super::ScalarValue::Bool(b) => hash_i64(i64::from(*b), seed),
        super::ScalarValue::Int32(v) => hash_i64(i64::from(*v), seed),
        super::ScalarValue::Int64(v) => hash_i64(*v, seed),
        super::ScalarValue::Int128(v) => hash_i128(*v, seed),
        super::ScalarValue::Float64(v) => hash_f64(*v, seed),
        super::ScalarValue::Utf8(s) => hash_bytes(s.as_bytes(), seed),
        super::ScalarValue::Binary(b) => hash_bytes(b.as_slice(), seed),
    }
}

/// Seeded 64-bit hash of one row inside a [`super::ColumnVector`].
#[inline]
#[must_use]
pub fn hash_col_row(
    col: &super::ColumnVector,
    bufs: &[super::BufferBacking<'_>],
    row: usize,
    seed: u64,
) -> u64 {
    let is_null = col.validity.as_ref().is_some_and(|bm| !bm.is_valid(row))
        || matches!(
            col.data,
            super::ColumnData::Constant {
                value: super::ScalarValue::Null,
                ..
            }
        );
    if is_null {
        return hash_null_key(seed);
    }
    match &col.data {
        super::ColumnData::FlatI32(v) => hash_i64(i64::from(v[row]), seed),
        super::ColumnData::FlatI64(v) => hash_i64(v[row], seed),
        super::ColumnData::FlatI128(v) => hash_i128(v[row], seed),
        super::ColumnData::FlatF64(v) => hash_f64(v[row], seed),
        super::ColumnData::FlatBool(v) => hash_i64(i64::from(v[row] != 0), seed),
        super::ColumnData::StringView(v) => hash_string_view(v[row], bufs, seed),
        super::ColumnData::Dictionary { keys, values } => {
            hash_col_row(values, bufs, keys[row] as usize, seed)
        }
        super::ColumnData::Constant { value, .. } => hash_scalar(value, seed),
    }
}

/// Seeded 64-bit hash of an `f64` using canonical total-order normalization (`-0.0 == +0.0`,
/// all `NaN` bit patterns hash identically).
#[inline]
#[must_use]
pub const fn hash_f64(v: f64, seed: u64) -> u64 {
    hash_i64(f64_to_sortable_u64(v) as i64, seed)
}

#[cfg(test)]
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
            f64::from_bits(0x8000_0000_0000_0001), // -min subnormal
            0.0,
            f64::from_bits(0x0000_0000_0000_0001), // +min subnormal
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

        // Hash canonicalization for NaN and signed zero.
        let seed = 0x1234_5678_9abc_def0;
        assert_eq!(hash_f64(q_nan, seed), hash_f64(neg_nan, seed));
        assert_eq!(hash_f64(-0.0, seed), hash_f64(0.0, seed));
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
        assert_ne!(mix64(1), mix64(2));

        // Exercise all byte-length branches in hash_bytes (0..=64).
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
