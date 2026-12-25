//! RFC 8949 CBOR streaming reader (`TreeTape` + `TreeFacts`), multi-document stream parser,
//! exact IEEE-754 `f16` codec, and deterministic/non-deterministic `CborWriter`
//! (`#![forbid(unsafe_code)]`, `no_std + alloc`).

#![forbid(unsafe_code)]

mod decode;
mod write;

use alloc::vec::Vec;
use core::fmt;

use crate::host::IoError;
use crate::model::facts::TreeFacts;
use crate::model::{ParseError, SourceError, SourceErrorKind, TreeTape};

pub use decode::{
    parse, parse_stream, parse_stream_with_options, parse_with_options, validate,
    validate_with_options,
};
#[cfg(feature = "__columnar")]
pub use write::scalar_to_bytes;
pub use write::{CborWriteOptions, CborWriter, to_bytes, to_bytes_with_options};

/// Default maximum container nesting depth for CBOR decoding.
pub const DEFAULT_MAX_DEPTH: usize = 256;
/// Default maximum consecutive CBOR tags wrapping a single item.
pub const DEFAULT_MAX_TAG_CHAIN: usize = 16;
/// Default maximum consecutive empty chunks in an indefinite-length byte or text string.
pub const DEFAULT_MAX_EMPTY_CHUNKS: usize = 1_024;
/// Default maximum decoded byte allocation limit (`256 MiB`).
pub const DEFAULT_MAX_BYTES: usize = 256 * 1024 * 1024;

/// Configuration limits for RFC 8949 CBOR decoding and validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CborOptions {
    /// Maximum nested array/map depth (default `256`).
    pub max_depth: usize,
    /// Maximum consecutive Major Type 6 tags wrapping a single item (default `16`).
    pub max_tag_chain: usize,
    /// Maximum consecutive zero-length chunks inside `0x5F`/`0x7F` indefinite strings (default `1024`).
    pub max_empty_chunks: usize,
    /// Maximum decoded payload byte cap guarding against allocation bombs (default `256 MiB`).
    pub max_bytes: usize,
    /// Enforce strict RFC 3629 UTF-8 on every Major Type 3 text string and chunk (default `true`).
    pub strict_utf8: bool,
    /// Validate well-known semantic tag payloads (tags `0`, `1`, `2`, `3`, `4`, `24`; default `true`).
    pub validate_tags: bool,
}

impl Default for CborOptions {
    #[inline]
    fn default() -> Self {
        Self {
            max_depth: DEFAULT_MAX_DEPTH,
            max_tag_chain: DEFAULT_MAX_TAG_CHAIN,
            max_empty_chunks: DEFAULT_MAX_EMPTY_CHUNKS,
            max_bytes: DEFAULT_MAX_BYTES,
            strict_utf8: true,
            validate_tags: true,
        }
    }
}

/// Parsed CBOR document pairing a preorder [`TreeTape`] with its semantic [`TreeFacts`].
#[derive(Debug, Clone)]
pub struct CborDocument<'src> {
    /// Flat 16-byte preorder node tape borrowing `src` where possible.
    pub tape: TreeTape<'src>,
    /// Semantic side-table recording `CborTag`, `RawBigInt`, and `RawDecimal` facts.
    pub facts: TreeFacts,
}

/// Error returned while validating, decoding, or encoding CBOR data.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum CborError {
    /// Input contained no CBOR data items.
    Empty,
    /// Unexpected bytes remained after the root CBOR item.
    TrailingBytes(u64),
    /// Reached end of input before a header, payload, or container completed.
    UnexpectedEof(u64),
    /// Reserved additional-info (`28..=30`), illegal indefinite header, or invalid simple value.
    InvalidHeader(u64),
    /// Encountered `0xFF` break outside a valid indefinite container boundary.
    UnexpectedBreak(u64),
    /// Indefinite byte/text string contained a nested indefinite chunk or wrong major type.
    InvalidIndefiniteChunk(u64),
    /// Invalid UTF-8 inside a Major Type 3 text string or chunk.
    InvalidUtf8(u64),
    /// Semantic tag content violated RFC 8949 tag requirements (e.g. Tag 0/1/2/3/4/24).
    InvalidTagContent(u64, &'static str),
    /// Container nesting depth exceeded `max_depth`.
    DepthExceeded(u64),
    /// Consecutive tags on a single node exceeded `max_tag_chain`.
    TagChainExceeded(u64),
    /// Consecutive empty indefinite chunks exceeded `max_empty_chunks`.
    ExcessiveEmptyChunks(u64),
    /// Declared length exceeded remaining input or `max_bytes`, or allocation failed.
    LimitExceeded(u64),
    /// Duplicate encoded key encountered during RFC 8949 §4.2.1 deterministic map encoding.
    DuplicateCanonicalKey,
    /// Underlying tape builder error.
    Parse(ParseError),
    /// Underlying host I/O failure.
    Io(IoError),
}

impl fmt::Display for CborError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("empty CBOR input"),
            Self::TrailingBytes(o) => write!(f, "trailing CBOR bytes at offset {o}"),
            Self::UnexpectedEof(o) => write!(f, "unexpected end of CBOR input at offset {o}"),
            Self::InvalidHeader(o) => write!(f, "invalid CBOR initial byte/header at offset {o}"),
            Self::UnexpectedBreak(o) => write!(f, "unexpected CBOR break (0xFF) at offset {o}"),
            Self::InvalidIndefiniteChunk(o) => {
                write!(f, "invalid CBOR indefinite string chunk at offset {o}")
            }
            Self::InvalidUtf8(o) => write!(f, "invalid UTF-8 in CBOR text string at offset {o}"),
            Self::InvalidTagContent(o, msg) => {
                write!(f, "invalid CBOR tag content ({msg}) at offset {o}")
            }
            Self::DepthExceeded(o) => write!(f, "CBOR nesting depth exceeded at offset {o}"),
            Self::TagChainExceeded(o) => write!(f, "CBOR tag chain limit exceeded at offset {o}"),
            Self::ExcessiveEmptyChunks(o) => {
                write!(f, "excessive empty CBOR indefinite chunks at offset {o}")
            }
            Self::LimitExceeded(o) => write!(f, "CBOR size/memory limit exceeded at offset {o}"),
            Self::DuplicateCanonicalKey => {
                f.write_str("duplicate canonical CBOR map key in deterministic mode")
            }
            Self::Parse(e) => write!(f, "CBOR tape build error: {e}"),
            Self::Io(e) => write!(f, "CBOR I/O error: {e}"),
        }
    }
}

impl core::error::Error for CborError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Parse(e) => Some(e),
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<ParseError> for CborError {
    #[inline]
    fn from(e: ParseError) -> Self {
        Self::Parse(e)
    }
}

impl From<IoError> for CborError {
    #[inline]
    fn from(e: IoError) -> Self {
        Self::Io(e)
    }
}

impl From<CborError> for SourceError {
    fn from(err: CborError) -> Self {
        let kind = match &err {
            CborError::Io(e) => SourceErrorKind::Io(*e),
            CborError::LimitExceeded(_) => SourceErrorKind::OutOfMemory,
            _ => SourceErrorKind::Corrupt,
        };
        Self::new("cbor", kind, alloc::format!("{err}"))
    }
}

/// Exact IEEE-754 `binary16` (`u16` bits) to `binary64` (`u64` bits) conversion.
///
/// Preserves `+0.0`, `-0.0`, all subnormals, `+/-Infinity`, and NaN sign/payload bits across all
/// `65,536` `u16` bit patterns without relying on unstable `f16`.
#[inline]
#[must_use]
pub const fn f16_to_f64_bits(h: u16) -> u64 {
    let sign = ((h & 0x8000) as u64) << 48;
    let exp = ((h >> 10) & 0x1F) as u64;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return sign;
        }
        let s = mant.leading_zeros() - 21;
        let mant_norm = ((mant << s) & 0x03FF) as u64;
        let exp64 = (1023 - 15 + 1) - (s as u64);
        sign | (exp64 << 52) | (mant_norm << 42)
    } else if exp == 31 {
        if mant == 0 {
            sign | 0x7FF0_0000_0000_0000
        } else {
            sign | 0x7FF0_0000_0000_0000 | ((mant as u64) << 42)
        }
    } else {
        sign | ((exp + (1023 - 15)) << 52) | ((mant as u64) << 42)
    }
}

/// Exact IEEE-754 `binary16` (`u16` bits) to `binary32` (`u32` bits) conversion.
#[inline]
#[must_use]
pub const fn f16_to_f32_bits(h: u16) -> u32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return sign;
        }
        let s = mant.leading_zeros() - 21;
        let mant_norm = (mant << s) & 0x03FF;
        let exp32 = 113 - s;
        sign | (exp32 << 23) | (mant_norm << 13)
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    }
}

/// Direct IEEE-754 `binary64` (`u64` bits) to `binary16` (`u16` bits) conversion with exact
/// Round-to-Nearest-Even (RNE) and zero intermediate `f32` double-rounding.
///
/// Maps all NaN inputs to canonical RFC 8949 §4.2.1 quiet NaN (`0x7E00`).
#[inline]
#[must_use]
pub const fn f64_to_f16_rne(d_bits: u64) -> u16 {
    let sign = ((d_bits >> 63) as u16) << 15;
    let exp = ((d_bits >> 52) & 0x7FF) as i32;
    let mant = d_bits & 0x000F_FFFF_FFFF_FFFF;
    if exp == 0x7FF {
        return if mant == 0 { sign | 0x7C00 } else { 0x7E00 };
    }
    let unbiased = exp - 1023;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if exp == 0 || unbiased < -25 {
        return sign;
    }
    let sig = (1u64 << 52) | mant;
    if unbiased < -14 {
        let shift = (28 - unbiased) as u32;
        let mut half_mant = (sig >> shift) as u16;
        let rem = sig & ((1u64 << shift) - 1);
        let halfway = 1u64 << (shift - 1);
        if rem > halfway || (rem == halfway && (half_mant & 1) != 0) {
            half_mant += 1;
        }
        sign | half_mant
    } else {
        let mut half_exp = (unbiased + 15) as u16;
        let mut half_mant = (mant >> 42) as u16;
        let rem = mant & ((1u64 << 42) - 1);
        let halfway = 1u64 << 41;
        if rem > halfway || (rem == halfway && (half_mant & 1) != 0) {
            half_mant += 1;
            if half_mant == 0x0400 {
                half_mant = 0;
                half_exp += 1;
                if half_exp >= 31 {
                    return sign | 0x7C00;
                }
            }
        }
        sign | (half_exp << 10) | half_mant
    }
}

/// Appends `val` in its shortest bit-preserving RFC 8949 §4.2.1 deterministic CBOR float encoding
/// (`0xF9` half, `0xFA` single, or `0xFB` double).
#[inline]
pub fn encode_cbor_float_deterministic(val: f64, out: &mut Vec<u8>) {
    if val.is_nan() {
        out.extend_from_slice(&[0xF9, 0x7E, 0x00]);
        return;
    }
    let d_bits = val.to_bits();
    let h = f64_to_f16_rne(d_bits);
    if f16_to_f64_bits(h) == d_bits {
        let hb = h.to_be_bytes();
        out.extend_from_slice(&[0xF9, hb[0], hb[1]]);
        return;
    }
    let f = val as f32;
    if (f as f64).to_bits() == d_bits {
        let fb = f.to_bits().to_be_bytes();
        out.extend_from_slice(&[0xFA, fb[0], fb[1], fb[2], fb[3]]);
        return;
    }
    out.push(0xFB);
    out.extend_from_slice(&d_bits.to_be_bytes());
}

/// Proleptic Gregorian civil date `(year, month 1..=12, day 1..=31)` to days since `1970-01-01`.
#[inline]
#[must_use]
pub const fn days_from_civil(mut y: i64, m: u32, d: u32) -> i64 {
    if m <= 2 {
        y -= 1;
    }
    let era = y.div_euclid(400);
    let yoe = (y - era * 400) as u64;
    let mp = (if m > 2 { m - 3 } else { m + 9 }) as u64;
    let doy = (153 * mp + 2) / 5 + (d as u64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

#[inline]
const fn is_leap_year(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

#[inline]
const fn days_in_month(y: i64, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(y) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

#[inline]
fn parse_digits(b: &[u8]) -> Option<u32> {
    let mut acc = 0u32;
    for &c in b {
        if !c.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add(u32::from(c - b'0'))?;
    }
    Some(acc)
}

/// Parses a strict RFC 3339 date-time string into `(ticks: i64, unit_code: u32, tz_id: u16)` for
/// [`crate::model::NodeKind::Timestamp64`] (`unit_code`: `3` = nanosecond, `2` = microsecond fallback).
pub(crate) fn parse_rfc3339_timestamp64(bytes: &[u8]) -> Option<(i64, u32, u16)> {
    if bytes.len() < 20 {
        return None;
    }
    let year = i64::from(parse_digits(&bytes[0..4])?);
    if bytes[4] != b'-' {
        return None;
    }
    let month = parse_digits(&bytes[5..7])?;
    if !(1..=12).contains(&month) || bytes[7] != b'-' {
        return None;
    }
    let day = parse_digits(&bytes[8..10])?;
    if day < 1 || day > days_in_month(year, month) {
        return None;
    }
    if !matches!(bytes[10], b'T' | b't' | b' ') {
        return None;
    }
    let hour = parse_digits(&bytes[11..13])?;
    if hour > 23 || bytes[13] != b':' {
        return None;
    }
    let minute = parse_digits(&bytes[14..16])?;
    if minute > 59 || bytes[16] != b':' {
        return None;
    }
    let second = parse_digits(&bytes[17..19])?;
    if second > 60 {
        return None;
    }
    let mut pos = 19usize;
    let mut nanos = 0u32;
    if bytes.get(pos) == Some(&b'.') {
        pos += 1;
        let start = pos;
        let mut scale = 100_000_000u32;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            if scale > 0 {
                nanos += u32::from(bytes[pos] - b'0') * scale;
                scale /= 10;
            }
            pos += 1;
        }
        if pos == start {
            return None;
        }
    }
    let tz_offset_secs: i64 = match *bytes.get(pos)? {
        b'Z' | b'z' => {
            pos += 1;
            0
        }
        sign @ (b'+' | b'-') => {
            if pos + 6 != bytes.len() || bytes[pos + 3] != b':' {
                return None;
            }
            let tzh = parse_digits(&bytes[pos + 1..pos + 3])?;
            let tzm = parse_digits(&bytes[pos + 4..pos + 6])?;
            if tzh > 23 || tzm > 59 {
                return None;
            }
            pos += 6;
            let off = i64::from(tzh) * 3600 + i64::from(tzm) * 60;
            if sign == b'-' { -off } else { off }
        }
        _ => return None,
    };
    if pos != bytes.len() {
        return None;
    }
    let days = days_from_civil(year, month, day);
    let (adj_sec, adj_nanos) = if second == 60 {
        (59i64, 999_999_999u32)
    } else {
        (i64::from(second), nanos)
    };
    let epoch_secs = i128::from(days) * 86_400
        + i128::from(hour) * 3600
        + i128::from(minute) * 60
        + i128::from(adj_sec)
        - i128::from(tz_offset_secs);
    let total_ns = epoch_secs * 1_000_000_000 + i128::from(adj_nanos);
    if let Ok(ns) = i64::try_from(total_ns) {
        Some((ns, 3, 1))
    } else {
        let total_us = epoch_secs * 1_000_000 + i128::from(adj_nanos / 1_000);
        i64::try_from(total_us).ok().map(|us| (us, 2, 1))
    }
}

/// Converts `(epoch_secs, nanos)` into `(ticks: i64, unit_code: u32, tz_id: u16)` for `Timestamp64`.
#[inline]
pub(crate) fn epoch_to_timestamp64(sec: i128, nsec: u32) -> Option<(i64, u32, u16)> {
    let total_ns = sec
        .checked_mul(1_000_000_000)?
        .checked_add(i128::from(nsec))?;
    if let Ok(ns) = i64::try_from(total_ns) {
        return Some((ns, 3, 1));
    }
    let total_us = sec
        .checked_mul(1_000_000)?
        .checked_add(i128::from(nsec / 1_000))?;
    if let Ok(us) = i64::try_from(total_us) {
        return Some((us, 2, 1));
    }
    i64::try_from(sec).ok().map(|s| (s, 0, 1))
}

/// Formats an unsigned big-endian byte slice (optionally negated as `-1 - mag` for CBOR Tag 3)
/// into ASCII decimal digits in `out`.
pub(crate) fn format_be_bignum_decimal(mag: &[u8], tag3_neg: bool, out: &mut Vec<u8>) {
    let stripped = strip_leading_zeros(mag);
    if !tag3_neg && stripped.is_empty() {
        out.push(b'0');
        return;
    }
    // Base-10^9 limbs (big-endian order in `limbs`).
    let mut limbs: Vec<u32> = Vec::with_capacity(stripped.len() / 4 + 2);
    for &byte in stripped {
        let mut carry = u32::from(byte);
        for limb in limbs.iter_mut().rev() {
            let cur = (u64::from(*limb) << 8) + u64::from(carry);
            *limb = (cur % 1_000_000_000) as u32;
            carry = (cur / 1_000_000_000) as u32;
        }
        if carry != 0 {
            limbs.insert(0, carry);
        }
    }
    if tag3_neg {
        // Compute magnitude = n + 1, then prefix '-'.
        let mut carry = 1u32;
        for limb in limbs.iter_mut().rev() {
            let sum = *limb + carry;
            if sum >= 1_000_000_000 {
                *limb = sum - 1_000_000_000;
                carry = 1;
            } else {
                *limb = sum;
                carry = 0;
                break;
            }
        }
        if carry != 0 {
            limbs.insert(0, carry);
        }
        out.push(b'-');
    }
    if limbs.is_empty() {
        out.push(b'0');
        return;
    }
    for (idx, &limb) in limbs.iter().enumerate() {
        if idx == 0 {
            crate::model::write::write_u64_bytes(u64::from(limb), out);
        } else {
            let mut d = [b'0'; 9];
            let mut v = limb;
            for p in (0..9).rev() {
                d[p] = b'0' + (v % 10) as u8;
                v /= 10;
            }
            out.extend_from_slice(&d);
        }
    }
}

/// Strips leading `0x00` bytes from a big-endian bignum magnitude.
#[inline]
#[must_use]
pub(crate) fn strip_leading_zeros(mut mag: &[u8]) -> &[u8] {
    while let Some((&0, rest)) = mag.split_first() {
        mag = rest;
    }
    mag
}
