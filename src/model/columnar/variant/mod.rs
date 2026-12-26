//! Parquet VARIANT v1 columnar storage ([`VariantColumn`]), self-describing `no_std` binary
//! encoder, zero-allocation [`VariantRef`] cursor, and cross-batch schema-drift promotion
//! ([`merge_and_promote`]).

#![forbid(unsafe_code)]

mod column;
mod decode;
mod encode;
mod promote;
#[cfg(test)]
mod tests;

use alloc::vec::Vec;
use core::cmp::Ordering;

pub(crate) use column::pack_variant_view;
pub use column::{VariantColumn, VariantMeta};
pub use decode::{VariantArrayRef, VariantObjectRef, VariantRef};
pub use encode::{
    VariantMetadataBuilder, VariantSubtreeEncoder, encode_variant_metadata, variant_enc,
};
pub use promote::merge_and_promote;
pub(crate) use promote::{VariantScalar, promote_flat_to_variant, write_variant_scalar_inline};
#[allow(unused_imports)]
pub(crate) use promote::{append_or_promote, variant_column_from_scalars};

/// Minimal Parquet VARIANT v1 metadata for values containing no object keys.
pub const VARIANT_EMPTY_METADATA: [u8; 3] = [0x01, 0x00, 0x00];

const BASIC_PRIMITIVE: u8 = 0;
const BASIC_SHORT_STRING: u8 = 1;
const BASIC_OBJECT: u8 = 2;
const BASIC_ARRAY: u8 = 3;

const PRIM_NULL: u8 = 0;
const PRIM_TRUE: u8 = 1;
const PRIM_FALSE: u8 = 2;
const PRIM_INT8: u8 = 3;
const PRIM_INT16: u8 = 4;
const PRIM_INT32: u8 = 5;
const PRIM_INT64: u8 = 6;
const PRIM_DOUBLE: u8 = 7;
const PRIM_DECIMAL4: u8 = 8;
const PRIM_DECIMAL8: u8 = 9;
const PRIM_DECIMAL16: u8 = 10;
const PRIM_DATE: u8 = 11;
const PRIM_TIMESTAMP_UTC_MICROS: u8 = 12;
const PRIM_TIMESTAMP_NTZ_MICROS: u8 = 13;
const PRIM_FLOAT: u8 = 14;
const PRIM_BINARY: u8 = 15;
const PRIM_LONG_STRING: u8 = 16;
const PRIM_TIMESTAMP_UTC_NANOS: u8 = 18;
const PRIM_TIMESTAMP_NTZ_NANOS: u8 = 19;

const VARIANT_NULL_BYTE: u8 = (PRIM_NULL << 2) | BASIC_PRIMITIVE;
const F64_EXACT_INT_LIMIT: u64 = 1u64 << 53;
/// Maximum permitted nesting depth for Parquet VARIANT v1 containers.
pub(crate) const MAX_VARIANT_DEPTH: usize = 128;

/// Unpacks a length-prefixed Parquet VARIANT v1 payload (`[meta_len: u32 LE][metadata][value]`).
#[inline]
#[must_use]
pub(crate) fn decode_variant_framed(bytes: &[u8]) -> Option<(&[u8], &[u8])> {
    let meta_len = u32::from_le_bytes(bytes.get(..4)?.try_into().ok()?) as usize;
    if meta_len < VARIANT_EMPTY_METADATA.len() {
        return None;
    }
    let end = 4usize.checked_add(meta_len)?;
    let meta = bytes.get(4..end)?;
    VariantMetadata::parse(meta)?;
    Some((meta, &bytes[end..]))
}

#[inline(always)]
const fn make_header(basic_type: u8, value_header: u8) -> u8 {
    (value_header << 2) | (basic_type & 0x03)
}

#[inline(always)]
const fn uint_byte_size(max_val: usize) -> u8 {
    if max_val <= 0xFF {
        1
    } else if max_val <= 0xFFFF {
        2
    } else if max_val <= 0xFF_FFFF {
        3
    } else {
        4
    }
}

#[inline(always)]
fn write_le_uint(out: &mut Vec<u8>, val: u32, size: u8) {
    out.extend_from_slice(&val.to_le_bytes()[..size as usize]);
}

#[inline(always)]
fn read_le_uint(data: &[u8], off: usize, size: u8) -> Option<u32> {
    let s = data.get(off..off.checked_add(size as usize)?)?;
    Some(match size {
        1 => u32::from(s[0]),
        2 => u32::from(u16::from_le_bytes([s[0], s[1]])),
        3 => u32::from(s[0]) | (u32::from(s[1]) << 8) | (u32::from(s[2]) << 16),
        4 => u32::from_le_bytes([s[0], s[1], s[2], s[3]]),
        _ => return None,
    })
}

#[inline(always)]
fn read_offset_slice(
    data: &[u8],
    offsets_start: usize,
    idx: usize,
    off_size: u8,
    values_start: usize,
) -> Option<&[u8]> {
    let os = off_size as usize;
    let o0 = offsets_start.checked_add(idx.checked_mul(os)?)?;
    let s = read_le_uint(data, o0, off_size)? as usize;
    let e = read_le_uint(data, o0.checked_add(os)?, off_size)? as usize;
    if e < s {
        return None;
    }
    data.get(values_start.checked_add(s)?..values_start.checked_add(e)?)
}

fn write_offsets_and_slices<'a>(
    out: &mut Vec<u8>,
    off_size: u8,
    slices: impl Iterator<Item = &'a [u8]> + Clone,
) {
    let mut acc = 0u32;
    write_le_uint(out, 0, off_size);
    for s in slices.clone() {
        acc += s.len() as u32;
        write_le_uint(out, acc, off_size);
    }
    for s in slices {
        out.extend_from_slice(s);
    }
}

/// Dialect-neutral numeric schema-drift promotion policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum NumericDriftMode {
    /// Widen `Int64 + Float64 -> Float64` only when no valid integer has `|v| > 2^53`; else variant.
    #[default]
    Sql3vl,
    /// Preserve exact integer vs float identity (`Jq2vl` / `Sq`): always promote to [`VariantColumn`].
    StrictExact,
}

/// Zero-allocation parsed view over Parquet VARIANT v1 metadata bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct VariantMetadata<'a> {
    raw: &'a [u8],
    sorted: bool,
    off_size: u8,
    dict_size: u32,
    offsets_start: usize,
    bytes_start: usize,
}

#[allow(dead_code)]
impl<'a> VariantMetadata<'a> {
    /// Parses Parquet VARIANT v1 metadata bytes without allocating.
    #[inline]
    #[must_use]
    pub(crate) fn parse(raw: &'a [u8]) -> Option<Self> {
        let hdr = *raw.first()?;
        if (hdr & 0x0F) != 1 {
            return None;
        }
        let sorted = ((hdr >> 4) & 1) != 0;
        let off_size = ((hdr >> 6) & 3) + 1;
        let dict_size = read_le_uint(raw, 1, off_size)?;
        let offsets_start = 1 + off_size as usize;
        let bytes_start = offsets_start.checked_add(
            (dict_size as usize)
                .checked_add(1)?
                .checked_mul(off_size as usize)?,
        )?;
        (bytes_start <= raw.len()).then_some(Self {
            raw,
            sorted,
            off_size,
            dict_size,
            offsets_start,
            bytes_start,
        })
    }

    /// Returns the number of field names stored in the metadata dictionary.
    #[inline]
    #[must_use]
    pub(crate) const fn len(&self) -> usize {
        self.dict_size as usize
    }

    /// Returns `true` if the metadata dictionary has zero entries.
    #[inline]
    #[must_use]
    #[allow(dead_code)]
    pub(crate) const fn is_empty(&self) -> bool {
        self.dict_size == 0
    }

    /// Returns `true` if dictionary entries are sorted lexicographically.
    #[inline]
    #[must_use]
    pub(crate) const fn is_sorted(&self) -> bool {
        self.sorted
    }

    /// Returns the UTF-8 field name bytes for `field_id` in O(1), or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub(crate) fn get_key(&self, field_id: u32) -> Option<&'a [u8]> {
        (field_id < self.dict_size).then_some(())?;
        read_offset_slice(
            self.raw,
            self.offsets_start,
            field_id as usize,
            self.off_size,
            self.bytes_start,
        )
    }

    /// Looks up `name` in the dictionary, using binary search when `is_sorted()`.
    #[must_use]
    pub(crate) fn find_key(&self, name: &[u8]) -> Option<u32> {
        if self.sorted {
            let (mut lo, mut hi) = (0u32, self.dict_size);
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                match self.get_key(mid)?.cmp(name) {
                    Ordering::Equal => return Some(mid),
                    Ordering::Less => lo = mid + 1,
                    Ordering::Greater => hi = mid,
                }
            }
            None
        } else {
            (0..self.dict_size).find(|&id| self.get_key(id) == Some(name))
        }
    }
}
