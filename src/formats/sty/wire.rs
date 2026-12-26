//! Fixed-size `.sty` (`STYF v1.0`) wire headers, trailers, alignment helpers, safe LE slice
//! codecs, masked CRC32C checks, and XXH64 fingerprinting (`#![forbid(unsafe_code)]`, `no_std`).

use alloc::vec::Vec;

use crate::io::checksum::{crc32c, mask_crc32c, unmask_crc32c};
use crate::io::compress::Codec;

use super::StyError;

pub(crate) const HEADER_MAGIC: [u8; 4] = *b"STYF";
pub(crate) const PAGE_MAGIC: [u8; 4] = *b"STYP";
pub(crate) const FOOTER_MAGIC: [u8; 4] = *b"STFD";
pub(crate) const TRAILER_MAGIC: [u8; 4] = *b"FYTS";

pub(crate) const MAJOR_VERSION: u16 = 1;
pub(crate) const MINOR_VERSION: u16 = 0;

pub(crate) const HEADER_LEN: usize = 64;
pub(crate) const PAGE_HEADER_LEN: usize = 64;
pub(crate) const TRAILER_LEN: usize = 64;
pub(crate) const FOOTER_HEADER_LEN: usize = 192;
pub(crate) const MIN_FILE_SIZE: u64 = (HEADER_LEN + FOOTER_HEADER_LEN + TRAILER_LEN) as u64;

pub(crate) const DEFAULT_PAGE_ALIGN_EXP: u8 = 6;
pub(crate) const MIN_PAGE_ALIGN_EXP: u8 = 6;
pub(crate) const MAX_PAGE_ALIGN_EXP: u8 = 12;
pub(crate) const META_ALIGN_EXP: u8 = 3;
pub(crate) const ENDIAN_TAG_LE: u8 = 0x01;
pub(crate) const MAX_CASCADE: u8 = 2;

pub(crate) const MAX_FOOTER_UNCOMPRESSED_BYTES: usize = 64 * 1024 * 1024;
pub(crate) const MAX_PAGE_UNCOMPRESSED_BYTES: usize = 32 * 1024 * 1024;
#[allow(dead_code)]
pub(crate) const MAX_CST_SLAB_UNCOMPRESSED_BYTES: usize = 128 * 1024 * 1024;
pub(crate) const MAX_SCHEMA_COLUMNS: usize = 16_384;
pub(crate) const MAX_PAGES_PER_FILE: usize = 1_048_576;
pub(crate) const MAX_DECOMP_RATIO: usize = 256;
pub(crate) const MIN_DECOMP_ALLOWANCE: usize = 65_536;

/// `StyHeader.cap_flags` bit constants (bits `0..31` mandatory, `32..63` advisory).
pub(crate) mod cap_flags {
    pub(crate) const HAS_SHREDDED_VARIANT: u64 = 1 << 0;
    pub(crate) const HAS_ALP_FLOAT: u64 = 1 << 1;
    pub(crate) const HAS_CST: u64 = 1 << 2;
    pub(crate) const HAS_COMPRESSED_FOOTER: u64 = 1 << 3;
    pub(crate) const KNOWN_REQUIRED_MASK: u64 =
        HAS_SHREDDED_VARIANT | HAS_ALP_FLOAT | HAS_CST | HAS_COMPRESSED_FOOTER;
    pub(crate) const REQUIRED_REGION_MASK: u64 = 0x0000_0000_FFFF_FFFF;
    pub(crate) const HAS_SBBF_FILTERS: u64 = 1 << 32;
    pub(crate) const HAS_SKETCHES: u64 = 1 << 33;
    #[allow(dead_code)]
    pub(crate) const HAS_AUX_STY_CST_SLAB: u64 = 1 << 34;
}

/// `StyHeader.header_flags` bit constants.
pub(crate) mod header_flags {
    pub(crate) const DETERMINISTIC_BUILD: u32 = 1 << 0;
    #[allow(dead_code)]
    pub(crate) const SORTED_BY_PK: u32 = 1 << 1;
    #[allow(dead_code)]
    pub(crate) const IMMUTABLE_DBSTY_SEGMENT: u32 = 1 << 2;
    pub(crate) const KNOWN_MASK: u32 = DETERMINISTIC_BUILD | SORTED_BY_PK | IMMUTABLE_DBSTY_SEGMENT;
}

/// `StyTrailer.footer_flags` bit constants.
pub(crate) mod footer_flags {
    pub(crate) const HAS_PAGE_ZONE_MAPS: u8 = 1 << 0;
    pub(crate) const KNOWN_MASK: u8 = HAS_PAGE_ZONE_MAPS;
}

/// `StyPageFrameHeader.page_flags` bit constants.
pub(crate) mod page_flags {
    pub(crate) const ALL_NULL: u32 = 1 << 0;
    pub(crate) const NO_NULLS: u32 = 1 << 1;
    pub(crate) const DENSE_NULL_SLOTS: u32 = 1 << 2;
    #[allow(dead_code)]
    pub(crate) const SORTED_ASC: u32 = 1 << 3;
    pub(crate) const HAS_ABSENT_BITMAP: u32 = 1 << 4;
    pub(crate) const KNOWN_MASK: u32 =
        ALL_NULL | NO_NULLS | DENSE_NULL_SLOTS | SORTED_ASC | HAS_ABSENT_BITMAP;
}

macro_rules! u8_enum {
    ($(#[$meta:meta])* $vis:vis enum $name:ident ($err:expr) { $($var:ident = $val:expr),+ $(,)? }) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[repr(u8)]
        $vis enum $name { $($var = $val),+ }
        impl $name {
            #[inline]
            $vis fn from_u8(v: u8) -> Result<Self, StyError> {
                match v { $($val => Ok(Self::$var),)+ _ => Err($err) }
            }
        }
    };
}
pub(crate) use u8_enum;

u8_enum!(
    /// Page frame payload kind (`StyPageFrameHeader.page_kind`).
    pub(crate) enum PageKind (StyError::CorruptFormat("unknown sty page kind")) {
        Data = 1, Dict = 2, VarMeta = 3, CstSlab = 4, VariantShredded = 5, Sbbf = 6, Sketch = 7,
    }
);

u8_enum!(
    /// Stage-0 logical column encoding tag (`StyPageFrameHeader.stage0_logical_codec`).
    pub(crate) enum Stage0Codec (StyError::InvalidCascadeSpec("unknown stage0 logical codec")) {
        Plain = 0, BitPackFoR = 1, DeltaBitPackFoR = 2, Alp = 3, AlpRd = 4,
        Dictionary = 5, RunEnd = 6, Constant = 7, VariantShredded = 8,
    }
);

u8_enum!(
    /// Stage-1 byte-block compression codec (`StyPageFrameHeader.stage1_block_codec` & footer codec).
    pub(crate) enum BlockCodec (StyError::InvalidCascadeSpec("unknown stage1 block codec")) {
        None = 0, Snappy = 1, Lz4Raw = 2, Zstd = 3, Gzip = 4,
    }
);

impl BlockCodec {
    #[inline]
    pub(crate) fn from_footer_u8(v: u8) -> Result<Self, StyError> {
        match v {
            0 => Ok(Self::None),
            2 => Ok(Self::Lz4Raw),
            3 => Ok(Self::Zstd),
            _ => Err(StyError::CorruptFormat("invalid footer compression codec")),
        }
    }

    #[inline]
    pub(crate) const fn to_io_codec(self) -> Codec {
        match self {
            Self::None => Codec::Uncompressed,
            Self::Snappy => Codec::Snappy,
            Self::Lz4Raw => Codec::Lz4Raw,
            Self::Zstd => Codec::Zstd,
            Self::Gzip => Codec::Gzip,
        }
    }
}

/// Appends little-endian byte representations of one or more integer values into a `Vec<u8>`.
macro_rules! push_le {
    ($out:expr, $($v:expr),+ $(,)?) => {
        $($out.extend_from_slice(&($v).to_le_bytes());)+
    };
}
pub(crate) use push_le;

#[inline]
#[must_use]
pub(crate) fn compute_masked_crc(data: &[u8]) -> u32 {
    mask_crc32c(crc32c(data))
}

#[inline]
pub(crate) fn verify_masked_crc(
    data: &[u8],
    expected_masked: u32,
    ctx: &'static str,
) -> Result<(), StyError> {
    let raw = crc32c(data);
    if raw != unmask_crc32c(expected_masked) || mask_crc32c(raw) != expected_masked {
        return Err(StyError::ChecksumMismatch(ctx));
    }
    Ok(())
}

#[inline]
pub(crate) fn align_up(val: u64, align: u64) -> Result<u64, StyError> {
    if !align.is_power_of_two() {
        return Err(StyError::InvalidArgument("alignment must be power of two"));
    }
    val.checked_add(align - 1)
        .map(|v| v & !(align - 1))
        .ok_or(StyError::CorruptFormat("alignment overflow"))
}

#[allow(dead_code)]
#[inline]
pub(crate) fn align_up_64(val: u64) -> Result<u64, StyError> {
    align_up(val, 64)
}

#[inline]
pub(crate) fn align_up_8(val: u64) -> Result<u64, StyError> {
    align_up(val, 8)
}

#[inline]
pub(crate) fn align_up_usize(val: usize, align: usize) -> Result<usize, StyError> {
    if !align.is_power_of_two() {
        return Err(StyError::InvalidArgument("alignment must be power of two"));
    }
    val.checked_add(align - 1)
        .map(|v| v & !(align - 1))
        .ok_or(StyError::AddressSpaceOverflow)
}

#[inline]
pub(crate) fn pad_to_align(buf: &mut Vec<u8>, align: usize) -> Result<(), StyError> {
    let target = align_up_usize(buf.len(), align)?;
    if target > buf.len() {
        try_reserve_bytes(buf, target - buf.len())?;
        buf.resize(target, 0);
    }
    Ok(())
}

#[inline]
pub(crate) fn wire_len_to_usize(len: u64) -> Result<usize, StyError> {
    usize::try_from(len).map_err(|_| StyError::AddressSpaceOverflow)
}

#[inline]
pub(crate) fn try_reserve_bytes(buf: &mut Vec<u8>, additional: usize) -> Result<(), StyError> {
    buf.try_reserve_exact(additional)
        .map_err(|_| StyError::OutOfMemory)
}

#[inline]
pub(crate) fn try_vec<T>(cap: usize) -> Result<Vec<T>, StyError> {
    let mut v = Vec::new();
    v.try_reserve_exact(cap)
        .map_err(|_| StyError::OutOfMemory)?;
    Ok(v)
}

#[inline]
pub(crate) fn try_alloc_zeroed(len: usize) -> Result<Vec<u8>, StyError> {
    let mut v = try_vec(len)?;
    v.resize(len, 0);
    Ok(v)
}

#[inline]
pub(crate) fn checked_subslice<'a>(
    src: &'a [u8],
    start: usize,
    len: usize,
    ctx: &'static str,
) -> Result<&'a [u8], StyError> {
    let end = start
        .checked_add(len)
        .ok_or(StyError::AddressSpaceOverflow)?;
    src.get(start..end).ok_or(StyError::CorruptFormat(ctx))
}

#[inline]
pub(crate) fn check_decompression_budget(
    stored_len: usize,
    uncompressed_len: usize,
    max_bytes: usize,
    ctx: &'static str,
) -> Result<(), StyError> {
    let ratio_cap = stored_len
        .saturating_mul(MAX_DECOMP_RATIO)
        .max(MIN_DECOMP_ALLOWANCE);
    if uncompressed_len > max_bytes || uncompressed_len > ratio_cap {
        return Err(StyError::DecompressionBombOrMismatch(ctx));
    }
    Ok(())
}

#[inline]
pub(crate) fn validate_cascade(
    cascade_depth: u8,
    stage0: Stage0Codec,
    stage1: BlockCodec,
    max_cascade: u8,
) -> Result<(), StyError> {
    if max_cascade > MAX_CASCADE || cascade_depth > max_cascade {
        return Err(StyError::InvalidCascadeSpec("cascade_depth exceeds cap"));
    }
    let expected = u8::from(stage0 != Stage0Codec::Plain) + u8::from(stage1 != BlockCodec::None);
    if cascade_depth != expected {
        return Err(StyError::InvalidCascadeSpec("cascade_depth codec mismatch"));
    }
    Ok(())
}

#[inline]
#[must_use]
pub(crate) const fn compute_cascade_depth(stage0: Stage0Codec, stage1: BlockCodec) -> u8 {
    (!matches!(stage0, Stage0Codec::Plain) as u8) + (!matches!(stage1, BlockCodec::None) as u8)
}

// ============================================================================
// Safe Little-Endian Primitive & Slice Helpers (`.as_chunks::<N>()`)
// ============================================================================

#[inline]
pub(crate) fn read_arr<const N: usize>(src: &[u8], off: usize) -> Result<[u8; N], StyError> {
    let s = checked_subslice(src, off, N, "truncated fixed-width field")?;
    let (chunks, _) = s.as_chunks::<N>();
    chunks
        .first()
        .copied()
        .ok_or(StyError::CorruptFormat("truncated fixed-width field"))
}

#[inline]
pub(crate) fn read_u16_le(src: &[u8], off: usize) -> Result<u16, StyError> {
    Ok(u16::from_le_bytes(read_arr::<2>(src, off)?))
}

#[inline]
pub(crate) fn read_u32_le(src: &[u8], off: usize) -> Result<u32, StyError> {
    Ok(u32::from_le_bytes(read_arr::<4>(src, off)?))
}

#[inline]
pub(crate) fn read_u64_le(src: &[u8], off: usize) -> Result<u64, StyError> {
    Ok(u64::from_le_bytes(read_arr::<8>(src, off)?))
}

#[inline]
pub(crate) fn read_i128_le(src: &[u8], off: usize) -> Result<i128, StyError> {
    Ok(i128::from_le_bytes(read_arr::<16>(src, off)?))
}

/// Decodes `src` as a packed little-endian array of `T` (`N` bytes each) via `.as_chunks::<N>()`.
pub(crate) fn decode_le_vec<T, const N: usize>(
    src: &[u8],
    from_le: fn([u8; N]) -> T,
) -> Result<Vec<T>, StyError> {
    let (chunks, rem) = src.as_chunks::<N>();
    if !rem.is_empty() {
        return Err(StyError::CorruptFormat("LE slice length misaligned"));
    }
    let mut out = try_vec(chunks.len())?;
    for &c in chunks {
        out.push(from_le(c));
    }
    Ok(out)
}

#[inline]
fn check_all_zero(slice: &[u8], ctx: &'static str) -> Result<(), StyError> {
    if slice.iter().any(|&b| b != 0) {
        return Err(StyError::InvalidReservedBytes(ctx));
    }
    Ok(())
}

// ============================================================================
// Standard XXH64 (`seed = 0` for Schema Fingerprint and SBBF)
// ============================================================================

const XXH64_P1: u64 = 0x9E37_79B1_85EB_CA87;
const XXH64_P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const XXH64_P3: u64 = 0x1656_67B1_9E37_79F9;
const XXH64_P4: u64 = 0x85EB_CA77_C2B2_AE63;
const XXH64_P5: u64 = 0x27D4_EB2F_1656_67C5;

#[inline(always)]
const fn xxh64_round(acc: u64, lane: u64) -> u64 {
    acc.wrapping_add(lane.wrapping_mul(XXH64_P2))
        .rotate_left(31)
        .wrapping_mul(XXH64_P1)
}

#[inline(always)]
const fn xxh64_merge_round(acc: u64, val: u64) -> u64 {
    (acc ^ xxh64_round(0, val))
        .wrapping_mul(XXH64_P1)
        .wrapping_add(XXH64_P4)
}

/// Computes standard XXH64 over `input` with `seed` (pure safe `no_std` Rust).
#[must_use]
pub(crate) fn xxh64(input: &[u8], seed: u64) -> u64 {
    let (stripes, rem) = input.as_chunks::<32>();
    let mut h = if !stripes.is_empty() {
        let mut v1 = seed.wrapping_add(XXH64_P1).wrapping_add(XXH64_P2);
        let mut v2 = seed.wrapping_add(XXH64_P2);
        let mut v3 = seed;
        let mut v4 = seed.wrapping_sub(XXH64_P1);
        for stripe in stripes {
            let (lanes, _) = stripe.as_chunks::<8>();
            v1 = xxh64_round(v1, u64::from_le_bytes(lanes[0]));
            v2 = xxh64_round(v2, u64::from_le_bytes(lanes[1]));
            v3 = xxh64_round(v3, u64::from_le_bytes(lanes[2]));
            v4 = xxh64_round(v4, u64::from_le_bytes(lanes[3]));
        }
        let acc = v1
            .rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18));
        xxh64_merge_round(
            xxh64_merge_round(xxh64_merge_round(xxh64_merge_round(acc, v1), v2), v3),
            v4,
        )
    } else {
        seed.wrapping_add(XXH64_P5)
    };
    h = h.wrapping_add(input.len() as u64);
    let (u64s, rem) = rem.as_chunks::<8>();
    for &c in u64s {
        h ^= xxh64_round(0, u64::from_le_bytes(c));
        h = h
            .rotate_left(27)
            .wrapping_mul(XXH64_P1)
            .wrapping_add(XXH64_P4);
    }
    let (u32s, rem) = rem.as_chunks::<4>();
    for &c in u32s {
        h ^= u64::from(u32::from_le_bytes(c)).wrapping_mul(XXH64_P1);
        h = h
            .rotate_left(23)
            .wrapping_mul(XXH64_P2)
            .wrapping_add(XXH64_P3);
    }
    for &b in rem {
        h ^= u64::from(b).wrapping_mul(XXH64_P5);
        h = h.rotate_left(11).wrapping_mul(XXH64_P1);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(XXH64_P2);
    h ^= h >> 29;
    h = h.wrapping_mul(XXH64_P3);
    h ^ (h >> 32)
}

// ============================================================================
// StyHeader (64 B), StyPageFrameHeader (64 B), StyTrailer (64 B)
// ============================================================================

/// Fixed 64-byte `.sty` file header (`STYF v1.0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StyHeader {
    pub(crate) major_version: u16,
    pub(crate) minor_version: u16,
    pub(crate) cap_flags: u64,
    pub(crate) header_flags: u32,
    pub(crate) page_align_exp: u8,
    pub(crate) meta_align_exp: u8,
    pub(crate) endian_tag: u8,
    pub(crate) max_cascade: u8,
    pub(crate) writer_epoch_or_seed: u64,
    pub(crate) schema_fingerprint_xxh64: u64,
}

impl StyHeader {
    #[inline]
    #[must_use]
    pub(crate) const fn page_align(&self) -> u64 {
        1u64 << self.page_align_exp
    }

    #[must_use]
    pub(crate) fn encode(&self) -> [u8; HEADER_LEN] {
        let mut out = [0u8; HEADER_LEN];
        out[0..4].copy_from_slice(&HEADER_MAGIC);
        out[4..6].copy_from_slice(&self.major_version.to_le_bytes());
        out[6..8].copy_from_slice(&self.minor_version.to_le_bytes());
        out[8..16].copy_from_slice(&self.cap_flags.to_le_bytes());
        out[16..20].copy_from_slice(&self.header_flags.to_le_bytes());
        out[20..24].copy_from_slice(&[
            self.page_align_exp,
            self.meta_align_exp,
            self.endian_tag,
            self.max_cascade,
        ]);
        out[24..32].copy_from_slice(&self.writer_epoch_or_seed.to_le_bytes());
        out[32..40].copy_from_slice(&self.schema_fingerprint_xxh64.to_le_bytes());
        let crc = compute_masked_crc(&out[0..60]);
        out[60..64].copy_from_slice(&crc.to_le_bytes());
        out
    }

    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, StyError> {
        let hdr = checked_subslice(bytes, 0, HEADER_LEN, "truncated sty header")?;
        verify_masked_crc(&hdr[0..60], read_u32_le(hdr, 60)?, "sty header")?;
        if read_arr::<4>(hdr, 0)? != HEADER_MAGIC {
            return Err(StyError::CorruptFormat("invalid sty header magic"));
        }
        let major_version = read_u16_le(hdr, 4)?;
        if major_version != MAJOR_VERSION {
            return Err(StyError::UnsupportedCapability(
                "unsupported sty major version",
            ));
        }
        let cap_flags = read_u64_le(hdr, 8)?;
        if ((cap_flags & cap_flags::REQUIRED_REGION_MASK) & !cap_flags::KNOWN_REQUIRED_MASK) != 0 {
            return Err(StyError::UnsupportedCapability(
                "unknown mandatory capability",
            ));
        }
        let header_flags = read_u32_le(hdr, 16)?;
        if (header_flags & !header_flags::KNOWN_MASK) != 0 {
            return Err(StyError::InvalidReservedBytes(
                "unknown sty header_flags bit",
            ));
        }
        let (page_align_exp, meta_align_exp, endian_tag, max_cascade) =
            (hdr[20], hdr[21], hdr[22], hdr[23]);
        if !(MIN_PAGE_ALIGN_EXP..=MAX_PAGE_ALIGN_EXP).contains(&page_align_exp)
            || meta_align_exp != META_ALIGN_EXP
            || endian_tag != ENDIAN_TAG_LE
        {
            return Err(StyError::CorruptFormat("invalid sty header layout tags"));
        }
        if max_cascade > MAX_CASCADE {
            return Err(StyError::InvalidCascadeSpec("header max_cascade > 2"));
        }
        check_all_zero(&hdr[40..60], "sty header reserved bytes")?;
        Ok(Self {
            major_version,
            minor_version: read_u16_le(hdr, 6)?,
            cap_flags,
            header_flags,
            page_align_exp,
            meta_align_exp,
            endian_tag,
            max_cascade,
            writer_epoch_or_seed: read_u64_le(hdr, 24)?,
            schema_fingerprint_xxh64: read_u64_le(hdr, 32)?,
        })
    }
}

/// Fixed 64-byte page frame header (`STYP`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StyPageFrameHeader {
    pub(crate) page_kind: PageKind,
    pub(crate) cascade_depth: u8,
    pub(crate) stage0_codec: Stage0Codec,
    pub(crate) stage1_codec: BlockCodec,
    pub(crate) stripe_ordinal: u32,
    pub(crate) physical_col_id: u32,
    pub(crate) first_row_in_stripe: u32,
    pub(crate) row_count: u32,
    pub(crate) null_count: u32,
    pub(crate) stored_payload_len: u32,
    pub(crate) logical_stage_len: u32,
    pub(crate) uncompressed_logical_len: u32,
    pub(crate) validity_byte_len: u32,
    pub(crate) aux_buffer_offset: u32,
    pub(crate) page_flags: u32,
    pub(crate) payload_crc32c_masked: u32,
}

impl StyPageFrameHeader {
    #[must_use]
    pub(crate) fn encode(&self) -> [u8; PAGE_HEADER_LEN] {
        let mut out = [0u8; PAGE_HEADER_LEN];
        out[0..4].copy_from_slice(&PAGE_MAGIC);
        out[4..8].copy_from_slice(&[
            self.page_kind as u8,
            self.cascade_depth,
            self.stage0_codec as u8,
            self.stage1_codec as u8,
        ]);
        let words = [
            self.stripe_ordinal,
            self.physical_col_id,
            self.first_row_in_stripe,
            self.row_count,
            self.null_count,
            self.stored_payload_len,
            self.logical_stage_len,
            self.uncompressed_logical_len,
            self.validity_byte_len,
            self.aux_buffer_offset,
            self.page_flags,
            0,
            self.payload_crc32c_masked,
        ];
        for (i, w) in words.iter().enumerate() {
            out[8 + i * 4..12 + i * 4].copy_from_slice(&w.to_le_bytes());
        }
        let crc = compute_masked_crc(&out[0..60]);
        out[60..64].copy_from_slice(&crc.to_le_bytes());
        out
    }

    pub(crate) fn decode(
        bytes: &[u8],
        max_cascade: u8,
        max_page_bytes: usize,
    ) -> Result<Self, StyError> {
        let hdr = checked_subslice(bytes, 0, PAGE_HEADER_LEN, "truncated page header")?;
        verify_masked_crc(&hdr[0..60], read_u32_le(hdr, 60)?, "page frame header")?;
        if read_arr::<4>(hdr, 0)? != PAGE_MAGIC {
            return Err(StyError::CorruptFormat("invalid page frame magic"));
        }
        let page_kind = PageKind::from_u8(hdr[4])?;
        let cascade_depth = hdr[5];
        let stage0_codec = Stage0Codec::from_u8(hdr[6])?;
        let stage1_codec = BlockCodec::from_u8(hdr[7])?;
        validate_cascade(cascade_depth, stage0_codec, stage1_codec, max_cascade)?;
        check_all_zero(&hdr[52..56], "page header reserved bytes")?;

        let (row_count, null_count) = (read_u32_le(hdr, 20)?, read_u32_le(hdr, 24)?);
        let (stored_payload_len, logical_stage_len, uncompressed_logical_len) = (
            read_u32_le(hdr, 28)?,
            read_u32_le(hdr, 32)?,
            read_u32_le(hdr, 36)?,
        );
        let (validity_byte_len, aux_buffer_offset, page_flags) = (
            read_u32_le(hdr, 40)?,
            read_u32_le(hdr, 44)?,
            read_u32_le(hdr, 48)?,
        );
        if null_count > row_count {
            return Err(StyError::CorruptFormat("page null_count > row_count"));
        }
        if (page_flags & !page_flags::KNOWN_MASK) != 0 {
            return Err(StyError::InvalidReservedBytes("unknown page_flags bit"));
        }
        if stage1_codec == BlockCodec::None && logical_stage_len != stored_payload_len {
            return Err(StyError::CorruptFormat("uncompressed page len mismatch"));
        }
        let cap = max_page_bytes.min(MAX_PAGE_UNCOMPRESSED_BYTES);
        if wire_len_to_usize(u64::from(uncompressed_logical_len))? > cap {
            return Err(StyError::DecompressionBombOrMismatch("page exceeds cap"));
        }
        check_decompression_budget(
            wire_len_to_usize(u64::from(stored_payload_len))?,
            wire_len_to_usize(u64::from(logical_stage_len))?,
            cap,
            "page logical stage",
        )?;
        if validity_byte_len > logical_stage_len
            || (validity_byte_len & 7) != 0
            || aux_buffer_offset > logical_stage_len
            || (aux_buffer_offset & 7) != 0
        {
            return Err(StyError::CorruptFormat("invalid page bitmap/aux offset"));
        }
        let expected_val = if null_count == 0 || null_count == row_count {
            0
        } else {
            align_up_8(u64::from(row_count).div_ceil(8))?
        };
        if u64::from(validity_byte_len) != expected_val {
            return Err(StyError::CorruptFormat("validity_byte_len mismatch"));
        }
        Ok(Self {
            page_kind,
            cascade_depth,
            stage0_codec,
            stage1_codec,
            stripe_ordinal: read_u32_le(hdr, 8)?,
            physical_col_id: read_u32_le(hdr, 12)?,
            first_row_in_stripe: read_u32_le(hdr, 16)?,
            row_count,
            null_count,
            stored_payload_len,
            logical_stage_len,
            uncompressed_logical_len,
            validity_byte_len,
            aux_buffer_offset,
            page_flags,
            payload_crc32c_masked: read_u32_le(hdr, 56)?,
        })
    }
}

/// Fixed 64-byte file trailer ending in reversed magic `"FYTS"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StyTrailer {
    pub(crate) footer_offset: u64,
    pub(crate) footer_stored_len: u32,
    pub(crate) footer_uncompressed_len: u32,
    pub(crate) footer_codec: BlockCodec,
    pub(crate) footer_flags: u8,
    pub(crate) major_version: u16,
    pub(crate) stripe_count: u32,
    pub(crate) column_count: u32,
    pub(crate) total_row_count: u64,
    pub(crate) aux_slab_count: u32,
    pub(crate) footer_crc32c_masked: u32,
    pub(crate) file_size_bytes: u64,
}

impl StyTrailer {
    #[must_use]
    pub(crate) fn encode(&self) -> [u8; TRAILER_LEN] {
        let mut out = [0u8; TRAILER_LEN];
        out[0..8].copy_from_slice(&self.footer_offset.to_le_bytes());
        out[8..12].copy_from_slice(&self.footer_stored_len.to_le_bytes());
        out[12..16].copy_from_slice(&self.footer_uncompressed_len.to_le_bytes());
        out[16] = self.footer_codec as u8;
        out[17] = self.footer_flags;
        out[18..20].copy_from_slice(&self.major_version.to_le_bytes());
        out[20..24].copy_from_slice(&self.stripe_count.to_le_bytes());
        out[24..28].copy_from_slice(&self.column_count.to_le_bytes());
        out[28..36].copy_from_slice(&self.total_row_count.to_le_bytes());
        out[36..40].copy_from_slice(&self.aux_slab_count.to_le_bytes());
        out[40..44].copy_from_slice(&self.footer_crc32c_masked.to_le_bytes());
        out[44..52].copy_from_slice(&self.file_size_bytes.to_le_bytes());
        let crc = compute_masked_crc(&out[0..56]);
        out[56..60].copy_from_slice(&crc.to_le_bytes());
        out[60..64].copy_from_slice(&TRAILER_MAGIC);
        out
    }

    pub(crate) fn decode(bytes: &[u8], max_footer_bytes: usize) -> Result<Self, StyError> {
        let tr = checked_subslice(bytes, 0, TRAILER_LEN, "truncated sty trailer")?;
        if read_arr::<4>(tr, 60)? != TRAILER_MAGIC {
            return Err(StyError::CorruptFormat("invalid sty trailer magic"));
        }
        verify_masked_crc(&tr[0..56], read_u32_le(tr, 56)?, "sty trailer")?;
        check_all_zero(&tr[52..56], "sty trailer reserved bytes")?;

        let footer_offset = read_u64_le(tr, 0)?;
        let footer_stored_len = read_u32_le(tr, 8)?;
        let footer_uncompressed_len = read_u32_le(tr, 12)?;
        let footer_codec = BlockCodec::from_footer_u8(tr[16])?;
        let footer_flags = tr[17];
        let major_version = read_u16_le(tr, 18)?;
        let column_count = read_u32_le(tr, 24)?;
        let file_size_bytes = read_u64_le(tr, 44)?;

        if (footer_flags & !footer_flags::KNOWN_MASK) != 0 {
            return Err(StyError::InvalidReservedBytes("unknown footer_flags bit"));
        }
        if major_version != MAJOR_VERSION {
            return Err(StyError::UnsupportedCapability(
                "unsupported trailer version",
            ));
        }
        if file_size_bytes < MIN_FILE_SIZE
            || footer_offset < HEADER_LEN as u64
            || (footer_offset & 7) != 0
        {
            return Err(StyError::CorruptFormat("invalid trailer size/offset"));
        }
        let cap = max_footer_bytes.min(MAX_FOOTER_UNCOMPRESSED_BYTES);
        let uncomp = wire_len_to_usize(u64::from(footer_uncompressed_len))?;
        let stored = wire_len_to_usize(u64::from(footer_stored_len))?;
        if uncomp < FOOTER_HEADER_LEN || uncomp > cap {
            return Err(StyError::DecompressionBombOrMismatch("footer len OOB"));
        }
        if footer_codec == BlockCodec::None && stored != uncomp {
            return Err(StyError::CorruptFormat("uncompressed footer len mismatch"));
        }
        check_decompression_budget(stored, uncomp, cap, "sty footer")?;
        let footer_end = footer_offset
            .checked_add(align_up_8(u64::from(footer_stored_len))?)
            .ok_or(StyError::CorruptFormat("footer end overflow"))?;
        if footer_end != file_size_bytes - (TRAILER_LEN as u64) {
            return Err(StyError::CorruptFormat("footer does not abut trailer"));
        }
        if wire_len_to_usize(u64::from(column_count))? > MAX_SCHEMA_COLUMNS {
            return Err(StyError::CorruptFormat("column_count exceeds hard limit"));
        }
        Ok(Self {
            footer_offset,
            footer_stored_len,
            footer_uncompressed_len,
            footer_codec,
            footer_flags,
            major_version,
            stripe_count: read_u32_le(tr, 20)?,
            column_count,
            total_row_count: read_u64_le(tr, 28)?,
            aux_slab_count: read_u32_le(tr, 36)?,
            footer_crc32c_masked: read_u32_le(tr, 40)?,
            file_size_bytes,
        })
    }
}
