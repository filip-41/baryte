//! Source buffer, bit-packed [`SpanRef`], synthetic edit arena, and sparse UTF-8 <-> original
//! encoding [`OffsetMap`].

#![forbid(unsafe_code)]

use alloc::vec::Vec;
use core::mem::{align_of, size_of};
use core::ops::Range;

use crate::model::MAX_SCALAR_LEN;
use crate::model::cst::CstLimitError;

/// Character encoding and byte-order mark metadata of the original document bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SourceEncoding {
    /// UTF-8 with optional `EF BB BF` BOM.
    Utf8 {
        /// Whether a UTF-8 BOM was present.
        has_bom: bool,
    },
    /// Little-endian UTF-16 with optional `FF FE` BOM.
    Utf16Le {
        /// Whether a UTF-16LE BOM was present.
        has_bom: bool,
    },
    /// Big-endian UTF-16 with optional `FE FF` BOM.
    Utf16Be {
        /// Whether a UTF-16BE BOM was present.
        has_bom: bool,
    },
}

impl Default for SourceEncoding {
    #[inline]
    fn default() -> Self {
        Self::Utf8 { has_bom: false }
    }
}

/// Bit-packed 8-byte slice reference (`is_synth: 1 | offset: 32 | len: 31`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct SpanRef(u64);

const _: () = assert!(size_of::<SpanRef>() == 8 && align_of::<SpanRef>() == 8);

macro_rules! span_getters {
    ($($(#[$doc:meta])* fn $name:ident -> $ret:ty = |$s:ident| $body:expr;)*) => {$(
        $(#[$doc])* #[inline] #[must_use] pub const fn $name(self) -> $ret { let $s = self; $body }
    )*};
}

impl SpanRef {
    /// Maximum token byte length (`2^31 - 1 == MAX_SCALAR_LEN`).
    pub const MAX_LEN: usize = MAX_SCALAR_LEN;
    /// Empty source span at offset `0`.
    pub const EMPTY: Self = Self(0);

    const SYNTH_BIT: u64 = 1u64 << 63;
    const LEN_MASK: u64 = (1u64 << 31) - 1;
    const OFFSET_SHIFT: u32 = 31;

    /// Constructs a checked [`SpanRef`] verifying 4 GiB offset and `MAX_SCALAR_LEN` length bounds.
    #[inline]
    pub fn new(is_synth: bool, offset: usize, len: usize) -> Result<Self, CstLimitError> {
        if len > Self::MAX_LEN {
            return Err(CstLimitError::TokenTooLarge);
        }
        let oob = if is_synth {
            CstLimitError::SyntheticArenaTooLarge
        } else {
            CstLimitError::SourceTooLarge
        };
        let off = u32::try_from(offset).map_err(|_| oob)?;
        off.checked_add(len as u32).ok_or(oob)?;
        let synth = if is_synth { Self::SYNTH_BIT } else { 0 };
        Ok(Self(
            synth | ((off as u64) << Self::OFFSET_SHIFT) | (len as u64),
        ))
    }

    /// Checked source-buffer [`SpanRef`].
    #[inline]
    pub fn source(offset: usize, len: usize) -> Result<Self, CstLimitError> {
        Self::new(false, offset, len)
    }

    /// Checked synthetic-arena [`SpanRef`].
    #[inline]
    pub fn synth(offset: usize, len: usize) -> Result<Self, CstLimitError> {
        Self::new(true, offset, len)
    }

    span_getters!(
        /// `true` when backed by [`SyntheticArena`].
        fn is_synth -> bool = |s| (s.0 & Self::SYNTH_BIT) != 0;
        /// Starting byte offset.
        fn offset -> u32 = |s| ((s.0 & !Self::SYNTH_BIT) >> Self::OFFSET_SHIFT) as u32;
        /// Byte length (`<= MAX_SCALAR_LEN`).
        fn len -> u32 = |s| (s.0 & Self::LEN_MASK) as u32;
        /// `true` when `len() == 0`.
        fn is_empty -> bool = |s| s.len() == 0;
        /// Exclusive ending byte offset.
        fn end -> usize = |s| (s.offset() as usize) + (s.len() as usize);
        /// Byte range `offset..end`.
        fn range -> Range<usize> = |s| (s.offset() as usize)..s.end();
    );

    #[inline]
    pub(crate) const fn from_trivia_parts(is_synth: bool, offset: u32, len: u32) -> Self {
        let synth = if is_synth { Self::SYNTH_BIT } else { 0 };
        Self(synth | ((offset as u64) << Self::OFFSET_SHIFT) | ((len as u64) & Self::LEN_MASK))
    }
}

impl TryFrom<(bool, usize, usize)> for SpanRef {
    type Error = CstLimitError;
    #[inline]
    fn try_from((is_synth, offset, len): (bool, usize, usize)) -> Result<Self, Self::Error> {
        Self::new(is_synth, offset, len)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
struct SkewRun {
    utf8_offset: u32,
    orig_offset: u32,
    utf8_step: u8,
    orig_step: u8,
    _pad: u16,
}

const _: () = assert!(size_of::<SkewRun>() == 12 && align_of::<SkewRun>() == 4);

/// Sparse piecewise-linear UTF-8 <-> original byte-offset map (0 B for native UTF-8 without BOM).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OffsetMap {
    runs: Vec<SkewRun>,
    utf8_len: usize,
    orig_len: usize,
}

impl OffsetMap {
    /// Identity map for native UTF-8 without BOM (zero heap allocation).
    #[inline]
    #[must_use]
    pub const fn identity(len: usize) -> Self {
        Self {
            runs: Vec::new(),
            utf8_len: len,
            orig_len: len,
        }
    }

    /// Returns `true` when UTF-8 offsets equal original byte offsets identically.
    #[inline]
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.runs.is_empty() && self.utf8_len == self.orig_len
    }

    /// Number of skew runs stored (`0` for native UTF-8 without BOM).
    #[inline]
    #[must_use]
    pub fn run_count(&self) -> usize {
        self.runs.len()
    }

    fn map_offset(&self, pos: usize, utf8_to_orig: bool) -> usize {
        let (src_len, dst_len) = if utf8_to_orig {
            (self.utf8_len, self.orig_len)
        } else {
            (self.orig_len, self.utf8_len)
        };
        if pos >= src_len {
            return dst_len;
        }
        if self.runs.is_empty() {
            return if self.utf8_len == self.orig_len {
                pos
            } else {
                0
            };
        }
        if !utf8_to_orig && pos < self.runs[0].orig_offset as usize {
            return 0;
        }
        let key = |r: &SkewRun| if utf8_to_orig { r.utf8_offset } else { r.orig_offset } as usize;
        let r = self.runs[self.runs.partition_point(|r| key(r) <= pos) - 1];
        let (s_off, d_off, s_step, d_step) = if utf8_to_orig {
            (r.utf8_offset, r.orig_offset, r.utf8_step, r.orig_step)
        } else {
            (r.orig_offset, r.utf8_offset, r.orig_step, r.utf8_step)
        };
        (d_off as usize) + ((pos - s_off as usize) / s_step as usize) * d_step as usize
    }

    /// Maps a normalized UTF-8 offset to the original encoded byte offset.
    #[inline]
    #[must_use]
    pub fn utf8_offset_to_orig(&self, utf8_offset: usize) -> usize {
        self.map_offset(utf8_offset, true)
    }

    /// Maps a normalized UTF-8 byte range to the original encoded byte range.
    #[inline]
    #[must_use]
    pub fn utf8_range_to_orig(&self, range: Range<usize>) -> Range<usize> {
        self.utf8_offset_to_orig(range.start)..self.utf8_offset_to_orig(range.end)
    }

    /// Maps an original encoded byte offset back to the normalized UTF-8 offset.
    #[inline]
    #[must_use]
    pub fn orig_offset_to_utf8(&self, orig_offset: usize) -> usize {
        self.map_offset(orig_offset, false)
    }

    /// Maps an original encoded byte range back to the normalized UTF-8 byte range.
    #[inline]
    #[must_use]
    pub fn orig_range_to_utf8(&self, range: Range<usize>) -> Range<usize> {
        self.orig_offset_to_utf8(range.start)..self.orig_offset_to_utf8(range.end)
    }
}

/// Immutable epoch-0 UTF-8 source bytes paired with original encoding and [`OffsetMap`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceBuf {
    bytes: Vec<u8>,
    encoding: SourceEncoding,
    offset_map: OffsetMap,
}

impl SourceBuf {
    /// Wraps UTF-8 bytes without BOM using a zero-allocation identity [`OffsetMap`].
    pub fn from_utf8(bytes: Vec<u8>) -> Result<Self, CstLimitError> {
        if bytes.len() > u32::MAX as usize {
            return Err(CstLimitError::SourceTooLarge);
        }
        core::str::from_utf8(&bytes).map_err(|_| CstLimitError::InvalidUtf8)?;
        let len = bytes.len();
        Ok(Self {
            bytes,
            encoding: SourceEncoding::Utf8 { has_bom: false },
            offset_map: OffsetMap::identity(len),
        })
    }

    /// Infers [`SourceEncoding`] from leading BOM bytes (defaults to UTF-8 without BOM).
    #[inline]
    #[must_use]
    pub fn detect_encoding(raw: &[u8]) -> SourceEncoding {
        if raw.starts_with(&[0xEF, 0xBB, 0xBF]) {
            SourceEncoding::Utf8 { has_bom: true }
        } else if raw.starts_with(&[0xFF, 0xFE]) {
            SourceEncoding::Utf16Le { has_bom: true }
        } else if raw.starts_with(&[0xFE, 0xFF]) {
            SourceEncoding::Utf16Be { has_bom: true }
        } else {
            SourceEncoding::Utf8 { has_bom: false }
        }
    }

    /// Decodes `raw` bytes in `encoding` into normalized UTF-8 and builds its [`OffsetMap`].
    pub fn from_encoded(raw: &[u8], encoding: SourceEncoding) -> Result<Self, CstLimitError> {
        if raw.len() > u32::MAX as usize {
            return Err(CstLimitError::SourceTooLarge);
        }
        match encoding {
            SourceEncoding::Utf8 { has_bom: false } => Self::from_utf8(raw.to_vec()),
            SourceEncoding::Utf8 { has_bom: true } => {
                let bom = if raw.starts_with(&[0xEF, 0xBB, 0xBF]) {
                    3
                } else {
                    0
                };
                let body = &raw[bom..];
                core::str::from_utf8(body).map_err(|_| CstLimitError::InvalidUtf8)?;
                let mut runs = Vec::new();
                if bom > 0 && !body.is_empty() {
                    runs.push(SkewRun {
                        utf8_offset: 0,
                        orig_offset: bom as u32,
                        utf8_step: 1,
                        orig_step: 1,
                        _pad: 0,
                    });
                }
                Ok(Self {
                    bytes: body.to_vec(),
                    encoding: SourceEncoding::Utf8 { has_bom: bom > 0 },
                    offset_map: OffsetMap {
                        runs,
                        utf8_len: body.len(),
                        orig_len: raw.len(),
                    },
                })
            }
            SourceEncoding::Utf16Le { has_bom } | SourceEncoding::Utf16Be { has_bom } => {
                decode_utf16(
                    raw,
                    matches!(encoding, SourceEncoding::Utf16Le { .. }),
                    has_bom,
                )
            }
        }
    }

    /// Re-encodes normalized UTF-8 bytes into `encoding`, prepending a BOM when `has_bom` is set.
    pub fn encode_from_utf8(
        utf8: &[u8],
        encoding: SourceEncoding,
    ) -> Result<Vec<u8>, CstLimitError> {
        let s = core::str::from_utf8(utf8).map_err(|_| CstLimitError::InvalidUtf8)?;
        match encoding {
            SourceEncoding::Utf8 { has_bom: false } => Ok(utf8.to_vec()),
            SourceEncoding::Utf8 { has_bom: true } => {
                let mut out = Vec::with_capacity(utf8.len() + 3);
                out.extend_from_slice(&[0xEF, 0xBB, 0xBF]);
                out.extend_from_slice(utf8);
                Ok(out)
            }
            SourceEncoding::Utf16Le { has_bom } | SourceEncoding::Utf16Be { has_bom } => {
                let is_le = matches!(encoding, SourceEncoding::Utf16Le { .. });
                let mut out = Vec::with_capacity(utf8.len() * 2 + if has_bom { 2 } else { 0 });
                if has_bom {
                    out.extend_from_slice(if is_le { &[0xFF, 0xFE] } else { &[0xFE, 0xFF] });
                }
                let mut buf = [0u16; 2];
                for ch in s.chars() {
                    for u in ch.encode_utf16(&mut buf) {
                        out.extend_from_slice(&if is_le {
                            u.to_le_bytes()
                        } else {
                            u.to_be_bytes()
                        });
                    }
                }
                Ok(out)
            }
        }
    }

    crate::model::ref_getters!(
        /// Normalized epoch-0 UTF-8 bytes.
        fn as_bytes -> &[u8] = |s| &s.bytes;
        /// Normalized epoch-0 source string.
        fn as_str -> &str = |s| core::str::from_utf8(&s.bytes).unwrap_or("");
        /// Original source encoding.
        fn encoding -> SourceEncoding = |s| s.encoding;
        /// Sparse UTF-8 <-> original byte-offset map.
        fn offset_map -> &OffsetMap = |s| &s.offset_map;
        /// Length in normalized UTF-8 bytes.
        fn len -> usize = |s| s.bytes.len();
        /// Returns `true` when empty.
        fn is_empty -> bool = |s| s.bytes.is_empty();
    );

    /// Slices a non-synthetic [`SpanRef`] from the source bytes.
    #[inline]
    #[must_use]
    pub fn slice(&self, span: SpanRef) -> Option<&[u8]> {
        (!span.is_synth())
            .then(|| self.bytes.get(span.range()))
            .flatten()
    }
}

fn decode_utf16(raw: &[u8], is_le: bool, has_bom: bool) -> Result<SourceBuf, CstLimitError> {
    if !raw.len().is_multiple_of(2) {
        return Err(CstLimitError::InvalidUtf16);
    }
    let bom = if is_le { [0xFF, 0xFE] } else { [0xFE, 0xFF] };
    let actual_bom = has_bom && raw.starts_with(&bom);
    let mut orig_pos = if actual_bom { 2 } else { 0 };
    let (pairs, _) = raw[orig_pos..].as_chunks::<2>();
    let units = pairs.iter().map(|&b| {
        if is_le {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        }
    });

    let (mut utf8, mut runs, mut cbuf) = (
        Vec::with_capacity(pairs.len()),
        Vec::<SkewRun>::new(),
        [0u8; 4],
    );
    for decoded in core::char::decode_utf16(units) {
        let ch = decoded.map_err(|_| CstLimitError::InvalidUtf16)?;
        let enc = ch.encode_utf8(&mut cbuf);
        let (u_len, o_len, utf8_pos) = (enc.len() as u8, (ch.len_utf16() * 2) as u8, utf8.len());
        if utf8_pos + enc.len() > u32::MAX as usize {
            return Err(CstLimitError::SourceTooLarge);
        }
        if !runs
            .last()
            .is_some_and(|r| r.utf8_step == u_len && r.orig_step == o_len)
        {
            runs.push(SkewRun {
                utf8_offset: utf8_pos as u32,
                orig_offset: orig_pos as u32,
                utf8_step: u_len,
                orig_step: o_len,
                _pad: 0,
            });
        }
        utf8.extend_from_slice(enc.as_bytes());
        orig_pos += o_len as usize;
    }

    let encoding = if is_le {
        SourceEncoding::Utf16Le {
            has_bom: actual_bom,
        }
    } else {
        SourceEncoding::Utf16Be {
            has_bom: actual_bom,
        }
    };

    Ok(SourceBuf {
        offset_map: OffsetMap {
            runs,
            utf8_len: utf8.len(),
            orig_len: raw.len(),
        },
        bytes: utf8,
        encoding,
    })
}

/// Append-only byte arena storing synthesized token and trivia bytes from edits.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SyntheticArena {
    bytes: Vec<u8>,
}

impl SyntheticArena {
    /// Creates an empty arena with zero heap allocations.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self { bytes: Vec::new() }
    }

    /// Appends `data` and returns a checked synthetic [`SpanRef`].
    pub fn push(&mut self, data: &[u8]) -> Result<SpanRef, CstLimitError> {
        let span = SpanRef::synth(self.bytes.len(), data.len())?;
        self.bytes.extend_from_slice(data);
        Ok(span)
    }

    /// Appends a UTF-8 `&str` and returns its synthetic [`SpanRef`].
    #[inline]
    pub fn push_str(&mut self, s: &str) -> Result<SpanRef, CstLimitError> {
        self.push(s.as_bytes())
    }

    /// Resolves a synthetic [`SpanRef`].
    #[inline]
    #[must_use]
    pub fn slice(&self, span: SpanRef) -> Option<&[u8]> {
        span.is_synth()
            .then(|| self.bytes.get(span.range()))
            .flatten()
    }

    crate::model::ref_getters!(
        /// Backing byte slice.
        fn as_bytes -> &[u8] = |s| &s.bytes;
        /// Total bytes accumulated.
        fn len -> usize = |s| s.bytes.len();
        /// Returns `true` when empty.
        fn is_empty -> bool = |s| s.bytes.is_empty();
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn span_ref_bit_packing_and_limits() {
        let empty = SpanRef::source(0, 0).expect("empty");
        assert!(!empty.is_synth() && empty.offset() == 0 && empty.is_empty());

        let max_tok = SpanRef::synth(1024, SpanRef::MAX_LEN).expect("max scalar len");
        assert!(max_tok.is_synth() && max_tok.offset() == 1024);
        assert_eq!(max_tok.len(), SpanRef::MAX_LEN as u32);

        assert_eq!(
            SpanRef::try_from((false, 0, SpanRef::MAX_LEN + 1)),
            Err(CstLimitError::TokenTooLarge)
        );
        assert_eq!(
            SpanRef::source(u32::MAX as usize, 1),
            Err(CstLimitError::SourceTooLarge)
        );
        assert_eq!(
            SpanRef::synth(u32::MAX as usize, 1),
            Err(CstLimitError::SyntheticArenaTooLarge)
        );
    }

    #[test]
    fn offset_map_utf8_identity_is_zero_alloc() {
        let src = SourceBuf::from_utf8(b"{\"k\": \"hello\"}".to_vec()).expect("utf8");
        assert!(src.offset_map().is_identity());
        assert_eq!(src.offset_map().run_count(), 0);
        assert_eq!(src.offset_map().utf8_range_to_orig(2..5), 2..5);
        assert_eq!(src.offset_map().orig_range_to_utf8(2..5), 2..5);
    }

    #[test]
    fn offset_map_utf16_le_be_bom_and_surrogate_round_trip() {
        let text = "{\"a\":\"café\",\"b\":\"😀中!\"}";
        for encoding in [
            SourceEncoding::Utf16Le { has_bom: true },
            SourceEncoding::Utf16Le { has_bom: false },
            SourceEncoding::Utf16Be { has_bom: true },
            SourceEncoding::Utf16Be { has_bom: false },
            SourceEncoding::Utf8 { has_bom: true },
        ] {
            let encoded = SourceBuf::encode_from_utf8(text.as_bytes(), encoding).expect("encode");
            let buf = SourceBuf::from_encoded(&encoded, encoding).expect("decode");
            assert_eq!(buf.as_str(), text);
            assert_eq!(
                SourceBuf::encode_from_utf8(buf.as_bytes(), encoding).expect("reenc"),
                encoded
            );

            let map = buf.offset_map();
            for (u_pos, ch) in text.char_indices() {
                let u_end = u_pos + ch.len_utf8();
                let o_range = map.utf8_range_to_orig(u_pos..u_end);
                let expected = match encoding {
                    SourceEncoding::Utf8 { .. } => ch.len_utf8(),
                    SourceEncoding::Utf16Le { .. } | SourceEncoding::Utf16Be { .. } => {
                        ch.len_utf16() * 2
                    }
                };
                assert_eq!(o_range.end - o_range.start, expected);
                assert_eq!(map.orig_range_to_utf8(o_range), u_pos..u_end);
            }
            assert_eq!(map.utf8_offset_to_orig(text.len()), encoded.len());
            assert_eq!(map.orig_offset_to_utf8(encoded.len()), text.len());
        }

        assert_eq!(
            SourceBuf::from_encoded(
                &[0xFF, 0xFE, 0x61],
                SourceEncoding::Utf16Le { has_bom: true }
            ),
            Err(CstLimitError::InvalidUtf16)
        );
        assert_eq!(
            SourceBuf::from_encoded(&[0x00, 0xD8], SourceEncoding::Utf16Le { has_bom: false }),
            Err(CstLimitError::InvalidUtf16)
        );
    }

    #[test]
    fn offset_map_bom_only_and_bomless_utf16_normalization() {
        for (raw, enc, bom_len) in [
            (
                &[0xEF, 0xBB, 0xBF][..],
                SourceEncoding::Utf8 { has_bom: true },
                3usize,
            ),
            (
                &[0xFF, 0xFE][..],
                SourceEncoding::Utf16Le { has_bom: true },
                2usize,
            ),
            (
                &[0xFE, 0xFF][..],
                SourceEncoding::Utf16Be { has_bom: true },
                2usize,
            ),
        ] {
            let buf = SourceBuf::from_encoded(raw, enc).expect("bom-only");
            assert!(buf.is_empty());
            assert_eq!(buf.encoding(), enc);
            let map = buf.offset_map();
            assert_eq!(map.utf8_offset_to_orig(0), bom_len);
            for p in 0..=bom_len {
                assert_eq!(map.orig_offset_to_utf8(p), 0);
            }
        }

        // BOM-less UTF-16 passed with `has_bom: true` normalizes `has_bom` to `false`.
        let le_raw = SourceBuf::encode_from_utf8(b"hi", SourceEncoding::Utf16Le { has_bom: false })
            .expect("le");
        let le_buf =
            SourceBuf::from_encoded(&le_raw, SourceEncoding::Utf16Le { has_bom: true }).unwrap();
        assert_eq!(
            le_buf.encoding(),
            SourceEncoding::Utf16Le { has_bom: false }
        );
        assert_eq!(
            SourceBuf::encode_from_utf8(le_buf.as_bytes(), le_buf.encoding()).unwrap(),
            le_raw
        );

        let be_raw = SourceBuf::encode_from_utf8(b"hi", SourceEncoding::Utf16Be { has_bom: false })
            .expect("be");
        let be_buf =
            SourceBuf::from_encoded(&be_raw, SourceEncoding::Utf16Be { has_bom: true }).unwrap();
        assert_eq!(
            be_buf.encoding(),
            SourceEncoding::Utf16Be { has_bom: false }
        );
        assert_eq!(
            SourceBuf::encode_from_utf8(be_buf.as_bytes(), be_buf.encoding()).unwrap(),
            be_raw
        );
    }
}
