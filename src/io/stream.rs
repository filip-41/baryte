//! Pull-based constant-RAM chunked text transcoding (`no_std + alloc`, `#![forbid(unsafe_code)]`).
//!
//! Incrementally transcodes UTF-8, UTF-16 LE/BE, UTF-32 LE/BE, and Windows-1252 (CP1252) streams
//! into valid UTF-8 across arbitrary chunk boundaries (including 1-byte chunks splitting BOMs,
//! multi-byte UTF-8 sequences, UTF-16 surrogate pairs, and 4-byte UTF-32 code units).

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::host::{ByteRead, IoError};

/// WHATWG Encoding Standard Windows-1252 (CP1252) mapping for bytes `0x80..=0x9F`.
const CP1252_80_9F: [char; 32] = [
    '\u{20AC}', '\u{0081}', '\u{201A}', '\u{0192}', '\u{201E}', '\u{2026}', '\u{2020}', '\u{2021}',
    '\u{02C6}', '\u{2030}', '\u{0160}', '\u{2039}', '\u{0152}', '\u{008D}', '\u{017D}', '\u{008F}',
    '\u{0090}', '\u{2018}', '\u{2019}', '\u{201C}', '\u{201D}', '\u{2022}', '\u{2013}', '\u{2014}',
    '\u{02DC}', '\u{2122}', '\u{0161}', '\u{203A}', '\u{0153}', '\u{009D}', '\u{017E}', '\u{0178}',
];

/// Input text encoding supported by [`ChunkTranscoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TextEncoding {
    /// Detect encoding from leading BOM (`UTF-32 BE/LE`, `UTF-8`, `UTF-16 LE/BE`), defaulting to
    /// UTF-8 when no BOM is present.
    #[default]
    Auto,
    /// UTF-8 (with optional leading `EF BB BF` BOM).
    Utf8,
    /// Little-endian UTF-16 (with optional leading `FF FE` BOM).
    Utf16Le,
    /// Big-endian UTF-16 (with optional leading `FE FF` BOM).
    Utf16Be,
    /// Little-endian UTF-32 (with optional leading `FF FE 00 00` BOM).
    Utf32Le,
    /// Big-endian UTF-32 (with optional leading `00 00 FE FF` BOM).
    Utf32Be,
    /// Windows-1252 (CP1252) single-byte superset of ISO-8859-1.
    Windows1252,
}

/// Handling policy for malformed byte sequences or unpaired UTF-16 surrogates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TranscodePolicy {
    /// Reject malformed sequences, invalid Unicode scalar values, and truncated code units.
    #[default]
    Strict,
    /// Replace invalid sequences, unpaired surrogates, and truncated trailing bytes with U+FFFD.
    Lossy,
}

/// Error returned by [`ChunkTranscoder`] or [`TranscodingReader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TranscodeError {
    /// Input contained an invalid UTF-8 byte sequence.
    InvalidUtf8,
    /// UTF-16 input contained an unpaired high or low surrogate code unit.
    UnpairedSurrogate,
    /// UTF-32 input contained a surrogate or value above `U+10FFFF`.
    InvalidCodePoint,
    /// Stream ended mid-character or mid-code-unit.
    TruncatedSequence,
    /// Underlying host [`ByteRead`] I/O failure.
    Io(IoError),
}

impl fmt::Display for TranscodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidUtf8 => f.write_str("invalid UTF-8 byte sequence"),
            Self::UnpairedSurrogate => f.write_str("unpaired UTF-16 surrogate code unit"),
            Self::InvalidCodePoint => f.write_str("invalid Unicode scalar value"),
            Self::TruncatedSequence => f.write_str("truncated character sequence at EOF"),
            Self::Io(e) => write!(f, "transcoding I/O error: {e}"),
        }
    }
}

impl core::error::Error for TranscodeError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<IoError> for TranscodeError {
    #[inline]
    fn from(err: IoError) -> Self {
        Self::Io(err)
    }
}

#[inline]
fn push_char(ch: char, out: &mut Vec<u8>) {
    let mut buf = [0u8; 4];
    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
}

#[inline]
const fn utf8_seq_len(first: u8) -> usize {
    match first {
        0x00..=0x7F => 1,
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => 0,
    }
}

/// Constant-RAM incremental chunk transcoder producing valid UTF-8 from UTF-8, UTF-16 LE/BE,
/// UTF-32 LE/BE, or Windows-1252 streams.
#[derive(Debug, Clone)]
pub struct ChunkTranscoder {
    requested: TextEncoding,
    resolved: Option<TextEncoding>,
    strip_bom: bool,
    policy: TranscodePolicy,
    bom_buf: [u8; 4],
    bom_len: u8,
    bom_done: bool,
    pending: [u8; 4],
    pending_len: u8,
    high_surrogate: Option<u16>,
    finished: bool,
}

impl ChunkTranscoder {
    /// Creates a new [`ChunkTranscoder`] for `encoding` with BOM stripping enabled and
    /// [`TranscodePolicy::Strict`].
    #[inline]
    #[must_use]
    pub const fn new(encoding: TextEncoding) -> Self {
        let bom_done = matches!(encoding, TextEncoding::Windows1252);
        let resolved = match encoding {
            TextEncoding::Auto => None,
            other => Some(other),
        };
        Self {
            requested: encoding,
            resolved,
            strip_bom: true,
            policy: TranscodePolicy::Strict,
            bom_buf: [0; 4],
            bom_len: 0,
            bom_done,
            pending: [0; 4],
            pending_len: 0,
            high_surrogate: None,
            finished: false,
        }
    }

    /// Configures whether a leading BOM matching the encoding is stripped (default `true`).
    #[inline]
    #[must_use]
    pub const fn with_strip_bom(mut self, strip_bom: bool) -> Self {
        self.strip_bom = strip_bom;
        if !strip_bom && !matches!(self.requested, TextEncoding::Auto) {
            self.bom_done = true;
        }
        self
    }

    /// Configures error vs replacement-character handling for invalid input sequences.
    #[inline]
    #[must_use]
    pub const fn with_policy(mut self, policy: TranscodePolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Returns the resolved concrete encoding once BOM detection has completed.
    #[inline]
    #[must_use]
    pub const fn detected_encoding(&self) -> Option<TextEncoding> {
        self.resolved
    }

    /// Transcodes `input` incrementally, appending valid UTF-8 bytes to `out` and returning the
    /// number of UTF-8 bytes appended during this call.
    pub fn push_chunk(
        &mut self,
        mut input: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<usize, TranscodeError> {
        let before = out.len();
        if input.is_empty() {
            return Ok(0);
        }
        if !self.bom_done {
            input = self.feed_bom_probe(input, out)?;
            if !self.bom_done || input.is_empty() {
                return Ok(out.len() - before);
            }
        }
        self.transcode_resolved(input, out)?;
        Ok(out.len() - before)
    }

    /// Finalizes the stream at EOF, flushing any buffered BOM probe bytes and checking for
    /// truncated sequences or dangling UTF-16 high surrogates.
    pub fn finish(&mut self, out: &mut Vec<u8>) -> Result<usize, TranscodeError> {
        if self.finished {
            return Ok(0);
        }
        self.finished = true;
        let before = out.len();
        if !self.bom_done {
            self.finalize_bom_probe(out)?;
        }
        if let Some(_hi) = self.high_surrogate.take() {
            match self.policy {
                TranscodePolicy::Strict => return Err(TranscodeError::UnpairedSurrogate),
                TranscodePolicy::Lossy => push_char('\u{FFFD}', out),
            }
        }
        if self.pending_len > 0 {
            self.pending_len = 0;
            match self.policy {
                TranscodePolicy::Strict => return Err(TranscodeError::TruncatedSequence),
                TranscodePolicy::Lossy => push_char('\u{FFFD}', out),
            }
        }
        Ok(out.len() - before)
    }

    fn feed_bom_probe<'a>(
        &mut self,
        input: &'a [u8],
        out: &mut Vec<u8>,
    ) -> Result<&'a [u8], TranscodeError> {
        let target: &[u8] = match self.requested {
            TextEncoding::Auto => return self.feed_auto_bom(input, out),
            TextEncoding::Utf8 => &[0xEF, 0xBB, 0xBF],
            TextEncoding::Utf16Le => &[0xFF, 0xFE],
            TextEncoding::Utf16Be => &[0xFE, 0xFF],
            TextEncoding::Utf32Le => &[0xFF, 0xFE, 0x00, 0x00],
            TextEncoding::Utf32Be => &[0x00, 0x00, 0xFE, 0xFF],
            TextEncoding::Windows1252 => {
                self.bom_done = true;
                return Ok(input);
            }
        };
        let mut idx = 0usize;
        while (self.bom_len as usize) < target.len() && idx < input.len() {
            let b = input[idx];
            if b == target[self.bom_len as usize] {
                self.bom_buf[self.bom_len as usize] = b;
                self.bom_len += 1;
                idx += 1;
                if self.bom_len as usize == target.len() {
                    self.bom_done = true;
                    self.bom_len = 0;
                    return Ok(&input[idx..]);
                }
            } else {
                // Mismatch: replay buffered prefix bytes and continue with remaining input.
                self.bom_done = true;
                let n = self.bom_len as usize;
                let saved = self.bom_buf;
                self.bom_len = 0;
                self.transcode_resolved(&saved[..n], out)?;
                return Ok(&input[idx..]);
            }
        }
        Ok(&input[idx..])
    }

    fn feed_auto_bom<'a>(
        &mut self,
        input: &'a [u8],
        out: &mut Vec<u8>,
    ) -> Result<&'a [u8], TranscodeError> {
        let mut idx = 0usize;
        while idx < input.len() && (self.bom_len as usize) < 4 {
            let pos = self.bom_len as usize;
            self.bom_buf[pos] = input[idx];
            self.bom_len += 1;
            idx += 1;
            let buf = &self.bom_buf[..self.bom_len as usize];
            if !could_be_longer_bom(buf) {
                self.resolve_auto_buf(out)?;
                return Ok(&input[idx..]);
            }
        }
        if self.bom_len == 4 {
            self.resolve_auto_buf(out)?;
        }
        Ok(&input[idx..])
    }

    fn finalize_bom_probe(&mut self, out: &mut Vec<u8>) -> Result<(), TranscodeError> {
        self.bom_done = true;
        if self.requested == TextEncoding::Auto {
            return self.resolve_auto_buf(out);
        }
        let n = self.bom_len as usize;
        self.bom_len = 0;
        if n > 0 {
            let saved = self.bom_buf;
            self.transcode_resolved(&saved[..n], out)?;
        }
        Ok(())
    }

    fn resolve_auto_buf(&mut self, out: &mut Vec<u8>) -> Result<(), TranscodeError> {
        self.bom_done = true;
        let n = self.bom_len as usize;
        let saved = self.bom_buf;
        self.bom_len = 0;
        let slice = &saved[..n];
        let (enc, bom_bytes) = if slice == [0x00, 0x00, 0xFE, 0xFF] {
            (TextEncoding::Utf32Be, 4)
        } else if slice == [0xFF, 0xFE, 0x00, 0x00] {
            (TextEncoding::Utf32Le, 4)
        } else if slice.starts_with(&[0xEF, 0xBB, 0xBF]) {
            (TextEncoding::Utf8, 3)
        } else if slice.starts_with(&[0xFF, 0xFE]) {
            (TextEncoding::Utf16Le, 2)
        } else if slice.starts_with(&[0xFE, 0xFF]) {
            (TextEncoding::Utf16Be, 2)
        } else {
            (TextEncoding::Utf8, 0)
        };
        self.resolved = Some(enc);
        let start = if self.strip_bom { bom_bytes } else { 0 };
        if start < n {
            self.transcode_resolved(&slice[start..], out)?;
        }
        Ok(())
    }

    fn transcode_resolved(
        &mut self,
        input: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), TranscodeError> {
        match self.resolved.unwrap_or(TextEncoding::Utf8) {
            TextEncoding::Utf8 | TextEncoding::Auto => self.transcode_utf8(input, out),
            TextEncoding::Utf16Le => self.transcode_utf16(input, false, out),
            TextEncoding::Utf16Be => self.transcode_utf16(input, true, out),
            TextEncoding::Utf32Le => self.transcode_utf32(input, false, out),
            TextEncoding::Utf32Be => self.transcode_utf32(input, true, out),
            TextEncoding::Windows1252 => {
                transcode_cp1252(input, out);
                Ok(())
            }
        }
    }

    fn transcode_utf8(
        &mut self,
        mut input: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<(), TranscodeError> {
        // Complete any split multi-byte sequence from the previous chunk first.
        if self.pending_len > 0 {
            let expected = utf8_seq_len(self.pending[0]);
            while (self.pending_len as usize) < expected && !input.is_empty() {
                if (input[0] & 0xC0) != 0x80 {
                    // Invalid continuation byte: flush pending as invalid and resume at input[0].
                    self.pending_len = 0;
                    match self.policy {
                        TranscodePolicy::Strict => return Err(TranscodeError::InvalidUtf8),
                        TranscodePolicy::Lossy => push_char('\u{FFFD}', out),
                    }
                    break;
                }
                self.pending[self.pending_len as usize] = input[0];
                self.pending_len += 1;
                input = &input[1..];
            }
            if self.pending_len > 0 && (self.pending_len as usize) == expected {
                let seq = &self.pending[..expected];
                if core::str::from_utf8(seq).is_ok() {
                    out.extend_from_slice(seq);
                } else {
                    match self.policy {
                        TranscodePolicy::Strict => {
                            self.pending_len = 0;
                            return Err(TranscodeError::InvalidUtf8);
                        }
                        TranscodePolicy::Lossy => push_char('\u{FFFD}', out),
                    }
                }
                self.pending_len = 0;
            }
            if input.is_empty() {
                return Ok(());
            }
        }

        // Fast path over contiguous valid UTF-8 runs.
        while !input.is_empty() {
            match core::str::from_utf8(input) {
                Ok(valid) => {
                    out.extend_from_slice(valid.as_bytes());
                    return Ok(());
                }
                Err(err) => {
                    let valid_len = err.valid_up_to();
                    if valid_len > 0 {
                        out.extend_from_slice(&input[..valid_len]);
                    }
                    let rest = &input[valid_len..];
                    match err.error_len() {
                        None => {
                            // Valid incomplete UTF-8 prefix at end of chunk (`1..=3` bytes).
                            let n = rest.len();
                            self.pending[..n].copy_from_slice(rest);
                            self.pending_len = n as u8;
                            return Ok(());
                        }
                        Some(bad_len) => match self.policy {
                            TranscodePolicy::Strict => return Err(TranscodeError::InvalidUtf8),
                            TranscodePolicy::Lossy => {
                                push_char('\u{FFFD}', out);
                                input = &rest[bad_len..];
                            }
                        },
                    }
                }
            }
        }
        Ok(())
    }

    fn transcode_utf16(
        &mut self,
        mut input: &[u8],
        be: bool,
        out: &mut Vec<u8>,
    ) -> Result<(), TranscodeError> {
        out.reserve(input.len());
        if self.pending_len == 1 {
            let unit = if be {
                u16::from_be_bytes([self.pending[0], input[0]])
            } else {
                u16::from_le_bytes([self.pending[0], input[0]])
            };
            self.pending_len = 0;
            input = &input[1..];
            self.emit_utf16_unit(unit, out)?;
        }
        let chunks = input.chunks_exact(2);
        let rem = chunks.remainder();
        for pair in chunks {
            let unit = if be {
                u16::from_be_bytes([pair[0], pair[1]])
            } else {
                u16::from_le_bytes([pair[0], pair[1]])
            };
            self.emit_utf16_unit(unit, out)?;
        }
        if let Some(&b) = rem.first() {
            self.pending[0] = b;
            self.pending_len = 1;
        }
        Ok(())
    }

    #[inline]
    fn emit_utf16_unit(&mut self, unit: u16, out: &mut Vec<u8>) -> Result<(), TranscodeError> {
        if let Some(hi) = self.high_surrogate.take() {
            if (0xDC00..=0xDFFF).contains(&unit) {
                let cp = 0x1_0000 + ((u32::from(hi - 0xD800) << 10) | u32::from(unit - 0xDC00));
                if let Some(ch) = char::from_u32(cp) {
                    push_char(ch, out);
                    return Ok(());
                }
            }
            match self.policy {
                TranscodePolicy::Strict => return Err(TranscodeError::UnpairedSurrogate),
                TranscodePolicy::Lossy => push_char('\u{FFFD}', out),
            }
            // Fall through to process `unit` normally in lossy mode.
        }
        if (0xD800..=0xDBFF).contains(&unit) {
            self.high_surrogate = Some(unit);
            Ok(())
        } else if (0xDC00..=0xDFFF).contains(&unit) {
            match self.policy {
                TranscodePolicy::Strict => Err(TranscodeError::UnpairedSurrogate),
                TranscodePolicy::Lossy => {
                    push_char('\u{FFFD}', out);
                    Ok(())
                }
            }
        } else if unit < 0x80 {
            out.push(unit as u8);
            Ok(())
        } else {
            if let Some(ch) = char::from_u32(u32::from(unit)) {
                push_char(ch, out);
            }
            Ok(())
        }
    }

    fn transcode_utf32(
        &mut self,
        mut input: &[u8],
        be: bool,
        out: &mut Vec<u8>,
    ) -> Result<(), TranscodeError> {
        if self.pending_len > 0 {
            let need = 4 - self.pending_len as usize;
            let take = need.min(input.len());
            self.pending[self.pending_len as usize..self.pending_len as usize + take]
                .copy_from_slice(&input[..take]);
            self.pending_len += take as u8;
            input = &input[take..];
            if self.pending_len < 4 {
                return Ok(());
            }
            let cp = if be {
                u32::from_be_bytes(self.pending)
            } else {
                u32::from_le_bytes(self.pending)
            };
            self.pending_len = 0;
            self.emit_utf32_scalar(cp, out)?;
        }
        let chunks = input.chunks_exact(4);
        let rem = chunks.remainder();
        for quad in chunks {
            let b: [u8; 4] = [quad[0], quad[1], quad[2], quad[3]];
            let cp = if be {
                u32::from_be_bytes(b)
            } else {
                u32::from_le_bytes(b)
            };
            self.emit_utf32_scalar(cp, out)?;
        }
        if !rem.is_empty() {
            self.pending[..rem.len()].copy_from_slice(rem);
            self.pending_len = rem.len() as u8;
        }
        Ok(())
    }

    #[inline]
    fn emit_utf32_scalar(&self, cp: u32, out: &mut Vec<u8>) -> Result<(), TranscodeError> {
        if cp < 0x80 {
            out.push(cp as u8);
            Ok(())
        } else if let Some(ch) = char::from_u32(cp) {
            push_char(ch, out);
            Ok(())
        } else {
            match self.policy {
                TranscodePolicy::Strict => Err(TranscodeError::InvalidCodePoint),
                TranscodePolicy::Lossy => {
                    push_char('\u{FFFD}', out);
                    Ok(())
                }
            }
        }
    }
}

#[inline]
fn could_be_longer_bom(buf: &[u8]) -> bool {
    matches!(
        buf,
        [0xEF]
            | [0xEF, 0xBB]
            | [0xFF]
            | [0xFF, 0xFE]
            | [0xFF, 0xFE, 0x00]
            | [0xFE]
            | [0x00]
            | [0x00, 0x00]
            | [0x00, 0x00, 0xFE]
    )
}

fn transcode_cp1252(input: &[u8], out: &mut Vec<u8>) {
    let mut start = 0usize;
    for (i, &b) in input.iter().enumerate() {
        if b < 0x80 {
            continue;
        }
        if start < i {
            out.extend_from_slice(&input[start..i]);
        }
        if b < 0xA0 {
            push_char(CP1252_80_9F[(b - 0x80) as usize], out);
        } else {
            out.push(0xC0 | (b >> 6));
            out.push(0x80 | (b & 0x3F));
        }
        start = i + 1;
    }
    if start < input.len() {
        out.extend_from_slice(&input[start..]);
    }
}

/// Convenience helper transcoding an entire byte slice into UTF-8 using [`ChunkTranscoder`].
pub fn transcode_all(encoding: TextEncoding, input: &[u8]) -> Result<Vec<u8>, TranscodeError> {
    let mut tx = ChunkTranscoder::new(encoding);
    let mut out = Vec::with_capacity(input.len());
    tx.push_chunk(input, &mut out)?;
    tx.finish(&mut out)?;
    Ok(out)
}

/// Pull-based constant-RAM [`ByteRead`] adapter that reads raw chunks from `R` and yields valid
/// UTF-8 chunks via [`ChunkTranscoder`].
#[derive(Debug)]
pub struct TranscodingReader<R> {
    inner: R,
    transcoder: ChunkTranscoder,
    in_buf: Vec<u8>,
    out_buf: Vec<u8>,
    out_pos: usize,
    eof: bool,
}

impl<R: ByteRead> TranscodingReader<R> {
    /// Creates a new [`TranscodingReader`] with a 4 KiB internal input chunk buffer.
    #[must_use]
    pub fn new(inner: R, encoding: TextEncoding) -> Self {
        Self::with_chunk_size(inner, ChunkTranscoder::new(encoding), 4096)
    }

    /// Creates a new [`TranscodingReader`] using a custom [`ChunkTranscoder`] and fixed input
    /// buffer size (clamped to `>= 1`).
    #[must_use]
    pub fn with_chunk_size(inner: R, transcoder: ChunkTranscoder, chunk_size: usize) -> Self {
        let sz = chunk_size.max(1);
        Self {
            inner,
            transcoder,
            in_buf: vec![0u8; sz],
            out_buf: Vec::with_capacity(sz.saturating_mul(2).min(16 * 1024)),
            out_pos: 0,
            eof: false,
        }
    }

    /// Returns the resolved [`TextEncoding`] once detected.
    #[inline]
    #[must_use]
    pub const fn detected_encoding(&self) -> Option<TextEncoding> {
        self.transcoder.detected_encoding()
    }

    /// Consumes this adapter and returns the underlying reader.
    #[inline]
    #[must_use]
    pub fn into_inner(self) -> R {
        self.inner
    }
}

impl<R: ByteRead> ByteRead for TranscodingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> Result<usize, IoError> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            if self.out_pos < self.out_buf.len() {
                let avail = self.out_buf.len() - self.out_pos;
                let n = avail.min(buf.len());
                buf[..n].copy_from_slice(&self.out_buf[self.out_pos..self.out_pos + n]);
                self.out_pos += n;
                if self.out_pos == self.out_buf.len() {
                    self.out_buf.clear();
                    self.out_pos = 0;
                }
                return Ok(n);
            }
            if self.eof {
                return Ok(0);
            }
            self.out_buf.clear();
            self.out_pos = 0;
            let n = self.inner.read(&mut self.in_buf)?;
            if n == 0 {
                self.eof = true;
                self.transcoder
                    .finish(&mut self.out_buf)
                    .map_err(|_| IoError::Corrupt)?;
            } else {
                self.transcoder
                    .push_chunk(&self.in_buf[..n], &mut self.out_buf)
                    .map_err(|_| IoError::Corrupt)?;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_source_delegates_io() {
        let io_err = TranscodeError::Io(IoError::UnexpectedEof);
        assert!(core::error::Error::source(&io_err).is_some());
        assert!(core::error::Error::source(&TranscodeError::InvalidUtf8).is_none());
    }
}
