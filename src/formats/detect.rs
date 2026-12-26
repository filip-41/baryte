//! Non-draining multi-format binary, compression, archive, and text format sniffer
//! (`#![forbid(unsafe_code)]`, `no_std + alloc`).

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::model::format::FormatId;
use CompressionKind as Ck;
use FormatId as F;
use SniffConfidence as Sc;
use TextEncoding as Te;

/// Default initial peek buffer size (`16 KiB`).
pub const DEFAULT_PEEK_BYTES: usize = 16 * 1024;
/// Maximum peek buffer ceiling (`64 KiB`).
#[cfg(feature = "std")]
const MAX_PEEK_BYTES: usize = 64 * 1024;

/// Classification confidence tier returned by [`sniff_bytes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SniffConfidence {
    /// No known format matched.
    Unknown = 0,
    /// Weak lexical or header heuristic.
    Low = 1,
    /// Structural heuristic matched with possible ambiguity.
    Medium = 2,
    /// Strong unambiguous structural match.
    High = 3,
    /// Exact magic-byte + structural header confirmation.
    Definite = 4,
}

/// Outer transport compression wrapper detected on a stream prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CompressionKind {
    /// No outer compression wrapper detected.
    #[default]
    None,
    /// RFC 1952 Gzip (`1F 8B 08`).
    Gzip,
    /// RFC 8878 Zstandard (`28 B5 2F FD`).
    Zstd,
    /// LZ4 Frame (`04 22 4D 18`) or Legacy (`02 21 4C 18`).
    Lz4,
    /// Bzip2 (`42 5A 68 [31..39]`, `BZh1`–`BZh9`).
    Bzip2,
    /// XZ (`FD 37 7A 58 5A 00`).
    Xz,
    /// RFC 7932 Brotli bitstream (magic-less, gated last).
    Brotli,
}

/// Detected character encoding or binary payload classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TextEncoding {
    /// Clean UTF-8 without BOM.
    #[default]
    Utf8,
    /// UTF-8 preceded by `EF BB BF` BOM.
    Utf8Bom,
    /// UTF-16 Little Endian.
    Utf16Le,
    /// UTF-16 Big Endian.
    Utf16Be,
    /// UTF-32 Little Endian.
    Utf32Le,
    /// UTF-32 Big Endian.
    Utf32Be,
    /// Non-text binary stream.
    Binary,
}

/// Format detection outcome produced by [`sniff_bytes`] or [`PeekReader`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SniffResult {
    /// Primary detected structured format, or `None` if unknown / generic archive.
    pub format: Option<FormatId>,
    /// Confidence tier of the primary classification.
    pub confidence: SniffConfidence,
    /// Outer compression wrapper detected before inner format sniffing.
    pub compression: CompressionKind,
    /// Detected text encoding or binary classification.
    pub encoding: TextEncoding,
    /// `true` for generic ZIP containers (`PK\x03\x04`/`PK\x05\x06`) that are not XLSX/ODS.
    pub is_zip: bool,
    /// `true` when runner-up candidates score within ambiguity threshold (`<= 10` points).
    pub ambiguous: bool,
    /// Numeric confidence score (`0..=100`).
    pub score: u8,
    /// Runner-up candidate formats `(format, score)`.
    pub alternatives: Vec<(FormatId, u8)>,
}

fn res(format: Option<F>, confidence: Sc, compression: Ck, encoding: Te, score: u8) -> SniffResult {
    SniffResult {
        format,
        confidence,
        compression,
        encoding,
        is_zip: false,
        ambiguous: false,
        score,
        alternatives: Vec::new(),
    }
}
fn hit(f: F, c: Sc, e: Te, s: u8) -> SniffResult {
    res(Some(f), c, Ck::None, e, s)
}

/// Non-draining `std::io::Read` wrapper peeking up to `N` KiB without draining stdin/pipes and
/// replaying exact bytes verbatim before forwarding to `inner`.
#[cfg(feature = "std")]
pub struct PeekReader<R> {
    inner: R,
    buf: Vec<u8>,
    cur: usize,
    eof: bool,
    max: usize,
}

#[cfg(feature = "std")]
impl<R: std::io::Read> PeekReader<R> {
    /// Wraps `inner` with the default 16 KiB peek ceiling.
    #[must_use]
    pub fn new(inner: R) -> Self {
        Self::with_limit(inner, DEFAULT_PEEK_BYTES)
    }
    /// Wraps `inner` with a custom peek ceiling clamped to `64..=MAX_PEEK_BYTES`.
    #[must_use]
    pub fn with_limit(inner: R, max_peek: usize) -> Self {
        let max = max_peek.clamp(64, MAX_PEEK_BYTES);
        Self {
            inner,
            buf: Vec::new(),
            cur: 0,
            eof: false,
            max,
        }
    }
    /// Peeks up to `target` bytes without advancing the read cursor.
    pub fn peek(&mut self, target: usize) -> std::io::Result<&[u8]> {
        let want = target.min(self.max);
        if self.cur > 0 && self.buf.len() - self.cur < want {
            self.buf.drain(..self.cur);
            self.cur = 0;
        }
        let mut tmp = [0u8; 4096];
        while self.buf.len() - self.cur < want && !self.eof {
            let need = (want - (self.buf.len() - self.cur)).min(tmp.len());
            match self.inner.read(&mut tmp[..need]) {
                Ok(0) => self.eof = true,
                Ok(n) => self.buf.extend_from_slice(&tmp[..n]),
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(&self.buf[self.cur..])
    }
    /// Peeks without draining `inner` and classifies the stream format.
    pub fn sniff(&mut self) -> std::io::Result<SniffResult> {
        self.peek(self.max)?;
        Ok(sniff_bytes_with_eof(&self.buf[self.cur..], self.eof))
    }
    /// Consumes this wrapper and returns the inner reader.
    #[must_use]
    pub fn into_inner(self) -> R {
        self.inner
    }
}

#[cfg(feature = "std")]
impl<R: std::io::Read> std::io::Read for PeekReader<R> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        let n = (self.buf.len() - self.cur).min(out.len());
        if n == 0 {
            return if self.eof {
                Ok(0)
            } else {
                self.inner.read(out)
            };
        }
        out[..n].copy_from_slice(&self.buf[self.cur..self.cur + n]);
        self.cur += n;
        if self.cur == self.buf.len() {
            self.buf.clear();
            self.cur = 0;
        }
        Ok(n)
    }
}

/// Classifies a complete input byte slice (`eof = true`).
#[must_use]
pub fn sniff_bytes(bytes: &[u8]) -> SniffResult {
    sniff_bytes_with_eof(bytes, true)
}

/// Classifies a prefix byte slice with explicit `eof` flag (`false` for partial streaming peeks).
#[must_use]
pub fn sniff_bytes_with_eof(buf: &[u8], eof: bool) -> SniffResult {
    if buf.is_empty() {
        return res(None, Sc::Unknown, Ck::None, Te::Utf8, 0);
    }
    if let Some(f) = sniff_magic(buf, eof) {
        return hit(f, Sc::Definite, Te::Binary, 100);
    }
    if let Some(r) = sniff_comp(buf) {
        return r;
    }
    if buf.len() >= 4 && matches!(&buf[..4], b"PK\x03\x04" | b"PK\x05\x06" | b"PK\x07\x08") {
        return sniff_zip(buf);
    }
    if let Some((enc, utf8)) = detect_utf(buf, eof) {
        let mut r = classify_text(&utf8, eof);
        r.encoding = enc;
        return r;
    }
    let bom = buf.strip_prefix(&[0xEF, 0xBB, 0xBF]);
    let (tb, enc) = bom.map_or((buf, Te::Utf8), |s| (s, Te::Utf8Bom));
    let clean = match core::str::from_utf8(tb) {
        Ok(s) => Some(s),
        Err(e) if !eof && e.error_len().is_none() => {
            core::str::from_utf8(&tb[..e.valid_up_to()]).ok()
        }
        Err(_) => None,
    };
    if let Some(s) = clean
        && s.bytes()
            .all(|c| c >= 0x20 || b"\t\n\r\x0C\x1E".contains(&c))
    {
        let mut r = classify_text(s, eof);
        r.encoding = enc;
        return r;
    }
    sniff_binary(buf, eof).unwrap_or_else(|| {
        let br = looks_like_brotli(buf);
        let (cf, ck, sc) = if br {
            (Sc::Low, Ck::Brotli, 35)
        } else {
            (Sc::Unknown, Ck::None, 0)
        };
        res(None, cf, ck, Te::Binary, sc)
    })
}

fn u16le(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
fn u32le(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn ube(b: &[u8]) -> u64 {
    b.iter().fold(0u64, |a, &x| (a << 8) | u64::from(x))
}
fn tier(s: u8) -> Sc {
    if s >= 85 { Sc::High } else { Sc::Medium }
}

fn sniff_magic(b: &[u8], eof: bool) -> Option<F> {
    if b.len() >= 6 && &b[..4] == b"STYF" && b[4..6] == [1, 0] {
        return Some(F::Sty);
    }
    if b.starts_with(b"ARROW1\0\0") {
        return Some(F::ArrowIpc);
    }
    if b.len() >= 8 && b[..4] == [0xFF; 4] {
        let ml = u32le(b, 4) as i32;
        let msg = (24..=64 << 20).contains(&ml)
            && b.len() >= 16
            && (u32le(b, 8) & 3) == 0
            && u32le(b, 8) >= 4;
        if (ml == 0 && eof && b.len() == 8) || msg {
            return Some(F::ArrowIpc);
        }
    }
    let par = b.len() >= 4 && matches!(&b[..4], b"PAR1" | b"PARE");
    if par && !matches!(b.get(4), Some(b',' | b'\t' | b'\r' | b'\n')) {
        return Some(F::Parquet);
    }
    if b.starts_with(&[0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1]) {
        return Some(F::Xlsx);
    }
    (b.len() >= 4 && b[..3] == [0xD9, 0xD9, 0xF7] && ((b[3] & 31) <= 27 || (b[3] & 31) == 31))
        .then_some(F::Cbor)
}

fn sniff_comp(b: &[u8]) -> Option<SniffResult> {
    let (ck, sc) = if b.len() >= 10 && b[..3] == [0x1F, 0x8B, 8] && (b[3] & 0xE0) == 0 {
        (Ck::Gzip, 100u8)
    } else if b.len() >= 5 && b[..4] == [0x28, 0xB5, 0x2F, 0xFD] && (b[4] & 8) == 0 {
        (Ck::Zstd, 100)
    } else if b.len() >= 7 && b[..4] == [4, 0x22, 0x4D, 0x18] && (b[4] >> 6) == 1 {
        (Ck::Lz4, 100)
    } else if b.len() >= 4 && b[..4] == [2, 0x21, 0x4C, 0x18] {
        (Ck::Lz4, 90)
    } else if b.len() >= 6 && b[..6] == [0xFD, 0x37, 0x7A, 0x58, 0x5A, 0x00] {
        (Ck::Xz, 100)
    } else if b.len() >= 4
        && &b[..3] == b"BZh"
        && (b'1'..=b'9').contains(&b[3])
        && (b.len() < 10
            || &b[4..10] == b"\x31\x41\x59\x26\x53\x59"
            || &b[4..10] == b"\x17\x72\x45\x38\x50\x90")
    {
        (Ck::Bzip2, if b.len() >= 10 { 100 } else { 90 })
    } else {
        return None;
    };
    let cf = if sc == 100 { Sc::Definite } else { Sc::High };
    Some(res(None, cf, ck, Te::Binary, sc))
}

fn sniff_zip(b: &[u8]) -> SniffResult {
    let (mut zip, mut p) = (res(None, Sc::Definite, Ck::None, Te::Binary, 100), 0usize);
    zip.is_zip = true;
    while let Some(rel) = b
        .get(p..)
        .and_then(|s| s.windows(4).position(|w| w == b"PK\x03\x04"))
    {
        p += rel;
        if p + 30 > b.len() {
            break;
        }
        let (m, nl, xl) = (
            u16le(b, p + 8),
            u16le(b, p + 26) as usize,
            u16le(b, p + 28) as usize,
        );
        let (ne, ds) = (p + 30 + nl, p + 30 + nl + xl);
        if ne > b.len() {
            break;
        }
        let name = &b[p + 30..ne];
        let mut is_xlsx = name.starts_with(b"xl/");
        if !is_xlsx && name == b"[Content_Types].xml" && ds < b.len() {
            let has_ss = |d: &[u8]| d.windows(13).any(|w| w == b"spreadsheetml");
            if m == 0 {
                is_xlsx = has_ss(&b[ds..b.len().min(ds + 4096)]);
            }
            #[cfg(feature = "io-gzip")]
            if m == 8 {
                let csz = u32le(b, p + 18) as usize;
                let end = b
                    .len()
                    .min(ds.saturating_add(if csz > 0 { csz } else { 4096 }));
                let dec = miniz_oxide::inflate::decompress_to_vec_with_limit(&b[ds..end], 8192)
                    .unwrap_or_else(|e| e.output);
                is_xlsx = has_ss(&dec);
            }
        }
        if is_xlsx {
            return hit(F::Xlsx, Sc::Definite, Te::Binary, 100);
        }
        let ods_mime = b"application/vnd.oasis.opendocument.spreadsheet";
        if name == b"mimetype" && m == 0 && b.get(ds..).is_some_and(|d| d.starts_with(ods_mime)) {
            return hit(F::Ods, Sc::Definite, Te::Binary, 100);
        }
        p += 4;
    }
    zip
}

fn detect_utf(b: &[u8], eof: bool) -> Option<(Te, String)> {
    const BOMS: &[(&[u8], Te, usize, bool)] = &[
        (&[0xFF, 0xFE, 0, 0], Te::Utf32Le, 4, true),
        (&[0, 0, 0xFE, 0xFF], Te::Utf32Be, 4, false),
        (&[0xFF, 0xFE], Te::Utf16Le, 2, true),
        (&[0xFE, 0xFF], Te::Utf16Be, 2, false),
    ];
    let &(bom, enc, w, le) = BOMS.iter().find(|&&(bom, ..)| b.starts_with(bom))?;
    let sl = &b[bom.len()..];
    if sl.len() < w || (eof && (sl.len() & (w - 1)) != 0) {
        return None;
    }
    let (lim, mut o, mut i) = (sl.len().min(2048) & !(w - 1), String::new(), 0usize);
    let rd = |at| match (w, le) {
        (4, true) => u32le(sl, at),
        (2, true) => u32::from(u16le(sl, at)),
        _ => ube(&sl[at..at + w]) as u32,
    };
    while i < lim {
        let mut cp = rd(i);
        i += w;
        if w == 2 && (0xD800..=0xDFFF).contains(&cp) {
            if cp >= 0xDC00 || (i >= lim && eof && lim == sl.len()) {
                return None;
            }
            if i >= lim {
                break;
            }
            let lo = rd(i);
            i += 2;
            if !(0xDC00..=0xDFFF).contains(&lo) {
                return None;
            }
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
        }
        if cp < 0x20 && !matches!(cp, 9 | 10 | 12 | 13 | 0x1E) {
            return None;
        }
        o.push(char::from_u32(cp)?);
    }
    (!o.is_empty()).then_some((enc, o))
}

struct Bin<'a> {
    b: &'a [u8],
    p: usize,
    rem: usize,
    eof: bool,
}

impl<'a> Bin<'a> {
    fn scan(b: &'a [u8], eof: bool, f: fn(&mut Self, u8) -> Result<bool, bool>) -> Option<u8> {
        let mut s = Self {
            b,
            p: 0,
            rem: 64,
            eof,
        };
        let (mut roots, mut st, mut bare) = (0usize, false, false);
        while s.p < b.len() && s.rem > 0 {
            match f(&mut s, 16) {
                Ok(x) => (roots, st, bare) = (roots + 1, st | x, bare | !x),
                Err(true) => {
                    (roots, st) = (roots + 1, true);
                    break;
                }
                Err(false) => return None,
            }
        }
        (roots > 0 && !(roots > 1 && bare)).then_some(if st { 88 } else { 78 })
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], bool> {
        let end = self.p.checked_add(n).ok_or(false)?;
        if end > self.b.len() {
            return Err(!self.eof);
        }
        let s = &self.b[self.p..end];
        self.p = end;
        Ok(s)
    }

    fn be(&mut self, nb: usize, inl: u64) -> Result<u64, bool> {
        if nb == 0 {
            Ok(inl)
        } else {
            Ok(ube(self.take(nb)?))
        }
    }

    fn skip(&mut self, n: usize, utf8: bool) -> Result<bool, bool> {
        let start = self.p;
        match self.take(n) {
            Ok(s) if !utf8 || core::str::from_utf8(s).is_ok() => Ok(true),
            Err(true)
                if !utf8
                    || core::str::from_utf8(&self.b[start..])
                        .err()
                        .is_none_or(|e| e.error_len().is_none()) =>
            {
                Err(true)
            }
            _ => Err(false),
        }
    }

    fn kids(
        &mut self,
        count: u64,
        is_map: bool,
        dep: u8,
        f: fn(&mut Self, u8) -> Result<bool, bool>,
    ) -> Result<bool, bool> {
        let slots = if is_map {
            count.checked_mul(2).ok_or(false)?
        } else {
            count
        };
        if self.eof && slots > (self.b.len() - self.p) as u64 {
            return Err(false);
        }
        for _ in 0..slots {
            if self.rem == 0 || (!self.eof && self.p >= self.b.len()) {
                return Err(true);
            }
            f(self, dep - 1)?;
        }
        Ok(true)
    }

    fn lead(&mut self, dep: u8) -> Result<u8, bool> {
        if dep == 0 || self.rem == 0 {
            return Err(true);
        }
        self.rem -= 1;
        Ok(self.take(1)?[0])
    }

    fn cbor(&mut self, dep: u8) -> Result<bool, bool> {
        let ib = self.lead(dep)?;
        let (mt, ai) = (ib >> 5, ib & 31);
        if (28..=30).contains(&ai) || (ai == 31 && matches!(mt, 0 | 1 | 6 | 7)) {
            return Err(false);
        }
        let nb = if (24..=27).contains(&ai) {
            1 << (ai - 24)
        } else {
            0
        };
        let arg = self.be(nb, u64::from(ai))?;
        match mt {
            0 | 1 => Ok(false),
            6 => self.cbor(dep - 1).map(|_| true),
            2 | 3 if ai != 31 => self.skip(usize::try_from(arg).map_err(|_| false)?, mt == 3),
            2..=5 if ai == 31 => {
                let mut odd = false;
                while self.rem > 0 {
                    let cb = *self.b.get(self.p).ok_or(!self.eof)?;
                    if cb == 0xFF {
                        self.p += usize::from(!odd);
                        return if !odd { Ok(true) } else { Err(false) };
                    }
                    if mt <= 3 && ((cb >> 5) != mt || (cb & 31) >= 28) {
                        return Err(false);
                    }
                    self.cbor(dep - 1)?;
                    odd ^= mt == 5;
                }
                Ok(true)
            }
            4 | 5 => self.kids(arg, mt == 5, dep, Self::cbor),
            7 if !(ai == 24 && arg < 32) => Ok((25..=27).contains(&ai)),
            _ => Err(false),
        }
    }

    fn mp(&mut self, dep: u8) -> Result<bool, bool> {
        let ib = self.lead(dep)?;
        match ib {
            0xC1 => Err(false),
            0x00..=0x7F | 0xE0..=0xFF | 0xC0 | 0xC2 | 0xC3 => Ok(false),
            0xCA..=0xD3 => {
                self.take([4, 8, 1, 2, 4, 8, 1, 2, 4, 8][(ib - 0xCA) as usize])?;
                Ok(matches!(ib, 0xCA | 0xCB))
            }
            0xA0..=0xBF | 0xD9..=0xDB | 0xC4..=0xC6 => {
                let nb = match ib {
                    0xA0..=0xBF => 0,
                    0xD9 | 0xC4 => 1,
                    0xDA | 0xC5 => 2,
                    _ => 4,
                };
                let n = self.be(nb, u64::from(ib & 31))? as usize;
                self.skip(n, !matches!(ib, 0xC4..=0xC6))
            }
            0xC7..=0xC9 | 0xD4..=0xD8 => {
                let (nb, inl) = if ib >= 0xD4 {
                    (0, 1u64 << (ib - 0xD4))
                } else {
                    (1 << (ib - 0xC7), 0)
                };
                let (n, ty) = (self.be(nb, inl)? as usize, self.take(1)?[0] as i8);
                if ty == -1 && !matches!(n, 4 | 8 | 12) {
                    return Err(false);
                }
                let pay = self.take(n)?;
                let ns = match (ty, n) {
                    (-1, 8) => (ube(pay) >> 34) as u32,
                    (-1, 12) => ube(&pay[..4]) as u32,
                    _ => 0,
                };
                if ns > 999_999_999 {
                    Err(false)
                } else {
                    Ok(true)
                }
            }
            0x80..=0x9F | 0xDC..=0xDF => {
                let nb = match ib {
                    0x80..=0x9F => 0,
                    0xDC | 0xDE => 2,
                    _ => 4,
                };
                let c = self.be(nb, u64::from(ib & 15))?;
                self.kids(c, matches!(ib, 0x80..=0x8F | 0xDE | 0xDF), dep, Self::mp)
            }
        }
    }
}

fn sniff_binary(b: &[u8], eof: bool) -> Option<SniffResult> {
    match (Bin::scan(b, eof, Bin::cbor), Bin::scan(b, eof, Bin::mp)) {
        (Some(s), None) => Some(hit(F::Cbor, tier(s), Te::Binary, s)),
        (None, Some(s)) => Some(hit(F::MsgPack, tier(s), Te::Binary, s)),
        (Some(sc), Some(sm)) => {
            let amb = sc == sm;
            let (w, a) = [(F::Cbor, F::MsgPack), (F::MsgPack, F::Cbor)][usize::from(sm > sc)];
            let (cf, s1, s2) = [(Sc::High, 82, 45), (Sc::Medium, 65, 62)][usize::from(amb)];
            let mut r = hit(w, cf, Te::Binary, s1);
            (r.ambiguous, r.alternatives) = (amb, alloc::vec![(a, s2)]);
            Some(r)
        }
        _ => None,
    }
}

fn looks_like_brotli(b: &[u8]) -> bool {
    if b.len() < 4 {
        return false;
    }
    let w = u32le(b, 0);
    let (a, m) = (w & 1, (w >> 1) & 7);
    if a != 0 && m == 0 && ((w >> 4) & 7) == 1 {
        return false;
    }
    let p = if a == 0 {
        1
    } else if m > 0 {
        4
    } else {
        7
    };
    let q = p + 1 + u32::from(((w >> p) & 1) != 0);
    !(((w >> q) & 3) == 3 && ((w >> (q + 2)) & 1) != 0)
}

fn classify_text(text: &str, eof: bool) -> SniffResult {
    let t = text.trim_start_matches([' ', '\t', '\r', '\n']);
    let tb = t.as_bytes();
    if tb.is_empty() {
        return res(None, Sc::Unknown, Ck::None, Te::Utf8, 0);
    }
    if tb[0] == 0x1E
        && tb[1..]
            .iter()
            .find(|c| !c.is_ascii_whitespace())
            .is_some_and(|c| b"{[\"-0123456789tfn".contains(c))
    {
        return hit(F::Rfc7464, Sc::Definite, Te::Utf8, 100);
    }
    let mut ls = t.lines().map(str::trim).filter(|s| !s.is_empty());
    if let (Some(a), Some(mut cur)) = (ls.next(), ls.next())
        && matches!(a.as_bytes()[0], b'{' | b'[')
        && scan_json(a, true) == Some(F::Json)
    {
        let mut ok = true;
        for _ in 0..8 {
            let next = ls.next();
            ok &= scan_json(cur, eof || next.is_some()) == Some(F::Json);
            match next {
                Some(n) if ok => cur = n,
                _ => break,
            }
        }
        if ok {
            return hit(F::Ndjson, Sc::High, Te::Utf8, 96);
        }
    }
    if let Some(fmt) = scan_json(t, eof) {
        let sc = match fmt {
            F::Json if matches!(tb[0], b'{' | b'[') => 95,
            F::Json => 78,
            F::Jsonc => 92,
            _ => 88,
        };
        return hit(fmt, tier(sc), Te::Utf8, sc);
    }
    if tb[0] == b'<' {
        let mut cap = t.len().min(512);
        while !t.is_char_boundary(cap) {
            cap -= 1;
        }
        let low = t[..cap].to_ascii_lowercase();
        let html = [
            "<html", "<head", "<body", "<meta ", "<br>", "<hr>", "<img ", "<input ", "<link ",
        ];
        if low.starts_with("<?xml") {
            return hit(F::Xml, Sc::Definite, Te::Utf8, 100);
        }
        if low.starts_with("<!doctype html") {
            return hit(F::Html, Sc::Definite, Te::Utf8, 100);
        }
        if html.iter().any(|p| low.contains(p)) {
            return hit(F::Html, Sc::High, Te::Utf8, 90);
        }
        let mut r = t;
        loop {
            let rt = r.trim_start();
            let next = rt
                .strip_prefix("<!--")
                .and_then(|s| s.split_once("-->"))
                .or_else(|| rt.strip_prefix("<?").and_then(|s| s.split_once("?>")));
            let Some((_, rest)) = next else {
                break;
            };
            r = rest;
        }
        let rb = r.trim_start().as_bytes();
        let xml_el = rb.len() >= 3
            && rb[0] == b'<'
            && (rb[1].is_ascii_alphabetic() || rb[1] == b'_')
            && r.contains('>');
        if low.starts_with("<!doctype ") || xml_el {
            return hit(F::Xml, Sc::High, Te::Utf8, 90);
        }
    }
    score_lines(t, eof)
}

fn is_json_num(tok: &str) -> Option<bool> {
    if matches!(
        tok,
        "Infinity" | "+Infinity" | "-Infinity" | "NaN" | "+NaN" | "-NaN"
    ) {
        return Some(true);
    }
    let plus = tok.strip_prefix('+');
    let (s, j5) = plus.map_or((tok.strip_prefix('-').unwrap_or(tok), false), |r| (r, true));
    if let Some(h) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        return (!h.is_empty() && h.bytes().all(|c| c.is_ascii_hexdigit())).then_some(true);
    }
    let (mant, exp) = s
        .find(['e', 'E'])
        .map_or((s, None), |i| (&s[..i], Some(&s[i + 1..])));
    if let Some(e) = exp.map(|e| e.strip_prefix(['+', '-']).unwrap_or(e))
        && (e.is_empty() || !e.bytes().all(|c| c.is_ascii_digit()))
    {
        return None;
    }
    let (ip, fp) = mant
        .split_once('.')
        .map_or((mant, None), |(a, b)| (a, Some(b)));
    let ok = ip.bytes().all(|c| c.is_ascii_digit())
        && !(ip.len() > 1 && ip.starts_with('0'))
        && fp.is_none_or(|f| f.bytes().all(|c| c.is_ascii_digit()))
        && !(ip.is_empty() && fp.is_none_or(str::is_empty));
    ok.then_some(j5 || ip.is_empty() || fp == Some(""))
}

fn scan_json(t: &str, eof: bool) -> Option<F> {
    let (b, mut i, mut comm, mut j5, mut st, mut comma) =
        (t.as_bytes(), 0, false, false, 0u8, false);
    let mut stack: Vec<u8> = Vec::new();
    let kind =
        |j5, c| [F::Json, F::Jsonc, F::Json5, F::Json5][usize::from(c) + 2 * usize::from(j5)];
    while i < b.len() {
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= b.len() {
            break;
        }
        match b[i] {
            b'/' if b[i..].starts_with(b"//") => {
                comm = true;
                i += b[i..]
                    .iter()
                    .position(|&c| c == b'\n')
                    .unwrap_or(b.len() - i);
            }
            b'/' if b[i..].starts_with(b"/*") => {
                comm = true;
                let off = b[i + 2..].windows(2).position(|w| w == b"*/");
                i += 2 + off.map_or(b.len() - i - 2, |x| x + 2);
            }
            c @ (b'{' | b'[') if st == 0 => {
                stack.push(c);
                (comma, st, i) = (false, u8::from(c == b'{'), i + 1);
            }
            c @ (b'}' | b']') if stack.pop() == Some(if c == b'}' { b'{' } else { b'[' }) => {
                let es = u8::from(c == b'}');
                if st != 3 && st != es {
                    return None;
                }
                j5 |= st == es && comma;
                (comma, st, i) = (false, 3, i + 1);
            }
            b',' if st == 3 && !stack.is_empty() => {
                (comma, st, i) = (true, u8::from(stack.last() == Some(&b'{')), i + 1);
            }
            b':' if st == 2 => (comma, st, i) = (false, 0, i + 1),
            q @ (b'"' | b'\'') if st <= 1 => {
                j5 |= q == b'\'';
                i += 1;
                while i < b.len() && b[i] != q {
                    if b[i] == b'\\' {
                        j5 |= b.get(i + 1).is_some_and(|c| matches!(c, b'\n' | b'\r'));
                        i += 2;
                    } else if b[i] < 0x20 {
                        return None;
                    } else {
                        i += 1;
                    }
                }
                if i >= b.len() {
                    return (!eof).then_some(kind(j5, comm));
                }
                (comma, st, i) = (false, 3 - u8::from(st == 1), i + 1);
            }
            _ => {
                let s = i;
                while i < b.len() && !b[i].is_ascii_whitespace() && !b",:{}[]/\"'".contains(&b[i]) {
                    i += 1;
                }
                let tok = &t[s..i];
                if tok.is_empty() || st >= 2 {
                    return None;
                }
                if st == 1 {
                    let tb = tok.as_bytes();
                    let head = tb[0].is_ascii_alphabetic() || matches!(tb[0], b'_' | b'$');
                    if !head
                        || !tb
                            .iter()
                            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'$'))
                    {
                        return None;
                    }
                    (j5, comma, st) = (true, false, 2);
                } else {
                    if !matches!(tok, "true" | "false" | "null") {
                        let Some(nj) = is_json_num(tok) else {
                            let pfx = !eof
                                && i == b.len()
                                && ["true", "false", "null"].iter().any(|k| k.starts_with(tok));
                            return pfx.then_some(kind(j5, comm));
                        };
                        j5 |= nj;
                    }
                    (comma, st) = (false, 3);
                }
            }
        }
    }
    (!eof || (stack.is_empty() && st == 3)).then_some(kind(j5, comm))
}

fn score_lines(t: &str, eof: bool) -> SniffResult {
    let lines: Vec<&str> = t
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .take(64)
        .collect();
    let f = lines.first().copied().unwrap_or("");
    let fnc = lines
        .iter()
        .copied()
        .find(|s| !s.starts_with('#') && !s.starts_with("//"))
        .unwrap_or("");
    let (mut ok, mut flg, mut c) = (15u8, 0u8, [0u32; 9]);
    for &l in &lines {
        if l.starts_with('#') {
            continue;
        }
        if l == "---" || l == "..." {
            ok = 0;
            continue;
        }
        let (m, b) = match l.as_bytes()[0] {
            b';' => (4, 1),
            b'!' => (8, 2),
            b'[' if l.ends_with(']') && !l.contains('=') => (5, 4),
            _ => (0, 0),
        };
        if b != 0 {
            (ok, flg, c[8]) = (ok & m, flg | b, c[8] + 1);
            continue;
        }
        let yv = l.split_once(':').is_some_and(|(k, v)| {
            !k.is_empty() && !k.contains('=') && (v.is_empty() || v.starts_with(' '))
        });
        c[7 + usize::from(!(l.starts_with("- ") || l == "-" || yv))] += 1;
        let body = l.strip_prefix("export ").map_or(l, |r| {
            (ok, flg) = (ok & 2, flg | 8);
            r.trim_start()
        });
        if let Some((k, v)) = body.split_once('=').filter(|(k, _)| !k.trim().is_empty()) {
            let kb = k.trim().as_bytes();
            c[4] += 1;
            let ek = (kb[0].is_ascii_alphabetic() || kb[0] == b'_')
                && kb.iter().all(|x| x.is_ascii_alphanumeric() || *x == b'_');
            if ek {
                c[2] += 1;
                c[3] += u32::from(kb.iter().all(|x| !x.is_ascii_lowercase()));
            } else {
                ok &= !2;
            }
            let vt = v.trim();
            let val = if vt.starts_with(['"', '\'']) {
                vt
            } else {
                vt.split('#').next().unwrap_or("").trim()
            };
            let ty = val.starts_with(['"', '\'', '[', '{'])
                || matches!(val, "true" | "false")
                || val.parse::<i64>().is_ok();
            if ty || val.parse::<f64>().is_ok() || (val.len() >= 10 && val.as_bytes()[4] == b'-') {
                (c[0], c[1]) = (c[0] + 1, c[1] + u32::from(ty));
            } else {
                ok &= !1;
            }
        } else {
            ok &= 8;
        }
        if let Some(pk) = l
            .find(['=', ':'])
            .map(|s| l[..s].trim())
            .filter(|k| !k.is_empty() && !k.contains(' '))
        {
            (c[5], c[6]) = (c[5] + 1, c[6] + u32::from(pk.contains('.')));
        } else {
            ok &= !8;
        }
    }
    let (sec, yh) = (
        (flg & 4) != 0,
        fnc.starts_with("%YAML") || fnc == "---" || fnc.starts_with("--- "),
    );
    let lua = ["return {", "return{", "--[[", "local ", "function "]
        .iter()
        .any(|p| f.starts_with(p))
        || (f.starts_with("--") && (t.contains("return {") || t.contains("local ")));
    let hcl = fnc.strip_suffix('{').is_some_and(|h| !h.contains(':'))
        && t.contains('=')
        && t.contains('}');
    let st = 72 + 10 * u8::from(c[1] > 0) + 8 * u8::from(sec && c[1] > 0);
    let se = [70 + 16 * u8::from(c[3] == c[2]), 92][usize::from((flg & 8) != 0)];
    let si = 80 + 4 * u8::from(sec) + 8 * u8::from(sec && (flg & 1) != 0);
    let sp = 78 + 10 * u8::from((flg & 2) != 0);
    let sy = [66 + 16 * u8::from(c[8] == 0), 94][usize::from(yh)];
    let ini_ok = (ok & 4) != 0 && (sec || (flg & 1) != 0) && (c[4] > 0 || sec);
    let prop_ok = (ok & 8) != 0 && c[5] > 0 && ((flg & 2) != 0 || c[6] > 0);
    let y_ok = yh || (!t.lines().take(64).any(|r| r.starts_with('\t')) && c[7] > 0 && c[8] <= c[7]);
    let rules = [
        (lua, F::Lua, 90),
        (hcl, F::Hcl, 90),
        ((ok & 1) != 0 && (c[0] > 0 || sec), F::Toml, st),
        ((ok & 2) != 0 && c[2] > 0, F::Dotenv, se),
        (ini_ok, F::Ini, si),
        (prop_ok, F::Properties, sp),
        (y_ok, F::Yaml, sy),
    ];
    let mut cands: Vec<(F, u8)> = rules
        .into_iter()
        .filter(|r| r.0)
        .map(|(_, f, s)| (f, s))
        .collect();
    let kv_all = !lines.is_empty() && c[4] as usize == lines.len();
    for (d, fmt) in [
        (b'\t', F::Tsv),
        (b',', F::Csv),
        (b';', F::Csv),
        (b'|', F::Csv),
    ] {
        if matches!(d, b';' | b'|') && (kv_all || (d == b';' && (flg & 1) != 0)) {
            continue;
        }
        let (mut first, mut same) = (0usize, 0usize);
        for &l in lines.iter().take(32) {
            let (mut n, mut q) = (1usize, false);
            for ch in l.bytes() {
                q ^= ch == b'"';
                n += usize::from(!q && ch == d);
            }
            if first == 0 {
                first = n;
            } else if n != first {
                same = 0;
                break;
            }
            same += 1;
        }
        let ok_dsv = (same >= 2 && first >= 2)
            || (eof && same == 1 && first >= 3 && !t.contains([':', '=']));
        if ok_dsv {
            cands.push((
                fmt,
                60 + 14 * u8::from(same >= 2) + 10 * u8::from(same >= 3),
            ));
            break;
        }
    }
    if cands.is_empty() {
        return res(None, Sc::Unknown, Ck::None, Te::Utf8, 0);
    }
    cands.sort_by_key(|b| core::cmp::Reverse(b.1));
    let (best, sc) = cands[0];
    let amb = cands
        .get(1)
        .is_some_and(|&(_, s2)| sc.saturating_sub(s2) <= 10);
    let cf = if sc < 60 {
        Sc::Low
    } else {
        tier(if amb { 84 } else { sc })
    };
    let mut r = hit(best, cf, Te::Utf8, sc);
    (r.ambiguous, r.alternatives) = (amb, cands[1..].to_vec());
    r
}

#[cfg(test)]
mod sty_detect_tests {
    use super::*;

    #[test]
    fn sniff_sty_magic_and_csv_non_collision() {
        let mut sty_hdr = [0u8; 64];
        sty_hdr[0..4].copy_from_slice(b"STYF");
        sty_hdr[4..6].copy_from_slice(&1u16.to_le_bytes());
        assert_eq!(sniff_bytes(&sty_hdr).format, Some(F::Sty));
        assert_ne!(sniff_bytes(b"STYF,b\n1,2\n").format, Some(F::Sty));
        assert_ne!(sniff_bytes(b"STYF: true\n").format, Some(F::Sty));
        assert_ne!(sniff_bytes(b"STYF foo\n").format, Some(F::Sty));
    }

    #[test]
    fn sniff_bzip2_xz_ole2_and_semicolon_pipe_dsv() {
        let bz2 = b"BZh9\x31\x41\x59\x26\x53\x59\x00\x00";
        let r_bz = sniff_bytes(bz2);
        assert_eq!(r_bz.compression, Ck::Bzip2);
        assert_eq!(r_bz.confidence, Sc::Definite);

        let xz = b"\xFD7zXZ\x00\x00\x04\xE6\xD6\xB4\x46";
        let r_xz = sniff_bytes(xz);
        assert_eq!(r_xz.compression, Ck::Xz);
        assert_eq!(r_xz.confidence, Sc::Definite);

        let ole2 = [0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1, 0, 0];
        let r_ole = sniff_bytes(&ole2);
        assert_eq!(r_ole.format, Some(F::Xlsx));
        assert_eq!(r_ole.confidence, Sc::Definite);

        let semi = sniff_bytes(b"id;name;city\n1;alice;nyc\n2;bob;sf\n");
        assert_eq!(semi.format, Some(F::Csv));
        let pipe = sniff_bytes(b"id|name|city\n1|alice|nyc\n2|bob|sf\n");
        assert_eq!(pipe.format, Some(F::Csv));
    }
}
