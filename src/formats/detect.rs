//! Non-draining multi-format binary, compression, archive, and text format sniffer
//! (`#![forbid(unsafe_code)]`, `no_std + alloc`).

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::model::format::FormatId;

use CompressionKind as Ck;
use FormatId as F;
use SniffConfidence as Sc;
use TextEncoding as Te;

/// Default initial peek buffer size (`16 KiB`).
pub const DEFAULT_PEEK_BYTES: usize = 16 * 1024;
/// Maximum peek buffer ceiling (`64 KiB`).
pub const MAX_PEEK_BYTES: usize = 64 * 1024;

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

fn res(f: Option<F>, c: Sc, ck: Ck, e: Te, s: u8) -> SniffResult {
    SniffResult {
        format: f,
        confidence: c,
        compression: ck,
        encoding: e,
        is_zip: false,
        ambiguous: false,
        score: s,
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
        Self {
            inner,
            buf: Vec::new(),
            cur: 0,
            eof: false,
            max: max_peek.clamp(64, MAX_PEEK_BYTES),
        }
    }

    /// Peeks up to `target` bytes without advancing the read cursor.
    pub fn peek(&mut self, target: usize) -> std::io::Result<&[u8]> {
        let (want, mut tmp) = (target.min(self.max), [0u8; 4096]);
        while self.buf.len() < want && !self.eof {
            let need = (want - self.buf.len()).min(tmp.len());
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
        let lim = self.max;
        self.peek(lim)?;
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
    if let Some((enc, utf8)) = detect_utf(buf) {
        let mut r = classify_text(&utf8, eof);
        r.encoding = enc;
        return r;
    }
    let (tb, enc) = buf
        .strip_prefix(&[0xEF, 0xBB, 0xBF])
        .map_or((buf, Te::Utf8), |s| (s, Te::Utf8Bom));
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
    sniff_binary(buf).unwrap_or_else(|| {
        if looks_like_brotli(buf) {
            res(None, Sc::Low, Ck::Brotli, Te::Binary, 35)
        } else {
            res(None, Sc::Unknown, Ck::None, Te::Binary, 0)
        }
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
    if b.starts_with(b"ARROW1\0\0") {
        return Some(F::ArrowIpc);
    }
    if b.len() >= 8 && b[..4] == [0xFF; 4] {
        let ml = u32le(b, 4) as i32;
        let ok_fb = (24..=64 << 20).contains(&ml)
            && b.len() >= 16
            && (u32le(b, 8) & 3) == 0
            && u32le(b, 8) >= 4;
        if (ml == 0 && eof && b.len() == 8) || ok_fb {
            return Some(F::ArrowIpc);
        }
    }
    if b.len() >= 4
        && matches!(&b[..4], b"PAR1" | b"PARE")
        && !matches!(b.get(4), Some(b',' | b'\t' | b'\r' | b'\n'))
    {
        return Some(F::Parquet);
    }
    if b.len() >= 4 && b[..3] == [0xD9, 0xD9, 0xF7] && ((b[3] & 31) <= 27 || (b[3] & 31) == 31) {
        return Some(F::Cbor);
    }
    None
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
    } else {
        return None;
    };
    Some(res(
        None,
        if sc == 100 { Sc::Definite } else { Sc::High },
        ck,
        Te::Binary,
        sc,
    ))
}

fn sniff_zip(b: &[u8]) -> SniffResult {
    let (mut zip, mut p) = (res(None, Sc::Definite, Ck::None, Te::Binary, 100), 0usize);
    zip.is_zip = true;
    while p + 30 <= b.len() {
        let Some(rel) = b[p..].windows(4).position(|w| w == b"PK\x03\x04") else {
            break;
        };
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
        if name.starts_with(b"xl/")
            || (name == b"[Content_Types].xml"
                && m == 0
                && b.get(ds..b.len().min(ds + 4096))
                    .is_some_and(|d| d.windows(13).any(|w| w == b"spreadsheetml")))
        {
            return hit(F::Xlsx, Sc::Definite, Te::Binary, 100);
        }
        if name == b"mimetype"
            && m == 0
            && b.get(ds..)
                .is_some_and(|d| d.starts_with(b"application/vnd.oasis.opendocument.spreadsheet"))
        {
            return hit(F::Ods, Sc::Definite, Te::Binary, 100);
        }
        p += 4;
    }
    zip
}

fn detect_utf(b: &[u8]) -> Option<(Te, alloc::string::String)> {
    const BOMS: &[(&[u8], Te, usize, bool)] = &[
        (&[0xFF, 0xFE, 0, 0], Te::Utf32Le, 4, true),
        (&[0, 0, 0xFE, 0xFF], Te::Utf32Be, 4, false),
        (&[0xFF, 0xFE], Te::Utf16Le, 2, true),
        (&[0xFE, 0xFF], Te::Utf16Be, 2, false),
    ];
    let &(bom, enc, w, le) = BOMS.iter().find(|&&(bom, ..)| b.starts_with(bom))?;
    let (mut o, sl) = (alloc::string::String::new(), &b[bom.len()..]);
    for c in sl[..sl.len().min(2048) & !(w - 1)].chunks_exact(w) {
        let cp = match (w, le) {
            (4, true) => u32le(c, 0),
            (2, true) => u32::from(u16le(c, 0)),
            _ => ube(c) as u32,
        };
        if w == 2 && (0xD800..=0xDFFF).contains(&cp) {
            continue;
        }
        o.push(char::from_u32(cp)?);
    }
    Some((enc, o))
}

fn cbor_ok(b: &[u8]) -> Option<u8> {
    let mut p = 0;
    while p < b.len() {
        let (mt, ai) = (b[p] >> 5, b[p] & 31);
        if (28..=30).contains(&ai) || (ai == 31 && matches!(mt, 0 | 1 | 6 | 7)) {
            return None;
        }
        let nb = if (24..=27).contains(&ai) {
            1usize << (ai - 24)
        } else {
            0
        };
        let arg = if nb > 0 {
            ube(b.get(p + 1..p + 1 + nb)?)
        } else {
            u64::from(ai)
        };
        p += 1 + nb;
        if mt == 6 {
            continue;
        }
        if mt == 7 && ai == 24 && arg < 32 {
            return None;
        }
        if mt == 3 && ai != 31 {
            core::str::from_utf8(b.get(p..p.checked_add(usize::try_from(arg).ok()?)?)?).ok()?;
        }
        return Some(if mt == 4 || mt == 5 { 88 } else { 78 });
    }
    None
}

fn mp_ok(b: &[u8]) -> Option<u8> {
    let ib = b[0];
    let nb = match ib {
        0xC1 => return None,
        0xC4 | 0xC7 | 0xCC | 0xD0 | 0xD9 => 1,
        0xC5 | 0xC8 | 0xCD | 0xD1 | 0xDA | 0xDC | 0xDE => 2,
        0xCA | 0xC6 | 0xC9 | 0xCE | 0xD2 | 0xDB | 0xDD | 0xDF => 4,
        0xCB | 0xCF | 0xD3 => 8,
        _ => 0,
    };
    let v = if nb > 0 {
        ube(b.get(1..1 + nb)?) as usize
    } else {
        0
    };
    match ib {
        0xA0..=0xBF | 0xD9..=0xDB => {
            let n = if ib <= 0xBF { usize::from(ib & 31) } else { v };
            core::str::from_utf8(b.get(1 + nb..1 + nb + n)?).ok()?;
            Some(78)
        }
        0xC7..=0xC9 | 0xD4..=0xD8 => {
            let n = if ib >= 0xD4 { 1 << (ib - 0xD4) } else { v };
            let ty = *b.get(1 + nb)? as i8;
            b.get(2 + nb..2 + nb + n)?;
            (ty != -1 || matches!(n, 4 | 8 | 12)).then_some(88)
        }
        0x80..=0x9F | 0xDC..=0xDF => Some(88),
        _ => Some(78),
    }
}

fn sniff_binary(b: &[u8]) -> Option<SniffResult> {
    match (cbor_ok(b), mp_ok(b)) {
        (Some(s), None) => Some(hit(F::Cbor, tier(s), Te::Binary, s)),
        (None, Some(s)) => Some(hit(F::MsgPack, tier(s), Te::Binary, s)),
        (Some(sc), Some(sm)) => {
            let amb = sc == sm;
            let (w, a) = if sm > sc {
                (F::MsgPack, F::Cbor)
            } else {
                (F::Cbor, F::MsgPack)
            };
            let (cf, s1, s2) = if amb {
                (Sc::Medium, 65, 62)
            } else {
                (Sc::High, 82, 45)
            };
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
    let p = match (a, m) {
        (0, _) => 1,
        (_, 1..) => 4,
        _ => 7,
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
    if let (Some(a), Some(b)) = (ls.next(), ls.next())
        && matches!(a.as_bytes()[0], b'{' | b'[')
        && scan_json(a, true) == Some(F::Json)
        && scan_json(b, eof && ls.next().is_none()) == Some(F::Json)
    {
        return hit(F::Ndjson, Sc::High, Te::Utf8, 96);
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
        let low = t[..t.len().min(512)].to_ascii_lowercase();
        let html = [
            "<html", "<head", "<body", "<meta ", "<br>", "<hr>", "<img ", "<input ", "<link ",
        ];
        if low.starts_with("<?xml") {
            return hit(F::Xml, Sc::Definite, Te::Utf8, 100);
        } else if low.starts_with("<!doctype html") {
            return hit(F::Html, Sc::Definite, Te::Utf8, 100);
        } else if html.iter().any(|p| low.contains(p)) {
            return hit(F::Html, Sc::High, Te::Utf8, 90);
        } else if low.starts_with("<!doctype ")
            || (tb.len() >= 3 && (tb[1].is_ascii_alphabetic() || tb[1] == b'_') && t.contains('>'))
        {
            return hit(F::Xml, Sc::High, Te::Utf8, 90);
        }
    }
    score_lines(t, eof)
}

fn scan_json(t: &str, eof: bool) -> Option<F> {
    let (b, mut i, mut dep, mut comm, mut j5, mut last) =
        (t.as_bytes(), 0, 0usize, false, false, 0u8);
    let kind = |j5, c| match (j5, c) {
        (true, _) => F::Json5,
        (_, true) => F::Jsonc,
        _ => F::Json,
    };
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
                i += 2 + b[i + 2..]
                    .windows(2)
                    .position(|w| w == b"*/")
                    .map_or(b.len() - i - 2, |x| x + 2);
            }
            c @ (b'{' | b'[') => {
                dep += 1;
                last = c;
                i += 1;
            }
            b'}' | b']' if dep > 0 => {
                j5 |= last == b',';
                dep -= 1;
                last = b'v';
                i += 1;
            }
            c @ (b',' | b':') if dep > 0 => {
                last = c;
                i += 1;
            }
            q @ (b'"' | b'\'') => {
                j5 |= q == b'\'';
                i += 1;
                while i < b.len() && b[i] != q {
                    if b[i] < 0x20 {
                        return None;
                    }
                    i += 1 + usize::from(b[i] == b'\\');
                }
                if i >= b.len() {
                    return (!eof).then_some(kind(j5, comm));
                }
                last = b'v';
                i += 1;
            }
            _ => {
                let s = i;
                while i < b.len() && !b[i].is_ascii_whitespace() && !b",:}]}/\"'".contains(&b[i]) {
                    i += 1;
                }
                let tok = &t[s..i];
                let unq =
                    dep > 0 && b[i..].iter().find(|c| !c.is_ascii_whitespace()) == Some(&b':');
                let sp = matches!(
                    tok,
                    "Infinity" | "+Infinity" | "-Infinity" | "NaN" | "+NaN" | "-NaN"
                );
                if unq || sp || tok.starts_with("0x") {
                    j5 = true;
                } else if tok.parse::<f64>().is_ok() {
                    j5 |= tok.starts_with('+');
                } else if !matches!(tok, "true" | "false" | "null") {
                    return None;
                }
                last = b'v';
            }
        }
    }
    (!eof || (dep == 0 && last == b'v')).then_some(kind(j5, comm))
}

fn score_lines(t: &str, eof: bool) -> SniffResult {
    let mut cands: Vec<(F, u8)> = Vec::new();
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
    let mut add = |cond: bool, fmt: F, sc: u8| {
        if cond {
            cands.push((fmt, sc));
        }
    };
    let lua = ["return {", "return{", "--[[", "local ", "function "]
        .iter()
        .any(|p| f.starts_with(p))
        || (f.starts_with("--") && (t.contains("return {") || t.contains("local ")));
    add(lua, F::Lua, 90);
    add(
        fnc.strip_suffix('{').is_some_and(|h| !h.contains(':'))
            && t.contains('=')
            && t.contains('}'),
        F::Hcl,
        90,
    );
    let (mut ok, mut flg) = (15u8, 0u8); // ok: 1=toml 2=env 4=ini 8=props; flg: 1=semi 2=bang 4=sec 8=exp
    let (mut t_kv, mut t_ty, mut e_kv, mut e_up, mut i_kv, mut p_kv, mut p_dot, mut y_ok, mut y_no) =
        (0u32, 0, 0, 0, 0, 0, 0, 0, 0);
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
            ok &= m;
            flg |= b;
            y_no += 1;
            continue;
        }
        let yv = l.split_once(':').is_some_and(|(k, v)| {
            !k.is_empty() && !k.contains('=') && (v.is_empty() || v.starts_with(' '))
        });
        if l.starts_with("- ") || l == "-" || yv {
            y_ok += 1;
        } else {
            y_no += 1;
        }
        let body = l.strip_prefix("export ").map_or(l, |r| {
            ok &= 2;
            flg |= 8;
            r.trim_start()
        });
        if let Some((k, v)) = body.split_once('=').filter(|(k, _)| !k.trim().is_empty()) {
            let kb = k.trim().as_bytes();
            i_kv += 1;
            if (kb[0].is_ascii_alphabetic() || kb[0] == b'_')
                && kb.iter().all(|c| c.is_ascii_alphanumeric() || *c == b'_')
            {
                e_kv += 1;
                e_up += u32::from(kb.iter().all(|c| !c.is_ascii_lowercase()));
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
                t_kv += 1;
                t_ty += u32::from(ty);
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
            p_kv += 1;
            p_dot += u32::from(pk.contains('.'));
        } else {
            ok &= !8;
        }
    }
    let sec = (flg & 4) != 0;
    add(
        (ok & 1) != 0 && (t_kv > 0 || sec),
        F::Toml,
        72 + 10 * u8::from(t_ty > 0) + 8 * u8::from(sec && t_ty > 0),
    );
    add(
        (ok & 2) != 0 && e_kv > 0,
        F::Dotenv,
        if (flg & 8) != 0 {
            92
        } else {
            70 + 16 * u8::from(e_up == e_kv)
        },
    );
    add(
        (ok & 4) != 0 && (sec || (flg & 1) != 0) && (i_kv > 0 || sec),
        F::Ini,
        80 + 4 * u8::from(sec) + 8 * u8::from(sec && (flg & 1) != 0),
    );
    add(
        (ok & 8) != 0 && p_kv > 0 && ((flg & 2) != 0 || p_dot > 0),
        F::Properties,
        78 + 10 * u8::from((flg & 2) != 0),
    );
    let y_hdr = fnc.starts_with("%YAML") || fnc == "---" || fnc.starts_with("--- ");
    let y_body = !t.lines().take(64).any(|r| r.starts_with('\t')) && y_ok > 0 && y_no <= y_ok;
    add(
        y_hdr || y_body,
        F::Yaml,
        if y_hdr {
            94
        } else {
            66 + 16 * u8::from(y_no == 0)
        },
    );
    for (d, fmt) in [(b'\t', F::Tsv), (b',', F::Csv)] {
        let (mut first, mut same) = (0usize, 0usize);
        for &l in lines.iter().take(32) {
            let (mut c, mut q) = (1usize, false);
            for ch in l.bytes() {
                if ch == b'"' {
                    q = !q;
                } else if !q && ch == d {
                    c += 1;
                }
            }
            if first == 0 {
                first = c;
            } else if c != first {
                same = 0;
                break;
            }
            same += 1;
        }
        if (same >= 2 && first >= 2) || (eof && same == 1 && first >= 3 && !t.contains([':', '=']))
        {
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
    let cf = match (sc, amb) {
        (85.., false) => Sc::High,
        (60.., _) => Sc::Medium,
        _ => Sc::Low,
    };
    let mut r = hit(best, cf, Te::Utf8, sc);
    r.ambiguous = amb;
    r.alternatives = cands[1..].to_vec();
    r
}
