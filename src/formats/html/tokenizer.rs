//! WHATWG HTML5 tokenizer (§13.2.5) with `memchr`-accelerated span scanning, unified
//! RCDATA/RAWTEXT/Script engine, comment/DOCTYPE/CDATA/PI scanners, and entity decoding.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use super::SpecMode;
use super::arena::NameIndex;
use super::atoms::TagAtom;
use super::entities::decode_char_ref;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TextMode {
    Data,
    Rcdata,
    Rawtext,
    ScriptData,
    Plaintext,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum TokSpan {
    Src(usize, usize),
    Scratch(usize, usize),
}

impl TokSpan {
    #[inline(always)]
    pub(crate) fn as_bytes<'a>(self, src: &'a [u8], scratch: &'a [u8]) -> &'a [u8] {
        match self {
            Self::Src(lo, len) => &src[lo..lo + len],
            Self::Scratch(lo, len) => &scratch[lo..lo + len],
        }
    }

    #[inline(always)]
    pub(crate) const fn src_span(self) -> Option<(usize, usize)> {
        match self {
            Self::Src(lo, len) => Some((lo, len)),
            Self::Scratch(..) => None,
        }
    }

    pub(crate) fn split_leading_ws(
        self,
        src: &[u8],
        scratch: &[u8],
    ) -> (Option<Self>, Option<Self>) {
        let bytes = self.as_bytes(src, scratch);
        let ws = bytes
            .iter()
            .position(|&b| !is_html_ws(b))
            .unwrap_or(bytes.len());
        if ws == 0 {
            return (None, (!bytes.is_empty()).then_some(self));
        }
        if ws == bytes.len() {
            return (Some(self), None);
        }
        match self {
            Self::Src(lo, len) => (Some(Self::Src(lo, ws)), Some(Self::Src(lo + ws, len - ws))),
            Self::Scratch(lo, len) => (
                Some(Self::Scratch(lo, ws)),
                Some(Self::Scratch(lo + ws, len - ws)),
            ),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct RawAttr {
    pub(crate) name: TokSpan,
    pub(crate) value: TokSpan,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct StartTag {
    pub(crate) atom: TagAtom,
    pub(crate) name: TokSpan,
    pub(crate) self_closing: bool,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct DoctypeToken {
    pub(crate) name: Option<TokSpan>,
    pub(crate) public_id: Option<TokSpan>,
    pub(crate) system_id: Option<TokSpan>,
    pub(crate) force_quirks: bool,
    pub(crate) raw_inner: TokSpan,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Token {
    Doctype(DoctypeToken),
    StartTag(StartTag),
    EndTag(TagAtom, TokSpan),
    Text(TokSpan),
    Comment(TokSpan),
    Pi(TokSpan, TokSpan),
    Eof,
}

const NAME_CLASS: [u8; 256] = {
    let (mut t, mut b) = ([0u8; 256], 0usize);
    while b < 256 {
        t[b] = match b as u8 {
            b' ' | b'\t' | b'\n' | b'\r' | 0x0C | b'/' | b'>' => 1,
            b'=' => 2,
            0 | b'A'..=b'Z' => 4,
            b':' => 8,
            _ => 0,
        };
        b += 1;
    }
    t
};

pub(crate) const MAX_ATTRS_PER_TAG: usize = 4096;

pub(crate) struct Tokenizer<'a> {
    src: &'a [u8],
    pos: usize,
    pub(crate) mode: TextMode,
    pub(crate) allow_cdata: bool,
    pub(crate) spec_mode: SpecMode,
    pub(crate) src_has_nul: bool,
    pub(crate) src_has_cr: bool,
    pub(crate) any_attr_colon: bool,
    pub(crate) attr_limit_exceeded: bool,
    pi_close_exhausted: bool,
    last_start_tag: Vec<u8>,
    pub(crate) scratch: Vec<u8>,
    pub(crate) attrs: Vec<RawAttr>,
}

#[inline(always)]
pub(crate) const fn is_html_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0C)
}

#[inline(always)]
pub(crate) const fn is_tag_delimiter(b: u8) -> bool {
    is_html_ws(b) || b == b'/' || b == b'>'
}

#[inline(always)]
pub(crate) fn is_script_delim_tag(rem: &[u8], is_close: bool) -> bool {
    let off = 1 + usize::from(is_close);
    rem.len() >= off + 7
        && (!is_close || rem[1] == b'/')
        && rem[off..off + 6].eq_ignore_ascii_case(b"script")
        && is_tag_delimiter(rem[off + 6])
}

#[inline(always)]
fn push_replacement(out: &mut Vec<u8>) {
    out.extend_from_slice("\u{FFFD}".as_bytes());
}

pub(crate) fn normalize_into(out: &mut Vec<u8>, slice: &[u8], replace_nul: bool) {
    let mut i = 0;
    while i < slice.len() {
        match slice[i] {
            b'\r' => consume_cr(slice, &mut i, out),
            0 if replace_nul => {
                push_replacement(out);
                i += 1;
            }
            c => {
                out.push(c);
                i += 1;
            }
        }
    }
}

#[inline]
fn consume_cr(src: &[u8], pos: &mut usize, out: &mut Vec<u8>) {
    out.push(b'\n');
    *pos += 1 + usize::from(src.get(*pos + 1) == Some(&b'\n'));
}

#[inline]
fn consume_ref(src: &[u8], pos: &mut usize, out: &mut Vec<u8>, in_attr: bool) {
    let r = decode_char_ref(&src[*pos..], in_attr);
    out.extend_from_slice(if r.len > 0 {
        &r.buf[..r.len]
    } else {
        &src[*pos..*pos + r.consumed]
    });
    *pos += r.consumed;
}

impl<'a> Tokenizer<'a> {
    pub(crate) fn new(src: &'a [u8], spec_mode: SpecMode) -> Self {
        let (src_has_cr, src_has_nul) = match memchr::memchr2(b'\r', 0, src) {
            None => (false, false),
            Some(p) if src[p] == b'\r' => (true, memchr::memchr(0, &src[p + 1..]).is_some()),
            Some(p) => (memchr::memchr(b'\r', &src[p + 1..]).is_some(), true),
        };
        Self {
            src,
            pos: usize::from(src.starts_with(&[0xEF, 0xBB, 0xBF])) * 3,
            mode: TextMode::Data,
            allow_cdata: false,
            spec_mode,
            src_has_nul,
            src_has_cr,
            any_attr_colon: false,
            attr_limit_exceeded: false,
            pi_close_exhausted: false,
            last_start_tag: Vec::new(),
            scratch: Vec::new(),
            attrs: Vec::with_capacity(8),
        }
    }

    #[inline(always)]
    pub(crate) fn bytes(&self, span: TokSpan) -> &[u8] {
        span.as_bytes(self.src, &self.scratch)
    }

    pub(crate) fn set_last_start_tag(&mut self, lower_name: &[u8]) {
        self.last_start_tag.clear();
        self.last_start_tag.extend_from_slice(lower_name);
    }

    #[inline(always)]
    fn skip_ws(&mut self) {
        while self.pos < self.src.len() && is_html_ws(self.src[self.pos]) {
            self.pos += 1;
        }
    }

    fn text_tok_from_slice(&mut self, start: usize, end: usize, replace_nul: bool) -> TokSpan {
        let slice = &self.src[start..end];
        let clean = match (self.src_has_cr, replace_nul && self.src_has_nul) {
            (false, false) => true,
            (true, true) => memchr::memchr2(b'\r', 0, slice).is_none(),
            (true, false) => memchr::memchr(b'\r', slice).is_none(),
            (false, true) => memchr::memchr(0, slice).is_none(),
        };
        if clean {
            TokSpan::Src(start, end - start)
        } else {
            let lo = self.scratch.len();
            normalize_into(&mut self.scratch, slice, replace_nul);
            TokSpan::Scratch(lo, self.scratch.len() - lo)
        }
    }

    #[inline(always)]
    fn scan_delimited_text<const IN_ATTR: bool>(&mut self, delim: u8) -> (TokSpan, bool) {
        let (bytes, start) = (self.src, self.pos);
        let stop = if self.src_has_cr {
            memchr::memchr3(delim, b'&', b'\r', &bytes[start..]).map_or(bytes.len(), |o| start + o)
        } else if IN_ATTR {
            let (mut p, lim) = (start, (start + 16).min(bytes.len()));
            while p < lim && bytes[p] != delim && bytes[p] != b'&' {
                p += 1;
            }
            if p < lim || p == bytes.len() {
                p
            } else {
                memchr::memchr2(delim, b'&', &bytes[p..]).map_or(bytes.len(), |o| p + o)
            }
        } else if bytes.get(start + 1) == Some(&b'<') && bytes[start] != b'&' {
            start + 1
        } else {
            memchr::memchr2(b'<', b'&', &bytes[start..]).map_or(bytes.len(), |o| start + o)
        };
        let at_delim = stop < bytes.len() && bytes[stop] == delim;
        if (at_delim || (!IN_ATTR && stop == bytes.len()))
            && (!(IN_ATTR && self.src_has_nul) || memchr::memchr(0, &bytes[start..stop]).is_none())
        {
            self.pos = stop + usize::from(IN_ATTR && at_delim);
            return (TokSpan::Src(start, stop - start), at_delim);
        }
        let lo = self.scratch.len();
        while self.pos < self.src.len() {
            let s = self.pos;
            match self.src[s] {
                c if c == delim => {
                    self.pos += usize::from(IN_ATTR);
                    return (TokSpan::Scratch(lo, self.scratch.len() - lo), true);
                }
                b'&' => consume_ref(self.src, &mut self.pos, &mut self.scratch, IN_ATTR),
                b'\r' => consume_cr(self.src, &mut self.pos, &mut self.scratch),
                0 if IN_ATTR => {
                    push_replacement(&mut self.scratch);
                    self.pos += 1;
                }
                _ => {
                    let nxt = memchr::memchr3(delim, b'&', b'\r', &self.src[s..])
                        .map_or(self.src.len(), |o| s + o);
                    let end = if IN_ATTR && self.src_has_nul {
                        memchr::memchr(0, &self.src[s..nxt]).map_or(nxt, |o| s + o)
                    } else {
                        nxt
                    };
                    self.scratch.extend_from_slice(&self.src[s..end]);
                    self.pos = end;
                }
            }
        }
        (TokSpan::Scratch(lo, self.scratch.len() - lo), false)
    }

    pub(crate) fn next_token(&mut self) -> Token {
        self.scratch.clear();
        loop {
            if self.pos >= self.src.len() {
                return Token::Eof;
            }
            match self.mode {
                TextMode::Data => {
                    if self.src[self.pos] != b'<' {
                        return Token::Text(self.scan_delimited_text::<false>(b'<').0);
                    }
                    if let Some(tok) = self.scan_tag_open() {
                        return tok;
                    }
                }
                TextMode::Rcdata => return self.scan_raw_or_rcdata(true, false),
                TextMode::Rawtext => return self.scan_raw_or_rcdata(false, false),
                TextMode::ScriptData => return self.scan_raw_or_rcdata(false, true),
                TextMode::Plaintext => {
                    let start = self.pos;
                    self.pos = self.src.len();
                    return Token::Text(self.text_tok_from_slice(start, self.pos, true));
                }
            }
        }
    }

    #[inline]
    fn scan_tag_open(&mut self) -> Option<Token> {
        let start = self.pos;
        match self.src.get(start + 1).copied() {
            Some(b) if b.is_ascii_alphabetic() => {
                self.pos = start + 1;
                Some(self.scan_tag::<false>())
            }
            Some(b'/') => {
                self.pos = start + 2;
                match self.src.get(self.pos).copied() {
                    Some(b) if b.is_ascii_alphabetic() => Some(self.scan_tag::<true>()),
                    None => Some(Token::Text(TokSpan::Src(start, 2))),
                    Some(b'>') => {
                        self.pos += 1;
                        None
                    }
                    Some(_) => Some(self.scan_bogus_comment()),
                }
            }
            Some(b'!') => {
                self.pos = start + 2;
                Some(self.scan_markup_decl_open())
            }
            Some(b'?') => {
                self.pos = start + 2;
                Some(self.scan_question_mark())
            }
            _ => {
                self.pos = start + 1;
                Some(Token::Text(TokSpan::Src(start, 1)))
            }
        }
    }

    #[inline(always)]
    fn scan_lower_name<const STOP_EQ: bool>(&mut self) -> TokSpan {
        let (bytes, start, mut p, mut flags) = (self.src, self.pos, self.pos, 0u8);
        let stop_mask = if STOP_EQ { 3 } else { 1 };
        if STOP_EQ && p < bytes.len() {
            flags |= NAME_CLASS[bytes[p] as usize];
            p += 1;
        }
        while p < bytes.len() {
            let c = NAME_CLASS[bytes[p] as usize];
            if (c & stop_mask) != 0 {
                break;
            }
            flags |= c;
            p += 1;
        }
        self.pos = p;
        if STOP_EQ && (flags & 8) != 0 {
            self.any_attr_colon = true;
        }
        if (flags & 4) == 0 {
            return TokSpan::Src(start, p - start);
        }
        let lo = self.scratch.len();
        self.scratch.reserve(p - start);
        for &b in &bytes[start..p] {
            if b == 0 {
                push_replacement(&mut self.scratch);
            } else {
                self.scratch.push(b.to_ascii_lowercase());
            }
        }
        TokSpan::Scratch(lo, self.scratch.len() - lo)
    }

    fn scan_tag<const IS_END: bool>(&mut self) -> Token {
        let name = self.scan_lower_name::<false>();
        let atom = TagAtom::from_lower(name.as_bytes(self.src, &self.scratch));
        if !IS_END {
            self.attrs.clear();
        }
        let mut self_closing = false;
        if self.src.get(self.pos) == Some(&b'>') {
            self.pos += 1;
        } else {
            let mut seen = None::<NameIndex>;
            loop {
                self.skip_ws();
                if self.pos >= self.src.len() {
                    return Token::Eof;
                }
                match self.src[self.pos] {
                    b'>' => {
                        self.pos += 1;
                        break;
                    }
                    b'/' => {
                        self.pos += 1;
                        if self.src.get(self.pos) == Some(&b'>') {
                            self.pos += 1;
                            self_closing = true;
                            break;
                        }
                    }
                    _ => {
                        if !IS_END && self.attrs.len() >= MAX_ATTRS_PER_TAG {
                            self.attr_limit_exceeded = true;
                            return Token::Eof;
                        }
                        let Some(a) = self.scan_attribute() else {
                            return Token::Eof;
                        };
                        if !IS_END {
                            let (src, scratch, attrs) = (self.src, &self.scratch, &self.attrs);
                            let key = a.name.as_bytes(src, scratch);
                            let unique = attrs.is_empty()
                                || if attrs.len() < 16 && seen.is_none() {
                                    !attrs.iter().any(|p| p.name.as_bytes(src, scratch) == key)
                                } else {
                                    seen.get_or_insert_with(|| {
                                        NameIndex::with_initial_count(attrs.len())
                                    })
                                    .insert_if_absent(attrs.len() as u32, key, |i| {
                                        attrs[i as usize].name.as_bytes(src, scratch)
                                    })
                                    .unwrap_or(false)
                                };
                            if unique {
                                self.attrs.push(a);
                            }
                        }
                    }
                }
            }
        }
        if IS_END {
            Token::EndTag(atom, name)
        } else {
            Token::StartTag(StartTag {
                atom,
                name,
                self_closing,
            })
        }
    }

    #[inline(always)]
    fn scan_attribute(&mut self) -> Option<RawAttr> {
        let name = self.scan_lower_name::<true>();
        let bytes = self.src;
        let attr = |value| Some(RawAttr { name, value });
        if *bytes.get(self.pos)? != b'=' {
            self.skip_ws();
            if *bytes.get(self.pos)? != b'=' {
                return attr(TokSpan::Src(self.pos, 0));
            }
        }
        self.pos += 1;
        let mut b = *bytes.get(self.pos)?;
        if is_html_ws(b) {
            self.skip_ws();
            b = *bytes.get(self.pos)?;
        }
        if b == b'"' || b == b'\'' {
            self.pos += 1;
            let (value, closed) = self.scan_delimited_text::<true>(b);
            return closed.then_some(RawAttr { name, value });
        }
        if b == b'>' {
            return attr(TokSpan::Src(self.pos, 0));
        }
        let vstart = self.pos;
        let (mut scan, mut has_special) = (vstart, false);
        while scan < bytes.len() && !is_html_ws(bytes[scan]) && bytes[scan] != b'>' {
            has_special |= bytes[scan] == b'&' || bytes[scan] == 0;
            scan += 1;
        }
        if scan >= bytes.len() {
            self.pos = bytes.len();
            return None;
        }
        if !has_special {
            self.pos = scan;
            return attr(TokSpan::Src(vstart, scan - vstart));
        }
        let lo = self.scratch.len();
        self.scratch.reserve(scan - vstart);
        while self.pos < scan {
            match self.src[self.pos] {
                b'&' => consume_ref(self.src, &mut self.pos, &mut self.scratch, true),
                0 => {
                    push_replacement(&mut self.scratch);
                    self.pos += 1;
                }
                c => {
                    self.scratch.push(c);
                    self.pos += 1;
                }
            }
        }
        attr(TokSpan::Scratch(lo, self.scratch.len() - lo))
    }

    fn scan_markup_decl_open(&mut self) -> Token {
        let rem = &self.src[self.pos..];
        if rem.starts_with(b"--") {
            self.pos += 2;
            self.scan_comment()
        } else if rem.len() >= 7 && rem[..7].eq_ignore_ascii_case(b"doctype") {
            self.pos += 7;
            self.scan_doctype()
        } else if rem.starts_with(b"[CDATA[") && self.allow_cdata {
            self.pos += 7;
            self.scan_cdata()
        } else {
            self.scan_bogus_comment()
        }
    }

    fn scan_comment(&mut self) -> Token {
        if let Some(skip) = if self.src.get(self.pos) == Some(&b'>') {
            Some(1)
        } else if self.src[self.pos..].starts_with(b"->") {
            Some(2)
        } else {
            None
        } {
            let p = self.pos;
            self.pos += skip;
            return Token::Comment(TokSpan::Src(p, 0));
        }
        let (start, mut cur) = (self.pos, self.pos);
        while let Some(off) = memchr::memchr(b'-', &self.src[cur..]) {
            cur += off;
            if self.src[cur..].starts_with(b"-->") {
                self.pos = cur + 3;
                return Token::Comment(self.text_tok_from_slice(start, cur, true));
            }
            if self.src[cur..].starts_with(b"--!>") {
                self.pos = cur + 4;
                return Token::Comment(self.text_tok_from_slice(start, cur, true));
            }
            cur += 1;
        }
        let mut end = self.src.len();
        let tail = &self.src[start..end];
        end -= if tail.ends_with(b"--!") {
            3
        } else if tail.ends_with(b"--") {
            2
        } else {
            usize::from(tail.ends_with(b"-"))
        };
        self.pos = self.src.len();
        Token::Comment(self.text_tok_from_slice(start, end, true))
    }

    fn scan_bogus_comment(&mut self) -> Token {
        let start = self.pos;
        let end = memchr::memchr(b'>', &self.src[start..]).map_or(self.src.len(), |o| start + o);
        self.pos = (end + 1).min(self.src.len());
        Token::Comment(self.text_tok_from_slice(start, end, true))
    }

    fn scan_question_mark(&mut self) -> Token {
        let start = self.pos;
        if self.spec_mode == SpecMode::Html5LibLegacy
            || self.pi_close_exhausted
            || !self.src.get(start).is_some_and(u8::is_ascii_alphabetic)
        {
            self.pos = start - 1;
            return self.scan_bogus_comment();
        }
        let mut t_end = start;
        while t_end < self.src.len()
            && !is_html_ws(self.src[t_end])
            && !matches!(self.src[t_end], b'?' | b'>')
        {
            t_end += 1;
        }
        let target = &self.src[start..t_end];
        if t_end >= self.src.len()
            || self.src[t_end] == b'>'
            || target.eq_ignore_ascii_case(b"xml")
            || target.eq_ignore_ascii_case(b"xml-stylesheet")
        {
            self.pos = start - 1;
            return self.scan_bogus_comment();
        }
        let mut d_start = t_end;
        while d_start < self.src.len() && is_html_ws(self.src[d_start]) {
            d_start += 1;
        }
        let mut cur = d_start;
        while let Some(off) = memchr::memchr(b'?', &self.src[cur..]) {
            cur += off;
            if self.src.get(cur + 1) == Some(&b'>') {
                self.pos = cur + 2;
                let t_lo = self.scratch.len();
                normalize_into(&mut self.scratch, &self.src[start..t_end], true);
                let d_lo = self.scratch.len();
                normalize_into(&mut self.scratch, &self.src[d_start..cur], true);
                return Token::Pi(
                    TokSpan::Scratch(t_lo, d_lo - t_lo),
                    TokSpan::Scratch(d_lo, self.scratch.len() - d_lo),
                );
            }
            cur += 1;
        }
        self.pi_close_exhausted = true;
        self.pos = start - 1;
        self.scan_bogus_comment()
    }

    fn scan_cdata(&mut self) -> Token {
        let (start, mut cur) = (self.pos, self.pos);
        let end = loop {
            let Some(off) = memchr::memchr(b']', &self.src[cur..]) else {
                self.pos = self.src.len();
                break self.src.len();
            };
            cur += off;
            if self.src[cur..].starts_with(b"]]>") {
                self.pos = cur + 3;
                break cur;
            }
            cur += 1;
        };
        Token::Text(self.text_tok_from_slice(start, end, false))
    }

    fn scan_doctype(&mut self) -> Token {
        let raw_start = self.pos.saturating_sub(7);
        let mut dt = DoctypeToken {
            name: None,
            public_id: None,
            system_id: None,
            force_quirks: false,
            raw_inner: TokSpan::Src(raw_start, 0),
        };
        let finish_dt = |s: &mut Self, mut dt: DoctypeToken, end: usize| {
            dt.raw_inner = s.text_tok_from_slice(raw_start, end, true);
            s.pos = (end + 1).min(s.src.len());
            Token::Doctype(dt)
        };
        self.skip_ws();
        if self.pos >= self.src.len() || self.src[self.pos] == b'>' {
            dt.force_quirks = true;
            return finish_dt(self, dt, self.pos);
        }
        let n_lo = self.scratch.len();
        while self.pos < self.src.len()
            && !is_html_ws(self.src[self.pos])
            && self.src[self.pos] != b'>'
        {
            let b = self.src[self.pos];
            if b == 0 {
                push_replacement(&mut self.scratch);
            } else {
                self.scratch.push(b.to_ascii_lowercase());
            }
            self.pos += 1;
        }
        dt.name = Some(TokSpan::Scratch(n_lo, self.scratch.len() - n_lo));
        self.skip_ws();
        if self.pos >= self.src.len() || self.src[self.pos] == b'>' {
            dt.force_quirks = self.pos >= self.src.len();
            return finish_dt(self, dt, self.pos);
        }
        let rem = &self.src[self.pos..];
        let is_pub = rem.len() >= 6 && rem[..6].eq_ignore_ascii_case(b"public");
        let is_sys = !is_pub && rem.len() >= 6 && rem[..6].eq_ignore_ascii_case(b"system");
        if is_pub || is_sys {
            self.pos += 6;
            self.skip_ws();
            match self.scan_doctype_quoted() {
                Some(id1) if is_pub => {
                    dt.public_id = Some(id1);
                    self.skip_ws();
                    match self.src.get(self.pos) {
                        Some(&b'>') => {}
                        Some(b'"' | b'\'') => {
                            dt.system_id = self.scan_doctype_quoted();
                            dt.force_quirks = dt.system_id.is_none();
                        }
                        _ => dt.force_quirks = true,
                    }
                }
                Some(id1) => dt.system_id = Some(id1),
                None => dt.force_quirks = true,
            }
        } else {
            dt.force_quirks = true;
        }
        let end = memchr::memchr(b'>', &self.src[self.pos..]).map_or_else(
            || {
                dt.force_quirks = true;
                self.src.len()
            },
            |off| self.pos + off,
        );
        finish_dt(self, dt, end)
    }

    fn scan_doctype_quoted(&mut self) -> Option<TokSpan> {
        let &q = self.src.get(self.pos)?;
        if q != b'"' && q != b'\'' {
            return None;
        }
        self.pos += 1;
        let lo = self.scratch.len();
        while self.pos < self.src.len() {
            match self.src[self.pos] {
                b if b == q => {
                    self.pos += 1;
                    return Some(TokSpan::Scratch(lo, self.scratch.len() - lo));
                }
                b'>' => return None,
                0 => {
                    push_replacement(&mut self.scratch);
                    self.pos += 1;
                }
                b'\r' => consume_cr(self.src, &mut self.pos, &mut self.scratch),
                b => {
                    self.scratch.push(b);
                    self.pos += 1;
                }
            }
        }
        None
    }

    /// Unified RCDATA / RAWTEXT / ScriptData engine (WHATWG §13.2.5.2–6, §13.2.5.12–31).
    fn scan_raw_or_rcdata(&mut self, decode_entities: bool, is_script: bool) -> Token {
        if self.src[self.pos] == b'<' && self.is_matching_end_tag_at(self.pos) {
            self.mode = TextMode::Data;
            self.pos += 2;
            return self.scan_tag::<true>();
        }
        let (start, lo) = (self.pos, self.scratch.len());
        let (mut used_buf, mut script_esc, mut script_dbl, mut clean_start) =
            (false, false, false, start);

        while self.pos < self.src.len() {
            let next_off = if decode_entities {
                memchr::memchr3(b'<', b'&', b'\r', &self.src[self.pos..])
            } else if is_script && (script_esc || script_dbl) {
                memchr::memchr3(b'<', b'-', b'\r', &self.src[self.pos..])
            } else {
                memchr::memchr2(b'<', b'\r', &self.src[self.pos..])
            };
            let scan_end = next_off.map_or(self.src.len(), |o| self.pos + o);
            if self.src_has_nul
                && let Some(nul_off) = memchr::memchr(0, &self.src[self.pos..scan_end])
            {
                let nul_pos = self.pos + nul_off;
                used_buf = true;
                self.scratch
                    .extend_from_slice(&self.src[clean_start..nul_pos]);
                push_replacement(&mut self.scratch);
                self.pos = nul_pos + 1;
                clean_start = self.pos;
                continue;
            }
            self.pos = scan_end;
            if self.pos >= self.src.len() {
                break;
            }
            match self.src[self.pos] {
                b'\r' => {
                    used_buf = true;
                    self.scratch
                        .extend_from_slice(&self.src[clean_start..self.pos]);
                    consume_cr(self.src, &mut self.pos, &mut self.scratch);
                    clean_start = self.pos;
                }
                b'&' if decode_entities => {
                    used_buf = true;
                    self.scratch
                        .extend_from_slice(&self.src[clean_start..self.pos]);
                    consume_ref(self.src, &mut self.pos, &mut self.scratch, false);
                    clean_start = self.pos;
                }
                b'-' if is_script && (script_esc || script_dbl) => {
                    if self.src[self.pos..].starts_with(b"-->") {
                        (script_esc, script_dbl) = (false, false);
                        self.pos += 3;
                    } else {
                        self.pos += 1;
                    }
                }
                b'<' => {
                    if is_script {
                        let rem = &self.src[self.pos..];
                        if !script_esc && rem.starts_with(b"<!--") {
                            let mut j = 4;
                            while rem.get(j) == Some(&b'-') {
                                j += 1;
                            }
                            if rem.get(j) == Some(&b'>') {
                                self.pos += j + 1;
                            } else {
                                script_esc = true;
                                self.pos += j;
                            }
                            continue;
                        }
                        if script_esc && is_script_delim_tag(rem, script_dbl) {
                            self.pos += 7 + usize::from(script_dbl);
                            script_dbl = !script_dbl;
                            continue;
                        }
                    }
                    if !script_dbl && self.is_matching_end_tag_at(self.pos) {
                        break;
                    }
                    self.pos += 1;
                }
                _ => self.pos += 1,
            }
        }
        if !used_buf {
            Token::Text(TokSpan::Src(start, self.pos - start))
        } else {
            self.scratch
                .extend_from_slice(&self.src[clean_start..self.pos]);
            Token::Text(TokSpan::Scratch(lo, self.scratch.len() - lo))
        }
    }

    #[inline]
    fn is_matching_end_tag_at(&self, pos: usize) -> bool {
        let n = self.last_start_tag.len();
        n > 0
            && pos + 2 + n < self.src.len()
            && self.src[pos] == b'<'
            && self.src[pos + 1] == b'/'
            && self.src[pos + 2..pos + 2 + n].eq_ignore_ascii_case(&self.last_start_tag)
            && is_tag_delimiter(self.src[pos + 2 + n])
    }
}
