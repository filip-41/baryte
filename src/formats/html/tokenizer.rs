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

#[derive(Debug, Clone)]
pub(crate) struct RawAttr {
    pub(crate) name: Vec<u8>,
    pub(crate) value: Vec<u8>,
    pub(crate) name_src: Option<(usize, usize)>,
    pub(crate) value_src: Option<(usize, usize)>,
}

#[derive(Debug, Clone)]
pub(crate) struct StartTag {
    pub(crate) atom: TagAtom,
    pub(crate) name: Vec<u8>,
    pub(crate) name_src: Option<(usize, usize)>,
    pub(crate) attrs: Vec<RawAttr>,
    pub(crate) self_closing: bool,
}

/// Text payload (zero-copy source span when `src_span.is_some()`, owned `data` otherwise).
#[derive(Debug, Clone)]
pub(crate) struct TextTok {
    pub(crate) data: Vec<u8>,
    pub(crate) src_span: Option<(usize, usize)>,
}

impl TextTok {
    #[inline]
    pub(crate) const fn borrowed(lo: usize, len: usize) -> Self {
        Self {
            data: Vec::new(),
            src_span: Some((lo, len)),
        }
    }

    #[inline]
    pub(crate) const fn owned(data: Vec<u8>) -> Self {
        Self {
            data,
            src_span: None,
        }
    }

    #[inline]
    pub(crate) fn as_bytes<'a>(&'a self, src: &'a [u8]) -> &'a [u8] {
        match self.src_span {
            Some((lo, len)) => &src[lo..lo + len],
            None => &self.data,
        }
    }

    /// Splits leading HTML whitespace from the remainder. Returns `(leading_ws, remainder)`.
    pub(crate) fn split_leading_ws(self, src: &[u8]) -> (Option<Self>, Option<Self>) {
        let bytes = self.as_bytes(src);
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
        match self.src_span {
            Some((lo, len)) => (
                Some(Self::borrowed(lo, ws)),
                Some(Self::borrowed(lo + ws, len - ws)),
            ),
            None => (
                Some(Self::owned(self.data[..ws].to_vec())),
                Some(Self::owned(self.data[ws..].to_vec())),
            ),
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct DoctypeToken {
    pub(crate) name: Option<Vec<u8>>,
    pub(crate) public_id: Option<Vec<u8>>,
    pub(crate) system_id: Option<Vec<u8>>,
    pub(crate) force_quirks: bool,
    pub(crate) raw_inner: TextTok,
}

#[derive(Debug, Clone)]
pub(crate) enum Token {
    Doctype(DoctypeToken),
    StartTag(StartTag),
    EndTag(TagAtom, Vec<u8>),
    Text(TextTok),
    Comment(TextTok),
    Pi(Vec<u8>, Vec<u8>),
    Eof,
}

pub(crate) struct Tokenizer<'a> {
    src: &'a [u8],
    pos: usize,
    pub(crate) mode: TextMode,
    pub(crate) allow_cdata: bool,
    pub(crate) spec_mode: SpecMode,
    last_start_tag: Vec<u8>,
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

pub(crate) fn normalize_text_bytes(slice: &[u8], replace_nul: bool) -> Vec<u8> {
    let (mut out, mut i) = (Vec::with_capacity(slice.len()), 0);
    while i < slice.len() {
        match slice[i] {
            b'\r' => {
                out.push(b'\n');
                i += 1 + usize::from(slice.get(i + 1) == Some(&b'\n'));
            }
            0 if replace_nul => {
                push_replacement(&mut out);
                i += 1;
            }
            c => {
                out.push(c);
                i += 1;
            }
        }
    }
    out
}

impl<'a> Tokenizer<'a> {
    pub(crate) fn new(src: &'a [u8], spec_mode: SpecMode) -> Self {
        Self {
            src,
            pos: usize::from(src.starts_with(&[0xEF, 0xBB, 0xBF])) * 3,
            mode: TextMode::Data,
            allow_cdata: false,
            spec_mode,
            last_start_tag: Vec::new(),
        }
    }

    pub(crate) fn set_last_start_tag(&mut self, lower_name: &[u8]) {
        self.last_start_tag.clear();
        self.last_start_tag.extend_from_slice(lower_name);
    }

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.src.len() && is_html_ws(self.src[self.pos]) {
            self.pos += 1;
        }
    }

    #[inline]
    fn consume_cr_into(&mut self, out: &mut Vec<u8>) {
        out.push(b'\n');
        self.pos += 1 + usize::from(self.src.get(self.pos + 1) == Some(&b'\n'));
    }

    #[inline]
    fn consume_ref_into(&mut self, out: &mut Vec<u8>, in_attr: bool) {
        let r = decode_char_ref(&self.src[self.pos..], in_attr);
        let bytes = if r.len > 0 {
            &r.buf[..r.len]
        } else {
            &self.src[self.pos..self.pos + r.consumed]
        };
        out.extend_from_slice(bytes);
        self.pos += r.consumed;
    }

    fn text_tok_from_slice(&self, start: usize, end: usize, replace_nul: bool) -> TextTok {
        let slice = &self.src[start..end];
        let clean = if replace_nul {
            memchr::memchr2(b'\r', 0, slice).is_none()
        } else {
            memchr::memchr(b'\r', slice).is_none()
        };
        if clean {
            TextTok::borrowed(start, end - start)
        } else {
            TextTok::owned(normalize_text_bytes(slice, replace_nul))
        }
    }

    fn scan_delimited_text(
        &mut self,
        delim: u8,
        in_attr: bool,
        replace_nul: bool,
    ) -> (Vec<u8>, Option<(usize, usize)>, bool) {
        let start = self.pos;
        let stop = memchr::memchr3(delim, b'&', b'\r', &self.src[start..])
            .map_or(self.src.len(), |off| start + off);
        let at_delim = stop < self.src.len() && self.src[stop] == delim;
        if (at_delim || (!in_attr && stop == self.src.len()))
            && (!replace_nul || memchr::memchr(0, &self.src[start..stop]).is_none())
        {
            self.pos = stop + usize::from(in_attr && at_delim);
            return (Vec::new(), Some((start, stop - start)), at_delim);
        }

        let mut out = Vec::new();
        while self.pos < self.src.len() {
            let s = self.pos;
            match self.src[s] {
                c if c == delim => {
                    self.pos += usize::from(in_attr);
                    return (out, None, true);
                }
                b'&' => self.consume_ref_into(&mut out, in_attr),
                b'\r' => self.consume_cr_into(&mut out),
                0 if replace_nul => {
                    push_replacement(&mut out);
                    self.pos += 1;
                }
                _ => {
                    let nxt = memchr::memchr3(delim, b'&', b'\r', &self.src[s..])
                        .map_or(self.src.len(), |off| s + off);
                    let end = if replace_nul {
                        memchr::memchr(0, &self.src[s..nxt]).map_or(nxt, |o| s + o)
                    } else {
                        nxt
                    };
                    out.extend_from_slice(&self.src[s..end]);
                    self.pos = end;
                }
            }
        }
        (out, None, false)
    }

    pub(crate) fn next_token(&mut self) -> Token {
        loop {
            if self.pos >= self.src.len() {
                return Token::Eof;
            }
            match self.mode {
                TextMode::Data => {
                    if let Some(tok) = self.next_data_token() {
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

    fn next_data_token(&mut self) -> Option<Token> {
        if self.src[self.pos] == b'<' {
            return self.scan_tag_open();
        }
        let (data, src_span, _) = self.scan_delimited_text(b'<', false, false);
        Some(Token::Text(TextTok { data, src_span }))
    }

    fn scan_tag_open(&mut self) -> Option<Token> {
        let start = self.pos;
        match self.src.get(start + 1).copied() {
            Some(b'!') => {
                self.pos += 2;
                Some(self.scan_markup_decl_open())
            }
            Some(b'/') => {
                self.pos += 2;
                match self.src.get(self.pos).copied() {
                    None => Some(Token::Text(TextTok::owned(b"</".to_vec()))),
                    Some(b) if b.is_ascii_alphabetic() => Some(self.scan_tag(true)),
                    Some(b'>') => {
                        self.pos += 1;
                        None
                    }
                    Some(_) => Some(self.scan_bogus_comment()),
                }
            }
            Some(b'?') => {
                self.pos += 2;
                Some(self.scan_question_mark())
            }
            Some(b) if b.is_ascii_alphabetic() => {
                self.pos += 1;
                Some(self.scan_tag(false))
            }
            _ => {
                self.pos += 1;
                Some(Token::Text(TextTok::borrowed(start, 1)))
            }
        }
    }

    fn scan_lower_name(&mut self, stop_eq: bool) -> (Vec<u8>, Option<(usize, usize)>) {
        let start = self.pos;
        let mut needs_buf = false;
        if stop_eq && self.pos < self.src.len() {
            let b = self.src[self.pos];
            needs_buf |= b.is_ascii_uppercase() || b == 0;
            self.pos += 1;
        }
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            if is_tag_delimiter(b) || (stop_eq && b == b'=') {
                break;
            }
            needs_buf |= b.is_ascii_uppercase() || b == 0;
            self.pos += 1;
        }
        let end = self.pos;
        if !needs_buf {
            return (self.src[start..end].to_vec(), Some((start, end - start)));
        }
        let mut v = Vec::with_capacity(end - start);
        for &b in &self.src[start..end] {
            if b == 0 {
                push_replacement(&mut v);
            } else {
                v.push(b.to_ascii_lowercase());
            }
        }
        (v, None)
    }

    fn scan_tag(&mut self, is_end: bool) -> Token {
        let (name, name_src) = self.scan_lower_name(false);
        let atom = TagAtom::from_lower(&name);
        let (mut attrs, mut seen, mut self_closing) =
            (Vec::<RawAttr>::new(), NameIndex::default(), false);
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
                    let Some(a) = self.scan_attribute() else {
                        return Token::Eof;
                    };
                    if !is_end
                        && seen
                            .insert_if_absent(attrs.len() as u32, &a.name, |i| {
                                &attrs[i as usize].name
                            })
                            .unwrap_or(false)
                    {
                        attrs.push(a);
                    }
                }
            }
        }
        if is_end {
            Token::EndTag(atom, name)
        } else {
            self.set_last_start_tag(&name);
            Token::StartTag(StartTag {
                atom,
                name,
                name_src,
                attrs,
                self_closing,
            })
        }
    }

    fn scan_attribute(&mut self) -> Option<RawAttr> {
        let (name, name_src) = self.scan_lower_name(true);
        self.skip_ws();
        if self.pos >= self.src.len() {
            return None;
        }
        let empty_attr = |name, name_src, pos| RawAttr {
            name,
            value: Vec::new(),
            name_src,
            value_src: Some((pos, 0)),
        };
        if self.src[self.pos] != b'=' {
            return Some(empty_attr(name, name_src, self.pos));
        }
        self.pos += 1;
        self.skip_ws();
        let &b = self.src.get(self.pos)?;
        if b == b'"' || b == b'\'' {
            self.pos += 1;
            let (val, value_src, closed) = self.scan_delimited_text(b, true, true);
            if !closed {
                return None;
            }
            let value = value_src.map_or(val, |(lo, len)| self.src[lo..lo + len].to_vec());
            return Some(RawAttr {
                name,
                value,
                name_src,
                value_src,
            });
        }
        if b == b'>' {
            return Some(empty_attr(name, name_src, self.pos));
        }
        let vstart = self.pos;
        let (mut scan, mut has_special) = (vstart, false);
        while scan < self.src.len() && !is_html_ws(self.src[scan]) && self.src[scan] != b'>' {
            has_special |= self.src[scan] == b'&' || self.src[scan] == 0;
            scan += 1;
        }
        if scan >= self.src.len() {
            self.pos = self.src.len();
            return None;
        }
        if !has_special {
            self.pos = scan;
            return Some(RawAttr {
                name,
                value: self.src[vstart..scan].to_vec(),
                name_src,
                value_src: Some((vstart, scan - vstart)),
            });
        }
        let mut val = Vec::with_capacity(scan - vstart);
        while self.pos < scan {
            match self.src[self.pos] {
                b'&' => self.consume_ref_into(&mut val, true),
                0 => {
                    push_replacement(&mut val);
                    self.pos += 1;
                }
                c => {
                    val.push(c);
                    self.pos += 1;
                }
            }
        }
        Some(RawAttr {
            name,
            value: val,
            name_src,
            value_src: None,
        })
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
            return Token::Comment(TextTok::borrowed(p, 0));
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
                return Token::Pi(
                    normalize_text_bytes(target, true),
                    normalize_text_bytes(&self.src[d_start..cur], true),
                );
            }
            cur += 1;
        }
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
            raw_inner: TextTok::borrowed(raw_start, 0),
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
        let mut name = Vec::new();
        while self.pos < self.src.len()
            && !is_html_ws(self.src[self.pos])
            && self.src[self.pos] != b'>'
        {
            let b = self.src[self.pos];
            if b == 0 {
                push_replacement(&mut name);
            } else {
                name.push(b.to_ascii_lowercase());
            }
            self.pos += 1;
        }
        dt.name = Some(name);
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

    fn scan_doctype_quoted(&mut self) -> Option<Vec<u8>> {
        let &q = self.src.get(self.pos)?;
        if q != b'"' && q != b'\'' {
            return None;
        }
        self.pos += 1;
        let mut out = Vec::new();
        while self.pos < self.src.len() {
            match self.src[self.pos] {
                b if b == q => {
                    self.pos += 1;
                    return Some(out);
                }
                b'>' => return None,
                0 => {
                    push_replacement(&mut out);
                    self.pos += 1;
                }
                b'\r' => self.consume_cr_into(&mut out),
                b => {
                    out.push(b);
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
            return self.scan_tag(true);
        }
        let start = self.pos;
        let (mut out, mut used_buf, mut script_esc, mut script_dbl, mut clean_start) =
            (Vec::new(), false, false, false, start);

        while self.pos < self.src.len() {
            let next_off = if decode_entities {
                memchr::memchr3(b'<', b'&', b'\r', &self.src[self.pos..])
            } else if is_script && (script_esc || script_dbl) {
                memchr::memchr3(b'<', b'-', b'\r', &self.src[self.pos..])
            } else {
                memchr::memchr2(b'<', b'\r', &self.src[self.pos..])
            };
            let scan_end = next_off.map_or(self.src.len(), |o| self.pos + o);
            if let Some(nul_off) = memchr::memchr(0, &self.src[self.pos..scan_end]) {
                let nul_pos = self.pos + nul_off;
                used_buf = true;
                out.extend_from_slice(&self.src[clean_start..nul_pos]);
                push_replacement(&mut out);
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
                    out.extend_from_slice(&self.src[clean_start..self.pos]);
                    self.consume_cr_into(&mut out);
                    clean_start = self.pos;
                }
                b'&' if decode_entities => {
                    used_buf = true;
                    out.extend_from_slice(&self.src[clean_start..self.pos]);
                    self.consume_ref_into(&mut out, false);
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
            Token::Text(TextTok::borrowed(start, self.pos - start))
        } else {
            out.extend_from_slice(&self.src[clean_start..self.pos]);
            Token::Text(TextTok::owned(out))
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
