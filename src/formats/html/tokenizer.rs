//! WHATWG HTML5 tokenizer (§13.2.5) with `memchr`-accelerated span scanning, unified
//! RCDATA/RAWTEXT/Script engine, comment/DOCTYPE/CDATA/PI scanners, and entity decoding.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use super::SpecMode;
use super::atoms::TagAtom;
use super::entities::decode_char_ref;

/// Tokenizer content state controlled by the tree builder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TextMode {
    Data,
    Rcdata,
    Rawtext,
    ScriptData,
    Plaintext,
}

/// Decoded attribute emitted on a start tag.
#[derive(Debug, Clone)]
pub(crate) struct RawAttr {
    pub(crate) name: Vec<u8>,
    pub(crate) value: Vec<u8>,
    pub(crate) name_src: Option<(usize, usize)>,
    pub(crate) value_src: Option<(usize, usize)>,
}

/// Decoded start tag payload.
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
    pub(crate) fn as_bytes<'a>(&'a self, src: &'a [u8]) -> &'a [u8] {
        match self.src_span {
            Some((lo, len)) => &src[lo..lo + len],
            None => &self.data,
        }
    }

    /// Splits leading HTML whitespace from the remainder. Returns `(leading_ws, remainder)`.
    pub(crate) fn split_leading_ws(self, src: &[u8]) -> (Option<Self>, Option<Self>) {
        let bytes = self.as_bytes(src);
        let ws_end = bytes
            .iter()
            .position(|&b| !is_html_ws(b))
            .unwrap_or(bytes.len());
        if ws_end == 0 {
            return (None, (!bytes.is_empty()).then_some(self));
        }
        if ws_end == bytes.len() {
            return (Some(self), None);
        }
        match self.src_span {
            Some((lo, len)) => (
                Some(Self {
                    data: Vec::new(),
                    src_span: Some((lo, ws_end)),
                }),
                Some(Self {
                    data: Vec::new(),
                    src_span: Some((lo + ws_end, len - ws_end)),
                }),
            ),
            None => (
                Some(Self {
                    data: self.data[..ws_end].to_vec(),
                    src_span: None,
                }),
                Some(Self {
                    data: self.data[ws_end..].to_vec(),
                    src_span: None,
                }),
            ),
        }
    }
}

/// Decoded DOCTYPE token.
#[derive(Debug, Clone)]
pub(crate) struct DoctypeToken {
    pub(crate) name: Option<Vec<u8>>,
    pub(crate) public_id: Option<Vec<u8>>,
    pub(crate) system_id: Option<Vec<u8>>,
    pub(crate) force_quirks: bool,
    pub(crate) raw_inner: (usize, usize),
}

/// Token emitted by [`Tokenizer`].
#[derive(Debug, Clone)]
pub(crate) enum Token {
    Doctype(DoctypeToken),
    StartTag(StartTag),
    EndTag { atom: TagAtom, name: Vec<u8> },
    Text(TextTok),
    Comment(TextTok),
    Pi { target: Vec<u8>, data: Vec<u8> },
    Eof,
}

/// Compact WHATWG HTML5 tokenizer with `memchr` fast-skipping over text, comment, and attr runs.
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
const fn is_tag_delimiter(b: u8) -> bool {
    is_html_ws(b) || b == b'/' || b == b'>'
}

#[inline(always)]
fn push_replacement(out: &mut Vec<u8>) {
    out.extend_from_slice("\u{FFFD}".as_bytes());
}

fn normalize_text_bytes(slice: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(slice.len());
    let mut i = 0;
    while i < slice.len() {
        match slice[i] {
            b'\r' => {
                out.push(b'\n');
                i += 1 + usize::from(slice.get(i + 1) == Some(&b'\n'));
            }
            0 => {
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
        let pos = usize::from(src.starts_with(&[0xEF, 0xBB, 0xBF])) * 3;
        Self {
            src,
            pos,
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
        if r.len > 0 {
            out.extend_from_slice(&r.buf[..r.len]);
        } else {
            out.extend_from_slice(&self.src[self.pos..self.pos + r.consumed]);
        }
        self.pos += r.consumed;
    }

    /// Produces the next WHATWG HTML5 token.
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
                TextMode::Plaintext => return self.scan_plaintext(),
            }
        }
    }

    fn next_data_token(&mut self) -> Option<Token> {
        if self.src[self.pos] == b'<' {
            return self.scan_tag_open();
        }
        let start = self.pos;
        let stop = memchr::memchr3(b'<', b'&', b'\r', &self.src[start..])
            .map_or(self.src.len(), |off| start + off);
        if stop > start
            && (stop == self.src.len() || self.src[stop] == b'<')
            && memchr::memchr(0, &self.src[start..stop]).is_none()
        {
            self.pos = stop;
            return Some(Token::Text(TextTok {
                data: Vec::new(),
                src_span: Some((start, stop - start)),
            }));
        }

        let mut out = Vec::new();
        while self.pos < self.src.len() && self.src[self.pos] != b'<' {
            let chunk_start = self.pos;
            let nxt = memchr::memchr3(b'<', b'&', b'\r', &self.src[chunk_start..])
                .map_or(self.src.len(), |off| chunk_start + off);
            if nxt > chunk_start {
                out.extend_from_slice(&self.src[chunk_start..nxt]);
                self.pos = nxt;
                if self.pos >= self.src.len() || self.src[self.pos] == b'<' {
                    break;
                }
            }
            match self.src[self.pos] {
                b'&' => self.consume_ref_into(&mut out, false),
                b'\r' => self.consume_cr_into(&mut out),
                _ => break,
            }
        }
        Some(Token::Text(TextTok {
            data: out,
            src_span: None,
        }))
    }

    fn scan_tag_open(&mut self) -> Option<Token> {
        let start = self.pos;
        let Some(&next) = self.src.get(start + 1) else {
            self.pos += 1;
            return Some(Token::Text(TextTok {
                data: Vec::new(),
                src_span: Some((start, 1)),
            }));
        };
        match next {
            b'!' => {
                self.pos += 2;
                Some(self.scan_markup_decl_open())
            }
            b'/' => {
                self.pos += 2;
                match self.src.get(self.pos).copied() {
                    None => Some(Token::Text(TextTok {
                        data: b"</".to_vec(),
                        src_span: None,
                    })),
                    Some(b) if b.is_ascii_alphabetic() => Some(self.scan_tag(true)),
                    Some(b'>') => {
                        self.pos += 1;
                        None
                    }
                    Some(_) => Some(self.scan_bogus_comment()),
                }
            }
            b'?' => {
                self.pos += 2;
                Some(self.scan_question_mark())
            }
            b if b.is_ascii_alphabetic() => {
                self.pos += 1;
                Some(self.scan_tag(false))
            }
            _ => {
                self.pos += 1;
                Some(Token::Text(TextTok {
                    data: Vec::new(),
                    src_span: Some((start, 1)),
                }))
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
            (self.src[start..end].to_vec(), Some((start, end - start)))
        } else {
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
    }

    fn scan_tag(&mut self, is_end: bool) -> Token {
        let (name, name_src) = self.scan_lower_name(false);
        let atom = TagAtom::from_lower(&name);
        let mut attrs: Vec<RawAttr> = Vec::new();
        let mut self_closing = false;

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
                    if !is_end && !attrs.iter().any(|prev| prev.name == a.name) {
                        attrs.push(a);
                    }
                }
            }
        }

        if is_end {
            Token::EndTag { atom, name }
        } else {
            self.last_start_tag.clear();
            self.last_start_tag.extend_from_slice(&name);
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
        if self.src[self.pos] != b'=' {
            return Some(RawAttr {
                name,
                value: Vec::new(),
                name_src,
                value_src: Some((self.pos, 0)),
            });
        }
        self.pos += 1;
        self.skip_ws();
        if self.pos >= self.src.len() {
            return None;
        }
        let b = self.src[self.pos];
        if b == b'"' || b == b'\'' {
            self.pos += 1;
            let vstart = self.pos;
            let stop = memchr::memchr3(b, b'&', b'\r', &self.src[vstart..])
                .map_or(self.src.len(), |off| vstart + off);
            if stop < self.src.len()
                && self.src[stop] == b
                && memchr::memchr(0, &self.src[vstart..stop]).is_none()
            {
                self.pos = stop + 1;
                return Some(RawAttr {
                    name,
                    value: self.src[vstart..stop].to_vec(),
                    name_src,
                    value_src: Some((vstart, stop - vstart)),
                });
            }
            let mut val = Vec::new();
            while self.pos < self.src.len() {
                match self.src[self.pos] {
                    c if c == b => {
                        self.pos += 1;
                        return Some(RawAttr {
                            name,
                            value: val,
                            name_src,
                            value_src: None,
                        });
                    }
                    b'&' => self.consume_ref_into(&mut val, true),
                    b'\r' => self.consume_cr_into(&mut val),
                    0 => {
                        push_replacement(&mut val);
                        self.pos += 1;
                    }
                    _ => {
                        let s = self.pos;
                        let nxt = memchr::memchr3(b, b'&', b'\r', &self.src[s..])
                            .map_or(self.src.len(), |off| s + off);
                        let end = memchr::memchr(0, &self.src[s..nxt]).map_or(nxt, |o| s + o);
                        val.extend_from_slice(&self.src[s..end]);
                        self.pos = end;
                    }
                }
            }
            return None;
        }
        if b == b'>' {
            return Some(RawAttr {
                name,
                value: Vec::new(),
                name_src,
                value_src: Some((self.pos, 0)),
            });
        }
        let vstart = self.pos;
        let mut scan = vstart;
        let mut has_special = false;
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
            return self.scan_comment();
        }
        if rem.len() >= 7 && rem[..7].eq_ignore_ascii_case(b"doctype") {
            self.pos += 7;
            return self.scan_doctype();
        }
        if rem.starts_with(b"[CDATA[") && self.allow_cdata {
            self.pos += 7;
            return self.scan_cdata();
        }
        self.scan_bogus_comment()
    }

    fn comment_tok(&self, start: usize, end: usize, clean: bool) -> Token {
        if clean {
            Token::Comment(TextTok {
                data: Vec::new(),
                src_span: Some((start, end - start)),
            })
        } else {
            Token::Comment(TextTok {
                data: normalize_text_bytes(&self.src[start..end]),
                src_span: None,
            })
        }
    }

    fn scan_comment(&mut self) -> Token {
        if self.src.get(self.pos) == Some(&b'>') {
            let p = self.pos;
            self.pos += 1;
            return self.comment_tok(p, p, true);
        }
        if self.src[self.pos..].starts_with(b"->") {
            let p = self.pos;
            self.pos += 2;
            return self.comment_tok(p, p, true);
        }
        let start = self.pos;
        let mut clean = true;
        let mut cur = start;
        while cur < self.src.len() {
            let Some(off) = memchr::memchr3(b'-', b'\r', 0, &self.src[cur..]) else {
                break;
            };
            cur += off;
            match self.src[cur] {
                b'\r' | 0 => {
                    clean = false;
                    cur += 1;
                }
                b'-' if self.src[cur..].starts_with(b"-->") => {
                    self.pos = cur + 3;
                    return self.comment_tok(start, cur, clean);
                }
                b'-' if self.src[cur..].starts_with(b"--!>") => {
                    self.pos = cur + 4;
                    return self.comment_tok(start, cur, clean);
                }
                _ => cur += 1,
            }
        }
        let mut end = self.src.len();
        if self.src[start..end].ends_with(b"--!") {
            end -= 3;
        } else if self.src[start..end].ends_with(b"--") {
            end -= 2;
        }
        self.pos = self.src.len();
        self.comment_tok(start, end, clean)
    }

    fn scan_bogus_comment(&mut self) -> Token {
        let start = self.pos;
        let end = memchr::memchr(b'>', &self.src[start..]).map_or(self.src.len(), |o| start + o);
        self.pos = (end + 1).min(self.src.len());
        let clean = memchr::memchr2(b'\r', 0, &self.src[start..end]).is_none();
        self.comment_tok(start, end, clean)
    }

    fn scan_question_mark(&mut self) -> Token {
        if self.spec_mode == SpecMode::Html5LibLegacy {
            self.pos -= 1;
            return self.scan_bogus_comment();
        }
        let start = self.pos;
        if !self.src.get(start).is_some_and(u8::is_ascii_alphabetic) {
            self.pos = start - 1;
            return self.scan_bogus_comment();
        }
        let mut t_end = start;
        while t_end < self.src.len()
            && !is_html_ws(self.src[t_end])
            && self.src[t_end] != b'?'
            && self.src[t_end] != b'>'
        {
            t_end += 1;
        }
        let target = &self.src[start..t_end];
        if target.eq_ignore_ascii_case(b"xml") || target.eq_ignore_ascii_case(b"xml-stylesheet") {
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
                return Token::Pi {
                    target: normalize_text_bytes(target),
                    data: normalize_text_bytes(&self.src[d_start..cur]),
                };
            }
            cur += 1;
        }
        self.pos = start - 1;
        self.scan_bogus_comment()
    }

    fn scan_cdata(&mut self) -> Token {
        let start = self.pos;
        let mut cur = start;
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
        let slice = &self.src[start..end];
        if memchr::memchr(b'\r', slice).is_none() {
            Token::Text(TextTok {
                data: Vec::new(),
                src_span: Some((start, end - start)),
            })
        } else {
            let mut out = Vec::with_capacity(slice.len());
            let mut i = 0;
            while i < slice.len() {
                if slice[i] == b'\r' {
                    out.push(b'\n');
                    i += 1 + usize::from(slice.get(i + 1) == Some(&b'\n'));
                } else {
                    out.push(slice[i]);
                    i += 1;
                }
            }
            Token::Text(TextTok {
                data: out,
                src_span: None,
            })
        }
    }

    fn scan_doctype(&mut self) -> Token {
        let raw_start = self.pos.saturating_sub(7);
        let mut dt = DoctypeToken {
            name: None,
            public_id: None,
            system_id: None,
            force_quirks: false,
            raw_inner: (raw_start, raw_start),
        };
        self.skip_ws();
        if self.pos >= self.src.len() || self.src[self.pos] == b'>' {
            dt.force_quirks = true;
            dt.raw_inner = (raw_start, self.pos);
            self.pos = (self.pos + 1).min(self.src.len());
            return Token::Doctype(dt);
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
        if self.pos >= self.src.len() {
            dt.force_quirks = true;
            dt.raw_inner = (raw_start, self.pos);
            return Token::Doctype(dt);
        }
        if self.src[self.pos] == b'>' {
            dt.raw_inner = (raw_start, self.pos);
            self.pos += 1;
            return Token::Doctype(dt);
        }
        let rem = &self.src[self.pos..];
        if rem.len() >= 6 && rem[..6].eq_ignore_ascii_case(b"public") {
            self.pos += 6;
            self.skip_ws();
            if let Some(pub_id) = self.scan_doctype_quoted() {
                dt.public_id = Some(pub_id);
                self.skip_ws();
                dt.system_id = self.scan_doctype_quoted();
            } else {
                dt.force_quirks = true;
            }
        } else if rem.len() >= 6 && rem[..6].eq_ignore_ascii_case(b"system") {
            self.pos += 6;
            self.skip_ws();
            if let Some(sys_id) = self.scan_doctype_quoted() {
                dt.system_id = Some(sys_id);
            } else {
                dt.force_quirks = true;
            }
        } else {
            dt.force_quirks = true;
        }
        if let Some(off) = memchr::memchr(b'>', &self.src[self.pos..]) {
            let end = self.pos + off;
            dt.raw_inner = (raw_start, end);
            self.pos = end + 1;
        } else {
            dt.force_quirks = true;
            dt.raw_inner = (raw_start, self.src.len());
            self.pos = self.src.len();
        }
        Token::Doctype(dt)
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
        let mut out = Vec::new();
        let mut used_buf = false;
        let mut script_esc = false;
        let mut script_dbl = false;
        let mut clean_start = start;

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
                        script_esc = false;
                        script_dbl = false;
                        self.pos += 3;
                    } else {
                        self.pos += 1;
                    }
                }
                b'<' => {
                    if is_script {
                        let rem = &self.src[self.pos..];
                        if !script_esc && rem.starts_with(b"<!--") {
                            script_esc = true;
                            self.pos += 4;
                            continue;
                        }
                        if script_esc
                            && !script_dbl
                            && rem.len() >= 8
                            && rem[1..7].eq_ignore_ascii_case(b"script")
                            && is_tag_delimiter(rem[7])
                        {
                            script_dbl = true;
                            self.pos += 7;
                            continue;
                        }
                        if script_dbl
                            && rem.len() >= 9
                            && rem[1] == b'/'
                            && rem[2..8].eq_ignore_ascii_case(b"script")
                            && is_tag_delimiter(rem[8])
                        {
                            script_dbl = false;
                            self.pos += 8;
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
            Token::Text(TextTok {
                data: Vec::new(),
                src_span: Some((start, self.pos - start)),
            })
        } else {
            out.extend_from_slice(&self.src[clean_start..self.pos]);
            Token::Text(TextTok {
                data: out,
                src_span: None,
            })
        }
    }

    fn scan_plaintext(&mut self) -> Token {
        let start = self.pos;
        self.pos = self.src.len();
        let slice = &self.src[start..];
        if memchr::memchr2(b'\r', 0, slice).is_none() {
            Token::Text(TextTok {
                data: Vec::new(),
                src_span: Some((start, slice.len())),
            })
        } else {
            Token::Text(TextTok {
                data: normalize_text_bytes(slice),
                src_span: None,
            })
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
