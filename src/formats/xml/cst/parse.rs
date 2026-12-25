//! Iterative lossless XML 1.0 + Namespaces CST parser with strict well-formedness, DTD/ENTITY
//! fail-fast rejection, depth capping, and 4-zone trivia attachment.

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::vec::Vec;

use super::ns::NsScopeStack;
use super::{MAX_XML_DEPTH, decode_xml_attr, decode_xml_ref, is_xml_char, is_xml_ws};
use crate::model::cst::helpers::eol_len;
use crate::model::cst::layout::EditError as EE;
use crate::model::cst::source::{SourceBuf, SourceEncoding, SpanRef};
use crate::model::cst::tree::{
    CstBuilder, CstTree, TriviaKind as TrK, TriviaPiece, node_flags as NF, token_flags as TF,
};
use crate::model::cst::{CstLimitError, FormatId, SyntaxKind as SK, TokenKind as TK};

/// Parses `src` into a lossless XML 1.0 + Namespaces [`CstTree`] with [`MAX_XML_DEPTH`].
pub fn parse_xml_cst(src: SourceBuf) -> Result<CstTree, EE> {
    parse_xml_cst_with_depth(src, MAX_XML_DEPTH)
}

/// Parses `src` into a lossless XML 1.0 + Namespaces [`CstTree`] enforcing `max_depth`.
pub fn parse_xml_cst_with_depth(src: SourceBuf, max_depth: usize) -> Result<CstTree, EE> {
    let source_encoding = src.encoding();
    XmlParser {
        b: CstBuilder::new(FormatId::Xml, src),
        pos: 0,
        max_depth,
        source_encoding,
        has_raw_utf8_bom: false,
        ns: NsScopeStack::new(),
        open_stack: Vec::with_capacity(32),
        trail_scratch: Vec::with_capacity(8),
        lead_scratch: Vec::with_capacity(4),
        attr_trivia: Vec::with_capacity(16),
        attr_dec: Vec::with_capacity(64),
        attrs: Vec::with_capacity(8),
    }
    .parse_document()
}

struct ParsedAttrSpan {
    lead: (usize, usize),
    name: (usize, usize),
    eq_lead: (usize, usize),
    eq_pos: usize,
    eq_trail: (usize, usize),
    val: (usize, usize),
    dec: (usize, usize),
    single_quoted: bool,
    dec_in_buf: bool,
}

struct XmlParser {
    b: CstBuilder,
    pos: usize,
    max_depth: usize,
    source_encoding: SourceEncoding,
    has_raw_utf8_bom: bool,
    ns: NsScopeStack,
    open_stack: Vec<(usize, usize, bool, bool)>,
    trail_scratch: Vec<TriviaPiece>,
    lead_scratch: Vec<TriviaPiece>,
    attr_trivia: Vec<TriviaPiece>,
    attr_dec: Vec<u8>,
    attrs: Vec<ParsedAttrSpan>,
}

impl XmlParser {
    #[inline]
    fn bytes(&self) -> &[u8] {
        self.b.source_bytes()
    }
    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes().get(self.pos).copied()
    }
    #[inline]
    fn sw(&self, pat: &[u8]) -> bool {
        self.bytes()[self.pos..].starts_with(pat)
    }

    #[inline]
    fn scan_attr_ws(&mut self) -> Result<(usize, usize), EE> {
        let lo = self.attr_trivia.len();
        let mut tmp = core::mem::take(&mut self.attr_trivia);
        let res = self.scan_ws_trivia(&mut tmp);
        let hi = tmp.len();
        self.attr_trivia = tmp;
        res?;
        Ok((lo, hi))
    }

    #[inline]
    fn push_tok(
        &mut self,
        kind: TK,
        flags: u8,
        start: usize,
        len: usize,
        lead: &[TriviaPiece],
        trail: &[TriviaPiece],
    ) -> Result<(), EE> {
        self.b
            .push_token(kind, flags, SpanRef::source(start, len)?, lead, trail)?;
        Ok(())
    }

    #[inline]
    fn emit_leaf_node(
        &mut self,
        nk: SK,
        tk: TK,
        start: usize,
        len: usize,
        lead: &mut Vec<TriviaPiece>,
        use_trail: bool,
    ) -> Result<(), EE> {
        self.b.start_node(nk, 0, 0)?;
        let trail = if use_trail {
            self.trail_scratch.as_slice()
        } else {
            &[]
        };
        self.b
            .push_token(tk, 0, SpanRef::source(start, len)?, lead, trail)?;
        lead.clear();
        if use_trail {
            self.trail_scratch.clear();
        }
        self.b.finish_node()?;
        Ok(())
    }

    fn parse_document(mut self) -> Result<CstTree, EE> {
        self.b.start_node(SK::XML_DOCUMENT, 0, 0)?;
        let mut pending_lead = Vec::new();
        if self.sw(&[0xEF, 0xBB, 0xBF]) {
            self.has_raw_utf8_bom = true;
            pending_lead.push(TriviaPiece::new(TrK::Other, false, 0, 3)?);
            self.pos = 3;
        }
        if self.sw(b"<?xml")
            && self
                .bytes()
                .get(self.pos + 5)
                .is_some_and(|&b| is_xml_ws(b))
        {
            let start = self.pos;
            let end = scan_xml_decl(
                self.bytes(),
                start,
                self.source_encoding,
                self.has_raw_utf8_bom,
            )?;
            self.pos = end;
            self.scan_same_line_trailing_into()?;
            self.emit_leaf_node(
                SK::XML_PI,
                TK::DIRECTIVE,
                start,
                end - start,
                &mut pending_lead,
                true,
            )?;
        }
        self.parse_misc_run(&mut pending_lead)?;
        if !self.sw(b"<") || self.sw(b"</") || self.sw(b"<!") || self.sw(b"<?") {
            return Err(EE::SyntaxError);
        }
        self.parse_start_or_empty_tag(&mut pending_lead)?;
        while !self.open_stack.is_empty() {
            self.parse_element_content_step(&mut pending_lead)?;
        }
        self.parse_misc_run(&mut pending_lead)?;
        if self.pos < self.bytes().len() {
            return Err(EE::SyntaxError);
        }
        self.push_tok(TK::EOF, 0, self.pos, 0, &pending_lead, &[])?;
        self.b.finish_node()?;
        Ok(self.b.finish()?)
    }

    fn parse_misc_run(&mut self, pending_lead: &mut Vec<TriviaPiece>) -> Result<(), EE> {
        loop {
            self.scan_ws_trivia(pending_lead)?;
            if self.pos >= self.bytes().len() {
                return Ok(());
            }
            if self.sw(b"<!--") {
                let c_end = scan_comment_end(self.bytes(), self.pos)?;
                TriviaPiece::push_split(
                    pending_lead,
                    TrK::BlockComment,
                    false,
                    self.pos,
                    c_end - self.pos,
                )?;
                self.pos = c_end;
            } else if self.sw(b"<?") {
                self.parse_pi(pending_lead, false)?;
            } else if self.sw(b"<!") {
                return Err(EE::SyntaxError);
            } else {
                return Ok(());
            }
        }
    }

    fn parse_pi(&mut self, pending_lead: &mut Vec<TriviaPiece>, preserve: bool) -> Result<(), EE> {
        let start = self.pos;
        let (_, end, _, _) = scan_pi_span(self.bytes(), start)?;
        self.pos = end;
        self.trail_scratch.clear();
        if !preserve {
            self.scan_same_line_trailing_into()?;
        }
        self.emit_leaf_node(SK::XML_PI, TK::PI, start, end - start, pending_lead, true)
    }

    fn parse_start_or_empty_tag(&mut self, pending_lead: &mut Vec<TriviaPiece>) -> Result<(), EE> {
        if self.open_stack.len() >= self.max_depth {
            return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
        }
        let (lt_pos, ns_start) = (self.pos, self.pos + 1);
        let ns_end = scan_name_end(self.bytes(), ns_start)?.0;
        if ns_end == ns_start {
            return Err(EE::SyntaxError);
        }
        self.pos = ns_end;
        self.attrs.clear();
        self.attr_trivia.clear();
        self.attr_dec.clear();
        self.lead_scratch.clear();

        loop {
            let lead = self.scan_attr_ws()?;
            if self.sw(b">") || self.sw(b"/>") {
                self.lead_scratch
                    .extend_from_slice(&self.attr_trivia[lead.0..lead.1]);
                self.attr_trivia.truncate(lead.0);
                break;
            }
            if lead.0 == lead.1 {
                return Err(EE::SyntaxError);
            }
            let a_lo = self.pos;
            let a_hi = scan_name_end(self.bytes(), a_lo)?.0;
            if a_hi == a_lo {
                return Err(EE::SyntaxError);
            }
            self.pos = a_hi;
            let eq_lead = self.scan_attr_ws()?;
            if self.peek() != Some(b'=') {
                return Err(EE::SyntaxError);
            }
            let eq_pos = self.pos;
            self.pos += 1;
            let eq_trail = self.scan_attr_ws()?;
            let Some(quote @ (b'"' | b'\'')) = self.peek() else {
                return Err(EE::SyntaxError);
            };
            let val_lo = self.pos;
            let val_hi = scan_attr_value_end(self.bytes(), val_lo, quote)?.0;
            let (dec, dec_in_buf) = match decode_xml_attr(&self.bytes()[val_lo + 1..val_hi - 1])? {
                Cow::Borrowed(_) => ((val_lo + 1, val_hi - 1), false),
                Cow::Owned(v) => {
                    let dlo = self.attr_dec.len();
                    self.attr_dec.extend_from_slice(&v);
                    ((dlo, self.attr_dec.len()), true)
                }
            };
            self.pos = val_hi;
            self.attrs.push(ParsedAttrSpan {
                lead,
                name: (a_lo, a_hi),
                eq_lead,
                eq_pos,
                eq_trail,
                val: (val_lo, val_hi),
                dec,
                single_quoted: quote == b'\'',
                dec_in_buf,
            });
        }

        let is_empty = self.sw(b"/>");
        let (close_pos, close_len) = (self.pos, 1 + usize::from(is_empty));
        self.pos += close_len;

        let mut xml_space_override = None;
        let (src, n_attrs) = (self.b.source_bytes(), self.attrs.len());
        if n_attrs == 0 {
            self.ns
                .push_and_validate_tag_parsed(&src[ns_start..ns_end], &[])?;
        } else {
            let (mut stack, mut heap) = ([(b"".as_slice(), b"".as_slice()); 8], Vec::new());
            let dst: &mut [(&[u8], &[u8])] = if n_attrs <= 8 {
                &mut stack[..n_attrs]
            } else {
                heap.resize(n_attrs, (b"".as_slice(), b"".as_slice()));
                &mut heap
            };
            for (slot, a) in dst.iter_mut().zip(&self.attrs) {
                let name = &src[a.name.0..a.name.1];
                let val = if a.dec_in_buf {
                    &self.attr_dec[a.dec.0..a.dec.1]
                } else {
                    &src[a.dec.0..a.dec.1]
                };
                if name == b"xml:space" {
                    xml_space_override = match val {
                        b"preserve" => Some(true),
                        b"default" => Some(false),
                        _ => xml_space_override,
                    };
                }
                *slot = (name, val);
            }
            self.ns
                .push_and_validate_tag_parsed(&src[ns_start..ns_end], dst)?;
        }

        let parent_preserve = self.open_stack.last().is_some_and(|f| f.2);
        let elem_preserve = xml_space_override.unwrap_or(parent_preserve);
        self.trail_scratch.clear();
        if !if is_empty {
            parent_preserve
        } else {
            elem_preserve
        } {
            self.scan_same_line_trailing_into()?;
        }

        let elem_flags = if elem_preserve {
            NF::XML_SPACE_PRESERVE
        } else {
            0
        };
        self.b.start_node(SK::XML_ELEMENT, elem_flags, 0)?;
        self.b.start_node(
            if is_empty {
                SK::XML_EMPTY_TAG
            } else {
                SK::XML_OPEN_TAG
            },
            0,
            0,
        )?;
        self.push_tok(TK::PUNCT, 0, lt_pos, 1, pending_lead, &[])?;
        pending_lead.clear();
        self.push_tok(TK::IDENT, 0, ns_start, ns_end - ns_start, &[], &[])?;
        for a in &self.attrs {
            self.b.start_node(SK::XML_ATTR, 0, 0)?;
            let al = &self.attr_trivia[a.lead.0..a.lead.1];
            self.b.push_token(
                TK::IDENT,
                0,
                SpanRef::source(a.name.0, a.name.1 - a.name.0)?,
                al,
                &[],
            )?;
            let (eql, eqt) = (
                &self.attr_trivia[a.eq_lead.0..a.eq_lead.1],
                &self.attr_trivia[a.eq_trail.0..a.eq_trail.1],
            );
            self.b
                .push_token(TK::PUNCT, 0, SpanRef::source(a.eq_pos, 1)?, eql, eqt)?;
            let qf = if a.single_quoted {
                TF::SINGLE_QUOTED
            } else {
                TF::DOUBLE_QUOTED
            };
            self.b.push_token(
                TK::STRING,
                qf,
                SpanRef::source(a.val.0, a.val.1 - a.val.0)?,
                &[],
                &[],
            )?;
            self.b.finish_node()?;
        }
        self.b.push_token(
            TK::PUNCT,
            0,
            SpanRef::source(close_pos, close_len)?,
            &self.lead_scratch,
            &self.trail_scratch,
        )?;
        self.lead_scratch.clear();
        self.trail_scratch.clear();
        self.b.finish_node()?;

        if let Some(parent) = self.open_stack.last_mut() {
            parent.3 = false;
        }
        if is_empty {
            self.b.finish_node()?;
            self.ns.pop();
        } else {
            self.open_stack
                .push((ns_start, ns_end, elem_preserve, false));
        }
        Ok(())
    }

    fn parse_element_content_step(
        &mut self,
        pending_lead: &mut Vec<TriviaPiece>,
    ) -> Result<(), EE> {
        let (preserve, in_char_data) = self
            .open_stack
            .last()
            .map_or((false, false), |f| (f.2, f.3));
        if self.pos >= self.bytes().len() {
            return Err(EE::SyntaxError);
        }
        if self.peek() != Some(b'<') {
            let start = self.pos;
            let text_end = scan_text_end(self.bytes(), start)?.0;
            let next_is_cdata = self.bytes()[text_end..].starts_with(b"<![CDATA[");
            if !preserve
                && !in_char_data
                && !next_is_cdata
                && self.bytes()[start..text_end].iter().all(|&b| is_xml_ws(b))
            {
                return self.scan_ws_trivia(pending_lead);
            }
            if let Some(frame) = self.open_stack.last_mut() {
                frame.3 = true;
            }
            self.pos = text_end;
            return self.emit_leaf_node(
                SK::XML_TEXT,
                TK::TEXT,
                start,
                text_end - start,
                pending_lead,
                false,
            );
        }
        if self.sw(b"</") {
            return self.parse_close_tag(pending_lead);
        }
        if self.sw(b"<!--") {
            if let Some(frame) = self.open_stack.last_mut() {
                frame.3 = false;
            }
            let c_end = scan_comment_end(self.bytes(), self.pos)?;
            TriviaPiece::push_split(
                pending_lead,
                TrK::BlockComment,
                false,
                self.pos,
                c_end - self.pos,
            )?;
            self.pos = c_end;
            return Ok(());
        }
        if self.sw(b"<![CDATA[") {
            if let Some(frame) = self.open_stack.last_mut() {
                frame.3 = true;
            }
            let (start, end) = (self.pos, find_cdata_end(self.bytes(), self.pos + 9)?);
            self.pos = end;
            return self.emit_leaf_node(
                SK::XML_CDATA,
                TK::CDATA,
                start,
                end - start,
                pending_lead,
                false,
            );
        }
        if self.sw(b"<?") {
            if let Some(frame) = self.open_stack.last_mut() {
                frame.3 = false;
            }
            return self.parse_pi(pending_lead, preserve);
        }
        if self.sw(b"<!") {
            return Err(EE::SyntaxError);
        }
        self.parse_start_or_empty_tag(pending_lead)
    }

    fn parse_close_tag(&mut self, pending_lead: &mut Vec<TriviaPiece>) -> Result<(), EE> {
        let (open_pos, ns_start) = (self.pos, self.pos + 2);
        let ns_end = scan_name_end(self.bytes(), ns_start)?.0;
        let open = self.open_stack.pop().ok_or(EE::SyntaxError)?;
        if ns_end == ns_start || self.bytes()[ns_start..ns_end] != self.bytes()[open.0..open.1] {
            return Err(EE::SyntaxError);
        }
        self.pos = ns_end;
        let mut gt_lead = core::mem::take(&mut self.lead_scratch);
        gt_lead.clear();
        let res = self.scan_ws_trivia(&mut gt_lead);
        self.lead_scratch = gt_lead;
        res?;
        if self.peek() != Some(b'>') {
            return Err(EE::SyntaxError);
        }
        let gt_pos = self.pos;
        self.pos += 1;

        self.trail_scratch.clear();
        if !self.open_stack.last().is_some_and(|f| f.2) {
            self.scan_same_line_trailing_into()?;
        }
        self.b.start_node(SK::XML_CLOSE_TAG, 0, 0)?;
        self.push_tok(TK::PUNCT, 0, open_pos, 2, pending_lead, &[])?;
        pending_lead.clear();
        self.push_tok(TK::IDENT, 0, ns_start, ns_end - ns_start, &[], &[])?;
        self.b.push_token(
            TK::PUNCT,
            0,
            SpanRef::source(gt_pos, 1)?,
            &self.lead_scratch,
            &self.trail_scratch,
        )?;
        self.lead_scratch.clear();
        self.trail_scratch.clear();
        self.b.finish_node()?;
        self.b.finish_node()?;
        self.ns.pop();
        Ok(())
    }

    fn scan_same_line_trailing_into(&mut self) -> Result<(), EE> {
        let save = self.pos;
        let mut pieces = core::mem::take(&mut self.trail_scratch);
        pieces.clear();
        let mut saw_comment = false;
        let res = (|| -> Result<(), EE> {
            loop {
                let mut p = self.pos;
                scan_hws_trivia(self.bytes(), &mut p, &mut pieces)?;
                self.pos = p;
                if matches!(self.peek(), Some(b'\n' | b'\r')) {
                    let len = eol_len(self.bytes(), self.pos);
                    pieces.push(TriviaPiece::new(TrK::Newline, false, self.pos, len)?);
                    self.pos += len;
                    return Ok(());
                }
                if self.sw(b"<!--") {
                    let c_end = scan_comment_end(self.bytes(), self.pos)?;
                    if self.bytes()[self.pos..c_end]
                        .iter()
                        .any(|&b| matches!(b, b'\n' | b'\r'))
                    {
                        if !saw_comment {
                            self.pos = save;
                            pieces.clear();
                        }
                        return Ok(());
                    }
                    TriviaPiece::push_split(
                        &mut pieces,
                        TrK::BlockComment,
                        false,
                        self.pos,
                        c_end - self.pos,
                    )?;
                    (self.pos, saw_comment) = (c_end, true);
                    continue;
                }
                if (self.peek() == Some(b'<') || self.pos >= self.bytes().len()) && saw_comment {
                    while let Some(last) = pieces.pop_if(|p| p.kind().is_horizontal_ws()) {
                        self.pos = last.offset() as usize;
                    }
                    return Ok(());
                }
                self.pos = save;
                pieces.clear();
                return Ok(());
            }
        })();
        self.trail_scratch = pieces;
        res
    }

    fn scan_ws_trivia(&mut self, out: &mut Vec<TriviaPiece>) -> Result<(), EE> {
        let (bytes, mut i) = (self.bytes(), self.pos);
        while i < bytes.len() {
            match bytes[i] {
                b' ' | b'\t' => scan_hws_trivia(bytes, &mut i, out)?,
                b'\r' | b'\n' => {
                    let len = eol_len(bytes, i);
                    out.push(TriviaPiece::new(TrK::Newline, false, i, len)?);
                    i += len;
                }
                _ => break,
            }
        }
        self.pos = i;
        Ok(())
    }
}

macro_rules! byte_lut {
    (|$b:ident| $body:expr) => {{
        let (mut t, mut i) = ([0u8; 256], 0usize);
        while i < 256 {
            let $b = i as u8;
            t[i] = $body;
            i += 1;
        }
        t
    }};
}

/// ASCII QName classes: `0` stop, `1` start (`A-Za-z_`), `2` cont (`0-9-.`), `4` `:`, `8` >=0x80.
const NAME_LUT: [u8; 256] = byte_lut!(|b| match b {
    0x80..=0xFF => 8,
    b':' => 4,
    b'A'..=b'Z' | b'a'..=b'z' | b'_' => 1,
    b'0'..=b'9' | b'-' | b'.' => 2,
    _ => 0,
});

/// ASCII text classes: `0` normal non-ws, `1` ` ` / `\t` / `\n`, `2` special.
const TEXT_LUT: [u8; 256] = byte_lut!(|b| match b {
    b' ' | b'\t' | b'\n' => 1,
    b'<' | b'&' | b']' | 0x00..=0x1F | 0x80..=0xFF => 2,
    _ => 0,
});

/// ASCII attr value classes: `0` normal, `1` `"`, `2` `'`, `3` decode (`&\r\n\t`), `4` bad, `5` >=0x80.
const ATTR_LUT: [u8; 256] = byte_lut!(|b| match b {
    0x80..=0xFF => 5,
    b'"' => 1,
    b'\'' => 2,
    b'&' | b'\r' | b'\n' | b'\t' => 3,
    b'<' | 0x00..=0x1F => 4,
    _ => 0,
});

#[inline]
fn find_pair(bytes: &[u8], mut search: usize, b0: u8, b1: u8) -> Result<usize, EE> {
    loop {
        let pos = search + memchr::memchr(b0, &bytes[search..]).ok_or(EE::SyntaxError)?;
        if bytes.get(pos + 1) == Some(&b1) {
            return Ok(pos);
        }
        search = pos + 1;
    }
}

#[inline]
pub(crate) fn scan_comment_end(bytes: &[u8], start: usize) -> Result<usize, EE> {
    let end_dash = find_pair(bytes, start + 4, b'-', b'-')?;
    if bytes.get(end_dash + 2) != Some(&b'>') {
        return Err(EE::SyntaxError);
    }
    validate_xml_chars_slice(&bytes[start + 4..end_dash])?;
    Ok(end_dash + 3)
}

/// Validates an XMLDecl (`<?xml ...?>`) at `start` and returns its exclusive end offset.
pub(crate) fn scan_xml_decl(
    bytes: &[u8],
    start: usize,
    encoding: SourceEncoding,
    has_raw_utf8_bom: bool,
) -> Result<usize, EE> {
    let end = find_pi_end(bytes, start + 5)?;
    let body = &bytes[start + 5..end - 2];
    validate_xml_chars_slice(body)?;
    validate_xml_decl_body(body, encoding, has_raw_utf8_bom)?;
    Ok(end)
}

/// Scans and validates a processing instruction (`<?target data?>`) at `start`, returning
/// `(target_end, end, data_start, target_is_ascii)`.
pub(crate) fn scan_pi_span(bytes: &[u8], start: usize) -> Result<(usize, usize, usize, bool), EE> {
    let ts = start + 2;
    let (te, colon, t_asc) = scan_name_end(bytes, ts)?;
    if te == ts || colon || bytes[ts..te].eq_ignore_ascii_case(b"xml") {
        return Err(EE::SyntaxError);
    }
    let end = if bytes[te..].starts_with(b"?>") {
        te + 2
    } else if bytes.get(te).is_some_and(|&b| is_xml_ws(b)) {
        find_pi_end(bytes, te + 1)?
    } else {
        return Err(EE::SyntaxError);
    };
    let rest = &bytes[te..end - 2];
    validate_xml_chars_slice(rest)?;
    let ds = te
        + rest
            .iter()
            .position(|&b| !is_xml_ws(b))
            .unwrap_or(rest.len());
    Ok((te, end, ds, t_asc))
}

#[inline]
pub(crate) fn find_pi_end(bytes: &[u8], from: usize) -> Result<usize, EE> {
    Ok(find_pair(bytes, from, b'?', b'>')? + 2)
}

#[inline]
pub(crate) fn find_cdata_end(bytes: &[u8], inner_start: usize) -> Result<usize, EE> {
    let mut search = inner_start;
    loop {
        let pos = find_pair(bytes, search, b']', b']')?;
        if bytes.get(pos + 2) == Some(&b'>') {
            validate_xml_chars_slice(&bytes[inner_start..pos])?;
            return Ok(pos + 3);
        }
        search = pos + 1;
    }
}

/// Scans and validates an XML 1.0 QName (`NCName` or `NCName:NCName`), returning
/// `(end, has_colon, is_ascii)`.
#[inline]
pub(crate) fn scan_name_end(bytes: &[u8], start: usize) -> Result<(usize, bool, bool), EE> {
    if let Some(&b0) = bytes.get(start)
        && NAME_LUT[b0 as usize] == 1
    {
        let mut i = start + 1;
        while i < bytes.len() {
            let cls = NAME_LUT[bytes[i] as usize];
            if cls.wrapping_sub(1) >= 2 {
                if cls == 0 {
                    return Ok((i, false, true));
                }
                return scan_name_end_slow(bytes, i, false, false, true);
            }
            i += 1;
        }
        return Ok((i, false, true));
    }
    scan_name_end_slow(bytes, start, true, false, true)
}

#[cold]
fn scan_name_end_slow(
    bytes: &[u8],
    mut i: usize,
    mut expect_start: bool,
    mut saw_colon: bool,
    mut is_ascii: bool,
) -> Result<(usize, bool, bool), EE> {
    while i < bytes.len() {
        let b = bytes[i];
        if b < 0x80 {
            if b == b':' {
                if expect_start || saw_colon {
                    return Err(EE::SyntaxError);
                }
                (saw_colon, expect_start, i) = (true, true, i + 1);
                continue;
            }
            let cls = NAME_LUT[b as usize];
            if if expect_start {
                cls != 1
            } else {
                cls != 1 && cls != 2
            } {
                break;
            }
            i += 1;
        } else {
            let w = match b {
                0xC2..=0xDF => 2,
                0xE0..=0xEF => 3,
                0xF0..=0xF4 => 4,
                _ => return Err(EE::SyntaxError),
            };
            let ch = core::str::from_utf8(bytes.get(i..i + w).ok_or(EE::SyntaxError)?)
                .map_err(|_| EE::SyntaxError)?
                .chars()
                .next()
                .ok_or(EE::SyntaxError)?;
            if !if expect_start {
                super::is_ncname_start_char(ch)
            } else {
                super::is_ncname_char(ch)
            } {
                break;
            }
            (is_ascii, i) = (false, i + w);
        }
        expect_start = false;
    }
    if saw_colon && expect_start {
        return Err(EE::SyntaxError);
    }
    Ok((i, saw_colon, is_ascii))
}

#[inline(always)]
const fn swar_xml_attr_stop(w: u64, quote: u8) -> u64 {
    const HI: u64 = 0x8080_8080_8080_8080;
    const LO: u64 = 0x0101_0101_0101_0101;
    let q = w ^ (LO * quote as u64);
    let lt = w ^ (LO * b'<' as u64);
    let amp = w ^ (LO * b'&' as u64);
    (w | w.wrapping_sub(LO * 0x20)
        | (q.wrapping_sub(LO) & !q)
        | (lt.wrapping_sub(LO) & !lt)
        | (amp.wrapping_sub(LO) & !amp))
        & HI
}

#[inline(always)]
const fn swar_xml_text_stop(w: u64) -> u64 {
    const HI: u64 = 0x8080_8080_8080_8080;
    const LO: u64 = 0x0101_0101_0101_0101;
    let lt = w ^ (LO * b'<' as u64);
    let amp = w ^ (LO * b'&' as u64);
    let rb = w ^ (LO * b']' as u64);
    (w | w.wrapping_sub(LO * 0x20)
        | (lt.wrapping_sub(LO) & !lt)
        | (amp.wrapping_sub(LO) & !amp)
        | (rb.wrapping_sub(LO) & !rb))
        & HI
}

/// Scans a quoted attribute value starting at `quote_pos`, returning `(end, is_ascii, needs_decode)`.
#[inline]
pub(crate) fn scan_attr_value_end(
    bytes: &[u8],
    quote_pos: usize,
    quote: u8,
) -> Result<(usize, bool, bool), EE> {
    let mut i = quote_pos + 1;
    let (chunks, _) = bytes[i..].as_chunks::<8>();
    for c in chunks {
        let m = swar_xml_attr_stop(u64::from_le_bytes(*c), quote);
        if m != 0 {
            i += (m.trailing_zeros() >> 3) as usize;
            if bytes[i] == quote {
                return Ok((i + 1, true, false));
            }
            return scan_attr_value_end_slow(bytes, quote_pos, i, quote);
        }
        i += 8;
    }
    while i < bytes.len() {
        let b = bytes[i];
        if b == quote {
            return Ok((i + 1, true, false));
        }
        if !(0x20..0x80).contains(&b) || b == b'<' || b == b'&' {
            return scan_attr_value_end_slow(bytes, quote_pos, i, quote);
        }
        i += 1;
    }
    Err(EE::SyntaxError)
}

#[cold]
fn scan_attr_value_end_slow(
    bytes: &[u8],
    quote_pos: usize,
    mut i: usize,
    quote: u8,
) -> Result<(usize, bool, bool), EE> {
    let (mut is_ascii, mut needs_decode) = (true, false);
    while i < bytes.len() {
        let b = bytes[i];
        match ATTR_LUT[b as usize] {
            0 => {
                i += 1;
                while i < bytes.len() && ATTR_LUT[bytes[i] as usize] == 0 {
                    i += 1;
                }
            }
            1 | 2 => {
                if b == quote {
                    if !is_ascii {
                        validate_xml_chars_unicode(&bytes[quote_pos + 1..i])?;
                    }
                    return Ok((i + 1, is_ascii, needs_decode));
                }
                i += 1;
            }
            3 => {
                needs_decode = true;
                i += if b == b'&' {
                    decode_xml_ref(&bytes[i..])?.1
                } else {
                    1
                };
            }
            5 => (is_ascii, i) = (false, i + 1),
            _ => return Err(EE::SyntaxError),
        }
    }
    Err(EE::SyntaxError)
}

/// Scans character data up to `<`, returning `(end, is_ascii, has_amp_or_cr, raw_ws_only)`.
#[inline]
pub(crate) fn scan_text_end(bytes: &[u8], start: usize) -> Result<(usize, bool, bool, bool), EE> {
    let mut i = start;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n') {
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'<' {
        return Ok((i, true, false, true));
    }
    if i < bytes.len() && (0x20..0x80).contains(&bytes[i]) && !matches!(bytes[i], b'&' | b']') {
        let (chunks, _) = bytes[i..].as_chunks::<8>();
        for c in chunks {
            let m = swar_xml_text_stop(u64::from_le_bytes(*c));
            if m != 0 {
                i += (m.trailing_zeros() >> 3) as usize;
                if bytes[i] == b'<' {
                    return Ok((i, true, false, false));
                }
                return scan_text_end_slow(bytes, start, i, false);
            }
            i += 8;
        }
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'<' {
                return Ok((i, true, false, false));
            }
            if !(0x20..0x80).contains(&b) || b == b'&' || b == b']' {
                return scan_text_end_slow(bytes, start, i, false);
            }
            i += 1;
        }
        return Ok((i, true, false, false));
    }
    scan_text_end_slow(bytes, start, i, true)
}

#[cold]
fn scan_text_end_slow(
    bytes: &[u8],
    start: usize,
    mut i: usize,
    mut raw_ws_only: bool,
) -> Result<(usize, bool, bool, bool), EE> {
    let (mut is_ascii, mut has_amp_or_cr) = (true, false);
    while i < bytes.len() {
        let b = bytes[i];
        match TEXT_LUT[b as usize] {
            0 => {
                (raw_ws_only, i) = (false, i + 1);
                while i < bytes.len() && TEXT_LUT[bytes[i] as usize] == 0 {
                    i += 1;
                }
            }
            1 => i += 1,
            _ => match b {
                b'<' => break,
                b'\r' => (has_amp_or_cr, i) = (true, i + 1),
                b'&' => {
                    (raw_ws_only, has_amp_or_cr) = (false, true);
                    i += decode_xml_ref(&bytes[i..])?.1;
                }
                b']' if !bytes[i..].starts_with(b"]]>") => (raw_ws_only, i) = (false, i + 1),
                0x80..=0xFF => (raw_ws_only, is_ascii, i) = (false, false, i + 1),
                _ => return Err(EE::SyntaxError),
            },
        }
    }
    if !is_ascii {
        validate_xml_chars_unicode(&bytes[start..i])?;
    }
    Ok((i, is_ascii, has_amp_or_cr, raw_ws_only))
}

#[inline]
pub(crate) fn validate_xml_chars_slice(bytes: &[u8]) -> Result<(), EE> {
    let mut non_ascii = false;
    for &b in bytes {
        if b >= 0x80 {
            non_ascii = true;
        } else if b < 0x20 && !matches!(b, b'\t' | b'\n' | b'\r') {
            return Err(EE::SyntaxError);
        }
    }
    if non_ascii {
        validate_xml_chars_unicode(bytes)?;
    }
    Ok(())
}

#[cold]
fn validate_xml_chars_unicode(bytes: &[u8]) -> Result<(), EE> {
    let s = core::str::from_utf8(bytes).map_err(|_| EE::SyntaxError)?;
    s.chars()
        .all(is_xml_char)
        .then_some(())
        .ok_or(EE::SyntaxError)
}

#[inline]
fn scan_hws_trivia(
    bytes: &[u8],
    i: &mut usize,
    out: &mut Vec<TriviaPiece>,
) -> Result<(), CstLimitError> {
    while let Some(&b @ (b' ' | b'\t')) = bytes.get(*i) {
        let s = *i;
        while bytes.get(*i) == Some(&b) {
            *i += 1;
        }
        TriviaPiece::push_split(
            out,
            if b == b'\t' { TrK::Tab } else { TrK::Space },
            false,
            s,
            *i - s,
        )?;
    }
    Ok(())
}

/// Validates XML 1.0 XMLDecl pseudo-attributes (`version`, optional `encoding`, `standalone`).
pub(crate) fn validate_xml_decl_body(
    body: &[u8],
    encoding: SourceEncoding,
    has_raw_utf8_bom: bool,
) -> Result<(), EE> {
    let mut i = 0;
    let skip_ws = |idx: &mut usize| -> bool {
        let s = *idx;
        while *idx < body.len() && is_xml_ws(body[*idx]) {
            *idx += 1;
        }
        *idx > s
    };
    let read_pseudo = |idx: &mut usize, expected: &[u8]| -> Result<Option<&[u8]>, EE> {
        if !body[*idx..].starts_with(expected) {
            return Ok(None);
        }
        *idx += expected.len();
        skip_ws(idx);
        if body.get(*idx) != Some(&b'=') {
            return Err(EE::SyntaxError);
        }
        *idx += 1;
        skip_ws(idx);
        let Some(&q @ (b'"' | b'\'')) = body.get(*idx) else {
            return Err(EE::SyntaxError);
        };
        *idx += 1;
        let vs = *idx;
        while *idx < body.len() && body[*idx] != q {
            *idx += 1;
        }
        if *idx >= body.len() {
            return Err(EE::SyntaxError);
        }
        let val = &body[vs..*idx];
        *idx += 1;
        Ok(Some(val))
    };

    if !skip_ws(&mut i) {
        return Err(EE::SyntaxError);
    }
    let ver = read_pseudo(&mut i, b"version")?.ok_or(EE::SyntaxError)?;
    if !ver.starts_with(b"1.") || ver.len() < 3 || !ver[2..].iter().all(u8::is_ascii_digit) {
        return Err(EE::SyntaxError);
    }
    let mut had_ws = skip_ws(&mut i);
    if let Some(enc) = read_pseudo(&mut i, b"encoding")? {
        if !had_ws
            || enc.is_empty()
            || !enc[0].is_ascii_alphabetic()
            || !enc[1..]
                .iter()
                .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        {
            return Err(EE::SyntaxError);
        }
        let ok = match encoding {
            SourceEncoding::Utf8 { has_bom } if has_bom || has_raw_utf8_bom => {
                enc.eq_ignore_ascii_case(b"utf-8")
            }
            SourceEncoding::Utf16Le { has_bom: true } => {
                enc.eq_ignore_ascii_case(b"utf-16") || enc.eq_ignore_ascii_case(b"utf-16le")
            }
            SourceEncoding::Utf16Be { has_bom: true } => {
                enc.eq_ignore_ascii_case(b"utf-16") || enc.eq_ignore_ascii_case(b"utf-16be")
            }
            _ => true,
        };
        if !ok {
            return Err(EE::SyntaxError);
        }
        had_ws = skip_ws(&mut i);
    }
    if let Some(sa) = read_pseudo(&mut i, b"standalone")? {
        if !had_ws || !matches!(sa, b"yes" | b"no") {
            return Err(EE::SyntaxError);
        }
        let _ = skip_ws(&mut i);
    }
    (i == body.len()).then_some(()).ok_or(EE::SyntaxError)
}
