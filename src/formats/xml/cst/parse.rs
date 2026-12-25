//! Iterative lossless XML 1.0 + Namespaces CST parser with strict well-formedness, DTD/ENTITY
//! fail-fast rejection, depth capping, and 4-zone trivia attachment.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use super::ns::NsScopeStack;
use super::{
    MAX_XML_DEPTH, decode_xml_attr, decode_xml_ref, is_valid_ncname, is_xml_char, is_xml_ws,
};
use crate::model::cst::helpers::eol_len;
use crate::model::cst::layout::EditError;
use crate::model::cst::source::{SourceBuf, SourceEncoding, SpanRef};
use crate::model::cst::tree::{
    CstBuilder, CstTree, TriviaKind, TriviaPiece, node_flags, token_flags,
};
use crate::model::cst::{CstLimitError, FormatId, SyntaxKind, TokenKind};

/// Parses `src` into a lossless XML 1.0 + Namespaces [`CstTree`] with [`MAX_XML_DEPTH`].
pub fn parse_xml_cst(src: SourceBuf) -> Result<CstTree, EditError> {
    parse_xml_cst_with_depth(src, MAX_XML_DEPTH)
}

/// Parses `src` into a lossless XML 1.0 + Namespaces [`CstTree`] enforcing `max_depth`.
pub fn parse_xml_cst_with_depth(src: SourceBuf, max_depth: usize) -> Result<CstTree, EditError> {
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
        close_lead_scratch: Vec::with_capacity(4),
        gt_lead_scratch: Vec::with_capacity(4),
        attr_trivia_buf: Vec::with_capacity(16),
        attr_decoded_buf: Vec::with_capacity(64),
        parsed_attrs: Vec::with_capacity(8),
    }
    .parse_document()
}

#[derive(Clone, Copy)]
struct OpenElem(usize, usize, bool);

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
    open_stack: Vec<OpenElem>,
    trail_scratch: Vec<TriviaPiece>,
    close_lead_scratch: Vec<TriviaPiece>,
    gt_lead_scratch: Vec<TriviaPiece>,
    attr_trivia_buf: Vec<TriviaPiece>,
    attr_decoded_buf: Vec<u8>,
    parsed_attrs: Vec<ParsedAttrSpan>,
}

impl XmlParser {
    #[inline]
    fn bytes(&self) -> &[u8] {
        self.b.source_bytes()
    }
    #[inline]
    fn rem(&self) -> &[u8] {
        &self.bytes()[self.pos..]
    }
    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes().get(self.pos).copied()
    }
    #[inline]
    fn starts_with(&self, pat: &[u8]) -> bool {
        self.rem().starts_with(pat)
    }

    #[inline]
    fn scan_attr_ws(&mut self) -> Result<(usize, usize), EditError> {
        let lo = self.attr_trivia_buf.len();
        let mut tmp = core::mem::take(&mut self.attr_trivia_buf);
        let res = self.scan_ws_trivia(&mut tmp);
        let hi = tmp.len();
        self.attr_trivia_buf = tmp;
        res?;
        Ok((lo, hi))
    }

    #[inline]
    fn push_src_tok(
        &mut self,
        kind: TokenKind,
        flags: u8,
        start: usize,
        len: usize,
        lead: &[TriviaPiece],
        trail: &[TriviaPiece],
    ) -> Result<(), EditError> {
        self.b
            .push_token(kind, flags, SpanRef::source(start, len)?, lead, trail)?;
        Ok(())
    }

    #[inline]
    fn emit_single_tok_node(
        &mut self,
        node_kind: SyntaxKind,
        tok_kind: TokenKind,
        start: usize,
        len: usize,
        lead: &mut Vec<TriviaPiece>,
        use_trail: bool,
    ) -> Result<(), EditError> {
        self.b.start_node(node_kind, 0, 0)?;
        let trail: &[TriviaPiece] = if use_trail { &self.trail_scratch } else { &[] };
        self.b
            .push_token(tok_kind, 0, SpanRef::source(start, len)?, lead, trail)?;
        lead.clear();
        if use_trail {
            self.trail_scratch.clear();
        }
        self.b.finish_node()?;
        Ok(())
    }

    fn parse_document(mut self) -> Result<CstTree, EditError> {
        self.b.start_node(SyntaxKind::XML_DOCUMENT, 0, 0)?;
        let mut pending_lead = Vec::new();
        if self.starts_with(&[0xEF, 0xBB, 0xBF]) {
            self.has_raw_utf8_bom = true;
            pending_lead.push(TriviaPiece::new(TriviaKind::Other, false, 0, 3)?);
            self.pos = 3;
        }
        if self.starts_with(b"<?xml")
            && self
                .bytes()
                .get(self.pos + 5)
                .is_some_and(|&b| is_xml_ws(b))
        {
            self.parse_xml_decl(&mut pending_lead)?;
        }
        self.parse_misc_run(&mut pending_lead)?;
        if self.pos >= self.bytes().len()
            || !self.starts_with(b"<")
            || self.starts_with(b"</")
            || self.starts_with(b"<!")
            || self.starts_with(b"<?")
        {
            return Err(EditError::SyntaxError);
        }
        self.parse_start_or_empty_tag(&mut pending_lead)?;
        while !self.open_stack.is_empty() {
            self.parse_element_content_step(&mut pending_lead)?;
        }
        self.parse_misc_run(&mut pending_lead)?;
        if self.pos < self.bytes().len() {
            return Err(EditError::SyntaxError);
        }
        self.push_src_tok(TokenKind::EOF, 0, self.pos, 0, &pending_lead, &[])?;
        self.b.finish_node()?;
        Ok(self.b.finish()?)
    }

    fn parse_xml_decl(&mut self, pending_lead: &mut Vec<TriviaPiece>) -> Result<(), EditError> {
        let start = self.pos;
        let end = self.find_pi_end(start + 5)?;
        let decl_body = &self.bytes()[start + 5..end - 2];
        validate_xml_chars_slice(decl_body)?;
        validate_xml_decl_body(decl_body, self.source_encoding, self.has_raw_utf8_bom)?;
        self.pos = end;
        self.scan_same_line_trailing_into()?;
        self.emit_single_tok_node(
            SyntaxKind::XML_PI,
            TokenKind::DIRECTIVE,
            start,
            end - start,
            pending_lead,
            true,
        )
    }

    fn parse_misc_run(&mut self, pending_lead: &mut Vec<TriviaPiece>) -> Result<(), EditError> {
        loop {
            self.scan_ws_trivia(pending_lead)?;
            if self.pos >= self.bytes().len() {
                return Ok(());
            }
            if self.starts_with(b"<!--") {
                let c_end = self.scan_comment_end()?;
                TriviaPiece::push_split(
                    pending_lead,
                    TriviaKind::BlockComment,
                    false,
                    self.pos,
                    c_end - self.pos,
                )?;
                self.pos = c_end;
            } else if self.starts_with(b"<?") {
                self.parse_pi(pending_lead, false)?;
            } else if self.starts_with(b"<!") {
                return Err(EditError::SyntaxError);
            } else {
                return Ok(());
            }
        }
    }

    fn parse_pi(
        &mut self,
        pending_lead: &mut Vec<TriviaPiece>,
        preserve_space: bool,
    ) -> Result<(), EditError> {
        let start = self.pos;
        let t_start = start + 2;
        let t_end = self.scan_name_end(t_start)?;
        if t_end == t_start {
            return Err(EditError::SyntaxError);
        }
        let target = core::str::from_utf8(&self.bytes()[t_start..t_end])
            .map_err(|_| EditError::SyntaxError)?;
        if !is_valid_ncname(target) || target.eq_ignore_ascii_case("xml") {
            return Err(EditError::SyntaxError);
        }
        let end = if self.bytes()[t_end..].starts_with(b"?>") {
            t_end + 2
        } else if self.bytes().get(t_end).is_some_and(|&b| is_xml_ws(b)) {
            self.find_pi_end(t_end + 1)?
        } else {
            return Err(EditError::SyntaxError);
        };
        validate_xml_chars_slice(&self.bytes()[t_end..end - 2])?;
        self.pos = end;
        self.trail_scratch.clear();
        if !preserve_space {
            self.scan_same_line_trailing_into()?;
        }
        self.emit_single_tok_node(
            SyntaxKind::XML_PI,
            TokenKind::PI,
            start,
            end - start,
            pending_lead,
            true,
        )
    }

    fn parse_start_or_empty_tag(
        &mut self,
        pending_lead: &mut Vec<TriviaPiece>,
    ) -> Result<(), EditError> {
        if self.open_stack.len() >= self.max_depth {
            return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
        }
        let lt_pos = self.pos;
        let name_start = lt_pos + 1;
        let name_end = self.scan_name_end(name_start)?;
        if name_end == name_start {
            return Err(EditError::SyntaxError);
        }
        self.pos = name_end;

        self.parsed_attrs.clear();
        self.attr_trivia_buf.clear();
        self.attr_decoded_buf.clear();
        self.close_lead_scratch.clear();

        loop {
            let lead = self.scan_attr_ws()?;
            if self.starts_with(b">") || self.starts_with(b"/>") {
                self.close_lead_scratch
                    .extend_from_slice(&self.attr_trivia_buf[lead.0..lead.1]);
                self.attr_trivia_buf.truncate(lead.0);
                break;
            }
            if lead.0 == lead.1 {
                return Err(EditError::SyntaxError);
            }
            let a_lo = self.pos;
            let a_hi = self.scan_name_end(a_lo)?;
            if a_hi == a_lo {
                return Err(EditError::SyntaxError);
            }
            self.pos = a_hi;
            let eq_lead = self.scan_attr_ws()?;
            if self.peek() != Some(b'=') {
                return Err(EditError::SyntaxError);
            }
            let eq_pos = self.pos;
            self.pos += 1;
            let eq_trail = self.scan_attr_ws()?;
            let Some(quote @ (b'"' | b'\'')) = self.peek() else {
                return Err(EditError::SyntaxError);
            };
            let val_lo = self.pos;
            let val_hi = self.scan_attr_value_end(val_lo, quote)?;
            let (dec, dec_in_buf) = match decode_xml_attr(&self.bytes()[val_lo + 1..val_hi - 1])? {
                alloc::borrow::Cow::Borrowed(_) => ((val_lo + 1, val_hi - 1), false),
                alloc::borrow::Cow::Owned(v) => {
                    let dlo = self.attr_decoded_buf.len();
                    self.attr_decoded_buf.extend_from_slice(&v);
                    ((dlo, self.attr_decoded_buf.len()), true)
                }
            };
            self.pos = val_hi;
            self.parsed_attrs.push(ParsedAttrSpan {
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

        let is_empty = self.starts_with(b"/>");
        let close_pos = self.pos;
        let close_len = 1 + usize::from(is_empty);
        self.pos += close_len;

        let mut xml_space_override: Option<bool> = None;
        let src = self.b.source_bytes();
        let n_attrs = self.parsed_attrs.len();
        if n_attrs == 0 {
            self.ns
                .push_and_validate_tag_parsed(&src[name_start..name_end], &[])?;
        } else {
            let dec_buf = &self.attr_decoded_buf;
            let mut stack_refs: [(&[u8], &[u8]); 8] = [(b"", b""); 8];
            let mut heap_refs: Vec<(&[u8], &[u8])> = Vec::new();
            let dst: &mut [(&[u8], &[u8])] = if n_attrs <= 8 {
                &mut stack_refs[..n_attrs]
            } else {
                heap_refs.resize(n_attrs, (b"", b""));
                &mut heap_refs
            };
            for (slot, a) in dst.iter_mut().zip(&self.parsed_attrs) {
                let name = &src[a.name.0..a.name.1];
                let val = if a.dec_in_buf {
                    &dec_buf[a.dec.0..a.dec.1]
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
                .push_and_validate_tag_parsed(&src[name_start..name_end], dst)?;
        }

        let parent_preserve = self.open_stack.last().is_some_and(|f| f.2);
        let elem_preserve = xml_space_override.unwrap_or(parent_preserve);
        let elem_flags = if elem_preserve {
            node_flags::XML_SPACE_PRESERVE
        } else {
            0
        };

        self.trail_scratch.clear();
        if !if is_empty {
            parent_preserve
        } else {
            elem_preserve
        } {
            self.scan_same_line_trailing_into()?;
        }

        self.b.start_node(SyntaxKind::XML_ELEMENT, elem_flags, 0)?;
        let tk = if is_empty {
            SyntaxKind::XML_EMPTY_TAG
        } else {
            SyntaxKind::XML_OPEN_TAG
        };
        self.b.start_node(tk, 0, 0)?;
        self.push_src_tok(TokenKind::PUNCT, 0, lt_pos, 1, pending_lead, &[])?;
        pending_lead.clear();
        self.push_src_tok(
            TokenKind::IDENT,
            0,
            name_start,
            name_end - name_start,
            &[],
            &[],
        )?;
        for a in &self.parsed_attrs {
            self.b.start_node(SyntaxKind::XML_ATTR, 0, 0)?;
            let al = &self.attr_trivia_buf[a.lead.0..a.lead.1];
            self.b.push_token(
                TokenKind::IDENT,
                0,
                SpanRef::source(a.name.0, a.name.1 - a.name.0)?,
                al,
                &[],
            )?;
            let (eql, eqt) = (
                &self.attr_trivia_buf[a.eq_lead.0..a.eq_lead.1],
                &self.attr_trivia_buf[a.eq_trail.0..a.eq_trail.1],
            );
            self.b
                .push_token(TokenKind::PUNCT, 0, SpanRef::source(a.eq_pos, 1)?, eql, eqt)?;
            let qf = if a.single_quoted {
                token_flags::SINGLE_QUOTED
            } else {
                token_flags::DOUBLE_QUOTED
            };
            self.b.push_token(
                TokenKind::STRING,
                qf,
                SpanRef::source(a.val.0, a.val.1 - a.val.0)?,
                &[],
                &[],
            )?;
            self.b.finish_node()?;
        }
        self.b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(close_pos, close_len)?,
            &self.close_lead_scratch,
            &self.trail_scratch,
        )?;
        self.close_lead_scratch.clear();
        self.trail_scratch.clear();
        self.b.finish_node()?;

        if is_empty {
            self.b.finish_node()?;
            self.ns.pop();
        } else {
            self.open_stack
                .push(OpenElem(name_start, name_end, elem_preserve));
        }
        Ok(())
    }

    fn parse_element_content_step(
        &mut self,
        pending_lead: &mut Vec<TriviaPiece>,
    ) -> Result<(), EditError> {
        let preserve = self.open_stack.last().is_some_and(|f| f.2);
        if self.pos >= self.bytes().len() {
            return Err(EditError::SyntaxError);
        }
        if self.peek() != Some(b'<') {
            let start = self.pos;
            let text_end = self.scan_text_end(start)?;
            if !preserve && self.bytes()[start..text_end].iter().all(|&b| is_xml_ws(b)) {
                return self.scan_ws_trivia(pending_lead);
            }
            self.pos = text_end;
            return self.emit_single_tok_node(
                SyntaxKind::XML_TEXT,
                TokenKind::TEXT,
                start,
                text_end - start,
                pending_lead,
                false,
            );
        }
        if self.starts_with(b"</") {
            return self.parse_close_tag(pending_lead);
        }
        if self.starts_with(b"<!--") {
            let c_end = self.scan_comment_end()?;
            TriviaPiece::push_split(
                pending_lead,
                TriviaKind::BlockComment,
                false,
                self.pos,
                c_end - self.pos,
            )?;
            self.pos = c_end;
            return Ok(());
        }
        if self.starts_with(b"<![CDATA[") {
            return self.parse_cdata(pending_lead);
        }
        if self.starts_with(b"<?") {
            return self.parse_pi(pending_lead, preserve);
        }
        if self.starts_with(b"<!") {
            return Err(EditError::SyntaxError);
        }
        self.parse_start_or_empty_tag(pending_lead)
    }

    fn parse_close_tag(&mut self, pending_lead: &mut Vec<TriviaPiece>) -> Result<(), EditError> {
        let open_pos = self.pos;
        let name_start = open_pos + 2;
        let name_end = self.scan_name_end(name_start)?;
        let open = self.open_stack.pop().ok_or(EditError::SyntaxError)?;
        if name_end == name_start
            || self.bytes()[name_start..name_end] != self.bytes()[open.0..open.1]
        {
            return Err(EditError::SyntaxError);
        }
        self.pos = name_end;
        let mut gt_lead = core::mem::take(&mut self.gt_lead_scratch);
        gt_lead.clear();
        let res = self.scan_ws_trivia(&mut gt_lead);
        self.gt_lead_scratch = gt_lead;
        res?;
        if self.peek() != Some(b'>') {
            return Err(EditError::SyntaxError);
        }
        let gt_pos = self.pos;
        self.pos += 1;

        self.trail_scratch.clear();
        if !self.open_stack.last().is_some_and(|f| f.2) {
            self.scan_same_line_trailing_into()?;
        }
        self.b.start_node(SyntaxKind::XML_CLOSE_TAG, 0, 0)?;
        self.push_src_tok(TokenKind::PUNCT, 0, open_pos, 2, pending_lead, &[])?;
        pending_lead.clear();
        self.push_src_tok(
            TokenKind::IDENT,
            0,
            name_start,
            name_end - name_start,
            &[],
            &[],
        )?;
        self.b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(gt_pos, 1)?,
            &self.gt_lead_scratch,
            &self.trail_scratch,
        )?;
        self.gt_lead_scratch.clear();
        self.trail_scratch.clear();
        self.b.finish_node()?;
        self.b.finish_node()?;
        self.ns.pop();
        Ok(())
    }

    fn parse_cdata(&mut self, pending_lead: &mut Vec<TriviaPiece>) -> Result<(), EditError> {
        let start = self.pos;
        let inner_start = start + 9;
        let rel = self.bytes()[inner_start..]
            .windows(3)
            .position(|w| w == b"]]>")
            .ok_or(EditError::SyntaxError)?;
        validate_xml_chars_slice(&self.bytes()[inner_start..inner_start + rel])?;
        let end = inner_start + rel + 3;
        self.pos = end;
        self.emit_single_tok_node(
            SyntaxKind::XML_CDATA,
            TokenKind::CDATA,
            start,
            end - start,
            pending_lead,
            false,
        )
    }

    /// Scans same-line trailing trivia into `self.trail_scratch` ONLY when no non-whitespace
    /// character data appears on the line before `<`.
    fn scan_same_line_trailing_into(&mut self) -> Result<(), EditError> {
        let save = self.pos;
        let mut pieces = core::mem::take(&mut self.trail_scratch);
        pieces.clear();
        let mut saw_comment = false;
        let res = (|| -> Result<(), EditError> {
            loop {
                let mut p = self.pos;
                scan_hws_trivia(self.bytes(), &mut p, &mut pieces)?;
                self.pos = p;
                if matches!(self.peek(), Some(b'\n' | b'\r')) {
                    let len = eol_len(self.bytes(), self.pos);
                    pieces.push(TriviaPiece::new(TriviaKind::Newline, false, self.pos, len)?);
                    self.pos += len;
                    return Ok(());
                }
                if self.starts_with(b"<!--") {
                    let c_end = self.scan_comment_end()?;
                    if self.bytes()[self.pos..c_end]
                        .iter()
                        .any(|&b| b == b'\n' || b == b'\r')
                    {
                        if !saw_comment {
                            self.pos = save;
                            pieces.clear();
                        }
                        return Ok(());
                    }
                    TriviaPiece::push_split(
                        &mut pieces,
                        TriviaKind::BlockComment,
                        false,
                        self.pos,
                        c_end - self.pos,
                    )?;
                    self.pos = c_end;
                    saw_comment = true;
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

    fn scan_ws_trivia(&mut self, out: &mut Vec<TriviaPiece>) -> Result<(), EditError> {
        let bytes = self.bytes();
        let mut i = self.pos;
        while i < bytes.len() {
            match bytes[i] {
                b' ' | b'\t' => scan_hws_trivia(bytes, &mut i, out)?,
                b'\r' | b'\n' => {
                    let len = eol_len(bytes, i);
                    out.push(TriviaPiece::new(TriviaKind::Newline, false, i, len)?);
                    i += len;
                }
                _ => break,
            }
        }
        self.pos = i;
        Ok(())
    }

    fn scan_comment_end(&self) -> Result<usize, EditError> {
        let bytes = self.bytes();
        let body_start = self.pos + 4;
        let end_dash = body_start
            + bytes[body_start..]
                .windows(2)
                .position(|w| w == b"--")
                .ok_or(EditError::SyntaxError)?;
        if bytes.get(end_dash + 2) != Some(&b'>') {
            return Err(EditError::SyntaxError);
        }
        validate_xml_chars_slice(&bytes[body_start..end_dash])?;
        Ok(end_dash + 3)
    }

    fn find_pi_end(&self, from: usize) -> Result<usize, EditError> {
        let rel = self.bytes()[from..]
            .windows(2)
            .position(|w| w == b"?>")
            .ok_or(EditError::SyntaxError)?;
        Ok(from + rel + 2)
    }

    /// Scans and validates an XML 1.0 QName (`NCName` or `NCName:NCName`) in one pass.
    fn scan_name_end(&self, start: usize) -> Result<usize, EditError> {
        let bytes = self.bytes();
        let (mut i, mut expect_start, mut saw_colon) = (start, true, false);
        while i < bytes.len() {
            let b = bytes[i];
            if b < 0x80 {
                if b == b':' {
                    if expect_start || saw_colon {
                        return Err(EditError::SyntaxError);
                    }
                    saw_colon = true;
                    expect_start = true;
                    i += 1;
                    continue;
                }
                let ok = if expect_start {
                    b.is_ascii_alphabetic() || b == b'_'
                } else {
                    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')
                };
                if !ok {
                    break;
                }
                i += 1;
            } else {
                let end = i + utf8_char_len(b).ok_or(EditError::SyntaxError)?;
                let ch = core::str::from_utf8(bytes.get(i..end).ok_or(EditError::SyntaxError)?)
                    .map_err(|_| EditError::SyntaxError)?
                    .chars()
                    .next()
                    .ok_or(EditError::SyntaxError)?;
                let ok = if expect_start {
                    super::is_ncname_start_char(ch)
                } else {
                    super::is_ncname_char(ch)
                };
                if !ok {
                    break;
                }
                i = end;
            }
            expect_start = false;
        }
        if saw_colon && expect_start {
            return Err(EditError::SyntaxError);
        }
        Ok(i)
    }

    fn scan_attr_value_end(&self, quote_pos: usize, quote: u8) -> Result<usize, EditError> {
        let bytes = self.bytes();
        let (mut i, mut has_non_ascii) = (quote_pos + 1, false);
        while i < bytes.len() {
            let b = bytes[i];
            if b == quote {
                if has_non_ascii {
                    validate_xml_chars_unicode(&bytes[quote_pos + 1..i])?;
                }
                return Ok(i + 1);
            }
            if b >= 0x80 {
                has_non_ascii = true;
                i += 1;
            } else if b == b'<' || (b < 0x20 && !matches!(b, b'\t' | b'\n' | b'\r')) {
                return Err(EditError::SyntaxError);
            } else if b == b'&' {
                i += decode_xml_ref(&bytes[i..])?.1;
            } else {
                i += 1;
            }
        }
        Err(EditError::SyntaxError)
    }

    fn scan_text_end(&self, start: usize) -> Result<usize, EditError> {
        let bytes = self.bytes();
        let (mut i, mut has_non_ascii) = (start, false);
        while i < bytes.len() {
            let b = bytes[i];
            if b >= 0x80 {
                has_non_ascii = true;
                i += 1;
            } else if b == b'<' {
                break;
            } else if (b == b']' && bytes[i..].starts_with(b"]]>"))
                || (b < 0x20 && !matches!(b, b'\t' | b'\n' | b'\r'))
            {
                return Err(EditError::SyntaxError);
            } else if b == b'&' {
                i += decode_xml_ref(&bytes[i..])?.1;
            } else {
                i += 1;
            }
        }
        if has_non_ascii {
            validate_xml_chars_unicode(&bytes[start..i])?;
        }
        Ok(i)
    }
}

#[inline]
fn validate_xml_chars_slice(bytes: &[u8]) -> Result<(), EditError> {
    let mut has_non_ascii = false;
    for &b in bytes {
        if b >= 0x80 {
            has_non_ascii = true;
        } else if b < 0x20 && !matches!(b, b'\t' | b'\n' | b'\r') {
            return Err(EditError::SyntaxError);
        }
    }
    if has_non_ascii {
        validate_xml_chars_unicode(bytes)?;
    }
    Ok(())
}

#[cold]
fn validate_xml_chars_unicode(bytes: &[u8]) -> Result<(), EditError> {
    let s = core::str::from_utf8(bytes).map_err(|_| EditError::SyntaxError)?;
    s.chars()
        .all(is_xml_char)
        .then_some(())
        .ok_or(EditError::SyntaxError)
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
        let kind = if b == b'\t' {
            TriviaKind::Tab
        } else {
            TriviaKind::Space
        };
        TriviaPiece::push_split(out, kind, false, s, *i - s)?;
    }
    Ok(())
}

#[inline]
const fn utf8_char_len(first: u8) -> Option<usize> {
    match first {
        0x00..=0x7F => Some(1),
        0xC2..=0xDF => Some(2),
        0xE0..=0xEF => Some(3),
        0xF0..=0xF4 => Some(4),
        _ => None,
    }
}

/// Validates XML 1.0 XMLDecl pseudo-attributes (`version`, optional `encoding`, `standalone`).
fn validate_xml_decl_body(
    body: &[u8],
    encoding: SourceEncoding,
    has_raw_utf8_bom: bool,
) -> Result<(), EditError> {
    let mut i = 0;
    let skip_ws = |idx: &mut usize| -> bool {
        let start = *idx;
        while *idx < body.len() && is_xml_ws(body[*idx]) {
            *idx += 1;
        }
        *idx > start
    };
    let read_pseudo = |idx: &mut usize, expected: &[u8]| -> Result<Option<&[u8]>, EditError> {
        if !body[*idx..].starts_with(expected) {
            return Ok(None);
        }
        *idx += expected.len();
        skip_ws(idx);
        if body.get(*idx) != Some(&b'=') {
            return Err(EditError::SyntaxError);
        }
        *idx += 1;
        skip_ws(idx);
        let Some(&q @ (b'"' | b'\'')) = body.get(*idx) else {
            return Err(EditError::SyntaxError);
        };
        *idx += 1;
        let val_start = *idx;
        while *idx < body.len() && body[*idx] != q {
            *idx += 1;
        }
        if *idx >= body.len() {
            return Err(EditError::SyntaxError);
        }
        let val = &body[val_start..*idx];
        *idx += 1;
        Ok(Some(val))
    };

    if !skip_ws(&mut i) {
        return Err(EditError::SyntaxError);
    }
    let ver = read_pseudo(&mut i, b"version")?.ok_or(EditError::SyntaxError)?;
    if !ver.starts_with(b"1.") || ver.len() < 3 || !ver[2..].iter().all(u8::is_ascii_digit) {
        return Err(EditError::SyntaxError);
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
            return Err(EditError::SyntaxError);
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
            return Err(EditError::SyntaxError);
        }
        had_ws = skip_ws(&mut i);
    }
    if let Some(sa) = read_pseudo(&mut i, b"standalone")? {
        if !had_ws || !matches!(sa, b"yes" | b"no") {
            return Err(EditError::SyntaxError);
        }
        let _ = skip_ws(&mut i);
    }
    (i == body.len())
        .then_some(())
        .ok_or(EditError::SyntaxError)
}
