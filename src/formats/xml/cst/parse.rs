//! Iterative lossless XML 1.0 + Namespaces CST parser with strict well-formedness, DTD/ENTITY
//! fail-fast rejection, depth capping, and 4-zone trivia attachment.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use super::ns::NsScopeStack;
use super::{
    MAX_XML_DEPTH, decode_xml_attr, decode_xml_ref, is_valid_ncname, is_valid_qname, is_xml_char,
    is_xml_ws,
};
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
    let parser = XmlParser {
        b: CstBuilder::new(FormatId::Xml, src),
        pos: 0,
        max_depth,
        source_encoding,
        has_raw_utf8_bom: false,
        ns: NsScopeStack::new(),
        open_stack: Vec::new(),
    };
    parser.parse_document()
}

struct OpenElem {
    name: Vec<u8>,
    preserve_space: bool,
}

struct XmlParser {
    b: CstBuilder,
    pos: usize,
    max_depth: usize,
    source_encoding: SourceEncoding,
    has_raw_utf8_bom: bool,
    ns: NsScopeStack,
    open_stack: Vec<OpenElem>,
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

    fn parse_document(mut self) -> Result<CstTree, EditError> {
        self.b.start_node(SyntaxKind::XML_DOCUMENT, 0, 0)?;

        let mut pending_lead = Vec::new();
        // Optional raw UTF-8 BOM at byte 0.
        if self.starts_with(&[0xEF, 0xBB, 0xBF]) {
            self.has_raw_utf8_bom = true;
            pending_lead.push(TriviaPiece::new(TriviaKind::Other, false, 0, 3)?);
            self.pos = 3;
        }

        // Optional XML declaration (`<?xml ...?>`) immediately at start (after optional BOM).
        if self.starts_with(b"<?xml")
            && self
                .bytes()
                .get(self.pos + 5)
                .is_some_and(|&b| is_xml_ws(b))
        {
            self.parse_xml_decl(&mut pending_lead)?;
        }

        // Prolog: whitespace, comments, PIs; reject DOCTYPE / ENTITY / CDATA / text.
        self.parse_misc_run(&mut pending_lead)?;
        if self.pos >= self.bytes().len() {
            return Err(EditError::SyntaxError);
        }
        if !self.starts_with(b"<")
            || self.starts_with(b"</")
            || self.starts_with(b"<!")
            || self.starts_with(b"<?")
        {
            return Err(EditError::SyntaxError);
        }

        // Parse the unique root element and its entire subtree iteratively.
        self.parse_start_or_empty_tag(&mut pending_lead)?;
        while !self.open_stack.is_empty() {
            self.parse_element_content_step(&mut pending_lead)?;
        }

        // Epilog: only whitespace, comments, and PIs allowed after root closes.
        self.parse_misc_run(&mut pending_lead)?;
        if self.pos < self.bytes().len() {
            return Err(EditError::SyntaxError);
        }

        // Trailing EOF sentinel carrying epilog comments & trailing whitespace.
        self.b.push_token(
            TokenKind::EOF,
            0,
            SpanRef::source(self.pos, 0)?,
            &pending_lead,
            &[],
        )?;
        self.b.finish_node()?;
        Ok(self.b.finish()?)
    }

    fn parse_xml_decl(&mut self, pending_lead: &mut Vec<TriviaPiece>) -> Result<(), EditError> {
        let start = self.pos;
        let end = self.find_pi_end(start + 5)?;
        let decl_body = &self.bytes()[start + 5..end - 2];
        let decl_str = core::str::from_utf8(decl_body).map_err(|_| EditError::SyntaxError)?;
        if !decl_str.chars().all(is_xml_char) {
            return Err(EditError::SyntaxError);
        }
        validate_xml_decl_body(decl_body, self.source_encoding, self.has_raw_utf8_bom)?;
        self.pos = end;
        let trail = self.scan_same_line_trailing()?;
        let lead = core::mem::take(pending_lead);
        self.b.start_node(SyntaxKind::XML_PI, 0, 0)?;
        self.b.push_token(
            TokenKind::DIRECTIVE,
            0,
            SpanRef::source(start, end - start)?,
            &lead,
            &trail,
        )?;
        self.b.finish_node()?;
        Ok(())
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
                // Fail-fast rejection of `<!DOCTYPE`, `<!ENTITY`, `<![CDATA[` in prolog/epilog.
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
        let body = core::str::from_utf8(&self.bytes()[t_end..end - 2])
            .map_err(|_| EditError::SyntaxError)?;
        if !body.chars().all(is_xml_char) {
            return Err(EditError::SyntaxError);
        }
        self.pos = end;
        let trail = if preserve_space {
            Vec::new()
        } else {
            self.scan_same_line_trailing()?
        };
        let lead = core::mem::take(pending_lead);
        self.b.start_node(SyntaxKind::XML_PI, 0, 0)?;
        self.b.push_token(
            TokenKind::PI,
            0,
            SpanRef::source(start, end - start)?,
            &lead,
            &trail,
        )?;
        self.b.finish_node()?;
        Ok(())
    }

    fn parse_start_or_empty_tag(
        &mut self,
        pending_lead: &mut Vec<TriviaPiece>,
    ) -> Result<(), EditError> {
        if self.open_stack.len() >= self.max_depth {
            return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
        }
        let lt_pos = self.pos;
        debug_assert_eq!(self.peek(), Some(b'<'));
        let name_start = lt_pos + 1;
        let name_end = self.scan_name_end(name_start)?;
        if name_end == name_start {
            return Err(EditError::SyntaxError);
        }
        let tag_name = self.bytes()[name_start..name_end].to_vec();
        self.pos = name_end;

        struct ParsedAttr {
            lead: Vec<TriviaPiece>,
            name_lo: usize,
            name_hi: usize,
            eq_lead: Vec<TriviaPiece>,
            eq_pos: usize,
            eq_trail: Vec<TriviaPiece>,
            val_lo: usize,
            val_hi: usize,
            single_quoted: bool,
            decoded: Vec<u8>,
        }
        let mut parsed_attrs: Vec<ParsedAttr> = Vec::new();
        let close_lead;

        loop {
            let mut ws = Vec::new();
            self.scan_ws_trivia(&mut ws)?;
            if self.starts_with(b">") || self.starts_with(b"/>") {
                close_lead = ws;
                break;
            }
            if ws.is_empty() {
                // XML 1.0 requires whitespace before every attribute.
                return Err(EditError::SyntaxError);
            }
            let a_lo = self.pos;
            let a_hi = self.scan_name_end(a_lo)?;
            if a_hi == a_lo {
                return Err(EditError::SyntaxError);
            }
            self.pos = a_hi;
            let mut eq_lead = Vec::new();
            self.scan_ws_trivia(&mut eq_lead)?;
            if self.peek() != Some(b'=') {
                return Err(EditError::SyntaxError);
            }
            let eq_pos = self.pos;
            self.pos += 1;
            let mut eq_trail = Vec::new();
            self.scan_ws_trivia(&mut eq_trail)?;
            let quote = match self.peek() {
                Some(q @ (b'"' | b'\'')) => q,
                _ => return Err(EditError::SyntaxError),
            };
            let val_lo = self.pos;
            let val_hi = self.scan_attr_value_end(val_lo, quote)?;
            let decoded = decode_xml_attr(&self.bytes()[val_lo + 1..val_hi - 1])?;
            self.pos = val_hi;
            parsed_attrs.push(ParsedAttr {
                lead: ws,
                name_lo: a_lo,
                name_hi: a_hi,
                eq_lead,
                eq_pos,
                eq_trail,
                val_lo,
                val_hi,
                single_quoted: quote == b'\'',
                decoded,
            });
        }

        let is_empty = self.starts_with(b"/>");
        let close_pos = self.pos;
        let close_len = if is_empty { 2 } else { 1 };
        self.pos += close_len;

        // Validate W3C Namespaces 1.0 (element QName, attr QNames, raw & expanded-QName dup attrs).
        let src = self.b.source_bytes();
        let mut attr_refs: Vec<(&[u8], &[u8])> = Vec::with_capacity(parsed_attrs.len());
        let mut xml_space_override: Option<bool> = None;
        for a in &parsed_attrs {
            let name = &src[a.name_lo..a.name_hi];
            if name == b"xml:space" {
                if a.decoded == b"preserve" {
                    xml_space_override = Some(true);
                } else if a.decoded == b"default" {
                    xml_space_override = Some(false);
                }
            }
            attr_refs.push((name, a.decoded.as_slice()));
        }
        self.ns.push_and_validate_tag(&tag_name, &attr_refs)?;

        let parent_preserve = self.open_stack.last().is_some_and(|f| f.preserve_space);
        let elem_preserve = xml_space_override.unwrap_or(parent_preserve);
        let elem_flags = if elem_preserve {
            node_flags::XML_SPACE_PRESERVE
        } else {
            0
        };

        let close_trail = if is_empty {
            if parent_preserve {
                Vec::new()
            } else {
                self.scan_same_line_trailing()?
            }
        } else if elem_preserve {
            Vec::new()
        } else {
            self.scan_same_line_trailing()?
        };

        let elem_lead = core::mem::take(pending_lead);
        self.b.start_node(SyntaxKind::XML_ELEMENT, elem_flags, 0)?;
        let tag_kind = if is_empty {
            SyntaxKind::XML_EMPTY_TAG
        } else {
            SyntaxKind::XML_OPEN_TAG
        };
        self.b.start_node(tag_kind, 0, 0)?;
        self.b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(lt_pos, 1)?,
            &elem_lead,
            &[],
        )?;
        self.b.push_token(
            TokenKind::IDENT,
            0,
            SpanRef::source(name_start, name_end - name_start)?,
            &[],
            &[],
        )?;
        for a in parsed_attrs {
            self.b.start_node(SyntaxKind::XML_ATTR, 0, 0)?;
            self.b.push_token(
                TokenKind::IDENT,
                0,
                SpanRef::source(a.name_lo, a.name_hi - a.name_lo)?,
                &a.lead,
                &[],
            )?;
            self.b.push_token(
                TokenKind::PUNCT,
                0,
                SpanRef::source(a.eq_pos, 1)?,
                &a.eq_lead,
                &a.eq_trail,
            )?;
            let qf = if a.single_quoted {
                token_flags::SINGLE_QUOTED
            } else {
                token_flags::DOUBLE_QUOTED
            };
            self.b.push_token(
                TokenKind::STRING,
                qf,
                SpanRef::source(a.val_lo, a.val_hi - a.val_lo)?,
                &[],
                &[],
            )?;
            self.b.finish_node()?;
        }
        self.b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(close_pos, close_len)?,
            &close_lead,
            &close_trail,
        )?;
        self.b.finish_node()?;

        if is_empty {
            self.b.finish_node()?;
            self.ns.pop();
        } else {
            self.open_stack.push(OpenElem {
                name: tag_name,
                preserve_space: elem_preserve,
            });
        }
        Ok(())
    }

    fn parse_element_content_step(
        &mut self,
        pending_lead: &mut Vec<TriviaPiece>,
    ) -> Result<(), EditError> {
        let preserve = self.open_stack.last().is_some_and(|f| f.preserve_space);
        if self.pos >= self.bytes().len() {
            return Err(EditError::SyntaxError);
        }

        if self.peek() != Some(b'<') {
            let start = self.pos;
            let text_end = self.scan_text_end(start)?;
            let slice = &self.bytes()[start..text_end];
            if !preserve && slice.iter().all(|&b| is_xml_ws(b)) {
                self.scan_ws_trivia(pending_lead)?;
                return Ok(());
            }
            self.pos = text_end;
            let lead = core::mem::take(pending_lead);
            self.b.start_node(SyntaxKind::XML_TEXT, 0, 0)?;
            self.b.push_token(
                TokenKind::TEXT,
                0,
                SpanRef::source(start, text_end - start)?,
                &lead,
                &[],
            )?;
            self.b.finish_node()?;
            return Ok(());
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
            // Reject `<!DOCTYPE`, `<!ENTITY`, or any other `<!` construct.
            return Err(EditError::SyntaxError);
        }
        self.parse_start_or_empty_tag(pending_lead)
    }

    fn parse_close_tag(&mut self, pending_lead: &mut Vec<TriviaPiece>) -> Result<(), EditError> {
        let open_pos = self.pos;
        let name_start = open_pos + 2;
        let name_end = self.scan_name_end(name_start)?;
        if name_end == name_start {
            return Err(EditError::SyntaxError);
        }
        let open = self.open_stack.pop().ok_or(EditError::SyntaxError)?;
        if &self.bytes()[name_start..name_end] != open.name.as_slice() {
            return Err(EditError::SyntaxError);
        }
        self.pos = name_end;
        let mut gt_lead = Vec::new();
        self.scan_ws_trivia(&mut gt_lead)?;
        if self.peek() != Some(b'>') {
            return Err(EditError::SyntaxError);
        }
        let gt_pos = self.pos;
        self.pos += 1;

        let parent_preserve = self.open_stack.last().is_some_and(|f| f.preserve_space);
        let trail = if parent_preserve {
            Vec::new()
        } else {
            self.scan_same_line_trailing()?
        };
        let lead = core::mem::take(pending_lead);
        self.b.start_node(SyntaxKind::XML_CLOSE_TAG, 0, 0)?;
        self.b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(open_pos, 2)?,
            &lead,
            &[],
        )?;
        self.b.push_token(
            TokenKind::IDENT,
            0,
            SpanRef::source(name_start, name_end - name_start)?,
            &[],
            &[],
        )?;
        self.b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(gt_pos, 1)?,
            &gt_lead,
            &trail,
        )?;
        self.b.finish_node()?;
        self.b.finish_node()?; // close XML_ELEMENT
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
        let inner_end = inner_start + rel;
        let inner_str = core::str::from_utf8(&self.bytes()[inner_start..inner_end])
            .map_err(|_| EditError::SyntaxError)?;
        if !inner_str.chars().all(is_xml_char) {
            return Err(EditError::SyntaxError);
        }
        let end = inner_end + 3;
        self.pos = end;
        let lead = core::mem::take(pending_lead);
        self.b.start_node(SyntaxKind::XML_CDATA, 0, 0)?;
        self.b.push_token(
            TokenKind::CDATA,
            0,
            SpanRef::source(start, end - start)?,
            &lead,
            &[],
        )?;
        self.b.finish_node()?;
        Ok(())
    }

    /// Scans same-line trailing trivia (horizontal whitespace, same-line comments, and up to one
    /// line break) ONLY when no non-whitespace character data appears on the line before `<`.
    fn scan_same_line_trailing(&mut self) -> Result<Vec<TriviaPiece>, EditError> {
        let save = self.pos;
        let mut pieces = Vec::new();
        let mut saw_comment = false;
        loop {
            let ws_start = self.pos;
            while let Some(b) = self.peek() {
                if b == b' ' || b == b'\t' {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if self.pos > ws_start {
                push_hws_pieces(self.bytes(), ws_start, self.pos, &mut pieces)?;
            }
            if self.starts_with(b"\r\n") {
                pieces.push(TriviaPiece::new(TriviaKind::Newline, false, self.pos, 2)?);
                self.pos += 2;
                return Ok(pieces);
            }
            if matches!(self.peek(), Some(b'\n' | b'\r')) {
                pieces.push(TriviaPiece::new(TriviaKind::Newline, false, self.pos, 1)?);
                self.pos += 1;
                return Ok(pieces);
            }
            if self.starts_with(b"<!--") {
                let c_end = self.scan_comment_end()?;
                if self.bytes()[self.pos..c_end]
                    .iter()
                    .any(|&b| b == b'\n' || b == b'\r')
                {
                    // Multi-line comment: keep in leading trivia of the next token unless we
                    // already consumed an inline comment earlier on this line.
                    if saw_comment {
                        return Ok(pieces);
                    }
                    self.pos = save;
                    return Ok(Vec::new());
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
            if self.peek() == Some(b'<') || self.pos >= self.bytes().len() {
                if saw_comment {
                    // Trim trailing horizontal ws right before next `<` so next token owns it.
                    while let Some(last) = pieces.pop_if(|p| p.kind().is_horizontal_ws()) {
                        self.pos = last.offset() as usize;
                    }
                    return Ok(pieces);
                }
                self.pos = save;
                return Ok(Vec::new());
            }
            // Non-whitespace text on the same line -> rewind completely so text keeps its spaces.
            self.pos = save;
            return Ok(Vec::new());
        }
    }

    fn scan_ws_trivia(&mut self, out: &mut Vec<TriviaPiece>) -> Result<(), EditError> {
        let bytes = self.bytes();
        let mut i = self.pos;
        while i < bytes.len() {
            match bytes[i] {
                b' ' => {
                    let s = i;
                    while i < bytes.len() && bytes[i] == b' ' {
                        i += 1;
                    }
                    TriviaPiece::push_split(out, TriviaKind::Space, false, s, i - s)?;
                }
                b'\t' => {
                    let s = i;
                    while i < bytes.len() && bytes[i] == b'\t' {
                        i += 1;
                    }
                    TriviaPiece::push_split(out, TriviaKind::Tab, false, s, i - s)?;
                }
                b'\r' => {
                    let len = if bytes.get(i + 1) == Some(&b'\n') {
                        2
                    } else {
                        1
                    };
                    out.push(TriviaPiece::new(TriviaKind::Newline, false, i, len)?);
                    i += len;
                }
                b'\n' => {
                    out.push(TriviaPiece::new(TriviaKind::Newline, false, i, 1)?);
                    i += 1;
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
        let rel = bytes[body_start..]
            .windows(2)
            .position(|w| w == b"--")
            .ok_or(EditError::SyntaxError)?;
        let end_dash = body_start + rel;
        // Immediately after first `--` MUST be `>` (forbids `--` inside body and `--->`).
        if bytes.get(end_dash + 2) != Some(&b'>') {
            return Err(EditError::SyntaxError);
        }
        let body = core::str::from_utf8(&bytes[body_start..end_dash])
            .map_err(|_| EditError::SyntaxError)?;
        if !body.chars().all(is_xml_char) {
            return Err(EditError::SyntaxError);
        }
        Ok(end_dash + 3)
    }

    fn find_pi_end(&self, from: usize) -> Result<usize, EditError> {
        let rel = self.bytes()[from..]
            .windows(2)
            .position(|w| w == b"?>")
            .ok_or(EditError::SyntaxError)?;
        Ok(from + rel + 2)
    }

    fn scan_name_end(&self, start: usize) -> Result<usize, EditError> {
        let bytes = self.bytes();
        let mut i = start;
        let mut first = true;
        while i < bytes.len() {
            let b = bytes[i];
            if b < 0x80 {
                let ok = if first {
                    b.is_ascii_alphabetic() || b == b'_' || b == b':'
                } else {
                    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b':')
                };
                if !ok {
                    break;
                }
                i += 1;
            } else {
                let len = utf8_char_len(b).ok_or(EditError::SyntaxError)?;
                let end = i + len;
                let s = core::str::from_utf8(bytes.get(i..end).ok_or(EditError::SyntaxError)?)
                    .map_err(|_| EditError::SyntaxError)?;
                let ch = s.chars().next().ok_or(EditError::SyntaxError)?;
                let ok = if first {
                    super::is_ncname_start_char(ch)
                } else {
                    super::is_ncname_char(ch)
                };
                if !ok {
                    break;
                }
                i = end;
            }
            first = false;
        }
        if i > start {
            let name =
                core::str::from_utf8(&bytes[start..i]).map_err(|_| EditError::SyntaxError)?;
            if !is_valid_qname(name) {
                return Err(EditError::SyntaxError);
            }
        }
        Ok(i)
    }

    fn scan_attr_value_end(&self, quote_pos: usize, quote: u8) -> Result<usize, EditError> {
        let bytes = self.bytes();
        let mut i = quote_pos + 1;
        while i < bytes.len() {
            let b = bytes[i];
            if b == quote {
                let inner = core::str::from_utf8(&bytes[quote_pos + 1..i])
                    .map_err(|_| EditError::SyntaxError)?;
                if !inner.chars().all(is_xml_char) {
                    return Err(EditError::SyntaxError);
                }
                return Ok(i + 1);
            }
            if b == b'<' {
                return Err(EditError::SyntaxError);
            }
            if b == b'&' {
                let (_, len) = decode_xml_ref(&bytes[i..])?;
                i += len;
                continue;
            }
            i += 1;
        }
        Err(EditError::SyntaxError)
    }

    fn scan_text_end(&self, start: usize) -> Result<usize, EditError> {
        let bytes = self.bytes();
        let mut i = start;
        while i < bytes.len() {
            match bytes[i] {
                b'<' => break,
                b']' if bytes[i..].starts_with(b"]]>") => {
                    return Err(EditError::SyntaxError);
                }
                b'&' => {
                    let (_, len) = decode_xml_ref(&bytes[i..])?;
                    i += len;
                    continue;
                }
                _ => i += 1,
            }
        }
        let text = core::str::from_utf8(&bytes[start..i]).map_err(|_| EditError::SyntaxError)?;
        if !text.chars().all(is_xml_char) {
            return Err(EditError::SyntaxError);
        }
        Ok(i)
    }
}

fn push_hws_pieces(
    bytes: &[u8],
    mut i: usize,
    end: usize,
    out: &mut Vec<TriviaPiece>,
) -> Result<(), CstLimitError> {
    while i < end {
        let is_tab = bytes[i] == b'\t';
        let s = i;
        while i < end && (bytes[i] == b'\t') == is_tab {
            i += 1;
        }
        let kind = if is_tab {
            TriviaKind::Tab
        } else {
            TriviaKind::Space
        };
        TriviaPiece::push_split(out, kind, false, s, i - s)?;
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

/// Validates XML 1.0 XMLDecl pseudo-attributes (`version`, optional `encoding`, optional
/// `standalone`) and rejects encoding declarations conflicting with a UTF-8 or UTF-16 BOM.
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
    let read_pseudo = |idx: &mut usize, expected: &[u8]| -> Result<Option<Vec<u8>>, EditError> {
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
        let q = match body.get(*idx) {
            Some(&q @ (b'"' | b'\'')) => q,
            _ => return Err(EditError::SyntaxError),
        };
        *idx += 1;
        let val_start = *idx;
        while *idx < body.len() && body[*idx] != q {
            *idx += 1;
        }
        if *idx >= body.len() {
            return Err(EditError::SyntaxError);
        }
        let val = body[val_start..*idx].to_vec();
        *idx += 1;
        Ok(Some(val))
    };

    if !skip_ws(&mut i) {
        return Err(EditError::SyntaxError);
    }
    let version = read_pseudo(&mut i, b"version")?.ok_or(EditError::SyntaxError)?;
    // XML 1.0 version: `1.[0-9]+`
    if !version.starts_with(b"1.")
        || version.len() < 3
        || !version[2..].iter().all(u8::is_ascii_digit)
    {
        return Err(EditError::SyntaxError);
    }

    let mut had_ws = skip_ws(&mut i);
    if i < body.len() && body[i..].starts_with(b"encoding") {
        if !had_ws {
            return Err(EditError::SyntaxError);
        }
        let enc = read_pseudo(&mut i, b"encoding")?.ok_or(EditError::SyntaxError)?;
        if enc.is_empty()
            || !enc[0].is_ascii_alphabetic()
            || !enc[1..]
                .iter()
                .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        {
            return Err(EditError::SyntaxError);
        }
        match encoding {
            SourceEncoding::Utf8 { has_bom }
                if (has_bom || has_raw_utf8_bom) && !enc.eq_ignore_ascii_case(b"utf-8") =>
            {
                return Err(EditError::SyntaxError);
            }
            SourceEncoding::Utf16Le { has_bom: true }
                if !(enc.eq_ignore_ascii_case(b"utf-16")
                    || enc.eq_ignore_ascii_case(b"utf-16le")) =>
            {
                return Err(EditError::SyntaxError);
            }
            SourceEncoding::Utf16Be { has_bom: true }
                if !(enc.eq_ignore_ascii_case(b"utf-16")
                    || enc.eq_ignore_ascii_case(b"utf-16be")) =>
            {
                return Err(EditError::SyntaxError);
            }
            _ => {}
        }
        had_ws = skip_ws(&mut i);
    }

    if i < body.len() && body[i..].starts_with(b"standalone") {
        if !had_ws {
            return Err(EditError::SyntaxError);
        }
        let sa = read_pseudo(&mut i, b"standalone")?.ok_or(EditError::SyntaxError)?;
        if sa != b"yes" && sa != b"no" {
            return Err(EditError::SyntaxError);
        }
        let _ = skip_ws(&mut i);
    }

    if i != body.len() {
        return Err(EditError::SyntaxError);
    }
    Ok(())
}
