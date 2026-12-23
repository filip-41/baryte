//! Lossless YAML 1.2 Concrete Syntax Tree (CST) parser.

#![forbid(unsafe_code)]

use alloc::collections::BTreeSet;
use alloc::vec::Vec;

use super::scalar::{
    YamlScalarStyle, YamlScalarValue, decode_double_quoted, decode_plain_scalar,
    parse_block_scalar_header, resolve_yaml_scalar,
};
use super::{is_anchor_byte, is_flow_indicator};
use crate::model::cst::layout::EditError;
use crate::model::cst::source::{SourceBuf, SpanRef};
use crate::model::cst::tree::{
    CstBuilder, CstNode, CstTree, NodeId, TokenId, TriviaKind, TriviaPiece, node_flags, token_flags,
};
use crate::model::cst::{CstLimitError, FormatId, SyntaxKind, TokenKind};

/// Default maximum container nesting depth for the YAML CST parser.
pub(crate) const DEFAULT_YAML_MAX_DEPTH: usize = 256;

pub(crate) const MAX_TAG_HANDLES_PER_DOC: usize = 64;
pub(crate) const MAX_TAG_PREFIX_BYTES: usize = 4096;

/// Parses a YAML 1.2 document or multi-document stream into a lossless [`CstTree`].
pub fn parse_yaml_cst(src: SourceBuf) -> Result<CstTree, EditError> {
    parse_yaml_cst_with_depth(src, DEFAULT_YAML_MAX_DEPTH)
}

/// Parses a YAML 1.2 document or stream with an explicit maximum container nesting `max_depth`.
pub fn parse_yaml_cst_with_depth(src: SourceBuf, max_depth: usize) -> Result<CstTree, EditError> {
    if src
        .as_bytes()
        .iter()
        .any(|&b| (b < 0x20 && !matches!(b, b'\t' | b'\n' | b'\r')) || b == 0x7F)
    {
        return Err(EditError::SyntaxError);
    }
    let expected_len = src.len();
    let mut p = YamlParser {
        pos: 0,
        col: 0,
        at_line_start: true,
        pending: Vec::new(),
        builder: CstBuilder::new(FormatId::Yaml, src),
        max_depth,
        depth: 0,
    };
    p.parse_stream()?;
    let end_pos = p.pos;
    let pending_empty = p.pending.is_empty();
    let tree = p.builder.finish()?;
    debug_assert_eq!(end_pos, expected_len, "lossless YAML parser dropped bytes");
    debug_assert!(pending_empty, "unattached YAML trivia at EOF");
    Ok(tree)
}

#[derive(Debug, Clone, Copy)]
struct Lookahead {
    pos: usize,
    col: usize,
    eof: bool,
}

#[derive(Debug, Clone)]
struct PendingProp {
    kind: TokenKind,
    span: SpanRef,
    lead: Vec<TriviaPiece>,
    trail: Vec<TriviaPiece>,
    ended_line: bool,
}

struct YamlParser {
    pos: usize,
    col: usize,
    at_line_start: bool,
    pending: Vec<TriviaPiece>,
    builder: CstBuilder,
    max_depth: usize,
    depth: usize,
}

impl YamlParser {
    #[inline]
    fn src(&self) -> &[u8] {
        self.builder.source_bytes()
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.src().get(self.pos).copied()
    }

    #[inline]
    fn peek_at(&self, i: usize) -> Option<u8> {
        self.src().get(i).copied()
    }

    #[inline]
    fn is_sep_after(&self, i: usize) -> bool {
        self.src()
            .get(i)
            .is_none_or(|&b| matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
    }

    #[inline]
    fn is_flow_sep_after(&self, i: usize) -> bool {
        self.src()
            .get(i)
            .is_none_or(|&b| matches!(b, b' ' | b'\t' | b'\n' | b'\r') || is_flow_indicator(b))
    }

    #[inline]
    fn has_newline_before(&self, end: usize) -> bool {
        self.src()
            .get(self.pos..end)
            .is_some_and(|s| s.iter().any(|&b| b == b'\n' || b == b'\r'))
    }

    #[inline]
    fn is_doc_marker_at(&self, pos: usize, col: usize, m: &[u8; 3]) -> bool {
        col == 0 && self.src().get(pos..pos + 3) == Some(m.as_slice()) && self.is_sep_after(pos + 3)
    }

    fn eat_run(
        &mut self,
        byte: u8,
        kind: TriviaKind,
        out: &mut Vec<TriviaPiece>,
    ) -> Result<bool, EditError> {
        let start = self.pos;
        while self.peek() == Some(byte) {
            self.pos += 1;
            self.col += 1;
        }
        if self.pos > start {
            TriviaPiece::push_split(out, kind, false, start, self.pos - start)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn eat_newline_into(&mut self, out: &mut Vec<TriviaPiece>) -> Result<bool, EditError> {
        let start = self.pos;
        match self.peek() {
            Some(b'\r') => {
                self.pos += 1 + usize::from(self.peek_at(self.pos + 1) == Some(b'\n'));
            }
            Some(b'\n') => self.pos += 1,
            _ => return Ok(false),
        }
        TriviaPiece::push_split(out, TriviaKind::Newline, false, start, self.pos - start)?;
        (self.col, self.at_line_start) = (0, true);
        Ok(true)
    }

    fn eat_comment_into(&mut self, out: &mut Vec<TriviaPiece>) -> Result<(), EditError> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if matches!(b, b'\n' | b'\r') {
                break;
            }
            self.pos += 1;
            self.col += 1;
        }
        TriviaPiece::push_split(out, TriviaKind::LineComment, false, start, self.pos - start)?;
        Ok(())
    }

    fn eat_same_line_trailing(
        &mut self,
        allow_nl: bool,
        out: &mut Vec<TriviaPiece>,
    ) -> Result<bool, EditError> {
        let mut saw_ws = false;
        while self.eat_run(b' ', TriviaKind::Space, out)?
            || self.eat_run(b'\t', TriviaKind::Tab, out)?
        {
            saw_ws = true;
        }
        if allow_nl {
            if self.peek() == Some(b'#') && (saw_ws || self.at_line_start || out.is_empty()) {
                self.eat_comment_into(out)?;
            }
            if self.eat_newline_into(out)? {
                return Ok(true);
            }
        }
        Ok(self.pos >= self.src().len())
    }

    fn eat_leading_trivia(&mut self, in_flow: bool) -> Result<(), EditError> {
        let mut buf = core::mem::take(&mut self.pending);
        loop {
            let line_start = self.pos;
            let mut saw_tab = false;
            if self.at_line_start {
                let kind = if in_flow {
                    TriviaKind::Space
                } else {
                    TriviaKind::Indent
                };
                self.eat_run(b' ', kind, &mut buf)?;
            }
            while matches!(self.peek(), Some(b' ' | b'\t')) {
                if self.peek() == Some(b'\t') {
                    saw_tab = true;
                    self.eat_run(b'\t', TriviaKind::Tab, &mut buf)?;
                } else {
                    self.eat_run(b' ', TriviaKind::Space, &mut buf)?;
                }
            }
            if self.peek() == Some(b'#')
                && (self.pos > line_start
                    || self.at_line_start
                    || !buf.is_empty()
                    || self
                        .pos
                        .checked_sub(1)
                        .is_some_and(|p| matches!(self.src()[p], b' ' | b'\t')))
            {
                self.eat_comment_into(&mut buf)?;
            }
            if self.eat_newline_into(&mut buf)? {
                continue;
            }
            self.pending = buf;
            if !in_flow && saw_tab && self.pos < self.src().len() {
                let b = self.src()[self.pos];
                if self.at_line_start
                    || (matches!(b, b'-' | b'?' | b':') && self.is_sep_after(self.pos + 1))
                    || self.line_has_block_mapping_colon(self.pos)
                {
                    return Err(EditError::SyntaxError);
                }
            }
            return Ok(());
        }
    }

    fn peek_content_from(&self, mut i: usize, mut col: usize, mut at_ls: bool) -> Lookahead {
        let src = self.src();
        loop {
            let ls = i;
            while i < src.len() && matches!(src[i], b' ' | b'\t') {
                i += 1;
                col += 1;
            }
            if src.get(i) == Some(&b'#') && (at_ls || i > ls) {
                while i < src.len() && !matches!(src[i], b'\n' | b'\r') {
                    i += 1;
                }
            }
            if src.get(i) == Some(&b'\r') {
                i += 1 + usize::from(src.get(i + 1) == Some(&b'\n'));
                (col, at_ls) = (0, true);
                continue;
            }
            if src.get(i) == Some(&b'\n') {
                i += 1;
                (col, at_ls) = (0, true);
                continue;
            }
            return Lookahead {
                pos: i,
                col,
                eof: i >= src.len(),
            };
        }
    }

    fn peek_next_content(&self) -> Lookahead {
        self.peek_content_from(self.pos, self.col, self.at_line_start)
    }

    fn peek_after_current_line(&self) -> Lookahead {
        let src = self.src();
        let mut i = self.pos;
        while i < src.len() && !matches!(src[i], b'\n' | b'\r') {
            i += 1;
        }
        if src.get(i) == Some(&b'\r') {
            i += 1 + usize::from(src.get(i + 1) == Some(&b'\n'));
        } else if src.get(i) == Some(&b'\n') {
            i += 1;
        }
        self.peek_content_from(i, 0, true)
    }

    fn is_rest_of_line_empty_or_comment(&self) -> bool {
        let src = self.src();
        let mut i = self.pos;
        let mut ws = false;
        while i < src.len() && matches!(src[i], b' ' | b'\t') {
            i += 1;
            ws = true;
        }
        i >= src.len()
            || matches!(src[i], b'\n' | b'\r')
            || (src[i] == b'#' && (ws || self.at_line_start))
    }

    fn emit_token(
        &mut self,
        kind: TokenKind,
        flags: u8,
        start: usize,
        end: usize,
        tr: &[TriviaPiece],
    ) -> Result<TokenId, EditError> {
        let lead = core::mem::take(&mut self.pending);
        Ok(self
            .builder
            .push_token(kind, flags, SpanRef::source(start, end - start)?, &lead, tr)?)
    }

    fn emit_punct(&mut self, len: usize, allow_eol: bool) -> Result<bool, EditError> {
        let start = self.pos;
        self.pos += len;
        self.col += len;
        self.at_line_start = false;
        let mut tr = Vec::new();
        let eol = allow_eol && self.is_rest_of_line_empty_or_comment();
        self.eat_same_line_trailing(eol, &mut tr)?;
        self.emit_token(TokenKind::PUNCT, 0, start, start + len, &tr)?;
        Ok(eol)
    }

    fn emit_props(&mut self, props: Vec<PendingProp>) -> Result<(), EditError> {
        for p in props {
            self.builder
                .push_token(p.kind, 0, p.span, &p.lead, &p.trail)?;
        }
        Ok(())
    }

    fn emit_empty_null(&mut self, props: Vec<PendingProp>, eat_eol: bool) -> Result<(), EditError> {
        self.builder.start_node(SyntaxKind::SCALAR, 0, 0)?;
        self.emit_props(props)?;
        let p = self.pos;
        let mut tr = Vec::new();
        if eat_eol {
            self.eat_same_line_trailing(true, &mut tr)?;
        }
        self.emit_token(TokenKind::NULL, 0, p, p, &tr)?;
        self.builder.finish_node()?;
        Ok(())
    }

    fn enter_depth(&mut self) -> Result<(), EditError> {
        if self.depth >= self.max_depth {
            return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
        }
        self.depth += 1;
        Ok(())
    }

    fn parse_stream(&mut self) -> Result<(), EditError> {
        self.builder.start_node(SyntaxKind::ROOT, 0, 0)?;
        if self.src().starts_with(b"\xEF\xBB\xBF") {
            TriviaPiece::push_split(&mut self.pending, TriviaKind::Other, false, 0, 3)?;
            self.pos = 3;
        }
        let mut doc_idx = 0usize;
        let mut prev_had_end = false;
        loop {
            if self.peek_next_content().eof {
                if doc_idx == 0 {
                    self.builder.start_node(SyntaxKind::YAML_DOCUMENT, 0, 0)?;
                    self.eat_leading_trivia(false)?;
                    self.emit_empty_null(Vec::new(), false)?;
                    self.builder.finish_node()?;
                }
                break;
            }
            prev_had_end = self.parse_document(doc_idx, prev_had_end)?;
            doc_idx += 1;
        }
        self.eat_leading_trivia(false)?;
        let eof = self.pos;
        self.emit_token(TokenKind::EOF, 0, eof, eof, &[])?;
        self.builder.finish_node()?;
        Ok(())
    }

    fn parse_document(&mut self, doc_idx: usize, prev_had_end: bool) -> Result<bool, EditError> {
        let la0 = self.peek_next_content();
        if doc_idx > 0
            && !prev_had_end
            && !(la0.col == 0
                && (self.src()[la0.pos] == b'%' || self.is_doc_marker_at(la0.pos, la0.col, b"---")))
        {
            return Err(EditError::SyntaxError);
        }
        self.builder.start_node(SyntaxKind::YAML_DOCUMENT, 0, 0)?;
        let mut had_dir = false;
        let mut seen_yaml = false;
        let mut seen_tags = BTreeSet::new();
        loop {
            let la = self.peek_next_content();
            if !la.eof && la.col == 0 && self.src()[la.pos] == b'%' {
                self.eat_leading_trivia(false)?;
                self.parse_directive(&mut seen_yaml, &mut seen_tags)?;
                had_dir = true;
            } else {
                break;
            }
        }
        let la = self.peek_next_content();
        let has_start = !la.eof && self.is_doc_marker_at(la.pos, la.col, b"---");
        if had_dir && !has_start {
            return Err(EditError::SyntaxError);
        }
        if has_start {
            self.eat_leading_trivia(false)?;
            self.emit_punct(3, true)?;
        }
        let la2 = self.peek_next_content();
        if la2.eof
            || self.is_doc_marker_at(la2.pos, la2.col, b"...")
            || self.is_doc_marker_at(la2.pos, la2.col, b"---")
        {
            self.emit_empty_null(Vec::new(), false)?;
        } else {
            self.parse_block_node(-1, false, false, Vec::new())?;
        }
        let la3 = self.peek_next_content();
        let had_end = if !la3.eof && self.is_doc_marker_at(la3.pos, la3.col, b"...") {
            self.eat_leading_trivia(false)?;
            if !self.emit_punct(3, true)? {
                return Err(EditError::SyntaxError);
            }
            true
        } else {
            false
        };
        self.builder.finish_node()?;
        Ok(had_end)
    }

    fn parse_directive(
        &mut self,
        seen_yaml: &mut bool,
        seen_tags: &mut BTreeSet<Vec<u8>>,
    ) -> Result<(), EditError> {
        self.builder.start_node(SyntaxKind::YAML_DIRECTIVE, 0, 0)?;
        let start = self.pos;
        let mut end = start;
        let src = self.src();
        while end < src.len() && !matches!(src[end], b'\n' | b'\r') {
            if src[end] == b'#' && end > start && matches!(src[end - 1], b' ' | b'\t') {
                break;
            }
            end += 1;
        }
        while end > start && matches!(src[end - 1], b' ' | b'\t') {
            end -= 1;
        }
        validate_directive(&src[start..end], seen_yaml, seen_tags)?;
        (self.col, self.pos, self.at_line_start) = (self.col + end - start, end, false);
        let mut tr = Vec::new();
        self.eat_same_line_trailing(true, &mut tr)?;
        self.emit_token(TokenKind::DIRECTIVE, 0, start, end, &tr)?;
        self.builder.finish_node()?;
        Ok(())
    }

    fn eat_node_properties(
        &mut self,
        in_flow: bool,
        min_indent: isize,
    ) -> Result<Vec<PendingProp>, EditError> {
        let (mut props, mut has_anc, mut has_tag) = (Vec::<PendingProp>::new(), false, false);
        loop {
            let la = self.peek_next_content();
            if la.eof {
                break;
            }
            if !in_flow
                && props.last().is_some_and(|p| p.ended_line)
                && (la.col as isize) <= min_indent
            {
                break;
            }
            let (kind, is_anc) = match self.src()[la.pos] {
                b'&' if !has_anc => (TokenKind::ANCHOR, true),
                b'!' if !has_tag => (TokenKind::TAG, false),
                _ => break,
            };
            self.eat_leading_trivia(in_flow)?;
            let lead = core::mem::take(&mut self.pending);
            let start = self.pos;
            self.pos += 1;
            self.col += 1;
            if is_anc {
                while self.pos < self.src().len() && is_anchor_byte(self.src()[self.pos]) {
                    self.pos += 1;
                    self.col += 1;
                }
                if self.pos == start + 1 {
                    return Err(EditError::SyntaxError);
                }
                has_anc = true;
            } else {
                if self.peek() == Some(b'<') {
                    self.pos += 1;
                    self.col += 1;
                    let mut closed = false;
                    while self.pos < self.src().len() {
                        let ch = self.src()[self.pos];
                        self.pos += 1;
                        self.col += 1;
                        if ch == b'>' {
                            closed = true;
                            break;
                        }
                        if ch <= 0x20 {
                            return Err(EditError::SyntaxError);
                        }
                    }
                    if !closed {
                        return Err(EditError::SyntaxError);
                    }
                } else {
                    while self.pos < self.src().len()
                        && self.src()[self.pos] > 0x20
                        && self.src()[self.pos] != 0x7F
                        && !is_flow_indicator(self.src()[self.pos])
                    {
                        self.pos += 1;
                        self.col += 1;
                    }
                }
                has_tag = true;
            }
            let end = self.pos;
            let sep_ok = match self.peek() {
                None | Some(b' ' | b'\t' | b'\n' | b'\r') => true,
                Some(b',' | b']' | b'}') if in_flow => true,
                _ => false,
            };
            if !sep_ok {
                return Err(EditError::SyntaxError);
            }
            self.at_line_start = false;
            let mut trail = Vec::new();
            let eol = self.is_rest_of_line_empty_or_comment();
            let ended_line = self.eat_same_line_trailing(eol, &mut trail)?;
            props.push(PendingProp {
                kind,
                span: SpanRef::source(start, end - start)?,
                lead,
                trail,
                ended_line,
            });
        }
        Ok(props)
    }

    fn parse_block_node(
        &mut self,
        parent_indent: isize,
        allow_same_seq: bool,
        allow_inline_block: bool,
        mut props: Vec<PendingProp>,
    ) -> Result<(), EditError> {
        let la = self.peek_next_content();
        if la.eof
            || self.is_doc_marker_at(la.pos, la.col, b"---")
            || self.is_doc_marker_at(la.pos, la.col, b"...")
        {
            return self.emit_empty_null(props, false);
        }
        let b = self.src()[la.pos];
        let is_seq = b == b'-' && self.is_sep_after(la.pos + 1);
        let min_col = if is_seq && allow_same_seq {
            parent_indent
        } else {
            parent_indent + 1
        };
        if (la.col as isize) < min_col {
            return self.emit_empty_null(props, false);
        }
        let inline_same_line = !self.at_line_start && !self.has_newline_before(la.pos);
        if is_seq {
            if inline_same_line && !allow_inline_block {
                return Err(EditError::SyntaxError);
            }
            let off = if parent_indent >= 0 {
                (la.col as isize - parent_indent).max(0) as u16
            } else {
                0
            };
            return self.parse_block_sequence(la.col, off, props);
        }
        if self.line_has_block_mapping_colon(la.pos) || (b == b'?' && self.is_sep_after(la.pos + 1))
        {
            if inline_same_line && !allow_inline_block {
                return Err(EditError::SyntaxError);
            }
            return self.parse_block_mapping(la.col, props);
        }
        if props.is_empty() && matches!(b, b'&' | b'!') {
            props = self.eat_node_properties(false, parent_indent)?;
            if props.last().is_some_and(|p| p.ended_line) {
                return self.parse_block_node(parent_indent, allow_same_seq, false, props);
            }
            let la_after = self.peek_next_content();
            if la_after.eof
                || self.is_doc_marker_at(la_after.pos, la_after.col, b"---")
                || self.is_doc_marker_at(la_after.pos, la_after.col, b"...")
                || (la_after.col as isize) <= parent_indent
            {
                return self.emit_empty_null(props, false);
            }
        }
        self.eat_leading_trivia(false)?;
        match self.peek() {
            None => self.emit_empty_null(props, false),
            Some(b'{') => self.parse_flow_mapping(props, true),
            Some(b'[') => self.parse_flow_sequence(props, true),
            Some(b'*') => {
                if !props.is_empty() {
                    return Err(EditError::SyntaxError);
                }
                self.parse_alias(false, true)
            }
            Some(b'|' | b'>') => self.parse_block_scalar(parent_indent, props),
            Some(b'\'') => self.parse_quoted_node(parent_indent, false, true, false, props),
            Some(b'"') => self.parse_quoted_node(parent_indent, false, true, true, props),
            Some(_) => self
                .parse_plain_scalar_node(parent_indent, false, false, true, props)
                .map(|_| ()),
        }
    }

    fn parse_block_sequence(
        &mut self,
        seq_col: usize,
        seq_off: u16,
        props: Vec<PendingProp>,
    ) -> Result<(), EditError> {
        self.enter_depth()?;
        let meta = CstNode::pack_yaml_meta(seq_col.min(u16::MAX as usize) as u16, seq_off);
        self.builder.start_node(SyntaxKind::SEQUENCE, 0, meta)?;
        self.emit_props(props)?;
        loop {
            let la = self.peek_next_content();
            if la.eof
                || la.col != seq_col
                || self.is_doc_marker_at(la.pos, la.col, b"---")
                || self.is_doc_marker_at(la.pos, la.col, b"...")
                || self.src()[la.pos] != b'-'
                || !self.is_sep_after(la.pos + 1)
            {
                break;
            }
            self.eat_leading_trivia(false)?;
            self.builder.start_node(SyntaxKind::ITEM, 0, 0)?;
            let eol = self.emit_punct(1, true)?;
            self.parse_block_node(seq_col as isize, false, !eol, Vec::new())?;
            self.builder.finish_node()?;
        }
        self.builder.finish_node()?;
        self.depth -= 1;
        Ok(())
    }

    fn parse_block_mapping(
        &mut self,
        map_col: usize,
        props: Vec<PendingProp>,
    ) -> Result<(), EditError> {
        self.enter_depth()?;
        let meta = CstNode::pack_yaml_meta(map_col.min(u16::MAX as usize) as u16, 0);
        let map_nid = self.builder.start_node(SyntaxKind::MAPPING, 0, meta)?;
        self.emit_props(props)?;
        let mut has_merge = false;
        loop {
            let la = self.peek_next_content();
            if la.eof
                || la.col != map_col
                || self.is_doc_marker_at(la.pos, la.col, b"---")
                || self.is_doc_marker_at(la.pos, la.col, b"...")
            {
                break;
            }
            let is_explicit = self.src()[la.pos] == b'?' && self.is_sep_after(la.pos + 1);
            if !is_explicit && !self.line_has_block_mapping_colon(la.pos) {
                break;
            }
            if is_explicit {
                self.parse_explicit_block_entry(map_col)?;
            } else if self.parse_implicit_block_entry(map_col)? {
                has_merge = true;
            }
        }
        if has_merge {
            self.builder.set_node_flags(map_nid, node_flags::MERGED_MAP);
        }
        self.builder.finish_node()?;
        self.depth -= 1;
        Ok(())
    }

    fn parse_block_mapping_value(&mut self, map_col: usize) -> Result<(), EditError> {
        let c_start = self.pos;
        self.pos += 1;
        self.col += 1;
        self.at_line_start = false;
        let eol = self.is_rest_of_line_empty_or_comment();
        let has_nested = eol && {
            let la = self.peek_after_current_line();
            !la.eof
                && !self.is_doc_marker_at(la.pos, la.col, b"---")
                && !self.is_doc_marker_at(la.pos, la.col, b"...")
                && (la.col > map_col
                    || (la.col == map_col
                        && self.src()[la.pos] == b'-'
                        && self.is_sep_after(la.pos + 1)))
        };
        let mut c_tr = Vec::new();
        if eol && !has_nested {
            self.eat_same_line_trailing(false, &mut c_tr)?;
            self.emit_token(TokenKind::PUNCT, 0, c_start, c_start + 1, &c_tr)?;
            self.emit_empty_null(Vec::new(), true)
        } else {
            self.eat_same_line_trailing(has_nested, &mut c_tr)?;
            self.emit_token(TokenKind::PUNCT, 0, c_start, c_start + 1, &c_tr)?;
            self.parse_block_node(map_col as isize, true, false, Vec::new())
        }
    }

    fn parse_explicit_block_entry(&mut self, map_col: usize) -> Result<(), EditError> {
        self.eat_leading_trivia(false)?;
        self.builder.start_node(SyntaxKind::ENTRY, 0, 0)?;
        self.emit_punct(1, true)?;
        self.parse_block_node(map_col as isize, true, false, Vec::new())?;
        let la = self.peek_next_content();
        if !la.eof
            && la.col == map_col
            && self.src()[la.pos] == b':'
            && self.is_sep_after(la.pos + 1)
        {
            self.eat_leading_trivia(false)?;
            self.parse_block_mapping_value(map_col)?;
        } else {
            self.emit_empty_null(Vec::new(), false)?;
        }
        self.builder.finish_node()?;
        Ok(())
    }

    fn parse_implicit_block_entry(&mut self, map_col: usize) -> Result<bool, EditError> {
        self.eat_leading_trivia(false)?;
        let entry_nid = self.builder.start_node(SyntaxKind::ENTRY, 0, 0)?;
        let props = if matches!(self.peek(), Some(b'&' | b'!')) {
            self.eat_node_properties(false, map_col as isize)?
        } else {
            Vec::new()
        };
        let is_merge = match self.peek() {
            Some(b':') if self.is_sep_after(self.pos + 1) => {
                self.emit_empty_null(props, false)?;
                false
            }
            Some(b'\'') => {
                self.parse_quoted_node(map_col as isize, false, false, false, props)?;
                false
            }
            Some(b'"') => {
                self.parse_quoted_node(map_col as isize, false, false, true, props)?;
                false
            }
            Some(b'{') => {
                self.parse_flow_mapping(props, false)?;
                false
            }
            Some(b'[') => {
                self.parse_flow_sequence(props, false)?;
                false
            }
            Some(b'*') => {
                if !props.is_empty() {
                    return Err(EditError::SyntaxError);
                }
                self.parse_alias(false, false)?;
                false
            }
            _ => {
                let no_props = props.is_empty();
                let raw_span =
                    self.parse_plain_scalar_node(map_col as isize, false, true, false, props)?;
                no_props && &self.src()[raw_span.0..raw_span.1] == b"<<"
            }
        };
        if is_merge {
            self.builder
                .set_node_kind(entry_nid, SyntaxKind::YAML_MERGE_KEY);
        }
        self.eat_leading_trivia(false)?;
        if self.peek() != Some(b':') || !self.is_sep_after(self.pos + 1) {
            return Err(EditError::SyntaxError);
        }
        self.parse_block_mapping_value(map_col)?;
        self.builder.finish_node()?;
        Ok(is_merge)
    }

    fn parse_flow_mapping(
        &mut self,
        props: Vec<PendingProp>,
        eat_eol: bool,
    ) -> Result<(), EditError> {
        self.enter_depth()?;
        let map_nid = self
            .builder
            .start_node(SyntaxKind::MAPPING, node_flags::FLOW, 0)?;
        self.emit_props(props)?;
        self.emit_punct(1, true)?;
        let mut has_merge = false;
        loop {
            self.eat_leading_trivia(true)?;
            match self.peek() {
                Some(b'}') => break,
                None => return Err(EditError::SyntaxError),
                _ => {}
            }
            let entry_nid = self
                .builder
                .start_node(SyntaxKind::ENTRY, node_flags::FLOW, 0)?;
            if self.parse_flow_pair_body(entry_nid, b'}', false)? {
                has_merge = true;
            }
            self.eat_leading_trivia(true)?;
            if self.peek() == Some(b',') {
                self.emit_punct(1, true)?;
            } else if self.peek() != Some(b'}') {
                return Err(EditError::SyntaxError);
            }
            self.builder.finish_node()?;
        }
        if !self.emit_punct(1, eat_eol)? && eat_eol {
            return Err(EditError::SyntaxError);
        }
        if has_merge {
            self.builder
                .set_node_flags(map_nid, node_flags::FLOW | node_flags::MERGED_MAP);
        }
        self.builder.finish_node()?;
        self.depth -= 1;
        Ok(())
    }

    fn parse_flow_pair_body(
        &mut self,
        entry_nid: NodeId,
        close_delim: u8,
        require_colon: bool,
    ) -> Result<bool, EditError> {
        let mut has_q = false;
        if self.peek() == Some(b'?') && self.is_flow_sep_after(self.pos + 1) {
            self.emit_punct(1, true)?;
            self.eat_leading_trivia(true)?;
            has_q = true;
        }
        let kprops = if matches!(self.peek(), Some(b'&' | b'!')) {
            let p = self.eat_node_properties(true, -1)?;
            self.eat_leading_trivia(true)?;
            p
        } else {
            Vec::new()
        };
        let is_json_key = matches!(self.peek(), Some(b'"' | b'\'' | b'{' | b'['));
        let is_merge = match self.peek() {
            Some(b':') if self.is_flow_sep_after(self.pos + 1) => {
                self.emit_empty_null(kprops, false)?;
                false
            }
            Some(b',') if !has_q && kprops.is_empty() => return Err(EditError::SyntaxError),
            Some(b) if b == b',' || b == close_delim => {
                self.emit_empty_null(kprops, false)?;
                false
            }
            _ => self
                .parse_flow_node(kprops, true)?
                .is_some_and(|(s, e)| &self.src()[s..e] == b"<<"),
        };
        if is_merge {
            self.builder
                .set_node_kind(entry_nid, SyntaxKind::YAML_MERGE_KEY);
        }
        self.eat_leading_trivia(true)?;
        if self.peek() == Some(b':') && (is_json_key || self.is_flow_sep_after(self.pos + 1)) {
            self.emit_punct(1, true)?;
            self.eat_leading_trivia(true)?;
            if self.peek().is_some_and(|b| b == b',' || b == close_delim) {
                self.emit_empty_null(Vec::new(), false)?;
            } else {
                let vp = if matches!(self.peek(), Some(b'&' | b'!')) {
                    self.eat_node_properties(true, -1)?
                } else {
                    Vec::new()
                };
                self.parse_flow_node(vp, false)?;
            }
        } else if require_colon {
            return Err(EditError::SyntaxError);
        } else {
            self.emit_empty_null(Vec::new(), false)?;
        }
        Ok(is_merge)
    }

    fn parse_flow_sequence(
        &mut self,
        props: Vec<PendingProp>,
        eat_eol: bool,
    ) -> Result<(), EditError> {
        self.enter_depth()?;
        self.builder
            .start_node(SyntaxKind::SEQUENCE, node_flags::FLOW, 0)?;
        self.emit_props(props)?;
        self.emit_punct(1, true)?;
        loop {
            self.eat_leading_trivia(true)?;
            match self.peek() {
                Some(b']') => break,
                None => return Err(EditError::SyntaxError),
                _ => {}
            }
            self.builder
                .start_node(SyntaxKind::ITEM, node_flags::FLOW, 0)?;
            if self.flow_item_is_single_pair() {
                let map_nid = self
                    .builder
                    .start_node(SyntaxKind::MAPPING, node_flags::FLOW, 0)?;
                let en = self
                    .builder
                    .start_node(SyntaxKind::ENTRY, node_flags::FLOW, 0)?;
                if self.parse_flow_pair_body(en, b']', true)? {
                    self.builder
                        .set_node_flags(map_nid, node_flags::FLOW | node_flags::MERGED_MAP);
                }
                self.builder.finish_node()?;
                self.builder.finish_node()?;
            } else {
                let ip = if matches!(self.peek(), Some(b'&' | b'!')) {
                    self.eat_node_properties(true, -1)?
                } else {
                    Vec::new()
                };
                self.parse_flow_node(ip, false)?;
            }
            self.eat_leading_trivia(true)?;
            if self.peek() == Some(b',') {
                self.emit_punct(1, true)?;
            } else if self.peek() != Some(b']') {
                return Err(EditError::SyntaxError);
            }
            self.builder.finish_node()?;
        }
        if !self.emit_punct(1, eat_eol)? && eat_eol {
            return Err(EditError::SyntaxError);
        }
        self.builder.finish_node()?;
        self.depth -= 1;
        Ok(())
    }

    fn parse_flow_node(
        &mut self,
        props: Vec<PendingProp>,
        is_key: bool,
    ) -> Result<Option<(usize, usize)>, EditError> {
        self.eat_leading_trivia(true)?;
        match self.peek() {
            Some(b'{') => {
                self.parse_flow_mapping(props, false)?;
                Ok(None)
            }
            Some(b'[') => {
                self.parse_flow_sequence(props, false)?;
                Ok(None)
            }
            Some(b'*') => {
                if !props.is_empty() {
                    return Err(EditError::SyntaxError);
                }
                self.parse_alias(true, false)?;
                Ok(None)
            }
            Some(b'\'') => {
                self.parse_quoted_node(-1, true, false, false, props)?;
                Ok(None)
            }
            Some(b'"') => {
                self.parse_quoted_node(-1, true, false, true, props)?;
                Ok(None)
            }
            Some(b',' | b']' | b'}') | None => {
                if props.is_empty() {
                    return Err(EditError::SyntaxError);
                }
                self.emit_empty_null(props, false)?;
                Ok(None)
            }
            _ => {
                let no_props = props.is_empty();
                let span = self.parse_plain_scalar_node(-1, true, is_key, false, props)?;
                Ok(no_props.then_some(span))
            }
        }
    }

    fn parse_alias(&mut self, in_flow: bool, eat_eol: bool) -> Result<(), EditError> {
        self.builder.start_node(
            SyntaxKind::YAML_ALIAS,
            if in_flow { node_flags::FLOW } else { 0 },
            0,
        )?;
        let start = self.pos;
        self.pos += 1;
        self.col += 1;
        while self.pos < self.src().len() && is_anchor_byte(self.src()[self.pos]) {
            self.pos += 1;
            self.col += 1;
        }
        if self.pos == start + 1 {
            return Err(EditError::SyntaxError);
        }
        let end = self.pos;
        self.at_line_start = false;
        let mut tr = Vec::new();
        if eat_eol {
            if !self.is_rest_of_line_empty_or_comment() {
                return Err(EditError::SyntaxError);
            }
            self.eat_same_line_trailing(true, &mut tr)?;
        }
        self.emit_token(TokenKind::ALIAS, 0, start, end, &tr)?;
        self.builder.finish_node()?;
        Ok(())
    }

    fn parse_quoted_node(
        &mut self,
        min_indent: isize,
        in_flow: bool,
        eat_eol: bool,
        double: bool,
        props: Vec<PendingProp>,
    ) -> Result<(), EditError> {
        self.builder.start_node(
            SyntaxKind::SCALAR,
            if in_flow { node_flags::FLOW } else { 0 },
            0,
        )?;
        self.emit_props(props)?;
        let (start, quote) = (self.pos, if double { b'"' } else { b'\'' });
        self.pos += 1;
        self.col += 1;
        let mut closed = false;
        while self.pos < self.src().len() {
            let b = self.src()[self.pos];
            if double && b == b'\\' {
                self.pos += 1;
                self.col += 1;
                match self.peek() {
                    Some(b'\r') => {
                        self.pos += 1 + usize::from(self.peek_at(self.pos + 1) == Some(b'\n'));
                        self.col = 0;
                        self.check_multiline_continuation(in_flow, min_indent)?;
                    }
                    Some(b'\n') => {
                        self.pos += 1;
                        self.col = 0;
                        self.check_multiline_continuation(in_flow, min_indent)?;
                    }
                    Some(_) => {
                        self.pos += 1;
                        self.col += 1;
                    }
                    None => return Err(EditError::SyntaxError),
                }
            } else if b == quote {
                if !double && self.peek_at(self.pos + 1) == Some(b'\'') {
                    self.pos += 2;
                    self.col += 2;
                } else {
                    self.pos += 1;
                    self.col += 1;
                    closed = true;
                    break;
                }
            } else if matches!(b, b'\r' | b'\n') {
                self.pos +=
                    1 + usize::from(b == b'\r' && self.peek_at(self.pos + 1) == Some(b'\n'));
                self.col = 0;
                self.check_multiline_continuation(in_flow, min_indent)?;
            } else {
                self.pos += 1;
                self.col += 1;
            }
        }
        if !closed {
            return Err(EditError::SyntaxError);
        }
        let end = self.pos;
        if double {
            decode_double_quoted(&self.src()[start..end])?;
        }
        self.at_line_start = false;
        let mut tr = Vec::new();
        if eat_eol {
            if !self.is_rest_of_line_empty_or_comment() {
                return Err(EditError::SyntaxError);
            }
            self.eat_same_line_trailing(true, &mut tr)?;
        }
        let fl = if double {
            token_flags::DOUBLE_QUOTED
        } else {
            token_flags::SINGLE_QUOTED
        };
        self.emit_token(TokenKind::STRING, fl, start, end, &tr)?;
        self.builder.finish_node()?;
        Ok(())
    }

    fn check_multiline_continuation(
        &self,
        in_flow: bool,
        min_indent: isize,
    ) -> Result<(), EditError> {
        if self.is_doc_marker_at(self.pos, 0, b"---") || self.is_doc_marker_at(self.pos, 0, b"...")
        {
            return Err(EditError::SyntaxError);
        }
        if !in_flow && min_indent >= 0 {
            let sp = self.src()[self.pos..]
                .iter()
                .take_while(|&&b| b == b' ')
                .count();
            if self
                .peek_at(self.pos + sp)
                .is_some_and(|b| !matches!(b, b'\n' | b'\r'))
                && (sp as isize) <= min_indent
            {
                return Err(EditError::SyntaxError);
            }
        }
        Ok(())
    }

    fn parse_block_scalar(
        &mut self,
        parent_indent: isize,
        props: Vec<PendingProp>,
    ) -> Result<(), EditError> {
        self.builder.start_node(SyntaxKind::SCALAR, 0, 0)?;
        self.emit_props(props)?;
        let start = self.pos;
        let src = self.src();
        let line_end = src[start..]
            .iter()
            .position(|&b| matches!(b, b'\n' | b'\r'))
            .map_or(src.len(), |r| start + r);
        let after_hdr = match src.get(line_end).copied() {
            Some(b'\r') => line_end + 1 + usize::from(src.get(line_end + 1) == Some(&b'\n')),
            Some(b'\n') => line_end + 1,
            _ => line_end,
        };
        let hdr = parse_block_scalar_header(&src[start..after_hdr])?;

        let (mut cur, mut end) = (after_hdr, after_hdr);
        let (mut content_indent, mut max_empty_sp) = (
            hdr.explicit_indent
                .map(|m| parent_indent.max(0) as usize + m),
            0usize,
        );
        while cur < src.len() {
            if self.is_doc_marker_at(cur, 0, b"---") || self.is_doc_marker_at(cur, 0, b"...") {
                break;
            }
            let sp = src[cur..].iter().take_while(|&&b| b == b' ').count();
            cur += sp;
            if src.get(cur).is_none_or(|&b| matches!(b, b'\n' | b'\r')) {
                if content_indent.is_none() {
                    max_empty_sp = max_empty_sp.max(sp);
                }
                if cur < src.len() {
                    cur += 1 + usize::from(src[cur] == b'\r' && src.get(cur + 1) == Some(&b'\n'));
                }
                end = cur;
                continue;
            }
            let ci = match content_indent {
                Some(c) => c,
                None => {
                    if (sp as isize) <= parent_indent
                        || (parent_indent < 0 && sp == 0 && src[cur] == b'#')
                    {
                        break;
                    }
                    if max_empty_sp > sp {
                        return Err(EditError::SyntaxError);
                    }
                    content_indent = Some(sp);
                    sp
                }
            };
            if sp < ci {
                break;
            }
            while cur < src.len() && !matches!(src[cur], b'\n' | b'\r') {
                cur += 1;
            }
            if cur < src.len() {
                cur += 1 + usize::from(src[cur] == b'\r' && src.get(cur + 1) == Some(&b'\n'));
            }
            end = cur;
        }
        let ended_nl = end > start && matches!(src[end - 1], b'\n' | b'\r');
        self.pos = end;
        if ended_nl {
            (self.col, self.at_line_start) = (0, true);
        } else {
            (self.col, self.at_line_start) = (self.col + end - start, false);
        }
        self.emit_token(
            TokenKind::SCALAR,
            token_flags::BLOCK_SCALAR,
            start,
            end,
            &[],
        )?;
        self.builder.finish_node()?;
        Ok(())
    }

    fn parse_plain_scalar_node(
        &mut self,
        min_indent: isize,
        in_flow: bool,
        is_key: bool,
        eat_eol: bool,
        props: Vec<PendingProp>,
    ) -> Result<(usize, usize), EditError> {
        self.builder.start_node(
            SyntaxKind::SCALAR,
            if in_flow { node_flags::FLOW } else { 0 },
            0,
        )?;
        self.emit_props(props)?;
        let start = self.pos;
        if matches!(
            self.peek(),
            Some(
                b'@' | b'`'
                    | b'%'
                    | b','
                    | b'['
                    | b']'
                    | b'{'
                    | b'}'
                    | b'|'
                    | b'>'
                    | b'#'
                    | b'&'
                    | b'*'
                    | b'!'
                    | b'\''
                    | b'"'
            )
        ) || (matches!(self.peek(), Some(b'-' | b'?' | b':'))
            && if in_flow {
                self.is_flow_sep_after(self.pos + 1)
            } else {
                self.is_sep_after(self.pos + 1)
            })
        {
            return Err(EditError::SyntaxError);
        }
        let (mut last_non_ws, mut cur, mut cur_col) = (start, start, self.col);
        loop {
            while cur < self.src().len() {
                let b = self.src()[cur];
                if matches!(b, b'\n' | b'\r')
                    || (in_flow && is_flow_indicator(b))
                    || (b == b'#' && cur > start && matches!(self.src()[cur - 1], b' ' | b'\t'))
                    || (b == b':'
                        && (self.is_sep_after(cur + 1)
                            || (in_flow && self.is_flow_sep_after(cur + 1))))
                {
                    break;
                }
                cur += 1;
                cur_col += 1;
                if !matches!(b, b' ' | b'\t') {
                    last_non_ws = cur;
                }
            }
            if is_key {
                break;
            }
            let mut next = cur;
            while next < self.src().len() && matches!(self.src()[next], b' ' | b'\t') {
                next += 1;
            }
            if self.peek_at(next).is_none_or(|b| b == b'#') {
                break;
            }
            let (mut scan, mut saw_nl) = (next, false);
            while let Some(b) = self.peek_at(scan) {
                if !matches!(b, b'\r' | b'\n') {
                    break;
                }
                scan += 1 + usize::from(b == b'\r' && self.peek_at(scan + 1) == Some(b'\n'));
                saw_nl = true;
                let sp = self.src()[scan..]
                    .iter()
                    .take_while(|&&c| matches!(c, b' ' | b'\t'))
                    .count();
                if self
                    .peek_at(scan + sp)
                    .is_some_and(|c| matches!(c, b'\n' | b'\r'))
                {
                    scan += sp;
                } else {
                    break;
                }
            }
            if !saw_nl || scan >= self.src().len() {
                break;
            }
            let next_col = self.src()[scan..]
                .iter()
                .take_while(|&&c| c == b' ')
                .count();
            scan += next_col;
            if scan >= self.src().len()
                || self.src()[scan] == b'#'
                || self.is_doc_marker_at(scan, next_col, b"---")
                || self.is_doc_marker_at(scan, next_col, b"...")
                || (in_flow && is_flow_indicator(self.src()[scan]))
                || (!in_flow
                    && ((next_col as isize) <= min_indent
                        || (self.src()[scan] == b':' && self.is_sep_after(scan + 1))
                        || self.line_has_block_mapping_colon(scan)))
            {
                break;
            }
            (cur, cur_col) = (scan, next_col);
        }
        if last_non_ws == start {
            return Err(EditError::SyntaxError);
        }
        let kind = classify_plain_token_kind(&self.src()[start..last_non_ws]);
        self.pos = last_non_ws;
        self.col = cur_col.saturating_sub(cur.saturating_sub(last_non_ws));
        self.at_line_start = false;
        let mut tr = Vec::new();
        if eat_eol && self.is_rest_of_line_empty_or_comment() {
            self.eat_same_line_trailing(true, &mut tr)?;
        }
        self.emit_token(kind, 0, start, last_non_ws, &tr)?;
        self.builder.finish_node()?;
        Ok((start, last_non_ws))
    }

    fn skip_quoted_scan(&self, mut i: usize, same_line: bool) -> usize {
        let src = self.src();
        let q = src[i];
        i += 1;
        while i < src.len() && (!same_line || !matches!(src[i], b'\n' | b'\r')) {
            if q == b'"' && src[i] == b'\\' {
                i = (i + 2).min(src.len());
            } else if src[i] == q {
                if q == b'\'' && src.get(i + 1) == Some(&b'\'') {
                    i += 2;
                } else {
                    return i + 1;
                }
            } else {
                i += 1;
            }
        }
        i
    }

    fn skip_hws(&self, mut i: usize) -> usize {
        let src = self.src();
        while i < src.len() && matches!(src[i], b' ' | b'\t') {
            i += 1;
        }
        i
    }

    fn skip_props_scan(&self, mut i: usize) -> usize {
        let src = self.src();
        for _ in 0..2 {
            match src.get(i).copied() {
                Some(b'&') => {
                    i += 1;
                    while i < src.len() && is_anchor_byte(src[i]) {
                        i += 1;
                    }
                    i = self.skip_hws(i);
                }
                Some(b'!') => {
                    i += 1;
                    if src.get(i) == Some(&b'<') {
                        while i < src.len() && !matches!(src[i], b'>' | b'\n' | b'\r') {
                            i += 1;
                        }
                        i += usize::from(src.get(i) == Some(&b'>'));
                    } else {
                        while i < src.len() && src[i] > 0x20 && !is_flow_indicator(src[i]) {
                            i += 1;
                        }
                    }
                    i = self.skip_hws(i);
                }
                _ => break,
            }
        }
        i
    }

    fn line_has_block_mapping_colon(&self, i: usize) -> bool {
        let mut i = self.skip_props_scan(i);
        let src = self.src();
        match src.get(i).copied() {
            None | Some(b'\n' | b'\r' | b'#') => false,
            Some(b':') if self.is_sep_after(i + 1) => true,
            Some(b'-' | b'?' | b'|' | b'>') if self.is_sep_after(i + 1) => false,
            Some(b'\'' | b'"') => {
                let after = self.skip_hws(self.skip_quoted_scan(i, true));
                src.get(after) == Some(&b':') && self.is_sep_after(after + 1)
            }
            Some(b'[' | b'{') => self
                .skip_balanced_flow(i, true)
                .map(|p| self.skip_hws(p))
                .is_some_and(|p| src.get(p) == Some(&b':') && self.is_sep_after(p + 1)),
            Some(b'*') => {
                i += 1;
                while i < src.len() && is_anchor_byte(src[i]) {
                    i += 1;
                }
                let p = self.skip_hws(i);
                src.get(p) == Some(&b':') && self.is_sep_after(p + 1)
            }
            Some(_) => {
                let ks = i;
                while i < src.len() && !matches!(src[i], b'\n' | b'\r') {
                    if src[i] == b'#' && i > ks && matches!(src[i - 1], b' ' | b'\t') {
                        return false;
                    }
                    if src[i] == b':' && self.is_sep_after(i + 1) {
                        return true;
                    }
                    i += 1;
                }
                false
            }
        }
    }

    fn skip_balanced_flow(&self, mut i: usize, same_line: bool) -> Option<usize> {
        let src = self.src();
        let mut depth = 0usize;
        while i < src.len() && (!same_line || !matches!(src[i], b'\n' | b'\r')) {
            match src[i] {
                b'[' | b'{' => {
                    depth += 1;
                    i += 1;
                }
                b']' | b'}' => {
                    depth = depth.checked_sub(1)?;
                    i += 1;
                    if depth == 0 {
                        return Some(i);
                    }
                }
                b'\'' | b'"' => i = self.skip_quoted_scan(i, same_line),
                _ => i += 1,
            }
        }
        None
    }

    fn flow_item_is_single_pair(&self) -> bool {
        let src = self.src();
        let mut i = self.skip_props_scan(self.pos);
        match src.get(i).copied() {
            None | Some(b']' | b'}' | b',') => false,
            Some(b'?' | b':') => self.is_flow_sep_after(i + 1),
            Some(b'\'' | b'"') => {
                src.get(self.skip_hws(self.skip_quoted_scan(i, false))) == Some(&b':')
            }
            Some(b'[' | b'{') => self
                .skip_balanced_flow(i, false)
                .map(|p| self.skip_hws(p))
                .is_some_and(|p| src.get(p) == Some(&b':')),
            Some(b'*') => {
                i += 1;
                while i < src.len() && is_anchor_byte(src[i]) {
                    i += 1;
                }
                let p = self.skip_hws(i);
                src.get(p) == Some(&b':') && self.is_flow_sep_after(p + 1)
            }
            Some(_) => {
                let start = i;
                while i < src.len()
                    && !matches!(src[i], b'\n' | b'\r')
                    && !is_flow_indicator(src[i])
                {
                    if src[i] == b'#' && i > start && matches!(src[i - 1], b' ' | b'\t') {
                        return false;
                    }
                    if src[i] == b':' && self.is_flow_sep_after(i + 1) {
                        return true;
                    }
                    i += 1;
                }
                false
            }
        }
    }
}

pub(crate) fn is_valid_tag_handle(h: &str) -> bool {
    if matches!(h, "!" | "!!") {
        return true;
    }
    h.strip_prefix('!')
        .and_then(|s| s.strip_suffix('!'))
        .is_some_and(|mid| {
            !mid.is_empty() && mid.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
        })
}

fn validate_directive(
    raw: &[u8],
    seen_yaml: &mut bool,
    seen_tags: &mut BTreeSet<Vec<u8>>,
) -> Result<(), EditError> {
    let text = core::str::from_utf8(raw).map_err(|_| EditError::SyntaxError)?;
    let rest = text.strip_prefix('%').ok_or(EditError::SyntaxError)?;
    let name_len = rest
        .bytes()
        .take_while(|b| !matches!(b, b' ' | b'\t'))
        .count();
    if name_len == 0 {
        return Err(EditError::SyntaxError);
    }
    let name = &rest[..name_len];
    let args = rest[name_len..].trim_matches([' ', '\t']);
    match name {
        "YAML" => {
            if *seen_yaml {
                return Err(EditError::SyntaxError);
            }
            *seen_yaml = true;
            let mut parts = args.split_ascii_whitespace();
            let ver = parts.next().ok_or(EditError::SyntaxError)?;
            if parts.next().is_some() {
                return Err(EditError::SyntaxError);
            }
            let (maj, min) = ver.split_once('.').ok_or(EditError::SyntaxError)?;
            if maj.is_empty()
                || min.is_empty()
                || !maj.bytes().all(|b| b.is_ascii_digit())
                || !min.bytes().all(|b| b.is_ascii_digit())
            {
                return Err(EditError::SyntaxError);
            }
        }
        "TAG" => {
            let mut parts = args.split_ascii_whitespace();
            let handle = parts.next().ok_or(EditError::SyntaxError)?;
            let prefix = parts.next().ok_or(EditError::SyntaxError)?;
            if parts.next().is_some()
                || !is_valid_tag_handle(handle)
                || prefix.is_empty()
                || prefix.len() > MAX_TAG_PREFIX_BYTES
                || prefix.bytes().any(|b| b <= 0x20 || b == 0x7F)
            {
                return Err(EditError::SyntaxError);
            }
            if seen_tags.len() >= MAX_TAG_HANDLES_PER_DOC {
                return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
            }
            if !seen_tags.insert(handle.as_bytes().to_vec()) {
                return Err(EditError::SyntaxError);
            }
        }
        _ => {}
    }
    Ok(())
}

fn classify_plain_token_kind(raw: &[u8]) -> TokenKind {
    match resolve_yaml_scalar(decode_plain_scalar(raw), YamlScalarStyle::Plain, None) {
        Ok(YamlScalarValue::Null) => TokenKind::NULL,
        Ok(YamlScalarValue::Bool(_)) => TokenKind::BOOL,
        Ok(
            YamlScalarValue::Int(_, _) | YamlScalarValue::Float(_) | YamlScalarValue::NonFinite(_),
        ) => TokenKind::NUMBER,
        _ => TokenKind::SCALAR,
    }
}
