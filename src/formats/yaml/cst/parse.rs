//! Lossless YAML 1.2 Concrete Syntax Tree (CST) parser.

#![forbid(unsafe_code)]

use alloc::collections::BTreeSet;
use alloc::vec::Vec;

use super::scalar::{
    classify_plain_token_kind_fast, decode_double_quoted_cow, parse_block_scalar_header,
};
use super::{is_anchor_byte, is_flow_indicator, pack_yaml_meta};
use crate::model::cst::helpers::eol_len;
use crate::model::cst::layout::EditError;
use crate::model::cst::source::{SourceBuf, SpanRef};
use crate::model::cst::tree::{
    CstBuilder, CstTree, NodeId, TokenId, TriviaKind, TriviaPiece, node_flags, token_flags,
};
use crate::model::cst::{CstLimitError, FormatId, SyntaxKind, TokenKind};

pub(crate) const DEFAULT_YAML_MAX_DEPTH: usize = 128;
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
        pending: Vec::with_capacity(16),
        trail_scratch: Vec::with_capacity(8),
        la_cache: None,
        colon_cache: None,
        last_flow_plain_key: None,
        builder: CstBuilder::new(FormatId::Yaml, src),
        max_depth,
        depth: 0,
    };
    p.parse_stream()?;
    let (end_pos, pending_empty) = (p.pos, p.pending.is_empty());
    let tree = p.builder.finish()?;
    debug_assert_eq!(end_pos, expected_len, "lossless YAML parser dropped bytes");
    debug_assert!(pending_empty, "unattached YAML trivia at EOF");
    Ok(tree)
}

#[derive(Clone, Copy)]
struct Lookahead {
    pos: usize,
    col: usize,
    eof: bool,
}

struct PendingProp {
    kind: TokenKind,
    span: SpanRef,
    lead: Vec<TriviaPiece>,
    trail: Vec<TriviaPiece>,
    ended_line: bool,
}

enum ParseFrame {
    BlockNode(isize, bool, bool, Vec<PendingProp>),
    BlockSeqLoop(usize),
    BlockMapLoop(NodeId, usize),
    EntryValue(usize, bool),
    FlowLoop(Option<NodeId>, bool),
    FlowAfterItem(Option<NodeId>, bool),
    FlowPairAfterKey(NodeId, NodeId, u8, bool, bool),
    FlowNode(Vec<PendingProp>, bool),
    FinishNode(bool),
}

struct YamlParser {
    pos: usize,
    col: usize,
    at_line_start: bool,
    pending: Vec<TriviaPiece>,
    trail_scratch: Vec<TriviaPiece>,
    la_cache: Option<(usize, Lookahead)>,
    colon_cache: Option<(usize, bool)>,
    last_flow_plain_key: Option<(usize, usize)>,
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
    fn is_doc_marker_at(&self, pos: usize, col: usize, m: &[u8; 3]) -> bool {
        col == 0 && self.src().get(pos..pos + 3) == Some(m.as_slice()) && self.is_sep_after(pos + 3)
    }
    #[inline]
    fn is_any_doc_marker(&self, pos: usize, col: usize) -> bool {
        self.is_doc_marker_at(pos, col, b"---") || self.is_doc_marker_at(pos, col, b"...")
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
        if !matches!(self.peek(), Some(b'\r' | b'\n')) {
            return Ok(false);
        }
        let start = self.pos;
        let len = eol_len(self.src(), start);
        self.pos += len;
        TriviaPiece::push_split(out, TriviaKind::Newline, false, start, len)?;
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
            let (line_start, mut saw_tab) = (self.pos, false);
            if self.at_line_start {
                self.eat_run(
                    b' ',
                    if in_flow {
                        TriviaKind::Space
                    } else {
                        TriviaKind::Indent
                    },
                    &mut buf,
                )?;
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
                    || self.line_has_block_mapping_colon_cached(self.pos)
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
            if matches!(src.get(i), Some(b'\r' | b'\n')) {
                i += eol_len(src, i);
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

    #[inline]
    fn peek_next_content(&mut self) -> Lookahead {
        if let Some((cp, la)) = self.la_cache
            && cp == self.pos
        {
            return la;
        }
        let la = self.peek_content_from(self.pos, self.col, self.at_line_start);
        self.la_cache = Some((self.pos, la));
        la
    }

    #[inline]
    fn line_has_block_mapping_colon_cached(&mut self, i: usize) -> bool {
        if let Some((cp, res)) = self.colon_cache
            && cp == i
        {
            return res;
        }
        let res = self.has_mapping_colon_ahead::<false>(i);
        self.colon_cache = Some((i, res));
        res
    }

    fn peek_after_current_line(&self) -> Lookahead {
        let src = self.src();
        let mut i = self.pos;
        while i < src.len() && !matches!(src[i], b'\n' | b'\r') {
            i += 1;
        }
        if i < src.len() {
            i += eol_len(src, i);
        }
        self.peek_content_from(i, 0, true)
    }

    fn is_rest_of_line_empty_or_comment(&self) -> bool {
        let src = self.src();
        let (mut i, mut ws) = (self.pos, false);
        while i < src.len() && matches!(src[i], b' ' | b'\t') {
            i += 1;
            ws = true;
        }
        i >= src.len()
            || matches!(src[i], b'\n' | b'\r')
            || (src[i] == b'#' && (ws || self.at_line_start))
    }

    #[inline]
    fn emit_token_no_trail(
        &mut self,
        kind: TokenKind,
        flags: u8,
        start: usize,
        end: usize,
    ) -> Result<TokenId, EditError> {
        let tid = self.builder.push_token(
            kind,
            flags,
            SpanRef::source(start, end - start)?,
            &self.pending,
            &[],
        )?;
        self.pending.clear();
        Ok(tid)
    }

    #[inline]
    fn emit_token_eat_trail(
        &mut self,
        kind: TokenKind,
        flags: u8,
        start: usize,
        end: usize,
        allow_nl: bool,
    ) -> Result<TokenId, EditError> {
        let mut tr = core::mem::take(&mut self.trail_scratch);
        tr.clear();
        self.eat_same_line_trailing(allow_nl, &mut tr)?;
        let tid = self.builder.push_token(
            kind,
            flags,
            SpanRef::source(start, end - start)?,
            &self.pending,
            &tr,
        )?;
        self.pending.clear();
        tr.clear();
        self.trail_scratch = tr;
        Ok(tid)
    }

    #[inline]
    fn emit_punct(&mut self, len: usize, allow_eol: bool) -> Result<bool, EditError> {
        let start = self.pos;
        self.pos += len;
        self.col += len;
        self.at_line_start = false;
        let eol = allow_eol && self.is_rest_of_line_empty_or_comment();
        self.emit_token_eat_trail(TokenKind::PUNCT, 0, start, start + len, eol)?;
        Ok(eol)
    }

    #[inline]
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
        if eat_eol {
            self.emit_token_eat_trail(TokenKind::NULL, 0, p, p, true)?;
        } else {
            self.emit_token_no_trail(TokenKind::NULL, 0, p, p)?;
        }
        self.builder.finish_node()?;
        Ok(())
    }

    fn mark_merge_key(&mut self, entry_nid: NodeId, map_nid: NodeId, map_flags: u16) {
        self.builder
            .set_node_kind(entry_nid, SyntaxKind::YAML_MERGE_KEY);
        self.builder
            .set_node_flags(map_nid, map_flags | node_flags::MERGED_MAP);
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
        let (mut doc_idx, mut prev_had_end) = (0usize, false);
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
        self.emit_token_no_trail(TokenKind::EOF, 0, eof, eof)?;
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
        let (mut had_dir, mut seen_yaml, mut seen_tags) = (false, false, BTreeSet::new());
        while {
            let la = self.peek_next_content();
            !la.eof && la.col == 0 && self.src()[la.pos] == b'%'
        } {
            self.eat_leading_trivia(false)?;
            self.parse_directive(&mut seen_yaml, &mut seen_tags)?;
            had_dir = true;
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
        if la2.eof || self.is_any_doc_marker(la2.pos, la2.col) {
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
        let (start, mut end, src) = (self.pos, self.pos, self.src());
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
        self.emit_token_eat_trail(TokenKind::DIRECTIVE, 0, start, end, true)?;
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
            if la.eof
                || (!in_flow
                    && props.last().is_some_and(|p| p.ended_line)
                    && (la.col as isize) <= min_indent)
            {
                break;
            }
            let (kind, is_anc) = match self.src()[la.pos] {
                b'&' if !has_anc => (TokenKind::ANCHOR, true),
                b'!' if !has_tag => (TokenKind::TAG, false),
                _ => break,
            };
            self.eat_leading_trivia(in_flow)?;
            let (lead, start) = (core::mem::take(&mut self.pending), self.pos);
            let end = self.scan_prop_end(start, is_anc)?;
            (self.col, self.pos) = (self.col + end - start, end);
            if is_anc {
                has_anc = true;
            } else {
                has_tag = true;
            }
            let sep_ok = matches!(self.peek(), None | Some(b' ' | b'\t' | b'\n' | b'\r'))
                || (in_flow && matches!(self.peek(), Some(b',' | b']' | b'}')));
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

    fn scan_prop_end(&self, start: usize, is_anc: bool) -> Result<usize, EditError> {
        let (src, mut i) = (self.src(), start + 1);
        if is_anc {
            while i < src.len() && is_anchor_byte(src[i]) {
                i += 1;
            }
            return (i > start + 1).then_some(i).ok_or(EditError::SyntaxError);
        }
        if src.get(i) == Some(&b'<') {
            i += 1;
            while i < src.len() {
                let ch = src[i];
                i += 1;
                if ch == b'>' {
                    return Ok(i);
                }
                if ch <= 0x20 {
                    return Err(EditError::SyntaxError);
                }
            }
            return Err(EditError::SyntaxError);
        }
        while i < src.len() && src[i] > 0x20 && src[i] != 0x7F && !is_flow_indicator(src[i]) {
            i += 1;
        }
        Ok(i)
    }

    fn finish_container(&mut self) -> Result<(), EditError> {
        self.builder.finish_node()?;
        self.depth -= 1;
        Ok(())
    }

    #[inline]
    fn eat_opt_props(
        &mut self,
        in_flow: bool,
        min_indent: isize,
    ) -> Result<Vec<PendingProp>, EditError> {
        if matches!(self.peek(), Some(b'&' | b'!')) {
            self.eat_node_properties(in_flow, min_indent)
        } else {
            Ok(Vec::new())
        }
    }

    fn open_flow_collection(
        &mut self,
        is_map: bool,
        props: Vec<PendingProp>,
        eat_eol: bool,
        stack: &mut Vec<ParseFrame>,
    ) -> Result<(), EditError> {
        self.enter_depth()?;
        let kind = if is_map {
            SyntaxKind::MAPPING
        } else {
            SyntaxKind::SEQUENCE
        };
        let nid = self.builder.start_node(kind, node_flags::FLOW, 0)?;
        self.emit_props(props)?;
        self.emit_punct(1, true)?;
        stack.push(ParseFrame::FlowLoop(is_map.then_some(nid), eat_eol));
        Ok(())
    }

    fn start_flow_pair_body(
        &mut self,
        map_nid: NodeId,
        entry_nid: NodeId,
        close_delim: u8,
        require_colon: bool,
        stack: &mut Vec<ParseFrame>,
    ) -> Result<(), EditError> {
        let mut has_q = false;
        if self.peek() == Some(b'?') && self.is_flow_sep_after(self.pos + 1) {
            self.emit_punct(1, true)?;
            self.eat_leading_trivia(true)?;
            has_q = true;
        }
        let kprops = self.eat_opt_props(true, -1)?;
        if !kprops.is_empty() {
            self.eat_leading_trivia(true)?;
        }
        let is_json_key = matches!(self.peek(), Some(b'"' | b'\'' | b'{' | b'['));
        stack.push(ParseFrame::FlowPairAfterKey(
            map_nid,
            entry_nid,
            close_delim,
            require_colon,
            is_json_key,
        ));
        match self.peek() {
            Some(b':') if self.is_flow_sep_after(self.pos + 1) => {
                self.last_flow_plain_key = None;
                self.emit_empty_null(kprops, false)?;
            }
            Some(b',') if !has_q && kprops.is_empty() => return Err(EditError::SyntaxError),
            Some(b) if b == b',' || b == close_delim => {
                self.last_flow_plain_key = None;
                self.emit_empty_null(kprops, false)?;
            }
            _ => stack.push(ParseFrame::FlowNode(kprops, true)),
        }
        Ok(())
    }

    fn push_block_mapping_value(
        &mut self,
        map_col: usize,
        stack: &mut Vec<ParseFrame>,
    ) -> Result<(), EditError> {
        let c_start = self.pos;
        (self.pos, self.col, self.at_line_start) = (self.pos + 1, self.col + 1, false);
        let eol = self.is_rest_of_line_empty_or_comment();
        let has_nested = eol && {
            let la = self.peek_after_current_line();
            !la.eof
                && !self.is_any_doc_marker(la.pos, la.col)
                && (la.col > map_col
                    || (la.col == map_col
                        && self.src()[la.pos] == b'-'
                        && self.is_sep_after(la.pos + 1)))
        };
        if eol && !has_nested {
            self.emit_token_eat_trail(TokenKind::PUNCT, 0, c_start, c_start + 1, false)?;
            self.emit_empty_null(Vec::new(), true)
        } else {
            self.emit_token_eat_trail(TokenKind::PUNCT, 0, c_start, c_start + 1, has_nested)?;
            stack.push(ParseFrame::BlockNode(
                map_col as isize,
                true,
                false,
                Vec::new(),
            ));
            Ok(())
        }
    }

    fn parse_block_node(
        &mut self,
        parent_indent: isize,
        allow_same_seq: bool,
        allow_inline_block: bool,
        props: Vec<PendingProp>,
    ) -> Result<(), EditError> {
        let mut stack = Vec::with_capacity(32);
        stack.push(ParseFrame::BlockNode(
            parent_indent,
            allow_same_seq,
            allow_inline_block,
            props,
        ));
        while let Some(frame) = stack.pop() {
            match frame {
                ParseFrame::FinishNode(leave_depth) => {
                    self.builder.finish_node()?;
                    if leave_depth {
                        self.depth -= 1;
                    }
                }
                ParseFrame::BlockNode(
                    parent_indent,
                    allow_same_seq,
                    allow_inline_block,
                    mut props,
                ) => {
                    let la = self.peek_next_content();
                    if la.eof || self.is_any_doc_marker(la.pos, la.col) {
                        self.emit_empty_null(props, false)?;
                        continue;
                    }
                    let b = self.src()[la.pos];
                    let is_seq = b == b'-' && self.is_sep_after(la.pos + 1);
                    let is_map = !is_seq
                        && (self.line_has_block_mapping_colon_cached(la.pos)
                            || (b == b'?' && self.is_sep_after(la.pos + 1)));
                    let min_col = parent_indent + isize::from(!(is_seq && allow_same_seq));
                    if (la.col as isize) < min_col {
                        self.emit_empty_null(props, false)?;
                        continue;
                    }
                    let inline_same_line = !self.at_line_start
                        && !self
                            .src()
                            .get(self.pos..la.pos)
                            .is_some_and(|s| s.iter().any(|&c| c == b'\n' || c == b'\r'));
                    if is_seq || is_map {
                        if inline_same_line && !allow_inline_block {
                            return Err(EditError::SyntaxError);
                        }
                        self.enter_depth()?;
                        let (kind, off) = if is_seq {
                            let o = if parent_indent >= 0 {
                                (la.col as isize - parent_indent).max(0) as u16
                            } else {
                                0
                            };
                            (SyntaxKind::SEQUENCE, o)
                        } else {
                            (SyntaxKind::MAPPING, 0)
                        };
                        let nid = self.builder.start_node(
                            kind,
                            0,
                            pack_yaml_meta(la.col.min(u16::MAX as usize) as u16, off),
                        )?;
                        self.emit_props(props)?;
                        stack.push(if is_seq {
                            ParseFrame::BlockSeqLoop(la.col)
                        } else {
                            ParseFrame::BlockMapLoop(nid, la.col)
                        });
                        continue;
                    }
                    if props.is_empty() && matches!(b, b'&' | b'!') {
                        props = self.eat_node_properties(false, parent_indent)?;
                        if props.last().is_some_and(|p| p.ended_line) {
                            stack.push(ParseFrame::BlockNode(
                                parent_indent,
                                allow_same_seq,
                                false,
                                props,
                            ));
                            continue;
                        }
                        let la_after = self.peek_next_content();
                        if la_after.eof
                            || self.is_any_doc_marker(la_after.pos, la_after.col)
                            || (la_after.col as isize) <= parent_indent
                        {
                            self.emit_empty_null(props, false)?;
                            continue;
                        }
                    }
                    self.eat_leading_trivia(false)?;
                    match self.peek() {
                        None => self.emit_empty_null(props, false)?,
                        Some(b @ (b'{' | b'[')) => {
                            self.open_flow_collection(b == b'{', props, true, &mut stack)?
                        }
                        Some(b'*') => self.parse_alias(false, true, &props)?,
                        Some(b'|' | b'>') => self.parse_block_scalar(parent_indent, props)?,
                        Some(q @ (b'\'' | b'"')) => {
                            self.parse_quoted_node(parent_indent, false, true, q == b'"', props)?
                        }
                        Some(_) => {
                            self.parse_plain_scalar_node(parent_indent, false, false, true, props)?;
                        }
                    }
                }
                ParseFrame::BlockSeqLoop(seq_col) => {
                    let la = self.peek_next_content();
                    if la.eof
                        || la.col != seq_col
                        || self.is_any_doc_marker(la.pos, la.col)
                        || self.src()[la.pos] != b'-'
                        || !self.is_sep_after(la.pos + 1)
                    {
                        self.finish_container()?;
                        continue;
                    }
                    self.eat_leading_trivia(false)?;
                    self.builder.start_node(SyntaxKind::ITEM, 0, 0)?;
                    let eol = self.emit_punct(1, true)?;
                    stack.push(ParseFrame::BlockSeqLoop(seq_col));
                    stack.push(ParseFrame::FinishNode(false));
                    stack.push(ParseFrame::BlockNode(
                        seq_col as isize,
                        false,
                        !eol,
                        Vec::new(),
                    ));
                }
                ParseFrame::BlockMapLoop(map_nid, map_col) => {
                    let la = self.peek_next_content();
                    if la.eof || la.col != map_col || self.is_any_doc_marker(la.pos, la.col) {
                        self.finish_container()?;
                        continue;
                    }
                    let is_explicit = self.src()[la.pos] == b'?' && self.is_sep_after(la.pos + 1);
                    if !is_explicit && !self.line_has_block_mapping_colon_cached(la.pos) {
                        self.finish_container()?;
                        continue;
                    }
                    stack.push(ParseFrame::BlockMapLoop(map_nid, map_col));
                    self.eat_leading_trivia(false)?;
                    let entry_nid = self.builder.start_node(SyntaxKind::ENTRY, 0, 0)?;
                    stack.push(ParseFrame::FinishNode(false));
                    stack.push(ParseFrame::EntryValue(map_col, is_explicit));
                    if is_explicit {
                        self.emit_punct(1, true)?;
                        stack.push(ParseFrame::BlockNode(
                            map_col as isize,
                            true,
                            false,
                            Vec::new(),
                        ));
                        continue;
                    }
                    let props = self.eat_opt_props(false, map_col as isize)?;
                    let is_merge = match self.peek() {
                        Some(b':') if self.is_sep_after(self.pos + 1) => {
                            self.emit_empty_null(props, false)?;
                            false
                        }
                        Some(q @ (b'\'' | b'"')) => {
                            self.parse_quoted_node(
                                map_col as isize,
                                false,
                                false,
                                q == b'"',
                                props,
                            )?;
                            false
                        }
                        Some(b @ (b'{' | b'[')) => {
                            self.open_flow_collection(b == b'{', props, false, &mut stack)?;
                            false
                        }
                        Some(b'*') => {
                            self.parse_alias(false, false, &props)?;
                            false
                        }
                        _ => {
                            let no_props = props.is_empty();
                            let span = self.parse_plain_scalar_node(
                                map_col as isize,
                                false,
                                true,
                                false,
                                props,
                            )?;
                            no_props && &self.src()[span.0..span.1] == b"<<"
                        }
                    };
                    if is_merge {
                        self.mark_merge_key(entry_nid, map_nid, 0);
                    }
                }
                ParseFrame::EntryValue(map_col, explicit) => {
                    if explicit {
                        let la = self.peek_next_content();
                        if !la.eof
                            && la.col == map_col
                            && self.src()[la.pos] == b':'
                            && self.is_sep_after(la.pos + 1)
                        {
                            self.eat_leading_trivia(false)?;
                            self.push_block_mapping_value(map_col, &mut stack)?;
                        } else {
                            self.emit_empty_null(Vec::new(), false)?;
                        }
                    } else {
                        self.eat_leading_trivia(false)?;
                        if self.peek() != Some(b':') || !self.is_sep_after(self.pos + 1) {
                            return Err(EditError::SyntaxError);
                        }
                        self.push_block_mapping_value(map_col, &mut stack)?;
                    }
                }
                ParseFrame::FlowLoop(map_nid, eat_eol) => {
                    self.eat_leading_trivia(true)?;
                    let close = if map_nid.is_some() { b'}' } else { b']' };
                    match self.peek() {
                        Some(b) if b == close => {
                            if !self.emit_punct(1, eat_eol)? && eat_eol {
                                return Err(EditError::SyntaxError);
                            }
                            self.finish_container()?;
                        }
                        None => return Err(EditError::SyntaxError),
                        _ => {
                            stack.push(ParseFrame::FlowAfterItem(map_nid, eat_eol));
                            if let Some(mn) = map_nid {
                                let en = self.builder.start_node(
                                    SyntaxKind::ENTRY,
                                    node_flags::FLOW,
                                    0,
                                )?;
                                self.start_flow_pair_body(mn, en, b'}', false, &mut stack)?;
                            } else {
                                self.builder
                                    .start_node(SyntaxKind::ITEM, node_flags::FLOW, 0)?;
                                if self.has_mapping_colon_ahead::<true>(self.pos) {
                                    self.enter_depth()?;
                                    let mn = self.builder.start_node(
                                        SyntaxKind::MAPPING,
                                        node_flags::FLOW,
                                        0,
                                    )?;
                                    let en = self.builder.start_node(
                                        SyntaxKind::ENTRY,
                                        node_flags::FLOW,
                                        0,
                                    )?;
                                    stack.push(ParseFrame::FinishNode(true));
                                    stack.push(ParseFrame::FinishNode(false));
                                    self.start_flow_pair_body(mn, en, b']', true, &mut stack)?;
                                } else {
                                    let ip = self.eat_opt_props(true, -1)?;
                                    stack.push(ParseFrame::FlowNode(ip, false));
                                }
                            }
                        }
                    }
                }
                ParseFrame::FlowAfterItem(map_nid, eat_eol) => {
                    self.eat_leading_trivia(true)?;
                    let close = if map_nid.is_some() { b'}' } else { b']' };
                    if self.peek() == Some(b',') {
                        self.emit_punct(1, true)?;
                    } else if self.peek() != Some(close) {
                        return Err(EditError::SyntaxError);
                    }
                    self.builder.finish_node()?;
                    stack.push(ParseFrame::FlowLoop(map_nid, eat_eol));
                }
                ParseFrame::FlowPairAfterKey(
                    map_nid,
                    entry_nid,
                    close_delim,
                    require_colon,
                    is_json_key,
                ) => {
                    if !is_json_key
                        && self
                            .last_flow_plain_key
                            .take()
                            .is_some_and(|(s, e)| &self.src()[s..e] == b"<<")
                    {
                        self.mark_merge_key(entry_nid, map_nid, node_flags::FLOW);
                    }
                    self.eat_leading_trivia(true)?;
                    if self.peek() == Some(b':')
                        && (is_json_key || self.is_flow_sep_after(self.pos + 1))
                    {
                        self.emit_punct(1, true)?;
                        self.eat_leading_trivia(true)?;
                        if self.peek().is_some_and(|b| b == b',' || b == close_delim) {
                            self.emit_empty_null(Vec::new(), false)?;
                        } else {
                            let vp = self.eat_opt_props(true, -1)?;
                            stack.push(ParseFrame::FlowNode(vp, false));
                        }
                    } else if require_colon {
                        return Err(EditError::SyntaxError);
                    } else {
                        self.emit_empty_null(Vec::new(), false)?;
                    }
                }
                ParseFrame::FlowNode(props, is_key) => {
                    self.last_flow_plain_key = None;
                    self.eat_leading_trivia(true)?;
                    match self.peek() {
                        Some(b @ (b'{' | b'[')) => {
                            self.open_flow_collection(b == b'{', props, false, &mut stack)?
                        }
                        Some(b'*') => self.parse_alias(true, false, &props)?,
                        Some(q @ (b'\'' | b'"')) => {
                            self.parse_quoted_node(-1, true, false, q == b'"', props)?
                        }
                        Some(b',' | b']' | b'}') | None => {
                            if props.is_empty() {
                                return Err(EditError::SyntaxError);
                            }
                            self.emit_empty_null(props, false)?;
                        }
                        _ => {
                            let no_props = props.is_empty();
                            let span =
                                self.parse_plain_scalar_node(-1, true, is_key, false, props)?;
                            if is_key && no_props {
                                self.last_flow_plain_key = Some(span);
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn emit_leaf_token(
        &mut self,
        kind: TokenKind,
        flags: u8,
        start: usize,
        end: usize,
        eat_eol: bool,
        require_eol: bool,
    ) -> Result<(), EditError> {
        self.at_line_start = false;
        if eat_eol {
            if !self.is_rest_of_line_empty_or_comment() {
                if require_eol {
                    return Err(EditError::SyntaxError);
                }
                self.emit_token_no_trail(kind, flags, start, end)?;
                return Ok(());
            }
            self.emit_token_eat_trail(kind, flags, start, end, true)?;
        } else {
            self.emit_token_no_trail(kind, flags, start, end)?;
        }
        Ok(())
    }

    fn parse_alias(
        &mut self,
        in_flow: bool,
        eat_eol: bool,
        props: &[PendingProp],
    ) -> Result<(), EditError> {
        if !props.is_empty() {
            return Err(EditError::SyntaxError);
        }
        self.builder.start_node(
            SyntaxKind::YAML_ALIAS,
            if in_flow { node_flags::FLOW } else { 0 },
            0,
        )?;
        let start = self.pos;
        let end = self.scan_prop_end(start, true)?;
        (self.col, self.pos) = (self.col + end - start, end);
        self.emit_leaf_token(TokenKind::ALIAS, 0, start, end, eat_eol, true)?;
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
        let fl = if in_flow { node_flags::FLOW } else { 0 };
        self.builder.start_node(SyntaxKind::SCALAR, fl, 0)?;
        self.emit_props(props)?;
        let (start, quote, mut closed) = (self.pos, if double { b'"' } else { b'\'' }, false);
        (self.pos, self.col) = (self.pos + 1, self.col + 1);
        while self.pos < self.src().len() {
            let b = self.src()[self.pos];
            if double && b == b'\\' {
                (self.pos, self.col) = (self.pos + 1, self.col + 1);
                match self.peek() {
                    Some(b'\r' | b'\n') => {
                        (self.pos, self.col) = (self.pos + eol_len(self.src(), self.pos), 0);
                        self.check_multiline_continuation(in_flow, min_indent)?;
                    }
                    Some(_) => (self.pos, self.col) = (self.pos + 1, self.col + 1),
                    None => return Err(EditError::SyntaxError),
                }
            } else if b == quote {
                let step = 1 + usize::from(!double && self.peek_at(self.pos + 1) == Some(b'\''));
                (self.pos, self.col) = (self.pos + step, self.col + step);
                if step == 1 {
                    closed = true;
                    break;
                }
            } else if matches!(b, b'\r' | b'\n') {
                (self.pos, self.col) = (self.pos + eol_len(self.src(), self.pos), 0);
                self.check_multiline_continuation(in_flow, min_indent)?;
            } else {
                (self.pos, self.col) = (self.pos + 1, self.col + 1);
            }
        }
        if !closed {
            return Err(EditError::SyntaxError);
        }
        let end = self.pos;
        if double {
            decode_double_quoted_cow(&self.src()[start..end])?;
        }
        let tf = if double {
            token_flags::DOUBLE_QUOTED
        } else {
            token_flags::SINGLE_QUOTED
        };
        self.emit_leaf_token(TokenKind::STRING, tf, start, end, eat_eol, true)?;
        self.builder.finish_node()?;
        Ok(())
    }

    fn check_multiline_continuation(
        &self,
        in_flow: bool,
        min_indent: isize,
    ) -> Result<(), EditError> {
        if self.is_any_doc_marker(self.pos, 0) {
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
        let (start, src) = (self.pos, self.src());
        let line_end = src[start..]
            .iter()
            .position(|&b| matches!(b, b'\n' | b'\r'))
            .map_or(src.len(), |r| start + r);
        let after_hdr = if line_end < src.len() {
            line_end + eol_len(src, line_end)
        } else {
            line_end
        };
        let hdr = parse_block_scalar_header(&src[start..after_hdr])?;

        let (mut cur, mut end) = (after_hdr, after_hdr);
        let (mut content_indent, mut max_empty_sp) = (
            hdr.explicit_indent
                .map(|m| parent_indent.max(0) as usize + m),
            0usize,
        );
        while cur < src.len() && !self.is_any_doc_marker(cur, 0) {
            let sp = src[cur..].iter().take_while(|&&b| b == b' ').count();
            cur += sp;
            if src.get(cur).is_none_or(|&b| matches!(b, b'\n' | b'\r')) {
                if content_indent.is_none() {
                    max_empty_sp = max_empty_sp.max(sp);
                }
                if cur < src.len() {
                    cur += eol_len(src, cur);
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
                cur += eol_len(src, cur);
            }
            end = cur;
        }
        let ended_nl = end > start && matches!(src[end - 1], b'\n' | b'\r');
        self.pos = end;
        (self.col, self.at_line_start) = if ended_nl {
            (0, true)
        } else {
            (self.col + end - start, false)
        };
        self.emit_token_no_trail(TokenKind::SCALAR, token_flags::BLOCK_SCALAR, start, end)?;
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
        let sep_next = if in_flow {
            self.is_flow_sep_after(self.pos + 1)
        } else {
            self.is_sep_after(self.pos + 1)
        };
        if self.peek().is_some_and(|b| {
            b"@`%,[]{}|>#&*!'\"".contains(&b) || (matches!(b, b'-' | b'?' | b':') && sep_next)
        }) {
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
            let next = self.skip_hws(cur);
            if self.peek_at(next).is_none_or(|b| b == b'#') {
                break;
            }
            let (mut scan, mut saw_nl) = (next, false);
            while let Some(b) = self.peek_at(scan) {
                if !matches!(b, b'\r' | b'\n') {
                    break;
                }
                scan += eol_len(self.src(), scan);
                saw_nl = true;
                let ws_end = self.skip_hws(scan);
                if self
                    .peek_at(ws_end)
                    .is_some_and(|c| matches!(c, b'\n' | b'\r'))
                {
                    scan = ws_end;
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
                || self.is_any_doc_marker(scan, next_col)
                || (in_flow && is_flow_indicator(self.src()[scan]))
                || (!in_flow
                    && ((next_col as isize) <= min_indent
                        || (self.src()[scan] == b':' && self.is_sep_after(scan + 1))
                        || self.has_mapping_colon_ahead::<false>(scan)))
            {
                break;
            }
            (cur, cur_col) = (scan, next_col);
        }
        if last_non_ws == start {
            return Err(EditError::SyntaxError);
        }
        let kind = classify_plain_token_kind_fast(&self.src()[start..last_non_ws]);
        self.pos = last_non_ws;
        self.col = cur_col.saturating_sub(cur.saturating_sub(last_non_ws));
        self.emit_leaf_token(kind, 0, start, last_non_ws, eat_eol, false)?;
        self.builder.finish_node()?;
        Ok((start, last_non_ws))
    }

    fn skip_quoted_scan(&self, mut i: usize, same_line: bool) -> usize {
        let (src, q) = (self.src(), self.src()[i]);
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

    #[inline]
    fn skip_hws(&self, mut i: usize) -> usize {
        let src = self.src();
        while i < src.len() && matches!(src[i], b' ' | b'\t') {
            i += 1;
        }
        i
    }

    #[inline]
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
                Some(b'!') => i = self.skip_hws(self.scan_prop_end(i, false).unwrap_or(src.len())),
                _ => break,
            }
        }
        i
    }

    fn skip_balanced_flow(&self, mut i: usize, same_line: bool) -> Option<usize> {
        let (src, mut depth) = (self.src(), 0usize);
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

    #[inline]
    fn has_mapping_colon_ahead<const IN_FLOW: bool>(&self, start: usize) -> bool {
        let src = self.src();
        let mut i = self.skip_props_scan(start);
        let sep_ok = |p: usize| {
            if IN_FLOW {
                self.is_flow_sep_after(p)
            } else {
                self.is_sep_after(p)
            }
        };
        match src.get(i).copied() {
            None => false,
            Some(b'\n' | b'\r' | b'#') if !IN_FLOW => false,
            Some(b']' | b'}' | b',') if IN_FLOW => false,
            Some(b'?') if IN_FLOW && self.is_flow_sep_after(i + 1) => true,
            Some(b':') if sep_ok(i + 1) => true,
            Some(b'-' | b'?' | b'|' | b'>') if !IN_FLOW && self.is_sep_after(i + 1) => false,
            Some(b'\'' | b'"') => {
                let p = self.skip_hws(self.skip_quoted_scan(i, !IN_FLOW));
                src.get(p) == Some(&b':') && (IN_FLOW || self.is_sep_after(p + 1))
            }
            Some(b'[' | b'{') => self
                .skip_balanced_flow(i, !IN_FLOW)
                .map(|p| self.skip_hws(p))
                .is_some_and(|p| {
                    src.get(p) == Some(&b':') && (IN_FLOW || self.is_sep_after(p + 1))
                }),
            Some(b'*') => {
                i += 1;
                while i < src.len() && is_anchor_byte(src[i]) {
                    i += 1;
                }
                let p = self.skip_hws(i);
                src.get(p) == Some(&b':') && sep_ok(p + 1)
            }
            Some(_) => {
                let ks = i;
                while i < src.len()
                    && !matches!(src[i], b'\n' | b'\r')
                    && (!IN_FLOW || !is_flow_indicator(src[i]))
                {
                    if src[i] == b'#' && i > ks && matches!(src[i - 1], b' ' | b'\t') {
                        return false;
                    }
                    if src[i] == b':' && sep_ok(i + 1) {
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
    matches!(h, "!" | "!!")
        || h.strip_prefix('!')
            .and_then(|s| s.strip_suffix('!'))
            .is_some_and(|mid| {
                !mid.is_empty() && mid.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
            })
}

pub(crate) fn parse_tag_directive(
    text: &str,
    max_prefix: usize,
) -> Result<Option<(&str, &str)>, EditError> {
    let Some(rest) = text
        .strip_prefix("%TAG")
        .filter(|r| r.starts_with([' ', '\t']))
    else {
        return Ok(None);
    };
    let mut parts = rest.split_ascii_whitespace();
    let (Some(handle), Some(pfx), None) = (parts.next(), parts.next(), parts.next()) else {
        return Err(EditError::SyntaxError);
    };
    if !is_valid_tag_handle(handle) || pfx.is_empty() || pfx.len() > max_prefix {
        return Err(EditError::SyntaxError);
    }
    Ok(Some((handle, pfx)))
}

fn validate_directive(
    raw: &[u8],
    seen_yaml: &mut bool,
    seen_tags: &mut BTreeSet<Vec<u8>>,
) -> Result<(), EditError> {
    let text = core::str::from_utf8(raw).map_err(|_| EditError::SyntaxError)?;
    let mut parts = text.split_ascii_whitespace();
    match parts.next() {
        Some("%YAML") => {
            if *seen_yaml {
                return Err(EditError::SyntaxError);
            }
            let (Some(ver), None) = (parts.next(), parts.next()) else {
                return Err(EditError::SyntaxError);
            };
            let (maj, min) = ver.split_once('.').ok_or(EditError::SyntaxError)?;
            if maj.is_empty()
                || min.is_empty()
                || !maj.bytes().all(|b| b.is_ascii_digit())
                || !min.bytes().all(|b| b.is_ascii_digit())
            {
                return Err(EditError::SyntaxError);
            }
            *seen_yaml = true;
            Ok(())
        }
        Some("%TAG") => {
            let (handle, _) =
                parse_tag_directive(text, MAX_TAG_PREFIX_BYTES)?.ok_or(EditError::SyntaxError)?;
            if seen_tags.len() >= MAX_TAG_HANDLES_PER_DOC {
                return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
            }
            seen_tags
                .insert(handle.as_bytes().to_vec())
                .then_some(())
                .ok_or(EditError::SyntaxError)
        }
        _ => Ok(()),
    }
}
