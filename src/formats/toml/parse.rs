//! Lossless TOML 1.0/1.1 Concrete Syntax Tree (CST) parser (`no_std + alloc`,
//! `#![forbid(unsafe_code)]`) with explicit heap container stack and strict spec validation.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::model::cst::layout::EditError;
use crate::model::cst::source::{SourceBuf, SpanRef};
use crate::model::cst::tree::{
    CstBuilder, CstTree, TriviaKind as TrK, TriviaPiece, node_flags as NF, token_flags as TF,
};
use crate::model::cst::{CstLimitError, FormatId, SyntaxKind as SK, TokenKind as TK};

use super::project::validate_toml_semantics;
use super::scalar::{
    is_bare_key_byte, is_value_terminator, looks_like_datetime, parse_toml_number,
    scan_multiline_string, scan_single_line_string, scan_toml_datetime, validate_comment_bytes,
};
use super::{
    SK_ARRAY_TABLE_SECTION, SK_HEADER, SK_KEY_PATH, SK_TABLE_SECTION, TF_MULTILINE, TF_TEMPORAL,
    TK_DATETIME, TomlLimits, TomlSpec,
};

/// Parses a TOML 1.1 document into a lossless [`CstTree`] with default [`TomlLimits`].
pub fn parse_toml_cst(src: SourceBuf) -> Result<CstTree, EditError> {
    parse_toml_cst_with_limits(src, TomlSpec::V1_1, TomlLimits::default())
}

/// Parses a TOML document under `spec` (`V1_0` or `V1_1`) into a lossless [`CstTree`].
pub fn parse_toml_cst_with_spec(src: SourceBuf, spec: TomlSpec) -> Result<CstTree, EditError> {
    parse_toml_cst_with_limits(src, spec, TomlLimits::default())
}

/// Validates raw UTF-8 bytes as strict TOML 1.1.
pub fn validate(src: &[u8]) -> Result<(), EditError> {
    validate_with_spec(src, TomlSpec::V1_1)
}

/// Validates raw UTF-8 bytes as strict TOML under `spec`.
pub fn validate_with_spec(src: &[u8], spec: TomlSpec) -> Result<(), EditError> {
    let _ = parse_toml_cst_with_limits(
        SourceBuf::from_utf8(src.to_vec())?,
        spec,
        TomlLimits::default(),
    )?;
    Ok(())
}

/// Parses a TOML document into a lossless [`CstTree`] enforcing `spec` and `limits`.
pub fn parse_toml_cst_with_limits(
    src: SourceBuf,
    spec: TomlSpec,
    limits: TomlLimits,
) -> Result<CstTree, EditError> {
    if core::str::from_utf8(src.as_bytes()).is_err() {
        return Err(EditError::SyntaxError);
    }
    let mut p = TomlParser {
        builder: CstBuilder::new(FormatId::Toml, src),
        pos: 0,
        spec,
        limits,
        section_open: false,
        node_count: 0,
    };
    p.parse_document()?;
    let tree = p.builder.finish()?;
    validate_toml_semantics(&tree, spec, limits)?;
    Ok(tree)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InlineKind {
    Array,
    Table,
}

#[derive(Debug, Clone, Copy)]
struct InlineFrame {
    kind: InlineKind,
    expect_comma_or_close: bool,
}

struct TomlParser {
    builder: CstBuilder,
    pos: usize,
    spec: TomlSpec,
    limits: TomlLimits,
    section_open: bool,
    node_count: usize,
}

impl TomlParser {
    #[inline]
    fn src(&self) -> &[u8] {
        self.builder.source_bytes()
    }

    #[inline]
    fn bump_node(&mut self) -> Result<(), EditError> {
        self.node_count += 1;
        if self.limits.max_nodes > 0 && self.node_count > self.limits.max_nodes {
            return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
        }
        Ok(())
    }

    fn parse_document(&mut self) -> Result<(), EditError> {
        self.builder
            .start_node(SK::ROOT, 0, u32::from(self.spec.is_v11()))?;
        let mut leading = Vec::new();
        loop {
            leading.clear();
            self.collect_leading_trivia(&mut leading, true)?;
            if self.pos >= self.src().len() {
                if self.section_open {
                    self.builder.finish_node()?;
                }
                let eof = SpanRef::source(self.pos, 0)?;
                self.builder.push_token(TK::EOF, 0, eof, &leading, &[])?;
                break;
            }
            if self.src()[self.pos] == b'[' {
                if self.section_open {
                    self.builder.finish_node()?;
                }
                self.parse_table_header(&leading)?;
                self.section_open = true;
            } else {
                self.parse_key_value_statement(&leading)?;
            }
        }
        self.builder.finish_node()?;
        Ok(())
    }

    fn collect_hws(&mut self, out: &mut Vec<TriviaPiece>) -> Result<(), EditError> {
        let len = self.src().len();
        while self.pos < len && matches!(self.src()[self.pos], b' ' | b'\t') {
            let (b, start) = (self.src()[self.pos], self.pos);
            while self.pos < len && self.src()[self.pos] == b {
                self.pos += 1;
            }
            let kind = if b == b'\t' { TrK::Tab } else { TrK::Space };
            TriviaPiece::push_split(out, kind, false, start, self.pos - start)?;
        }
        Ok(())
    }

    fn scan_comment_piece(&mut self, out: &mut Vec<TriviaPiece>) -> Result<bool, EditError> {
        let len = self.src().len();
        if self.src().get(self.pos) != Some(&b'#') {
            return Ok(false);
        }
        let start = self.pos;
        self.pos += 1;
        while self.pos < len && !matches!(self.src()[self.pos], b'\n' | b'\r') {
            self.pos += 1;
        }
        validate_comment_bytes(&self.src()[start + 1..self.pos])?;
        if self.pos < len
            && self.src()[self.pos] == b'\r'
            && self.src().get(self.pos + 1) != Some(&b'\n')
        {
            return Err(EditError::SyntaxError);
        }
        TriviaPiece::push_split(out, TrK::LineComment, false, start, self.pos - start)?;
        Ok(true)
    }

    fn scan_eol_piece(&mut self, out: &mut Vec<TriviaPiece>) -> Result<bool, EditError> {
        match self.src().get(self.pos) {
            Some(b'\n') => {
                out.push(TriviaPiece::new(TrK::Newline, false, self.pos, 1)?);
                self.pos += 1;
                Ok(true)
            }
            Some(b'\r') => {
                if self.src().get(self.pos + 1) != Some(&b'\n') {
                    return Err(EditError::SyntaxError);
                }
                out.push(TriviaPiece::new(TrK::Newline, false, self.pos, 2)?);
                self.pos += 2;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn collect_leading_trivia(
        &mut self,
        out: &mut Vec<TriviaPiece>,
        allow_nl: bool,
    ) -> Result<(), EditError> {
        loop {
            let before = self.pos;
            self.collect_hws(out)?;
            if allow_nl {
                let _ = self.scan_comment_piece(out)?;
                let _ = self.scan_eol_piece(out)?;
            }
            if self.pos == before {
                return Ok(());
            }
        }
    }

    fn collect_statement_trailing(&mut self, out: &mut Vec<TriviaPiece>) -> Result<(), EditError> {
        self.collect_hws(out)?;
        let _ = self.scan_comment_piece(out)?;
        if self.pos < self.src().len() && !self.scan_eol_piece(out)? {
            return Err(EditError::SyntaxError);
        }
        Ok(())
    }

    fn collect_inline_trailing(
        &mut self,
        out: &mut Vec<TriviaPiece>,
        allow_nl: bool,
    ) -> Result<(), EditError> {
        self.collect_hws(out)?;
        if allow_nl {
            let _ = self.scan_comment_piece(out)?;
            let _ = self.scan_eol_piece(out)?;
        }
        Ok(())
    }

    #[inline]
    fn push_tok(
        &mut self,
        tk: TK,
        tf: u8,
        s: usize,
        len: usize,
        l: &[TriviaPiece],
        t: &[TriviaPiece],
    ) -> Result<(), EditError> {
        self.builder
            .push_token(tk, tf, SpanRef::source(s, len)?, l, t)?;
        Ok(())
    }

    fn parse_table_header(&mut self, leading: &[TriviaPiece]) -> Result<(), EditError> {
        self.bump_node()?;
        let start = self.pos;
        let is_array = self.src().get(start + 1) == Some(&b'[');
        let open_len = 1 + usize::from(is_array);
        let sec_kind = if is_array {
            SK_ARRAY_TABLE_SECTION
        } else {
            SK_TABLE_SECTION
        };
        self.builder.start_node(sec_kind, 0, 0)?;
        self.builder.start_node(SK_HEADER, 0, 0)?;
        self.pos += open_len;
        let mut after_open = Vec::new();
        self.collect_hws(&mut after_open)?;
        self.push_tok(TK::PUNCT, 0, start, open_len, leading, &after_open)?;
        self.parse_key_path(&[])?;
        let close_start = self.pos;
        let want: &[u8] = if is_array { b"]]" } else { b"]" };
        if self.src().get(close_start..close_start + open_len) != Some(want) {
            return Err(EditError::SyntaxError);
        }
        self.pos += open_len;
        let mut trail = Vec::new();
        self.collect_statement_trailing(&mut trail)?;
        self.push_tok(TK::PUNCT, 0, close_start, open_len, &[], &trail)?;
        self.builder.finish_node()?;
        Ok(())
    }

    fn parse_key_value_statement(&mut self, leading: &[TriviaPiece]) -> Result<(), EditError> {
        self.bump_node()?;
        self.builder.start_node(SK::ENTRY, 0, 0)?;
        self.parse_key_path(leading)?;
        self.parse_equals()?;
        self.parse_value(&[], true, false)?;
        self.builder.finish_node()?;
        Ok(())
    }

    fn parse_equals(&mut self) -> Result<(), EditError> {
        let eq_pos = self.pos;
        if self.src().get(eq_pos) != Some(&b'=') {
            return Err(EditError::SyntaxError);
        }
        self.pos += 1;
        let mut after_eq = Vec::new();
        self.collect_hws(&mut after_eq)?;
        self.push_tok(TK::PUNCT, 0, eq_pos, 1, &[], &after_eq)
    }

    fn parse_key_path(&mut self, leading: &[TriviaPiece]) -> Result<(), EditError> {
        self.builder.start_node(SK_KEY_PATH, 0, 0)?;
        let mut seg_lead = leading;
        loop {
            let (kind, flags, start, end) = self.scan_simple_key()?;
            let mut after_seg = Vec::new();
            self.collect_hws(&mut after_seg)?;
            self.push_tok(kind, flags, start, end - start, seg_lead, &after_seg)?;
            seg_lead = &[];
            if self.src().get(self.pos) == Some(&b'.') {
                let dot_pos = self.pos;
                self.pos += 1;
                let mut after_dot = Vec::new();
                self.collect_hws(&mut after_dot)?;
                self.push_tok(TK::PUNCT, 0, dot_pos, 1, &[], &after_dot)?;
            } else {
                break;
            }
        }
        self.builder.finish_node()?;
        Ok(())
    }

    fn scan_simple_key(&mut self) -> Result<(TK, u8, usize, usize), EditError> {
        let start = self.pos;
        let b = *self.src().get(start).ok_or(EditError::SyntaxError)?;
        if is_bare_key_byte(b) {
            while self.pos < self.src().len() && is_bare_key_byte(self.src()[self.pos]) {
                self.pos += 1;
            }
            return Ok((TK::IDENT, 0, start, self.pos));
        }
        if matches!(b, b'"' | b'\'') {
            let lit = b == b'\'';
            let triple = if lit { b"'''" } else { b"\"\"\"" };
            if self.src().get(start..start + 3) == Some(triple.as_slice()) {
                return Err(EditError::SyntaxError);
            }
            let (end, _) = scan_single_line_string(self.src(), start, lit, self.spec)?;
            self.pos = end;
            let tf = if lit {
                TF::SINGLE_QUOTED
            } else {
                TF::DOUBLE_QUOTED
            };
            return Ok((TK::STRING, tf, start, end));
        }
        Err(EditError::SyntaxError)
    }

    fn parse_value(
        &mut self,
        initial_lead: &[TriviaPiece],
        stmt_end: bool,
        inline_nl: bool,
    ) -> Result<(), EditError> {
        let mut stack: Vec<InlineFrame> = Vec::new();
        let mut cur_lead = initial_lead.to_vec();
        loop {
            let b = *self.src().get(self.pos).ok_or(EditError::SyntaxError)?;
            if b == b'[' || b == b'{' {
                if stack.len() + 1 > self.limits.max_depth {
                    return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
                }
                self.bump_node()?;
                let kind = if b == b'[' {
                    InlineKind::Array
                } else {
                    InlineKind::Table
                };
                let sk = if kind == InlineKind::Array {
                    SK::ARRAY
                } else {
                    SK::OBJECT
                };
                let allow_nl = kind == InlineKind::Array || self.spec.is_v11();
                self.builder.start_node(sk, NF::FLOW, 0)?;
                let open_pos = self.pos;
                self.pos += 1;
                let mut open_tr = Vec::new();
                self.collect_inline_trailing(&mut open_tr, allow_nl)?;
                self.builder.push_token(
                    TK::PUNCT,
                    0,
                    SpanRef::source(open_pos, 1)?,
                    &cur_lead,
                    &open_tr,
                )?;
                cur_lead.clear();
                stack.push(InlineFrame {
                    kind,
                    expect_comma_or_close: false,
                });
            } else {
                let is_top = stack.is_empty();
                let mut trail = Vec::new();
                let (tk, flags, start, end) = self.scan_scalar()?;
                self.collect_value_trailing(&mut trail, &stack, is_top, stmt_end, inline_nl)?;
                self.builder.start_node(SK::SCALAR, 0, 0)?;
                self.builder.push_token(
                    tk,
                    flags,
                    SpanRef::source(start, end - start)?,
                    &cur_lead,
                    &trail,
                )?;
                self.builder.finish_node()?;
                cur_lead.clear();
                if is_top {
                    return Ok(());
                }
                if let Some(f) = stack.last_mut() {
                    f.expect_comma_or_close = true;
                }
            }
            loop {
                let Some(&top) = stack.last() else {
                    return Ok(());
                };
                let allow_nl = top.kind == InlineKind::Array || self.spec.is_v11();
                let close_ch = if top.kind == InlineKind::Array {
                    b']'
                } else {
                    b'}'
                };
                if top.expect_comma_or_close {
                    let mut pre = Vec::new();
                    self.collect_leading_trivia(&mut pre, allow_nl)?;
                    let c = *self.src().get(self.pos).ok_or(EditError::SyntaxError)?;
                    if c == b',' {
                        let cp = self.pos;
                        self.pos += 1;
                        let mut after_c = Vec::new();
                        self.collect_inline_trailing(&mut after_c, allow_nl)?;
                        self.builder.push_token(
                            TK::PUNCT,
                            0,
                            SpanRef::source(cp, 1)?,
                            &pre,
                            &after_c,
                        )?;
                        self.builder.finish_node()?;
                        cur_lead.clear();
                        self.collect_leading_trivia(&mut cur_lead, allow_nl)?;
                        let next_c = *self.src().get(self.pos).ok_or(EditError::SyntaxError)?;
                        if next_c == close_ch {
                            if top.kind == InlineKind::Table && !self.spec.is_v11() {
                                return Err(EditError::SyntaxError);
                            }
                            self.close_inline(&mut stack, &cur_lead, stmt_end, inline_nl)?;
                            cur_lead.clear();
                            continue;
                        }
                        if next_c == b',' {
                            return Err(EditError::SyntaxError);
                        }
                        self.open_inline_member(top.kind, &mut cur_lead)?;
                        break;
                    } else if c == close_ch {
                        self.builder.finish_node()?;
                        self.close_inline(&mut stack, &pre, stmt_end, inline_nl)?;
                        cur_lead.clear();
                        continue;
                    } else {
                        return Err(EditError::SyntaxError);
                    }
                } else {
                    cur_lead.clear();
                    self.collect_leading_trivia(&mut cur_lead, allow_nl)?;
                    let c = *self.src().get(self.pos).ok_or(EditError::SyntaxError)?;
                    if c == close_ch {
                        self.close_inline(&mut stack, &cur_lead, stmt_end, inline_nl)?;
                        cur_lead.clear();
                        continue;
                    }
                    if c == b',' {
                        return Err(EditError::SyntaxError);
                    }
                    self.open_inline_member(top.kind, &mut cur_lead)?;
                    break;
                }
            }
        }
    }

    fn collect_value_trailing(
        &mut self,
        trail: &mut Vec<TriviaPiece>,
        stack: &[InlineFrame],
        is_top: bool,
        stmt_end: bool,
        inline_nl: bool,
    ) -> Result<(), EditError> {
        if is_top {
            if stmt_end {
                self.collect_statement_trailing(trail)
            } else {
                self.collect_inline_trailing(trail, inline_nl)
            }
        } else {
            let allow_nl = stack[stack.len() - 1].kind == InlineKind::Array || self.spec.is_v11();
            self.collect_hws(trail)?;
            if !matches!(self.src().get(self.pos), Some(b',' | b']' | b'}')) {
                self.collect_inline_trailing(trail, allow_nl)?;
            }
            Ok(())
        }
    }

    fn open_inline_member(
        &mut self,
        kind: InlineKind,
        lead: &mut Vec<TriviaPiece>,
    ) -> Result<(), EditError> {
        self.bump_node()?;
        match kind {
            InlineKind::Array => {
                self.builder.start_node(SK::ITEM, NF::FLOW, 0)?;
            }
            InlineKind::Table => {
                self.builder.start_node(SK::ENTRY, NF::FLOW, 0)?;
                self.parse_key_path(lead)?;
                lead.clear();
                self.parse_equals()?;
            }
        }
        Ok(())
    }

    fn close_inline(
        &mut self,
        stack: &mut Vec<InlineFrame>,
        close_lead: &[TriviaPiece],
        stmt_end: bool,
        inline_nl: bool,
    ) -> Result<(), EditError> {
        let close_pos = self.pos;
        self.pos += 1;
        stack.pop();
        let mut trail = Vec::new();
        self.collect_value_trailing(&mut trail, stack, stack.is_empty(), stmt_end, inline_nl)?;
        self.builder.push_token(
            TK::PUNCT,
            0,
            SpanRef::source(close_pos, 1)?,
            close_lead,
            &trail,
        )?;
        self.builder.finish_node()?;
        if let Some(parent) = stack.last_mut() {
            parent.expect_comma_or_close = true;
        }
        Ok(())
    }

    fn scan_scalar(&mut self) -> Result<(TK, u8, usize, usize), EditError> {
        let start = self.pos;
        let b = *self.src().get(start).ok_or(EditError::SyntaxError)?;
        match b {
            b'"' | b'\'' => {
                let lit = b == b'\'';
                let triple = if lit { b"'''" } else { b"\"\"\"" };
                let multi = self.src().get(start..start + 3) == Some(triple.as_slice());
                let (end, _) = if multi {
                    scan_multiline_string(self.src(), start, lit, self.spec)?
                } else {
                    scan_single_line_string(self.src(), start, lit, self.spec)?
                };
                self.pos = end;
                self.check_terminator(end)?;
                let tf = (if lit {
                    TF::SINGLE_QUOTED
                } else {
                    TF::DOUBLE_QUOTED
                }) | if multi { TF_MULTILINE } else { 0 };
                Ok((TK::STRING, tf, start, end))
            }
            b't' | b'f' => {
                let word: &[u8] = if b == b't' { b"true" } else { b"false" };
                if self.src().get(start..start + word.len()) != Some(word) {
                    return Err(EditError::SyntaxError);
                }
                self.pos = start + word.len();
                self.check_terminator(self.pos)?;
                Ok((TK::BOOL, 0, start, self.pos))
            }
            b'0'..=b'9' if looks_like_datetime(self.src(), start) => {
                let (end, _) = scan_toml_datetime(self.src(), start, self.spec)?;
                self.pos = end;
                Ok((TK_DATETIME, TF_TEMPORAL, start, end))
            }
            b'0'..=b'9' | b'+' | b'-' | b'i' | b'n' => {
                let mut end = start;
                while end < self.src().len() && !is_value_terminator(self.src()[end]) {
                    end += 1;
                }
                let _ = parse_toml_number(&self.src()[start..end])?;
                self.pos = end;
                Ok((TK::NUMBER, 0, start, end))
            }
            _ => Err(EditError::SyntaxError),
        }
    }

    #[inline]
    fn check_terminator(&self, end: usize) -> Result<(), EditError> {
        if end < self.src().len() && !is_value_terminator(self.src()[end]) {
            return Err(EditError::SyntaxError);
        }
        Ok(())
    }
}
