//! Lossless TOML 1.0/1.1 Concrete Syntax Tree (CST) parser (`no_std + alloc`,
//! `#![forbid(unsafe_code)]`) with explicit heap container stack and zero-alloc streaming trivia.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::model::cst::helpers::{push_hws_trivia, push_src_tok};
use crate::model::cst::layout::EditError;
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{
    CstBuilder, CstTree, TriviaKind as TrK, node_flags as NF, token_flags as TF,
};
use crate::model::cst::{CstLimitError, FormatId, SyntaxKind as SK, TokenKind as TK};

use super::scalar::{
    is_bare_key_byte, is_value_terminator, looks_like_datetime, parse_toml_number,
    scan_toml_datetime, scan_toml_string, validate_comment_bytes,
};
use super::tape::validate_with_options;
use super::{
    SK_ARRAY_TABLE_SECTION, SK_HEADER, SK_KEY_PATH, SK_KEY_SEG, SK_TABLE_SECTION, TF_MULTILINE,
    TF_TEMPORAL, TK_DATETIME, TomlLimits, TomlParseOptions, TomlSpec,
};

macro_rules! fwd { ($($i:item)*) => { $($i)* }; }
fwd! {
    /// Parses a TOML 1.1 document into a lossless [`CstTree`] with default [`TomlLimits`].
    pub fn parse_toml_cst(src: SourceBuf) -> Result<CstTree, EditError> { parse_toml_cst_with_limits(src, TomlSpec::V1_1, TomlLimits::default()) }
    /// Parses a TOML document under `spec` (`V1_0` or `V1_1`) into a lossless [`CstTree`].
    pub fn parse_toml_cst_with_spec(src: SourceBuf, spec: TomlSpec) -> Result<CstTree, EditError> { parse_toml_cst_with_limits(src, spec, TomlLimits::default()) }
    /// Validates raw UTF-8 bytes as strict TOML 1.1 without building a CST.
    pub fn validate(src: &[u8]) -> Result<(), EditError> { validate_with_spec(src, TomlSpec::V1_1) }
    /// Validates raw UTF-8 bytes as strict TOML under `spec` without building a CST.
    pub fn validate_with_spec(src: &[u8], spec: TomlSpec) -> Result<(), EditError> {
        validate_with_options(src, &TomlParseOptions { spec, limits: TomlLimits::default() })
    }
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
        b: CstBuilder::new(FormatId::Toml, src),
        pos: 0,
        spec,
        limits,
        section_open: false,
        node_count: 0,
    };
    p.parse_document()?;
    let tree = p.b.finish()?;
    validate_with_options(tree.source().as_bytes(), &TomlParseOptions { spec, limits })?;
    Ok(tree)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InlineKind {
    Array,
    Table,
}

#[derive(Clone, Copy)]
struct InlineFrame {
    kind: InlineKind,
    expect_comma: bool,
}

struct TomlParser {
    b: CstBuilder,
    pos: usize,
    spec: TomlSpec,
    limits: TomlLimits,
    section_open: bool,
    node_count: usize,
}

impl TomlParser {
    fwd! {
        #[inline] fn src(&self) -> &[u8] { self.b.source_bytes() }
        #[inline] fn bump_node(&mut self) -> Result<(), EditError> {
            self.node_count += 1;
            if self.limits.max_nodes > 0 && self.node_count > self.limits.max_nodes { return Err(EditError::Limit(CstLimitError::NodeLimitExceeded)); }
            Ok(())
        }
        #[inline] fn hws(&mut self) -> Result<(), EditError> { self.pos = push_hws_trivia(&mut self.b, self.pos)?; Ok(()) }
        #[inline] fn tok(&mut self, tk: TK, tf: u8, s: usize, e: usize, l0: u32, l1: u32) -> Result<u32, EditError> { let t1 = self.b.mark_trivia(); push_src_tok(&mut self.b, tk, tf, s, e, (l0, l1, t1))?; Ok(t1) }
        #[inline] fn punct(&mut self, s: usize, len: usize, l0: u32, l1: u32) -> Result<u32, EditError> { self.tok(TK::PUNCT, 0, s, s + len, l0, l1) }
        fn scan_comment(&mut self) -> Result<(), EditError> {
            if self.src().get(self.pos) != Some(&b'#') { return Ok(()); }
            let (s, len) = (self.pos, self.src().len());
            self.pos += 1;
            while self.pos < len && !matches!(self.src()[self.pos], b'\n' | b'\r') { self.pos += 1; }
            validate_comment_bytes(&self.src()[s + 1..self.pos])?;
            if self.src().get(self.pos) == Some(&b'\r') && self.src().get(self.pos + 1) != Some(&b'\n') { return Err(EditError::SyntaxError); }
            self.b.push_src_trivia(TrK::LineComment, s, self.pos - s)?; Ok(())
        }
        fn scan_eol(&mut self) -> Result<bool, EditError> {
            let step = match (self.src().get(self.pos), self.src().get(self.pos + 1)) {
                (Some(b'\n'), _) => 1, (Some(b'\r'), Some(b'\n')) => 2, (Some(b'\r'), _) => return Err(EditError::SyntaxError), _ => return Ok(false),
            };
            self.b.push_src_trivia(TrK::Newline, self.pos, step)?; self.pos += step; Ok(true)
        }
        fn collect_lead(&mut self, nl: bool) -> Result<(u32, u32), EditError> {
            let l0 = self.b.mark_trivia();
            loop {
                let before = self.pos;
                self.hws()?;
                if nl { self.scan_comment()?; let _ = self.scan_eol()?; }
                if self.pos == before { return Ok((l0, self.b.mark_trivia())); }
            }
        }
        fn collect_trail(&mut self, nl: bool, req_eol: bool) -> Result<(), EditError> {
            self.hws()?;
            if nl { self.scan_comment()?; if !self.scan_eol()? && req_eol && self.pos < self.src().len() { return Err(EditError::SyntaxError); } }
            Ok(())
        }
        fn collect_val_trail(&mut self, stack: &[InlineFrame]) -> Result<(), EditError> {
            let Some(top) = stack.last() else { return self.collect_trail(true, true) };
            self.hws()?;
            if !matches!(self.src().get(self.pos), Some(b',' | b']' | b'}')) { self.collect_trail(top.kind == InlineKind::Array || self.spec.is_v11(), false)?; }
            Ok(())
        }
        fn parse_equals(&mut self) -> Result<(), EditError> {
            let eq = self.pos;
            if self.src().get(eq) != Some(&b'=') { return Err(EditError::SyntaxError); }
            let l = self.b.mark_trivia(); self.pos += 1; self.hws()?; self.punct(eq, 1, l, l)?; Ok(())
        }
    }

    fn parse_document(&mut self) -> Result<(), EditError> {
        self.b
            .start_node(SK::ROOT, 0, u32::from(self.spec.is_v11()))?;
        loop {
            let (l0, l1) = self.collect_lead(true)?;
            if self.pos >= self.src().len() {
                if self.section_open {
                    self.b.finish_node()?;
                }
                self.tok(TK::EOF, 0, self.pos, self.pos, l0, l1)?;
                break;
            }
            if self.src()[self.pos] == b'[' {
                if self.section_open {
                    self.b.finish_node()?;
                }
                self.parse_table_header(l0, l1)?;
                self.section_open = true;
            } else {
                self.bump_node()?;
                self.b.start_node(SK::ENTRY, 0, 0)?;
                self.parse_key_path(l0, l1)?;
                self.parse_equals()?;
                let m = self.b.mark_trivia();
                self.parse_value(m, m)?;
                self.b.finish_node()?;
            }
        }
        self.b.finish_node()?;
        Ok(())
    }

    fn parse_table_header(&mut self, l0: u32, l1: u32) -> Result<(), EditError> {
        self.bump_node()?;
        let start = self.pos;
        let is_arr = self.src().get(start + 1) == Some(&b'[');
        let olen = 1 + usize::from(is_arr);
        let sk = if is_arr {
            SK_ARRAY_TABLE_SECTION
        } else {
            SK_TABLE_SECTION
        };
        self.b.start_node(sk, 0, 0)?;
        self.b.start_node(SK_HEADER, 0, 0)?;
        self.pos += olen;
        self.hws()?;
        let m = self.punct(start, olen, l0, l1)?;
        self.parse_key_path(m, m)?;
        let close = self.pos;
        let want: &[u8] = if is_arr { b"]]" } else { b"]" };
        if self.src().get(close..close + olen) != Some(want) {
            return Err(EditError::SyntaxError);
        }
        let m = self.b.mark_trivia();
        self.pos += olen;
        self.collect_trail(true, true)?;
        self.punct(close, olen, m, m)?;
        self.b.finish_node()?;
        Ok(())
    }

    fn parse_key_path(&mut self, mut l0: u32, mut l1: u32) -> Result<(), EditError> {
        self.b.start_node(SK_KEY_PATH, 0, 0)?;
        let mut seg_idx = 0u32;
        loop {
            let (tk, tf, s, e) = self.scan_simple_key()?;
            self.hws()?;
            self.b.start_node(SK_KEY_SEG, 0, seg_idx)?;
            let m = self.tok(tk, tf, s, e, l0, l1)?;
            self.b.finish_node()?;
            (l0, l1, seg_idx) = (m, m, seg_idx + 1);
            if self.src().get(self.pos) != Some(&b'.') {
                break;
            }
            let dp = self.pos;
            self.pos += 1;
            self.hws()?;
            let m = self.punct(dp, 1, l0, l1)?;
            (l0, l1) = (m, m);
        }
        self.b.finish_node()?;
        Ok(())
    }

    fn scan_simple_key(&mut self) -> Result<(TK, u8, usize, usize), EditError> {
        let s = self.pos;
        let b = *self.src().get(s).ok_or(EditError::SyntaxError)?;
        if is_bare_key_byte(b) {
            while self.pos < self.src().len() && is_bare_key_byte(self.src()[self.pos]) {
                self.pos += 1;
            }
            return Ok((TK::IDENT, 0, s, self.pos));
        }
        if matches!(b, b'"' | b'\'') {
            let lit = b == b'\'';
            let tri: &[u8] = if lit { b"'''" } else { b"\"\"\"" };
            if self.src().get(s..s + 3) == Some(tri) {
                return Err(EditError::SyntaxError);
            }
            self.pos = scan_toml_string(self.src(), s, lit, false, self.spec)?;
            let tf = if lit {
                TF::SINGLE_QUOTED
            } else {
                TF::DOUBLE_QUOTED
            };
            return Ok((TK::STRING, tf, s, self.pos));
        }
        Err(EditError::SyntaxError)
    }

    fn parse_value(&mut self, mut l0: u32, mut l1: u32) -> Result<(), EditError> {
        let mut stack: Vec<InlineFrame> = Vec::new();
        loop {
            let b = *self.src().get(self.pos).ok_or(EditError::SyntaxError)?;
            if matches!(b, b'[' | b'{') {
                if stack.len() + 1 > self.limits.max_depth {
                    return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
                }
                self.bump_node()?;
                let kind = if b == b'[' {
                    InlineKind::Array
                } else {
                    InlineKind::Table
                };
                let (sk, allow_nl) = if kind == InlineKind::Array {
                    (SK::ARRAY, true)
                } else {
                    (SK::OBJECT, self.spec.is_v11())
                };
                self.b.start_node(sk, NF::FLOW, 0)?;
                let op = self.pos;
                self.pos += 1;
                self.collect_trail(allow_nl, false)?;
                self.punct(op, 1, l0, l1)?;
                stack.push(InlineFrame {
                    kind,
                    expect_comma: false,
                });
            } else {
                let is_top = stack.is_empty();
                let (tk, tf, s, e) = self.scan_scalar()?;
                self.collect_val_trail(&stack)?;
                self.b.start_node(SK::SCALAR, 0, 0)?;
                self.tok(tk, tf, s, e, l0, l1)?;
                self.b.finish_node()?;
                if is_top {
                    return Ok(());
                }
                stack.last_mut().unwrap().expect_comma = true;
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
                (l0, l1) = self.collect_lead(allow_nl)?;
                let c = *self.src().get(self.pos).ok_or(EditError::SyntaxError)?;
                if top.expect_comma {
                    if c == b',' {
                        let cp = self.pos;
                        self.pos += 1;
                        self.collect_trail(allow_nl, false)?;
                        self.punct(cp, 1, l0, l1)?;
                        self.b.finish_node()?;
                        (l0, l1) = self.collect_lead(allow_nl)?;
                        let nc = *self.src().get(self.pos).ok_or(EditError::SyntaxError)?;
                        if nc == close_ch {
                            if top.kind == InlineKind::Table && !self.spec.is_v11() {
                                return Err(EditError::SyntaxError);
                            }
                            self.close_inline(&mut stack, l0, l1)?;
                            continue;
                        }
                        if nc == b',' {
                            return Err(EditError::SyntaxError);
                        }
                    } else if c == close_ch {
                        self.b.finish_node()?;
                        self.close_inline(&mut stack, l0, l1)?;
                        continue;
                    } else {
                        return Err(EditError::SyntaxError);
                    }
                } else if c == close_ch {
                    self.close_inline(&mut stack, l0, l1)?;
                    continue;
                } else if c == b',' {
                    return Err(EditError::SyntaxError);
                }
                self.bump_node()?;
                if top.kind == InlineKind::Array {
                    self.b.start_node(SK::ITEM, NF::FLOW, 0)?;
                } else {
                    self.b.start_node(SK::ENTRY, NF::FLOW, 0)?;
                    self.parse_key_path(l0, l1)?;
                    self.parse_equals()?;
                    let m = self.b.mark_trivia();
                    (l0, l1) = (m, m);
                }
                break;
            }
        }
    }

    fn close_inline(
        &mut self,
        stack: &mut Vec<InlineFrame>,
        l0: u32,
        l1: u32,
    ) -> Result<(), EditError> {
        let cp = self.pos;
        self.pos += 1;
        stack.pop();
        self.collect_val_trail(stack)?;
        self.punct(cp, 1, l0, l1)?;
        self.b.finish_node()?;
        if let Some(p) = stack.last_mut() {
            p.expect_comma = true;
        }
        Ok(())
    }

    fn scan_scalar(&mut self) -> Result<(TK, u8, usize, usize), EditError> {
        let s = self.pos;
        let b = *self.src().get(s).ok_or(EditError::SyntaxError)?;
        match b {
            b'"' | b'\'' => {
                let lit = b == b'\'';
                let tri: &[u8] = if lit { b"'''" } else { b"\"\"\"" };
                let multi = self.src().get(s..s + 3) == Some(tri);
                self.pos = scan_toml_string(self.src(), s, lit, multi, self.spec)?;
                if self.pos < self.src().len() && !is_value_terminator(self.src()[self.pos]) {
                    return Err(EditError::SyntaxError);
                }
                let tf = (if lit {
                    TF::SINGLE_QUOTED
                } else {
                    TF::DOUBLE_QUOTED
                }) | if multi { TF_MULTILINE } else { 0 };
                Ok((TK::STRING, tf, s, self.pos))
            }
            b't' | b'f' => {
                let w: &[u8] = if b == b't' { b"true" } else { b"false" };
                if self.src().get(s..s + w.len()) != Some(w) {
                    return Err(EditError::SyntaxError);
                }
                self.pos = s + w.len();
                if self.pos < self.src().len() && !is_value_terminator(self.src()[self.pos]) {
                    return Err(EditError::SyntaxError);
                }
                Ok((TK::BOOL, 0, s, self.pos))
            }
            b'0'..=b'9' if looks_like_datetime(self.src(), s) => {
                self.pos = scan_toml_datetime(self.src(), s, self.spec)?.0;
                Ok((TK_DATETIME, TF_TEMPORAL, s, self.pos))
            }
            b'0'..=b'9' | b'+' | b'-' | b'i' | b'n' => {
                let mut e = s;
                while e < self.src().len() && !is_value_terminator(self.src()[e]) {
                    e += 1;
                }
                let _ = parse_toml_number(&self.src()[s..e])?;
                self.pos = e;
                Ok((TK::NUMBER, 0, s, e))
            }
            _ => Err(EditError::SyntaxError),
        }
    }
}
