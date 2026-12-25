//! Lossless HCL2 Concrete Syntax Tree (CST) parser covering structural bodies/blocks/attributes,
//! objects/tuples, heredocs (`<<`/`<<-`), templates (`${...}`/`%{...}`), and general HCL2
//! expressions (`no_std + alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::collections::BTreeSet;
use alloc::string::String;
use alloc::vec::Vec;

use crate::model::cst::layout::EditError;
use crate::model::cst::source::{SourceBuf, SpanRef};
use crate::model::cst::tree::{
    CstBuilder, CstTree, TriviaKind as TrK, TriviaPiece, node_flags as NF, token_flags as TF,
};
use crate::model::cst::{CstLimitError, FormatId, SyntaxKind as SK, TokenKind as TK};

use super::scalar::{is_ident_start_ascii, parse_hcl_hex, scan_ident_end};
use super::{HclLimits, SK_ATTR, SK_BLOCK, SK_EXPR, SK_HEREDOC, TF_HEREDOC_INDENTED, TF_TEMPLATE};

/// Parses an HCL2 document into a lossless [`CstTree`] with default [`HclLimits`].
pub fn parse_hcl_cst(src: SourceBuf) -> Result<CstTree, EditError> {
    parse_hcl_cst_with_limits(src, HclLimits::default())
}

/// Validates raw UTF-8 bytes as HCL2.
pub fn validate(src: &[u8]) -> Result<(), EditError> {
    let _ = parse_hcl_cst(SourceBuf::from_utf8(src.to_vec())?)?;
    Ok(())
}

/// Parses an HCL2 document into a lossless [`CstTree`] enforcing `limits`.
pub fn parse_hcl_cst_with_limits(src: SourceBuf, limits: HclLimits) -> Result<CstTree, EditError> {
    if core::str::from_utf8(src.as_bytes()).is_err() {
        return Err(EditError::SyntaxError);
    }
    let mut p = HclParser {
        builder: CstBuilder::new(FormatId::Hcl, src),
        pos: 0,
        limits,
        node_count: 0,
    };
    p.parse_root()?;
    Ok(p.builder.finish()?)
}

struct HclParser {
    builder: CstBuilder,
    pos: usize,
    limits: HclLimits,
    node_count: usize,
}

impl HclParser {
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

    #[inline]
    fn check_depth(&self, depth: usize) -> Result<(), EditError> {
        if depth > self.limits.max_depth {
            return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
        }
        Ok(())
    }

    fn parse_root(&mut self) -> Result<(), EditError> {
        self.builder.start_node(SK::ROOT, 0, 0)?;
        let eof_lead = self.parse_body(false, 0)?;
        if self.pos < self.src().len() {
            return Err(EditError::SyntaxError);
        }
        let eof = SpanRef::source(self.pos, 0)?;
        self.builder.push_token(TK::EOF, 0, eof, &eof_lead, &[])?;
        self.builder.finish_node()?;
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

    fn parse_body(&mut self, in_block: bool, depth: usize) -> Result<Vec<TriviaPiece>, EditError> {
        self.check_depth(depth)?;
        let mut seen_attrs: BTreeSet<String> = BTreeSet::new();
        let mut lead = Vec::new();
        loop {
            lead.clear();
            let _ = self.collect_ws_and_comments_nl(&mut lead)?;
            if self.pos >= self.src().len() {
                return if in_block {
                    Err(EditError::SyntaxError)
                } else {
                    Ok(lead)
                };
            }
            if in_block && self.src()[self.pos] == b'}' {
                return Ok(lead);
            }
            let start = self.pos;
            let ident_end = scan_ident_end(self.src(), start)?.ok_or(EditError::SyntaxError)?;
            let name_owned = String::from(
                core::str::from_utf8(&self.src()[start..ident_end])
                    .map_err(|_| EditError::SyntaxError)?,
            );
            self.pos = ident_end;
            let mut after_ident = Vec::new();
            self.collect_hws_and_block_comments(&mut after_ident)?;
            if self.src().get(self.pos) == Some(&b'=')
                && !matches!(self.src().get(self.pos + 1), Some(b'=' | b'>'))
            {
                if !seen_attrs.insert(name_owned) {
                    return Err(EditError::SyntaxError);
                }
                self.bump_node()?;
                self.builder.start_node(SK_ATTR, 0, 0)?;
                self.push_tok(TK::IDENT, 0, start, ident_end - start, &lead, &after_ident)?;
                let eq_pos = self.pos;
                self.pos += 1;
                let mut after_eq = Vec::new();
                self.collect_hws_and_block_comments(&mut after_eq)?;
                self.push_tok(TK::PUNCT, 0, eq_pos, 1, &[], &after_eq)?;
                self.parse_expr_node(&[], true, in_block, depth + 1)?;
                self.builder.finish_node()?;
            } else {
                self.bump_node()?;
                self.builder.start_node(SK_BLOCK, 0, 0)?;
                self.push_tok(TK::IDENT, 0, start, ident_end - start, &lead, &after_ident)?;
                while self.pos < self.src().len() && self.src()[self.pos] != b'{' {
                    let lstart = self.pos;
                    let (tk, tf, lend) = if self.src()[lstart] == b'"' {
                        let (end, has_tpl) = self.scan_quoted_string(depth + 1)?;
                        (
                            TK::STRING,
                            TF::DOUBLE_QUOTED | if has_tpl { TF_TEMPLATE } else { 0 },
                            end,
                        )
                    } else if let Some(end) = scan_ident_end(self.src(), lstart)? {
                        self.pos = end;
                        (TK::IDENT, 0, end)
                    } else {
                        return Err(EditError::SyntaxError);
                    };
                    let mut after_lbl = Vec::new();
                    self.collect_hws_and_block_comments(&mut after_lbl)?;
                    self.push_tok(tk, tf, lstart, lend - lstart, &[], &after_lbl)?;
                }
                if self.src().get(self.pos) != Some(&b'{') {
                    return Err(EditError::SyntaxError);
                }
                let open_pos = self.pos;
                self.pos += 1;
                let mut open_tr = Vec::new();
                let _ = self.collect_statement_line_tail(&mut open_tr, true)?;
                self.push_tok(TK::PUNCT, 0, open_pos, 1, &[], &open_tr)?;
                let close_lead = self.parse_body(true, depth + 1)?;
                if self.src().get(self.pos) != Some(&b'}') {
                    return Err(EditError::SyntaxError);
                }
                let close_pos = self.pos;
                self.pos += 1;
                let mut close_tr = Vec::new();
                let _ = self.collect_statement_line_tail(&mut close_tr, !in_block)?;
                self.push_tok(TK::PUNCT, 0, close_pos, 1, &close_lead, &close_tr)?;
                self.builder.finish_node()?;
            }
        }
    }

    fn parse_expr_node(
        &mut self,
        lead: &[TriviaPiece],
        stmt_end: bool,
        allow_brace: bool,
        depth: usize,
    ) -> Result<(), EditError> {
        self.check_depth(depth)?;
        let start = self.pos;
        let b = *self.src().get(start).ok_or(EditError::SyntaxError)?;
        if b == b'['
            && !looks_like_for_expr(self.src(), start + 1, b'[')
            && let Some(end_pos) = self.peek_balanced_delim(start, b'[', b']')?
            && !has_expr_continuation(self.src(), end_pos, stmt_end)
        {
            return self.parse_tuple(lead, stmt_end, allow_brace, depth);
        }
        if b == b'{'
            && !looks_like_for_expr(self.src(), start + 1, b'{')
            && let Some(end_pos) = self.peek_balanced_delim(start, b'{', b'}')?
            && !has_expr_continuation(self.src(), end_pos, stmt_end)
        {
            return self.parse_object(lead, stmt_end, allow_brace, depth);
        }
        let (sk, tk, flags, end) = self.scan_leaf_or_expr(start, b, stmt_end, depth)?;
        let mut trail = Vec::new();
        self.finish_value_trailing(&mut trail, stmt_end, allow_brace)?;
        self.builder.start_node(sk, 0, 0)?;
        self.push_tok(tk, flags, start, end - start, lead, &trail)?;
        self.builder.finish_node()?;
        Ok(())
    }

    fn scan_leaf_or_expr(
        &mut self,
        start: usize,
        b: u8,
        stmt_end: bool,
        depth: usize,
    ) -> Result<(SK, TK, u8, usize), EditError> {
        if b == b'<' && self.src().get(start + 1) == Some(&b'<') {
            let saved = self.pos;
            let (end, ind, tpl) = self.scan_heredoc(depth)?;
            if !has_expr_continuation(self.src(), end, stmt_end) {
                return Ok((
                    SK_HEREDOC,
                    TK::SCALAR,
                    (if ind { TF_HEREDOC_INDENTED } else { 0 }) | if tpl { TF_TEMPLATE } else { 0 },
                    end,
                ));
            }
            self.pos = saved;
        } else if b == b'"' {
            let saved = self.pos;
            let (end, tpl) = self.scan_quoted_string(depth)?;
            if !has_expr_continuation(self.src(), end, stmt_end) {
                return Ok((
                    SK::SCALAR,
                    TK::STRING,
                    TF::DOUBLE_QUOTED | if tpl { TF_TEMPLATE } else { 0 },
                    end,
                ));
            }
            self.pos = saved;
        } else if let Some(end) = scan_ident_end(self.src(), start)? {
            let kw = match &self.src()[start..end] {
                b"true" | b"false" => Some(TK::BOOL),
                b"null" => Some(TK::NULL),
                _ => None,
            };
            if let Some(tk) = kw
                && !has_expr_continuation(self.src(), end, stmt_end)
            {
                self.pos = end;
                return Ok((SK::SCALAR, tk, 0, end));
            }
        } else if (b.is_ascii_digit()
            || (b == b'-' && self.src().get(start + 1).is_some_and(u8::is_ascii_digit)))
            && let Some(end) = self.try_scan_number(start)?
            && !has_expr_continuation(self.src(), end, stmt_end)
        {
            self.pos = end;
            return Ok((SK::SCALAR, TK::NUMBER, 0, end));
        }
        Ok((
            SK_EXPR,
            TK::SCALAR,
            0,
            self.scan_general_expr(stmt_end, depth)?,
        ))
    }

    fn parse_tuple(
        &mut self,
        lead: &[TriviaPiece],
        stmt_end: bool,
        allow_brace: bool,
        depth: usize,
    ) -> Result<(), EditError> {
        self.bump_node()?;
        self.builder.start_node(SK::ARRAY, NF::FLOW, 0)?;
        let open_pos = self.pos;
        self.pos += 1;
        let mut open_tr = Vec::new();
        self.collect_inline_tail(&mut open_tr)?;
        self.push_tok(TK::PUNCT, 0, open_pos, 1, lead, &open_tr)?;
        let mut item_lead = Vec::new();
        loop {
            item_lead.clear();
            let _ = self.collect_ws_and_comments_nl(&mut item_lead)?;
            match *self.src().get(self.pos).ok_or(EditError::SyntaxError)? {
                b']' => break,
                b',' => return Err(EditError::SyntaxError),
                _ => {}
            }
            self.bump_node()?;
            self.builder.start_node(SK::ITEM, NF::FLOW, 0)?;
            self.parse_expr_node(&item_lead, false, false, depth + 1)?;
            let mut pre = Vec::new();
            let _ = self.collect_ws_and_comments_nl(&mut pre)?;
            match self.src().get(self.pos) {
                Some(b',') => {
                    let cp = self.pos;
                    self.pos += 1;
                    let mut after_c = Vec::new();
                    self.collect_inline_tail(&mut after_c)?;
                    self.push_tok(TK::PUNCT, 0, cp, 1, &pre, &after_c)?;
                    self.builder.finish_node()?;
                }
                Some(b']') => {
                    self.builder.finish_node()?;
                    item_lead = pre;
                    break;
                }
                _ => return Err(EditError::SyntaxError),
            }
        }
        let close_pos = self.pos;
        self.pos += 1;
        let mut close_tr = Vec::new();
        self.finish_value_trailing(&mut close_tr, stmt_end, allow_brace)?;
        self.push_tok(TK::PUNCT, 0, close_pos, 1, &item_lead, &close_tr)?;
        self.builder.finish_node()?;
        Ok(())
    }

    fn parse_object(
        &mut self,
        lead: &[TriviaPiece],
        stmt_end: bool,
        allow_brace: bool,
        depth: usize,
    ) -> Result<(), EditError> {
        self.bump_node()?;
        self.builder.start_node(SK::OBJECT, NF::FLOW, 0)?;
        let open_pos = self.pos;
        self.pos += 1;
        let mut open_tr = Vec::new();
        self.collect_inline_tail(&mut open_tr)?;
        self.builder
            .push_token(TK::PUNCT, 0, SpanRef::source(open_pos, 1)?, lead, &open_tr)?;
        let mut mem_lead = Vec::new();
        loop {
            mem_lead.clear();
            let _ = self.collect_ws_and_comments_nl(&mut mem_lead)?;
            let c = *self.src().get(self.pos).ok_or(EditError::SyntaxError)?;
            if c == b'}' {
                break;
            }
            if c == b',' {
                return Err(EditError::SyntaxError);
            }
            self.bump_node()?;
            self.builder.start_node(SK::MEMBER, NF::FLOW, 0)?;
            let kstart = self.pos;
            let (ktk, ktf, kend) = if c == b'"' {
                let (end, has_tpl) = self.scan_quoted_string(depth + 1)?;
                (
                    TK::STRING,
                    TF::DOUBLE_QUOTED | if has_tpl { TF_TEMPLATE } else { 0 },
                    end,
                )
            } else if c != b'('
                && let Some(end) = scan_ident_end(self.src(), kstart)?
            {
                self.pos = end;
                (TK::IDENT, 0, end)
            } else if c.is_ascii_digit() {
                let end = self
                    .try_scan_number(kstart)?
                    .ok_or(EditError::SyntaxError)?;
                self.pos = end;
                (TK::NUMBER, 0, end)
            } else {
                (TK::SCALAR, 0, self.scan_general_expr(false, depth + 1)?)
            };
            let mut after_k = Vec::new();
            let _ = self.collect_ws_and_comments_nl(&mut after_k)?;
            self.builder.push_token(
                ktk,
                ktf,
                SpanRef::source(kstart, kend - kstart)?,
                &mem_lead,
                &after_k,
            )?;
            let sep_pos = self.pos;
            let sep = *self.src().get(sep_pos).ok_or(EditError::SyntaxError)?;
            if !matches!(sep, b'=' | b':')
                || (sep == b'=' && matches!(self.src().get(sep_pos + 1), Some(b'=' | b'>')))
            {
                return Err(EditError::SyntaxError);
            }
            self.pos += 1;
            let mut after_sep = Vec::new();
            let _ = self.collect_ws_and_comments_nl(&mut after_sep)?;
            self.builder
                .push_token(TK::PUNCT, 0, SpanRef::source(sep_pos, 1)?, &[], &after_sep)?;
            let val_start = self.pos;
            self.parse_expr_node(&[], false, true, depth + 1)?;
            let after_val = self.pos;
            let mut post = Vec::new();
            let post_nl = self.collect_ws_and_comments_nl(&mut post)?;
            let val_tr_nl = self.src()[val_start..after_val].ends_with(b"\n");
            match self.src().get(self.pos) {
                Some(b',') => {
                    let cp = self.pos;
                    self.pos += 1;
                    let mut after_c = Vec::new();
                    self.collect_inline_tail(&mut after_c)?;
                    self.builder.push_token(
                        TK::PUNCT,
                        0,
                        SpanRef::source(cp, 1)?,
                        &post,
                        &after_c,
                    )?;
                    self.builder.finish_node()?;
                }
                Some(b'}') => {
                    self.builder.finish_node()?;
                    mem_lead = post;
                    break;
                }
                _ if post_nl || val_tr_nl => {
                    self.builder.finish_node()?;
                    if let Some(first_p) = post.first() {
                        self.pos = first_p.offset() as usize;
                    }
                }
                _ => return Err(EditError::SyntaxError),
            }
        }
        let close_pos = self.pos;
        self.pos += 1;
        let mut close_tr = Vec::new();
        self.finish_value_trailing(&mut close_tr, stmt_end, allow_brace)?;
        self.builder.push_token(
            TK::PUNCT,
            0,
            SpanRef::source(close_pos, 1)?,
            &mem_lead,
            &close_tr,
        )?;
        self.builder.finish_node()?;
        Ok(())
    }

    fn finish_value_trailing(
        &mut self,
        trail: &mut Vec<TriviaPiece>,
        stmt_end: bool,
        allow_brace: bool,
    ) -> Result<(), EditError> {
        if stmt_end {
            let had_nl = self.collect_statement_line_tail(trail, allow_brace)?;
            if !had_nl
                && self.pos < self.src().len()
                && !(allow_brace && self.src()[self.pos] == b'}')
            {
                return Err(EditError::SyntaxError);
            }
        } else {
            self.collect_hws_and_block_comments(trail)?;
            if !matches!(self.src().get(self.pos), Some(b',' | b']' | b'}')) {
                self.collect_inline_tail(trail)?;
            }
        }
        Ok(())
    }

    fn scan_hws(&mut self, out: &mut Vec<TriviaPiece>) -> Result<bool, EditError> {
        let len = self.src().len();
        let before = self.pos;
        while self.pos < len && matches!(self.src()[self.pos], b' ' | b'\t') {
            let (b, start) = (self.src()[self.pos], self.pos);
            while self.pos < len && self.src()[self.pos] == b {
                self.pos += 1;
            }
            TriviaPiece::push_split(
                out,
                if b == b'\t' { TrK::Tab } else { TrK::Space },
                false,
                start,
                self.pos - start,
            )?;
        }
        Ok(self.pos > before)
    }

    fn scan_line_comment_piece(&mut self, out: &mut Vec<TriviaPiece>) -> Result<bool, EditError> {
        let len = self.src().len();
        let lead = match (self.src().get(self.pos), self.src().get(self.pos + 1)) {
            (Some(b'#'), _) => 1,
            (Some(b'/'), Some(b'/')) => 2,
            _ => return Ok(false),
        };
        let start = self.pos;
        self.pos += lead;
        while self.pos < len
            && self.src()[self.pos] != b'\n'
            && !(self.src()[self.pos] == b'\r' && self.src().get(self.pos + 1) == Some(&b'\n'))
        {
            self.pos += 1;
        }
        TriviaPiece::push_split(out, TrK::LineComment, false, start, self.pos - start)?;
        Ok(true)
    }

    fn scan_eol_piece(&mut self, out: &mut Vec<TriviaPiece>) -> Result<bool, EditError> {
        if self.src().get(self.pos) == Some(&b'\n') {
            out.push(TriviaPiece::new(TrK::Newline, false, self.pos, 1)?);
            self.pos += 1;
            Ok(true)
        } else if self.src().get(self.pos..self.pos + 2) == Some(b"\r\n") {
            out.push(TriviaPiece::new(TrK::Newline, false, self.pos, 2)?);
            self.pos += 2;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn collect_hws_and_block_comments(
        &mut self,
        out: &mut Vec<TriviaPiece>,
    ) -> Result<(), EditError> {
        loop {
            let _ = self.scan_hws(out)?;
            if self.src().get(self.pos..self.pos + 2) == Some(b"/*") {
                let start = self.pos;
                let end = self.scan_block_comment()?;
                TriviaPiece::push_split(out, TrK::BlockComment, false, start, end - start)?;
            } else {
                return Ok(());
            }
        }
    }

    fn collect_inline_tail(&mut self, out: &mut Vec<TriviaPiece>) -> Result<(), EditError> {
        self.collect_hws_and_block_comments(out)?;
        let _ = self.scan_line_comment_piece(out)?;
        let _ = self.scan_eol_piece(out)?;
        Ok(())
    }

    fn collect_statement_line_tail(
        &mut self,
        out: &mut Vec<TriviaPiece>,
        allow_brace: bool,
    ) -> Result<bool, EditError> {
        self.collect_hws_and_block_comments(out)?;
        let mut saw_term = self.pos >= self.src().len();
        saw_term |= self.scan_line_comment_piece(out)?;
        saw_term |= self.scan_eol_piece(out)?;
        if !saw_term && allow_brace && self.src().get(self.pos) == Some(&b'}') {
            return Ok(true);
        }
        Ok(saw_term)
    }

    fn collect_ws_and_comments_nl(
        &mut self,
        out: &mut Vec<TriviaPiece>,
    ) -> Result<bool, EditError> {
        let mut saw_nl = false;
        loop {
            let before = self.pos;
            let _ = self.scan_hws(out)?;
            if self.scan_eol_piece(out)? || self.scan_line_comment_piece(out)? {
                saw_nl = true;
            } else if self.src().get(self.pos..self.pos + 2) == Some(b"/*") {
                let start = self.pos;
                let end = self.scan_block_comment()?;
                if self.src()[start..end].contains(&b'\n') {
                    saw_nl = true;
                }
                TriviaPiece::push_split(out, TrK::BlockComment, false, start, end - start)?;
            }
            if self.pos == before {
                return Ok(saw_nl);
            }
        }
    }

    fn scan_block_comment(&mut self) -> Result<usize, EditError> {
        let mut i = self.pos + 2;
        while i + 1 < self.src().len() {
            if self.src()[i] == b'*' && self.src()[i + 1] == b'/' {
                self.pos = i + 2;
                return Ok(self.pos);
            }
            i += 1;
        }
        Err(EditError::SyntaxError)
    }

    fn scan_quoted_string(&mut self, depth: usize) -> Result<(usize, bool), EditError> {
        self.check_depth(depth)?;
        if self.src().get(self.pos) != Some(&b'"') {
            return Err(EditError::SyntaxError);
        }
        let (mut i, mut has_tpl) = (self.pos + 1, false);
        while i < self.src().len() {
            match self.src()[i] {
                b'"' => {
                    self.pos = i + 1;
                    return Ok((self.pos, has_tpl));
                }
                b'\\' => match *self.src().get(i + 1).ok_or(EditError::SyntaxError)? {
                    b'n' | b'r' | b't' | b'"' | b'\\' => i += 2,
                    b'u' => {
                        let _ = parse_hcl_hex(self.src(), i + 2, 4)?;
                        i += 6;
                    }
                    b'U' => {
                        let _ = parse_hcl_hex(self.src(), i + 2, 8)?;
                        i += 10;
                    }
                    _ => return Err(EditError::SyntaxError),
                },
                b @ (b'$' | b'%') => {
                    if self.src().get(i + 1) == Some(&b) && self.src().get(i + 2) == Some(&b'{') {
                        i += 3;
                    } else if self.src().get(i + 1) == Some(&b'{') {
                        has_tpl = true;
                        self.pos = i + 2;
                        i = self.scan_template_braces(depth + 1)?;
                    } else {
                        i += 1;
                    }
                }
                b'\n' | b'\r' | 0x00..=0x08 | 0x0B | 0x0C | 0x0E..=0x1F => {
                    return Err(EditError::SyntaxError);
                }
                _ => i += 1,
            }
        }
        Err(EditError::SyntaxError)
    }

    fn skip_nested_atom(&mut self, depth: usize) -> Result<bool, EditError> {
        let b = self.src()[self.pos];
        if b == b'"' {
            let _ = self.scan_quoted_string(depth)?;
            return Ok(true);
        }
        if b == b'<' && self.src().get(self.pos + 1) == Some(&b'<') {
            let _ = self.scan_heredoc(depth)?;
            return Ok(true);
        }
        if b == b'#' || self.src().get(self.pos..self.pos + 2) == Some(b"//") {
            while self.pos < self.src().len() && self.src()[self.pos] != b'\n' {
                self.pos += 1;
            }
            return Ok(true);
        }
        if self.src().get(self.pos..self.pos + 2) == Some(b"/*") {
            let _ = self.scan_block_comment()?;
            return Ok(true);
        }
        Ok(false)
    }

    fn scan_template_braces(&mut self, depth: usize) -> Result<usize, EditError> {
        self.check_depth(depth)?;
        let mut bdepth = 1usize;
        while self.pos < self.src().len() {
            match self.src()[self.pos] {
                b'{' => {
                    bdepth += 1;
                    self.check_depth(depth + bdepth)?;
                    self.pos += 1;
                }
                b'}' => {
                    bdepth -= 1;
                    self.pos += 1;
                    if bdepth == 0 {
                        return Ok(self.pos);
                    }
                }
                _ => {
                    if !self.skip_nested_atom(depth + 1)? {
                        self.pos += 1;
                    }
                }
            }
        }
        Err(EditError::SyntaxError)
    }

    fn step_eol_at(&self, i: usize) -> Option<usize> {
        if self.src().get(i) == Some(&b'\n') {
            Some(i + 1)
        } else if self.src().get(i..i + 2) == Some(b"\r\n") {
            Some(i + 2)
        } else {
            None
        }
    }

    fn scan_heredoc(&mut self, depth: usize) -> Result<(usize, bool, bool), EditError> {
        self.check_depth(depth)?;
        let indented = self.src().get(self.pos + 2) == Some(&b'-');
        let m_start = self.pos + 2 + usize::from(indented);
        let m_end = scan_ident_end(self.src(), m_start)?.ok_or(EditError::SyntaxError)?;
        let marker = self.src()[m_start..m_end].to_vec();
        let mut i = self.step_eol_at(m_end).ok_or(EditError::SyntaxError)?;
        let (body_start, len) = (i, self.src().len());
        let (mut close_lo, mut close_hi) = (None, 0usize);
        while i < len {
            let line_lo = i;
            while i < len && self.step_eol_at(i).is_none() {
                i += 1;
            }
            let (mut chk, mut trim_hi) = (line_lo, i);
            if indented {
                while chk < trim_hi && matches!(self.src()[chk], b' ' | b'\t') {
                    chk += 1;
                }
            }
            while trim_hi > chk && matches!(self.src()[trim_hi - 1], b' ' | b'\t') {
                trim_hi -= 1;
            }
            if &self.src()[chk..trim_hi] == marker.as_slice() {
                (close_lo, close_hi) = (Some(line_lo), i);
                break;
            }
            i = self.step_eol_at(i).ok_or(EditError::SyntaxError)?;
        }
        let body_end = close_lo.ok_or(EditError::SyntaxError)?;
        let (mut has_tpl, mut cur) = (false, body_start);
        while cur < body_end {
            let ch = self.src()[cur];
            if matches!(ch, b'$' | b'%')
                && cur + 2 < body_end
                && self.src()[cur + 1] == ch
                && self.src()[cur + 2] == b'{'
            {
                cur += 3;
            } else if matches!(ch, b'$' | b'%') && cur + 1 < body_end && self.src()[cur + 1] == b'{'
            {
                has_tpl = true;
                cur = scan_heredoc_tpl_close(self.src(), cur + 2, body_end)?;
            } else {
                cur += 1;
            }
        }
        self.pos = close_hi;
        Ok((close_hi, indented, has_tpl))
    }

    fn try_scan_number(&self, start: usize) -> Result<Option<usize>, EditError> {
        let src = self.src();
        let mut i = start + usize::from(src.get(start) == Some(&b'-'));
        if !src.get(i).is_some_and(u8::is_ascii_digit) {
            return Ok(None);
        }
        while i < src.len() && src[i].is_ascii_digit() {
            i += 1;
        }
        if src.get(i) == Some(&b'.') && src.get(i + 1).is_some_and(u8::is_ascii_digit) {
            i += 1;
            while i < src.len() && src[i].is_ascii_digit() {
                i += 1;
            }
        }
        if matches!(src.get(i), Some(b'e' | b'E')) {
            i += 1 + usize::from(matches!(src.get(i + 1), Some(b'+' | b'-')));
            if !src.get(i).is_some_and(u8::is_ascii_digit) {
                return Err(EditError::SyntaxError);
            }
            while i < src.len() && src[i].is_ascii_digit() {
                i += 1;
            }
        }
        if let Some(&ch) = src.get(i)
            && (ch >= 0x80 || is_ident_start_ascii(ch))
        {
            return Err(EditError::SyntaxError);
        }
        Ok(Some(i))
    }

    fn peek_balanced_delim(
        &mut self,
        start: usize,
        open: u8,
        close: u8,
    ) -> Result<Option<usize>, EditError> {
        let saved = self.pos;
        self.pos = start + 1;
        let mut depth = 1usize;
        let res = loop {
            if self.pos >= self.src().len() {
                break Err(EditError::SyntaxError);
            }
            let b = self.src()[self.pos];
            if b == open {
                depth += 1;
                if depth > self.limits.max_depth {
                    break Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
                }
                self.pos += 1;
            } else if b == close {
                depth -= 1;
                self.pos += 1;
                if depth == 0 {
                    break Ok(Some(self.pos));
                }
            } else {
                match self.skip_nested_atom(depth) {
                    Ok(true) => {}
                    Ok(false) => self.pos += 1,
                    Err(e) => break Err(e),
                }
            }
        };
        self.pos = saved;
        res
    }

    fn scan_general_expr(&mut self, stop_at_nl: bool, depth: usize) -> Result<usize, EditError> {
        self.check_depth(depth)?;
        let (start, len) = (self.pos, self.src().len());
        let (mut paren, mut brack, mut brace, mut last_end, mut expect_op) =
            (0usize, 0usize, 0usize, start, true);
        while self.pos < len {
            let nested = (paren | brack | brace) != 0;
            let b = self.src()[self.pos];
            if let Some(next_nl) = self.step_eol_at(self.pos) {
                if !nested && !expect_op {
                    let (next, _, ok) = skip_ign_raw(self.src(), self.pos);
                    if stop_at_nl || !ok || !starts_binary_or_ternary(self.src(), next) {
                        break;
                    }
                }
                self.pos = next_nl;
                continue;
            }
            if b == b'#' || self.src().get(self.pos..self.pos + 2) == Some(b"//") {
                if !nested && !expect_op {
                    break;
                }
                while self.pos < len && self.src()[self.pos] != b'\n' {
                    self.pos += 1;
                }
                continue;
            }
            match b {
                b' ' | b'\t' => self.pos += 1,
                b'/' if self.src().get(self.pos + 1) == Some(&b'*') => {
                    let _ = self.scan_block_comment()?;
                }
                b',' | b']' | b'}' | b')' if !nested => break,
                b'=' if !nested && !matches!(self.src().get(self.pos + 1), Some(b'=' | b'>')) => {
                    break;
                }
                b':' if !nested && !expect_op => {
                    if self.src()[start..self.pos].contains(&b'?') {
                        (self.pos, last_end, expect_op) = (self.pos + 1, self.pos + 1, true);
                    } else {
                        break;
                    }
                }
                b'(' | b'[' | b'{' => {
                    match b {
                        b'(' => paren += 1,
                        b'[' => brack += 1,
                        _ => brace += 1,
                    }
                    self.check_depth(depth + paren + brack + brace)?;
                    (self.pos, last_end, expect_op) = (self.pos + 1, self.pos + 1, true);
                }
                b')' | b']' | b'}' => {
                    match b {
                        b')' => paren = paren.checked_sub(1).ok_or(EditError::SyntaxError)?,
                        b']' => brack = brack.checked_sub(1).ok_or(EditError::SyntaxError)?,
                        _ => brace = brace.checked_sub(1).ok_or(EditError::SyntaxError)?,
                    }
                    (self.pos, last_end, expect_op) = (self.pos + 1, self.pos + 1, false);
                }
                b'"' => {
                    last_end = self
                        .scan_quoted_string(depth + paren + brack + brace + 1)?
                        .0;
                    expect_op = false;
                }
                b'<' if self.src().get(self.pos + 1) == Some(&b'<') => {
                    last_end = self.scan_heredoc(depth + paren + brack + brace + 1)?.0;
                    expect_op = false;
                }
                b'+' | b'-' | b'*' | b'/' | b'%' | b'!' | b'?' | b'&' | b'|' | b'<' | b'>'
                | b'=' | b':' => {
                    let step = match (b, self.src().get(self.pos + 1)) {
                        (b'=', Some(b'=' | b'>'))
                        | (b'!' | b'<' | b'>', Some(b'='))
                        | (b'&', Some(b'&'))
                        | (b'|', Some(b'|')) => 2,
                        _ => 1,
                    };
                    (self.pos, last_end, expect_op) = (self.pos + step, self.pos + step, true);
                }
                b'.' => {
                    let ell = self.src().get(self.pos..self.pos + 3) == Some(b"...");
                    let step = if ell { 3 } else { 1 };
                    (self.pos, last_end, expect_op) = (self.pos + step, self.pos + step, !ell);
                }
                _ => {
                    if let Some(end) = scan_ident_end(self.src(), self.pos)? {
                        (self.pos, last_end, expect_op) = (end, end, false);
                    } else if b.is_ascii_digit() {
                        let end = self
                            .try_scan_number(self.pos)?
                            .ok_or(EditError::SyntaxError)?;
                        (self.pos, last_end, expect_op) = (end, end, false);
                    } else if nested {
                        (self.pos, last_end) = (self.pos + 1, self.pos + 1);
                    } else {
                        return Err(EditError::SyntaxError);
                    }
                }
            }
        }
        if (paren | brack | brace) != 0 || last_end == start {
            return Err(EditError::SyntaxError);
        }
        self.pos = last_end;
        Ok(last_end)
    }
}

fn scan_heredoc_tpl_close(src: &[u8], mut cur: usize, body_end: usize) -> Result<usize, EditError> {
    let mut bd = 1usize;
    while cur < body_end && bd > 0 {
        match src[cur] {
            b'{' => {
                bd += 1;
                cur += 1;
            }
            b'}' => {
                bd -= 1;
                cur += 1;
            }
            b'"' => {
                cur += 1;
                while cur < body_end {
                    if src[cur] == b'\\' {
                        cur = (cur + 2).min(body_end);
                    } else if src[cur] == b'"' {
                        cur += 1;
                        break;
                    } else {
                        cur += 1;
                    }
                }
            }
            _ => cur += 1,
        }
    }
    (bd == 0).then_some(cur).ok_or(EditError::SyntaxError)
}

fn skip_ign_raw(src: &[u8], mut p: usize) -> (usize, bool, bool) {
    let mut crossed_nl = false;
    while p < src.len() {
        match src[p] {
            b' ' | b'\t' => p += 1,
            b'\n' => {
                crossed_nl = true;
                p += 1;
            }
            b'\r' if src.get(p + 1) == Some(&b'\n') => {
                crossed_nl = true;
                p += 2;
            }
            b'#' => {
                while p < src.len() && src[p] != b'\n' {
                    p += 1;
                }
            }
            b'/' if src.get(p + 1) == Some(&b'/') => {
                while p < src.len() && src[p] != b'\n' {
                    p += 1;
                }
            }
            b'/' if src.get(p + 1) == Some(&b'*') => {
                p += 2;
                let mut closed = false;
                while p + 1 < src.len() {
                    if src[p] == b'\n' {
                        crossed_nl = true;
                    }
                    if src[p] == b'*' && src[p + 1] == b'/' {
                        p += 2;
                        closed = true;
                        break;
                    }
                    p += 1;
                }
                if !closed {
                    return (src.len(), crossed_nl, false);
                }
            }
            _ => break,
        }
    }
    (p, crossed_nl, true)
}

fn starts_binary_or_ternary(src: &[u8], pos: usize) -> bool {
    match src.get(pos) {
        Some(b'?' | b'+' | b'-' | b'*' | b'/' | b'%' | b'<' | b'>') => true,
        Some(b'=' | b'!') => src.get(pos + 1) == Some(&b'='),
        Some(b'&') => src.get(pos + 1) == Some(&b'&'),
        Some(b'|') => src.get(pos + 1) == Some(&b'|'),
        _ => false,
    }
}

fn has_expr_continuation(src: &[u8], pos: usize, stop_at_nl: bool) -> bool {
    let (cur, crossed_nl, ok) = skip_ign_raw(src, pos);
    if !ok || cur >= src.len() || (stop_at_nl && crossed_nl) {
        return false;
    }
    starts_binary_or_ternary(src, cur)
        || src[cur] == b'['
        || (src[cur] == b'.' && src.get(cur..cur + 3) != Some(b"..."))
}

fn looks_like_for_expr(src: &[u8], after_open: usize, open_ch: u8) -> bool {
    let (p, _, ok) = skip_ign_raw(src, after_open);
    if !ok {
        return false;
    }
    let Ok(Some(end)) = scan_ident_end(src, p) else {
        return false;
    };
    if &src[p..end] != b"for" {
        return false;
    }
    if open_ch == b'[' {
        return true;
    }
    let (p, _, _) = skip_ign_raw(src, end);
    let Ok(Some(k1)) = scan_ident_end(src, p) else {
        return false;
    };
    let (mut p, _, _) = skip_ign_raw(src, k1);
    if src.get(p) == Some(&b',') {
        let (p2, _, _) = skip_ign_raw(src, p + 1);
        let Ok(Some(k2)) = scan_ident_end(src, p2) else {
            return false;
        };
        p = skip_ign_raw(src, k2).0;
    }
    matches!(scan_ident_end(src, p), Ok(Some(e)) if &src[p..e] == b"in")
}
