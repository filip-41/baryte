//! Lossless HCL2 Concrete Syntax Tree (CST) parser covering structural bodies/blocks/attributes,
//! objects/tuples, heredocs (`<<`/`<<-`), templates (`${...}`/`%{...}`), and general HCL2
//! expressions with an explicit heap container stack (`no_std + alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::model::cst::layout::EditError;
use crate::model::cst::source::{SourceBuf, SpanRef};
use crate::model::cst::tree::{
    CstBuilder, CstTree, TriviaKind as TrK, TriviaPiece, node_flags as NF, token_flags as TF,
};
use crate::model::cst::{CstLimitError, FormatId, SyntaxKind as SK, TokenKind as TK};

use super::scalar::{
    decode_hcl_string, is_ident_start_ascii, scan_hcl_heredoc, scan_hcl_quoted, scan_ident_end,
    step_eol_at,
};
use super::{
    HclLimits, SK_ATTR, SK_BLOCK, SK_BLOCK_SEG, SK_EXPR, SK_HEREDOC, TF_HEREDOC_INDENTED,
    TF_TEMPLATE,
};

macro_rules! fwd { ($($i:item)*) => { $($i)* }; }
fwd! {
    /// Parses an HCL2 document into a lossless [`CstTree`] with default [`HclLimits`].
    pub fn parse_hcl_cst(src: SourceBuf) -> Result<CstTree, EditError> { parse_hcl_cst_with_limits(src, HclLimits::default()) }
    /// Validates raw UTF-8 bytes as HCL2.
    pub fn validate(src: &[u8]) -> Result<(), EditError> { parse_hcl_cst(SourceBuf::from_utf8(src.to_vec())?).map(|_| ()) }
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
        close_map: BTreeMap::new(),
    };
    p.parse_root()?;
    Ok(p.builder.finish()?)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BodyName {
    Attr,
    Block(usize),
}

enum ParseFrame {
    Body(bool, BTreeMap<String, BodyName>, bool),
    Tuple(bool, bool, bool),
    Object(bool, bool, BTreeSet<String>, Option<usize>),
}

struct HclParser {
    builder: CstBuilder,
    pos: usize,
    limits: HclLimits,
    node_count: usize,
    close_map: BTreeMap<usize, usize>,
}

impl HclParser {
    fwd! {
        #[inline] fn src(&self) -> &[u8] { self.builder.source_bytes() }
        #[inline] fn bump(&mut self) -> Result<(), EditError> {
            self.node_count += 1;
            if self.limits.max_nodes > 0 && self.node_count > self.limits.max_nodes { return Err(EditError::Limit(CstLimitError::NodeLimitExceeded)); }
            Ok(())
        }
        #[inline] fn check_depth(&self, d: usize) -> Result<(), EditError> {
            if d > self.limits.max_depth { return Err(EditError::Limit(CstLimitError::NodeLimitExceeded)); }
            Ok(())
        }
        #[inline] fn push_tok(&mut self, tk: TK, tf: u8, s: usize, len: usize, l: &[TriviaPiece], t: &[TriviaPiece]) -> Result<(), EditError> {
            self.builder.push_token(tk, tf, SpanRef::source(s, len)?, l, t)?; Ok(())
        }
        #[inline] fn push_punct(&mut self, s: usize, len: usize, l: &[TriviaPiece], t: &[TriviaPiece]) -> Result<(), EditError> { self.push_tok(TK::PUNCT, 0, s, len, l, t) }
    }

    fn close_delim(&mut self, lead: &[TriviaPiece], se: bool, ab: bool) -> Result<(), EditError> {
        let cp = self.pos;
        self.pos += 1;
        let mut tr = Vec::new();
        self.finish_val_trailing(&mut tr, se, ab)?;
        self.push_punct(cp, 1, lead, &tr)?;
        self.builder.finish_node()?;
        Ok(())
    }

    fn finish_comma_item(&mut self, pre: &[TriviaPiece]) -> Result<(), EditError> {
        let cp = self.pos;
        self.pos += 1;
        let mut ac = Vec::new();
        self.collect_inline_tail(&mut ac)?;
        self.push_punct(cp, 1, pre, &ac)?;
        self.builder.finish_node()?;
        Ok(())
    }

    fn parse_root(&mut self) -> Result<(), EditError> {
        self.builder.start_node(SK::ROOT, 0, 0)?;
        let mut lead = Vec::new();
        if self.src().starts_with(&[0xEF, 0xBB, 0xBF]) {
            lead.push(TriviaPiece::new(TrK::Other, false, 0, 3)?);
            self.pos = 3;
        }
        let mut stack = vec![ParseFrame::Body(false, BTreeMap::new(), false)];
        while !stack.is_empty() {
            let (depth, parent_in_blk) = (stack.len() - 1, stack.len() >= 3);
            match stack.last_mut().unwrap() {
                ParseFrame::Body(in_blk, seen, after_attr) => {
                    if *after_attr {
                        *after_attr = false;
                        self.builder.finish_node()?;
                    }
                    let ib = *in_blk;
                    let _ = self.collect_ws_nl(&mut lead)?;
                    if self.pos >= self.src().len() {
                        if ib {
                            return Err(EditError::SyntaxError);
                        }
                        self.push_tok(TK::EOF, 0, self.pos, 0, &lead, &[])?;
                        self.builder.finish_node()?;
                        stack.pop();
                        break;
                    }
                    if ib && self.src()[self.pos] == b'}' {
                        let cp = self.pos;
                        self.pos += 1;
                        let mut tr = Vec::new();
                        if !self.collect_stmt_tail(&mut tr, parent_in_blk)? {
                            return Err(EditError::SyntaxError);
                        }
                        self.push_punct(cp, 1, &lead, &tr)?;
                        self.builder.finish_node()?;
                        lead.clear();
                        stack.pop();
                        continue;
                    }
                    let start = self.pos;
                    let ie = scan_ident_end(self.src(), start)?.ok_or(EditError::SyntaxError)?;
                    let name = String::from(
                        core::str::from_utf8(&self.src()[start..ie])
                            .map_err(|_| EditError::SyntaxError)?,
                    );
                    self.pos = ie;
                    let mut after_id = Vec::new();
                    self.collect_hws_bc(&mut after_id)?;
                    if self.src().get(self.pos) == Some(&b'=')
                        && !matches!(self.src().get(self.pos + 1), Some(b'=' | b'>'))
                    {
                        if seen.insert(name, BodyName::Attr).is_some() {
                            return Err(EditError::SyntaxError);
                        }
                        self.bump()?;
                        self.builder.start_node(SK_ATTR, 0, 0)?;
                        self.push_tok(TK::IDENT, 0, start, ie - start, &lead, &after_id)?;
                        lead.clear();
                        let eq = self.pos;
                        self.pos += 1;
                        let mut aeq = Vec::new();
                        self.collect_hws_bc(&mut aeq)?;
                        self.push_punct(eq, 1, &[], &aeq)?;
                        *after_attr = true;
                        self.start_expr(&[], true, ib, depth + 1, &mut stack)?;
                    } else {
                        let mut labels = Vec::new();
                        while self.pos < self.src().len() && self.src()[self.pos] != b'{' {
                            let ls = self.pos;
                            let (tk, tf, le) = if self.src()[ls] == b'"' {
                                let (e, tpl) =
                                    scan_hcl_quoted(self.src(), ls, self.limits.max_depth)?;
                                self.pos = e;
                                (
                                    TK::STRING,
                                    TF::DOUBLE_QUOTED | if tpl { TF_TEMPLATE } else { 0 },
                                    e,
                                )
                            } else if let Some(e) = scan_ident_end(self.src(), ls)? {
                                self.pos = e;
                                (TK::IDENT, 0, e)
                            } else {
                                return Err(EditError::SyntaxError);
                            };
                            let mut al = Vec::new();
                            self.collect_hws_bc(&mut al)?;
                            labels.push((tk, tf, ls, le - ls, al));
                        }
                        if self.src().get(self.pos) != Some(&b'{') {
                            return Err(EditError::SyntaxError);
                        }
                        match seen.get(&name) {
                            Some(BodyName::Attr) => return Err(EditError::SyntaxError),
                            Some(BodyName::Block(p)) if *p != labels.len() => {
                                return Err(EditError::SyntaxError);
                            }
                            None => {
                                seen.insert(name, BodyName::Block(labels.len()));
                            }
                            _ => {}
                        }
                        self.check_depth(depth + 1)?;
                        self.bump()?;
                        self.builder.start_node(SK_BLOCK, 0, 0)?;
                        let has_l = !labels.is_empty();
                        if has_l {
                            self.builder.start_node(SK_BLOCK_SEG, 0, 0)?;
                        }
                        self.push_tok(TK::IDENT, 0, start, ie - start, &lead, &after_id)?;
                        lead.clear();
                        if has_l {
                            self.builder.finish_node()?;
                        }
                        for (li, (tk, tf, ls, ll, al)) in labels.into_iter().enumerate() {
                            self.builder.start_node(SK_BLOCK_SEG, 0, (li + 1) as u32)?;
                            self.push_tok(tk, tf, ls, ll, &[], &al)?;
                            self.builder.finish_node()?;
                        }
                        let op = self.pos;
                        self.pos += 1;
                        let mut otr = Vec::new();
                        let _ = self.collect_stmt_tail(&mut otr, true)?;
                        self.push_punct(op, 1, &[], &otr)?;
                        stack.push(ParseFrame::Body(true, BTreeMap::new(), false));
                    }
                }
                ParseFrame::Tuple(se, ab, after_item) => {
                    let (se, ab) = (*se, *ab);
                    if *after_item {
                        *after_item = false;
                        let mut pre = Vec::new();
                        let _ = self.collect_ws_nl(&mut pre)?;
                        match self.src().get(self.pos) {
                            Some(b',') => self.finish_comma_item(&pre)?,
                            Some(b']') => {
                                self.builder.finish_node()?;
                                self.close_delim(&pre, se, ab)?;
                                stack.pop();
                                continue;
                            }
                            _ => return Err(EditError::SyntaxError),
                        }
                    }
                    let mut il = Vec::new();
                    let _ = self.collect_ws_nl(&mut il)?;
                    match *self.src().get(self.pos).ok_or(EditError::SyntaxError)? {
                        b']' => {
                            self.close_delim(&il, se, ab)?;
                            stack.pop();
                        }
                        b',' => return Err(EditError::SyntaxError),
                        _ => {
                            self.bump()?;
                            self.builder.start_node(SK::ITEM, NF::FLOW, 0)?;
                            *after_item = true;
                            self.start_expr(&il, false, false, depth + 1, &mut stack)?;
                        }
                    }
                }
                ParseFrame::Object(se, ab, seen_keys, val_start) => {
                    let (se, ab) = (*se, *ab);
                    if let Some(vs) = val_start.take() {
                        let av = self.pos;
                        let mut post = Vec::new();
                        let pnl = self.collect_ws_nl(&mut post)?;
                        let vnl = self.src()[vs..av].ends_with(b"\n");
                        match self.src().get(self.pos) {
                            Some(b',') => self.finish_comma_item(&post)?,
                            Some(b'}') => {
                                self.builder.finish_node()?;
                                self.close_delim(&post, se, ab)?;
                                stack.pop();
                                continue;
                            }
                            _ if pnl || vnl => {
                                self.builder.finish_node()?;
                                if let Some(fp) = post.first() {
                                    self.pos = fp.offset() as usize;
                                }
                            }
                            _ => return Err(EditError::SyntaxError),
                        }
                    }
                    let mut ml = Vec::new();
                    let _ = self.collect_ws_nl(&mut ml)?;
                    let c = *self.src().get(self.pos).ok_or(EditError::SyntaxError)?;
                    if c == b'}' {
                        self.close_delim(&ml, se, ab)?;
                        stack.pop();
                        continue;
                    }
                    if c == b',' {
                        return Err(EditError::SyntaxError);
                    }
                    self.bump()?;
                    self.builder.start_node(SK::MEMBER, NF::FLOW, 0)?;
                    let ks = self.pos;
                    let (ktk, ktf, ke) = self.scan_obj_key(ks, c, depth + 1)?;
                    let rk = &self.src()[ks..ke];
                    let dk = if ktk == TK::STRING {
                        decode_hcl_string(rk)?.into_owned()
                    } else {
                        String::from(core::str::from_utf8(rk).map_err(|_| EditError::SyntaxError)?)
                    };
                    if !seen_keys.insert(dk) {
                        return Err(EditError::SyntaxError);
                    }
                    let mut ak = Vec::new();
                    let _ = self.collect_ws_nl(&mut ak)?;
                    self.push_tok(ktk, ktf, ks, ke - ks, &ml, &ak)?;
                    let sp = self.pos;
                    let sep = *self.src().get(sp).ok_or(EditError::SyntaxError)?;
                    if !matches!(sep, b'=' | b':')
                        || (sep == b'=' && matches!(self.src().get(sp + 1), Some(b'=' | b'>')))
                    {
                        return Err(EditError::SyntaxError);
                    }
                    self.pos += 1;
                    let mut asep = Vec::new();
                    let _ = self.collect_ws_nl(&mut asep)?;
                    self.push_punct(sp, 1, &[], &asep)?;
                    *val_start = Some(self.pos);
                    self.start_expr(&[], false, true, depth + 1, &mut stack)?;
                }
            }
        }
        (self.pos >= self.src().len())
            .then_some(())
            .ok_or(EditError::SyntaxError)
    }

    fn scan_obj_key(&mut self, ks: usize, c: u8, d: usize) -> Result<(TK, u8, usize), EditError> {
        let mut is_id = false;
        let (ktk, ktf, ke) = if c == b'"' {
            let (e, tpl) = scan_hcl_quoted(self.src(), ks, self.limits.max_depth)?;
            self.pos = e;
            (
                TK::STRING,
                TF::DOUBLE_QUOTED | if tpl { TF_TEMPLATE } else { 0 },
                e,
            )
        } else if c != b'('
            && let Some(e) = scan_ident_end(self.src(), ks)?
        {
            (self.pos, is_id) = (e, true);
            (TK::IDENT, 0, e)
        } else if c.is_ascii_digit() {
            let e = self.try_scan_num(ks)?.ok_or(EditError::SyntaxError)?;
            self.pos = e;
            (TK::NUMBER, 0, e)
        } else {
            return Ok((TK::SCALAR, 0, self.scan_general_expr(true, d)?));
        };
        if (is_id && self.src().get(self.pos) == Some(&b'('))
            || has_expr_cont(self.src(), self.pos, true)
        {
            self.pos = ks;
            return Ok((TK::SCALAR, 0, self.scan_general_expr(true, d)?));
        }
        Ok((ktk, ktf, ke))
    }

    fn start_expr(
        &mut self,
        lead: &[TriviaPiece],
        se: bool,
        ab: bool,
        d: usize,
        stack: &mut Vec<ParseFrame>,
    ) -> Result<(), EditError> {
        self.check_depth(d)?;
        let s = self.pos;
        let b = *self.src().get(s).ok_or(EditError::SyntaxError)?;
        if matches!(b, b'[' | b'{')
            && !looks_like_for(self.src(), s + 1, b)
            && let Some(ep) = self.peek_balanced(s, b, if b == b'[' { b']' } else { b'}' })?
            && !has_expr_cont(self.src(), ep, se)
        {
            self.bump()?;
            self.builder
                .start_node(if b == b'[' { SK::ARRAY } else { SK::OBJECT }, NF::FLOW, 0)?;
            self.pos += 1;
            let mut tr = Vec::new();
            self.collect_inline_tail(&mut tr)?;
            self.push_punct(s, 1, lead, &tr)?;
            stack.push(if b == b'[' {
                ParseFrame::Tuple(se, ab, false)
            } else {
                ParseFrame::Object(se, ab, BTreeSet::new(), None)
            });
            return Ok(());
        }
        let (sk, tk, fl, end) = self.scan_leaf_or_expr(s, b, se, d)?;
        let mut tr = Vec::new();
        self.finish_val_trailing(&mut tr, se, ab)?;
        self.builder.start_node(sk, 0, 0)?;
        self.push_tok(tk, fl, s, end - s, lead, &tr)?;
        self.builder.finish_node()?;
        Ok(())
    }

    fn scan_leaf_or_expr(
        &mut self,
        s: usize,
        b: u8,
        se: bool,
        d: usize,
    ) -> Result<(SK, TK, u8, usize), EditError> {
        if b == b'<' && self.src().get(s + 1) == Some(&b'<') {
            let (e, ind, tpl) = scan_hcl_heredoc(self.src(), s, self.limits.max_depth)?;
            if !has_expr_cont(self.src(), e, se) {
                self.pos = e;
                let fl =
                    (if ind { TF_HEREDOC_INDENTED } else { 0 }) | if tpl { TF_TEMPLATE } else { 0 };
                return Ok((SK_HEREDOC, TK::SCALAR, fl, e));
            }
        } else if b == b'"' {
            let (e, tpl) = scan_hcl_quoted(self.src(), s, self.limits.max_depth)?;
            if !has_expr_cont(self.src(), e, se) {
                self.pos = e;
                return Ok((
                    SK::SCALAR,
                    TK::STRING,
                    TF::DOUBLE_QUOTED | if tpl { TF_TEMPLATE } else { 0 },
                    e,
                ));
            }
        } else if let Some(e) = scan_ident_end(self.src(), s)? {
            let kw = match &self.src()[s..e] {
                b"true" | b"false" => Some(TK::BOOL),
                b"null" => Some(TK::NULL),
                _ => None,
            };
            if let Some(tk) = kw
                && !has_expr_cont(self.src(), e, se)
            {
                self.pos = e;
                return Ok((SK::SCALAR, tk, 0, e));
            }
        } else if (b.is_ascii_digit()
            || (b == b'-' && self.src().get(s + 1).is_some_and(u8::is_ascii_digit)))
            && let Some(e) = self.try_scan_num(s)?
            && !has_expr_cont(self.src(), e, se)
        {
            self.pos = e;
            return Ok((SK::SCALAR, TK::NUMBER, 0, e));
        }
        Ok((SK_EXPR, TK::SCALAR, 0, self.scan_general_expr(se, d)?))
    }

    fn finish_val_trailing(
        &mut self,
        tr: &mut Vec<TriviaPiece>,
        se: bool,
        ab: bool,
    ) -> Result<(), EditError> {
        if se {
            if !self.collect_stmt_tail(tr, ab)?
                && self.pos < self.src().len()
                && !(ab && self.src()[self.pos] == b'}')
            {
                return Err(EditError::SyntaxError);
            }
        } else {
            self.collect_hws_bc(tr)?;
            if !matches!(self.src().get(self.pos), Some(b',' | b']' | b'}')) {
                self.collect_inline_tail(tr)?;
            }
        }
        Ok(())
    }

    fn scan_hws(&mut self, out: &mut Vec<TriviaPiece>) -> Result<(), EditError> {
        let len = self.src().len();
        while self.pos < len && matches!(self.src()[self.pos], b' ' | b'\t') {
            let (b, s) = (self.src()[self.pos], self.pos);
            while self.pos < len && self.src()[self.pos] == b {
                self.pos += 1;
            }
            TriviaPiece::push_split(
                out,
                if b == b'\t' { TrK::Tab } else { TrK::Space },
                false,
                s,
                self.pos - s,
            )?;
        }
        Ok(())
    }

    fn scan_lc(&mut self, out: &mut Vec<TriviaPiece>) -> Result<bool, EditError> {
        let lead = match (self.src().get(self.pos), self.src().get(self.pos + 1)) {
            (Some(b'#'), _) => 1,
            (Some(b'/'), Some(b'/')) => 2,
            _ => return Ok(false),
        };
        let (s, len) = (self.pos, self.src().len());
        self.pos += lead;
        while self.pos < len && step_eol_at(self.src(), self.pos).is_none() {
            self.pos += 1;
        }
        TriviaPiece::push_split(out, TrK::LineComment, false, s, self.pos - s)?;
        Ok(true)
    }

    fn scan_eol(&mut self, out: &mut Vec<TriviaPiece>) -> Result<bool, EditError> {
        let Some(next) = step_eol_at(self.src(), self.pos) else {
            return Ok(false);
        };
        out.push(TriviaPiece::new(
            TrK::Newline,
            false,
            self.pos,
            next - self.pos,
        )?);
        self.pos = next;
        Ok(true)
    }

    fn collect_hws_bc(&mut self, out: &mut Vec<TriviaPiece>) -> Result<(), EditError> {
        loop {
            self.scan_hws(out)?;
            if self.src().get(self.pos..self.pos + 2) == Some(b"/*") {
                let s = self.pos;
                self.pos = skip_bc(self.src(), s).ok_or(EditError::SyntaxError)?;
                TriviaPiece::push_split(out, TrK::BlockComment, false, s, self.pos - s)?;
            } else {
                return Ok(());
            }
        }
    }

    fn collect_inline_tail(&mut self, out: &mut Vec<TriviaPiece>) -> Result<(), EditError> {
        self.collect_hws_bc(out)?;
        let _ = self.scan_lc(out)?;
        let _ = self.scan_eol(out)?;
        Ok(())
    }

    fn collect_stmt_tail(
        &mut self,
        out: &mut Vec<TriviaPiece>,
        ab: bool,
    ) -> Result<bool, EditError> {
        self.collect_hws_bc(out)?;
        let ok = (self.pos >= self.src().len()) | self.scan_lc(out)? | self.scan_eol(out)?;
        Ok(ok || (ab && self.src().get(self.pos) == Some(&b'}')))
    }

    fn collect_ws_nl(&mut self, out: &mut Vec<TriviaPiece>) -> Result<bool, EditError> {
        let mut nl = false;
        loop {
            let before = self.pos;
            self.scan_hws(out)?;
            if self.scan_eol(out)? || self.scan_lc(out)? {
                nl = true;
            } else if self.src().get(self.pos..self.pos + 2) == Some(b"/*") {
                let s = self.pos;
                self.pos = skip_bc(self.src(), s).ok_or(EditError::SyntaxError)?;
                nl |= self.src()[s..self.pos].contains(&b'\n');
                TriviaPiece::push_split(out, TrK::BlockComment, false, s, self.pos - s)?;
            }
            if self.pos == before {
                return Ok(nl);
            }
        }
    }

    fn try_scan_num(&self, start: usize) -> Result<Option<usize>, EditError> {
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
        if src
            .get(i)
            .is_some_and(|&ch| ch >= 0x80 || is_ident_start_ascii(ch))
        {
            return Err(EditError::SyntaxError);
        }
        Ok(Some(i))
    }

    fn peek_balanced(
        &mut self,
        start: usize,
        open: u8,
        close: u8,
    ) -> Result<Option<usize>, EditError> {
        if let Some(&end) = self.close_map.get(&start) {
            return Ok(Some(end));
        }
        let (src, max_d) = (self.builder.source_bytes(), self.limits.max_depth);
        let (mut st, mut p) = (vec![(start, open, close)], start + 1);
        while p < src.len() {
            match src[p] {
                b @ (b'[' | b'{' | b'(') => {
                    st.push((
                        p,
                        b,
                        match b {
                            b'[' => b']',
                            b'{' => b'}',
                            _ => b')',
                        },
                    ));
                    if st.len() > max_d {
                        return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
                    }
                    p += 1;
                }
                b @ (b']' | b'}' | b')') => {
                    let Some((op, och, ecl)) = st.pop() else {
                        return Err(EditError::SyntaxError);
                    };
                    if ecl != b {
                        return Err(EditError::SyntaxError);
                    }
                    p += 1;
                    if matches!(och, b'[' | b'{') {
                        self.close_map.insert(op, p);
                    }
                    if st.is_empty() {
                        return Ok(Some(p));
                    }
                }
                b'"' => p = scan_hcl_quoted(src, p, max_d)?.0,
                b'<' if src.get(p + 1) == Some(&b'<') => p = scan_hcl_heredoc(src, p, max_d)?.0,
                b'#' => {
                    while p < src.len() && src[p] != b'\n' {
                        p += 1;
                    }
                }
                b'/' if src.get(p + 1) == Some(&b'/') => {
                    p += 2;
                    while p < src.len() && src[p] != b'\n' {
                        p += 1;
                    }
                }
                b'/' if src.get(p + 1) == Some(&b'*') => {
                    p = skip_bc(src, p).ok_or(EditError::SyntaxError)?
                }
                _ => p += 1,
            }
        }
        Err(EditError::SyntaxError)
    }

    fn scan_general_expr(&mut self, stop_nl: bool, depth: usize) -> Result<usize, EditError> {
        self.check_depth(depth)?;
        let (start, len) = (self.pos, self.src().len());
        let (
            mut delims,
            mut last_end,
            mut expect_op,
            mut prev_dot,
            mut prev_lbrack,
            mut dangling_op,
            mut tern_depth,
        ) = (Vec::<u8>::new(), start, true, false, false, false, 0usize);
        macro_rules! adv {
            ($p:expr, $eo:expr, $pd:expr, $pl:expr, $do_:expr) => {{
                let next = $p;
                (
                    self.pos,
                    last_end,
                    expect_op,
                    prev_dot,
                    prev_lbrack,
                    dangling_op,
                ) = (next, next, $eo, $pd, $pl, $do_);
            }};
        }
        while self.pos < len {
            let (nested, b) = (!delims.is_empty(), self.src()[self.pos]);
            if let Some(nnl) = step_eol_at(self.src(), self.pos) {
                if !nested {
                    if expect_op {
                        return Err(EditError::SyntaxError);
                    }
                    let (next, _, ok) = skip_ign_raw(self.src(), self.pos);
                    if stop_nl || !ok || !starts_bin_or_tern(self.src(), next) {
                        break;
                    }
                }
                self.pos = nnl;
                continue;
            }
            if b == b'#' || self.src().get(self.pos..self.pos + 2) == Some(b"//") {
                if !nested {
                    if expect_op {
                        return Err(EditError::SyntaxError);
                    }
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
                    self.pos = skip_bc(self.src(), self.pos).ok_or(EditError::SyntaxError)?;
                }
                b',' | b']' | b'}' | b')' if !nested => break,
                b',' => adv!(self.pos + 1, true, false, false, false),
                b'=' if !nested && !matches!(self.src().get(self.pos + 1), Some(b'=' | b'>')) => {
                    break;
                }
                b':' if !nested && !expect_op => {
                    if tern_depth > 0 {
                        tern_depth -= 1;
                        adv!(self.pos + 1, true, false, false, true);
                    } else {
                        break;
                    }
                }
                b'(' | b'[' | b'{' => {
                    delims.push(match b {
                        b'(' => b')',
                        b'[' => b']',
                        _ => b'}',
                    });
                    self.check_depth(depth + delims.len())?;
                    adv!(self.pos + 1, true, false, b == b'[', false);
                }
                b')' | b']' | b'}' => {
                    if dangling_op || delims.pop() != Some(b) {
                        return Err(EditError::SyntaxError);
                    }
                    adv!(self.pos + 1, false, false, false, false);
                }
                b'"' => adv!(
                    scan_hcl_quoted(self.src(), self.pos, self.limits.max_depth)?.0,
                    false,
                    false,
                    false,
                    false
                ),
                b'<' if self.src().get(self.pos + 1) == Some(&b'<') => {
                    adv!(
                        scan_hcl_heredoc(self.src(), self.pos, self.limits.max_depth)?.0,
                        false,
                        false,
                        false,
                        false
                    );
                }
                b'*' if prev_dot || prev_lbrack => adv!(self.pos + 1, false, false, false, false),
                b'+' | b'-' | b'*' | b'/' | b'%' | b'!' | b'?' | b'&' | b'|' | b'<' | b'>'
                | b'=' | b':' => {
                    if b == b'?' && !nested {
                        tern_depth += 1;
                    }
                    let step = match (b, self.src().get(self.pos + 1)) {
                        (b'=', Some(b'=' | b'>'))
                        | (b'!' | b'<' | b'>', Some(b'='))
                        | (b'&', Some(b'&'))
                        | (b'|', Some(b'|')) => 2,
                        _ => 1,
                    };
                    adv!(self.pos + step, true, false, false, true);
                }
                b'.' => {
                    let ell = self.src().get(self.pos..self.pos + 3) == Some(b"...");
                    adv!(self.pos + if ell { 3 } else { 1 }, !ell, !ell, false, !ell);
                }
                _ => {
                    let end = if let Some(e) = scan_ident_end(self.src(), self.pos)? {
                        e
                    } else if b.is_ascii_digit() {
                        self.try_scan_num(self.pos)?.ok_or(EditError::SyntaxError)?
                    } else {
                        return Err(EditError::SyntaxError);
                    };
                    adv!(end, false, false, false, false);
                }
            }
        }
        if !delims.is_empty() || tern_depth != 0 || last_end == start || expect_op {
            return Err(EditError::SyntaxError);
        }
        self.pos = last_end;
        Ok(last_end)
    }
}

fwd! {
    fn skip_bc(src: &[u8], start: usize) -> Option<usize> {
        let mut i = start + 2;
        while i + 1 < src.len() { if src[i] == b'*' && src[i + 1] == b'/' { return Some(i + 2); } i += 1; }
        None
    }
    fn skip_ign_raw(src: &[u8], mut p: usize) -> (usize, bool, bool) {
        let mut nl = false;
        while p < src.len() {
            match src[p] {
                b' ' | b'\t' => p += 1,
                b'\n' => { nl = true; p += 1; }
                b'\r' if src.get(p + 1) == Some(&b'\n') => { nl = true; p += 2; }
                b'#' | b'/' if src[p] == b'#' || src.get(p + 1) == Some(&b'/') => while p < src.len() && src[p] != b'\n' { p += 1; },
                b'/' if src.get(p + 1) == Some(&b'*') => { let Some(e) = skip_bc(src, p) else { return (src.len(), nl, false); }; nl |= src[p..e].contains(&b'\n'); p = e; }
                _ => break,
            }
        }
        (p, nl, true)
    }
    fn starts_bin_or_tern(src: &[u8], pos: usize) -> bool {
        match src.get(pos) {
            Some(b'?' | b'+' | b'-' | b'*' | b'/' | b'%' | b'<' | b'>') => true,
            Some(b'=' | b'!') => src.get(pos + 1) == Some(&b'='),
            Some(b'&') => src.get(pos + 1) == Some(&b'&'),
            Some(b'|') => src.get(pos + 1) == Some(&b'|'),
            _ => false,
        }
    }
    fn has_expr_cont(src: &[u8], pos: usize, stop_nl: bool) -> bool {
        let (cur, nl, ok) = skip_ign_raw(src, pos);
        ok && cur < src.len() && !(stop_nl && nl) && (starts_bin_or_tern(src, cur) || src[cur] == b'[' || (src[cur] == b'.' && src.get(cur..cur + 3) != Some(b"...")))
    }
    fn looks_like_for(src: &[u8], after_open: usize, open_ch: u8) -> bool {
        let (p, _, ok) = skip_ign_raw(src, after_open);
        if !ok { return false; }
        let Ok(Some(end)) = scan_ident_end(src, p) else { return false; };
        if &src[p..end] != b"for" { return false; }
        if open_ch == b'[' { return true; }
        let Ok(Some(k1)) = scan_ident_end(src, skip_ign_raw(src, end).0) else { return false; };
        let mut p = skip_ign_raw(src, k1).0;
        if src.get(p) == Some(&b',') {
            let Ok(Some(k2)) = scan_ident_end(src, skip_ign_raw(src, p + 1).0) else { return false; };
            p = skip_ign_raw(src, k2).0;
        }
        matches!(scan_ident_end(src, p), Ok(Some(e)) if &src[p..e] == b"in")
    }
}
