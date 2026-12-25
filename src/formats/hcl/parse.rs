//! Lossless HCL2 Concrete Syntax Tree (CST) parser covering structural bodies/blocks/attributes,
//! objects/tuples, heredocs (`<<`/`<<-`), templates (`${...}`/`%{...}`), and general HCL2
//! expressions with an explicit heap container stack (`no_std + alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::vec;
use alloc::vec::Vec;

use crate::model::cst::helpers::{LINEAR_NAME_LIMIT, NameIndex};
use crate::model::cst::layout::EditError;
use crate::model::cst::source::{SourceBuf, SpanRef};
use crate::model::cst::tree::{
    CstBuilder, CstSnapshot, CstTree, TriviaKind as TrK, node_flags as NF, token_flags as TF,
};
use crate::model::cst::{CstLimitError, FormatId, SyntaxKind as SK, TokenKind as TK};

use super::scalar::{
    decode_hcl_string, is_ident_start_ascii, scan_hcl_heredoc_budgeted, scan_hcl_quoted_budgeted,
    scan_ident_end, step_eol_at,
};
use super::{
    HclLimits, SK_ATTR, SK_BLOCK, SK_BLOCK_SEG, SK_EXPR, SK_HEREDOC, TF_HEREDOC_INDENTED,
    TF_TEMPLATE,
};

pub(super) const ATTR_TAG: u32 = u32::MAX;

macro_rules! fwd { ($($i:item)*) => { $($i)* }; }
fwd! {
    /// Parses an HCL2 document into a lossless [`CstTree`] with default [`HclLimits`].
    pub fn parse_hcl_cst(src: SourceBuf) -> Result<CstTree, EditError> { parse_hcl_cst_with_limits(src, HclLimits::default()) }
    /// Validates raw UTF-8 bytes as HCL2 without allocating a CST.
    pub fn validate(src: &[u8]) -> Result<(), EditError> { super::fast_edit::validate_hcl_streaming(src) }
    #[derive(Clone, Copy)] pub(super) struct KeyEntry(pub(super) u32, pub(super) u32, pub(super) u32, pub(super) u8, pub(super) bool);
    impl KeyEntry {
        #[inline(always)] pub(super) fn bytes<'a>(self, src: &'a [u8], arena: &'a [u8]) -> &'a [u8] { let base = if self.4 { arena } else { src }; &base[self.0 as usize..self.0 as usize + self.1 as usize] }
    }
    #[derive(Clone, Copy)] struct ExprSnap(usize, usize, u32, u32, CstSnapshot);
}

pub(super) struct NameTable {
    pub(super) entries: Vec<KeyEntry>,
    pub(super) arena: Vec<u8>,
}

impl NameTable {
    pub(super) fn new() -> Self {
        Self {
            entries: Vec::with_capacity(32),
            arena: Vec::new(),
        }
    }
    #[inline]
    pub(super) fn find(
        &self,
        src: &[u8],
        start: usize,
        idx: Option<&NameIndex>,
        key: &[u8],
    ) -> Option<u32> {
        if let Some(i) = idx {
            return i
                .find(key, |ei| self.entries[ei as usize].bytes(src, &self.arena))
                .map(|ei| self.entries[ei as usize].2);
        }
        let first = key.first().copied().unwrap_or(0);
        self.entries[start..].iter().find_map(|&e| {
            (e.1 as usize == key.len() && e.3 == first && e.bytes(src, &self.arena) == key)
                .then_some(e.2)
        })
    }
    #[inline]
    pub(super) fn push(
        &mut self,
        src: &[u8],
        start: usize,
        idx: &mut Option<NameIndex>,
        e: KeyEntry,
    ) {
        let ei = self.entries.len() as u32;
        self.entries.push(e);
        let n = self.entries.len() - start;
        if let Some(i) = idx.as_mut() {
            if n * 2 > i.len() {
                *i = NameIndex::build(start, self.entries.len(), |k| {
                    self.entries[k as usize].bytes(src, &self.arena)
                });
            } else {
                i.insert_slot(ei, e.bytes(src, &self.arena));
            }
        } else if n > LINEAR_NAME_LIMIT {
            *idx = Some(NameIndex::build(start, self.entries.len(), |k| {
                self.entries[k as usize].bytes(src, &self.arena)
            }));
        }
    }
    #[inline]
    pub(super) fn push_src(
        &mut self,
        src: &[u8],
        start: usize,
        idx: &mut Option<NameIndex>,
        s: usize,
        e: usize,
        tag: u32,
    ) {
        self.push(
            src,
            start,
            idx,
            KeyEntry(s as u32, (e - s) as u32, tag, src[s], false),
        );
    }
    pub(super) fn intern_obj_key(
        &mut self,
        src: &[u8],
        ktk: TK,
        ks: usize,
        ke: usize,
    ) -> Result<KeyEntry, EditError> {
        if ktk != TK::STRING {
            return Ok(KeyEntry(
                ks as u32,
                (ke - ks) as u32,
                ATTR_TAG,
                src[ks],
                false,
            ));
        }
        Ok(match decode_hcl_string(&src[ks..ke])? {
            Cow::Borrowed(s) => KeyEntry(
                (ks + 1) as u32,
                (ke - ks - 2) as u32,
                ATTR_TAG,
                s.as_bytes().first().copied().unwrap_or(0),
                false,
            ),
            Cow::Owned(s) => {
                let off = u32::try_from(self.arena.len())
                    .map_err(|_| EditError::Limit(CstLimitError::SourceTooLarge))?;
                let len = u32::try_from(s.len())
                    .map_err(|_| EditError::Limit(CstLimitError::SourceTooLarge))?;
                let first = s.as_bytes().first().copied().unwrap_or(0);
                self.arena.extend_from_slice(s.as_bytes());
                KeyEntry(off, len, ATTR_TAG, first, true)
            }
        })
    }
}

/// Parses an HCL2 document into a lossless [`CstTree`] enforcing `limits`.
pub fn parse_hcl_cst_with_limits(src: SourceBuf, limits: HclLimits) -> Result<CstTree, EditError> {
    let rescan_budget = src.len().saturating_mul(4).max(64 * 1024);
    let builder = CstBuilder::new(FormatId::Hcl, src);
    let mut p = HclParser {
        builder,
        pos: 0,
        limits,
        node_count: 0,
        rescan_budget,
        labels: Vec::new(),
        names: NameTable::new(),
    };
    p.parse_root()?;
    Ok(p.builder.finish()?)
}

enum ParseFrame {
    Body(bool, usize, Option<NameIndex>, bool, usize),
    Tuple(bool, bool, bool, usize, ExprSnap),
    Object(
        bool,
        bool,
        usize,
        usize,
        Option<NameIndex>,
        Option<usize>,
        usize,
        ExprSnap,
    ),
}

struct HclParser {
    builder: CstBuilder,
    pos: usize,
    limits: HclLimits,
    node_count: usize,
    rescan_budget: usize,
    labels: Vec<(TK, u8, usize, usize, u32, u32)>,
    names: NameTable,
}

impl HclParser {
    fwd! {
        #[inline] fn src(&self) -> &[u8] { self.builder.source_bytes() }
        #[inline] fn bump(&mut self) -> Result<(), EditError> { self.node_count += 1; if self.limits.max_nodes > 0 && self.node_count > self.limits.max_nodes { return Err(EditError::Limit(CstLimitError::NodeLimitExceeded)); } Ok(()) }
        #[inline] fn check_depth(&self, d: usize) -> Result<(), EditError> { if d > self.limits.max_depth { return Err(EditError::Limit(CstLimitError::NodeLimitExceeded)); } Ok(()) }
        #[inline] fn push_tok(&mut self, tk: TK, tf: u8, (s, len): (usize, usize), (l0, l1, t1): (u32, u32, u32)) -> Result<(), EditError> { self.builder.push_token_marked(tk, tf, SpanRef::source(s, len)?, l0, l1, t1)?; Ok(()) }
        #[inline] fn push_punct(&mut self, s: usize, len: usize, l0: u32, l1: u32, t1: u32) -> Result<(), EditError> { self.push_tok(TK::PUNCT, 0, (s, len), (l0, l1, t1)) }
        #[inline] fn push_leaf(&mut self, nk: SK, meta: u32, tk: TK, tf: u8, (s, len): (usize, usize), tr: (u32, u32, u32)) -> Result<(), EditError> { self.builder.push_leaf_node_marked(nk, meta, tk, tf, SpanRef::source(s, len)?, tr)?; Ok(()) }
        #[inline] fn find_name(&self, start: usize, idx: Option<&NameIndex>, key: &[u8]) -> Option<u32> { self.names.find(self.builder.source_bytes(), start, idx, key) }
        #[inline] fn push_name(&mut self, start: usize, idx: &mut Option<NameIndex>, e: KeyEntry) { self.names.push(self.builder.source_bytes(), start, idx, e); }
        #[inline] fn push_src_name(&mut self, start: usize, idx: &mut Option<NameIndex>, s: usize, e: usize, tag: u32) { self.names.push_src(self.builder.source_bytes(), start, idx, s, e, tag); }
        #[inline] fn charge_rescan(&mut self, bytes: usize) -> Result<(), EditError> { if bytes > self.rescan_budget { return Err(EditError::Limit(CstLimitError::NodeLimitExceeded)); } self.rescan_budget -= bytes; Ok(()) }
        #[inline] fn scan_quoted_at(&mut self, s: usize, d: usize) -> Result<(usize, bool), EditError> { let max_d = self.limits.max_depth.saturating_sub(d).saturating_add(1); scan_hcl_quoted_budgeted(self.builder.source_bytes(), s, max_d, &mut self.rescan_budget) }
        #[cold] fn rollback_to_expr(&mut self, ExprSnap(sp, nc, l0, l1, bsnap): ExprSnap, se: bool, ab: bool, depth: usize) -> Result<(), EditError> { self.builder.rollback(bsnap); (self.pos, self.node_count) = (sp, nc); let end = self.scan_general_expr(se, depth)?; self.charge_rescan(end.saturating_sub(sp))?; self.finish_val_trailing(se, ab)?; let t1 = self.builder.mark_trivia(); self.push_leaf(SK_EXPR, 0, TK::SCALAR, 0, (sp, end - sp), (l0, l1, t1)) }
        fn close_delim(&mut self, l0: u32, l1: u32, se: bool, ab: bool, depth: usize, snap: ExprSnap) -> Result<(), EditError> { let cp = self.pos; if has_expr_cont(self.src(), cp + 1, se) { return self.rollback_to_expr(snap, se, ab, depth); } self.pos = cp + 1; self.finish_val_trailing(se, ab)?; let t1 = self.builder.mark_trivia(); self.push_punct(cp, 1, l0, l1, t1)?; self.builder.finish_node()?; Ok(()) }
        fn finish_comma_item(&mut self, p0: u32, p1: u32) -> Result<(), EditError> { let cp = self.pos; self.pos += 1; self.collect_inline_tail()?; let t1 = self.builder.mark_trivia(); self.push_punct(cp, 1, p0, p1, t1)?; self.builder.finish_node()?; Ok(()) }
    }

    fn parse_root(&mut self) -> Result<(), EditError> {
        self.builder.start_node(SK::ROOT, 0, 0)?;
        let mut has_bom = false;
        if self.src().starts_with(&[0xEF, 0xBB, 0xBF]) {
            self.builder.push_src_trivia(TrK::Other, 0, 3)?;
            self.pos = 3;
            has_bom = true;
        }
        let mut stack = vec![ParseFrame::Body(false, 0, None, false, 0)];
        while !stack.is_empty() {
            let (frame_idx, parent_in_blk) = (stack.len() - 1, stack.len() >= 3);
            match stack.last_mut().unwrap() {
                ParseFrame::Body(in_blk, estart, idx, after_attr, body_depth) => {
                    if *after_attr {
                        *after_attr = false;
                        self.builder.finish_node()?;
                    }
                    let (ib, es, depth) = (*in_blk, *estart, *body_depth);
                    let l0 = if has_bom {
                        has_bom = false;
                        0
                    } else {
                        self.builder.mark_trivia()
                    };
                    let _ = self.collect_ws_nl()?;
                    let l1 = self.builder.mark_trivia();
                    if self.pos >= self.src().len() {
                        if ib {
                            return Err(EditError::SyntaxError);
                        }
                        self.push_tok(TK::EOF, 0, (self.pos, 0), (l0, l1, l1))?;
                        self.builder.finish_node()?;
                        self.names.entries.truncate(es);
                        stack.pop();
                        break;
                    }
                    if ib && self.src()[self.pos] == b'}' {
                        let cp = self.pos;
                        self.pos += 1;
                        if !self.collect_stmt_tail(parent_in_blk)? {
                            return Err(EditError::SyntaxError);
                        }
                        let t1 = self.builder.mark_trivia();
                        self.push_punct(cp, 1, l0, l1, t1)?;
                        self.builder.finish_node()?;
                        self.names.entries.truncate(es);
                        stack.pop();
                        continue;
                    }
                    let start = self.pos;
                    let ie = scan_ident_end(self.src(), start)?.ok_or(EditError::SyntaxError)?;
                    self.pos = ie;
                    self.collect_hws_bc()?;
                    let aid1 = self.builder.mark_trivia();
                    if self.src().get(self.pos) == Some(&b'=')
                        && !matches!(self.src().get(self.pos + 1), Some(b'=' | b'>'))
                    {
                        if self
                            .find_name(es, idx.as_ref(), &self.src()[start..ie])
                            .is_some()
                        {
                            return Err(EditError::SyntaxError);
                        }
                        self.push_src_name(es, idx, start, ie, ATTR_TAG);
                        self.bump()?;
                        self.builder.start_node(SK_ATTR, 0, 0)?;
                        self.push_tok(TK::IDENT, 0, (start, ie - start), (l0, l1, aid1))?;
                        let eq = self.pos;
                        self.pos += 1;
                        let eq0 = self.builder.mark_trivia();
                        self.collect_hws_bc()?;
                        let eq1 = self.builder.mark_trivia();
                        self.push_punct(eq, 1, eq0, eq0, eq1)?;
                        let e0 = self.builder.mark_trivia();
                        if self.start_expr(e0, e0, true, ib, depth + 1, &mut stack)? {
                            if let ParseFrame::Body(_, _, _, aa, _) = &mut stack[frame_idx] {
                                *aa = true;
                            }
                        } else {
                            self.builder.finish_node()?;
                        }
                    } else {
                        self.labels.clear();
                        while self.pos < self.src().len() && self.src()[self.pos] != b'{' {
                            self.check_depth(
                                depth.saturating_add(2).saturating_add(self.labels.len()),
                            )?;
                            let ls = self.pos;
                            let (tk, tf, le) = if self.src()[ls] == b'"' {
                                let (e, tpl) = self.scan_quoted_at(ls, depth)?;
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
                            let al0 = self.builder.mark_trivia();
                            self.collect_hws_bc()?;
                            let al1 = self.builder.mark_trivia();
                            self.labels.push((tk, tf, ls, le - ls, al0, al1));
                        }
                        if self.src().get(self.pos) != Some(&b'{') {
                            return Err(EditError::SyntaxError);
                        }
                        let arity = self.labels.len();
                        let next_depth = depth.saturating_add(1).saturating_add(arity);
                        match self.find_name(es, idx.as_ref(), &self.src()[start..ie]) {
                            Some(ATTR_TAG) => return Err(EditError::SyntaxError),
                            Some(p) if p as usize != arity => return Err(EditError::SyntaxError),
                            None => self.push_src_name(es, idx, start, ie, arity as u32),
                            _ => {}
                        }
                        self.check_depth(next_depth)?;
                        self.bump()?;
                        self.builder.start_node(SK_BLOCK, 0, 0)?;
                        if arity > 0 {
                            self.push_leaf(
                                SK_BLOCK_SEG,
                                0,
                                TK::IDENT,
                                0,
                                (start, ie - start),
                                (l0, l1, aid1),
                            )?;
                        } else {
                            self.push_tok(TK::IDENT, 0, (start, ie - start), (l0, l1, aid1))?;
                        }
                        for li in 0..arity {
                            let (tk, tf, ls, ll, al0, al1) = self.labels[li];
                            self.push_leaf(
                                SK_BLOCK_SEG,
                                (li + 1) as u32,
                                tk,
                                tf,
                                (ls, ll),
                                (al0, al0, al1),
                            )?;
                        }
                        let op = self.pos;
                        self.pos += 1;
                        let o0 = self.builder.mark_trivia();
                        let _ = self.collect_stmt_tail(true)?;
                        let o1 = self.builder.mark_trivia();
                        self.push_punct(op, 1, o0, o0, o1)?;
                        stack.push(ParseFrame::Body(
                            true,
                            self.names.entries.len(),
                            None,
                            false,
                            next_depth,
                        ));
                    }
                }
                ParseFrame::Tuple(se, ab, after_item, tup_depth, snap) => {
                    let (se, ab, depth, snap) = (*se, *ab, *tup_depth, *snap);
                    if *after_item {
                        *after_item = false;
                        let p0 = self.builder.mark_trivia();
                        let _ = self.collect_ws_nl()?;
                        let p1 = self.builder.mark_trivia();
                        match self.src().get(self.pos) {
                            Some(b',') => self.finish_comma_item(p0, p1)?,
                            Some(b']') => {
                                self.builder.finish_node()?;
                                self.close_delim(p0, p1, se, ab, depth, snap)?;
                                stack.pop();
                                continue;
                            }
                            _ => return Err(EditError::SyntaxError),
                        }
                    }
                    let i0 = self.builder.mark_trivia();
                    let _ = self.collect_ws_nl()?;
                    let i1 = self.builder.mark_trivia();
                    match *self.src().get(self.pos).ok_or(EditError::SyntaxError)? {
                        b']' => {
                            self.close_delim(i0, i1, se, ab, depth, snap)?;
                            stack.pop();
                        }
                        b',' => return Err(EditError::SyntaxError),
                        _ => {
                            self.bump()?;
                            self.builder.start_node(SK::ITEM, NF::FLOW, 0)?;
                            *after_item = true;
                            let _ = self.start_expr(i0, i1, false, false, depth + 1, &mut stack)?;
                        }
                    }
                }
                ParseFrame::Object(se, ab, estart, astart, idx, val_start, obj_depth, snap) => {
                    let (se, ab, es, as_, depth, snap) =
                        (*se, *ab, *estart, *astart, *obj_depth, *snap);
                    let mut m0 = self.builder.mark_trivia();
                    if let Some(vs) = val_start.take() {
                        let av = self.pos;
                        let pnl = self.collect_ws_nl()?;
                        let p1 = self.builder.mark_trivia();
                        let vnl = self.src()[vs..av].ends_with(b"\n");
                        match self.src().get(self.pos) {
                            Some(b',') => {
                                self.finish_comma_item(m0, p1)?;
                                m0 = self.builder.mark_trivia();
                            }
                            Some(b'}') => {
                                self.builder.finish_node()?;
                                self.names.entries.truncate(es);
                                self.names.arena.truncate(as_);
                                self.close_delim(m0, p1, se, ab, depth, snap)?;
                                stack.pop();
                                continue;
                            }
                            _ if pnl || vnl => {
                                self.builder.finish_node()?;
                            }
                            _ => return Err(EditError::SyntaxError),
                        }
                    }
                    let _ = self.collect_ws_nl()?;
                    let m1 = self.builder.mark_trivia();
                    let c = *self.src().get(self.pos).ok_or(EditError::SyntaxError)?;
                    if c == b'}' {
                        self.names.entries.truncate(es);
                        self.names.arena.truncate(as_);
                        self.close_delim(m0, m1, se, ab, depth, snap)?;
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
                    let ke_entry =
                        self.names
                            .intern_obj_key(self.builder.source_bytes(), ktk, ks, ke)?;
                    if self
                        .find_name(
                            es,
                            idx.as_ref(),
                            ke_entry.bytes(self.src(), &self.names.arena),
                        )
                        .is_some()
                    {
                        return Err(EditError::SyntaxError);
                    }
                    self.push_name(es, idx, ke_entry);
                    let _ = self.collect_ws_nl()?;
                    let ak1 = self.builder.mark_trivia();
                    self.push_tok(ktk, ktf, (ks, ke - ks), (m0, m1, ak1))?;
                    let sp = self.pos;
                    let sep = *self.src().get(sp).ok_or(EditError::SyntaxError)?;
                    if !matches!(sep, b'=' | b':')
                        || (sep == b'=' && matches!(self.src().get(sp + 1), Some(b'=' | b'>')))
                    {
                        return Err(EditError::SyntaxError);
                    }
                    self.pos += 1;
                    let s0 = self.builder.mark_trivia();
                    let _ = self.collect_ws_nl()?;
                    let s1 = self.builder.mark_trivia();
                    self.push_punct(sp, 1, s0, s0, s1)?;
                    *val_start = Some(self.pos);
                    let e0 = self.builder.mark_trivia();
                    let _ = self.start_expr(e0, e0, false, true, depth + 1, &mut stack)?;
                }
            }
        }
        (self.pos >= self.src().len())
            .then_some(())
            .ok_or(EditError::SyntaxError)
    }

    fn scan_obj_key(&mut self, ks: usize, c: u8, d: usize) -> Result<(TK, u8, usize), EditError> {
        let mut pos = self.pos;
        let res = scan_obj_key_raw(
            self.builder.source_bytes(),
            &mut pos,
            ks,
            c,
            d,
            self.limits.max_depth,
            &mut self.rescan_budget,
        );
        self.pos = pos;
        res
    }

    fn start_expr(
        &mut self,
        l0: u32,
        l1: u32,
        se: bool,
        ab: bool,
        d: usize,
        stack: &mut Vec<ParseFrame>,
    ) -> Result<bool, EditError> {
        self.check_depth(d)?;
        let s = self.pos;
        let b = *self.src().get(s).ok_or(EditError::SyntaxError)?;
        if matches!(b, b'[' | b'{') && !looks_like_for(self.src(), s + 1, b) {
            let snap = ExprSnap(s, self.node_count, l0, l1, self.builder.snapshot());
            self.bump()?;
            self.builder
                .start_node(if b == b'[' { SK::ARRAY } else { SK::OBJECT }, NF::FLOW, 0)?;
            self.pos += 1;
            self.collect_inline_tail()?;
            let t1 = self.builder.mark_trivia();
            self.push_punct(s, 1, l0, l1, t1)?;
            stack.push(if b == b'[' {
                ParseFrame::Tuple(se, ab, false, d, snap)
            } else {
                ParseFrame::Object(
                    se,
                    ab,
                    self.names.entries.len(),
                    self.names.arena.len(),
                    None,
                    None,
                    d,
                    snap,
                )
            });
            return Ok(true);
        }
        let (sk, tk, fl, end) = self.scan_leaf_or_expr(s, b, se, d)?;
        self.finish_val_trailing(se, ab)?;
        let t1 = self.builder.mark_trivia();
        self.push_leaf(sk, 0, tk, fl, (s, end - s), (l0, l1, t1))?;
        Ok(false)
    }

    fn scan_leaf_or_expr(
        &mut self,
        s: usize,
        b: u8,
        se: bool,
        d: usize,
    ) -> Result<(SK, TK, u8, usize), EditError> {
        let mut pos = self.pos;
        let res = scan_leaf_or_expr_raw(
            self.builder.source_bytes(),
            &mut pos,
            s,
            b,
            se,
            d,
            self.limits.max_depth,
            &mut self.rescan_budget,
        );
        self.pos = pos;
        res
    }

    fwd! {
        #[inline(always)] fn finish_val_trailing(&mut self, se: bool, ab: bool) -> Result<(), EditError> {
            if let Some(&b) = self.src().get(self.pos) {
                if b == b'\n' { self.builder.push_src_trivia(TrK::Newline, self.pos, 1)?; self.pos += 1; return Ok(()); }
                if !se && matches!(b, b',' | b']' | b'}') { return Ok(()); }
            }
            if se { if !self.collect_stmt_tail(ab)? && self.pos < self.src().len() && !(ab && self.src()[self.pos] == b'}') { return Err(EditError::SyntaxError); } }
            else { self.collect_hws_bc()?; if !matches!(self.src().get(self.pos), Some(b',' | b']' | b'}')) { self.collect_inline_tail()?; } }
            Ok(())
        }
        #[inline(always)] fn scan_lc(&mut self) -> Result<bool, EditError> {
            let src = self.builder.source_bytes();
            let lead = match (src.get(self.pos), src.get(self.pos + 1)) { (Some(b'#'), _) => 1, (Some(b'/'), Some(b'/')) => 2, _ => return Ok(false) };
            let s = self.pos;
            let end = match memchr::memchr(b'\n', &src[s + lead..]) { Some(rel) => { let nl = s + lead + rel; nl - usize::from(nl > s + lead && src[nl - 1] == b'\r') } None => src.len() };
            self.pos = end;
            self.builder.push_src_trivia(TrK::LineComment, s, end - s)?;
            Ok(true)
        }
        #[inline(always)] fn scan_eol(&mut self) -> Result<bool, EditError> { let Some(next) = step_eol_at(self.src(), self.pos) else { return Ok(false); }; self.builder.push_src_trivia(TrK::Newline, self.pos, next - self.pos)?; self.pos = next; Ok(true) }
        #[inline(always)] fn collect_hws_bc(&mut self) -> Result<(), EditError> {
            let mut p = self.pos;
            loop {
                let src = self.builder.source_bytes();
                let Some(&b) = src.get(p) else { self.pos = p; return Ok(()); };
                if b == b' ' || b == b'\t' {
                    let e = skip_run(src, p + 1, b);
                    self.builder.push_src_trivia(if b == b' ' { TrK::Space } else { TrK::Tab }, p, e - p)?;
                    p = e;
                    if b == b' ' && !matches!(self.builder.source_bytes().get(p), Some(b'\t' | b'/')) { self.pos = p; return Ok(()); }
                } else if b == b'/' && src.get(p + 1) == Some(&b'*') {
                    let e = skip_bc(src, p).ok_or(EditError::SyntaxError)?;
                    self.builder.push_src_trivia(TrK::BlockComment, p, e - p)?;
                    p = e;
                } else { self.pos = p; return Ok(()); }
            }
        }
        #[inline(always)] fn collect_inline_tail(&mut self) -> Result<(), EditError> { if self.src().get(self.pos) == Some(&b'\n') { self.builder.push_src_trivia(TrK::Newline, self.pos, 1)?; self.pos += 1; return Ok(()); } self.collect_hws_bc()?; let _ = self.scan_lc()?; let _ = self.scan_eol()?; Ok(()) }
        #[inline(always)] fn collect_stmt_tail(&mut self, ab: bool) -> Result<bool, EditError> { if self.src().get(self.pos) == Some(&b'\n') { self.builder.push_src_trivia(TrK::Newline, self.pos, 1)?; self.pos += 1; return Ok(true); } self.collect_hws_bc()?; let (lc, eol) = (self.scan_lc()?, self.scan_eol()?); Ok((self.pos >= self.src().len()) || lc || eol || (ab && self.src().get(self.pos) == Some(&b'}'))) }
        #[inline(always)] fn collect_ws_nl(&mut self) -> Result<bool, EditError> {
            let (mut nl, mut p) = (false, self.pos);
            loop {
                let src = self.builder.source_bytes();
                let Some(&b) = src.get(p) else { self.pos = p; return Ok(nl); };
                match b {
                    b' ' | b'\t' => { let e = skip_run(src, p + 1, b); self.builder.push_src_trivia(if b == b' ' { TrK::Space } else { TrK::Tab }, p, e - p)?; p = e; if b == b' ' && self.builder.source_bytes().get(p).is_none_or(|&nb| nb > b' ' && nb != b'#' && nb != b'/') { self.pos = p; return Ok(nl); } }
                    b'\n' => { self.builder.push_src_trivia(TrK::Newline, p, 1)?; p += 1; nl = true; }
                    b'\r' if src.get(p + 1) == Some(&b'\n') => { self.builder.push_src_trivia(TrK::Newline, p, 2)?; p += 2; nl = true; }
                    b'#' | b'/' if b == b'#' || src.get(p + 1) == Some(&b'/') => { self.pos = p; let _ = self.scan_lc()?; p = self.pos; nl = true; }
                    b'/' if src.get(p + 1) == Some(&b'*') => { let e = skip_bc(src, p).ok_or(EditError::SyntaxError)?; nl |= src[p..e].contains(&b'\n'); self.builder.push_src_trivia(TrK::BlockComment, p, e - p)?; p = e; }
                    _ => { self.pos = p; return Ok(nl); }
                }
            }
        }
    }

    fn scan_general_expr(&mut self, stop_nl: bool, depth: usize) -> Result<usize, EditError> {
        let mut pos = self.pos;
        let res = scan_general_expr_raw(
            self.builder.source_bytes(),
            &mut pos,
            stop_nl,
            depth,
            self.limits.max_depth,
            &mut self.rescan_budget,
        );
        self.pos = pos;
        res
    }
}

pub(super) fn try_scan_num(src: &[u8], start: usize) -> Result<Option<usize>, EditError> {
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

#[allow(clippy::too_many_arguments)]
pub(super) fn scan_obj_key_raw(
    src: &[u8],
    pos: &mut usize,
    ks: usize,
    c: u8,
    d: usize,
    max_depth: usize,
    budget: &mut usize,
) -> Result<(TK, u8, usize), EditError> {
    let mut is_id = false;
    let max_d = max_depth.saturating_sub(d).saturating_add(1);
    let (ktk, ktf, ke) = if c == b'"' {
        let (e, tpl) = scan_hcl_quoted_budgeted(src, ks, max_d, budget)?;
        *pos = e;
        (
            TK::STRING,
            TF::DOUBLE_QUOTED | if tpl { TF_TEMPLATE } else { 0 },
            e,
        )
    } else if c != b'('
        && let Some(e) = scan_ident_end(src, ks)?
    {
        (*pos, is_id) = (e, true);
        (TK::IDENT, 0, e)
    } else if c.is_ascii_digit() {
        let e = try_scan_num(src, ks)?.ok_or(EditError::SyntaxError)?;
        *pos = e;
        (TK::NUMBER, 0, e)
    } else {
        return Ok((
            TK::SCALAR,
            0,
            scan_general_expr_raw(src, pos, true, d, max_depth, budget)?,
        ));
    };
    if (is_id && src.get(*pos) == Some(&b'(')) || has_expr_cont(src, *pos, true) {
        *pos = ks;
        return Ok((
            TK::SCALAR,
            0,
            scan_general_expr_raw(src, pos, true, d, max_depth, budget)?,
        ));
    }
    Ok((ktk, ktf, ke))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn scan_leaf_or_expr_raw(
    src: &[u8],
    pos: &mut usize,
    s: usize,
    b: u8,
    se: bool,
    d: usize,
    max_depth: usize,
    budget: &mut usize,
) -> Result<(SK, TK, u8, usize), EditError> {
    let max_d = max_depth.saturating_sub(d).saturating_add(1);
    if b == b'"' {
        let (e, tpl) = scan_hcl_quoted_budgeted(src, s, max_d, budget)?;
        if !has_expr_cont(src, e, se) {
            *pos = e;
            return Ok((
                SK::SCALAR,
                TK::STRING,
                TF::DOUBLE_QUOTED | if tpl { TF_TEMPLATE } else { 0 },
                e,
            ));
        }
        let cost = e.saturating_sub(s);
        if cost > *budget {
            return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
        }
        *budget -= cost;
    } else if b == b'<' && src.get(s + 1) == Some(&b'<') {
        let (e, ind, tpl) = scan_hcl_heredoc_budgeted(src, s, max_d, budget)?;
        if !has_expr_cont(src, e, se) {
            *pos = e;
            return Ok((
                SK_HEREDOC,
                TK::SCALAR,
                (if ind { TF_HEREDOC_INDENTED } else { 0 }) | if tpl { TF_TEMPLATE } else { 0 },
                e,
            ));
        }
        let cost = e.saturating_sub(s);
        if cost > *budget {
            return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
        }
        *budget -= cost;
    } else if let Some(e) = scan_ident_end(src, s)? {
        let kw = match &src[s..e] {
            b"true" | b"false" => Some(TK::BOOL),
            b"null" => Some(TK::NULL),
            _ => None,
        };
        if let Some(tk) = kw
            && !has_expr_cont(src, e, se)
        {
            *pos = e;
            return Ok((SK::SCALAR, tk, 0, e));
        }
    } else if (b.is_ascii_digit() || (b == b'-' && src.get(s + 1).is_some_and(u8::is_ascii_digit)))
        && let Some(e) = try_scan_num(src, s)?
        && !has_expr_cont(src, e, se)
    {
        *pos = e;
        return Ok((SK::SCALAR, TK::NUMBER, 0, e));
    }
    Ok((
        SK_EXPR,
        TK::SCALAR,
        0,
        scan_general_expr_raw(src, pos, se, d, max_depth, budget)?,
    ))
}

pub(super) fn scan_general_expr_raw(
    src: &[u8],
    pos: &mut usize,
    stop_nl: bool,
    depth: usize,
    max_depth: usize,
    budget: &mut usize,
) -> Result<usize, EditError> {
    if depth > max_depth {
        return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
    }
    let (start, len) = (*pos, src.len());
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
                *pos,
                last_end,
                expect_op,
                prev_dot,
                prev_lbrack,
                dangling_op,
            ) = (next, next, $eo, $pd, $pl, $do_);
        }};
    }
    while *pos < len {
        let (nested, b) = (!delims.is_empty(), src[*pos]);
        if let Some(nnl) = step_eol_at(src, *pos) {
            if !nested {
                if expect_op {
                    return Err(EditError::SyntaxError);
                }
                let (next, _, ok) = skip_ign_raw(src, *pos);
                if stop_nl || !ok || !starts_bin_or_tern(src, next) {
                    break;
                }
            }
            *pos = nnl;
            continue;
        }
        if b == b'#' || src.get(*pos..*pos + 2) == Some(b"//") {
            if !nested {
                if expect_op {
                    return Err(EditError::SyntaxError);
                }
                break;
            }
            *pos = memchr::memchr(b'\n', &src[*pos..]).map_or(len, |r| *pos + r);
            continue;
        }
        match b {
            b' ' | b'\t' => *pos += 1,
            b'/' if src.get(*pos + 1) == Some(&b'*') => {
                *pos = skip_bc(src, *pos).ok_or(EditError::SyntaxError)?;
            }
            b',' | b']' | b'}' | b')' if !nested => break,
            b',' => adv!(*pos + 1, true, false, false, false),
            b'=' if !nested && !matches!(src.get(*pos + 1), Some(b'=' | b'>')) => {
                break;
            }
            b':' if !nested && !expect_op => {
                if tern_depth > 0 {
                    tern_depth -= 1;
                    adv!(*pos + 1, true, false, false, true);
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
                if depth + delims.len() > max_depth {
                    return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
                }
                adv!(*pos + 1, true, false, b == b'[', false);
            }
            b')' | b']' | b'}' => {
                if dangling_op || delims.pop() != Some(b) {
                    return Err(EditError::SyntaxError);
                }
                adv!(*pos + 1, false, false, false, false);
            }
            b'"' => {
                let max_d = max_depth
                    .saturating_sub(depth + delims.len())
                    .saturating_add(1);
                adv!(
                    scan_hcl_quoted_budgeted(src, *pos, max_d, budget)?.0,
                    false,
                    false,
                    false,
                    false
                );
            }
            b'<' if src.get(*pos + 1) == Some(&b'<') => {
                let max_d = max_depth
                    .saturating_sub(depth + delims.len())
                    .saturating_add(1);
                adv!(
                    scan_hcl_heredoc_budgeted(src, *pos, max_d, budget)?.0,
                    false,
                    false,
                    false,
                    false
                );
            }
            b'*' if prev_dot || prev_lbrack => adv!(*pos + 1, false, false, false, false),
            b'+' | b'-' | b'*' | b'/' | b'%' | b'!' | b'?' | b'&' | b'|' | b'<' | b'>' | b'='
            | b':' => {
                if b == b'?' && !nested {
                    tern_depth += 1;
                }
                let step = match (b, src.get(*pos + 1)) {
                    (b'=', Some(b'=' | b'>'))
                    | (b'!' | b'<' | b'>', Some(b'='))
                    | (b'&', Some(b'&'))
                    | (b'|', Some(b'|')) => 2,
                    _ => 1,
                };
                adv!(*pos + step, true, false, false, true);
            }
            b'.' => {
                let ell = src.get(*pos..*pos + 3) == Some(b"...");
                adv!(*pos + if ell { 3 } else { 1 }, !ell, !ell, false, !ell);
            }
            _ => {
                let end = if let Some(e) = scan_ident_end(src, *pos)? {
                    e
                } else if b.is_ascii_digit() {
                    try_scan_num(src, *pos)?.ok_or(EditError::SyntaxError)?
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
    *pos = last_end;
    Ok(last_end)
}

fwd! {
    #[inline(always)]
    pub(super) fn skip_run(src: &[u8], mut p: usize, b: u8) -> usize {
        for &c in &src[p..] { if c != b { break; } p += 1; }
        p
    }
    pub(super) fn skip_bc(src: &[u8], start: usize) -> Option<usize> {
        let mut i = start + 2;
        while i + 1 < src.len() {
            let rel = memchr::memchr(b'*', &src[i..src.len() - 1])?;
            let p = i + rel;
            if src[p + 1] == b'/' { return Some(p + 2); }
            i = p + 1;
        }
        None
    }
    pub(super) fn skip_ign_raw(src: &[u8], mut p: usize) -> (usize, bool, bool) {
        let mut nl = false;
        while p < src.len() {
            match src[p] {
                b' ' | b'\t' => p += 1,
                b'\n' => { nl = true; p += 1; }
                b'\r' if src.get(p + 1) == Some(&b'\n') => { nl = true; p += 2; }
                b'#' | b'/' if src[p] == b'#' || src.get(p + 1) == Some(&b'/') => {
                    p = memchr::memchr(b'\n', &src[p..]).map_or(src.len(), |r| p + r);
                }
                b'/' if src.get(p + 1) == Some(&b'*') => { let Some(e) = skip_bc(src, p) else { return (src.len(), nl, false); }; nl |= memchr::memchr(b'\n', &src[p..e]).is_some(); p = e; }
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
    #[inline(always)]
    pub(super) fn has_expr_cont(src: &[u8], pos: usize, stop_nl: bool) -> bool {
        let Some(&b) = src.get(pos) else { return false; };
        if matches!(b, b',' | b']' | b'}') || (stop_nl && matches!(b, b'\n' | b'\r' | b'#')) {
            return false;
        }
        if !stop_nl && b == b'\n' {
            let p = skip_run(src, pos + 1, b' ');
            if src.get(p).is_some_and(|&nb| nb.is_ascii_alphabetic() || matches!(nb, b'_' | b'}' | b']' | b'"')) {
                return false;
            }
        }
        let cur = if stop_nl {
            let mut p = pos;
            while p < src.len() {
                match src[p] {
                    b' ' | b'\t' => p += 1,
                    b'\n' | b'\r' | b'#' => return false,
                    b'/' if src.get(p + 1) == Some(&b'/') => return false,
                    b'/' if src.get(p + 1) == Some(&b'*') => {
                        let Some(e) = skip_bc(src, p) else { return false; };
                        if src[p..e].contains(&b'\n') { return false; }
                        p = e;
                    }
                    _ => break,
                }
            }
            p
        } else {
            let (cur, _, ok) = skip_ign_raw(src, pos);
            if !ok { return false; }
            cur
        };
        cur < src.len() && (starts_bin_or_tern(src, cur) || src[cur] == b'[' || (src[cur] == b'.' && src.get(cur..cur + 3) != Some(b"...")))
    }
    #[inline]
    pub(super) fn looks_like_for(src: &[u8], after_open: usize, open_ch: u8) -> bool {
        if !matches!(src.get(after_open), Some(b'f' | b' ' | b'\t' | b'\n' | b'\r' | b'#' | b'/')) {
            return false;
        }
        let (p, _, ok) = skip_ign_raw(src, after_open);
        if !ok || src.get(p..p + 3) != Some(b"for") { return false; }
        let Ok(Some(end)) = scan_ident_end(src, p) else { return false; };
        if end != p + 3 { return false; }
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
