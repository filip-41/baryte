//! Lossless HCL2 Concrete Syntax Tree (CST) parser, zero-CST validator, and surgical scalar
//! fast-edit byte splicer (`no_std + alloc`, `#![forbid(unsafe_code)]`), unified behind a single
//! `HclParser<S: HclParseSink>` engine with an explicit heap container stack.

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::vec;
use alloc::vec::Vec;

use crate::model::cst::driver::{EditStep, ValueSpec};
use crate::model::cst::editor::TextEdit;
use crate::model::cst::helpers::{LINEAR_NAME_LIMIT, NameIndex};
use crate::model::cst::layout::EditError;
use crate::model::cst::source::{SourceBuf, SourceEncoding, SpanRef};
use crate::model::cst::tree::{
    CstBuilder, CstSnapshot, CstTree, TriviaKind as TrK, node_flags as NF, token_flags as TF,
};
use crate::model::cst::{CstLimitError, FormatId, SyntaxKind as SK, TokenKind as TK};

use super::scalar::{
    decode_hcl_string, format_hcl_scalar, is_ident_start_ascii, scan_hcl_heredoc_budgeted,
    scan_hcl_quoted_budgeted, scan_ident_end, step_eol_at,
};
use super::{
    HclLimits, SK_ATTR, SK_BLOCK, SK_BLOCK_SEG, SK_EXPR, SK_HEREDOC, TF_HEREDOC_INDENTED,
    TF_TEMPLATE,
};

const ATTR_TAG: u32 = u32::MAX;
const MAX_FAST_OPS: usize = 64;

/// Result of a zero-CST surgical [`fast_edit`] on HCL2 bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HclFastEdit {
    /// Final normalized UTF-8 document bytes.
    pub bytes: Vec<u8>,
    /// Minimal sorted non-overlapping byte-range edits relative to epoch-0 UTF-8 source.
    pub edits: Vec<TextEdit>,
    /// Original document encoding and BOM state.
    pub encoding: SourceEncoding,
}

macro_rules! fwd { ($($i:item)*) => { $($i)* }; }
fwd! {
    /// Parses an HCL2 document into a lossless [`CstTree`] with default [`HclLimits`].
    pub fn parse_hcl_cst(src: SourceBuf) -> Result<CstTree, EditError> { parse_hcl_cst_with_limits(src, HclLimits::default()) }
    /// Validates raw UTF-8 bytes as HCL2 without allocating a CST.
    pub fn validate(src: &[u8]) -> Result<(), EditError> {
        if src.len() > SpanRef::MAX_LEN {
            return parse_hcl_cst(SourceBuf::from_utf8(src.to_vec())?).map(|_| ());
        }
        core::str::from_utf8(src).map_err(|_| EditError::Limit(CstLimitError::InvalidUtf8))?;
        HclParser::new(ValidateOrSpanSink::new(src, &[]), HclLimits::default()).parse_root()
    }
    #[derive(Clone, Copy)] struct KeyEntry(u32, u32, u32, u8, bool);
    impl KeyEntry {
        #[inline(always)] fn bytes<'a>(self, src: &'a [u8], arena: &'a [u8]) -> &'a [u8] { let base = if self.4 { arena } else { src }; &base[self.0 as usize..self.0 as usize + self.1 as usize] }
    }
    #[derive(Clone, Copy)] struct ExprSnap<Snap: Copy>(usize, usize, u32, u32, Snap);
}

/// Attempts a zero-CST surgical byte-span patch on HCL2 `raw` bytes for static scalar `Set` ops.
pub fn fast_edit(
    raw: &[u8],
    sets: &[(&[EditStep<'_>], &ValueSpec)],
) -> Result<Option<HclFastEdit>, EditError> {
    if sets.is_empty()
        || sets.len() > MAX_FAST_OPS
        || sets.iter().any(|(p, _)| p.is_empty())
        || (0..sets.len()).any(|i| sets[i + 1..].iter().any(|(p, _)| *p == sets[i].0))
    {
        return Ok(None);
    }
    let Some(repls) = sets
        .iter()
        .map(|(_, v)| {
            matches!(
                v,
                ValueSpec::Null
                    | ValueSpec::Bool(_)
                    | ValueSpec::Int(_)
                    | ValueSpec::Float(_)
                    | ValueSpec::String(_)
            )
            .then(|| format_hcl_scalar(v).ok().map(|(_, _, b)| b))
            .flatten()
        })
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    let enc = SourceBuf::detect_encoding(raw);
    let (src_utf8, encoding) = if matches!(enc, SourceEncoding::Utf8 { has_bom: false }) {
        if raw.len() > u32::MAX as usize {
            return Err(EditError::Limit(CstLimitError::SourceTooLarge));
        }
        core::str::from_utf8(raw).map_err(|_| EditError::Limit(CstLimitError::InvalidUtf8))?;
        (Cow::Borrowed(raw), enc)
    } else {
        let sbuf = SourceBuf::from_encoded(raw, enc)?;
        (Cow::Owned(sbuf.as_bytes().to_vec()), sbuf.encoding())
    };
    let src = src_utf8.as_ref();
    if src.len() > SpanRef::MAX_LEN {
        return Ok(None);
    }
    let paths: Vec<&[EditStep<'_>]> = sets.iter().map(|(p, _)| *p).collect();
    let mut parser = HclParser::new(ValidateOrSpanSink::new(src, &paths), HclLimits::default());
    parser.parse_root()?;
    if parser.sink.fallback || parser.sink.spans.iter().any(Option::is_none) {
        return Ok(None);
    }
    let raw_edits = parser
        .sink
        .spans
        .into_iter()
        .zip(repls)
        .map(|(sp, r)| {
            let (s, e) = sp.unwrap();
            (s, e, r)
        })
        .collect();
    Ok(splice_edits(src, raw_edits, encoding))
}

fn splice_edits(
    src: &[u8],
    mut raw: Vec<(usize, usize, Vec<u8>)>,
    encoding: SourceEncoding,
) -> Option<HclFastEdit> {
    raw.sort_by_key(|&(s, _, _)| s);
    if raw.windows(2).any(|w| w[0].1 >= w[1].0) {
        return None;
    }
    let cont = |b: Option<&u8>| b.is_some_and(|&x| (x & 0xC0) == 0x80);
    let (mut edits, mut flen) = (Vec::with_capacity(raw.len()), src.len());
    for (mut s, mut e, mut r) in raw {
        if let Some(orig) = src.get(s..e) {
            let mut pfx = orig.iter().zip(&r).take_while(|(a, b)| a == b).count();
            while pfx > 0 && (cont(orig.get(pfx)) || cont(r.get(pfx))) {
                pfx -= 1;
            }
            (s, _) = (s + pfx, r.drain(..pfx));
            let orig = &src[s..e];
            let mut sfx = orig
                .iter()
                .rev()
                .zip(r.iter().rev())
                .take_while(|(a, b)| a == b)
                .count();
            while sfx > 0 && (cont(orig.get(orig.len() - sfx)) || cont(r.get(r.len() - sfx))) {
                sfx -= 1;
            }
            e -= sfx;
            r.truncate(r.len() - sfx);
        }
        if s != e || !r.is_empty() {
            flen = flen - (e - s) + r.len();
            edits.push(TextEdit {
                start: s,
                end: e,
                replacement: r,
            });
        }
    }
    let (mut bytes, mut cur) = (Vec::with_capacity(flen), 0usize);
    for ed in &edits {
        bytes.extend_from_slice(&src[cur..ed.start]);
        bytes.extend_from_slice(&ed.replacement);
        cur = ed.end;
    }
    bytes.extend_from_slice(&src[cur..]);
    Some(HclFastEdit {
        bytes,
        edits,
        encoding,
    })
}

struct NameTable {
    entries: Vec<KeyEntry>,
    arena: Vec<u8>,
}

impl NameTable {
    fn new() -> Self {
        Self {
            entries: Vec::with_capacity(32),
            arena: Vec::new(),
        }
    }
    #[inline]
    fn find(&self, src: &[u8], start: usize, idx: Option<&NameIndex>, key: &[u8]) -> Option<u32> {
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
    fn push(&mut self, src: &[u8], start: usize, idx: &mut Option<NameIndex>, e: KeyEntry) {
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
    fn push_src(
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
    fn intern_obj_key(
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

type Span = (usize, usize);
type Tr = (u32, u32, u32);
type LabelSpan = (TK, u8, usize, usize, u32, u32);

trait HclParseSink {
    const COLLECT_TRIVIA: bool;
    type Snap: Copy;
    type Body;
    type ValMatch: Copy;
    type Cont;

    fn src(&self) -> &[u8];
    fn mark(&self) -> u32 {
        0
    }
    fn trivia(&mut self, _k: TrK, _s: usize, _n: usize) -> Result<(), EditError> {
        Ok(())
    }
    fn start_root(&mut self) -> Result<Self::Body, EditError>;
    fn finish_eof(&mut self, _p: usize, _tr: Tr) -> Result<(), EditError> {
        Ok(())
    }
    fn finish_node(&mut self) -> Result<(), EditError> {
        Ok(())
    }
    fn close_block(&mut self, _cp: usize, _tr: Tr, _b: Self::Body) -> Result<(), EditError> {
        Ok(())
    }
    fn attr_open(
        &mut self,
        id: Span,
        eq: usize,
        it: Tr,
        et: Tr,
        b: &Self::Body,
    ) -> Result<Self::ValMatch, EditError>;
    fn block_open(
        &mut self,
        id: Span,
        ls: &[LabelSpan],
        op: usize,
        it: Tr,
        ot: Tr,
        b: &Self::Body,
    ) -> Result<Self::Body, EditError>;
    fn tuple_item(&mut self, idx: usize, c: &Self::Cont) -> Result<Self::ValMatch, EditError>;
    #[allow(clippy::too_many_arguments)]
    fn obj_member(
        &mut self,
        key: KeyEntry,
        arena: &[u8],
        kt: (TK, u8, Span),
        sp: usize,
        kt_tr: Tr,
        st: Tr,
        c: &Self::Cont,
    ) -> Result<Self::ValMatch, EditError>;
    fn comma_close(&mut self, _cp: usize, _tr: Tr) -> Result<(), EditError> {
        Ok(())
    }
    fn delim_open(
        &mut self,
        is_obj: bool,
        vm: Self::ValMatch,
    ) -> Result<(Self::Snap, Self::Cont), EditError>;
    fn delim_punct(&mut self, _s: usize, _tr: Tr) -> Result<(), EditError> {
        Ok(())
    }
    fn leaf_val(
        &mut self,
        sk: SK,
        tk: TK,
        fl: u8,
        sp: Span,
        tr: Tr,
        vm: Self::ValMatch,
    ) -> Result<(), EditError>;
    fn delim_close(&mut self, cp: usize, es: usize, tr: Tr, c: Self::Cont)
    -> Result<(), EditError>;
    fn delim_rollback(&mut self, snap: Self::Snap, c: &mut Self::Cont);
    fn delim_expr(&mut self, sp: Span, tr: Tr, c: Self::Cont) -> Result<(), EditError>;
}

struct CstSink {
    builder: CstBuilder,
}

impl CstSink {
    #[inline]
    fn tok(&mut self, tk: TK, tf: u8, (s, n): Span, (a, b, c): Tr) -> Result<(), EditError> {
        self.builder
            .push_token_marked(tk, tf, SpanRef::source(s, n)?, a, b, c)?;
        Ok(())
    }
    #[inline]
    fn punct(&mut self, s: usize, tr: Tr) -> Result<(), EditError> {
        self.tok(TK::PUNCT, 0, (s, 1), tr)
    }
    #[inline]
    fn leaf(
        &mut self,
        nk: SK,
        meta: u32,
        tk: TK,
        tf: u8,
        (s, n): Span,
        tr: Tr,
    ) -> Result<(), EditError> {
        self.builder
            .push_leaf_node_marked(nk, meta, tk, tf, SpanRef::source(s, n)?, tr)?;
        Ok(())
    }
}

impl HclParseSink for CstSink {
    const COLLECT_TRIVIA: bool = true;
    type Snap = CstSnapshot;
    type Body = ();
    type ValMatch = ();
    type Cont = ();

    #[inline(always)]
    fn src(&self) -> &[u8] {
        self.builder.source_bytes()
    }
    #[inline(always)]
    fn mark(&self) -> u32 {
        self.builder.mark_trivia()
    }
    #[inline(always)]
    fn trivia(&mut self, k: TrK, s: usize, n: usize) -> Result<(), EditError> {
        self.builder.push_src_trivia(k, s, n)?;
        Ok(())
    }
    fn start_root(&mut self) -> Result<(), EditError> {
        self.builder.start_node(SK::ROOT, 0, 0)?;
        Ok(())
    }
    fn finish_eof(&mut self, p: usize, tr: Tr) -> Result<(), EditError> {
        self.tok(TK::EOF, 0, (p, 0), tr)?;
        self.builder.finish_node()?;
        Ok(())
    }
    fn finish_node(&mut self) -> Result<(), EditError> {
        self.builder.finish_node()?;
        Ok(())
    }
    fn close_block(&mut self, cp: usize, tr: Tr, (): ()) -> Result<(), EditError> {
        self.punct(cp, tr)?;
        self.finish_node()
    }
    fn attr_open(
        &mut self,
        (s, e): Span,
        eq: usize,
        it: Tr,
        et: Tr,
        (): &(),
    ) -> Result<(), EditError> {
        self.builder.start_node(SK_ATTR, 0, 0)?;
        self.tok(TK::IDENT, 0, (s, e - s), it)?;
        self.punct(eq, et)
    }
    fn block_open(
        &mut self,
        (s, e): Span,
        ls: &[LabelSpan],
        op: usize,
        it: Tr,
        ot: Tr,
        (): &(),
    ) -> Result<(), EditError> {
        self.builder.start_node(SK_BLOCK, 0, 0)?;
        if ls.is_empty() {
            self.tok(TK::IDENT, 0, (s, e - s), it)?;
        } else {
            self.leaf(SK_BLOCK_SEG, 0, TK::IDENT, 0, (s, e - s), it)?;
            for (li, &(tk, tf, ls_, ll, a, b)) in ls.iter().enumerate() {
                self.leaf(SK_BLOCK_SEG, (li + 1) as u32, tk, tf, (ls_, ll), (a, a, b))?;
            }
        }
        self.punct(op, ot)
    }
    fn tuple_item(&mut self, _: usize, (): &()) -> Result<(), EditError> {
        self.builder.start_node(SK::ITEM, NF::FLOW, 0)?;
        Ok(())
    }
    fn obj_member(
        &mut self,
        _: KeyEntry,
        _: &[u8],
        (ktk, ktf, (ks, ke)): (TK, u8, Span),
        sp: usize,
        kt: Tr,
        st: Tr,
        (): &(),
    ) -> Result<(), EditError> {
        self.builder.start_node(SK::MEMBER, NF::FLOW, 0)?;
        self.tok(ktk, ktf, (ks, ke - ks), kt)?;
        self.punct(sp, st)
    }
    fn comma_close(&mut self, cp: usize, tr: Tr) -> Result<(), EditError> {
        self.punct(cp, tr)?;
        self.finish_node()
    }
    fn delim_open(&mut self, is_obj: bool, (): ()) -> Result<(CstSnapshot, ()), EditError> {
        let snap = self.builder.snapshot();
        self.builder
            .start_node(if is_obj { SK::OBJECT } else { SK::ARRAY }, NF::FLOW, 0)?;
        Ok((snap, ()))
    }
    fn delim_punct(&mut self, s: usize, tr: Tr) -> Result<(), EditError> {
        self.punct(s, tr)
    }
    fn leaf_val(
        &mut self,
        sk: SK,
        tk: TK,
        fl: u8,
        (s, e): Span,
        tr: Tr,
        (): (),
    ) -> Result<(), EditError> {
        self.leaf(sk, 0, tk, fl, (s, e - s), tr)
    }
    fn delim_close(&mut self, cp: usize, _: usize, tr: Tr, (): ()) -> Result<(), EditError> {
        self.punct(cp, tr)?;
        self.finish_node()
    }
    fn delim_rollback(&mut self, snap: CstSnapshot, (): &mut ()) {
        self.builder.rollback(snap);
    }
    fn delim_expr(&mut self, (s, e): Span, tr: Tr, (): ()) -> Result<(), EditError> {
        self.leaf(SK_EXPR, 0, TK::SCALAR, 0, (s, e - s), tr)
    }
}

struct ValidateOrSpanSink<'a> {
    src: &'a [u8],
    paths: &'a [&'a [EditStep<'a>]],
    op_step: [u16; MAX_FAST_OPS],
    block_occ: [usize; MAX_FAST_OPS],
    spans: Vec<Option<Span>>,
    fallback: bool,
}

impl<'a> ValidateOrSpanSink<'a> {
    fn new(src: &'a [u8], paths: &'a [&'a [EditStep<'a>]]) -> Self {
        Self {
            src,
            paths,
            op_step: [0; MAX_FAST_OPS],
            block_occ: [0; MAX_FAST_OPS],
            spans: vec![None; paths.len()],
            fallback: false,
        }
    }
    #[inline]
    fn match_step(&self, mut mask: u64, key: Option<&[u8]>, idx: usize) -> (u64, u64) {
        let (mut tm, mut dm) = (0u64, 0u64);
        while mask != 0 {
            let oi = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let st = self.op_step[oi] as usize;
            let hit = match (key, self.paths[oi].get(st)) {
                (Some(kb), Some(EditStep::Key(k))) => k.as_bytes() == kb,
                (None, Some(EditStep::Index(i))) => *i == idx,
                _ => false,
            };
            if hit {
                if st + 1 == self.paths[oi].len() {
                    tm |= 1u64 << oi;
                } else {
                    dm |= 1u64 << oi;
                }
            }
        }
        (tm, dm)
    }
    #[inline]
    fn set_spans(&mut self, mut mask: u64, val: Option<Span>) {
        while mask != 0 {
            let oi = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            self.spans[oi] = val;
        }
    }
    fn close_cont(&mut self, sp: Span, (tm, _, saved): (u64, u64, Vec<(u8, u16)>)) {
        if tm != 0 {
            self.set_spans(tm, Some(sp));
        }
        for (oi, st) in saved {
            self.op_step[oi as usize] = st;
        }
    }
}

#[inline]
fn label_eq(src: &[u8], quoted: bool, ls: usize, le: usize, want: &str) -> Result<bool, EditError> {
    if !quoted {
        return Ok(&src[ls..le] == want.as_bytes());
    }
    let body = &src[ls + 1..le - 1];
    if memchr::memchr3(b'\\', b'$', b'%', body).is_none() {
        return Ok(body == want.as_bytes());
    }
    Ok(decode_hcl_string(&src[ls..le])?.as_bytes() == want.as_bytes())
}

impl HclParseSink for ValidateOrSpanSink<'_> {
    const COLLECT_TRIVIA: bool = false;
    type Snap = ();
    type Body = (u64, Vec<(u8, u16, usize)>);
    type ValMatch = (u64, u64);
    type Cont = (u64, u64, Vec<(u8, u16)>);

    #[inline(always)]
    fn src(&self) -> &[u8] {
        self.src
    }
    fn start_root(&mut self) -> Result<Self::Body, EditError> {
        let act = if self.paths.len() == MAX_FAST_OPS {
            u64::MAX
        } else {
            (1u64 << self.paths.len()) - 1
        };
        Ok((act, Vec::new()))
    }
    fn close_block(&mut self, _: usize, _: Tr, (_, saved): Self::Body) -> Result<(), EditError> {
        for (oi, st, occ) in saved {
            (self.op_step[oi as usize], self.block_occ[oi as usize]) = (st, occ);
        }
        Ok(())
    }
    fn attr_open(
        &mut self,
        (s, e): Span,
        _: usize,
        _: Tr,
        _: Tr,
        &(act, _): &Self::Body,
    ) -> Result<Self::ValMatch, EditError> {
        Ok(if act != 0 {
            self.match_step(act, Some(&self.src[s..e]), 0)
        } else {
            (0, 0)
        })
    }
    fn block_open(
        &mut self,
        (s, e): Span,
        ls: &[LabelSpan],
        _: usize,
        _: Tr,
        _: Tr,
        &(mut m, _): &Self::Body,
    ) -> Result<Self::Body, EditError> {
        if m == 0 {
            return Ok((0, Vec::new()));
        }
        let (btype, arity, mut c_act, mut c_sv) = (&self.src[s..e], ls.len(), 0u64, Vec::new());
        while m != 0 {
            let oi = m.trailing_zeros() as usize;
            m &= m - 1;
            let (st, path) = (self.op_step[oi] as usize, self.paths[oi]);
            if !matches!(path.get(st), Some(EditStep::Key(k)) if k.as_bytes() == btype) {
                continue;
            }
            let mut ok = true;
            for (j, &(tk, _, l_s, l_n, _, _)) in ls.iter().take(path.len() - (st + 1)).enumerate() {
                if !matches!(path[st + 1 + j], EditStep::Key(w) if label_eq(self.src, tk == TK::STRING, l_s, l_s + l_n, w)?)
                {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            let next = st + 1 + arity;
            if next >= path.len() {
                self.fallback = true;
            } else if let EditStep::Index(want) = path[next] {
                let occ = self.block_occ[oi];
                self.block_occ[oi] = occ + 1;
                if occ == want {
                    if next + 1 == path.len() {
                        self.fallback = true;
                    } else {
                        c_act |= 1u64 << oi;
                        c_sv.push((oi as u8, st as u16, occ + 1));
                        (self.op_step[oi], self.block_occ[oi]) = ((next + 1) as u16, 0);
                    }
                }
            } else if self.block_occ[oi] == 0 {
                c_act |= 1u64 << oi;
                c_sv.push((oi as u8, st as u16, 1));
                (self.op_step[oi], self.block_occ[oi]) = (next as u16, 0);
            }
        }
        Ok((c_act, c_sv))
    }
    fn tuple_item(
        &mut self,
        idx: usize,
        &(_, dm, _): &Self::Cont,
    ) -> Result<Self::ValMatch, EditError> {
        Ok(if dm != 0 {
            self.match_step(dm, None, idx)
        } else {
            (0, 0)
        })
    }
    fn obj_member(
        &mut self,
        key: KeyEntry,
        arena: &[u8],
        _: (TK, u8, Span),
        _: usize,
        _: Tr,
        _: Tr,
        &(_, dm, _): &Self::Cont,
    ) -> Result<Self::ValMatch, EditError> {
        Ok(if dm != 0 {
            self.match_step(dm, Some(key.bytes(self.src, arena)), 0)
        } else {
            (0, 0)
        })
    }
    fn delim_open(
        &mut self,
        _: bool,
        (tm, dm): Self::ValMatch,
    ) -> Result<((), Self::Cont), EditError> {
        let (mut sv, mut m) = (Vec::new(), dm);
        while m != 0 {
            let oi = m.trailing_zeros() as usize;
            m &= m - 1;
            sv.push((oi as u8, self.op_step[oi]));
            self.op_step[oi] += 1;
        }
        Ok(((), (tm, dm, sv)))
    }
    fn leaf_val(
        &mut self,
        _: SK,
        _: TK,
        _: u8,
        sp: Span,
        _: Tr,
        (tm, _): Self::ValMatch,
    ) -> Result<(), EditError> {
        if tm != 0 {
            self.set_spans(tm, Some(sp));
        }
        Ok(())
    }
    fn delim_close(&mut self, cp: usize, es: usize, _: Tr, c: Self::Cont) -> Result<(), EditError> {
        self.close_cont((es, cp + 1), c);
        Ok(())
    }
    fn delim_rollback(&mut self, (): (), (_, dm, _): &mut Self::Cont) {
        if *dm != 0 {
            self.set_spans(*dm, None);
        }
    }
    fn delim_expr(&mut self, sp: Span, _: Tr, c: Self::Cont) -> Result<(), EditError> {
        self.close_cont(sp, c);
        Ok(())
    }
}

/// Parses an HCL2 document into a lossless [`CstTree`] enforcing `limits`.
pub fn parse_hcl_cst_with_limits(src: SourceBuf, limits: HclLimits) -> Result<CstTree, EditError> {
    let mut p = HclParser::new(
        CstSink {
            builder: CstBuilder::new(FormatId::Hcl, src),
        },
        limits,
    );
    p.parse_root()?;
    Ok(p.sink.builder.finish()?)
}

enum ParseFrame<S: HclParseSink> {
    Body(bool, usize, Option<NameIndex>, bool, usize, S::Body),
    Tuple(bool, bool, bool, usize, usize, ExprSnap<S::Snap>, S::Cont),
    Object(
        bool,
        bool,
        usize,
        usize,
        Option<NameIndex>,
        Option<usize>,
        usize,
        ExprSnap<S::Snap>,
        S::Cont,
    ),
}

struct HclParser<S: HclParseSink> {
    sink: S,
    pos: usize,
    limits: HclLimits,
    node_count: usize,
    rescan_budget: usize,
    labels: Vec<LabelSpan>,
    names: NameTable,
}

impl<S: HclParseSink> HclParser<S> {
    fn new(sink: S, limits: HclLimits) -> Self {
        let rescan_budget = sink.src().len().saturating_mul(4).max(64 * 1024);
        Self {
            sink,
            pos: 0,
            limits,
            node_count: 0,
            rescan_budget,
            labels: Vec::new(),
            names: NameTable::new(),
        }
    }

    fwd! {
        #[inline] fn src(&self) -> &[u8] { self.sink.src() }
        #[inline] fn bump(&mut self) -> Result<(), EditError> { self.node_count += 1; if self.limits.max_nodes > 0 && self.node_count > self.limits.max_nodes { return Err(EditError::Limit(CstLimitError::NodeLimitExceeded)); } Ok(()) }
        #[inline] fn check_depth(&self, d: usize) -> Result<(), EditError> { if d > self.limits.max_depth { return Err(EditError::Limit(CstLimitError::NodeLimitExceeded)); } Ok(()) }
        #[inline] fn find_name(&self, start: usize, idx: Option<&NameIndex>, key: &[u8]) -> Option<u32> { self.names.find(self.sink.src(), start, idx, key) }
        #[inline] fn push_name(&mut self, start: usize, idx: &mut Option<NameIndex>, e: KeyEntry) { self.names.push(self.sink.src(), start, idx, e); }
        #[inline] fn push_src_name(&mut self, start: usize, idx: &mut Option<NameIndex>, s: usize, e: usize, tag: u32) { self.names.push_src(self.sink.src(), start, idx, s, e, tag); }
        #[inline] fn charge_rescan(&mut self, bytes: usize) -> Result<(), EditError> { if bytes > self.rescan_budget { return Err(EditError::Limit(CstLimitError::NodeLimitExceeded)); } self.rescan_budget -= bytes; Ok(()) }
        #[inline] fn scan_quoted_at(&mut self, s: usize, d: usize) -> Result<(usize, bool), EditError> { let max_d = self.limits.max_depth.saturating_sub(d).saturating_add(1); scan_hcl_quoted_budgeted(self.sink.src(), s, max_d, &mut self.rescan_budget) }
        #[cold] fn rollback_to_expr(&mut self, ExprSnap(sp, nc, l0, l1, bsnap): ExprSnap<S::Snap>, mut cont: S::Cont, se: bool, ab: bool, depth: usize) -> Result<(), EditError> {
            self.sink.delim_rollback(bsnap, &mut cont);
            (self.pos, self.node_count) = (sp, nc);
            let end = self.scan_general_expr(se, depth)?;
            self.charge_rescan(end.saturating_sub(sp))?;
            self.finish_val_trailing(se, ab)?;
            let t1 = self.sink.mark();
            self.sink.delim_expr((sp, end), (l0, l1, t1), cont)
        }
        #[allow(clippy::too_many_arguments)]
        fn close_delim(&mut self, l0: u32, l1: u32, se: bool, ab: bool, depth: usize, snap: ExprSnap<S::Snap>, cont: S::Cont) -> Result<(), EditError> {
            let cp = self.pos;
            if has_expr_cont(self.src(), cp + 1, se) { return self.rollback_to_expr(snap, cont, se, ab, depth); }
            self.pos = cp + 1;
            self.finish_val_trailing(se, ab)?;
            let t1 = self.sink.mark();
            self.sink.delim_close(cp, snap.0, (l0, l1, t1), cont)
        }
        fn finish_comma_item(&mut self, p0: u32, p1: u32) -> Result<(), EditError> {
            let cp = self.pos;
            self.pos += 1;
            self.collect_inline_tail()?;
            let t1 = self.sink.mark();
            self.sink.comma_close(cp, (p0, p1, t1))
        }
    }

    fn parse_root(&mut self) -> Result<(), EditError> {
        let root_state = self.sink.start_root()?;
        let mut has_bom = false;
        if self.src().starts_with(&[0xEF, 0xBB, 0xBF]) {
            if S::COLLECT_TRIVIA {
                self.sink.trivia(TrK::Other, 0, 3)?;
            }
            self.pos = 3;
            has_bom = true;
        }
        let mut stack = vec![ParseFrame::Body(false, 0, None, false, 0, root_state)];
        while !stack.is_empty() {
            let (frame_idx, parent_in_blk) = (stack.len() - 1, stack.len() >= 3);
            match stack.last_mut().unwrap() {
                ParseFrame::Body(in_blk, estart, idx, after_attr, body_depth, bstate) => {
                    if *after_attr {
                        *after_attr = false;
                        self.sink.finish_node()?;
                    }
                    let (ib, es, depth) = (*in_blk, *estart, *body_depth);
                    let l0 = if has_bom {
                        has_bom = false;
                        0
                    } else {
                        self.sink.mark()
                    };
                    let _ = self.collect_ws_nl()?;
                    let l1 = self.sink.mark();
                    if self.pos >= self.src().len() {
                        if ib {
                            return Err(EditError::SyntaxError);
                        }
                        self.sink.finish_eof(self.pos, (l0, l1, l1))?;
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
                        let t1 = self.sink.mark();
                        let Some(ParseFrame::Body(_, _, _, _, _, bs)) = stack.pop() else {
                            unreachable!()
                        };
                        self.sink.close_block(cp, (l0, l1, t1), bs)?;
                        self.names.entries.truncate(es);
                        continue;
                    }
                    let start = self.pos;
                    let ie = scan_ident_end(self.src(), start)?.ok_or(EditError::SyntaxError)?;
                    self.pos = ie;
                    self.collect_hws_bc()?;
                    let aid1 = self.sink.mark();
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
                        let eq = self.pos;
                        self.pos += 1;
                        let eq0 = self.sink.mark();
                        self.collect_hws_bc()?;
                        let eq1 = self.sink.mark();
                        let vm = self.sink.attr_open(
                            (start, ie),
                            eq,
                            (l0, l1, aid1),
                            (eq0, eq0, eq1),
                            bstate,
                        )?;
                        let e0 = self.sink.mark();
                        if self.start_expr(e0, e0, true, ib, depth + 1, vm, &mut stack)? {
                            if let ParseFrame::Body(_, _, _, aa, _, _) = &mut stack[frame_idx] {
                                *aa = true;
                            }
                        } else {
                            self.sink.finish_node()?;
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
                            let al0 = self.sink.mark();
                            self.collect_hws_bc()?;
                            let al1 = self.sink.mark();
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
                        let op = self.pos;
                        self.pos += 1;
                        let o0 = self.sink.mark();
                        let _ = self.collect_stmt_tail(true)?;
                        let o1 = self.sink.mark();
                        let child_state = self.sink.block_open(
                            (start, ie),
                            &self.labels,
                            op,
                            (l0, l1, aid1),
                            (o0, o0, o1),
                            bstate,
                        )?;
                        stack.push(ParseFrame::Body(
                            true,
                            self.names.entries.len(),
                            None,
                            false,
                            next_depth,
                            child_state,
                        ));
                    }
                }
                ParseFrame::Tuple(se, ab, after_item, tup_depth, item_i, snap, cstate) => {
                    let (se, ab, depth, snap) = (*se, *ab, *tup_depth, *snap);
                    if *after_item {
                        *after_item = false;
                        let p0 = self.sink.mark();
                        let _ = self.collect_ws_nl()?;
                        let p1 = self.sink.mark();
                        match self.src().get(self.pos) {
                            Some(b',') => self.finish_comma_item(p0, p1)?,
                            Some(b']') => {
                                self.sink.finish_node()?;
                                let Some(ParseFrame::Tuple(_, _, _, _, _, _, cs)) = stack.pop()
                                else {
                                    unreachable!()
                                };
                                self.close_delim(p0, p1, se, ab, depth, snap, cs)?;
                                continue;
                            }
                            _ => return Err(EditError::SyntaxError),
                        }
                    }
                    let i0 = self.sink.mark();
                    let _ = self.collect_ws_nl()?;
                    let i1 = self.sink.mark();
                    match *self.src().get(self.pos).ok_or(EditError::SyntaxError)? {
                        b']' => {
                            let Some(ParseFrame::Tuple(_, _, _, _, _, _, cs)) = stack.pop() else {
                                unreachable!()
                            };
                            self.close_delim(i0, i1, se, ab, depth, snap, cs)?;
                        }
                        b',' => return Err(EditError::SyntaxError),
                        _ => {
                            self.bump()?;
                            let idx = *item_i;
                            (*item_i, *after_item) = (idx + 1, true);
                            let vm = self.sink.tuple_item(idx, cstate)?;
                            let _ =
                                self.start_expr(i0, i1, false, false, depth + 1, vm, &mut stack)?;
                        }
                    }
                }
                ParseFrame::Object(
                    se,
                    ab,
                    estart,
                    astart,
                    idx,
                    val_start,
                    obj_depth,
                    snap,
                    cstate,
                ) => {
                    let (se, ab, es, as_, depth, snap) =
                        (*se, *ab, *estart, *astart, *obj_depth, *snap);
                    let mut m0 = self.sink.mark();
                    if let Some(vs) = val_start.take() {
                        let av = self.pos;
                        let pnl = self.collect_ws_nl()?;
                        let p1 = self.sink.mark();
                        let vnl = self.src()[vs..av].ends_with(b"\n");
                        match self.src().get(self.pos) {
                            Some(b',') => {
                                self.finish_comma_item(m0, p1)?;
                                m0 = self.sink.mark();
                            }
                            Some(b'}') => {
                                self.sink.finish_node()?;
                                self.names.entries.truncate(es);
                                self.names.arena.truncate(as_);
                                let Some(ParseFrame::Object(_, _, _, _, _, _, _, _, cs)) =
                                    stack.pop()
                                else {
                                    unreachable!()
                                };
                                self.close_delim(m0, p1, se, ab, depth, snap, cs)?;
                                continue;
                            }
                            _ if pnl || vnl => self.sink.finish_node()?,
                            _ => return Err(EditError::SyntaxError),
                        }
                    }
                    let _ = self.collect_ws_nl()?;
                    let m1 = self.sink.mark();
                    let c = *self.src().get(self.pos).ok_or(EditError::SyntaxError)?;
                    if c == b'}' {
                        self.names.entries.truncate(es);
                        self.names.arena.truncate(as_);
                        let Some(ParseFrame::Object(_, _, _, _, _, _, _, _, cs)) = stack.pop()
                        else {
                            unreachable!()
                        };
                        self.close_delim(m0, m1, se, ab, depth, snap, cs)?;
                        continue;
                    }
                    if c == b',' {
                        return Err(EditError::SyntaxError);
                    }
                    self.bump()?;
                    let ks = self.pos;
                    let (ktk, ktf, ke) = self.scan_obj_key(ks, c, depth + 1)?;
                    let ke_entry = self.names.intern_obj_key(self.sink.src(), ktk, ks, ke)?;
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
                    let ak1 = self.sink.mark();
                    let sp = self.pos;
                    let sep = *self.src().get(sp).ok_or(EditError::SyntaxError)?;
                    if !matches!(sep, b'=' | b':')
                        || (sep == b'=' && matches!(self.src().get(sp + 1), Some(b'=' | b'>')))
                    {
                        return Err(EditError::SyntaxError);
                    }
                    self.pos += 1;
                    let s0 = self.sink.mark();
                    let _ = self.collect_ws_nl()?;
                    let s1 = self.sink.mark();
                    let vm = self.sink.obj_member(
                        ke_entry,
                        &self.names.arena,
                        (ktk, ktf, (ks, ke)),
                        sp,
                        (m0, m1, ak1),
                        (s0, s0, s1),
                        cstate,
                    )?;
                    *val_start = Some(self.pos);
                    let e0 = self.sink.mark();
                    let _ = self.start_expr(e0, e0, false, true, depth + 1, vm, &mut stack)?;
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
            self.sink.src(),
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

    #[allow(clippy::too_many_arguments)]
    fn start_expr(
        &mut self,
        l0: u32,
        l1: u32,
        se: bool,
        ab: bool,
        d: usize,
        vm: S::ValMatch,
        stack: &mut Vec<ParseFrame<S>>,
    ) -> Result<bool, EditError> {
        self.check_depth(d)?;
        let s = self.pos;
        let b = *self.src().get(s).ok_or(EditError::SyntaxError)?;
        if matches!(b, b'[' | b'{') && !looks_like_for(self.src(), s + 1, b) {
            let is_obj = b == b'{';
            let saved_nc = self.node_count;
            let (bsnap, cstate) = self.sink.delim_open(is_obj, vm)?;
            let snap = ExprSnap(s, saved_nc, l0, l1, bsnap);
            self.bump()?;
            self.pos += 1;
            self.collect_inline_tail()?;
            let t1 = self.sink.mark();
            self.sink.delim_punct(s, (l0, l1, t1))?;
            stack.push(if !is_obj {
                ParseFrame::Tuple(se, ab, false, d, 0, snap, cstate)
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
                    cstate,
                )
            });
            return Ok(true);
        }
        let (sk, tk, fl, end) = self.scan_leaf_or_expr(s, b, se, d)?;
        self.finish_val_trailing(se, ab)?;
        let t1 = self.sink.mark();
        self.sink.leaf_val(sk, tk, fl, (s, end), (l0, l1, t1), vm)?;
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
            self.sink.src(),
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
                if b == b'\n' {
                    if S::COLLECT_TRIVIA { self.sink.trivia(TrK::Newline, self.pos, 1)?; }
                    self.pos += 1;
                    return Ok(());
                }
                if !se && matches!(b, b',' | b']' | b'}') { return Ok(()); }
            }
            if se {
                if !self.collect_stmt_tail(ab)? && self.pos < self.src().len() && !(ab && self.src()[self.pos] == b'}') {
                    return Err(EditError::SyntaxError);
                }
            } else {
                self.collect_hws_bc()?;
                if !matches!(self.src().get(self.pos), Some(b',' | b']' | b'}')) { self.collect_inline_tail()?; }
            }
            Ok(())
        }
        #[inline(always)] fn scan_lc(&mut self) -> Result<bool, EditError> {
            let src = self.sink.src();
            let lead = match (src.get(self.pos), src.get(self.pos + 1)) { (Some(b'#'), _) => 1, (Some(b'/'), Some(b'/')) => 2, _ => return Ok(false) };
            let s = self.pos;
            let end = match memchr::memchr(b'\n', &src[s + lead..]) { Some(rel) => { let nl = s + lead + rel; nl - usize::from(nl > s + lead && src[nl - 1] == b'\r') } None => src.len() };
            self.pos = end;
            if S::COLLECT_TRIVIA { self.sink.trivia(TrK::LineComment, s, end - s)?; }
            Ok(true)
        }
        #[inline(always)] fn scan_eol(&mut self) -> Result<bool, EditError> {
            let Some(next) = step_eol_at(self.src(), self.pos) else { return Ok(false); };
            if S::COLLECT_TRIVIA { self.sink.trivia(TrK::Newline, self.pos, next - self.pos)?; }
            self.pos = next;
            Ok(true)
        }
        #[inline(always)] fn collect_hws_bc(&mut self) -> Result<(), EditError> {
            let mut p = self.pos;
            loop {
                let src = self.sink.src();
                let Some(&b) = src.get(p) else { self.pos = p; return Ok(()); };
                if b == b' ' || b == b'\t' {
                    let e = skip_run(src, p + 1, b);
                    if S::COLLECT_TRIVIA { self.sink.trivia(if b == b' ' { TrK::Space } else { TrK::Tab }, p, e - p)?; }
                    p = e;
                    if b == b' ' && !matches!(self.sink.src().get(p), Some(b'\t' | b'/')) { self.pos = p; return Ok(()); }
                } else if b == b'/' && src.get(p + 1) == Some(&b'*') {
                    let e = skip_bc(src, p).ok_or(EditError::SyntaxError)?;
                    if S::COLLECT_TRIVIA { self.sink.trivia(TrK::BlockComment, p, e - p)?; }
                    p = e;
                } else { self.pos = p; return Ok(()); }
            }
        }
        #[inline(always)] fn collect_inline_tail(&mut self) -> Result<(), EditError> {
            if self.src().get(self.pos) == Some(&b'\n') {
                if S::COLLECT_TRIVIA { self.sink.trivia(TrK::Newline, self.pos, 1)?; }
                self.pos += 1;
                return Ok(());
            }
            self.collect_hws_bc()?;
            let _ = self.scan_lc()?;
            let _ = self.scan_eol()?;
            Ok(())
        }
        #[inline(always)] fn collect_stmt_tail(&mut self, ab: bool) -> Result<bool, EditError> {
            if self.src().get(self.pos) == Some(&b'\n') {
                if S::COLLECT_TRIVIA { self.sink.trivia(TrK::Newline, self.pos, 1)?; }
                self.pos += 1;
                return Ok(true);
            }
            self.collect_hws_bc()?;
            let (lc, eol) = (self.scan_lc()?, self.scan_eol()?);
            Ok((self.pos >= self.src().len()) || lc || eol || (ab && self.src().get(self.pos) == Some(&b'}')))
        }
        #[inline(always)] fn collect_ws_nl(&mut self) -> Result<bool, EditError> {
            let (mut nl, mut p) = (false, self.pos);
            loop {
                let src = self.sink.src();
                let Some(&b) = src.get(p) else { self.pos = p; return Ok(nl); };
                match b {
                    b' ' | b'\t' => {
                        let e = skip_run(src, p + 1, b);
                        if S::COLLECT_TRIVIA { self.sink.trivia(if b == b' ' { TrK::Space } else { TrK::Tab }, p, e - p)?; }
                        p = e;
                        if b == b' ' && self.sink.src().get(p).is_none_or(|&nb| nb > b' ' && nb != b'#' && nb != b'/') { self.pos = p; return Ok(nl); }
                    }
                    b'\n' => { if S::COLLECT_TRIVIA { self.sink.trivia(TrK::Newline, p, 1)?; } p += 1; nl = true; }
                    b'\r' if src.get(p + 1) == Some(&b'\n') => { if S::COLLECT_TRIVIA { self.sink.trivia(TrK::Newline, p, 2)?; } p += 2; nl = true; }
                    b'#' | b'/' if b == b'#' || src.get(p + 1) == Some(&b'/') => { self.pos = p; let _ = self.scan_lc()?; p = self.pos; nl = true; }
                    b'/' if src.get(p + 1) == Some(&b'*') => {
                        let e = skip_bc(src, p).ok_or(EditError::SyntaxError)?;
                        nl |= memchr::memchr(b'\n', &src[p..e]).is_some();
                        if S::COLLECT_TRIVIA { self.sink.trivia(TrK::BlockComment, p, e - p)?; }
                        p = e;
                    }
                    _ => { self.pos = p; return Ok(nl); }
                }
            }
        }
    }

    fn scan_general_expr(&mut self, stop_nl: bool, depth: usize) -> Result<usize, EditError> {
        let mut pos = self.pos;
        let res = scan_general_expr_raw(
            self.sink.src(),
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
fn scan_obj_key_raw(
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
fn scan_leaf_or_expr_raw(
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

fn scan_general_expr_raw(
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
    fn skip_run(src: &[u8], mut p: usize, b: u8) -> usize {
        for &c in &src[p..] { if c != b { break; } p += 1; }
        p
    }
    fn skip_bc(src: &[u8], start: usize) -> Option<usize> {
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
    fn has_expr_cont(src: &[u8], pos: usize, stop_nl: bool) -> bool {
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
    fn looks_like_for(src: &[u8], after_open: usize, open_ch: u8) -> bool {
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
