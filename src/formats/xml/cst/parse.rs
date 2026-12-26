//! Iterative dual-mode XML 1.0 + Namespaces parser (`XmlModePolicy`) driving either lossless
//! [`CstTree`] construction (`CstPolicy`) or zero-CST [`crate::model::TreeTape`] emission
//! (`TapePolicy`), plus SWAR/SIMD-friendly lexical scanners.

#![forbid(unsafe_code)]

use alloc::collections::BTreeSet;
use alloc::vec::Vec;

use super::ns::NsScopeStack;
use super::{MAX_XML_DEPTH, decode_xml_into, decode_xml_ref, is_xml_char, is_xml_ws};
use crate::model::cst::helpers::eol_len;
use crate::model::cst::layout::EditError as EE;
use crate::model::cst::source::{SourceBuf, SourceEncoding, SpanRef};
use crate::model::cst::tree::{
    CstBuilder, CstTree, TriviaKind as TrK, TriviaPiece, node_flags as NF, token_flags as TF,
};
use crate::model::cst::{CstLimitError, FormatId, SyntaxKind as SK, TokenKind as TK};

pub(crate) const F_N_ASC: u8 = 1;
pub(crate) const F_N_COL: u8 = 2;
pub(crate) const F_V_ASC: u8 = 4;
pub(crate) const F_IN_BUF: u8 = 8;

pub(crate) type Span = (usize, usize);
pub(crate) type OpenFrame<E> = (Span, bool, E);
pub(crate) type ParsedAttr<E> = (Span, Span, u8, E);

pub(crate) struct TagHead {
    pub(crate) lt: usize,
    pub(crate) name: Span,
    pub(crate) close: usize,
    pub(crate) flags: u8, // bit0=tag_asc, bit1=is_empty, bit2=any_xmlns, bit3=any_col, bit4=elem_pres, bit5=pres_after
}
impl TagHead {
    #[inline(always)]
    pub(crate) const fn bit(&self, mask: u8) -> bool {
        (self.flags & mask) != 0
    }
}
pub(crate) const TH_ASC: u8 = 1;
pub(crate) const TH_EMPTY: u8 = 2;
pub(crate) const TH_XMLNS: u8 = 4;
pub(crate) const TH_COL: u8 = 8;
pub(crate) const TH_EPRES: u8 = 16;
pub(crate) const TH_APRES: u8 = 32;

pub(crate) enum DocEv {
    Start(bool),
    Decl(usize, usize),
    NoDecl,
    End(usize),
    Ws,
    Comment(usize, usize),
    Pi(usize, usize, usize, usize, bool, bool),
}

pub(crate) enum TrailEv {
    Lf(usize),
    Mark,
    Trunc(usize),
    Hws,
    Nl(usize, usize),
    Comment(usize, usize),
    Finish(usize),
}

pub(crate) enum ContEv {
    Ws(usize),
    Text(usize, usize, bool, bool, bool),
    Break,
    Cdata(usize, usize),
}

pub(crate) struct ParseCtx<P: XmlModePolicy> {
    pub(crate) pos: usize,
    pub(crate) ns: NsScopeStack,
    pub(crate) frames: Vec<OpenFrame<P::FrameExtra>>,
    pub(crate) attrs: Vec<ParsedAttr<P::AttrExtra>>,
    pub(crate) attr_buf: Vec<u8>,
}

pub(crate) mod sealed {
    pub(crate) trait Sealed {}
}

/// Sealed ZST policy specializing [`XmlParser`] for either direct `TreeTape` or lossless `CstTree`.
pub(crate) trait XmlModePolicy: sealed::Sealed + Sized {
    const FAST_PATH: bool;
    type Sink;
    type AttrExtra;
    type FrameExtra: Copy;

    fn bytes(s: &Self::Sink) -> &[u8];
    fn doc(s: &mut Self::Sink, pos: &mut usize, ev: DocEv) -> Result<(), EE>;
    fn trail(s: &mut Self::Sink, pos: &mut usize, ev: TrailEv) -> Result<usize, EE>;
    #[inline(always)]
    fn attr_ws(s: &mut Self::Sink, pos: &mut usize) -> Result<Span, EE> {
        skip_ws(Self::bytes(s), pos);
        Ok((0, 0))
    }
    #[inline(always)]
    fn attr_scratch(_: &mut Self::Sink, _: Option<Span>) {}
    fn mk_attr(l: Span, el: Span, eq: usize, et: Span, r: Span, sq: bool) -> Self::AttrExtra;
    #[inline(always)]
    fn fast_start(
        _: &mut Self::Sink,
        _: &mut ParseCtx<Self>,
        _: Span,
        _: bool,
    ) -> Result<bool, EE> {
        Ok(false)
    }
    fn start_tag(s: &mut Self::Sink, cx: &mut ParseCtx<Self>, h: TagHead) -> Result<(), EE>;
    fn in_cd(s: &Self::Sink, cx: &ParseCtx<Self>) -> bool;
    fn content(s: &mut Self::Sink, cx: &mut ParseCtx<Self>, ev: ContEv) -> Result<(), EE>;
    #[inline(always)]
    fn close_ws(s: &mut Self::Sink, pos: &mut usize) -> Result<(), EE> {
        skip_ws(Self::bytes(s), pos);
        Ok(())
    }
    fn close_tag(
        s: &mut Self::Sink,
        cx: &mut ParseCtx<Self>,
        sp: (usize, Span, usize),
        ex: Self::FrameExtra,
        had_ws: bool,
    ) -> Result<(), EE>;
}

#[inline(always)]
pub(crate) fn skip_ws(src: &[u8], pos: &mut usize) {
    while *pos < src.len() && is_xml_ws(src[*pos]) {
        *pos += 1;
    }
}

#[inline(always)]
pub(crate) fn scan_trailing<P: XmlModePolicy>(
    sink: &mut P::Sink,
    pos: &mut usize,
) -> Result<(), EE> {
    let src = P::bytes(sink);
    match src.get(*pos) {
        Some(&b'\n') => {
            let p = *pos;
            *pos += 1;
            P::trail(sink, pos, TrailEv::Lf(p)).map(|_| ())
        }
        Some(&b' ' | &b'\t' | &b'\r') => scan_trailing_slow::<P>(sink, pos),
        Some(&b'<') if src.get(*pos + 1) == Some(&b'!') => scan_trailing_slow::<P>(sink, pos),
        _ => Ok(()),
    }
}

#[cold]
fn scan_trailing_slow<P: XmlModePolicy>(sink: &mut P::Sink, pos: &mut usize) -> Result<(), EE> {
    let (save, mark, mut saw_c) = (*pos, P::trail(sink, pos, TrailEv::Mark)?, false);
    loop {
        let (hws, hws_m) = (*pos, P::trail(sink, pos, TrailEv::Hws)?);
        let src = P::bytes(sink);
        if matches!(src.get(*pos), Some(b'\n' | b'\r')) {
            let (nl, len) = (*pos, eol_len(src, *pos));
            *pos += len;
            P::trail(sink, pos, TrailEv::Nl(nl, len))?;
            break;
        }
        if src[*pos..].starts_with(b"<!--") {
            let end = scan_comment_end(src, *pos)?;
            if src[*pos..end].iter().any(|&b| matches!(b, b'\n' | b'\r')) {
                if !saw_c {
                    *pos = save;
                    P::trail(sink, pos, TrailEv::Trunc(mark))?;
                }
                break;
            }
            let s = *pos;
            *pos = end;
            P::trail(sink, pos, TrailEv::Comment(s, end))?;
            saw_c = true;
            continue;
        }
        if (src.get(*pos) == Some(&b'<') || *pos >= src.len()) && saw_c {
            *pos = hws;
            P::trail(sink, pos, TrailEv::Trunc(hws_m))?;
            break;
        }
        *pos = save;
        P::trail(sink, pos, TrailEv::Trunc(mark))?;
        return Ok(());
    }
    P::trail(sink, pos, TrailEv::Finish(mark)).map(|_| ())
}

pub(crate) struct XmlParser<P: XmlModePolicy> {
    max_depth: usize,
    enc: SourceEncoding,
    cx: ParseCtx<P>,
    sink: P::Sink,
}

impl<P: XmlModePolicy> XmlParser<P> {
    pub(crate) fn new(sink: P::Sink, max_depth: usize, enc: SourceEncoding, cap: usize) -> Self {
        Self {
            max_depth,
            enc,
            cx: ParseCtx {
                pos: 0,
                ns: NsScopeStack::new(),
                frames: Vec::with_capacity(cap),
                attrs: Vec::with_capacity(8),
                attr_buf: Vec::new(),
            },
            sink,
        }
    }

    pub(crate) fn parse_document(mut self) -> Result<P::Sink, EE> {
        let bom = P::bytes(&self.sink).starts_with(&[0xEF, 0xBB, 0xBF]);
        P::doc(&mut self.sink, &mut self.cx.pos, DocEv::Start(bom))?;
        self.cx.pos = usize::from(bom) * 3;
        let has_decl = {
            let s = P::bytes(&self.sink);
            s[self.cx.pos..].starts_with(b"<?xml")
                && s.get(self.cx.pos + 5).is_some_and(|&b| is_xml_ws(b))
        };
        if has_decl {
            let s = self.cx.pos;
            let e = scan_xml_decl(P::bytes(&self.sink), s, self.enc, bom)?;
            self.cx.pos = e;
            P::doc(&mut self.sink, &mut self.cx.pos, DocEv::Decl(s, e))?;
        } else {
            P::doc(&mut self.sink, &mut self.cx.pos, DocEv::NoDecl)?;
        }
        self.parse_misc_run()?;
        let rem = &P::bytes(&self.sink)[self.cx.pos..];
        if !rem.starts_with(b"<")
            || rem.starts_with(b"</")
            || rem.starts_with(b"<!")
            || rem.starts_with(b"<?")
        {
            return Err(EE::SyntaxError);
        }
        self.parse_start_tag()?;
        while !self.cx.frames.is_empty() {
            self.parse_content_step()?;
        }
        self.parse_misc_run()?;
        if self.cx.pos < P::bytes(&self.sink).len() {
            return Err(EE::SyntaxError);
        }
        let end = self.cx.pos;
        P::doc(&mut self.sink, &mut self.cx.pos, DocEv::End(end))?;
        Ok(self.sink)
    }

    fn parse_misc_run(&mut self) -> Result<(), EE> {
        loop {
            P::doc(&mut self.sink, &mut self.cx.pos, DocEv::Ws)?;
            let src = P::bytes(&self.sink);
            let rem = src.get(self.cx.pos..).unwrap_or(&[]);
            if rem.starts_with(b"<!--") {
                let (s, e) = (self.cx.pos, scan_comment_end(src, self.cx.pos)?);
                self.cx.pos = e;
                P::doc(&mut self.sink, &mut self.cx.pos, DocEv::Comment(s, e))?;
            } else if rem.starts_with(b"<?") {
                self.parse_pi(false)?;
            } else if rem.starts_with(b"<!") {
                return Err(EE::SyntaxError);
            } else {
                return Ok(());
            }
        }
    }

    fn parse_pi(&mut self, preserve: bool) -> Result<(), EE> {
        let s = self.cx.pos;
        let (te, e, ds, asc) = scan_pi_span(P::bytes(&self.sink), s)?;
        self.cx.pos = e;
        P::doc(
            &mut self.sink,
            &mut self.cx.pos,
            DocEv::Pi(s, te, e, ds, asc, preserve),
        )
    }

    fn parse_start_tag(&mut self) -> Result<(), EE> {
        if self.cx.frames.len() >= self.max_depth {
            return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
        }
        let (lt, ns_s) = (self.cx.pos, self.cx.pos + 1);
        let (ns_e, tag_col, tag_asc) = scan_name_end(P::bytes(&self.sink), ns_s)?;
        if ns_e == ns_s {
            return Err(EE::SyntaxError);
        }
        self.cx.pos = ns_e;
        if P::FAST_PATH
            && !tag_col
            && P::bytes(&self.sink).get(self.cx.pos) == Some(&b'>')
            && self.cx.ns.is_empty()
            && P::fast_start(&mut self.sink, &mut self.cx, (ns_s, ns_e), tag_asc)?
        {
            return Ok(());
        }
        self.cx.attrs.clear();
        self.cx.attr_buf.clear();
        P::attr_scratch(&mut self.sink, None);
        let (mut any_xmlns, mut any_col, mut xml_space) = (false, tag_col, None);
        loop {
            let (ws, lead) = (self.cx.pos, P::attr_ws(&mut self.sink, &mut self.cx.pos)?);
            let b0 = P::bytes(&self.sink).get(self.cx.pos).copied();
            if b0 == Some(b'>')
                || (b0 == Some(b'/') && P::bytes(&self.sink).get(self.cx.pos + 1) == Some(&b'>'))
            {
                P::attr_scratch(&mut self.sink, Some(lead));
                break;
            }
            let alo = self.cx.pos;
            let (ahi, acol, aasc) = scan_name_end(P::bytes(&self.sink), alo)?;
            if alo == ws || ahi == alo {
                return Err(EE::SyntaxError);
            }
            self.cx.pos = ahi;
            let eq_l = P::attr_ws(&mut self.sink, &mut self.cx.pos)?;
            if P::bytes(&self.sink).get(self.cx.pos) != Some(&b'=') {
                return Err(EE::SyntaxError);
            }
            let eq = self.cx.pos;
            self.cx.pos += 1;
            let eq_t = P::attr_ws(&mut self.sink, &mut self.cx.pos)?;
            let src = P::bytes(&self.sink);
            let Some(&q @ (b'"' | b'\'')) = src.get(self.cx.pos) else {
                return Err(EE::SyntaxError);
            };
            let vq = self.cx.pos;
            let (vend, vasc, dec) = scan_attr_value_end(src, vq, q)?;
            self.cx.pos = vend;
            let an = &src[alo..ahi];
            any_xmlns |= an.first() == Some(&b'x') && an.starts_with(b"xmlns");
            any_col |= acol;
            let (val, in_buf, f_asc) = if dec {
                let lo = self.cx.attr_buf.len();
                decode_xml_into(&src[vq + 1..vend - 1], true, &mut self.cx.attr_buf)?;
                let hi = self.cx.attr_buf.len();
                ((lo, hi), true, self.cx.attr_buf[lo..hi].is_ascii())
            } else {
                ((vq + 1, vend - 1), false, vasc)
            };
            if acol && an == b"xml:space" {
                let v = if in_buf {
                    &self.cx.attr_buf[val.0..val.1]
                } else {
                    &src[val.0..val.1]
                };
                xml_space = match v {
                    b"preserve" => Some(true),
                    b"default" => Some(false),
                    _ => xml_space,
                };
            }
            let fl = (u8::from(aasc) * F_N_ASC)
                | (u8::from(acol) * F_N_COL)
                | (u8::from(f_asc) * F_V_ASC)
                | (u8::from(in_buf) * F_IN_BUF);
            let ex = P::mk_attr(lead, eq_l, eq, eq_t, (vq, vend), q == b'\'');
            self.cx.attrs.push(((alo, ahi), val, fl, ex));
        }
        let (is_empty, close) = (
            P::bytes(&self.sink).get(self.cx.pos) == Some(&b'/'),
            self.cx.pos,
        );
        self.cx.pos += 1 + usize::from(is_empty);
        if !any_xmlns && !any_col {
            let src = P::bytes(&self.sink);
            if self.cx.attrs.len() <= 16 {
                for i in 1..self.cx.attrs.len() {
                    let cur = &src[self.cx.attrs[i].0.0..self.cx.attrs[i].0.1];
                    if self.cx.attrs[..i].iter().any(|p| &src[p.0.0..p.0.1] == cur) {
                        return Err(EE::SyntaxError);
                    }
                }
            } else {
                let mut seen = BTreeSet::new();
                for a in &self.cx.attrs {
                    if !seen.insert(&src[a.0.0..a.0.1]) {
                        return Err(EE::SyntaxError);
                    }
                }
            }
            if !is_empty {
                self.cx.ns.enter_plain();
            }
        } else {
            self.validate_tag_with_ns(ns_s, ns_e)?;
        }
        let parent_pres = self.cx.frames.last().is_some_and(|f| f.1);
        let elem_pres = xml_space.unwrap_or(parent_pres);
        let flags = (u8::from(tag_asc) * TH_ASC)
            | (u8::from(is_empty) * TH_EMPTY)
            | (u8::from(any_xmlns) * TH_XMLNS)
            | (u8::from(any_col) * TH_COL)
            | (u8::from(elem_pres) * TH_EPRES)
            | (u8::from(if is_empty { parent_pres } else { elem_pres }) * TH_APRES);
        P::start_tag(
            &mut self.sink,
            &mut self.cx,
            TagHead {
                lt,
                name: (ns_s, ns_e),
                close,
                flags,
            },
        )
    }

    #[cold]
    fn validate_tag_with_ns(&mut self, ns_s: usize, ns_e: usize) -> Result<(), EE> {
        let (src, n) = (P::bytes(&self.sink), self.cx.attrs.len());
        if n == 0 {
            return self
                .cx
                .ns
                .push_and_validate_tag_parsed(&src[ns_s..ns_e], &[]);
        }
        let (mut stack, mut heap) = ([(b"".as_slice(), b"".as_slice()); 8], Vec::new());
        let dst: &mut [(&[u8], &[u8])] = if n <= 8 {
            &mut stack[..n]
        } else {
            heap.resize(n, (b"".as_slice(), b"".as_slice()));
            &mut heap
        };
        for (slot, &(nm, vl, fl, _)) in dst.iter_mut().zip(&self.cx.attrs) {
            let av = if (fl & F_IN_BUF) != 0 {
                &self.cx.attr_buf[vl.0..vl.1]
            } else {
                &src[vl.0..vl.1]
            };
            *slot = (&src[nm.0..nm.1], av);
        }
        self.cx
            .ns
            .push_and_validate_tag_parsed(&src[ns_s..ns_e], dst)
    }

    #[inline(always)]
    fn parse_content_step(&mut self) -> Result<(), EE> {
        let (pres, src) = (
            self.cx.frames.last().is_some_and(|f| f.1),
            P::bytes(&self.sink),
        );
        if *src.get(self.cx.pos).ok_or(EE::SyntaxError)? != b'<' {
            let start = self.cx.pos;
            let (end, asc, amp_cr, ws) = scan_text_end(src, start)?;
            self.cx.pos = end;
            let ev = if !pres
                && ws
                && !P::in_cd(&self.sink, &self.cx)
                && (src.get(end + 1) != Some(&b'!') || !src[end..].starts_with(b"<![CDATA["))
            {
                ContEv::Ws(start)
            } else {
                ContEv::Text(start, end, asc, amp_cr, ws)
            };
            return P::content(&mut self.sink, &mut self.cx, ev);
        }
        match src.get(self.cx.pos + 1).copied() {
            Some(b'/') => self.parse_close_tag(),
            Some(b'!') => self.parse_bang_content(),
            Some(b'?') => {
                P::content(&mut self.sink, &mut self.cx, ContEv::Break)?;
                self.parse_pi(pres)
            }
            _ => {
                P::content(&mut self.sink, &mut self.cx, ContEv::Break)?;
                self.parse_start_tag()
            }
        }
    }

    #[cold]
    fn parse_bang_content(&mut self) -> Result<(), EE> {
        let (s, src) = (self.cx.pos, P::bytes(&self.sink));
        if src[s..].starts_with(b"<!--") {
            let e = scan_comment_end(src, s)?;
            self.cx.pos = e;
            P::content(&mut self.sink, &mut self.cx, ContEv::Break)?;
            return P::doc(&mut self.sink, &mut self.cx.pos, DocEv::Comment(s, e));
        }
        if src[s..].starts_with(b"<![CDATA[") {
            let e = find_cdata_end(src, s + 9)?;
            self.cx.pos = e;
            return P::content(&mut self.sink, &mut self.cx, ContEv::Cdata(s, e));
        }
        Err(EE::SyntaxError)
    }

    #[inline(always)]
    fn parse_close_tag(&mut self) -> Result<(), EE> {
        P::content(&mut self.sink, &mut self.cx, ContEv::Break)?;
        let (fname, _, fex) = self.cx.frames.pop().ok_or(EE::SyntaxError)?;
        let (open, ns) = (self.cx.pos, self.cx.pos + 2);
        let (ns_e, gt, had_ws) = {
            let src = P::bytes(&self.sink);
            let open_name = &src[fname.0..fname.1];
            let fast = ns + open_name.len();
            if src.get(ns..fast) == Some(open_name) && src.get(fast) == Some(&b'>') {
                self.cx.pos = fast + 1;
                (fast, fast, false)
            } else {
                let (ne, _, _) = scan_name_end(src, ns)?;
                if ne == ns || &src[ns..ne] != open_name {
                    return Err(EE::SyntaxError);
                }
                self.cx.pos = ne;
                P::close_ws(&mut self.sink, &mut self.cx.pos)?;
                if P::bytes(&self.sink).get(self.cx.pos) != Some(&b'>') {
                    return Err(EE::SyntaxError);
                }
                let gp = self.cx.pos;
                self.cx.pos += 1;
                (ne, gp, true)
            }
        };
        self.cx.ns.pop();
        P::close_tag(
            &mut self.sink,
            &mut self.cx,
            (open, (ns, ns_e), gt),
            fex,
            had_ws,
        )
    }
}

/// Parses `src` into a lossless XML 1.0 + Namespaces [`CstTree`] with [`MAX_XML_DEPTH`].
pub fn parse_xml_cst(src: SourceBuf) -> Result<CstTree, EE> {
    parse_xml_cst_with_depth(src, MAX_XML_DEPTH)
}

/// Parses `src` into a lossless XML 1.0 + Namespaces [`CstTree`] enforcing `max_depth`.
pub fn parse_xml_cst_with_depth(src: SourceBuf, max_depth: usize) -> Result<CstTree, EE> {
    let enc = src.encoding();
    let st = CstState {
        b: CstBuilder::new(FormatId::Xml, src),
        lead: Vec::new(),
        trail: Vec::with_capacity(8),
        gt_lead: Vec::with_capacity(4),
        attr_tr: Vec::with_capacity(16),
    };
    Ok(XmlParser::<CstPolicy>::new(st, max_depth, enc, 32)
        .parse_document()?
        .b
        .finish()?)
}

struct CstPolicy;
impl sealed::Sealed for CstPolicy {}
type CstAttr = (Span, Span, usize, Span, Span, bool);

struct CstState {
    b: CstBuilder,
    lead: Vec<TriviaPiece>,
    trail: Vec<TriviaPiece>,
    gt_lead: Vec<TriviaPiece>,
    attr_tr: Vec<TriviaPiece>,
}

impl CstState {
    #[inline]
    fn tok(
        &mut self,
        tk: TK,
        fl: u8,
        sp: Span,
        ld: &[TriviaPiece],
        tr: &[TriviaPiece],
    ) -> Result<(), EE> {
        self.b
            .push_token(tk, fl, SpanRef::source(sp.0, sp.1 - sp.0)?, ld, tr)?;
        Ok(())
    }
    #[inline]
    fn tok_lead(&mut self, tk: TK, sp: Span) -> Result<(), EE> {
        self.b
            .push_token(tk, 0, SpanRef::source(sp.0, sp.1 - sp.0)?, &self.lead, &[])?;
        self.lead.clear();
        Ok(())
    }
    #[inline]
    fn leaf(&mut self, nk: SK, tk: TK, sp: Span, tr: bool) -> Result<(), EE> {
        self.b.start_node(nk, 0, 0)?;
        let trail = if tr { self.trail.as_slice() } else { &[] };
        self.b.push_token(
            tk,
            0,
            SpanRef::source(sp.0, sp.1 - sp.0)?,
            &self.lead,
            trail,
        )?;
        self.lead.clear();
        if tr {
            self.trail.clear();
        }
        self.b.finish_node()?;
        Ok(())
    }
}

fn scan_ws_trivia_into(
    bytes: &[u8],
    pos: &mut usize,
    out: &mut Vec<TriviaPiece>,
) -> Result<(), EE> {
    let mut i = *pos;
    while i < bytes.len() {
        match bytes[i] {
            b' ' | b'\t' => scan_hws_trivia(bytes, &mut i, out)?,
            b'\r' | b'\n' => {
                let len = eol_len(bytes, i);
                out.push(TriviaPiece::new(TrK::Newline, false, i, len)?);
                i += len;
            }
            _ => break,
        }
    }
    *pos = i;
    Ok(())
}

impl XmlModePolicy for CstPolicy {
    const FAST_PATH: bool = false;
    type Sink = CstState;
    type AttrExtra = CstAttr;
    type FrameExtra = bool;

    #[inline(always)]
    fn bytes(s: &Self::Sink) -> &[u8] {
        s.b.source_bytes()
    }

    fn doc(s: &mut Self::Sink, pos: &mut usize, ev: DocEv) -> Result<(), EE> {
        match ev {
            DocEv::Start(bom) => {
                s.b.start_node(SK::XML_DOCUMENT, 0, 0)?;
                if bom {
                    s.lead.push(TriviaPiece::new(TrK::Other, false, 0, 3)?);
                }
            }
            DocEv::Decl(lo, hi) => {
                s.trail.clear();
                scan_trailing::<Self>(s, pos)?;
                return s.leaf(SK::XML_PI, TK::DIRECTIVE, (lo, hi), true);
            }
            DocEv::NoDecl => {}
            DocEv::End(p) => {
                s.tok_lead(TK::EOF, (p, p))?;
                s.b.finish_node()?;
            }
            DocEv::Ws => return scan_ws_trivia_into(s.b.source_bytes(), pos, &mut s.lead),
            DocEv::Comment(lo, hi) => {
                TriviaPiece::push_split(&mut s.lead, TrK::BlockComment, false, lo, hi - lo)?;
            }
            DocEv::Pi(lo, _, hi, _, _, pres) => {
                s.trail.clear();
                if !pres {
                    scan_trailing::<Self>(s, pos)?;
                }
                return s.leaf(SK::XML_PI, TK::PI, (lo, hi), true);
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn trail(s: &mut Self::Sink, pos: &mut usize, ev: TrailEv) -> Result<usize, EE> {
        match ev {
            TrailEv::Lf(p) => s.trail.push(TriviaPiece::new(TrK::Newline, false, p, 1)?),
            TrailEv::Mark => return Ok(s.trail.len()),
            TrailEv::Trunc(m) => s.trail.truncate(m),
            TrailEv::Hws => {
                let m = s.trail.len();
                scan_hws_trivia(s.b.source_bytes(), pos, &mut s.trail)?;
                return Ok(m);
            }
            TrailEv::Nl(p, l) => s.trail.push(TriviaPiece::new(TrK::Newline, false, p, l)?),
            TrailEv::Comment(lo, hi) => {
                TriviaPiece::push_split(&mut s.trail, TrK::BlockComment, false, lo, hi - lo)?;
            }
            TrailEv::Finish(_) => {}
        }
        Ok(0)
    }

    fn attr_ws(s: &mut Self::Sink, pos: &mut usize) -> Result<Span, EE> {
        let lo = s.attr_tr.len();
        scan_ws_trivia_into(s.b.source_bytes(), pos, &mut s.attr_tr)?;
        Ok((lo, s.attr_tr.len()))
    }
    fn attr_scratch(s: &mut Self::Sink, close_lead: Option<Span>) {
        if let Some((lo, hi)) = close_lead {
            s.gt_lead.extend_from_slice(&s.attr_tr[lo..hi]);
            s.attr_tr.truncate(lo);
        } else {
            s.attr_tr.clear();
            s.gt_lead.clear();
        }
    }
    fn mk_attr(l: Span, el: Span, eq: usize, et: Span, r: Span, sq: bool) -> CstAttr {
        (l, el, eq, et, r, sq)
    }

    fn start_tag(s: &mut Self::Sink, cx: &mut ParseCtx<Self>, h: TagHead) -> Result<(), EE> {
        s.trail.clear();
        if !h.bit(TH_APRES) {
            scan_trailing::<Self>(s, &mut cx.pos)?;
        }
        let is_empty = h.bit(TH_EMPTY);
        let ef = if h.bit(TH_EPRES) {
            NF::XML_SPACE_PRESERVE
        } else {
            0
        };
        let tk = if is_empty {
            SK::XML_EMPTY_TAG
        } else {
            SK::XML_OPEN_TAG
        };
        s.b.start_node(SK::XML_ELEMENT, ef, 0)?;
        s.b.start_node(tk, 0, 0)?;
        s.tok_lead(TK::PUNCT, (h.lt, h.lt + 1))?;
        s.tok(TK::IDENT, 0, h.name, &[], &[])?;
        for &(nm, _, _, (ld, el, eq, et, raw, sq)) in &cx.attrs {
            s.b.start_node(SK::XML_ATTR, 0, 0)?;
            let a = &s.attr_tr;
            s.b.push_token(
                TK::IDENT,
                0,
                SpanRef::source(nm.0, nm.1 - nm.0)?,
                &a[ld.0..ld.1],
                &[],
            )?;
            s.b.push_token(
                TK::PUNCT,
                0,
                SpanRef::source(eq, 1)?,
                &a[el.0..el.1],
                &a[et.0..et.1],
            )?;
            let qf = if sq {
                TF::SINGLE_QUOTED
            } else {
                TF::DOUBLE_QUOTED
            };
            s.tok(TK::STRING, qf, raw, &[], &[])?;
            s.b.finish_node()?;
        }
        let cl = 1 + usize::from(is_empty);
        s.b.push_token(
            TK::PUNCT,
            0,
            SpanRef::source(h.close, cl)?,
            &s.gt_lead,
            &s.trail,
        )?;
        s.gt_lead.clear();
        s.trail.clear();
        s.b.finish_node()?;
        if is_empty {
            s.b.finish_node()?;
            if h.bit(TH_XMLNS | TH_COL) {
                cx.ns.pop();
            }
        } else {
            cx.frames.push((h.name, h.bit(TH_EPRES), false));
        }
        Ok(())
    }

    #[inline(always)]
    fn in_cd(_: &Self::Sink, cx: &ParseCtx<Self>) -> bool {
        cx.frames.last().is_some_and(|f| f.2)
    }

    fn content(s: &mut Self::Sink, cx: &mut ParseCtx<Self>, ev: ContEv) -> Result<(), EE> {
        match ev {
            ContEv::Ws(mut p) => scan_ws_trivia_into(s.b.source_bytes(), &mut p, &mut s.lead),
            ContEv::Text(lo, hi, _, _, _) | ContEv::Cdata(lo, hi) => {
                if let Some(f) = cx.frames.last_mut() {
                    f.2 = true;
                }
                let (nk, tk) = if matches!(ev, ContEv::Cdata(..)) {
                    (SK::XML_CDATA, TK::CDATA)
                } else {
                    (SK::XML_TEXT, TK::TEXT)
                };
                s.leaf(nk, tk, (lo, hi), false)
            }
            ContEv::Break => {
                if let Some(f) = cx.frames.last_mut() {
                    f.2 = false;
                }
                Ok(())
            }
        }
    }

    fn close_ws(s: &mut Self::Sink, pos: &mut usize) -> Result<(), EE> {
        s.gt_lead.clear();
        scan_ws_trivia_into(s.b.source_bytes(), pos, &mut s.gt_lead)
    }

    fn close_tag(
        s: &mut Self::Sink,
        cx: &mut ParseCtx<Self>,
        (open, nm, gt): (usize, Span, usize),
        _: bool,
        had_ws: bool,
    ) -> Result<(), EE> {
        s.trail.clear();
        if !cx.frames.last().is_some_and(|f| f.1) {
            scan_trailing::<Self>(s, &mut cx.pos)?;
        }
        s.b.start_node(SK::XML_CLOSE_TAG, 0, 0)?;
        s.tok_lead(TK::PUNCT, (open, open + 2))?;
        s.tok(TK::IDENT, 0, nm, &[], &[])?;
        let gl = if had_ws { s.gt_lead.as_slice() } else { &[] };
        s.b.push_token(TK::PUNCT, 0, SpanRef::source(gt, 1)?, gl, &s.trail)?;
        if had_ws {
            s.gt_lead.clear();
        }
        s.trail.clear();
        s.b.finish_node()?;
        s.b.finish_node()?;
        Ok(())
    }
}

macro_rules! byte_lut {
    (|$b:ident| $body:expr) => {{
        let (mut t, mut i) = ([0u8; 256], 0usize);
        while i < 256 {
            let $b = i as u8;
            t[i] = $body;
            i += 1;
        }
        t
    }};
}

const NAME_LUT: [u8; 256] = byte_lut!(|b| match b {
    0x80..=0xFF => 8,
    b':' => 4,
    b'A'..=b'Z' | b'a'..=b'z' | b'_' => 1,
    b'0'..=b'9' | b'-' | b'.' => 2,
    _ => 0,
});
const TEXT_LUT: [u8; 256] = byte_lut!(|b| match b {
    b' ' | b'\t' | b'\n' => 1,
    b'<' | b'&' | b']' | 0x00..=0x1F | 0x80..=0xFF => 2,
    _ => 0,
});
const ATTR_LUT: [u8; 256] = byte_lut!(|b| match b {
    0x80..=0xFF => 5,
    b'"' => 1,
    b'\'' => 2,
    b'&' | b'\r' | b'\n' | b'\t' => 3,
    b'<' | 0x00..=0x1F => 4,
    _ => 0,
});

#[inline]
fn find_pair(bytes: &[u8], mut search: usize, b0: u8, b1: u8) -> Result<usize, EE> {
    loop {
        let pos = search + memchr::memchr(b0, &bytes[search..]).ok_or(EE::SyntaxError)?;
        if bytes.get(pos + 1) == Some(&b1) {
            return Ok(pos);
        }
        search = pos + 1;
    }
}

#[inline]
pub(crate) fn scan_comment_end(bytes: &[u8], start: usize) -> Result<usize, EE> {
    let end = find_pair(bytes, start + 4, b'-', b'-')?;
    if bytes.get(end + 2) != Some(&b'>') {
        return Err(EE::SyntaxError);
    }
    validate_xml_chars_slice(&bytes[start + 4..end])?;
    Ok(end + 3)
}

pub(crate) fn scan_xml_decl(
    bytes: &[u8],
    start: usize,
    enc: SourceEncoding,
    bom: bool,
) -> Result<usize, EE> {
    let end = find_pi_end(bytes, start + 5)?;
    let body = &bytes[start + 5..end - 2];
    validate_xml_chars_slice(body)?;
    validate_xml_decl_body(body, enc, bom)?;
    Ok(end)
}

pub(crate) fn scan_pi_span(bytes: &[u8], start: usize) -> Result<(usize, usize, usize, bool), EE> {
    let ts = start + 2;
    let (te, col, asc) = scan_name_end(bytes, ts)?;
    if te == ts || col || bytes[ts..te].eq_ignore_ascii_case(b"xml") {
        return Err(EE::SyntaxError);
    }
    let end = if bytes[te..].starts_with(b"?>") {
        te + 2
    } else if bytes.get(te).is_some_and(|&b| is_xml_ws(b)) {
        find_pi_end(bytes, te + 1)?
    } else {
        return Err(EE::SyntaxError);
    };
    let rest = &bytes[te..end - 2];
    validate_xml_chars_slice(rest)?;
    let ds = te
        + rest
            .iter()
            .position(|&b| !is_xml_ws(b))
            .unwrap_or(rest.len());
    Ok((te, end, ds, asc))
}

#[inline]
pub(crate) fn find_pi_end(bytes: &[u8], from: usize) -> Result<usize, EE> {
    Ok(find_pair(bytes, from, b'?', b'>')? + 2)
}

#[inline]
pub(crate) fn find_cdata_end(bytes: &[u8], inner: usize) -> Result<usize, EE> {
    let mut s = inner;
    loop {
        let p = find_pair(bytes, s, b']', b']')?;
        if bytes.get(p + 2) == Some(&b'>') {
            validate_xml_chars_slice(&bytes[inner..p])?;
            return Ok(p + 3);
        }
        s = p + 1;
    }
}

#[inline]
pub(crate) fn scan_name_end(bytes: &[u8], start: usize) -> Result<(usize, bool, bool), EE> {
    if let Some(&b0) = bytes.get(start)
        && NAME_LUT[b0 as usize] == 1
    {
        let mut i = start + 1;
        while i < bytes.len() {
            let cls = NAME_LUT[bytes[i] as usize];
            if cls.wrapping_sub(1) >= 2 {
                return if cls == 0 {
                    Ok((i, false, true))
                } else {
                    scan_name_end_slow(bytes, i, false, false, true)
                };
            }
            i += 1;
        }
        return Ok((i, false, true));
    }
    scan_name_end_slow(bytes, start, true, false, true)
}

#[cold]
fn scan_name_end_slow(
    bytes: &[u8],
    mut i: usize,
    mut expect_start: bool,
    mut saw_col: bool,
    mut asc: bool,
) -> Result<(usize, bool, bool), EE> {
    while i < bytes.len() {
        let b = bytes[i];
        if b < 0x80 {
            if b == b':' {
                if expect_start || saw_col {
                    return Err(EE::SyntaxError);
                }
                (saw_col, expect_start, i) = (true, true, i + 1);
                continue;
            }
            let cls = NAME_LUT[b as usize];
            if cls == 0 || (expect_start && cls != 1) {
                break;
            }
            i += 1;
        } else {
            let w = match b {
                0xC2..=0xDF => 2,
                0xE0..=0xEF => 3,
                0xF0..=0xF4 => 4,
                _ => return Err(EE::SyntaxError),
            };
            let ch = core::str::from_utf8(bytes.get(i..i + w).ok_or(EE::SyntaxError)?)
                .map_err(|_| EE::SyntaxError)?
                .chars()
                .next()
                .ok_or(EE::SyntaxError)?;
            if !if expect_start {
                super::is_ncname_start_char(ch)
            } else {
                super::is_ncname_char(ch)
            } {
                break;
            }
            (asc, i) = (false, i + w);
        }
        expect_start = false;
    }
    if saw_col && expect_start {
        return Err(EE::SyntaxError);
    }
    Ok((i, saw_col, asc))
}

#[inline(always)]
const fn swar_xml_attr_stop(w: u64, quote: u8) -> u64 {
    const HI: u64 = 0x8080_8080_8080_8080;
    const LO: u64 = 0x0101_0101_0101_0101;
    let (q, lt, amp) = (
        w ^ (LO * quote as u64),
        w ^ (LO * b'<' as u64),
        w ^ (LO * b'&' as u64),
    );
    (w | w.wrapping_sub(LO * 0x20)
        | (q.wrapping_sub(LO) & !q)
        | (lt.wrapping_sub(LO) & !lt)
        | (amp.wrapping_sub(LO) & !amp))
        & HI
}

#[inline(always)]
const fn swar_xml_text_stop(w: u64) -> u64 {
    const HI: u64 = 0x8080_8080_8080_8080;
    const LO: u64 = 0x0101_0101_0101_0101;
    let (lt, amp, rb) = (
        w ^ (LO * b'<' as u64),
        w ^ (LO * b'&' as u64),
        w ^ (LO * b']' as u64),
    );
    (w | w.wrapping_sub(LO * 0x20)
        | (lt.wrapping_sub(LO) & !lt)
        | (amp.wrapping_sub(LO) & !amp)
        | (rb.wrapping_sub(LO) & !rb))
        & HI
}

#[inline]
pub(crate) fn scan_attr_value_end(
    bytes: &[u8],
    qpos: usize,
    quote: u8,
) -> Result<(usize, bool, bool), EE> {
    let mut i = qpos + 1;
    for c in bytes[i..].as_chunks::<8>().0 {
        let m = swar_xml_attr_stop(u64::from_le_bytes(*c), quote);
        if m != 0 {
            i += (m.trailing_zeros() >> 3) as usize;
            return if bytes[i] == quote {
                Ok((i + 1, true, false))
            } else {
                scan_attr_value_end_slow(bytes, qpos, i, quote)
            };
        }
        i += 8;
    }
    while i < bytes.len() {
        let b = bytes[i];
        if b == quote {
            return Ok((i + 1, true, false));
        }
        if !(0x20..0x80).contains(&b) || b == b'<' || b == b'&' {
            return scan_attr_value_end_slow(bytes, qpos, i, quote);
        }
        i += 1;
    }
    Err(EE::SyntaxError)
}

#[cold]
fn scan_attr_value_end_slow(
    bytes: &[u8],
    qpos: usize,
    mut i: usize,
    quote: u8,
) -> Result<(usize, bool, bool), EE> {
    let (mut asc, mut dec) = (true, false);
    while i < bytes.len() {
        let b = bytes[i];
        match ATTR_LUT[b as usize] {
            0 => {
                i += 1;
                while i < bytes.len() && ATTR_LUT[bytes[i] as usize] == 0 {
                    i += 1;
                }
            }
            1 | 2 => {
                if b == quote {
                    if !asc {
                        validate_xml_chars_unicode(&bytes[qpos + 1..i])?;
                    }
                    return Ok((i + 1, asc, dec));
                }
                i += 1;
            }
            3 => {
                dec = true;
                i += if b == b'&' {
                    decode_xml_ref(&bytes[i..])?.1
                } else {
                    1
                };
            }
            5 => (asc, i) = (false, i + 1),
            _ => return Err(EE::SyntaxError),
        }
    }
    Err(EE::SyntaxError)
}

#[inline]
pub(crate) fn scan_text_end(bytes: &[u8], start: usize) -> Result<(usize, bool, bool, bool), EE> {
    let mut i = start;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n') {
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'<' {
        return Ok((i, true, false, true));
    }
    if i < bytes.len() && (0x20..0x80).contains(&bytes[i]) && !matches!(bytes[i], b'&' | b']') {
        for c in bytes[i..].as_chunks::<8>().0 {
            let m = swar_xml_text_stop(u64::from_le_bytes(*c));
            if m != 0 {
                i += (m.trailing_zeros() >> 3) as usize;
                return if bytes[i] == b'<' {
                    Ok((i, true, false, false))
                } else {
                    scan_text_end_slow(bytes, start, i, false)
                };
            }
            i += 8;
        }
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'<' {
                return Ok((i, true, false, false));
            }
            if !(0x20..0x80).contains(&b) || b == b'&' || b == b']' {
                return scan_text_end_slow(bytes, start, i, false);
            }
            i += 1;
        }
        return Ok((i, true, false, false));
    }
    scan_text_end_slow(bytes, start, i, true)
}

#[cold]
fn scan_text_end_slow(
    bytes: &[u8],
    start: usize,
    mut i: usize,
    mut ws: bool,
) -> Result<(usize, bool, bool, bool), EE> {
    let (mut asc, mut amp_cr) = (true, false);
    while i < bytes.len() {
        let b = bytes[i];
        match TEXT_LUT[b as usize] {
            0 => {
                (ws, i) = (false, i + 1);
                while i < bytes.len() && TEXT_LUT[bytes[i] as usize] == 0 {
                    i += 1;
                }
            }
            1 => i += 1,
            _ => match b {
                b'<' => break,
                b'\r' => (amp_cr, i) = (true, i + 1),
                b'&' => {
                    (ws, amp_cr) = (false, true);
                    i += decode_xml_ref(&bytes[i..])?.1;
                }
                b']' if !bytes[i..].starts_with(b"]]>") => (ws, i) = (false, i + 1),
                0x80..=0xFF => (ws, asc, i) = (false, false, i + 1),
                _ => return Err(EE::SyntaxError),
            },
        }
    }
    if !asc {
        validate_xml_chars_unicode(&bytes[start..i])?;
    }
    Ok((i, asc, amp_cr, ws))
}

#[inline]
pub(crate) fn validate_xml_chars_slice(bytes: &[u8]) -> Result<(), EE> {
    let mut non_ascii = false;
    for &b in bytes {
        if b >= 0x80 {
            non_ascii = true;
        } else if b < 0x20 && !matches!(b, b'\t' | b'\n' | b'\r') {
            return Err(EE::SyntaxError);
        }
    }
    if non_ascii {
        validate_xml_chars_unicode(bytes)?;
    }
    Ok(())
}

#[cold]
fn validate_xml_chars_unicode(bytes: &[u8]) -> Result<(), EE> {
    core::str::from_utf8(bytes)
        .map_err(|_| EE::SyntaxError)?
        .chars()
        .all(is_xml_char)
        .then_some(())
        .ok_or(EE::SyntaxError)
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
        TriviaPiece::push_split(
            out,
            if b == b'\t' { TrK::Tab } else { TrK::Space },
            false,
            s,
            *i - s,
        )?;
    }
    Ok(())
}

pub(crate) fn validate_xml_decl_body(
    body: &[u8],
    enc: SourceEncoding,
    bom: bool,
) -> Result<(), EE> {
    let mut i = 0;
    let ws = |idx: &mut usize| {
        let s = *idx;
        skip_ws(body, idx);
        *idx > s
    };
    let pseudo = |idx: &mut usize, name: &[u8]| -> Result<Option<&[u8]>, EE> {
        if !body[*idx..].starts_with(name) {
            return Ok(None);
        }
        *idx += name.len();
        ws(idx);
        if body.get(*idx) != Some(&b'=') {
            return Err(EE::SyntaxError);
        }
        *idx += 1;
        ws(idx);
        let Some(&q @ (b'"' | b'\'')) = body.get(*idx) else {
            return Err(EE::SyntaxError);
        };
        *idx += 1;
        let vs = *idx;
        while *idx < body.len() && body[*idx] != q {
            *idx += 1;
        }
        if *idx >= body.len() {
            return Err(EE::SyntaxError);
        }
        let val = &body[vs..*idx];
        *idx += 1;
        Ok(Some(val))
    };
    if !ws(&mut i) {
        return Err(EE::SyntaxError);
    }
    let ver = pseudo(&mut i, b"version")?.ok_or(EE::SyntaxError)?;
    if !ver.starts_with(b"1.") || ver.len() < 3 || !ver[2..].iter().all(u8::is_ascii_digit) {
        return Err(EE::SyntaxError);
    }
    let mut had_ws = ws(&mut i);
    if let Some(e) = pseudo(&mut i, b"encoding")? {
        if !had_ws
            || e.is_empty()
            || !e[0].is_ascii_alphabetic()
            || !e[1..]
                .iter()
                .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        {
            return Err(EE::SyntaxError);
        }
        let ok = match enc {
            SourceEncoding::Utf8 { has_bom } if has_bom || bom => e.eq_ignore_ascii_case(b"utf-8"),
            SourceEncoding::Utf16Le { has_bom: true } => {
                e.eq_ignore_ascii_case(b"utf-16") || e.eq_ignore_ascii_case(b"utf-16le")
            }
            SourceEncoding::Utf16Be { has_bom: true } => {
                e.eq_ignore_ascii_case(b"utf-16") || e.eq_ignore_ascii_case(b"utf-16be")
            }
            _ => true,
        };
        if !ok {
            return Err(EE::SyntaxError);
        }
        had_ws = ws(&mut i);
    }
    if let Some(sa) = pseudo(&mut i, b"standalone")? {
        if !had_ws || !matches!(sa, b"yes" | b"no") {
            return Err(EE::SyntaxError);
        }
        let _ = ws(&mut i);
    }
    (i == body.len()).then_some(()).ok_or(EE::SyntaxError)
}
