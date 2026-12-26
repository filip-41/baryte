//! Direct single-pass, zero-CST XML 1.0 + Namespaces parser producing a document-order Markup
//! [`TreeTape`] and optional [`TreeFacts`] via [`XmlParser`] with [`TapePolicy`].

#![forbid(unsafe_code)]

use alloc::vec::Vec;
use core::marker::PhantomData;

use super::cst::ns::{NsScopeStack, finalize_xml_tape, intern_ns_uri};
use super::cst::parse::{
    ContEv, DocEv, F_IN_BUF, F_N_ASC, F_N_COL, F_V_ASC, ParseCtx, ParsedAttr, Span, TH_APRES,
    TH_ASC, TH_COL, TH_EMPTY, TH_EPRES, TH_XMLNS, TagHead, TrailEv, XmlModePolicy, XmlParser,
    scan_comment_end, scan_text_end, scan_trailing, sealed, skip_ws,
};
use super::cst::{MAX_XML_DEPTH, decode_xml_cdata_into, decode_xml_text_into, is_xml_ws};
use crate::model::cst::CstLimitError;
use crate::model::cst::layout::EditError as EE;
use crate::model::cst::source::SourceEncoding;
use crate::model::facts::{FactKind, FactSpan, NamespaceId, NamespaceTable, NsBinding, TreeFacts};
use crate::model::{
    DemandSink, NodeKind as NK, NodeRole as NR, SinkAction, TapeSink, TreeTape, hash_name16,
    node_flags as TF, node_ns, pack_element_lo, pack_span_meta,
};

/// Parses UTF-8 XML 1.0 + Namespaces `src` directly into a document-order Markup [`TreeTape`]
/// and optional [`TreeFacts`] without building a CST, enforcing [`MAX_XML_DEPTH`].
///
/// Produces identical tape nodes, namespace scopes, semantic facts, and error verdicts as
/// [`super::cst::parse_xml_cst`] followed by [`super::cst::project_xml_tape`].
pub fn parse_xml_to_tape(src: &[u8]) -> Result<(TreeTape<'_>, Option<TreeFacts>), EE> {
    parse_xml_to_tape_with_depth(src, MAX_XML_DEPTH)
}

/// Strictly validates UTF-8 XML 1.0 + Namespaces `src` without allocating a CST, tape, or facts,
/// enforcing [`MAX_XML_DEPTH`].
pub fn validate_xml(src: &[u8]) -> Result<(), EE> {
    validate_xml_with_depth(src, MAX_XML_DEPTH)
}

/// Strictly validates UTF-8 XML 1.0 + Namespaces `src` without allocating a CST, tape, or facts,
/// enforcing `max_depth`.
pub fn validate_xml_with_depth(src: &[u8], max_depth: usize) -> Result<(), EE> {
    XmlParser::<ValidatePolicy<'_>>::new(
        src,
        max_depth,
        SourceEncoding::Utf8 { has_bom: false },
        16,
    )
    .parse_document()
    .map(|_| ())
}

/// Parses UTF-8 XML 1.0 + Namespaces `src` directly into a [`TreeTape`] and optional
/// [`TreeFacts`] without building a CST, enforcing `max_depth`.
pub fn parse_xml_to_tape_with_depth(
    src: &[u8],
    max_depth: usize,
) -> Result<(TreeTape<'_>, Option<TreeFacts>), EE> {
    let mut sink = TapeSink::with_capacity(src, src.len() >> 3);
    let regs = sink.init_regs();
    let st = TapeState {
        src,
        sink,
        regs,
        aux: TapeAux::default(),
    };
    let done = XmlParser::<TapePolicy<'_>>::new(
        st,
        max_depth,
        SourceEncoding::Utf8 { has_bom: false },
        16,
    )
    .parse_document()?;
    finalize_xml_tape(
        done.sink,
        done.regs,
        done.aux.facts,
        done.aux.scopes,
        src.len() as u64,
    )
}

struct TapePolicy<'a>(PhantomData<&'a [u8]>);
impl sealed::Sealed for TapePolicy<'_> {}

#[derive(Default)]
struct TapeAux {
    nodes: u32,
    facts: TreeFacts,
    ns_stack: Vec<NsBinding>,
    scopes: Vec<(u32, u32, Vec<NsBinding>)>,
    text_span: Option<(usize, usize, bool, bool)>,
    text_buf_on: bool,
    cdata: Vec<FactSpan>,
    text_buf: Vec<u8>,
    comments: Vec<Span>,
}

struct TapeState<'a> {
    src: &'a [u8],
    sink: TapeSink<'a>,
    regs: <TapeSink<'a> as DemandSink>::Regs,
    aux: TapeAux,
}

#[inline(always)]
const fn fl_if(c: bool, b: u16) -> u16 {
    if c { b } else { 0 }
}

impl<'a> TapeState<'a> {
    #[inline(always)]
    fn chk(&mut self, (r, a): (<TapeSink<'a> as DemandSink>::Regs, SinkAction)) -> Result<(), EE> {
        self.regs = r;
        (a == SinkAction::Continue)
            .then_some(())
            .ok_or(EE::Limit(CstLimitError::NodeLimitExceeded))
    }
    #[inline(always)]
    fn next_idx(&mut self) -> Result<u32, EE> {
        let i = self.aux.nodes;
        self.aux.nodes = i
            .checked_add(1)
            .ok_or(EE::Limit(CstLimitError::NodeLimitExceeded))?;
        Ok(i)
    }
    #[inline(always)]
    fn emit(&mut self, lo: u64, l: usize, k: NK, role: NR, fl: u16) -> Result<u32, EE> {
        let i = self.next_idx()?;
        let r = self.sink.on_scalar(self.regs, lo, l as u32, k, role, fl);
        self.chk(r)?;
        Ok(i)
    }
    #[inline(always)]
    fn emit_meta(&mut self, s: Span, k: NK, role: NR, fl: u16, ns: u8, h: u16) -> Result<(), EE> {
        self.emit(pack_span_meta(s.0 as u64, ns, h), s.1 - s.0, k, role, fl)
            .map(|_| ())
    }
    #[inline(always)]
    fn emit_attr(
        &mut self,
        buf: &[u8],
        &(nm, vl, af, _): &ParsedAttr<()>,
        ns: u8,
        h: u16,
    ) -> Result<(), EE> {
        self.emit_meta(
            nm,
            NK::String,
            NR::Key,
            fl_if((af & F_N_ASC) != 0, TF::PURE_ASCII),
            ns,
            h,
        )?;
        let fl =
            fl_if((af & F_V_ASC) != 0, TF::PURE_ASCII) | fl_if(ns == node_ns::HTML, TF::IS_HTML_NS);
        if (af & F_IN_BUF) != 0 {
            let vi = self.next_idx()?;
            let r = self
                .sink
                .on_scalar_bytes(self.regs, &buf[vl.0..vl.1], NK::Attr, NR::Value, fl);
            self.chk(r)?;
            self.sink.set_node_meta(self.regs, vi, ns, h);
            Ok(())
        } else {
            self.emit_meta(vl, NK::Attr, NR::Value, fl, ns, h)
        }
    }
    #[inline]
    fn emit_comment(&mut self, s: usize, l: usize) -> Result<(), EE> {
        self.emit(
            s as u64,
            l,
            NK::Comment,
            NR::Value,
            fl_if(self.src[s..s + l].is_ascii(), TF::PURE_ASCII),
        )
        .map(|_| ())
    }
    #[inline(always)]
    fn close_scope(&mut self, elem_idx: u32, ns_lo: u32) {
        if self.aux.ns_stack.len() > ns_lo as usize {
            let b = self.aux.ns_stack.split_off(ns_lo as usize);
            self.aux.scopes.push((elem_idx, self.aux.nodes, b));
        }
    }
    #[inline(always)]
    fn push_text(
        &mut self,
        lo: usize,
        hi: usize,
        asc: bool,
        amp_cr: bool,
        ws: bool,
    ) -> Result<(), EE> {
        if !(self.aux.text_span.is_some() || self.aux.text_buf_on || amp_cr) {
            if self.src.get(hi + 1) != Some(&b'!') {
                let fl = fl_if(asc, TF::PURE_ASCII) | fl_if(ws, TF::IS_WS_ONLY);
                return self
                    .emit(lo as u64, hi - lo, NK::Text, NR::Value, fl)
                    .map(|_| ());
            }
            self.aux.text_span = Some((lo, hi - lo, asc, ws));
        } else {
            self.promote_text();
            decode_xml_text_into(&self.src[lo..hi], &mut self.aux.text_buf)?;
        }
        Ok(())
    }
    #[inline(always)]
    fn flush_text(&mut self) -> Result<(), EE> {
        if let Some((o, l, asc, ws)) = self.aux.text_span.take() {
            return self
                .emit(
                    o as u64,
                    l,
                    NK::Text,
                    NR::Value,
                    fl_if(asc, TF::PURE_ASCII) | fl_if(ws, TF::IS_WS_ONLY),
                )
                .map(|_| ());
        }
        if self.aux.text_buf_on {
            return self.flush_buffered_text();
        }
        Ok(())
    }
    #[cold]
    fn flush_buffered_text(&mut self) -> Result<(), EE> {
        self.aux.text_buf_on = false;
        let idx = self.next_idx()?;
        for span in self.aux.cdata.drain(..) {
            self.aux.facts.push(idx, FactKind::XmlCdata(span));
        }
        let fl = fl_if(self.aux.text_buf.is_ascii(), TF::PURE_ASCII)
            | fl_if(
                self.aux.text_buf.iter().all(|&b| is_xml_ws(b)),
                TF::IS_WS_ONLY,
            );
        let r = self
            .sink
            .on_scalar_bytes(self.regs, &self.aux.text_buf, NK::Text, NR::Value, fl);
        self.aux.text_buf.clear();
        self.chk(r)
    }
    #[cold]
    fn promote_text(&mut self) {
        if !self.aux.text_buf_on {
            self.aux.text_buf.clear();
            if let Some((o, l, _, _)) = self.aux.text_span.take() {
                self.aux.text_buf.extend_from_slice(&self.src[o..o + l]);
            }
            self.aux.text_buf_on = true;
        }
    }
    #[cold]
    fn collect_ns(
        &mut self,
        ns: &NsScopeStack,
        name: Span,
        attrs: &[ParsedAttr<()>],
        buf: &[u8],
    ) -> (usize, u8, u16) {
        let mut cnt = 0usize;
        for &(nm, vl, af, _) in attrs {
            let an = &self.src[nm.0..nm.1];
            if an.starts_with(b"xmlns")
                && let Some(dp) = NamespaceTable::xmlns_prefix(an)
            {
                let av = if (af & F_IN_BUF) != 0 {
                    &buf[vl.0..vl.1]
                } else {
                    &self.src[vl.0..vl.1]
                };
                let t = self.aux.facts.namespaces_mut();
                let (prefix, uri) = (t.intern_prefix(dp), t.intern_uri(av));
                self.aux.ns_stack.push(NsBinding { prefix, uri });
            } else {
                cnt += 1;
            }
        }
        let (pfx, local) = NamespaceTable::split_qname(&self.src[name.0..name.1]);
        let uri = if pfx.is_empty() {
            ns.resolve_default()
        } else {
            ns.resolve_prefix(pfx)
        };
        (
            cnt,
            intern_ns_uri(&mut self.aux.facts, uri),
            hash_name16(local),
        )
    }
}

impl<'a> XmlModePolicy for TapePolicy<'a> {
    const FAST_PATH: bool = true;
    type Sink = TapeState<'a>;
    type AttrExtra = ();
    type FrameExtra = (u32, u32);

    #[inline(always)]
    fn bytes(s: &Self::Sink) -> &[u8] {
        s.src
    }
    #[inline(always)]
    fn doc(s: &mut Self::Sink, pos: &mut usize, ev: DocEv) -> Result<(), EE> {
        match ev {
            DocEv::Start(_) => Ok(()),
            DocEv::Decl(lo, _) => {
                let _ = s.next_idx()?;
                let r = s.sink.on_open(s.regs, lo as u64, NK::Document, NR::Value);
                s.chk(r)?;
                scan_trailing::<Self>(s, pos)
            }
            DocEv::NoDecl => {
                loop {
                    skip_ws(s.src, pos);
                    if !s.src[*pos..].starts_with(b"<!--") {
                        break;
                    }
                    let end = scan_comment_end(s.src, *pos)?;
                    s.aux.comments.push((*pos + 4, end - *pos - 7));
                    *pos = end;
                }
                if *pos >= s.src.len() || s.src[*pos..].starts_with(b"<!") {
                    return Err(EE::SyntaxError);
                }
                let _ = s.next_idx()?;
                let r = s.sink.on_open(s.regs, *pos as u64, NK::Document, NR::Value);
                s.chk(r)?;
                for i in 0..s.aux.comments.len() {
                    let (cs, cl) = s.aux.comments[i];
                    s.emit_comment(cs, cl)?;
                }
                s.aux.comments.clear();
                Ok(())
            }
            DocEv::End(_) => {
                let r = s.sink.on_close(s.regs, s.src.len() as u64, NK::Document);
                s.chk(r)
            }
            DocEv::Ws => {
                skip_ws(s.src, pos);
                Ok(())
            }
            DocEv::Comment(lo, hi) => s.emit_comment(lo + 4, hi - lo - 7),
            DocEv::Pi(lo, te, hi, ds, asc, pres) => {
                let (ts, dl) = (lo + 2, (hi - 2) - ds);
                s.emit(
                    ts as u64,
                    te - ts,
                    NK::String,
                    NR::Key,
                    fl_if(asc, TF::PURE_ASCII),
                )?;
                s.emit(
                    ds as u64,
                    dl,
                    NK::Pi,
                    NR::Value,
                    fl_if(s.src[ds..ds + dl].is_ascii(), TF::PURE_ASCII),
                )?;
                if !pres {
                    scan_trailing::<Self>(s, pos)?;
                }
                Ok(())
            }
        }
    }
    #[inline(always)]
    fn trail(s: &mut Self::Sink, pos: &mut usize, ev: TrailEv) -> Result<usize, EE> {
        match ev {
            TrailEv::Lf(_) | TrailEv::Nl(_, _) => {}
            TrailEv::Mark => return Ok(s.aux.comments.len()),
            TrailEv::Trunc(m) => s.aux.comments.truncate(m),
            TrailEv::Hws => {
                while matches!(s.src.get(*pos), Some(b' ' | b'\t')) {
                    *pos += 1;
                }
                return Ok(s.aux.comments.len());
            }
            TrailEv::Comment(lo, hi) => s.aux.comments.push((lo + 4, hi - lo - 7)),
            TrailEv::Finish(m) => {
                for i in m..s.aux.comments.len() {
                    let (cs, cl) = s.aux.comments[i];
                    s.emit_comment(cs, cl)?;
                }
                s.aux.comments.truncate(m);
            }
        }
        Ok(0)
    }
    #[inline(always)]
    fn mk_attr(_: Span, _: Span, _: usize, _: Span, _: Span, _: bool) {}
    #[inline(always)]
    fn fast_start(
        s: &mut Self::Sink,
        cx: &mut ParseCtx<Self>,
        name: Span,
        asc: bool,
    ) -> Result<bool, EE> {
        cx.pos += 1;
        let tb = &s.src[name.0..name.1];
        let (h16, elem_idx) = (hash_name16(tb), s.next_idx()?);
        let r = s.sink.on_open(
            s.regs,
            pack_element_lo(0, 0, node_ns::NONE, h16),
            NK::Element,
            NR::Value,
        );
        s.chk(r)?;
        s.emit_meta(
            name,
            NK::String,
            NR::Key,
            fl_if(asc, TF::PURE_ASCII),
            node_ns::NONE,
            h16,
        )?;
        let pres = cx.frames.last().is_some_and(|f| f.1);
        if let Some(&b0) = s.src.get(cx.pos)
            && !matches!(b0, b'<' | b' ' | b'\t' | b'\r' | b'\n')
        {
            let ts = cx.pos;
            let (te, t_asc, amp_cr, _) = scan_text_end(s.src, ts)?;
            let (cs, cgt) = (te + 2, te + 2 + tb.len());
            if !amp_cr
                && s.src.get(te..cs) == Some(b"</")
                && s.src.get(cs..cgt) == Some(tb)
                && s.src.get(cgt) == Some(&b'>')
            {
                s.emit(
                    ts as u64,
                    te - ts,
                    NK::Text,
                    NR::Value,
                    fl_if(t_asc, TF::PURE_ASCII),
                )?;
                cx.pos = cgt + 1;
                let r = s.sink.on_close(s.regs, cx.pos as u64, NK::Element);
                s.chk(r)?;
                if !pres {
                    scan_trailing::<Self>(s, &mut cx.pos)?;
                }
                return Ok(true);
            }
            cx.pos = te;
            cx.ns.enter_plain();
            cx.frames
                .push((name, pres, (elem_idx, s.aux.ns_stack.len() as u32)));
            s.push_text(ts, te, t_asc, amp_cr, false)?;
            return Ok(true);
        }
        cx.ns.enter_plain();
        cx.frames
            .push((name, pres, (elem_idx, s.aux.ns_stack.len() as u32)));
        if !pres {
            scan_trailing::<Self>(s, &mut cx.pos)?;
        }
        Ok(true)
    }
    fn start_tag(s: &mut Self::Sink, cx: &mut ParseCtx<Self>, h: TagHead) -> Result<(), EE> {
        let ns_lo = s.aux.ns_stack.len() as u32;
        let (has_ns, has_col) = (h.bit(TH_XMLNS), h.bit(TH_COL));
        let (cnt, ens, eh16) = if !has_ns && !has_col {
            let id = if cx.ns.is_empty() {
                node_ns::NONE
            } else {
                intern_ns_uri(&mut s.aux.facts, cx.ns.resolve_default())
            };
            (cx.attrs.len(), id, hash_name16(&s.src[h.name.0..h.name.1]))
        } else {
            s.collect_ns(&cx.ns, h.name, &cx.attrs, &cx.attr_buf)
        };
        let lo = pack_element_lo(
            cnt.min(u16::MAX as usize) as u16,
            (s.aux.ns_stack.len() - ns_lo as usize).min(u16::MAX as usize) as u16,
            ens,
            eh16,
        );
        let elem_idx = s.next_idx()?;
        let r = s.sink.on_open(s.regs, lo, NK::Element, NR::Value);
        s.chk(r)?;
        s.emit_meta(
            h.name,
            NK::String,
            NR::Key,
            fl_if(h.bit(TH_ASC), TF::PURE_ASCII),
            ens,
            eh16,
        )?;
        for a in &cx.attrs {
            let an = &s.src[a.0.0..a.0.1];
            if has_ns && an.starts_with(b"xmlns") && NamespaceTable::xmlns_prefix(an).is_some() {
                continue;
            }
            let (ans, ah) = if !has_col || (a.2 & F_N_COL) == 0 {
                (NamespaceId::EMPTY.compact_u8(), hash_name16(an))
            } else {
                let (pfx, local) = NamespaceTable::split_qname(an);
                (
                    intern_ns_uri(&mut s.aux.facts, cx.ns.resolve_prefix(pfx)),
                    hash_name16(local),
                )
            };
            s.emit_attr(&cx.attr_buf, a, ans, ah)?;
        }
        if h.bit(TH_EMPTY) {
            let r = s.sink.on_close(s.regs, cx.pos as u64, NK::Element);
            s.chk(r)?;
            if has_ns || has_col {
                cx.ns.pop();
            }
            s.close_scope(elem_idx, ns_lo);
        } else {
            cx.frames.push((h.name, h.bit(TH_EPRES), (elem_idx, ns_lo)));
        }
        if !h.bit(TH_APRES) {
            scan_trailing::<Self>(s, &mut cx.pos)?;
        }
        Ok(())
    }
    #[inline(always)]
    fn in_cd(s: &Self::Sink, _: &ParseCtx<Self>) -> bool {
        s.aux.text_span.is_some() || s.aux.text_buf_on
    }
    #[inline(always)]
    fn content(s: &mut Self::Sink, _: &mut ParseCtx<Self>, ev: ContEv) -> Result<(), EE> {
        match ev {
            ContEv::Ws(_) => Ok(()),
            ContEv::Text(lo, hi, asc, amp_cr, ws) => s.push_text(lo, hi, asc, amp_cr, ws),
            ContEv::Break => s.flush_text(),
            ContEv::Cdata(lo, hi) => {
                let inner = lo + 9;
                s.aux
                    .cdata
                    .push(FactSpan::source(inner as u64, (hi - 3 - inner) as u32));
                s.promote_text();
                decode_xml_cdata_into(&s.src[inner..hi - 3], &mut s.aux.text_buf);
                Ok(())
            }
        }
    }
    #[inline(always)]
    fn close_tag(
        s: &mut Self::Sink,
        cx: &mut ParseCtx<Self>,
        _: (usize, Span, usize),
        (idx, ns_lo): (u32, u32),
        _: bool,
    ) -> Result<(), EE> {
        let r = s.sink.on_close(s.regs, cx.pos as u64, NK::Element);
        s.chk(r)?;
        s.close_scope(idx, ns_lo);
        if !cx.frames.last().is_some_and(|f| f.1) {
            scan_trailing::<Self>(s, &mut cx.pos)?;
        }
        Ok(())
    }
}

struct ValidatePolicy<'a>(PhantomData<&'a [u8]>);
impl sealed::Sealed for ValidatePolicy<'_> {}

#[inline]
fn validate_xml_refs(mut raw: &[u8]) -> Result<(), EE> {
    while let Some(i) = memchr::memchr(b'&', raw) {
        let (_, len) = super::cst::decode_xml_ref(&raw[i..])?;
        raw = &raw[i + len..];
    }
    Ok(())
}

impl<'a> XmlModePolicy for ValidatePolicy<'a> {
    const FAST_PATH: bool = true;
    type Sink = &'a [u8];
    type AttrExtra = ();
    type FrameExtra = ();

    #[inline(always)]
    fn bytes(s: &Self::Sink) -> &[u8] {
        s
    }
    #[inline(always)]
    fn doc(s: &mut Self::Sink, pos: &mut usize, ev: DocEv) -> Result<(), EE> {
        if matches!(ev, DocEv::Ws) {
            skip_ws(s, pos);
        }
        Ok(())
    }
    #[inline(always)]
    fn trail(_: &mut Self::Sink, _: &mut usize, _: TrailEv) -> Result<usize, EE> {
        Ok(0)
    }
    #[inline(always)]
    fn mk_attr(_: Span, _: Span, _: usize, _: Span, _: Span, _: bool) {}
    #[inline(always)]
    fn fast_start(
        s: &mut Self::Sink,
        cx: &mut ParseCtx<Self>,
        name: Span,
        _: bool,
    ) -> Result<bool, EE> {
        cx.pos += 1;
        let tb = &s[name.0..name.1];
        let pres = cx.frames.last().is_some_and(|f| f.1);
        if let Some(&b0) = s.get(cx.pos)
            && !matches!(b0, b'<' | b' ' | b'\t' | b'\r' | b'\n')
        {
            let ts = cx.pos;
            let (te, _, amp_cr, _) = scan_text_end(s, ts)?;
            let (cs, cgt) = (te + 2, te + 2 + tb.len());
            if !amp_cr
                && s.get(te..cs) == Some(b"</")
                && s.get(cs..cgt) == Some(tb)
                && s.get(cgt) == Some(&b'>')
            {
                cx.pos = cgt + 1;
                return Ok(true);
            }
            if amp_cr {
                validate_xml_refs(&s[ts..te])?;
            }
            cx.pos = te;
            cx.ns.enter_plain();
            cx.frames.push((name, pres, ()));
            return Ok(true);
        }
        cx.ns.enter_plain();
        cx.frames.push((name, pres, ()));
        Ok(true)
    }
    #[inline(always)]
    fn start_tag(_: &mut Self::Sink, cx: &mut ParseCtx<Self>, h: TagHead) -> Result<(), EE> {
        if h.bit(TH_EMPTY) {
            if h.bit(TH_XMLNS) || h.bit(TH_COL) {
                cx.ns.pop();
            }
        } else {
            cx.frames.push((h.name, h.bit(TH_EPRES), ()));
        }
        Ok(())
    }
    #[inline(always)]
    fn in_cd(_: &Self::Sink, _: &ParseCtx<Self>) -> bool {
        false
    }
    #[inline(always)]
    fn content(s: &mut Self::Sink, _: &mut ParseCtx<Self>, ev: ContEv) -> Result<(), EE> {
        if let ContEv::Text(lo, hi, _, true, _) = ev {
            return validate_xml_refs(&s[lo..hi]);
        }
        Ok(())
    }
    #[inline(always)]
    fn close_tag(
        _: &mut Self::Sink,
        _: &mut ParseCtx<Self>,
        _: (usize, Span, usize),
        _: (),
        _: bool,
    ) -> Result<(), EE> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::xml::cst::{parse_xml_cst, parse_xml_cst_with_depth, project_xml_tape};
    use crate::model::cst::source::SourceBuf;

    fn assert_matches_cst(xml: &[u8]) {
        let cst_res = SourceBuf::from_utf8(xml.to_vec())
            .map_err(|_| EE::SyntaxError)
            .and_then(|src| {
                let tree = parse_xml_cst(src)?;
                let (tape, facts, _) = project_xml_tape(&tree)?;
                let nodes = tape.nodes().to_vec();
                let counts: Vec<(u32, u32)> = (0..nodes.len() as u32)
                    .filter_map(|i| tape.container_len(i).map(|c| (i, c)))
                    .collect();
                let raw_slices: Vec<Option<Vec<u8>>> = nodes
                    .iter()
                    .map(|&n| tape.raw_bytes(n).map(<[u8]>::to_vec))
                    .collect();
                Ok((
                    nodes,
                    counts,
                    raw_slices,
                    tape.ns_scopes().cloned(),
                    tape.root_close(),
                    facts,
                ))
            });
        let direct_res = parse_xml_to_tape(xml);
        let val_res = validate_xml(xml);
        assert_eq!(
            val_res.is_ok(),
            direct_res.is_ok(),
            "validate_xml mismatch for {:?}",
            core::str::from_utf8(xml)
        );
        match (cst_res, direct_res) {
            (Err(_), Err(_)) => {}
            (Ok((c_nodes, c_counts, c_raw, c_ns, c_rc, c_facts)), Ok((d_tape, d_facts))) => {
                let d_nodes = d_tape.nodes();
                assert_eq!(d_nodes.len(), c_nodes.len());
                for (i, (&cn, &dn)) in c_nodes.iter().zip(d_nodes.iter()).enumerate() {
                    assert_eq!(
                        (
                            dn.kind(),
                            dn.role(),
                            dn.flags(),
                            dn.n(),
                            dn.ns_id(),
                            dn.name_hash16()
                        ),
                        (
                            cn.kind(),
                            cn.role(),
                            cn.flags(),
                            cn.n(),
                            cn.ns_id(),
                            cn.name_hash16()
                        ),
                        "node {i} meta mismatch"
                    );
                    if (dn.flags() & TF::IN_ARENA) == 0 && (cn.flags() & TF::IN_ARENA) == 0 {
                        assert_eq!(dn.lo, cn.lo, "node {i} lo mismatch");
                    }
                    assert_eq!(d_tape.raw_bytes(dn).map(<[u8]>::to_vec), c_raw[i]);
                }
                let d_counts: Vec<(u32, u32)> = (0..d_nodes.len() as u32)
                    .filter_map(|i| d_tape.container_len(i).map(|c| (i, c)))
                    .collect();
                assert_eq!(d_counts, c_counts);
                assert_eq!(d_tape.root_close(), c_rc);
                assert_eq!(d_tape.ns_scopes().cloned(), c_ns);
                assert_eq!(d_facts, c_facts);
            }
            (c, d) => panic!(
                "verdict mismatch for {:?}: cst={:?}, direct={:?}",
                core::str::from_utf8(xml),
                c.err(),
                d.err()
            ),
        }
    }

    #[test]
    fn direct_xml_tape_matches_cst_corpus() {
        let valid_cases: &[&[u8]] = &[
            b"<a/>",
            b"<a></a>",
            b"<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!-- prolog -->\n<root xmlns=\"http://d\" xmlns:a=\"http://u\" x=\"1\" a:x=\"2\">\n  <item id='1'>a &amp; b</item>\n  <item id='2'><![CDATA[x < y]]></item>\n</root>\n",
            b"\xEF\xBB\xBF<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?><r/>",
            b"<!-- c1 --><?pi target data?><!-- c2 --><root><!-- inner -->text<![CDATA[cd\r\n]]>more&#32;&#x41;</root><!-- epi --><?pi2?>",
            b"<root xml:space=\"preserve\">  \n  <a>\t</a>  </root>",
            b"<root xml:space=\"preserve\">  <a xml:space=\"default\">  <b>\n  hi</b>  </a>  </root>",
            b"<root>\n  hello</root>",
            b"<root>   hello</root>",
            b"<root>  <!-- c -->  hello</root>",
            b"<root>  <!-- c -->\n  hello</root>",
            b"<root><!-- c -->\n  hello</root>",
            b"<root>  <a/>  <!-- c -->  </root>",
            b"<root><![CDATA[]]></root>",
            b"<root>&#32;</root>",
            b"<root a=\"a&#10;b\t\r\nc\" b='x&apos;y' xmlns:h=\"http://www.w3.org/1999/xhtml\" h:class=\"btn\"/>",
            b"<ns:root xmlns:ns=\"urn:1\"><ns:child xmlns=\"urn:2\"><leaf/><un xmlns=\"\"/></ns:child></ns:root>",
            "<\u{03B1} \u{03B2}=\"\u{03B3}\">\u{65E5}\u{672C}\u{8A9E}<!-- \u{00E9} --><![CDATA[\u{1F600}]]></\u{03B1}>".as_bytes(),
            b"<root>a\r\nb\rc</root>",
            b"<r a1='1' a2='2' a3='3' a4='4' a5='5' a6='6' a7='7' a8='8' a9='9' a10='10'/>",
            b"<r xmlns:p1='u1' xmlns:p2='u2' p1:a='1' p2:a='2' p1:b='3' p2:b='4' a='5' b='6' c='7' d='8' e='9'/>",
            b"<r><a/></r>",
            b"<r><a>  </a></r>",
            b"<r><a   >x</a   ></r>",
            b"<r xmlns='http://www.w3.org/1999/xhtml'><div class='x'/></r>",
        ];
        for &xml in valid_cases {
            assert_matches_cst(xml);
        }

        let invalid_cases: &[&[u8]] = &[
            b"",
            b"   \n\t ",
            b"<!-- only comment -->",
            b"<?xml version=\"2.0\"?><a/>",
            b"\xEF\xBB\xBF<?xml version=\"1.0\" encoding=\"ISO-8859-1\"?><a/>",
            b"<!DOCTYPE html><a/>",
            b"<a></b>",
            b"<a>",
            b"<a/><b/>",
            b"<a x='1' x='2'/>",
            b"<p:a/>",
            b"<a xmlns:p='u' xmlns:q='u' p:x='1' q:x='2'/>",
            b"<a xmlns:p=''/>",
            b"<a>]]></a>",
            b"<a>&unknown;</a>",
            b"<a>&#0;</a>",
            b"<a><!-- bad -- comment --></a>",
            b"<a><?xml bad?></a>",
            b"<a><?bad:pi?></a>",
            b"<a x='<'></a>",
            b"<a>\xFF\xFE</a>",
            b"<a>\x01</a>",
        ];
        for &xml in invalid_cases {
            assert_matches_cst(xml);
            assert!(parse_xml_to_tape(xml).is_err());
        }

        let deep = b"<a><b><c/></b></a>";
        assert!(parse_xml_to_tape_with_depth(deep, 3).is_ok());
        assert!(parse_xml_to_tape_with_depth(deep, 2).is_err());
        assert!(validate_xml_with_depth(deep, 3).is_ok());
        assert!(validate_xml_with_depth(deep, 2).is_err());
        assert!(parse_xml_cst_with_depth(SourceBuf::from_utf8(deep.to_vec()).unwrap(), 2).is_err());
    }

    #[test]
    fn many_attributes_duplicate_check_is_non_quadratic() {
        use alloc::format;
        use alloc::string::String;

        let n_attrs = if cfg!(miri) { 64usize } else { 2_000usize };
        let mut plain = String::from("<r");
        for i in 0..n_attrs {
            plain.push_str(&format!(" a{i}=\"{i}\""));
        }
        plain.push_str("/>");
        assert_matches_cst(plain.as_bytes());

        let mut plain_dup = plain.clone();
        plain_dup.truncate(plain_dup.len() - 2);
        plain_dup.push_str(" a0=\"dup\"/>");
        assert!(parse_xml_to_tape(plain_dup.as_bytes()).is_err());
        assert!(parse_xml_cst(SourceBuf::from_utf8(plain_dup.into_bytes()).unwrap()).is_err());

        let mut ns = String::from("<r");
        for i in 0..n_attrs {
            ns.push_str(&format!(" xmlns:p{i}=\"urn:{i}\" p{i}:k=\"v\""));
        }
        ns.push_str("/>");
        assert_matches_cst(ns.as_bytes());

        let mut ns_dup = ns.clone();
        ns_dup.truncate(ns_dup.len() - 2);
        ns_dup.push_str(" xmlns:dup=\"urn:0\" dup:k=\"v\"/>");
        assert!(parse_xml_to_tape(ns_dup.as_bytes()).is_err());
        assert!(parse_xml_cst(SourceBuf::from_utf8(ns_dup.into_bytes()).unwrap()).is_err());
    }
}
