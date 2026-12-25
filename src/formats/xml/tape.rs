//! Direct single-pass, zero-CST XML 1.0 + Namespaces parser producing a document-order Markup
//! [`TreeTape`] and optional [`TreeFacts`].

#![forbid(unsafe_code)]

use alloc::collections::BTreeSet;
use alloc::vec::Vec;

use super::cst::ns::{NsScopeStack, finalize_xml_tape, intern_ns_uri};
use super::cst::parse::{
    find_cdata_end, scan_attr_value_end, scan_comment_end, scan_name_end, scan_pi_span,
    scan_text_end, scan_xml_decl,
};
use super::cst::{
    MAX_XML_DEPTH, decode_xml_cdata_into, decode_xml_into, decode_xml_text_into, is_xml_ws,
};
use crate::model::cst::CstLimitError;
use crate::model::cst::helpers::eol_len;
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
/// [`cst::parse_xml_cst`](super::cst::parse_xml_cst) followed by
/// [`cst::project_xml_tape`](super::cst::project_xml_tape).
pub fn parse_xml_to_tape(src: &[u8]) -> Result<(TreeTape<'_>, Option<TreeFacts>), EE> {
    parse_xml_to_tape_with_depth(src, MAX_XML_DEPTH)
}

/// Parses UTF-8 XML 1.0 + Namespaces `src` directly into a [`TreeTape`] and optional
/// [`TreeFacts`] without building a CST, enforcing `max_depth`.
pub fn parse_xml_to_tape_with_depth(
    src: &[u8],
    max_depth: usize,
) -> Result<(TreeTape<'_>, Option<TreeFacts>), EE> {
    let mut sink = TapeSink::with_capacity(src, src.len() >> 3);
    let regs = sink.init_regs();
    let mut p = DirectXmlParser {
        src,
        pos: 0,
        max_depth,
        sink,
        regs,
        st: ParserState {
            frames: Vec::with_capacity(16),
            attrs: Vec::with_capacity(8),
            ..ParserState::default()
        },
    };
    p.parse_document()?;
    finalize_xml_tape(p.sink, p.regs, p.st.facts, p.st.scopes, src.len() as u64)
}

const F_N_ASC: u8 = 1;
const F_N_COL: u8 = 2;
const F_V_ASC: u8 = 4;
const F_IN_BUF: u8 = 8;

type Span = (usize, usize);

#[derive(Default)]
struct ParserState {
    nodes: u32,
    facts: TreeFacts,
    ns: NsScopeStack,
    frames: Vec<(Span, u32, u32, bool)>,
    ns_stack: Vec<NsBinding>,
    scopes: Vec<(u32, u32, Vec<NsBinding>)>,
    text_span: Option<(usize, usize, bool, bool)>,
    text_buf_on: bool,
    cdata: Vec<FactSpan>,
    text_buf: Vec<u8>,
    attr_buf: Vec<u8>,
    attrs: Vec<(Span, Span, u8)>,
    comments: Vec<Span>,
}

struct DirectXmlParser<'a> {
    src: &'a [u8],
    pos: usize,
    max_depth: usize,
    sink: TapeSink<'a>,
    regs: <TapeSink<'a> as DemandSink>::Regs,
    st: ParserState,
}

#[inline(always)]
const fn fl_if(cond: bool, bit: u16) -> u16 {
    if cond { bit } else { 0 }
}

impl<'a> DirectXmlParser<'a> {
    #[inline(always)]
    fn skip_ws(&mut self) {
        while self.pos < self.src.len() && is_xml_ws(self.src[self.pos]) {
            self.pos += 1;
        }
    }

    #[inline(always)]
    fn chk(
        &mut self,
        (regs, act): (<TapeSink<'a> as DemandSink>::Regs, SinkAction),
    ) -> Result<(), EE> {
        self.regs = regs;
        (act == SinkAction::Continue)
            .then_some(())
            .ok_or(EE::Limit(CstLimitError::NodeLimitExceeded))
    }

    #[inline(always)]
    fn next_idx(&mut self) -> Result<u32, EE> {
        let i = self.st.nodes;
        self.st.nodes = i
            .checked_add(1)
            .ok_or(EE::Limit(CstLimitError::NodeLimitExceeded))?;
        Ok(i)
    }

    #[inline(always)]
    fn emit_src(&mut self, o: usize, l: usize, k: NK, role: NR, fl: u16) -> Result<u32, EE> {
        let i = self.next_idx()?;
        let r = self
            .sink
            .on_scalar(self.regs, o as u64, l as u32, k, role, fl);
        self.chk(r)?;
        Ok(i)
    }

    #[inline(always)]
    fn emit_attr_pair(
        &mut self,
        name: Span,
        val: Span,
        af: u8,
        a_ns: u8,
        a_h16: u16,
    ) -> Result<(), EE> {
        self.emit_meta(
            name,
            NK::String,
            NR::Key,
            fl_if((af & F_N_ASC) != 0, TF::PURE_ASCII),
            a_ns,
            a_h16,
        )?;
        let fl = fl_if((af & F_V_ASC) != 0, TF::PURE_ASCII)
            | fl_if(a_ns == node_ns::HTML, TF::IS_HTML_NS);
        if (af & F_IN_BUF) != 0 {
            let vi = self.next_idx()?;
            let r = self.sink.on_scalar_bytes(
                self.regs,
                &self.st.attr_buf[val.0..val.1],
                NK::Attr,
                NR::Value,
                fl,
            );
            self.chk(r)?;
            self.sink.set_node_meta(self.regs, vi, a_ns, a_h16);
            Ok(())
        } else {
            self.emit_meta(val, NK::Attr, NR::Value, fl, a_ns, a_h16)
        }
    }

    #[inline(always)]
    fn emit_meta(&mut self, s: Span, k: NK, role: NR, fl: u16, ns: u8, h: u16) -> Result<(), EE> {
        let _ = self.next_idx()?;
        let r = self.sink.on_scalar(
            self.regs,
            pack_span_meta(s.0 as u64, ns, h),
            (s.1 - s.0) as u32,
            k,
            role,
            fl,
        );
        self.chk(r)
    }

    #[inline]
    fn emit_comment(&mut self, s: usize, l: usize) -> Result<(), EE> {
        let fl = fl_if(self.src[s..s + l].is_ascii(), TF::PURE_ASCII);
        self.emit_src(s, l, NK::Comment, NR::Value, fl).map(|_| ())
    }

    #[inline(always)]
    fn close_scope(&mut self, elem_idx: u32, ns_lo: u32) {
        if self.st.ns_stack.len() > ns_lo as usize {
            let b = self.st.ns_stack.split_off(ns_lo as usize);
            self.st.scopes.push((elem_idx, self.st.nodes, b));
        }
    }

    fn parse_document(&mut self) -> Result<(), EE> {
        let bom = self.src.starts_with(&[0xEF, 0xBB, 0xBF]);
        self.pos = usize::from(bom) * 3;
        if self.src[self.pos..].starts_with(b"<?xml")
            && self.src.get(self.pos + 5).is_some_and(|&b| is_xml_ws(b))
        {
            let doc_lo = self.pos as u64;
            self.pos = scan_xml_decl(
                self.src,
                self.pos,
                SourceEncoding::Utf8 { has_bom: false },
                bom,
            )?;
            let _ = self.next_idx()?;
            let r = self
                .sink
                .on_open(self.regs, doc_lo, NK::Document, NR::Value);
            self.chk(r)?;
            self.skip_trailing()?;
        } else {
            loop {
                self.skip_ws();
                if !self.src[self.pos..].starts_with(b"<!--") {
                    break;
                }
                let end = scan_comment_end(self.src, self.pos)?;
                self.st.comments.push((self.pos + 4, end - self.pos - 7));
                self.pos = end;
            }
            if self.pos >= self.src.len() || self.src[self.pos..].starts_with(b"<!") {
                return Err(EE::SyntaxError);
            }
            let _ = self.next_idx()?;
            let r = self
                .sink
                .on_open(self.regs, self.pos as u64, NK::Document, NR::Value);
            self.chk(r)?;
            for i in 0..self.st.comments.len() {
                let (s, l) = self.st.comments[i];
                self.emit_comment(s, l)?;
            }
            self.st.comments.clear();
        }
        self.parse_misc_run()?;
        let rem = &self.src[self.pos..];
        if !rem.starts_with(b"<")
            || rem.starts_with(b"</")
            || rem.starts_with(b"<!")
            || rem.starts_with(b"<?")
        {
            return Err(EE::SyntaxError);
        }
        self.parse_start_tag()?;
        while !self.st.frames.is_empty() {
            self.parse_content_step()?;
        }
        self.parse_misc_run()?;
        if self.pos < self.src.len() {
            return Err(EE::SyntaxError);
        }
        let r = self
            .sink
            .on_close(self.regs, self.src.len() as u64, NK::Document);
        self.chk(r)
    }

    fn parse_misc_run(&mut self) -> Result<(), EE> {
        loop {
            self.skip_ws();
            let rem = &self.src[self.pos..];
            if rem.starts_with(b"<!--") {
                let end = scan_comment_end(self.src, self.pos)?;
                self.emit_comment(self.pos + 4, end - self.pos - 7)?;
                self.pos = end;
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
        let ts = self.pos + 2;
        let (te, end, ds, t_asc) = scan_pi_span(self.src, self.pos)?;
        let dl = (end - 2) - ds;
        self.emit_src(
            ts,
            te - ts,
            NK::String,
            NR::Key,
            fl_if(t_asc, TF::PURE_ASCII),
        )?;
        let df = fl_if(self.src[ds..ds + dl].is_ascii(), TF::PURE_ASCII);
        self.emit_src(ds, dl, NK::Pi, NR::Value, df)?;
        self.pos = end;
        if !preserve {
            self.skip_trailing()?;
        }
        Ok(())
    }

    #[inline(always)]
    fn skip_trailing(&mut self) -> Result<(), EE> {
        match self.src.get(self.pos) {
            Some(&b'\n') => {
                self.pos += 1;
                Ok(())
            }
            Some(&b' ' | &b'\t' | &b'\r') => self.skip_trailing_slow(),
            Some(&b'<') if self.src.get(self.pos + 1) == Some(&b'!') => self.skip_trailing_slow(),
            _ => Ok(()),
        }
    }

    #[cold]
    fn skip_trailing_slow(&mut self) -> Result<(), EE> {
        let (save, mark, mut saw_c) = (self.pos, self.st.comments.len(), false);
        loop {
            let hws = self.pos;
            while matches!(self.src.get(self.pos), Some(b' ' | b'\t')) {
                self.pos += 1;
            }
            if matches!(self.src.get(self.pos), Some(b'\n' | b'\r')) {
                self.pos += eol_len(self.src, self.pos);
                break;
            }
            if self.src[self.pos..].starts_with(b"<!--") {
                let end = scan_comment_end(self.src, self.pos)?;
                if self.src[self.pos..end]
                    .iter()
                    .any(|&b| matches!(b, b'\n' | b'\r'))
                {
                    if !saw_c {
                        (self.pos, _) = (save, self.st.comments.truncate(mark));
                    }
                    break;
                }
                self.st.comments.push((self.pos + 4, end - self.pos - 7));
                (self.pos, saw_c) = (end, true);
                continue;
            }
            if (self.src.get(self.pos) == Some(&b'<') || self.pos >= self.src.len()) && saw_c {
                self.pos = hws;
                break;
            }
            self.pos = save;
            self.st.comments.truncate(mark);
            return Ok(());
        }
        for i in mark..self.st.comments.len() {
            let (s, l) = self.st.comments[i];
            self.emit_comment(s, l)?;
        }
        self.st.comments.truncate(mark);
        Ok(())
    }

    #[inline(always)]
    fn flush_text(&mut self) -> Result<(), EE> {
        if let Some((o, l, asc, ws)) = self.st.text_span.take() {
            let fl = fl_if(asc, TF::PURE_ASCII) | fl_if(ws, TF::IS_WS_ONLY);
            return self.emit_src(o, l, NK::Text, NR::Value, fl).map(|_| ());
        }
        if self.st.text_buf_on {
            return self.flush_buffered_text();
        }
        Ok(())
    }

    #[cold]
    fn flush_buffered_text(&mut self) -> Result<(), EE> {
        self.st.text_buf_on = false;
        let idx = self.next_idx()?;
        for span in self.st.cdata.drain(..) {
            self.st.facts.push(idx, FactKind::XmlCdata(span));
        }
        let fl = fl_if(self.st.text_buf.is_ascii(), TF::PURE_ASCII)
            | fl_if(
                self.st.text_buf.iter().all(|&b| is_xml_ws(b)),
                TF::IS_WS_ONLY,
            );
        let r = self
            .sink
            .on_scalar_bytes(self.regs, &self.st.text_buf, NK::Text, NR::Value, fl);
        self.st.text_buf.clear();
        self.chk(r)
    }

    #[cold]
    fn promote_text(&mut self) {
        if !self.st.text_buf_on {
            self.st.text_buf.clear();
            if let Some((o, l, _, _)) = self.st.text_span.take() {
                self.st.text_buf.extend_from_slice(&self.src[o..o + l]);
            }
            self.st.text_buf_on = true;
        }
    }

    fn parse_start_tag(&mut self) -> Result<(), EE> {
        if self.st.frames.len() >= self.max_depth {
            return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
        }
        let ns_s = self.pos + 1;
        let (ns_e, tag_col, tag_asc) = scan_name_end(self.src, ns_s)?;
        if ns_e == ns_s {
            return Err(EE::SyntaxError);
        }
        self.pos = ns_e;

        // Ultra-fast path: unprefixed zero-attribute start tag (`<title>`, `<owner>`, ...).
        if !tag_col && self.src.get(self.pos) == Some(&b'>') && self.st.ns.is_empty() {
            self.pos += 1;
            let tag_bytes = &self.src[ns_s..ns_e];
            let h16 = hash_name16(tag_bytes);
            let elem_idx = self.next_idx()?;
            let r = self.sink.on_open(
                self.regs,
                pack_element_lo(0, 0, node_ns::NONE, h16),
                NK::Element,
                NR::Value,
            );
            self.chk(r)?;
            self.emit_meta(
                (ns_s, ns_e),
                NK::String,
                NR::Key,
                fl_if(tag_asc, TF::PURE_ASCII),
                node_ns::NONE,
                h16,
            )?;
            let preserve = self.st.frames.last().is_some_and(|f| f.3);
            // Leaf-element fast path: `<title>plain text</title>` (skip frame/ns push+pop).
            if let Some(&b0) = self.src.get(self.pos)
                && !matches!(b0, b'<' | b' ' | b'\t' | b'\r' | b'\n')
            {
                let t_start = self.pos;
                let (t_end, t_asc, amp_or_cr, _) = scan_text_end(self.src, t_start)?;
                let close_name_s = t_end + 2;
                let close_gt = close_name_s + tag_bytes.len();
                if !amp_or_cr
                    && self.src.get(t_end..close_name_s) == Some(b"</")
                    && self.src.get(close_name_s..close_gt) == Some(tag_bytes)
                    && self.src.get(close_gt) == Some(&b'>')
                {
                    let fl = fl_if(t_asc, TF::PURE_ASCII);
                    self.emit_src(t_start, t_end - t_start, NK::Text, NR::Value, fl)?;
                    self.pos = close_gt + 1;
                    let r = self.sink.on_close(self.regs, self.pos as u64, NK::Element);
                    self.chk(r)?;
                    return if preserve {
                        Ok(())
                    } else {
                        self.skip_trailing()
                    };
                }
                self.pos = t_end;
                self.st.ns.enter_plain();
                self.st.frames.push((
                    (ns_s, ns_e),
                    elem_idx,
                    self.st.ns_stack.len() as u32,
                    preserve,
                ));
                if !amp_or_cr {
                    if self.src.get(t_end + 1) != Some(&b'!') {
                        let fl = fl_if(t_asc, TF::PURE_ASCII);
                        return self
                            .emit_src(t_start, t_end - t_start, NK::Text, NR::Value, fl)
                            .map(|_| ());
                    }
                    self.st.text_span = Some((t_start, t_end - t_start, t_asc, false));
                } else {
                    self.promote_text();
                    decode_xml_text_into(&self.src[t_start..t_end], &mut self.st.text_buf)?;
                }
                return Ok(());
            }
            self.st.ns.enter_plain();
            self.st.frames.push((
                (ns_s, ns_e),
                elem_idx,
                self.st.ns_stack.len() as u32,
                preserve,
            ));
            return if preserve {
                Ok(())
            } else {
                self.skip_trailing()
            };
        }

        self.st.attrs.clear();
        self.st.attr_buf.clear();
        let (mut any_xmlns, mut any_col, mut xml_space) = (false, tag_col, None);
        loop {
            let ws = self.pos;
            self.skip_ws();
            match self.src.get(self.pos) {
                Some(&b'>') => break,
                Some(&b'/') if self.src.get(self.pos + 1) == Some(&b'>') => break,
                _ => {}
            }
            let alo = self.pos;
            let (ahi, acol, aasc) = scan_name_end(self.src, alo)?;
            if alo == ws || ahi == alo {
                return Err(EE::SyntaxError);
            }
            self.pos = ahi;
            self.skip_ws();
            if self.src.get(self.pos) != Some(&b'=') {
                return Err(EE::SyntaxError);
            }
            self.pos += 1;
            self.skip_ws();
            let Some(&q @ (b'"' | b'\'')) = self.src.get(self.pos) else {
                return Err(EE::SyntaxError);
            };
            let vq = self.pos;
            let (vend, vasc, dec) = scan_attr_value_end(self.src, vq, q)?;
            self.pos = vend;
            let an = &self.src[alo..ahi];
            if !any_xmlns && an.first() == Some(&b'x') && an.starts_with(b"xmlns") {
                any_xmlns = true;
            }
            any_col |= acol;
            let (val, in_buf, f_asc) = if dec {
                let lo = self.st.attr_buf.len();
                decode_xml_into(&self.src[vq + 1..vend - 1], true, &mut self.st.attr_buf)?;
                let hi = self.st.attr_buf.len();
                ((lo, hi), true, self.st.attr_buf[lo..hi].is_ascii())
            } else {
                ((vq + 1, vend - 1), false, vasc)
            };
            if acol && an == b"xml:space" {
                let v = if in_buf {
                    &self.st.attr_buf[val.0..val.1]
                } else {
                    &self.src[val.0..val.1]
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
            self.st.attrs.push(((alo, ahi), val, fl));
        }

        let is_empty = self.src.get(self.pos) == Some(&b'/');
        self.pos += 1 + usize::from(is_empty);
        let (close_off, tag_name, ns_lo) = (
            self.pos,
            &self.src[ns_s..ns_e],
            self.st.ns_stack.len() as u32,
        );
        let (attr_cnt, elem_ns, elem_h16) = if !any_xmlns && !any_col {
            if self.st.attrs.len() <= 16 {
                for i in 1..self.st.attrs.len() {
                    let cur = &self.src[self.st.attrs[i].0.0..self.st.attrs[i].0.1];
                    if self.st.attrs[..i]
                        .iter()
                        .any(|p| &self.src[p.0.0..p.0.1] == cur)
                    {
                        return Err(EE::SyntaxError);
                    }
                }
            } else {
                let mut seen = BTreeSet::new();
                for a in &self.st.attrs {
                    if !seen.insert(&self.src[a.0.0..a.0.1]) {
                        return Err(EE::SyntaxError);
                    }
                }
            }
            if !is_empty {
                self.st.ns.enter_plain();
            }
            let ns_id = if self.st.ns.is_empty() {
                node_ns::NONE
            } else {
                intern_ns_uri(&mut self.st.facts, self.st.ns.resolve_default())
            };
            (self.st.attrs.len(), ns_id, hash_name16(tag_name))
        } else {
            self.validate_tag_with_ns(tag_name)?
        };

        let lo = pack_element_lo(
            attr_cnt.min(u16::MAX as usize) as u16,
            (self.st.ns_stack.len() - ns_lo as usize).min(u16::MAX as usize) as u16,
            elem_ns,
            elem_h16,
        );
        let elem_idx = self.next_idx()?;
        let r = self.sink.on_open(self.regs, lo, NK::Element, NR::Value);
        self.chk(r)?;
        self.emit_meta(
            (ns_s, ns_e),
            NK::String,
            NR::Key,
            fl_if(tag_asc, TF::PURE_ASCII),
            elem_ns,
            elem_h16,
        )?;
        if !any_xmlns && !any_col {
            for i in 0..self.st.attrs.len() {
                let (name, val, af) = self.st.attrs[i];
                let a_h16 = hash_name16(&self.src[name.0..name.1]);
                self.emit_attr_pair(name, val, af, node_ns::NONE, a_h16)?;
            }
        } else {
            for i in 0..self.st.attrs.len() {
                let (name, val, af) = self.st.attrs[i];
                let an = &self.src[name.0..name.1];
                if any_xmlns
                    && an.starts_with(b"xmlns")
                    && NamespaceTable::xmlns_prefix(an).is_some()
                {
                    continue;
                }
                let (a_ns, a_h16) = if (af & F_N_COL) == 0 {
                    (NamespaceId::EMPTY.compact_u8(), hash_name16(an))
                } else {
                    let (pfx, local) = NamespaceTable::split_qname(an);
                    (
                        intern_ns_uri(&mut self.st.facts, self.st.ns.resolve_prefix(pfx)),
                        hash_name16(local),
                    )
                };
                self.emit_attr_pair(name, val, af, a_ns, a_h16)?;
            }
        }

        let parent_preserve = self.st.frames.last().is_some_and(|f| f.3);
        let elem_preserve = xml_space.unwrap_or(parent_preserve);
        if is_empty {
            let r = self.sink.on_close(self.regs, close_off as u64, NK::Element);
            self.chk(r)?;
            if any_xmlns || any_col {
                self.st.ns.pop();
            }
            self.close_scope(elem_idx, ns_lo);
        } else {
            self.st
                .frames
                .push(((ns_s, ns_e), elem_idx, ns_lo, elem_preserve));
        }
        if !if is_empty {
            parent_preserve
        } else {
            elem_preserve
        } {
            self.skip_trailing()?;
        }
        Ok(())
    }

    #[cold]
    fn validate_tag_with_ns(&mut self, tag_name: &[u8]) -> Result<(usize, u8, u16), EE> {
        let (n, mut attr_cnt) = (self.st.attrs.len(), 0usize);
        if n == 0 {
            self.st.ns.push_and_validate_tag_parsed(tag_name, &[])?;
        } else {
            let (mut stack, mut heap) = ([(b"".as_slice(), b"".as_slice()); 8], Vec::new());
            let dst: &mut [(&[u8], &[u8])] = if n <= 8 {
                &mut stack[..n]
            } else {
                heap.resize(n, (b"".as_slice(), b"".as_slice()));
                &mut heap
            };
            for (slot, &(name, val, af)) in dst.iter_mut().zip(&self.st.attrs) {
                let av = if (af & F_IN_BUF) != 0 {
                    &self.st.attr_buf[val.0..val.1]
                } else {
                    &self.src[val.0..val.1]
                };
                *slot = (&self.src[name.0..name.1], av);
            }
            self.st.ns.push_and_validate_tag_parsed(tag_name, dst)?;
            for &(an, av) in dst.iter() {
                if an.starts_with(b"xmlns")
                    && let Some(dp) = NamespaceTable::xmlns_prefix(an)
                {
                    let ns_t = self.st.facts.namespaces_mut();
                    let (prefix, uri) = (ns_t.intern_prefix(dp), ns_t.intern_uri(av));
                    self.st.ns_stack.push(NsBinding { prefix, uri });
                } else {
                    attr_cnt += 1;
                }
            }
        }
        let (pfx, local) = NamespaceTable::split_qname(tag_name);
        let uri = if pfx.is_empty() {
            self.st.ns.resolve_default()
        } else {
            self.st.ns.resolve_prefix(pfx)
        };
        Ok((
            attr_cnt,
            intern_ns_uri(&mut self.st.facts, uri),
            hash_name16(local),
        ))
    }

    #[inline(always)]
    fn parse_content_step(&mut self) -> Result<(), EE> {
        let preserve = self.st.frames.last().is_some_and(|f| f.3);
        if *self.src.get(self.pos).ok_or(EE::SyntaxError)? != b'<' {
            let start = self.pos;
            let (end, asc, amp_or_cr, ws) = scan_text_end(self.src, start)?;
            self.pos = end;
            let in_char_data = self.st.text_span.is_some() || self.st.text_buf_on;
            if !preserve
                && ws
                && !in_char_data
                && (self.src.get(end + 1) != Some(&b'!')
                    || !self.src[end..].starts_with(b"<![CDATA["))
            {
                return Ok(());
            }
            if !in_char_data && !amp_or_cr {
                if self.src.get(end + 1) != Some(&b'!') {
                    let fl = fl_if(asc, TF::PURE_ASCII) | fl_if(ws, TF::IS_WS_ONLY);
                    return self
                        .emit_src(start, end - start, NK::Text, NR::Value, fl)
                        .map(|_| ());
                }
                self.st.text_span = Some((start, end - start, asc, ws));
            } else {
                self.promote_text();
                decode_xml_text_into(&self.src[start..end], &mut self.st.text_buf)?;
            }
            return Ok(());
        }
        match self.src.get(self.pos + 1).copied() {
            Some(b'/') => self.parse_close_tag(),
            Some(b'!') => self.parse_bang_content(),
            Some(b'?') => {
                self.flush_text()?;
                self.parse_pi(preserve)
            }
            _ => {
                self.flush_text()?;
                self.parse_start_tag()
            }
        }
    }

    #[cold]
    fn parse_bang_content(&mut self) -> Result<(), EE> {
        if self.src[self.pos..].starts_with(b"<!--") {
            self.flush_text()?;
            let end = scan_comment_end(self.src, self.pos)?;
            self.emit_comment(self.pos + 4, end - self.pos - 7)?;
            self.pos = end;
            return Ok(());
        }
        if self.src[self.pos..].starts_with(b"<![CDATA[") {
            let (inner, end) = (self.pos + 9, find_cdata_end(self.src, self.pos + 9)?);
            self.st
                .cdata
                .push(FactSpan::source(inner as u64, (end - 3 - inner) as u32));
            self.promote_text();
            decode_xml_cdata_into(&self.src[inner..end - 3], &mut self.st.text_buf);
            self.pos = end;
            return Ok(());
        }
        Err(EE::SyntaxError)
    }

    #[inline(always)]
    fn parse_close_tag(&mut self) -> Result<(), EE> {
        self.flush_text()?;
        let (name, elem_idx, ns_lo, _) = self.st.frames.pop().ok_or(EE::SyntaxError)?;
        let (ns, open_name) = (self.pos + 2, &self.src[name.0..name.1]);
        let fast_end = ns + open_name.len();
        if self.src.get(ns..fast_end) == Some(open_name) && self.src.get(fast_end) == Some(&b'>') {
            self.pos = fast_end + 1;
        } else {
            let (ne, _, _) = scan_name_end(self.src, ns)?;
            if ne == ns || &self.src[ns..ne] != open_name {
                return Err(EE::SyntaxError);
            }
            self.pos = ne;
            self.skip_ws();
            if self.src.get(self.pos) != Some(&b'>') {
                return Err(EE::SyntaxError);
            }
            self.pos += 1;
        }
        let r = self.sink.on_close(self.regs, self.pos as u64, NK::Element);
        self.chk(r)?;
        self.st.ns.pop();
        self.close_scope(elem_idx, ns_lo);
        if !self.st.frames.last().is_some_and(|f| f.3) {
            self.skip_trailing()?;
        }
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
        assert!(parse_xml_cst_with_depth(SourceBuf::from_utf8(deep.to_vec()).unwrap(), 2).is_err());
    }

    #[test]
    fn many_attributes_duplicate_check_is_non_quadratic() {
        use alloc::format;
        use alloc::string::String;

        let mut plain = String::from("<r");
        for i in 0..2_000 {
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
        for i in 0..2_000 {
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
