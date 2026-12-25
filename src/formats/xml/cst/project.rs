//! XML 1.0 + Namespaces document-order Markup `TreeTape` projector and on-demand XML-to-JSON
//! serializer.

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::sync::Arc;
use alloc::vec::Vec;

use super::layout::XmlElement;
use super::ns::NsScopeStack;
use super::{
    attr_name_bytes, attr_raw_value_bytes, attr_value_token, decode_xml_attr,
    decode_xml_cdata_into, decode_xml_text_into, element_open_name_token, root_element,
    split_pi_token,
};
use crate::model::cst::editor::TapeProvenance;
use crate::model::cst::helpers::{emit_tape_json, has_comment};
use crate::model::cst::layout::EditError;
use crate::model::cst::tree::{ChildId, CstTree, NodeId, TokenId, TriviaPiece};
use crate::model::cst::{CstLimitError, SyntaxKind, TokenKind};
use crate::model::facts::{
    FactKind, FactSpan, NamespaceId, NamespaceTable, NsBinding, NsScope, NsScopeTable, TreeFacts,
};
use crate::model::{
    DemandSink, NodeKind, NodeRole, SinkAction, TapeSink, TreeTape, hash_name16,
    node_flags as tape_flags, node_ns, pack_element_lo,
};

/// Projects an XML [`CstTree`] into a canonical document-order Markup [`TreeTape`], optional
/// [`TreeFacts`], and [`TapeProvenance`] vector.
pub fn project_xml_tape(
    tree: &CstTree,
) -> Result<(TreeTape<'_>, Option<TreeFacts>, Vec<TapeProvenance>), EditError> {
    let root_elem = root_element(tree).ok_or(EditError::InvalidTarget)?;
    let mut sink = TapeSink::new(tree.source().as_bytes());
    let regs = sink.init_regs();
    let mut proj = XmlProjector {
        tree,
        sink,
        regs,
        facts: TreeFacts::with_seed(tree.index_seed()),
        prov: Vec::with_capacity(tree.nodes().len()),
        ns: NsScopeStack::new(),
        pending_scopes: Vec::new(),
        text_buf: Vec::new(),
    };
    proj.emit_document(tree.root(), root_elem)?;
    proj.sink.finish_regs(proj.regs);
    proj.finalize_namespaces();
    if !proj.facts.namespaces().is_empty() {
        proj.sink.set_ns_scopes(Arc::new(NsScopeTable::from_table(
            proj.facts.namespaces().clone(),
        )));
    }
    let tape = proj
        .sink
        .finish(tree.source().len() as u64)
        .map_err(|_| EditError::Limit(CstLimitError::NodeLimitExceeded))?;
    proj.facts.finalize();
    Ok((
        tape,
        (!proj.facts.is_empty()).then_some(proj.facts),
        proj.prov,
    ))
}

#[derive(Clone, Copy)]
enum PendingText {
    None,
    ZeroCopy(NodeId, u32, u32, bool),
    Buffered(NodeId),
}

struct ElemFrame<'a> {
    elem_nid: NodeId,
    elem_tape_idx: u32,
    elem_lo: u64,
    children: &'a [ChildId],
    child_pos: usize,
    ns_bindings: Vec<NsBinding>,
    pending_text: PendingText,
    pending_cdata: Vec<FactSpan>,
}

struct XmlProjector<'a> {
    tree: &'a CstTree,
    sink: TapeSink<'a>,
    regs: <TapeSink<'a> as DemandSink>::Regs,
    facts: TreeFacts,
    prov: Vec<TapeProvenance>,
    ns: NsScopeStack,
    pending_scopes: Vec<(u32, u32, Vec<NsBinding>)>,
    text_buf: Vec<u8>,
}

impl<'a> XmlProjector<'a> {
    #[inline]
    fn check_act(
        &mut self,
        res: (<TapeSink<'a> as DemandSink>::Regs, SinkAction),
    ) -> Result<(), EditError> {
        self.regs = res.0;
        if res.1 == SinkAction::Continue {
            Ok(())
        } else {
            Err(EditError::Limit(CstLimitError::NodeLimitExceeded))
        }
    }

    #[inline]
    fn emit_slice_flagged(
        &mut self,
        prov_cid: ChildId,
        zero_copy_off: Option<u64>,
        bytes: &[u8],
        kind: NodeKind,
        role: NodeRole,
        extra_flags: u16,
    ) -> Result<u32, EditError> {
        let idx = self.prov.len() as u32;
        let fl = extra_flags
            | if bytes.is_ascii() {
                tape_flags::PURE_ASCII
            } else {
                0
            };
        self.prov.push(TapeProvenance::Direct(prov_cid));
        let res = match zero_copy_off {
            Some(off) => self
                .sink
                .on_scalar(self.regs, off, bytes.len() as u32, kind, role, fl),
            None => self.sink.on_scalar_bytes(self.regs, bytes, kind, role, fl),
        };
        self.check_act(res)?;
        Ok(idx)
    }

    #[inline]
    fn emit_slice(
        &mut self,
        prov_cid: ChildId,
        zero_copy_off: Option<u64>,
        bytes: &[u8],
        kind: NodeKind,
        role: NodeRole,
    ) -> Result<(), EditError> {
        self.emit_slice_flagged(prov_cid, zero_copy_off, bytes, kind, role, 0)?;
        Ok(())
    }

    fn finalize_namespaces(&mut self) {
        if self.pending_scopes.is_empty() {
            return;
        }
        self.pending_scopes.sort_by_key(|(node, _, _)| *node);
        for (node, end, bindings) in core::mem::take(&mut self.pending_scopes) {
            self.facts
                .push_namespace_scope(node, end, NsScope::NO_PARENT, &bindings);
        }
        self.facts.namespaces_mut().recompute_parents();
    }

    #[inline]
    fn span_for_token_slice(&mut self, tid: TokenId, rel: usize, len: usize) -> Option<FactSpan> {
        let tok = self.tree.token(tid)?;
        let bytes = self.tree.token_bytes(tid).get(rel..rel + len)?;
        if tok.span.is_synth() {
            self.facts.push_arena(bytes)
        } else {
            Some(FactSpan::source(
                u64::from(tok.span.offset()) + rel as u64,
                len as u32,
            ))
        }
    }

    #[inline]
    fn trivia_for(&self, tid: TokenId, trailing: bool) -> &'a [TriviaPiece] {
        if trailing {
            self.tree.trailing_trivia(tid)
        } else {
            self.tree.leading_trivia(tid)
        }
    }

    #[inline]
    fn token_has_trivia_comments(&self, tid: TokenId, trailing: bool) -> bool {
        self.tree.token(tid).is_some_and(|t| t.has_comment())
            && has_comment(self.trivia_for(tid, trailing))
    }

    #[inline]
    fn emit_trivia_comments(
        &mut self,
        tid: TokenId,
        trailing: bool,
        owner: NodeId,
    ) -> Result<(), EditError> {
        if !self.tree.token(tid).is_some_and(|t| t.has_comment()) {
            return Ok(());
        }
        for &p in self.trivia_for(tid, trailing) {
            if p.kind().is_comment() {
                self.emit_comment_piece(p, owner)?;
            }
        }
        Ok(())
    }

    fn flush_and_emit_comments(
        &mut self,
        frame: &mut ElemFrame<'a>,
        tid: TokenId,
        trailing: bool,
    ) -> Result<(), EditError> {
        if self.token_has_trivia_comments(tid, trailing) {
            self.flush_pending_text(&mut frame.pending_text, &mut frame.pending_cdata)?;
            self.emit_trivia_comments(tid, trailing, frame.elem_nid)?;
        }
        Ok(())
    }

    #[cold]
    fn emit_comment_piece(&mut self, p: TriviaPiece, owner: NodeId) -> Result<(), EditError> {
        let raw = self.tree.trivia_bytes(p);
        let (body, rel_off) = if raw.starts_with(b"<!--") && raw.ends_with(b"-->") && raw.len() >= 7
        {
            (&raw[4..raw.len() - 3], 4u64)
        } else {
            (raw, 0u64)
        };
        let off = (!p.is_synth()).then(|| u64::from(p.offset()) + rel_off);
        self.emit_slice(
            ChildId::node(owner)?,
            off,
            body,
            NodeKind::Comment,
            NodeRole::Value,
        )
    }

    fn emit_pi_node(&mut self, pi_nid: NodeId, owner: NodeId) -> Result<(), EditError> {
        let tid = self
            .tree
            .first_token(pi_nid)
            .ok_or(EditError::InvalidTarget)?;
        self.emit_trivia_comments(tid, false, owner)?;
        let tok = *self.tree.token(tid).ok_or(EditError::InvalidTarget)?;
        if tok.token_kind() != TokenKind::DIRECTIVE {
            let raw = self.tree.token_bytes(tid);
            let (target, data) = split_pi_token(raw).ok_or(EditError::SyntaxError)?;
            let base = raw.as_ptr() as usize;
            let cid = ChildId::node(pi_nid)?;
            let off_of = |s: &[u8]| {
                (!tok.span.is_synth())
                    .then(|| u64::from(tok.span.offset()) + (s.as_ptr() as usize - base) as u64)
            };
            self.emit_slice(cid, off_of(target), target, NodeKind::String, NodeRole::Key)?;
            self.emit_slice(cid, off_of(data), data, NodeKind::Pi, NodeRole::Value)?;
        }
        self.emit_trivia_comments(tid, true, owner)
    }

    fn record_doctype_node(
        &mut self,
        doctype_nid: NodeId,
        doc_nid: NodeId,
    ) -> Result<(), EditError> {
        let Some(ft) = self.tree.first_token(doctype_nid) else {
            return Ok(());
        };
        self.emit_trivia_comments(ft, false, doc_nid)?;
        let lt = self.tree.last_token(doctype_nid).unwrap_or(ft);
        let (span, zero_copy_off, raw_buf) = match (self.tree.token(ft), self.tree.token(lt)) {
            (Some(st), Some(et))
                if !st.span.is_synth()
                    && !et.span.is_synth()
                    && et.span.end() >= st.span.offset() as usize =>
            {
                let off = u64::from(st.span.offset());
                let len = et.span.end() - st.span.offset() as usize;
                let s = u32::try_from(len).ok().map(|l| FactSpan::source(off, l));
                (s, Some((off, len)), Vec::new())
            }
            _ => {
                let mut raw = Vec::new();
                for &c in self.tree.children_of(doctype_nid) {
                    if let Some(t) = c.as_token() {
                        raw.extend_from_slice(self.tree.token_bytes(t));
                    }
                }
                let s = self.facts.push_arena(&raw);
                (s, None, raw)
            }
        };
        if let Some(s) = span {
            self.facts.push(0, FactKind::XmlDoctype(s));
        }
        let cid = ChildId::node(doctype_nid)?;
        match zero_copy_off {
            Some((off, len)) => {
                let bytes = &self.tree.source().as_bytes()[off as usize..off as usize + len];
                self.emit_slice(cid, Some(off), bytes, NodeKind::Doctype, NodeRole::Value)?;
            }
            None => {
                self.emit_slice(cid, None, &raw_buf, NodeKind::Doctype, NodeRole::Value)?;
            }
        }
        self.emit_trivia_comments(lt, true, doc_nid)
    }

    fn emit_document(&mut self, doc_nid: NodeId, root_elem: NodeId) -> Result<(), EditError> {
        let doc_lo = self
            .tree
            .first_token(doc_nid)
            .and_then(|t| self.tree.token(t))
            .map_or(0, |t| u64::from(t.span.offset()));
        self.prov
            .push(TapeProvenance::Direct(ChildId::node(doc_nid)?));
        let open = self
            .sink
            .on_open(self.regs, doc_lo, NodeKind::Document, NodeRole::Value);
        self.check_act(open)?;

        if self.tree.is_kind(doc_nid, SyntaxKind::XML_DOCUMENT) {
            for &c in self.tree.children_of(doc_nid) {
                if let Some(tid) = c.as_token() {
                    self.emit_trivia_comments(tid, false, doc_nid)?;
                    self.emit_trivia_comments(tid, true, doc_nid)?;
                } else if let Some(nid) = c.as_node() {
                    match self.tree.kind_of(nid) {
                        Some(SyntaxKind::XML_PI) => self.emit_pi_node(nid, doc_nid)?,
                        Some(SyntaxKind::XML_DOCTYPE) => self.record_doctype_node(nid, doc_nid)?,
                        Some(SyntaxKind::XML_ELEMENT) => self.emit_root_elem(nid, doc_nid)?,
                        _ => {}
                    }
                }
            }
        } else {
            self.emit_root_elem(root_elem, doc_nid)?;
        }
        let close = self.sink.on_close(
            self.regs,
            self.tree.source().len() as u64,
            NodeKind::Document,
        );
        self.check_act(close)
    }

    fn emit_root_elem(&mut self, elem: NodeId, doc_nid: NodeId) -> Result<(), EditError> {
        if let Some(ft) = self.tree.first_token(elem) {
            self.emit_trivia_comments(ft, false, doc_nid)?;
        }
        self.emit_element_iterative(elem)?;
        if let Some(lt) = self.tree.last_token(elem) {
            self.emit_trivia_comments(lt, true, doc_nid)?;
        }
        Ok(())
    }

    #[inline]
    fn emit_token_key(&mut self, name_tok: TokenId) -> Result<(), EditError> {
        let tok = *self.tree.token(name_tok).ok_or(EditError::InvalidTarget)?;
        let raw = self.tree.token_bytes(name_tok);
        let off = (!tok.span.is_synth()).then(|| u64::from(tok.span.offset()));
        self.emit_slice(
            ChildId::token(name_tok)?,
            off,
            raw,
            NodeKind::String,
            NodeRole::Key,
        )
    }

    #[inline]
    fn promote_pending_text_to_buf(&mut self, pending: &mut PendingText, next_cnid: NodeId) {
        match *pending {
            PendingText::None => {
                self.text_buf.clear();
                *pending = PendingText::Buffered(next_cnid);
            }
            PendingText::ZeroCopy(cnid, offset, len, _) => {
                self.text_buf.clear();
                let lo = offset as usize;
                self.text_buf
                    .extend_from_slice(&self.tree.source().as_bytes()[lo..lo + len as usize]);
                *pending = PendingText::Buffered(cnid);
            }
            PendingText::Buffered(_) => {}
        }
    }

    fn flush_pending_text(
        &mut self,
        pending: &mut PendingText,
        pending_cdata: &mut Vec<FactSpan>,
    ) -> Result<(), EditError> {
        let is_xml_ws = |b: &[u8]| b.iter().all(|&c| matches!(c, b' ' | b'\t' | b'\r' | b'\n'));
        match core::mem::replace(pending, PendingText::None) {
            PendingText::None => Ok(()),
            PendingText::ZeroCopy(cnid, offset, len, is_ascii) => {
                let lo = offset as usize;
                let slice = &self.tree.source().as_bytes()[lo..lo + len as usize];
                let mut fl = if is_ascii { tape_flags::PURE_ASCII } else { 0 };
                if is_xml_ws(slice) {
                    fl |= tape_flags::IS_WS_ONLY;
                }
                self.prov.push(TapeProvenance::Direct(ChildId::node(cnid)?));
                let res = self.sink.on_scalar(
                    self.regs,
                    u64::from(offset),
                    len,
                    NodeKind::Text,
                    NodeRole::Value,
                    fl,
                );
                self.check_act(res)
            }
            PendingText::Buffered(first_cnid) => {
                let text_idx = self.prov.len() as u32;
                for span in pending_cdata.drain(..) {
                    self.facts.push(text_idx, FactKind::XmlCdata(span));
                }
                let mut fl = if self.text_buf.is_ascii() {
                    tape_flags::PURE_ASCII
                } else {
                    0
                };
                if is_xml_ws(&self.text_buf) {
                    fl |= tape_flags::IS_WS_ONLY;
                }
                self.prov
                    .push(TapeProvenance::Direct(ChildId::node(first_cnid)?));
                let res = self.sink.on_scalar_bytes(
                    self.regs,
                    &self.text_buf,
                    NodeKind::Text,
                    NodeRole::Value,
                    fl,
                );
                self.text_buf.clear();
                self.check_act(res)
            }
        }
    }

    fn open_element_frame(&mut self, elem_nid: NodeId) -> Result<ElemFrame<'a>, EditError> {
        let elem_tape_idx = self.prov.len() as u32;
        let tag_nid = XmlElement::tag_node(self.tree, elem_nid).ok_or(EditError::InvalidTarget)?;
        let tag_name_tok =
            element_open_name_token(self.tree, elem_nid).ok_or(EditError::InvalidTarget)?;
        let tag_name = self.tree.token_bytes(tag_name_tok);
        let elem_lo = self
            .tree
            .first_token(elem_nid)
            .and_then(|t| self.tree.token(t))
            .map_or(0, |t| u64::from(t.span.offset()));

        let mut attr_items = Vec::new();
        for &c in self.tree.children_of(tag_nid) {
            if let Some(anid) = c
                .as_node()
                .filter(|&n| self.tree.is_kind(n, SyntaxKind::XML_ATTR))
            {
                let an = attr_name_bytes(self.tree, anid).ok_or(EditError::InvalidTarget)?;
                let raw_v =
                    attr_raw_value_bytes(self.tree, anid).ok_or(EditError::InvalidTarget)?;
                attr_items.push((anid, an, decode_xml_attr(raw_v)?));
            }
        }
        let mut ns_bindings = Vec::new();
        let mut attr_count = 0usize;
        if attr_items.is_empty() {
            self.ns.push_and_validate_tag_parsed(tag_name, &[])?;
        } else {
            let attr_refs: Vec<(&[u8], &[u8])> = attr_items
                .iter()
                .map(|(_, n, v)| (*n, v.as_ref()))
                .collect();
            self.ns.push_and_validate_tag_parsed(tag_name, &attr_refs)?;
            for (_, an, decoded) in &attr_items {
                if an.starts_with(b"xmlns")
                    && let Some(decl_pfx) = NamespaceTable::xmlns_prefix(an)
                {
                    let prefix = self.facts.namespaces_mut().intern_prefix(decl_pfx);
                    let uri = self.facts.namespaces_mut().intern_uri(decoded.as_ref());
                    ns_bindings.push(NsBinding { prefix, uri });
                } else {
                    attr_count += 1;
                }
            }
        }

        let (tag_pfx, tag_local) = NamespaceTable::split_qname(tag_name);
        let elem_ns_uri = if tag_pfx.is_empty() {
            self.ns.resolve_default()
        } else {
            self.ns.resolve_prefix(tag_pfx)
        };
        let elem_ns_id = elem_ns_uri.map_or(node_ns::NONE, |u| {
            self.facts.namespaces_mut().intern_uri(u).compact_u8()
        });
        let elem_hash16 = hash_name16(tag_local);
        let packed_lo = pack_element_lo(
            attr_count.min(u16::MAX as usize) as u16,
            ns_bindings.len().min(u16::MAX as usize) as u16,
            elem_ns_id,
            elem_hash16,
        );

        self.prov
            .push(TapeProvenance::Direct(ChildId::node(elem_nid)?));
        let open = self
            .sink
            .on_open(self.regs, packed_lo, NodeKind::Element, NodeRole::Value);
        self.check_act(open)?;
        let tag_key_idx = self.prov.len() as u32;
        self.emit_token_key(tag_name_tok)?;
        self.sink
            .set_node_meta(self.regs, tag_key_idx, elem_ns_id, elem_hash16);

        for (anid, an, decoded) in &attr_items {
            if an.starts_with(b"xmlns") && NamespaceTable::xmlns_prefix(an).is_some() {
                continue;
            }
            let (a_pfx, a_local) = NamespaceTable::split_qname(an);
            // Per XML Namespaces 1.0 §6.2, unprefixed attributes never inherit the default namespace.
            let attr_ns_id = if a_pfx.is_empty() {
                NamespaceId::EMPTY.compact_u8()
            } else {
                self.ns.resolve_prefix(a_pfx).map_or(node_ns::NONE, |u| {
                    self.facts.namespaces_mut().intern_uri(u).compact_u8()
                })
            };
            let attr_hash16 = hash_name16(a_local);
            let name_tok = self
                .tree
                .first_token(*anid)
                .ok_or(EditError::InvalidTarget)?;
            let val_tok = attr_value_token(self.tree, *anid).ok_or(EditError::InvalidTarget)?;
            let val_rec = *self.tree.token(val_tok).ok_or(EditError::InvalidTarget)?;
            let attr_key_idx = self.prov.len() as u32;
            self.emit_token_key(name_tok)?;
            self.sink
                .set_node_meta(self.regs, attr_key_idx, attr_ns_id, attr_hash16);
            let off = (!val_rec.span.is_synth() && matches!(decoded, Cow::Borrowed(_)))
                .then(|| u64::from(val_rec.span.offset()) + 1);
            let extra_fl = if attr_ns_id == node_ns::HTML {
                tape_flags::IS_HTML_NS
            } else {
                0
            };
            let attr_val_idx = self.emit_slice_flagged(
                ChildId::node(*anid)?,
                off,
                decoded.as_ref(),
                NodeKind::Attr,
                NodeRole::Value,
                extra_fl,
            )?;
            self.sink
                .set_node_meta(self.regs, attr_val_idx, attr_ns_id, attr_hash16);
        }

        Ok(ElemFrame {
            elem_nid,
            elem_tape_idx,
            elem_lo,
            children: self.tree.children_of(elem_nid),
            child_pos: 0,
            ns_bindings,
            pending_text: PendingText::None,
            pending_cdata: Vec::new(),
        })
    }

    fn emit_element_iterative(&mut self, root_elem: NodeId) -> Result<(), EditError> {
        let mut frames = Vec::with_capacity(32);
        frames.push(self.open_element_frame(root_elem)?);

        while let Some(frame) = frames.last_mut() {
            if frame.child_pos >= frame.children.len() {
                let mut done = frames.pop().unwrap();
                self.flush_pending_text(&mut done.pending_text, &mut done.pending_cdata)?;
                let close_off = self
                    .tree
                    .last_token(done.elem_nid)
                    .and_then(|t| self.tree.token(t))
                    .map_or(done.elem_lo, |t| t.span.end() as u64);
                let close = self.sink.on_close(self.regs, close_off, NodeKind::Element);
                self.check_act(close)?;
                let end_idx = self.prov.len() as u32;
                self.ns.pop();
                if !done.ns_bindings.is_empty() {
                    self.pending_scopes
                        .push((done.elem_tape_idx, end_idx, done.ns_bindings));
                }
                if let Some(parent) = frames.last()
                    && let Some(lt) = self.tree.last_token(done.elem_nid)
                {
                    self.emit_trivia_comments(lt, true, parent.elem_nid)?;
                }
                continue;
            }

            let c = frame.children[frame.child_pos];
            frame.child_pos += 1;
            let Some(cnid) = c.as_node() else { continue };
            let elem_nid = frame.elem_nid;

            match self.tree.kind_of(cnid) {
                Some(SyntaxKind::XML_OPEN_TAG) => {
                    if let Some(gt) = self.tree.last_child_token(cnid) {
                        self.flush_and_emit_comments(frame, gt, true)?;
                    }
                }
                Some(SyntaxKind::XML_CLOSE_TAG) => {
                    if let Some(clt) = self.tree.first_token(cnid) {
                        self.flush_and_emit_comments(frame, clt, false)?;
                    }
                }
                Some(SyntaxKind::XML_ELEMENT) => {
                    self.flush_pending_text(&mut frame.pending_text, &mut frame.pending_cdata)?;
                    if let Some(ft) = self.tree.first_token(cnid) {
                        self.emit_trivia_comments(ft, false, elem_nid)?;
                    }
                    frames.push(self.open_element_frame(cnid)?);
                }
                Some(SyntaxKind::XML_TEXT) => {
                    let tid = self
                        .tree
                        .first_token(cnid)
                        .ok_or(EditError::InvalidTarget)?;
                    self.flush_and_emit_comments(frame, tid, false)?;
                    let tok = *self.tree.token(tid).ok_or(EditError::InvalidTarget)?;
                    let raw = self.tree.token_bytes(tid);
                    if matches!(frame.pending_text, PendingText::None)
                        && !tok.span.is_synth()
                        && !raw.contains(&b'&')
                        && !raw.contains(&b'\r')
                    {
                        frame.pending_text = PendingText::ZeroCopy(
                            cnid,
                            tok.span.offset(),
                            raw.len() as u32,
                            raw.is_ascii(),
                        );
                    } else {
                        self.promote_pending_text_to_buf(&mut frame.pending_text, cnid);
                        decode_xml_text_into(raw, &mut self.text_buf)?;
                    }
                    self.flush_and_emit_comments(frame, tid, true)?;
                }
                Some(SyntaxKind::XML_CDATA) => {
                    let tid = self
                        .tree
                        .first_token(cnid)
                        .ok_or(EditError::InvalidTarget)?;
                    self.flush_and_emit_comments(frame, tid, false)?;
                    let raw = self.tree.token_bytes(tid);
                    let inner = raw
                        .strip_prefix(b"<![CDATA[")
                        .and_then(|s| s.strip_suffix(b"]]>"))
                        .ok_or(EditError::SyntaxError)?;
                    if raw.len() >= 12
                        && let Some(span) = self.span_for_token_slice(tid, 9, raw.len() - 12)
                    {
                        frame.pending_cdata.push(span);
                    }
                    self.promote_pending_text_to_buf(&mut frame.pending_text, cnid);
                    decode_xml_cdata_into(inner, &mut self.text_buf);
                    self.flush_and_emit_comments(frame, tid, true)?;
                }
                Some(SyntaxKind::XML_PI) => {
                    self.flush_pending_text(&mut frame.pending_text, &mut frame.pending_cdata)?;
                    self.emit_pi_node(cnid, elem_nid)?;
                }
                _ => {}
            }
        }
        Ok(())
    }
}

/// On-demand XML-as-JSON view: serializes a document-order Markup [`TreeTape`] into strict
/// RFC 8259 JSON bytes (`{ "<root>": ... }`), grouping repeated sibling elements into JSON arrays
/// and mixed-content text runs under `"#text"` without modifying the canonical XML [`TreeTape`].
pub fn xml_tape_to_json_bytes(tape: &TreeTape<'_>) -> Result<Vec<u8>, EditError> {
    if !matches!(
        tape.nodes().first().and_then(|n| n.kind()),
        Some(NodeKind::Document | NodeKind::Element)
    ) {
        return Err(EditError::InvalidTarget);
    }
    let mut out = Vec::with_capacity(tape.src().len());
    emit_tape_json(tape, &mut out)?;
    Ok(out)
}
