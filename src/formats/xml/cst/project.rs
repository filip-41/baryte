//! XML 1.0 + Namespaces `TreeTape`, `TreeFacts`, and `TapeProvenance` projector with
//! repeated-element virtual arrays.

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::vec::Vec;

use super::ns::NsScopeStack;
use super::{
    MAX_XML_DEPTH, attr_name_bytes, attr_raw_value_bytes, attr_value_token, decode_xml_attr,
    decode_xml_cdata_into, decode_xml_text_into, element_attrs, element_open_name_token,
    element_tag_name, root_element, split_pi_token,
};
use crate::model::cst::editor::TapeProvenance;
use crate::model::cst::layout::{EditError, XmlElement};
use crate::model::cst::tree::{ChildId, CstTree, NodeId, TokenId};
use crate::model::cst::{CstLimitError, SyntaxKind};
use crate::model::facts::{
    FactKind, FactSpan, NamespaceId, NamespaceTable, NsBinding, NsScope, PrefixId, TreeFacts,
    XmlAttr, XmlPi,
};
use crate::model::{
    DemandSink, NodeKind, NodeRole, SinkAction, TapeSink, TreeTape, node_flags as tape_flags,
};

/// Projects an XML [`CstTree`] into a [`TreeTape`], optional [`TreeFacts`], and
/// [`TapeProvenance`] vector.
///
/// The document projects as a 1-member object `{ "<root>": <value> }`. Sibling child elements
/// sharing the same raw tag name project in document order as a [`NodeKind::Array`] with
/// [`TapeProvenance::XmlVirtualArray`] provenance, while each array element maps back to its
/// concrete [`SyntaxKind::XML_ELEMENT`] CST node.
pub fn project_xml_tape(
    tree: &CstTree,
) -> Result<(TreeTape<'_>, Option<TreeFacts>, Vec<TapeProvenance>), EditError> {
    let doc_nid = tree.root();
    let root_elem = root_element(tree).ok_or(EditError::InvalidTarget)?;
    let mut sink = TapeSink::new(tree.source().as_bytes());
    let regs = sink.init_regs();
    let mut proj = XmlProjector {
        tree,
        sink,
        regs,
        facts: TreeFacts::new(),
        prov: Vec::new(),
        ns: NsScopeStack::new(),
        pending_scopes: Vec::new(),
        depth: 0,
    };

    // Document wrapper object (`{ "<root>": ... }`).
    let doc_lo = tree
        .first_token(doc_nid)
        .and_then(|t| tree.token(t))
        .map_or(0, |t| u64::from(t.span.offset()));
    proj.record_document_facts(doc_nid);
    proj.prov
        .push(TapeProvenance::Direct(ChildId::node(doc_nid)?));
    let open = proj
        .sink
        .on_open(proj.regs, doc_lo, NodeKind::Object, NodeRole::Value);
    proj.check_act(open)?;

    let root_name_tok = element_open_name_token(tree, root_elem).ok_or(EditError::InvalidTarget)?;
    proj.emit_token_key(root_name_tok)?;
    proj.emit_element(root_elem)?;

    let close_off = tree.source().len() as u64;
    let close = proj.sink.on_close(proj.regs, close_off, NodeKind::Object);
    proj.check_act(close)?;
    proj.sink.finish_regs(proj.regs);

    proj.finalize_namespaces();
    let tape = proj
        .sink
        .finish(close_off)
        .map_err(|_| EditError::Limit(CstLimitError::NodeLimitExceeded))?;
    proj.facts.finalize();
    Ok((
        tape,
        (!proj.facts.is_empty()).then_some(proj.facts),
        proj.prov,
    ))
}

struct XmlProjector<'a> {
    tree: &'a CstTree,
    sink: TapeSink<'a>,
    regs: <TapeSink<'a> as DemandSink>::Regs,
    facts: TreeFacts,
    prov: Vec<TapeProvenance>,
    ns: NsScopeStack,
    pending_scopes: Vec<(u32, u32, Vec<NsBinding>)>,
    depth: usize,
}

impl<'a> XmlProjector<'a> {
    #[inline]
    fn next_idx(&self) -> u32 {
        self.prov.len() as u32
    }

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

    fn finalize_namespaces(&mut self) {
        if self.pending_scopes.is_empty() {
            return;
        }
        self.pending_scopes.sort_by_key(|(node, _, _)| *node);
        let scopes = core::mem::take(&mut self.pending_scopes);
        for (node, end, bindings) in scopes {
            self.facts
                .push_namespace_scope(node, end, NsScope::NO_PARENT, &bindings);
        }
        self.facts.namespaces_mut().recompute_parents();
    }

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

    fn record_token_comments(&mut self, tid: TokenId, tape_idx: u32) {
        for &p in self
            .tree
            .leading_trivia(tid)
            .iter()
            .chain(self.tree.trailing_trivia(tid))
        {
            if p.kind().is_comment() {
                let span = if p.is_synth() {
                    let Some(s) = self.facts.push_arena(self.tree.trivia_bytes(p)) else {
                        continue;
                    };
                    s
                } else {
                    FactSpan::source(u64::from(p.offset()), p.len())
                };
                self.facts.push(tape_idx, FactKind::Comment(span));
            }
        }
    }

    fn record_pi_node(&mut self, pi_nid: NodeId, tape_idx: u32) {
        let Some(tid) = self.tree.first_token(pi_nid) else {
            return;
        };
        self.record_token_comments(tid, tape_idx);
        let raw = self.tree.token_bytes(tid);
        let Some((target, data)) = split_pi_token(raw) else {
            return;
        };
        let t_rel = target.as_ptr() as usize - raw.as_ptr() as usize;
        let d_rel = data.as_ptr() as usize - raw.as_ptr() as usize;
        if let (Some(t_span), Some(d_span)) = (
            self.span_for_token_slice(tid, t_rel, target.len()),
            self.span_for_token_slice(tid, d_rel, data.len()),
        ) {
            self.facts.push(
                tape_idx,
                FactKind::XmlPi(XmlPi {
                    target: t_span,
                    data: d_span,
                }),
            );
        }
    }

    fn record_document_facts(&mut self, doc_nid: NodeId) {
        for &c in self.tree.children_of(doc_nid) {
            if let Some(tid) = c.as_token() {
                self.record_token_comments(tid, 0);
            } else if let Some(nid) = c.as_node()
                && self
                    .tree
                    .node(nid)
                    .is_some_and(|n| n.syntax_kind() == SyntaxKind::XML_PI)
            {
                self.record_pi_node(nid, 0);
            }
        }
    }

    fn emit_token_key(&mut self, name_tok: TokenId) -> Result<(), EditError> {
        let tok = *self.tree.token(name_tok).ok_or(EditError::InvalidTarget)?;
        let raw = self.tree.token_bytes(name_tok);
        let fl = if raw.is_ascii() {
            tape_flags::PURE_ASCII
        } else {
            0
        };
        self.prov
            .push(TapeProvenance::Direct(ChildId::token(name_tok)?));
        let res = if tok.span.is_synth() {
            self.sink
                .on_scalar_bytes(self.regs, raw, NodeKind::String, NodeRole::Key, fl)
        } else {
            self.sink.on_scalar(
                self.regs,
                u64::from(tok.span.offset()),
                raw.len() as u32,
                NodeKind::String,
                NodeRole::Key,
                fl,
            )
        };
        self.check_act(res)
    }

    fn emit_text_key(&mut self, elem_nid: NodeId) -> Result<(), EditError> {
        self.prov
            .push(TapeProvenance::Direct(ChildId::node(elem_nid)?));
        let res = self.sink.on_scalar_bytes(
            self.regs,
            b"#text",
            NodeKind::String,
            NodeRole::Key,
            tape_flags::PURE_ASCII,
        );
        self.check_act(res)
    }

    fn emit_element(&mut self, elem_nid: NodeId) -> Result<(), EditError> {
        if self.depth >= MAX_XML_DEPTH {
            return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
        }
        self.depth += 1;
        let res = self.emit_element_inner(elem_nid);
        self.depth -= 1;
        res
    }

    fn emit_element_inner(&mut self, elem_nid: NodeId) -> Result<(), EditError> {
        let tape_idx = self.next_idx();
        let tag_name = element_tag_name(self.tree, elem_nid).ok_or(EditError::InvalidTarget)?;

        // Collect attributes, push namespace scope, and record XmlAttr/Namespace facts.
        let attr_nids = element_attrs(self.tree, elem_nid);
        let mut attr_pairs: Vec<(&[u8], Vec<u8>)> = Vec::with_capacity(attr_nids.len());
        for &anid in &attr_nids {
            let an = attr_name_bytes(self.tree, anid).ok_or(EditError::InvalidTarget)?;
            let raw_v = attr_raw_value_bytes(self.tree, anid).ok_or(EditError::InvalidTarget)?;
            attr_pairs.push((an, decode_xml_attr(raw_v)?));
        }
        let attr_refs: Vec<(&[u8], &[u8])> =
            attr_pairs.iter().map(|(n, v)| (*n, v.as_slice())).collect();
        self.ns.push_and_validate_tag(tag_name, &attr_refs)?;

        let mut ns_bindings = Vec::new();
        for (&anid, (an, decoded)) in attr_nids.iter().zip(attr_pairs.iter()) {
            if let Some(decl_pfx) = NamespaceTable::xmlns_prefix(an) {
                let pfx_id = self.facts.namespaces_mut().intern_prefix(decl_pfx);
                let uri_id = self.facts.namespaces_mut().intern_uri(decoded);
                ns_bindings.push(NsBinding {
                    prefix: pfx_id,
                    uri: uri_id,
                });
                continue;
            }
            let (a_pfx, _) = NamespaceTable::split_qname(an);
            let (prefix_id, ns_id) = if a_pfx.is_empty() {
                (PrefixId::NONE, NamespaceId::EMPTY)
            } else {
                let p_id = self.facts.namespaces_mut().intern_prefix(a_pfx);
                let u_id = self
                    .ns
                    .resolve_prefix(a_pfx)
                    .map_or(NamespaceId::EMPTY, |u| {
                        self.facts.namespaces_mut().intern_uri(u)
                    });
                (p_id, u_id)
            };
            let name_tok = self
                .tree
                .first_token(anid)
                .ok_or(EditError::InvalidTarget)?;
            let val_tok = attr_value_token(self.tree, anid).ok_or(EditError::InvalidTarget)?;
            let raw_v = attr_raw_value_bytes(self.tree, anid).ok_or(EditError::InvalidTarget)?;
            let name_span = self
                .span_for_token_slice(name_tok, 0, an.len())
                .ok_or(EditError::Limit(CstLimitError::NodeLimitExceeded))?;
            let val_span = if decoded.as_slice() == raw_v {
                self.span_for_token_slice(val_tok, 1, raw_v.len())
            } else {
                self.facts.push_arena(decoded)
            }
            .ok_or(EditError::Limit(CstLimitError::NodeLimitExceeded))?;
            self.facts.push(
                tape_idx,
                FactKind::XmlAttr(XmlAttr {
                    name: name_span,
                    value: val_span,
                    prefix: prefix_id,
                    ns: ns_id,
                    has_value: true,
                }),
            );
        }

        // Record comments on open/empty/close tags and direct PI/CDATA facts.
        for &c in self.tree.children_of(elem_nid) {
            let Some(cnid) = c.as_node() else { continue };
            match self.tree.node(cnid).map(|n| n.syntax_kind()) {
                Some(
                    SyntaxKind::XML_OPEN_TAG
                    | SyntaxKind::XML_EMPTY_TAG
                    | SyntaxKind::XML_CLOSE_TAG,
                ) => {
                    for &tc in self.tree.children_of(cnid) {
                        if let Some(tid) = tc.as_token() {
                            self.record_token_comments(tid, tape_idx);
                        }
                    }
                }
                Some(SyntaxKind::XML_PI) => self.record_pi_node(cnid, tape_idx),
                Some(SyntaxKind::XML_CDATA) => {
                    if let Some(tid) = self.tree.first_token(cnid) {
                        self.record_token_comments(tid, tape_idx);
                        let raw_len = self.tree.token_bytes(tid).len();
                        if raw_len >= 12
                            && let Some(span) = self.span_for_token_slice(tid, 9, raw_len - 12)
                        {
                            self.facts.push(tape_idx, FactKind::XmlCdata(span));
                        }
                    }
                }
                Some(SyntaxKind::XML_TEXT) => {
                    if let Some(tid) = self.tree.first_token(cnid) {
                        self.record_token_comments(tid, tape_idx);
                    }
                }
                _ => {}
            }
        }

        let has_child_elems = XmlElement::child_elements(self.tree, elem_nid)
            .next()
            .is_some();
        let emit_res = if has_child_elems {
            self.emit_element_object(elem_nid)
        } else {
            self.emit_element_scalar(elem_nid)
        };
        let end_idx = self.next_idx();
        self.ns.pop();
        if !ns_bindings.is_empty() {
            self.pending_scopes.push((tape_idx, end_idx, ns_bindings));
        }
        emit_res
    }

    fn emit_element_scalar(&mut self, elem_nid: NodeId) -> Result<(), EditError> {
        let mut text_nodes: Vec<(NodeId, SyntaxKind)> = Vec::new();
        for &c in self.tree.children_of(elem_nid) {
            if let Some(nid) = c.as_node()
                && let Some(kind) = self.tree.node(nid).map(|n| n.syntax_kind())
                && matches!(kind, SyntaxKind::XML_TEXT | SyntaxKind::XML_CDATA)
            {
                text_nodes.push((nid, kind));
            }
        }

        if text_nodes.is_empty() {
            let off = self
                .tree
                .first_token(elem_nid)
                .and_then(|t| self.tree.token(t))
                .map_or(0, |t| u64::from(t.span.offset()));
            self.prov
                .push(TapeProvenance::Direct(ChildId::node(elem_nid)?));
            let res = self
                .sink
                .on_scalar(self.regs, off, 0, NodeKind::Null, NodeRole::Value, 0);
            return self.check_act(res);
        }

        // Fast zero-copy path for a single source-backed text node needing no decoding.
        if text_nodes.len() == 1 && text_nodes[0].1 == SyntaxKind::XML_TEXT {
            let tid = self
                .tree
                .first_token(text_nodes[0].0)
                .ok_or(EditError::InvalidTarget)?;
            let tok = *self.tree.token(tid).ok_or(EditError::InvalidTarget)?;
            let raw = self.tree.token_bytes(tid);
            if !tok.span.is_synth() && !raw.contains(&b'&') && !raw.contains(&b'\r') {
                let fl = if raw.is_ascii() {
                    tape_flags::PURE_ASCII
                } else {
                    0
                };
                self.prov
                    .push(TapeProvenance::Direct(ChildId::node(elem_nid)?));
                let res = self.sink.on_scalar(
                    self.regs,
                    u64::from(tok.span.offset()),
                    raw.len() as u32,
                    NodeKind::String,
                    NodeRole::Value,
                    fl,
                );
                return self.check_act(res);
            }
        }

        let mut decoded = Vec::new();
        for (nid, kind) in text_nodes {
            let tid = self.tree.first_token(nid).ok_or(EditError::InvalidTarget)?;
            let raw = self.tree.token_bytes(tid);
            if kind == SyntaxKind::XML_CDATA {
                let inner = raw
                    .strip_prefix(b"<![CDATA[")
                    .and_then(|s| s.strip_suffix(b"]]>"))
                    .ok_or(EditError::SyntaxError)?;
                decode_xml_cdata_into(inner, &mut decoded);
            } else {
                decode_xml_text_into(raw, &mut decoded)?;
            }
        }
        let fl = if decoded.is_ascii() {
            tape_flags::PURE_ASCII
        } else {
            0
        };
        self.prov
            .push(TapeProvenance::Direct(ChildId::node(elem_nid)?));
        let res =
            self.sink
                .on_scalar_bytes(self.regs, &decoded, NodeKind::String, NodeRole::Value, fl);
        self.check_act(res)
    }

    fn emit_element_object(&mut self, elem_nid: NodeId) -> Result<(), EditError> {
        let lo = self
            .tree
            .first_token(elem_nid)
            .and_then(|t| self.tree.token(t))
            .map_or(0, |t| u64::from(t.span.offset()));
        self.prov
            .push(TapeProvenance::Direct(ChildId::node(elem_nid)?));
        let open = self
            .sink
            .on_open(self.regs, lo, NodeKind::Object, NodeRole::Value);
        self.check_act(open)?;

        // Group sibling elements by raw tag name (preserving order of first appearance) and
        // merge contiguous mixed-content text/CDATA runs under `#text`.
        enum EntryOrder {
            ElementGroup(usize),
            TextRuns,
        }
        let mut group_idx: BTreeMap<&[u8], usize> = BTreeMap::new();
        let mut elem_groups: Vec<Vec<NodeId>> = Vec::new();
        let mut text_runs: Vec<(NodeId, Vec<u8>)> = Vec::new();
        let mut order: Vec<EntryOrder> = Vec::new();
        let mut in_text_run = false;

        for &c in self.tree.children_of(elem_nid) {
            let Some(cnid) = c.as_node() else { continue };
            match self.tree.node(cnid).map(|n| n.syntax_kind()) {
                Some(SyntaxKind::XML_ELEMENT) => {
                    in_text_run = false;
                    let name = element_tag_name(self.tree, cnid).ok_or(EditError::InvalidTarget)?;
                    if let Some(&pos) = group_idx.get(name) {
                        elem_groups[pos].push(cnid);
                    } else {
                        let idx = elem_groups.len();
                        group_idx.insert(name, idx);
                        elem_groups.push(alloc::vec![cnid]);
                        order.push(EntryOrder::ElementGroup(idx));
                    }
                }
                Some(SyntaxKind::XML_TEXT) => {
                    let tid = self
                        .tree
                        .first_token(cnid)
                        .ok_or(EditError::InvalidTarget)?;
                    let raw = self.tree.token_bytes(tid);
                    if !in_text_run {
                        if text_runs.is_empty() {
                            order.push(EntryOrder::TextRuns);
                        }
                        text_runs.push((cnid, Vec::new()));
                        in_text_run = true;
                    }
                    if let Some((_, run)) = text_runs.last_mut() {
                        decode_xml_text_into(raw, run)?;
                    }
                }
                Some(SyntaxKind::XML_CDATA) => {
                    let tid = self
                        .tree
                        .first_token(cnid)
                        .ok_or(EditError::InvalidTarget)?;
                    let raw = self.tree.token_bytes(tid);
                    let inner = raw
                        .strip_prefix(b"<![CDATA[")
                        .and_then(|s| s.strip_suffix(b"]]>"))
                        .ok_or(EditError::SyntaxError)?;
                    if !in_text_run {
                        if text_runs.is_empty() {
                            order.push(EntryOrder::TextRuns);
                        }
                        text_runs.push((cnid, Vec::new()));
                        in_text_run = true;
                    }
                    if let Some((_, run)) = text_runs.last_mut() {
                        decode_xml_cdata_into(inner, run);
                    }
                }
                _ => {}
            }
        }

        for entry in order {
            match entry {
                EntryOrder::ElementGroup(idx) => {
                    let group = &elem_groups[idx];
                    let first = group[0];
                    let name_tok = element_open_name_token(self.tree, first)
                        .ok_or(EditError::InvalidTarget)?;
                    self.emit_token_key(name_tok)?;
                    if group.len() == 1 {
                        self.emit_element(first)?;
                    } else {
                        let arr_lo = self
                            .tree
                            .first_token(first)
                            .and_then(|t| self.tree.token(t))
                            .map_or(lo, |t| u64::from(t.span.offset()));
                        self.prov.push(TapeProvenance::XmlVirtualArray {
                            parent: elem_nid,
                            first_elem: first,
                        });
                        let a_open =
                            self.sink
                                .on_open(self.regs, arr_lo, NodeKind::Array, NodeRole::Value);
                        self.check_act(a_open)?;
                        for &member in group {
                            self.emit_element(member)?;
                        }
                        let a_close_off = group
                            .last()
                            .and_then(|&last| self.tree.last_token(last))
                            .and_then(|t| self.tree.token(t))
                            .map_or(arr_lo, |t| t.span.end() as u64);
                        let a_close = self.sink.on_close(self.regs, a_close_off, NodeKind::Array);
                        self.check_act(a_close)?;
                    }
                }
                EntryOrder::TextRuns => {
                    self.emit_text_key(elem_nid)?;
                    if text_runs.len() == 1 {
                        let (tnid, ref bytes) = text_runs[0];
                        let fl = if bytes.is_ascii() {
                            tape_flags::PURE_ASCII
                        } else {
                            0
                        };
                        self.prov.push(TapeProvenance::Direct(ChildId::node(tnid)?));
                        let res = self.sink.on_scalar_bytes(
                            self.regs,
                            bytes,
                            NodeKind::String,
                            NodeRole::Value,
                            fl,
                        );
                        self.check_act(res)?;
                    } else {
                        self.prov
                            .push(TapeProvenance::Direct(ChildId::node(elem_nid)?));
                        let a_open =
                            self.sink
                                .on_open(self.regs, lo, NodeKind::Array, NodeRole::Value);
                        self.check_act(a_open)?;
                        for (tnid, bytes) in &text_runs {
                            let fl = if bytes.is_ascii() {
                                tape_flags::PURE_ASCII
                            } else {
                                0
                            };
                            self.prov
                                .push(TapeProvenance::Direct(ChildId::node(*tnid)?));
                            let res = self.sink.on_scalar_bytes(
                                self.regs,
                                bytes,
                                NodeKind::String,
                                NodeRole::Value,
                                fl,
                            );
                            self.check_act(res)?;
                        }
                        let a_close = self.sink.on_close(self.regs, lo, NodeKind::Array);
                        self.check_act(a_close)?;
                    }
                }
            }
        }

        let close_off = self
            .tree
            .last_token(elem_nid)
            .and_then(|t| self.tree.token(t))
            .map_or(lo, |t| t.span.end() as u64);
        let close = self.sink.on_close(self.regs, close_off, NodeKind::Object);
        self.check_act(close)
    }
}
