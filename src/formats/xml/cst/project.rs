//! XML 1.0 + Namespaces document-order Markup `TreeTape` projector and on-demand XML-to-JSON
//! serializer.

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use super::layout::XmlElement;
use super::ns::NsScopeStack;
use super::{
    MAX_XML_DEPTH, attr_name_bytes, attr_raw_value_bytes, attr_value_token, decode_xml_attr,
    decode_xml_cdata_into, decode_xml_text_into, element_open_name_token, root_element,
    split_pi_token,
};
use crate::model::cst::editor::TapeProvenance;
use crate::model::cst::helpers::format_quoted_string;
use crate::model::cst::layout::{EditError, QuoteStyle};
use crate::model::cst::tree::{ChildId, CstTree, NodeId, TokenId, TriviaPiece};
use crate::model::cst::{CstLimitError, SyntaxKind};
use crate::model::facts::{
    FactKind, FactSpan, NamespaceId, NamespaceTable, NsBinding, NsScope, PrefixId, TreeFacts,
    XmlAttr, XmlPi,
};
use crate::model::{
    DemandSink, NodeKind, NodeRole, SinkAction, TapeSink, TreeTape, node_flags as tape_flags,
};

/// Projects an XML [`CstTree`] into a canonical document-order Markup [`TreeTape`], optional
/// [`TreeFacts`], and [`TapeProvenance`] vector.
///
/// The root node (`nodes[0]`) is the document's root [`NodeKind::Element`]. Every element lays out
/// its tag name (`String(Key)`), attributes (`(String(Key), Attr(Value))`), and interleaved child
/// [`NodeKind::Element`], [`NodeKind::Text`], [`NodeKind::Comment`], and
/// `(String(Key), Pi(Value))` nodes in exact document order.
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
        facts: TreeFacts::with_seed(tree.index_seed()),
        prov: Vec::with_capacity(tree.nodes().len()),
        ns: NsScopeStack::new(),
        pending_scopes: Vec::new(),
        scratch: Vec::new(),
        depth: 0,
    };

    proj.record_document_facts(doc_nid);
    proj.emit_element(root_elem)?;

    proj.sink.finish_regs(proj.regs);
    let close_off = tree.source().len() as u64;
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

type ProjectedAttr<'a> = (NodeId, &'a [u8], Cow<'a, [u8]>);

struct XmlProjector<'a> {
    tree: &'a CstTree,
    sink: TapeSink<'a>,
    regs: <TapeSink<'a> as DemandSink>::Regs,
    facts: TreeFacts,
    prov: Vec<TapeProvenance>,
    ns: NsScopeStack,
    pending_scopes: Vec<(u32, u32, Vec<NsBinding>)>,
    scratch: Vec<u8>,
    depth: usize,
}

impl<'a> XmlProjector<'a> {
    #[inline]
    fn next_idx(&self) -> u32 {
        self.prov.len() as u32
    }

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
    fn record_token_comments_as_facts(&mut self, tid: TokenId, tape_idx: u32) {
        if !self.tree.token(tid).is_some_and(|t| t.has_comment()) {
            return;
        }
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

    #[inline]
    fn emit_trivia_comments(
        &mut self,
        tid: TokenId,
        trailing: bool,
        owner_node: NodeId,
    ) -> Result<(), EditError> {
        if !self.tree.token(tid).is_some_and(|t| t.has_comment()) {
            return Ok(());
        }
        let trivia = if trailing {
            self.tree.trailing_trivia(tid)
        } else {
            self.tree.leading_trivia(tid)
        };
        for &p in trivia {
            if p.kind().is_comment() {
                self.emit_comment_piece(p, owner_node)?;
            }
        }
        Ok(())
    }

    #[cold]
    fn emit_comment_piece(&mut self, p: TriviaPiece, owner_node: NodeId) -> Result<(), EditError> {
        let tape_idx = self.next_idx();
        let raw = self.tree.trivia_bytes(p);
        let fl = if raw.is_ascii() {
            tape_flags::PURE_ASCII
        } else {
            0
        };
        let span = if p.is_synth() {
            self.facts.push_arena(raw)
        } else {
            Some(FactSpan::source(u64::from(p.offset()), p.len()))
        };
        if let Some(s) = span {
            self.facts.push(tape_idx, FactKind::Comment(s));
        }
        self.prov
            .push(TapeProvenance::Direct(ChildId::node(owner_node)?));
        let res = if p.is_synth() {
            self.sink
                .on_scalar_bytes(self.regs, raw, NodeKind::Comment, NodeRole::Value, fl)
        } else {
            self.sink.on_scalar(
                self.regs,
                u64::from(p.offset()),
                p.len(),
                NodeKind::Comment,
                NodeRole::Value,
                fl,
            )
        };
        self.check_act(res)
    }

    fn record_pi_fact(&mut self, pi_nid: NodeId, tape_idx: u32) {
        let Some(tid) = self.tree.first_token(pi_nid) else {
            return;
        };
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
                self.record_token_comments_as_facts(tid, 0);
            } else if let Some(nid) = c.as_node() {
                match self.tree.node(nid).map(|n| n.syntax_kind()) {
                    Some(SyntaxKind::XML_PI) => {
                        if let Some(tid) = self.tree.first_token(nid) {
                            self.record_token_comments_as_facts(tid, 0);
                        }
                        self.record_pi_fact(nid, 0);
                    }
                    Some(SyntaxKind::XML_ELEMENT) => {
                        // Record prolog comments attached to root `<` and epilog comments attached
                        // to root `>`/`/>` against node 0.
                        if let Some(ft) = self.tree.first_token(nid)
                            && self.tree.token(ft).is_some_and(|t| t.has_comment())
                        {
                            for &p in self.tree.leading_trivia(ft) {
                                if p.kind().is_comment() {
                                    let span = if p.is_synth() {
                                        self.facts.push_arena(self.tree.trivia_bytes(p))
                                    } else {
                                        Some(FactSpan::source(u64::from(p.offset()), p.len()))
                                    };
                                    if let Some(s) = span {
                                        self.facts.push(0, FactKind::Comment(s));
                                    }
                                }
                            }
                        }
                        if let Some(lt) = self.tree.last_token(nid)
                            && self.tree.token(lt).is_some_and(|t| t.has_comment())
                        {
                            for &p in self.tree.trailing_trivia(lt) {
                                if p.kind().is_comment() {
                                    let span = if p.is_synth() {
                                        self.facts.push_arena(self.tree.trivia_bytes(p))
                                    } else {
                                        Some(FactSpan::source(u64::from(p.offset()), p.len()))
                                    };
                                    if let Some(s) = span {
                                        self.facts.push(0, FactKind::Comment(s));
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    #[inline]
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
        let elem_tape_idx = self.next_idx();
        let tag_nid = XmlElement::tag_node(self.tree, elem_nid).ok_or(EditError::InvalidTarget)?;
        let tag_name_tok =
            element_open_name_token(self.tree, elem_nid).ok_or(EditError::InvalidTarget)?;
        let tag_name = self.tree.token_bytes(tag_name_tok);
        let elem_lo = self
            .tree
            .first_token(elem_nid)
            .and_then(|t| self.tree.token(t))
            .map_or(0, |t| u64::from(t.span.offset()));

        // Open `NodeKind::Element` and emit its tag QName as `String(Key)`.
        self.prov
            .push(TapeProvenance::Direct(ChildId::node(elem_nid)?));
        let open = self
            .sink
            .on_open(self.regs, elem_lo, NodeKind::Element, NodeRole::Value);
        self.check_act(open)?;
        self.emit_token_key(tag_name_tok)?;

        // Collect attributes with zero-copy `Cow` decoding and validate W3C Namespaces 1.0.
        let mut attr_items: Vec<ProjectedAttr<'a>> = Vec::new();
        for &c in self.tree.children_of(tag_nid) {
            if let Some(anid) = c.as_node()
                && self
                    .tree
                    .node(anid)
                    .is_some_and(|n| n.syntax_kind() == SyntaxKind::XML_ATTR)
            {
                let an = attr_name_bytes(self.tree, anid).ok_or(EditError::InvalidTarget)?;
                let raw_v =
                    attr_raw_value_bytes(self.tree, anid).ok_or(EditError::InvalidTarget)?;
                attr_items.push((anid, an, decode_xml_attr(raw_v)?));
            }
        }
        let mut ns_bindings = Vec::new();
        if attr_items.is_empty() {
            self.ns.push_and_validate_tag_parsed(tag_name, &[])?;
        } else {
            let attr_refs: Vec<(&[u8], &[u8])> = attr_items
                .iter()
                .map(|(_, n, v)| (*n, v.as_ref()))
                .collect();
            self.ns.push_and_validate_tag_parsed(tag_name, &attr_refs)?;

            for (anid, an, decoded) in &attr_items {
                if an.starts_with(b"xmlns")
                    && let Some(decl_pfx) = NamespaceTable::xmlns_prefix(an)
                {
                    let pfx_id = self.facts.namespaces_mut().intern_prefix(decl_pfx);
                    let uri_id = self.facts.namespaces_mut().intern_uri(decoded.as_ref());
                    ns_bindings.push(NsBinding {
                        prefix: pfx_id,
                        uri: uri_id,
                    });
                    continue;
                }
                let (prefix_id, ns_id) = if an.contains(&b':') {
                    let (a_pfx, _) = NamespaceTable::split_qname(an);
                    let p_id = self.facts.namespaces_mut().intern_prefix(a_pfx);
                    let u_id = self
                        .ns
                        .resolve_prefix(a_pfx)
                        .map_or(NamespaceId::EMPTY, |u| {
                            self.facts.namespaces_mut().intern_uri(u)
                        });
                    (p_id, u_id)
                } else {
                    (PrefixId::NONE, NamespaceId::EMPTY)
                };
                let name_tok = self
                    .tree
                    .first_token(*anid)
                    .ok_or(EditError::InvalidTarget)?;
                let val_tok = attr_value_token(self.tree, *anid).ok_or(EditError::InvalidTarget)?;
                let val_tok_rec = *self.tree.token(val_tok).ok_or(EditError::InvalidTarget)?;
                let raw_v =
                    attr_raw_value_bytes(self.tree, *anid).ok_or(EditError::InvalidTarget)?;
                let name_span = self
                    .span_for_token_slice(name_tok, 0, an.len())
                    .ok_or(EditError::Limit(CstLimitError::NodeLimitExceeded))?;
                let val_span = if matches!(decoded, Cow::Borrowed(_)) {
                    self.span_for_token_slice(val_tok, 1, raw_v.len())
                } else {
                    self.facts.push_arena(decoded.as_ref())
                }
                .ok_or(EditError::Limit(CstLimitError::NodeLimitExceeded))?;
                self.facts.push(
                    elem_tape_idx,
                    FactKind::XmlAttr(XmlAttr {
                        name: name_span,
                        value: val_span,
                        prefix: prefix_id,
                        ns: ns_id,
                        has_value: true,
                    }),
                );

                // Emit attribute pair `(String(Key), Attr(Value))` directly into the Markup tape.
                self.emit_token_key(name_tok)?;
                let val_bytes = decoded.as_ref();
                let fl = if val_bytes.is_ascii() {
                    tape_flags::PURE_ASCII
                } else {
                    0
                };
                self.prov
                    .push(TapeProvenance::Direct(ChildId::node(*anid)?));
                let res = if !val_tok_rec.span.is_synth() && matches!(decoded, Cow::Borrowed(_)) {
                    self.sink.on_scalar(
                        self.regs,
                        u64::from(val_tok_rec.span.offset()) + 1,
                        raw_v.len() as u32,
                        NodeKind::Attr,
                        NodeRole::Value,
                        fl,
                    )
                } else {
                    self.sink.on_scalar_bytes(
                        self.regs,
                        val_bytes,
                        NodeKind::Attr,
                        NodeRole::Value,
                        fl,
                    )
                };
                self.check_act(res)?;
            }
        }

        // Emit interleaved body children in exact document order!
        let emit_res: Result<(), EditError> = (|| {
            for &c in self.tree.children_of(elem_nid) {
                let Some(cnid) = c.as_node() else { continue };
                match self.tree.node(cnid).map(|n| n.syntax_kind()) {
                    Some(SyntaxKind::XML_OPEN_TAG) => {
                        if let Some(gt) = self
                            .tree
                            .children_of(cnid)
                            .last()
                            .and_then(|t| t.as_token())
                        {
                            self.emit_trivia_comments(gt, true, elem_nid)?;
                        }
                    }
                    Some(SyntaxKind::XML_EMPTY_TAG) => {}
                    Some(SyntaxKind::XML_CLOSE_TAG) => {
                        if let Some(clt) = self.tree.first_token(cnid) {
                            self.emit_trivia_comments(clt, false, elem_nid)?;
                        }
                    }
                    Some(SyntaxKind::XML_ELEMENT) => {
                        if let Some(ft) = self.tree.first_token(cnid) {
                            self.emit_trivia_comments(ft, false, elem_nid)?;
                        }
                        self.emit_element(cnid)?;
                        if let Some(lt) = self.tree.last_token(cnid) {
                            self.emit_trivia_comments(lt, true, elem_nid)?;
                        }
                    }
                    Some(SyntaxKind::XML_TEXT) => {
                        let tid = self
                            .tree
                            .first_token(cnid)
                            .ok_or(EditError::InvalidTarget)?;
                        self.emit_trivia_comments(tid, false, elem_nid)?;
                        let tok = *self.tree.token(tid).ok_or(EditError::InvalidTarget)?;
                        let raw = self.tree.token_bytes(tid);
                        self.prov.push(TapeProvenance::Direct(ChildId::node(cnid)?));
                        let res = if !tok.span.is_synth()
                            && !raw.contains(&b'&')
                            && !raw.contains(&b'\r')
                        {
                            let fl = if raw.is_ascii() {
                                tape_flags::PURE_ASCII
                            } else {
                                0
                            };
                            self.sink.on_scalar(
                                self.regs,
                                u64::from(tok.span.offset()),
                                raw.len() as u32,
                                NodeKind::Text,
                                NodeRole::Value,
                                fl,
                            )
                        } else {
                            self.scratch.clear();
                            decode_xml_text_into(raw, &mut self.scratch)?;
                            let fl = if self.scratch.is_ascii() {
                                tape_flags::PURE_ASCII
                            } else {
                                0
                            };
                            self.sink.on_scalar_bytes(
                                self.regs,
                                &self.scratch,
                                NodeKind::Text,
                                NodeRole::Value,
                                fl,
                            )
                        };
                        self.check_act(res)?;
                        self.emit_trivia_comments(tid, true, elem_nid)?;
                    }
                    Some(SyntaxKind::XML_CDATA) => {
                        let tid = self
                            .tree
                            .first_token(cnid)
                            .ok_or(EditError::InvalidTarget)?;
                        self.emit_trivia_comments(tid, false, elem_nid)?;
                        let raw = self.tree.token_bytes(tid);
                        let inner = raw
                            .strip_prefix(b"<![CDATA[")
                            .and_then(|s| s.strip_suffix(b"]]>"))
                            .ok_or(EditError::SyntaxError)?;
                        let text_idx = self.next_idx();
                        if raw.len() >= 12
                            && let Some(span) = self.span_for_token_slice(tid, 9, raw.len() - 12)
                        {
                            self.facts.push(text_idx, FactKind::XmlCdata(span));
                        }
                        self.scratch.clear();
                        decode_xml_cdata_into(inner, &mut self.scratch);
                        let fl = if self.scratch.is_ascii() {
                            tape_flags::PURE_ASCII
                        } else {
                            0
                        };
                        self.prov.push(TapeProvenance::Direct(ChildId::node(cnid)?));
                        let res = self.sink.on_scalar_bytes(
                            self.regs,
                            &self.scratch,
                            NodeKind::Text,
                            NodeRole::Value,
                            fl,
                        );
                        self.check_act(res)?;
                        self.emit_trivia_comments(tid, true, elem_nid)?;
                    }
                    Some(SyntaxKind::XML_PI) => {
                        let tid = self
                            .tree
                            .first_token(cnid)
                            .ok_or(EditError::InvalidTarget)?;
                        self.emit_trivia_comments(tid, false, elem_nid)?;
                        let tok = *self.tree.token(tid).ok_or(EditError::InvalidTarget)?;
                        let raw = self.tree.token_bytes(tid);
                        let (target, data) = split_pi_token(raw).ok_or(EditError::SyntaxError)?;
                        let t_rel = target.as_ptr() as usize - raw.as_ptr() as usize;
                        let d_rel = data.as_ptr() as usize - raw.as_ptr() as usize;

                        // Emit `(String(Key) = target, Pi(Value) = data)`.
                        let t_fl = if target.is_ascii() {
                            tape_flags::PURE_ASCII
                        } else {
                            0
                        };
                        self.prov.push(TapeProvenance::Direct(ChildId::node(cnid)?));
                        let t_res = if tok.span.is_synth() {
                            self.sink.on_scalar_bytes(
                                self.regs,
                                target,
                                NodeKind::String,
                                NodeRole::Key,
                                t_fl,
                            )
                        } else {
                            self.sink.on_scalar(
                                self.regs,
                                u64::from(tok.span.offset()) + t_rel as u64,
                                target.len() as u32,
                                NodeKind::String,
                                NodeRole::Key,
                                t_fl,
                            )
                        };
                        self.check_act(t_res)?;

                        let pi_idx = self.next_idx();
                        self.record_pi_fact(cnid, pi_idx);
                        let d_fl = if data.is_ascii() {
                            tape_flags::PURE_ASCII
                        } else {
                            0
                        };
                        self.prov.push(TapeProvenance::Direct(ChildId::node(cnid)?));
                        let d_res = if tok.span.is_synth() {
                            self.sink.on_scalar_bytes(
                                self.regs,
                                data,
                                NodeKind::Pi,
                                NodeRole::Value,
                                d_fl,
                            )
                        } else {
                            self.sink.on_scalar(
                                self.regs,
                                u64::from(tok.span.offset()) + d_rel as u64,
                                data.len() as u32,
                                NodeKind::Pi,
                                NodeRole::Value,
                                d_fl,
                            )
                        };
                        self.check_act(d_res)?;
                        self.emit_trivia_comments(tid, true, elem_nid)?;
                    }
                    _ => {}
                }
            }
            let close_off = self
                .tree
                .last_token(elem_nid)
                .and_then(|t| self.tree.token(t))
                .map_or(elem_lo, |t| t.span.end() as u64);
            let close = self.sink.on_close(self.regs, close_off, NodeKind::Element);
            self.check_act(close)
        })();

        let end_idx = self.next_idx();
        self.ns.pop();
        if !ns_bindings.is_empty() {
            self.pending_scopes
                .push((elem_tape_idx, end_idx, ns_bindings));
        }
        emit_res
    }
}

/// On-demand XML-as-JSON view: serializes a document-order Markup [`TreeTape`] into strict
/// RFC 8259 JSON bytes (`{ "<root>": ... }`), grouping repeated sibling elements into JSON arrays
/// and mixed-content text runs under `"#text"` without modifying the canonical XML [`TreeTape`].
pub fn xml_tape_to_json_bytes(tape: &TreeTape<'_>) -> Result<Vec<u8>, EditError> {
    let nodes = tape.nodes();
    let root = nodes.first().copied().ok_or(EditError::InvalidTarget)?;
    if root.kind() != Some(NodeKind::Element) {
        return Err(EditError::InvalidTarget);
    }
    let root_name = tape
        .raw_bytes(*nodes.get(1).ok_or(EditError::InvalidTarget)?)
        .ok_or(EditError::InvalidTarget)?;
    let root_str = core::str::from_utf8(root_name).map_err(|_| EditError::SyntaxError)?;
    let mut out = Vec::with_capacity(tape.src().len());
    out.push(b'{');
    format_quoted_string(root_str, QuoteStyle::Double, &mut out);
    out.extend_from_slice(b": ");
    emit_markup_elem_as_json(tape, 0, &mut out, 0)?;
    out.push(b'}');
    Ok(out)
}

fn emit_markup_elem_as_json(
    tape: &TreeTape<'_>,
    elem_idx: usize,
    out: &mut Vec<u8>,
    depth: usize,
) -> Result<(), EditError> {
    if depth >= MAX_XML_DEPTH {
        return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
    }
    let nodes = tape.nodes();
    let elem = *nodes.get(elem_idx).ok_or(EditError::InvalidTarget)?;
    let end = elem_idx + elem.n() as usize;

    enum Entry<'a> {
        Group(&'a [u8], Vec<usize>),
        TextRuns,
    }
    let mut group_idx: BTreeMap<&[u8], usize> = BTreeMap::new();
    let mut entries: Vec<Entry<'_>> = Vec::new();
    let mut text_runs: Vec<Vec<u8>> = Vec::new();
    let mut has_child_elem = false;
    let mut in_text_run = false;

    let mut cur = elem_idx + 2;
    while cur < end {
        let node = nodes[cur];
        match node.kind() {
            Some(NodeKind::String) if node.role() == Some(NodeRole::Key) => {
                // Skip `(String(Key), Attr(Value))` and `(String(Key), Pi(Value))`.
                cur += 2;
            }
            Some(NodeKind::Comment) => {
                cur += 1;
            }
            Some(NodeKind::Element) => {
                has_child_elem = true;
                in_text_run = false;
                let cname = tape
                    .raw_bytes(*nodes.get(cur + 1).ok_or(EditError::InvalidTarget)?)
                    .ok_or(EditError::InvalidTarget)?;
                if let Some(&pos) = group_idx.get(cname) {
                    if let Entry::Group(_, list) = &mut entries[pos] {
                        list.push(cur);
                    }
                } else {
                    let pos = entries.len();
                    group_idx.insert(cname, pos);
                    entries.push(Entry::Group(cname, vec![cur]));
                }
                cur += node.n() as usize;
            }
            Some(NodeKind::Text) => {
                let raw = tape.raw_bytes(node).ok_or(EditError::InvalidTarget)?;
                if !in_text_run {
                    if text_runs.is_empty() {
                        entries.push(Entry::TextRuns);
                    }
                    text_runs.push(Vec::new());
                    in_text_run = true;
                }
                if let Some(run) = text_runs.last_mut() {
                    run.extend_from_slice(raw);
                }
                cur += 1;
            }
            _ => cur += 1,
        }
    }

    if !has_child_elem {
        if text_runs.is_empty() {
            out.extend_from_slice(b"null");
        } else {
            let s = core::str::from_utf8(&text_runs[0]).map_err(|_| EditError::SyntaxError)?;
            format_quoted_string(s, QuoteStyle::Double, out);
        }
        return Ok(());
    }

    out.push(b'{');
    let mut first = true;
    for entry in entries {
        if !first {
            out.extend_from_slice(b", ");
        }
        first = false;
        match entry {
            Entry::Group(name, indices) => {
                let s = core::str::from_utf8(name).map_err(|_| EditError::SyntaxError)?;
                format_quoted_string(s, QuoteStyle::Double, out);
                out.extend_from_slice(b": ");
                if indices.len() == 1 {
                    emit_markup_elem_as_json(tape, indices[0], out, depth + 1)?;
                } else {
                    out.push(b'[');
                    for (i, &child_idx) in indices.iter().enumerate() {
                        if i > 0 {
                            out.extend_from_slice(b", ");
                        }
                        emit_markup_elem_as_json(tape, child_idx, out, depth + 1)?;
                    }
                    out.push(b']');
                }
            }
            Entry::TextRuns => {
                format_quoted_string("#text", QuoteStyle::Double, out);
                out.extend_from_slice(b": ");
                if text_runs.len() == 1 {
                    let s =
                        core::str::from_utf8(&text_runs[0]).map_err(|_| EditError::SyntaxError)?;
                    format_quoted_string(s, QuoteStyle::Double, out);
                } else {
                    out.push(b'[');
                    for (i, run) in text_runs.iter().enumerate() {
                        if i > 0 {
                            out.extend_from_slice(b", ");
                        }
                        let s = core::str::from_utf8(run).map_err(|_| EditError::SyntaxError)?;
                        format_quoted_string(s, QuoteStyle::Double, out);
                    }
                    out.push(b']');
                }
            }
        }
    }
    out.push(b'}');
    Ok(())
}
