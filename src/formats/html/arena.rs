//! Pointer-free `u32`-indexed doubly-linked staging arena and single-pass iterative
//! `TreeTape` + `TreeFacts` preorder finalizer (`no_std + alloc`, zero `unsafe`).

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use super::HtmlError;
use super::atoms::{AttrNs, MATHML_NS_URI, Namespace, SVG_NS_URI, TagAtom, XLINK_NS_URI};
use crate::model::facts::{FactKind, FactSpan, NsBinding, NsScope, PrefixId, TreeFacts};
use crate::model::{
    ChildCount, Node, NodeKind, NodeRole, TreeTape, hash_name16, node_flags, node_ns,
    pack_span_meta,
};

/// Sentinel `u32` node index representing "none".
pub(crate) const NONE: u32 = u32::MAX;

/// Byte slice stored either in the original input `src` or in the arena's `utf8` buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct StrSpan {
    pub(crate) lo: u32,
    pub(crate) len: u32,
    pub(crate) in_arena: bool,
}

impl StrSpan {
    #[inline]
    pub(crate) const fn src(lo: usize, len: usize) -> Self {
        Self {
            lo: lo as u32,
            len: len as u32,
            in_arena: false,
        }
    }

    #[inline]
    pub(crate) const fn arena(lo: usize, len: usize) -> Self {
        Self {
            lo: lo as u32,
            len: len as u32,
            in_arena: true,
        }
    }

    #[inline]
    pub(crate) fn as_bytes<'a>(self, src: &'a [u8], arena: &'a [u8]) -> &'a [u8] {
        let s = self.lo as usize;
        let e = s + self.len as usize;
        if self.in_arena {
            arena.get(s..e).unwrap_or(&[])
        } else {
            src.get(s..e).unwrap_or(&[])
        }
    }
}

/// Attribute stored in [`StagingArena::attrs`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct StagingAttr {
    pub(crate) name: StrSpan,
    pub(crate) value: StrSpan,
    pub(crate) ns: AttrNs,
}

/// Kind and payload of a [`StagingNode`].
#[derive(Debug, Clone, Copy)]
pub(crate) enum StagingKind {
    Document,
    Doctype {
        text: StrSpan,
    },
    Element {
        atom: TagAtom,
        ns: Namespace,
        name: StrSpan,
        attr_lo: u32,
        attr_len: u16,
    },
    Text {
        span: StrSpan,
    },
    Comment {
        span: StrSpan,
    },
    Pi {
        target: StrSpan,
        data: StrSpan,
    },
}

/// Doubly-linked `u32`-indexed node in [`StagingArena`], supporting O(1) foster-parent
/// `insert_before`, O(1) Adoption Agency detachment/reparenting, and O(1) adjacent text merging.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StagingNode {
    pub(crate) parent: u32,
    pub(crate) first_child: u32,
    pub(crate) last_child: u32,
    pub(crate) prev_sib: u32,
    pub(crate) next_sib: u32,
    pub(crate) kind: StagingKind,
}

/// Flat intermediate tree storage converted in one iterative preorder pass to [`TreeTape`].
pub(crate) struct StagingArena {
    pub(crate) nodes: Vec<StagingNode>,
    pub(crate) attrs: Vec<StagingAttr>,
    pub(crate) utf8: Vec<u8>,
    pub(crate) max_nodes: usize,
}

impl StagingArena {
    pub(crate) fn new(src_len: usize, max_nodes: usize) -> Self {
        let est_nodes = (src_len >> 5).clamp(16, 4096).min(max_nodes.max(1));
        let mut nodes = Vec::with_capacity(est_nodes);
        nodes.push(StagingNode {
            parent: NONE,
            first_child: NONE,
            last_child: NONE,
            prev_sib: NONE,
            next_sib: NONE,
            kind: StagingKind::Document,
        });
        Self {
            nodes,
            attrs: Vec::with_capacity(est_nodes),
            utf8: Vec::with_capacity((src_len >> 3).min(64 * 1024)),
            max_nodes,
        }
    }

    #[inline]
    pub(crate) fn push_utf8(&mut self, bytes: &[u8]) -> Result<StrSpan, HtmlError> {
        let lo = self.utf8.len();
        if self.utf8.try_reserve(bytes.len()).is_err() {
            return Err(HtmlError::OutOfMemory);
        }
        if lo
            .checked_add(bytes.len())
            .is_none_or(|end| end > u32::MAX as usize)
        {
            return Err(HtmlError::NodeLimitExceeded);
        }
        self.utf8.extend_from_slice(bytes);
        Ok(StrSpan::arena(lo, bytes.len()))
    }

    #[inline]
    pub(crate) fn alloc_node(&mut self, kind: StagingKind) -> Result<u32, HtmlError> {
        if self.nodes.len() >= self.max_nodes || self.nodes.len() >= (u32::MAX as usize) - 1 {
            return Err(HtmlError::NodeLimitExceeded);
        }
        let id = self.nodes.len() as u32;
        if self.nodes.try_reserve(1).is_err() {
            return Err(HtmlError::OutOfMemory);
        }
        self.nodes.push(StagingNode {
            parent: NONE,
            first_child: NONE,
            last_child: NONE,
            prev_sib: NONE,
            next_sib: NONE,
            kind,
        });
        Ok(id)
    }

    /// Appends `child` as the last child of `parent` in O(1).
    #[inline]
    pub(crate) fn append_child(&mut self, parent: u32, child: u32) {
        if self.nodes[child as usize].parent != NONE {
            self.remove_from_parent(child);
        }
        let prev = self.nodes[parent as usize].last_child;
        self.nodes[child as usize].parent = parent;
        self.nodes[child as usize].prev_sib = prev;
        self.nodes[child as usize].next_sib = NONE;
        if prev == NONE {
            self.nodes[parent as usize].first_child = child;
        } else {
            self.nodes[prev as usize].next_sib = child;
        }
        self.nodes[parent as usize].last_child = child;
    }

    /// Inserts `child` immediately before `before` (inside `before`'s parent) in O(1).
    pub(crate) fn insert_before(&mut self, parent: u32, before: u32, child: u32) {
        if before == NONE {
            self.append_child(parent, child);
            return;
        }
        if self.nodes[child as usize].parent != NONE {
            self.remove_from_parent(child);
        }
        let prev = self.nodes[before as usize].prev_sib;
        self.nodes[child as usize].parent = parent;
        self.nodes[child as usize].prev_sib = prev;
        self.nodes[child as usize].next_sib = before;
        self.nodes[before as usize].prev_sib = child;
        if prev == NONE {
            self.nodes[parent as usize].first_child = child;
        } else {
            self.nodes[prev as usize].next_sib = child;
        }
    }

    /// Detaches `child` from its current parent in O(1).
    pub(crate) fn remove_from_parent(&mut self, child: u32) {
        let p = self.nodes[child as usize].parent;
        if p == NONE {
            return;
        }
        let prev = self.nodes[child as usize].prev_sib;
        let next = self.nodes[child as usize].next_sib;
        if prev == NONE {
            self.nodes[p as usize].first_child = next;
        } else {
            self.nodes[prev as usize].next_sib = next;
        }
        if next == NONE {
            self.nodes[p as usize].last_child = prev;
        } else {
            self.nodes[next as usize].prev_sib = prev;
        }
        self.nodes[child as usize].parent = NONE;
        self.nodes[child as usize].prev_sib = NONE;
        self.nodes[child as usize].next_sib = NONE;
    }

    /// Moves all children of `from` to the end of `to` in O(children).
    pub(crate) fn reparent_children(&mut self, from: u32, to: u32) {
        let mut cur = self.nodes[from as usize].first_child;
        while cur != NONE {
            let next = self.nodes[cur as usize].next_sib;
            self.append_child(to, cur);
            cur = next;
        }
    }

    /// Appends text to `parent` (or before `before` when foster-parenting), coalescing in O(1)
    /// when the immediately preceding sibling is already a `Text` node at the tail of `utf8`.
    pub(crate) fn append_text(
        &mut self,
        parent: u32,
        before: u32,
        src: &[u8],
        text: &[u8],
        src_span: Option<(usize, usize)>,
    ) -> Result<(), HtmlError> {
        if text.is_empty() {
            return Ok(());
        }
        let prev = if before == NONE {
            self.nodes[parent as usize].last_child
        } else {
            self.nodes[before as usize].prev_sib
        };
        if prev != NONE
            && let StagingKind::Text { span } = self.nodes[prev as usize].kind
        {
            if span.in_arena && (span.lo as usize + span.len as usize) == self.utf8.len() {
                if self.utf8.try_reserve(text.len()).is_err() {
                    return Err(HtmlError::OutOfMemory);
                }
                self.utf8.extend_from_slice(text);
                let new_len = span
                    .len
                    .checked_add(text.len() as u32)
                    .ok_or(HtmlError::NodeLimitExceeded)?;
                self.nodes[prev as usize].kind = StagingKind::Text {
                    span: StrSpan {
                        lo: span.lo,
                        len: new_len,
                        in_arena: true,
                    },
                };
                return Ok(());
            }
            // Promote previous source-backed text into `utf8` and coalesce.
            let old = span.as_bytes(src, &self.utf8);
            let total = old
                .len()
                .checked_add(text.len())
                .ok_or(HtmlError::NodeLimitExceeded)?;
            if self.utf8.try_reserve(total).is_err() {
                return Err(HtmlError::OutOfMemory);
            }
            let new_lo = self.utf8.len();
            if span.in_arena {
                let s = span.lo as usize;
                let e = s + span.len as usize;
                self.utf8.extend_from_within(s..e);
            } else {
                let s = span.lo as usize;
                let e = s + span.len as usize;
                self.utf8.extend_from_slice(&src[s..e]);
            }
            self.utf8.extend_from_slice(text);
            self.nodes[prev as usize].kind = StagingKind::Text {
                span: StrSpan::arena(new_lo, total),
            };
            return Ok(());
        }
        let span = if let Some((s, len)) = src_span
            && s + len <= u32::MAX as usize
        {
            StrSpan::src(s, len)
        } else {
            self.push_utf8(text)?
        };
        let nid = self.alloc_node(StagingKind::Text { span })?;
        self.insert_before(parent, before, nid);
        Ok(())
    }

    /// Clones an element node (shallow copy with same tag, namespace, and attributes) for the
    /// Adoption Agency Algorithm.
    pub(crate) fn clone_element(&mut self, orig: u32) -> Result<u32, HtmlError> {
        let kind = self.nodes[orig as usize].kind;
        self.alloc_node(kind)
    }

    /// Merges attributes from `extra` onto an existing element (`<html>` or `<body>`), keeping
    /// first-attribute-wins semantics per WHATWG.
    pub(crate) fn merge_attrs_onto(
        &mut self,
        elem_id: u32,
        extra: &[StagingAttr],
        src: &[u8],
    ) -> Result<(), HtmlError> {
        if extra.is_empty() {
            return Ok(());
        }
        let StagingKind::Element {
            atom,
            ns,
            name,
            attr_lo,
            attr_len,
        } = self.nodes[elem_id as usize].kind
        else {
            return Ok(());
        };
        let old_lo = attr_lo as usize;
        let old_len = attr_len as usize;
        let mut to_add = Vec::new();
        for &cand in extra {
            let cn = cand.name.as_bytes(src, &self.utf8);
            let exists = (0..old_len).any(|i| {
                self.attrs[old_lo + i]
                    .name
                    .as_bytes(src, &self.utf8)
                    .eq_ignore_ascii_case(cn)
            }) || to_add
                .iter()
                .any(|a: &StagingAttr| a.name.as_bytes(src, &self.utf8).eq_ignore_ascii_case(cn));
            if !exists {
                to_add.push(cand);
            }
        }
        if to_add.is_empty() {
            return Ok(());
        }
        let new_lo = self.attrs.len() as u32;
        let new_len = old_len + to_add.len();
        if new_len > u16::MAX as usize {
            return Err(HtmlError::NodeLimitExceeded);
        }
        if self.attrs.try_reserve(new_len).is_err() {
            return Err(HtmlError::OutOfMemory);
        }
        for i in 0..old_len {
            let a = self.attrs[old_lo + i];
            self.attrs.push(a);
        }
        self.attrs.extend_from_slice(&to_add);
        self.nodes[elem_id as usize].kind = StagingKind::Element {
            atom,
            ns,
            name,
            attr_lo: new_lo,
            attr_len: new_len as u16,
        };
        Ok(())
    }

    /// Returns an attribute value on `elem_id` matching `name_lower` (ASCII case-insensitive).
    pub(crate) fn attr_value<'a>(
        &'a self,
        elem_id: u32,
        name_lower: &[u8],
        src: &'a [u8],
    ) -> Option<&'a [u8]> {
        let StagingKind::Element {
            attr_lo, attr_len, ..
        } = self.nodes[elem_id as usize].kind
        else {
            return None;
        };
        let lo = attr_lo as usize;
        let hi = lo + attr_len as usize;
        for a in &self.attrs[lo..hi] {
            if a.name
                .as_bytes(src, &self.utf8)
                .eq_ignore_ascii_case(name_lower)
            {
                return Some(a.value.as_bytes(src, &self.utf8));
            }
        }
        None
    }

    /// Finalizes this staging tree into a flat preorder [`TreeTape`] + optional [`TreeFacts`]
    /// using a single iterative (zero-recursion) pass.
    pub(crate) fn finalize<'src>(
        self,
        src: &'src [u8],
        root_id: u32,
    ) -> Result<(TreeTape<'src>, Option<TreeFacts>), HtmlError> {
        let mut facts = TreeFacts::new();
        let mut out_nodes: Vec<Node> = Vec::with_capacity(self.nodes.len() * 2 + 4);
        let mut out_arena: Vec<u8> = Vec::with_capacity(self.utf8.len());
        let mut counts: Vec<ChildCount> = Vec::new();
        let mut pending_scopes: Vec<(u32, u32, Vec<NsBinding>)> = Vec::new();

        // Pre-intern SVG/MathML/XLink namespaces only on demand.
        let mut svg_ns_id: Option<u8> = None;
        let mut math_ns_id: Option<u8> = None;
        let mut xlink_ns_id: Option<u8> = None;

        // Iterative DFS frame: `(tape_open_idx, parent_staging_id, next_child_staging_id, direct_children, ns_scope_bindings)`
        struct Frame {
            tape_idx: u32,
            next_child: u32,
            children: u32,
            ns_bindings: Option<Vec<NsBinding>>,
        }

        let mut stack: Vec<Frame> = Vec::with_capacity(32);

        // Emit Document container at index 0.
        out_nodes.push(Node::new_raw(0, 1, NodeKind::Document, NodeRole::Value, 0));
        stack.push(Frame {
            tape_idx: 0,
            next_child: self.nodes[root_id as usize].first_child,
            children: 0,
            ns_bindings: None,
        });

        let mut scratch_text = Vec::new();

        while let Some(top) = stack.last_mut() {
            let cur = top.next_child;
            if cur == NONE {
                let frame = stack.pop().expect("non-empty frame");
                let cur_len = out_nodes.len() as u32;
                let width = cur_len - frame.tape_idx;
                let flags = if frame.children < u32::from(node_flags::CONTAINER_MAX_CHILDREN) {
                    frame.children as u16
                } else {
                    counts.push(ChildCount {
                        node: frame.tape_idx,
                        count: frame.children,
                    });
                    node_flags::CONTAINER_MAX_CHILDREN
                };
                out_nodes[frame.tape_idx as usize].n = width;
                out_nodes[frame.tape_idx as usize].flags = flags;
                if let Some(bindings) = frame.ns_bindings {
                    pending_scopes.push((frame.tape_idx, cur_len, bindings));
                }
                continue;
            }

            // Advance sibling cursor before potentially pushing a new frame.
            let next_sib = self.nodes[cur as usize].next_sib;
            top.next_child = next_sib;

            match self.nodes[cur as usize].kind {
                StagingKind::Document => {}
                StagingKind::Doctype { text } => {
                    top.children += 1;
                    let idx = out_nodes.len() as u32;
                    let bytes = text.as_bytes(src, &self.utf8);
                    let (lo, len, flags) = emit_span(text, bytes, &mut out_arena)?;
                    out_nodes.push(Node::new_raw(
                        lo,
                        len,
                        NodeKind::Doctype,
                        NodeRole::Value,
                        flags,
                    ));
                    let fspan = to_fact_span(text, bytes, &mut facts);
                    facts.push(idx, FactKind::XmlDoctype(fspan));
                }
                StagingKind::Comment { span } => {
                    top.children += 1;
                    let idx = out_nodes.len() as u32;
                    let bytes = span.as_bytes(src, &self.utf8);
                    let (lo, len, flags) = emit_span(span, bytes, &mut out_arena)?;
                    out_nodes.push(Node::new_raw(
                        lo,
                        len,
                        NodeKind::Comment,
                        NodeRole::Value,
                        flags,
                    ));
                    let fspan = to_fact_span(span, bytes, &mut facts);
                    facts.push(idx, FactKind::Comment(fspan));
                }
                StagingKind::Pi { target, data } => {
                    top.children += 1;
                    let tb = target.as_bytes(src, &self.utf8);
                    let (tlo, tlen, tfl) = emit_span(target, tb, &mut out_arena)?;
                    out_nodes.push(Node::new_raw(
                        tlo,
                        tlen,
                        NodeKind::String,
                        NodeRole::Key,
                        tfl,
                    ));
                    let db = data.as_bytes(src, &self.utf8);
                    let (dlo, dlen, dfl) = emit_span(data, db, &mut out_arena)?;
                    out_nodes.push(Node::new_raw(dlo, dlen, NodeKind::Pi, NodeRole::Value, dfl));
                }
                StagingKind::Text { span } => {
                    // Coalesce any consecutive Text siblings (possible after Adoption Agency).
                    let mut last_sib = next_sib;
                    let mut merged_any = false;
                    if last_sib != NONE
                        && matches!(self.nodes[last_sib as usize].kind, StagingKind::Text { .. })
                    {
                        scratch_text.clear();
                        scratch_text.extend_from_slice(span.as_bytes(src, &self.utf8));
                        while last_sib != NONE {
                            if let StagingKind::Text { span: s2 } =
                                self.nodes[last_sib as usize].kind
                            {
                                scratch_text.extend_from_slice(s2.as_bytes(src, &self.utf8));
                                last_sib = self.nodes[last_sib as usize].next_sib;
                            } else {
                                break;
                            }
                        }
                        top.next_child = last_sib;
                        merged_any = true;
                    }
                    top.children += 1;
                    if merged_any {
                        let lo = out_arena.len() as u64;
                        if out_arena.try_reserve(scratch_text.len()).is_err() {
                            return Err(HtmlError::OutOfMemory);
                        }
                        out_arena.extend_from_slice(&scratch_text);
                        let mut fl = node_flags::IN_ARENA;
                        if scratch_text.is_ascii() {
                            fl |= node_flags::PURE_ASCII;
                        }
                        if is_ws_only(&scratch_text) {
                            fl |= node_flags::IS_WS_ONLY;
                        }
                        out_nodes.push(Node::new_raw(
                            lo,
                            scratch_text.len() as u32,
                            NodeKind::Text,
                            NodeRole::Value,
                            fl,
                        ));
                    } else {
                        let bytes = span.as_bytes(src, &self.utf8);
                        let (lo, len, mut fl) = emit_span(span, bytes, &mut out_arena)?;
                        if is_ws_only(bytes) {
                            fl |= node_flags::IS_WS_ONLY;
                        }
                        out_nodes.push(Node::new_raw(lo, len, NodeKind::Text, NodeRole::Value, fl));
                    }
                }
                StagingKind::Element {
                    ns,
                    name,
                    attr_lo,
                    attr_len,
                    ..
                } => {
                    top.children += 1;
                    let elem_idx = out_nodes.len() as u32;
                    let tag_bytes = name.as_bytes(src, &self.utf8);
                    let h16 = hash_name16(tag_bytes);

                    let (ns_u8, scope_bindings) = match ns {
                        Namespace::Html => (node_ns::NONE, None),
                        Namespace::Svg => {
                            let uri_id = facts.namespaces_mut().intern_uri(SVG_NS_URI);
                            let id = *svg_ns_id.get_or_insert_with(|| uri_id.compact_u8());
                            let b = alloc::vec![NsBinding {
                                prefix: PrefixId::DEFAULT,
                                uri: uri_id,
                            }];
                            (id, Some(b))
                        }
                        Namespace::MathMl => {
                            let uri_id = facts.namespaces_mut().intern_uri(MATHML_NS_URI);
                            let id = *math_ns_id.get_or_insert_with(|| uri_id.compact_u8());
                            let b = alloc::vec![NsBinding {
                                prefix: PrefixId::DEFAULT,
                                uri: uri_id,
                            }];
                            (id, Some(b))
                        }
                    };

                    let elem_lo = pack_html_element_lo(
                        attr_len,
                        u16::from(scope_bindings.is_some()),
                        ns_u8,
                        h16,
                    );
                    out_nodes.push(Node::new_raw(
                        elem_lo,
                        1,
                        NodeKind::Element,
                        NodeRole::Value,
                        0,
                    ));

                    // Tag name key node at `elem_idx + 1`.
                    let (tlo, tlen, tfl) = emit_span(name, tag_bytes, &mut out_arena)?;
                    out_nodes.push(Node::new_raw(
                        pack_span_meta(tlo, ns_u8, h16),
                        tlen,
                        NodeKind::String,
                        NodeRole::Key,
                        tfl,
                    ));

                    // Emit attribute `(String(Key), Attr(Value))` pairs immediately following tag key.
                    let alo = attr_lo as usize;
                    let ahi = alo + attr_len as usize;
                    for a in &self.attrs[alo..ahi] {
                        let kb = a.name.as_bytes(src, &self.utf8);
                        let vb = a.value.as_bytes(src, &self.utf8);
                        let ans = match a.ns {
                            AttrNs::None => node_ns::NONE,
                            AttrNs::Xml => node_ns::XML,
                            AttrNs::Xlink => {
                                let uid = facts.namespaces_mut().intern_uri(XLINK_NS_URI);
                                *xlink_ns_id.get_or_insert_with(|| uid.compact_u8())
                            }
                            AttrNs::Xmlns => node_ns::NONE,
                        };
                        let local = kb
                            .iter()
                            .position(|&b| b == b':')
                            .map_or(kb, |p| &kb[p + 1..]);
                        let ah16 = hash_name16(local);
                        let (klo, klen, kfl) = emit_span(a.name, kb, &mut out_arena)?;
                        out_nodes.push(Node::new_raw(
                            pack_span_meta(klo, ans, ah16),
                            klen,
                            NodeKind::String,
                            NodeRole::Key,
                            kfl,
                        ));
                        let (vlo, vlen, vfl) = emit_span(a.value, vb, &mut out_arena)?;
                        out_nodes.push(Node::new_raw(
                            pack_span_meta(vlo, ans, ah16),
                            vlen,
                            NodeKind::Attr,
                            NodeRole::Value,
                            vfl,
                        ));
                    }

                    // Push element frame to visit its content children.
                    stack.push(Frame {
                        tape_idx: elem_idx,
                        next_child: self.nodes[cur as usize].first_child,
                        children: 0,
                        ns_bindings: scope_bindings,
                    });
                }
            }
        }

        if counts.len() > 1 {
            counts.sort_unstable_by_key(|c| c.node);
        }

        if !pending_scopes.is_empty() {
            pending_scopes.sort_by_key(|(node, _, _)| *node);
            for (node, end, bindings) in pending_scopes {
                facts.push_namespace_scope(node, end, NsScope::NO_PARENT, &bindings);
            }
            facts.namespaces_mut().recompute_parents();
        }

        let tape = finish_tape_with_scopes(
            src,
            out_nodes,
            out_arena,
            counts,
            &mut facts,
            src.len() as u64,
        )?;
        facts.finalize();
        Ok((tape, (!facts.is_empty()).then_some(facts)))
    }
}

#[inline]
const fn pack_html_element_lo(
    attr_count: u16,
    ns_decl_count: u16,
    ns_id: u8,
    name_hash16: u16,
) -> u64 {
    let mut elem_flags = 0u8;
    if attr_count > 0 || ns_decl_count > 0 {
        elem_flags |= 1 << 0; // ELEM_FLAG_HAS_ATTR_OR_NS
    }
    if ns_id == node_ns::HTML {
        elem_flags |= 1 << 1; // ELEM_FLAG_IS_HTML_NS
    }
    (attr_count as u64)
        | ((ns_decl_count as u64) << 16)
        | ((elem_flags as u64) << 32)
        | ((ns_id as u64) << 40)
        | ((name_hash16 as u64) << 48)
}

#[inline]
fn is_ws_only(bytes: &[u8]) -> bool {
    bytes
        .iter()
        .all(|&b| matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0C))
}

#[inline]
fn emit_span(
    span: StrSpan,
    bytes: &[u8],
    out_arena: &mut Vec<u8>,
) -> Result<(u64, u32, u16), HtmlError> {
    let asc = if bytes.is_ascii() {
        node_flags::PURE_ASCII
    } else {
        0
    };
    if !span.in_arena {
        Ok((u64::from(span.lo), span.len, asc))
    } else {
        let lo = out_arena.len() as u64;
        if out_arena.try_reserve(bytes.len()).is_err() {
            return Err(HtmlError::OutOfMemory);
        }
        out_arena.extend_from_slice(bytes);
        Ok((lo, bytes.len() as u32, asc | node_flags::IN_ARENA))
    }
}

#[inline]
fn to_fact_span(span: StrSpan, bytes: &[u8], facts: &mut TreeFacts) -> FactSpan {
    if !span.in_arena {
        FactSpan::source(u64::from(span.lo), span.len)
    } else {
        facts.push_arena(bytes).unwrap_or(FactSpan::EMPTY)
    }
}

/// Attaches `NsScopeTable` onto `TreeTape` when `fmt-xml` enables `TapeSink::set_ns_scopes`,
/// otherwise constructs `TreeTape` directly via `TreeTape::from_parallel_parts`.
#[cfg(not(feature = "fmt-xml"))]
fn finish_tape_with_scopes<'src>(
    src: &'src [u8],
    nodes: Vec<Node>,
    arena: Vec<u8>,
    counts: Vec<ChildCount>,
    _facts: &mut TreeFacts,
    root_close: u64,
) -> Result<TreeTape<'src>, HtmlError> {
    Ok(TreeTape::from_parallel_parts(
        src, nodes, arena, counts, root_close,
    ))
}

#[cfg(feature = "fmt-xml")]
fn finish_tape_with_scopes<'src>(
    src: &'src [u8],
    nodes: Vec<Node>,
    arena: Vec<u8>,
    counts: Vec<ChildCount>,
    facts: &mut TreeFacts,
    root_close: u64,
) -> Result<TreeTape<'src>, HtmlError> {
    let Some(scopes) = facts.share_ns_scopes() else {
        return Ok(TreeTape::from_parallel_parts(
            src, nodes, arena, counts, root_close,
        ));
    };
    // Replay through `TapeSink` only when SVG/MathML namespace scopes need attachment on the tape.
    use crate::model::{DemandSink as _, TapeSink};
    let mut sink = TapeSink::new(src);
    let mut regs = sink.init_regs();
    let mut stack: Vec<(usize, NodeKind)> = Vec::new();
    let mut i = 0usize;
    while i < nodes.len() {
        while stack.last().is_some_and(|&(end, _)| i >= end) {
            let (_, k) = stack.pop().expect("frame");
            let (r, act) = sink.on_close(regs, root_close, k);
            regs = r;
            if act != crate::model::SinkAction::Continue {
                return Err(HtmlError::NodeLimitExceeded);
            }
        }
        let n = nodes[i];
        let kind = n.kind().unwrap_or(NodeKind::Text);
        let role = n.role().unwrap_or(NodeRole::Value);
        if kind.is_container() {
            let (r, act) = sink.on_open(regs, n.lo(), kind, role);
            regs = r;
            if act != crate::model::SinkAction::Continue {
                return Err(HtmlError::NodeLimitExceeded);
            }
            stack.push((i + n.n() as usize, kind));
        } else if (n.flags() & node_flags::IN_ARENA) != 0 {
            let off = (n.lo() & crate::model::SPAN_OFFSET_MASK) as usize;
            let bytes = &arena[off..off + n.n() as usize];
            let ns_id = n.ns_id();
            let h16 = n.name_hash16();
            let (r, act) =
                sink.on_scalar_bytes(regs, bytes, kind, role, n.flags() & !node_flags::IN_ARENA);
            regs = r;
            if act != crate::model::SinkAction::Continue {
                return Err(HtmlError::NodeLimitExceeded);
            }
            if ns_id != 0 || h16 != 0 {
                sink.set_node_meta(regs, i as u32, ns_id, h16);
            }
        } else {
            let (r, act) = sink.on_scalar(regs, n.lo(), n.n(), kind, role, n.flags());
            regs = r;
            if act != crate::model::SinkAction::Continue {
                return Err(HtmlError::NodeLimitExceeded);
            }
        }
        i += 1;
    }
    while let Some((_, k)) = stack.pop() {
        let (r, act) = sink.on_close(regs, root_close, k);
        regs = r;
        if act != crate::model::SinkAction::Continue {
            return Err(HtmlError::NodeLimitExceeded);
        }
    }
    sink.finish_regs(regs);
    sink.set_ns_scopes(scopes);
    sink.finish(root_close)
        .map_err(|_| HtmlError::NodeLimitExceeded)
}
