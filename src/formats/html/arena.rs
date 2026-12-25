//! Pointer-free `u32`-indexed doubly-linked staging arena and single-pass iterative
//! `TreeTape` + `TreeFacts` preorder finalizer (`no_std + alloc`, zero `unsafe`).

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use super::HtmlError;
use super::atoms::{AttrNs, MATHML_NS_URI, Namespace, SVG_NS_URI, TagAtom, XLINK_NS_URI};
use super::tokenizer::is_html_ws;
use crate::model::facts::{
    FactKind, FactSpan, NamespaceId, NsBinding, NsScope, PrefixId, TreeFacts,
};
use crate::model::{
    DemandSink as _, NodeKind, NodeRole, ParseErrorKind, SinkAction, TapeSink, TreeTape,
    hash_name16, node_flags, node_ns, pack_span_meta,
};

pub(crate) const NONE: u32 = u32::MAX;
const NAME_INDEX_LINEAR: usize = 16;

/// Open-addressed hash index for O(1) amortized attribute-name deduplication and lookup above
/// `NAME_INDEX_LINEAR` entries (`no_std + alloc`, zero `unsafe`).
#[inline]
fn reserve<T>(v: &mut Vec<T>, n: usize) -> Result<(), HtmlError> {
    v.try_reserve(n).map_err(|_| HtmlError::OutOfMemory)
}

#[derive(Default)]
pub(crate) struct NameIndex {
    slots: Vec<u32>,
    count: usize,
}

impl NameIndex {
    #[inline]
    pub(crate) const fn with_initial_count(count: usize) -> Self {
        Self {
            slots: Vec::new(),
            count,
        }
    }

    #[inline]
    fn hash_ci(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
            (h ^ u64::from(b.to_ascii_lowercase())).wrapping_mul(0x100_0000_01b3)
        })
    }

    #[inline]
    fn probe<'a>(&self, key: &[u8], get: &impl Fn(u32) -> &'a [u8]) -> (usize, Option<u32>) {
        let mask = self.slots.len() - 1;
        let mut pos = (Self::hash_ci(key) as usize) & mask;
        while self.slots[pos] != NONE {
            let s = self.slots[pos];
            if get(s).eq_ignore_ascii_case(key) {
                return (pos, Some(s));
            }
            pos = (pos + 1) & mask;
        }
        (pos, None)
    }

    fn ensure_table<'a>(&mut self, get: &impl Fn(u32) -> &'a [u8]) -> Result<(), HtmlError> {
        if !self.slots.is_empty() && (self.count + 1) * 2 <= self.slots.len() {
            return Ok(());
        }
        let min_cap = self
            .count
            .saturating_add(1)
            .checked_next_power_of_two()
            .and_then(|n| n.checked_mul(2))
            .unwrap_or(64)
            .max(64);
        let new_cap = (self.slots.len().saturating_mul(2)).max(min_cap);
        let mut slots = Vec::new();
        reserve(&mut slots, new_cap)?;
        slots.resize(new_cap, NONE);
        let mask = new_cap - 1;
        for i in 0..self.count as u32 {
            let mut pos = (Self::hash_ci(get(i)) as usize) & mask;
            while slots[pos] != NONE {
                pos = (pos + 1) & mask;
            }
            slots[pos] = i;
        }
        self.slots = slots;
        Ok(())
    }

    pub(crate) fn insert_if_absent<'a>(
        &mut self,
        idx: u32,
        key: &[u8],
        get: impl Fn(u32) -> &'a [u8],
    ) -> Result<bool, HtmlError> {
        if self.slots.is_empty() && self.count < NAME_INDEX_LINEAR {
            if (0..self.count as u32).any(|i| get(i).eq_ignore_ascii_case(key)) {
                return Ok(false);
            }
            self.count += 1;
            return Ok(true);
        }
        self.ensure_table(&get)?;
        let (pos, found) = self.probe(key, &get);
        if found.is_some() {
            return Ok(false);
        }
        self.slots[pos] = idx;
        self.count += 1;
        Ok(true)
    }

    pub(crate) fn find<'a>(&self, key: &[u8], get: impl Fn(u32) -> &'a [u8]) -> Option<u32> {
        if self.slots.is_empty() {
            return (0..self.count as u32).find(|&i| get(i).eq_ignore_ascii_case(key));
        }
        self.probe(key, &get).1
    }
}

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
        if self.in_arena { arena } else { src }
            .get(s..s + self.len as usize)
            .unwrap_or(&[])
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct StagingAttr {
    pub(crate) name: StrSpan,
    pub(crate) value: StrSpan,
    pub(crate) ns: AttrNs,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum StagingKind {
    Document,
    Doctype(StrSpan),
    Element {
        atom: TagAtom,
        ns: Namespace,
        name: StrSpan,
        attr_lo: u32,
        attr_len: u16,
    },
    Text(StrSpan),
    Comment(StrSpan),
    Pi(StrSpan, StrSpan),
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct StagingNode {
    pub(crate) parent: u32,
    pub(crate) first_child: u32,
    pub(crate) last_child: u32,
    pub(crate) prev_sib: u32,
    pub(crate) next_sib: u32,
    pub(crate) kind: StagingKind,
}

impl StagingNode {
    #[inline]
    const fn new(kind: StagingKind) -> Self {
        Self {
            parent: NONE,
            first_child: NONE,
            last_child: NONE,
            prev_sib: NONE,
            next_sib: NONE,
            kind,
        }
    }
}

struct MergedAttrBag {
    extra: Vec<StagingAttr>,
    index: NameIndex,
}

pub(crate) struct StagingArena {
    pub(crate) nodes: Vec<StagingNode>,
    pub(crate) attrs: Vec<StagingAttr>,
    merged_attrs: Vec<(u32, MergedAttrBag)>,
    pub(crate) utf8: Vec<u8>,
    pub(crate) max_nodes: usize,
}

impl StagingArena {
    pub(crate) fn new(src_len: usize, max_nodes: usize) -> Self {
        let est = (src_len >> 5).clamp(16, 4096).min(max_nodes.max(1));
        let mut nodes = Vec::with_capacity(est);
        nodes.push(StagingNode::new(StagingKind::Document));
        Self {
            nodes,
            attrs: Vec::with_capacity(est),
            merged_attrs: Vec::new(),
            utf8: Vec::with_capacity((src_len >> 3).min(64 * 1024)),
            max_nodes,
        }
    }

    #[inline]
    pub(crate) fn push_utf8(&mut self, bytes: &[u8]) -> Result<StrSpan, HtmlError> {
        let lo = self.utf8.len();
        reserve(&mut self.utf8, bytes.len())?;
        if lo
            .checked_add(bytes.len())
            .is_none_or(|e| e > u32::MAX as usize)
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
        reserve(&mut self.nodes, 1)?;
        self.nodes.push(StagingNode::new(kind));
        Ok(id)
    }

    #[inline]
    pub(crate) fn append_child(&mut self, parent: u32, child: u32) {
        self.insert_before(parent, NONE, child);
    }

    pub(crate) fn insert_before(&mut self, parent: u32, before: u32, child: u32) {
        if self.nodes[child as usize].parent != NONE {
            self.remove_from_parent(child);
        }
        let prev = if before == NONE {
            self.nodes[parent as usize].last_child
        } else {
            self.nodes[before as usize].prev_sib
        };
        let cn = &mut self.nodes[child as usize];
        (cn.parent, cn.prev_sib, cn.next_sib) = (parent, prev, before);
        if prev == NONE {
            self.nodes[parent as usize].first_child = child;
        } else {
            self.nodes[prev as usize].next_sib = child;
        }
        if before == NONE {
            self.nodes[parent as usize].last_child = child;
        } else {
            self.nodes[before as usize].prev_sib = child;
        }
    }

    pub(crate) fn remove_from_parent(&mut self, child: u32) {
        let p = self.nodes[child as usize].parent;
        if p == NONE {
            return;
        }
        let (prev, next) = (
            self.nodes[child as usize].prev_sib,
            self.nodes[child as usize].next_sib,
        );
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
        let cn = &mut self.nodes[child as usize];
        (cn.parent, cn.prev_sib, cn.next_sib) = (NONE, NONE, NONE);
    }

    pub(crate) fn reparent_children(&mut self, from: u32, to: u32) {
        let mut cur = self.nodes[from as usize].first_child;
        while cur != NONE {
            let next = self.nodes[cur as usize].next_sib;
            self.append_child(to, cur);
            cur = next;
        }
    }

    pub(crate) fn append_text(
        &mut self,
        parent: u32,
        before: u32,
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
            && let StagingKind::Text(span) = self.nodes[prev as usize].kind
            && span.in_arena
            && (span.lo as usize + span.len as usize) == self.utf8.len()
        {
            if self
                .utf8
                .len()
                .checked_add(text.len())
                .is_none_or(|e| e > u32::MAX as usize)
            {
                return Err(HtmlError::NodeLimitExceeded);
            }
            reserve(&mut self.utf8, text.len())?;
            self.utf8.extend_from_slice(text);
            self.nodes[prev as usize].kind = StagingKind::Text(StrSpan {
                lo: span.lo,
                len: span.len + text.len() as u32,
                in_arena: true,
            });
            return Ok(());
        }
        let span = if let Some((s, len)) = src_span
            && s.checked_add(len).is_some_and(|e| e <= u32::MAX as usize)
        {
            StrSpan::src(s, len)
        } else {
            self.push_utf8(text)?
        };
        let nid = self.alloc_node(StagingKind::Text(span))?;
        self.insert_before(parent, before, nid);
        Ok(())
    }

    pub(crate) fn clone_element(&mut self, orig: u32) -> Result<u32, HtmlError> {
        self.alloc_node(self.nodes[orig as usize].kind)
    }

    #[inline]
    fn merged_extra(&self, elem_id: u32) -> &[StagingAttr] {
        self.merged_attrs
            .iter()
            .find(|(id, _)| *id == elem_id)
            .map_or(&[], |(_, bag)| bag.extra.as_slice())
    }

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
            attr_lo, attr_len, ..
        } = self.nodes[elem_id as usize].kind
        else {
            return Ok(());
        };
        let (base_lo, base_len) = (attr_lo as usize, attr_len as usize);
        let bag_pos = match self.merged_attrs.iter().position(|(id, _)| *id == elem_id) {
            Some(p) => p,
            None => {
                self.merged_attrs.push((
                    elem_id,
                    MergedAttrBag {
                        extra: Vec::new(),
                        index: NameIndex::with_initial_count(base_len),
                    },
                ));
                self.merged_attrs.len() - 1
            }
        };
        let (attrs, utf8) = (&self.attrs, &self.utf8);
        let bag = &mut self.merged_attrs[bag_pos].1;
        for &cand in extra {
            let total = base_len + bag.extra.len();
            if total >= u16::MAX as usize {
                return Err(HtmlError::NodeLimitExceeded);
            }
            let cn = cand.name.as_bytes(src, utf8);
            let inserted = bag.index.insert_if_absent(total as u32, cn, |i| {
                let i = i as usize;
                let a = if i < base_len {
                    attrs[base_lo + i]
                } else {
                    bag.extra[i - base_len]
                };
                a.name.as_bytes(src, utf8)
            })?;
            if inserted {
                reserve(&mut bag.extra, 1)?;
                bag.extra.push(cand);
            }
        }
        Ok(())
    }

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
        self.attrs[lo..lo + attr_len as usize]
            .iter()
            .chain(self.merged_extra(elem_id))
            .find(|a| {
                a.name
                    .as_bytes(src, &self.utf8)
                    .eq_ignore_ascii_case(name_lower)
            })
            .map(|a| a.value.as_bytes(src, &self.utf8))
    }

    /// Finalizes this staging tree directly into a [`TreeTape`] + optional [`TreeFacts`] via
    /// [`TapeSink`] in a single iterative (zero-recursion) preorder pass.
    pub(crate) fn finalize<'src>(
        self,
        src: &'src [u8],
        root_id: u32,
    ) -> Result<(TreeTape<'src>, Option<TreeFacts>), HtmlError> {
        let mut facts = TreeFacts::new();
        let mut out = TapeOut::new(src);
        let mut pending_scopes: Vec<(u32, u32, Vec<NsBinding>)> = Vec::new();
        let close_off = src.len() as u64;
        let (mut svg_ns, mut math_ns, mut xlink_ns) = (None, None, None);

        let get_ns = |slot: &mut Option<(NamespaceId, u8)>, uri: &[u8], f: &mut TreeFacts| {
            *slot.get_or_insert_with(|| {
                let u = f.namespaces_mut().intern_uri(uri);
                (u, u.compact_u8())
            })
        };
        let get_xlink = |slot: &mut Option<(PrefixId, NamespaceId, u8)>, f: &mut TreeFacts| {
            *slot.get_or_insert_with(|| {
                let nst = f.namespaces_mut();
                let (p, u) = (nst.intern_prefix(b"xlink"), nst.intern_uri(XLINK_NS_URI));
                (p, u, u.compact_u8())
            })
        };

        type FinFrame = (u32, NodeKind, u32, Namespace, bool, Option<Vec<NsBinding>>);
        let mut stack: Vec<FinFrame> = Vec::with_capacity(32);
        let doc_idx = out.open(0, NodeKind::Document)?;
        stack.push((
            doc_idx,
            NodeKind::Document,
            self.nodes[root_id as usize].first_child,
            Namespace::Html,
            false,
            None,
        ));

        let mut scratch_text = Vec::new();
        while let Some(top) = stack.last_mut() {
            let cur = top.2;
            if cur == NONE {
                let (tape_idx, kind, _, _, _, ns_bindings) = stack.pop().expect("non-empty frame");
                out.close(close_off, kind)?;
                if let Some(bindings) = ns_bindings {
                    pending_scopes.push((tape_idx, out.count, bindings));
                }
                continue;
            }
            let next_sib = self.nodes[cur as usize].next_sib;
            top.2 = next_sib;
            let (parent_ns, parent_xlink) = (top.3, top.4);

            match self.nodes[cur as usize].kind {
                StagingKind::Document => {}
                StagingKind::Doctype(span) | StagingKind::Comment(span) => {
                    let is_dt = matches!(self.nodes[cur as usize].kind, StagingKind::Doctype(_));
                    let b = span.as_bytes(src, &self.utf8);
                    let nk = if is_dt {
                        NodeKind::Doctype
                    } else {
                        NodeKind::Comment
                    };
                    let idx = out.plain(span, b, nk, NodeRole::Value, 0)?;
                    let fs = to_fact_span(span, b, &mut facts);
                    facts.push(
                        idx,
                        if is_dt {
                            FactKind::XmlDoctype(fs)
                        } else {
                            FactKind::Comment(fs)
                        },
                    );
                }
                StagingKind::Pi(target, data) => {
                    let (tb, db) = (
                        target.as_bytes(src, &self.utf8),
                        data.as_bytes(src, &self.utf8),
                    );
                    out.plain(target, tb, NodeKind::String, NodeRole::Key, 0)?;
                    out.plain(data, db, NodeKind::Pi, NodeRole::Value, 0)?;
                }
                StagingKind::Text(span) => {
                    let mut last_sib = next_sib;
                    let (t_span, bytes) = if last_sib != NONE
                        && matches!(self.nodes[last_sib as usize].kind, StagingKind::Text(_))
                    {
                        scratch_text.clear();
                        scratch_text.extend_from_slice(span.as_bytes(src, &self.utf8));
                        while last_sib != NONE {
                            let StagingKind::Text(s2) = self.nodes[last_sib as usize].kind else {
                                break;
                            };
                            scratch_text.extend_from_slice(s2.as_bytes(src, &self.utf8));
                            last_sib = self.nodes[last_sib as usize].next_sib;
                        }
                        top.2 = last_sib;
                        (
                            StrSpan::arena(0, scratch_text.len()),
                            scratch_text.as_slice(),
                        )
                    } else {
                        (span, span.as_bytes(src, &self.utf8))
                    };
                    let ws = if bytes.iter().all(|&b| is_html_ws(b)) {
                        node_flags::IS_WS_ONLY
                    } else {
                        0
                    };
                    out.plain(t_span, bytes, NodeKind::Text, NodeRole::Value, ws)?;
                }
                StagingKind::Element {
                    ns,
                    name,
                    attr_lo,
                    attr_len,
                    ..
                } => {
                    let tag_bytes = name.as_bytes(src, &self.utf8);
                    let h16 = hash_name16(tag_bytes);
                    let alo = attr_lo as usize;
                    let (base_attrs, extra_attrs) = (
                        &self.attrs[alo..alo + attr_len as usize],
                        self.merged_extra(cur),
                    );
                    let total_attrs =
                        (base_attrs.len() + extra_attrs.len()).min(u16::MAX as usize) as u16;
                    let has_xlink = base_attrs
                        .iter()
                        .chain(extra_attrs)
                        .any(|a| a.ns == AttrNs::Xlink);

                    let (default_uri, ns_u8) = match ns {
                        Namespace::Html => (NamespaceId::EMPTY, node_ns::NONE),
                        Namespace::Svg => get_ns(&mut svg_ns, SVG_NS_URI, &mut facts),
                        Namespace::MathMl => get_ns(&mut math_ns, MATHML_NS_URI, &mut facts),
                    };
                    let mut bindings = Vec::new();
                    if ns != parent_ns {
                        bindings.push(NsBinding {
                            prefix: PrefixId::DEFAULT,
                            uri: default_uri,
                        });
                    }
                    if has_xlink && !parent_xlink {
                        let (p, u, _) = get_xlink(&mut xlink_ns, &mut facts);
                        bindings.push(NsBinding { prefix: p, uri: u });
                    }
                    let elem_lo = pack_elem_lo(total_attrs, bindings.len() as u16, ns_u8, h16);
                    let elem_idx = out.open(elem_lo, NodeKind::Element)?;
                    out.scalar(
                        name,
                        tag_bytes,
                        NodeKind::String,
                        NodeRole::Key,
                        0,
                        (ns_u8, h16),
                    )?;

                    for a in base_attrs.iter().chain(extra_attrs) {
                        let (kb, vb) = (
                            a.name.as_bytes(src, &self.utf8),
                            a.value.as_bytes(src, &self.utf8),
                        );
                        let ans = match a.ns {
                            AttrNs::None | AttrNs::Xmlns => node_ns::NONE,
                            AttrNs::Xml => node_ns::XML,
                            AttrNs::Xlink => get_xlink(&mut xlink_ns, &mut facts).2,
                        };
                        let local = kb
                            .iter()
                            .position(|&b| b == b':')
                            .map_or(kb, |p| &kb[p + 1..]);
                        let meta = (ans, hash_name16(local));
                        out.scalar(a.name, kb, NodeKind::String, NodeRole::Key, 0, meta)?;
                        out.scalar(a.value, vb, NodeKind::Attr, NodeRole::Value, 0, meta)?;
                    }
                    stack.push((
                        elem_idx,
                        NodeKind::Element,
                        self.nodes[cur as usize].first_child,
                        ns,
                        parent_xlink || has_xlink,
                        (!bindings.is_empty()).then_some(bindings),
                    ));
                }
            }
        }

        if !pending_scopes.is_empty() {
            pending_scopes.sort_by_key(|(node, _, _)| *node);
            for (node, end, bindings) in pending_scopes {
                facts.push_namespace_scope(node, end, NsScope::NO_PARENT, &bindings);
            }
            facts.namespaces_mut().recompute_parents();
        }
        let tape = out.finish(close_off, &mut facts)?;
        facts.finalize();
        Ok((tape, (!facts.is_empty()).then_some(facts)))
    }
}

struct TapeOut<'src> {
    sink: TapeSink<'src>,
    regs: <TapeSink<'src> as crate::model::DemandSink>::Regs,
    count: u32,
}

impl<'src> TapeOut<'src> {
    fn new(src: &'src [u8]) -> Self {
        let mut sink = TapeSink::new(src);
        let regs = sink.init_regs();
        Self {
            sink,
            regs,
            count: 0,
        }
    }

    #[inline(always)]
    fn map_err(kind: Option<ParseErrorKind>) -> HtmlError {
        match kind {
            Some(ParseErrorKind::OutOfMemory) => HtmlError::OutOfMemory,
            _ => HtmlError::NodeLimitExceeded,
        }
    }

    #[inline(always)]
    fn check(&self, act: SinkAction) -> Result<(), HtmlError> {
        if act == SinkAction::Continue {
            Ok(())
        } else {
            Err(Self::map_err(self.sink.failure_kind()))
        }
    }

    #[inline]
    fn open(&mut self, lo: u64, kind: NodeKind) -> Result<u32, HtmlError> {
        let idx = self.count;
        let (r, act) = self.sink.on_open(self.regs, lo, kind, NodeRole::Value);
        self.regs = r;
        self.check(act)?;
        self.count = idx + 1;
        Ok(idx)
    }

    #[inline]
    fn close(&mut self, off: u64, kind: NodeKind) -> Result<(), HtmlError> {
        let (r, act) = self.sink.on_close(self.regs, off, kind);
        self.regs = r;
        self.check(act)
    }

    #[inline]
    fn plain(
        &mut self,
        span: StrSpan,
        bytes: &[u8],
        kind: NodeKind,
        role: NodeRole,
        fl: u16,
    ) -> Result<u32, HtmlError> {
        self.scalar(span, bytes, kind, role, fl, (0, 0))
    }

    #[inline]
    fn scalar(
        &mut self,
        span: StrSpan,
        bytes: &[u8],
        kind: NodeKind,
        role: NodeRole,
        extra_fl: u16,
        (ns_id, h16): (u8, u16),
    ) -> Result<u32, HtmlError> {
        let idx = self.count;
        let fl = extra_fl
            | if bytes.is_ascii() {
                node_flags::PURE_ASCII
            } else {
                0
            };
        let (r, act) = if !span.in_arena {
            let lo = if ns_id != 0 || h16 != 0 {
                pack_span_meta(u64::from(span.lo), ns_id, h16)
            } else {
                u64::from(span.lo)
            };
            self.sink.on_scalar(self.regs, lo, span.len, kind, role, fl)
        } else {
            self.sink.on_scalar_bytes(self.regs, bytes, kind, role, fl)
        };
        self.regs = r;
        self.check(act)?;
        #[cfg(feature = "fmt-xml")]
        if span.in_arena && (ns_id != 0 || h16 != 0) {
            self.sink.set_node_meta(self.regs, idx, ns_id, h16);
        }
        self.count = idx + 1;
        Ok(idx)
    }

    fn finish(
        mut self,
        close_off: u64,
        _facts: &mut TreeFacts,
    ) -> Result<TreeTape<'src>, HtmlError> {
        self.sink.finish_regs(self.regs);
        #[cfg(feature = "fmt-xml")]
        if let Some(scopes) = _facts.share_ns_scopes() {
            self.sink.set_ns_scopes(scopes);
        }
        self.sink
            .finish(close_off)
            .map_err(|e| Self::map_err(Some(e.kind)))
    }
}

#[cfg(feature = "fmt-xml")]
#[inline(always)]
const fn pack_elem_lo(attr_count: u16, ns_decl_count: u16, ns_id: u8, name_hash16: u16) -> u64 {
    crate::model::pack_element_lo(attr_count, ns_decl_count, ns_id, name_hash16)
}

#[cfg(not(feature = "fmt-xml"))]
#[inline(always)]
const fn pack_elem_lo(attr_count: u16, ns_decl_count: u16, ns_id: u8, name_hash16: u16) -> u64 {
    let elem_flags = (if attr_count > 0 || ns_decl_count > 0 {
        1u64
    } else {
        0
    }) | (if ns_id == node_ns::HTML { 2u64 } else { 0 });
    (attr_count as u64)
        | ((ns_decl_count as u64) << 16)
        | (elem_flags << 32)
        | ((ns_id as u64) << 40)
        | ((name_hash16 as u64) << 48)
}

#[inline]
fn to_fact_span(span: StrSpan, bytes: &[u8], facts: &mut TreeFacts) -> FactSpan {
    if !span.in_arena {
        FactSpan::source(u64::from(span.lo), span.len)
    } else {
        facts.push_arena(bytes).unwrap_or(FactSpan::EMPTY)
    }
}
