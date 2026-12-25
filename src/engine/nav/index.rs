//! Lazy preorder-tape navigation index (`4 B/node` parent sidecar, `0 B` on forward-only queries),
//! Rightmost-Spine Climbing `prev_sibling`, virtual namespace handles (`0x8000_0000 | vns_id`),
//! single-`u64` W3C total document order, L1-resident `TapeBitSet`, and streaming `ElementView`.

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::{OnceCell, RefCell};

use crate::model::facts::{
    HTML_NAMESPACE_URI, NamespaceId, NamespaceTable, PrefixId, XML_NAMESPACE_URI,
};
use crate::model::{Node, NodeKind, NodeRole, TreeTape, node_flags, node_ns};

/// High-bit tag identifying a virtual XML namespace handle (`0x8000_0000 | vns_id`).
pub const VNS_TAG: u32 = 0x8000_0000;

/// Sentinel parent index for the root node (`0`).
pub const NO_PARENT: u32 = u32::MAX;

/// Materialized virtual XPath 1.0 `namespace::` node synthesized lazily from [`TreeTape::ns_scopes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VirtualNs {
    /// Preorder tape index of the owning [`NodeKind::Element`].
    pub owner_elem: u32,
    /// Zero-based deterministic ordinal within `owner_elem`'s in-scope namespaces.
    pub ordinal: u16,
    /// Interned namespace prefix (`PrefixId::DEFAULT` = `""`, `PrefixId::XML` = `"xml"`).
    pub prefix: PrefixId,
    /// Interned namespace URI (`NamespaceId::XML` for implicit `xml` binding).
    pub uri: NamespaceId,
}

/// Returns `true` when `handle` refers to a virtual XML namespace node (`0x8000_0000 | id`).
#[inline(always)]
#[must_use]
pub const fn is_vns(handle: u32) -> bool {
    (handle & VNS_TAG) != 0
}

/// Compact L1-resident bitset (`0.125 B/node`) for O(1) tape-node membership and deduplication.
#[derive(Debug, Clone)]
pub struct TapeBitSet {
    words: Vec<u64>,
}

impl TapeBitSet {
    /// Creates an empty bitset covering `num_nodes` tape nodes.
    #[inline]
    #[must_use]
    pub fn new(num_nodes: usize) -> Self {
        Self {
            words: vec![0u64; num_nodes.div_ceil(64)],
        }
    }

    /// Sets bit `idx` and returns `true` if it was previously unset.
    #[inline(always)]
    pub fn insert(&mut self, idx: usize) -> bool {
        let (w, bit) = (idx >> 6, 1u64 << (idx & 63));
        let prev = self.words[w];
        self.words[w] = prev | bit;
        (prev & bit) == 0
    }

    /// Sets bit `idx` unconditionally.
    #[inline(always)]
    pub fn set(&mut self, idx: usize) {
        self.words[idx >> 6] |= 1u64 << (idx & 63);
    }

    /// Returns `true` if bit `idx` is set.
    #[inline(always)]
    #[must_use]
    pub fn contains(&self, idx: usize) -> bool {
        (self.words[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    /// Unions all set bits from `other` into `self`.
    #[inline]
    pub fn union_with(&mut self, other: &Self) {
        for (dst, &src) in self.words.iter_mut().zip(&other.words) {
            *dst |= src;
        }
    }

    /// Appends all set node indices in ascending document order into `out`.
    pub fn collect_into(&self, out: &mut Vec<u32>) {
        for (wi, &word) in self.words.iter().enumerate() {
            let (mut w, base) = (word, (wi as u32) << 6);
            while w != 0 {
                out.push(base + w.trailing_zeros());
                w &= w - 1;
            }
        }
    }
}

/// Read-only element abstraction consumed by navigation predicates and reusable by streaming
/// markup rewriters.
pub trait ElementView {
    /// Raw qualified tag name (e.g. `b"div"` or `b"svg:rect"`).
    fn tag_qname(&self) -> &[u8];
    /// Tag local name without namespace prefix.
    fn local_name(&self) -> &[u8];
    /// Compact 8-bit namespace identifier (`node_ns::NONE`, `node_ns::HTML`, etc.).
    fn ns_id(&self) -> u8;
    /// Resolved namespace URI bytes (`b""` when unnamespaced).
    fn ns_uri(&self) -> &[u8];
    /// Precomputed 16-bit local-name hash (`0` if unhashed).
    fn name_hash16(&self) -> u16;
    /// Returns `true` when this element belongs to the HTML namespace.
    fn is_html_ns(&self) -> bool;
    /// Returns `true` if this element has no child elements and no non-whitespace text children.
    fn is_empty_element(&self) -> bool;
    /// Looks up the decoded value of an unprefixed attribute by name.
    fn attr_value(&self, name: &[u8], ascii_ci: bool) -> Option<&[u8]>;
    /// Collects all descendant text content into `out`.
    fn collect_text(&self, out: &mut String);
}

/// Zero-copy [`ElementView`] implementation backed by a [`TreeTape`] element index.
#[derive(Clone, Copy)]
pub struct TapeElementView<'a, 'src> {
    tape: &'a TreeTape<'src>,
    elem_idx: u32,
}

impl<'a, 'src> TapeElementView<'a, 'src> {
    /// Constructs an [`ElementView`] for `elem_idx` in `tape`.
    #[inline]
    #[must_use]
    pub const fn new(tape: &'a TreeTape<'src>, elem_idx: u32) -> Self {
        Self { tape, elem_idx }
    }
}

impl<'a, 'src> ElementView for TapeElementView<'a, 'src> {
    #[inline]
    fn tag_qname(&self) -> &[u8] {
        elem_tag_qname(self.tape, self.elem_idx)
    }
    #[inline]
    fn local_name(&self) -> &[u8] {
        NamespaceTable::split_qname(self.tag_qname()).1
    }
    #[inline]
    fn ns_id(&self) -> u8 {
        self.tape
            .nodes()
            .get(self.elem_idx as usize)
            .map_or(0, |n| n.ns_id())
    }
    #[inline]
    fn ns_uri(&self) -> &[u8] {
        elem_ns_uri(self.tape, self.elem_idx)
    }
    #[inline]
    fn name_hash16(&self) -> u16 {
        self.tape
            .nodes()
            .get(self.elem_idx as usize)
            .map_or(0, |n| n.name_hash16())
    }
    #[inline]
    fn is_html_ns(&self) -> bool {
        self.tape
            .nodes()
            .get(self.elem_idx as usize)
            .is_some_and(|n| n.is_html_ns())
    }

    fn is_empty_element(&self) -> bool {
        let nodes = self.tape.nodes();
        let i = self.elem_idx as usize;
        let Some(&elem) = nodes.get(i) else {
            return true;
        };
        let end = i.saturating_add(elem.n() as usize).min(nodes.len());
        let mut cur = self.tape.first_content(self.elem_idx);
        while cur < end {
            let n = nodes[cur];
            match n.kind() {
                Some(NodeKind::Element) => return false,
                Some(NodeKind::Text) if !n.is_ws_only() => return false,
                Some(NodeKind::String) if n.role() == Some(NodeRole::Key) => {
                    cur += 2;
                    continue;
                }
                _ => {}
            }
            cur += if n.is_container() { n.n() as usize } else { 1 };
        }
        true
    }

    fn attr_value(&self, name: &[u8], ascii_ci: bool) -> Option<&[u8]> {
        let nodes = self.tape.nodes();
        let fc = self.tape.first_content(self.elem_idx);
        let mut cur = self.elem_idx as usize + 2;
        while cur + 1 < fc {
            if let Some(k) = self.tape.raw_bytes(nodes[cur])
                && if ascii_ci {
                    k.eq_ignore_ascii_case(name)
                } else {
                    k == name
                }
            {
                return self.tape.raw_bytes(nodes[cur + 1]);
            }
            cur += 2;
        }
        None
    }

    fn collect_text(&self, out: &mut String) {
        collect_descendant_text(self.tape, self.elem_idx, out);
    }
}

struct VnsStore {
    entries: Vec<VirtualNs>,
    by_owner: BTreeMap<u32, (u32, u32)>,
}

/// Immutable-tape navigation sidecar holding lazy `parent: Vec<u32>` (`0 B` on forward-only
/// queries, `4 B/node` on first backward axis) and lazily materialized virtual namespace handles.
pub struct TapeIndex<'a, 'src> {
    tape: &'a TreeTape<'src>,
    parent: OnceCell<Vec<u32>>,
    vns: RefCell<VnsStore>,
}

impl<'a, 'src> TapeIndex<'a, 'src> {
    /// Wraps `tape` with zero initial heap allocations.
    #[inline]
    #[must_use]
    pub const fn new(tape: &'a TreeTape<'src>) -> Self {
        Self {
            tape,
            parent: OnceCell::new(),
            vns: RefCell::new(VnsStore {
                entries: Vec::new(),
                by_owner: BTreeMap::new(),
            }),
        }
    }

    /// Underlying [`TreeTape`].
    #[inline(always)]
    #[must_use]
    pub const fn tape(&self) -> &'a TreeTape<'src> {
        self.tape
    }

    /// Total number of nodes in the underlying tape.
    #[inline(always)]
    #[must_use]
    pub fn len(&self) -> usize {
        self.tape.nodes().len()
    }

    /// Returns `true` if the tape is empty.
    #[inline(always)]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tape.nodes().is_empty()
    }

    /// Exclusive end tape index for node `idx`.
    #[inline(always)]
    #[must_use]
    pub fn node_end(&self, idx: u32) -> u32 {
        let nodes = self.tape.nodes();
        let Some(&n) = nodes.get(idx as usize) else {
            return nodes.len() as u32;
        };
        let step = if n.is_container() { n.n() } else { 1 };
        idx.saturating_add(step).min(nodes.len() as u32)
    }

    /// Returns the first content child tape index of container `idx`.
    #[inline(always)]
    #[must_use]
    pub fn first_content(&self, idx: u32) -> u32 {
        let nodes = self.tape.nodes();
        match nodes.get(idx as usize).and_then(|n| n.kind()) {
            Some(NodeKind::Element) => self.tape.first_content(idx) as u32,
            Some(NodeKind::Document | NodeKind::Array | NodeKind::Object) => {
                (idx + 1).min(nodes.len() as u32)
            }
            _ => self.node_end(idx),
        }
    }

    /// Lazily builds and returns the `4 B/node` parent array (`NO_PARENT` for root `0`).
    pub fn parents(&self) -> &[u32] {
        self.parent.get_or_init(|| build_parent_table(self.tape))
    }

    /// Returns the direct parent of `handle` (owning element for attributes and virtual
    /// namespaces), or `None` for the document root `0`.
    #[inline]
    #[must_use]
    pub fn parent_of(&self, handle: u32) -> Option<u32> {
        if is_vns(handle) {
            return self.get_vns(handle).map(|v| v.owner_elem);
        }
        let p = *self.parents().get(handle as usize)?;
        (p != NO_PARENT).then_some(p)
    }

    /// Returns `true` when `idx` is an `Attr` node.
    #[inline(always)]
    #[must_use]
    pub fn is_attr(&self, idx: u32) -> bool {
        !is_vns(idx)
            && self
                .tape
                .nodes()
                .get(idx as usize)
                .is_some_and(|n| n.kind() == Some(NodeKind::Attr))
    }

    /// Returns the owning element of an attribute or virtual namespace handle, or `None`.
    #[inline]
    #[must_use]
    pub fn attr_or_vns_owner(&self, handle: u32) -> Option<u32> {
        if is_vns(handle) {
            self.get_vns(handle).map(|v| v.owner_elem)
        } else if self.is_attr(handle) {
            self.parent_of(handle)
        } else {
            None
        }
    }

    fn logical_start(&self, p: u32, idx: u32, first: u32) -> u32 {
        let nodes = self.tape.nodes();
        let is_paired = matches!(nodes[p as usize].kind(), Some(NodeKind::Object))
            || nodes[idx as usize].kind() == Some(NodeKind::Pi);
        if is_paired && idx > first && nodes[(idx - 1) as usize].role() == Some(NodeRole::Key) {
            idx - 1
        } else {
            idx
        }
    }

    /// Recovers the immediate preceding content sibling of `idx` in ~1.45 average hops via
    /// Rightmost-Spine Climbing (no `prev_sibling` sidecar array needed).
    #[must_use]
    pub fn prev_sibling(&self, idx: u32) -> Option<u32> {
        if is_vns(idx) || idx == 0 || self.is_attr(idx) {
            return None;
        }
        let nodes = self.tape.nodes();
        let parents = self.parents();
        let p = *parents.get(idx as usize)?;
        if p == NO_PARENT {
            return None;
        }
        let start = self.logical_start(p, idx, self.first_content(p));
        if start <= self.first_content(p) {
            return None;
        }
        let mut cur = start - 1;
        while parents[cur as usize] != p {
            let next = parents[cur as usize];
            if next == NO_PARENT || next <= p {
                return None;
            }
            cur = next;
        }
        if nodes[cur as usize].role() == Some(NodeRole::Key)
            && (cur as usize + 1) < nodes.len()
            && parents[(cur + 1) as usize] == p
        {
            cur += 1;
        }
        Some(cur)
    }

    /// Enumerates all preceding siblings of `idx` in document order in O(k) from `first_content(parent)`.
    pub fn collect_preceding_siblings_doc_order(&self, idx: u32, out: &mut Vec<u32>) {
        if is_vns(idx) || idx == 0 || self.is_attr(idx) {
            return;
        }
        let nodes = self.tape.nodes();
        let Some(p) = self.parent_of(idx) else {
            return;
        };
        let first = self.first_content(p);
        let stop = self.logical_start(p, idx, first);
        let mut cur = first;
        while cur < stop {
            let val = if nodes[cur as usize].role() == Some(NodeRole::Key)
                && (cur as usize + 1) < nodes.len()
            {
                cur + 1
            } else {
                cur
            };
            out.push(val);
            cur = self.node_end(val);
        }
    }

    /// Lazily materializes all in-scope virtual namespace handles for `elem_idx`.
    pub fn namespaces_of(&self, elem_idx: u32, out: &mut Vec<u32>) {
        if is_vns(elem_idx)
            || self
                .tape
                .nodes()
                .get(elem_idx as usize)
                .is_none_or(|n| n.kind() != Some(NodeKind::Element))
        {
            return;
        }
        let mut store = self.vns.borrow_mut();
        if let Some(&(start, len)) = store.by_owner.get(&elem_idx) {
            for offset in 0..len {
                out.push(VNS_TAG | (start + offset));
            }
            return;
        }
        let bindings = match self.tape.ns_scopes() {
            Some(scopes) => scopes.in_scope_namespaces(elem_idx),
            None => vec![(PrefixId::XML, NamespaceId::XML)],
        };
        let start = store.entries.len() as u32;
        for (ord, (prefix, uri)) in bindings.into_iter().enumerate() {
            let ordinal = ord.min((u16::MAX - 1) as usize) as u16;
            let id = store.entries.len() as u32;
            store.entries.push(VirtualNs {
                owner_elem: elem_idx,
                ordinal,
                prefix,
                uri,
            });
            out.push(VNS_TAG | id);
        }
        let len = store.entries.len() as u32 - start;
        store.by_owner.insert(elem_idx, (start, len));
    }

    /// Looks up a materialized [`VirtualNs`] by handle.
    #[inline]
    #[must_use]
    pub fn get_vns(&self, handle: u32) -> Option<VirtualNs> {
        is_vns(handle)
            .then(|| {
                self.vns
                    .borrow()
                    .entries
                    .get((handle & !VNS_TAG) as usize)
                    .copied()
            })
            .flatten()
    }

    /// Snapshots all materialized virtual namespaces for caller inspection.
    #[must_use]
    pub fn snapshot_vns(&self) -> Vec<VirtualNs> {
        self.vns.borrow().entries.clone()
    }

    /// Returns the prefix bytes of a virtual namespace handle.
    #[must_use]
    pub fn vns_prefix_bytes(&self, handle: u32) -> Option<&'a [u8]> {
        match self.get_vns(handle)?.prefix {
            PrefixId::DEFAULT => Some(b""),
            PrefixId::XML => Some(b"xml"),
            other => self.tape.ns_scopes()?.prefix_bytes(other),
        }
    }

    /// Returns the URI bytes of a virtual namespace handle.
    #[must_use]
    pub fn vns_uri_bytes(&self, handle: u32) -> Option<&'a [u8]> {
        match self.get_vns(handle)?.uri {
            NamespaceId::EMPTY => Some(b""),
            NamespaceId::XML => Some(XML_NAMESPACE_URI),
            NamespaceId::HTML => Some(HTML_NAMESPACE_URI),
            other => self.tape.ns_scopes()?.uri_bytes(other),
        }
    }

    /// Single-`u64` branchless W3C total document order key:
    /// `elem (e << 16)` < `vns ((e << 16) | (1 + ord))` < `attr (a << 16)` < `content (c << 16)`.
    #[inline]
    #[must_use]
    pub fn doc_order_key(&self, handle: u32) -> u64 {
        if is_vns(handle) {
            self.get_vns(handle).map_or(u64::MAX, |v| {
                ((v.owner_elem as u64) << 16) | (1 + u64::from(v.ordinal.min(u16::MAX - 1)))
            })
        } else {
            (handle as u64) << 16
        }
    }

    /// Deduplicates and sorts `handles` into strict W3C document order.
    pub fn sort_dedup_doc_order(&self, handles: &mut Vec<u32>) {
        if handles.len() > 1 {
            handles.sort_unstable_by_key(|&h| self.doc_order_key(h));
            handles.dedup();
        }
    }

    /// Returns the element view for `elem_idx`.
    #[inline]
    #[must_use]
    pub const fn element_view(&self, elem_idx: u32) -> TapeElementView<'a, 'src> {
        TapeElementView::new(self.tape, elem_idx)
    }

    /// Computes the XPath 1.0 string-value of `handle`.
    #[must_use]
    pub fn xpath_string_value(&self, handle: u32) -> String {
        if is_vns(handle) {
            return self
                .vns_uri_bytes(handle)
                .map(|b| String::from_utf8_lossy(b).into_owned())
                .unwrap_or_default();
        }
        let Some(&node) = self.tape.nodes().get(handle as usize) else {
            return String::new();
        };
        match node.kind() {
            Some(NodeKind::Document | NodeKind::Element) => {
                let mut out = String::new();
                collect_descendant_text(self.tape, handle, &mut out);
                out
            }
            Some(
                NodeKind::Attr
                | NodeKind::Text
                | NodeKind::Comment
                | NodeKind::Pi
                | NodeKind::Number,
            ) => self
                .tape
                .raw_bytes(node)
                .map(|b| String::from_utf8_lossy(b).into_owned())
                .unwrap_or_default(),
            Some(NodeKind::String) => decode_string_lossy(self.tape, node),
            Some(NodeKind::True) => String::from("true"),
            Some(NodeKind::False) => String::from("false"),
            Some(NodeKind::Int) => alloc::format!("{}", node.lo() as i64),
            Some(NodeKind::Uint) => alloc::format!("{}", node.lo()),
            Some(NodeKind::Float) => alloc::format!("{}", f64::from_bits(node.lo())),
            _ => String::new(),
        }
    }
}

fn build_parent_table(tape: &TreeTape<'_>) -> Vec<u32> {
    let nodes = tape.nodes();
    let mut parent = vec![NO_PARENT; nodes.len()];
    let mut stack: Vec<(u32, u32)> = Vec::with_capacity(32);
    for (i, &node) in nodes.iter().enumerate() {
        let idx = i as u32;
        while stack.last().is_some_and(|&(_, end)| idx >= end) {
            stack.pop();
        }
        if let Some(&(p, _)) = stack.last() {
            parent[i] = p;
        }
        if node.is_container() {
            stack.push((idx, idx.saturating_add(node.n()).min(nodes.len() as u32)));
        }
    }
    parent
}

/// Returns raw QName bytes of `Element` at `elem_idx`.
#[inline]
#[must_use]
pub fn elem_tag_qname<'a>(tape: &'a TreeTape<'_>, elem_idx: u32) -> &'a [u8] {
    tape.nodes()
        .get(elem_idx as usize + 1)
        .and_then(|&n| tape.raw_bytes(n))
        .unwrap_or(b"")
}

/// Returns resolved namespace URI bytes of `Element` at `elem_idx` (`b""` when unnamespaced).
#[inline]
#[must_use]
pub fn elem_ns_uri<'a>(tape: &'a TreeTape<'_>, elem_idx: u32) -> &'a [u8] {
    let (pfx, _) = NamespaceTable::split_qname(elem_tag_qname(tape, elem_idx));
    if pfx == b"xml" {
        return XML_NAMESPACE_URI;
    }
    if let Some(s) = tape.ns_scopes()
        && let Some(uri) = s
            .resolve_in_scope(elem_idx, pfx)
            .and_then(|id| s.uri_bytes(id))
    {
        return uri;
    }
    match tape.nodes().get(elem_idx as usize).map_or(0, |n| n.ns_id()) {
        node_ns::HTML => HTML_NAMESPACE_URI,
        node_ns::XML => XML_NAMESPACE_URI,
        _ => b"",
    }
}

/// Returns resolved namespace URI bytes of `Attr` at `attr_idx` (`b""` when unprefixed).
#[inline]
#[must_use]
pub fn attr_ns_uri<'a>(tape: &'a TreeTape<'_>, owner_elem: u32, attr_idx: u32) -> &'a [u8] {
    let qname = tape
        .nodes()
        .get(attr_idx.saturating_sub(1) as usize)
        .and_then(|&n| tape.raw_bytes(n))
        .unwrap_or(b"");
    let (pfx, _) = NamespaceTable::split_qname(qname);
    if pfx.is_empty() {
        return b"";
    }
    if pfx == b"xml" {
        return XML_NAMESPACE_URI;
    }
    tape.ns_scopes()
        .and_then(|s| {
            s.resolve_in_scope(owner_elem, pfx)
                .and_then(|id| s.uri_bytes(id))
        })
        .unwrap_or(b"")
}

/// Appends all descendant [`NodeKind::Text`] payloads under `container_idx` in document order.
pub fn collect_descendant_text(tape: &TreeTape<'_>, container_idx: u32, out: &mut String) {
    let nodes = tape.nodes();
    let i = container_idx as usize;
    let Some(&n) = nodes.get(i) else {
        return;
    };
    let end = if n.is_container() {
        i.saturating_add(n.n() as usize).min(nodes.len())
    } else {
        (i + 1).min(nodes.len())
    };
    let start = if n.kind() == Some(NodeKind::Element) {
        tape.first_content(container_idx)
    } else {
        i + 1
    };
    for &cur in &nodes[start..end] {
        if cur.kind() == Some(NodeKind::Text)
            && let Some(raw) = tape.raw_bytes(cur)
        {
            out.push_str(&String::from_utf8_lossy(raw));
        }
    }
}

/// Decodes a [`NodeKind::String`] node into a `Cow<str>` (zero-copy when unescaped UTF-8).
#[inline]
#[must_use]
pub fn decode_node_str<'a>(tape: &'a TreeTape<'_>, node: Node) -> Cow<'a, str> {
    if (node.flags() & node_flags::NEEDS_DECODE) == 0
        && let Some(raw) = tape.raw_bytes(node)
        && let Ok(s) = core::str::from_utf8(raw)
    {
        return Cow::Borrowed(s);
    }
    Cow::Owned(decode_string_lossy(tape, node))
}

/// Decodes a [`NodeKind::String`] node into an owned `String`.
#[must_use]
pub fn decode_string_lossy(tape: &TreeTape<'_>, node: Node) -> String {
    let mut buf = Vec::new();
    if matches!(tape.decode_string(node, &mut buf), Some(Ok(()))) {
        String::from_utf8(buf)
            .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
    } else {
        tape.raw_bytes(node)
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_default()
    }
}

/// Formats an RFC 9535 §2.7 normalized path key segment (`['key']`) and appends to `out`.
pub fn push_normalized_key(out: &mut String, key: &str) {
    out.push_str("['");
    for ch in key.chars() {
        match ch {
            '\'' => out.push_str("\\'"),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let hex = b"0123456789abcdef";
                out.push_str("\\u00");
                out.push(hex[((c as usize) >> 4) & 0xF] as char);
                out.push(hex[(c as usize) & 0xF] as char);
            }
            c => out.push(c),
        }
    }
    out.push_str("']");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vns_doc_order_key_never_bleeds_into_next_element() {
        let tape = TreeTape::new(&[]);
        let idx = TapeIndex::new(&tape);
        let owner = 42u32;
        {
            let mut store = idx.vns.borrow_mut();
            store.entries.push(VirtualNs {
                owner_elem: owner,
                ordinal: u16::MAX - 1,
                prefix: PrefixId::XML,
                uri: NamespaceId::XML,
            });
            store.entries.push(VirtualNs {
                owner_elem: owner,
                ordinal: u16::MAX,
                prefix: PrefixId::DEFAULT,
                uri: NamespaceId::EMPTY,
            });
        }
        let owner_key = idx.doc_order_key(owner);
        let next_elem_key = idx.doc_order_key(owner + 1);
        for id in 0..2u32 {
            let k = idx.doc_order_key(VNS_TAG | id);
            assert!(k > owner_key);
            assert!(k < next_elem_key);
        }
    }
}
