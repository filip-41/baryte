//! Preorder 16-byte [`Node`] and flat [`TreeTape`] document representation.

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::mem::{align_of, offset_of, size_of};

use super::{
    NodeIdx, NodeKind, NodeRole, ParseErrorKind, SPAN_OFFSET_MASK, facts, hash_name16, node_flags,
    node_ns, pack_span_meta, unescape_json_string_append,
};

const ELEM_FLAG_HAS_ATTR_OR_NS: u8 = 1 << 0;
const ELEM_FLAG_IS_HTML_NS: u8 = 1 << 1;

/// Packs `(attr_count, ns_decl_count, ns_id, name_hash16)` into the 64-bit `lo` word of a
/// [`NodeKind::Element`] node (`w0 = attr_count | (ns_decl_count << 16)`,
/// `w1 = elem_flags | (ns_id << 8) | (name_hash16 << 16)`).
#[cfg(feature = "fmt-xml")]
#[inline(always)]
pub(crate) const fn pack_element_lo(
    attr_count: u16,
    ns_decl_count: u16,
    ns_id: u8,
    name_hash16: u16,
) -> u64 {
    let mut elem_flags = 0u8;
    if attr_count > 0 || ns_decl_count > 0 {
        elem_flags |= ELEM_FLAG_HAS_ATTR_OR_NS;
    }
    if ns_id == node_ns::HTML {
        elem_flags |= ELEM_FLAG_IS_HTML_NS;
    }
    (attr_count as u64)
        | ((ns_decl_count as u64) << 16)
        | ((elem_flags as u64) << 32)
        | ((ns_id as u64) << 40)
        | ((name_hash16 as u64) << 48)
}

/// Overflow direct-child count for containers whose inline 15-bit count saturated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct ChildCount {
    pub(crate) node: NodeIdx,
    pub(crate) count: u32,
}

/// A 16-byte preorder tape node inside a [`TreeTape`].
///
/// Container nodes store their subtree width in [`Node::n`], so the next sibling after container
/// `i` is always at index `i + nodes[i].n() as usize`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C, align(8))]
pub struct Node {
    // Raw `u8` tags keep FFI/ASM writes sound; `pub(crate)` fields prevent safe callers from
    // forging out-of-bounds spans or zero-width containers.
    pub(crate) lo: u64,
    pub(crate) n: u32,
    pub(crate) kind: u8,
    pub(crate) role: u8,
    pub(crate) flags: u16,
}

const _: () = {
    assert!(size_of::<Node>() == 16);
    assert!(align_of::<Node>() == 8);
    assert!(offset_of!(Node, lo) == 0);
    assert!(offset_of!(Node, n) == 8);
    assert!(offset_of!(Node, kind) == 12);
    assert!(offset_of!(Node, role) == 13);
    assert!(offset_of!(Node, flags) == 14);
};

impl Node {
    /// Constructs a raw 16-byte preorder tape node (crate-internal builder helper).
    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) const fn new_raw(
        lo: u64,
        n: u32,
        kind: NodeKind,
        role: NodeRole,
        flags: u16,
    ) -> Self {
        Self {
            lo,
            n,
            kind: kind as u8,
            role: role as u8,
            flags,
        }
    }

    /// Byte offset, opening delimiter offset, or raw 64-bit inline typed payload.
    #[inline]
    #[must_use]
    pub const fn lo(self) -> u64 {
        self.lo
    }
    /// Byte length for scalars, subtree node count (`>= 1`) for containers, or inline type metadata.
    #[inline]
    #[must_use]
    pub const fn n(self) -> u32 {
        self.n
    }

    /// Returns `true` if this node is a non-span inline scalar key (`null`, `bool`, `int`,
    /// `uint`, `float`, `date`, `timestamp`, `decimal`) formatted by [`Self::format_typed_key`].
    #[cfg(feature = "__columnar")]
    #[inline]
    pub(crate) fn is_typed_key(self) -> bool {
        matches!(
            self.kind(),
            Some(
                NodeKind::Null
                    | NodeKind::True
                    | NodeKind::False
                    | NodeKind::Int
                    | NodeKind::Uint
                    | NodeKind::Float
                    | NodeKind::Date32
                    | NodeKind::Timestamp64
                    | NodeKind::Decimal64
            )
        )
    }

    /// Formats a non-span inline scalar key (`null`, `bool`, `int`, `uint`, `float`, `date`,
    /// `timestamp`, `decimal`) into canonical key bytes matching `write::tape_key_bytes`.
    #[cfg(feature = "__columnar")]
    #[inline]
    pub(crate) fn format_typed_key(self, buf: &mut Vec<u8>) -> &[u8] {
        match self.kind() {
            Some(NodeKind::Null) => b"null",
            Some(NodeKind::True) => b"true",
            Some(NodeKind::False) => b"false",
            Some(NodeKind::Int) => {
                buf.clear();
                super::write::write_i64_bytes(self.lo() as i64, buf);
                buf.as_slice()
            }
            Some(NodeKind::Uint) => {
                buf.clear();
                super::write::write_u64_bytes(self.lo(), buf);
                buf.as_slice()
            }
            Some(NodeKind::Float) => {
                let f = f64::from_bits(self.lo());
                if f.is_nan() {
                    b"NaN"
                } else if f.is_infinite() {
                    if f.is_sign_negative() {
                        b"-Infinity"
                    } else {
                        b"Infinity"
                    }
                } else {
                    buf.clear();
                    super::write::write_f64_json_bytes(f, buf);
                    buf.as_slice()
                }
            }
            Some(NodeKind::Date32) => {
                buf.clear();
                super::write::write_date32_bytes(self.lo() as i32, buf);
                buf.as_slice()
            }
            Some(NodeKind::Timestamp64) => {
                buf.clear();
                let unit = match (self.n() >> 16) & 3 {
                    0 => super::columnar::TimeUnit::Second,
                    1 => super::columnar::TimeUnit::Millisecond,
                    2 => super::columnar::TimeUnit::Microsecond,
                    _ => super::columnar::TimeUnit::Nanosecond,
                };
                super::write::write_timestamp64_bytes(
                    self.lo() as i64,
                    unit,
                    (self.n() & 0xFFFF) as u16,
                    buf,
                );
                buf.as_slice()
            }
            Some(NodeKind::Decimal64) => {
                buf.clear();
                super::write::write_decimal128_bytes(
                    i128::from(self.lo() as i64),
                    ((self.n() >> 8) & 0xFF) as i8,
                    buf,
                );
                buf.as_slice()
            }
            _ => &[],
        }
    }

    /// Formats a non-span inline scalar key into a `Cow<'static, [u8]>`, avoiding heap allocation
    /// for static literals (`null`, `true`, `false`, `NaN`, `Infinity`, `-Infinity`).
    #[cfg(feature = "__columnar")]
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn format_typed_key_cow(self) -> Option<alloc::borrow::Cow<'static, [u8]>> {
        use alloc::borrow::Cow;
        match self.kind()? {
            NodeKind::Null => Some(Cow::Borrowed(b"null")),
            NodeKind::True => Some(Cow::Borrowed(b"true")),
            NodeKind::False => Some(Cow::Borrowed(b"false")),
            NodeKind::Float => {
                let f = f64::from_bits(self.lo());
                if f.is_nan() {
                    Some(Cow::Borrowed(b"NaN"))
                } else if f.is_infinite() {
                    Some(Cow::Borrowed(if f.is_sign_negative() {
                        b"-Infinity"
                    } else {
                        b"Infinity"
                    }))
                } else {
                    let mut tmp = Vec::new();
                    super::write::write_f64_json_bytes(f, &mut tmp);
                    Some(Cow::Owned(tmp))
                }
            }
            _ if self.is_typed_key() => {
                let mut tmp = Vec::new();
                let _ = self.format_typed_key(&mut tmp);
                Some(Cow::Owned(tmp))
            }
            _ => None,
        }
    }
    /// Scalar bitflags (see [`node_flags`]) or packed inline child count for containers.
    #[inline]
    #[must_use]
    pub const fn flags(self) -> u16 {
        self.flags
    }
    /// Returns the node's [`NodeKind`], or `None` if the raw tag is invalid.
    #[inline]
    #[must_use]
    pub const fn kind(self) -> Option<NodeKind> {
        NodeKind::from_u8(self.kind)
    }
    /// Returns the node's [`NodeRole`], or `None` if the raw tag is invalid.
    #[inline]
    #[must_use]
    pub const fn role(self) -> Option<NodeRole> {
        match self.role {
            0 => Some(NodeRole::Value),
            1 => Some(NodeRole::Key),
            _ => None,
        }
    }
    /// Returns `true` for container nodes (`Array`, `Object`, `Element`, `Document`).
    #[inline]
    #[must_use]
    pub const fn is_container(self) -> bool {
        matches!(self.kind(), Some(k) if k.is_container())
    }
    /// Returns the packed 16-bit screening name hash (`Element`/`Attr`/`String(Key)`), or `0`.
    #[inline]
    #[must_use]
    pub const fn name_hash16(self) -> u16 {
        if self.has_name_meta() {
            (self.lo >> 48) as u16
        } else {
            0
        }
    }
    /// Returns the packed 8-bit namespace ID (see [`node_ns`]) for markup/key nodes, or `0`.
    #[inline]
    #[must_use]
    pub const fn ns_id(self) -> u8 {
        if self.has_name_meta() {
            ((self.lo >> 40) & 0xFF) as u8
        } else {
            0
        }
    }
    #[inline]
    const fn has_name_meta(self) -> bool {
        self.kind == NodeKind::Element as u8
            || self.kind == NodeKind::Attr as u8
            || (self.kind == NodeKind::String as u8 && self.role == NodeRole::Key as u8)
    }
    /// Returns the packed attribute count for [`NodeKind::Element`] (saturating at `u16::MAX`).
    #[inline]
    #[must_use]
    pub const fn attr_count(self) -> u16 {
        if self.kind == NodeKind::Element as u8 {
            (self.lo & 0xFFFF) as u16
        } else {
            0
        }
    }
    /// Returns the packed namespace declaration count for [`NodeKind::Element`].
    #[inline]
    #[must_use]
    pub const fn ns_decl_count(self) -> u16 {
        if self.kind == NodeKind::Element as u8 {
            ((self.lo >> 16) & 0xFFFF) as u16
        } else {
            0
        }
    }
    /// Returns `true` when this [`NodeKind::Element`] carries attributes or namespace declarations.
    #[inline]
    #[must_use]
    pub const fn has_attr_or_ns(self) -> bool {
        self.kind == NodeKind::Element as u8
            && (((self.lo >> 32) as u8) & ELEM_FLAG_HAS_ATTR_OR_NS) != 0
    }
    /// Returns `true` when this markup node belongs to the HTML namespace.
    #[inline]
    #[must_use]
    pub const fn is_html_ns(self) -> bool {
        self.ns_id() == node_ns::HTML
            || if self.kind == NodeKind::Element as u8 {
                (((self.lo >> 32) as u8) & ELEM_FLAG_IS_HTML_NS) != 0
            } else {
                (self.flags & node_flags::IS_HTML_NS) != 0
            }
    }
    /// Returns `true` when this is a whitespace-only [`NodeKind::Text`] node.
    #[inline]
    #[must_use]
    pub const fn is_ws_only(self) -> bool {
        self.kind == NodeKind::Text as u8 && (self.flags & node_flags::IS_WS_ONLY) != 0
    }
}

/// Flat, preorder-indexed parsed document borrowing the original input bytes.
///
/// Scalar values stay zero-copy slices into [`TreeTape::src`] unless decoding or format conversion
/// places bytes in [`TreeTape::arena`].
#[derive(Debug, Clone)]
pub struct TreeTape<'src> {
    src: &'src [u8],
    pub(super) nodes: Vec<Node>,
    // Owned byte slab for decoded/non-contiguous scalars (`node_flags::IN_ARENA`). Empty for JSON.
    pub(super) arena: Vec<u8>,
    // Sorted by `ChildCount::node`; populated only when a container reaches `CONTAINER_MAX_CHILDREN`.
    pub(super) counts: Vec<ChildCount>,
    // Sparse read-only XML namespace scope table; `None` (zero heap allocation) when unused.
    pub(super) ns_scopes: Option<Arc<facts::NsScopeTable>>,
    pub(super) root_close: u64,
}

impl<'src> TreeTape<'src> {
    /// Creates an empty tape referencing `src`.
    #[must_use]
    pub(crate) const fn new(src: &'src [u8]) -> Self {
        Self {
            src,
            nodes: Vec::new(),
            arena: Vec::new(),
            counts: Vec::new(),
            ns_scopes: None,
            root_close: 0,
        }
    }

    /// Wraps pre-built parallel tape components with zero copies.
    #[cfg_attr(not(feature = "fmt-json"), allow(dead_code))]
    #[inline]
    #[must_use]
    pub(crate) fn from_parallel_parts(
        src: &'src [u8],
        nodes: Vec<Node>,
        arena: Vec<u8>,
        counts: Vec<ChildCount>,
        root_close: u64,
    ) -> Self {
        Self {
            src,
            nodes,
            arena,
            counts,
            ns_scopes: None,
            root_close,
        }
    }

    super::ref_getters! {
        /// Returns the original source byte slice borrowed by this tape.
        fn src -> &'src [u8] = |s| s.src;
        /// Returns the auxiliary byte arena used for [`node_flags::IN_ARENA`] scalars.
        fn arena -> &[u8] = |s| &s.arena;
        /// Returns all preorder [`Node`] entries in this document.
        fn nodes -> &[Node] = |s| &s.nodes;
        /// Returns the byte offset immediately past the root value's closing byte.
        fn root_close -> u64 = |s| s.root_close;
        /// Returns the sparse read-only XML namespace scope table attached to this tape, if any.
        fn ns_scopes -> Option<&facts::NsScopeTable> = |s| s.ns_scopes.as_deref();
    }

    /// Returns the index immediately past the subtree rooted at `idx` (`idx + n` for containers,
    /// `idx + 1` for scalars).
    #[inline]
    #[must_use]
    pub fn next_sibling(&self, idx: usize) -> usize {
        match self.nodes.get(idx).copied() {
            Some(node) if node.is_container() => idx.saturating_add((node.n() as usize).max(1)),
            _ => idx.saturating_add(1),
        }
    }

    /// Returns the direct child count of a container node (element count for arrays, member count
    /// for objects), or `None` if `idx` is out of bounds or not a container.
    #[inline]
    #[must_use]
    pub fn container_len(&self, idx: NodeIdx) -> Option<u32> {
        let node = *self.nodes.get(idx as usize)?;
        if !node.is_container() {
            return None;
        }
        let inline = node.flags & node_flags::CONTAINER_MAX_CHILDREN;
        if inline < node_flags::CONTAINER_MAX_CHILDREN {
            return Some(u32::from(inline));
        }
        self.counts
            .binary_search_by_key(&idx, |c| c.node)
            .ok()
            .map(|pos| self.counts[pos].count)
    }

    /// Returns the tape index of the first content child (after the tag QName and all attribute
    /// pairs) of [`NodeKind::Element`] at `elem_idx`, or the element's exclusive end index when
    /// it has no content children.
    ///
    /// Runs in O(1) (`elem_idx + 2 + 2 * attr_count`) whenever `attr_count < u16::MAX`, falling
    /// back to a linear attribute scan only if saturated or unpopulated.
    #[inline]
    #[must_use]
    pub fn first_content(&self, elem_idx: NodeIdx) -> usize {
        let i = elem_idx as usize;
        let Some(&elem) = self.nodes.get(i) else {
            return self.nodes.len();
        };
        if elem.kind() != Some(NodeKind::Element) {
            return (i + 1).min(self.nodes.len());
        }
        let end = i.saturating_add(elem.n() as usize).min(self.nodes.len());
        let attr_count = elem.attr_count();
        let mut cur = i
            .saturating_add(2)
            .saturating_add(2 * usize::from(attr_count))
            .min(end);
        while cur + 1 < end
            && self.nodes[cur].role() == Some(NodeRole::Key)
            && self.nodes[cur + 1].kind() == Some(NodeKind::Attr)
        {
            cur += 2;
        }
        cur
    }

    /// Returns `true` when `arr_idx` is a [`NodeKind::Array`] whose direct children each occupy
    /// exactly one tape slot (`node.n() - 1 == len`, satisfied by scalars as well as empty nested
    /// containers such as `[]` or `{}`), enabling O(1) random element indexing `arr_idx + 1 + k`.
    #[inline]
    #[must_use]
    pub fn is_all_scalar_array(&self, arr_idx: NodeIdx) -> bool {
        let Some(&node) = self.nodes.get(arr_idx as usize) else {
            return false;
        };
        if node.kind() != Some(NodeKind::Array) {
            return false;
        }
        self.container_len(arr_idx)
            .is_some_and(|len| node.n().saturating_sub(1) == len)
    }

    /// Lazily populates [`Node::name_hash16`] on unhashed [`NodeRole::Key`] string nodes whose
    /// bytes do not require escape decoding, enabling SIMD header screening without adding
    /// per-key hashing cost to raw JSON tape builds.
    pub fn ensure_key_hashes(&mut self) {
        let src = self.src;
        let arena = self.arena.as_slice();
        for node in &mut self.nodes {
            if node.role != NodeRole::Key as u8
                || node.kind != NodeKind::String as u8
                || (node.flags & node_flags::NEEDS_DECODE) != 0
                || node.name_hash16() != 0
            {
                continue;
            }
            let off = node.lo & SPAN_OFFSET_MASK;
            let start = off as usize;
            let end = start.saturating_add(node.n as usize);
            let buf = if (node.flags & node_flags::IN_ARENA) != 0 {
                arena
            } else {
                src
            };
            if let Some(raw) = buf.get(start..end) {
                node.lo = pack_span_meta(off, node.ns_id(), hash_name16(raw));
            }
        }
    }

    #[inline(always)]
    fn span_range(&self, node: Node, allow_arena: bool) -> Option<(bool, usize, usize)> {
        let in_arena = (node.flags & node_flags::IN_ARENA) != 0;
        if in_arena && !allow_arena {
            return None;
        }
        let kind = node.kind()?;
        if kind.is_container() || kind.is_inline_typed() {
            return None;
        }
        let start = usize::try_from(node.lo & SPAN_OFFSET_MASK).ok()?;
        let len = usize::try_from(node.n).ok()?;
        let end = start.checked_add(len)?;
        Some((in_arena, start, end))
    }

    /// Returns the raw byte slice for a span-backed scalar (from [`src`](Self::src) or
    /// [`arena`](Self::arena)), or `None` for containers, inline typed scalars, or invalid spans.
    #[inline]
    #[must_use]
    pub fn raw_bytes(&self, node: Node) -> Option<&[u8]> {
        let (in_arena, start, end) = self.span_range(node, true)?;
        if in_arena {
            self.arena.get(start..end)
        } else {
            self.src.get(start..end)
        }
    }

    /// Returns a zero-copy slice borrowing [`src`](Self::src) for source-backed scalars, or `None`
    /// if the node is arena-backed, a container, an inline typed scalar, or out of bounds.
    #[inline]
    #[must_use]
    pub fn src_bytes(&self, node: Node) -> Option<&'src [u8]> {
        let (_, start, end) = self.span_range(node, false)?;
        self.src.get(start..end)
    }

    /// Decodes a [`NodeKind::String`] node into `out` (clearing `out` first).
    ///
    /// Copies raw UTF-8 directly when [`node_flags::NEEDS_DECODE`] is unset, or unescapes RFC 8259
    /// escape sequences otherwise. Returns `None` if `node` is not a valid string node, or
    /// `Some(Err(kind))` on allocation or escape decoding failure.
    pub fn decode_string(
        &self,
        node: Node,
        out: &mut Vec<u8>,
    ) -> Option<Result<(), ParseErrorKind>> {
        if node.kind()? != NodeKind::String {
            return None;
        }
        let raw = self.raw_bytes(node)?;
        out.clear();
        if (node.flags & node_flags::NEEDS_DECODE) == 0 {
            if out.try_reserve(raw.len()).is_err() {
                return Some(Err(ParseErrorKind::OutOfMemory));
            }
            out.extend_from_slice(raw);
            return Some(Ok(()));
        }
        Some(unescape_json_string_append(raw, out))
    }

    /// Decodes a string or span node into an owned UTF-8 [`alloc::string::String`] using `buf` as
    /// reusable scratch space.
    #[must_use]
    pub fn decode_string_lossy(&self, node: Node, buf: &mut Vec<u8>) -> alloc::string::String {
        if matches!(self.decode_string(node, buf), Some(Ok(()))) {
            alloc::string::String::from_utf8_lossy(buf).into_owned()
        } else {
            self.raw_bytes(node)
                .map(|b| alloc::string::String::from_utf8_lossy(b).into_owned())
                .unwrap_or_default()
        }
    }

    /// Decodes any mapping key node (string, number, or inline typed scalar such as `null`,
    /// `bool`, `int`, `float` including `NaN`/`Infinity`/`-Infinity`) into canonical UTF-8 key
    /// bytes matching [`super::write`].
    #[cfg(feature = "__columnar")]
    #[inline]
    pub(crate) fn decode_key_bytes<'a>(&'a self, kn: Node, buf: &'a mut Vec<u8>) -> &'a [u8] {
        if kn.kind() == Some(NodeKind::String) {
            if (kn.flags & node_flags::NEEDS_DECODE) == 0 {
                return self.raw_bytes(kn).unwrap_or(&[]);
            }
            return if matches!(self.decode_string(kn, buf), Some(Ok(()))) {
                buf.as_slice()
            } else {
                &[]
            };
        }
        if kn.is_typed_key() {
            return kn.format_typed_key(buf);
        }
        if (kn.flags & node_flags::NEEDS_DECODE) == 0 {
            self.raw_bytes(kn).unwrap_or(&[])
        } else if matches!(self.decode_string(kn, buf), Some(Ok(()))) {
            buf.as_slice()
        } else {
            &[]
        }
    }

    /// Materializes the subtree rooted at `idx` as an owned [`super::columnar::ScalarValue`].
    #[cfg(feature = "__columnar")]
    #[must_use]
    pub fn to_scalar(&self, idx: usize) -> super::columnar::ScalarValue {
        self.to_scalar_depth(idx, 0)
    }

    #[cfg(feature = "__columnar")]
    fn to_scalar_depth(&self, idx: usize, depth: usize) -> super::columnar::ScalarValue {
        use super::columnar::ScalarValue;
        use alloc::string::String;

        const MAX_SCALAR_DEPTH: usize = 1024;
        if depth >= MAX_SCALAR_DEPTH {
            return ScalarValue::Null;
        }
        let Some(&n) = self.nodes.get(idx) else {
            return ScalarValue::Null;
        };
        let mut buf = Vec::new();
        match n.kind() {
            Some(NodeKind::Null) => ScalarValue::Null,
            Some(NodeKind::False) => ScalarValue::Bool(false),
            Some(NodeKind::True) => ScalarValue::Bool(true),
            Some(NodeKind::Int) => ScalarValue::Int64(n.lo() as i64),
            Some(NodeKind::Uint) => ScalarValue::UInt64(n.lo()),
            Some(NodeKind::Float) => ScalarValue::Float64(f64::from_bits(n.lo())),
            Some(NodeKind::Number) => self
                .raw_bytes(n)
                .and_then(|b| core::str::from_utf8(b).ok())
                .and_then(|s| {
                    s.parse::<i64>()
                        .ok()
                        .map(ScalarValue::Int64)
                        .or_else(|| s.parse::<u64>().ok().map(ScalarValue::UInt64))
                        .or_else(|| s.parse::<f64>().ok().map(ScalarValue::Float64))
                })
                .unwrap_or(ScalarValue::Null),
            Some(NodeKind::String) => ScalarValue::Utf8(self.decode_string_lossy(n, &mut buf)),
            Some(NodeKind::Array) => {
                let end = idx.saturating_add(n.n() as usize).min(self.nodes.len());
                let (mut items, mut ci) = (Vec::new(), idx + 1);
                while ci < end {
                    items.push(self.to_scalar_depth(ci, depth + 1));
                    ci = self.next_sibling(ci);
                }
                ScalarValue::List(items)
            }
            Some(NodeKind::Object) => {
                let end = idx.saturating_add(n.n() as usize).min(self.nodes.len());
                let (mut fields, mut ki) = (Vec::new(), idx + 1);
                while ki < end {
                    let kb = self.decode_key_bytes(self.nodes[ki], &mut buf);
                    let k = String::from_utf8_lossy(kb).into_owned().into_boxed_str();
                    let vi = self.next_sibling(ki);
                    if vi >= end {
                        break;
                    }
                    fields.push((k, self.to_scalar_depth(vi, depth + 1)));
                    ki = self.next_sibling(vi);
                }
                ScalarValue::Struct(fields)
            }
            Some(NodeKind::Text | NodeKind::Attr) => ScalarValue::Utf8(
                self.raw_bytes(n)
                    .map(|b| String::from_utf8_lossy(b).into_owned())
                    .unwrap_or_default(),
            ),
            Some(NodeKind::Document) => {
                let end = idx.saturating_add(n.n() as usize).min(self.nodes.len());
                let mut cur = idx + 1;
                while cur < end {
                    if self.nodes[cur].kind() == Some(NodeKind::Element) {
                        return self.to_scalar_depth(cur, depth + 1);
                    }
                    cur = self.next_sibling(cur);
                }
                ScalarValue::Null
            }
            Some(NodeKind::Element) => self.element_to_scalar(idx, depth),
            _ => ScalarValue::Null,
        }
    }

    #[cfg(feature = "__columnar")]
    fn element_to_scalar(&self, idx: usize, depth: usize) -> super::columnar::ScalarValue {
        use super::columnar::ScalarValue;
        use alloc::boxed::Box;
        use alloc::string::String;

        let end = idx
            .saturating_add(self.nodes[idx].n() as usize)
            .min(self.nodes.len());
        let mut attrs: Vec<(Box<str>, ScalarValue)> = Vec::new();
        let mut children: Vec<(String, Vec<usize>)> = Vec::new();
        let mut all_text = String::new();
        let mut non_ws_text = String::new();
        let mut buf = Vec::new();
        let mut cur = idx + 2;
        while cur < end {
            let cn = self.nodes[cur];
            match cn.kind() {
                Some(NodeKind::String) if cn.role() == Some(NodeRole::Key) => {
                    if cur + 1 < end && self.nodes[cur + 1].kind() == Some(NodeKind::Attr) {
                        let mut k = String::from("@");
                        k.push_str(&self.decode_string_lossy(cn, &mut buf));
                        let v = self
                            .raw_bytes(self.nodes[cur + 1])
                            .map(|b| String::from_utf8_lossy(b).into_owned())
                            .unwrap_or_default();
                        attrs.push((k.into_boxed_str(), ScalarValue::Utf8(v)));
                    }
                    cur += 2;
                }
                Some(NodeKind::Element) => {
                    let tag = self
                        .nodes
                        .get(cur + 1)
                        .and_then(|tn| self.raw_bytes(*tn))
                        .map(|b| String::from_utf8_lossy(b).into_owned())
                        .unwrap_or_default();
                    if let Some((_, list)) = children.iter_mut().find(|(t, _)| *t == tag) {
                        list.push(cur);
                    } else {
                        children.push((tag, alloc::vec![cur]));
                    }
                    cur = self.next_sibling(cur);
                }
                Some(NodeKind::Text) => {
                    if let Some(b) = self.raw_bytes(cn) {
                        let s = String::from_utf8_lossy(b);
                        all_text.push_str(&s);
                        if !cn.is_ws_only() {
                            non_ws_text.push_str(&s);
                        }
                    }
                    cur += 1;
                }
                _ => cur = self.next_sibling(cur),
            }
        }
        if attrs.is_empty() && children.is_empty() {
            return ScalarValue::Utf8(all_text);
        }
        let mut fields =
            Vec::with_capacity(attrs.len() + children.len() + usize::from(!non_ws_text.is_empty()));
        fields.extend(attrs);
        if !non_ws_text.is_empty() {
            fields.push((Box::from("#text"), ScalarValue::Utf8(non_ws_text)));
        }
        for (tag, indices) in children {
            let val = if indices.len() == 1 {
                self.to_scalar_depth(indices[0], depth + 1)
            } else {
                ScalarValue::List(
                    indices
                        .into_iter()
                        .map(|ci| self.to_scalar_depth(ci, depth + 1))
                        .collect(),
                )
            };
            fields.push((tag.into_boxed_str(), val));
        }
        ScalarValue::Struct(fields)
    }
}
