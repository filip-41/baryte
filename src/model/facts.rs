//! Opt-in read-only semantic facts side-table paired optionally with [`crate::model::TreeTape`].
//!
//! Formats carrying structural metadata beyond JSON values (XML attributes, namespaces, PIs,
//! DOCTYPE/CDATA; YAML tags, anchors, aliases; style hints; comments) attach [`TreeFacts`]
//! alongside the tape. Formats without auxiliary metadata pay zero allocation.

#![forbid(unsafe_code)]

use alloc::collections::BTreeSet;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use core::ops::{BitAnd, BitOr, BitOrAssign, Sub};

use crate::model::columnar::hash::{DEFAULT_HASH_SEED, hash_bytes, mix64};

macro_rules! const_methods {
    ($($(#[$doc:meta])* fn $name:ident($self:ident $(, $arg:ident : $ty:ty)*) -> $ret:ty = $body:expr;)*) => {$(
        $(#[$doc])*
        #[inline] #[must_use]
        pub const fn $name($self $(, $arg: $ty)*) -> $ret { $body }
    )*};
}

/// Bitflag set of semantic fact kinds present in [`TreeFacts`] or dropped on format conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(transparent)]
pub struct FactMask(u32);

impl FactMask {
    /// Empty fact set.
    pub const NONE: Self = Self(0);
    /// XML element attributes.
    pub const XML_ATTR: Self = Self(1 << 0);
    /// XML namespace declarations and scopes.
    pub const XML_NAMESPACE: Self = Self(1 << 1);
    /// XML processing instructions (`<?target data?>`).
    pub const XML_PI: Self = Self(1 << 2);
    /// XML DOCTYPE declarations.
    pub const XML_DOCTYPE: Self = Self(1 << 3);
    /// XML CDATA sections.
    pub const XML_CDATA: Self = Self(1 << 4);
    /// YAML tags (`!tag`, `!!str`).
    pub const YAML_TAG: Self = Self(1 << 5);
    /// YAML anchors (`&anchor`).
    pub const YAML_ANCHOR: Self = Self(1 << 6);
    /// YAML aliases (`*alias`).
    pub const YAML_ALIAS: Self = Self(1 << 7);
    /// Scalar or container spelling style hints.
    pub const STYLE: Self = Self(1 << 8);
    /// Comments attached to nodes.
    pub const COMMENT: Self = Self(1 << 9);
    /// CBOR semantic tag (`Major 6`).
    pub const CBOR_TAG: Self = Self(1 << 10);
    /// MessagePack extension payload (`type + bytes`).
    pub const MSGPACK_EXT: Self = Self(1 << 11);
    /// Raw arbitrary-precision integer or decimal spelling.
    pub const RAW_NUMERIC: Self = Self(1 << 12);
    /// Live expression or template syntax (e.g. HCL raw expressions and interpolated templates).
    pub const TEMPLATE_EXPR: Self = Self(1 << 13);
    /// All recognized fact bits.
    pub const ALL: Self = Self((1 << 14) - 1);

    const_methods!(
        /// Raw `u32` bits.
        fn bits(self) -> u32 = self.0;
        /// Returns `true` when no bits are set.
        fn is_empty(self) -> bool = self.0 == 0;
        /// Returns `true` when every bit in `other` is set in `self`.
        fn contains(self, other: Self) -> bool = (self.0 & other.0) == other.0;
        /// Returns `true` when any bit in `other` is set in `self`.
        fn intersects(self, other: Self) -> bool = (self.0 & other.0) != 0;
        /// Returns the union of `self` and `other`.
        fn union(self, other: Self) -> Self = Self(self.0 | other.0);
        /// Returns bits set in `self` and unset in `other`.
        fn difference(self, other: Self) -> Self = Self(self.0 & !other.0);
    );

    /// Inserts all bits from `other` into `self`.
    #[inline]
    pub const fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }
}

macro_rules! impl_mask_binop {
    ($($trait:ident::$method:ident => |$a:ident, $b:ident| $e:expr),* $(,)?) => {$(
        impl $trait for FactMask {
            type Output = Self;
            #[inline] fn $method(self, rhs: Self) -> Self { let ($a, $b) = (self, rhs); $e }
        }
    )*};
}
impl_mask_binop!(
    BitOr::bitor => |a, b| a.union(b),
    BitAnd::bitand => |a, b| Self(a.0 & b.0),
    Sub::sub => |a, b| a.difference(b),
);

impl BitOrAssign for FactMask {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

const FACT_MASK_NAMES: [(FactMask, &str); 14] = [
    (FactMask::XML_ATTR, "xml-attr"),
    (FactMask::XML_NAMESPACE, "xml-namespace"),
    (FactMask::XML_PI, "xml-pi"),
    (FactMask::XML_DOCTYPE, "xml-doctype"),
    (FactMask::XML_CDATA, "xml-cdata"),
    (FactMask::YAML_TAG, "yaml-tag"),
    (FactMask::YAML_ANCHOR, "yaml-anchor"),
    (FactMask::YAML_ALIAS, "yaml-alias"),
    (FactMask::STYLE, "style"),
    (FactMask::COMMENT, "comment"),
    (FactMask::CBOR_TAG, "cbor-tag"),
    (FactMask::MSGPACK_EXT, "msgpack-ext"),
    (FactMask::RAW_NUMERIC, "raw-numeric"),
    (FactMask::TEMPLATE_EXPR, "template-expr"),
];

impl fmt::Display for FactMask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_empty() {
            return f.write_str("none");
        }
        let mut first = true;
        for (bit, name) in FACT_MASK_NAMES {
            if self.contains(bit) {
                if !first {
                    f.write_str(", ")?;
                }
                f.write_str(name)?;
                first = false;
            }
        }
        if first {
            write!(f, "0x{:x}", self.0)?;
        }
        Ok(())
    }
}

/// Byte span pointing into either the document's source bytes or [`TreeFacts::arena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FactSpan {
    /// Starting byte offset.
    pub offset: u64,
    /// Byte length.
    pub len: u32,
    /// `true` when backed by [`TreeFacts::arena`] rather than source bytes.
    pub in_arena: bool,
}

impl FactSpan {
    /// Empty source span at offset `0`.
    pub const EMPTY: Self = Self::source(0, 0);

    /// Creates a span referencing `src[offset..offset + len]`.
    #[inline]
    #[must_use]
    pub const fn source(offset: u64, len: u32) -> Self {
        Self {
            offset,
            len,
            in_arena: false,
        }
    }

    /// Creates a span referencing `arena[offset..offset + len]`.
    #[inline]
    #[must_use]
    pub const fn arena(offset: u32, len: u32) -> Self {
        Self {
            offset: offset as u64,
            len,
            in_arena: true,
        }
    }

    /// Resolves this span against `src` and `arena`.
    #[inline]
    #[must_use]
    pub fn resolve<'a>(self, src: &'a [u8], arena: &'a [u8]) -> Option<&'a [u8]> {
        let start = usize::try_from(self.offset).ok()?;
        let end = start.checked_add(self.len as usize)?;
        if self.in_arena {
            arena.get(start..end)
        } else {
            src.get(start..end)
        }
    }
}

/// Interned XML namespace prefix identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct PrefixId(pub u32);

impl PrefixId {
    /// Empty prefix (`""`) for default `xmlns="..."`.
    pub const DEFAULT: Self = Self(0);
    /// Built-in `xml` prefix permanently bound to [`NamespaceId::XML`].
    pub const XML: Self = Self(1);
    /// Sentinel indicating no prefix.
    pub const NONE: Self = Self(u32::MAX);
}

/// Interned XML namespace URI identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct NamespaceId(pub u32);

impl NamespaceId {
    /// Empty URI (`""`), representing no namespace or an undeclaration.
    pub const EMPTY: Self = Self(0);
    /// Built-in HTML / XHTML namespace (`"http://www.w3.org/1999/xhtml"`).
    pub const HTML: Self = Self(1);
    /// Built-in XML namespace (`"http://www.w3.org/XML/1998/namespace"`).
    pub const XML: Self = Self(2);

    /// Packs this namespace ID into the 8-bit [`crate::model::node_ns`] slot (`255` = overflow).
    #[inline]
    #[must_use]
    pub(crate) const fn compact_u8(self) -> u8 {
        if self.0 < 255 { self.0 as u8 } else { 255 }
    }
}

/// Canonical HTML / XHTML namespace URI.
pub(crate) const HTML_NAMESPACE_URI: &[u8] = b"http://www.w3.org/1999/xhtml";

/// Canonical URI bound to the reserved `xml` prefix.
pub(crate) const XML_NAMESPACE_URI: &[u8] = b"http://www.w3.org/XML/1998/namespace";

/// Single prefix-to-URI namespace declaration inside an [`NsScope`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NsBinding {
    /// Declared prefix (`PrefixId::DEFAULT` for `xmlns="..."`).
    pub prefix: PrefixId,
    /// Bound namespace URI (`NamespaceId::EMPTY` for `xmlns=""` undeclaration).
    pub uri: NamespaceId,
}

/// Preorder XML namespace scope covering tape nodes `[node, end)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NsScope {
    /// Preorder tape index of the declaring element.
    pub node: u32,
    /// Exclusive end tape index of the declaring element's subtree.
    pub end: u32,
    /// Parent scope index, or [`NsScope::NO_PARENT`].
    pub parent: u32,
    /// Start index into [`NamespaceTable::bindings`].
    pub bindings_lo: u32,
    /// Number of [`NsBinding`] entries declared on this scope.
    pub bindings_len: u16,
}

impl NsScope {
    /// Sentinel indicating no enclosing parent scope.
    pub const NO_PARENT: u32 = u32::MAX;
}

const INTERN_LINEAR_LIMIT: usize = 16;
const INTERN_EMPTY: u32 = u32::MAX;
const DEFAULT_INTERN_SEED: u64 = 0x9e37_79b9_7f4a_7c15;
const URI_SEED_SALT: u64 = 0x517c_c1b7_2722_0a95;

#[derive(Debug, Clone)]
struct InternPool {
    spans: Vec<(u32, u32)>,
    bytes: Vec<u8>,
    // Lazily allocated open-addressed hash table mapping hash -> `spans` index when `spans.len() > 16`.
    index: Vec<u32>,
    seed: u64,
}

impl Default for InternPool {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl PartialEq for InternPool {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.spans == other.spans && self.bytes == other.bytes
    }
}

impl Eq for InternPool {}

impl InternPool {
    const fn new() -> Self {
        Self::with_seed(DEFAULT_HASH_SEED)
    }

    const fn with_seed(seed: u64) -> Self {
        Self {
            spans: Vec::new(),
            bytes: Vec::new(),
            index: Vec::new(),
            seed: mix64(seed ^ DEFAULT_INTERN_SEED),
        }
    }

    #[inline]
    fn span_slice(&self, idx: usize) -> &[u8] {
        let (lo, len) = self.spans[idx];
        &self.bytes[lo as usize..lo as usize + len as usize]
    }

    fn rebuild_index(&mut self, min_entries: usize) {
        let cap = (min_entries.saturating_mul(2)).next_power_of_two().max(64);
        let mask = cap - 1;
        let mut table = alloc::vec![INTERN_EMPTY; cap];
        for i in 0..self.spans.len() {
            let mut pos = (hash_bytes(self.span_slice(i), self.seed) as usize) & mask;
            while table[pos] != INTERN_EMPTY {
                pos = (pos + 1) & mask;
            }
            table[pos] = i as u32;
        }
        self.index = table;
    }

    fn intern(&mut self, value: &[u8], base_id: u32) -> u32 {
        if let Some(id) = self.find(value, base_id) {
            return id;
        }
        let lo = u32::try_from(self.bytes.len()).expect("namespace intern pool exceeds 4 GiB");
        let len = u32::try_from(value.len()).expect("namespace intern entry exceeds 4 GiB");
        lo.checked_add(len).expect("namespace intern pool overflow");
        let idx = u32::try_from(self.spans.len()).expect("namespace intern count overflow");
        let id = base_id
            .checked_add(idx)
            .expect("namespace intern id overflow");
        self.bytes.extend_from_slice(value);
        self.spans.push((lo, len));
        if self.spans.len() > INTERN_LINEAR_LIMIT {
            if self.index.is_empty() || self.spans.len().saturating_mul(2) > self.index.len() {
                self.rebuild_index(self.spans.len());
            } else {
                let mask = self.index.len() - 1;
                let mut pos = (hash_bytes(value, self.seed) as usize) & mask;
                while self.index[pos] != INTERN_EMPTY {
                    pos = (pos + 1) & mask;
                }
                self.index[pos] = idx;
            }
        }
        id
    }

    fn get(&self, id: u32, base_id: u32) -> Option<&[u8]> {
        let &(lo, len) = self.spans.get(id.checked_sub(base_id)? as usize)?;
        self.bytes.get(lo as usize..lo as usize + len as usize)
    }

    fn find(&self, value: &[u8], base_id: u32) -> Option<u32> {
        if self.index.is_empty() {
            for (i, &(lo, len)) in self.spans.iter().enumerate() {
                if &self.bytes[lo as usize..lo as usize + len as usize] == value {
                    return Some(base_id + i as u32);
                }
            }
            return None;
        }
        let mask = self.index.len() - 1;
        let mut pos = (hash_bytes(value, self.seed) as usize) & mask;
        loop {
            let slot = self.index[pos];
            if slot == INTERN_EMPTY {
                return None;
            }
            if self.span_slice(slot as usize) == value {
                return Some(base_id + slot);
            }
            pos = (pos + 1) & mask;
        }
    }
}

const LARGE_SCOPE_THRESHOLD: usize = 16;

/// Interned XML namespace prefixes, URIs, and preorder lexical scopes (zero allocation when empty).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NamespaceTable {
    prefixes: InternPool,
    uris: InternPool,
    scopes: Vec<NsScope>,
    bindings: Vec<NsBinding>,
}

impl Default for NamespaceTable {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl NamespaceTable {
    /// Creates an empty namespace table with zero heap allocations and a deterministic hash seed.
    #[must_use]
    pub const fn new() -> Self {
        Self::with_seed(DEFAULT_HASH_SEED)
    }

    /// Creates an empty namespace table whose interning hash tables are keyed with `seed`.
    #[must_use]
    pub const fn with_seed(seed: u64) -> Self {
        Self {
            prefixes: InternPool::with_seed(seed),
            uris: InternPool::with_seed(seed ^ URI_SEED_SALT),
            scopes: Vec::new(),
            bindings: Vec::new(),
        }
    }

    #[cfg(all(test, feature = "std"))]
    pub(crate) const fn prefix_seed(&self) -> u64 {
        self.prefixes.seed
    }

    /// Returns `true` if no namespace scopes have been recorded.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.scopes.is_empty()
    }

    /// Interns a namespace prefix and returns its [`PrefixId`].
    pub(crate) fn intern_prefix(&mut self, prefix: &[u8]) -> PrefixId {
        match prefix {
            b"" => PrefixId::DEFAULT,
            b"xml" => PrefixId::XML,
            other => PrefixId(self.prefixes.intern(other, 2)),
        }
    }

    /// Looks up a previously interned prefix without mutating the table.
    #[must_use]
    pub(crate) fn find_prefix(&self, prefix: &[u8]) -> Option<PrefixId> {
        match prefix {
            b"" => Some(PrefixId::DEFAULT),
            b"xml" => Some(PrefixId::XML),
            other => self.prefixes.find(other, 2).map(PrefixId),
        }
    }

    /// Interns a namespace URI and returns its [`NamespaceId`].
    pub(crate) fn intern_uri(&mut self, uri: &[u8]) -> NamespaceId {
        match uri {
            b"" => NamespaceId::EMPTY,
            u if u == HTML_NAMESPACE_URI => NamespaceId::HTML,
            u if u == XML_NAMESPACE_URI => NamespaceId::XML,
            other => NamespaceId(self.uris.intern(other, 3)),
        }
    }

    /// Returns raw bytes for `id`, or `None` if invalid or [`PrefixId::NONE`].
    #[must_use]
    pub fn prefix_bytes(&self, id: PrefixId) -> Option<&[u8]> {
        match id {
            PrefixId::DEFAULT => Some(b""),
            PrefixId::XML => Some(b"xml"),
            PrefixId::NONE => None,
            PrefixId(raw) => self.prefixes.get(raw, 2),
        }
    }

    /// Returns raw URI bytes for `id`, or `None` if out of bounds.
    #[must_use]
    pub fn uri_bytes(&self, id: NamespaceId) -> Option<&[u8]> {
        match id {
            NamespaceId::EMPTY => Some(b""),
            NamespaceId::HTML => Some(HTML_NAMESPACE_URI),
            NamespaceId::XML => Some(XML_NAMESPACE_URI),
            NamespaceId(raw) => self.uris.get(raw, 3),
        }
    }

    /// Appends a preorder scope covering `[node, end)` and returns its scope index.
    pub(crate) fn push_scope(
        &mut self,
        node: u32,
        end: u32,
        parent: u32,
        bindings: &[NsBinding],
    ) -> u32 {
        let bindings_lo = self.bindings.len() as u32;
        let len = bindings.len().min(u16::MAX as usize);
        self.bindings.extend_from_slice(&bindings[..len]);
        if len > LARGE_SCOPE_THRESHOLD {
            let lo = bindings_lo as usize;
            self.bindings[lo..lo + len].sort_by_key(|b| b.prefix.0);
        }
        let id = self.scopes.len() as u32;
        self.scopes.push(NsScope {
            node,
            end,
            parent,
            bindings_lo,
            bindings_len: len as u16,
        });
        id
    }

    /// Recomputes [`NsScope::parent`] links for scopes sorted ascending by `node`.
    pub(crate) fn recompute_parents(&mut self) {
        for k in 0..self.scopes.len() {
            let cur_node = self.scopes[k].node;
            let mut parent = if k > 0 {
                (k - 1) as u32
            } else {
                NsScope::NO_PARENT
            };
            while parent != NsScope::NO_PARENT && self.scopes[parent as usize].end <= cur_node {
                parent = self.scopes[parent as usize].parent;
            }
            self.scopes[k].parent = parent;
        }
    }

    /// Recorded scopes in preorder.
    #[must_use]
    pub fn scopes(&self) -> &[NsScope] {
        &self.scopes
    }

    /// Recorded bindings across all scopes.
    #[must_use]
    pub fn bindings(&self) -> &[NsBinding] {
        &self.bindings
    }

    /// Bindings declared directly on `scope_id`.
    #[must_use]
    pub fn scope_bindings(&self, scope_id: u32) -> &[NsBinding] {
        let Some(sc) = self.scopes.get(scope_id as usize) else {
            return &[];
        };
        let lo = sc.bindings_lo as usize;
        self.bindings
            .get(lo..lo + sc.bindings_len as usize)
            .unwrap_or(&[])
    }

    /// Finds the innermost scope enclosing preorder tape index `node`.
    #[must_use]
    pub fn scope_at(&self, node: u32) -> Option<u32> {
        let mut cur = self
            .scopes
            .partition_point(|s| s.node <= node)
            .checked_sub(1)? as u32;
        while cur != NsScope::NO_PARENT {
            let sc = self.scopes.get(cur as usize)?;
            if node < sc.end {
                return Some(cur);
            }
            cur = sc.parent;
        }
        None
    }

    /// Resolves `prefix_id` starting at `scope_id` in O(depth).
    #[must_use]
    pub(crate) fn resolve_prefix(&self, scope_id: u32, prefix_id: PrefixId) -> Option<NamespaceId> {
        match prefix_id {
            PrefixId::XML => Some(NamespaceId::XML),
            PrefixId::DEFAULT => self.resolve_default(scope_id),
            PrefixId::NONE => None,
            other => self.resolve_walk(scope_id, other),
        }
    }

    /// Resolves the default namespace (`xmlns="..."`) starting at `scope_id` in O(depth).
    #[must_use]
    pub(crate) fn resolve_default(&self, scope_id: u32) -> Option<NamespaceId> {
        self.resolve_walk(scope_id, PrefixId::DEFAULT)
    }

    fn resolve_walk(&self, mut scope_id: u32, target: PrefixId) -> Option<NamespaceId> {
        while scope_id != NsScope::NO_PARENT {
            let sc = self.scopes.get(scope_id as usize)?;
            let slice = self.scope_bindings(scope_id);
            let found = if slice.len() > LARGE_SCOPE_THRESHOLD {
                let hi = slice.partition_point(|b| b.prefix.0 <= target.0);
                hi.checked_sub(1)
                    .map(|i| slice[i])
                    .filter(|b| b.prefix == target)
            } else {
                slice.iter().rev().find(|b| b.prefix == target).copied()
            };
            if let Some(b) = found {
                return (b.uri != NamespaceId::EMPTY).then_some(b.uri);
            }
            scope_id = sc.parent;
        }
        None
    }

    /// Splits an XML qualified name (`prefix:local`) into `(prefix, local)`.
    #[must_use]
    pub(crate) fn split_qname(name: &[u8]) -> (&[u8], &[u8]) {
        name.iter()
            .position(|&b| b == b':')
            .map_or((b"", name), |p| (&name[..p], &name[p + 1..]))
    }

    /// Parses an `xmlns` or `xmlns:<prefix>` attribute name into its declared prefix.
    #[must_use]
    pub(crate) fn xmlns_prefix(attr_name: &[u8]) -> Option<&[u8]> {
        if attr_name == b"xmlns" {
            Some(b"")
        } else {
            attr_name.strip_prefix(b"xmlns:").filter(|p| !p.is_empty())
        }
    }

    /// Resolves `prefix` in scope at element tape index `elem_idx`.
    ///
    /// Returns `Some(`[`NamespaceId::XML`]`)` for `b"xml"` unconditionally, handles nested prefix
    /// shadowing, and returns `None` when unbound or undeclared (`xmlns=""`).
    #[must_use]
    pub fn resolve_in_scope(&self, elem_idx: u32, prefix: &[u8]) -> Option<NamespaceId> {
        if prefix == b"xml" {
            return Some(NamespaceId::XML);
        }
        let scope_id = self.scope_at(elem_idx)?;
        let prefix_id = self.find_prefix(prefix)?;
        self.resolve_prefix(scope_id, prefix_id)
    }

    /// Returns all active in-scope `(PrefixId, NamespaceId)` bindings at `elem_idx`, applying
    /// inner-over-outer shadowing, omitting undeclared (`xmlns=""`) bindings, and including the
    /// built-in `(PrefixId::XML, NamespaceId::XML)` binding.
    #[must_use]
    pub fn in_scope_namespaces(&self, elem_idx: u32) -> Vec<(PrefixId, NamespaceId)> {
        let mut seen_small: Vec<PrefixId> = Vec::new();
        let mut seen_large: Option<BTreeSet<u32>> = None;
        let mut active: Vec<(PrefixId, NamespaceId)> = Vec::new();
        seen_small.push(PrefixId::XML);
        active.push((PrefixId::XML, NamespaceId::XML));

        if let Some(mut cur) = self.scope_at(elem_idx) {
            while cur != NsScope::NO_PARENT {
                let Some(sc) = self.scopes.get(cur as usize) else {
                    break;
                };
                for b in self.scope_bindings(cur).iter().rev() {
                    let inserted = if let Some(set) = seen_large.as_mut() {
                        set.insert(b.prefix.0)
                    } else if seen_small.contains(&b.prefix) {
                        false
                    } else {
                        seen_small.push(b.prefix);
                        if seen_small.len() > LARGE_SCOPE_THRESHOLD {
                            seen_large = Some(seen_small.iter().map(|p| p.0).collect());
                        }
                        true
                    };
                    if inserted && b.uri != NamespaceId::EMPTY {
                        active.push((b.prefix, b.uri));
                    }
                }
                cur = sc.parent;
            }
        }
        active
    }
}

/// Sparse read-only XML namespace scope table attached to [`crate::model::TreeTape`].
///
/// Maps preorder element indices to their enclosing namespace declarations and supports O(depth)
/// prefix resolution and in-scope namespace enumeration for XPath virtual namespace axes.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct NsScopeTable {
    table: NamespaceTable,
}

impl NsScopeTable {
    /// Wraps a finalized [`NamespaceTable`] as a read-only [`NsScopeTable`].
    #[inline]
    #[must_use]
    pub(crate) const fn from_table(table: NamespaceTable) -> Self {
        Self { table }
    }

    crate::model::ref_getters!(
        /// Returns `true` when zero namespace scopes are recorded.
        fn is_empty -> bool = |s| s.table.is_empty();
        /// Returns all recorded preorder namespace scopes.
        fn scopes -> &[NsScope] = |s| s.table.scopes();
    );

    /// Returns the innermost [`NsScope`] enclosing `elem_idx`, if any.
    #[inline]
    #[must_use]
    pub fn scope_at(&self, elem_idx: u32) -> Option<&NsScope> {
        self.table
            .scopes()
            .get(self.table.scope_at(elem_idx)? as usize)
    }

    /// Returns the bindings declared directly on `elem_idx` (empty if `elem_idx` declares none).
    #[inline]
    #[must_use]
    pub(crate) fn declared_bindings(&self, elem_idx: u32) -> &[NsBinding] {
        match self.table.scope_at(elem_idx) {
            Some(id)
                if self
                    .table
                    .scopes()
                    .get(id as usize)
                    .is_some_and(|s| s.node == elem_idx) =>
            {
                self.table.scope_bindings(id)
            }
            _ => &[],
        }
    }

    /// Resolves `prefix` in scope at `elem_idx`, returning `None` if unbound or undeclared.
    #[inline]
    #[must_use]
    pub fn resolve_in_scope(&self, elem_idx: u32, prefix: &[u8]) -> Option<NamespaceId> {
        self.table.resolve_in_scope(elem_idx, prefix)
    }

    /// Returns all active in-scope `(PrefixId, NamespaceId)` bindings at `elem_idx`.
    #[inline]
    #[must_use]
    pub fn in_scope_namespaces(&self, elem_idx: u32) -> Vec<(PrefixId, NamespaceId)> {
        self.table.in_scope_namespaces(elem_idx)
    }

    /// Returns raw prefix bytes for `id`, or `None` if invalid or [`PrefixId::NONE`].
    #[inline]
    #[must_use]
    pub fn prefix_bytes(&self, id: PrefixId) -> Option<&[u8]> {
        self.table.prefix_bytes(id)
    }

    /// Returns raw URI bytes for `id`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn uri_bytes(&self, id: NamespaceId) -> Option<&[u8]> {
        self.table.uri_bytes(id)
    }
}

/// Spelling style hint recorded for a scalar or container node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum FactStyle {
    /// Unquoted scalar or bare key.
    Plain = 0,
    /// Single-quoted string.
    Single = 1,
    /// Double-quoted string.
    Double = 2,
    /// Literal block scalar (`|`).
    Literal = 3,
    /// Folded block scalar (`>`).
    Folded = 4,
    /// Multiline double-quoted string (`"""`).
    MultilineDouble = 5,
    /// Multiline single-quoted string (`'''`).
    MultilineSingle = 6,
    /// Hexadecimal integer literal.
    Hex = 7,
    /// Octal integer literal.
    Octal = 8,
    /// Binary integer literal.
    Binary = 9,
    /// Indented block container.
    Block = 10,
    /// Bracketed/braced flow container.
    Flow = 11,
    /// Dotted table path.
    Dotted = 12,
    /// Implicitly constructed container.
    Implicit = 13,
    /// Native raw expression literal (e.g., HCL expression).
    RawExpr = 14,
    /// String or heredoc containing live interpolation/template directives.
    Template = 15,
    /// Native temporal literal spelling (e.g. TOML local time).
    Temporal = 16,
}

impl FactStyle {
    /// Canonical lowercase style name exposed by `.@style`.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::Single => "single",
            Self::Double => "double",
            Self::Literal => "literal",
            Self::Folded => "folded",
            Self::MultilineDouble => "multiline-double",
            Self::MultilineSingle => "multiline-single",
            Self::Hex => "hex",
            Self::Octal => "octal",
            Self::Binary => "binary",
            Self::Block => "block",
            Self::Flow => "flow",
            Self::Dotted => "dotted",
            Self::Implicit => "implicit",
            Self::RawExpr => "raw-expr",
            Self::Template => "template",
            Self::Temporal => "temporal",
        }
    }
}

/// Semantic fact payload associated with a tape node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum FactKind {
    /// XML DOCTYPE declaration span.
    XmlDoctype(FactSpan),
    /// XML CDATA payload span.
    XmlCdata(FactSpan),
    /// YAML tag span.
    YamlTag(FactSpan),
    /// YAML anchor name span.
    YamlAnchor(FactSpan),
    /// YAML alias name span.
    YamlAlias(FactSpan),
    /// Scalar or container style hint.
    Style(FactStyle),
    /// Attached comment span.
    Comment(FactSpan),
    /// CBOR semantic tag number (RFC 8949 Major 6).
    CborTag(u64),
    /// MessagePack extension type code and payload span.
    MsgPackExt {
        /// Signed MessagePack extension type (`-128..=127`).
        ext_type: i8,
        /// Extension payload bytes in source or [`TreeFacts::arena`].
        data: FactSpan,
    },
    /// Raw arbitrary-precision integer bytes (e.g. CBOR tag 2/3 or JSON BigInt).
    RawBigInt(FactSpan),
    /// Raw exact decimal bytes (e.g. CBOR tag 4).
    RawDecimal(FactSpan),
}

impl FactKind {
    /// Corresponding [`FactMask`] bit for this fact.
    #[must_use]
    pub(crate) const fn mask_bit(self) -> FactMask {
        match self {
            Self::XmlDoctype(_) => FactMask::XML_DOCTYPE,
            Self::XmlCdata(_) => FactMask::XML_CDATA,
            Self::YamlTag(_) => FactMask::YAML_TAG,
            Self::YamlAnchor(_) => FactMask::YAML_ANCHOR,
            Self::YamlAlias(_) => FactMask::YAML_ALIAS,
            Self::Style(FactStyle::RawExpr | FactStyle::Template) => FactMask::TEMPLATE_EXPR,
            Self::Style(_) => FactMask::STYLE,
            Self::Comment(_) => FactMask::COMMENT,
            Self::CborTag(_) => FactMask::CBOR_TAG,
            Self::MsgPackExt { .. } => FactMask::MSGPACK_EXT,
            Self::RawBigInt(_) | Self::RawDecimal(_) => FactMask::RAW_NUMERIC,
        }
    }
}

/// Single semantic fact attached to preorder tape node `node`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FactEntry {
    /// Preorder [`crate::model::NodeIdx`] this fact belongs to.
    pub node: u32,
    /// Fact payload.
    pub kind: FactKind,
}

#[derive(Debug, Clone, Eq)]
enum FactsNamespaces {
    Owned(NamespaceTable),
    Shared(Arc<NsScopeTable>), // always non-empty
}

impl FactsNamespaces {
    #[inline]
    const fn is_empty(&self) -> bool {
        matches!(self, Self::Owned(ns) if ns.is_empty())
    }
    #[inline]
    fn as_table(&self) -> &NamespaceTable {
        match self {
            Self::Owned(ns) => ns,
            Self::Shared(arc) => &arc.table,
        }
    }
    #[inline]
    fn as_table_mut(&mut self) -> &mut NamespaceTable {
        if let Self::Shared(arc) = self {
            *self = Self::Owned(arc.table.clone());
        }
        match self {
            Self::Owned(ns) => ns,
            Self::Shared(_) => unreachable!(),
        }
    }
}

impl PartialEq for FactsNamespaces {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_table() == other.as_table()
    }
}

/// Read-only semantic facts side-table paired optionally with [`crate::model::TreeTape`].
#[derive(Debug, Clone, Eq)]
pub struct TreeFacts {
    mask: FactMask,
    entries: Vec<FactEntry>,
    namespaces: FactsNamespaces,
    arena: Vec<u8>,
    sorted: bool,
}

impl Default for TreeFacts {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl PartialEq for TreeFacts {
    fn eq(&self, other: &Self) -> bool {
        if self.mask() != other.mask()
            || self.namespaces != other.namespaces
            || self.arena != other.arena
            || self.entries.len() != other.entries.len()
        {
            return false;
        }
        if self.sorted && other.sorted {
            return self.entries == other.entries;
        }
        let mut a = self.entries.clone();
        if !self.sorted {
            a.sort_by_key(|e| e.node);
        }
        let mut b = other.entries.clone();
        if !other.sorted {
            b.sort_by_key(|e| e.node);
        }
        a == b
    }
}

impl TreeFacts {
    /// Creates an empty [`TreeFacts`] table with zero heap allocations and a deterministic hash seed.
    #[must_use]
    pub const fn new() -> Self {
        Self::with_seed(DEFAULT_HASH_SEED)
    }

    /// Creates an empty [`TreeFacts`] table whose namespace interning tables are keyed with `seed`.
    #[must_use]
    pub const fn with_seed(seed: u64) -> Self {
        Self {
            mask: FactMask::NONE,
            entries: Vec::new(),
            namespaces: FactsNamespaces::Owned(NamespaceTable::with_seed(seed)),
            arena: Vec::new(),
            sorted: true,
        }
    }

    /// Bitmask of all fact kinds present.
    #[inline]
    #[must_use]
    pub const fn mask(&self) -> FactMask {
        if self.namespaces.is_empty() {
            self.mask
        } else {
            self.mask.union(FactMask::XML_NAMESPACE)
        }
    }

    crate::model::ref_getters!(
        /// Returns `true` when no entries or namespace scopes exist.
        fn is_empty -> bool = |s| s.entries.is_empty() && s.namespaces.is_empty();
        /// All recorded fact entries.
        fn entries -> &[FactEntry] = |s| &s.entries;
        /// Shared reference to the XML namespace table.
        fn namespaces -> &NamespaceTable = |s| s.namespaces.as_table();
        /// Owned byte arena for decoded attribute values and synthesized payloads.
        fn arena -> &[u8] = |s| &s.arena;
    );

    /// Returns facts present in `self` that `supported` cannot represent.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) const fn dropped_for(&self, supported: FactMask) -> FactMask {
        self.mask().difference(supported)
    }

    /// Mutable reference to the XML namespace table.
    ///
    /// [`FactMask::XML_NAMESPACE`] is reported automatically once at least one scope is pushed.
    #[inline]
    pub(crate) fn namespaces_mut(&mut self) -> &mut NamespaceTable {
        self.namespaces.as_table_mut()
    }

    /// Promotes the finalized namespace table into a shared `Arc<NsScopeTable>` without cloning,
    /// returning `None` when no namespace scopes exist.
    pub(crate) fn share_ns_scopes(&mut self) -> Option<Arc<NsScopeTable>> {
        if self.namespaces.is_empty() {
            return None;
        }
        match &mut self.namespaces {
            FactsNamespaces::Shared(arc) => Some(Arc::clone(arc)),
            slot @ FactsNamespaces::Owned(_) => {
                let FactsNamespaces::Owned(table) = core::mem::replace(
                    slot,
                    FactsNamespaces::Owned(NamespaceTable::with_seed(DEFAULT_INTERN_SEED)),
                ) else {
                    unreachable!()
                };
                let arc = Arc::new(NsScopeTable::from_table(table));
                *slot = FactsNamespaces::Shared(Arc::clone(&arc));
                Some(arc)
            }
        }
    }

    /// Appends a preorder XML namespace scope and sets [`FactMask::XML_NAMESPACE`].
    pub(crate) fn push_namespace_scope(
        &mut self,
        node: u32,
        end: u32,
        parent: u32,
        bindings: &[NsBinding],
    ) -> u32 {
        self.mask.insert(FactMask::XML_NAMESPACE);
        self.namespaces
            .as_table_mut()
            .push_scope(node, end, parent, bindings)
    }

    /// Appends bytes into [`Self::arena`], returning `None` on `u32::MAX` overflow.
    pub fn push_arena(&mut self, bytes: &[u8]) -> Option<FactSpan> {
        let (lo, len) = (
            u32::try_from(self.arena.len()).ok()?,
            u32::try_from(bytes.len()).ok()?,
        );
        lo.checked_add(len)?;
        self.arena.extend_from_slice(bytes);
        Some(FactSpan::arena(lo, len))
    }

    /// Appends a fact entry for `node` and updates [`Self::mask`].
    pub fn push(&mut self, node: u32, kind: FactKind) {
        if self.entries.last().is_some_and(|last| node < last.node) {
            self.sorted = false;
        }
        self.mask.insert(kind.mask_bit());
        self.entries.push(FactEntry { node, kind });
    }

    /// Stably sorts entries by [`FactEntry::node`] for O(log n) [`facts_for`](Self::facts_for).
    pub(crate) fn finalize(&mut self) {
        if !self.sorted {
            self.entries.sort_by_key(|e| e.node);
            self.sorted = true;
        }
        if !self.namespaces.is_empty() {
            self.mask.insert(FactMask::XML_NAMESPACE);
        }
    }

    /// O(log n) lookup returning all facts attached to `node_idx` in source order.
    #[must_use]
    pub fn facts_for(&self, node_idx: u32) -> &[FactEntry] {
        debug_assert!(self.sorted, "call TreeFacts::finalize() before facts_for()");
        let lo = self.entries.partition_point(|e| e.node < node_idx);
        let hi = lo
            + self.entries[lo..]
                .iter()
                .take_while(|e| e.node == node_idx)
                .count();
        &self.entries[lo..hi]
    }

    /// Resolves `span` against `src` or [`Self::arena`].
    #[must_use]
    pub fn resolve_span<'a>(&'a self, span: FactSpan, src: &'a [u8]) -> Option<&'a [u8]> {
        span.resolve(src, &self.arena)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fact_mask_operations_and_dropped_reporting() {
        let present = FactMask::XML_ATTR | FactMask::XML_NAMESPACE | FactMask::XML_PI;
        assert!(present.contains(FactMask::XML_ATTR));
        assert!(present.intersects(FactMask::XML_PI | FactMask::YAML_TAG));
        assert!(!present.contains(FactMask::YAML_ANCHOR));
        assert_eq!(present - FactMask::NONE, present);

        let yaml_supported = FactMask::YAML_TAG | FactMask::YAML_ANCHOR | FactMask::COMMENT;
        let mut facts = TreeFacts::new();
        facts.push(0, FactKind::YamlTag(FactSpan::source(0, 4)));
        facts.push(1, FactKind::XmlDoctype(FactSpan::source(5, 10)));
        assert_eq!(facts.dropped_for(yaml_supported), FactMask::XML_DOCTYPE);

        let mut hcl_facts = TreeFacts::new();
        hcl_facts.push(0, FactKind::Style(FactStyle::RawExpr));
        hcl_facts.push(1, FactKind::Style(FactStyle::Template));
        assert!(hcl_facts.mask().contains(FactMask::TEMPLATE_EXPR));
        assert!(!hcl_facts.mask().contains(FactMask::STYLE));
        assert_eq!(
            hcl_facts.dropped_for(FactMask::STYLE | FactMask::COMMENT),
            FactMask::TEMPLATE_EXPR
        );
    }

    #[test]
    fn namespace_nested_shadowing_and_undeclaration() {
        let mut ns = NamespaceTable::new();
        assert!(ns.is_empty());
        assert_eq!(ns.uri_bytes(NamespaceId::EMPTY), Some(b"".as_slice()));
        assert_eq!(ns.uri_bytes(NamespaceId::HTML), Some(HTML_NAMESPACE_URI));
        assert_eq!(ns.uri_bytes(NamespaceId::XML), Some(XML_NAMESPACE_URI));
        assert_eq!(ns.intern_uri(HTML_NAMESPACE_URI), NamespaceId::HTML);
        assert_eq!(NamespaceId::HTML.compact_u8(), 1);
        assert_eq!(NamespaceId::XML.compact_u8(), 2);

        let p_a = ns.intern_prefix(b"a");
        assert_eq!(p_a, ns.intern_prefix(b"a"));
        assert_eq!(ns.prefix_bytes(p_a), Some(b"a".as_slice()));

        let (u_root, u_a1, u_a2) = (
            ns.intern_uri(b"urn:root"),
            ns.intern_uri(b"urn:a1"),
            ns.intern_uri(b"urn:a2"),
        );
        let s0 = ns.push_scope(
            0,
            10,
            NsScope::NO_PARENT,
            &[
                NsBinding {
                    prefix: PrefixId::DEFAULT,
                    uri: u_root,
                },
                NsBinding {
                    prefix: p_a,
                    uri: u_a1,
                },
            ],
        );
        let s1 = ns.push_scope(
            2,
            8,
            NsScope::NO_PARENT,
            &[
                NsBinding {
                    prefix: PrefixId::DEFAULT,
                    uri: NamespaceId::EMPTY,
                },
                NsBinding {
                    prefix: p_a,
                    uri: u_a2,
                },
            ],
        );
        let s2 = ns.push_scope(8, 10, NsScope::NO_PARENT, &[]);
        ns.recompute_parents();

        assert_eq!(ns.scopes()[s0 as usize].parent, NsScope::NO_PARENT);
        assert_eq!(ns.scopes()[s1 as usize].parent, s0);
        assert_eq!(ns.scopes()[s2 as usize].parent, s0);
        assert_eq!(
            (
                ns.scope_at(1),
                ns.scope_at(5),
                ns.scope_at(9),
                ns.scope_at(10)
            ),
            (Some(s0), Some(s1), Some(s2), None)
        );
        assert_eq!(ns.resolve_default(s0), Some(u_root));
        assert_eq!(ns.resolve_prefix(s0, p_a), Some(u_a1));
        assert_eq!(ns.resolve_prefix(s0, PrefixId::XML), Some(NamespaceId::XML));
        assert_eq!(ns.resolve_default(s1), None);
        assert_eq!(ns.resolve_prefix(s1, p_a), Some(u_a2));
        assert_eq!(ns.resolve_default(s2), Some(u_root));
        assert_eq!(ns.resolve_prefix(s2, p_a), Some(u_a1));

        let scope_table = NsScopeTable::from_table(ns.clone());
        assert!(!scope_table.is_empty());
        assert_eq!(scope_table.resolve_in_scope(0, b""), Some(u_root));
        assert_eq!(scope_table.resolve_in_scope(0, b"a"), Some(u_a1));
        assert_eq!(
            scope_table.resolve_in_scope(0, b"xml"),
            Some(NamespaceId::XML)
        );
        // Inner scope undeclares default namespace (`xmlns=""`) and shadows `a`.
        assert_eq!(scope_table.resolve_in_scope(2, b""), None);
        assert_eq!(scope_table.resolve_in_scope(5, b"a"), Some(u_a2));
        // Sibling scope `s2` inherits outer root bindings again.
        assert_eq!(scope_table.resolve_in_scope(9, b""), Some(u_root));
        assert_eq!(scope_table.resolve_in_scope(9, b"a"), Some(u_a1));
        // Active in-scope enumeration at `s1` omits undeclared default and shadows `a`.
        let active_s1 = scope_table.in_scope_namespaces(5);
        assert!(active_s1.contains(&(PrefixId::XML, NamespaceId::XML)));
        assert!(active_s1.contains(&(p_a, u_a2)));
        assert!(!active_s1.iter().any(|&(p, _)| p == PrefixId::DEFAULT));
        assert!(!active_s1.contains(&(p_a, u_a1)));
        assert_eq!(scope_table.declared_bindings(2).len(), 2);
        assert!(scope_table.declared_bindings(5).is_empty());

        assert_eq!(
            NamespaceTable::split_qname(b"ns:tag"),
            (b"ns".as_slice(), b"tag".as_slice())
        );
        assert_eq!(
            NamespaceTable::split_qname(b"tag"),
            (b"".as_slice(), b"tag".as_slice())
        );
        assert_eq!(NamespaceTable::xmlns_prefix(b"xmlns"), Some(b"".as_slice()));
        assert_eq!(
            NamespaceTable::xmlns_prefix(b"xmlns:svg"),
            Some(b"svg".as_slice())
        );
        assert_eq!(NamespaceTable::xmlns_prefix(b"xmlns:"), None);
    }

    #[test]
    fn tree_facts_sorted_lookup_and_arena_spans() {
        let src = b"<!DOCTYPE html><a x='1'/>";
        let mut facts = TreeFacts::new();
        let decoded = facts.push_arena(b"decoded&val").expect("arena fit");
        facts.push(5, FactKind::YamlAnchor(FactSpan::source(0, 2)));
        facts.push(2, FactKind::XmlCdata(decoded));
        facts.push(2, FactKind::Style(FactStyle::Single));
        facts.push(0, FactKind::XmlDoctype(FactSpan::source(0, 15)));
        facts.finalize();

        assert_eq!(facts.facts_for(0).len(), 1);
        assert_eq!(facts.facts_for(1).len(), 0);
        let f2 = facts.facts_for(2);
        assert_eq!(f2.len(), 2);
        assert!(matches!(f2[0].kind, FactKind::XmlCdata(_)));
        assert_eq!(f2[1].kind, FactKind::Style(FactStyle::Single));
        assert_eq!(
            facts.resolve_span(decoded, src),
            Some(b"decoded&val".as_slice())
        );
        assert_eq!(
            facts.resolve_span(FactSpan::source(0, 15), src),
            Some(b"<!DOCTYPE html>".as_slice())
        );
    }

    #[test]
    fn tree_facts_default_partial_eq_and_namespace_mask() {
        let mut def = TreeFacts::default();
        assert_eq!(def, TreeFacts::new());
        def.push(0, FactKind::Style(FactStyle::Plain));
        def.push(3, FactKind::Style(FactStyle::Single));
        // Ascending pushes on `TreeFacts::default()` keep `sorted == true`.
        assert_eq!(def.facts_for(0).len(), 1);
        assert_eq!(def.facts_for(3).len(), 1);
        assert_eq!(def.facts_for(1).len(), 0);

        // Unsorted vs finalized TreeFacts compare equal logically.
        let mut reversed = TreeFacts::new();
        reversed.push(3, FactKind::Style(FactStyle::Single));
        reversed.push(0, FactKind::Style(FactStyle::Plain));
        assert_eq!(def, reversed);
        reversed.finalize();
        assert_eq!(def, reversed);

        // Touching `namespaces_mut()` without pushing a scope does not set XML_NAMESPACE.
        let _ = def.namespaces_mut().intern_prefix(b"svg");
        assert!(!def.mask().contains(FactMask::XML_NAMESPACE));
        def.namespaces_mut()
            .push_scope(0, 1, NsScope::NO_PARENT, &[]);
        assert!(def.mask().contains(FactMask::XML_NAMESPACE));
    }

    #[test]
    fn intern_pool_hash_index_above_threshold() {
        let mut ns = NamespaceTable::new();
        let mut ns_seeded = NamespaceTable::with_seed(0xdead_beef_cafe_babe);
        let mut ids = Vec::new();
        for i in 0..120u32 {
            let pfx = alloc::format!("p{i}");
            let uri = alloc::format!("urn:example:ns:{i}");
            let pid = ns.intern_prefix(pfx.as_bytes());
            let uid = ns.intern_uri(uri.as_bytes());
            assert_eq!(ns_seeded.intern_prefix(pfx.as_bytes()), pid);
            assert_eq!(ns_seeded.intern_uri(uri.as_bytes()), uid);
            ids.push((pfx, uri, pid, uid));
        }
        assert_eq!(ns, ns_seeded);
        // Re-interning every entry must hit the hash index and return the exact same IDs.
        for (pfx, uri, pid, uid) in &ids {
            assert_eq!(ns.intern_prefix(pfx.as_bytes()), *pid);
            assert_eq!(ns.intern_uri(uri.as_bytes()), *uid);
            assert_eq!(ns_seeded.intern_prefix(pfx.as_bytes()), *pid);
            assert_eq!(ns_seeded.intern_uri(uri.as_bytes()), *uid);
            assert_eq!(ns.prefix_bytes(*pid), Some(pfx.as_bytes()));
            assert_eq!(ns.uri_bytes(*uid), Some(uri.as_bytes()));
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn default_seeds_are_deterministic_and_with_seed_overrides() {
        let first_ns = NamespaceTable::new().prefix_seed();
        assert_eq!(NamespaceTable::new().prefix_seed(), first_ns);
        assert_ne!(
            NamespaceTable::with_seed(0xdead_beef_cafe_babe).prefix_seed(),
            first_ns
        );

        let first_f = TreeFacts::new().namespaces().prefix_seed();
        assert_eq!(TreeFacts::new().namespaces().prefix_seed(), first_f);
        assert_ne!(
            TreeFacts::with_seed(0xdead_beef_cafe_babe)
                .namespaces()
                .prefix_seed(),
            first_f
        );
    }

    #[test]
    fn fact_mask_display_is_human_readable() {
        assert_eq!(alloc::format!("{}", FactMask::NONE), "none");
        assert_eq!(alloc::format!("{}", FactMask::COMMENT), "comment");
        assert_eq!(
            alloc::format!(
                "{}",
                FactMask::XML_ATTR | FactMask::XML_NAMESPACE | FactMask::COMMENT
            ),
            "xml-attr, xml-namespace, comment"
        );
        let all = alloc::format!("{}", FactMask::ALL);
        for (_, name) in FACT_MASK_NAMES {
            assert!(all.contains(name), "missing {name} in {all}");
        }
    }
}
