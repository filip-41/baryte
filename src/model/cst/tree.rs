//! Dual-slab lossless Concrete Syntax Tree ([`CstTree`]), compact node/token/trivia records,
//! lazy seeded hash side-index for wide containers, and linear [`CstBuilder`].

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;
use core::mem::{align_of, size_of};
use core::ops::Range;

use crate::host::Rng;
use crate::model::columnar::hash::hash_bytes;
use crate::model::cst::source::{SourceBuf, SpanRef, SyntheticArena};
use crate::model::cst::{CstLimitError, FormatId, SyntaxKind, TokenKind};

/// Child count threshold above which a container builds a lazy seeded hash side-index.
#[allow(dead_code)]
pub(crate) const CONTAINER_INDEX_THRESHOLD: usize = 64;

/// Sentinel in [`CstToken::leading_len`] or [`CstToken::trailing_len`] pointing to
/// [`CstTree::trivia_overflow`].
pub(crate) const TRIVIA_OVERFLOW_SENTINEL: u8 = u8::MAX;

pub(crate) const DEFAULT_INDEX_SEED: u64 = 0x517c_c1b7_2722_0a95;

/// Bitflag constants stored in [`CstNode::flags`].
pub mod node_flags {
    /// Flow-style container (`{...}` / `[...]`).
    pub const FLOW: u16 = 1 << 0;
    /// Node itself was mutated (e.g. child slice spliced).
    pub(crate) const DIRTY: u16 = 1 << 1;
    /// At least one descendant node or token was mutated.
    pub const SUBTREE_DIRTY: u16 = 1 << 2;
    /// XML element carries `xml:space="preserve"`.
    pub const XML_SPACE_PRESERVE: u16 = 1 << 3;
    /// YAML mapping contains a `<<` merge key.
    pub const MERGED_MAP: u16 = 1 << 4;
    /// Node was allocated synthetically after initial parse.
    pub(crate) const SYNTHETIC: u16 = 1 << 5;
}

/// Bitflag constants stored in [`CstToken::flags`].
pub mod token_flags {
    /// Single-quoted literal (`'...'`).
    pub const SINGLE_QUOTED: u8 = 1 << 0;
    /// Double-quoted literal (`"..."`).
    pub const DOUBLE_QUOTED: u8 = 1 << 1;
    /// YAML block scalar (`|` or `>`).
    pub const BLOCK_SCALAR: u8 = 1 << 2;
    /// Token text or trivia was mutated since parse.
    pub(crate) const DIRTY: u8 = 1 << 3;
    /// Token was synthesized after initial parse.
    pub(crate) const SYNTHETIC: u8 = 1 << 4;
    /// At least one leading or trailing trivia piece on this token is a comment.
    pub(crate) const HAS_COMMENT: u8 = 1 << 5;
}

macro_rules! define_ids {
    ($($(#[$doc:meta])* $name:ident),* $(,)?) => {$(
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
        #[repr(transparent)]
        pub struct $name(pub u32);
        impl $name {
            /// Sentinel representing no entry.
            pub const NONE: Self = Self(u32::MAX);
            /// Returns `true` when equal to [`Self::NONE`].
            #[inline] #[must_use] pub const fn is_none(self) -> bool { self.0 == u32::MAX }
        }
    )*};
}
define_ids!(
    /// Index into [`CstTree::nodes`].
    NodeId,
    /// Index into [`CstTree::tokens`].
    TokenId,
);

macro_rules! const_getters {
    (pub(crate); $($(#[$doc:meta])* fn $name:ident(&$self:ident $(, $a:ident : $t:ty)*) -> $ret:ty = $body:expr;)*) => {$(
        $(#[$doc])* #[inline] #[must_use] pub(crate) const fn $name(&$self $(, $a: $t)*) -> $ret { $body }
    )*};
    ($($(#[$doc:meta])* fn $name:ident(&$self:ident $(, $a:ident : $t:ty)*) -> $ret:ty = $body:expr;)*) => {$(
        $(#[$doc])* #[inline] #[must_use] pub const fn $name(&$self $(, $a: $t)*) -> $ret { $body }
    )*};
    ($($(#[$doc:meta])* fn $name:ident($self:ident $(, $a:ident : $t:ty)*) -> $ret:ty = $body:expr;)*) => {$(
        $(#[$doc])* #[inline] #[must_use] pub const fn $name($self $(, $a: $t)*) -> $ret { $body }
    )*};
}

/// Tagged 4-byte child reference (`IS_TOKEN = 1 << 31` distinguishes tokens from branch nodes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct ChildId(pub u32);

const _: () = assert!(size_of::<ChildId>() == 4 && align_of::<ChildId>() == 4);

impl ChildId {
    /// High bit marking a [`TokenId`] reference.
    pub const IS_TOKEN: u32 = 1 << 31;
    const INDEX_MASK: u32 = Self::IS_TOKEN - 1;

    /// Wraps a [`NodeId`].
    #[inline]
    pub const fn node(id: NodeId) -> Result<Self, CstLimitError> {
        if id.0 >= Self::IS_TOKEN {
            Err(CstLimitError::NodeLimitExceeded)
        } else {
            Ok(Self(id.0))
        }
    }

    /// Wraps a [`TokenId`].
    #[inline]
    pub const fn token(id: TokenId) -> Result<Self, CstLimitError> {
        if id.0 >= Self::IS_TOKEN {
            Err(CstLimitError::TokenLimitExceeded)
        } else {
            Ok(Self(id.0 | Self::IS_TOKEN))
        }
    }

    const_getters!(
        /// Returns `true` if this child is a [`TokenId`].
        fn is_token(self) -> bool = (self.0 & Self::IS_TOKEN) != 0;
        /// Extracts [`NodeId`] if this child is a branch node.
        fn as_node(self) -> Option<NodeId> = if self.is_token() { None } else { Some(NodeId(self.0)) };
        /// Extracts [`TokenId`] if this child is a leaf token.
        fn as_token(self) -> Option<TokenId> = if self.is_token() { Some(TokenId(self.0 & Self::INDEX_MASK)) } else { None };
    );
}

/// 24-byte internal CST branch node stored in a contiguous slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C, align(4))]
pub struct CstNode {
    /// Parent [`NodeId`] (`u32::MAX` for root).
    pub parent: u32,
    /// Starting index in [`CstTree::children_slab`].
    pub child_start: u32,
    /// Number of direct children.
    pub child_len: u32,
    /// [`SyntaxKind`] discriminant.
    pub kind: u16,
    /// Bitflags (see [`node_flags`]).
    pub flags: u16,
    /// Format-defined 32-bit metadata slot (e.g. block indent info or scope id).
    pub meta: u32,
    /// Epoch-0 byte offset of the earliest byte covered by this subtree at parse time.
    pub origin_lo: u32,
}

const _: () = assert!(size_of::<CstNode>() == 24 && align_of::<CstNode>() == 4);

impl CstNode {
    const_getters!(
        /// Returns this node's [`SyntaxKind`].
        fn syntax_kind(&self) -> SyntaxKind = SyntaxKind(self.kind);
        /// Returns `true` if all bits in `flag` are set in [`Self::flags`].
        fn has_flag(&self, flag: u16) -> bool = (self.flags & flag) == flag;
    );
}

/// 16-byte CST leaf token stored in a contiguous slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C, align(8))]
pub struct CstToken {
    /// Backing source or synthetic byte span.
    pub span: SpanRef,
    /// Starting index in the trivia slab, or index in `CstTree::trivia_overflow` when
    /// `leading_len` or `trailing_len` equals `TRIVIA_OVERFLOW_SENTINEL`.
    pub trivia_start: u32,
    /// [`TokenKind`] discriminant.
    pub kind: u8,
    /// Bitflags (see [`token_flags`]).
    pub flags: u8,
    /// Leading trivia count (`255` = overflow sentinel).
    pub leading_len: u8,
    /// Trailing trivia count (`255` = overflow sentinel).
    pub trailing_len: u8,
}

const _: () = assert!(size_of::<CstToken>() == 16 && align_of::<CstToken>() == 8);

impl CstToken {
    const_getters!(
        /// Returns this token's [`TokenKind`].
        fn token_kind(&self) -> TokenKind = TokenKind(self.kind);
        /// Returns `true` if all bits in `flag` are set in [`Self::flags`].
        fn has_flag(&self, flag: u8) -> bool = (self.flags & flag) == flag;
        /// Returns `true` when any leading or trailing trivia piece on this token is a comment.
        fn has_comment(&self) -> bool = (self.flags & token_flags::HAS_COMMENT) != 0;
        /// Returns `true` when trivia counts are stored out of line in `CstTree::trivia_overflow`.
        fn has_trivia_overflow(&self) -> bool =
            self.leading_len == TRIVIA_OVERFLOW_SENTINEL || self.trailing_len == TRIVIA_OVERFLOW_SENTINEL;
    );
}

/// Out-of-line trivia descriptor for tokens with `>= 255` leading or trailing trivia pieces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub(crate) struct TriviaOverflow {
    /// Starting index in the trivia slab.
    pub trivia_start: u32,
    /// Leading trivia piece count.
    pub leading_len: u32,
    /// Trailing trivia piece count.
    pub trailing_len: u32,
}

/// 3-bit trivia classification packed inside [`TriviaPiece`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TriviaKind {
    /// ASCII spaces.
    Space = 0,
    /// Horizontal tabs.
    Tab = 1,
    /// Line break (`\n` or `\r\n`).
    Newline = 2,
    /// Single-line comment.
    LineComment = 3,
    /// Delimited block comment.
    BlockComment = 4,
    /// Significant block indentation.
    Indent = 5,
    /// Format directive trivia.
    Directive = 6,
    /// Miscellaneous trivia.
    Other = 7,
}

impl TriviaKind {
    /// Decodes a 3-bit discriminant (`0..=7`).
    #[inline]
    #[must_use]
    pub const fn from_u8(v: u8) -> Self {
        const ALL: [TriviaKind; 8] = [
            TriviaKind::Space,
            TriviaKind::Tab,
            TriviaKind::Newline,
            TriviaKind::LineComment,
            TriviaKind::BlockComment,
            TriviaKind::Indent,
            TriviaKind::Directive,
            TriviaKind::Other,
        ];
        ALL[(v & 0x7) as usize]
    }

    const_getters!(
        /// `true` for [`Self::LineComment`] and [`Self::BlockComment`].
        fn is_comment(self) -> bool = matches!(self, Self::LineComment | Self::BlockComment);
        /// `true` for horizontal whitespace (`Space`, `Tab`, `Indent`).
        fn is_horizontal_ws(self) -> bool = matches!(self, Self::Space | Self::Tab | Self::Indent);
    );
}

/// Bit-packed 8-byte trivia piece (`is_synth: 1 | kind: 3 | offset: 32 | len: 28`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(C, align(8))]
pub struct TriviaPiece(u64);

const _: () = assert!(size_of::<TriviaPiece>() == 8 && align_of::<TriviaPiece>() == 8);

impl TriviaPiece {
    /// Maximum byte length encoded in one [`TriviaPiece`] (`(1 << 28) - 1`).
    pub const MAX_LEN: usize = (1usize << 28) - 1;
    const SYNTH_BIT: u64 = 1u64 << 63;
    const KIND_SHIFT: u32 = 60;
    const OFFSET_SHIFT: u32 = 28;
    const LEN_MASK: u64 = (1u64 << 28) - 1;

    /// Constructs a single checked [`TriviaPiece`].
    #[inline]
    pub fn new(
        kind: TriviaKind,
        is_synth: bool,
        offset: usize,
        len: usize,
    ) -> Result<Self, CstLimitError> {
        if len > Self::MAX_LEN {
            return Err(CstLimitError::TriviaLimitExceeded);
        }
        let oob = if is_synth {
            CstLimitError::SyntheticArenaTooLarge
        } else {
            CstLimitError::SourceTooLarge
        };
        let off = u32::try_from(offset).map_err(|_| oob)?;
        off.checked_add(len as u32).ok_or(oob)?;
        let synth = if is_synth { Self::SYNTH_BIT } else { 0 };
        Ok(Self(
            synth
                | (((kind as u64) & 0x7) << Self::KIND_SHIFT)
                | ((off as u64) << Self::OFFSET_SHIFT)
                | (len as u64),
        ))
    }

    /// Appends one or more adjacent [`TriviaPiece`]s covering `offset..offset + len`, splitting
    /// any run `>= (1 << 28)` bytes automatically.
    pub fn push_split(
        out: &mut Vec<TriviaPiece>,
        kind: TriviaKind,
        is_synth: bool,
        mut offset: usize,
        mut len: usize,
    ) -> Result<(), CstLimitError> {
        loop {
            let chunk = len.min(Self::MAX_LEN);
            out.push(Self::new(kind, is_synth, offset, chunk)?);
            offset += chunk;
            len -= chunk;
            if len == 0 {
                return Ok(());
            }
        }
    }

    #[inline]
    pub(crate) const fn from_src_parts(kind: TriviaKind, offset: u32, len: u32) -> Self {
        Self(
            (((kind as u64) & 0x7) << Self::KIND_SHIFT)
                | ((offset as u64) << Self::OFFSET_SHIFT)
                | (len as u64),
        )
    }

    const_getters!(
        /// `true` if backed by `SyntheticArena`.
        fn is_synth(self) -> bool = (self.0 & Self::SYNTH_BIT) != 0;
        /// Trivia classification.
        fn kind(self) -> TriviaKind = TriviaKind::from_u8(((self.0 >> Self::KIND_SHIFT) & 0x7) as u8);
        /// Starting byte offset.
        fn offset(self) -> u32 = ((self.0 >> Self::OFFSET_SHIFT) & 0xFFFF_FFFF) as u32;
        /// Byte length (`<= MAX_LEN`).
        fn len(self) -> u32 = (self.0 & Self::LEN_MASK) as u32;
        /// `true` when `len() == 0`.
        fn is_empty(self) -> bool = self.len() == 0;
        /// Exclusive ending byte offset.
        fn end(self) -> usize = (self.offset() as usize) + (self.len() as usize);
        /// Byte range `offset..end`.
        fn range(self) -> Range<usize> = (self.offset() as usize)..self.end();
        /// `true` when this piece is a line or block comment.
        fn is_comment(self) -> bool = ((self.0 >> Self::KIND_SHIFT) & 0x7).wrapping_sub(3) <= 1;
        /// Converts this piece's backing span into a [`SpanRef`].
        fn as_span_ref(self) -> SpanRef = SpanRef::from_trivia_parts(self.is_synth(), self.offset(), self.len());
    );
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct IndexSlot {
    hash: u64,
    child_idx: u32,
}

/// Discriminates distinct key projections cached on the same container in [`CstTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum IndexKeyKind {
    /// Raw source/synthetic lexeme bytes of a member/entry key token.
    RawKey,
    /// Decoded/unquoted logical key bytes.
    DecodedKey,
    /// XML child element name bytes.
    ElementName,
}

/// Seeded open-addressed hash index for containers exceeding [`CONTAINER_INDEX_THRESHOLD`].
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ContainerHashIndex {
    seed: u64,
    slots: Vec<IndexSlot>,
    len: usize,
}

#[allow(dead_code)]
impl ContainerHashIndex {
    const EMPTY: IndexSlot = IndexSlot {
        hash: 0,
        child_idx: u32::MAX,
    };

    /// Builds an open-addressed hash index for `count` children using `seed`.
    #[inline]
    #[must_use]
    pub(crate) fn build<'a, F: FnMut(usize) -> Option<&'a [u8]>>(
        count: usize,
        seed: u64,
        key_at: F,
    ) -> Self {
        Self::build_by(count, seed, key_at)
    }

    /// Builds an open-addressed hash index for `count` children from arbitrary byte-slice keys.
    #[must_use]
    pub(crate) fn build_by<K: AsRef<[u8]>, F: FnMut(usize) -> Option<K>>(
        count: usize,
        seed: u64,
        mut key_at: F,
    ) -> Self {
        let cap = count.saturating_mul(2).next_power_of_two().max(16);
        let (mask, mut slots, mut len) = (cap - 1, vec![Self::EMPTY; cap], 0usize);
        for idx in 0..count {
            let Some(key) = key_at(idx) else { continue };
            let h = hash_bytes(key.as_ref(), seed);
            let mut pos = (h as usize) & mask;
            while slots[pos].child_idx != u32::MAX {
                pos = (pos + 1) & mask;
            }
            slots[pos] = IndexSlot {
                hash: h,
                child_idx: idx as u32,
            };
            len += 1;
        }
        Self { seed, slots, len }
    }

    const_getters!(
        pub(crate);
        /// Number of indexed keys.
        fn len(&self) -> usize = self.len;
        /// Returns `true` when empty.
        fn is_empty(&self) -> bool = self.len == 0;
    );

    /// Finds the first matching child index for `key`.
    #[inline]
    #[must_use]
    pub(crate) fn find<'a, F: FnMut(usize) -> Option<&'a [u8]>>(
        &self,
        key: &[u8],
        key_at: F,
    ) -> Option<usize> {
        self.find_by(key, key_at)
    }

    /// Finds the first matching child index for `key` using arbitrary byte-slice keys.
    #[must_use]
    pub(crate) fn find_by<K: AsRef<[u8]>, F: FnMut(usize) -> Option<K>>(
        &self,
        key: &[u8],
        mut key_at: F,
    ) -> Option<usize> {
        if self.slots.is_empty() {
            return None;
        }
        let (h, mask) = (hash_bytes(key, self.seed), self.slots.len() - 1);
        let mut pos = (h as usize) & mask;
        while self.slots[pos].child_idx != u32::MAX {
            let slot = self.slots[pos];
            if slot.hash == h && key_at(slot.child_idx as usize).is_some_and(|k| k.as_ref() == key)
            {
                return Some(slot.child_idx as usize);
            }
            pos = (pos + 1) & mask;
        }
        None
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
enum ContainerIndexEntry {
    SeenOnce,
    Built(ContainerHashIndex),
}

/// Dual-slab lossless Concrete Syntax Tree owning epoch-0 source, synthetic edits, slabs, and
/// lazy wide-container hash indices.
#[derive(Debug, Clone)]
pub struct CstTree {
    pub(crate) format: FormatId,
    pub(crate) source: SourceBuf,
    pub(crate) synth: SyntheticArena,
    pub(crate) nodes: Vec<CstNode>,
    pub(crate) tokens: Vec<CstToken>,
    pub(crate) children: Vec<ChildId>,
    pub(crate) trivia: Vec<TriviaPiece>,
    pub(crate) trivia_overflow: Vec<TriviaOverflow>,
    pub(crate) root: NodeId,
    index_seed: u64,
    container_indices: BTreeMap<(NodeId, IndexKeyKind), ContainerIndexEntry>,
    // Sparse overlays allocated lazily only on structurally mutated / dirtied parents.
    pub(crate) dirty_children: BTreeMap<NodeId, Vec<ChildId>>,
    pub(crate) dirty_origin_hi: BTreeMap<NodeId, u32>,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync + 'static>() {}
    assert_send_sync::<CstTree>();
};

#[inline]
fn checked_u32_range(
    base: usize,
    len: usize,
    err: CstLimitError,
) -> Result<(u32, u32), CstLimitError> {
    let s = u32::try_from(base).map_err(|_| err)?;
    let n = u32::try_from(len).map_err(|_| err)?;
    s.checked_add(n).ok_or(err)?;
    Ok((s, n))
}

macro_rules! pub_tree_fns {
    ($($(#[$m:meta])* fn $name:ident(&$s:ident $(, $a:ident : $t:ty)*) -> $r:ty = $b:expr;)*) => {$(
        $(#[$m])* #[inline] #[must_use] pub fn $name(&$s $(, $a: $t)*) -> $r { $b }
    )*};
}

macro_rules! tree_items { ($($i:item)*) => { $($i)* }; }

impl CstTree {
    crate::model::ref_getters!(
        /// Document format.
        fn format -> FormatId = |s| s.format;
        /// Immutable epoch-0 source buffer.
        fn source -> &SourceBuf = |s| &s.source;
        /// Contiguous branch-node slab.
        fn nodes -> &[CstNode] = |s| &s.nodes;
        /// Contiguous leaf-token slab.
        fn tokens -> &[CstToken] = |s| &s.tokens;
        /// Contiguous child-reference slab.
        fn children_slab -> &[ChildId] = |s| &s.children;
        /// Root branch [`NodeId`].
        fn root -> NodeId = |s| s.root;
    );

    crate::model::ref_getters!(
        pub(crate);
        /// Hash seed used for container side-indices and downstream projection hash tables.
        #[allow(dead_code)] // Used under fmt-json / fmt-yaml / ops-edit feature slices.
        fn index_seed -> u64 = |s| s.index_seed;
    );

    /// Cold trivia overflow table.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn trivia_overflow(&self) -> &[TriviaOverflow] {
        &self.trivia_overflow
    }

    /// Resolves a [`SpanRef`] against [`SourceBuf`] or `SyntheticArena`.
    #[inline]
    #[must_use]
    pub(crate) fn span_bytes(&self, span: SpanRef) -> &[u8] {
        (if span.is_synth() {
            self.synth.slice(span)
        } else {
            self.source.slice(span)
        })
        .unwrap_or(&[])
    }

    pub_tree_fns!(
        /// Returns branch node `id`.
        fn node(&self, id: NodeId) -> Option<&CstNode> = self.nodes.get(id.0 as usize);
        /// Returns leaf token `id`.
        fn token(&self, id: TokenId) -> Option<&CstToken> = self.tokens.get(id.0 as usize);
        /// Raw lexeme bytes for token `id`.
        fn token_bytes(&self, id: TokenId) -> &[u8] = self.token(id).map_or(&[], |t| self.span_bytes(t.span));
        /// Raw bytes for trivia `piece`.
        fn trivia_bytes(&self, piece: TriviaPiece) -> &[u8] = self.span_bytes(piece.as_span_ref());
        /// Leading trivia slice attached to token `id`.
        fn leading_trivia(&self, id: TokenId) -> &[TriviaPiece] = self.trivia_slice(id, false);
        /// Trailing trivia slice attached to token `id`.
        fn trailing_trivia(&self, id: TokenId) -> &[TriviaPiece] = self.trivia_slice(id, true);
        /// Iteratively finds the leftmost leaf token inside `id` together with its direct owning node.
        fn first_token_with_owner(&self, id: NodeId) -> Option<(NodeId, TokenId)> = self.edge_token_with_owner(id, false);
        /// Iteratively finds the rightmost leaf token inside `id` together with its direct owning node.
        fn last_token_with_owner(&self, id: NodeId) -> Option<(NodeId, TokenId)> = self.edge_token_with_owner(id, true);
        /// Iteratively finds the leftmost leaf token inside `id`.
        fn first_token(&self, id: NodeId) -> Option<TokenId> = self.first_token_with_owner(id).map(|(_, tid)| tid);
        /// Iteratively finds the rightmost leaf token inside `id`.
        fn last_token(&self, id: NodeId) -> Option<TokenId> = self.last_token_with_owner(id).map(|(_, tid)| tid);
        /// Returns `true` if `cid` (node or token) is live and reachable from [`Self::root`].
        fn is_child_reachable_from_root(&self, cid: ChildId) -> bool = cid.as_node().map_or_else(|| cid.as_token().is_some_and(|t| self.find_token_parent(t).is_some()), |n| self.is_node_reachable_from_root(n));
        /// Returns `true` if `container` has any built lazy hash side-index.
        fn has_container_index(&self, container: NodeId) -> bool = self.container_indices.range((container, IndexKeyKind::RawKey)..=(container, IndexKeyKind::ElementName)).any(|(_, e)| matches!(e, ContainerIndexEntry::Built(_)));
    );

    /// Seeds the lazy container hash side-index from a caller-provided [`Rng`].
    pub fn seed_from_rng(&mut self, rng: &mut impl Rng) {
        self.index_seed = rng.next_u64();
        self.container_indices.clear();
    }

    /// Direct children of branch node `id`.
    #[inline]
    #[must_use]
    pub fn children_of(&self, id: NodeId) -> &[ChildId] {
        let Some(n) = self.node(id) else { return &[] };
        if (n.flags & node_flags::DIRTY) != 0
            && let Some(overlay) = self.dirty_children.get(&id)
        {
            return overlay.as_slice();
        }
        let s = n.child_start as usize;
        self.children
            .get(s..s + n.child_len as usize)
            .unwrap_or(&[])
    }

    fn trivia_slice(&self, id: TokenId, trailing: bool) -> &[TriviaPiece] {
        let Some(tok) = self.token(id) else {
            return &[];
        };
        let (s, lead, trail) = if tok.has_trivia_overflow() {
            self.trivia_overflow
                .get(tok.trivia_start as usize)
                .map_or((0, 0, 0), |o| {
                    (
                        o.trivia_start as usize,
                        o.leading_len as usize,
                        o.trailing_len as usize,
                    )
                })
        } else {
            (
                tok.trivia_start as usize,
                tok.leading_len as usize,
                tok.trailing_len as usize,
            )
        };
        let r = if trailing {
            s + lead..s + lead + trail
        } else {
            s..s + lead
        };
        self.trivia.get(r).unwrap_or(&[])
    }

    #[inline]
    fn edge_token_with_owner(&self, id: NodeId, last: bool) -> Option<(NodeId, TokenId)> {
        let mut cur = id;
        while let Some(&child) = if last {
            self.children_of(cur).last()
        } else {
            self.children_of(cur).first()
        } {
            if let Some(tid) = child.as_token() {
                return Some((cur, tid));
            }
            if let Some(child_nid) = child.as_node() {
                cur = child_nid;
            } else {
                break;
            }
        }
        self.edge_token_with_owner_slow(id, last)
    }

    #[cold]
    fn edge_token_with_owner_slow(&self, id: NodeId, last: bool) -> Option<(NodeId, TokenId)> {
        let mut stack = vec![(id, 0usize)];
        while let Some((nid, offset)) = stack.last_mut() {
            let kids = self.children_of(*nid);
            if *offset >= kids.len() {
                stack.pop();
                continue;
            }
            let child = kids[if last {
                kids.len() - 1 - *offset
            } else {
                *offset
            }];
            *offset += 1;
            if let Some(tid) = child.as_token() {
                return Some((*nid, tid));
            }
            if let Some(child_nid) = child.as_node() {
                stack.push((child_nid, 0));
            }
        }
        None
    }

    /// Exact epoch-0 source range `[lo, hi)` of a clean, non-synthetic token (including trivia).
    #[must_use]
    pub(crate) fn clean_token_origin_range(&self, id: TokenId) -> Option<Range<usize>> {
        let tok = self.token(id)?;
        let (lead, trail) = (self.leading_trivia(id), self.trailing_trivia(id));
        if (tok.flags & (token_flags::DIRTY | token_flags::SYNTHETIC)) != 0
            || tok.span.is_synth()
            || lead.iter().chain(trail).any(|p| p.is_synth())
        {
            return None;
        }
        let lo = lead
            .first()
            .map_or(tok.span.offset() as usize, |p| p.offset() as usize);
        let hi = trail.last().map_or(tok.span.end(), |p| p.end());
        (lo <= hi && hi <= self.source.len()).then_some(lo..hi)
    }

    /// Exact epoch-0 source range `[lo, hi)` of a clean, non-synthetic subtree.
    #[must_use]
    pub(crate) fn clean_subtree_origin_range(&self, id: NodeId) -> Option<Range<usize>> {
        let n = self.node(id)?;
        if (n.flags & (node_flags::DIRTY | node_flags::SUBTREE_DIRTY | node_flags::SYNTHETIC)) != 0
        {
            return None;
        }
        let lo = self.clean_token_origin_range(self.first_token(id)?)?.start;
        let hi = self.clean_token_origin_range(self.last_token(id)?)?.end;
        (lo <= hi && hi <= self.source.len()).then_some(lo..hi)
    }

    /// Returns `true` if `nid` is live and reachable from [`Self::root`].
    #[must_use]
    pub fn is_node_reachable_from_root(&self, nid: NodeId) -> bool {
        if self.root.is_none() || self.node(nid).is_none() {
            return false;
        }
        let mut cur = nid;
        for _ in 0..=self.nodes.len() {
            if cur == self.root {
                return true;
            }
            let parent = self.parent_of(cur);
            let Ok(cid) = ChildId::node(cur) else {
                return false;
            };
            if parent.is_none() || !self.children_of(parent).contains(&cid) {
                return false;
            }
            cur = parent;
        }
        false
    }

    /// Finds the live branch node directly owning `tid` by iterative DFS from [`Self::root`].
    #[must_use]
    pub(crate) fn find_token_parent(&self, tid: TokenId) -> Option<NodeId> {
        let target = ChildId::token(tid).ok()?;
        if self.token(tid).is_none() || self.root.is_none() {
            return None;
        }
        let mut stack = vec![self.root];
        while let Some(nid) = stack.pop() {
            let kids = self.children_of(nid);
            if kids.contains(&target) {
                return Some(nid);
            }
            stack.extend(kids.iter().filter_map(|c| c.as_node()));
        }
        None
    }

    /// Returns `true` if `anc` is `desc` or an ancestor of `desc` along parent links.
    #[must_use]
    pub fn is_ancestor_of(&self, anc: NodeId, mut desc: NodeId) -> bool {
        while let Some(n) = self.node(desc) {
            if desc == anc {
                return true;
            }
            desc = NodeId(n.parent);
        }
        false
    }

    /// Looks up a child index inside `container` by key bytes with lazy hash side-indexing.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn find_child_indexed<F: for<'a> Fn(&'a CstTree, ChildId) -> Option<&'a [u8]>>(
        &mut self,
        container: NodeId,
        key_kind: IndexKeyKind,
        key: &[u8],
        key_of: F,
    ) -> Option<usize> {
        self.find_child_indexed_cow(container, key_kind, key, |t, c| {
            key_of(t, c).map(Cow::Borrowed)
        })
    }

    /// Like [`Self::find_child_indexed`], allowing `key_of` to return borrowed or owned bytes.
    #[allow(dead_code)]
    pub(crate) fn find_child_indexed_cow<
        F: for<'a> Fn(&'a CstTree, ChildId) -> Option<Cow<'a, [u8]>>,
    >(
        &mut self,
        container: NodeId,
        key_kind: IndexKeyKind,
        key: &[u8],
        key_of: F,
    ) -> Option<usize> {
        let child_len = self.children_of(container).len();
        let entry = (child_len > CONTAINER_INDEX_THRESHOLD)
            .then(|| self.container_indices.remove(&(container, key_kind)))
            .flatten();
        let Some(entry) = entry else {
            let found = self
                .children_of(container)
                .iter()
                .position(|&c| key_of(self, c).is_some_and(|k| k.as_ref() == key));
            if child_len > CONTAINER_INDEX_THRESHOLD {
                self.container_indices
                    .insert((container, key_kind), ContainerIndexEntry::SeenOnce);
            }
            return found;
        };
        let table = match entry {
            ContainerIndexEntry::SeenOnce => {
                ContainerHashIndex::build_by(child_len, self.index_seed, |i| {
                    key_of(self, self.children_of(container)[i])
                })
            }
            ContainerIndexEntry::Built(t) => t,
        };
        let found = table.find_by(key, |i| key_of(self, self.children_of(container)[i]));
        self.container_indices
            .insert((container, key_kind), ContainerIndexEntry::Built(table));
        found
    }

    pub(crate) fn invalidate_container_index(&mut self, container: NodeId) {
        for kind in [
            IndexKeyKind::RawKey,
            IndexKeyKind::DecodedKey,
            IndexKeyKind::ElementName,
        ] {
            self.container_indices.remove(&(container, kind));
        }
    }

    tree_items! {
        #[cold] fn push_trivia_overflow(&mut self, trivia_start: u32, leading_len: u32, trailing_len: u32) -> Result<(u32, u8, u8), CstLimitError> { let ov = u32::try_from(self.trivia_overflow.len()).map_err(|_| CstLimitError::TriviaLimitExceeded)?; self.trivia_overflow.push(TriviaOverflow { trivia_start, leading_len, trailing_len }); Ok((ov, TRIVIA_OVERFLOW_SENTINEL, TRIVIA_OVERFLOW_SENTINEL)) }
        #[inline(always)] fn pack_trivia_meta(&mut self, start: u32, ll: u32, tl: u32) -> Result<(u32, u8, u8), CstLimitError> { if ll >= u32::from(TRIVIA_OVERFLOW_SENTINEL) || tl >= u32::from(TRIVIA_OVERFLOW_SENTINEL) { self.push_trivia_overflow(start, ll, tl) } else { Ok((start, ll as u8, tl as u8)) } }
        #[inline] pub(crate) fn push_trivia_slice(&mut self, leading: &[TriviaPiece], trailing: &[TriviaPiece]) -> Result<(u32, u8, u8), CstLimitError> { let total = leading.len().checked_add(trailing.len()).ok_or(CstLimitError::TriviaLimitExceeded)?; let (start, _) = checked_u32_range(self.trivia.len(), total, CstLimitError::TriviaLimitExceeded)?; if total == 0 { return Ok((start, 0, 0)); } self.trivia.extend_from_slice(leading); self.trivia.extend_from_slice(trailing); self.pack_trivia_meta(start, leading.len() as u32, trailing.len() as u32) }
        #[inline] pub(crate) fn push_node_raw(&mut self, node: CstNode) -> Result<NodeId, CstLimitError> { if self.nodes.len() >= ChildId::IS_TOKEN as usize { return Err(CstLimitError::NodeLimitExceeded); } let id = NodeId(self.nodes.len() as u32); self.nodes.push(node); Ok(id) }
        #[inline(always)] fn push_marked_token_raw(&mut self, kind: TokenKind, mut flags: u8, span: SpanRef, (l0, l1, t1): (u32, u32, u32), check_cm: bool) -> Result<(TokenId, u32), CstLimitError> { if self.tokens.len() >= ChildId::IS_TOKEN as usize { return Err(CstLimitError::TokenLimitExceeded); } else if !(l0 <= l1 && l1 <= t1 && (t1 as usize) <= self.trivia.len()) { return Err(CstLimitError::TriviaLimitExceeded); } else if check_cm && l0 < t1 && self.trivia[l0 as usize..t1 as usize].iter().any(|p| p.is_comment()) { flags |= token_flags::HAS_COMMENT; } let (ll, tl) = (l1 - l0, t1 - l1); let (trivia_start, leading_len, trailing_len) = self.pack_trivia_meta(l0, ll, tl)?; let id = TokenId(self.tokens.len() as u32); self.tokens.push(CstToken { span, trivia_start, kind: kind.0, flags, leading_len, trailing_len }); Ok((id, if ll > 0 { self.trivia[l0 as usize].offset() } else { span.offset() })) }
    }

    /// Allocates a detached synthetic branch node.
    pub(crate) fn alloc_synth_node(
        &mut self,
        kind: SyntaxKind,
        flags: u16,
        meta: u32,
        children: &[ChildId],
    ) -> Result<NodeId, CstLimitError> {
        let (child_start, child_len) = checked_u32_range(
            self.children.len(),
            children.len(),
            CstLimitError::ChildLimitExceeded,
        )?;
        let id = self.push_node_raw(CstNode {
            parent: NodeId::NONE.0,
            child_start,
            child_len,
            kind: kind.0,
            flags: flags | node_flags::SYNTHETIC | node_flags::DIRTY,
            meta,
            origin_lo: 0,
        })?;
        self.children.extend_from_slice(children);
        for &c in children {
            if let Some(cid) = c.as_node()
                && let Some(n) = self.nodes.get_mut(cid.0 as usize)
            {
                n.parent = id.0;
            }
        }
        Ok(id)
    }

    /// Allocates a detached synthetic leaf token backed by the synthetic arena.
    pub(crate) fn alloc_synth_token(
        &mut self,
        kind: TokenKind,
        flags: u8,
        bytes: &[u8],
        leading: &[TriviaPiece],
        trailing: &[TriviaPiece],
    ) -> Result<TokenId, CstLimitError> {
        let span = self.synth.push(bytes)?;
        let total = leading
            .len()
            .checked_add(trailing.len())
            .ok_or(CstLimitError::TriviaLimitExceeded)?;
        checked_u32_range(self.trivia.len(), total, CstLimitError::TriviaLimitExceeded)?;
        let l0 = self.trivia.len() as u32;
        self.trivia.extend_from_slice(leading);
        let l1 = self.trivia.len() as u32;
        self.trivia.extend_from_slice(trailing);
        let t1 = self.trivia.len() as u32;
        Ok(self
            .push_marked_token_raw(
                kind,
                flags | token_flags::SYNTHETIC | token_flags::DIRTY,
                span,
                (l0, l1, t1),
                true,
            )?
            .0)
    }

    /// Interns synthetic trivia bytes into the synthetic arena and returns its [`TriviaPiece`].
    pub(crate) fn make_synth_trivia(
        &mut self,
        kind: TriviaKind,
        bytes: &[u8],
    ) -> Result<TriviaPiece, CstLimitError> {
        if bytes.len() > TriviaPiece::MAX_LEN {
            return Err(CstLimitError::TriviaLimitExceeded);
        }
        let span = self.synth.push(bytes)?;
        TriviaPiece::new(kind, true, span.offset() as usize, span.len() as usize)
    }

    /// Iteratively renders the entire tree to UTF-8 bytes, coalescing clean epoch-0 spans.
    #[must_use]
    pub fn render(&self) -> Vec<u8> {
        if self.root.is_none() {
            return Vec::new();
        }
        if self.is_clean() {
            return self.source.as_bytes().to_vec();
        }
        let mut out = Vec::with_capacity(self.source.len() + self.synth.len());
        self.render_subtree_into(self.root, &mut out);
        out
    }

    /// Iteratively renders `subtree` into `out`, coalescing consecutive clean epoch-0 slices.
    pub fn render_subtree_into(&self, subtree: NodeId, out: &mut Vec<u8>) {
        let Ok(root_child) = ChildId::node(subtree) else {
            return;
        };
        let mut stack = Vec::with_capacity(self.children_of(subtree).len().max(16));
        stack.push(root_child);
        let mut em = BulkSpanEmitter {
            tree: self,
            pending: None,
        };
        while let Some(cur) = stack.pop() {
            if let Some(nid) = cur.as_node() {
                if let Some(r) = self.clean_subtree_origin_range(nid) {
                    em.emit_src(out, r.start, r.end);
                } else {
                    stack.extend(self.children_of(nid).iter().rev().copied());
                }
            } else if let Some(tid) = cur.as_token() {
                if let Some(r) = self.clean_token_origin_range(tid) {
                    em.emit_src(out, r.start, r.end);
                } else if let Some(tok) = self.token(tid) {
                    for &p in self.leading_trivia(tid) {
                        em.emit_span(out, p.as_span_ref());
                    }
                    em.emit_span(out, tok.span);
                    for &p in self.trailing_trivia(tid) {
                        em.emit_span(out, p.as_span_ref());
                    }
                }
            }
        }
        em.flush(out);
    }
}

struct BulkSpanEmitter<'a> {
    tree: &'a CstTree,
    pending: Option<(usize, usize)>,
}

impl BulkSpanEmitter<'_> {
    fn flush(&mut self, out: &mut Vec<u8>) {
        if let Some((lo, hi)) = self.pending.take() {
            out.extend_from_slice(&self.tree.source.as_bytes()[lo..hi]);
        }
    }
    fn emit_src(&mut self, out: &mut Vec<u8>, lo: usize, hi: usize) {
        if lo == hi {
            return;
        }
        if let Some((p_lo, p_hi)) = self.pending
            && p_hi == lo
        {
            self.pending = Some((p_lo, hi));
        } else {
            self.flush(out);
            self.pending = Some((lo, hi));
        }
    }
    fn emit_span(&mut self, out: &mut Vec<u8>, span: SpanRef) {
        if span.is_synth() {
            self.flush(out);
            out.extend_from_slice(self.tree.span_bytes(span));
        } else {
            self.emit_src(out, span.offset() as usize, span.end());
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct OpenFrame {
    node_id: NodeId,
    pending_start: usize,
    origin_lo: Option<u32>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct CstSnapshot([usize; 7], Option<u32>, u32);

/// Linear, single-stack builder for constructing a lossless [`CstTree`].
#[derive(Debug)]
pub struct CstBuilder {
    tree: CstTree,
    open: Vec<OpenFrame>,
    pending_children: Vec<ChildId>,
    last_comment_end: u32,
}

impl CstBuilder {
    /// Starts building a [`CstTree`] for `format` over `source` with a deterministic
    /// container index hash seed.
    #[must_use]
    pub fn new(format: FormatId, source: SourceBuf) -> Self {
        Self::with_seed(format, source, DEFAULT_INDEX_SEED)
    }

    /// Starts building a [`CstTree`] for `format` over `source` with an explicit deterministic
    /// container index hash `seed`.
    #[must_use]
    pub fn with_seed(format: FormatId, source: SourceBuf, seed: u64) -> Self {
        let len = source.len();
        let (node_div, tok_div, child_div, triv_div) = match format {
            FormatId::Json | FormatId::Jsonc | FormatId::Json5 => (14, 7, 5, 5),
            FormatId::Yaml => (10, 6, 4, 5),
            FormatId::Xml => (10, 5, 4, 6),
            FormatId::Hcl => (16, 10, 6, 7),
            _ => (12, 6, 4, 5),
        };
        Self {
            tree: CstTree {
                format,
                source,
                synth: SyntheticArena::new(),
                nodes: Vec::with_capacity((len / node_div).max(16)),
                tokens: Vec::with_capacity((len / tok_div).max(16)),
                children: Vec::with_capacity((len / child_div).max(32)),
                trivia: Vec::with_capacity((len / triv_div).max(16)),
                trivia_overflow: Vec::new(),
                root: NodeId::NONE,
                index_seed: seed,
                container_indices: BTreeMap::new(),
                dirty_children: BTreeMap::new(),
                dirty_origin_hi: BTreeMap::new(),
            },
            open: Vec::with_capacity(32),
            pending_children: Vec::with_capacity(64),
            last_comment_end: 0,
        }
    }

    /// Returns the immutable UTF-8 source bytes owned by this builder.
    #[inline]
    #[must_use]
    pub fn source_bytes(&self) -> &[u8] {
        self.tree.source.as_bytes()
    }
    /// Returns the current end offset of the trivia slab for zero-allocation trivia streaming.
    #[inline]
    #[must_use]
    pub fn mark_trivia(&self) -> u32 {
        self.tree.trivia.len() as u32
    }
    /// Appends one [`TriviaPiece`] directly into the trivia slab.
    #[inline]
    pub fn push_trivia(&mut self, piece: TriviaPiece) -> Result<(), CstLimitError> {
        if self.tree.trivia.len() >= u32::MAX as usize {
            return Err(CstLimitError::TriviaLimitExceeded);
        }
        self.tree.trivia.push(piece);
        if piece.is_comment() {
            self.last_comment_end = self.tree.trivia.len() as u32;
        }
        Ok(())
    }

    tree_items! {
        #[inline] #[must_use] #[allow(dead_code)] pub(crate) fn index_seed(&self) -> u64 { self.tree.index_seed }
        #[inline] #[allow(dead_code)] pub(crate) fn snapshot(&self) -> CstSnapshot { let t = &self.tree; CstSnapshot([t.nodes.len(), t.tokens.len(), t.children.len(), t.trivia.len(), t.trivia_overflow.len(), self.open.len(), self.pending_children.len()], self.open.last().and_then(|f| f.origin_lo), self.last_comment_end) }
        #[inline] #[allow(dead_code)] pub(crate) fn rollback(&mut self, CstSnapshot(l, lo, lce): CstSnapshot) { let t = &mut self.tree; t.nodes.truncate(l[0]); t.tokens.truncate(l[1]); t.children.truncate(l[2]); t.trivia.truncate(l[3]); t.trivia_overflow.truncate(l[4]); self.open.truncate(l[5]); self.pending_children.truncate(l[6]); self.last_comment_end = lce; if let Some(top) = self.open.last_mut() { top.origin_lo = lo; } }
        #[inline(always)] #[allow(dead_code)] pub(crate) fn push_src_trivia(&mut self, kind: TriviaKind, offset: usize, len: usize) -> Result<(), CstLimitError> { if len <= TriviaPiece::MAX_LEN && self.tree.trivia.len() < u32::MAX as usize { self.tree.trivia.push(TriviaPiece::from_src_parts(kind, offset as u32, len as u32)); if kind.is_comment() { self.last_comment_end = self.tree.trivia.len() as u32; } return Ok(()); } self.push_src_trivia_cold(kind, offset, len) }
        #[cold] fn push_src_trivia_cold(&mut self, kind: TriviaKind, offset: usize, len: usize) -> Result<(), CstLimitError> { checked_u32_range(self.tree.trivia.len(), len.div_ceil(TriviaPiece::MAX_LEN).max(1), CstLimitError::TriviaLimitExceeded)?; TriviaPiece::push_split(&mut self.tree.trivia, kind, false, offset, len)?; if kind.is_comment() { self.last_comment_end = self.tree.trivia.len() as u32; } Ok(()) }
    }

    /// Updates [`CstNode::kind`] on an already-started node during construction.
    #[inline]
    pub fn set_node_kind(&mut self, id: NodeId, kind: SyntaxKind) {
        if let Some(n) = self.tree.nodes.get_mut(id.0 as usize) {
            n.kind = kind.0;
        }
    }

    /// Updates [`CstNode::flags`] on an already-started node during construction.
    #[inline]
    pub fn set_node_flags(&mut self, id: NodeId, flags: u16) {
        if let Some(n) = self.tree.nodes.get_mut(id.0 as usize) {
            n.flags = flags;
        }
    }

    /// Finalizes construction and returns the completed [`CstTree`].
    pub fn finish(self) -> Result<CstTree, CstLimitError> {
        self.open
            .is_empty()
            .then_some(self.tree)
            .ok_or(CstLimitError::UnbalancedTree)
    }

    /// Opens a branch node on the builder stack.
    #[inline]
    pub fn start_node(
        &mut self,
        kind: SyntaxKind,
        flags: u16,
        meta: u32,
    ) -> Result<NodeId, CstLimitError> {
        if self.open.is_empty() && !self.tree.root.is_none() {
            return Err(CstLimitError::UnbalancedTree);
        }
        let parent = self.open.last().map_or(NodeId::NONE.0, |f| f.node_id.0);
        let id = self.tree.push_node_raw(CstNode {
            parent,
            child_start: 0,
            child_len: 0,
            kind: kind.0,
            flags,
            meta,
            origin_lo: 0,
        })?;
        if self.open.is_empty() {
            self.tree.root = id;
        } else {
            self.pending_children.push(ChildId::node(id)?);
        }
        self.open.push(OpenFrame {
            node_id: id,
            pending_start: self.pending_children.len(),
            origin_lo: None,
        });
        Ok(id)
    }

    /// Appends a leaf token whose leading (`l0..l1`) and trailing (`l1..t1`) trivia were already
    /// streamed directly via [`Self::push_trivia`].
    #[inline]
    pub fn push_token_marked(
        &mut self,
        kind: TokenKind,
        flags: u8,
        span: SpanRef,
        l0: u32,
        l1: u32,
        t1: u32,
    ) -> Result<TokenId, CstLimitError> {
        if self.open.is_empty() {
            return Err(CstLimitError::UnbalancedTree);
        }
        let cm = self.last_comment_end > l0;
        let (id, lo) = self
            .tree
            .push_marked_token_raw(kind, flags, span, (l0, l1, t1), cm)?;
        self.pending_children.push(ChildId::token(id)?);
        if let Some(f) = self.open.last_mut()
            && f.origin_lo.is_none()
        {
            f.origin_lo = Some(lo);
        }
        Ok(id)
    }

    /// Appends a single-token branch node directly into the slabs without pushing/popping the stack.
    #[inline]
    pub fn push_leaf_node_marked(
        &mut self,
        nk: SyntaxKind,
        meta: u32,
        tk: TokenKind,
        tf: u8,
        span: SpanRef,
        trivia: (u32, u32, u32),
    ) -> Result<(NodeId, TokenId), CstLimitError> {
        let Some(parent) = self.open.last().map(|f| f.node_id.0) else {
            return Err(CstLimitError::UnbalancedTree);
        };
        let (child_start, _) = checked_u32_range(
            self.tree.children.len(),
            1,
            CstLimitError::ChildLimitExceeded,
        )?;
        let cm = self.last_comment_end > trivia.0;
        let (tid, origin_lo) = self.tree.push_marked_token_raw(tk, tf, span, trivia, cm)?;
        let nid = self.tree.push_node_raw(CstNode {
            parent,
            child_start,
            child_len: 1,
            kind: nk.0,
            flags: 0,
            meta,
            origin_lo,
        })?;
        self.tree.children.push(ChildId::token(tid)?);
        self.pending_children.push(ChildId::node(nid)?);
        if let Some(f) = self.open.last_mut()
            && f.origin_lo.is_none()
        {
            f.origin_lo = Some(origin_lo);
        }
        Ok((nid, tid))
    }

    /// Appends a leaf token to the currently open branch node.
    #[inline]
    pub fn push_token(
        &mut self,
        kind: TokenKind,
        flags: u8,
        span: SpanRef,
        leading: &[TriviaPiece],
        trailing: &[TriviaPiece],
    ) -> Result<TokenId, CstLimitError> {
        if self.open.is_empty() {
            return Err(CstLimitError::UnbalancedTree);
        }
        let total = leading
            .len()
            .checked_add(trailing.len())
            .ok_or(CstLimitError::TriviaLimitExceeded)?;
        checked_u32_range(
            self.tree.trivia.len(),
            total,
            CstLimitError::TriviaLimitExceeded,
        )?;
        let l0 = self.mark_trivia();
        self.tree.trivia.extend_from_slice(leading);
        let l1 = self.mark_trivia();
        self.tree.trivia.extend_from_slice(trailing);
        let t1 = self.mark_trivia();
        if leading.iter().chain(trailing).any(|p| p.is_comment()) {
            self.last_comment_end = t1;
        }
        self.push_token_marked(kind, flags, span, l0, l1, t1)
    }

    /// Closes the innermost open branch node, copying its children into the child slab.
    #[inline]
    pub fn finish_node(&mut self) -> Result<NodeId, CstLimitError> {
        let frame = self.open.pop().ok_or(CstLimitError::UnbalancedTree)?;
        let slice = &self.pending_children[frame.pending_start..];
        let (child_start, child_len) = checked_u32_range(
            self.tree.children.len(),
            slice.len(),
            CstLimitError::ChildLimitExceeded,
        )?;
        if slice.len() <= 8 {
            self.tree.children.reserve(slice.len());
            for &c in slice {
                self.tree.children.push(c);
            }
        } else {
            self.tree.children.extend_from_slice(slice);
        }
        self.pending_children.truncate(frame.pending_start);
        let node = &mut self.tree.nodes[frame.node_id.0 as usize];
        (node.child_start, node.child_len, node.origin_lo) =
            (child_start, child_len, frame.origin_lo.unwrap_or(0));
        if let (Some(parent), Some(lo)) = (self.open.last_mut(), frame.origin_lo)
            && parent.origin_lo.is_none()
        {
            parent.origin_lo = Some(lo);
        }
        Ok(frame.node_id)
    }
}

macro_rules! tree_crate_fns {
    ($($(#[$m:meta])* fn $name:ident(&$s:ident $(, $a:ident : $t:ty)*) -> $r:ty = $b:expr;)*) => {
        impl CstTree { $( $(#[$m])* #[inline] pub(crate) fn $name(&$s $(, $a: $t)*) -> $r { $b } )* }
    };
}
tree_crate_fns!(
    fn kind_of(&self, id: NodeId) -> Option<SyntaxKind> = self.node(id).map(CstNode::syntax_kind);
    #[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
    fn is_kind(&self, id: NodeId, kind: SyntaxKind) -> bool = self.kind_of(id) == Some(kind);
    #[cfg(any(feature = "fmt-yaml", feature = "fmt-xml"))]
    fn node_has_flag(&self, id: NodeId, flag: u16) -> bool = self.node(id).is_some_and(|n| n.has_flag(flag));
    fn parent_of(&self, id: NodeId) -> NodeId = self.node(id).map_or(NodeId::NONE, |n| NodeId(n.parent));
    #[cfg(any(feature = "fmt-json", feature = "fmt-yaml"))]
    fn token_kind_of(&self, id: TokenId) -> Option<TokenKind> = self.token(id).map(CstToken::token_kind);
    fn is_tok_kind(&self, id: TokenId, kind: TokenKind) -> bool = self.token(id).map(CstToken::token_kind) == Some(kind);
    #[cfg(any(feature = "fmt-yaml", feature = "fmt-xml"))]
    fn token_has_flag(&self, id: TokenId, flag: u8) -> bool = self.token(id).is_some_and(|t| t.has_flag(flag));
    fn last_child_token(&self, id: NodeId) -> Option<TokenId> = self.children_of(id).last()?.as_token();
    fn child_node(&self, id: NodeId, idx: usize) -> Option<NodeId> = self.children_of(id).get(idx)?.as_node();
    #[cfg(any(feature = "fmt-json", feature = "fmt-yaml"))]
    fn child_tok(&self, id: NodeId, idx: usize) -> Option<TokenId> = self.children_of(id).get(idx)?.as_token();
    fn has_any_container_indices(&self) -> bool = !self.container_indices.is_empty();
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::SplitMix64;

    #[test]
    fn trivia_piece_packing_and_auto_split() {
        let p = TriviaPiece::new(TriviaKind::LineComment, false, 42, 12).expect("piece");
        assert!(
            !p.is_synth()
                && p.kind() == TriviaKind::LineComment
                && p.offset() == 42
                && p.len() == 12
        );

        let max_p = TriviaPiece::new(TriviaKind::Indent, true, 100, TriviaPiece::MAX_LEN).unwrap();
        assert!(max_p.is_synth() && max_p.len() as usize == TriviaPiece::MAX_LEN);
        assert_eq!(
            TriviaPiece::new(TriviaKind::Space, false, 0, TriviaPiece::MAX_LEN + 1),
            Err(CstLimitError::TriviaLimitExceeded)
        );

        let huge_len = (1usize << 28) + 17;
        let mut pieces = Vec::new();
        TriviaPiece::push_split(&mut pieces, TriviaKind::Space, false, 10, huge_len).unwrap();
        assert_eq!(pieces.len(), 2);
        assert_eq!(
            (pieces[0].offset(), pieces[0].len() as usize),
            (10, TriviaPiece::MAX_LEN)
        );
        assert_eq!(
            (pieces[1].offset() as usize, pieces[1].len() as usize),
            (10 + TriviaPiece::MAX_LEN, 18)
        );
    }

    #[test]
    fn trivia_overflow_and_builder_round_trip() {
        let mut raw = b" ".repeat(260);
        raw.extend_from_slice(b"42");
        let src = SourceBuf::from_utf8(raw.clone()).unwrap();
        let mut b = CstBuilder::new(FormatId::Json, src);
        b.start_node(SyntaxKind::ROOT, 0, 0).unwrap();
        let leading: Vec<TriviaPiece> = (0..260)
            .map(|i| TriviaPiece::new(TriviaKind::Space, false, i, 1).unwrap())
            .collect();
        let tid = b
            .push_token(
                TokenKind::NUMBER,
                0,
                SpanRef::source(260, 2).unwrap(),
                &leading,
                &[],
            )
            .unwrap();
        b.finish_node().unwrap();
        let tree = b.finish().unwrap();

        assert!(tree.token(tid).unwrap().has_trivia_overflow());
        assert_eq!(tree.leading_trivia(tid).len(), 260);
        assert_eq!(tree.trivia_overflow().len(), 1);
        assert_eq!(tree.render(), raw);
    }

    #[test]
    fn wide_container_lazy_hash_side_index() {
        let mut raw = vec![b'{'];
        let mut key_spans = Vec::new();
        for i in 0..80usize {
            if i > 0 {
                raw.push(b',');
            }
            let start = raw.len();
            let k = alloc::format!("\"k{i}\"");
            raw.extend_from_slice(k.as_bytes());
            key_spans.push((start, k.len()));
            raw.extend_from_slice(b":1");
        }
        raw.push(b'}');

        let src = SourceBuf::from_utf8(raw.clone()).unwrap();
        let mut b = CstBuilder::new(FormatId::Json, src);
        let root = b
            .start_node(SyntaxKind::OBJECT, node_flags::FLOW, 0)
            .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(0, 1).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        for (i, &(k_off, k_len)) in key_spans.iter().enumerate() {
            b.start_node(SyntaxKind::MEMBER, node_flags::FLOW, 0)
                .unwrap();
            b.push_token(
                TokenKind::STRING,
                0,
                SpanRef::source(k_off, k_len).unwrap(),
                &[],
                &[],
            )
            .unwrap();
            b.push_token(
                TokenKind::PUNCT,
                0,
                SpanRef::source(k_off + k_len, 1).unwrap(),
                &[],
                &[],
            )
            .unwrap();
            b.push_token(
                TokenKind::NUMBER,
                0,
                SpanRef::source(k_off + k_len + 1, 1).unwrap(),
                &[],
                &[],
            )
            .unwrap();
            if i + 1 < key_spans.len() {
                b.push_token(
                    TokenKind::PUNCT,
                    0,
                    SpanRef::source(k_off + k_len + 2, 1).unwrap(),
                    &[],
                    &[],
                )
                .unwrap();
            }
            b.finish_node().unwrap();
        }
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(raw.len() - 1, 1).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.finish_node().unwrap();
        let mut tree = b.finish().unwrap();
        assert_eq!(tree.render(), raw);

        let mut rng = SplitMix64::new(0x1234_5678);
        tree.seed_from_rng(&mut rng);
        assert!(!tree.has_container_index(root));

        fn extractor(t: &CstTree, c: ChildId) -> Option<&[u8]> {
            let nid = c.as_node()?;
            (t.node(nid)?.syntax_kind() == SyntaxKind::MEMBER).then_some(())?;
            Some(t.token_bytes(t.first_token(nid)?))
        }

        fn stripped_extractor(t: &CstTree, c: ChildId) -> Option<&[u8]> {
            let raw = extractor(t, c)?;
            raw.strip_prefix(b"\"")?.strip_suffix(b"\"")
        }

        assert_eq!(
            tree.find_child_indexed(root, IndexKeyKind::RawKey, b"\"k0\"", extractor),
            Some(1)
        );
        // 1st lookup is a zero-alloc linear scan; index builds lazily on the 2nd lookup.
        assert!(!tree.has_container_index(root));
        assert_eq!(
            tree.find_child_indexed(root, IndexKeyKind::RawKey, b"\"k79\"", extractor),
            Some(80)
        );
        assert!(tree.has_container_index(root));
        assert_eq!(
            tree.find_child_indexed(root, IndexKeyKind::RawKey, b"\"missing\"", extractor),
            None
        );

        // Distinct `IndexKeyKind` projections on the same container do not collide.
        assert_eq!(
            tree.find_child_indexed(root, IndexKeyKind::DecodedKey, b"k79", stripped_extractor),
            Some(80)
        );
        assert_eq!(
            tree.find_child_indexed(root, IndexKeyKind::RawKey, b"\"k79\"", extractor),
            Some(80)
        );

        // Renaming a key token inside a child MEMBER invalidates the ancestor hash index,
        // even when the container is already `SUBTREE_DIRTY`.
        let member_10 = tree.children_of(root)[11].as_node().unwrap();
        let key_10 = tree.first_token(member_10).unwrap();
        {
            let mut ed = crate::model::cst::BatchEditor::new(&mut tree);
            ed.replace_token_bytes_in(member_10, key_10, b"\"renamed_k10\"".to_vec());
            ed.commit().unwrap();
        }
        assert!(!tree.has_container_index(root));
        assert_eq!(
            tree.find_child_indexed(root, IndexKeyKind::RawKey, b"\"k10\"", extractor),
            None
        );
        assert_eq!(
            tree.find_child_indexed(root, IndexKeyKind::RawKey, b"\"renamed_k10\"", extractor),
            Some(11)
        );

        // Second rename while `root` already has `SUBTREE_DIRTY` set must also invalidate!
        {
            let mut ed = crate::model::cst::BatchEditor::new(&mut tree);
            ed.replace_token_bytes_in(member_10, key_10, b"\"renamed_again\"".to_vec());
            ed.commit().unwrap();
        }
        assert!(!tree.has_container_index(root));
        assert_eq!(
            tree.find_child_indexed(root, IndexKeyKind::RawKey, b"\"renamed_k10\"", extractor),
            None
        );
        assert_eq!(
            tree.find_child_indexed(root, IndexKeyKind::RawKey, b"\"renamed_again\"", extractor),
            Some(11)
        );
    }

    #[test]
    fn builder_rejects_second_root() {
        let src = SourceBuf::from_utf8(b"{}".to_vec()).unwrap();
        let mut b = CstBuilder::new(FormatId::Json, src);
        b.start_node(SyntaxKind::ROOT, 0, 0).unwrap();
        b.finish_node().unwrap();
        assert_eq!(
            b.start_node(SyntaxKind::ROOT, 0, 0),
            Err(CstLimitError::UnbalancedTree)
        );
    }

    #[test]
    fn builder_default_seed_is_deterministic_and_with_seed_overrides() {
        let make_seed = || {
            let src = SourceBuf::from_utf8(b"{}".to_vec()).unwrap();
            let mut b = CstBuilder::new(FormatId::Json, src);
            b.start_node(SyntaxKind::ROOT, 0, 0).unwrap();
            b.finish_node().unwrap();
            b.finish().unwrap().index_seed()
        };
        assert_eq!(make_seed(), DEFAULT_INDEX_SEED);
        assert_eq!(make_seed(), DEFAULT_INDEX_SEED);

        let src = SourceBuf::from_utf8(b"{}".to_vec()).unwrap();
        let mut det = CstBuilder::with_seed(FormatId::Json, src, 0x1234_5678_9abc_def0);
        det.start_node(SyntaxKind::ROOT, 0, 0).unwrap();
        det.finish_node().unwrap();
        assert_eq!(det.finish().unwrap().index_seed(), 0x1234_5678_9abc_def0);
    }

    #[test]
    fn builder_trivia_streaming_leaf_and_rollback() {
        let raw = b"# c\n42\n".to_vec();
        let mut b = CstBuilder::new(FormatId::Hcl, SourceBuf::from_utf8(raw.clone()).unwrap());
        b.start_node(SyntaxKind::ROOT, 0, 0).unwrap();
        let l0 = b.mark_trivia();
        b.push_trivia(TriviaPiece::new(TriviaKind::LineComment, false, 0, 3).unwrap())
            .unwrap();
        b.push_trivia(TriviaPiece::new(TriviaKind::Newline, false, 3, 1).unwrap())
            .unwrap();
        let l1 = b.mark_trivia();
        let snap = b.snapshot();
        b.push_token_marked(
            TokenKind::NUMBER,
            0,
            SpanRef::source(4, 2).unwrap(),
            l0,
            l1,
            l1,
        )
        .unwrap();
        b.rollback(snap);
        b.push_trivia(TriviaPiece::new(TriviaKind::Newline, false, 6, 1).unwrap())
            .unwrap();
        let t1 = b.mark_trivia();
        let (nid, tid) = b
            .push_leaf_node_marked(
                SyntaxKind::SCALAR,
                7,
                TokenKind::NUMBER,
                0,
                SpanRef::source(4, 2).unwrap(),
                (l0, l1, t1),
            )
            .unwrap();
        b.finish_node().unwrap();
        let tree = b.finish().unwrap();
        assert!(tree.token(tid).unwrap().has_comment());
        assert_eq!(tree.node(nid).unwrap().meta, 7);
        assert_eq!(tree.render(), raw);
    }
}
