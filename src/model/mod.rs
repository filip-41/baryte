//! Core data model: preorder tape nodes, streaming sinks, parse errors, JSON string decoding,
//! and Arrow-compatible columnar vectors.

pub mod columnar;
#[cfg(feature = "cst")]
pub mod cst;
pub mod facts;
pub mod value;

pub use value::{ValueArena, ValueHandle, ValueTag};

macro_rules! ref_getters {
    ($($(#[$doc:meta])* fn $name:ident -> $ret:ty = |$s:ident| $body:expr;)*) => {$(
        $(#[$doc])* #[inline] #[must_use] pub fn $name(&self) -> $ret { let $s = self; $body }
    )*};
}
pub(crate) use ref_getters;
#[cfg_attr(not(feature = "fmt-json"), allow(dead_code))]
pub(crate) mod parallel;
#[cfg_attr(
    not(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml")),
    allow(dead_code)
)]
mod tape_sink;
mod unescape;

use alloc::vec::Vec;
use core::fmt;
use core::mem::{align_of, offset_of, size_of};

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
pub(crate) use tape_sink::TapeSink;
#[cfg(feature = "fmt-json")]
pub(crate) use unescape::decode_hex4_bytes;
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml"))]
pub(crate) use unescape::hex_nibble;
pub use unescape::{unescape_json_string, unescape_json_string_append};

/// Zero-based index of a [`Node`] inside a [`TreeTape`].
pub type NodeIdx = u32;

/// Container nesting depth handled on the stack before spilling to a heap vector.
pub(crate) const INLINE_DEPTH: usize = 1024;

/// Default maximum container nesting depth accepted by parsers.
pub const DEFAULT_MAX_DEPTH: usize = 10_000;

/// Maximum byte length of a single scalar value (`i32::MAX`).
pub const MAX_SCALAR_LEN: usize = i32::MAX as usize;

/// Control action returned by [`DemandSink`] callbacks to steer parser traversal.
///
/// # Traversal rules
/// - [`Continue`](Self::Continue): proceed normally.
/// - [`SkipSubtree`](Self::SkipSubtree):
///   - from [`DemandSink::on_scalar`] with [`NodeRole::Key`]: strictly validate and skip the
///     associated value without emitting inner callbacks.
///   - from [`DemandSink::on_open`]: strictly validate and skip the opened container body without
///     calling [`DemandSink::on_close`].
///   - from [`DemandSink::on_scalar`] with [`NodeRole::Value`] or [`DemandSink::on_close`]:
///     treated as [`Continue`](Self::Continue).
/// - [`SkipRestOfContainer`](Self::SkipRestOfContainer):
///   - from `on_scalar` or `on_close` inside a container (`depth >= 1`): strictly validate and
///     skip remaining elements/members up to the enclosing container's closing token with no inner
///     callbacks, then invoke `on_close` once for that enclosing container.
///   - from `on_open`: equivalent to [`SkipSubtree`](Self::SkipSubtree).
///   - at root (`depth == 0`): equivalent to [`Continue`](Self::Continue).
/// - [`Stop`](Self::Stop): clean early termination. After a completed value, validates the
///   immediately following delimiter; after `on_open` or a key, stops at that boundary. Always
///   calls [`DemandSink::finish_regs`] and returns `Ok(consumed_offset)`.
/// - [`Abort`](Self::Abort): immediate error/cancellation stop. Skips further input validation,
///   calls [`DemandSink::finish_regs`], and returns `Err(ParseError::new(offset, ParseErrorKind::SinkAborted))`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SinkAction {
    /// Continue parsing normally.
    Continue = 0,
    /// Strictly validate and skip the current value or container.
    SkipSubtree = 1,
    /// Strictly validate and skip the remainder of the enclosing container.
    SkipRestOfContainer = 2,
    /// Stop cleanly and return `Ok(consumed_offset)`.
    Stop = 3,
    /// Abort immediately and return [`ParseErrorKind::SinkAborted`].
    Abort = 4,
}

/// Discriminant identifying the kind of a [`Node`] or streaming scalar/container event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum NodeKind {
    /// `null` literal.
    Null = 0,
    /// `false` boolean literal.
    False = 1,
    /// `true` boolean literal.
    True = 2,
    /// Canonical ASCII decimal number span backed by source bytes (or [`TreeTape::arena`] if
    /// [`node_flags::IN_ARENA`] is set).
    Number = 3,
    /// Raw binary byte span.
    Bytes = 4,
    /// UTF-8 string span; contains RFC 8259 escape sequences when [`node_flags::NEEDS_DECODE`] is set.
    String = 5,
    /// Ordered sequence container (`[...]`).
    Array = 6,
    /// Key-value map container (`{...}`).
    Object = 7,
    /// Inline 64-bit signed integer stored directly in [`Node::lo`] (`Node::n() == 0`).
    Int = 8,
    /// Inline 64-bit unsigned integer stored directly in [`Node::lo`] (`Node::n() == 0`).
    Uint = 9,
    /// Inline IEEE-754 `f64::to_bits()` stored directly in [`Node::lo`] (`Node::n() == 0`).
    Float = 10,
    /// Inline days since Unix epoch (`i32` sign-extended in [`Node::lo`], `Node::n() == 0`).
    Date32 = 11,
    /// Inline UTC ticks (`i64` in [`Node::lo`]; [`Node::n`] packs `tz_id | (unit << 16)`).
    Timestamp64 = 12,
    /// Inline 64-bit scaled decimal (`i64` in [`Node::lo`]; [`Node::n`] packs `prec | ((scale as u8) << 8)`).
    Decimal64 = 13,
    /// Ordered markup element container (`<tag ...>...</tag>`).
    ///
    /// First child is a [`NodeRole::Key`] [`NodeKind::String`] holding the raw tag QName,
    /// followed by zero or more `(String(Key), Attr(Value))` attribute pairs and interleaved
    /// child [`Element`](Self::Element), [`Text`](Self::Text), [`Comment`](Self::Comment), and
    /// `(String(Key), Pi(Value))` nodes in exact document order.
    Element = 14,
    /// Markup attribute value span (preceded by a [`NodeRole::Key`] name string).
    Attr = 15,
    /// Markup character data text span (including decoded entities and CDATA).
    Text = 16,
    /// Markup comment span (`<!-- ... -->`).
    Comment = 17,
    /// Markup processing instruction payload span (preceded by a [`NodeRole::Key`] target string).
    Pi = 18,
}

impl NodeKind {
    /// Returns `true` for [`Array`](Self::Array), [`Object`](Self::Object), and
    /// [`Element`](Self::Element).
    #[inline]
    #[must_use]
    pub const fn is_container(self) -> bool {
        matches!(self, Self::Array | Self::Object | Self::Element)
    }

    /// Returns `true` for ordered markup node kinds ([`Element`](Self::Element),
    /// [`Attr`](Self::Attr), [`Text`](Self::Text), [`Comment`](Self::Comment),
    /// [`Pi`](Self::Pi)).
    #[inline]
    #[must_use]
    pub const fn is_markup(self) -> bool {
        matches!(
            self,
            Self::Element | Self::Attr | Self::Text | Self::Comment | Self::Pi
        )
    }

    /// Returns `true` for scalar kinds whose value is stored inline in [`Node::lo`] rather than
    /// as a byte span into source or arena memory.
    #[inline]
    #[must_use]
    pub const fn is_inline_typed(self) -> bool {
        matches!(
            self,
            Self::Int
                | Self::Uint
                | Self::Float
                | Self::Date32
                | Self::Timestamp64
                | Self::Decimal64
        )
    }
}

/// Grammatical role of a [`Node`] within its enclosing container.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum NodeRole {
    /// Standalone root value, array element, or object member value.
    Value = 0,
    /// Object/map member key.
    Key = 1,
}

/// Bitflag constants stored in [`Node::flags`].
///
/// Scalar nodes use bits `0..=4`. Container nodes store their direct-child count in bits `0..15`
/// (saturating at [`node_flags::CONTAINER_MAX_CHILDREN`]) and reserve bit 15 for
/// [`node_flags::CONTAINER_PARTIAL`].
pub mod node_flags {
    /// Set on [`NodeKind::String`](super::NodeKind::String) spans containing RFC 8259 escape
    /// sequences that require [`unescape_json_string`](super::unescape_json_string) to decode.
    pub const NEEDS_DECODE: u16 = 1 << 0;
    /// Set when the decoded string consists solely of ASCII bytes (`0x00..=0x7F`).
    pub const PURE_ASCII: u16 = 1 << 1;
    /// Set on [`NodeKind::Number`](super::NodeKind::Number) integers with `<= 18` digits
    /// (guaranteed to fit in signed `i64` without overflow checks).
    pub const INT_FAST: u16 = 1 << 2;
    /// Set on [`NodeKind::Number`](super::NodeKind::Number) spans containing `.` or `e`/`E`.
    pub const HAS_FRAC_OR_EXP: u16 = 1 << 3;
    /// Set when a scalar's bytes are stored in [`TreeTape::arena`](super::TreeTape::arena) rather
    /// than [`TreeTape::src`](super::TreeTape::src).
    pub const IN_ARENA: u16 = 1 << 4;

    /// Saturation cap for inline direct-child counts on container nodes (bits `0..15`).
    /// Containers with at least this many direct children store their exact count out of line;
    /// use [`TreeTape::container_len`](super::TreeTape::container_len) to read the exact count.
    pub const CONTAINER_MAX_CHILDREN: u16 = 0x7FFF;
    /// Set on containers whose children were only partially materialized.
    pub const CONTAINER_PARTIAL: u16 = 1 << 15;
}

/// Overflow direct-child count for containers whose inline 15-bit count saturated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub(super) struct ChildCount {
    pub(super) node: NodeIdx,
    pub(super) count: u32,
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
    #[cfg_attr(
        not(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml")),
        allow(dead_code)
    )]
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

    /// Byte offset into [`TreeTape::src`] (or [`TreeTape::arena`] when [`node_flags::IN_ARENA`] is
    /// set), opening delimiter offset for containers, or raw 64-bit value for inline typed scalars
    /// ([`NodeKind::is_inline_typed`]).
    #[inline]
    #[must_use]
    pub const fn lo(self) -> u64 {
        self.lo
    }

    /// Byte length (`<= MAX_SCALAR_LEN`) for span scalars, subtree node count (`>= 1`) for
    /// containers (`next_sibling = i + n`), or inline type metadata for
    /// [`NodeKind::Timestamp64`] / [`NodeKind::Decimal64`].
    #[inline]
    #[must_use]
    pub const fn n(self) -> u32 {
        self.n
    }

    /// Bitflags for scalar nodes (see [`node_flags`]), or packed inline child count + partial bit
    /// for container nodes.
    #[inline]
    #[must_use]
    pub const fn flags(self) -> u16 {
        self.flags
    }

    /// Returns the node's [`NodeKind`], or `None` if the raw tag is invalid.
    #[inline]
    #[must_use]
    pub const fn kind(self) -> Option<NodeKind> {
        match self.kind {
            0 => Some(NodeKind::Null),
            1 => Some(NodeKind::False),
            2 => Some(NodeKind::True),
            3 => Some(NodeKind::Number),
            4 => Some(NodeKind::Bytes),
            5 => Some(NodeKind::String),
            6 => Some(NodeKind::Array),
            7 => Some(NodeKind::Object),
            8 => Some(NodeKind::Int),
            9 => Some(NodeKind::Uint),
            10 => Some(NodeKind::Float),
            11 => Some(NodeKind::Date32),
            12 => Some(NodeKind::Timestamp64),
            13 => Some(NodeKind::Decimal64),
            14 => Some(NodeKind::Element),
            15 => Some(NodeKind::Attr),
            16 => Some(NodeKind::Text),
            17 => Some(NodeKind::Comment),
            18 => Some(NodeKind::Pi),
            _ => None,
        }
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

    /// Returns `true` if this node is an [`Array`](NodeKind::Array), [`Object`](NodeKind::Object),
    /// or [`Element`](NodeKind::Element).
    #[inline]
    #[must_use]
    pub const fn is_container(self) -> bool {
        matches!(self.kind(), Some(k) if k.is_container())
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
    pub(super) root_close: u64,
}

impl<'src> TreeTape<'src> {
    /// Creates an empty tape referencing `src`.
    #[must_use]
    pub(super) const fn new(src: &'src [u8]) -> Self {
        Self {
            src,
            nodes: Vec::new(),
            arena: Vec::new(),
            counts: Vec::new(),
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
            root_close,
        }
    }

    /// Returns the original source byte slice borrowed by this tape.
    #[inline]
    #[must_use]
    pub const fn src(&self) -> &'src [u8] {
        self.src
    }

    /// Returns the auxiliary byte arena used for [`node_flags::IN_ARENA`] scalars.
    #[inline]
    #[must_use]
    pub fn arena(&self) -> &[u8] {
        &self.arena
    }

    /// Returns all preorder [`Node`] entries in this document.
    #[inline]
    #[must_use]
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// Returns the byte offset immediately past the root value's closing byte.
    #[inline]
    #[must_use]
    pub const fn root_close(&self) -> u64 {
        self.root_close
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
        let start = usize::try_from(node.lo).ok()?;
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
}

/// Byte offset and reason for a parsing or stream-processing failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseError {
    /// Zero-based byte offset in the input where the error occurred.
    pub offset: u64,
    /// Classification of the failure.
    pub kind: ParseErrorKind,
}

/// Error categories returned by parsers and stream processors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
#[repr(u8)]
pub enum ParseErrorKind {
    /// Input contained only whitespace (no root value).
    Empty = 0,
    /// Non-whitespace bytes appeared after the root value.
    TrailingBytes = 1,
    /// Encountered a byte that is not valid in the current grammar state.
    UnexpectedByte = 2,
    /// Reached end of input before a token or container completed.
    UnexpectedEof = 3,
    /// Malformed `true`, `false`, or `null` literal.
    InvalidLiteral = 4,
    /// Malformed number token (e.g. leading zero, missing fraction/exponent digits).
    InvalidNumber = 5,
    /// Unrecognized `\` escape sequence inside a string.
    InvalidEscape = 6,
    /// Malformed `\uXXXX` hex sequence or unpaired UTF-16 surrogate.
    InvalidUnicodeEscape = 7,
    /// Unescaped ASCII control character (`0x00..=0x1F`) inside a string.
    InvalidControlChar = 8,
    /// Ill-formed UTF-8 byte sequence inside a string.
    InvalidUtf8 = 9,
    /// Container nesting depth exceeded the configured `max_depth`.
    DepthExceeded = 10,
    /// Scalar byte length exceeded [`MAX_SCALAR_LEN`] or tape node count exceeded `u32::MAX`.
    NodeLimitExceeded = 11,
    /// Duplicate key rejected by policy.
    DuplicateKey = 12,
    /// A [`DemandSink`] callback returned [`SinkAction::Abort`].
    SinkAborted = 13,
    /// Operation stopped because a [`CancelToken`](crate::host::CancelToken) was triggered.
    Cancelled = 14,
    /// Operation exceeded a configured resource budget.
    BudgetExceeded = 15,
    /// Memory allocation failed (`try_reserve`).
    OutOfMemory = 16,
}

impl ParseErrorKind {
    /// Converts a raw `u8` discriminant back into a [`ParseErrorKind`].
    #[cfg_attr(not(feature = "fmt-json"), allow(dead_code))]
    #[inline]
    #[must_use]
    pub(crate) const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Empty),
            1 => Some(Self::TrailingBytes),
            2 => Some(Self::UnexpectedByte),
            3 => Some(Self::UnexpectedEof),
            4 => Some(Self::InvalidLiteral),
            5 => Some(Self::InvalidNumber),
            6 => Some(Self::InvalidEscape),
            7 => Some(Self::InvalidUnicodeEscape),
            8 => Some(Self::InvalidControlChar),
            9 => Some(Self::InvalidUtf8),
            10 => Some(Self::DepthExceeded),
            11 => Some(Self::NodeLimitExceeded),
            12 => Some(Self::DuplicateKey),
            13 => Some(Self::SinkAborted),
            14 => Some(Self::Cancelled),
            15 => Some(Self::BudgetExceeded),
            16 => Some(Self::OutOfMemory),
            _ => None,
        }
    }
}

impl ParseError {
    /// Creates a [`ParseError`] from a `usize` byte offset and [`ParseErrorKind`].
    #[inline]
    #[must_use]
    pub const fn new(offset: usize, kind: ParseErrorKind) -> Self {
        Self {
            offset: offset as u64,
            kind,
        }
    }

    /// Creates a [`ParseError`] from a `u64` byte offset and [`ParseErrorKind`].
    #[inline]
    #[must_use]
    pub const fn from_u64(offset: u64, kind: ParseErrorKind) -> Self {
        Self { offset, kind }
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?} at byte {}", self.kind, self.offset)
    }
}

impl core::error::Error for ParseError {}

/// Format-agnostic classification for errors originating in a format reader or scan source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SourceErrorKind {
    /// Syntax error, malformed framing, or corrupt file/stream payload.
    Corrupt,
    /// Type conversion failure or schema mismatch in source data.
    TypeMismatch,
    /// Valid format feature outside the reader's supported subset.
    Unsupported,
    /// Caller supplied an invalid argument (for example, an out-of-bounds column index).
    InvalidArgument,
    /// Underlying host I/O error.
    Io(crate::host::IoError),
    /// Allocation failed or memory budget exceeded.
    OutOfMemory,
    /// Operation was cancelled cooperatively via [`crate::host::CancelToken`].
    Cancelled,
}

/// Format-agnostic error emitted by a format reader or scan source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceError {
    /// Short lowercase format identifier (for example, `"csv"`, `"parquet"`, `"json"`).
    pub format: &'static str,
    /// Machine-readable error classification.
    pub kind: SourceErrorKind,
    /// Human-readable diagnostic message from the underlying format reader.
    pub message: alloc::string::String,
}

impl SourceError {
    /// Creates a new [`SourceError`].
    #[inline]
    #[must_use]
    pub fn new(
        format: &'static str,
        kind: SourceErrorKind,
        message: impl Into<alloc::string::String>,
    ) -> Self {
        Self {
            format,
            kind,
            message: message.into(),
        }
    }
}

impl fmt::Display for SourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} source error: {}", self.format, self.message)
    }
}

impl core::error::Error for SourceError {}

impl From<ParseError> for SourceError {
    fn from(err: ParseError) -> Self {
        let kind = match err.kind {
            ParseErrorKind::Cancelled => SourceErrorKind::Cancelled,
            ParseErrorKind::OutOfMemory | ParseErrorKind::BudgetExceeded => {
                SourceErrorKind::OutOfMemory
            }
            _ => SourceErrorKind::Corrupt,
        };
        Self::new("json", kind, alloc::format!("{err}"))
    }
}

/// Streaming event consumer driven directly by parsers without allocating a [`TreeTape`].
///
/// Implement this trait to build custom projections, early-stopping searches, or typed decoders
/// directly on top of the parser. Parsers always invoke [`finish_regs`](Self::finish_regs) on
/// every exit path, including errors and early stops.
pub trait DemandSink {
    /// Set to `true` only when every callback is an unconditional no-op returning
    /// [`SinkAction::Continue`] (as in [`ValidateSink`]).
    const IS_NOOP: bool = false;

    /// Enables [`SinkAction::SkipSubtree`] and [`SinkAction::SkipRestOfContainer`] support.
    ///
    /// Defaults to `true` so custom sinks can return skip actions safely. Sinks that never skip
    /// (such as [`ValidateSink`]) may override this to `false` to compile out skip paths.
    const CAN_SKIP: bool = true;

    /// Small `Copy` cursor state threaded by value through the parser loop (use `()` if unused).
    // Passed by value as local SSA state so LLVM keeps cursors in registers across writes.
    type Regs: Copy;

    /// Returns the initial cursor state before parsing begins.
    fn init_regs(&mut self) -> Self::Regs;

    /// Commits final cursor state back to `self` when parsing ends (success, stop, or error).
    fn finish_regs(&mut self, regs: Self::Regs);

    /// Invoked for each source-backed scalar token (`lo..lo + len` excludes quotes for strings).
    fn on_scalar(
        &mut self,
        regs: Self::Regs,
        lo: u64,
        len: u32,
        kind: NodeKind,
        role: NodeRole,
        flags: u16,
    ) -> (Self::Regs, SinkAction);

    /// Invoked by formats that emit decoded or non-source-backed scalar bytes.
    ///
    /// Non-noop sinks handling such formats should override this; the default implementation
    /// returns [`SinkAction::Abort`].
    #[inline]
    fn on_scalar_bytes(
        &mut self,
        regs: Self::Regs,
        _bytes: &[u8],
        _kind: NodeKind,
        _role: NodeRole,
        _flags: u16,
    ) -> (Self::Regs, SinkAction) {
        if Self::IS_NOOP {
            (regs, SinkAction::Continue)
        } else {
            debug_assert!(
                false,
                "non-noop DemandSink must implement on_scalar_bytes for non-JSON formats"
            );
            (regs, SinkAction::Abort)
        }
    }

    /// Invoked by typed/binary formats emitting inline 64-bit scalars ([`NodeKind::is_inline_typed`]).
    ///
    /// Non-noop sinks handling such formats should override this; the default implementation
    /// returns [`SinkAction::Abort`].
    #[inline]
    fn on_typed_scalar(
        &mut self,
        regs: Self::Regs,
        _payload: u64,
        _meta: u32,
        _kind: NodeKind,
        _role: NodeRole,
        _flags: u16,
    ) -> (Self::Regs, SinkAction) {
        if Self::IS_NOOP {
            (regs, SinkAction::Continue)
        } else {
            debug_assert!(
                false,
                "non-noop DemandSink must implement on_typed_scalar for typed formats"
            );
            (regs, SinkAction::Abort)
        }
    }

    /// Invoked when opening an [`Array`](NodeKind::Array) or [`Object`](NodeKind::Object) at byte
    /// offset `lo`.
    fn on_open(
        &mut self,
        regs: Self::Regs,
        lo: u64,
        kind: NodeKind,
        role: NodeRole,
    ) -> (Self::Regs, SinkAction);

    /// Invoked when closing the innermost open container at byte offset `close_offset`.
    fn on_close(
        &mut self,
        regs: Self::Regs,
        close_offset: u64,
        kind: NodeKind,
    ) -> (Self::Regs, SinkAction);

    /// Internal batch hook for consecutive array opens (`[[[[`) within `INLINE_DEPTH`.
    /// Returns `(regs, action, opened_count)`.
    #[doc(hidden)]
    #[inline(always)]
    fn open_array_run(
        &mut self,
        regs: Self::Regs,
        start_off: u64,
        count: usize,
    ) -> (Self::Regs, SinkAction, usize) {
        default_open_array_run(self, regs, start_off, count)
    }

    /// Internal batch hook for consecutive array closes (`]]]]`) within `INLINE_DEPTH`.
    /// Returns `(regs, action, closed_count)`.
    #[doc(hidden)]
    #[inline(always)]
    fn close_array_run(
        &mut self,
        regs: Self::Regs,
        start_off: u64,
        count: usize,
    ) -> (Self::Regs, SinkAction, usize) {
        default_close_array_run(self, regs, start_off, count)
    }

    /// Internal batch hook for consecutive container closes within `INLINE_DEPTH`.
    #[doc(hidden)]
    #[inline(always)]
    fn close_inline_run<F>(&mut self, regs: Self::Regs, step_close: F) -> (Self::Regs, SinkAction)
    where
        F: FnMut() -> (u64, NodeKind, bool),
    {
        default_close_inline_run(self, regs, step_close)
    }
}

#[inline(always)]
pub(super) fn default_open_array_run<S: DemandSink + ?Sized>(
    sink: &mut S,
    mut regs: S::Regs,
    start_off: u64,
    count: usize,
) -> (S::Regs, SinkAction, usize) {
    for i in 0..count {
        let (r, act) = sink.on_open(regs, start_off + i as u64, NodeKind::Array, NodeRole::Value);
        regs = r;
        if act != SinkAction::Continue {
            return (regs, act, i + 1);
        }
    }
    (regs, SinkAction::Continue, count)
}

#[inline(always)]
pub(super) fn default_close_array_run<S: DemandSink + ?Sized>(
    sink: &mut S,
    mut regs: S::Regs,
    start_off: u64,
    count: usize,
) -> (S::Regs, SinkAction, usize) {
    for i in 0..count {
        let (r, act) = sink.on_close(regs, start_off + i as u64, NodeKind::Array);
        regs = r;
        if act != SinkAction::Continue {
            return (regs, act, i + 1);
        }
    }
    (regs, SinkAction::Continue, count)
}

#[inline(always)]
pub(super) fn default_close_inline_run<S: DemandSink + ?Sized, F>(
    sink: &mut S,
    mut regs: S::Regs,
    mut step_close: F,
) -> (S::Regs, SinkAction)
where
    F: FnMut() -> (u64, NodeKind, bool),
{
    loop {
        let (off, kind, more) = step_close();
        let (r, act) = sink.on_close(regs, off, kind);
        regs = r;
        if act != SinkAction::Continue || !more {
            return (regs, act);
        }
    }
}

/// Zero-allocation no-op [`DemandSink`] for pure syntax validation.
pub struct ValidateSink;

impl DemandSink for ValidateSink {
    const IS_NOOP: bool = true;
    const CAN_SKIP: bool = false;
    type Regs = ();

    #[inline(always)]
    fn init_regs(&mut self) {}

    #[inline(always)]
    fn finish_regs(&mut self, _regs: ()) {}

    #[inline(always)]
    fn on_scalar(
        &mut self,
        _regs: (),
        _lo: u64,
        _len: u32,
        _kind: NodeKind,
        _role: NodeRole,
        _flags: u16,
    ) -> ((), SinkAction) {
        ((), SinkAction::Continue)
    }

    #[inline(always)]
    fn on_open(
        &mut self,
        _regs: (),
        _lo: u64,
        _kind: NodeKind,
        _role: NodeRole,
    ) -> ((), SinkAction) {
        ((), SinkAction::Continue)
    }

    #[inline(always)]
    fn on_close(&mut self, _regs: (), _close_offset: u64, _kind: NodeKind) -> ((), SinkAction) {
        ((), SinkAction::Continue)
    }

    #[inline(always)]
    fn open_array_run(
        &mut self,
        _regs: (),
        _start_off: u64,
        count: usize,
    ) -> ((), SinkAction, usize) {
        ((), SinkAction::Continue, count)
    }

    #[inline(always)]
    fn close_array_run(
        &mut self,
        _regs: (),
        _start_off: u64,
        count: usize,
    ) -> ((), SinkAction, usize) {
        ((), SinkAction::Continue, count)
    }
}
