//! Core data model: preorder tape nodes, streaming sinks, parse errors, JSON string decoding,
//! and Arrow-compatible columnar vectors.

#[cfg(feature = "fmt-binary")]
pub(crate) mod binary_codec;
pub mod columnar;
#[cfg(feature = "cst")]
pub mod cst;
pub mod diag;
pub(crate) mod dtoa;
#[cfg_attr(not(feature = "fmt-xml"), allow(dead_code))]
pub mod facts;
pub mod format;
#[cfg(feature = "__sketches")]
pub mod sketches;
#[cfg(feature = "__columnar")]
#[doc(hidden)]
pub mod stream;
#[cfg(feature = "__columnar")]
pub(crate) mod value_view;
pub mod write;

macro_rules! ref_getters {
    (pub(crate); $($(#[$doc:meta])* fn $name:ident -> $ret:ty = |$s:ident| $body:expr;)*) => {$(
        $(#[$doc])* #[inline] #[must_use] pub(crate) fn $name(&self) -> $ret { let $s = self; $body }
    )*};
    ($($(#[$doc:meta])* fn $name:ident -> $ret:ty = |$s:ident| $body:expr;)*) => {$(
        $(#[$doc])* #[inline] #[must_use] pub fn $name(&self) -> $ret { let $s = self; $body }
    )*};
}
pub(crate) use ref_getters;

#[cfg_attr(not(feature = "fmt-json"), allow(dead_code))]
pub(crate) mod parallel;
mod sink;
mod tape;
#[allow(dead_code)]
mod tape_sink;
mod unescape;

use alloc::vec::Vec;
use core::fmt;

pub use facts::NsScopeTable;
pub use sink::{DemandSink, SinkAction, ValidateSink};
use sink::{default_close_array_run, default_close_inline_run, default_open_array_run};
pub(crate) use tape::ChildCount;
#[cfg(feature = "fmt-xml")]
pub(crate) use tape::pack_element_lo;
pub use tape::{Node, TreeTape};
#[allow(unused_imports)]
pub(crate) use tape_sink::TapeSink;
#[cfg(feature = "fmt-json")]
pub(crate) use unescape::decode_hex4_bytes;
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
pub(crate) use unescape::hex_nibble;
pub use unescape::{unescape_json_string, unescape_json_string_append};

/// Zero-based index of a [`Node`] inside a [`TreeTape`].
pub type NodeIdx = u32;

/// Container nesting depth handled on the stack before spilling to a heap vector.
pub(crate) const INLINE_DEPTH: usize = 1024;

/// Default maximum container nesting depth accepted by parsers.
pub const DEFAULT_MAX_DEPTH: usize = 10_000;

/// Maximum byte length of a single scalar value (`i32::MAX`).
#[allow(dead_code)]
pub(crate) const MAX_SCALAR_LEN: usize = i32::MAX as usize;

macro_rules! u8_enum {
    (
        $(#[$meta:meta])* $vis:vis enum $name:ident {
            $($(#[$vmeta:meta])* $var:ident = $val:literal),* $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        #[repr(u8)]
        $vis enum $name {
            $($(#[$vmeta])* $var = $val),*
        }
        impl $name {
            #[allow(dead_code)]
            #[inline]
            #[must_use]
            pub(crate) const fn from_u8(v: u8) -> Option<Self> {
                match v {
                    $($val => Some(Self::$var),)*
                    _ => None,
                }
            }
        }
    };
}

u8_enum! {
    /// Discriminant identifying the kind of a [`Node`] or streaming scalar/container event.
    pub enum NodeKind {
        /// `null` literal.
        Null = 0,
        /// `false` boolean literal.
        False = 1,
        /// `true` boolean literal.
        True = 2,
        /// Canonical ASCII decimal number span backed by source or arena bytes.
        Number = 3,
        /// Raw binary byte span.
        Bytes = 4,
        /// UTF-8 string span (`node_flags::NEEDS_DECODE` set if RFC 8259 escapes present).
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
        Element = 14,
        /// Markup attribute value span (preceded by a [`NodeRole::Key`] name string).
        Attr = 15,
        /// Markup character data text span (including decoded entities and CDATA).
        Text = 16,
        /// Markup comment content span (delimiters `<!--` and `-->` stripped).
        Comment = 17,
        /// Markup processing instruction payload span (preceded by a [`NodeRole::Key`] target string).
        Pi = 18,
        /// Ordered markup document root wrapper containing prolog, root element, and epilog.
        Document = 19,
        /// Markup document type declaration span (`<!DOCTYPE ...>`).
        Doctype = 20,
    }
}

impl NodeKind {
    /// Returns `true` for [`Array`](Self::Array), [`Object`](Self::Object),
    /// [`Element`](Self::Element), and [`Document`](Self::Document).
    #[inline]
    #[must_use]
    pub const fn is_container(self) -> bool {
        matches!(
            self,
            Self::Array | Self::Object | Self::Element | Self::Document
        )
    }

    /// Returns `true` for ordered markup node kinds ([`Document`](Self::Document),
    /// [`Element`](Self::Element), [`Attr`](Self::Attr), [`Text`](Self::Text),
    /// [`Comment`](Self::Comment), [`Pi`](Self::Pi), [`Doctype`](Self::Doctype)).
    #[inline]
    #[must_use]
    pub const fn is_markup(self) -> bool {
        matches!(
            self,
            Self::Document
                | Self::Element
                | Self::Attr
                | Self::Text
                | Self::Comment
                | Self::Pi
                | Self::Doctype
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
/// Scalar nodes use low bitflags (`NEEDS_DECODE`, `PURE_ASCII`, `INT_FAST`, `HAS_FRAC_OR_EXP`,
/// `IN_ARENA`, `IS_WS_ONLY`, `IS_HTML_NS`). Container nodes store their direct-child count in bits
/// `0..15` (saturating at [`node_flags::CONTAINER_MAX_CHILDREN`]).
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
    /// Set on [`NodeKind::Text`](super::NodeKind::Text) nodes consisting solely of XML/HTML
    /// whitespace (` `, `\t`, `\r`, `\n`).
    pub const IS_WS_ONLY: u16 = 1 << 5;
    /// Set on markup nodes bound to the HTML namespace (`http://www.w3.org/1999/xhtml`).
    pub const IS_HTML_NS: u16 = 1 << 8;

    /// Saturation cap for inline direct-child counts on container nodes (bits `0..15`).
    /// Containers with at least this many direct children store their exact count out of line;
    /// use [`TreeTape::container_len`](super::TreeTape::container_len) to read the exact count.
    pub const CONTAINER_MAX_CHILDREN: u16 = 0x7FFF;
}

/// Compact 8-bit namespace identifier constants packed into [`Node`] metadata.
pub mod node_ns {
    /// No namespace (`""`).
    pub const NONE: u8 = 0;
    /// Built-in HTML / XHTML namespace (`http://www.w3.org/1999/xhtml`).
    pub const HTML: u8 = 1;
    /// Built-in XML namespace (`http://www.w3.org/XML/1998/namespace`).
    pub const XML: u8 = 2;
    /// First dynamically interned namespace identifier (`3..=254`).
    pub const FIRST_INTERNED: u8 = 3;
}

/// Low-40-bit byte-offset mask for span-backed scalars (up to 1 TiB source/arena offset),
/// leaving bits `40..48` for `ns_id` and bits `48..64` for `name_hash16`.
pub(crate) const SPAN_OFFSET_MASK: u64 = (1u64 << 40) - 1;

/// Computes a fast, constant-time ASCII-case-folded 16-bit screening hash for an element local
/// name, attribute local name, or object key. Always returns `1..=65535` so `0` unambiguously
/// means unhashed. Callers performing case-sensitive matching must still verify exact bytes on hit.
#[doc(hidden)]
#[inline(always)]
#[must_use]
pub const fn hash_name16(name: &[u8]) -> u16 {
    let len = name.len();
    let h: u32 = if len == 0 {
        0x9E37_79B1
    } else if len >= 4 {
        let a = u32::from_le_bytes([
            name[0].to_ascii_lowercase(),
            name[1].to_ascii_lowercase(),
            name[2].to_ascii_lowercase(),
            name[3].to_ascii_lowercase(),
        ]);
        let b = u32::from_le_bytes([
            name[len - 4].to_ascii_lowercase(),
            name[len - 3].to_ascii_lowercase(),
            name[len - 2].to_ascii_lowercase(),
            name[len - 1].to_ascii_lowercase(),
        ]);
        let mid = name[len >> 1].to_ascii_lowercase() as u32;
        (a ^ b.rotate_left(11) ^ (mid << 19) ^ (len as u32)).wrapping_mul(0x9E37_79B1)
    } else {
        let x = (name[0].to_ascii_lowercase() as u32)
            | ((name[len >> 1].to_ascii_lowercase() as u32) << 8)
            | ((name[len - 1].to_ascii_lowercase() as u32) << 16)
            | ((len as u32) << 24);
        x.wrapping_mul(0x9E37_79B1)
    };
    let folded = ((h >> 16) ^ (h & 0xFFFF)) as u16;
    if folded == 0 { 1 } else { folded }
}

/// Packs `(offset, ns_id, name_hash16)` into the 64-bit `lo` word of a span-backed node when
/// `offset` fits in 40 bits.
#[allow(dead_code)]
#[inline(always)]
pub(crate) const fn pack_span_meta(offset: u64, ns_id: u8, name_hash16: u16) -> u64 {
    if offset <= SPAN_OFFSET_MASK {
        offset | ((ns_id as u64) << 40) | ((name_hash16 as u64) << 48)
    } else {
        offset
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

u8_enum! {
    /// Error categories returned by parsers and stream processors.
    #[non_exhaustive]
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
        /// Scalar byte length exceeded `MAX_SCALAR_LEN` or tape node count exceeded `u32::MAX`.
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

impl ParseErrorKind {
    /// Returns a concise, human-readable description of this parse error kind.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Empty => "empty input",
            Self::TrailingBytes => "trailing characters after value",
            Self::UnexpectedByte => "unexpected character",
            Self::UnexpectedEof => "unexpected end of input",
            Self::InvalidLiteral => "invalid literal",
            Self::InvalidNumber => "invalid number",
            Self::InvalidEscape => "invalid escape sequence",
            Self::InvalidUnicodeEscape => "invalid Unicode escape sequence",
            Self::InvalidControlChar => "unescaped control character",
            Self::InvalidUtf8 => "invalid UTF-8 byte sequence",
            Self::DepthExceeded => "nesting depth limit exceeded",
            Self::NodeLimitExceeded => "node or scalar size limit exceeded",
            Self::DuplicateKey => "duplicate key",
            Self::SinkAborted => "stream consumer aborted",
            Self::Cancelled => "operation cancelled",
            Self::BudgetExceeded => "memory budget exceeded",
            Self::OutOfMemory => "out of memory",
        }
    }
}

impl fmt::Display for ParseErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} at byte {}", self.kind, self.offset)
    }
}

impl core::error::Error for ParseError {}

/// Precomputed newline index for O(log lines) byte-offset to 1-based `(line, col)` lookup.
///
/// Matches [`offset_to_line_col`] identically across LF, CRLF, UTF-8, and clamped offsets,
/// computing column numbers in O(1) when the indexed buffer is pure ASCII.
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub(crate) struct LineIndex {
    /// Byte offset immediately following each `\n` byte (so 1-based line `i + 2` starts at `line_starts[i]`).
    line_starts: Vec<usize>,
    /// True when the entire indexed buffer is valid 7-bit ASCII (columns = byte offset delta + 1).
    is_ascii: bool,
}

#[allow(dead_code)]
impl LineIndex {
    /// Builds a [`LineIndex`] over `src` in a single SIMD pass.
    #[must_use]
    pub(crate) fn new(src: &[u8]) -> Self {
        let line_starts = memchr::memchr_iter(b'\n', src).map(|p| p + 1).collect();
        let is_ascii = src.is_ascii();
        Self {
            line_starts,
            is_ascii,
        }
    }

    /// Maps a zero-based byte `offset` in `src` (the same slice passed to [`Self::new`]) to a
    /// 1-based `(line, col)` pair, matching [`offset_to_line_col`] identically.
    #[inline]
    #[must_use]
    pub(crate) fn line_col(&self, src: &[u8], offset: usize) -> (usize, usize) {
        let end = offset.min(src.len());
        let idx = self.line_starts.partition_point(|&start| start <= end);
        let line = idx + 1;
        let line_start = if idx == 0 {
            0
        } else {
            self.line_starts[idx - 1]
        };
        let mut eff_end = end;
        if eff_end > line_start && src[eff_end - 1] == b'\r' && src.get(end) == Some(&b'\n') {
            eff_end -= 1;
        }
        let col = if self.is_ascii {
            (eff_end - line_start) + 1
        } else {
            let line_slice = &src[line_start..eff_end];
            core::str::from_utf8(line_slice).map_or(line_slice.len() + 1, |s| s.chars().count() + 1)
        };
        (line, col)
    }
}

/// Maps a zero-based byte `offset` in `src` to a 1-based `(line, col)` pair.
///
/// Recognizes both LF (`\n`) and CRLF (`\r\n`) line endings, clamping `offset` to `src.len()`.
/// Columns count UTF-8 scalar values on the current line (falling back to byte count for
/// non-UTF-8 slices) and ignore a trailing `\r` immediately preceding `\n`.
#[must_use]
pub fn offset_to_line_col(src: &[u8], offset: usize) -> (usize, usize) {
    let end = offset.min(src.len());
    let mut line = 1usize;
    let mut line_start = 0usize;
    for pos in memchr::memchr_iter(b'\n', &src[..end]) {
        line += 1;
        line_start = pos + 1;
    }
    let mut line_slice = &src[line_start..end];
    if line_slice.ends_with(b"\r") && src.get(end) == Some(&b'\n') {
        line_slice = &line_slice[..line_slice.len() - 1];
    }
    let col =
        core::str::from_utf8(line_slice).map_or(line_slice.len() + 1, |s| s.chars().count() + 1);
    (line, col)
}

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
    /// Optional zero-based byte offset in the source where the error occurred.
    pub offset: Option<u64>,
}

impl SourceError {
    /// Creates a new [`SourceError`] with `offset: None`.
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
            offset: None,
        }
    }

    /// Attaches a zero-based byte `offset` to this [`SourceError`].
    #[inline]
    #[must_use]
    pub const fn with_offset(mut self, off: u64) -> Self {
        self.offset = Some(off);
        self
    }
}

impl fmt::Display for SourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} source error: {}", self.format, self.message)
    }
}

impl core::error::Error for SourceError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match &self.kind {
            SourceErrorKind::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<ParseError> for SourceError {
    fn from(err: ParseError) -> Self {
        let kind = match err.kind {
            ParseErrorKind::Cancelled => SourceErrorKind::Cancelled,
            ParseErrorKind::OutOfMemory
            | ParseErrorKind::BudgetExceeded
            | ParseErrorKind::DepthExceeded
            | ParseErrorKind::NodeLimitExceeded => SourceErrorKind::OutOfMemory,
            _ => SourceErrorKind::Corrupt,
        };
        Self::new("json", kind, alloc::format!("{err}")).with_offset(err.offset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;

    #[test]
    fn parse_error_display_is_human_readable() {
        assert_eq!(
            format!("{}", ParseError::new(5, ParseErrorKind::UnexpectedByte)),
            "unexpected character at byte 5"
        );
        assert_eq!(
            format!("{}", ParseError::new(12, ParseErrorKind::UnexpectedEof)),
            "unexpected end of input at byte 12"
        );
        assert_eq!(
            format!("{}", ParseError::new(0, ParseErrorKind::Empty)),
            "empty input at byte 0"
        );
        assert_eq!(
            format!("{}", ParseError::new(9, ParseErrorKind::InvalidNumber)),
            "invalid number at byte 9"
        );
    }

    #[test]
    fn source_error_chain_delegates_io() {
        let io_err = SourceError::new(
            "csv",
            SourceErrorKind::Io(crate::host::IoError::UnexpectedEof),
            "truncated",
        );
        assert!(core::error::Error::source(&io_err).is_some());

        let corrupt_err = SourceError::new("json", SourceErrorKind::Corrupt, "bad token");
        assert!(core::error::Error::source(&corrupt_err).is_none());
        assert_eq!(corrupt_err.offset, None);

        let located = corrupt_err.with_offset(42);
        assert_eq!(located.offset, Some(42));
        let from_parse = SourceError::from(ParseError::new(17, ParseErrorKind::InvalidNumber));
        assert_eq!(from_parse.offset, Some(17));
    }

    #[test]
    fn offset_to_line_col_handles_lf_crlf_utf8_and_clamp() {
        assert_eq!(offset_to_line_col(b"", 0), (1, 1));
        assert_eq!(offset_to_line_col(b"a\nb\nc", 0), (1, 1));
        assert_eq!(offset_to_line_col(b"a\nb\nc", 4), (3, 1));
        assert_eq!(offset_to_line_col(b"ab\r\ncd", 2), (1, 3));
        assert_eq!(offset_to_line_col(b"ab\r\ncd", 3), (1, 3));
        assert_eq!(offset_to_line_col(b"ab\r\ncd", 4), (2, 1));
        assert_eq!(offset_to_line_col(b"ab\r\ncd", 5), (2, 2));
        assert_eq!(offset_to_line_col(b"ab\r\ncd", 99), (2, 3));
        assert_eq!(offset_to_line_col("aé\nb".as_bytes(), 3), (1, 3));
        assert_eq!(offset_to_line_col("aé\nb".as_bytes(), 4), (2, 1));
        assert_eq!(offset_to_line_col(b"\xff\xfe\nx", 2), (1, 3));
        assert_eq!(offset_to_line_col(b"\xff\xfe\nx", 3), (2, 1));
    }

    #[test]
    fn line_index_matches_offset_to_line_col_exhaustively() {
        let samples: &[&[u8]] = &[
            b"",
            b"single line ascii",
            b"a\nb\nc",
            b"ab\r\ncd\r\n",
            "aé\nb🦀c\r\nd".as_bytes(),
            b"\xff\xfe\nx\r\ny",
        ];
        for &src in samples {
            let idx = LineIndex::new(src);
            for off in 0..=src.len() + 2 {
                assert_eq!(
                    idx.line_col(src, off),
                    offset_to_line_col(src, off),
                    "mismatch at off={off} for {src:?}"
                );
            }
        }
    }
}
