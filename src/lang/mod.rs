//! Thin query-language compilers lowering RFC 9535 JSONPath, W3C XPath 1.0, and static CSS
//! Selectors Level 4 onto the shared dialect-neutral [`crate::ir::nav::NavPlan`].
//!
//! Strictly pure compilation (`no_std + alloc`, zero engine/format/host dependencies).

#![forbid(unsafe_code)]

#[cfg(feature = "lang-nav")]
pub mod css;
#[cfg(feature = "lang-nav")]
pub mod jsonpath;
#[cfg(feature = "lang-peg")]
pub mod peg;
#[cfg(feature = "lang-sql")]
pub mod sql;
#[cfg(feature = "lang-nav")]
pub mod xpath;

use core::fmt;

/// Default maximum expression/nesting depth enforced by query compilers.
pub const DEFAULT_MAX_QUERY_DEPTH: usize = 128;

/// Category of a query compilation error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CompileErrorKind {
    /// Lexical or grammatical syntax error.
    Syntax,
    /// Static semantic / type error (e.g. non-singular JSONPath query in comparison, bad arity).
    Semantic,
    /// Expression exceeded maximum allowed nesting depth.
    Depth,
}

/// Error returned when compiling a JSONPath, XPath 1.0, or CSS4 query string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompileError {
    /// Zero-based byte offset in the source query string where the error occurred.
    pub offset: usize,
    /// Classification of the compilation failure.
    pub kind: CompileErrorKind,
    /// Static human-readable diagnostic message.
    pub message: &'static str,
}

impl CompileError {
    /// Constructs a new [`CompileError`].
    #[inline]
    #[must_use]
    pub const fn new(offset: usize, kind: CompileErrorKind, message: &'static str) -> Self {
        Self {
            offset,
            kind,
            message,
        }
    }
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{:?} error at byte {}: {}",
            self.kind, self.offset, self.message
        )
    }
}

impl core::error::Error for CompileError {}

/// Parses an ASCII hexadecimal digit into `0..=15`.
#[cfg(any(feature = "lang-nav", feature = "lang-peg"))]
#[inline]
pub(crate) const fn hex_nib(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Returns `true` for XML / RFC 9535 whitespace (` `, `\t`, `\r`, `\n`).
#[cfg(feature = "lang-nav")]
#[inline]
pub(crate) const fn is_ascii_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}
