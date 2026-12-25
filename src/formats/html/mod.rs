//! WHATWG HTML5 tolerant parser (projecting directly onto [`crate::model::TreeTape`] +
//! [`crate::model::facts::TreeFacts`]), streaming HTML5 serializer
//! ([`crate::formats::html::HtmlWriter`]), and constant-RAM streaming token-level
//! [`crate::formats::html::HtmlRewriter`] (`#![forbid(unsafe_code)]`, `no_std + alloc`).

#![forbid(unsafe_code)]

mod arena;
mod atoms;
mod entities;
pub mod rewriter;
mod tokenizer;
mod tree_builder;
pub mod write;

use core::fmt;

use crate::model::TreeTape;
use crate::model::facts::TreeFacts;
use crate::model::write::WriteError;

pub use atoms::{
    HTML_NS_URI, MATHML_NS_URI, Namespace, SVG_NS_URI, XLINK_NS_URI, XML_NS_URI, XMLNS_NS_URI,
    is_void_element,
};
pub use rewriter::{
    ContentType, DEFAULT_REWRITER_MAX_BUFFER_BYTES, DEFAULT_REWRITER_MAX_DEPTH, ElementHandler,
    HtmlRewriter, RewriterConfig, RewriterElement, RewriterError, rewrite_html,
};
pub use write::{HtmlWriter, write_html};

/// Default maximum element nesting depth enforced by [`parse_html`].
pub const DEFAULT_HTML_MAX_DEPTH: usize = 512;

/// Default maximum node count enforced by [`parse_html`].
pub const DEFAULT_HTML_MAX_NODES: usize = 1_000_000;

/// HTML5 specification compatibility mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpecMode {
    /// WHATWG HTML Living Standard (2026): native `<?target data?>` processing instructions and
    /// customizable `<select>`.
    #[default]
    Living2026,
    /// Legacy `html5lib-tests` mode (`<?...>` as bogus comment and historical `in select` modes).
    Html5LibLegacy,
}

/// Document quirks mode determined from the DOCTYPE per WHATWG §13.2.6.4.1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QuirksMode {
    /// Standards / no-quirks mode (e.g. `<!DOCTYPE html>`).
    #[default]
    NoQuirks,
    /// Quirks mode (missing or legacy quirks DOCTYPE).
    Quirks,
    /// Limited-quirks ("almost standards") mode.
    LimitedQuirks,
}

/// Configuration options for WHATWG HTML5 parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HtmlParseOptions {
    /// Maximum open-element nesting depth (default [`DEFAULT_HTML_MAX_DEPTH`] = `512`).
    pub max_depth: usize,
    /// Maximum total staging nodes allocated before returning [`HtmlError::NodeLimitExceeded`]
    /// (default [`DEFAULT_HTML_MAX_NODES`] = `1_000_000`).
    pub max_nodes: usize,
    /// When `true` (default), exceeding `max_depth` returns [`HtmlError::DepthExceeded`].
    /// When `false`, deeper elements fold as siblings per browser DOM parsers while maintaining
    /// O(N) time.
    pub strict_depth: bool,
    /// WHATWG Living Standard 2026 vs legacy `html5lib-tests` mode.
    pub spec_mode: SpecMode,
    /// Whether scripting is treated as enabled (`<noscript>` parsed as rawtext).
    pub scripting: bool,
}

impl Default for HtmlParseOptions {
    #[inline]
    fn default() -> Self {
        Self {
            max_depth: DEFAULT_HTML_MAX_DEPTH,
            max_nodes: DEFAULT_HTML_MAX_NODES,
            strict_depth: true,
            spec_mode: SpecMode::Living2026,
            scripting: false,
        }
    }
}

/// Error returned by HTML5 parsing or serialization helpers.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum HtmlError {
    /// Element nesting exceeded [`HtmlParseOptions::max_depth`].
    DepthExceeded,
    /// Allocated node count exceeded [`HtmlParseOptions::max_nodes`].
    NodeLimitExceeded,
    /// Memory allocation failed (`try_reserve`).
    OutOfMemory,
    /// Caller supplied an invalid option.
    InvalidOption(&'static str),
    /// Underlying serialization error.
    Write(WriteError),
}

impl fmt::Display for HtmlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DepthExceeded => f.write_str("HTML nesting depth limit exceeded"),
            Self::NodeLimitExceeded => f.write_str("HTML node count limit exceeded"),
            Self::OutOfMemory => f.write_str("HTML parser out of memory"),
            Self::InvalidOption(msg) => write!(f, "invalid HTML option: {msg}"),
            Self::Write(e) => write!(f, "HTML write error: {e}"),
        }
    }
}

impl core::error::Error for HtmlError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Write(e) => Some(e),
            _ => None,
        }
    }
}

impl From<WriteError> for HtmlError {
    #[inline]
    fn from(err: WriteError) -> Self {
        Self::Write(err)
    }
}

/// Parsed HTML5 document pairing its preorder [`TreeTape`], optional [`TreeFacts`], and
/// resolved [`QuirksMode`].
#[derive(Debug, Clone)]
pub struct HtmlDocument<'src> {
    /// Preorder 16-byte markup tape ready for `engine::nav` CSS4/XPath queries and [`HtmlWriter`].
    pub tape: TreeTape<'src>,
    /// Optional semantic facts side-table (DOCTYPE, comments, SVG/MathML namespace scopes).
    pub facts: Option<TreeFacts>,
    /// Resolved HTML5 document quirks mode.
    pub quirks_mode: QuirksMode,
}

/// Parses an HTML5 document into a preorder [`TreeTape`] and optional [`TreeFacts`] using
/// default [`HtmlParseOptions`].
pub fn parse_html(src: &[u8]) -> Result<(TreeTape<'_>, Option<TreeFacts>), HtmlError> {
    let doc = parse_html_with_options(src, &HtmlParseOptions::default())?;
    Ok((doc.tape, doc.facts))
}

/// Parses an HTML5 document with explicit [`HtmlParseOptions`], returning [`HtmlDocument`]
/// (including resolved [`QuirksMode`]).
pub fn parse_html_with_options<'src>(
    src: &'src [u8],
    opts: &HtmlParseOptions,
) -> Result<HtmlDocument<'src>, HtmlError> {
    let built = tree_builder::parse_document(src, opts)?;
    let (tape, facts) = built.arena.finalize(src, built.root_id)?;
    Ok(HtmlDocument {
        tape,
        facts,
        quirks_mode: built.quirks_mode,
    })
}

/// Parses an HTML5 fragment in the context of `context_tag` (e.g. `"body"`, `"tbody"`, `"div"`),
/// per WHATWG §13.4.
pub fn parse_html_fragment<'src>(
    src: &'src [u8],
    context_tag: &str,
    opts: &HtmlParseOptions,
) -> Result<HtmlDocument<'src>, HtmlError> {
    if context_tag.is_empty() {
        return Err(HtmlError::InvalidOption("context_tag must not be empty"));
    }
    let built = tree_builder::parse_fragment(src, context_tag, opts)?;
    let (tape, facts) = built.arena.finalize(src, built.root_id)?;
    Ok(HtmlDocument {
        tape,
        facts,
        quirks_mode: built.quirks_mode,
    })
}
