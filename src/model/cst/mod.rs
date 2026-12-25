//! Lossless Concrete Syntax Tree (CST) core, encoding-preserving offset mapping, 4-zone trivia
//! ownership, batched editing, and shared container layout engines.

#![forbid(unsafe_code)]

/// Format-neutral edit driver trait and edit specification types.
pub mod driver;
/// Batched CST mutation engine, provenance handles, and minimal-diff renderer.
pub mod editor;
pub(crate) mod helpers;
/// Shared structural edit errors and container layout engines.
pub mod layout;
/// Encoding-preserving source buffers, UTF-16/BOM offset maps, and synthetic arenas.
pub mod source;
/// Compact flat-slab Concrete Syntax Tree representation and linear builder.
pub mod tree;
/// Four-zone comment ownership classification and interior-only layout queries.
pub mod trivia;

use core::fmt;

pub use editor::{
    BatchEditor, CommitStats, ProvenanceHandle, TapeProvenance, TextEdit, apply_edits,
};
pub use layout::{
    BlockIndentInfo, DelimitedFlow, EditError, IndentedBlock, QuoteStyle, RefusalGroup, ScalarEdit,
};
pub use source::{OffsetMap, SourceBuf, SourceEncoding, SpanRef, SyntheticArena};
pub use tree::{
    CONTAINER_INDEX_THRESHOLD, ChildId, ContainerHashIndex, CstBuilder, CstNode, CstToken, CstTree,
    IndexKeyKind, NodeId, TRIVIA_OVERFLOW_SENTINEL, TokenId, TriviaKind, TriviaOverflow,
    TriviaPiece, node_flags, token_flags,
};
pub use trivia::{
    CommentEditor, CommentPolicy, CommentStyle, LeadingSplit, TrailingSplit,
    classify_inline_trailing, classify_item_leading, detect_indent, detect_newline_style,
    detect_newline_style_opt, is_multiline_interior,
};

/// Document format identifier for a [`CstTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FormatId {
    /// Strict RFC 8259 JSON.
    Json = 0,
    /// JSON with comments and optional trailing commas.
    Jsonc = 1,
    /// JSON5 superset.
    Json5 = 2,
    /// YAML 1.2 (block and flow collections).
    Yaml = 3,
    /// XML 1.0/1.1 markup.
    Xml = 4,
}

/// Format-neutral syntax node kind tag stored on [`CstNode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct SyntaxKind(pub u16);

impl SyntaxKind {
    /// Document root wrapper.
    pub const ROOT: Self = Self(0);
    /// Key-value object container.
    pub const OBJECT: Self = Self(1);
    /// Key-value mapping container.
    pub const MAPPING: Self = Self(2);
    /// Ordered array container.
    pub const ARRAY: Self = Self(3);
    /// Ordered sequence container.
    pub const SEQUENCE: Self = Self(4);
    /// Key-value object member.
    pub const MEMBER: Self = Self(5);
    /// Key-value mapping entry.
    pub const ENTRY: Self = Self(6);
    /// Array or sequence element item.
    pub const ITEM: Self = Self(7);
    /// Scalar wrapper node.
    pub const SCALAR: Self = Self(8);
    /// XML document root.
    pub const XML_DOCUMENT: Self = Self(9);
    /// XML element (`<tag>...</tag>` or `<tag/>`).
    pub const XML_ELEMENT: Self = Self(10);
    /// XML opening start tag (`<tag ...>`).
    pub const XML_OPEN_TAG: Self = Self(11);
    /// XML closing end tag (`</tag>`).
    pub const XML_CLOSE_TAG: Self = Self(12);
    /// XML self-closing tag (`<tag .../>`).
    pub const XML_EMPTY_TAG: Self = Self(13);
    /// XML attribute (`name="value"`).
    pub const XML_ATTR: Self = Self(14);
    /// XML character data text node.
    pub const XML_TEXT: Self = Self(15);
    /// XML CDATA section node.
    pub const XML_CDATA: Self = Self(16);
    /// XML processing instruction node.
    pub const XML_PI: Self = Self(18);
    /// XML DOCTYPE declaration node.
    pub const XML_DOCTYPE: Self = Self(19);
    /// YAML document node.
    pub const YAML_DOCUMENT: Self = Self(20);
    /// YAML alias node (`*anchor`).
    pub const YAML_ALIAS: Self = Self(21);
    /// YAML merge key entry (`<<: ...`).
    pub const YAML_MERGE_KEY: Self = Self(22);
    /// YAML directive (`%YAML`, `%TAG`).
    pub const YAML_DIRECTIVE: Self = Self(23);

    /// Returns `true` for collection containers (`OBJECT`, `MAPPING`, `ARRAY`, `SEQUENCE`).
    #[inline]
    #[must_use]
    pub const fn is_collection(self) -> bool {
        matches!(
            self,
            Self::OBJECT | Self::MAPPING | Self::ARRAY | Self::SEQUENCE
        )
    }

    /// Returns `true` for key-value member/entry or sequence item wrappers.
    #[inline]
    #[must_use]
    pub const fn is_entry_or_item(self) -> bool {
        matches!(
            self,
            Self::MEMBER | Self::ENTRY | Self::ITEM | Self::YAML_MERGE_KEY
        )
    }
}

/// Leaf token kind tag stored on [`CstToken`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct TokenKind(pub u8);

impl TokenKind {
    /// End-of-file sentinel carrying trailing file trivia.
    pub const EOF: Self = Self(0);
    /// Structural delimiter or punctuation.
    pub const PUNCT: Self = Self(1);
    /// Identifier or markup name.
    pub const IDENT: Self = Self(2);
    /// Quoted string literal.
    pub const STRING: Self = Self(3);
    /// Numeric literal.
    pub const NUMBER: Self = Self(4);
    /// Boolean literal.
    pub const BOOL: Self = Self(5);
    /// Null literal.
    pub const NULL: Self = Self(6);
    /// Unquoted or block scalar token.
    pub const SCALAR: Self = Self(7);
    /// XML text payload token.
    pub const TEXT: Self = Self(8);
    /// XML CDATA token.
    pub const CDATA: Self = Self(9);
    /// XML processing instruction token.
    pub const PI: Self = Self(11);
    /// XML DOCTYPE token.
    pub const DOCTYPE: Self = Self(12);
    /// YAML anchor token.
    pub const ANCHOR: Self = Self(13);
    /// YAML alias token.
    pub const ALIAS: Self = Self(14);
    /// YAML tag token.
    pub const TAG: Self = Self(15);
    /// Format directive token.
    pub const DIRECTIVE: Self = Self(16);
    /// Significant indentation token.
    pub const INDENT: Self = Self(17);
    /// Significant newline token.
    pub const NEWLINE: Self = Self(18);
}

/// Capacity, index-space, or encoding error returned during CST construction or editing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CstLimitError {
    /// Source buffer exceeds 4 GiB (`u32::MAX`).
    SourceTooLarge,
    /// Token length exceeds [`crate::model::MAX_SCALAR_LEN`] (`2 GiB - 1`).
    TokenTooLarge,
    /// Synthetic edit arena exceeds 4 GiB (`u32::MAX`).
    SyntheticArenaTooLarge,
    /// Node count exceeds 31-bit [`ChildId`] node space.
    NodeLimitExceeded,
    /// Token count exceeds 31-bit [`ChildId`] token space.
    TokenLimitExceeded,
    /// Child slab length exceeds `u32::MAX`.
    ChildLimitExceeded,
    /// Trivia slab or overflow table exceeds `u32::MAX`.
    TriviaLimitExceeded,
    /// Invalid UTF-16 input (odd byte count or unpaired surrogate).
    InvalidUtf16,
    /// Invalid UTF-8 input.
    InvalidUtf8,
    /// Unbalanced [`CstBuilder`] node nesting.
    UnbalancedTree,
}

impl fmt::Display for CstLimitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::SourceTooLarge => "source buffer exceeds 4 GiB CST limit",
            Self::TokenTooLarge => "token span exceeds 2 GiB - 1 CST limit",
            Self::SyntheticArenaTooLarge => "synthetic arena exceeds 4 GiB CST limit",
            Self::NodeLimitExceeded => "CST node count exceeds index limit",
            Self::TokenLimitExceeded => "CST token count exceeds index limit",
            Self::ChildLimitExceeded => "CST child slab exceeds index limit",
            Self::TriviaLimitExceeded => "CST trivia slab exceeds index limit",
            Self::InvalidUtf16 => "invalid UTF-16 byte stream",
            Self::InvalidUtf8 => "invalid UTF-8 byte stream",
            Self::UnbalancedTree => "unbalanced CST builder node stack",
        })
    }
}

impl core::error::Error for CstLimitError {}
