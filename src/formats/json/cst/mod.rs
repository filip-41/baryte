//! Lossless JSON / JSONC / JSON5 Concrete Syntax Tree (CST) parser, tape projector, and
//! style-preserving edit driver.

#![forbid(unsafe_code)]

mod build;
mod edit;
mod format;
mod parse;

use alloc::format;
use alloc::vec::Vec;

use crate::model::cst::driver::CstEditDriver;
use crate::model::cst::helpers::format_quoted_string;
use crate::model::cst::layout::{DelimitedFlow, EditError, QuoteStyle};
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{CstTree, NodeId, TokenId, TriviaKind, TriviaPiece, token_flags};
use crate::model::cst::trivia::{
    detect_indent, extract_line_indent, is_multiline_interior, leading_indent_bytes,
};
use crate::model::cst::{FormatId, SyntaxKind, TokenKind};

pub use format::convert_cst_to_strict_json;
pub(crate) use parse::{decode_json_string_or_ident, is_valid_json5_ident};
pub use parse::{parse_json_cst, parse_json_cst_with_depth, project_json_tape};

/// JSON syntax dialect supported by the lossless CST parser and editor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum JsonDialect {
    /// Strict RFC 8259 JSON.
    Json,
    /// JSON with `//` and `/* ... */` comments and optional trailing commas.
    Jsonc,
    /// JSON5 superset with single-quoted strings, unquoted keys, hex integers, and extensions.
    Json5,
}

impl JsonDialect {
    /// Corresponding CST [`FormatId`].
    #[inline]
    #[must_use]
    pub const fn format_id(self) -> FormatId {
        match self {
            Self::Json => FormatId::Json,
            Self::Jsonc => FormatId::Jsonc,
            Self::Json5 => FormatId::Json5,
        }
    }

    /// Maps a [`FormatId`] back to [`JsonDialect`], returning `None` for non-JSON formats.
    #[inline]
    #[must_use]
    pub const fn from_format_id(id: FormatId) -> Option<Self> {
        match id {
            FormatId::Json => Some(Self::Json),
            FormatId::Jsonc => Some(Self::Jsonc),
            FormatId::Json5 => Some(Self::Json5),
            _ => None,
        }
    }

    #[inline]
    pub(crate) const fn allows_comments(self) -> bool {
        !matches!(self, Self::Json)
    }

    #[inline]
    pub(crate) const fn allows_trailing_comma(self) -> bool {
        !matches!(self, Self::Json)
    }
}

/// Object key spelling style detected from existing sibling members.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KeyStyle {
    /// Standard double-quoted key (`"key"`).
    Double,
    /// JSON5 single-quoted key (`'key'`).
    Single,
    /// JSON5 unquoted identifier key (`key`).
    Unquoted,
}

/// Returns the root value [`NodeId`] inside a JSON CST (`SyntaxKind::ROOT`'s value child).
#[must_use]
pub fn root_value_node(tree: &CstTree) -> Option<NodeId> {
    let root = tree.root();
    if tree.node(root)?.syntax_kind() == SyntaxKind::ROOT {
        tree.children_of(root).iter().find_map(|c| c.as_node())
    } else {
        Some(root)
    }
}

/// Returns the key [`TokenId`] of a `MEMBER` node.
#[must_use]
pub(crate) fn member_key_token(tree: &CstTree, member: NodeId) -> Option<TokenId> {
    let first = tree.children_of(member).first()?.as_token()?;
    matches!(
        tree.token(first)?.token_kind(),
        TokenKind::STRING | TokenKind::IDENT
    )
    .then_some(first)
}

/// Returns the value [`NodeId`] of a `MEMBER` or `ITEM` node.
#[must_use]
pub(crate) fn entry_value_node(tree: &CstTree, entry: NodeId) -> Option<NodeId> {
    tree.children_of(entry).iter().find_map(|c| c.as_node())
}

/// JSON / JSONC / JSON5 format adapter providing style detection, scalar/key formatting, and
/// CST editing support.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JsonCstAdapter {
    dialect: JsonDialect,
}

const JSON_DRIVER: JsonCstAdapter = JsonCstAdapter::new(JsonDialect::Json);
const JSONC_DRIVER: JsonCstAdapter = JsonCstAdapter::new(JsonDialect::Jsonc);
const JSON5_DRIVER: JsonCstAdapter = JsonCstAdapter::new(JsonDialect::Json5);

/// Returns the static [`CstEditDriver`] for `dialect`.
#[inline]
pub(crate) fn json_driver(dialect: JsonDialect) -> &'static dyn CstEditDriver {
    match dialect {
        JsonDialect::Json => &JSON_DRIVER,
        JsonDialect::Jsonc => &JSONC_DRIVER,
        JsonDialect::Json5 => &JSON5_DRIVER,
    }
}

impl JsonCstAdapter {
    /// Creates an adapter for `dialect`.
    #[inline]
    #[must_use]
    pub const fn new(dialect: JsonDialect) -> Self {
        Self { dialect }
    }

    /// Returns the adapter's [`JsonDialect`].
    #[inline]
    #[must_use]
    pub const fn dialect(self) -> JsonDialect {
        self.dialect
    }

    /// Formats an integer, inheriting JSON5 hex prefix and case when `existing` is hexadecimal.
    pub(crate) fn format_i64(self, value: i64, existing: Option<&[u8]>, out: &mut Vec<u8>) {
        if self.dialect == JsonDialect::Json5
            && value >= 0
            && let Some(raw) = existing
        {
            let body = raw
                .strip_prefix(b"+")
                .or_else(|| raw.strip_prefix(b"-"))
                .unwrap_or(raw);
            if let Some(hex) = body
                .strip_prefix(b"0x")
                .or_else(|| body.strip_prefix(b"0X"))
            {
                let pfx = if body.starts_with(b"0X") { "0X" } else { "0x" };
                let s = if hex.iter().any(|b| matches!(b, b'A'..=b'F')) {
                    format!("{pfx}{value:X}")
                } else {
                    format!("{pfx}{value:x}")
                };
                out.extend_from_slice(s.as_bytes());
                return;
            }
        }
        out.extend_from_slice(format!("{value}").as_bytes());
    }

    /// Formats a floating-point number, refusing `NaN`/`Infinity` in strict JSON and JSONC.
    pub(crate) fn format_f64(self, value: f64, out: &mut Vec<u8>) -> Result<(), EditError> {
        if !value.is_finite() {
            if self.dialect != JsonDialect::Json5 {
                return Err(EditError::UnspellableValue);
            }
            out.extend_from_slice(if value.is_nan() {
                b"NaN".as_slice()
            } else if value.is_sign_negative() {
                b"-Infinity"
            } else {
                b"Infinity"
            });
            return Ok(());
        }
        out.extend_from_slice(format!("{value}").as_bytes());
        Ok(())
    }

    /// Formats an object key using `style` (falling back to double quotes if unquoted is invalid).
    pub(crate) fn format_key_styled(self, key: &str, style: KeyStyle, out: &mut Vec<u8>) {
        if self.dialect == JsonDialect::Json5 {
            match style {
                KeyStyle::Unquoted if is_valid_json5_ident(key) => {
                    out.extend_from_slice(key.as_bytes());
                    return;
                }
                KeyStyle::Single => {
                    format_quoted_string(key, QuoteStyle::Single, out);
                    return;
                }
                _ => {}
            }
        }
        format_quoted_string(key, QuoteStyle::Double, out);
    }

    /// Validates that `raw` parses as a single valid value in `self.dialect`.
    pub(crate) fn validate_raw_value(self, raw: &str) -> Result<CstTree, EditError> {
        parse_json_cst(SourceBuf::from_utf8(raw.as_bytes().to_vec())?, self.dialect)
    }

    /// Validates a comment body for `self.dialect`.
    pub(crate) fn validate_comment(self, body: &str) -> Result<(), EditError> {
        if !self.dialect.allows_comments()
            || body
                .bytes()
                .any(|b| b < 0x20 && !matches!(b, b'\t' | b'\r' | b'\n'))
        {
            return Err(EditError::UnspellableValue);
        }
        Ok(())
    }

    /// Detects the colon separator trivia inside `cur` (e.g. `b" "` vs `b""`).
    #[must_use]
    pub(crate) fn detect_colon_space(tree: &CstTree, mut cur: NodeId) -> Vec<u8> {
        let orig = cur;
        while !cur.is_none() {
            if let Some(ws) = tree.children_of(cur).iter().find_map(|c| {
                let mn = c.as_node()?;
                (tree.node(mn)?.syntax_kind() == SyntaxKind::MEMBER).then_some(())?;
                let col = tree.children_of(mn).get(1)?.as_token()?;
                Some(leading_ws_bytes(tree, tree.trailing_trivia(col)))
            }) {
                return ws;
            }
            cur = tree.node(cur).map_or(NodeId::NONE, |n| NodeId(n.parent));
        }
        if is_multiline_interior(tree, orig) {
            b" ".to_vec()
        } else {
            Vec::new()
        }
    }

    /// Detects the single-line comma trailing spacing inside `cur` (`b" "` vs `b""`).
    #[must_use]
    pub(crate) fn detect_comma_space(tree: &CstTree, mut cur: NodeId) -> Vec<u8> {
        let orig = cur;
        while !cur.is_none() {
            if let Some(ws) = tree.children_of(cur).iter().find_map(|c| {
                let comma = DelimitedFlow::item_comma_token(tree, c.as_node()?)?;
                let tr = tree.trailing_trivia(comma);
                (!tr.iter().any(|p| p.kind() == TriviaKind::Newline))
                    .then(|| leading_ws_bytes(tree, tr))
            }) {
                return ws;
            }
            cur = tree.node(cur).map_or(NodeId::NONE, |n| NodeId(n.parent));
        }
        if !Self::detect_colon_space(tree, orig).is_empty() {
            b" ".to_vec()
        } else {
            Vec::new()
        }
    }

    /// Detects the dominant key spelling style of an object (for JSON5 inheritance).
    #[must_use]
    pub(crate) fn detect_key_style(self, tree: &CstTree, obj: NodeId) -> KeyStyle {
        if self.dialect != JsonDialect::Json5 {
            return KeyStyle::Double;
        }
        tree.children_of(obj)
            .iter()
            .rev()
            .find_map(|c| {
                let tok = tree.token(member_key_token(tree, c.as_node()?)?)?;
                Some(if tok.token_kind() == TokenKind::IDENT {
                    KeyStyle::Unquoted
                } else if tok.has_flag(token_flags::SINGLE_QUOTED) {
                    KeyStyle::Single
                } else {
                    KeyStyle::Double
                })
            })
            .unwrap_or(KeyStyle::Double)
    }

    /// Detects the dominant string quote style of siblings inside `container` (for JSON5).
    #[must_use]
    pub(crate) fn detect_value_quote_style(self, tree: &CstTree, container: NodeId) -> QuoteStyle {
        if self.dialect != JsonDialect::Json5 {
            return QuoteStyle::Double;
        }
        tree.children_of(container)
            .iter()
            .rev()
            .find_map(|c| {
                let tok = tree.token(tree.first_token(entry_value_node(tree, c.as_node()?)?)?)?;
                (tok.token_kind() == TokenKind::STRING).then_some(
                    if tok.has_flag(token_flags::SINGLE_QUOTED) {
                        QuoteStyle::Single
                    } else {
                        QuoteStyle::Double
                    },
                )
            })
            .unwrap_or(QuoteStyle::Double)
    }

    /// Detects child indentation for `container` (falling back to parent indent + indent step).
    #[must_use]
    pub(crate) fn detect_child_indent(tree: &CstTree, container: NodeId) -> Vec<u8> {
        detect_indent(tree, container).unwrap_or_else(|| {
            let mut base = container_base_indent(tree, container);
            base.extend_from_slice(&Self::detect_indent_step(tree, container));
            base
        })
    }

    /// Detects one indentation step (e.g. `b"  "`, `b"    "`, or `b"\t"`) from `node` or ancestors.
    #[must_use]
    pub(crate) fn detect_indent_step(tree: &CstTree, mut node: NodeId) -> Vec<u8> {
        while !node.is_none() {
            if let Some(ci) = detect_indent(tree, node) {
                let own = container_base_indent(tree, node);
                if let Some(step) = ci.strip_prefix(own.as_slice())
                    && !step.is_empty()
                {
                    return step.to_vec();
                }
                if !ci.is_empty() {
                    return ci;
                }
            }
            node = tree.node(node).map_or(NodeId::NONE, |n| NodeId(n.parent));
        }
        b"  ".to_vec()
    }
}

pub(super) fn container_base_indent(tree: &CstTree, container: NodeId) -> Vec<u8> {
    let own = leading_indent_bytes(tree, container);
    if !own.is_empty() {
        return own;
    }
    if let Some(close_tok) = tree
        .children_of(container)
        .last()
        .and_then(|c| c.as_token())
    {
        let close_ind = extract_line_indent(tree, tree.leading_trivia(close_tok));
        if !close_ind.is_empty() {
            return close_ind;
        }
    }
    if let Some(parent) = tree.node(container).map(|n| NodeId(n.parent))
        && tree
            .node(parent)
            .is_some_and(|p| p.syntax_kind().is_entry_or_item())
    {
        return leading_indent_bytes(tree, parent);
    }
    Vec::new()
}

fn leading_ws_bytes(tree: &CstTree, trivia: &[TriviaPiece]) -> Vec<u8> {
    trivia
        .iter()
        .take_while(|p| p.kind().is_horizontal_ws())
        .flat_map(|&p| tree.trivia_bytes(p).iter().copied())
        .collect()
}
