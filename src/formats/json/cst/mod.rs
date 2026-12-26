//! Lossless JSON / JSONC / JSON5 Concrete Syntax Tree (CST) parser, tape projector, and
//! style-preserving edit driver.

#![forbid(unsafe_code)]

mod build;
mod edit;
mod format;
mod parse;

use alloc::vec::Vec;

use crate::model::cst::driver::CstEditDriver;
use crate::model::cst::helpers::{detect_indent_step_in, has_nl};
use crate::model::cst::layout::{DelimitedFlow, EditError, QuoteStyle};
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{
    ChildId, CstToken, CstTree, NodeId, TokenId, TriviaPiece, token_flags as TF,
};
use crate::model::cst::trivia::{
    detect_indent, extract_line_indent, is_multiline_interior, leading_indent_bytes,
};
use crate::model::cst::{FormatId, SyntaxKind as SK, TokenKind as TK};

pub(crate) use format::convert_cst_to_strict_json;
pub(crate) use parse::decode_json_string_or_ident;
pub(crate) use parse::parse_json_cst_with_depth;
pub use parse::{parse_json_cst, project_json_tape};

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

macro_rules! json_helpers {
    ($($(#[$m:meta])* $vis:vis fn $name:ident($($a:ident : $t:ty),*) -> $r:ty = $b:expr;)*) => {$(
        $(#[$m])* #[inline] $vis fn $name($($a: $t),*) -> $r { $b }
    )*};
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
    Double,
    Single,
    Unquoted,
}

json_helpers!(
    /// Returns the root value [`NodeId`] inside a JSON CST (`SyntaxKind::ROOT`'s value child).
    #[doc(hidden)]
    #[must_use] pub fn root_value_node(tree: &CstTree) -> Option<NodeId> = { let r = tree.root(); if tree.is_kind(r, SK::ROOT) { tree.children_of(r).iter().find_map(|c| c.as_node()) } else { tree.node(r).map(|_| r) } };
    #[must_use] pub(crate) fn member_key_token(tree: &CstTree, member: NodeId) -> Option<TokenId> = tree.child_tok(member, 0).filter(|&t| matches!(tree.token_kind_of(t), Some(TK::STRING | TK::IDENT)));
    #[must_use] pub(crate) fn entry_value_node(tree: &CstTree, entry: NodeId) -> Option<NodeId> = tree.children_of(entry).iter().find_map(|c| c.as_node());
    pub(crate) fn json_driver(dialect: JsonDialect) -> &'static dyn CstEditDriver = match dialect { JsonDialect::Json => &JSON_DRIVER, JsonDialect::Jsonc => &JSONC_DRIVER, JsonDialect::Json5 => &JSON5_DRIVER };
    pub(super) fn token_key_style(tok: &CstToken) -> KeyStyle = if tok.token_kind() == TK::IDENT { KeyStyle::Unquoted } else if tok.has_flag(TF::SINGLE_QUOTED) { KeyStyle::Single } else { KeyStyle::Double };
    fn leading_ws_bytes(tree: &CstTree, trivia: &[TriviaPiece]) -> Vec<u8> = trivia.iter().take_while(|p| p.kind().is_horizontal_ws()).flat_map(|&p| tree.trivia_bytes(p).iter().copied()).collect();
);

/// JSON / JSONC / JSON5 format adapter providing style detection, scalar/key formatting, and
/// CST editing support.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct JsonCstAdapter {
    dialect: JsonDialect,
}

const JSON_DRIVER: JsonCstAdapter = JsonCstAdapter::new(JsonDialect::Json);
const JSONC_DRIVER: JsonCstAdapter = JsonCstAdapter::new(JsonDialect::Jsonc);
const JSON5_DRIVER: JsonCstAdapter = JsonCstAdapter::new(JsonDialect::Json5);

impl JsonCstAdapter {
    /// Creates an adapter for `dialect`.
    #[inline]
    #[must_use]
    pub(crate) const fn new(dialect: JsonDialect) -> Self {
        Self { dialect }
    }

    /// Returns the adapter's [`JsonDialect`].
    #[inline]
    #[must_use]
    pub(crate) const fn dialect(self) -> JsonDialect {
        self.dialect
    }

    pub(crate) fn validate_raw_value(self, raw: &str) -> Result<CstTree, EditError> {
        parse_json_cst(SourceBuf::from_utf8(raw.as_bytes().to_vec())?, self.dialect)
    }

    json_helpers!(
        #[must_use] pub(crate) fn detect_child_indent(tree: &CstTree, container: NodeId) -> Vec<u8> = detect_indent(tree, container).unwrap_or_else(|| { let mut b = container_base_indent(tree, container); b.extend_from_slice(&Self::detect_indent_step(tree, container)); b });
        #[must_use] pub(crate) fn detect_indent_step(tree: &CstTree, node: NodeId) -> Vec<u8> = detect_indent_step_in(tree, node, |_, _| true, container_base_indent);
    );

    #[must_use]
    pub(crate) fn detect_colon_space(tree: &CstTree, cur: NodeId) -> Vec<u8> {
        find_ancestor_ws(tree, cur, |t, c| {
            let mn = c.as_node().filter(|&n| t.is_kind(n, SK::MEMBER))?;
            Some(leading_ws_bytes(t, t.trailing_trivia(t.child_tok(mn, 1)?)))
        })
        .unwrap_or_else(|| {
            if is_multiline_interior(tree, cur) {
                b" ".to_vec()
            } else {
                Vec::new()
            }
        })
    }

    #[must_use]
    pub(crate) fn detect_comma_space(tree: &CstTree, cur: NodeId) -> Vec<u8> {
        find_ancestor_ws(tree, cur, |t, c| {
            let tr = t.trailing_trivia(DelimitedFlow::item_comma_token(t, c.as_node()?)?);
            (!has_nl(tr)).then(|| leading_ws_bytes(t, tr))
        })
        .unwrap_or_else(|| {
            if !Self::detect_colon_space(tree, cur).is_empty() {
                b" ".to_vec()
            } else {
                Vec::new()
            }
        })
    }

    #[must_use]
    pub(crate) fn detect_key_style(self, tree: &CstTree, obj: NodeId) -> KeyStyle {
        if self.dialect != JsonDialect::Json5 {
            return KeyStyle::Double;
        }
        tree.children_of(obj)
            .iter()
            .rev()
            .find_map(|c| {
                Some(token_key_style(
                    tree.token(member_key_token(tree, c.as_node()?)?)?,
                ))
            })
            .unwrap_or(KeyStyle::Double)
    }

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
                (tok.token_kind() == TK::STRING).then_some(if tok.has_flag(TF::SINGLE_QUOTED) {
                    QuoteStyle::Single
                } else {
                    QuoteStyle::Double
                })
            })
            .unwrap_or(QuoteStyle::Double)
    }
}

pub(super) fn container_base_indent(tree: &CstTree, container: NodeId) -> Vec<u8> {
    let own = leading_indent_bytes(tree, container);
    if !own.is_empty() {
        return own;
    }
    if let Some(ct) = tree.last_child_token(container) {
        let close_ind = extract_line_indent(tree, tree.leading_trivia(ct));
        if !close_ind.is_empty() {
            return close_ind;
        }
    }
    let parent = tree.parent_of(container);
    if tree.kind_of(parent).is_some_and(SK::is_entry_or_item) {
        return leading_indent_bytes(tree, parent);
    }
    Vec::new()
}

fn find_ancestor_ws(
    tree: &CstTree,
    mut cur: NodeId,
    mut f: impl FnMut(&CstTree, ChildId) -> Option<Vec<u8>>,
) -> Option<Vec<u8>> {
    while !cur.is_none() {
        if let Some(ws) = tree.children_of(cur).iter().find_map(|&c| f(tree, c)) {
            return Some(ws);
        }
        cur = tree.parent_of(cur);
    }
    None
}
