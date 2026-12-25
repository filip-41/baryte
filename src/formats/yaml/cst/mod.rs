//! Lossless YAML 1.2 Concrete Syntax Tree (CST) parser, Core Schema scalar codec,
//! `TreeTape`/`TreeFacts` projector, and byte-preserving edit driver.

#![forbid(unsafe_code)]

mod anchors;
mod build;
mod edit;
mod facts;
mod format;
mod parse;
mod project;
mod scalar;

use alloc::vec::Vec;

use crate::model::cst::driver::CstEditDriver;
use crate::model::cst::layout::{BlockIndentInfo, EditError, IndentedBlock};
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{
    ChildId, CstToken, CstTree, NodeId, TokenId, TriviaKind, TriviaPiece, node_flags, token_flags,
};
use crate::model::cst::trivia::{detect_indent, leading_indent_bytes};
use crate::model::cst::{SyntaxKind, TokenKind};

pub use format::convert_yaml_to_json;
pub use parse::{parse_yaml_cst, parse_yaml_cst_with_depth};
pub use project::{
    DuplicateKeyPolicy, YamlProjectionLimits, project_yaml_document_tape,
    project_yaml_document_tape_with_limits, project_yaml_tape, project_yaml_tape_with_policy,
};
pub use scalar::{
    DecodedBlockScalar, QuotingPolicy, YamlScalarStyle, decode_block_scalar, decode_double_quoted,
    decode_single_quoted, format_yaml_string, needs_quoting,
};

/// YAML 1.2 format adapter providing `Yaml11Safe` quoting, style inheritance, and
/// byte-preserving CST editing support.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct YamlCstAdapter {
    quoting: QuotingPolicy,
}

const YAML_DRIVER: YamlCstAdapter = YamlCstAdapter::new(QuotingPolicy::Yaml11Safe);

#[inline]
pub(crate) fn yaml_driver() -> &'static dyn CstEditDriver {
    &YAML_DRIVER
}

impl Default for YamlCstAdapter {
    #[inline]
    fn default() -> Self {
        Self::new(QuotingPolicy::Yaml11Safe)
    }
}

impl YamlCstAdapter {
    /// Creates a YAML CST adapter with the specified string [`QuotingPolicy`].
    #[inline]
    #[must_use]
    pub const fn new(quoting: QuotingPolicy) -> Self {
        Self { quoting }
    }

    /// Returns this adapter's string [`QuotingPolicy`].
    #[inline]
    #[must_use]
    pub const fn quoting_policy(self) -> QuotingPolicy {
        self.quoting
    }

    /// Parses and validates `raw` as a single YAML 1.2 document.
    pub(crate) fn validate_raw_value(self, raw: &str) -> Result<CstTree, EditError> {
        let tree = parse_yaml_cst(SourceBuf::from_utf8(raw.as_bytes().to_vec())?)?;
        if document_nodes(&tree).len() != 1 {
            return Err(EditError::SyntaxError);
        }
        Ok(tree)
    }

    /// Validates a YAML `#` comment line body.
    pub(crate) fn validate_comment_body(body: &str) -> Result<(), EditError> {
        if body
            .bytes()
            .any(|b| b < 0x20 && !matches!(b, b'\t' | b'\r' | b'\n'))
        {
            return Err(EditError::UnspellableValue);
        }
        Ok(())
    }

    /// Validates a YAML anchor name (without leading `&`).
    pub(crate) fn validate_anchor_name(name: &str) -> Result<(), EditError> {
        if name.is_empty() || !name.bytes().all(is_anchor_byte) {
            return Err(EditError::BadName);
        }
        Ok(())
    }

    /// Validates a YAML tag token (`!local`, `!!str`, `!h!s`, `!<uri>`).
    pub(crate) fn validate_tag(tag: &str) -> Result<(), EditError> {
        let rest = tag.strip_prefix('!').ok_or(EditError::BadName)?;
        if let Some(inner) = rest.strip_prefix('<') {
            let uri = inner.strip_suffix('>').ok_or(EditError::BadName)?;
            if uri.is_empty()
                || uri
                    .bytes()
                    .any(|b| b <= 0x20 || b == 0x7F || matches!(b, b'<' | b'>'))
            {
                return Err(EditError::BadName);
            }
            return Ok(());
        }
        if rest
            .bytes()
            .any(|b| b <= 0x20 || b == 0x7F || is_flow_indicator(b))
        {
            return Err(EditError::BadName);
        }
        Ok(())
    }

    /// Detects one indentation step (defaulting to 2 spaces) from `node` or its ancestors.
    #[must_use]
    pub(crate) fn detect_indent_step(tree: &CstTree, mut node: NodeId) -> usize {
        while let Some(n) = tree.node(node) {
            if !n.has_flag(node_flags::FLOW) && n.syntax_kind().is_collection() {
                let own = IndentedBlock::detect_indent_info(tree, node).indent_col as usize;
                for &c in tree.children_of(node) {
                    if let Some(val) = c.as_node().and_then(|e| entry_value_node(tree, e))
                        && is_block_container(tree, val)
                    {
                        let child_col =
                            IndentedBlock::detect_indent_info(tree, val).indent_col as usize;
                        if child_col > own {
                            return child_col - own;
                        }
                    }
                }
                if let Some(ci) = detect_indent(tree, node)
                    && ci.len() > own
                {
                    return ci.len() - own;
                }
            }
            node = NodeId(n.parent);
        }
        2
    }
}

/// Packs YAML block indent `indent_col` and `seq_indent_offset` into a `CstNode::meta` value.
#[inline]
#[must_use]
pub(crate) const fn pack_yaml_meta(indent_col: u16, seq_indent_offset: u16) -> u32 {
    BlockIndentInfo::pack(indent_col, seq_indent_offset)
}

#[inline]
#[must_use]
pub(crate) const fn is_anchor_byte(b: u8) -> bool {
    b > 0x20 && b != 0x7F && !matches!(b, b',' | b'[' | b']' | b'{' | b'}')
}

#[inline]
#[must_use]
pub(crate) const fn is_flow_indicator(b: u8) -> bool {
    matches!(b, b',' | b'[' | b']' | b'{' | b'}')
}

/// Returns all [`SyntaxKind::YAML_DOCUMENT`] child nodes inside a YAML stream CST.
#[must_use]
pub fn document_nodes(tree: &CstTree) -> Vec<NodeId> {
    let root = tree.root();
    if tree
        .node(root)
        .is_some_and(|n| n.syntax_kind() == SyntaxKind::ROOT)
    {
        tree.children_of(root)
            .iter()
            .filter_map(|c| {
                let nid = c.as_node()?;
                (tree.node(nid)?.syntax_kind() == SyntaxKind::YAML_DOCUMENT).then_some(nid)
            })
            .collect()
    } else {
        Vec::new()
    }
}

/// Returns the root value [`NodeId`] of a [`SyntaxKind::YAML_DOCUMENT`] node.
#[must_use]
pub(crate) fn document_value_node(tree: &CstTree, doc: NodeId) -> Option<NodeId> {
    tree.children_of(doc).iter().find_map(|c| {
        let nid = c.as_node()?;
        matches!(
            tree.node(nid)?.syntax_kind(),
            SyntaxKind::MAPPING
                | SyntaxKind::SEQUENCE
                | SyntaxKind::SCALAR
                | SyntaxKind::YAML_ALIAS
        )
        .then_some(nid)
    })
}

/// Returns the root value [`NodeId`] of the first document in a YAML CST.
#[must_use]
pub fn root_value_node(tree: &CstTree) -> Option<NodeId> {
    let root = tree.root();
    match tree.node(root)?.syntax_kind() {
        SyntaxKind::ROOT => document_value_node(tree, document_nodes(tree).into_iter().next()?),
        SyntaxKind::YAML_DOCUMENT => document_value_node(tree, root),
        _ => Some(root),
    }
}

/// Returns `true` if `nid` is a flow-style YAML collection (`{...}` or `[...]`).
#[inline]
#[must_use]
pub(crate) fn is_flow_container(tree: &CstTree, nid: NodeId) -> bool {
    tree.node(nid)
        .is_some_and(|n| n.syntax_kind().is_collection() && n.has_flag(node_flags::FLOW))
}

/// Returns `true` if `nid` is a block-style YAML collection.
#[inline]
#[must_use]
pub(crate) fn is_block_container(tree: &CstTree, nid: NodeId) -> bool {
    tree.node(nid)
        .is_some_and(|n| n.syntax_kind().is_collection() && !n.has_flag(node_flags::FLOW))
}

#[must_use]
pub(crate) fn is_delimited_flow_container(tree: &CstTree, nid: NodeId) -> bool {
    is_flow_container(tree, nid)
        && tree
            .children_of(nid)
            .last()
            .and_then(|c| c.as_token())
            .is_some_and(|t| matches!(tree.token_bytes(t), b"}" | b"]"))
}

#[must_use]
pub(crate) fn flow_open_punct_index(tree: &CstTree, container: NodeId) -> Option<usize> {
    tree.children_of(container).iter().position(|c| {
        c.as_token()
            .is_some_and(|t| matches!(tree.token_bytes(t), b"{" | b"["))
    })
}

/// Returns the key child [`NodeId`] of a mapping `ENTRY` or `YAML_MERGE_KEY`.
#[must_use]
pub(crate) fn entry_key_node(tree: &CstTree, entry: NodeId) -> Option<NodeId> {
    matches!(
        tree.node(entry)?.syntax_kind(),
        SyntaxKind::ENTRY | SyntaxKind::YAML_MERGE_KEY
    )
    .then(|| tree.children_of(entry).iter().find_map(|c| c.as_node()))
    .flatten()
}

/// Returns the value child [`NodeId`] of a mapping `ENTRY`/`YAML_MERGE_KEY` or sequence `ITEM`.
#[must_use]
pub(crate) fn entry_value_node(tree: &CstTree, entry: NodeId) -> Option<NodeId> {
    let mut nodes = tree.children_of(entry).iter().filter_map(|c| c.as_node());
    match tree.node(entry)?.syntax_kind() {
        SyntaxKind::ITEM => nodes.next(),
        SyntaxKind::ENTRY | SyntaxKind::YAML_MERGE_KEY => nodes.nth(1),
        _ => None,
    }
}

#[must_use]
pub(crate) fn entry_colon_token(tree: &CstTree, entry: NodeId) -> Option<TokenId> {
    tree.children_of(entry).iter().find_map(|c| {
        let tid = c.as_token()?;
        (tree.token(tid)?.token_kind() == TokenKind::PUNCT && tree.token_bytes(tid) == b":")
            .then_some(tid)
    })
}

#[must_use]
pub(crate) fn item_dash_token(tree: &CstTree, item: NodeId) -> Option<TokenId> {
    tree.children_of(item).first()?.as_token().filter(|&tid| {
        tree.token(tid)
            .is_some_and(|t| t.token_kind() == TokenKind::PUNCT && tree.token_bytes(tid) == b"-")
    })
}

/// Returns the anchor [`TokenId`] (`&name`) directly attached to `node`, if any.
#[must_use]
pub(crate) fn node_anchor_token(tree: &CstTree, node: NodeId) -> Option<TokenId> {
    tree.children_of(node).iter().find_map(|c| {
        c.as_token().filter(|&t| {
            tree.token(t)
                .is_some_and(|tok| tok.token_kind() == TokenKind::ANCHOR)
        })
    })
}

/// Returns the tag [`TokenId`] (`!tag`) directly attached to `node`, if any.
#[must_use]
pub(crate) fn node_tag_token(tree: &CstTree, node: NodeId) -> Option<TokenId> {
    tree.children_of(node).iter().find_map(|c| {
        c.as_token().filter(|&t| {
            tree.token(t)
                .is_some_and(|tok| tok.token_kind() == TokenKind::TAG)
        })
    })
}

#[must_use]
pub(crate) fn scalar_payload_token(tree: &CstTree, scalar: NodeId) -> Option<(usize, TokenId)> {
    tree.children_of(scalar)
        .iter()
        .enumerate()
        .find_map(|(i, c)| {
            let tid = c.as_token()?;
            (!matches!(
                tree.token(tid)?.token_kind(),
                TokenKind::ANCHOR | TokenKind::TAG
            ))
            .then_some((i, tid))
        })
}

#[must_use]
pub(crate) fn detect_token_style(tok: &CstToken, bytes: Option<&[u8]>) -> Option<YamlScalarStyle> {
    if tok.has_flag(token_flags::SINGLE_QUOTED) {
        Some(YamlScalarStyle::Single)
    } else if tok.has_flag(token_flags::DOUBLE_QUOTED) {
        Some(YamlScalarStyle::Double)
    } else if tok.has_flag(token_flags::BLOCK_SCALAR) {
        Some(if bytes.is_some_and(|b| b.starts_with(b">")) {
            YamlScalarStyle::Folded
        } else {
            YamlScalarStyle::Literal
        })
    } else if tok.token_kind() == TokenKind::NULL && bytes.is_some_and(<[u8]>::is_empty) {
        None
    } else {
        Some(YamlScalarStyle::Plain)
    }
}

#[must_use]
pub(crate) fn node_decorations(tree: &CstTree, node: NodeId) -> Vec<TokenId> {
    tree.children_of(node)
        .iter()
        .filter_map(|c| {
            let t = c.as_token()?;
            matches!(
                tree.token(t)?.token_kind(),
                TokenKind::ANCHOR | TokenKind::TAG
            )
            .then_some(t)
        })
        .collect()
}

/// Extracts same-line trailing trivia (up to the first newline) from `tid` if it contains any
/// comment piece.
#[must_use]
pub(crate) fn extract_same_line_comments(tree: &CstTree, tid: TokenId) -> Vec<TriviaPiece> {
    let tr = tree.trailing_trivia(tid);
    let np = tr
        .iter()
        .position(|p| p.kind() == TriviaKind::Newline)
        .unwrap_or(tr.len());
    if tr[..np].iter().any(|p| p.kind().is_comment()) {
        tr[..np].to_vec()
    } else {
        Vec::new()
    }
}

#[must_use]
pub(crate) fn is_compact_in_seq_item(tree: &CstTree, container: NodeId) -> bool {
    if !is_block_container(tree, container) {
        return false;
    }
    let Some(parent) = tree.node(container).map(|n| NodeId(n.parent)) else {
        return false;
    };
    let Some(dash) = tree
        .node(parent)
        .filter(|p| p.syntax_kind() == SyntaxKind::ITEM)
        .and_then(|_| item_dash_token(tree, parent))
    else {
        return false;
    };
    !tree
        .trailing_trivia(dash)
        .iter()
        .any(|p| p.kind() == TriviaKind::Newline)
        && tree.first_token(container).is_some_and(|ft| {
            !tree
                .leading_trivia(ft)
                .iter()
                .any(|p| p.kind() == TriviaKind::Newline)
        })
}

#[must_use]
pub(crate) fn node_base_indent_col(tree: &CstTree, mut node: NodeId) -> usize {
    while let Some(n) = tree.node(node) {
        if is_block_container(tree, node) {
            return IndentedBlock::detect_indent_info(tree, node).indent_col as usize;
        }
        let ind = leading_indent_bytes(tree, node);
        if !ind.is_empty() {
            return ind.len();
        }
        node = NodeId(n.parent);
    }
    0
}

#[must_use]
pub(crate) fn subtree_has_comments(
    tree: &CstTree,
    root: NodeId,
    include_outer_leading: bool,
) -> bool {
    let Ok(start) = ChildId::node(root) else {
        return false;
    };
    let (first_tok, last_tok) = (tree.first_token(root), tree.last_token(root));
    let mut stack = alloc::vec![start];
    while let Some(cur) = stack.pop() {
        if let Some(nid) = cur.as_node() {
            stack.extend(tree.children_of(nid).iter().rev().copied());
        } else if let Some(tid) = cur.as_token()
            && (((include_outer_leading || Some(tid) != first_tok)
                && tree
                    .leading_trivia(tid)
                    .iter()
                    .any(|p| p.kind().is_comment()))
                || (Some(tid) != last_tok
                    && tree
                        .trailing_trivia(tid)
                        .iter()
                        .any(|p| p.kind().is_comment()))
                || (tree
                    .token(tid)
                    .is_some_and(|t| t.has_flag(token_flags::BLOCK_SCALAR))
                    && decode_block_scalar(tree.token_bytes(tid), 0)
                        .ok()
                        .and_then(|d| d.header_comment)
                        .is_some()))
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::cst::driver::{
        EditStep, FactEdit, FactSelector, InsertSpec, Position, ValueSpec,
    };
    use crate::model::cst::source::{SourceBuf, SourceEncoding};
    use crate::model::cst::trivia::CommentPolicy;
    use crate::model::{NodeKind, NodeRole};

    #[test]
    fn yaml_lib_roundtrip_scalars_and_aliases() {
        let raw = b"%YAML 1.2\n---\n# banner\nbase: &b\n  k: 0x10\n  s: 'it''s'\nderived:\n  <<: *b\n  k: 99\n  lit: |-\n    line1\n    line2\n";
        let tree = parse_yaml_cst(SourceBuf::from_utf8(raw.to_vec()).unwrap()).unwrap();
        assert_eq!(tree.render(), raw);
        let (tape, facts, prov) = project_yaml_tape(&tree).unwrap();
        assert_eq!(tape.nodes().len(), prov.len());
        let facts = facts.expect("facts present");
        assert!(
            facts
                .mask()
                .contains(crate::model::facts::FactMask::YAML_ANCHOR)
        );
        assert!(
            facts
                .mask()
                .contains(crate::model::facts::FactMask::COMMENT)
        );
        assert!(
            tape.nodes()
                .iter()
                .any(|n| n.kind() == Some(NodeKind::Number) && n.role() == Some(NodeRole::Value))
        );
    }

    #[test]
    fn yaml_lib_driver_edits_delta_indent_and_utf16() {
        let src = "top:\n  src:\n    # move me\n    entry:\n      val: |2\n        hello\n        world\n    keep: 1\ndst:\n  x: 2\n";
        let driver = yaml_driver();
        let enc = SourceEncoding::Utf16Le { has_bom: true };
        let utf16 = SourceBuf::encode_from_utf8(src.as_bytes(), enc).unwrap();
        let mut tree = driver
            .parse(SourceBuf::from_encoded(&utf16, enc).unwrap())
            .unwrap();
        assert_eq!(tree.render(), src.as_bytes());

        let root = driver.root_value_node(&tree).unwrap();
        let top = driver
            .resolve_step(&mut tree, root, EditStep::Key("top"))
            .unwrap();
        let src_map = driver
            .resolve_step(&mut tree, top, EditStep::Key("src"))
            .unwrap();
        let entry_val = driver
            .resolve_step(&mut tree, src_map, EditStep::Key("entry"))
            .unwrap();
        let dst_map = driver
            .resolve_step(&mut tree, root, EditStep::Key("dst"))
            .unwrap();
        driver
            .move_node(
                &mut tree,
                ChildId::node(entry_val).unwrap(),
                ChildId::node(dst_map).unwrap(),
                Position::Last,
                CommentPolicy::PreserveDetached,
            )
            .unwrap();
        let rendered = alloc::string::String::from_utf8(tree.render()).unwrap();
        assert!(
            rendered.contains("  # move me\n  entry:\n    val: |2\n      hello\n      world\n"),
            "{rendered}"
        );

        let dst_now = driver
            .resolve_step(&mut tree, root, EditStep::Key("dst"))
            .unwrap();
        driver
            .insert(
                &mut tree,
                ChildId::node(dst_now).unwrap(),
                Position::Last,
                InsertSpec::Member {
                    key: "flag".into(),
                    value: ValueSpec::String("yes".into()),
                },
            )
            .unwrap();
        let flag = driver
            .resolve_step(&mut tree, dst_now, EditStep::Key("flag"))
            .unwrap();
        driver
            .set_fact(
                &mut tree,
                ChildId::node(flag).unwrap(),
                FactEdit::YamlTag("!!str".into()),
            )
            .unwrap();
        driver
            .delete_fact(
                &mut tree,
                ChildId::node(flag).unwrap(),
                FactSelector::YamlTag,
            )
            .unwrap();
        assert!(
            alloc::string::String::from_utf8(tree.render())
                .unwrap()
                .contains("flag: \"yes\"")
        );
    }
}
