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

use alloc::{vec, vec::Vec};

use crate::model::cst::driver::CstEditDriver;
use crate::model::cst::editor::BatchEditor as Ed;
use crate::model::cst::helpers::{ends_with_nl_byte, has_comment, has_nl, pop_trailing_hws};
use crate::model::cst::layout::{
    BlockIndentInfo, DelimitedFlow as DF, EditError as EE, IndentedBlock as IB,
};
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{
    ChildId, CstToken, CstTree, NodeId, TokenId, TriviaKind as TrK, TriviaPiece as Tp,
    node_flags as NF, token_flags as TF,
};
use crate::model::cst::trivia::{detect_indent, leading_indent_bytes};
use crate::model::cst::{SyntaxKind as SK, TokenKind as TK};

pub use format::convert_yaml_to_json;
pub use parse::{
    parse_yaml_cst, parse_yaml_cst_with_depth, validate_yaml, validate_yaml_with_depth,
};
pub use project::{
    DuplicateKeyPolicy, YamlProjectionLimits, for_each_yaml_doc_tape, parse_yaml_to_tape,
    parse_yaml_to_tape_with_depth, project_yaml_document_tape,
    project_yaml_document_tape_with_limits, project_yaml_tape, project_yaml_tape_with_policy,
};
pub use scalar::QuotingPolicy;
#[doc(hidden)]
pub use scalar::{
    DecodedBlockScalar, YamlScalarStyle, decode_block_scalar, decode_double_quoted,
    decode_single_quoted, format_yaml_string, needs_quoting,
};

/// YAML 1.2 format adapter providing `Yaml11Safe` quoting, style inheritance, and
/// byte-preserving CST editing support.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct YamlCstAdapter {
    quoting: QuotingPolicy,
}

const YAML_DRIVER: YamlCstAdapter = YamlCstAdapter::new(QuotingPolicy::Yaml11Safe);

#[inline]
pub(crate) fn yaml_driver() -> &'static dyn CstEditDriver {
    &YAML_DRIVER
}

#[inline]
pub(super) fn token_total_bytes(tree: &CstTree, tid: TokenId) -> usize {
    tree.token_bytes(tid).len()
        + tree
            .leading_trivia(tid)
            .iter()
            .chain(tree.trailing_trivia(tid))
            .map(|p| tree.trivia_bytes(*p).len())
            .sum::<usize>()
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
    pub(crate) const fn new(quoting: QuotingPolicy) -> Self {
        Self { quoting }
    }

    /// Returns this adapter's string [`QuotingPolicy`].
    #[inline]
    #[must_use]
    pub(crate) const fn quoting_policy(self) -> QuotingPolicy {
        self.quoting
    }

    pub(crate) fn validate_raw_value(self, raw: &str) -> Result<CstTree, EE> {
        let tree = parse_yaml_cst(SourceBuf::from_utf8(raw.as_bytes().to_vec())?)?;
        (document_nodes(&tree).len() == 1)
            .then_some(tree)
            .ok_or(EE::SyntaxError)
    }

    pub(crate) fn validate_anchor_name(name: &str) -> Result<(), EE> {
        (!name.is_empty() && name.chars().all(is_yaml_anchor_char))
            .then_some(())
            .ok_or(EE::BadName)
    }

    pub(crate) fn validate_tag(tag: &str) -> Result<(), EE> {
        let rest = tag.strip_prefix('!').ok_or(EE::BadName)?;
        let ok = if let Some(inner) = rest.strip_prefix('<') {
            inner.strip_suffix('>').is_some_and(|u| {
                !u.is_empty()
                    && !u
                        .bytes()
                        .any(|b| b <= 0x20 || b == 0x7F || matches!(b, b'<' | b'>'))
            })
        } else {
            !rest
                .bytes()
                .any(|b| b <= 0x20 || b == 0x7F || is_flow_indicator(b))
        };
        ok.then_some(()).ok_or(EE::BadName)
    }

    #[must_use]
    pub(crate) fn detect_indent_step(tree: &CstTree, mut node: NodeId) -> usize {
        while let Some(n) = tree.node(node) {
            if !n.has_flag(NF::FLOW) && n.syntax_kind().is_collection() {
                let own = block_indent_col(tree, node);
                for &c in tree.children_of(node) {
                    if let Some(val) = c.as_node().and_then(|e| entry_value_node(tree, e))
                        && is_block_container(tree, val)
                    {
                        let child_col = block_indent_col(tree, val);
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

#[inline]
pub(crate) const fn is_nl(b: u8) -> bool {
    matches!(b, b'\n' | b'\r')
}
#[inline]
pub(crate) const fn is_hws(b: u8) -> bool {
    matches!(b, b' ' | b'\t')
}
#[inline]
pub(crate) fn has_nl_byte(b: &[u8]) -> bool {
    b.iter().any(|&c| is_nl(c))
}
#[inline]
pub(crate) fn count_leading_spaces(b: &[u8]) -> usize {
    b.iter().take_while(|&&c| c == b' ').count()
}
pub(crate) const fn pack_yaml_meta(indent_col: u16, seq_indent_offset: u16) -> u32 {
    BlockIndentInfo::pack(indent_col, seq_indent_offset)
}
pub(crate) fn pack_container_meta(kind: SK, col: usize, step: usize) -> u32 {
    let s = if kind == SK::SEQUENCE { step } else { 0 };
    pack_yaml_meta(
        col.min(u16::MAX as usize) as u16,
        s.min(u16::MAX as usize) as u16,
    )
}
pub(crate) fn block_indent_col(tree: &CstTree, nid: NodeId) -> usize {
    IB::detect_indent_info(tree, nid).indent_col as usize
}
#[inline]
pub(crate) const fn is_anchor_byte(b: u8) -> bool {
    b > 0x20 && b < 0x7F && !is_flow_indicator(b)
}
#[inline]
pub(crate) const fn is_yaml_anchor_char(c: char) -> bool {
    let cp = c as u32;
    !matches!(c, ' ' | '\t' | '\r' | '\n' | ',' | '[' | ']' | '{' | '}')
        && matches!(
            cp,
            0x21..=0x7E | 0xA1..=0xD7FF | 0xE000..=0xFFFD | 0x1_0000..=0x10_FFFF
        )
        && !matches!(cp, 0x2028 | 0x2029 | 0xFEFF)
}
#[inline]
pub(crate) const fn is_flow_indicator(b: u8) -> bool {
    matches!(b, b',' | b'[' | b']' | b'{' | b'}')
}
pub(crate) fn is_punct(tree: &CstTree, tid: TokenId, bytes: &[u8]) -> bool {
    tree.is_tok_kind(tid, TK::PUNCT) && tree.token_bytes(tid) == bytes
}
pub(crate) fn child_slot(tree: &CstTree, parent: NodeId, nid: NodeId) -> Option<usize> {
    tree.children_of(parent)
        .iter()
        .position(|&c| c == ChildId(nid.0))
}
pub(crate) fn entry_nodes(tree: &CstTree, nid: NodeId) -> Vec<NodeId> {
    DF::item_indices(tree, nid)
        .into_iter()
        .filter_map(|i| tree.child_node(nid, i))
        .collect()
}
pub(crate) fn anchor_bytes(tree: &CstTree, nid: NodeId) -> Option<&[u8]> {
    let raw = tree.token_bytes(node_anchor_token(tree, nid)?);
    Some(raw.strip_prefix(b"&").unwrap_or(raw))
}
pub(crate) fn alias_bytes(tree: &CstTree, nid: NodeId) -> Option<&[u8]> {
    tree.token_bytes(tree.first_token(nid)?).strip_prefix(b"*")
}
pub(crate) fn token_style(tree: &CstTree, tid: TokenId) -> YamlScalarStyle {
    let raw = tree.token_bytes(tid);
    tree.token(tid)
        .and_then(|t| detect_token_style(t, Some(raw)))
        .unwrap_or(YamlScalarStyle::Plain)
}
pub(crate) fn parent_dash_token(tree: &CstTree, c: NodeId) -> Option<(NodeId, TokenId)> {
    let p = tree.parent_of(c);
    tree.is_kind(p, SK::ITEM)
        .then(|| item_dash_token(tree, p).map(|d| (p, d)))
        .flatten()
}
pub(crate) fn compact_next_entry(
    tree: &CstTree,
    c: NodeId,
    items: &[usize],
    idx: usize,
) -> Option<NodeId> {
    (is_compact_in_seq_item(tree, c) && items.first().copied() == Some(idx))
        .then(|| items.get(1).and_then(|&i| tree.child_node(c, i)))
        .flatten()
}
pub(crate) fn compact_old_first(
    tree: &CstTree,
    c: NodeId,
    items: &[usize],
    idx: usize,
) -> Option<NodeId> {
    (is_compact_in_seq_item(tree, c) && items.first().is_some_and(|&f| idx <= f))
        .then(|| items.first().and_then(|&i| tree.child_node(c, i)))
        .flatten()
}
pub(crate) fn is_node_missing_nl(tree: &CstTree, nid: NodeId, trail: &[Tp]) -> bool {
    !tree
        .last_token(nid)
        .is_some_and(|t| ends_with_nl_byte(tree.token_bytes(t)))
        && !has_nl(trail)
}
pub(crate) fn push_spaces_trivia(
    ed: &mut Ed<'_>,
    cols: usize,
    flow: bool,
    out: &mut Vec<Tp>,
) -> Result<(), EE> {
    if cols > 0 {
        let k = if flow { TrK::Space } else { TrK::Indent };
        out.push(ed.make_synth_trivia(k, &vec![b' '; cols])?);
    }
    Ok(())
}
pub(crate) fn spaces_trivia(ed: &mut Ed<'_>, cols: usize, flow: bool) -> Result<Vec<Tp>, EE> {
    let mut out = Vec::new();
    push_spaces_trivia(ed, cols, flow, &mut out)?;
    Ok(out)
}
pub(crate) fn flow_item_trivia(
    ed: &mut Ed<'_>,
    ml: bool,
    col: usize,
    nl: &[u8],
) -> Result<(Vec<Tp>, Vec<Tp>), EE> {
    if ml {
        Ok((spaces_trivia(ed, col, true)?, vec![ed.nl(nl)?]))
    } else {
        Ok((Vec::new(), Vec::new()))
    }
}
pub(crate) fn prepend_lead(ed: &mut Ed<'_>, owner: NodeId, tok: TokenId, mut prefix: Vec<Tp>) {
    if !prefix.is_empty() {
        prefix.extend_from_slice(ed.tree().leading_trivia(tok));
        ed.set_lead(owner, tok, prefix);
    }
}
pub(crate) fn prepend_first_token_indent(
    ed: &mut Ed<'_>,
    nid: NodeId,
    cols: usize,
) -> Result<(), EE> {
    if let Some((owner, ft)) = ed.tree().first_token_with_owner(nid) {
        let pfx = spaces_trivia(ed, cols, false)?;
        prepend_lead(ed, owner, ft, pfx);
    }
    Ok(())
}
pub(crate) fn ensure_sep_nl_with_inline(
    ed: &mut Ed<'_>,
    parent: NodeId,
    extra: impl IntoIterator<Item = Tp>,
    nl: &[u8],
) -> Result<(), EE> {
    if let Some(sep) = entry_sep_token(ed.tree(), parent) {
        let mut tr = ed.tree().trailing_trivia(sep).to_vec();
        pop_trailing_hws(&mut tr);
        if !has_nl(&tr) {
            tr.extend(extra);
            tr.push(ed.nl(nl)?);
            ed.set_trail(parent, sep, tr);
        }
    }
    Ok(())
}
pub(crate) fn synth_mapping_entry(
    ed: &mut Ed<'_>,
    kind: SK,
    flags: u16,
    key: NodeId,
    cl: &[Tp],
    ct: &[Tp],
    val: NodeId,
) -> Result<NodeId, EE> {
    let col = ed.synth_punct(b":", cl, ct)?;
    Ok(ed.alloc_synth_node(
        kind,
        flags,
        0,
        &[ChildId::node(key)?, col, ChildId::node(val)?],
    )?)
}

/// Returns all [`SK::YAML_DOCUMENT`] child nodes inside a YAML stream CST.
#[doc(hidden)]
#[must_use]
pub fn document_nodes(tree: &CstTree) -> Vec<NodeId> {
    let root = tree.root();
    if !tree.is_kind(root, SK::ROOT) {
        return Vec::new();
    }
    tree.children_of(root)
        .iter()
        .filter_map(|c| c.as_node().filter(|&n| tree.is_kind(n, SK::YAML_DOCUMENT)))
        .collect()
}

pub(crate) fn document_value_node(tree: &CstTree, doc: NodeId) -> Option<NodeId> {
    tree.children_of(doc).iter().find_map(|c| {
        let nid = c.as_node()?;
        matches!(
            tree.kind_of(nid)?,
            SK::MAPPING | SK::SEQUENCE | SK::SCALAR | SK::YAML_ALIAS
        )
        .then_some(nid)
    })
}

/// Returns the root value [`NodeId`] of the first document in a YAML CST.
#[doc(hidden)]
#[must_use]
pub fn root_value_node(tree: &CstTree) -> Option<NodeId> {
    let root = tree.root();
    match tree.kind_of(root)? {
        SK::ROOT => document_value_node(tree, document_nodes(tree).into_iter().next()?),
        SK::YAML_DOCUMENT => document_value_node(tree, root),
        _ => Some(root),
    }
}

pub(crate) fn is_flow_container(tree: &CstTree, nid: NodeId) -> bool {
    tree.node(nid)
        .is_some_and(|n| n.syntax_kind().is_collection() && n.has_flag(NF::FLOW))
}
pub(crate) fn is_block_container(tree: &CstTree, nid: NodeId) -> bool {
    tree.node(nid)
        .is_some_and(|n| n.syntax_kind().is_collection() && !n.has_flag(NF::FLOW))
}
pub(crate) fn is_delimited_flow_container(tree: &CstTree, nid: NodeId) -> bool {
    is_flow_container(tree, nid)
        && tree
            .last_child_token(nid)
            .is_some_and(|t| matches!(tree.token_bytes(t), b"}" | b"]"))
}
pub(crate) fn flow_open_punct_index(tree: &CstTree, c: NodeId) -> Option<usize> {
    tree.children_of(c).iter().position(|c| {
        c.as_token()
            .is_some_and(|t| matches!(tree.token_bytes(t), b"{" | b"["))
    })
}
pub(crate) fn entry_key_node(tree: &CstTree, entry: NodeId) -> Option<NodeId> {
    matches!(tree.kind_of(entry)?, SK::ENTRY | SK::YAML_MERGE_KEY)
        .then(|| tree.children_of(entry).iter().find_map(|c| c.as_node()))
        .flatten()
}
pub(crate) fn entry_value_node(tree: &CstTree, entry: NodeId) -> Option<NodeId> {
    let mut nodes = tree.children_of(entry).iter().filter_map(|c| c.as_node());
    match tree.kind_of(entry)? {
        SK::ITEM => nodes.next(),
        SK::ENTRY | SK::YAML_MERGE_KEY => nodes.nth(1),
        _ => None,
    }
}
fn find_child_token(tree: &CstTree, node: NodeId, kind: TK) -> Option<TokenId> {
    tree.children_of(node)
        .iter()
        .find_map(|c| c.as_token().filter(|&t| tree.is_tok_kind(t, kind)))
}
pub(crate) fn entry_colon_token(tree: &CstTree, entry: NodeId) -> Option<TokenId> {
    tree.children_of(entry)
        .iter()
        .find_map(|c| c.as_token().filter(|&t| is_punct(tree, t, b":")))
}
pub(crate) fn item_dash_token(tree: &CstTree, item: NodeId) -> Option<TokenId> {
    tree.child_tok(item, 0).filter(|&t| is_punct(tree, t, b"-"))
}
pub(crate) fn entry_sep_token(tree: &CstTree, entry: NodeId) -> Option<TokenId> {
    entry_colon_token(tree, entry).or_else(|| item_dash_token(tree, entry))
}
pub(crate) fn node_anchor_token(tree: &CstTree, node: NodeId) -> Option<TokenId> {
    find_child_token(tree, node, TK::ANCHOR)
}
pub(crate) fn node_tag_token(tree: &CstTree, node: NodeId) -> Option<TokenId> {
    find_child_token(tree, node, TK::TAG)
}

pub(crate) fn key_ends_with_unspaced_prop(tree: &CstTree, key_nid: NodeId, allow_nl: bool) -> bool {
    tree.children_of(key_nid)
        .iter()
        .rev()
        .find_map(|c| c.as_token().filter(|&t| !tree.token_bytes(t).is_empty()))
        .is_some_and(|tid| {
            matches!(
                tree.token_kind_of(tid),
                Some(TK::ANCHOR | TK::TAG | TK::ALIAS)
            ) && !tree
                .trailing_trivia(tid)
                .iter()
                .any(|p| p.kind().is_horizontal_ws() || (allow_nl && p.kind() == TrK::Newline))
        })
}

pub(crate) fn scalar_payload_token(tree: &CstTree, scalar: NodeId) -> Option<(usize, TokenId)> {
    tree.children_of(scalar)
        .iter()
        .enumerate()
        .find_map(|(i, c)| {
            let tid = c.as_token()?;
            (!matches!(tree.token_kind_of(tid)?, TK::ANCHOR | TK::TAG)).then_some((i, tid))
        })
}

pub(crate) fn style_from_flags(flags: u8, bytes: Option<&[u8]>) -> YamlScalarStyle {
    if (flags & TF::SINGLE_QUOTED) != 0 {
        YamlScalarStyle::Single
    } else if (flags & TF::DOUBLE_QUOTED) != 0 {
        YamlScalarStyle::Double
    } else if (flags & TF::BLOCK_SCALAR) != 0 {
        if bytes.is_some_and(|b| b.starts_with(b">")) {
            YamlScalarStyle::Folded
        } else {
            YamlScalarStyle::Literal
        }
    } else {
        YamlScalarStyle::Plain
    }
}

pub(crate) fn detect_token_style(tok: &CstToken, bytes: Option<&[u8]>) -> Option<YamlScalarStyle> {
    (!(tok.flags == 0 && tok.token_kind() == TK::NULL && bytes.is_some_and(<[u8]>::is_empty)))
        .then(|| style_from_flags(tok.flags, bytes))
}

pub(crate) fn node_decorations(tree: &CstTree, node: NodeId) -> Vec<TokenId> {
    tree.children_of(node)
        .iter()
        .filter_map(|c| {
            let t = c.as_token()?;
            matches!(tree.token_kind_of(t)?, TK::ANCHOR | TK::TAG).then_some(t)
        })
        .collect()
}

pub(crate) fn extract_same_line_comments(tree: &CstTree, tid: TokenId) -> Vec<Tp> {
    let tr = tree.trailing_trivia(tid);
    let np = tr
        .iter()
        .position(|p| p.kind() == TrK::Newline)
        .unwrap_or(tr.len());
    if has_comment(&tr[..np]) {
        tr[..np].to_vec()
    } else {
        Vec::new()
    }
}

pub(crate) fn is_compact_in_seq_item(tree: &CstTree, c: NodeId) -> bool {
    is_block_container(tree, c)
        && parent_dash_token(tree, c).is_some_and(|(_, dash)| {
            !has_nl(tree.trailing_trivia(dash))
                && tree
                    .first_token(c)
                    .is_some_and(|ft| !has_nl(tree.leading_trivia(ft)))
        })
}

pub(crate) fn node_base_indent_col(tree: &CstTree, mut node: NodeId) -> usize {
    while !node.is_none() {
        if is_block_container(tree, node) {
            return block_indent_col(tree, node);
        }
        let ind = leading_indent_bytes(tree, node);
        if !ind.is_empty() {
            return ind.len();
        }
        node = tree.parent_of(node);
    }
    0
}

pub(crate) fn subtree_has_comments(
    tree: &CstTree,
    root: NodeId,
    include_outer_leading: bool,
) -> bool {
    let (first_tok, last_tok, mut found) = (tree.first_token(root), tree.last_token(root), false);
    anchors::walk_preorder(tree, vec![root], |nid| {
        for &c in tree.children_of(nid) {
            if let Some(tid) = c.as_token()
                && (((include_outer_leading || Some(tid) != first_tok)
                    && has_comment(tree.leading_trivia(tid)))
                    || (Some(tid) != last_tok && has_comment(tree.trailing_trivia(tid)))
                    || (tree.token_has_flag(tid, TF::BLOCK_SCALAR)
                        && scalar::parse_block_scalar_header(tree.token_bytes(tid))
                            .ok()
                            .and_then(|h| h.header_comment)
                            .is_some()))
            {
                found = true;
                return false;
            }
        }
        true
    });
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::cst::driver::{
        EditStep, FactEdit, FactSelector, InsertSpec, Position, ValueSpec,
    };
    use crate::model::cst::source::{SourceBuf, SourceEncoding};
    use crate::model::cst::tree::ChildId;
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
