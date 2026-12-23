//! YAML 1.2 comment/tag/anchor fact mutations, separator trivia helpers, and stream BOM guard.

#![forbid(unsafe_code)]

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use super::build::{is_block_scalar_node, push_spaces_trivia};
use super::edit::ensure_node_ends_with_nl;
use super::project::decode_scalar_token;
use super::scalar::{YamlScalarStyle, parse_block_scalar_header, resolve_yaml_scalar};
use super::{
    YamlCstAdapter, detect_token_style, entry_colon_token, entry_key_node, entry_value_node,
    is_block_container, is_compact_in_seq_item, is_delimited_flow_container, item_dash_token,
    node_base_indent_col, node_decorations, scalar_payload_token,
};
use crate::model::cst::driver::FactSelector;
use crate::model::cst::editor::BatchEditor;
use crate::model::cst::helpers::{
    detect_newline_with_ancestors, find_next_token_in_doc, resolve_entry_in_container,
    resolve_value_node,
};
use crate::model::cst::layout::{DelimitedFlow, EditError, IndentedBlock};
use crate::model::cst::tree::{
    ChildId, CstTree, NodeId, TokenId, TriviaKind, TriviaPiece, node_flags, token_flags,
};
use crate::model::cst::trivia::{
    classify_inline_trailing, classify_item_leading, is_multiline_interior, leading_indent_bytes,
};
use crate::model::cst::{SyntaxKind, TokenKind};

pub(super) fn next_token_needs_nl(tree: &CstTree, parent: NodeId, child_idx: usize) -> bool {
    find_next_token_in_doc(tree, parent, child_idx).is_some_and(|(_, nt)| {
        let lead = tree.leading_trivia(nt);
        let has_content = tree
            .token(nt)
            .is_some_and(|t| t.token_kind() != TokenKind::EOF)
            || !lead.is_empty();
        has_content
            && !lead
                .first()
                .is_some_and(|p| p.kind() == TriviaKind::Newline)
    })
}

pub(super) fn style_from_flags(flags: u8, bytes: &[u8]) -> YamlScalarStyle {
    if (flags & token_flags::SINGLE_QUOTED) != 0 {
        YamlScalarStyle::Single
    } else if (flags & token_flags::DOUBLE_QUOTED) != 0 {
        YamlScalarStyle::Double
    } else if (flags & token_flags::BLOCK_SCALAR) != 0 {
        if bytes.starts_with(b">") {
            YamlScalarStyle::Folded
        } else {
            YamlScalarStyle::Literal
        }
    } else {
        YamlScalarStyle::Plain
    }
}

pub(super) fn check_scalar_tag_compat(
    tree: &CstTree,
    target_nid: NodeId,
    tag_bytes: &[u8],
    raw: &[u8],
    style: YamlScalarStyle,
    block_ind: usize,
) -> Result<(), EditError> {
    let decoded = decode_scalar_token(raw, style, block_ind)?.bytes;
    let Ok(tag_str) = core::str::from_utf8(tag_bytes) else {
        return Ok(());
    };
    let norm = if let Some(inner) = tag_str.strip_prefix("!<").and_then(|s| s.strip_suffix('>')) {
        inner
    } else if tag_str.starts_with("!!") {
        // Check if the enclosing YAML_DOCUMENT redefines `%TAG !!`.
        let mut cur = target_nid;
        while let Some(n) = tree.node(cur) {
            if n.syntax_kind() == SyntaxKind::YAML_DOCUMENT {
                for &c in tree.children_of(cur) {
                    if let Some(dn) = c.as_node()
                        && tree
                            .node(dn)
                            .is_some_and(|d| d.syntax_kind() == SyntaxKind::YAML_DIRECTIVE)
                        && let Some(dt) = tree.first_token(dn)
                        && let Ok(s) = core::str::from_utf8(tree.token_bytes(dt))
                        && s.starts_with("%TAG")
                        && s.split_ascii_whitespace().nth(1) == Some("!!")
                    {
                        return Ok(());
                    }
                }
                break;
            }
            cur = NodeId(n.parent);
        }
        tag_str
    } else {
        return Ok(());
    };
    resolve_yaml_scalar(decoded, style, Some(norm)).map_err(|_| EditError::UnspellableValue)?;
    Ok(())
}

/// Reconciles trailing trivia on a preceding separator (`:`, `-`, `?`, or decoration) when
/// attaching a non-empty token after it. When `steal_nl_or_comment` is `true` and the separator
/// carries a newline or comment, replaces its trailing trivia with a single space and returns the
/// stolen trivia; otherwise ensures at least one horizontal space separates the tokens.
pub(super) fn reconcile_prev_sep_trivia(
    ed: &mut BatchEditor<'_>,
    owner: NodeId,
    sep: TokenId,
    steal_nl_or_comment: bool,
) -> Result<Option<Vec<TriviaPiece>>, EditError> {
    let old_tr = ed.tree().trailing_trivia(sep).to_vec();
    if steal_nl_or_comment
        && old_tr
            .iter()
            .any(|p| p.kind() == TriviaKind::Newline || p.kind().is_comment())
    {
        let sp = ed.make_synth_trivia(TriviaKind::Space, b" ")?;
        ed.replace_trivia_in(owner, sep, None, Some(vec![sp]));
        return Ok(Some(old_tr));
    }
    if !old_tr.iter().any(|p| p.kind().is_horizontal_ws()) {
        let mut ntr = old_tr;
        ntr.push(ed.make_synth_trivia(TriviaKind::Space, b" ")?);
        ed.replace_trivia_in(owner, sep, None, Some(ntr));
    }
    Ok(None)
}

/// Ensures valid whitespace or newline separation after a `---` document start marker.
pub(super) fn ensure_doc_marker_sep(
    ed: &mut BatchEditor<'_>,
    parent: NodeId,
    dm: TokenId,
    force_nl: bool,
    nl: &[u8],
) -> Result<(), EditError> {
    let dm_tr = ed.tree().trailing_trivia(dm).to_vec();
    let has_nl = dm_tr.iter().any(|p| p.kind() == TriviaKind::Newline);
    if force_nl || (dm_tr.iter().any(|p| p.kind().is_comment()) && !has_nl) {
        if !has_nl {
            let mut ntr = dm_tr;
            ntr.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
            ed.replace_trivia_in(parent, dm, None, Some(ntr));
        }
    } else if !has_nl && !dm_tr.iter().any(|p| p.kind().is_horizontal_ws()) {
        let mut ntr = dm_tr;
        ntr.push(ed.make_synth_trivia(TriviaKind::Space, b" ")?);
        ed.replace_trivia_in(parent, dm, None, Some(ntr));
    }
    Ok(())
}

fn push_comment_lines(
    ed: &mut BatchEditor<'_>,
    text: &str,
    col: usize,
    flow: bool,
    nl: &[u8],
    out: &mut Vec<TriviaPiece>,
) -> Result<(), EditError> {
    for line in text.split('\n') {
        push_spaces_trivia(ed, col, flow, out)?;
        out.push(ed.make_synth_trivia(
            TriviaKind::LineComment,
            format!("# {}", line.strip_suffix('\r').unwrap_or(line)).as_bytes(),
        )?);
        out.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
    }
    Ok(())
}

/// Splits `lead` of a token following a block container at `col` into `footer_end_idx` so that
/// only footer comments belonging to the container (indented at `>= col`) are replaced/deleted
/// while preserving the following sibling's own indentation and comments.
fn block_footer_prefix_end(tree: &CstTree, anchor: TokenId, col: usize) -> usize {
    let lead = tree.leading_trivia(anchor);
    if tree
        .token(anchor)
        .is_some_and(|t| t.token_kind() == TokenKind::EOF)
    {
        return lead.len();
    }
    let mut pos = 0usize;
    let mut footer_end = 0usize;
    while pos < lead.len() {
        let Some(nl_rel) = lead[pos..]
            .iter()
            .position(|p| p.kind() == TriviaKind::Newline)
        else {
            break;
        };
        let seg = &lead[pos..pos + nl_rel];
        let mut ws_cols = 0usize;
        let mut first_non_ws = None;
        for (i, &p) in seg.iter().enumerate() {
            if p.kind().is_horizontal_ws() {
                ws_cols += tree.trivia_bytes(p).len();
            } else {
                first_non_ws = Some(i);
                break;
            }
        }
        let next_pos = pos + nl_rel + 1;
        match first_non_ws {
            Some(fi) if seg[fi].kind().is_comment() && ws_cols >= col => {
                // If `col == 0`, stop before comments attached directly to the sibling (keep sibling attached).
                if col == 0
                    && !lead[next_pos..]
                        .iter()
                        .any(|p| p.kind() == TriviaKind::Newline)
                {
                    break;
                }
                footer_end = next_pos;
                pos = next_pos;
            }
            None if footer_end > 0 => {
                pos = next_pos;
            }
            _ => break,
        }
    }
    footer_end
}

pub(super) fn mutate_yaml_comment(
    tree: &mut CstTree,
    cid: ChildId,
    sel: FactSelector,
    body: Option<&str>,
) -> Result<(), EditError> {
    let lift = || -> Result<NodeId, EditError> {
        let nid = resolve_entry_in_container(tree, cid)
            .map(|(_, _, e)| e)
            .or_else(|_| cid.as_node().ok_or(EditError::InvalidTarget))?;
        if tree.node(nid).is_none_or(|n| {
            matches!(
                n.syntax_kind(),
                SyntaxKind::ROOT | SyntaxKind::YAML_DOCUMENT | SyntaxKind::YAML_DIRECTIVE
            )
        }) {
            return Err(EditError::InvalidTarget);
        }
        Ok(nid)
    };
    match sel {
        FactSelector::HeadComment => {
            let nid = lift()?;
            let (owner, tok) = tree
                .first_token_with_owner(nid)
                .ok_or(EditError::InvalidTarget)?;
            let parent = NodeId(tree.node(nid).ok_or(EditError::InvalidTarget)?.parent);
            let compact_first = is_compact_in_seq_item(tree, parent)
                && DelimitedFlow::item_indices(tree, parent)
                    .first()
                    .and_then(|&i| tree.children_of(parent)[i].as_node())
                    == Some(nid);
            let (nl, in_flow) = (
                detect_newline_with_ancestors(tree, owner),
                tree.node(owner)
                    .is_some_and(|n| n.has_flag(node_flags::FLOW)),
            );
            let old_lead = tree.leading_trivia(tok).to_vec();
            let detached_end = classify_item_leading(&old_lead).detached_end;
            let ind = if compact_first {
                IndentedBlock::detect_indent_info(tree, parent).indent_col as usize
            } else if in_flow {
                let raw_ind = leading_indent_bytes(tree, nid).len();
                let min_ind = node_base_indent_col(tree, parent)
                    + YamlCstAdapter::detect_indent_step(tree, parent);
                raw_ind.max(min_ind)
            } else {
                leading_indent_bytes(tree, nid).len()
            };

            let mut ed = BatchEditor::new(tree);
            let mut lead = old_lead[..detached_end].to_vec();
            if compact_first {
                if let Some(text) = body {
                    for (idx, line) in text.split('\n').enumerate() {
                        if idx > 0 {
                            push_spaces_trivia(&mut ed, ind, false, &mut lead)?;
                        }
                        lead.push(ed.make_synth_trivia(
                            TriviaKind::LineComment,
                            format!("# {}", line.strip_suffix('\r').unwrap_or(line)).as_bytes(),
                        )?);
                        lead.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
                    }
                    push_spaces_trivia(&mut ed, ind, false, &mut lead)?;
                }
            } else if in_flow {
                if let Some(text) = body {
                    if !lead.iter().any(|p| p.kind() == TriviaKind::Newline) {
                        lead.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
                    }
                    push_comment_lines(&mut ed, text, ind, true, nl, &mut lead)?;
                    push_spaces_trivia(&mut ed, ind, true, &mut lead)?;
                } else if lead.iter().any(|p| p.kind() == TriviaKind::Newline) {
                    push_spaces_trivia(&mut ed, ind, true, &mut lead)?;
                }
            } else {
                if let Some(text) = body {
                    if let Some(cidx) = ed
                        .tree()
                        .children_of(parent)
                        .iter()
                        .position(|&c| c == ChildId(nid.0))
                        && let Some(dm) = doc_start_marker(ed.tree(), parent, cidx)
                    {
                        ensure_doc_marker_sep(&mut ed, parent, dm, true, nl)?;
                    }
                    push_comment_lines(&mut ed, text, ind, false, nl, &mut lead)?;
                }
                push_spaces_trivia(&mut ed, ind, false, &mut lead)?;
            }
            ed.replace_trivia_in(owner, tok, Some(lead), None);
            ed.commit()?;
        }
        FactSelector::InlineComment => {
            let nid = lift()?;
            let val_opt = entry_value_node(tree, nid);
            let bs_node = val_opt
                .filter(|&vn| is_block_scalar_node(tree, vn))
                .or_else(|| is_block_scalar_node(tree, nid).then_some(nid));
            if let Some(vn) = bs_node
                && let Some((_, bs_tid)) = scalar_payload_token(tree, vn)
            {
                let raw = tree.token_bytes(bs_tid);
                let hdr = parse_block_scalar_header(raw)?;
                let line_end = raw
                    .iter()
                    .position(|&b| matches!(b, b'\n' | b'\r'))
                    .unwrap_or(raw.len());
                let prefix_end = hdr.header_comment.map_or(line_end, |(lo, _)| {
                    let mut p = lo;
                    while p > 0 && matches!(raw[p - 1], b' ' | b'\t') {
                        p -= 1;
                    }
                    p
                });
                let mut new_bytes = Vec::with_capacity(raw.len() + body.map_or(0, |b| b.len() + 3));
                new_bytes.extend_from_slice(&raw[..prefix_end]);
                if let Some(text) = body {
                    new_bytes.extend_from_slice(b" # ");
                    new_bytes.extend_from_slice(text.as_bytes());
                }
                new_bytes.extend_from_slice(&raw[line_end..]);
                let mut ed = BatchEditor::new(tree);
                ed.replace_token_bytes_in(vn, bs_tid, new_bytes);
                ed.commit()?;
                return Ok(());
            }
            if is_block_container(tree, nid) {
                return Err(EditError::LayoutConflict);
            }
            let (owner, tok) = if let Some(vn) = val_opt.filter(|&vn| is_block_container(tree, vn))
            {
                if let Some(&last_dec) = node_decorations(tree, vn).last()
                    && tree
                        .trailing_trivia(last_dec)
                        .iter()
                        .any(|p| p.kind() == TriviaKind::Newline)
                {
                    (vn, last_dec)
                } else if !is_compact_in_seq_item(tree, vn)
                    && let Some(sep) =
                        entry_colon_token(tree, nid).or_else(|| item_dash_token(tree, nid))
                    && tree
                        .trailing_trivia(sep)
                        .iter()
                        .any(|p| p.kind() == TriviaKind::Newline)
                {
                    (nid, sep)
                } else {
                    return Err(EditError::LayoutConflict);
                }
            } else {
                tree.last_token_with_owner(nid)
                    .ok_or(EditError::InvalidTarget)?
            };
            if tree
                .token(tok)
                .is_some_and(|t| t.has_flag(token_flags::BLOCK_SCALAR))
            {
                return Err(EditError::LayoutConflict);
            }
            let old_tr = tree.trailing_trivia(tok).to_vec();
            let sp = classify_inline_trailing(&old_tr);
            let nl = detect_newline_with_ancestors(tree, owner);
            let in_flow = tree
                .node(owner)
                .is_some_and(|n| n.has_flag(node_flags::FLOW));
            let flow_cont_col = if in_flow {
                node_base_indent_col(tree, owner) + YamlCstAdapter::detect_indent_step(tree, owner)
            } else {
                0
            };
            let mut ed = BatchEditor::new(tree);
            let mut tr = Vec::new();
            if let Some(text) = body {
                tr.push(ed.make_synth_trivia(TriviaKind::Space, b" ")?);
                tr.push(
                    ed.make_synth_trivia(TriviaKind::LineComment, format!("# {text}").as_bytes())?,
                );
                if sp.first_newline < old_tr.len() {
                    tr.extend_from_slice(&old_tr[sp.first_newline..]);
                } else {
                    tr.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
                    if in_flow && flow_cont_col > 0 {
                        push_spaces_trivia(&mut ed, flow_cont_col, true, &mut tr)?;
                    }
                }
            } else if sp.first_newline < old_tr.len() {
                tr.extend_from_slice(&old_tr[sp.first_newline..]);
            }
            ed.replace_trivia_in(owner, tok, None, Some(tr));
            ed.commit()?;
        }
        FactSelector::FooterComment => {
            let c_nid = cid.as_node().ok_or(EditError::InvalidTarget)?;
            if !tree
                .node(c_nid)
                .is_some_and(|n| n.syntax_kind().is_collection())
            {
                return Err(EditError::InvalidTarget);
            }
            let nl = detect_newline_with_ancestors(tree, c_nid);
            if is_delimited_flow_container(tree, c_nid) {
                let ct = tree
                    .children_of(c_nid)
                    .last()
                    .and_then(|c| c.as_token())
                    .ok_or(EditError::InvalidTarget)?;
                let base_col = node_base_indent_col(tree, c_nid);
                let c_col = base_col + YamlCstAdapter::detect_indent_step(tree, c_nid);
                let mut ed = BatchEditor::new(tree);
                let prev_ends_nl = ed
                    .tree()
                    .children_of(c_nid)
                    .len()
                    .checked_sub(2)
                    .and_then(|i| {
                        let c = ed.tree().children_of(c_nid)[i];
                        c.as_token()
                            .or_else(|| c.as_node().and_then(|n| ed.tree().last_token(n)))
                    })
                    .is_some_and(|pt| {
                        ed.tree()
                            .trailing_trivia(pt)
                            .iter()
                            .any(|p| p.kind() == TriviaKind::Newline)
                    });
                let mut lead = Vec::new();
                if let Some(text) = body {
                    if !prev_ends_nl {
                        lead.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
                    }
                    push_comment_lines(&mut ed, text, c_col, true, nl, &mut lead)?;
                    push_spaces_trivia(&mut ed, base_col, true, &mut lead)?;
                } else if is_multiline_interior(ed.tree(), c_nid) {
                    if !prev_ends_nl {
                        lead.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
                    }
                    push_spaces_trivia(&mut ed, base_col, true, &mut lead)?;
                }
                ed.replace_trivia_in(c_nid, ct, Some(lead), None);
                ed.commit()?;
            } else {
                let parent = NodeId(tree.node(c_nid).ok_or(EditError::InvalidTarget)?.parent);
                let idx = tree
                    .children_of(parent)
                    .iter()
                    .position(|&c| c == ChildId(c_nid.0))
                    .ok_or(EditError::InvalidTarget)?;
                let (owner, anchor) =
                    find_next_token_in_doc(tree, parent, idx).ok_or(EditError::InvalidTarget)?;
                let col = IndentedBlock::detect_indent_info(tree, c_nid).indent_col as usize;
                let existing = tree.leading_trivia(anchor).to_vec();
                let prefix_end = block_footer_prefix_end(tree, anchor, col);
                let mut ed = BatchEditor::new(tree);
                ensure_node_ends_with_nl(&mut ed, c_nid, nl)?;
                let mut lead = Vec::new();
                if let Some(text) = body {
                    push_comment_lines(&mut ed, text, col, false, nl, &mut lead)?;
                }
                lead.extend_from_slice(&existing[prefix_end..]);
                ed.replace_trivia_in(owner, anchor, Some(lead), None);
                ed.commit()?;
            }
        }
        FactSelector::YamlTag
        | FactSelector::YamlAnchor
        | FactSelector::XmlAttr(_)
        | FactSelector::XmlNs(_)
        | FactSelector::XmlPi(_) => return Err(EditError::UnspellableValue),
    }
    Ok(())
}

pub(super) fn is_inside_implicit_block_key(tree: &CstTree, mut nid: NodeId) -> bool {
    while let Some(n) = tree.node(nid) {
        let p = NodeId(n.parent);
        if let Some(pn) = tree.node(p)
            && matches!(
                pn.syntax_kind(),
                SyntaxKind::ENTRY | SyntaxKind::YAML_MERGE_KEY
            )
            && !pn.has_flag(node_flags::FLOW)
            && entry_key_node(tree, p) == Some(nid)
        {
            let has_q = tree
                .children_of(p)
                .first()
                .and_then(|c| c.as_token())
                .is_some_and(|t| {
                    tree.token(t)
                        .is_some_and(|tok| tok.token_kind() == TokenKind::PUNCT)
                        && tree.token_bytes(t) == b"?"
                });
            if !has_q {
                return true;
            }
        }
        if p.is_none() {
            break;
        }
        nid = p;
    }
    false
}

pub(super) fn empty_lead_needs_nl(tree: &CstTree, lead: &[TriviaPiece]) -> bool {
    if lead.last().is_some_and(|p| p.kind().is_comment()) {
        return true;
    }
    for &p in lead.iter().rev() {
        if p.kind() == TriviaKind::Newline {
            break;
        }
        if tree.trivia_bytes(p).contains(&b'\t') {
            return true;
        }
    }
    false
}

pub(super) fn doc_start_marker(
    tree: &CstTree,
    parent: NodeId,
    child_idx: usize,
) -> Option<TokenId> {
    if tree.node(parent)?.syntax_kind() != SyntaxKind::YAML_DOCUMENT || child_idx == 0 {
        return None;
    }
    let tid = tree.children_of(parent)[child_idx - 1].as_token()?;
    (tree.token(tid)?.token_kind() == TokenKind::PUNCT && tree.token_bytes(tid) == b"---")
        .then_some(tid)
}

pub(super) fn is_empty_null_scalar(tree: &CstTree, val_nid: NodeId) -> bool {
    tree.node(val_nid)
        .is_some_and(|n| n.syntax_kind() == SyntaxKind::SCALAR)
        && scalar_payload_token(tree, val_nid).is_some_and(|(_, t)| {
            tree.token(t)
                .is_some_and(|tok| tok.token_kind() == TokenKind::NULL)
                && tree.token_bytes(t).is_empty()
        })
}

pub(super) fn mutate_yaml_decoration(
    tree: &mut CstTree,
    cid: ChildId,
    tok_kind: TokenKind,
    spelled: Option<&str>,
) -> Result<(), EditError> {
    let val_nid = resolve_value_node(tree, cid, entry_value_node)?;
    if let Some(p) = tree.node(val_nid).map(|n| NodeId(n.parent))
        && tree.node(p).is_some_and(|n| {
            matches!(
                n.syntax_kind(),
                SyntaxKind::ENTRY | SyntaxKind::YAML_MERGE_KEY
            )
        })
        && entry_colon_token(tree, p).is_none()
    {
        return Err(EditError::LayoutConflict);
    }
    if !matches!(
        tree.node(val_nid)
            .ok_or(EditError::InvalidTarget)?
            .syntax_kind(),
        SyntaxKind::SCALAR | SyntaxKind::MAPPING | SyntaxKind::SEQUENCE
    ) {
        return Err(EditError::InvalidTarget);
    }
    if tree
        .node(val_nid)
        .is_some_and(|n| n.syntax_kind() == SyntaxKind::MAPPING && n.has_flag(node_flags::FLOW))
        && !is_delimited_flow_container(tree, val_nid)
    {
        return Err(EditError::LayoutConflict);
    }
    if tok_kind == TokenKind::TAG
        && let Some(text) = spelled
        && tree
            .node(val_nid)
            .is_some_and(|n| n.syntax_kind() == SyntaxKind::SCALAR)
        && let Some((_, pt)) = scalar_payload_token(tree, val_nid)
    {
        let raw = tree.token_bytes(pt);
        let style = tree
            .token(pt)
            .and_then(|t| detect_token_style(t, Some(raw)))
            .unwrap_or(YamlScalarStyle::Plain);
        check_scalar_tag_compat(
            tree,
            val_nid,
            text.as_bytes(),
            raw,
            style,
            node_base_indent_col(tree, val_nid),
        )?;
    }
    let existing = tree.children_of(val_nid).iter().position(|c| {
        c.as_token()
            .and_then(|t| tree.token(t))
            .is_some_and(|tok| tok.token_kind() == tok_kind)
    });
    let empty_null = is_empty_null_scalar(tree, val_nid);
    let mut ed = BatchEditor::new(tree);
    match (existing, spelled) {
        (Some(slot), Some(text)) => {
            let tid = ed.tree().children_of(val_nid)[slot]
                .as_token()
                .ok_or(EditError::InvalidTarget)?;
            ed.replace_token_bytes_in(val_nid, tid, text.as_bytes().to_vec());
        }
        (Some(slot), None) => {
            let tid = ed.tree().children_of(val_nid)[slot]
                .as_token()
                .ok_or(EditError::InvalidTarget)?;
            let had_nl = ed
                .tree()
                .trailing_trivia(tid)
                .iter()
                .any(|p| p.kind() == TriviaKind::Newline);
            let removed_lead = ed.tree().leading_trivia(tid).to_vec();
            let remaining_decs: Vec<TokenId> = node_decorations(ed.tree(), val_nid)
                .into_iter()
                .filter(|&t| t != tid)
                .collect();
            ed.splice_children(val_nid, slot..slot + 1, Vec::new());
            if slot == 0
                && !removed_lead.is_empty()
                && let Some(nc) = ed.tree().children_of(val_nid).get(1).copied()
                && let Some((o, t)) = nc.as_token().map(|t| (val_nid, t)).or_else(|| {
                    nc.as_node()
                        .and_then(|n| ed.tree().first_token_with_owner(n))
                })
            {
                let mut merged = removed_lead;
                merged.extend_from_slice(ed.tree().leading_trivia(t));
                ed.replace_trivia_in(o, t, Some(merged), None);
            }
            if had_nl && (is_block_container(ed.tree(), val_nid) || empty_null) {
                let nl = detect_newline_with_ancestors(ed.tree(), val_nid);
                if let Some(&surv) = remaining_decs.last() {
                    let mut tr = ed.tree().trailing_trivia(surv).to_vec();
                    while tr.last().is_some_and(|p| p.kind().is_horizontal_ws()) {
                        tr.pop();
                    }
                    if !tr.iter().any(|p| p.kind() == TriviaKind::Newline) {
                        tr.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
                    }
                    ed.replace_trivia_in(val_nid, surv, None, Some(tr));
                } else if let Some(parent) = ed.tree().node(val_nid).map(|n| NodeId(n.parent))
                    && let Some(sep) = entry_colon_token(ed.tree(), parent)
                        .or_else(|| item_dash_token(ed.tree(), parent))
                {
                    let mut tr = ed.tree().trailing_trivia(sep).to_vec();
                    while tr.last().is_some_and(|p| p.kind().is_horizontal_ws()) {
                        tr.pop();
                    }
                    if !tr.iter().any(|p| p.kind() == TriviaKind::Newline) {
                        tr.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
                    }
                    ed.replace_trivia_in(parent, sep, None, Some(tr));
                }
            } else if empty_null
                && remaining_decs.is_empty()
                && let Some(parent) = ed.tree().node(val_nid).map(|n| NodeId(n.parent))
                && let Some(sep) = entry_colon_token(ed.tree(), parent)
            {
                let pt_ok = scalar_payload_token(ed.tree(), val_nid).is_none_or(|(_, pt)| {
                    let first = ed
                        .tree()
                        .leading_trivia(pt)
                        .first()
                        .or_else(|| ed.tree().trailing_trivia(pt).first());
                    first.is_none_or(|p| {
                        p.kind() == TriviaKind::Newline || p.kind().is_horizontal_ws()
                    })
                });
                let pt_empty_trivia =
                    scalar_payload_token(ed.tree(), val_nid).is_none_or(|(_, pt)| {
                        ed.tree().leading_trivia(pt).is_empty()
                            && ed.tree().trailing_trivia(pt).is_empty()
                    });
                let val_cidx = ed
                    .tree()
                    .children_of(parent)
                    .iter()
                    .position(|&c| c == ChildId(val_nid.0));
                let next_ok = !pt_empty_trivia
                    || val_cidx.is_some_and(|cidx| {
                        find_next_token_in_doc(ed.tree(), parent, cidx).is_none_or(|(_, nt)| {
                            let lead = ed.tree().leading_trivia(nt);
                            if let Some(first) = lead.first() {
                                first.kind() == TriviaKind::Newline
                                    || first.kind().is_horizontal_ws()
                            } else {
                                ed.tree().token(nt).is_some_and(|t| {
                                    t.token_kind() == TokenKind::EOF
                                        || matches!(ed.tree().token_bytes(nt), b"," | b"}" | b"]")
                                })
                            }
                        })
                    });
                if pt_ok && next_ok {
                    let mut tr = ed.tree().trailing_trivia(sep).to_vec();
                    while tr.last().is_some_and(|p| p.kind().is_horizontal_ws()) {
                        tr.pop();
                    }
                    ed.replace_trivia_in(parent, sep, None, Some(tr));
                }
            }
        }
        (None, Some(text)) => {
            let nl = detect_newline_with_ancestors(ed.tree(), val_nid);
            let existing_decs = node_decorations(ed.tree(), val_nid);
            let is_block_c = is_block_container(ed.tree(), val_nid);
            if is_block_c
                && ed
                    .tree()
                    .node(val_nid)
                    .is_some_and(|n| n.syntax_kind() == SyntaxKind::MAPPING)
                && let Some(&fi) = DelimitedFlow::item_indices(ed.tree(), val_nid).first()
                && let Some(fe) = ed.tree().children_of(val_nid)[fi].as_node()
                && let Some(fk) = entry_key_node(ed.tree(), fe)
                && !node_decorations(ed.tree(), fk).is_empty()
            {
                return Err(EditError::LayoutConflict);
            }
            let compact_seq_block = is_block_c
                && existing_decs.is_empty()
                && is_compact_in_seq_item(ed.tree(), val_nid);
            let mut stolen_sep_trail = None;
            if existing_decs.is_empty()
                && let Some(parent) = ed.tree().node(val_nid).map(|n| NodeId(n.parent))
                && let Some(sep) = entry_colon_token(ed.tree(), parent)
                    .or_else(|| item_dash_token(ed.tree(), parent))
            {
                let stolen =
                    reconcile_prev_sep_trivia(&mut ed, parent, sep, is_block_c || empty_null)?;
                if empty_null {
                    stolen_sep_trail = stolen;
                }
            } else if existing_decs.is_empty()
                && let Some(parent) = ed.tree().node(val_nid).map(|n| NodeId(n.parent))
                && let Some(cidx) = ed
                    .tree()
                    .children_of(parent)
                    .iter()
                    .position(|&c| c == ChildId(val_nid.0))
                && let Some(dm) = doc_start_marker(ed.tree(), parent, cidx)
            {
                ensure_doc_marker_sep(&mut ed, parent, dm, false, nl)?;
            }
            let mut nt_lead = Vec::new();
            if (!is_block_c || !existing_decs.is_empty())
                && let Some((fo, ft)) = ed.tree().first_token_with_owner(val_nid)
            {
                let fl = ed.tree().leading_trivia(ft).to_vec();
                if !fl.is_empty() {
                    nt_lead = fl;
                    if !ed
                        .tree()
                        .node(val_nid)
                        .is_some_and(|n| n.has_flag(node_flags::FLOW))
                        && empty_lead_needs_nl(ed.tree(), &nt_lead)
                    {
                        nt_lead.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
                    }
                    ed.replace_trivia_in(fo, ft, Some(Vec::new()), None);
                }
            } else if is_block_c && let Some((fo, ft)) = ed.tree().first_token_with_owner(val_nid) {
                let fl = ed.tree().leading_trivia(ft);
                if fl.first().is_some_and(|p| p.kind() == TriviaKind::Other) {
                    nt_lead.push(fl[0]);
                    ed.replace_trivia_in(fo, ft, Some(fl[1..].to_vec()), None);
                }
            }
            let mut trail = if is_block_c && existing_decs.is_empty() {
                vec![ed.make_synth_trivia(TriviaKind::Newline, nl)?]
            } else if empty_null && existing_decs.is_empty() {
                if let Some(st) = stolen_sep_trail {
                    st
                } else if scalar_payload_token(ed.tree(), val_nid).is_some_and(|(_, pt)| {
                    ed.tree()
                        .trailing_trivia(pt)
                        .first()
                        .is_some_and(|p| p.kind().is_comment())
                }) {
                    vec![ed.make_synth_trivia(TriviaKind::Space, b" ")?]
                } else {
                    Vec::new()
                }
            } else {
                vec![ed.make_synth_trivia(TriviaKind::Space, b" ")?]
            };
            if empty_null
                && existing_decs.is_empty()
                && !ed
                    .tree()
                    .node(val_nid)
                    .is_some_and(|n| n.has_flag(node_flags::FLOW))
                && !trail.iter().any(|p| p.kind() == TriviaKind::Newline)
                && scalar_payload_token(ed.tree(), val_nid).is_none_or(|(_, pt)| {
                    !ed.tree()
                        .trailing_trivia(pt)
                        .iter()
                        .any(|p| p.kind() == TriviaKind::Newline)
                })
                && let Some(parent) = ed.tree().node(val_nid).map(|n| NodeId(n.parent))
                && let Some(cidx) = ed
                    .tree()
                    .children_of(parent)
                    .iter()
                    .position(|&c| c == ChildId(val_nid.0))
                && next_token_needs_nl(ed.tree(), parent, cidx)
            {
                trail.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
            }
            if compact_seq_block && let Some((fo, ft)) = ed.tree().first_token_with_owner(val_nid) {
                let col = IndentedBlock::detect_indent_info(ed.tree(), val_nid).indent_col as usize;
                let mut fl = Vec::new();
                push_spaces_trivia(&mut ed, col, false, &mut fl)?;
                fl.extend_from_slice(ed.tree().leading_trivia(ft));
                ed.replace_trivia_in(fo, ft, Some(fl), None);
            }
            let nt = ed.alloc_synth_token(tok_kind, 0, text.as_bytes(), &nt_lead, &trail)?;
            ed.splice_children(val_nid, 0..0, vec![ChildId::token(nt)?]);
        }
        (None, None) => {}
    }
    ed.commit()?;
    Ok(())
}

fn first_rendered_token(tree: &CstTree, root: NodeId) -> Option<(NodeId, TokenId)> {
    let mut stack = vec![(root, ChildId::node(root).ok()?)];
    while let Some((owner, cur)) = stack.pop() {
        if let Some(tid) = cur.as_token() {
            if !tree.leading_trivia(tid).is_empty()
                || !tree.token_bytes(tid).is_empty()
                || !tree.trailing_trivia(tid).is_empty()
            {
                return Some((owner, tid));
            }
        } else if let Some(nid) = cur.as_node() {
            for &c in tree.children_of(nid).iter().rev() {
                stack.push((nid, c));
            }
        }
    }
    None
}

/// Prevents a literal U+FEFF token from landing at byte 0 of the stream with empty leading trivia,
/// where a YAML 1.2 parser would strip it as a stream BOM and shift the line's column.
pub(super) fn guard_yaml_root_bom(tree: &mut CstTree) -> Result<(), EditError> {
    let Some((owner, tid)) = first_rendered_token(tree, tree.root()) else {
        return Ok(());
    };
    if tree.leading_trivia(tid).is_empty() && tree.token_bytes(tid).starts_with(b"\xEF\xBB\xBF") {
        let nl = detect_newline_with_ancestors(tree, owner);
        let mut ed = BatchEditor::new(tree);
        let nl_tr = ed.make_synth_trivia(TriviaKind::Newline, nl)?;
        ed.replace_trivia_in(owner, tid, Some(vec![nl_tr]), None);
        ed.commit()?;
    }
    Ok(())
}
