//! YAML 1.2 comment/tag/anchor fact mutations, separator trivia helpers, and stream BOM guard.

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::{vec, vec::Vec};

use super::anchors::enclosing_document;
use super::build::is_block_scalar_node;
use super::edit::ensure_node_ends_with_nl;
use super::project::decode_scalar_token;
use super::scalar::{YamlScalarStyle as YSS, parse_block_scalar_header, resolve_yaml_scalar};
use super::{
    YamlCstAdapter, block_indent_col, child_slot, entry_colon_token, entry_key_node,
    entry_sep_token, entry_value_node, is_block_container, is_compact_in_seq_item,
    is_delimited_flow_container, is_hws, is_nl, is_punct, node_base_indent_col, node_decorations,
    parent_dash_token, prepend_first_token_indent, prepend_lead, push_spaces_trivia,
    scalar_payload_token, token_style,
};
use crate::model::cst::driver::FactSelector as FS;
use crate::model::cst::editor::BatchEditor;
use crate::model::cst::helpers::{
    detect_newline_with_ancestors, ensure_trailing_nl, find_next_token_in_doc, has_comment, has_nl,
    node_parent_and_slot, pop_trailing_hws, resolve_entry_in_container, resolve_value_node,
};
use crate::model::cst::layout::{DelimitedFlow as DF, EditError as EE};
use crate::model::cst::tree::{
    ChildId, CstTree, NodeId, TokenId, TriviaKind as TrK, TriviaPiece, node_flags as NF,
    token_flags as TF,
};
use crate::model::cst::trivia::{
    CommentEditor as CE, CommentStyle as CS, classify_inline_trailing, classify_item_leading,
    is_multiline_interior, leading_indent_bytes,
};
use crate::model::cst::{SyntaxKind as SK, TokenKind as TK};

pub(super) fn next_token_needs_nl(tree: &CstTree, parent: NodeId, child_idx: usize) -> bool {
    find_next_token_in_doc(tree, parent, child_idx).is_some_and(|(_, nt)| {
        let lead = tree.leading_trivia(nt);
        (!tree.is_tok_kind(nt, TK::EOF) || !lead.is_empty())
            && !lead.first().is_some_and(|p| p.kind() == TrK::Newline)
    })
}

pub(super) fn check_scalar_tag_compat(
    tree: &CstTree,
    target_nid: NodeId,
    tag_bytes: &[u8],
    raw: &[u8],
    style: YSS,
    block_ind: usize,
) -> Result<(), EE> {
    let decoded = decode_scalar_token(raw, style, block_ind)?;
    let Ok(tag_str) = core::str::from_utf8(tag_bytes) else {
        return Ok(());
    };
    let norm = if let Some(inner) = tag_str.strip_prefix("!<").and_then(|s| s.strip_suffix('>')) {
        inner
    } else if tag_str.starts_with("!!") {
        if let Some(doc) = enclosing_document(tree, target_nid)
            && tree.children_of(doc).iter().any(|c| {
                c.as_node()
                    .filter(|&n| tree.is_kind(n, SK::YAML_DIRECTIVE))
                    .and_then(|dn| tree.first_token(dn))
                    .and_then(|dt| core::str::from_utf8(tree.token_bytes(dt)).ok())
                    .is_some_and(|s| {
                        s.starts_with("%TAG") && s.split_ascii_whitespace().nth(1) == Some("!!")
                    })
            })
        {
            return Ok(());
        }
        tag_str
    } else {
        return Ok(());
    };
    resolve_yaml_scalar(Cow::Owned(decoded), style, Some(norm))
        .map_err(|_| EE::UnspellableValue)?;
    Ok(())
}

pub(super) fn reconcile_prev_sep_trivia(
    ed: &mut BatchEditor<'_>,
    owner: NodeId,
    sep: TokenId,
    steal_nl_or_comment: bool,
) -> Result<Option<Vec<TriviaPiece>>, EE> {
    let old_tr = ed.tree().trailing_trivia(sep).to_vec();
    if steal_nl_or_comment && (has_nl(&old_tr) || has_comment(&old_tr)) {
        let sp = ed.sp()?;
        ed.set_trail(owner, sep, vec![sp]);
        return Ok(Some(old_tr));
    }
    if !old_tr.iter().any(|p| p.kind().is_horizontal_ws()) {
        let mut ntr = old_tr;
        ntr.push(ed.sp()?);
        ed.set_trail(owner, sep, ntr);
    }
    Ok(None)
}

pub(super) fn ensure_doc_marker_sep(
    ed: &mut BatchEditor<'_>,
    parent: NodeId,
    dm: TokenId,
    force_nl: bool,
    nl: &[u8],
) -> Result<(), EE> {
    let mut tr = ed.tree().trailing_trivia(dm).to_vec();
    if has_nl(&tr) {
        return Ok(());
    }
    if force_nl || has_comment(&tr) {
        tr.push(ed.nl(nl)?);
    } else if !tr.iter().any(|p| p.kind().is_horizontal_ws()) {
        tr.push(ed.sp()?);
    } else {
        return Ok(());
    }
    ed.set_trail(parent, dm, tr);
    Ok(())
}

fn push_comment_lines(
    ed: &mut BatchEditor<'_>,
    text: &str,
    col: usize,
    flow: bool,
    nl: &[u8],
    out: &mut Vec<TriviaPiece>,
) -> Result<(), EE> {
    CE::push_comment_lines(ed, CS::HASH_LINE, text, &vec![b' '; col], !flow, nl, out)
}

fn block_footer_prefix_end(tree: &CstTree, anchor: TokenId, col: usize) -> usize {
    let lead = tree.leading_trivia(anchor);
    if tree.is_tok_kind(anchor, TK::EOF) {
        return lead.len();
    }
    let (mut pos, mut footer_end) = (0usize, 0usize);
    while let Some(nl_rel) = lead[pos..].iter().position(|p| p.kind() == TrK::Newline) {
        let seg = &lead[pos..pos + nl_rel];
        let next_pos = pos + nl_rel + 1;
        match seg.iter().position(|p| !p.kind().is_horizontal_ws()) {
            Some(fi)
                if seg[fi].kind().is_comment()
                    && seg[..fi]
                        .iter()
                        .map(|&p| tree.trivia_bytes(p).len())
                        .sum::<usize>()
                        >= col =>
            {
                if col == 0 && !has_nl(&lead[next_pos..]) {
                    break;
                }
                (footer_end, pos) = (next_pos, next_pos);
            }
            None if footer_end > 0 => pos = next_pos,
            _ => break,
        }
    }
    footer_end
}

pub(super) fn mutate_yaml_comment(
    tree: &mut CstTree,
    cid: ChildId,
    sel: FS,
    body: Option<&str>,
) -> Result<(), EE> {
    let lift = || -> Result<NodeId, EE> {
        let nid = resolve_entry_in_container(tree, cid)
            .map(|(_, _, e)| e)
            .or_else(|_| cid.as_node().ok_or(EE::InvalidTarget))?;
        (!matches!(
            tree.kind_of(nid),
            None | Some(SK::ROOT | SK::YAML_DOCUMENT | SK::YAML_DIRECTIVE)
        ))
        .then_some(nid)
        .ok_or(EE::InvalidTarget)
    };
    match sel {
        FS::HeadComment => {
            let nid = lift()?;
            let (owner, tok) = tree.first_token_with_owner(nid).ok_or(EE::InvalidTarget)?;
            let parent = tree.parent_of(nid);
            let compact_first = is_compact_in_seq_item(tree, parent)
                && DF::first_item_index(tree, parent).and_then(|i| tree.child_node(parent, i))
                    == Some(nid);
            let (nl, in_flow) = (
                detect_newline_with_ancestors(tree, owner),
                tree.node_has_flag(owner, NF::FLOW),
            );
            let old_lead = tree.leading_trivia(tok).to_vec();
            let ind = if compact_first {
                block_indent_col(tree, parent)
            } else if in_flow {
                leading_indent_bytes(tree, nid).len().max(
                    node_base_indent_col(tree, parent)
                        + YamlCstAdapter::detect_indent_step(tree, parent),
                )
            } else {
                leading_indent_bytes(tree, nid).len()
            };

            BatchEditor::run(tree, |ed| {
                let mut lead = old_lead[..classify_item_leading(&old_lead).detached_end].to_vec();
                if let Some(text) = body {
                    if compact_first {
                        let push_line = |ed: &mut BatchEditor<'_>,
                                         line: &str,
                                         out: &mut Vec<TriviaPiece>|
                         -> Result<(), EE> {
                            out.push(CE::make_piece(
                                ed,
                                CS::HASH_LINE,
                                line.strip_suffix('\r').unwrap_or(line),
                                false,
                            )?);
                            out.push(ed.nl(nl)?);
                            Ok(())
                        };
                        let mut lines = text.split('\n');
                        let has_dash = if let (Some((pi, dt)), Some(first)) =
                            (parent_dash_token(ed.tree(), parent), lines.next())
                        {
                            let mut dash_tr = ed.tree().trailing_trivia(dt).to_vec();
                            if !dash_tr.last().is_some_and(|p| p.kind().is_horizontal_ws()) {
                                dash_tr.push(ed.sp()?);
                            }
                            push_line(ed, first, &mut dash_tr)?;
                            ed.set_trail(pi, dt, dash_tr);
                            true
                        } else {
                            lines = text.split('\n');
                            false
                        };
                        for (idx, line) in lines.enumerate() {
                            if has_dash || idx > 0 {
                                push_spaces_trivia(ed, ind, false, &mut lead)?;
                            }
                            push_line(ed, line, &mut lead)?;
                        }
                        push_spaces_trivia(ed, ind, false, &mut lead)?;
                    } else {
                        if in_flow && !has_nl(&lead) {
                            lead.push(ed.nl(nl)?);
                        } else if !in_flow
                            && let Some(dm) = child_slot(ed.tree(), parent, nid)
                                .and_then(|ci| doc_start_marker(ed.tree(), parent, ci))
                        {
                            ensure_doc_marker_sep(ed, parent, dm, true, nl)?;
                        }
                        push_comment_lines(ed, text, ind, in_flow, nl, &mut lead)?;
                        push_spaces_trivia(ed, ind, in_flow, &mut lead)?;
                    }
                } else if !compact_first && (!in_flow || has_nl(&lead)) {
                    push_spaces_trivia(ed, ind, in_flow, &mut lead)?;
                }
                ed.set_lead(owner, tok, lead);
                Ok(())
            })
        }
        FS::InlineComment => {
            let nid = lift()?;
            let val_opt = entry_value_node(tree, nid);
            if let Some(vn) = val_opt
                .filter(|&vn| is_block_scalar_node(tree, vn))
                .or_else(|| is_block_scalar_node(tree, nid).then_some(nid))
                && let Some((_, bs_tid)) = scalar_payload_token(tree, vn)
            {
                let raw = tree.token_bytes(bs_tid);
                let hdr = parse_block_scalar_header(raw)?;
                let line_end = raw.iter().position(|&b| is_nl(b)).unwrap_or(raw.len());
                let pfx_end = hdr.header_comment.map_or(line_end, |(mut p, _)| {
                    while p > 0 && is_hws(raw[p - 1]) {
                        p -= 1;
                    }
                    p
                });
                let mut new_bytes = Vec::with_capacity(raw.len() + body.map_or(0, |b| b.len() + 3));
                new_bytes.extend_from_slice(&raw[..pfx_end]);
                if let Some(text) = body {
                    new_bytes.extend_from_slice(b" # ");
                    new_bytes.extend_from_slice(text.as_bytes());
                }
                new_bytes.extend_from_slice(&raw[line_end..]);
                return BatchEditor::run(tree, |ed| {
                    ed.replace_token_bytes_in(vn, bs_tid, new_bytes);
                    Ok(())
                });
            }
            if is_block_container(tree, nid) {
                return Err(EE::LayoutConflict);
            }
            let (owner, tok) = if let Some(vn) = val_opt.filter(|&vn| is_block_container(tree, vn))
            {
                if let Some(&last_dec) = node_decorations(tree, vn).last()
                    && has_nl(tree.trailing_trivia(last_dec))
                {
                    (vn, last_dec)
                } else if !is_compact_in_seq_item(tree, vn)
                    && let Some(sep) = entry_sep_token(tree, nid)
                    && has_nl(tree.trailing_trivia(sep))
                {
                    (nid, sep)
                } else {
                    return Err(EE::LayoutConflict);
                }
            } else {
                tree.last_token_with_owner(nid).ok_or(EE::InvalidTarget)?
            };
            if tree.token_has_flag(tok, TF::BLOCK_SCALAR) {
                return Err(EE::LayoutConflict);
            }
            let (old_tr, nl, in_flow) = (
                tree.trailing_trivia(tok).to_vec(),
                detect_newline_with_ancestors(tree, owner),
                tree.node_has_flag(owner, NF::FLOW),
            );
            let sp = classify_inline_trailing(&old_tr);
            let flow_col = if in_flow {
                node_base_indent_col(tree, owner) + YamlCstAdapter::detect_indent_step(tree, owner)
            } else {
                0
            };
            BatchEditor::run(tree, |ed| {
                let mut tr = Vec::new();
                if let Some(text) = body {
                    tr.push(ed.sp()?);
                    tr.push(CE::make_piece(ed, CS::HASH_LINE, text, false)?);
                }
                if sp.first_newline < old_tr.len() {
                    tr.extend_from_slice(&old_tr[sp.first_newline..]);
                } else if body.is_some() {
                    tr.push(ed.nl(nl)?);
                    if flow_col > 0 {
                        push_spaces_trivia(ed, flow_col, true, &mut tr)?;
                    }
                }
                ed.set_trail(owner, tok, tr);
                Ok(())
            })
        }
        FS::FooterComment => {
            let c_nid = cid
                .as_node()
                .filter(|&n| tree.kind_of(n).is_some_and(SK::is_collection))
                .ok_or(EE::InvalidTarget)?;
            let nl = detect_newline_with_ancestors(tree, c_nid);
            if is_delimited_flow_container(tree, c_nid) {
                let ct = tree.last_child_token(c_nid).ok_or(EE::InvalidTarget)?;
                let base_col = node_base_indent_col(tree, c_nid);
                let c_col = base_col + YamlCstAdapter::detect_indent_step(tree, c_nid);
                return BatchEditor::run(tree, |ed| {
                    let kids = ed.tree().children_of(c_nid);
                    let prev_ends_nl = kids
                        .len()
                        .checked_sub(2)
                        .and_then(|i| {
                            kids[i]
                                .as_token()
                                .or_else(|| kids[i].as_node().and_then(|n| ed.tree().last_token(n)))
                        })
                        .is_some_and(|pt| has_nl(ed.tree().trailing_trivia(pt)));
                    let mut lead = Vec::new();
                    if body.is_some() || is_multiline_interior(ed.tree(), c_nid) {
                        if !prev_ends_nl {
                            lead.push(ed.nl(nl)?);
                        }
                        if let Some(text) = body {
                            push_comment_lines(ed, text, c_col, true, nl, &mut lead)?;
                        }
                        push_spaces_trivia(ed, base_col, true, &mut lead)?;
                    }
                    ed.set_lead(c_nid, ct, lead);
                    Ok(())
                });
            }
            let (parent, idx) = node_parent_and_slot(tree, c_nid)?;
            let (owner, anchor) =
                find_next_token_in_doc(tree, parent, idx).ok_or(EE::InvalidTarget)?;
            let col = block_indent_col(tree, c_nid);
            let (existing, prefix_end) = (
                tree.leading_trivia(anchor).to_vec(),
                block_footer_prefix_end(tree, anchor, col),
            );
            BatchEditor::run(tree, |ed| {
                ensure_node_ends_with_nl(ed, c_nid, nl)?;
                let mut lead = Vec::new();
                if let Some(text) = body {
                    push_comment_lines(ed, text, col, false, nl, &mut lead)?;
                }
                lead.extend_from_slice(&existing[prefix_end..]);
                ed.set_lead(owner, anchor, lead);
                Ok(())
            })
        }
        _ => Err(EE::UnspellableValue),
    }
}

pub(super) fn is_inside_implicit_block_key(tree: &CstTree, mut nid: NodeId) -> bool {
    while !nid.is_none() {
        let p = tree.parent_of(nid);
        if matches!(tree.kind_of(p), Some(SK::ENTRY | SK::YAML_MERGE_KEY))
            && !tree.node_has_flag(p, NF::FLOW)
            && entry_key_node(tree, p) == Some(nid)
            && !tree
                .child_tok(p, 0)
                .is_some_and(|t| is_punct(tree, t, b"?"))
        {
            return true;
        }
        nid = p;
    }
    false
}

pub(super) fn empty_lead_needs_nl(tree: &CstTree, lead: &[TriviaPiece]) -> bool {
    if lead.last().is_some_and(|p| p.kind().is_comment()) {
        return true;
    }
    lead.iter()
        .rev()
        .take_while(|p| p.kind() != TrK::Newline)
        .any(|&p| tree.trivia_bytes(p).contains(&b'\t'))
}

pub(super) fn doc_start_marker(
    tree: &CstTree,
    parent: NodeId,
    child_idx: usize,
) -> Option<TokenId> {
    (tree.is_kind(parent, SK::YAML_DOCUMENT) && child_idx > 0)
        .then(|| tree.child_tok(parent, child_idx - 1))
        .flatten()
        .filter(|&t| is_punct(tree, t, b"---"))
}

pub(super) fn is_empty_null_scalar(tree: &CstTree, val_nid: NodeId) -> bool {
    tree.is_kind(val_nid, SK::SCALAR)
        && scalar_payload_token(tree, val_nid)
            .is_some_and(|(_, t)| tree.is_tok_kind(t, TK::NULL) && tree.token_bytes(t).is_empty())
}

pub(super) fn mutate_yaml_decoration(
    tree: &mut CstTree,
    cid: ChildId,
    tok_kind: TK,
    spelled: Option<&str>,
) -> Result<(), EE> {
    let val_nid = resolve_value_node(tree, cid, entry_value_node)?;
    let parent = tree.parent_of(val_nid);
    if matches!(tree.kind_of(parent), Some(SK::ENTRY | SK::YAML_MERGE_KEY))
        && entry_colon_token(tree, parent).is_none()
    {
        return Err(EE::LayoutConflict);
    }
    if !matches!(
        tree.kind_of(val_nid),
        Some(SK::SCALAR | SK::MAPPING | SK::SEQUENCE)
    ) {
        return Err(EE::InvalidTarget);
    }
    if tree.is_kind(val_nid, SK::MAPPING)
        && tree.node_has_flag(val_nid, NF::FLOW)
        && !is_delimited_flow_container(tree, val_nid)
    {
        return Err(EE::LayoutConflict);
    }
    if tok_kind == TK::TAG
        && let Some(text) = spelled
        && tree.is_kind(val_nid, SK::SCALAR)
        && let Some((_, pt)) = scalar_payload_token(tree, val_nid)
    {
        check_scalar_tag_compat(
            tree,
            val_nid,
            text.as_bytes(),
            tree.token_bytes(pt),
            token_style(tree, pt),
            node_base_indent_col(tree, val_nid),
        )?;
    }
    let existing = tree
        .children_of(val_nid)
        .iter()
        .position(|c| c.as_token().is_some_and(|t| tree.is_tok_kind(t, tok_kind)));
    let empty_null = is_empty_null_scalar(tree, val_nid);
    BatchEditor::run(tree, |ed| {
        match (existing, spelled) {
            (Some(slot), Some(text)) => {
                let tid = ed
                    .tree()
                    .child_tok(val_nid, slot)
                    .ok_or(EE::InvalidTarget)?;
                ed.replace_token_bytes_in(val_nid, tid, text.as_bytes().to_vec());
            }
            (Some(slot), None) => {
                let t = ed.tree();
                let tid = t.child_tok(val_nid, slot).ok_or(EE::InvalidTarget)?;
                let (had_nl, removed_lead) = (
                    has_nl(t.trailing_trivia(tid)),
                    t.leading_trivia(tid).to_vec(),
                );
                let rem_decs: Vec<TokenId> = node_decorations(t, val_nid)
                    .into_iter()
                    .filter(|&x| x != tid)
                    .collect();
                let next_after = (slot == 0 && !removed_lead.is_empty())
                    .then(|| {
                        t.children_of(val_nid).get(1).and_then(|c| {
                            c.as_token()
                                .map(|tok| (val_nid, tok))
                                .or_else(|| c.as_node().and_then(|n| t.first_token_with_owner(n)))
                        })
                    })
                    .flatten();
                ed.remove_child(val_nid, slot);
                if let Some((o, tok)) = next_after {
                    prepend_lead(ed, o, tok, removed_lead);
                }
                if had_nl && (is_block_container(ed.tree(), val_nid) || empty_null) {
                    let nl = detect_newline_with_ancestors(ed.tree(), val_nid);
                    if let Some(&surv) = rem_decs.last() {
                        ensure_trailing_nl(ed, val_nid, surv, nl, true)?;
                    } else if let Some(sep) = entry_sep_token(ed.tree(), parent) {
                        ensure_trailing_nl(ed, parent, sep, nl, true)?;
                    }
                } else if empty_null
                    && rem_decs.is_empty()
                    && let Some(sep) = entry_colon_token(ed.tree(), parent)
                {
                    let t = ed.tree();
                    let is_sep =
                        |p: &TriviaPiece| p.kind() == TrK::Newline || p.kind().is_horizontal_ws();
                    let pt = scalar_payload_token(t, val_nid).map(|(_, p)| p);
                    let pt_ok = pt.is_none_or(|p| {
                        t.leading_trivia(p)
                            .first()
                            .or_else(|| t.trailing_trivia(p).first())
                            .is_none_or(is_sep)
                    });
                    let pt_empty = pt.is_none_or(|p| {
                        t.leading_trivia(p).is_empty() && t.trailing_trivia(p).is_empty()
                    });
                    let next_ok = !pt_empty
                        || child_slot(t, parent, val_nid).is_some_and(|ci| {
                            find_next_token_in_doc(t, parent, ci).is_none_or(|(_, nt)| {
                                t.leading_trivia(nt).first().map_or_else(
                                    || {
                                        t.is_tok_kind(nt, TK::EOF)
                                            || matches!(t.token_bytes(nt), b"," | b"}" | b"]")
                                    },
                                    is_sep,
                                )
                            })
                        });
                    if pt_ok && next_ok {
                        let mut tr = t.trailing_trivia(sep).to_vec();
                        pop_trailing_hws(&mut tr);
                        ed.set_trail(parent, sep, tr);
                    }
                }
            }
            (None, Some(text)) => {
                let t = ed.tree();
                let (nl, existing_decs, is_block_c) = (
                    detect_newline_with_ancestors(t, val_nid),
                    node_decorations(t, val_nid),
                    is_block_container(t, val_nid),
                );
                if is_block_c
                    && t.is_kind(val_nid, SK::MAPPING)
                    && DF::first_item_index(t, val_nid)
                        .and_then(|fi| t.child_node(val_nid, fi))
                        .and_then(|fe| entry_key_node(t, fe))
                        .is_some_and(|fk| !node_decorations(t, fk).is_empty())
                {
                    return Err(EE::LayoutConflict);
                }
                let no_decs = existing_decs.is_empty();
                let compact_seq_block = is_block_c && no_decs && is_compact_in_seq_item(t, val_nid);
                let mut stolen_sep_trail = None;
                if no_decs && let Some(sep) = entry_sep_token(t, parent) {
                    let stolen =
                        reconcile_prev_sep_trivia(ed, parent, sep, is_block_c || empty_null)?;
                    if empty_null {
                        stolen_sep_trail = stolen;
                    }
                } else if no_decs
                    && let Some(cidx) = child_slot(t, parent, val_nid)
                    && let Some(dm) = doc_start_marker(t, parent, cidx)
                {
                    ensure_doc_marker_sep(ed, parent, dm, false, nl)?;
                }
                let mut nt_lead = Vec::new();
                if let Some((fo, ft)) = ed.tree().first_token_with_owner(val_nid) {
                    let fl = ed.tree().leading_trivia(ft).to_vec();
                    if !is_block_c || !no_decs {
                        if !fl.is_empty() {
                            nt_lead = fl;
                            if !ed.tree().node_has_flag(val_nid, NF::FLOW)
                                && empty_lead_needs_nl(ed.tree(), &nt_lead)
                            {
                                nt_lead.push(ed.nl(nl)?);
                            }
                            ed.set_lead(fo, ft, Vec::new());
                        }
                    } else if fl.first().is_some_and(|p| p.kind() == TrK::Other) {
                        nt_lead.push(fl[0]);
                        ed.set_lead(fo, ft, fl[1..].to_vec());
                    }
                }
                let mut trail = if is_block_c && no_decs {
                    vec![ed.nl(nl)?]
                } else if empty_null && no_decs {
                    if let Some(st) = stolen_sep_trail {
                        st
                    } else if scalar_payload_token(ed.tree(), val_nid).is_some_and(|(_, pt)| {
                        ed.tree()
                            .trailing_trivia(pt)
                            .first()
                            .is_some_and(|p| p.kind().is_comment())
                    }) {
                        vec![ed.sp()?]
                    } else {
                        Vec::new()
                    }
                } else {
                    vec![ed.sp()?]
                };
                let t = ed.tree();
                if empty_null
                    && no_decs
                    && !t.node_has_flag(val_nid, NF::FLOW)
                    && !has_nl(&trail)
                    && scalar_payload_token(t, val_nid)
                        .is_none_or(|(_, pt)| !has_nl(t.trailing_trivia(pt)))
                    && child_slot(t, parent, val_nid)
                        .is_some_and(|cidx| next_token_needs_nl(t, parent, cidx))
                {
                    trail.push(ed.nl(nl)?);
                }
                if compact_seq_block {
                    prepend_first_token_indent(ed, val_nid, block_indent_col(ed.tree(), val_nid))?;
                }
                let nt = ed.synth_tok(tok_kind, 0, text.as_bytes(), &nt_lead, &trail)?;
                ed.insert_child(val_nid, 0, nt);
            }
            (None, None) => {}
        }
        Ok(())
    })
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

pub(super) fn guard_yaml_root_bom(tree: &mut CstTree) -> Result<(), EE> {
    if let Some((owner, tid)) = first_rendered_token(tree, tree.root())
        && tree.leading_trivia(tid).is_empty()
        && tree.token_bytes(tid).starts_with(b"\xEF\xBB\xBF")
    {
        let nl = detect_newline_with_ancestors(tree, owner);
        BatchEditor::run(tree, |ed| {
            let nl_tr = ed.nl(nl)?;
            ed.set_lead(owner, tid, vec![nl_tr]);
            Ok(())
        })?;
    }
    Ok(())
}
