//! YAML 1.2 layout converters (`flow_to_block`, `block_to_flow`) and cross-spec JSON exporter.

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

use super::build::{
    MAX_BUILD_DEPTH, clone_node_decorations, is_block_scalar_node, push_spaces_trivia,
    shift_multiline_scalars,
};
use super::project::{decode_scalar_token, project_yaml_tape};
use super::scalar::{QuotingPolicy, YamlScalarStyle, format_double_quoted, needs_quoting};
use super::{
    detect_token_style, entry_colon_token, entry_key_node, entry_value_node,
    extract_same_line_comments, flow_open_punct_index, is_block_container, item_dash_token,
    node_anchor_token, node_base_indent_col, node_decorations, pack_yaml_meta,
    scalar_payload_token, subtree_has_comments,
};
use crate::model::cst::editor::BatchEditor;
use crate::model::cst::helpers::{
    clone_subtree, detect_newline_with_ancestors, format_quoted_string,
};
use crate::model::cst::layout::{DelimitedFlow, EditError, IndentedBlock, QuoteStyle};
use crate::model::cst::tree::{
    ChildId, CstTree, NodeId, TokenId, TriviaKind, TriviaPiece, node_flags, token_flags,
};
use crate::model::cst::{CstLimitError, SyntaxKind, TokenKind};
use crate::model::facts::FactMask;
use crate::model::{NodeKind, TreeTape};

/// Converts a YAML flow collection (`{...}` / `[...]`) subtree into indented block layout,
/// preserving anchors, tags, and comments (including Zone 4 footer comments).
pub(crate) fn format_flow_to_block(
    ed: &mut BatchEditor<'_>,
    target: NodeId,
    indent_step: usize,
) -> Result<(), EditError> {
    let step = indent_step.max(1);
    if !ed
        .tree()
        .node(target)
        .is_some_and(|n| n.syntax_kind().is_collection())
    {
        return Err(EditError::InvalidTarget);
    }
    let parent = NodeId(
        ed.tree()
            .node(target)
            .ok_or(EditError::InvalidTarget)?
            .parent,
    );
    if ed
        .tree()
        .node(parent)
        .is_some_and(|n| n.has_flag(node_flags::FLOW))
    {
        return Err(EditError::LayoutConflict);
    }
    if DelimitedFlow::item_indices(ed.tree(), target).is_empty() {
        return Ok(());
    }
    let nl = detect_newline_with_ancestors(ed.tree(), target);
    let is_nested = ed
        .tree()
        .node(parent)
        .is_some_and(|n| n.syntax_kind().is_entry_or_item());
    let base_col = if is_nested {
        if let Some(sep) =
            entry_colon_token(ed.tree(), parent).or_else(|| item_dash_token(ed.tree(), parent))
        {
            let mut tr = ed.tree().trailing_trivia(sep).to_vec();
            while tr.last().is_some_and(|p| p.kind().is_horizontal_ws()) {
                tr.pop();
            }
            if !tr.iter().any(|p| p.kind() == TriviaKind::Newline) {
                if let Some(lt) = ed.tree().last_token(target) {
                    tr.extend(extract_same_line_comments(ed.tree(), lt));
                }
                tr.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
                ed.replace_trivia_in(parent, sep, None, Some(tr));
            }
        }
        node_base_indent_col(ed.tree(), parent) + step
    } else {
        node_base_indent_col(ed.tree(), target)
    };

    let built = build_block_from_node(ed, target, base_col, step, nl, 0)?;
    if !is_nested && let Some((fo, ft)) = ed.tree().first_token_with_owner(built) {
        let mut prefix = Vec::new();
        if let Some(old_ft) = ed.tree().first_token(target)
            && let Some(&first_tr) = ed.tree().leading_trivia(old_ft).first()
            && first_tr.kind() == TriviaKind::Other
        {
            prefix.push(first_tr);
        }
        if prefix.is_empty()
            && ed.tree().leading_trivia(ft).is_empty()
            && ed.tree().token_bytes(ft).starts_with(b"\xEF\xBB\xBF")
        {
            prefix.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
        }
        if !prefix.is_empty() {
            prefix.extend_from_slice(ed.tree().leading_trivia(ft));
            ed.replace_trivia_in(fo, ft, Some(prefix), None);
        }
    }
    let cid = ChildId::node(target)?;
    let slot = ed
        .tree()
        .children_of(parent)
        .iter()
        .position(|&c| c == cid)
        .ok_or(EditError::InvalidTarget)?;
    ed.replace_subtree(parent, slot, ChildId::node(built)?);
    Ok(())
}

fn build_block_from_node(
    ed: &mut BatchEditor<'_>,
    nid: NodeId,
    col: usize,
    step: usize,
    nl: &'static [u8],
    depth: usize,
) -> Result<NodeId, EditError> {
    if depth >= MAX_BUILD_DEPTH {
        return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
    }
    let kind = ed
        .tree()
        .node(nid)
        .ok_or(EditError::InvalidTarget)?
        .syntax_kind();
    let items = if kind.is_collection() {
        DelimitedFlow::item_indices(ed.tree(), nid)
    } else {
        Vec::new()
    };
    if !kind.is_collection() || items.is_empty() {
        let trail = vec![ed.make_synth_trivia(TriviaKind::Newline, nl)?];
        return clone_subtree(ed, None, nid, None, &[], &trail);
    }

    let decs = node_decorations(ed.tree(), nid);
    let mut dec_lead = Vec::new();
    push_spaces_trivia(ed, col, false, &mut dec_lead)?;
    let dec_nl = ed.make_synth_trivia(TriviaKind::Newline, nl)?;
    let (_, mut children) = clone_node_decorations(ed, &decs, &dec_lead, &[dec_nl])?;

    let entry_nids: Vec<NodeId> = items
        .iter()
        .filter_map(|&idx| ed.tree().children_of(nid)[idx].as_node())
        .collect();
    let banner: Vec<Vec<u8>> = flow_open_punct_index(ed.tree(), nid)
        .and_then(|oi| ed.tree().children_of(nid)[oi].as_token())
        .map(|ot| {
            ed.tree()
                .trailing_trivia(ot)
                .iter()
                .filter(|p| p.kind().is_comment())
                .map(|&p| ed.tree().trivia_bytes(p).to_vec())
                .collect()
        })
        .unwrap_or_default();
    let footer_comments: Vec<Vec<u8>> = ed
        .tree()
        .children_of(nid)
        .last()
        .and_then(|c| c.as_token())
        .filter(|&t| matches!(ed.tree().token_bytes(t), b"}" | b"]"))
        .map(|ct| {
            ed.tree()
                .leading_trivia(ct)
                .iter()
                .filter(|p| p.kind().is_comment())
                .map(|&p| ed.tree().trivia_bytes(p).to_vec())
                .collect()
        })
        .unwrap_or_default();

    let total_entries = entry_nids.len();
    let mut has_merge = false;
    for (pos, en) in entry_nids.into_iter().enumerate() {
        let ek = ed
            .tree()
            .node(en)
            .ok_or(EditError::InvalidTarget)?
            .syntax_kind();
        has_merge |= ek == SyntaxKind::YAML_MERGE_KEY;
        let skip_comma = DelimitedFlow::item_comma_token(ed.tree(), en);

        let mut entry_lead = Vec::new();
        if pos == 0 {
            for cb in &banner {
                push_spaces_trivia(ed, col, false, &mut entry_lead)?;
                entry_lead.push(ed.make_synth_trivia(TriviaKind::LineComment, cb)?);
                entry_lead.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
            }
        }
        if let Some(ft) = ed.tree().first_token(en) {
            let cs: Vec<Vec<u8>> = ed
                .tree()
                .leading_trivia(ft)
                .iter()
                .filter(|p| p.kind().is_comment())
                .map(|&p| ed.tree().trivia_bytes(p).to_vec())
                .collect();
            for cb in cs {
                push_spaces_trivia(ed, col, false, &mut entry_lead)?;
                entry_lead.push(ed.make_synth_trivia(TriviaKind::LineComment, &cb)?);
                entry_lead.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
            }
        }
        push_spaces_trivia(ed, col, false, &mut entry_lead)?;

        let mut inline_tr = Vec::new();
        let mut seen = Vec::new();
        for tok in [ed.tree().last_token(en), skip_comma].into_iter().flatten() {
            for p in extract_same_line_comments(ed.tree(), tok) {
                if p.kind().is_comment() {
                    let b = ed.tree().trivia_bytes(p).to_vec();
                    if !seen.contains(&b) {
                        seen.push(b);
                    }
                }
            }
        }
        for cb in seen {
            inline_tr.push(ed.make_synth_trivia(TriviaKind::Space, b" ")?);
            inline_tr.push(ed.make_synth_trivia(TriviaKind::LineComment, &cb)?);
        }

        let val_nid = entry_value_node(ed.tree(), en).ok_or(EditError::InvalidTarget)?;
        let val_block = ed
            .tree()
            .node(val_nid)
            .is_some_and(|n| n.syntax_kind().is_collection())
            && !DelimitedFlow::item_indices(ed.tree(), val_nid).is_empty();
        let (sep_tr, new_val) = if val_block {
            let mut st = inline_tr;
            st.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
            (
                st,
                build_block_from_node(ed, val_nid, col + step, step, nl, depth + 1)?,
            )
        } else {
            let st = vec![ed.make_synth_trivia(TriviaKind::Space, b" ")?];
            let val_is_bs = is_block_scalar_node(ed.tree(), val_nid);
            let bs_ends_nl = val_is_bs
                && ed.tree().last_token(val_nid).is_some_and(|t| {
                    matches!(ed.tree().token_bytes(t).last(), Some(b'\n' | b'\r'))
                });
            let vt = if bs_ends_nl
                || (val_is_bs && pos + 1 == total_entries && footer_comments.is_empty())
            {
                Vec::new()
            } else {
                if val_is_bs {
                    return Err(EditError::LayoutConflict);
                }
                let mut vt = inline_tr;
                vt.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
                vt
            };
            let old_col = node_base_indent_col(ed.tree(), en);
            let delta = col as isize - old_col as isize;
            let cloned = clone_subtree(ed, None, val_nid, None, &[], &vt)?;
            let min_flow = col + 1;
            if val_is_bs {
                if delta != 0 {
                    IndentedBlock::shift_indent_delta(ed, cloned, delta, min_flow, false)?;
                }
            } else {
                shift_and_clamp_leaf_tokens(ed, cloned, delta, min_flow)?;
            }
            shift_multiline_scalars(ed, cloned, delta, min_flow)?;
            (st, cloned)
        };

        let new_en = if kind == SyntaxKind::MAPPING {
            let kn = entry_key_node(ed.tree(), en).ok_or(EditError::InvalidTarget)?;
            let k_kids = ed.tree().children_of(kn);
            let key_is_multiline = k_kids.iter().enumerate().any(|(i, c)| {
                let Some(tid) = c.as_token() else {
                    return true;
                };
                let tb = ed.tree().token_bytes(tid);
                tb.contains(&b'\n')
                    || tb.contains(&b'\r')
                    || (i + 1 < k_kids.len()
                        && ed
                            .tree()
                            .trailing_trivia(tid)
                            .iter()
                            .any(|p| p.kind() == TriviaKind::Newline))
            });
            if ed
                .tree()
                .node(kn)
                .is_some_and(|n| n.syntax_kind().is_collection())
                || key_is_multiline
                || (pos == 0 && !decs.is_empty() && !node_decorations(ed.tree(), kn).is_empty())
            {
                return Err(EditError::LayoutConflict);
            }
            let colon_needs_sp = ed
                .tree()
                .children_of(kn)
                .iter()
                .rev()
                .find_map(|c| {
                    let tid = c.as_token()?;
                    (!ed.tree().token_bytes(tid).is_empty()).then_some(tid)
                })
                .is_some_and(|tid| {
                    ed.tree().token(tid).is_some_and(|t| {
                        matches!(
                            t.token_kind(),
                            TokenKind::ANCHOR | TokenKind::TAG | TokenKind::ALIAS
                        )
                    }) && !ed
                        .tree()
                        .trailing_trivia(tid)
                        .iter()
                        .any(|p| p.kind().is_horizontal_ws())
                });
            let new_k = clone_subtree(ed, None, kn, None, &entry_lead, &[])?;
            let colon_lead = if colon_needs_sp {
                vec![ed.make_synth_trivia(TriviaKind::Space, b" ")?]
            } else {
                Vec::new()
            };
            let colon = ed.alloc_synth_token(TokenKind::PUNCT, 0, b":", &colon_lead, &sep_tr)?;
            ed.alloc_synth_node(
                ek,
                0,
                0,
                &[
                    ChildId::node(new_k)?,
                    ChildId::token(colon)?,
                    ChildId::node(new_val)?,
                ],
            )?
        } else {
            let dash = ed.alloc_synth_token(TokenKind::PUNCT, 0, b"-", &entry_lead, &sep_tr)?;
            ed.alloc_synth_node(
                SyntaxKind::ITEM,
                0,
                0,
                &[ChildId::token(dash)?, ChildId::node(new_val)?],
            )?
        };
        children.push(ChildId::node(new_en)?);
    }

    let meta = pack_yaml_meta(
        col.min(u16::MAX as usize) as u16,
        if kind == SyntaxKind::SEQUENCE {
            step.min(u16::MAX as usize) as u16
        } else {
            0
        },
    );
    let built = ed.alloc_synth_node(
        kind,
        if has_merge { node_flags::MERGED_MAP } else { 0 },
        meta,
        &children,
    )?;
    if !footer_comments.is_empty()
        && let Some((owner, lt)) = ed.tree().last_token_with_owner(built)
    {
        let mut tr = ed.tree().trailing_trivia(lt).to_vec();
        if !matches!(ed.tree().token_bytes(lt).last(), Some(b'\n' | b'\r'))
            && !tr.iter().any(|p| p.kind() == TriviaKind::Newline)
        {
            tr.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
        }
        for cb in footer_comments {
            push_spaces_trivia(ed, col, false, &mut tr)?;
            tr.push(ed.make_synth_trivia(TriviaKind::LineComment, &cb)?);
            tr.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
        }
        ed.replace_trivia_in(owner, lt, None, Some(tr));
    }
    Ok(built)
}

/// Shifts and clamps continuation-line indentation for all tokens inside a leaf or empty-flow
/// value placed inside a block entry/item (e.g. a decorated scalar whose payload begins on a new
/// line after `&anchor\n` or an empty multiline flow container `{\n}`).
fn shift_and_clamp_leaf_tokens(
    ed: &mut BatchEditor<'_>,
    subtree: NodeId,
    delta: isize,
    min_col: usize,
) -> Result<(), EditError> {
    let mut stack = vec![(subtree, ChildId::node(subtree)?)];
    let mut tokens: Vec<(NodeId, TokenId)> = Vec::new();
    while let Some((owner, cur)) = stack.pop() {
        if let Some(nid) = cur.as_node() {
            for &c in ed.tree().children_of(nid).iter().rev() {
                stack.push((nid, c));
            }
        } else if let Some(tid) = cur.as_token() {
            tokens.push((owner, tid));
        }
    }
    let mut updates: Vec<(NodeId, TokenId, Vec<TriviaPiece>, usize)> = Vec::new();
    let mut prev_nl = false;
    for (owner, tid) in tokens {
        let lead = ed.tree().leading_trivia(tid);
        let bytes = ed.tree().token_bytes(tid);
        let trail = ed.tree().trailing_trivia(tid);

        let mut seg_start = 0usize;
        let mut line_at_start = prev_nl;
        for (i, &p) in lead.iter().enumerate() {
            if p.kind() == TriviaKind::Newline {
                seg_start = i + 1;
                line_at_start = true;
            }
        }
        if line_at_start && !bytes.is_empty() {
            let tail_seg = &lead[seg_start..];
            let mut ws_end = 0usize;
            let mut cur_col = 0usize;
            let mut has_tab = false;
            for &p in tail_seg {
                if p.kind().is_horizontal_ws() {
                    let tb = ed.tree().trivia_bytes(p);
                    has_tab |= tb.contains(&b'\t');
                    cur_col += tb.len();
                    ws_end += 1;
                } else {
                    break;
                }
            }
            let shifted = (cur_col as isize + delta).max(min_col as isize) as usize;
            if shifted != cur_col || has_tab {
                let mut prefix = lead[..seg_start].to_vec();
                prefix.extend_from_slice(&tail_seg[ws_end..]);
                updates.push((owner, tid, prefix, shifted));
            }
        }
        prev_nl = if !trail.is_empty() {
            trail
                .last()
                .is_some_and(|p| p.kind() == TriviaKind::Newline)
        } else if !bytes.is_empty() {
            bytes.ends_with(b"\n") || bytes.ends_with(b"\r")
        } else if !lead.is_empty() {
            lead.last().is_some_and(|p| p.kind() == TriviaKind::Newline)
        } else {
            prev_nl
        };
    }
    for (owner, tid, rest, shifted) in updates {
        let mut new_lead = Vec::new();
        let split_at = rest
            .iter()
            .rposition(|p| p.kind() == TriviaKind::Newline)
            .map_or(0, |i| i + 1);
        new_lead.extend_from_slice(&rest[..split_at]);
        push_spaces_trivia(ed, shifted, false, &mut new_lead)?;
        new_lead.extend_from_slice(&rest[split_at..]);
        ed.replace_trivia_in(owner, tid, Some(new_lead), None);
    }
    Ok(())
}

/// Collapses a YAML block collection subtree into compact flow layout (`{...}` / `[...]`),
/// returning [`EditError::LayoutConflict`] if internal `#` comments would be lost.
pub(crate) fn format_block_to_flow(
    ed: &mut BatchEditor<'_>,
    target: NodeId,
) -> Result<(), EditError> {
    if !ed
        .tree()
        .node(target)
        .is_some_and(|n| n.syntax_kind().is_collection())
    {
        return Err(EditError::InvalidTarget);
    }
    let parent = NodeId(
        ed.tree()
            .node(target)
            .ok_or(EditError::InvalidTarget)?
            .parent,
    );
    let is_nested = ed
        .tree()
        .node(parent)
        .is_some_and(|n| n.syntax_kind().is_entry_or_item());
    if subtree_has_comments(ed.tree(), target, is_nested) {
        return Err(EditError::LayoutConflict);
    }
    let nl = detect_newline_with_ancestors(ed.tree(), target);
    if is_nested
        && let Some(sep) =
            entry_colon_token(ed.tree(), parent).or_else(|| item_dash_token(ed.tree(), parent))
    {
        if ed
            .tree()
            .trailing_trivia(sep)
            .iter()
            .any(|p| p.kind().is_comment())
        {
            return Err(EditError::LayoutConflict);
        }
        let sp = ed.make_synth_trivia(TriviaKind::Space, b" ")?;
        ed.replace_trivia_in(parent, sep, None, Some(vec![sp]));
    }
    let outer_lead = if !is_nested {
        ed.tree()
            .first_token(target)
            .map(|t| ed.tree().leading_trivia(t).to_vec())
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let mut outer_trail = Vec::new();
    let had_nl = ed.tree().last_token(target).is_some_and(|lt| {
        outer_trail.extend(extract_same_line_comments(ed.tree(), lt));
        ed.tree()
            .trailing_trivia(lt)
            .iter()
            .any(|p| p.kind() == TriviaKind::Newline)
            || matches!(ed.tree().token_bytes(lt).last(), Some(b'\n' | b'\r'))
    });
    if outer_trail.first().is_some_and(|p| p.kind().is_comment()) {
        outer_trail.insert(0, ed.make_synth_trivia(TriviaKind::Space, b" ")?);
    }
    if had_nl || is_block_container(ed.tree(), target) {
        outer_trail.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
    }

    let flow_node = build_flow_from_node(ed, target, &outer_lead, &outer_trail, false, 0)?;
    let cid = ChildId::node(target)?;
    let slot = ed
        .tree()
        .children_of(parent)
        .iter()
        .position(|&c| c == cid)
        .ok_or(EditError::InvalidTarget)?;
    ed.replace_subtree(parent, slot, ChildId::node(flow_node)?);
    Ok(())
}

pub(super) fn build_flow_from_node(
    ed: &mut BatchEditor<'_>,
    nid: NodeId,
    lead: &[TriviaPiece],
    trail: &[TriviaPiece],
    strip_root_anchor: bool,
    depth: usize,
) -> Result<NodeId, EditError> {
    if depth >= MAX_BUILD_DEPTH {
        return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
    }
    let kind = ed
        .tree()
        .node(nid)
        .ok_or(EditError::InvalidTarget)?
        .syntax_kind();
    let anchor_to_skip = strip_root_anchor
        .then(|| node_anchor_token(ed.tree(), nid))
        .flatten();
    let decs: Vec<_> = node_decorations(ed.tree(), nid)
        .into_iter()
        .filter(|&t| Some(t) != anchor_to_skip)
        .collect();
    let sp = ed.make_synth_trivia(TriviaKind::Space, b" ")?;
    let (body_lead, mut kids) = clone_node_decorations(ed, &decs, lead, &[sp])?;

    match kind {
        SyntaxKind::SCALAR => {
            let (_, tid) = scalar_payload_token(ed.tree(), nid).ok_or(EditError::InvalidTarget)?;
            let tok = *ed.tree().token(tid).ok_or(EditError::InvalidTarget)?;
            let raw = ed.tree().token_bytes(tid).to_vec();
            let style = detect_token_style(&tok, Some(&raw));
            let (nk, nf, nb) = match style {
                Some(st @ (YamlScalarStyle::Literal | YamlScalarStyle::Folded)) => {
                    let dec =
                        decode_scalar_token(&raw, st, node_base_indent_col(ed.tree(), nid))?.bytes;
                    let s = core::str::from_utf8(&dec).map_err(|_| EditError::SyntaxError)?;
                    (
                        TokenKind::STRING,
                        token_flags::DOUBLE_QUOTED,
                        format_double_quoted(s),
                    )
                }
                Some(YamlScalarStyle::Plain)
                    if raw.iter().any(|&b| {
                        matches!(b, b'\n' | b'\r' | b',' | b'[' | b']' | b'{' | b'}')
                    }) =>
                {
                    let dec = decode_scalar_token(&raw, YamlScalarStyle::Plain, 0)?.bytes;
                    let s = core::str::from_utf8(&dec).map_err(|_| EditError::SyntaxError)?;
                    if needs_quoting(s, true, false, QuotingPolicy::Yaml11Safe) {
                        (
                            TokenKind::STRING,
                            token_flags::DOUBLE_QUOTED,
                            format_double_quoted(s),
                        )
                    } else {
                        (TokenKind::SCALAR, 0, dec)
                    }
                }
                None => (TokenKind::NULL, 0, b"null".to_vec()),
                _ => (tok.token_kind(), tok.flags, raw),
            };
            kids.push(ChildId::token(
                ed.alloc_synth_token(nk, nf, &nb, &body_lead, trail)?,
            )?);
            Ok(ed.alloc_synth_node(SyntaxKind::SCALAR, node_flags::FLOW, 0, &kids)?)
        }
        SyntaxKind::YAML_ALIAS => clone_subtree(ed, None, nid, None, lead, trail),
        SyntaxKind::MAPPING | SyntaxKind::SEQUENCE => {
            let is_map = kind == SyntaxKind::MAPPING;
            let entries: Vec<NodeId> = DelimitedFlow::item_indices(ed.tree(), nid)
                .into_iter()
                .filter_map(|i| ed.tree().children_of(nid)[i].as_node())
                .collect();
            kids.push(ChildId::token(ed.alloc_synth_token(
                TokenKind::PUNCT,
                0,
                if is_map { b"{" } else { b"[" },
                &body_lead,
                &[],
            )?)?);
            let mut has_merge = false;
            for (pos, en) in entries.iter().enumerate() {
                let ek = ed
                    .tree()
                    .node(*en)
                    .ok_or(EditError::InvalidTarget)?
                    .syntax_kind();
                has_merge |= ek == SyntaxKind::YAML_MERGE_KEY;
                let vn = entry_value_node(ed.tree(), *en).ok_or(EditError::InvalidTarget)?;
                let mut ekids = if is_map {
                    let kn = entry_key_node(ed.tree(), *en).ok_or(EditError::InvalidTarget)?;
                    let fk = build_flow_from_node(ed, kn, &[], &[], false, depth + 1)?;
                    let sp = ed.make_synth_trivia(TriviaKind::Space, b" ")?;
                    let col = ed.alloc_synth_token(TokenKind::PUNCT, 0, b":", &[], &[sp])?;
                    vec![
                        ChildId::node(fk)?,
                        ChildId::token(col)?,
                        ChildId::node(build_flow_from_node(ed, vn, &[], &[], false, depth + 1)?)?,
                    ]
                } else {
                    vec![ChildId::node(build_flow_from_node(
                        ed,
                        vn,
                        &[],
                        &[],
                        false,
                        depth + 1,
                    )?)?]
                };
                if pos + 1 < entries.len() {
                    let sp = ed.make_synth_trivia(TriviaKind::Space, b" ")?;
                    ekids.push(ChildId::token(ed.alloc_synth_token(
                        TokenKind::PUNCT,
                        0,
                        b",",
                        &[],
                        &[sp],
                    )?)?);
                }
                kids.push(ChildId::node(ed.alloc_synth_node(
                    if is_map { ek } else { SyntaxKind::ITEM },
                    node_flags::FLOW,
                    0,
                    &ekids,
                )?)?);
            }
            kids.push(ChildId::token(ed.alloc_synth_token(
                TokenKind::PUNCT,
                0,
                if is_map { b"}" } else { b"]" },
                &[],
                trail,
            )?)?);
            let flags = node_flags::FLOW | if has_merge { node_flags::MERGED_MAP } else { 0 };
            Ok(ed.alloc_synth_node(kind, flags, 0, &kids)?)
        }
        _ => Err(EditError::InvalidTarget),
    }
}

/// Converts a YAML [`CstTree`] to strict RFC 8259 JSON bytes, returning `(json_bytes, dropped_facts)`.
pub fn convert_yaml_to_json(tree: &CstTree) -> Result<(Vec<u8>, FactMask), EditError> {
    let (tape, facts, _) = project_yaml_tape(tree)?;
    let mut out = Vec::with_capacity(tree.source().len());
    emit_yaml_tape_json(&tape, &mut out)?;
    Ok((out, facts.map_or(FactMask::NONE, |f| f.mask())))
}

/// Iteratively serializes a YAML-projected [`TreeTape`] into strict RFC 8259 JSON bytes.
fn emit_yaml_tape_json(tape: &TreeTape<'_>, out: &mut Vec<u8>) -> Result<(), EditError> {
    if tape.nodes().is_empty() {
        return Ok(());
    }
    enum Frame {
        Array { cur: usize, rem: usize, first: bool },
        Object { cur: usize, rem: usize, first: bool },
        Value(usize),
    }
    let mut stack = vec![Frame::Value(0)];
    let mut buf = Vec::new();
    while let Some(frame) = stack.pop() {
        match frame {
            Frame::Array { cur, rem, first } => {
                if rem == 0 {
                    out.push(b']');
                    continue;
                }
                if !first {
                    out.extend_from_slice(b", ");
                }
                let node = *tape.nodes().get(cur).ok_or(EditError::InvalidTarget)?;
                let next = if node.is_container() {
                    cur + node.n() as usize
                } else {
                    cur + 1
                };
                stack.push(Frame::Array {
                    cur: next,
                    rem: rem - 1,
                    first: false,
                });
                stack.push(Frame::Value(cur));
            }
            Frame::Object { cur, rem, first } => {
                if rem == 0 {
                    out.push(b'}');
                    continue;
                }
                if !first {
                    out.extend_from_slice(b", ");
                }
                let kn = *tape.nodes().get(cur).ok_or(EditError::InvalidTarget)?;
                match kn.kind() {
                    Some(NodeKind::String) => {
                        if !matches!(tape.decode_string(kn, &mut buf), Some(Ok(()))) {
                            return Err(EditError::SyntaxError);
                        }
                        format_quoted_string(
                            core::str::from_utf8(&buf).map_err(|_| EditError::SyntaxError)?,
                            QuoteStyle::Double,
                            out,
                        );
                    }
                    Some(NodeKind::Number) => {
                        let s = core::str::from_utf8(
                            tape.raw_bytes(kn).ok_or(EditError::InvalidTarget)?,
                        )
                        .map_err(|_| EditError::SyntaxError)?;
                        format_quoted_string(s, QuoteStyle::Double, out);
                    }
                    Some(NodeKind::True) => format_quoted_string("true", QuoteStyle::Double, out),
                    Some(NodeKind::False) => format_quoted_string("false", QuoteStyle::Double, out),
                    Some(NodeKind::Null) => format_quoted_string("null", QuoteStyle::Double, out),
                    _ => return Err(EditError::UnspellableValue),
                }
                out.extend_from_slice(b": ");
                let val_idx = cur + 1;
                let vn = *tape.nodes().get(val_idx).ok_or(EditError::InvalidTarget)?;
                let next = if vn.is_container() {
                    val_idx + vn.n() as usize
                } else {
                    val_idx + 1
                };
                stack.push(Frame::Object {
                    cur: next,
                    rem: rem - 1,
                    first: false,
                });
                stack.push(Frame::Value(val_idx));
            }
            Frame::Value(idx) => {
                let node = *tape.nodes().get(idx).ok_or(EditError::InvalidTarget)?;
                match node.kind().ok_or(EditError::InvalidTarget)? {
                    NodeKind::Null => out.extend_from_slice(b"null"),
                    NodeKind::True => out.extend_from_slice(b"true"),
                    NodeKind::False => out.extend_from_slice(b"false"),
                    NodeKind::Number => {
                        out.extend_from_slice(
                            tape.raw_bytes(node).ok_or(EditError::InvalidTarget)?,
                        );
                    }
                    NodeKind::Float => {
                        let f = f64::from_bits(node.lo());
                        if !f.is_finite() {
                            return Err(EditError::UnspellableValue);
                        }
                        out.extend_from_slice(alloc::format!("{f}").as_bytes());
                    }
                    NodeKind::String => {
                        if !matches!(tape.decode_string(node, &mut buf), Some(Ok(()))) {
                            return Err(EditError::SyntaxError);
                        }
                        format_quoted_string(
                            core::str::from_utf8(&buf).map_err(|_| EditError::SyntaxError)?,
                            QuoteStyle::Double,
                            out,
                        );
                    }
                    NodeKind::Array => {
                        let len = tape
                            .container_len(idx as u32)
                            .ok_or(EditError::InvalidTarget)?;
                        out.push(b'[');
                        stack.push(Frame::Array {
                            cur: idx + 1,
                            rem: len as usize,
                            first: true,
                        });
                    }
                    NodeKind::Object => {
                        let len = tape
                            .container_len(idx as u32)
                            .ok_or(EditError::InvalidTarget)?;
                        out.push(b'{');
                        stack.push(Frame::Object {
                            cur: idx + 1,
                            rem: len as usize,
                            first: true,
                        });
                    }
                    _ => return Err(EditError::UnspellableValue),
                }
            }
        }
    }
    Ok(())
}
