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
    detect_token_style, entry_key_node, entry_sep_token, entry_value_node,
    extract_same_line_comments, flow_open_punct_index, is_block_container,
    key_ends_with_unspaced_prop, node_anchor_token, node_base_indent_col, node_decorations,
    pack_yaml_meta, scalar_payload_token, subtree_has_comments,
};
use crate::model::cst::editor::BatchEditor;
use crate::model::cst::helpers::{
    clone_subtree, collect_subtree_tokens, detect_newline_with_ancestors, emit_tape_json,
    ends_with_nl_byte, has_comment, has_nl, node_parent_and_slot, pop_trailing_hws,
};
use crate::model::cst::layout::{DelimitedFlow, EditError, IndentedBlock};
use crate::model::cst::tree::{
    ChildId, CstTree, NodeId, TriviaKind, TriviaPiece, node_flags, token_flags,
};
use crate::model::cst::{CstLimitError, SyntaxKind, TokenKind};
use crate::model::facts::FactMask;

fn push_indented_comments(
    ed: &mut BatchEditor<'_>,
    comments: &[Vec<u8>],
    col: usize,
    nl: &[u8],
    out: &mut Vec<TriviaPiece>,
) -> Result<(), EditError> {
    for cb in comments {
        push_spaces_trivia(ed, col, false, out)?;
        out.push(ed.make_synth_trivia(TriviaKind::LineComment, cb)?);
        out.push(ed.nl(nl)?);
    }
    Ok(())
}

fn collect_comments(tree: &CstTree, trivia: &[TriviaPiece]) -> Vec<Vec<u8>> {
    trivia
        .iter()
        .filter(|p| p.kind().is_comment())
        .map(|&p| tree.trivia_bytes(p).to_vec())
        .collect()
}

pub(crate) fn format_flow_to_block(
    ed: &mut BatchEditor<'_>,
    target: NodeId,
    indent_step: usize,
) -> Result<(), EditError> {
    let step = indent_step.max(1);
    if !ed
        .tree()
        .kind_of(target)
        .is_some_and(SyntaxKind::is_collection)
    {
        return Err(EditError::InvalidTarget);
    }
    let (parent, slot) = node_parent_and_slot(ed.tree(), target)?;
    if ed.tree().node_has_flag(parent, node_flags::FLOW) {
        return Err(EditError::LayoutConflict);
    }
    if DelimitedFlow::first_item_index(ed.tree(), target).is_none() {
        return Ok(());
    }
    let nl = detect_newline_with_ancestors(ed.tree(), target);
    let is_nested = ed
        .tree()
        .kind_of(parent)
        .is_some_and(SyntaxKind::is_entry_or_item);
    let base_col = if is_nested {
        if let Some(sep) = entry_sep_token(ed.tree(), parent) {
            let mut tr = ed.tree().trailing_trivia(sep).to_vec();
            pop_trailing_hws(&mut tr);
            if !has_nl(&tr) {
                if let Some(lt) = ed.tree().last_token(target) {
                    tr.extend(extract_same_line_comments(ed.tree(), lt));
                }
                tr.push(ed.nl(nl)?);
                ed.set_trail(parent, sep, tr);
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
        } else if ed.tree().leading_trivia(ft).is_empty()
            && ed.tree().token_bytes(ft).starts_with(b"\xEF\xBB\xBF")
        {
            prefix.push(ed.nl(nl)?);
        }
        if !prefix.is_empty() {
            prefix.extend_from_slice(ed.tree().leading_trivia(ft));
            ed.set_lead(fo, ft, prefix);
        }
    }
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
    let kind = ed.tree().kind_of(nid).ok_or(EditError::InvalidTarget)?;
    let items = if kind.is_collection() {
        DelimitedFlow::item_indices(ed.tree(), nid)
    } else {
        Vec::new()
    };
    if !kind.is_collection() || items.is_empty() {
        let trail = vec![ed.nl(nl)?];
        return clone_subtree(ed, None, nid, None, &[], &trail);
    }

    let decs = node_decorations(ed.tree(), nid);
    let mut dec_lead = Vec::new();
    push_spaces_trivia(ed, col, false, &mut dec_lead)?;
    let dec_nl = ed.nl(nl)?;
    let (_, mut children) = clone_node_decorations(ed, &decs, &dec_lead, &[dec_nl])?;

    let entry_nids: Vec<NodeId> = items
        .iter()
        .filter_map(|&idx| ed.tree().children_of(nid)[idx].as_node())
        .collect();
    let banner = flow_open_punct_index(ed.tree(), nid)
        .and_then(|oi| ed.tree().children_of(nid)[oi].as_token())
        .map(|ot| collect_comments(ed.tree(), ed.tree().trailing_trivia(ot)))
        .unwrap_or_default();
    let footer_comments = ed
        .tree()
        .last_child_token(nid)
        .filter(|&t| matches!(ed.tree().token_bytes(t), b"}" | b"]"))
        .map(|ct| collect_comments(ed.tree(), ed.tree().leading_trivia(ct)))
        .unwrap_or_default();

    let (total_entries, mut has_merge) = (entry_nids.len(), false);
    for (pos, en) in entry_nids.into_iter().enumerate() {
        let ek = ed.tree().kind_of(en).ok_or(EditError::InvalidTarget)?;
        has_merge |= ek == SyntaxKind::YAML_MERGE_KEY;
        let skip_comma = DelimitedFlow::item_comma_token(ed.tree(), en);

        let mut entry_lead = Vec::new();
        if pos == 0 {
            push_indented_comments(ed, &banner, col, nl, &mut entry_lead)?;
        }
        if let Some(ft) = ed.tree().first_token(en) {
            let cs = collect_comments(ed.tree(), ed.tree().leading_trivia(ft));
            push_indented_comments(ed, &cs, col, nl, &mut entry_lead)?;
        }
        push_spaces_trivia(ed, col, false, &mut entry_lead)?;

        let (mut inline_tr, mut seen) = (Vec::new(), Vec::new());
        for tok in [ed.tree().last_token(en), skip_comma].into_iter().flatten() {
            for p in extract_same_line_comments(ed.tree(), tok)
                .into_iter()
                .filter(|p| p.kind().is_comment())
            {
                let b = ed.tree().trivia_bytes(p).to_vec();
                if !seen.contains(&b) {
                    seen.push(b);
                }
            }
        }
        for cb in seen {
            inline_tr.push(ed.sp()?);
            inline_tr.push(ed.make_synth_trivia(TriviaKind::LineComment, &cb)?);
        }

        let val_nid = entry_value_node(ed.tree(), en).ok_or(EditError::InvalidTarget)?;
        let val_block = ed
            .tree()
            .kind_of(val_nid)
            .is_some_and(SyntaxKind::is_collection)
            && DelimitedFlow::first_item_index(ed.tree(), val_nid).is_some();
        let (sep_tr, new_val) = if val_block {
            let mut st = inline_tr;
            st.push(ed.nl(nl)?);
            (
                st,
                build_block_from_node(ed, val_nid, col + step, step, nl, depth + 1)?,
            )
        } else {
            let st = vec![ed.sp()?];
            let val_is_bs = is_block_scalar_node(ed.tree(), val_nid);
            let bs_ends_nl = val_is_bs
                && ed
                    .tree()
                    .last_token(val_nid)
                    .is_some_and(|t| ends_with_nl_byte(ed.tree().token_bytes(t)));
            let vt = if bs_ends_nl
                || (val_is_bs && pos + 1 == total_entries && footer_comments.is_empty())
            {
                Vec::new()
            } else if val_is_bs {
                return Err(EditError::LayoutConflict);
            } else {
                let mut vt = inline_tr;
                vt.push(ed.nl(nl)?);
                vt
            };
            let delta = col as isize - node_base_indent_col(ed.tree(), en) as isize;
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
            let key_ml = k_kids.iter().enumerate().any(|(i, c)| {
                c.as_token().is_none_or(|tid| {
                    let tb = ed.tree().token_bytes(tid);
                    tb.contains(&b'\n')
                        || tb.contains(&b'\r')
                        || (i + 1 < k_kids.len() && has_nl(ed.tree().trailing_trivia(tid)))
                })
            });
            if ed.tree().kind_of(kn).is_some_and(SyntaxKind::is_collection)
                || key_ml
                || (pos == 0 && !decs.is_empty() && !node_decorations(ed.tree(), kn).is_empty())
            {
                return Err(EditError::LayoutConflict);
            }
            let colon_lead = if key_ends_with_unspaced_prop(ed.tree(), kn, false) {
                vec![ed.sp()?]
            } else {
                Vec::new()
            };
            let new_k = clone_subtree(ed, None, kn, None, &entry_lead, &[])?;
            let colon = ed.synth_punct(b":", &colon_lead, &sep_tr)?;
            ed.alloc_synth_node(
                ek,
                0,
                0,
                &[ChildId::node(new_k)?, colon, ChildId::node(new_val)?],
            )?
        } else {
            let dash = ed.synth_punct(b"-", &entry_lead, &sep_tr)?;
            ed.alloc_synth_node(SyntaxKind::ITEM, 0, 0, &[dash, ChildId::node(new_val)?])?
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
        if !ends_with_nl_byte(ed.tree().token_bytes(lt)) && !has_nl(&tr) {
            tr.push(ed.nl(nl)?);
        }
        push_indented_comments(ed, &footer_comments, col, nl, &mut tr)?;
        ed.set_trail(owner, lt, tr);
    }
    Ok(built)
}

fn shift_and_clamp_leaf_tokens(
    ed: &mut BatchEditor<'_>,
    subtree: NodeId,
    delta: isize,
    min_col: usize,
) -> Result<(), EditError> {
    let tokens = collect_subtree_tokens(ed.tree(), subtree);
    let (mut updates, mut prev_nl) = (Vec::new(), false);
    for (owner, tid) in tokens {
        let (lead, bytes, trail) = (
            ed.tree().leading_trivia(tid),
            ed.tree().token_bytes(tid),
            ed.tree().trailing_trivia(tid),
        );
        let seg_start = lead
            .iter()
            .rposition(|p| p.kind() == TriviaKind::Newline)
            .map_or(0, |i| i + 1);
        if (prev_nl || seg_start > 0) && !bytes.is_empty() {
            let tail_seg = &lead[seg_start..];
            let (mut ws_end, mut cur_col, mut has_tab) = (0usize, 0usize, false);
            for &p in tail_seg.iter().take_while(|p| p.kind().is_horizontal_ws()) {
                let tb = ed.tree().trivia_bytes(p);
                has_tab |= tb.contains(&b'\t');
                cur_col += tb.len();
                ws_end += 1;
            }
            let shifted = (cur_col as isize + delta).max(min_col as isize) as usize;
            if shifted != cur_col || has_tab {
                let mut rest = lead[..seg_start].to_vec();
                rest.extend_from_slice(&tail_seg[ws_end..]);
                updates.push((owner, tid, rest, shifted));
            }
        }
        prev_nl = if !trail.is_empty() {
            trail
                .last()
                .is_some_and(|p| p.kind() == TriviaKind::Newline)
        } else if !bytes.is_empty() {
            ends_with_nl_byte(bytes)
        } else if !lead.is_empty() {
            lead.last().is_some_and(|p| p.kind() == TriviaKind::Newline)
        } else {
            prev_nl
        };
    }
    for (owner, tid, rest, shifted) in updates {
        let split_at = rest
            .iter()
            .rposition(|p| p.kind() == TriviaKind::Newline)
            .map_or(0, |i| i + 1);
        let mut new_lead = rest[..split_at].to_vec();
        push_spaces_trivia(ed, shifted, false, &mut new_lead)?;
        new_lead.extend_from_slice(&rest[split_at..]);
        ed.set_lead(owner, tid, new_lead);
    }
    Ok(())
}

pub(crate) fn format_block_to_flow(
    ed: &mut BatchEditor<'_>,
    target: NodeId,
) -> Result<(), EditError> {
    if !ed
        .tree()
        .kind_of(target)
        .is_some_and(SyntaxKind::is_collection)
    {
        return Err(EditError::InvalidTarget);
    }
    let (parent, slot) = node_parent_and_slot(ed.tree(), target)?;
    let is_nested = ed
        .tree()
        .kind_of(parent)
        .is_some_and(SyntaxKind::is_entry_or_item);
    if subtree_has_comments(ed.tree(), target, is_nested) {
        return Err(EditError::LayoutConflict);
    }
    let nl = detect_newline_with_ancestors(ed.tree(), target);
    if is_nested && let Some(sep) = entry_sep_token(ed.tree(), parent) {
        if has_comment(ed.tree().trailing_trivia(sep)) {
            return Err(EditError::LayoutConflict);
        }
        let sp = ed.sp()?;
        ed.set_trail(parent, sep, vec![sp]);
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
        has_nl(ed.tree().trailing_trivia(lt)) || ends_with_nl_byte(ed.tree().token_bytes(lt))
    });
    if outer_trail.first().is_some_and(|p| p.kind().is_comment()) {
        outer_trail.insert(0, ed.sp()?);
    }
    if had_nl || is_block_container(ed.tree(), target) {
        outer_trail.push(ed.nl(nl)?);
    }
    let flow_node = build_flow_from_node(ed, target, &outer_lead, &outer_trail, false, 0)?;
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
    let kind = ed.tree().kind_of(nid).ok_or(EditError::InvalidTarget)?;
    let skip_anc = strip_root_anchor
        .then(|| node_anchor_token(ed.tree(), nid))
        .flatten();
    let decs: Vec<_> = node_decorations(ed.tree(), nid)
        .into_iter()
        .filter(|&t| Some(t) != skip_anc)
        .collect();
    let sp = ed.sp()?;
    let (body_lead, mut kids) = clone_node_decorations(ed, &decs, lead, &[sp])?;

    match kind {
        SyntaxKind::SCALAR => {
            let (_, tid) = scalar_payload_token(ed.tree(), nid).ok_or(EditError::InvalidTarget)?;
            let tok = *ed.tree().token(tid).ok_or(EditError::InvalidTarget)?;
            let raw = ed.tree().token_bytes(tid).to_vec();
            let (nk, nf, nb) = match detect_token_style(&tok, Some(&raw)) {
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
                Some(YamlScalarStyle::Plain) if raw.iter().any(|b| b"\n\r,[]{}".contains(b)) => {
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
            kids.push(ed.synth_punct(if is_map { b"{" } else { b"[" }, &body_lead, &[])?);
            let mut has_merge = false;
            for (pos, &en) in entries.iter().enumerate() {
                let ek = ed.tree().kind_of(en).ok_or(EditError::InvalidTarget)?;
                has_merge |= ek == SyntaxKind::YAML_MERGE_KEY;
                let vn = entry_value_node(ed.tree(), en).ok_or(EditError::InvalidTarget)?;
                let mut ekids = if is_map {
                    let kn = entry_key_node(ed.tree(), en).ok_or(EditError::InvalidTarget)?;
                    let fk = build_flow_from_node(ed, kn, &[], &[], false, depth + 1)?;
                    let sp = ed.sp()?;
                    let col = ed.synth_punct(b":", &[], &[sp])?;
                    vec![
                        ChildId::node(fk)?,
                        col,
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
                    let sp = ed.sp()?;
                    ekids.push(ed.synth_punct(b",", &[], &[sp])?);
                }
                kids.push(ChildId::node(ed.alloc_synth_node(
                    if is_map { ek } else { SyntaxKind::ITEM },
                    node_flags::FLOW,
                    0,
                    &ekids,
                )?)?);
            }
            kids.push(ed.synth_punct(if is_map { b"}" } else { b"]" }, &[], trail)?);
            Ok(ed.alloc_synth_node(
                kind,
                node_flags::FLOW | if has_merge { node_flags::MERGED_MAP } else { 0 },
                0,
                &kids,
            )?)
        }
        _ => Err(EditError::InvalidTarget),
    }
}

/// Converts a YAML [`CstTree`] to strict RFC 8259 JSON bytes, returning `(json_bytes, dropped_facts)`.
pub fn convert_yaml_to_json(tree: &CstTree) -> Result<(Vec<u8>, FactMask), EditError> {
    let (tape, facts, _) = project_yaml_tape(tree)?;
    let mut out = Vec::with_capacity(tree.source().len());
    emit_tape_json(&tape, &mut out)?;
    Ok((out, facts.map_or(FactMask::NONE, |f| f.mask())))
}
