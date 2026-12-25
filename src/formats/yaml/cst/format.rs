//! YAML 1.2 layout converters (`flow_to_block`, `block_to_flow`) and cross-spec JSON exporter.

#![forbid(unsafe_code)]

use alloc::{vec, vec::Vec};

use super::build::{
    MAX_BUILD_DEPTH, clone_node_decorations, is_block_scalar_node, shift_multiline_scalars,
};
use super::project::{decode_scalar_token, project_yaml_tape};
use super::scalar::{QuotingPolicy, YamlScalarStyle as YSS, format_double_quoted, needs_quoting};
use super::{
    detect_token_style, ensure_sep_nl_with_inline, entry_key_node, entry_nodes, entry_sep_token,
    entry_value_node, extract_same_line_comments, flow_open_punct_index, has_nl_byte,
    is_block_container, is_node_missing_nl, key_ends_with_unspaced_prop, node_anchor_token,
    node_base_indent_col, node_decorations, pack_container_meta, prepend_lead, push_spaces_trivia,
    scalar_payload_token, spaces_trivia, subtree_has_comments, synth_mapping_entry,
};
use crate::model::cst::editor::BatchEditor;
use crate::model::cst::helpers::{
    clone_subtree, collect_subtree_tokens, detect_newline_with_ancestors, emit_tape_json,
    ends_with_nl_byte, has_comment, has_nl, node_parent_and_slot,
};
use crate::model::cst::layout::{DelimitedFlow as DF, EditError as EE, IndentedBlock as IB};
use crate::model::cst::tree::{
    ChildId, CstTree, NodeId, TriviaKind as TrK, TriviaPiece, node_flags as NF, token_flags as TF,
};
use crate::model::cst::{CstLimitError, SyntaxKind as SK, TokenKind as TK};
use crate::model::facts::FactMask;

fn push_indented_comments(
    ed: &mut BatchEditor<'_>,
    comments: &[Vec<u8>],
    col: usize,
    nl: &[u8],
    out: &mut Vec<TriviaPiece>,
) -> Result<(), EE> {
    for cb in comments {
        push_spaces_trivia(ed, col, false, out)?;
        out.push(ed.make_synth_trivia(TrK::LineComment, cb)?);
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
) -> Result<(), EE> {
    let step = indent_step.max(1);
    if !ed.tree().kind_of(target).is_some_and(SK::is_collection) {
        return Err(EE::InvalidTarget);
    }
    let (parent, slot) = node_parent_and_slot(ed.tree(), target)?;
    if ed.tree().node_has_flag(parent, NF::FLOW) {
        return Err(EE::LayoutConflict);
    }
    if DF::first_item_index(ed.tree(), target).is_none() {
        return Ok(());
    }
    let (nl, is_nested) = (
        detect_newline_with_ancestors(ed.tree(), target),
        ed.tree().kind_of(parent).is_some_and(SK::is_entry_or_item),
    );
    let base_col = if is_nested {
        let extra = ed
            .tree()
            .last_token(target)
            .map(|lt| extract_same_line_comments(ed.tree(), lt))
            .unwrap_or_default();
        ensure_sep_nl_with_inline(ed, parent, extra, nl)?;
        node_base_indent_col(ed.tree(), parent) + step
    } else {
        node_base_indent_col(ed.tree(), target)
    };

    let built = build_block_from_node(ed, target, base_col, step, nl, 0)?;
    if !is_nested && let Some((fo, ft)) = ed.tree().first_token_with_owner(built) {
        let prefix = if let Some(old_ft) = ed.tree().first_token(target)
            && let Some(&first_tr) = ed.tree().leading_trivia(old_ft).first()
            && first_tr.kind() == TrK::Other
        {
            vec![first_tr]
        } else if ed.tree().leading_trivia(ft).is_empty()
            && ed.tree().token_bytes(ft).starts_with(b"\xEF\xBB\xBF")
        {
            vec![ed.nl(nl)?]
        } else {
            Vec::new()
        };
        prepend_lead(ed, fo, ft, prefix);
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
) -> Result<NodeId, EE> {
    if depth >= MAX_BUILD_DEPTH {
        return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
    }
    let kind = ed.tree().kind_of(nid).ok_or(EE::InvalidTarget)?;
    let entry_nids = if kind.is_collection() {
        entry_nodes(ed.tree(), nid)
    } else {
        Vec::new()
    };
    if entry_nids.is_empty() {
        let trail = vec![ed.nl(nl)?];
        return clone_subtree(ed, None, nid, None, &[], &trail);
    }

    let decs = node_decorations(ed.tree(), nid);
    let (dec_lead, dec_nl) = (spaces_trivia(ed, col, false)?, ed.nl(nl)?);
    let (_, mut children) = clone_node_decorations(ed, &decs, &dec_lead, &[dec_nl])?;
    let banner = flow_open_punct_index(ed.tree(), nid)
        .and_then(|oi| ed.tree().child_tok(nid, oi))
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
        let ek = ed.tree().kind_of(en).ok_or(EE::InvalidTarget)?;
        has_merge |= ek == SK::YAML_MERGE_KEY;
        let skip_comma = DF::item_comma_token(ed.tree(), en);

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
            for b in collect_comments(ed.tree(), &extract_same_line_comments(ed.tree(), tok)) {
                if !seen.contains(&b) {
                    seen.push(b);
                }
            }
        }
        for cb in seen {
            inline_tr.push(ed.sp()?);
            inline_tr.push(ed.make_synth_trivia(TrK::LineComment, &cb)?);
        }

        let val_nid = entry_value_node(ed.tree(), en).ok_or(EE::InvalidTarget)?;
        let val_block = ed.tree().kind_of(val_nid).is_some_and(SK::is_collection)
            && DF::first_item_index(ed.tree(), val_nid).is_some();
        let (sep_tr, new_val) = if val_block {
            inline_tr.push(ed.nl(nl)?);
            (
                inline_tr,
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
                return Err(EE::LayoutConflict);
            } else {
                inline_tr.push(ed.nl(nl)?);
                inline_tr
            };
            let delta = col as isize - node_base_indent_col(ed.tree(), en) as isize;
            let cloned = clone_subtree(ed, None, val_nid, None, &[], &vt)?;
            let min_flow = col + 1;
            if val_is_bs {
                if delta != 0 {
                    IB::shift_indent_delta(ed, cloned, delta, min_flow, false)?;
                }
            } else {
                shift_and_clamp_leaf_tokens(ed, cloned, delta, min_flow)?;
            }
            shift_multiline_scalars(ed, cloned, delta, min_flow)?;
            (st, cloned)
        };

        let new_en = if kind == SK::MAPPING {
            let kn = entry_key_node(ed.tree(), en).ok_or(EE::InvalidTarget)?;
            let k_kids = ed.tree().children_of(kn);
            let key_ml = k_kids.iter().enumerate().any(|(i, c)| {
                c.as_token().is_none_or(|tid| {
                    has_nl_byte(ed.tree().token_bytes(tid))
                        || (i + 1 < k_kids.len() && has_nl(ed.tree().trailing_trivia(tid)))
                })
            });
            if ed.tree().kind_of(kn).is_some_and(SK::is_collection)
                || key_ml
                || (pos == 0 && !decs.is_empty() && !node_decorations(ed.tree(), kn).is_empty())
            {
                return Err(EE::LayoutConflict);
            }
            let colon_lead = if key_ends_with_unspaced_prop(ed.tree(), kn, false) {
                vec![ed.sp()?]
            } else {
                Vec::new()
            };
            let new_k = clone_subtree(ed, None, kn, None, &entry_lead, &[])?;
            ChildId::node(synth_mapping_entry(
                ed,
                ek,
                0,
                new_k,
                &colon_lead,
                &sep_tr,
                new_val,
            )?)?
        } else {
            let dash = ed.synth_punct(b"-", &entry_lead, &sep_tr)?;
            ed.synth_node(SK::ITEM, 0, 0, &[dash, ChildId::node(new_val)?])?
        };
        children.push(new_en);
    }

    let built = ed.alloc_synth_node(
        kind,
        if has_merge { NF::MERGED_MAP } else { 0 },
        pack_container_meta(kind, col, step),
        &children,
    )?;
    if !footer_comments.is_empty()
        && let Some((owner, lt)) = ed.tree().last_token_with_owner(built)
    {
        let mut tr = ed.tree().trailing_trivia(lt).to_vec();
        if is_node_missing_nl(ed.tree(), built, &tr) {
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
) -> Result<(), EE> {
    let (mut updates, mut prev_nl) = (Vec::new(), false);
    for (owner, tid) in collect_subtree_tokens(ed.tree(), subtree) {
        let (lead, bytes, trail) = (
            ed.tree().leading_trivia(tid),
            ed.tree().token_bytes(tid),
            ed.tree().trailing_trivia(tid),
        );
        let seg_start = lead
            .iter()
            .rposition(|p| p.kind() == TrK::Newline)
            .map_or(0, |i| i + 1);
        if (prev_nl || seg_start > 0) && !bytes.is_empty() {
            let (mut ws_end, mut cur_col, mut has_tab) = (0usize, 0usize, false);
            for &p in lead[seg_start..]
                .iter()
                .take_while(|p| p.kind().is_horizontal_ws())
            {
                let tb = ed.tree().trivia_bytes(p);
                (has_tab, cur_col, ws_end) = (
                    has_tab | tb.contains(&b'\t'),
                    cur_col + tb.len(),
                    ws_end + 1,
                );
            }
            let shifted = (cur_col as isize + delta).max(min_col as isize) as usize;
            if shifted != cur_col || has_tab {
                updates.push((owner, tid, seg_start, ws_end, shifted));
            }
        }
        prev_nl = if !trail.is_empty() {
            trail.last().is_some_and(|p| p.kind() == TrK::Newline)
        } else if !bytes.is_empty() {
            ends_with_nl_byte(bytes)
        } else if !lead.is_empty() {
            lead.last().is_some_and(|p| p.kind() == TrK::Newline)
        } else {
            prev_nl
        };
    }
    for (owner, tid, seg_start, ws_end, shifted) in updates {
        let old = ed.tree().leading_trivia(tid).to_vec();
        let mut new_lead = old[..seg_start].to_vec();
        push_spaces_trivia(ed, shifted, false, &mut new_lead)?;
        new_lead.extend_from_slice(&old[seg_start + ws_end..]);
        ed.set_lead(owner, tid, new_lead);
    }
    Ok(())
}

pub(crate) fn format_block_to_flow(ed: &mut BatchEditor<'_>, target: NodeId) -> Result<(), EE> {
    if !ed.tree().kind_of(target).is_some_and(SK::is_collection) {
        return Err(EE::InvalidTarget);
    }
    let (parent, slot) = node_parent_and_slot(ed.tree(), target)?;
    let is_nested = ed.tree().kind_of(parent).is_some_and(SK::is_entry_or_item);
    if subtree_has_comments(ed.tree(), target, is_nested) {
        return Err(EE::LayoutConflict);
    }
    let nl = detect_newline_with_ancestors(ed.tree(), target);
    if is_nested && let Some(sep) = entry_sep_token(ed.tree(), parent) {
        if has_comment(ed.tree().trailing_trivia(sep)) {
            return Err(EE::LayoutConflict);
        }
        let sp = ed.sp()?;
        ed.set_trail(parent, sep, vec![sp]);
    }
    let outer_lead = (!is_nested)
        .then(|| {
            ed.tree()
                .first_token(target)
                .map(|t| ed.tree().leading_trivia(t).to_vec())
        })
        .flatten()
        .unwrap_or_default();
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
) -> Result<NodeId, EE> {
    if depth >= MAX_BUILD_DEPTH {
        return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
    }
    let kind = ed.tree().kind_of(nid).ok_or(EE::InvalidTarget)?;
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
        SK::SCALAR => {
            let (_, tid) = scalar_payload_token(ed.tree(), nid).ok_or(EE::InvalidTarget)?;
            let tok = *ed.tree().token(tid).ok_or(EE::InvalidTarget)?;
            let raw = ed.tree().token_bytes(tid).to_vec();
            let dq = |b: &[u8]| {
                core::str::from_utf8(b)
                    .map(format_double_quoted)
                    .map_err(|_| EE::SyntaxError)
            };
            let (nk, nf, nb) = match detect_token_style(&tok, Some(&raw)) {
                Some(st @ (YSS::Literal | YSS::Folded)) => {
                    let dec = decode_scalar_token(&raw, st, node_base_indent_col(ed.tree(), nid))?;
                    (TK::STRING, TF::DOUBLE_QUOTED, dq(&dec)?)
                }
                Some(YSS::Plain) if raw.iter().any(|b| b"\n\r,[]{}".contains(b)) => {
                    let dec = decode_scalar_token(&raw, YSS::Plain, 0)?;
                    let s = core::str::from_utf8(&dec).map_err(|_| EE::SyntaxError)?;
                    if needs_quoting(s, true, false, QuotingPolicy::Yaml11Safe) {
                        (TK::STRING, TF::DOUBLE_QUOTED, format_double_quoted(s))
                    } else {
                        (TK::SCALAR, 0, dec)
                    }
                }
                None => {
                    let non_null_tag = decs.iter().any(|&t| {
                        ed.tree().is_tok_kind(t, TK::TAG) && ed.tree().token_bytes(t) != b"!!null"
                    });
                    if non_null_tag {
                        (TK::STRING, TF::DOUBLE_QUOTED, b"\"\"".to_vec())
                    } else {
                        (TK::NULL, 0, b"null".to_vec())
                    }
                }
                _ => (tok.token_kind(), tok.flags, raw),
            };
            kids.push(ed.synth_tok(nk, nf, &nb, &body_lead, trail)?);
            Ok(ed.alloc_synth_node(SK::SCALAR, NF::FLOW, 0, &kids)?)
        }
        SK::YAML_ALIAS => clone_subtree(ed, None, nid, None, lead, trail),
        SK::MAPPING | SK::SEQUENCE => {
            let is_map = kind == SK::MAPPING;
            let entries = entry_nodes(ed.tree(), nid);
            kids.push(ed.synth_punct(if is_map { b"{" } else { b"[" }, &body_lead, &[])?);
            let mut has_merge = false;
            for (pos, &en) in entries.iter().enumerate() {
                let ek = ed.tree().kind_of(en).ok_or(EE::InvalidTarget)?;
                has_merge |= ek == SK::YAML_MERGE_KEY;
                let vn = entry_value_node(ed.tree(), en).ok_or(EE::InvalidTarget)?;
                let mut ekids = if is_map {
                    let kn = entry_key_node(ed.tree(), en).ok_or(EE::InvalidTarget)?;
                    let fk = build_flow_from_node(ed, kn, &[], &[], false, depth + 1)?;
                    let cl = if ed.tree().is_kind(kn, SK::YAML_ALIAS) {
                        vec![ed.sp()?]
                    } else {
                        Vec::new()
                    };
                    let sp = ed.sp()?;
                    vec![ChildId::node(fk)?, ed.synth_punct(b":", &cl, &[sp])?]
                } else {
                    Vec::new()
                };
                ekids.push(ChildId::node(build_flow_from_node(
                    ed,
                    vn,
                    &[],
                    &[],
                    false,
                    depth + 1,
                )?)?);
                if pos + 1 < entries.len() {
                    let sp = ed.sp()?;
                    ekids.push(ed.synth_punct(b",", &[], &[sp])?);
                }
                kids.push(ed.synth_node(
                    if is_map { ek } else { SK::ITEM },
                    NF::FLOW,
                    0,
                    &ekids,
                )?);
            }
            kids.push(ed.synth_punct(if is_map { b"}" } else { b"]" }, &[], trail)?);
            let fl = NF::FLOW | if has_merge { NF::MERGED_MAP } else { 0 };
            Ok(ed.alloc_synth_node(kind, fl, 0, &kids)?)
        }
        _ => Err(EE::InvalidTarget),
    }
}

/// Converts a YAML [`CstTree`] to strict RFC 8259 JSON bytes, returning `(json_bytes, dropped_facts)`.
pub fn convert_yaml_to_json(tree: &CstTree) -> Result<(Vec<u8>, FactMask), EE> {
    let (tape, facts, _) = project_yaml_tape(tree)?;
    let mut out = Vec::with_capacity(tree.source().len());
    emit_tape_json(&tape, &mut out)?;
    Ok((out, facts.map_or(FactMask::NONE, |f| f.mask())))
}
