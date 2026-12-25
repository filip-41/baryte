//! JSON / JSONC / JSON5 layout converters (`flow_to_block`, `block_to_flow`) and strict RFC 8259
//! cross-spec exporter.

#![forbid(unsafe_code)]

use alloc::{vec, vec::Vec};

use super::parse::{decode_json_string_or_ident_checked, decode_u_escape, normalize_json_number};
use super::{JsonDialect, container_base_indent, entry_value_node};
use crate::model::cst::editor::BatchEditor;
use crate::model::cst::helpers::{
    detect_newline_with_ancestors, ensure_trailing_nl, format_quoted_string, push_indent_trivia,
    strip_trailing_hws_len,
};
use crate::model::cst::layout::{DelimitedFlow as DF, EditError as EE, QuoteStyle};
use crate::model::cst::tree::{
    ChildId, CstTree, NodeId, TokenId, TriviaKind as TrK, TriviaPiece, token_flags as TF,
};
use crate::model::cst::{SyntaxKind as SK, TokenKind as TK};
use crate::model::facts::FactMask as FM;

/// Converts any JSON / JSONC / JSON5 [`CstTree`] to strict RFC 8259 JSON bytes, stripping comments
/// and trailing commas while preserving multiline layout and reporting dropped fact kinds in
/// [`FactMask`](crate::model::facts::FactMask).
pub fn convert_cst_to_strict_json(tree: &CstTree) -> Result<(Vec<u8>, FM), EE> {
    let dialect = JsonDialect::from_format_id(tree.format()).ok_or(EE::InvalidTarget)?;
    let (mut dropped, mut out, mut skip_commas, mut num_buf) = (
        FM::NONE,
        Vec::with_capacity(tree.source().len()),
        Vec::<TokenId>::new(),
        Vec::new(),
    );
    let mut stack = vec![ChildId::node(tree.root())?];
    while let Some(cur) = stack.pop() {
        if let Some(nid) = cur.as_node() {
            if matches!(tree.kind_of(nid), Some(SK::OBJECT | SK::ARRAY))
                && let Some(item) =
                    DF::last_item_index(tree, nid).and_then(|i| tree.child_node(nid, i))
                && let Some(comma) = DF::item_comma_token(tree, item)
            {
                skip_commas.push(comma);
            }
            stack.extend(tree.children_of(nid).iter().rev().copied());
            continue;
        }
        let Some((tid, tok)) = cur.as_token().and_then(|t| Some((t, tree.token(t)?))) else {
            continue;
        };
        emit_strict_trivia(tree, tree.leading_trivia(tid), &mut dropped, &mut out);
        if skip_commas
            .iter()
            .rposition(|&t| t == tid)
            .map(|p| skip_commas.swap_remove(p))
            .is_none()
        {
            let raw = tree.token_bytes(tid);
            match tok.token_kind() {
                TK::IDENT | TK::STRING
                    if tok.token_kind() == TK::IDENT
                        || tok.has_flag(TF::SINGLE_QUOTED)
                        || (dialect == JsonDialect::Json5 && has_json5_only_string_syntax(raw)) =>
                {
                    let dec = decode_json_string_or_ident_checked(raw, dialect)?;
                    format_quoted_string(
                        core::str::from_utf8(&dec).map_err(|_| EE::SyntaxError)?,
                        QuoteStyle::Double,
                        &mut out,
                    );
                    dropped.insert(FM::STYLE);
                }
                TK::NUMBER => {
                    num_buf.clear();
                    if normalize_json_number(raw, &mut num_buf)? {
                        dropped.insert(FM::STYLE);
                    }
                    out.extend_from_slice(&num_buf);
                }
                TK::EOF => {}
                _ => out.extend_from_slice(raw),
            }
        }
        emit_strict_trivia(tree, tree.trailing_trivia(tid), &mut dropped, &mut out);
    }
    Ok((out, dropped))
}

fn has_json5_only_string_syntax(raw: &[u8]) -> bool {
    let Some(inner) = raw.strip_prefix(b"\"").and_then(|s| s.strip_suffix(b"\"")) else {
        return true;
    };
    let mut i = 0;
    while i < inner.len() {
        let b = inner[i];
        if b < 0x20 || b == 0x7F {
            return true;
        }
        if b != b'\\' {
            i += 1;
            continue;
        }
        match inner.get(i + 1) {
            Some(b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') => i += 2,
            Some(b'u') => match decode_u_escape(inner, i + 2, true) {
                Ok((_, adv)) => i += 2 + adv,
                Err(_) => return true,
            },
            _ => return true,
        }
    }
    false
}

fn emit_strict_trivia(tree: &CstTree, trivia: &[TriviaPiece], dropped: &mut FM, out: &mut Vec<u8>) {
    let mut i = 0;
    while i < trivia.len() {
        let p = trivia[i];
        if p.kind().is_comment() {
            dropped.insert(FM::COMMENT);
            let next_nl = trivia.get(i + 1).is_some_and(|n| n.kind() == TrK::Newline);
            if p.kind() == TrK::LineComment && next_nl {
                let ls = out.iter().rposition(|&b| b == b'\n').map_or(0, |k| k + 1);
                if out[ls..].iter().all(|&b| matches!(b, b' ' | b'\t')) {
                    out.truncate(ls);
                    i += 2;
                    continue;
                }
            }
            while next_nl && matches!(out.last(), Some(b' ' | b'\t')) {
                out.pop();
            }
            i += 1;
            continue;
        }
        let bytes = tree.trivia_bytes(p);
        if p.kind() == TrK::Newline && bytes.len() == 3 {
            out.push(b'\n');
            dropped.insert(FM::STYLE);
        } else if p.kind() == TrK::Space && !bytes.iter().all(|&b| matches!(b, b' ' | b'\t')) {
            out.push(b' ');
            dropped.insert(FM::STYLE);
        } else {
            out.extend_from_slice(bytes);
        }
        i += 1;
    }
}

fn set_indented_lead(
    ed: &mut BatchEditor<'_>,
    owner: NodeId,
    tok: TokenId,
    ind: &[u8],
) -> Result<(), EE> {
    let raw = ed.tree().leading_trivia(tok);
    let mut lead = raw[..strip_trailing_hws_len(raw)].to_vec();
    push_indent_trivia(ed, ind, &mut lead)?;
    ed.set_lead(owner, tok, lead);
    Ok(())
}

/// Converts a single-line flow container subtree into pretty-printed multiline layout.
pub(crate) fn format_flow_to_block(
    ed: &mut BatchEditor<'_>,
    container: NodeId,
    indent_step: &[u8],
) -> Result<(), EE> {
    let nl = detect_newline_with_ancestors(ed.tree(), container);
    let mut stack = vec![(container, container_base_indent(ed.tree(), container))];
    while let Some((nid, cur_ind)) = stack.pop() {
        if !matches!(ed.tree().kind_of(nid), Some(SK::OBJECT | SK::ARRAY)) {
            continue;
        }
        let items = DF::item_indices(ed.tree(), nid);
        if items.is_empty() {
            continue;
        }
        let mut child_ind = cur_ind.clone();
        child_ind.extend_from_slice(indent_step);
        if let Some(ot) = ed.tree().child_tok(nid, 0) {
            ensure_trailing_nl(ed, nid, ot, nl, true)?;
        }
        for idx in items {
            let Some(item) = ed.tree().child_node(nid, idx) else {
                continue;
            };
            if let Some((fo, ft)) = ed.tree().first_token_with_owner(item) {
                set_indented_lead(ed, fo, ft, &child_ind)?;
            }
            if let Some(col) = ed.tree().child_tok(item, 1)
                && ed.tree().token_bytes(col) == b":"
                && ed.tree().trailing_trivia(col).is_empty()
            {
                let sp = ed.sp()?;
                ed.set_trail(item, col, vec![sp]);
            }
            if let Some((lo, lt)) = ed.tree().last_token_with_owner(item) {
                ensure_trailing_nl(ed, lo, lt, nl, true)?;
            }
            if let Some(vn) = entry_value_node(ed.tree(), item) {
                stack.push((vn, child_ind.clone()));
            }
        }
        if let Some(ct) = ed.tree().last_child_token(nid) {
            set_indented_lead(ed, nid, ct, &cur_ind)?;
        }
    }
    Ok(())
}

/// Collapses a multiline container subtree into single-line flow layout, preserving comments safely.
pub(crate) fn format_block_to_flow(ed: &mut BatchEditor<'_>, container: NodeId) -> Result<(), EE> {
    let mut stack = vec![container];
    while let Some(nid) = stack.pop() {
        if !matches!(ed.tree().kind_of(nid), Some(SK::OBJECT | SK::ARRAY)) {
            continue;
        }
        let items = DF::item_indices(ed.tree(), nid);
        if let Some(ot) = ed.tree().child_tok(nid, 0) {
            set_collapsed(ed, nid, ot, None, Some((false, false)))?;
        }
        for (pos, idx) in items.iter().copied().enumerate() {
            let Some(item) = ed.tree().child_node(nid, idx) else {
                continue;
            };
            let (comma, vn, sep_after, is_member) = (
                DF::item_comma_token(ed.tree(), item),
                entry_value_node(ed.tree(), item),
                pos + 1 < items.len(),
                ed.tree().is_kind(item, SK::MEMBER),
            );
            if is_member {
                if let Some(kt) = ed.tree().child_tok(item, 0) {
                    set_collapsed(ed, item, kt, Some((false, true)), Some((true, false)))?;
                }
                if let Some(col) = ed.tree().child_tok(item, 1) {
                    set_collapsed(ed, item, col, Some((true, false)), Some((true, true)))?;
                }
            }
            if let Some((o, t)) = if is_member { vn } else { Some(item) }
                .and_then(|n| ed.tree().first_token_with_owner(n))
            {
                set_collapsed(ed, o, t, Some((false, true)), None)?;
            }
            if let Some(comma_tok) = comma {
                if let Some((o, t)) = vn.and_then(|v| ed.tree().last_token_with_owner(v)) {
                    set_collapsed(ed, o, t, None, Some((true, false)))?;
                }
                set_collapsed(
                    ed,
                    item,
                    comma_tok,
                    Some((true, false)),
                    Some((true, sep_after)),
                )?;
            } else if let Some((o, t)) = ed.tree().last_token_with_owner(item) {
                set_collapsed(ed, o, t, None, Some((true, sep_after)))?;
            }
            if let Some(vn_id) = vn {
                stack.push(vn_id);
            }
        }
        if let Some(ct) = ed.tree().last_child_token(nid) {
            set_collapsed(ed, nid, ct, Some((false, false)), None)?;
        }
    }
    Ok(())
}

#[inline]
pub(super) fn is_unblockable_lc(kind: TrK, bytes: &[u8]) -> bool {
    kind == TrK::LineComment
        && bytes
            .strip_prefix(b"//")
            .unwrap_or(bytes)
            .windows(2)
            .any(|w| w == b"*/")
}

pub(super) fn push_inline_comment_piece(
    ed: &mut BatchEditor<'_>,
    kind: TrK,
    bytes: &[u8],
    out: &mut Vec<TriviaPiece>,
) -> Result<(), EE> {
    if kind == TrK::LineComment {
        if is_unblockable_lc(kind, bytes) {
            return Err(EE::LayoutConflict);
        }
        let body = bytes.strip_prefix(b"//").unwrap_or(bytes);
        let mut blk = Vec::with_capacity(body.len() + 5);
        blk.extend_from_slice(b"/*");
        blk.extend_from_slice(body);
        blk.extend_from_slice(b" */");
        out.push(ed.make_synth_trivia(TrK::BlockComment, &blk)?);
    } else {
        out.push(ed.make_synth_trivia(TrK::BlockComment, bytes)?);
    }
    Ok(())
}

fn set_collapsed(
    ed: &mut BatchEditor<'_>,
    owner: NodeId,
    tok: TokenId,
    lead: Option<(bool, bool)>,
    trail: Option<(bool, bool)>,
) -> Result<(), EE> {
    let build = |ed: &mut BatchEditor<'_>,
                 trailing: bool,
                 pads: Option<(bool, bool)>|
     -> Result<Option<Vec<TriviaPiece>>, EE> {
        let Some((pad_before, pad_end)) = pads else {
            return Ok(None);
        };
        let trivia = if trailing {
            ed.tree().trailing_trivia(tok)
        } else {
            ed.tree().leading_trivia(tok)
        };
        let comments: Vec<(TrK, Vec<u8>)> = trivia
            .iter()
            .filter(|p| p.kind().is_comment())
            .map(|&p| (p.kind(), ed.tree().trivia_bytes(p).to_vec()))
            .collect();
        let mut out = Vec::new();
        for (idx, (kind, bytes)) in comments.iter().enumerate() {
            if idx > 0 || pad_before {
                out.push(ed.sp()?);
            }
            push_inline_comment_piece(ed, *kind, bytes, &mut out)?;
        }
        if pad_end && (trailing || !comments.is_empty()) {
            out.push(ed.sp()?);
        }
        Ok(Some(out))
    };
    let (l, t) = (build(ed, false, lead)?, build(ed, true, trail)?);
    ed.replace_trivia_in(owner, tok, l, t);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::json::cst::parse_json_cst;
    use crate::model::cst::source::SourceBuf;

    #[test]
    fn strict_json_preserves_tab_indentation_without_style_drop() {
        let raw = b"{\n\t\"a\": 1,\n\t\t\"b\": [2, 3]\n}\n";
        let mut tree = parse_json_cst(
            SourceBuf::from_utf8(raw.to_vec()).unwrap(),
            JsonDialect::Jsonc,
        )
        .unwrap();
        let tok = tree.first_token(tree.root()).unwrap();
        let owner = tree.root();
        let mut ed = BatchEditor::new(&mut tree);
        let tab_sp = ed.make_synth_trivia(TrK::Space, b"\t ").unwrap();
        ed.set_lead(owner, tok, vec![tab_sp]);
        ed.commit().unwrap();

        let (out, dropped) = convert_cst_to_strict_json(&tree).unwrap();
        assert_eq!(out, b"\t {\n\t\"a\": 1,\n\t\t\"b\": [2, 3]\n}\n");
        assert!(!dropped.contains(FM::STYLE));
    }
}
