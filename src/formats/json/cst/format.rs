//! JSON / JSONC / JSON5 layout converters (`flow_to_block`, `block_to_flow`) and strict RFC 8259
//! cross-spec exporter.

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

use super::parse::{decode_json_string_or_ident_checked, normalize_json_number};
use super::{JsonDialect, container_base_indent, entry_value_node};
use crate::model::cst::editor::BatchEditor;
use crate::model::cst::helpers::{
    detect_newline_with_ancestors, ensure_trailing_nl, format_quoted_string, push_indent_trivia,
    strip_trailing_hws_len,
};
use crate::model::cst::layout::{DelimitedFlow, EditError, QuoteStyle};
use crate::model::cst::tree::{
    ChildId, CstTree, NodeId, TokenId, TriviaKind, TriviaPiece, token_flags,
};
use crate::model::cst::{SyntaxKind, TokenKind};
use crate::model::facts::FactMask;

/// Converts any JSON / JSONC / JSON5 [`CstTree`] to strict RFC 8259 JSON bytes, stripping comments
/// and trailing commas while preserving multiline layout and reporting dropped fact kinds in
/// [`FactMask`].
pub fn convert_cst_to_strict_json(tree: &CstTree) -> Result<(Vec<u8>, FactMask), EditError> {
    let dialect = JsonDialect::from_format_id(tree.format()).ok_or(EditError::InvalidTarget)?;
    let (mut dropped, mut out, mut skip_commas, mut num_buf) = (
        FactMask::NONE,
        Vec::with_capacity(tree.source().len()),
        Vec::<TokenId>::new(),
        Vec::new(),
    );
    let mut stack = vec![ChildId::node(tree.root())?];
    while let Some(cur) = stack.pop() {
        if let Some(nid) = cur.as_node() {
            if matches!(
                tree.kind_of(nid),
                Some(SyntaxKind::OBJECT | SyntaxKind::ARRAY)
            ) && let Some(last_i) = DelimitedFlow::last_item_index(tree, nid)
                && let Some(item_nid) = tree.children_of(nid)[last_i].as_node()
                && let Some(comma) = DelimitedFlow::item_comma_token(tree, item_nid)
            {
                skip_commas.push(comma);
            }
            stack.extend(tree.children_of(nid).iter().rev().copied());
            continue;
        }
        let Some(tid) = cur.as_token() else { continue };
        let Some(tok) = tree.token(tid) else { continue };
        emit_strict_trivia(tree, tree.leading_trivia(tid), &mut dropped, &mut out);
        let skip = skip_commas
            .iter()
            .rposition(|&t| t == tid)
            .map(|p| skip_commas.swap_remove(p))
            .is_some();
        if !skip {
            let raw = tree.token_bytes(tid);
            match tok.token_kind() {
                TokenKind::IDENT | TokenKind::STRING
                    if tok.token_kind() == TokenKind::IDENT
                        || tok.has_flag(token_flags::SINGLE_QUOTED)
                        || (dialect == JsonDialect::Json5 && has_json5_only_string_syntax(raw)) =>
                {
                    let dec = decode_json_string_or_ident_checked(raw, dialect)?;
                    format_quoted_string(
                        core::str::from_utf8(&dec).map_err(|_| EditError::SyntaxError)?,
                        QuoteStyle::Double,
                        &mut out,
                    );
                    dropped.insert(FactMask::STYLE);
                }
                TokenKind::NUMBER => {
                    num_buf.clear();
                    if normalize_json_number(raw, &mut num_buf)? {
                        dropped.insert(FactMask::STYLE);
                    }
                    out.extend_from_slice(&num_buf);
                }
                TokenKind::EOF => {}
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
    let hex4 = |s: &[u8]| {
        core::str::from_utf8(s)
            .ok()
            .and_then(|h| u16::from_str_radix(h, 16).ok())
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
            Some(b'u') => {
                let Some(u) = inner.get(i + 2..i + 6).and_then(hex4) else {
                    return true;
                };
                if (0xD800..=0xDBFF).contains(&u) {
                    let ok = inner.get(i + 6..i + 8) == Some(b"\\u")
                        && inner
                            .get(i + 8..i + 12)
                            .and_then(hex4)
                            .is_some_and(|lo| (0xDC00..=0xDFFF).contains(&lo));
                    if !ok {
                        return true;
                    }
                    i += 12;
                } else if (0xDC00..=0xDFFF).contains(&u) {
                    return true;
                } else {
                    i += 6;
                }
            }
            _ => return true,
        }
    }
    false
}

fn emit_strict_trivia(
    tree: &CstTree,
    trivia: &[TriviaPiece],
    dropped: &mut FactMask,
    out: &mut Vec<u8>,
) {
    let mut i = 0;
    while i < trivia.len() {
        let p = trivia[i];
        if p.kind().is_comment() {
            dropped.insert(FactMask::COMMENT);
            let next_nl = trivia
                .get(i + 1)
                .is_some_and(|n| n.kind() == TriviaKind::Newline);
            if p.kind() == TriviaKind::LineComment && next_nl {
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
        if p.kind() == TriviaKind::Newline && bytes.len() == 3 {
            out.push(b'\n');
            dropped.insert(FactMask::STYLE);
        } else if p.kind() == TriviaKind::Space && !bytes.iter().all(|&b| matches!(b, b' ' | b'\t'))
        {
            out.push(b' ');
            dropped.insert(FactMask::STYLE);
        } else {
            out.extend_from_slice(bytes);
        }
        i += 1;
    }
}

/// Converts a single-line flow container subtree into pretty-printed multiline layout.
pub(crate) fn format_flow_to_block(
    ed: &mut BatchEditor<'_>,
    container: NodeId,
    indent_step: &[u8],
) -> Result<(), EditError> {
    let nl = detect_newline_with_ancestors(ed.tree(), container);
    let mut stack = vec![(container, container_base_indent(ed.tree(), container))];
    while let Some((nid, cur_ind)) = stack.pop() {
        if !matches!(
            ed.tree().kind_of(nid),
            Some(SyntaxKind::OBJECT | SyntaxKind::ARRAY)
        ) {
            continue;
        }
        let items = DelimitedFlow::item_indices(ed.tree(), nid);
        if items.is_empty() {
            continue;
        }
        let mut child_ind = cur_ind.clone();
        child_ind.extend_from_slice(indent_step);
        let kids = ed.tree().children_of(nid).to_vec();
        if let Some(ot) = kids.first().and_then(|c| c.as_token()) {
            ensure_trailing_nl(ed, nid, ot, nl, true)?;
        }
        for &idx in &items {
            let Some(item) = kids[idx].as_node() else {
                continue;
            };
            if let Some((fo, ft)) = ed.tree().first_token_with_owner(item) {
                let raw = ed.tree().leading_trivia(ft);
                let mut lead = raw[..strip_trailing_hws_len(raw)].to_vec();
                push_indent_trivia(ed, &child_ind, &mut lead)?;
                ed.set_lead(fo, ft, lead);
            }
            if let Some(col) = ed
                .tree()
                .children_of(item)
                .get(1)
                .and_then(|c| c.as_token())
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
        if let Some(ct) = kids.last().and_then(|c| c.as_token()) {
            let raw = ed.tree().leading_trivia(ct);
            let mut lead = raw[..strip_trailing_hws_len(raw)].to_vec();
            push_indent_trivia(ed, &cur_ind, &mut lead)?;
            ed.set_lead(nid, ct, lead);
        }
    }
    Ok(())
}

/// Collapses a multiline container subtree into single-line flow layout, preserving comments safely.
pub(crate) fn format_block_to_flow(
    ed: &mut BatchEditor<'_>,
    container: NodeId,
) -> Result<(), EditError> {
    let mut stack = vec![container];
    while let Some(nid) = stack.pop() {
        if !matches!(
            ed.tree().kind_of(nid),
            Some(SyntaxKind::OBJECT | SyntaxKind::ARRAY)
        ) {
            continue;
        }
        let kids = ed.tree().children_of(nid).to_vec();
        let items = DelimitedFlow::item_indices(ed.tree(), nid);
        if let Some(ot) = kids.first().and_then(|c| c.as_token()) {
            let tr = collapse_padded(ed, ot, true, false, false)?;
            ed.set_trail(nid, ot, tr);
        }
        for (pos, &idx) in items.iter().enumerate() {
            let Some(item) = kids[idx].as_node() else {
                continue;
            };
            let is_member = ed.tree().is_kind(item, SyntaxKind::MEMBER);
            let item_kids = ed.tree().children_of(item).to_vec();
            let comma = DelimitedFlow::item_comma_token(ed.tree(), item);
            let vn = entry_value_node(ed.tree(), item);
            let sep_after = pos + 1 < items.len();

            if is_member {
                if let Some(kt) = item_kids.first().and_then(|c| c.as_token()) {
                    let (l, t) = (
                        collapse_padded(ed, kt, false, false, true)?,
                        collapse_padded(ed, kt, true, true, false)?,
                    );
                    ed.replace_trivia_in(item, kt, Some(l), Some(t));
                }
                if let Some(col) = item_kids.get(1).and_then(|c| c.as_token()) {
                    let l = collapse_padded(ed, col, false, true, false)?;
                    let mut t = collapse_padded(ed, col, true, true, false)?;
                    t.push(ed.sp()?);
                    ed.replace_trivia_in(item, col, Some(l), Some(t));
                }
                if let Some(vn_id) = vn
                    && let Some((vfo, vft)) = ed.tree().first_token_with_owner(vn_id)
                {
                    let l = collapse_padded(ed, vft, false, false, true)?;
                    ed.set_lead(vfo, vft, l);
                }
            } else if let Some((fo, ft)) = ed.tree().first_token_with_owner(item) {
                let l = collapse_padded(ed, ft, false, false, true)?;
                ed.set_lead(fo, ft, l);
            }

            if let Some(comma_tok) = comma {
                if let Some(vn_id) = vn
                    && let Some((vlo, vlt)) = ed.tree().last_token_with_owner(vn_id)
                {
                    let t = collapse_padded(ed, vlt, true, true, false)?;
                    ed.set_trail(vlo, vlt, t);
                }
                let cl = collapse_padded(ed, comma_tok, false, true, false)?;
                let mut ct = collapse_padded(ed, comma_tok, true, true, false)?;
                if sep_after {
                    ct.push(ed.sp()?);
                }
                ed.replace_trivia_in(item, comma_tok, Some(cl), Some(ct));
            } else if let Some((lo, lt)) = ed.tree().last_token_with_owner(item) {
                let mut t = collapse_padded(ed, lt, true, true, false)?;
                if sep_after {
                    t.push(ed.sp()?);
                }
                ed.set_trail(lo, lt, t);
            }
            if let Some(vn_id) = vn {
                stack.push(vn_id);
            }
        }
        if let Some(ct) = kids.last().and_then(|c| c.as_token()) {
            let lead = collapse_padded(ed, ct, false, false, false)?;
            ed.set_lead(nid, ct, lead);
        }
    }
    Ok(())
}

pub(super) fn push_inline_comment_piece(
    ed: &mut BatchEditor<'_>,
    kind: TriviaKind,
    bytes: &[u8],
    out: &mut Vec<TriviaPiece>,
) -> Result<(), EditError> {
    if kind == TriviaKind::LineComment {
        let body = bytes.strip_prefix(b"//").unwrap_or(bytes);
        if body.windows(2).any(|w| w == b"*/") {
            return Err(EditError::LayoutConflict);
        }
        let mut blk = Vec::with_capacity(body.len() + 5);
        blk.extend_from_slice(b"/*");
        blk.extend_from_slice(body);
        blk.extend_from_slice(b" */");
        out.push(ed.make_synth_trivia(TriviaKind::BlockComment, &blk)?);
    } else {
        out.push(ed.make_synth_trivia(TriviaKind::BlockComment, bytes)?);
    }
    Ok(())
}

fn collapse_padded(
    ed: &mut BatchEditor<'_>,
    tok: TokenId,
    trailing: bool,
    pad_before: bool,
    pad_after: bool,
) -> Result<Vec<TriviaPiece>, EditError> {
    let trivia = if trailing {
        ed.tree().trailing_trivia(tok)
    } else {
        ed.tree().leading_trivia(tok)
    };
    let comments: Vec<(TriviaKind, Vec<u8>)> = trivia
        .iter()
        .filter(|p| p.kind().is_comment())
        .map(|&p| (p.kind(), ed.tree().trivia_bytes(p).to_vec()))
        .collect();
    if comments.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    if pad_before {
        out.push(ed.sp()?);
    }
    for (idx, (kind, bytes)) in comments.into_iter().enumerate() {
        if idx > 0 {
            out.push(ed.sp()?);
        }
        push_inline_comment_piece(ed, kind, &bytes, &mut out)?;
    }
    if pad_after {
        out.push(ed.sp()?);
    }
    Ok(out)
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
        let tab_sp = ed.make_synth_trivia(TriviaKind::Space, b"\t ").unwrap();
        ed.set_lead(owner, tok, vec![tab_sp]);
        ed.commit().unwrap();

        let (out, dropped) = convert_cst_to_strict_json(&tree).unwrap();
        assert_eq!(out, b"\t {\n\t\"a\": 1,\n\t\t\"b\": [2, 3]\n}\n");
        assert!(!dropped.contains(FactMask::STYLE));
    }
}
