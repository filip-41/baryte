//! JSON / JSONC / JSON5 layout converters (`flow_to_block`, `block_to_flow`) and strict RFC 8259
//! cross-spec exporter.

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

use super::parse::{decode_json_string_or_ident_checked, normalize_json_number};
use super::{JsonDialect, container_base_indent, entry_value_node};
use crate::model::cst::editor::BatchEditor;
use crate::model::cst::helpers::{
    detect_newline_with_ancestors, format_quoted_string, push_indent_trivia,
};
use crate::model::cst::layout::{DelimitedFlow, EditError, QuoteStyle};
use crate::model::cst::tree::{
    ChildId, CstTree, NodeId, TokenId, TriviaKind, TriviaPiece, token_flags,
};
use crate::model::cst::{SyntaxKind, TokenKind};
use crate::model::facts::FactMask;

/// Converts any JSON / JSONC / JSON5 [`CstTree`] to strict RFC 8259 JSON bytes, stripping comments
/// and trailing commas and normalizing JSON5 syntax, reporting dropped fact kinds in [`FactMask`].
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
            if tree
                .node(nid)
                .is_some_and(|n| matches!(n.syntax_kind(), SyntaxKind::OBJECT | SyntaxKind::ARRAY))
                && let Some(&last_i) = DelimitedFlow::item_indices(tree, nid).last()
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
                TokenKind::STRING
                    if tok.has_flag(token_flags::SINGLE_QUOTED)
                        || (dialect == JsonDialect::Json5
                            && (raw.contains(&b'\\')
                                || raw.iter().any(|&b| b < 0x20 || b == 0x7F))) =>
                {
                    let dec = decode_json_string_or_ident_checked(raw, dialect)?;
                    let before = out.len();
                    format_quoted_string(
                        core::str::from_utf8(&dec).map_err(|_| EditError::SyntaxError)?,
                        QuoteStyle::Double,
                        &mut out,
                    );
                    if &out[before..] != raw {
                        dropped.insert(FactMask::STYLE);
                    }
                }
                TokenKind::IDENT => {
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
        } else if p.kind() == TriviaKind::Space && !bytes.iter().all(|&b| b == b' ') {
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
    editor: &mut BatchEditor<'_>,
    container: NodeId,
    indent_step: &[u8],
) -> Result<(), EditError> {
    let nl = detect_newline_with_ancestors(editor.tree(), container);
    let mut stack = vec![(container, container_base_indent(editor.tree(), container))];
    while let Some((nid, cur_ind)) = stack.pop() {
        if !editor
            .tree()
            .node(nid)
            .is_some_and(|n| matches!(n.syntax_kind(), SyntaxKind::OBJECT | SyntaxKind::ARRAY))
        {
            continue;
        }
        let items = DelimitedFlow::item_indices(editor.tree(), nid);
        if items.is_empty() {
            continue;
        }
        let mut child_ind = cur_ind.clone();
        child_ind.extend_from_slice(indent_step);
        let kids = editor.tree().children_of(nid).to_vec();
        if let Some(ot) = kids.first().and_then(|c| c.as_token()) {
            append_missing_nl(editor, nid, ot, nl)?;
        }
        for &idx in &items {
            let Some(item) = kids[idx].as_node() else {
                continue;
            };
            if let Some((fo, ft)) = editor.tree().first_token_with_owner(item) {
                let mut lead = strip_trailing_ws(editor.tree().leading_trivia(ft));
                push_indent_trivia(editor, &child_ind, &mut lead)?;
                editor.replace_trivia_in(fo, ft, Some(lead), None);
            }
            if let Some(col) = editor
                .tree()
                .children_of(item)
                .get(1)
                .and_then(|c| c.as_token())
                && editor.tree().token_bytes(col) == b":"
                && editor.tree().trailing_trivia(col).is_empty()
            {
                let sp = editor.make_synth_trivia(TriviaKind::Space, b" ")?;
                editor.replace_trivia_in(item, col, None, Some(vec![sp]));
            }
            if let Some((lo, lt)) = editor.tree().last_token_with_owner(item) {
                append_missing_nl(editor, lo, lt, nl)?;
            }
            if let Some(vn) = entry_value_node(editor.tree(), item) {
                stack.push((vn, child_ind.clone()));
            }
        }
        if let Some(ct) = kids.last().and_then(|c| c.as_token()) {
            let mut lead = strip_trailing_ws(editor.tree().leading_trivia(ct));
            push_indent_trivia(editor, &cur_ind, &mut lead)?;
            editor.replace_trivia_in(nid, ct, Some(lead), None);
        }
    }
    Ok(())
}

/// Collapses a multiline container subtree into single-line flow layout, preserving comments safely.
pub(crate) fn format_block_to_flow(
    editor: &mut BatchEditor<'_>,
    container: NodeId,
) -> Result<(), EditError> {
    let mut stack = vec![container];
    while let Some(nid) = stack.pop() {
        if !editor
            .tree()
            .node(nid)
            .is_some_and(|n| matches!(n.syntax_kind(), SyntaxKind::OBJECT | SyntaxKind::ARRAY))
        {
            continue;
        }
        let (kids, items) = (
            editor.tree().children_of(nid).to_vec(),
            DelimitedFlow::item_indices(editor.tree(), nid),
        );
        if let Some(ot) = kids.first().and_then(|c| c.as_token()) {
            let tr = collapse_padded(editor, ot, true, false, false)?;
            editor.replace_trivia_in(nid, ot, None, Some(tr));
        }
        for (pos, &idx) in items.iter().enumerate() {
            let Some(item) = kids[idx].as_node() else {
                continue;
            };
            let is_member = editor
                .tree()
                .node(item)
                .is_some_and(|n| n.syntax_kind() == SyntaxKind::MEMBER);
            let item_kids = editor.tree().children_of(item).to_vec();
            let comma = DelimitedFlow::item_comma_token(editor.tree(), item);
            let vn = entry_value_node(editor.tree(), item);
            let sep_after = pos + 1 < items.len();

            if is_member {
                if let Some(kt) = item_kids.first().and_then(|c| c.as_token()) {
                    let l = collapse_padded(editor, kt, false, false, true)?;
                    let t = collapse_padded(editor, kt, true, true, false)?;
                    editor.replace_trivia_in(item, kt, Some(l), Some(t));
                }
                if let Some(col) = item_kids.get(1).and_then(|c| c.as_token()) {
                    let l = collapse_padded(editor, col, false, true, false)?;
                    let mut t = collapse_padded(editor, col, true, true, false)?;
                    t.push(editor.make_synth_trivia(TriviaKind::Space, b" ")?);
                    editor.replace_trivia_in(item, col, Some(l), Some(t));
                }
                if let Some(vn_id) = vn
                    && let Some((vfo, vft)) = editor.tree().first_token_with_owner(vn_id)
                {
                    let l = collapse_padded(editor, vft, false, false, true)?;
                    editor.replace_trivia_in(vfo, vft, Some(l), None);
                }
            } else if let Some((fo, ft)) = editor.tree().first_token_with_owner(item) {
                let l = collapse_padded(editor, ft, false, false, true)?;
                editor.replace_trivia_in(fo, ft, Some(l), None);
            }

            if let Some(comma_tok) = comma {
                if let Some(vn_id) = vn
                    && let Some((vlo, vlt)) = editor.tree().last_token_with_owner(vn_id)
                {
                    let t = collapse_padded(editor, vlt, true, true, false)?;
                    editor.replace_trivia_in(vlo, vlt, None, Some(t));
                }
                let cl = collapse_padded(editor, comma_tok, false, true, false)?;
                let mut ct = collapse_padded(editor, comma_tok, true, true, false)?;
                if sep_after {
                    ct.push(editor.make_synth_trivia(TriviaKind::Space, b" ")?);
                }
                editor.replace_trivia_in(item, comma_tok, Some(cl), Some(ct));
            } else if let Some((lo, lt)) = editor.tree().last_token_with_owner(item) {
                let mut t = collapse_padded(editor, lt, true, true, false)?;
                if sep_after {
                    t.push(editor.make_synth_trivia(TriviaKind::Space, b" ")?);
                }
                editor.replace_trivia_in(lo, lt, None, Some(t));
            }
            if let Some(vn_id) = vn {
                stack.push(vn_id);
            }
        }
        if let Some(ct) = kids.last().and_then(|c| c.as_token()) {
            let lead = collapse_padded(editor, ct, false, false, false)?;
            editor.replace_trivia_in(nid, ct, Some(lead), None);
        }
    }
    Ok(())
}

pub(super) fn append_missing_nl(
    ed: &mut BatchEditor<'_>,
    owner: NodeId,
    tok: TokenId,
    nl: &[u8],
) -> Result<bool, EditError> {
    if ed
        .tree()
        .trailing_trivia(tok)
        .iter()
        .any(|p| p.kind() == TriviaKind::Newline)
    {
        return Ok(false);
    }
    let mut tr = ed.tree().trailing_trivia(tok).to_vec();
    while tr.last().is_some_and(|p| p.kind().is_horizontal_ws()) {
        tr.pop();
    }
    tr.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
    ed.replace_trivia_in(owner, tok, None, Some(tr));
    Ok(true)
}

fn strip_trailing_ws(trivia: &[TriviaPiece]) -> Vec<TriviaPiece> {
    let end = trivia
        .iter()
        .rposition(|p| !p.kind().is_horizontal_ws())
        .map_or(0, |p| p + 1);
    trivia[..end].to_vec()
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
        out.push(ed.make_synth_trivia(TriviaKind::Space, b" ")?);
    }
    for (idx, (kind, bytes)) in comments.into_iter().enumerate() {
        if idx > 0 {
            out.push(ed.make_synth_trivia(TriviaKind::Space, b" ")?);
        }
        push_inline_comment_piece(ed, kind, &bytes, &mut out)?;
    }
    if pad_after {
        out.push(ed.make_synth_trivia(TriviaKind::Space, b" ")?);
    }
    Ok(out)
}
