//! XML CST layout reflow (`flow_to_block`, `block_to_flow`) and XML-to-JSON conversion.

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

use super::element_close_tag;
use super::project::project_xml_tape;
use crate::model::cst::SyntaxKind;
use crate::model::cst::editor::BatchEditor;
use crate::model::cst::helpers::{emit_tape_json, push_indent_trivia};
use crate::model::cst::layout::{EditError, XmlElement};
use crate::model::cst::tree::{CstTree, NodeId, TokenId, TriviaKind, TriviaPiece};
use crate::model::cst::trivia::is_multiline_interior;
use crate::model::facts::FactMask;

/// Converts an XML [`CstTree`] to strict RFC 8259 JSON via its projected [`TreeTape`](crate::model::TreeTape),
/// returning the JSON bytes and the [`FactMask`] of XML facts dropped during conversion.
pub fn convert_xml_to_json(tree: &CstTree) -> Result<(Vec<u8>, FactMask), EditError> {
    let (tape, facts, _) = project_xml_tape(tree)?;
    let dropped = facts.map_or(FactMask::NONE, |f| f.mask());
    let mut out = Vec::with_capacity(tree.source().len());
    emit_tape_json(&tape, &mut out)?;
    Ok((out, dropped))
}

pub(crate) fn keep_comment_trivia(
    ed: &mut BatchEditor<'_>,
    owner: NodeId,
    tok: TokenId,
    trailing: bool,
) {
    let slice = if trailing {
        ed.tree().trailing_trivia(tok)
    } else {
        ed.tree().leading_trivia(tok)
    };
    if slice.iter().any(|p| !p.kind().is_comment()) {
        let kept: Vec<TriviaPiece> = slice
            .iter()
            .copied()
            .filter(|p| p.kind().is_comment())
            .collect();
        if trailing {
            ed.replace_trivia_in(owner, tok, None, Some(kept));
        } else {
            ed.replace_trivia_in(owner, tok, Some(kept), None);
        }
    }
}

pub(crate) fn strip_element_interior_tag_ws(ed: &mut BatchEditor<'_>, elem: NodeId) {
    if let Some(open_tag) = XmlElement::tag_node(ed.tree(), elem)
        && let Some(gt) = ed
            .tree()
            .children_of(open_tag)
            .last()
            .and_then(|c| c.as_token())
    {
        keep_comment_trivia(ed, open_tag, gt, true);
    }
    if let Some(close_tag) = element_close_tag(ed.tree(), elem)
        && let Some(clt) = ed.tree().first_token(close_tag)
    {
        keep_comment_trivia(ed, close_tag, clt, false);
    }
}

pub(crate) fn has_text_or_cdata(tree: &CstTree, elem: NodeId) -> bool {
    tree.children_of(elem).iter().any(|c| {
        c.as_node().is_some_and(|n| {
            matches!(
                tree.node(n).map(|x| x.syntax_kind()),
                Some(SyntaxKind::XML_TEXT | SyntaxKind::XML_CDATA)
            )
        })
    })
}

fn structural_children(tree: &CstTree, elem: NodeId) -> Vec<(NodeId, bool)> {
    tree.children_of(elem)
        .iter()
        .filter_map(|c| {
            let nid = c.as_node()?;
            match tree.node(nid)?.syntax_kind() {
                SyntaxKind::XML_ELEMENT => Some((nid, true)),
                SyntaxKind::XML_PI => Some((nid, false)),
                _ => None,
            }
        })
        .collect()
}

pub(crate) fn reflow_element_block(
    tree: &mut CstTree,
    root: NodeId,
    base_indent: &[u8],
    step: &[u8],
    nl: &[u8],
) -> Result<(), EditError> {
    let mut work: Vec<(NodeId, Vec<u8>)> = vec![(root, base_indent.to_vec())];
    let mut ed = BatchEditor::new(tree);
    while let Some((elem, ind)) = work.pop() {
        if XmlElement::has_xml_space_preserve(ed.tree(), elem) || has_text_or_cdata(ed.tree(), elem)
        {
            continue;
        }
        let children = structural_children(ed.tree(), elem);
        if children.is_empty() {
            continue;
        }
        if let Some(open_tag) = XmlElement::tag_node(ed.tree(), elem)
            && let Some(gt) = ed
                .tree()
                .children_of(open_tag)
                .last()
                .and_then(|c| c.as_token())
        {
            let existing = ed.tree().trailing_trivia(gt).to_vec();
            let mut tr = Vec::new();
            for p in existing {
                if p.kind().is_comment() {
                    tr.push(ed.make_synth_trivia(TriviaKind::Space, b" ")?);
                    tr.push(p);
                }
            }
            tr.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
            ed.replace_trivia_in(open_tag, gt, None, Some(tr));
        }
        let mut child_ind = ind.clone();
        child_ind.extend_from_slice(step);
        for &(ch, is_elem) in &children {
            if let Some((fo, ft)) = ed.tree().first_token_with_owner(ch) {
                let existing = ed.tree().leading_trivia(ft).to_vec();
                let mut lead = Vec::new();
                for p in existing {
                    if p.kind().is_comment() {
                        push_indent_trivia(&mut ed, &child_ind, &mut lead)?;
                        lead.push(p);
                        lead.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
                    }
                }
                push_indent_trivia(&mut ed, &child_ind, &mut lead)?;
                ed.replace_trivia_in(fo, ft, Some(lead), None);
            }
            if let Some((lo, lt)) = ed.tree().last_token_with_owner(ch) {
                let existing = ed.tree().trailing_trivia(lt).to_vec();
                let mut tr = Vec::new();
                for p in existing {
                    if p.kind().is_comment() {
                        tr.push(ed.make_synth_trivia(TriviaKind::Space, b" ")?);
                        tr.push(p);
                    }
                }
                tr.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
                ed.replace_trivia_in(lo, lt, None, Some(tr));
            }
            if is_elem {
                work.push((ch, child_ind.clone()));
            }
        }
        if let Some(close_tag) = element_close_tag(ed.tree(), elem)
            && let Some(clt) = ed.tree().first_token(close_tag)
        {
            let existing = ed.tree().leading_trivia(clt).to_vec();
            let mut lead = Vec::new();
            for p in existing {
                if p.kind().is_comment() {
                    push_indent_trivia(&mut ed, &child_ind, &mut lead)?;
                    lead.push(p);
                    lead.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
                }
            }
            push_indent_trivia(&mut ed, &ind, &mut lead)?;
            ed.replace_trivia_in(close_tag, clt, Some(lead), None);
        }
    }
    ed.commit()?;
    Ok(())
}

pub(crate) fn compact_element_flow(tree: &mut CstTree, root: NodeId) -> Result<(), EditError> {
    let mut work = vec![root];
    let mut ed = BatchEditor::new(tree);
    while let Some(elem) = work.pop() {
        if XmlElement::has_xml_space_preserve(ed.tree(), elem) || has_text_or_cdata(ed.tree(), elem)
        {
            continue;
        }
        let children = structural_children(ed.tree(), elem);
        if children.is_empty() {
            continue;
        }
        let multiline = is_multiline_interior(ed.tree(), elem);
        if multiline {
            strip_element_interior_tag_ws(&mut ed, elem);
        }
        for &(ch, is_elem) in &children {
            if multiline {
                if let Some((fo, ft)) = ed.tree().first_token_with_owner(ch) {
                    keep_comment_trivia(&mut ed, fo, ft, false);
                }
                if let Some((lo, lt)) = ed.tree().last_token_with_owner(ch) {
                    keep_comment_trivia(&mut ed, lo, lt, true);
                }
            }
            if is_elem {
                work.push(ch);
            }
        }
    }
    ed.commit()?;
    Ok(())
}
