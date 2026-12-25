//! XML CST layout reflow (`flow_to_block`, `block_to_flow`) and XML-to-JSON conversion.

#![forbid(unsafe_code)]

use alloc::{vec, vec::Vec};

use super::element_close_tag;
use super::layout::XmlElement;
use super::project::{project_xml_tape, xml_tape_to_json_bytes};
use crate::model::NodeKind as NK;
use crate::model::cst::SyntaxKind as SK;
use crate::model::cst::editor::BatchEditor;
use crate::model::cst::helpers::push_indent_trivia;
use crate::model::cst::layout::EditError as EE;
use crate::model::cst::tree::{CstTree, NodeId, TokenId, TriviaPiece};
use crate::model::cst::trivia::is_multiline_interior;
use crate::model::facts::FactMask;

/// Converts an XML [`CstTree`] to strict RFC 8259 JSON via its document-order Markup
/// [`TreeTape`](crate::model::TreeTape), returning `(json_bytes, dropped_facts)`.
pub fn convert_xml_to_json(tree: &CstTree) -> Result<(Vec<u8>, FactMask), EE> {
    let (tape, facts, _) = project_xml_tape(tree)?;
    let mut dropped = facts.map_or(FactMask::NONE, |f| f.mask());
    for node in tape.nodes() {
        match node.kind() {
            Some(NK::Attr) => dropped.insert(FactMask::XML_ATTR),
            Some(NK::Comment) => dropped.insert(FactMask::COMMENT),
            Some(NK::Pi) => dropped.insert(FactMask::XML_PI),
            Some(NK::Doctype) => dropped.insert(FactMask::XML_DOCTYPE),
            _ => {}
        }
    }
    Ok((xml_tape_to_json_bytes(&tape)?, dropped))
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
            ed.set_trail(owner, tok, kept);
        } else {
            ed.set_lead(owner, tok, kept);
        }
    }
}

pub(crate) fn strip_element_interior_tag_ws(ed: &mut BatchEditor<'_>, elem: NodeId) {
    if let Some(open_tag) = XmlElement::tag_node(ed.tree(), elem)
        && let Some(gt) = ed.tree().last_child_token(open_tag)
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
        c.as_node()
            .is_some_and(|n| matches!(tree.kind_of(n), Some(SK::XML_TEXT | SK::XML_CDATA)))
    })
}

fn structural_children(tree: &CstTree, elem: NodeId) -> Vec<(NodeId, bool)> {
    tree.children_of(elem)
        .iter()
        .filter_map(|c| {
            let nid = c.as_node()?;
            match tree.kind_of(nid)? {
                SK::XML_ELEMENT => Some((nid, true)),
                SK::XML_PI => Some((nid, false)),
                _ => None,
            }
        })
        .collect()
}

fn rebuild_comments(
    ed: &mut BatchEditor<'_>,
    owner: NodeId,
    tok: TokenId,
    trailing: bool,
    comment_ind: &[u8],
    final_ind: &[u8],
    nl: &[u8],
) -> Result<(), EE> {
    let existing = if trailing {
        ed.tree().trailing_trivia(tok)
    } else {
        ed.tree().leading_trivia(tok)
    }
    .to_vec();
    let mut out = Vec::new();
    for p in existing.into_iter().filter(|p| p.kind().is_comment()) {
        if trailing {
            out.push(ed.sp()?);
            out.push(p);
        } else {
            push_indent_trivia(ed, comment_ind, &mut out)?;
            out.push(p);
            out.push(ed.nl(nl)?);
        }
    }
    if trailing {
        out.push(ed.nl(nl)?);
        ed.set_trail(owner, tok, out);
    } else {
        push_indent_trivia(ed, final_ind, &mut out)?;
        ed.set_lead(owner, tok, out);
    }
    Ok(())
}

pub(crate) fn reflow_element_block(
    tree: &mut CstTree,
    root: NodeId,
    base_indent: &[u8],
    step: &[u8],
    nl: &[u8],
) -> Result<(), EE> {
    BatchEditor::run(tree, |ed| {
        let mut work = vec![(root, base_indent.to_vec())];
        while let Some((elem, ind)) = work.pop() {
            if XmlElement::has_xml_space_preserve(ed.tree(), elem)
                || has_text_or_cdata(ed.tree(), elem)
            {
                continue;
            }
            let children = structural_children(ed.tree(), elem);
            if children.is_empty() {
                continue;
            }
            if let Some(open_tag) = XmlElement::tag_node(ed.tree(), elem)
                && let Some(gt) = ed.tree().last_child_token(open_tag)
            {
                rebuild_comments(ed, open_tag, gt, true, &[], &[], nl)?;
            }
            let mut child_ind = ind.clone();
            child_ind.extend_from_slice(step);
            for &(ch, is_elem) in &children {
                if let Some((fo, ft)) = ed.tree().first_token_with_owner(ch) {
                    rebuild_comments(ed, fo, ft, false, &child_ind, &child_ind, nl)?;
                }
                if let Some((lo, lt)) = ed.tree().last_token_with_owner(ch) {
                    rebuild_comments(ed, lo, lt, true, &[], &[], nl)?;
                }
                if is_elem {
                    work.push((ch, child_ind.clone()));
                }
            }
            if let Some(close_tag) = element_close_tag(ed.tree(), elem)
                && let Some(clt) = ed.tree().first_token(close_tag)
            {
                rebuild_comments(ed, close_tag, clt, false, &child_ind, &ind, nl)?;
            }
        }
        Ok(())
    })
}

pub(crate) fn compact_element_flow(tree: &mut CstTree, root: NodeId) -> Result<(), EE> {
    BatchEditor::run(tree, |ed| {
        let mut work = vec![root];
        while let Some(elem) = work.pop() {
            if XmlElement::has_xml_space_preserve(ed.tree(), elem)
                || has_text_or_cdata(ed.tree(), elem)
            {
                continue;
            }
            let children = structural_children(ed.tree(), elem);
            if children.is_empty() {
                continue;
            }
            let multiline = is_multiline_interior(ed.tree(), elem);
            if multiline {
                strip_element_interior_tag_ws(ed, elem);
            }
            for &(ch, is_elem) in &children {
                if multiline {
                    if let Some((fo, ft)) = ed.tree().first_token_with_owner(ch) {
                        keep_comment_trivia(ed, fo, ft, false);
                    }
                    if let Some((lo, lt)) = ed.tree().last_token_with_owner(ch) {
                        keep_comment_trivia(ed, lo, lt, true);
                    }
                }
                if is_elem {
                    work.push(ch);
                }
            }
        }
        Ok(())
    })
}
