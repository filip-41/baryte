//! XML-specific CST structural layout helpers (`XmlElement` and `XmlAttrList`).

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

use crate::model::cst::editor::BatchEditor;
use crate::model::cst::helpers::{detect_newline_with_ancestors, push_indent_trivia};
use crate::model::cst::layout::{EditError, QuoteStyle};
use crate::model::cst::tree::{
    ChildId, CstTree, NodeId, TriviaKind, TriviaPiece, node_flags, token_flags,
};
use crate::model::cst::trivia::leading_indent_bytes;
use crate::model::cst::{SyntaxKind, TokenKind};

/// Layout operations for XML elements (`<tag>...</tag>` and `<tag/>`).
pub struct XmlElement;

impl XmlElement {
    /// Returns the `XML_OPEN_TAG` or `XML_EMPTY_TAG` child of `elem`.
    #[must_use]
    pub fn tag_node(tree: &CstTree, elem: NodeId) -> Option<NodeId> {
        tree.children_of(elem).iter().find_map(|c| {
            let nid = c.as_node()?;
            matches!(
                tree.node(nid)?.syntax_kind(),
                SyntaxKind::XML_OPEN_TAG | SyntaxKind::XML_EMPTY_TAG
            )
            .then_some(nid)
        })
    }

    /// Returns `true` if `elem` is self-closing (`<tag .../>`).
    #[must_use]
    pub fn is_self_closing(tree: &CstTree, elem: NodeId) -> bool {
        Self::tag_node(tree, elem)
            .and_then(|t| tree.node(t))
            .is_some_and(|n| n.syntax_kind() == SyntaxKind::XML_EMPTY_TAG)
    }

    /// Returns `Some(true)` if `elem` declares `xml:space="preserve"`, `Some(false)` if it
    /// declares `xml:space="default"`, or `None` if it carries no recognized `xml:space` override.
    #[must_use]
    pub fn explicit_xml_space(tree: &CstTree, elem: NodeId) -> Option<bool> {
        let tag = Self::tag_node(tree, elem)?;
        let (_, attr) = XmlAttrList::find_attr(tree, tag, b"xml:space")?;
        let val_tok = tree.last_token(attr)?;
        let raw = tree.token_bytes(val_tok);
        if raw.len() < 2 || raw[0] != raw[raw.len() - 1] || !matches!(raw[0], b'"' | b'\'') {
            return None;
        }
        match &raw[1..raw.len() - 1] {
            b"preserve" => Some(true),
            b"default" => Some(false),
            _ => None,
        }
    }

    /// Returns `true` if the effective `xml:space` state at `elem` is `"preserve"`.
    #[must_use]
    pub fn has_xml_space_preserve(tree: &CstTree, mut elem: NodeId) -> bool {
        let mut saw_flag = false;
        while let Some(n) = tree.node(elem) {
            if let Some(explicit) = Self::explicit_xml_space(tree, elem) {
                return explicit;
            }
            if n.has_flag(node_flags::XML_SPACE_PRESERVE) {
                saw_flag = true;
            }
            let p = NodeId(n.parent);
            if p.is_none() {
                break;
            }
            elem = p;
        }
        saw_flag
    }

    /// Iterates direct `XML_ELEMENT` children yielding `(child_idx, NodeId)`.
    pub fn child_elements(
        tree: &CstTree,
        elem: NodeId,
    ) -> impl Iterator<Item = (usize, NodeId)> + '_ {
        tree.children_of(elem)
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                let nid = c.as_node()?;
                (tree.node(nid)?.syntax_kind() == SyntaxKind::XML_ELEMENT).then_some((i, nid))
            })
    }

    /// Expands `<tag .../>` into `<tag ...></tag>` and returns the new `XML_CLOSE_TAG` [`NodeId`].
    pub fn expand_self_closing(
        editor: &mut BatchEditor<'_>,
        elem: NodeId,
        tag_name: &[u8],
        multiline: bool,
    ) -> Result<NodeId, EditError> {
        let tag_nid = Self::tag_node(editor.tree(), elem).ok_or(EditError::InvalidTarget)?;
        let tag_node = *editor
            .tree()
            .node(tag_nid)
            .ok_or(EditError::InvalidTarget)?;
        if tag_node.syntax_kind() != SyntaxKind::XML_EMPTY_TAG {
            return Err(EditError::InvalidTarget);
        }
        let end_tok = editor
            .tree()
            .children_of(tag_nid)
            .last()
            .and_then(|c| c.as_token())
            .ok_or(EditError::InvalidTarget)?;
        let orig_tr = editor.tree().trailing_trivia(end_tok).to_vec();
        let nl = detect_newline_with_ancestors(editor.tree(), elem);
        let indent = leading_indent_bytes(editor.tree(), elem);

        editor.replace_token_bytes_in(tag_nid, end_tok, b">".to_vec());
        let open_tr = if multiline {
            vec![editor.make_synth_trivia(TriviaKind::Newline, nl)?]
        } else {
            Vec::new()
        };
        editor.replace_trivia_in(tag_nid, end_tok, None, Some(open_tr));
        editor.set_node_kind_flags(tag_nid, SyntaxKind::XML_OPEN_TAG, tag_node.flags);

        let mut close_lead = Vec::new();
        if multiline && !indent.is_empty() {
            push_indent_trivia(editor, &indent, &mut close_lead)?;
        }
        let t0 = editor.alloc_synth_token(TokenKind::PUNCT, 0, b"</", &close_lead, &[])?;
        let t1 = editor.alloc_synth_token(TokenKind::IDENT, 0, tag_name, &[], &[])?;
        let t2 = editor.alloc_synth_token(TokenKind::PUNCT, 0, b">", &[], &orig_tr)?;
        let close = editor.alloc_synth_node(
            SyntaxKind::XML_CLOSE_TAG,
            0,
            0,
            &[
                ChildId::token(t0)?,
                ChildId::token(t1)?,
                ChildId::token(t2)?,
            ],
        )?;
        let end = editor.tree().children_of(elem).len();
        editor.splice_children(elem, end..end, vec![ChildId::node(close)?]);
        Ok(close)
    }
}

/// Layout operations for XML tag attribute lists.
pub struct XmlAttrList;

impl XmlAttrList {
    /// Inherits quote style (`'` vs `"`) from the last existing `XML_ATTR` inside `tag_node`.
    #[must_use]
    pub fn detect_quote_style(tree: &CstTree, tag_node: NodeId) -> QuoteStyle {
        let single = tree
            .children_of(tag_node)
            .iter()
            .rev()
            .find_map(|c| {
                let nid = c.as_node()?;
                (tree.node(nid)?.syntax_kind() == SyntaxKind::XML_ATTR).then_some(nid)
            })
            .and_then(|nid| tree.token(tree.last_token(nid)?))
            .is_some_and(|t| t.has_flag(token_flags::SINGLE_QUOTED));
        if single {
            QuoteStyle::Single
        } else {
            QuoteStyle::Double
        }
    }

    /// Returns inter-attribute separator trivia (from the last `XML_ATTR`'s leading trivia, or
    /// `" "` if none exist).
    pub fn detect_separator(
        editor: &mut BatchEditor<'_>,
        tag_node: NodeId,
    ) -> Result<Vec<TriviaPiece>, EditError> {
        let existing = editor
            .tree()
            .children_of(tag_node)
            .iter()
            .rev()
            .find_map(|c| {
                let nid = c.as_node()?;
                (editor.tree().node(nid)?.syntax_kind() == SyntaxKind::XML_ATTR).then_some(nid)
            })
            .and_then(|nid| editor.tree().first_token(nid))
            .map(|tid| editor.tree().leading_trivia(tid).to_vec())
            .filter(|v| !v.is_empty());
        match existing {
            Some(v) => Ok(v),
            None => Ok(vec![editor.make_synth_trivia(TriviaKind::Space, b" ")?]),
        }
    }

    /// Finds an attribute by raw name inside `tag_node`.
    #[must_use]
    pub fn find_attr(tree: &CstTree, tag_node: NodeId, name: &[u8]) -> Option<(usize, NodeId)> {
        tree.children_of(tag_node)
            .iter()
            .enumerate()
            .find_map(|(i, c)| {
                let nid = c.as_node()?;
                (tree.node(nid)?.syntax_kind() == SyntaxKind::XML_ATTR
                    && tree.token_bytes(tree.first_token(nid)?) == name)
                    .then_some((i, nid))
            })
    }

    /// Deletes the attribute at `child_idx` inside `tag_node`.
    pub fn delete_attr(
        editor: &mut BatchEditor<'_>,
        tag_node: NodeId,
        child_idx: usize,
    ) -> Result<(), EditError> {
        let ok = editor
            .tree()
            .children_of(tag_node)
            .get(child_idx)
            .and_then(|c| c.as_node())
            .and_then(|n| editor.tree().node(n))
            .is_some_and(|n| n.syntax_kind() == SyntaxKind::XML_ATTR);
        if !ok {
            return Err(EditError::NotFound);
        }
        editor.splice_children(tag_node, child_idx..child_idx + 1, Vec::new());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::cst::FormatId;
    use crate::model::cst::source::{SourceBuf, SpanRef};
    use crate::model::cst::tree::CstBuilder;

    #[test]
    fn xml_attr_list_and_self_closing_expansion() {
        let raw = b"<item id='1' name='a'/>".to_vec();
        let src = SourceBuf::from_utf8(raw.clone()).unwrap();
        let mut b = CstBuilder::new(FormatId::Xml, src);
        let elem = b.start_node(SyntaxKind::XML_ELEMENT, 0, 0).unwrap();
        let tag = b.start_node(SyntaxKind::XML_EMPTY_TAG, 0, 0).unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(0, 1).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::IDENT,
            0,
            SpanRef::source(1, 4).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.start_node(SyntaxKind::XML_ATTR, 0, 0).unwrap();
        b.push_token(
            TokenKind::IDENT,
            0,
            SpanRef::source(6, 2).unwrap(),
            &[TriviaPiece::new(TriviaKind::Space, false, 5, 1).unwrap()],
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(8, 1).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::STRING,
            token_flags::SINGLE_QUOTED,
            SpanRef::source(9, 3).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.finish_node().unwrap();
        b.start_node(SyntaxKind::XML_ATTR, 0, 0).unwrap();
        b.push_token(
            TokenKind::IDENT,
            0,
            SpanRef::source(13, 4).unwrap(),
            &[TriviaPiece::new(TriviaKind::Space, false, 12, 1).unwrap()],
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(17, 1).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::STRING,
            token_flags::SINGLE_QUOTED,
            SpanRef::source(18, 3).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.finish_node().unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(21, 2).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.finish_node().unwrap();
        b.finish_node().unwrap();
        let mut tree = b.finish().unwrap();
        assert_eq!(tree.render(), raw);

        assert_eq!(
            XmlAttrList::detect_quote_style(&tree, tag),
            QuoteStyle::Single
        );
        assert!(XmlElement::is_self_closing(&tree, elem));
        let (idx, _) = XmlAttrList::find_attr(&tree, tag, b"id").unwrap();

        let mut ed = BatchEditor::new(&mut tree);
        XmlAttrList::delete_attr(&mut ed, tag, idx).unwrap();
        XmlElement::expand_self_closing(&mut ed, elem, b"item", false).unwrap();
        ed.commit().unwrap();
        assert_eq!(
            core::str::from_utf8(&tree.render()).unwrap(),
            "<item name='a'></item>"
        );
        assert!(!XmlElement::is_self_closing(&tree, elem));
    }

    #[test]
    fn xml_space_preserve_and_expand_self_closing_inherits_crlf_tab() {
        let xsrc = SourceBuf::from_utf8(b"<a><b/></a>".to_vec()).unwrap();
        let mut xb = CstBuilder::new(FormatId::Xml, xsrc);
        let parent = xb
            .start_node(SyntaxKind::XML_ELEMENT, node_flags::XML_SPACE_PRESERVE, 0)
            .unwrap();
        let child = xb.start_node(SyntaxKind::XML_ELEMENT, 0, 0).unwrap();
        xb.finish_node().unwrap();
        xb.finish_node().unwrap();
        let xtree = xb.finish().unwrap();
        assert!(XmlElement::has_xml_space_preserve(&xtree, parent));
        assert!(XmlElement::has_xml_space_preserve(&xtree, child));
        assert_eq!(XmlElement::child_elements(&xtree, parent).count(), 1);

        let raw = b"<root>\r\n\t<item/>\r\n</root>".to_vec();
        let src = SourceBuf::from_utf8(raw.clone()).unwrap();
        let mut b = CstBuilder::new(FormatId::Xml, src);
        b.start_node(SyntaxKind::XML_ELEMENT, 0, 0).unwrap();
        b.start_node(SyntaxKind::XML_OPEN_TAG, 0, 0).unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(0, 6).unwrap(),
            &[],
            &[TriviaPiece::new(TriviaKind::Newline, false, 6, 2).unwrap()],
        )
        .unwrap();
        b.finish_node().unwrap();
        let item = b.start_node(SyntaxKind::XML_ELEMENT, 0, 0).unwrap();
        b.start_node(SyntaxKind::XML_EMPTY_TAG, 0, 0).unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(9, 1).unwrap(),
            &[TriviaPiece::new(TriviaKind::Tab, false, 8, 1).unwrap()],
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::IDENT,
            0,
            SpanRef::source(10, 4).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(14, 2).unwrap(),
            &[],
            &[TriviaPiece::new(TriviaKind::Newline, false, 16, 2).unwrap()],
        )
        .unwrap();
        b.finish_node().unwrap();
        b.finish_node().unwrap();
        b.start_node(SyntaxKind::XML_CLOSE_TAG, 0, 0).unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(18, 7).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.finish_node().unwrap();
        b.finish_node().unwrap();
        let mut tree = b.finish().unwrap();
        assert_eq!(tree.render(), raw);

        let mut ed = BatchEditor::new(&mut tree);
        let close = XmlElement::expand_self_closing(&mut ed, item, b"item", true).unwrap();
        ed.commit().unwrap();
        assert_eq!(
            core::str::from_utf8(&tree.render()).unwrap(),
            "<root>\r\n\t<item>\r\n\t</item>\r\n</root>"
        );
        let close_tok = tree.first_token(close).unwrap();
        assert_eq!(tree.leading_trivia(close_tok)[0].kind(), TriviaKind::Tab);
    }
}
