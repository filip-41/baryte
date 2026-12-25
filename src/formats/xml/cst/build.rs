//! Synthetic XML 1.0 CST node builders, raw fragment importer, attribute mutators, and
//! indentation-shifting utilities.

#![forbid(unsafe_code)]

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use super::layout::{XmlAttrList, XmlElement};
use super::ns::EffectiveNsScope;
use super::parse::{parse_xml_cst, parse_xml_cst_with_depth};
use super::{
    MAX_XML_DEPTH, detect_child_indent, detect_indent_step, element_close_tag, element_tag_name,
    escape_xml_attr, escape_xml_text, is_valid_qname, is_xml_ws, root_element, subtree_height,
    validate_xml_pi,
};
use crate::model::cst::driver::ValueSpec;
use crate::model::cst::editor::BatchEditor;
use crate::model::cst::helpers::{
    clone_subtree, clone_trivia, detect_newline_with_ancestors, push_indent_trivia,
    shift_interior_lines,
};
use crate::model::cst::layout::{EditError, QuoteStyle};
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{
    ChildId, CstTree, NodeId, TokenId, TriviaKind, TriviaPiece, node_flags, token_flags,
};
use crate::model::cst::trivia::{is_multiline_interior, leading_indent_bytes};
use crate::model::cst::{CstLimitError, SyntaxKind, TokenKind};

/// Layout context inherited when building synthetic XML elements.
#[derive(Debug, Clone)]
pub(crate) struct XmlBuildCtx {
    pub indent: Vec<u8>,
    pub step: Vec<u8>,
    pub nl: &'static [u8],
    pub multiline: bool,
    pub preserve_space: bool,
}

impl XmlBuildCtx {
    pub(crate) fn for_children_of(tree: &CstTree, parent: NodeId) -> Self {
        let nl = detect_newline_with_ancestors(tree, parent);
        let step = detect_indent_step(tree, parent);
        let preserve_space = XmlElement::has_xml_space_preserve(tree, parent);
        let multiline = !preserve_space
            && (is_multiline_interior(tree, parent)
                || tree
                    .node(parent)
                    .and_then(|n| tree.node(NodeId(n.parent)))
                    .is_some_and(|_| is_multiline_interior(tree, tree.root())));
        let indent = if multiline {
            detect_child_indent(tree, parent)
        } else {
            Vec::new()
        };
        Self {
            indent,
            step,
            nl,
            multiline,
            preserve_space,
        }
    }

    pub(crate) fn child_level(&self) -> Self {
        let mut indent = self.indent.clone();
        if self.multiline {
            indent.extend_from_slice(&self.step);
        }
        Self {
            indent,
            step: self.step.clone(),
            nl: self.nl,
            multiline: self.multiline,
            preserve_space: self.preserve_space,
        }
    }
}

/// Formats a primitive scalar [`ValueSpec`] into XML-escaped character data.
pub(crate) fn format_xml_scalar_bytes(value: &ValueSpec) -> Result<Vec<u8>, EditError> {
    let mut out = Vec::new();
    match value {
        ValueSpec::Null => {}
        ValueSpec::Bool(b) => out.extend_from_slice(if *b { b"true" } else { b"false" }),
        ValueSpec::Int(n) => out.extend_from_slice(format!("{n}").as_bytes()),
        ValueSpec::Float(f) => {
            if !f.is_finite() {
                return Err(EditError::UnspellableValue);
            }
            out.extend_from_slice(format!("{f}").as_bytes());
        }
        ValueSpec::String(s) => escape_xml_text(s, &mut out)?,
        _ => return Err(EditError::UnspellableValue),
    }
    Ok(out)
}

/// Formats a primitive scalar [`ValueSpec`] into XML-escaped element text, encoding the leading
/// whitespace byte via a numeric character reference when `!preserve_space` so whitespace-only
/// strings round-trip as `XML_TEXT` instead of insignificant trivia.
pub(crate) fn format_xml_scalar_for_text(
    value: &ValueSpec,
    preserve_space: bool,
) -> Result<Vec<u8>, EditError> {
    let mut escaped = format_xml_scalar_bytes(value)?;
    if !preserve_space && !escaped.is_empty() && escaped.iter().all(|&b| is_xml_ws(b)) {
        let prefix: &[u8] = match escaped[0] {
            b' ' => b"&#32;",
            b'\t' => b"&#9;",
            b'\n' => b"&#10;",
            _ => b"&#13;",
        };
        let mut enc = Vec::with_capacity(escaped.len() + prefix.len() - 1);
        enc.extend_from_slice(prefix);
        enc.extend_from_slice(&escaped[1..]);
        escaped = enc;
    }
    Ok(escaped)
}

/// Parameters for building a synthetic `XML_ELEMENT` node.
pub(crate) struct ElemOuterTrivia {
    pub lead: Vec<TriviaPiece>,
    pub trail: Vec<TriviaPiece>,
}

/// Builds outer leading/trailing trivia for a child element under `ctx`.
pub(crate) fn child_outer_trivia(
    ed: &mut BatchEditor<'_>,
    ctx: &XmlBuildCtx,
) -> Result<ElemOuterTrivia, EditError> {
    let mut lead = Vec::new();
    let mut trail = Vec::new();
    if ctx.multiline {
        push_indent_trivia(ed, &ctx.indent, &mut lead)?;
        trail.push(ed.make_synth_trivia(TriviaKind::Newline, ctx.nl)?);
    }
    Ok(ElemOuterTrivia { lead, trail })
}

fn build_scoped_wrapper_bytes(
    raw: &str,
    scope: &EffectiveNsScope,
    preserve_space: bool,
) -> Result<Vec<u8>, EditError> {
    let mut wrapper = Vec::with_capacity(raw.len() + 64);
    wrapper.extend_from_slice(b"<_stury_wrap");
    if preserve_space {
        wrapper.extend_from_slice(b" xml:space=\"preserve\"");
    }
    if let Some(duri) = &scope.default_ns {
        wrapper.extend_from_slice(b" xmlns=");
        let s = core::str::from_utf8(duri).map_err(|_| EditError::SyntaxError)?;
        escape_xml_attr(s, QuoteStyle::Double, &mut wrapper)?;
    }
    for (p, u) in &scope.prefixes {
        wrapper.extend_from_slice(b" xmlns:");
        wrapper.extend_from_slice(p);
        wrapper.push(b'=');
        let s = core::str::from_utf8(u).map_err(|_| EditError::SyntaxError)?;
        escape_xml_attr(s, QuoteStyle::Double, &mut wrapper)?;
    }
    wrapper.push(b'>');
    wrapper.extend_from_slice(raw.as_bytes());
    wrapper.extend_from_slice(b"</_stury_wrap>");
    Ok(wrapper)
}

/// Parses a `ValueSpec::Raw` element body inside a namespace-scoped wrapper element and enforces
/// `parent_depth + subtree_height <= MAX_XML_DEPTH`.
pub(crate) fn parse_raw_xml_body(
    raw: &str,
    scope: &EffectiveNsScope,
    parent_depth: usize,
    preserve_space: bool,
) -> Result<CstTree, EditError> {
    let wrapper_bytes = build_scoped_wrapper_bytes(raw, scope, preserve_space)?;
    let parsed = parse_xml_cst(SourceBuf::from_utf8(wrapper_bytes)?)?;
    let wrapper = root_element(&parsed).ok_or(EditError::SyntaxError)?;
    if parent_depth + subtree_height(&parsed, wrapper) > MAX_XML_DEPTH {
        return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
    }
    Ok(parsed)
}

/// Builds a synthetic `XML_ELEMENT` (`<tag>...</tag>` or `<tag/>`) representing `(tag_name, value)`.
pub(crate) fn build_xml_element(
    ed: &mut BatchEditor<'_>,
    tag_name: &str,
    value: &ValueSpec,
    ctx: &XmlBuildCtx,
    scope: &EffectiveNsScope,
    outer: ElemOuterTrivia,
    depth: usize,
) -> Result<NodeId, EditError> {
    let ElemOuterTrivia { lead, trail } = outer;
    if depth >= MAX_XML_DEPTH {
        return Err(EditError::Limit(CstLimitError::NodeLimitExceeded));
    }
    if !is_valid_qname(tag_name) {
        return Err(EditError::BadName);
    }
    let name_bytes = tag_name.as_bytes();
    let elem_flags = if ctx.preserve_space {
        node_flags::XML_SPACE_PRESERVE
    } else {
        0
    };
    match value {
        ValueSpec::Null => build_empty_element(ed, name_bytes, elem_flags, &lead, &trail),
        ValueSpec::Bool(_) | ValueSpec::Int(_) | ValueSpec::Float(_) | ValueSpec::String(_) => {
            let text = format_xml_scalar_for_text(value, ctx.preserve_space)?;
            build_text_element(ed, name_bytes, elem_flags, &text, &lead, &trail)
        }
        ValueSpec::Array(_) => Err(EditError::UnspellableValue),
        ValueSpec::Raw(raw) => {
            let parsed = parse_raw_xml_body(raw, scope, depth, ctx.preserve_space)?;
            let wrapper = root_element(&parsed).ok_or(EditError::SyntaxError)?;
            let open_trail = XmlElement::tag_node(&parsed, wrapper)
                .and_then(|t| parsed.children_of(t).last().and_then(|c| c.as_token()))
                .map(|gt| clone_trivia(ed, &parsed, parsed.trailing_trivia(gt)))
                .transpose()?
                .unwrap_or_default();
            let close_lead = element_close_tag(&parsed, wrapper)
                .and_then(|ct| parsed.first_token(ct))
                .map(|clt| clone_trivia(ed, &parsed, parsed.leading_trivia(clt)))
                .transpose()?
                .unwrap_or_default();
            let mut body_kids = Vec::new();
            for &c in parsed.children_of(wrapper) {
                let Some(cnid) = c.as_node() else { continue };
                if matches!(
                    parsed.node(cnid).map(|n| n.syntax_kind()),
                    Some(
                        SyntaxKind::XML_OPEN_TAG
                            | SyntaxKind::XML_EMPTY_TAG
                            | SyntaxKind::XML_CLOSE_TAG
                    )
                ) {
                    continue;
                }
                let f_lead = parsed
                    .first_token(cnid)
                    .map(|t| clone_trivia(ed, &parsed, parsed.leading_trivia(t)))
                    .transpose()?
                    .unwrap_or_default();
                let l_trail = parsed
                    .last_token(cnid)
                    .map(|t| clone_trivia(ed, &parsed, parsed.trailing_trivia(t)))
                    .transpose()?
                    .unwrap_or_default();
                let cloned = clone_subtree(ed, Some(&parsed), cnid, None, &f_lead, &l_trail)?;
                body_kids.push(ChildId::node(cloned)?);
            }
            build_element_with_body(
                ed,
                name_bytes,
                elem_flags,
                body_kids,
                ElementBodyTrivia {
                    open_lead: &lead,
                    open_trail: &open_trail,
                    close_lead: &close_lead,
                    close_trail: &trail,
                },
            )
        }
        ValueSpec::Object(members) => {
            if members.is_empty() {
                return build_empty_element(ed, name_bytes, elem_flags, &lead, &trail);
            }
            let child_ctx = ctx.child_level();
            let mut body_kids = Vec::new();
            for (k, v) in members {
                if !is_valid_qname(k) {
                    return Err(EditError::BadName);
                }
                match v {
                    ValueSpec::Array(items) => {
                        if items.is_empty() {
                            return Err(EditError::EmptyMarkupArray);
                        }
                        for item in items {
                            if matches!(item, ValueSpec::Array(_)) {
                                return Err(EditError::UnspellableValue);
                            }
                            let c_outer = child_outer_trivia(ed, &child_ctx)?;
                            let child = build_xml_element(
                                ed,
                                k,
                                item,
                                &child_ctx,
                                scope,
                                c_outer,
                                depth + 1,
                            )?;
                            body_kids.push(ChildId::node(child)?);
                        }
                    }
                    other => {
                        let c_outer = child_outer_trivia(ed, &child_ctx)?;
                        let child =
                            build_xml_element(ed, k, other, &child_ctx, scope, c_outer, depth + 1)?;
                        body_kids.push(ChildId::node(child)?);
                    }
                }
            }
            let open_trail = if ctx.multiline {
                vec![ed.make_synth_trivia(TriviaKind::Newline, ctx.nl)?]
            } else {
                Vec::new()
            };
            let mut close_lead = Vec::new();
            if ctx.multiline && !ctx.indent.is_empty() {
                push_indent_trivia(ed, &ctx.indent, &mut close_lead)?;
            }
            build_element_with_body(
                ed,
                name_bytes,
                elem_flags,
                body_kids,
                ElementBodyTrivia {
                    open_lead: &lead,
                    open_trail: &open_trail,
                    close_lead: &close_lead,
                    close_trail: &trail,
                },
            )
        }
    }
}

fn build_empty_element(
    ed: &mut BatchEditor<'_>,
    name: &[u8],
    elem_flags: u16,
    lead: &[TriviaPiece],
    trail: &[TriviaPiece],
) -> Result<NodeId, EditError> {
    let t_lt = ed.alloc_synth_token(TokenKind::PUNCT, 0, b"<", lead, &[])?;
    let t_name = ed.alloc_synth_token(TokenKind::IDENT, 0, name, &[], &[])?;
    let t_end = ed.alloc_synth_token(TokenKind::PUNCT, 0, b"/>", &[], trail)?;
    let tag = ed.alloc_synth_node(
        SyntaxKind::XML_EMPTY_TAG,
        0,
        0,
        &[
            ChildId::token(t_lt)?,
            ChildId::token(t_name)?,
            ChildId::token(t_end)?,
        ],
    )?;
    Ok(ed.alloc_synth_node(
        SyntaxKind::XML_ELEMENT,
        elem_flags,
        0,
        &[ChildId::node(tag)?],
    )?)
}

fn build_text_element(
    ed: &mut BatchEditor<'_>,
    name: &[u8],
    elem_flags: u16,
    escaped_text: &[u8],
    lead: &[TriviaPiece],
    trail: &[TriviaPiece],
) -> Result<NodeId, EditError> {
    let mut body = Vec::new();
    if !escaped_text.is_empty() {
        let txt_tok = ed.alloc_synth_token(TokenKind::TEXT, 0, escaped_text, &[], &[])?;
        let txt_node =
            ed.alloc_synth_node(SyntaxKind::XML_TEXT, 0, 0, &[ChildId::token(txt_tok)?])?;
        body.push(ChildId::node(txt_node)?);
    }
    build_element_with_body(
        ed,
        name,
        elem_flags,
        body,
        ElementBodyTrivia {
            open_lead: lead,
            open_trail: &[],
            close_lead: &[],
            close_trail: trail,
        },
    )
}

struct ElementBodyTrivia<'a> {
    open_lead: &'a [TriviaPiece],
    open_trail: &'a [TriviaPiece],
    close_lead: &'a [TriviaPiece],
    close_trail: &'a [TriviaPiece],
}

fn build_element_with_body(
    ed: &mut BatchEditor<'_>,
    name: &[u8],
    elem_flags: u16,
    body: Vec<ChildId>,
    trivia: ElementBodyTrivia<'_>,
) -> Result<NodeId, EditError> {
    let t_lt = ed.alloc_synth_token(TokenKind::PUNCT, 0, b"<", trivia.open_lead, &[])?;
    let t_name = ed.alloc_synth_token(TokenKind::IDENT, 0, name, &[], &[])?;
    let t_gt = ed.alloc_synth_token(TokenKind::PUNCT, 0, b">", &[], trivia.open_trail)?;
    let open = ed.alloc_synth_node(
        SyntaxKind::XML_OPEN_TAG,
        0,
        0,
        &[
            ChildId::token(t_lt)?,
            ChildId::token(t_name)?,
            ChildId::token(t_gt)?,
        ],
    )?;

    let c_lt = ed.alloc_synth_token(TokenKind::PUNCT, 0, b"</", trivia.close_lead, &[])?;
    let c_name = ed.alloc_synth_token(TokenKind::IDENT, 0, name, &[], &[])?;
    let c_gt = ed.alloc_synth_token(TokenKind::PUNCT, 0, b">", &[], trivia.close_trail)?;
    let close = ed.alloc_synth_node(
        SyntaxKind::XML_CLOSE_TAG,
        0,
        0,
        &[
            ChildId::token(c_lt)?,
            ChildId::token(c_name)?,
            ChildId::token(c_gt)?,
        ],
    )?;

    let mut children = Vec::with_capacity(body.len() + 2);
    children.push(ChildId::node(open)?);
    children.extend(body);
    children.push(ChildId::node(close)?);
    Ok(ed.alloc_synth_node(SyntaxKind::XML_ELEMENT, elem_flags, 0, &children)?)
}

/// Builds a synthetic `XML_ATTR` node (`name="escaped_value"`).
pub(crate) fn build_xml_attr(
    ed: &mut BatchEditor<'_>,
    name: &[u8],
    value: &str,
    quote: QuoteStyle,
    lead: &[TriviaPiece],
) -> Result<NodeId, EditError> {
    let mut quoted = Vec::with_capacity(value.len() + 2);
    escape_xml_attr(value, quote, &mut quoted)?;
    let qflag = match quote {
        QuoteStyle::Double => token_flags::DOUBLE_QUOTED,
        QuoteStyle::Single => token_flags::SINGLE_QUOTED,
    };
    let t_name = ed.alloc_synth_token(TokenKind::IDENT, 0, name, lead, &[])?;
    let t_eq = ed.alloc_synth_token(TokenKind::PUNCT, 0, b"=", &[], &[])?;
    let t_val = ed.alloc_synth_token(TokenKind::STRING, qflag, &quoted, &[], &[])?;
    Ok(ed.alloc_synth_node(
        SyntaxKind::XML_ATTR,
        0,
        0,
        &[
            ChildId::token(t_name)?,
            ChildId::token(t_eq)?,
            ChildId::token(t_val)?,
        ],
    )?)
}

/// Builds a synthetic `XML_PI` node (`<?target data?>` or `<?target?>`).
pub(crate) fn build_xml_pi(
    ed: &mut BatchEditor<'_>,
    target: &str,
    data: &str,
    lead: &[TriviaPiece],
    trail: &[TriviaPiece],
) -> Result<NodeId, EditError> {
    validate_xml_pi(target, data)?;
    let raw = if data.is_empty() {
        format!("<?{target}?>")
    } else {
        format!("<?{target} {data}?>")
    };
    let tok = ed.alloc_synth_token(TokenKind::PI, 0, raw.as_bytes(), lead, trail)?;
    Ok(ed.alloc_synth_node(SyntaxKind::XML_PI, 0, 0, &[ChildId::token(tok)?])?)
}

/// Expands `<elem .../>` to `<elem ...></elem>` if self-closing.
pub(crate) fn expand_if_self_closing(
    tree: &mut CstTree,
    elem: NodeId,
    multiline: bool,
) -> Result<(), EditError> {
    if !XmlElement::is_self_closing(tree, elem) {
        return Ok(());
    }
    let name = element_tag_name(tree, elem)
        .ok_or(EditError::InvalidTarget)?
        .to_vec();
    let mut ed = BatchEditor::new(tree);
    XmlElement::expand_self_closing(&mut ed, elem, &name, multiline)?;
    ed.commit()?;
    Ok(())
}

/// Ensures `parent`'s open tag `>` ends with a newline when `multiline` is `true`.
pub(crate) fn ensure_open_tag_newline(
    ed: &mut BatchEditor<'_>,
    parent: NodeId,
    multiline: bool,
    nl: &[u8],
) -> Result<(), EditError> {
    if !multiline {
        return Ok(());
    }
    if let Some(open_tag) = XmlElement::tag_node(ed.tree(), parent)
        && let Some(gt) = ed
            .tree()
            .children_of(open_tag)
            .last()
            .and_then(|c| c.as_token())
        && !ed
            .tree()
            .trailing_trivia(gt)
            .iter()
            .any(|p| p.kind() == TriviaKind::Newline)
    {
        let mut tr = ed.tree().trailing_trivia(gt).to_vec();
        tr.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
        ed.replace_trivia_in(open_tag, gt, None, Some(tr));
    }
    Ok(())
}

/// Ensures the child immediately before `insert_idx` ends with a newline when `multiline` is `true`.
pub(crate) fn ensure_prev_child_newline(
    ed: &mut BatchEditor<'_>,
    parent: NodeId,
    insert_idx: usize,
    multiline: bool,
    nl: &[u8],
) -> Result<(), EditError> {
    if !multiline || insert_idx <= 1 {
        return Ok(());
    }
    if let Some(prev_nid) = ed.tree().children_of(parent)[insert_idx - 1].as_node()
        && let Some((owner, lt)) = ed.tree().last_token_with_owner(prev_nid)
        && !ed
            .tree()
            .trailing_trivia(lt)
            .iter()
            .any(|p| p.kind() == TriviaKind::Newline)
    {
        let mut tr = ed.tree().trailing_trivia(lt).to_vec();
        tr.push(ed.make_synth_trivia(TriviaKind::Newline, nl)?);
        ed.replace_trivia_in(owner, lt, None, Some(tr));
    }
    Ok(())
}

/// Adds or updates a single attribute on `tag_nid`, inheriting quote style and separator spacing.
pub(crate) fn set_or_insert_attr_on_tag(
    ed: &mut BatchEditor<'_>,
    tag_nid: NodeId,
    name: &[u8],
    value: &str,
) -> Result<(), EditError> {
    set_or_insert_attrs_on_tag(ed, tag_nid, &[(name, value)])
}

/// Adds or updates multiple attributes on `tag_nid`, splicing all newly created `XML_ATTR` nodes
/// in one `splice_children` call so their order is deterministic.
pub(crate) fn set_or_insert_attrs_on_tag(
    ed: &mut BatchEditor<'_>,
    tag_nid: NodeId,
    attrs: &[(&[u8], &str)],
) -> Result<(), EditError> {
    let quote = XmlAttrList::detect_quote_style(ed.tree(), tag_nid);
    let mut cached_sep: Option<Vec<TriviaPiece>> = None;
    let mut to_insert = Vec::new();

    for &(name, value) in attrs {
        if let Some((_, existing_attr)) = XmlAttrList::find_attr(ed.tree(), tag_nid, name) {
            let val_tok = ed
                .tree()
                .last_token(existing_attr)
                .ok_or(EditError::InvalidTarget)?;
            let attr_quote = if ed
                .tree()
                .token(val_tok)
                .is_some_and(|t| t.has_flag(token_flags::SINGLE_QUOTED))
            {
                QuoteStyle::Single
            } else {
                QuoteStyle::Double
            };
            let mut quoted = Vec::with_capacity(value.len() + 2);
            escape_xml_attr(value, attr_quote, &mut quoted)?;
            ed.replace_token_bytes_in(existing_attr, val_tok, quoted);
            continue;
        }
        let sep = match &cached_sep {
            Some(s) => s.clone(),
            None => {
                let sep_raw = XmlAttrList::detect_separator(ed, tag_nid)?;
                let mut cloned = Vec::with_capacity(sep_raw.len());
                for p in sep_raw {
                    let bytes = ed.tree().trivia_bytes(p).to_vec();
                    cloned.push(ed.make_synth_trivia(p.kind(), &bytes)?);
                }
                cached_sep.insert(cloned).clone()
            }
        };
        let new_attr = build_xml_attr(ed, name, value, quote, &sep)?;
        to_insert.push(ChildId::node(new_attr)?);
    }

    if !to_insert.is_empty() {
        let close_slot = ed
            .tree()
            .children_of(tag_nid)
            .len()
            .checked_sub(1)
            .ok_or(EditError::InvalidTarget)?;
        ed.splice_children(tag_nid, close_slot..close_slot, to_insert);
    }
    Ok(())
}

/// Parses `raw` as a single XML element fragment inside a namespace-scoped wrapper element,
/// consistently rejecting XML declarations (`<?xml ...?>`), stray sibling PIs/text/CDATA, and
/// multi-element fragments regardless of whether `scope` is empty.
pub(crate) fn parse_raw_xml_element(
    raw: &str,
    scope: &EffectiveNsScope,
) -> Result<(CstTree, NodeId), EditError> {
    let wrapper_bytes = build_scoped_wrapper_bytes(raw, scope, false)?;
    let parsed = parse_xml_cst_with_depth(SourceBuf::from_utf8(wrapper_bytes)?, MAX_XML_DEPTH + 1)?;
    let wrap = root_element(&parsed).ok_or(EditError::SyntaxError)?;
    let mut elem = None;
    for &c in parsed.children_of(wrap) {
        let Some(nid) = c.as_node() else { continue };
        match parsed.node(nid).map(|n| n.syntax_kind()) {
            Some(
                SyntaxKind::XML_OPEN_TAG | SyntaxKind::XML_EMPTY_TAG | SyntaxKind::XML_CLOSE_TAG,
            ) => {}
            Some(SyntaxKind::XML_ELEMENT) => {
                if elem.is_some() {
                    return Err(EditError::SyntaxError);
                }
                elem = Some(nid);
            }
            Some(SyntaxKind::XML_TEXT | SyntaxKind::XML_CDATA | SyntaxKind::XML_PI) | None => {
                return Err(EditError::SyntaxError);
            }
            _ => return Err(EditError::SyntaxError),
        }
    }
    Ok((parsed, elem.ok_or(EditError::SyntaxError)?))
}

/// Clones a previously parsed raw element (`parsed`, `elem_in_parsed`) into `ed`, preserving any
/// leading/trailing comments from the fragment and shifting interior lines to match `target_indent`.
pub(crate) fn clone_parsed_xml_element(
    ed: &mut BatchEditor<'_>,
    parsed: &CstTree,
    elem_in_parsed: NodeId,
    target_indent: &[u8],
    lead: &[TriviaPiece],
    trail: &[TriviaPiece],
) -> Result<NodeId, EditError> {
    let wrap = root_element(parsed).ok_or(EditError::SyntaxError)?;
    let wrap_open_trail = XmlElement::tag_node(parsed, wrap)
        .and_then(|t| parsed.children_of(t).last().and_then(|c| c.as_token()))
        .map_or(&[][..], |gt| parsed.trailing_trivia(gt));
    let elem_lead = parsed
        .first_token(elem_in_parsed)
        .map_or(&[][..], |t| parsed.leading_trivia(t));
    let elem_trail = parsed
        .last_token(elem_in_parsed)
        .map_or(&[][..], |t| parsed.trailing_trivia(t));
    let wrap_close_lead = element_close_tag(parsed, wrap)
        .and_then(|ct| parsed.first_token(ct))
        .map_or(&[][..], |clt| parsed.leading_trivia(clt));

    let has_frag_lead_comment = wrap_open_trail
        .iter()
        .chain(elem_lead.iter())
        .any(|p| p.kind().is_comment());
    let eff_lead = if has_frag_lead_comment {
        let mut combined = Vec::new();
        let mut keep_end = lead.len();
        while keep_end > 0 && lead[keep_end - 1].kind().is_horizontal_ws() {
            keep_end -= 1;
        }
        combined.extend_from_slice(&lead[..keep_end]);
        combined.extend(clone_trivia(ed, parsed, wrap_open_trail)?);
        let mut elem_lead_end = elem_lead.len();
        while elem_lead_end > 0 && elem_lead[elem_lead_end - 1].kind().is_horizontal_ws() {
            elem_lead_end -= 1;
        }
        combined.extend(clone_trivia(ed, parsed, &elem_lead[..elem_lead_end])?);
        combined.extend_from_slice(&lead[keep_end..]);
        combined
    } else {
        lead.to_vec()
    };

    let has_frag_trail_comment = elem_trail
        .iter()
        .chain(wrap_close_lead.iter())
        .any(|p| p.kind().is_comment());
    let eff_trail = if has_frag_trail_comment {
        let nl_pos = trail
            .iter()
            .position(|p| p.kind() == TriviaKind::Newline)
            .unwrap_or(trail.len());
        let mut combined = trail[..nl_pos].to_vec();
        for &p in elem_trail.iter().chain(wrap_close_lead.iter()) {
            if p.kind().is_comment() {
                combined.push(ed.make_synth_trivia(TriviaKind::Space, b" ")?);
                combined.push(ed.make_synth_trivia(p.kind(), parsed.trivia_bytes(p))?);
            }
        }
        combined.extend_from_slice(&trail[nl_pos..]);
        combined
    } else {
        trail.to_vec()
    };

    let src_indent = leading_indent_bytes(parsed, elem_in_parsed);
    let cloned = clone_subtree(
        ed,
        Some(parsed),
        elem_in_parsed,
        None,
        &eff_lead,
        &eff_trail,
    )?;
    let delta = target_indent.len() as isize - src_indent.len() as isize;
    if delta != 0 {
        shift_xml_subtree_indent(ed, cloned, delta, true)?;
    }
    Ok(cloned)
}

/// Shifts leading horizontal spaces on interior lines of `subtree` by `delta` (clamped at 0),
/// skipping descendants inside effective `xml:space="preserve"` scopes while respecting nested
/// `xml:space="default"` overrides.
pub(crate) fn shift_xml_subtree_indent(
    ed: &mut BatchEditor<'_>,
    subtree: NodeId,
    delta: isize,
    skip_first_token_tail: bool,
) -> Result<(), EditError> {
    if delta == 0 {
        return Ok(());
    }
    let mut tokens: Vec<(NodeId, TokenId, bool)> = Vec::new();
    let mut stack = vec![(subtree, ChildId::node(subtree)?, false)];
    while let Some((owner, cur, preserve)) = stack.pop() {
        if let Some(nid) = cur.as_node() {
            let Some(n) = ed.tree().node(nid) else {
                continue;
            };
            if n.syntax_kind() == SyntaxKind::XML_ELEMENT {
                let elem_preserve = XmlElement::explicit_xml_space(ed.tree(), nid)
                    .unwrap_or(preserve || n.has_flag(node_flags::XML_SPACE_PRESERVE));
                for &c in ed.tree().children_of(nid).iter().rev() {
                    let is_open_or_empty = c.as_node().is_some_and(|cn| {
                        matches!(
                            ed.tree().node(cn).map(|x| x.syntax_kind()),
                            Some(SyntaxKind::XML_OPEN_TAG | SyntaxKind::XML_EMPTY_TAG)
                        )
                    });
                    let child_preserve = if is_open_or_empty {
                        preserve
                    } else {
                        elem_preserve
                    };
                    stack.push((nid, c, child_preserve));
                }
            } else {
                for &c in ed.tree().children_of(nid).iter().rev() {
                    stack.push((nid, c, preserve));
                }
            }
        } else if let Some(tid) = cur.as_token() {
            tokens.push((owner, tid, preserve));
        }
    }

    let mut prev_ended_nl = false;
    for (idx, &(owner, tid, preserve)) in tokens.iter().enumerate() {
        let is_first = idx == 0;
        let leading = ed.tree().leading_trivia(tid).to_vec();
        if !preserve {
            let mut new_lead = Vec::with_capacity(leading.len());
            let mut changed = false;
            let mut seg_start = 0usize;
            let mut at_line_start = prev_ended_nl || is_first;

            for i in 0..leading.len() {
                if leading[i].kind() == TriviaKind::Newline {
                    let seg = &leading[seg_start..i];
                    let has_content = seg.iter().any(|p| !p.kind().is_horizontal_ws());
                    if at_line_start && has_content {
                        changed |= push_shifted_segment(ed, seg, delta, &mut new_lead)?;
                    } else {
                        new_lead.extend_from_slice(seg);
                    }
                    new_lead.push(leading[i]);
                    seg_start = i + 1;
                    at_line_start = true;
                }
            }
            let tail = &leading[seg_start..];
            if at_line_start && !(is_first && skip_first_token_tail) {
                changed |= push_shifted_segment(ed, tail, delta, &mut new_lead)?;
            } else {
                new_lead.extend_from_slice(tail);
            }
            if changed {
                ed.replace_trivia_in(owner, tid, Some(new_lead), None);
            }
        }

        let trail = ed.tree().trailing_trivia(tid);
        prev_ended_nl = trail
            .iter()
            .rev()
            .find(|p| !p.kind().is_horizontal_ws())
            .is_some_and(|p| p.kind() == TriviaKind::Newline)
            || ed.tree().token_bytes(tid).ends_with(b"\n");
    }
    Ok(())
}

fn push_shifted_segment(
    ed: &mut BatchEditor<'_>,
    seg: &[TriviaPiece],
    delta: isize,
    out: &mut Vec<TriviaPiece>,
) -> Result<bool, EditError> {
    let mut ws_end = 0usize;
    let mut cur_spaces = 0usize;
    let mut has_tabs = false;
    while ws_end < seg.len() && seg[ws_end].kind().is_horizontal_ws() {
        let p = seg[ws_end];
        if p.kind() == TriviaKind::Tab {
            has_tabs = true;
        }
        cur_spaces += ed.tree().trivia_bytes(p).len();
        ws_end += 1;
    }
    let mut changed = false;
    if has_tabs {
        out.extend_from_slice(&seg[..ws_end]);
    } else {
        let shifted = (cur_spaces as isize + delta).max(0) as usize;
        if shifted != cur_spaces {
            changed = true;
            if shifted > 0 {
                out.push(ed.make_synth_trivia(TriviaKind::Space, &vec![b' '; shifted])?);
            }
        } else {
            out.extend_from_slice(&seg[..ws_end]);
        }
    }
    for &p in &seg[ws_end..] {
        if p.kind() == TriviaKind::BlockComment {
            let raw = ed.tree().trivia_bytes(p).to_vec();
            if let Some(shifted_body) = shift_interior_lines(&raw, delta, Some(0))? {
                out.push(ed.make_synth_trivia(TriviaKind::BlockComment, &shifted_body)?);
                changed = true;
                continue;
            }
        }
        out.push(p);
    }
    Ok(changed)
}
