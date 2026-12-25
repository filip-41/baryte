//! Synthetic XML 1.0 CST node builders, raw fragment importer, attribute mutators, and
//! indentation-shifting utilities.

#![forbid(unsafe_code)]

use alloc::{format, vec, vec::Vec};

use super::layout::{XmlAttrList, XmlElement};
use super::ns::EffectiveNsScope;
use super::parse::{parse_xml_cst, parse_xml_cst_with_depth};
use super::{
    MAX_XML_DEPTH, detect_child_indent, detect_indent_step, element_close_tag, element_tag_name,
    escape_xml_attr, escape_xml_text, is_valid_qname, is_xml_ws, root_element, subtree_height,
    validate_xml_pi,
};
use crate::model::cst::driver::ValueSpec as VS;
use crate::model::cst::editor::BatchEditor;
use crate::model::cst::helpers::{
    clone_subtree, clone_trivia, clone_trivia_self, detect_newline_with_ancestors,
    ensure_trailing_nl, has_comment, push_indent_trivia, shift_interior_lines,
    strip_trailing_hws_len,
};
use crate::model::cst::layout::{EditError as EE, QuoteStyle};
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{
    ChildId, CstTree, NodeId, TriviaKind as TrK, TriviaPiece, node_flags as NF, token_flags as TF,
};
use crate::model::cst::trivia::{is_multiline_interior, leading_indent_bytes};
use crate::model::cst::{CstLimitError, SyntaxKind as SK, TokenKind as TK};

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
        let (nl, step, preserve_space) = (
            detect_newline_with_ancestors(tree, parent),
            detect_indent_step(tree, parent),
            XmlElement::has_xml_space_preserve(tree, parent),
        );
        let multiline = !preserve_space
            && (is_multiline_interior(tree, parent)
                || (!tree.parent_of(parent).is_none() && is_multiline_interior(tree, tree.root())));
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

    pub(crate) fn for_elem_insert(tree: &CstTree, parent: NodeId, has_text: bool) -> Self {
        let mut ctx = Self::for_children_of(tree, parent);
        let ml = !ctx.preserve_space
            && !has_text
            && (ctx.multiline || XmlElement::is_self_closing(tree, parent));
        ctx.multiline = ml;
        ctx.indent = if ml {
            detect_child_indent(tree, parent)
        } else {
            Vec::new()
        };
        ctx
    }

    pub(crate) fn child_level(&self) -> Self {
        let mut indent = self.indent.clone();
        if self.multiline {
            indent.extend_from_slice(&self.step);
        }
        Self {
            indent,
            step: self.step.clone(),
            ..*self
        }
    }
}

/// Formats a primitive scalar [`ValueSpec`] into XML-escaped character data.
pub(crate) fn format_xml_scalar_bytes(value: &VS) -> Result<Vec<u8>, EE> {
    let mut out = Vec::new();
    match value {
        VS::Null => {}
        VS::Bool(b) => out.extend_from_slice(if *b { b"true" } else { b"false" }),
        VS::Int(n) => out.extend_from_slice(format!("{n}").as_bytes()),
        VS::Float(f) if f.is_finite() => out.extend_from_slice(format!("{f}").as_bytes()),
        VS::String(s) => escape_xml_text(s, &mut out)?,
        _ => return Err(EE::UnspellableValue),
    }
    Ok(out)
}

/// Formats a scalar into XML-escaped element text, encoding the leading whitespace byte as a
/// numeric character reference when `!preserve_space` so whitespace-only strings round-trip.
pub(crate) fn format_xml_scalar_for_text(value: &VS, preserve_space: bool) -> Result<Vec<u8>, EE> {
    let mut escaped = format_xml_scalar_bytes(value)?;
    if !preserve_space && !escaped.is_empty() && escaped.iter().all(|&b| is_xml_ws(b)) {
        let pfx: &[u8] = match escaped[0] {
            b' ' => b"&#32;",
            b'\t' => b"&#9;",
            b'\n' => b"&#10;",
            _ => b"&#13;",
        };
        let mut enc = Vec::with_capacity(escaped.len() + pfx.len() - 1);
        enc.extend_from_slice(pfx);
        enc.extend_from_slice(&escaped[1..]);
        escaped = enc;
    }
    Ok(escaped)
}

/// Builds outer `(leading, trailing)` trivia for a child element under `ctx`.
pub(crate) fn child_outer_trivia(
    ed: &mut BatchEditor<'_>,
    ctx: &XmlBuildCtx,
) -> Result<(Vec<TriviaPiece>, Vec<TriviaPiece>), EE> {
    let (mut lead, mut trail) = (Vec::new(), Vec::new());
    if ctx.multiline {
        push_indent_trivia(ed, &ctx.indent, &mut lead)?;
        trail.push(ed.nl(ctx.nl)?);
    }
    Ok((lead, trail))
}

fn build_scoped_wrapper_bytes(
    raw: &str,
    scope: &EffectiveNsScope,
    preserve: bool,
) -> Result<Vec<u8>, EE> {
    let mut w = Vec::with_capacity(raw.len() + 64);
    w.extend_from_slice(b"<_stury_wrap");
    if preserve {
        w.extend_from_slice(b" xml:space=\"preserve\"");
    }
    let push_ns = |w: &mut Vec<u8>, pfx: Option<&[u8]>, uri: &[u8]| -> Result<(), EE> {
        w.extend_from_slice(if pfx.is_some() {
            b" xmlns:"
        } else {
            b" xmlns="
        });
        if let Some(p) = pfx {
            w.extend_from_slice(p);
            w.push(b'=');
        }
        escape_xml_attr(
            core::str::from_utf8(uri).map_err(|_| EE::SyntaxError)?,
            QuoteStyle::Double,
            w,
        )
    };
    if let Some(duri) = &scope.default_ns {
        push_ns(&mut w, None, duri)?;
    }
    for (p, u) in &scope.prefixes {
        push_ns(&mut w, Some(p), u)?;
    }
    w.push(b'>');
    w.extend_from_slice(raw.as_bytes());
    w.extend_from_slice(b"</_stury_wrap>");
    Ok(w)
}

/// Parses a `ValueSpec::Raw` element body inside a namespace-scoped wrapper and enforces depth.
pub(crate) fn parse_raw_xml_body(
    raw: &str,
    scope: &EffectiveNsScope,
    parent_depth: usize,
    preserve_space: bool,
) -> Result<CstTree, EE> {
    let parsed = parse_xml_cst(SourceBuf::from_utf8(build_scoped_wrapper_bytes(
        raw,
        scope,
        preserve_space,
    )?)?)?;
    let wrapper = root_element(&parsed).ok_or(EE::SyntaxError)?;
    if parent_depth + subtree_height(&parsed, wrapper) > MAX_XML_DEPTH {
        return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
    }
    Ok(parsed)
}

/// Builds one or more child `XML_ELEMENT` nodes for a `(key, value)` member (expanding arrays).
pub(crate) fn build_xml_member_elements(
    ed: &mut BatchEditor<'_>,
    key: &str,
    value: &VS,
    ctx: &XmlBuildCtx,
    scope: &EffectiveNsScope,
    depth: usize,
    out: &mut Vec<ChildId>,
) -> Result<NodeId, EE> {
    let items: &[VS] = match value {
        VS::Array(items) if items.is_empty() => return Err(EE::EmptyMarkupArray),
        VS::Array(items) => items,
        other => core::slice::from_ref(other),
    };
    let mut first = NodeId::NONE;
    for item in items {
        let (lead, trail) = child_outer_trivia(ed, ctx)?;
        let n = build_xml_element(ed, key, item, ctx, scope, &lead, &trail, depth)?;
        if first.is_none() {
            first = n;
        }
        out.push(ChildId::node(n)?);
    }
    Ok(first)
}

/// Builds a synthetic `XML_ELEMENT` (`<tag>...</tag>` or `<tag/>`) representing `(tag_name, value)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_xml_element(
    ed: &mut BatchEditor<'_>,
    tag_name: &str,
    value: &VS,
    ctx: &XmlBuildCtx,
    scope: &EffectiveNsScope,
    lead: &[TriviaPiece],
    trail: &[TriviaPiece],
    depth: usize,
) -> Result<NodeId, EE> {
    if depth >= MAX_XML_DEPTH {
        return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
    }
    if !is_valid_qname(tag_name) {
        return Err(EE::BadName);
    }
    let (name, flags) = (
        tag_name.as_bytes(),
        if ctx.preserve_space {
            NF::XML_SPACE_PRESERVE
        } else {
            0
        },
    );
    match value {
        VS::Null => build_empty_elem(ed, name, flags, lead, trail),
        VS::Bool(_) | VS::Int(_) | VS::Float(_) | VS::String(_) => {
            let text = format_xml_scalar_for_text(value, ctx.preserve_space)?;
            let mut body = Vec::new();
            if !text.is_empty() {
                let tok = ed.synth_tok(TK::TEXT, 0, &text, &[], &[])?;
                body.push(ed.synth_node(SK::XML_TEXT, 0, 0, &[tok])?);
            }
            build_element_with_body(ed, name, flags, body, lead, &[], &[], trail)
        }
        VS::Array(_) => Err(EE::UnspellableValue),
        VS::Raw(raw) => {
            let parsed = parse_raw_xml_body(raw, scope, depth, ctx.preserve_space)?;
            let wrapper = root_element(&parsed).ok_or(EE::SyntaxError)?;
            let open_trail = XmlElement::tag_node(&parsed, wrapper)
                .and_then(|t| parsed.last_child_token(t))
                .map(|gt| clone_trivia(ed, &parsed, parsed.trailing_trivia(gt)))
                .transpose()?
                .unwrap_or_default();
            let close_lead = element_close_tag(&parsed, wrapper)
                .and_then(|ct| parsed.first_token(ct))
                .map(|clt| clone_trivia(ed, &parsed, parsed.leading_trivia(clt)))
                .transpose()?
                .unwrap_or_default();
            let mut body = Vec::new();
            for &c in parsed.children_of(wrapper) {
                let Some(cnid) = c.as_node().filter(|&n| {
                    !matches!(
                        parsed.kind_of(n),
                        Some(SK::XML_OPEN_TAG | SK::XML_EMPTY_TAG | SK::XML_CLOSE_TAG)
                    )
                }) else {
                    continue;
                };
                let fl = parsed
                    .first_token(cnid)
                    .map(|t| clone_trivia(ed, &parsed, parsed.leading_trivia(t)))
                    .transpose()?
                    .unwrap_or_default();
                let lt = parsed
                    .last_token(cnid)
                    .map(|t| clone_trivia(ed, &parsed, parsed.trailing_trivia(t)))
                    .transpose()?
                    .unwrap_or_default();
                body.push(ChildId::node(clone_subtree(
                    ed,
                    Some(&parsed),
                    cnid,
                    None,
                    &fl,
                    &lt,
                )?)?);
            }
            build_element_with_body(ed, name, flags, body, lead, &open_trail, &close_lead, trail)
        }
        VS::Object(members) if members.is_empty() => build_empty_elem(ed, name, flags, lead, trail),
        VS::Object(members) => {
            let child_ctx = ctx.child_level();
            let mut body = Vec::new();
            for (k, v) in members {
                if !is_valid_qname(k) {
                    return Err(EE::BadName);
                }
                build_xml_member_elements(ed, k, v, &child_ctx, scope, depth + 1, &mut body)?;
            }
            let open_trail = if ctx.multiline {
                vec![ed.nl(ctx.nl)?]
            } else {
                Vec::new()
            };
            let mut close_lead = Vec::new();
            if ctx.multiline && !ctx.indent.is_empty() {
                push_indent_trivia(ed, &ctx.indent, &mut close_lead)?;
            }
            build_element_with_body(ed, name, flags, body, lead, &open_trail, &close_lead, trail)
        }
    }
}

fn build_tag(
    ed: &mut BatchEditor<'_>,
    kind: SK,
    open: &[u8],
    name: &[u8],
    close: &[u8],
    lead: &[TriviaPiece],
    trail: &[TriviaPiece],
) -> Result<ChildId, EE> {
    let kids = [
        ed.synth_punct(open, lead, &[])?,
        ed.synth_tok(TK::IDENT, 0, name, &[], &[])?,
        ed.synth_punct(close, &[], trail)?,
    ];
    Ok(ed.synth_node(kind, 0, 0, &kids)?)
}

fn build_empty_elem(
    ed: &mut BatchEditor<'_>,
    name: &[u8],
    flags: u16,
    lead: &[TriviaPiece],
    trail: &[TriviaPiece],
) -> Result<NodeId, EE> {
    let tag = build_tag(ed, SK::XML_EMPTY_TAG, b"<", name, b"/>", lead, trail)?;
    Ok(ed.alloc_synth_node(SK::XML_ELEMENT, flags, 0, &[tag])?)
}

#[allow(clippy::too_many_arguments)]
fn build_element_with_body(
    ed: &mut BatchEditor<'_>,
    name: &[u8],
    flags: u16,
    body: Vec<ChildId>,
    open_lead: &[TriviaPiece],
    open_trail: &[TriviaPiece],
    close_lead: &[TriviaPiece],
    close_trail: &[TriviaPiece],
) -> Result<NodeId, EE> {
    let open = build_tag(
        ed,
        SK::XML_OPEN_TAG,
        b"<",
        name,
        b">",
        open_lead,
        open_trail,
    )?;
    let close = build_tag(
        ed,
        SK::XML_CLOSE_TAG,
        b"</",
        name,
        b">",
        close_lead,
        close_trail,
    )?;
    let mut children = Vec::with_capacity(body.len() + 2);
    children.push(open);
    children.extend(body);
    children.push(close);
    Ok(ed.alloc_synth_node(SK::XML_ELEMENT, flags, 0, &children)?)
}

/// Builds a synthetic `XML_ATTR` node (`name="escaped_value"`).
pub(crate) fn build_xml_attr(
    ed: &mut BatchEditor<'_>,
    name: &[u8],
    value: &str,
    quote: QuoteStyle,
    lead: &[TriviaPiece],
) -> Result<NodeId, EE> {
    let mut quoted = Vec::with_capacity(value.len() + 2);
    escape_xml_attr(value, quote, &mut quoted)?;
    let qflag = if quote == QuoteStyle::Double {
        TF::DOUBLE_QUOTED
    } else {
        TF::SINGLE_QUOTED
    };
    let kids = [
        ed.synth_tok(TK::IDENT, 0, name, lead, &[])?,
        ed.synth_punct(b"=", &[], &[])?,
        ed.synth_tok(TK::STRING, qflag, &quoted, &[], &[])?,
    ];
    Ok(ed.alloc_synth_node(SK::XML_ATTR, 0, 0, &kids)?)
}

/// Builds a synthetic `XML_PI` node (`<?target data?>` or `<?target?>`).
pub(crate) fn build_xml_pi(
    ed: &mut BatchEditor<'_>,
    target: &str,
    data: &str,
    lead: &[TriviaPiece],
    trail: &[TriviaPiece],
) -> Result<NodeId, EE> {
    validate_xml_pi(target, data)?;
    let raw = if data.is_empty() {
        format!("<?{target}?>")
    } else {
        format!("<?{target} {data}?>")
    };
    let tok = ed.synth_tok(TK::PI, 0, raw.as_bytes(), lead, trail)?;
    Ok(ed.alloc_synth_node(SK::XML_PI, 0, 0, &[tok])?)
}

/// Expands `<elem .../>` to `<elem ...></elem>` if self-closing.
pub(crate) fn expand_if_self_closing(
    tree: &mut CstTree,
    elem: NodeId,
    multiline: bool,
) -> Result<(), EE> {
    if !XmlElement::is_self_closing(tree, elem) {
        return Ok(());
    }
    let name = element_tag_name(tree, elem)
        .ok_or(EE::InvalidTarget)?
        .to_vec();
    BatchEditor::run(tree, |ed| {
        XmlElement::expand_self_closing(ed, elem, &name, multiline).map(|_| ())
    })
}

/// Ensures `parent`'s open tag `>` ends with a newline when `multiline` is `true`.
pub(crate) fn ensure_open_tag_newline(
    ed: &mut BatchEditor<'_>,
    parent: NodeId,
    multiline: bool,
    nl: &[u8],
) -> Result<(), EE> {
    if multiline
        && let Some(open_tag) = XmlElement::tag_node(ed.tree(), parent)
        && let Some(gt) = ed.tree().last_child_token(open_tag)
    {
        ensure_trailing_nl(ed, open_tag, gt, nl, false)?;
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
) -> Result<(), EE> {
    if multiline
        && insert_idx > 1
        && let Some(prev_nid) = ed.tree().child_node(parent, insert_idx - 1)
        && let Some((owner, lt)) = ed.tree().last_token_with_owner(prev_nid)
    {
        ensure_trailing_nl(ed, owner, lt, nl, false)?;
    }
    Ok(())
}

/// Adds or updates a single attribute on `tag_nid`, inheriting quote style and separator spacing.
pub(crate) fn set_or_insert_attr_on_tag(
    ed: &mut BatchEditor<'_>,
    tag_nid: NodeId,
    name: &[u8],
    value: &str,
) -> Result<(), EE> {
    set_or_insert_attrs_on_tag(ed, tag_nid, &[(name, value)])
}

/// Adds or updates multiple attributes on `tag_nid`, splicing new `XML_ATTR` nodes in one call.
pub(crate) fn set_or_insert_attrs_on_tag(
    ed: &mut BatchEditor<'_>,
    tag_nid: NodeId,
    attrs: &[(&[u8], &str)],
) -> Result<(), EE> {
    let quote = XmlAttrList::detect_quote_style(ed.tree(), tag_nid);
    let (mut cached_sep, mut to_insert) = (None::<Vec<TriviaPiece>>, Vec::new());
    for &(name, value) in attrs {
        if let Some((_, existing_attr)) = XmlAttrList::find_attr(ed.tree(), tag_nid, name) {
            let val_tok = ed
                .tree()
                .last_token(existing_attr)
                .ok_or(EE::InvalidTarget)?;
            let aq = if ed.tree().token_has_flag(val_tok, TF::SINGLE_QUOTED) {
                QuoteStyle::Single
            } else {
                QuoteStyle::Double
            };
            let mut quoted = Vec::with_capacity(value.len() + 2);
            escape_xml_attr(value, aq, &mut quoted)?;
            ed.replace_token_bytes_in(existing_attr, val_tok, quoted);
            continue;
        }
        let sep = match &cached_sep {
            Some(s) => s.clone(),
            None => {
                let raw = XmlAttrList::detect_separator(ed, tag_nid)?;
                cached_sep.insert(clone_trivia_self(ed, &raw)?).clone()
            }
        };
        to_insert.push(ChildId::node(build_xml_attr(
            ed, name, value, quote, &sep,
        )?)?);
    }
    if !to_insert.is_empty() {
        let close_slot = ed
            .tree()
            .children_of(tag_nid)
            .len()
            .checked_sub(1)
            .ok_or(EE::InvalidTarget)?;
        ed.splice_children(tag_nid, close_slot..close_slot, to_insert);
    }
    Ok(())
}

/// Parses `raw` as a single XML element fragment inside a namespace-scoped wrapper element.
pub(crate) fn parse_raw_xml_element(
    raw: &str,
    scope: &EffectiveNsScope,
    preserve_space: bool,
) -> Result<(CstTree, NodeId), EE> {
    let parsed = parse_xml_cst_with_depth(
        SourceBuf::from_utf8(build_scoped_wrapper_bytes(raw, scope, preserve_space)?)?,
        MAX_XML_DEPTH + 1,
    )?;
    let wrap = root_element(&parsed).ok_or(EE::SyntaxError)?;
    let mut elem = None;
    for &c in parsed.children_of(wrap) {
        let Some(nid) = c.as_node() else { continue };
        match parsed.kind_of(nid) {
            Some(SK::XML_OPEN_TAG | SK::XML_EMPTY_TAG | SK::XML_CLOSE_TAG) => {}
            Some(SK::XML_ELEMENT) if elem.is_none() => elem = Some(nid),
            _ => return Err(EE::SyntaxError),
        }
    }
    Ok((parsed, elem.ok_or(EE::SyntaxError)?))
}

/// Clones a parsed raw element into `ed`, preserving fragment comments and shifting interior lines.
pub(crate) fn clone_parsed_xml_element(
    ed: &mut BatchEditor<'_>,
    parsed: &CstTree,
    elem_in_parsed: NodeId,
    target_indent: &[u8],
    lead: &[TriviaPiece],
    trail: &[TriviaPiece],
) -> Result<NodeId, EE> {
    let wrap = root_element(parsed).ok_or(EE::SyntaxError)?;
    let wrap_open_trail = XmlElement::tag_node(parsed, wrap)
        .and_then(|t| parsed.last_child_token(t))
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

    let eff_lead = if has_comment(wrap_open_trail) || has_comment(elem_lead) {
        let (keep_end, elem_end) = (
            strip_trailing_hws_len(lead),
            strip_trailing_hws_len(elem_lead),
        );
        let mut combined = lead[..keep_end].to_vec();
        combined.extend(clone_trivia(ed, parsed, wrap_open_trail)?);
        combined.extend(clone_trivia(ed, parsed, &elem_lead[..elem_end])?);
        combined.extend_from_slice(&lead[keep_end..]);
        combined
    } else {
        lead.to_vec()
    };

    let eff_trail = if has_comment(elem_trail) || has_comment(wrap_close_lead) {
        let nl_pos = trail
            .iter()
            .position(|p| p.kind() == TrK::Newline)
            .unwrap_or(trail.len());
        let mut combined = trail[..nl_pos].to_vec();
        for &p in elem_trail
            .iter()
            .chain(wrap_close_lead.iter())
            .filter(|p| p.kind().is_comment())
        {
            combined.push(ed.sp()?);
            combined.push(ed.make_synth_trivia(p.kind(), parsed.trivia_bytes(p))?);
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
/// skipping descendants inside effective `xml:space="preserve"` scopes.
pub(crate) fn shift_xml_subtree_indent(
    ed: &mut BatchEditor<'_>,
    subtree: NodeId,
    delta: isize,
    skip_first_token_tail: bool,
) -> Result<(), EE> {
    if delta == 0 {
        return Ok(());
    }
    let (mut stack, mut tokens) = (vec![(subtree, ChildId::node(subtree)?, false)], Vec::new());
    while let Some((owner, cur, preserve)) = stack.pop() {
        if let Some(nid) = cur.as_node() {
            let t = ed.tree();
            let Some(n) = t.node(nid) else { continue };
            let is_elem = n.syntax_kind() == SK::XML_ELEMENT;
            let ep = if is_elem {
                XmlElement::explicit_xml_space(t, nid)
                    .unwrap_or(preserve || n.has_flag(NF::XML_SPACE_PRESERVE))
            } else {
                preserve
            };
            for &c in t.children_of(nid).iter().rev() {
                let is_open = is_elem
                    && c.as_node().is_some_and(|cn| {
                        matches!(t.kind_of(cn), Some(SK::XML_OPEN_TAG | SK::XML_EMPTY_TAG))
                    });
                stack.push((nid, c, if is_open { preserve } else { ep }));
            }
        } else if let Some(tid) = cur.as_token() {
            tokens.push((owner, tid, preserve));
        }
    }

    let mut prev_ended_nl = false;
    for (idx, &(owner, tid, preserve)) in tokens.iter().enumerate() {
        if !preserve {
            let leading = ed.tree().leading_trivia(tid).to_vec();
            let (mut new_lead, mut changed, mut seg_start, mut at_start) = (
                Vec::with_capacity(leading.len()),
                false,
                0usize,
                prev_ended_nl || idx == 0,
            );
            for (i, &p) in leading.iter().enumerate() {
                if p.kind() == TrK::Newline {
                    let seg = &leading[seg_start..i];
                    if at_start && seg.iter().any(|x| !x.kind().is_horizontal_ws()) {
                        changed |= push_shifted_segment(ed, seg, delta, &mut new_lead)?;
                    } else {
                        new_lead.extend_from_slice(seg);
                    }
                    new_lead.push(p);
                    (seg_start, at_start) = (i + 1, true);
                }
            }
            let tail = &leading[seg_start..];
            if at_start && !(idx == 0 && skip_first_token_tail) {
                changed |= push_shifted_segment(ed, tail, delta, &mut new_lead)?;
            } else {
                new_lead.extend_from_slice(tail);
            }
            if changed {
                ed.set_lead(owner, tid, new_lead);
            }
        }
        prev_ended_nl = ed
            .tree()
            .trailing_trivia(tid)
            .iter()
            .rev()
            .find(|p| !p.kind().is_horizontal_ws())
            .is_some_and(|p| p.kind() == TrK::Newline)
            || ed.tree().token_bytes(tid).ends_with(b"\n");
    }
    Ok(())
}

fn push_shifted_segment(
    ed: &mut BatchEditor<'_>,
    seg: &[TriviaPiece],
    delta: isize,
    out: &mut Vec<TriviaPiece>,
) -> Result<bool, EE> {
    let (mut ws_end, mut cur_spaces, mut has_tabs) = (0usize, 0usize, false);
    while ws_end < seg.len() && seg[ws_end].kind().is_horizontal_ws() {
        has_tabs |= seg[ws_end].kind() == TrK::Tab;
        cur_spaces += ed.tree().trivia_bytes(seg[ws_end]).len();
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
                out.push(ed.make_synth_trivia(TrK::Space, &vec![b' '; shifted])?);
            }
        } else {
            out.extend_from_slice(&seg[..ws_end]);
        }
    }
    for &p in &seg[ws_end..] {
        if p.kind() == TrK::BlockComment {
            let raw = ed.tree().trivia_bytes(p).to_vec();
            if let Some(shifted_body) = shift_interior_lines(&raw, delta, Some(0))? {
                out.push(ed.make_synth_trivia(TrK::BlockComment, &shifted_body)?);
                changed = true;
                continue;
            }
        }
        out.push(p);
    }
    Ok(changed)
}
