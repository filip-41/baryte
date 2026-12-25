//! Atomic RFC 6902 / [`DiffOp`](crate::ops::diff::DiffOp) patch application for semantic values
//! and lossless CST [`EditSession`](crate::ops::edit::EditSession)s (`no_std + alloc`,
//! `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::{string::String, vec, vec::Vec};

use crate::model::cst::driver::{FactEdit, FactSelector, InsertSpec, Position, ValueSpec};
use crate::model::cst::layout::{DelimitedFlow, EditError};
use crate::model::cst::tree::{ChildId, CstTree, NodeId};
use crate::model::cst::{SyntaxKind, TokenKind, TriviaKind};
use crate::ops::diff::{
    DEFAULT_MAX_DEPTH, DiffOp, DiffValue, PatchError, decode_pointer, join_pointer,
    parse_rfc6901_index, tape_read_at,
};
use crate::ops::edit::{CommitResult, EditOptions, EditSession, EditStep, EditTarget, FormatId};

/// Default cumulative added/copied node budget enforced during patch application.
pub const DEFAULT_MAX_PATCH_NODES: usize = 262_144;

/// Resource limits controlling RFC 6902 / CST patch application.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PatchOptions {
    /// Maximum cumulative nodes added or copied across a single patch application.
    pub max_nodes: usize,
    /// Maximum resulting container nesting depth.
    pub max_depth: usize,
}

impl Default for PatchOptions {
    #[inline]
    fn default() -> Self {
        Self {
            max_nodes: DEFAULT_MAX_PATCH_NODES,
            max_depth: DEFAULT_MAX_DEPTH,
        }
    }
}

/// Applies `ops` atomically (all-or-nothing) to `base`, returning the patched [`DiffValue`].
pub fn apply_patch_value(base: &DiffValue, ops: &[DiffOp]) -> Result<DiffValue, PatchError> {
    apply_patch_value_with_options(base, ops, &PatchOptions::default())
}

/// Applies `ops` atomically to `base` with explicit [`PatchOptions`] resource bounds.
pub fn apply_patch_value_with_options(
    base: &DiffValue,
    ops: &[DiffOp],
    opts: &PatchOptions,
) -> Result<DiffValue, PatchError> {
    let (mut doc, mut budget) = (base.clone(), opts.max_nodes);
    for op in ops {
        apply_op_value(&mut doc, op, opts, &mut budget)?;
    }
    Ok(doc)
}

/// Applies `ops` atomically to a [`ScalarValue`](crate::model::columnar::ScalarValue).
#[cfg(feature = "__columnar")]
pub fn apply_patch_scalar(
    base: &crate::model::columnar::ScalarValue,
    ops: &[DiffOp],
) -> Result<crate::model::columnar::ScalarValue, PatchError> {
    if ops.is_empty() {
        return Ok(base.clone());
    }
    Ok(apply_patch_value(&DiffValue::from_scalar(base), ops)?.to_scalar())
}

/// Applies `ops` atomically onto a live lossless CST [`EditSession`], rolling back on any error.
pub fn apply_patch_to_session(session: &mut EditSession, ops: &[DiffOp]) -> Result<(), PatchError> {
    apply_patch_to_session_with_options(session, ops, &PatchOptions::default())
}

/// Applies `ops` atomically onto `session` with explicit [`PatchOptions`] resource bounds.
pub fn apply_patch_to_session_with_options(
    session: &mut EditSession,
    ops: &[DiffOp],
    opts: &PatchOptions,
) -> Result<(), PatchError> {
    if ops.is_empty() {
        return Ok(());
    }
    let (snapshot, mut budget) = (session.clone(), opts.max_nodes);
    for op in ops {
        if let Err(err) = apply_op_session(session, op, opts, &mut budget) {
            *session = snapshot;
            return Err(err);
        }
    }
    Ok(())
}

/// Parses `src` in `format`, applies `ops` losslessly via [`EditSession`], and commits the result.
pub fn apply_patch_cst(
    src: &[u8],
    format: FormatId,
    ops: &[DiffOp],
    opts: EditOptions,
) -> Result<CommitResult, PatchError> {
    let mut session = EditSession::parse(src, format)?;
    session.set_comment_policy(opts.comment_policy);
    session.set_edit_anchors(opts.edit_anchors);
    apply_patch_to_session(&mut session, ops)?;
    Ok(session.commit(opts)?)
}

#[inline]
fn not_found(path: &str) -> PatchError {
    PatchError::NotFound { path: path.into() }
}
#[inline]
fn oob(path: &str) -> PatchError {
    PatchError::IndexOutOfBounds { path: path.into() }
}
#[inline]
fn invalid_target(path: &str, reason: &'static str) -> PatchError {
    PatchError::InvalidTarget {
        path: path.into(),
        reason,
    }
}
#[inline]
fn parse_arr_idx(seg: &str, path: &str) -> Result<usize, PatchError> {
    parse_rfc6901_index(seg).ok_or_else(|| oob(path))
}

fn charge_subtree(
    val: &DiffValue,
    base_depth: usize,
    max_depth: usize,
    budget: &mut usize,
) -> Result<(), PatchError> {
    let mut stack = vec![(val, base_depth)];
    while let Some((cur, depth)) = stack.pop() {
        if depth > max_depth {
            return Err(PatchError::DepthExceeded);
        }
        *budget = budget.checked_sub(1).ok_or(PatchError::BudgetExceeded)?;
        match cur {
            DiffValue::Array(xs) => stack.extend(xs.iter().map(|it| (it, depth + 1))),
            DiffValue::Object(es) => stack.extend(es.iter().map(|(_, v)| (v, depth + 1))),
            _ => {}
        }
    }
    Ok(())
}

fn check_move_target(from: &[String], to: &[String], path: &str) -> Result<(), PatchError> {
    if to.len() > from.len() && to.starts_with(from) {
        return Err(invalid_target(
            path,
            "cannot move a value into its own descendant",
        ));
    }
    Ok(())
}

fn decode_and_charge(
    path: &str,
    value: &DiffValue,
    opts: &PatchOptions,
    budget: &mut usize,
) -> Result<Vec<String>, PatchError> {
    let segs = decode_pointer(path)?;
    charge_subtree(value, segs.len(), opts.max_depth, budget)?;
    Ok(segs)
}

// Semantic DiffValue RFC 6902 application

fn apply_op_value(
    doc: &mut DiffValue,
    op: &DiffOp,
    opts: &PatchOptions,
    budget: &mut usize,
) -> Result<(), PatchError> {
    match op {
        DiffOp::Add { path, value } | DiffOp::Replace { path, value, .. } => {
            let segs = decode_and_charge(path, value, opts, budget)?;
            mutate_value(
                doc,
                &segs,
                path,
                Some((value.clone(), matches!(op, DiffOp::Replace { .. }))),
            )?;
            Ok(())
        }
        DiffOp::Remove { path } => {
            mutate_value(doc, &decode_pointer(path)?, path, None).map(|_| ())
        }
        DiffOp::Move { from, path } => {
            let (from_segs, to_segs) = (decode_pointer(from)?, decode_pointer(path)?);
            check_move_target(&from_segs, &to_segs, path)?;
            if from_segs == to_segs {
                return doc.get_path(&from_segs, from).map(|_| ());
            }
            let moved = mutate_value(doc, &from_segs, from, None)?;
            charge_subtree(&moved, to_segs.len(), opts.max_depth, &mut { usize::MAX })?;
            mutate_value(doc, &to_segs, path, Some((moved, false))).map(|_| ())
        }
        DiffOp::Copy { from, path } => {
            let (from_segs, to_segs) = (decode_pointer(from)?, decode_pointer(path)?);
            let src = doc.get_path(&from_segs, from)?;
            charge_subtree(src, to_segs.len(), opts.max_depth, budget)?;
            let cloned = src.clone();
            mutate_value(doc, &to_segs, path, Some((cloned, false))).map(|_| ())
        }
        DiffOp::Test { path, value } => doc
            .get_path(&decode_pointer(path)?, path)?
            .semantically_eq(value)
            .then_some(())
            .ok_or_else(|| PatchError::TestFailed { path: path.clone() }),
    }
}

fn mutate_value(
    doc: &mut DiffValue,
    segs: &[String],
    full_path: &str,
    op: Option<(DiffValue, bool)>,
) -> Result<DiffValue, PatchError> {
    let Some((last, parent_segs)) = segs.split_last() else {
        return match op {
            Some((v, _)) => {
                *doc = v;
                Ok(DiffValue::Null)
            }
            None => Err(invalid_target(full_path, "cannot remove document root")),
        };
    };
    let mut parent = doc;
    for seg in parent_segs {
        parent = match parent {
            DiffValue::Object(es) => es
                .iter_mut()
                .rev()
                .find(|(k, _)| k == seg)
                .map(|(_, v)| v)
                .ok_or_else(|| not_found(full_path))?,
            DiffValue::Array(xs) => xs
                .get_mut(parse_arr_idx(seg, full_path)?)
                .ok_or_else(|| oob(full_path))?,
            _ => return Err(not_found(full_path)),
        };
    }
    match (parent, op) {
        (DiffValue::Object(es), op) => match (es.iter().rposition(|(k, _)| k == last), op) {
            (Some(pos), Some((v, _))) => {
                es[pos].1 = v;
                let mut i = 0;
                es.retain(|(k, _)| {
                    i += 1;
                    i - 1 == pos || k != last
                });
                Ok(DiffValue::Null)
            }
            (None, Some((v, false))) => {
                es.push((last.clone(), v));
                Ok(DiffValue::Null)
            }
            (Some(pos), None) => {
                let removed = es.remove(pos).1;
                es.retain(|(k, _)| k != last);
                Ok(removed)
            }
            _ => Err(not_found(full_path)),
        },
        (DiffValue::Array(xs), Some((v, false))) => {
            let idx = if last == "-" {
                xs.len()
            } else {
                parse_arr_idx(last, full_path)?
            };
            if idx > xs.len() {
                return Err(oob(full_path));
            }
            xs.insert(idx, v);
            Ok(DiffValue::Null)
        }
        (DiffValue::Array(xs), Some((v, true))) => {
            *xs.get_mut(parse_arr_idx(last, full_path)?)
                .ok_or_else(|| oob(full_path))? = v;
            Ok(DiffValue::Null)
        }
        (DiffValue::Array(xs), None) => {
            let idx = parse_arr_idx(last, full_path)?;
            (idx < xs.len())
                .then(|| xs.remove(idx))
                .ok_or_else(|| oob(full_path))
        }
        (_, Some((_, false))) => Err(invalid_target(
            full_path,
            "parent is not an object or array",
        )),
        _ => Err(not_found(full_path)),
    }
}

// Lossless CST EditSession lowering (O(D) path resolution & XML fidelity)

fn resolve_node(
    session: &mut EditSession,
    steps: &[EditStep<'_>],
    full_path: &str,
) -> Result<NodeId, PatchError> {
    session
        .resolve(EditTarget::Path(steps))
        .map_err(|e| match e {
            EditError::NotFound => not_found(full_path),
            other => PatchError::CstEdit(other),
        })?
        .as_node()
        .ok_or_else(|| invalid_target(full_path, "resolved CST target is not a branch node"))
}

pub(crate) fn resolve_cst_steps<'a>(
    session: &mut EditSession,
    segs: &'a [String],
    full_path: &str,
) -> Result<(Vec<EditStep<'a>>, NodeId), PatchError> {
    let is_xml = session.format() == FormatId::Xml;
    let is_ambig =
        |s: &str| parse_rfc6901_index(s).is_some() || s == "-" || (is_xml && s.starts_with('@'));
    if !segs.iter().any(|s| is_ambig(s)) {
        let steps: Vec<_> = segs.iter().map(|s| EditStep::Key(s.as_str())).collect();
        let nid = resolve_node(session, &steps, full_path)?;
        return Ok((steps, nid));
    }
    let (mut steps, mut cur_nid) = (
        Vec::with_capacity(segs.len()),
        Some(resolve_node(session, &[], full_path)?),
    );
    for seg in segs {
        if !is_ambig(seg) {
            steps.push(EditStep::Key(seg.as_str()));
            cur_nid = None;
            continue;
        }
        let nid = cur_nid.map_or_else(|| resolve_node(session, &steps, full_path), Ok)?;
        match session.tree().kind_of(nid) {
            Some(SyntaxKind::ARRAY | SyntaxKind::SEQUENCE) => {
                let idx = parse_arr_idx(seg, full_path)?;
                steps.push(EditStep::Index(idx));
                let t = session.tree();
                let fast = DelimitedFlow::nth_item_index(t, nid, idx)
                    .and_then(|ci| t.child_node(nid, ci))
                    .and_then(|it| t.children_of(it).iter().find_map(|c| c.as_node()))
                    .filter(|&v| t.kind_of(v) != Some(SyntaxKind::YAML_ALIAS));
                cur_nid = Some(match fast {
                    Some(v) => v,
                    None => resolve_node(session, &steps, full_path).map_err(|e| match e {
                        PatchError::NotFound { .. } => oob(full_path),
                        other => other,
                    })?,
                });
                continue;
            }
            k if is_toml_aot_array(k, &steps) => {
                let idx = parse_arr_idx(seg, full_path)?;
                steps.push(EditStep::Index(idx));
                cur_nid = Some(
                    resolve_node(session, &steps, full_path).map_err(|e| match e {
                        PatchError::NotFound { .. } => oob(full_path),
                        other => other,
                    })?,
                );
                continue;
            }
            Some(SyntaxKind::XML_ELEMENT) if seg.starts_with('@') => {
                steps.push(EditStep::Attr(&seg[1..]));
            }
            Some(SyntaxKind::XML_ELEMENT) if parse_rfc6901_index(seg).is_some() => {
                steps.push(EditStep::Index(parse_rfc6901_index(seg).unwrap()));
                if session.resolve(EditTarget::Path(&steps)).is_err() {
                    *steps.last_mut().unwrap() = EditStep::Key(seg.as_str());
                }
            }
            _ => steps.push(EditStep::Key(seg.as_str())),
        }
        cur_nid = Some(resolve_node(session, &steps, full_path)?);
    }
    let final_nid = cur_nid.map_or_else(|| resolve_node(session, &steps, full_path), Ok)?;
    Ok((steps, final_nid))
}

fn apply_op_session(
    session: &mut EditSession,
    op: &DiffOp,
    opts: &PatchOptions,
    budget: &mut usize,
) -> Result<(), PatchError> {
    match op {
        DiffOp::Add { path, value } => {
            let segs = decode_and_charge(path, value, opts, budget)?;
            add_to_session(session, &segs, path, value)
        }
        DiffOp::Remove { path } => remove_from_session(session, &decode_pointer(path)?, path),
        DiffOp::Replace { path, value, .. } => {
            let segs = decode_and_charge(path, value, opts, budget)?;
            if !try_xml_leaf(session, &segs, path, Some((value, true)))? {
                let (steps, nid) = resolve_cst_steps(session, &segs, path)?;
                if !try_toml_section_replace(
                    session, &segs, &steps, nid, path, value, opts, budget,
                )? {
                    set_xml_or_value(session, &steps, nid, path, value)?;
                }
            }
            Ok(())
        }
        DiffOp::Move { from, path } => move_in_session(session, from, path, opts),
        DiffOp::Copy { from, path } => {
            let (from_segs, to_segs) = (decode_pointer(from)?, decode_pointer(path)?);
            let val = read_session_value_at(session, &from_segs, from, opts.max_depth)?;
            charge_subtree(&val, to_segs.len(), opts.max_depth, budget)?;
            add_to_session(session, &to_segs, path, &val)
        }
        DiffOp::Test { path, value } => {
            read_session_value_at(session, &decode_pointer(path)?, path, opts.max_depth)?
                .semantically_eq(value)
                .then_some(())
                .ok_or_else(|| PatchError::TestFailed { path: path.clone() })
        }
    }
}

fn read_session_value_at(
    session: &EditSession,
    segs: &[String],
    full_path: &str,
    max_depth: usize,
) -> Result<DiffValue, PatchError> {
    let (tape, _, _) = session.project_tape()?;
    tape_read_at(&tape, segs, full_path, max_depth)
}

// XML CST helpers

fn xml_items_slice(val: &DiffValue) -> Result<&[DiffValue], PatchError> {
    match val {
        DiffValue::Array(xs) if xs.is_empty() => {
            Err(PatchError::CstEdit(EditError::EmptyMarkupArray))
        }
        DiffValue::Array(xs) => Ok(xs),
        other => Ok(core::slice::from_ref(other)),
    }
}

fn xml_scalar_str(value: &DiffValue) -> Result<String, PatchError> {
    match value {
        DiffValue::Null => Ok(String::new()),
        DiffValue::Float(f) if !f.is_finite() => Err(PatchError::UnspellableValue(
            "XML attribute or text value must be a finite scalar",
        )),
        v if v.is_scalar() && !matches!(v, DiffValue::Bytes(_)) => Ok(v.to_key_string()),
        _ => Err(PatchError::UnspellableValue(
            "XML attribute or text value must be a scalar",
        )),
    }
}

fn has_xml_special_keys(val: &DiffValue) -> bool {
    match val {
        DiffValue::Object(es) => es
            .iter()
            .any(|(k, v)| k.starts_with('@') || k == "#text" || has_xml_special_keys(v)),
        DiffValue::Array(xs) => xs.iter().any(has_xml_special_keys),
        _ => false,
    }
}

fn write_xml_escaped(s: &str, is_attr: bool, out: &mut String) {
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' if is_attr => out.push_str("&quot;"),
            '\r' => out.push_str("&#13;"),
            '\n' if is_attr => out.push_str("&#10;"),
            '\t' if is_attr => out.push_str("&#9;"),
            _ => out.push(ch),
        }
    }
}

fn check_xml_qname(name: &str) -> Result<(), PatchError> {
    #[cfg(feature = "fmt-xml")]
    if !crate::formats::xml::cst::is_valid_qname(name) {
        return Err(PatchError::CstEdit(EditError::BadName));
    }
    #[cfg(not(feature = "fmt-xml"))]
    if name.is_empty() {
        return Err(PatchError::CstEdit(EditError::BadName));
    }
    Ok(())
}

fn render_xml_element_raw(
    tag: &str,
    val: &DiffValue,
    depth: usize,
    out: &mut String,
) -> Result<(), PatchError> {
    if depth >= DEFAULT_MAX_DEPTH {
        return Err(PatchError::DepthExceeded);
    }
    check_xml_qname(tag)?;
    out.push('<');
    out.push_str(tag);
    match val {
        DiffValue::Null => {
            out.push_str("/>");
            return Ok(());
        }
        DiffValue::Array(_) => {
            return Err(PatchError::UnspellableValue(
                "nested XML array element cannot be rendered without a tag",
            ));
        }
        DiffValue::Object(entries) => {
            let (mut text, mut children) = (None, Vec::new());
            for (k, v) in entries {
                if let Some(a) = k.strip_prefix('@') {
                    check_xml_qname(a)?;
                    out.push(' ');
                    out.push_str(a);
                    out.push_str("=\"");
                    write_xml_escaped(&xml_scalar_str(v)?, true, out);
                    out.push('"');
                } else if k == "#text" {
                    text = Some(xml_scalar_str(v)?);
                } else {
                    children.push((k.as_str(), v));
                }
            }
            if text.as_ref().is_none_or(String::is_empty) && children.is_empty() {
                out.push_str("/>");
                return Ok(());
            }
            out.push('>');
            if let Some(ref t) = text {
                write_xml_escaped(t, false, out);
            }
            for (ck, cv) in children {
                for it in xml_items_slice(cv)? {
                    render_xml_element_raw(ck, it, depth + 1, out)?;
                }
            }
        }
        _ => {
            out.push('>');
            write_xml_escaped(&xml_scalar_str(val)?, false, out);
        }
    }
    out.push_str("</");
    out.push_str(tag);
    out.push('>');
    Ok(())
}

fn xml_tag_name(tree: &CstTree, elem: NodeId) -> Option<String> {
    tree.children_of(tree.child_node(elem, 0)?)
        .iter()
        .find_map(|c| {
            let tid = c.as_token()?;
            (tree.token(tid)?.token_kind() == TokenKind::IDENT)
                .then(|| core::str::from_utf8(tree.token_bytes(tid)).ok())
                .flatten()
                .map(String::from)
        })
}

fn xml_has_attrs(tree: &CstTree, elem: NodeId) -> bool {
    tree.child_node(elem, 0).is_some_and(|tag| {
        tree.children_of(tag)
            .iter()
            .filter_map(|c| c.as_node())
            .any(|n| tree.kind_of(n) == Some(SyntaxKind::XML_ATTR))
    })
}

fn trimmed_node_str<'a>(
    t: &CstTree,
    nid: NodeId,
    lead: bool,
    trail: bool,
    tmp: &'a mut Vec<u8>,
) -> &'a str {
    tmp.clear();
    t.render_subtree_into(nid, tmp);
    let tlen = |ps: &[crate::model::cst::TriviaPiece]| -> usize {
        ps.iter().map(|p| p.as_span_ref().len() as usize).sum()
    };
    let l = lead
        .then(|| t.first_token(nid).map(|tk| tlen(t.leading_trivia(tk))))
        .flatten()
        .unwrap_or(0)
        .min(tmp.len());
    let r = trail
        .then(|| t.last_token(nid).map(|tk| tlen(t.trailing_trivia(tk))))
        .flatten()
        .unwrap_or(0)
        .min(tmp.len() - l);
    core::str::from_utf8(&tmp[l..tmp.len() - r]).unwrap_or_default()
}

fn update_xml_text(
    session: &mut EditSession,
    parent_steps: &[EditStep<'_>],
    parent_nid: NodeId,
    full_path: &str,
    new_text: Option<&str>,
    must_exist: bool,
) -> Result<(), PatchError> {
    let mut esc = String::new();
    if let Some(t) = new_text {
        write_xml_escaped(t, false, &mut esc);
    }
    let raw = {
        let (t, mut tmp) = (session.tree(), Vec::new());
        let ch = t.children_of(parent_nid);
        let open = ch
            .first()
            .and_then(|c| c.as_node())
            .ok_or_else(|| not_found(full_path))?;
        let is_empty = t.kind_of(open) == Some(SyntaxKind::XML_EMPTY_TAG);
        let body = if is_empty {
            &[]
        } else {
            &ch[1..ch.len().saturating_sub(1)]
        };
        if !xml_has_attrs(t, parent_nid)
            && !body
                .iter()
                .filter_map(|c| c.as_node())
                .any(|n| t.kind_of(n) == Some(SyntaxKind::XML_ELEMENT))
        {
            return Err(if new_text.is_some() && !must_exist {
                invalid_target(full_path, "parent is not an object or array")
            } else {
                not_found(full_path)
            });
        }
        if is_empty {
            if must_exist || new_text.is_none() {
                return Err(not_found(full_path));
            }
            let tag = xml_tag_name(t, parent_nid).ok_or_else(|| not_found(full_path))?;
            let head = trimmed_node_str(t, open, true, true, &mut tmp).trim_end_matches("/>");
            alloc::format!("{head}>{esc}</{tag}>")
        } else {
            let close = ch
                .last()
                .and_then(|c| c.as_node())
                .ok_or_else(|| not_found(full_path))?;
            let mut raw = String::from(trimmed_node_str(t, open, true, false, &mut tmp));
            let (after_open, mut found_text, mut placed) = (raw.len(), false, false);
            for nid in body.iter().filter_map(|c| c.as_node()) {
                let (s, k) = (
                    trimmed_node_str(t, nid, false, false, &mut tmp),
                    t.kind_of(nid),
                );
                if !matches!(k, Some(SyntaxKind::XML_TEXT | SyntaxKind::XML_CDATA))
                    || (k == Some(SyntaxKind::XML_TEXT)
                        && s.bytes().all(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n')))
                {
                    raw.push_str(s);
                    continue;
                }
                found_text = true;
                for p in t
                    .children_of(nid)
                    .iter()
                    .filter_map(|c| c.as_token())
                    .flat_map(|tid| t.leading_trivia(tid).iter().chain(t.trailing_trivia(tid)))
                {
                    if matches!(p.kind(), TriviaKind::LineComment | TriviaKind::BlockComment)
                        && let Ok(cs) = core::str::from_utf8(t.span_bytes(p.as_span_ref()))
                    {
                        raw.push_str(cs);
                    }
                }
                if !placed && new_text.is_some() {
                    raw.push_str(&esc);
                    placed = true;
                }
            }
            if (must_exist || new_text.is_none()) && !found_text {
                return Err(not_found(full_path));
            }
            if !placed && !esc.is_empty() {
                raw.insert_str(after_open, &esc);
            }
            raw.push_str(trimmed_node_str(t, close, false, true, &mut tmp));
            raw
        }
    };
    session.replace_raw(EditTarget::Path(parent_steps), &raw)?;
    Ok(())
}

fn try_xml_leaf(
    session: &mut EditSession,
    segs: &[String],
    full_path: &str,
    op_val: Option<(&DiffValue, bool)>,
) -> Result<bool, PatchError> {
    let Some((last, parent_segs)) = (session.format() == FormatId::Xml)
        .then(|| segs.split_last())
        .flatten()
        .filter(|(l, _)| l.starts_with('@') || *l == "#text")
    else {
        return Ok(false);
    };
    let (parent_steps, parent_nid) = resolve_cst_steps(session, parent_segs, full_path)?;
    if session.tree().kind_of(parent_nid) != Some(SyntaxKind::XML_ELEMENT) {
        return Ok(false);
    }
    let text = op_val.map(|(v, _)| xml_scalar_str(v)).transpose()?;
    let must_exist = op_val.is_none_or(|(_, m)| m);
    if let Some(attr) = last.strip_prefix('@') {
        if let Some(value) = text {
            if must_exist {
                resolve_cst_steps(session, segs, full_path)?;
            }
            session.set_fact(
                EditTarget::Path(&parent_steps),
                FactEdit::XmlAttr {
                    name: attr.into(),
                    value,
                },
            )?;
        } else {
            session.delete_fact(
                EditTarget::Path(&parent_steps),
                FactSelector::XmlAttr(attr.into()),
            )?;
        }
    } else {
        update_xml_text(
            session,
            &parent_steps,
            parent_nid,
            full_path,
            text.as_deref(),
            must_exist,
        )?;
    }
    Ok(true)
}

fn delete_trailing_xml_siblings(
    session: &mut EditSession,
    steps: &[EditStep<'_>],
    target_nid: NodeId,
) -> Result<(), PatchError> {
    let trailing: Vec<NodeId> = {
        let (t, parent) = (session.tree(), session.tree().parent_of(target_nid));
        if !matches!(steps.last(), Some(EditStep::Key(_)))
            || t.kind_of(target_nid) != Some(SyntaxKind::XML_ELEMENT)
            || parent.is_none()
            || t.kind_of(parent) != Some(SyntaxKind::XML_ELEMENT)
        {
            return Ok(());
        }
        let Some(tag) = xml_tag_name(t, target_nid) else {
            return Ok(());
        };
        t.children_of(parent)
            .iter()
            .filter_map(|c| c.as_node())
            .filter(|&n| {
                n != target_nid
                    && t.kind_of(n) == Some(SyntaxKind::XML_ELEMENT)
                    && xml_tag_name(t, n).as_deref() == Some(tag.as_str())
            })
            .collect()
    };
    for sib in trailing.into_iter().rev() {
        session.delete(EditTarget::Node(
            ChildId::node(sib).map_err(EditError::Limit)?,
        ))?;
    }
    Ok(())
}

fn replace_xml_raw(
    session: &mut EditSession,
    target_nid: NodeId,
    full_path: &str,
    value: &DiffValue,
) -> Result<(), PatchError> {
    let tag = xml_tag_name(session.tree(), target_nid).ok_or_else(|| not_found(full_path))?;
    let mut raw = String::new();
    render_xml_element_raw(&tag, value, 0, &mut raw)?;
    session.replace_raw(
        EditTarget::Node(ChildId::node(target_nid).map_err(EditError::Limit)?),
        &raw,
    )?;
    Ok(())
}

fn set_xml_or_value(
    session: &mut EditSession,
    steps: &[EditStep<'_>],
    target_nid: NodeId,
    full_path: &str,
    value: &DiffValue,
) -> Result<(), PatchError> {
    let is_xml = session.tree().kind_of(target_nid) == Some(SyntaxKind::XML_ELEMENT);
    if is_xml && !matches!(value, DiffValue::Array(_)) {
        delete_trailing_xml_siblings(session, steps, target_nid)?;
    }
    if is_xml && (has_xml_special_keys(value) || xml_has_attrs(session.tree(), target_nid)) {
        let DiffValue::Array(_) = value else {
            return replace_xml_raw(session, target_nid, full_path, value);
        };
        let items = xml_items_slice(value)?;
        session.set(
            EditTarget::Path(steps),
            ValueSpec::Array(vec![ValueSpec::Null; items.len()]),
        )?;
        for (i, item) in items.iter().enumerate() {
            let mut item_steps = steps.to_vec();
            if items.len() > 1 {
                item_steps.push(EditStep::Index(i));
            }
            let nid = resolve_node(session, &item_steps, full_path)?;
            replace_xml_raw(session, nid, full_path, item)?;
        }
        return Ok(());
    }
    session.set(EditTarget::Path(steps), value.to_value_spec()?)?;
    Ok(())
}

#[inline]
fn is_toml_aot_array(kind: Option<SyntaxKind>, steps: &[EditStep<'_>]) -> bool {
    #[cfg(feature = "fmt-config")]
    {
        kind == Some(crate::formats::toml::SK_ARRAY_TABLE_SECTION)
            && !matches!(steps.last(), Some(EditStep::Index(_)))
    }
    #[cfg(not(feature = "fmt-config"))]
    {
        let _ = (kind, steps);
        false
    }
}

#[inline]
fn is_toml_section_obj(kind: Option<SyntaxKind>, steps: &[EditStep<'_>]) -> bool {
    #[cfg(feature = "fmt-config")]
    {
        kind == Some(crate::formats::toml::SK_TABLE_SECTION)
            || (kind == Some(crate::formats::toml::SK_ARRAY_TABLE_SECTION)
                && matches!(steps.last(), Some(EditStep::Index(_))))
    }
    #[cfg(not(feature = "fmt-config"))]
    {
        let _ = (kind, steps);
        false
    }
}

fn delete_toml_aot_sections(
    session: &mut EditSession,
    steps: &[EditStep<'_>],
) -> Result<(), PatchError> {
    while session
        .resolve(EditTarget::Path(steps))
        .ok()
        .and_then(|c| c.as_node())
        .is_some_and(|n| is_toml_aot_array(session.tree().kind_of(n), steps))
    {
        session.delete(EditTarget::Path(steps))?;
    }
    Ok(())
}

fn reconcile_toml_object_entries(
    session: &mut EditSession,
    base_segs: &[String],
    base_path: &str,
    old_entries: &[(String, DiffValue)],
    new_entries: &[(String, DiffValue)],
    opts: &PatchOptions,
    budget: &mut usize,
) -> Result<(), PatchError> {
    for (k, _) in old_entries {
        if !new_entries.iter().any(|(nk, _)| nk == k) {
            let mut segs = base_segs.to_vec();
            segs.push(k.clone());
            remove_from_session(session, &segs, &join_pointer(base_path, k))?;
        }
    }
    for (k, new_v) in new_entries {
        let child_path = join_pointer(base_path, k);
        if let Some((_, old_v)) = old_entries.iter().find(|(ok, _)| ok == k) {
            if !old_v.semantically_eq(new_v) {
                let op = DiffOp::Replace {
                    path: child_path,
                    old_value: Some(old_v.clone()),
                    value: new_v.clone(),
                };
                apply_op_session(session, &op, opts, budget)?;
            }
        } else {
            let mut segs = base_segs.to_vec();
            segs.push(k.clone());
            add_to_session(session, &segs, &child_path, new_v)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn try_toml_section_replace(
    session: &mut EditSession,
    segs: &[String],
    steps: &[EditStep<'_>],
    target_nid: NodeId,
    full_path: &str,
    value: &DiffValue,
    opts: &PatchOptions,
    budget: &mut usize,
) -> Result<bool, PatchError> {
    if session.format() != FormatId::Toml {
        return Ok(false);
    }
    let kind = session.tree().kind_of(target_nid);
    if is_toml_aot_array(kind, steps) {
        let old_val = read_session_value_at(session, segs, full_path, opts.max_depth)?;
        if let (DiffValue::Array(old_items), DiffValue::Array(new_items)) = (&old_val, value)
            && !new_items.is_empty()
            && new_items.len() <= old_items.len()
            && new_items.iter().all(|v| matches!(v, DiffValue::Object(_)))
            && old_items[..new_items.len()]
                .iter()
                .all(|v| matches!(v, DiffValue::Object(_)))
        {
            for i in (new_items.len()..old_items.len()).rev() {
                let mut del_steps = steps.to_vec();
                del_steps.push(EditStep::Index(i));
                session.delete(EditTarget::Path(&del_steps))?;
            }
            for (i, (old_it, new_it)) in old_items.iter().zip(new_items.iter()).enumerate() {
                let (DiffValue::Object(old_es), DiffValue::Object(new_es)) = (old_it, new_it)
                else {
                    unreachable!()
                };
                let idx_str = alloc::format!("{i}");
                let mut item_segs = segs.to_vec();
                item_segs.push(idx_str.clone());
                reconcile_toml_object_entries(
                    session,
                    &item_segs,
                    &join_pointer(full_path, &idx_str),
                    old_es,
                    new_es,
                    opts,
                    budget,
                )?;
            }
            return Ok(true);
        }
        delete_toml_aot_sections(session, steps)?;
        add_to_session(session, segs, full_path, value)?;
        return Ok(true);
    }
    if is_toml_section_obj(kind, steps) {
        if let DiffValue::Object(new_es) = value {
            let old_val = read_session_value_at(session, segs, full_path, opts.max_depth)?;
            if let DiffValue::Object(old_es) = &old_val {
                reconcile_toml_object_entries(
                    session, segs, full_path, old_es, new_es, opts, budget,
                )?;
                return Ok(true);
            }
        }
        if !matches!(steps.last(), Some(EditStep::Index(_))) {
            session.delete(EditTarget::Path(steps))?;
            add_to_session(session, segs, full_path, value)?;
            return Ok(true);
        }
    }
    Ok(false)
}

fn is_mutable_map_container(format: FormatId, kind: Option<SyntaxKind>) -> bool {
    match kind {
        Some(SyntaxKind::OBJECT | SyntaxKind::MAPPING) => true,
        Some(SyntaxKind::ROOT) => matches!(format, FormatId::Toml | FormatId::Hcl),
        #[cfg(feature = "fmt-config")]
        Some(k)
            if k == crate::formats::toml::SK_TABLE_SECTION
                || k == crate::formats::toml::SK_ARRAY_TABLE_SECTION
                || k == crate::formats::hcl::SK_BLOCK =>
        {
            true
        }
        _ => false,
    }
}

// CST Add / Remove / Move

fn add_to_session(
    session: &mut EditSession,
    segs: &[String],
    full_path: &str,
    value: &DiffValue,
) -> Result<(), PatchError> {
    if try_xml_leaf(session, segs, full_path, Some((value, false)))? {
        return Ok(());
    }
    let Some((last, parent_segs)) = segs.split_last() else {
        return session
            .set(EditTarget::Path(&[]), value.to_value_spec()?)
            .map_err(Into::into);
    };
    let (parent_steps, parent_nid) = resolve_cst_steps(session, parent_segs, full_path)?;
    let kind = session.tree().kind_of(parent_nid);
    if is_toml_aot_array(kind, &parent_steps) {
        let mut old_val =
            read_session_value_at(session, parent_segs, full_path, DEFAULT_MAX_DEPTH)?;
        let DiffValue::Array(items) = &mut old_val else {
            return Err(invalid_target(full_path, "parent CST node is not an array"));
        };
        let idx = if last == "-" {
            items.len()
        } else {
            parse_arr_idx(last, full_path)?
        };
        if idx > items.len() {
            return Err(oob(full_path));
        }
        items.insert(idx, value.clone());
        let new_arr = DiffValue::Array(core::mem::take(items));
        delete_toml_aot_sections(session, &parent_steps)?;
        return add_to_session(session, parent_segs, full_path, &new_arr);
    }
    let is_xml = kind == Some(SyntaxKind::XML_ELEMENT);
    if matches!(kind, Some(SyntaxKind::ARRAY | SyntaxKind::SEQUENCE))
        || (is_xml && (last == "-" || parse_rfc6901_index(last).is_some()))
    {
        let pos = if last == "-" {
            Position::Last
        } else {
            Position::At(parse_arr_idx(last, full_path)?)
        };
        let xml_raw = is_xml && has_xml_special_keys(value);
        let spec = if xml_raw {
            ValueSpec::Null
        } else {
            value.to_value_spec()?
        };
        let nid = session
            .insert(EditTarget::Path(&parent_steps), pos, InsertSpec::Item(spec))
            .map_err(|e| match e {
                EditError::NotFound => oob(full_path),
                other => PatchError::CstEdit(other),
            })?;
        return if xml_raw {
            replace_xml_raw(session, nid, full_path, value)
        } else {
            Ok(())
        };
    }
    if !is_mutable_map_container(session.format(), kind) && !is_xml {
        return Err(invalid_target(
            full_path,
            "parent CST node is not a mutable container",
        ));
    }
    let mut full = parent_steps.clone();
    full.push(EditStep::Key(last.as_str()));
    if let Ok(existing) = session.resolve(EditTarget::Path(&full))
        && let Some(nid) = existing.as_node()
    {
        return set_xml_or_value(session, &full, nid, full_path, value);
    }
    if is_xml && has_xml_special_keys(value) {
        for item in xml_items_slice(value)? {
            let mut raw = String::new();
            render_xml_element_raw(last, item, 0, &mut raw)?;
            session.insert(
                EditTarget::Path(&parent_steps),
                Position::Last,
                InsertSpec::Raw(raw),
            )?;
        }
        return Ok(());
    }
    session.insert(
        EditTarget::Path(&parent_steps),
        Position::Last,
        InsertSpec::Member {
            key: last.clone(),
            value: value.to_value_spec()?,
        },
    )?;
    Ok(())
}

fn remove_from_session(
    session: &mut EditSession,
    segs: &[String],
    full_path: &str,
) -> Result<(), PatchError> {
    if segs.is_empty() {
        return Err(invalid_target(full_path, "cannot remove document root"));
    }
    if !try_xml_leaf(session, segs, full_path, None)? {
        let (full_steps, target_nid) = resolve_cst_steps(session, segs, full_path)?;
        if is_toml_aot_array(session.tree().kind_of(target_nid), &full_steps) {
            return delete_toml_aot_sections(session, &full_steps);
        }
        delete_trailing_xml_siblings(session, &full_steps, target_nid)?;
        session.delete(EditTarget::Path(&full_steps))?;
    }
    Ok(())
}

fn check_cst_move_depth(
    session: &EditSession,
    src_nid: NodeId,
    from_segs: &[String],
    from: &str,
    base_depth: usize,
    max_depth: usize,
) -> Result<(), PatchError> {
    let (t, mut stack, mut fallback) = (session.tree(), vec![(src_nid, base_depth)], false);
    'walk: while let Some((nid, depth)) = stack.pop() {
        if depth > max_depth {
            return Err(PatchError::DepthExceeded);
        }
        match t.kind_of(nid) {
            Some(SyntaxKind::YAML_ALIAS | SyntaxKind::YAML_MERGE_KEY) => {
                fallback = true;
                break;
            }
            Some(
                SyntaxKind::OBJECT | SyntaxKind::MAPPING | SyntaxKind::ARRAY | SyntaxKind::SEQUENCE,
            ) => {
                for child in t.children_of(nid).iter().filter_map(|c| c.as_node()) {
                    let vn = match t.kind_of(child) {
                        Some(SyntaxKind::YAML_MERGE_KEY) => {
                            fallback = true;
                            break 'walk;
                        }
                        Some(SyntaxKind::MEMBER | SyntaxKind::ITEM) => {
                            t.children_of(child).iter().find_map(|c| c.as_node())
                        }
                        Some(SyntaxKind::ENTRY) => t
                            .children_of(child)
                            .iter()
                            .filter_map(|c| c.as_node())
                            .nth(1),
                        _ => continue,
                    };
                    match vn {
                        Some(vn) => stack.push((vn, depth + 1)),
                        None if depth + 1 > max_depth => return Err(PatchError::DepthExceeded),
                        None => {}
                    }
                }
            }
            _ => {}
        }
    }
    if fallback {
        let val = read_session_value_at(session, from_segs, from, max_depth)?;
        return charge_subtree(&val, base_depth, max_depth, &mut { usize::MAX });
    }
    Ok(())
}

fn try_cst_move(
    session: &mut EditSession,
    from_segs: &[String],
    to_segs: &[String],
    from: &str,
    path: &str,
    max_depth: usize,
) -> Result<bool, PatchError> {
    let (Some((src_last, src_parent)), Some((dst_last, dst_parent))) =
        (from_segs.split_last(), to_segs.split_last())
    else {
        return Ok(false);
    };
    let (src_steps, src_nid) = resolve_cst_steps(session, from_segs, from)?;
    let (_, src_parent_nid) = resolve_cst_steps(session, src_parent, from)?;
    let src_kind = session.tree().kind_of(src_parent_nid);
    if matches!(
        src_kind,
        Some(SyntaxKind::ARRAY | SyntaxKind::SEQUENCE | SyntaxKind::XML_ELEMENT)
    ) && dst_parent.len() > src_parent.len()
        && dst_parent.starts_with(src_parent)
    {
        return Ok(false);
    }
    let (dst_parent_steps, dst_parent_nid) = resolve_cst_steps(session, dst_parent, path)?;
    let dst_kind = session.tree().kind_of(dst_parent_nid);
    let is_map = |k| matches!(k, Some(SyntaxKind::OBJECT | SyntaxKind::MAPPING));
    let is_seq = |k| matches!(k, Some(SyntaxKind::ARRAY | SyntaxKind::SEQUENCE));
    let (map_pair, seq_pair) = (
        is_map(src_kind) && is_map(dst_kind),
        is_seq(src_kind) && is_seq(dst_kind),
    );
    if !map_pair && !seq_pair {
        return Ok(false);
    }
    check_cst_move_depth(session, src_nid, from_segs, from, to_segs.len(), max_depth)?;
    let pos = if map_pair {
        let mut dst_full = dst_parent_steps.clone();
        dst_full.push(EditStep::Key(dst_last.as_str()));
        let dst_exists = session.resolve(EditTarget::Path(&dst_full)).is_ok();
        if src_parent == dst_parent {
            if dst_exists {
                session.delete(EditTarget::Path(&dst_full))?;
            }
            session.rename(EditTarget::Path(&src_steps), dst_last)?;
            return Ok(true);
        }
        (src_last == dst_last && !dst_exists).then_some(Position::Last)
    } else if dst_last == "-" {
        Some(Position::Last)
    } else {
        let bump = usize::from(
            src_parent == dst_parent
                && parse_rfc6901_index(src_last)
                    .is_some_and(|f| parse_rfc6901_index(dst_last).is_some_and(|i| i > f)),
        );
        Some(Position::At(parse_arr_idx(dst_last, path)? + bump))
    };
    Ok(pos.is_some_and(|p| {
        session
            .move_node(
                EditTarget::Path(&src_steps),
                EditTarget::Path(&dst_parent_steps),
                p,
            )
            .is_ok()
    }))
}

fn move_in_session(
    session: &mut EditSession,
    from: &str,
    path: &str,
    opts: &PatchOptions,
) -> Result<(), PatchError> {
    let (from_segs, to_segs) = (decode_pointer(from)?, decode_pointer(path)?);
    check_move_target(&from_segs, &to_segs, path)?;
    let xml_text = session.format() == FormatId::Xml
        && (from_segs.iter().any(|s| s == "#text") || to_segs.iter().any(|s| s == "#text"));
    if from_segs == to_segs {
        return if xml_text {
            read_session_value_at(session, &from_segs, from, opts.max_depth).map(|_| ())
        } else {
            resolve_cst_steps(session, &from_segs, from).map(|_| ())
        };
    }
    if !xml_text && try_cst_move(session, &from_segs, &to_segs, from, path, opts.max_depth)? {
        return Ok(());
    }
    let val = read_session_value_at(session, &from_segs, from, opts.max_depth)?;
    charge_subtree(&val, to_segs.len(), opts.max_depth, &mut { usize::MAX })?;
    remove_from_session(session, &from_segs, from)?;
    add_to_session(session, &to_segs, path, &val)
}
