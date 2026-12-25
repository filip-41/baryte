//! Atomic RFC 6902 / [`DiffOp`](crate::ops::diff::DiffOp) patch application for semantic values
//! and lossless CST [`EditSession`](crate::ops::edit::EditSession)s (`no_std + alloc`,
//! `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::model::cst::driver::{FactEdit, FactSelector, InsertSpec, Position, ValueSpec};
use crate::model::cst::layout::{DelimitedFlow, EditError};
use crate::model::cst::tree::{ChildId, CstTree, NodeId};
use crate::model::cst::{SyntaxKind, TokenKind, TriviaKind};
use crate::ops::diff::{
    DEFAULT_MAX_DEPTH, DiffOp, DiffValue, PatchError, decode_pointer, from_tape_depth,
    parse_rfc6901_index,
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
    PatchError::NotFound {
        path: String::from(path),
    }
}
#[inline]
fn oob(path: &str) -> PatchError {
    PatchError::IndexOutOfBounds {
        path: String::from(path),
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
        if *budget == 0 {
            return Err(PatchError::BudgetExceeded);
        }
        *budget -= 1;
        match cur {
            DiffValue::Array(items) => stack.extend(items.iter().map(|it| (it, depth + 1))),
            DiffValue::Object(entries) => stack.extend(entries.iter().map(|(_, v)| (v, depth + 1))),
            _ => {}
        }
    }
    Ok(())
}

fn check_move_target(
    from_segs: &[String],
    to_segs: &[String],
    path: &str,
) -> Result<(), PatchError> {
    if to_segs.len() > from_segs.len() && to_segs[..from_segs.len()] == from_segs[..] {
        return Err(PatchError::InvalidTarget {
            path: String::from(path),
            reason: "cannot move a value into its own descendant",
        });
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
        DiffOp::Add { path, value } => {
            let segs = decode_and_charge(path, value, opts, budget)?;
            mutate_value(doc, &segs, path, Some((value.clone(), false))).map(|_| ())
        }
        DiffOp::Remove { path } => {
            mutate_value(doc, &decode_pointer(path)?, path, None).map(|_| ())
        }
        DiffOp::Replace { path, value, .. } => {
            let segs = decode_and_charge(path, value, opts, budget)?;
            mutate_value(doc, &segs, path, Some((value.clone(), true))).map(|_| ())
        }
        DiffOp::Move { from, path } => {
            let (from_segs, to_segs) = (decode_pointer(from)?, decode_pointer(path)?);
            check_move_target(&from_segs, &to_segs, path)?;
            if from_segs == to_segs {
                return get_at_value(doc, &from_segs, from).map(|_| ());
            }
            let moved = mutate_value(doc, &from_segs, from, None)?;
            let mut unlimited = usize::MAX;
            charge_subtree(&moved, to_segs.len(), opts.max_depth, &mut unlimited)?;
            mutate_value(doc, &to_segs, path, Some((moved, false))).map(|_| ())
        }
        DiffOp::Copy { from, path } => {
            let (from_segs, to_segs) = (decode_pointer(from)?, decode_pointer(path)?);
            let src = get_at_value(doc, &from_segs, from)?;
            charge_subtree(src, to_segs.len(), opts.max_depth, budget)?;
            let cloned = src.clone();
            mutate_value(doc, &to_segs, path, Some((cloned, false))).map(|_| ())
        }
        DiffOp::Test { path, value } => {
            if get_at_value(doc, &decode_pointer(path)?, path)?.semantically_eq(value) {
                Ok(())
            } else {
                Err(PatchError::TestFailed { path: path.clone() })
            }
        }
    }
}

macro_rules! walk_diff_value {
    ($doc:expr, $segs:expr, $path:expr, $iter:ident, $get:ident) => {{
        let mut cur = $doc;
        for seg in $segs {
            cur = match cur {
                DiffValue::Object(es) => es
                    .$iter()
                    .rev()
                    .find(|(k, _)| k == seg)
                    .map(|(_, v)| v)
                    .ok_or_else(|| not_found($path))?,
                DiffValue::Array(items) => items
                    .$get(parse_arr_idx(seg, $path)?)
                    .ok_or_else(|| oob($path))?,
                _ => return Err(not_found($path)),
            };
        }
        Ok(cur)
    }};
}

fn get_at_value<'a>(
    doc: &'a DiffValue,
    segs: &[String],
    full_path: &str,
) -> Result<&'a DiffValue, PatchError> {
    walk_diff_value!(doc, segs, full_path, iter, get)
}
fn get_parent_mut<'a>(
    doc: &'a mut DiffValue,
    parent_segs: &[String],
    full_path: &str,
) -> Result<&'a mut DiffValue, PatchError> {
    walk_diff_value!(doc, parent_segs, full_path, iter_mut, get_mut)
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
            None => Err(PatchError::InvalidTarget {
                path: String::from(full_path),
                reason: "cannot remove document root",
            }),
        };
    };
    match (get_parent_mut(doc, parent_segs, full_path)?, op) {
        (DiffValue::Object(entries), Some((v, must_exist))) => {
            if let Some(pos) = entries.iter().rposition(|(k, _)| k == last) {
                entries[pos].1 = v;
                let mut i = 0;
                entries.retain(|(k, _)| {
                    let keep = i == pos || k != last;
                    i += 1;
                    keep
                });
            } else if must_exist {
                return Err(not_found(full_path));
            } else {
                entries.push((last.clone(), v));
            }
            Ok(DiffValue::Null)
        }
        (DiffValue::Object(entries), None) => {
            let pos = entries
                .iter()
                .rposition(|(k, _)| k == last)
                .ok_or_else(|| not_found(full_path))?;
            let removed = entries.remove(pos).1;
            entries.retain(|(k, _)| k != last);
            Ok(removed)
        }
        (DiffValue::Array(items), Some((v, false))) => {
            if last == "-" {
                items.push(v);
            } else {
                let idx = parse_arr_idx(last, full_path)?;
                if idx > items.len() {
                    return Err(oob(full_path));
                }
                items.insert(idx, v);
            }
            Ok(DiffValue::Null)
        }
        (DiffValue::Array(items), Some((v, true))) => {
            *items
                .get_mut(parse_arr_idx(last, full_path)?)
                .ok_or_else(|| oob(full_path))? = v;
            Ok(DiffValue::Null)
        }
        (DiffValue::Array(items), None) => {
            let idx = parse_arr_idx(last, full_path)?;
            if idx >= items.len() {
                return Err(oob(full_path));
            }
            Ok(items.remove(idx))
        }
        (_, Some((_, false))) => Err(PatchError::InvalidTarget {
            path: String::from(full_path),
            reason: "parent is not an object or array",
        }),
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
        .ok_or_else(|| PatchError::InvalidTarget {
            path: String::from(full_path),
            reason: "resolved CST target is not a branch node",
        })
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
        let steps: Vec<EditStep<'a>> = segs.iter().map(|s| EditStep::Key(s.as_str())).collect();
        let nid = resolve_node(session, &steps, full_path)?;
        return Ok((steps, nid));
    }

    let mut steps: Vec<EditStep<'a>> = Vec::with_capacity(segs.len());
    let mut cur_nid = Some(resolve_node(session, &[], full_path)?);
    for seg in segs {
        if !is_ambig(seg) {
            steps.push(EditStep::Key(seg.as_str()));
            cur_nid = None;
            continue;
        }
        let nid = cur_nid.map_or_else(|| resolve_node(session, &steps, full_path), Ok)?;
        let kind = session.tree().kind_of(nid);
        if matches!(kind, Some(SyntaxKind::ARRAY | SyntaxKind::SEQUENCE)) {
            let idx = parse_arr_idx(seg, full_path)?;
            steps.push(EditStep::Index(idx));
            let t = session.tree();
            let fast = DelimitedFlow::nth_item_index(t, nid, idx)
                .and_then(|ci| t.child_node(nid, ci))
                .and_then(|it| t.children_of(it).iter().find_map(|c| c.as_node()))
                .filter(|&v| t.kind_of(v) != Some(SyntaxKind::YAML_ALIAS));
            cur_nid = Some(match fast {
                Some(v) => v,
                None => resolve_node(session, &steps, full_path).map_err(|e| {
                    if matches!(e, PatchError::NotFound { .. }) {
                        oob(full_path)
                    } else {
                        e
                    }
                })?,
            });
            continue;
        }
        let step = if kind == Some(SyntaxKind::XML_ELEMENT) {
            if let Some(attr) = seg.strip_prefix('@') {
                EditStep::Attr(attr)
            } else if let Some(idx) = parse_rfc6901_index(seg) {
                steps.push(EditStep::Index(idx));
                if session.resolve(EditTarget::Path(&steps)).is_err() {
                    *steps.last_mut().unwrap() = EditStep::Key(seg.as_str());
                }
                cur_nid = Some(resolve_node(session, &steps, full_path)?);
                continue;
            } else {
                EditStep::Key(seg.as_str())
            }
        } else {
            EditStep::Key(seg.as_str())
        };
        steps.push(step);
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
            replace_in_session(session, &segs, path, value)
        }
        DiffOp::Move { from, path } => move_in_session(session, from, path, opts),
        DiffOp::Copy { from, path } => {
            let (from_segs, to_segs) = (decode_pointer(from)?, decode_pointer(path)?);
            let val = read_session_value_at(session, &from_segs, from, opts.max_depth)?;
            charge_subtree(&val, to_segs.len(), opts.max_depth, budget)?;
            add_to_session(session, &to_segs, path, &val)
        }
        DiffOp::Test { path, value } => {
            if read_session_value_at(session, &decode_pointer(path)?, path, opts.max_depth)?
                .semantically_eq(value)
            {
                Ok(())
            } else {
                Err(PatchError::TestFailed { path: path.clone() })
            }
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
    if tape.nodes().is_empty() {
        return Err(not_found(full_path));
    }
    let root = from_tape_depth(&tape, 0, 0, max_depth).map_err(|()| PatchError::DepthExceeded)?;
    get_at_value(&root, segs, full_path).cloned()
}

// XML CST helpers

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

fn render_xml_element_raw(
    tag: &str,
    val: &DiffValue,
    depth: usize,
    out: &mut String,
) -> Result<(), PatchError> {
    if depth >= DEFAULT_MAX_DEPTH {
        return Err(PatchError::DepthExceeded);
    }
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
                let items: &[DiffValue] = match cv {
                    DiffValue::Array(xs) if xs.is_empty() => {
                        return Err(PatchError::CstEdit(EditError::EmptyMarkupArray));
                    }
                    DiffValue::Array(xs) => xs,
                    other => core::slice::from_ref(other),
                };
                for it in items {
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
                .then(|| {
                    core::str::from_utf8(tree.token_bytes(tid))
                        .ok()
                        .map(String::from)
                })
                .flatten()
        })
}

fn xml_has_attrs(tree: &CstTree, elem: NodeId) -> bool {
    tree.child_node(elem, 0).is_some_and(|tag| {
        tree.children_of(tag).iter().any(|c| {
            c.as_node()
                .is_some_and(|n| tree.kind_of(n) == Some(SyntaxKind::XML_ATTR))
        })
    })
}

fn trimmed_node_str(tree: &CstTree, nid: NodeId, strip_lead: bool, strip_trail: bool) -> String {
    let mut tmp = Vec::new();
    tree.render_subtree_into(nid, &mut tmp);
    let tlen = |ps: &[crate::model::cst::TriviaPiece]| {
        ps.iter()
            .map(|p| p.as_span_ref().len() as usize)
            .sum::<usize>()
    };
    let lead = strip_lead
        .then(|| tree.first_token(nid).map(|t| tlen(tree.leading_trivia(t))))
        .flatten()
        .unwrap_or(0)
        .min(tmp.len());
    let trail = strip_trail
        .then(|| tree.last_token(nid).map(|t| tlen(tree.trailing_trivia(t))))
        .flatten()
        .unwrap_or(0)
        .min(tmp.len() - lead);
    String::from(core::str::from_utf8(&tmp[lead..tmp.len() - trail]).unwrap_or_default())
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
    let plain_scalar_err = || {
        if new_text.is_some() && !must_exist {
            PatchError::InvalidTarget {
                path: String::from(full_path),
                reason: "parent is not an object or array",
            }
        } else {
            not_found(full_path)
        }
    };
    let raw = {
        let t = session.tree();
        let ch = t.children_of(parent_nid);
        let open_nid = ch
            .first()
            .and_then(|c| c.as_node())
            .ok_or_else(|| not_found(full_path))?;
        let has_attrs = xml_has_attrs(t, parent_nid);
        if t.kind_of(open_nid) == Some(SyntaxKind::XML_EMPTY_TAG) {
            if !has_attrs {
                return Err(plain_scalar_err());
            }
            if must_exist || new_text.is_none() {
                return Err(not_found(full_path));
            }
            let tag = xml_tag_name(t, parent_nid).ok_or_else(|| not_found(full_path))?;
            alloc::format!(
                "{}>{esc}</{tag}>",
                trimmed_node_str(t, open_nid, true, true).trim_end_matches("/>")
            )
        } else {
            let close_nid = ch
                .last()
                .and_then(|c| c.as_node())
                .ok_or_else(|| not_found(full_path))?;
            let body = &ch[1..ch.len().saturating_sub(1)];
            let has_elem = body.iter().any(|c| {
                c.as_node()
                    .is_some_and(|n| t.kind_of(n) == Some(SyntaxKind::XML_ELEMENT))
            });
            if !has_attrs && !has_elem {
                return Err(plain_scalar_err());
            }
            let mut raw = trimmed_node_str(t, open_nid, true, false);
            let (after_open, mut found_text, mut placed) = (raw.len(), false, false);
            for nid in body.iter().filter_map(|c| c.as_node()) {
                let s = trimmed_node_str(t, nid, false, false);
                let k = t.kind_of(nid);
                if !matches!(k, Some(SyntaxKind::XML_TEXT | SyntaxKind::XML_CDATA))
                    || (k == Some(SyntaxKind::XML_TEXT)
                        && s.bytes().all(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n')))
                {
                    raw.push_str(&s);
                    continue;
                }
                found_text = true;
                for tid in t.children_of(nid).iter().filter_map(|c| c.as_token()) {
                    for p in t.leading_trivia(tid).iter().chain(t.trailing_trivia(tid)) {
                        if matches!(p.kind(), TriviaKind::LineComment | TriviaKind::BlockComment)
                            && let Ok(cs) = core::str::from_utf8(t.span_bytes(p.as_span_ref()))
                        {
                            raw.push_str(cs);
                        }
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
            raw.push_str(&trimmed_node_str(t, close_nid, false, true));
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
    if session.format() != FormatId::Xml {
        return Ok(false);
    }
    let Some((last, parent_segs)) = segs.split_last() else {
        return Ok(false);
    };
    if !last.starts_with('@') && last != "#text" {
        return Ok(false);
    }
    let (parent_steps, parent_nid) = resolve_cst_steps(session, parent_segs, full_path)?;
    if session.tree().kind_of(parent_nid) != Some(SyntaxKind::XML_ELEMENT) {
        return Ok(false);
    }
    if let Some(attr) = last.strip_prefix('@') {
        match op_val {
            None => session.delete_fact(
                EditTarget::Path(&parent_steps),
                FactSelector::XmlAttr(String::from(attr)),
            )?,
            Some((val, must_exist)) => {
                if must_exist {
                    let _ = resolve_cst_steps(session, segs, full_path)?;
                }
                session.set_fact(
                    EditTarget::Path(&parent_steps),
                    FactEdit::XmlAttr {
                        name: String::from(attr),
                        value: xml_scalar_str(val)?,
                    },
                )?;
            }
        }
        return Ok(true);
    }
    let (text, must_exist) = match op_val {
        Some((v, must_exist)) => (Some(xml_scalar_str(v)?), must_exist),
        None => (None, true),
    };
    update_xml_text(
        session,
        &parent_steps,
        parent_nid,
        full_path,
        text.as_deref(),
        must_exist,
    )?;
    Ok(true)
}

fn delete_trailing_xml_siblings(
    session: &mut EditSession,
    steps: &[EditStep<'_>],
    target_nid: NodeId,
) -> Result<(), PatchError> {
    if !matches!(steps.last(), Some(EditStep::Key(_))) {
        return Ok(());
    }
    let trailing: Vec<NodeId> = {
        let t = session.tree();
        if t.kind_of(target_nid) != Some(SyntaxKind::XML_ELEMENT) {
            return Ok(());
        }
        let parent = t.parent_of(target_nid);
        if parent.is_none() || t.kind_of(parent) != Some(SyntaxKind::XML_ELEMENT) {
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
    let is_xml_elem = session.tree().kind_of(target_nid) == Some(SyntaxKind::XML_ELEMENT);
    if is_xml_elem && !matches!(value, DiffValue::Array(_)) {
        delete_trailing_xml_siblings(session, steps, target_nid)?;
    }
    if is_xml_elem && (has_xml_special_keys(value) || xml_has_attrs(session.tree(), target_nid)) {
        if let DiffValue::Array(items) = value {
            if items.is_empty() {
                return Err(PatchError::CstEdit(EditError::EmptyMarkupArray));
            }
            session.set(
                EditTarget::Path(steps),
                ValueSpec::Array(vec![ValueSpec::Null; items.len()]),
            )?;
            if items.len() == 1 {
                let nid = resolve_node(session, steps, full_path)?;
                return replace_xml_raw(session, nid, full_path, &items[0]);
            }
            for (i, item) in items.iter().enumerate() {
                let mut item_steps = steps.to_vec();
                item_steps.push(EditStep::Index(i));
                let nid = resolve_node(session, &item_steps, full_path)?;
                replace_xml_raw(session, nid, full_path, item)?;
            }
            return Ok(());
        }
        return replace_xml_raw(session, target_nid, full_path, value);
    }
    session.set(EditTarget::Path(steps), value.to_value_spec()?)?;
    Ok(())
}

// CST Add / Remove / Replace / Move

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
        session.set(EditTarget::Path(&[]), value.to_value_spec()?)?;
        return Ok(());
    };
    let (parent_steps, parent_nid) = resolve_cst_steps(session, parent_segs, full_path)?;
    let kind = session.tree().kind_of(parent_nid);
    let is_xml = kind == Some(SyntaxKind::XML_ELEMENT);
    let is_seq_insert = matches!(kind, Some(SyntaxKind::ARRAY | SyntaxKind::SEQUENCE))
        || (is_xml && (last == "-" || parse_rfc6901_index(last).is_some()));

    if is_seq_insert {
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

    if !matches!(kind, Some(SyntaxKind::OBJECT | SyntaxKind::MAPPING)) && !is_xml {
        return Err(PatchError::InvalidTarget {
            path: String::from(full_path),
            reason: "parent CST node is not a mutable container",
        });
    }

    let mut full = parent_steps.clone();
    full.push(EditStep::Key(last.as_str()));
    if let Ok(existing) = session.resolve(EditTarget::Path(&full))
        && let Some(nid) = existing.as_node()
    {
        return set_xml_or_value(session, &full, nid, full_path, value);
    }
    if is_xml && has_xml_special_keys(value) {
        let items: &[DiffValue] = match value {
            DiffValue::Array(arr) if arr.is_empty() => {
                return Err(PatchError::CstEdit(EditError::EmptyMarkupArray));
            }
            DiffValue::Array(arr) => arr,
            other => core::slice::from_ref(other),
        };
        for item in items {
            let mut raw = String::new();
            render_xml_element_raw(last, item, 0, &mut raw)?;
            let _ = session.insert(
                EditTarget::Path(&parent_steps),
                Position::Last,
                InsertSpec::Raw(raw),
            )?;
        }
        return Ok(());
    }
    let _ = session.insert(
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
        return Err(PatchError::InvalidTarget {
            path: String::from(full_path),
            reason: "cannot remove document root",
        });
    }
    if try_xml_leaf(session, segs, full_path, None)? {
        return Ok(());
    }
    let (full_steps, target_nid) = resolve_cst_steps(session, segs, full_path)?;
    delete_trailing_xml_siblings(session, &full_steps, target_nid)?;
    session.delete(EditTarget::Path(&full_steps))?;
    Ok(())
}

fn replace_in_session(
    session: &mut EditSession,
    segs: &[String],
    full_path: &str,
    value: &DiffValue,
) -> Result<(), PatchError> {
    if try_xml_leaf(session, segs, full_path, Some((value, true)))? {
        return Ok(());
    }
    let (full_steps, target_nid) = resolve_cst_steps(session, segs, full_path)?;
    set_xml_or_value(session, &full_steps, target_nid, full_path, value)
}

fn check_cst_move_depth(
    session: &EditSession,
    src_nid: NodeId,
    from_segs: &[String],
    from: &str,
    base_depth: usize,
    max_depth: usize,
) -> Result<(), PatchError> {
    let t = session.tree();
    let mut stack = vec![(src_nid, base_depth)];
    while let Some((nid, depth)) = stack.pop() {
        if depth > max_depth {
            return Err(PatchError::DepthExceeded);
        }
        match t.kind_of(nid) {
            Some(SyntaxKind::YAML_ALIAS | SyntaxKind::YAML_MERGE_KEY) => {
                let val = read_session_value_at(session, from_segs, from, max_depth)?;
                let mut unlimited = usize::MAX;
                return charge_subtree(&val, base_depth, max_depth, &mut unlimited);
            }
            Some(SyntaxKind::OBJECT | SyntaxKind::MAPPING) => {
                for entry in t.children_of(nid).iter().filter_map(|c| c.as_node()) {
                    let val_nid = match t.kind_of(entry) {
                        Some(SyntaxKind::YAML_MERGE_KEY) => {
                            let val = read_session_value_at(session, from_segs, from, max_depth)?;
                            let mut unlimited = usize::MAX;
                            return charge_subtree(&val, base_depth, max_depth, &mut unlimited);
                        }
                        Some(SyntaxKind::MEMBER) => {
                            t.children_of(entry).iter().find_map(|c| c.as_node())
                        }
                        Some(SyntaxKind::ENTRY) => t
                            .children_of(entry)
                            .iter()
                            .filter_map(|c| c.as_node())
                            .nth(1),
                        _ => continue,
                    };
                    if let Some(vn) = val_nid {
                        stack.push((vn, depth + 1));
                    } else if depth + 1 > max_depth {
                        return Err(PatchError::DepthExceeded);
                    }
                }
            }
            Some(SyntaxKind::ARRAY | SyntaxKind::SEQUENCE) => {
                for item in t.children_of(nid).iter().filter_map(|c| c.as_node()) {
                    if t.kind_of(item) == Some(SyntaxKind::ITEM) {
                        if let Some(vn) = t.children_of(item).iter().find_map(|c| c.as_node()) {
                            stack.push((vn, depth + 1));
                        } else if depth + 1 > max_depth {
                            return Err(PatchError::DepthExceeded);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn move_in_session(
    session: &mut EditSession,
    from: &str,
    path: &str,
    opts: &PatchOptions,
) -> Result<(), PatchError> {
    let (from_segs, to_segs) = (decode_pointer(from)?, decode_pointer(path)?);
    check_move_target(&from_segs, &to_segs, path)?;
    let xml_text_target = session.format() == FormatId::Xml
        && (from_segs.iter().any(|s| s == "#text") || to_segs.iter().any(|s| s == "#text"));
    if from_segs == to_segs {
        return if xml_text_target {
            read_session_value_at(session, &from_segs, from, opts.max_depth).map(|_| ())
        } else {
            resolve_cst_steps(session, &from_segs, from).map(|_| ())
        };
    }
    if !xml_text_target
        && let (Some((src_last, src_parent)), Some((dst_last, dst_parent))) =
            (from_segs.split_last(), to_segs.split_last())
    {
        let (src_steps, src_nid) = resolve_cst_steps(session, &from_segs, from)?;
        let (_, src_parent_nid) = resolve_cst_steps(session, src_parent, from)?;
        let src_kind = session.tree().kind_of(src_parent_nid);
        let shifts_dst = matches!(
            src_kind,
            Some(SyntaxKind::ARRAY | SyntaxKind::SEQUENCE | SyntaxKind::XML_ELEMENT)
        ) && dst_parent.len() > src_parent.len()
            && dst_parent[..src_parent.len()] == src_parent[..];

        if !shifts_dst {
            let (dst_parent_steps, dst_parent_nid) = resolve_cst_steps(session, dst_parent, path)?;
            let dst_kind = session.tree().kind_of(dst_parent_nid);
            let is_map = |k| matches!(k, Some(SyntaxKind::OBJECT | SyntaxKind::MAPPING));
            let is_seq = |k| matches!(k, Some(SyntaxKind::ARRAY | SyntaxKind::SEQUENCE));

            if is_map(src_kind) && is_map(dst_kind) {
                check_cst_move_depth(
                    session,
                    src_nid,
                    &from_segs,
                    from,
                    to_segs.len(),
                    opts.max_depth,
                )?;
                let mut dst_full = dst_parent_steps.clone();
                dst_full.push(EditStep::Key(dst_last.as_str()));
                let dst_exists = session.resolve(EditTarget::Path(&dst_full)).is_ok();
                if src_parent == dst_parent {
                    if dst_exists {
                        session.delete(EditTarget::Path(&dst_full))?;
                    }
                    return session
                        .rename(EditTarget::Path(&src_steps), dst_last)
                        .map_err(Into::into);
                }
                if src_last == dst_last && !dst_exists {
                    let mv = session.move_node(
                        EditTarget::Path(&src_steps),
                        EditTarget::Path(&dst_parent_steps),
                        Position::Last,
                    );
                    if mv.is_ok() {
                        return Ok(());
                    }
                }
            }
            if is_seq(src_kind) && is_seq(dst_kind) {
                check_cst_move_depth(
                    session,
                    src_nid,
                    &from_segs,
                    from,
                    to_segs.len(),
                    opts.max_depth,
                )?;
                let pos = if dst_last == "-" {
                    Position::Last
                } else {
                    let bump = usize::from(
                        src_parent == dst_parent
                            && parse_rfc6901_index(src_last).is_some_and(|f| {
                                parse_rfc6901_index(dst_last).is_some_and(|i| i > f)
                            }),
                    );
                    Position::At(parse_arr_idx(dst_last, path)? + bump)
                };
                if session
                    .move_node(
                        EditTarget::Path(&src_steps),
                        EditTarget::Path(&dst_parent_steps),
                        pos,
                    )
                    .is_ok()
                {
                    return Ok(());
                }
            }
        }
    }
    let val = read_session_value_at(session, &from_segs, from, opts.max_depth)?;
    let mut unlimited = usize::MAX;
    charge_subtree(&val, to_segs.len(), opts.max_depth, &mut unlimited)?;
    remove_from_session(session, &from_segs, from)?;
    add_to_session(session, &to_segs, path, &val)
}
