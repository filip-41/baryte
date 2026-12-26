//! Atomic RFC 6902 / [`DiffOp`] patch application for semantic values
//! and lossless CST [`crate::ops::edit::EditSession`]s (`no_std + alloc`,
//! `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::{string::String, vec, vec::Vec};

use crate::model::cst::SyntaxKind;
use crate::model::cst::driver::{InsertSpec, PatchPlan, PatchReq, PatchStep, Position, patch_caps};
use crate::model::cst::layout::{DelimitedFlow, EditError};
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{ChildId, NodeId};
use crate::ops::diff::{
    DEFAULT_MAX_DEPTH, DiffOp, DiffValue, PatchError, decode_pointer, from_tape_depth,
    join_pointer, parse_json_value, parse_rfc6901_index,
};
use crate::ops::edit::{
    CommitResult, EditOptions, EditSession, EditStep, EditTarget, FormatId, driver_for_format,
};

/// Default cumulative added/copied node budget enforced during patch application.
const DEFAULT_MAX_PATCH_NODES: usize = 262_144;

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
    let mut budget = opts.max_nodes;
    let first_mut = ops
        .iter()
        .position(|op| !matches!(op, DiffOp::Test { .. }))
        .unwrap_or(ops.len());
    for op in &ops[..first_mut] {
        apply_op_session(session, op, opts, &mut budget)?;
    }
    let rest = &ops[first_mut..];
    if rest.is_empty() {
        return Ok(());
    }
    let caps = driver_for_format(session.format())?.patch_caps();
    if rest.len() == 1
        && !matches!(rest[0], DiffOp::Move { .. })
        && (caps & patch_caps::MULTI_STEP) == 0
    {
        return apply_op_session(session, &rest[0], opts, &mut budget);
    }
    let snapshot = session.clone();
    for op in rest {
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
    let mut session = EditSession::parse_encoded(src, None, format)?;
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
#[inline]
fn node_target(nid: NodeId) -> Result<EditTarget<'static>, PatchError> {
    Ok(EditTarget::Node(
        ChildId::node(nid).map_err(EditError::Limit)?,
    ))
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

// Format-neutral lossless CST EditSession lowering (O(D) path resolution & local subtree decode)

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
    let driver = driver_for_format(session.format())?;
    let special = (driver.patch_caps() & patch_caps::SPECIAL_SEG) != 0;
    let is_ambig =
        |s: &str| parse_rfc6901_index(s).is_some() || s == "-" || (special && s.starts_with('@'));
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
        if driver.is_array_container(session.tree(), nid, steps.last().copied(), None) {
            let idx = parse_arr_idx(seg, full_path)?;
            steps.push(EditStep::Index(idx));
            let t = session.tree();
            let fast = matches!(
                t.kind_of(nid),
                Some(SyntaxKind::ARRAY | SyntaxKind::SEQUENCE)
            )
            .then(|| {
                DelimitedFlow::nth_item_index(t, nid, idx)
                    .and_then(|ci| t.child_node(nid, ci))
                    .and_then(|it| t.children_of(it).iter().find_map(|c| c.as_node()))
                    .filter(|&v| t.kind_of(v) != Some(SyntaxKind::YAML_ALIAS))
            })
            .flatten();
            cur_nid = Some(match fast {
                Some(v) => v,
                None => resolve_node(session, &steps, full_path).map_err(|e| match e {
                    PatchError::NotFound { .. } => oob(full_path),
                    other => other,
                })?,
            });
            continue;
        }
        match driver.patch_step_override(session.tree(), nid, seg.as_str()) {
            Some(PatchStep::Exact(st)) => steps.push(st),
            Some(PatchStep::IndexOrKey(idx)) => {
                steps.push(EditStep::Index(idx));
                if session.resolve(EditTarget::Path(&steps)).is_err() {
                    *steps.last_mut().unwrap() = EditStep::Key(seg.as_str());
                }
            }
            None => steps.push(EditStep::Key(seg.as_str())),
        }
        cur_nid = Some(resolve_node(session, &steps, full_path)?);
    }
    let final_nid = cur_nid.map_or_else(|| resolve_node(session, &steps, full_path), Ok)?;
    Ok((steps, final_nid))
}

fn read_session_value_at(
    session: &mut EditSession,
    segs: &[String],
    full_path: &str,
    max_depth: usize,
) -> Result<DiffValue, PatchError> {
    if segs.len() > max_depth {
        return Err(PatchError::DepthExceeded);
    }
    let driver = driver_for_format(session.format())?;
    if !segs.is_empty() && !segs.iter().any(|s| driver.is_virtual_leaf_seg(s)) {
        match resolve_cst_steps(session, segs, full_path) {
            Ok((steps, nid)) => {
                if session.format() == FormatId::Json
                    && session.tree().kind_of(nid) == Some(SyntaxKind::SCALAR)
                    && let Some(tid) = session.tree().first_token(nid)
                    && let Ok(val) = parse_json_value(session.tree().token_bytes(tid))
                {
                    return Ok(val);
                }
                if let Some((buf, unwrap_single)) =
                    driver.extract_subtree_doc(session.tree(), nid, steps.last().copied())
                    && let Ok(sb) = SourceBuf::from_utf8(buf)
                    && let Ok(sub_tree) = driver.parse(sb)
                    && let Ok((sub_tape, _, _)) = driver.project_tape(&sub_tree)
                    && !sub_tape.nodes().is_empty()
                {
                    let base_d = segs.len() - usize::from(unwrap_single);
                    let mut val = from_tape_depth(&sub_tape, 0, base_d, max_depth)
                        .map_err(|()| PatchError::DepthExceeded)?;
                    if !unwrap_single {
                        return Ok(val);
                    }
                    if let DiffValue::Object(ref mut es) = val
                        && es.len() == 1
                    {
                        return Ok(es.pop().unwrap().1);
                    }
                }
            }
            Err(err) if (driver.patch_caps() & patch_caps::MERGE_GUARDS) == 0 => return Err(err),
            Err(_) => {}
        }
    }
    let (tape, _, _) = session.project_tape()?;
    if tape.nodes().is_empty() {
        return Err(not_found(full_path));
    }
    from_tape_depth(&tape, 0, 0, max_depth)
        .map_err(|()| PatchError::DepthExceeded)?
        .get_path(segs, full_path)
        .cloned()
}

fn delete_nodes_rev(session: &mut EditSession, nodes: &[NodeId]) -> Result<(), PatchError> {
    for &nid in nodes.iter().rev() {
        session.delete(node_target(nid)?)?;
    }
    Ok(())
}

fn delete_extra_siblings(
    session: &mut EditSession,
    target_nid: NodeId,
    last: Option<EditStep<'_>>,
) -> Result<(), PatchError> {
    if let PatchPlan::DeleteNodes { nodes, .. } = driver_for_format(session.format())?.plan_patch(
        session.tree(),
        target_nid,
        PatchReq::Remove { last },
    )? {
        delete_nodes_rev(session, &nodes)?;
    }
    Ok(())
}

fn try_plan_leaf(
    session: &mut EditSession,
    segs: &[String],
    full_path: &str,
    op_val: Option<(&DiffValue, bool)>,
) -> Result<bool, PatchError> {
    let driver = driver_for_format(session.format())?;
    let Some((last, parent_segs)) = ((driver.patch_caps() & patch_caps::SPECIAL_SEG) != 0)
        .then(|| segs.split_last())
        .flatten()
        .filter(|(l, _)| l.starts_with('@') || driver.is_virtual_leaf_seg(l))
    else {
        return Ok(false);
    };
    let (parent_steps, parent_nid) = resolve_cst_steps(session, parent_segs, full_path)?;
    let spec = op_val.map(|(v, _)| v.to_value_spec()).transpose()?;
    let value = spec.as_ref().zip(op_val).map(|(s, (_, m))| (s, m));
    let map_nf = |e| match e {
        EditError::NotFound => not_found(full_path),
        EditError::InvalidTarget => invalid_target(full_path, "parent is not an object or array"),
        other => PatchError::CstEdit(other),
    };
    let plan = driver
        .plan_patch(
            session.tree(),
            parent_nid,
            PatchReq::Leaf { seg: last, value },
        )
        .map_err(map_nf)?;
    match plan {
        PatchPlan::SetFact(f) => session.set_fact(EditTarget::Path(&parent_steps), f)?,
        PatchPlan::DeleteFact(s) => session
            .delete_fact(EditTarget::Path(&parent_steps), s)
            .map_err(map_nf)?,
        PatchPlan::ReplaceRaw { raw, .. } => {
            session.replace_raw(EditTarget::Path(&parent_steps), &raw)?;
        }
        _ => return Ok(false),
    }
    Ok(true)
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
            add_to_session(session, &segs, path, value, opts, budget)
        }
        DiffOp::Remove { path } => remove_from_session(session, &decode_pointer(path)?, path),
        DiffOp::Replace { path, value, .. } => {
            let segs = decode_and_charge(path, value, opts, budget)?;
            if !try_plan_leaf(session, &segs, path, Some((value, true)))? {
                let (steps, nid) = resolve_cst_steps(session, &segs, path)?;
                replace_target(session, &segs, &steps, nid, path, value, opts, budget)?;
            }
            Ok(())
        }
        DiffOp::Move { from, path } => move_in_session(session, from, path, opts, budget),
        DiffOp::Copy { from, path } => {
            let (from_segs, to_segs) = (decode_pointer(from)?, decode_pointer(path)?);
            let val = read_session_value_at(session, &from_segs, from, opts.max_depth)?;
            charge_subtree(&val, to_segs.len(), opts.max_depth, budget)?;
            add_to_session(session, &to_segs, path, &val, opts, budget)
        }
        DiffOp::Test { path, value } => {
            read_session_value_at(session, &decode_pointer(path)?, path, opts.max_depth)?
                .semantically_eq(value)
                .then_some(())
                .ok_or_else(|| PatchError::TestFailed { path: path.clone() })
        }
    }
}

fn reconcile_object_entries(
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
            add_to_session(session, &segs, &child_path, new_v, opts, budget)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn replace_target(
    session: &mut EditSession,
    segs: &[String],
    steps: &[EditStep<'_>],
    target_nid: NodeId,
    full_path: &str,
    value: &DiffValue,
    opts: &PatchOptions,
    budget: &mut usize,
) -> Result<(), PatchError> {
    let driver = driver_for_format(session.format())?;
    let (spec, last) = (value.to_value_spec()?, steps.last().copied());
    match driver.plan_patch(
        session.tree(),
        target_nid,
        PatchReq::Replace { last, value: &spec },
    )? {
        PatchPlan::ReconcileAot { nodes } => {
            let old_val = read_session_value_at(session, segs, full_path, opts.max_depth)?;
            if let (DiffValue::Array(old_items), DiffValue::Array(new_items)) = (&old_val, value)
                && !new_items.is_empty()
                && new_items.len() <= old_items.len()
                && nodes.len() == old_items.len()
                && new_items.iter().all(|v| matches!(v, DiffValue::Object(_)))
                && old_items[..new_items.len()]
                    .iter()
                    .all(|v| matches!(v, DiffValue::Object(_)))
            {
                delete_nodes_rev(session, &nodes[new_items.len()..])?;
                for (i, (old_it, new_it)) in old_items.iter().zip(new_items.iter()).enumerate() {
                    let (DiffValue::Object(old_es), DiffValue::Object(new_es)) = (old_it, new_it)
                    else {
                        unreachable!()
                    };
                    let idx_str = alloc::format!("{i}");
                    let mut item_segs = segs.to_vec();
                    item_segs.push(idx_str.clone());
                    reconcile_object_entries(
                        session,
                        &item_segs,
                        &join_pointer(full_path, &idx_str),
                        old_es,
                        new_es,
                        opts,
                        budget,
                    )?;
                }
                return Ok(());
            }
            delete_nodes_rev(session, &nodes)?;
            return add_to_session(session, segs, full_path, value, opts, budget);
        }
        PatchPlan::ReconcileObject => {
            if let DiffValue::Object(new_es) = value
                && let DiffValue::Object(ref old_es) =
                    read_session_value_at(session, segs, full_path, opts.max_depth)?
            {
                return reconcile_object_entries(
                    session, segs, full_path, old_es, new_es, opts, budget,
                );
            }
        }
        PatchPlan::DeleteNodes { nodes, then_add } => {
            delete_nodes_rev(session, &nodes)?;
            if then_add {
                return add_to_session(session, segs, full_path, value, opts, budget);
            }
        }
        PatchPlan::ReplaceRaw { target, raw } => {
            if !matches!(value, DiffValue::Array(_)) {
                delete_extra_siblings(session, target_nid, last)?;
            }
            return session
                .replace_raw(node_target(target)?, &raw)
                .map_err(Into::into);
        }
        _ => {}
    }
    if !matches!(value, DiffValue::Array(_)) {
        delete_extra_siblings(session, target_nid, last)?;
    }
    session.set(EditTarget::Path(steps), spec)?;
    Ok(())
}

fn add_to_session(
    session: &mut EditSession,
    segs: &[String],
    full_path: &str,
    value: &DiffValue,
    opts: &PatchOptions,
    budget: &mut usize,
) -> Result<(), PatchError> {
    if try_plan_leaf(session, segs, full_path, Some((value, false)))? {
        return Ok(());
    }
    let Some((last, parent_segs)) = segs.split_last() else {
        return session
            .set(EditTarget::Path(&[]), value.to_value_spec()?)
            .map_err(Into::into);
    };
    let (parent_steps, parent_nid) = resolve_cst_steps(session, parent_segs, full_path)?;
    let driver = driver_for_format(session.format())?;
    let (spec, p_last) = (value.to_value_spec()?, parent_steps.last().copied());
    if let PatchPlan::ReconcileAot { nodes } =
        driver.plan_patch(session.tree(), parent_nid, PatchReq::Add { last: p_last })?
    {
        let mut old_val = read_session_value_at(session, parent_segs, full_path, opts.max_depth)?;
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
        delete_nodes_rev(session, &nodes)?;
        return add_to_session(session, parent_segs, full_path, &new_arr, opts, budget);
    }
    if driver.is_array_container(session.tree(), parent_nid, p_last, Some(last)) {
        let pos = if last == "-" {
            Position::Last
        } else {
            Position::At(parse_arr_idx(last, full_path)?)
        };
        session
            .insert(EditTarget::Path(&parent_steps), pos, InsertSpec::Item(spec))
            .map_err(|e| match e {
                EditError::NotFound => oob(full_path),
                other => PatchError::CstEdit(other),
            })?;
        return Ok(());
    }
    if !driver.is_mutable_map_container(session.tree(), parent_nid) {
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
        return replace_target(session, segs, &full, nid, full_path, value, opts, budget);
    }
    session.insert(
        EditTarget::Path(&parent_steps),
        Position::Last,
        InsertSpec::Member {
            key: last.clone(),
            value: spec,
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
    if !try_plan_leaf(session, segs, full_path, None)? {
        let (full_steps, target_nid) = resolve_cst_steps(session, segs, full_path)?;
        delete_extra_siblings(session, target_nid, full_steps.last().copied())?;
        session.delete(EditTarget::Path(&full_steps))?;
    }
    Ok(())
}

fn check_cst_move_depth(
    session: &mut EditSession,
    src_nid: NodeId,
    from_segs: &[String],
    from: &str,
    base_depth: usize,
    max_depth: usize,
) -> Result<(), PatchError> {
    let fallback = {
        let (t, mut stack) = (session.tree(), vec![(src_nid, base_depth)]);
        let mut fb = false;
        'walk: while let Some((nid, depth)) = stack.pop() {
            if depth > max_depth {
                return Err(PatchError::DepthExceeded);
            }
            match t.kind_of(nid) {
                Some(SyntaxKind::YAML_ALIAS | SyntaxKind::YAML_MERGE_KEY) => {
                    fb = true;
                    break;
                }
                Some(k) if k.is_collection() => {
                    for child in t.children_of(nid).iter().filter_map(|c| c.as_node()) {
                        let vn = match t.kind_of(child) {
                            Some(SyntaxKind::YAML_MERGE_KEY) => {
                                fb = true;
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
                            None if depth + 1 > max_depth => {
                                return Err(PatchError::DepthExceeded);
                            }
                            None => {}
                        }
                    }
                }
                _ => {}
            }
        }
        fb
    };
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
    budget: &mut usize,
) -> Result<(), PatchError> {
    let (from_segs, to_segs) = (decode_pointer(from)?, decode_pointer(path)?);
    check_move_target(&from_segs, &to_segs, path)?;
    let driver = driver_for_format(session.format())?;
    let virtual_leaf = from_segs
        .iter()
        .chain(to_segs.iter())
        .any(|s| driver.is_virtual_leaf_seg(s));
    if from_segs == to_segs {
        return if virtual_leaf {
            read_session_value_at(session, &from_segs, from, opts.max_depth).map(|_| ())
        } else {
            resolve_cst_steps(session, &from_segs, from).map(|_| ())
        };
    }
    if !virtual_leaf && try_cst_move(session, &from_segs, &to_segs, from, path, opts.max_depth)? {
        return Ok(());
    }
    let val = read_session_value_at(session, &from_segs, from, opts.max_depth)?;
    charge_subtree(&val, to_segs.len(), opts.max_depth, &mut { usize::MAX })?;
    remove_from_session(session, &from_segs, from)?;
    add_to_session(session, &to_segs, path, &val, opts, budget)
}

#[cfg(all(test, feature = "fmt-json"))]
mod tests {
    use super::*;

    #[test]
    fn patch_session_local_test_copy_and_single_op_atomicity() {
        let n = if cfg!(miri) { 16 } else { 200 };
        let mut raw = String::from("{");
        for i in 0..n {
            if i > 0 {
                raw.push(',');
            }
            raw.push_str(&alloc::format!("\"k{i}\":{i}"));
        }
        raw.push('}');
        let mut sess = EditSession::parse(raw.as_bytes(), FormatId::Json).unwrap();
        let mut ops = Vec::with_capacity(n + 2);
        for i in 0..n {
            ops.push(DiffOp::Test {
                path: alloc::format!("/k{i}"),
                value: DiffValue::Int(i as i64),
            });
        }
        ops.push(DiffOp::Copy {
            from: String::from("/k0"),
            path: String::from("/copied"),
        });
        apply_patch_to_session(&mut sess, &ops).unwrap();
        let out = sess.commit(EditOptions::default()).unwrap().bytes;
        assert!(core::str::from_utf8(&out).unwrap().contains("\"copied\":0"));

        // Single failing op leaves session untouched without snapshot clone.
        let mut s2 = EditSession::parse(br#"{"a": 1}"#, FormatId::Json).unwrap();
        assert!(
            apply_patch_to_session(
                &mut s2,
                &[DiffOp::Replace {
                    path: String::from("/a"),
                    old_value: None,
                    value: DiffValue::Float(f64::NAN),
                }]
            )
            .is_err()
        );
        assert_eq!(
            s2.commit(EditOptions::default()).unwrap().bytes,
            br#"{"a": 1}"#
        );
    }
}
