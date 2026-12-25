//! Atomic RFC 6902 / [`DiffOp`](crate::ops::diff::DiffOp) patch application for semantic values
//! and lossless CST [`EditSession`](crate::ops::edit::EditSession)s (`no_std + alloc`,
//! `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::model::cst::SyntaxKind;
use crate::model::cst::driver::{FactEdit, FactSelector, InsertSpec, Position};
use crate::model::cst::tree::NodeId;
use crate::ops::diff::{
    DiffOp, DiffValue, PatchError, decode_pointer, encode_pointer, parse_rfc6901_index,
};
use crate::ops::edit::{CommitResult, EditOptions, EditSession, EditStep, EditTarget, FormatId};

/// Applies `ops` atomically (all-or-nothing) to `base`, returning the patched [`DiffValue`].
pub fn apply_patch_value(base: &DiffValue, ops: &[DiffOp]) -> Result<DiffValue, PatchError> {
    let mut doc = base.clone();
    for op in ops {
        apply_op_value(&mut doc, op)?;
    }
    Ok(doc)
}

/// Applies `ops` atomically (all-or-nothing) to a
/// [`ScalarValue`](crate::model::columnar::ScalarValue), returning the patched value.
#[cfg(feature = "__columnar")]
pub fn apply_patch_scalar(
    base: &crate::model::columnar::ScalarValue,
    ops: &[DiffOp],
) -> Result<crate::model::columnar::ScalarValue, PatchError> {
    let base_val = DiffValue::from_scalar(base);
    let patched = apply_patch_value(&base_val, ops)?;
    Ok(patched.to_scalar())
}

/// Applies `ops` atomically onto a live lossless CST [`EditSession`], preserving comments,
/// formatting, key order, and untargeted bytes across JSON/JSONC/JSON5, YAML, and XML.
///
/// If any operation fails, `session` is rolled back to its exact pre-call state.
pub fn apply_patch_to_session(session: &mut EditSession, ops: &[DiffOp]) -> Result<(), PatchError> {
    if ops.is_empty() {
        return Ok(());
    }
    let snapshot = session.clone();
    for op in ops {
        if let Err(err) = apply_op_session(session, op) {
            *session = snapshot;
            return Err(err);
        }
    }
    Ok(())
}

/// Parses `src` in `format`, applies `ops` losslessly via [`EditSession`], and commits the
/// byte-preserving result.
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

// ============================================================================
// Semantic DiffValue RFC 6902 application
// ============================================================================

fn apply_op_value(doc: &mut DiffValue, op: &DiffOp) -> Result<(), PatchError> {
    match op {
        DiffOp::Add { path, value } => {
            let segs = decode_pointer(path)?;
            add_at_value(doc, &segs, path, value.clone())
        }
        DiffOp::Remove { path } => {
            let segs = decode_pointer(path)?;
            let _ = remove_at_value(doc, &segs, path)?;
            Ok(())
        }
        DiffOp::Replace { path, value, .. } => {
            let segs = decode_pointer(path)?;
            replace_at_value(doc, &segs, path, value.clone())
        }
        DiffOp::Move { from, path } => {
            let from_segs = decode_pointer(from)?;
            let to_segs = decode_pointer(path)?;
            if to_segs.len() > from_segs.len() && to_segs[..from_segs.len()] == from_segs[..] {
                return Err(PatchError::InvalidTarget {
                    path: path.clone(),
                    reason: "cannot move a value into its own descendant",
                });
            }
            if from_segs == to_segs {
                let _ = get_at_value(doc, &from_segs, from)?;
                return Ok(());
            }
            let moved = remove_at_value(doc, &from_segs, from)?;
            add_at_value(doc, &to_segs, path, moved)
        }
        DiffOp::Copy { from, path } => {
            let from_segs = decode_pointer(from)?;
            let to_segs = decode_pointer(path)?;
            let cloned = get_at_value(doc, &from_segs, from)?.clone();
            add_at_value(doc, &to_segs, path, cloned)
        }
        DiffOp::Test { path, value } => {
            let segs = decode_pointer(path)?;
            let actual = get_at_value(doc, &segs, path)?;
            if actual.semantically_eq(value) {
                Ok(())
            } else {
                Err(PatchError::TestFailed { path: path.clone() })
            }
        }
    }
}

fn get_at_value<'a>(
    doc: &'a DiffValue,
    segs: &[String],
    full_path: &str,
) -> Result<&'a DiffValue, PatchError> {
    let mut cur = doc;
    for seg in segs {
        cur = match cur {
            DiffValue::Object(entries) => entries
                .iter()
                .rev()
                .find(|(k, _)| k == seg)
                .map(|(_, v)| v)
                .ok_or_else(|| PatchError::NotFound {
                    path: String::from(full_path),
                })?,
            DiffValue::Array(items) => {
                let idx = parse_rfc6901_index(seg).ok_or_else(|| PatchError::IndexOutOfBounds {
                    path: String::from(full_path),
                })?;
                items.get(idx).ok_or_else(|| PatchError::IndexOutOfBounds {
                    path: String::from(full_path),
                })?
            }
            _ => {
                return Err(PatchError::NotFound {
                    path: String::from(full_path),
                });
            }
        };
    }
    Ok(cur)
}

fn get_parent_mut<'a>(
    doc: &'a mut DiffValue,
    parent_segs: &[String],
    full_path: &str,
) -> Result<&'a mut DiffValue, PatchError> {
    let mut cur = doc;
    for seg in parent_segs {
        cur = match cur {
            DiffValue::Object(entries) => entries
                .iter_mut()
                .rev()
                .find(|(k, _)| k == seg)
                .map(|(_, v)| v)
                .ok_or_else(|| PatchError::NotFound {
                    path: String::from(full_path),
                })?,
            DiffValue::Array(items) => {
                let idx = parse_rfc6901_index(seg).ok_or_else(|| PatchError::IndexOutOfBounds {
                    path: String::from(full_path),
                })?;
                items
                    .get_mut(idx)
                    .ok_or_else(|| PatchError::IndexOutOfBounds {
                        path: String::from(full_path),
                    })?
            }
            _ => {
                return Err(PatchError::NotFound {
                    path: String::from(full_path),
                });
            }
        };
    }
    Ok(cur)
}

fn add_at_value(
    doc: &mut DiffValue,
    segs: &[String],
    full_path: &str,
    value: DiffValue,
) -> Result<(), PatchError> {
    let Some((last, parent_segs)) = segs.split_last() else {
        *doc = value;
        return Ok(());
    };
    let parent = get_parent_mut(doc, parent_segs, full_path)?;
    match parent {
        DiffValue::Object(entries) => {
            if let Some((_, existing)) = entries.iter_mut().rev().find(|(k, _)| k == last) {
                *existing = value;
            } else {
                entries.push((last.clone(), value));
            }
            Ok(())
        }
        DiffValue::Array(items) => {
            if last == "-" {
                items.push(value);
                return Ok(());
            }
            let idx = parse_rfc6901_index(last).ok_or_else(|| PatchError::IndexOutOfBounds {
                path: String::from(full_path),
            })?;
            if idx > items.len() {
                return Err(PatchError::IndexOutOfBounds {
                    path: String::from(full_path),
                });
            }
            items.insert(idx, value);
            Ok(())
        }
        _ => Err(PatchError::InvalidTarget {
            path: String::from(full_path),
            reason: "parent is not an object or array",
        }),
    }
}

fn remove_at_value(
    doc: &mut DiffValue,
    segs: &[String],
    full_path: &str,
) -> Result<DiffValue, PatchError> {
    let Some((last, parent_segs)) = segs.split_last() else {
        return Err(PatchError::InvalidTarget {
            path: String::from(full_path),
            reason: "cannot remove document root",
        });
    };
    let parent = get_parent_mut(doc, parent_segs, full_path)?;
    match parent {
        DiffValue::Object(entries) => {
            let pos = entries
                .iter()
                .rposition(|(k, _)| k == last)
                .ok_or_else(|| PatchError::NotFound {
                    path: String::from(full_path),
                })?;
            Ok(entries.remove(pos).1)
        }
        DiffValue::Array(items) => {
            let idx = parse_rfc6901_index(last).ok_or_else(|| PatchError::IndexOutOfBounds {
                path: String::from(full_path),
            })?;
            if idx >= items.len() {
                return Err(PatchError::IndexOutOfBounds {
                    path: String::from(full_path),
                });
            }
            Ok(items.remove(idx))
        }
        _ => Err(PatchError::NotFound {
            path: String::from(full_path),
        }),
    }
}

fn replace_at_value(
    doc: &mut DiffValue,
    segs: &[String],
    full_path: &str,
    value: DiffValue,
) -> Result<(), PatchError> {
    let Some((last, parent_segs)) = segs.split_last() else {
        *doc = value;
        return Ok(());
    };
    let parent = get_parent_mut(doc, parent_segs, full_path)?;
    match parent {
        DiffValue::Object(entries) => {
            let (_, existing) = entries
                .iter_mut()
                .rev()
                .find(|(k, _)| k == last)
                .ok_or_else(|| PatchError::NotFound {
                    path: String::from(full_path),
                })?;
            *existing = value;
            Ok(())
        }
        DiffValue::Array(items) => {
            let idx = parse_rfc6901_index(last).ok_or_else(|| PatchError::IndexOutOfBounds {
                path: String::from(full_path),
            })?;
            let slot = items
                .get_mut(idx)
                .ok_or_else(|| PatchError::IndexOutOfBounds {
                    path: String::from(full_path),
                })?;
            *slot = value;
            Ok(())
        }
        _ => Err(PatchError::NotFound {
            path: String::from(full_path),
        }),
    }
}

// ============================================================================
// Lossless CST EditSession lowering
// ============================================================================

#[derive(Debug, Clone)]
enum OwnedStep {
    Key(String),
    Index(usize),
    Attr(String),
}

fn as_edit_steps(steps: &[OwnedStep]) -> Vec<EditStep<'_>> {
    steps
        .iter()
        .map(|s| match s {
            OwnedStep::Key(k) => EditStep::Key(k.as_str()),
            OwnedStep::Index(i) => EditStep::Index(*i),
            OwnedStep::Attr(a) => EditStep::Attr(a.as_str()),
        })
        .collect()
}

/// Resolves `segs` step-by-step against the live CST so numeric segments become `EditStep::Index`
/// on sequences/arrays (and repeated XML elements) and `EditStep::Key` on objects/mappings.
fn resolve_cst_steps(
    session: &mut EditSession,
    segs: &[String],
    full_path: &str,
) -> Result<(Vec<OwnedStep>, NodeId), PatchError> {
    let mut steps: Vec<OwnedStep> = Vec::with_capacity(segs.len());
    let mut cur_nid = session
        .resolve(EditTarget::Path(&[]))?
        .as_node()
        .ok_or_else(|| PatchError::InvalidTarget {
            path: String::from(full_path),
            reason: "document root is not a CST branch node",
        })?;

    for seg in segs {
        let kind = session.tree().kind_of(cur_nid);
        let step = match kind {
            Some(SyntaxKind::ARRAY | SyntaxKind::SEQUENCE) => {
                let idx = parse_rfc6901_index(seg).ok_or_else(|| PatchError::IndexOutOfBounds {
                    path: String::from(full_path),
                })?;
                OwnedStep::Index(idx)
            }
            Some(SyntaxKind::XML_ELEMENT) => {
                if let Some(attr) = seg.strip_prefix('@') {
                    OwnedStep::Attr(String::from(attr))
                } else if let Some(idx) = parse_rfc6901_index(seg) {
                    // Try repeated-element index first, falling back to element name if not repeated.
                    let mut probe = as_edit_steps(&steps);
                    probe.push(EditStep::Index(idx));
                    if session.resolve(EditTarget::Path(&probe)).is_ok() {
                        OwnedStep::Index(idx)
                    } else {
                        OwnedStep::Key(seg.clone())
                    }
                } else {
                    OwnedStep::Key(seg.clone())
                }
            }
            _ => OwnedStep::Key(seg.clone()),
        };
        steps.push(step);
        let borrowed = as_edit_steps(&steps);
        cur_nid = session
            .resolve(EditTarget::Path(&borrowed))
            .map_err(|e| match e {
                crate::model::cst::layout::EditError::NotFound => PatchError::NotFound {
                    path: String::from(full_path),
                },
                other => PatchError::CstEdit(other),
            })?
            .as_node()
            .ok_or_else(|| PatchError::InvalidTarget {
                path: String::from(full_path),
                reason: "resolved CST target is not a branch node",
            })?;
    }

    Ok((steps, cur_nid))
}

fn apply_op_session(session: &mut EditSession, op: &DiffOp) -> Result<(), PatchError> {
    match op {
        DiffOp::Add { path, value } => {
            let segs = decode_pointer(path)?;
            add_to_session(session, &segs, path, value)
        }
        DiffOp::Remove { path } => {
            let segs = decode_pointer(path)?;
            remove_from_session(session, &segs, path)
        }
        DiffOp::Replace { path, value, .. } => {
            let segs = decode_pointer(path)?;
            replace_in_session(session, &segs, path, value)
        }
        DiffOp::Move { from, path } => move_in_session(session, from, path),
        DiffOp::Copy { from, path } => {
            let from_segs = decode_pointer(from)?;
            let to_segs = decode_pointer(path)?;
            let val = read_session_value_at(session, &from_segs, from)?;
            add_to_session(session, &to_segs, path, &val)
        }
        DiffOp::Test { path, value } => {
            let segs = decode_pointer(path)?;
            let actual = read_session_value_at(session, &segs, path)?;
            if actual.semantically_eq(value) {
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
) -> Result<DiffValue, PatchError> {
    let (tape, _, _) = session.project_tape()?;
    if tape.nodes().is_empty() {
        return Err(PatchError::NotFound {
            path: String::from(full_path),
        });
    }
    let root = DiffValue::from_tape(&tape, 0);
    get_at_value(&root, segs, full_path).cloned()
}

fn value_as_xml_attr_string(value: &DiffValue) -> Result<String, PatchError> {
    match value {
        DiffValue::String(s) => Ok(s.clone()),
        DiffValue::Int(i) => Ok(alloc::format!("{i}")),
        DiffValue::UInt(u) => Ok(alloc::format!("{u}")),
        DiffValue::Float(f) if f.is_finite() => Ok(alloc::format!("{f}")),
        DiffValue::Bool(b) => Ok(String::from(if *b { "true" } else { "false" })),
        DiffValue::Null => Ok(String::new()),
        _ => Err(PatchError::UnspellableValue(
            "XML attribute value must be a scalar",
        )),
    }
}

fn add_to_session(
    session: &mut EditSession,
    segs: &[String],
    full_path: &str,
    value: &DiffValue,
) -> Result<(), PatchError> {
    let Some((last, parent_segs)) = segs.split_last() else {
        let spec = value.to_value_spec()?;
        session.set(EditTarget::Path(&[]), spec)?;
        return Ok(());
    };

    let (parent_steps, parent_nid) = resolve_cst_steps(session, parent_segs, full_path)?;
    let parent_kind = session.tree().kind_of(parent_nid);
    let borrowed_parent = as_edit_steps(&parent_steps);

    match parent_kind {
        Some(SyntaxKind::OBJECT | SyntaxKind::MAPPING) => {
            let mut full_steps = parent_steps.clone();
            full_steps.push(OwnedStep::Key(last.clone()));
            let borrowed_full = as_edit_steps(&full_steps);
            let spec = value.to_value_spec()?;
            if session.resolve(EditTarget::Path(&borrowed_full)).is_ok() {
                session.set(EditTarget::Path(&borrowed_full), spec)?;
            } else {
                let _ = session.insert(
                    EditTarget::Path(&borrowed_parent),
                    Position::Last,
                    InsertSpec::Member {
                        key: last.clone(),
                        value: spec,
                    },
                )?;
            }
            Ok(())
        }
        Some(SyntaxKind::ARRAY | SyntaxKind::SEQUENCE) => {
            let pos = if last == "-" {
                Position::Last
            } else {
                let idx =
                    parse_rfc6901_index(last).ok_or_else(|| PatchError::IndexOutOfBounds {
                        path: String::from(full_path),
                    })?;
                Position::At(idx)
            };
            let spec = value.to_value_spec()?;
            let _ = session
                .insert(
                    EditTarget::Path(&borrowed_parent),
                    pos,
                    InsertSpec::Item(spec),
                )
                .map_err(|e| match e {
                    crate::model::cst::layout::EditError::NotFound => {
                        PatchError::IndexOutOfBounds {
                            path: String::from(full_path),
                        }
                    }
                    other => PatchError::CstEdit(other),
                })?;
            Ok(())
        }
        Some(SyntaxKind::XML_ELEMENT) => {
            if let Some(attr) = last.strip_prefix('@') {
                let attr_val = value_as_xml_attr_string(value)?;
                session.set_fact(
                    EditTarget::Path(&borrowed_parent),
                    FactEdit::XmlAttr {
                        name: String::from(attr),
                        value: attr_val,
                    },
                )?;
                return Ok(());
            }
            if last == "#text" {
                let spec = value.to_value_spec()?;
                session.set(EditTarget::Path(&borrowed_parent), spec)?;
                return Ok(());
            }
            if last == "-" || parse_rfc6901_index(last).is_some() {
                let pos = if last == "-" {
                    Position::Last
                } else {
                    Position::At(parse_rfc6901_index(last).unwrap())
                };
                let spec = value.to_value_spec()?;
                let _ = session.insert(
                    EditTarget::Path(&borrowed_parent),
                    pos,
                    InsertSpec::Item(spec),
                )?;
                return Ok(());
            }
            let mut full_steps = parent_steps.clone();
            full_steps.push(OwnedStep::Key(last.clone()));
            let borrowed_full = as_edit_steps(&full_steps);
            let spec = value.to_value_spec()?;
            if session.resolve(EditTarget::Path(&borrowed_full)).is_ok() {
                session.set(EditTarget::Path(&borrowed_full), spec)?;
            } else {
                let _ = session.insert(
                    EditTarget::Path(&borrowed_parent),
                    Position::Last,
                    InsertSpec::Member {
                        key: last.clone(),
                        value: spec,
                    },
                )?;
            }
            Ok(())
        }
        _ => Err(PatchError::InvalidTarget {
            path: String::from(full_path),
            reason: "parent CST node is not a mutable container",
        }),
    }
}

fn remove_from_session(
    session: &mut EditSession,
    segs: &[String],
    full_path: &str,
) -> Result<(), PatchError> {
    let Some((last, parent_segs)) = segs.split_last() else {
        return Err(PatchError::InvalidTarget {
            path: String::from(full_path),
            reason: "cannot remove document root",
        });
    };

    if let Some(attr) = last.strip_prefix('@') {
        let (parent_steps, parent_nid) = resolve_cst_steps(session, parent_segs, full_path)?;
        if session.tree().kind_of(parent_nid) == Some(SyntaxKind::XML_ELEMENT) {
            let borrowed_parent = as_edit_steps(&parent_steps);
            session.delete_fact(
                EditTarget::Path(&borrowed_parent),
                FactSelector::XmlAttr(String::from(attr)),
            )?;
            return Ok(());
        }
    }

    let (full_steps, _) = resolve_cst_steps(session, segs, full_path)?;
    let borrowed = as_edit_steps(&full_steps);
    session.delete(EditTarget::Path(&borrowed))?;
    Ok(())
}

fn replace_in_session(
    session: &mut EditSession,
    segs: &[String],
    full_path: &str,
    value: &DiffValue,
) -> Result<(), PatchError> {
    if let Some((last, parent_segs)) = segs.split_last() {
        if last == "#text" {
            let (parent_steps, parent_nid) = resolve_cst_steps(session, parent_segs, full_path)?;
            if session.tree().kind_of(parent_nid) == Some(SyntaxKind::XML_ELEMENT) {
                let borrowed_parent = as_edit_steps(&parent_steps);
                let spec = value.to_value_spec()?;
                session.set(EditTarget::Path(&borrowed_parent), spec)?;
                return Ok(());
            }
        }
        if let Some(attr) = last.strip_prefix('@') {
            let (parent_steps, parent_nid) = resolve_cst_steps(session, parent_segs, full_path)?;
            if session.tree().kind_of(parent_nid) == Some(SyntaxKind::XML_ELEMENT) {
                let borrowed_parent = as_edit_steps(&parent_steps);
                let attr_val = value_as_xml_attr_string(value)?;
                session.set_fact(
                    EditTarget::Path(&borrowed_parent),
                    FactEdit::XmlAttr {
                        name: String::from(attr),
                        value: attr_val,
                    },
                )?;
                return Ok(());
            }
        }
    }

    let (full_steps, _) = resolve_cst_steps(session, segs, full_path)?;
    let borrowed = as_edit_steps(&full_steps);
    let spec = value.to_value_spec()?;
    session.set(EditTarget::Path(&borrowed), spec)?;
    Ok(())
}

fn move_in_session(session: &mut EditSession, from: &str, path: &str) -> Result<(), PatchError> {
    let from_segs = decode_pointer(from)?;
    let to_segs = decode_pointer(path)?;
    if to_segs.len() > from_segs.len() && to_segs[..from_segs.len()] == from_segs[..] {
        return Err(PatchError::InvalidTarget {
            path: String::from(path),
            reason: "cannot move a value into its own descendant",
        });
    }
    if from_segs == to_segs {
        let _ = resolve_cst_steps(session, &from_segs, from)?;
        return Ok(());
    }

    // Try native lossless `EditSession::move_node` first when moving within/between arrays or
    // between objects with the same key (preserves comments and formatting verbatim!).
    if let (Some((src_last, src_parent)), Some((dst_last, dst_parent))) =
        (from_segs.split_last(), to_segs.split_last())
    {
        let (src_steps, _) = resolve_cst_steps(session, &from_segs, from)?;
        let (dst_parent_steps, dst_parent_nid) = resolve_cst_steps(session, dst_parent, path)?;
        let dst_kind = session.tree().kind_of(dst_parent_nid);

        let (src_parent_steps, src_parent_nid) = resolve_cst_steps(session, src_parent, from)?;
        let src_kind = session.tree().kind_of(src_parent_nid);

        // Same-object key rename (preserves comments, formatting, and member position!).
        if src_parent == dst_parent
            && matches!(src_kind, Some(SyntaxKind::OBJECT | SyntaxKind::MAPPING))
        {
            let mut dst_full = dst_parent_steps.clone();
            dst_full.push(OwnedStep::Key(dst_last.clone()));
            let borrowed_dst_full = as_edit_steps(&dst_full);
            if session
                .resolve(EditTarget::Path(&borrowed_dst_full))
                .is_ok()
            {
                session.delete(EditTarget::Path(&borrowed_dst_full))?;
            }
            let borrowed_src = as_edit_steps(&src_steps);
            session.rename(EditTarget::Path(&borrowed_src), dst_last)?;
            return Ok(());
        }

        // Array-to-array move via native `move_node` (preserves item comments verbatim!).
        if matches!(src_kind, Some(SyntaxKind::ARRAY | SyntaxKind::SEQUENCE))
            && matches!(dst_kind, Some(SyntaxKind::ARRAY | SyntaxKind::SEQUENCE))
        {
            let pos = if dst_last == "-" {
                Position::Last
            } else {
                let mut idx =
                    parse_rfc6901_index(dst_last).ok_or_else(|| PatchError::IndexOutOfBounds {
                        path: String::from(path),
                    })?;
                // RFC 6902 `move` removes `from` BEFORE inserting at `path`. When moving within
                // the same array to a higher index `to_idx > from_idx`, `EditSession::move_node`'s
                // `Position::At(i)` refers to pre-removal slots, so bump by 1.
                if src_parent == dst_parent
                    && let Some(from_idx) = parse_rfc6901_index(src_last)
                    && idx > from_idx
                {
                    idx += 1;
                }
                Position::At(idx)
            };
            let borrowed_src = as_edit_steps(&src_steps);
            let borrowed_dst = as_edit_steps(&dst_parent_steps);
            if session
                .move_node(
                    EditTarget::Path(&borrowed_src),
                    EditTarget::Path(&borrowed_dst),
                    pos,
                )
                .is_ok()
            {
                return Ok(());
            }
        }

        // Cross-object move with identical key name when destination key does not yet exist.
        if matches!(src_kind, Some(SyntaxKind::OBJECT | SyntaxKind::MAPPING))
            && matches!(dst_kind, Some(SyntaxKind::OBJECT | SyntaxKind::MAPPING))
            && src_last == dst_last
        {
            let mut dst_full = dst_parent_steps.clone();
            dst_full.push(OwnedStep::Key(dst_last.clone()));
            let borrowed_dst_full = as_edit_steps(&dst_full);
            if session
                .resolve(EditTarget::Path(&borrowed_dst_full))
                .is_err()
            {
                let borrowed_src = as_edit_steps(&src_steps);
                let borrowed_dst = as_edit_steps(&dst_parent_steps);
                if session
                    .move_node(
                        EditTarget::Path(&borrowed_src),
                        EditTarget::Path(&borrowed_dst),
                        Position::Last,
                    )
                    .is_ok()
                {
                    return Ok(());
                }
            }
        }
        let _ = src_parent_steps;
    }

    // Fallback: extract value at `from`, delete `from`, insert at `path`.
    let val = read_session_value_at(session, &from_segs, from)?;
    let _ = encode_pointer(&from_segs);
    remove_from_session(session, &from_segs, from)?;
    add_to_session(session, &to_segs, path, &val)
}
