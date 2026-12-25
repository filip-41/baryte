//! Post-commit verifier enforcing lossless round-trip, clean idempotence, byte-preserving
//! minimal edits, and exact semantic tape equivalence when `EditOptions::verify` is enabled.

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

use crate::model::cst::FormatId;
use crate::model::cst::editor::apply_edits;
use crate::model::cst::helpers::{canonical_decimal, next_tape_sibling};
use crate::model::cst::layout::EditError;
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::CstTree;
use crate::model::{NodeKind, NodeRole, TreeTape};
use crate::ops::edit::{CommitResult, driver_for_format};

/// Verifies post-commit round-trip, clean idempotence, byte-preserving edits, and exact semantic
/// tape equivalence on `result`.
pub fn verify_commit(
    tree: &CstTree,
    effective_format: FormatId,
    result: &CommitResult,
    cross_spec: bool,
) -> Result<(), EditError> {
    let (src_len, mut prev_end) = (tree.source().len(), 0usize);
    for edit in &result.edits {
        if edit.start > edit.end || edit.end > src_len || edit.start < prev_end {
            return Err(EditError::InvalidResult);
        }
        prev_end = edit.end;
    }
    if apply_edits(tree.source().as_bytes(), &result.edits) != result.bytes {
        return Err(EditError::InvalidResult);
    }

    let eff_driver = driver_for_format(effective_format).map_err(|_| EditError::InvalidResult)?;
    let src_driver = driver_for_format(tree.format()).map_err(|_| EditError::InvalidResult)?;
    eff_driver.validate_bytes(&result.bytes)?;

    let src = SourceBuf::from_utf8(result.bytes.clone()).map_err(|_| EditError::InvalidResult)?;
    let reparsed = eff_driver
        .parse(src)
        .map_err(|_| EditError::InvalidResult)?;
    if reparsed.render() != result.bytes
        || !reparsed.is_clean()
        || !reparsed.render_edits().is_empty()
    {
        return Err(EditError::InvalidResult);
    }
    let (reparsed_tape, _, _) = eff_driver
        .project_tape(&reparsed)
        .map_err(|_| EditError::InvalidResult)?;
    let (edited_tape, _, _) = src_driver
        .project_tape(tree)
        .map_err(|_| EditError::InvalidResult)?;
    let is_json_target = matches!(
        effective_format,
        FormatId::Json | FormatId::Jsonc | FormatId::Json5
    );
    #[cfg(feature = "fmt-xml")]
    if cross_spec && tree.format() == FormatId::Xml && is_json_target {
        let expected_json = crate::formats::xml::cst::xml_tape_to_json_bytes(&edited_tape)
            .map_err(|_| EditError::InvalidResult)?;
        let exp_tree = eff_driver
            .parse(SourceBuf::from_utf8(expected_json).map_err(|_| EditError::InvalidResult)?)
            .map_err(|_| EditError::InvalidResult)?;
        let (exp_tape, _, _) = eff_driver
            .project_tape(&exp_tree)
            .map_err(|_| EditError::InvalidResult)?;
        return tapes_semantically_equal_mode(&exp_tape, &reparsed_tape, true)
            .then_some(())
            .ok_or(EditError::InvalidResult);
    }
    tapes_semantically_equal_mode(&edited_tape, &reparsed_tape, cross_spec && is_json_target)
        .then_some(())
        .ok_or(EditError::InvalidResult)
}

/// Iteratively compares two projected [`TreeTape`]s for semantic equality.
#[must_use]
pub fn tapes_semantically_equal(a: &TreeTape<'_>, b: &TreeTape<'_>) -> bool {
    tapes_semantically_equal_mode(a, b, false)
}

fn tapes_semantically_equal_mode(
    a: &TreeTape<'_>,
    b: &TreeTape<'_>,
    allow_key_coercion: bool,
) -> bool {
    if a.nodes().is_empty() || b.nodes().is_empty() {
        return a.nodes().is_empty() && b.nodes().is_empty();
    }
    let (mut stack, mut buf_a, mut buf_b) = (vec![(0usize, 0usize)], Vec::new(), Vec::new());
    while let Some((ia, ib)) = stack.pop() {
        let (Some(&na), Some(&nb)) = (a.nodes().get(ia), b.nodes().get(ib)) else {
            return false;
        };
        let (Some(ka), Some(kb)) = (na.kind(), nb.kind()) else {
            return false;
        };
        if na.role() != nb.role() {
            return false;
        }
        match (ka, kb) {
            (NodeKind::Null, NodeKind::Null)
            | (NodeKind::True, NodeKind::True)
            | (NodeKind::False, NodeKind::False) => {}
            (NodeKind::String, NodeKind::String) => {
                if !matches!(a.decode_string(na, &mut buf_a), Some(Ok(())))
                    || !matches!(b.decode_string(nb, &mut buf_b), Some(Ok(())))
                    || buf_a != buf_b
                {
                    return false;
                }
            }
            (NodeKind::Number, NodeKind::Number) => {
                let Some((ra, rb)) = a.raw_bytes(na).zip(b.raw_bytes(nb)) else {
                    return false;
                };
                if ra != rb
                    && !matches!((canonical_decimal(ra), canonical_decimal(rb)), (Some(ca), Some(cb)) if ca == cb)
                {
                    return false;
                }
            }
            (NodeKind::Float, NodeKind::Float) => {
                let (fa, fb) = (f64::from_bits(na.lo()), f64::from_bits(nb.lo()));
                if !(fa == fb || (fa.is_nan() && fb.is_nan())) {
                    return false;
                }
            }
            (NodeKind::Attr, NodeKind::Attr)
            | (NodeKind::Text, NodeKind::Text)
            | (NodeKind::Comment, NodeKind::Comment)
            | (NodeKind::Pi, NodeKind::Pi)
            | (NodeKind::Doctype, NodeKind::Doctype) => {
                if a.raw_bytes(na)
                    .zip(b.raw_bytes(nb))
                    .is_none_or(|(ra, rb)| ra != rb)
                {
                    return false;
                }
            }
            (NodeKind::Document, NodeKind::Document)
            | (NodeKind::Element, NodeKind::Element)
            | (NodeKind::Array, NodeKind::Array)
            | (NodeKind::Object, NodeKind::Object) => {
                let Some((la, lb)) = a.container_len(ia as u32).zip(b.container_len(ib as u32))
                else {
                    return false;
                };
                if la != lb {
                    return false;
                }
                let (mut ca, mut cb) = if ka == NodeKind::Element {
                    stack.push((ia + 1, ib + 1));
                    (ia + 2, ib + 2)
                } else {
                    (ia + 1, ib + 1)
                };
                for _ in 0..la {
                    let a_key = a.nodes().get(ca).and_then(|n| n.role()) == Some(NodeRole::Key);
                    let b_key = b.nodes().get(cb).and_then(|n| n.role()) == Some(NodeRole::Key);
                    if a_key != b_key {
                        return false;
                    }
                    if a_key {
                        stack.push((ca, cb));
                        (ca, cb) = (ca + 1, cb + 1);
                    }
                    stack.push((ca, cb));
                    (ca, cb) = (next_tape_sibling(a, ca), next_tape_sibling(b, cb));
                }
            }
            (
                NodeKind::Number | NodeKind::True | NodeKind::False | NodeKind::Null,
                NodeKind::String,
            ) if allow_key_coercion && na.role() == Some(NodeRole::Key) => {
                if !matches!(b.decode_string(nb, &mut buf_b), Some(Ok(()))) {
                    return false;
                }
                let expected: Option<&[u8]> = match ka {
                    NodeKind::Number => a.raw_bytes(na),
                    NodeKind::True => Some(b"true"),
                    NodeKind::False => Some(b"false"),
                    NodeKind::Null => Some(b"null"),
                    _ => None,
                };
                if expected != Some(buf_b.as_slice()) {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}
