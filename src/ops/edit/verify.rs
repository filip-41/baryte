//! Post-commit verifier enforcing lossless round-trip, clean idempotence, byte-preserving
//! minimal edits, and exact semantic tape equivalence when `EditOptions::verify` is enabled.

#![forbid(unsafe_code)]

use alloc::{vec, vec::Vec};

use crate::model::cst::FormatId;
use crate::model::cst::editor::apply_edits;
use crate::model::cst::helpers::{canonical_decimal, next_tape_sibling};
use crate::model::cst::layout::EditError;
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::CstTree;
use crate::model::{NodeKind as NK, NodeRole as NR, TreeTape};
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

    let reparsed = eff_driver
        .parse(SourceBuf::from_utf8(result.bytes.clone()).map_err(|_| EditError::InvalidResult)?)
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
    let is_json = matches!(
        effective_format,
        FormatId::Json | FormatId::Jsonc | FormatId::Json5
    );
    if tapes_semantically_equal_mode(&edited_tape, &reparsed_tape, cross_spec && is_json) {
        return Ok(());
    }
    let is_typed = |k: Option<NK>| {
        matches!(
            k,
            Some(NK::Int | NK::Uint | NK::Bytes | NK::Date32 | NK::Timestamp64 | NK::Decimal64)
        )
    };
    let has_typed = edited_tape.nodes().iter().any(|n| is_typed(n.kind()))
        || reparsed_tape.nodes().iter().any(|n| is_typed(n.kind()));
    if has_typed
        && crate::ops::diff::DiffValue::from_tape(&edited_tape, 0)
            == crate::ops::diff::DiffValue::from_tape(&reparsed_tape, 0)
    {
        return Ok(());
    }
    if !cross_spec {
        return Err(EditError::InvalidResult);
    }
    #[cfg(feature = "fmt-xml")]
    if tree.format() == FormatId::Xml && is_json {
        let json = crate::formats::xml::cst::xml_tape_to_json_bytes(&edited_tape)
            .map_err(|_| EditError::InvalidResult)?;
        let exp_tree = eff_driver
            .parse(SourceBuf::from_utf8(json).map_err(|_| EditError::InvalidResult)?)
            .map_err(|_| EditError::InvalidResult)?;
        let (exp_tape, _, _) = eff_driver
            .project_tape(&exp_tree)
            .map_err(|_| EditError::InvalidResult)?;
        return tapes_semantically_equal_mode(&exp_tape, &reparsed_tape, true)
            .then_some(())
            .ok_or(EditError::InvalidResult);
    }
    let wfmt = match effective_format {
        FormatId::Jsonc | FormatId::Json5 => FormatId::Json,
        other => other,
    };
    let mut writer =
        crate::formats::make_tree_writer(wfmt, crate::model::write::WriteOptions::default())
            .map_err(|_| EditError::InvalidResult)?;
    let mut expected = Vec::new();
    writer
        .write_tree(&edited_tape, None, &mut expected)
        .and_then(|_| writer.finish(&mut expected))
        .map_err(|_| EditError::InvalidResult)?;
    let exp_tree = eff_driver
        .parse(SourceBuf::from_utf8(expected).map_err(|_| EditError::InvalidResult)?)
        .map_err(|_| EditError::InvalidResult)?;
    let (exp_tape, _, _) = eff_driver
        .project_tape(&exp_tree)
        .map_err(|_| EditError::InvalidResult)?;
    tapes_semantically_equal_mode(&exp_tape, &reparsed_tape, true)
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
            (NK::Null, NK::Null) | (NK::True, NK::True) | (NK::False, NK::False) => {}
            (NK::String, NK::String) => {
                if !matches!(a.decode_string(na, &mut buf_a), Some(Ok(())))
                    || !matches!(b.decode_string(nb, &mut buf_b), Some(Ok(())))
                    || buf_a != buf_b
                {
                    return false;
                }
            }
            (NK::Number, NK::Number) => {
                let Some((ra, rb)) = a.raw_bytes(na).zip(b.raw_bytes(nb)) else {
                    return false;
                };
                if ra != rb
                    && !matches!((canonical_decimal(ra), canonical_decimal(rb)), (Some(ca), Some(cb)) if ca == cb)
                {
                    return false;
                }
            }
            (NK::Float, NK::Float) => {
                let (fa, fb) = (f64::from_bits(na.lo()), f64::from_bits(nb.lo()));
                if !(fa == fb || (fa.is_nan() && fb.is_nan())) {
                    return false;
                }
            }
            (NK::Int, NK::Int) | (NK::Uint, NK::Uint) | (NK::Date32, NK::Date32) => {
                if na.lo() != nb.lo() {
                    return false;
                }
            }
            (NK::Timestamp64, NK::Timestamp64) | (NK::Decimal64, NK::Decimal64) => {
                if na.lo() != nb.lo() || na.n() != nb.n() {
                    return false;
                }
            }
            (NK::Bytes, NK::Bytes)
            | (NK::Attr, NK::Attr)
            | (NK::Text, NK::Text)
            | (NK::Comment, NK::Comment)
            | (NK::Pi, NK::Pi)
            | (NK::Doctype, NK::Doctype) => {
                if a.raw_bytes(na)
                    .zip(b.raw_bytes(nb))
                    .is_none_or(|(ra, rb)| ra != rb)
                {
                    return false;
                }
            }
            (NK::Document, NK::Document)
            | (NK::Element, NK::Element)
            | (NK::Array, NK::Array)
            | (NK::Object, NK::Object) => {
                let Some((la, lb)) = a.container_len(ia as u32).zip(b.container_len(ib as u32))
                else {
                    return false;
                };
                if la != lb {
                    return false;
                }
                let (mut ca, mut cb) = if ka == NK::Element {
                    stack.push((ia + 1, ib + 1));
                    (ia + 2, ib + 2)
                } else {
                    (ia + 1, ib + 1)
                };
                for _ in 0..la {
                    let a_key = a.nodes().get(ca).and_then(|n| n.role()) == Some(NR::Key);
                    let b_key = b.nodes().get(cb).and_then(|n| n.role()) == Some(NR::Key);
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
            (NK::Number | NK::True | NK::False | NK::Null, NK::String)
                if allow_key_coercion && na.role() == Some(NR::Key) =>
            {
                if !matches!(b.decode_string(nb, &mut buf_b), Some(Ok(()))) {
                    return false;
                }
                let exp: Option<&[u8]> = match ka {
                    NK::Number => a.raw_bytes(na),
                    NK::True => Some(b"true"),
                    NK::False => Some(b"false"),
                    NK::Null => Some(b"null"),
                    _ => None,
                };
                if exp != Some(buf_b.as_slice()) {
                    return false;
                }
            }
            _ => return false,
        }
    }
    true
}
