//! Cross-format CST editing helpers shared by the JSON, YAML, and XML drivers.

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

use crate::model::cst::driver::HoistedComment;
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
use crate::model::cst::driver::Position;
use crate::model::cst::editor::BatchEditor;
use crate::model::cst::layout::EditError;
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
use crate::model::cst::layout::QuoteStyle;
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml"))]
use crate::model::cst::tree::CstToken;
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
use crate::model::cst::tree::node_flags;
use crate::model::cst::tree::{ChildId, CstTree, NodeId, TokenId, TriviaKind, TriviaPiece};
use crate::model::cst::trivia::{CommentPolicy, classify_item_leading, detect_newline_style_opt};
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml"))]
use crate::model::cst::{SyntaxKind, TokenKind};
#[cfg(any(feature = "fmt-yaml", feature = "fmt-xml"))]
use crate::model::{NodeKind, TreeTape};

/// Shifts leading spaces on every non-blank line after the first line break (`\r\n`, `\n`, or `\r`)
/// in `raw` by `delta`. When `clamp_min` is `Some(min_col)`, shifted indents are clamped to
/// `min_col`; when `None`, negative indents fail with [`EditError::LayoutConflict`].
pub(crate) fn shift_interior_lines(
    raw: &[u8],
    delta: isize,
    clamp_min: Option<usize>,
) -> Result<Option<Vec<u8>>, EditError> {
    let find_eol = |slice: &[u8]| -> Option<(usize, usize)> {
        let rel = slice.iter().position(|&b| matches!(b, b'\n' | b'\r'))?;
        let end = if slice[rel] == b'\r' && slice.get(rel + 1) == Some(&b'\n') {
            rel + 2
        } else {
            rel + 1
        };
        Some((rel, end))
    };
    let Some((_, first_end)) = find_eol(raw) else {
        return Ok(None);
    };
    let mut out = Vec::with_capacity(raw.len());
    out.extend_from_slice(&raw[..first_end]);
    let mut changed = false;
    let mut pos = first_end;
    while pos < raw.len() {
        let (body_len, step) = find_eol(&raw[pos..]).unwrap_or((raw.len() - pos, raw.len() - pos));
        let line = &raw[pos..pos + step];
        let body = &line[..body_len];
        let lead_spaces = body.iter().take_while(|&&b| b == b' ').count();
        if lead_spaces == body.len() {
            // Blank or whitespace-only line: never add trailing spaces or fail with LayoutConflict.
            out.extend_from_slice(line);
        } else {
            let raw_shifted = lead_spaces as isize + delta;
            let shifted = match clamp_min {
                Some(min_col) => raw_shifted.max(min_col as isize) as usize,
                None => usize::try_from(raw_shifted).map_err(|_| EditError::LayoutConflict)?,
            };
            changed |= shifted != lead_spaces;
            out.resize(out.len() + shifted, b' ');
            out.extend_from_slice(&body[lead_spaces..]);
            out.extend_from_slice(&line[body_len..]);
        }
        pos += step;
    }
    Ok(changed.then_some(out))
}

/// Canonicalizes an ASCII decimal literal into `(is_neg, trimmed_significant_digits, base10_exp)`
/// with exact arbitrary precision (never loses precision above `2^53`).
pub(crate) fn canonical_decimal(raw: &[u8]) -> Option<(bool, Vec<u8>, i128)> {
    let s = core::str::from_utf8(raw).ok()?;
    let (neg, body) = match s.as_bytes().first()? {
        b'-' => (true, &s[1..]),
        b'+' => (false, &s[1..]),
        _ => (false, s),
    };
    let (mantissa, exp_str) = match body.find(['e', 'E']) {
        Some(pos) => (&body[..pos], Some(&body[pos + 1..])),
        None => (body, None),
    };
    let (int_part, frac_part) = match mantissa.find('.') {
        Some(pos) => (&mantissa[..pos], &mantissa[pos + 1..]),
        None => (mantissa, ""),
    };
    if int_part.is_empty() && frac_part.is_empty() {
        return None;
    }
    if !int_part.bytes().all(|b| b.is_ascii_digit())
        || !frac_part.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let mut digits = Vec::with_capacity(int_part.len() + frac_part.len());
    digits.extend_from_slice(int_part.as_bytes());
    digits.extend_from_slice(frac_part.as_bytes());
    let Some(start) = digits.iter().position(|&b| b != b'0') else {
        if let Some(es) = exp_str {
            let eb = es.strip_prefix(['+', '-']).unwrap_or(es);
            if eb.is_empty() || !eb.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
        }
        return Some((false, Vec::new(), 0));
    };
    let end = digits.iter().rposition(|&b| b != b'0')? + 1;
    let trailing_zeros = (digits.len() - end) as i128;
    let mut exp = match exp_str {
        Some(es) => es.parse::<i128>().ok()?,
        None => 0,
    };
    exp = exp
        .checked_sub(frac_part.len() as i128)?
        .checked_add(trailing_zeros)?;
    Some((neg, digits[start..end].to_vec(), exp))
}

/// Validates that `new_order` is a permutation of `0..len`.
pub(crate) fn validate_permutation(len: usize, new_order: &[usize]) -> Result<(), EditError> {
    if new_order.len() != len {
        return Err(EditError::InvalidTarget);
    }
    let mut seen = vec![false; len];
    for &ord in new_order {
        if ord >= len || core::mem::replace(&mut seen[ord], true) {
            return Err(EditError::InvalidTarget);
        }
    }
    Ok(())
}

/// Resolves a logical [`Position`] against an ordered list of container child slot indices.
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
pub(crate) fn resolve_position_in_slots(
    tree: &CstTree,
    slots: &[usize],
    first_slot: usize,
    end_slot: usize,
    pos: Position,
    resolve_anchor: impl FnOnce(&CstTree, ChildId) -> Result<usize, EditError>,
) -> Result<usize, EditError> {
    match pos {
        Position::First => Ok(first_slot),
        Position::Last => Ok(end_slot),
        Position::At(i) if i < slots.len() => Ok(slots[i]),
        Position::At(i) if i == slots.len() => Ok(end_slot),
        Position::At(_) => Err(EditError::NotFound),
        Position::Before(a) | Position::After(a) => {
            if !tree.is_child_reachable_from_root(a) {
                return Err(EditError::NotFound);
            }
            let idx = resolve_anchor(tree, a)?;
            Ok(idx + usize::from(matches!(pos, Position::After(_))))
        }
    }
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml"))]
pub(crate) struct SingleTokenReplace {
    pub owner: NodeId,
    pub slot: usize,
    pub tid: TokenId,
    pub old: CstToken,
    pub kind: TokenKind,
    pub flags: u8,
    pub bytes: Vec<u8>,
    pub trailing_override: Option<Vec<TriviaPiece>>,
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml"))]
pub(crate) fn replace_single_token(
    ed: &mut BatchEditor<'_>,
    req: SingleTokenReplace,
) -> Result<(), EditError> {
    if req.kind == req.old.token_kind() && req.flags == req.old.flags {
        ed.replace_token_bytes_in(req.owner, req.tid, req.bytes);
        if let Some(tr) = req.trailing_override {
            ed.replace_trivia_in(req.owner, req.tid, None, Some(tr));
        }
    } else {
        let l = ed.tree().leading_trivia(req.tid).to_vec();
        let t = req
            .trailing_override
            .unwrap_or_else(|| ed.tree().trailing_trivia(req.tid).to_vec());
        let repl = ed.alloc_synth_token(req.kind, req.flags, &req.bytes, &l, &t)?;
        ed.replace_subtree(req.owner, req.slot, ChildId::token(repl)?);
    }
    Ok(())
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
pub(crate) fn pre_comma_last_token(
    tree: &CstTree,
    entry_nid: NodeId,
    skip_tok: Option<TokenId>,
) -> Option<TokenId> {
    if skip_tok.is_none() {
        return tree.last_token(entry_nid);
    }
    edge_non_skip_token(tree, entry_nid, skip_tok, true)
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
fn first_non_skip_token(
    tree: &CstTree,
    root: NodeId,
    skip_tok: Option<TokenId>,
) -> Option<TokenId> {
    if skip_tok.is_none() {
        return tree.first_token(root);
    }
    edge_non_skip_token(tree, root, skip_tok, false)
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
fn edge_non_skip_token(
    tree: &CstTree,
    root: NodeId,
    skip_tok: Option<TokenId>,
    from_right: bool,
) -> Option<TokenId> {
    let mut stack = vec![ChildId::node(root).ok()?];
    while let Some(cur) = stack.pop() {
        if let Some(tid) = cur.as_token() {
            if Some(tid) != skip_tok {
                return Some(tid);
            }
        } else if let Some(nid) = cur.as_node() {
            if from_right {
                stack.extend(tree.children_of(nid).iter().copied());
            } else {
                stack.extend(tree.children_of(nid).iter().rev().copied());
            }
        }
    }
    None
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
pub(crate) fn clone_trivia(
    ed: &mut BatchEditor<'_>,
    src: &CstTree,
    pieces: &[TriviaPiece],
) -> Result<Vec<TriviaPiece>, EditError> {
    pieces
        .iter()
        .map(|&p| Ok(ed.make_synth_trivia(p.kind(), src.trivia_bytes(p))?))
        .collect()
}

/// Iteratively clones a CST subtree from `external_src` (or directly from `ed.tree()` when
/// `None`), replacing outer leading/trailing trivia on the first/last kept tokens and optionally
/// omitting `skip_tok`.
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
pub(crate) fn clone_subtree(
    ed: &mut BatchEditor<'_>,
    external_src: Option<&CstTree>,
    root: NodeId,
    skip_tok: Option<TokenId>,
    outer_lead: &[TriviaPiece],
    outer_trail: &[TriviaPiece],
) -> Result<NodeId, EditError> {
    let (first_tok, last_tok) = {
        let s = external_src.unwrap_or_else(|| ed.tree());
        (
            first_non_skip_token(s, root, skip_tok),
            pre_comma_last_token(s, root, skip_tok),
        )
    };
    let mut stack = vec![(root, 0usize, Vec::<ChildId>::new())];
    while let Some((src_nid, next, built)) = stack.last_mut() {
        let child = {
            let s = external_src.unwrap_or_else(|| ed.tree());
            s.children_of(*src_nid).get(*next).copied()
        };
        if let Some(c) = child {
            *next += 1;
            if let Some(tid) = c.as_token() {
                if Some(tid) == skip_tok {
                    continue;
                }
                let (kind, flags, bytes, lr, tr) = {
                    let s = external_src.unwrap_or_else(|| ed.tree());
                    let tok = s.token(tid).ok_or(EditError::InvalidTarget)?;
                    let map_tr = |ps: &[TriviaPiece]| {
                        ps.iter()
                            .map(|&p| (p.kind(), s.trivia_bytes(p).to_vec()))
                            .collect()
                    };
                    (
                        tok.token_kind(),
                        tok.flags,
                        s.token_bytes(tid).to_vec(),
                        if Some(tid) == first_tok {
                            Vec::new()
                        } else {
                            map_tr(s.leading_trivia(tid))
                        },
                        if Some(tid) == last_tok {
                            Vec::new()
                        } else {
                            map_tr(s.trailing_trivia(tid))
                        },
                    )
                };
                let lead = if Some(tid) == first_tok {
                    outer_lead.to_vec()
                } else {
                    lr.iter()
                        .map(|(k, b)| Ok(ed.make_synth_trivia(*k, b)?))
                        .collect::<Result<Vec<_>, EditError>>()?
                };
                let trail = if Some(tid) == last_tok {
                    outer_trail.to_vec()
                } else {
                    tr.iter()
                        .map(|(k, b)| Ok(ed.make_synth_trivia(*k, b)?))
                        .collect::<Result<Vec<_>, EditError>>()?
                };
                built.push(ChildId::token(
                    ed.alloc_synth_token(kind, flags, &bytes, &lead, &trail)?,
                )?);
            } else if let Some(cnid) = c.as_node() {
                stack.push((cnid, 0, Vec::new()));
            }
        } else {
            let (done, _, done_kids) = stack.pop().ok_or(EditError::InvalidTarget)?;
            let (kind, flags, meta) = {
                let s = external_src.unwrap_or_else(|| ed.tree());
                let sn = s.node(done).ok_or(EditError::InvalidTarget)?;
                (
                    sn.syntax_kind(),
                    sn.flags & !(node_flags::DIRTY | node_flags::SUBTREE_DIRTY),
                    sn.meta,
                )
            };
            let nid = ed.alloc_synth_node(kind, flags, meta, &done_kids)?;
            if let Some(parent) = stack.last_mut() {
                parent.2.push(ChildId::node(nid)?);
            } else {
                return Ok(nid);
            }
        }
    }
    Err(EditError::InvalidTarget)
}

pub(crate) fn compute_hoisted_comment(
    tree: &CstTree,
    container: NodeId,
    child_idx: usize,
    entry_nid: NodeId,
    policy: CommentPolicy,
) -> Option<HoistedComment> {
    if policy != CommentPolicy::PreserveDetached {
        return None;
    }
    let lead = tree.leading_trivia(tree.first_token(entry_nid)?);
    let split = classify_item_leading(lead);
    if !split.has_detached_comment {
        return None;
    }
    let (owner, token) = find_next_token_in_doc(tree, container, child_idx)?;
    Some(HoistedComment {
        owner,
        token,
        pieces: lead[..split.detached_end].to_vec(),
    })
}

/// Prepends `hoisted`'s detached comment pieces onto its anchor token's leading trivia.
pub(crate) fn apply_hoisted_comment(ed: &mut BatchEditor<'_>, hoisted: Option<&HoistedComment>) {
    if let Some(h) = hoisted {
        let mut combined = h.pieces.clone();
        combined.extend_from_slice(ed.tree().leading_trivia(h.token));
        ed.replace_trivia_in(h.owner, h.token, Some(combined), None);
    }
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml"))]
pub(crate) fn resolve_value_node(
    tree: &CstTree,
    cid: ChildId,
    entry_val: impl FnOnce(&CstTree, NodeId) -> Option<NodeId>,
) -> Result<NodeId, EditError> {
    let nid = cid.as_node().ok_or(EditError::InvalidTarget)?;
    let node = tree.node(nid).ok_or(EditError::InvalidTarget)?;
    let kind = node.syntax_kind();
    if kind.is_entry_or_item() {
        return entry_val(tree, nid).ok_or(EditError::InvalidTarget);
    }
    if !matches!(
        kind,
        SyntaxKind::OBJECT
            | SyntaxKind::MAPPING
            | SyntaxKind::ARRAY
            | SyntaxKind::SEQUENCE
            | SyntaxKind::SCALAR
            | SyntaxKind::YAML_ALIAS
    ) {
        return Err(EditError::InvalidTarget);
    }
    let parent = NodeId(node.parent);
    if let Some(pnode) = tree.node(parent)
        && pnode.syntax_kind().is_entry_or_item()
        && entry_val(tree, parent) != Some(nid)
    {
        return Err(EditError::InvalidTarget);
    }
    Ok(nid)
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml"))]
pub(crate) fn resolve_entry_in_container(
    tree: &CstTree,
    cid: ChildId,
) -> Result<(NodeId, usize, NodeId), EditError> {
    let entry_nid = if let Some(nid) = cid.as_node() {
        let node = tree.node(nid).ok_or(EditError::InvalidTarget)?;
        if node.syntax_kind().is_entry_or_item() {
            nid
        } else {
            let p = NodeId(node.parent);
            tree.node(p)
                .filter(|n| n.syntax_kind().is_entry_or_item())
                .map(|_| p)
                .ok_or(EditError::InvalidTarget)?
        }
    } else if let Some(tid) = cid.as_token() {
        let mut cur = tree
            .find_token_parent(tid)
            .ok_or(EditError::InvalidTarget)?;
        let mut found = None;
        while let Some(n) = tree.node(cur) {
            if n.syntax_kind().is_entry_or_item() {
                found = Some(cur);
                break;
            }
            if n.syntax_kind().is_collection() {
                break;
            }
            cur = NodeId(n.parent);
        }
        found.ok_or(EditError::InvalidTarget)?
    } else {
        return Err(EditError::InvalidTarget);
    };
    let container = NodeId(tree.node(entry_nid).ok_or(EditError::InvalidTarget)?.parent);
    if container.is_none() {
        return Err(EditError::InvalidTarget);
    }
    let entry_cid = ChildId::node(entry_nid)?;
    let idx = tree
        .children_of(container)
        .iter()
        .position(|&c| c == entry_cid)
        .ok_or(EditError::NotFound)?;
    Ok((container, idx, entry_nid))
}

/// Formats a quoted JSON / JSON5 string literal using `quote` (`"` or `'`).
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
pub(crate) fn format_quoted_string(s: &str, quote: QuoteStyle, out: &mut Vec<u8>) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let q = quote.byte();
    out.push(q);
    for &b in s.as_bytes() {
        match b {
            b'"' if q == b'"' => out.extend_from_slice(b"\\\""),
            b'\'' if q == b'\'' => out.extend_from_slice(b"\\'"),
            b'\\' => out.extend_from_slice(b"\\\\"),
            0x08 => out.extend_from_slice(b"\\b"),
            0x0C => out.extend_from_slice(b"\\f"),
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\t' => out.extend_from_slice(b"\\t"),
            0x00..=0x1F | 0x7F => out.extend_from_slice(&[
                b'\\',
                b'u',
                b'0',
                b'0',
                HEX[(b >> 4) as usize],
                HEX[(b & 0xF) as usize],
            ]),
            _ => out.push(b),
        }
    }
    out.push(q);
}

/// Iteratively serializes a [`TreeTape`] into strict RFC 8259 JSON bytes without recursion.
#[cfg(any(feature = "fmt-yaml", feature = "fmt-xml"))]
pub(crate) fn emit_tape_json(tape: &TreeTape<'_>, out: &mut Vec<u8>) -> Result<(), EditError> {
    if tape.nodes().is_empty() {
        return Ok(());
    }
    enum Frame {
        Array { cur: usize, rem: usize, first: bool },
        Object { cur: usize, rem: usize, first: bool },
        Value(usize),
    }
    let mut stack = vec![Frame::Value(0)];
    let mut buf = Vec::new();
    while let Some(frame) = stack.pop() {
        match frame {
            Frame::Array { cur, rem, first } => {
                if rem == 0 {
                    out.push(b']');
                    continue;
                }
                if !first {
                    out.extend_from_slice(b", ");
                }
                let node = *tape.nodes().get(cur).ok_or(EditError::InvalidTarget)?;
                let next = if node.is_container() {
                    cur + node.n() as usize
                } else {
                    cur + 1
                };
                stack.push(Frame::Array {
                    cur: next,
                    rem: rem - 1,
                    first: false,
                });
                stack.push(Frame::Value(cur));
            }
            Frame::Object { cur, rem, first } => {
                if rem == 0 {
                    out.push(b'}');
                    continue;
                }
                if !first {
                    out.extend_from_slice(b", ");
                }
                let kn = *tape.nodes().get(cur).ok_or(EditError::InvalidTarget)?;
                match kn.kind() {
                    Some(NodeKind::String) => {
                        if !matches!(tape.decode_string(kn, &mut buf), Some(Ok(()))) {
                            return Err(EditError::SyntaxError);
                        }
                        format_quoted_string(
                            core::str::from_utf8(&buf).map_err(|_| EditError::SyntaxError)?,
                            QuoteStyle::Double,
                            out,
                        );
                    }
                    Some(NodeKind::Number) => {
                        let s = core::str::from_utf8(
                            tape.raw_bytes(kn).ok_or(EditError::InvalidTarget)?,
                        )
                        .map_err(|_| EditError::SyntaxError)?;
                        format_quoted_string(s, QuoteStyle::Double, out);
                    }
                    Some(NodeKind::True) => format_quoted_string("true", QuoteStyle::Double, out),
                    Some(NodeKind::False) => format_quoted_string("false", QuoteStyle::Double, out),
                    Some(NodeKind::Null) => format_quoted_string("null", QuoteStyle::Double, out),
                    _ => return Err(EditError::UnspellableValue),
                }
                out.extend_from_slice(b": ");
                let val_idx = cur + 1;
                let vn = *tape.nodes().get(val_idx).ok_or(EditError::InvalidTarget)?;
                let next = if vn.is_container() {
                    val_idx + vn.n() as usize
                } else {
                    val_idx + 1
                };
                stack.push(Frame::Object {
                    cur: next,
                    rem: rem - 1,
                    first: false,
                });
                stack.push(Frame::Value(val_idx));
            }
            Frame::Value(idx) => {
                let node = *tape.nodes().get(idx).ok_or(EditError::InvalidTarget)?;
                match node.kind().ok_or(EditError::InvalidTarget)? {
                    NodeKind::Null => out.extend_from_slice(b"null"),
                    NodeKind::True => out.extend_from_slice(b"true"),
                    NodeKind::False => out.extend_from_slice(b"false"),
                    NodeKind::Number => {
                        out.extend_from_slice(
                            tape.raw_bytes(node).ok_or(EditError::InvalidTarget)?,
                        );
                    }
                    NodeKind::Float => {
                        let f = f64::from_bits(node.lo());
                        if !f.is_finite() {
                            return Err(EditError::UnspellableValue);
                        }
                        out.extend_from_slice(alloc::format!("{f}").as_bytes());
                    }
                    NodeKind::String => {
                        if !matches!(tape.decode_string(node, &mut buf), Some(Ok(()))) {
                            return Err(EditError::SyntaxError);
                        }
                        format_quoted_string(
                            core::str::from_utf8(&buf).map_err(|_| EditError::SyntaxError)?,
                            QuoteStyle::Double,
                            out,
                        );
                    }
                    NodeKind::Array => {
                        let len = tape
                            .container_len(idx as u32)
                            .ok_or(EditError::InvalidTarget)?;
                        out.push(b'[');
                        stack.push(Frame::Array {
                            cur: idx + 1,
                            rem: len as usize,
                            first: true,
                        });
                    }
                    NodeKind::Object => {
                        let len = tape
                            .container_len(idx as u32)
                            .ok_or(EditError::InvalidTarget)?;
                        out.push(b'{');
                        stack.push(Frame::Object {
                            cur: idx + 1,
                            rem: len as usize,
                            first: true,
                        });
                    }
                    _ => return Err(EditError::UnspellableValue),
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn detect_newline_with_ancestors(tree: &CstTree, mut cur: NodeId) -> &'static [u8] {
    while !cur.is_none() {
        if let Some(nl) = detect_newline_style_opt(tree, cur) {
            return nl;
        }
        let Some(n) = tree.node(cur) else {
            break;
        };
        cur = NodeId(n.parent);
    }
    b"\n"
}

pub(crate) fn push_indent_trivia(
    editor: &mut BatchEditor<'_>,
    indent: &[u8],
    out: &mut Vec<TriviaPiece>,
) -> Result<(), EditError> {
    let mut i = 0;
    while i < indent.len() {
        let is_tab = indent[i] == b'\t';
        let start = i;
        while i < indent.len() && (indent[i] == b'\t') == is_tab {
            i += 1;
        }
        let kind = if is_tab {
            TriviaKind::Tab
        } else {
            TriviaKind::Space
        };
        out.push(editor.make_synth_trivia(kind, &indent[start..i])?);
    }
    Ok(())
}

pub(crate) fn find_next_token_in_doc(
    tree: &CstTree,
    mut parent: NodeId,
    mut after_idx: usize,
) -> Option<(NodeId, TokenId)> {
    loop {
        let kids = tree.children_of(parent);
        for &c in kids.get(after_idx + 1..).unwrap_or(&[]) {
            if let Some(tid) = c.as_token() {
                return Some((parent, tid));
            }
            if let Some(nid) = c.as_node()
                && let Some(found) = tree.first_token_with_owner(nid)
            {
                return Some(found);
            }
        }
        let grand = NodeId(tree.node(parent)?.parent);
        if grand.is_none() {
            return None;
        }
        let child_id = ChildId::node(parent).ok()?;
        let pos = tree
            .children_of(grand)
            .iter()
            .position(|&c| c == child_id)?;
        parent = grand;
        after_idx = pos;
    }
}
