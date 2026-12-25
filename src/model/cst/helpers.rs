//! Cross-format CST editing helpers shared by the JSON, YAML, and XML drivers.

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
use alloc::collections::BTreeMap;

use crate::model::TreeTape;
use crate::model::cst::driver::HoistedComment;
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
use crate::model::cst::driver::Position;
use crate::model::cst::editor::BatchEditor;
use crate::model::cst::layout::EditError;
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
use crate::model::cst::layout::QuoteStyle;
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
use crate::model::cst::tree::node_flags;
use crate::model::cst::tree::{ChildId, CstTree, NodeId, TokenId, TriviaKind, TriviaPiece};
use crate::model::cst::trivia::{CommentPolicy, classify_item_leading};
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
use crate::model::cst::trivia::{detect_indent, detect_newline_style_opt};
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml"))]
use crate::model::cst::{SyntaxKind, TokenKind};
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml"))]
use crate::model::facts::{FactKind, FactSpan, TreeFacts};
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml"))]
use crate::model::hex_nibble;
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
use crate::model::{NodeKind, NodeRole};

/// Byte length of the line break (`\r\n` -> 2, `\n`/`\r` -> 1) at `src[i]`.
#[inline]
pub(crate) fn eol_len(src: &[u8], i: usize) -> usize {
    1 + usize::from(src[i] == b'\r' && src.get(i + 1) == Some(&b'\n'))
}

/// Formats `value` preserving hex (and optionally octal) radix/case style from `existing`.
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml"))]
pub(crate) fn format_int_with_radix(
    value: i64,
    existing: Option<&[u8]>,
    allow_upper_x: bool,
    allow_octal: bool,
) -> Vec<u8> {
    if value >= 0
        && let Some(raw) = existing
    {
        let body = if allow_upper_x {
            raw.strip_prefix(b"+")
                .or_else(|| raw.strip_prefix(b"-"))
                .unwrap_or(raw)
        } else {
            raw
        };
        if let Some(hex) = body
            .strip_prefix(b"0x")
            .or_else(|| allow_upper_x.then(|| body.strip_prefix(b"0X")).flatten())
        {
            let pfx = if body.starts_with(b"0X") { "0X" } else { "0x" };
            let upper = hex.iter().any(|b| matches!(b, b'A'..=b'F'));
            return if upper {
                alloc::format!("{pfx}{value:X}")
            } else {
                alloc::format!("{pfx}{value:x}")
            }
            .into_bytes();
        }
        if allow_octal && body.starts_with(b"0o") {
            return alloc::format!("0o{value:o}").into_bytes();
        }
    }
    alloc::format!("{value}").into_bytes()
}

/// Relocates `src_idx` in `container` to `insert_idx`, replacing it with `new_child`.
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml"))]
pub(crate) fn move_slot_in_parent(
    ed: &mut BatchEditor<'_>,
    container: NodeId,
    src_idx: usize,
    insert_idx: usize,
    new_child: ChildId,
) -> Vec<ChildId> {
    let mut kids = ed.tree().children_of(container).to_vec();
    let orig_len = kids.len();
    kids.remove(src_idx);
    kids.insert(insert_idx - usize::from(src_idx < insert_idx), new_child);
    ed.splice_children(container, 0..orig_len, kids.clone());
    kids
}

/// Replaces each `slots[i]` in `container` with `reordered[i]` in one child-slice splice.
pub(crate) fn splice_reordered_slots(
    ed: &mut BatchEditor<'_>,
    container: NodeId,
    slots: &[usize],
    reordered: &[NodeId],
) -> Result<(), EditError> {
    let mut kids = ed.tree().children_of(container).to_vec();
    for (&slot, &nid) in slots.iter().zip(reordered) {
        kids[slot] = ChildId::node(nid)?;
    }
    let len = kids.len();
    ed.splice_children(container, 0..len, kids);
    Ok(())
}

/// Length of `pieces` with any trailing horizontal-whitespace trivia omitted.
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
#[inline]
pub(crate) fn strip_trailing_hws_len(pieces: &[TriviaPiece]) -> usize {
    let mut end = pieces.len();
    while end > 0 && pieces[end - 1].kind().is_horizontal_ws() {
        end -= 1;
    }
    end
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
#[inline]
pub(crate) fn pop_trailing_hws(pieces: &mut Vec<TriviaPiece>) {
    pieces.truncate(strip_trailing_hws_len(pieces));
}

#[cfg(feature = "fmt-xml")]
pub(crate) fn clone_trivia_self(
    ed: &mut BatchEditor<'_>,
    pieces: &[TriviaPiece],
) -> Result<Vec<TriviaPiece>, EditError> {
    let mut out = Vec::with_capacity(pieces.len());
    for &p in pieces {
        let bytes = ed.tree().trivia_bytes(p).to_vec();
        out.push(ed.make_synth_trivia(p.kind(), &bytes)?);
    }
    Ok(out)
}

/// Converts an unsigned base-`base` (`8` or `16`) ASCII digit slice into decimal ASCII bytes.
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml"))]
pub(crate) fn radix_to_decimal(src: &[u8], base: u32, out: &mut Vec<u8>) -> Result<(), EditError> {
    const LIMB_BASE: u64 = 1_000_000_000;
    let mut limbs = vec![0u32];
    for &b in src {
        let d = hex_nibble(b);
        if u32::from(d) >= base {
            return Err(EditError::SyntaxError);
        }
        let mut carry = u64::from(d);
        for limb in &mut limbs {
            let v = u64::from(*limb) * u64::from(base) + carry;
            (*limb, carry) = ((v % LIMB_BASE) as u32, v / LIMB_BASE);
        }
        if carry > 0 {
            limbs.push(carry as u32);
        }
    }
    let mut s = alloc::format!("{}", limbs.pop().unwrap_or(0));
    for limb in limbs.into_iter().rev() {
        use core::fmt::Write;
        let _ = write!(s, "{limb:09}");
    }
    out.extend_from_slice(s.as_bytes());
    Ok(())
}

/// Collects `(owner_node, token_id)` for all tokens inside `subtree` in document order.
#[cfg(feature = "fmt-yaml")]
pub(crate) fn collect_subtree_tokens(tree: &CstTree, subtree: NodeId) -> Vec<(NodeId, TokenId)> {
    let Ok(root_c) = ChildId::node(subtree) else {
        return Vec::new();
    };
    let (mut stack, mut out) = (vec![(subtree, root_c)], Vec::new());
    while let Some((owner, cur)) = stack.pop() {
        if let Some(nid) = cur.as_node() {
            for &c in tree.children_of(nid).iter().rev() {
                stack.push((nid, c));
            }
        } else if let Some(tid) = cur.as_token() {
            out.push((owner, tid));
        }
    }
    out
}

/// Shifts leading spaces on every non-blank line after the first line break in `raw` by `delta`.
pub(crate) fn shift_interior_lines(
    raw: &[u8],
    delta: isize,
    clamp_min: Option<usize>,
) -> Result<Option<Vec<u8>>, EditError> {
    let find_eol = |s: &[u8]| -> Option<(usize, usize)> {
        let rel = s.iter().position(|&b| matches!(b, b'\n' | b'\r'))?;
        Some((rel, rel + eol_len(s, rel)))
    };
    let Some((_, first_end)) = find_eol(raw) else {
        return Ok(None);
    };
    let mut out = Vec::with_capacity(raw.len());
    out.extend_from_slice(&raw[..first_end]);
    let (mut changed, mut pos) = (false, first_end);
    while pos < raw.len() {
        let (body_len, step) = find_eol(&raw[pos..]).unwrap_or((raw.len() - pos, raw.len() - pos));
        let line = &raw[pos..pos + step];
        let body = &line[..body_len];
        let lead_spaces = body.iter().take_while(|&&b| b == b' ').count();
        if lead_spaces == body.len() {
            out.extend_from_slice(line);
        } else {
            let shifted = match clamp_min {
                Some(min_col) => (lead_spaces as isize + delta).max(min_col as isize) as usize,
                None => usize::try_from(lead_spaces as isize + delta)
                    .map_err(|_| EditError::LayoutConflict)?,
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

/// Canonicalizes an ASCII decimal literal into `(is_neg, significant_digits, base10_exp)`.
pub(crate) fn canonical_decimal(raw: &[u8]) -> Option<(bool, Vec<u8>, i128)> {
    let s = core::str::from_utf8(raw).ok()?;
    let (neg, body) = match s.as_bytes().first()? {
        b'-' => (true, &s[1..]),
        b'+' => (false, &s[1..]),
        _ => (false, s),
    };
    let (mantissa, exp_str) = body
        .find(['e', 'E'])
        .map_or((body, None), |p| (&body[..p], Some(&body[p + 1..])));
    let (int_part, frac_part) = mantissa
        .find('.')
        .map_or((mantissa, ""), |p| (&mantissa[..p], &mantissa[p + 1..]));
    if (int_part.is_empty() && frac_part.is_empty())
        || !int_part.bytes().all(|b| b.is_ascii_digit())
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
    let exp = exp_str
        .map_or(Some(0i128), |es| es.parse::<i128>().ok())?
        .checked_sub(frac_part.len() as i128)?
        .checked_add((digits.len() - end) as i128)?;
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
            Ok(resolve_anchor(tree, a)? + usize::from(matches!(pos, Position::After(_))))
        }
    }
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml"))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn replace_single_token(
    ed: &mut BatchEditor<'_>,
    owner: NodeId,
    slot: usize,
    tid: TokenId,
    kind: TokenKind,
    flags: u8,
    bytes: Vec<u8>,
    trailing_override: Option<Vec<TriviaPiece>>,
) -> Result<(), EditError> {
    let old = *ed.tree().token(tid).ok_or(EditError::InvalidTarget)?;
    if kind == old.token_kind() && flags == old.flags {
        ed.replace_token_bytes_in(owner, tid, bytes);
        if let Some(tr) = trailing_override {
            ed.set_trail(owner, tid, tr);
        }
    } else {
        let l = ed.tree().leading_trivia(tid).to_vec();
        let t = trailing_override.unwrap_or_else(|| ed.tree().trailing_trivia(tid).to_vec());
        let repl = ed.alloc_synth_token(kind, flags, &bytes, &l, &t)?;
        ed.replace_subtree(owner, slot, ChildId::token(repl)?);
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
            let kids = tree.children_of(nid);
            if from_right {
                stack.extend(kids.iter().copied());
            } else {
                stack.extend(kids.iter().rev().copied());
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

/// Iteratively clones a CST subtree, replacing outer trivia and optionally omitting `skip_tok`.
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
            if skip_tok.is_none() {
                s.first_token(root)
            } else {
                edge_non_skip_token(s, root, skip_tok, false)
            },
            pre_comma_last_token(s, root, skip_tok),
        )
    };
    let mut stack = vec![(root, 0usize, Vec::<ChildId>::new())];
    while let Some((src_nid, next, built)) = stack.last_mut() {
        let child = external_src
            .unwrap_or_else(|| ed.tree())
            .children_of(*src_nid)
            .get(*next)
            .copied();
        if let Some(c) = child {
            *next += 1;
            if let Some(tid) = c.as_token() {
                if Some(tid) == skip_tok {
                    continue;
                }
                let (is_first, is_last) = (Some(tid) == first_tok, Some(tid) == last_tok);
                let (kind, flags, bytes, lr, tr) = {
                    let s = external_src.unwrap_or_else(|| ed.tree());
                    let tok = s.token(tid).ok_or(EditError::InvalidTarget)?;
                    let cp = |skip: bool, ps: &[TriviaPiece]| -> Vec<(TriviaKind, Vec<u8>)> {
                        if skip {
                            Vec::new()
                        } else {
                            ps.iter()
                                .map(|&p| (p.kind(), s.trivia_bytes(p).to_vec()))
                                .collect()
                        }
                    };
                    (
                        tok.token_kind(),
                        tok.flags,
                        s.token_bytes(tid).to_vec(),
                        cp(is_first, s.leading_trivia(tid)),
                        cp(is_last, s.trailing_trivia(tid)),
                    )
                };
                let lead = if is_first {
                    outer_lead.to_vec()
                } else {
                    lr.iter()
                        .map(|(k, b)| Ok(ed.make_synth_trivia(*k, b)?))
                        .collect::<Result<Vec<_>, EditError>>()?
                };
                let trail = if is_last {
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
            let sn = *external_src
                .unwrap_or_else(|| ed.tree())
                .node(done)
                .ok_or(EditError::InvalidTarget)?;
            let nid = ed.alloc_synth_node(
                sn.syntax_kind(),
                sn.flags & !(node_flags::DIRTY | node_flags::SUBTREE_DIRTY),
                sn.meta,
                &done_kids,
            )?;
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

pub(crate) fn apply_hoisted_comment(ed: &mut BatchEditor<'_>, hoisted: Option<&HoistedComment>) {
    if let Some(h) = hoisted {
        let mut combined = h.pieces.clone();
        combined.extend_from_slice(ed.tree().leading_trivia(h.token));
        ed.set_lead(h.owner, h.token, combined);
    }
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml"))]
pub(crate) fn resolve_value_node(
    tree: &CstTree,
    cid: ChildId,
    entry_val: impl FnOnce(&CstTree, NodeId) -> Option<NodeId>,
) -> Result<NodeId, EditError> {
    let nid = cid.as_node().ok_or(EditError::InvalidTarget)?;
    let kind = tree.kind_of(nid).ok_or(EditError::InvalidTarget)?;
    if kind.is_entry_or_item() {
        return entry_val(tree, nid).ok_or(EditError::InvalidTarget);
    }
    if !(kind.is_collection() || matches!(kind, SyntaxKind::SCALAR | SyntaxKind::YAML_ALIAS)) {
        return Err(EditError::InvalidTarget);
    }
    let parent = tree.parent_of(nid);
    if tree
        .kind_of(parent)
        .is_some_and(SyntaxKind::is_entry_or_item)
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
        let k = tree.kind_of(nid).ok_or(EditError::InvalidTarget)?;
        if k.is_entry_or_item() {
            nid
        } else {
            let p = tree.parent_of(nid);
            tree.kind_of(p)
                .is_some_and(SyntaxKind::is_entry_or_item)
                .then_some(p)
                .ok_or(EditError::InvalidTarget)?
        }
    } else if let Some(tid) = cid.as_token() {
        let mut cur = tree
            .find_token_parent(tid)
            .ok_or(EditError::InvalidTarget)?;
        loop {
            let k = tree.kind_of(cur).ok_or(EditError::InvalidTarget)?;
            if k.is_entry_or_item() {
                break cur;
            }
            if k.is_collection() {
                return Err(EditError::InvalidTarget);
            }
            cur = tree.parent_of(cur);
        }
    } else {
        return Err(EditError::InvalidTarget);
    };
    let (container, idx) = node_parent_and_slot(tree, entry_nid)?;
    Ok((container, idx, entry_nid))
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
pub(crate) fn format_quoted_string(s: &str, quote: QuoteStyle, out: &mut Vec<u8>) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let q = quote.byte();
    out.push(q);
    for &b in s.as_bytes() {
        let esc: Option<&[u8]> = match b {
            b'"' if q == b'"' => Some(b"\\\""),
            b'\'' if q == b'\'' => Some(b"\\'"),
            b'\\' => Some(b"\\\\"),
            0x08 => Some(b"\\b"),
            0x0C => Some(b"\\f"),
            b'\n' => Some(b"\\n"),
            b'\r' => Some(b"\\r"),
            b'\t' => Some(b"\\t"),
            _ => None,
        };
        if let Some(e) = esc {
            out.extend_from_slice(e);
        } else if b < 0x20 || b == 0x7F {
            out.extend_from_slice(&[
                b'\\',
                b'u',
                b'0',
                b'0',
                HEX[(b >> 4) as usize],
                HEX[(b & 0xF) as usize],
            ]);
        } else {
            out.push(b);
        }
    }
    out.push(q);
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
pub(crate) fn detect_newline_with_ancestors(tree: &CstTree, mut cur: NodeId) -> &'static [u8] {
    while !cur.is_none() {
        if let Some(nl) = detect_newline_style_opt(tree, cur) {
            return nl;
        }
        cur = tree.parent_of(cur);
    }
    b"\n"
}

pub(crate) fn push_indent_trivia(
    ed: &mut BatchEditor<'_>,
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
        out.push(ed.make_synth_trivia(
            if is_tab {
                TriviaKind::Tab
            } else {
                TriviaKind::Space
            },
            &indent[start..i],
        )?);
    }
    Ok(())
}

pub(crate) fn find_next_token_in_doc(
    tree: &CstTree,
    mut parent: NodeId,
    mut after_idx: usize,
) -> Option<(NodeId, TokenId)> {
    loop {
        for &c in tree.children_of(parent).get(after_idx + 1..).unwrap_or(&[]) {
            if let Some(tid) = c.as_token() {
                return Some((parent, tid));
            }
            if let Some(found) = c.as_node().and_then(|nid| tree.first_token_with_owner(nid)) {
                return Some(found);
            }
        }
        let grand = tree.parent_of(parent);
        if grand.is_none() {
            return None;
        }
        let child_id = ChildId::node(parent).ok()?;
        after_idx = tree
            .children_of(grand)
            .iter()
            .position(|&c| c == child_id)?;
        parent = grand;
    }
}

#[inline]
pub(crate) fn next_tape_sibling(tape: &TreeTape<'_>, idx: usize) -> usize {
    match tape.nodes().get(idx) {
        Some(n) if n.is_container() => idx + n.n() as usize,
        _ => idx + 1,
    }
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
#[inline]
pub(crate) fn has_nl(trivia: &[TriviaPiece]) -> bool {
    trivia.iter().any(|p| p.kind() == TriviaKind::Newline)
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
#[inline]
pub(crate) fn has_comment(trivia: &[TriviaPiece]) -> bool {
    trivia.iter().any(|p| p.kind().is_comment())
}

#[cfg(any(feature = "fmt-yaml", feature = "fmt-xml"))]
#[inline]
pub(crate) fn ends_with_nl_byte(bytes: &[u8]) -> bool {
    matches!(bytes.last(), Some(b'\n' | b'\r'))
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
pub(crate) fn node_parent_and_slot(
    tree: &CstTree,
    nid: NodeId,
) -> Result<(NodeId, usize), EditError> {
    let parent = tree.parent_of(nid);
    if parent.is_none() {
        return Err(EditError::InvalidTarget);
    }
    let cid = ChildId::node(nid)?;
    let slot = tree
        .children_of(parent)
        .iter()
        .position(|&c| c == cid)
        .ok_or(EditError::NotFound)?;
    Ok((parent, slot))
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
pub(crate) fn node_outer_trivia(
    tree: &CstTree,
    nid: NodeId,
) -> (Vec<TriviaPiece>, Vec<TriviaPiece>) {
    (
        tree.first_token(nid)
            .map(|t| tree.leading_trivia(t).to_vec())
            .unwrap_or_default(),
        tree.last_token(nid)
            .map(|t| tree.trailing_trivia(t).to_vec())
            .unwrap_or_default(),
    )
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
pub(crate) fn ensure_trailing_nl(
    ed: &mut BatchEditor<'_>,
    owner: NodeId,
    tok: TokenId,
    nl: &[u8],
    strip_hws: bool,
) -> Result<bool, EditError> {
    if has_nl(ed.tree().trailing_trivia(tok)) {
        return Ok(false);
    }
    let mut tr = ed.tree().trailing_trivia(tok).to_vec();
    if strip_hws {
        pop_trailing_hws(&mut tr);
    }
    tr.push(ed.nl(nl)?);
    ed.set_trail(owner, tok, tr);
    Ok(true)
}

#[cfg(any(feature = "fmt-json", feature = "fmt-xml"))]
#[inline]
pub(crate) fn make_indent_step(indent: usize, tab: bool) -> Vec<u8> {
    if tab {
        b"\t".to_vec()
    } else {
        vec![b' '; indent.max(1)]
    }
}

#[cfg(any(feature = "fmt-json", feature = "fmt-xml"))]
pub(crate) fn detect_indent_step_in(
    tree: &CstTree,
    mut node: NodeId,
    mut accept: impl FnMut(&CstTree, NodeId) -> bool,
    mut base_of: impl FnMut(&CstTree, NodeId) -> Vec<u8>,
) -> Vec<u8> {
    while !node.is_none() {
        if accept(tree, node)
            && let Some(ci) = detect_indent(tree, node)
        {
            let own = base_of(tree, node);
            if let Some(step) = ci.strip_prefix(own.as_slice())
                && !step.is_empty()
            {
                return step.to_vec();
            }
            if !ci.is_empty() {
                return ci;
            }
        }
        node = tree.parent_of(node);
    }
    b"  ".to_vec()
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml"))]
#[inline]
pub(crate) fn validate_comment_ctrl(body: &str) -> Result<(), EditError> {
    if body
        .bytes()
        .any(|b| b < 0x20 && !matches!(b, b'\t' | b'\r' | b'\n'))
    {
        return Err(EditError::UnspellableValue);
    }
    Ok(())
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml"))]
#[inline]
pub(crate) fn record_token_comments_to_facts(
    tree: &CstTree,
    facts: &mut TreeFacts,
    tid: TokenId,
    tape_idx: u32,
) {
    if tree.token(tid).is_some_and(|t| t.has_comment()) {
        record_token_comments_to_facts_cold(tree, facts, tid, tape_idx);
    }
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml"))]
#[cold]
fn record_token_comments_to_facts_cold(
    tree: &CstTree,
    facts: &mut TreeFacts,
    tid: TokenId,
    tape_idx: u32,
) {
    for &p in tree
        .leading_trivia(tid)
        .iter()
        .chain(tree.trailing_trivia(tid))
    {
        if p.kind().is_comment() {
            let span = if p.is_synth() {
                let Some(s) = facts.push_arena(tree.trivia_bytes(p)) else {
                    continue;
                };
                s
            } else {
                FactSpan::source(u64::from(p.offset()), p.len())
            };
            facts.push(tape_idx, FactKind::Comment(span));
        }
    }
}

/// Iteratively serializes any projected [`TreeTape`] (JSON, YAML, or XML) into strict JSON bytes.
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
pub(crate) fn emit_tape_json(tape: &TreeTape<'_>, out: &mut Vec<u8>) -> Result<(), EditError> {
    let nodes = tape.nodes();
    let Some(&root) = nodes.first() else {
        return Ok(());
    };
    enum Act<'a> {
        Val(usize),
        Elem(usize),
        Seq(usize, usize, bool, bool),
        Lit(&'static [u8]),
        Key(&'a [u8]),
        StrOwned(Vec<u8>),
    }
    fn push_list<'a>(stack: &mut Vec<Act<'a>>, items: Vec<Act<'a>>) {
        if items.len() == 1 {
            stack.extend(items);
            return;
        }
        stack.push(Act::Lit(b"]"));
        for (i, act) in items.into_iter().enumerate().rev() {
            stack.push(act);
            if i > 0 {
                stack.push(Act::Lit(b", "));
            }
        }
        stack.push(Act::Lit(b"["));
    }
    let mut stack: Vec<Act<'_>> = Vec::with_capacity(32);
    if matches!(root.kind(), Some(NodeKind::Document | NodeKind::Element)) {
        let root_elem = if root.kind() == Some(NodeKind::Element) {
            0
        } else {
            let (end, mut cur, mut found) = (root.n() as usize, 1usize, None);
            while cur < end && cur < nodes.len() {
                let n = nodes[cur];
                if n.kind() == Some(NodeKind::Element) {
                    found = Some(cur);
                    break;
                }
                cur = if n.kind() == Some(NodeKind::String) && n.role() == Some(NodeRole::Key) {
                    cur + 2
                } else {
                    next_tape_sibling(tape, cur)
                };
            }
            found.ok_or(EditError::InvalidTarget)?
        };
        let name = tape
            .raw_bytes(*nodes.get(root_elem + 1).ok_or(EditError::InvalidTarget)?)
            .ok_or(EditError::InvalidTarget)?;
        out.push(b'{');
        stack.extend([Act::Lit(b"}"), Act::Elem(root_elem), Act::Key(name)]);
    } else {
        stack.push(Act::Val(0));
    }
    let mut buf = Vec::new();
    let quote = |bytes: &[u8], out: &mut Vec<u8>| -> Result<(), EditError> {
        let s = core::str::from_utf8(bytes).map_err(|_| EditError::SyntaxError)?;
        format_quoted_string(s, QuoteStyle::Double, out);
        Ok(())
    };
    let mut emit_decoded_str = |n, out: &mut Vec<u8>| -> Result<(), EditError> {
        if !matches!(tape.decode_string(n, &mut buf), Some(Ok(()))) {
            return Err(EditError::SyntaxError);
        }
        quote(&buf, out)
    };
    while let Some(act) = stack.pop() {
        match act {
            Act::Lit(b) => out.extend_from_slice(b),
            Act::Key(name) => {
                quote(name, out)?;
                out.extend_from_slice(b": ");
            }
            Act::StrOwned(bytes) => quote(&bytes, out)?,
            Act::Seq(_, 0, obj, _) => out.push(if obj { b'}' } else { b']' }),
            Act::Seq(cur, rem, obj, first) => {
                if !first {
                    out.extend_from_slice(b", ");
                }
                let val_idx = if obj {
                    let kn = *nodes.get(cur).ok_or(EditError::InvalidTarget)?;
                    match kn.kind() {
                        Some(NodeKind::String) => emit_decoded_str(kn, out)?,
                        Some(NodeKind::Number) => {
                            quote(tape.raw_bytes(kn).ok_or(EditError::InvalidTarget)?, out)?
                        }
                        Some(NodeKind::True) => out.extend_from_slice(b"\"true\""),
                        Some(NodeKind::False) => out.extend_from_slice(b"\"false\""),
                        Some(NodeKind::Null) => out.extend_from_slice(b"\"null\""),
                        _ => return Err(EditError::UnspellableValue),
                    }
                    out.extend_from_slice(b": ");
                    cur + 1
                } else {
                    cur
                };
                stack.push(Act::Seq(
                    next_tape_sibling(tape, val_idx),
                    rem - 1,
                    obj,
                    false,
                ));
                stack.push(Act::Val(val_idx));
            }
            Act::Val(idx) => {
                let node = *nodes.get(idx).ok_or(EditError::InvalidTarget)?;
                match node.kind().ok_or(EditError::InvalidTarget)? {
                    NodeKind::Null => out.extend_from_slice(b"null"),
                    NodeKind::True => out.extend_from_slice(b"true"),
                    NodeKind::False => out.extend_from_slice(b"false"),
                    NodeKind::Number => {
                        out.extend_from_slice(tape.raw_bytes(node).ok_or(EditError::InvalidTarget)?)
                    }
                    NodeKind::Float => {
                        let f = f64::from_bits(node.lo());
                        if !f.is_finite() {
                            return Err(EditError::UnspellableValue);
                        }
                        out.extend_from_slice(alloc::format!("{f}").as_bytes());
                    }
                    NodeKind::String => emit_decoded_str(node, out)?,
                    k @ (NodeKind::Array | NodeKind::Object) => {
                        let obj = k == NodeKind::Object;
                        let rem = tape
                            .container_len(idx as u32)
                            .ok_or(EditError::InvalidTarget)?
                            as usize;
                        out.push(if obj { b'{' } else { b'[' });
                        stack.push(Act::Seq(idx + 1, rem, obj, true));
                    }
                    _ => return Err(EditError::UnspellableValue),
                }
            }
            Act::Elem(elem_idx) => {
                let end =
                    elem_idx + nodes.get(elem_idx).ok_or(EditError::InvalidTarget)?.n() as usize;
                let (mut groups, mut entries, mut text_runs) = (
                    BTreeMap::<&[u8], usize>::new(),
                    Vec::<Option<(&[u8], Vec<usize>)>>::new(),
                    Vec::<Vec<u8>>::new(),
                );
                let (mut has_child, mut in_text, mut cur) = (false, false, elem_idx + 2);
                while cur < end {
                    let n = nodes[cur];
                    match n.kind() {
                        Some(NodeKind::String) if n.role() == Some(NodeRole::Key) => cur += 2,
                        Some(NodeKind::Element) => {
                            (has_child, in_text) = (true, false);
                            let cname = tape
                                .raw_bytes(*nodes.get(cur + 1).ok_or(EditError::InvalidTarget)?)
                                .ok_or(EditError::InvalidTarget)?;
                            if let Some(&pos) = groups.get(cname) {
                                if let Some((_, list)) = &mut entries[pos] {
                                    list.push(cur);
                                }
                            } else {
                                groups.insert(cname, entries.len());
                                entries.push(Some((cname, vec![cur])));
                            }
                            cur += n.n() as usize;
                        }
                        Some(NodeKind::Text) => {
                            if !in_text {
                                if text_runs.is_empty() {
                                    entries.push(None);
                                }
                                text_runs.push(Vec::new());
                                in_text = true;
                            }
                            if let Some(run) = text_runs.last_mut() {
                                run.extend_from_slice(
                                    tape.raw_bytes(n).ok_or(EditError::InvalidTarget)?,
                                );
                            }
                            cur += 1;
                        }
                        _ => cur += 1,
                    }
                }
                if !has_child {
                    if let Some(first) = text_runs.first() {
                        quote(first, out)?;
                    } else {
                        out.extend_from_slice(b"null");
                    }
                    continue;
                }
                out.push(b'{');
                stack.push(Act::Lit(b"}"));
                for (ei, entry) in entries.into_iter().enumerate().rev() {
                    let key = match entry {
                        Some((name, idxs)) => {
                            push_list(&mut stack, idxs.into_iter().map(Act::Elem).collect());
                            name
                        }
                        None => {
                            push_list(&mut stack, text_runs.drain(..).map(Act::StrOwned).collect());
                            b"#text"
                        }
                    };
                    stack.push(Act::Key(key));
                    if ei > 0 {
                        stack.push(Act::Lit(b", "));
                    }
                }
            }
        }
    }
    Ok(())
}
