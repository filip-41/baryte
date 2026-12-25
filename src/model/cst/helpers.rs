//! Cross-format CST editing helpers shared by the JSON, YAML, and XML drivers.

#![forbid(unsafe_code)]

use alloc::{vec, vec::Vec};

use crate::model::TreeTape;
use crate::model::cst::driver::HoistedComment;
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
use crate::model::cst::driver::Position;
use crate::model::cst::editor::BatchEditor;
use crate::model::cst::layout::EditError as EE;
#[cfg(feature = "fmt-json")]
use crate::model::cst::layout::QuoteStyle;
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
use crate::model::cst::tree::node_flags as NF;
use crate::model::cst::tree::{ChildId, CstTree, NodeId, TokenId, TriviaKind as TrK, TriviaPiece};
#[cfg(any(feature = "fmt-json", feature = "fmt-xml"))]
use crate::model::cst::trivia::detect_indent;
#[cfg(any(
    feature = "fmt-json",
    feature = "fmt-yaml",
    feature = "fmt-xml",
    feature = "fmt-toml",
    feature = "fmt-hcl",
    feature = "fmt-ini",
    feature = "fmt-dotenv",
    feature = "fmt-properties",
    feature = "fmt-lua"
))]
use crate::model::cst::trivia::detect_newline_style_opt;
use crate::model::cst::trivia::{CommentPolicy, classify_item_leading};
#[cfg(any(
    feature = "fmt-json",
    feature = "fmt-yaml",
    feature = "fmt-toml",
    feature = "fmt-hcl",
    feature = "fmt-ini",
    feature = "fmt-dotenv",
    feature = "fmt-properties",
    feature = "fmt-lua"
))]
use crate::model::cst::{SyntaxKind as SK, TokenKind as TK};
#[cfg(any(
    feature = "fmt-json",
    feature = "fmt-yaml",
    feature = "fmt-toml",
    feature = "fmt-hcl",
    feature = "fmt-ini",
    feature = "fmt-dotenv",
    feature = "fmt-properties",
    feature = "fmt-lua"
))]
use crate::model::facts::{FactKind, FactSpan, TreeFacts};
#[cfg(feature = "fmt-json")]
use crate::model::write::write_quoted_escaped_str;
#[cfg(any(feature = "fmt-yaml", feature = "fmt-xml"))]
use crate::model::write::{JsonSink, WriteError, write_tape_json};

macro_rules! crate_helpers {
    ($($(#[$m:meta])* fn $name:ident($($a:ident : $t:ty),* $(,)?) $(-> $r:ty)? = $b:expr;)*) => {$(
        $(#[$m])* pub(crate) fn $name($($a: $t),*) $(-> $r)? { $b }
    )*};
}

crate_helpers!(
    /// Byte length of the line break (`\r\n` -> 2, `\n`/`\r` -> 1) at `src[i]`.
    #[inline] fn eol_len(src: &[u8], i: usize) -> usize = 1 + usize::from(src[i] == b'\r' && src.get(i + 1) == Some(&b'\n'));
    #[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-toml", feature = "fmt-hcl", feature = "fmt-ini", feature = "fmt-dotenv", feature = "fmt-properties", feature = "fmt-lua"))]
    #[inline] fn hex_nibble(b: u8) -> u8 = match b { b'0'..=b'9' => b - b'0', b'a'..=b'f' => b - b'a' + 10, b'A'..=b'F' => b - b'A' + 10, _ => 0xFF };
    #[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-toml", feature = "fmt-hcl", feature = "fmt-ini", feature = "fmt-dotenv", feature = "fmt-properties", feature = "fmt-lua"))]
    #[inline] fn synth_tok(ed: &mut BatchEditor<'_>, kind: TK, flags: u8, b: &[u8], l: &[TriviaPiece], t: &[TriviaPiece]) -> Result<ChildId, EE> = Ok(ChildId::token(ed.alloc_synth_token(kind, flags, b, l, t)?)?);
    /// Length of `pieces` with any trailing horizontal-whitespace trivia omitted.
    #[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
    #[inline] fn strip_trailing_hws_len(pieces: &[TriviaPiece]) -> usize = { let mut e = pieces.len(); while e > 0 && pieces[e - 1].kind().is_horizontal_ws() { e -= 1; } e };
    #[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
    #[inline] fn pop_trailing_hws(pieces: &mut Vec<TriviaPiece>) = pieces.truncate(strip_trailing_hws_len(pieces));
    #[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
    fn clone_trivia(ed: &mut BatchEditor<'_>, src: &CstTree, pieces: &[TriviaPiece]) -> Result<Vec<TriviaPiece>, EE> = pieces.iter().map(|&p| Ok(ed.make_synth_trivia(p.kind(), src.trivia_bytes(p))?)).collect();
    #[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
    fn clone_trivia_self(ed: &mut BatchEditor<'_>, pieces: &[TriviaPiece]) -> Result<Vec<TriviaPiece>, EE> = pieces.iter().map(|&p| { let b = ed.tree().trivia_bytes(p).to_vec(); Ok(ed.make_synth_trivia(p.kind(), &b)?) }).collect();
    #[cfg(feature = "fmt-json")]
    fn pre_comma_last_token(tree: &CstTree, entry_nid: NodeId, skip_tok: Option<TokenId>) -> Option<TokenId> = edge_non_skip_token(tree, entry_nid, skip_tok, true);
    fn apply_hoisted_comment(ed: &mut BatchEditor<'_>, hoisted: Option<&HoistedComment>) = if let Some(h) = hoisted { let mut c = h.pieces.clone(); c.extend_from_slice(ed.tree().leading_trivia(h.token)); ed.set_lead(h.owner, h.token, c); };
    #[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml", feature = "fmt-toml", feature = "fmt-hcl", feature = "fmt-ini", feature = "fmt-dotenv", feature = "fmt-properties", feature = "fmt-lua"))]
    fn detect_newline_with_ancestors(tree: &CstTree, cur: NodeId) -> &'static [u8] = { let mut c = cur; while !c.is_none() { if let Some(nl) = detect_newline_style_opt(tree, c) { return nl; } c = tree.parent_of(c); } b"\n" };
    #[inline] fn next_tape_sibling(tape: &TreeTape<'_>, idx: usize) -> usize = match tape.nodes().get(idx) { Some(n) if n.is_container() => idx + n.n() as usize, _ => idx + 1 };
    #[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml", feature = "fmt-toml", feature = "fmt-hcl", feature = "fmt-ini", feature = "fmt-dotenv", feature = "fmt-properties", feature = "fmt-lua"))]
    #[inline] fn has_nl(trivia: &[TriviaPiece]) -> bool = trivia.iter().any(|p| p.kind() == TrK::Newline);
    #[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml", feature = "fmt-toml", feature = "fmt-hcl", feature = "fmt-ini", feature = "fmt-dotenv", feature = "fmt-properties", feature = "fmt-lua"))]
    #[inline] fn has_comment(trivia: &[TriviaPiece]) -> bool = trivia.iter().any(|p| p.kind().is_comment());
    #[cfg(feature = "fmt-yaml")]
    #[inline] fn ends_with_nl_byte(bytes: &[u8]) -> bool = matches!(bytes.last(), Some(b'\n' | b'\r'));
    #[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml", feature = "fmt-toml", feature = "fmt-hcl", feature = "fmt-lua"))]
    fn node_outer_trivia(tree: &CstTree, nid: NodeId) -> (Vec<TriviaPiece>, Vec<TriviaPiece>) = (tree.first_token(nid).map(|t| tree.leading_trivia(t).to_vec()).unwrap_or_default(), tree.last_token(nid).map(|t| tree.trailing_trivia(t).to_vec()).unwrap_or_default());
    #[cfg(any(feature = "fmt-json", feature = "fmt-xml"))]
    #[inline] fn make_indent_step(indent: usize, tab: bool) -> Vec<u8> = if tab { b"\t".to_vec() } else { vec![b' '; indent.max(1)] };
    #[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-toml", feature = "fmt-hcl", feature = "fmt-ini", feature = "fmt-dotenv", feature = "fmt-properties", feature = "fmt-lua"))]
    #[inline] fn validate_comment_ctrl(body: &str) -> Result<(), EE> = if body.bytes().any(|b| b < 0x20 && !matches!(b, b'\t' | b'\r' | b'\n')) { Err(EE::UnspellableValue) } else { Ok(()) };
    #[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-toml", feature = "fmt-hcl", feature = "fmt-ini", feature = "fmt-dotenv", feature = "fmt-properties", feature = "fmt-lua"))]
    #[inline] fn record_token_comments_to_facts(tree: &CstTree, facts: &mut TreeFacts, tid: TokenId, tape_idx: u32) = if tree.token(tid).is_some_and(|t| t.has_comment()) { record_token_comments_to_facts_cold(tree, facts, tid, tape_idx); };
);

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
            return if hex.iter().any(|b| matches!(b, b'A'..=b'F')) {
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
) -> Result<(), EE> {
    let mut kids = ed.tree().children_of(container).to_vec();
    for (&slot, &nid) in slots.iter().zip(reordered) {
        kids[slot] = ChildId::node(nid)?;
    }
    let len = kids.len();
    ed.splice_children(container, 0..len, kids);
    Ok(())
}

/// Converts an unsigned base-`base` (`8` or `16`) ASCII digit slice into decimal ASCII bytes.
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml"))]
pub(crate) fn radix_to_decimal(src: &[u8], base: u32, out: &mut Vec<u8>) -> Result<(), EE> {
    const LIMB_BASE: u64 = 1_000_000_000;
    let mut limbs = vec![0u32];
    for &b in src {
        let d = hex_nibble(b);
        if u32::from(d) >= base {
            return Err(EE::SyntaxError);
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
) -> Result<Option<Vec<u8>>, EE> {
    let find_eol = |s: &[u8]| {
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
        let (line, body) = (&raw[pos..pos + step], &raw[pos..pos + body_len]);
        let lead_spaces = body.iter().take_while(|&&b| b == b' ').count();
        if lead_spaces == body.len() {
            out.extend_from_slice(line);
        } else {
            let shifted = match clamp_min {
                Some(min_col) => (lead_spaces as isize + delta).max(min_col as isize) as usize,
                None => {
                    usize::try_from(lead_spaces as isize + delta).map_err(|_| EE::LayoutConflict)?
                }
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
pub(crate) fn validate_permutation(len: usize, new_order: &[usize]) -> Result<(), EE> {
    if new_order.len() != len {
        return Err(EE::InvalidTarget);
    }
    let mut seen = vec![false; len];
    for &ord in new_order {
        if ord >= len || core::mem::replace(&mut seen[ord], true) {
            return Err(EE::InvalidTarget);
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
    resolve_anchor: impl FnOnce(&CstTree, ChildId) -> Result<usize, EE>,
) -> Result<usize, EE> {
    match pos {
        Position::First => Ok(first_slot),
        Position::Last => Ok(end_slot),
        Position::At(i) if i < slots.len() => Ok(slots[i]),
        Position::At(i) if i == slots.len() => Ok(end_slot),
        Position::At(_) => Err(EE::NotFound),
        Position::Before(a) | Position::After(a) => {
            if !tree.is_child_reachable_from_root(a) {
                return Err(EE::NotFound);
            }
            Ok(resolve_anchor(tree, a)? + usize::from(matches!(pos, Position::After(_))))
        }
    }
}

#[cfg(any(
    feature = "fmt-json",
    feature = "fmt-yaml",
    feature = "fmt-toml",
    feature = "fmt-hcl"
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn replace_single_token(
    ed: &mut BatchEditor<'_>,
    owner: NodeId,
    slot: usize,
    tid: TokenId,
    kind: TK,
    flags: u8,
    bytes: Vec<u8>,
    trailing_override: Option<Vec<TriviaPiece>>,
) -> Result<(), EE> {
    let old = *ed.tree().token(tid).ok_or(EE::InvalidTarget)?;
    if kind == old.token_kind() && flags == old.flags {
        ed.replace_token_bytes_in(owner, tid, bytes);
        if let Some(tr) = trailing_override {
            ed.set_trail(owner, tid, tr);
        }
    } else {
        let l = ed.tree().leading_trivia(tid).to_vec();
        let t = trailing_override.unwrap_or_else(|| ed.tree().trailing_trivia(tid).to_vec());
        let repl = synth_tok(ed, kind, flags, &bytes, &l, &t)?;
        ed.replace_subtree(owner, slot, repl);
    }
    Ok(())
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
fn edge_non_skip_token(
    tree: &CstTree,
    root: NodeId,
    skip_tok: Option<TokenId>,
    from_right: bool,
) -> Option<TokenId> {
    if skip_tok.is_none() {
        return if from_right {
            tree.last_token(root)
        } else {
            tree.first_token(root)
        };
    }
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
fn copy_or_override_trivia(
    ed: &mut BatchEditor<'_>,
    external_src: Option<&CstTree>,
    tid: TokenId,
    trailing: bool,
    override_with: Option<&[TriviaPiece]>,
) -> Result<Vec<TriviaPiece>, EE> {
    if let Some(ov) = override_with {
        return Ok(ov.to_vec());
    }
    fn slice(t: &CstTree, tid: TokenId, trailing: bool) -> &[TriviaPiece] {
        if trailing {
            t.trailing_trivia(tid)
        } else {
            t.leading_trivia(tid)
        }
    }
    match external_src {
        Some(src) => clone_trivia(ed, src, slice(src, tid, trailing)),
        None => {
            let pieces = slice(ed.tree(), tid, trailing).to_vec();
            clone_trivia_self(ed, &pieces)
        }
    }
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
) -> Result<NodeId, EE> {
    let (first_tok, last_tok) = {
        let s = external_src.unwrap_or_else(|| ed.tree());
        (
            edge_non_skip_token(s, root, skip_tok, false),
            edge_non_skip_token(s, root, skip_tok, true),
        )
    };
    let mut stack = vec![(root, 0usize, Vec::<ChildId>::new())];
    while let Some((src_nid, next, built)) = stack.last_mut() {
        if let Some(c) = external_src
            .unwrap_or_else(|| ed.tree())
            .children_of(*src_nid)
            .get(*next)
            .copied()
        {
            *next += 1;
            if let Some(tid) = c.as_token() {
                if Some(tid) == skip_tok {
                    continue;
                }
                let (kind, flags, bytes) = {
                    let s = external_src.unwrap_or_else(|| ed.tree());
                    let tok = s.token(tid).ok_or(EE::InvalidTarget)?;
                    (tok.token_kind(), tok.flags, s.token_bytes(tid).to_vec())
                };
                let lead = copy_or_override_trivia(
                    ed,
                    external_src,
                    tid,
                    false,
                    (Some(tid) == first_tok).then_some(outer_lead),
                )?;
                let trail = copy_or_override_trivia(
                    ed,
                    external_src,
                    tid,
                    true,
                    (Some(tid) == last_tok).then_some(outer_trail),
                )?;
                built.push(ed.synth_tok(kind, flags, &bytes, &lead, &trail)?);
            } else if let Some(cnid) = c.as_node() {
                stack.push((cnid, 0, Vec::new()));
            }
        } else {
            let (done, _, done_kids) = stack.pop().ok_or(EE::InvalidTarget)?;
            let sn = *external_src
                .unwrap_or_else(|| ed.tree())
                .node(done)
                .ok_or(EE::InvalidTarget)?;
            let nid = ed.alloc_synth_node(
                sn.syntax_kind(),
                sn.flags & !(NF::DIRTY | NF::SUBTREE_DIRTY),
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
    Err(EE::InvalidTarget)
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

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml"))]
pub(crate) fn resolve_value_node(
    tree: &CstTree,
    cid: ChildId,
    entry_val: impl FnOnce(&CstTree, NodeId) -> Option<NodeId>,
) -> Result<NodeId, EE> {
    let nid = cid.as_node().ok_or(EE::InvalidTarget)?;
    let kind = tree.kind_of(nid).ok_or(EE::InvalidTarget)?;
    if kind.is_entry_or_item() {
        return entry_val(tree, nid).ok_or(EE::InvalidTarget);
    }
    if !(kind.is_collection() || matches!(kind, SK::SCALAR | SK::YAML_ALIAS)) {
        return Err(EE::InvalidTarget);
    }
    let parent = tree.parent_of(nid);
    if tree.kind_of(parent).is_some_and(SK::is_entry_or_item)
        && entry_val(tree, parent) != Some(nid)
    {
        return Err(EE::InvalidTarget);
    }
    Ok(nid)
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml"))]
pub(crate) fn resolve_entry_in_container(
    tree: &CstTree,
    cid: ChildId,
) -> Result<(NodeId, usize, NodeId), EE> {
    let entry_nid = if let Some(nid) = cid.as_node() {
        if tree
            .kind_of(nid)
            .ok_or(EE::InvalidTarget)?
            .is_entry_or_item()
        {
            nid
        } else {
            let p = tree.parent_of(nid);
            tree.kind_of(p)
                .is_some_and(SK::is_entry_or_item)
                .then_some(p)
                .ok_or(EE::InvalidTarget)?
        }
    } else if let Some(tid) = cid.as_token() {
        let mut cur = tree.find_token_parent(tid).ok_or(EE::InvalidTarget)?;
        loop {
            let k = tree.kind_of(cur).ok_or(EE::InvalidTarget)?;
            if k.is_entry_or_item() {
                break cur;
            }
            if k.is_collection() {
                return Err(EE::InvalidTarget);
            }
            cur = tree.parent_of(cur);
        }
    } else {
        return Err(EE::InvalidTarget);
    };
    let (container, idx) = node_parent_and_slot(tree, entry_nid)?;
    Ok((container, idx, entry_nid))
}

#[cfg(feature = "fmt-json")]
#[inline]
pub(crate) fn format_quoted_string(s: &str, quote: QuoteStyle, out: &mut Vec<u8>) {
    write_quoted_escaped_str(s.as_bytes(), quote.byte(), false, out);
}

pub(crate) fn push_indent_trivia(
    ed: &mut BatchEditor<'_>,
    indent: &[u8],
    out: &mut Vec<TriviaPiece>,
) -> Result<(), EE> {
    let mut i = 0;
    while i < indent.len() {
        let (is_tab, start) = (indent[i] == b'\t', i);
        while i < indent.len() && (indent[i] == b'\t') == is_tab {
            i += 1;
        }
        out.push(ed.make_synth_trivia(
            if is_tab { TrK::Tab } else { TrK::Space },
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

#[cfg(any(
    feature = "fmt-json",
    feature = "fmt-yaml",
    feature = "fmt-xml",
    feature = "fmt-toml",
    feature = "fmt-hcl",
    feature = "fmt-ini",
    feature = "fmt-dotenv",
    feature = "fmt-properties",
    feature = "fmt-lua"
))]
pub(crate) fn node_parent_and_slot(tree: &CstTree, nid: NodeId) -> Result<(NodeId, usize), EE> {
    let parent = tree.parent_of(nid);
    if parent.is_none() {
        return Err(EE::InvalidTarget);
    }
    let cid = ChildId::node(nid)?;
    let slot = tree
        .children_of(parent)
        .iter()
        .position(|&c| c == cid)
        .ok_or(EE::NotFound)?;
    Ok((parent, slot))
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
pub(crate) fn ensure_trailing_nl(
    ed: &mut BatchEditor<'_>,
    owner: NodeId,
    tok: TokenId,
    nl: &[u8],
    strip_hws: bool,
) -> Result<bool, EE> {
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

#[cfg(any(
    feature = "fmt-json",
    feature = "fmt-yaml",
    feature = "fmt-toml",
    feature = "fmt-hcl",
    feature = "fmt-ini",
    feature = "fmt-dotenv",
    feature = "fmt-properties",
    feature = "fmt-lua"
))]
pub(crate) fn record_trivia_comments_to_facts(
    tree: &CstTree,
    facts: &mut TreeFacts,
    pieces: &[TriviaPiece],
    tape_idx: u32,
) {
    for &p in pieces {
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

#[cfg(any(
    feature = "fmt-json",
    feature = "fmt-yaml",
    feature = "fmt-toml",
    feature = "fmt-hcl",
    feature = "fmt-ini",
    feature = "fmt-dotenv",
    feature = "fmt-properties",
    feature = "fmt-lua"
))]
#[cold]
fn record_token_comments_to_facts_cold(
    tree: &CstTree,
    facts: &mut TreeFacts,
    tid: TokenId,
    tape_idx: u32,
) {
    record_trivia_comments_to_facts(tree, facts, tree.leading_trivia(tid), tape_idx);
    record_trivia_comments_to_facts(tree, facts, tree.trailing_trivia(tid), tape_idx);
}

/// Serializes any projected [`TreeTape`] (JSON, YAML, or XML) into strict JSON bytes.
#[cfg(any(feature = "fmt-yaml", feature = "fmt-xml"))]
pub(crate) fn emit_tape_json(tape: &TreeTape<'_>, out: &mut Vec<u8>) -> Result<(), EE> {
    let mut sink = JsonSink::compact_to(out, true);
    let mut scratch = Vec::new();
    write_tape_json(tape, &mut sink, &mut scratch, true)
        .and_then(|()| sink.flush_buf())
        .map_err(|e| match e {
            WriteError::BadOption("syntax") => EE::SyntaxError,
            WriteError::UnsupportedValue(_) => EE::UnspellableValue,
            _ => EE::InvalidTarget,
        })
}

#[cfg(any(
    feature = "fmt-toml",
    feature = "fmt-hcl",
    feature = "fmt-ini",
    feature = "fmt-dotenv",
    feature = "fmt-properties",
    feature = "fmt-lua"
))]
#[allow(dead_code)]
mod config {
    use super::*;
    use crate::host::ByteWrite;
    use crate::model::columnar::hash::hash_bytes;
    #[cfg(feature = "__columnar")]
    use crate::model::columnar::{ScalarValue as SV, TimeUnit};
    use crate::model::cst::driver::{DeleteOutcome, FactSelector, Position};
    use crate::model::cst::editor::TapeProvenance;
    use crate::model::cst::source::SpanRef;
    use crate::model::cst::tree::CstBuilder;
    use crate::model::cst::trivia::{CommentEditor, CommentStyle, leading_indent_bytes};
    use crate::model::facts::{FactMask, FactStyle};
    use crate::model::format::Duplicates;
    use crate::model::write::{
        WriteError, WriteOptions, WriteReport, present_facts, write_f64_json_bytes,
        write_i64_bytes, write_u64_bytes,
    };
    use crate::model::{
        DemandSink, Node, NodeKind as NK, NodeRole as NR, SinkAction, TapeSink, node_flags,
    };
    use alloc::{borrow::Cow, string::String};

    pub(crate) const CONFIG_HASH_SEED: u64 = 0x517c_c1b7_2722_0a95;
    pub(crate) const LINEAR_NAME_LIMIT: usize = 16;

    /// Deterministic zero-entropy open-addressed index over `&[u8]` keys.
    pub(crate) struct NameIndex(Vec<u32>);
    impl NameIndex {
        pub(crate) fn build<'a>(start: usize, end: usize, get: impl Fn(u32) -> &'a [u8]) -> Self {
            let mut idx = Self(vec![
                u32::MAX;
                ((end - start) * 4).next_power_of_two().max(64)
            ]);
            for i in start..end {
                idx.insert_slot(i as u32, get(i as u32));
            }
            idx
        }
        #[inline(always)]
        pub(crate) fn len(&self) -> usize {
            self.0.len()
        }
        #[inline(always)]
        pub(crate) fn insert_slot(&mut self, ei: u32, key: &[u8]) {
            let mask = self.0.len() - 1;
            let mut pos = (hash_bytes(key, CONFIG_HASH_SEED) as usize) & mask;
            while self.0[pos] != u32::MAX {
                pos = (pos + 1) & mask;
            }
            self.0[pos] = ei;
        }
        #[inline(always)]
        pub(crate) fn find<'a>(&self, key: &[u8], get: impl Fn(u32) -> &'a [u8]) -> Option<u32> {
            let mask = self.0.len() - 1;
            let mut pos = (hash_bytes(key, CONFIG_HASH_SEED) as usize) & mask;
            while self.0[pos] != u32::MAX {
                let ei = self.0[pos];
                if get(ei) == key {
                    return Some(ei);
                }
                pos = (pos + 1) & mask;
            }
            None
        }
    }

    /// Shared CST-to-`TreeTape` + `TreeFacts` + `TapeProvenance` builder for config projectors.
    pub(crate) struct CstTapeProjector<'t> {
        pub(crate) tree: &'t CstTree,
        pub(crate) sink: TapeSink<'t>,
        pub(crate) regs: <TapeSink<'t> as DemandSink>::Regs,
        pub(crate) facts: TreeFacts,
        pub(crate) prov: Vec<TapeProvenance>,
    }

    macro_rules! cfg_fns {
        ($($(#[$m:meta])* fn $name:ident $(<$($g:tt),*>)? ($($a:tt)*) $(-> $r:ty)? = $b:expr;)*) => {$(
            $(#[$m])* pub(crate) fn $name $(<$($g),*>)? ($($a)*) $(-> $r)? { $b }
        )*};
    }

    impl<'t> CstTapeProjector<'t> {
        cfg_fns!(
            fn new(tree: &'t CstTree, prov_cap: usize) -> Self = { let mut sink = TapeSink::new(tree.source().as_bytes()); let regs = sink.init_regs(); let mut facts = TreeFacts::new(); if let Some(eof) = tree.last_child_token(tree.root()).filter(|&t| tree.is_tok_kind(t, TK::EOF)) { record_token_comments_to_facts(tree, &mut facts, eof, 0); } Self { tree, sink, regs, facts, prov: Vec::with_capacity(prov_cap) } };
            #[inline] fn step(&mut self, res: (<TapeSink<'t> as DemandSink>::Regs, SinkAction)) -> Result<(), EE> = { self.regs = res.0; (res.1 == SinkAction::Continue).then_some(()).ok_or(EE::InvalidResult) };
            #[inline] fn open(&mut self, off: u64, nk: NK, cid: ChildId) -> Result<u32, EE> = { let i = self.prov.len() as u32; let r = self.sink.on_open(self.regs, off, nk, NR::Value); self.step(r)?; self.prov.push(TapeProvenance::Direct(cid)); Ok(i) };
            #[inline] fn open_styled(&mut self, off: u64, nk: NK, cst: NodeId, st: Option<FactStyle>) -> Result<u32, EE> = { let i = self.open(off, nk, ChildId::node(cst)?)?; if let Some(s) = st { self.facts.push(i, FactKind::Style(s)); } Ok(i) };
            #[inline] fn close(&mut self, off: u64, nk: NK) -> Result<(), EE> = { let r = self.sink.on_close(self.regs, off, nk); self.step(r) };
            #[inline] fn emit(&mut self, off: Option<u64>, b: &[u8], nk: NK, role: NR, fl: u16, cid: ChildId) -> Result<u32, EE> = { let i = self.prov.len() as u32; let r = match off { Some(o) => self.sink.on_scalar(self.regs, o, b.len() as u32, nk, role, fl), None => self.sink.on_scalar_bytes(self.regs, b, nk, role, fl) }; self.step(r)?; self.prov.push(TapeProvenance::Direct(cid)); Ok(i) };
            #[inline] fn emit_typed(&mut self, lo: u64, n: u32, nk: NK, role: NR, fl: u16, cid: ChildId) -> Result<u32, EE> = { let i = self.prov.len() as u32; let r = self.sink.on_typed_scalar(self.regs, lo, n, nk, role, fl); self.step(r)?; self.prov.push(TapeProvenance::Direct(cid)); Ok(i) };
            #[inline] fn str_val(&mut self, off: Option<u64>, b: &[u8], role: NR, extra: u16, cid: ChildId) -> Result<u32, EE> = self.emit(off, b, NK::String, role, extra | if b.is_ascii() { node_flags::PURE_ASCII } else { 0 }, cid);
            #[inline] fn comments(&mut self, tid: TokenId, ti: u32) = record_token_comments_to_facts(self.tree, &mut self.facts, tid, ti);
            #[inline] fn trivia_comments(&mut self, pieces: &[TriviaPiece], ti: u32) = record_trivia_comments_to_facts(self.tree, &mut self.facts, pieces, ti);
            fn finish(mut self, close_off: u64) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EE> = { self.sink.finish_regs(self.regs); let tape = self.sink.finish(close_off).map_err(|_| EE::InvalidResult)?; Ok((tape, (!self.facts.is_empty()).then(|| { self.facts.finalize(); self.facts }), self.prov)) };
        );
    }

    cfg_fns!(
        #[inline] fn is_hws(b: u8) -> bool = matches!(b, b' ' | b'\t');
        #[inline] fn push_utf8_bom_trivia(b: &mut CstBuilder) -> Result<usize, EE> = if b.source_bytes().starts_with(&[0xEF, 0xBB, 0xBF]) { b.push_src_trivia(TrK::Other, 0, 3)?; Ok(3) } else { Ok(0) };
        #[inline] fn push_hws_trivia(b: &mut CstBuilder, i: usize) -> Result<usize, EE> = { let mut i = i; loop { let s = b.source_bytes(); let Some(&ch) = s.get(i) else { return Ok(i) }; if !is_hws(ch) { return Ok(i); } let lo = i; i += 1 + s[i + 1..].iter().take_while(|&&c| c == ch).count(); b.push_src_trivia(if ch == b'\t' { TrK::Tab } else { TrK::Space }, lo, i - lo)?; } };
        #[inline] fn push_eol_trivia(b: &mut CstBuilder, i: usize) -> Result<usize, EE> = { let s = b.source_bytes(); if i < s.len() && matches!(s[i], b'\n' | b'\r') { let l = eol_len(s, i); b.push_src_trivia(TrK::Newline, i, l)?; return Ok(i + l); } Ok(i) };
        #[inline] fn push_line_comment_trivia(b: &mut CstBuilder, p: usize) -> Result<usize, EE> = { let s = b.source_bytes(); let ce = s[p..].iter().position(|&c| matches!(c, b'\n' | b'\r')).map_or(s.len(), |d| p + d); b.push_src_trivia(TrK::LineComment, p, ce - p)?; push_eol_trivia(b, ce) };
        #[inline] fn push_src_tok(b: &mut CstBuilder, k: TK, fl: u8, lo: usize, hi: usize, tr: (u32, u32, u32)) -> Result<(), EE> = { b.push_token_marked(k, fl, SpanRef::source(lo, hi - lo)?, tr.0, tr.1, tr.2)?; Ok(()) };
        #[inline] fn push_src_leaf(b: &mut CstBuilder, k: TK, fl: u8, lo: usize, hi: usize, t0: u32) -> Result<(), EE> = { let t1 = b.mark_trivia(); b.push_leaf_node_marked(SK::SCALAR, 0, k, fl, SpanRef::source(lo, hi - lo)?, (t0, t0, t1))?; Ok(()) };
        #[inline] fn parse_hex_u32(b: &[u8], n: usize) -> Option<u32> = b.get(..n)?.iter().try_fold(0u32, |v, &c| { let d = hex_nibble(c); (d < 16).then_some((v << 4) | u32::from(d)) });
        fn decode_unicode_escape(b: &[u8], i: usize) -> Result<(char, usize), EE> = { let hi = parse_hex_u32(&b[i + 2..], 4).ok_or(EE::SyntaxError)?; if !(0xD800..=0xDBFF).contains(&hi) { return Ok((char::from_u32(hi).ok_or(EE::SyntaxError)?, 6)); } let lo = (b.get(i + 6..i + 8) == Some(b"\\u")).then(|| parse_hex_u32(&b[i + 8..], 4)).flatten().filter(|v| (0xDC00..=0xDFFF).contains(v)).ok_or(EE::SyntaxError)?; Ok((char::from_u32(0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)).ok_or(EE::SyntaxError)?, 12)) };
        #[inline] fn next_utf8_char(src: &[u8], i: usize) -> Option<char> = match core::str::from_utf8(&src[i..(i + 4).min(src.len())]) { Ok(s) => s.chars().next(), Err(e) if e.valid_up_to() > 0 => core::str::from_utf8(&src[i..i + e.valid_up_to()]).ok()?.chars().next(), Err(_) => None };
        fn write_u_escape(cp: u32, upper: bool, out: &mut Vec<u8>) = { let h = if upper { b"0123456789ABCDEF" } else { b"0123456789abcdef" }; let (p, n) = if cp <= 0xFFFF { (b'u', 4) } else { (b'U', 8) }; out.extend_from_slice(&[b'\\', p]); for sh in (0..n).rev() { out.push(h[((cp >> (sh * 4)) & 0xF) as usize]); } };
        fn write_escaped_u_str(s: &[u8], ascii: bool, toml_mode: bool, esc_tpl: bool, out: &mut Vec<u8>) = { let mut i = 0; while i < s.len() { match s[i] { b'"' => out.extend_from_slice(b"\\\""), b'\\' => out.extend_from_slice(b"\\\\"), b'\t' => out.extend_from_slice(b"\\t"), b'\n' => out.extend_from_slice(b"\\n"), b'\r' => out.extend_from_slice(b"\\r"), 0x08 if toml_mode => out.extend_from_slice(b"\\b"), 0x0C if toml_mode => out.extend_from_slice(b"\\f"), b @ (b'$' | b'%') if esc_tpl && s.get(i + 1) == Some(&b'{') => { out.push(b); out.push(b); } b @ (0x00..=0x1F | 0x7F) => write_u_escape(u32::from(b), toml_mode, out), b @ 0x20..=0x7E => out.push(b), b => { if let Some(ch) = next_utf8_char(s, i) { if ascii { write_u_escape(ch as u32, toml_mode, out); } else { out.extend_from_slice(&s[i..i + ch.len_utf8()]); } i += ch.len_utf8(); continue; } write_u_escape(u32::from(b), toml_mode, out); } } i += 1; } };
        #[inline] fn decode_tape_raw_or_alloc<'a>(tape: &'a TreeTape<'_>, n: Node, buf: &'a mut Vec<u8>) -> &'a [u8] = if (n.flags() & node_flags::NEEDS_DECODE) == 0 { tape.raw_bytes(n).unwrap_or(&[]) } else { buf.clear(); let _ = tape.decode_string(n, buf); buf.as_slice() };
        fn resolve_child_slot(tree: &CstTree, c: NodeId, slots: &[usize], first: usize, end: usize, pos: Position) -> Result<usize, EE> = match pos { Position::First => Ok(first), Position::Last => Ok(end), Position::At(i) if i < slots.len() => Ok(slots[i]), Position::At(i) if i == slots.len() => Ok(end), Position::At(_) => Err(EE::NotFound), Position::Before(a) | Position::After(a) => { let mut cur = a.as_node().ok_or(EE::InvalidTarget)?; while !cur.is_none() && tree.parent_of(cur) != c { cur = tree.parent_of(cur); } let s = tree.children_of(c).iter().position(|&ch| ch.as_node() == Some(cur)).ok_or(EE::NotFound)?; Ok(s + usize::from(matches!(pos, Position::After(_)))) } };
        fn resolve_entry_by_kind(tree: &CstTree, target: ChildId, is_entry: impl Fn(SK) -> bool, unwrap: impl Fn(SK) -> bool) -> Result<(NodeId, usize, NodeId), EE> = { let mut cur = target.as_node().ok_or(EE::InvalidTarget)?; if tree.kind_of(cur).is_some_and(unwrap) { cur = tree.parent_of(cur); }; if !tree.kind_of(cur).is_some_and(is_entry) { return Err(EE::InvalidTarget); } let (p, s) = node_parent_and_slot(tree, cur).map_err(|_| EE::InvalidTarget)?; Ok((p, s, cur)) };
        #[inline] fn slot_ends_nl(t: &CstTree, p: NodeId, s: usize) -> bool = t.children_of(p).get(s).copied().is_none_or(|c| c.as_token().or_else(|| c.as_node().and_then(|n| t.last_token(n))).is_some_and(|x| has_nl(t.trailing_trivia(x))));
        fn ensure_slot_nl(ed: &mut BatchEditor<'_>, p: NodeId, s: usize, nl: &[u8]) -> Result<(), EE> = { if let Some(c) = ed.tree().children_of(p).get(s).copied() && let Some((o, t)) = c.as_token().map(|t| (p, t)).or_else(|| c.as_node().and_then(|n| ed.tree().last_token_with_owner(n))) && !has_nl(ed.tree().trailing_trivia(t)) { let mut tr = ed.tree().trailing_trivia(t).to_vec(); tr.push(ed.nl(nl)?); ed.set_trail(o, t, tr); } Ok(()) };
        fn ensure_node_nl(ed: &mut BatchEditor<'_>, node: NodeId, nl: &[u8]) -> Result<(), EE> = { if let Some((o, lt)) = ed.tree().last_token_with_owner(node) && !has_nl(ed.tree().trailing_trivia(lt)) { let mut nt = ed.tree().trailing_trivia(lt).to_vec(); nt.push(ed.nl(nl)?); ed.set_trail(o, lt, nt); } Ok(()) };
        fn ensure_nonfinal_nls(ed: &mut BatchEditor<'_>, nodes: &[NodeId], nl: &[u8]) -> Result<(), EE> = { for &n in &nodes[..nodes.len().saturating_sub(1)] { ensure_node_nl(ed, n, nl)?; } Ok(()) };
        fn ensure_prev_newline(ed: &mut BatchEditor<'_>, c: NodeId, slot: usize, nl: &[u8]) -> Result<(), EE> = { if let Some(prev) = ed.tree().children_of(c)[..slot].iter().rev().find_map(|x| x.as_node()) { ensure_node_nl(ed, prev, nl)?; } Ok(()) };
        fn file_prefix_len(tree: &CstTree, lead: &[TriviaPiece], directive: bool) -> usize = { let mut k = usize::from(lead.first().is_some_and(|&p| p.kind() == TrK::Other && tree.trivia_bytes(p) == [0xEF, 0xBB, 0xBF])); if directive { let ds = k; while lead.get(k).is_some_and(|p| p.kind() == TrK::Directive) { k += 1; } if k > ds && lead.get(k).is_some_and(|p| p.kind() == TrK::Newline) { k += 1; } } k };
        fn capture_file_prefix(tree: &CstTree, directive: bool) -> Option<(NodeId, TokenId)> = tree.first_token_with_owner(tree.root()).filter(|&(_, t)| file_prefix_len(tree, tree.leading_trivia(t), directive) > 0);
        fn transfer_file_prefix(tree: &mut CstTree, old: Option<(NodeId, TokenId)>, directive: bool, nl: &[u8]) -> Result<(), EE> = { let Some((oo, ot)) = old else { return Ok(()) }; let Some((no, nt)) = tree.first_token_with_owner(tree.root()) else { return Ok(()) }; if (oo, ot) == (no, nt) { return Ok(()); } let old_lead = tree.leading_trivia(ot).to_vec(); let k = file_prefix_len(tree, &old_lead, directive); if k == 0 { return Ok(()); } let mut pfx = old_lead[..k].to_vec(); let has_dir = directive && pfx.iter().any(|p| p.kind() == TrK::Directive); BatchEditor::run(tree, |ed| { ed.set_lead(oo, ot, old_lead[k..].to_vec()); let cur = ed.tree().leading_trivia(nt).to_vec(); if file_prefix_len(ed.tree(), &cur, directive) == 0 { if has_dir && !pfx.last().is_some_and(|p| p.kind() == TrK::Newline) && !ed.tree().is_tok_kind(nt, TK::EOF) { pfx.push(ed.nl(nl)?); } pfx.extend_from_slice(&cur); ed.set_lead(no, nt, pfx); } Ok(()) }) };
        fn next_token_same_line(tree: &CstTree, owner: NodeId, tid: TokenId, trail: &[TriviaPiece]) -> bool = { if has_nl(trail) { return false; } let Ok(tc) = ChildId::token(tid) else { return false }; let Some(pos) = tree.children_of(owner).iter().position(|&c| c == tc) else { return false }; let Some((_, nt)) = find_next_token_in_doc(tree, owner, pos) else { return false }; if tree.is_tok_kind(nt, TK::EOF) { return false; } for p in tree.leading_trivia(nt) { if p.kind() == TrK::Newline { return false; } else if !p.kind().is_horizontal_ws() { return true; } } true };
        fn take_eof_leading_comments(tree: &CstTree, container: NodeId, ins: usize) -> Option<(TokenId, Vec<TriviaPiece>)> = { let t = tree.children_of(container).get(ins)?.as_token()?; tree.is_tok_kind(t, TK::EOF).then_some(())?; let lt = tree.leading_trivia(t); has_comment(lt).then(|| (t, lt.to_vec())) };
        fn collect_hws_bytes(tree: &CstTree, tid: TokenId) -> Vec<u8> = tree.trailing_trivia(tid).iter().filter(|p| p.kind().is_horizontal_ws()).flat_map(|&p| tree.trivia_bytes(p)).copied().collect();
        fn mutate_head_comment_with_indent(tree: &mut CstTree, nid: NodeId, style: CommentStyle, text: Option<&str>, nl: &[u8]) -> Result<(), EE> = { let (o, tid) = tree.first_token_with_owner(nid).ok_or(EE::InvalidTarget)?; let (ind, old) = (leading_indent_bytes(tree, nid), tree.leading_trivia(tid).to_vec()); let det = classify_item_leading(&old).detached_end; BatchEditor::run(tree, |ed| { let mut out = old[..det].to_vec(); if let Some(t) = text { CommentEditor::push_comment_lines(ed, style, t, &ind, false, nl, &mut out)?; } push_indent_trivia(ed, &ind, &mut out)?; ed.set_lead(o, tid, out); Ok(()) }) };
        fn reorder_slot_nodes(tree: &CstTree, c: NodeId, slots: &[usize], new_order: &[usize]) -> Result<Vec<NodeId>, EE> = { validate_permutation(slots.len(), new_order)?; new_order.iter().map(|&i| tree.child_node(c, slots[i]).ok_or(EE::InvalidTarget)).collect() };
        fn move_within_container(ed: &mut BatchEditor<'_>, c: NodeId, sslot: usize, dslot: usize, hoisted: Option<&HoistedComment>) -> Vec<ChildId> = { apply_hoisted_comment(ed, hoisted); let mut kids = ed.tree().children_of(c).to_vec(); let it = kids.remove(sslot); kids.insert(dslot - usize::from(sslot < dslot), it); kids };
        fn kv_member_slots(tree: &CstTree, c: NodeId) -> Vec<usize> = tree.children_of(c).iter().enumerate().filter_map(|(i, ch)| (tree.kind_of(ch.as_node()?) == Some(SK::MEMBER)).then_some(i)).collect();
        fn kv_delete_member(tree: &mut CstTree, target: ChildId, policy: CommentPolicy) -> Result<DeleteOutcome, EE> = { let (parent, slot, entry) = resolve_entry_by_kind(tree, target, |k| k == SK::MEMBER, |k| k == SK::SCALAR)?; let (d, h, pfx) = (tree.first_token(entry), compute_hoisted_comment(tree, parent, slot, entry, policy), capture_file_prefix(tree, false)); BatchEditor::run(tree, |ed| { apply_hoisted_comment(ed, h.as_ref()); ed.remove_child(parent, slot); Ok(()) })?; transfer_file_prefix(tree, pfx, false, b"\n")?; Ok(DeleteOutcome { deleted_first_token: d, hoisted: h }) };
        fn kv_reorder_members(tree: &mut CstTree, container: ChildId, new_order: &[usize], ensure_nl: impl Fn(&mut BatchEditor<'_>, NodeId, &[u8]) -> Result<(), EE>) -> Result<(), EE> = { let c = container.as_node().ok_or(EE::InvalidTarget)?; let slots = kv_member_slots(tree, c); let reord = reorder_slot_nodes(tree, c, &slots, new_order)?; let (nl, pfx) = (detect_newline_with_ancestors(tree, c), capture_file_prefix(tree, false)); BatchEditor::run(tree, |ed| { for &n in &reord[..reord.len().saturating_sub(1)] { ensure_nl(ed, n, nl)?; } splice_reordered_slots(ed, c, &slots, &reord) })?; transfer_file_prefix(tree, pfx, false, nl) };
        fn kv_move_member_same(tree: &mut CstTree, src: ChildId, dst: ChildId, pos: Position, policy: CommentPolicy, ensure_nl: impl Fn(&mut BatchEditor<'_>, NodeId, &[u8]) -> Result<(), EE>) -> Result<DeleteOutcome, EE> = { let ((sp, sslot, entry), dn) = (resolve_entry_by_kind(tree, src, |k| k == SK::MEMBER, |k| k == SK::SCALAR)?, dst.as_node().ok_or(EE::InvalidTarget)?); if sp != dn { return Err(EE::InvalidTarget); } let (slots, end) = (kv_member_slots(tree, dn), tree.children_of(dn).len()); let (dslot, d, h, nl, pfx) = (resolve_child_slot(tree, dn, &slots, slots.first().copied().unwrap_or(end), end, pos)?, tree.first_token(entry), compute_hoisted_comment(tree, sp, sslot, entry, policy), detect_newline_with_ancestors(tree, sp), capture_file_prefix(tree, false)); BatchEditor::run(tree, |ed| { let kids = move_within_container(ed, sp, sslot, dslot, h.as_ref()); let len = kids.len(); let items: Vec<NodeId> = kids.iter().filter_map(|c| c.as_node().filter(|&n| ed.tree().kind_of(n) == Some(SK::MEMBER))).collect(); for &n in &items[..items.len().saturating_sub(1)] { ensure_nl(ed, n, nl)?; } ed.splice_children(sp, 0..len, kids); Ok(()) })?; transfer_file_prefix(tree, pfx, false, nl)?; Ok(DeleteOutcome { deleted_first_token: d, hoisted: h }) };
        #[inline] fn tape_style_of(facts: Option<&TreeFacts>, idx: usize) -> Option<FactStyle> = u32::try_from(idx).ok().and_then(|i| facts?.facts_for(i).iter().find_map(|e| match e.kind { FactKind::Style(st) => Some(st), _ => None }));
        fn decode_tape_str(tape: &TreeTape<'_>, idx: usize, buf: &mut Vec<u8>) -> Result<String, WriteError> = { let n = *tape.nodes().get(idx).filter(|n| n.kind() == Some(NK::String)).ok_or(WriteError::UnsupportedValue("expected string"))?; let b = if (n.flags() & node_flags::NEEDS_DECODE) == 0 { tape.raw_bytes(n).unwrap_or(&[]) } else { buf.clear(); if !matches!(tape.decode_string(n, buf), Some(Ok(()))) { return Err(WriteError::UnsupportedValue("decode failed")); } buf.as_slice() }; core::str::from_utf8(b).map(String::from).map_err(|_| WriteError::UnsupportedValue("invalid UTF-8")) };
        fn decode_tape_key(tape: &TreeTape<'_>, kn: Node, sc: &mut Vec<u8>) -> Result<String, WriteError> = match kn.kind() { Some(NK::String) if (kn.flags() & node_flags::NEEDS_DECODE) == 0 => Ok(String::from_utf8_lossy(tape.raw_bytes(kn).unwrap_or(&[])).into_owned()), Some(NK::String) => { sc.clear(); let _ = tape.decode_string(kn, sc); Ok(String::from_utf8_lossy(sc).into_owned()) } Some(NK::Int) => { let mut b = Vec::new(); write_i64_bytes(kn.lo() as i64, &mut b); Ok(String::from_utf8(b).unwrap_or_default()) } Some(NK::Uint) => { let mut b = Vec::new(); write_u64_bytes(kn.lo(), &mut b); Ok(String::from_utf8(b).unwrap_or_default()) } _ => Err(WriteError::UnsupportedValue("unspellable key")) };
        fn collect_tape_members(tape: &TreeTape<'_>, oi: usize, sort_keys: bool, sc: &mut Vec<u8>) -> Result<Vec<(String, usize, usize)>, WriteError> = { let ns = tape.nodes(); let (end, mut ms, mut ki) = (oi.saturating_add(ns[oi].n() as usize).min(ns.len()), Vec::new(), oi + 1); while ki < end { let k = decode_tape_key(tape, ns[ki], sc)?; let vi = tape.next_sibling(ki); if vi >= end { break; } ms.push((k, ki, vi)); ki = tape.next_sibling(vi); } if sort_keys { ms.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes())); } Ok(ms) };
        #[inline] fn push_write_indent(out: &mut Vec<u8>, d: usize, opts: &WriteOptions, zero_fb: u8) = if d > 0 { let ind = if opts.indent == 0 { zero_fb } else { opts.indent }; let (n, ch) = if opts.tab { (d, b'\t') } else { (d.saturating_mul(usize::from(ind)), b' ') }; out.resize(out.len() + n, ch); };
        fn finish_buf_write(buf: &[u8], out: &mut dyn ByteWrite, total: &mut u64, dropped: FactMask) -> Result<WriteReport, WriteError> = { out.write_all(buf)?; let w = buf.len() as u64; *total += w; Ok(WriteReport { bytes_written: w, dropped_facts: dropped }) };
        fn format_kv_tape_scalar(tape: &TreeTape<'_>, facts: Option<&TreeFacts>, vn: usize, allow_null: bool, norm_nz: bool, sc: &mut Vec<u8>, fmt_str: impl FnOnce(&str, Option<FactStyle>, &mut Vec<u8>)) -> Result<Vec<u8>, WriteError> = { let (n, mut o) = (tape.nodes()[vn], Vec::new()); match n.kind() { Some(NK::Null) if allow_null => {} Some(NK::True) => o.extend_from_slice(b"true"), Some(NK::False) => o.extend_from_slice(b"false"), Some(NK::Int) => write_i64_bytes(n.lo() as i64, &mut o), Some(NK::Uint) => write_u64_bytes(n.lo(), &mut o), Some(NK::Float) => { let f = f64::from_bits(n.lo()); if !f.is_finite() { return Err(WriteError::UnsupportedValue("non-finite floats unsupported")); } write_f64_json_bytes(f, &mut o); if norm_nz && o == b"-0" { o.remove(0); } } Some(NK::Number) => { let r = tape.raw_bytes(n).unwrap_or(&[]); o.extend_from_slice(if norm_nz && r == b"-0" { b"0" } else { r }); } Some(NK::String) => { let s = decode_tape_str(tape, vn, sc)?; fmt_str(&s, tape_style_of(facts, vn), &mut o); } _ => return Err(WriteError::UnsupportedValue("unsupported value")) } Ok(o) };
        fn emit_flat_kv_tree(tape: &TreeTape<'_>, facts: Option<&TreeFacts>, cfg: (&WriteOptions, FactMask), out: &mut dyn ByteWrite, total: &mut u64, fmt_key: impl Fn(&str, &mut Vec<u8>) -> Result<(), WriteError>, fmt_str: impl Fn(&str, Option<FactStyle>, &mut Vec<u8>)) -> Result<WriteReport, WriteError> = { let (opts, keep_facts) = cfg; let nodes = tape.nodes(); if nodes.first().and_then(|n| n.kind()) != Some(NK::Object) { return Err(WriteError::UnsupportedValue("root must be an object")); } let dropped = present_facts(tape, facts) - keep_facts; let (mut sc, mut entries, end, mut ki) = (Vec::new(), Vec::new(), (nodes[0].n() as usize).min(nodes.len()), 1usize); while ki < end { let vi = tape.next_sibling(ki); if vi >= end { break; } let k = decode_tape_str(tape, ki, &mut sc)?; let v = format_kv_tape_scalar(tape, facts, vi, true, false, &mut sc, |s, st, o| fmt_str(s, st, o))?; entries.push((k, v)); ki = tape.next_sibling(vi); } if opts.sort_keys { entries.sort_by(|a, b| a.0.cmp(&b.0)); } let mut buf = Vec::new(); for (k, v) in entries { fmt_key(&k, &mut buf)?; buf.push(b'='); buf.extend_from_slice(&v); buf.push(b'\n'); } finish_buf_write(&buf, out, total, dropped) };
        fn dedup_entries_by_key<T>(entries: Vec<T>, dups: Duplicates, key_of: impl Fn(&T) -> &[u8]) -> Result<Vec<T>, EE> = { if dups == Duplicates::All { return Ok(entries); } let (mut out, mut idx): (Vec<T>, Option<NameIndex>) = (Vec::with_capacity(entries.len()), None); for item in entries { let k = key_of(&item); let found = match idx { Some(ref ni) => ni.find(k, |i| key_of(&out[i as usize])).map(|i| i as usize), None => out.iter().position(|e| key_of(e) == k) }; if let Some(p) = found { if dups == Duplicates::Refuse { return Err(EE::SyntaxError); } else if dups == Duplicates::Last { out[p] = item; } } else { let ei = out.len() as u32; out.push(item); if let Some(ref mut ni) = idx { if out.len() * 2 > ni.len() { *ni = NameIndex::build(0, out.len(), |i| key_of(&out[i as usize])); } else { ni.insert_slot(ei, key_of(&out[ei as usize])); } } else if out.len() > LINEAR_NAME_LIMIT { idx = Some(NameIndex::build(0, out.len(), |i| key_of(&out[i as usize]))); } } } Ok(out) };
        fn mutate_kv_comment(tree: &mut CstTree, entry: NodeId, sel: FactSelector, body: Option<&str>, style: CommentStyle, inline_target: Option<(NodeId, TokenId)>, prep_footer: impl FnOnce(&mut BatchEditor<'_>, &[u8], &mut Vec<TriviaPiece>) -> Result<(), EE>) -> Result<(), EE> = { if let Some(t) = body { validate_comment_ctrl(t)?; } let nl = detect_newline_with_ancestors(tree, entry); let norm = body.map(|t| if t.contains('\r') { Cow::Owned(t.replace("\r\n", "\n").replace('\r', "\n")) } else { Cow::Borrowed(t) }); match sel { FactSelector::HeadComment => { let (o, t) = tree.first_token_with_owner(entry).ok_or(EE::InvalidTarget)?; let old = tree.leading_trivia(t).to_vec(); let det = classify_item_leading(&old).detached_end; BatchEditor::run(tree, |ed| { let mut lead: Vec<_> = if det > 0 { old[..det].to_vec() } else { old.first().filter(|p| p.kind() == TrK::Other).copied().into_iter().collect() }; if let Some(ref text) = norm { CommentEditor::push_comment_lines(ed, style, text, &[], false, nl, &mut lead)?; } ed.set_lead(o, t, lead); Ok(()) }) } FactSelector::InlineComment => { let (o, t) = inline_target.ok_or(EE::UnspellableValue)?; if body.is_some_and(|s| s.contains(['\n', '\r'])) { return Err(EE::UnspellableValue); } CommentEditor::mutate_inline(tree, o, t, style, body) } FactSelector::FooterComment => { let root = tree.root(); let eof = tree.last_child_token(root).filter(|&t| tree.is_tok_kind(t, TK::EOF)).ok_or(EE::InvalidTarget)?; BatchEditor::run(tree, |ed| { let mut lead = Vec::new(); if let Some(ref text) = norm { prep_footer(ed, nl, &mut lead)?; CommentEditor::push_comment_lines(ed, style, text, &[], false, nl, &mut lead)?; } ed.set_lead(root, eof, lead); Ok(()) }) } _ => Err(EE::UnspellableValue) } };
        #[cfg(feature = "__columnar")] fn scalar_to_tape(root: &SV) -> Result<TreeTape<'static>, WriteError> = { enum F<'a> { L(&'a [SV], usize), S(&'a [(alloc::boxed::Box<str>, SV)], usize) } fn push<'a>(s: &mut TapeSink<'static>, r: &mut <TapeSink<'static> as DemandSink>::Regs, st: &mut Vec<F<'a>>, v: &'a SV) -> Result<(), WriteError> { let res = match v { SV::Null => s.on_scalar(*r, 0, 0, NK::Null, NR::Value, 0), SV::Bool(b) => s.on_scalar(*r, 0, 0, if *b { NK::True } else { NK::False }, NR::Value, 0), SV::Int64(n) => s.on_typed_scalar(*r, *n as u64, 0, NK::Int, NR::Value, 0), SV::Int32(n) => s.on_typed_scalar(*r, i64::from(*n) as u64, 0, NK::Int, NR::Value, 0), SV::UInt64(n) => s.on_typed_scalar(*r, *n, 0, NK::Uint, NR::Value, 0), SV::Float64(f) => s.on_typed_scalar(*r, f.to_bits(), 0, NK::Float, NR::Value, 0), SV::Utf8(x) => s.on_scalar_bytes(*r, x.as_bytes(), NK::String, NR::Value, if x.is_ascii() { node_flags::PURE_ASCII } else { 0 }), SV::Date32(d) => s.on_typed_scalar(*r, i64::from(*d) as u64, 0, NK::Date32, NR::Value, 0), SV::Timestamp64 { ticks, unit, tz_id } => { let u: u32 = match unit { TimeUnit::Second => 0, TimeUnit::Millisecond => 1, TimeUnit::Microsecond => 2, TimeUnit::Nanosecond => 3 }; s.on_typed_scalar(*r, *ticks as u64, (u << 16) | u32::from(*tz_id), NK::Timestamp64, NR::Value, 0) } SV::List(it) => { st.push(F::L(it, 0)); s.on_open(*r, 0, NK::Array, NR::Value) } SV::Struct(fs) => { st.push(F::S(fs, 0)); s.on_open(*r, 0, NK::Object, NR::Value) } _ => return Err(WriteError::UnsupportedValue("unsupported scalar value")) }; *r = res.0; (res.1 != SinkAction::Abort).then_some(()).ok_or(WriteError::OutOfMemory) } let mut sink = TapeSink::new(b""); let (mut r, mut st) = (sink.init_regs(), Vec::new()); push(&mut sink, &mut r, &mut st, root)?; while let Some(top) = st.last_mut() { match top { F::L(it, n) if *n < it.len() => { let v = &it[*n]; *n += 1; push(&mut sink, &mut r, &mut st, v)?; } F::L(..) => { st.pop(); r = sink.on_close(r, 0, NK::Array).0; } F::S(fs, n) if *n < fs.len() => { let (k, v) = &fs[*n]; *n += 1; r = sink.on_scalar_bytes(r, k.as_bytes(), NK::String, NR::Key, if k.is_ascii() { node_flags::PURE_ASCII } else { 0 }).0; push(&mut sink, &mut r, &mut st, v)?; } F::S(..) => { st.pop(); r = sink.on_close(r, 0, NK::Object).0; } } } sink.finish_regs(r); sink.finish(0).map_err(|_| WriteError::OutOfMemory) };
        fn write_ts64_bytes(ticks: i64, meta: u32, out: &mut Vec<u8>) = crate::model::write::write_timestamp64_raw_bytes(ticks, ((meta >> 16) & 3) as u8, (meta & 0xFFFF) as u16, out);
    );

    #[allow(unused_macros)]
    macro_rules! impl_config_format_writer {
        ($ty:ident, $fmt:expr, $req_struct:expr, $write_fn:expr) => {
            impl $crate::model::write::FormatWriter for $ty {
                #[inline]
                fn format(&self) -> $crate::model::format::FormatId {
                    $fmt
                }
                fn write_tree(
                    &mut self,
                    tape: &$crate::model::TreeTape<'_>,
                    facts: Option<&$crate::model::facts::TreeFacts>,
                    out: &mut dyn $crate::host::ByteWrite,
                ) -> Result<$crate::model::write::WriteReport, $crate::model::write::WriteError>
                {
                    let f: for<'a> fn(
                        &mut $ty,
                        &$crate::model::TreeTape<'a>,
                        Option<&$crate::model::facts::TreeFacts>,
                        &mut dyn $crate::host::ByteWrite,
                    ) -> Result<
                        $crate::model::write::WriteReport,
                        $crate::model::write::WriteError,
                    > = $write_fn;
                    f(self, tape, facts, out)
                }
                #[cfg(feature = "__columnar")]
                fn write_scalar(
                    &mut self,
                    value: &$crate::model::columnar::ScalarValue,
                    out: &mut dyn $crate::host::ByteWrite,
                ) -> Result<$crate::model::write::WriteReport, $crate::model::write::WriteError>
                {
                    if $req_struct
                        && !matches!(value, $crate::model::columnar::ScalarValue::Struct(_))
                    {
                        return Err($crate::model::write::WriteError::UnsupportedValue(
                            "root document must be an object/struct",
                        ));
                    }
                    let tape = $crate::model::cst::helpers::scalar_to_tape(value)?;
                    self.write_tree(&tape, None, out)
                }
                fn finish(
                    &mut self,
                    out: &mut dyn $crate::host::ByteWrite,
                ) -> Result<$crate::model::write::WriteReport, $crate::model::write::WriteError>
                {
                    out.flush()?;
                    Ok($crate::model::write::WriteReport {
                        bytes_written: self.bytes_written,
                        dropped_facts: $crate::model::facts::FactMask::NONE,
                    })
                }
            }
        };
    }
    #[allow(unused_imports)]
    pub(crate) use impl_config_format_writer;

    #[allow(unused_macros)]
    macro_rules! define_config_writer {
        ($ty:ident, $fmt:expr, $check_ind:expr, $req_struct:expr, $write_fn:expr) => {
            /// Streaming format writer implementing [`crate::model::write::FormatWriter`].
            #[derive(Debug, Clone)]
            pub struct $ty {
                opts: $crate::model::write::WriteOptions,
                bytes_written: u64,
            }
            impl $ty {
                /// Creates a new writer with `opts`.
                pub fn new(
                    opts: $crate::model::write::WriteOptions,
                ) -> Result<Self, $crate::model::write::WriteError> {
                    if $check_ind && opts.indent > 7 {
                        Err($crate::model::write::WriteError::BadOption(
                            "indent must be between 0 and 7",
                        ))
                    } else {
                        Ok(Self {
                            opts,
                            bytes_written: 0,
                        })
                    }
                }
            }
            $crate::model::cst::helpers::impl_config_format_writer!(
                $ty,
                $fmt,
                $req_struct,
                $write_fn
            );
        };
    }
    #[allow(unused_imports)]
    pub(crate) use define_config_writer;
}

#[cfg(any(
    feature = "fmt-toml",
    feature = "fmt-hcl",
    feature = "fmt-ini",
    feature = "fmt-dotenv",
    feature = "fmt-properties",
    feature = "fmt-lua"
))]
pub(crate) use config::*;
