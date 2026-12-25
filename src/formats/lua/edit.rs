//! Lua [`CstEditDriver`] and public byte-preserving CST edit operations.

#![forbid(unsafe_code)]

use alloc::{vec, vec::Vec};

use super::parse::{
    FLAG_LONG_STR, decode_member_key_bytes, entry_val_node, is_array_table, is_valid_ident,
    member_key_token,
};
use super::write::{emit_lua_string_bytes, format_lua_float};
use super::{LuaCstAdapter, root_value_node};
use crate::model::TreeTape;
use crate::model::cst::driver::{
    CstEditDriver, DeleteOutcome, EditStep, FactEdit, FactSelector, HoistedComment, InsertSpec,
    Position, ValueSpec,
};
use crate::model::cst::editor::{BatchEditor, TapeProvenance};
use crate::model::cst::helpers::{
    apply_hoisted_comment, compute_hoisted_comment, push_indent_trivia, splice_reordered_slots,
    validate_permutation,
};
use crate::model::cst::layout::{DelimitedFlow as DF, EditError as EE};
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{
    ChildId, CstTree, NodeId, TokenId, TriviaKind as TrK, TriviaPiece as Tp, node_flags as NF,
    token_flags as TF,
};
use crate::model::cst::trivia::{
    CommentEditor, CommentPolicy, CommentStyle, classify_inline_trailing, detect_indent,
    detect_newline_style_opt, is_multiline_interior,
};
use crate::model::cst::{CstLimitError, SyntaxKind as SK, TokenKind as TK};
use crate::model::facts::{FactStyle, TreeFacts};
use crate::model::write::{write_i64_bytes, write_u64_bytes};

const LUA_COMMENT: CommentStyle = CommentStyle {
    line_prefix: Some("-- "),
    block_delims: Some(("--[[ ", " ]]")),
    block_forbidden: Some("]]"),
    pad_block_spaces: false,
};

macro_rules! lua_helpers {
    ($(fn $name:ident($($a:ident : $t:ty),*) -> $r:ty = $b:expr;)*) => {$( fn $name($($a: $t),*) -> $r { $b } )*};
}
lua_helpers!(
    fn tok(ed: &mut BatchEditor<'_>, k: TK, fl: u8, b: &[u8], l: &[Tp], r: &[Tp]) -> Result<ChildId, EE> = Ok(ChildId::token(ed.alloc_synth_token(k, fl, b, l, r)?)?);
    fn detect_nl(tree: &CstTree, cur: NodeId) -> &'static [u8] = core::iter::successors(Some(cur), |&n| Some(tree.parent_of(n)).filter(|p| !p.is_none())).find_map(|n| detect_newline_style_opt(tree, n)).unwrap_or(b"\n");
    fn is_braced(tree: &CstTree, nid: NodeId) -> bool = tree.node(nid).is_some_and(|n| n.has_flag(NF::FLOW));
    fn is_brk(tree: &CstTree, mn: NodeId) -> bool = tree.children_of(mn).first().and_then(|c| c.as_token()).is_some_and(|t| tree.is_tok_kind(t, TK::PUNCT) && tree.token_bytes(t) == b"[");
    fn lua_delim(t: &CstTree, item: NodeId) -> Option<TokenId> = t.last_child_token(item).filter(|&k| t.is_tok_kind(k, TK::PUNCT) && matches!(t.token_bytes(k), b"," | b";"));
    fn lua_delim_style(t: &CstTree, c: NodeId) -> (&'static [u8], bool) = (DF::iter_item_indices(t, c).find_map(|i| lua_delim(t, t.child_node(c, i)?).map(|k| if t.token_bytes(k) == b";" { &b";"[..] } else { b"," })).unwrap_or(b","), DF::last_item_index(t, c).and_then(|i| t.child_node(c, i)).is_some_and(|n| lua_delim(t, n).is_some()));
    fn ensure_node_nl(ed: &mut BatchEditor<'_>, node: NodeId, nl: &[u8]) -> Result<(), EE> = { if let Some((o, lt)) = ed.tree().last_token_with_owner(node) && !ed.tree().trailing_trivia(lt).iter().any(|p| p.kind() == TrK::Newline) { let mut nt = ed.tree().trailing_trivia(lt).to_vec(); nt.push(ed.nl(nl)?); ed.set_trail(o, lt, nt); } Ok(()) };
    fn ensure_nonfinal_nls(ed: &mut BatchEditor<'_>, nodes: &[NodeId], nl: &[u8]) -> Result<(), EE> = { for &n in &nodes[..nodes.len().saturating_sub(1)] { ensure_node_nl(ed, n, nl)?; } Ok(()) };
    fn ensure_prev_nl(ed: &mut BatchEditor<'_>, c: NodeId, slot: usize, nl: &[u8]) -> Result<(), EE> = { if let Some(prev) = ed.tree().children_of(c)[..slot].iter().rev().find_map(|x| x.as_node()) { ensure_node_nl(ed, prev, nl)?; } Ok(()) };
    fn capture_file_prefix(tree: &CstTree) -> Option<(NodeId, TokenId)> = tree.first_token_with_owner(tree.root()).filter(|&(_, t)| file_prefix_len(tree, tree.leading_trivia(t)) > 0);
    fn resolve_entry(tree: &CstTree, target: ChildId) -> Result<(NodeId, usize, NodeId), EE> = { let mut cur = target.as_node().ok_or(EE::InvalidTarget)?; cur = if matches!(tree.kind_of(cur), Some(SK::MEMBER | SK::ITEM)) { cur } else { tree.parent_of(cur) }; if !matches!(tree.kind_of(cur), Some(SK::MEMBER | SK::ITEM)) { return Err(EE::InvalidTarget); } let p = tree.parent_of(cur); let s = tree.children_of(p).iter().position(|&c| c.as_node() == Some(cur)).ok_or(EE::InvalidTarget)?; Ok((p, s, cur)) };
    fn resolve_slot(tree: &CstTree, c: NodeId, pos: Position) -> Result<usize, EE> = { let (slots, braced, len) = (DF::item_indices(tree, c), is_braced(tree, c), tree.children_of(c).len()); let (first, end) = (slots.first().copied().unwrap_or(usize::from(braced && len >= 1)), if braced && len >= 1 { len - 1 } else { len }); match pos { Position::First => Ok(first), Position::Last => Ok(end), Position::At(i) if i < slots.len() => Ok(slots[i]), Position::At(i) if i == slots.len() => Ok(end), Position::At(_) => Err(EE::NotFound), Position::Before(a) | Position::After(a) => { let mut cur = a.as_node().ok_or(EE::InvalidTarget)?; while !cur.is_none() && tree.parent_of(cur) != c { cur = tree.parent_of(cur); } let s = tree.children_of(c).iter().position(|&ch| ch.as_node() == Some(cur)).ok_or(EE::NotFound)?; Ok(s + usize::from(matches!(pos, Position::After(_)))) } } };
    fn lua_rebalance(ed: &mut BatchEditor<'_>, items: &[NodeId], delim: &[u8], ml: bool, trail: bool) -> Result<(), EE> = { for (i, &n) in items.iter().enumerate() { lua_set_delim(ed, n, (i + 1 < items.len() || trail).then_some(delim), ml, None)?; } Ok(()) };
    fn lua_insert_item(ed: &mut BatchEditor<'_>, c: NodeId, slot: usize, entry: NodeId) -> Result<(), EE> = { let (ml, (delim, trail)) = (is_multiline_interior(ed.tree(), c), lua_delim_style(ed.tree(), c)); if let Some(p) = DF::prev_item_before(ed.tree(), c, slot) { lua_set_delim(ed, p, Some(delim), ml, None)?; }; lua_set_delim(ed, entry, (trail || DF::has_item_at_or_after(ed.tree(), c, slot)).then_some(delim), ml, None)?; ed.insert_child(c, slot, ChildId::node(entry)?); Ok(()) };
    fn lua_delete_item(ed: &mut BatchEditor<'_>, c: NodeId, slot: usize, h: Option<&HoistedComment>) -> Result<(), EE> = { let target = ed.tree().child_node(c, slot).ok_or(EE::NotFound)?; let (ml, is_last, had, prev) = (is_multiline_interior(ed.tree(), c), DF::last_item_index(ed.tree(), c) == Some(slot), lua_delim(ed.tree(), target).is_some(), DF::prev_item_before(ed.tree(), c, slot)); apply_hoisted_comment(ed, h); ed.remove_child(c, slot); if is_last && !had && let Some(p) = prev { lua_set_delim(ed, p, None, ml, None)?; } Ok(()) };
);

fn file_prefix_len(tree: &CstTree, lead: &[Tp]) -> usize {
    let mut k =
        usize::from(lead.first().is_some_and(|&p| {
            p.kind() == TrK::Other && tree.trivia_bytes(p) == [0xEF, 0xBB, 0xBF]
        }));
    let ds = k;
    while lead.get(k).is_some_and(|p| p.kind() == TrK::Directive) {
        k += 1;
    }
    if k > ds && lead.get(k).is_some_and(|p| p.kind() == TrK::Newline) {
        k += 1;
    }
    k
}

fn transfer_file_prefix(
    tree: &mut CstTree,
    old: Option<(NodeId, TokenId)>,
    nl: &[u8],
) -> Result<(), EE> {
    let Some((oo, ot)) = old else { return Ok(()) };
    let Some((no, nt)) = tree.first_token_with_owner(tree.root()) else {
        return Ok(());
    };
    if (oo, ot) == (no, nt) {
        return Ok(());
    }
    let old_lead = tree.leading_trivia(ot).to_vec();
    let k = file_prefix_len(tree, &old_lead);
    if k == 0 {
        return Ok(());
    }
    let mut pfx = old_lead[..k].to_vec();
    let has_dir = pfx.iter().any(|p| p.kind() == TrK::Directive);
    BatchEditor::run(tree, |ed| {
        ed.set_lead(oo, ot, old_lead[k..].to_vec());
        let cur = ed.tree().leading_trivia(nt).to_vec();
        if file_prefix_len(ed.tree(), &cur) == 0 {
            if has_dir
                && !pfx.last().is_some_and(|p| p.kind() == TrK::Newline)
                && !ed.tree().is_tok_kind(nt, TK::EOF)
            {
                pfx.push(ed.nl(nl)?);
            }
            pfx.extend_from_slice(&cur);
            ed.set_lead(no, nt, pfx);
        }
        Ok(())
    })
}

fn lua_set_delim(
    ed: &mut BatchEditor<'_>,
    item: NodeId,
    delim: Option<&[u8]>,
    ml: bool,
    force_nl: Option<&[u8]>,
) -> Result<(), EE> {
    match (delim, lua_delim(ed.tree(), item)) {
        (Some(_), Some(_)) => Ok(()),
        (None, None) => {
            if let Some(nl) = force_nl
                && let Some((o, lt)) = ed.tree().last_token_with_owner(item)
                && !ed
                    .tree()
                    .trailing_trivia(lt)
                    .iter()
                    .any(|p| p.kind() == TrK::Newline)
            {
                let mut tr = ed.tree().trailing_trivia(lt).to_vec();
                tr.push(ed.nl(nl)?);
                ed.set_trail(o, lt, tr);
            }
            Ok(())
        }
        (Some(d), None) => {
            let (owner, last) = ed
                .tree()
                .last_token_with_owner(item)
                .ok_or(EE::InvalidTarget)?;
            let tr = ed.tree().trailing_trivia(last).to_vec();
            let sp = classify_inline_trailing(&tr).splice_point;
            let mut d_tr = tr[sp..].to_vec();
            if !ml && d_tr.is_empty() {
                d_tr.push(ed.sp()?);
            }
            ed.set_trail(owner, last, tr[..sp].to_vec());
            let dt = tok(ed, TK::PUNCT, 0, d, &[], &d_tr)?;
            ed.push_child(item, dt);
            Ok(())
        }
        (None, Some(dt)) => {
            let kids = ed.tree().children_of(item);
            let (pos, d_tr) = (kids.len() - 1, ed.tree().trailing_trivia(dt).to_vec());
            let prev = kids[..pos].iter().rev().find_map(|c| {
                c.as_token()
                    .map(|tid| (item, tid))
                    .or_else(|| c.as_node().and_then(|n| ed.tree().last_token_with_owner(n)))
            });
            ed.remove_child(item, pos);
            if let Some((owner, tok)) = prev {
                let mut merged = ed.tree().trailing_trivia(tok).to_vec();
                let keep_hws = ml || classify_inline_trailing(&d_tr).has_inline_comment();
                merged.extend(
                    d_tr.into_iter()
                        .filter(|p| keep_hws || !p.kind().is_horizontal_ws()),
                );
                if let Some(nl) = force_nl
                    && !merged.iter().any(|p| p.kind() == TrK::Newline)
                {
                    merged.push(ed.nl(nl)?);
                }
                ed.set_trail(owner, tok, merged);
            }
            Ok(())
        }
    }
}

fn format_lua_scalar(value: &ValueSpec, old_flags: u8) -> Result<(TK, u8, Vec<u8>), EE> {
    let mut b = Vec::new();
    match value {
        ValueSpec::Null => Ok((TK::NULL, 0, b"nil".to_vec())),
        ValueSpec::Bool(v) => Ok((
            TK::BOOL,
            0,
            if *v { &b"true"[..] } else { b"false" }.to_vec(),
        )),
        ValueSpec::Int(v) => {
            write_i64_bytes(*v, &mut b);
            Ok((TK::NUMBER, 0, b))
        }
        ValueSpec::Float(f) => {
            format_lua_float(*f, &mut b);
            Ok((TK::NUMBER, 0, b))
        }
        ValueSpec::String(s) => {
            let st = if (old_flags & FLAG_LONG_STR) != 0 {
                FactStyle::Literal
            } else if (old_flags & TF::SINGLE_QUOTED) != 0 {
                FactStyle::Single
            } else {
                FactStyle::Double
            };
            let fl = emit_lua_string_bytes(s, st, false, &mut b);
            Ok((TK::STRING, fl, b))
        }
        ValueSpec::Raw(raw) => {
            b.extend_from_slice(b"return ");
            b.extend_from_slice(raw.as_bytes());
            let tree = super::parse_lua_cst(SourceBuf::from_utf8(b)?)?;
            let rv = root_value_node(&tree)
                .filter(|&n| tree.kind_of(n) == Some(SK::SCALAR))
                .ok_or(EE::SyntaxError)?;
            let tid = tree.first_token(rv).ok_or(EE::SyntaxError)?;
            let tok = tree.token(tid).ok_or(EE::SyntaxError)?;
            let eof_ok = tree
                .last_child_token(tree.root())
                .is_some_and(|e| tree.leading_trivia(e).is_empty());
            if tree.children_of(tree.root()).len() != 3
                || !eof_ok
                || tok.span.offset() != 7
                || tok.span.len() as usize != raw.len()
                || !tree.trailing_trivia(tid).is_empty()
            {
                return Err(EE::SyntaxError);
            }
            Ok((tok.token_kind(), tok.flags, tree.token_bytes(tid).to_vec()))
        }
        _ => Err(EE::UnspellableValue),
    }
}

fn build_val(
    ed: &mut BatchEditor<'_>,
    val: &ValueSpec,
    lead: Vec<Tp>,
    trail: Vec<Tp>,
    depth: usize,
) -> Result<NodeId, EE> {
    if depth > crate::model::DEFAULT_MAX_DEPTH {
        return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
    }
    let entries: Vec<NodeId> = match val {
        ValueSpec::Array(items) => items
            .iter()
            .map(|it| {
                let v = ChildId::node(build_val(ed, it, Vec::new(), Vec::new(), depth + 1)?)?;
                Ok(ed.alloc_synth_node(SK::ITEM, NF::FLOW, 0, &[v])?)
            })
            .collect::<Result<_, EE>>()?,
        ValueSpec::Object(ms) => ms
            .iter()
            .map(|(k, v)| build_member(ed, k, v, Vec::new(), Vec::new(), true, depth + 1))
            .collect::<Result<_, EE>>()?,
        _ => {
            let (tk, fl, bytes) = format_lua_scalar(val, 0)?;
            let t = tok(ed, tk, fl, &bytes, &lead, &trail)?;
            return Ok(ed.alloc_synth_node(SK::SCALAR, 0, 0, &[t])?);
        }
    };
    let mut kids = vec![tok(ed, TK::PUNCT, 0, b"{", &lead, &[])?];
    for (i, en) in entries.iter().copied().enumerate() {
        if i + 1 < entries.len() {
            let sp = ed.sp()?;
            let cm = tok(ed, TK::PUNCT, 0, b",", &[], &[sp])?;
            ed.push_child(en, cm);
        }
        kids.push(ChildId::node(en)?);
    }
    kids.push(tok(ed, TK::PUNCT, 0, b"}", &[], &trail)?);
    Ok(ed.alloc_synth_node(SK::OBJECT, NF::FLOW, 0, &kids)?)
}

fn build_member(
    ed: &mut BatchEditor<'_>,
    key: &str,
    val: &ValueSpec,
    lead: Vec<Tp>,
    trail: Vec<Tp>,
    braced: bool,
    depth: usize,
) -> Result<NodeId, EE> {
    let (sp1, sp2) = (ed.sp()?, ed.sp()?);
    let eq = tok(ed, TK::PUNCT, 0, b"=", &[], &[sp2])?;
    let vn = ChildId::node(build_val(ed, val, Vec::new(), trail, depth)?)?;
    let fl = if braced { NF::FLOW } else { 0 };
    let kids = if is_valid_ident(key) {
        vec![
            tok(ed, TK::IDENT, 0, key.as_bytes(), &lead, &[sp1])?,
            eq,
            vn,
        ]
    } else if braced {
        let mut ks = Vec::new();
        let kfl = emit_lua_string_bytes(key, FactStyle::Double, false, &mut ks);
        vec![
            tok(ed, TK::PUNCT, 0, b"[", &lead, &[])?,
            tok(ed, TK::STRING, kfl, &ks, &[], &[])?,
            tok(ed, TK::PUNCT, 0, b"]", &[], &[sp1])?,
            eq,
            vn,
        ]
    } else {
        return Err(EE::BadName);
    };
    Ok(ed.alloc_synth_node(SK::MEMBER, fl, 0, &kids)?)
}

fn mutate_comment(
    tree: &mut CstTree,
    target: ChildId,
    sel: FactSelector,
    body: Option<&str>,
) -> Result<(), EE> {
    if body.is_some_and(|t| {
        t.bytes()
            .any(|b| b < 0x20 && !matches!(b, b'\t' | b'\r' | b'\n'))
    }) {
        return Err(EE::UnspellableValue);
    }
    let nid = target.as_node().ok_or(EE::InvalidTarget)?;
    let entry = if matches!(
        tree.kind_of(tree.parent_of(nid)),
        Some(SK::MEMBER | SK::ITEM)
    ) {
        tree.parent_of(nid)
    } else {
        nid
    };
    let nl = detect_nl(tree, entry);
    match sel {
        FactSelector::HeadComment => {
            let (o, t) = tree
                .first_token_with_owner(entry)
                .ok_or(EE::InvalidTarget)?;
            let ind: Vec<u8> = tree
                .leading_trivia(t)
                .iter()
                .rev()
                .take_while(|p| p.kind().is_horizontal_ws())
                .flat_map(|&p| tree.trivia_bytes(p))
                .copied()
                .collect();
            CommentEditor::mutate_head(tree, o, t, LUA_COMMENT, &ind, nl, true, body)
        }
        FactSelector::InlineComment => {
            let (o, t) = tree.last_token_with_owner(entry).ok_or(EE::InvalidTarget)?;
            CommentEditor::mutate_inline(tree, o, t, LUA_COMMENT, body)
        }
        FactSelector::FooterComment if is_braced(tree, nid) => {
            let close = tree.last_child_token(nid).ok_or(EE::InvalidTarget)?;
            CommentEditor::mutate_footer(
                tree,
                nid,
                close,
                LUA_COMMENT,
                is_multiline_interior(tree, nid),
                nl,
                &detect_indent(tree, nid).unwrap_or_default(),
                &[],
                body,
            )
        }
        FactSelector::FooterComment => {
            let eof = tree
                .last_child_token(tree.root())
                .filter(|&t| tree.is_tok_kind(t, TK::EOF))
                .ok_or(EE::InvalidTarget)?;
            CommentEditor::mutate_footer(
                tree,
                tree.root(),
                eof,
                LUA_COMMENT,
                true,
                nl,
                &[],
                &[],
                body,
            )
        }
        _ => Err(EE::UnspellableValue),
    }
}

macro_rules! pub_adapter_ops {
    ($($(#[$m:meta])* fn $name:ident $(<$lt:lifetime>)? (&$s:ident, $($a:ident : $t:ty),*) -> $r:ty = $b:expr;)*) => {
        impl LuaCstAdapter { $( $(#[$m])* pub fn $name $(<$lt>)? (&$s, $($a: $t),*) -> $r { $b } )* }
    };
}
pub_adapter_ops!(
    /// Parses `src` into a lossless Lua [`CstTree`].
    fn parse(&self, src: SourceBuf) -> Result<CstTree, EE> = super::parse_lua_cst_with_options(src, self.options());
    /// Validates raw Lua bytes under this adapter's options.
    fn validate_bytes(&self, bytes: &[u8]) -> Result<(), EE> = super::validate_with_options(bytes, self.options());
    /// Projects a [`TreeTape`], optional [`TreeFacts`], and provenance map from `tree`.
    fn project_tape<'t>(&self, tree: &'t CstTree) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EE> = super::project_lua_tape_with_options(tree, self.options());
    /// Resolves a multi-step path (`EditStep::Key` / `EditStep::Index`) from the Lua root value.
    fn resolve_path(&self, tree: &mut CstTree, path: &[EditStep<'_>]) -> Result<NodeId, EE> = { let mut cur = root_value_node(tree).ok_or(EE::InvalidTarget)?; for &s in path { cur = CstEditDriver::resolve_step(self, tree, cur, s)?; } Ok(cur) };
    /// Replaces the value at `target` with `value`, preserving comments, delimiters, and EOL.
    fn set(&self, tree: &mut CstTree, target: ChildId, value: ValueSpec) -> Result<(), EE> = CstEditDriver::set(self, tree, target, value);
    /// Replaces the value at `target` with a validated raw Lua scalar fragment.
    fn replace_raw(&self, tree: &mut CstTree, target: ChildId, raw: &str) -> Result<(), EE> = CstEditDriver::replace_raw(self, tree, target, raw);
    /// Inserts a table member or array item into `container` at `pos`.
    fn insert(&self, tree: &mut CstTree, container: ChildId, pos: Position, spec: InsertSpec) -> Result<NodeId, EE> = CstEditDriver::insert(self, tree, container, pos, spec);
    /// Deletes a table entry at `target`, applying `policy` to leading comments.
    fn delete(&self, tree: &mut CstTree, target: ChildId, policy: CommentPolicy) -> Result<(), EE> = CstEditDriver::delete(self, tree, target, policy).map(|_| ());
    /// Renames a keyed table member at `target`.
    fn rename(&self, tree: &mut CstTree, target: ChildId, new_key: &str) -> Result<(), EE> = CstEditDriver::rename(self, tree, target, new_key);
    /// Reorders direct entries of a Lua table according to `new_order`.
    fn reorder(&self, tree: &mut CstTree, container: ChildId, new_order: &[usize]) -> Result<(), EE> = CstEditDriver::reorder(self, tree, container, new_order);
    /// Moves a table entry from `src` into `dst` at `pos`, applying `policy` to comments.
    fn move_node(&self, tree: &mut CstTree, src: ChildId, dst: ChildId, pos: Position, policy: CommentPolicy) -> Result<(), EE> = CstEditDriver::move_node(self, tree, src, dst, pos, policy).map(|_| ());
    /// Sets a comment fact on `target`.
    fn set_fact(&self, tree: &mut CstTree, target: ChildId, fact: FactEdit) -> Result<(), EE> = CstEditDriver::set_fact(self, tree, target, fact);
    /// Removes a comment fact from `target`.
    fn delete_fact(&self, tree: &mut CstTree, target: ChildId, selector: FactSelector) -> Result<(), EE> = CstEditDriver::delete_fact(self, tree, target, selector);
);

macro_rules! drv_fns {
    ($(fn $name:ident $(<$lt:lifetime>)? (&$s:ident $(, $a:ident : $t:ty)*) -> $r:ty = $b:expr;)*) => {$(
        fn $name $(<$lt>)? (&$s $(, $a: $t)*) -> $r { $b }
    )*};
}

impl CstEditDriver for LuaCstAdapter {
    drv_fns!(
        fn parse(&self, src: SourceBuf) -> Result<CstTree, EE> = super::parse_lua_cst_with_options(src, self.options());
        fn validate_bytes(&self, bytes: &[u8]) -> Result<(), EE> = super::validate_with_options(bytes, self.options());
        fn project_tape<'t>(&self, tree: &'t CstTree) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EE> = super::project_lua_tape_with_options(tree, self.options());
        fn root_value_node(&self, tree: &CstTree) -> Option<NodeId> = root_value_node(tree);
        fn replace_raw(&self, tree: &mut CstTree, target: ChildId, raw: &str) -> Result<(), EE> = self.set(tree, target, ValueSpec::Raw(raw.into()));
        fn delete_fact(&self, tree: &mut CstTree, target: ChildId, selector: FactSelector) -> Result<(), EE> = mutate_comment(tree, target, selector, None);
        fn flow_to_block(&self, _t: &mut CstTree, _n: ChildId, _i: usize, _tab: bool) -> Result<(), EE> = Ok(());
        fn block_to_flow(&self, _t: &mut CstTree, _n: ChildId) -> Result<(), EE> = Ok(());
        fn reflow_root(&self, _t: &mut CstTree, _i: usize, _tab: bool) -> Result<(), EE> = Ok(());
        fn set_fact(&self, tree: &mut CstTree, target: ChildId, fact: FactEdit) -> Result<(), EE> = { let (sel, text) = match &fact { FactEdit::HeadComment(s) => (FactSelector::HeadComment, s.as_str()), FactEdit::InlineComment(s) => (FactSelector::InlineComment, s.as_str()), FactEdit::FooterComment(s) => (FactSelector::FooterComment, s.as_str()), _ => return Err(EE::UnspellableValue) }; mutate_comment(tree, target, sel, Some(text)) };
        fn delete(&self, tree: &mut CstTree, target: ChildId, policy: CommentPolicy) -> Result<DeleteOutcome, EE> = { let (p, s, e) = resolve_entry(tree, target)?; let (d, h, br, nl, old_pfx) = (tree.first_token(e), compute_hoisted_comment(tree, p, s, e, policy), is_braced(tree, p), detect_nl(tree, p), capture_file_prefix(tree)); BatchEditor::run(tree, |ed| if br { lua_delete_item(ed, p, s, h.as_ref()) } else { apply_hoisted_comment(ed, h.as_ref()); ed.remove_child(p, s); Ok(()) })?; transfer_file_prefix(tree, old_pfx, nl)?; Ok(DeleteOutcome { deleted_first_token: d, hoisted: h }) };
        fn reorder(&self, tree: &mut CstTree, container: ChildId, new_order: &[usize]) -> Result<(), EE> = { let c = container.as_node().ok_or(EE::InvalidTarget)?; let slots = DF::item_indices(tree, c); validate_permutation(slots.len(), new_order)?; let reord: Vec<NodeId> = new_order.iter().map(|&i| tree.child_node(c, slots[i]).ok_or(EE::InvalidTarget)).collect::<Result<_, _>>()?; let (br, ml, (delim, trail), nl, old_pfx) = (is_braced(tree, c), is_multiline_interior(tree, c), lua_delim_style(tree, c), detect_nl(tree, c), capture_file_prefix(tree)); BatchEditor::run(tree, |ed| { if br { lua_rebalance(ed, &reord, delim, ml, trail)?; } else { ensure_nonfinal_nls(ed, &reord, nl)?; } splice_reordered_slots(ed, c, &slots, &reord) })?; transfer_file_prefix(tree, old_pfx, nl) };
        fn move_node(&self, tree: &mut CstTree, src: ChildId, dst: ChildId, pos: Position, policy: CommentPolicy) -> Result<DeleteOutcome, EE> = { let ((sp, sslot, e), dn) = (resolve_entry(tree, src)?, dst.as_node().filter(|&n| tree.kind_of(n) == Some(SK::OBJECT)).ok_or(EE::InvalidTarget)?); let (sbr, dbr) = (is_braced(tree, sp), is_braced(tree, dn)); if !dbr && (tree.kind_of(e) != Some(SK::MEMBER) || is_brk(tree, e)) { return Err(EE::InvalidTarget); } let (dslot, d, h, nl, sml, (sdelim, strail), old_pfx) = (resolve_slot(tree, dn, pos)?, tree.first_token(e), compute_hoisted_comment(tree, sp, sslot, e, policy), detect_nl(tree, dn), is_multiline_interior(tree, sp), lua_delim_style(tree, sp), capture_file_prefix(tree)); BatchEditor::run(tree, |ed| { if sp == dn { apply_hoisted_comment(ed, h.as_ref()); let mut kids = ed.tree().children_of(sp).to_vec(); let (len, it) = (kids.len(), kids.remove(sslot)); kids.insert(dslot - usize::from(sslot < dslot), it); let items: Vec<NodeId> = kids.iter().filter_map(|c| c.as_node().filter(|&n| matches!(ed.tree().kind_of(n), Some(SK::MEMBER | SK::ITEM)))).collect(); if sbr { lua_rebalance(ed, &items, sdelim, sml, strail)?; } else { ensure_nonfinal_nls(ed, &items, nl)?; } ed.splice_children(sp, 0..len, kids); } else { if sbr { lua_delete_item(ed, sp, sslot, h.as_ref())?; } else { apply_hoisted_comment(ed, h.as_ref()); ed.remove_child(sp, sslot); }; if dbr { lua_insert_item(ed, dn, dslot, e)?; } else { lua_set_delim(ed, e, None, false, Some(nl))?; ensure_prev_nl(ed, dn, dslot, nl)?; ed.insert_child(dn, dslot, ChildId::node(e)?); } } Ok(()) })?; transfer_file_prefix(tree, old_pfx, nl)?; Ok(DeleteOutcome { deleted_first_token: d, hoisted: h }) };
        fn resolve_step(&self, tree: &mut CstTree, cur: NodeId, step: EditStep<'_>) -> Result<NodeId, EE> = { if tree.kind_of(cur) != Some(SK::OBJECT) { return Err(EE::NotFound); } match step { EditStep::Index(i) if is_array_table(tree, cur) => { let ci = DF::nth_item_index(tree, cur, i).ok_or(EE::NotFound)?; entry_val_node(tree, tree.child_node(cur, ci).ok_or(EE::InvalidTarget)?).ok_or(EE::InvalidTarget) } EditStep::Key(k) => { let (kb, mut pos_idx) = (k.as_bytes(), 0u64); for &c in tree.children_of(cur) { let Some(cn) = c.as_node() else { continue }; if tree.kind_of(cn) == Some(SK::MEMBER) && decode_member_key_bytes(tree, cn).is_ok_and(|dk| dk.as_ref() == kb) { return entry_val_node(tree, cn).ok_or(EE::InvalidTarget); } else if tree.kind_of(cn) == Some(SK::ITEM) { pos_idx += 1; let mut buf = Vec::new(); write_u64_bytes(pos_idx, &mut buf); if buf.as_slice() == kb { return entry_val_node(tree, cn).ok_or(EE::InvalidTarget); } } } Err(EE::NotFound) } _ => Err(EE::NotFound) } };
        fn set(&self, tree: &mut CstTree, target: ChildId, value: ValueSpec) -> Result<(), EE> = { let nid = target.as_node().ok_or(EE::InvalidTarget)?; let vn = if matches!(tree.kind_of(nid), Some(SK::MEMBER | SK::ITEM)) { entry_val_node(tree, nid).ok_or(EE::InvalidTarget)? } else { nid }; if tree.kind_of(vn) == Some(SK::SCALAR) && (value.is_scalar() || matches!(value, ValueSpec::Raw(_))) { let tid = tree.first_token(vn).ok_or(EE::InvalidTarget)?; let (nk, nf, nb) = format_lua_scalar(&value, tree.token(tid).ok_or(EE::InvalidTarget)?.flags)?; let (lead, trail) = (tree.leading_trivia(tid).to_vec(), tree.trailing_trivia(tid).to_vec()); return BatchEditor::run(tree, |ed| { let nt = tok(ed, nk, nf, &nb, &lead, &trail)?; ed.replace_subtree(vn, 0, nt); Ok(()) }); } let parent = tree.parent_of(vn); let slot = tree.children_of(parent).iter().position(|&c| c.as_node() == Some(vn)).ok_or(EE::InvalidTarget)?; let lead = tree.first_token(vn).map(|t| tree.leading_trivia(t).to_vec()).unwrap_or_default(); let trail = tree.last_token(vn).map(|t| tree.trailing_trivia(t).to_vec()).unwrap_or_default(); let need_ret = parent == tree.root() && !matches!(value, ValueSpec::Array(_) | ValueSpec::Object(_)) && !tree.children_of(parent)[..slot].iter().any(|c| c.as_token().is_some_and(|t| tree.is_tok_kind(t, TK::DIRECTIVE) && tree.token_bytes(t) == b"return")); BatchEditor::run(tree, |ed| { let nv = ChildId::node(build_val(ed, &value, if need_ret { Vec::new() } else { lead.clone() }, trail, 0)?)?; if need_ret { let sp = ed.sp()?; let ret = tok(ed, TK::DIRECTIVE, 0, b"return", &lead, &[sp])?; ed.splice_children(parent, slot..slot + 1, vec![ret, nv]); } else { ed.replace_subtree(parent, slot, nv); } Ok(()) }) };
        fn insert(&self, tree: &mut CstTree, container: ChildId, pos: Position, spec: InsertSpec) -> Result<NodeId, EE> = { let c = container.as_node().filter(|&n| tree.kind_of(n) == Some(SK::OBJECT)).ok_or(EE::InvalidTarget)?; let (braced, ml, nl, slot, old_pfx) = (is_braced(tree, c), is_multiline_interior(tree, c), detect_nl(tree, c), resolve_slot(tree, c, pos)?, capture_file_prefix(tree)); let indent = detect_indent(tree, c).unwrap_or_else(|| if ml && braced { b"  ".to_vec() } else { Vec::new() }); let entry = BatchEditor::run(tree, |ed| { let (mut lead, mut trail) = (Vec::new(), Vec::new()); if ml || !braced { push_indent_trivia(ed, &indent, &mut lead)?; trail.push(ed.nl(nl)?); } let entry = match spec { InsertSpec::Member { key, value } => build_member(ed, &key, &value, lead, trail, braced, 0)?, InsertSpec::Item(value) if braced => { let vn = ChildId::node(build_val(ed, &value, lead, trail, 0)?)?; ed.alloc_synth_node(SK::ITEM, NF::FLOW, 0, &[vn])? } _ => return Err(EE::InvalidTarget) }; if braced { lua_insert_item(ed, c, slot, entry)?; } else { ensure_prev_nl(ed, c, slot, nl)?; ed.insert_child(c, slot, ChildId::node(entry)?); } Ok(entry) })?; transfer_file_prefix(tree, old_pfx, nl)?; Ok(entry) };
        fn rename(&self, tree: &mut CstTree, target: ChildId, new_key: &str) -> Result<(), EE> = { let (parent, _, mn) = resolve_entry(tree, target)?; if tree.kind_of(mn) != Some(SK::MEMBER) { return Err(EE::InvalidTarget); } let (braced, brk, kt) = (is_braced(tree, parent), is_brk(tree, mn), member_key_token(tree, mn).ok_or(EE::InvalidTarget)?); if !brk && is_valid_ident(new_key) { return BatchEditor::run(tree, |ed| { ed.replace_token_bytes_in(mn, kt, new_key.as_bytes().to_vec()); Ok(()) }); } else if !brk && !braced { return Err(EE::BadName); } let (mut ks, lead, trail) = (Vec::new(), tree.leading_trivia(kt).to_vec(), tree.trailing_trivia(kt).to_vec()); let kfl = emit_lua_string_bytes(new_key, FactStyle::Double, false, &mut ks); BatchEditor::run(tree, |ed| { if brk { let nt = tok(ed, TK::STRING, kfl, &ks, &lead, &trail)?; ed.replace_subtree(mn, 1, nt); } else { let kids = vec![tok(ed, TK::PUNCT, 0, b"[", &lead, &[])?, tok(ed, TK::STRING, kfl, &ks, &[], &[])?, tok(ed, TK::PUNCT, 0, b"]", &[], &trail)?]; ed.splice_children(mn, 0..1, kids); } Ok(()) }) };
    );
}
