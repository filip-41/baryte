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
    CstEditDriver, DeleteOutcome, EditStep, FactEdit, FactSelector, InsertSpec, Position, ValueSpec,
};
use crate::model::cst::editor::{BatchEditor, TapeProvenance};
use crate::model::cst::helpers::{
    apply_hoisted_comment, compute_hoisted_comment, validate_permutation,
};
use crate::model::cst::layout::{DelimitedFlow as DF, EditError as EE};
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{
    ChildId, CstTree, NodeId, TriviaKind as TrK, TriviaPiece as Tp, node_flags as NF,
    token_flags as TF,
};
use crate::model::cst::trivia::{
    CommentEditor, CommentPolicy, CommentStyle, detect_indent, detect_newline_style_opt,
    is_multiline_interior,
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

fn detect_nl(tree: &CstTree, mut cur: NodeId) -> &'static [u8] {
    while !cur.is_none() {
        if let Some(nl) = detect_newline_style_opt(tree, cur) {
            return nl;
        }
        cur = tree.parent_of(cur);
    }
    b"\n"
}

fn format_lua_scalar(value: &ValueSpec, old_flags: u8) -> Result<(TK, u8, Vec<u8>), EE> {
    let mut b = Vec::new();
    match value {
        ValueSpec::Null => Ok((TK::NULL, 0, b"nil".to_vec())),
        ValueSpec::Bool(v) => Ok((
            TK::BOOL,
            0,
            if *v {
                b"true".to_vec()
            } else {
                b"false".to_vec()
            },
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
    match val {
        ValueSpec::Array(items) => {
            let open = ed.alloc_synth_token(TK::PUNCT, 0, b"{", &lead, &[])?;
            let mut kids = vec![ChildId::token(open)?];
            for (i, item) in items.iter().enumerate() {
                let mut ik = vec![ChildId::node(build_val(
                    ed,
                    item,
                    Vec::new(),
                    Vec::new(),
                    depth + 1,
                )?)?];
                if i + 1 < items.len() {
                    let sp = ed.sp()?;
                    ik.push(ChildId::token(ed.alloc_synth_token(
                        TK::PUNCT,
                        0,
                        b",",
                        &[],
                        &[sp],
                    )?)?);
                }
                kids.push(ChildId::node(ed.alloc_synth_node(
                    SK::ITEM,
                    NF::FLOW,
                    0,
                    &ik,
                )?)?);
            }
            kids.push(ChildId::token(ed.alloc_synth_token(
                TK::PUNCT,
                0,
                b"}",
                &[],
                &trail,
            )?)?);
            Ok(ed.alloc_synth_node(SK::OBJECT, NF::FLOW, 0, &kids)?)
        }
        ValueSpec::Object(members) => {
            let open = ed.alloc_synth_token(TK::PUNCT, 0, b"{", &lead, &[])?;
            let mut kids = vec![ChildId::token(open)?];
            for (i, (k, v)) in members.iter().enumerate() {
                let mn = build_member(ed, k, v, Vec::new(), Vec::new(), true, depth + 1)?;
                if i + 1 < members.len() {
                    let sp = ed.sp()?;
                    let cm = ed.alloc_synth_token(TK::PUNCT, 0, b",", &[], &[sp])?;
                    ed.push_child(mn, ChildId::token(cm)?);
                }
                kids.push(ChildId::node(mn)?);
            }
            kids.push(ChildId::token(ed.alloc_synth_token(
                TK::PUNCT,
                0,
                b"}",
                &[],
                &trail,
            )?)?);
            Ok(ed.alloc_synth_node(SK::OBJECT, NF::FLOW, 0, &kids)?)
        }
        _ => {
            let (tk, fl, bytes) = format_lua_scalar(val, 0)?;
            let tok = ed.alloc_synth_token(tk, fl, &bytes, &lead, &trail)?;
            Ok(ed.alloc_synth_node(SK::SCALAR, 0, 0, &[ChildId::token(tok)?])?)
        }
    }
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
    let eq = ed.alloc_synth_token(TK::PUNCT, 0, b"=", &[], &[sp2])?;
    let vn = build_val(ed, val, Vec::new(), trail, depth)?;
    let fl = if braced { NF::FLOW } else { 0 };
    if is_valid_ident(key) {
        let kt = ed.alloc_synth_token(TK::IDENT, 0, key.as_bytes(), &lead, &[sp1])?;
        Ok(ed.alloc_synth_node(
            SK::MEMBER,
            fl,
            0,
            &[ChildId::token(kt)?, ChildId::token(eq)?, ChildId::node(vn)?],
        )?)
    } else if braced {
        let lb = ed.alloc_synth_token(TK::PUNCT, 0, b"[", &lead, &[])?;
        let mut ks = Vec::new();
        let kfl = emit_lua_string_bytes(key, FactStyle::Double, false, &mut ks);
        let kt = ed.alloc_synth_token(TK::STRING, kfl, &ks, &[], &[])?;
        let rb = ed.alloc_synth_token(TK::PUNCT, 0, b"]", &[], &[sp1])?;
        Ok(ed.alloc_synth_node(
            SK::MEMBER,
            fl,
            0,
            &[
                ChildId::token(lb)?,
                ChildId::token(kt)?,
                ChildId::token(rb)?,
                ChildId::token(eq)?,
                ChildId::node(vn)?,
            ],
        )?)
    } else {
        Err(EE::BadName)
    }
}

fn is_braced(tree: &CstTree, nid: NodeId) -> bool {
    tree.node(nid).is_some_and(|n| n.has_flag(NF::FLOW))
}

fn resolve_entry(tree: &CstTree, target: ChildId) -> Result<(NodeId, usize, NodeId), EE> {
    let mut cur = target.as_node().ok_or(EE::InvalidTarget)?;
    if !matches!(tree.kind_of(cur), Some(SK::MEMBER | SK::ITEM)) {
        cur = tree.parent_of(cur);
    }
    if !matches!(tree.kind_of(cur), Some(SK::MEMBER | SK::ITEM)) {
        return Err(EE::InvalidTarget);
    }
    let p = tree.parent_of(cur);
    let s = tree
        .children_of(p)
        .iter()
        .position(|&c| c.as_node() == Some(cur))
        .ok_or(EE::InvalidTarget)?;
    Ok((p, s, cur))
}

fn resolve_slot(tree: &CstTree, c: NodeId, pos: Position) -> Result<usize, EE> {
    let (slots, braced, len) = (
        DF::item_indices(tree, c),
        is_braced(tree, c),
        tree.children_of(c).len(),
    );
    let first = slots
        .first()
        .copied()
        .unwrap_or(usize::from(braced && len >= 1));
    let end = if braced && len >= 1 { len - 1 } else { len };
    match pos {
        Position::First => Ok(first),
        Position::Last => Ok(end),
        Position::At(i) if i < slots.len() => Ok(slots[i]),
        Position::At(i) if i == slots.len() => Ok(end),
        Position::At(_) => Err(EE::NotFound),
        Position::Before(a) | Position::After(a) => {
            let mut cur = a.as_node().ok_or(EE::InvalidTarget)?;
            while !cur.is_none() && tree.parent_of(cur) != c {
                cur = tree.parent_of(cur);
            }
            let s = tree
                .children_of(c)
                .iter()
                .position(|&ch| ch.as_node() == Some(cur))
                .ok_or(EE::NotFound)?;
            Ok(s + usize::from(matches!(pos, Position::After(_))))
        }
    }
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
            let (ind, ml) = (
                detect_indent(tree, nid).unwrap_or_default(),
                is_multiline_interior(tree, nid),
            );
            CommentEditor::mutate_footer(tree, nid, close, LUA_COMMENT, ml, nl, &ind, &[], body)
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
        fn delete(&self, tree: &mut CstTree, target: ChildId, policy: CommentPolicy) -> Result<DeleteOutcome, EE> = { let (p, s, e) = resolve_entry(tree, target)?; let (d, h, br) = (tree.first_token(e), compute_hoisted_comment(tree, p, s, e, policy), is_braced(tree, p)); BatchEditor::run(tree, |ed| if br { DF::delete_item(ed, p, s, policy) } else { apply_hoisted_comment(ed, h.as_ref()); ed.remove_child(p, s); Ok(()) })?; Ok(DeleteOutcome { deleted_first_token: d, hoisted: h }) };
        fn reorder(&self, tree: &mut CstTree, container: ChildId, new_order: &[usize]) -> Result<(), EE> = { let c = container.as_node().ok_or(EE::InvalidTarget)?; if is_braced(tree, c) { return BatchEditor::run(tree, |ed| DF::reorder_items(ed, c, new_order)); } let slots = DF::item_indices(tree, c); validate_permutation(slots.len(), new_order)?; let reord: Vec<NodeId> = new_order.iter().map(|&i| tree.child_node(c, slots[i]).ok_or(EE::InvalidTarget)).collect::<Result<_, _>>()?; BatchEditor::run(tree, |ed| { let mut kids = ed.tree().children_of(c).to_vec(); let len = kids.len(); for (&s, &n) in slots.iter().zip(&reord) { kids[s] = ChildId::node(n)?; } ed.splice_children(c, 0..len, kids); Ok(()) }) };
        fn move_node(&self, tree: &mut CstTree, src: ChildId, dst: ChildId, pos: Position, policy: CommentPolicy) -> Result<DeleteOutcome, EE> = { let ((sp, sslot, e), dn) = (resolve_entry(tree, src)?, dst.as_node().filter(|&n| tree.kind_of(n) == Some(SK::OBJECT)).ok_or(EE::InvalidTarget)?); let (dslot, d, h, br) = (resolve_slot(tree, dn, pos)?, tree.first_token(e), compute_hoisted_comment(tree, sp, sslot, e, policy), is_braced(tree, dn)); BatchEditor::run(tree, |ed| { apply_hoisted_comment(ed, h.as_ref()); if sp == dn { let mut kids = ed.tree().children_of(sp).to_vec(); let (len, it) = (kids.len(), kids.remove(sslot)); kids.insert(dslot - usize::from(sslot < dslot), it); ed.splice_children(sp, 0..len, kids); } else { ed.remove_child(sp, sslot); if br { DF::insert_item(ed, dn, dslot, e, true)?; } else { ed.insert_child(dn, dslot, ChildId::node(e)?); } } Ok(()) })?; Ok(DeleteOutcome { deleted_first_token: d, hoisted: h }) };
        fn resolve_step(&self, tree: &mut CstTree, cur: NodeId, step: EditStep<'_>) -> Result<NodeId, EE> = { if tree.kind_of(cur) != Some(SK::OBJECT) { return Err(EE::NotFound); } match step { EditStep::Index(i) if is_array_table(tree, cur) => { let ci = DF::nth_item_index(tree, cur, i).ok_or(EE::NotFound)?; entry_val_node(tree, tree.child_node(cur, ci).ok_or(EE::InvalidTarget)?).ok_or(EE::InvalidTarget) } EditStep::Key(k) => { let (kb, mut pos_idx) = (k.as_bytes(), 0u64); for &c in tree.children_of(cur) { let Some(cn) = c.as_node() else { continue }; if tree.kind_of(cn) == Some(SK::MEMBER) && decode_member_key_bytes(tree, cn).is_ok_and(|dk| dk.as_ref() == kb) { return entry_val_node(tree, cn).ok_or(EE::InvalidTarget); } else if tree.kind_of(cn) == Some(SK::ITEM) { pos_idx += 1; let mut buf = Vec::new(); write_u64_bytes(pos_idx, &mut buf); if buf.as_slice() == kb { return entry_val_node(tree, cn).ok_or(EE::InvalidTarget); } } } Err(EE::NotFound) } _ => Err(EE::NotFound) } };
        fn set(&self, tree: &mut CstTree, target: ChildId, value: ValueSpec) -> Result<(), EE> = { let nid = target.as_node().ok_or(EE::InvalidTarget)?; let vn = if matches!(tree.kind_of(nid), Some(SK::MEMBER | SK::ITEM)) { entry_val_node(tree, nid).ok_or(EE::InvalidTarget)? } else { nid }; if tree.kind_of(vn) == Some(SK::SCALAR) && (value.is_scalar() || matches!(value, ValueSpec::Raw(_))) { let tid = tree.first_token(vn).ok_or(EE::InvalidTarget)?; let (nk, nf, nb) = format_lua_scalar(&value, tree.token(tid).ok_or(EE::InvalidTarget)?.flags)?; let (lead, trail) = (tree.leading_trivia(tid).to_vec(), tree.trailing_trivia(tid).to_vec()); return BatchEditor::run(tree, |ed| { let nt = ed.alloc_synth_token(nk, nf, &nb, &lead, &trail)?; ed.replace_subtree(vn, 0, ChildId::token(nt)?); Ok(()) }); } let parent = tree.parent_of(vn); let slot = tree.children_of(parent).iter().position(|&c| c.as_node() == Some(vn)).ok_or(EE::InvalidTarget)?; let lead = tree.first_token(vn).map(|t| tree.leading_trivia(t).to_vec()).unwrap_or_default(); let trail = tree.last_token(vn).map(|t| tree.trailing_trivia(t).to_vec()).unwrap_or_default(); BatchEditor::run(tree, |ed| { let nv = build_val(ed, &value, lead, trail, 0)?; ed.replace_subtree(parent, slot, ChildId::node(nv)?); Ok(()) }) };
        fn insert(&self, tree: &mut CstTree, container: ChildId, pos: Position, spec: InsertSpec) -> Result<NodeId, EE> = { let c = container.as_node().filter(|&n| tree.kind_of(n) == Some(SK::OBJECT)).ok_or(EE::InvalidTarget)?; let (braced, ml, nl, slot) = (is_braced(tree, c), is_multiline_interior(tree, c), detect_nl(tree, c), resolve_slot(tree, c, pos)?); let indent = detect_indent(tree, c).unwrap_or_else(|| if ml && braced { b"  ".to_vec() } else { Vec::new() }); BatchEditor::run(tree, |ed| { let (mut lead, mut trail) = (Vec::new(), Vec::new()); if ml || !braced { if !indent.is_empty() { let k = if indent[0] == b'\t' { TrK::Tab } else { TrK::Space }; lead.push(ed.make_synth_trivia(k, &indent)?); } trail.push(ed.nl(nl)?); } let entry = match spec { InsertSpec::Member { key, value } => build_member(ed, &key, &value, lead, trail, braced, 0)?, InsertSpec::Item(value) if braced => { let vn = build_val(ed, &value, lead, trail, 0)?; ed.alloc_synth_node(SK::ITEM, NF::FLOW, 0, &[ChildId::node(vn)?])? } _ => return Err(EE::InvalidTarget) }; if braced { DF::insert_item(ed, c, slot, entry, true)?; } else { if let Some(prev) = ed.tree().children_of(c)[..slot].iter().rev().find_map(|x| x.as_node()) && let Some((o, lt)) = ed.tree().last_token_with_owner(prev) && !ed.tree().trailing_trivia(lt).iter().any(|p| p.kind() == TrK::Newline) { let mut nt = ed.tree().trailing_trivia(lt).to_vec(); nt.push(ed.nl(nl)?); ed.set_trail(o, lt, nt); } ed.insert_child(c, slot, ChildId::node(entry)?); } Ok(entry) }) };
        fn rename(&self, tree: &mut CstTree, target: ChildId, new_key: &str) -> Result<(), EE> = { let (parent, _, mn) = resolve_entry(tree, target)?; if tree.kind_of(mn) != Some(SK::MEMBER) { return Err(EE::InvalidTarget); } let braced = is_braced(tree, parent); let is_brk = tree.children_of(mn).first().and_then(|c| c.as_token()).is_some_and(|t| tree.is_tok_kind(t, TK::PUNCT) && tree.token_bytes(t) == b"["); let kt = member_key_token(tree, mn).ok_or(EE::InvalidTarget)?; if !is_brk && is_valid_ident(new_key) { return BatchEditor::run(tree, |ed| { ed.replace_token_bytes_in(mn, kt, new_key.as_bytes().to_vec()); Ok(()) }); } else if !is_brk && !braced { return Err(EE::BadName); } let (mut ks, lead, trail) = (Vec::new(), tree.leading_trivia(kt).to_vec(), tree.trailing_trivia(kt).to_vec()); let kfl = emit_lua_string_bytes(new_key, FactStyle::Double, false, &mut ks); BatchEditor::run(tree, |ed| { if is_brk { let nt = ed.alloc_synth_token(TK::STRING, kfl, &ks, &lead, &trail)?; ed.replace_subtree(mn, 1, ChildId::token(nt)?); } else { let lb = ed.alloc_synth_token(TK::PUNCT, 0, b"[", &lead, &[])?; let nkt = ed.alloc_synth_token(TK::STRING, kfl, &ks, &[], &[])?; let rb = ed.alloc_synth_token(TK::PUNCT, 0, b"]", &[], &trail)?; ed.splice_children(mn, 0..1, vec![ChildId::token(lb)?, ChildId::token(nkt)?, ChildId::token(rb)?]); } Ok(()) }) };
    );
}
