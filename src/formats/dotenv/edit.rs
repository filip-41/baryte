//! Dotenv [`CstEditDriver`] and public byte-preserving CST edit operations.

#![forbid(unsafe_code)]

use alloc::{borrow::Cow, string::String, vec::Vec};

use super::parse::{
    FLAG_BACKTICK, is_valid_key, member_has_export, member_key_token, member_val_node,
};
use super::write::{can_literal_quote, is_safe_bare_value};
use super::{DotenvCstAdapter, root_value_node};
use crate::model::TreeTape;
use crate::model::cst::driver::{
    CstEditDriver, DeleteOutcome, EditStep, FactEdit, FactSelector, InsertSpec, Position, ValueSpec,
};
use crate::model::cst::editor::{BatchEditor, TapeProvenance};
use crate::model::cst::helpers::{
    apply_hoisted_comment, compute_hoisted_comment, splice_reordered_slots, validate_permutation,
};
use crate::model::cst::layout::EditError as EE;
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{
    ChildId, CstTree, NodeId, TokenId, TriviaKind as TrK, token_flags as TF,
};
use crate::model::cst::trivia::{
    CommentEditor, CommentPolicy, CommentStyle, classify_item_leading, detect_newline_style_opt,
};
use crate::model::cst::{SyntaxKind as SK, TokenKind as TK};
use crate::model::facts::TreeFacts;
use crate::model::write::{write_f64_json_bytes, write_i64_bytes, write_quoted_escaped_str};

macro_rules! env_helpers {
    ($(fn $name:ident($($a:ident : $t:ty),*) -> $r:ty = $b:expr;)*) => {$( fn $name($($a: $t),*) -> $r { $b } )*};
}
env_helpers!(
    fn tok(ed: &mut BatchEditor<'_>, k: TK, fl: u8, b: &[u8], l: &[crate::model::cst::tree::TriviaPiece], r: &[crate::model::cst::tree::TriviaPiece]) -> Result<ChildId, EE> = Ok(ChildId::token(ed.alloc_synth_token(k, fl, b, l, r)?)?);
    fn detect_nl(tree: &CstTree, cur: NodeId) -> &'static [u8] = core::iter::successors(Some(cur), |&n| Some(tree.parent_of(n)).filter(|p| !p.is_none())).find_map(|n| detect_newline_style_opt(tree, n)).unwrap_or(b"\n");
    fn member_slots(tree: &CstTree, c: NodeId) -> Vec<usize> = tree.children_of(c).iter().enumerate().filter_map(|(i, ch)| (tree.kind_of(ch.as_node()?) == Some(SK::MEMBER)).then_some(i)).collect();
    fn resolve_entry(tree: &CstTree, target: ChildId) -> Result<(NodeId, usize, NodeId), EE> = { let mut cur = target.as_node().ok_or(EE::InvalidTarget)?; cur = if tree.kind_of(cur) == Some(SK::SCALAR) { tree.parent_of(cur) } else { cur }; if tree.kind_of(cur) != Some(SK::MEMBER) { return Err(EE::InvalidTarget); } let p = tree.parent_of(cur); let s = tree.children_of(p).iter().position(|&c| c.as_node() == Some(cur)).ok_or(EE::InvalidTarget)?; Ok((p, s, cur)) };
    fn resolve_slot(tree: &CstTree, c: NodeId, pos: Position) -> Result<usize, EE> = { let (slots, end) = (member_slots(tree, c), tree.children_of(c).len()); match pos { Position::First => Ok(slots.first().copied().unwrap_or(end)), Position::Last => Ok(end), Position::At(i) if i < slots.len() => Ok(slots[i]), Position::At(i) if i == slots.len() => Ok(end), Position::At(_) => Err(EE::NotFound), Position::Before(a) | Position::After(a) => { let mut cur = a.as_node().ok_or(EE::InvalidTarget)?; while !cur.is_none() && tree.parent_of(cur) != c { cur = tree.parent_of(cur); } let s = tree.children_of(c).iter().position(|&ch| ch.as_node() == Some(cur)).ok_or(EE::NotFound)?; Ok(s + usize::from(matches!(pos, Position::After(_)))) } } };
    fn member_eq_token(tree: &CstTree, m: NodeId) -> Option<TokenId> = tree.children_of(m).get(1 + usize::from(member_has_export(tree, m)))?.as_token();
    fn file_prefix_len(tree: &CstTree, lead: &[crate::model::cst::tree::TriviaPiece]) -> usize = usize::from(lead.first().is_some_and(|&p| p.kind() == TrK::Other && tree.trivia_bytes(p) == [0xEF, 0xBB, 0xBF]));
    fn capture_file_prefix(tree: &CstTree) -> Option<(NodeId, TokenId)> = tree.first_token_with_owner(tree.root()).filter(|&(_, t)| file_prefix_len(tree, tree.leading_trivia(t)) > 0);
);

fn transfer_file_prefix(tree: &mut CstTree, old: Option<(NodeId, TokenId)>) -> Result<(), EE> {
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
    BatchEditor::run(tree, |ed| {
        ed.set_lead(oo, ot, old_lead[k..].to_vec());
        let cur = ed.tree().leading_trivia(nt);
        if file_prefix_len(ed.tree(), cur) == 0 {
            let mut nl = old_lead[..k].to_vec();
            nl.extend_from_slice(cur);
            ed.set_lead(no, nt, nl);
        }
        Ok(())
    })
}

fn ensure_node_nl(ed: &mut BatchEditor<'_>, node: NodeId, nl: &[u8]) -> Result<(), EE> {
    if let Some((o, lt)) = ed.tree().last_token_with_owner(node)
        && !ed
            .tree()
            .trailing_trivia(lt)
            .iter()
            .any(|p| p.kind() == TrK::Newline)
    {
        let mut nt = ed.tree().trailing_trivia(lt).to_vec();
        nt.push(ed.nl(nl)?);
        ed.set_trail(o, lt, nt);
    }
    Ok(())
}

fn ensure_nonfinal_nls(ed: &mut BatchEditor<'_>, nodes: &[NodeId], nl: &[u8]) -> Result<(), EE> {
    for &n in &nodes[..nodes.len().saturating_sub(1)] {
        ensure_node_nl(ed, n, nl)?;
    }
    Ok(())
}

fn format_dotenv_scalar(
    value: &ValueSpec,
    old_flags: u8,
    eq_has_ws: bool,
) -> Result<(TK, u8, Vec<u8>), EE> {
    let mut b = Vec::new();
    let text = match value {
        ValueSpec::Null => String::new(),
        ValueSpec::Bool(v) => String::from(if *v { "true" } else { "false" }),
        ValueSpec::Int(v) => {
            write_i64_bytes(*v, &mut b);
            String::from_utf8(b).map_err(|_| EE::UnspellableValue)?
        }
        ValueSpec::Float(f) if f.is_finite() => {
            write_f64_json_bytes(*f, &mut b);
            String::from_utf8(b).map_err(|_| EE::UnspellableValue)?
        }
        ValueSpec::String(s) => s.clone(),
        ValueSpec::Raw(raw) => {
            let pfx: &[u8] = if eq_has_ws { b"K= " } else { b"K=" };
            b.extend_from_slice(pfx);
            b.extend_from_slice(raw.as_bytes());
            let tree = super::parse_dotenv_cst(SourceBuf::from_utf8(b)?)?;
            let root = root_value_node(&tree).ok_or(EE::SyntaxError)?;
            let eof_ok = tree
                .last_child_token(tree.root())
                .is_some_and(|e| tree.leading_trivia(e).is_empty());
            let mn = (tree.children_of(root).len() == 1 && eof_ok)
                .then(|| tree.child_node(root, 0))
                .flatten()
                .ok_or(EE::SyntaxError)?;
            let vt = tree
                .first_token(member_val_node(&tree, mn).ok_or(EE::SyntaxError)?)
                .ok_or(EE::SyntaxError)?;
            let tok = tree.token(vt).ok_or(EE::SyntaxError)?;
            if tok.span.offset() != pfx.len() as u32
                || tok.span.len() as usize != raw.len()
                || !tree.trailing_trivia(vt).is_empty()
            {
                return Err(EE::SyntaxError);
            }
            return Ok((tok.token_kind(), tok.flags, tree.token_bytes(vt).to_vec()));
        }
        _ => return Err(EE::UnspellableValue),
    };
    let mut out = Vec::with_capacity(text.len() + 2);
    for (fl, q) in [(TF::SINGLE_QUOTED, b'\''), (FLAG_BACKTICK, b'`')] {
        if (old_flags & fl) != 0 && can_literal_quote(&text, q, false) {
            out.push(q);
            out.extend_from_slice(text.as_bytes());
            out.push(q);
            return Ok((TK::STRING, fl, out));
        }
    }
    if (old_flags & TF::DOUBLE_QUOTED) != 0 || !is_safe_bare_value(&text, false) {
        write_quoted_escaped_str(text.as_bytes(), b'"', false, &mut out);
        return Ok((TK::STRING, TF::DOUBLE_QUOTED, out));
    }
    Ok((TK::SCALAR, 0, text.into_bytes()))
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
    let entry = if tree.kind_of(nid) == Some(SK::SCALAR) {
        tree.parent_of(nid)
    } else {
        nid
    };
    let nl = detect_nl(tree, entry);
    let norm = body.map(|t| {
        if t.contains('\r') {
            Cow::Owned(t.replace("\r\n", "\n").replace('\r', "\n"))
        } else {
            Cow::Borrowed(t)
        }
    });
    match sel {
        FactSelector::HeadComment => {
            let (o, t) = tree
                .first_token_with_owner(entry)
                .ok_or(EE::InvalidTarget)?;
            let old = tree.leading_trivia(t).to_vec();
            let det = classify_item_leading(&old).detached_end;
            BatchEditor::run(tree, |ed| {
                let mut lead: Vec<_> = if det > 0 {
                    old[..det].to_vec()
                } else {
                    old.first()
                        .filter(|p| p.kind() == TrK::Other)
                        .copied()
                        .into_iter()
                        .collect()
                };
                if let Some(ref text) = norm {
                    CommentEditor::push_comment_lines(
                        ed,
                        CommentStyle::HASH_LINE,
                        text,
                        &[],
                        false,
                        nl,
                        &mut lead,
                    )?;
                }
                ed.set_lead(o, t, lead);
                Ok(())
            })
        }
        FactSelector::InlineComment => {
            if body.is_some_and(|s| s.contains(['\n', '\r'])) {
                return Err(EE::UnspellableValue);
            }
            let (o, t) = tree.last_token_with_owner(entry).ok_or(EE::InvalidTarget)?;
            CommentEditor::mutate_inline(tree, o, t, CommentStyle::HASH_LINE, body)
        }
        FactSelector::FooterComment => {
            let root = tree.root();
            let eof = tree
                .last_child_token(root)
                .filter(|&t| tree.is_tok_kind(t, TK::EOF))
                .ok_or(EE::InvalidTarget)?;
            let need_nl = norm.is_some()
                && root_value_node(tree)
                    .and_then(|n| tree.last_token(n))
                    .is_some_and(|lt| {
                        !tree
                            .trailing_trivia(lt)
                            .iter()
                            .any(|p| p.kind() == TrK::Newline)
                    });
            BatchEditor::run(tree, |ed| {
                let mut lead = Vec::new();
                if need_nl {
                    lead.push(ed.nl(nl)?);
                }
                if let Some(ref text) = norm {
                    CommentEditor::push_comment_lines(
                        ed,
                        CommentStyle::HASH_LINE,
                        text,
                        &[],
                        false,
                        nl,
                        &mut lead,
                    )?;
                }
                ed.set_lead(root, eof, lead);
                Ok(())
            })
        }
        _ => Err(EE::UnspellableValue),
    }
}

macro_rules! pub_adapter_ops {
    ($($(#[$m:meta])* fn $name:ident $(<$lt:lifetime>)? (&$s:ident, $($a:ident : $t:ty),*) -> $r:ty = $b:expr;)*) => {
        impl DotenvCstAdapter { $( $(#[$m])* pub fn $name $(<$lt>)? (&$s, $($a: $t),*) -> $r { $b } )* }
    };
}
pub_adapter_ops!(
    /// Parses `src` into a lossless Dotenv [`CstTree`].
    fn parse(&self, src: SourceBuf) -> Result<CstTree, EE> = super::parse_dotenv_cst_with_options(src, self.options());
    /// Validates raw Dotenv bytes under this adapter's options.
    fn validate_bytes(&self, bytes: &[u8]) -> Result<(), EE> = super::validate_with_options(bytes, self.options());
    /// Projects a [`TreeTape`], optional [`TreeFacts`], and provenance map from `tree`.
    fn project_tape<'t>(&self, tree: &'t CstTree) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EE> = super::project_dotenv_tape_with_options(tree, self.options());
    /// Resolves a key path from the Dotenv root object.
    fn resolve_path(&self, tree: &mut CstTree, path: &[EditStep<'_>]) -> Result<NodeId, EE> = { let mut cur = root_value_node(tree).ok_or(EE::InvalidTarget)?; for &s in path { cur = CstEditDriver::resolve_step(self, tree, cur, s)?; } Ok(cur) };
    /// Replaces the value at `target` with `value`, preserving key, `export`, quote style, and EOL.
    fn set(&self, tree: &mut CstTree, target: ChildId, value: ValueSpec) -> Result<(), EE> = CstEditDriver::set(self, tree, target, value);
    /// Replaces the value at `target` with a validated raw Dotenv syntax fragment.
    fn replace_raw(&self, tree: &mut CstTree, target: ChildId, raw: &str) -> Result<(), EE> = CstEditDriver::replace_raw(self, tree, target, raw);
    /// Inserts a new `KEY=VALUE` member at `pos`.
    fn insert(&self, tree: &mut CstTree, container: ChildId, pos: Position, spec: InsertSpec) -> Result<NodeId, EE> = CstEditDriver::insert(self, tree, container, pos, spec);
    /// Deletes a member at `target`, applying `policy` to leading comments.
    fn delete(&self, tree: &mut CstTree, target: ChildId, policy: CommentPolicy) -> Result<(), EE> = CstEditDriver::delete(self, tree, target, policy).map(|_| ());
    /// Renames a member key at `target`.
    fn rename(&self, tree: &mut CstTree, target: ChildId, new_key: &str) -> Result<(), EE> = CstEditDriver::rename(self, tree, target, new_key);
    /// Reorders members according to `new_order`.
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

impl CstEditDriver for DotenvCstAdapter {
    drv_fns!(
        fn parse(&self, src: SourceBuf) -> Result<CstTree, EE> = super::parse_dotenv_cst_with_options(src, self.options());
        fn validate_bytes(&self, bytes: &[u8]) -> Result<(), EE> = super::validate_with_options(bytes, self.options());
        fn project_tape<'t>(&self, tree: &'t CstTree) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EE> = super::project_dotenv_tape_with_options(tree, self.options());
        fn root_value_node(&self, tree: &CstTree) -> Option<NodeId> = root_value_node(tree);
        fn replace_raw(&self, tree: &mut CstTree, target: ChildId, raw: &str) -> Result<(), EE> = self.set(tree, target, ValueSpec::Raw(raw.into()));
        fn delete_fact(&self, tree: &mut CstTree, target: ChildId, selector: FactSelector) -> Result<(), EE> = mutate_comment(tree, target, selector, None);
        fn flow_to_block(&self, _t: &mut CstTree, _n: ChildId, _i: usize, _tab: bool) -> Result<(), EE> = Ok(());
        fn block_to_flow(&self, _t: &mut CstTree, _n: ChildId) -> Result<(), EE> = Err(EE::LayoutConflict);
        fn reflow_root(&self, _t: &mut CstTree, _i: usize, _tab: bool) -> Result<(), EE> = Ok(());
        fn set_fact(&self, tree: &mut CstTree, target: ChildId, fact: FactEdit) -> Result<(), EE> = { let (sel, text) = match &fact { FactEdit::HeadComment(s) => (FactSelector::HeadComment, s.as_str()), FactEdit::InlineComment(s) => (FactSelector::InlineComment, s.as_str()), FactEdit::FooterComment(s) => (FactSelector::FooterComment, s.as_str()), _ => return Err(EE::UnspellableValue) }; mutate_comment(tree, target, sel, Some(text)) };
        fn delete(&self, tree: &mut CstTree, target: ChildId, policy: CommentPolicy) -> Result<DeleteOutcome, EE> = { let (parent, slot, entry) = resolve_entry(tree, target)?; let (deleted_first_token, hoisted, old_pfx) = (tree.first_token(entry), compute_hoisted_comment(tree, parent, slot, entry, policy), capture_file_prefix(tree)); BatchEditor::run(tree, |ed| { apply_hoisted_comment(ed, hoisted.as_ref()); ed.remove_child(parent, slot); Ok(()) })?; transfer_file_prefix(tree, old_pfx)?; Ok(DeleteOutcome { deleted_first_token, hoisted }) };
        fn rename(&self, tree: &mut CstTree, target: ChildId, new_key: &str) -> Result<(), EE> = { if !is_valid_key(new_key) { return Err(EE::BadName); } let (_, _, mn) = resolve_entry(tree, target)?; let kt = member_key_token(tree, mn).ok_or(EE::InvalidTarget)?; BatchEditor::run(tree, |ed| { ed.replace_token_bytes_in(mn, kt, new_key.as_bytes().to_vec()); Ok(()) }) };
        fn reorder(&self, tree: &mut CstTree, container: ChildId, new_order: &[usize]) -> Result<(), EE> = { let c = container.as_node().ok_or(EE::InvalidTarget)?; let slots = member_slots(tree, c); validate_permutation(slots.len(), new_order)?; let reord: Vec<NodeId> = new_order.iter().map(|&i| tree.child_node(c, slots[i]).ok_or(EE::InvalidTarget)).collect::<Result<_, _>>()?; let (nl, old_pfx) = (detect_nl(tree, c), capture_file_prefix(tree)); BatchEditor::run(tree, |ed| { ensure_nonfinal_nls(ed, &reord, nl)?; splice_reordered_slots(ed, c, &slots, &reord) })?; transfer_file_prefix(tree, old_pfx) };
        fn move_node(&self, tree: &mut CstTree, src: ChildId, dst: ChildId, pos: Position, policy: CommentPolicy) -> Result<DeleteOutcome, EE> = { let ((sp, sslot, entry), dn) = (resolve_entry(tree, src)?, dst.as_node().ok_or(EE::InvalidTarget)?); if sp != dn { return Err(EE::InvalidTarget); } let (dslot, deleted_first_token, hoisted, nl, old_pfx) = (resolve_slot(tree, dn, pos)?, tree.first_token(entry), compute_hoisted_comment(tree, sp, sslot, entry, policy), detect_nl(tree, sp), capture_file_prefix(tree)); BatchEditor::run(tree, |ed| { apply_hoisted_comment(ed, hoisted.as_ref()); let mut kids = ed.tree().children_of(sp).to_vec(); let (len, it) = (kids.len(), kids.remove(sslot)); kids.insert(dslot - usize::from(sslot < dslot), it); let items: Vec<NodeId> = kids.iter().filter_map(|c| c.as_node().filter(|&n| ed.tree().kind_of(n) == Some(SK::MEMBER))).collect(); ensure_nonfinal_nls(ed, &items, nl)?; ed.splice_children(sp, 0..len, kids); Ok(()) })?; transfer_file_prefix(tree, old_pfx)?; Ok(DeleteOutcome { deleted_first_token, hoisted }) };
        fn resolve_step(&self, tree: &mut CstTree, cur: NodeId, step: EditStep<'_>) -> Result<NodeId, EE> = { let (Some(SK::OBJECT), EditStep::Key(k)) = (tree.kind_of(cur), step) else { return Err(EE::NotFound); }; let kb = k.as_bytes(); tree.children_of(cur).iter().find_map(|c| { let mn = c.as_node().filter(|&n| tree.kind_of(n) == Some(SK::MEMBER) && member_key_token(tree, n).is_some_and(|t| tree.token_bytes(t) == kb))?; member_val_node(tree, mn) }).ok_or(EE::NotFound) };
        fn set(&self, tree: &mut CstTree, target: ChildId, value: ValueSpec) -> Result<(), EE> = { let nid = target.as_node().ok_or(EE::InvalidTarget)?; let vn = match tree.kind_of(nid) { Some(SK::SCALAR) => nid, Some(SK::MEMBER) => member_val_node(tree, nid).ok_or(EE::InvalidTarget)?, _ => return Err(EE::InvalidTarget) }; let vt = tree.first_token(vn).ok_or(EE::InvalidTarget)?; let pm = tree.parent_of(vn); let eq_has_ws = tree.kind_of(pm) == Some(SK::MEMBER) && member_eq_token(tree, pm).is_some_and(|t| !tree.trailing_trivia(t).is_empty()); let (nk, nf, nb) = format_dotenv_scalar(&value, tree.token(vt).ok_or(EE::InvalidTarget)?.flags, eq_has_ws)?; let (lead, mut trail) = (tree.leading_trivia(vt).to_vec(), tree.trailing_trivia(vt).to_vec()); let need_sp = (nf & (TF::SINGLE_QUOTED | TF::DOUBLE_QUOTED | FLAG_BACKTICK)) == 0 && trail.first().is_some_and(|p| p.kind().is_comment()); BatchEditor::run(tree, |ed| { if need_sp { trail.insert(0, ed.sp()?); } let nt = tok(ed, nk, nf, &nb, &lead, &trail)?; ed.replace_subtree(vn, 0, nt); Ok(()) }) };
        fn insert(&self, tree: &mut CstTree, container: ChildId, pos: Position, spec: InsertSpec) -> Result<NodeId, EE> = { let (c, InsertSpec::Member { key, value }) = (container.as_node().ok_or(EE::InvalidTarget)?, spec) else { return Err(EE::InvalidTarget); }; if tree.kind_of(c) != Some(SK::OBJECT) { return Err(EE::InvalidTarget); } else if !is_valid_key(&key) { return Err(EE::BadName); } let (slot, nl, (vk, vf, vb), old_pfx) = (resolve_slot(tree, c, pos)?, detect_nl(tree, c), format_dotenv_scalar(&value, 0, false)?, capture_file_prefix(tree)); let mn = BatchEditor::run(tree, |ed| { if let Some(prev) = ed.tree().children_of(c)[..slot].iter().rev().find_map(|x| x.as_node()) { ensure_node_nl(ed, prev, nl)?; } let nl_tp = ed.nl(nl)?; let (kt, eq, vt) = (tok(ed, TK::IDENT, 0, key.as_bytes(), &[], &[])?, tok(ed, TK::PUNCT, 0, b"=", &[], &[])?, tok(ed, vk, vf, &vb, &[], &[nl_tp])?); let vn = ChildId::node(ed.alloc_synth_node(SK::SCALAR, 0, 0, &[vt])?)?; let mn = ed.alloc_synth_node(SK::MEMBER, 0, 0, &[kt, eq, vn])?; ed.insert_child(c, slot, ChildId::node(mn)?); Ok(mn) })?; transfer_file_prefix(tree, old_pfx)?; Ok(mn) };
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn move_node_adds_nl_and_preserves_bom() {
        let env = DotenvCstAdapter::default();
        let mut t = env
            .parse(SourceBuf::from_utf8("\u{FEFF}A=1\nB=2 # note".as_bytes().to_vec()).unwrap())
            .unwrap();
        let r = root_value_node(&t).unwrap();
        let b = env.resolve_path(&mut t, &[EditStep::Key("B")]).unwrap();
        CstEditDriver::move_node(
            &env,
            &mut t,
            ChildId::node(b).unwrap(),
            ChildId::node(r).unwrap(),
            Position::First,
            CommentPolicy::DeleteAttached,
        )
        .unwrap();
        assert_eq!(t.render(), "\u{FEFF}B=2 # note\nA=1\n".as_bytes());
    }
}
