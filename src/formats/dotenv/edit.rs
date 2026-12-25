//! Dotenv [`CstEditDriver`] and public byte-preserving CST edit operations.

#![forbid(unsafe_code)]

use alloc::{string::String, vec::Vec};

use super::parse::{
    FLAG_BACKTICK, is_valid_key, member_has_export, member_key_token, member_val_node,
};
use super::write::{can_literal_quote, is_safe_bare_value};
use super::{DotenvCstAdapter, root_value_node};
use crate::model::TreeTape;
use crate::model::cst::driver::{
    CstEditDriver, DeleteOutcome, EditStep, FactEdit, FactSelector, InsertSpec, Position,
    ValueSpec, impl_kv_cst_adapter,
};
use crate::model::cst::editor::{BatchEditor, TapeProvenance};
use crate::model::cst::helpers::{
    capture_file_prefix, detect_newline_with_ancestors, ensure_node_nl, ensure_prev_newline,
    has_nl, kv_delete_member, kv_member_slots, kv_move_member_same, kv_reorder_members,
    mutate_kv_comment, resolve_child_slot, resolve_entry_by_kind, synth_tok, transfer_file_prefix,
};
use crate::model::cst::layout::{EditError as EE, EditError};
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{ChildId, CstTree, NodeId, TokenId, token_flags as TF};
use crate::model::cst::trivia::{CommentPolicy, CommentStyle};
use crate::model::cst::{SyntaxKind as SK, TokenKind as TK};
use crate::model::facts::TreeFacts;
use crate::model::write::{write_f64_json_bytes, write_i64_bytes, write_quoted_escaped_str};

fn member_eq_token(tree: &CstTree, m: NodeId) -> Option<TokenId> {
    tree.children_of(m)
        .get(1 + usize::from(member_has_export(tree, m)))?
        .as_token()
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
    let nid = target.as_node().ok_or(EE::InvalidTarget)?;
    let entry = if tree.kind_of(nid) == Some(SK::SCALAR) {
        tree.parent_of(nid)
    } else {
        nid
    };
    let inline = if sel == FactSelector::InlineComment {
        Some(tree.last_token_with_owner(entry).ok_or(EE::InvalidTarget)?)
    } else {
        None
    };
    let need_nl = root_value_node(tree)
        .and_then(|n| tree.last_token(n))
        .is_some_and(|lt| !has_nl(tree.trailing_trivia(lt)));
    mutate_kv_comment(
        tree,
        entry,
        sel,
        body,
        CommentStyle::HASH_LINE,
        inline,
        |ed, nl, lead| {
            if need_nl {
                lead.push(ed.nl(nl)?);
            }
            Ok(())
        },
    )
}

impl_kv_cst_adapter!(DotenvCstAdapter);

macro_rules! drv { ($($i:item)*) => { $($i)* }; }
impl CstEditDriver for DotenvCstAdapter {
    drv! {
        fn parse(&self, src: SourceBuf) -> Result<CstTree, EE> { super::parse_dotenv_cst_with_options(src, self.options()) }
        fn validate_bytes(&self, bytes: &[u8]) -> Result<(), EE> { super::validate_with_options(bytes, self.options()) }
        fn project_tape<'t>(&self, tree: &'t CstTree) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EE> { super::project_dotenv_tape_with_options(tree, self.options()) }
        fn root_value_node(&self, tree: &CstTree) -> Option<NodeId> { root_value_node(tree) }
        fn delete(&self, tree: &mut CstTree, target: ChildId, policy: CommentPolicy) -> Result<DeleteOutcome, EE> { kv_delete_member(tree, target, policy) }
        fn reorder(&self, tree: &mut CstTree, container: ChildId, new_order: &[usize]) -> Result<(), EE> { kv_reorder_members(tree, container, new_order, ensure_node_nl) }
        fn move_node(&self, tree: &mut CstTree, src: ChildId, dst: ChildId, pos: Position, policy: CommentPolicy) -> Result<DeleteOutcome, EE> { kv_move_member_same(tree, src, dst, pos, policy, ensure_node_nl) }
        fn delete_fact(&self, tree: &mut CstTree, target: ChildId, selector: FactSelector) -> Result<(), EE> { mutate_comment(tree, target, selector, None) }
        fn set_fact(&self, tree: &mut CstTree, target: ChildId, fact: FactEdit) -> Result<(), EE> { let (sel, text) = match &fact { FactEdit::HeadComment(s) => (FactSelector::HeadComment, s.as_str()), FactEdit::InlineComment(s) => (FactSelector::InlineComment, s.as_str()), FactEdit::FooterComment(s) => (FactSelector::FooterComment, s.as_str()), _ => return Err(EE::UnspellableValue) }; mutate_comment(tree, target, sel, Some(text)) }
        fn rename(&self, tree: &mut CstTree, target: ChildId, new_key: &str) -> Result<(), EE> { if !is_valid_key(new_key) { return Err(EE::BadName); } let (_, _, mn) = resolve_entry_by_kind(tree, target, |k| k == SK::MEMBER, |k| k == SK::SCALAR)?; let kt = member_key_token(tree, mn).ok_or(EE::InvalidTarget)?; BatchEditor::run(tree, |ed| { ed.replace_token_bytes_in(mn, kt, new_key.as_bytes().to_vec()); Ok(()) }) }
        fn resolve_step(&self, tree: &mut CstTree, cur: NodeId, step: EditStep<'_>) -> Result<NodeId, EE> { let (Some(SK::OBJECT), EditStep::Key(k)) = (tree.kind_of(cur), step) else { return Err(EE::NotFound); }; let kb = k.as_bytes(); tree.children_of(cur).iter().find_map(|c| { let mn = c.as_node().filter(|&n| tree.kind_of(n) == Some(SK::MEMBER) && member_key_token(tree, n).is_some_and(|t| tree.token_bytes(t) == kb))?; member_val_node(tree, mn) }).ok_or(EE::NotFound) }
        fn set(&self, tree: &mut CstTree, target: ChildId, value: ValueSpec) -> Result<(), EE> { let nid = target.as_node().ok_or(EE::InvalidTarget)?; let vn = match tree.kind_of(nid) { Some(SK::SCALAR) => nid, Some(SK::MEMBER) => member_val_node(tree, nid).ok_or(EE::InvalidTarget)?, _ => return Err(EE::InvalidTarget) }; let vt = tree.first_token(vn).ok_or(EE::InvalidTarget)?; let pm = tree.parent_of(vn); let eq_ws = tree.kind_of(pm) == Some(SK::MEMBER) && member_eq_token(tree, pm).is_some_and(|t| !tree.trailing_trivia(t).is_empty()); let (nk, nf, nb) = format_dotenv_scalar(&value, tree.token(vt).ok_or(EE::InvalidTarget)?.flags, eq_ws)?; let (lead, mut trail) = (tree.leading_trivia(vt).to_vec(), tree.trailing_trivia(vt).to_vec()); let need_sp = (nf & (TF::SINGLE_QUOTED | TF::DOUBLE_QUOTED | FLAG_BACKTICK)) == 0 && trail.first().is_some_and(|p| p.kind().is_comment()); BatchEditor::run(tree, |ed| { if need_sp { trail.insert(0, ed.sp()?); } let nt = synth_tok(ed, nk, nf, &nb, &lead, &trail)?; ed.replace_subtree(vn, 0, nt); Ok(()) }) }
        fn insert(&self, tree: &mut CstTree, container: ChildId, pos: Position, spec: InsertSpec) -> Result<NodeId, EE> { let (c, InsertSpec::Member { key, value }) = (container.as_node().ok_or(EE::InvalidTarget)?, spec) else { return Err(EE::InvalidTarget); }; if tree.kind_of(c) != Some(SK::OBJECT) { return Err(EE::InvalidTarget); } else if !is_valid_key(&key) { return Err(EE::BadName); } let (slots, end) = (kv_member_slots(tree, c), tree.children_of(c).len()); let (slot, nl, (vk, vf, vb), old_pfx) = (resolve_child_slot(tree, c, &slots, slots.first().copied().unwrap_or(end), end, pos)?, detect_newline_with_ancestors(tree, c), format_dotenv_scalar(&value, 0, false)?, capture_file_prefix(tree, false)); let mn = BatchEditor::run(tree, |ed| { ensure_prev_newline(ed, c, slot, nl)?; let nl_tp = ed.nl(nl)?; let (kt, eq, vt) = (synth_tok(ed, TK::IDENT, 0, key.as_bytes(), &[], &[])?, synth_tok(ed, TK::PUNCT, 0, b"=", &[], &[])?, synth_tok(ed, vk, vf, &vb, &[], &[nl_tp])?); let vn = ChildId::node(ed.alloc_synth_node(SK::SCALAR, 0, 0, &[vt])?)?; let mn = ed.alloc_synth_node(SK::MEMBER, 0, 0, &[kt, eq, vn])?; ed.insert_child(c, slot, ChildId::node(mn)?); Ok(mn) })?; transfer_file_prefix(tree, old_pfx, false, nl)?; Ok(mn) }
    }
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
        let (r, b) = (
            root_value_node(&t).unwrap(),
            env.resolve_path(&mut t, &[EditStep::Key("B")]).unwrap(),
        );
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
