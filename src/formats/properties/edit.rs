//! Java `.properties` [`CstEditDriver`] and public byte-preserving CST edit operations.

#![forbid(unsafe_code)]

use alloc::{string::String, vec, vec::Vec};

use super::parse::{decode_properties_text, member_key_token, member_sep_token, member_val_node};
use super::write::escape_prop_bytes;
use super::{PropertiesCstAdapter, root_value_node};
use crate::model::TreeTape;
use crate::model::cst::driver::{
    CstEditDriver, DeleteOutcome, EditStep, FactEdit, FactSelector, InsertSpec, Position,
    ValueSpec, impl_kv_cst_adapter,
};
use crate::model::cst::editor::{BatchEditor, TapeProvenance};
use crate::model::cst::helpers::{
    capture_file_prefix, collect_hws_bytes, detect_newline_with_ancestors, has_nl,
    kv_delete_member, kv_member_slots, kv_move_member_same, kv_reorder_members, mutate_kv_comment,
    push_indent_trivia, resolve_child_slot, resolve_entry_by_kind, synth_tok, transfer_file_prefix,
};
use crate::model::cst::layout::{EditError as EE, EditError};
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{ChildId, CstTree, NodeId, TokenId, TriviaKind as TrK};
use crate::model::cst::trivia::{CommentPolicy, CommentStyle};
use crate::model::cst::{SyntaxKind as SK, TokenKind as TK};
use crate::model::facts::TreeFacts;
use crate::model::write::{write_f64_json_bytes, write_i64_bytes};

const BANG_STYLE: CommentStyle = CommentStyle {
    line_prefix: Some("! "),
    block_delims: None,
    block_forbidden: None,
    pad_block_spaces: false,
};

fn ensure_node_nl_prop(ed: &mut BatchEditor<'_>, node: NodeId, nl: &[u8]) -> Result<(), EE> {
    let Some((o, lt)) = ed.tree().last_token_with_owner(node) else {
        return Ok(());
    };
    if has_nl(ed.tree().trailing_trivia(lt)) {
        return Ok(());
    }
    let raw = ed.tree().token_bytes(lt);
    if raw.iter().rev().take_while(|&&b| b == b'\\').count() % 2 == 1 {
        let trimmed = raw[..raw.len() - 1].to_vec();
        ed.replace_token_bytes_in(o, lt, trimmed);
    } else if raw.is_empty()
        && ed.tree().trailing_trivia(lt).is_empty()
        && ed.tree().kind_of(node) == Some(SK::MEMBER)
        && member_sep_token(ed.tree(), node).is_none()
        && let Some(kt) = member_key_token(ed.tree(), node)
        && ed.tree().trailing_trivia(kt).is_empty()
    {
        let kraw = ed.tree().token_bytes(kt);
        if kraw.iter().rev().take_while(|&&b| b == b'\\').count() % 2 == 1 {
            let trimmed = kraw[..kraw.len() - 1].to_vec();
            ed.replace_token_bytes_in(node, kt, trimmed);
        }
    }
    let mut nt = ed.tree().trailing_trivia(lt).to_vec();
    nt.push(ed.nl(nl)?);
    ed.set_trail(o, lt, nt);
    Ok(())
}

fn detect_sep_style(tree: &CstTree, c: NodeId) -> (Option<&'static [u8]>, Vec<u8>, Vec<u8>) {
    for &ch in tree.children_of(c) {
        if let Some(mn) = ch
            .as_node()
            .filter(|&n| tree.kind_of(n) == Some(SK::MEMBER))
            && let Some(kt) = member_key_token(tree, mn)
        {
            let pre = collect_hws_bytes(tree, kt);
            if let Some(st) = member_sep_token(tree, mn) {
                return (
                    Some(if tree.token_bytes(st) == b":" {
                        b":"
                    } else {
                        b"="
                    }),
                    pre,
                    collect_hws_bytes(tree, st),
                );
            }
            if !pre.is_empty() {
                return (None, pre, Vec::new());
            }
        }
    }
    (Some(b"="), Vec::new(), Vec::new())
}

fn format_prop_value(value: &ValueSpec) -> Result<Vec<u8>, EE> {
    let mut out = Vec::new();
    match value {
        ValueSpec::Null => {}
        ValueSpec::Bool(b) => out.extend_from_slice(if *b { b"true" } else { b"false" }),
        ValueSpec::Int(v) => write_i64_bytes(*v, &mut out),
        ValueSpec::Float(f) if f.is_finite() => write_f64_json_bytes(*f, &mut out),
        ValueSpec::String(s) => escape_prop_bytes(s, false, false, &mut out),
        ValueSpec::Raw(raw) => {
            if raw.ends_with(['\r', '\n'])
                || raw.bytes().rev().take_while(|&c| c == b'\\').count() % 2 == 1
            {
                return Err(EE::SyntaxError);
            }
            let mut probe = String::from("k=");
            probe.push_str(raw);
            probe.push_str("\nz=1\n");
            let tree = super::parse_properties_cst(SourceBuf::from_utf8(probe.into_bytes())?)?;
            let root = root_value_node(&tree).ok_or(EE::SyntaxError)?;
            let eof_ok = tree
                .last_child_token(tree.root())
                .is_some_and(|e| tree.leading_trivia(e).is_empty());
            let mn = (tree.children_of(root).len() == 2 && eof_ok)
                .then(|| tree.child_node(root, 0))
                .flatten()
                .ok_or(EE::SyntaxError)?;
            let sep_ok =
                member_sep_token(&tree, mn).is_some_and(|st| tree.trailing_trivia(st).is_empty());
            let vt = tree
                .first_token(member_val_node(&tree, mn).ok_or(EE::SyntaxError)?)
                .ok_or(EE::SyntaxError)?;
            let (tok, tr) = (
                tree.token(vt).ok_or(EE::SyntaxError)?,
                tree.trailing_trivia(vt),
            );
            if !sep_ok
                || tok.span.offset() != 2
                || tok.span.len() as usize != raw.len()
                || tr.len() != 1
                || tr[0].kind() != TrK::Newline
            {
                return Err(EE::SyntaxError);
            }
            out.extend_from_slice(raw.as_bytes());
        }
        _ => return Err(EE::UnspellableValue),
    }
    Ok(out)
}

fn mutate_comment(
    tree: &mut CstTree,
    target: ChildId,
    sel: FactSelector,
    body: Option<&str>,
) -> Result<(), EE> {
    let style = (0..tree.tokens().len())
        .find_map(|i| {
            tree.leading_trivia(TokenId(i as u32))
                .iter()
                .find(|p| p.kind().is_comment())
                .map(|&p| {
                    if tree.trivia_bytes(p).starts_with(b"!") {
                        BANG_STYLE
                    } else {
                        CommentStyle::HASH_LINE
                    }
                })
        })
        .unwrap_or(CommentStyle::HASH_LINE);
    let nid = target.as_node().ok_or(EE::InvalidTarget)?;
    let entry = if tree.kind_of(nid) == Some(SK::SCALAR) {
        tree.parent_of(nid)
    } else {
        nid
    };
    let last_m = root_value_node(tree)
        .and_then(|r| tree.children_of(r).iter().rev().find_map(|c| c.as_node()));
    mutate_kv_comment(tree, entry, sel, body, style, None, |ed, nl, _| {
        if let Some(m) = last_m {
            ensure_node_nl_prop(ed, m, nl)?;
        }
        Ok(())
    })
}

impl_kv_cst_adapter!(PropertiesCstAdapter);

macro_rules! drv { ($($i:item)*) => { $($i)* }; }
impl CstEditDriver for PropertiesCstAdapter {
    drv! {
        fn parse(&self, src: SourceBuf) -> Result<CstTree, EE> { super::parse_properties_cst_with_options(src, self.options()) }
        fn validate_bytes(&self, bytes: &[u8]) -> Result<(), EE> { super::validate_with_options(bytes, self.options()) }
        fn project_tape<'t>(&self, tree: &'t CstTree) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EE> { super::project_properties_tape_with_options(tree, self.options()) }
        fn root_value_node(&self, tree: &CstTree) -> Option<NodeId> { root_value_node(tree) }
        fn delete(&self, tree: &mut CstTree, target: ChildId, policy: CommentPolicy) -> Result<DeleteOutcome, EE> { kv_delete_member(tree, target, policy) }
        fn reorder(&self, tree: &mut CstTree, container: ChildId, new_order: &[usize]) -> Result<(), EE> { kv_reorder_members(tree, container, new_order, ensure_node_nl_prop) }
        fn move_node(&self, tree: &mut CstTree, src: ChildId, dst: ChildId, pos: Position, policy: CommentPolicy) -> Result<DeleteOutcome, EE> { kv_move_member_same(tree, src, dst, pos, policy, ensure_node_nl_prop) }
        fn delete_fact(&self, tree: &mut CstTree, target: ChildId, selector: FactSelector) -> Result<(), EE> { mutate_comment(tree, target, selector, None) }
        fn set_fact(&self, tree: &mut CstTree, target: ChildId, fact: FactEdit) -> Result<(), EE> { let (sel, text) = match &fact { FactEdit::HeadComment(s) => (FactSelector::HeadComment, s.as_str()), FactEdit::FooterComment(s) => (FactSelector::FooterComment, s.as_str()), _ => return Err(EE::UnspellableValue) }; mutate_comment(tree, target, sel, Some(text)) }
        fn rename(&self, tree: &mut CstTree, target: ChildId, new_key: &str) -> Result<(), EE> { if new_key.is_empty() { return Err(EE::BadName); } let (_, _, mn) = resolve_entry_by_kind(tree, target, |k| k == SK::MEMBER, |k| k == SK::SCALAR)?; let kt = member_key_token(tree, mn).ok_or(EE::InvalidTarget)?; let mut ek = Vec::new(); escape_prop_bytes(new_key, true, false, &mut ek); BatchEditor::run(tree, |ed| { ed.replace_token_bytes_in(mn, kt, ek); Ok(()) }) }
        fn resolve_step(&self, tree: &mut CstTree, cur: NodeId, step: EditStep<'_>) -> Result<NodeId, EE> { let (Some(SK::OBJECT), EditStep::Key(k)) = (tree.kind_of(cur), step) else { return Err(EE::NotFound); }; let kb = k.as_bytes(); tree.children_of(cur).iter().find_map(|c| { let mn = c.as_node().filter(|&n| tree.kind_of(n) == Some(SK::MEMBER))?; let kt = member_key_token(tree, mn)?; decode_properties_text(tree.token_bytes(kt)).is_ok_and(|dk| dk.as_ref() == kb).then(|| member_val_node(tree, mn)).flatten() }).ok_or(EE::NotFound) }
        fn set(&self, tree: &mut CstTree, target: ChildId, value: ValueSpec) -> Result<(), EE> { let nid = target.as_node().ok_or(EE::InvalidTarget)?; let vn = match tree.kind_of(nid) { Some(SK::SCALAR) => nid, Some(SK::MEMBER) => member_val_node(tree, nid).ok_or(EE::InvalidTarget)?, _ => return Err(EE::InvalidTarget) }; let (vt, mut nb) = (tree.first_token(vn).ok_or(EE::InvalidTarget)?, format_prop_value(&value)?); let (lead, trail, mn) = (tree.leading_trivia(vt).to_vec(), tree.trailing_trivia(vt).to_vec(), tree.parent_of(vn)); let no_sep = member_sep_token(tree, mn).is_none(); let need_sep = !nb.is_empty() && no_sep && member_key_token(tree, mn).is_some_and(|kt| tree.trailing_trivia(kt).is_empty()); if no_sep && !need_sep && matches!(nb.first(), Some(b'=' | b':')) { nb.insert(0, b'\\'); } BatchEditor::run(tree, |ed| { if need_sep { let eq = synth_tok(ed, TK::PUNCT, 0, b"=", &[], &[])?; ed.insert_child(mn, 1, eq); } let nt = synth_tok(ed, TK::SCALAR, 0, &nb, &lead, &trail)?; ed.replace_subtree(vn, 0, nt); Ok(()) }) }
        fn insert(&self, tree: &mut CstTree, container: ChildId, pos: Position, spec: InsertSpec) -> Result<NodeId, EE> { let (c, InsertSpec::Member { key, value }) = (container.as_node().ok_or(EE::InvalidTarget)?, spec) else { return Err(EE::InvalidTarget); }; if tree.kind_of(c) != Some(SK::OBJECT) { return Err(EE::InvalidTarget); } else if key.is_empty() { return Err(EE::BadName); } let (slots, end) = (kv_member_slots(tree, c), tree.children_of(c).len()); let (slot, nl, (sep_opt, pre, post), mut vb, old_pfx) = (resolve_child_slot(tree, c, &slots, slots.first().copied().unwrap_or(end), end, pos)?, detect_newline_with_ancestors(tree, c), detect_sep_style(tree, c), format_prop_value(&value)?, capture_file_prefix(tree, false)); if sep_opt.is_none() && matches!(vb.first(), Some(b'=' | b':')) { vb.insert(0, b'\\'); } let mut ek = Vec::new(); escape_prop_bytes(&key, true, false, &mut ek); let mn = BatchEditor::run(tree, |ed| { if let Some(prev) = ed.tree().children_of(c)[..slot].iter().rev().find_map(|x| x.as_node()) { ensure_node_nl_prop(ed, prev, nl)?; } let mut k_tr = Vec::new(); push_indent_trivia(ed, &pre, &mut k_tr)?; let (kt, nl_tp) = (synth_tok(ed, TK::SCALAR, 0, &ek, &[], &k_tr)?, ed.nl(nl)?); let vt = synth_tok(ed, TK::SCALAR, 0, &vb, &[], &[nl_tp])?; let vn = ChildId::node(ed.alloc_synth_node(SK::SCALAR, 0, 0, &[vt])?)?; let kids = if let Some(sep) = sep_opt { let mut s_tr = Vec::new(); push_indent_trivia(ed, &post, &mut s_tr)?; vec![kt, synth_tok(ed, TK::PUNCT, 0, sep, &[], &s_tr)?, vn] } else { vec![kt, vn] }; let mn = ed.alloc_synth_node(SK::MEMBER, 0, 0, &kids)?; ed.insert_child(c, slot, ChildId::node(mn)?); Ok(mn) })?; transfer_file_prefix(tree, old_pfx, false, nl)?; Ok(mn) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn move_node_strips_eof_bs_adds_nl_and_preserves_bom() {
        let props = PropertiesCstAdapter::default();
        let mut t = props
            .parse(SourceBuf::from_utf8("\u{FEFF}a=1\nb=foo\\".as_bytes().to_vec()).unwrap())
            .unwrap();
        let (r, b) = (
            root_value_node(&t).unwrap(),
            props.resolve_path(&mut t, &[EditStep::Key("b")]).unwrap(),
        );
        CstEditDriver::move_node(
            &props,
            &mut t,
            ChildId::node(b).unwrap(),
            ChildId::node(r).unwrap(),
            Position::First,
            CommentPolicy::DeleteAttached,
        )
        .unwrap();
        assert_eq!(t.render(), "\u{FEFF}b=foo\na=1\n".as_bytes());
    }
}
