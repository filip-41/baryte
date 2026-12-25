//! Java `.properties` [`CstEditDriver`] and public byte-preserving CST edit operations.

#![forbid(unsafe_code)]

use alloc::{borrow::Cow, string::String, vec, vec::Vec};

use super::parse::{decode_properties_text, member_key_token, member_sep_token, member_val_node};
use super::write::escape_prop_bytes;
use super::{PropertiesCstAdapter, root_value_node};
use crate::model::TreeTape;
use crate::model::cst::driver::{
    CstEditDriver, DeleteOutcome, EditStep, FactEdit, FactSelector, InsertSpec, Position, ValueSpec,
};
use crate::model::cst::editor::{BatchEditor, TapeProvenance};
use crate::model::cst::helpers::{
    apply_hoisted_comment, compute_hoisted_comment, push_indent_trivia, splice_reordered_slots,
    validate_permutation,
};
use crate::model::cst::layout::EditError as EE;
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{ChildId, CstTree, NodeId, TokenId, TriviaKind as TrK};
use crate::model::cst::trivia::{
    CommentEditor, CommentPolicy, CommentStyle, classify_item_leading, detect_newline_style_opt,
};
use crate::model::cst::{SyntaxKind as SK, TokenKind as TK};
use crate::model::facts::TreeFacts;
use crate::model::write::{write_f64_json_bytes, write_i64_bytes};

const BANG_STYLE: CommentStyle = CommentStyle {
    line_prefix: Some("! "),
    block_delims: None,
    block_forbidden: None,
    pad_block_spaces: false,
};

macro_rules! prop_helpers {
    ($(fn $name:ident($($a:ident : $t:ty),*) -> $r:ty = $b:expr;)*) => {$( fn $name($($a: $t),*) -> $r { $b } )*};
}
prop_helpers!(
    fn tok(ed: &mut BatchEditor<'_>, k: TK, fl: u8, b: &[u8], l: &[crate::model::cst::tree::TriviaPiece], r: &[crate::model::cst::tree::TriviaPiece]) -> Result<ChildId, EE> = Ok(ChildId::token(ed.alloc_synth_token(k, fl, b, l, r)?)?);
    fn detect_nl(tree: &CstTree, cur: NodeId) -> &'static [u8] = core::iter::successors(Some(cur), |&n| Some(tree.parent_of(n)).filter(|p| !p.is_none())).find_map(|n| detect_newline_style_opt(tree, n)).unwrap_or(b"\n");
    fn detect_comment_style(tree: &CstTree) -> CommentStyle = (0..tree.tokens().len()).find_map(|i| tree.leading_trivia(TokenId(i as u32)).iter().find(|p| p.kind().is_comment()).map(|&p| if tree.trivia_bytes(p).starts_with(b"!") { BANG_STYLE } else { CommentStyle::HASH_LINE })).unwrap_or(CommentStyle::HASH_LINE);
    fn member_slots(tree: &CstTree, c: NodeId) -> Vec<usize> = tree.children_of(c).iter().enumerate().filter_map(|(i, ch)| (tree.kind_of(ch.as_node()?) == Some(SK::MEMBER)).then_some(i)).collect();
    fn resolve_entry(tree: &CstTree, target: ChildId) -> Result<(NodeId, usize, NodeId), EE> = { let mut cur = target.as_node().ok_or(EE::InvalidTarget)?; cur = if tree.kind_of(cur) == Some(SK::SCALAR) { tree.parent_of(cur) } else { cur }; if tree.kind_of(cur) != Some(SK::MEMBER) { return Err(EE::InvalidTarget); } let p = tree.parent_of(cur); let s = tree.children_of(p).iter().position(|&c| c.as_node() == Some(cur)).ok_or(EE::InvalidTarget)?; Ok((p, s, cur)) };
    fn resolve_slot(tree: &CstTree, c: NodeId, pos: Position) -> Result<usize, EE> = { let (slots, end) = (member_slots(tree, c), tree.children_of(c).len()); match pos { Position::First => Ok(slots.first().copied().unwrap_or(end)), Position::Last => Ok(end), Position::At(i) if i < slots.len() => Ok(slots[i]), Position::At(i) if i == slots.len() => Ok(end), Position::At(_) => Err(EE::NotFound), Position::Before(a) | Position::After(a) => { let mut cur = a.as_node().ok_or(EE::InvalidTarget)?; while !cur.is_none() && tree.parent_of(cur) != c { cur = tree.parent_of(cur); } let s = tree.children_of(c).iter().position(|&ch| ch.as_node() == Some(cur)).ok_or(EE::NotFound)?; Ok(s + usize::from(matches!(pos, Position::After(_)))) } } };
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
    let Some((o, lt)) = ed.tree().last_token_with_owner(node) else {
        return Ok(());
    };
    if ed
        .tree()
        .trailing_trivia(lt)
        .iter()
        .any(|p| p.kind() == TrK::Newline)
    {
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

fn ensure_nonfinal_nls(ed: &mut BatchEditor<'_>, nodes: &[NodeId], nl: &[u8]) -> Result<(), EE> {
    for &n in &nodes[..nodes.len().saturating_sub(1)] {
        ensure_node_nl(ed, n, nl)?;
    }
    Ok(())
}

fn detect_sep_style(tree: &CstTree, c: NodeId) -> (Option<&'static [u8]>, Vec<u8>, Vec<u8>) {
    let hws = |tid: TokenId| -> Vec<u8> {
        tree.trailing_trivia(tid)
            .iter()
            .filter(|p| p.kind().is_horizontal_ws())
            .flat_map(|&p| tree.trivia_bytes(p))
            .copied()
            .collect()
    };
    for &ch in tree.children_of(c) {
        if let Some(mn) = ch
            .as_node()
            .filter(|&n| tree.kind_of(n) == Some(SK::MEMBER))
            && let Some(kt) = member_key_token(tree, mn)
        {
            let pre = hws(kt);
            if let Some(st) = member_sep_token(tree, mn) {
                return (
                    Some(if tree.token_bytes(st) == b":" {
                        b":"
                    } else {
                        b"="
                    }),
                    pre,
                    hws(st),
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
            let tok = tree.token(vt).ok_or(EE::SyntaxError)?;
            let tr = tree.trailing_trivia(vt);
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
    if body.is_some_and(|t| {
        t.bytes()
            .any(|b| b < 0x20 && !matches!(b, b'\t' | b'\r' | b'\n'))
    }) {
        return Err(EE::UnspellableValue);
    }
    let (style, nid) = (
        detect_comment_style(tree),
        target.as_node().ok_or(EE::InvalidTarget)?,
    );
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
                    CommentEditor::push_comment_lines(ed, style, text, &[], false, nl, &mut lead)?;
                }
                ed.set_lead(o, t, lead);
                Ok(())
            })
        }
        FactSelector::FooterComment => {
            let root = tree.root();
            let eof = tree
                .last_child_token(root)
                .filter(|&t| tree.is_tok_kind(t, TK::EOF))
                .ok_or(EE::InvalidTarget)?;
            let last_m = norm.as_ref().and_then(|_| {
                root_value_node(tree)
                    .and_then(|r| tree.children_of(r).iter().rev().find_map(|c| c.as_node()))
            });
            BatchEditor::run(tree, |ed| {
                if let Some(m) = last_m {
                    ensure_node_nl(ed, m, nl)?;
                }
                let mut lead = Vec::new();
                if let Some(ref text) = norm {
                    CommentEditor::push_comment_lines(ed, style, text, &[], false, nl, &mut lead)?;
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
        impl PropertiesCstAdapter { $( $(#[$m])* pub fn $name $(<$lt>)? (&$s, $($a: $t),*) -> $r { $b } )* }
    };
}
pub_adapter_ops!(
    /// Parses `src` into a lossless `.properties` [`CstTree`].
    fn parse(&self, src: SourceBuf) -> Result<CstTree, EE> = super::parse_properties_cst_with_options(src, self.options());
    /// Validates raw `.properties` bytes under this adapter's options.
    fn validate_bytes(&self, bytes: &[u8]) -> Result<(), EE> = super::validate_with_options(bytes, self.options());
    /// Projects a [`TreeTape`], optional [`TreeFacts`], and provenance map from `tree`.
    fn project_tape<'t>(&self, tree: &'t CstTree) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EE> = super::project_properties_tape_with_options(tree, self.options());
    /// Resolves a key path from the `.properties` root object.
    fn resolve_path(&self, tree: &mut CstTree, path: &[EditStep<'_>]) -> Result<NodeId, EE> = { let mut cur = root_value_node(tree).ok_or(EE::InvalidTarget)?; for &s in path { cur = CstEditDriver::resolve_step(self, tree, cur, s)?; } Ok(cur) };
    /// Replaces the value at `target` with `value`, preserving key, separator, comments, and EOL.
    fn set(&self, tree: &mut CstTree, target: ChildId, value: ValueSpec) -> Result<(), EE> = CstEditDriver::set(self, tree, target, value);
    /// Replaces the value at `target` with a validated raw `.properties` value fragment.
    fn replace_raw(&self, tree: &mut CstTree, target: ChildId, raw: &str) -> Result<(), EE> = CstEditDriver::replace_raw(self, tree, target, raw);
    /// Inserts a new property member at `pos`, inheriting separator and newline style.
    fn insert(&self, tree: &mut CstTree, container: ChildId, pos: Position, spec: InsertSpec) -> Result<NodeId, EE> = CstEditDriver::insert(self, tree, container, pos, spec);
    /// Deletes a property member at `target`, applying `policy` to leading comments.
    fn delete(&self, tree: &mut CstTree, target: ChildId, policy: CommentPolicy) -> Result<(), EE> = CstEditDriver::delete(self, tree, target, policy).map(|_| ());
    /// Renames a property key at `target`.
    fn rename(&self, tree: &mut CstTree, target: ChildId, new_key: &str) -> Result<(), EE> = CstEditDriver::rename(self, tree, target, new_key);
    /// Reorders property members according to `new_order`.
    fn reorder(&self, tree: &mut CstTree, container: ChildId, new_order: &[usize]) -> Result<(), EE> = CstEditDriver::reorder(self, tree, container, new_order);
    /// Sets a head or footer comment fact on `target`.
    fn set_fact(&self, tree: &mut CstTree, target: ChildId, fact: FactEdit) -> Result<(), EE> = CstEditDriver::set_fact(self, tree, target, fact);
    /// Removes a comment fact from `target`.
    fn delete_fact(&self, tree: &mut CstTree, target: ChildId, selector: FactSelector) -> Result<(), EE> = CstEditDriver::delete_fact(self, tree, target, selector);
);

macro_rules! drv_fns {
    ($(fn $name:ident $(<$lt:lifetime>)? (&$s:ident $(, $a:ident : $t:ty)*) -> $r:ty = $b:expr;)*) => {$(
        fn $name $(<$lt>)? (&$s $(, $a: $t)*) -> $r { $b }
    )*};
}

impl CstEditDriver for PropertiesCstAdapter {
    drv_fns!(
        fn parse(&self, src: SourceBuf) -> Result<CstTree, EE> = super::parse_properties_cst_with_options(src, self.options());
        fn validate_bytes(&self, bytes: &[u8]) -> Result<(), EE> = super::validate_with_options(bytes, self.options());
        fn project_tape<'t>(&self, tree: &'t CstTree) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EE> = super::project_properties_tape_with_options(tree, self.options());
        fn root_value_node(&self, tree: &CstTree) -> Option<NodeId> = root_value_node(tree);
        fn replace_raw(&self, tree: &mut CstTree, target: ChildId, raw: &str) -> Result<(), EE> = self.set(tree, target, ValueSpec::Raw(raw.into()));
        fn delete_fact(&self, tree: &mut CstTree, target: ChildId, selector: FactSelector) -> Result<(), EE> = mutate_comment(tree, target, selector, None);
        fn flow_to_block(&self, _t: &mut CstTree, _n: ChildId, _i: usize, _tab: bool) -> Result<(), EE> = Ok(());
        fn block_to_flow(&self, _t: &mut CstTree, _n: ChildId) -> Result<(), EE> = Err(EE::LayoutConflict);
        fn reflow_root(&self, _t: &mut CstTree, _i: usize, _tab: bool) -> Result<(), EE> = Ok(());
        fn set_fact(&self, tree: &mut CstTree, target: ChildId, fact: FactEdit) -> Result<(), EE> = { let (sel, text) = match &fact { FactEdit::HeadComment(s) => (FactSelector::HeadComment, s.as_str()), FactEdit::FooterComment(s) => (FactSelector::FooterComment, s.as_str()), _ => return Err(EE::UnspellableValue) }; mutate_comment(tree, target, sel, Some(text)) };
        fn delete(&self, tree: &mut CstTree, target: ChildId, policy: CommentPolicy) -> Result<DeleteOutcome, EE> = { let (parent, slot, entry) = resolve_entry(tree, target)?; let (deleted_first_token, hoisted, old_pfx) = (tree.first_token(entry), compute_hoisted_comment(tree, parent, slot, entry, policy), capture_file_prefix(tree)); BatchEditor::run(tree, |ed| { apply_hoisted_comment(ed, hoisted.as_ref()); ed.remove_child(parent, slot); Ok(()) })?; transfer_file_prefix(tree, old_pfx)?; Ok(DeleteOutcome { deleted_first_token, hoisted }) };
        fn rename(&self, tree: &mut CstTree, target: ChildId, new_key: &str) -> Result<(), EE> = { if new_key.is_empty() { return Err(EE::BadName); } let (_, _, mn) = resolve_entry(tree, target)?; let kt = member_key_token(tree, mn).ok_or(EE::InvalidTarget)?; let mut ek = Vec::new(); escape_prop_bytes(new_key, true, false, &mut ek); BatchEditor::run(tree, |ed| { ed.replace_token_bytes_in(mn, kt, ek); Ok(()) }) };
        fn reorder(&self, tree: &mut CstTree, container: ChildId, new_order: &[usize]) -> Result<(), EE> = { let c = container.as_node().ok_or(EE::InvalidTarget)?; let slots = member_slots(tree, c); validate_permutation(slots.len(), new_order)?; let reord: Vec<NodeId> = new_order.iter().map(|&i| tree.child_node(c, slots[i]).ok_or(EE::InvalidTarget)).collect::<Result<_, _>>()?; let (nl, old_pfx) = (detect_nl(tree, c), capture_file_prefix(tree)); BatchEditor::run(tree, |ed| { ensure_nonfinal_nls(ed, &reord, nl)?; splice_reordered_slots(ed, c, &slots, &reord) })?; transfer_file_prefix(tree, old_pfx) };
        fn move_node(&self, tree: &mut CstTree, src: ChildId, dst: ChildId, pos: Position, policy: CommentPolicy) -> Result<DeleteOutcome, EE> = { let ((sp, sslot, entry), dn) = (resolve_entry(tree, src)?, dst.as_node().ok_or(EE::InvalidTarget)?); if sp != dn { return Err(EE::InvalidTarget); } let (dslot, deleted_first_token, hoisted, nl, old_pfx) = (resolve_slot(tree, dn, pos)?, tree.first_token(entry), compute_hoisted_comment(tree, sp, sslot, entry, policy), detect_nl(tree, sp), capture_file_prefix(tree)); BatchEditor::run(tree, |ed| { apply_hoisted_comment(ed, hoisted.as_ref()); let mut kids = ed.tree().children_of(sp).to_vec(); let (len, it) = (kids.len(), kids.remove(sslot)); kids.insert(dslot - usize::from(sslot < dslot), it); let items: Vec<NodeId> = kids.iter().filter_map(|c| c.as_node().filter(|&n| ed.tree().kind_of(n) == Some(SK::MEMBER))).collect(); ensure_nonfinal_nls(ed, &items, nl)?; ed.splice_children(sp, 0..len, kids); Ok(()) })?; transfer_file_prefix(tree, old_pfx)?; Ok(DeleteOutcome { deleted_first_token, hoisted }) };
        fn resolve_step(&self, tree: &mut CstTree, cur: NodeId, step: EditStep<'_>) -> Result<NodeId, EE> = { let (Some(SK::OBJECT), EditStep::Key(k)) = (tree.kind_of(cur), step) else { return Err(EE::NotFound); }; let kb = k.as_bytes(); tree.children_of(cur).iter().find_map(|c| { let mn = c.as_node().filter(|&n| tree.kind_of(n) == Some(SK::MEMBER))?; let kt = member_key_token(tree, mn)?; decode_properties_text(tree.token_bytes(kt)).is_ok_and(|dk| dk.as_ref() == kb).then(|| member_val_node(tree, mn)).flatten() }).ok_or(EE::NotFound) };
        fn set(&self, tree: &mut CstTree, target: ChildId, value: ValueSpec) -> Result<(), EE> = { let nid = target.as_node().ok_or(EE::InvalidTarget)?; let vn = match tree.kind_of(nid) { Some(SK::SCALAR) => nid, Some(SK::MEMBER) => member_val_node(tree, nid).ok_or(EE::InvalidTarget)?, _ => return Err(EE::InvalidTarget) }; let (vt, mut nb) = (tree.first_token(vn).ok_or(EE::InvalidTarget)?, format_prop_value(&value)?); let (lead, trail, mn) = (tree.leading_trivia(vt).to_vec(), tree.trailing_trivia(vt).to_vec(), tree.parent_of(vn)); let no_sep = member_sep_token(tree, mn).is_none(); let need_sep = !nb.is_empty() && no_sep && member_key_token(tree, mn).is_some_and(|kt| tree.trailing_trivia(kt).is_empty()); if no_sep && !need_sep && matches!(nb.first(), Some(b'=' | b':')) { nb.insert(0, b'\\'); } BatchEditor::run(tree, |ed| { if need_sep { let eq = tok(ed, TK::PUNCT, 0, b"=", &[], &[])?; ed.insert_child(mn, 1, eq); } let nt = tok(ed, TK::SCALAR, 0, &nb, &lead, &trail)?; ed.replace_subtree(vn, 0, nt); Ok(()) }) };
        fn insert(&self, tree: &mut CstTree, container: ChildId, pos: Position, spec: InsertSpec) -> Result<NodeId, EE> = { let (c, InsertSpec::Member { key, value }) = (container.as_node().ok_or(EE::InvalidTarget)?, spec) else { return Err(EE::InvalidTarget); }; if tree.kind_of(c) != Some(SK::OBJECT) { return Err(EE::InvalidTarget); } else if key.is_empty() { return Err(EE::BadName); } let (slot, nl, (sep_opt, pre, post), mut vb, old_pfx) = (resolve_slot(tree, c, pos)?, detect_nl(tree, c), detect_sep_style(tree, c), format_prop_value(&value)?, capture_file_prefix(tree)); if sep_opt.is_none() && matches!(vb.first(), Some(b'=' | b':')) { vb.insert(0, b'\\'); } let mut ek = Vec::new(); escape_prop_bytes(&key, true, false, &mut ek); let mn = BatchEditor::run(tree, |ed| { if let Some(prev) = ed.tree().children_of(c)[..slot].iter().rev().find_map(|x| x.as_node()) { ensure_node_nl(ed, prev, nl)?; } let mut k_tr = Vec::new(); push_indent_trivia(ed, &pre, &mut k_tr)?; let (kt, nl_tp) = (tok(ed, TK::SCALAR, 0, &ek, &[], &k_tr)?, ed.nl(nl)?); let vt = tok(ed, TK::SCALAR, 0, &vb, &[], &[nl_tp])?; let vn = ChildId::node(ed.alloc_synth_node(SK::SCALAR, 0, 0, &[vt])?)?; let kids = if let Some(sep) = sep_opt { let mut s_tr = Vec::new(); push_indent_trivia(ed, &post, &mut s_tr)?; vec![kt, tok(ed, TK::PUNCT, 0, sep, &[], &s_tr)?, vn] } else { vec![kt, vn] }; let mn = ed.alloc_synth_node(SK::MEMBER, 0, 0, &kids)?; ed.insert_child(c, slot, ChildId::node(mn)?); Ok(mn) })?; transfer_file_prefix(tree, old_pfx)?; Ok(mn) };
    );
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
        let r = root_value_node(&t).unwrap();
        let b = props.resolve_path(&mut t, &[EditStep::Key("b")]).unwrap();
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
