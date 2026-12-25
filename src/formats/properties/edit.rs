//! Java `.properties` [`CstEditDriver`] and public byte-preserving CST edit operations.

#![forbid(unsafe_code)]

use alloc::{string::String, vec, vec::Vec};

use super::parse::{decode_properties_text, member_key_token, member_sep_token, member_val_node};
use super::write::escape_prop_bytes;
use super::{PropertiesCstAdapter, root_value_node};
use crate::model::TreeTape;
use crate::model::cst::driver::{
    CstEditDriver, DeleteOutcome, EditStep, FactEdit, FactSelector, InsertSpec, Position, ValueSpec,
};
use crate::model::cst::editor::{BatchEditor, TapeProvenance};
use crate::model::cst::helpers::{
    apply_hoisted_comment, compute_hoisted_comment, validate_permutation,
};
use crate::model::cst::layout::EditError as EE;
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{
    ChildId, CstTree, NodeId, TokenId, TriviaKind as TrK, TriviaPiece as Tp,
};
use crate::model::cst::trivia::{
    CommentEditor, CommentPolicy, CommentStyle, detect_newline_style_opt,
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

fn detect_nl(tree: &CstTree, mut cur: NodeId) -> &'static [u8] {
    while !cur.is_none() {
        if let Some(nl) = detect_newline_style_opt(tree, cur) {
            return nl;
        }
        cur = tree.parent_of(cur);
    }
    b"\n"
}

fn detect_comment_style(tree: &CstTree) -> CommentStyle {
    for i in 0..tree.tokens().len() {
        if let Some(&p) = tree
            .leading_trivia(TokenId(i as u32))
            .iter()
            .find(|p| p.kind().is_comment())
        {
            return if tree.trivia_bytes(p).starts_with(b"!") {
                BANG_STYLE
            } else {
                CommentStyle::HASH_LINE
            };
        }
    }
    CommentStyle::HASH_LINE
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
                let sep = if tree.token_bytes(st) == b":" {
                    b":".as_slice()
                } else {
                    b"=".as_slice()
                };
                return (Some(sep), pre, hws(st));
            }
            if !pre.is_empty() {
                return (None, pre, Vec::new());
            }
        }
    }
    (Some(b"="), Vec::new(), Vec::new())
}

fn push_ws(ed: &mut BatchEditor<'_>, ws: &[u8]) -> Result<Vec<Tp>, EE> {
    let (mut out, mut i) = (Vec::new(), 0);
    while i < ws.len() {
        let (s, k) = (i, if ws[i] == b'\t' { TrK::Tab } else { TrK::Space });
        while i < ws.len() && ws[i] == ws[s] {
            i += 1;
        }
        out.push(ed.make_synth_trivia(k, &ws[s..i])?);
    }
    Ok(out)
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
            let mut probe = String::from("k=");
            probe.push_str(raw);
            let _ = super::parse_properties_cst(SourceBuf::from_utf8(probe.into_bytes())?)?;
            out.extend_from_slice(raw.as_bytes());
        }
        _ => return Err(EE::UnspellableValue),
    }
    Ok(out)
}

fn member_slots(tree: &CstTree, c: NodeId) -> Vec<usize> {
    tree.children_of(c)
        .iter()
        .enumerate()
        .filter_map(|(i, ch)| (tree.kind_of(ch.as_node()?) == Some(SK::MEMBER)).then_some(i))
        .collect()
}

fn resolve_entry(tree: &CstTree, target: ChildId) -> Result<(NodeId, usize, NodeId), EE> {
    let mut cur = target.as_node().ok_or(EE::InvalidTarget)?;
    if tree.kind_of(cur) == Some(SK::SCALAR) {
        cur = tree.parent_of(cur);
    }
    if tree.kind_of(cur) != Some(SK::MEMBER) {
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
    let (slots, end) = (member_slots(tree, c), tree.children_of(c).len());
    match pos {
        Position::First => Ok(slots.first().copied().unwrap_or(end)),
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
    match sel {
        FactSelector::HeadComment => {
            let (o, t) = tree
                .first_token_with_owner(entry)
                .ok_or(EE::InvalidTarget)?;
            CommentEditor::mutate_head(tree, o, t, style, &[], nl, true, body)
        }
        FactSelector::FooterComment => {
            let eof = tree
                .last_child_token(tree.root())
                .filter(|&t| tree.is_tok_kind(t, TK::EOF))
                .ok_or(EE::InvalidTarget)?;
            CommentEditor::mutate_footer(tree, tree.root(), eof, style, true, nl, &[], &[], body)
        }
        _ => Err(EE::UnspellableValue),
    }
}

macro_rules! pub_adapter_ops {
    ($($(#[$m:meta])* fn $name:ident(&$s:ident, $($a:ident : $t:ty),*) -> $r:ty = $b:expr;)*) => {
        impl PropertiesCstAdapter { $( $(#[$m])* pub fn $name(&$s, $($a: $t),*) -> $r { $b } )* }
    };
}
pub_adapter_ops!(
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
        fn delete(&self, tree: &mut CstTree, target: ChildId, policy: CommentPolicy) -> Result<DeleteOutcome, EE> = { let (parent, slot, entry) = resolve_entry(tree, target)?; let (deleted_first_token, hoisted) = (tree.first_token(entry), compute_hoisted_comment(tree, parent, slot, entry, policy)); BatchEditor::run(tree, |ed| { apply_hoisted_comment(ed, hoisted.as_ref()); ed.remove_child(parent, slot); Ok(()) })?; Ok(DeleteOutcome { deleted_first_token, hoisted }) };
        fn rename(&self, tree: &mut CstTree, target: ChildId, new_key: &str) -> Result<(), EE> = { if new_key.is_empty() { return Err(EE::BadName); } let (_, _, mn) = resolve_entry(tree, target)?; let kt = member_key_token(tree, mn).ok_or(EE::InvalidTarget)?; let mut ek = Vec::new(); escape_prop_bytes(new_key, true, false, &mut ek); BatchEditor::run(tree, |ed| { ed.replace_token_bytes_in(mn, kt, ek); Ok(()) }) };
        fn reorder(&self, tree: &mut CstTree, container: ChildId, new_order: &[usize]) -> Result<(), EE> = { let c = container.as_node().ok_or(EE::InvalidTarget)?; let slots = member_slots(tree, c); validate_permutation(slots.len(), new_order)?; let reord: Vec<NodeId> = new_order.iter().map(|&i| tree.child_node(c, slots[i]).ok_or(EE::InvalidTarget)).collect::<Result<_, _>>()?; BatchEditor::run(tree, |ed| { let mut kids = ed.tree().children_of(c).to_vec(); let len = kids.len(); for (&s, &n) in slots.iter().zip(&reord) { kids[s] = ChildId::node(n)?; } ed.splice_children(c, 0..len, kids); Ok(()) }) };
        fn move_node(&self, tree: &mut CstTree, src: ChildId, dst: ChildId, pos: Position, policy: CommentPolicy) -> Result<DeleteOutcome, EE> = { let ((sp, sslot, entry), dn) = (resolve_entry(tree, src)?, dst.as_node().ok_or(EE::InvalidTarget)?); if sp != dn { return Err(EE::InvalidTarget); } let (dslot, deleted_first_token, hoisted) = (resolve_slot(tree, dn, pos)?, tree.first_token(entry), compute_hoisted_comment(tree, sp, sslot, entry, policy)); BatchEditor::run(tree, |ed| { apply_hoisted_comment(ed, hoisted.as_ref()); let mut kids = ed.tree().children_of(sp).to_vec(); let (len, it) = (kids.len(), kids.remove(sslot)); kids.insert(dslot - usize::from(sslot < dslot), it); ed.splice_children(sp, 0..len, kids); Ok(()) })?; Ok(DeleteOutcome { deleted_first_token, hoisted }) };
    );

    fn resolve_step(
        &self,
        tree: &mut CstTree,
        cur: NodeId,
        step: EditStep<'_>,
    ) -> Result<NodeId, EE> {
        let (Some(SK::OBJECT), EditStep::Key(k)) = (tree.kind_of(cur), step) else {
            return Err(EE::NotFound);
        };
        let kb = k.as_bytes();
        tree.children_of(cur)
            .iter()
            .find_map(|c| {
                let mn = c
                    .as_node()
                    .filter(|&n| tree.kind_of(n) == Some(SK::MEMBER))?;
                let kt = member_key_token(tree, mn)?;
                decode_properties_text(tree.token_bytes(kt))
                    .is_ok_and(|dk| dk.as_ref() == kb)
                    .then(|| member_val_node(tree, mn))
                    .flatten()
            })
            .ok_or(EE::NotFound)
    }

    fn set(&self, tree: &mut CstTree, target: ChildId, value: ValueSpec) -> Result<(), EE> {
        let nid = target.as_node().ok_or(EE::InvalidTarget)?;
        let vn = match tree.kind_of(nid) {
            Some(SK::SCALAR) => nid,
            Some(SK::MEMBER) => member_val_node(tree, nid).ok_or(EE::InvalidTarget)?,
            _ => return Err(EE::InvalidTarget),
        };
        let (vt, nb) = (
            tree.first_token(vn).ok_or(EE::InvalidTarget)?,
            format_prop_value(&value)?,
        );
        let (lead, trail, mn) = (
            tree.leading_trivia(vt).to_vec(),
            tree.trailing_trivia(vt).to_vec(),
            tree.parent_of(vn),
        );
        let need_sep = !nb.is_empty()
            && member_sep_token(tree, mn).is_none()
            && member_key_token(tree, mn).is_some_and(|kt| tree.trailing_trivia(kt).is_empty());
        BatchEditor::run(tree, |ed| {
            if need_sep {
                let eq = ed.alloc_synth_token(TK::PUNCT, 0, b"=", &[], &[])?;
                ed.insert_child(mn, 1, ChildId::token(eq)?);
            }
            let nt = ed.alloc_synth_token(TK::SCALAR, 0, &nb, &lead, &trail)?;
            ed.replace_subtree(vn, 0, ChildId::token(nt)?);
            Ok(())
        })
    }

    fn insert(
        &self,
        tree: &mut CstTree,
        container: ChildId,
        pos: Position,
        spec: InsertSpec,
    ) -> Result<NodeId, EE> {
        let (c, InsertSpec::Member { key, value }) =
            (container.as_node().ok_or(EE::InvalidTarget)?, spec)
        else {
            return Err(EE::InvalidTarget);
        };
        if tree.kind_of(c) != Some(SK::OBJECT) {
            return Err(EE::InvalidTarget);
        }
        if key.is_empty() {
            return Err(EE::BadName);
        }
        let (slot, nl, (sep_opt, pre, post), vb) = (
            resolve_slot(tree, c, pos)?,
            detect_nl(tree, c),
            detect_sep_style(tree, c),
            format_prop_value(&value)?,
        );
        let mut ek = Vec::new();
        escape_prop_bytes(&key, true, false, &mut ek);
        BatchEditor::run(tree, |ed| {
            if let Some(prev) = ed.tree().children_of(c)[..slot]
                .iter()
                .rev()
                .find_map(|x| x.as_node())
                && let Some((o, lt)) = ed.tree().last_token_with_owner(prev)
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
            let k_tr = push_ws(ed, &pre)?;
            let kt = ed.alloc_synth_token(TK::SCALAR, 0, &ek, &[], &k_tr)?;
            let nl_tp = ed.nl(nl)?;
            let vt = ed.alloc_synth_token(TK::SCALAR, 0, &vb, &[], &[nl_tp])?;
            let vn = ed.alloc_synth_node(SK::SCALAR, 0, 0, &[ChildId::token(vt)?])?;
            let kids = if let Some(sep) = sep_opt {
                let s_tr = push_ws(ed, &post)?;
                let st = ed.alloc_synth_token(TK::PUNCT, 0, sep, &[], &s_tr)?;
                vec![ChildId::token(kt)?, ChildId::token(st)?, ChildId::node(vn)?]
            } else {
                vec![ChildId::token(kt)?, ChildId::node(vn)?]
            };
            let mn = ed.alloc_synth_node(SK::MEMBER, 0, 0, &kids)?;
            ed.insert_child(c, slot, ChildId::node(mn)?);
            Ok(mn)
        })
    }
}
