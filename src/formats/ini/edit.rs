//! INI [`CstEditDriver`] and public byte-preserving CST edit operations.

#![forbid(unsafe_code)]

use alloc::{vec, vec::Vec};

use super::parse::{member_key_token, member_sep_token, member_val_node, section_name_token};
use super::write::{fmt_ini_f64_body, fmt_ini_str_body, is_valid_ini_name};
use super::{IniCstAdapter, root_value_node};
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
    ChildId, CstTree, NodeId, TokenId, TriviaKind as TrK, TriviaPiece as Tp, token_flags as TF,
};
use crate::model::cst::trivia::{
    CommentEditor, CommentPolicy, CommentStyle, detect_newline_style_opt,
};
use crate::model::cst::{SyntaxKind as SK, TokenKind as TK};
use crate::model::facts::{FactStyle, TreeFacts};
use crate::model::write::write_i64_bytes;

const SEMI_STYLE: CommentStyle = CommentStyle {
    line_prefix: Some("; "),
    block_delims: None,
    block_forbidden: None,
    pad_block_spaces: false,
};

struct SepStyle {
    sep: &'static [u8],
    pre: Vec<u8>,
    post: Vec<u8>,
    nl: &'static [u8],
}

fn detect_nl(tree: &CstTree, cur: NodeId) -> &'static [u8] {
    core::iter::successors(Some(cur), |&n| {
        Some(tree.parent_of(n)).filter(|p| !p.is_none())
    })
    .find_map(|n| detect_newline_style_opt(tree, n))
    .unwrap_or(b"\n")
}

fn detect_style(tree: &CstTree, c: NodeId) -> SepStyle {
    let hws = |tid: TokenId| -> Vec<u8> {
        tree.trailing_trivia(tid)
            .iter()
            .filter(|p| p.kind().is_horizontal_ws())
            .flat_map(|&p| tree.trivia_bytes(p))
            .copied()
            .collect()
    };
    let scan = |nid: NodeId| {
        tree.children_of(nid).iter().find_map(|ch| {
            let mn = ch
                .as_node()
                .filter(|&n| tree.kind_of(n) == Some(SK::MEMBER))?;
            let (kt, st) = (member_key_token(tree, mn)?, member_sep_token(tree, mn)?);
            Some((
                if tree.token_bytes(st) == b":" {
                    b":".as_slice()
                } else {
                    b"=".as_slice()
                },
                hws(kt),
                hws(st),
            ))
        })
    };
    let (sep, pre, post) = scan(c)
        .or_else(|| root_value_node(tree).and_then(scan))
        .unwrap_or((b"=", b" ".to_vec(), b" ".to_vec()));
    SepStyle {
        sep,
        pre,
        post,
        nl: detect_nl(tree, c),
    }
}

fn format_ini_scalar(value: &ValueSpec, old_flags: u8) -> Result<(TK, u8, Vec<u8>), EE> {
    let mut b = Vec::new();
    match value {
        ValueSpec::Bool(v) => Ok((
            TK::BOOL,
            0,
            if *v { &b"true"[..] } else { &b"false"[..] }.to_vec(),
        )),
        ValueSpec::Int(v) => {
            write_i64_bytes(*v, &mut b);
            Ok((TK::NUMBER, 0, b))
        }
        ValueSpec::Float(f) => Ok((
            TK::NUMBER,
            0,
            fmt_ini_f64_body(*f).ok_or(EE::UnspellableValue)?,
        )),
        ValueSpec::String(s) => {
            let st = if (old_flags & TF::SINGLE_QUOTED) != 0 {
                Some(FactStyle::Single)
            } else if (old_flags & TF::DOUBLE_QUOTED) != 0 {
                Some(FactStyle::Double)
            } else {
                None
            };
            let (fl, out) = fmt_ini_str_body(s, st, false);
            Ok((if fl != 0 { TK::STRING } else { TK::SCALAR }, fl, out))
        }
        ValueSpec::Raw(raw) => {
            b.extend_from_slice(b"k = ");
            b.extend_from_slice(raw.as_bytes());
            let tree = super::parse_ini_cst(SourceBuf::from_utf8(b)?)?;
            let mn = tree
                .child_node(root_value_node(&tree).ok_or(EE::SyntaxError)?, 0)
                .ok_or(EE::SyntaxError)?;
            let vt = tree
                .first_token(member_val_node(&tree, mn).ok_or(EE::SyntaxError)?)
                .ok_or(EE::SyntaxError)?;
            let tok = tree.token(vt).ok_or(EE::SyntaxError)?;
            Ok((tok.token_kind(), tok.flags, tree.token_bytes(vt).to_vec()))
        }
        _ => Err(EE::UnspellableValue),
    }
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

fn ensure_prev_nl(ed: &mut BatchEditor<'_>, c: NodeId, slot: usize, nl: &[u8]) -> Result<(), EE> {
    if let Some(pn) = ed.tree().children_of(c)[..slot]
        .iter()
        .rev()
        .find_map(|x| x.as_node())
        && let Some((o, lt)) = ed.tree().last_token_with_owner(pn)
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

fn build_member(
    ed: &mut BatchEditor<'_>,
    key: &str,
    val: &ValueSpec,
    st: &SepStyle,
) -> Result<NodeId, EE> {
    if !is_valid_ini_name(key, false) {
        return Err(EE::BadName);
    }
    let (vk, vf, vb) = format_ini_scalar(val, 0)?;
    let (k_tr, s_tr) = (
        push_ws(ed, &st.pre)?,
        if vb.is_empty() {
            Vec::new()
        } else {
            push_ws(ed, &st.post)?
        },
    );
    let kt = ed.alloc_synth_token(TK::SCALAR, 0, key.as_bytes(), &[], &k_tr)?;
    let sep = ed.alloc_synth_token(TK::PUNCT, 0, st.sep, &[], &s_tr)?;
    let nl = ed.nl(st.nl)?;
    let vt = ed.alloc_synth_token(vk, vf, &vb, &[], &[nl])?;
    let vn = ed.alloc_synth_node(SK::SCALAR, 0, 0, &[ChildId::token(vt)?])?;
    Ok(ed.alloc_synth_node(
        SK::MEMBER,
        0,
        0,
        &[
            ChildId::token(kt)?,
            ChildId::token(sep)?,
            ChildId::node(vn)?,
        ],
    )?)
}

fn resolve_slot(tree: &CstTree, c: NodeId, pos: Position) -> Result<usize, EE> {
    let slots = item_slots(tree, c);
    let end = tree.children_of(c).len();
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

fn item_slots(tree: &CstTree, c: NodeId) -> Vec<usize> {
    tree.children_of(c)
        .iter()
        .enumerate()
        .filter_map(|(i, ch)| {
            matches!(tree.kind_of(ch.as_node()?), Some(SK::MEMBER | SK::MAPPING)).then_some(i)
        })
        .collect()
}

fn resolve_entry(tree: &CstTree, target: ChildId) -> Result<(NodeId, usize, NodeId), EE> {
    let mut cur = target.as_node().ok_or(EE::InvalidTarget)?;
    if tree.kind_of(cur) == Some(SK::SCALAR) {
        cur = tree.parent_of(cur);
    }
    if !matches!(tree.kind_of(cur), Some(SK::MEMBER | SK::MAPPING)) {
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
    let style = (0..tree.tokens().len())
        .find_map(|i| {
            let t = TokenId(i as u32);
            tree.leading_trivia(t)
                .iter()
                .chain(tree.trailing_trivia(t))
                .find(|p| p.kind().is_comment())
                .map(|&p| {
                    if tree.trivia_bytes(p).starts_with(b"#") {
                        CommentStyle::HASH_LINE
                    } else {
                        SEMI_STYLE
                    }
                })
        })
        .unwrap_or(SEMI_STYLE);
    let nid = target.as_node().ok_or(EE::InvalidTarget)?;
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
        FactSelector::InlineComment => {
            let (o, t) = if tree.kind_of(entry) == Some(SK::MAPPING) {
                (
                    entry,
                    tree.children_of(entry)
                        .get(2)
                        .and_then(|c| c.as_token())
                        .ok_or(EE::InvalidTarget)?,
                )
            } else {
                tree.last_token_with_owner(entry).ok_or(EE::InvalidTarget)?
            };
            CommentEditor::mutate_inline(tree, o, t, style, body)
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
    ($($(#[$m:meta])* fn $name:ident $(<$lt:lifetime>)? (&$s:ident, $($a:ident : $t:ty),*) -> $r:ty = $b:expr;)*) => {
        impl IniCstAdapter { $( $(#[$m])* pub fn $name $(<$lt>)? (&$s, $($a: $t),*) -> $r { $b } )* }
    };
}
pub_adapter_ops!(
    /// Parses `src` into a lossless INI [`CstTree`].
    fn parse(&self, src: SourceBuf) -> Result<CstTree, EE> = super::parse_ini_cst_with_options(src, self.options());
    /// Validates raw INI bytes under this adapter's options.
    fn validate_bytes(&self, bytes: &[u8]) -> Result<(), EE> = super::validate_with_options(bytes, self.options());
    /// Projects a [`TreeTape`], optional [`TreeFacts`], and provenance map from `tree`.
    fn project_tape<'t>(&self, tree: &'t CstTree) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EE> = super::project_ini_tape_with_options(tree, self.options());
    /// Resolves a multi-step key path from the INI root object.
    fn resolve_path(&self, tree: &mut CstTree, path: &[EditStep<'_>]) -> Result<NodeId, EE> = { let mut cur = root_value_node(tree).ok_or(EE::InvalidTarget)?; for &s in path { cur = CstEditDriver::resolve_step(self, tree, cur, s)?; } Ok(cur) };
    /// Replaces the value at `target` with `value`, preserving key, delimiter, comments, and EOL.
    fn set(&self, tree: &mut CstTree, target: ChildId, value: ValueSpec) -> Result<(), EE> = CstEditDriver::set(self, tree, target, value);
    /// Replaces the value at `target` with a validated raw INI syntax fragment.
    fn replace_raw(&self, tree: &mut CstTree, target: ChildId, raw: &str) -> Result<(), EE> = CstEditDriver::replace_raw(self, tree, target, raw);
    /// Inserts a global key, section key, or new section into `container` at `pos`.
    fn insert(&self, tree: &mut CstTree, container: ChildId, pos: Position, spec: InsertSpec) -> Result<NodeId, EE> = CstEditDriver::insert(self, tree, container, pos, spec);
    /// Deletes a key or section at `target`, applying `policy` to leading comments.
    fn delete(&self, tree: &mut CstTree, target: ChildId, policy: CommentPolicy) -> Result<(), EE> = CstEditDriver::delete(self, tree, target, policy).map(|_| ());
    /// Renames a key or section header at `target`.
    fn rename(&self, tree: &mut CstTree, target: ChildId, new_key: &str) -> Result<(), EE> = CstEditDriver::rename(self, tree, target, new_key);
    /// Reorders direct members of a section or root object according to `new_order`.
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

impl CstEditDriver for IniCstAdapter {
    drv_fns!(
        fn parse(&self, src: SourceBuf) -> Result<CstTree, EE> = super::parse_ini_cst_with_options(src, self.options());
        fn validate_bytes(&self, bytes: &[u8]) -> Result<(), EE> = super::validate_with_options(bytes, self.options());
        fn project_tape<'t>(&self, tree: &'t CstTree) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EE> = super::project_ini_tape_with_options(tree, self.options());
        fn root_value_node(&self, tree: &CstTree) -> Option<NodeId> = root_value_node(tree);
        fn replace_raw(&self, tree: &mut CstTree, target: ChildId, raw: &str) -> Result<(), EE> = self.set(tree, target, ValueSpec::Raw(raw.into()));
        fn delete_fact(&self, tree: &mut CstTree, target: ChildId, selector: FactSelector) -> Result<(), EE> = mutate_comment(tree, target, selector, None);
        fn flow_to_block(&self, _t: &mut CstTree, _n: ChildId, _i: usize, _tab: bool) -> Result<(), EE> = Ok(());
        fn block_to_flow(&self, _t: &mut CstTree, _n: ChildId) -> Result<(), EE> = Err(EE::LayoutConflict);
        fn reflow_root(&self, _t: &mut CstTree, _i: usize, _tab: bool) -> Result<(), EE> = Ok(());
        fn set_fact(&self, tree: &mut CstTree, target: ChildId, fact: FactEdit) -> Result<(), EE> = { let (sel, text) = match &fact { FactEdit::HeadComment(s) => (FactSelector::HeadComment, s.as_str()), FactEdit::InlineComment(s) => (FactSelector::InlineComment, s.as_str()), FactEdit::FooterComment(s) => (FactSelector::FooterComment, s.as_str()), _ => return Err(EE::UnspellableValue) }; mutate_comment(tree, target, sel, Some(text)) };
        fn delete(&self, tree: &mut CstTree, target: ChildId, policy: CommentPolicy) -> Result<DeleteOutcome, EE> = { let (parent, slot, entry) = resolve_entry(tree, target)?; let (deleted_first_token, hoisted) = (tree.first_token(entry), compute_hoisted_comment(tree, parent, slot, entry, policy)); BatchEditor::run(tree, |ed| { apply_hoisted_comment(ed, hoisted.as_ref()); ed.remove_child(parent, slot); Ok(()) })?; Ok(DeleteOutcome { deleted_first_token, hoisted }) };
        fn rename(&self, tree: &mut CstTree, target: ChildId, new_key: &str) -> Result<(), EE> = { let (_, _, e) = resolve_entry(tree, target)?; let sec = tree.kind_of(e) == Some(SK::MAPPING); if !is_valid_ini_name(new_key, sec) { return Err(EE::BadName); } let tid = if sec { section_name_token(tree, e) } else { member_key_token(tree, e) }.ok_or(EE::InvalidTarget)?; BatchEditor::run(tree, |ed| { ed.replace_token_bytes_in(e, tid, new_key.as_bytes().to_vec()); Ok(()) }) };
        fn reorder(&self, tree: &mut CstTree, container: ChildId, new_order: &[usize]) -> Result<(), EE> = { let c = container.as_node().ok_or(EE::InvalidTarget)?; let slots = item_slots(tree, c); validate_permutation(slots.len(), new_order)?; let reord: Vec<NodeId> = new_order.iter().map(|&i| tree.child_node(c, slots[i]).ok_or(EE::InvalidTarget)).collect::<Result<_, _>>()?; BatchEditor::run(tree, |ed| { let mut kids = ed.tree().children_of(c).to_vec(); let len = kids.len(); for (&s, &n) in slots.iter().zip(&reord) { kids[s] = ChildId::node(n)?; } ed.splice_children(c, 0..len, kids); Ok(()) }) };
        fn set(&self, tree: &mut CstTree, target: ChildId, value: ValueSpec) -> Result<(), EE> = { let nid = target.as_node().ok_or(EE::InvalidTarget)?; let vn = match tree.kind_of(nid) { Some(SK::SCALAR) => nid, Some(SK::MEMBER) => member_val_node(tree, nid).ok_or(EE::InvalidTarget)?, _ => return Err(EE::InvalidTarget) }; let tid = tree.first_token(vn).ok_or(EE::InvalidTarget)?; let (nk, nf, nb) = format_ini_scalar(&value, tree.token(tid).ok_or(EE::InvalidTarget)?.flags)?; let (lead, trail, pm) = (tree.leading_trivia(tid).to_vec(), tree.trailing_trivia(tid).to_vec(), tree.parent_of(vn)); let pad = !nb.is_empty() && tree.kind_of(pm) == Some(SK::MEMBER) && member_sep_token(tree, pm).is_some_and(|st| tree.trailing_trivia(st).is_empty()); BatchEditor::run(tree, |ed| { if pad && let Some(st) = member_sep_token(ed.tree(), pm) { let sp = ed.sp()?; ed.set_trail(pm, st, vec![sp]); } let nt = ed.alloc_synth_token(nk, nf, &nb, &lead, &trail)?; ed.replace_subtree(vn, 0, ChildId::token(nt)?); Ok(()) }) };
        fn insert(&self, tree: &mut CstTree, container: ChildId, pos: Position, spec: InsertSpec) -> Result<NodeId, EE> = { let (c, InsertSpec::Member { key, value }) = (container.as_node().ok_or(EE::InvalidTarget)?, spec) else { return Err(EE::InvalidTarget); }; let ck = tree.kind_of(c).filter(|&k| matches!(k, SK::OBJECT | SK::MAPPING)).ok_or(EE::InvalidTarget)?; let (slot, st) = (resolve_slot(tree, c, pos)?, detect_style(tree, c)); BatchEditor::run(tree, |ed| { ensure_prev_nl(ed, c, slot, st.nl)?; let node = match (ck, value) { (SK::OBJECT, ValueSpec::Object(es)) => { if !is_valid_ini_name(&key, true) { return Err(EE::BadName); } let lead = if slot > 0 { vec![ed.nl(st.nl)?] } else { Vec::new() }; let open = ed.alloc_synth_token(TK::PUNCT, 0, b"[", &lead, &[])?; let ntok = ed.alloc_synth_token(TK::SCALAR, 0, key.as_bytes(), &[], &[])?; let nl = ed.nl(st.nl)?; let close = ed.alloc_synth_token(TK::PUNCT, 0, b"]", &[], &[nl])?; let mut kids = vec![ChildId::token(open)?, ChildId::token(ntok)?, ChildId::token(close)?]; for (k, v) in &es { kids.push(ChildId::node(build_member(ed, k, v, &st)?)?); } ed.alloc_synth_node(SK::MAPPING, 0, 0, &kids)? } (_, val) => build_member(ed, &key, &val, &st)? }; ed.insert_child(c, slot, ChildId::node(node)?); Ok(node) }) };
        fn move_node(&self, tree: &mut CstTree, src: ChildId, dst: ChildId, pos: Position, policy: CommentPolicy) -> Result<DeleteOutcome, EE> = { let ((sp, sslot, entry), dn) = (resolve_entry(tree, src)?, dst.as_node().ok_or(EE::InvalidTarget)?); if !matches!(tree.kind_of(dn), Some(SK::OBJECT | SK::MAPPING)) || (tree.kind_of(entry) == Some(SK::MAPPING) && tree.kind_of(dn) != Some(SK::OBJECT)) { return Err(EE::InvalidTarget); } let (dslot, deleted_first_token, hoisted, nl) = (resolve_slot(tree, dn, pos)?, tree.first_token(entry), compute_hoisted_comment(tree, sp, sslot, entry, policy), detect_nl(tree, dn)); BatchEditor::run(tree, |ed| { apply_hoisted_comment(ed, hoisted.as_ref()); if sp == dn { let mut kids = ed.tree().children_of(sp).to_vec(); let (len, it) = (kids.len(), kids.remove(sslot)); kids.insert(dslot - usize::from(sslot < dslot), it); ed.splice_children(sp, 0..len, kids); } else { ensure_prev_nl(ed, dn, dslot, nl)?; ed.remove_child(sp, sslot); ed.insert_child(dn, dslot, ChildId::node(entry)?); } Ok(()) })?; Ok(DeleteOutcome { deleted_first_token, hoisted }) };
        fn resolve_step(&self, tree: &mut CstTree, cur: NodeId, step: EditStep<'_>) -> Result<NodeId, EE> = { let EditStep::Key(k) = step else { return Err(EE::NotFound); }; let kb = k.as_bytes(); let find_m = |nid: NodeId| tree.children_of(nid).iter().find_map(|c| { let mn = c.as_node().filter(|&n| tree.kind_of(n) == Some(SK::MEMBER) && member_key_token(tree, n).is_some_and(|t| tree.token_bytes(t) == kb))?; member_val_node(tree, mn) }); match tree.kind_of(cur) { Some(SK::OBJECT) => find_m(cur).or_else(|| tree.children_of(cur).iter().find_map(|c| c.as_node().filter(|&n| tree.kind_of(n) == Some(SK::MAPPING) && section_name_token(tree, n).is_some_and(|t| tree.token_bytes(t) == kb)))).ok_or(EE::NotFound), Some(SK::MAPPING) => { let sec = section_name_token(tree, cur).map(|t| tree.token_bytes(t).to_vec()).ok_or(EE::InvalidTarget)?; tree.children_of(tree.parent_of(cur)).iter().find_map(|sc| { let sn = sc.as_node().filter(|&n| tree.kind_of(n) == Some(SK::MAPPING) && section_name_token(tree, n).is_some_and(|t| tree.token_bytes(t) == sec.as_slice()))?; find_m(sn) }).ok_or(EE::NotFound) }, _ => Err(EE::NotFound) } };
    );
}
