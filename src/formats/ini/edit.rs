//! INI [`CstEditDriver`] and public byte-preserving CST edit operations.

#![forbid(unsafe_code)]

use alloc::{borrow::Cow, vec, vec::Vec};

use super::parse::{
    decode_ini_value, member_key_token, member_sep_token, member_val_node, section_name_token,
};
use super::write::{fmt_ini_f64_body, fmt_ini_str_body, is_valid_ini_name};
use super::{IniCstAdapter, root_value_node};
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
use crate::model::cst::tree::{
    ChildId, CstTree, NodeId, TokenId, TriviaKind as TrK, token_flags as TF,
};
use crate::model::cst::trivia::{
    CommentEditor, CommentPolicy, CommentStyle, classify_item_leading, detect_newline_style_opt,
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

macro_rules! ini_helpers {
    ($(fn $name:ident($($a:ident : $t:ty),*) -> $r:ty = $b:expr;)*) => {$( fn $name($($a: $t),*) -> $r { $b } )*};
}
ini_helpers!(
    fn tok(ed: &mut BatchEditor<'_>, k: TK, fl: u8, b: &[u8], l: &[crate::model::cst::tree::TriviaPiece], r: &[crate::model::cst::tree::TriviaPiece]) -> Result<ChildId, EE> = Ok(ChildId::token(ed.alloc_synth_token(k, fl, b, l, r)?)?);
    fn detect_nl(tree: &CstTree, cur: NodeId) -> &'static [u8] = core::iter::successors(Some(cur), |&n| Some(tree.parent_of(n)).filter(|p| !p.is_none())).find_map(|n| detect_newline_style_opt(tree, n)).unwrap_or(b"\n");
    fn item_slots(tree: &CstTree, c: NodeId) -> Vec<usize> = tree.children_of(c).iter().enumerate().filter_map(|(i, ch)| matches!(tree.kind_of(ch.as_node()?), Some(SK::MEMBER | SK::MAPPING)).then_some(i)).collect();
    fn root_has_named(tree: &CstTree, root: NodeId, kind: SK, name: &[u8]) -> bool = tree.children_of(root).iter().any(|c| c.as_node().filter(|&n| tree.kind_of(n) == Some(kind)).and_then(|n| if kind == SK::MAPPING { section_name_token(tree, n) } else { member_key_token(tree, n) }).is_some_and(|t| tree.token_bytes(t) == name));
    fn root_order_valid(tree: &CstTree, nodes: &[NodeId]) -> bool = { let mut sec = false; nodes.iter().all(|&n| match tree.kind_of(n) { Some(SK::MAPPING) => { sec = true; true } Some(SK::MEMBER) => !sec, _ => true }) };
    fn same_section_blocks(tree: &CstTree, root: NodeId, sec: NodeId) -> Vec<(usize, NodeId)> = section_name_token(tree, sec).map(|t| tree.token_bytes(t)).map_or_else(Vec::new, |name| tree.children_of(root).iter().enumerate().filter_map(|(i, c)| c.as_node().filter(|&n| tree.kind_of(n) == Some(SK::MAPPING) && section_name_token(tree, n).map(|t| tree.token_bytes(t)) == Some(name)).map(|n| (i, n))).collect());
    fn resolve_entry(tree: &CstTree, target: ChildId) -> Result<(NodeId, usize, NodeId), EE> = { let mut cur = target.as_node().ok_or(EE::InvalidTarget)?; cur = if tree.kind_of(cur) == Some(SK::SCALAR) { tree.parent_of(cur) } else { cur }; if !matches!(tree.kind_of(cur), Some(SK::MEMBER | SK::MAPPING)) { return Err(EE::InvalidTarget); } let p = tree.parent_of(cur); let s = tree.children_of(p).iter().position(|&c| c.as_node() == Some(cur)).ok_or(EE::InvalidTarget)?; Ok((p, s, cur)) };
    fn resolve_slot(tree: &CstTree, c: NodeId, pos: Position) -> Result<usize, EE> = { let (slots, end) = (item_slots(tree, c), tree.children_of(c).len()); match pos { Position::First => Ok(slots.first().copied().unwrap_or(end)), Position::Last => Ok(end), Position::At(i) if i < slots.len() => Ok(slots[i]), Position::At(i) if i == slots.len() => Ok(end), Position::At(_) => Err(EE::NotFound), Position::Before(a) | Position::After(a) => { let mut cur = a.as_node().ok_or(EE::InvalidTarget)?; while !cur.is_none() && tree.parent_of(cur) != c { cur = tree.parent_of(cur); } let s = tree.children_of(c).iter().position(|&ch| ch.as_node() == Some(cur)).ok_or(EE::NotFound)?; Ok(s + usize::from(matches!(pos, Position::After(_)))) } } };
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
            let sep = if tree.token_bytes(st) == b":" {
                &b":"[..]
            } else {
                b"="
            };
            Some((sep, hws(kt), hws(st)))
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
            if *v { &b"true"[..] } else { b"false" }.to_vec(),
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
            if raw.ends_with(['\r', '\n']) {
                return Err(EE::SyntaxError);
            }
            b.extend_from_slice(b"k = ");
            b.extend_from_slice(raw.as_bytes());
            b.extend_from_slice(b"\nz = 1\n");
            let tree = super::parse_ini_cst(SourceBuf::from_utf8(b)?)?;
            let root = root_value_node(&tree).ok_or(EE::SyntaxError)?;
            let eof_ok = tree
                .last_child_token(tree.root())
                .is_some_and(|e| tree.leading_trivia(e).is_empty());
            let mn = (tree.children_of(root).len() == 2 && eof_ok)
                .then(|| tree.child_node(root, 0))
                .flatten()
                .ok_or(EE::SyntaxError)?;
            let vt = tree
                .first_token(member_val_node(&tree, mn).ok_or(EE::SyntaxError)?)
                .ok_or(EE::SyntaxError)?;
            let tok = tree.token(vt).ok_or(EE::SyntaxError)?;
            let tr = tree.trailing_trivia(vt);
            let unq = (tok.flags & (TF::SINGLE_QUOTED | TF::DOUBLE_QUOTED)) == 0;
            if tok.span.offset() != 4
                || tok.span.len() as usize != raw.len()
                || tr.len() != 1
                || tr[0].kind() != TrK::Newline
                || (unq && raw.ends_with('\\'))
            {
                return Err(EE::SyntaxError);
            }
            Ok((tok.token_kind(), tok.flags, tree.token_bytes(vt).to_vec()))
        }
        _ => Err(EE::UnspellableValue),
    }
}

fn ensure_tok_nl(ed: &mut BatchEditor<'_>, o: NodeId, lt: TokenId, nl: &[u8]) -> Result<(), EE> {
    if ed
        .tree()
        .trailing_trivia(lt)
        .iter()
        .any(|p| p.kind() == TrK::Newline)
    {
        return Ok(());
    }
    let mut tr = ed.tree().trailing_trivia(lt).to_vec();
    tr.push(ed.nl(nl)?);
    let tok_opt = ed.tree().token(lt).copied();
    let unq_bs = ed.tree().kind_of(o) == Some(SK::SCALAR)
        && tok_opt.is_some_and(|t| (t.flags & (TF::SINGLE_QUOTED | TF::DOUBLE_QUOTED)) == 0)
        && ed.tree().token_bytes(lt).ends_with(b"\\");
    if unq_bs {
        let dec = decode_ini_value(ed.tree().token_bytes(lt), tok_opt.map_or(0, |t| t.flags))?;
        let s = core::str::from_utf8(&dec).map_err(|_| EE::SyntaxError)?;
        let (fl, quoted) = fmt_ini_str_body(s, Some(FactStyle::Double), false);
        let lead = ed.tree().leading_trivia(lt).to_vec();
        let nt = tok(ed, TK::STRING, fl, &quoted, &lead, &tr)?;
        ed.replace_subtree(o, 0, nt);
    } else {
        ed.set_trail(o, lt, tr);
    }
    Ok(())
}

fn ensure_node_nl(ed: &mut BatchEditor<'_>, node: NodeId, nl: &[u8]) -> Result<(), EE> {
    if let Some((o, lt)) = ed.tree().last_token_with_owner(node) {
        ensure_tok_nl(ed, o, lt, nl)?;
    }
    Ok(())
}

fn ensure_nonfinal_nls(ed: &mut BatchEditor<'_>, nodes: &[NodeId], nl: &[u8]) -> Result<(), EE> {
    for &n in &nodes[..nodes.len().saturating_sub(1)] {
        ensure_node_nl(ed, n, nl)?;
    }
    Ok(())
}

fn ensure_prev_nl(ed: &mut BatchEditor<'_>, c: NodeId, slot: usize, nl: &[u8]) -> Result<(), EE> {
    let prev = ed.tree().children_of(c)[..slot].iter().rev().find_map(|x| {
        x.as_token()
            .map(|t| (c, t))
            .or_else(|| x.as_node().and_then(|n| ed.tree().last_token_with_owner(n)))
    });
    if let Some((o, lt)) = prev {
        ensure_tok_nl(ed, o, lt, nl)?;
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
    let (mut k_tr, mut s_tr) = (Vec::new(), Vec::new());
    push_indent_trivia(ed, &st.pre, &mut k_tr)?;
    if !vb.is_empty() {
        push_indent_trivia(ed, &st.post, &mut s_tr)?;
    }
    let kt = tok(ed, TK::SCALAR, 0, key.as_bytes(), &[], &k_tr)?;
    let sep = tok(ed, TK::PUNCT, 0, st.sep, &[], &s_tr)?;
    let nl = ed.nl(st.nl)?;
    let vt = tok(ed, vk, vf, &vb, &[], &[nl])?;
    let vn = ChildId::node(ed.alloc_synth_node(SK::SCALAR, 0, 0, &[vt])?)?;
    Ok(ed.alloc_synth_node(SK::MEMBER, 0, 0, &[kt, sep, vn])?)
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
        FactSelector::InlineComment => {
            if body.is_some_and(|s| s.contains(['\n', '\r'])) {
                return Err(EE::UnspellableValue);
            }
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
            let root = tree.root();
            let eof = tree
                .last_child_token(root)
                .filter(|&t| tree.is_tok_kind(t, TK::EOF))
                .ok_or(EE::InvalidTarget)?;
            let last_tok = norm
                .as_ref()
                .and_then(|_| root_value_node(tree).and_then(|n| tree.last_token_with_owner(n)));
            BatchEditor::run(tree, |ed| {
                if let Some((o, lt)) = last_tok {
                    ensure_tok_nl(ed, o, lt, nl)?;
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
    /// Moves a key or section from `src` into `dst` at `pos`, applying `policy` to comments.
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
        fn delete(&self, tree: &mut CstTree, target: ChildId, policy: CommentPolicy) -> Result<DeleteOutcome, EE> = { let (parent, slot, entry) = resolve_entry(tree, target)?; let (deleted_first_token, hoisted, old_pfx) = (tree.first_token(entry), compute_hoisted_comment(tree, parent, slot, entry, policy), capture_file_prefix(tree)); let targets = if tree.kind_of(entry) == Some(SK::MAPPING) { same_section_blocks(tree, parent, entry) } else { vec![(slot, entry)] }; BatchEditor::run(tree, |ed| { for (s, e) in targets.into_iter().rev() { let h = compute_hoisted_comment(ed.tree(), parent, s, e, policy); apply_hoisted_comment(ed, h.as_ref()); ed.remove_child(parent, s); } Ok(()) })?; transfer_file_prefix(tree, old_pfx)?; Ok(DeleteOutcome { deleted_first_token, hoisted }) };
        fn rename(&self, tree: &mut CstTree, target: ChildId, new_key: &str) -> Result<(), EE> = { let (parent, _, e) = resolve_entry(tree, target)?; let sec = tree.kind_of(e) == Some(SK::MAPPING); if !is_valid_ini_name(new_key, sec) || (tree.kind_of(parent) == Some(SK::OBJECT) && root_has_named(tree, parent, if sec { SK::MEMBER } else { SK::MAPPING }, new_key.as_bytes())) { return Err(EE::BadName); } let edits: Vec<(NodeId, TokenId)> = if sec { same_section_blocks(tree, parent, e).into_iter().map(|(_, sn)| Ok((sn, section_name_token(tree, sn).ok_or(EE::InvalidTarget)?))).collect::<Result<_, EE>>()? } else { vec![(e, member_key_token(tree, e).ok_or(EE::InvalidTarget)?)] }; BatchEditor::run(tree, |ed| { for (node, tid) in edits { ed.replace_token_bytes_in(node, tid, new_key.as_bytes().to_vec()); } Ok(()) }) };
        fn reorder(&self, tree: &mut CstTree, container: ChildId, new_order: &[usize]) -> Result<(), EE> = { let c = container.as_node().ok_or(EE::InvalidTarget)?; let slots = item_slots(tree, c); validate_permutation(slots.len(), new_order)?; let reord: Vec<NodeId> = new_order.iter().map(|&i| tree.child_node(c, slots[i]).ok_or(EE::InvalidTarget)).collect::<Result<_, _>>()?; if tree.kind_of(c) == Some(SK::OBJECT) && !root_order_valid(tree, &reord) { return Err(EE::LayoutConflict); } let (nl, old_pfx) = (detect_nl(tree, c), capture_file_prefix(tree)); BatchEditor::run(tree, |ed| { ensure_nonfinal_nls(ed, &reord, nl)?; splice_reordered_slots(ed, c, &slots, &reord) })?; transfer_file_prefix(tree, old_pfx) };
        fn set(&self, tree: &mut CstTree, target: ChildId, value: ValueSpec) -> Result<(), EE> = { let nid = target.as_node().ok_or(EE::InvalidTarget)?; let vn = match tree.kind_of(nid) { Some(SK::SCALAR) => nid, Some(SK::MEMBER) => member_val_node(tree, nid).ok_or(EE::InvalidTarget)?, _ => return Err(EE::InvalidTarget) }; let tid = tree.first_token(vn).ok_or(EE::InvalidTarget)?; let (mut nk, mut nf, mut nb) = format_ini_scalar(&value, tree.token(tid).ok_or(EE::InvalidTarget)?.flags)?; let (lead, mut trail, pm) = (tree.leading_trivia(tid).to_vec(), tree.trailing_trivia(tid).to_vec(), tree.parent_of(vn)); let unq = (nf & (TF::SINGLE_QUOTED | TF::DOUBLE_QUOTED)) == 0; if unq && nb.is_empty() && trail.iter().find(|p| !p.kind().is_horizontal_ws()).is_some_and(|p| p.kind().is_comment() && tree.trivia_bytes(*p).starts_with(b"#")) { (nk, nf, nb) = (TK::STRING, TF::DOUBLE_QUOTED, b"\"\"".to_vec()); } let need_sp = (nf & (TF::SINGLE_QUOTED | TF::DOUBLE_QUOTED)) == 0 && trail.first().is_some_and(|p| p.kind().is_comment()); let pad = !nb.is_empty() && tree.kind_of(pm) == Some(SK::MEMBER) && member_sep_token(tree, pm).is_some_and(|st| tree.trailing_trivia(st).is_empty()); BatchEditor::run(tree, |ed| { if pad && let Some(st) = member_sep_token(ed.tree(), pm) { let sp = ed.sp()?; ed.set_trail(pm, st, vec![sp]); }; if need_sp { trail.insert(0, ed.sp()?); } let nt = tok(ed, nk, nf, &nb, &lead, &trail)?; ed.replace_subtree(vn, 0, nt); Ok(()) }) };
        fn insert(&self, tree: &mut CstTree, container: ChildId, pos: Position, spec: InsertSpec) -> Result<NodeId, EE> = { let (c, InsertSpec::Member { key, value }) = (container.as_node().ok_or(EE::InvalidTarget)?, spec) else { return Err(EE::InvalidTarget); }; let ck = tree.kind_of(c).filter(|&k| matches!(k, SK::OBJECT | SK::MAPPING)).ok_or(EE::InvalidTarget)?; let (mut slot, st, old_pfx) = (resolve_slot(tree, c, pos)?, detect_style(tree, c), capture_file_prefix(tree)); if ck == SK::OBJECT { let is_sec = matches!(value, ValueSpec::Object(_)); if root_has_named(tree, c, if is_sec { SK::MEMBER } else { SK::MAPPING }, key.as_bytes()) { return Err(EE::BadName); } else if is_sec { if tree.children_of(c).iter().rposition(|ch| ch.as_node().is_some_and(|n| tree.kind_of(n) == Some(SK::MEMBER))).is_some_and(|lg| slot <= lg) { return Err(EE::LayoutConflict); } } else if let Some(fs) = tree.children_of(c).iter().position(|ch| ch.as_node().is_some_and(|n| tree.kind_of(n) == Some(SK::MAPPING))) && slot > fs { if matches!(pos, Position::Last) { slot = fs; } else { return Err(EE::LayoutConflict); } } } let node = BatchEditor::run(tree, |ed| { ensure_prev_nl(ed, c, slot, st.nl)?; let node = match (ck, value) { (SK::OBJECT, ValueSpec::Object(es)) => { if !is_valid_ini_name(&key, true) { return Err(EE::BadName); } let lead = if slot > 0 { vec![ed.nl(st.nl)?] } else { Vec::new() }; let nl = ed.nl(st.nl)?; let mut kids = vec![tok(ed, TK::PUNCT, 0, b"[", &lead, &[])?, tok(ed, TK::SCALAR, 0, key.as_bytes(), &[], &[])?, tok(ed, TK::PUNCT, 0, b"]", &[], &[nl])?]; for (k, v) in &es { kids.push(ChildId::node(build_member(ed, k, v, &st)?)?); } ed.alloc_synth_node(SK::MAPPING, 0, 0, &kids)? } (_, val) => build_member(ed, &key, &val, &st)? }; ed.insert_child(c, slot, ChildId::node(node)?); Ok(node) })?; transfer_file_prefix(tree, old_pfx)?; Ok(node) };
        fn move_node(&self, tree: &mut CstTree, src: ChildId, dst: ChildId, pos: Position, policy: CommentPolicy) -> Result<DeleteOutcome, EE> = { let ((sp, sslot, entry), dn) = (resolve_entry(tree, src)?, dst.as_node().ok_or(EE::InvalidTarget)?); if !matches!(tree.kind_of(dn), Some(SK::OBJECT | SK::MAPPING)) || (tree.kind_of(entry) == Some(SK::MAPPING) && tree.kind_of(dn) != Some(SK::OBJECT)) { return Err(EE::InvalidTarget); } let (mut dslot, deleted_first_token, hoisted, nl, old_pfx) = (resolve_slot(tree, dn, pos)?, tree.first_token(entry), compute_hoisted_comment(tree, sp, sslot, entry, policy), detect_nl(tree, dn), capture_file_prefix(tree)); if tree.kind_of(dn) == Some(SK::OBJECT) { if sp == dn { let mut kids: Vec<NodeId> = tree.children_of(sp).iter().filter_map(|c| c.as_node()).collect(); let s_pos = kids.iter().position(|&n| n == entry).ok_or(EE::InvalidTarget)?; let ins = dslot - usize::from(sslot < dslot); let it = kids.remove(s_pos); kids.insert(ins.min(kids.len()), it); if !root_order_valid(tree, &kids) { return Err(EE::LayoutConflict); } } else { let kb = member_key_token(tree, entry).map(|t| tree.token_bytes(t)).ok_or(EE::InvalidTarget)?; if root_has_named(tree, dn, SK::MAPPING, kb) { return Err(EE::BadName); } else if let Some(fs) = tree.children_of(dn).iter().position(|ch| ch.as_node().is_some_and(|n| tree.kind_of(n) == Some(SK::MAPPING))) && dslot > fs { if matches!(pos, Position::Last) { dslot = fs; } else { return Err(EE::LayoutConflict); } } } } BatchEditor::run(tree, |ed| { apply_hoisted_comment(ed, hoisted.as_ref()); if sp == dn { let mut kids = ed.tree().children_of(sp).to_vec(); let (len, it) = (kids.len(), kids.remove(sslot)); kids.insert(dslot - usize::from(sslot < dslot), it); let items: Vec<NodeId> = kids.iter().filter_map(|c| c.as_node().filter(|&n| matches!(ed.tree().kind_of(n), Some(SK::MEMBER | SK::MAPPING)))).collect(); ensure_nonfinal_nls(ed, &items, nl)?; ed.splice_children(sp, 0..len, kids); } else { ensure_prev_nl(ed, dn, dslot, nl)?; ensure_node_nl(ed, entry, nl)?; ed.remove_child(sp, sslot); ed.insert_child(dn, dslot, ChildId::node(entry)?); } Ok(()) })?; transfer_file_prefix(tree, old_pfx)?; Ok(DeleteOutcome { deleted_first_token, hoisted }) };
        fn resolve_step(&self, tree: &mut CstTree, cur: NodeId, step: EditStep<'_>) -> Result<NodeId, EE> = { let EditStep::Key(k) = step else { return Err(EE::NotFound); }; let kb = k.as_bytes(); let find_m = |nid: NodeId| tree.children_of(nid).iter().find_map(|c| { let mn = c.as_node().filter(|&n| tree.kind_of(n) == Some(SK::MEMBER) && member_key_token(tree, n).is_some_and(|t| tree.token_bytes(t) == kb))?; member_val_node(tree, mn) }); match tree.kind_of(cur) { Some(SK::OBJECT) => find_m(cur).or_else(|| tree.children_of(cur).iter().find_map(|c| c.as_node().filter(|&n| tree.kind_of(n) == Some(SK::MAPPING) && section_name_token(tree, n).is_some_and(|t| tree.token_bytes(t) == kb)))).ok_or(EE::NotFound), Some(SK::MAPPING) => { let sec = section_name_token(tree, cur).map(|t| tree.token_bytes(t).to_vec()).ok_or(EE::InvalidTarget)?; tree.children_of(tree.parent_of(cur)).iter().find_map(|sc| { let sn = sc.as_node().filter(|&n| tree.kind_of(n) == Some(SK::MAPPING) && section_name_token(tree, n).is_some_and(|t| tree.token_bytes(t) == sec.as_slice()))?; find_m(sn) }).ok_or(EE::NotFound) }, _ => Err(EE::NotFound) } };
    );
}
