//! HCL2 byte-preserving CST edit driver (`CstEditDriver`) with heredoc preservation,
//! line-comment newline equivalence, and scoped `=` alignment policies (`no_std + alloc`,
//! `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::{vec, vec::Vec};

use crate::model::TreeTape;
use crate::model::cst::driver::{
    CstEditDriver, DeleteOutcome, EditStep, FactEdit, FactSelector, InsertSpec, Position, ValueSpec,
};
use crate::model::cst::editor::{BatchEditor, TapeProvenance};
use crate::model::cst::helpers::{
    apply_hoisted_comment, compute_hoisted_comment, push_indent_trivia,
};
use crate::model::cst::layout::{DelimitedFlow, EditError as EE};
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{
    ChildId, CstTree, NodeId, TokenId, TriviaKind as TrK, TriviaPiece, node_flags as NF,
    token_flags as TF,
};
use crate::model::cst::trivia::{
    CommentEditor, CommentPolicy, CommentStyle, classify_inline_trailing, classify_item_leading,
    detect_indent, detect_newline_style, is_multiline_interior, leading_indent_bytes,
};
use crate::model::cst::{CstLimitError, SyntaxKind as SK, TokenKind as TK};
use crate::model::facts::TreeFacts;

use super::parse::{parse_hcl_cst, validate};
use super::project::{
    attr_name_token, attr_value_node, block_type_and_labels, decode_hcl_key_cow, member_key_token,
    member_value_node, project_hcl_tape,
};
use super::scalar::{format_hcl_scalar, is_hcl_ident, write_hcl_quoted_string};
use super::{SK_ATTR, SK_BLOCK, SK_BLOCK_SEG, SK_EXPR, SK_HEREDOC};

macro_rules! fwd {
    ($($(#[$m:meta])* $vis:vis fn $name:ident $(<$lt:lifetime>)? ($($a:tt)*) -> $r:ty = $b:expr;)*) => {$(
        $(#[$m])* $vis fn $name $(<$lt>)? ($($a)*) -> $r { $b }
    )*};
}

/// Equals-sign alignment policy applied when inserting attributes into an HCL2 body.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HclAlignmentPolicy {
    /// Surgical default: pad the newly inserted attribute's `=` to match neighboring attributes
    /// when its key fits, leaving every sibling line byte-identical.
    #[default]
    MinimalDiff,
    /// Re-pad `=` tokens strictly within the single modified contiguous attribute group (matching
    /// `terraform fmt`), keeping all other attribute groups and blocks byte-identical.
    CanonicalGroupFmt,
}

/// HCL2 CST adapter providing byte-preserving CST editing, heredoc preservation, and alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HclCstAdapter {
    alignment: HclAlignmentPolicy,
}

impl HclCstAdapter {
    /// Creates an adapter using `alignment`.
    #[inline]
    #[must_use]
    pub const fn new(alignment: HclAlignmentPolicy) -> Self {
        Self { alignment }
    }
    /// Returns the configured [`HclAlignmentPolicy`].
    #[inline]
    #[must_use]
    pub const fn alignment(self) -> HclAlignmentPolicy {
        self.alignment
    }

    fwd!(
        /// Parses `src` into a lossless HCL2 [`CstTree`].
        pub fn parse_tree(self, src: SourceBuf) -> Result<CstTree, EE> = parse_hcl_cst(src);
        /// Projects `tree` into a [`TreeTape`], optional [`TreeFacts`], and [`TapeProvenance`].
        pub fn project<'t>(self, tree: &'t CstTree) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EE> = project_hcl_tape(tree);
        /// Resolves a logical path (`&[EditStep]`) across HCL2 blocks, attributes, objects, and tuples.
        pub fn resolve_path(self, tree: &CstTree, path: &[EditStep<'_>]) -> Result<NodeId, EE> = path.iter().try_fold(tree.root(), |c, &s| resolve_step_ro(tree, c, s));
        /// Replaces the value at `path` with `value`, preserving untargeted bytes, heredocs, and comments.
        pub fn set_path(self, tree: &mut CstTree, path: &[EditStep<'_>], value: ValueSpec) -> Result<(), EE> = { let t = self.resolve_path(tree, path)?; self.set(tree, ChildId::node(t)?, value) };
        /// Inserts an attribute, object member, or tuple item into `container_path`.
        pub fn insert_at(self, tree: &mut CstTree, container_path: &[EditStep<'_>], pos: Position, spec: InsertSpec) -> Result<NodeId, EE> = { let c = self.resolve_path(tree, container_path)?; self.insert(tree, ChildId::node(c)?, pos, spec) };
        /// Deletes the attribute, block, object member, or tuple item at `path`.
        pub fn delete_path(self, tree: &mut CstTree, path: &[EditStep<'_>], policy: CommentPolicy) -> Result<(), EE> = { let t = self.resolve_path(tree, path)?; self.delete(tree, ChildId::node(t)?, policy).map(|_| ()) };
        /// Renames the attribute key, object member key, or block type at `path`.
        pub fn rename_path(self, tree: &mut CstTree, path: &[EditStep<'_>], new_key: &str) -> Result<(), EE> = { let t = self.resolve_path(tree, path)?; self.rename(tree, ChildId::node(t)?, new_key) };
        /// Sets a comment fact on `path`.
        pub fn set_fact_at(self, tree: &mut CstTree, path: &[EditStep<'_>], fact: FactEdit) -> Result<(), EE> = { let t = self.resolve_path(tree, path)?; self.set_fact(tree, ChildId::node(t)?, fact) };
        /// Deletes a comment fact from `path` (preserving line-comment newline equivalence).
        pub fn delete_fact_at(self, tree: &mut CstTree, path: &[EditStep<'_>], sel: FactSelector) -> Result<(), EE> = { let t = self.resolve_path(tree, path)?; self.delete_fact(tree, ChildId::node(t)?, sel) };
    );
}

impl CstEditDriver for HclCstAdapter {
    fwd!(
        fn parse(&self, src: SourceBuf) -> Result<CstTree, EE> = parse_hcl_cst(src);
        fn validate_bytes(&self, bytes: &[u8]) -> Result<(), EE> = validate(bytes);
        fn project_tape<'t>(&self, tree: &'t CstTree) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EE> = project_hcl_tape(tree);
        fn root_value_node(&self, tree: &CstTree) -> Option<NodeId> = Some(tree.root());
        fn resolve_step(&self, tree: &mut CstTree, cur: NodeId, step: EditStep<'_>) -> Result<NodeId, EE> = resolve_step_ro(tree, cur, step);
        fn reorder(&self, tree: &mut CstTree, c: ChildId, order: &[usize]) -> Result<(), EE> = { let n = c.as_node().ok_or(EE::InvalidTarget)?; matches!(tree.kind_of(n), Some(SK::OBJECT | SK::ARRAY)).then_some(()).ok_or(EE::InvalidTarget)?; BatchEditor::run(tree, |ed| DelimitedFlow::reorder_items(ed, n, order)) };
        fn move_node(&self, _: &mut CstTree, _: ChildId, _: ChildId, _: Position, _: CommentPolicy) -> Result<DeleteOutcome, EE> = Err(EE::LayoutConflict);
        fn set_fact(&self, tree: &mut CstTree, t: ChildId, f: FactEdit) -> Result<(), EE> = { let n = t.as_node().ok_or(EE::InvalidTarget)?; match f { FactEdit::HeadComment(s) => mutate_comment(tree, n, true, Some(&s)), FactEdit::InlineComment(s) => mutate_comment(tree, n, false, Some(&s)), _ => Err(EE::UnspellableValue) } };
        fn delete_fact(&self, tree: &mut CstTree, t: ChildId, s: FactSelector) -> Result<(), EE> = { let n = t.as_node().ok_or(EE::InvalidTarget)?; match s { FactSelector::HeadComment => mutate_comment(tree, n, true, None), FactSelector::InlineComment => mutate_comment(tree, n, false, None), _ => Err(EE::InvalidTarget) } };
        fn flow_to_block(&self, _: &mut CstTree, _: ChildId, _: usize, _: bool) -> Result<(), EE> = Ok(());
        fn block_to_flow(&self, _: &mut CstTree, _: ChildId) -> Result<(), EE> = Ok(());
        fn reflow_root(&self, _: &mut CstTree, _: usize, _: bool) -> Result<(), EE> = Ok(());
    );

    fn set(&self, tree: &mut CstTree, target: ChildId, value: ValueSpec) -> Result<(), EE> {
        let vn = resolve_val(tree, target)?;
        if let ValueSpec::Raw(raw) = value {
            return self.replace_raw(tree, ChildId::node(vn)?, &raw);
        }
        let (p, slot, (l, t)) = (
            tree.parent_of(vn),
            find_slot(tree, tree.parent_of(vn), vn)?,
            outer_trivia(tree, vn),
        );
        BatchEditor::run(tree, |ed| {
            let nv = build_val(ed, &value, &l, &t, 0)?;
            ed.replace_subtree(p, slot, ChildId::node(nv)?);
            Ok(())
        })
    }

    fn replace_raw(&self, tree: &mut CstTree, target: ChildId, raw: &str) -> Result<(), EE> {
        let vn = resolve_val(tree, target)?;
        let sk = validate_raw(raw)?;
        let (p, slot, (l, mut t)) = (
            tree.parent_of(vn),
            find_slot(tree, tree.parent_of(vn), vn)?,
            outer_trivia(tree, vn),
        );
        let is_hd = raw_ends_hd(sk, raw.as_bytes());
        if is_hd {
            for piece in &t {
                if piece.kind() == TrK::Newline {
                    break;
                }
                if piece.kind().is_comment() {
                    return Err(EE::LayoutConflict);
                }
            }
        }
        let need_nl = is_hd && !t.iter().any(|piece| piece.kind() == TrK::Newline);
        let nl = detect_newline_style(tree, tree.root());
        BatchEditor::run(tree, |ed| {
            if need_nl {
                t.insert(0, ed.nl(nl)?);
            }
            let tk = tok(ed, TK::SCALAR, 0, raw.as_bytes(), &l, &t)?;
            let n = ed.alloc_synth_node(sk, 0, 0, &[tk])?;
            ed.replace_subtree(p, slot, ChildId::node(n)?);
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
        let c = container.as_node().ok_or(EE::InvalidTarget)?;
        let ck = tree.kind_of(c).ok_or(EE::InvalidTarget)?;
        let nl = detect_newline_style(tree, tree.root());
        if matches!(ck, SK::ROOT | SK_BLOCK) {
            let InsertSpec::Member { key, value } = spec else {
                return Err(EE::InvalidTarget);
            };
            if !is_hcl_ident(&key) {
                return Err(EE::BadName);
            }
            check_body_unique(tree, c, &key, None, None)?;
            let kids = tree.children_of(c);
            let slots: Vec<_> = kids
                .iter()
                .enumerate()
                .filter_map(|(i, x)| {
                    x.as_node()
                        .filter(|&n| matches!(tree.kind_of(n), Some(SK_ATTR | SK_BLOCK)))
                        .map(|_| i)
                })
                .collect();
            let first = if ck == SK::ROOT {
                0
            } else {
                kids.iter()
                    .position(|x| x.as_token().is_some_and(|t| tree.token_bytes(t) == b"{"))
                    .map_or(0, |p| p + 1)
            };
            let ins = resolve_pos(&slots, first, kids.len().saturating_sub(1), pos, tree, c)?;
            let eof_lead = (ck == SK::ROOT)
                .then(|| {
                    let t = kids.get(ins)?.as_token()?;
                    tree.is_tok_kind(t, TK::EOF).then_some(())?;
                    let lt = tree.leading_trivia(t);
                    lt.iter()
                        .any(|p| p.kind().is_comment())
                        .then(|| (t, lt.to_vec()))
                })
                .flatten();
            let ind = detect_body_indent(tree, c);
            let tcol = adj_attr_group(tree, c, ins)
                .iter()
                .map(|&a| attr_eq_col(tree, a))
                .max()
                .unwrap_or(0);
            let pre_eq = tcol.saturating_sub(key.len()).max(1);
            let need_nl = ins > 0 && !slot_ends_nl(tree, c, ins - 1);
            let attr = BatchEditor::run(tree, |ed| {
                if need_nl {
                    ensure_slot_nl(ed, c, ins - 1, nl)?;
                }
                let mut lead = Vec::new();
                if let Some((et, mut lt)) = eof_lead {
                    if !lt.last().is_some_and(|p| p.kind() == TrK::Newline) {
                        lt.push(ed.nl(nl)?);
                    }
                    lead = lt;
                    ed.set_lead(c, et, Vec::new());
                }
                push_indent_trivia(ed, &ind, &mut lead)?;
                let (pad, sp, vnl) = (
                    ed.make_synth_trivia(TrK::Space, &vec![b' '; pre_eq])?,
                    ed.sp()?,
                    ed.nl(nl)?,
                );
                let (kt, eq, vn) = (
                    tok(ed, TK::IDENT, 0, key.as_bytes(), &lead, &[pad])?,
                    tok(ed, TK::PUNCT, 0, b"=", &[], &[sp])?,
                    build_val(ed, &value, &[], &[vnl], 0)?,
                );
                let a = ed.alloc_synth_node(SK_ATTR, 0, 0, &[kt, eq, ChildId::node(vn)?])?;
                ed.insert_child(c, ins, ChildId::node(a)?);
                Ok(a)
            })?;
            if self.alignment == HclAlignmentPolicy::CanonicalGroupFmt {
                realign_group(tree, c, attr)?;
            }
            return Ok(attr);
        }
        if !matches!(ck, SK::OBJECT | SK::ARRAY) {
            return Err(EE::InvalidTarget);
        }
        if let (SK::OBJECT, InsertSpec::Member { key, .. }) = (ck, &spec) {
            check_obj_unique(tree, c, key, None)?;
        }
        let multi = is_multiline_interior(tree, c);
        let ind = if multi {
            detect_indent(tree, c).unwrap_or_else(|| {
                let mut b = leading_indent_bytes(tree, c);
                b.extend_from_slice(b"  ");
                b
            })
        } else {
            Vec::new()
        };
        let slots = DelimitedFlow::item_indices(tree, c);
        let ins = resolve_pos(
            &slots,
            1,
            tree.children_of(c).len().saturating_sub(1),
            pos,
            tree,
            c,
        )?;
        let prev_slot = (ins > 1).then_some(ins - 1);
        let prev_hd = prev_slot
            .and_then(|s| tree.child_node(c, s))
            .is_some_and(|n| node_ends_hd(tree, n));
        let has_next = slots.iter().any(|&s| s >= ins);
        BatchEditor::run(tree, |ed| {
            let (mut l, mut t) = (Vec::new(), Vec::new());
            if multi || prev_hd {
                push_indent_trivia(ed, &ind, &mut l)?;
                t.push(ed.nl(nl)?);
            }
            let nn = match (ck, spec) {
                (SK::OBJECT, InsertSpec::Member { key, value }) => {
                    let ((ktk, ktf, kb), s1, s2) = (fmt_obj_key(&key), ed.sp()?, ed.sp()?);
                    let (kt, eq, vn) = (
                        tok(ed, ktk, ktf, &kb, &l, &[s1])?,
                        tok(ed, TK::PUNCT, 0, b"=", &[], &[s2])?,
                        build_val(ed, &value, &[], &t, 0)?,
                    );
                    ed.alloc_synth_node(SK::MEMBER, NF::FLOW, 0, &[kt, eq, ChildId::node(vn)?])?
                }
                (SK::ARRAY, InsertSpec::Item(value)) => {
                    let vn = build_val(ed, &value, &l, &t, 0)?;
                    ed.alloc_synth_node(SK::ITEM, NF::FLOW, 0, &[ChildId::node(vn)?])?
                }
                _ => return Err(EE::InvalidTarget),
            };
            let new_hd = node_ends_hd(ed.tree(), nn);
            if prev_hd || new_hd {
                if new_hd
                    && let Some((o, tid)) = ed.tree().last_token_with_owner(nn)
                    && !ed
                        .tree()
                        .trailing_trivia(tid)
                        .iter()
                        .any(|p| p.kind() == TrK::Newline)
                {
                    let mut tr = ed.tree().trailing_trivia(tid).to_vec();
                    tr.push(ed.nl(nl)?);
                    ed.set_trail(o, tid, tr);
                }
                if let Some(ps) = prev_slot {
                    let pn = ed.tree().child_node(c, ps).ok_or(EE::InvalidTarget)?;
                    if !slot_ends_nl(ed.tree(), c, ps) {
                        ensure_slot_nl(ed, c, ps, nl)?;
                    }
                    if ck == SK::ARRAY
                        && !ed.tree().last_token(pn).is_some_and(|x| {
                            ed.tree().is_tok_kind(x, TK::PUNCT) && ed.tree().token_bytes(x) == b","
                        })
                    {
                        let cnl = ed.nl(nl)?;
                        let cm = tok(ed, TK::PUNCT, 0, b",", &[], &[cnl])?;
                        ed.push_child(pn, cm);
                    }
                }
                if has_next && ck == SK::ARRAY {
                    if !new_hd && let Some((o, tid)) = ed.tree().last_token_with_owner(nn) {
                        let tr = ed.tree().trailing_trivia(tid).to_vec();
                        ed.set_trail(o, tid, Vec::new());
                        let cm = tok(ed, TK::PUNCT, 0, b",", &[], &tr)?;
                        ed.push_child(nn, cm);
                    } else {
                        let cnl = ed.nl(nl)?;
                        let cm = tok(ed, TK::PUNCT, 0, b",", &[], &[cnl])?;
                        ed.push_child(nn, cm);
                    }
                }
                ed.insert_child(c, ins, ChildId::node(nn)?);
            } else {
                DelimitedFlow::insert_item(ed, c, ins, nn, true)?;
            }
            Ok(nn)
        })
    }

    fn delete(
        &self,
        tree: &mut CstTree,
        target: ChildId,
        policy: CommentPolicy,
    ) -> Result<DeleteOutcome, EE> {
        let tn = target.as_node().ok_or(EE::InvalidTarget)?;
        let del = match tree.kind_of(tn).ok_or(EE::InvalidTarget)? {
            SK_ATTR | SK_BLOCK | SK::MEMBER | SK::ITEM => tn,
            _ => {
                let p = tree.parent_of(tn);
                matches!(tree.kind_of(p), Some(SK_ATTR | SK::MEMBER | SK::ITEM))
                    .then_some(p)
                    .ok_or(EE::InvalidTarget)?
            }
        };
        let (ctr, idx) = (
            tree.parent_of(del),
            find_slot(tree, tree.parent_of(del), del)?,
        );
        let (ft, hoisted) = (
            tree.first_token(del),
            compute_hoisted_comment(tree, ctr, idx, del, policy),
        );
        let flow = matches!(tree.kind_of(ctr), Some(SK::OBJECT | SK::ARRAY));
        BatchEditor::run(tree, |ed| {
            if flow {
                DelimitedFlow::delete_item(ed, ctr, idx, policy)?;
            } else {
                apply_hoisted_comment(ed, hoisted.as_ref());
                ed.remove_child(ctr, idx);
            }
            Ok(())
        })?;
        Ok(DeleteOutcome {
            deleted_first_token: ft,
            hoisted,
        })
    }

    fn rename(&self, tree: &mut CstTree, target: ChildId, new_key: &str) -> Result<(), EE> {
        let nid = target.as_node().ok_or(EE::InvalidTarget)?;
        let owner = match tree.kind_of(nid) {
            Some(SK_ATTR | SK_BLOCK | SK::MEMBER) => nid,
            _ => {
                let p = tree.parent_of(nid);
                matches!(tree.kind_of(p), Some(SK_ATTR | SK::MEMBER))
                    .then_some(p)
                    .ok_or(EE::InvalidTarget)?
            }
        };
        let (parent, ok) = (tree.parent_of(owner), tree.kind_of(owner));
        if matches!(ok, Some(SK_ATTR | SK_BLOCK)) {
            if !is_hcl_ident(new_key) {
                return Err(EE::BadName);
            }
            let arity = (ok == Some(SK_BLOCK))
                .then(|| block_type_and_labels(tree, owner).map(|(_, l)| l.len()))
                .transpose()?;
            check_body_unique(tree, parent, new_key, arity, Some(owner))?;
            let (to, tid) = tree
                .first_token_with_owner(owner)
                .ok_or(EE::InvalidTarget)?;
            return BatchEditor::run(tree, |ed| {
                ed.replace_token_bytes_in(to, tid, new_key.as_bytes().to_vec());
                Ok(())
            });
        }
        check_obj_unique(tree, parent, new_key, Some(owner))?;
        let tid = tree.first_token(owner).ok_or(EE::InvalidTarget)?;
        let old = *tree.token(tid).ok_or(EE::InvalidTarget)?;
        let (nk, nf, b) = if old.token_kind() == TK::IDENT && is_hcl_ident(new_key) {
            (TK::IDENT, 0, new_key.as_bytes().to_vec())
        } else {
            let mut v = Vec::new();
            write_hcl_quoted_string(new_key.as_bytes(), false, true, &mut v);
            (TK::STRING, TF::DOUBLE_QUOTED, v)
        };
        BatchEditor::run(tree, |ed| {
            if nk == old.token_kind() && nf == old.flags {
                ed.replace_token_bytes_in(owner, tid, b);
            } else {
                let (l, t) = (
                    ed.tree().leading_trivia(tid).to_vec(),
                    ed.tree().trailing_trivia(tid).to_vec(),
                );
                let nt = tok(ed, nk, nf, &b, &l, &t)?;
                ed.replace_subtree(owner, 0, nt);
            }
            Ok(())
        })
    }
}

fwd!(
    fn tok(ed: &mut BatchEditor<'_>, k: TK, f: u8, b: &[u8], l: &[TriviaPiece], t: &[TriviaPiece]) -> Result<ChildId, EE> = Ok(ChildId::token(ed.alloc_synth_token(k, f, b, l, t)?)?);
    fn outer_trivia(t: &CstTree, n: NodeId) -> (Vec<TriviaPiece>, Vec<TriviaPiece>) = (t.first_token(n).map(|x| t.leading_trivia(x).to_vec()).unwrap_or_default(), t.last_token(n).map(|x| t.trailing_trivia(x).to_vec()).unwrap_or_default());
    fn nth_blk_seg(t: &CstTree, b: NodeId, i: usize) -> Option<NodeId> = t.children_of(b).iter().filter_map(|c| c.as_node().filter(|&n| t.kind_of(n) == Some(SK_BLOCK_SEG))).nth(i);
    fn find_slot(t: &CstTree, p: NodeId, c: NodeId) -> Result<usize, EE> = { let x = ChildId::node(c)?; t.children_of(p).iter().position(|&k| k == x).ok_or(EE::NotFound) };
    fn resolve_val(t: &CstTree, c: ChildId) -> Result<NodeId, EE> = { let n = c.as_node().ok_or(EE::InvalidTarget)?; match t.kind_of(n) { Some(SK::SCALAR | SK::ARRAY | SK::OBJECT | SK_HEREDOC | SK_EXPR) => Ok(n), Some(SK_ATTR) => attr_value_node(t, n).ok_or(EE::InvalidTarget), Some(SK::MEMBER | SK::ITEM) => member_value_node(t, n).ok_or(EE::InvalidTarget), _ => Err(EE::InvalidTarget) } };
    fn has_blank_before(t: &CstTree, a: NodeId) -> bool = t.first_token(a).is_some_and(|f| t.leading_trivia(f).iter().any(|p| p.kind() == TrK::Newline));
    fn slot_ends_nl(t: &CstTree, p: NodeId, s: usize) -> bool = t.children_of(p).get(s).copied().is_none_or(|c| c.as_token().or_else(|| c.as_node().and_then(|n| t.last_token(n))).is_some_and(|x| t.trailing_trivia(x).iter().any(|k| k.kind() == TrK::Newline)));
    fn fmt_obj_key(k: &str) -> (TK, u8, Vec<u8>) = if is_hcl_ident(k) { (TK::IDENT, 0, k.as_bytes().to_vec()) } else { let mut b = Vec::new(); write_hcl_quoted_string(k.as_bytes(), false, true, &mut b); (TK::STRING, TF::DOUBLE_QUOTED, b) };
    fn attr_eq_col(t: &CstTree, a: NodeId) -> usize = attr_name_token(t, a).map_or(0, |kt| t.token_bytes(kt).len() + t.trailing_trivia(kt).iter().filter(|p| p.kind().is_horizontal_ws()).map(|p| p.len() as usize).sum::<usize>());
);

macro_rules! blk { ($($i:item)*) => { $($i)* }; }
blk! {
    fn validate_raw(raw: &str) -> Result<SK, EE> {
        let mut probe = Vec::with_capacity(raw.len() + 7);
        probe.extend_from_slice(b"__k = ");
        probe.extend_from_slice(raw.as_bytes());
        probe.push(b'\n');
        let tree = parse_hcl_cst(SourceBuf::from_utf8(probe)?)?;
        let kids = tree.children_of(tree.root());
        if kids.len() != 2 { return Err(EE::SyntaxError); }
        let attr = kids[0].as_node().filter(|&n| tree.kind_of(n) == Some(SK_ATTR)).ok_or(EE::SyntaxError)?;
        let eof = kids[1].as_token().filter(|&t| tree.is_tok_kind(t, TK::EOF)).ok_or(EE::SyntaxError)?;
        if !tree.leading_trivia(eof).is_empty() { return Err(EE::SyntaxError); }
        let val = attr_value_node(&tree, attr).ok_or(EE::SyntaxError)?;
        if tree.last_token(val).is_some_and(|t| tree.trailing_trivia(t).iter().any(|p| p.kind() == TrK::LineComment)) {
            return Err(EE::SyntaxError);
        }
        Ok(if tree.kind_of(val) == Some(SK_HEREDOC) { SK_HEREDOC } else { SK_EXPR })
    }
    fn check_body_unique(tree: &CstTree, body: NodeId, name: &str, arity: Option<usize>, skip: Option<NodeId>) -> Result<(), EE> {
        for &c in tree.children_of(body) {
            let Some(n) = c.as_node().filter(|&x| Some(x) != skip) else { continue };
            match tree.kind_of(n) {
                Some(SK_ATTR) if attr_name_token(tree, n).is_some_and(|kt| tree.token_bytes(kt) == name.as_bytes()) => return Err(EE::BadName),
                Some(SK_BLOCK) if block_type_and_labels(tree, n).is_ok_and(|(bt, ls)| bt == name && arity != Some(ls.len())) => return Err(EE::BadName),
                _ => {}
            }
        }
        Ok(())
    }
    fn check_obj_unique(tree: &CstTree, obj: NodeId, key: &str, skip: Option<NodeId>) -> Result<(), EE> {
        for &c in tree.children_of(obj) {
            if let Some(m) = c.as_node().filter(|&n| Some(n) != skip && tree.kind_of(n) == Some(SK::MEMBER))
                && let Some(kt) = member_key_token(tree, m)
                && decode_hcl_key_cow(tree, kt)? == key { return Err(EE::BadName); }
        }
        Ok(())
    }
    fn raw_ends_hd(sk: SK, b: &[u8]) -> bool {
        sk == SK_HEREDOC
            || (sk == SK_EXPR
                && b.len() >= 5
                && !matches!(b[b.len() - 1], b'\n' | b')' | b']' | b'}' | b'"')
                && b.windows(2).any(|w| w == b"<<")
                && b.iter().rposition(|&c| c == b'\n').is_some_and(|nl| core::str::from_utf8(&b[nl + 1..]).is_ok_and(|s| is_hcl_ident(s.trim_matches([' ', '\t'])))))
    }
    fn node_ends_hd(tree: &CstTree, nid: NodeId) -> bool {
        let vn = match tree.kind_of(nid) {
            Some(SK_ATTR) => attr_value_node(tree, nid),
            Some(SK::MEMBER | SK::ITEM) => member_value_node(tree, nid),
            _ => Some(nid),
        };
        vn.and_then(|n| Some((tree.kind_of(n)?, tree.first_token(n)?)))
            .is_some_and(|(sk, tid)| raw_ends_hd(sk, tree.token_bytes(tid)))
    }
    fn next_live_token(tree: &CstTree, mut cur_parent: NodeId, tid: TokenId) -> Option<TokenId> {
        let mut cur = ChildId::token(tid).ok()?;
        loop {
            let kids = tree.children_of(cur_parent);
            let pos = kids.iter().position(|&c| c == cur)?;
            for &sib in &kids[pos + 1..] {
                if let Some(t) = sib.as_token() { return Some(t); }
                if let Some(n) = sib.as_node() && let Some(t) = tree.first_token(n) { return Some(t); }
            }
            let parent = tree.parent_of(cur_parent);
            if parent.is_none() || cur_parent == tree.root() { return None; }
            cur = ChildId::node(cur_parent).ok()?;
            cur_parent = parent;
        }
    }
    fn next_token_same_line(tree: &CstTree, owner: NodeId, tid: TokenId, trail: &[TriviaPiece]) -> bool {
        if trail.iter().any(|p| p.kind() == TrK::Newline) { return false; }
        let Some(nt) = next_live_token(tree, owner, tid) else { return false; };
        if tree.is_tok_kind(nt, TK::EOF) { return false; }
        for p in tree.leading_trivia(nt) {
            if p.kind() == TrK::Newline { return false; }
            if !p.kind().is_horizontal_ws() { return true; }
        }
        true
    }
    fn mutate_comment(tree: &mut CstTree, raw: NodeId, head: bool, text: Option<&str>) -> Result<(), EE> {
        if tree.kind_of(raw) == Some(SK_BLOCK_SEG) {
            return Err(EE::InvalidTarget);
        }
        let nid = match tree.kind_of(raw) {
            Some(SK::SCALAR | SK::ARRAY | SK::OBJECT | SK_HEREDOC | SK_EXPR) if matches!(tree.kind_of(tree.parent_of(raw)), Some(SK_ATTR | SK::MEMBER | SK::ITEM)) => tree.parent_of(raw),
            _ => raw,
        };
        let nl = detect_newline_style(tree, tree.root());
        if head {
            let (o, tid) = tree.first_token_with_owner(nid).ok_or(EE::InvalidTarget)?;
            let (ind, old) = (leading_indent_bytes(tree, nid), tree.leading_trivia(tid).to_vec());
            let det = classify_item_leading(&old).detached_end;
            return BatchEditor::run(tree, |ed| {
                let mut out = old[..det].to_vec();
                if let Some(t) = text { CommentEditor::push_comment_lines(ed, CommentStyle::HASH_LINE, t, &ind, false, nl, &mut out)?; }
                push_indent_trivia(ed, &ind, &mut out)?;
                ed.set_lead(o, tid, out);
                Ok(())
            });
        }
        if text.is_some() && node_ends_hd(tree, nid) { return Err(EE::LayoutConflict); }
        if text.is_some_and(|t| t.contains(['\n', '\r'])) { return Err(EE::UnspellableValue); }
        let (o, tid) = tree.last_token_with_owner(nid).ok_or(EE::InvalidTarget)?;
        let old = tree.trailing_trivia(tid).to_vec();
        if text.is_some() && next_token_same_line(tree, o, tid, &old) {
            return Err(EE::LayoutConflict);
        }
        let sp = classify_inline_trailing(&old);
        let had_lc = sp.inline_comment_start.is_some_and(|i| old[i].kind() == TrK::LineComment);
        BatchEditor::run(tree, |ed| {
            let mut tr = Vec::new();
            if let Some(t) = text {
                tr.extend([ed.sp()?, CommentEditor::make_piece(ed, CommentStyle::HASH_LINE, t, false)?]);
                tr.extend_from_slice(&old[sp.first_newline..]);
            } else {
                tr.extend_from_slice(&old[sp.first_newline..]);
                if had_lc && tr.is_empty() { tr.push(ed.nl(nl)?); }
            }
            ed.set_trail(o, tid, tr);
            Ok(())
        })
    }
    fn block_hdr_info(tree: &CstTree, blk: NodeId, want: usize) -> (Option<TokenId>, usize) {
        let (mut found, mut count) = (None, 0usize);
        for &c in tree.children_of(blk) {
            let tok = if let Some(seg) = c.as_node().filter(|&n| tree.kind_of(n) == Some(SK_BLOCK_SEG)) { tree.first_token(seg) }
            else if let Some(t) = c.as_token() { if tree.is_tok_kind(t, TK::PUNCT) && tree.token_bytes(t) == b"{" { break; } Some(t) }
            else { break; };
            if let Some(t) = tok { if count == want { found = Some(t); } count += 1; }
        }
        (found, count.saturating_sub(1))
    }
    fn resolve_step_ro(tree: &CstTree, cur: NodeId, step: EditStep<'_>) -> Result<NodeId, EE> {
        match (tree.kind_of(cur).ok_or(EE::InvalidTarget)?, step) {
            (SK::ROOT | SK_BLOCK, EditStep::Key(k)) => {
                for &c in tree.children_of(cur) {
                    if let Some(a) = c.as_node().filter(|&n| tree.kind_of(n) == Some(SK_ATTR))
                        && attr_name_token(tree, a).is_some_and(|kt| tree.token_bytes(kt) == k.as_bytes())
                    { return attr_value_node(tree, a).ok_or(EE::InvalidTarget); }
                }
                for &c in tree.children_of(cur) {
                    if let Some(b) = c.as_node().filter(|&n| tree.kind_of(n) == Some(SK_BLOCK))
                        && let (Some(bt), nlbl) = block_hdr_info(tree, b, 0) && tree.token_bytes(bt) == k.as_bytes()
                    { return if nlbl == 0 { Ok(b) } else { nth_blk_seg(tree, b, 0).ok_or(EE::InvalidTarget) }; }
                }
                Err(EE::NotFound)
            }
            (SK_BLOCK_SEG, EditStep::Key(k)) => {
                let (seg, anc) = (tree.node(cur).ok_or(EE::InvalidTarget)?.meta as usize, tree.parent_of(cur));
                let wbt = tree.token_bytes(block_hdr_info(tree, anc, 0).0.ok_or(EE::InvalidTarget)?);
                let albls: Vec<_> = (0..seg).map(|i| decode_hcl_key_cow(tree, block_hdr_info(tree, anc, i + 1).0.ok_or(EE::InvalidTarget)?)).collect::<Result<_, _>>()?;
                for &c in tree.children_of(tree.parent_of(anc)) {
                    let Some(b) = c.as_node().filter(|&n| tree.kind_of(n) == Some(SK_BLOCK)) else { continue };
                    let (Some(st), nlbl) = block_hdr_info(tree, b, seg + 1) else { continue };
                    if decode_hcl_key_cow(tree, st).ok().as_deref() == Some(k)
                        && block_hdr_info(tree, b, 0).0.map(|t| tree.token_bytes(t)) == Some(wbt)
                        && albls.iter().enumerate().all(|(i, w)| block_hdr_info(tree, b, i + 1).0.and_then(|t| decode_hcl_key_cow(tree, t).ok()).as_deref() == Some(w.as_ref()))
                    { return if seg + 1 == nlbl { Ok(b) } else { nth_blk_seg(tree, b, seg + 1).ok_or(EE::InvalidTarget) }; }
                }
                Err(EE::NotFound)
            }
            (SK_BLOCK, EditStep::Index(i)) => {
                let sig = block_type_and_labels(tree, cur)?;
                tree.children_of(tree.parent_of(cur)).iter()
                    .filter_map(|c| c.as_node().filter(|&n| tree.kind_of(n) == Some(SK_BLOCK)))
                    .filter(|&b| block_type_and_labels(tree, b).ok().as_ref() == Some(&sig)).nth(i).ok_or(EE::NotFound)
            }
            (SK::OBJECT, EditStep::Key(k)) => {
                for &c in tree.children_of(cur) {
                    if let Some(m) = c.as_node().filter(|&n| tree.kind_of(n) == Some(SK::MEMBER))
                        && let Some(kt) = member_key_token(tree, m) && decode_hcl_key_cow(tree, kt)? == k
                    { return member_value_node(tree, m).ok_or(EE::InvalidTarget); }
                }
                Err(EE::NotFound)
            }
            (SK::ARRAY, EditStep::Index(i)) => {
                let ci = DelimitedFlow::nth_item_index(tree, cur, i).ok_or(EE::NotFound)?;
                member_value_node(tree, tree.child_node(cur, ci).ok_or(EE::InvalidTarget)?).ok_or(EE::InvalidTarget)
            }
            _ => Err(EE::NotFound),
        }
    }
    fn resolve_pos(slots: &[usize], first: usize, end: usize, pos: Position, tree: &CstTree, ctr: NodeId) -> Result<usize, EE> {
        match pos {
            Position::First => Ok(first),
            Position::Last => Ok(end),
            Position::At(i) if i < slots.len() => Ok(slots[i]),
            Position::At(i) if i == slots.len() => Ok(end),
            Position::At(_) => Err(EE::NotFound),
            Position::Before(a) | Position::After(a) => Ok(find_slot(tree, ctr, a.as_node().ok_or(EE::InvalidTarget)?)? + usize::from(matches!(pos, Position::After(_)))),
        }
    }
    fn detect_body_indent(tree: &CstTree, body: NodeId) -> Vec<u8> {
        if let Some(n) = tree.children_of(body).iter().rev().find_map(|c| c.as_node().filter(|&n| matches!(tree.kind_of(n), Some(SK_ATTR | SK_BLOCK)))) {
            return leading_indent_bytes(tree, n);
        }
        if tree.kind_of(body) == Some(SK_BLOCK) { let mut b = leading_indent_bytes(tree, body); b.extend_from_slice(b"  "); return b; }
        Vec::new()
    }
    fn adj_attr_group(tree: &CstTree, body: NodeId, ins: usize) -> Vec<NodeId> {
        let (kids, mut g) = (tree.children_of(body), Vec::new());
        for &c in kids[..ins].iter().rev() {
            let Some(n) = c.as_node().filter(|&n| tree.kind_of(n) == Some(SK_ATTR)) else { break };
            g.push(n);
            if has_blank_before(tree, n) { break; }
        }
        g.reverse();
        for &c in kids.get(ins..).unwrap_or(&[]) {
            let Some(n) = c.as_node().filter(|&n| tree.kind_of(n) == Some(SK_ATTR)) else { break };
            if has_blank_before(tree, n) { break; }
            g.push(n);
        }
        g
    }
    fn realign_group(tree: &mut CstTree, body: NodeId, anchor: NodeId) -> Result<(), EE> {
        let (slot, kids) = (find_slot(tree, body, anchor)?, tree.children_of(body));
        let (mut lo, mut hi) = (slot, slot + 1);
        while lo > 0 && kids[lo - 1].as_node().is_some_and(|n| tree.kind_of(n) == Some(SK_ATTR)) && !has_blank_before(tree, kids[lo].as_node().unwrap_or(anchor)) { lo -= 1; }
        while hi < kids.len() && kids[hi].as_node().is_some_and(|n| tree.kind_of(n) == Some(SK_ATTR)) && !has_blank_before(tree, kids[hi].as_node().unwrap_or(anchor)) { hi += 1; }
        let attrs: Vec<_> = kids[lo..hi].iter().filter_map(|c| c.as_node()).collect();
        let max_k = attrs.iter().filter_map(|&a| attr_name_token(tree, a).map(|t| tree.token_bytes(t).len())).max().unwrap_or(0);
        if max_k == 0 { return Ok(()); }
        BatchEditor::run(tree, |ed| {
            for a in attrs {
                let Some(kt) = attr_name_token(ed.tree(), a) else { continue };
                let (ex, kl) = (ed.tree().trailing_trivia(kt).to_vec(), ed.tree().token_bytes(kt).len());
                if let Some(cm) = ex.iter().rposition(|p| p.kind().is_comment()) {
                    let mut kept = ex[..=cm].to_vec();
                    let used = kl + kept.iter().map(|p| p.len() as usize).sum::<usize>();
                    kept.push(ed.make_synth_trivia(TrK::Space, &vec![b' '; (max_k + 1).saturating_sub(used).max(1)])?);
                    ed.set_trail(a, kt, kept);
                } else {
                    let sp = ed.make_synth_trivia(TrK::Space, &vec![b' '; max_k - kl + 1])?;
                    ed.set_trail(a, kt, vec![sp]);
                }
            }
            Ok(())
        })
    }
    fn ensure_slot_nl(ed: &mut BatchEditor<'_>, p: NodeId, s: usize, nl: &[u8]) -> Result<(), EE> {
        if let Some(c) = ed.tree().children_of(p).get(s).copied()
            && let Some((o, t)) = c.as_token().map(|t| (p, t)).or_else(|| c.as_node().and_then(|n| ed.tree().last_token_with_owner(n)))
        {
            let mut tr = ed.tree().trailing_trivia(t).to_vec();
            tr.push(ed.nl(nl)?);
            ed.set_trail(o, t, tr);
        }
        Ok(())
    }
    fn build_val(ed: &mut BatchEditor<'_>, v: &ValueSpec, l: &[TriviaPiece], t: &[TriviaPiece], d: usize) -> Result<NodeId, EE> {
        if d > 256 { return Err(EE::Limit(CstLimitError::NodeLimitExceeded)); }
        match v {
            ValueSpec::Null | ValueSpec::Bool(_) | ValueSpec::Int(_) | ValueSpec::Float(_) | ValueSpec::String(_) => {
                let (tk, tf, b) = format_hcl_scalar(v)?;
                let x = tok(ed, tk, tf, &b, l, t)?;
                Ok(ed.alloc_synth_node(SK::SCALAR, 0, 0, &[x])?)
            }
            ValueSpec::Raw(r) => {
                let sk = validate_raw(r)?;
                let mut tr = t.to_vec();
                if sk == SK_HEREDOC && !tr.iter().any(|p| p.kind() == TrK::Newline) {
                    tr.insert(0, ed.nl(b"\n")?);
                }
                let x = tok(ed, TK::SCALAR, 0, r.as_bytes(), l, &tr)?;
                Ok(ed.alloc_synth_node(sk, 0, 0, &[x])?)
            }
            ValueSpec::Array(it) => {
                let mut kids = vec![tok(ed, TK::PUNCT, 0, b"[", l, &[])?];
                for (i, x) in it.iter().enumerate() {
                    let mut ik = vec![ChildId::node(build_val(ed, x, &[], &[], d + 1)?)?];
                    if i + 1 < it.len() { let s = ed.sp()?; ik.push(tok(ed, TK::PUNCT, 0, b",", &[], &[s])?); }
                    kids.push(ChildId::node(ed.alloc_synth_node(SK::ITEM, NF::FLOW, 0, &ik)?)?);
                }
                kids.push(tok(ed, TK::PUNCT, 0, b"]", &[], t)?);
                Ok(ed.alloc_synth_node(SK::ARRAY, NF::FLOW, 0, &kids)?)
            }
            ValueSpec::Object(ms) => {
                let otr = if ms.is_empty() { Vec::new() } else { vec![ed.sp()?] };
                let mut kids = vec![tok(ed, TK::PUNCT, 0, b"{", l, &otr)?];
                for (i, (k, x)) in ms.iter().enumerate() {
                    let ((ktk, ktf, kb), s1, s2) = (fmt_obj_key(k), ed.sp()?, ed.sp()?);
                    let (kt, eq, vn) = (tok(ed, ktk, ktf, &kb, &[], &[s1])?, tok(ed, TK::PUNCT, 0, b"=", &[], &[s2])?, build_val(ed, x, &[], &[], d + 1)?);
                    let mut mk = vec![kt, eq, ChildId::node(vn)?];
                    if i + 1 < ms.len() { let s3 = ed.sp()?; mk.push(tok(ed, TK::PUNCT, 0, b",", &[], &[s3])?); }
                    kids.push(ChildId::node(ed.alloc_synth_node(SK::MEMBER, NF::FLOW, 0, &mk)?)?);
                }
                let cld = if ms.is_empty() { Vec::new() } else { vec![ed.sp()?] };
                kids.push(tok(ed, TK::PUNCT, 0, b"}", &cld, t)?);
                Ok(ed.alloc_synth_node(SK::OBJECT, NF::FLOW, 0, &kids)?)
            }
        }
    }
}
