//! HCL2 byte-preserving CST edit driver (`CstEditDriver`) with heredoc preservation,
//! line-comment newline equivalence, and scoped `=` alignment policies (`no_std + alloc`,
//! `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::model::TreeTape;
use crate::model::cst::driver::{
    CstEditDriver, DeleteOutcome, EditStep, FactEdit, FactSelector, InsertSpec, Position, ValueSpec,
};
use crate::model::cst::editor::{BatchEditor, TapeProvenance};
use crate::model::cst::helpers::{
    apply_hoisted_comment, compute_hoisted_comment, push_indent_trivia,
};
use crate::model::cst::layout::{DelimitedFlow, EditError};
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{
    ChildId, CstTree, NodeId, TriviaKind as TrK, TriviaPiece, node_flags as NF, token_flags as TF,
};
use crate::model::cst::trivia::{
    CommentPolicy, classify_inline_trailing, classify_item_leading, detect_indent,
    detect_newline_style, is_multiline_interior, leading_indent_bytes,
};
use crate::model::cst::{SyntaxKind as SK, TokenKind as TK};
use crate::model::facts::TreeFacts;

use super::parse::{parse_hcl_cst, validate};
use super::project::{
    attr_name_token, attr_value_node, block_type_and_labels, member_key_token, member_value_node,
    project_hcl_tape,
};
use super::scalar::{decode_hcl_string, format_hcl_scalar, is_hcl_ident, write_hcl_quoted_string};
use super::{SK_ATTR, SK_BLOCK, SK_EXPR, SK_HEREDOC};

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

    /// Parses `src` into a lossless HCL2 [`CstTree`].
    pub fn parse_tree(self, src: SourceBuf) -> Result<CstTree, EditError> {
        parse_hcl_cst(src)
    }

    /// Projects `tree` into a [`TreeTape`], optional [`TreeFacts`], and [`TapeProvenance`].
    pub fn project<'t>(
        self,
        tree: &'t CstTree,
    ) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EditError> {
        project_hcl_tape(tree)
    }

    /// Resolves a logical path (`&[EditStep]`) across HCL2 blocks, attributes, objects, and tuples.
    pub fn resolve_path(self, tree: &CstTree, path: &[EditStep<'_>]) -> Result<NodeId, EditError> {
        let (mut cur, mut idx) = (tree.root(), 0);
        while idx < path.len() {
            if matches!(tree.kind_of(cur), Some(SK::ROOT | SK_BLOCK)) {
                let (next, consumed) = resolve_in_body(tree, cur, &path[idx..])?;
                cur = next;
                idx += consumed;
            } else {
                cur = resolve_step_in_flow(tree, cur, path[idx])?;
                idx += 1;
            }
        }
        Ok(cur)
    }

    /// Replaces the value at `path` with `value`, preserving untargeted bytes, heredocs, and comments.
    pub fn set_path(
        self,
        tree: &mut CstTree,
        path: &[EditStep<'_>],
        value: ValueSpec,
    ) -> Result<(), EditError> {
        let target = self.resolve_path(tree, path)?;
        self.set(tree, ChildId::node(target)?, value)
    }

    /// Inserts an attribute, object member, or tuple item into `container_path`.
    pub fn insert_at(
        self,
        tree: &mut CstTree,
        container_path: &[EditStep<'_>],
        pos: Position,
        spec: InsertSpec,
    ) -> Result<NodeId, EditError> {
        let container = self.resolve_path(tree, container_path)?;
        self.insert(tree, ChildId::node(container)?, pos, spec)
    }

    /// Deletes the attribute, block, object member, or tuple item at `path`.
    pub fn delete_path(
        self,
        tree: &mut CstTree,
        path: &[EditStep<'_>],
        policy: CommentPolicy,
    ) -> Result<(), EditError> {
        let target = self.resolve_path(tree, path)?;
        let _ = self.delete(tree, ChildId::node(target)?, policy)?;
        Ok(())
    }

    /// Renames the attribute key, object member key, or block type at `path`.
    pub fn rename_path(
        self,
        tree: &mut CstTree,
        path: &[EditStep<'_>],
        new_key: &str,
    ) -> Result<(), EditError> {
        let target = self.resolve_path(tree, path)?;
        self.rename(tree, ChildId::node(target)?, new_key)
    }

    /// Sets a comment fact on `path`.
    pub fn set_fact_at(
        self,
        tree: &mut CstTree,
        path: &[EditStep<'_>],
        fact: FactEdit,
    ) -> Result<(), EditError> {
        let target = self.resolve_path(tree, path)?;
        self.set_fact(tree, ChildId::node(target)?, fact)
    }

    /// Deletes a comment fact from `path` (preserving line-comment newline equivalence).
    pub fn delete_fact_at(
        self,
        tree: &mut CstTree,
        path: &[EditStep<'_>],
        selector: FactSelector,
    ) -> Result<(), EditError> {
        let target = self.resolve_path(tree, path)?;
        self.delete_fact(tree, ChildId::node(target)?, selector)
    }
}

impl CstEditDriver for HclCstAdapter {
    fn parse(&self, src: SourceBuf) -> Result<CstTree, EditError> {
        parse_hcl_cst(src)
    }
    fn validate_bytes(&self, bytes: &[u8]) -> Result<(), EditError> {
        validate(bytes)
    }
    fn project_tape<'t>(
        &self,
        tree: &'t CstTree,
    ) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EditError> {
        project_hcl_tape(tree)
    }
    fn root_value_node(&self, tree: &CstTree) -> Option<NodeId> {
        Some(tree.root())
    }
    fn resolve_step(
        &self,
        tree: &mut CstTree,
        cur: NodeId,
        step: EditStep<'_>,
    ) -> Result<NodeId, EditError> {
        match tree.kind_of(cur) {
            Some(SK::ROOT | SK_BLOCK) => resolve_in_body(tree, cur, &[step]).map(|(n, _)| n),
            _ => resolve_step_in_flow(tree, cur, step),
        }
    }

    fn set(&self, tree: &mut CstTree, target: ChildId, value: ValueSpec) -> Result<(), EditError> {
        let val_nid = resolve_hcl_value_node(tree, target)?;
        if let ValueSpec::Raw(raw) = value {
            return self.replace_raw(tree, ChildId::node(val_nid)?, &raw);
        }
        let parent = tree.parent_of(val_nid);
        let slot = find_child_slot(tree, parent, val_nid)?;
        let (lead, trail) = outer_trivia(tree, val_nid);
        BatchEditor::run(tree, |ed| {
            let nv = build_hcl_value(ed, &value, &lead, &trail)?;
            ed.replace_subtree(parent, slot, ChildId::node(nv)?);
            Ok(())
        })
    }

    fn replace_raw(&self, tree: &mut CstTree, target: ChildId, raw: &str) -> Result<(), EditError> {
        let val_nid = resolve_hcl_value_node(tree, target)?;
        let mut probe = Vec::with_capacity(raw.len() + 7);
        probe.extend_from_slice(b"__k = ");
        probe.extend_from_slice(raw.as_bytes());
        probe.push(b'\n');
        let _ = parse_hcl_cst(SourceBuf::from_utf8(probe)?)?;
        let parent = tree.parent_of(val_nid);
        let slot = find_child_slot(tree, parent, val_nid)?;
        let (lead, trail) = outer_trivia(tree, val_nid);
        BatchEditor::run(tree, |ed| {
            let tok = synth_tok(ed, TK::SCALAR, 0, raw.as_bytes(), &lead, &trail)?;
            let node = ed.alloc_synth_node(SK_EXPR, 0, 0, &[tok])?;
            ed.replace_subtree(parent, slot, ChildId::node(node)?);
            Ok(())
        })
    }

    fn insert(
        &self,
        tree: &mut CstTree,
        container: ChildId,
        pos: Position,
        spec: InsertSpec,
    ) -> Result<NodeId, EditError> {
        let c_nid = container.as_node().ok_or(EditError::InvalidTarget)?;
        let ckind = tree.kind_of(c_nid).ok_or(EditError::InvalidTarget)?;
        let nl = detect_newline_style(tree, tree.root());
        match ckind {
            SK::ROOT | SK_BLOCK => {
                let InsertSpec::Member { key, value } = spec else {
                    return Err(EditError::InvalidTarget);
                };
                if !is_hcl_ident(&key) {
                    return Err(EditError::BadName);
                }
                let kids = tree.children_of(c_nid);
                let slots: Vec<usize> = kids
                    .iter()
                    .enumerate()
                    .filter_map(|(i, c)| {
                        c.as_node()
                            .filter(|&n| matches!(tree.kind_of(n), Some(SK_ATTR | SK_BLOCK)))
                            .map(|_| i)
                    })
                    .collect();
                let first_slot = if ckind == SK::ROOT {
                    0
                } else {
                    kids.iter()
                        .position(|c| c.as_token().is_some_and(|t| tree.token_bytes(t) == b"{"))
                        .map_or(0, |p| p + 1)
                };
                let insert_idx = resolve_pos(
                    &slots,
                    first_slot,
                    kids.len().saturating_sub(1),
                    pos,
                    tree,
                    c_nid,
                )?;
                let indent = detect_body_indent(tree, c_nid);
                let target_col = collect_adjacent_attr_group(tree, c_nid, insert_idx)
                    .iter()
                    .map(|&a| attr_eq_offset(tree, a))
                    .max()
                    .unwrap_or(0);
                let pre_eq = if target_col > key.len() {
                    target_col - key.len()
                } else {
                    1
                };
                let prev_needs_nl =
                    insert_idx > 0 && !slot_ends_with_nl(tree, c_nid, insert_idx - 1);
                let new_attr = BatchEditor::run(tree, |ed| {
                    if prev_needs_nl {
                        ensure_slot_trailing_nl(ed, c_nid, insert_idx - 1, nl)?;
                    }
                    let mut lead = Vec::new();
                    push_indent_trivia(ed, &indent, &mut lead)?;
                    let pad = vec![b' '; pre_eq];
                    let pad_p = ed.make_synth_trivia(TrK::Space, &pad)?;
                    let ktok = synth_tok(ed, TK::IDENT, 0, key.as_bytes(), &lead, &[pad_p])?;
                    let sp = ed.sp()?;
                    let eq = synth_punct(ed, b"=", &[], &[sp])?;
                    let vtr = vec![ed.nl(nl)?];
                    let vn = build_hcl_value(ed, &value, &[], &vtr)?;
                    let attr =
                        ed.alloc_synth_node(SK_ATTR, 0, 0, &[ktok, eq, ChildId::node(vn)?])?;
                    ed.insert_child(c_nid, insert_idx, ChildId::node(attr)?);
                    Ok(attr)
                })?;
                if self.alignment == HclAlignmentPolicy::CanonicalGroupFmt {
                    realign_attr_group(tree, c_nid, new_attr)?;
                }
                Ok(new_attr)
            }
            SK::OBJECT | SK::ARRAY => {
                let multiline = is_multiline_interior(tree, c_nid);
                let indent = if multiline {
                    detect_indent(tree, c_nid).unwrap_or_else(|| {
                        let mut b = leading_indent_bytes(tree, c_nid);
                        b.extend_from_slice(b"  ");
                        b
                    })
                } else {
                    Vec::new()
                };
                let slots = DelimitedFlow::item_indices(tree, c_nid);
                let insert_idx = resolve_pos(
                    &slots,
                    1,
                    tree.children_of(c_nid).len().saturating_sub(1),
                    pos,
                    tree,
                    c_nid,
                )?;
                BatchEditor::run(tree, |ed| {
                    let (mut lead, mut trail) = (Vec::new(), Vec::new());
                    if multiline {
                        push_indent_trivia(ed, &indent, &mut lead)?;
                        trail.push(ed.nl(nl)?);
                    }
                    let new_node = match (ckind, spec) {
                        (SK::OBJECT, InsertSpec::Member { key, value }) => {
                            let (ktk, ktf, kbytes) = format_obj_key(&key);
                            let (sp1, sp2) = (ed.sp()?, ed.sp()?);
                            let kt = synth_tok(ed, ktk, ktf, &kbytes, &lead, &[sp1])?;
                            let eq = synth_punct(ed, b"=", &[], &[sp2])?;
                            let vn = build_hcl_value(ed, &value, &[], &trail)?;
                            ed.alloc_synth_node(
                                SK::MEMBER,
                                NF::FLOW,
                                0,
                                &[kt, eq, ChildId::node(vn)?],
                            )?
                        }
                        (SK::ARRAY, InsertSpec::Item(value)) => {
                            let vn = build_hcl_value(ed, &value, &lead, &trail)?;
                            ed.alloc_synth_node(SK::ITEM, NF::FLOW, 0, &[ChildId::node(vn)?])?
                        }
                        _ => return Err(EditError::InvalidTarget),
                    };
                    DelimitedFlow::insert_item(ed, c_nid, insert_idx, new_node, true)?;
                    Ok(new_node)
                })
            }
            _ => Err(EditError::InvalidTarget),
        }
    }

    fn delete(
        &self,
        tree: &mut CstTree,
        target: ChildId,
        policy: CommentPolicy,
    ) -> Result<DeleteOutcome, EditError> {
        let target_nid = target.as_node().ok_or(EditError::InvalidTarget)?;
        let kind = tree.kind_of(target_nid).ok_or(EditError::InvalidTarget)?;
        let del_nid = if matches!(kind, SK_ATTR | SK_BLOCK | SK::MEMBER | SK::ITEM) {
            target_nid
        } else {
            let p = tree.parent_of(target_nid);
            matches!(tree.kind_of(p), Some(SK_ATTR | SK::MEMBER | SK::ITEM))
                .then_some(p)
                .ok_or(EditError::InvalidTarget)?
        };
        let container = tree.parent_of(del_nid);
        let child_idx = find_child_slot(tree, container, del_nid)?;
        let deleted_first_token = tree.first_token(del_nid);
        let hoisted = compute_hoisted_comment(tree, container, child_idx, del_nid, policy);
        let ckind = tree.kind_of(container).ok_or(EditError::InvalidTarget)?;
        BatchEditor::run(tree, |ed| {
            if matches!(ckind, SK::OBJECT | SK::ARRAY) {
                DelimitedFlow::delete_item(ed, container, child_idx, policy)?;
            } else {
                apply_hoisted_comment(ed, hoisted.as_ref());
                ed.remove_child(container, child_idx);
            }
            Ok(())
        })?;
        Ok(DeleteOutcome {
            deleted_first_token,
            hoisted,
        })
    }

    fn rename(&self, tree: &mut CstTree, target: ChildId, new_key: &str) -> Result<(), EditError> {
        let nid = target.as_node().ok_or(EditError::InvalidTarget)?;
        let owner = match tree.kind_of(nid) {
            Some(SK_ATTR | SK_BLOCK | SK::MEMBER) => nid,
            _ => {
                let p = tree.parent_of(nid);
                matches!(tree.kind_of(p), Some(SK_ATTR | SK::MEMBER))
                    .then_some(p)
                    .ok_or(EditError::InvalidTarget)?
            }
        };
        let tid = tree.first_token(owner).ok_or(EditError::InvalidTarget)?;
        if matches!(tree.kind_of(owner), Some(SK_ATTR | SK_BLOCK)) {
            if !is_hcl_ident(new_key) {
                return Err(EditError::BadName);
            }
            return BatchEditor::run(tree, |ed| {
                ed.replace_token_bytes_in(owner, tid, new_key.as_bytes().to_vec());
                Ok(())
            });
        }
        let old = *tree.token(tid).ok_or(EditError::InvalidTarget)?;
        let (nk, nf, bytes) = if old.token_kind() == TK::IDENT && is_hcl_ident(new_key) {
            (TK::IDENT, 0, new_key.as_bytes().to_vec())
        } else {
            let mut b = Vec::new();
            write_hcl_quoted_string(new_key.as_bytes(), false, true, &mut b);
            (TK::STRING, TF::DOUBLE_QUOTED, b)
        };
        BatchEditor::run(tree, |ed| {
            if nk == old.token_kind() && nf == old.flags {
                ed.replace_token_bytes_in(owner, tid, bytes);
            } else {
                let (l, t) = (
                    ed.tree().leading_trivia(tid).to_vec(),
                    ed.tree().trailing_trivia(tid).to_vec(),
                );
                let nt = synth_tok(ed, nk, nf, &bytes, &l, &t)?;
                ed.replace_subtree(owner, 0, nt);
            }
            Ok(())
        })
    }

    fn reorder(
        &self,
        tree: &mut CstTree,
        container: ChildId,
        new_order: &[usize],
    ) -> Result<(), EditError> {
        let c_nid = container.as_node().ok_or(EditError::InvalidTarget)?;
        match tree.kind_of(c_nid) {
            Some(SK::OBJECT | SK::ARRAY) => BatchEditor::run(tree, |ed| {
                DelimitedFlow::reorder_items(ed, c_nid, new_order)
            }),
            _ => Err(EditError::InvalidTarget),
        }
    }

    fn move_node(
        &self,
        _: &mut CstTree,
        _: ChildId,
        _: ChildId,
        _: Position,
        _: CommentPolicy,
    ) -> Result<DeleteOutcome, EditError> {
        Err(EditError::LayoutConflict)
    }

    fn set_fact(
        &self,
        tree: &mut CstTree,
        target: ChildId,
        fact: FactEdit,
    ) -> Result<(), EditError> {
        let nid = target.as_node().ok_or(EditError::InvalidTarget)?;
        match fact {
            FactEdit::HeadComment(text) => mutate_hcl_comment(tree, nid, true, Some(&text)),
            FactEdit::InlineComment(text) => mutate_hcl_comment(tree, nid, false, Some(&text)),
            _ => Err(EditError::UnspellableValue),
        }
    }

    fn delete_fact(
        &self,
        tree: &mut CstTree,
        target: ChildId,
        selector: FactSelector,
    ) -> Result<(), EditError> {
        let nid = target.as_node().ok_or(EditError::InvalidTarget)?;
        match selector {
            FactSelector::HeadComment => mutate_hcl_comment(tree, nid, true, None),
            FactSelector::InlineComment => mutate_hcl_comment(tree, nid, false, None),
            _ => Err(EditError::InvalidTarget),
        }
    }

    fn flow_to_block(
        &self,
        _: &mut CstTree,
        _: ChildId,
        _: usize,
        _: bool,
    ) -> Result<(), EditError> {
        Ok(())
    }
    fn block_to_flow(&self, _: &mut CstTree, _: ChildId) -> Result<(), EditError> {
        Ok(())
    }
    fn reflow_root(&self, _: &mut CstTree, _: usize, _: bool) -> Result<(), EditError> {
        Ok(())
    }
}

#[inline]
fn synth_tok(
    ed: &mut BatchEditor<'_>,
    k: TK,
    f: u8,
    b: &[u8],
    l: &[TriviaPiece],
    t: &[TriviaPiece],
) -> Result<ChildId, EditError> {
    Ok(ChildId::token(ed.alloc_synth_token(k, f, b, l, t)?)?)
}

fn mutate_hcl_comment(
    tree: &mut CstTree,
    nid: NodeId,
    is_head: bool,
    text: Option<&str>,
) -> Result<(), EditError> {
    let nl = detect_newline_style(tree, tree.root());
    if is_head {
        let (owner, tid) = tree
            .first_token_with_owner(nid)
            .ok_or(EditError::InvalidTarget)?;
        let ind = leading_indent_bytes(tree, nid);
        let old = tree.leading_trivia(tid).to_vec();
        let split = classify_item_leading(&old);
        return BatchEditor::run(tree, |ed| {
            let mut out = old[..split.detached_end].to_vec();
            if let Some(t) = text {
                for line in t.split('\n') {
                    let line = line.strip_suffix('\r').unwrap_or(line);
                    push_indent_trivia(ed, &ind, &mut out)?;
                    let c = if line.is_empty() {
                        alloc::string::String::from("#")
                    } else {
                        alloc::format!("# {line}")
                    };
                    out.push(ed.make_synth_trivia(TrK::LineComment, c.as_bytes())?);
                    out.push(ed.nl(nl)?);
                }
            }
            push_indent_trivia(ed, &ind, &mut out)?;
            ed.set_lead(owner, tid, out);
            Ok(())
        });
    }
    if text.is_some_and(|t| t.contains(['\n', '\r'])) {
        return Err(EditError::UnspellableValue);
    }
    let (owner, tid) = tree
        .last_token_with_owner(nid)
        .ok_or(EditError::InvalidTarget)?;
    let old = tree.trailing_trivia(tid).to_vec();
    let sp = classify_inline_trailing(&old);
    let had_lc = sp
        .inline_comment_start
        .is_some_and(|i| old[i].kind() == TrK::LineComment);
    BatchEditor::run(tree, |ed| {
        let mut tr = Vec::new();
        if let Some(t) = text {
            let c = if t.is_empty() {
                alloc::string::String::from("#")
            } else {
                alloc::format!("# {t}")
            };
            tr.push(ed.sp()?);
            tr.push(ed.make_synth_trivia(TrK::LineComment, c.as_bytes())?);
            tr.extend_from_slice(&old[sp.first_newline..]);
        } else {
            tr.extend_from_slice(&old[sp.first_newline..]);
            if had_lc && tr.is_empty() {
                tr.push(ed.nl(nl)?);
            }
        }
        ed.set_trail(owner, tid, tr);
        Ok(())
    })
}
#[inline]
fn synth_punct(
    ed: &mut BatchEditor<'_>,
    b: &[u8],
    l: &[TriviaPiece],
    t: &[TriviaPiece],
) -> Result<ChildId, EditError> {
    synth_tok(ed, TK::PUNCT, 0, b, l, t)
}
fn outer_trivia(tree: &CstTree, nid: NodeId) -> (Vec<TriviaPiece>, Vec<TriviaPiece>) {
    (
        tree.first_token(nid)
            .map(|t| tree.leading_trivia(t).to_vec())
            .unwrap_or_default(),
        tree.last_token(nid)
            .map(|t| tree.trailing_trivia(t).to_vec())
            .unwrap_or_default(),
    )
}
fn format_obj_key(k: &str) -> (TK, u8, Vec<u8>) {
    if is_hcl_ident(k) {
        (TK::IDENT, 0, k.as_bytes().to_vec())
    } else {
        let mut b = Vec::new();
        write_hcl_quoted_string(k.as_bytes(), false, true, &mut b);
        (TK::STRING, TF::DOUBLE_QUOTED, b)
    }
}

fn resolve_in_body(
    tree: &CstTree,
    body: NodeId,
    steps: &[EditStep<'_>],
) -> Result<(NodeId, usize), EditError> {
    let Some(EditStep::Key(first_key)) = steps.first() else {
        return Err(EditError::NotFound);
    };
    for &c in tree.children_of(body) {
        if let Some(attr) = c.as_node().filter(|&n| tree.kind_of(n) == Some(SK_ATTR))
            && attr_name_token(tree, attr)
                .is_some_and(|kt| tree.token_bytes(kt) == first_key.as_bytes())
        {
            return Ok((
                attr_value_node(tree, attr).ok_or(EditError::InvalidTarget)?,
                1,
            ));
        }
    }
    let matching: Vec<(NodeId, usize)> =
        tree.children_of(body)
            .iter()
            .filter_map(|&c| {
                let blk = c.as_node().filter(|&n| tree.kind_of(n) == Some(SK_BLOCK))?;
                let (btype, labels) = block_type_and_labels(tree, blk).ok()?;
                let need = 1 + labels.len();
                (btype == *first_key
                    && steps.len() >= need
                    && labels.iter().enumerate().all(
                        |(i, l)| matches!(steps.get(1 + i), Some(EditStep::Key(k)) if *k == l),
                    ))
                .then_some((blk, need))
            })
            .collect();
    if matching.is_empty() {
        return Err(EditError::NotFound);
    }
    let consumed = matching[0].1;
    if let Some(EditStep::Index(i)) = steps.get(consumed) {
        return Ok((matching.get(*i).ok_or(EditError::NotFound)?.0, consumed + 1));
    }
    Ok((matching[0].0, consumed))
}

fn resolve_step_in_flow(
    tree: &CstTree,
    cur: NodeId,
    step: EditStep<'_>,
) -> Result<NodeId, EditError> {
    match (tree.kind_of(cur).ok_or(EditError::InvalidTarget)?, step) {
        (SK::OBJECT, EditStep::Key(k)) => {
            for &c in tree.children_of(cur) {
                if let Some(mem) = c.as_node().filter(|&n| tree.kind_of(n) == Some(SK::MEMBER))
                    && let Some(kt) = member_key_token(tree, mem)
                {
                    let raw = tree.token_bytes(kt);
                    let dec = if raw.starts_with(b"\"") {
                        decode_hcl_string(raw)?.into_owned()
                    } else {
                        String::from(core::str::from_utf8(raw).map_err(|_| EditError::SyntaxError)?)
                    };
                    if dec == k {
                        return member_value_node(tree, mem).ok_or(EditError::InvalidTarget);
                    }
                }
            }
            Err(EditError::NotFound)
        }
        (SK::ARRAY, EditStep::Index(i)) => {
            let ci = DelimitedFlow::nth_item_index(tree, cur, i).ok_or(EditError::NotFound)?;
            member_value_node(
                tree,
                tree.child_node(cur, ci).ok_or(EditError::InvalidTarget)?,
            )
            .ok_or(EditError::InvalidTarget)
        }
        _ => Err(EditError::NotFound),
    }
}

fn resolve_hcl_value_node(tree: &CstTree, cid: ChildId) -> Result<NodeId, EditError> {
    let nid = cid.as_node().ok_or(EditError::InvalidTarget)?;
    match tree.kind_of(nid) {
        Some(SK::SCALAR | SK::ARRAY | SK::OBJECT | SK_HEREDOC | SK_EXPR) => Ok(nid),
        Some(SK_ATTR) => attr_value_node(tree, nid).ok_or(EditError::InvalidTarget),
        Some(SK::MEMBER | SK::ITEM) => member_value_node(tree, nid).ok_or(EditError::InvalidTarget),
        _ => Err(EditError::InvalidTarget),
    }
}

fn find_child_slot(tree: &CstTree, parent: NodeId, child: NodeId) -> Result<usize, EditError> {
    let target = ChildId::node(child)?;
    tree.children_of(parent)
        .iter()
        .position(|&c| c == target)
        .ok_or(EditError::NotFound)
}

fn resolve_pos(
    slots: &[usize],
    first: usize,
    end: usize,
    pos: Position,
    tree: &CstTree,
    container: NodeId,
) -> Result<usize, EditError> {
    match pos {
        Position::First => Ok(first),
        Position::Last => Ok(end),
        Position::At(i) if i < slots.len() => Ok(slots[i]),
        Position::At(i) if i == slots.len() => Ok(end),
        Position::At(_) => Err(EditError::NotFound),
        Position::Before(a) | Position::After(a) => {
            let idx = find_child_slot(
                tree,
                container,
                a.as_node().ok_or(EditError::InvalidTarget)?,
            )?;
            Ok(idx + usize::from(matches!(pos, Position::After(_))))
        }
    }
}

fn detect_body_indent(tree: &CstTree, body: NodeId) -> Vec<u8> {
    if let Some(nid) = tree.children_of(body).iter().rev().find_map(|c| {
        c.as_node()
            .filter(|&n| matches!(tree.kind_of(n), Some(SK_ATTR | SK_BLOCK)))
    }) {
        return leading_indent_bytes(tree, nid);
    }
    if tree.kind_of(body) == Some(SK_BLOCK) {
        let mut b = leading_indent_bytes(tree, body);
        b.extend_from_slice(b"  ");
        return b;
    }
    Vec::new()
}

fn attr_has_blank_line_before(tree: &CstTree, attr: NodeId) -> bool {
    tree.first_token(attr).is_some_and(|ft| {
        tree.leading_trivia(ft)
            .iter()
            .any(|p| p.kind() == TrK::Newline)
    })
}

fn attr_eq_offset(tree: &CstTree, attr: NodeId) -> usize {
    let Some(kt) = attr_name_token(tree, attr) else {
        return 0;
    };
    tree.token_bytes(kt).len()
        + tree
            .trailing_trivia(kt)
            .iter()
            .filter(|p| p.kind().is_horizontal_ws())
            .map(|p| p.len() as usize)
            .sum::<usize>()
}

fn collect_adjacent_attr_group(tree: &CstTree, body: NodeId, insert_idx: usize) -> Vec<NodeId> {
    let kids = tree.children_of(body);
    let mut group = Vec::new();
    for &c in kids[..insert_idx].iter().rev() {
        let Some(nid) = c.as_node().filter(|&n| tree.kind_of(n) == Some(SK_ATTR)) else {
            break;
        };
        group.push(nid);
        if attr_has_blank_line_before(tree, nid) {
            break;
        }
    }
    group.reverse();
    for &c in kids.get(insert_idx..).unwrap_or(&[]) {
        let Some(nid) = c.as_node().filter(|&n| tree.kind_of(n) == Some(SK_ATTR)) else {
            break;
        };
        if attr_has_blank_line_before(tree, nid) {
            break;
        }
        group.push(nid);
    }
    group
}

fn realign_attr_group(tree: &mut CstTree, body: NodeId, anchor: NodeId) -> Result<(), EditError> {
    let slot = find_child_slot(tree, body, anchor)?;
    let kids = tree.children_of(body);
    let (mut lo, mut hi) = (slot, slot + 1);
    while lo > 0
        && kids[lo - 1]
            .as_node()
            .is_some_and(|n| tree.kind_of(n) == Some(SK_ATTR))
        && !attr_has_blank_line_before(tree, kids[lo].as_node().unwrap_or(anchor))
    {
        lo -= 1;
    }
    while hi < kids.len()
        && kids[hi]
            .as_node()
            .is_some_and(|n| tree.kind_of(n) == Some(SK_ATTR))
        && !attr_has_blank_line_before(tree, kids[hi].as_node().unwrap_or(anchor))
    {
        hi += 1;
    }
    let attrs: Vec<NodeId> = kids[lo..hi].iter().filter_map(|c| c.as_node()).collect();
    let max_klen = attrs
        .iter()
        .filter_map(|&a| attr_name_token(tree, a).map(|t| tree.token_bytes(t).len()))
        .max()
        .unwrap_or(0);
    if max_klen == 0 {
        return Ok(());
    }
    BatchEditor::run(tree, |ed| {
        for a in attrs {
            let Some(kt) = attr_name_token(ed.tree(), a) else {
                continue;
            };
            let pad = vec![b' '; max_klen - ed.tree().token_bytes(kt).len() + 1];
            let sp = ed.make_synth_trivia(TrK::Space, &pad)?;
            ed.set_trail(a, kt, vec![sp]);
        }
        Ok(())
    })
}

fn slot_ends_with_nl(tree: &CstTree, parent: NodeId, slot: usize) -> bool {
    let Some(c) = tree.children_of(parent).get(slot).copied() else {
        return true;
    };
    let tid = c
        .as_token()
        .or_else(|| c.as_node().and_then(|n| tree.last_token(n)));
    tid.is_some_and(|t| {
        tree.trailing_trivia(t)
            .iter()
            .any(|p| p.kind() == TrK::Newline)
    })
}

fn ensure_slot_trailing_nl(
    ed: &mut BatchEditor<'_>,
    parent: NodeId,
    slot: usize,
    nl: &[u8],
) -> Result<(), EditError> {
    let Some(c) = ed.tree().children_of(parent).get(slot).copied() else {
        return Ok(());
    };
    let target = c
        .as_token()
        .map(|t| (parent, t))
        .or_else(|| c.as_node().and_then(|n| ed.tree().last_token_with_owner(n)));
    if let Some((owner, tid)) = target {
        let mut tr = ed.tree().trailing_trivia(tid).to_vec();
        tr.push(ed.nl(nl)?);
        ed.set_trail(owner, tid, tr);
    }
    Ok(())
}

fn build_hcl_value(
    ed: &mut BatchEditor<'_>,
    val: &ValueSpec,
    lead: &[TriviaPiece],
    trail: &[TriviaPiece],
) -> Result<NodeId, EditError> {
    match val {
        ValueSpec::Null
        | ValueSpec::Bool(_)
        | ValueSpec::Int(_)
        | ValueSpec::Float(_)
        | ValueSpec::String(_) => {
            let (tk, tf, bytes) = format_hcl_scalar(val)?;
            let tok = synth_tok(ed, tk, tf, &bytes, lead, trail)?;
            Ok(ed.alloc_synth_node(SK::SCALAR, 0, 0, &[tok])?)
        }
        ValueSpec::Raw(raw) => {
            let tok = synth_tok(ed, TK::SCALAR, 0, raw.as_bytes(), lead, trail)?;
            Ok(ed.alloc_synth_node(SK_EXPR, 0, 0, &[tok])?)
        }
        ValueSpec::Array(items) => {
            let mut kids = vec![synth_punct(ed, b"[", lead, &[])?];
            for (i, item) in items.iter().enumerate() {
                let vn = build_hcl_value(ed, item, &[], &[])?;
                let mut ikids = vec![ChildId::node(vn)?];
                if i + 1 < items.len() {
                    let sp = ed.sp()?;
                    ikids.push(synth_punct(ed, b",", &[], &[sp])?);
                }
                kids.push(ChildId::node(ed.alloc_synth_node(
                    SK::ITEM,
                    NF::FLOW,
                    0,
                    &ikids,
                )?)?);
            }
            kids.push(synth_punct(ed, b"]", &[], trail)?);
            Ok(ed.alloc_synth_node(SK::ARRAY, NF::FLOW, 0, &kids)?)
        }
        ValueSpec::Object(members) => {
            let open_tr = if members.is_empty() {
                Vec::new()
            } else {
                vec![ed.sp()?]
            };
            let mut kids = vec![synth_punct(ed, b"{", lead, &open_tr)?];
            for (i, (k, v)) in members.iter().enumerate() {
                let (ktk, ktf, kbytes) = format_obj_key(k);
                let (sp1, sp2) = (ed.sp()?, ed.sp()?);
                let kt = synth_tok(ed, ktk, ktf, &kbytes, &[], &[sp1])?;
                let eq = synth_punct(ed, b"=", &[], &[sp2])?;
                let vn = build_hcl_value(ed, v, &[], &[])?;
                let mut mkids = vec![kt, eq, ChildId::node(vn)?];
                if i + 1 < members.len() {
                    let sp3 = ed.sp()?;
                    mkids.push(synth_punct(ed, b",", &[], &[sp3])?);
                }
                kids.push(ChildId::node(ed.alloc_synth_node(
                    SK::MEMBER,
                    NF::FLOW,
                    0,
                    &mkids,
                )?)?);
            }
            let close_ld = if members.is_empty() {
                Vec::new()
            } else {
                vec![ed.sp()?]
            };
            kids.push(synth_punct(ed, b"}", &close_ld, trail)?);
            Ok(ed.alloc_synth_node(SK::OBJECT, NF::FLOW, 0, &kids)?)
        }
    }
}
