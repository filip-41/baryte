//! TOML 1.0/1.1 byte-preserving CST edit driver (`CstEditDriver`) and high-level editing API
//! (`no_std + alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::{vec, vec::Vec};

use crate::model::TreeTape;
use crate::model::cst::driver::{
    CstEditDriver, DeleteOutcome, EditStep, FactEdit, FactSelector, InsertSpec, PatchPlan,
    PatchReq, Position, ValueSpec, impl_path_cst_adapter, patch_caps,
};
use crate::model::cst::editor::{BatchEditor, TapeProvenance};
use crate::model::cst::helpers::{
    apply_hoisted_comment, compute_hoisted_comment, ensure_slot_nl, has_comment, has_nl,
    mutate_head_comment_with_indent, next_token_same_line, node_outer_trivia, node_parent_and_slot,
    push_indent_trivia, replace_single_token, resolve_child_slot, slot_ends_nl, synth_tok,
    take_eof_leading_comments,
};
use crate::model::cst::layout::{DelimitedFlow, EditError as EE, EditError};
use crate::model::cst::source::SourceBuf;
use crate::model::cst::tree::{
    ChildId, CstTree, NodeId, TokenId, TriviaKind as TrK, TriviaPiece, node_flags as NF,
};
use crate::model::cst::trivia::{
    CommentEditor, CommentPolicy, CommentStyle, classify_inline_trailing, detect_indent,
    detect_newline_style, is_multiline_interior, leading_indent_bytes,
};
use crate::model::cst::{CstLimitError, SyntaxKind as SK, TokenKind as TK};
use crate::model::facts::TreeFacts;

use super::parse::{parse_toml_cst_with_spec, validate_with_spec};
use super::project::{decode_key_path, entry_key_path_node, entry_value_node, project_toml_tape};
use super::scalar::{format_toml_key, format_toml_scalar, validate_comment_bytes};
use super::{
    SK_ARRAY_TABLE_SECTION, SK_HEADER, SK_KEY_PATH, SK_KEY_SEG, SK_TABLE_SECTION, TomlSpec,
};

macro_rules! blk { ($($i:item)*) => { $($i)* }; }

/// TOML 1.0/1.1 CST adapter providing byte-preserving CST editing and path resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TomlCstAdapter {
    spec: TomlSpec,
}

impl_path_cst_adapter!(TomlCstAdapter, TomlCstAdapter::resolve_step_ro);

impl TomlCstAdapter {
    blk! {
        /// Creates an adapter targeting `spec` (`TomlSpec::V1_0` or `TomlSpec::V1_1`).
        #[inline] #[must_use] pub const fn new(spec: TomlSpec) -> Self { Self { spec } }
        /// Returns the target [`TomlSpec`].
        #[inline] #[must_use] pub const fn spec(self) -> TomlSpec { self.spec }
        /// Appends a new item to an inline array or a new `[[array.of.tables]]` element section.
        pub fn append_at(self, tree: &mut CstTree, path: &[EditStep<'_>], value: ValueSpec) -> Result<NodeId, EE> { let t = self.resolve_path(tree, path)?; match tree.kind_of(t) { Some(SK::ARRAY) => self.insert(tree, ChildId::node(t)?, Position::Last, InsertSpec::Item(value)), Some(SK_ARRAY_TABLE_SECTION) => match value { ValueSpec::Object(ms) => self.append_array_table_at(tree, &section_path(tree, t, self.spec)?, Some(t), &ms), _ => Err(EE::UnspellableValue) }, _ => Err(EE::InvalidTarget) } }
        /// Appends a new `[[header_path]]` array-of-tables section strictly after the last existing element and all of its trailing sub-table sections.
        pub fn append_array_table(self, tree: &mut CstTree, header_path: &[String], members: &[(String, ValueSpec)]) -> Result<NodeId, EE> { self.append_array_table_at(tree, header_path, None, members) }
    }

    fn append_array_table_at(
        self,
        tree: &mut CstTree,
        header_path: &[String],
        scope_start: Option<NodeId>,
        members: &[(String, ValueSpec)],
    ) -> Result<NodeId, EE> {
        if header_path.is_empty() {
            return Err(EE::BadName);
        }
        let (root, nl, kids) = (
            tree.root(),
            detect_newline_style(tree, tree.root()),
            tree.children_of(tree.root()),
        );
        let (start, parent_hp) = match scope_start {
            Some(t) => (
                kids.iter()
                    .position(|c| c.as_node() == Some(t))
                    .ok_or(EE::NotFound)?,
                encl_aot(tree, t, self.spec).and_then(|a| section_path(tree, a, self.spec).ok()),
            ),
            None => (0, None),
        };
        let mut last = None;
        for (i, &c) in kids.iter().enumerate().skip(start) {
            let Some(n) = c.as_node().filter(|&n| is_sec(tree, n)) else {
                continue;
            };
            let Ok(hp) = section_path(tree, n, self.spec) else {
                continue;
            };
            if let Some(ref php) = parent_hp
                && tree.kind_of(n) == Some(SK_ARRAY_TABLE_SECTION)
                && php.starts_with(&hp)
            {
                break;
            }
            if hp.starts_with(header_path) {
                last = Some(i);
            }
        }
        let ins = last.map_or(kids.len().saturating_sub(1), |i| i + 1);
        let need_nl = ins > 0 && !slot_ends_nl(tree, root, ins - 1);
        BatchEditor::run(tree, |ed| {
            if need_nl {
                ensure_slot_nl(ed, root, ins - 1, nl)?;
            }
            let lead = if ins > 0 {
                vec![ed.nl(nl)?]
            } else {
                Vec::new()
            };
            let (open, kp, cnl) = (
                synth_tok(ed, TK::PUNCT, 0, b"[[", &lead, &[])?,
                build_kp(ed, header_path, &[], &[])?,
                ed.nl(nl)?,
            );
            let close = synth_tok(ed, TK::PUNCT, 0, b"]]", &[], &[cnl])?;
            let mut sk = vec![ChildId::node(ed.alloc_synth_node(
                SK_HEADER,
                0,
                0,
                &[open, kp, close],
            )?)?];
            for (k, v) in members {
                sk.push(ChildId::node(build_entry(ed, k, v, &[], nl, self.spec)?)?);
            }
            let sec = ed.alloc_synth_node(SK_ARRAY_TABLE_SECTION, 0, 0, &sk)?;
            ed.insert_child(root, ins, ChildId::node(sec)?);
            Ok(sec)
        })
    }

    fn resolve_step_ro(
        self,
        tree: &CstTree,
        cur: NodeId,
        step: EditStep<'_>,
    ) -> Result<NodeId, EE> {
        match (tree.kind_of(cur).ok_or(EE::InvalidTarget)?, step) {
            (SK::ROOT, EditStep::Key(k)) => {
                let w = [String::from(k)];
                find_entry(tree, cur, &w, self.spec)
                    .or_else(|| find_sec(tree, None, &w, self.spec))
                    .ok_or(EE::NotFound)
            }
            (sk @ (SK_TABLE_SECTION | SK_ARRAY_TABLE_SECTION), EditStep::Key(k)) => {
                if let Some(f) = find_entry(tree, cur, &[String::from(k)], self.spec) {
                    return Ok(f);
                }
                let mut w = section_path(tree, cur, self.spec)?;
                w.push(String::from(k));
                let sc = if sk == SK_ARRAY_TABLE_SECTION {
                    Some(cur)
                } else {
                    encl_aot(tree, cur, self.spec)
                };
                find_sec(tree, sc, &w, self.spec).ok_or(EE::NotFound)
            }
            (SK_ARRAY_TABLE_SECTION, EditStep::Index(i)) => {
                let (want, kids) = (
                    section_path(tree, cur, self.spec)?,
                    tree.children_of(tree.root()),
                );
                let pos = kids
                    .iter()
                    .position(|c| c.as_node() == Some(cur))
                    .ok_or(EE::NotFound)?;
                let mut seen = 0;
                for &c in &kids[pos..] {
                    let Some(s) = c
                        .as_node()
                        .filter(|&n| tree.kind_of(n) == Some(SK_ARRAY_TABLE_SECTION))
                    else {
                        continue;
                    };
                    let Ok(hp) = section_path(tree, s, self.spec) else {
                        continue;
                    };
                    if hp.len() < want.len() && want.starts_with(&hp) {
                        break;
                    }
                    if hp == want {
                        if seen == i {
                            return Ok(s);
                        }
                        seen += 1;
                    }
                }
                Err(EE::NotFound)
            }
            (SK::OBJECT, EditStep::Key(k)) => {
                find_entry(tree, cur, &[String::from(k)], self.spec).ok_or(EE::NotFound)
            }
            (SK_KEY_SEG, EditStep::Key(k)) => {
                let (seg, kp) = (
                    tree.node(cur).ok_or(EE::InvalidTarget)?.meta as usize,
                    tree.parent_of(cur),
                );
                let mut w = decode_key_path(tree, kp, self.spec)?;
                w.truncate(seg + 1);
                w.push(String::from(k));
                let kpp = tree.parent_of(kp);
                if tree.kind_of(kpp) == Some(SK_HEADER) {
                    let sc = encl_aot(tree, tree.parent_of(kpp), self.spec);
                    return find_sec(tree, sc, &w, self.spec)
                        .or_else(|| {
                            sc.is_none()
                                .then(|| find_entry(tree, tree.root(), &w, self.spec))?
                        })
                        .ok_or(EE::NotFound);
                }
                let ctr = tree.parent_of(kpp);
                if let Some(f) = find_entry(tree, ctr, &w, self.spec) {
                    return Ok(f);
                }
                match tree.kind_of(ctr) {
                    Some(SK::ROOT) => find_sec(tree, None, &w, self.spec).ok_or(EE::NotFound),
                    Some(sk @ (SK_TABLE_SECTION | SK_ARRAY_TABLE_SECTION)) => {
                        let mut full = section_path(tree, ctr, self.spec)?;
                        full.extend(w);
                        let sc = if sk == SK_ARRAY_TABLE_SECTION {
                            Some(ctr)
                        } else {
                            encl_aot(tree, ctr, self.spec)
                        };
                        find_sec(tree, sc, &full, self.spec).ok_or(EE::NotFound)
                    }
                    _ => Err(EE::NotFound),
                }
            }
            (SK::ARRAY, EditStep::Index(i)) => {
                let ci = DelimitedFlow::nth_item_index(tree, cur, i).ok_or(EE::NotFound)?;
                entry_value_node(tree, tree.child_node(cur, ci).ok_or(EE::InvalidTarget)?)
                    .ok_or(EE::InvalidTarget)
            }
            _ => Err(EE::NotFound),
        }
    }
}

impl CstEditDriver for TomlCstAdapter {
    blk! {
        fn parse(&self, src: SourceBuf) -> Result<CstTree, EE> { parse_toml_cst_with_spec(src, self.spec) }
        fn validate_bytes(&self, bytes: &[u8]) -> Result<(), EE> { validate_with_spec(bytes, self.spec) }
        fn project_tape<'t>(&self, tree: &'t CstTree) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EE> { project_toml_tape(tree) }
        fn root_value_node(&self, tree: &CstTree) -> Option<NodeId> { Some(tree.root()) }
        fn resolve_step(&self, tree: &mut CstTree, cur: NodeId, step: EditStep<'_>) -> Result<NodeId, EE> { self.resolve_step_ro(tree, cur, step) }
        fn block_to_flow(&self, _: &mut CstTree, _: ChildId) -> Result<(), EE> { Ok(()) }
        fn reorder(&self, tree: &mut CstTree, c: ChildId, order: &[usize]) -> Result<(), EE> { let n = c.as_node().ok_or(EE::InvalidTarget)?; matches!(tree.kind_of(n), Some(SK::OBJECT | SK::ARRAY)).then_some(()).ok_or(EE::InvalidTarget)?; BatchEditor::run(tree, |ed| DelimitedFlow::reorder_items(ed, n, order)) }
        fn set_fact(&self, tree: &mut CstTree, t: ChildId, f: FactEdit) -> Result<(), EE> { let n = t.as_node().ok_or(EE::InvalidTarget)?; match f { FactEdit::HeadComment(s) => mutate_comment(tree, n, true, Some(&s), self.spec), FactEdit::InlineComment(s) => mutate_comment(tree, n, false, Some(&s), self.spec), _ => Err(EE::UnspellableValue) } }
        fn delete_fact(&self, tree: &mut CstTree, t: ChildId, s: FactSelector) -> Result<(), EE> { let n = t.as_node().ok_or(EE::InvalidTarget)?; match s { FactSelector::HeadComment => mutate_comment(tree, n, true, None, self.spec), FactSelector::InlineComment => mutate_comment(tree, n, false, None, self.spec), _ => Err(EE::InvalidTarget) } }
        fn set(&self, tree: &mut CstTree, target: ChildId, value: ValueSpec) -> Result<(), EE> { let vn = resolve_val(tree, target)?; if let ValueSpec::Raw(raw) = value { return self.replace_raw(tree, ChildId::node(vn)?, &raw); } else if tree.kind_of(vn) == Some(SK::SCALAR) && value.is_scalar() { let tid = tree.first_token(vn).ok_or(EE::InvalidTarget)?; let (old, ob) = (*tree.token(tid).ok_or(EE::InvalidTarget)?, tree.token_bytes(tid).to_vec()); let (nk, nf, nb) = format_toml_scalar(&value, Some(&old), Some(&ob))?; return BatchEditor::run(tree, |ed| replace_single_token(ed, vn, 0, tid, nk, nf, nb, None)); } let ((p, slot), (l, t)) = (node_parent_and_slot(tree, vn)?, node_outer_trivia(tree, vn)); BatchEditor::run(tree, |ed| { let nv = build_val(ed, &value, &l, &t, self.spec, 0)?; ed.replace_subtree(p, slot, ChildId::node(nv)?); Ok(()) }) }
        fn replace_raw(&self, tree: &mut CstTree, target: ChildId, raw: &str) -> Result<(), EE> { let vn = resolve_val(tree, target)?; validate_raw(raw, self.spec)?; let ((p, slot), (l, t)) = (node_parent_and_slot(tree, vn)?, node_outer_trivia(tree, vn)); BatchEditor::run(tree, |ed| { let tk = synth_tok(ed, TK::SCALAR, 0, raw.as_bytes(), &l, &t)?; let n = ed.alloc_synth_node(SK::SCALAR, 0, 0, &[tk])?; ed.replace_subtree(p, slot, ChildId::node(n)?); Ok(()) }) }
        fn delete(&self, tree: &mut CstTree, target: ChildId, policy: CommentPolicy) -> Result<DeleteOutcome, EE> { let tn = target.as_node().ok_or(EE::InvalidTarget)?; let del = match tree.kind_of(tn).ok_or(EE::InvalidTarget)? { SK::ENTRY | SK::ITEM | SK_TABLE_SECTION | SK_ARRAY_TABLE_SECTION => tn, _ => { let p = tree.parent_of(tn); matches!(tree.kind_of(p), Some(SK::ENTRY | SK::ITEM)).then_some(p).ok_or(EE::InvalidTarget)? } }; let ((ctr, idx), ft) = (node_parent_and_slot(tree, del)?, tree.first_token(del)); let hoisted = compute_hoisted_comment(tree, ctr, idx, del, policy); let mut extra = Vec::new(); if tree.kind_of(del) == Some(SK_ARRAY_TABLE_SECTION) && let Ok(base) = section_path(tree, del, self.spec) { for (i, &c) in tree.children_of(ctr).iter().enumerate().skip(idx + 1) { let Some(s) = c.as_node().filter(|&n| is_sec(tree, n)) else { continue }; let Ok(hp) = section_path(tree, s, self.spec) else { continue }; if tree.kind_of(s) == Some(SK_ARRAY_TABLE_SECTION) && base.starts_with(&hp) { break; } else if hp.len() > base.len() && hp.starts_with(&base) { extra.push(i); } } } let flow = matches!(tree.kind_of(ctr), Some(SK::OBJECT | SK::ARRAY)); BatchEditor::run(tree, |ed| { if flow { DelimitedFlow::delete_item(ed, ctr, idx, policy)?; } else { apply_hoisted_comment(ed, hoisted.as_ref()); for &s in extra.iter().rev() { ed.remove_child(ctr, s); } ed.remove_child(ctr, idx); } Ok(()) })?; Ok(DeleteOutcome { deleted_first_token: ft, hoisted }) }
        fn rename(&self, tree: &mut CstTree, target: ChildId, new_key: &str) -> Result<(), EE> { let nid = target.as_node().ok_or(EE::InvalidTarget)?; let (owner, kp) = match tree.kind_of(nid) { Some(SK::ENTRY) => (nid, entry_key_path_node(tree, nid).ok_or(EE::InvalidTarget)?), Some(SK_TABLE_SECTION | SK_ARRAY_TABLE_SECTION) => (nid, section_kp(tree, nid)?), _ => { let p = tree.parent_of(nid); (tree.kind_of(p) == Some(SK::ENTRY)).then(|| entry_key_path_node(tree, p).map(|k| (p, k))).flatten().ok_or(EE::InvalidTarget)? } }; let mut np = decode_key_path(tree, kp, self.spec)?; if let Some(last) = np.last_mut() { *last = String::from(new_key); } let parent = tree.parent_of(owner); if tree.kind_of(owner) == Some(SK::ENTRY) { check_dup(tree, parent, &np, Some(owner), self.spec)?; } else { check_sec_rename(tree, owner, &np, self.spec)?; } let (to, slot, tid) = last_seg_tok(tree, kp).ok_or(EE::InvalidTarget)?; let old = *tree.token(tid).ok_or(EE::InvalidTarget)?; let mut out = Vec::new(); let (nk, nf) = format_toml_key(new_key, Some(&old), false, &mut out); BatchEditor::run(tree, |ed| replace_single_token(ed, to, slot, tid, nk, nf, out, None)) }
        fn patch_caps(&self) -> u8 { patch_caps::MULTI_STEP }
        fn is_mutable_map_container(&self, tree: &CstTree, nid: NodeId) -> bool { matches!(tree.kind_of(nid), Some(SK::ROOT | SK::OBJECT | SK_TABLE_SECTION | SK_ARRAY_TABLE_SECTION)) }
        fn is_array_container(&self, tree: &CstTree, nid: NodeId, last: Option<EditStep<'_>>, _: Option<&str>) -> bool { tree.kind_of(nid) == Some(SK::ARRAY) || is_aot_array(tree, nid, last) }
        fn plan_patch(&self, tree: &CstTree, nid: NodeId, req: PatchReq<'_>) -> Result<PatchPlan, EE> {
            Ok(match req {
                PatchReq::Replace { last, .. } if is_aot_array(tree, nid, last) => PatchPlan::ReconcileAot { nodes: collect_aot_sections(tree, nid, self.spec) },
                PatchReq::Replace { last, value } if is_section_obj(tree, nid, last) => {
                    if matches!(value, ValueSpec::Object(_)) { PatchPlan::ReconcileObject } else if !matches!(last, Some(EditStep::Index(_))) { PatchPlan::DeleteNodes { nodes: vec![nid], then_add: true } } else { PatchPlan::Default }
                }
                PatchReq::Add { last } if is_aot_array(tree, nid, last) => PatchPlan::ReconcileAot { nodes: collect_aot_sections(tree, nid, self.spec) },
                PatchReq::Remove { last } if is_aot_array(tree, nid, last) => PatchPlan::DeleteNodes { nodes: collect_aot_sections(tree, nid, self.spec).into_iter().filter(|&n| n != nid).collect(), then_add: false },
                _ => PatchPlan::Default,
            })
        }
        fn extract_subtree_doc(&self, tree: &CstTree, nid: NodeId, _: Option<EditStep<'_>>) -> Option<(Vec<u8>, bool)> {
            matches!(tree.kind_of(nid), Some(SK::SCALAR | SK::ARRAY | SK::OBJECT)).then(|| { let mut buf = b"k = ".to_vec(); tree.render_subtree_into(nid, &mut buf); (buf, true) })
        }
    }

    fn insert(
        &self,
        tree: &mut CstTree,
        container: ChildId,
        pos: Position,
        spec: InsertSpec,
    ) -> Result<NodeId, EE> {
        let (c, nl) = (
            container.as_node().ok_or(EE::InvalidTarget)?,
            detect_newline_style(tree, tree.root()),
        );
        let ck = tree.kind_of(c).ok_or(EE::InvalidTarget)?;
        if matches!(ck, SK::ROOT | SK_TABLE_SECTION | SK_ARRAY_TABLE_SECTION) {
            let InsertSpec::Member { key, value } = spec else {
                return Err(EE::InvalidTarget);
            };
            check_dup(tree, c, core::slice::from_ref(&key), None, self.spec)?;
            let kids = tree.children_of(c);
            let slots: Vec<_> = kids
                .iter()
                .enumerate()
                .filter_map(|(i, x)| {
                    x.as_node()
                        .filter(|&n| tree.kind_of(n) == Some(SK::ENTRY))
                        .map(|_| i)
                })
                .collect();
            let first = if ck == SK::ROOT {
                0
            } else {
                kids.iter()
                    .position(|x| {
                        x.as_node()
                            .is_some_and(|n| tree.kind_of(n) == Some(SK_HEADER))
                    })
                    .map_or(0, |p| p + 1)
            };
            let end = if ck == SK::ROOT {
                kids.iter()
                    .position(|x| {
                        x.as_node().is_some_and(|n| is_sec(tree, n))
                            || x.as_token().is_some_and(|t| tree.is_tok_kind(t, TK::EOF))
                    })
                    .unwrap_or(kids.len())
            } else {
                kids.len()
            };
            let ins = resolve_child_slot(tree, c, &slots, first, end, pos)?;
            let eof_lead = (ck == SK::ROOT)
                .then(|| take_eof_leading_comments(tree, c, ins))
                .flatten();
            let ind = kids
                .iter()
                .rev()
                .find_map(|x| x.as_node().filter(|&n| tree.kind_of(n) == Some(SK::ENTRY)))
                .map(|n| leading_indent_bytes(tree, n))
                .unwrap_or_default();
            let need_nl = ins > 0 && !slot_ends_nl(tree, c, ins - 1);
            return BatchEditor::run(tree, |ed| {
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
                let (s1, s2, vnl) = (ed.sp()?, ed.sp()?, ed.nl(nl)?);
                let (kp, eq, vn) = (
                    build_kp(ed, &[key], &lead, &[s1])?,
                    synth_tok(ed, TK::PUNCT, 0, b"=", &[], &[s2])?,
                    build_val(ed, &value, &[], &[vnl], self.spec, 0)?,
                );
                let en = ed.alloc_synth_node(SK::ENTRY, 0, 0, &[kp, eq, ChildId::node(vn)?])?;
                ed.insert_child(c, ins, ChildId::node(en)?);
                Ok(en)
            });
        }
        if !matches!(ck, SK::OBJECT | SK::ARRAY) {
            return Err(EE::InvalidTarget);
        }
        if let (SK::OBJECT, InsertSpec::Member { key, .. }) = (ck, &spec) {
            check_dup(tree, c, core::slice::from_ref(key), None, self.spec)?;
        }
        let allow_tr = ck == SK::ARRAY || self.spec.is_v11();
        let multi = is_multiline_interior(tree, c) && allow_tr;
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
        let ins = resolve_child_slot(
            tree,
            c,
            &slots,
            1,
            tree.children_of(c).len().saturating_sub(1),
            pos,
        )?;
        BatchEditor::run(tree, |ed| {
            let (mut l, mut t) = (Vec::new(), Vec::new());
            if multi {
                push_indent_trivia(ed, &ind, &mut l)?;
                t.push(ed.nl(nl)?);
            }
            let nn = match (ck, spec) {
                (SK::OBJECT, InsertSpec::Member { key, value }) => {
                    let (s1, s2) = (ed.sp()?, ed.sp()?);
                    let (kp, eq, vn) = (
                        build_kp(ed, &[key], &l, &[s1])?,
                        synth_tok(ed, TK::PUNCT, 0, b"=", &[], &[s2])?,
                        build_val(ed, &value, &[], &t, self.spec, 0)?,
                    );
                    ed.alloc_synth_node(SK::ENTRY, NF::FLOW, 0, &[kp, eq, ChildId::node(vn)?])?
                }
                (SK::ARRAY, InsertSpec::Item(value)) => {
                    let vn = build_val(ed, &value, &l, &t, self.spec, 0)?;
                    ed.alloc_synth_node(SK::ITEM, NF::FLOW, 0, &[ChildId::node(vn)?])?
                }
                _ => return Err(EE::InvalidTarget),
            };
            DelimitedFlow::insert_item(ed, c, ins, nn, allow_tr)?;
            Ok(nn)
        })
    }
}

blk! {
    fn is_sec(t: &CstTree, n: NodeId) -> bool { matches!(t.kind_of(n), Some(SK_TABLE_SECTION | SK_ARRAY_TABLE_SECTION)) }
    fn is_aot_array(t: &CstTree, n: NodeId, last: Option<EditStep<'_>>) -> bool { t.kind_of(n) == Some(SK_ARRAY_TABLE_SECTION) && !matches!(last, Some(EditStep::Index(_))) }
    fn is_section_obj(t: &CstTree, n: NodeId, last: Option<EditStep<'_>>) -> bool { t.kind_of(n) == Some(SK_TABLE_SECTION) || (t.kind_of(n) == Some(SK_ARRAY_TABLE_SECTION) && matches!(last, Some(EditStep::Index(_)))) }
    fn collect_aot_sections(t: &CstTree, first: NodeId, spec: TomlSpec) -> Vec<NodeId> { let Ok(want) = section_path(t, first, spec) else { return vec![first]; }; let kids = t.children_of(t.root()); let Some(pos) = kids.iter().position(|c| c.as_node() == Some(first)) else { return vec![first]; }; let mut out = Vec::new(); for &c in &kids[pos..] { let Some(s) = c.as_node().filter(|&n| t.kind_of(n) == Some(SK_ARRAY_TABLE_SECTION)) else { continue }; let Ok(hp) = section_path(t, s, spec) else { continue }; if hp.len() < want.len() && want.starts_with(&hp) { break; } else if hp == want { out.push(s); } } out }
    fn section_kp(t: &CstTree, s: NodeId) -> Result<NodeId, EE> { let h = t.children_of(s).iter().find_map(|c| c.as_node().filter(|&n| t.kind_of(n) == Some(SK_HEADER))).ok_or(EE::InvalidTarget)?; t.children_of(h).iter().find_map(|c| c.as_node().filter(|&n| t.kind_of(n) == Some(SK_KEY_PATH))).ok_or(EE::InvalidTarget) }
    fn section_path(t: &CstTree, s: NodeId, sp: TomlSpec) -> Result<Vec<String>, EE> { decode_key_path(t, section_kp(t, s)?, sp) }
    fn nth_seg(t: &CstTree, kp: NodeId, i: usize) -> Option<NodeId> { t.children_of(kp).iter().filter_map(|c| c.as_node().filter(|&n| t.kind_of(n) == Some(SK_KEY_SEG))).nth(i) }
    fn resolve_val(t: &CstTree, c: ChildId) -> Result<NodeId, EE> { let n = c.as_node().ok_or(EE::InvalidTarget)?; match t.kind_of(n) { Some(SK::SCALAR | SK::ARRAY | SK::OBJECT) => Ok(n), Some(SK::ENTRY | SK::ITEM) => entry_value_node(t, n).ok_or(EE::InvalidTarget), _ => Err(EE::InvalidTarget) } }
    fn validate_raw(raw: &str, spec: TomlSpec) -> Result<(), EE> { let mut probe = Vec::with_capacity(raw.len() + 4); probe.extend_from_slice(b"k = "); probe.extend_from_slice(raw.as_bytes()); let tree = parse_toml_cst_with_spec(SourceBuf::from_utf8(probe)?, spec)?; let kids = tree.children_of(tree.root()); if kids.len() != 2 { return Err(EE::SyntaxError); } let en = kids[0].as_node().filter(|&n| tree.kind_of(n) == Some(SK::ENTRY)).ok_or(EE::SyntaxError)?; let eof = kids[1].as_token().filter(|&t| tree.is_tok_kind(t, TK::EOF)).ok_or(EE::SyntaxError)?; if !tree.leading_trivia(eof).is_empty() { return Err(EE::SyntaxError); } let val = entry_value_node(&tree, en).ok_or(EE::SyntaxError)?; if tree.last_token(val).is_some_and(|t| { let tr = tree.trailing_trivia(t); has_comment(tr) || has_nl(tr) }) { return Err(EE::SyntaxError); } Ok(()) }
    fn check_dup(tree: &CstTree, ctr: NodeId, np: &[String], skip: Option<NodeId>, spec: TomlSpec) -> Result<(), EE> { for &c in tree.children_of(ctr) { if let Some(en) = c.as_node().filter(|&n| Some(n) != skip && tree.kind_of(n) == Some(SK::ENTRY)) && let Some(kp) = entry_key_path_node(tree, en) && let Ok(d) = decode_key_path(tree, kp, spec) && (d == np || d.starts_with(np) || np.starts_with(&d)) { return Err(EE::BadName); } } if matches!(tree.kind_of(ctr), Some(SK::ROOT | SK_TABLE_SECTION | SK_ARRAY_TABLE_SECTION)) { let mut full = if tree.kind_of(ctr) == Some(SK::ROOT) { Vec::new() } else { section_path(tree, ctr, spec)? }; full.extend(np.iter().cloned()); let sc = match tree.kind_of(ctr) { Some(SK_ARRAY_TABLE_SECTION) => Some(ctr), Some(SK_TABLE_SECTION) => encl_aot(tree, ctr, spec), _ => None }; if find_sec(tree, sc, &full, spec).is_some() { return Err(EE::BadName); } } Ok(()) }
    fn entries_conflict(tree: &CstTree, ctr: NodeId, prefix: &[String], np: &[String], spec: TomlSpec) -> bool { for &c in tree.children_of(ctr) { if let Some(en) = c.as_node().filter(|&n| tree.kind_of(n) == Some(SK::ENTRY)) && let Some(kp) = entry_key_path_node(tree, en) && let Ok(d) = decode_key_path(tree, kp, spec) { let mut full = prefix.to_vec(); full.extend(d); if full == np || np.starts_with(&full) || full.starts_with(np) { return true; } } } false }
    fn check_sec_rename(tree: &CstTree, owner: NodeId, np: &[String], spec: TomlSpec) -> Result<(), EE> { let (root, scope) = (tree.root(), encl_aot(tree, owner, spec)); if scope.is_none() && entries_conflict(tree, root, &[], np, spec) { return Err(EE::BadName); } let (is_aot, mut seen) = (tree.kind_of(owner) == Some(SK_ARRAY_TABLE_SECTION), false); for &c in tree.children_of(root) { let Some(s) = c.as_node().filter(|&n| is_sec(tree, n)) else { continue }; if s == owner { seen = true; continue; } else if Some(s) != scope && encl_aot(tree, s, spec) != scope { continue; } let Ok(hp) = section_path(tree, s, spec) else { continue }; if hp == np || (is_aot && !seen && hp.starts_with(np)) || (np.starts_with(&hp) && entries_conflict(tree, s, &hp, np, spec)) || (hp.starts_with(np) && entries_conflict(tree, owner, np, &hp, spec)) { return Err(EE::BadName); } } Ok(()) }
    fn mutate_comment(tree: &mut CstTree, raw: NodeId, head: bool, text: Option<&str>, spec: TomlSpec) -> Result<(), EE> { if matches!(tree.kind_of(raw), Some(SK_KEY_SEG | SK_KEY_PATH | SK_HEADER)) { return Err(EE::InvalidTarget); } let nid = match tree.kind_of(raw) { Some(SK::SCALAR | SK::ARRAY | SK::OBJECT) if matches!(tree.kind_of(tree.parent_of(raw)), Some(SK::ENTRY | SK::ITEM)) => tree.parent_of(raw), _ => raw }; if text.is_some() && tree.kind_of(tree.parent_of(nid)) == Some(SK::OBJECT) && (!spec.is_v11() || !is_multiline_interior(tree, tree.parent_of(nid))) { return Err(EE::LayoutConflict); } else if let Some(t) = text { if !head && t.contains(['\n', '\r']) { return Err(EE::UnspellableValue); } for l in t.split('\n') { validate_comment_bytes(l.strip_suffix('\r').unwrap_or(l).as_bytes())?; } } let nl = detect_newline_style(tree, tree.root()); if head { return mutate_head_comment_with_indent(tree, nid, CommentStyle::HASH_LINE, text, nl); } let target_node = if is_sec(tree, nid) { tree.children_of(nid).iter().find_map(|c| c.as_node().filter(|&n| tree.kind_of(n) == Some(SK_HEADER))).ok_or(EE::InvalidTarget)? } else { nid }; let (o, tid) = tree.last_token_with_owner(target_node).ok_or(EE::InvalidTarget)?; let old = tree.trailing_trivia(tid).to_vec(); if text.is_some() && next_token_same_line(tree, o, tid, &old) { return Err(EE::LayoutConflict); } let sp = classify_inline_trailing(&old); BatchEditor::run(tree, |ed| { let mut tr = Vec::new(); if let Some(t) = text { tr.extend([ed.sp()?, CommentEditor::make_piece(ed, CommentStyle::HASH_LINE, t, false)?]); } tr.extend_from_slice(&old[sp.first_newline..]); ed.set_trail(o, tid, tr); Ok(()) }) }
    fn last_seg_tok(tree: &CstTree, kp: NodeId) -> Option<(NodeId, usize, TokenId)> { for (i, c) in tree.children_of(kp).iter().enumerate().rev() { if let Some(s) = c.as_node().filter(|&n| tree.kind_of(n) == Some(SK_KEY_SEG)) && let Some(t) = tree.first_token(s) { return Some((s, 0, t)); } else if let Some(t) = c.as_token() && matches!(tree.token(t).map(|k| k.token_kind()), Some(TK::IDENT | TK::STRING)) { return Some((kp, i, t)); } } None }
    fn find_entry(tree: &CstTree, ctr: NodeId, want: &[String], spec: TomlSpec) -> Option<NodeId> { let mut pref = None; for &c in tree.children_of(ctr) { let Some(en) = c.as_node().filter(|&n| tree.kind_of(n) == Some(SK::ENTRY)) else { continue }; let Some(kp) = entry_key_path_node(tree, en) else { continue }; let Ok(d) = decode_key_path(tree, kp, spec) else { continue }; if d == want { return entry_value_node(tree, en); } else if pref.is_none() && d.len() > want.len() && d.starts_with(want) { pref = nth_seg(tree, kp, want.len() - 1); } } pref }
    fn encl_aot(tree: &CstTree, sec: NodeId, spec: TomlSpec) -> Option<NodeId> { let (cur, kids) = (section_path(tree, sec, spec).ok()?, tree.children_of(tree.root())); let pos = kids.iter().position(|c| c.as_node() == Some(sec))?; kids[..pos].iter().rev().filter_map(|c| c.as_node().filter(|&n| tree.kind_of(n) == Some(SK_ARRAY_TABLE_SECTION))).find(|&s| section_path(tree, s, spec).is_ok_and(|hp| hp.len() < cur.len() && cur.starts_with(&hp))) }
    fn find_sec(tree: &CstTree, aot: Option<NodeId>, want: &[String], spec: TomlSpec) -> Option<NodeId> { let kids = tree.children_of(tree.root()); let (start, sh) = match aot { Some(a) => (kids.iter().position(|c| c.as_node() == Some(a))? + 1, Some(section_path(tree, a, spec).ok()?)), None => (0, None) }; let mut pref = None; for &c in &kids[start..] { let Some(s) = c.as_node().filter(|&n| is_sec(tree, n)) else { continue }; let Ok(hp) = section_path(tree, s, spec) else { continue }; if let Some(ref x) = sh && tree.kind_of(s) == Some(SK_ARRAY_TABLE_SECTION) && x.starts_with(&hp) { break; } else if hp == want { return Some(s); } else if pref.is_none() && hp.len() > want.len() && hp.starts_with(want) && let Ok(kp) = section_kp(tree, s) { pref = nth_seg(tree, kp, want.len() - 1); } } pref }
    fn build_kp(ed: &mut BatchEditor<'_>, segs: &[String], l: &[TriviaPiece], t: &[TriviaPiece]) -> Result<ChildId, EE> { let mut kids = Vec::with_capacity(segs.len() * 2); for (i, seg) in segs.iter().enumerate() { let mut buf = Vec::new(); let (tk, tf) = format_toml_key(seg, None, false, &mut buf); let x = synth_tok(ed, tk, tf, &buf, if i == 0 { l } else { &[] }, if i + 1 == segs.len() { t } else { &[] })?; kids.push(ChildId::node(ed.alloc_synth_node(SK_KEY_SEG, 0, i as u32, &[x])?)?); if i + 1 < segs.len() { kids.push(synth_tok(ed, TK::PUNCT, 0, b".", &[], &[])?); } } Ok(ChildId::node(ed.alloc_synth_node(SK_KEY_PATH, 0, 0, &kids)?)?) }
    fn build_entry(ed: &mut BatchEditor<'_>, k: &str, v: &ValueSpec, ind: &[u8], nl: &[u8], sp: TomlSpec) -> Result<NodeId, EE> { let mut lead = Vec::new(); push_indent_trivia(ed, ind, &mut lead)?; let (s1, s2, vnl) = (ed.sp()?, ed.sp()?, ed.nl(nl)?); let (kp, eq, vn) = (build_kp(ed, &[String::from(k)], &lead, &[s1])?, synth_tok(ed, TK::PUNCT, 0, b"=", &[], &[s2])?, build_val(ed, v, &[], &[vnl], sp, 0)?); Ok(ed.alloc_synth_node(SK::ENTRY, 0, 0, &[kp, eq, ChildId::node(vn)?])?) }
    fn build_val(ed: &mut BatchEditor<'_>, v: &ValueSpec, l: &[TriviaPiece], t: &[TriviaPiece], sp: TomlSpec, d: usize) -> Result<NodeId, EE> { if d > 256 { return Err(EE::Limit(CstLimitError::NodeLimitExceeded)); } match v { ValueSpec::Null => Err(EE::UnspellableValue), ValueSpec::Bool(_) | ValueSpec::Int(_) | ValueSpec::Float(_) | ValueSpec::String(_) => { let (tk, tf, b) = format_toml_scalar(v, None, None)?; let x = synth_tok(ed, tk, tf, &b, l, t)?; Ok(ed.alloc_synth_node(SK::SCALAR, 0, 0, &[x])?) } ValueSpec::Raw(r) => { validate_raw(r, sp)?; let x = synth_tok(ed, TK::SCALAR, 0, r.as_bytes(), l, t)?; Ok(ed.alloc_synth_node(SK::SCALAR, 0, 0, &[x])?) } ValueSpec::Array(it) => { let mut kids = vec![synth_tok(ed, TK::PUNCT, 0, b"[", l, &[])?]; for (i, x) in it.iter().enumerate() { let mut ik = vec![ChildId::node(build_val(ed, x, &[], &[], sp, d + 1)?)?]; if i + 1 < it.len() { let s = ed.sp()?; ik.push(synth_tok(ed, TK::PUNCT, 0, b",", &[], &[s])?); } kids.push(ChildId::node(ed.alloc_synth_node(SK::ITEM, NF::FLOW, 0, &ik)?)?); } kids.push(synth_tok(ed, TK::PUNCT, 0, b"]", &[], t)?); Ok(ed.alloc_synth_node(SK::ARRAY, NF::FLOW, 0, &kids)?) } ValueSpec::Object(ms) => { let otr = if ms.is_empty() { Vec::new() } else { vec![ed.sp()?] }; let mut kids = vec![synth_tok(ed, TK::PUNCT, 0, b"{", l, &otr)?]; for (i, (k, x)) in ms.iter().enumerate() { let (s1, s2) = (ed.sp()?, ed.sp()?); let (kp, eq, vn) = (build_kp(ed, core::slice::from_ref(k), &[], &[s1])?, synth_tok(ed, TK::PUNCT, 0, b"=", &[], &[s2])?, build_val(ed, x, &[], &[], sp, d + 1)?); let mut mk = vec![kp, eq, ChildId::node(vn)?]; if i + 1 < ms.len() { let s3 = ed.sp()?; mk.push(synth_tok(ed, TK::PUNCT, 0, b",", &[], &[s3])?); } kids.push(ChildId::node(ed.alloc_synth_node(SK::ENTRY, NF::FLOW, 0, &mk)?)?); } let cld = if ms.is_empty() { Vec::new() } else { vec![ed.sp()?] }; kids.push(synth_tok(ed, TK::PUNCT, 0, b"}", &cld, t)?); Ok(ed.alloc_synth_node(SK::OBJECT, NF::FLOW, 0, &kids)?) } } }
}
