//! TOML 1.0/1.1 byte-preserving CST edit driver (`CstEditDriver`) and high-level editing API
//! (`no_std + alloc`, `#![forbid(unsafe_code)]`).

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
    ChildId, CstTree, NodeId, TriviaKind as TrK, TriviaPiece, node_flags as NF,
};
use crate::model::cst::trivia::{
    CommentPolicy, classify_inline_trailing, classify_item_leading, detect_indent,
    detect_newline_style, is_multiline_interior, leading_indent_bytes,
};
use crate::model::cst::{SyntaxKind as SK, TokenKind as TK};
use crate::model::facts::TreeFacts;

use super::parse::{parse_toml_cst_with_spec, validate_with_spec};
use super::project::{decode_key_path, entry_key_path_node, entry_value_node, project_toml_tape};
use super::scalar::{format_toml_key, format_toml_scalar, validate_comment_bytes};
use super::{SK_ARRAY_TABLE_SECTION, SK_HEADER, SK_KEY_PATH, SK_TABLE_SECTION, TomlSpec};

/// TOML 1.0/1.1 CST adapter providing byte-preserving CST editing and path resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TomlCstAdapter {
    spec: TomlSpec,
}

impl TomlCstAdapter {
    /// Creates an adapter targeting `spec` (`TomlSpec::V1_0` or `TomlSpec::V1_1`).
    #[inline]
    #[must_use]
    pub const fn new(spec: TomlSpec) -> Self {
        Self { spec }
    }

    /// Returns the target [`TomlSpec`].
    #[inline]
    #[must_use]
    pub const fn spec(self) -> TomlSpec {
        self.spec
    }

    /// Parses `src` into a lossless TOML [`CstTree`].
    pub fn parse_tree(self, src: SourceBuf) -> Result<CstTree, EditError> {
        parse_toml_cst_with_spec(src, self.spec)
    }

    /// Projects `tree` into a [`TreeTape`], optional [`TreeFacts`], and [`TapeProvenance`].
    pub fn project<'t>(
        self,
        tree: &'t CstTree,
    ) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EditError> {
        project_toml_tape(tree)
    }

    /// Resolves a logical path (`&[EditStep]`) from the document root to a live CST [`NodeId`].
    pub fn resolve_path(self, tree: &CstTree, path: &[EditStep<'_>]) -> Result<NodeId, EditError> {
        let (mut cur, mut idx) = (tree.root(), 0);
        while idx < path.len() {
            if cur == tree.root() {
                let (target, consumed) = self
                    .resolve_from_root(tree, &path[idx..])
                    .ok_or(EditError::NotFound)?;
                cur = target;
                idx += consumed;
            } else {
                cur = self.resolve_step_readonly(tree, cur, path[idx])?;
                idx += 1;
            }
        }
        Ok(cur)
    }

    /// Replaces the value at `path` with `value`, preserving untargeted bytes, comments, and style.
    pub fn set_path(
        self,
        tree: &mut CstTree,
        path: &[EditStep<'_>],
        value: ValueSpec,
    ) -> Result<(), EditError> {
        let target = self.resolve_path(tree, path)?;
        self.set(tree, ChildId::node(target)?, value)
    }

    /// Inserts a member or array item into the container at `container_path`.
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

    /// Appends a new item to an inline array or a new `[[array.of.tables]]` element section.
    pub fn append_at(
        self,
        tree: &mut CstTree,
        path: &[EditStep<'_>],
        value: ValueSpec,
    ) -> Result<NodeId, EditError> {
        let target = self.resolve_path(tree, path)?;
        match tree.kind_of(target) {
            Some(SK::ARRAY) => self.insert(
                tree,
                ChildId::node(target)?,
                Position::Last,
                InsertSpec::Item(value),
            ),
            Some(SK_ARRAY_TABLE_SECTION) => {
                let hp = section_header_path(tree, target, self.spec)?;
                let ValueSpec::Object(members) = value else {
                    return Err(EditError::UnspellableValue);
                };
                self.append_array_table(tree, &hp, &members)
            }
            _ => Err(EditError::InvalidTarget),
        }
    }

    /// Appends a new `[[header_path]]` array-of-tables section strictly after the last existing
    /// element and all of its trailing sub-table sections.
    pub fn append_array_table(
        self,
        tree: &mut CstTree,
        header_path: &[String],
        members: &[(String, ValueSpec)],
    ) -> Result<NodeId, EditError> {
        if header_path.is_empty() {
            return Err(EditError::BadName);
        }
        let root = tree.root();
        let nl = detect_newline_style(tree, root);
        let kids = tree.children_of(root);
        let last_scope = kids
            .iter()
            .enumerate()
            .filter_map(|(i, &c)| {
                let nid = c.as_node()?;
                matches!(
                    tree.kind_of(nid),
                    Some(SK_TABLE_SECTION | SK_ARRAY_TABLE_SECTION)
                )
                .then_some(())?;
                let hp = section_header_path(tree, nid, self.spec).ok()?;
                (hp.len() >= header_path.len() && hp[..header_path.len()] == *header_path)
                    .then_some(i)
            })
            .next_back();
        let insert_slot = last_scope.map_or(kids.len().saturating_sub(1), |i| i + 1);
        let prev_needs_nl = insert_slot > 0 && !slot_ends_with_nl(tree, root, insert_slot - 1);
        BatchEditor::run(tree, |ed| {
            if prev_needs_nl {
                ensure_slot_trailing_nl(ed, root, insert_slot - 1, nl)?;
            }
            let hdr_lead = if insert_slot > 0 {
                vec![ed.nl(nl)?]
            } else {
                Vec::new()
            };
            let open = synth_punct(ed, b"[[", &hdr_lead, &[])?;
            let kp = build_key_path_node(ed, header_path, &[], &[])?;
            let close_nl = ed.nl(nl)?;
            let close = synth_punct(ed, b"]]", &[], &[close_nl])?;
            let hdr = ChildId::node(ed.alloc_synth_node(SK_HEADER, 0, 0, &[open, kp, close])?)?;
            let mut sec_kids = vec![hdr];
            for (k, v) in members {
                sec_kids.push(ChildId::node(build_section_entry(
                    ed,
                    core::slice::from_ref(k),
                    v,
                    &[],
                    nl,
                )?)?);
            }
            let sec = ed.alloc_synth_node(SK_ARRAY_TABLE_SECTION, 0, 0, &sec_kids)?;
            ed.insert_child(root, insert_slot, ChildId::node(sec)?);
            Ok(sec)
        })
    }

    /// Deletes the entry, item, or table section at `path`.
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

    /// Renames the leaf key of the entry or table header at `path`.
    pub fn rename_path(
        self,
        tree: &mut CstTree,
        path: &[EditStep<'_>],
        new_key: &str,
    ) -> Result<(), EditError> {
        let target = self.resolve_path(tree, path)?;
        self.rename(tree, ChildId::node(target)?, new_key)
    }

    fn resolve_from_root(self, tree: &CstTree, path: &[EditStep<'_>]) -> Option<(NodeId, usize)> {
        let root = tree.root();
        let keys: Vec<&str> = path
            .iter()
            .take_while(|s| matches!(s, EditStep::Key(_)))
            .map(|s| match s {
                EditStep::Key(k) => *k,
                _ => unreachable!(),
            })
            .collect();
        if keys.is_empty() {
            return None;
        }
        for len in (1..=keys.len()).rev() {
            let prefix = &keys[..len];
            if let Some(EditStep::Index(arr_idx)) = path.get(len) {
                let mut seen = 0usize;
                for &c in tree.children_of(root) {
                    if let Some(sec) = c
                        .as_node()
                        .filter(|&n| tree.kind_of(n) == Some(SK_ARRAY_TABLE_SECTION))
                        && let Ok(hp) = section_header_path(tree, sec, self.spec)
                        && path_eq(&hp, prefix)
                    {
                        if seen == *arr_idx {
                            if let Some((sub, extra)) =
                                self.resolve_aot_subpath(tree, sec, &hp, &path[len + 1..])
                            {
                                return Some((sub, len + 1 + extra));
                            }
                            return Some((sec, len + 1));
                        }
                        seen += 1;
                    }
                }
            }
            for &c in tree.children_of(root) {
                let Some(sec) = c.as_node() else { continue };
                let sk = tree.kind_of(sec);
                if matches!(sk, Some(SK_TABLE_SECTION | SK_ARRAY_TABLE_SECTION))
                    && let Ok(hp) = section_header_path(tree, sec, self.spec)
                    && path_eq(&hp, prefix)
                {
                    if len == keys.len() && sk == Some(SK_ARRAY_TABLE_SECTION) {
                        return Some((sec, len));
                    }
                    if sk == Some(SK_TABLE_SECTION) {
                        if len < keys.len()
                            && let Some((en, extra)) =
                                find_entry_by_keys(tree, sec, &keys[len..], self.spec)
                        {
                            return Some((entry_value_node(tree, en)?, len + extra));
                        }
                        return Some((sec, len));
                    }
                }
            }
        }
        let (en, consumed) = find_entry_by_keys(tree, root, &keys, self.spec)?;
        Some((entry_value_node(tree, en)?, consumed))
    }

    fn resolve_aot_subpath(
        self,
        tree: &CstTree,
        aot_sec: NodeId,
        aot_hdr: &[String],
        rest: &[EditStep<'_>],
    ) -> Option<(NodeId, usize)> {
        let keys: Vec<&str> = rest
            .iter()
            .take_while(|s| matches!(s, EditStep::Key(_)))
            .map(|s| match s {
                EditStep::Key(k) => *k,
                _ => unreachable!(),
            })
            .collect();
        if keys.is_empty() {
            return None;
        }
        if let Some((en, consumed)) = find_entry_by_keys(tree, aot_sec, &keys, self.spec) {
            return Some((entry_value_node(tree, en)?, consumed));
        }
        let kids = tree.children_of(tree.root());
        let pos = kids.iter().position(|c| c.as_node() == Some(aot_sec))?;
        for len in (1..=keys.len()).rev() {
            let mut want = aot_hdr.to_vec();
            want.extend(keys[..len].iter().map(|&s| String::from(s)));
            for &c in &kids[pos + 1..] {
                let Some(sec) = c.as_node() else { continue };
                let sk = tree.kind_of(sec);
                let Ok(hp) = section_header_path(tree, sec, self.spec) else {
                    continue;
                };
                if sk == Some(SK_ARRAY_TABLE_SECTION) && hp == aot_hdr {
                    break;
                }
                if sk == Some(SK_TABLE_SECTION) && hp == want {
                    if len < keys.len()
                        && let Some((en, extra)) =
                            find_entry_by_keys(tree, sec, &keys[len..], self.spec)
                    {
                        return Some((entry_value_node(tree, en)?, len + extra));
                    }
                    return Some((sec, len));
                }
            }
        }
        None
    }

    fn resolve_step_readonly(
        self,
        tree: &CstTree,
        cur: NodeId,
        step: EditStep<'_>,
    ) -> Result<NodeId, EditError> {
        let kind = tree.kind_of(cur).ok_or(EditError::InvalidTarget)?;
        match (kind, step) {
            (SK::ROOT, EditStep::Key(k)) => {
                if let Some((en, _)) = find_entry_by_keys(tree, cur, &[k], self.spec) {
                    return entry_value_node(tree, en).ok_or(EditError::InvalidTarget);
                }
                tree.children_of(cur)
                    .iter()
                    .filter_map(|c| c.as_node())
                    .find(|&s| {
                        matches!(
                            tree.kind_of(s),
                            Some(SK_TABLE_SECTION | SK_ARRAY_TABLE_SECTION)
                        ) && section_header_path(tree, s, self.spec)
                            .is_ok_and(|hp| path_eq(&hp, &[k]))
                    })
                    .ok_or(EditError::NotFound)
            }
            (SK_TABLE_SECTION | SK_ARRAY_TABLE_SECTION, EditStep::Key(k)) => {
                if let Some((en, _)) = find_entry_by_keys(tree, cur, &[k], self.spec) {
                    return entry_value_node(tree, en).ok_or(EditError::InvalidTarget);
                }
                let base = section_header_path(tree, cur, self.spec)?;
                let mut want = base.clone();
                want.push(String::from(k));
                let kids = tree.children_of(tree.root());
                let start = kids
                    .iter()
                    .position(|c| c.as_node() == Some(cur))
                    .map_or(0, |p| p + 1);
                for &c in &kids[start..] {
                    let Some(sec) = c.as_node() else { continue };
                    let sk = tree.kind_of(sec);
                    if let Ok(hp) = section_header_path(tree, sec, self.spec) {
                        if kind == SK_ARRAY_TABLE_SECTION
                            && sk == Some(SK_ARRAY_TABLE_SECTION)
                            && hp == base
                        {
                            break;
                        }
                        if hp == want {
                            return Ok(sec);
                        }
                    }
                }
                Err(EditError::NotFound)
            }
            (SK_ARRAY_TABLE_SECTION, EditStep::Index(i)) => {
                let want = section_header_path(tree, cur, self.spec)?;
                tree.children_of(tree.root())
                    .iter()
                    .filter_map(|c| c.as_node())
                    .filter(|&s| {
                        tree.kind_of(s) == Some(SK_ARRAY_TABLE_SECTION)
                            && section_header_path(tree, s, self.spec).is_ok_and(|hp| hp == want)
                    })
                    .nth(i)
                    .ok_or(EditError::NotFound)
            }
            (SK::OBJECT, EditStep::Key(k)) => {
                let (en, _) =
                    find_entry_by_keys(tree, cur, &[k], self.spec).ok_or(EditError::NotFound)?;
                entry_value_node(tree, en).ok_or(EditError::InvalidTarget)
            }
            (SK::ARRAY, EditStep::Index(i)) => {
                let ci = DelimitedFlow::nth_item_index(tree, cur, i).ok_or(EditError::NotFound)?;
                entry_value_node(
                    tree,
                    tree.child_node(cur, ci).ok_or(EditError::InvalidTarget)?,
                )
                .ok_or(EditError::InvalidTarget)
            }
            _ => Err(EditError::NotFound),
        }
    }
}

impl CstEditDriver for TomlCstAdapter {
    fn parse(&self, src: SourceBuf) -> Result<CstTree, EditError> {
        parse_toml_cst_with_spec(src, self.spec)
    }
    fn validate_bytes(&self, bytes: &[u8]) -> Result<(), EditError> {
        validate_with_spec(bytes, self.spec)
    }
    fn project_tape<'t>(
        &self,
        tree: &'t CstTree,
    ) -> Result<(TreeTape<'t>, Option<TreeFacts>, Vec<TapeProvenance>), EditError> {
        project_toml_tape(tree)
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
        self.resolve_step_readonly(tree, cur, step)
    }

    fn set(&self, tree: &mut CstTree, target: ChildId, value: ValueSpec) -> Result<(), EditError> {
        let val_nid = resolve_toml_value_node(tree, target)?;
        if let ValueSpec::Raw(raw) = value {
            return self.replace_raw(tree, ChildId::node(val_nid)?, &raw);
        }
        if tree.kind_of(val_nid) == Some(SK::SCALAR) && value.is_scalar() {
            let tid = tree.first_token(val_nid).ok_or(EditError::InvalidTarget)?;
            let old = *tree.token(tid).ok_or(EditError::InvalidTarget)?;
            let old_bytes = tree.token_bytes(tid).to_vec();
            let (nk, nf, bytes) = format_toml_scalar(&value, Some(&old), Some(&old_bytes))?;
            return BatchEditor::run(tree, |ed| {
                if nk == old.token_kind() && nf == old.flags {
                    ed.replace_token_bytes_in(val_nid, tid, bytes);
                } else {
                    let (l, t) = (
                        ed.tree().leading_trivia(tid).to_vec(),
                        ed.tree().trailing_trivia(tid).to_vec(),
                    );
                    let nt = synth_tok(ed, nk, nf, &bytes, &l, &t)?;
                    ed.replace_subtree(val_nid, 0, nt);
                }
                Ok(())
            });
        }
        let parent = tree.parent_of(val_nid);
        let slot = find_child_slot(tree, parent, val_nid)?;
        let (lead, trail) = outer_trivia(tree, val_nid);
        BatchEditor::run(tree, |ed| {
            let nv = build_value_node(ed, &value, &lead, &trail)?;
            ed.replace_subtree(parent, slot, ChildId::node(nv)?);
            Ok(())
        })
    }

    fn replace_raw(&self, tree: &mut CstTree, target: ChildId, raw: &str) -> Result<(), EditError> {
        let val_nid = resolve_toml_value_node(tree, target)?;
        let mut probe = Vec::with_capacity(raw.len() + 4);
        probe.extend_from_slice(b"k = ");
        probe.extend_from_slice(raw.as_bytes());
        let _ = parse_toml_cst_with_spec(SourceBuf::from_utf8(probe)?, self.spec)?;
        let parent = tree.parent_of(val_nid);
        let slot = find_child_slot(tree, parent, val_nid)?;
        let (lead, trail) = outer_trivia(tree, val_nid);
        BatchEditor::run(tree, |ed| {
            let tok = synth_tok(ed, TK::SCALAR, 0, raw.as_bytes(), &lead, &trail)?;
            let node = ed.alloc_synth_node(SK::SCALAR, 0, 0, &[tok])?;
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
            SK::ROOT | SK_TABLE_SECTION | SK_ARRAY_TABLE_SECTION => {
                let InsertSpec::Member { key, value } = spec else {
                    return Err(EditError::InvalidTarget);
                };
                let indent = detect_section_entry_indent(tree, c_nid);
                let kids = tree.children_of(c_nid);
                let slots: Vec<usize> = kids
                    .iter()
                    .enumerate()
                    .filter_map(|(i, c)| {
                        c.as_node()
                            .filter(|&n| tree.kind_of(n) == Some(SK::ENTRY))
                            .map(|_| i)
                    })
                    .collect();
                let first_slot = if ckind == SK::ROOT {
                    0
                } else {
                    kids.iter()
                        .position(|c| {
                            c.as_node()
                                .is_some_and(|n| tree.kind_of(n) == Some(SK_HEADER))
                        })
                        .map_or(0, |p| p + 1)
                };
                let end_slot = if ckind == SK::ROOT {
                    kids.iter()
                        .position(|c| {
                            c.as_node().is_some_and(|n| {
                                matches!(
                                    tree.kind_of(n),
                                    Some(SK_TABLE_SECTION | SK_ARRAY_TABLE_SECTION)
                                )
                            }) || c.as_token().is_some_and(|t| tree.is_tok_kind(t, TK::EOF))
                        })
                        .unwrap_or(kids.len())
                } else {
                    kids.len()
                };
                let insert_idx =
                    resolve_pos_simple(&slots, first_slot, end_slot, pos, tree, c_nid)?;
                let prev_needs_nl =
                    insert_idx > 0 && !slot_ends_with_nl(tree, c_nid, insert_idx - 1);
                BatchEditor::run(tree, |ed| {
                    if prev_needs_nl {
                        ensure_slot_trailing_nl(ed, c_nid, insert_idx - 1, nl)?;
                    }
                    let entry = build_section_entry(ed, &[key], &value, &indent, nl)?;
                    ed.insert_child(c_nid, insert_idx, ChildId::node(entry)?);
                    Ok(entry)
                })
            }
            SK::OBJECT | SK::ARRAY => {
                let multiline = is_multiline_interior(tree, c_nid)
                    && (ckind == SK::ARRAY || self.spec.is_v11());
                let allow_trailing = ckind == SK::ARRAY || self.spec.is_v11();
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
                let end_slot = tree.children_of(c_nid).len().saturating_sub(1);
                let insert_idx = resolve_pos_simple(&slots, 1, end_slot, pos, tree, c_nid)?;
                BatchEditor::run(tree, |ed| {
                    let (mut lead, mut trail) = (Vec::new(), Vec::new());
                    if multiline {
                        push_indent_trivia(ed, &indent, &mut lead)?;
                        trail.push(ed.nl(nl)?);
                    }
                    let new_node = match (ckind, spec) {
                        (SK::OBJECT, InsertSpec::Member { key, value }) => {
                            let (sp1, sp2) = (ed.sp()?, ed.sp()?);
                            let kp = build_key_path_node(ed, &[key], &lead, &[sp1])?;
                            let eq = synth_punct(ed, b"=", &[], &[sp2])?;
                            let vn = build_value_node(ed, &value, &[], &trail)?;
                            ed.alloc_synth_node(
                                SK::ENTRY,
                                NF::FLOW,
                                0,
                                &[kp, eq, ChildId::node(vn)?],
                            )?
                        }
                        (SK::ARRAY, InsertSpec::Item(value)) => {
                            let vn = build_value_node(ed, &value, &lead, &trail)?;
                            ed.alloc_synth_node(SK::ITEM, NF::FLOW, 0, &[ChildId::node(vn)?])?
                        }
                        _ => return Err(EditError::InvalidTarget),
                    };
                    DelimitedFlow::insert_item(ed, c_nid, insert_idx, new_node, allow_trailing)?;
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
        let del_nid = if matches!(
            kind,
            SK::ENTRY | SK::ITEM | SK_TABLE_SECTION | SK_ARRAY_TABLE_SECTION
        ) {
            target_nid
        } else {
            let p = tree.parent_of(target_nid);
            matches!(tree.kind_of(p), Some(SK::ENTRY | SK::ITEM))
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
        let kp = match tree.kind_of(nid) {
            Some(SK::ENTRY) => entry_key_path_node(tree, nid).ok_or(EditError::InvalidTarget)?,
            Some(SK_TABLE_SECTION | SK_ARRAY_TABLE_SECTION) => section_kp(tree, nid)?,
            _ => {
                let p = tree.parent_of(nid);
                if tree.kind_of(p) == Some(SK::ENTRY) {
                    entry_key_path_node(tree, p).ok_or(EditError::InvalidTarget)?
                } else {
                    return Err(EditError::InvalidTarget);
                }
            }
        };
        let (slot, tid) = tree
            .children_of(kp)
            .iter()
            .enumerate()
            .rev()
            .find_map(|(i, c)| {
                let t = c.as_token()?;
                matches!(
                    tree.token(t).map(|tk| tk.token_kind()),
                    Some(TK::IDENT | TK::STRING)
                )
                .then_some((i, t))
            })
            .ok_or(EditError::InvalidTarget)?;
        let old = *tree.token(tid).ok_or(EditError::InvalidTarget)?;
        let mut out = Vec::new();
        let (nk, nf) = format_toml_key(new_key, Some(&old), false, &mut out);
        BatchEditor::run(tree, |ed| {
            if nk == old.token_kind() && nf == old.flags {
                ed.replace_token_bytes_in(kp, tid, out);
            } else {
                let (l, t) = (
                    ed.tree().leading_trivia(tid).to_vec(),
                    ed.tree().trailing_trivia(tid).to_vec(),
                );
                let nt = synth_tok(ed, nk, nf, &out, &l, &t)?;
                ed.replace_subtree(kp, slot, nt);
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
            FactEdit::HeadComment(text) => mutate_toml_comment(tree, nid, true, Some(&text)),
            FactEdit::InlineComment(text) => mutate_toml_comment(tree, nid, false, Some(&text)),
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
            FactSelector::HeadComment => mutate_toml_comment(tree, nid, true, None),
            FactSelector::InlineComment => mutate_toml_comment(tree, nid, false, None),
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

fn mutate_toml_comment(
    tree: &mut CstTree,
    nid: NodeId,
    is_head: bool,
    text: Option<&str>,
) -> Result<(), EditError> {
    if let Some(t) = text {
        if !is_head && t.contains(['\n', '\r']) {
            return Err(EditError::UnspellableValue);
        }
        for line in t.split('\n') {
            validate_comment_bytes(line.strip_suffix('\r').unwrap_or(line).as_bytes())?;
        }
    }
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
    let (owner, tid) = tree
        .last_token_with_owner(nid)
        .ok_or(EditError::InvalidTarget)?;
    let old = tree.trailing_trivia(tid).to_vec();
    let sp = classify_inline_trailing(&old);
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
        }
        tr.extend_from_slice(&old[sp.first_newline..]);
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
fn section_kp(tree: &CstTree, section: NodeId) -> Result<NodeId, EditError> {
    let hdr = tree
        .children_of(section)
        .iter()
        .find_map(|c| c.as_node().filter(|&n| tree.kind_of(n) == Some(SK_HEADER)))
        .ok_or(EditError::InvalidTarget)?;
    tree.children_of(hdr)
        .iter()
        .find_map(|c| {
            c.as_node()
                .filter(|&n| tree.kind_of(n) == Some(SK_KEY_PATH))
        })
        .ok_or(EditError::InvalidTarget)
}
fn section_header_path(
    tree: &CstTree,
    section: NodeId,
    spec: TomlSpec,
) -> Result<Vec<String>, EditError> {
    decode_key_path(tree, section_kp(tree, section)?, spec)
}
fn path_eq(a: &[String], b: &[&str]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, &y)| x == y)
}
fn find_entry_by_keys(
    tree: &CstTree,
    section: NodeId,
    keys: &[&str],
    spec: TomlSpec,
) -> Option<(NodeId, usize)> {
    for len in (1..=keys.len()).rev() {
        for &c in tree.children_of(section) {
            if let Some(en) = c.as_node().filter(|&n| tree.kind_of(n) == Some(SK::ENTRY))
                && let Some(kp) = entry_key_path_node(tree, en)
                && let Ok(dec) = decode_key_path(tree, kp, spec)
                && path_eq(&dec, &keys[..len])
            {
                return Some((en, len));
            }
        }
    }
    None
}
fn resolve_toml_value_node(tree: &CstTree, cid: ChildId) -> Result<NodeId, EditError> {
    let nid = cid.as_node().ok_or(EditError::InvalidTarget)?;
    match tree.kind_of(nid) {
        Some(SK::SCALAR | SK::ARRAY | SK::OBJECT) => Ok(nid),
        Some(SK::ENTRY | SK::ITEM) => entry_value_node(tree, nid).ok_or(EditError::InvalidTarget),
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
fn resolve_pos_simple(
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
fn detect_section_entry_indent(tree: &CstTree, section: NodeId) -> Vec<u8> {
    tree.children_of(section)
        .iter()
        .rev()
        .find_map(|c| c.as_node().filter(|&n| tree.kind_of(n) == Some(SK::ENTRY)))
        .map(|en| leading_indent_bytes(tree, en))
        .unwrap_or_default()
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
fn build_key_path_node(
    ed: &mut BatchEditor<'_>,
    segs: &[String],
    lead: &[TriviaPiece],
    trail: &[TriviaPiece],
) -> Result<ChildId, EditError> {
    let mut kids = Vec::with_capacity(segs.len() * 2);
    for (i, seg) in segs.iter().enumerate() {
        let mut buf = Vec::new();
        let (tk, tf) = format_toml_key(seg, None, false, &mut buf);
        kids.push(synth_tok(
            ed,
            tk,
            tf,
            &buf,
            if i == 0 { lead } else { &[] },
            if i + 1 == segs.len() { trail } else { &[] },
        )?);
        if i + 1 < segs.len() {
            kids.push(synth_punct(ed, b".", &[], &[])?);
        }
    }
    Ok(ChildId::node(ed.alloc_synth_node(
        SK_KEY_PATH,
        0,
        0,
        &kids,
    )?)?)
}
fn build_section_entry(
    ed: &mut BatchEditor<'_>,
    segs: &[String],
    val: &ValueSpec,
    indent: &[u8],
    nl: &[u8],
) -> Result<NodeId, EditError> {
    let mut lead = Vec::new();
    push_indent_trivia(ed, indent, &mut lead)?;
    let (sp1, sp2) = (ed.sp()?, ed.sp()?);
    let kp = build_key_path_node(ed, segs, &lead, &[sp1])?;
    let eq = synth_punct(ed, b"=", &[], &[sp2])?;
    let trail = vec![ed.nl(nl)?];
    let vn = build_value_node(ed, val, &[], &trail)?;
    Ok(ed.alloc_synth_node(SK::ENTRY, 0, 0, &[kp, eq, ChildId::node(vn)?])?)
}
fn build_value_node(
    ed: &mut BatchEditor<'_>,
    val: &ValueSpec,
    lead: &[TriviaPiece],
    trail: &[TriviaPiece],
) -> Result<NodeId, EditError> {
    match val {
        ValueSpec::Null => Err(EditError::UnspellableValue),
        ValueSpec::Bool(_) | ValueSpec::Int(_) | ValueSpec::Float(_) | ValueSpec::String(_) => {
            let (tk, tf, bytes) = format_toml_scalar(val, None, None)?;
            let tok = synth_tok(ed, tk, tf, &bytes, lead, trail)?;
            Ok(ed.alloc_synth_node(SK::SCALAR, 0, 0, &[tok])?)
        }
        ValueSpec::Raw(raw) => {
            let tok = synth_tok(ed, TK::SCALAR, 0, raw.as_bytes(), lead, trail)?;
            Ok(ed.alloc_synth_node(SK::SCALAR, 0, 0, &[tok])?)
        }
        ValueSpec::Array(items) => {
            let mut kids = vec![synth_punct(ed, b"[", lead, &[])?];
            for (i, item) in items.iter().enumerate() {
                let vn = build_value_node(ed, item, &[], &[])?;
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
                let (sp1, sp2) = (ed.sp()?, ed.sp()?);
                let kp = build_key_path_node(ed, core::slice::from_ref(k), &[], &[sp1])?;
                let eq = synth_punct(ed, b"=", &[], &[sp2])?;
                let vn = build_value_node(ed, v, &[], &[])?;
                let mut mkids = vec![kp, eq, ChildId::node(vn)?];
                if i + 1 < members.len() {
                    let sp3 = ed.sp()?;
                    mkids.push(synth_punct(ed, b",", &[], &[sp3])?);
                }
                kids.push(ChildId::node(ed.alloc_synth_node(
                    SK::ENTRY,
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
