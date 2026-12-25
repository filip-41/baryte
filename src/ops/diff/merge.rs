//! Guarded semistructured 3-way `(base, ours, theirs)` CST merge (`no_std + alloc`,
//! `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Reverse;

use crate::model::cst::editor::TapeProvenance;
use crate::model::cst::tree::{CstTree, NodeId};
use crate::model::cst::{SyntaxKind, TokenKind};
use crate::model::{NodeKind, TreeTape};
use crate::ops::diff::patch::{apply_patch_to_session, apply_patch_value, resolve_cst_steps};
use crate::ops::diff::{
    DEFAULT_MAX_DEPTH, DiffOp, DiffValue, IndexTable, KeyedIndex, MergeError, decode_pointer,
    encode_pointer, from_tape_depth, join_pointer, parse_rfc6901_index,
};
use crate::ops::edit::{EditOptions, EditSession, FormatId};

const KEYED_SEED: u64 = 0x517c_c1b7_2722_0a95;

/// Strategy controlling how detected 3-way merge conflicts are resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConflictStrategy {
    /// Leave conflicts unresolved, returning [`MergeResult::Conflicts`].
    #[default]
    Fail,
    /// Resolve every conflict in favor of `ours`, returning [`MergeResult::Clean`].
    Ours,
    /// Resolve every conflict in favor of `theirs`, returning [`MergeResult::Clean`].
    Theirs,
    /// Render git-style conflict markers into [`MergeResult::Conflicts::output`].
    Markers,
}

/// Classification of a structural 3-way merge conflict.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConflictKind {
    /// Both `ours` and `theirs` modified the same value differently.
    ModifyModify,
    /// One side deleted a member or item while the other side modified it.
    DeleteModify,
    /// Both sides added the same key or keyed item with different values.
    AddAdd,
    /// One or both sides changed the node's structural kind incompatibly.
    TypeChange,
    /// Both sides concurrently modified an unkeyed ordered array.
    ArrayConcurrentEdit,
}

/// Detailed description of one 3-way merge conflict at an exact RFC 6901 JSON Pointer path.
#[derive(Debug, Clone, PartialEq)]
pub struct MergeConflict {
    /// RFC 6901 JSON Pointer path where the conflict occurred.
    pub path: String,
    /// Conflict classification.
    pub kind: ConflictKind,
    /// Value present in `base`, if any.
    pub base: Option<DiffValue>,
    /// Value present in `ours`, if any.
    pub ours: Option<DiffValue>,
    /// Value present in `theirs`, if any.
    pub theirs: Option<DiffValue>,
    /// Human-readable conflict summary.
    pub message: String,
}

/// Options controlling guarded 3-way CST merging via [`merge_cst`] and [`merge_values`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MergeOptions<'a> {
    /// Conflict resolution strategy (default: [`ConflictStrategy::Fail`]).
    pub strategy: ConflictStrategy,
    /// Optional primary-key field name enabling `O(N)` keyed object-array 3-way merging.
    pub array_key: Option<&'a str>,
    /// Refuse merge when any input or merged output contains duplicate object/mapping keys.
    pub guard_duplicate_keys: bool,
    /// Refuse silent unsharing or mutation across YAML anchors, aliases, or `<<` merge keys.
    pub guard_yaml_anchors: bool,
    /// Commit options passed to [`EditSession::commit`].
    pub edit_options: EditOptions,
    /// Maximum container nesting depth.
    pub max_depth: usize,
}

impl Default for MergeOptions<'_> {
    #[inline]
    fn default() -> Self {
        Self {
            strategy: ConflictStrategy::Fail,
            array_key: None,
            guard_duplicate_keys: true,
            guard_yaml_anchors: true,
            edit_options: EditOptions::default(),
            max_depth: DEFAULT_MAX_DEPTH,
        }
    }
}

/// Outcome of a guarded 3-way lossless CST merge ([`merge_cst`]).
#[derive(Debug, Clone, PartialEq)]
pub enum MergeResult {
    /// Conflict-free merge producing valid, formatting- and comment-preserving UTF-8 bytes.
    Clean(Vec<u8>),
    /// One or more conflicts were detected.
    Conflicts {
        /// Best-effort merged bytes (or bytes containing git-style conflict markers).
        output: Vec<u8>,
        /// Ordered list of all detected conflicts.
        conflicts: Vec<MergeConflict>,
    },
}

/// Performs a semantic 3-way merge over `(base, ours, theirs)` [`DiffValue`]s.
pub fn merge_values(
    base: &DiffValue,
    ours: &DiffValue,
    theirs: &DiffValue,
    opts: &MergeOptions<'_>,
) -> Result<(DiffValue, Vec<MergeConflict>), MergeError> {
    let mut plan = MergePlan::new(opts);
    plan.merge_node("", Some(base), Some(ours), Some(theirs), 0)?;
    let (ops, unresolved, _) = plan.finalize(opts.strategy);
    Ok((apply_patch_value(ours, &ops)?, unresolved))
}

/// Performs a guarded, lossless semistructured 3-way CST merge of `(base, ours, theirs)`.
pub fn merge_cst(
    base: &[u8],
    ours: &[u8],
    theirs: &[u8],
    format: FormatId,
    opts: &MergeOptions<'_>,
) -> Result<MergeResult, MergeError> {
    let base_session = EditSession::parse(base, format)?;
    let mut ours_session = EditSession::parse(ours, format)?;
    let theirs_session = EditSession::parse(theirs, format)?;

    if opts.guard_duplicate_keys {
        for (sess, rev) in [
            (&base_session, "base"),
            (&ours_session, "ours"),
            (&theirs_session, "theirs"),
        ] {
            check_session_duplicate_keys(sess, format, rev, opts.max_depth)?;
        }
    }
    if ours == theirs || base == theirs {
        return Ok(MergeResult::Clean(ours.to_vec()));
    }
    if base == ours {
        return Ok(MergeResult::Clean(theirs.to_vec()));
    }

    let collect_yaml = format == FormatId::Yaml && opts.guard_yaml_anchors;
    let (base_val, base_g) = project_value_and_guards(&base_session, collect_yaml, opts.max_depth)?;
    let (ours_val, ours_g) = project_value_and_guards(&ours_session, collect_yaml, opts.max_depth)?;
    let (theirs_val, theirs_g) =
        project_value_and_guards(&theirs_session, collect_yaml, opts.max_depth)?;

    let mut plan = MergePlan::new(opts);
    plan.merge_node("", Some(&base_val), Some(&ours_val), Some(&theirs_val), 0)?;
    let (ops, unresolved, touched_paths) = plan.finalize(opts.strategy);

    if collect_yaml {
        let guards: BTreeSet<String> = base_g.into_iter().chain(ours_g).chain(theirs_g).collect();
        for touched in &touched_paths {
            if let Some(g) = guards.iter().find(|g| pointer_overlaps(g, touched)) {
                return Err(MergeError::YamlAnchorGuard {
                    path: if touched.is_empty() {
                        g.clone()
                    } else {
                        touched.clone()
                    },
                    reason: "concurrent edit touches a YAML anchor, alias, or merge-key subtree",
                });
            }
        }
    }

    ours_session.set_comment_policy(opts.edit_options.comment_policy);
    ours_session.set_edit_anchors(!collect_yaml && opts.edit_options.edit_anchors);
    apply_patch_to_session(&mut ours_session, &ops)?;

    let mut commit_opts = opts.edit_options;
    if collect_yaml {
        commit_opts.edit_anchors = false;
    }
    let committed = ours_session.commit(commit_opts)?;

    if opts.guard_duplicate_keys && unresolved.is_empty() {
        let verify = EditSession::parse(&committed.bytes, format)?;
        check_session_duplicate_keys(&verify, format, "merged", opts.max_depth)?;
    }

    if unresolved.is_empty() {
        Ok(MergeResult::Clean(committed.bytes))
    } else {
        let output = if opts.strategy == ConflictStrategy::Markers {
            render_conflict_markers(&committed.bytes, format, &unresolved)
        } else {
            committed.bytes
        };
        Ok(MergeResult::Conflicts {
            output,
            conflicts: unresolved,
        })
    }
}

fn op_primary_path(op: &DiffOp) -> &str {
    match op {
        DiffOp::Add { path, .. }
        | DiffOp::Remove { path }
        | DiffOp::Replace { path, .. }
        | DiffOp::Move { path, .. }
        | DiffOp::Copy { path, .. }
        | DiffOp::Test { path, .. } => path,
    }
}

// Unified TreeTape Guard Walker (Duplicate-Key & YAML Anchor/Alias/Merge-Key)

fn check_session_duplicate_keys(
    session: &EditSession,
    format: FormatId,
    revision: &'static str,
    max_depth: usize,
) -> Result<(), MergeError> {
    #[cfg(feature = "fmt-yaml")]
    if format == FormatId::Yaml {
        let (tape, _, _) = crate::formats::yaml::cst::project_yaml_tape_with_policy(
            session.tree(),
            crate::formats::yaml::cst::DuplicateKeyPolicy::All,
        )?;
        return walk_tape_guards(&tape, None, Some(revision), max_depth, &mut Vec::new());
    }
    let _ = format;
    let (tape, _, _) = session.project_tape()?;
    walk_tape_guards(&tape, None, Some(revision), max_depth, &mut Vec::new())
}

fn project_value_and_guards(
    session: &EditSession,
    collect_yaml: bool,
    max_depth: usize,
) -> Result<(DiffValue, Vec<String>), MergeError> {
    let (tape, _, prov) = session.project_tape()?;
    let val = if tape.nodes().is_empty() {
        DiffValue::Null
    } else {
        from_tape_depth(&tape, 0, 0, max_depth).map_err(|()| MergeError::DepthExceeded)?
    };
    let mut guards = Vec::new();
    if collect_yaml && !tape.nodes().is_empty() {
        walk_tape_guards(
            &tape,
            Some((session.tree(), &prov)),
            None,
            max_depth,
            &mut guards,
        )?;
    }
    Ok((val, guards))
}

fn walk_tape_guards(
    tape: &TreeTape<'_>,
    yaml_ctx: Option<(&CstTree, &[TapeProvenance])>,
    dup_revision: Option<&'static str>,
    max_depth: usize,
    guards_out: &mut Vec<String>,
) -> Result<(), MergeError> {
    if tape.nodes().is_empty() {
        return Ok(());
    }
    let mut stack = vec![(0usize, String::new())];
    while let Some((idx, path)) = stack.pop() {
        let Some(&node) = tape.nodes().get(idx) else {
            continue;
        };
        if let Some((tree, prov)) = yaml_ctx
            && prov
                .get(idx)
                .is_some_and(|&p| prov_is_yaml_guarded(tree, p))
        {
            guards_out.push(path.clone());
        }
        let end = idx
            .saturating_add(node.n() as usize)
            .min(tape.nodes().len());
        match node.kind() {
            Some(NodeKind::Object) => {
                let mut seen_keys: Vec<DiffValue> = Vec::new();
                let mut seen_strs: BTreeSet<String> = BTreeSet::new();
                let mut seen_tbl =
                    dup_revision.map(|_| IndexTable::new(((end - idx) / 2).max(8), 0));
                let (mut ki, mut children) = (idx + 1, Vec::new());
                while ki < end {
                    let kv = from_tape_depth(tape, ki, 0, max_depth)
                        .map_err(|()| MergeError::DepthExceeded)?;
                    let key_str = kv.to_key_string();
                    let child_path = join_pointer(&path, &key_str);
                    if let Some(revision) = dup_revision {
                        let h = kv.content_hash(KEYED_SEED);
                        let is_dup = !seen_strs.insert(key_str.clone())
                            || !seen_tbl
                                .as_mut()
                                .unwrap()
                                .insert_unique(seen_keys.len(), h, |j| {
                                    seen_keys[j].semantically_eq(&kv)
                                });
                        if is_dup {
                            return Err(MergeError::DuplicateKey {
                                revision,
                                path,
                                key: key_str,
                            });
                        }
                        seen_keys.push(kv);
                    }
                    let vi = tape.next_sibling(ki);
                    if let Some((tree, prov)) = yaml_ctx
                        && prov.get(ki).is_some_and(|&p| {
                            prov_is_yaml_guarded(tree, p)
                                || matches!(p, TapeProvenance::Direct(cid)
                                if cid.as_node().is_some_and(|n| {
                                    matches!(
                                        tree.kind_of(n),
                                        Some(SyntaxKind::SEQUENCE | SyntaxKind::MAPPING)
                                    ) && cst_subtree_has_yaml_guard(tree, n)
                                }))
                        })
                    {
                        guards_out.push(child_path.clone());
                    }
                    if vi >= end {
                        break;
                    }
                    children.push((vi, child_path));
                    ki = tape.next_sibling(vi);
                }
                stack.extend(children.into_iter().rev());
            }
            Some(NodeKind::Array) => {
                let (mut ci, mut i, mut children) = (idx + 1, 0usize, Vec::new());
                while ci < end {
                    children.push((ci, join_pointer(&path, &format!("{i}"))));
                    ci = tape.next_sibling(ci);
                    i += 1;
                }
                stack.extend(children.into_iter().rev());
            }
            _ => {}
        }
    }
    Ok(())
}

fn cst_node_has_yaml_guard(tree: &CstTree, n: NodeId) -> bool {
    let is_y = |k| matches!(k, Some(SyntaxKind::YAML_ALIAS | SyntaxKind::YAML_MERGE_KEY));
    is_y(tree.kind_of(n))
        || tree.children_of(n).iter().any(|&c| {
            c.as_token().is_some_and(|t| {
                tree.token(t).is_some_and(|tk| {
                    matches!(tk.token_kind(), TokenKind::ANCHOR | TokenKind::ALIAS)
                })
            }) || c.as_node().is_some_and(|cn| is_y(tree.kind_of(cn)))
        })
}

fn cst_subtree_has_yaml_guard(tree: &CstTree, root: NodeId) -> bool {
    let mut stack = vec![root];
    while let Some(n) = stack.pop() {
        if cst_node_has_yaml_guard(tree, n) {
            return true;
        }
        stack.extend(tree.children_of(n).iter().filter_map(|c| c.as_node()));
    }
    false
}

fn prov_is_yaml_guarded(tree: &CstTree, p: TapeProvenance) -> bool {
    match p {
        TapeProvenance::YamlAlias { .. } | TapeProvenance::YamlInherited { .. } => true,
        TapeProvenance::Direct(cid) => cid.as_node().is_some_and(|nid| {
            let p = tree.parent_of(nid);
            cst_node_has_yaml_guard(tree, nid)
                || (!p.is_none()
                    && matches!(
                        tree.kind_of(p),
                        Some(SyntaxKind::ENTRY | SyntaxKind::YAML_MERGE_KEY)
                    )
                    && cst_node_has_yaml_guard(tree, p))
        }),
    }
}

fn pointer_overlaps(a: &str, b: &str) -> bool {
    a == b
        || a.is_empty()
        || b.is_empty()
        || (a.len() > b.len() && a.starts_with(b) && a.as_bytes()[b.len()] == b'/')
        || (b.len() > a.len() && b.starts_with(a) && b.as_bytes()[a.len()] == b'/')
}

// Recursive 3-Way Structural Merge Planner

struct PlannedConflict {
    conflict: MergeConflict,
    theirs_op: Option<DiffOp>,
    theirs_array_remove: Option<(Vec<String>, usize)>,
}

struct MergePlan<'a> {
    opts: &'a MergeOptions<'a>,
    clean_ops: Vec<DiffOp>,
    clean_array_removes: Vec<(Vec<String>, usize)>,
    conflicts: Vec<PlannedConflict>,
}

impl<'a> MergePlan<'a> {
    fn new(opts: &'a MergeOptions<'a>) -> Self {
        Self {
            opts,
            clean_ops: Vec::new(),
            clean_array_removes: Vec::new(),
            conflicts: Vec::new(),
        }
    }

    fn finalize(
        self,
        strategy: ConflictStrategy,
    ) -> (Vec<DiffOp>, Vec<MergeConflict>, Vec<String>) {
        let mut all_touched: Vec<String> = self
            .clean_ops
            .iter()
            .map(|op| String::from(op_primary_path(op)))
            .collect();
        all_touched.extend(
            self.clean_array_removes
                .iter()
                .map(|(p, i)| join_pointer(&encode_pointer(p), &format!("{i}"))),
        );
        all_touched.extend(self.conflicts.iter().map(|c| c.conflict.path.clone()));

        let (mut ops, mut removes, mut unresolved) =
            (self.clean_ops, self.clean_array_removes, Vec::new());
        for item in self.conflicts {
            match strategy {
                ConflictStrategy::Ours => {}
                ConflictStrategy::Theirs => {
                    if let Some(op) = item.theirs_op {
                        ops.push(op);
                    }
                    if let Some(rem) = item.theirs_array_remove {
                        removes.push(rem);
                    }
                }
                ConflictStrategy::Fail | ConflictStrategy::Markers => {
                    unresolved.push(item.conflict)
                }
            }
        }
        removes.sort_by(|a, b| {
            Reverse(a.0.len())
                .cmp(&Reverse(b.0.len()))
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| b.1.cmp(&a.1))
        });
        for (parent, idx) in &removes {
            ops.push(DiffOp::Remove {
                path: join_pointer(&encode_pointer(parent), &format!("{idx}")),
            });
        }
        if !unresolved.is_empty() && !removes.is_empty() {
            for c in &mut unresolved {
                if let Ok(mut segs) = decode_pointer(&c.path) {
                    for (parent, r_idx) in &removes {
                        if segs.len() > parent.len()
                            && segs[..parent.len()] == parent[..]
                            && let Some(idx) = parse_rfc6901_index(&segs[parent.len()])
                            && idx > *r_idx
                        {
                            segs[parent.len()] = format!("{}", idx - 1);
                        }
                    }
                    c.path = encode_pointer(&segs);
                }
            }
        }
        (ops, unresolved, all_touched)
    }

    fn push_conflict(
        &mut self,
        path: &str,
        kind: ConflictKind,
        [base, ours, theirs]: [Option<&DiffValue>; 3],
        message: String,
        theirs_array_remove: Option<(Vec<String>, usize)>,
    ) {
        let theirs_op = theirs_array_remove
            .is_none()
            .then(|| make_transition_op(path, ours, theirs))
            .flatten();
        self.conflicts.push(PlannedConflict {
            conflict: MergeConflict {
                path: String::from(path),
                kind,
                base: base.cloned(),
                ours: ours.cloned(),
                theirs: theirs.cloned(),
                message,
            },
            theirs_op,
            theirs_array_remove,
        });
    }

    fn merge_node(
        &mut self,
        path: &str,
        base: Option<&DiffValue>,
        ours: Option<&DiffValue>,
        theirs: Option<&DiffValue>,
        depth: usize,
    ) -> Result<(), MergeError> {
        if depth > self.opts.max_depth {
            return Err(MergeError::DepthExceeded);
        }
        if opt_eq(ours, theirs) || opt_eq(theirs, base) {
            return Ok(());
        }
        if opt_eq(ours, base) {
            if let (Some(DiffValue::Object(oo)), Some(DiffValue::Object(to))) = (ours, theirs) {
                return self.merge_objects(path, oo, oo, to, depth);
            }
            if let (Some(DiffValue::Array(oa)), Some(DiffValue::Array(ta)), Some(k)) =
                (ours, theirs, self.opts.array_key)
                && let (Some(om), Some(tm)) = (
                    KeyedIndex::build(oa, k, KEYED_SEED),
                    KeyedIndex::build(ta, k, KEYED_SEED),
                )
            {
                return self.merge_keyed_arrays(path, (oa, &om), (oa, &om), (ta, &tm), depth);
            }
            if let Some(op) = make_transition_op(path, ours, theirs) {
                self.clean_ops.push(op);
            }
            return Ok(());
        }
        match (base, ours, theirs) {
            (Some(bv), None, Some(tv)) => self.push_conflict(
                path,
                ConflictKind::DeleteModify,
                [Some(bv), None, Some(tv)],
                format!("ours deleted {path:?} while theirs modified it"),
                None,
            ),
            (Some(bv), Some(ov), None) => self.push_conflict(
                path,
                ConflictKind::DeleteModify,
                [Some(bv), Some(ov), None],
                format!("ours modified {path:?} while theirs deleted it"),
                None,
            ),
            (None, Some(ov), Some(tv)) => self.push_conflict(
                path,
                ConflictKind::AddAdd,
                [None, Some(ov), Some(tv)],
                format!("both ours and theirs added {path:?} with different values"),
                None,
            ),
            (
                Some(DiffValue::Object(bo)),
                Some(DiffValue::Object(oo)),
                Some(DiffValue::Object(to)),
            ) => return self.merge_objects(path, bo, oo, to, depth),
            (
                Some(DiffValue::Array(ba)),
                Some(DiffValue::Array(oa)),
                Some(DiffValue::Array(ta)),
            ) => return self.merge_arrays(path, ba, oa, ta, depth),
            (Some(bv), Some(ov), Some(tv)) => {
                let (kind, msg) = if bv.kind_tag() != ov.kind_tag()
                    || bv.kind_tag() != tv.kind_tag()
                    || ov.kind_tag() != tv.kind_tag()
                {
                    (
                        ConflictKind::TypeChange,
                        format!("conflicting structural type change at {path:?}"),
                    )
                } else {
                    (
                        ConflictKind::ModifyModify,
                        format!("both ours and theirs modified {path:?} to different values"),
                    )
                };
                self.push_conflict(path, kind, [Some(bv), Some(ov), Some(tv)], msg, None);
            }
            _ => {}
        }
        Ok(())
    }

    fn merge_objects(
        &mut self,
        path: &str,
        base: &[(String, DiffValue)],
        ours: &[(String, DiffValue)],
        theirs: &[(String, DiffValue)],
        depth: usize,
    ) -> Result<(), MergeError> {
        let mb: BTreeMap<&str, &DiffValue> = base.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let mo: BTreeMap<&str, &DiffValue> = ours.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let mt: BTreeMap<&str, &DiffValue> = theirs.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let mut seen = BTreeSet::new();
        for (k, _) in ours.iter().chain(base.iter()).chain(theirs.iter()) {
            if seen.insert(k.as_str()) {
                self.merge_node(
                    &join_pointer(path, k),
                    mb.get(k.as_str()).copied(),
                    mo.get(k.as_str()).copied(),
                    mt.get(k.as_str()).copied(),
                    depth + 1,
                )?;
            }
        }
        Ok(())
    }

    fn merge_arrays(
        &mut self,
        path: &str,
        base: &[DiffValue],
        ours: &[DiffValue],
        theirs: &[DiffValue],
        depth: usize,
    ) -> Result<(), MergeError> {
        if let Some(k) = self.opts.array_key
            && let (Some(bm), Some(om), Some(tm)) = (
                KeyedIndex::build(base, k, KEYED_SEED),
                KeyedIndex::build(ours, k, KEYED_SEED),
                KeyedIndex::build(theirs, k, KEYED_SEED),
            )
        {
            return self.merge_keyed_arrays(path, (base, &bm), (ours, &om), (theirs, &tm), depth);
        }
        let (bv, ov, tv) = (
            DiffValue::Array(base.to_vec()),
            DiffValue::Array(ours.to_vec()),
            DiffValue::Array(theirs.to_vec()),
        );
        self.push_conflict(
            path,
            ConflictKind::ArrayConcurrentEdit,
            [Some(&bv), Some(&ov), Some(&tv)],
            format!("concurrent edits to ordered array at {path:?} (configure array_key for keyed merge)"),
            None,
        );
        Ok(())
    }

    fn merge_keyed_arrays(
        &mut self,
        path: &str,
        (base, bm): (&[DiffValue], &KeyedIndex<'_>),
        (ours, om): (&[DiffValue], &KeyedIndex<'_>),
        (theirs, tm): (&[DiffValue], &KeyedIndex<'_>),
        depth: usize,
    ) -> Result<(), MergeError> {
        let arr_segs = decode_pointer(path)?;
        for (o_idx, &(ok, oh)) in om.keys.iter().enumerate() {
            let (b, t, ov) = (
                bm.find(ok, oh).map(|i| &base[i]),
                tm.find(ok, oh).map(|i| &theirs[i]),
                &ours[o_idx],
            );
            let ep = join_pointer(path, &format!("{o_idx}"));
            match (b, t) {
                (Some(bv), Some(tv)) => {
                    self.merge_node(&ep, Some(bv), Some(ov), Some(tv), depth + 1)?
                }
                (Some(bv), None) if ov.semantically_eq(bv) => {
                    self.clean_array_removes.push((arr_segs.clone(), o_idx))
                }
                (Some(bv), None) => self.push_conflict(
                    &ep,
                    ConflictKind::DeleteModify,
                    [Some(bv), Some(ov), None],
                    format!("ours modified keyed item at {ep:?} while theirs deleted it"),
                    Some((arr_segs.clone(), o_idx)),
                ),
                (None, Some(tv)) if !ov.semantically_eq(tv) => self.push_conflict(
                    &ep,
                    ConflictKind::AddAdd,
                    [None, Some(ov), Some(tv)],
                    format!("both sides added keyed item at {ep:?} with different values"),
                    None,
                ),
                _ => {}
            }
        }
        for (t_idx, &(tk, th)) in tm.keys.iter().enumerate() {
            if om.find(tk, th).is_some() {
                continue;
            }
            let tv = &theirs[t_idx];
            if let Some(bi) = bm.find(tk, th) {
                if !tv.semantically_eq(&base[bi]) {
                    self.push_conflict(
                        &join_pointer(path, "-"),
                        ConflictKind::DeleteModify,
                        [Some(&base[bi]), None, Some(tv)],
                        format!("ours deleted keyed item in {path:?} while theirs modified it"),
                        None,
                    );
                }
            } else {
                self.clean_ops.push(DiffOp::Add {
                    path: join_pointer(path, "-"),
                    value: tv.clone(),
                });
            }
        }
        Ok(())
    }
}

fn make_transition_op(
    path: &str,
    ours: Option<&DiffValue>,
    theirs: Option<&DiffValue>,
) -> Option<DiffOp> {
    match (ours, theirs) {
        (Some(ov), Some(tv)) => Some(DiffOp::Replace {
            path: String::from(path),
            old_value: Some(ov.clone()),
            value: tv.clone(),
        }),
        (None, Some(tv)) => Some(DiffOp::Add {
            path: String::from(path),
            value: tv.clone(),
        }),
        (Some(_), None) => Some(DiffOp::Remove {
            path: String::from(path),
        }),
        (None, None) => None,
    }
}

#[inline]
fn opt_eq(a: Option<&DiffValue>, b: Option<&DiffValue>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => x.semantically_eq(y),
        _ => false,
    }
}

// Git-Style Conflict Marker Rendering

fn render_conflict_markers(src: &[u8], format: FormatId, conflicts: &[MergeConflict]) -> Vec<u8> {
    let (mut repls, mut unplaced) = (Vec::new(), Vec::new());
    if let Ok(mut session) = EditSession::parse(src, format) {
        for c in conflicts {
            if let Some((s, e)) = locate_conflict_line_range(&mut session, src, &c.path) {
                repls.push((s, e, format_marker_block(c, &src[s..e])));
            } else {
                unplaced.push(c);
            }
        }
    } else {
        unplaced.extend(conflicts.iter());
    }
    repls.sort_by_key(|&(s, e, _)| (s, e));
    let (mut out, mut cursor) = (Vec::with_capacity(src.len() + conflicts.len() * 96), 0usize);
    for (s, e, block) in repls {
        if s >= cursor {
            out.extend_from_slice(&src[cursor..s]);
            cursor = e;
        }
        out.extend_from_slice(&block);
    }
    out.extend_from_slice(&src[cursor..]);
    if !unplaced.is_empty() {
        if !out.is_empty() && !out.ends_with(b"\n") {
            out.push(b'\n');
        }
        for c in unplaced {
            out.extend_from_slice(&format_marker_block(c, b""));
        }
    }
    out
}

fn locate_conflict_line_range(
    session: &mut EditSession,
    src: &[u8],
    pointer: &str,
) -> Option<(usize, usize)> {
    let segs = decode_pointer(pointer).ok()?;
    let (_, cur) = resolve_cst_steps(session, &segs, pointer).ok()?;
    let t = session.tree();
    let p = t.parent_of(cur);
    let target = if !p.is_none() && t.kind_of(p).is_some_and(SyntaxKind::is_entry_or_item) {
        p
    } else {
        cur
    };
    let (lo, hi) = (
        t.token(t.first_token(target)?)?.span,
        t.token(t.last_token(target)?)?.span,
    );
    if lo.is_synth() || hi.is_synth() {
        return None;
    }
    let s = (lo.offset() as usize).min(src.len());
    let e = (hi.offset() as usize)
        .saturating_add(hi.len() as usize)
        .min(src.len());
    let ls = src[..s]
        .iter()
        .rposition(|&b| b == b'\n')
        .map_or(0, |i| i + 1);
    let le = src[e..]
        .iter()
        .position(|&b| b == b'\n')
        .map_or(src.len(), |r| e + r + 1);
    Some((ls, le))
}

fn format_marker_block(c: &MergeConflict, ours_slice: &[u8]) -> Vec<u8> {
    let mut b = Vec::new();
    let push_val = |out: &mut Vec<u8>, v: &DiffValue| {
        out.extend_from_slice(v.to_display_json().as_bytes());
        out.push(b'\n');
    };
    let hdr = if c.path.is_empty() {
        String::from("<<<<<<< ours\n")
    } else {
        format!("<<<<<<< ours ({})\n", c.path)
    };
    b.extend_from_slice(hdr.as_bytes());
    if !ours_slice.is_empty() {
        b.extend_from_slice(ours_slice);
        if !ours_slice.ends_with(b"\n") {
            b.push(b'\n');
        }
    } else if let Some(ref ov) = c.ours {
        push_val(&mut b, ov);
    }
    if let Some(ref bv) = c.base {
        b.extend_from_slice(b"||||||| base\n");
        push_val(&mut b, bv);
    }
    b.extend_from_slice(b"=======\n");
    if let Some(ref tv) = c.theirs {
        push_val(&mut b, tv);
    }
    b.extend_from_slice(b">>>>>>> theirs\n");
    b
}
