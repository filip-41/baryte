//! Guarded semistructured 3-way `(base, ours, theirs)` CST merge (`no_std + alloc`,
//! `#![forbid(unsafe_code)]`).
//!
//! Merges concurrent revisions over JSON / JSONC / JSON5, YAML, and XML while preserving comments,
//! indentation, key order, and untouched bytes from `ours` via
//! [`EditSession`](crate::ops::edit::EditSession). Enforces
//! conservative safety guards against silent merge corruption:
//! - **Duplicate-key guard:** refuses silent corruption when any input (or merged output) contains
//!   duplicate normalized object/mapping keys.
//! - **YAML anchor / alias / merge-key guard:** refuses mutations that would silently unshare or
//!   corrupt `&anchor`, `*alias`, or `<<` merge-key regions while allowing unrelated sibling edits
//!   to preserve anchors intact.
//! - **Non-commutative ordered-array guard:** detects concurrent edits to ordered arrays as
//!   conflicts unless an explicit `array_key` enables primary-key object-array merging.
//! - **Type-change & delete/modify guards:** surfaces structural type changes, add/add collisions,
//!   and delete/modify hazards as structured [`MergeConflict`] records.

#![forbid(unsafe_code)]

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::model::cst::editor::TapeProvenance;
use crate::model::cst::tree::{CstTree, NodeId};
use crate::model::cst::{SyntaxKind, TokenKind};
use crate::model::{NodeKind, TreeTape};
use crate::ops::diff::patch::{apply_patch_to_session, apply_patch_value};
use crate::ops::diff::{
    DEFAULT_MAX_DEPTH, DiffOp, DiffValue, MergeError, decode_pointer, decode_tape_key,
    encode_pointer, join_pointer,
};
use crate::ops::edit::{EditOptions, EditSession, EditStep, EditTarget, FormatId};

/// Strategy controlling how detected 3-way merge conflicts are resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConflictStrategy {
    /// Leave conflicts unresolved, returning [`MergeResult::Conflicts`] whose `output` holds
    /// `ours` with all non-conflicting `theirs` edits applied.
    #[default]
    Fail,
    /// Resolve every conflict in favor of `ours`, returning [`MergeResult::Clean`].
    Ours,
    /// Resolve every conflict in favor of `theirs`, returning [`MergeResult::Clean`].
    Theirs,
    /// Render git-style conflict markers (`<<<<<<< ours` / `=======` / `>>>>>>> theirs`) into
    /// [`MergeResult::Conflicts::output`].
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
    /// One or both sides changed the node's structural kind incompatibly (e.g. object vs scalar).
    TypeChange,
    /// Both sides concurrently modified a non-commutative ordered array (no `array_key`).
    ArrayConcurrentEdit,
    /// Duplicate object/mapping key encountered.
    DuplicateKey,
    /// YAML anchor, alias, or merge-key safety guard triggered.
    YamlAnchorGuard,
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
    /// Optional primary-key field name enabling `O(N)` keyed object-array 3-way merging
    /// (e.g. `Some("id")`).
    pub array_key: Option<&'a str>,
    /// Refuse merge when any input or merged output contains duplicate object/mapping keys
    /// (default: `true`).
    pub guard_duplicate_keys: bool,
    /// Refuse silent unsharing or mutation across YAML anchors, aliases, or `<<` merge keys
    /// (default: `true`).
    pub guard_yaml_anchors: bool,
    /// Commit options passed to [`EditSession::commit`] when rendering the merged CST.
    pub edit_options: EditOptions,
    /// Maximum container nesting depth (default: [`DEFAULT_MAX_DEPTH`]).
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
        /// Best-effort merged bytes (preserving comments & non-conflicting edits from `ours`, or
        /// containing git-style conflict markers under [`ConflictStrategy::Markers`]).
        output: Vec<u8>,
        /// Ordered list of all detected conflicts.
        conflicts: Vec<MergeConflict>,
    },
}

/// Performs a semantic 3-way merge over `(base, ours, theirs)` [`DiffValue`]s, returning the
/// merged value and any detected [`MergeConflict`]s (resolved according to `opts.strategy`).
pub fn merge_values(
    base: &DiffValue,
    ours: &DiffValue,
    theirs: &DiffValue,
    opts: &MergeOptions<'_>,
) -> Result<(DiffValue, Vec<MergeConflict>), MergeError> {
    let mut plan = MergePlan::new(opts);
    plan.merge_node("", Some(base), Some(ours), Some(theirs), 0)?;

    let mut ops = plan.clean_ops;
    let mut unresolved = Vec::new();
    for item in plan.conflicts {
        match opts.strategy {
            ConflictStrategy::Ours => {}
            ConflictStrategy::Theirs => {
                if let Some(op) = item.theirs_op {
                    ops.push(op);
                }
            }
            ConflictStrategy::Fail | ConflictStrategy::Markers => {
                unresolved.push(item.conflict);
            }
        }
    }

    let merged = apply_patch_value(ours, &ops)?;
    Ok((merged, unresolved))
}

/// Performs a guarded, lossless semistructured 3-way CST merge of `(base, ours, theirs)` in
/// `format` (JSON, JSONC, JSON5, YAML, or XML).
///
/// Commutative non-overlapping object/attribute edits merge cleanly onto `ours`'s [`EditSession`],
/// preserving comments, indentation, key order, and untargeted bytes verbatim while bringing in
/// new entries from `theirs`. Identical concurrent edits (`ours == theirs`) auto-resolve cleanly.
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

    // 1. Pre-merge duplicate-key safety guard on all three revisions.
    if opts.guard_duplicate_keys {
        check_session_duplicate_keys(&base_session, format, "base")?;
        check_session_duplicate_keys(&ours_session, format, "ours")?;
        check_session_duplicate_keys(&theirs_session, format, "theirs")?;
    }

    // 2. Identity fast paths (after duplicate-key validation).
    if ours == theirs || base == theirs {
        return Ok(MergeResult::Clean(ours.to_vec()));
    }
    if base == ours {
        return Ok(MergeResult::Clean(theirs.to_vec()));
    }

    // 3. Project semantic values & provenance from all three CSTs.
    let (base_val, base_guard_paths) =
        project_value_and_yaml_guards(&base_session, format, opts.guard_yaml_anchors)?;
    let (ours_val, ours_guard_paths) =
        project_value_and_yaml_guards(&ours_session, format, opts.guard_yaml_anchors)?;
    let (theirs_val, theirs_guard_paths) =
        project_value_and_yaml_guards(&theirs_session, format, opts.guard_yaml_anchors)?;

    // 4. Plan 3-way structural merge edits relative to `ours`.
    let mut plan = MergePlan::new(opts);
    plan.merge_node("", Some(&base_val), Some(&ours_val), Some(&theirs_val), 0)?;

    // 5. Collect final edits and unresolved conflicts according to strategy.
    let mut ops_to_apply = plan.clean_ops;
    let mut unresolved: Vec<MergeConflict> = Vec::new();
    let mut all_touched_paths: Vec<String> = Vec::new();

    for op in &ops_to_apply {
        all_touched_paths.push(op_primary_path(op));
    }
    for item in plan.conflicts {
        all_touched_paths.push(item.conflict.path.clone());
        match opts.strategy {
            ConflictStrategy::Ours => {}
            ConflictStrategy::Theirs => {
                if let Some(op) = item.theirs_op {
                    ops_to_apply.push(op);
                }
            }
            ConflictStrategy::Fail | ConflictStrategy::Markers => {
                unresolved.push(item.conflict);
            }
        }
    }

    // 6. YAML alias/anchor/merge-key safety guard on all mutated/conflicting paths.
    if format == FormatId::Yaml && opts.guard_yaml_anchors {
        let mut combined_guards = BTreeSet::new();
        combined_guards.extend(base_guard_paths);
        combined_guards.extend(ours_guard_paths);
        combined_guards.extend(theirs_guard_paths);

        if !combined_guards.is_empty() {
            for touched in &all_touched_paths {
                if let Some(guarded) = find_overlapping_guard(&combined_guards, touched) {
                    return Err(MergeError::YamlAnchorGuard {
                        path: if touched.is_empty() {
                            guarded
                        } else {
                            touched.clone()
                        },
                        reason: "concurrent edit touches a YAML anchor, alias, or merge-key subtree",
                    });
                }
            }
        }
    }

    // 7. Apply merged edits onto `ours`'s lossless CST session.
    ours_session.set_comment_policy(opts.edit_options.comment_policy);
    ours_session.set_edit_anchors(if format == FormatId::Yaml && opts.guard_yaml_anchors {
        false
    } else {
        opts.edit_options.edit_anchors
    });

    apply_patch_to_session(&mut ours_session, &ops_to_apply)?;

    let mut commit_opts = opts.edit_options;
    if format == FormatId::Yaml && opts.guard_yaml_anchors {
        commit_opts.edit_anchors = false;
    }
    let committed = ours_session.commit(commit_opts)?;

    // 8. Post-merge duplicate-key verification on clean output (per paper Stage 4!).
    if opts.guard_duplicate_keys && unresolved.is_empty() {
        let verify_session = EditSession::parse(&committed.bytes, format)?;
        check_session_duplicate_keys(&verify_session, format, "merged")?;
    }

    if unresolved.is_empty() {
        Ok(MergeResult::Clean(committed.bytes))
    } else if opts.strategy == ConflictStrategy::Markers {
        let marked = render_conflict_markers(&committed.bytes, format, &unresolved);
        Ok(MergeResult::Conflicts {
            output: marked,
            conflicts: unresolved,
        })
    } else {
        Ok(MergeResult::Conflicts {
            output: committed.bytes,
            conflicts: unresolved,
        })
    }
}

fn op_primary_path(op: &DiffOp) -> String {
    match op {
        DiffOp::Add { path, .. }
        | DiffOp::Remove { path }
        | DiffOp::Replace { path, .. }
        | DiffOp::Move { path, .. }
        | DiffOp::Copy { path, .. }
        | DiffOp::Test { path, .. } => path.clone(),
    }
}

// ============================================================================
// Duplicate-Key Safety Guard (Pre- & Post-Merge)
// ============================================================================

fn check_session_duplicate_keys(
    session: &EditSession,
    format: FormatId,
    revision: &'static str,
) -> Result<(), MergeError> {
    #[cfg(feature = "fmt-yaml")]
    if format == FormatId::Yaml {
        let (tape, _, _) = crate::formats::yaml::cst::project_yaml_tape_with_policy(
            session.tree(),
            crate::formats::yaml::cst::DuplicateKeyPolicy::All,
        )?;
        return check_tape_duplicate_keys(&tape, revision);
    }
    let _ = format;
    let (tape, _, _) = session.project_tape()?;
    check_tape_duplicate_keys(&tape, revision)
}

fn check_tape_duplicate_keys(
    tape: &TreeTape<'_>,
    revision: &'static str,
) -> Result<(), MergeError> {
    if tape.nodes().is_empty() {
        return Ok(());
    }
    let mut stack: Vec<(usize, String)> = vec![(0, String::new())];
    let mut buf = Vec::new();
    while let Some((idx, path)) = stack.pop() {
        let Some(&node) = tape.nodes().get(idx) else {
            continue;
        };
        match node.kind() {
            Some(NodeKind::Object) => {
                let end = idx
                    .saturating_add(node.n() as usize)
                    .min(tape.nodes().len());
                let mut seen: BTreeSet<String> = BTreeSet::new();
                let mut ki = idx + 1;
                let mut children = Vec::new();
                while ki < end {
                    let key = decode_tape_key(tape, ki, &mut buf);
                    if !seen.insert(key.clone()) {
                        return Err(MergeError::DuplicateKey {
                            revision,
                            path,
                            key,
                        });
                    }
                    let vi = tape.next_sibling(ki);
                    if vi >= end {
                        break;
                    }
                    children.push((vi, join_pointer(&path, &key)));
                    ki = tape.next_sibling(vi);
                }
                for child in children.into_iter().rev() {
                    stack.push(child);
                }
            }
            Some(NodeKind::Array) => {
                let end = idx
                    .saturating_add(node.n() as usize)
                    .min(tape.nodes().len());
                let mut ci = idx + 1;
                let mut elem_idx = 0usize;
                let mut children = Vec::new();
                while ci < end {
                    children.push((ci, join_pointer(&path, &format!("{elem_idx}"))));
                    ci = tape.next_sibling(ci);
                    elem_idx += 1;
                }
                for child in children.into_iter().rev() {
                    stack.push(child);
                }
            }
            _ => {}
        }
    }
    Ok(())
}

// ============================================================================
// YAML Anchor / Alias / Merge-Key Safety Guard
// ============================================================================

fn project_value_and_yaml_guards(
    session: &EditSession,
    format: FormatId,
    collect_yaml_guards: bool,
) -> Result<(DiffValue, Vec<String>), MergeError> {
    let (tape, _, prov) = session.project_tape()?;
    let val = if tape.nodes().is_empty() {
        DiffValue::Null
    } else {
        DiffValue::from_tape(&tape, 0)
    };
    let mut guards = Vec::new();
    if format == FormatId::Yaml && collect_yaml_guards && !tape.nodes().is_empty() {
        collect_yaml_guarded_paths(session.tree(), &tape, &prov, &mut guards);
    }
    Ok((val, guards))
}

fn collect_yaml_guarded_paths(
    tree: &CstTree,
    tape: &TreeTape<'_>,
    prov: &[TapeProvenance],
    out: &mut Vec<String>,
) {
    let mut stack: Vec<(usize, String)> = vec![(0, String::new())];
    let mut buf = Vec::new();

    while let Some((idx, path)) = stack.pop() {
        let Some(&node) = tape.nodes().get(idx) else {
            continue;
        };
        if let Some(&p) = prov.get(idx) {
            match p {
                TapeProvenance::YamlAlias { .. } | TapeProvenance::YamlInherited { .. } => {
                    out.push(path.clone());
                }
                TapeProvenance::Direct(cid) => {
                    if let Some(nid) = cid.as_node()
                        && cst_node_has_yaml_anchor_or_alias_or_merge(tree, nid)
                    {
                        out.push(path.clone());
                    }
                }
            }
        }
        match node.kind() {
            Some(NodeKind::Object) => {
                let end = idx
                    .saturating_add(node.n() as usize)
                    .min(tape.nodes().len());
                let mut ki = idx + 1;
                let mut children = Vec::new();
                while ki < end {
                    let key = decode_tape_key(tape, ki, &mut buf);
                    let vi = tape.next_sibling(ki);
                    if vi >= end {
                        break;
                    }
                    children.push((vi, join_pointer(&path, &key)));
                    ki = tape.next_sibling(vi);
                }
                for child in children.into_iter().rev() {
                    stack.push(child);
                }
            }
            Some(NodeKind::Array) => {
                let end = idx
                    .saturating_add(node.n() as usize)
                    .min(tape.nodes().len());
                let mut ci = idx + 1;
                let mut elem_idx = 0usize;
                let mut children = Vec::new();
                while ci < end {
                    children.push((ci, join_pointer(&path, &format!("{elem_idx}"))));
                    ci = tape.next_sibling(ci);
                    elem_idx += 1;
                }
                for child in children.into_iter().rev() {
                    stack.push(child);
                }
            }
            _ => {}
        }
    }
}

fn cst_node_has_yaml_anchor_or_alias_or_merge(tree: &CstTree, nid: NodeId) -> bool {
    if matches!(
        tree.kind_of(nid),
        Some(SyntaxKind::YAML_ALIAS | SyntaxKind::YAML_MERGE_KEY)
    ) {
        return true;
    }
    // Check direct child tokens on `nid` (and on its parent `ENTRY` if `nid` is a value).
    for &c in tree.children_of(nid) {
        if let Some(tid) = c.as_token()
            && tree
                .token(tid)
                .is_some_and(|t| matches!(t.token_kind(), TokenKind::ANCHOR | TokenKind::ALIAS))
        {
            return true;
        }
        if let Some(cn) = c.as_node()
            && matches!(
                tree.kind_of(cn),
                Some(SyntaxKind::YAML_ALIAS | SyntaxKind::YAML_MERGE_KEY)
            )
        {
            return true;
        }
    }
    false
}

fn pointer_overlaps(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    if a.is_empty() || b.is_empty() {
        return true;
    }
    (a.len() > b.len() && a.starts_with(b) && a.as_bytes()[b.len()] == b'/')
        || (b.len() > a.len() && b.starts_with(a) && b.as_bytes()[a.len()] == b'/')
}

fn find_overlapping_guard(guards: &BTreeSet<String>, touched: &str) -> Option<String> {
    for g in guards {
        if pointer_overlaps(g, touched) {
            return Some(g.clone());
        }
    }
    None
}

// ============================================================================
// Recursive 3-Way Structural Merge Planner
// ============================================================================

struct PlannedConflict {
    conflict: MergeConflict,
    theirs_op: Option<DiffOp>,
}

struct MergePlan<'a> {
    opts: &'a MergeOptions<'a>,
    clean_ops: Vec<DiffOp>,
    conflicts: Vec<PlannedConflict>,
}

impl<'a> MergePlan<'a> {
    fn new(opts: &'a MergeOptions<'a>) -> Self {
        Self {
            opts,
            clean_ops: Vec::new(),
            conflicts: Vec::new(),
        }
    }

    fn push_conflict(
        &mut self,
        path: &str,
        kind: ConflictKind,
        base: Option<&DiffValue>,
        ours: Option<&DiffValue>,
        theirs: Option<&DiffValue>,
        message: String,
    ) {
        let theirs_op = match (ours, theirs) {
            (Some(_), Some(tv)) => Some(DiffOp::Replace {
                path: String::from(path),
                old_value: ours.cloned(),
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
        };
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

        // Case 0: `ours == theirs` (identical concurrent edits or both absent) -> auto-resolve!
        if opt_semantically_eq(ours, theirs) {
            return Ok(());
        }

        // Case 1: `theirs == base` (only `ours` changed) -> keep `ours` untouched!
        if opt_semantically_eq(theirs, base) {
            return Ok(());
        }

        // Case 2: `ours == base` (only `theirs` changed) -> apply minimal edits from `theirs`!
        if opt_semantically_eq(ours, base) {
            match (ours, theirs) {
                (Some(DiffValue::Object(oo)), Some(DiffValue::Object(to))) => {
                    // Recurse into objects so untouched keys keep `ours`'s exact comments & bytes!
                    return self.apply_object_theirs_only(path, oo, to, depth);
                }
                (Some(ov), Some(tv)) => {
                    self.clean_ops.push(DiffOp::Replace {
                        path: String::from(path),
                        old_value: Some(ov.clone()),
                        value: tv.clone(),
                    });
                }
                (None, Some(tv)) => {
                    self.clean_ops.push(DiffOp::Add {
                        path: String::from(path),
                        value: tv.clone(),
                    });
                }
                (Some(_), None) => {
                    self.clean_ops.push(DiffOp::Remove {
                        path: String::from(path),
                    });
                }
                (None, None) => {}
            }
            return Ok(());
        }

        // Case 3: Both `ours != base` and `theirs != base` and `ours != theirs`.
        match (base, ours, theirs) {
            // Delete / Modify conflict (either side deleted while the other modified).
            (Some(bv), None, Some(tv)) => {
                self.push_conflict(
                    path,
                    ConflictKind::DeleteModify,
                    Some(bv),
                    None,
                    Some(tv),
                    format!("ours deleted {path:?} while theirs modified it"),
                );
                Ok(())
            }
            (Some(bv), Some(ov), None) => {
                self.push_conflict(
                    path,
                    ConflictKind::DeleteModify,
                    Some(bv),
                    Some(ov),
                    None,
                    format!("ours modified {path:?} while theirs deleted it"),
                );
                Ok(())
            }
            // Add / Add conflict (absent in base, added differently on both sides).
            (None, Some(ov), Some(tv)) => {
                self.push_conflict(
                    path,
                    ConflictKind::AddAdd,
                    None,
                    Some(ov),
                    Some(tv),
                    format!("both ours and theirs added {path:?} with different values"),
                );
                Ok(())
            }
            // All three present: inspect structural kinds.
            (
                Some(DiffValue::Object(bo)),
                Some(DiffValue::Object(oo)),
                Some(DiffValue::Object(to)),
            ) => self.merge_objects(path, bo, oo, to, depth),
            (
                Some(DiffValue::Array(ba)),
                Some(DiffValue::Array(oa)),
                Some(DiffValue::Array(ta)),
            ) => self.merge_arrays(path, ba, oa, ta, depth),
            (Some(bv), Some(ov), Some(tv)) => {
                let kind = if bv.kind_tag() != ov.kind_tag()
                    || bv.kind_tag() != tv.kind_tag()
                    || ov.kind_tag() != tv.kind_tag()
                {
                    ConflictKind::TypeChange
                } else {
                    ConflictKind::ModifyModify
                };
                let msg = if kind == ConflictKind::TypeChange {
                    format!("conflicting structural type change at {path:?}")
                } else {
                    format!("both ours and theirs modified {path:?} to different values")
                };
                self.push_conflict(path, kind, Some(bv), Some(ov), Some(tv), msg);
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn apply_object_theirs_only(
        &mut self,
        path: &str,
        ours: &[(String, DiffValue)],
        theirs: &[(String, DiffValue)],
        depth: usize,
    ) -> Result<(), MergeError> {
        let map_o = entries_map(ours);
        let map_t = entries_map(theirs);
        let mut seen = BTreeSet::new();

        for (k, _) in ours {
            if !seen.insert(k.as_str()) {
                continue;
            }
            let child_path = join_pointer(path, k);
            let ov = map_o[k.as_str()];
            match map_t.get(k.as_str()) {
                Some(&tv) => {
                    self.merge_node(&child_path, Some(ov), Some(ov), Some(tv), depth + 1)?;
                }
                None => {
                    self.clean_ops.push(DiffOp::Remove { path: child_path });
                }
            }
        }
        for (k, _) in theirs {
            if !seen.insert(k.as_str()) {
                continue;
            }
            let child_path = join_pointer(path, k);
            let tv = map_t[k.as_str()];
            self.clean_ops.push(DiffOp::Add {
                path: child_path,
                value: tv.clone(),
            });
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
        let map_b = entries_map(base);
        let map_o = entries_map(ours);
        let map_t = entries_map(theirs);

        // Deterministic key order: `ours` keys first, then `base`-only, then `theirs`-only.
        let mut keys: Vec<&str> = Vec::with_capacity(ours.len() + theirs.len());
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        for (k, _) in ours.iter().chain(base.iter()).chain(theirs.iter()) {
            if seen.insert(k.as_str()) {
                keys.push(k.as_str());
            }
        }

        for k in keys {
            let child_path = join_pointer(path, k);
            self.merge_node(
                &child_path,
                map_b.get(k).copied(),
                map_o.get(k).copied(),
                map_t.get(k).copied(),
                depth + 1,
            )?;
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
        // Attempt primary-key keyed-array 3-way merge when `array_key` is configured and valid.
        if let Some(key_name) = self.opts.array_key
            && let (Some(bm), Some(om), Some(tm)) = (
                index_keyed_array(base, key_name),
                index_keyed_array(ours, key_name),
                index_keyed_array(theirs, key_name),
            )
        {
            return self.merge_keyed_arrays(path, base, ours, theirs, &bm, &om, &tm, depth);
        }

        // Unkeyed ordered array: non-commutative guard! Both sides modified the sequence differently.
        self.push_conflict(
            path,
            ConflictKind::ArrayConcurrentEdit,
            Some(&DiffValue::Array(base.to_vec())),
            Some(&DiffValue::Array(ours.to_vec())),
            Some(&DiffValue::Array(theirs.to_vec())),
            format!("concurrent edits to ordered array at {path:?} (configure array_key for keyed merge)"),
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn merge_keyed_arrays(
        &mut self,
        path: &str,
        base: &[DiffValue],
        ours: &[DiffValue],
        theirs: &[DiffValue],
        bm: &[KeyedEntry],
        om: &[KeyedEntry],
        tm: &[KeyedEntry],
        depth: usize,
    ) -> Result<(), MergeError> {
        let mut to_remove_ours: Vec<usize> = Vec::new();
        let mut to_add_theirs: Vec<&DiffValue> = Vec::new();

        // Phase 1: Inspect every row in `ours` (in-place field merges while indices are stable).
        for oe in om {
            let b_opt = find_keyed(bm, &oe.key).map(|e| &base[e.idx]);
            let t_opt = find_keyed(tm, &oe.key).map(|e| &theirs[e.idx]);
            let o_val = &ours[oe.idx];
            let elem_path = join_pointer(path, &format!("{}", oe.idx));

            match (b_opt, t_opt) {
                (Some(bv), Some(tv)) => {
                    self.merge_node(&elem_path, Some(bv), Some(o_val), Some(tv), depth + 1)?;
                }
                (Some(bv), None) => {
                    if o_val.semantically_eq(bv) {
                        to_remove_ours.push(oe.idx);
                    } else {
                        self.push_conflict(
                            &elem_path,
                            ConflictKind::DeleteModify,
                            Some(bv),
                            Some(o_val),
                            None,
                            format!(
                                "ours modified keyed item at {elem_path:?} while theirs deleted it"
                            ),
                        );
                    }
                }
                (None, None) => {}
                (None, Some(tv)) => {
                    if !o_val.semantically_eq(tv) {
                        self.push_conflict(
                            &elem_path,
                            ConflictKind::AddAdd,
                            None,
                            Some(o_val),
                            Some(tv),
                            format!(
                                "both sides added keyed item at {elem_path:?} with different values"
                            ),
                        );
                    }
                }
            }
        }

        // Phase 2: Inspect rows present in `theirs` but absent in `ours`.
        for te in tm {
            if find_keyed(om, &te.key).is_some() {
                continue;
            }
            let t_val = &theirs[te.idx];
            if let Some(be) = find_keyed(bm, &te.key) {
                let b_val = &base[be.idx];
                if !t_val.semantically_eq(b_val) {
                    let conflict_path = join_pointer(path, "-");
                    self.push_conflict(
                        &conflict_path,
                        ConflictKind::DeleteModify,
                        Some(b_val),
                        None,
                        Some(t_val),
                        format!("ours deleted keyed item in {path:?} while theirs modified it"),
                    );
                }
            } else {
                to_add_theirs.push(t_val);
            }
        }

        // Phase 3: Delete removed `ours` rows in descending index order so indices never shift.
        to_remove_ours.sort_unstable_by(|a, b| b.cmp(a));
        for idx in to_remove_ours {
            self.clean_ops.push(DiffOp::Remove {
                path: join_pointer(path, &format!("{idx}")),
            });
        }

        // Phase 4: Append brand-new `theirs` rows at `-`.
        for tv in to_add_theirs {
            self.clean_ops.push(DiffOp::Add {
                path: join_pointer(path, "-"),
                value: tv.clone(),
            });
        }

        Ok(())
    }
}

struct KeyedEntry {
    key: DiffValue,
    hash: u64,
    idx: usize,
}

fn index_keyed_array(items: &[DiffValue], key_name: &str) -> Option<Vec<KeyedEntry>> {
    const SEED: u64 = 0x517c_c1b7_2722_0a95;
    let mut out = Vec::with_capacity(items.len());
    for (idx, item) in items.iter().enumerate() {
        let kv = item.get_field(key_name)?;
        if !kv.is_scalar() {
            return None;
        }
        let hash = kv.content_hash(SEED);
        if out
            .iter()
            .any(|e: &KeyedEntry| e.hash == hash && e.key.semantically_eq(kv))
        {
            return None; // duplicate key in array
        }
        out.push(KeyedEntry {
            key: kv.clone(),
            hash,
            idx,
        });
    }
    Some(out)
}

fn find_keyed<'a>(entries: &'a [KeyedEntry], key: &DiffValue) -> Option<&'a KeyedEntry> {
    const SEED: u64 = 0x517c_c1b7_2722_0a95;
    let h = key.content_hash(SEED);
    entries
        .iter()
        .find(|e| e.hash == h && e.key.semantically_eq(key))
}

fn entries_map(entries: &[(String, DiffValue)]) -> BTreeMap<&str, &DiffValue> {
    let mut map = BTreeMap::new();
    for (k, v) in entries {
        map.insert(k.as_str(), v);
    }
    map
}

#[inline]
fn opt_semantically_eq(a: Option<&DiffValue>, b: Option<&DiffValue>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => x.semantically_eq(y),
        _ => false,
    }
}

// ============================================================================
// Git-Style Conflict Marker Rendering
// ============================================================================

fn render_conflict_markers(
    ours_merged_bytes: &[u8],
    format: FormatId,
    conflicts: &[MergeConflict],
) -> Vec<u8> {
    let Ok(mut session) = EditSession::parse(ours_merged_bytes, format) else {
        return append_fallback_markers(ours_merged_bytes, conflicts);
    };

    // Map each conflict to a byte-line range in `ours_merged_bytes` when resolvable.
    let mut replacements: Vec<(usize, usize, Vec<u8>)> = Vec::new();
    let mut unplaced: Vec<&MergeConflict> = Vec::new();

    for c in conflicts {
        if let Some((start, end)) =
            locate_conflict_line_range(&mut session, ours_merged_bytes, &c.path)
        {
            let ours_slice = &ours_merged_bytes[start..end];
            let block = format_marker_block(c, ours_slice);
            replacements.push((start, end, block));
        } else {
            unplaced.push(c);
        }
    }

    // Sort non-overlapping replacements; coalesce any overlapping line ranges safely.
    replacements.sort_by_key(|&(s, e, _)| (s, e));
    let mut out = Vec::with_capacity(ours_merged_bytes.len() + conflicts.len() * 96);
    let mut cursor = 0usize;
    for (start, end, block) in replacements {
        if start < cursor {
            // Overlapping line range already emitted; append marker block right after.
            out.extend_from_slice(&block);
            continue;
        }
        out.extend_from_slice(&ours_merged_bytes[cursor..start]);
        out.extend_from_slice(&block);
        cursor = end;
    }
    if cursor < ours_merged_bytes.len() {
        out.extend_from_slice(&ours_merged_bytes[cursor..]);
    }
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
    let mut owned_steps: Vec<String> = Vec::with_capacity(segs.len());
    let mut is_index: Vec<bool> = Vec::with_capacity(segs.len());
    let mut cur = session.resolve(EditTarget::Path(&[])).ok()?.as_node()?;

    for seg in &segs {
        let kind = session.tree().kind_of(cur);
        let as_idx = matches!(kind, Some(SyntaxKind::ARRAY | SyntaxKind::SEQUENCE));
        owned_steps.push(seg.clone());
        is_index.push(as_idx);
        let steps: Vec<EditStep<'_>> = owned_steps
            .iter()
            .zip(&is_index)
            .map(|(s, &idx)| {
                if idx {
                    EditStep::Index(s.parse::<usize>().unwrap_or(0))
                } else if let Some(attr) = s.strip_prefix('@') {
                    EditStep::Attr(attr)
                } else {
                    EditStep::Key(s.as_str())
                }
            })
            .collect();
        cur = session.resolve(EditTarget::Path(&steps)).ok()?.as_node()?;
    }

    // Walk up to enclosing MEMBER / ENTRY / ITEM so markers frame the full line cleanly.
    let target = {
        let parent = session.tree().parent_of(cur);
        if !parent.is_none()
            && session
                .tree()
                .kind_of(parent)
                .is_some_and(SyntaxKind::is_entry_or_item)
        {
            parent
        } else {
            cur
        }
    };

    let first_tok = session.tree().first_token(target)?;
    let last_tok = session.tree().last_token(target)?;
    let lo_span = session.tree().token(first_tok)?.span;
    let hi_span = session.tree().token(last_tok)?.span;
    if lo_span.is_synth() || hi_span.is_synth() {
        return None;
    }
    let raw_start = (lo_span.offset() as usize).min(src.len());
    let raw_end =
        ((hi_span.offset() as usize).saturating_add(hi_span.len() as usize)).min(src.len());

    // Expand to full enclosing line boundaries.
    let line_start = src[..raw_start]
        .iter()
        .rposition(|&b| b == b'\n')
        .map_or(0, |p| p + 1);
    let line_end = src[raw_end..]
        .iter()
        .position(|&b| b == b'\n')
        .map_or(src.len(), |rel| raw_end + rel + 1);
    Some((line_start, line_end))
}

fn format_marker_block(c: &MergeConflict, ours_slice: &[u8]) -> Vec<u8> {
    let mut block = Vec::new();
    let header = if c.path.is_empty() {
        String::from("<<<<<<< ours\n")
    } else {
        format!("<<<<<<< ours ({})\n", c.path)
    };
    block.extend_from_slice(header.as_bytes());
    if !ours_slice.is_empty() {
        block.extend_from_slice(ours_slice);
        if !ours_slice.ends_with(b"\n") {
            block.push(b'\n');
        }
    } else if let Some(ref ov) = c.ours {
        let s = ov.to_display_json();
        block.extend_from_slice(s.as_bytes());
        block.push(b'\n');
    }
    if let Some(ref bv) = c.base {
        block.extend_from_slice(b"||||||| base\n");
        let s = bv.to_display_json();
        block.extend_from_slice(s.as_bytes());
        block.push(b'\n');
    }
    block.extend_from_slice(b"=======\n");
    if let Some(ref tv) = c.theirs {
        let s = tv.to_display_json();
        block.extend_from_slice(s.as_bytes());
        block.push(b'\n');
    }
    block.extend_from_slice(b">>>>>>> theirs\n");
    let _ = encode_pointer(&[] as &[&str]);
    block
}

fn append_fallback_markers(src: &[u8], conflicts: &[MergeConflict]) -> Vec<u8> {
    let mut out = src.to_vec();
    if !out.is_empty() && !out.ends_with(b"\n") {
        out.push(b'\n');
    }
    for c in conflicts {
        out.extend_from_slice(&format_marker_block(c, b""));
    }
    out
}
