//! Guarded semistructured 3-way `(base, ours, theirs)` CST merge (`no_std + alloc`,
//! `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::{format, string::String, vec, vec::Vec};
use core::cmp::Reverse;

use crate::model::columnar::hash::DEFAULT_HASH_SEED;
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
    let base_s = EditSession::parse(base, format)?;
    let mut ours_s = EditSession::parse(ours, format)?;
    let theirs_s = EditSession::parse(theirs, format)?;

    if opts.guard_duplicate_keys {
        for (s, rev) in [(&base_s, "base"), (&ours_s, "ours"), (&theirs_s, "theirs")] {
            check_duplicate_keys(s, format, rev, opts.max_depth)?;
        }
    }
    if ours == theirs || base == theirs {
        return Ok(MergeResult::Clean(ours.to_vec()));
    }
    if base == ours {
        return Ok(MergeResult::Clean(theirs.to_vec()));
    }

    let yaml = format == FormatId::Yaml && opts.guard_yaml_anchors;
    let mut guards = Vec::new();
    let base_v = project_with_guards(&base_s, yaml, opts.max_depth, &mut guards)?;
    let ours_v = project_with_guards(&ours_s, yaml, opts.max_depth, &mut guards)?;
    let theirs_v = project_with_guards(&theirs_s, yaml, opts.max_depth, &mut guards)?;

    let mut plan = MergePlan::new(opts);
    plan.merge_node("", Some(&base_v), Some(&ours_v), Some(&theirs_v), 0)?;
    let (ops, unresolved, touched) = plan.finalize(opts.strategy);

    if yaml {
        let guards: BTreeSet<String> = guards.into_iter().collect();
        if let Some((t, g)) = touched.iter().find_map(|t| {
            guards
                .iter()
                .find(|g| pointer_overlaps(g, t))
                .map(|g| (t, g))
        }) {
            return Err(MergeError::YamlAnchorGuard {
                path: if t.is_empty() { g } else { t }.clone(),
                reason: "concurrent edit touches a YAML anchor, alias, or merge-key subtree",
            });
        }
    }

    ours_s.set_comment_policy(opts.edit_options.comment_policy);
    ours_s.set_edit_anchors(!yaml && opts.edit_options.edit_anchors);
    apply_patch_to_session(&mut ours_s, &ops)?;

    let mut commit_opts = opts.edit_options;
    commit_opts.edit_anchors &= !yaml;
    let committed = ours_s.commit(commit_opts)?;

    if opts.guard_duplicate_keys && unresolved.is_empty() {
        check_duplicate_keys(
            &EditSession::parse(&committed.bytes, format)?,
            format,
            "merged",
            opts.max_depth,
        )?;
    }

    Ok(if unresolved.is_empty() {
        MergeResult::Clean(committed.bytes)
    } else {
        let output = if opts.strategy == ConflictStrategy::Markers {
            render_conflict_markers(&committed.bytes, format, &unresolved)
        } else {
            committed.bytes
        };
        MergeResult::Conflicts {
            output,
            conflicts: unresolved,
        }
    })
}

// Unified TreeTape Guard Walker (Duplicate-Key & YAML Anchor/Alias/Merge-Key)

fn check_duplicate_keys(
    session: &EditSession,
    format: FormatId,
    rev: &'static str,
    max_depth: usize,
) -> Result<(), MergeError> {
    #[cfg(feature = "fmt-yaml")]
    if format == FormatId::Yaml {
        let (tape, _, _) = crate::formats::yaml::cst::project_yaml_tape_with_policy(
            session.tree(),
            crate::formats::yaml::cst::DuplicateKeyPolicy::All,
        )?;
        return walk_tape_guards(&tape, None, Some(rev), max_depth, &mut Vec::new());
    }
    let _ = format;
    let (tape, _, _) = session.project_tape()?;
    walk_tape_guards(&tape, None, Some(rev), max_depth, &mut Vec::new())
}

fn project_with_guards(
    session: &EditSession,
    yaml: bool,
    max_depth: usize,
    guards: &mut Vec<String>,
) -> Result<DiffValue, MergeError> {
    let (tape, _, prov) = session.project_tape()?;
    if tape.nodes().is_empty() {
        return Ok(DiffValue::Null);
    }
    let val = from_tape_depth(&tape, 0, 0, max_depth).map_err(|()| MergeError::DepthExceeded)?;
    if yaml {
        walk_tape_guards(
            &tape,
            Some((session.tree(), &prov)),
            None,
            max_depth,
            guards,
        )?;
    }
    Ok(val)
}

fn walk_tape_guards(
    tape: &TreeTape<'_>,
    yaml_ctx: Option<(&CstTree, &[TapeProvenance])>,
    dup_rev: Option<&'static str>,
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
                .is_some_and(|&p| prov_is_yaml_guarded(tree, p, false))
        {
            guards_out.push(path.clone());
        }
        let end = idx
            .saturating_add(node.n() as usize)
            .min(tape.nodes().len());
        let base = stack.len();
        match node.kind() {
            Some(NodeKind::Object) => {
                let (mut seen_keys, mut seen_strs) = (Vec::<DiffValue>::new(), BTreeSet::new());
                let mut tbl = dup_rev.map(|_| IndexTable::new(((end - idx) / 2).max(8), 0));
                let mut ki = idx + 1;
                while ki < end {
                    let kv = from_tape_depth(tape, ki, 0, max_depth)
                        .map_err(|()| MergeError::DepthExceeded)?;
                    let ks = kv.to_key_string();
                    let cp = join_pointer(&path, &ks);
                    if let Some(revision) = dup_rev {
                        let h = kv.content_hash(DEFAULT_HASH_SEED);
                        if !seen_strs.insert(ks.clone())
                            || !tbl
                                .as_mut()
                                .unwrap()
                                .insert_unique(seen_keys.len(), h, |j| {
                                    seen_keys[j].semantically_eq(&kv)
                                })
                        {
                            return Err(MergeError::DuplicateKey {
                                revision,
                                path,
                                key: ks,
                            });
                        }
                        seen_keys.push(kv);
                    }
                    let vi = tape.next_sibling(ki);
                    if let Some((tree, prov)) = yaml_ctx
                        && prov
                            .get(ki)
                            .is_some_and(|&p| prov_is_yaml_guarded(tree, p, true))
                    {
                        guards_out.push(cp.clone());
                    }
                    if vi >= end {
                        break;
                    }
                    stack.push((vi, cp));
                    ki = tape.next_sibling(vi);
                }
            }
            Some(NodeKind::Array) => {
                let (mut ci, mut i) = (idx + 1, 0usize);
                while ci < end {
                    stack.push((ci, join_pointer(&path, &format!("{i}"))));
                    (ci, i) = (tape.next_sibling(ci), i + 1);
                }
            }
            _ => continue,
        }
        stack[base..].reverse();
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

fn prov_is_yaml_guarded(tree: &CstTree, p: TapeProvenance, check_complex_key: bool) -> bool {
    let TapeProvenance::Direct(cid) = p else {
        return true;
    };
    cid.as_node().is_some_and(|nid| {
        let par = tree.parent_of(nid);
        if cst_node_has_yaml_guard(tree, nid)
            || (!par.is_none()
                && matches!(
                    tree.kind_of(par),
                    Some(SyntaxKind::ENTRY | SyntaxKind::YAML_MERGE_KEY)
                )
                && cst_node_has_yaml_guard(tree, par))
        {
            return true;
        }
        if !check_complex_key
            || !matches!(
                tree.kind_of(nid),
                Some(SyntaxKind::SEQUENCE | SyntaxKind::MAPPING)
            )
        {
            return false;
        }
        let mut st = vec![nid];
        while let Some(n) = st.pop() {
            if cst_node_has_yaml_guard(tree, n) {
                return true;
            }
            st.extend(tree.children_of(n).iter().filter_map(|c| c.as_node()));
        }
        false
    })
}

fn pointer_overlaps(a: &str, b: &str) -> bool {
    a == b
        || a.is_empty()
        || b.is_empty()
        || (a.len() > b.len() && a.starts_with(b) && a.as_bytes()[b.len()] == b'/')
        || (b.len() > a.len() && b.starts_with(a) && b.as_bytes()[a.len()] == b'/')
}

// Recursive 3-Way Structural Merge Planner

fn build_val_keyed<'a>(items: &'a [DiffValue], key: &str) -> Option<KeyedIndex<&'a DiffValue>> {
    KeyedIndex::build_with(
        items,
        |it| {
            it.get_field(key)
                .filter(|v| v.is_scalar())
                .map(|kv| (kv, kv.content_hash(DEFAULT_HASH_SEED)))
        },
        DiffValue::semantically_eq,
    )
}

type PlannedConflict = (MergeConflict, Option<DiffOp>, Option<(Vec<String>, usize)>);

struct MergePlan<'a> {
    opts: &'a MergeOptions<'a>,
    clean_ops: Vec<DiffOp>,
    clean_rems: Vec<(Vec<String>, usize)>,
    conflicts: Vec<PlannedConflict>,
}

impl<'a> MergePlan<'a> {
    fn new(opts: &'a MergeOptions<'a>) -> Self {
        Self {
            opts,
            clean_ops: Vec::new(),
            clean_rems: Vec::new(),
            conflicts: Vec::new(),
        }
    }

    fn finalize(
        self,
        strategy: ConflictStrategy,
    ) -> (Vec<DiffOp>, Vec<MergeConflict>, Vec<String>) {
        let rem_path =
            |(p, i): &(Vec<String>, usize)| join_pointer(&encode_pointer(p), &format!("{i}"));
        let all_touched: Vec<String> = self
            .clean_ops
            .iter()
            .map(|op| String::from(op.path()))
            .chain(self.clean_rems.iter().map(rem_path))
            .chain(self.conflicts.iter().map(|(c, _, _)| c.path.clone()))
            .collect();
        let (mut ops, mut rems, mut unresolved) = (self.clean_ops, self.clean_rems, Vec::new());
        for (conflict, theirs_op, theirs_rem) in self.conflicts {
            match strategy {
                ConflictStrategy::Ours => {}
                ConflictStrategy::Theirs => {
                    ops.extend(theirs_op);
                    rems.extend(theirs_rem);
                }
                ConflictStrategy::Fail | ConflictStrategy::Markers => unresolved.push(conflict),
            }
        }
        rems.sort_by(|a, b| {
            Reverse(a.0.len())
                .cmp(&Reverse(b.0.len()))
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| b.1.cmp(&a.1))
        });
        ops.extend(rems.iter().map(|r| DiffOp::Remove { path: rem_path(r) }));
        if !unresolved.is_empty() && !rems.is_empty() {
            for c in &mut unresolved {
                if let Ok(mut segs) = decode_pointer(&c.path) {
                    for (parent, r_idx) in &rems {
                        if segs.len() > parent.len()
                            && segs.starts_with(parent)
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
        theirs_rem: Option<(Vec<String>, usize)>,
    ) {
        let theirs_op = theirs_rem
            .is_none()
            .then(|| make_transition_op(path, ours, theirs))
            .flatten();
        self.conflicts.push((
            MergeConflict {
                path: path.into(),
                kind,
                base: base.cloned(),
                ours: ours.cloned(),
                theirs: theirs.cloned(),
                message,
            },
            theirs_op,
            theirs_rem,
        ));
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
                && let (Some(om), Some(tm)) = (build_val_keyed(oa, k), build_val_keyed(ta, k))
            {
                return self.merge_keyed_arrays(path, (oa, &om), (oa, &om), (ta, &tm), depth);
            }
            self.clean_ops
                .extend(make_transition_op(path, ours, theirs));
            return Ok(());
        }
        let (kind, msg) = match (base, ours, theirs) {
            (
                Some(DiffValue::Object(bo)),
                Some(DiffValue::Object(oo)),
                Some(DiffValue::Object(to)),
            ) => {
                return self.merge_objects(path, bo, oo, to, depth);
            }
            (
                Some(DiffValue::Array(ba)),
                Some(DiffValue::Array(oa)),
                Some(DiffValue::Array(ta)),
            ) => {
                if let Some(k) = self.opts.array_key
                    && let (Some(bm), Some(om), Some(tm)) = (
                        build_val_keyed(ba, k),
                        build_val_keyed(oa, k),
                        build_val_keyed(ta, k),
                    )
                {
                    return self.merge_keyed_arrays(path, (ba, &bm), (oa, &om), (ta, &tm), depth);
                }
                (
                    ConflictKind::ArrayConcurrentEdit,
                    format!(
                        "concurrent edits to ordered array at {path:?} (configure array_key for keyed merge)"
                    ),
                )
            }
            (Some(_), None, Some(_)) => (
                ConflictKind::DeleteModify,
                format!("ours deleted {path:?} while theirs modified it"),
            ),
            (Some(_), Some(_), None) => (
                ConflictKind::DeleteModify,
                format!("ours modified {path:?} while theirs deleted it"),
            ),
            (None, Some(_), Some(_)) => (
                ConflictKind::AddAdd,
                format!("both ours and theirs added {path:?} with different values"),
            ),
            (Some(bv), Some(ov), Some(tv))
                if bv.kind_tag() != ov.kind_tag() || ov.kind_tag() != tv.kind_tag() =>
            {
                (
                    ConflictKind::TypeChange,
                    format!("conflicting structural type change at {path:?}"),
                )
            }
            (Some(_), Some(_), Some(_)) => (
                ConflictKind::ModifyModify,
                format!("both ours and theirs modified {path:?} to different values"),
            ),
            _ => return Ok(()),
        };
        self.push_conflict(path, kind, [base, ours, theirs], msg, None);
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
        let mb: BTreeMap<_, _> = base.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let mo: BTreeMap<_, _> = ours.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let mt: BTreeMap<_, _> = theirs.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let mut seen = BTreeSet::new();
        for (k, _) in ours.iter().chain(base).chain(theirs) {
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

    fn merge_keyed_arrays(
        &mut self,
        path: &str,
        (base, bm): (&[DiffValue], &KeyedIndex<&DiffValue>),
        (ours, om): (&[DiffValue], &KeyedIndex<&DiffValue>),
        (theirs, tm): (&[DiffValue], &KeyedIndex<&DiffValue>),
        depth: usize,
    ) -> Result<(), MergeError> {
        let find = |idx: &KeyedIndex<&DiffValue>, k: &DiffValue, h: u64| {
            idx.find_with(h, |ek| ek.semantically_eq(k))
        };
        let arr_segs = decode_pointer(path)?;
        for (o_idx, &(ok, oh)) in om.keys.iter().enumerate() {
            let (b, t, ov) = (
                find(bm, ok, oh).map(|i| &base[i]),
                find(tm, ok, oh).map(|i| &theirs[i]),
                &ours[o_idx],
            );
            let ep = join_pointer(path, &format!("{o_idx}"));
            match (b, t) {
                (Some(bv), Some(tv)) => {
                    self.merge_node(&ep, Some(bv), Some(ov), Some(tv), depth + 1)?
                }
                (Some(bv), None) if ov.semantically_eq(bv) => {
                    self.clean_rems.push((arr_segs.clone(), o_idx))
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
            if find(om, tk, th).is_some() {
                continue;
            }
            let tv = &theirs[t_idx];
            if let Some(bi) = find(bm, tk, th) {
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
    let path = String::from(path);
    match (ours, theirs) {
        (Some(ov), Some(tv)) => Some(DiffOp::Replace {
            path,
            old_value: Some(ov.clone()),
            value: tv.clone(),
        }),
        (None, Some(tv)) => Some(DiffOp::Add {
            path,
            value: tv.clone(),
        }),
        (Some(_), None) => Some(DiffOp::Remove { path }),
        (None, None) => None,
    }
}

#[inline]
fn opt_eq(a: Option<&DiffValue>, b: Option<&DiffValue>) -> bool {
    a.zip(b)
        .map_or(a.is_none() && b.is_none(), |(x, y)| x.semantically_eq(y))
}

// Git-Style Conflict Marker Rendering

fn render_conflict_markers(src: &[u8], format: FormatId, conflicts: &[MergeConflict]) -> Vec<u8> {
    let (mut repls, mut unplaced) = (Vec::new(), Vec::new());
    if let Ok(mut session) = EditSession::parse(src, format) {
        for c in conflicts {
            match locate_conflict_line_range(&mut session, src, &c.path) {
                Some((s, e)) => repls.push((s, e, format_marker_block(c, &src[s..e]))),
                None => unplaced.push(c),
            }
        }
    } else {
        unplaced.extend(conflicts);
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
    if !unplaced.is_empty() && !out.is_empty() && !out.ends_with(b"\n") {
        out.push(b'\n');
    }
    for c in unplaced {
        out.extend_from_slice(&format_marker_block(c, b""));
    }
    out
}

fn locate_conflict_line_range(
    session: &mut EditSession,
    src: &[u8],
    pointer: &str,
) -> Option<(usize, usize)> {
    let (_, cur) = resolve_cst_steps(session, &decode_pointer(pointer).ok()?, pointer).ok()?;
    let (t, p) = (session.tree(), session.tree().parent_of(cur));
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
    let e = (hi.offset() as usize + hi.len() as usize).min(src.len());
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
    b.extend_from_slice(b"<<<<<<< ours");
    if !c.path.is_empty() {
        b.extend_from_slice(b" (");
        b.extend_from_slice(c.path.as_bytes());
        b.push(b')');
    }
    b.push(b'\n');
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
