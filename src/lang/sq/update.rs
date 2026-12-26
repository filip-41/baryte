//! Snapshot update intent model, 3-pass conflict validator, and phase planner for `sq`.

#![forbid(unsafe_code)]

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::model::columnar::ScalarValue;

use super::ast::RelPos;

/// Logical path step identifying a node relative to the document root.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum UpdatePathStep {
    /// Object member key.
    Key(String),
    /// Zero-based array element index.
    Index(usize),
}

/// Facet modified by an update intent.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum UpdateFacet {
    /// Named semantic fact (`.@name`).
    Fact(String),
    /// Named markup attribute (`.&name`).
    Attr(String),
}

/// Single collected intent evaluated against an immutable document snapshot.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum UpdateIntent {
    /// Replace or insert a value at `path` (optional `node_idx` in snapshot tape).
    SetValue {
        /// Logical path from root (empty = root, rejected).
        path: Vec<UpdatePathStep>,
        /// Optional snapshot tape node index (`None` when autovivifying / inserting new leaf).
        node_idx: Option<u32>,
        /// New value (never `Absent`; `set` rejects `absent`, `set?` skips before intent creation).
        value: ScalarValue,
        /// `true` when missing intermediate objects should be created.
        autovivify: bool,
    },
    /// Set a fact or attribute facet on `path`.
    SetFacet {
        /// Logical path from root (empty = root allowed for facts/attrs).
        path: Vec<UpdatePathStep>,
        /// Optional snapshot tape node index.
        node_idx: Option<u32>,
        /// Fact or attribute name.
        facet: UpdateFacet,
        /// Fact payload value.
        value: ScalarValue,
    },
    /// Delete a fact or attribute facet on `path`.
    DeleteFacet {
        /// Logical path from root.
        path: Vec<UpdatePathStep>,
        /// Optional snapshot tape node index.
        node_idx: Option<u32>,
        /// Fact or attribute selector.
        facet: UpdateFacet,
    },
    /// Delete the member or array element at `path`.
    Drop {
        /// Logical path from root (empty = root, rejected).
        path: Vec<UpdatePathStep>,
        /// Snapshot tape node index (missing target drops are skipped before intent creation).
        node_idx: u32,
    },
    /// Rename object member at `path` to `new_key`.
    Rename {
        /// Logical path from root to existing object member.
        path: Vec<UpdatePathStep>,
        /// Snapshot tape node index of member value.
        node_idx: u32,
        /// Replacement key name.
        new_key: String,
    },
    /// Insert an item (`key.is_none()`) or object member (`key.is_some()`) relative to `anchor_path`.
    Insert {
        /// Container path (`anchor_path` parent).
        container_path: Vec<UpdatePathStep>,
        /// Anchor sibling path.
        anchor_path: Vec<UpdatePathStep>,
        /// Snapshot tape node index of anchor sibling.
        anchor_node_idx: u32,
        /// Relative position (`Before` or `After`).
        pos: RelPos,
        /// Optional object key (`Some` for objects, `None` for arrays).
        key: Option<String>,
        /// Inserted value.
        value: ScalarValue,
        /// Original authored sequence index (preserves authored order on same anchor).
        order: usize,
    },
    /// Append an item to the end of the array at `container_path`.
    Append {
        /// Target array path.
        container_path: Vec<UpdatePathStep>,
        /// Optional snapshot tape node index of array.
        container_node_idx: Option<u32>,
        /// Appended item value.
        value: ScalarValue,
        /// Original authored order.
        order: usize,
    },
    /// Prepend an item to the start of the array at `container_path`.
    Prepend {
        /// Target array path.
        container_path: Vec<UpdatePathStep>,
        /// Optional snapshot tape node index of array.
        container_node_idx: Option<u32>,
        /// Prepended item value.
        value: ScalarValue,
        /// Original authored order.
        order: usize,
    },
    /// Move sibling `target_path` before/after sibling `anchor_path` in the same container.
    Move {
        /// Shared container path.
        container_path: Vec<UpdatePathStep>,
        /// Moving sibling path.
        target_path: Vec<UpdatePathStep>,
        /// Snapshot tape node index of moving sibling.
        target_node_idx: u32,
        /// Anchor sibling path.
        anchor_path: Vec<UpdatePathStep>,
        /// Snapshot tape node index of anchor sibling.
        anchor_node_idx: u32,
        /// Relative placement.
        pos: RelPos,
        /// Original authored order.
        order: usize,
    },
    /// Shallow merge of `(key, value)` entries into the object at `path` (root allowed).
    Merge {
        /// Target object path (empty = root allowed).
        path: Vec<UpdatePathStep>,
        /// Optional snapshot tape node index.
        node_idx: Option<u32>,
        /// Ordered `(key, value)` entries to set/insert into the target object.
        entries: Vec<(String, ScalarValue)>,
    },
}

type Step = UpdatePathStep;
type Path = Vec<Step>;
type PathSet = BTreeSet<Path>;
type KeyMap = BTreeMap<Path, BTreeSet<String>>;

#[derive(Default)]
struct Sets {
    val: PathSet,
    drop: PathSet,
    moved: PathSet,
    repl: PathSet,
    ren: PathSet,
    facet: BTreeSet<(Path, UpdateFacet)>,
    new_k: BTreeSet<(Path, String)>,
}

/// Validates snapshot [`UpdateIntent`]s across all 3 conflict passes and returns them in
/// deterministic phase order for atomic CST commit.
pub(crate) fn validate_and_order_intents(
    mut intents: Vec<UpdateIntent>,
    existing_keys: &BTreeMap<Vec<UpdatePathStep>, BTreeSet<String>>,
) -> Result<Vec<UpdateIntent>, String> {
    let (mut s, ex) = (Sets::default(), existing_keys);
    intents.iter().try_for_each(|it| pass1(&mut s, it, ex))?;
    intents.iter().try_for_each(|it| pass2_3(&s, it))?;
    intents.sort_by_key(|it| meta(it).1);
    Ok(intents)
}

fn pass1(s: &mut Sets, it: &UpdateIntent, ex: &KeyMap) -> Result<(), String> {
    use UpdateIntent as U;
    let p = meta(it).0;
    let has_k = |q: &[Step], k: &str| ex.get(q).is_some_and(|ks| ks.contains(k));
    let no_root = |w| {
        (!p.is_empty())
            .then_some(())
            .ok_or_else(|| format!("cannot {w}"))
    };
    let add = |set: &mut PathSet, q: &[Step], m| chk(!set.insert(q.to_vec()), q, m);
    match it {
        U::SetValue { .. } => {
            no_root("replace root document with 'set'")?;
            add(&mut s.val, p, "target '{}' assigned more than once")?;
            s.repl.insert(p.to_vec());
        }
        U::Merge { entries, .. } => {
            add(&mut s.val, p, "target '{}' modified more than once")?;
            s.repl.insert(p.to_vec());
            for (k, _) in entries {
                let mut c = p.to_vec();
                c.push(Step::Key(k.clone()));
                add(&mut s.val, &c, "merge key '{}' collides with another edit")?;
            }
        }
        U::SetFacet { facet: f, .. } | U::DeleteFacet { facet: f, .. } => {
            let flbl = match f {
                UpdateFacet::Fact(n) => format!(".@{n}"),
                UpdateFacet::Attr(n) => format!(".&{n}"),
            };
            let m = format!("facet '{flbl}' on '{{}}' modified more than once");
            chk(!s.facet.insert((p.to_vec(), f.clone())), p, &m)?;
        }
        U::Drop { .. } => {
            no_root("drop root document")?;
            add(&mut s.drop, p, "target '{}' dropped more than once")?;
        }
        U::Rename { new_key: nk, .. } => {
            no_root("rename root document")?;
            let Some((UpdatePathStep::Key(old), par)) = p.split_last() else {
                return Err(String::from("'rename' target must be an object member"));
            };
            add(&mut s.ren, p, "member '{}' renamed more than once")?;
            if old != nk {
                let pv = par.to_vec();
                let m = format!("rename destination '{nk}' already exists");
                chk(has_k(&pv, nk), p, &m)?;
                let m2 = format!("multiple edits target member key '{nk}'");
                chk(!s.new_k.insert((pv, nk.clone())), p, &m2)?;
            }
        }
        U::Insert { key: Some(k), .. } => {
            let m1 = format!("inserted key '{k}' already exists in '{{}}'");
            let m2 = format!("key '{k}' inserted more than once in '{{}}'");
            chk(has_k(p, k), p, &m1)?;
            chk(!s.new_k.insert((p.to_vec(), k.clone())), p, &m2)?;
        }
        U::Move {
            target_path: tp,
            anchor_path: ap,
            ..
        } => {
            chk(tp == ap, tp, "cannot move '{}' relative to itself")?;
            add(&mut s.moved, tp, "target '{}' moved more than once")?;
        }
        U::Insert { key: None, .. } | U::Append { .. } | U::Prepend { .. } => {}
    }
    Ok(())
}

fn pass2_3(s: &Sets, it: &UpdateIntent) -> Result<(), String> {
    use UpdateIntent as U;
    let p = meta(it).0;
    let tgt = |q: &[Step]| -> Result<(), String> {
        chk(s.drop.contains(q), q, "target '{}' is also dropped")?;
        chk_anc(q, &[&s.drop], "dropped")?;
        chk_anc(q, &[&s.repl], "replaced/merged")
    };
    let no_desc = |q: &[Step], tmpl: &str| -> Result<(), String> {
        let hit = s
            .val
            .iter()
            .find(|v| q.len() < v.len() && &v[..q.len()] == q);
        if let Some(vt) = hit {
            let b = tmpl.replacen("{}", &fp(q), 1).replacen("{}", &fp(vt), 1);
            return Err(format!("conflicting update: {b}"));
        }
        Ok(())
    };
    match it {
        U::SetValue { .. } => {
            tgt(p)?;
            chk_anc(p, &[&s.ren], "renamed")
        }
        U::SetFacet { .. } | U::DeleteFacet { .. } | U::Merge { .. } => tgt(p),
        U::Drop { .. } => {
            let m = s.val.contains(p) || s.ren.contains(p) || s.moved.contains(p);
            chk(m, p, "target '{}' both dropped and mutated")?;
            chk_anc(p, &[&s.drop, &s.repl], "mutated/dropped")
        }
        U::Rename { .. } => {
            tgt(p)?;
            no_desc(p, "renamed '{}' is an ancestor of '{}'")
        }
        U::Insert { anchor_path: a, .. } => {
            let m1 = "cannot insert relative to dropped anchor '{}'";
            let m2 = "cannot insert relative to moved anchor '{}'";
            chk(s.drop.contains(a), a, m1)?;
            chk(s.moved.contains(a), a, m2)?;
            tgt(p)
        }
        U::Move {
            target_path: t,
            anchor_path: a,
            ..
        } => {
            let drop_any = s.drop.contains(t) || s.drop.contains(a);
            chk(drop_any, a, "move target or anchor is also dropped")?;
            let m = "move anchor '{}' is itself being moved";
            chk(s.moved.contains(a), a, m)?;
            tgt(p)
        }
        U::Append { .. } | U::Prepend { .. } => {
            let bad = s.val.contains(p) || s.drop.contains(p);
            let m1 = "container '{}' replaced or dropped alongside append/prepend";
            let m2 = "append/prepend target '{}' conflicts with child edit '{}'";
            chk(bad, p, m1)?;
            chk_anc(p, &[&s.drop, &s.repl], "mutated/dropped")?;
            no_desc(p, m2)
        }
    }
}

fn chk(bad: bool, p: &[Step], tmpl: &str) -> Result<(), String> {
    if bad {
        let body = tmpl.replace("{}", &fp(p));
        return Err(format!("conflicting update: {body}"));
    }
    Ok(())
}

fn chk_anc(p: &[Step], sets: &[&PathSet], lbl: &str) -> Result<(), String> {
    for len in 1..p.len() {
        if sets.iter().any(|s| s.contains(&p[..len])) {
            let (a, b) = (fp(p), fp(&p[..len]));
            let m = format!("target '{a}' is inside {lbl} ancestor '{b}'");
            return Err(format!("conflicting update: {m}"));
        }
    }
    Ok(())
}

fn meta(it: &UpdateIntent) -> (&[Step], (u8, isize, isize)) {
    use UpdateIntent as U;
    let d = |p: &[Step]| p.len() as isize;
    match it {
        U::SetValue { path: p, .. } | U::Merge { path: p, .. } => (p, (0, d(p), 0)),
        U::SetFacet { path: p, .. } | U::DeleteFacet { path: p, .. } => (p, (1, 0, 0)),
        U::Rename { path: p, .. } => (p, (2, -d(p), 0)),
        U::Drop { path: p, .. } => {
            let i = match p.last() {
                Some(Step::Index(n)) => *n as isize,
                _ => 0,
            };
            (p, (3, -d(p), -i))
        }
        U::Move {
            container_path: p, ..
        } => (p, (4, -d(p), 0)),
        U::Prepend {
            container_path: p,
            order: o,
            ..
        } => (p, (5, -d(p), -(*o as isize))),
        U::Append {
            container_path: p,
            order: o,
            ..
        } => (p, (6, -d(p), *o as isize)),
        U::Insert {
            container_path: p,
            pos,
            order: o,
            ..
        } => {
            let o = *o as isize;
            let k = if *pos == RelPos::After { -o - 1 } else { o };
            (p, (7, -d(p), k))
        }
    }
}

fn fp(path: &[Step]) -> String {
    let mut s = String::from("input");
    for step in path {
        let _ = match step {
            Step::Key(k) => write!(s, ".{k}"),
            Step::Index(i) => write!(s, "[{i}]"),
        };
    }
    s
}
