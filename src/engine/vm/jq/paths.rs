//! Zero-copy indexing, slicing, `getpath`, `setpath`, and `delpaths` engines.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::{vec, vec::Vec};

use crate::model::{NodeKind as NK, TreeTape};

use super::super::exec::{tree_field_lookup, unbox_primitive};
use super::super::jq_math::handle_as_f64;
use super::super::store::{MAX_JSON_DEPTH, VmStore, tape_next_sibling, tree_object_len_and_dups};
use super::super::value::{ArenaSlotKind as ASK, ValueHandle as VH, ValueTag as VT};
use super::json_ser::format_json_short;
use super::ops::jq_equal_with_work;
use super::{
    EvalLimits, arena_kind, array_elements, array_elements_shared, err_val, promote_container,
    type_name_of,
};

const SLICE_INT_ERR: &str = "Array/string slice indices must be integers";

#[inline]
pub(super) fn tree_container_len(tape: &TreeTape<'_>, nidx: usize) -> Option<usize> {
    let &node = tape.nodes().get(nidx)?;
    match node.kind() {
        Some(NK::Array) => tape.container_len(nidx as u32).map(|c| c as usize),
        Some(NK::Object) => tree_object_len_and_dups(tape, nidx).map(|(len, _)| len),
        _ => None,
    }
}

#[inline]
fn resolve_array_idx(f: f64, len: usize) -> Option<usize> {
    let raw = libm::floor(f);
    if f.is_nan() || raw < i64::MIN as f64 || raw > i64::MAX as f64 {
        return None;
    }
    let mut idx = raw as i64;
    if idx < 0 {
        idx += len as i64;
    }
    (0..len as i64).contains(&idx).then_some(idx as usize)
}

fn tree_array_index(store: &mut VmStore<'_>, tid: u32, nidx: u32, f: f64) -> Option<VH> {
    let hit = {
        let tape = store.tape(tid)?;
        let nodes = tape.nodes();
        let node = *nodes.get(nidx as usize)?;
        if node.kind() != Some(NK::Array) {
            return None;
        }
        let target = resolve_array_idx(f, tree_container_len(tape, nidx as usize)?)?;
        let end = (nidx as usize)
            .saturating_add(node.n() as usize)
            .min(nodes.len());
        let (mut cur, mut pos) = (nidx as usize + 1, 0usize);
        while cur < end && pos < target {
            pos += 1;
            cur = tape_next_sibling(nodes, cur);
        }
        (cur < end && pos == target).then_some(cur as u32)?
    };
    Some(store.tree_node_to_handle(tid, hit))
}

fn extract_slice_pair(step: VH, store: &mut VmStore<'_>) -> Result<Option<(VH, VH)>, String> {
    if type_name_of(step, store) != "object" {
        return Ok(None);
    }
    let kp = promote_container(step, store)?;
    Ok(kp.arena_slot().and_then(|s| {
        store
            .get_object_field(s, b"start")
            .zip(store.get_object_field(s, b"end"))
    }))
}

fn extract_slice_bounds(
    st_h: VH,
    en_h: VH,
    len: usize,
    store: &VmStore<'_>,
    err_msg: &'static str,
) -> Result<(usize, usize), String> {
    let len_f = len as f64;
    let parse = |h: VH, is_start: bool| -> Result<usize, String> {
        let def = if is_start { 0 } else { len };
        if matches!(h.tag(), VT::Null | VT::Absent) {
            return Ok(def);
        }
        let mut f = handle_as_f64(h, store).ok_or_else(|| String::from(err_msg))?;
        if f.is_nan() {
            return Ok(def);
        }
        if f < 0.0 {
            f += len_f;
        }
        if f <= 0.0 {
            return Ok(0);
        }
        if f >= len_f {
            return Ok(len);
        }
        let v = if is_start {
            libm::floor(f)
        } else {
            libm::ceil(f)
        };
        Ok((v as usize).min(len))
    };
    let lo = parse(st_h, true)?;
    Ok((lo, parse(en_h, false)?.max(lo)))
}

fn slice_step_bounds(
    step: VH,
    len: usize,
    store: &mut VmStore<'_>,
) -> Result<(usize, usize), String> {
    let (st_h, en_h) =
        extract_slice_pair(step, store)?.ok_or_else(|| String::from(SLICE_INT_ERR))?;
    extract_slice_bounds(st_h, en_h, len, store, SLICE_INT_ERR)
}

/// Evaluates jq indexing `target[key]` with zero-copy `TreeNode` lookups and COW propagation.
pub(crate) fn eval_jq_index(
    target: VH,
    key: VH,
    missing: VH,
    store: &mut VmStore<'_>,
    limits: EvalLimits<'_>,
) -> Result<VH, String> {
    let (target, key) = (unbox_primitive(target, store), unbox_primitive(key, store));
    let ty = type_name_of(target, store);
    let idx_err =
        |st: &VmStore<'_>| alloc::format!("Cannot index {ty} with {}", err_val(key, st, ""));
    if type_name_of(key, store) == "object" {
        return match extract_slice_pair(key, store)? {
            Some((st, en)) => eval_jq_slice(target, st, en, store),
            None => Err(idx_err(store)),
        };
    }
    if matches!(target.tag(), VT::Null | VT::Absent) {
        return Ok(missing);
    }
    match ty {
        "object" if matches!(key.tag(), VT::StrInline | VT::StrSpan) => {
            let kb = store.str_bytes(&key).to_vec();
            if let Some((tid, nidx)) = target.as_tree_node() {
                return Ok(tree_field_lookup(store, tid, nidx, &kb).unwrap_or(missing));
            }
            let tp = promote_container(target, store)?;
            Ok(tp
                .arena_slot()
                .and_then(|s| store.get_object_field(s, &kb))
                .unwrap_or(missing))
        }
        "array" => {
            if let Some(f) = handle_as_f64(key, store) {
                if f.is_nan() {
                    return Ok(missing);
                }
                if let Some((tid, nidx)) = target.as_tree_node() {
                    return Ok(tree_array_index(store, tid, nidx, f).unwrap_or(missing));
                }
                let tp = promote_container(target, store)?;
                let len = match arena_kind(tp, store) {
                    Some(ASK::Array(v)) => v.len(),
                    _ => return Ok(missing),
                };
                return Ok(resolve_array_idx(f, len)
                    .and_then(|u| store.get_array_elem(tp.arena_slot()?, u))
                    .unwrap_or(missing));
            }
            if type_name_of(key, store) == "array" {
                let (tp, kp) = (
                    promote_container(target, store)?,
                    promote_container(key, store)?,
                );
                let (hay, needle) = (
                    array_elements(tp, store).unwrap_or_default(),
                    array_elements(kp, store).unwrap_or_default(),
                );
                let max_out = limits.avail_elems(store.estimated_owned_bytes(), 16);
                let (mut out, mut work) = (Vec::new(), 0usize);
                if !needle.is_empty() && needle.len() <= hay.len() {
                    for i in 0..=(hay.len() - needle.len()) {
                        let mut matched = true;
                        for j in 0..needle.len() {
                            limits.check_work(&mut work, "index work budget exceeded")?;
                            if !jq_equal_with_work(hay[i + j], needle[j], store, &mut work, limits)?
                            {
                                matched = false;
                                break;
                            }
                        }
                        if matched {
                            if out.len() >= max_out {
                                return Err(String::from("index result exceeds memory limit"));
                            }
                            out.push(VH::from_i64(i as i64));
                        }
                    }
                }
                return Ok(store.alloc_array(out));
            }
            Err(idx_err(store))
        }
        _ => Err(idx_err(store)),
    }
}

/// Evaluates jq slicing `target[start:end]` on arrays (zero-copy for `TreeNode`), strings, and `null`.
pub(crate) fn eval_jq_slice(
    target: VH,
    start: VH,
    end: VH,
    store: &mut VmStore<'_>,
) -> Result<VH, String> {
    let (target, start, end) = (
        unbox_primitive(target, store),
        unbox_primitive(start, store),
        unbox_primitive(end, store),
    );
    if target.tag() == VT::Absent {
        return Ok(VH::ABSENT);
    }
    if target.tag() == VT::Null {
        return Ok(VH::NULL);
    }
    const ERR: &str = "Start and end indices of a slice must be numbers";
    if matches!(target.tag(), VT::BytesInline | VT::BytesSpan) {
        let b = store.str_bytes(&target).to_vec();
        let (lo, hi) = extract_slice_bounds(start, end, b.len(), store, ERR)?;
        return Ok(store.alloc_owned_bytes(&b[lo..hi]));
    }
    if let Some(s) = store.str_ref(&target) {
        let (lo, hi) = extract_slice_bounds(start, end, s.chars().count(), store, ERR)?;
        let sliced: String = s.chars().skip(lo).take(hi - lo).collect();
        return Ok(store.alloc_owned_str(sliced.as_bytes()));
    }
    if type_name_of(target, store) == "array" {
        if let Some((tid, nidx)) = target.as_tree_node()
            && let Some(att) = store.clone_attached_tape(tid)
            && let Some(len) = tree_container_len(att.as_tape(), nidx as usize)
        {
            let (lo, hi) = extract_slice_bounds(start, end, len, store, ERR)?;
            let nodes = att.as_tape().nodes();
            let tend = (nidx as usize)
                .saturating_add(nodes[nidx as usize].n() as usize)
                .min(nodes.len());
            let (mut cur, mut pos, mut out) =
                (nidx as usize + 1, 0usize, Vec::with_capacity(hi - lo));
            while cur < tend && pos < hi {
                if pos >= lo {
                    out.push(store.tree_node_to_handle(tid, cur as u32));
                }
                pos += 1;
                cur = tape_next_sibling(nodes, cur);
            }
            return Ok(store.alloc_array(out));
        }
        let tp = promote_container(target, store)?;
        let elems = array_elements(tp, store).unwrap_or_default();
        let (lo, hi) = extract_slice_bounds(start, end, elems.len(), store, ERR)?;
        elems[lo..hi].iter().for_each(|&e| store.mark_shared(e));
        return Ok(store.alloc_array(elems[lo..hi].to_vec()));
    }
    Err(alloc::format!(
        "Cannot index {} with object",
        type_name_of(target, store)
    ))
}

fn require_path_steps(path_h: VH, store: &mut VmStore<'_>) -> Result<Vec<VH>, String> {
    let pp = promote_container(path_h, store)?;
    let steps = array_elements(pp, store)
        .ok_or_else(|| String::from("Path must be specified as an array"))?;
    if steps.len() > MAX_JSON_DEPTH {
        return Err(String::from("Path too deep"));
    }
    Ok(steps)
}

pub(crate) fn eval_getpath(
    target: VH,
    path_h: VH,
    store: &mut VmStore<'_>,
    limits: EvalLimits<'_>,
) -> Result<VH, String> {
    let mut cur = target;
    for step in require_path_steps(path_h, store)? {
        cur = eval_jq_index(cur, step, VH::NULL, store, limits)?;
    }
    Ok(cur)
}

pub(crate) fn eval_setpath(
    target: VH,
    path_h: VH,
    val: VH,
    store: &mut VmStore<'_>,
) -> Result<VH, String> {
    let steps = require_path_steps(path_h, store)?;
    if steps.is_empty() {
        return Ok(val);
    }
    enum StepFrame {
        Obj(VH, VH),
        Arr(VH, usize),
    }
    let rebuild = |frames: Vec<StepFrame>, mut child: VH, st: &mut VmStore<'_>| {
        for fr in frames.into_iter().rev() {
            child = match fr {
                StepFrame::Obj(o, kh) => st.set_object_field(o.arena_slot().unwrap(), kh, child),
                StepFrame::Arr(a, u) => st.array_set(a.arena_slot().unwrap(), u, child),
            };
        }
        child
    };
    let (mut frames, mut cur) = (Vec::with_capacity(steps.len()), target);
    for (si, &raw_step) in steps.iter().enumerate() {
        cur = promote_container(cur, store)?;
        let step = unbox_primitive(raw_step, store);
        if type_name_of(step, store) == "object" {
            if si + 1 != steps.len() {
                return Err(String::from("Cannot update nested path inside slice"));
            }
            if matches!(cur.tag(), VT::StrInline | VT::StrSpan) {
                return Err(String::from("Cannot update string slices"));
            }
            let cur = match cur.tag() {
                VT::Null | VT::Absent => store.alloc_array(Vec::new()),
                VT::ArenaArr => cur,
                _ => return Err(String::from("Cannot update slice on non-array")),
            };
            let rep = promote_container(val, store)?;
            let rep_elems = array_elements_shared(rep, store).ok_or_else(|| {
                String::from("A slice of an array can only be assigned another array")
            })?;
            let elems = array_elements_shared(cur, store).unwrap_or_default();
            let (lo, hi) = slice_step_bounds(step, elems.len(), store)?;
            let mut out = Vec::with_capacity(elems.len() - (hi - lo) + rep_elems.len());
            out.extend_from_slice(&elems[..lo]);
            out.extend_from_slice(&rep_elems);
            out.extend_from_slice(&elems[hi..]);
            return Ok(rebuild(frames, store.alloc_array(out), store));
        }
        let cant_idx = |kind: &str, st: &VmStore<'_>| {
            alloc::format!(
                "Cannot index {} with {kind} ({})",
                type_name_of(cur, st),
                format_json_short(step, st)
            )
        };
        if matches!(step.tag(), VT::StrInline | VT::StrSpan) {
            let obj = match cur.tag() {
                VT::Null | VT::Absent => store.alloc_object(Vec::new()),
                VT::ArenaObj => cur,
                _ => return Err(cant_idx("string", store)),
            };
            let kb = store.str_bytes(&step).to_vec();
            cur = store
                .get_object_field(obj.arena_slot().unwrap(), &kb)
                .unwrap_or(VH::NULL);
            frames.push(StepFrame::Obj(obj, step));
        } else if let Some(f) = handle_as_f64(step, store) {
            if f.is_nan() {
                return Err(String::from("Cannot set array element at NaN index"));
            }
            if !f.is_finite() {
                return Err(String::from("Array index too large"));
            }
            let arr = match cur.tag() {
                VT::Null | VT::Absent => store.alloc_array(Vec::new()),
                VT::ArenaArr => cur,
                _ => return Err(cant_idx("number", store)),
            };
            let len = match arena_kind(arr, store) {
                Some(ASK::Array(v)) => v.len(),
                _ => 0,
            };
            let mut idx = libm::floor(f);
            if idx < 0.0 {
                idx += len as f64;
                if idx < 0.0 {
                    return Err(String::from("Out of bounds negative array index"));
                }
            }
            if idx > 1_000_000.0 {
                return Err(String::from("Array index too large"));
            }
            let u = idx as usize;
            cur = store
                .get_array_elem(arr.arena_slot().unwrap(), u)
                .unwrap_or(VH::NULL);
            frames.push(StepFrame::Arr(arr, u));
        } else {
            return Err(alloc::format!(
                "Cannot update field at {} index of {}",
                type_name_of(step, store),
                type_name_of(cur, store)
            ));
        }
    }
    Ok(rebuild(frames, val, store))
}

fn del_step_err(step: VH, ct: &str, store: &VmStore<'_>) -> String {
    let what = if type_name_of(step, store) == "object" {
        String::from("slice")
    } else if matches!(step.tag(), VT::StrInline | VT::StrSpan) {
        String::from("string field")
    } else if handle_as_f64(step, store).is_some() {
        String::from("numeric index")
    } else {
        err_val(step, store, "")
    };
    alloc::format!("Cannot delete {what} from {ct}")
}

/// Evaluates `delpaths(paths_arr)` in one iterative grouped batch tree-walk.
pub(crate) fn eval_delpaths(
    target: VH,
    paths_h: VH,
    store: &mut VmStore<'_>,
) -> Result<VH, String> {
    let pp = promote_container(paths_h, store)?;
    let raw_paths = array_elements(pp, store)
        .ok_or_else(|| String::from("Paths must be specified as an array"))?;
    if raw_paths.is_empty() {
        return Ok(target);
    }
    let all_paths: Vec<Vec<VH>> = raw_paths
        .into_iter()
        .map(|ph| {
            let p = promote_container(ph, store)?;
            let steps = array_elements(p, store).ok_or_else(|| {
                alloc::format!(
                    "Path must be specified as array, not {}",
                    type_name_of(p, store)
                )
            })?;
            if steps.len() > MAX_JSON_DEPTH {
                return Err(String::from("Path too deep"));
            }
            Ok(steps)
        })
        .collect::<Result<_, _>>()?;

    type SubRefs = Vec<(usize, usize)>;
    type Pending = Vec<(usize, VH, SubRefs)>;
    enum DelFrame {
        Obj(Vec<(VH, VH)>, Pending, usize),
        Arr(Vec<VH>, Vec<bool>, Pending, usize),
    }
    let filter_arr = |es: Vec<VH>, del: &[bool], st: &mut VmStore<'_>| {
        st.alloc_array(
            es.into_iter()
                .zip(del)
                .filter_map(|(e, &d)| (!d).then_some(e))
                .collect(),
        )
    };
    let mut stack: Vec<DelFrame> = Vec::new();
    let (mut cur_node, mut cur_refs) = (
        target,
        (0..all_paths.len()).map(|i| (i, 0)).collect::<SubRefs>(),
    );
    loop {
        let mut ret = if cur_refs.iter().any(|&(p, off)| off >= all_paths[p].len()) {
            Some(VH::NULL)
        } else {
            cur_node = promote_container(cur_node, store)?;
            match cur_node.tag() {
                VT::Null | VT::Absent => Some(cur_node),
                VT::ArenaObj => {
                    let shared = store.arena.is_shared(cur_node.arena_slot().unwrap());
                    let (mut del_keys, mut subs): (Vec<Vec<u8>>, BTreeMap<Vec<u8>, SubRefs>) =
                        (Vec::new(), BTreeMap::new());
                    for &(p, off) in &cur_refs {
                        let step = unbox_primitive(all_paths[p][off], store);
                        if !matches!(step.tag(), VT::StrInline | VT::StrSpan) {
                            return Err(del_step_err(step, "object", store));
                        }
                        let kb = store.str_bytes(&step).to_vec();
                        if off + 1 == all_paths[p].len() {
                            del_keys.push(kb);
                        } else {
                            subs.entry(kb).or_default().push((p, off + 1));
                        }
                    }
                    for k in &del_keys {
                        subs.remove(k);
                    }
                    let raw = match arena_kind(cur_node, store) {
                        Some(ASK::Object(o)) => o.entries.clone(),
                        _ => Vec::new(),
                    };
                    let (mut entries, mut pending) = (Vec::with_capacity(raw.len()), Vec::new());
                    for (k, v) in raw {
                        let kb = store.str_bytes(&k);
                        if del_keys.iter().any(|d| d.as_slice() == kb) {
                            continue;
                        }
                        let sub = subs.remove(kb);
                        if shared {
                            store.mark_shared(v);
                        }
                        if let Some(s) = sub {
                            pending.push((entries.len(), v, s));
                        }
                        entries.push((k, v));
                    }
                    if pending.is_empty() {
                        Some(store.alloc_object(entries))
                    } else {
                        pending.reverse();
                        stack.push(DelFrame::Obj(entries, pending, 0));
                        None
                    }
                }
                VT::ArenaArr => {
                    let shared = store.arena.is_shared(cur_node.arena_slot().unwrap());
                    let elems = array_elements(cur_node, store).unwrap_or_default();
                    let (mut deleted, mut subs) =
                        (vec![false; elems.len()], BTreeMap::<usize, SubRefs>::new());
                    for &(p, off) in &cur_refs {
                        let (step, last) = (
                            unbox_primitive(all_paths[p][off], store),
                            off + 1 == all_paths[p].len(),
                        );
                        if type_name_of(step, store) == "object" {
                            if !last {
                                return Err(String::from("Cannot delete nested path inside slice"));
                            }
                            let (lo, hi) = slice_step_bounds(step, elems.len(), store)?;
                            deleted[lo..hi].fill(true);
                        } else if let Some(f) = handle_as_f64(step, store) {
                            if let Some(u) = resolve_array_idx(f, elems.len()) {
                                if last {
                                    deleted[u] = true;
                                } else {
                                    subs.entry(u).or_default().push((p, off + 1));
                                }
                            }
                        } else {
                            return Err(del_step_err(step, "array", store));
                        }
                    }
                    if shared {
                        elems.iter().for_each(|&e| store.mark_shared(e));
                    }
                    let mut pending: Pending = subs
                        .into_iter()
                        .filter(|&(u, _)| !deleted[u])
                        .map(|(u, s)| (u, elems[u], s))
                        .collect();
                    if pending.is_empty() {
                        Some(filter_arr(elems, &deleted, store))
                    } else {
                        pending.reverse();
                        stack.push(DelFrame::Arr(elems, deleted, pending, 0));
                        None
                    }
                }
                _ => {
                    let &(p, off) = cur_refs.first().unwrap();
                    return Err(del_step_err(
                        unbox_primitive(all_paths[p][off], store),
                        type_name_of(cur_node, store),
                        store,
                    ));
                }
            }
        };
        loop {
            if let Some(val) = ret.take() {
                match stack.last_mut() {
                    None => return Ok(val),
                    Some(DelFrame::Obj(es, _, act)) => es[*act].1 = val,
                    Some(DelFrame::Arr(es, _, _, act)) => es[*act] = val,
                }
            }
            match stack.last_mut() {
                None => return Ok(VH::NULL),
                Some(DelFrame::Obj(_, pend, act) | DelFrame::Arr(_, _, pend, act)) => {
                    if let Some((i, child, subs)) = pend.pop() {
                        *act = i;
                        (cur_node, cur_refs) = (child, subs);
                        break;
                    }
                    ret = Some(match stack.pop().unwrap() {
                        DelFrame::Obj(es, _, _) => store.alloc_object(es),
                        DelFrame::Arr(es, del, _, _) => filter_arr(es, &del, store),
                    });
                }
            }
        }
    }
}
