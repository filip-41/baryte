//! Type/shape validation, casts, date-part extraction, object patching/pruning, markup traversal,
//! and source location provenance helpers for `EvalDialect::Sq`.

use alloc::string::String;
use alloc::{vec, vec::Vec};

use crate::engine::stdlib::{
    extract_date_part, extract_date_part_from_parts, parse_iso_date32, parse_iso_timestamp_us,
};
use crate::ir::{Op, SqPrimType, SqSpecs, SqTypeSpec};
use crate::model::columnar::TimeUnit;
use crate::model::{NodeKind as NK, SPAN_OFFSET_MASK, node_flags, offset_to_line_col};

use super::super::jq::type_name_of;
use super::super::jq_exec::JqRuntimeHooks;
use super::super::store::{VmStore, tape_next_sibling};
use super::super::value::{ValueHandle as VH, ValueTag as VT};
use super::{
    SqHostHook, as_f64, as_i64, find_entry, make_obj, raw_f64, raw_i64, tree_array_child_idxs,
    unwrap_anno, unwrap_val, vh_display, vh_str, vh_to_arr, vh_to_obj,
};

pub(super) fn eval_cast_time(id: u16, args: &[VH], st: &mut VmStore<'_>) -> Result<VH, String> {
    let fallible = matches!(
        id,
        Op::SQ_BI_TRY_STRING
            | Op::SQ_BI_TRY_INT
            | Op::SQ_BI_TRY_FLOAT
            | Op::SQ_BI_TRY_NUMBER
            | Op::SQ_BI_TRY_BOOL
            | Op::SQ_BI_TRY_DATE
            | Op::SQ_BI_TRY_DATETIME
    );
    let u = unwrap_val(args[0], st);
    let u_ty = type_name_of(u, st);
    let ret = |opt: Option<VH>, what: &str| match opt {
        Some(v) => Ok(v),
        None if fallible => Ok(VH::ABSENT),
        None => Err(alloc::format!("cannot convert {u_ty} to {what}")),
    };
    let (u_i64, u_f64, s_ref) = (raw_i64(u), raw_f64(u, st), st.str_ref(&u).map(str::trim));
    match id {
        Op::SQ_BI_TO_STRING | Op::SQ_BI_TRY_STRING => {
            if matches!(u.tag(), VT::Absent | VT::Pattern | VT::Closure) {
                return ret(None, "string");
            }
            let s = vh_display(u, st)?;
            Ok(st.alloc_owned_str(s.as_bytes()))
        }
        Op::SQ_BI_TO_INT | Op::SQ_BI_TRY_INT => ret(
            u_i64
                .or_else(|| {
                    u_f64
                        .filter(|f| f.is_finite())
                        .map(|f| libm::trunc(f) as i64)
                })
                .or_else(|| u.as_bool().map(i64::from))
                .or_else(|| s_ref.and_then(|s| s.parse::<i64>().ok()))
                .map(VH::from_i64),
            "int",
        ),
        Op::SQ_BI_TO_FLOAT | Op::SQ_BI_TRY_FLOAT => ret(
            u_f64
                .or_else(|| {
                    s_ref
                        .and_then(|s| s.parse::<f64>().ok())
                        .filter(|f| f.is_finite())
                })
                .map(VH::from_f64),
            "float",
        ),
        Op::SQ_BI_TO_NUMBER | Op::SQ_BI_TRY_NUMBER => ret(
            u_i64
                .map(VH::from_i64)
                .or_else(|| u_f64.map(VH::from_f64))
                .or_else(|| {
                    let s = s_ref?;
                    s.parse::<i64>().ok().map(VH::from_i64).or_else(|| {
                        s.parse::<f64>()
                            .ok()
                            .filter(|f| f.is_finite())
                            .map(VH::from_f64)
                    })
                }),
            "number",
        ),
        Op::SQ_BI_TO_BOOL | Op::SQ_BI_TRY_BOOL => ret(
            u.as_bool()
                .or_else(|| (u.tag() == VT::Int).then(|| u.as_i64().unwrap_or(0) != 0))
                .or_else(|| match s_ref?.to_ascii_lowercase().as_str() {
                    "true" => Some(true),
                    "false" => Some(false),
                    _ => None,
                })
                .map(VH::from_bool),
            "bool",
        ),
        Op::SQ_BI_TO_DATE | Op::SQ_BI_TRY_DATE => ret(
            s_ref.and_then(parse_iso_date32).map(VH::from_date32),
            "date",
        ),
        Op::SQ_BI_TO_DATETIME | Op::SQ_BI_TRY_DATETIME => ret(
            s_ref
                .and_then(parse_iso_timestamp_us)
                .map(|us| VH::from_timestamp64(us, 0, TimeUnit::Microsecond)),
            "datetime",
        ),
        _ => {
            let unit =
                vh_str(args[1], st).ok_or_else(|| String::from("date_part unit must be string"))?;
            let part = match u.tag() {
                VT::Timestamp64 => {
                    let (t, _, unit_t) =
                        u.as_timestamp64().unwrap_or((0, 0, TimeUnit::Microsecond));
                    let us = match unit_t {
                        TimeUnit::Second => t.saturating_mul(1_000_000),
                        TimeUnit::Millisecond => t.saturating_mul(1_000),
                        TimeUnit::Microsecond => t,
                        TimeUnit::Nanosecond => t.div_euclid(1_000),
                    };
                    extract_date_part(us, &unit)
                }
                VT::Date32 => {
                    extract_date_part_from_parts(u.as_date32().unwrap_or(0), 0, 0, 0, 0, &unit)
                }
                _ => return Err(String::from("date_part expects date or datetime")),
            };
            part.map(VH::from_i64)
                .ok_or_else(|| alloc::format!("unknown date_part unit '{unit}'"))
        }
    }
}

pub(super) fn vh_merge_patch(target: VH, patch: VH, st: &mut VmStore<'_>) -> VH {
    let Ok(pe) = vh_to_obj(patch, st) else {
        return patch;
    };
    let mut te = vh_to_obj(target, st).unwrap_or_default();
    for (k, v) in pe {
        if unwrap_val(v, st).tag() == VT::Null {
            te.retain(|(ek, _)| ek != &k);
        } else if let Some(p) = te.iter().position(|(ek, _)| ek == &k) {
            te[p].1 = vh_merge_patch(te[p].1, v, st);
        } else {
            let c = vh_merge_patch(make_obj(Vec::new(), st), v, st);
            te.push((k, c));
        }
    }
    make_obj(te, st)
}

pub(super) fn vh_prune(v: VH, drop_empty: bool, st: &mut VmStore<'_>) -> VH {
    let keep = |x: VH, st: &mut VmStore<'_>| -> Option<VH> {
        if matches!(unwrap_val(x, st).tag(), VT::Null | VT::Absent) {
            return None;
        }
        let cv = vh_prune(x, drop_empty, st);
        let emp = drop_empty
            && match type_name_of(unwrap_val(cv, st), st) {
                "array" => vh_to_arr(cv, st).is_ok_and(|a| a.is_empty()),
                "object" => vh_to_obj(cv, st).is_ok_and(|o| o.is_empty()),
                _ => false,
            };
        (!emp).then_some(cv)
    };
    let u = unwrap_val(v, st);
    if let Ok(es) = vh_to_obj(u, st) {
        let out = es
            .into_iter()
            .filter_map(|(k, val)| keep(val, st).map(|cv| (k, cv)))
            .collect();
        return make_obj(out, st);
    }
    if !matches!(u.tag(), VT::Null | VT::Absent)
        && let Ok(xs) = vh_to_arr(u, st)
    {
        let out = xs.into_iter().filter_map(|el| keep(el, st)).collect();
        return st.alloc_array(out);
    }
    v
}

pub(super) fn vh_extract_text(h: VH, st: &mut VmStore<'_>) -> String {
    let inner = unwrap_anno(h, st);
    if let Some((tid, nidx)) = inner.as_tree_node()
        && let Some(tv) = st.tape_view(tid)
        && let Some(&node) = tv
            .nodes
            .get(nidx as usize)
            .filter(|n| n.kind() == Some(NK::Element))
    {
        let end = (nidx as usize)
            .saturating_add(node.n() as usize)
            .min(tv.nodes.len());
        let (mut out, mut buf) = (String::new(), Vec::new());
        for &cn in tv.nodes[nidx as usize + 1..end]
            .iter()
            .filter(|n| n.kind() == Some(NK::Text))
        {
            out.push_str(&String::from_utf8_lossy(tv.key_bytes(cn, &mut buf)));
        }
        return out;
    }
    let u = unwrap_val(inner, st);
    if let Some(s) = st.str_ref(&u) {
        String::from(s)
    } else if let Ok(xs) = vh_to_arr(u, st) {
        xs.into_iter()
            .map(|x| vh_extract_text(x, st))
            .collect::<Vec<_>>()
            .join("\n")
    } else {
        vh_display(u, st).unwrap_or_default()
    }
}

pub(super) fn tree_node_loc_parts(
    h: VH,
    st: &VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
) -> Option<(usize, usize, usize, usize)> {
    let (tid, nidx) = unwrap_anno(h, st).as_tree_node()?;
    let tv = st.tape_view(tid)?;
    let (nodes, src) = (tv.nodes, tv.src);
    let (node, src_len) = (*nodes.get(nidx as usize)?, src.len());
    let is_elem = node.kind() == Some(NK::Element);
    let in_arena = |n: crate::model::Node| (n.flags() & node_flags::IN_ARENA) != 0;
    let off = |n: crate::model::Node| ((n.lo() & SPAN_OFFSET_MASK) as usize).min(src_len);
    let start = if is_elem {
        nodes
            .get(nidx as usize + 1)
            .filter(|&&t| !in_arena(t))
            .map_or(0, |&t| {
                let lo = off(t);
                lo - usize::from(lo > 0 && src.get(lo - 1) == Some(&b'<'))
            })
    } else if in_arena(node) {
        0
    } else {
        off(node)
    };
    let is_json = hooks
        .sq_host
        .as_deref()
        .and_then(SqHostHook::doc_meta)
        .is_some_and(|(_, fmt, _)| fmt == "json");
    let end = if node.is_container() {
        let lim = (nidx as usize)
            .saturating_add(node.n() as usize)
            .min(nodes.len());
        let leaf_end = |n: crate::model::Node| off(n).saturating_add(n.n() as usize).min(src_len);
        let sub = &nodes[nidx as usize + 1..lim];
        let mut max_end = if is_json && !is_elem {
            sub.iter()
                .rev()
                .find(|&&n| !n.is_container() && !in_arena(n))
                .map_or(start, |&n| leaf_end(n))
        } else {
            sub.iter()
                .filter(|&&n| !n.is_container() && !in_arena(n))
                .map(|&n| leaf_end(n))
                .max()
                .unwrap_or(start)
        };
        if is_elem && let Some(rel) = src[max_end.min(src_len)..].iter().position(|&b| b == b'>') {
            max_end = (max_end + rel + 1).min(src_len);
        }
        max_end.max(start)
    } else {
        start.saturating_add(node.n() as usize).min(src_len)
    };
    let (ln, cl) = hooks
        .sq_host
        .as_deref_mut()
        .and_then(|h| h.line_col(src, start))
        .unwrap_or_else(|| offset_to_line_col(src, start));
    Some((start, end.saturating_sub(start), ln, cl))
}

pub(super) fn tree_node_loc(
    h: VH,
    st: &mut VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
) -> Option<VH> {
    let (off, len, line, col) = tree_node_loc_parts(h, st, hooks)?;
    let mut rec = vec![
        (String::from("offset"), VH::from_i64(off as i64)),
        (String::from("length"), VH::from_i64(len as i64)),
        (String::from("line"), VH::from_i64(line as i64)),
        (String::from("column"), VH::from_i64(col as i64)),
    ];
    if let Some((_, fmt, file)) = hooks.sq_host.as_deref().and_then(SqHostHook::doc_meta) {
        rec.push((String::from("format"), st.alloc_owned_str(fmt.as_bytes())));
        if let Some(f) = file {
            rec.push((String::from("file"), st.alloc_owned_str(f.as_bytes())));
        }
    }
    Some(make_obj(rec, st))
}

fn is_valid_iso_time(s: &str) -> bool {
    let b = s.as_bytes();
    let p2 = |i: usize| {
        (b[i].is_ascii_digit() && b[i + 1].is_ascii_digit())
            .then(|| (b[i] - b'0') * 10 + (b[i + 1] - b'0'))
    };
    if b.len() < 8 || b[2] != b':' || b[5] != b':' {
        return false;
    }
    if !matches!((p2(0), p2(3), p2(6)), (Some(h), Some(m), Some(s)) if h <= 23 && m <= 59 && s <= 60)
    {
        return false;
    }
    let mut rest = &b[8..];
    if let Some(after) = rest.strip_prefix(b".") {
        let n = after.iter().take_while(|c| c.is_ascii_digit()).count();
        if n == 0 {
            return false;
        }
        rest = &after[n..];
    }
    matches!(rest, b"" | b"Z" | b"z")
        || (rest.len() == 6
            && matches!(rest[0], b'+' | b'-')
            && rest[3] == b':'
            && rest[1..3].iter().chain(&rest[4..6]).all(u8::is_ascii_digit))
}

pub(super) fn validate_vh_type(
    val: VH,
    tid: u32,
    sq_specs: &SqSpecs,
    path: &str,
    st: &mut VmStore<'_>,
    depth: usize,
) -> Result<(), String> {
    if depth > 64 {
        return Err(String::from("shape validation depth limit exceeded"));
    }
    let Some(spec) = sq_specs.types.get(tid as usize) else {
        return Ok(());
    };
    let u = unwrap_val(val, st);
    let loc_s = if path.is_empty() { "/" } else { path };
    let exp = |w: &str, st: &VmStore<'_>| {
        alloc::format!("at {loc_s}: expected {w}, got {}", type_name_of(u, st))
    };
    match spec {
        SqTypeSpec::Any => Ok(()),
        SqTypeSpec::Union(alts) => alts
            .iter()
            .any(|&a| validate_vh_type(u, a, sq_specs, path, st, depth + 1).is_ok())
            .then_some(())
            .ok_or_else(|| alloc::format!("at {loc_s}: value does not match union")),
        SqTypeSpec::Nullable(_) if matches!(u.tag(), VT::Null | VT::Absent) => Ok(()),
        SqTypeSpec::Nullable(inner) => validate_vh_type(u, *inner, sq_specs, path, st, depth + 1),
        SqTypeSpec::Prim(p) => {
            let ok = match p {
                SqPrimType::Bool => u.tag() == VT::Bool,
                SqPrimType::Int => as_i64(u, st).is_some(),
                SqPrimType::Float | SqPrimType::Number => as_f64(u, st).is_some(),
                SqPrimType::String => st.str_ref(&u).is_some(),
                SqPrimType::Bytes => matches!(u.tag(), VT::BytesInline | VT::BytesSpan),
                SqPrimType::Date => {
                    u.tag() == VT::Date32
                        || st
                            .str_ref(&u)
                            .is_some_and(|s| parse_iso_date32(s).is_some())
                }
                SqPrimType::Time => st.str_ref(&u).is_some_and(is_valid_iso_time),
                SqPrimType::DateTime => {
                    u.tag() == VT::Timestamp64
                        || st
                            .str_ref(&u)
                            .is_some_and(|s| parse_iso_timestamp_us(s).is_some())
                }
            };
            ok.then_some(()).ok_or_else(|| exp(p.name(), st))
        }
        SqTypeSpec::List(elem) => vh_to_arr(u, st)
            .map_err(|_| exp("array", st))?
            .into_iter()
            .enumerate()
            .try_for_each(|(i, el)| {
                validate_vh_type(
                    el,
                    *elem,
                    sq_specs,
                    &alloc::format!("{path}/{i}"),
                    st,
                    depth + 1,
                )
            }),
        SqTypeSpec::Map(val_ty) => vh_to_obj(u, st)
            .map_err(|_| exp("object", st))?
            .into_iter()
            .try_for_each(|(k, v)| {
                validate_vh_type(
                    v,
                    *val_ty,
                    sq_specs,
                    &alloc::format!("{path}/{k}"),
                    st,
                    depth + 1,
                )
            }),
        SqTypeSpec::Object(fields, open) => {
            let es = vh_to_obj(u, st).map_err(|_| exp("object", st))?;
            for (fname, opt, fty) in fields {
                match find_entry(&es, fname) {
                    Some(fv) => validate_vh_type(
                        fv,
                        *fty,
                        sq_specs,
                        &alloc::format!("{path}/{fname}"),
                        st,
                        depth + 1,
                    )?,
                    None if *opt => {}
                    None => {
                        return Err(alloc::format!(
                            "at {loc_s}: missing required field '{fname}'"
                        ));
                    }
                }
            }
            if !*open
                && let Some((ek, _)) = es
                    .iter()
                    .find(|(ek, _)| !fields.iter().any(|(f, _, _)| f == ek))
            {
                return Err(alloc::format!("at {loc_s}: unexpected field '{ek}'"));
            }
            Ok(())
        }
        SqTypeSpec::Named(named) => match sq_specs.shapes.iter().find(|(sn, _)| sn == named) {
            Some((_, def_tid)) => validate_vh_type(u, *def_tid, sq_specs, path, st, depth + 1),
            None => Err(alloc::format!("at {loc_s}: unknown shape '{named}'")),
        },
    }
}

/// Preserves `TreeNode` provenance for array integer indexing in `EvalDialect::Sq`.
pub(crate) fn tree_index_preserve(
    tid: u32,
    nidx: u32,
    key: VH,
    st: &mut VmStore<'_>,
) -> Option<VH> {
    let idx = as_i64(key, st)?;
    let elems = tree_array_child_idxs(tid, nidx, st)?;
    let pos = if idx < 0 {
        usize::try_from(elems.len() as i64 + idx).ok()
    } else {
        Some(idx as usize)
    };
    Some(
        pos.and_then(|p| elems.get(p).copied())
            .map_or(VH::ABSENT, |ei| VH::from_tree_node(tid, ei)),
    )
}

/// Resolves an XML `NodeKind::Document` or `NodeKind::Element` field step directly on a [`crate::model::TreeTape`].
pub(crate) fn tree_markup_field(
    tid: u32,
    nidx: u32,
    kb: &[u8],
    missing: VH,
    st: &mut VmStore<'_>,
) -> Option<VH> {
    let mut matches = Vec::new();
    {
        let tv = st.tape_view(tid)?;
        let (nodes, node) = (tv.nodes, *tv.nodes.get(nidx as usize)?);
        let kind = node
            .kind()
            .filter(|k| matches!(k, NK::Document | NK::Element))?;
        let end = (nidx as usize)
            .saturating_add(node.n() as usize)
            .min(nodes.len());
        let mut cur =
            nidx as usize + 1 + usize::from(kind == NK::Element && nidx as usize + 1 < end);
        if kind == NK::Element {
            while cur + 1 < end && nodes[cur + 1].kind() == Some(NK::Attr) {
                cur += 2;
            }
        }
        let mut buf = Vec::new();
        while cur < end {
            if nodes[cur].kind() == Some(NK::Element)
                && cur + 1 < end
                && tv.key_bytes(nodes[cur + 1], &mut buf) == kb
            {
                matches.push(cur as u32);
            }
            cur = tape_next_sibling(nodes, cur);
        }
    }
    Some(match matches.as_slice() {
        [] => missing,
        &[ci] => VH::from_tree_node(tid, ci),
        _ => st.alloc_array(
            matches
                .into_iter()
                .map(|ci| VH::from_tree_node(tid, ci))
                .collect(),
        ),
    })
}
