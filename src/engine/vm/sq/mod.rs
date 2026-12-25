//! `sq` native builtins and runtime helpers (`dispatch`, `agg`, `search`, `types`, `fast_check`),
//! operating directly on [`ValueHandle`] and [`VmStore`].

mod agg;
mod dispatch;
mod fast_check;
mod search;
mod types;

use alloc::string::String;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::engine::auto::RegexCache;
use crate::host::CancelToken;
use crate::ir::WindowFrame;
use crate::model::NodeKind as NK;
use crate::model::columnar::{ScalarValue, TimeUnit};
use crate::model::write::{format_date32, format_timestamp64};

use super::exec::unbox_primitive;
use super::jq::{
    EvalLimits, array_elements, cmp_jq_checked, handle_to_json, handle_to_scalar, jq_equal,
    type_name_of, write_handle_json_with_work,
};
use super::jq_math::handle_as_f64;
use super::store::{VmStore, tape_next_sibling};
use super::value::{ArenaSlotKind as ASK, ValueHandle as VH, ValueTag as VT};

pub(crate) use dispatch::eval_sq_builtin_id;
pub(crate) use types::{tree_index_preserve, tree_markup_field};

#[rustfmt::skip]
pub(super) const KNOWN_SQ_FACTS: &[&str] = &[
    "comment", "comment_inline", "comment_foot", "style", "tag", "anchor", "alias", "name", "attrs",
];

pub(crate) enum SqBuiltinOut {
    One(VH),
    Stream(Vec<VH>),
}

/// Optional host bridge injected by `ops::query` for CST updates, windows, PEG, regex cache, and
/// finding sinks.
pub trait SqHostHook {
    /// Records one `sq` `update { ... }` intent (`0=set..10=merge`).
    #[allow(clippy::too_many_arguments)]
    fn record_update_intent(
        &mut self,
        _: u8,
        _: VH,
        _: Option<u32>,
        _: Option<&str>,
        _: VH,
        _: Option<&str>,
        _: VH,
        _: Option<u32>,
        _: &mut VmStore<'_>,
    ) -> Result<(), String> {
        Err(String::from("update intent recording requires host bridge"))
    }
    /// Begins a nested `doc update` intent frame and returns a savepoint mark.
    fn begin_doc_update(&mut self) -> usize {
        0
    }
    /// Finishes a nested `doc update` frame started at `mark` and applies recorded intents.
    fn finish_doc_update(&mut self, _: VH, _: usize, _: &mut VmStore<'_>) -> Result<VH, String> {
        Err(String::from("doc update requires CST host bridge"))
    }
    /// Returns `(raw_bytes, format_name, file_name)` of the root input document if available.
    fn doc_meta(&self) -> Option<(&[u8], &str, Option<&str>)> {
        None
    }
    /// Parses `input` with PEG grammar `src`, returning `(matched_handle, bytes_consumed)`.
    fn eval_peg(
        &mut self,
        _: &str,
        _: &[u8],
        _: Option<&str>,
        _: bool,
        _: &mut VmStore<'_>,
    ) -> Result<Option<(VH, usize)>, String> {
        Err(String::from("PEG parsing requires host bridge"))
    }
    /// Evaluates a window function over pre-evaluated partition/order/argument handle arrays.
    #[allow(clippy::too_many_arguments)]
    fn eval_window(
        &mut self,
        _: &str,
        _: &[(bool, Option<bool>)],
        _: bool,
        _: Option<WindowFrame>,
        _: &[VH],
        _: &[VH],
        _: &[VH],
        _: &[VH],
        _: &mut VmStore<'_>,
        _: Option<&dyn CancelToken>,
    ) -> Result<Vec<VH>, String> {
        Err(String::from("window evaluation requires host bridge"))
    }
    /// Maximum evaluation work budget for bulk `sq` builtins.
    fn max_steps(&self) -> u64 {
        super::DEFAULT_MAX_STEPS
    }
    /// Optional per-session [`RegexCache`] reused across `sq` regex calls.
    fn regex_cache(&mut self) -> Option<&mut RegexCache> {
        None
    }
    /// Optional cached 1-based `(line, col)` lookup for `src` at byte `offset`.
    fn line_col(&mut self, _: &[u8], _: usize) -> Option<(usize, usize)> {
        None
    }
    /// Returns `true` when this host collects findings directly via [`Self::record_finding`].
    fn has_finding_sink(&self) -> bool {
        false
    }
    /// Optional direct sink for `check { ... }` findings (`loc` = `(offset, len, line, col)`).
    fn record_finding(
        &mut self,
        _: bool,
        _: &str,
        _: Option<(usize, usize, Option<usize>, Option<usize>)>,
        _: Option<&str>,
        _: Option<&str>,
    ) -> bool {
        false
    }
}

macro_rules! obj {
    ($st:expr; $($k:expr => $v:expr),* $(,)?) => {
        crate::engine::vm::sq::make_obj(alloc::vec![$((alloc::string::String::from($k), $v)),*], $st)
    };
}
pub(super) use obj;

#[inline]
pub(super) fn unwrap_val(h: VH, st: &mut VmStore<'_>) -> VH {
    unbox_primitive(h, st)
}
#[inline]
pub(super) fn unwrap_anno(h: VH, st: &VmStore<'_>) -> VH {
    if h.tag() == VT::Annotated {
        st.unwrap_annotated(h)
    } else {
        h
    }
}
#[inline]
pub(super) fn raw_f64(u: VH, st: &VmStore<'_>) -> Option<f64> {
    handle_as_f64(u, st)
}
#[inline]
pub(super) fn raw_i64(u: VH) -> Option<i64> {
    match u.tag() {
        VT::Int => u.as_i64(),
        VT::UInt => u.as_u64().and_then(|x| i64::try_from(x).ok()),
        _ => None,
    }
}
#[inline]
pub(super) fn as_f64(h: VH, st: &mut VmStore<'_>) -> Option<f64> {
    let u = unwrap_val(h, st);
    raw_f64(u, st)
}
#[inline]
pub(super) fn as_i64(h: VH, st: &mut VmStore<'_>) -> Option<i64> {
    raw_i64(unwrap_val(h, st))
}
#[inline]
pub(super) fn vh_str(h: VH, st: &mut VmStore<'_>) -> Option<String> {
    let u = unwrap_val(h, st);
    st.str_ref(&u).map(String::from)
}
#[inline]
pub(super) fn vh_bytes(h: VH, st: &mut VmStore<'_>) -> Option<Vec<u8>> {
    let u = unwrap_val(h, st);
    matches!(
        u.tag(),
        VT::StrInline | VT::StrSpan | VT::BytesInline | VT::BytesSpan
    )
    .then(|| st.str_bytes(&u).to_vec())
}
#[inline]
pub(super) fn next_char_pos(s: &str, pos: usize) -> usize {
    pos + s[pos..].chars().next().map_or(1, char::len_utf8)
}

pub(super) fn tree_array_child_idxs(tid: u32, nidx: u32, st: &VmStore<'_>) -> Option<Vec<u32>> {
    let tv = st.tape_view(tid)?;
    let node = *tv
        .nodes
        .get(nidx as usize)
        .filter(|n| n.kind() == Some(NK::Array))?;
    let end = (nidx as usize)
        .saturating_add(node.n() as usize)
        .min(tv.nodes.len());
    let (mut idxs, mut cur) = (
        Vec::with_capacity(tv.container_len(nidx).unwrap_or(0) as usize),
        nidx as usize + 1,
    );
    while cur < end {
        idxs.push(cur as u32);
        cur = tape_next_sibling(tv.nodes, cur);
    }
    Some(idxs)
}

pub(super) fn vh_to_arr(h: VH, st: &mut VmStore<'_>) -> Result<Vec<VH>, String> {
    let u = unwrap_val(h, st);
    if matches!(u.tag(), VT::Null | VT::Absent) {
        return Ok(Vec::new());
    }
    if let Some((tid, nidx)) = u.as_tree_node() {
        if let Some(idxs) = tree_array_child_idxs(tid, nidx, st) {
            return Ok(idxs
                .into_iter()
                .map(|i| VH::from_tree_node(tid, i))
                .collect());
        }
    } else if let Some(xs) = array_elements(u, st) {
        return Ok(xs);
    } else if u.tag() == VT::VariantRef
        && let ScalarValue::List(xs) = handle_to_scalar(u, st)
    {
        return Ok(xs.iter().map(|x| st.from_scalar(x)).collect());
    }
    Err(alloc::format!(
        "expected array or sequence, got {}",
        type_name_of(u, st)
    ))
}

pub(super) fn vh_to_obj(h: VH, st: &mut VmStore<'_>) -> Result<Vec<(String, VH)>, String> {
    let u = unwrap_val(h, st);
    if u.tag() == VT::ArenaObj
        && let Some(ASK::Object(o)) = u
            .arena_slot()
            .and_then(|s| st.arena.slot(s))
            .map(|s| &s.kind)
    {
        return Ok(o
            .entries
            .clone()
            .into_iter()
            .map(|(k, v)| (String::from_utf8_lossy(st.str_bytes(&k)).into_owned(), v))
            .collect());
    }
    if let Some((tid, nidx)) = u.as_tree_node()
        && let Some(tv) = st.tape_view(tid)
        && tv.nodes.get(nidx as usize).and_then(|n| n.kind()) == Some(NK::Object)
    {
        let mut buf = Vec::new();
        return Ok(tv
            .object_pairs(nidx as usize)
            .into_iter()
            .map(|(ki, vi)| {
                let k = String::from_utf8_lossy(tv.key_bytes(tv.nodes[ki as usize], &mut buf))
                    .into_owned();
                (k, VH::from_tree_node(tid, vi))
            })
            .collect());
    }
    if u.tag() == VT::VariantRef
        && let ScalarValue::Struct(fs) = handle_to_scalar(u, st)
    {
        return Ok(fs
            .into_iter()
            .map(|(k, v)| (String::from(k.as_ref()), st.from_scalar(&v)))
            .collect());
    }
    Err(alloc::format!(
        "expected object, got {}",
        type_name_of(u, st)
    ))
}

#[inline]
pub(super) fn find_entry(entries: &[(String, VH)], k: &str) -> Option<VH> {
    entries.iter().rfind(|(ek, _)| ek == k).map(|(_, v)| *v)
}
#[inline]
pub(super) fn vh_obj_get(h: VH, key: &str, st: &mut VmStore<'_>) -> Option<VH> {
    find_entry(&vh_to_obj(h, st).ok()?, key)
}
pub(super) fn push_unique(out: &mut Vec<VH>, val: VH, st: &mut VmStore<'_>) {
    if !out.iter().any(|&x| jq_equal(x, val, st)) {
        out.push(val);
    }
}

#[inline]
pub(super) fn check_sq_mem(
    st: &VmStore<'_>,
    limits: EvalLimits<'_>,
    msg: &'static str,
) -> Result<(), String> {
    if limits.max_mem_bytes > 0 && st.estimated_owned_bytes() > limits.max_mem_bytes {
        return Err(String::from(msg));
    }
    Ok(())
}

pub(super) fn make_obj(entries: Vec<(String, VH)>, st: &mut VmStore<'_>) -> VH {
    let pairs = entries
        .into_iter()
        .filter(|(_, v)| v.tag() != VT::Absent)
        .map(|(k, v)| (st.alloc_owned_str(k.as_bytes()), v))
        .collect();
    st.alloc_object(pairs)
}

pub(super) fn upsert_entry(entries: &mut Vec<(String, VH)>, k: String, v: VH) {
    if let Some(p) = entries.iter().position(|(ek, _)| ek == &k) {
        entries[p].1 = v;
    } else {
        entries.push((k, v));
    }
}

pub(super) fn vh_display_into_limited(
    h: VH,
    st: &mut VmStore<'_>,
    out: &mut String,
    limits: EvalLimits<'_>,
    ctx: &str,
) -> Result<(), String> {
    let str_lim = limits.str_limit();
    let u = unwrap_val(h, st);
    match u.tag() {
        VT::Absent => return Err(String::from("absent value cannot be converted to string")),
        VT::StrInline | VT::StrSpan => {
            let s = st.str_ref(&u).unwrap_or("");
            if out.len().saturating_add(s.len()) > str_lim {
                return Err(alloc::format!("{ctx} exceeds memory limit"));
            }
            out.push_str(s);
        }
        VT::Date32 => {
            format_date32(u.as_date32().unwrap_or(0), out);
            if out.len() > str_lim {
                return Err(alloc::format!("{ctx} exceeds memory limit"));
            }
        }
        VT::Timestamp64 => {
            let (ticks, tz, unit) = u.as_timestamp64().unwrap_or((0, 0, TimeUnit::Microsecond));
            format_timestamp64(ticks, unit, tz, out);
            if out.len() > str_lim {
                return Err(alloc::format!("{ctx} exceeds memory limit"));
            }
        }
        _ => {
            let mut work = limits.work_used.map_or(0, core::cell::Cell::get);
            let res = write_handle_json_with_work(
                u,
                st,
                out,
                str_lim,
                &mut work,
                limits.max_work,
                limits.cancel,
            );
            if let Some(cell) = limits.work_used {
                cell.set(work);
            }
            res?;
        }
    }
    Ok(())
}

pub(super) fn vh_display_limited(
    h: VH,
    st: &mut VmStore<'_>,
    limits: EvalLimits<'_>,
    ctx: &str,
) -> Result<String, String> {
    let mut out = String::new();
    vh_display_into_limited(h, st, &mut out, limits, ctx)?;
    Ok(out)
}

pub(super) fn vh_display_into(h: VH, st: &mut VmStore<'_>, out: &mut String) -> Result<(), String> {
    let u = unwrap_val(h, st);
    match u.tag() {
        VT::Absent => return Err(String::from("absent value cannot be converted to string")),
        VT::StrInline | VT::StrSpan => out.push_str(st.str_ref(&u).unwrap_or("")),
        VT::Date32 => format_date32(u.as_date32().unwrap_or(0), out),
        VT::Timestamp64 => {
            let (ticks, tz, unit) = u.as_timestamp64().unwrap_or((0, 0, TimeUnit::Microsecond));
            format_timestamp64(ticks, unit, tz, out);
        }
        _ => out.push_str(&handle_to_json(u, st)),
    }
    Ok(())
}

pub(super) fn vh_display(h: VH, st: &mut VmStore<'_>) -> Result<String, String> {
    let mut out = String::new();
    vh_display_into(h, st, &mut out)?;
    Ok(out)
}

pub(super) fn sq_cmp_sort(
    a: VH,
    b: VH,
    desc: bool,
    nf: Option<bool>,
    st: &mut VmStore<'_>,
) -> Ordering {
    let (au, bu) = (unwrap_val(a, st), unwrap_val(b, st));
    match (
        matches!(au.tag(), VT::Null | VT::Absent),
        matches!(bu.tag(), VT::Null | VT::Absent),
    ) {
        (true, true) => Ordering::Equal,
        (true, false) => {
            if nf.unwrap_or(false) {
                Ordering::Less
            } else {
                Ordering::Greater
            }
        }
        (false, true) => {
            if nf.unwrap_or(false) {
                Ordering::Greater
            } else {
                Ordering::Less
            }
        }
        (false, false) => {
            let ord = cmp_jq_checked(au, bu, st, None).unwrap_or(Ordering::Equal);
            if desc { ord.reverse() } else { ord }
        }
    }
}

pub(super) struct Cx<'a, 'src> {
    pub(super) name: &'a str,
    pub(super) args: &'a [VH],
    pub(super) st: &'a mut VmStore<'src>,
}

impl<'src> Cx<'_, 'src> {
    #[inline]
    pub(super) fn a(&self, i: usize) -> VH {
        *self.args.get(i).unwrap_or(&VH::ABSENT)
    }
    #[inline]
    pub(super) fn i(&mut self, i: usize) -> Option<i64> {
        as_i64(self.a(i), self.st)
    }
    #[inline]
    pub(super) fn u(&mut self, i: usize) -> VH {
        unwrap_val(self.a(i), self.st)
    }
    pub(super) fn s(&mut self, i: usize) -> Result<String, String> {
        vh_str(self.a(i), self.st)
            .ok_or_else(|| alloc::format!("{}(): argument {} must be string", self.name, i + 1))
    }
    pub(super) fn b(&mut self, i: usize) -> Result<Vec<u8>, String> {
        vh_bytes(self.a(i), self.st).ok_or_else(|| {
            alloc::format!(
                "{}(): argument {} must be string or bytes",
                self.name,
                i + 1
            )
        })
    }
    pub(super) fn f(&mut self, i: usize) -> Result<f64, String> {
        as_f64(self.a(i), self.st)
            .ok_or_else(|| alloc::format!("{}(): argument {} must be numeric", self.name, i + 1))
    }
    pub(super) fn arr(&mut self, i: usize) -> Result<Vec<VH>, String> {
        vh_to_arr(self.a(i), self.st)
    }
    pub(super) fn obj(&mut self, i: usize) -> Result<Vec<(String, VH)>, String> {
        vh_to_obj(self.a(i), self.st)
    }
    pub(super) fn nums(&mut self, i: usize) -> Result<Vec<f64>, String> {
        self.arr(i)?
            .into_iter()
            .filter_map(|it| {
                let u = unwrap_val(it, self.st);
                (!matches!(u.tag(), VT::Null | VT::Absent)).then(|| {
                    raw_f64(u, self.st).ok_or_else(|| {
                        alloc::format!(
                            "{}() expects numbers, got {}",
                            self.name,
                            type_name_of(u, self.st)
                        )
                    })
                })
            })
            .collect()
    }
    #[inline]
    pub(super) fn so(&mut self, s: &[u8]) -> Result<SqBuiltinOut, String> {
        Ok(SqBuiltinOut::One(self.st.alloc_owned_str(s)))
    }
    #[inline]
    pub(super) fn ao(&mut self, v: Vec<VH>) -> Result<SqBuiltinOut, String> {
        Ok(SqBuiltinOut::One(self.st.alloc_array(v)))
    }
    #[inline]
    pub(super) fn oo(&mut self, e: Vec<(String, VH)>) -> Result<SqBuiltinOut, String> {
        Ok(SqBuiltinOut::One(make_obj(e, self.st)))
    }
}
