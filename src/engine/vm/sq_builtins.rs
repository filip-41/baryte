//! `sq` native builtins and runtime helpers operating directly on [`ValueHandle`] and [`VmStore`].
//!
//! Shares the unified `JqVm` value model, zero-copy [`crate::model::TreeTape`] provenance,
//! vectorized [`crate::engine::window::eval_window`], [`crate::engine::stdlib`],
//! [`crate::engine::sketches`], and [`crate::engine::auto`].

#![forbid(unsafe_code)]

use alloc::string::String;
#[cfg(feature = "engine-peg")]
use alloc::sync::Arc;
use alloc::{vec, vec::Vec};
use core::cmp::Ordering;

use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD as B64_STD, URL_SAFE, URL_SAFE_NO_PAD};

use crate::engine::sketches::{DdSketch, KllSketch, UltraLogLog};
#[cfg(feature = "ops-query")]
use crate::engine::stdlib::scalars_to_column;
use crate::engine::stdlib::{
    base32_decode_str, base32_encode_bytes, base58_decode_str, base58_encode_bytes, bytes_to_hex,
    civil_from_days, crc32_ieee, day_of_year, fnv1a64_bytes, hex_decode_bytes, hmac_sha256_bytes,
    hmac_sha512_bytes, html_escape_str, md5_bytes, net, parse_iso_date32, parse_iso_timestamp_us,
    sha1_bytes, sha256_bytes, sha512_bytes, stats, url_decode_bytes, url_encode_bytes,
    uuid_v7_string, weekday_from_days,
};
use crate::host::CancelToken;
#[cfg(feature = "ops-query")]
use crate::host::InlineExecutor;
#[cfg(feature = "ops-query")]
use crate::ir::{
    CmpMode, FrameBound, FrameExclude, FrameKind, NullTreatment, SortKey, WindowFrame, WindowOp,
    WindowSpec,
};
use crate::ir::{JqProgram, SqPatternKind};
use crate::model::columnar::hash::hash_bytes;
#[cfg(feature = "ops-query")]
use crate::model::columnar::{ColumnVector, LogicalType, OwnedBatch};
use crate::model::columnar::{ScalarValue, TimeUnit};
use crate::model::facts::FactKind;
use crate::model::write::{format_date32, format_timestamp64};
use crate::model::{NodeKind as NK, offset_to_line_col};

use super::exec::unbox_primitive;
use super::jq::{
    apply_with_facts, array_elements, cmp_jq_checked, eval_fact_step, handle_to_json,
    handle_to_scalar, jq_equal, type_name_of,
};
use super::jq_exec::JqRuntimeHooks;
use super::store::{VmStore, tape_next_sibling};
use super::value::{ArenaSlotKind as ASK, ValueHandle as VH, ValueTag as VT};

#[cfg(feature = "engine-peg")]
use crate::engine::auto::{CompiledRegex, RegexCache, RegexOptions, RegexScratch};

const KNOWN_SQ_FACTS: &[&str] = &[
    "comment",
    "comment_inline",
    "comment_foot",
    "style",
    "tag",
    "anchor",
    "alias",
    "name",
    "attrs",
];

/// Output of an `sq` builtin invoked by `Op::CallBuiltin` under `EvalDialect::Sq`.
pub(crate) enum SqBuiltinOut {
    /// Single value handle pushed onto the VM stack.
    One(VH),
    /// Multi-value stream yielded lazily through `ForkKind::EmbedStream`.
    Stream(Vec<VH>),
}

/// Optional host bridge injected by `ops::query` for CST `doc update` and raw document metadata.
pub trait SqHostHook {
    /// Applies an array of update intents against `target`, returning the updated handle.
    fn eval_doc_update(
        &mut self,
        target: VH,
        intents: VH,
        store: &mut VmStore<'_>,
    ) -> Result<VH, String>;

    /// Returns `(raw_bytes, format_name, file_name)` of the root input document if available.
    fn doc_meta(&self) -> Option<(&[u8], &str, Option<&str>)> {
        None
    }

    /// Parses `input` with PEG grammar `src`, returning `(matched_handle, bytes_consumed)`.
    fn eval_peg(
        &mut self,
        _src: &str,
        _input: &[u8],
        _rule: Option<&str>,
        _partial: bool,
        _store: &mut VmStore<'_>,
    ) -> Result<Option<(VH, usize)>, String> {
        Err(String::from("PEG parsing requires host bridge"))
    }

    /// Maximum evaluation work budget for bulk `sq` builtins (e.g. `group by`).
    fn max_steps(&self) -> u64 {
        super::DEFAULT_MAX_STEPS
    }

    /// Optional per-session [`RegexCache`] reused across `sq` regex calls.
    #[cfg(feature = "engine-peg")]
    fn regex_cache(&mut self) -> Option<&mut RegexCache> {
        None
    }

    /// Optional cached 1-based `(line, col)` lookup for `src` at byte `offset`.
    fn line_col(&mut self, _src: &[u8], _offset: usize) -> Option<(usize, usize)> {
        None
    }

    /// Returns `true` when this host collects findings directly via [`Self::record_finding`].
    fn has_finding_sink(&self) -> bool {
        false
    }

    /// Optional direct sink for `check { ... }` findings (`loc` = `(offset, length, line, col)`).
    /// Returns `true` when recorded directly, skipping intermediate VM `ArenaObj` construction.
    fn record_finding(
        &mut self,
        _is_warning: bool,
        _message: &str,
        _loc: Option<(usize, usize, Option<usize>, Option<usize>)>,
        _loc_format: Option<&str>,
        _loc_file: Option<&str>,
    ) -> bool {
        false
    }
}

impl<T: SqHostHook + ?Sized> SqHostHook for &mut T {
    fn eval_doc_update(
        &mut self,
        target: VH,
        intents: VH,
        store: &mut VmStore<'_>,
    ) -> Result<VH, String> {
        (**self).eval_doc_update(target, intents, store)
    }

    fn doc_meta(&self) -> Option<(&[u8], &str, Option<&str>)> {
        (**self).doc_meta()
    }

    fn eval_peg(
        &mut self,
        src: &str,
        input: &[u8],
        rule: Option<&str>,
        partial: bool,
        store: &mut VmStore<'_>,
    ) -> Result<Option<(VH, usize)>, String> {
        (**self).eval_peg(src, input, rule, partial, store)
    }

    fn max_steps(&self) -> u64 {
        (**self).max_steps()
    }

    #[cfg(feature = "engine-peg")]
    fn regex_cache(&mut self) -> Option<&mut RegexCache> {
        (**self).regex_cache()
    }

    fn line_col(&mut self, src: &[u8], offset: usize) -> Option<(usize, usize)> {
        (**self).line_col(src, offset)
    }

    fn has_finding_sink(&self) -> bool {
        (**self).has_finding_sink()
    }

    fn record_finding(
        &mut self,
        is_warning: bool,
        message: &str,
        loc: Option<(usize, usize, Option<usize>, Option<usize>)>,
        loc_format: Option<&str>,
        loc_file: Option<&str>,
    ) -> bool {
        (**self).record_finding(is_warning, message, loc, loc_format, loc_file)
    }
}

macro_rules! obj {
    ($st:expr; $($k:expr => $v:expr),* $(,)?) => {
        make_obj(vec![$((String::from($k), $v)),*], $st)
    };
}

#[inline]
fn unwrap_val(h: VH, st: &mut VmStore<'_>) -> VH {
    unbox_primitive(h, st)
}

#[inline]
fn unwrap_anno(h: VH, st: &VmStore<'_>) -> VH {
    if h.tag() == VT::Annotated {
        st.unwrap_annotated(h)
    } else {
        h
    }
}

#[inline]
fn as_f64(h: VH, st: &mut VmStore<'_>) -> Option<f64> {
    let u = unwrap_val(h, st);
    match u.tag() {
        VT::Int => u.as_i64().map(|v| v as f64),
        VT::UInt => u.as_u64().map(|v| v as f64),
        VT::Float => u.as_f64(),
        _ => None,
    }
}

#[inline]
fn as_i64(h: VH, st: &mut VmStore<'_>) -> Option<i64> {
    let u = unwrap_val(h, st);
    match u.tag() {
        VT::Int => u.as_i64(),
        VT::UInt => u.as_u64().and_then(|x| i64::try_from(x).ok()),
        _ => None,
    }
}

#[inline]
fn vh_str(h: VH, st: &mut VmStore<'_>) -> Option<String> {
    let u = unwrap_val(h, st);
    st.str_ref(&u).map(String::from)
}

#[inline]
fn vh_bytes(h: VH, st: &mut VmStore<'_>) -> Option<Vec<u8>> {
    let u = unwrap_val(h, st);
    matches!(
        u.tag(),
        VT::StrInline | VT::StrSpan | VT::BytesInline | VT::BytesSpan
    )
    .then(|| st.str_bytes(&u).to_vec())
}

#[inline]
fn next_char_pos(s: &str, pos: usize) -> usize {
    pos + s[pos..].chars().next().map_or(1, char::len_utf8)
}

fn tree_array_child_idxs(tid: u32, nidx: u32, st: &VmStore<'_>) -> Option<Vec<u32>> {
    let tv = st.tape_view(tid)?;
    let nodes = tv.nodes;
    let node = *nodes.get(nidx as usize)?;
    if node.kind() != Some(NK::Array) {
        return None;
    }
    let end = (nidx as usize)
        .saturating_add(node.n() as usize)
        .min(nodes.len());
    let cap = tv.container_len(nidx).unwrap_or(0) as usize;
    let (mut idxs, mut cur) = (Vec::with_capacity(cap), nidx as usize + 1);
    while cur < end {
        idxs.push(cur as u32);
        cur = tape_next_sibling(nodes, cur);
    }
    Some(idxs)
}

fn vh_to_arr(h: VH, st: &mut VmStore<'_>) -> Result<Vec<VH>, String> {
    let u = unwrap_val(h, st);
    if matches!(u.tag(), VT::Null | VT::Absent) {
        return Ok(Vec::new());
    }
    if let Some((tid, nidx)) = u.as_tree_node() {
        if let Some(tv) = st.tape_view(tid)
            && let Some(&node) = tv.nodes.get(nidx as usize)
            && node.kind() == Some(NK::Array)
        {
            let nodes = tv.nodes;
            let end = (nidx as usize)
                .saturating_add(node.n() as usize)
                .min(nodes.len());
            let cap = tv.container_len(nidx).unwrap_or(0) as usize;
            let (mut out, mut cur) = (Vec::with_capacity(cap), nidx as usize + 1);
            while cur < end {
                out.push(VH::from_tree_node(tid, cur as u32));
                cur = tape_next_sibling(nodes, cur);
            }
            return Ok(out);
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

fn vh_to_obj(h: VH, st: &mut VmStore<'_>) -> Result<Vec<(String, VH)>, String> {
    let u = unwrap_val(h, st);
    if u.tag() == VT::ArenaObj
        && let Some(slot) = u.arena_slot()
        && let Some(ASK::Object(o)) = st.arena.slot(slot).map(|s| &s.kind)
    {
        let pairs = o.entries.clone();
        return Ok(pairs
            .into_iter()
            .map(|(k, v)| (String::from_utf8_lossy(st.str_bytes(&k)).into_owned(), v))
            .collect());
    }
    if let Some((tid, nidx)) = u.as_tree_node()
        && let Some(tv) = st.tape_view(tid)
        && let Some(&node) = tv.nodes.get(nidx as usize)
        && node.kind() == Some(NK::Object)
    {
        let nodes = tv.nodes;
        let end = (nidx as usize)
            .saturating_add(node.n() as usize)
            .min(nodes.len());
        let (mut pairs, mut cur, mut buf) = (Vec::new(), nidx as usize + 1, Vec::new());
        while cur + 1 < end {
            let k = String::from_utf8_lossy(tv.key_bytes(nodes[cur], &mut buf)).into_owned();
            let vi = cur + 1;
            pairs.push((k, VH::from_tree_node(tid, vi as u32)));
            cur = tape_next_sibling(nodes, vi);
        }
        return Ok(pairs);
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

fn vh_obj_get(h: VH, key: &str, st: &mut VmStore<'_>) -> Option<VH> {
    vh_to_obj(h, st)
        .ok()?
        .into_iter()
        .rfind(|(k, _)| k == key)
        .map(|(_, v)| v)
}

fn make_obj(entries: Vec<(String, VH)>, st: &mut VmStore<'_>) -> VH {
    let pairs = entries
        .into_iter()
        .filter(|(_, v)| v.tag() != VT::Absent)
        .map(|(k, v)| (st.alloc_owned_str(k.as_bytes()), v))
        .collect();
    st.alloc_object(pairs)
}

fn upsert_entry(entries: &mut Vec<(String, VH)>, k: String, v: VH) {
    if let Some(p) = entries.iter().position(|(ek, _)| ek == &k) {
        entries[p].1 = v;
    } else {
        entries.push((k, v));
    }
}

fn parse_sort_dirs(dirs_s: &str) -> Vec<(bool, Option<bool>)> {
    dirs_s
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|t| {
            let nf = match t.as_bytes().get(1) {
                Some(b'f') => Some(true),
                Some(b'l') => Some(false),
                _ => None,
            };
            (t.starts_with('d'), nf)
        })
        .collect()
}

fn vh_display_into(h: VH, st: &mut VmStore<'_>, out: &mut String) -> Result<(), String> {
    use core::fmt::Write as _;
    let u = unwrap_val(h, st);
    match u.tag() {
        VT::Absent => Err(String::from("absent value cannot be converted to string")),
        VT::Null => {
            out.push_str("null");
            Ok(())
        }
        VT::Bool => {
            out.push_str(if u.as_bool().unwrap_or(false) {
                "true"
            } else {
                "false"
            });
            Ok(())
        }
        VT::Int => {
            let _ = write!(out, "{}", u.as_i64().unwrap_or(0));
            Ok(())
        }
        VT::UInt => {
            let _ = write!(out, "{}", u.as_u64().unwrap_or(0));
            Ok(())
        }
        VT::Float => {
            let f = u.as_f64().unwrap_or(0.0);
            if !f.is_finite() {
                out.push_str("null");
            } else if f == 0.0 {
                out.push('0');
            } else if libm::trunc(f) == f && libm::fabs(f) < 9_007_199_254_740_992.0 {
                let _ = write!(out, "{}", f as i64);
            } else {
                let _ = write!(out, "{f}");
            }
            Ok(())
        }
        VT::StrInline | VT::StrSpan => {
            out.push_str(st.str_ref(&u).unwrap_or(""));
            Ok(())
        }
        VT::Date32 => {
            format_date32(u.as_i64().unwrap_or(0) as i32, out);
            Ok(())
        }
        VT::Timestamp64 => {
            format_timestamp64(u.as_i64().unwrap_or(0), TimeUnit::Microsecond, 0, out);
            Ok(())
        }
        _ => {
            out.push_str(&handle_to_json(u, st));
            Ok(())
        }
    }
}

fn vh_display(h: VH, st: &mut VmStore<'_>) -> Result<String, String> {
    let mut out = String::new();
    vh_display_into(h, st, &mut out)?;
    Ok(out)
}

fn tree_node_loc_parts(
    h: VH,
    st: &VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
) -> Option<(usize, usize, usize, usize)> {
    let (tid, nidx) = unwrap_anno(h, st).as_tree_node()?;
    let tv = st.tape_view(tid)?;
    let nodes = tv.nodes;
    let node = *nodes.get(nidx as usize)?;
    let src = tv.src;
    let src_len = src.len();
    let is_elem = node.kind() == Some(NK::Element);
    let in_arena = |n: crate::model::Node| (n.flags() & crate::model::node_flags::IN_ARENA) != 0;
    let span_off =
        |n: crate::model::Node| ((n.lo() & crate::model::SPAN_OFFSET_MASK) as usize).min(src_len);
    let start = if is_elem {
        nodes
            .get(nidx as usize + 1)
            .filter(|&&t| !in_arena(t))
            .map_or(0, |&t| {
                let lo = span_off(t);
                if lo > 0 && src.get(lo - 1) == Some(&b'<') {
                    lo - 1
                } else {
                    lo
                }
            })
    } else if in_arena(node) {
        0
    } else {
        span_off(node)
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
        let mut max_end = if is_json && !is_elem {
            nodes[nidx as usize + 1..lim]
                .iter()
                .rev()
                .find(|&&n| !n.is_container() && !in_arena(n))
                .map_or(start, |&n| {
                    span_off(n).saturating_add(n.n() as usize).min(src_len)
                })
        } else {
            nodes[nidx as usize + 1..lim]
                .iter()
                .filter(|&&n| !n.is_container() && !in_arena(n))
                .map(|&n| span_off(n).saturating_add(n.n() as usize).min(src_len))
                .max()
                .unwrap_or(start)
        };
        if is_elem {
            let tail = &src[max_end.min(src_len)..];
            if let Some(rel) = tail.iter().position(|&b| b == b'>') {
                max_end = (max_end + rel + 1).min(src_len);
            }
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

fn tree_node_loc(h: VH, st: &mut VmStore<'_>, hooks: &mut JqRuntimeHooks<'_>) -> Option<VH> {
    let (off, len, line, col) = tree_node_loc_parts(h, st, hooks)?;
    let mut rec = vec![
        (String::from("offset"), VH::from_i64(off as i64)),
        (String::from("length"), VH::from_i64(len as i64)),
        (String::from("line"), VH::from_i64(line as i64)),
        (String::from("column"), VH::from_i64(col as i64)),
    ];
    if let Some((_, fmt, file)) = hooks.sq_host.as_deref().and_then(SqHostHook::doc_meta) {
        let fh = st.alloc_owned_str(fmt.as_bytes());
        rec.push((String::from("format"), fh));
        if let Some(f) = file {
            let ph = st.alloc_owned_str(f.as_bytes());
            rec.push((String::from("file"), ph));
        }
    }
    Some(make_obj(rec, st))
}

fn sq_cmp_sort(a: VH, b: VH, desc: bool, nf: Option<bool>, st: &mut VmStore<'_>) -> Ordering {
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

struct Cx<'a, 'src> {
    name: &'a str,
    args: &'a [VH],
    st: &'a mut VmStore<'src>,
}

impl<'src> Cx<'_, 'src> {
    fn a(&self, i: usize) -> VH {
        *self.args.get(i).unwrap_or(&VH::ABSENT)
    }
    fn s(&mut self, i: usize) -> Result<String, String> {
        let h = self.a(i);
        vh_str(h, self.st)
            .ok_or_else(|| alloc::format!("{}(): argument {} must be string", self.name, i + 1))
    }
    fn b(&mut self, i: usize) -> Result<Vec<u8>, String> {
        let h = self.a(i);
        vh_bytes(h, self.st).ok_or_else(|| {
            alloc::format!(
                "{}(): argument {} must be string or bytes",
                self.name,
                i + 1
            )
        })
    }
    fn f(&mut self, i: usize) -> Result<f64, String> {
        let h = self.a(i);
        as_f64(h, self.st)
            .ok_or_else(|| alloc::format!("{}(): argument {} must be numeric", self.name, i + 1))
    }
    fn arr(&mut self, i: usize) -> Result<Vec<VH>, String> {
        vh_to_arr(self.a(i), self.st)
    }
    fn obj(&mut self, i: usize) -> Result<Vec<(String, VH)>, String> {
        vh_to_obj(self.a(i), self.st)
    }
    fn nums(&mut self, i: usize) -> Result<Vec<f64>, String> {
        let mut out = Vec::new();
        for it in self.arr(i)? {
            let u = unwrap_val(it, self.st);
            if matches!(u.tag(), VT::Null | VT::Absent) {
                continue;
            }
            let Some(f) = as_f64(u, self.st) else {
                return Err(alloc::format!(
                    "{}() expects numbers, got {}",
                    self.name,
                    type_name_of(u, self.st)
                ));
            };
            out.push(f);
        }
        Ok(out)
    }
    fn so(&mut self, s: &[u8]) -> Result<SqBuiltinOut, String> {
        Ok(SqBuiltinOut::One(self.st.alloc_owned_str(s)))
    }
    fn ao(&mut self, v: Vec<VH>) -> Result<SqBuiltinOut, String> {
        Ok(SqBuiltinOut::One(self.st.alloc_array(v)))
    }
    fn oo(&mut self, e: Vec<(String, VH)>) -> Result<SqBuiltinOut, String> {
        Ok(SqBuiltinOut::One(make_obj(e, self.st)))
    }
}

macro_rules! dispatch_f64_1 {
    ($name:expr, $x:expr, $wrap:expr; $($k:literal => $f:path),+ $(,)?) => {
        match $name {
            $($k => $wrap($f($x)),)+
            _ => unreachable!(),
        }
    };
}

/// Dispatches an `sq` builtin or internal VM helper directly on [`ValueHandle`]s.
#[allow(clippy::too_many_lines)]
pub(crate) fn eval_sq_builtin(
    name: &str,
    args: &[VH],
    prog: &JqProgram,
    store: &mut VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
) -> Result<SqBuiltinOut, String> {
    let one = |v: VH| Ok(SqBuiltinOut::One(v));
    let opt_f = |o: Option<f64>| Ok(SqBuiltinOut::One(o.map_or(VH::NULL, VH::from_f64)));
    let mut c = Cx {
        name,
        args,
        st: store,
    };

    match name {
        // ---- Internal VM compiler helpers (`__sq_*`) ----
        "__sq_fstr" => {
            let mut out = String::with_capacity(args.len() * 16);
            for &a in args {
                let u = unwrap_val(a, c.st);
                if u.tag() == VT::Absent {
                    return Err(String::from(
                        "absent value cannot be interpolated in f-string",
                    ));
                }
                if !matches!(
                    u.tag(),
                    VT::Null
                        | VT::Bool
                        | VT::Int
                        | VT::UInt
                        | VT::Float
                        | VT::StrInline
                        | VT::StrSpan
                        | VT::Date32
                        | VT::Timestamp64
                ) {
                    let tn = type_name_of(u, c.st);
                    if matches!(tn, "array" | "object") {
                        return Err(alloc::format!(
                            "cannot interpolate {tn} in f-string; convert with to_string(...)"
                        ));
                    }
                }
                vh_display_into(u, c.st, &mut out)?;
            }
            c.so(out.as_bytes())
        }
        "__sq_obj_spread" => {
            let mut es = c.obj(0)?;
            for (k, v) in c.obj(1)? {
                if v.tag() != VT::Absent {
                    upsert_entry(&mut es, k, v);
                }
            }
            c.oo(es)
        }
        "__sq_iter_arr" => Ok(SqBuiltinOut::Stream(c.arr(0)?)),
        "__sq_can_fast_iter" => {
            let h = args[0];
            if matches!(h.tag(), VT::Null | VT::Absent) {
                return Ok(SqBuiltinOut::Stream(Vec::new()));
            }
            if h.tag() == VT::ArenaArr {
                return one(VH::from_bool(true));
            }
            if let Some((tid, nidx)) = h.as_tree_node()
                && let Some(tv) = c.st.tape_view(tid)
                && let Some(&node) = tv.nodes.get(nidx as usize)
                && node.kind() == Some(NK::Array)
            {
                let end = (nidx as usize)
                    .saturating_add(node.n() as usize)
                    .min(tv.nodes.len());
                if nidx as usize + 1 >= end {
                    return Ok(SqBuiltinOut::Stream(Vec::new()));
                }
                let mut cur = nidx as usize + 1;
                let mut all_containers = true;
                while cur < end {
                    if !tv.nodes[cur].is_container() {
                        all_containers = false;
                        break;
                    }
                    cur = tape_next_sibling(tv.nodes, cur);
                }
                return one(VH::from_bool(all_containers));
            }
            let u = unwrap_val(h, c.st);
            if matches!(u.tag(), VT::Null | VT::Absent) {
                return Ok(SqBuiltinOut::Stream(Vec::new()));
            }
            if matches!(type_name_of(u, c.st), "array") {
                return one(VH::from_bool(false));
            }
            Err(alloc::format!(
                "expected array or sequence, got {}",
                type_name_of(u, c.st)
            ))
        }
        "__sq_pack" => c.ao(args.to_vec()),
        "__sq_inputs" => Ok(SqBuiltinOut::Stream(hooks.extra_inputs.clone())),
        "__sq_pat_lit" => one(VH::from_pattern(
            0,
            as_i64(args[0], c.st).unwrap_or(0) as u32,
        )),
        "__sq_match_pat" => {
            let slot = as_i64(args[1], c.st).unwrap_or(0) as usize;
            let spec = prog
                .patterns
                .get(slot)
                .ok_or_else(|| String::from("invalid pattern slot"))?;
            one(match_pattern_spec(args[0], spec, c.st, hooks)?.unwrap_or(VH::ABSENT))
        }
        "__sq_pat_arr" => {
            let (min_len, has_rest) = (
                as_i64(args[1], c.st).unwrap_or(0) as usize,
                as_i64(args[2], c.st).unwrap_or(0) != 0,
            );
            let Ok(elems) = c.arr(0) else {
                return one(VH::ABSENT);
            };
            if (has_rest && elems.len() < min_len) || (!has_rest && elems.len() != min_len) {
                return one(VH::ABSENT);
            }
            let mut out = elems[..min_len].to_vec();
            if has_rest {
                out.push(c.st.alloc_array(elems[min_len..].to_vec()));
            }
            c.ao(out)
        }
        "__sq_pat_obj" => {
            let (keys_s, has_rest) = (c.s(1)?, as_i64(args[2], c.st).unwrap_or(0) != 0);
            let Ok(entries) = c.obj(0) else {
                return one(VH::ABSENT);
            };
            let rks: Vec<&str> = keys_s.split('\x1f').filter(|s| !s.is_empty()).collect();
            let mut vals: Vec<VH> = rks
                .iter()
                .map(|rk| {
                    entries
                        .iter()
                        .rfind(|(k, _)| k == rk)
                        .map_or(VH::ABSENT, |(_, v)| *v)
                })
                .collect();
            if has_rest {
                let rest = entries
                    .into_iter()
                    .filter(|(k, _)| !rks.iter().any(|rk| rk == k))
                    .collect();
                vals.push(make_obj(rest, c.st));
            }
            c.ao(vals)
        }
        "__sq_match_fail" => Err(String::from(if args[0].tag() == VT::Absent {
            "no matching arm for absent"
        } else {
            "no matching arm in match expression"
        })),
        "__sq_let_fail" => Err(String::from("let pattern did not match value")),
        "__sq_validate_type" => {
            let (ty_d, sh_d, lbl) = (c.s(1)?, c.s(2)?, c.s(3)?);
            validate_vh_type(args[0], &ty_d, &sh_d, "", c.st, 0).map_err(|m| {
                if lbl.is_empty() {
                    m
                } else {
                    alloc::format!("{lbl}: {m}")
                }
            })?;
            one(args[0])
        }
        "__sq_sort_by_keys" => eval_sort_by_keys(args, c.st).map(SqBuiltinOut::One),
        "__sq_group_by_keys" => eval_group_by_keys(args, c.st, hooks).map(SqBuiltinOut::One),
        #[cfg(feature = "ops-query")]
        "__sq_eval_window" => {
            let (func, spec_s) = (c.s(0)?, c.s(1)?);
            let (pr, or, a0, ex) = (c.arr(2)?, c.arr(3)?, c.arr(4)?, c.arr(5)?);
            let out = eval_window_via_engine(&func, &spec_s, &pr, &or, &a0, &ex, c.st, hooks)?;
            c.ao(out)
        }
        "__sq_check_tree_for" => {
            let u1 = unwrap_val(args[1], c.st);
            let handled = if let Some(spec_str) = c.st.str_ref(&u1) {
                let spec_bytes = spec_str.as_bytes();
                eval_fast_check_tree_for(args[0], spec_bytes, c.st, hooks)
            } else {
                false
            };
            one(VH::from_bool(handled))
        }
        "__sq_finding" => {
            let u0 = unwrap_val(args[0], c.st);
            let is_warn =
                c.st.str_ref(&u0)
                    .ok_or_else(|| String::from("__sq_finding(): argument 1 must be string"))?
                    == "warning";
            let u1 = unwrap_val(args[1], c.st);
            if c.st.str_ref(&u1).is_none() {
                return Err(String::from("__sq_finding(): argument 2 must be string"));
            }
            if let Some((off, len, line, col)) = tree_node_loc_parts(args[2], c.st, hooks) {
                let msg = c.st.str_ref(&u1).unwrap_or("");
                if hooks.sq_host.as_deref_mut().is_some_and(|h| {
                    h.record_finding(
                        is_warn,
                        msg,
                        Some((off, len, Some(line), Some(col))),
                        None,
                        None,
                    )
                }) {
                    return Ok(SqBuiltinOut::Stream(Vec::new()));
                }
            } else if hooks.sq_host.is_some() {
                let msg = String::from(c.st.str_ref(&u1).unwrap_or(""));
                let (loc_tuple, loc_fmt, loc_file) =
                    if let Some(lh) = vh_obj_get(args[2], "loc", c.st) {
                        let off = vh_obj_get(lh, "offset", c.st)
                            .and_then(|v| as_i64(v, c.st))
                            .and_then(|v| usize::try_from(v).ok())
                            .unwrap_or(0);
                        let len = vh_obj_get(lh, "length", c.st)
                            .and_then(|v| as_i64(v, c.st))
                            .and_then(|v| usize::try_from(v).ok())
                            .unwrap_or(0);
                        let ln = vh_obj_get(lh, "line", c.st)
                            .and_then(|v| as_i64(v, c.st))
                            .and_then(|v| usize::try_from(v).ok());
                        let cl = vh_obj_get(lh, "column", c.st)
                            .and_then(|v| as_i64(v, c.st))
                            .and_then(|v| usize::try_from(v).ok());
                        let fmt = vh_obj_get(lh, "format", c.st).and_then(|v| vh_str(v, c.st));
                        let file = vh_obj_get(lh, "file", c.st).and_then(|v| vh_str(v, c.st));
                        (Some((off, len, ln, cl)), fmt, file)
                    } else {
                        (None, None, None)
                    };
                if hooks.sq_host.as_deref_mut().is_some_and(|h| {
                    h.record_finding(
                        is_warn,
                        &msg,
                        loc_tuple,
                        loc_fmt.as_deref(),
                        loc_file.as_deref(),
                    )
                }) {
                    return Ok(SqBuiltinOut::Stream(Vec::new()));
                }
            }
            let (sev, msg) = (c.s(0)?, c.s(1)?);
            let loc = tree_node_loc(args[2], c.st, hooks)
                .or_else(|| vh_obj_get(args[2], "loc", c.st))
                .unwrap_or(VH::NULL);
            let (sh, mh) = (
                c.st.alloc_owned_str(sev.as_bytes()),
                c.st.alloc_owned_str(msg.as_bytes()),
            );
            one(obj!(c.st; "severity" => sh, "message" => mh, "loc" => loc))
        }
        "__sq_doc_update" => hooks
            .sq_host
            .as_deref_mut()
            .ok_or_else(|| String::from("doc update requires CST host bridge"))?
            .eval_doc_update(args[0], args[1], c.st)
            .map(SqBuiltinOut::One),
        "__sq_tree_node_idx" => one(unwrap_anno(args[0], c.st)
            .as_tree_node()
            .map_or(VH::NULL, |(_, i)| VH::from_i64(i64::from(i)))),

        // ---- Aggregates & Approximate Sketches ----
        "count" => one(VH::from_i64(c.arr(0)?.len() as i64)),
        "count_distinct" => {
            let mut uniq: Vec<VH> = Vec::new();
            for it in c.arr(0)? {
                let u = unwrap_val(it, c.st);
                if !matches!(u.tag(), VT::Null | VT::Absent)
                    && !uniq.iter().any(|&x| jq_equal(x, u, c.st))
                {
                    uniq.push(u);
                }
            }
            one(VH::from_i64(uniq.len() as i64))
        }
        "approx_count_distinct" => {
            let mut ull = UltraLogLog::default();
            for it in c.arr(0)? {
                let u = unwrap_val(it, c.st);
                if !matches!(u.tag(), VT::Null | VT::Absent) {
                    let s = vh_display(u, c.st)?;
                    ull.insert_hash(hash_bytes(s.as_bytes(), 0x9e37_79b9_7f4a_7c15));
                }
            }
            one(VH::from_i64(ull.estimate_i64()))
        }
        "approx_median" | "approx_quantile" => {
            let nums = c.nums(0)?;
            let q = if name == "approx_median" {
                0.5
            } else {
                c.f(1)?
            };
            let mut kll = KllSketch::new(200, 0x243f_6a88_85a3_08d3);
            for f in nums {
                kll.update(ScalarValue::Float64(f));
            }
            one(kll.quantile(q).map_or(VH::NULL, |sv| c.st.from_scalar(&sv)))
        }
        "approx_quantile_rel" => {
            let (nums, q, alpha) = (c.nums(0)?, c.f(1)?, c.f(2)?);
            if alpha <= 0.0 {
                return Err(String::from("alpha must be > 0"));
            }
            let mut dd = DdSketch::new(alpha);
            for f in nums {
                dd.update(f);
            }
            opt_f(dd.quantile(q))
        }
        "sum" => {
            let (mut all_int, mut isum, mut fsum, mut any) = (true, 0i128, 0.0f64, false);
            for it in c.arr(0)? {
                let u = unwrap_val(it, c.st);
                if matches!(u.tag(), VT::Null | VT::Absent) {
                    continue;
                }
                any = true;
                if let Some(i) = as_i64(u, c.st) {
                    (isum, fsum) = (isum + i128::from(i), fsum + i as f64);
                } else if let Some(f) = as_f64(u, c.st) {
                    (all_int, fsum) = (false, fsum + f);
                } else {
                    return Err(alloc::format!(
                        "sum() expects numbers, got {}",
                        type_name_of(u, c.st)
                    ));
                }
            }
            one(if !any {
                VH::NULL
            } else if all_int && let Ok(i) = i64::try_from(isum) {
                VH::from_i64(i)
            } else {
                VH::from_f64(fsum)
            })
        }
        "min" | "max" => {
            let want = if name == "min" {
                Ordering::Less
            } else {
                Ordering::Greater
            };
            let mut best: Option<VH> = None;
            for it in c.arr(0)? {
                let u = unwrap_val(it, c.st);
                if !matches!(u.tag(), VT::Null | VT::Absent)
                    && best.is_none_or(|cur| {
                        cmp_jq_checked(u, unwrap_val(cur, c.st), c.st, None) == Ok(want)
                    })
                {
                    best = Some(it);
                }
            }
            one(best.unwrap_or(VH::NULL))
        }
        "first" | "last" => {
            let mut it = c.arr(0)?.into_iter();
            one(if name == "first" {
                it.next()
            } else {
                it.next_back()
            }
            .unwrap_or(VH::ABSENT))
        }
        "collect" => {
            let xs = c.arr(0)?;
            c.ao(xs)
        }
        "any" | "all" => {
            let is_any = name == "any";
            for it in c.arr(0)? {
                let u = unwrap_val(it, c.st);
                let b = match u.tag() {
                    VT::Bool => u.as_bool().unwrap_or(false),
                    VT::Null | VT::Absent => false,
                    _ => return Err(String::from("any()/all() require boolean elements")),
                };
                if is_any == b {
                    return one(VH::from_bool(is_any));
                }
            }
            one(VH::from_bool(!is_any))
        }

        // ---- Sequences, Sets & Data Wrangling ----
        "distinct" | "dedup" => {
            let mut out = Vec::new();
            for it in c.arr(0)? {
                if !out.iter().any(|&x| jq_equal(x, it, c.st)) {
                    out.push(it);
                }
            }
            c.ao(out)
        }
        "sort" => {
            let mut items = c.arr(0)?;
            let desc = args.get(1).is_some_and(|&v| {
                let u = unwrap_val(v, c.st);
                u.as_bool() == Some(true)
                    || c.st
                        .str_ref(&u)
                        .is_some_and(|s| matches!(s, "desc" | "descending"))
            });
            items.sort_by(|&a, &b| sq_cmp_sort(a, b, desc, None, c.st));
            c.ao(items)
        }
        "reverse" => {
            let u = unwrap_val(args[0], c.st);
            if let Some(s) = c.st.str_ref(&u) {
                let rev: String = s.chars().rev().collect();
                return c.so(rev.as_bytes());
            }
            let mut xs = vh_to_arr(u, c.st)?;
            xs.reverse();
            c.ao(xs)
        }
        "flatten" => {
            let items = c.arr(0)?;
            let d = args
                .get(1)
                .and_then(|&v| as_i64(v, c.st))
                .map_or(usize::MAX, |n| n.max(0) as usize);
            let mut out = Vec::new();
            flatten_vh(&items, d, c.st, &mut out);
            c.ao(out)
        }
        "chunk" | "windows" => {
            let items = c.arr(0)?;
            let sz = as_i64(args[1], c.st).unwrap_or(0);
            if sz <= 0 {
                return Err(alloc::format!("{name} size must be > 0"));
            }
            let out: Vec<VH> = if name == "chunk" {
                items
                    .chunks(sz as usize)
                    .map(|ch| c.st.alloc_array(ch.to_vec()))
                    .collect()
            } else {
                items
                    .windows(sz as usize)
                    .map(|ch| c.st.alloc_array(ch.to_vec()))
                    .collect()
            };
            c.ao(out)
        }
        "zip" => {
            let seqs: Vec<Vec<VH>> = args
                .iter()
                .map(|&a| vh_to_arr(a, c.st))
                .collect::<Result<_, _>>()?;
            let n = seqs.iter().map(Vec::len).min().unwrap_or(0);
            let out = (0..n)
                .map(|i| c.st.alloc_array(seqs.iter().map(|s| s[i]).collect()))
                .collect();
            Ok(SqBuiltinOut::Stream(out))
        }
        "union" | "intersect" | "except" => {
            let (a, b) = (c.arr(0)?, c.arr(1)?);
            let src: Vec<VH> = if name == "union" {
                a.into_iter().chain(b.iter().copied()).collect()
            } else {
                a
            };
            let mut out = Vec::new();
            for x in src {
                let keep = match name {
                    "union" => true,
                    "intersect" => b.iter().any(|&y| jq_equal(x, y, c.st)),
                    _ => !b.iter().any(|&y| jq_equal(x, y, c.st)),
                };
                if keep && !out.iter().any(|&u| jq_equal(u, x, c.st)) {
                    out.push(x);
                }
            }
            c.ao(out)
        }
        "from_members" => {
            let mut es = Vec::new();
            for it in c.arr(0)? {
                let k = vh_obj_get(it, "key", c.st)
                    .ok_or_else(|| String::from("from_members record has no 'key'"))?;
                let ks = vh_str(k, c.st)
                    .ok_or_else(|| String::from("from_members key must be a string"))?;
                let v = vh_obj_get(it, "value", c.st).unwrap_or(VH::ABSENT);
                if v.tag() != VT::Absent {
                    upsert_entry(&mut es, ks, v);
                }
            }
            c.oo(es)
        }

        // ---- Statistics & Time-Series (`std/stats`) ----
        "avg" | "mean" | "median" | "variance" | "stddev" | "sample_variance" | "sample_stddev"
        | "iqr" | "mad" | "percentile" | "ewma" | "cov" | "corr" | "linreg" | "minmax_scale"
        | "cumsum" | "cummin" | "cummax" | "deltas" | "zscore" | "fractions" | "pct_change"
        | "moving_avg" | "histogram" | "summary" => eval_stats_builtin(name, &mut c),
        "fill_forward" | "fill_backward" => {
            let items = c.arr(0)?;
            let (mut out, mut last, fwd) = (
                vec![VH::NULL; items.len()],
                VH::NULL,
                name == "fill_forward",
            );
            for step in 0..items.len() {
                let i = if fwd { step } else { items.len() - 1 - step };
                if unwrap_val(items[i], c.st).tag() != VT::Null {
                    last = items[i];
                }
                out[i] = last;
            }
            c.ao(out)
        }
        "unsparsify" | "unnest" | "pivot" | "melt" => {
            eval_wrangle(name, args, c.st).map(SqBuiltinOut::One)
        }

        // ---- Scalar, Object & String Builtins ----
        "present" => one(VH::from_bool(args[0].tag() != VT::Absent)),
        "type" => {
            let u = unwrap_val(args[0], c.st);
            let t = match u.tag() {
                VT::Absent => "absent",
                VT::Closure => "function",
                VT::Pattern => {
                    let s = u.as_pattern().map_or(0, |(_, s)| s) as usize;
                    if prog
                        .patterns
                        .get(s)
                        .is_some_and(|p| p.kind == SqPatternKind::Peg)
                    {
                        "grammar"
                    } else {
                        "pattern"
                    }
                }
                _ => type_name_of(u, c.st),
            };
            c.so(t.as_bytes())
        }
        "is_empty" => {
            let u = unwrap_val(args[0], c.st);
            let e = match type_name_of(u, c.st) {
                "null" | "absent" => true,
                "string" => c.st.str_bytes(&u).is_empty(),
                "array" => vh_to_arr(u, c.st).map_or(true, |x| x.is_empty()),
                "object" => vh_to_obj(u, c.st).map_or(true, |x| x.is_empty()),
                _ => false,
            };
            one(VH::from_bool(e))
        }
        "nullif" => one(if jq_equal(args[0], args[1], c.st) {
            VH::NULL
        } else {
            args[0]
        }),
        "keys" => {
            let mut ks: Vec<String> = c.obj(0)?.into_iter().map(|(k, _)| k).collect();
            ks.sort();
            ks.dedup();
            let hs = ks
                .into_iter()
                .map(|k| c.st.alloc_owned_str(k.as_bytes()))
                .collect();
            c.ao(hs)
        }
        "values" => {
            let vs = c.obj(0)?.into_iter().map(|(_, v)| v).collect();
            c.ao(vs)
        }
        "members" => {
            let out = c
                .obj(0)?
                .into_iter()
                .map(|(k, v)| {
                    let kh = c.st.alloc_owned_str(k.as_bytes());
                    obj!(c.st; "key" => kh, "value" => v)
                })
                .collect();
            c.ao(out)
        }
        "has" => {
            let u = unwrap_val(args[0], c.st);
            let hit = if let Ok(es) = vh_to_obj(u, c.st) {
                vh_str(args[1], c.st).is_some_and(|k| es.iter().any(|(ek, _)| ek == &k))
            } else if let Ok(xs) = vh_to_arr(u, c.st) {
                as_i64(args[1], c.st).is_some_and(|i| i >= 0 && (i as usize) < xs.len())
            } else {
                false
            };
            one(VH::from_bool(hit))
        }
        "deep_merge" => one(vh_deep_merge(args[0], args[1], c.st)),
        "merge_patch" => one(vh_merge_patch(args[0], args[1], c.st)),
        "prune" | "prune_nulls" => {
            if args[0].tag() == VT::Absent {
                return Err(String::from("absent is not allowed for prune()"));
            }
            one(vh_prune(args[0], name == "prune", c.st))
        }
        "lower" | "upper" | "clean_whitespace" | "to_snake" | "to_camel" | "to_kebab"
        | "to_pascal" => {
            let s = c.s(0)?;
            let out = eval_str_case(name, &s);
            c.so(out.as_bytes())
        }
        "pad_left" | "pad_right" => {
            let s = c.s(0)?;
            let w = as_i64(args[1], c.st)
                .ok_or_else(|| alloc::format!("{name}(): width must be int"))?
                .max(0) as usize;
            let fill = args
                .get(2)
                .map(|_| c.s(2))
                .transpose()?
                .unwrap_or_else(|| String::from(" "));
            let out = pad_str(&s, w, &fill, name == "pad_left");
            c.so(out.as_bytes())
        }
        "trim" | "ltrim" | "rtrim" => {
            let (s, chars) = (c.s(0)?, args.get(1).and_then(|&v| vh_str(v, c.st)));
            let res: &str = match (name, chars.as_deref()) {
                ("trim", None) => s.trim(),
                ("ltrim", None) => s.trim_start(),
                (_, None) => s.trim_end(),
                ("trim", Some(ch)) => s.trim_matches(|x| ch.contains(x)),
                ("ltrim", Some(ch)) => s.trim_start_matches(|x| ch.contains(x)),
                (_, Some(ch)) => s.trim_end_matches(|x| ch.contains(x)),
            };
            c.so(res.as_bytes())
        }
        "split" => {
            let (s, sep) = (c.s(0)?, c.s(1)?);
            let parts = if sep.is_empty() {
                s.chars()
                    .map(|ch| {
                        let mut b = [0u8; 4];
                        c.st.alloc_owned_str(ch.encode_utf8(&mut b).as_bytes())
                    })
                    .collect()
            } else {
                s.split(&sep)
                    .map(|p| c.st.alloc_owned_str(p.as_bytes()))
                    .collect()
            };
            c.ao(parts)
        }
        "str_join" => {
            let sep = args
                .get(1)
                .and_then(|&v| vh_str(v, c.st))
                .unwrap_or_default();
            let mut parts = Vec::new();
            for it in c.arr(0)? {
                let u = unwrap_val(it, c.st);
                if !matches!(u.tag(), VT::Null | VT::Absent) {
                    parts.push(vh_display(u, c.st)?);
                }
            }
            c.so(parts.join(&sep).as_bytes())
        }
        "replace" => {
            let (s, f, t) = (c.s(0)?, c.s(1)?, c.s(2)?);
            c.so(s.replace(&f, &t).as_bytes())
        }
        "starts_with" | "ends_with" | "contains" => {
            let (a, b) = (c.s(0)?, c.s(1)?);
            one(VH::from_bool(match name {
                "starts_with" => a.starts_with(&b),
                "ends_with" => a.ends_with(&b),
                _ => a.contains(&b),
            }))
        }
        "substr" => {
            let chars: Vec<char> = c.s(0)?.chars().collect();
            let start =
                as_i64(args[1], c.st).ok_or_else(|| String::from("substr start must be int"))?;
            let len = chars.len() as i64;
            let st = if start < 0 {
                (len + start).max(0) as usize
            } else {
                start.min(len) as usize
            };
            let take = args
                .get(2)
                .and_then(|&v| as_i64(v, c.st))
                .map_or(chars.len(), |n| n.max(0) as usize);
            let sub: String = chars.into_iter().skip(st).take(take).collect();
            c.so(sub.as_bytes())
        }
        "byte_length" => one(VH::from_i64(c.b(0)?.len() as i64)),
        "codepoint_length" | "grapheme_length" => one(VH::from_i64(c.s(0)?.chars().count() as i64)),

        // ---- Math & Conversions ----
        "abs" => {
            let u = unwrap_val(args[0], c.st);
            one(if let Some(i) = as_i64(u, c.st) {
                VH::from_i64(i.abs())
            } else {
                VH::from_f64(libm::fabs(c.f(0)?))
            })
        }
        "floor" | "ceil" | "trunc" => {
            one(dispatch_f64_1!(name, c.f(0)?, |v| VH::from_i64(v as i64);
            "floor" => libm::floor, "ceil" => libm::ceil, "trunc" => libm::trunc))
        }
        "sqrt" | "sin" | "cos" | "tan" | "exp" | "log" | "log2" | "log10" => {
            one(dispatch_f64_1!(name, c.f(0)?, VH::from_f64;
                "sqrt" => libm::sqrt, "sin" => libm::sin, "cos" => libm::cos, "tan" => libm::tan,
                "exp" => libm::exp, "log" => libm::log, "log2" => libm::log2, "log10" => libm::log10))
        }
        "clamp" => {
            let (x, lo, hi) = (c.f(0)?, c.f(1)?, c.f(2)?);
            if lo > hi {
                return Err(String::from("clamp(): min must be <= max"));
            }
            if let (Some(xi), Some(li), Some(hi_i)) = (
                as_i64(args[0], c.st),
                as_i64(args[1], c.st),
                as_i64(args[2], c.st),
            ) {
                one(VH::from_i64(xi.clamp(li, hi_i)))
            } else {
                one(VH::from_f64(x.clamp(lo, hi)))
            }
        }
        "round" => {
            let (x, d) = (
                c.f(0)?,
                args.get(1).and_then(|&v| as_i64(v, c.st)).unwrap_or(0),
            );
            one(VH::from_f64(if d == 0 {
                libm::round(x)
            } else {
                let f = libm::pow(10.0, d as f64);
                libm::round(x * f) / f
            }))
        }
        "pow" => {
            let (a, b) = (c.f(0)?, c.f(1)?);
            one(VH::from_f64(libm::pow(a, b)))
        }
        "to_string" | "try_string" | "to_int" | "try_int" | "to_float" | "try_float"
        | "to_number" | "try_number" | "to_bool" | "try_bool" | "to_date" | "try_date"
        | "to_datetime" | "try_datetime" | "date_part" => {
            eval_cast_time(name, args, c.st).map(SqBuiltinOut::One)
        }

        // ---- `std/encode`, `std/crypto`, `std/net` (shared engine::stdlib) ----
        "hex_encode" | "base32_encode" | "base58_encode" | "base64_encode" | "base64url_encode"
        | "hex_decode" | "base32_decode" | "base58_decode" | "base64_decode"
        | "base64url_decode" | "uri_encode" | "url_encode" | "uri_decode" | "url_decode"
        | "html_escape" | "md5" | "sha1" | "sha256" | "sha512" | "hmac_sha256" | "hmac_sha512"
        | "crc32" | "fnv1a64" | "uuid_v7" | "parse_url" | "parse_query" | "parse_query_string"
        | "parse_qs" | "parse_logfmt" | "ip_valid" | "ip_canonical" | "ip_class" | "ip_in_cidr" => {
            eval_std_codec_net(name, &mut c, hooks)
        }

        // ---- Regex, Glob, PEG & Search ----
        "matches" => {
            let hit = match args[1]
                .as_pattern()
                .and_then(|(_, s)| prog.patterns.get(s as usize))
            {
                Some(spec) => match_pattern_spec(args[0], spec, c.st, hooks)?.is_some(),
                None => false,
            };
            one(VH::from_bool(hit))
        }
        #[cfg(feature = "engine-peg")]
        "regex_match" | "regex_capture" => {
            let s = c.s(0)?;
            let (pat, flags, typed) =
                extract_regex_spec(args[1], args.get(2).copied(), prog, c.st)?;
            let re = compile_sq_regex(&pat, &flags, hooks)?;
            let mut sc = re.new_scratch();
            let Some((ms, me, caps)) = regex_find_typed(&re, &mut sc, &s, 0, &typed, c.st)? else {
                return one(VH::ABSENT);
            };
            let caps_obj = make_obj(caps, c.st);
            if name == "regex_capture" {
                one(caps_obj)
            } else {
                let matched = c.st.alloc_owned_str(&s.as_bytes()[ms..me]);
                one(obj!(c.st;
                    "string" => matched,
                    "offset" => VH::from_i64(s[..ms].chars().count() as i64),
                    "length" => VH::from_i64(s[ms..me].chars().count() as i64),
                    "captures" => caps_obj,
                ))
            }
        }
        #[cfg(feature = "engine-peg")]
        "regex_replace" | "regex_replace_all" => {
            let (s, repl) = (c.s(0)?, c.s(2)?);
            let (pat, flags, typed) =
                extract_regex_spec(args[1], args.get(3).copied(), prog, c.st)?;
            let re = compile_sq_regex(&pat, &flags, hooks)?;
            let mut sc = re.new_scratch();
            let out =
                regex_replace_typed(&re, &mut sc, &s, &repl, name == "regex_replace_all", &typed);
            c.so(out.as_bytes())
        }
        "parse" | "try_parse" => {
            eval_parse_builtin(name, args, prog, c.st, hooks).map(SqBuiltinOut::One)
        }
        "search" => Ok(SqBuiltinOut::Stream(eval_sq_search(
            args, prog, c.st, hooks,
        )?)),

        // ---- Facts & Provenance ----
        "fact" | "attr" => one(eval_fact_step(
            args[0],
            &c.s(1)?,
            name == "attr",
            true,
            c.st,
        )?),
        "facts" => {
            let mut out = Vec::new();
            for &fname in KNOWN_SQ_FACTS {
                let v = eval_fact_step(args[0], fname, false, true, c.st)?;
                if v.tag() != VT::Absent {
                    let kh = c.st.alloc_owned_str(fname.as_bytes());
                    out.push(obj!(c.st; "kind" => kh, "value" => v));
                }
            }
            c.ao(out)
        }
        "copy_facts" => {
            let mut pairs = Vec::new();
            if args[1].tag() == VT::Annotated
                && let Some(slot) = args[1].arena_slot()
                && let Some(ASK::Annotated(ov)) = c.st.arena.slot(slot).map(|s| &s.kind)
            {
                pairs.extend(ov.facts.iter().map(|(k, v)| (k.clone(), false, *v)));
                pairs.extend(ov.attrs.iter().map(|(k, v)| (k.clone(), true, *v)));
            }
            for &fname in &KNOWN_SQ_FACTS[..7] {
                let v = eval_fact_step(args[1], fname, false, true, c.st)?;
                if v.tag() != VT::Absent && !pairs.iter().any(|(k, a, _)| !a && k == fname) {
                    pairs.push((String::from(fname), false, v));
                }
            }
            one(if pairs.is_empty() {
                args[0]
            } else {
                apply_with_facts(args[0], pairs, c.st)?
            })
        }
        "loc" => one(tree_node_loc(c.a(0), c.st, hooks).unwrap_or(VH::NULL)),
        "raw" => {
            if let Some((tid, nidx)) = unwrap_anno(args[0], c.st).as_tree_node()
                && let Some(b) = c.st.tape_view(tid).and_then(|tv| {
                    if nidx == 0 {
                        Some(tv.src.to_vec())
                    } else {
                        tv.nodes
                            .get(nidx as usize)
                            .and_then(|&n| tv.raw_bytes(n).map(|s| s.to_vec()))
                    }
                })
            {
                return c.so(&b);
            }
            if let Some((bytes, _, _)) = hooks.sq_host.as_deref().and_then(SqHostHook::doc_meta) {
                return c.so(bytes);
            }
            one(VH::ABSENT)
        }
        "text" => {
            let s = vh_extract_text(args[0], c.st);
            c.so(s.as_bytes())
        }
        "source_format" => {
            let fmt = hooks
                .sq_host
                .as_deref()
                .and_then(SqHostHook::doc_meta)
                .map_or("unknown", |(_, f, _)| f);
            c.so(fmt.as_bytes())
        }
        other => Err(alloc::format!("unknown sq builtin '{other}'")),
    }
}

macro_rules! dispatch_stats {
    ($name:expr, $c:expr;
     opt1: [$($o1:literal => $fo1:expr),+ $(,)?],
     opt2: [$($o2:literal => $fo2:expr),+ $(,)?],
     vec1: [$($v1:literal => $fv1:path),+ $(,)?],
     optv: [$($ov:literal => $fov:path),+ $(,)?]) => {
        match $name {
            $($o1 => Ok(SqBuiltinOut::One(($fo1)(&$c.nums(0)?).map_or(VH::NULL, VH::from_f64))),)+
            $($o2 => { let (a, b) = ($c.nums(0)?, $c.nums(1)?); Ok(SqBuiltinOut::One(($fo2)(&a, &b).map_or(VH::NULL, VH::from_f64))) },)+
            $($v1 => { let v = $fv1(&$c.nums(0)?); $c.ao(v.into_iter().map(VH::from_f64).collect()) },)+
            $($ov => { let v = $fov(&$c.nums(0)?); $c.ao(v.into_iter().map(|o| o.map_or(VH::NULL, VH::from_f64)).collect()) },)+
            _ => unreachable!(),
        }
    };
}

fn eval_stats_builtin(name: &str, c: &mut Cx<'_, '_>) -> Result<SqBuiltinOut, String> {
    match name {
        "percentile" | "ewma" => {
            let (xs, p) = (c.nums(0)?, c.f(1)?);
            let r = if name == "percentile" {
                stats::percentile(&xs, p)
            } else {
                stats::ewma(&xs, p)
            };
            Ok(SqBuiltinOut::One(r.map_or(VH::NULL, VH::from_f64)))
        }
        "linreg" => {
            let (x, y) = (c.nums(0)?, c.nums(1)?);
            Ok(SqBuiltinOut::One(match stats::linreg(&x, &y) {
                Some(r) => {
                    obj!(c.st; "slope" => VH::from_f64(r.slope), "intercept" => VH::from_f64(r.intercept), "r2" => VH::from_f64(r.r2))
                }
                None => VH::NULL,
            }))
        }
        "moving_avg" => {
            let (nums, w) = (c.nums(0)?, as_i64(c.a(1), c.st).unwrap_or(0));
            if w <= 0 {
                return Err(String::from("moving_avg window must be > 0"));
            }
            c.ao(stats::moving_avg(&nums, w as usize)
                .into_iter()
                .map(VH::from_f64)
                .collect())
        }
        "histogram" => {
            let nums = c.nums(0)?;
            let bins = c
                .args
                .get(1)
                .and_then(|&v| as_i64(v, c.st))
                .unwrap_or(10)
                .max(1) as usize;
            let hs = stats::histogram(&nums, bins)
                .into_iter()
                .map(|b| obj!(c.st; "lo" => VH::from_f64(b.low), "hi" => VH::from_f64(b.high), "count" => VH::from_i64(b.count as i64)))
                .collect();
            c.ao(hs)
        }
        "summary" => Ok(SqBuiltinOut::One(match stats::summary(&c.nums(0)?) {
            None => VH::NULL,
            Some(s) => obj!(c.st;
                "count" => VH::from_i64(s.count as i64), "min" => VH::from_f64(s.min),
                "p25" => VH::from_f64(s.q1), "median" => VH::from_f64(s.median),
                "mean" => VH::from_f64(s.mean), "p75" => VH::from_f64(s.q3),
                "max" => VH::from_f64(s.max), "stddev" => VH::from_f64(s.stddev),
            ),
        })),
        _ => dispatch_stats!(name, c;
            opt1: [
                "avg" => stats::mean, "mean" => stats::mean, "median" => stats::median,
                "variance" => |xs| stats::variance(xs, false),
                "stddev" => |xs| stats::stddev(xs, false),
                "sample_variance" => |xs| stats::variance(xs, true),
                "sample_stddev" => |xs| stats::stddev(xs, true),
                "iqr" => stats::iqr, "mad" => stats::mad,
            ],
            opt2: ["cov" => stats::covariance, "corr" => stats::correlation],
            vec1: [
                "minmax_scale" => stats::minmax_scale, "cumsum" => stats::cumsum,
                "cummin" => stats::cummin, "cummax" => stats::cummax, "deltas" => stats::deltas,
            ],
            optv: ["zscore" => stats::zscore, "fractions" => stats::fractions, "pct_change" => stats::pct_change]
        ),
    }
}

fn eval_std_codec_net(
    name: &str,
    c: &mut Cx<'_, '_>,
    hooks: &JqRuntimeHooks<'_>,
) -> Result<SqBuiltinOut, String> {
    let one = |v: VH| Ok(SqBuiltinOut::One(v));
    macro_rules! enc_bytes {
        ($($k:literal => $e:expr),+ $(,)?) => {
            match name { $($k => { let b = c.b(0)?; let s: String = ($e)(&b); return c.so(s.as_bytes()); }),+ _ => {} }
        };
    }
    enc_bytes!(
        "hex_encode" => bytes_to_hex,
        "base32_encode" => base32_encode_bytes,
        "base58_encode" => base58_encode_bytes,
        "base64_encode" => |b| B64_STD.encode(b),
        "base64url_encode" => |b| URL_SAFE_NO_PAD.encode(b),
        "md5" => |b| bytes_to_hex(&md5_bytes(b)),
        "sha1" => |b| bytes_to_hex(&sha1_bytes(b)),
        "sha256" => |b| bytes_to_hex(&sha256_bytes(b)),
        "sha512" => |b| bytes_to_hex(&sha512_bytes(b)),
    );
    match name {
        "hex_decode" | "base32_decode" | "base58_decode" | "base64_decode" | "base64url_decode" => {
            let s = c.s(0)?;
            let b = match name {
                "hex_decode" => hex_decode_bytes(s.as_bytes()).map_err(String::from)?,
                "base32_decode" => base32_decode_str(&s).map_err(String::from)?,
                "base58_decode" => base58_decode_str(&s).map_err(String::from)?,
                "base64_decode" => B64_STD
                    .decode(&s)
                    .map_err(|_| String::from("invalid base64"))?,
                _ => URL_SAFE_NO_PAD
                    .decode(&s)
                    .or_else(|_| URL_SAFE.decode(&s))
                    .map_err(|_| String::from("invalid base64url"))?,
            };
            one(if core::str::from_utf8(&b).is_ok() {
                c.st.alloc_owned_str(&b)
            } else {
                c.st.alloc_owned_bytes(&b)
            })
        }
        "uri_encode" | "url_encode" => {
            let b = url_encode_bytes(&c.b(0)?);
            c.so(&b)
        }
        "uri_decode" | "url_decode" => {
            let b = url_decode_bytes(c.s(0)?.as_bytes())
                .ok_or_else(|| String::from("invalid URI encoding"))?;
            c.so(&b)
        }
        "html_escape" => {
            let s = html_escape_str(&c.s(0)?, "&#x27;");
            c.so(s.as_bytes())
        }
        "hmac_sha256" | "hmac_sha512" => {
            let (k, d) = (c.b(0)?, c.b(1)?);
            let hex = if name == "hmac_sha256" {
                bytes_to_hex(&hmac_sha256_bytes(&k, &d))
            } else {
                bytes_to_hex(&hmac_sha512_bytes(&k, &d))
            };
            c.so(hex.as_bytes())
        }
        "crc32" => one(VH::from_i64(i64::from(crc32_ieee(&c.b(0)?)))),
        "fnv1a64" => one(VH::from_i64(fnv1a64_bytes(&c.b(0)?) as i64)),
        "uuid_v7" => {
            let ms = hooks
                .clock
                .map_or(1_700_000_000_000u64, |ck| ck.now_ns() / 1_000_000);
            let seed = ms.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (hooks.input_line_number as u64);
            let mut r = [0u8; 10];
            r[..8].copy_from_slice(&seed.to_le_bytes());
            (r[8], r[9]) = ((seed >> 16) as u8, (seed >> 24) as u8);
            c.so(uuid_v7_string(ms, r).as_bytes())
        }
        "parse_url" => {
            let p = net::parse_url(&c.s(0)?).map_err(String::from)?;
            let os = |o: Option<String>, st: &mut VmStore<'_>| {
                o.map_or(VH::NULL, |v| st.alloc_owned_str(v.as_bytes()))
            };
            let (sc, ui, ho, pa, qu, fr) = (
                os(p.scheme, c.st),
                os(p.userinfo, c.st),
                os(p.host, c.st),
                c.st.alloc_owned_str(p.path.as_bytes()),
                os(p.query, c.st),
                os(p.fragment, c.st),
            );
            one(obj!(c.st;
                "scheme" => sc, "userinfo" => ui, "host" => ho,
                "port" => p.port.map_or(VH::NULL, |n| VH::from_i64(i64::from(n))),
                "path" => pa, "query" => qu, "fragment" => fr,
            ))
        }
        "parse_query" | "parse_query_string" | "parse_qs" | "parse_logfmt" => {
            let s = c.s(0)?;
            let pairs = if name == "parse_logfmt" {
                net::parse_logfmt(&s).map_err(String::from)?
            } else {
                net::parse_query_string(&s)
            };
            let es = pairs
                .into_iter()
                .map(|(k, v)| (k, c.st.alloc_owned_str(v.as_bytes())))
                .collect();
            c.oo(es)
        }
        "ip_valid" => one(VH::from_bool(
            vh_str(c.a(0), c.st).is_some_and(|s| net::ip_valid(&s)),
        )),
        "ip_canonical" => {
            let s = net::ip_canonical(&c.s(0)?).map_err(String::from)?;
            c.so(s.as_bytes())
        }
        "ip_class" => {
            let s = net::ip_class(&c.s(0)?).map_err(String::from)?;
            c.so(s.as_bytes())
        }
        _ => one(VH::from_bool(
            net::ip_in_cidr(&c.s(0)?, &c.s(1)?).map_err(String::from)?,
        )),
    }
}

fn split_words(s: &str) -> Vec<String> {
    let chars: Vec<char> = s.chars().collect();
    let (mut words, mut cur) = (Vec::new(), String::new());
    for (i, &ch) in chars.iter().enumerate() {
        if !ch.is_alphanumeric() {
            if !cur.is_empty() {
                words.push(core::mem::take(&mut cur));
            }
            continue;
        }
        let split_camel = !cur.is_empty()
            && ch.is_uppercase()
            && (chars
                .get(i.wrapping_sub(1))
                .is_some_and(|p| p.is_lowercase() || p.is_ascii_digit())
                || chars.get(i + 1).is_some_and(|n| n.is_lowercase()));
        if split_camel {
            words.push(core::mem::take(&mut cur));
        }
        for lc in ch.to_lowercase() {
            cur.push(lc);
        }
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    words
}

fn eval_str_case(name: &str, s: &str) -> String {
    match name {
        "lower" => s.to_lowercase(),
        "upper" => s.to_uppercase(),
        "clean_whitespace" => s.split_whitespace().collect::<Vec<_>>().join(" "),
        "to_snake" => split_words(s).join("_"),
        "to_kebab" => split_words(s).join("-"),
        _ => {
            let camel = name == "to_camel";
            let mut out = String::with_capacity(s.len());
            for (i, w) in split_words(s).into_iter().enumerate() {
                if camel && i == 0 {
                    out.push_str(&w);
                } else {
                    let mut cs = w.chars();
                    if let Some(first) = cs.next() {
                        for uc in first.to_uppercase() {
                            out.push(uc);
                        }
                        out.push_str(cs.as_str());
                    }
                }
            }
            out
        }
    }
}

fn pad_str(s: &str, width: usize, fill: &str, left: bool) -> String {
    let len = s.chars().count();
    if len >= width || fill.is_empty() {
        return String::from(s);
    }
    let need = width - len;
    let pad: String = fill.chars().cycle().take(need).collect();
    if left {
        alloc::format!("{pad}{s}")
    } else {
        alloc::format!("{s}{pad}")
    }
}

fn eval_sort_by_keys(args: &[VH], st: &mut VmStore<'_>) -> Result<VH, String> {
    let (rows, keys_arr) = (vh_to_arr(args[0], st)?, vh_to_arr(args[1], st)?);
    let dirs = parse_sort_dirs(&vh_str(args[2], st).unwrap_or_default());
    let kts: Vec<Vec<VH>> = keys_arr
        .into_iter()
        .map(|k| vh_to_arr(k, st))
        .collect::<Result<_, _>>()?;
    let mut idxs: Vec<usize> = (0..rows.len()).collect();
    idxs.sort_by(|&a, &b| {
        for (ki, &(desc, nf)) in dirs.iter().enumerate() {
            let ka = kts
                .get(a)
                .and_then(|t| t.get(ki))
                .copied()
                .unwrap_or(VH::NULL);
            let kb = kts
                .get(b)
                .and_then(|t| t.get(ki))
                .copied()
                .unwrap_or(VH::NULL);
            let ord = sq_cmp_sort(ka, kb, desc, nf, st);
            if ord != Ordering::Equal {
                return ord;
            }
        }
        a.cmp(&b)
    });
    Ok(st.alloc_array(idxs.into_iter().map(|i| rows[i]).collect()))
}

fn sq_group_key_eq(a: VH, b: VH, st: &mut VmStore<'_>) -> bool {
    let (au, bu) = (unwrap_val(a, st), unwrap_val(b, st));
    match (au.tag() == VT::Absent, bu.tag() == VT::Absent) {
        (true, true) => true,
        (true, false) | (false, true) => false,
        (false, false) => jq_equal(au, bu, st),
    }
}

fn hash_group_key(kv: &[VH], st: &mut VmStore<'_>) -> u64 {
    let mut acc = 0xcbf2_9ce4_8422_2325u64;
    let mix = |acc: &mut u64, v: u64| {
        *acc = (*acc ^ v).wrapping_mul(0x0000_0100_0000_01b3);
    };
    for &k in kv {
        let u = unwrap_val(k, st);
        match u.tag() {
            VT::Absent => mix(&mut acc, 0),
            VT::Null => mix(&mut acc, 1),
            VT::Bool => mix(&mut acc, 2 + u64::from(u.as_bool().unwrap_or(false))),
            VT::Int | VT::UInt | VT::Float => {
                let f = as_f64(u, st).unwrap_or(0.0);
                let canon = if f == 0.0 { 0.0f64 } else { f };
                mix(&mut acc, 4);
                mix(&mut acc, canon.to_bits());
            }
            VT::StrInline | VT::StrSpan | VT::BytesInline | VT::BytesSpan => {
                mix(&mut acc, 5);
                mix(
                    &mut acc,
                    hash_bytes(st.str_bytes(&u), 0x9e37_79b9_7f4a_7c15),
                );
            }
            _ => {
                mix(&mut acc, 6);
                let j = handle_to_json(u, st);
                mix(&mut acc, hash_bytes(j.as_bytes(), 0x517c_c1b7_2722_0a95));
            }
        }
    }
    acc
}

fn eval_group_by_keys(
    args: &[VH],
    st: &mut VmStore<'_>,
    hooks: &JqRuntimeHooks<'_>,
) -> Result<VH, String> {
    let (rows, keys_arr) = (vh_to_arr(args[0], st)?, vh_to_arr(args[1], st)?);
    let spec_s = vh_str(args[2], st).unwrap_or_default();
    let (knames_s, sets_s) = spec_s.split_once('|').unwrap_or(("", ""));
    let knames: Vec<&str> = knames_s.split(',').filter(|s| !s.is_empty()).collect();
    let sets: Vec<Vec<usize>> = if sets_s.is_empty() {
        vec![(0..knames.len()).collect()]
    } else {
        sets_s
            .split(';')
            .map(|p| p.split(',').filter_map(|x| x.parse().ok()).collect())
            .collect()
    };
    let max_steps = hooks
        .sq_host
        .as_deref()
        .map_or(super::DEFAULT_MAX_STEPS, SqHostHook::max_steps);
    let mut work = 0u64;
    let mut tick = |n: u64| -> Result<(), String> {
        work = work.saturating_add(n);
        if work > max_steps {
            return Err(String::from("step budget exceeded"));
        }
        if (work & 63) == 0 && hooks.cancel.is_some_and(CancelToken::is_cancelled) {
            return Err(String::from("cancelled"));
        }
        Ok(())
    };
    let mut row_keys = Vec::with_capacity(keys_arr.len());
    for kh in keys_arr {
        tick(1)?;
        let tup = vh_to_arr(kh, st)?;
        if tup
            .iter()
            .any(|&k| matches!(type_name_of(unwrap_val(k, st), st), "array" | "object"))
        {
            return Err(String::from("group by key must be a scalar value"));
        }
        row_keys.push(tup);
    }
    let mut out = Vec::new();
    let nbuckets = rows.len().next_power_of_two().max(16);
    let mask = nbuckets - 1;
    for active in sets {
        let mut buckets: Vec<(Vec<VH>, Vec<VH>)> = Vec::new();
        let mut index: Vec<Vec<usize>> = vec![Vec::new(); nbuckets];
        for (ri, &row) in rows.iter().enumerate() {
            tick(1)?;
            let kv: Vec<VH> = (0..knames.len())
                .map(|ki| {
                    if active.contains(&ki) {
                        row_keys
                            .get(ri)
                            .and_then(|t| t.get(ki))
                            .copied()
                            .unwrap_or(VH::ABSENT)
                    } else {
                        VH::NULL
                    }
                })
                .collect();
            let slot = (hash_group_key(&kv, st) as usize) & mask;
            let mut found = None;
            for &bi in &index[slot] {
                tick(1)?;
                if buckets[bi]
                    .0
                    .iter()
                    .zip(&kv)
                    .all(|(&a, &b)| sq_group_key_eq(a, b, st))
                {
                    found = Some(bi);
                    break;
                }
            }
            if let Some(p) = found {
                buckets[p].1.push(row);
            } else {
                let bi = buckets.len();
                buckets.push((kv, vec![row]));
                index[slot].push(bi);
            }
        }
        if buckets.is_empty() && knames.is_empty() {
            buckets.push((Vec::new(), Vec::new()));
        }
        for (kv, brows) in buckets {
            let g_obj = make_obj(
                knames
                    .iter()
                    .enumerate()
                    .map(|(ki, &kn)| (String::from(kn), VH::from_bool(!active.contains(&ki))))
                    .collect(),
                st,
            );
            let (ka, ra) = (st.alloc_array(kv), st.alloc_array(brows));
            out.push(obj!(st; "keys" => ka, "grouping" => g_obj, "rows" => ra));
        }
    }
    Ok(st.alloc_array(out))
}

fn eval_wrangle(name: &str, args: &[VH], st: &mut VmStore<'_>) -> Result<VH, String> {
    match name {
        "unsparsify" => {
            let (items, def_v) = (
                vh_to_arr(args[0], st)?,
                args.get(1).copied().unwrap_or(VH::NULL),
            );
            let (mut keys, mut parsed) = (Vec::new(), Vec::with_capacity(items.len()));
            for it in items {
                let es = vh_to_obj(it, st).ok();
                if let Some(ref e) = es {
                    for (k, _) in e {
                        if !keys.contains(k) {
                            keys.push(k.clone());
                        }
                    }
                }
                parsed.push((it, es));
            }
            let out = parsed
                .into_iter()
                .map(|(orig, es)| match es {
                    Some(e) => {
                        let row = keys
                            .iter()
                            .map(|k| {
                                (
                                    k.clone(),
                                    e.iter().rfind(|(ek, _)| ek == k).map_or(def_v, |(_, v)| *v),
                                )
                            })
                            .collect();
                        make_obj(row, st)
                    }
                    None => orig,
                })
                .collect();
            Ok(st.alloc_array(out))
        }
        "unnest" => {
            let items = vh_to_arr(args[0], st).unwrap_or_else(|_| vec![args[0]]);
            let field =
                vh_str(args[1], st).ok_or_else(|| String::from("unnest field must be string"))?;
            let mut out = Vec::new();
            for row in items {
                let Ok(es) = vh_to_obj(row, st) else { continue };
                let Some(fv) = es.iter().rfind(|(k, _)| k == &field).map(|(_, v)| *v) else {
                    continue;
                };
                let fu = unwrap_val(fv, st);
                if matches!(fu.tag(), VT::Null | VT::Absent) {
                    continue;
                }
                if let Ok(elems) = vh_to_arr(fu, st) {
                    for el in elems {
                        let mut ne = es.clone();
                        upsert_entry(&mut ne, field.clone(), el);
                        out.push(make_obj(ne, st));
                    }
                } else {
                    out.push(row);
                }
            }
            Ok(st.alloc_array(out))
        }
        "pivot" => {
            let (items, id_keys) = (vh_to_arr(args[0], st)?, extract_str_list(args[1], st)?);
            let col_key =
                vh_str(args[2], st).ok_or_else(|| String::from("pivot col must be string"))?;
            let val_key =
                vh_str(args[3], st).ok_or_else(|| String::from("pivot val must be string"))?;
            type PivotGroups = Vec<(Vec<VH>, Vec<(String, VH)>)>;
            let (mut groups, mut cnames): (PivotGroups, Vec<String>) = (Vec::new(), Vec::new());
            for row in items {
                let ivals: Vec<VH> = id_keys
                    .iter()
                    .map(|k| vh_obj_get(row, k, st).unwrap_or(VH::NULL))
                    .collect();
                let cname = vh_obj_get(row, &col_key, st)
                    .and_then(|v| vh_display(v, st).ok())
                    .unwrap_or_default();
                if !cnames.contains(&cname) {
                    cnames.push(cname.clone());
                }
                let vval = vh_obj_get(row, &val_key, st).unwrap_or(VH::NULL);
                if let Some(p) = groups
                    .iter()
                    .position(|(g, _)| g.iter().zip(&ivals).all(|(&a, &b)| jq_equal(a, b, st)))
                {
                    upsert_entry(&mut groups[p].1, cname, vval);
                } else {
                    groups.push((ivals, vec![(cname, vval)]));
                }
            }
            let out = groups
                .into_iter()
                .map(|(ivals, es)| {
                    let mut row: Vec<(String, VH)> = id_keys.iter().cloned().zip(ivals).collect();
                    for cn in &cnames {
                        let v = es
                            .iter()
                            .rfind(|(k, _)| k == cn)
                            .map_or(VH::NULL, |(_, v)| *v);
                        row.push((cn.clone(), v));
                    }
                    make_obj(row, st)
                })
                .collect();
            Ok(st.alloc_array(out))
        }
        _ => {
            let (items, id_keys) = (vh_to_arr(args[0], st)?, extract_str_list(args[1], st)?);
            let var_n = args
                .get(2)
                .and_then(|&v| vh_str(v, st))
                .unwrap_or_else(|| String::from("variable"));
            let val_n = args
                .get(3)
                .and_then(|&v| vh_str(v, st))
                .unwrap_or_else(|| String::from("value"));
            let mut out = Vec::new();
            for row in items {
                let Ok(es) = vh_to_obj(row, st) else { continue };
                for (k, v) in &es {
                    if id_keys.contains(k) {
                        continue;
                    }
                    let mut r: Vec<(String, VH)> = id_keys
                        .iter()
                        .filter_map(|ik| {
                            es.iter()
                                .rfind(|(ek, _)| ek == ik)
                                .map(|(_, iv)| (ik.clone(), *iv))
                        })
                        .collect();
                    r.push((var_n.clone(), st.alloc_owned_str(k.as_bytes())));
                    r.push((val_n.clone(), *v));
                    out.push(make_obj(r, st));
                }
            }
            Ok(st.alloc_array(out))
        }
    }
}

fn eval_cast_time(name: &str, args: &[VH], st: &mut VmStore<'_>) -> Result<VH, String> {
    let fallible = name.starts_with("try_");
    let u = unwrap_val(args[0], st);
    let u_ty = type_name_of(u, st);
    let ret = |opt: Option<VH>, what: &str| match opt {
        Some(v) => Ok(v),
        None if fallible => Ok(VH::ABSENT),
        None => Err(alloc::format!("cannot convert {u_ty} to {what}")),
    };
    match name {
        "to_string" | "try_string" => {
            if matches!(u.tag(), VT::Absent | VT::Pattern | VT::Closure) {
                return ret(None, "string");
            }
            let s = vh_display(u, st)?;
            Ok(st.alloc_owned_str(s.as_bytes()))
        }
        "to_int" | "try_int" => {
            let v = as_i64(u, st)
                .or_else(|| {
                    (u.tag() == VT::Float)
                        .then(|| {
                            u.as_f64()
                                .filter(|f| f.is_finite())
                                .map(|f| libm::trunc(f) as i64)
                        })
                        .flatten()
                })
                .or_else(|| (u.tag() == VT::Bool).then(|| i64::from(u.as_bool().unwrap_or(false))))
                .or_else(|| st.str_ref(&u).and_then(|s| s.trim().parse::<i64>().ok()));
            ret(v.map(VH::from_i64), "int")
        }
        "to_float" | "try_float" => {
            let v = as_f64(u, st).or_else(|| {
                st.str_ref(&u)
                    .and_then(|s| s.trim().parse::<f64>().ok())
                    .filter(|f| f.is_finite())
            });
            ret(v.map(VH::from_f64), "float")
        }
        "to_number" | "try_number" => {
            let v = as_i64(u, st)
                .map(VH::from_i64)
                .or_else(|| as_f64(u, st).map(VH::from_f64))
                .or_else(|| {
                    let s = st.str_ref(&u)?.trim();
                    s.parse::<i64>().ok().map(VH::from_i64).or_else(|| {
                        s.parse::<f64>()
                            .ok()
                            .filter(|f| f.is_finite())
                            .map(VH::from_f64)
                    })
                });
            ret(v, "number")
        }
        "to_bool" | "try_bool" => {
            let v = match u.tag() {
                VT::Bool => u.as_bool(),
                VT::Int => u.as_i64().map(|i| i != 0),
                VT::StrInline | VT::StrSpan => match st
                    .str_ref(&u)
                    .unwrap_or("")
                    .trim()
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "true" => Some(true),
                    "false" => Some(false),
                    _ => None,
                },
                _ => None,
            };
            ret(v.map(VH::from_bool), "bool")
        }
        "to_date" | "try_date" => ret(
            vh_str(u, st)
                .and_then(|s| parse_iso_date32(&s))
                .map(VH::from_date32),
            "date",
        ),
        "to_datetime" | "try_datetime" => ret(
            vh_str(u, st)
                .and_then(|s| parse_iso_timestamp_us(&s))
                .map(|us| VH::from_timestamp64(us, 0, TimeUnit::Microsecond)),
            "datetime",
        ),
        _ => {
            let us = match u.tag() {
                VT::Timestamp64 => u.as_i64().unwrap_or(0),
                VT::Date32 => u.as_i64().unwrap_or(0) * 86_400 * 1_000_000,
                _ => return Err(String::from("date_part expects date or datetime")),
            };
            let unit = vh_str(args[1], st)
                .ok_or_else(|| String::from("date_part unit must be string"))?
                .to_ascii_lowercase();
            let secs = us.div_euclid(1_000_000);
            let (days, sod) = (secs.div_euclid(86_400) as i32, secs.rem_euclid(86_400));
            let (y, m, d) = civil_from_days(days);
            let val = match unit.as_str() {
                "year" => y,
                "month" => i64::from(m),
                "day" => i64::from(d),
                "hour" => sod / 3600,
                "minute" => (sod % 3600) / 60,
                "second" => sod % 60,
                "weekday" | "dow" => i64::from(weekday_from_days(days)),
                "doy" => i64::from(day_of_year(y, m, d)),
                "epoch" => secs,
                other => return Err(alloc::format!("unknown date_part unit '{other}'")),
            };
            Ok(VH::from_i64(val))
        }
    }
}

fn eval_parse_builtin(
    name: &str,
    args: &[VH],
    prog: &JqProgram,
    st: &mut VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
) -> Result<VH, String> {
    let fallible = name == "try_parse";
    let Some(text) = vh_str(args[0], st) else {
        return if fallible {
            Ok(VH::ABSENT)
        } else {
            Err(String::from("parse() expects string input"))
        };
    };
    let Some(spec) = args[1]
        .as_pattern()
        .and_then(|(_, s)| prog.patterns.get(s as usize))
        .filter(|s| s.kind == SqPatternKind::Peg)
    else {
        return Err(String::from("parse() expects a ~peg{...} grammar"));
    };
    let (mut rule_opt, mut partial) = (None, false);
    if let Some(&opt_h) = args.get(2) {
        for (k, v) in
            vh_to_obj(opt_h, st).map_err(|_| String::from("parse options must be an object"))?
        {
            match k.as_str() {
                "rule" => {
                    rule_opt = Some(
                        vh_str(v, st)
                            .ok_or_else(|| String::from("option 'rule' must be a string"))?,
                    )
                }
                "partial" => {
                    partial = unwrap_val(v, st)
                        .as_bool()
                        .ok_or_else(|| String::from("option 'partial' must be a boolean"))?
                }
                other => return Err(alloc::format!("unknown {name} option '{other}'")),
            }
        }
    }
    match eval_peg_via_hook(
        &spec.source,
        text.as_bytes(),
        rule_opt.as_deref(),
        partial,
        st,
        hooks,
    ) {
        Ok(Some((vh, _))) => Ok(vh),
        Ok(None) | Err(_) if fallible => Ok(VH::ABSENT),
        Ok(None) => Err(String::from("PEG parse failed")),
        Err(e) => Err(e),
    }
}

// ---------------------------------------------------------------------------
// Vectorized `engine::window::eval_window` bridge
// ---------------------------------------------------------------------------

#[cfg(feature = "ops-query")]
fn push_win_col(
    scs: &[ScalarValue],
    cols: &mut Vec<ColumnVector<'static>>,
) -> Result<usize, String> {
    let (mut si, mut sf, mut ss, mut sb) = (false, false, false, false);
    let mut ty = None;
    for sv in scs {
        match sv {
            ScalarValue::Null | ScalarValue::Absent => {}
            ScalarValue::Int64(_) | ScalarValue::Int32(_) => si = true,
            ScalarValue::Float64(_) => sf = true,
            ScalarValue::Utf8(_) => ss = true,
            ScalarValue::Bool(_) => sb = true,
            _ => {
                ty = Some(LogicalType::Variant);
                break;
            }
        }
    }
    let ltype = ty.unwrap_or(
        if usize::from(si || sf) + usize::from(ss) + usize::from(sb) > 1 {
            LogicalType::Variant
        } else if sf {
            LogicalType::Float64
        } else if si {
            LogicalType::Int64
        } else if ss {
            LogicalType::Utf8
        } else if sb {
            LogicalType::Bool
        } else {
            LogicalType::Int64
        },
    );
    let ci = cols.len();
    cols.push(scalars_to_column(ltype, scs).map_err(|e| alloc::format!("window col: {e}"))?);
    Ok(ci)
}

#[cfg(feature = "ops-query")]
#[allow(clippy::too_many_arguments)]
fn eval_window_via_engine(
    func: &str,
    spec_s: &str,
    part_rows: &[VH],
    order_rows: &[VH],
    arg0_vals: &[VH],
    extra_vals: &[VH],
    st: &mut VmStore<'_>,
    hooks: &JqRuntimeHooks<'_>,
) -> Result<Vec<VH>, String> {
    let n = part_rows.len().max(order_rows.len()).max(arg0_vals.len());
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut parts = spec_s.split('|');
    let (dirs_s, ignore_nulls, frame_s) = (
        parts.next().unwrap_or(""),
        parts.next().unwrap_or("0") == "1",
        parts.next().unwrap_or(""),
    );
    let mut cols = Vec::new();
    let push_tuples = |rows: &[VH],
                       cols: &mut Vec<ColumnVector<'static>>,
                       st: &mut VmStore<'_>|
     -> Result<Vec<usize>, String> {
        let w = rows
            .first()
            .and_then(|&h| vh_to_arr(h, st).ok())
            .map_or(0, |v| v.len());
        (0..w)
            .map(|ci| {
                let scs: Vec<ScalarValue> = rows
                    .iter()
                    .map(|&r| {
                        let row = vh_to_arr(r, st).unwrap_or_default();
                        handle_to_scalar(row.get(ci).copied().unwrap_or(VH::NULL), st)
                    })
                    .collect();
                push_win_col(&scs, cols)
            })
            .collect()
    };
    let part_idxs = push_tuples(part_rows, &mut cols, st)?;
    let ord_idxs = push_tuples(order_rows, &mut cols, st)?;
    let dirs = parse_sort_dirs(dirs_s);
    let order_keys: Vec<SortKey> = ord_idxs
        .into_iter()
        .enumerate()
        .map(|(oi, col)| {
            let (desc, nf) = dirs.get(oi).copied().unwrap_or((false, None));
            SortKey {
                col,
                descending: desc,
                nulls_first: nf.unwrap_or(false),
            }
        })
        .collect();
    let orig_scs: Vec<ScalarValue> = (0..n).map(|i| ScalarValue::Int64(i as i64)).collect();
    let orig_idx_col = push_win_col(&orig_scs, &mut cols)?;
    let arg0_col = if !arg0_vals.is_empty() {
        let scs: Vec<ScalarValue> = arg0_vals.iter().map(|&h| handle_to_scalar(h, st)).collect();
        Some(push_win_col(&scs, &mut cols)?)
    } else {
        None
    };

    let nt = if ignore_nulls {
        NullTreatment::IgnoreNulls
    } else {
        NullTreatment::RespectNulls
    };
    let off = extra_vals
        .first()
        .and_then(|&v| as_i64(v, st))
        .unwrap_or(1)
        .max(0) as usize;
    let def_sv = extra_vals.get(1).map(|&v| handle_to_scalar(v, st));
    let rc = || arg0_col.ok_or_else(|| alloc::format!("{func}() requires arg"));
    let win_op = match func {
        "row_number" => WindowOp::RowNumber,
        "rank" => WindowOp::Rank,
        "dense_rank" => WindowOp::DenseRank,
        "percent_rank" => WindowOp::PercentRank,
        "cume_dist" => WindowOp::CumeDist,
        "count" => arg0_col.map_or(WindowOp::CountStar, WindowOp::Count),
        "sum" => WindowOp::Sum(rc()?),
        "avg" | "mean" => WindowOp::Avg(rc()?),
        "min" => WindowOp::Min(rc()?),
        "max" => WindowOp::Max(rc()?),
        "lag" => WindowOp::Lag {
            col: rc()?,
            offset: off,
            default: def_sv,
            null_treatment: nt,
        },
        "lead" => WindowOp::Lead {
            col: rc()?,
            offset: off,
            default: def_sv,
            null_treatment: nt,
        },
        "first_value" => WindowOp::FirstValue {
            col: rc()?,
            null_treatment: nt,
        },
        "last_value" => WindowOp::LastValue {
            col: rc()?,
            null_treatment: nt,
        },
        "nth_value" => WindowOp::NthValue {
            col: rc()?,
            n: off.max(1),
            null_treatment: nt,
        },
        other => return Err(alloc::format!("unsupported window function '{other}'")),
    };
    let frame = parse_window_frame_spec(frame_s, !order_keys.is_empty());
    let spec = WindowSpec {
        partition_by: part_idxs,
        order_by: order_keys,
        funcs: vec![win_op],
        frame,
    };
    let batch = OwnedBatch {
        columns: cols,
        sel: None,
        raw_len: n,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let out_batches = crate::engine::window::eval_window(
        &[batch],
        &spec,
        CmpMode::Sql3vl,
        &InlineExecutor,
        hooks.cancel.unwrap_or(&crate::host::NeverCancel),
    )
    .map_err(|e| alloc::format!("window execution error: {e}"))?;

    let mut result = vec![VH::NULL; n];
    for ob in out_batches {
        let vc = ob.columns.len().saturating_sub(1);
        for r in 0..ob.len() {
            let phys = ob.sel.as_ref().map_or(r, |s| s[r] as usize);
            if let ScalarValue::Int64(orig) = ob.columns[orig_idx_col].slice_row_typed_scalar(phys)
                && (orig as usize) < n
            {
                result[orig as usize] =
                    st.from_scalar(&ob.columns[vc].slice_row_typed_scalar(phys));
            }
        }
    }
    Ok(result)
}

#[cfg(feature = "ops-query")]
fn parse_window_frame_spec(s: &str, has_order: bool) -> WindowFrame {
    if s.is_empty() {
        return WindowFrame {
            kind: if has_order {
                FrameKind::Range
            } else {
                FrameKind::Rows
            },
            start: FrameBound::UnboundedPreceding,
            end: if has_order {
                FrameBound::CurrentRow
            } else {
                FrameBound::UnboundedFollowing
            },
            exclude: FrameExclude::NoOthers,
        };
    }
    let mut it = s.split(':');
    let kind = match it.next().unwrap_or("rows") {
        "range" => FrameKind::Range,
        "groups" => FrameKind::Groups,
        _ => FrameKind::Rows,
    };
    let pb = |tok: &str| match tok {
        "up" => FrameBound::UnboundedPreceding,
        "uf" => FrameBound::UnboundedFollowing,
        "cr" => FrameBound::CurrentRow,
        _ => tok
            .strip_prefix('p')
            .map(|n| FrameBound::Preceding(n.parse().unwrap_or(0)))
            .or_else(|| {
                tok.strip_prefix('f')
                    .map(|n| FrameBound::Following(n.parse().unwrap_or(0)))
            })
            .unwrap_or(FrameBound::CurrentRow),
    };
    let (start, end) = (pb(it.next().unwrap_or("up")), pb(it.next().unwrap_or("cr")));
    let exclude = match it.next().unwrap_or("no") {
        "cr" => FrameExclude::CurrentRow,
        "grp" => FrameExclude::Group,
        "ties" => FrameExclude::Ties,
        _ => FrameExclude::NoOthers,
    };
    WindowFrame {
        kind,
        start,
        end,
        exclude,
    }
}

// ---------------------------------------------------------------------------
// Data wrangling, Regex, Glob, PEG, Search & Shape helpers
// ---------------------------------------------------------------------------

fn extract_str_list(h: VH, st: &mut VmStore<'_>) -> Result<Vec<String>, String> {
    if let Some(s) = vh_str(h, st) {
        return Ok(vec![s]);
    }
    vh_to_arr(h, st)?
        .into_iter()
        .map(|v| vh_str(v, st).ok_or_else(|| String::from("expected string element")))
        .collect()
}

fn flatten_vh(items: &[VH], depth: usize, st: &mut VmStore<'_>, out: &mut Vec<VH>) {
    for &it in items {
        if depth > 0
            && !matches!(unwrap_val(it, st).tag(), VT::Null | VT::Absent)
            && let Ok(sub) = vh_to_arr(it, st)
        {
            flatten_vh(&sub, depth - 1, st, out);
        } else {
            out.push(it);
        }
    }
}

fn vh_deep_merge(a: VH, b: VH, st: &mut VmStore<'_>) -> VH {
    let (Ok(mut ea), Ok(eb)) = (vh_to_obj(a, st), vh_to_obj(b, st)) else {
        return b;
    };
    for (k, v) in eb {
        if let Some(p) = ea.iter().position(|(ek, _)| ek == &k) {
            ea[p].1 = vh_deep_merge(ea[p].1, v, st);
        } else {
            ea.push((k, v));
        }
    }
    make_obj(ea, st)
}

fn vh_merge_patch(target: VH, patch: VH, st: &mut VmStore<'_>) -> VH {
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
            let empty = make_obj(Vec::new(), st);
            let c = vh_merge_patch(empty, v, st);
            te.push((k, c));
        }
    }
    make_obj(te, st)
}

fn vh_prune(v: VH, drop_empty: bool, st: &mut VmStore<'_>) -> VH {
    let u = unwrap_val(v, st);
    let is_emp = |h: VH, st: &mut VmStore<'_>| match type_name_of(unwrap_val(h, st), st) {
        "array" => vh_to_arr(h, st).is_ok_and(|x| x.is_empty()),
        "object" => vh_to_obj(h, st).is_ok_and(|x| x.is_empty()),
        _ => false,
    };
    if let Ok(es) = vh_to_obj(u, st) {
        let mut out = Vec::new();
        for (k, val) in es {
            if !matches!(unwrap_val(val, st).tag(), VT::Null | VT::Absent) {
                let cv = vh_prune(val, drop_empty, st);
                if !(drop_empty && is_emp(cv, st)) {
                    out.push((k, cv));
                }
            }
        }
        return make_obj(out, st);
    }
    if !matches!(u.tag(), VT::Null | VT::Absent)
        && let Ok(xs) = vh_to_arr(u, st)
    {
        let mut out = Vec::new();
        for el in xs {
            if !matches!(unwrap_val(el, st).tag(), VT::Null | VT::Absent) {
                let cv = vh_prune(el, drop_empty, st);
                if !(drop_empty && is_emp(cv, st)) {
                    out.push(cv);
                }
            }
        }
        return st.alloc_array(out);
    }
    v
}

fn vh_extract_text(h: VH, st: &mut VmStore<'_>) -> String {
    let inner = unwrap_anno(h, st);
    if let Some((tid, nidx)) = inner.as_tree_node()
        && let Some(tv) = st.tape_view(tid)
        && let Some(&node) = tv.nodes.get(nidx as usize)
        && node.kind() == Some(NK::Element)
    {
        let nodes = tv.nodes;
        let end = (nidx as usize)
            .saturating_add(node.n() as usize)
            .min(nodes.len());
        let (mut out, mut buf) = (String::new(), Vec::new());
        for &cn in &nodes[nidx as usize + 1..end] {
            if cn.kind() == Some(NK::Text) {
                out.push_str(&String::from_utf8_lossy(tv.key_bytes(cn, &mut buf)));
            }
        }
        return out;
    }
    let u = unwrap_val(inner, st);
    if let Some(s) = st.str_ref(&u) {
        return String::from(s);
    }
    if let Ok(xs) = vh_to_arr(u, st) {
        return xs
            .into_iter()
            .map(|x| vh_extract_text(x, st))
            .collect::<Vec<_>>()
            .join("\n");
    }
    vh_display(u, st).unwrap_or_default()
}

fn eval_peg_via_hook(
    src: &str,
    input: &[u8],
    rule: Option<&str>,
    partial: bool,
    st: &mut VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
) -> Result<Option<(VH, usize)>, String> {
    hooks
        .sq_host
        .as_deref_mut()
        .ok_or_else(|| String::from("PEG parsing requires host bridge"))?
        .eval_peg(src, input, rule, partial, st)
}

#[cfg(feature = "engine-peg")]
fn compile_sq_regex(
    source: &str,
    flags: &str,
    hooks: &mut JqRuntimeHooks<'_>,
) -> Result<Arc<CompiledRegex>, String> {
    let mut pat = String::new();
    if !flags.is_empty() {
        pat.push_str("(?");
        for ch in flags.chars().filter(|c| matches!(c, 'i' | 'm' | 's' | 'x')) {
            pat.push(ch);
        }
        pat.push(')');
    }
    pat.push_str(source);
    let opts = RegexOptions {
        unicode: true,
        ..RegexOptions::default()
    };
    if let Some(cache) = hooks
        .sq_host
        .as_deref_mut()
        .and_then(SqHostHook::regex_cache)
    {
        cache
            .get_or_compile(&pat, &opts)
            .map_err(|e| alloc::format!("regex compile error: {e}"))
    } else {
        CompiledRegex::compile(&pat, &opts)
            .map(Arc::new)
            .map_err(|e| alloc::format!("regex compile error: {e}"))
    }
}

#[cfg(feature = "engine-peg")]
type RegexSpecParts = (String, String, Vec<(String, String)>);

#[cfg(feature = "engine-peg")]
fn extract_regex_spec(
    h: VH,
    flags_arg: Option<VH>,
    prog: &JqProgram,
    st: &mut VmStore<'_>,
) -> Result<RegexSpecParts, String> {
    let extra = flags_arg.and_then(|v| vh_str(v, st)).unwrap_or_default();
    if let Some((_, slot)) = h.as_pattern()
        && let Some(spec) = prog.patterns.get(slot as usize)
    {
        if spec.kind != SqPatternKind::Regex {
            return Err(String::from("expected regex pattern, got non-regex"));
        }
        return Ok((
            spec.source.clone(),
            alloc::format!("{}{extra}", spec.flags),
            spec.typed_captures.clone(),
        ));
    }
    vh_str(h, st)
        .map(|s| (s, extra, Vec::new()))
        .ok_or_else(|| String::from("expected regex pattern or string"))
}

#[cfg(feature = "engine-peg")]
fn next_typed_match(
    re: &CompiledRegex,
    sc: &mut RegexScratch,
    text: &str,
    mut pos: usize,
    typed: &[(String, String)],
    spans: &mut Vec<Option<(usize, usize)>>,
) -> Option<(usize, usize)> {
    while pos <= text.len() {
        spans.clear();
        if !re.captures_at(text.as_bytes(), pos, false, sc, spans) {
            return None;
        }
        let (s, e) = spans.first().copied().flatten()?;
        let ok = spans.iter().enumerate().skip(1).all(|(idx, sp)| {
            let (Some(gn), Some((gs, ge))) = (re.group_name(idx), sp) else {
                return true;
            };
            let Some((_, tag)) = typed.iter().find(|(n, _)| n == gn) else {
                return true;
            };
            let raw = &text[*gs..*ge];
            match tag.as_str() {
                "int" => raw.parse::<i64>().is_ok(),
                "float" => raw.parse::<f64>().is_ok_and(f64::is_finite),
                "bool" => matches!(raw.to_ascii_lowercase().as_str(), "true" | "false"),
                _ => true,
            }
        });
        if ok {
            return Some((s, e));
        }
        if e == s {
            if s >= text.len() {
                break;
            }
            pos = next_char_pos(text, s);
        } else {
            pos = e;
        }
    }
    None
}

#[cfg(feature = "engine-peg")]
type TypedMatchSpan = (usize, usize, Vec<(String, VH)>);

#[cfg(feature = "engine-peg")]
fn regex_find_typed(
    re: &CompiledRegex,
    sc: &mut RegexScratch,
    text: &str,
    pos: usize,
    typed: &[(String, String)],
    st: &mut VmStore<'_>,
) -> Result<Option<TypedMatchSpan>, String> {
    let mut spans = Vec::new();
    let Some((s, e)) = next_typed_match(re, sc, text, pos, typed, &mut spans) else {
        return Ok(None);
    };
    let mut caps = Vec::new();
    for (idx, sp) in spans.iter().enumerate().skip(1) {
        let Some(gn) = re.group_name(idx) else {
            continue;
        };
        let val = match sp {
            None => VH::NULL,
            Some((gs, ge)) => {
                let raw = &text[*gs..*ge];
                match typed.iter().find(|(n, _)| n == gn).map(|(_, t)| t.as_str()) {
                    Some("int") => VH::from_i64(raw.parse::<i64>().unwrap_or(0)),
                    Some("float") => VH::from_f64(raw.parse::<f64>().unwrap_or(0.0)),
                    Some("bool") => VH::from_bool(raw.eq_ignore_ascii_case("true")),
                    _ => st.alloc_owned_str(raw.as_bytes()),
                }
            }
        };
        caps.push((String::from(gn), val));
    }
    Ok(Some((s, e, caps)))
}

#[cfg(feature = "engine-peg")]
fn regex_replace_typed(
    re: &CompiledRegex,
    sc: &mut RegexScratch,
    text: &str,
    repl: &str,
    all: bool,
    typed: &[(String, String)],
) -> String {
    let (mut out, mut last, mut pos, mut spans) =
        (String::with_capacity(text.len()), 0, 0, Vec::new());
    while let Some((s, e)) = next_typed_match(re, sc, text, pos, typed, &mut spans) {
        out.push_str(&text[last..s]);
        let (rb, mut i) = (repl.as_bytes(), 0);
        while i < rb.len() {
            if rb[i] == b'$' && i + 1 < rb.len() {
                if rb[i + 1] == b'$' {
                    out.push('$');
                    i += 2;
                    continue;
                }
                if rb[i + 1] == b'{'
                    && let Some(rel) = repl[i + 2..].find('}')
                {
                    if let Some(gi) = re.group_name_index(&repl[i + 2..i + 2 + rel])
                        && let Some(Some((gs, ge))) = spans.get(gi)
                    {
                        out.push_str(&text[*gs..*ge]);
                    }
                    i += 3 + rel;
                    continue;
                }
                if rb[i + 1].is_ascii_digit() {
                    let mut j = i + 1;
                    while j < rb.len() && rb[j].is_ascii_digit() && j - i <= 2 {
                        j += 1;
                    }
                    if let Ok(gi) = repl[i + 1..j].parse::<usize>()
                        && let Some(Some((gs, ge))) = spans.get(gi)
                    {
                        out.push_str(&text[*gs..*ge]);
                    }
                    i = j;
                    continue;
                }
            }
            let next = next_char_pos(repl, i);
            out.push_str(&repl[i..next]);
            i = next;
        }
        last = e;
        if !all {
            break;
        }
        if e == s {
            if s >= text.len() {
                break;
            }
            let next = next_char_pos(text, s);
            out.push_str(&text[s..next]);
            (last, pos) = (next, next);
        } else {
            pos = e;
        }
    }
    out.push_str(&text[last..]);
    out
}

fn glob_matches(pat: &str, text: &str) -> bool {
    let (p, t): (Vec<char>, Vec<char>) = (pat.chars().collect(), text.chars().collect());
    let (mut pi, mut ti, mut sp, mut st) = (0, 0, None, 0);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            (pi, ti) = (pi + 1, ti + 1);
        } else if pi < p.len() && p[pi] == '*' {
            (sp, st, pi) = (Some(pi), ti, pi + 1);
        } else if let Some(s) = sp {
            (pi, st, ti) = (s + 1, st + 1, st + 1);
        } else {
            return false;
        }
    }
    p[pi..].iter().all(|&c| c == '*')
}

fn match_pattern_spec(
    subj: VH,
    spec: &crate::ir::SqPatternSpec,
    st: &mut VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
) -> Result<Option<VH>, String> {
    match spec.kind {
        SqPatternKind::Glob => Ok(vh_str(subj, st)
            .filter(|s| glob_matches(&spec.source, s))
            .map(|_| make_obj(Vec::new(), st))),
        #[cfg(feature = "engine-peg")]
        SqPatternKind::Regex => {
            let Some(s) = vh_str(subj, st) else {
                return Ok(None);
            };
            let re = compile_sq_regex(&spec.source, &spec.flags, hooks)?;
            let mut sc = re.new_scratch();
            Ok(
                regex_find_typed(&re, &mut sc, &s, 0, &spec.typed_captures, st)?
                    .map(|(_, _, c)| make_obj(c, st)),
            )
        }
        SqPatternKind::Peg => {
            let Some(s) = vh_str(subj, st) else {
                return Ok(None);
            };
            let Some((h, _)) =
                eval_peg_via_hook(&spec.source, s.as_bytes(), None, false, st, hooks)?
            else {
                return Ok(None);
            };
            Ok(Some(if vh_to_obj(h, st).is_ok() {
                h
            } else {
                make_obj(Vec::new(), st)
            }))
        }
        SqPatternKind::Struct => match_struct_pat(subj, &spec.source, st, hooks),
        #[cfg(not(feature = "engine-peg"))]
        SqPatternKind::Regex => Err(String::from("regex patterns require engine-peg feature")),
    }
}

fn match_struct_pat(
    subj: VH,
    desc: &str,
    st: &mut VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
) -> Result<Option<VH>, String> {
    let d = desc.trim();
    if d == "any" {
        return Ok((subj.tag() != VT::Absent).then(|| make_obj(Vec::new(), st)));
    }
    if d == "absent" {
        return Ok((subj.tag() == VT::Absent).then(|| make_obj(Vec::new(), st)));
    }
    if let Some(g) = d.strip_prefix("glob:") {
        return Ok(vh_str(subj, st)
            .filter(|s| glob_matches(g, s))
            .map(|_| make_obj(Vec::new(), st)));
    }
    #[cfg(feature = "engine-peg")]
    if let Some(rest) = d.strip_prefix("regex:") {
        let Some(s) = vh_str(subj, st) else {
            return Ok(None);
        };
        let (fl, src) = rest.split_once(':').unwrap_or(("", rest));
        let re = compile_sq_regex(src, fl, hooks)?;
        let mut sc = re.new_scratch();
        return Ok(regex_find_typed(&re, &mut sc, &s, 0, &[], st)?.map(|(_, _, c)| make_obj(c, st)));
    }
    if let Some(lit) = d.strip_prefix("lit:") {
        return Ok(
            (handle_to_json(unwrap_val(subj, st), st) == lit).then(|| make_obj(Vec::new(), st))
        );
    }
    if let Some(body) = d.strip_prefix("obj:") {
        let Ok(es) = vh_to_obj(subj, st) else {
            return Ok(None);
        };
        let mut caps = Vec::new();
        for pair in body.split('\x1e').filter(|s| !s.is_empty()) {
            let Some((k, p)) = pair.split_once('=') else {
                continue;
            };
            let fv = es
                .iter()
                .rfind(|(ek, _)| ek == k)
                .map_or(VH::ABSENT, |(_, v)| *v);
            let Some(sc) = match_struct_pat(fv, p, st, hooks)? else {
                return Ok(None);
            };
            if let Ok(sce) = vh_to_obj(sc, st) {
                caps.extend(sce);
            }
        }
        return Ok(Some(make_obj(caps, st)));
    }
    #[cfg(not(feature = "engine-peg"))]
    let _ = hooks;
    Ok(None)
}

#[derive(Default)]
struct SearchOpts {
    overlap: bool,
    ignore_case: bool,
    comments: bool,
    max_matches: Option<usize>,
}

fn eval_sq_search(
    args: &[VH],
    prog: &JqProgram,
    st: &mut VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
) -> Result<Vec<VH>, String> {
    let mut o = SearchOpts::default();
    if let Some(&opt_h) = args.get(2) {
        for (k, v) in vh_to_obj(opt_h, st)? {
            match k.as_str() {
                "overlap" | "ignore_case" | "comments" => {
                    let b = unwrap_val(v, st)
                        .as_bool()
                        .ok_or_else(|| alloc::format!("{k} must be bool"))?;
                    match k.as_str() {
                        "overlap" => o.overlap = b,
                        "ignore_case" => o.ignore_case = b,
                        _ => o.comments = b,
                    }
                }
                "max_matches" => {
                    o.max_matches = Some(
                        as_i64(v, st)
                            .ok_or_else(|| String::from("max_matches must be int"))?
                            .max(0) as usize,
                    );
                }
                "scope" | "rule" => {}
                other => return Err(alloc::format!("unknown search option '{other}'")),
            }
        }
    }
    let (mut hits, pat) = (Vec::new(), args[1]);
    if let Some((_, slot)) = pat.as_pattern()
        && let Some(spec) = prog.patterns.get(slot as usize)
        && spec.kind == SqPatternKind::Struct
    {
        search_struct_tree(args[0], spec, o.max_matches, st, hooks, &mut hits)?;
        return Ok(hits);
    }
    search_text_tree(args[0], pat, &o, prog, st, hooks, &mut hits)?;
    Ok(hits)
}

fn search_struct_tree(
    node: VH,
    spec: &crate::ir::SqPatternSpec,
    max_m: Option<usize>,
    st: &mut VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
    hits: &mut Vec<VH>,
) -> Result<(), String> {
    if max_m.is_some_and(|m| hits.len() >= m) {
        return Ok(());
    }
    if let Some(caps) = match_pattern_spec(node, spec, st, hooks)? {
        let kh = st.alloc_owned_str(b"node");
        hits.push(obj!(st; "kind" => kh, "value" => node, "captures" => caps));
    }
    if let Ok(es) = vh_to_obj(node, st) {
        for (_, v) in es {
            search_struct_tree(v, spec, max_m, st, hooks, hits)?;
        }
    } else if !matches!(unwrap_val(node, st).tag(), VT::Null | VT::Absent)
        && let Ok(xs) = vh_to_arr(node, st)
    {
        for el in xs {
            search_struct_tree(el, spec, max_m, st, hooks, hits)?;
        }
    }
    Ok(())
}

fn search_text_tree(
    node: VH,
    pat: VH,
    o: &SearchOpts,
    prog: &JqProgram,
    st: &mut VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
    hits: &mut Vec<VH>,
) -> Result<(), String> {
    if o.max_matches.is_some_and(|m| hits.len() >= m) {
        return Ok(());
    }
    if o.comments
        && let Ok(cs) = vh_to_arr(eval_fact_step(node, "comment", false, true, st)?, st)
    {
        for c in cs {
            if let Some(s) = vh_str(c, st) {
                search_text_slice(&s, pat, o, prog, st, hooks, hits)?;
            }
        }
    }
    if let Some(s) = vh_str(node, st) {
        return search_text_slice(&s, pat, o, prog, st, hooks, hits);
    }
    if let Some((tid, nidx)) = node.as_tree_node()
        && let Some(tv) = st.tape_view(tid)
        && tv.nodes.get(nidx as usize).and_then(|n| n.kind()) == Some(NK::Object)
    {
        let nodes = tv.nodes;
        let end = (nidx as usize)
            .saturating_add(nodes[nidx as usize].n() as usize)
            .min(nodes.len());
        let (mut pairs, mut cur) = (Vec::new(), nidx as usize + 1);
        while cur + 1 < end {
            let mut kcs = Vec::new();
            if o.comments
                && let Some(tf) = st.tape_facts(tid)
            {
                for ent in tf.entries().iter().filter(|e| e.node == cur as u32) {
                    if let FactKind::Comment(sp) = ent.kind
                        && let Some(b) = sp.resolve(tv.src, tf.arena())
                    {
                        kcs.push(String::from_utf8_lossy(b).into_owned());
                    }
                }
            }
            let vi = cur + 1;
            pairs.push((kcs, VH::from_tree_node(tid, vi as u32)));
            cur = tape_next_sibling(nodes, vi);
        }
        for (kcs, vh) in pairs {
            for cs in kcs {
                search_text_slice(&cs, pat, o, prog, st, hooks, hits)?;
            }
            search_text_tree(vh, pat, o, prog, st, hooks, hits)?;
        }
        return Ok(());
    }
    if let Ok(es) = vh_to_obj(node, st) {
        for (_, v) in es {
            search_text_tree(v, pat, o, prog, st, hooks, hits)?;
        }
    } else if !matches!(unwrap_val(node, st).tag(), VT::Null | VT::Absent)
        && let Ok(xs) = vh_to_arr(node, st)
    {
        for el in xs {
            search_text_tree(el, pat, o, prog, st, hooks, hits)?;
        }
    }
    Ok(())
}

fn push_text_hit(
    text: &str,
    hits: &mut Vec<VH>,
    val: VH,
    s: usize,
    e: usize,
    caps: VH,
    st: &mut VmStore<'_>,
) {
    let kh = st.alloc_owned_str(b"text");
    let (s, e) = (s.min(text.len()), e.min(text.len()));
    hits.push(obj!(st;
        "kind" => kh, "value" => val,
        "offset" => VH::from_i64(text[..s].chars().count() as i64),
        "length" => VH::from_i64(text[s..e].chars().count() as i64),
        "captures" => caps,
    ));
}

fn search_text_slice(
    text: &str,
    pat: VH,
    o: &SearchOpts,
    prog: &JqProgram,
    st: &mut VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
    hits: &mut Vec<VH>,
) -> Result<(), String> {
    if let Some(ndl) = vh_str(pat, st) {
        if ndl.is_empty() {
            return Ok(());
        }
        let (hay, n) = if o.ignore_case {
            (text.to_ascii_lowercase(), ndl.to_ascii_lowercase())
        } else {
            (String::from(text), ndl)
        };
        let mut pos = 0;
        while pos <= hay.len() && o.max_matches.is_none_or(|m| hits.len() < m) {
            let Some(rel) = hay[pos..].find(&n) else {
                break;
            };
            let (s, e) = (pos + rel, pos + rel + n.len());
            let (vh, emp) = (
                st.alloc_owned_str(&text.as_bytes()[s..e]),
                make_obj(Vec::new(), st),
            );
            push_text_hit(text, hits, vh, s, e, emp, st);
            pos = if o.overlap { next_char_pos(text, s) } else { e };
        }
        return Ok(());
    }
    let Some(spec) = pat
        .as_pattern()
        .and_then(|(_, slot)| prog.patterns.get(slot as usize))
    else {
        return Ok(());
    };
    match spec.kind {
        SqPatternKind::Glob => {
            let ok = if o.ignore_case {
                glob_matches(
                    &spec.source.to_ascii_lowercase(),
                    &text.to_ascii_lowercase(),
                )
            } else {
                glob_matches(&spec.source, text)
            };
            if ok {
                let (vh, emp) = (
                    st.alloc_owned_str(text.as_bytes()),
                    make_obj(Vec::new(), st),
                );
                push_text_hit(text, hits, vh, 0, text.len(), emp, st);
            }
        }
        #[cfg(feature = "engine-peg")]
        SqPatternKind::Regex => {
            let mut fl = spec.flags.clone();
            if o.ignore_case && !fl.contains('i') {
                fl.push('i');
            }
            let re = compile_sq_regex(&spec.source, &fl, hooks)?;
            let (mut sc, mut pos) = (re.new_scratch(), 0);
            while pos <= text.len() && o.max_matches.is_none_or(|m| hits.len() < m) {
                let Some((s, e, caps)) =
                    regex_find_typed(&re, &mut sc, text, pos, &spec.typed_captures, st)?
                else {
                    break;
                };
                let (vh, ch) = (
                    st.alloc_owned_str(&text.as_bytes()[s..e]),
                    make_obj(caps, st),
                );
                push_text_hit(text, hits, vh, s, e, ch, st);
                pos = if o.overlap || e == s {
                    if s >= text.len() {
                        break;
                    }
                    next_char_pos(text, s)
                } else {
                    e
                };
            }
        }
        SqPatternKind::Peg => {
            let mut pos = 0;
            while pos < text.len() && o.max_matches.is_none_or(|m| hits.len() < m) {
                if let Some((val, len)) =
                    eval_peg_via_hook(&spec.source, &text.as_bytes()[pos..], None, true, st, hooks)?
                    && len > 0
                {
                    let caps = if vh_to_obj(val, st).is_ok() {
                        val
                    } else {
                        make_obj(Vec::new(), st)
                    };
                    push_text_hit(text, hits, val, pos, pos + len, caps, st);
                    pos = if o.overlap {
                        next_char_pos(text, pos)
                    } else {
                        pos + len
                    };
                } else {
                    pos = next_char_pos(text, pos);
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn is_valid_iso_time(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() < 8 || b[2] != b':' || b[5] != b':' {
        return false;
    }
    let p2 = |i: usize| {
        (b[i].is_ascii_digit() && b[i + 1].is_ascii_digit())
            .then(|| (b[i] - b'0') * 10 + (b[i + 1] - b'0'))
    };
    let (Some(hh), Some(mm), Some(ss)) = (p2(0), p2(3), p2(6)) else {
        return false;
    };
    if hh > 23 || mm > 59 || ss > 60 {
        return false;
    }
    let mut rest = &b[8..];
    if let Some(after_dot) = rest.strip_prefix(b".") {
        let n = after_dot.iter().take_while(|c| c.is_ascii_digit()).count();
        if n == 0 {
            return false;
        }
        rest = &after_dot[n..];
    }
    rest.is_empty()
        || rest == b"Z"
        || rest == b"z"
        || (rest.len() == 6
            && matches!(rest[0], b'+' | b'-')
            && rest[3] == b':'
            && rest[1..3].iter().all(u8::is_ascii_digit)
            && rest[4..6].iter().all(u8::is_ascii_digit))
}

fn validate_vh_type(
    val: VH,
    ty: &str,
    shapes: &str,
    path: &str,
    st: &mut VmStore<'_>,
    depth: usize,
) -> Result<(), String> {
    if depth > 64 {
        return Err(String::from("shape validation depth limit exceeded"));
    }
    let t = ty.trim();
    if matches!(t, "any" | "seq") {
        return Ok(());
    }
    let u = unwrap_val(val, st);
    let loc_s = if path.is_empty() { "/" } else { path };
    let alts = split_top_level(t, '|');
    if alts.len() > 1 {
        for alt in alts {
            if validate_vh_type(u, alt, shapes, path, st, depth + 1).is_ok() {
                return Ok(());
            }
        }
        return Err(alloc::format!(
            "at {loc_s}: value does not match union '{t}'"
        ));
    }
    if let Some(inner) = t.strip_suffix('?') {
        return if matches!(u.tag(), VT::Null | VT::Absent) {
            Ok(())
        } else {
            validate_vh_type(u, inner, shapes, path, st, depth + 1)
        };
    }
    let exp = |w: &str, st: &VmStore<'_>| {
        alloc::format!("at {loc_s}: expected {w}, got {}", type_name_of(u, st))
    };
    match t {
        "bool" | "int" | "float" | "number" | "string" | "bytes" | "date" | "time" | "datetime" => {
            let ok = match t {
                "bool" => u.tag() == VT::Bool,
                "int" => as_i64(u, st).is_some(),
                "float" | "number" => as_f64(u, st).is_some(),
                "string" => st.str_ref(&u).is_some(),
                "bytes" => matches!(u.tag(), VT::BytesInline | VT::BytesSpan),
                "date" => {
                    u.tag() == VT::Date32
                        || st
                            .str_ref(&u)
                            .is_some_and(|s| parse_iso_date32(s).is_some())
                }
                "time" => st.str_ref(&u).is_some_and(is_valid_iso_time),
                _ => {
                    u.tag() == VT::Timestamp64
                        || st
                            .str_ref(&u)
                            .is_some_and(|s| parse_iso_timestamp_us(s).is_some())
                }
            };
            ok.then_some(()).ok_or_else(|| exp(t, st))
        }
        _ if t.starts_with('[') && t.ends_with(']') => {
            for (i, el) in vh_to_arr(u, st)
                .map_err(|_| exp("array", st))?
                .into_iter()
                .enumerate()
            {
                validate_vh_type(
                    el,
                    &t[1..t.len() - 1],
                    shapes,
                    &alloc::format!("{path}/{i}"),
                    st,
                    depth + 1,
                )?;
            }
            Ok(())
        }
        _ if t.starts_with("map:") => {
            for (k, v) in vh_to_obj(u, st).map_err(|_| exp("object", st))? {
                validate_vh_type(
                    v,
                    &t[4..],
                    shapes,
                    &alloc::format!("{path}/{k}"),
                    st,
                    depth + 1,
                )?;
            }
            Ok(())
        }
        _ if t.starts_with('{') && t.ends_with('}') => {
            let es = vh_to_obj(u, st).map_err(|_| exp("object", st))?;
            let (open, fields_s) = match t[1..t.len() - 1].strip_suffix("...") {
                Some(r) => (true, r),
                None => (false, &t[1..t.len() - 1]),
            };
            let mut declared = Vec::new();
            for fspec in split_top_level(fields_s, ';') {
                let Some((raw_k, fty)) = fspec.split_once(':') else {
                    continue;
                };
                let (opt, k) = raw_k
                    .strip_suffix('?')
                    .map_or((false, raw_k), |n| (true, n));
                declared.push(k);
                match es.iter().rfind(|(ek, _)| ek == k) {
                    Some((_, fv)) => validate_vh_type(
                        *fv,
                        fty,
                        shapes,
                        &alloc::format!("{path}/{k}"),
                        st,
                        depth + 1,
                    )?,
                    None if opt => {}
                    None => return Err(alloc::format!("at {loc_s}: missing required field '{k}'")),
                }
            }
            if !open {
                for (ek, _) in &es {
                    if !declared.iter().any(|&dk| dk == ek) {
                        return Err(alloc::format!("at {loc_s}: unexpected field '{ek}'"));
                    }
                }
            }
            Ok(())
        }
        named => {
            for entry in shapes.split('\x1d').filter(|s| !s.is_empty()) {
                if let Some((sn, def)) = entry.split_once('=')
                    && sn == named
                {
                    return validate_vh_type(u, def, shapes, path, st, depth + 1);
                }
            }
            Err(alloc::format!("at {loc_s}: unknown shape '{named}'"))
        }
    }
}

fn split_top_level(s: &str, sep: char) -> Vec<&str> {
    let (mut out, mut depth, mut start) = (Vec::new(), 0usize, 0usize);
    for (i, ch) in s.char_indices() {
        match ch {
            '{' | '[' => depth += 1,
            '}' | ']' => depth = depth.saturating_sub(1),
            c if c == sep && depth == 0 => {
                let seg = s[start..i].trim();
                if !seg.is_empty() {
                    out.push(seg);
                }
                start = i + c.len_utf8();
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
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

/// Resolves an XML `NodeKind::Document` or `NodeKind::Element` field step directly on a [`TreeTape`].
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
        let nodes = tv.nodes;
        let node = *nodes.get(nidx as usize)?;
        let kind = node.kind()?;
        if !matches!(kind, NK::Document | NK::Element) {
            return None;
        }
        let end = (nidx as usize)
            .saturating_add(node.n() as usize)
            .min(nodes.len());
        let mut cur = nidx as usize + 1;
        if kind == NK::Element && cur < end {
            cur += 1;
            while cur + 1 < end && nodes[cur + 1].kind() == Some(NK::Attr) {
                cur += 2;
            }
        }
        let mut buf = Vec::new();
        while cur < end {
            let cn = nodes[cur];
            if cn.kind() == Some(NK::Element)
                && cur + 1 < end
                && tv.key_bytes(nodes[cur + 1], &mut buf) == kb
            {
                matches.push(cur as u32);
            }
            cur = tape_next_sibling(nodes, cur);
        }
    }
    Some(match matches.len() {
        0 => missing,
        1 => VH::from_tree_node(tid, matches[0]),
        _ => st.alloc_array(
            matches
                .into_iter()
                .map(|ci| VH::from_tree_node(tid, ci))
                .collect(),
        ),
    })
}

#[inline]
fn parse_fast_i64(b: &[u8]) -> Option<i64> {
    let (&first, rest) = b.split_first()?;
    let (neg, digits) = if first == b'-' {
        (true, rest)
    } else {
        (false, b)
    };
    if digits.is_empty() {
        return None;
    }
    let mut acc = 0i64;
    for &d in digits {
        let v = d.wrapping_sub(b'0');
        if v > 9 {
            return None;
        }
        acc = acc * 10 + i64::from(v);
    }
    Some(if neg { -acc } else { acc })
}

fn read_usize_until(b: &[u8], pos: &mut usize, delim: u8) -> Option<usize> {
    let start = *pos;
    let mut val = 0usize;
    while *pos < b.len() {
        let ch = b[*pos];
        if ch == delim {
            if *pos == start {
                return None;
            }
            *pos += 1;
            return Some(val);
        }
        let d = ch.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        val = val.checked_mul(10)?.checked_add(usize::from(d))?;
        *pos += 1;
    }
    None
}

fn read_len_bytes<'a>(b: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
    let len = read_usize_until(b, pos, b':')?;
    let end = pos.checked_add(len)?;
    let slice = b.get(*pos..end)?;
    *pos = end;
    Some(slice)
}

/// Evaluates a simple `check { for x in arr { assert/warn ... } }` directly over a [`TreeTape`]
/// array of objects without per-element VM dispatch. Returns `false` (emitting zero findings)
/// whenever any dynamic/error/non-object case requires full VM fallback.
fn eval_fast_check_tree_for(
    arr: VH,
    spec: &[u8],
    st: &VmStore<'_>,
    hooks: &mut JqRuntimeHooks<'_>,
) -> bool {
    use crate::model::{SPAN_OFFSET_MASK, node_flags};

    if !hooks
        .sq_host
        .as_deref()
        .is_some_and(SqHostHook::has_finding_sink)
    {
        return false;
    }
    if hooks.cancel.is_some_and(CancelToken::is_cancelled) {
        return false;
    }
    if matches!(arr.tag(), VT::Null | VT::Absent) {
        return true;
    }
    let Some((tid, nidx)) = arr.as_tree_node() else {
        return false;
    };
    let Some(tv) = st.tape_view(tid) else {
        return false;
    };
    let nodes = tv.nodes;
    let Some(&arr_node) = nodes.get(nidx as usize) else {
        return false;
    };
    if arr_node.kind() != Some(NK::Array) {
        return false;
    }
    let arr_end = (nidx as usize)
        .saturating_add(arr_node.n() as usize)
        .min(nodes.len());
    if nidx as usize + 1 >= arr_end {
        return true;
    }

    enum FastRhs<'a> {
        Int(i64),
        Str(&'a [u8]),
        Bool(bool),
    }
    enum FastMsgPart<'a> {
        Lit(&'a str),
        Field(usize),
    }
    struct FastRule<'a> {
        is_warn: bool,
        cond_field: usize,
        op: u8,
        rhs: FastRhs<'a>,
        on_field: Option<usize>,
        msg: Vec<FastMsgPart<'a>>,
    }

    let mut pos = 0usize;
    let Some(num_fields) = read_usize_until(spec, &mut pos, b';') else {
        return false;
    };
    if num_fields == 0 || num_fields > 16 {
        return false;
    }
    let mut fields: [&[u8]; 16] = [&[]; 16];
    for slot in fields.iter_mut().take(num_fields) {
        let Some(f) = read_len_bytes(spec, &mut pos) else {
            return false;
        };
        *slot = f;
    }
    let Some(num_rules) = read_usize_until(spec, &mut pos, b';') else {
        return false;
    };
    let mut rules = Vec::with_capacity(num_rules);
    for _ in 0..num_rules {
        let Some(&sev_b) = spec.get(pos) else {
            return false;
        };
        pos += 1;
        let is_warn = sev_b == b'W';
        let Some(cond_field) = read_usize_until(spec, &mut pos, b';') else {
            return false;
        };
        if cond_field >= num_fields {
            return false;
        }
        let Some(&op) = spec.get(pos) else {
            return false;
        };
        pos += 1;
        let Some(&rk) = spec.get(pos) else {
            return false;
        };
        pos += 1;
        let rhs = match rk {
            b'I' => {
                let Some(ib) = read_len_bytes(spec, &mut pos) else {
                    return false;
                };
                let Ok(s) = core::str::from_utf8(ib) else {
                    return false;
                };
                let Ok(v) = s.parse::<i64>() else {
                    return false;
                };
                FastRhs::Int(v)
            }
            b'S' => {
                let Some(sb) = read_len_bytes(spec, &mut pos) else {
                    return false;
                };
                FastRhs::Str(sb)
            }
            b'T' => FastRhs::Bool(true),
            b'F' => FastRhs::Bool(false),
            _ => return false,
        };
        let on_field = if spec.get(pos) == Some(&b'-') {
            pos += 1;
            None
        } else {
            let Some(fi) = read_usize_until(spec, &mut pos, b';') else {
                return false;
            };
            if fi >= num_fields {
                return false;
            }
            Some(fi)
        };
        let Some(num_parts) = read_usize_until(spec, &mut pos, b';') else {
            return false;
        };
        let mut msg = Vec::with_capacity(num_parts);
        for _ in 0..num_parts {
            let Some(&pk) = spec.get(pos) else {
                return false;
            };
            pos += 1;
            match pk {
                b'T' => {
                    let Some(tb) = read_len_bytes(spec, &mut pos) else {
                        return false;
                    };
                    let Ok(ts) = core::str::from_utf8(tb) else {
                        return false;
                    };
                    msg.push(FastMsgPart::Lit(ts));
                }
                b'F' => {
                    let Some(fi) = read_usize_until(spec, &mut pos, b';') else {
                        return false;
                    };
                    if fi >= num_fields {
                        return false;
                    }
                    msg.push(FastMsgPart::Field(fi));
                }
                _ => return false,
            }
        }
        rules.push(FastRule {
            is_warn,
            cond_field,
            op,
            rhs,
            on_field,
            msg,
        });
    }

    struct PendingFinding {
        is_warn: bool,
        msg: String,
        loc: (usize, usize, usize, usize),
    }

    let src = tv.src;
    let active_fields = &fields[..num_fields];
    let step_budget = hooks
        .sq_host
        .as_deref()
        .map_or(super::DEFAULT_MAX_STEPS, SqHostHook::max_steps);
    let mut items_seen = 0u64;
    let mut key_buf = Vec::new();
    let mut val_buf = Vec::new();
    let mut pending: Vec<PendingFinding> = Vec::new();

    let mut cur = nidx as usize + 1;
    while cur < arr_end {
        items_seen += 1;
        if (items_seen & 255) == 0 && hooks.cancel.is_some_and(CancelToken::is_cancelled) {
            return false;
        }
        if items_seen > step_budget {
            return false;
        }
        let elem = nodes[cur];
        if elem.kind() != Some(NK::Object) {
            return false;
        }
        let obj_end = cur.saturating_add(elem.n() as usize).min(nodes.len());
        let mut found = [0u32; 16];
        let mut p = cur + 1;
        while p + 1 < obj_end {
            let kn = nodes[p];
            if (kn.flags() & (node_flags::NEEDS_DECODE | node_flags::IN_ARENA)) == 0 {
                let klen = kn.n() as usize;
                let koff = (kn.lo() & SPAN_OFFSET_MASK) as usize;
                for (fi, &fname) in active_fields.iter().enumerate() {
                    if fname.len() == klen && src.get(koff..koff + klen) == Some(fname) {
                        found[fi] = (p + 1) as u32;
                    }
                }
            } else {
                let kb = tv.key_bytes(kn, &mut key_buf);
                for (fi, &fname) in active_fields.iter().enumerate() {
                    if kb == fname {
                        found[fi] = (p + 1) as u32;
                    }
                }
            }
            p = tape_next_sibling(nodes, p + 1);
        }

        for r in &rules {
            let vi = found[r.cond_field];
            if vi == 0 {
                return false;
            }
            let vn = nodes[vi as usize];
            let pass = match r.rhs {
                FastRhs::Int(rhs) => {
                    if vn.kind() != Some(NK::Number)
                        || (vn.flags() & node_flags::INT_FAST) == 0
                        || (vn.flags() & node_flags::HAS_FRAC_OR_EXP) != 0
                    {
                        return false;
                    }
                    let Some(raw) = tv.raw_bytes(vn) else {
                        return false;
                    };
                    let Some(lhs) = parse_fast_i64(raw) else {
                        return false;
                    };
                    match r.op {
                        b'<' => lhs < rhs,
                        b'L' => lhs <= rhs,
                        b'>' => lhs > rhs,
                        b'G' => lhs >= rhs,
                        b'=' => lhs == rhs,
                        b'!' => lhs != rhs,
                        _ => return false,
                    }
                }
                FastRhs::Str(rhs) => {
                    if vn.kind() != Some(NK::String) {
                        return false;
                    }
                    let eq =
                        if (vn.flags() & (node_flags::NEEDS_DECODE | node_flags::IN_ARENA)) == 0 {
                            let vlen = vn.n() as usize;
                            if vlen != rhs.len() {
                                false
                            } else {
                                let voff = (vn.lo() & SPAN_OFFSET_MASK) as usize;
                                src.get(voff..voff + vlen) == Some(rhs)
                            }
                        } else {
                            tv.key_bytes(vn, &mut val_buf) == rhs
                        };
                    if r.op == b'=' { eq } else { !eq }
                }
                FastRhs::Bool(rhs) => {
                    let lhs = match vn.kind() {
                        Some(NK::True) => true,
                        Some(NK::False) => false,
                        _ => return false,
                    };
                    if r.op == b'=' { lhs == rhs } else { lhs != rhs }
                }
            };
            if !pass {
                let loc_nidx = match r.on_field {
                    None => cur as u32,
                    Some(fi) => {
                        let oi = found[fi];
                        if oi == 0 {
                            return false;
                        }
                        oi
                    }
                };
                let mut msg = String::with_capacity(32);
                for part in &r.msg {
                    match part {
                        FastMsgPart::Lit(s) => msg.push_str(s),
                        FastMsgPart::Field(fi) => {
                            let mvi = found[*fi];
                            if mvi == 0 {
                                return false;
                            }
                            let mvn = nodes[mvi as usize];
                            match mvn.kind() {
                                Some(NK::Number)
                                    if (mvn.flags() & node_flags::INT_FAST) != 0
                                        && (mvn.flags() & node_flags::HAS_FRAC_OR_EXP) == 0 =>
                                {
                                    let Some(raw) = tv.raw_bytes(mvn) else {
                                        return false;
                                    };
                                    if raw == b"-0" {
                                        return false;
                                    }
                                    let Ok(s) = core::str::from_utf8(raw) else {
                                        return false;
                                    };
                                    msg.push_str(s);
                                }
                                Some(NK::String)
                                    if (mvn.flags() & node_flags::NEEDS_DECODE) == 0 =>
                                {
                                    let Some(raw) = tv.raw_bytes(mvn) else {
                                        return false;
                                    };
                                    let Ok(s) = core::str::from_utf8(raw) else {
                                        return false;
                                    };
                                    msg.push_str(s);
                                }
                                Some(NK::True) => msg.push_str("true"),
                                Some(NK::False) => msg.push_str("false"),
                                Some(NK::Null) => msg.push_str("null"),
                                _ => return false,
                            }
                        }
                    }
                }
                let Some(loc) = tree_node_loc_parts(VH::from_tree_node(tid, loc_nidx), st, hooks)
                else {
                    return false;
                };
                pending.push(PendingFinding {
                    is_warn: r.is_warn,
                    msg,
                    loc,
                });
            }
        }
        cur = obj_end;
    }

    if let Some(host) = hooks.sq_host.as_deref_mut() {
        for pf in pending {
            let (off, len, line, col) = pf.loc;
            let _ = host.record_finding(
                pf.is_warn,
                &pf.msg,
                Some((off, len, Some(line), Some(col))),
                None,
                None,
            );
        }
    }
    true
}
