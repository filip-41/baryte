//! Complete jq 1.8.2 value operations, path/slice/fact engines, formatters (`@text`..`@base32d`),
//! linear-time regex (`_match_impl`), and native builtins (`no_std + alloc`, zero `unsafe`).

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt::Write as _;

use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD as B64_STD, URL_SAFE_NO_PAD as B64_URL};
use base64::engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig};

#[cfg(feature = "engine-peg")]
use crate::engine::auto::regex::{RegexCache, RegexOptions, RegexScratch};
use crate::engine::eval_ops::decimal_to_f64;
use crate::engine::stdlib::{
    bytes_to_hex, civil_from_days, hex_decode_bytes, html_escape_str, md5_bytes, sha256_bytes,
    url_decode_bytes, url_encode_bytes,
};
use crate::host::CancelToken;
use crate::ir::{JqBinOp, JqFormatKind};
use crate::model::columnar::{ScalarValue, TimeUnit, VariantRef, decode_variant_framed};
use crate::model::facts::{FactKind, NamespaceTable};
use crate::model::{Node, NodeKind, TreeTape, node_flags};

use super::exec::{cmp_values_jq, tree_field_lookup, try_add_numbers, unbox_primitive};
use super::jq_math::{abs_exact, handle_as_f64, try_eval_math_builtin};
use super::jq_time::{
    eval_fromrfc3339, eval_gmtime, eval_mktime, eval_strftime, eval_strptime, eval_torfc3339,
};
use super::store::{
    MAX_JSON_DEPTH, VmStore, decode_tree_scalar_inline, tape_key_bytes, tape_next_sibling,
};
use super::value::{ArenaSlotKind, BigIntVal, ValueHandle, ValueTag};

const MAX_GENERATED_STR_BYTES: usize = 16 * 1024 * 1024;
const MAX_BUILTIN_WORK: usize = 4_000_000;
const MAX_FLATTEN_ELEMS: usize = 1_000_000;

const B64_JQ_DECODE: GeneralPurpose = GeneralPurpose::new(
    &base64::alphabet::STANDARD,
    GeneralPurposeConfig::new()
        .with_decode_padding_mode(DecodePaddingMode::Indifferent)
        .with_decode_allow_trailing_bits(true),
);

#[inline]
fn arena_kind<'a>(h: ValueHandle, store: &'a VmStore<'_>) -> Option<&'a ArenaSlotKind> {
    Some(&store.arena.slot(h.arena_slot()?)?.kind)
}

#[inline]
pub(super) fn err_val(h: ValueHandle, store: &VmStore<'_>, tail: &str) -> String {
    let (ty, short) = (type_name_of(h, store), format_json_short(h, store));
    if tail.is_empty() {
        alloc::format!("{ty} ({short})")
    } else {
        alloc::format!("{ty} ({short}) {tail}")
    }
}

#[inline]
fn err_bin(a: ValueHandle, b: ValueHandle, store: &VmStore<'_>, tail: &str) -> String {
    alloc::format!(
        "{} and {} {tail}",
        err_val(a, store, ""),
        err_val(b, store, "")
    )
}

#[inline]
fn check_work(
    work: &mut usize,
    limit: usize,
    cancel: Option<&dyn CancelToken>,
    msg: &'static str,
) -> Result<(), String> {
    *work = work.saturating_add(1);
    if *work > limit {
        return Err(String::from(msg));
    }
    if (*work & 255) == 0 && cancel.is_some_and(CancelToken::is_cancelled) {
        return Err(String::from("cancelled"));
    }
    Ok(())
}

/// Returns the jq `type` name of `h`.
#[must_use]
pub fn type_name_of(h: ValueHandle, store: &VmStore<'_>) -> &'static str {
    match h.tag() {
        ValueTag::Null | ValueTag::Absent => "null",
        ValueTag::Bool => "boolean",
        ValueTag::Int
        | ValueTag::UInt
        | ValueTag::Float
        | ValueTag::Decimal64
        | ValueTag::ArenaDecimal128
        | ValueTag::ArenaBigInt => "number",
        ValueTag::StrInline | ValueTag::StrSpan | ValueTag::Date32 | ValueTag::Timestamp64 => {
            "string"
        }
        ValueTag::BytesInline | ValueTag::BytesSpan => "bytes",
        ValueTag::ArenaArr => "array",
        ValueTag::ArenaObj => "object",
        ValueTag::TreeNode => h
            .as_tree_node()
            .and_then(|(tid, nidx)| store.tape(tid)?.nodes().get(nidx as usize)?.kind())
            .map_or("null", |k| match k {
                NodeKind::Null => "null",
                NodeKind::False | NodeKind::True => "boolean",
                NodeKind::Int
                | NodeKind::Uint
                | NodeKind::Float
                | NodeKind::Number
                | NodeKind::Decimal64 => "number",
                NodeKind::Bytes => "bytes",
                NodeKind::Array => "array",
                NodeKind::Object => "object",
                _ => "string",
            }),
        ValueTag::VariantRef => decode_variant_framed(store.str_bytes(&h))
            .and_then(|(m, v)| VariantRef::decode(m, v))
            .map_or("null", |v| match v {
                VariantRef::Null => "null",
                VariantRef::Bool(_) => "boolean",
                VariantRef::Binary(_) => "bytes",
                VariantRef::Array(_) => "array",
                VariantRef::Object(_) => "object",
                VariantRef::Str(_) | VariantRef::Date32(_) | VariantRef::Timestamp64 { .. } => {
                    "string"
                }
                _ => "number",
            }),
    }
}

/// Returns `true` if `h` is jq-truthy (anything other than `false`, `null`, or `absent`).
#[inline]
#[must_use]
pub fn is_truthy(h: ValueHandle, store: &VmStore<'_>) -> bool {
    match h.tag() {
        ValueTag::Null | ValueTag::Absent => false,
        ValueTag::Bool => h.as_bool().unwrap_or(false),
        ValueTag::TreeNode => h
            .as_tree_node()
            .and_then(|(tid, nidx)| store.tape(tid)?.nodes().get(nidx as usize)?.kind())
            .is_some_and(|k| !matches!(k, NodeKind::Null | NodeKind::False)),
        _ => true,
    }
}

#[inline]
pub(super) fn array_elements(h: ValueHandle, store: &VmStore<'_>) -> Option<Vec<ValueHandle>> {
    match arena_kind(h, store)? {
        ArenaSlotKind::Array(v) => Some(v.clone()),
        _ => None,
    }
}

/// Promotes any `TreeNode` or `VariantRef` container into owned `ValueArena` storage iteratively.
pub(super) fn promote_container(
    h: ValueHandle,
    store: &mut VmStore<'_>,
) -> Result<ValueHandle, String> {
    let h = unbox_primitive(h, store);
    match h.tag() {
        ValueTag::TreeNode => store.promote_tree_node_owned(h).map_err(String::from),
        ValueTag::VariantRef => promote_variant_owned(h, store),
        _ => Ok(h),
    }
}

fn promote_variant_owned(h: ValueHandle, store: &mut VmStore<'_>) -> Result<ValueHandle, String> {
    let bytes = store.str_bytes(&h).to_vec();
    let Some((meta, val)) = decode_variant_framed(&bytes) else {
        return Ok(ValueHandle::NULL);
    };
    let Some(root) = VariantRef::decode(meta, val) else {
        return Ok(ValueHandle::NULL);
    };
    enum Frame<'a> {
        Arr(
            crate::model::columnar::VariantArrayRef<'a>,
            usize,
            Vec<ValueHandle>,
        ),
        Obj(
            crate::model::columnar::VariantObjectRef<'a>,
            usize,
            Vec<(ValueHandle, ValueHandle)>,
            Option<ValueHandle>,
        ),
    }
    fn make_frame<'a>(v: VariantRef<'a>) -> Frame<'a> {
        match v {
            VariantRef::Array(a) => Frame::Arr(a, 0, Vec::with_capacity(a.len())),
            VariantRef::Object(o) => Frame::Obj(o, 0, Vec::with_capacity(o.len()), None),
            _ => unreachable!(),
        }
    }
    let leaf = |v: VariantRef<'_>, st: &mut VmStore<'_>| {
        VmStore::decode_inline_variant_prim(v).or_else(|| match v {
            VariantRef::Decimal16 { value, scale } => Some(st.alloc_decimal128(value, 38, scale)),
            VariantRef::Str(s) => Some(st.alloc_owned_str(s)),
            VariantRef::Binary(b) => Some(st.alloc_owned_bytes(b)),
            VariantRef::Array(_) | VariantRef::Object(_) => None,
            _ => Some(ValueHandle::NULL),
        })
    };
    if let Some(h) = leaf(root, store) {
        return Ok(h);
    }
    let mut stack = vec![make_frame(root)];
    loop {
        let next = match stack.last_mut().unwrap() {
            Frame::Arr(a, i, _) if *i < a.len() => {
                *i += 1;
                Some(a.get(*i - 1).unwrap_or(VariantRef::Null))
            }
            Frame::Obj(o, i, _, pk) if *i < o.len() => {
                *i += 1;
                o.get_at(*i - 1).map(|(k, v)| {
                    *pk = Some(store.alloc_owned_str(k));
                    v
                })
            }
            _ => None,
        };
        let produced = if let Some(child) = next {
            if let Some(h) = leaf(child, store) {
                h
            } else {
                if stack.len() >= MAX_JSON_DEPTH {
                    return Err(String::from("Exceeds the depth limit"));
                }
                stack.push(make_frame(child));
                continue;
            }
        } else {
            let h = match stack.pop().unwrap() {
                Frame::Arr(_, _, es) => store.alloc_array(es),
                Frame::Obj(_, _, es, _) => store.alloc_object(es),
            };
            if stack.is_empty() {
                return Ok(h);
            }
            h
        };
        match stack.last_mut().unwrap() {
            Frame::Arr(_, _, es) => es.push(produced),
            Frame::Obj(_, _, es, pk) => es.push((pk.take().unwrap(), produced)),
        }
    }
}

/// Converts a [`ValueHandle`] to canonical jq JSON text (iterative, stack-safe up to 10,000 depth).
pub fn handle_to_json(h: ValueHandle, store: &VmStore<'_>) -> String {
    let mut out = String::new();
    let _ = write_handle_json_checked(h, store, &mut out, usize::MAX, usize::MAX, None);
    out
}

pub(super) fn format_json_short(h: ValueHandle, store: &VmStore<'_>) -> String {
    let mut s = String::with_capacity(48);
    let trunc = write_handle_json_checked(h, store, &mut s, 64, 256, None).is_err();
    if !trunc && s.len() <= 28 {
        return s;
    }
    fn trim_boundary(text: &str, max: usize) -> &str {
        let mut e = max.min(text.len());
        while e > 0 && !text.is_char_boundary(e) {
            e -= 1;
        }
        &text[..e]
    }
    if let Some(rest) = s.strip_prefix('"') {
        let inner = rest.strip_suffix('"').unwrap_or(rest);
        return if !trunc && inner.len() <= 26 {
            s
        } else {
            alloc::format!("\"{}...\"", trim_boundary(inner, 24))
        };
    }
    let close = match s.as_bytes().first() {
        Some(b'{') => "}",
        Some(b'[') => "]",
        _ => "",
    };
    alloc::format!("{}...{close}", trim_boundary(&s, 25))
}

fn write_json_str(s: &[u8], out: &mut String) {
    out.push('"');
    let text = core::str::from_utf8(s).unwrap_or("");
    let b = text.as_bytes();
    let (mut start, mut i) = (0usize, 0usize);
    while i < b.len() {
        let c = b[i];
        if (0x20..0x7f).contains(&c) && c != b'"' && c != b'\\' {
            i += 1;
            continue;
        }
        if c >= 0x80 {
            i += text[i..].chars().next().unwrap().len_utf8();
            continue;
        }
        if start < i {
            out.push_str(&text[start..i]);
        }
        match c {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            0x08 => out.push_str("\\b"),
            0x0c => out.push_str("\\f"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            _ => {
                let _ = write!(out, "\\u{c:04x}");
            }
        }
        i += 1;
        start = i;
    }
    if start < b.len() {
        out.push_str(&text[start..]);
    }
    out.push('"');
}

fn write_f64_json(f: f64, out: &mut String) {
    if !f.is_finite() {
        out.push_str("null");
        return;
    }
    if f == 0.0 {
        out.push('0');
        return;
    }
    let abs = libm::fabs(f);
    if libm::trunc(f) == f && abs < 9_007_199_254_740_992.0 {
        let _ = write!(out, "{}", f as i64);
        return;
    }
    if !(1e-4..1e21).contains(&abs)
        && let Some((mant, exp)) = alloc::format!("{f:e}").split_once('e')
    {
        out.push_str(mant);
        out.push('e');
        if !exp.starts_with('-') {
            out.push('+');
        }
        out.push_str(exp);
        return;
    }
    let _ = write!(out, "{f}");
}

fn write_scalar_handle_json(
    h: ValueHandle,
    store: &VmStore<'_>,
    out: &mut String,
) -> Result<(), String> {
    match h.tag() {
        ValueTag::Null | ValueTag::Absent => out.push_str("null"),
        ValueTag::Bool => out.push_str(if h.as_bool().unwrap_or(false) {
            "true"
        } else {
            "false"
        }),
        ValueTag::Int => {
            let _ = write!(out, "{}", h.as_i64().unwrap_or(0));
        }
        ValueTag::UInt => {
            let _ = write!(out, "{}", h.as_u64().unwrap_or(0));
        }
        ValueTag::Float => write_f64_json(h.as_f64().unwrap_or(0.0), out),
        ValueTag::Decimal64 => {
            let (v, _, s) = h.as_decimal64().unwrap_or((0, 18, 0));
            write_f64_json(decimal_to_f64(i128::from(v), s), out);
        }
        ValueTag::StrInline | ValueTag::StrSpan => write_json_str(store.str_bytes(&h), out),
        ValueTag::BytesInline | ValueTag::BytesSpan => {
            write_json_str(B64_STD.encode(store.str_bytes(&h)).as_bytes(), out);
        }
        ValueTag::ArenaBigInt => match arena_kind(h, store) {
            Some(ArenaSlotKind::BigInt(bi)) => {
                out.push_str(&bi.try_to_decimal_string().map_err(String::from)?);
            }
            _ => out.push('0'),
        },
        ValueTag::ArenaDecimal128 => match arena_kind(h, store) {
            Some(&ArenaSlotKind::Decimal128 { value, scale, .. }) => {
                write_f64_json(decimal_to_f64(value, scale), out);
            }
            _ => out.push('0'),
        },
        ValueTag::Date32 => {
            let (y, m, d) = civil_from_days(h.as_date32().unwrap_or(0));
            let _ = write!(out, "\"{y:04}-{m:02}-{d:02}\"");
        }
        ValueTag::Timestamp64 => {
            let (t, _, _) = h.as_timestamp64().unwrap_or((0, 0, TimeUnit::Microsecond));
            let _ = write!(out, "{t}");
        }
        _ => out.push_str("null"),
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum NodeRef<'a> {
    Handle(ValueHandle),
    Tree(&'a TreeTape<'a>, usize),
    Variant(VariantRef<'a>),
}

#[derive(Clone, Copy)]
enum NodeKey<'a> {
    Handle(ValueHandle),
    Bytes(&'a [u8]),
    Tree(&'a TreeTape<'a>, usize),
}

impl<'a> NodeKey<'a> {
    #[inline]
    fn as_bytes<'b>(&'b self, store: &'b VmStore<'_>, tmp: &'b mut Vec<u8>) -> &'b [u8]
    where
        'a: 'b,
    {
        match self {
            Self::Handle(k) => store.str_bytes(k),
            Self::Bytes(b) => b,
            Self::Tree(tape, idx) => tape_key_bytes(tape, tape.nodes()[*idx], tmp),
        }
    }
}

enum UnpackedNode<'a> {
    Scalar(ValueHandle),
    TreeNum(&'a str, bool),
    Bytes(&'a [u8]),
    Str(NodeKey<'a>),
    Decimal16(i128, i8),
    Array(Vec<NodeRef<'a>>),
    Object(Vec<(NodeKey<'a>, NodeRef<'a>)>),
}

fn unpack_node<'a>(mut node: NodeRef<'a>, store: &'a VmStore<'_>) -> UnpackedNode<'a> {
    loop {
        match node {
            NodeRef::Handle(h) => match h.tag() {
                ValueTag::ArenaArr => {
                    let es = match arena_kind(h, store) {
                        Some(ArenaSlotKind::Array(v)) => {
                            v.iter().map(|&e| NodeRef::Handle(e)).collect()
                        }
                        _ => Vec::new(),
                    };
                    return UnpackedNode::Array(es);
                }
                ValueTag::ArenaObj => {
                    let es = match arena_kind(h, store) {
                        Some(ArenaSlotKind::Object(o)) => o
                            .entries
                            .iter()
                            .map(|&(k, v)| (NodeKey::Handle(k), NodeRef::Handle(v)))
                            .collect(),
                        _ => Vec::new(),
                    };
                    return UnpackedNode::Object(es);
                }
                ValueTag::TreeNode => {
                    if let Some((tid, nidx)) = h.as_tree_node()
                        && let Some(tape) = store.tape(tid)
                    {
                        node = NodeRef::Tree(tape, nidx as usize);
                        continue;
                    }
                    return UnpackedNode::Scalar(ValueHandle::NULL);
                }
                ValueTag::VariantRef => {
                    if let Some((b, o, l)) = h.as_span()
                        && let Some(bytes) = store.get_span(b, o, l)
                        && let Some((m, v)) = decode_variant_framed(bytes)
                        && let Some(vref) = VariantRef::decode(m, v)
                    {
                        node = NodeRef::Variant(vref);
                        continue;
                    }
                    return UnpackedNode::Scalar(ValueHandle::NULL);
                }
                _ => return UnpackedNode::Scalar(h),
            },
            NodeRef::Tree(tape, idx) => {
                let nodes = tape.nodes();
                let Some(&n) = nodes.get(idx) else {
                    return UnpackedNode::Scalar(ValueHandle::NULL);
                };
                if n.kind() != Some(NodeKind::Number)
                    && let Some(h) = decode_tree_scalar_inline(tape, n)
                {
                    return UnpackedNode::Scalar(h);
                }
                let end = idx.saturating_add(n.n() as usize).min(nodes.len());
                return match n.kind() {
                    Some(NodeKind::Number) => UnpackedNode::TreeNum(
                        core::str::from_utf8(tape.raw_bytes(n).unwrap_or(b"0")).unwrap_or("0"),
                        (n.flags() & node_flags::HAS_FRAC_OR_EXP) != 0,
                    ),
                    Some(NodeKind::Bytes) => UnpackedNode::Bytes(tape.raw_bytes(n).unwrap_or(&[])),
                    Some(NodeKind::Array) => {
                        let (mut cur, mut kids) = (idx + 1, Vec::new());
                        while cur < end {
                            kids.push(NodeRef::Tree(tape, cur));
                            cur = tape_next_sibling(nodes, cur);
                        }
                        UnpackedNode::Array(kids)
                    }
                    Some(NodeKind::Object) => {
                        let (mut cur, mut pairs) = (idx + 1, Vec::new());
                        while cur + 1 < end {
                            pairs.push((NodeKey::Tree(tape, cur), NodeRef::Tree(tape, cur + 1)));
                            cur = tape_next_sibling(nodes, cur + 1);
                        }
                        UnpackedNode::Object(pairs)
                    }
                    _ => UnpackedNode::Str(NodeKey::Tree(tape, idx)),
                };
            }
            NodeRef::Variant(vref) => {
                if let Some(h) = VmStore::decode_inline_variant_prim(vref) {
                    return UnpackedNode::Scalar(h);
                }
                return match vref {
                    VariantRef::Decimal16 { value, scale } => UnpackedNode::Decimal16(value, scale),
                    VariantRef::Str(s) => UnpackedNode::Str(NodeKey::Bytes(s)),
                    VariantRef::Binary(b) => UnpackedNode::Bytes(b),
                    VariantRef::Array(a) => UnpackedNode::Array(
                        (0..a.len())
                            .map(|i| NodeRef::Variant(a.get(i).unwrap_or(VariantRef::Null)))
                            .collect(),
                    ),
                    VariantRef::Object(o) => UnpackedNode::Object(
                        (0..o.len())
                            .filter_map(|i| {
                                o.get_at(i)
                                    .map(|(k, v)| (NodeKey::Bytes(k), NodeRef::Variant(v)))
                            })
                            .collect(),
                    ),
                    _ => UnpackedNode::Scalar(ValueHandle::NULL),
                };
            }
        }
    }
}

/// Unified iterative JSON serializer handling `ValueHandle`, `TreeNode`, and `VariantRef`.
fn write_handle_json_checked(
    root: ValueHandle,
    store: &VmStore<'_>,
    out: &mut String,
    max_out_bytes: usize,
    work_limit: usize,
    cancel: Option<&dyn CancelToken>,
) -> Result<(), String> {
    enum Frame<'a> {
        Val(NodeRef<'a>, usize),
        Char(char),
        Key(NodeKey<'a>),
    }
    let mut stack: Vec<Frame<'_>> = vec![Frame::Val(NodeRef::Handle(root), 0)];
    let (mut work, mut tmp) = (0usize, Vec::new());

    while let Some(frame) = stack.pop() {
        check_work(&mut work, work_limit, cancel, "tojson work budget exceeded")?;
        if out.len() > max_out_bytes {
            return Err(String::from("tojson output exceeds memory limit"));
        }
        match frame {
            Frame::Char(c) => out.push(c),
            Frame::Key(k) => {
                write_json_str(k.as_bytes(store, &mut tmp), out);
                out.push(':');
            }
            Frame::Val(node, depth) => {
                if depth > MAX_JSON_DEPTH {
                    out.push_str("\"<skipped: too deep>\"");
                    continue;
                }
                match unpack_node(node, store) {
                    UnpackedNode::Scalar(h) => write_scalar_handle_json(h, store, out)?,
                    UnpackedNode::TreeNum(s, has_fe) => {
                        if !has_fe {
                            out.push_str(s);
                        } else if let Ok(f) = s.parse::<f64>() {
                            write_f64_json(f, out);
                        } else {
                            out.push_str("null");
                        }
                    }
                    UnpackedNode::Bytes(b) => write_json_str(B64_STD.encode(b).as_bytes(), out),
                    UnpackedNode::Str(k) => write_json_str(k.as_bytes(store, &mut tmp), out),
                    UnpackedNode::Decimal16(v, s) => write_f64_json(decimal_to_f64(v, s), out),
                    UnpackedNode::Array(kids) => {
                        out.push('[');
                        stack.push(Frame::Char(']'));
                        for (i, c) in kids.into_iter().enumerate().rev() {
                            stack.push(Frame::Val(c, depth + 1));
                            if i > 0 {
                                stack.push(Frame::Char(','));
                            }
                        }
                    }
                    UnpackedNode::Object(pairs) => {
                        out.push('{');
                        stack.push(Frame::Char('}'));
                        for (i, (k, v)) in pairs.into_iter().enumerate().rev() {
                            stack.push(Frame::Val(v, depth + 1));
                            stack.push(Frame::Key(k));
                            if i > 0 {
                                stack.push(Frame::Char(','));
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn scalar_from_leaf_handle(h: ValueHandle, store: &VmStore<'_>) -> ScalarValue {
    match h.tag() {
        ValueTag::Null | ValueTag::Absent => ScalarValue::Null,
        ValueTag::Bool => ScalarValue::Bool(h.as_bool().unwrap_or(false)),
        ValueTag::Int => ScalarValue::Int64(h.as_i64().unwrap_or(0)),
        ValueTag::UInt => ScalarValue::UInt64(h.as_u64().unwrap_or(0)),
        ValueTag::Float => ScalarValue::Float64(h.as_f64().unwrap_or(0.0)),
        ValueTag::Date32 => ScalarValue::Date32(h.as_date32().unwrap_or(0)),
        ValueTag::Timestamp64 => {
            let (ticks, tz_id, unit) = h.as_timestamp64().unwrap_or((0, 0, TimeUnit::Microsecond));
            ScalarValue::Timestamp64 { ticks, tz_id, unit }
        }
        ValueTag::Decimal64 => {
            let (v, precision, scale) = h.as_decimal64().unwrap_or((0, 18, 0));
            ScalarValue::Decimal128 {
                value: i128::from(v),
                precision,
                scale,
            }
        }
        ValueTag::StrInline | ValueTag::StrSpan => {
            ScalarValue::Utf8(String::from_utf8_lossy(store.str_bytes(&h)).into_owned())
        }
        ValueTag::BytesInline | ValueTag::BytesSpan => {
            ScalarValue::Binary(store.str_bytes(&h).to_vec())
        }
        ValueTag::ArenaBigInt => match arena_kind(h, store) {
            Some(ArenaSlotKind::BigInt(bi)) => bi
                .to_i128()
                .map_or_else(|| ScalarValue::Float64(bi.to_f64()), ScalarValue::Int128),
            _ => ScalarValue::Int64(0),
        },
        ValueTag::ArenaDecimal128 => match arena_kind(h, store) {
            Some(&ArenaSlotKind::Decimal128 {
                value,
                precision,
                scale,
            }) => ScalarValue::Decimal128 {
                value,
                precision,
                scale,
            },
            _ => ScalarValue::Int64(0),
        },
        _ => ScalarValue::Null,
    }
}

/// Converts a [`ValueHandle`] into an owned [`ScalarValue`] iteratively (stack-safe to `MAX_JSON_DEPTH`).
#[must_use]
pub fn handle_to_scalar(root: ValueHandle, store: &VmStore<'_>) -> ScalarValue {
    enum Frame<'a> {
        List(Vec<NodeRef<'a>>, Vec<ScalarValue>),
        Struct(
            Vec<(alloc::boxed::Box<str>, NodeRef<'a>)>,
            Vec<(alloc::boxed::Box<str>, ScalarValue)>,
            Option<alloc::boxed::Box<str>>,
        ),
    }
    let (mut stack, mut cur, mut tmp): (Vec<Frame<'_>>, _, Vec<u8>) =
        (Vec::new(), NodeRef::Handle(root), Vec::new());

    loop {
        let leaf = if stack.len() >= MAX_JSON_DEPTH {
            Some(ScalarValue::Null)
        } else {
            match unpack_node(cur, store) {
                UnpackedNode::Scalar(h) => Some(scalar_from_leaf_handle(h, store)),
                UnpackedNode::Bytes(b) => Some(ScalarValue::Binary(b.to_vec())),
                UnpackedNode::Str(k) => Some(ScalarValue::Utf8(
                    String::from_utf8_lossy(k.as_bytes(store, &mut tmp)).into_owned(),
                )),
                UnpackedNode::Decimal16(value, scale) => Some(ScalarValue::Decimal128 {
                    value,
                    precision: 38,
                    scale,
                }),
                UnpackedNode::TreeNum(s, has_fe) => Some(if !has_fe {
                    s.parse::<i64>()
                        .map(ScalarValue::Int64)
                        .or_else(|_| s.parse::<i128>().map(ScalarValue::Int128))
                        .unwrap_or_else(|_| ScalarValue::Float64(s.parse().unwrap_or(0.0)))
                } else {
                    ScalarValue::Float64(s.parse().unwrap_or(0.0))
                }),
                UnpackedNode::Array(mut kids) => {
                    kids.reverse();
                    stack.push(Frame::List(kids, Vec::new()));
                    None
                }
                UnpackedNode::Object(pairs) => {
                    let p = pairs
                        .into_iter()
                        .rev()
                        .map(|(k, v)| {
                            (
                                String::from_utf8_lossy(k.as_bytes(store, &mut tmp))
                                    .into_owned()
                                    .into_boxed_str(),
                                v,
                            )
                        })
                        .collect();
                    stack.push(Frame::Struct(p, Vec::new(), None));
                    None
                }
            }
        };

        let mut produced = leaf;
        loop {
            if let Some(val) = produced.take() {
                match stack.last_mut() {
                    None => return val,
                    Some(Frame::List(_, elems)) => elems.push(val),
                    Some(Frame::Struct(_, fields, ck)) => fields.push((ck.take().unwrap(), val)),
                }
            }
            match stack.last_mut() {
                None => return ScalarValue::Null,
                Some(Frame::List(pending, _)) => {
                    if let Some(next) = pending.pop() {
                        cur = next;
                        break;
                    }
                    let Frame::List(_, elems) = stack.pop().unwrap() else {
                        unreachable!()
                    };
                    produced = Some(ScalarValue::List(elems));
                }
                Some(Frame::Struct(pending, _, ck)) => {
                    if let Some((k, next)) = pending.pop() {
                        *ck = Some(k);
                        cur = next;
                        break;
                    }
                    let Frame::Struct(_, fields, _) = stack.pop().unwrap() else {
                        unreachable!()
                    };
                    produced = Some(ScalarValue::Struct(fields));
                }
            }
        }
    }
}

#[inline]
pub(super) fn cmp_jq_checked(
    a: ValueHandle,
    b: ValueHandle,
    store: &VmStore<'_>,
    cancel: Option<&dyn CancelToken>,
) -> Result<Ordering, String> {
    cmp_values_jq(a, b, store, MAX_JSON_DEPTH, false, MAX_BUILTIN_WORK, cancel)
        .map(|o| o.unwrap_or(Ordering::Equal))
        .map_err(String::from)
}

#[inline]
pub(super) fn jq_equal_checked(
    a: ValueHandle,
    b: ValueHandle,
    store: &VmStore<'_>,
    cancel: Option<&dyn CancelToken>,
) -> Result<bool, String> {
    cmp_values_jq(a, b, store, MAX_JSON_DEPTH, true, MAX_BUILTIN_WORK, cancel)
        .map(|o| o == Some(Ordering::Equal))
        .map_err(String::from)
}

/// Exact jq `==` equality (`NaN != NaN`, `-0.0 == 0`, `bytes != string`).
pub fn jq_equal(a: ValueHandle, b: ValueHandle, store: &VmStore<'_>) -> bool {
    jq_equal_checked(a, b, store, None).unwrap_or(false)
}

fn to_exact_bigint(h: ValueHandle, store: &VmStore<'_>) -> Option<BigIntVal> {
    match h.tag() {
        ValueTag::Int => Some(BigIntVal::from_i128(i128::from(h.as_i64()?))),
        ValueTag::UInt => Some(BigIntVal::from_i128(i128::from(h.as_u64()?))),
        ValueTag::ArenaBigInt => match arena_kind(h, store)? {
            ArenaSlotKind::BigInt(bi) => Some(bi.clone()),
            _ => None,
        },
        _ => None,
    }
}

#[inline]
fn bigint_to_handle(bi: BigIntVal, store: &mut VmStore<'_>) -> ValueHandle {
    bi.to_i64()
        .map_or_else(|| store.alloc_bigint(bi), ValueHandle::from_i64)
}

/// Evaluates all jq binary operators (`+ - * / % == != < <= > >=`).
pub(super) fn eval_jq_binop(
    op: JqBinOp,
    lhs: ValueHandle,
    rhs: ValueHandle,
    store: &mut VmStore<'_>,
    cancel: Option<&dyn CancelToken>,
) -> Result<ValueHandle, String> {
    let (lhs, rhs) = (unbox_primitive(lhs, store), unbox_primitive(rhs, store));
    match op {
        JqBinOp::Eq | JqBinOp::Ne => {
            let eq = jq_equal_checked(lhs, rhs, store, cancel)?;
            Ok(ValueHandle::from_bool(if op == JqBinOp::Eq {
                eq
            } else {
                !eq
            }))
        }
        JqBinOp::Lt | JqBinOp::Le | JqBinOp::Gt | JqBinOp::Ge => {
            let o = cmp_jq_checked(lhs, rhs, store, cancel)?;
            Ok(ValueHandle::from_bool(match op {
                JqBinOp::Lt => o == Ordering::Less,
                JqBinOp::Le => o != Ordering::Greater,
                JqBinOp::Gt => o == Ordering::Greater,
                _ => o != Ordering::Less,
            }))
        }
        JqBinOp::Add => eval_jq_add(lhs, rhs, store),
        JqBinOp::Sub => eval_jq_sub(lhs, rhs, store, cancel),
        JqBinOp::Mul => eval_jq_mul(lhs, rhs, store, cancel),
        JqBinOp::Div => eval_jq_div(lhs, rhs, store),
        JqBinOp::Mod => eval_jq_mod(lhs, rhs, store),
    }
}

pub(super) fn eval_jq_neg(v: ValueHandle, store: &mut VmStore<'_>) -> Result<ValueHandle, String> {
    let v = unbox_primitive(v, store);
    match v.tag() {
        ValueTag::Int => {
            let n = v.as_i64().unwrap();
            Ok(n.checked_neg().map_or_else(
                || store.alloc_bigint(BigIntVal::from_i128(-i128::from(n))),
                ValueHandle::from_i64,
            ))
        }
        ValueTag::UInt => Ok(bigint_to_handle(
            BigIntVal::from_i128(-i128::from(v.as_u64().unwrap())),
            store,
        )),
        ValueTag::Float => Ok(ValueHandle::from_f64(-v.as_f64().unwrap())),
        ValueTag::ArenaBigInt => Ok(bigint_to_handle(
            to_exact_bigint(v, store).unwrap().negate(),
            store,
        )),
        _ => Err(err_val(v, store, "cannot be negated")),
    }
}

fn eval_jq_add(
    lhs: ValueHandle,
    rhs: ValueHandle,
    store: &mut VmStore<'_>,
) -> Result<ValueHandle, String> {
    if matches!(lhs.tag(), ValueTag::Null | ValueTag::Absent) {
        return Ok(if rhs.tag() == ValueTag::Absent {
            ValueHandle::NULL
        } else {
            rhs
        });
    }
    if matches!(rhs.tag(), ValueTag::Null | ValueTag::Absent) {
        return Ok(lhs);
    }
    if let Some(num) = try_add_numbers(lhs, rhs, store, true)
        .map_err(|_| String::from("BigInt exceeds maximum precision limit"))?
    {
        return Ok(num);
    }
    if matches!(lhs.tag(), ValueTag::StrInline | ValueTag::StrSpan)
        && matches!(rhs.tag(), ValueTag::StrInline | ValueTag::StrSpan)
    {
        if store
            .str_bytes(&lhs)
            .len()
            .saturating_add(store.str_bytes(&rhs).len())
            > MAX_GENERATED_STR_BYTES
        {
            return Err(String::from("string concatenation exceeds memory limit"));
        }
        return Ok(store.concat_str_handles(lhs, rhs));
    }
    if matches!(lhs.tag(), ValueTag::BytesInline | ValueTag::BytesSpan)
        && matches!(rhs.tag(), ValueTag::BytesInline | ValueTag::BytesSpan)
    {
        let (a, b) = (store.str_bytes(&lhs), store.str_bytes(&rhs));
        if a.len().saturating_add(b.len()) > MAX_GENERATED_STR_BYTES {
            return Err(String::from("bytes concatenation exceeds memory limit"));
        }
        let mut out = Vec::with_capacity(a.len() + b.len());
        out.extend_from_slice(a);
        out.extend_from_slice(b);
        return Ok(store.alloc_owned_bytes(&out));
    }
    let (lp, rp) = (
        promote_container(lhs, store)?,
        promote_container(rhs, store)?,
    );
    if lp.tag() == ValueTag::ArenaArr && rp.tag() == ValueTag::ArenaArr {
        let b = array_elements(rp, store).unwrap_or_default();
        if let Some(lslot) = lp.arena_slot() {
            return Ok(store.array_extend(lslot, &b));
        }
    }
    if lp.tag() == ValueTag::ArenaObj && rp.tag() == ValueTag::ArenaObj {
        let r_entries = match arena_kind(rp, store) {
            Some(ArenaSlotKind::Object(o)) => o.entries.clone(),
            _ => Vec::new(),
        };
        let mut obj_h = lp;
        for (k, v) in r_entries {
            obj_h = store.set_object_field(obj_h.arena_slot().unwrap(), k, v);
        }
        return Ok(obj_h);
    }
    Err(err_bin(lhs, rhs, store, "cannot be added"))
}

fn shallow_jq_hash(h: ValueHandle, store: &VmStore<'_>) -> u64 {
    use crate::model::columnar::hash::{hash_bytes, mix64};
    match h.tag() {
        ValueTag::Null | ValueTag::Absent => 0,
        ValueTag::Bool => 1 + u64::from(h.as_bool().unwrap_or(false)),
        ValueTag::Int
        | ValueTag::UInt
        | ValueTag::Float
        | ValueTag::Decimal64
        | ValueTag::ArenaDecimal128
        | ValueTag::ArenaBigInt => {
            let f = handle_as_f64(h, store).unwrap_or(0.0);
            mix64((if f == 0.0 { 0.0f64 } else { f }).to_bits() ^ 0x3333_3333_3333_3333)
        }
        ValueTag::StrInline | ValueTag::StrSpan => hash_bytes(store.str_bytes(&h), 0x4444_4444),
        ValueTag::BytesInline | ValueTag::BytesSpan => hash_bytes(store.str_bytes(&h), 0x5555_5555),
        ValueTag::ArenaArr => match arena_kind(h, store) {
            Some(ArenaSlotKind::Array(v)) => mix64(v.len() as u64 ^ 0x7777_7777),
            _ => 0x7777_7777,
        },
        ValueTag::ArenaObj => match arena_kind(h, store) {
            Some(ArenaSlotKind::Object(o)) => mix64(o.entries.len() as u64 ^ 0x8888_8888),
            _ => 0x8888_8888,
        },
        _ => 0x9999_9999,
    }
}

fn eval_jq_sub(
    lhs: ValueHandle,
    rhs: ValueHandle,
    store: &mut VmStore<'_>,
    cancel: Option<&dyn CancelToken>,
) -> Result<ValueHandle, String> {
    if let (Some(a), Some(b)) = (lhs.as_i64(), rhs.as_i64()) {
        return Ok(a.checked_sub(b).map_or_else(
            || store.alloc_bigint(BigIntVal::from_i128(i128::from(a) - i128::from(b))),
            ValueHandle::from_i64,
        ));
    }
    if let (Some(ba), Some(bb)) = (to_exact_bigint(lhs, store), to_exact_bigint(rhs, store)) {
        return Ok(bigint_to_handle(
            ba.try_sub_exact(&bb).map_err(String::from)?,
            store,
        ));
    }
    if let (Some(fa), Some(fb)) = (handle_as_f64(lhs, store), handle_as_f64(rhs, store)) {
        return Ok(ValueHandle::from_f64(fa - fb));
    }
    let (lp, rp) = (
        promote_container(lhs, store)?,
        promote_container(rhs, store)?,
    );
    if lp.tag() == ValueTag::ArenaArr && rp.tag() == ValueTag::ArenaArr {
        let (a, b) = (
            array_elements(lp, store).unwrap_or_default(),
            array_elements(rp, store).unwrap_or_default(),
        );
        let use_hash = a.len().saturating_mul(b.len()) > 4096;
        let mut buckets: BTreeMap<u64, Vec<ValueHandle>> = BTreeMap::new();
        if use_hash {
            for &y in &b {
                buckets
                    .entry(shallow_jq_hash(y, store))
                    .or_default()
                    .push(y);
            }
        }
        let (mut out, mut work) = (Vec::with_capacity(a.len()), 0usize);
        for x in a {
            let cands: &[ValueHandle] = if use_hash {
                buckets
                    .get(&shallow_jq_hash(x, store))
                    .map_or(&[], Vec::as_slice)
            } else {
                &b
            };
            let mut hit = false;
            for &y in cands {
                check_work(
                    &mut work,
                    MAX_BUILTIN_WORK,
                    cancel,
                    "array subtraction work budget exceeded",
                )?;
                if jq_equal_checked(x, y, store, cancel)? {
                    hit = true;
                    break;
                }
            }
            if !hit {
                out.push(x);
            }
        }
        return Ok(store.alloc_array(out));
    }
    Err(err_bin(lhs, rhs, store, "cannot be subtracted"))
}

fn eval_jq_mul(
    lhs: ValueHandle,
    rhs: ValueHandle,
    store: &mut VmStore<'_>,
    cancel: Option<&dyn CancelToken>,
) -> Result<ValueHandle, String> {
    if let (Some(a), Some(b)) = (lhs.as_i64(), rhs.as_i64()) {
        return Ok(a.checked_mul(b).map_or_else(
            || store.alloc_bigint(BigIntVal::from_i128(i128::from(a) * i128::from(b))),
            ValueHandle::from_i64,
        ));
    }
    if let (Some(ba), Some(bb)) = (to_exact_bigint(lhs, store), to_exact_bigint(rhs, store)) {
        return Ok(bigint_to_handle(
            ba.try_mul_exact(&bb).map_err(String::from)?,
            store,
        ));
    }
    if let (Some(fa), Some(fb)) = (handle_as_f64(lhs, store), handle_as_f64(rhs, store)) {
        return Ok(ValueHandle::from_f64(fa * fb));
    }
    let str_rep = if matches!(lhs.tag(), ValueTag::StrInline | ValueTag::StrSpan) {
        handle_as_f64(rhs, store).map(|n| (lhs, n))
    } else if matches!(rhs.tag(), ValueTag::StrInline | ValueTag::StrSpan) {
        handle_as_f64(lhs, store).map(|n| (rhs, n))
    } else {
        None
    };
    if let Some((sh, n)) = str_rep {
        if n.is_nan() || n < 0.0 {
            return Ok(ValueHandle::NULL);
        }
        let bytes = store.str_bytes(&sh);
        if bytes.is_empty() || n < 1.0 {
            return Ok(store.alloc_owned_str(b""));
        }
        let count = if n.is_finite() && n <= MAX_GENERATED_STR_BYTES as f64 {
            libm::trunc(n) as usize
        } else {
            return Err(String::from("Repeat string result too long"));
        };
        let total = bytes
            .len()
            .checked_mul(count)
            .filter(|&t| t <= MAX_GENERATED_STR_BYTES)
            .ok_or_else(|| String::from("Repeat string result too long"))?;
        let mut out = Vec::with_capacity(total);
        for _ in 0..count {
            out.extend_from_slice(bytes);
        }
        return Ok(store.alloc_owned_str(&out));
    }
    let (lp, rp) = (
        promote_container(lhs, store)?,
        promote_container(rhs, store)?,
    );
    if lp.tag() == ValueTag::ArenaObj && rp.tag() == ValueTag::ArenaObj {
        return deep_merge_objects_iter(lp, rp, store, cancel);
    }
    Err(err_bin(lhs, rhs, store, "cannot be multiplied"))
}

fn deep_merge_objects_iter(
    root_l: ValueHandle,
    root_r: ValueHandle,
    store: &mut VmStore<'_>,
    cancel: Option<&dyn CancelToken>,
) -> Result<ValueHandle, String> {
    let pend_of = |rhs: ValueHandle, st: &VmStore<'_>| -> Vec<(ValueHandle, ValueHandle)> {
        match arena_kind(rhs, st) {
            Some(ArenaSlotKind::Object(o)) => o.entries.iter().rev().copied().collect(),
            _ => Vec::new(),
        }
    };
    let mut stack = vec![(root_l, pend_of(root_r, store), None::<ValueHandle>)];
    let mut work = 0usize;
    loop {
        check_work(
            &mut work,
            MAX_BUILTIN_WORK,
            cancel,
            "Object merge work budget exceeded",
        )?;
        if let Some((kh, rv)) = stack.last_mut().unwrap().1.pop() {
            let cur_obj = stack.last().unwrap().0;
            let kb = store.str_bytes(&kh).to_vec();
            if let Some(ev) = store.get_object_field(cur_obj.arena_slot().unwrap(), &kb) {
                let (ep, rvp) = (promote_container(ev, store)?, promote_container(rv, store)?);
                if ep.tag() == ValueTag::ArenaObj && rvp.tag() == ValueTag::ArenaObj {
                    if stack.len() > MAX_JSON_DEPTH {
                        return Err(String::from("Object merge too deep"));
                    }
                    let pend = pend_of(rvp, store);
                    stack.push((ep, pend, Some(kh)));
                    continue;
                }
            }
            let slot = cur_obj.arena_slot().unwrap();
            stack.last_mut().unwrap().0 = store.set_object_field(slot, kh, rv);
        } else {
            let (done, _, pkey) = stack.pop().unwrap();
            let Some(parent) = stack.last_mut() else {
                return Ok(done);
            };
            parent.0 = store.set_object_field(parent.0.arena_slot().unwrap(), pkey.unwrap(), done);
        }
    }
}

fn eval_jq_div(
    lhs: ValueHandle,
    rhs: ValueHandle,
    store: &mut VmStore<'_>,
) -> Result<ValueHandle, String> {
    if let (Some(fa), Some(fb)) = (handle_as_f64(lhs, store), handle_as_f64(rhs, store)) {
        if fb == 0.0 {
            return Err(err_bin(
                lhs,
                rhs,
                store,
                "cannot be divided because the divisor is zero",
            ));
        }
        return Ok(ValueHandle::from_f64(fa / fb));
    }
    if let (Some(s), Some(sep)) = (store.str_ref(&lhs), store.str_ref(&rhs)) {
        let parts: Vec<String> = split_str_jq(s, sep).into_iter().map(String::from).collect();
        let hs = parts
            .into_iter()
            .map(|p| store.alloc_owned_str(p.as_bytes()))
            .collect();
        return Ok(store.alloc_array(hs));
    }
    Err(err_bin(lhs, rhs, store, "cannot be divided"))
}

fn eval_jq_mod(
    lhs: ValueHandle,
    rhs: ValueHandle,
    store: &mut VmStore<'_>,
) -> Result<ValueHandle, String> {
    let div0 = || {
        err_bin(
            lhs,
            rhs,
            store,
            "cannot be divided (remainder) because the divisor is zero",
        )
    };
    if let (Some(a), Some(b)) = (lhs.as_i64(), rhs.as_i64()) {
        return if b == 0 {
            Err(div0())
        } else {
            Ok(ValueHandle::from_i64(if a == i64::MIN && b == -1 {
                0
            } else {
                a % b
            }))
        };
    }
    if let (Some(ba), Some(bb)) = (to_exact_bigint(lhs, store), to_exact_bigint(rhs, store)) {
        let r = ba
            .try_rem_exact(&bb)
            .map_err(String::from)?
            .ok_or_else(div0)?;
        return Ok(bigint_to_handle(r, store));
    }
    if let (Some(fa), Some(fb)) = (handle_as_f64(lhs, store), handle_as_f64(rhs, store)) {
        if fa.is_nan() || fb.is_nan() {
            return Ok(ValueHandle::from_f64(f64::NAN));
        }
        let (ai, bi) = (libm::trunc(fa) as i64, libm::trunc(fb) as i64);
        return if bi == 0 {
            Err(div0())
        } else {
            Ok(ValueHandle::from_i64(if ai == i64::MIN && bi == -1 {
                0
            } else {
                ai % bi
            }))
        };
    }
    Err(err_bin(lhs, rhs, store, "cannot be divided (remainder)"))
}

fn tree_container_len(tape: &TreeTape<'_>, nidx: usize) -> Option<usize> {
    let nodes = tape.nodes();
    let &node = nodes.get(nidx)?;
    let end = nidx.saturating_add(node.n() as usize).min(nodes.len());
    let (mut cur, mut count) = (nidx + 1, 0usize);
    match node.kind() {
        Some(NodeKind::Array) => {
            while cur < end {
                count += 1;
                cur = tape_next_sibling(nodes, cur);
            }
            Some(count)
        }
        Some(NodeKind::Object) => {
            while cur + 1 < end {
                count += 1;
                cur = tape_next_sibling(nodes, cur + 1);
            }
            Some(count)
        }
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

fn tree_array_index(store: &mut VmStore<'_>, tid: u32, nidx: u32, f: f64) -> Option<ValueHandle> {
    let hit = {
        let tape = store.tape(tid)?;
        let nodes = tape.nodes();
        let node = *nodes.get(nidx as usize)?;
        if node.kind() != Some(NodeKind::Array) {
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

fn extract_slice_pair(
    step: ValueHandle,
    store: &mut VmStore<'_>,
) -> Result<Option<(ValueHandle, ValueHandle)>, String> {
    if type_name_of(step, store) != "object" {
        return Ok(None);
    }
    let kp = promote_container(step, store)?;
    let Some(slot) = kp.arena_slot() else {
        return Ok(None);
    };
    Ok(store
        .get_object_field(slot, b"start")
        .zip(store.get_object_field(slot, b"end")))
}

fn extract_slice_bounds(
    st_h: ValueHandle,
    en_h: ValueHandle,
    len: usize,
    store: &VmStore<'_>,
    err_msg: &'static str,
) -> Result<(usize, usize), String> {
    let len_i = len as i64;
    let parse = |h: ValueHandle, is_start: bool| -> Result<usize, String> {
        if matches!(h.tag(), ValueTag::Null | ValueTag::Absent) {
            return Ok(if is_start { 0 } else { len });
        }
        let f = handle_as_f64(h, store).ok_or_else(|| String::from(err_msg))?;
        if f.is_nan() {
            return Ok(if is_start { 0 } else { len });
        }
        if f.is_infinite() {
            return Ok(if f.is_sign_negative() { 0 } else { len });
        }
        let mut v = if is_start {
            libm::floor(f)
        } else {
            libm::ceil(f)
        } as i64;
        if v < 0 {
            v += len_i;
        }
        Ok(v.clamp(0, len_i) as usize)
    };
    let lo = parse(st_h, true)?;
    Ok((lo, parse(en_h, false)?.max(lo)))
}

/// Evaluates jq indexing `target[key]` with zero-copy `TreeNode` lookups and COW propagation.
pub(super) fn eval_jq_index(
    target: ValueHandle,
    key: ValueHandle,
    store: &mut VmStore<'_>,
) -> Result<ValueHandle, String> {
    let (target, key) = (unbox_primitive(target, store), unbox_primitive(key, store));
    if type_name_of(key, store) == "object" {
        return match extract_slice_pair(key, store)? {
            Some((st, en)) => eval_jq_slice(target, st, en, store),
            None => Err(alloc::format!(
                "Cannot index {} with {}",
                type_name_of(target, store),
                err_val(key, store, "")
            )),
        };
    }
    if matches!(target.tag(), ValueTag::Null | ValueTag::Absent) {
        return Ok(ValueHandle::NULL);
    }
    match type_name_of(target, store) {
        "object" => {
            if !matches!(key.tag(), ValueTag::StrInline | ValueTag::StrSpan) {
                return Err(alloc::format!(
                    "Cannot index object with {}",
                    err_val(key, store, "")
                ));
            }
            let kb = store.str_bytes(&key).to_vec();
            if let Some((tid, nidx)) = target.as_tree_node() {
                return Ok(tree_field_lookup(store, tid, nidx, &kb).unwrap_or(ValueHandle::NULL));
            }
            let tp = promote_container(target, store)?;
            Ok(tp
                .arena_slot()
                .and_then(|s| store.get_object_field(s, &kb))
                .unwrap_or(ValueHandle::NULL))
        }
        "array" => {
            if let Some(f) = handle_as_f64(key, store) {
                if f.is_nan() {
                    return Ok(ValueHandle::NULL);
                }
                if let Some((tid, nidx)) = target.as_tree_node() {
                    return Ok(tree_array_index(store, tid, nidx, f).unwrap_or(ValueHandle::NULL));
                }
                let tp = promote_container(target, store)?;
                let Some(slot) = tp.arena_slot() else {
                    return Ok(ValueHandle::NULL);
                };
                let len = match arena_kind(tp, store) {
                    Some(ArenaSlotKind::Array(v)) => v.len(),
                    _ => return Ok(ValueHandle::NULL),
                };
                return Ok(resolve_array_idx(f, len)
                    .and_then(|u| store.get_array_elem(slot, u))
                    .unwrap_or(ValueHandle::NULL));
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
                let mut out = Vec::new();
                if !needle.is_empty() && needle.len() <= hay.len() {
                    for i in 0..=(hay.len() - needle.len()) {
                        if (0..needle.len()).all(|j| jq_equal(hay[i + j], needle[j], store)) {
                            out.push(ValueHandle::from_i64(i as i64));
                        }
                    }
                }
                return Ok(store.alloc_array(out));
            }
            Err(alloc::format!(
                "Cannot index array with {}",
                err_val(key, store, "")
            ))
        }
        other => Err(alloc::format!(
            "Cannot index {other} with {}",
            err_val(key, store, "")
        )),
    }
}

/// Evaluates jq slicing `target[start:end]` on arrays, strings, and `null`.
pub(super) fn eval_jq_slice(
    target: ValueHandle,
    start: ValueHandle,
    end: ValueHandle,
    store: &mut VmStore<'_>,
) -> Result<ValueHandle, String> {
    let (target, start, end) = (
        unbox_primitive(target, store),
        unbox_primitive(start, store),
        unbox_primitive(end, store),
    );
    if matches!(target.tag(), ValueTag::Null | ValueTag::Absent) {
        return Ok(ValueHandle::NULL);
    }
    const SLICE_ERR: &str = "Start and end indices of a slice must be numbers";
    if let Some(s) = store.str_ref(&target) {
        let (lo, hi) = extract_slice_bounds(start, end, s.chars().count(), store, SLICE_ERR)?;
        let sliced: String = s.chars().skip(lo).take(hi - lo).collect();
        return Ok(store.alloc_owned_str(sliced.as_bytes()));
    }
    if type_name_of(target, store) == "array" {
        let tp = promote_container(target, store)?;
        let elems = array_elements(tp, store).unwrap_or_default();
        let (lo, hi) = extract_slice_bounds(start, end, elems.len(), store, SLICE_ERR)?;
        elems[lo..hi].iter().for_each(|&e| store.mark_shared(e));
        return Ok(store.alloc_array(elems[lo..hi].to_vec()));
    }
    Err(alloc::format!(
        "Cannot index {} with object",
        type_name_of(target, store)
    ))
}

pub(super) fn eval_getpath(
    target: ValueHandle,
    path_h: ValueHandle,
    store: &mut VmStore<'_>,
) -> Result<ValueHandle, String> {
    let pp = promote_container(path_h, store)?;
    let steps = array_elements(pp, store)
        .ok_or_else(|| String::from("Path must be specified as an array"))?;
    if steps.len() > MAX_JSON_DEPTH {
        return Err(String::from("Path too deep"));
    }
    let mut cur = target;
    for step in steps {
        cur = eval_jq_index(cur, step, store)?;
    }
    Ok(cur)
}

pub(super) fn eval_setpath(
    target: ValueHandle,
    path_h: ValueHandle,
    val: ValueHandle,
    store: &mut VmStore<'_>,
) -> Result<ValueHandle, String> {
    let pp = promote_container(path_h, store)?;
    let steps = array_elements(pp, store)
        .ok_or_else(|| String::from("Path must be specified as an array"))?;
    if steps.len() > MAX_JSON_DEPTH {
        return Err(String::from("Path too deep"));
    }
    if steps.is_empty() {
        return Ok(val);
    }
    enum StepFrame {
        Obj(ValueHandle, ValueHandle),
        Arr(ValueHandle, usize),
    }
    let rebuild = |frames: Vec<StepFrame>, mut child: ValueHandle, st: &mut VmStore<'_>| {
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
            let (st_h, en_h) = extract_slice_pair(step, store)?
                .ok_or_else(|| String::from("Array/string slice indices must be integers"))?;
            if matches!(cur.tag(), ValueTag::StrInline | ValueTag::StrSpan) {
                return Err(String::from("Cannot update string slices"));
            }
            if type_name_of(cur, store) != "array" {
                return Err(String::from("Cannot update slice on non-array"));
            }
            let rep = promote_container(val, store)?;
            let rep_elems = array_elements(rep, store).ok_or_else(|| {
                String::from("A slice of an array can only be assigned another array")
            })?;
            let elems = array_elements(cur, store).unwrap_or_default();
            let (lo, hi) = extract_slice_bounds(
                st_h,
                en_h,
                elems.len(),
                store,
                "Array/string slice indices must be integers",
            )?;
            let mut out = Vec::with_capacity(elems.len() - (hi - lo) + rep_elems.len());
            out.extend_from_slice(&elems[..lo]);
            out.extend_from_slice(&rep_elems);
            out.extend_from_slice(&elems[hi..]);
            let leaf = store.alloc_array(out);
            return Ok(rebuild(frames, leaf, store));
        }
        if matches!(step.tag(), ValueTag::StrInline | ValueTag::StrSpan) {
            let obj = match cur.tag() {
                ValueTag::Null | ValueTag::Absent => store.alloc_object(Vec::new()),
                ValueTag::ArenaObj => cur,
                _ => {
                    return Err(alloc::format!(
                        "Cannot index {} with string ({})",
                        type_name_of(cur, store),
                        format_json_short(step, store)
                    ));
                }
            };
            let kb = store.str_bytes(&step).to_vec();
            let next = store
                .get_object_field(obj.arena_slot().unwrap(), &kb)
                .unwrap_or(ValueHandle::NULL);
            frames.push(StepFrame::Obj(obj, step));
            cur = next;
        } else if let Some(f) = handle_as_f64(step, store) {
            if f.is_nan() {
                return Err(String::from("Cannot set array element at NaN index"));
            }
            if !f.is_finite() {
                return Err(String::from("Array index too large"));
            }
            let arr = match cur.tag() {
                ValueTag::Null | ValueTag::Absent => store.alloc_array(Vec::new()),
                ValueTag::ArenaArr => cur,
                _ => {
                    return Err(alloc::format!(
                        "Cannot index {} with number ({})",
                        type_name_of(cur, store),
                        format_json_short(step, store)
                    ));
                }
            };
            let slot = arr.arena_slot().unwrap();
            let len = match arena_kind(arr, store) {
                Some(ArenaSlotKind::Array(v)) => v.len(),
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
            let next = store.get_array_elem(slot, u).unwrap_or(ValueHandle::NULL);
            frames.push(StepFrame::Arr(arr, u));
            cur = next;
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

fn del_step_err(step: ValueHandle, ct: &str, store: &VmStore<'_>) -> String {
    if type_name_of(step, store) == "object" {
        alloc::format!("Cannot delete slice from {ct}")
    } else if matches!(step.tag(), ValueTag::StrInline | ValueTag::StrSpan) {
        alloc::format!("Cannot delete string field from {ct}")
    } else if handle_as_f64(step, store).is_some() {
        alloc::format!("Cannot delete numeric index from {ct}")
    } else {
        alloc::format!("Cannot delete {} from {ct}", err_val(step, store, ""))
    }
}

/// Evaluates `delpaths(paths_arr)` in one iterative grouped batch tree-walk (O(steps + touched)).
pub(super) fn eval_delpaths(
    target: ValueHandle,
    paths_h: ValueHandle,
    store: &mut VmStore<'_>,
) -> Result<ValueHandle, String> {
    let pp = promote_container(paths_h, store)?;
    let raw_paths = array_elements(pp, store)
        .ok_or_else(|| String::from("Paths must be specified as an array"))?;
    if raw_paths.is_empty() {
        return Ok(target);
    }
    let mut all_paths = Vec::with_capacity(raw_paths.len());
    for ph in raw_paths {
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
        all_paths.push(steps);
    }

    type SubRefs = Vec<(usize, usize)>;
    type Pending = Vec<(usize, ValueHandle, SubRefs)>;
    enum DelFrame {
        Obj(Vec<(ValueHandle, ValueHandle)>, Pending, Option<usize>),
        Arr(Vec<ValueHandle>, Vec<bool>, Pending, Option<usize>),
    }
    let mut stack: Vec<DelFrame> = Vec::new();
    let (mut cur_node, mut cur_refs) = (
        target,
        (0..all_paths.len()).map(|i| (i, 0)).collect::<Vec<_>>(),
    );

    loop {
        let produced = if cur_refs.iter().any(|&(p, off)| off >= all_paths[p].len()) {
            Some(ValueHandle::NULL)
        } else {
            cur_node = promote_container(cur_node, store)?;
            match cur_node.tag() {
                ValueTag::Null | ValueTag::Absent => Some(cur_node),
                ValueTag::ArenaObj => {
                    let slot = cur_node.arena_slot().unwrap();
                    let mut del_keys: Vec<Vec<u8>> = Vec::new();
                    let mut subs: BTreeMap<Vec<u8>, SubRefs> = BTreeMap::new();
                    for &(p, off) in &cur_refs {
                        let step = unbox_primitive(all_paths[p][off], store);
                        if !matches!(step.tag(), ValueTag::StrInline | ValueTag::StrSpan) {
                            return Err(del_step_err(step, "object", store));
                        }
                        let kb = store.str_bytes(&step).to_vec();
                        if off + 1 == all_paths[p].len() {
                            del_keys.push(kb);
                        } else {
                            subs.entry(kb).or_default().push((p, off + 1));
                        }
                    }
                    del_keys.iter().for_each(|k| {
                        subs.remove(k);
                    });
                    let raw = match arena_kind(cur_node, store) {
                        Some(ArenaSlotKind::Object(o)) => o.entries.clone(),
                        _ => Vec::new(),
                    };
                    let shared = store.arena.is_shared(slot);
                    let (mut entries, mut pending) = (Vec::with_capacity(raw.len()), Vec::new());
                    for (k, v) in raw {
                        let sub = {
                            let kb = store.str_bytes(&k);
                            if del_keys.iter().any(|d| d.as_slice() == kb) {
                                continue;
                            }
                            subs.remove(kb)
                        };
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
                        stack.push(DelFrame::Obj(entries, pending, None));
                        None
                    }
                }
                ValueTag::ArenaArr => {
                    let slot = cur_node.arena_slot().unwrap();
                    let elems = array_elements(cur_node, store).unwrap_or_default();
                    let (shared, len) = (store.arena.is_shared(slot), elems.len());
                    let mut deleted = vec![false; len];
                    let mut subs: BTreeMap<usize, SubRefs> = BTreeMap::new();
                    for &(p, off) in &cur_refs {
                        let step = unbox_primitive(all_paths[p][off], store);
                        let is_last = off + 1 == all_paths[p].len();
                        if type_name_of(step, store) == "object" {
                            if !is_last {
                                return Err(String::from("Cannot delete nested path inside slice"));
                            }
                            let (st_h, en_h) =
                                extract_slice_pair(step, store)?.ok_or_else(|| {
                                    String::from("Array/string slice indices must be integers")
                                })?;
                            let (lo, hi) = extract_slice_bounds(
                                st_h,
                                en_h,
                                len,
                                store,
                                "Array/string slice indices must be integers",
                            )?;
                            deleted[lo..hi].fill(true);
                        } else if let Some(f) = handle_as_f64(step, store) {
                            if let Some(u) = resolve_array_idx(f, len) {
                                if is_last {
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
                        let kept = elems
                            .into_iter()
                            .zip(&deleted)
                            .filter_map(|(e, &d)| (!d).then_some(e))
                            .collect();
                        Some(store.alloc_array(kept))
                    } else {
                        pending.reverse();
                        stack.push(DelFrame::Arr(elems, deleted, pending, None));
                        None
                    }
                }
                _ => {
                    let &(p, off) = cur_refs.first().unwrap();
                    let step = unbox_primitive(all_paths[p][off], store);
                    return Err(del_step_err(step, type_name_of(cur_node, store), store));
                }
            }
        };

        let mut ret = produced;
        loop {
            if let Some(val) = ret.take() {
                match stack.last_mut() {
                    None => return Ok(val),
                    Some(DelFrame::Obj(es, _, act)) => es[act.take().unwrap()].1 = val,
                    Some(DelFrame::Arr(es, _, _, act)) => es[act.take().unwrap()] = val,
                }
            }
            match stack.last_mut() {
                None => return Ok(ValueHandle::NULL),
                Some(DelFrame::Obj(_, pend, act)) | Some(DelFrame::Arr(_, _, pend, act)) => {
                    if let Some((i, child, subs)) = pend.pop() {
                        *act = Some(i);
                        (cur_node, cur_refs) = (child, subs);
                        break;
                    }
                    ret = Some(match stack.pop().unwrap() {
                        DelFrame::Obj(es, _, _) => store.alloc_object(es),
                        DelFrame::Arr(es, del, _, _) => store.alloc_array(
                            es.into_iter()
                                .zip(&del)
                                .filter_map(|(e, &d)| (!d).then_some(e))
                                .collect(),
                        ),
                    });
                }
            }
        }
    }
}

#[inline]
fn element_range(nodes: &[Node], nidx: usize) -> Option<(usize, usize)> {
    let &node = nodes.get(nidx)?;
    (node.kind() == Some(NodeKind::Element)).then(|| {
        (
            nidx + 1,
            nidx.saturating_add(node.n() as usize).min(nodes.len()),
        )
    })
}

#[inline]
fn alloc_tape_str(tape: &TreeTape<'_>, node: Node, store: &mut VmStore<'_>) -> ValueHandle {
    let mut tmp = Vec::new();
    let b = tape_key_bytes(tape, node, &mut tmp).to_vec();
    store.alloc_owned_str(&b)
}

/// Evaluates semantic fact `.@fact` or XML attribute `.&attr` step on a `TreeNode` handle.
pub(super) fn eval_fact_step(
    target: ValueHandle,
    name: &str,
    is_attr: bool,
    store: &mut VmStore<'_>,
) -> Result<ValueHandle, String> {
    let Some((tid, nidx)) = target.as_tree_node() else {
        return Ok(ValueHandle::NULL);
    };
    let Some(tape) = store.tape(tid) else {
        return Ok(ValueHandle::NULL);
    };
    let nodes = tape.nodes();
    if nodes.get(nidx as usize).is_none() {
        return Ok(ValueHandle::NULL);
    }

    if is_attr {
        let Some((tag_idx, end)) = element_range(nodes, nidx as usize) else {
            return Ok(ValueHandle::NULL);
        };
        let (mut cur, mut tmp) = (tag_idx + 1, Vec::new());
        while cur + 1 < end && nodes[cur + 1].kind() == Some(NodeKind::Attr) {
            if tape_key_bytes(tape, nodes[cur], &mut tmp) == name.as_bytes() {
                return Ok(alloc_tape_str(tape, nodes[cur + 1], store));
            }
            cur += 2;
        }
        return Ok(ValueHandle::NULL);
    }

    let facts = store.tape_facts(tid);
    match name {
        "name" => Ok(element_range(nodes, nidx as usize)
            .and_then(|(t, _)| nodes.get(t).copied())
            .map_or(ValueHandle::NULL, |tn| alloc_tape_str(tape, tn, store))),
        "attrs" => {
            let Some((tag_idx, end)) = element_range(nodes, nidx as usize) else {
                return Ok(ValueHandle::NULL);
            };
            let (mut cur, mut entries) = (tag_idx + 1, Vec::new());
            while cur + 1 < end && nodes[cur + 1].kind() == Some(NodeKind::Attr) {
                entries.push((
                    alloc_tape_str(tape, nodes[cur], store),
                    alloc_tape_str(tape, nodes[cur + 1], store),
                ));
                cur += 2;
            }
            Ok(store.alloc_object(entries))
        }
        "content" => {
            let Some((start, end)) = element_range(nodes, nidx as usize) else {
                return Ok(ValueHandle::NULL);
            };
            let (mut text, mut tmp) = (Vec::new(), Vec::new());
            for &ch in &nodes[start..end] {
                if ch.kind() == Some(NodeKind::Text) {
                    text.extend_from_slice(tape_key_bytes(tape, ch, &mut tmp));
                }
            }
            Ok(store.alloc_owned_str(&text))
        }
        "namespace" => {
            if let Some((tag_idx, _)) = element_range(nodes, nidx as usize)
                && let Some(ns_tbl) = tape.ns_scopes()
                && let Some(&tag_node) = nodes.get(tag_idx)
            {
                let mut tmp = Vec::new();
                let (prefix, _) =
                    NamespaceTable::split_qname(tape_key_bytes(tape, tag_node, &mut tmp));
                if let Some(uri) = ns_tbl
                    .resolve_in_scope(nidx, prefix)
                    .and_then(|id| ns_tbl.uri_bytes(id))
                {
                    let ub = uri.to_vec();
                    return Ok(store.alloc_owned_str(&ub));
                }
            }
            Ok(ValueHandle::NULL)
        }
        "comment" | "comment_head" | "head_comment" | "comment_inline" | "inline_comment"
        | "comment_foot" | "foot_comment" => {
            let items: Vec<Vec<u8>> = facts
                .into_iter()
                .flat_map(|f| {
                    f.entries().iter().filter_map(move |ent| {
                        (ent.node == nidx)
                            .then_some(ent.kind)
                            .and_then(|k| match k {
                                FactKind::Comment(sp) => {
                                    sp.resolve(tape.src(), f.arena()).map(<[u8]>::to_vec)
                                }
                                _ => None,
                            })
                    })
                })
                .collect();
            Ok(if items.is_empty() {
                ValueHandle::NULL
            } else {
                let hs = items.iter().map(|b| store.alloc_owned_str(b)).collect();
                store.alloc_array(hs)
            })
        }
        "tag" | "anchor" | "alias" | "doctype" | "cdata" | "style" | "pi" => {
            if let Some(f) = facts {
                for ent in f.entries().iter().filter(|e| e.node == nidx) {
                    match (name, ent.kind) {
                        ("tag", FactKind::YamlTag(sp))
                        | ("anchor", FactKind::YamlAnchor(sp))
                        | ("alias", FactKind::YamlAlias(sp))
                        | ("doctype", FactKind::XmlDoctype(sp))
                        | ("cdata", FactKind::XmlCdata(sp)) => {
                            if let Some(b) = sp.resolve(tape.src(), f.arena()) {
                                let owned = b.to_vec();
                                return Ok(store.alloc_owned_str(&owned));
                            }
                        }
                        ("style", FactKind::Style(st)) => {
                            return Ok(store.alloc_owned_str(st.as_str().as_bytes()));
                        }
                        _ => {}
                    }
                }
            }
            Ok(ValueHandle::NULL)
        }
        _ => Err(alloc::format!("unknown fact .@{name}")),
    }
}

fn val_as_text_bytes(val: ValueHandle, store: &VmStore<'_>) -> Vec<u8> {
    if matches!(val.tag(), ValueTag::StrInline | ValueTag::StrSpan) {
        store.str_bytes(&val).to_vec()
    } else {
        handle_to_json(val, store).into_bytes()
    }
}

/// Evaluates jq format operators `@text`..`@base32d`.
pub(super) fn eval_jq_format(
    fmt: JqFormatKind,
    val: ValueHandle,
    store: &mut VmStore<'_>,
) -> Result<ValueHandle, String> {
    let val = unbox_primitive(val, store);
    match fmt {
        JqFormatKind::Text if matches!(val.tag(), ValueTag::StrInline | ValueTag::StrSpan) => {
            Ok(val)
        }
        JqFormatKind::Text | JqFormatKind::Json => {
            Ok(store.alloc_owned_str(handle_to_json(val, store).as_bytes()))
        }
        JqFormatKind::Uri => {
            Ok(store.alloc_owned_str(&url_encode_bytes(&val_as_text_bytes(val, store))))
        }
        JqFormatKind::Urid => {
            let dec = url_decode_bytes(&val_as_text_bytes(val, store)).ok_or_else(|| {
                alloc::format!(
                    "string ({}) is not a valid uri encoding",
                    format_json_short(val, store)
                )
            })?;
            Ok(store.alloc_owned_str(&dec))
        }
        JqFormatKind::Html => {
            let raw = val_as_text_bytes(val, store);
            Ok(store.alloc_owned_str(
                html_escape_str(&String::from_utf8_lossy(&raw), "&apos;").as_bytes(),
            ))
        }
        JqFormatKind::Sh => {
            let vp = promote_container(val, store)?;
            let mut out = String::new();
            if let Some(es) = array_elements(vp, store) {
                for (i, e) in es.into_iter().enumerate() {
                    if i > 0 {
                        out.push(' ');
                    }
                    format_sh_scalar(e, store, &mut out)?;
                }
            } else {
                format_sh_scalar(vp, store, &mut out)?;
            }
            Ok(store.alloc_owned_str(out.as_bytes()))
        }
        JqFormatKind::Csv | JqFormatKind::Tsv => {
            let is_tsv = matches!(fmt, JqFormatKind::Tsv);
            let label = if is_tsv { "tsv" } else { "csv" };
            let vp = promote_container(val, store)?;
            let elems = array_elements(vp, store).ok_or_else(|| {
                err_val(
                    vp,
                    store,
                    &alloc::format!("cannot be {label}-formatted, only array"),
                )
            })?;
            let mut out = String::new();
            for (i, e) in elems.into_iter().enumerate() {
                if i > 0 {
                    out.push(if is_tsv { '\t' } else { ',' });
                }
                let e = unbox_primitive(e, store);
                match e.tag() {
                    ValueTag::Null | ValueTag::Absent => {}
                    ValueTag::Bool
                    | ValueTag::Int
                    | ValueTag::UInt
                    | ValueTag::Float
                    | ValueTag::ArenaBigInt => out.push_str(&handle_to_json(e, store)),
                    ValueTag::StrInline | ValueTag::StrSpan => {
                        let text = store.str_ref(&e).unwrap_or("");
                        if is_tsv {
                            for ch in text.chars() {
                                match ch {
                                    '\0' => out.push_str("\\0"),
                                    '\t' => out.push_str("\\t"),
                                    '\r' => out.push_str("\\r"),
                                    '\n' => out.push_str("\\n"),
                                    '\\' => out.push_str("\\\\"),
                                    c => out.push(c),
                                }
                            }
                        } else {
                            out.push('"');
                            for ch in text.chars() {
                                out.push_str(if ch == '"' { "\"\"" } else { "" });
                                if ch != '"' {
                                    out.push(ch);
                                }
                            }
                            out.push('"');
                        }
                    }
                    _ => {
                        return Err(err_val(
                            e,
                            store,
                            &alloc::format!("is not valid in a {label} row"),
                        ));
                    }
                }
            }
            Ok(store.alloc_owned_str(out.as_bytes()))
        }
        JqFormatKind::Base64 | JqFormatKind::Base32 => {
            let raw = if matches!(val.tag(), ValueTag::BytesInline | ValueTag::BytesSpan) {
                store.str_bytes(&val).to_vec()
            } else {
                val_as_text_bytes(val, store)
            };
            let enc = if matches!(fmt, JqFormatKind::Base64) {
                B64_STD.encode(&raw)
            } else {
                base32_encode(&raw)
            };
            Ok(store.alloc_owned_str(enc.as_bytes()))
        }
        JqFormatKind::Base64d => {
            let s = store
                .str_ref(&val)
                .ok_or_else(|| err_val(val, store, "cannot be base64-decoded"))?;
            let prefix = s.split('=').next().unwrap_or(s);
            let dec = B64_JQ_DECODE.decode(prefix).map_err(|e| {
                let tail = match e {
                    base64::DecodeError::InvalidLength(_) => "trailing base64 byte found",
                    _ => "is not valid base64 data",
                };
                alloc::format!("string ({}) {tail}", format_json_short(val, store))
            })?;
            Ok(store.alloc_owned_str(jq_utf8_lossy(&dec).as_bytes()))
        }
        JqFormatKind::Base32d => {
            let s = store
                .str_ref(&val)
                .ok_or_else(|| err_val(val, store, "cannot be base32-decoded"))?;
            let dec = base32_decode(s)
                .ok_or_else(|| alloc::format!("string (\"{s}\") is not valid base32 data"))?;
            core::str::from_utf8(&dec)
                .map_err(|_| String::from("decoded base32 is not valid UTF-8"))?;
            Ok(store.alloc_owned_str(&dec))
        }
    }
}

fn format_sh_scalar(e: ValueHandle, store: &VmStore<'_>, out: &mut String) -> Result<(), String> {
    match e.tag() {
        ValueTag::Null | ValueTag::Absent => out.push_str("null"),
        ValueTag::Bool
        | ValueTag::Int
        | ValueTag::UInt
        | ValueTag::Float
        | ValueTag::ArenaBigInt => out.push_str(&handle_to_json(e, store)),
        ValueTag::StrInline | ValueTag::StrSpan => {
            out.push('\'');
            for ch in store.str_ref(&e).unwrap_or("").chars() {
                if ch == '\'' {
                    out.push_str("'\\''");
                } else {
                    out.push(ch);
                }
            }
            out.push('\'');
        }
        _ => return Err(err_val(e, store, "can not be escaped for shell")),
    }
    Ok(())
}

fn base32_encode(data: &[u8]) -> String {
    const ALPH: &[u8; 32] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";
    let mut out = String::with_capacity(data.len().div_ceil(5) * 8);
    for ch in data.chunks(5) {
        let mut buf = [0u8; 5];
        buf[..ch.len()].copy_from_slice(ch);
        let n = buf.iter().fold(0u64, |a, &b| (a << 8) | u64::from(b));
        let count = [0, 2, 4, 5, 7, 8][ch.len()];
        for k in 0..8 {
            out.push(if k < count {
                ALPH[((n >> (35 - k * 5)) & 0x1F) as usize] as char
            } else {
                '='
            });
        }
    }
    out
}

fn base32_decode(s: &str) -> Option<Vec<u8>> {
    let b = s.as_bytes();
    if !b.len().is_multiple_of(8) {
        return None;
    }
    let mut out = Vec::with_capacity((b.len() / 8) * 5);
    for ch in b.chunks_exact(8) {
        let (mut acc, mut pad) = (0u64, 0usize);
        for &c in ch {
            acc <<= 5;
            if c == b'=' {
                pad += 1;
            } else if pad > 0 {
                return None;
            } else {
                let v = match c {
                    b'A'..=b'Z' => c - b'A',
                    b'a'..=b'z' => c - b'a',
                    b'2'..=b'7' => c - b'2' + 26,
                    _ => return None,
                };
                acc |= u64::from(v);
            }
        }
        let nbytes = match pad {
            0 => 5,
            1 => 4,
            3 => 3,
            4 => 2,
            6 => 1,
            _ => return None,
        };
        for k in 0..nbytes {
            out.push(((acc >> (32 - k * 8)) & 0xFF) as u8);
        }
    }
    Some(out)
}

fn jq_utf8_lossy(bytes: &[u8]) -> String {
    let (mut out, mut i) = (String::with_capacity(bytes.len()), 0);
    while i < bytes.len() {
        match core::str::from_utf8(&bytes[i..]) {
            Ok(s) => {
                out.push_str(s);
                break;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    out.push_str(core::str::from_utf8(&bytes[i..i + valid]).unwrap_or(""));
                    i += valid;
                }
                out.push('\u{FFFD}');
                let b0 = bytes[i];
                let expect = if b0 & 0xE0 == 0xC0 {
                    2
                } else if b0 & 0xF0 == 0xE0 {
                    3
                } else if b0 & 0xF8 == 0xF0 {
                    4
                } else {
                    1
                };
                if expect > 1 && i + expect > bytes.len() {
                    break;
                }
                i += e.error_len().unwrap_or(1);
            }
        }
    }
    out
}

/// Runtime context supplied by the VM executor to native builtins.
pub(super) struct BuiltinEnv<'a> {
    pub now_secs: f64,
    pub module_meta: &'a [(String, String)],
    pub modulemeta_hook: Option<super::jq_exec::ModuleMetaHook<'a>>,
    pub input_filename: Option<&'a str>,
    pub input_line_number: i64,
    pub debug_out: &'a mut Vec<String>,
    pub cancel: Option<&'a dyn CancelToken>,
    pub uuid_counter: &'a mut u64,
    #[cfg(feature = "engine-peg")]
    pub regex_cache: &'a mut RegexCache,
    #[cfg(feature = "engine-peg")]
    pub regex_scratch: &'a mut RegexScratch,
}

pub(super) enum BuiltinOutcome {
    Value(ValueHandle),
    Backtrack,
}

#[inline]
fn require_str_or_bytes(
    h: ValueHandle,
    store: &VmStore<'_>,
    name: &str,
) -> Result<Vec<u8>, String> {
    if matches!(
        h.tag(),
        ValueTag::StrInline | ValueTag::StrSpan | ValueTag::BytesInline | ValueTag::BytesSpan
    ) {
        Ok(store.str_bytes(&h).to_vec())
    } else {
        Err(alloc::format!("{name} requires string or bytes input"))
    }
}

fn tojson_checked(
    input: ValueHandle,
    store: &mut VmStore<'_>,
    cancel: Option<&dyn CancelToken>,
) -> Result<ValueHandle, String> {
    let mut out = String::new();
    write_handle_json_checked(
        input,
        store,
        &mut out,
        MAX_GENERATED_STR_BYTES,
        MAX_BUILTIN_WORK,
        cancel,
    )?;
    Ok(store.alloc_owned_str(out.as_bytes()))
}

/// Dispatches all native jq 1.8.2 builtins.
pub(super) fn eval_native_builtin(
    name: &str,
    input: ValueHandle,
    args: &[ValueHandle],
    store: &mut VmStore<'_>,
    env: &mut BuiltinEnv<'_>,
) -> Result<BuiltinOutcome, String> {
    let input = unbox_primitive(input, store);
    if let Some(res) = try_eval_math_builtin(name, input, args, store)? {
        return Ok(BuiltinOutcome::Value(res));
    }
    let ty = type_name_of(input, store);
    if let Some(keep) = match name {
        "nulls" => Some(ty == "null"),
        "booleans" => Some(ty == "boolean"),
        "numbers" => Some(ty == "number"),
        "strings" => Some(ty == "string"),
        "arrays" => Some(ty == "array"),
        "objects" => Some(ty == "object"),
        "iterables" => Some(matches!(ty, "array" | "object")),
        "scalars" => Some(!matches!(ty, "array" | "object")),
        "values" => Some(ty != "null"),
        _ => None,
    } {
        return Ok(if keep {
            BuiltinOutcome::Value(input)
        } else {
            BuiltinOutcome::Backtrack
        });
    }

    let val = match (name, args.len()) {
        ("type", 0) => store.alloc_owned_str(ty.as_bytes()),
        ("length", 0) => eval_length(input, store)?,
        ("utf8bytelength", 0) => ValueHandle::from_i64(
            store
                .str_ref(&input)
                .ok_or_else(|| err_val(input, store, "only strings have UTF-8 byte length"))?
                .len() as i64,
        ),
        ("keys" | "keys_unsorted", 0) => eval_keys(input, name == "keys", store)?,
        ("has", 1) => eval_has(input, unbox_primitive(args[0], store), store)?,
        ("contains", 1) => {
            eval_contains(input, unbox_primitive(args[0], store), store, env.cancel)?
        }
        ("add", 0) => eval_add0(input, store)?,
        ("sort", 0) => eval_sort(input, None, store, env.cancel)?,
        ("_sort_by_impl", 1) => eval_sort(input, Some(args[0]), store, env.cancel)?,
        ("_group_by_impl", 1) => eval_group_by(input, args[0], store, env.cancel)?,
        ("unique", 0) => eval_unique(input, None, store, env.cancel)?,
        ("_unique_by_impl", 1) => eval_unique(input, Some(args[0]), store, env.cancel)?,
        ("min" | "max", 0) => eval_minmax(input, None, name == "max", store, env.cancel)?,
        ("_min_by_impl" | "_max_by_impl", 1) => eval_minmax(
            input,
            Some(args[0]),
            name == "_max_by_impl",
            store,
            env.cancel,
        )?,
        ("_flatten", 1) => eval_flatten(input, args[0], store, env.cancel)?,
        ("bsearch", 1) => eval_bsearch(input, unbox_primitive(args[0], store), store, env.cancel)?,
        ("tojson", 0) => tojson_checked(input, store, env.cancel)?,
        ("tostring", 0) => {
            if matches!(input.tag(), ValueTag::StrInline | ValueTag::StrSpan) {
                input
            } else {
                tojson_checked(input, store, env.cancel)?
            }
        }
        ("fromjson", 0) => {
            let bytes = store
                .str_ref(&input)
                .ok_or_else(|| err_val(input, store, "only strings can be parsed"))?
                .as_bytes()
                .to_vec();
            parse_json_strict_to_handle(&bytes, store)?
        }
        ("tonumber", 0) => eval_tonumber(input, store)?,
        ("explode", 0) => {
            let s = store
                .str_ref(&input)
                .ok_or_else(|| err_val(input, store, "cannot be exploded"))?;
            let cps = s
                .chars()
                .map(|c| ValueHandle::from_i64(i64::from(c as u32)))
                .collect();
            store.alloc_array(cps)
        }
        ("implode", 0) => {
            let ip = promote_container(input, store)?;
            let elems = array_elements(ip, store)
                .ok_or_else(|| String::from("implode input must be an array"))?;
            let mut s = String::with_capacity(elems.len());
            for e in elems {
                let f = handle_as_f64(e, store).ok_or_else(|| {
                    err_val(
                        e,
                        store,
                        "can't be imploded, unicode codepoint needs to be numeric",
                    )
                })?;
                if f.is_nan() {
                    return Err(String::from(
                        "number (null) can't be imploded, unicode codepoint needs to be numeric",
                    ));
                }
                s.push(if !f.is_finite() || !(0.0..=0x10FFFF as f64).contains(&f) {
                    '\u{FFFD}'
                } else {
                    char::from_u32(libm::trunc(f) as u32).unwrap_or('\u{FFFD}')
                });
            }
            store.alloc_owned_str(s.as_bytes())
        }
        ("startswith" | "endswith", 1) => {
            let arg = unbox_primitive(args[0], store);
            let (Some(a), Some(b)) = (store.str_ref(&input), store.str_ref(&arg)) else {
                return Err(alloc::format!("{name}() requires string inputs"));
            };
            ValueHandle::from_bool(if name == "startswith" {
                a.starts_with(b)
            } else {
                a.ends_with(b)
            })
        }
        ("split", 1) => {
            let arg = unbox_primitive(args[0], store);
            let (Some(a), Some(b)) = (store.str_ref(&input), store.str_ref(&arg)) else {
                return Err(String::from("split input and separator must be strings"));
            };
            let parts: Vec<String> = split_str_jq(a, b).into_iter().map(String::from).collect();
            let hs = parts
                .into_iter()
                .map(|p| store.alloc_owned_str(p.as_bytes()))
                .collect();
            store.alloc_array(hs)
        }
        ("_strindices", 1) => {
            let arg = unbox_primitive(args[0], store);
            let a = store.str_ref(&input).ok_or_else(|| {
                err_val(input, store, "cannot be searched, as it is not a string")
            })?;
            let b = store
                .str_ref(&arg)
                .ok_or_else(|| err_val(arg, store, "is not a string"))?;
            let idxs = str_indices_jq(a, b);
            store.alloc_array(idxs.into_iter().map(ValueHandle::from_i64).collect())
        }
        ("ascii_downcase" | "ascii_upcase" | "trim" | "ltrim" | "rtrim", 0) => {
            let s = store.str_ref(&input).ok_or_else(|| match name {
                "ascii_downcase" => err_val(input, store, "cannot be lowercased"),
                "ascii_upcase" => err_val(input, store, "cannot be uppercased"),
                _ => String::from("trim input must be a string"),
            })?;
            let owned = match name {
                "ascii_downcase" => s.to_ascii_lowercase(),
                "ascii_upcase" => s.to_ascii_uppercase(),
                "trim" => String::from(s.trim()),
                "ltrim" => String::from(s.trim_start()),
                _ => String::from(s.trim_end()),
            };
            store.alloc_owned_str(owned.as_bytes())
        }
        ("format", 1) => {
            let arg = unbox_primitive(args[0], store);
            let fname = store
                .str_ref(&arg)
                .ok_or_else(|| String::from("format/1 requires a string format name"))?;
            let fk = JqFormatKind::from_name(fname)
                .ok_or_else(|| alloc::format!("{fname} is not a valid format"))?;
            eval_jq_format(fk, input, store)?
        }
        ("nan", 0) => ValueHandle::from_f64(f64::NAN),
        ("infinite", 0) => ValueHandle::from_f64(f64::INFINITY),
        ("isnan" | "isinfinite" | "isnormal", 0) => {
            ValueHandle::from_bool(handle_as_f64(input, store).is_some_and(|f| match name {
                "isnan" => f.is_nan(),
                "isinfinite" => f.is_infinite(),
                _ => f.is_normal(),
            }))
        }
        ("have_decnum" | "have_literal_numbers", 0) => ValueHandle::from_bool(false),
        ("now", 0) => ValueHandle::from_f64(env.now_secs),
        ("gmtime" | "localtime", 0) => eval_gmtime(input, store)?,
        ("mktime", 0) => eval_mktime(input, store)?,
        ("strftime" | "strflocaltime", 1) => {
            eval_strftime(input, unbox_primitive(args[0], store), store, name)?
        }
        ("strptime", 1) => eval_strptime(input, unbox_primitive(args[0], store), store)?,
        ("fromrfc3339", 0) => eval_fromrfc3339(input, store)?,
        ("torfc3339", 0) => eval_torfc3339(input, store)?,
        ("uuid_v4" | "uuid_v7", 0) => {
            eval_uuid(name == "uuid_v7", env.now_secs, env.uuid_counter, store)
        }
        ("debug" | "stderr", 0) => {
            env.debug_out.push(handle_to_json(input, store));
            input
        }
        ("builtins", 0) => {
            let hs = crate::ir::JQ_BUILTIN_NAMES
                .iter()
                .map(|s| store.alloc_owned_str(s.as_bytes()))
                .collect();
            store.alloc_array(hs)
        }
        ("modulemeta", 0) => {
            let mname =
                String::from(store.str_ref(&input).ok_or_else(|| {
                    String::from("modulemeta input module name must be a string")
                })?);
            if let Some((_, meta_json)) = env.module_meta.iter().find(|(k, _)| *k == mname) {
                parse_json_strict_to_handle(meta_json.as_bytes(), store)?
            } else if let Some(hook) = env.modulemeta_hook {
                parse_json_strict_to_handle(hook(&mname)?.as_bytes(), store)?
            } else {
                return Err(alloc::format!("module not found: {mname}"));
            }
        }
        ("get_search_list", 0) => store.alloc_array(Vec::new()),
        ("get_prog_origin" | "get_jq_origin", 0) => store.alloc_owned_str(b""),
        ("input_filename", 0) => env
            .input_filename
            .map_or(ValueHandle::NULL, |f| store.alloc_owned_str(f.as_bytes())),
        ("input_line_number", 0) => ValueHandle::from_i64(env.input_line_number),
        ("hex_encode" | "base64url_encode" | "md5" | "sha256", 0) => {
            let raw = require_str_or_bytes(input, store, name)?;
            let out = match name {
                "hex_encode" => bytes_to_hex(&raw),
                "base64url_encode" => B64_URL.encode(&raw),
                "md5" => bytes_to_hex(&md5_bytes(&raw)),
                _ => bytes_to_hex(&sha256_bytes(&raw)),
            };
            store.alloc_owned_str(out.as_bytes())
        }
        ("hex_decode" | "base64url_decode", 0) => {
            let s = store
                .str_ref(&input)
                .ok_or_else(|| alloc::format!("{name} requires string input"))?;
            let dec = if name == "hex_decode" {
                hex_decode_bytes(s.as_bytes()).map_err(String::from)?
            } else {
                B64_URL
                    .decode(s)
                    .map_err(|_| String::from("invalid base64url data"))?
            };
            store.alloc_owned_bytes(&dec)
        }
        ("_match_impl", 3) => eval_match_impl(
            input,
            unbox_primitive(args[0], store),
            unbox_primitive(args[1], store),
            unbox_primitive(args[2], store),
            store,
            env,
        )?,
        _ => return Err(alloc::format!("unknown builtin {name}/{}", args.len())),
    };
    Ok(BuiltinOutcome::Value(val))
}

fn eval_length(input: ValueHandle, store: &mut VmStore<'_>) -> Result<ValueHandle, String> {
    if let Some(abs) = abs_exact(input, store) {
        return Ok(abs);
    }
    match input.tag() {
        ValueTag::Null | ValueTag::Absent => Ok(ValueHandle::from_i64(0)),
        ValueTag::Bool => Err(err_val(input, store, "has no length")),
        ValueTag::StrInline | ValueTag::StrSpan => Ok(ValueHandle::from_i64(
            store.str_ref(&input).unwrap_or("").chars().count() as i64,
        )),
        ValueTag::BytesInline | ValueTag::BytesSpan => {
            Ok(ValueHandle::from_i64(store.str_bytes(&input).len() as i64))
        }
        ValueTag::TreeNode => input
            .as_tree_node()
            .and_then(|(tid, nidx)| tree_container_len(store.tape(tid)?, nidx as usize))
            .map(|n| ValueHandle::from_i64(n as i64))
            .ok_or_else(|| err_val(input, store, "has no length")),
        _ => {
            let ip = promote_container(input, store)?;
            match arena_kind(ip, store) {
                Some(ArenaSlotKind::Array(v)) => Ok(ValueHandle::from_i64(v.len() as i64)),
                Some(ArenaSlotKind::Object(o)) => Ok(ValueHandle::from_i64(o.entries.len() as i64)),
                _ => Err(err_val(ip, store, "has no length")),
            }
        }
    }
}

fn eval_keys(
    input: ValueHandle,
    sorted: bool,
    store: &mut VmStore<'_>,
) -> Result<ValueHandle, String> {
    if let Some((tid, nidx)) = input.as_tree_node() {
        let fast = store.tape(tid).and_then(|tape| {
            let nodes = tape.nodes();
            let node = *nodes.get(nidx as usize)?;
            let end = (nidx as usize)
                .saturating_add(node.n() as usize)
                .min(nodes.len());
            match node.kind() {
                Some(NodeKind::Array) => Some(Ok(tree_container_len(tape, nidx as usize)?)),
                Some(NodeKind::Object) => {
                    let (mut cur, mut kidxs) = (nidx as usize + 1, Vec::new());
                    while cur + 1 < end {
                        kidxs.push(cur as u32);
                        cur = tape_next_sibling(nodes, cur + 1);
                    }
                    Some(Err(kidxs))
                }
                _ => None,
            }
        });
        if let Some(res) = fast {
            return Ok(match res {
                Ok(len) => {
                    store.alloc_array((0..len).map(|i| ValueHandle::from_i64(i as i64)).collect())
                }
                Err(kidxs) => {
                    let mut ks: Vec<_> = kidxs
                        .into_iter()
                        .map(|k| store.tree_node_to_handle(tid, k))
                        .collect();
                    if sorted {
                        ks.sort_by(|&a, &b| store.str_bytes(&a).cmp(store.str_bytes(&b)));
                    }
                    store.alloc_array(ks)
                }
            });
        }
    }
    let ip = promote_container(input, store)?;
    match arena_kind(ip, store) {
        Some(ArenaSlotKind::Array(v)) => Ok(store.alloc_array(
            (0..v.len())
                .map(|i| ValueHandle::from_i64(i as i64))
                .collect(),
        )),
        Some(ArenaSlotKind::Object(o)) => {
            let mut ks: Vec<_> = o.entries.iter().map(|&(k, _)| k).collect();
            if sorted {
                ks.sort_by(|&a, &b| store.str_bytes(&a).cmp(store.str_bytes(&b)));
            }
            Ok(store.alloc_array(ks))
        }
        _ => Err(err_val(ip, store, "has no keys")),
    }
}

fn eval_uuid(v7: bool, now_secs: f64, counter: &mut u64, store: &mut VmStore<'_>) -> ValueHandle {
    *counter = counter.wrapping_add(1);
    let mut s = (*counter).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ now_secs.to_bits();
    let mut next64 = || -> u64 {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let (mut hi, mut lo) = (next64(), next64());
    hi = if v7 {
        let ms = if now_secs > 0.0 {
            (now_secs * 1000.0) as u64
        } else {
            1_700_000_000_000u64
        };
        (ms << 16) | 0x7000 | (hi & 0x0FFF)
    } else {
        (hi & !0xF000) | 0x4000
    };
    lo = (lo & 0x3FFF_FFFF_FFFF_FFFF) | 0x8000_0000_0000_0000;
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&hi.to_be_bytes());
    bytes[8..].copy_from_slice(&lo.to_be_bytes());
    let mut out = String::with_capacity(36);
    for (i, b) in bytes.iter().enumerate() {
        if matches!(i, 4 | 6 | 8 | 10) {
            out.push('-');
        }
        let _ = write!(out, "{b:02x}");
    }
    store.alloc_owned_str(out.as_bytes())
}

fn eval_has(
    input: ValueHandle,
    key: ValueHandle,
    store: &mut VmStore<'_>,
) -> Result<ValueHandle, String> {
    if matches!(input.tag(), ValueTag::Null | ValueTag::Absent) {
        return Ok(ValueHandle::from_bool(false));
    }
    let ty = type_name_of(input, store);
    let bad = || {
        alloc::format!(
            "Cannot check whether {ty} has a {} key",
            type_name_of(key, store)
        )
    };
    match ty {
        "object" => {
            if !matches!(key.tag(), ValueTag::StrInline | ValueTag::StrSpan) {
                return Err(bad());
            }
            let kb = store.str_bytes(&key).to_vec();
            let found = if let Some((tid, nidx)) = input.as_tree_node() {
                tree_field_lookup(store, tid, nidx, &kb).is_some()
            } else {
                let ip = promote_container(input, store)?;
                store
                    .get_object_field(ip.arena_slot().unwrap(), &kb)
                    .is_some()
            };
            Ok(ValueHandle::from_bool(found))
        }
        "array" => {
            let f = handle_as_f64(key, store).ok_or_else(bad)?;
            if !f.is_finite() || f < 0.0 {
                return Ok(ValueHandle::from_bool(false));
            }
            let len = if let Some((tid, nidx)) = input.as_tree_node() {
                store
                    .tape(tid)
                    .and_then(|t| tree_container_len(t, nidx as usize))
                    .unwrap_or(0)
            } else {
                let ip = promote_container(input, store)?;
                match arena_kind(ip, store) {
                    Some(ArenaSlotKind::Array(v)) => v.len(),
                    _ => 0,
                }
            };
            Ok(ValueHandle::from_bool((libm::trunc(f) as usize) < len))
        }
        _ => Err(bad()),
    }
}

fn eval_contains(
    a: ValueHandle,
    b: ValueHandle,
    store: &mut VmStore<'_>,
    cancel: Option<&dyn CancelToken>,
) -> Result<ValueHandle, String> {
    let (ap, bp) = (promote_container(a, store)?, promote_container(b, store)?);
    Ok(ValueHandle::from_bool(contains_iter(
        ap, bp, store, cancel,
    )?))
}

/// Strictly iterative `contains` checker (no recursion, enforces `MAX_JSON_DEPTH`, work budget, cancel).
fn contains_iter(
    root_a: ValueHandle,
    root_b: ValueHandle,
    store: &mut VmStore<'_>,
    cancel: Option<&dyn CancelToken>,
) -> Result<bool, String> {
    enum Frame {
        Arr(Vec<ValueHandle>, Vec<ValueHandle>, usize, usize, usize),
        Obj(u32, Vec<(Vec<u8>, ValueHandle)>, usize, usize),
    }
    let (ta0, tb0) = (type_name_of(root_a, store), type_name_of(root_b, store));
    if ta0 != tb0 || (ta0 == "boolean" && !jq_equal_checked(root_a, root_b, store, cancel)?) {
        return Err(err_bin(
            root_a,
            root_b,
            store,
            "cannot have their containment checked",
        ));
    }
    let (mut stack, mut cur, mut work) = (Vec::new(), (root_a, root_b, 0usize), 0usize);

    loop {
        check_work(
            &mut work,
            MAX_BUILTIN_WORK,
            cancel,
            "Containment work budget exceeded",
        )?;
        let (a, b, depth) = cur;
        if depth > MAX_JSON_DEPTH {
            return Err(String::from("Containment check too deep"));
        }
        let (a, b) = (promote_container(a, store)?, promote_container(b, store)?);
        let ta = type_name_of(a, store);
        let immediate = if ta != type_name_of(b, store) {
            Some(false)
        } else {
            match ta {
                "string" => Some(
                    store
                        .str_ref(&a)
                        .unwrap_or("")
                        .contains(store.str_ref(&b).unwrap_or("")),
                ),
                "array" => {
                    let (ea, eb) = (
                        array_elements(a, store).unwrap_or_default(),
                        array_elements(b, store).unwrap_or_default(),
                    );
                    if eb.is_empty() {
                        Some(true)
                    } else if ea.is_empty() {
                        Some(false)
                    } else {
                        cur = (ea[0], eb[0], depth + 1);
                        stack.push(Frame::Arr(ea, eb, 0, 0, depth + 1));
                        None
                    }
                }
                "object" => {
                    let bs: Vec<(Vec<u8>, ValueHandle)> = match arena_kind(b, store) {
                        Some(ArenaSlotKind::Object(o)) => o
                            .entries
                            .iter()
                            .map(|&(k, v)| (store.str_bytes(&k).to_vec(), v))
                            .collect(),
                        _ => Vec::new(),
                    };
                    if bs.is_empty() {
                        Some(true)
                    } else {
                        let a_slot = a.arena_slot().unwrap();
                        if let Some(av) = store.get_object_field(a_slot, &bs[0].0) {
                            cur = (av, bs[0].1, depth + 1);
                            stack.push(Frame::Obj(a_slot, bs, 0, depth + 1));
                            None
                        } else {
                            Some(false)
                        }
                    }
                }
                _ => Some(jq_equal_checked(a, b, store, cancel)?),
            }
        };

        let Some(mut res) = immediate else {
            continue;
        };
        loop {
            match stack.last_mut() {
                None => return Ok(res),
                Some(Frame::Arr(ea, eb, bi, ai, d)) => {
                    if res {
                        *bi += 1;
                        if *bi >= eb.len() {
                            stack.pop();
                        } else {
                            *ai = 0;
                            cur = (ea[0], eb[*bi], *d);
                            break;
                        }
                    } else {
                        *ai += 1;
                        if *ai >= ea.len() {
                            stack.pop();
                        } else {
                            cur = (ea[*ai], eb[*bi], *d);
                            break;
                        }
                    }
                }
                Some(Frame::Obj(a_slot, bs, idx, d)) => {
                    if !res {
                        stack.pop();
                    } else {
                        *idx += 1;
                        if *idx >= bs.len() {
                            stack.pop();
                        } else if let Some(av) = store.get_object_field(*a_slot, &bs[*idx].0) {
                            cur = (av, bs[*idx].1, *d);
                            break;
                        } else {
                            stack.pop();
                            res = false;
                        }
                    }
                }
            }
        }
    }
}

fn eval_add0(input: ValueHandle, store: &mut VmStore<'_>) -> Result<ValueHandle, String> {
    let ip = promote_container(input, store)?;
    let elems: Vec<ValueHandle> = match arena_kind(ip, store) {
        Some(ArenaSlotKind::Array(v)) => v.clone(),
        Some(ArenaSlotKind::Object(o)) => o.entries.iter().map(|&(_, v)| v).collect(),
        _ => {
            return Err(alloc::format!(
                "Cannot iterate over {}",
                err_val(ip, store, "")
            ));
        }
    };
    let mut acc = ValueHandle::NULL;
    for e in elems {
        acc = eval_jq_add(acc, e, store)?;
    }
    Ok(acc)
}

fn sort_checked_pairs(
    pairs: &mut [(ValueHandle, ValueHandle)],
    store: &VmStore<'_>,
    cancel: Option<&dyn CancelToken>,
) -> Result<(), String> {
    let mut err: Option<String> = None;
    pairs.sort_by(|a, b| {
        if err.is_some() {
            return Ordering::Equal;
        }
        cmp_jq_checked(a.1, b.1, store, cancel).unwrap_or_else(|e| {
            err = Some(e);
            Ordering::Equal
        })
    });
    err.map_or(Ok(()), Err)
}

fn extract_array_pairs(
    input: ValueHandle,
    keys_opt: Option<ValueHandle>,
    verb: &str,
    store: &mut VmStore<'_>,
) -> Result<Vec<(ValueHandle, ValueHandle)>, String> {
    let ip = promote_container(input, store)?;
    let elems = array_elements(ip, store).ok_or_else(|| {
        err_val(
            ip,
            store,
            &alloc::format!("cannot be {verb}, as it is not an array"),
        )
    })?;
    let keys = match keys_opt {
        Some(kh) => array_elements(promote_container(kh, store)?, store).unwrap_or_default(),
        None => elems.clone(),
    };
    Ok(elems.into_iter().zip(keys).collect())
}

fn eval_sort(
    input: ValueHandle,
    keys_opt: Option<ValueHandle>,
    store: &mut VmStore<'_>,
    cancel: Option<&dyn CancelToken>,
) -> Result<ValueHandle, String> {
    let mut pairs = extract_array_pairs(input, keys_opt, "sorted", store)?;
    sort_checked_pairs(&mut pairs, store, cancel)?;
    Ok(store.alloc_array(pairs.into_iter().map(|(e, _)| e).collect()))
}

fn eval_group_by(
    input: ValueHandle,
    keys_h: ValueHandle,
    store: &mut VmStore<'_>,
    cancel: Option<&dyn CancelToken>,
) -> Result<ValueHandle, String> {
    let mut pairs = extract_array_pairs(input, Some(keys_h), "grouped", store)?;
    sort_checked_pairs(&mut pairs, store, cancel)?;
    let (mut groups, mut cur_group, mut cur_key) = (Vec::new(), Vec::new(), None);
    for (e, k) in pairs {
        if let Some(ck) = cur_key
            && cmp_jq_checked(ck, k, store, cancel)? != Ordering::Equal
        {
            groups.push(store.alloc_array(core::mem::take(&mut cur_group)));
            cur_key = Some(k);
        } else if cur_key.is_none() {
            cur_key = Some(k);
        }
        cur_group.push(e);
    }
    if !cur_group.is_empty() {
        groups.push(store.alloc_array(cur_group));
    }
    Ok(store.alloc_array(groups))
}

fn eval_unique(
    input: ValueHandle,
    keys_opt: Option<ValueHandle>,
    store: &mut VmStore<'_>,
    cancel: Option<&dyn CancelToken>,
) -> Result<ValueHandle, String> {
    let mut pairs = extract_array_pairs(input, keys_opt, "sorted", store)?;
    sort_checked_pairs(&mut pairs, store, cancel)?;
    let (mut out, mut prev) = (Vec::new(), None);
    for (e, k) in pairs {
        if prev.is_none_or(|pk| {
            cmp_jq_checked(pk, k, store, cancel).is_ok_and(|o| o != Ordering::Equal)
        }) {
            out.push(e);
            prev = Some(k);
        }
    }
    Ok(store.alloc_array(out))
}

fn eval_minmax(
    input: ValueHandle,
    keys_opt: Option<ValueHandle>,
    is_max: bool,
    store: &mut VmStore<'_>,
    cancel: Option<&dyn CancelToken>,
) -> Result<ValueHandle, String> {
    let pairs = extract_array_pairs(input, keys_opt, "sorted", store)?;
    if pairs.is_empty() {
        return Ok(ValueHandle::NULL);
    }
    let mut best = 0usize;
    for i in 1..pairs.len() {
        let o = cmp_jq_checked(pairs[i].1, pairs[best].1, store, cancel)?;
        if (is_max && o != Ordering::Less) || (!is_max && o == Ordering::Less) {
            best = i;
        }
    }
    Ok(pairs[best].0)
}

fn eval_flatten(
    input: ValueHandle,
    depth_h: ValueHandle,
    store: &mut VmStore<'_>,
    cancel: Option<&dyn CancelToken>,
) -> Result<ValueHandle, String> {
    let ip = promote_container(input, store)?;
    if ip.tag() != ValueTag::ArenaArr {
        return Err(err_val(ip, store, "cannot be flattened"));
    }
    let d_f = handle_as_f64(depth_h, store).unwrap_or(-1.0);
    let max_d = if d_f < 0.0 || d_f.is_infinite() {
        usize::MAX
    } else {
        libm::trunc(d_f) as usize
    };
    let (mut out, mut work, mut steps) = (Vec::new(), vec![(ip, max_d, true)], 0usize);
    while let Some((h, rem, expand)) = work.pop() {
        check_work(
            &mut steps,
            MAX_BUILTIN_WORK,
            cancel,
            "flatten work budget exceeded",
        )?;
        if expand {
            let elems = array_elements(h, store).unwrap_or_default();
            if work.len().saturating_add(elems.len()) > MAX_FLATTEN_ELEMS {
                return Err(String::from("flatten result exceeds memory limit"));
            }
            let shared = h.arena_slot().is_some_and(|s| store.arena.is_shared(s));
            for e in elems.into_iter().rev() {
                if shared {
                    store.mark_shared(e);
                }
                if rem > 0 && type_name_of(e, store) == "array" {
                    work.push((promote_container(e, store)?, rem - 1, true));
                } else {
                    work.push((e, 0, false));
                }
            }
        } else {
            if out.len() >= MAX_FLATTEN_ELEMS {
                return Err(String::from("flatten result exceeds memory limit"));
            }
            out.push(h);
        }
    }
    Ok(store.alloc_array(out))
}

fn eval_bsearch(
    input: ValueHandle,
    target: ValueHandle,
    store: &mut VmStore<'_>,
    cancel: Option<&dyn CancelToken>,
) -> Result<ValueHandle, String> {
    let ip = promote_container(input, store)?;
    let elems =
        array_elements(ip, store).ok_or_else(|| err_val(ip, store, "cannot be searched from"))?;
    let (mut lo, mut hi) = (0usize, elems.len());
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        match cmp_jq_checked(elems[mid], target, store, cancel)? {
            Ordering::Equal => return Ok(ValueHandle::from_i64(mid as i64)),
            Ordering::Less => lo = mid + 1,
            Ordering::Greater => hi = mid,
        }
    }
    Ok(ValueHandle::from_i64(-1 - (lo as i64)))
}

fn eval_tonumber(input: ValueHandle, store: &mut VmStore<'_>) -> Result<ValueHandle, String> {
    if type_name_of(input, store) == "number" {
        return Ok(input);
    }
    let bad = || err_val(input, store, "cannot be parsed as a number");
    let s = store.str_ref(&input).ok_or_else(bad)?;
    let b = s.as_bytes();
    if b.is_empty()
        || b.contains(&0)
        || b[0].is_ascii_whitespace()
        || b[b.len() - 1].is_ascii_whitespace()
    {
        return Err(bad());
    }
    let (neg, mut i) = match b[0] {
        b'-' => (true, 1),
        b'+' => (false, 1),
        _ => (false, 0),
    };
    let rest = &s[i..];
    if rest.eq_ignore_ascii_case("nan") {
        return Ok(ValueHandle::from_f64(f64::NAN));
    }
    if rest.eq_ignore_ascii_case("inf") || rest.eq_ignore_ascii_case("infinity") {
        return Ok(ValueHandle::from_f64(if neg {
            -f64::MAX
        } else {
            f64::MAX
        }));
    }
    let skip_digits = |p: &mut usize| {
        let s0 = *p;
        while *p < b.len() && b[*p].is_ascii_digit() {
            *p += 1;
        }
        *p > s0
    };
    let has_int = skip_digits(&mut i);
    let (mut is_float, mut has_frac) = (false, false);
    if b.get(i) == Some(&b'.') {
        (is_float, i) = (true, i + 1);
        has_frac = skip_digits(&mut i);
    }
    if !has_int && !has_frac {
        return Err(bad());
    }
    if matches!(b.get(i), Some(b'e' | b'E')) {
        (is_float, i) = (true, i + 1);
        if matches!(b.get(i), Some(b'+' | b'-')) {
            i += 1;
        }
        if !skip_digits(&mut i) {
            return Err(bad());
        }
    }
    if i != b.len() {
        return Err(bad());
    }
    if !is_float {
        let num_str = s.strip_prefix('+').unwrap_or(s);
        if let Ok(iv) = num_str.parse::<i64>() {
            return Ok(ValueHandle::from_i64(iv));
        }
        if let Some(bi) = BigIntVal::parse_decimal_ascii(num_str) {
            return Ok(store.alloc_bigint(bi));
        }
    }
    let f = s.parse::<f64>().map_err(|_| bad())?;
    Ok(ValueHandle::from_f64(if !f.is_infinite() {
        f
    } else if f.is_sign_negative() {
        -f64::MAX
    } else {
        f64::MAX
    }))
}

fn split_str_jq<'a>(s: &'a str, sep: &str) -> Vec<&'a str> {
    if sep.is_empty() {
        s.char_indices()
            .map(|(i, c)| &s[i..i + c.len_utf8()])
            .collect()
    } else if s.is_empty() {
        Vec::new()
    } else {
        s.split(sep).collect()
    }
}

fn str_indices_jq(s: &str, needle: &str) -> Vec<i64> {
    if needle.is_empty() {
        return Vec::new();
    }
    s.char_indices()
        .enumerate()
        .filter_map(|(cp, (bp, _))| s[bp..].starts_with(needle).then_some(cp as i64))
        .collect()
}

/// Strict RFC 8259 JSON parser converting UTF-8 JSON bytes into a [`ValueHandle`].
pub fn parse_json_strict_to_handle(
    src: &[u8],
    store: &mut VmStore<'_>,
) -> Result<ValueHandle, String> {
    #[cfg(feature = "fmt-json")]
    {
        let bytes = src.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(src);
        let opts = crate::formats::json::ParseOptions {
            max_depth: MAX_JSON_DEPTH,
            ..crate::formats::json::ParseOptions::default()
        };
        let tape = crate::formats::json::build_with_options(bytes, opts).map_err(|e| {
            let (mut line, mut col) = (1usize, 1usize);
            for &b in &bytes[..(e.offset as usize).min(bytes.len())] {
                if b == b'\n' {
                    (line, col) = (line + 1, 1);
                } else {
                    col += 1;
                }
            }
            if matches!(e.kind, crate::model::ParseErrorKind::DepthExceeded) {
                alloc::format!("line {line}, column {col}: Exceeds the depth limit")
            } else {
                alloc::format!("line {line}, column {col}: {:?}", e.kind)
            }
        })?;
        store
            .promote_tape_node_owned(&tape, 0)
            .map_err(String::from)
    }
    #[cfg(not(feature = "fmt-json"))]
    {
        let _ = (src, store);
        Err(String::from(
            "JSON parsing requires the `fmt-json` crate feature",
        ))
    }
}

#[cfg(feature = "engine-peg")]
fn alloc_match_obj(store: &mut VmStore<'_>, fields: [(&[u8], ValueHandle); 4]) -> ValueHandle {
    let entries = fields
        .into_iter()
        .map(|(k, v)| (store.alloc_owned_str(k), v))
        .collect();
    store.alloc_object(entries)
}

#[cfg(feature = "engine-peg")]
fn eval_match_impl(
    input: ValueHandle,
    re_h: ValueHandle,
    flags_h: ValueHandle,
    is_test_h: ValueHandle,
    store: &mut VmStore<'_>,
    env: &mut BuiltinEnv<'_>,
) -> Result<ValueHandle, String> {
    let hay = String::from(
        store
            .str_ref(&input)
            .ok_or_else(|| err_val(input, store, "cannot be matched, as it is not a string"))?,
    );
    let pat = store
        .str_ref(&re_h)
        .ok_or_else(|| err_val(re_h, store, "is not a string"))?;
    let flags = if matches!(flags_h.tag(), ValueTag::Null | ValueTag::Absent) {
        ""
    } else {
        store
            .str_ref(&flags_h)
            .ok_or_else(|| err_val(flags_h, store, "is not a string"))?
    };
    let is_test = is_truthy(is_test_h, store);

    let (mut global, mut ignore_empty, mut ci, mut dot_all, mut extended) =
        (false, false, false, false, false);
    for ch in flags.chars() {
        match ch {
            'g' => global = true,
            'n' => ignore_empty = true,
            'i' => ci = true,
            'm' | 'p' => dot_all = true,
            'x' => extended = true,
            's' | 'l' => {}
            _ => return Err(alloc::format!("{flags} is not a valid modifier string")),
        }
    }

    let translated = translate_onig_pattern(pat, extended);
    let opts = RegexOptions {
        unicode: true,
        case_insensitive: ci,
        multi_line: false,
        dot_matches_new_line: dot_all,
        ..RegexOptions::default()
    };
    let regex = env
        .regex_cache
        .get_or_compile(&translated, &opts)
        .map_err(|e| alloc::format!("regex compile error: {e}"))?;

    if is_test && !ignore_empty {
        return Ok(ValueHandle::from_bool(
            regex.is_match(hay.as_bytes(), env.regex_scratch),
        ));
    }

    let (hay_bytes, is_ascii) = (hay.as_bytes(), hay.is_ascii());
    let b2c: Vec<usize> = if is_ascii {
        Vec::new()
    } else {
        let (mut tbl, mut ci_idx) = (vec![0usize; hay_bytes.len() + 1], 0usize);
        for (bi, ch) in hay.char_indices() {
            tbl[bi] = ci_idx;
            ci_idx += 1;
            tbl[bi + 1..bi + ch.len_utf8()].fill(ci_idx);
        }
        tbl[hay_bytes.len()] = ci_idx;
        tbl
    };
    let to_char = |bi: usize| if is_ascii { bi } else { b2c[bi] };

    let (mut matches, mut pos, mut caps) = (Vec::new(), 0usize, Vec::new());
    while pos <= hay_bytes.len()
        && regex.captures_at(hay_bytes, pos, false, env.regex_scratch, &mut caps)
        && let Some(&Some((ms, me))) = caps.first()
    {
        let is_empty = ms == me;
        if !(ignore_empty && is_empty) {
            if is_test {
                return Ok(ValueHandle::from_bool(true));
            }
            let (cs, ce) = (to_char(ms), to_char(me));
            let m_str = store.alloc_owned_str(&hay_bytes[ms..me]);
            let cap_hs: Vec<_> = caps
                .iter()
                .enumerate()
                .skip(1)
                .map(|(gi, sp)| {
                    let (off_h, len_h, str_h) = match *sp {
                        Some((gs, ge)) => {
                            let (gcs, gce) = (to_char(gs), to_char(ge));
                            (
                                ValueHandle::from_i64(gcs as i64),
                                ValueHandle::from_i64((gce - gcs) as i64),
                                store.alloc_owned_str(&hay_bytes[gs..ge]),
                            )
                        }
                        None => (
                            ValueHandle::from_i64(-1),
                            ValueHandle::from_i64(0),
                            ValueHandle::NULL,
                        ),
                    };
                    let name_h = regex
                        .group_name(gi)
                        .map_or(ValueHandle::NULL, |g| store.alloc_owned_str(g.as_bytes()));
                    alloc_match_obj(
                        store,
                        [
                            (b"offset", off_h),
                            (b"length", len_h),
                            (b"string", str_h),
                            (b"name", name_h),
                        ],
                    )
                })
                .collect();
            let caps_arr = store.alloc_array(cap_hs);
            matches.push(alloc_match_obj(
                store,
                [
                    (b"offset", ValueHandle::from_i64(cs as i64)),
                    (b"length", ValueHandle::from_i64((ce - cs) as i64)),
                    (b"string", m_str),
                    (b"captures", caps_arr),
                ],
            ));
        }
        if !global {
            break;
        }
        pos = if is_empty {
            if me >= hay_bytes.len() {
                break;
            }
            me + hay[me..].chars().next().map_or(1, char::len_utf8)
        } else {
            me
        };
    }

    Ok(if is_test {
        ValueHandle::from_bool(false)
    } else {
        store.alloc_array(matches)
    })
}

#[cfg(feature = "engine-peg")]
fn translate_onig_pattern(pat: &str, extended: bool) -> String {
    let mut out = String::with_capacity(pat.len() + 8);
    if extended {
        out.push_str("(?x)");
    }
    let b = pat.as_bytes();
    let (mut i, mut depth, mut first) = (0usize, 0usize, false);
    while i < b.len() {
        if b[i] == b'\\' && i + 1 < b.len() {
            first = false;
            match b[i + 1] {
                b'R' if depth == 0 => {
                    out.push_str("(?:\\r\\n|[\\n\\x0B\\x0C\\r\\u{0085}\\u{2028}\\u{2029}])");
                    i += 2;
                    continue;
                }
                b'h' => {
                    out.push_str(if depth > 0 {
                        "0-9A-Fa-f"
                    } else {
                        "[0-9A-Fa-f]"
                    });
                    i += 2;
                    continue;
                }
                b'H' => {
                    out.push_str("[^0-9A-Fa-f]");
                    i += 2;
                    continue;
                }
                b'p' | b'P'
                    if pat[i + 2..].starts_with('{')
                        && let Some(rel) = pat[i + 3..].find('}') =>
                {
                    let (neg, raw) = (b[i + 1] == b'P', &pat[i + 3..i + 3 + rel]);
                    let (eff_neg, prop) = raw.strip_prefix('^').map_or((neg, raw), |p| (!neg, p));
                    match (eff_neg, prop) {
                        (false, "Word") => out.push_str("\\w"),
                        (true, "Word") => out.push_str("\\W"),
                        (false, "In_Basic_Latin") => out.push_str("[\\x00-\\x7F]"),
                        (true, "In_Basic_Latin") => out.push_str("[^\\x00-\\x7F]"),
                        _ => {
                            let _ = write!(out, "\\{}{{{prop}}}", if eff_neg { 'P' } else { 'p' });
                        }
                    }
                    i += 4 + rel;
                    continue;
                }
                _ => {
                    out.push('\\');
                    let ch = pat[i + 1..].chars().next().unwrap();
                    out.push(ch);
                    i += 1 + ch.len_utf8();
                    continue;
                }
            }
        }
        if depth > 0 {
            if b[i] == b'['
                && b.get(i + 1) == Some(&b':')
                && let Some(end) = pat[i + 2..].find(":]")
            {
                out.push_str(&pat[i..i + 4 + end]);
                (i, first) = (i + 4 + end, false);
                continue;
            }
            if b[i] == b'[' {
                (depth, first) = (depth + 1, true);
            } else if b[i] == b']' && !first {
                depth -= 1;
            } else if !(first && b[i] == b'^') {
                first = false;
            }
        } else if b[i] == b'[' {
            (depth, first) = (1, true);
        }
        let ch = pat[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

#[cfg(not(feature = "engine-peg"))]
fn eval_match_impl(
    _input: ValueHandle,
    _re_h: ValueHandle,
    _flags_h: ValueHandle,
    _is_test_h: ValueHandle,
    _store: &mut VmStore<'_>,
    _env: &mut BuiltinEnv<'_>,
) -> Result<ValueHandle, String> {
    Err(String::from(
        "regex builtins require the `engine-peg` crate feature",
    ))
}
