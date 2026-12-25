//! Iterative stack-safe JSON serialization and short diagnostic formatting for VM values.

use alloc::string::String;
use alloc::{vec, vec::Vec};
use core::fmt::Write as _;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64_STD;

use crate::engine::eval_ops::decimal_to_f64;
use crate::engine::stdlib::civil_from_days;
use crate::host::CancelToken;
use crate::model::columnar::{TimeUnit, VariantRef, decode_variant_framed};
use crate::model::{NodeKind as NK, TreeTape, node_flags};

use super::super::store::{
    MAX_JSON_DEPTH, VmStore, decode_tree_scalar_inline, tape_key_bytes, tape_next_sibling,
    tree_object_pairs,
};
use super::super::value::{ArenaSlotKind as ASK, ValueHandle as VH, ValueHandle, ValueTag as VT};
use super::{arena_kind, check_work};

/// Converts a [`ValueHandle`] to canonical jq JSON text (iterative, stack-safe up to 10,000 depth).
pub fn handle_to_json(h: ValueHandle, store: &VmStore<'_>) -> String {
    let mut out = String::new();
    let _ = write_handle_json_checked(h, store, &mut out, usize::MAX, usize::MAX, None);
    out
}

pub(crate) fn format_json_short(h: VH, store: &VmStore<'_>) -> String {
    let mut s = String::with_capacity(48);
    let trunc = write_handle_json_checked(h, store, &mut s, 64, 256, None).is_err();
    if !trunc && s.len() <= 28 {
        return s;
    }
    fn trim(text: &str, max: usize) -> &str {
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
            alloc::format!("\"{}...\"", trim(inner, 24))
        };
    }
    let close = match s.as_bytes().first() {
        Some(b'{') => "}",
        Some(b'[') => "]",
        _ => "",
    };
    alloc::format!("{}...{close}", trim(&s, 25))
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
    } else if f == 0.0 {
        out.push('0');
    } else {
        let abs = libm::fabs(f);
        if libm::trunc(f) == f && abs < 9_007_199_254_740_992.0 {
            let _ = write!(out, "{}", f as i64);
        } else if !(1e-4..1e21).contains(&abs)
            && let Some((mant, exp)) = alloc::format!("{f:e}").split_once('e')
        {
            out.push_str(mant);
            out.push('e');
            if !exp.starts_with('-') {
                out.push('+');
            }
            out.push_str(exp);
        } else {
            let _ = write!(out, "{f}");
        }
    }
}

fn write_scalar_handle_json(h: VH, store: &VmStore<'_>, out: &mut String) -> Result<(), String> {
    match h.tag() {
        VT::Null | VT::Absent => out.push_str("null"),
        VT::Bool => out.push_str(if h.as_bool().unwrap_or(false) {
            "true"
        } else {
            "false"
        }),
        VT::Int => {
            let _ = write!(out, "{}", h.as_i64().unwrap_or(0));
        }
        VT::UInt => {
            let _ = write!(out, "{}", h.as_u64().unwrap_or(0));
        }
        VT::Float => write_f64_json(h.as_f64().unwrap_or(0.0), out),
        VT::Decimal64 => {
            let (v, _, s) = h.as_decimal64().unwrap_or((0, 18, 0));
            write_f64_json(decimal_to_f64(i128::from(v), s), out);
        }
        VT::StrInline | VT::StrSpan => write_json_str(store.str_bytes(&h), out),
        VT::BytesInline | VT::BytesSpan => {
            write_json_str(B64_STD.encode(store.str_bytes(&h)).as_bytes(), out)
        }
        VT::ArenaBigInt => match arena_kind(h, store) {
            Some(ASK::BigInt(bi)) => {
                out.push_str(&bi.try_to_decimal_string().map_err(String::from)?)
            }
            _ => out.push('0'),
        },
        VT::ArenaDecimal128 => match arena_kind(h, store) {
            Some(&ASK::Decimal128 { value, scale, .. }) => {
                write_f64_json(decimal_to_f64(value, scale), out)
            }
            _ => out.push('0'),
        },
        VT::Date32 => {
            let (y, m, d) = civil_from_days(h.as_date32().unwrap_or(0));
            let _ = write!(out, "\"{y:04}-{m:02}-{d:02}\"");
        }
        VT::Timestamp64 => {
            let (t, _, _) = h.as_timestamp64().unwrap_or((0, 0, TimeUnit::Microsecond));
            let _ = write!(out, "{t}");
        }
        _ => out.push_str("null"),
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) enum NodeRef<'a> {
    Handle(VH),
    Tree(&'a TreeTape<'a>, usize),
    Variant(VariantRef<'a>),
}

#[derive(Clone, Copy)]
pub(crate) enum NodeKey<'a> {
    Handle(VH),
    Bytes(&'a [u8]),
    Tree(&'a TreeTape<'a>, usize),
}

impl<'a> NodeKey<'a> {
    #[inline]
    pub(crate) fn as_bytes<'b>(&'b self, store: &'b VmStore<'_>, tmp: &'b mut Vec<u8>) -> &'b [u8]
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

pub(crate) enum UnpackedNode<'a> {
    Scalar(VH),
    TreeNum(&'a str, bool),
    Bytes(&'a [u8]),
    Str(NodeKey<'a>),
    Decimal16(i128, i8),
    Array(Vec<NodeRef<'a>>),
    Object(Vec<(NodeKey<'a>, NodeRef<'a>)>),
}

pub(crate) fn unpack_node<'a>(mut node: NodeRef<'a>, store: &'a VmStore<'_>) -> UnpackedNode<'a> {
    use UnpackedNode as U;
    loop {
        match node {
            NodeRef::Handle(h) => match h.tag() {
                VT::Annotated => {
                    node = NodeRef::Handle(store.unwrap_annotated(h));
                    continue;
                }
                VT::ArenaArr => {
                    return U::Array(match arena_kind(h, store) {
                        Some(ASK::Array(v)) => v.iter().map(|&e| NodeRef::Handle(e)).collect(),
                        _ => Vec::new(),
                    });
                }
                VT::ArenaObj => {
                    return U::Object(match arena_kind(h, store) {
                        Some(ASK::Object(o)) => o
                            .entries
                            .iter()
                            .map(|&(k, v)| (NodeKey::Handle(k), NodeRef::Handle(v)))
                            .collect(),
                        _ => Vec::new(),
                    });
                }
                VT::TreeNode => {
                    if let Some((tid, nidx)) = h.as_tree_node()
                        && let Some(tape) = store.tape(tid)
                    {
                        node = NodeRef::Tree(tape, nidx as usize);
                        continue;
                    }
                    return U::Scalar(VH::NULL);
                }
                VT::VariantRef => {
                    if let Some((b, o, l)) = h.as_span()
                        && let Some(bytes) = store.get_span(b, o, l)
                        && let Some((m, v)) = decode_variant_framed(bytes)
                        && let Some(vref) = VariantRef::decode(m, v)
                    {
                        node = NodeRef::Variant(vref);
                        continue;
                    }
                    return U::Scalar(VH::NULL);
                }
                _ => return U::Scalar(h),
            },
            NodeRef::Tree(tape, idx) => {
                let nodes = tape.nodes();
                let Some(&n) = nodes.get(idx) else {
                    return U::Scalar(VH::NULL);
                };
                if n.kind() != Some(NK::Number)
                    && let Some(h) = decode_tree_scalar_inline(tape, n)
                {
                    return U::Scalar(h);
                }
                let end = idx.saturating_add(n.n() as usize).min(nodes.len());
                return match n.kind() {
                    Some(NK::Number) => U::TreeNum(
                        core::str::from_utf8(tape.raw_bytes(n).unwrap_or(b"0")).unwrap_or("0"),
                        (n.flags() & node_flags::HAS_FRAC_OR_EXP) != 0,
                    ),
                    Some(NK::Bytes) => U::Bytes(tape.raw_bytes(n).unwrap_or(&[])),
                    Some(NK::Array) => {
                        let (mut cur, mut kids) = (idx + 1, Vec::new());
                        while cur < end {
                            kids.push(NodeRef::Tree(tape, cur));
                            cur = tape_next_sibling(nodes, cur);
                        }
                        U::Array(kids)
                    }
                    Some(NK::Object) => U::Object(
                        tree_object_pairs(tape, idx)
                            .into_iter()
                            .map(|(k, v)| {
                                (
                                    NodeKey::Tree(tape, k as usize),
                                    NodeRef::Tree(tape, v as usize),
                                )
                            })
                            .collect(),
                    ),
                    _ => U::Str(NodeKey::Tree(tape, idx)),
                };
            }
            NodeRef::Variant(vref) => {
                if let Some(h) = VmStore::decode_inline_variant_prim(vref) {
                    return U::Scalar(h);
                }
                return match vref {
                    VariantRef::Decimal16 { value, scale } => U::Decimal16(value, scale),
                    VariantRef::Str(s) => U::Str(NodeKey::Bytes(s)),
                    VariantRef::Binary(b) => U::Bytes(b),
                    VariantRef::Array(a) => U::Array(
                        (0..a.len())
                            .map(|i| NodeRef::Variant(a.get(i).unwrap_or(VariantRef::Null)))
                            .collect(),
                    ),
                    VariantRef::Object(o) => U::Object(
                        (0..o.len())
                            .filter_map(|i| {
                                o.get_at(i)
                                    .map(|(k, v)| (NodeKey::Bytes(k), NodeRef::Variant(v)))
                            })
                            .collect(),
                    ),
                    _ => U::Scalar(VH::NULL),
                };
            }
        }
    }
}

/// Unified iterative JSON serializer handling `ValueHandle`, `TreeNode`, and `VariantRef`
/// with explicit output byte, work, and cancellation ceilings.
pub fn write_handle_json_checked(
    root: ValueHandle,
    store: &VmStore<'_>,
    out: &mut String,
    max_out_bytes: usize,
    work_limit: usize,
    cancel: Option<&dyn CancelToken>,
) -> Result<(), String> {
    let mut work = 0usize;
    write_handle_json_with_work(
        root,
        store,
        out,
        max_out_bytes,
        &mut work,
        work_limit,
        cancel,
    )
}

pub(crate) fn write_handle_json_with_work(
    root: VH,
    store: &VmStore<'_>,
    out: &mut String,
    max_out_bytes: usize,
    work: &mut usize,
    work_limit: usize,
    cancel: Option<&dyn CancelToken>,
) -> Result<(), String> {
    enum Frame<'a> {
        Val(NodeRef<'a>, usize),
        Char(char),
        Key(NodeKey<'a>),
    }
    let mut stack: Vec<Frame<'_>> = vec![Frame::Val(NodeRef::Handle(root), 0)];
    let mut tmp = Vec::new();
    while let Some(frame) = stack.pop() {
        check_work(work, work_limit, cancel, "tojson work budget exceeded")?;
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
                        if max_out_bytes >= 256
                            && out.len().saturating_add(kids.len()) > max_out_bytes
                        {
                            return Err(String::from("tojson output exceeds memory limit"));
                        }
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
                        if max_out_bytes >= 256
                            && out.len().saturating_add(pairs.len().saturating_mul(4))
                                > max_out_bytes
                        {
                            return Err(String::from("tojson output exceeds memory limit"));
                        }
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
