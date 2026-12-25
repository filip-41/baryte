//! Fast zero-alloc (depth <= 32) and stack-safe iterative (depth <= 10,000) JSON serialization
//! and short diagnostic formatting for VM values.

use alloc::string::String;
use alloc::{vec, vec::Vec};
use core::fmt::Write as _;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64_STD;

use crate::engine::eval_ops::decimal_to_f64;
use crate::engine::stdlib::civil_from_days;
use crate::host::CancelToken;
use crate::model::columnar::{TimeUnit, VariantRef, decode_variant_framed};
use crate::model::{NodeKind as NK, node_flags};

use super::super::store::{MAX_JSON_DEPTH, TapeView, VmStore, tape_next_sibling};
use super::super::value::{ArenaSlotKind as ASK, ValueHandle as VH, ValueHandle, ValueTag as VT};
use super::{arena_kind, check_work};

const FAST_REC_DEPTH: usize = 32;

trait JsonOut {
    fn byte_len(&self) -> usize;
    fn push_ascii(&mut self, b: u8);
    fn push_str(&mut self, s: &str);
    fn push_raw_utf8(&mut self, b: &[u8]);
    fn write_fmt_val(&mut self, args: core::fmt::Arguments<'_>);
}

struct ByteFmt<'a>(&'a mut Vec<u8>);
impl core::fmt::Write for ByteFmt<'_> {
    #[inline]
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        self.0.extend_from_slice(s.as_bytes());
        Ok(())
    }
}

impl JsonOut for String {
    #[inline(always)]
    fn byte_len(&self) -> usize {
        self.len()
    }
    #[inline(always)]
    fn push_ascii(&mut self, b: u8) {
        self.push(b as char);
    }
    #[inline(always)]
    fn push_str(&mut self, s: &str) {
        String::push_str(self, s);
    }
    #[inline(always)]
    fn push_raw_utf8(&mut self, b: &[u8]) {
        if let Ok(s) = core::str::from_utf8(b) {
            String::push_str(self, s);
        }
    }
    #[inline(always)]
    fn write_fmt_val(&mut self, args: core::fmt::Arguments<'_>) {
        let _ = self.write_fmt(args);
    }
}

impl JsonOut for Vec<u8> {
    #[inline(always)]
    fn byte_len(&self) -> usize {
        self.len()
    }
    #[inline(always)]
    fn push_ascii(&mut self, b: u8) {
        self.push(b);
    }
    #[inline(always)]
    fn push_str(&mut self, s: &str) {
        self.extend_from_slice(s.as_bytes());
    }
    #[inline(always)]
    fn push_raw_utf8(&mut self, b: &[u8]) {
        self.extend_from_slice(b);
    }
    #[inline(always)]
    fn write_fmt_val(&mut self, args: core::fmt::Arguments<'_>) {
        let _ = ByteFmt(self).write_fmt(args);
    }
}

/// Fast 2-digit table unsigned integer formatter shared by VM JSON serialization and hybrid emit.
#[cfg_attr(not(all(feature = "ops-query", feature = "lang-jq")), allow(dead_code))]
#[inline]
pub(crate) fn write_u64_fast(n: u64, out: &mut Vec<u8>) {
    write_u64_out(n, out);
}

/// Fast signed integer formatter shared by VM JSON serialization and hybrid emit.
#[cfg_attr(not(all(feature = "ops-query", feature = "lang-jq")), allow(dead_code))]
#[inline]
pub(crate) fn write_i64_fast(v: i64, out: &mut Vec<u8>) {
    write_i64_out(v, out);
}

#[inline]
fn write_u64_out(mut v: u64, out: &mut impl JsonOut) {
    const DIGITS: &[u8; 200] = b"\
        0001020304050607080910111213141516171819\
        2021222324252627282930313233343536373839\
        4041424344454647484950515253545556575859\
        6061626364656667686970717273747576777879\
        8081828384858687888990919293949596979899";
    let mut tmp = [0u8; 20];
    let mut pos = 20usize;
    while v >= 100 {
        let d = ((v % 100) as usize) * 2;
        v /= 100;
        pos -= 2;
        tmp[pos] = DIGITS[d];
        tmp[pos + 1] = DIGITS[d + 1];
    }
    if v < 10 {
        pos -= 1;
        tmp[pos] = b'0' + (v as u8);
    } else {
        let d = (v as usize) * 2;
        pos -= 2;
        tmp[pos] = DIGITS[d];
        tmp[pos + 1] = DIGITS[d + 1];
    }
    out.push_raw_utf8(&tmp[pos..]);
}

#[inline]
fn write_i64_out(v: i64, out: &mut impl JsonOut) {
    if v < 0 {
        out.push_ascii(b'-');
    }
    write_u64_out(v.unsigned_abs(), out);
}

#[inline]
fn write_json_str_out(s: &[u8], out: &mut impl JsonOut) {
    out.push_ascii(b'"');
    let mut start = 0usize;
    for (i, &c) in s.iter().enumerate() {
        if c >= 0x20 && c != 0x7f && c != b'"' && c != b'\\' {
            continue;
        }
        if start < i {
            out.push_raw_utf8(&s[start..i]);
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
                const HEX: &[u8; 16] = b"0123456789abcdef";
                let esc = [
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    HEX[(c >> 4) as usize],
                    HEX[(c & 0xF) as usize],
                ];
                out.push_raw_utf8(&esc);
            }
        }
        start = i + 1;
    }
    if start < s.len() {
        out.push_raw_utf8(&s[start..]);
    }
    out.push_ascii(b'"');
}

/// Fast JSON-escaped string writer directly into `Vec<u8>`.
#[cfg_attr(not(all(feature = "ops-query", feature = "lang-jq")), allow(dead_code))]
#[inline]
pub(crate) fn write_json_str_bytes(s: &[u8], out: &mut Vec<u8>) {
    write_json_str_out(s, out);
}

#[inline]
fn write_f64_out(f: f64, out: &mut impl JsonOut) {
    if !f.is_finite() {
        out.push_str("null");
    } else if f == 0.0 {
        out.push_ascii(b'0');
    } else {
        let abs = libm::fabs(f);
        if abs < 9_007_199_254_740_992.0 && libm::trunc(f) == f {
            write_i64_out(f as i64, out);
        } else if !(1e-4..1e21).contains(&abs) {
            struct StackBuf([u8; 40], usize);
            impl core::fmt::Write for StackBuf {
                fn write_str(&mut self, s: &str) -> core::fmt::Result {
                    let b = s.as_bytes();
                    let n = b.len().min(self.0.len() - self.1);
                    self.0[self.1..self.1 + n].copy_from_slice(&b[..n]);
                    self.1 += n;
                    Ok(())
                }
            }
            let mut sb = StackBuf([0; 40], 0);
            let _ = write!(&mut sb, "{f:e}");
            let slice = &sb.0[..sb.1];
            if let Some(ep) = slice.iter().position(|&b| b == b'e') {
                out.push_raw_utf8(&slice[..=ep]);
                if slice.get(ep + 1).is_some_and(|&b| b != b'-') {
                    out.push_ascii(b'+');
                }
                out.push_raw_utf8(&slice[ep + 1..]);
            } else {
                out.push_raw_utf8(slice);
            }
        } else {
            out.write_fmt_val(format_args!("{f}"));
        }
    }
}

/// Fast jq-compatible `f64` JSON writer directly into `Vec<u8>`.
#[cfg_attr(not(all(feature = "ops-query", feature = "lang-jq")), allow(dead_code))]
#[inline]
pub(crate) fn write_f64_json_bytes(f: f64, out: &mut Vec<u8>) {
    write_f64_out(f, out);
}

/// Converts a [`ValueHandle`] to canonical jq JSON text (iterative, stack-safe up to 10,000 depth).
pub fn handle_to_json(h: ValueHandle, store: &VmStore<'_>) -> String {
    let mut out = String::with_capacity(64);
    let _ = write_handle_json_checked(h, store, &mut out, usize::MAX, usize::MAX, None);
    out
}

/// Appends canonical jq JSON for `root` directly into a reusable byte buffer `out` with zero
/// intermediate `String` allocation.
#[inline]
pub fn write_handle_json_into(root: ValueHandle, store: &VmStore<'_>, out: &mut Vec<u8>) {
    let mut work = 0usize;
    let _ = write_handle_json_out(root, store, out, usize::MAX, &mut work, usize::MAX, None);
}

/// Appends canonical jq JSON for `root` directly into `out` while enforcing byte, work, and
/// cancellation ceilings.
pub fn write_handle_json_bytes_checked(
    root: ValueHandle,
    store: &VmStore<'_>,
    out: &mut Vec<u8>,
    max_out_bytes: usize,
    work_limit: usize,
    cancel: Option<&dyn CancelToken>,
) -> Result<(), String> {
    let mut work = 0usize;
    write_handle_json_out(
        root,
        store,
        out,
        max_out_bytes,
        &mut work,
        work_limit,
        cancel,
    )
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

#[inline]
fn write_scalar_handle_out(
    h: VH,
    store: &VmStore<'_>,
    out: &mut impl JsonOut,
) -> Result<(), String> {
    match h.tag() {
        VT::Null | VT::Absent => out.push_str("null"),
        VT::Bool => out.push_str(if h.as_bool().unwrap_or(false) {
            "true"
        } else {
            "false"
        }),
        VT::Int => write_i64_out(h.as_i64().unwrap_or(0), out),
        VT::UInt => write_u64_out(h.as_u64().unwrap_or(0), out),
        VT::Float => write_f64_out(h.as_f64().unwrap_or(0.0), out),
        VT::Decimal64 => {
            let (v, _, s) = h.as_decimal64().unwrap_or((0, 18, 0));
            write_f64_out(decimal_to_f64(i128::from(v), s), out);
        }
        VT::StrInline | VT::StrSpan => write_json_str_out(store.str_bytes(&h), out),
        VT::BytesInline | VT::BytesSpan => {
            write_json_str_out(B64_STD.encode(store.str_bytes(&h)).as_bytes(), out)
        }
        VT::ArenaBigInt => match arena_kind(h, store) {
            Some(ASK::BigInt(bi)) => {
                out.push_str(&bi.try_to_decimal_string().map_err(String::from)?)
            }
            _ => out.push_ascii(b'0'),
        },
        VT::ArenaDecimal128 => match arena_kind(h, store) {
            Some(&ASK::Decimal128 { value, scale, .. }) => {
                write_f64_out(decimal_to_f64(value, scale), out)
            }
            _ => out.push_ascii(b'0'),
        },
        VT::Date32 => {
            let (y, m, d) = civil_from_days(h.as_date32().unwrap_or(0));
            out.write_fmt_val(format_args!("\"{y:04}-{m:02}-{d:02}\""));
        }
        VT::Timestamp64 => {
            let (t, _, _) = h.as_timestamp64().unwrap_or((0, 0, TimeUnit::Microsecond));
            write_i64_out(t, out);
        }
        _ => out.push_str("null"),
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) enum NodeRef<'a> {
    Handle(VH),
    Tree(TapeView<'a>, usize),
    Variant(VariantRef<'a>),
}

#[derive(Clone, Copy)]
pub(crate) enum NodeKey<'a> {
    Handle(VH),
    Bytes(&'a [u8]),
    Tree(TapeView<'a>, usize),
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
            Self::Tree(tv, idx) => tv.key_bytes(tv.nodes[*idx], tmp),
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
                        && let Some(tv) = store.tape_view(tid)
                    {
                        node = NodeRef::Tree(tv, nidx as usize);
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
            NodeRef::Tree(tv, idx) => {
                let nodes = tv.nodes;
                let Some(&n) = nodes.get(idx) else {
                    return U::Scalar(VH::NULL);
                };
                if n.kind() != Some(NK::Number)
                    && let Some(h) = tv.decode_scalar_inline(n)
                {
                    return U::Scalar(h);
                }
                let end = idx.saturating_add(n.n() as usize).min(nodes.len());
                return match n.kind() {
                    Some(NK::Number) => U::TreeNum(
                        core::str::from_utf8(tv.raw_bytes(n).unwrap_or(b"0")).unwrap_or("0"),
                        (n.flags() & node_flags::HAS_FRAC_OR_EXP) != 0,
                    ),
                    Some(NK::Bytes) => U::Bytes(tv.raw_bytes(n).unwrap_or(&[])),
                    Some(NK::Array) => {
                        let (mut cur, mut kids) = (idx + 1, Vec::new());
                        while cur < end {
                            kids.push(NodeRef::Tree(tv, cur));
                            cur = tape_next_sibling(nodes, cur);
                        }
                        U::Array(kids)
                    }
                    Some(NK::Object) => U::Object(
                        tv.object_pairs(idx)
                            .into_iter()
                            .map(|(k, v)| {
                                (NodeKey::Tree(tv, k as usize), NodeRef::Tree(tv, v as usize))
                            })
                            .collect(),
                    ),
                    _ => U::Str(NodeKey::Tree(tv, idx)),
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
    write_handle_json_out(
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
    write_handle_json_out(root, store, out, max_out_bytes, work, work_limit, cancel)
}

/// Zero-alloc recursive fast path for shallow `ArenaArr`/`ArenaObj`/scalar trees (`depth <= 32`),
/// falling back seamlessly to `write_node_iter` on deep trees, `TreeNode`, or `VariantRef`.
#[allow(clippy::too_many_arguments)]
fn write_handle_json_out(
    mut h: VH,
    store: &VmStore<'_>,
    out: &mut impl JsonOut,
    max_out_bytes: usize,
    work: &mut usize,
    work_limit: usize,
    cancel: Option<&dyn CancelToken>,
) -> Result<(), String> {
    while h.tag() == VT::Annotated {
        h = store.unwrap_annotated(h);
    }
    write_handle_fast(h, 0, store, out, max_out_bytes, work, work_limit, cancel)?;
    if out.byte_len() > max_out_bytes {
        return Err(String::from("tojson output exceeds memory limit"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_handle_fast(
    mut h: VH,
    depth: usize,
    store: &VmStore<'_>,
    out: &mut impl JsonOut,
    max_out_bytes: usize,
    work: &mut usize,
    work_limit: usize,
    cancel: Option<&dyn CancelToken>,
) -> Result<(), String> {
    check_work(work, work_limit, cancel, "tojson work budget exceeded")?;
    if out.byte_len() > max_out_bytes {
        return Err(String::from("tojson output exceeds memory limit"));
    }
    while h.tag() == VT::Annotated {
        h = store.unwrap_annotated(h);
    }
    match h.tag() {
        VT::ArenaObj if depth < FAST_REC_DEPTH => {
            let Some(ASK::Object(o)) = arena_kind(h, store) else {
                out.push_str("{}");
                return Ok(());
            };
            if max_out_bytes >= 256
                && out
                    .byte_len()
                    .saturating_add(o.entries.len().saturating_mul(4))
                    > max_out_bytes
            {
                return Err(String::from("tojson output exceeds memory limit"));
            }
            out.push_ascii(b'{');
            for (i, &(k, v)) in o.entries.iter().enumerate() {
                if i > 0 {
                    out.push_ascii(b',');
                }
                write_json_str_out(store.str_bytes(&k), out);
                out.push_ascii(b':');
                write_handle_fast(
                    v,
                    depth + 1,
                    store,
                    out,
                    max_out_bytes,
                    work,
                    work_limit,
                    cancel,
                )?;
            }
            out.push_ascii(b'}');
            Ok(())
        }
        VT::ArenaArr if depth < FAST_REC_DEPTH => {
            let Some(ASK::Array(es)) = arena_kind(h, store) else {
                out.push_str("[]");
                return Ok(());
            };
            if max_out_bytes >= 256 && out.byte_len().saturating_add(es.len()) > max_out_bytes {
                return Err(String::from("tojson output exceeds memory limit"));
            }
            out.push_ascii(b'[');
            for (i, &e) in es.iter().enumerate() {
                if i > 0 {
                    out.push_ascii(b',');
                }
                write_handle_fast(
                    e,
                    depth + 1,
                    store,
                    out,
                    max_out_bytes,
                    work,
                    work_limit,
                    cancel,
                )?;
            }
            out.push_ascii(b']');
            Ok(())
        }
        VT::ArenaObj | VT::ArenaArr | VT::TreeNode | VT::VariantRef => write_node_iter(
            NodeRef::Handle(h),
            depth,
            store,
            out,
            max_out_bytes,
            work,
            work_limit,
            cancel,
        ),
        _ => {
            write_scalar_handle_out(h, store, out)?;
            if out.byte_len() > max_out_bytes {
                return Err(String::from("tojson output exceeds memory limit"));
            }
            Ok(())
        }
    }
}

#[cold]
#[allow(clippy::too_many_arguments)]
fn write_node_iter(
    root: NodeRef<'_>,
    start_depth: usize,
    store: &VmStore<'_>,
    out: &mut impl JsonOut,
    max_out_bytes: usize,
    work: &mut usize,
    work_limit: usize,
    cancel: Option<&dyn CancelToken>,
) -> Result<(), String> {
    enum Frame<'a> {
        Val(NodeRef<'a>, usize),
        Ascii(u8),
        Key(NodeKey<'a>),
    }
    let mut stack: Vec<Frame<'_>> = vec![Frame::Val(root, start_depth)];
    let mut tmp = Vec::new();
    while let Some(frame) = stack.pop() {
        check_work(work, work_limit, cancel, "tojson work budget exceeded")?;
        if out.byte_len() > max_out_bytes {
            return Err(String::from("tojson output exceeds memory limit"));
        }
        match frame {
            Frame::Ascii(c) => out.push_ascii(c),
            Frame::Key(k) => {
                write_json_str_out(k.as_bytes(store, &mut tmp), out);
                out.push_ascii(b':');
            }
            Frame::Val(node, depth) => {
                if depth > MAX_JSON_DEPTH {
                    out.push_str("\"<skipped: too deep>\"");
                    continue;
                }
                match unpack_node(node, store) {
                    UnpackedNode::Scalar(h) => write_scalar_handle_out(h, store, out)?,
                    UnpackedNode::TreeNum(s, has_fe) => {
                        if !has_fe {
                            out.push_str(s);
                        } else if let Some(f) =
                            crate::model::columnar::parse_num::parse_f64_fast(s.as_bytes())
                        {
                            write_f64_out(f, out);
                        } else {
                            out.push_str("null");
                        }
                    }
                    UnpackedNode::Bytes(b) => write_json_str_out(B64_STD.encode(b).as_bytes(), out),
                    UnpackedNode::Str(k) => write_json_str_out(k.as_bytes(store, &mut tmp), out),
                    UnpackedNode::Decimal16(v, s) => write_f64_out(decimal_to_f64(v, s), out),
                    UnpackedNode::Array(kids) => {
                        if max_out_bytes >= 256
                            && out.byte_len().saturating_add(kids.len()) > max_out_bytes
                        {
                            return Err(String::from("tojson output exceeds memory limit"));
                        }
                        out.push_ascii(b'[');
                        stack.push(Frame::Ascii(b']'));
                        for (i, c) in kids.into_iter().enumerate().rev() {
                            stack.push(Frame::Val(c, depth + 1));
                            if i > 0 {
                                stack.push(Frame::Ascii(b','));
                            }
                        }
                    }
                    UnpackedNode::Object(pairs) => {
                        if max_out_bytes >= 256
                            && out.byte_len().saturating_add(pairs.len().saturating_mul(4))
                                > max_out_bytes
                        {
                            return Err(String::from("tojson output exceeds memory limit"));
                        }
                        out.push_ascii(b'{');
                        stack.push(Frame::Ascii(b'}'));
                        for (i, (k, v)) in pairs.into_iter().enumerate().rev() {
                            stack.push(Frame::Val(v, depth + 1));
                            stack.push(Frame::Key(k));
                            if i > 0 {
                                stack.push(Frame::Ascii(b','));
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
