//! Streaming MessagePack writer implementing [`crate::model::write::FormatWriter`].

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::host::ByteWrite;
use crate::model::facts::{FactKind, FactMask, TreeFacts};
use crate::model::format::FormatId;
use crate::model::write::{
    FormatWriter, WriteError, WriteOptions, WriteReport, collect_markup_element, find_first_elem,
    present_facts_fast, write_date32_bytes, write_decimal128_bytes,
};
use crate::model::{NodeKind, TreeTape, node_flags};

#[cfg(feature = "__columnar")]
use crate::model::columnar::ScalarValue;
#[cfg(feature = "__columnar")]
use crate::model::columnar::parse_num::{parse_f64_fast, parse_i64_fast};

use super::{DEFAULT_MAX_DEPTH, MsgPackError, encode_timestamp};

/// Options controlling MessagePack serialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MsgPackWriteOptions {
    /// Sort map keys lexicographically by UTF-8 key order (falling back to encoded bytes for
    /// non-string keys; default `false`).
    pub sort_keys: bool,
    /// Narrow `f64` values to `float32` (`0xCA`) when lossless (default `false`).
    pub compact_floats: bool,
    /// Maximum nesting depth allowed during encoding (default `256`).
    pub max_depth: usize,
}

impl Default for MsgPackWriteOptions {
    #[inline]
    fn default() -> Self {
        Self {
            sort_keys: false,
            compact_floats: false,
            max_depth: DEFAULT_MAX_DEPTH,
        }
    }
}

/// Streaming MessagePack [`FormatWriter`] emitting directly to [`ByteWrite`].
#[derive(Debug, Clone)]
pub struct MsgPackWriter {
    opts: MsgPackWriteOptions,
    buf: Vec<u8>,
    scratch: Vec<u8>,
    bytes_written: u64,
}

impl MsgPackWriter {
    /// Creates a new [`MsgPackWriter`] with explicit [`MsgPackWriteOptions`].
    #[must_use]
    pub fn new(opts: MsgPackWriteOptions) -> Self {
        Self {
            opts,
            buf: Vec::with_capacity(4096),
            scratch: Vec::new(),
            bytes_written: 0,
        }
    }

    /// Creates a [`MsgPackWriter`] from generic [`WriteOptions`].
    pub fn from_write_options(opts: WriteOptions) -> Result<Self, WriteError> {
        let c = MsgPackWriteOptions {
            sort_keys: opts.sort_keys,
            ..Default::default()
        };
        Ok(Self::new(c))
    }

    fn flush(
        &mut self,
        out: &mut dyn ByteWrite,
        dropped: FactMask,
    ) -> Result<WriteReport, WriteError> {
        out.write_all(&self.buf)?;
        let bytes_written = self.buf.len() as u64;
        self.bytes_written += bytes_written;
        Ok(WriteReport {
            bytes_written,
            dropped_facts: dropped,
        })
    }
}

/// Serializes `tape` (and optional `facts`) into an owned MessagePack byte buffer.
pub fn to_bytes(tape: &TreeTape<'_>, facts: Option<&TreeFacts>) -> Result<Vec<u8>, MsgPackError> {
    to_bytes_with_options(tape, facts, MsgPackWriteOptions::default())
}

/// Serializes `tape` (and optional `facts`) with explicit [`MsgPackWriteOptions`].
pub fn to_bytes_with_options(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    opts: MsgPackWriteOptions,
) -> Result<Vec<u8>, MsgPackError> {
    let (mut out, mut sc) = (Vec::new(), Vec::new());
    encode_node(
        tape,
        facts.filter(|f| !f.is_empty()),
        0,
        opts,
        0,
        &mut out,
        &mut sc,
    )?;
    Ok(out)
}

#[inline(always)]
pub(super) fn write_u64(v: u64, out: &mut Vec<u8>) {
    let be = v.to_be_bytes();
    let (tag, st) = match v {
        0..=127 => return out.push(v as u8),
        128..=0xFF => (0xCC, 7),
        0x100..=0xFFFF => (0xCD, 6),
        0x1_0000..=0xFFFF_FFFF => (0xCE, 4),
        _ => (0xCF, 0),
    };
    out.push(tag);
    out.extend_from_slice(&be[st..]);
}

#[inline(always)]
pub(super) fn write_i64(v: i64, out: &mut Vec<u8>) {
    if v >= 0 {
        return write_u64(v as u64, out);
    }
    let be = v.to_be_bytes();
    let (tag, st) = match v {
        -32..=-1 => return out.push(v as u8),
        -128..=-33 => (0xD0, 7),
        -32768..=-129 => (0xD1, 6),
        -2147483648..=-32769 => (0xD2, 4),
        _ => (0xD3, 0),
    };
    out.push(tag);
    out.extend_from_slice(&be[st..]);
}

#[inline]
pub(super) fn write_num_raw(
    raw: &[u8],
    fl: u16,
    cf: bool,
    out: &mut Vec<u8>,
) -> Result<(), MsgPackError> {
    #[cfg(feature = "__columnar")]
    if (fl & node_flags::INT_FAST) != 0
        && let Some(v) = parse_i64_fast(raw)
    {
        write_i64(v, out);
        return Ok(());
    } else if (fl & node_flags::HAS_FRAC_OR_EXP) != 0
        && let Some(v) = parse_f64_fast(raw)
    {
        write_float(v, cf, out);
        return Ok(());
    }
    if let Ok(s) = core::str::from_utf8(raw) {
        let i_ok = (fl & node_flags::HAS_FRAC_OR_EXP) == 0;
        if i_ok && let Ok(v) = s.parse::<i64>() {
            write_i64(v, out);
        } else if i_ok && let Ok(v) = s.parse::<u64>() {
            write_u64(v, out);
        } else if let Ok(v) = s.parse::<f64>() {
            write_float(v, cf, out);
        } else {
            write_str(raw, out)?;
        }
    } else {
        out.push(0xC0);
    }
    Ok(())
}

#[inline(always)]
pub(super) fn write_float(v: f64, compact: bool, out: &mut Vec<u8>) {
    if compact && f64::from(v as f32).to_bits() == v.to_bits() {
        out.push(0xCA);
        return out.extend_from_slice(&(v as f32).to_be_bytes());
    }
    out.push(0xCB);
    out.extend_from_slice(&v.to_be_bytes());
}

#[inline(always)]
pub(super) fn write_len(
    len: usize,
    fix: Option<(u8, u32)>,
    tags: [u8; 3],
    out: &mut Vec<u8>,
) -> Result<(), MsgPackError> {
    let len = u32::try_from(len).map_err(|_| MsgPackError::LimitExceeded(0))?;
    if let Some((base, max)) = fix
        && len <= max
    {
        out.push(base | len as u8);
        return Ok(());
    }
    let (tag, st) = match len {
        0..=0xFF if tags[0] != 0 => (tags[0], 3),
        0..=0xFFFF => (tags[1], 2),
        _ => (tags[2], 0),
    };
    out.push(tag);
    out.extend_from_slice(&len.to_be_bytes()[st..]);
    Ok(())
}

#[inline(always)]
pub(super) fn write_hdr(m: bool, n: usize, out: &mut Vec<u8>) -> Result<(), MsgPackError> {
    let f = if m { 0x80 } else { 0x90 };
    let t = if m { [0, 0xDE, 0xDF] } else { [0, 0xDC, 0xDD] };
    write_len(n, Some((f, 15)), t, out)
}

#[inline(always)]
pub(super) fn patch_len(
    m: bool,
    n: usize,
    hp: usize,
    out: &mut Vec<u8>,
) -> Result<(), MsgPackError> {
    if n <= 15 {
        out[hp] = (if m { 0x80 } else { 0x90 }) | n as u8;
    } else {
        let mut h = Vec::with_capacity(5);
        write_hdr(m, n, &mut h)?;
        out.splice(hp..=hp, h);
    }
    Ok(())
}

pub(super) type SortKey = (bool, Vec<u8>);
pub(super) type MapEntry = (SortKey, Vec<u8>, Vec<u8>);

pub(super) fn finish_map(
    mut enc: Vec<MapEntry>,
    sort: bool,
    out: &mut Vec<u8>,
) -> Result<(), MsgPackError> {
    write_hdr(true, enc.len(), out)?;
    if sort {
        enc.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    }
    for (_, kb, vb) in enc {
        out.extend_from_slice(&kb);
        out.extend_from_slice(&vb);
    }
    Ok(())
}

#[inline(always)]
pub(super) fn write_str(s: &[u8], out: &mut Vec<u8>) -> Result<(), MsgPackError> {
    write_len(s.len(), Some((0xA0, 31)), [0xD9, 0xDA, 0xDB], out)?;
    out.extend_from_slice(s);
    Ok(())
}
#[inline(always)]
pub(super) fn write_bin(b: &[u8], out: &mut Vec<u8>) -> Result<(), MsgPackError> {
    write_len(b.len(), None, [0xC4, 0xC5, 0xC6], out)?;
    out.extend_from_slice(b);
    Ok(())
}

fn write_ext(ext_type: i8, data: &[u8], out: &mut Vec<u8>) -> Result<(), MsgPackError> {
    match data.len() {
        1 | 2 | 4 | 8 | 16 => {
            out.extend_from_slice(&[0xD4 + data.len().trailing_zeros() as u8, ext_type as u8])
        }
        n => {
            write_len(n, None, [0xC7, 0xC8, 0xC9], out)?;
            out.push(ext_type as u8);
        }
    }
    out.extend_from_slice(data);
    Ok(())
}

#[inline]
pub(super) fn write_typed(
    p: u64,
    m: u32,
    k: NodeKind,
    cf: bool,
    out: &mut Vec<u8>,
    sc: &mut Vec<u8>,
) -> Result<(), MsgPackError> {
    match k {
        NodeKind::Int => write_i64(p as i64, out),
        NodeKind::Uint => write_u64(p, out),
        NodeKind::Float => write_float(f64::from_bits(p), cf, out),
        NodeKind::False | NodeKind::True => out.push(0xC2 + u8::from(k == NodeKind::True)),
        NodeKind::Date32 => {
            sc.clear();
            write_date32_bytes(p as i32, sc);
            write_str(sc, out)?;
        }
        NodeKind::Timestamp64 => {
            let (tps, t) = (10i128.pow(3 * ((m >> 16) & 3)), i128::from(p as i64));
            let ns = (t.rem_euclid(tps) * (1_000_000_000 / tps)) as u32;
            encode_timestamp(t.div_euclid(tps) as i64, ns, out);
        }
        NodeKind::Decimal64 => {
            sc.clear();
            write_decimal128_bytes(i128::from(p as i64), ((m >> 8) & 0xFF) as i8, sc);
            write_str(sc, out)?;
        }
        _ => out.push(0xC0),
    }
    Ok(())
}

fn encode_node(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    idx: usize,
    opts: MsgPackWriteOptions,
    depth: usize,
    out: &mut Vec<u8>,
    scratch: &mut Vec<u8>,
) -> Result<(), MsgPackError> {
    if depth > opts.max_depth {
        return Err(MsgPackError::DepthExceeded(idx as u64));
    }
    let Some(&node) = tape.nodes().get(idx) else {
        out.push(0xC0);
        return Ok(());
    };
    if let Some(f) = facts {
        for e in f.facts_for(idx as u32) {
            if let FactKind::MsgPackExt { ext_type, data } = e.kind
                && let Some(raw) = f.resolve_span(data, tape.src())
            {
                return write_ext(ext_type, raw, out);
            }
        }
    }
    let fl = node.flags();
    match node.kind() {
        Some(NodeKind::String | NodeKind::Text | NodeKind::Attr) => {
            if (fl & node_flags::NEEDS_DECODE) != 0 {
                scratch.clear();
                let _ = tape.decode_string(node, scratch);
                write_str(scratch, out)?;
            } else {
                write_str(tape.raw_bytes(node).unwrap_or(&[]), out)?;
            }
        }
        Some(NodeKind::Number) => {
            let raw = tape.raw_bytes(node).unwrap_or(b"0");
            write_num_raw(raw, fl, opts.compact_floats, out)?;
        }
        Some(NodeKind::Object) => {
            let end = (idx + node.n() as usize).min(tape.nodes().len());
            let (mut cur, mut pairs, hp, mut enc) = (idx + 1, 0usize, out.len(), Vec::new());
            if !opts.sort_keys {
                out.push(0);
            }
            while cur < end {
                let vi = tape.next_sibling(cur);
                if vi >= end {
                    break;
                }
                if opts.sort_keys {
                    let (mut kb, mut vb) = (Vec::new(), Vec::new());
                    encode_node(tape, facts, cur, opts, depth + 1, &mut kb, scratch)?;
                    encode_node(tape, facts, vi, opts, depth + 1, &mut vb, scratch)?;
                    let kn = tape.nodes()[cur];
                    let sk = match kn.kind() {
                        Some(NodeKind::String) if (kn.flags() & node_flags::NEEDS_DECODE) != 0 => {
                            let _ = tape.decode_string(kn, scratch);
                            (false, scratch.clone())
                        }
                        Some(NodeKind::String | NodeKind::Text | NodeKind::Attr) => {
                            (false, tape.raw_bytes(kn).unwrap_or(&[]).to_vec())
                        }
                        _ => (true, kb.clone()),
                    };
                    enc.push((sk, kb, vb));
                } else {
                    encode_node(tape, facts, cur, opts, depth + 1, out, scratch)?;
                    encode_node(tape, facts, vi, opts, depth + 1, out, scratch)?;
                    pairs += 1;
                }
                cur = tape.next_sibling(vi);
            }
            if opts.sort_keys {
                finish_map(enc, true, out)?;
            } else {
                patch_len(true, pairs, hp, out)?;
            }
        }
        Some(NodeKind::Array) => {
            let end = (idx + node.n() as usize).min(tape.nodes().len());
            let n = tape.container_len(idx as u32).unwrap_or(0) as usize;
            write_hdr(false, n, out)?;
            let mut cur = idx + 1;
            while cur < end {
                encode_node(tape, facts, cur, opts, depth + 1, out, scratch)?;
                cur = tape.next_sibling(cur);
            }
        }
        Some(NodeKind::Bytes) => write_bin(tape.raw_bytes(node).unwrap_or(&[]), out)?,
        Some(NodeKind::Document) => match find_first_elem(tape, idx) {
            Some(el) => encode_node(tape, facts, el, opts, depth, out, scratch)?,
            None => out.push(0xC0),
        },
        Some(NodeKind::Element) => {
            let (attrs, children, text) = collect_markup_element(tape, idx, scratch);
            if attrs.is_empty() && children.is_empty() {
                write_str(&text, out)?;
            } else {
                let sbuf = |s: &[u8]| -> Result<Vec<u8>, MsgPackError> {
                    let mut b = Vec::with_capacity(s.len() + 5);
                    write_str(s, &mut b)?;
                    Ok(b)
                };
                let mut pairs = Vec::with_capacity(attrs.len() + 1 + children.len());
                for (k, v) in attrs {
                    let kb = sbuf(k.as_bytes())?;
                    pairs.push(((false, k.into_bytes()), kb, sbuf(v)?));
                }
                if !text.is_empty() {
                    pairs.push(((false, b"#text".to_vec()), sbuf(b"#text")?, sbuf(&text)?));
                }
                for (tag, list) in children {
                    let mut vb = Vec::new();
                    if list.len() != 1 {
                        write_hdr(false, list.len(), &mut vb)?;
                    }
                    for el in list {
                        encode_node(tape, facts, el, opts, depth + 1, &mut vb, scratch)?;
                    }
                    pairs.push(((false, tag.to_vec()), sbuf(tag)?, vb));
                }
                finish_map(pairs, opts.sort_keys, out)?;
            }
        }
        Some(k) => write_typed(node.lo(), node.n(), k, opts.compact_floats, out, scratch)?,
        None => out.push(0xC0),
    }
    Ok(())
}

#[cfg(feature = "__columnar")]
fn encode_scalar(
    val: &ScalarValue,
    opts: MsgPackWriteOptions,
    depth: usize,
    out: &mut Vec<u8>,
    scratch: &mut Vec<u8>,
) -> Result<(), MsgPackError> {
    if depth > opts.max_depth {
        return Err(MsgPackError::DepthExceeded(0));
    }
    match val {
        ScalarValue::Null | ScalarValue::Absent => out.push(0xC0),
        ScalarValue::Bool(b) => out.push(0xC2 + u8::from(*b)),
        ScalarValue::Int32(v) => write_i64(i64::from(*v), out),
        ScalarValue::Int64(v) => write_i64(*v, out),
        ScalarValue::UInt64(v) => write_u64(*v, out),
        ScalarValue::Int128(v) => {
            if let Ok(iv) = i64::try_from(*v) {
                write_i64(iv, out);
            } else if let Ok(uv) = u64::try_from(*v) {
                write_u64(uv, out);
            } else {
                scratch.clear();
                crate::model::write::write_i128_bytes(*v, scratch);
                write_str(scratch, out)?;
            }
        }
        ScalarValue::Decimal128 { value, scale, .. } => {
            scratch.clear();
            write_decimal128_bytes(*value, *scale, scratch);
            write_str(scratch, out)?;
        }
        ScalarValue::Date32(d) => write_typed(*d as u64, 0, NodeKind::Date32, false, out, scratch)?,
        ScalarValue::Timestamp64 { ticks, unit, .. } => {
            let m = (*unit as u32) << 16;
            write_typed(*ticks as u64, m, NodeKind::Timestamp64, false, out, scratch)?;
        }
        ScalarValue::Float64(v) => write_float(*v, opts.compact_floats, out),
        ScalarValue::Utf8(s) => write_str(s.as_bytes(), out)?,
        ScalarValue::Binary(b) | ScalarValue::Variant(b) => write_bin(b, out)?,
        ScalarValue::List(xs) => {
            write_hdr(false, xs.len(), out)?;
            for x in xs {
                encode_scalar(x, opts, depth + 1, out, scratch)?;
            }
        }
        ScalarValue::Struct(fs) => {
            write_hdr(true, fs.len(), out)?;
            let mut ord: Vec<usize> = (0..fs.len()).collect();
            if opts.sort_keys {
                ord.sort_by(|&a, &b| fs[a].0.as_bytes().cmp(fs[b].0.as_bytes()));
            }
            for i in ord {
                write_str(fs[i].0.as_bytes(), out)?;
                encode_scalar(&fs[i].1, opts, depth + 1, out, scratch)?;
            }
        }
    }
    Ok(())
}

fn mp_err_to_write(e: MsgPackError) -> WriteError {
    match e {
        MsgPackError::Io(io) => WriteError::from(io),
        MsgPackError::LimitExceeded(_) => WriteError::OutOfMemory,
        MsgPackError::DepthExceeded(_) => {
            WriteError::UnsupportedValue("MessagePack depth exceeded")
        }
        _ => WriteError::UnsupportedValue("MessagePack serialization error"),
    }
}

impl FormatWriter for MsgPackWriter {
    #[inline]
    fn format(&self) -> FormatId {
        FormatId::MsgPack
    }

    fn write_tree(
        &mut self,
        tape: &TreeTape<'_>,
        facts: Option<&TreeFacts>,
        out: &mut dyn ByteWrite,
    ) -> Result<WriteReport, WriteError> {
        let facts = facts.filter(|f| !f.is_empty());
        let dropped = present_facts_fast(tape, facts) - FormatId::MsgPack.caps().native_facts;
        let (buf, sc) = (&mut self.buf, &mut self.scratch);
        buf.clear();
        encode_node(tape, facts, 0, self.opts, 0, buf, sc).map_err(mp_err_to_write)?;
        self.flush(out, dropped)
    }

    #[cfg(feature = "__columnar")]
    fn write_scalar(
        &mut self,
        val: &ScalarValue,
        out: &mut dyn ByteWrite,
    ) -> Result<WriteReport, WriteError> {
        self.buf.clear();
        encode_scalar(val, self.opts, 0, &mut self.buf, &mut self.scratch)
            .map_err(mp_err_to_write)?;
        self.flush(out, FactMask::NONE)
    }

    fn finish(&mut self, out: &mut dyn ByteWrite) -> Result<WriteReport, WriteError> {
        out.flush()?;
        Ok(WriteReport {
            bytes_written: self.bytes_written,
            dropped_facts: FactMask::NONE,
        })
    }
}
