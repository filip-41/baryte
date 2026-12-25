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
        Ok(Self::new(MsgPackWriteOptions {
            sort_keys: opts.sort_keys,
            ..Default::default()
        }))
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
    let (mut out, mut scratch) = (Vec::new(), Vec::new());
    let facts = facts.filter(|f| !f.is_empty());
    encode_node(tape, facts, 0, opts, 0, &mut out, &mut scratch)?;
    Ok(out)
}

#[inline(always)]
fn write_u64(v: u64, out: &mut Vec<u8>) {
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
fn write_i64(v: i64, out: &mut Vec<u8>) {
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

#[inline(always)]
fn write_float(v: f64, compact: bool, out: &mut Vec<u8>) {
    if compact && f64::from(v as f32).to_bits() == v.to_bits() {
        out.push(0xCA);
        return out.extend_from_slice(&(v as f32).to_be_bytes());
    }
    out.push(0xCB);
    out.extend_from_slice(&v.to_be_bytes());
}

#[inline(always)]
fn write_len(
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
fn write_str(s: &[u8], out: &mut Vec<u8>) -> Result<(), MsgPackError> {
    write_len(s.len(), Some((0xA0, 31)), [0xD9, 0xDA, 0xDB], out)?;
    out.extend_from_slice(s);
    Ok(())
}
#[inline(always)]
fn write_bin(b: &[u8], out: &mut Vec<u8>) -> Result<(), MsgPackError> {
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
fn write_ts_ticks(ticks: i64, unit_code: u32, out: &mut Vec<u8>) {
    let (tps, t) = (10i128.pow(3 * (unit_code & 3)), i128::from(ticks));
    let mul = 1_000_000_000 / tps;
    encode_timestamp(
        t.div_euclid(tps) as i64,
        (t.rem_euclid(tps) * mul) as u32,
        out,
    );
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
        Some(NodeKind::String | NodeKind::Text | NodeKind::Attr)
            if (fl & node_flags::NEEDS_DECODE) != 0 =>
        {
            scratch.clear();
            let _ = tape.decode_string(node, scratch);
            write_str(scratch, out)?;
        }
        Some(NodeKind::String | NodeKind::Text | NodeKind::Attr) => {
            write_str(tape.raw_bytes(node).unwrap_or(&[]), out)?;
        }
        Some(NodeKind::Number) => {
            let raw = tape.raw_bytes(node).unwrap_or(b"0");
            #[cfg(feature = "__columnar")]
            if (fl & node_flags::INT_FAST) != 0
                && let Some(v) = parse_i64_fast(raw)
            {
                write_i64(v, out);
                return Ok(());
            } else if (fl & node_flags::HAS_FRAC_OR_EXP) != 0
                && let Some(v) = parse_f64_fast(raw)
            {
                write_float(v, opts.compact_floats, out);
                return Ok(());
            }
            let int_ok = (fl & node_flags::HAS_FRAC_OR_EXP) == 0;
            if let Ok(s) = core::str::from_utf8(raw) {
                if int_ok && let Ok(v) = s.parse::<i64>() {
                    write_i64(v, out);
                } else if int_ok && let Ok(v) = s.parse::<u64>() {
                    write_u64(v, out);
                } else if let Ok(v) = s.parse::<f64>() {
                    write_float(v, opts.compact_floats, out);
                } else {
                    write_str(raw, out)?;
                }
            } else {
                out.push(0xC0);
            }
        }
        Some(NodeKind::Object) => {
            let end = (idx + node.n() as usize).min(tape.nodes().len());
            if opts.sort_keys {
                let (mut enc, mut cur) = (Vec::new(), idx + 1);
                while cur < end {
                    let vi = tape.next_sibling(cur);
                    if vi >= end {
                        break;
                    }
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
                    cur = tape.next_sibling(vi);
                }
                write_len(enc.len(), Some((0x80, 15)), [0, 0xDE, 0xDF], out)?;
                enc.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                for (_, kb, vb) in enc {
                    out.extend_from_slice(&kb);
                    out.extend_from_slice(&vb);
                }
            } else {
                let (hdr_pos, mut cur, mut pairs) = (out.len(), idx + 1, 0usize);
                out.push(0);
                while cur < end {
                    let vi = tape.next_sibling(cur);
                    if vi >= end {
                        break;
                    }
                    encode_node(tape, facts, cur, opts, depth + 1, out, scratch)?;
                    encode_node(tape, facts, vi, opts, depth + 1, out, scratch)?;
                    pairs += 1;
                    cur = tape.next_sibling(vi);
                }
                if pairs <= 15 {
                    out[hdr_pos] = 0x80 | pairs as u8;
                } else {
                    let mut h = Vec::with_capacity(5);
                    write_len(pairs, None, [0, 0xDE, 0xDF], &mut h)?;
                    out.splice(hdr_pos..=hdr_pos, h);
                }
            }
        }
        Some(NodeKind::Array) => {
            let end = (idx + node.n() as usize).min(tape.nodes().len());
            let len = tape.container_len(idx as u32).unwrap_or(0) as usize;
            write_len(len, Some((0x90, 15)), [0, 0xDC, 0xDD], out)?;
            let mut cur = idx + 1;
            while cur < end {
                encode_node(tape, facts, cur, opts, depth + 1, out, scratch)?;
                cur = tape.next_sibling(cur);
            }
        }
        Some(NodeKind::Int) => write_i64(node.lo() as i64, out),
        Some(NodeKind::Uint) => write_u64(node.lo(), out),
        Some(NodeKind::Float) => write_float(f64::from_bits(node.lo()), opts.compact_floats, out),
        Some(NodeKind::Null) => out.push(0xC0),
        Some(NodeKind::False) => out.push(0xC2),
        Some(NodeKind::True) => out.push(0xC3),
        Some(NodeKind::Bytes) => write_bin(tape.raw_bytes(node).unwrap_or(&[]), out)?,
        Some(NodeKind::Date32) => {
            scratch.clear();
            write_date32_bytes(node.lo() as i32, scratch);
            write_str(scratch, out)?;
        }
        Some(NodeKind::Timestamp64) => write_ts_ticks(node.lo() as i64, (node.n() >> 16) & 3, out),
        Some(NodeKind::Decimal64) => {
            scratch.clear();
            let (v, sc) = (i128::from(node.lo() as i64), ((node.n() >> 8) & 0xFF) as i8);
            write_decimal128_bytes(v, sc, scratch);
            write_str(scratch, out)?;
        }
        Some(NodeKind::Document) => match find_first_elem(tape, idx) {
            Some(el) => encode_node(tape, facts, el, opts, depth, out, scratch)?,
            None => out.push(0xC0),
        },
        Some(NodeKind::Element) => {
            let (attrs, children, text) = collect_markup_element(tape, idx, scratch);
            if attrs.is_empty() && children.is_empty() {
                write_str(&text, out)?;
            } else {
                let mut pairs = Vec::with_capacity(
                    attrs.len() + usize::from(!text.is_empty()) + children.len(),
                );
                for (k, v) in attrs {
                    let (mut kb, mut vb) = (Vec::new(), Vec::new());
                    write_str(k.as_bytes(), &mut kb)?;
                    write_str(v, &mut vb)?;
                    pairs.push((k.into_bytes(), kb, vb));
                }
                if !text.is_empty() {
                    let (mut kb, mut vb) = (Vec::new(), Vec::new());
                    write_str(b"#text", &mut kb)?;
                    write_str(&text, &mut vb)?;
                    pairs.push((b"#text".to_vec(), kb, vb));
                }
                for (tag, list) in children {
                    let (mut kb, mut vb) = (Vec::new(), Vec::new());
                    write_str(tag, &mut kb)?;
                    if list.len() == 1 {
                        encode_node(tape, facts, list[0], opts, depth + 1, &mut vb, scratch)?;
                    } else {
                        write_len(list.len(), Some((0x90, 15)), [0, 0xDC, 0xDD], &mut vb)?;
                        for el in list {
                            encode_node(tape, facts, el, opts, depth + 1, &mut vb, scratch)?;
                        }
                    }
                    pairs.push((tag.to_vec(), kb, vb));
                }
                write_len(pairs.len(), Some((0x80, 15)), [0, 0xDE, 0xDF], out)?;
                if opts.sort_keys {
                    pairs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                }
                for (_, kb, vb) in pairs {
                    out.extend_from_slice(&kb);
                    out.extend_from_slice(&vb);
                }
            }
        }
        _ => out.push(0xC0),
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
        ScalarValue::Date32(d) => {
            scratch.clear();
            write_date32_bytes(*d, scratch);
            write_str(scratch, out)?;
        }
        ScalarValue::Timestamp64 { ticks, unit, .. } => write_ts_ticks(*ticks, *unit as u32, out),
        ScalarValue::Float64(v) => write_float(*v, opts.compact_floats, out),
        ScalarValue::Utf8(s) => write_str(s.as_bytes(), out)?,
        ScalarValue::Binary(b) | ScalarValue::Variant(b) => write_bin(b, out)?,
        ScalarValue::List(xs) => {
            write_len(xs.len(), Some((0x90, 15)), [0, 0xDC, 0xDD], out)?;
            for x in xs {
                encode_scalar(x, opts, depth + 1, out, scratch)?;
            }
        }
        ScalarValue::Struct(fs) => {
            write_len(fs.len(), Some((0x80, 15)), [0, 0xDE, 0xDF], out)?;
            if opts.sort_keys {
                let mut ord: Vec<usize> = (0..fs.len()).collect();
                ord.sort_by(|&a, &b| fs[a].0.as_bytes().cmp(fs[b].0.as_bytes()));
                for i in ord {
                    write_str(fs[i].0.as_bytes(), out)?;
                    encode_scalar(&fs[i].1, opts, depth + 1, out, scratch)?;
                }
            } else {
                for (k, v) in fs {
                    write_str(k.as_bytes(), out)?;
                    encode_scalar(v, opts, depth + 1, out, scratch)?;
                }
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
