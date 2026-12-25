//! Streaming MessagePack writer implementing [`crate::model::write::FormatWriter`].

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::host::ByteWrite;
use crate::model::facts::{FactKind, FactMask, TreeFacts};
use crate::model::format::FormatId;
use crate::model::write::{
    FormatWriter, WriteError, WriteOptions, WriteReport, present_facts, write_date32_bytes,
    write_decimal128_bytes,
};
use crate::model::{NodeKind, TreeTape, node_flags};

#[cfg(feature = "__columnar")]
use crate::model::columnar::ScalarValue;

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

    fn flush_buf(
        &mut self,
        out: &mut dyn ByteWrite,
        dropped: FactMask,
    ) -> Result<WriteReport, WriteError> {
        out.write_all(&self.buf)?;
        let n = self.buf.len() as u64;
        self.bytes_written += n;
        Ok(WriteReport {
            bytes_written: n,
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
    encode_node(tape, facts, 0, opts, 0, &mut out, &mut scratch)?;
    Ok(out)
}

#[inline]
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

#[inline]
fn write_i64(v: i64, out: &mut Vec<u8>) {
    if v >= 0 {
        return write_u64(v as u64, out);
    }
    let be = v.to_be_bytes();
    let (tag, st) = if v >= -32 {
        return out.push(v as u8);
    } else if v >= -128 {
        (0xD0, 7)
    } else if v >= i64::from(i16::MIN) {
        (0xD1, 6)
    } else if v >= i64::from(i32::MIN) {
        (0xD2, 4)
    } else {
        (0xD3, 0)
    };
    out.push(tag);
    out.extend_from_slice(&be[st..]);
}

#[inline]
fn write_float(v: f64, compact: bool, out: &mut Vec<u8>) {
    if compact && f64::from(v as f32).to_bits() == v.to_bits() {
        out.push(0xCA);
        return out.extend_from_slice(&(v as f32).to_be_bytes());
    }
    out.push(0xCB);
    out.extend_from_slice(&v.to_be_bytes());
}

fn write_len(
    len: usize,
    fix: Option<(u8, u32)>,
    tags: [u8; 3],
    out: &mut Vec<u8>,
) -> Result<(), MsgPackError> {
    let len = u32::try_from(len).map_err(|_| MsgPackError::LimitExceeded(0))?;
    let be = len.to_be_bytes();
    if let Some((base, max)) = fix
        && len <= max
    {
        out.push(base | len as u8);
        return Ok(());
    }
    let (tag, st) = if tags[0] != 0 && len <= 0xFF {
        (tags[0], 3)
    } else if len <= 0xFFFF {
        (tags[1], 2)
    } else {
        (tags[2], 0)
    };
    out.push(tag);
    out.extend_from_slice(&be[st..]);
    Ok(())
}

fn write_str(s: &[u8], out: &mut Vec<u8>) -> Result<(), MsgPackError> {
    write_len(s.len(), Some((0xA0, 31)), [0xD9, 0xDA, 0xDB], out)?;
    out.extend_from_slice(s);
    Ok(())
}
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
    let (tps, mul) = [
        (1i128, 1_000_000_000),
        (1_000, 1_000_000),
        (1_000_000, 1_000),
        (1_000_000_000, 1),
    ][(unit_code & 3) as usize];
    let t = i128::from(ticks);
    encode_timestamp(
        t.div_euclid(tps) as i64,
        (t.rem_euclid(tps) * mul) as u32,
        out,
    );
}

fn collect_children(tape: &TreeTape<'_>, idx: usize, n: u32) -> Vec<usize> {
    let end = idx.saturating_add(n as usize).min(tape.nodes().len());
    let (mut kids, mut cur) = (Vec::new(), idx + 1);
    while cur < end {
        kids.push(cur);
        cur = tape.next_sibling(cur);
    }
    kids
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
    match node.kind() {
        Some(NodeKind::Null) => out.push(0xC0),
        Some(NodeKind::False) => out.push(0xC2),
        Some(NodeKind::True) => out.push(0xC3),
        Some(NodeKind::Int) => write_i64(node.lo() as i64, out),
        Some(NodeKind::Uint) => write_u64(node.lo(), out),
        Some(NodeKind::Float) => write_float(f64::from_bits(node.lo()), opts.compact_floats, out),
        Some(NodeKind::Bytes) => write_bin(tape.raw_bytes(node).unwrap_or(&[]), out)?,
        Some(NodeKind::String) if (node.flags() & node_flags::NEEDS_DECODE) != 0 => {
            scratch.clear();
            let _ = tape.decode_string(node, scratch);
            write_str(scratch, out)?;
        }
        Some(NodeKind::String | NodeKind::Text | NodeKind::Attr) => {
            write_str(tape.raw_bytes(node).unwrap_or(&[]), out)?
        }
        Some(NodeKind::Number) => {
            let raw = tape.raw_bytes(node).unwrap_or(b"0");
            let Ok(s) = core::str::from_utf8(raw) else {
                out.push(0xC0);
                return Ok(());
            };
            if let Ok(v) = s.parse::<i64>() {
                write_i64(v, out);
            } else if let Ok(v) = s.parse::<u64>() {
                write_u64(v, out);
            } else if let Ok(v) = s.parse::<f64>() {
                write_float(v, opts.compact_floats, out);
            } else {
                write_str(raw, out)?;
            }
        }
        Some(NodeKind::Date32) => {
            scratch.clear();
            write_date32_bytes(node.lo() as i32, scratch);
            write_str(scratch, out)?;
        }
        Some(NodeKind::Timestamp64) => write_ts_ticks(node.lo() as i64, (node.n() >> 16) & 3, out),
        Some(NodeKind::Decimal64) => {
            scratch.clear();
            write_decimal128_bytes(
                i128::from(node.lo() as i64),
                ((node.n() >> 8) & 0xFF) as i8,
                scratch,
            );
            write_str(scratch, out)?;
        }
        Some(NodeKind::Array) => {
            let kids = collect_children(tape, idx, node.n());
            write_len(kids.len(), Some((0x90, 15)), [0, 0xDC, 0xDD], out)?;
            for c in kids {
                encode_node(tape, facts, c, opts, depth + 1, out, scratch)?;
            }
        }
        Some(NodeKind::Object) => {
            let kids = collect_children(tape, idx, node.n());
            write_len(kids.len() / 2, Some((0x80, 15)), [0, 0xDE, 0xDF], out)?;
            if opts.sort_keys && kids.len() >= 2 {
                let mut enc = Vec::with_capacity(kids.len() / 2);
                for pair in kids.chunks_exact(2) {
                    let (mut kb, mut vb) = (Vec::new(), Vec::new());
                    encode_node(tape, facts, pair[0], opts, depth + 1, &mut kb, scratch)?;
                    encode_node(tape, facts, pair[1], opts, depth + 1, &mut vb, scratch)?;
                    let kn = tape.nodes()[pair[0]];
                    let sk = match kn.kind() {
                        Some(NodeKind::String) if (kn.flags() & node_flags::NEEDS_DECODE) != 0 => {
                            scratch.clear();
                            let _ = tape.decode_string(kn, scratch);
                            (false, scratch.clone())
                        }
                        Some(NodeKind::String | NodeKind::Text | NodeKind::Attr) => {
                            (false, tape.raw_bytes(kn).unwrap_or(&[]).to_vec())
                        }
                        _ => (true, kb.clone()),
                    };
                    enc.push((sk, kb, vb));
                }
                enc.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                for (_, kb, vb) in enc {
                    out.extend_from_slice(&kb);
                    out.extend_from_slice(&vb);
                }
            } else {
                for &c in &kids[..kids.len() & !1] {
                    encode_node(tape, facts, c, opts, depth + 1, out, scratch)?;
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
                let mut b = Vec::new();
                crate::model::write::write_i128_bytes(*v, &mut b);
                write_str(&b, out)?;
            }
        }
        ScalarValue::Decimal128 { value, scale, .. } => {
            let mut b = Vec::new();
            write_decimal128_bytes(*value, *scale, &mut b);
            write_str(&b, out)?;
        }
        ScalarValue::Date32(d) => {
            let mut b = Vec::new();
            write_date32_bytes(*d, &mut b);
            write_str(&b, out)?;
        }
        ScalarValue::Timestamp64 { ticks, unit, .. } => write_ts_ticks(*ticks, *unit as u32, out),
        ScalarValue::Float64(v) => write_float(*v, opts.compact_floats, out),
        ScalarValue::Utf8(s) => write_str(s.as_bytes(), out)?,
        ScalarValue::Binary(b) | ScalarValue::Variant(b) => write_bin(b, out)?,
        ScalarValue::List(xs) => {
            write_len(xs.len(), Some((0x90, 15)), [0, 0xDC, 0xDD], out)?;
            for x in xs {
                encode_scalar(x, opts, depth + 1, out)?;
            }
        }
        ScalarValue::Struct(fs) => {
            write_len(fs.len(), Some((0x80, 15)), [0, 0xDE, 0xDF], out)?;
            let mut ord: Vec<usize> = (0..fs.len()).collect();
            if opts.sort_keys {
                ord.sort_by(|&a, &b| fs[a].0.as_bytes().cmp(fs[b].0.as_bytes()));
            }
            for i in ord {
                write_str(fs[i].0.as_bytes(), out)?;
                encode_scalar(&fs[i].1, opts, depth + 1, out)?;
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
        let dropped = present_facts(tape, facts).difference(FormatId::MsgPack.caps().native_facts);
        self.buf.clear();
        encode_node(
            tape,
            facts,
            0,
            self.opts,
            0,
            &mut self.buf,
            &mut self.scratch,
        )
        .map_err(mp_err_to_write)?;
        self.flush_buf(out, dropped)
    }

    #[cfg(feature = "__columnar")]
    fn write_scalar(
        &mut self,
        value: &ScalarValue,
        out: &mut dyn ByteWrite,
    ) -> Result<WriteReport, WriteError> {
        self.buf.clear();
        encode_scalar(value, self.opts, 0, &mut self.buf).map_err(mp_err_to_write)?;
        self.flush_buf(out, FactMask::NONE)
    }

    fn finish(&mut self, out: &mut dyn ByteWrite) -> Result<WriteReport, WriteError> {
        out.flush()?;
        Ok(WriteReport {
            bytes_written: self.bytes_written,
            dropped_facts: FactMask::NONE,
        })
    }
}
