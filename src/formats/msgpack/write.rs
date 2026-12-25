//! Streaming MessagePack writer implementing [`crate::model::write::FormatWriter`].

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::host::ByteWrite;
use crate::model::facts::{FactKind, TreeFacts};
use crate::model::format::FormatId;
use crate::model::write::{
    FormatWriter, WriteError, WriteOptions, WriteReport, present_facts, write_date32_bytes,
    write_decimal128_bytes,
};
use crate::model::{NodeKind, TreeTape, node_flags};

#[cfg(feature = "__columnar")]
use crate::model::columnar::{ScalarValue, TimeUnit};

use super::{DEFAULT_MAX_DEPTH, MsgPackError, encode_timestamp};

/// Options controlling MessagePack serialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MsgPackWriteOptions {
    /// Sort map keys lexicographically by encoded key bytes (default `false`).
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
            ..MsgPackWriteOptions::default()
        }))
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
    let mut out = Vec::new();
    let mut scratch = Vec::new();
    encode_tape_node(tape, facts, 0, opts, 0, &mut out, &mut scratch)?;
    Ok(out)
}

/// Serializes a [`ScalarValue`] into an owned MessagePack byte buffer.
#[cfg(feature = "__columnar")]
pub fn scalar_to_bytes(val: &ScalarValue) -> Result<Vec<u8>, MsgPackError> {
    let mut out = Vec::new();
    encode_scalar(val, MsgPackWriteOptions::default(), 0, &mut out)?;
    Ok(out)
}

#[inline]
fn write_u64(v: u64, out: &mut Vec<u8>) {
    if v <= 127 {
        out.push(v as u8);
    } else if v <= u64::from(u8::MAX) {
        out.extend_from_slice(&[0xCC, v as u8]);
    } else if v <= u64::from(u16::MAX) {
        out.push(0xCD);
        out.extend_from_slice(&(v as u16).to_be_bytes());
    } else if v <= u64::from(u32::MAX) {
        out.push(0xCE);
        out.extend_from_slice(&(v as u32).to_be_bytes());
    } else {
        out.push(0xCF);
        out.extend_from_slice(&v.to_be_bytes());
    }
}

#[inline]
fn write_i64(v: i64, out: &mut Vec<u8>) {
    if v >= 0 {
        write_u64(v as u64, out);
    } else if v >= -32 {
        out.push(v as u8);
    } else if v >= i64::from(i8::MIN) {
        out.extend_from_slice(&[0xD0, v as u8]);
    } else if v >= i64::from(i16::MIN) {
        out.push(0xD1);
        out.extend_from_slice(&(v as i16).to_be_bytes());
    } else if v >= i64::from(i32::MIN) {
        out.push(0xD2);
        out.extend_from_slice(&(v as i32).to_be_bytes());
    } else {
        out.push(0xD3);
        out.extend_from_slice(&v.to_be_bytes());
    }
}

#[inline]
fn write_float(v: f64, compact: bool, out: &mut Vec<u8>) {
    if compact {
        let f = v as f32;
        if f64::from(f).to_bits() == v.to_bits() {
            out.push(0xCA);
            out.extend_from_slice(&f.to_bits().to_be_bytes());
            return;
        }
    }
    out.push(0xCB);
    out.extend_from_slice(&v.to_bits().to_be_bytes());
}

fn write_str(s: &[u8], out: &mut Vec<u8>) -> Result<(), MsgPackError> {
    let len = u32::try_from(s.len()).map_err(|_| MsgPackError::LimitExceeded(0))?;
    if len <= 31 {
        out.push(0xA0 | (len as u8));
    } else if len <= u32::from(u8::MAX) {
        out.extend_from_slice(&[0xD9, len as u8]);
    } else if len <= u32::from(u16::MAX) {
        out.push(0xDA);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(0xDB);
        out.extend_from_slice(&len.to_be_bytes());
    }
    out.extend_from_slice(s);
    Ok(())
}

fn write_bin(b: &[u8], out: &mut Vec<u8>) -> Result<(), MsgPackError> {
    let len = u32::try_from(b.len()).map_err(|_| MsgPackError::LimitExceeded(0))?;
    if len <= u32::from(u8::MAX) {
        out.extend_from_slice(&[0xC4, len as u8]);
    } else if len <= u32::from(u16::MAX) {
        out.push(0xC5);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(0xC6);
        out.extend_from_slice(&len.to_be_bytes());
    }
    out.extend_from_slice(b);
    Ok(())
}

fn write_ext(ext_type: i8, data: &[u8], out: &mut Vec<u8>) -> Result<(), MsgPackError> {
    let len = u32::try_from(data.len()).map_err(|_| MsgPackError::LimitExceeded(0))?;
    match len {
        1 => out.extend_from_slice(&[0xD4, ext_type as u8]),
        2 => out.extend_from_slice(&[0xD5, ext_type as u8]),
        4 => out.extend_from_slice(&[0xD6, ext_type as u8]),
        8 => out.extend_from_slice(&[0xD7, ext_type as u8]),
        16 => out.extend_from_slice(&[0xD8, ext_type as u8]),
        0..=255 => out.extend_from_slice(&[0xC7, len as u8, ext_type as u8]),
        256..=65535 => {
            out.push(0xC8);
            out.extend_from_slice(&(len as u16).to_be_bytes());
            out.push(ext_type as u8);
        }
        _ => {
            out.push(0xC9);
            out.extend_from_slice(&len.to_be_bytes());
            out.push(ext_type as u8);
        }
    }
    out.extend_from_slice(data);
    Ok(())
}

fn write_array_head(len: usize, out: &mut Vec<u8>) -> Result<(), MsgPackError> {
    let len = u32::try_from(len).map_err(|_| MsgPackError::LimitExceeded(0))?;
    if len <= 15 {
        out.push(0x90 | (len as u8));
    } else if len <= u32::from(u16::MAX) {
        out.push(0xDC);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(0xDD);
        out.extend_from_slice(&len.to_be_bytes());
    }
    Ok(())
}

fn write_map_head(len: usize, out: &mut Vec<u8>) -> Result<(), MsgPackError> {
    let len = u32::try_from(len).map_err(|_| MsgPackError::LimitExceeded(0))?;
    if len <= 15 {
        out.push(0x80 | (len as u8));
    } else if len <= u32::from(u16::MAX) {
        out.push(0xDE);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(0xDF);
        out.extend_from_slice(&len.to_be_bytes());
    }
    Ok(())
}

#[inline]
fn write_ts_ticks(ticks: i64, unit_code: u32, out: &mut Vec<u8>) {
    let (tps, ns_mul): (i128, i128) = match unit_code {
        0 => (1, 1_000_000_000),
        1 => (1_000, 1_000_000),
        2 => (1_000_000, 1_000),
        _ => (1_000_000_000, 1),
    };
    let t = i128::from(ticks);
    let sec = t.div_euclid(tps) as i64;
    let nsec = (t.rem_euclid(tps) * ns_mul) as u32;
    encode_timestamp(sec, nsec, out);
}

fn encode_tape_node(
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
    let nodes = tape.nodes();
    let Some(&node) = nodes.get(idx) else {
        out.push(0xC0);
        return Ok(());
    };

    // Preserve opaque MessagePack extensions recorded in `TreeFacts`.
    if let Some(f) = facts {
        for entry in f.facts_for(idx as u32) {
            if let FactKind::MsgPackExt { ext_type, data } = entry.kind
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
        Some(NodeKind::String) => {
            if (node.flags() & node_flags::NEEDS_DECODE) == 0 {
                write_str(tape.raw_bytes(node).unwrap_or(&[]), out)?;
            } else {
                scratch.clear();
                let _ = tape.decode_string(node, scratch);
                write_str(scratch, out)?;
            }
        }
        Some(NodeKind::Number) => {
            let raw = tape.raw_bytes(node).unwrap_or(b"0");
            if let Ok(s) = core::str::from_utf8(raw) {
                if let Ok(v) = s.parse::<i64>() {
                    write_i64(v, out);
                } else if let Ok(v) = s.parse::<u64>() {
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
        Some(NodeKind::Date32) => {
            scratch.clear();
            write_date32_bytes(node.lo() as i32, scratch);
            write_str(scratch, out)?;
        }
        Some(NodeKind::Timestamp64) => {
            write_ts_ticks(node.lo() as i64, (node.n() >> 16) & 3, out);
        }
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
            let end = idx.saturating_add(node.n() as usize).min(nodes.len());
            let mut count = 0usize;
            let mut cur = idx + 1;
            while cur < end {
                count += 1;
                cur = tape.next_sibling(cur);
            }
            write_array_head(count, out)?;
            cur = idx + 1;
            while cur < end {
                encode_tape_node(tape, facts, cur, opts, depth + 1, out, scratch)?;
                cur = tape.next_sibling(cur);
            }
        }
        Some(NodeKind::Object) => {
            let end = idx.saturating_add(node.n() as usize).min(nodes.len());
            let mut pairs: Vec<(usize, usize)> = Vec::new();
            let mut ki = idx + 1;
            while ki < end {
                let vi = tape.next_sibling(ki);
                if vi >= end {
                    break;
                }
                pairs.push((ki, vi));
                ki = tape.next_sibling(vi);
            }
            write_map_head(pairs.len(), out)?;
            if opts.sort_keys && !pairs.is_empty() {
                let mut enc: Vec<(Vec<u8>, Vec<u8>)> = Vec::with_capacity(pairs.len());
                for (k, v) in pairs {
                    let mut kb = Vec::new();
                    let mut vb = Vec::new();
                    encode_tape_node(tape, facts, k, opts, depth + 1, &mut kb, scratch)?;
                    encode_tape_node(tape, facts, v, opts, depth + 1, &mut vb, scratch)?;
                    enc.push((kb, vb));
                }
                enc.sort_by(|a, b| a.0.cmp(&b.0));
                for (kb, vb) in enc {
                    out.extend_from_slice(&kb);
                    out.extend_from_slice(&vb);
                }
            } else {
                for (k, v) in pairs {
                    encode_tape_node(tape, facts, k, opts, depth + 1, out, scratch)?;
                    encode_tape_node(tape, facts, v, opts, depth + 1, out, scratch)?;
                }
            }
        }
        Some(NodeKind::Text | NodeKind::Attr) => {
            write_str(tape.raw_bytes(node).unwrap_or(&[]), out)?;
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
        ScalarValue::Bool(false) => out.push(0xC2),
        ScalarValue::Bool(true) => out.push(0xC3),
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
        ScalarValue::Date32(days) => {
            let mut b = Vec::new();
            write_date32_bytes(*days, &mut b);
            write_str(&b, out)?;
        }
        ScalarValue::Timestamp64 { ticks, unit, .. } => {
            let u = match unit {
                TimeUnit::Second => 0,
                TimeUnit::Millisecond => 1,
                TimeUnit::Microsecond => 2,
                TimeUnit::Nanosecond => 3,
            };
            write_ts_ticks(*ticks, u, out);
        }
        ScalarValue::Float64(v) => write_float(*v, opts.compact_floats, out),
        ScalarValue::Utf8(s) => write_str(s.as_bytes(), out)?,
        ScalarValue::Binary(b) => write_bin(b, out)?,
        ScalarValue::List(items) => {
            write_array_head(items.len(), out)?;
            for item in items {
                encode_scalar(item, opts, depth + 1, out)?;
            }
        }
        ScalarValue::Struct(fields) => {
            write_map_head(fields.len(), out)?;
            if opts.sort_keys && !fields.is_empty() {
                let mut order: Vec<usize> = (0..fields.len()).collect();
                order.sort_by(|&a, &b| fields[a].0.as_bytes().cmp(fields[b].0.as_bytes()));
                for idx in order {
                    write_str(fields[idx].0.as_bytes(), out)?;
                    encode_scalar(&fields[idx].1, opts, depth + 1, out)?;
                }
            } else {
                for (k, v) in fields {
                    write_str(k.as_bytes(), out)?;
                    encode_scalar(v, opts, depth + 1, out)?;
                }
            }
        }
        ScalarValue::Variant(b) => write_bin(b, out)?,
    }
    Ok(())
}

fn mp_err_to_write(e: MsgPackError) -> WriteError {
    match e {
        MsgPackError::Io(io) => WriteError::from(io),
        MsgPackError::LimitExceeded(_) => WriteError::OutOfMemory,
        MsgPackError::DepthExceeded(_) => {
            WriteError::UnsupportedValue("MessagePack nesting depth exceeded")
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
        encode_tape_node(
            tape,
            facts,
            0,
            self.opts,
            0,
            &mut self.buf,
            &mut self.scratch,
        )
        .map_err(mp_err_to_write)?;
        out.write_all(&self.buf)?;
        let n = self.buf.len() as u64;
        self.bytes_written += n;
        Ok(WriteReport {
            bytes_written: n,
            dropped_facts: dropped,
        })
    }

    #[cfg(feature = "__columnar")]
    fn write_scalar(
        &mut self,
        value: &ScalarValue,
        out: &mut dyn ByteWrite,
    ) -> Result<WriteReport, WriteError> {
        self.buf.clear();
        encode_scalar(value, self.opts, 0, &mut self.buf).map_err(mp_err_to_write)?;
        out.write_all(&self.buf)?;
        let n = self.buf.len() as u64;
        self.bytes_written += n;
        Ok(WriteReport {
            bytes_written: n,
            dropped_facts: crate::model::facts::FactMask::NONE,
        })
    }

    fn finish(&mut self, out: &mut dyn ByteWrite) -> Result<WriteReport, WriteError> {
        out.flush()?;
        Ok(WriteReport {
            bytes_written: self.bytes_written,
            dropped_facts: crate::model::facts::FactMask::NONE,
        })
    }
}
