//! RFC 8949 CBOR streaming writer (`FormatWriter`, deterministic §4.2.1 & non-deterministic).

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::host::ByteWrite;
use crate::model::facts::{FactKind, TreeFacts};
use crate::model::format::FormatId;
use crate::model::write::{
    FormatWriter, WriteError, WriteOptions, WriteReport, present_facts, write_date32_bytes,
};
use crate::model::{NodeKind, TreeTape, node_flags};

#[cfg(feature = "__columnar")]
use crate::model::columnar::{ScalarValue, TimeUnit};

use super::{CborError, DEFAULT_MAX_DEPTH, encode_cbor_float_deterministic, strip_leading_zeros};

/// Options controlling CBOR serialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CborWriteOptions {
    /// Enforce RFC 8949 §4.2.1 Core Deterministic Encoding (shortest headers, shortest lossless
    /// floats, bignum unification, bytewise lexicographically sorted map keys, duplicate rejection).
    pub deterministic: bool,
    /// When `deterministic` is `true`, use RFC 7049 §3.9 length-first key order instead of RFC 8949
    /// §4.2.1 bytewise lexicographic order.
    pub legacy_length_first_keys: bool,
    /// Maximum nesting depth allowed during encoding (default `256`).
    pub max_depth: usize,
}

impl Default for CborWriteOptions {
    #[inline]
    fn default() -> Self {
        Self {
            deterministic: false,
            legacy_length_first_keys: false,
            max_depth: DEFAULT_MAX_DEPTH,
        }
    }
}

/// Streaming CBOR [`FormatWriter`] emitting directly to [`ByteWrite`].
#[derive(Debug, Clone)]
pub struct CborWriter {
    opts: CborWriteOptions,
    buf: Vec<u8>,
    scratch: Vec<u8>,
    bytes_written: u64,
}

impl CborWriter {
    /// Creates a new [`CborWriter`] with explicit [`CborWriteOptions`].
    #[must_use]
    pub fn new(opts: CborWriteOptions) -> Self {
        Self {
            opts,
            buf: Vec::with_capacity(4096),
            scratch: Vec::new(),
            bytes_written: 0,
        }
    }

    /// Creates a [`CborWriter`] from generic [`WriteOptions`] (`sort_keys` enables deterministic
    /// encoding).
    pub fn from_write_options(opts: WriteOptions) -> Result<Self, WriteError> {
        Ok(Self::new(CborWriteOptions {
            deterministic: opts.sort_keys,
            ..CborWriteOptions::default()
        }))
    }
}

/// Serializes `tape` (and optional `facts`) into an owned CBOR byte buffer.
pub fn to_bytes(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    deterministic: bool,
) -> Result<Vec<u8>, CborError> {
    to_bytes_with_options(
        tape,
        facts,
        CborWriteOptions {
            deterministic,
            ..CborWriteOptions::default()
        },
    )
}

/// Serializes `tape` (and optional `facts`) with explicit [`CborWriteOptions`].
pub fn to_bytes_with_options(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    opts: CborWriteOptions,
) -> Result<Vec<u8>, CborError> {
    let mut out = Vec::new();
    let mut scratch = Vec::new();
    encode_tape_node(tape, facts, 0, opts, 0, &mut out, &mut scratch)?;
    Ok(out)
}

/// Serializes a [`ScalarValue`] into an owned CBOR byte buffer.
#[cfg(feature = "__columnar")]
pub fn scalar_to_bytes(val: &ScalarValue, deterministic: bool) -> Result<Vec<u8>, CborError> {
    let opts = CborWriteOptions {
        deterministic,
        ..CborWriteOptions::default()
    };
    let mut out = Vec::new();
    encode_scalar(val, opts, 0, &mut out)?;
    Ok(out)
}

#[inline]
fn write_head(mt: u8, arg: u64, out: &mut Vec<u8>) {
    let major = mt << 5;
    if arg <= 23 {
        out.push(major | (arg as u8));
    } else if arg <= u64::from(u8::MAX) {
        out.push(major | 24);
        out.push(arg as u8);
    } else if arg <= u64::from(u16::MAX) {
        out.push(major | 25);
        out.extend_from_slice(&(arg as u16).to_be_bytes());
    } else if arg <= u64::from(u32::MAX) {
        out.push(major | 26);
        out.extend_from_slice(&(arg as u32).to_be_bytes());
    } else {
        out.push(major | 27);
        out.extend_from_slice(&arg.to_be_bytes());
    }
}

#[inline]
fn write_i64(v: i64, out: &mut Vec<u8>) {
    if v >= 0 {
        write_head(0, v as u64, out);
    } else {
        write_head(1, (-1i64).wrapping_sub(v) as u64, out);
    }
}

#[inline]
fn write_bytes(mt: u8, bytes: &[u8], out: &mut Vec<u8>) {
    write_head(mt, bytes.len() as u64, out);
    out.extend_from_slice(bytes);
}

#[inline]
fn write_float(val: f64, deterministic: bool, out: &mut Vec<u8>) {
    if deterministic {
        encode_cbor_float_deterministic(val, out);
    } else {
        out.push(0xFB);
        out.extend_from_slice(&val.to_bits().to_be_bytes());
    }
}

fn write_bignum(neg: bool, mag: &[u8], deterministic: bool, out: &mut Vec<u8>) {
    let stripped = strip_leading_zeros(mag);
    if deterministic && stripped.len() <= 8 {
        let mut be = [0u8; 8];
        be[8 - stripped.len()..].copy_from_slice(stripped);
        let v = u64::from_be_bytes(be);
        write_head(u8::from(neg), v, out);
        return;
    }
    write_head(6, if neg { 3 } else { 2 }, out);
    write_bytes(2, stripped, out);
}

/// Formats UTC `Timestamp64` ticks into an RFC 3339 string in `out` (`no_std`).
fn format_timestamp64_rfc3339(ticks: i64, unit_code: u32, out: &mut Vec<u8>) {
    let (tps, width): (i128, usize) = match unit_code {
        0 => (1, 0),
        1 => (1_000, 3),
        2 => (1_000_000, 6),
        _ => (1_000_000_000, 9),
    };
    let t = i128::from(ticks);
    let secs = t.div_euclid(tps);
    let frac = t.rem_euclid(tps) as u32;
    let days = secs.div_euclid(86_400) as i64;
    let sod = secs.rem_euclid(86_400) as u32;
    let (y, mo, d) = crate::model::write::civil_from_days_i64(days);
    if y < 0 {
        out.push(b'-');
    }
    let ya = y.unsigned_abs();
    let put2 = |v: u32, dst: &mut Vec<u8>| {
        dst.push(b'0' + (v / 10) as u8);
        dst.push(b'0' + (v % 10) as u8);
    };
    if ya < 10_000 {
        put2((ya / 100) as u32, out);
        put2((ya % 100) as u32, out);
    } else {
        crate::model::write::write_u64_bytes(ya, out);
    }
    out.push(b'-');
    put2(mo, out);
    out.push(b'-');
    put2(d, out);
    out.push(b'T');
    put2(sod / 3600, out);
    out.push(b':');
    put2((sod % 3600) / 60, out);
    out.push(b':');
    put2(sod % 60, out);
    if frac > 0 && width > 0 {
        out.push(b'.');
        let mut digits = [b'0'; 9];
        let mut v = frac;
        for p in (9 - width..9).rev() {
            digits[p] = b'0' + (v % 10) as u8;
            v /= 10;
        }
        let mut end = 9usize;
        while end > 9 - width && digits[end - 1] == b'0' {
            end -= 1;
        }
        out.extend_from_slice(&digits[9 - width..end]);
    }
    out.push(b'Z');
}

fn encode_tape_node(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    idx: usize,
    opts: CborWriteOptions,
    depth: usize,
    out: &mut Vec<u8>,
    scratch: &mut Vec<u8>,
) -> Result<(), CborError> {
    if depth > opts.max_depth {
        return Err(CborError::DepthExceeded(idx as u64));
    }
    let nodes = tape.nodes();
    let Some(&node) = nodes.get(idx) else {
        out.push(0xF6);
        return Ok(());
    };

    // Inspect facts attached to this node.
    let node_facts = facts.map_or(&[][..], |f| f.facts_for(idx as u32));
    let mut tags: Vec<u64> = Vec::new();
    let mut raw_bigint = None;
    let mut raw_decimal = None;
    for entry in node_facts {
        match entry.kind {
            FactKind::CborTag(t) => tags.push(t),
            FactKind::RawBigInt(sp) => raw_bigint = Some(sp),
            FactKind::RawDecimal(sp) => raw_decimal = Some(sp),
            _ => {}
        }
    }

    // Emit outer tags (handling inner semantic tag 0/1/2/3/4 specially below).
    let inner_tag = tags.last().copied();
    let outer_tags = match (inner_tag, node.kind()) {
        (Some(2 | 3), _) if raw_bigint.is_some() => &tags[..tags.len() - 1],
        (Some(4), _) if raw_decimal.is_some() => &tags[..tags.len() - 1],
        (Some(0 | 1), Some(NodeKind::Timestamp64)) => &tags[..tags.len() - 1],
        _ => &tags[..],
    };
    for &t in outer_tags {
        write_head(6, t, out);
    }

    // Specialized fact-driven encodings.
    if let (Some(t @ (2 | 3)), Some(sp), Some(f)) = (inner_tag, raw_bigint, facts)
        && let Some(mag) = f.resolve_span(sp, tape.src())
    {
        write_bignum(t == 3, mag, opts.deterministic, out);
        return Ok(());
    }
    if let (Some(4), Some(sp), Some(f)) = (inner_tag, raw_decimal, facts)
        && let Some(raw) = f.resolve_span(sp, tape.src())
    {
        write_head(6, 4, out);
        out.extend_from_slice(raw);
        return Ok(());
    }

    match node.kind() {
        Some(NodeKind::Null) => out.push(0xF6),
        Some(NodeKind::False) => out.push(0xF4),
        Some(NodeKind::True) => out.push(0xF5),
        Some(NodeKind::Int) => write_i64(node.lo() as i64, out),
        Some(NodeKind::Uint) => write_head(0, node.lo(), out),
        Some(NodeKind::Float) => write_float(f64::from_bits(node.lo()), opts.deterministic, out),
        Some(NodeKind::Bytes) => write_bytes(2, tape.raw_bytes(node).unwrap_or(&[]), out),
        Some(NodeKind::String) => {
            if (node.flags() & node_flags::NEEDS_DECODE) == 0 {
                write_bytes(3, tape.raw_bytes(node).unwrap_or(&[]), out);
            } else {
                scratch.clear();
                let _ = tape.decode_string(node, scratch);
                write_bytes(3, scratch, out);
            }
        }
        Some(NodeKind::Number) => {
            // Check for below-i64::MIN MT 1 integer stored via RawBigInt without Tag 2/3.
            if let (Some(sp), Some(f)) = (raw_bigint, facts)
                && let Some(mag) = f.resolve_span(sp, tape.src())
                && mag.len() <= 8
            {
                let mut be = [0u8; 8];
                be[8 - mag.len()..].copy_from_slice(mag);
                write_head(1, u64::from_be_bytes(be), out);
                return Ok(());
            }
            let raw = tape.raw_bytes(node).unwrap_or(b"0");
            if let Ok(s) = core::str::from_utf8(raw) {
                if let Ok(v) = s.parse::<i64>() {
                    write_i64(v, out);
                } else if let Ok(v) = s.parse::<u64>() {
                    write_head(0, v, out);
                } else if let Ok(v) = s.parse::<f64>() {
                    write_float(v, opts.deterministic, out);
                } else {
                    write_bytes(3, raw, out);
                }
            } else {
                out.push(0xF6);
            }
        }
        Some(NodeKind::Date32) => {
            scratch.clear();
            write_date32_bytes(node.lo() as i32, scratch);
            write_bytes(3, scratch, out);
        }
        Some(NodeKind::Timestamp64) => {
            let ticks = node.lo() as i64;
            let unit = (node.n() >> 16) & 3;
            if inner_tag == Some(1) {
                write_head(6, 1, out);
                let tps: i128 = match unit {
                    0 => 1,
                    1 => 1_000,
                    2 => 1_000_000,
                    _ => 1_000_000_000,
                };
                let t = i128::from(ticks);
                if t % tps == 0 {
                    let s = t / tps;
                    if let Ok(si) = i64::try_from(s) {
                        write_i64(si, out);
                    } else {
                        write_float(s as f64, opts.deterministic, out);
                    }
                } else {
                    write_float((t as f64) / (tps as f64), opts.deterministic, out);
                }
            } else {
                write_head(6, 0, out);
                scratch.clear();
                format_timestamp64_rfc3339(ticks, unit, scratch);
                write_bytes(3, scratch, out);
            }
        }
        Some(NodeKind::Decimal64) => {
            let mant = node.lo() as i64;
            let scale = ((node.n() >> 8) & 0xFF) as i8;
            write_head(6, 4, out);
            write_head(4, 2, out);
            write_i64(-i64::from(scale), out);
            write_i64(mant, out);
        }
        Some(NodeKind::Array) => {
            let end = idx.saturating_add(node.n() as usize).min(nodes.len());
            let mut count = 0u64;
            let mut cur = idx + 1;
            while cur < end {
                count += 1;
                cur = tape.next_sibling(cur);
            }
            write_head(4, count, out);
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
            write_head(5, pairs.len() as u64, out);
            if opts.deterministic && !pairs.is_empty() {
                let mut encoded: Vec<(Vec<u8>, Vec<u8>)> = Vec::with_capacity(pairs.len());
                for (k, v) in pairs {
                    let mut kb = Vec::new();
                    let mut vb = Vec::new();
                    encode_tape_node(tape, facts, k, opts, depth + 1, &mut kb, scratch)?;
                    encode_tape_node(tape, facts, v, opts, depth + 1, &mut vb, scratch)?;
                    encoded.push((kb, vb));
                }
                if opts.legacy_length_first_keys {
                    encoded.sort_by(|a, b| a.0.len().cmp(&b.0.len()).then_with(|| a.0.cmp(&b.0)));
                } else {
                    encoded.sort_by(|a, b| a.0.cmp(&b.0));
                }
                for w in encoded.windows(2) {
                    if w[0].0 == w[1].0 {
                        return Err(CborError::DuplicateCanonicalKey);
                    }
                }
                for (kb, vb) in encoded {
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
            write_bytes(3, tape.raw_bytes(node).unwrap_or(&[]), out);
        }
        _ => out.push(0xF6),
    }
    Ok(())
}

#[cfg(feature = "__columnar")]
fn encode_scalar(
    val: &ScalarValue,
    opts: CborWriteOptions,
    depth: usize,
    out: &mut Vec<u8>,
) -> Result<(), CborError> {
    if depth > opts.max_depth {
        return Err(CborError::DepthExceeded(0));
    }
    match val {
        ScalarValue::Null | ScalarValue::Absent => out.push(0xF6),
        ScalarValue::Bool(false) => out.push(0xF4),
        ScalarValue::Bool(true) => out.push(0xF5),
        ScalarValue::Int32(v) => write_i64(i64::from(*v), out),
        ScalarValue::Int64(v) => write_i64(*v, out),
        ScalarValue::UInt64(v) => write_head(0, *v, out),
        ScalarValue::Int128(v) => {
            if let Ok(iv) = i64::try_from(*v) {
                write_i64(iv, out);
            } else if *v >= 0 {
                write_bignum(false, &(*v as u128).to_be_bytes(), opts.deterministic, out);
            } else {
                let mag = (-1i128 - *v) as u128;
                write_bignum(true, &mag.to_be_bytes(), opts.deterministic, out);
            }
        }
        ScalarValue::Decimal128 { value, scale, .. } => {
            write_head(6, 4, out);
            write_head(4, 2, out);
            write_i64(-i64::from(*scale), out);
            encode_scalar(&ScalarValue::Int128(*value), opts, depth + 1, out)?;
        }
        ScalarValue::Date32(days) => {
            let mut b = Vec::new();
            write_date32_bytes(*days, &mut b);
            write_bytes(3, &b, out);
        }
        ScalarValue::Timestamp64 { ticks, unit, .. } => {
            write_head(6, 0, out);
            let u = match unit {
                TimeUnit::Second => 0,
                TimeUnit::Millisecond => 1,
                TimeUnit::Microsecond => 2,
                TimeUnit::Nanosecond => 3,
            };
            let mut b = Vec::new();
            format_timestamp64_rfc3339(*ticks, u, &mut b);
            write_bytes(3, &b, out);
        }
        ScalarValue::Float64(v) => write_float(*v, opts.deterministic, out),
        ScalarValue::Utf8(s) => write_bytes(3, s.as_bytes(), out),
        ScalarValue::Binary(b) => write_bytes(2, b, out),
        ScalarValue::List(items) => {
            write_head(4, items.len() as u64, out);
            for item in items {
                encode_scalar(item, opts, depth + 1, out)?;
            }
        }
        ScalarValue::Struct(fields) => {
            write_head(5, fields.len() as u64, out);
            if opts.deterministic && !fields.is_empty() {
                let mut enc: Vec<(Vec<u8>, Vec<u8>)> = Vec::with_capacity(fields.len());
                for (k, v) in fields {
                    let mut kb = Vec::new();
                    let mut vb = Vec::new();
                    write_bytes(3, k.as_bytes(), &mut kb);
                    encode_scalar(v, opts, depth + 1, &mut vb)?;
                    enc.push((kb, vb));
                }
                if opts.legacy_length_first_keys {
                    enc.sort_by(|a, b| a.0.len().cmp(&b.0.len()).then_with(|| a.0.cmp(&b.0)));
                } else {
                    enc.sort_by(|a, b| a.0.cmp(&b.0));
                }
                for w in enc.windows(2) {
                    if w[0].0 == w[1].0 {
                        return Err(CborError::DuplicateCanonicalKey);
                    }
                }
                for (kb, vb) in enc {
                    out.extend_from_slice(&kb);
                    out.extend_from_slice(&vb);
                }
            } else {
                for (k, v) in fields {
                    write_bytes(3, k.as_bytes(), out);
                    encode_scalar(v, opts, depth + 1, out)?;
                }
            }
        }
        ScalarValue::Variant(b) => write_bytes(2, b, out),
    }
    Ok(())
}

fn cbor_err_to_write(e: CborError) -> WriteError {
    match e {
        CborError::Io(io) => WriteError::from(io),
        CborError::DuplicateCanonicalKey => {
            WriteError::UnsupportedValue("duplicate canonical CBOR map key")
        }
        CborError::DepthExceeded(_) => WriteError::UnsupportedValue("CBOR nesting depth exceeded"),
        CborError::LimitExceeded(_) => WriteError::OutOfMemory,
        _ => WriteError::UnsupportedValue("CBOR serialization error"),
    }
}

impl FormatWriter for CborWriter {
    #[inline]
    fn format(&self) -> FormatId {
        FormatId::Cbor
    }

    fn write_tree(
        &mut self,
        tape: &TreeTape<'_>,
        facts: Option<&TreeFacts>,
        out: &mut dyn ByteWrite,
    ) -> Result<WriteReport, WriteError> {
        let dropped = present_facts(tape, facts).difference(FormatId::Cbor.caps().native_facts);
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
        .map_err(cbor_err_to_write)?;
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
        encode_scalar(value, self.opts, 0, &mut self.buf).map_err(cbor_err_to_write)?;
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
