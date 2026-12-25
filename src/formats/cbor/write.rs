//! RFC 8949 CBOR streaming writer (`FormatWriter`, deterministic §4.2.1 & non-deterministic).

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::host::ByteWrite;
use crate::model::facts::{FactKind, FactMask, TreeFacts};
use crate::model::format::FormatId;
use crate::model::write::{
    FormatWriter, WriteError, WriteOptions, WriteReport, present_facts, write_date32_bytes,
};
use crate::model::{NodeKind, TreeTape, node_flags};

#[cfg(feature = "__columnar")]
use crate::model::columnar::{ScalarValue, TimeUnit};

use super::decode::read_head;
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

    /// Creates a [`CborWriter`] from generic [`WriteOptions`] (`sort_keys` enables deterministic).
    pub fn from_write_options(opts: WriteOptions) -> Result<Self, WriteError> {
        Ok(Self::new(CborWriteOptions {
            deterministic: opts.sort_keys,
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
            ..Default::default()
        },
    )
}

/// Serializes `tape` (and optional `facts`) with explicit [`CborWriteOptions`].
pub fn to_bytes_with_options(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    opts: CborWriteOptions,
) -> Result<Vec<u8>, CborError> {
    let (mut out, mut scratch) = (Vec::new(), Vec::new());
    encode_node(tape, facts, 0, opts, 0, &mut out, &mut scratch)?;
    Ok(out)
}

#[inline]
fn write_head(mt: u8, arg: u64, out: &mut Vec<u8>) {
    let (m, be) = (mt << 5, arg.to_be_bytes());
    let (ai, st) = match arg {
        0..=23 => return out.push(m | arg as u8),
        24..=0xFF => (24, 7),
        0x100..=0xFFFF => (25, 6),
        0x1_0000..=0xFFFF_FFFF => (26, 4),
        _ => (27, 0),
    };
    out.push(m | ai);
    out.extend_from_slice(&be[st..]);
}

#[inline]
fn write_i64(v: i64, out: &mut Vec<u8>) {
    write_head(
        u8::from(v < 0),
        if v >= 0 {
            v as u64
        } else {
            (-1i64).wrapping_sub(v) as u64
        },
        out,
    );
}

#[inline]
fn write_i128(v: i128, det: bool, out: &mut Vec<u8>) {
    let (neg, mag) = if v >= 0 {
        (false, v as u128)
    } else {
        (true, (-1i128 - v) as u128)
    };
    if let Ok(u) = u64::try_from(mag) {
        write_head(u8::from(neg), u, out);
    } else {
        write_bignum(neg, &mag.to_be_bytes(), det, out);
    }
}

#[inline]
fn write_bytes(mt: u8, bytes: &[u8], out: &mut Vec<u8>) {
    write_head(mt, bytes.len() as u64, out);
    out.extend_from_slice(bytes);
}

#[inline]
fn write_float(val: f64, det: bool, out: &mut Vec<u8>) {
    if det {
        encode_cbor_float_deterministic(val, out);
    } else {
        out.push(0xFB);
        out.extend_from_slice(&val.to_be_bytes());
    }
}

fn write_bignum(neg: bool, mag: &[u8], det: bool, out: &mut Vec<u8>) {
    let s = strip_leading_zeros(mag);
    if det && s.len() <= 8 {
        let mut be = [0u8; 8];
        be[8 - s.len()..].copy_from_slice(s);
        return write_head(u8::from(neg), u64::from_be_bytes(be), out);
    }
    write_head(6, 2 + u64::from(neg), out);
    write_bytes(2, s, out);
}

fn write_ts_rfc3339(ticks: i64, unit: u32, out: &mut Vec<u8>) {
    #[cfg(feature = "__columnar")]
    {
        const U: [TimeUnit; 4] = [
            TimeUnit::Second,
            TimeUnit::Millisecond,
            TimeUnit::Microsecond,
            TimeUnit::Nanosecond,
        ];
        crate::model::write::write_timestamp64_bytes(ticks, U[(unit & 3) as usize], 1, out);
    }
    #[cfg(not(feature = "__columnar"))]
    {
        let (tps, w) =
            [(1i128, 0), (1_000, 3), (1_000_000, 6), (1_000_000_000, 9)][(unit & 3) as usize];
        let (s, f) = (
            i128::from(ticks).div_euclid(tps),
            i128::from(ticks).rem_euclid(tps) as u32,
        );
        write_date32_bytes(s.div_euclid(86_400) as i32, out);
        let d = s.rem_euclid(86_400) as u32;
        let fr = if f > 0 && w > 0 {
            alloc::format!(".{f:0w$}")
        } else {
            alloc::string::String::new()
        };
        let t = alloc::format!("T{:02}:{:02}:{:02}{fr}Z", d / 3600, (d % 3600) / 60, d % 60);
        out.extend_from_slice(t.as_bytes());
    }
}

fn reencode_tag4_det(raw: &[u8], out: &mut Vec<u8>) -> Option<()> {
    let (4, _, _, alen) = read_head(raw, 0).ok()? else {
        return None;
    };
    let (emt, eai, earg, ehlen) = read_head(raw, alen).ok()?;
    let mpos = (emt <= 1 && eai != 31).then_some(alen + ehlen)?;
    let (mmt, mai, marg, mhlen) = read_head(raw, mpos).ok()?;
    let mut tmp = alloc::vec![0xC4, 0x82];
    write_head(emt, earg, &mut tmp);
    match (mmt, mai, marg) {
        (0 | 1, 0..=27, _) => write_head(mmt, marg, &mut tmp),
        (6, 0..=27, 2 | 3) => {
            let (mut cur, mut mag) = (mpos + mhlen, Vec::new());
            let (2, bai, barg, bhlen) = read_head(raw, cur).ok()? else {
                return None;
            };
            let indef = bai == 31;
            cur += usize::from(indef);
            while !indef || *raw.get(cur)? != 0xFF {
                let (mt, ai, arg, hl) = if indef {
                    read_head(raw, cur).ok()?
                } else {
                    (2, bai, barg, bhlen)
                };
                let n = (mt == 2 && ai != 31)
                    .then(|| usize::try_from(arg).ok())
                    .flatten()?;
                mag.extend_from_slice(raw.get(cur + hl..cur + hl + n)?);
                cur += hl + n;
                if !indef {
                    break;
                }
            }
            write_bignum(marg == 3, &mag, true, &mut tmp);
        }
        _ => return None,
    }
    out.extend_from_slice(&tmp);
    Some(())
}

fn finish_sorted_map(
    mut enc: Vec<(Vec<u8>, Vec<u8>)>,
    opts: CborWriteOptions,
    out: &mut Vec<u8>,
) -> Result<(), CborError> {
    if opts.legacy_length_first_keys {
        enc.sort_by(|a, b| a.0.len().cmp(&b.0.len()).then_with(|| a.0.cmp(&b.0)));
    } else {
        enc.sort_by(|a, b| a.0.cmp(&b.0));
    }
    if enc.windows(2).any(|w| w[0].0 == w[1].0) {
        return Err(CborError::DuplicateCanonicalKey);
    }
    for (kb, vb) in enc {
        out.extend_from_slice(&kb);
        out.extend_from_slice(&vb);
    }
    Ok(())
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
    opts: CborWriteOptions,
    depth: usize,
    out: &mut Vec<u8>,
    scratch: &mut Vec<u8>,
) -> Result<(), CborError> {
    if depth > opts.max_depth {
        return Err(CborError::DepthExceeded(idx as u64));
    }
    let Some(&node) = tape.nodes().get(idx) else {
        out.push(0xF6);
        return Ok(());
    };
    let (mut tags, mut raw_bi, mut raw_dec) = (Vec::new(), None, None);
    for e in facts.map_or(&[][..], |f| f.facts_for(idx as u32)) {
        match e.kind {
            FactKind::CborTag(t) => tags.push(t),
            FactKind::RawBigInt(sp) => raw_bi = Some(sp),
            FactKind::RawDecimal(sp) => raw_dec = Some(sp),
            _ => {}
        }
    }
    let inner = tags.last().copied();
    let trim = matches!((inner, node.kind()), (Some(2 | 3), _) if raw_bi.is_some())
        || matches!((inner, node.kind()), (Some(4), _) if raw_dec.is_some())
        || matches!(
            (inner, node.kind()),
            (Some(0 | 1), Some(NodeKind::Timestamp64))
        );
    for &t in &tags[..tags.len() - usize::from(trim)] {
        write_head(6, t, out);
    }
    if let (Some(t @ (2 | 3)), Some(sp), Some(f)) = (inner, raw_bi, facts)
        && let Some(mag) = f.resolve_span(sp, tape.src())
    {
        write_bignum(t == 3, mag, opts.deterministic, out);
        return Ok(());
    }
    if let (Some(4), Some(sp), Some(f)) = (inner, raw_dec, facts)
        && let Some(raw) = f.resolve_span(sp, tape.src())
    {
        if !opts.deterministic {
            out.push(0xC4);
            out.extend_from_slice(raw);
            return Ok(());
        } else if node.kind() != Some(NodeKind::Decimal64) && reencode_tag4_det(raw, out).is_some()
        {
            return Ok(());
        }
    }
    match node.kind() {
        Some(NodeKind::Null) => out.push(0xF6),
        Some(NodeKind::False) => out.push(0xF4),
        Some(NodeKind::True) => out.push(0xF5),
        Some(NodeKind::Int) => write_i64(node.lo() as i64, out),
        Some(NodeKind::Uint) => write_head(0, node.lo(), out),
        Some(NodeKind::Float) => write_float(f64::from_bits(node.lo()), opts.deterministic, out),
        Some(NodeKind::Bytes) => write_bytes(2, tape.raw_bytes(node).unwrap_or(&[]), out),
        Some(NodeKind::String) if (node.flags() & node_flags::NEEDS_DECODE) != 0 => {
            scratch.clear();
            let _ = tape.decode_string(node, scratch);
            write_bytes(3, scratch, out);
        }
        Some(NodeKind::String | NodeKind::Text | NodeKind::Attr) => {
            write_bytes(3, tape.raw_bytes(node).unwrap_or(&[]), out)
        }
        Some(NodeKind::Number) => {
            if let (Some(sp), Some(f)) = (raw_bi, facts)
                && let Some(mag) = f.resolve_span(sp, tape.src())
                && mag.len() <= 8
            {
                let mut be = [0u8; 8];
                be[8 - mag.len()..].copy_from_slice(mag);
                write_head(1, u64::from_be_bytes(be), out);
                return Ok(());
            }
            let raw = tape.raw_bytes(node).unwrap_or(b"0");
            let Ok(s) = core::str::from_utf8(raw) else {
                out.push(0xF6);
                return Ok(());
            };
            if let Ok(v) = s.parse::<i128>() {
                write_i128(v, opts.deterministic, out);
            } else if let Ok(v) = s.parse::<f64>() {
                write_float(v, opts.deterministic, out);
            } else {
                write_bytes(3, raw, out);
            }
        }
        Some(NodeKind::Date32) => {
            scratch.clear();
            write_date32_bytes(node.lo() as i32, scratch);
            write_bytes(3, scratch, out);
        }
        Some(NodeKind::Timestamp64) => {
            let (ticks, unit) = (node.lo() as i64, (node.n() >> 16) & 3);
            if inner == Some(1) {
                out.push(0xC1);
                let tps = [1i128, 1_000, 1_000_000, 1_000_000_000][unit as usize];
                let t = i128::from(ticks);
                if t % tps == 0
                    && let Ok(si) = i64::try_from(t / tps)
                {
                    write_i64(si, out);
                } else {
                    write_float((t as f64) / (tps as f64), opts.deterministic, out);
                }
            } else {
                out.push(0xC0);
                scratch.clear();
                write_ts_rfc3339(ticks, unit, scratch);
                write_bytes(3, scratch, out);
            }
        }
        Some(NodeKind::Decimal64) => {
            out.extend_from_slice(&[0xC4, 0x82]);
            write_i64(-i64::from(((node.n() >> 8) & 0xFF) as i8), out);
            write_i64(node.lo() as i64, out);
        }
        Some(NodeKind::Array) => {
            let kids = collect_children(tape, idx, node.n());
            write_head(4, kids.len() as u64, out);
            for c in kids {
                encode_node(tape, facts, c, opts, depth + 1, out, scratch)?;
            }
        }
        Some(NodeKind::Object) => {
            let kids = collect_children(tape, idx, node.n());
            write_head(5, (kids.len() / 2) as u64, out);
            if opts.deterministic && kids.len() >= 2 {
                let mut enc = Vec::with_capacity(kids.len() / 2);
                for pair in kids.chunks_exact(2) {
                    let (mut kb, mut vb) = (Vec::new(), Vec::new());
                    encode_node(tape, facts, pair[0], opts, depth + 1, &mut kb, scratch)?;
                    encode_node(tape, facts, pair[1], opts, depth + 1, &mut vb, scratch)?;
                    enc.push((kb, vb));
                }
                finish_sorted_map(enc, opts, out)?;
            } else {
                for &c in &kids[..kids.len() & !1] {
                    encode_node(tape, facts, c, opts, depth + 1, out, scratch)?;
                }
            }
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
        ScalarValue::Bool(b) => out.push(0xF4 + u8::from(*b)),
        ScalarValue::Int32(v) => write_i64(i64::from(*v), out),
        ScalarValue::Int64(v) => write_i64(*v, out),
        ScalarValue::UInt64(v) => write_head(0, *v, out),
        ScalarValue::Int128(v) => write_i128(*v, opts.deterministic, out),
        ScalarValue::Decimal128 { value, scale, .. } => {
            out.extend_from_slice(&[0xC4, 0x82]);
            write_i64(-i64::from(*scale), out);
            write_i128(*value, opts.deterministic, out);
        }
        ScalarValue::Date32(d) => {
            let mut b = Vec::new();
            write_date32_bytes(*d, &mut b);
            write_bytes(3, &b, out);
        }
        ScalarValue::Timestamp64 { ticks, unit, .. } => {
            out.push(0xC0);
            let mut b = Vec::new();
            crate::model::write::write_timestamp64_bytes(*ticks, *unit, 1, &mut b);
            write_bytes(3, &b, out);
        }
        ScalarValue::Float64(v) => write_float(*v, opts.deterministic, out),
        ScalarValue::Utf8(s) => write_bytes(3, s.as_bytes(), out),
        ScalarValue::Binary(b) | ScalarValue::Variant(b) => write_bytes(2, b, out),
        ScalarValue::List(xs) => {
            write_head(4, xs.len() as u64, out);
            for x in xs {
                encode_scalar(x, opts, depth + 1, out)?;
            }
        }
        ScalarValue::Struct(fs) => {
            write_head(5, fs.len() as u64, out);
            if opts.deterministic && !fs.is_empty() {
                let mut enc = Vec::with_capacity(fs.len());
                for (k, v) in fs {
                    let (mut kb, mut vb) = (Vec::new(), Vec::new());
                    write_bytes(3, k.as_bytes(), &mut kb);
                    encode_scalar(v, opts, depth + 1, &mut vb)?;
                    enc.push((kb, vb));
                }
                finish_sorted_map(enc, opts, out)?;
            } else {
                for (k, v) in fs {
                    write_bytes(3, k.as_bytes(), out);
                    encode_scalar(v, opts, depth + 1, out)?;
                }
            }
        }
    }
    Ok(())
}

fn cbor_err_to_write(e: CborError) -> WriteError {
    match e {
        CborError::Io(io) => WriteError::from(io),
        CborError::DuplicateCanonicalKey => WriteError::UnsupportedValue("duplicate CBOR key"),
        CborError::DepthExceeded(_) => WriteError::UnsupportedValue("CBOR depth exceeded"),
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
        encode_node(
            tape,
            facts,
            0,
            self.opts,
            0,
            &mut self.buf,
            &mut self.scratch,
        )
        .map_err(cbor_err_to_write)?;
        self.flush_buf(out, dropped)
    }

    #[cfg(feature = "__columnar")]
    fn write_scalar(
        &mut self,
        value: &ScalarValue,
        out: &mut dyn ByteWrite,
    ) -> Result<WriteReport, WriteError> {
        self.buf.clear();
        encode_scalar(value, self.opts, 0, &mut self.buf).map_err(cbor_err_to_write)?;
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
