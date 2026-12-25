//! RFC 8949 CBOR streaming writer (`FormatWriter`, deterministic §4.2.1 & non-deterministic).

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::host::ByteWrite;
use crate::model::facts::{FactKind, FactMask, TreeFacts};
use crate::model::format::FormatId;
use crate::model::write::{
    FormatWriter, WriteError, WriteOptions, WriteReport, collect_markup_element, find_first_elem,
    present_facts_fast, write_date32_bytes,
};
use crate::model::{NodeKind, TreeTape, node_flags};

#[cfg(feature = "__columnar")]
use crate::model::columnar::ScalarValue;
#[cfg(feature = "__columnar")]
use crate::model::columnar::parse_num::{parse_f64_fast, parse_i64_fast};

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
        let c = CborWriteOptions {
            deterministic: opts.sort_keys,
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

/// Serializes `tape` (and optional `facts`) into an owned CBOR byte buffer.
pub fn to_bytes(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    det: bool,
) -> Result<Vec<u8>, CborError> {
    to_bytes_with_options(
        tape,
        facts,
        CborWriteOptions {
            deterministic: det,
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
pub(super) fn write_head(mt: u8, arg: u64, out: &mut Vec<u8>) {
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

#[inline(always)]
pub(super) fn write_i64(v: i64, out: &mut Vec<u8>) {
    let arg = if v >= 0 {
        v as u64
    } else {
        (-1i64).wrapping_sub(v) as u64
    };
    write_head(u8::from(v < 0), arg, out);
}

#[inline]
pub(super) fn write_i128(v: i128, det: bool, out: &mut Vec<u8>) {
    let (neg, mag) = if v >= 0 {
        (false, v as u128)
    } else {
        (true, (-1i128 - v) as u128)
    };
    match u64::try_from(mag) {
        Ok(u) => write_head(u8::from(neg), u, out),
        Err(_) => write_bignum(neg, &mag.to_be_bytes(), det, out),
    }
}

#[inline(always)]
pub(super) fn patch_head(mt: u8, n: u64, hp: usize, out: &mut Vec<u8>) {
    if n < 24 {
        out[hp] = (mt << 5) | n as u8;
    } else {
        let mut h = Vec::with_capacity(9);
        write_head(mt, n, &mut h);
        out.splice(hp..=hp, h);
    }
}

#[inline(always)]
pub(super) fn write_bytes(mt: u8, bytes: &[u8], out: &mut Vec<u8>) {
    write_head(mt, bytes.len() as u64, out);
    out.extend_from_slice(bytes);
}

#[inline]
pub(super) fn write_num_raw(raw: &[u8], fl: u16, det: bool, out: &mut Vec<u8>) {
    #[cfg(feature = "__columnar")]
    if (fl & node_flags::INT_FAST) != 0
        && let Some(v) = parse_i64_fast(raw)
    {
        return write_i64(v, out);
    } else if (fl & node_flags::HAS_FRAC_OR_EXP) != 0
        && let Some(v) = parse_f64_fast(raw)
    {
        return write_float(v, det, out);
    }
    let Ok(s) = core::str::from_utf8(raw) else {
        return out.push(0xF6);
    };
    if (fl & node_flags::HAS_FRAC_OR_EXP) == 0
        && let Ok(v) = s.parse::<i128>()
    {
        write_i128(v, det, out);
    } else if let Ok(v) = s.parse::<f64>() {
        write_float(v, det, out);
    } else {
        write_bytes(3, raw, out);
    }
}

#[inline(always)]
pub(super) fn write_float(val: f64, det: bool, out: &mut Vec<u8>) {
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

#[inline]
pub(super) fn write_typed(p: u64, m: u32, k: NodeKind, d: bool, o: &mut Vec<u8>, s: &mut Vec<u8>) {
    match k {
        NodeKind::Int => write_i64(p as i64, o),
        NodeKind::Uint => write_head(0, p, o),
        NodeKind::Float => write_float(f64::from_bits(p), d, o),
        NodeKind::False | NodeKind::True => o.push(0xF4 + u8::from(k == NodeKind::True)),
        NodeKind::Date32 => {
            s.clear();
            write_date32_bytes(p as i32, s);
            write_bytes(3, s, o);
        }
        NodeKind::Timestamp64 => {
            o.push(0xC0);
            s.clear();
            let u = ((m >> 16) & 3) as u8;
            crate::model::write::write_timestamp64_raw_bytes(p as i64, u, 1, s);
            write_bytes(3, s, o);
        }
        NodeKind::Decimal64 => {
            o.extend_from_slice(&[0xC4, 0x82]);
            write_i64(-i64::from((m >> 8) as i8), o);
            write_i64(p as i64, o);
        }
        _ => o.push(0xF6),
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
            let mut push = |c: usize, hl: usize, a: u64| -> Option<usize> {
                let n = usize::try_from(a).ok()?;
                mag.extend_from_slice(raw.get(c + hl..c + hl + n)?);
                Some(c + hl + n)
            };
            if bai != 31 {
                push(cur, bhlen, barg)?;
            } else {
                cur += 1;
                while *raw.get(cur)? != 0xFF {
                    let (2, ai, arg, hl) = read_head(raw, cur).ok()? else {
                        return None;
                    };
                    cur = (ai != 31).then(|| push(cur, hl, arg)).flatten()?;
                }
            }
            write_bignum(marg == 3, &mag, true, &mut tmp);
        }
        _ => return None,
    }
    out.extend_from_slice(&tmp);
    Some(())
}

pub(super) fn finish_map(
    mut enc: Vec<(Vec<u8>, Vec<u8>)>,
    opts: CborWriteOptions,
    out: &mut Vec<u8>,
) -> Result<(), CborError> {
    write_head(5, enc.len() as u64, out);
    if opts.deterministic {
        if opts.legacy_length_first_keys {
            enc.sort_by(|a, b| a.0.len().cmp(&b.0.len()).then_with(|| a.0.cmp(&b.0)));
        } else {
            enc.sort_by(|a, b| a.0.cmp(&b.0));
        }
        if enc.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err(CborError::DuplicateCanonicalKey);
        }
    }
    for (kb, vb) in enc {
        out.extend_from_slice(&kb);
        out.extend_from_slice(&vb);
    }
    Ok(())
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
    let (mut inner, mut raw_bi) = (None, None);
    if let Some(f) = facts {
        let (mut tags, mut raw_dec) = (Vec::new(), None);
        for e in f.facts_for(idx as u32) {
            match e.kind {
                FactKind::CborTag(t) => tags.push(t),
                FactKind::RawBigInt(sp) => raw_bi = Some(sp),
                FactKind::RawDecimal(sp) => raw_dec = Some(sp),
                _ => {}
            }
        }
        inner = tags.last().copied();
        let trim = matches!((inner, node.kind()), (Some(2 | 3), _) if raw_bi.is_some())
            || matches!((inner, node.kind()), (Some(4), _) if raw_dec.is_some())
            || matches!(
                (inner, node.kind()),
                (Some(0 | 1), Some(NodeKind::Timestamp64))
            );
        for &t in &tags[..tags.len() - usize::from(trim)] {
            write_head(6, t, out);
        }
        if let (Some(t @ (2 | 3)), Some(sp)) = (inner, raw_bi)
            && let Some(mag) = f.resolve_span(sp, tape.src())
        {
            write_bignum(t == 3, mag, opts.deterministic, out);
            return Ok(());
        }
        if let (Some(4), Some(sp)) = (inner, raw_dec)
            && let Some(raw) = f.resolve_span(sp, tape.src())
        {
            if !opts.deterministic {
                out.push(0xC4);
                out.extend_from_slice(raw);
                return Ok(());
            } else if node.kind() != Some(NodeKind::Decimal64)
                && reencode_tag4_det(raw, out).is_some()
            {
                return Ok(());
            }
        }
    }
    let fl = node.flags();
    match node.kind() {
        Some(NodeKind::String | NodeKind::Text | NodeKind::Attr) => {
            if (fl & node_flags::NEEDS_DECODE) != 0 {
                scratch.clear();
                let _ = tape.decode_string(node, scratch);
                write_bytes(3, scratch, out);
            } else {
                write_bytes(3, tape.raw_bytes(node).unwrap_or(&[]), out);
            }
        }
        Some(NodeKind::Number) => {
            let raw = tape.raw_bytes(node).unwrap_or(b"0");
            if let (Some(sp), Some(f)) = (raw_bi, facts)
                && let Some(mag) = f.resolve_span(sp, tape.src())
                && mag.len() <= 8
            {
                let mut be = [0u8; 8];
                be[8 - mag.len()..].copy_from_slice(mag);
                write_head(1, u64::from_be_bytes(be), out);
            } else {
                write_num_raw(raw, fl, opts.deterministic, out);
            }
        }
        Some(NodeKind::Object) => {
            let end = (idx + node.n() as usize).min(tape.nodes().len());
            let (mut cur, mut pairs, hp, mut enc) = (idx + 1, 0u64, out.len(), Vec::new());
            if !opts.deterministic {
                out.push(0);
            }
            while cur < end {
                let vi = tape.next_sibling(cur);
                if vi >= end {
                    break;
                }
                if opts.deterministic {
                    let (mut kb, mut vb) = (Vec::new(), Vec::new());
                    encode_node(tape, facts, cur, opts, depth + 1, &mut kb, scratch)?;
                    encode_node(tape, facts, vi, opts, depth + 1, &mut vb, scratch)?;
                    enc.push((kb, vb));
                } else {
                    encode_node(tape, facts, cur, opts, depth + 1, out, scratch)?;
                    encode_node(tape, facts, vi, opts, depth + 1, out, scratch)?;
                    pairs += 1;
                }
                cur = tape.next_sibling(vi);
            }
            if opts.deterministic {
                finish_map(enc, opts, out)?;
            } else {
                patch_head(5, pairs, hp, out);
            }
        }
        Some(NodeKind::Array) => {
            let end = (idx + node.n() as usize).min(tape.nodes().len());
            write_head(
                4,
                u64::from(tape.container_len(idx as u32).unwrap_or(0)),
                out,
            );
            let mut cur = idx + 1;
            while cur < end {
                encode_node(tape, facts, cur, opts, depth + 1, out, scratch)?;
                cur = tape.next_sibling(cur);
            }
        }
        Some(NodeKind::Bytes) => write_bytes(2, tape.raw_bytes(node).unwrap_or(&[]), out),
        Some(NodeKind::Timestamp64) if inner == Some(1) => {
            let (t, tps) = (
                i128::from(node.lo() as i64),
                10i128.pow(3 * ((node.n() >> 16) & 3)),
            );
            out.push(0xC1);
            if t % tps == 0
                && let Ok(si) = i64::try_from(t / tps)
            {
                write_i64(si, out);
            } else {
                write_float(t as f64 / tps as f64, opts.deterministic, out);
            }
        }
        Some(NodeKind::Document) => match find_first_elem(tape, idx) {
            Some(el) => encode_node(tape, facts, el, opts, depth, out, scratch)?,
            None => out.push(0xF6),
        },
        Some(NodeKind::Element) => {
            let (attrs, children, text) = collect_markup_element(tape, idx, scratch);
            if attrs.is_empty() && children.is_empty() {
                write_bytes(3, &text, out);
            } else {
                let enc_s = |s: &[u8]| {
                    let mut b = Vec::with_capacity(s.len() + 5);
                    write_bytes(3, s, &mut b);
                    b
                };
                let mut pairs = Vec::with_capacity(attrs.len() + 1 + children.len());
                pairs.extend(
                    attrs
                        .into_iter()
                        .map(|(k, v)| (enc_s(k.as_bytes()), enc_s(v))),
                );
                if !text.is_empty() {
                    pairs.push((enc_s(b"#text"), enc_s(&text)));
                }
                for (tag, list) in children {
                    let mut vb = Vec::new();
                    if list.len() != 1 {
                        write_head(4, list.len() as u64, &mut vb);
                    }
                    for el in list {
                        encode_node(tape, facts, el, opts, depth + 1, &mut vb, scratch)?;
                    }
                    pairs.push((enc_s(tag), vb));
                }
                finish_map(pairs, opts, out)?;
            }
        }
        Some(k) => write_typed(node.lo(), node.n(), k, opts.deterministic, out, scratch),
        None => out.push(0xF6),
    }
    Ok(())
}

#[cfg(feature = "__columnar")]
fn encode_scalar(
    val: &ScalarValue,
    opts: CborWriteOptions,
    depth: usize,
    out: &mut Vec<u8>,
    scratch: &mut Vec<u8>,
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
        ScalarValue::Date32(d) => write_typed(*d as u64, 0, NodeKind::Date32, false, out, scratch),
        ScalarValue::Timestamp64 { ticks, unit, .. } => {
            write_typed(
                *ticks as u64,
                (*unit as u32) << 16,
                NodeKind::Timestamp64,
                false,
                out,
                scratch,
            );
        }
        ScalarValue::Float64(v) => write_float(*v, opts.deterministic, out),
        ScalarValue::Utf8(s) => write_bytes(3, s.as_bytes(), out),
        ScalarValue::Binary(b) | ScalarValue::Variant(b) => write_bytes(2, b, out),
        ScalarValue::List(xs) => {
            write_head(4, xs.len() as u64, out);
            for x in xs {
                encode_scalar(x, opts, depth + 1, out, scratch)?;
            }
        }
        ScalarValue::Struct(fs) => {
            if opts.deterministic {
                let mut enc = Vec::with_capacity(fs.len());
                for (k, v) in fs {
                    let (mut kb, mut vb) = (Vec::new(), Vec::new());
                    write_bytes(3, k.as_bytes(), &mut kb);
                    encode_scalar(v, opts, depth + 1, &mut vb, scratch)?;
                    enc.push((kb, vb));
                }
                finish_map(enc, opts, out)?;
            } else {
                write_head(5, fs.len() as u64, out);
                for (k, v) in fs {
                    write_bytes(3, k.as_bytes(), out);
                    encode_scalar(v, opts, depth + 1, out, scratch)?;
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
        let facts = facts.filter(|f| !f.is_empty());
        let dropped = present_facts_fast(tape, facts) - FormatId::Cbor.caps().native_facts;
        let (buf, sc) = (&mut self.buf, &mut self.scratch);
        buf.clear();
        encode_node(tape, facts, 0, self.opts, 0, buf, sc).map_err(cbor_err_to_write)?;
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
            .map_err(cbor_err_to_write)?;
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
