//! Streaming JSON / NDJSON / RFC 7464 writers implementing
//! [`crate::model::write::FormatWriter`] and [`crate::model::write::FormatBatchWriter`] directly
//! over [`crate::host::ByteWrite`] (`no_std + alloc`, zero global state).

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::{self, Write as _};

use crate::host::ByteWrite;
use crate::model::facts::{FactMask, TreeFacts};
use crate::model::format::{FormatId, RecordFraming};
use crate::model::write::{
    FormatWriter, WriteError, WriteOptions, WriteReport, encode_base64_std, format_date32,
    format_decimal128, format_f64_json, present_facts,
};
use crate::model::{NodeKind, NodeRole, TreeTape, node_flags};

#[cfg(feature = "__columnar")]
use crate::model::columnar::{
    LogicalType, ScalarValue, TimeUnit, VariantRef, VectorBatch, decode_variant_framed,
};
#[cfg(feature = "__columnar")]
use crate::model::write::{FormatBatchWriter, format_timestamp64};

const FLUSH_THRESHOLD: usize = 4096;
const MAX_WRITE_DEPTH: usize = 10_000;

const C_NULL: usize = 0;
const C_FALSE: usize = 1;
const C_TRUE: usize = 2;
const C_NUM: usize = 3;
const C_STR: usize = 4;
const C_ARR: usize = 5;
const C_OBJ: usize = 6;
const C_FIELD: usize = 7;

#[derive(Debug, Clone)]
struct ColorPalette([String; 8]);

impl ColorPalette {
    const DEFAULTS: [&'static str; 8] = [
        "1;30", "0;39", "0;39", "0;39", "0;32", "1;39", "1;39", "1;34",
    ];

    fn from_opt(spec: Option<&str>) -> Self {
        let mut slots = core::array::from_fn(|i| String::from(Self::DEFAULTS[i]));
        if let Some(s) = spec {
            for (i, part) in s.split(':').take(8).enumerate() {
                if !part.is_empty() {
                    slots[i] = String::from(part);
                }
            }
        }
        Self(slots)
    }
}

struct BufSink<'a> {
    out: &'a mut dyn ByteWrite,
    buf: Vec<u8>,
    tmp: String,
    written: u64,
    color: Option<&'a ColorPalette>,
    compact: bool,
    indent: u8,
    tab: bool,
    sort_keys: bool,
    ascii: bool,
}

impl<'a> BufSink<'a> {
    fn new(
        out: &'a mut dyn ByteWrite,
        opts: &WriteOptions,
        color: Option<&'a ColorPalette>,
    ) -> Self {
        Self {
            out,
            buf: Vec::with_capacity(FLUSH_THRESHOLD),
            tmp: String::new(),
            written: 0,
            color,
            compact: opts.compact,
            indent: opts.indent,
            tab: opts.tab,
            sort_keys: opts.sort_keys,
            ascii: opts.ascii,
        }
    }

    #[inline]
    fn flush_if_full(&mut self) -> Result<(), WriteError> {
        if self.buf.len() >= FLUSH_THRESHOLD {
            self.flush_buf()?;
        }
        Ok(())
    }

    #[inline]
    fn flush_buf(&mut self) -> Result<(), WriteError> {
        if !self.buf.is_empty() {
            self.out.write_all(&self.buf)?;
            self.written += self.buf.len() as u64;
            self.buf.clear();
        }
        Ok(())
    }

    #[inline]
    fn push_bytes(&mut self, b: &[u8]) -> Result<(), WriteError> {
        self.buf.extend_from_slice(b);
        self.flush_if_full()
    }

    #[inline]
    fn push_byte(&mut self, b: u8) -> Result<(), WriteError> {
        self.buf.push(b);
        self.flush_if_full()
    }

    fn push_indent(&mut self, depth: usize) -> Result<(), WriteError> {
        if self.compact {
            return Ok(());
        }
        self.buf.push(b'\n');
        if self.tab {
            self.buf.resize(self.buf.len() + depth, b'\t');
        } else {
            self.buf.resize(
                self.buf.len() + depth.saturating_mul(usize::from(self.indent)),
                b' ',
            );
        }
        self.flush_if_full()
    }

    fn push_colored(&mut self, slot: usize, s: &[u8]) -> Result<(), WriteError> {
        if let Some(pal) = self.color {
            self.buf.extend_from_slice(b"\x1b[");
            self.buf.extend_from_slice(pal.0[slot].as_bytes());
            self.buf.push(b'm');
            self.buf.extend_from_slice(s);
            self.buf.extend_from_slice(b"\x1b[0m");
        } else {
            self.buf.extend_from_slice(s);
        }
        self.flush_if_full()
    }

    fn push_display(&mut self, slot: usize, val: impl fmt::Display) -> Result<(), WriteError> {
        self.tmp.clear();
        let _ = write!(self.tmp, "{val}");
        let s = core::mem::take(&mut self.tmp);
        let res = self.push_colored(slot, s.as_bytes());
        self.tmp = s;
        res
    }

    fn push_json_str(&mut self, s: &[u8], slot: usize) -> Result<(), WriteError> {
        if let Some(pal) = self.color {
            self.buf.extend_from_slice(b"\x1b[");
            self.buf.extend_from_slice(pal.0[slot].as_bytes());
            self.buf.push(b'm');
            write_json_escaped_str(s, self.ascii, &mut self.buf);
            self.buf.extend_from_slice(b"\x1b[0m");
        } else {
            write_json_escaped_str(s, self.ascii, &mut self.buf);
        }
        self.flush_if_full()
    }

    fn push_f64(&mut self, f: f64) -> Result<(), WriteError> {
        if !f.is_finite() {
            return self.push_colored(C_NULL, b"null");
        }
        self.tmp.clear();
        format_f64_json(f, &mut self.tmp);
        let s = core::mem::take(&mut self.tmp);
        let res = self.push_colored(C_NUM, s.as_bytes());
        self.tmp = s;
        res
    }

    #[inline]
    fn colon(&self) -> &'static [u8] {
        if self.compact { b":" } else { b": " }
    }
}

/// Writes UTF-8 bytes `s` as a double-quoted RFC 8259 JSON string into `out`.
pub fn write_json_escaped_str(s: &[u8], ascii: bool, out: &mut Vec<u8>) {
    out.push(b'"');
    if let Ok(valid) = core::str::from_utf8(s) {
        let b = valid.as_bytes();
        let (mut start, mut i) = (0usize, 0usize);
        while i < b.len() {
            let c = b[i];
            if (0x20..0x7f).contains(&c) && c != b'"' && c != b'\\' {
                i += 1;
                continue;
            }
            if c >= 0x80 && !ascii {
                i += valid[i..].chars().next().map_or(1, char::len_utf8);
                continue;
            }
            if start < i {
                out.extend_from_slice(&b[start..i]);
            }
            if c >= 0x80 {
                let ch = valid[i..].chars().next().unwrap_or('\u{FFFD}');
                let mut u16s = [0u16; 2];
                for unit in ch.encode_utf16(&mut u16s) {
                    write_hex4(*unit, out);
                }
                i += ch.len_utf8();
            } else {
                write_ctrl_escape(c, out);
                i += 1;
            }
            start = i;
        }
        if start < b.len() {
            out.extend_from_slice(&b[start..]);
        }
    } else {
        for &c in s {
            if (0x20..0x7f).contains(&c) && c != b'"' && c != b'\\' {
                out.push(c);
            } else if c < 0x80 {
                write_ctrl_escape(c, out);
            } else {
                write_hex4(u16::from(c), out);
            }
        }
    }
    out.push(b'"');
}

#[inline]
fn write_ctrl_escape(c: u8, out: &mut Vec<u8>) {
    match c {
        b'"' => out.extend_from_slice(b"\\\""),
        b'\\' => out.extend_from_slice(b"\\\\"),
        0x08 => out.extend_from_slice(b"\\b"),
        0x0c => out.extend_from_slice(b"\\f"),
        b'\n' => out.extend_from_slice(b"\\n"),
        b'\r' => out.extend_from_slice(b"\\r"),
        b'\t' => out.extend_from_slice(b"\\t"),
        _ => write_hex4(u16::from(c), out),
    }
}

#[inline]
fn write_hex4(v: u16, out: &mut Vec<u8>) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.extend_from_slice(&[
        b'\\',
        b'u',
        HEX[((v >> 12) & 0xF) as usize],
        HEX[((v >> 8) & 0xF) as usize],
        HEX[((v >> 4) & 0xF) as usize],
        HEX[(v & 0xF) as usize],
    ]);
}

fn write_tape_node(
    tape: &TreeTape<'_>,
    idx: usize,
    depth: usize,
    sink: &mut BufSink<'_>,
    scratch: &mut Vec<u8>,
) -> Result<(), WriteError> {
    if depth > MAX_WRITE_DEPTH {
        return Err(WriteError::UnsupportedValue(
            "JSON nesting depth limit exceeded",
        ));
    }
    let Some(&node) = tape.nodes().get(idx) else {
        return sink.push_colored(C_NULL, b"null");
    };
    match node.kind() {
        Some(NodeKind::Null) => sink.push_colored(C_NULL, b"null"),
        Some(NodeKind::False) => sink.push_colored(C_FALSE, b"false"),
        Some(NodeKind::True) => sink.push_colored(C_TRUE, b"true"),
        Some(NodeKind::Int) => sink.push_display(C_NUM, node.lo() as i64),
        Some(NodeKind::Uint) => sink.push_display(C_NUM, node.lo()),
        Some(NodeKind::Float) => sink.push_f64(f64::from_bits(node.lo())),
        Some(NodeKind::Date32) => {
            let mut s = String::new();
            format_date32(node.lo() as i32, &mut s);
            sink.push_json_str(s.as_bytes(), C_STR)
        }
        #[cfg(feature = "__columnar")]
        Some(NodeKind::Timestamp64) => {
            let unit = match (node.n() >> 16) & 3 {
                0 => TimeUnit::Second,
                1 => TimeUnit::Millisecond,
                2 => TimeUnit::Microsecond,
                _ => TimeUnit::Nanosecond,
            };
            let mut s = String::new();
            format_timestamp64(node.lo() as i64, unit, (node.n() & 0xFFFF) as u16, &mut s);
            sink.push_json_str(s.as_bytes(), C_STR)
        }
        Some(NodeKind::Decimal64) => {
            let mut s = String::new();
            format_decimal128(
                i128::from(node.lo() as i64),
                ((node.n() >> 8) & 0xFF) as i8,
                &mut s,
            );
            sink.push_colored(C_NUM, s.as_bytes())
        }
        Some(NodeKind::Number) => sink.push_colored(C_NUM, tape.raw_bytes(node).unwrap_or(b"0")),
        Some(NodeKind::Bytes) => {
            let mut s = String::new();
            encode_base64_std(tape.raw_bytes(node).unwrap_or(&[]), &mut s);
            sink.push_json_str(s.as_bytes(), C_STR)
        }
        Some(NodeKind::String) => {
            if (node.flags() & node_flags::NEEDS_DECODE) == 0 {
                sink.push_json_str(tape.raw_bytes(node).unwrap_or(&[]), C_STR)
            } else {
                scratch.clear();
                let _ = tape.decode_string(node, scratch);
                sink.push_json_str(scratch, C_STR)
            }
        }
        Some(NodeKind::Text) => sink.push_json_str(tape.raw_bytes(node).unwrap_or(&[]), C_STR),
        Some(NodeKind::Array) => {
            let end = idx
                .saturating_add(node.n() as usize)
                .min(tape.nodes().len());
            if idx + 1 >= end {
                return sink.push_colored(C_ARR, b"[]");
            }
            sink.push_colored(C_ARR, b"[")?;
            let (mut ci, mut first) = (idx + 1, true);
            while ci < end {
                if !first {
                    sink.push_colored(C_ARR, b",")?;
                }
                first = false;
                sink.push_indent(depth + 1)?;
                write_tape_node(tape, ci, depth + 1, sink, scratch)?;
                ci = tape.next_sibling(ci);
            }
            sink.push_indent(depth)?;
            sink.push_colored(C_ARR, b"]")
        }
        Some(NodeKind::Object) => {
            let end = idx
                .saturating_add(node.n() as usize)
                .min(tape.nodes().len());
            if idx + 1 >= end {
                return sink.push_colored(C_OBJ, b"{}");
            }
            let mut pairs: Vec<(Vec<u8>, usize)> = Vec::new();
            let mut ki = idx + 1;
            while ki < end {
                let kn = tape.nodes()[ki];
                let kb = if (kn.flags() & node_flags::NEEDS_DECODE) == 0 {
                    tape.raw_bytes(kn).unwrap_or(&[]).to_vec()
                } else {
                    scratch.clear();
                    let _ = tape.decode_string(kn, scratch);
                    scratch.clone()
                };
                let vi = tape.next_sibling(ki);
                if vi >= end {
                    break;
                }
                if let Some(pos) = pairs.iter().position(|(k, _)| k == &kb) {
                    pairs[pos].1 = vi;
                } else {
                    pairs.push((kb, vi));
                }
                ki = tape.next_sibling(vi);
            }
            if sink.sort_keys {
                pairs.sort_by(|a, b| a.0.cmp(&b.0));
            }
            let colon = sink.colon();
            sink.push_colored(C_OBJ, b"{")?;
            for (i, (k, vi)) in pairs.into_iter().enumerate() {
                if i > 0 {
                    sink.push_colored(C_OBJ, b",")?;
                }
                sink.push_indent(depth + 1)?;
                sink.push_json_str(&k, C_FIELD)?;
                sink.push_colored(C_OBJ, colon)?;
                write_tape_node(tape, vi, depth + 1, sink, scratch)?;
            }
            sink.push_indent(depth)?;
            sink.push_colored(C_OBJ, b"}")
        }
        Some(NodeKind::Document) => {
            let end = idx
                .saturating_add(node.n() as usize)
                .min(tape.nodes().len());
            let mut ci = idx + 1;
            while ci < end {
                if tape.nodes()[ci].kind() == Some(NodeKind::Element) {
                    return write_markup_element_json(tape, ci, depth, sink, scratch);
                }
                ci = tape.next_sibling(ci);
            }
            sink.push_colored(C_NULL, b"null")
        }
        Some(NodeKind::Element) => write_markup_element_json(tape, idx, depth, sink, scratch),
        _ => sink.push_colored(C_NULL, b"null"),
    }
}

fn write_markup_element_json(
    tape: &TreeTape<'_>,
    idx: usize,
    depth: usize,
    sink: &mut BufSink<'_>,
    scratch: &mut Vec<u8>,
) -> Result<(), WriteError> {
    if depth > MAX_WRITE_DEPTH {
        return Err(WriteError::UnsupportedValue(
            "JSON nesting depth limit exceeded",
        ));
    }
    let nodes = tape.nodes();
    let end = idx.saturating_add(nodes[idx].n() as usize).min(nodes.len());
    let (mut attrs, mut grouped, mut text) = (
        Vec::new(),
        Vec::<(String, Vec<usize>)>::new(),
        String::new(),
    );
    let mut cur = idx + 2;
    while cur < end {
        let n = nodes[cur];
        match n.kind() {
            Some(NodeKind::String)
                if n.role() == Some(NodeRole::Key)
                    && cur + 1 < end
                    && nodes[cur + 1].kind() == Some(NodeKind::Attr) =>
            {
                let k = alloc::format!("@{}", tape.decode_string_lossy(n, scratch));
                let v = tape
                    .raw_bytes(nodes[cur + 1])
                    .map(|b| String::from_utf8_lossy(b).into_owned())
                    .unwrap_or_default();
                attrs.push((k, v));
                cur += 2;
            }
            Some(NodeKind::Element) => {
                let tag = nodes
                    .get(cur + 1)
                    .and_then(|tn| tape.raw_bytes(*tn))
                    .map(|b| String::from_utf8_lossy(b).into_owned())
                    .unwrap_or_default();
                if let Some((_, list)) = grouped.iter_mut().find(|(t, _)| *t == tag) {
                    list.push(cur);
                } else {
                    grouped.push((tag, alloc::vec![cur]));
                }
                cur = tape.next_sibling(cur);
            }
            Some(NodeKind::Text) if !n.is_ws_only() => {
                if let Some(b) = tape.raw_bytes(n) {
                    text.push_str(&String::from_utf8_lossy(b));
                }
                cur += 1;
            }
            _ => cur = tape.next_sibling(cur),
        }
    }
    if attrs.is_empty() && grouped.is_empty() {
        return sink.push_json_str(text.as_bytes(), C_STR);
    }
    let colon = sink.colon();
    sink.push_colored(C_OBJ, b"{")?;
    let mut first = true;
    for (k, v) in &attrs {
        if !first {
            sink.push_colored(C_OBJ, b",")?;
        }
        first = false;
        sink.push_indent(depth + 1)?;
        sink.push_json_str(k.as_bytes(), C_FIELD)?;
        sink.push_colored(C_OBJ, colon)?;
        sink.push_json_str(v.as_bytes(), C_STR)?;
    }
    if !text.is_empty() {
        if !first {
            sink.push_colored(C_OBJ, b",")?;
        }
        first = false;
        sink.push_indent(depth + 1)?;
        sink.push_json_str(b"#text", C_FIELD)?;
        sink.push_colored(C_OBJ, colon)?;
        sink.push_json_str(text.as_bytes(), C_STR)?;
    }
    if sink.sort_keys {
        grouped.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
    }
    for (tag, list) in &grouped {
        if !first {
            sink.push_colored(C_OBJ, b",")?;
        }
        first = false;
        sink.push_indent(depth + 1)?;
        sink.push_json_str(tag.as_bytes(), C_FIELD)?;
        sink.push_colored(C_OBJ, colon)?;
        if list.len() == 1 {
            write_markup_element_json(tape, list[0], depth + 1, sink, scratch)?;
        } else {
            sink.push_colored(C_ARR, b"[")?;
            for (i, &cidx) in list.iter().enumerate() {
                if i > 0 {
                    sink.push_colored(C_ARR, b",")?;
                }
                sink.push_indent(depth + 2)?;
                write_markup_element_json(tape, cidx, depth + 2, sink, scratch)?;
            }
            sink.push_indent(depth + 1)?;
            sink.push_colored(C_ARR, b"]")?;
        }
    }
    sink.push_indent(depth)?;
    sink.push_colored(C_OBJ, b"}")
}

#[cfg(feature = "__columnar")]
fn write_scalar_inner(
    val: &ScalarValue,
    depth: usize,
    sink: &mut BufSink<'_>,
) -> Result<(), WriteError> {
    if depth > MAX_WRITE_DEPTH {
        return Err(WriteError::UnsupportedValue(
            "JSON nesting depth limit exceeded",
        ));
    }
    match val {
        ScalarValue::Null | ScalarValue::Absent => sink.push_colored(C_NULL, b"null"),
        ScalarValue::Bool(false) => sink.push_colored(C_FALSE, b"false"),
        ScalarValue::Bool(true) => sink.push_colored(C_TRUE, b"true"),
        ScalarValue::Int32(v) => sink.push_display(C_NUM, v),
        ScalarValue::Int64(v) => sink.push_display(C_NUM, v),
        ScalarValue::UInt64(v) => sink.push_display(C_NUM, v),
        ScalarValue::Int128(v) => sink.push_display(C_NUM, v),
        ScalarValue::Decimal128 { value, scale, .. } => {
            let mut s = String::new();
            format_decimal128(*value, *scale, &mut s);
            sink.push_colored(C_NUM, s.as_bytes())
        }
        ScalarValue::Date32(d) => {
            let mut s = String::new();
            format_date32(*d, &mut s);
            sink.push_json_str(s.as_bytes(), C_STR)
        }
        ScalarValue::Timestamp64 { ticks, tz_id, unit } => {
            let mut s = String::new();
            format_timestamp64(*ticks, *unit, *tz_id, &mut s);
            sink.push_json_str(s.as_bytes(), C_STR)
        }
        ScalarValue::Float64(f) => sink.push_f64(*f),
        ScalarValue::Utf8(s) => sink.push_json_str(s.as_bytes(), C_STR),
        ScalarValue::Binary(b) => {
            let mut s = String::new();
            encode_base64_std(b, &mut s);
            sink.push_json_str(s.as_bytes(), C_STR)
        }
        ScalarValue::Variant(raw) => {
            if let Some((meta, val_bytes)) = decode_variant_framed(raw)
                && let Some(vref) = VariantRef::decode(meta, val_bytes)
            {
                let sc = vref.to_scalar(val_bytes, true);
                write_scalar_inner(&sc, depth, sink)
            } else {
                sink.push_colored(C_NULL, b"null")
            }
        }
        ScalarValue::List(items) => {
            if items.is_empty() {
                return sink.push_colored(C_ARR, b"[]");
            }
            sink.push_colored(C_ARR, b"[")?;
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    sink.push_colored(C_ARR, b",")?;
                }
                sink.push_indent(depth + 1)?;
                write_scalar_inner(item, depth + 1, sink)?;
            }
            sink.push_indent(depth)?;
            sink.push_colored(C_ARR, b"]")
        }
        ScalarValue::Struct(fields) => {
            if fields.is_empty() {
                return sink.push_colored(C_OBJ, b"{}");
            }
            let colon = sink.colon();
            let mut order: Vec<usize> = (0..fields.len()).collect();
            if sink.sort_keys {
                order.sort_by(|&a, &b| fields[a].0.as_bytes().cmp(fields[b].0.as_bytes()));
            }
            sink.push_colored(C_OBJ, b"{")?;
            for (i, idx) in order.into_iter().enumerate() {
                if i > 0 {
                    sink.push_colored(C_OBJ, b",")?;
                }
                sink.push_indent(depth + 1)?;
                sink.push_json_str(fields[idx].0.as_bytes(), C_FIELD)?;
                sink.push_colored(C_OBJ, colon)?;
                write_scalar_inner(&fields[idx].1, depth + 1, sink)?;
            }
            sink.push_indent(depth)?;
            sink.push_colored(C_OBJ, b"}")
        }
    }
}

fn validate_json_opts(format: FormatId, opts: &mut WriteOptions) -> Result<(), WriteError> {
    if !matches!(
        format,
        FormatId::Json | FormatId::Ndjson | FormatId::Rfc7464
    ) {
        return Err(WriteError::BadOption(
            "JSON writer supports only json, ndjson, or json-seq",
        ));
    }
    if opts.indent > 7 {
        return Err(WriteError::BadOption("indent must be between 0 and 7"));
    }
    if matches!(format, FormatId::Ndjson | FormatId::Rfc7464) {
        if opts.tab {
            return Err(WriteError::BadOption(
                "--tab is not supported with ndjson/json-seq",
            ));
        }
        opts.compact = true;
    }
    if opts.nul_terminated || opts.join_output {
        opts.raw_output = true;
    }
    Ok(())
}

fn write_record_prefix(
    fmt: FormatId,
    opts: &WriteOptions,
    sink: &mut BufSink<'_>,
) -> Result<(), WriteError> {
    if fmt == FormatId::Rfc7464 || opts.framing == Some(RecordFraming::RecordSeparator) {
        sink.push_byte(0x1E)?;
    }
    Ok(())
}

fn write_record_suffix(opts: &WriteOptions, sink: &mut BufSink<'_>) -> Result<(), WriteError> {
    if opts.nul_terminated {
        sink.push_byte(0)?;
    } else if !opts.join_output {
        sink.push_byte(b'\n')?;
    }
    sink.flush_buf()
}

/// Streaming JSON / NDJSON / RFC 7464 document writer implementing [`FormatWriter`].
#[derive(Debug, Clone)]
pub struct JsonWriter {
    format: FormatId,
    opts: WriteOptions,
    palette: Option<ColorPalette>,
    bytes_written: u64,
}

impl JsonWriter {
    /// Creates a new [`JsonWriter`] targeting `format` (`Json`, `Ndjson`, or `Rfc7464`).
    pub fn new(format: FormatId, mut opts: WriteOptions) -> Result<Self, WriteError> {
        validate_json_opts(format, &mut opts)?;
        let palette = opts
            .color
            .then(|| ColorPalette::from_opt(opts.jq_colors.as_deref()));
        Ok(Self {
            format,
            opts,
            palette,
            bytes_written: 0,
        })
    }
}

impl FormatWriter for JsonWriter {
    #[inline]
    fn format(&self) -> FormatId {
        self.format
    }

    fn write_tree(
        &mut self,
        tape: &TreeTape<'_>,
        facts: Option<&TreeFacts>,
        out: &mut dyn ByteWrite,
    ) -> Result<WriteReport, WriteError> {
        let mut sink = BufSink::new(out, &self.opts, self.palette.as_ref());
        let mut scratch = Vec::new();
        write_record_prefix(self.format, &self.opts, &mut sink)?;
        if self.opts.raw_output
            && tape
                .nodes()
                .first()
                .is_some_and(|n| n.kind() == Some(NodeKind::String))
        {
            let node = tape.nodes()[0];
            let raw = if (node.flags() & node_flags::NEEDS_DECODE) == 0 {
                tape.raw_bytes(node).unwrap_or(&[])
            } else {
                let _ = tape.decode_string(node, &mut scratch);
                scratch.as_slice()
            };
            if self.opts.nul_terminated && raw.contains(&0) {
                return Err(WriteError::UnsupportedValue(
                    "cannot write string containing NUL byte with --raw-output0",
                ));
            }
            sink.push_bytes(raw)?;
        } else {
            write_tape_node(tape, 0, 0, &mut sink, &mut scratch)?;
        }
        write_record_suffix(&self.opts, &mut sink)?;
        self.bytes_written += sink.written;
        Ok(WriteReport {
            bytes_written: sink.written,
            dropped_facts: present_facts(tape, facts) - self.format.caps().native_facts,
        })
    }

    #[cfg(feature = "__columnar")]
    fn write_scalar(
        &mut self,
        value: &ScalarValue,
        out: &mut dyn ByteWrite,
    ) -> Result<WriteReport, WriteError> {
        let mut sink = BufSink::new(out, &self.opts, self.palette.as_ref());
        write_record_prefix(self.format, &self.opts, &mut sink)?;
        if self.opts.raw_output
            && let ScalarValue::Utf8(s) = value
        {
            if self.opts.nul_terminated && s.as_bytes().contains(&0) {
                return Err(WriteError::UnsupportedValue(
                    "cannot write string containing NUL byte with --raw-output0",
                ));
            }
            sink.push_bytes(s.as_bytes())?;
        } else {
            write_scalar_inner(value, 0, &mut sink)?;
        }
        write_record_suffix(&self.opts, &mut sink)?;
        self.bytes_written += sink.written;
        Ok(WriteReport {
            bytes_written: sink.written,
            dropped_facts: FactMask::NONE,
        })
    }

    fn finish(&mut self, out: &mut dyn ByteWrite) -> Result<WriteReport, WriteError> {
        out.flush()?;
        Ok(WriteReport {
            bytes_written: self.bytes_written,
            dropped_facts: FactMask::NONE,
        })
    }
}

/// Streaming columnar JSON / NDJSON / RFC 7464 batch writer implementing [`FormatBatchWriter`].
#[cfg(feature = "__columnar")]
#[derive(Debug, Clone)]
pub struct JsonBatchWriter {
    format: FormatId,
    opts: WriteOptions,
    palette: Option<ColorPalette>,
    col_names: Vec<String>,
    col_order: Vec<usize>,
    bytes_written: u64,
}

#[cfg(feature = "__columnar")]
impl JsonBatchWriter {
    /// Creates a new [`JsonBatchWriter`] targeting `format` (`Json`, `Ndjson`, or `Rfc7464`).
    pub fn new(format: FormatId, mut opts: WriteOptions) -> Result<Self, WriteError> {
        validate_json_opts(format, &mut opts)?;
        let palette = opts
            .color
            .then(|| ColorPalette::from_opt(opts.jq_colors.as_deref()));
        Ok(Self {
            format,
            opts,
            palette,
            col_names: Vec::new(),
            col_order: Vec::new(),
            bytes_written: 0,
        })
    }
}

#[cfg(feature = "__columnar")]
impl FormatBatchWriter for JsonBatchWriter {
    #[inline]
    fn format(&self) -> FormatId {
        self.format
    }

    fn begin(
        &mut self,
        column_names: &[&str],
        schema: &[LogicalType],
        _out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        let ncols = column_names.len().max(schema.len());
        self.col_names = (0..ncols)
            .map(|i| {
                column_names
                    .get(i)
                    .filter(|s| !s.is_empty())
                    .map_or_else(|| alloc::format!("col_{i}"), |&s| String::from(s))
            })
            .collect();
        self.col_order = (0..ncols).collect();
        if self.opts.sort_keys {
            self.col_order.sort_by(|&a, &b| {
                self.col_names[a]
                    .as_bytes()
                    .cmp(self.col_names[b].as_bytes())
            });
        }
        Ok(())
    }

    fn write_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        let ncols = batch.columns.len();
        if self.col_names.len() < ncols {
            for i in self.col_names.len()..ncols {
                self.col_names.push(alloc::format!("col_{i}"));
                self.col_order.push(i);
            }
            if self.opts.sort_keys {
                self.col_order.sort_by(|&a, &b| {
                    self.col_names[a]
                        .as_bytes()
                        .cmp(self.col_names[b].as_bytes())
                });
            }
        }
        let mut sink = BufSink::new(out, &self.opts, self.palette.as_ref());
        let colon = sink.colon();
        for row in 0..batch.len() {
            let phys = batch.sel.as_ref().map_or(row, |s| s[row] as usize);
            write_record_prefix(self.format, &self.opts, &mut sink)?;
            if ncols == 0 {
                sink.push_colored(C_OBJ, b"{}")?;
            } else {
                sink.push_colored(C_OBJ, b"{")?;
                let mut first = true;
                for &ci in &self.col_order {
                    if ci >= ncols {
                        continue;
                    }
                    let val = batch.columns[ci].slice_row_typed_scalar(phys);
                    if !first {
                        sink.push_colored(C_OBJ, b",")?;
                    }
                    first = false;
                    sink.push_indent(1)?;
                    sink.push_json_str(self.col_names[ci].as_bytes(), C_FIELD)?;
                    sink.push_colored(C_OBJ, colon)?;
                    write_scalar_inner(&val, 1, &mut sink)?;
                }
                sink.push_indent(0)?;
                sink.push_colored(C_OBJ, b"}")?;
            }
            write_record_suffix(&self.opts, &mut sink)?;
        }
        self.bytes_written += sink.written;
        Ok(())
    }

    fn finish(&mut self, out: &mut dyn ByteWrite) -> Result<WriteReport, WriteError> {
        out.flush()?;
        Ok(WriteReport {
            bytes_written: self.bytes_written,
            dropped_facts: FactMask::NONE,
        })
    }
}
