//! Layer-3 streaming writer contracts ([`FormatWriter`], [`FormatBatchWriter`]), options,
//! error classification, shared JSON formatting primitives, and fact-presence inspection
//! (`no_std + alloc`, zero engine dependency).

#![forbid(unsafe_code)]

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
use alloc::borrow::Cow;
use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::{self, Write as _};

use crate::host::{ByteWrite, IoError};
use crate::model::facts::{FactMask, TreeFacts};
use crate::model::format::{FormatId, RecordFraming};
use crate::model::{NodeKind, TreeTape};
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
use crate::model::{NodeRole, node_flags};

#[cfg(feature = "__columnar")]
use crate::model::columnar::{
    LogicalType, ScalarValue, TimeUnit, VariantRef, VectorBatch, decode_variant_framed,
};

/// Default maximum row-group byte budget for columnar streaming writers (`64 MiB`).
pub const DEFAULT_MAX_ROW_GROUP_BYTES: usize = 64 * 1024 * 1024;

/// Error returned by a streaming format writer.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum WriteError {
    /// Underlying host [`ByteWrite`] failure (including [`IoError::BrokenPipe`]).
    Io(IoError),
    /// A value cannot be represented in the target format (e.g., NUL byte under `--raw-output0`
    /// or non-finite float in strict JSON).
    UnsupportedValue(&'static str),
    /// Caller requested a formatting option unsupported by the target format.
    BadOption(&'static str),
    /// Allocation failed while formatting output.
    OutOfMemory,
}

impl fmt::Display for WriteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "write I/O error: {e}"),
            Self::UnsupportedValue(msg) => write!(f, "unsupported output value: {msg}"),
            Self::BadOption(msg) => write!(f, "invalid output option: {msg}"),
            Self::OutOfMemory => f.write_str("writer out of memory"),
        }
    }
}

impl core::error::Error for WriteError {}

impl From<IoError> for WriteError {
    #[inline]
    fn from(err: IoError) -> Self {
        match err {
            IoError::OutOfMemory => Self::OutOfMemory,
            other => Self::Io(other),
        }
    }
}

/// Summary returned after writing a document or finishing a streaming writer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WriteReport {
    /// Total bytes emitted to the destination [`ByteWrite`].
    pub bytes_written: u64,
    /// Semantic fact kinds dropped because the target format cannot spell them.
    pub dropped_facts: FactMask,
}

/// Format-agnostic serialization options shared across tree and columnar streaming writers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriteOptions {
    /// Spaces per indentation level for pretty-printed formats (`0..=7`; `0` = newlines without
    /// indentation; default `2`). Ignored when `compact` is `true` or `tab` is `true`.
    pub indent: u8,
    /// Indent using horizontal tab characters (`\t`) instead of spaces.
    pub tab: bool,
    /// Emit compact single-line output (equivalent to `-c` / `--compact-output`).
    pub compact: bool,
    /// Recursively sort object keys lexicographically by UTF-8 byte order (`-S`).
    pub sort_keys: bool,
    /// Escape all non-ASCII code points as `\uXXXX` / surrogate pairs (`-a`).
    pub ascii: bool,
    /// Emit top-level strings unescaped without surrounding quotes (`-r`).
    pub raw_output: bool,
    /// Suppress trailing newline after each top-level output value (`-j`, implies `raw_output`).
    pub join_output: bool,
    /// Terminate each top-level output with NUL (`\0`) and refuse strings containing NUL
    /// (`--raw-output0`, implies `raw_output`).
    pub nul_terminated: bool,
    /// Emit ANSI color escape sequences (`-C` / TTY auto).
    pub color: bool,
    /// Optional `$JQ_COLORS` colon-separated SGR override string.
    pub jq_colors: Option<String>,
    /// Permit `NaN` / `Infinity` in formats supporting non-finite floats (otherwise strict JSON
    /// maps or rejects them according to writer semantics).
    pub allow_non_finite: bool,
    /// Optional record framing override (`Newline` for NDJSON, `RecordSeparator` for RFC 7464).
    pub framing: Option<RecordFraming>,
    /// Explicit field delimiter override for delimited writers (`None` uses format default).
    pub delimiter: Option<u8>,
    /// Emit a header row for tabular delimited formats (default `true`).
    pub write_header: bool,
    /// Maximum buffered row-group byte budget for columnar binary writers (`64 MiB` default).
    pub max_row_group_bytes: usize,
}

impl Default for WriteOptions {
    #[inline]
    fn default() -> Self {
        Self {
            indent: 2,
            tab: false,
            compact: false,
            sort_keys: false,
            ascii: false,
            raw_output: false,
            join_output: false,
            nul_terminated: false,
            color: false,
            jq_colors: None,
            allow_non_finite: false,
            framing: None,
            delimiter: None,
            write_header: true,
            max_row_group_bytes: DEFAULT_MAX_ROW_GROUP_BYTES,
        }
    }
}

/// Howard Hinnant `civil_from_days` in pure `no_std` for ISO-8601 date/timestamp rendering.
#[inline]
#[must_use]
pub const fn civil_from_days_i64(z: i64) -> (i64, u32, u32) {
    let z = z as i128 + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    (
        (yoe as i128 + era * 400 + if m <= 2 { 1 } else { 0 }) as i64,
        m,
        d,
    )
}

/// Formats a `Date32` day offset since `1970-01-01` as ISO-8601 `YYYY-MM-DD`.
pub fn format_date32(days: i32, out: &mut String) {
    let (y, m, d) = civil_from_days_i64(i64::from(days));
    if y < 0 {
        out.push('-');
    }
    let _ = write!(out, "{:04}-{m:02}-{d:02}", y.unsigned_abs());
}

/// Formats a `Timestamp64` tick count as ISO-8601 `YYYY-MM-DDTHH:MM:SS[.frac][Z]`.
#[cfg(feature = "__columnar")]
pub fn format_timestamp64(ticks: i64, unit: TimeUnit, tz_id: u16, out: &mut String) {
    let (tps, width): (i128, usize) = match unit {
        TimeUnit::Second => (1, 0),
        TimeUnit::Millisecond => (1_000, 3),
        TimeUnit::Microsecond => (1_000_000, 6),
        TimeUnit::Nanosecond => (1_000_000_000, 9),
    };
    let t = i128::from(ticks);
    let (secs, frac) = (t.div_euclid(tps), t.rem_euclid(tps) as u64);
    let (days, sod) = (
        secs.div_euclid(86_400) as i64,
        secs.rem_euclid(86_400) as u32,
    );
    let (y, mo, d) = civil_from_days_i64(days);
    if y < 0 {
        out.push('-');
    }
    let _ = write!(
        out,
        "{:04}-{mo:02}-{d:02}T{:02}:{:02}:{:02}",
        y.unsigned_abs(),
        sod / 3600,
        (sod % 3600) / 60,
        sod % 60
    );
    if frac > 0 && width > 0 {
        let _ = write!(out, ".{frac:0width$}");
    }
    if tz_id != 0 {
        out.push('Z');
    }
}

/// Formats a scaled `i128` decimal value without floating-point precision loss.
pub fn format_decimal128(value: i128, scale: i8, out: &mut String) {
    if scale == 0 {
        let _ = write!(out, "{value}");
        return;
    }
    if value < 0 {
        out.push('-');
    }
    let digits = alloc::format!("{}", value.unsigned_abs());
    if scale > 0 {
        let sc = scale as usize;
        if digits.len() <= sc {
            out.push_str("0.");
            out.extend(core::iter::repeat_n('0', sc - digits.len()));
            out.push_str(&digits);
        } else {
            let (int_p, frac_p) = digits.split_at(digits.len() - sc);
            out.push_str(int_p);
            out.push('.');
            out.push_str(frac_p);
        }
    } else {
        out.push_str(&digits);
        out.extend(core::iter::repeat_n('0', usize::from(scale.unsigned_abs())));
    }
}

/// Formats an IEEE-754 `f64` in canonical JSON/jq notation (`null` for non-finite values).
pub fn format_f64_json(f: f64, out: &mut String) {
    if !f.is_finite() {
        out.push_str("null");
    } else if f == 0.0 {
        out.push('0');
    } else {
        let abs = f.abs();
        if abs < 9_007_199_254_740_992.0 && (f as i64) as f64 == f {
            let _ = write!(out, "{}", f as i64);
        } else if !(1e-4..1e21).contains(&abs)
            && let Some((mant, exp)) = alloc::format!("{f:e}").split_once('e')
        {
            let sign = if exp.starts_with('-') { "" } else { "+" };
            let _ = write!(out, "{mant}e{sign}{exp}");
        } else {
            let _ = write!(out, "{f}");
        }
    }
}

/// Encodes `input` bytes using standard RFC 4648 Base64 into `out`.
pub fn encode_base64_std(input: &[u8], out: &mut String) {
    const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let chunks = input.chunks_exact(3);
    let rem = chunks.remainder();
    for c in chunks {
        let n = (u32::from(c[0]) << 16) | (u32::from(c[1]) << 8) | u32::from(c[2]);
        for s in [18, 12, 6, 0] {
            out.push(TBL[((n >> s) & 63) as usize] as char);
        }
    }
    if !rem.is_empty() {
        let n = (u32::from(rem[0]) << 16) | (u32::from(*rem.get(1).unwrap_or(&0)) << 8);
        out.push(TBL[((n >> 18) & 63) as usize] as char);
        out.push(TBL[((n >> 12) & 63) as usize] as char);
        out.push(if rem.len() == 2 {
            TBL[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push('=');
    }
}

/// Writes UTF-8 bytes `s` as a quoted string delimited by `quote` (`b'"'` or `b'\''`),
/// escaping control characters (`< 0x20`, `0x7F`), backslashes, and optionally non-ASCII
/// code points as `\uXXXX` / UTF-16 surrogate pairs when `ascii` is `true`.
pub fn write_quoted_escaped_str(s: &[u8], quote: u8, ascii: bool, out: &mut Vec<u8>) {
    out.push(quote);
    if let Ok(valid) = core::str::from_utf8(s) {
        let (b, mut start, mut i) = (valid.as_bytes(), 0usize, 0usize);
        while i < b.len() {
            let c = b[i];
            if (0x20..0x7f).contains(&c) && c != quote && c != b'\\' {
                i += 1;
            } else if c >= 0x80 && !ascii {
                i += valid[i..].chars().next().map_or(1, char::len_utf8);
            } else {
                out.extend_from_slice(&b[start..i]);
                if c >= 0x80 {
                    let ch = valid[i..].chars().next().unwrap_or('\u{FFFD}');
                    for u in ch.encode_utf16(&mut [0u16; 2]) {
                        write_hex4(*u, out);
                    }
                    i += ch.len_utf8();
                } else {
                    write_ctrl_escape(c, quote, out);
                    i += 1;
                }
                start = i;
            }
        }
        out.extend_from_slice(&b[start..]);
    } else {
        for &c in s {
            if (0x20..0x7f).contains(&c) && c != quote && c != b'\\' {
                out.push(c);
            } else if c < 0x80 {
                write_ctrl_escape(c, quote, out);
            } else {
                write_hex4(u16::from(c), out);
            }
        }
    }
    out.push(quote);
}

/// Writes UTF-8 bytes `s` as a double-quoted RFC 8259 JSON string into `out`.
#[inline]
pub fn write_json_escaped_str(s: &[u8], ascii: bool, out: &mut Vec<u8>) {
    write_quoted_escaped_str(s, b'"', ascii, out);
}

#[inline]
fn write_ctrl_escape(c: u8, quote: u8, out: &mut Vec<u8>) {
    match c {
        x if x == quote => out.extend_from_slice(&[b'\\', quote]),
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
    const H: &[u8; 16] = b"0123456789abcdef";
    out.extend_from_slice(&[
        b'\\',
        b'u',
        H[((v >> 12) & 0xF) as usize],
        H[((v >> 8) & 0xF) as usize],
        H[((v >> 4) & 0xF) as usize],
        H[(v & 0xF) as usize],
    ]);
}

#[allow(dead_code)]
pub(crate) const C_NULL: usize = 0;
#[allow(dead_code)]
pub(crate) const C_FALSE: usize = 1;
#[allow(dead_code)]
pub(crate) const C_TRUE: usize = 2;
#[allow(dead_code)]
pub(crate) const C_NUM: usize = 3;
#[allow(dead_code)]
pub(crate) const C_STR: usize = 4;
#[allow(dead_code)]
pub(crate) const C_ARR: usize = 5;
#[allow(dead_code)]
pub(crate) const C_OBJ: usize = 6;
#[allow(dead_code)]
pub(crate) const C_FIELD: usize = 7;

const JSON_FLUSH_THRESHOLD: usize = 4096;
#[allow(dead_code)]
const MAX_JSON_WRITE_DEPTH: usize = 10_000;

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub(crate) struct ColorPalette([String; 8]);

#[allow(dead_code)]
impl ColorPalette {
    const DEFAULTS: [&'static str; 8] = [
        "1;30", "0;39", "0;39", "0;39", "0;32", "1;39", "1;39", "1;34",
    ];

    pub(crate) fn from_opt(spec: Option<&str>) -> Self {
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

#[allow(dead_code)]
pub(crate) struct JsonSink<'a> {
    out: &'a mut dyn ByteWrite,
    buf: Vec<u8>,
    tmp: String,
    pub(crate) written: u64,
    color: Option<&'a ColorPalette>,
    compact: bool,
    spaced: bool,
    indent: u8,
    tab: bool,
    pub(crate) sort_keys: bool,
    ascii: bool,
}

#[allow(dead_code)]
impl<'a> JsonSink<'a> {
    pub(crate) fn new(
        out: &'a mut dyn ByteWrite,
        opts: &WriteOptions,
        color: Option<&'a ColorPalette>,
        spaced: bool,
    ) -> Self {
        Self {
            out,
            buf: Vec::with_capacity(if spaced { 0 } else { JSON_FLUSH_THRESHOLD }),
            tmp: String::new(),
            written: 0,
            color,
            compact: opts.compact || spaced,
            spaced,
            indent: opts.indent,
            tab: opts.tab,
            sort_keys: opts.sort_keys,
            ascii: opts.ascii,
        }
    }

    pub(crate) fn compact_to(out: &'a mut dyn ByteWrite, spaced: bool) -> Self {
        Self::new(
            out,
            &WriteOptions {
                compact: true,
                ..WriteOptions::default()
            },
            None,
            spaced,
        )
    }

    #[inline]
    fn flush_if_full(&mut self) -> Result<(), WriteError> {
        if self.buf.len() >= JSON_FLUSH_THRESHOLD {
            self.flush_buf()?;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn flush_buf(&mut self) -> Result<(), WriteError> {
        if !self.buf.is_empty() {
            self.out.write_all(&self.buf)?;
            self.written += self.buf.len() as u64;
            self.buf.clear();
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn push_bytes(&mut self, b: &[u8]) -> Result<(), WriteError> {
        self.buf.extend_from_slice(b);
        self.flush_if_full()
    }

    #[inline]
    pub(crate) fn push_byte(&mut self, b: u8) -> Result<(), WriteError> {
        self.buf.push(b);
        self.flush_if_full()
    }

    pub(crate) fn push_indent(&mut self, depth: usize) -> Result<(), WriteError> {
        if self.compact {
            return Ok(());
        }
        self.buf.push(b'\n');
        let n = if self.tab {
            depth
        } else {
            depth.saturating_mul(usize::from(self.indent))
        };
        self.buf
            .resize(self.buf.len() + n, if self.tab { b'\t' } else { b' ' });
        self.flush_if_full()
    }

    fn emit_in_color(
        &mut self,
        slot: usize,
        f: impl FnOnce(&mut Vec<u8>),
    ) -> Result<(), WriteError> {
        if let Some(pal) = self.color {
            self.buf.extend_from_slice(b"\x1b[");
            self.buf.extend_from_slice(pal.0[slot].as_bytes());
            self.buf.push(b'm');
            f(&mut self.buf);
            self.buf.extend_from_slice(b"\x1b[0m");
        } else {
            f(&mut self.buf);
        }
        self.flush_if_full()
    }

    #[inline]
    pub(crate) fn push_colored(&mut self, slot: usize, s: &[u8]) -> Result<(), WriteError> {
        self.emit_in_color(slot, |buf| buf.extend_from_slice(s))
    }

    #[inline]
    pub(crate) fn push_json_str(&mut self, s: &[u8], slot: usize) -> Result<(), WriteError> {
        let ascii = self.ascii;
        self.emit_in_color(slot, |buf| write_json_escaped_str(s, ascii, buf))
    }

    fn push_tmp(
        &mut self,
        slot: usize,
        quoted: bool,
        f: impl FnOnce(&mut String),
    ) -> Result<(), WriteError> {
        let mut s = core::mem::take(&mut self.tmp);
        s.clear();
        f(&mut s);
        let res = if quoted {
            self.push_json_str(s.as_bytes(), slot)
        } else {
            self.push_colored(slot, s.as_bytes())
        };
        self.tmp = s;
        res
    }

    pub(crate) fn push_display(
        &mut self,
        slot: usize,
        val: impl fmt::Display,
    ) -> Result<(), WriteError> {
        self.push_tmp(slot, false, |s| {
            let _ = write!(s, "{val}");
        })
    }

    pub(crate) fn push_f64(&mut self, f: f64) -> Result<(), WriteError> {
        if !f.is_finite() {
            return self.push_colored(C_NULL, b"null");
        }
        self.push_tmp(C_NUM, false, |s| format_f64_json(f, s))
    }

    #[inline]
    pub(crate) fn colon(&self) -> &'static [u8] {
        if self.compact && !self.spaced {
            b":"
        } else {
            b": "
        }
    }

    #[inline]
    pub(crate) fn comma(&self) -> &'static [u8] {
        if self.spaced { b", " } else { b"," }
    }
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
fn find_first_elem(tape: &TreeTape<'_>, doc_idx: usize) -> Option<usize> {
    let nodes = tape.nodes();
    let end = doc_idx
        .saturating_add(nodes[doc_idx].n() as usize)
        .min(nodes.len());
    let mut cur = doc_idx + 1;
    while cur < end {
        let n = nodes[cur];
        if n.kind() == Some(NodeKind::Element) {
            return Some(cur);
        }
        cur = if n.kind() == Some(NodeKind::String) && n.role() == Some(NodeRole::Key) {
            cur + 2
        } else {
            tape.next_sibling(cur)
        };
    }
    None
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
fn emit_checked_str(
    b: &[u8],
    slot: usize,
    strict: bool,
    sink: &mut JsonSink<'_>,
) -> Result<(), WriteError> {
    if strict && core::str::from_utf8(b).is_err() {
        return Err(WriteError::BadOption("syntax"));
    }
    sink.push_json_str(b, slot)
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
fn emit_tape_str(
    tape: &TreeTape<'_>,
    node: crate::model::Node,
    slot: usize,
    strict: bool,
    sink: &mut JsonSink<'_>,
    scratch: &mut Vec<u8>,
) -> Result<(), WriteError> {
    if strict {
        scratch.clear();
        if !matches!(tape.decode_string(node, scratch), Some(Ok(()))) {
            return Err(WriteError::BadOption("syntax"));
        }
        emit_checked_str(scratch, slot, true, sink)
    } else if (node.flags() & node_flags::NEEDS_DECODE) == 0 {
        sink.push_json_str(tape.raw_bytes(node).unwrap_or(&[]), slot)
    } else {
        scratch.clear();
        let _ = tape.decode_string(node, scratch);
        sink.push_json_str(scratch, slot)
    }
}

/// Canonical [`TreeTape`] (JSON, YAML, XML) to JSON serializer shared by
/// `JsonWriter` (`strict_cst = false`) and CST JSON export (`strict_cst = true`).
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
enum TapeAct<'a> {
    Val(usize, usize),
    Elem(usize, usize),
    Arr(usize, usize, usize, bool),
    Key(Cow<'a, [u8]>, usize, bool),
    Str(Cow<'a, [u8]>),
    Open(usize, &'static [u8]),
    Sep(usize, usize),
    Close(usize, &'static [u8], usize),
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
fn push_act_list<'a>(stack: &mut Vec<TapeAct<'a>>, items: Vec<TapeAct<'a>>, depth: usize) {
    if items.len() == 1 {
        return stack.extend(items);
    }
    stack.push(TapeAct::Close(C_ARR, b"]", depth));
    for (i, act) in items.into_iter().enumerate().rev() {
        stack.push(act);
        stack.push(TapeAct::Sep(
            if i == 0 { usize::MAX } else { C_ARR },
            depth + 1,
        ));
    }
    stack.push(TapeAct::Open(C_ARR, b"["));
}

/// Canonical iterative [`TreeTape`] (JSON, YAML, XML) to JSON serializer shared by
/// `JsonWriter` (`strict = false`) and CST JSON export (`strict = true`).
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
pub(crate) fn write_tape_json(
    tape: &TreeTape<'_>,
    sink: &mut JsonSink<'_>,
    scratch: &mut Vec<u8>,
    strict: bool,
) -> Result<(), WriteError> {
    let nodes = tape.nodes();
    let Some(&root) = nodes.first() else {
        return if strict {
            Ok(())
        } else {
            sink.push_colored(C_NULL, b"null")
        };
    };
    let mut stack: Vec<TapeAct<'_>> = Vec::with_capacity(32);
    if strict && matches!(root.kind(), Some(NodeKind::Document | NodeKind::Element)) {
        let root_elem = if root.kind() == Some(NodeKind::Element) {
            0
        } else {
            find_first_elem(tape, 0).ok_or(WriteError::BadOption("target"))?
        };
        let name = nodes
            .get(root_elem + 1)
            .and_then(|n| tape.raw_bytes(*n))
            .ok_or(WriteError::BadOption("target"))?;
        sink.push_colored(C_OBJ, b"{")?;
        stack.extend([
            TapeAct::Close(C_OBJ, b"}", 0),
            TapeAct::Elem(root_elem, 1),
            TapeAct::Key(Cow::Borrowed(name), 1, true),
        ]);
    } else {
        stack.push(TapeAct::Val(0, 0));
    }

    while let Some(act) = stack.pop() {
        match act {
            TapeAct::Open(slot, lit) => sink.push_colored(slot, lit)?,
            TapeAct::Sep(slot, depth) => {
                if slot != usize::MAX {
                    sink.push_colored(slot, sink.comma())?;
                }
                sink.push_indent(depth)?;
            }
            TapeAct::Close(slot, lit, depth) => {
                sink.push_indent(depth)?;
                sink.push_colored(slot, lit)?;
            }
            TapeAct::Str(b) => emit_checked_str(&b, C_STR, strict, sink)?,
            TapeAct::Key(bytes, depth, first) => {
                if !first {
                    sink.push_colored(C_OBJ, sink.comma())?;
                }
                sink.push_indent(depth)?;
                emit_checked_str(&bytes, C_FIELD, strict, sink)?;
                sink.push_colored(C_OBJ, sink.colon())?;
            }
            TapeAct::Arr(cur, end, depth, first) => {
                if cur >= end {
                    sink.push_indent(depth - 1)?;
                    sink.push_colored(C_ARR, b"]")?;
                } else {
                    if !first {
                        sink.push_colored(C_ARR, sink.comma())?;
                    }
                    sink.push_indent(depth)?;
                    stack.push(TapeAct::Arr(tape.next_sibling(cur), end, depth, false));
                    stack.push(TapeAct::Val(cur, depth));
                }
            }
            TapeAct::Val(idx, depth) => {
                if !strict && depth > MAX_JSON_WRITE_DEPTH {
                    return Err(WriteError::UnsupportedValue(
                        "JSON nesting depth limit exceeded",
                    ));
                }
                let Some(&node) = nodes.get(idx) else {
                    if strict {
                        return Err(WriteError::BadOption("target"));
                    }
                    sink.push_colored(C_NULL, b"null")?;
                    continue;
                };
                match node.kind() {
                    Some(NodeKind::Null) => sink.push_colored(C_NULL, b"null")?,
                    Some(NodeKind::False) => sink.push_colored(C_FALSE, b"false")?,
                    Some(NodeKind::True) => sink.push_colored(C_TRUE, b"true")?,
                    Some(NodeKind::Number) => match tape.raw_bytes(node) {
                        Some(b) => sink.push_colored(C_NUM, b)?,
                        None if strict => return Err(WriteError::BadOption("target")),
                        None => sink.push_colored(C_NUM, b"0")?,
                    },
                    Some(NodeKind::Float) => {
                        let f = f64::from_bits(node.lo());
                        if strict {
                            if !f.is_finite() {
                                return Err(WriteError::UnsupportedValue("non-finite float"));
                            }
                            sink.push_display(C_NUM, f)?;
                        } else {
                            sink.push_f64(f)?;
                        }
                    }
                    Some(NodeKind::String) => {
                        emit_tape_str(tape, node, C_STR, strict, sink, scratch)?
                    }
                    Some(NodeKind::Array) => {
                        let end = idx.saturating_add(node.n() as usize).min(nodes.len());
                        if idx + 1 >= end {
                            sink.push_colored(C_ARR, b"[]")?;
                        } else {
                            sink.push_colored(C_ARR, b"[")?;
                            stack.push(TapeAct::Arr(idx + 1, end, depth + 1, true));
                        }
                    }
                    Some(NodeKind::Object) => {
                        let end = idx.saturating_add(node.n() as usize).min(nodes.len());
                        let (mut pairs, mut ki) = (Vec::<(Cow<'_, [u8]>, usize)>::new(), idx + 1);
                        while ki < end {
                            let kn = nodes[ki];
                            let kb: Cow<'_, [u8]> = if strict {
                                match kn.kind() {
                                    Some(NodeKind::String) => {
                                        scratch.clear();
                                        if !matches!(tape.decode_string(kn, scratch), Some(Ok(())))
                                        {
                                            return Err(WriteError::BadOption("syntax"));
                                        }
                                        Cow::Owned(scratch.clone())
                                    }
                                    Some(NodeKind::Number) => Cow::Borrowed(
                                        tape.raw_bytes(kn)
                                            .ok_or(WriteError::BadOption("target"))?,
                                    ),
                                    Some(NodeKind::True) => Cow::Borrowed(b"true"),
                                    Some(NodeKind::False) => Cow::Borrowed(b"false"),
                                    Some(NodeKind::Null) => Cow::Borrowed(b"null"),
                                    _ => {
                                        return Err(WriteError::UnsupportedValue(
                                            "unspellable key",
                                        ));
                                    }
                                }
                            } else if (kn.flags() & node_flags::NEEDS_DECODE) == 0 {
                                Cow::Borrowed(tape.raw_bytes(kn).unwrap_or(&[]))
                            } else {
                                scratch.clear();
                                let _ = tape.decode_string(kn, scratch);
                                Cow::Owned(scratch.clone())
                            };
                            let vi = if strict {
                                ki + 1
                            } else {
                                tape.next_sibling(ki)
                            };
                            if vi >= end {
                                break;
                            }
                            if !strict && let Some(pos) = pairs.iter().position(|(k, _)| *k == kb) {
                                pairs[pos].1 = vi;
                            } else {
                                pairs.push((kb, vi));
                            }
                            ki = tape.next_sibling(vi);
                        }
                        if pairs.is_empty() {
                            sink.push_colored(C_OBJ, b"{}")?;
                        } else {
                            if !strict && sink.sort_keys {
                                pairs.sort_by(|a, b| a.0.cmp(&b.0));
                            }
                            sink.push_colored(C_OBJ, b"{")?;
                            stack.push(TapeAct::Close(C_OBJ, b"}", depth));
                            for (i, (k, vi)) in pairs.into_iter().enumerate().rev() {
                                stack.push(TapeAct::Val(vi, depth + 1));
                                stack.push(TapeAct::Key(k, depth + 1, i == 0));
                            }
                        }
                    }
                    Some(NodeKind::Int) if !strict => sink.push_display(C_NUM, node.lo() as i64)?,
                    Some(NodeKind::Uint) if !strict => sink.push_display(C_NUM, node.lo())?,
                    Some(NodeKind::Date32) if !strict => {
                        sink.push_tmp(C_STR, true, |s| format_date32(node.lo() as i32, s))?
                    }
                    #[cfg(feature = "__columnar")]
                    Some(NodeKind::Timestamp64) if !strict => {
                        let unit = match (node.n() >> 16) & 3 {
                            0 => TimeUnit::Second,
                            1 => TimeUnit::Millisecond,
                            2 => TimeUnit::Microsecond,
                            _ => TimeUnit::Nanosecond,
                        };
                        sink.push_tmp(C_STR, true, |s| {
                            format_timestamp64(
                                node.lo() as i64,
                                unit,
                                (node.n() & 0xFFFF) as u16,
                                s,
                            )
                        })?
                    }
                    Some(NodeKind::Decimal64) if !strict => sink.push_tmp(C_NUM, false, |s| {
                        format_decimal128(
                            i128::from(node.lo() as i64),
                            ((node.n() >> 8) & 0xFF) as i8,
                            s,
                        )
                    })?,
                    Some(NodeKind::Bytes) if !strict => {
                        let raw = tape.raw_bytes(node).unwrap_or(&[]);
                        sink.push_tmp(C_STR, true, |s| encode_base64_std(raw, s))?
                    }
                    Some(NodeKind::Text) if !strict => {
                        sink.push_json_str(tape.raw_bytes(node).unwrap_or(&[]), C_STR)?
                    }
                    Some(NodeKind::Document) if !strict => match find_first_elem(tape, idx) {
                        Some(el) => stack.push(TapeAct::Elem(el, depth)),
                        None => sink.push_colored(C_NULL, b"null")?,
                    },
                    Some(NodeKind::Element) if !strict => stack.push(TapeAct::Elem(idx, depth)),
                    _ if strict => return Err(WriteError::UnsupportedValue("unspellable node")),
                    _ => sink.push_colored(C_NULL, b"null")?,
                }
            }
            TapeAct::Elem(idx, depth) => {
                if !strict && depth > MAX_JSON_WRITE_DEPTH {
                    return Err(WriteError::UnsupportedValue(
                        "JSON nesting depth limit exceeded",
                    ));
                }
                let end = idx
                    .saturating_add(
                        nodes.get(idx).ok_or(WriteError::BadOption("target"))?.n() as usize
                    )
                    .min(nodes.len());
                let (mut attrs, mut children, mut text_runs) = (
                    Vec::<(String, &[u8])>::new(),
                    Vec::<(&[u8], Vec<usize>)>::new(),
                    Vec::<Vec<u8>>::new(),
                );
                let (mut text_at, mut in_text, mut cur) = (None, false, idx + 2);
                while cur < end {
                    let n = nodes[cur];
                    match n.kind() {
                        Some(NodeKind::String) if n.role() == Some(NodeRole::Key) => {
                            if !strict
                                && cur + 1 < end
                                && nodes[cur + 1].kind() == Some(NodeKind::Attr)
                            {
                                let k = alloc::format!("@{}", tape.decode_string_lossy(n, scratch));
                                attrs.push((k, tape.raw_bytes(nodes[cur + 1]).unwrap_or(&[])));
                            }
                            cur += 2;
                        }
                        Some(NodeKind::Element) => {
                            in_text = false;
                            let tag = nodes
                                .get(cur + 1)
                                .and_then(|tn| tape.raw_bytes(*tn))
                                .ok_or(WriteError::BadOption("target"))?;
                            if let Some((_, list)) = children.iter_mut().find(|(t, _)| *t == tag) {
                                list.push(cur);
                            } else {
                                children.push((tag, alloc::vec![cur]));
                            }
                            cur = tape.next_sibling(cur);
                        }
                        Some(NodeKind::Text) if strict || !n.is_ws_only() => {
                            if !in_text {
                                if text_runs.is_empty() {
                                    text_at = Some(children.len());
                                }
                                text_runs.push(Vec::new());
                                in_text = true;
                            }
                            text_runs.last_mut().unwrap().extend_from_slice(
                                tape.raw_bytes(n).ok_or(WriteError::BadOption("target"))?,
                            );
                            cur += 1;
                        }
                        _ => cur = tape.next_sibling(cur),
                    }
                }
                if attrs.is_empty() && children.is_empty() {
                    if strict {
                        match text_runs.first() {
                            Some(first) => emit_checked_str(first, C_STR, true, sink)?,
                            None => sink.push_colored(C_NULL, b"null")?,
                        }
                    } else {
                        let text: Vec<u8> = text_runs.into_iter().flatten().collect();
                        sink.push_json_str(&text, C_STR)?;
                    }
                    continue;
                }
                if !strict {
                    if sink.sort_keys {
                        children.sort_by(|a, b| a.0.cmp(b.0));
                    }
                    let joined: Vec<u8> = text_runs.into_iter().flatten().collect();
                    (text_runs, text_at) = if joined.is_empty() {
                        (Vec::new(), None)
                    } else {
                        (alloc::vec![joined], Some(0))
                    };
                }
                sink.push_colored(C_OBJ, b"{")?;
                stack.push(TapeAct::Close(C_OBJ, b"}", depth));
                let mut rem = attrs.len() + usize::from(text_at.is_some()) + children.len();
                for ci in (0..=children.len()).rev() {
                    if text_at == Some(ci) {
                        rem -= 1;
                        let runs = core::mem::take(&mut text_runs);
                        push_act_list(
                            &mut stack,
                            runs.into_iter()
                                .map(|r| TapeAct::Str(Cow::Owned(r)))
                                .collect(),
                            depth + 1,
                        );
                        stack.push(TapeAct::Key(Cow::Borrowed(b"#text"), depth + 1, rem == 0));
                    }
                    if ci > 0 {
                        rem -= 1;
                        let (tag, list) = children.pop().unwrap();
                        let cd = if list.len() == 1 {
                            depth + 1
                        } else {
                            depth + 2
                        };
                        push_act_list(
                            &mut stack,
                            list.into_iter().map(|i| TapeAct::Elem(i, cd)).collect(),
                            depth + 1,
                        );
                        stack.push(TapeAct::Key(Cow::Borrowed(tag), depth + 1, rem == 0));
                    }
                }
                for (k, v) in attrs.into_iter().rev() {
                    rem -= 1;
                    stack.push(TapeAct::Str(Cow::Borrowed(v)));
                    stack.push(TapeAct::Key(
                        Cow::Owned(k.into_bytes()),
                        depth + 1,
                        rem == 0,
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Writes a [`ScalarValue`] as JSON into `sink`, honoring indentation, color, and key sorting.
#[cfg(feature = "__columnar")]
pub(crate) fn write_scalar_json(
    val: &ScalarValue,
    depth: usize,
    sink: &mut JsonSink<'_>,
) -> Result<(), WriteError> {
    if depth > MAX_JSON_WRITE_DEPTH {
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
            sink.push_tmp(C_NUM, false, |s| format_decimal128(*value, *scale, s))
        }
        ScalarValue::Date32(d) => sink.push_tmp(C_STR, true, |s| format_date32(*d, s)),
        ScalarValue::Timestamp64 { ticks, tz_id, unit } => sink.push_tmp(C_STR, true, |s| {
            format_timestamp64(*ticks, *unit, *tz_id, s)
        }),
        ScalarValue::Float64(f) => sink.push_f64(*f),
        ScalarValue::Utf8(s) => sink.push_json_str(s.as_bytes(), C_STR),
        ScalarValue::Binary(b) => sink.push_tmp(C_STR, true, |s| encode_base64_std(b, s)),
        ScalarValue::Variant(raw) => {
            if let Some((meta, val_bytes)) = decode_variant_framed(raw)
                && let Some(vref) = VariantRef::decode(meta, val_bytes)
            {
                write_scalar_json(&vref.to_scalar(val_bytes, true), depth, sink)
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
                    sink.push_colored(C_ARR, sink.comma())?;
                }
                sink.push_indent(depth + 1)?;
                write_scalar_json(item, depth + 1, sink)?;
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
                    sink.push_colored(C_OBJ, sink.comma())?;
                }
                sink.push_indent(depth + 1)?;
                sink.push_json_str(fields[idx].0.as_bytes(), C_FIELD)?;
                sink.push_colored(C_OBJ, colon)?;
                write_scalar_json(&fields[idx].1, depth + 1, sink)?;
            }
            sink.push_indent(depth)?;
            sink.push_colored(C_OBJ, b"}")
        }
    }
}

/// Formats a [`ScalarValue`] as compact RFC 8259 JSON into `out`.
#[cfg(feature = "__columnar")]
pub fn format_scalar_json(val: &ScalarValue, out: &mut String) {
    let mut bytes = Vec::new();
    let mut sink = JsonSink::compact_to(&mut bytes, false);
    if write_scalar_json(val, 0, &mut sink).is_ok()
        && sink.flush_buf().is_ok()
        && let Ok(s) = core::str::from_utf8(&bytes)
    {
        out.push_str(s);
    }
}

/// Computes the exact [`FactMask`] of semantic facts present across `tape` and optional `facts`.
#[must_use]
pub fn present_facts(tape: &TreeTape<'_>, facts: Option<&TreeFacts>) -> FactMask {
    let mut mask = facts.map_or(FactMask::NONE, TreeFacts::mask);
    if tape.ns_scopes().is_some_and(|ns| !ns.is_empty()) {
        mask.insert(FactMask::XML_NAMESPACE);
    }
    for node in tape.nodes() {
        match node.kind() {
            Some(NodeKind::Attr) => mask.insert(FactMask::XML_ATTR),
            Some(NodeKind::Pi) => mask.insert(FactMask::XML_PI),
            Some(NodeKind::Doctype) => mask.insert(FactMask::XML_DOCTYPE),
            Some(NodeKind::Comment) => mask.insert(FactMask::COMMENT),
            _ => {}
        }
    }
    mask
}

/// Streaming tree / scalar format writer targeting any [`ByteWrite`].
pub trait FormatWriter: Send {
    /// Target format produced by this writer.
    fn format(&self) -> FormatId;

    /// Writes a single parsed [`TreeTape`] document (with optional [`TreeFacts`]) to `out`.
    fn write_tree(
        &mut self,
        tape: &TreeTape<'_>,
        facts: Option<&TreeFacts>,
        out: &mut dyn ByteWrite,
    ) -> Result<WriteReport, WriteError>;

    /// Writes a single owned [`ScalarValue`] document to `out`.
    #[cfg(feature = "__columnar")]
    fn write_scalar(
        &mut self,
        value: &ScalarValue,
        out: &mut dyn ByteWrite,
    ) -> Result<WriteReport, WriteError>;

    /// Emits any trailing framing/footer bytes and flushes writer state.
    fn finish(&mut self, out: &mut dyn ByteWrite) -> Result<WriteReport, WriteError>;
}

impl FormatWriter for Box<dyn FormatWriter> {
    #[inline]
    fn format(&self) -> FormatId {
        (**self).format()
    }
    #[inline]
    fn write_tree(
        &mut self,
        tape: &TreeTape<'_>,
        facts: Option<&TreeFacts>,
        out: &mut dyn ByteWrite,
    ) -> Result<WriteReport, WriteError> {
        (**self).write_tree(tape, facts, out)
    }
    #[cfg(feature = "__columnar")]
    #[inline]
    fn write_scalar(
        &mut self,
        value: &ScalarValue,
        out: &mut dyn ByteWrite,
    ) -> Result<WriteReport, WriteError> {
        (**self).write_scalar(value, out)
    }
    #[inline]
    fn finish(&mut self, out: &mut dyn ByteWrite) -> Result<WriteReport, WriteError> {
        (**self).finish(out)
    }
}

/// Streaming columnar [`VectorBatch`] writer emitting directly to [`ByteWrite`] in bounded RAM.
#[cfg(feature = "__columnar")]
pub trait FormatBatchWriter: Send {
    /// Target format produced by this writer.
    fn format(&self) -> FormatId;

    /// Initializes the stream with output column names and logical types (e.g., writes CSV header).
    fn begin(
        &mut self,
        column_names: &[&str],
        schema: &[LogicalType],
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError>;

    /// Streams all active rows of `batch` directly into `out`.
    fn write_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError>;

    /// Emits any trailing framing/footer bytes and returns the cumulative [`WriteReport`].
    fn finish(&mut self, out: &mut dyn ByteWrite) -> Result<WriteReport, WriteError>;
}

#[cfg(feature = "__columnar")]
impl FormatBatchWriter for Box<dyn FormatBatchWriter> {
    #[inline]
    fn format(&self) -> FormatId {
        (**self).format()
    }
    #[inline]
    fn begin(
        &mut self,
        column_names: &[&str],
        schema: &[LogicalType],
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        (**self).begin(column_names, schema, out)
    }
    #[inline]
    fn write_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        (**self).write_batch(batch, out)
    }
    #[inline]
    fn finish(&mut self, out: &mut dyn ByteWrite) -> Result<WriteReport, WriteError> {
        (**self).finish(out)
    }
}
