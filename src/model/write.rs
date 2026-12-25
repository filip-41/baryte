//! Layer-3 streaming writer contracts ([`FormatWriter`], [`FormatBatchWriter`]), options,
//! error classification, and fact-presence inspection (`no_std + alloc`, zero engine dependency).

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::string::String;
use core::fmt::{self, Write as _};

use crate::host::{ByteWrite, IoError};
use crate::model::facts::{FactMask, TreeFacts};
use crate::model::format::{FormatId, RecordFraming};
use crate::model::{NodeKind, TreeTape};

#[cfg(feature = "__columnar")]
use crate::model::columnar::{LogicalType, ScalarValue, TimeUnit, VectorBatch};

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
        let _ = write!(out, "-{:04}-{m:02}-{d:02}", y.unsigned_abs());
    } else {
        let _ = write!(out, "{y:04}-{m:02}-{d:02}");
    }
}

/// Formats a `Timestamp64` tick count as ISO-8601 `YYYY-MM-DDTHH:MM:SS[.frac][Z]`.
#[cfg(feature = "__columnar")]
pub fn format_timestamp64(ticks: i64, unit: TimeUnit, tz_id: u16, out: &mut String) {
    let tps: i128 = match unit {
        TimeUnit::Second => 1,
        TimeUnit::Millisecond => 1_000,
        TimeUnit::Microsecond => 1_000_000,
        TimeUnit::Nanosecond => 1_000_000_000,
    };
    let t = i128::from(ticks);
    let secs = t.div_euclid(tps);
    let frac = t.rem_euclid(tps) as u64;
    let days = secs.div_euclid(86_400) as i64;
    let sod = secs.rem_euclid(86_400) as u32;
    let (h, m, s) = (sod / 3600, (sod % 3600) / 60, sod % 60);
    let (y, mo, d) = civil_from_days_i64(days);
    if y < 0 {
        let _ = write!(
            out,
            "-{:04}-{mo:02}-{d:02}T{h:02}:{m:02}:{s:02}",
            y.unsigned_abs()
        );
    } else {
        let _ = write!(out, "{y:04}-{mo:02}-{d:02}T{h:02}:{m:02}:{s:02}");
    }
    if frac > 0 {
        match unit {
            TimeUnit::Second => {}
            TimeUnit::Millisecond => {
                let _ = write!(out, ".{frac:03}");
            }
            TimeUnit::Microsecond => {
                let _ = write!(out, ".{frac:06}");
            }
            TimeUnit::Nanosecond => {
                let _ = write!(out, ".{frac:09}");
            }
        }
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
            for _ in 0..(sc - digits.len()) {
                out.push('0');
            }
            out.push_str(&digits);
        } else {
            let split = digits.len() - sc;
            out.push_str(&digits[..split]);
            out.push('.');
            out.push_str(&digits[split..]);
        }
    } else {
        out.push_str(&digits);
        for _ in 0..scale.unsigned_abs() {
            out.push('0');
        }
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
            out.push_str(mant);
            out.push('e');
            if !exp.starts_with('-') {
                out.push('+');
            }
            out.push_str(exp);
        } else {
            let _ = write!(out, "{f}");
        }
    }
}

/// Encodes `input` bytes using standard RFC 4648 Base64 into `out`.
pub fn encode_base64_std(input: &[u8], out: &mut String) {
    const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut i = 0usize;
    while i + 3 <= input.len() {
        let n =
            (u32::from(input[i]) << 16) | (u32::from(input[i + 1]) << 8) | u32::from(input[i + 2]);
        for shift in [18, 12, 6, 0] {
            out.push(TBL[((n >> shift) & 63) as usize] as char);
        }
        i += 3;
    }
    let rem = input.len() - i;
    if rem == 1 {
        let n = u32::from(input[i]) << 16;
        out.push(TBL[((n >> 18) & 63) as usize] as char);
        out.push(TBL[((n >> 12) & 63) as usize] as char);
        out.push_str("==");
    } else if rem == 2 {
        let n = (u32::from(input[i]) << 16) | (u32::from(input[i + 1]) << 8);
        out.push(TBL[((n >> 18) & 63) as usize] as char);
        out.push(TBL[((n >> 12) & 63) as usize] as char);
        out.push(TBL[((n >> 6) & 63) as usize] as char);
        out.push('=');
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
