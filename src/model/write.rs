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
#[cfg(any(
    feature = "fmt-json",
    feature = "fmt-yaml",
    feature = "fmt-xml",
    feature = "fmt-binary"
))]
use crate::model::NodeRole;
use crate::model::facts::{FactMask, TreeFacts};
use crate::model::format::{FormatId, RecordFraming};
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
use crate::model::node_flags;
use crate::model::{NodeKind, TreeTape};

#[cfg(feature = "__columnar")]
use crate::model::columnar::{
    ColumnVector, LogicalType, ScalarValue, TimeUnit, VariantArrayRef, VariantObjectRef,
    VariantRef, VectorBatch, decode_variant_framed,
};
#[cfg(feature = "__columnar")]
use crate::model::value_view::ValueView;

/// Default maximum row-group byte budget for columnar streaming writers (`64 MiB`).
#[allow(dead_code)]
pub(crate) const DEFAULT_MAX_ROW_GROUP_BYTES: usize = 64 * 1024 * 1024;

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

impl core::error::Error for WriteError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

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

/// Policy governing non-native semantic facts encountered when serializing a [`TreeTape`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FactsPolicy {
    /// Drop facts the target format cannot represent and report them in [`WriteReport::dropped_facts`].
    #[default]
    Drop,
    /// Refuse serialization with [`WriteError::UnsupportedValue`] when any fact would be dropped.
    Refuse,
}

/// Encoding used when rendering binary byte payloads (`NodeKind::Bytes` / `ScalarValue::Binary`)
/// into text formats such as JSON.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BinaryFormat {
    /// Standard RFC 4648 Base64 encoding (default).
    #[default]
    Base64,
    /// Lowercase hexadecimal encoding (`0123456789abcdef`).
    Hex,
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
    /// Policy governing semantic facts that the target format cannot natively represent.
    pub facts_policy: FactsPolicy,
    /// Encoding for binary byte payloads in text formats (default: [`BinaryFormat::Base64`]).
    pub binary_format: BinaryFormat,
    /// Surface format tags (`CborTag`, `YamlTag`, `MsgPackExt`) as JSON wrapper objects when
    /// serializing tagged documents (default: `false`).
    pub show_tags: bool,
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
            facts_policy: FactsPolicy::Drop,
            binary_format: BinaryFormat::Base64,
            show_tags: false,
        }
    }
}

/// Howard Hinnant `days_from_civil` in full `i128` range (zero overflow for any `i64` inputs).
#[inline]
#[must_use]
#[allow(dead_code)]
pub(crate) const fn days_from_civil_i128(year: i64, month: i64, day: i64) -> i128 {
    let adj_m = month as i128 - 1;
    let y = year as i128 + adj_m.div_euclid(12);
    let m = (adj_m.rem_euclid(12) + 1) as u32;
    let y1 = y - if m <= 2 { 1 } else { 0 };
    let era = if y1 >= 0 { y1 } else { y1 - 399 } / 400;
    let yoe = (y1 - era * 400) as u64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) as u64 + 2) / 5;
    era * 146_097 + (yoe * 365 + yoe / 4 - yoe / 100 + doy) as i128 + day as i128 - 1 - 719_468
}

/// Howard Hinnant `days_from_civil` for valid proleptic Gregorian `(year, month 1..=12, day)`.
#[inline]
#[must_use]
#[allow(dead_code)]
pub(crate) const fn days_from_civil_i64(year: i64, month: u32, day: u32) -> i64 {
    days_from_civil_i128(year, month as i64, day as i64) as i64
}

/// Howard Hinnant `civil_from_days` in pure `no_std` for ISO-8601 date/timestamp rendering.
#[inline]
#[must_use]
#[allow(dead_code)]
pub(crate) const fn civil_from_days_i64(z: i64) -> (i64, u32, u32) {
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

const DIGIT_PAIRS: &[u8; 200] = b"\
    0001020304050607080910111213141516171819\
    2021222324252627282930313233343536373839\
    4041424344454647484950515253545556575859\
    6061626364656667686970717273747576777879\
    8081828384858687888990919293949596979899";

#[inline(always)]
fn put_pair(n: usize, dst: &mut [u8], pos: usize) {
    let idx = n * 2;
    dst[pos] = DIGIT_PAIRS[idx];
    dst[pos + 1] = DIGIT_PAIRS[idx + 1];
}

/// Writes `x` (`0..100_000_000`) as 8 zero-padded ASCII decimal digits using 4 fixed-point
/// multiplies (jeaiii algorithm, zero hardware divisions).
#[inline(always)]
fn put_8digits_jeaiii(x: u32, dst: &mut [u8], pos: usize) {
    const MASK48: u64 = (1u64 << 48) - 1;
    // ceil(2^48 / 10^6) = 281_474_977; max accumulated error across 4 pairs is 0.103 < 1.0.
    let mut t = u64::from(x) * 281_474_977;
    put_pair((t >> 48) as usize, dst, pos);
    t = (t & MASK48) * 100;
    put_pair((t >> 48) as usize, dst, pos + 2);
    t = (t & MASK48) * 100;
    put_pair((t >> 48) as usize, dst, pos + 4);
    t = (t & MASK48) * 100;
    put_pair((t >> 48) as usize, dst, pos + 6);
}

#[inline(always)]
fn put_u16_leading(x: u32, buf: &mut [u8], end: usize) -> usize {
    if x < 10 {
        buf[end - 1] = b'0' + (x as u8);
        end - 1
    } else if x < 100 {
        put_pair(x as usize, buf, end - 2);
        end - 2
    } else {
        // Exact for 0..=9999: 5243 / 2^19 = 0.01000022888.
        let hi = (x * 5243) >> 19;
        let lo = x - hi * 100;
        put_pair(lo as usize, buf, end - 2);
        if hi < 10 {
            buf[end - 3] = b'0' + (hi as u8);
            end - 3
        } else {
            put_pair(hi as usize, buf, end - 4);
            end - 4
        }
    }
}

#[inline(always)]
fn put_8digits_leading(x: u32, buf: &mut [u8], end: usize) -> usize {
    if x < 10_000 {
        return put_u16_leading(x, buf, end);
    }
    put_8digits_jeaiii(x, buf, end - 8);
    let mut s = end - 8;
    while buf[s] == b'0' {
        s += 1;
    }
    s
}

#[inline]
fn put_16digits(x: u64, buf: &mut [u8], pos: usize) {
    let hi = (x / 100_000_000) as u32;
    put_8digits_jeaiii(hi, buf, pos);
    put_8digits_jeaiii((x - u64::from(hi) * 100_000_000) as u32, buf, pos + 8);
}

#[inline(never)]
fn format_u64_buf(n: u64, buf: &mut [u8; 20]) -> &[u8] {
    let start = if n < 100_000_000 {
        put_8digits_leading(n as u32, buf, 20)
    } else if n < 10_000_000_000_000_000 {
        let hi = (n / 100_000_000) as u32;
        put_8digits_jeaiii((n - u64::from(hi) * 100_000_000) as u32, buf, 12);
        put_8digits_leading(hi, buf, 12)
    } else {
        let q2 = (n / 10_000_000_000_000_000) as u32;
        put_16digits(n - u64::from(q2) * 10_000_000_000_000_000, buf, 4);
        put_u16_leading(q2, buf, 4)
    };
    &buf[start..]
}

#[inline(never)]
fn format_u128_buf(n: u128, buf: &mut [u8; 40]) -> &[u8] {
    const P16: u128 = 10_000_000_000_000_000;
    if n <= u64::MAX as u128 {
        let mut b20 = [0u8; 20];
        let s = format_u64_buf(n as u64, &mut b20);
        let start = 40 - s.len();
        buf[start..].copy_from_slice(s);
        return &buf[start..];
    }
    let q1 = n / P16;
    put_16digits((n - q1 * P16) as u64, buf, 24);
    let start = if q1 < P16 {
        let mut b20 = [0u8; 20];
        let s = format_u64_buf(q1 as u64, &mut b20);
        let start = 24 - s.len();
        buf[start..24].copy_from_slice(s);
        start
    } else {
        let q2 = (q1 / P16) as u32;
        put_16digits((q1 - u128::from(q2) * P16) as u64, buf, 8);
        put_8digits_leading(q2, buf, 8)
    };
    &buf[start..]
}

pub(crate) trait AsciiSink {
    fn push_ascii(&mut self, b: u8);
    fn extend_ascii(&mut self, s: &[u8]);
    fn reserve_extra(&mut self, additional: usize);
}

impl AsciiSink for Vec<u8> {
    #[inline(always)]
    fn push_ascii(&mut self, b: u8) {
        self.push(b);
    }
    #[inline(always)]
    fn extend_ascii(&mut self, s: &[u8]) {
        self.extend_from_slice(s);
    }
    #[inline(always)]
    fn reserve_extra(&mut self, additional: usize) {
        self.reserve(additional);
    }
}

impl AsciiSink for String {
    #[inline(always)]
    fn push_ascii(&mut self, b: u8) {
        self.push(b as char);
    }
    #[inline(always)]
    fn extend_ascii(&mut self, s: &[u8]) {
        if let Ok(st) = core::str::from_utf8(s) {
            self.push_str(st);
        }
    }
    #[inline(always)]
    fn reserve_extra(&mut self, additional: usize) {
        self.reserve(additional);
    }
}

/// Appends decimal ASCII representation of `n` without allocation or hardware divisions.
#[inline]
pub(crate) fn write_u64_bytes<S: AsciiSink>(n: u64, out: &mut S) {
    let mut buf = [0u8; 20];
    out.extend_ascii(format_u64_buf(n, &mut buf));
}

/// Appends decimal ASCII representation of `v` without allocation or hardware divisions.
#[inline]
pub(crate) fn write_i64_bytes<S: AsciiSink>(v: i64, out: &mut S) {
    if v < 0 {
        out.push_ascii(b'-');
    }
    write_u64_bytes(v.unsigned_abs(), out);
}

/// Appends decimal ASCII representation of `v` without allocation.
#[inline]
pub(crate) fn write_i128_bytes<S: AsciiSink>(v: i128, out: &mut S) {
    if v < 0 {
        out.push_ascii(b'-');
    }
    let mut buf = [0u8; 40];
    out.extend_ascii(format_u128_buf(v.unsigned_abs(), &mut buf));
}

struct StackFmtBuf<const N: usize> {
    buf: [u8; N],
    len: usize,
}

impl<const N: usize> StackFmtBuf<N> {
    #[inline(always)]
    const fn new() -> Self {
        Self {
            buf: [0u8; N],
            len: 0,
        }
    }
    #[inline(always)]
    fn push(&mut self, b: u8) {
        self.buf[self.len] = b;
        self.len += 1;
    }
    #[inline(always)]
    fn ext(&mut self, s: &[u8]) {
        self.buf[self.len..self.len + s.len()].copy_from_slice(s);
        self.len += s.len();
    }
    #[inline(always)]
    fn zeros(&mut self, n: usize) {
        self.buf[self.len..self.len + n].fill(b'0');
        self.len += n;
    }
    #[inline(always)]
    fn as_slice(&self) -> &[u8] {
        &self.buf[..self.len]
    }
}

impl<const N: usize> fmt::Write for StackFmtBuf<N> {
    #[inline]
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let b = s.as_bytes();
        let take = b.len().min(N.saturating_sub(self.len));
        self.buf[self.len..self.len + take].copy_from_slice(&b[..take]);
        self.len += take;
        if take == b.len() {
            Ok(())
        } else {
            Err(fmt::Error)
        }
    }
}

#[inline]
fn put_ymd_buf<const N: usize>(y: i64, m: u32, d: u32, out: &mut StackFmtBuf<N>) {
    if y < 0 {
        out.push(b'-');
    }
    let ya = y.unsigned_abs();
    if ya < 10_000 {
        let y32 = ya as u32;
        let hi = (y32 * 5243) >> 19;
        let p = out.len;
        put_pair(hi as usize, &mut out.buf, p);
        put_pair((y32 - hi * 100) as usize, &mut out.buf, p + 2);
        out.len += 4;
    } else {
        let mut b20 = [0u8; 20];
        out.ext(format_u64_buf(ya, &mut b20));
    }
    let mut md = [b'-', 0, 0, b'-', 0, 0];
    put_pair(m as usize, &mut md, 1);
    put_pair(d as usize, &mut md, 4);
    out.ext(&md);
}

#[inline(never)]
fn format_date32_buf(days: i32, out: &mut StackFmtBuf<32>) {
    let (y, m, d) = civil_from_days_i64(i64::from(days));
    put_ymd_buf(y, m, d, out);
}

/// Appends ISO-8601 `YYYY-MM-DD` for `Date32`.
#[inline]
pub(crate) fn write_date32_bytes<S: AsciiSink>(days: i32, out: &mut S) {
    let mut sb = StackFmtBuf::<32>::new();
    format_date32_buf(days, &mut sb);
    out.extend_ascii(sb.as_slice());
}

/// Formats a `Date32` day offset since `1970-01-01` as ISO-8601 `YYYY-MM-DD`.
#[allow(dead_code)]
pub(crate) fn format_date32(days: i32, out: &mut String) {
    write_date32_bytes(days, out);
}

#[inline(never)]
fn format_timestamp64_buf(ticks: i64, unit_code: u8, tz_id: u16, out: &mut StackFmtBuf<48>) {
    let (tps, width): (i128, usize) = match unit_code {
        0 => (1, 0),
        1 => (1_000, 3),
        2 => (1_000_000, 6),
        _ => (1_000_000_000, 9),
    };
    let t = i128::from(ticks);
    let (secs, frac) = (t.div_euclid(tps), t.rem_euclid(tps) as u32);
    let (days, sod) = (
        secs.div_euclid(86_400) as i64,
        secs.rem_euclid(86_400) as u32,
    );
    let (y, mo, d) = civil_from_days_i64(days);
    put_ymd_buf(y, mo, d, out);
    let mut hms = [b'T', 0, 0, b':', 0, 0, b':', 0, 0];
    put_pair((sod / 3600) as usize, &mut hms, 1);
    put_pair(((sod % 3600) / 60) as usize, &mut hms, 4);
    put_pair((sod % 60) as usize, &mut hms, 7);
    out.ext(&hms);
    if frac > 0 && width > 0 {
        out.push(b'.');
        let hi = frac / 100_000_000;
        let mut d8 = [0u8; 8];
        put_8digits_jeaiii(frac - hi * 100_000_000, &mut d8, 0);
        if width == 9 {
            out.push(b'0' + hi as u8);
            out.ext(&d8);
        } else {
            out.ext(&d8[8 - width..8]);
        }
    }
    if tz_id != 0 {
        out.push(b'Z');
    }
}

/// Appends ISO-8601 `YYYY-MM-DDTHH:MM:SS[.frac][Z]` for `Timestamp64` using unit code
/// (`0 = s, 1 = ms, 2 = us, 3 = ns`) without requiring columnar feature flags.
#[allow(dead_code)]
#[inline]
pub(crate) fn write_timestamp64_raw_bytes<S: AsciiSink>(
    ticks: i64,
    unit_code: u8,
    tz_id: u16,
    out: &mut S,
) {
    let mut sb = StackFmtBuf::<48>::new();
    format_timestamp64_buf(ticks, unit_code, tz_id, &mut sb);
    out.extend_ascii(sb.as_slice());
}

/// Appends ISO-8601 `YYYY-MM-DDTHH:MM:SS[.frac][Z]` for `Timestamp64`.
#[cfg(feature = "__columnar")]
#[inline]
pub(crate) fn write_timestamp64_bytes<S: AsciiSink>(
    ticks: i64,
    unit: TimeUnit,
    tz_id: u16,
    out: &mut S,
) {
    let code = match unit {
        TimeUnit::Second => 0,
        TimeUnit::Millisecond => 1,
        TimeUnit::Microsecond => 2,
        TimeUnit::Nanosecond => 3,
    };
    write_timestamp64_raw_bytes(ticks, code, tz_id, out);
}

/// Formats a `Timestamp64` tick count as ISO-8601 `YYYY-MM-DDTHH:MM:SS[.frac][Z]`.
#[cfg(feature = "__columnar")]
#[allow(dead_code)]
pub(crate) fn format_timestamp64(ticks: i64, unit: TimeUnit, tz_id: u16, out: &mut String) {
    write_timestamp64_bytes(ticks, unit, tz_id, out);
}

#[inline(never)]
fn format_decimal128_buf(value: i128, scale: i8, out: &mut StackFmtBuf<176>) {
    if value < 0 {
        out.push(b'-');
    }
    let mut d40 = [0u8; 40];
    let digits = format_u128_buf(value.unsigned_abs(), &mut d40);
    if scale == 0 || (value == 0 && scale < 0) {
        out.ext(digits);
    } else if scale > 0 {
        let sc = scale as usize;
        if digits.len() <= sc {
            out.ext(b"0.");
            out.zeros(sc - digits.len());
            out.ext(digits);
        } else {
            let (int_p, frac_p) = digits.split_at(digits.len() - sc);
            out.ext(int_p);
            out.push(b'.');
            out.ext(frac_p);
        }
    } else {
        out.ext(digits);
        out.zeros(usize::from(scale.unsigned_abs()));
    }
}

/// Appends a scaled `i128` decimal value without heap allocation.
#[inline]
pub(crate) fn write_decimal128_bytes<S: AsciiSink>(value: i128, scale: i8, out: &mut S) {
    let mut sb = StackFmtBuf::<176>::new();
    format_decimal128_buf(value, scale, &mut sb);
    out.extend_ascii(sb.as_slice());
}

/// Formats a scaled `i128` decimal value without floating-point precision loss.
pub fn format_decimal128(value: i128, scale: i8, out: &mut String) {
    write_decimal128_bytes(value, scale, out);
}

#[inline]
fn try_format_short_decimal_buf(f: f64, abs: f64, out: &mut StackFmtBuf<48>) -> bool {
    let scaled = (abs * 1_000_000.0 + 0.5) as u64;
    if (scaled as f64) / 1_000_000.0 != abs {
        return false;
    }
    if f.is_sign_negative() {
        out.push(b'-');
    }
    let int_p = scaled / 1_000_000;
    let frac_p = (scaled - int_p * 1_000_000) as u32;
    let mut b20 = [0u8; 20];
    out.ext(format_u64_buf(int_p, &mut b20));
    if frac_p != 0 {
        let mut d8 = [0u8; 8];
        put_8digits_jeaiii(frac_p, &mut d8, 0);
        let mut end = 8usize;
        while end > 2 && d8[end - 1] == b'0' {
            end -= 1;
        }
        d8[1] = b'.';
        out.ext(&d8[1..end]);
    }
    true
}

#[inline(never)]
fn format_f64_json_buf(f: f64, out: &mut StackFmtBuf<48>) {
    if !f.is_finite() {
        out.ext(b"null");
    } else if f == 0.0 {
        out.push(b'0');
    } else {
        let abs = f.abs();
        if abs < 9_007_199_254_740_992.0 && (f as i64) as f64 == f {
            let v = f as i64;
            if v < 0 {
                out.push(b'-');
            }
            let mut b20 = [0u8; 20];
            out.ext(format_u64_buf(v.unsigned_abs(), &mut b20));
        } else if (1e-4..1e9).contains(&abs) && try_format_short_decimal_buf(f, abs, out) {
        } else if !(1e-4..1e21).contains(&abs) {
            let mut tmp = StackFmtBuf::<40>::new();
            let _ = write!(tmp, "{f:e}");
            let b = tmp.as_slice();
            if let Some(ep) = b.iter().position(|&c| c == b'e') {
                out.ext(&b[..=ep]);
                if b.get(ep + 1).is_some_and(|&c| c != b'-') {
                    out.push(b'+');
                }
                out.ext(&b[ep + 1..]);
            } else {
                out.ext(b);
            }
        } else {
            let _ = write!(out, "{f}");
        }
    }
}

/// Appends an IEEE-754 `f64` in canonical JSON/jq notation (zero heap alloc).
#[inline]
pub(crate) fn write_f64_json_bytes<S: AsciiSink>(f: f64, out: &mut S) {
    let mut sb = StackFmtBuf::<48>::new();
    format_f64_json_buf(f, &mut sb);
    out.extend_ascii(sb.as_slice());
}

/// Appends a finite `f64` matching Rust's `Display` (`{f}`) directly into `out` (zero heap alloc).
#[inline(never)]
pub(crate) fn write_f64_display_bytes(f: f64, out: &mut Vec<u8>) {
    if f == 0.0 {
        out.extend_from_slice(if f.is_sign_negative() { b"-0" } else { b"0" });
        return;
    }
    let abs = f.abs();
    if abs < 9_007_199_254_740_992.0 && (f as i64) as f64 == f {
        write_i64_bytes(f as i64, out);
        return;
    }
    let mut sb = StackFmtBuf::<48>::new();
    if (1e-6..1e9).contains(&abs) && try_format_short_decimal_buf(f, abs, &mut sb) {
        out.extend_from_slice(sb.as_slice());
        return;
    }
    struct VecFmt<'a>(&'a mut Vec<u8>);
    impl fmt::Write for VecFmt<'_> {
        #[inline]
        fn write_str(&mut self, s: &str) -> fmt::Result {
            self.0.extend_from_slice(s.as_bytes());
            Ok(())
        }
    }
    let _ = write!(VecFmt(out), "{f}");
}

/// Formats an IEEE-754 `f64` in canonical JSON/jq notation (`null` for non-finite values).
#[cfg(test)]
fn format_f64_json(f: f64, out: &mut String) {
    write_f64_json_bytes(f, out);
}

/// Encodes `input` bytes using lowercase hexadecimal into `out`.
#[allow(dead_code)]
pub(crate) fn encode_hex_lower(input: &[u8], out: &mut String) {
    const H: &[u8; 16] = b"0123456789abcdef";
    out.reserve(input.len().saturating_mul(2));
    for &b in input {
        out.push(H[(b >> 4) as usize] as char);
        out.push(H[(b & 0xF) as usize] as char);
    }
}

/// Encodes `input` bytes using standard RFC 4648 Base64 into `out`.
#[allow(dead_code)]
pub(crate) fn encode_base64_std(input: &[u8], out: &mut String) {
    const TBL: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let (chunks, rem) = input.as_chunks::<3>();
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
#[allow(dead_code)]
pub(crate) fn write_quoted_escaped_str(s: &[u8], quote: u8, ascii: bool, out: &mut Vec<u8>) {
    write_quoted_escaped_str_sink(s, quote, ascii, out);
}

pub(crate) fn write_quoted_escaped_str_sink<S: AsciiSink>(
    s: &[u8],
    quote: u8,
    ascii: bool,
    out: &mut S,
) {
    out.push_ascii(quote);
    let mut i = crate::kern::write::find_json_escape_ascii(s, quote);
    if i == s.len() {
        out.extend_ascii(s);
        out.push_ascii(quote);
        return;
    }
    out.reserve_extra(s.len().saturating_add(4));
    let mut start = 0usize;
    while i < s.len() {
        let c = s[i];
        if c < 0x80 {
            if start < i {
                out.extend_ascii(&s[start..i]);
            }
            write_ctrl_escape(c, quote, out);
            i += 1;
            start = i;
            i += crate::kern::write::find_json_escape_ascii(&s[i..], quote);
        } else {
            if start < i {
                out.extend_ascii(&s[start..i]);
            }
            write_escaped_non_ascii_tail(&s[i..], quote, ascii, out);
            out.push_ascii(quote);
            return;
        }
    }
    if start < s.len() {
        out.extend_ascii(&s[start..]);
    }
    out.push_ascii(quote);
}

#[inline(never)]
fn write_escaped_non_ascii_tail<S: AsciiSink>(tail: &[u8], quote: u8, ascii: bool, out: &mut S) {
    let valid_utf8 = !ascii && crate::kern::utf8::validate_utf8(tail);
    let ascii_str = if ascii {
        core::str::from_utf8(tail).ok()
    } else {
        None
    };
    let find = |sl: &[u8]| {
        if valid_utf8 {
            crate::kern::write::find_json_escape_utf8(sl, quote)
        } else {
            crate::kern::write::find_json_escape_ascii(sl, quote)
        }
    };
    let (mut start, mut i) = (0usize, find(tail));
    while i < tail.len() {
        if start < i {
            out.extend_ascii(&tail[start..i]);
        }
        let c = tail[i];
        if c < 0x80 {
            write_ctrl_escape(c, quote, out);
            i += 1;
        } else if let Some(valid) = ascii_str {
            let ch = valid[i..].chars().next().unwrap_or('\u{FFFD}');
            for u in ch.encode_utf16(&mut [0u16; 2]) {
                write_hex4(*u, out);
            }
            i += ch.len_utf8();
        } else {
            write_hex4(u16::from(c), out);
            i += 1;
        }
        start = i;
        i += find(&tail[i..]);
    }
    if start < tail.len() {
        out.extend_ascii(&tail[start..]);
    }
}

/// Writes UTF-8 bytes `s` as a double-quoted RFC 8259 JSON string into `out`.
#[inline]
pub fn write_json_escaped_str(s: &[u8], ascii: bool, out: &mut Vec<u8>) {
    write_quoted_escaped_str_sink(s, b'"', ascii, out);
}

#[allow(dead_code)]
#[inline]
pub(crate) fn write_json_escaped_str_sink<S: AsciiSink>(s: &[u8], ascii: bool, out: &mut S) {
    write_quoted_escaped_str_sink(s, b'"', ascii, out);
}

#[inline]
fn write_ctrl_escape<S: AsciiSink>(c: u8, quote: u8, out: &mut S) {
    match c {
        x if x == quote => out.extend_ascii(&[b'\\', quote]),
        b'\\' => out.extend_ascii(b"\\\\"),
        0x08 => out.extend_ascii(b"\\b"),
        0x0c => out.extend_ascii(b"\\f"),
        b'\n' => out.extend_ascii(b"\\n"),
        b'\r' => out.extend_ascii(b"\\r"),
        b'\t' => out.extend_ascii(b"\\t"),
        _ => write_hex4(u16::from(c), out),
    }
}

#[inline]
fn write_hex4<S: AsciiSink>(v: u16, out: &mut S) {
    const H: &[u8; 16] = b"0123456789abcdef";
    out.extend_ascii(&[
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

const JSON_FLUSH_THRESHOLD: usize = 16 * 1024;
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
    allow_non_finite: bool,
    binary_format: BinaryFormat,
    pub(crate) show_tags: bool,
}

#[allow(dead_code)]
impl<'a> JsonSink<'a> {
    pub(crate) fn with_buffers(
        out: &'a mut dyn ByteWrite,
        opts: &WriteOptions,
        color: Option<&'a ColorPalette>,
        spaced: bool,
        mut buf: Vec<u8>,
        mut tmp: String,
    ) -> Self {
        buf.clear();
        tmp.clear();
        if !spaced && buf.capacity() < JSON_FLUSH_THRESHOLD {
            buf.reserve(JSON_FLUSH_THRESHOLD - buf.capacity());
        }
        Self {
            out,
            buf,
            tmp,
            written: 0,
            color,
            compact: opts.compact || spaced,
            spaced,
            indent: opts.indent,
            tab: opts.tab,
            sort_keys: opts.sort_keys,
            ascii: opts.ascii,
            allow_non_finite: opts.allow_non_finite,
            binary_format: opts.binary_format,
            show_tags: opts.show_tags,
        }
    }

    #[inline]
    pub(crate) fn set_allow_non_finite(&mut self, allow: bool) {
        self.allow_non_finite = allow;
    }

    pub(crate) fn into_buffers(self) -> (Vec<u8>, String) {
        (self.buf, self.tmp)
    }

    pub(crate) fn new(
        out: &'a mut dyn ByteWrite,
        opts: &WriteOptions,
        color: Option<&'a ColorPalette>,
        spaced: bool,
    ) -> Self {
        Self::with_buffers(out, opts, color, spaced, Vec::new(), String::new())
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

    pub(crate) fn compact_direct(out: &'a mut dyn ByteWrite) -> Self {
        let mut s = Self::compact_to(out, true);
        s.spaced = false;
        s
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

    #[inline]
    pub(crate) fn push_i64(&mut self, v: i64) -> Result<(), WriteError> {
        self.emit_in_color(C_NUM, |buf| write_i64_bytes(v, buf))
    }

    #[inline]
    pub(crate) fn push_u64(&mut self, v: u64) -> Result<(), WriteError> {
        self.emit_in_color(C_NUM, |buf| write_u64_bytes(v, buf))
    }

    #[inline]
    pub(crate) fn push_i128(&mut self, v: i128) -> Result<(), WriteError> {
        self.emit_in_color(C_NUM, |buf| write_i128_bytes(v, buf))
    }

    #[inline]
    pub(crate) fn push_decimal128(&mut self, value: i128, scale: i8) -> Result<(), WriteError> {
        self.emit_in_color(C_NUM, |buf| write_decimal128_bytes(value, scale, buf))
    }

    #[inline]
    pub(crate) fn push_date32(&mut self, days: i32) -> Result<(), WriteError> {
        self.emit_in_color(C_STR, |buf| {
            buf.push(b'"');
            write_date32_bytes(days, buf);
            buf.push(b'"');
        })
    }

    #[cfg(feature = "__columnar")]
    #[inline]
    pub(crate) fn push_timestamp64(
        &mut self,
        ticks: i64,
        unit: TimeUnit,
        tz_id: u16,
    ) -> Result<(), WriteError> {
        self.emit_in_color(C_STR, |buf| {
            buf.push(b'"');
            write_timestamp64_bytes(ticks, unit, tz_id, buf);
            buf.push(b'"');
        })
    }

    #[inline]
    pub(crate) fn push_f64(&mut self, f: f64) -> Result<(), WriteError> {
        if !f.is_finite() {
            if self.allow_non_finite {
                return self.push_colored(
                    C_NUM,
                    if f.is_nan() {
                        b"NaN"
                    } else if f.is_sign_negative() {
                        b"-Infinity"
                    } else {
                        b"Infinity"
                    },
                );
            }
            return self.push_colored(C_NULL, b"null");
        }
        self.emit_in_color(C_NUM, |buf| write_f64_json_bytes(f, buf))
    }

    #[inline]
    pub(crate) fn push_binary(&mut self, raw: &[u8]) -> Result<(), WriteError> {
        match self.binary_format {
            BinaryFormat::Base64 => self.push_tmp(C_STR, true, |s| encode_base64_std(raw, s)),
            BinaryFormat::Hex => self.push_tmp(C_STR, true, |s| encode_hex_lower(raw, s)),
        }
    }

    #[inline]
    pub(crate) fn push_f64_display(&mut self, f: f64) -> Result<(), WriteError> {
        self.emit_in_color(C_NUM, |buf| write_f64_display_bytes(f, buf))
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

#[cfg(any(
    feature = "fmt-json",
    feature = "fmt-yaml",
    feature = "fmt-xml",
    feature = "fmt-binary"
))]
pub(crate) fn find_first_elem(tape: &TreeTape<'_>, doc_idx: usize) -> Option<usize> {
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

/// Emits all `FactKind::Comment` facts attached to `idx` as indented line comments (`inline = false`)
/// or trailing inline comments (`inline = true`). Returns `true` if at least one line was written.
#[cfg(feature = "fmt-config")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_comments_with(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    idx: usize,
    prefix: &[u8],
    keep_prefixes: &[&[u8]],
    inline: bool,
    mut push_indent: impl FnMut(&mut Vec<u8>),
    out: &mut Vec<u8>,
) -> bool {
    let (Some(f), Ok(ni)) = (facts, u32::try_from(idx)) else {
        return false;
    };
    let (src, mut wrote) = (tape.src(), false);
    for e in f.facts_for(ni) {
        if let crate::model::facts::FactKind::Comment(sp) = e.kind
            && let Some(raw) = f.resolve_span(sp, src)
            && !raw.is_empty()
        {
            for (li, line) in raw.split(|&b| b == b'\n').enumerate() {
                let line = line.strip_suffix(b"\r").unwrap_or(line);
                if inline {
                    if !wrote {
                        out.push(b' ');
                    } else {
                        out.push(b'\n');
                        push_indent(out);
                    }
                } else {
                    push_indent(out);
                }
                if li > 0 || !keep_prefixes.iter().any(|p| line.starts_with(p)) {
                    out.extend_from_slice(prefix);
                }
                for &b in line {
                    out.push(if (b < 0x20 && b != b'\t') || b == 0x7F {
                        b' '
                    } else {
                        b
                    });
                }
                if !inline {
                    out.push(b'\n');
                }
                wrote = true;
            }
        }
    }
    wrote
}

#[cfg(any(feature = "fmt-binary", feature = "fmt-yaml"))]
#[allow(clippy::type_complexity)]
pub(crate) fn collect_markup_element<'a>(
    tape: &'a TreeTape<'a>,
    idx: usize,
    collect_attrs: bool,
    fallback_tag: Option<&'a [u8]>,
    scratch: &mut Vec<u8>,
) -> (
    Vec<(String, &'a [u8])>,
    Vec<(&'a [u8], Vec<usize>)>,
    Vec<u8>,
    bool,
) {
    let nodes = tape.nodes();
    let end = idx
        .saturating_add(nodes.get(idx).map_or(0, |n| n.n() as usize))
        .min(nodes.len());
    let (mut attrs, mut children, mut text, mut has_comment) = (
        Vec::<(String, &'a [u8])>::new(),
        Vec::<(&'a [u8], Vec<usize>)>::new(),
        Vec::<u8>::new(),
        false,
    );
    let mut tag_index: Option<alloc::collections::BTreeMap<&'a [u8], usize>> = None;
    let mut cur = idx + 2;
    while cur < end {
        let n = nodes[cur];
        match n.kind() {
            Some(NodeKind::String) if n.role() == Some(NodeRole::Key) => {
                if collect_attrs && cur + 1 < end && nodes[cur + 1].kind() == Some(NodeKind::Attr) {
                    let k = alloc::format!("@{}", tape.decode_string_lossy(n, scratch));
                    attrs.push((k, tape.raw_bytes(nodes[cur + 1]).unwrap_or(&[])));
                }
                cur += 2;
            }
            Some(NodeKind::Element) => {
                if let Some(tag) = nodes
                    .get(cur + 1)
                    .and_then(|tn| tape.raw_bytes(*tn))
                    .or(fallback_tag)
                {
                    if let Some(map) = tag_index.as_mut() {
                        if let Some(&pos) = map.get(tag) {
                            children[pos].1.push(cur);
                        } else {
                            let pos = children.len();
                            children.push((tag, alloc::vec![cur]));
                            map.insert(tag, pos);
                        }
                    } else if let Some((_, list)) = children.iter_mut().find(|(t, _)| *t == tag) {
                        list.push(cur);
                    } else {
                        children.push((tag, alloc::vec![cur]));
                        if children.len() == 16 {
                            let mut map = alloc::collections::BTreeMap::new();
                            for (i, &(t, _)) in children.iter().enumerate() {
                                map.insert(t, i);
                            }
                            tag_index = Some(map);
                        }
                    }
                }
                cur = tape.next_sibling(cur);
            }
            Some(NodeKind::Text) if !n.is_ws_only() => {
                if let Some(raw) = tape.raw_bytes(n) {
                    text.extend_from_slice(raw);
                }
                cur += 1;
            }
            Some(NodeKind::Comment) => {
                has_comment = true;
                cur += 1;
            }
            _ => cur = tape.next_sibling(cur),
        }
    }
    (attrs, children, text, has_comment)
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
#[inline]
pub(crate) fn decode_tape_str_bytes<'a>(
    tape: &'a TreeTape<'_>,
    node: crate::model::Node,
    buf: &'a mut Vec<u8>,
) -> &'a [u8] {
    if (node.flags() & node_flags::NEEDS_DECODE) == 0 {
        tape.raw_bytes(node).unwrap_or(&[])
    } else {
        buf.clear();
        let _ = tape.decode_string(node, buf);
        buf.as_slice()
    }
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
    } else {
        sink.push_json_str(decode_tape_str_bytes(tape, node, scratch), slot)
    }
}

/// Comment emission callback used by extended JSON writers (JSONC/JSON5) inside
/// [`write_tape_json_with_facts`].
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
pub(crate) type CommentEmitFn =
    fn(&TreeTape<'_>, &TreeFacts, usize, usize, &mut JsonSink<'_>, bool) -> Result<(), WriteError>;

/// Canonical [`TreeTape`] (JSON, YAML, XML) to JSON serializer shared by
/// `JsonWriter` (`strict = false`) and CST JSON export (`strict = true`).
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
enum TapeAct<'a> {
    Val(usize, usize),
    RawVal(usize, usize),
    Elem(usize, usize),
    Arr(usize, usize, usize, bool),
    Obj(usize, usize, usize, bool),
    ObjKey(usize, usize, usize, bool),
    Key(Cow<'a, [u8]>, usize, bool),
    Str(Cow<'a, [u8]>),
    Open(usize, &'static [u8]),
    Sep(usize, usize),
    Close(usize, &'static [u8], usize),
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
#[inline]
fn tape_key_bytes<'a>(
    tape: &'a TreeTape<'_>,
    kn: crate::model::Node,
    buf: &'a mut Vec<u8>,
) -> &'a [u8] {
    match kn.kind() {
        Some(NodeKind::Null) => b"null",
        Some(NodeKind::True) => b"true",
        Some(NodeKind::False) => b"false",
        Some(NodeKind::Int) => {
            buf.clear();
            write_i64_bytes(kn.lo() as i64, buf);
            buf.as_slice()
        }
        Some(NodeKind::Uint) => {
            buf.clear();
            write_u64_bytes(kn.lo(), buf);
            buf.as_slice()
        }
        Some(NodeKind::Float) => {
            let f = f64::from_bits(kn.lo());
            if f.is_nan() {
                b"NaN"
            } else if f.is_infinite() {
                if f.is_sign_negative() {
                    b"-Infinity"
                } else {
                    b"Infinity"
                }
            } else {
                buf.clear();
                write_f64_json_bytes(f, buf);
                buf.as_slice()
            }
        }
        Some(NodeKind::Date32) => {
            buf.clear();
            write_date32_bytes(kn.lo() as i32, buf);
            buf.as_slice()
        }
        #[cfg(feature = "__columnar")]
        Some(NodeKind::Timestamp64) => {
            buf.clear();
            let unit = match (kn.n() >> 16) & 3 {
                0 => TimeUnit::Second,
                1 => TimeUnit::Millisecond,
                2 => TimeUnit::Microsecond,
                _ => TimeUnit::Nanosecond,
            };
            write_timestamp64_bytes(kn.lo() as i64, unit, (kn.n() & 0xFFFF) as u16, buf);
            buf.as_slice()
        }
        Some(NodeKind::Decimal64) => {
            buf.clear();
            write_decimal128_bytes(
                i128::from(kn.lo() as i64),
                ((kn.n() >> 8) & 0xFF) as i8,
                buf,
            );
            buf.as_slice()
        }
        _ => decode_tape_str_bytes(tape, kn, buf),
    }
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
#[inline]
fn tape_keys_eq(
    tape: &TreeTape<'_>,
    a: crate::model::Node,
    b: crate::model::Node,
    s1: &mut Vec<u8>,
    s2: &mut Vec<u8>,
) -> bool {
    if a.kind() == Some(NodeKind::String)
        && b.kind() == Some(NodeKind::String)
        && ((a.flags() | b.flags()) & node_flags::NEEDS_DECODE) == 0
    {
        tape.raw_bytes(a) == tape.raw_bytes(b)
    } else {
        tape_key_bytes(tape, a, s1) == tape_key_bytes(tape, b, s2)
    }
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
fn emit_strict_key(
    tape: &TreeTape<'_>,
    kn: crate::model::Node,
    sink: &mut JsonSink<'_>,
    scratch: &mut Vec<u8>,
) -> Result<(), WriteError> {
    match kn.kind() {
        Some(NodeKind::String) => {
            scratch.clear();
            if !matches!(tape.decode_string(kn, scratch), Some(Ok(()))) {
                return Err(WriteError::BadOption("syntax"));
            }
            emit_checked_str(scratch, C_FIELD, true, sink)
        }
        Some(NodeKind::Number) => {
            let b = tape.raw_bytes(kn).ok_or(WriteError::BadOption("target"))?;
            emit_checked_str(b, C_FIELD, true, sink)
        }
        Some(NodeKind::True) => emit_checked_str(b"true", C_FIELD, true, sink),
        Some(NodeKind::False) => emit_checked_str(b"false", C_FIELD, true, sink),
        Some(NodeKind::Null) => emit_checked_str(b"null", C_FIELD, true, sink),
        _ => Err(WriteError::UnsupportedValue("unspellable key")),
    }
}

/// Reusable generation-stamped open-addressed table for O(K) object duplicate-key detection.
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
struct KeyDedupTable {
    slots: Vec<(u32, u32)>,
    epoch: u32,
    seed: u64,
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
impl KeyDedupTable {
    #[inline]
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            epoch: 0,
            seed: crate::model::columnar::hash::DEFAULT_HASH_SEED ^ 0x5752_4954,
        }
    }

    #[inline]
    fn reset(&mut self, min_entries: usize) {
        let need = min_entries.max(16).saturating_mul(2).next_power_of_two();
        if self.slots.len() < need {
            self.slots.clear();
            self.slots.resize(need, (0, 0));
            self.epoch = 1;
        } else {
            self.epoch = self.epoch.wrapping_add(1);
            if self.epoch == 0 {
                self.slots.fill((0, 0));
                self.epoch = 1;
            }
        }
    }

    #[inline]
    fn hash_key(&self, tape: &TreeTape<'_>, kn: crate::model::Node, s: &mut Vec<u8>) -> u64 {
        crate::model::columnar::hash::hash_bytes(tape_key_bytes(tape, kn, s), self.seed)
    }

    #[inline]
    fn insert_unchecked(&mut self, h: u64, val: u32) {
        let mask = self.slots.len() - 1;
        let mut slot = (h as usize) & mask;
        while self.slots[slot].0 == self.epoch {
            slot = (slot + 1) & mask;
        }
        self.slots[slot] = (self.epoch, val);
    }

    /// Probes for `kn`; inserts `new_val` if absent and returns `None`, else returns `Some(existing)`.
    #[inline]
    fn probe_or_insert(
        &mut self,
        tape: &TreeTape<'_>,
        kn: crate::model::Node,
        new_val: u32,
        key_for_slot: impl Fn(u32) -> usize,
        s1: &mut Vec<u8>,
        s2: &mut Vec<u8>,
    ) -> Option<u32> {
        let h = self.hash_key(tape, kn, s1);
        let mask = self.slots.len() - 1;
        let mut slot = (h as usize) & mask;
        let nodes = tape.nodes();
        loop {
            let (g, existing) = self.slots[slot];
            if g != self.epoch {
                self.slots[slot] = (self.epoch, new_val);
                return None;
            }
            if tape_keys_eq(tape, nodes[key_for_slot(existing)], kn, s1, s2) {
                return Some(existing);
            }
            slot = (slot + 1) & mask;
        }
    }

    /// Returns `true` if object `idx..end` has no duplicate keys (O(K), zero heap alloc for `<= 8`
    /// keys and O(1) epoch reset for wide objects).
    fn is_unique_object(
        &mut self,
        tape: &TreeTape<'_>,
        idx: usize,
        end: usize,
        s1: &mut Vec<u8>,
        s2: &mut Vec<u8>,
    ) -> bool {
        let nodes = tape.nodes();
        let (mut ki, mut small, mut n_small) = (idx + 1, [(0u64, 0usize); 8], 0usize);
        while ki < end && n_small < 8 {
            let vi = tape.next_sibling(ki);
            if vi >= end {
                return true;
            }
            let next_ki = tape.next_sibling(vi);
            if n_small == 0 && next_ki >= end {
                return true;
            }
            let kn = nodes[ki];
            let h = self.hash_key(tape, kn, s1);
            if small[..n_small]
                .iter()
                .any(|&(ph, pki)| ph == h && tape_keys_eq(tape, nodes[pki], kn, s1, s2))
            {
                return false;
            }
            small[n_small] = (h, ki);
            n_small += 1;
            ki = next_ki;
        }
        if ki >= end {
            return true;
        }
        let hint = tape.container_len(idx as u32).unwrap_or(0) as usize;
        self.reset(hint.max(16));
        for &(h, pki) in &small[..n_small] {
            self.insert_unchecked(h, pki as u32);
        }
        let mut inserted = n_small;
        while ki < end {
            let vi = tape.next_sibling(ki);
            if vi >= end {
                break;
            }
            if inserted * 2 >= self.slots.len() {
                self.reset(inserted * 2);
                let mut rki = idx + 1;
                while rki < ki {
                    let rvi = tape.next_sibling(rki);
                    let rh = self.hash_key(tape, nodes[rki], s1);
                    self.insert_unchecked(rh, rki as u32);
                    rki = tape.next_sibling(rvi);
                }
            }
            if self
                .probe_or_insert(tape, nodes[ki], ki as u32, |v| v as usize, s1, s2)
                .is_some()
            {
                return false;
            }
            inserted += 1;
            ki = tape.next_sibling(vi);
        }
        true
    }

    /// Collects deduplicated `(key_idx, val_idx)` pairs in first-key order (last value wins) in O(K).
    fn collect_dedup_pairs(
        &mut self,
        tape: &TreeTape<'_>,
        idx: usize,
        end: usize,
        s1: &mut Vec<u8>,
        s2: &mut Vec<u8>,
    ) -> Vec<(usize, usize)> {
        let nodes = tape.nodes();
        let hint = tape.container_len(idx as u32).unwrap_or(0) as usize;
        let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(hint.min(1024));
        self.reset(hint.max(16));
        let mut ki = idx + 1;
        while ki < end {
            let vi = tape.next_sibling(ki);
            if vi >= end {
                break;
            }
            if pairs.len() * 2 >= self.slots.len() {
                self.reset(pairs.len() * 2);
                for (pos, &(pki, _)) in pairs.iter().enumerate() {
                    let rh = self.hash_key(tape, nodes[pki], s1);
                    self.insert_unchecked(rh, pos as u32);
                }
            }
            let new_pos = pairs.len() as u32;
            match self.probe_or_insert(tape, nodes[ki], new_pos, |p| pairs[p as usize].0, s1, s2) {
                Some(pos) => pairs[pos as usize].1 = vi,
                None => pairs.push((ki, vi)),
            }
            ki = tape.next_sibling(vi);
        }
        pairs
    }
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
#[inline]
fn emit_tape_scalar(
    tape: &TreeTape<'_>,
    idx: usize,
    strict: bool,
    sink: &mut JsonSink<'_>,
    scratch: &mut Vec<u8>,
) -> Result<bool, WriteError> {
    let Some(&node) = tape.nodes().get(idx) else {
        if strict {
            return Err(WriteError::BadOption("target"));
        }
        sink.push_colored(C_NULL, b"null")?;
        return Ok(true);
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
                sink.push_f64_display(f)?;
            } else {
                sink.push_f64(f)?;
            }
        }
        Some(NodeKind::String) => emit_tape_str(tape, node, C_STR, strict, sink, scratch)?,
        Some(NodeKind::Array | NodeKind::Object) => return Ok(false),
        Some(NodeKind::Document | NodeKind::Element) if !strict => return Ok(false),
        Some(NodeKind::Int) if !strict => sink.push_i64(node.lo() as i64)?,
        Some(NodeKind::Uint) if !strict => sink.push_u64(node.lo())?,
        Some(NodeKind::Date32) if !strict => sink.push_date32(node.lo() as i32)?,
        #[cfg(feature = "__columnar")]
        Some(NodeKind::Timestamp64) if !strict => {
            let unit = match (node.n() >> 16) & 3 {
                0 => TimeUnit::Second,
                1 => TimeUnit::Millisecond,
                2 => TimeUnit::Microsecond,
                _ => TimeUnit::Nanosecond,
            };
            sink.push_timestamp64(node.lo() as i64, unit, (node.n() & 0xFFFF) as u16)?;
        }
        Some(NodeKind::Decimal64) if !strict => {
            sink.push_decimal128(i128::from(node.lo() as i64), ((node.n() >> 8) & 0xFF) as i8)?
        }
        Some(NodeKind::Bytes) if !strict => {
            sink.push_binary(tape.raw_bytes(node).unwrap_or(&[]))?;
        }
        Some(NodeKind::Text | NodeKind::Attr) if !strict => {
            sink.push_json_str(decode_tape_str_bytes(tape, node, scratch), C_STR)?;
        }
        _ if strict => return Err(WriteError::UnsupportedValue("unspellable node")),
        _ => sink.push_colored(C_NULL, b"null")?,
    }
    Ok(true)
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

/// Streams the JSON representation of the [`TreeTape`] subtree rooted at `root_idx` directly
/// to `out` honoring `opts` (indentation, key sorting, color, ASCII, raw/join/NUL framing)
/// without cloning into an intermediate `ScalarValue`.
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
pub fn write_tape_json_at(
    tape: &TreeTape<'_>,
    root_idx: usize,
    opts: &WriteOptions,
    out: &mut dyn ByteWrite,
) -> Result<WriteReport, WriteError> {
    if opts.indent > 7 {
        return Err(WriteError::BadOption("indent must be between 0 and 7"));
    }
    let pal = opts
        .color
        .then(|| ColorPalette::from_opt(opts.jq_colors.as_deref()));
    let mut sink = JsonSink::new(out, opts, pal.as_ref(), false);
    if opts.framing == Some(RecordFraming::RecordSeparator) {
        sink.push_byte(0x1E)?;
    }
    let mut scratch = Vec::new();
    let raw_out = opts.raw_output || opts.join_output || opts.nul_terminated;
    if raw_out
        && let Some(&node) = tape.nodes().get(root_idx)
        && node.kind() == Some(NodeKind::String)
    {
        let raw = decode_tape_str_bytes(tape, node, &mut scratch);
        if opts.nul_terminated && raw.contains(&0) {
            return Err(WriteError::UnsupportedValue(
                "cannot write string containing NUL byte with --raw-output0",
            ));
        }
        sink.push_bytes(raw)?;
    } else {
        write_tape_json_at_inner(tape, root_idx, &mut sink, &mut scratch, false, None, None)?;
    }
    if opts.nul_terminated {
        sink.push_byte(0)?;
    } else if !opts.join_output {
        sink.push_byte(b'\n')?;
    }
    sink.flush_buf()?;
    Ok(WriteReport {
        bytes_written: sink.written,
        dropped_facts: FactMask::NONE,
    })
}

/// Canonical iterative [`TreeTape`] (JSON, YAML, XML) to JSON serializer shared by
/// `JsonWriter` (`strict = false`) and CST JSON export (`strict = true`).
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
#[allow(dead_code)]
pub(crate) fn write_tape_json(
    tape: &TreeTape<'_>,
    sink: &mut JsonSink<'_>,
    scratch: &mut Vec<u8>,
    strict: bool,
) -> Result<(), WriteError> {
    write_tape_json_at_inner(tape, 0, sink, scratch, strict, None, None)
}

/// [`TreeTape`] to JSON serializer with optional [`TreeFacts`] for JSONC/JSON5 comments and
/// `show_tags` tag wrapping, falling straight through to the zero-allocation recursive fast path
/// when no comments, tags, or key sorting are active.
#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
#[allow(dead_code)]
pub(crate) fn write_tape_json_with_facts(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    comment_fn: Option<CommentEmitFn>,
    sink: &mut JsonSink<'_>,
    scratch: &mut Vec<u8>,
) -> Result<(), WriteError> {
    write_tape_json_at_inner(tape, 0, sink, scratch, false, facts, comment_fn)
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
fn write_tape_json_fast_rec(
    tape: &TreeTape<'_>,
    idx: usize,
    depth: usize,
    sink: &mut JsonSink<'_>,
    scratch: &mut Vec<u8>,
    scratch2: &mut Vec<u8>,
    dedup: &mut KeyDedupTable,
) -> Result<(), WriteError> {
    if emit_tape_scalar(tape, idx, false, sink, scratch)? {
        return Ok(());
    }
    let nodes = tape.nodes();
    let node = nodes[idx];
    if depth >= 16 {
        return write_tape_json_iter(
            tape, idx, depth, sink, scratch, scratch2, dedup, false, None, None,
        );
    }
    match node.kind() {
        Some(NodeKind::Array) => {
            let end = idx.saturating_add(node.n() as usize).min(nodes.len());
            let mut cur = idx + 1;
            if cur >= end {
                return sink.push_colored(C_ARR, b"[]");
            }
            sink.push_colored(C_ARR, b"[")?;
            let mut first = true;
            while cur < end {
                if !first {
                    sink.push_colored(C_ARR, sink.comma())?;
                }
                first = false;
                sink.push_indent(depth + 1)?;
                write_tape_json_fast_rec(tape, cur, depth + 1, sink, scratch, scratch2, dedup)?;
                cur = tape.next_sibling(cur);
            }
            sink.push_indent(depth)?;
            sink.push_colored(C_ARR, b"]")
        }
        Some(NodeKind::Object) => {
            let end = idx.saturating_add(node.n() as usize).min(nodes.len());
            let mut ki = idx + 1;
            if ki >= end {
                return sink.push_colored(C_OBJ, b"{}");
            }
            if !dedup.is_unique_object(tape, idx, end, scratch, scratch2) {
                return write_tape_json_iter(
                    tape, idx, depth, sink, scratch, scratch2, dedup, false, None, None,
                );
            }
            sink.push_colored(C_OBJ, b"{")?;
            let mut first = true;
            while ki < end {
                let vi = tape.next_sibling(ki);
                if vi >= end {
                    break;
                }
                if !first {
                    sink.push_colored(C_OBJ, sink.comma())?;
                }
                first = false;
                sink.push_indent(depth + 1)?;
                sink.push_json_str(tape_key_bytes(tape, nodes[ki], scratch), C_FIELD)?;
                sink.push_colored(C_OBJ, sink.colon())?;
                write_tape_json_fast_rec(tape, vi, depth + 1, sink, scratch, scratch2, dedup)?;
                ki = tape.next_sibling(vi);
            }
            sink.push_indent(depth)?;
            sink.push_colored(C_OBJ, b"}")
        }
        _ => write_tape_json_iter(
            tape, idx, depth, sink, scratch, scratch2, dedup, false, None, None,
        ),
    }
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
fn write_tape_json_at_inner(
    tape: &TreeTape<'_>,
    root_idx: usize,
    sink: &mut JsonSink<'_>,
    scratch: &mut Vec<u8>,
    strict: bool,
    facts: Option<&TreeFacts>,
    comment_fn: Option<CommentEmitFn>,
) -> Result<(), WriteError> {
    let nodes = tape.nodes();
    if nodes.get(root_idx).is_none() {
        return if strict {
            Ok(())
        } else {
            sink.push_colored(C_NULL, b"null")
        };
    }
    let mut dedup = KeyDedupTable::new();
    let mut scratch2: Vec<u8> = Vec::new();
    let needs_facts = facts.is_some() && (comment_fn.is_some() || sink.show_tags);
    if !strict && !sink.sort_keys && !needs_facts {
        return write_tape_json_fast_rec(
            tape,
            root_idx,
            0,
            sink,
            scratch,
            &mut scratch2,
            &mut dedup,
        );
    }
    write_tape_json_iter(
        tape,
        root_idx,
        0,
        sink,
        scratch,
        &mut scratch2,
        &mut dedup,
        strict,
        facts,
        comment_fn,
    )
}

#[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
#[allow(clippy::too_many_arguments)]
fn write_tape_json_iter(
    tape: &TreeTape<'_>,
    root_idx: usize,
    start_depth: usize,
    sink: &mut JsonSink<'_>,
    scratch: &mut Vec<u8>,
    scratch2: &mut Vec<u8>,
    dedup: &mut KeyDedupTable,
    strict: bool,
    facts: Option<&TreeFacts>,
    comment_fn: Option<CommentEmitFn>,
) -> Result<(), WriteError> {
    let nodes = tape.nodes();
    let Some(&root) = nodes.get(root_idx) else {
        return if strict {
            Ok(())
        } else {
            sink.push_colored(C_NULL, b"null")
        };
    };
    if let (Some(f), Some(cf)) = (facts, comment_fn) {
        cf(tape, f, root_idx, start_depth, sink, false)?;
    }
    let mut stack: Vec<TapeAct<'_>> = Vec::with_capacity(32);
    if strict && matches!(root.kind(), Some(NodeKind::Document | NodeKind::Element)) {
        let root_elem = if root.kind() == Some(NodeKind::Element) {
            root_idx
        } else {
            find_first_elem(tape, root_idx).ok_or(WriteError::BadOption("target"))?
        };
        let name = nodes
            .get(root_elem + 1)
            .and_then(|n| tape.raw_bytes(*n))
            .ok_or(WriteError::BadOption("target"))?;
        sink.push_colored(C_OBJ, b"{")?;
        stack.extend([
            TapeAct::Close(C_OBJ, b"}", start_depth),
            TapeAct::Elem(root_elem, start_depth + 1),
            TapeAct::Key(Cow::Borrowed(name), start_depth + 1, true),
        ]);
    } else {
        stack.push(TapeAct::Val(root_idx, start_depth));
    }

    let emit_tags_wrap = |idx: usize,
                          depth: usize,
                          sink: &mut JsonSink<'_>,
                          stack: &mut Vec<TapeAct<'_>>|
     -> Result<bool, WriteError> {
        if strict || !sink.show_tags {
            return Ok(false);
        }
        let Some(f) = facts else { return Ok(false) };
        let entries = f.facts_for(idx as u32);
        if entries.is_empty() {
            return Ok(false);
        }
        use crate::model::facts::FactKind as FK;
        enum TagWrap<'a> {
            Cbor(u64),
            Yaml(&'a [u8]),
            Ext(i8),
        }
        let mut wrappers: Vec<TagWrap<'_>> = Vec::new();
        for e in entries {
            match e.kind {
                FK::CborTag(t) => wrappers.push(TagWrap::Cbor(t)),
                FK::YamlTag(sp) => {
                    if let Some(raw) = f.resolve_span(sp, tape.src()) {
                        wrappers.push(TagWrap::Yaml(raw));
                    }
                }
                FK::MsgPackExt { ext_type, .. } => wrappers.push(TagWrap::Ext(ext_type)),
                _ => {}
            }
        }
        if wrappers.is_empty() {
            return Ok(false);
        }
        let (colon, comma) = (sink.colon(), sink.comma());
        let mut d = depth;
        for w in &wrappers {
            sink.push_colored(C_OBJ, b"{")?;
            sink.push_indent(d + 1)?;
            sink.push_json_str(
                if matches!(w, TagWrap::Ext(_)) {
                    b"$ext"
                } else {
                    b"$tag"
                },
                C_FIELD,
            )?;
            sink.push_colored(C_OBJ, colon)?;
            match *w {
                TagWrap::Yaml(raw) => sink.push_json_str(raw, C_STR)?,
                TagWrap::Cbor(t) => sink.push_u64(t)?,
                TagWrap::Ext(ext) => sink.push_i64(i64::from(ext))?,
            }
            sink.push_colored(C_OBJ, comma)?;
            sink.push_indent(d + 1)?;
            sink.push_json_str(b"$value", C_FIELD)?;
            sink.push_colored(C_OBJ, colon)?;
            d += 1;
        }
        for level in depth..d {
            stack.push(TapeAct::Close(C_OBJ, b"}", level));
        }
        stack.push(TapeAct::RawVal(idx, d));
        Ok(true)
    };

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
            TapeAct::ObjKey(ki, vi, depth, first) => {
                if !first {
                    sink.push_colored(C_OBJ, sink.comma())?;
                }
                if let (Some(f), Some(cf)) = (facts, comment_fn) {
                    cf(tape, f, ki, depth, sink, true)?;
                    if vi != ki {
                        cf(tape, f, vi, depth, sink, true)?;
                    }
                }
                sink.push_indent(depth)?;
                sink.push_json_str(tape_key_bytes(tape, nodes[ki], scratch), C_FIELD)?;
                sink.push_colored(C_OBJ, sink.colon())?;
            }
            TapeAct::Obj(mut ki, end, depth, mut first) => loop {
                let vi = if ki >= end {
                    end
                } else if strict {
                    ki + 1
                } else {
                    tape.next_sibling(ki)
                };
                if vi >= end {
                    sink.push_indent(depth - 1)?;
                    sink.push_colored(C_OBJ, b"}")?;
                    break;
                }
                if !first {
                    sink.push_colored(C_OBJ, sink.comma())?;
                }
                first = false;
                if let (Some(f), Some(cf)) = (facts, comment_fn) {
                    cf(tape, f, ki, depth, sink, true)?;
                    if vi != ki {
                        cf(tape, f, vi, depth, sink, true)?;
                    }
                }
                sink.push_indent(depth)?;
                if strict {
                    emit_strict_key(tape, nodes[ki], sink, scratch)?;
                } else {
                    sink.push_json_str(tape_key_bytes(tape, nodes[ki], scratch), C_FIELD)?;
                }
                sink.push_colored(C_OBJ, sink.colon())?;
                let next_ki = tape.next_sibling(vi);
                if (sink.show_tags && facts.is_some())
                    || !emit_tape_scalar(tape, vi, strict, sink, scratch)?
                {
                    stack.push(TapeAct::Obj(next_ki, end, depth, false));
                    stack.push(TapeAct::Val(vi, depth));
                    break;
                }
                ki = next_ki;
            },
            TapeAct::Arr(mut cur, end, depth, mut first) => {
                while cur < end {
                    if !first {
                        sink.push_colored(C_ARR, sink.comma())?;
                    }
                    first = false;
                    if let (Some(f), Some(cf)) = (facts, comment_fn) {
                        cf(tape, f, cur, depth, sink, true)?;
                    }
                    sink.push_indent(depth)?;
                    if (sink.show_tags && facts.is_some())
                        || !emit_tape_scalar(tape, cur, strict, sink, scratch)?
                    {
                        stack.push(TapeAct::Arr(tape.next_sibling(cur), end, depth, false));
                        stack.push(TapeAct::Val(cur, depth));
                        break;
                    }
                    cur += 1;
                }
                if cur >= end {
                    sink.push_indent(depth - 1)?;
                    sink.push_colored(C_ARR, b"]")?;
                }
            }
            TapeAct::Val(idx, depth) => {
                if !strict && depth > MAX_JSON_WRITE_DEPTH {
                    return Err(WriteError::UnsupportedValue(
                        "JSON nesting depth limit exceeded",
                    ));
                }
                if emit_tags_wrap(idx, depth, sink, &mut stack)? {
                    continue;
                }
                stack.push(TapeAct::RawVal(idx, depth));
            }
            TapeAct::RawVal(idx, depth) => {
                if !strict && depth > MAX_JSON_WRITE_DEPTH {
                    return Err(WriteError::UnsupportedValue(
                        "JSON nesting depth limit exceeded",
                    ));
                }
                if emit_tape_scalar(tape, idx, strict, sink, scratch)? {
                    continue;
                }
                let node = nodes[idx];
                match node.kind() {
                    Some(NodeKind::Array) => {
                        let end = idx.saturating_add(node.n() as usize).min(nodes.len());
                        if idx + 1 >= end {
                            sink.push_colored(C_ARR, b"[]")?;
                        } else {
                            if !strict && depth + 1 > MAX_JSON_WRITE_DEPTH {
                                return Err(WriteError::UnsupportedValue(
                                    "JSON nesting depth limit exceeded",
                                ));
                            }
                            sink.push_colored(C_ARR, b"[")?;
                            stack.push(TapeAct::Arr(idx + 1, end, depth + 1, true));
                        }
                    }
                    Some(NodeKind::Object) => {
                        let end = idx.saturating_add(node.n() as usize).min(nodes.len());
                        if idx + 1 >= end {
                            sink.push_colored(C_OBJ, b"{}")?;
                        } else if strict {
                            if idx + 2 > end {
                                sink.push_colored(C_OBJ, b"{}")?;
                            } else {
                                sink.push_colored(C_OBJ, b"{")?;
                                stack.push(TapeAct::Obj(idx + 1, end, depth + 1, true));
                            }
                        } else if !sink.sort_keys
                            && dedup.is_unique_object(tape, idx, end, scratch, scratch2)
                        {
                            if tape.next_sibling(idx + 1) >= end {
                                sink.push_colored(C_OBJ, b"{}")?;
                            } else {
                                if depth + 1 > MAX_JSON_WRITE_DEPTH {
                                    return Err(WriteError::UnsupportedValue(
                                        "JSON nesting depth limit exceeded",
                                    ));
                                }
                                sink.push_colored(C_OBJ, b"{")?;
                                stack.push(TapeAct::Obj(idx + 1, end, depth + 1, true));
                            }
                        } else {
                            let mut pairs =
                                dedup.collect_dedup_pairs(tape, idx, end, scratch, scratch2);
                            if pairs.is_empty() {
                                sink.push_colored(C_OBJ, b"{}")?;
                            } else {
                                if sink.sort_keys {
                                    pairs.sort_by(|&(ka, _), &(kb, _)| {
                                        tape_key_bytes(tape, nodes[ka], scratch)
                                            .cmp(tape_key_bytes(tape, nodes[kb], scratch2))
                                    });
                                }
                                sink.push_colored(C_OBJ, b"{")?;
                                stack.push(TapeAct::Close(C_OBJ, b"}", depth));
                                for (i, (ki, vi)) in pairs.into_iter().enumerate().rev() {
                                    stack.push(TapeAct::Val(vi, depth + 1));
                                    stack.push(TapeAct::ObjKey(ki, vi, depth + 1, i == 0));
                                }
                            }
                        }
                    }
                    Some(NodeKind::Document) if !strict => match find_first_elem(tape, idx) {
                        Some(el) => stack.push(TapeAct::Elem(el, depth)),
                        None => sink.push_colored(C_NULL, b"null")?,
                    },
                    Some(NodeKind::Element) if !strict => stack.push(TapeAct::Elem(idx, depth)),
                    _ => unreachable!(),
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

#[cfg(feature = "__columnar")]
enum VariantObjIter<'a> {
    Raw(VariantObjectRef<'a>),
    Sorted(Vec<(&'a [u8], VariantRef<'a>)>),
}

#[cfg(feature = "__columnar")]
impl<'a> VariantObjIter<'a> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Raw(o) => o.len(),
            Self::Sorted(v) => v.len(),
        }
    }
    #[inline]
    fn get_at(&self, i: usize) -> Option<(&'a [u8], VariantRef<'a>)> {
        match self {
            Self::Raw(o) => o.get_at(i),
            Self::Sorted(v) => v.get(i).copied(),
        }
    }
}

#[cfg(feature = "__columnar")]
enum VariantFrame<'a> {
    Array {
        arr: VariantArrayRef<'a>,
        idx: usize,
        depth: usize,
    },
    Object {
        iter: VariantObjIter<'a>,
        idx: usize,
        depth: usize,
        first: bool,
    },
}

/// Shared scalar JSON emitter over borrowed [`ValueView`], unifying `VariantRef`,
/// `ColumnVector` row, and `ScalarValue` scalar serialization without duplicating formatting logic.
/// Returns `Ok(false)` for container/variant values requiring recursive/iterative traversal.
#[cfg(feature = "__columnar")]
#[inline(never)]
fn emit_value_view_scalar(
    view: ValueView<'_>,
    sink: &mut JsonSink<'_>,
) -> Result<bool, WriteError> {
    match view {
        ValueView::Null | ValueView::Absent => sink.push_colored(C_NULL, b"null")?,
        ValueView::Bool(false) => sink.push_colored(C_FALSE, b"false")?,
        ValueView::Bool(true) => sink.push_colored(C_TRUE, b"true")?,
        ValueView::Int32(v) => sink.push_i64(i64::from(v))?,
        ValueView::Int64(v) => sink.push_i64(v)?,
        ValueView::UInt64(v) => sink.push_u64(v)?,
        ValueView::Int128(v) => sink.push_i128(v.get())?,
        ValueView::Decimal128 { value, scale, .. } => sink.push_decimal128(value.get(), scale)?,
        ValueView::Date32(d) => sink.push_date32(d)?,
        ValueView::Timestamp64 { ticks, unit, tz_id } => {
            sink.push_timestamp64(ticks, unit, tz_id)?
        }
        ValueView::Float64(f) => sink.push_f64(f)?,
        ValueView::Utf8(b) => sink.push_json_str(b, C_STR)?,
        ValueView::Binary(b) => sink.push_binary(b)?,
        ValueView::BigInt { .. }
        | ValueView::Variant(_)
        | ValueView::List(_)
        | ValueView::Struct(_) => return Ok(false),
    }
    Ok(true)
}

#[cfg(feature = "__columnar")]
#[inline]
fn emit_variant_scalar(vref: VariantRef<'_>, sink: &mut JsonSink<'_>) -> Result<bool, WriteError> {
    if let Some(view) = vref.as_value_view() {
        return emit_value_view_scalar(view, sink);
    }
    match vref {
        VariantRef::Array(arr) if arr.is_empty() => sink.push_colored(C_ARR, b"[]")?,
        VariantRef::Object(obj) if obj.is_empty() => sink.push_colored(C_OBJ, b"{}")?,
        VariantRef::Array(_) | VariantRef::Object(_) => return Ok(false),
        _ => unreachable!(),
    }
    Ok(true)
}

#[cfg(feature = "__columnar")]
fn open_variant_frame<'a>(
    vref: VariantRef<'a>,
    depth: usize,
    sink: &mut JsonSink<'_>,
    stack: &mut Vec<VariantFrame<'a>>,
) -> Result<(), WriteError> {
    match vref {
        VariantRef::Array(arr) => {
            sink.push_colored(C_ARR, b"[")?;
            stack.push(VariantFrame::Array { arr, idx: 0, depth });
        }
        VariantRef::Object(obj) => {
            sink.push_colored(C_OBJ, b"{")?;
            let iter = if sink.sort_keys {
                let mut pairs: Vec<(&'a [u8], VariantRef<'a>)> =
                    (0..obj.len()).filter_map(|i| obj.get_at(i)).collect();
                pairs.sort_by(|a, b| a.0.cmp(b.0));
                VariantObjIter::Sorted(pairs)
            } else {
                VariantObjIter::Raw(obj)
            };
            stack.push(VariantFrame::Object {
                iter,
                idx: 0,
                depth,
                first: true,
            });
        }
        _ => unreachable!(),
    }
    Ok(())
}

/// Writes a Parquet VARIANT v1 [`VariantRef`] iteratively as JSON into `sink` using an explicit
/// heap work stack (zero OS-stack recursion) without allocating intermediate [`ScalarValue`]s.
#[cfg(feature = "__columnar")]
pub(crate) fn write_variant_ref_json(
    vref: VariantRef<'_>,
    depth: usize,
    sink: &mut JsonSink<'_>,
) -> Result<(), WriteError> {
    if depth > MAX_JSON_WRITE_DEPTH {
        return Err(WriteError::UnsupportedValue(
            "JSON nesting depth limit exceeded",
        ));
    }
    if emit_variant_scalar(vref, sink)? {
        return Ok(());
    }
    let mut stack: Vec<VariantFrame<'_>> = Vec::with_capacity(16);
    open_variant_frame(vref, depth, sink, &mut stack)?;
    let colon = sink.colon();
    while let Some(frame) = stack.last_mut() {
        let mut child: Option<(VariantRef<'_>, usize)> = None;
        let mut close: Option<(usize, &'static [u8], Option<usize>)> = None;
        match frame {
            VariantFrame::Array { arr, idx, depth } => {
                while *idx < arr.len() {
                    let i = *idx;
                    *idx += 1;
                    if i > 0 {
                        sink.push_colored(C_ARR, sink.comma())?;
                    }
                    sink.push_indent(*depth + 1)?;
                    match arr.get(i) {
                        Some(elem) => {
                            let cd = *depth + 1;
                            if cd > MAX_JSON_WRITE_DEPTH {
                                return Err(WriteError::UnsupportedValue(
                                    "JSON nesting depth limit exceeded",
                                ));
                            }
                            if !emit_variant_scalar(elem, sink)? {
                                child = Some((elem, cd));
                                break;
                            }
                        }
                        None => sink.push_colored(C_NULL, b"null")?,
                    }
                }
                if child.is_none() {
                    close = Some((C_ARR, b"]", Some(*depth)));
                }
            }
            VariantFrame::Object {
                iter,
                idx,
                depth,
                first,
            } => {
                let len = iter.len();
                while *idx < len {
                    let i = *idx;
                    *idx += 1;
                    let Some((k, v)) = iter.get_at(i) else {
                        continue;
                    };
                    if !*first {
                        sink.push_colored(C_OBJ, sink.comma())?;
                    }
                    *first = false;
                    sink.push_indent(*depth + 1)?;
                    sink.push_json_str(k, C_FIELD)?;
                    sink.push_colored(C_OBJ, colon)?;
                    let cd = *depth + 1;
                    if cd > MAX_JSON_WRITE_DEPTH {
                        return Err(WriteError::UnsupportedValue(
                            "JSON nesting depth limit exceeded",
                        ));
                    }
                    if !emit_variant_scalar(v, sink)? {
                        child = Some((v, cd));
                        break;
                    }
                }
                if child.is_none() {
                    close = Some((C_OBJ, b"}", (!*first).then_some(*depth)));
                }
            }
        }
        if let Some((cv, cd)) = child {
            open_variant_frame(cv, cd, sink, &mut stack)?;
        } else if let Some((slot, lit, indent_depth)) = close {
            stack.pop();
            if let Some(d) = indent_depth {
                sink.push_indent(d)?;
            }
            sink.push_colored(slot, lit)?;
        }
    }
    Ok(())
}

/// Writes physical row `row` of `col` directly as JSON into `sink` without allocating a
/// per-cell [`ScalarValue`].
#[cfg(feature = "__columnar")]
#[allow(dead_code)]
pub(crate) fn write_col_row_json(
    col: &ColumnVector<'_>,
    row: usize,
    depth: usize,
    sink: &mut JsonSink<'_>,
) -> Result<(), WriteError> {
    let dec = col.decode();
    if let Some(view) = dec.row_view(row) {
        if emit_value_view_scalar(view, sink)? {
            return Ok(());
        }
        if let ValueView::Variant(raw) = view {
            return write_variant_framed_json(raw, depth, sink);
        }
    }
    if let Some(vref) = dec.row_variant_ref(row) {
        return write_variant_ref_json(vref, depth, sink);
    }
    write_scalar_json(&col.slice_row_typed_scalar(row), depth, sink)
}

#[cfg(feature = "__columnar")]
#[inline]
fn write_variant_framed_json(
    raw: &[u8],
    depth: usize,
    sink: &mut JsonSink<'_>,
) -> Result<(), WriteError> {
    if let Some((meta, val_bytes)) = decode_variant_framed(raw)
        && let Some(vref) = VariantRef::decode(meta, val_bytes)
    {
        write_variant_ref_json(vref, depth, sink)
    } else {
        sink.push_colored(C_NULL, b"null")
    }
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
    if emit_value_view_scalar(val.as_view(), sink)? {
        return Ok(());
    }
    match val {
        ScalarValue::Variant(raw) => write_variant_framed_json(raw, depth, sink),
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
        _ => unreachable!(),
    }
}

/// Formats a [`ScalarValue`] as compact RFC 8259 JSON into `out`.
#[cfg(feature = "__columnar")]
#[allow(dead_code)]
pub(crate) fn format_scalar_json(val: &ScalarValue, out: &mut String) {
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
#[allow(dead_code)]
pub(crate) fn present_facts(tape: &TreeTape<'_>, facts: Option<&TreeFacts>) -> FactMask {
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

/// Fast-path wrapper around [`present_facts`] that skips scanning non-markup tapes when no
/// [`TreeFacts`] or namespace scopes are attached.
#[allow(dead_code)]
#[inline]
pub(crate) fn present_facts_fast(tape: &TreeTape<'_>, facts: Option<&TreeFacts>) -> FactMask {
    let has_markup_root = matches!(
        tape.nodes().first().and_then(|n| n.kind()),
        Some(
            NodeKind::Document
                | NodeKind::Element
                | NodeKind::Attr
                | NodeKind::Pi
                | NodeKind::Doctype
                | NodeKind::Comment
        )
    );
    if facts.is_none() && tape.ns_scopes().is_none() && !has_markup_root {
        FactMask::NONE
    } else {
        present_facts(tape, facts)
    }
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

/// Opaque worker-encoded payload committed in order by [`FormatBatchWriter::commit_chunk`].
#[cfg(feature = "__columnar")]
pub struct EncodedChunk {
    /// Logical rows encoded in this chunk.
    pub rows: usize,
    /// Format-specific encoded payload (e.g. compressed Parquet row-group pages and stats).
    pub payload: Box<dyn core::any::Any + Send>,
}

/// Worker-local builder accumulating borrowed [`VectorBatch`]es into [`EncodedChunk`]s in parallel.
#[cfg(feature = "__columnar")]
pub trait BatchChunkBuilder: Send {
    /// Appends active rows of `batch`, pushing any completed chunks into `done`.
    fn push_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        done: &mut Vec<EncodedChunk>,
    ) -> Result<(), WriteError>;
    /// Encodes remaining buffered rows into an [`EncodedChunk`], resetting this builder.
    fn finish_chunk(&mut self) -> Result<Option<EncodedChunk>, WriteError>;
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

    /// Creates a worker-local [`BatchChunkBuilder`] for parallel chunk encoding + ordered commits.
    fn new_chunk_builder(&self) -> Option<Box<dyn BatchChunkBuilder>> {
        None
    }

    /// Commits a worker-encoded [`EncodedChunk`] sequentially to `out` in deterministic order.
    fn commit_chunk(&mut self, _: EncodedChunk, _: &mut dyn ByteWrite) -> Result<(), WriteError> {
        Err(WriteError::BadOption(
            "writer does not support parallel chunk commits",
        ))
    }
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
    #[inline]
    fn new_chunk_builder(&self) -> Option<Box<dyn BatchChunkBuilder>> {
        (**self).new_chunk_builder()
    }
    #[inline]
    fn commit_chunk(
        &mut self,
        chunk: EncodedChunk,
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        (**self).commit_chunk(chunk, out)
    }
}

/// Shared columnar writer column-name and sort-order layout helper.
#[cfg(feature = "__columnar")]
#[allow(dead_code)]
#[derive(Debug, Clone, Default)]
pub(crate) struct BatchColLayout {
    pub(crate) names: Vec<String>,
    pub(crate) order: Vec<usize>,
}

#[cfg(feature = "__columnar")]
#[allow(dead_code)]
impl BatchColLayout {
    pub(crate) fn ensure(&mut self, column_names: &[&str], ncols: usize, sort_keys: bool) {
        let _ = self.ensure_validated(column_names, ncols, sort_keys, |_| Ok(()));
    }

    pub(crate) fn ensure_validated(
        &mut self,
        column_names: &[&str],
        ncols: usize,
        sort_keys: bool,
        mut validate: impl FnMut(&str) -> Result<(), WriteError>,
    ) -> Result<bool, WriteError> {
        let mut rebuilt = false;
        if !column_names.is_empty() {
            self.names.clear();
            self.order.clear();
            rebuilt = true;
        }
        if self.names.len() < ncols {
            for i in self.names.len()..ncols {
                let name = column_names
                    .get(i)
                    .filter(|s| !s.is_empty())
                    .map_or_else(|| alloc::format!("col_{i}"), |&s| String::from(s));
                validate(&name)?;
                self.names.push(name);
                self.order.push(i);
            }
            rebuilt = true;
        }
        if rebuilt && sort_keys {
            self.order
                .sort_by(|&a, &b| self.names[a].as_bytes().cmp(self.names[b].as_bytes()));
        }
        Ok(rebuilt)
    }
}

/// Decodes a framed Parquet VARIANT byte slice into an owned [`ScalarValue`].
#[cfg(feature = "__columnar")]
#[allow(dead_code)]
pub(crate) fn variant_to_scalar(raw: &[u8]) -> ScalarValue {
    decode_variant_framed(raw)
        .and_then(|(m, v)| VariantRef::decode(m, v).map(|vr| vr.to_scalar(v, true)))
        .unwrap_or(ScalarValue::Null)
}

/// Unwraps nested dictionary encodings on `(col, row)`, returning `Ok(None)` for null cells.
#[cfg(feature = "__columnar")]
#[allow(dead_code)]
pub(crate) fn unwrap_dict<'a>(
    mut col: &'a ColumnVector<'a>,
    mut row: usize,
    max_depth: usize,
    err_msg: &'static str,
) -> Result<Option<(&'a ColumnVector<'a>, usize)>, WriteError> {
    let mut depth = 0usize;
    loop {
        if !col.is_valid(row) {
            return Ok(None);
        }
        match &col.data {
            crate::model::columnar::ColumnData::Dictionary { keys, values } => {
                depth += 1;
                if depth > max_depth {
                    return Err(WriteError::UnsupportedValue(err_msg));
                }
                row = keys.get(row);
                col = values;
            }
            _ => return Ok(Some((col, row))),
        }
    }
}

/// Flush buffer threshold for direct binary -> NDJSON transcoders (`64 KiB`).
#[cfg(feature = "fmt-binary")]
pub(crate) const TRANSCODE_FLUSH: usize = 64 * 1024;

/// Zero-`TreeTape` [`crate::model::DemandSink`] emitting compact JSON bytes directly from
/// streaming binary decoders (CBOR, MessagePack).
#[cfg(feature = "fmt-binary")]
pub(crate) struct JsonEncodeSink<'src> {
    src: &'src [u8],
    pub(crate) out: Vec<u8>,
    stack: Vec<u8>,
    skip_key: usize,
}

#[cfg(feature = "fmt-binary")]
impl<'src> JsonEncodeSink<'src> {
    pub(crate) fn new(src: &'src [u8]) -> Self {
        let cap = TRANSCODE_FLUSH.min(src.len().saturating_mul(2).max(1024));
        Self {
            src,
            out: Vec::with_capacity(cap),
            stack: Vec::with_capacity(16),
            skip_key: 0,
        }
    }

    #[inline(always)]
    fn before(&mut self) -> Option<bool> {
        if self.skip_key > 0 {
            return None;
        }
        let Some(t) = self.stack.last_mut() else {
            return Some(false);
        };
        let k = (*t & 3) == 3;
        if (*t & 1) == 0 || k {
            if (*t & 4) != 0 {
                self.out.push(b',');
            }
            *t = (*t | 4) & !2;
        } else {
            self.out.push(b':');
            *t |= 2;
        }
        Some(k)
    }
}

#[cfg(feature = "fmt-binary")]
impl crate::model::DemandSink for JsonEncodeSink<'_> {
    const CAN_SKIP: bool = false;
    type Regs = ();
    fn init_regs(&mut self) {}
    fn finish_regs(&mut self, _: ()) {}
    fn on_scalar(
        &mut self,
        _: (),
        o: u64,
        n: u32,
        k: NodeKind,
        r: NodeRole,
        f: u16,
    ) -> ((), crate::model::SinkAction) {
        let s = &self.src[o as usize..o as usize + n as usize];
        self.on_scalar_bytes((), s, k, r, f)
    }
    fn on_scalar_bytes(
        &mut self,
        _: (),
        b: &[u8],
        k: NodeKind,
        _: NodeRole,
        _: u16,
    ) -> ((), crate::model::SinkAction) {
        let Some(is_k) = self.before() else {
            return ((), crate::model::SinkAction::Continue);
        };
        match k {
            NodeKind::String => write_json_escaped_str(b, false, &mut self.out),
            NodeKind::Bytes => {
                let mut b64 = String::new();
                encode_base64_std(b, &mut b64);
                write_json_escaped_str(b64.as_bytes(), false, &mut self.out);
            }
            _ => {
                let s = if k == NodeKind::Number { b } else { b"null" };
                if is_k {
                    self.out.push(b'"');
                }
                self.out.extend_from_slice(s);
                if is_k {
                    self.out.push(b'"');
                }
            }
        }
        ((), crate::model::SinkAction::Continue)
    }
    fn on_typed_scalar(
        &mut self,
        _: (),
        lo: u64,
        m: u32,
        k: NodeKind,
        _: NodeRole,
        _: u16,
    ) -> ((), crate::model::SinkAction) {
        let Some(is_k) = self.before() else {
            return ((), crate::model::SinkAction::Continue);
        };
        let (o, q) = (&mut self.out, is_k || k == NodeKind::Timestamp64);
        if q {
            o.push(b'"');
        }
        match k {
            NodeKind::Int => write_i64_bytes(lo as i64, o),
            NodeKind::Uint => write_u64_bytes(lo, o),
            NodeKind::Float => match f64::from_bits(lo) {
                f if is_k && f.is_nan() => o.extend_from_slice(b"NaN"),
                f if is_k && f.is_infinite() => {
                    o.extend_from_slice(if f < 0.0 { b"-Infinity" } else { b"Infinity" });
                }
                f => write_f64_json_bytes(f, o),
            },
            NodeKind::False => o.extend_from_slice(b"false"),
            NodeKind::True => o.extend_from_slice(b"true"),
            NodeKind::Timestamp64 => {
                write_timestamp64_raw_bytes(lo as i64, ((m >> 16) & 3) as u8, m as u16, o);
            }
            NodeKind::Decimal64 => write_decimal128_bytes(i128::from(lo as i64), (m >> 8) as i8, o),
            _ => o.extend_from_slice(b"null"),
        }
        if q {
            o.push(b'"');
        }
        ((), crate::model::SinkAction::Continue)
    }
    fn on_open(
        &mut self,
        _: (),
        _: u64,
        k: NodeKind,
        _: NodeRole,
    ) -> ((), crate::model::SinkAction) {
        match self.before() {
            None => self.skip_key += 1,
            Some(true) => {
                self.out.extend_from_slice(b"\"\"");
                self.skip_key = 1;
            }
            Some(false) => {
                let m = k == NodeKind::Object;
                self.out.push(if m { b'{' } else { b'[' });
                self.stack.push(u8::from(m) * 3);
            }
        }
        ((), crate::model::SinkAction::Continue)
    }
    fn on_close(&mut self, _: (), _: u64, _: NodeKind) -> ((), crate::model::SinkAction) {
        if self.skip_key > 0 {
            self.skip_key -= 1;
        } else if let Some(f) = self.stack.pop() {
            self.out.push(if (f & 1) != 0 { b'}' } else { b']' });
        }
        ((), crate::model::SinkAction::Continue)
    }
}

/// Shared parallel zero-`TreeTape` binary sequence -> compact NDJSON transcoder via [`Executor`].
#[cfg(feature = "fmt-binary")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn transcode_to_ndjson_parallel<E: Send + From<IoError>>(
    src: &[u8],
    exec: &dyn crate::host::Executor,
    cancel: &dyn crate::host::CancelToken,
    out: &mut dyn ByteWrite,
    cancelled_err: fn() -> E,
    stream_fn: &(impl Fn(&[u8], &mut dyn ByteWrite) -> Result<u64, E> + Sync),
    find_chunks: impl FnOnce(&[u8], usize) -> Option<Vec<(usize, usize)>>,
) -> Result<u64, E> {
    if cancel.is_cancelled() {
        return Err(cancelled_err());
    }
    let w = exec.parallelism();
    if w <= 1 || src.len() < TRANSCODE_FLUSH {
        return stream_fn(src, out);
    }
    let tgt = (src.len() / (w * 2)).clamp(32 * 1024, 512 * 1024);
    let Some(chunks) = find_chunks(src, tgt).filter(|c| !c.is_empty()) else {
        return stream_fn(src, out);
    };
    let mut written = 0u64;
    for wave in chunks.chunks(w) {
        let slots: Vec<_> = wave
            .iter()
            .map(|_| crate::host::SyncLock::new(None))
            .collect();
        exec.run_parallel(wave.len(), &|tid, _| {
            if !cancel.is_cancelled() {
                let (s, e) = wave[tid];
                let mut buf = Vec::with_capacity(e - s + ((e - s) >> 2));
                let res = stream_fn(&src[s..e], &mut buf).map(|_| buf);
                slots[tid].with(|slot| *slot = Some(res));
            }
        });
        for slot in slots {
            let buf = slot.into_inner().unwrap_or_else(|| Err(cancelled_err()))?;
            out.write_all(&buf)?;
            written += buf.len() as u64;
        }
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "__columnar")]
    use crate::model::columnar::ColumnData;

    #[test]
    fn int_formatting_matches_core_fmt() {
        let mut buf = Vec::new();
        for n in (0u64..=10_005).chain([
            99_999,
            100_000,
            99_999_999,
            100_000_000,
            9_999_999_999_999_999,
            10_000_000_000_000_000,
            u64::MAX - 1,
            u64::MAX,
        ]) {
            buf.clear();
            write_u64_bytes(n, &mut buf);
            assert_eq!(core::str::from_utf8(&buf).unwrap(), alloc::format!("{n}"));
        }
        for v in [
            i64::MIN,
            i64::MIN + 1,
            -100_000_000,
            -1,
            0,
            1,
            100_000_000,
            i64::MAX,
        ] {
            buf.clear();
            write_i64_bytes(v, &mut buf);
            assert_eq!(core::str::from_utf8(&buf).unwrap(), alloc::format!("{v}"));
        }
        for v in [
            i128::MIN,
            i128::MIN + 1,
            -10_000_000_000_000_000_i128,
            -1,
            0,
            1,
            10_000_000_000_000_000_i128,
            10_000_000_000_000_000_000_000_000_000_000_000_i128,
            i128::MAX - 1,
            i128::MAX,
        ] {
            buf.clear();
            write_i128_bytes(v, &mut buf);
            assert_eq!(core::str::from_utf8(&buf).unwrap(), alloc::format!("{v}"));
        }
    }

    #[test]
    fn float_formatting_parity_json_and_display() {
        let cases = [
            0.0,
            -0.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1.0,
            -42.0,
            9_007_199_254_740_991.0,
            9_007_199_254_740_992.0,
            0.1,
            0.2,
            0.3,
            0.1 + 0.2,
            19.99,
            -19.99,
            1e-4,
            9.9999e-5,
            1e-5,
            1e-6,
            1e-7,
            123_456.789,
            999_999_999.999999,
            1e9 + 0.5,
            1e20,
            1e21,
            -1e25,
            core::f64::consts::PI,
            core::f64::consts::E,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            f64::MAX,
            f64::MIN,
        ];
        for f in cases {
            let want_json = if !f.is_finite() {
                String::from("null")
            } else if f == 0.0 {
                String::from("0")
            } else {
                let abs = f.abs();
                if abs < 9_007_199_254_740_992.0 && (f as i64) as f64 == f {
                    alloc::format!("{}", f as i64)
                } else if !(1e-4..1e21).contains(&abs) {
                    let s = alloc::format!("{f:e}");
                    let (m, e) = s.split_once('e').unwrap();
                    let sign = if e.starts_with('-') { "" } else { "+" };
                    alloc::format!("{m}e{sign}{e}")
                } else {
                    alloc::format!("{f}")
                }
            };
            let mut got_s = String::new();
            format_f64_json(f, &mut got_s);
            assert_eq!(got_s, want_json, "format_f64_json mismatch for {f:?}");
            let mut got_b = Vec::new();
            write_f64_json_bytes(f, &mut got_b);
            assert_eq!(
                core::str::from_utf8(&got_b).unwrap(),
                want_json,
                "write_f64_json_bytes mismatch for {f:?}"
            );
            if f.is_finite() {
                got_b.clear();
                write_f64_display_bytes(f, &mut got_b);
                assert_eq!(
                    core::str::from_utf8(&got_b).unwrap(),
                    alloc::format!("{f}"),
                    "write_f64_display_bytes mismatch for {f:?}"
                );
            }
        }
    }

    #[test]
    fn date_timestamp_decimal_and_string_escape_parity() {
        let mut s = String::new();
        for days in [-719_528, -1, 0, 19_723, 2_932_897] {
            s.clear();
            format_date32(days, &mut s);
            let (y, m, d) = civil_from_days_i64(i64::from(days));
            let sign = if y < 0 { "-" } else { "" };
            assert_eq!(
                s,
                alloc::format!("{sign}{:04}-{m:02}-{d:02}", y.unsigned_abs())
            );
        }
        #[cfg(feature = "__columnar")]
        {
            for (ticks, unit, tz, want) in [
                (0, TimeUnit::Second, 0, "1970-01-01T00:00:00"),
                (1_005, TimeUnit::Millisecond, 1, "1970-01-01T00:00:01.005Z"),
                (
                    1_000_042,
                    TimeUnit::Microsecond,
                    1,
                    "1970-01-01T00:00:01.000042Z",
                ),
                (
                    1_000_000_007,
                    TimeUnit::Nanosecond,
                    0,
                    "1970-01-01T00:00:01.000000007",
                ),
            ] {
                s.clear();
                format_timestamp64(ticks, unit, tz, &mut s);
                assert_eq!(s, want);
            }
        }
        for (val, sc, want) in [
            (0, 0, "0"),
            (0, -1, "0"),
            (0, -2, "0"),
            (0, -128, "0"),
            (0, 2, "0.00"),
            (12345, 2, "123.45"),
            (-5, 3, "-0.005"),
            (42, -3, "42000"),
            (-42, -3, "-42000"),
            (i128::MIN, 0, "-170141183460469231731687303715884105728"),
        ] {
            s.clear();
            format_decimal128(val, sc, &mut s);
            assert_eq!(s, want);
        }

        // WriteError::source exposes underlying IoError.
        let io_err = WriteError::Io(IoError::BrokenPipe);
        assert!(core::error::Error::source(&io_err).is_some());
        assert!(core::error::Error::source(&WriteError::OutOfMemory).is_none());

        // SIMD string escape parity (ASCII, DEL 0x7F, controls, valid UTF-8, surrogate pairs, invalid UTF-8).
        let samples: &[&[u8]] = &[
            b"",
            b"clean_short",
            b"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef_clean_long_ascii",
            b"a\x00b\x1fc\x7fd\"e\\f'g\nh\ri\tj",
            "héllo 😀 日本語 \"quote\" \\ \x7f tail".as_bytes(),
            b"prefix_\xff\xfe_bad_utf8_\x01",
        ];
        for &raw in samples {
            for quote in *b"\"'" {
                for ascii in [false, true] {
                    let mut out = Vec::new();
                    write_quoted_escaped_str(raw, quote, ascii, &mut out);
                    let got = core::str::from_utf8(&out).unwrap();
                    assert!(got.starts_with(quote as char) && got.ends_with(quote as char));
                    if raw == b"a\x00b\x1fc\x7fd\"e\\f'g\nh\ri\tj" && quote == b'"' {
                        assert_eq!(got, "\"a\\u0000b\\u001fc\\u007fd\\\"e\\\\f'g\\nh\\ri\\tj\"");
                    }
                    if raw == "héllo 😀 日本語 \"quote\" \\ \x7f tail".as_bytes() && quote == b'"'
                    {
                        if ascii {
                            assert!(got.contains("\\u00e9") && got.contains("\\ud83d\\ude00"));
                        } else {
                            assert!(got.contains("héllo 😀 日本語") && got.contains("\\u007f"));
                        }
                    }
                }
            }
        }
    }

    #[cfg(feature = "__columnar")]
    #[test]
    fn nested_variant_json_and_format_scalar_no_stack_overflow() {
        use crate::model::columnar::{
            BufferBacking, BufferBackingList, VariantColumn, VariantSubtreeEncoder,
        };

        // Build nested VARIANT `{"a":1,"arr":[1,2],"n":{"k":[1,{"z":"hi"}]}}`.
        let mut enc = VariantSubtreeEncoder::with_seed(7);
        enc.reset(false);
        assert!(enc.open_container(true));
        enc.push_key(b"a");
        enc.push_i64(1);
        enc.push_key(b"n");
        assert!(enc.open_container(true));
        enc.push_key(b"k");
        assert!(enc.open_container(false));
        enc.push_i64(1);
        assert!(enc.open_container(true));
        enc.push_key(b"z");
        enc.push_scalar_with(|b| {
            crate::model::columnar::variant_enc::encode_scalar(
                b,
                &ScalarValue::Utf8(String::from("hi")),
            );
        });
        assert!(!enc.close_container());
        assert!(!enc.close_container());
        assert!(!enc.close_container());
        enc.push_key(b"arr");
        assert!(enc.open_container(false));
        enc.push_i64(1);
        enc.push_i64(2);
        assert!(!enc.close_container());
        assert!(enc.close_container());
        let (mut meta, mut val) = (Vec::new(), Vec::new());
        assert!(enc.finish_into(&mut meta, &mut val));

        // 1. ScalarValue::Variant via format_scalar_json (previously stack-overflowed).
        let sv = ScalarValue::variant(&meta, &val);
        let mut out_str = String::new();
        format_scalar_json(&sv, &mut out_str);
        assert_eq!(out_str, r#"{"a":1,"arr":[1,2],"n":{"k":[1,{"z":"hi"}]}}"#);

        // 2. ColumnData::Variant via write_col_row_json (with sort_keys=true & false).
        let mut bufs = BufferBackingList::new();
        let _ = bufs.push(BufferBacking::from_vec(val.clone()));
        let view = crate::model::columnar::StringView::try_from_slice(&val, 0, 0).unwrap();
        let vc = VariantColumn::from_parts(meta, alloc::vec![view], bufs);
        let col = ColumnVector::new(LogicalType::Variant, ColumnData::Variant(Box::new(vc)));
        for sort_keys in [false, true] {
            let mut bytes = Vec::new();
            let opts = WriteOptions {
                compact: true,
                sort_keys,
                ..WriteOptions::default()
            };
            let mut sink = JsonSink::new(&mut bytes, &opts, None, false);
            write_col_row_json(&col, 0, 0, &mut sink).unwrap();
            sink.flush_buf().unwrap();
            assert_eq!(
                core::str::from_utf8(&bytes).unwrap(),
                r#"{"a":1,"arr":[1,2],"n":{"k":[1,{"z":"hi"}]}}"#
            );
        }
    }

    #[cfg(any(feature = "fmt-json", feature = "fmt-yaml", feature = "fmt-xml"))]
    #[test]
    fn non_finite_float_keys_preserve_distinct_names() {
        use crate::model::{Node, NodeRole};

        let mut tape = TreeTape::new(b"");
        tape.nodes = alloc::vec![
            Node::new_raw(0, 9, NodeKind::Object, NodeRole::Value, 4),
            Node::new_raw(f64::NAN.to_bits(), 0, NodeKind::Float, NodeRole::Key, 0),
            Node::new_raw(1, 0, NodeKind::Int, NodeRole::Value, 0),
            Node::new_raw(
                f64::INFINITY.to_bits(),
                0,
                NodeKind::Float,
                NodeRole::Key,
                0,
            ),
            Node::new_raw(2, 0, NodeKind::Int, NodeRole::Value, 0),
            Node::new_raw(
                f64::NEG_INFINITY.to_bits(),
                0,
                NodeKind::Float,
                NodeRole::Key,
                0,
            ),
            Node::new_raw(3, 0, NodeKind::Int, NodeRole::Value, 0),
            Node::new_raw(0, 0, NodeKind::Null, NodeRole::Key, 0),
            Node::new_raw(4, 0, NodeKind::Int, NodeRole::Value, 0),
        ];
        let mut out = Vec::new();
        let mut scratch = Vec::new();
        let opts = WriteOptions {
            compact: true,
            ..WriteOptions::default()
        };
        let mut sink = JsonSink::new(&mut out, &opts, None, false);
        write_tape_json(&tape, &mut sink, &mut scratch, false).unwrap();
        sink.flush_buf().unwrap();
        assert_eq!(
            core::str::from_utf8(&out).unwrap(),
            r#"{"NaN":1,"Infinity":2,"-Infinity":3,"null":4}"#
        );
    }

    #[cfg(feature = "__columnar")]
    #[test]
    fn malformed_all_none_variant_object_emits_empty_braces_in_pretty_mode() {
        use crate::model::columnar::VariantRef;

        // Object header (basic_type=2, field_offset_size=1, field_id_size=1, is_large=0)
        // with num_elements=1, field_id=99 (out of bounds for empty metadata), offset=0..0.
        let meta = [0x01u8, 0x00, 0x00];
        let val = [0x02u8, 0x01, 0x63, 0x00, 0x00];
        let vref = VariantRef::decode(&meta, &val).unwrap();
        for sort_keys in [false, true] {
            let mut out = Vec::new();
            let opts = WriteOptions {
                compact: false,
                indent: 2,
                sort_keys,
                ..WriteOptions::default()
            };
            let mut sink = JsonSink::new(&mut out, &opts, None, false);
            write_variant_ref_json(vref, 0, &mut sink).unwrap();
            sink.flush_buf().unwrap();
            assert_eq!(core::str::from_utf8(&out).unwrap(), "{}");
        }
    }
}
