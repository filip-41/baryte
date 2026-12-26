//! Non-generic pull-based RFC 8259 JSON cursor, [`SturyDecode`] / [`SturyEncode`] traits, and
//! compact SIMD-escaped [`JsonEncoder`] (`no_std + alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::{Display, Write as _};
use core::marker::PhantomData;
use core::str::FromStr;

use super::{
    ParseOptions, cursor_scan_literal, cursor_scan_number, cursor_scan_string, cursor_skip_value,
    cursor_skip_ws,
};
use crate::model::write::{
    write_f64_json_bytes, write_i64_bytes, write_i128_bytes, write_json_escaped_str,
    write_u64_bytes,
};
use crate::model::{NodeKind, ParseError, ParseErrorKind, node_flags, unescape_json_string};

/// Coarse classification of the next JSON value at a [`JsonCursor`] position.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum JsonKind {
    /// `null` literal.
    Null,
    /// `true` or `false` boolean literal.
    Bool,
    /// RFC 8259 number token.
    Number,
    /// Double-quoted RFC 8259 string token.
    String,
    /// JSON array (`[...]`).
    Array,
    /// JSON object (`{...}`).
    Object,
}

macro_rules! cur_fns {
    ($($(#[$m:meta])* fn $name:ident ($($a:ident : $t:ty),*) -> $ret:ty => |$s:ident| $body:expr;)*) => {$(
        $(#[$m])* #[inline] pub fn $name(&mut self $(, $a: $t)*) -> $ret { let $s = self; $body }
    )*};
}
/// Non-generic pull-based strict RFC 8259 JSON cursor over a raw UTF-8 byte slice.
#[derive(Debug, Clone)]
pub struct JsonCursor<'a> {
    src: &'a [u8],
    pos: usize,
    depth: usize,
    max_depth: usize,
}

impl<'a> JsonCursor<'a> {
    /// Creates a new [`JsonCursor`] over `src` using default [`ParseOptions`].
    #[inline]
    #[must_use]
    pub fn new(src: &'a [u8]) -> Self {
        Self::with_options(src, ParseOptions::default())
    }

    /// Creates a new [`JsonCursor`] over `src` honoring `opts` (`allow_bom`, `max_depth`).
    #[inline]
    #[must_use]
    pub fn with_options(src: &'a [u8], opts: ParseOptions) -> Self {
        let pos = usize::from(opts.allow_bom && src.starts_with(&[0xEF, 0xBB, 0xBF])) * 3;
        Self {
            src,
            pos,
            depth: 0,
            max_depth: opts.max_depth,
        }
    }

    /// Returns the current zero-based byte offset in the input slice.
    #[inline]
    #[must_use]
    pub const fn pos(&self) -> usize {
        self.pos
    }

    #[inline(always)]
    fn skip_ws(&mut self) {
        self.pos = cursor_skip_ws(self.src, self.pos);
    }

    #[inline(always)]
    fn err(&self, kind: ParseErrorKind) -> ParseError {
        ParseError::new(self.pos, kind)
    }

    cur_fns! {
        /// Skips optional whitespace and returns `true` if no bytes remain.
        #[must_use] fn is_eof() -> bool => |s| { s.skip_ws(); s.pos >= s.src.len() };
        /// Skips trailing whitespace and rejects any leftover non-whitespace bytes.
        fn finish() -> Result<(), ParseError> => |s| {
            s.skip_ws();
            if s.pos < s.src.len() { Err(s.err(ParseErrorKind::TrailingBytes)) } else { Ok(()) }
        };
        /// Skips optional whitespace and returns the next byte without consuming it.
        fn peek_byte() -> Result<u8, ParseError> => |s| {
            s.skip_ws();
            s.src.get(s.pos).copied().ok_or_else(|| s.err(ParseErrorKind::UnexpectedEof))
        };
        /// Skips optional whitespace and classifies the upcoming JSON value without consuming it.
        fn peek_kind() -> Result<JsonKind, ParseError> => |s| match s.peek_byte()? {
            b'n' => Ok(JsonKind::Null), b't' | b'f' => Ok(JsonKind::Bool),
            b'-' | b'0'..=b'9' => Ok(JsonKind::Number), b'"' => Ok(JsonKind::String),
            b'[' => Ok(JsonKind::Array), b'{' => Ok(JsonKind::Object),
            _ => Err(s.err(ParseErrorKind::UnexpectedByte)),
        };
        /// Consumes a `null` literal.
        fn next_null() -> Result<(), ParseError> => |s| {
            if s.peek_byte()? != b'n' { return Err(s.err(ParseErrorKind::UnexpectedByte)); }
            let (np, kind) = cursor_scan_literal(s.src, s.pos)?;
            debug_assert_eq!(kind, NodeKind::Null);
            s.pos = np;
            Ok(())
        };
        /// Consumes a `true` or `false` boolean literal.
        fn next_bool() -> Result<bool, ParseError> => |s| {
            if !matches!(s.peek_byte()?, b't' | b'f') { return Err(s.err(ParseErrorKind::UnexpectedByte)); }
            let (np, kind) = cursor_scan_literal(s.src, s.pos)?;
            s.pos = np;
            Ok(kind == NodeKind::True)
        };
        /// Consumes a strict RFC 8259 number token and returns its raw ASCII slice and [`node_flags`].
        fn next_number_raw() -> Result<(&'a [u8], u16), ParseError> => |s| {
            let b = s.peek_byte()?;
            if b != b'-' && !b.is_ascii_digit() { return Err(s.err(ParseErrorKind::UnexpectedByte)); }
            let start = s.pos;
            let (end, flags) = cursor_scan_number(s.src, start)?;
            s.pos = end;
            Ok((&s.src[start..end], flags))
        };
        /// Consumes a JSON integer into `i64`.
        fn next_i64() -> Result<i64, ParseError> => |s| {
            let (start, raw) = s.next_int_raw(true)?;
            parse_i64_raw(raw).ok_or_else(|| ParseError::new(start, ParseErrorKind::InvalidNumber))
        };
        /// Consumes a non-negative JSON integer into `u64`.
        fn next_u64() -> Result<u64, ParseError> => |s| {
            let (start, raw) = s.next_int_raw(false)?;
            parse_u64_digits(raw).ok_or_else(|| ParseError::new(start, ParseErrorKind::InvalidNumber))
        };
        /// Consumes a JSON integer into `i128`.
        fn next_i128() -> Result<i128, ParseError> => |s| Ok(s.parse_std(true, true)?.1);
        /// Consumes a non-negative JSON integer into `u128`.
        fn next_u128() -> Result<u128, ParseError> => |s| Ok(s.parse_std(true, false)?.1);
        /// Consumes a JSON number into IEEE-754 `f64`, rejecting overflow to infinity.
        fn next_f64() -> Result<f64, ParseError> => |s| s.next_float(f64::is_finite);
        /// Consumes a JSON number into IEEE-754 `f32`, rejecting overflow to infinity.
        fn next_f32() -> Result<f32, ParseError> => |s| s.next_float(f32::is_finite);
        /// Consumes a JSON string (`Cow::Borrowed` when unescaped, `Cow::Owned` when escaped).
        fn next_str() -> Result<Cow<'a, str>, ParseError> => |s| {
            if s.peek_byte()? != b'"' { return Err(s.err(ParseErrorKind::UnexpectedByte)); }
            s.next_str_after_quote()
        };
        /// Consumes an unescaped JSON string as a zero-copy `&'a str`.
        fn next_borrowed_str() -> Result<&'a str, ParseError> => |s| {
            if s.peek_byte()? != b'"' { return Err(s.err(ParseErrorKind::UnexpectedByte)); }
            let (start, raw, flags) = s.scan_str_raw()?;
            if (flags & node_flags::NEEDS_DECODE) != 0 {
                return Err(ParseError::new(start, ParseErrorKind::InvalidEscape));
            }
            core::str::from_utf8(raw).map_err(|_| ParseError::new(start, ParseErrorKind::InvalidUtf8))
        };
        /// Consumes a JSON byte sequence encoded either as a JSON array of `u8` or a UTF-8 string.
        fn next_bytes() -> Result<Vec<u8>, ParseError> => |s| match s.peek_byte()? {
            b'"' => Ok(s.next_str_after_quote()?.into_owned().into_bytes()),
            b'[' => Vec::<u8>::decode_json(s),
            _ => Err(s.err(ParseErrorKind::UnexpectedByte)),
        };
        /// Opens a JSON object (`{`), enforcing `max_depth`.
        fn begin_object() -> Result<(), ParseError> => |s| s.open_delim(b'{');
        /// Closes an open JSON object (`}`).
        fn end_object() -> Result<(), ParseError> => |s| s.close_delim(b'}');
        /// Opens a JSON array (`[`), enforcing `max_depth`.
        fn begin_array() -> Result<(), ParseError> => |s| s.open_delim(b'[');
        /// Closes an open JSON array (`]`).
        fn end_array() -> Result<(), ParseError> => |s| s.close_delim(b']');
        /// Returns `Ok(true)` if another element is available in an open JSON array, or `Ok(false)` at `]`.
        fn has_next(first: &mut bool) -> Result<bool, ParseError> => |s| Ok(s.step_container(first, b']')?.is_some());
        /// Strictly validates and skips one complete JSON value using stury's SIMD skipper.
        fn skip_value() -> Result<(), ParseError> => |s| { s.skip_ws(); s.pos = cursor_skip_value(s.src, s.pos, s.depth, s.max_depth)?; Ok(()) };
    }

    #[inline]
    fn next_int_raw(&mut self, allow_neg: bool) -> Result<(usize, &'a [u8]), ParseError> {
        self.skip_ws();
        let start = self.pos;
        let (raw, flags) = self.next_number_raw()?;
        if (flags & node_flags::HAS_FRAC_OR_EXP) != 0 || (!allow_neg && raw.first() == Some(&b'-'))
        {
            return Err(ParseError::new(start, ParseErrorKind::InvalidNumber));
        }
        Ok((start, raw))
    }

    #[inline]
    fn parse_std<T: FromStr>(
        &mut self,
        int_only: bool,
        allow_neg: bool,
    ) -> Result<(usize, T), ParseError> {
        let (start, raw) = if int_only {
            self.next_int_raw(allow_neg)?
        } else {
            self.skip_ws();
            (self.pos, self.next_number_raw()?.0)
        };
        let v = core::str::from_utf8(raw)
            .ok()
            .and_then(|s| s.parse::<T>().ok())
            .ok_or_else(|| ParseError::new(start, ParseErrorKind::InvalidNumber))?;
        Ok((start, v))
    }

    #[inline]
    fn next_float<T: FromStr + Copy>(&mut self, ok: fn(T) -> bool) -> Result<T, ParseError> {
        let (s, v): (usize, T) = self.parse_std(false, true)?;
        ok(v)
            .then_some(v)
            .ok_or_else(|| ParseError::new(s, ParseErrorKind::InvalidNumber))
    }

    #[inline]
    fn scan_str_raw(&mut self) -> Result<(usize, &'a [u8], u16), ParseError> {
        let start = self.pos + 1;
        let (end, flags) = cursor_scan_string(self.src, start)?;
        self.pos = end + 1;
        Ok((start, &self.src[start..end], flags))
    }

    #[inline]
    fn next_str_after_quote(&mut self) -> Result<Cow<'a, str>, ParseError> {
        let (start, raw, flags) = self.scan_str_raw()?;
        if (flags & node_flags::NEEDS_DECODE) == 0 {
            return core::str::from_utf8(raw)
                .map(Cow::Borrowed)
                .map_err(|_| ParseError::new(start, ParseErrorKind::InvalidUtf8));
        }
        let mut out = Vec::new();
        unescape_json_string(raw, &mut out).map_err(|k| ParseError::new(start, k))?;
        String::from_utf8(out)
            .map(Cow::Owned)
            .map_err(|_| ParseError::new(start, ParseErrorKind::InvalidUtf8))
    }

    #[inline]
    fn open_delim(&mut self, open: u8) -> Result<(), ParseError> {
        if self.peek_byte()? != open {
            return Err(self.err(ParseErrorKind::UnexpectedByte));
        }
        if self.depth >= self.max_depth {
            return Err(self.err(ParseErrorKind::DepthExceeded));
        }
        self.depth += 1;
        self.pos += 1;
        Ok(())
    }

    #[inline]
    fn close_delim(&mut self, close: u8) -> Result<(), ParseError> {
        if self.peek_byte()? != close {
            return Err(self.err(ParseErrorKind::UnexpectedByte));
        }
        self.pos += 1;
        self.depth = self.depth.saturating_sub(1);
        Ok(())
    }

    #[inline]
    fn step_container(&mut self, first: &mut bool, close: u8) -> Result<Option<u8>, ParseError> {
        let b = self.peek_byte()?;
        if b == close {
            return Ok(None);
        }
        if *first {
            *first = false;
            return Ok(Some(b));
        }
        if b != b',' {
            return Err(self.err(ParseErrorKind::UnexpectedByte));
        }
        self.pos += 1;
        let next = self.peek_byte()?;
        if next == close {
            return Err(self.err(ParseErrorKind::UnexpectedByte));
        }
        Ok(Some(next))
    }

    /// Advances to the next member key inside an open JSON object, consuming `,` and `:`.
    #[inline]
    pub fn next_key(&mut self, first: &mut bool) -> Result<Option<Cow<'a, str>>, ParseError> {
        let Some(b) = self.step_container(first, b'}')? else {
            return Ok(None);
        };
        if b != b'"' {
            return Err(self.err(ParseErrorKind::UnexpectedByte));
        }
        let key = self.next_str_after_quote()?;
        if self.peek_byte()? != b':' {
            return Err(self.err(ParseErrorKind::UnexpectedByte));
        }
        self.pos += 1;
        Ok(Some(key))
    }

    /// Scans the current JSON object without advancing `self` to locate `tag_key`'s string value.
    pub fn find_tag(&self, tag_key: &str) -> Result<Cow<'a, str>, ParseError> {
        let mut scan = self.clone();
        let start = scan.pos;
        scan.begin_object()?;
        let (mut first, mut found) = (true, None);
        while let Some(key) = scan.next_key(&mut first)? {
            if key.as_ref() == tag_key {
                found = Some(scan.next_str()?);
            } else {
                scan.skip_value()?;
            }
        }
        scan.end_object()?;
        found.ok_or_else(|| ParseError::new(start, ParseErrorKind::UnexpectedByte))
    }

    /// Scans an adjacently tagged object in any key order, returning `(tag, content_cursor, close_off)`.
    pub fn scan_adjacent_tag(
        &mut self,
        tag_key: &str,
        content_key: &str,
        deny_unknown: bool,
    ) -> Result<(Cow<'a, str>, Option<JsonCursor<'a>>, usize), ParseError> {
        let start = self.pos;
        self.begin_object()?;
        let (mut first, mut tag, mut cpos, val_depth) = (true, None, None, self.depth);
        while let Some(key) = self.next_key(&mut first)? {
            if key.as_ref() == tag_key {
                tag = Some(self.next_str()?);
            } else if key.as_ref() == content_key {
                self.skip_ws();
                cpos = Some(self.pos);
                self.skip_value()?;
            } else if deny_unknown {
                return Err(self.err(ParseErrorKind::UnexpectedByte));
            } else {
                self.skip_value()?;
            }
        }
        self.end_object()?;
        let close = self.pos;
        let tag = tag.ok_or_else(|| ParseError::new(start, ParseErrorKind::UnexpectedByte))?;
        let content = cpos.map(|pos| JsonCursor {
            src: self.src,
            pos,
            depth: val_depth,
            max_depth: self.max_depth,
        });
        Ok((tag, content, close))
    }
}

/// Pre-indexed key/value-offset view over a JSON object for `#[stury(flatten)]`.
#[derive(Debug)]
pub struct FlatObject<'a> {
    src: &'a [u8],
    start_off: usize,
    close_off: usize,
    depth: usize,
    max_depth: usize,
    entries: Vec<(Cow<'a, str>, usize, bool)>,
}

impl<'a> FlatObject<'a> {
    /// Parses and strictly validates one JSON object from `cur`, recording key/offset pairs.
    pub fn collect(cur: &mut JsonCursor<'a>) -> Result<Self, ParseError> {
        cur.skip_ws();
        let start_off = cur.pos;
        cur.begin_object()?;
        let (val_depth, mut entries, mut first) = (cur.depth, Vec::new(), true);
        while let Some(key) = cur.next_key(&mut first)? {
            cur.skip_ws();
            let val_pos = cur.pos;
            cur.skip_value()?;
            entries.push((key, val_pos, false));
        }
        cur.end_object()?;
        Ok(Self {
            src: cur.src,
            start_off,
            close_off: cur.pos,
            depth: val_depth,
            max_depth: cur.max_depth,
            entries,
        })
    }

    /// Byte offset of the object's opening `{`.
    #[inline]
    #[must_use]
    pub const fn start_offset(&self) -> usize {
        self.start_off
    }

    /// Byte offset immediately past the object's closing `}`.
    #[inline]
    #[must_use]
    pub const fn close_offset(&self) -> usize {
        self.close_off
    }

    /// Marks every entry with key `name` consumed and returns a cursor at the last match.
    pub fn take_last(&mut self, name: &str) -> Option<JsonCursor<'a>> {
        let mut hit = None;
        for (k, off, used) in &mut self.entries {
            if !*used && k.as_ref() == name {
                *used = true;
                hit = Some(*off);
            }
        }
        hit.map(|pos| self.at(pos))
    }

    #[inline]
    const fn at(&self, pos: usize) -> JsonCursor<'a> {
        JsonCursor {
            src: self.src,
            pos,
            depth: self.depth,
            max_depth: self.max_depth,
        }
    }

    /// Marks all entries with key `name` as consumed without decoding them.
    pub fn mark_consumed(&mut self, name: &str) {
        for (k, _, used) in &mut self.entries {
            if k.as_ref() == name {
                *used = true;
            }
        }
    }

    /// Consumes every remaining unconsumed entry in order, invoking `f(key, value_cursor)`.
    pub fn drain_remaining<F>(&mut self, mut f: F) -> Result<(), ParseError>
    where
        F: FnMut(Cow<'a, str>, JsonCursor<'a>) -> Result<(), ParseError>,
    {
        let (src, depth, max_depth) = (self.src, self.depth, self.max_depth);
        for (k, off, used) in &mut self.entries {
            if !*used {
                *used = true;
                let key = core::mem::replace(k, Cow::Borrowed(""));
                f(
                    key,
                    JsonCursor {
                        src,
                        pos: *off,
                        depth,
                        max_depth,
                    },
                )?;
            }
        }
        Ok(())
    }

    /// Returns an error if any member remains unconsumed (`#[stury(deny_unknown_fields)]`).
    pub fn check_all_consumed(&self) -> Result<(), ParseError> {
        for (_, off, used) in &self.entries {
            if !*used {
                return Err(ParseError::new(*off, ParseErrorKind::UnexpectedByte));
            }
        }
        Ok(())
    }
}

/// Compact RFC 8259 JSON byte encoder backed by stury's SIMD escaping and numeric formatters.
#[derive(Debug, Default, Clone)]
pub struct JsonEncoder {
    buf: Vec<u8>,
}

macro_rules! enc_fns {
    ($($(#[$m:meta])* fn $name:ident ($($a:ident : $t:ty),*) => |$s:ident| $body:expr;)*) => {$(
        $(#[$m])* #[inline] pub fn $name(&mut self $(, $a: $t)*) { let $s = self; $body }
    )*};
}

impl JsonEncoder {
    /// Creates an empty [`JsonEncoder`].
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self { buf: Vec::new() }
    }
    /// Creates an empty [`JsonEncoder`] with preallocated output capacity.
    #[inline]
    #[must_use]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }
    /// Consumes the encoder and returns the encoded UTF-8 JSON bytes.
    #[inline]
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.buf
    }
    /// Returns the currently encoded JSON bytes.
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.buf
    }

    #[inline]
    fn write_display<T: Display>(&mut self, v: T) {
        let mut tmp = String::new();
        let _ = write!(&mut tmp, "{v}");
        self.buf.extend_from_slice(tmp.as_bytes());
    }

    enc_fns! {
        /// Writes `null`.
        fn write_null() => |s| s.buf.extend_from_slice(b"null");
        /// Writes `true` or `false`.
        fn write_bool(v: bool) => |s| s.buf.extend_from_slice(if v { b"true" } else { b"false" });
        /// Writes a signed 64-bit integer.
        fn write_i64(v: i64) => |s| write_i64_bytes(v, &mut s.buf);
        /// Writes an unsigned 64-bit integer.
        fn write_u64(v: u64) => |s| write_u64_bytes(v, &mut s.buf);
        /// Writes a signed 128-bit integer.
        fn write_i128(v: i128) => |s| write_i128_bytes(v, &mut s.buf);
        /// Writes an unsigned 128-bit integer.
        fn write_u128(v: u128) => |s| s.write_display(v);
        /// Writes an IEEE-754 `f32` (`null` if non-finite).
        fn write_f32(v: f32) => |s| if v.is_finite() { s.write_display(v); } else { s.write_null(); };
        /// Writes an IEEE-754 `f64` (`null` if non-finite).
        fn write_f64(v: f64) => |s| if v.is_finite() { write_f64_json_bytes(v, &mut s.buf); } else { s.write_null(); };
        /// Writes a double-quoted RFC 8259 JSON string using SIMD escaping.
        fn write_str(st: &str) => |s| write_json_escaped_str(st.as_bytes(), false, &mut s.buf);
        /// Writes a byte slice as a JSON array of unsigned bytes.
        fn write_bytes(bytes: &[u8]) => |s| bytes.encode_json(s);
        /// Writes `[`.
        fn begin_array() => |s| s.buf.push(b'[');
        /// Writes `]`.
        fn end_array() => |s| s.buf.push(b']');
        /// Writes `{`.
        fn begin_object() => |s| s.buf.push(b'{');
        /// Writes `}`.
        fn end_object() => |s| s.buf.push(b'}');
        /// Emits `,` before every element after the first.
        fn array_sep(first: &mut bool) => |s| if *first { *first = false; } else { s.buf.push(b','); };
        /// Writes an optional leading `,`, the escaped JSON object key, and `:`.
        fn object_key(key: &str, first: &mut bool) => |s| { s.array_sep(first); s.write_str(key); s.buf.push(b':'); };
        /// Splices the inner fields of an encoded JSON object (`{...}`) into the current open object.
        fn splice_object_fields(obj_bytes: &[u8], first: &mut bool) => |s| {
            if let Some(inner) = obj_bytes.strip_prefix(b"{").and_then(|x| x.strip_suffix(b"}")) && !inner.is_empty() {
                s.array_sep(first);
                s.buf.extend_from_slice(inner);
            }
        };
    }
}

/// Direct pull-decoding from a non-generic [`JsonCursor`].
pub trait SturyDecode<'de>: Sized {
    /// Decodes `Self` from the current value position of `cur`.
    fn decode_json(cur: &mut JsonCursor<'de>) -> Result<Self, ParseError>;

    /// Decodes `Self` from an already-collected [`FlatObject`] (`#[stury(flatten)]`).
    #[inline]
    fn decode_json_flat(flat: &mut FlatObject<'de>) -> Result<Self, ParseError> {
        Err(ParseError::new(
            flat.start_offset(),
            ParseErrorKind::UnexpectedByte,
        ))
    }

    /// Fallback value when omitted from a JSON object without `#[stury(default)]`.
    #[inline]
    fn missing_field() -> Option<Self> {
        None
    }
}

/// Direct compact RFC 8259 JSON encoding into a [`JsonEncoder`].
pub trait SturyEncode {
    /// Encodes `self` into `enc`.
    fn encode_json(&self, enc: &mut JsonEncoder);

    /// Encodes `self`'s key-value fields into an already-open JSON object (`#[stury(flatten)]`).
    #[inline]
    fn encode_json_fields(&self, enc: &mut JsonEncoder, first: &mut bool) {
        let mut sub = JsonEncoder::new();
        self.encode_json(&mut sub);
        enc.splice_object_fields(sub.as_bytes(), first);
    }
}

/// Decodes `T` directly from UTF-8 JSON bytes with strict RFC 8259 validation and zero DOM.
#[inline]
pub fn from_json_slice<'de, T: SturyDecode<'de>>(bytes: &'de [u8]) -> Result<T, ParseError> {
    from_json_slice_with_options(bytes, ParseOptions::default())
}

/// Decodes `T` directly from UTF-8 JSON bytes with custom [`ParseOptions`].
pub fn from_json_slice_with_options<'de, T: SturyDecode<'de>>(
    bytes: &'de [u8],
    opts: ParseOptions,
) -> Result<T, ParseError> {
    let mut cur = JsonCursor::with_options(bytes, opts);
    if cur.is_eof() {
        return Err(cur.err(ParseErrorKind::Empty));
    }
    let val = T::decode_json(&mut cur)?;
    if !opts.allow_trailing {
        cur.finish()?;
    }
    Ok(val)
}

/// Encodes `val` into compact UTF-8 JSON bytes.
#[inline]
#[must_use]
pub fn to_json_vec<T: SturyEncode + ?Sized>(val: &T) -> Vec<u8> {
    let mut enc = JsonEncoder::with_capacity(64);
    val.encode_json(&mut enc);
    enc.into_bytes()
}

#[inline]
fn parse_u64_digits(digits: &[u8]) -> Option<u64> {
    if digits.is_empty() {
        return None;
    }
    let mut val = 0u64;
    if digits.len() <= 18 {
        let (chunks, rem) = digits.as_chunks::<8>();
        for &c in chunks {
            let v = u64::from_le_bytes(c);
            let lo = v & 0x0F0F_0F0F_0F0F_0F0F;
            if (((v & 0xF0F0_F0F0_F0F0_F0F0) ^ 0x3030_3030_3030_3030)
                | ((lo + 0x0606_0606_0606_0606) & 0x1010_1010_1010_1010))
                != 0
            {
                return None;
            }
            let v2 = ((lo & 0x00FF_00FF_00FF_00FF) * 10) + ((lo >> 8) & 0x00FF_00FF_00FF_00FF);
            let v4 = ((v2 & 0x0000_FFFF_0000_FFFF) * 100) + ((v2 >> 16) & 0x0000_FFFF_0000_FFFF);
            val = val * 100_000_000 + (((v4 & 0x0000_0000_FFFF_FFFF) * 10_000) + (v4 >> 32));
        }
        for &b in rem {
            val = val * 10 + u64::from(b.checked_sub(b'0').filter(|&d| d < 10)?);
        }
    } else {
        for &b in digits {
            let d = u64::from(b.checked_sub(b'0').filter(|&d| d < 10)?);
            val = val.checked_mul(10)?.checked_add(d)?;
        }
    }
    Some(val)
}

#[inline]
fn parse_i64_raw(bytes: &[u8]) -> Option<i64> {
    let (neg, digits) = match bytes.first() {
        Some(&b'-') => (true, &bytes[1..]),
        Some(_) => (false, bytes),
        None => return None,
    };
    let acc = parse_u64_digits(digits)?;
    if neg {
        (acc <= (i64::MAX as u64) + 1).then_some(0u64.wrapping_sub(acc) as i64)
    } else {
        (acc <= i64::MAX as u64).then_some(acc as i64)
    }
}

macro_rules! impl_direct_codec {
    ($($ty:ty => ($dec:ident, $enc:ident)),* $(,)?) => {$(
        impl<'de> SturyDecode<'de> for $ty {
            #[inline] fn decode_json(cur: &mut JsonCursor<'de>) -> Result<Self, ParseError> { cur.$dec() }
        }
        impl SturyEncode for $ty {
            #[inline] fn encode_json(&self, enc: &mut JsonEncoder) { enc.$enc(*self); }
        }
    )*};
}
impl_direct_codec!(
    bool => (next_bool, write_bool),
    i64 => (next_i64, write_i64), u64 => (next_u64, write_u64),
    i128 => (next_i128, write_i128), u128 => (next_u128, write_u128),
    f32 => (next_f32, write_f32), f64 => (next_f64, write_f64),
);

macro_rules! impl_narrow_int {
    ($dec:ident, $enc:ident, $wide:ty; $($ty:ty),+) => {$(
        impl<'de> SturyDecode<'de> for $ty {
            #[inline]
            fn decode_json(cur: &mut JsonCursor<'de>) -> Result<Self, ParseError> {
                cur.skip_ws();
                let start = cur.pos;
                Self::try_from(cur.$dec()?).map_err(|_| ParseError::new(start, ParseErrorKind::InvalidNumber))
            }
        }
        impl SturyEncode for $ty {
            #[inline] fn encode_json(&self, enc: &mut JsonEncoder) { enc.$enc(*self as $wide); }
        }
    )+};
}
impl_narrow_int!(next_i64, write_i64, i64; i8, i16, i32, isize);
impl_narrow_int!(next_u64, write_u64, u64; u8, u16, u32, usize);

impl<'de> SturyDecode<'de> for char {
    #[inline]
    fn decode_json(cur: &mut JsonCursor<'de>) -> Result<Self, ParseError> {
        cur.skip_ws();
        let start = cur.pos;
        let s = cur.next_str()?;
        let mut cs = s.chars();
        match (cs.next(), cs.next()) {
            (Some(c), None) => Ok(c),
            _ => Err(ParseError::new(start, ParseErrorKind::UnexpectedByte)),
        }
    }
}
impl SturyEncode for char {
    #[inline]
    fn encode_json(&self, enc: &mut JsonEncoder) {
        let mut buf = [0u8; 4];
        enc.write_str(self.encode_utf8(&mut buf));
    }
}

macro_rules! impl_str_codec {
    (dec: $([$($g:tt)*] $dt:ty => |$c:ident| $db:expr);* $(;)?;
     enc: $($et:ty),+ $(,)?) => {
        $(impl<'de $($g)*> SturyDecode<'de> for $dt {
            #[inline] fn decode_json($c: &mut JsonCursor<'de>) -> Result<Self, ParseError> { $db }
        })*
        $(impl SturyEncode for $et {
            #[inline] fn encode_json(&self, enc: &mut JsonEncoder) { enc.write_str(self); }
        })+
    };
}
impl_str_codec! {
    dec: [] String => |c| Ok(c.next_str()?.into_owned());
         [: 'a, 'a] &'a str => |c| c.next_borrowed_str();
         [: 'a, 'a] Cow<'a, str> => |c| c.next_str();
    enc: str, String, Cow<'_, str>
}

macro_rules! impl_deref_encode {
    ($($ty:ty),+) => {$(
        impl<T: SturyEncode + ?Sized> SturyEncode for $ty {
            #[inline] fn encode_json(&self, enc: &mut JsonEncoder) { (**self).encode_json(enc); }
            #[inline] fn encode_json_fields(&self, enc: &mut JsonEncoder, first: &mut bool) { (**self).encode_json_fields(enc, first); }
        }
    )+};
}
impl_deref_encode!(&T, Box<T>);

impl<'de, T: SturyDecode<'de>> SturyDecode<'de> for Option<T> {
    #[inline]
    fn decode_json(cur: &mut JsonCursor<'de>) -> Result<Self, ParseError> {
        if cur.peek_byte()? == b'n' {
            cur.next_null()?;
            Ok(None)
        } else {
            Ok(Some(T::decode_json(cur)?))
        }
    }
    #[inline]
    fn decode_json_flat(flat: &mut FlatObject<'de>) -> Result<Self, ParseError> {
        Ok(flat
            .entries
            .iter()
            .any(|(_, _, u)| !*u)
            .then(|| T::decode_json_flat(flat).ok())
            .flatten())
    }
    #[inline]
    fn missing_field() -> Option<Self> {
        Some(None)
    }
}
impl<T: SturyEncode> SturyEncode for Option<T> {
    #[inline]
    fn encode_json(&self, enc: &mut JsonEncoder) {
        match self {
            Some(v) => v.encode_json(enc),
            None => enc.write_null(),
        }
    }
    #[inline]
    fn encode_json_fields(&self, enc: &mut JsonEncoder, first: &mut bool) {
        if let Some(v) = self {
            v.encode_json_fields(enc, first);
        }
    }
}

impl<'de, T: SturyDecode<'de>> SturyDecode<'de> for Box<T> {
    #[inline]
    fn decode_json(cur: &mut JsonCursor<'de>) -> Result<Self, ParseError> {
        Ok(Box::new(T::decode_json(cur)?))
    }
    #[inline]
    fn decode_json_flat(flat: &mut FlatObject<'de>) -> Result<Self, ParseError> {
        Ok(Box::new(T::decode_json_flat(flat)?))
    }
}

impl<'de, T: SturyDecode<'de>> SturyDecode<'de> for Vec<T> {
    fn decode_json(cur: &mut JsonCursor<'de>) -> Result<Self, ParseError> {
        cur.begin_array()?;
        let (mut out, mut first) = (Vec::new(), true);
        while cur.has_next(&mut first)? {
            out.push(T::decode_json(cur)?);
        }
        cur.end_array()?;
        Ok(out)
    }
}
impl<T: SturyEncode> SturyEncode for [T] {
    fn encode_json(&self, enc: &mut JsonEncoder) {
        enc.begin_array();
        let mut first = true;
        for item in self {
            enc.array_sep(&mut first);
            item.encode_json(enc);
        }
        enc.end_array();
    }
}
macro_rules! impl_slice_encode {
    ($([$($g:tt)*] $ty:ty);+ $(;)?) => {$(
        impl<T: SturyEncode $($g)*> SturyEncode for $ty {
            #[inline] fn encode_json(&self, enc: &mut JsonEncoder) { self.as_slice().encode_json(enc); }
        }
    )+};
}
impl_slice_encode!([] Vec<T>; [, const N: usize] [T; N]);

impl<'de, V: SturyDecode<'de>> SturyDecode<'de> for BTreeMap<String, V> {
    fn decode_json(cur: &mut JsonCursor<'de>) -> Result<Self, ParseError> {
        cur.begin_object()?;
        let (mut out, mut first) = (BTreeMap::new(), true);
        while let Some(k) = cur.next_key(&mut first)? {
            out.insert(k.into_owned(), V::decode_json(cur)?);
        }
        cur.end_object()?;
        Ok(out)
    }
    fn decode_json_flat(flat: &mut FlatObject<'de>) -> Result<Self, ParseError> {
        let mut out = BTreeMap::new();
        flat.drain_remaining(|k, mut vc| {
            out.insert(k.into_owned(), V::decode_json(&mut vc)?);
            Ok(())
        })?;
        Ok(out)
    }
}

impl<K: AsRef<str>, V: SturyEncode> SturyEncode for BTreeMap<K, V> {
    fn encode_json(&self, enc: &mut JsonEncoder) {
        enc.begin_object();
        let mut first = true;
        self.encode_json_fields(enc, &mut first);
        enc.end_object();
    }
    fn encode_json_fields(&self, enc: &mut JsonEncoder, first: &mut bool) {
        for (k, v) in self {
            enc.object_key(k.as_ref(), first);
            v.encode_json(enc);
        }
    }
}

impl<'de, T: SturyDecode<'de>, const N: usize> SturyDecode<'de> for [T; N] {
    fn decode_json(cur: &mut JsonCursor<'de>) -> Result<Self, ParseError> {
        cur.skip_ws();
        let start = cur.pos;
        cur.begin_array()?;
        let (mut out, mut first) = (Vec::with_capacity(N), true);
        while cur.has_next(&mut first)? {
            if out.len() >= N {
                return Err(cur.err(ParseErrorKind::UnexpectedByte));
            }
            out.push(T::decode_json(cur)?);
        }
        cur.end_array()?;
        out.try_into()
            .map_err(|_| ParseError::new(start, ParseErrorKind::UnexpectedByte))
    }
}

macro_rules! impl_null_unit {
    ($($($g:ident),* ; $ty:ty => $val:expr, $miss:expr);* $(;)?) => {$(
        impl<'de $(, $g)*> SturyDecode<'de> for $ty {
            #[inline] fn decode_json(cur: &mut JsonCursor<'de>) -> Result<Self, ParseError> { cur.next_null()?; Ok($val) }
            #[inline] fn missing_field() -> Option<Self> { $miss }
        }
        impl<$($g),*> SturyEncode for $ty {
            #[inline] fn encode_json(&self, enc: &mut JsonEncoder) { enc.write_null(); }
        }
    )*};
}
impl_null_unit!(; () => (), None; T; PhantomData<T> => PhantomData, Some(PhantomData));

macro_rules! impl_tuples {
    ($(($($idx:tt : $T:ident),+)),* $(,)?) => {$(
        impl<'de, $($T: SturyDecode<'de>),+> SturyDecode<'de> for ($($T,)+) {
            fn decode_json(cur: &mut JsonCursor<'de>) -> Result<Self, ParseError> {
                cur.begin_array()?;
                let mut first = true;
                let res = ($({
                    if !cur.has_next(&mut first)? { return Err(cur.err(ParseErrorKind::UnexpectedByte)); }
                    $T::decode_json(cur)?
                },)+);
                if cur.has_next(&mut first)? { return Err(cur.err(ParseErrorKind::UnexpectedByte)); }
                cur.end_array()?;
                Ok(res)
            }
        }
        impl<$($T: SturyEncode),+> SturyEncode for ($($T,)+) {
            fn encode_json(&self, enc: &mut JsonEncoder) {
                enc.begin_array();
                let mut first = true;
                $(enc.array_sep(&mut first); self.$idx.encode_json(enc);)+
                enc.end_array();
            }
        }
    )*};
}
impl_tuples!(
    (0: T0), (0: T0, 1: T1), (0: T0, 1: T1, 2: T2), (0: T0, 1: T1, 2: T2, 3: T3),
    (0: T0, 1: T1, 2: T2, 3: T3, 4: T4), (0: T0, 1: T1, 2: T2, 3: T3, 4: T4, 5: T5),
    (0: T0, 1: T1, 2: T2, 3: T3, 4: T4, 5: T5, 6: T6),
    (0: T0, 1: T1, 2: T2, 3: T3, 4: T4, 5: T5, 6: T6, 7: T7),
);
