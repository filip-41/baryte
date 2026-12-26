//! Non-generic pull-based RFC 8259 JSON cursor, [`SturyDecode`] / [`SturyEncode`] traits, and
//! compact SIMD-escaped [`JsonEncoder`] (`no_std + alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::{self, Write as _};
use core::marker::PhantomData;
use core::str::FromStr;

use super::{
    ParseOptions, common::is_valid_value_follow, cursor_scan_literal, cursor_scan_number,
    cursor_scan_string, cursor_skip_value, cursor_unescape_string, try_init_array,
};
use crate::kern::IsaTier;
use crate::model::write::{
    write_f32_json_bytes, write_f64_json_bytes, write_i64_bytes, write_i128_bytes,
    write_json_escaped_str, write_u64_bytes,
};
use crate::model::{DEFAULT_MAX_DEPTH, NodeKind, ParseError, ParseErrorKind, node_flags};

/// Default maximum container nesting depth for recursive [`JsonCursor`] / `SturyDecode` calls.
pub const DEFAULT_RECURSIVE_MAX_DEPTH: usize = 128;
const MAX_RECURSIVE_DEPTH: usize = 256;

/// Coarse classification of the next JSON value at a [`JsonCursor`] position.
#[non_exhaustive]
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

/// Content state returned by [`JsonCursor::begin_adjacent_tag`].
#[derive(Debug)]
pub enum AdjacentContent<'a> {
    /// No `content` key was present (enclosing object already closed).
    None,
    /// Cursor is positioned directly at the `content` value inside the still-open object.
    Inline,
    /// `content` appeared before `tag`; decode from this sub-cursor (outer object already closed).
    Deferred(JsonCursor<'a>),
}

#[cold]
#[inline(never)]
fn parse_err(pos: usize, kind: ParseErrorKind) -> ParseError {
    ParseError::new(pos, kind)
}

macro_rules! cur_fns {
    (hot: $($(#[$m:meta])* fn $name:ident ($($a:ident : $t:ty),*) -> $ret:ty => |$s:ident| $body:expr;)*
     cold: $($(#[$cm:meta])* fn $cname:ident ($($ca:ident : $ct:ty),*) -> $cret:ty => |$cs:ident| $cbody:expr;)*) => {
        $($(#[$m])* #[inline] pub fn $name(&mut self $(, $a: $t)*) -> $ret { let $s = self; $body })*
        $($(#[$cm])* pub fn $cname(&mut self $(, $ca: $ct)*) -> $cret { let $cs = self; $cbody })*
    };
}

/// Non-generic pull-based strict RFC 8259 JSON cursor over a raw UTF-8 byte slice.
#[derive(Debug, Clone)]
pub struct JsonCursor<'a> {
    src: &'a [u8],
    pos: usize,
    depth: usize,
    max_depth: usize,
    tier: IsaTier,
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
        let max_depth = if opts.max_depth == DEFAULT_MAX_DEPTH {
            DEFAULT_RECURSIVE_MAX_DEPTH
        } else {
            opts.max_depth.min(MAX_RECURSIVE_DEPTH)
        };
        Self {
            src,
            pos,
            depth: 0,
            max_depth,
            tier: crate::kern::detect_tier(),
        }
    }
    /// Returns the current zero-based byte offset in the input slice.
    #[inline]
    #[must_use]
    pub const fn pos(&self) -> usize {
        self.pos
    }
    /// Advances the cursor directly to a previously validated offset inside the input slice.
    #[inline]
    pub fn seek(&mut self, pos: usize) {
        self.pos = pos.min(self.src.len());
    }
    #[inline(always)]
    fn sub(&self, pos: usize, depth: usize) -> Self {
        Self {
            pos,
            depth,
            ..*self
        }
    }
    #[inline(always)]
    fn err(&self, kind: ParseErrorKind) -> ParseError {
        parse_err(self.pos, kind)
    }

    #[inline(always)]
    fn skip_ws(&mut self) {
        if self.src.get(self.pos).is_none_or(|&b| b <= b' ') {
            self.skip_ws_slow();
        }
    }
    fn skip_ws_slow(&mut self) {
        let s = self.src;
        while self.pos < s.len() && matches!(s[self.pos], b' ' | b'\n' | b'\r' | b'\t') {
            self.pos += 1;
        }
    }
    #[inline(always)]
    fn expect_byte(&mut self, ch: u8) -> Result<(), ParseError> {
        if self.peek_byte()? != ch {
            return Err(self.err(ParseErrorKind::UnexpectedByte));
        }
        self.pos += 1;
        Ok(())
    }

    /// Speculatively matches pre-encoded `"key":` / `,"key":` at `pos`, clearing `first` on hit.
    #[doc(hidden)]
    #[inline(always)]
    pub fn eat_key_lit(&mut self, first: &mut bool, lit: &[u8], comma_lit: &[u8]) -> bool {
        let (rest, fast) = (&self.src[self.pos..], if *first { lit } else { comma_lit });
        if rest.starts_with(fast) {
            (self.pos, *first) = (self.pos + fast.len(), false);
            return true;
        }
        rest.first()
            .is_some_and(|&b| b <= b' ' || (!*first && b == b','))
            && self.eat_key_lit_ws(first, lit)
    }
    fn eat_key_lit_ws(&mut self, first: &mut bool, lit: &[u8]) -> bool {
        self.skip_ws_slow();
        let save = self.pos;
        if !*first {
            if self.src.get(self.pos) != Some(&b',') {
                return false;
            }
            self.pos += 1;
            self.skip_ws_slow();
        }
        if self.src[self.pos..].starts_with(lit) {
            (self.pos, *first) = (self.pos + lit.len(), false);
            return true;
        }
        self.pos = save;
        false
    }

    /// Consumes closing `}` (after optional ASCII whitespace) if present, decrementing depth.
    #[doc(hidden)]
    #[inline(always)]
    pub fn eat_close_object(&mut self) -> bool {
        let ok = self.peek_byte().ok() == Some(b'}');
        if ok {
            (self.pos, self.depth) = (self.pos + 1, self.depth.saturating_sub(1));
        }
        ok
    }

    /// Validates the RFC 8259 follow delimiter after a root value when `allow_trailing` is set.
    #[inline]
    pub(crate) fn check_root_follow(&self) -> Result<(), ParseError> {
        let Some(&next) = self.src.get(self.pos) else {
            return Ok(());
        };
        let prev = self
            .pos
            .checked_sub(1)
            .and_then(|i| self.src.get(i).copied());
        if is_valid_value_follow(next, 0, true, matches!(prev, Some(b'"' | b'}' | b']'))) {
            return Ok(());
        }
        Err(self.err(if prev.is_some_and(|b| b.is_ascii_digit()) {
            ParseErrorKind::InvalidNumber
        } else {
            ParseErrorKind::UnexpectedByte
        }))
    }

    cur_fns! {
        hot:
        /// Skips optional whitespace and returns `true` if no bytes remain.
        #[must_use] fn is_eof() -> bool => |s| { s.skip_ws(); s.pos >= s.src.len() };
        /// Skips trailing whitespace and rejects any leftover non-whitespace bytes.
        fn finish() -> Result<(), ParseError> => |s| { s.skip_ws(); if s.pos < s.src.len() { Err(s.err(ParseErrorKind::TrailingBytes)) } else { Ok(()) } };
        /// Skips optional whitespace and returns the next byte without consuming it.
        fn peek_byte() -> Result<u8, ParseError> => |s| { s.skip_ws(); s.src.get(s.pos).copied().ok_or_else(|| s.err(ParseErrorKind::UnexpectedEof)) };
        /// Skips optional whitespace and classifies the upcoming JSON value without consuming it.
        fn peek_kind() -> Result<JsonKind, ParseError> => |s| match s.peek_byte()? {
            b'n' => Ok(JsonKind::Null), b't' | b'f' => Ok(JsonKind::Bool), b'-' | b'0'..=b'9' => Ok(JsonKind::Number),
            b'"' => Ok(JsonKind::String), b'[' => Ok(JsonKind::Array), b'{' => Ok(JsonKind::Object), _ => Err(s.err(ParseErrorKind::UnexpectedByte)),
        };
        /// Consumes a `null` literal.
        fn next_null() -> Result<(), ParseError> => |s| {
            if s.peek_byte()? != b'n' { return Err(s.err(ParseErrorKind::UnexpectedByte)); }
            if s.src[s.pos..].starts_with(b"null") { s.pos += 4; return Ok(()); }
            s.pos = cursor_scan_literal(s.src, s.pos)?.0; Ok(())
        };
        /// Consumes a `true` or `false` boolean literal.
        fn next_bool() -> Result<bool, ParseError> => |s| match s.peek_byte()? {
            b't' if s.src[s.pos..].starts_with(b"true") => { s.pos += 4; Ok(true) }
            b'f' if s.src[s.pos..].starts_with(b"false") => { s.pos += 5; Ok(false) }
            b't' | b'f' => { let (np, k) = cursor_scan_literal(s.src, s.pos)?; s.pos = np; Ok(k == NodeKind::True) }
            _ => Err(s.err(ParseErrorKind::UnexpectedByte)),
        };
        /// Consumes a strict RFC 8259 number token and returns its raw ASCII slice and [`node_flags`].
        fn next_number_raw() -> Result<(&'a [u8], u16), ParseError> => |s| { let (_, r, f) = s.next_num_str()?; Ok((r.as_bytes(), f)) };
        /// Consumes a JSON integer into `i64`.
        fn next_i64() -> Result<i64, ParseError> => |s| {
            s.skip_ws();
            let neg = s.src.get(s.pos) == Some(&b'-');
            if let Some((v, np)) = s.scan_u64_inline(s.pos + usize::from(neg)) {
                s.pos = np;
                return Ok(if neg { 0u64.wrapping_sub(v) as i64 } else { v as i64 });
            }
            let (st, raw) = s.next_int_str(true)?;
            parse_i64_raw(raw.as_bytes()).ok_or_else(|| parse_err(st, ParseErrorKind::InvalidNumber))
        };
        /// Consumes a non-negative JSON integer into `u64`.
        fn next_u64() -> Result<u64, ParseError> => |s| {
            s.skip_ws();
            if let Some((v, np)) = s.scan_u64_inline(s.pos) { s.pos = np; return Ok(v); }
            let (st, raw) = s.next_int_str(false)?;
            parse_u64_digits(raw.as_bytes()).ok_or_else(|| parse_err(st, ParseErrorKind::InvalidNumber))
        };
        /// Consumes a JSON number into IEEE-754 `f64`, rejecting overflow to infinity.
        fn next_f64() -> Result<f64, ParseError> => |s| {
            s.skip_ws();
            if let Some((v, np)) = s.scan_f64_inline(s.pos) { s.pos = np; return Ok(v); }
            s.next_float::<f64>(f64::is_finite)
        };
        /// Consumes a JSON string (`Cow::Borrowed` when unescaped, `Cow::Owned` when escaped).
        fn next_str() -> Result<Cow<'a, str>, ParseError> => |s| { if s.peek_byte()? != b'"' { return Err(s.err(ParseErrorKind::UnexpectedByte)); } s.next_str_after_quote() };
        /// Consumes an unescaped JSON string as a zero-copy `&'a str`.
        fn next_borrowed_str() -> Result<&'a str, ParseError> => |s| {
            if s.peek_byte()? != b'"' { return Err(s.err(ParseErrorKind::UnexpectedByte)); }
            let start = s.pos + 1;
            let (end, u) = cursor_scan_string(s.src, start, s.tier)?;
            s.pos = end + 1;
            u.ok_or_else(|| parse_err(start, ParseErrorKind::InvalidEscape))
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
        /// Advances to the next member key inside an open JSON object, consuming `,` and `:`.
        fn next_key(first: &mut bool) -> Result<Option<Cow<'a, str>>, ParseError> => |s| {
            let Some(b) = s.step_container(first, b'}')? else { return Ok(None); };
            if b != b'"' { return Err(s.err(ParseErrorKind::UnexpectedByte)); }
            let key = s.next_str_after_quote()?;
            s.expect_byte(b':')?;
            Ok(Some(key))
        };
        /// Single-pass fast path for internally tagged objects when `tag_key` is the first member.
        fn try_first_tag(tag_key: &str) -> Result<Option<Cow<'a, str>>, ParseError> => |s| {
            let save = s.clone();
            s.begin_object()?;
            let mut first = true;
            if let Some(k) = s.next_key(&mut first)? && &*k == tag_key { return Ok(Some(s.next_str()?)); }
            *s = save;
            Ok(None)
        };

        cold:
        /// Consumes a JSON integer into `i128`.
        fn next_i128() -> Result<i128, ParseError> => |s| s.parse_int_std(true);
        /// Consumes a non-negative JSON integer into `u128`.
        fn next_u128() -> Result<u128, ParseError> => |s| s.parse_int_std(false);
        /// Consumes a JSON number into IEEE-754 `f32`, rejecting overflow to infinity.
        fn next_f32() -> Result<f32, ParseError> => |s| s.next_float::<f32>(f32::is_finite);
        /// Consumes a JSON byte sequence encoded either as a JSON array of `u8` or a UTF-8 string.
        fn next_bytes() -> Result<Vec<u8>, ParseError> => |s| match s.peek_byte()? {
            b'"' => Ok(s.next_str_after_quote()?.into_owned().into_bytes()), b'[' => Vec::<u8>::decode_json(s), _ => Err(s.err(ParseErrorKind::UnexpectedByte)),
        };
        /// Strictly validates and skips one complete JSON value using stury's SIMD skipper.
        fn skip_value() -> Result<(), ParseError> => |s| match s.peek_byte()? {
            b'"' => { let (e, _) = cursor_scan_string(s.src, s.pos + 1, s.tier)?; s.pos = e + 1; Ok(()) }
            b'-' | b'0'..=b'9' => { s.pos = cursor_scan_number(s.src, s.pos)?.0; Ok(()) }
            b't' | b'f' | b'n' => { s.pos = cursor_scan_literal(s.src, s.pos)?.0; Ok(()) }
            _ => { s.pos = cursor_skip_value(s.src, s.pos, s.depth, s.max_depth, s.tier)?; Ok(()) }
        };
        /// Completes an open object started by [`Self::begin_adjacent_tag`] or [`Self::try_first_tag`].
        fn finish_adjacent_tag(deny_unknown: bool) -> Result<(), ParseError> => |s| {
            let mut first = false;
            while s.next_key(&mut first)?.is_some() {
                if deny_unknown { return Err(s.err(ParseErrorKind::UnexpectedByte)); }
                s.skip_value()?;
            }
            s.end_object()
        };
    }

    #[inline(always)]
    fn scan_u64_inline(&self, start: usize) -> Option<(u64, usize)> {
        let b = *self.src.get(start)?;
        if b == b'0' {
            return (!matches!(
                self.src.get(start + 1),
                Some(b'0'..=b'9' | b'.' | b'e' | b'E')
            ))
            .then_some((0, start + 1));
        }
        let d0 = b.wrapping_sub(b'0');
        if d0 >= 10 {
            return None;
        }
        let (mut val, mut p, lim) = (u64::from(d0), start + 1, (start + 18).min(self.src.len()));
        while p < lim {
            let d = self.src[p].wrapping_sub(b'0');
            if d >= 10 {
                break;
            }
            val = val * 10 + u64::from(d);
            p += 1;
        }
        (!matches!(self.src.get(p), Some(b'0'..=b'9' | b'.' | b'e' | b'E'))).then_some((val, p))
    }

    #[inline]
    fn scan_f64_inline(&self, start: usize) -> Option<(f64, usize)> {
        let s = &self.src[start..];
        let neg = s.first() == Some(&b'-');
        let mut p = usize::from(neg);
        let (mut mantissa, mut sig, mut exp10) = (0u64, 0u32, 0i32);
        match *s.get(p)? {
            b'0' => {
                p += 1;
                if s.get(p).is_some_and(u8::is_ascii_digit) {
                    return None;
                }
            }
            b'1'..=b'9' => p = scan_dec_digits(s, p, &mut mantissa, &mut sig)?,
            _ => return None,
        }
        if s.get(p) == Some(&b'.') {
            p += 1;
            let frac_start = p;
            while sig <= 11
                && let Some(c) = parse_8_digits_swar(s, p)
            {
                (mantissa, p) = (mantissa * 100_000_000 + c, p + 8);
                sig += u32::from(mantissa != 0) * 8;
            }
            if sig <= 15
                && let Some(c) = parse_4_digits_swar(s, p)
            {
                (mantissa, p) = (mantissa * 10_000 + c, p + 4);
                sig += u32::from(mantissa != 0) * 4;
            }
            p = scan_dec_digits(s, p, &mut mantissa, &mut sig)?;
            if p == frac_start {
                return None;
            }
            exp10 = -((p - frac_start) as i32);
        }
        if s.get(p).is_some_and(|&b| (b | 0x20) == b'e') {
            p += 1;
            let en = s.get(p) == Some(&b'-');
            p += usize::from(en || s.get(p) == Some(&b'+'));
            let (es, mut pe) = (p, 0i32);
            while let Some(d) = s.get(p).map(|b| b.wrapping_sub(b'0')).filter(|&d| d < 10) {
                pe = (pe * 10 + i32::from(d)).min(10_000);
                p += 1;
            }
            if p == es {
                return None;
            }
            exp10 = if pe >= 10_000 {
                10_000
            } else {
                exp10 + if en { -pe } else { pe }
            };
        }
        if mantissa == 0 {
            return (p <= 1024).then_some((if neg { -0.0 } else { 0.0 }, start + p));
        }
        if mantissa <= (1u64 << 53) && (-22..=22).contains(&exp10) {
            let m = mantissa as f64;
            let v = if exp10 >= 0 {
                m * POW10_F64[exp10 as usize]
            } else {
                m / POW10_F64[(-exp10) as usize]
            };
            return Some((if neg { -v } else { v }, start + p));
        }
        eisel_lemire_f64(neg, mantissa, exp10).map(|v| (v, start + p))
    }

    #[inline]
    fn next_num_str(&mut self) -> Result<(usize, &'a str, u16), ParseError> {
        let b = self.peek_byte()?;
        if b != b'-' && !b.is_ascii_digit() {
            return Err(self.err(ParseErrorKind::UnexpectedByte));
        }
        let start = self.pos;
        let (end, s, flags) = cursor_scan_number(self.src, start)?;
        self.pos = end;
        Ok((start, s, flags))
    }
    #[inline]
    fn next_int_str(&mut self, allow_neg: bool) -> Result<(usize, &'a str), ParseError> {
        let (s, raw, flags) = self.next_num_str()?;
        if (flags & node_flags::HAS_FRAC_OR_EXP) != 0 || (!allow_neg && raw.starts_with('-')) {
            return Err(parse_err(s, ParseErrorKind::InvalidNumber));
        }
        Ok((s, raw))
    }
    fn parse_int_std<T: FromStr>(&mut self, allow_neg: bool) -> Result<T, ParseError> {
        let (s, raw) = self.next_int_str(allow_neg)?;
        raw.parse::<T>()
            .map_err(|_| parse_err(s, ParseErrorKind::InvalidNumber))
    }
    #[inline]
    fn next_float<T: FromStr + Copy>(&mut self, ok: fn(T) -> bool) -> Result<T, ParseError> {
        let (s, raw, _) = self.next_num_str()?;
        raw.parse::<T>()
            .ok()
            .filter(|&v| ok(v))
            .ok_or_else(|| parse_err(s, ParseErrorKind::InvalidNumber))
    }
    #[inline]
    fn next_str_after_quote(&mut self) -> Result<Cow<'a, str>, ParseError> {
        let start = self.pos + 1;
        let (end, unescaped) = cursor_scan_string(self.src, start, self.tier)?;
        self.pos = end + 1;
        match unescaped {
            Some(s) => Ok(Cow::Borrowed(s)),
            None => cursor_unescape_string(&self.src[start..end], start).map(Cow::Owned),
        }
    }
    #[inline(always)]
    fn open_delim(&mut self, open: u8) -> Result<(), ParseError> {
        if self.depth >= self.max_depth && self.peek_byte()? == open {
            return Err(self.err(ParseErrorKind::DepthExceeded));
        }
        self.expect_byte(open)?;
        self.depth += 1;
        Ok(())
    }
    #[inline(always)]
    fn close_delim(&mut self, close: u8) -> Result<(), ParseError> {
        self.expect_byte(close)?;
        self.depth = self.depth.saturating_sub(1);
        Ok(())
    }
    #[inline(always)]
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
            Err(self.err(ParseErrorKind::UnexpectedByte))
        } else {
            Ok(Some(next))
        }
    }

    /// Scans the current JSON object without advancing `self`, returning `(tag_value, end_pos)`.
    pub fn find_tag(&self, tag_key: &str) -> Result<(Cow<'a, str>, usize), ParseError> {
        let (mut scan, mut first, mut found, start) = (self.clone(), true, None, self.pos);
        scan.begin_object()?;
        while let Some(key) = scan.next_key(&mut first)? {
            if &*key == tag_key {
                found = Some(scan.next_str()?);
            } else {
                scan.skip_value()?;
            }
        }
        scan.end_object()?;
        Ok((
            found.ok_or_else(|| parse_err(start, ParseErrorKind::UnexpectedByte))?,
            scan.pos,
        ))
    }

    /// Begins decoding an adjacently tagged object, decoding `content` inline when `tag_key` precedes it.
    pub fn begin_adjacent_tag(
        &mut self,
        tag_key: &str,
        content_key: &str,
        deny_unknown: bool,
    ) -> Result<(Cow<'a, str>, AdjacentContent<'a>, usize), ParseError> {
        let start = self.pos;
        self.begin_object()?;
        let (mut first, mut tag, mut cpos, vd) = (true, None, None, self.depth);
        while let Some(key) = self.next_key(&mut first)? {
            if &*key == tag_key {
                tag = Some(self.next_str()?);
            } else if &*key == content_key {
                if let Some(t) = tag {
                    return Ok((t, AdjacentContent::Inline, self.pos));
                }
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
        let tag = tag.ok_or_else(|| parse_err(start, ParseErrorKind::UnexpectedByte))?;
        let content = cpos.map_or(AdjacentContent::None, |p| {
            AdjacentContent::Deferred(self.sub(p, vd))
        });
        Ok((tag, content, self.pos))
    }
}

#[inline(always)]
fn key_hash_bit(k: &str) -> u64 {
    let b = k.as_bytes();
    let h = b.len().wrapping_mul(31)
        ^ usize::from(b.first().copied().unwrap_or(0))
        ^ (usize::from(b.last().copied().unwrap_or(0)) << 3);
    1u64 << (h & 63)
}

/// Pre-indexed key/value-offset view over a JSON object for `#[stury(flatten)]`.
#[derive(Debug)]
pub struct FlatObject<'a> {
    base: JsonCursor<'a>,
    start_off: usize,
    close_off: usize,
    entries: Vec<(Cow<'a, str>, usize, bool)>,
    by_key: Vec<usize>,
    first_unused: usize,
    maybe_dup: bool,
}

impl<'a> FlatObject<'a> {
    /// Parses and strictly validates one JSON object from `cur`, recording key/offset pairs.
    pub fn collect(cur: &mut JsonCursor<'a>) -> Result<Self, ParseError> {
        cur.skip_ws();
        let start_off = cur.pos;
        cur.begin_object()?;
        let (vd, mut entries, mut first, mut seen, mut maybe_dup) =
            (cur.depth, Vec::with_capacity(16), true, 0u64, false);
        while let Some(key) = cur.next_key(&mut first)? {
            cur.skip_ws();
            let val_pos = cur.pos;
            cur.skip_value()?;
            let bit = key_hash_bit(&key);
            maybe_dup |= (seen & bit) != 0;
            seen |= bit;
            entries.push((key, val_pos, false));
        }
        cur.end_object()?;
        let by_key = if entries.len() > 16 {
            let mut idx: Vec<usize> = (0..entries.len()).collect();
            idx.sort_unstable_by(|&a, &b| entries[a].0.cmp(&entries[b].0).then(a.cmp(&b)));
            idx
        } else {
            Vec::new()
        };
        Ok(Self {
            base: cur.sub(start_off, vd),
            start_off,
            close_off: cur.pos,
            entries,
            by_key,
            first_unused: 0,
            maybe_dup,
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
    /// Captures the current consumed-entry mask for transactional rollback.
    #[must_use]
    pub fn snapshot_used(&self) -> Vec<bool> {
        self.entries.iter().map(|(_, _, u)| *u).collect()
    }
    /// Restores a previously captured consumed-entry mask.
    pub fn restore_used(&mut self, snap: &[bool]) {
        for ((_, _, u), &w) in self.entries.iter_mut().zip(snap) {
            *u = w;
        }
        self.first_unused = 0;
    }

    /// Marks every entry with key `name` consumed and returns a cursor at the last match.
    pub fn take_last(&mut self, name: &str) -> Option<JsonCursor<'a>> {
        let mut hit = None;
        if self.by_key.is_empty() {
            while self.first_unused < self.entries.len() && self.entries[self.first_unused].2 {
                self.first_unused += 1;
            }
            for (k, off, used) in &mut self.entries[self.first_unused..] {
                if !*used && &**k == name {
                    *used = true;
                    hit = Some(*off);
                    if !self.maybe_dup {
                        break;
                    }
                }
            }
        } else {
            let mut pos = self
                .by_key
                .partition_point(|&i| self.entries[i].0.as_ref() < name);
            while let Some(&idx) = self.by_key.get(pos) {
                let (k, off, used) = &mut self.entries[idx];
                if k.as_ref() != name {
                    break;
                }
                if !*used {
                    *used = true;
                    hit = Some(*off);
                }
                pos += 1;
            }
        }
        hit.map(|p| self.base.sub(p, self.base.depth))
    }

    /// Marks all entries with key `name` as consumed without decoding them.
    pub fn mark_consumed(&mut self, name: &str) {
        let _ = self.take_last(name);
    }
    /// Consumes every remaining unconsumed entry in order, invoking `f(key, value_cursor)`.
    pub fn drain_remaining<F: FnMut(Cow<'a, str>, JsonCursor<'a>) -> Result<(), ParseError>>(
        &mut self,
        mut f: F,
    ) -> Result<(), ParseError> {
        let base = self.base.clone();
        for (k, off, used) in &mut self.entries {
            if !*used {
                *used = true;
                f(
                    core::mem::replace(k, Cow::Borrowed("")),
                    base.sub(*off, base.depth),
                )?;
            }
        }
        Ok(())
    }
    /// Returns an error if any member remains unconsumed (`#[stury(deny_unknown_fields)]`).
    pub fn check_all_consumed(&self) -> Result<(), ParseError> {
        for (_, off, used) in &self.entries {
            if !*used {
                return Err(parse_err(*off, ParseErrorKind::UnexpectedByte));
            }
        }
        Ok(())
    }
}

struct VecFmt<'a>(&'a mut Vec<u8>);
impl fmt::Write for VecFmt<'_> {
    #[inline]
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.0.extend_from_slice(s.as_bytes());
        Ok(())
    }
}

/// Compact RFC 8259 JSON byte encoder backed by stury's SIMD escaping and numeric formatters.
#[derive(Debug, Default, Clone)]
pub struct JsonEncoder {
    buf: Vec<u8>,
}

macro_rules! enc_fns {
    (hot: $($(#[$m:meta])* fn $name:ident ($($a:ident : $t:ty),*) => |$s:ident| $body:expr;)*
     cold: $($(#[$cm:meta])* fn $cname:ident ($($ca:ident : $ct:ty),*) => |$cs:ident| $cbody:expr;)*) => {
        $($(#[$m])* #[inline] pub fn $name(&mut self $(, $a: $t)*) { let $s = self; $body })*
        $($(#[$cm])* pub fn $cname(&mut self $(, $ca: $ct)*) { let $cs = self; $cbody })*
    };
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
    /// Writes an optional leading `,`, a quoted ASCII key formatted directly by `f`, and `:`.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn object_key_raw(&mut self, first: &mut bool, f: impl FnOnce(&mut Self)) {
        self.array_sep(first);
        self.buf.push(b'"');
        f(self);
        self.buf.extend_from_slice(b"\":");
    }

    enc_fns! {
        hot:
        /// Writes `null`.
        fn write_null() => |s| s.buf.extend_from_slice(b"null");
        /// Writes `true` or `false`.
        fn write_bool(v: bool) => |s| s.buf.extend_from_slice(if v { b"true" } else { b"false" });
        /// Writes a signed 64-bit integer.
        fn write_i64(v: i64) => |s| write_i64_bytes(v, &mut s.buf);
        /// Writes an unsigned 64-bit integer.
        fn write_u64(v: u64) => |s| write_u64_bytes(v, &mut s.buf);
        /// Writes an IEEE-754 `f32` (`null` if non-finite) without heap allocation.
        fn write_f32(v: f32) => |s| write_f32_json_bytes(v, &mut s.buf);
        /// Writes an IEEE-754 `f64` (`null` if non-finite).
        fn write_f64(v: f64) => |s| write_f64_json_bytes(v, &mut s.buf);
        /// Writes a double-quoted RFC 8259 JSON string using SIMD escaping.
        fn write_str(st: &str) => |s| write_json_escaped_str(st.as_bytes(), false, &mut s.buf);
        /// Appends pre-encoded RFC 8259 JSON bytes verbatim (used by `stury-derive`).
        #[doc(hidden)] fn write_raw(raw: &[u8]) => |s| s.buf.extend_from_slice(raw);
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

        cold:
        /// Writes a signed 128-bit integer.
        fn write_i128(v: i128) => |s| write_i128_bytes(v, &mut s.buf);
        /// Writes an unsigned 128-bit integer without heap allocation.
        fn write_u128(v: u128) => |s| if let Ok(iv) = i128::try_from(v) { write_i128_bytes(iv, &mut s.buf); } else { let _ = write!(VecFmt(&mut s.buf), "{v}"); };
        /// Writes a byte slice as a JSON array of unsigned bytes.
        fn write_bytes(bytes: &[u8]) => |s| bytes.encode_json(s);
        /// Splices the inner fields of an encoded JSON object (`{...}`) into the current open object.
        ///
        /// # Panics
        /// Panics if `obj_bytes` is not a JSON object (`{...}`).
        fn splice_object_fields(obj_bytes: &[u8], first: &mut bool) => |s| {
            let Some(inner) = obj_bytes.strip_prefix(b"{").and_then(|x| x.strip_suffix(b"}")) else { panic!("cannot flatten non-object JSON value into enclosing object"); };
            if !inner.is_empty() { s.array_sep(first); s.buf.extend_from_slice(inner); }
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
        Err(parse_err(
            flat.start_offset(),
            ParseErrorKind::UnexpectedByte,
        ))
    }
    /// Single-pass decode from an already-opened JSON object (used by internally tagged newtypes).
    #[inline]
    fn decode_json_open_object(
        _cur: &mut JsonCursor<'de>,
        _first: &mut bool,
        _deny: bool,
    ) -> Result<Option<Self>, ParseError> {
        Ok(None)
    }
    /// Fast kind filter used to prune untagged enum variants before cloning the cursor.
    #[inline]
    fn accepts_kind(_kind: JsonKind) -> bool {
        true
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
    if opts.allow_trailing {
        cur.check_root_follow()?;
    } else {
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

/// Exact powers of 10 representable with zero rounding error in IEEE-754 `f64` (`10^0..=10^22`).
static POW10_F64: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

const EL_Q_MIN: i32 = -326;
const EL_Q_MAX: i32 = 308;
static POW10_128: [(u64, u64); (EL_Q_MAX - EL_Q_MIN + 1) as usize] = build_pow10_128();

const fn build_pow10_128() -> [(u64, u64); (EL_Q_MAX - EL_Q_MIN + 1) as usize] {
    let mut t = [(0u64, 0u64); (EL_Q_MAX - EL_Q_MIN + 1) as usize];
    let (mut pos, mut hi, mut k) = ([0u64; 14], 2usize, 0i32);
    pos[2] = 1;
    while k <= EL_Q_MAX {
        let (sh, w2, w1, w0) = (pos[hi].leading_zeros(), pos[hi], pos[hi - 1], pos[hi - 2]);
        let r = if sh == 0 { 0 } else { 64 - sh };
        t[(k - EL_Q_MIN) as usize] = (
            (w2 << sh) | if sh == 0 { 0 } else { w1 >> r },
            (w1 << sh) | if sh == 0 { 0 } else { w0 >> r },
        );
        let (mut c, mut i) = (0u128, 2usize);
        while k < EL_Q_MAX && i < 14 {
            let p = (pos[i] as u128) * 5 + c;
            (pos[i], c) = (p as u64, p >> 64);
            i += 1;
        }
        if hi + 1 < 14 && pos[hi + 1] != 0 {
            hi += 1;
        }
        k += 1;
    }
    let (mut neg, mut m) = ([0u64; 17], 1i32);
    neg[16] = 1u64 << 63;
    while m <= -EL_Q_MIN {
        let (mut rem, mut i) = (0u128, 17usize);
        while i > 0 {
            i -= 1;
            let cur = (rem << 64) | (neg[i] as u128);
            (neg[i], rem) = ((cur / 5) as u64, cur % 5);
        }
        let (lz, mut j) = (neg[16].leading_zeros(), 16usize);
        while j > 0 {
            neg[j] = (neg[j] << lz) | (neg[j - 1] >> (64 - lz));
            j -= 1;
        }
        neg[0] <<= lz;
        t[(-m - EL_Q_MIN) as usize] = (neg[16], neg[15]);
        m += 1;
    }
    t
}

#[inline(always)]
fn eisel_lemire_f64(neg: bool, mantissa: u64, q: i32) -> Option<f64> {
    if !(EL_Q_MIN..=EL_Q_MAX).contains(&q) {
        return None;
    }
    let ((w_hi, w_lo), lz) = (POW10_128[(q - EL_Q_MIN) as usize], mantissa.leading_zeros());
    let m_norm = mantissa << lz;
    let hi_prod = u128::from(m_norm) * u128::from(w_hi);
    let x = (hi_prod >> 64) as u64;
    let mut ub = (x >> 63) as u32;
    let low_mask = (1u64 << (9 + ub)) - 1;
    let mut sig = if (x & low_mask).wrapping_sub(1) < low_mask - 1 {
        (x >> (10 + ub)) + ((x >> (9 + ub)) & 1)
    } else {
        let p = hi_prod + ((u128::from(m_norm) * u128::from(w_lo)) >> 64);
        ub = (p >> 127) as u32;
        let m2 = (1u128 << (73 + ub)) - 1;
        if (p & m2).wrapping_sub(1) >= m2 - 1 {
            return None;
        }
        ((p >> (74 + ub)) as u64) + (((p >> (73 + ub)) & 1) as u64)
    };
    let mut exp = ((q * 1_741_647) >> 19) - (lz as i32) + (ub as i32) + 1086;
    if sig == (1u64 << 53) {
        (sig, exp) = (sig >> 1, exp + 1);
    }
    (exp > 0 && exp < 2047).then(|| {
        f64::from_bits((u64::from(neg) << 63) | ((exp as u64) << 52) | (sig & ((1u64 << 52) - 1)))
    })
}

#[inline(always)]
fn scan_dec_digits(s: &[u8], mut p: usize, m: &mut u64, sig: &mut u32) -> Option<usize> {
    while let Some(d) = s.get(p).map(|b| b.wrapping_sub(b'0')).filter(|&d| d < 10) {
        if *m != 0 || d != 0 {
            *sig += 1;
            if *sig > 19 {
                return None;
            }
            *m = *m * 10 + u64::from(d);
        }
        p += 1;
    }
    Some(p)
}

#[inline(always)]
fn parse_8_digits_swar(src: &[u8], pos: usize) -> Option<u64> {
    let v = u64::from_le_bytes(src.get(pos..pos + 8)?.try_into().ok()?);
    let lo = v & 0x0F0F_0F0F_0F0F_0F0F;
    let bad = ((v & 0xF0F0_F0F0_F0F0_F0F0) ^ 0x3030_3030_3030_3030)
        | ((lo + 0x0606_0606_0606_0606) & 0x1010_1010_1010_1010);
    if bad != 0 {
        return None;
    }
    let v2 = ((lo & 0x00FF_00FF_00FF_00FF) * 10) + ((lo >> 8) & 0x00FF_00FF_00FF_00FF);
    let v4 = ((v2 & 0x0000_FFFF_0000_FFFF) * 100) + ((v2 >> 16) & 0x0000_FFFF_0000_FFFF);
    Some(((v4 & 0x0000_0000_FFFF_FFFF) * 10_000) + (v4 >> 32))
}

#[inline(always)]
fn parse_4_digits_swar(src: &[u8], pos: usize) -> Option<u64> {
    let v = u32::from_le_bytes(src.get(pos..pos + 4)?.try_into().ok()?);
    let lo = v & 0x0F0F_0F0F;
    if (((v & 0xF0F0_F0F0) ^ 0x3030_3030) | ((lo + 0x0606_0606) & 0x1010_1010)) != 0 {
        return None;
    }
    let v2 = ((lo & 0x00FF_00FF) * 10) + ((lo >> 8) & 0x00FF_00FF);
    Some(u64::from(((v2 & 0x0000_FFFF) * 100) + (v2 >> 16)))
}

/// Parses an ASCII unsigned 64-bit decimal integer using SWAR 8-digit blocks.
#[inline]
pub(crate) fn parse_u64_digits(digits: &[u8]) -> Option<u64> {
    if digits.is_empty() {
        return None;
    }
    let mut val = 0u64;
    if digits.len() <= 18 {
        let mut i = 0usize;
        while i + 8 <= digits.len() {
            val = val * 100_000_000 + parse_8_digits_swar(digits, i)?;
            i += 8;
        }
        for &b in &digits[i..] {
            val = val * 10 + u64::from(b.checked_sub(b'0').filter(|&d| d < 10)?);
        }
    } else {
        for &b in digits {
            val = val
                .checked_mul(10)?
                .checked_add(u64::from(b.checked_sub(b'0').filter(|&d| d < 10)?))?;
        }
    }
    Some(val)
}

/// Parses an ASCII signed 64-bit decimal integer using SWAR 8-digit blocks.
#[inline]
pub(crate) fn parse_i64_raw(bytes: &[u8]) -> Option<i64> {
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

macro_rules! impl_codecs {
    (direct: $($ty:ty => ($dec:ident, $enc:ident, $kind:ident)),*;
     narrow: $(($ndec:ident, $nenc:ident, $wide:ty; $($nty:ty),+));*;
     deref: $($dty:ty),+; slice: $([$($sg:tt)*] $sty:ty),+;
     nulls: $([$($ng:ident),*] $nuty:ty => $val:expr, $miss:expr);*;
     str_dec: $([$($stg:tt)*] $sdt:ty => |$c:ident| $sdb:expr);*; str_enc: $($set:ty),+) => {
        $(impl<'de> SturyDecode<'de> for $ty { #[inline] fn decode_json(cur: &mut JsonCursor<'de>) -> Result<Self, ParseError> { cur.$dec() } #[inline] fn accepts_kind(k: JsonKind) -> bool { k == JsonKind::$kind } }
          impl SturyEncode for $ty { #[inline] fn encode_json(&self, enc: &mut JsonEncoder) { enc.$enc(*self); } })*
        $($(impl<'de> SturyDecode<'de> for $nty {
            #[inline] fn decode_json(cur: &mut JsonCursor<'de>) -> Result<Self, ParseError> { let s = cur.pos; Self::try_from(cur.$ndec()?).map_err(|_| parse_err(s, ParseErrorKind::InvalidNumber)) }
            #[inline] fn accepts_kind(k: JsonKind) -> bool { k == JsonKind::Number }
          }
          impl SturyEncode for $nty { #[inline] fn encode_json(&self, enc: &mut JsonEncoder) { enc.$nenc(*self as $wide); } })+)*
        $(impl<T: SturyEncode + ?Sized> SturyEncode for $dty {
            #[inline] fn encode_json(&self, enc: &mut JsonEncoder) { (**self).encode_json(enc); }
            #[inline] fn encode_json_fields(&self, enc: &mut JsonEncoder, first: &mut bool) { (**self).encode_json_fields(enc, first); }
          })*
        $(impl<T: SturyEncode $($sg)*> SturyEncode for $sty { #[inline] fn encode_json(&self, enc: &mut JsonEncoder) { self.as_slice().encode_json(enc); } })*
        $(impl<'de $(, $ng)*> SturyDecode<'de> for $nuty {
            #[inline] fn decode_json(cur: &mut JsonCursor<'de>) -> Result<Self, ParseError> { cur.next_null()?; Ok($val) }
            #[inline] fn accepts_kind(k: JsonKind) -> bool { k == JsonKind::Null }
            #[inline] fn missing_field() -> Option<Self> { $miss }
          }
          impl<$($ng),*> SturyEncode for $nuty { #[inline] fn encode_json(&self, enc: &mut JsonEncoder) { enc.write_null(); } })*
        $(impl<'de $($stg)*> SturyDecode<'de> for $sdt { #[inline] fn decode_json($c: &mut JsonCursor<'de>) -> Result<Self, ParseError> { $sdb } #[inline] fn accepts_kind(k: JsonKind) -> bool { k == JsonKind::String } })*
        $(impl SturyEncode for $set { #[inline] fn encode_json(&self, enc: &mut JsonEncoder) { enc.write_str(self); } })+
    };
}
impl_codecs! {
    direct: bool => (next_bool, write_bool, Bool), i64 => (next_i64, write_i64, Number), u64 => (next_u64, write_u64, Number), i128 => (next_i128, write_i128, Number), u128 => (next_u128, write_u128, Number), f32 => (next_f32, write_f32, Number), f64 => (next_f64, write_f64, Number);
    narrow: (next_i64, write_i64, i64; i8, i16, i32, isize); (next_u64, write_u64, u64; u8, u16, u32, usize);
    deref: &T, Box<T>; slice: [] Vec<T>, [, const N: usize] [T; N];
    nulls: [] () => (), None; [T] PhantomData<T> => PhantomData, Some(PhantomData);
    str_dec: [] String => |c| Ok(c.next_str()?.into_owned()); [: 'a, 'a] &'a str => |c| c.next_borrowed_str(); [: 'a, 'a] Cow<'a, str> => |c| c.next_str(); [] char => |c| { let s = c.next_str()?; let mut cs = s.chars(); match (cs.next(), cs.next()) { (Some(ch), None) => Ok(ch), _ => Err(c.err(ParseErrorKind::UnexpectedByte)) } };
    str_enc: str, String, Cow<'_, str>
}

impl SturyEncode for char {
    #[inline]
    fn encode_json(&self, enc: &mut JsonEncoder) {
        let mut b = [0u8; 4];
        enc.write_str(self.encode_utf8(&mut b));
    }
}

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
    fn decode_json_flat(flat: &mut FlatObject<'de>) -> Result<Self, ParseError> {
        if !flat.entries.iter().any(|(_, _, u)| !*u) {
            return Ok(None);
        }
        let snap = flat.snapshot_used();
        let res = T::decode_json_flat(flat);
        let consumed = flat
            .entries
            .iter()
            .zip(&snap)
            .any(|((_, _, u), &w)| *u && !w);
        match res {
            Ok(v) if consumed => Ok(Some(v)),
            Ok(_) => Ok(None),
            Err(e) => {
                flat.restore_used(&snap);
                if consumed { Err(e) } else { Ok(None) }
            }
        }
    }
    #[inline]
    fn accepts_kind(k: JsonKind) -> bool {
        k == JsonKind::Null || T::accepts_kind(k)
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
    #[inline]
    fn accepts_kind(k: JsonKind) -> bool {
        T::accepts_kind(k)
    }
}
impl<'de, T: SturyDecode<'de>> SturyDecode<'de> for Vec<T> {
    #[inline]
    fn decode_json(cur: &mut JsonCursor<'de>) -> Result<Self, ParseError> {
        cur.begin_array()?;
        let mut out = Vec::new();
        if cur.peek_byte()? != b']' {
            loop {
                out.push(T::decode_json(cur)?);
                match cur.peek_byte()? {
                    b',' => cur.pos += 1,
                    b']' => break,
                    _ => return Err(cur.err(ParseErrorKind::UnexpectedByte)),
                }
            }
        }
        (cur.pos, cur.depth) = (cur.pos + 1, cur.depth.saturating_sub(1));
        Ok(out)
    }
    #[inline]
    fn accepts_kind(k: JsonKind) -> bool {
        k == JsonKind::Array
    }
}
impl<T: SturyEncode> SturyEncode for [T] {
    #[inline]
    fn encode_json(&self, enc: &mut JsonEncoder) {
        enc.begin_array();
        if let Some((head, tail)) = self.split_first() {
            head.encode_json(enc);
            for item in tail {
                enc.buf.push(b',');
                item.encode_json(enc);
            }
        }
        enc.end_array();
    }
}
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
    #[inline]
    fn accepts_kind(k: JsonKind) -> bool {
        k == JsonKind::Object
    }
}
impl<K: AsRef<str>, V: SturyEncode> SturyEncode for BTreeMap<K, V> {
    fn encode_json(&self, enc: &mut JsonEncoder) {
        enc.begin_object();
        let mut f = true;
        self.encode_json_fields(enc, &mut f);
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
    #[inline]
    fn decode_json(cur: &mut JsonCursor<'de>) -> Result<Self, ParseError> {
        cur.begin_array()?;
        let arr = try_init_array::<T, ParseError, N>(|i| {
            if i > 0 {
                cur.expect_byte(b',')?;
            }
            T::decode_json(cur)
        })?;
        cur.end_array()?;
        Ok(arr)
    }
    #[inline]
    fn accepts_kind(k: JsonKind) -> bool {
        k == JsonKind::Array
    }
}

macro_rules! impl_tuples {
    ($(($($idx:tt : $T:ident),+)),* $(,)?) => {$(
        impl<'de, $($T: SturyDecode<'de>),+> SturyDecode<'de> for ($($T,)+) {
            fn decode_json(cur: &mut JsonCursor<'de>) -> Result<Self, ParseError> {
                cur.begin_array()?;
                let res = ($({ if $idx > 0 { cur.expect_byte(b',')?; } $T::decode_json(cur)? },)+);
                cur.end_array()?; Ok(res)
            }
            #[inline] fn accepts_kind(k: JsonKind) -> bool { k == JsonKind::Array }
        }
        impl<$($T: SturyEncode),+> SturyEncode for ($($T,)+) {
            fn encode_json(&self, enc: &mut JsonEncoder) { enc.begin_array(); $(if $idx > 0 { enc.write_raw(b","); } self.$idx.encode_json(enc);)+ enc.end_array(); }
        }
    )*};
}
impl_tuples!((0: T0), (0: T0, 1: T1), (0: T0, 1: T1, 2: T2), (0: T0, 1: T1, 2: T2, 3: T3), (0: T0, 1: T1, 2: T2, 3: T3, 4: T4), (0: T0, 1: T1, 2: T2, 3: T3, 4: T4, 5: T5), (0: T0, 1: T1, 2: T2, 3: T3, 4: T4, 5: T5, 6: T6), (0: T0, 1: T1, 2: T2, 3: T3, 4: T4, 5: T5, 6: T6, 7: T7));
