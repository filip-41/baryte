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
    write_f64_json_bytes, write_i64_bytes, write_i128_bytes, write_json_escaped_str,
    write_u64_bytes,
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
        let (src, mut p) = (self.src, self.pos);
        while p < src.len() {
            let b = src[p];
            if b > b' ' || !matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
                break;
            }
            p += 1;
        }
        self.pos = p;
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
        fn next_null() -> Result<(), ParseError> => |s| { if s.peek_byte()? != b'n' { return Err(s.err(ParseErrorKind::UnexpectedByte)); } let (np, k) = cursor_scan_literal(s.src, s.pos)?; debug_assert_eq!(k, NodeKind::Null); s.pos = np; Ok(()) };
        /// Consumes a `true` or `false` boolean literal.
        fn next_bool() -> Result<bool, ParseError> => |s| { if !matches!(s.peek_byte()?, b't' | b'f') { return Err(s.err(ParseErrorKind::UnexpectedByte)); } let (np, k) = cursor_scan_literal(s.src, s.pos)?; s.pos = np; Ok(k == NodeKind::True) };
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
        fn next_f64() -> Result<f64, ParseError> => |s| s.next_float::<f64>(f64::is_finite);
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
            if s.src.get(s.pos) != Some(&b':') && s.peek_byte()? != b':' { return Err(s.err(ParseErrorKind::UnexpectedByte)); }
            s.pos += 1;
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
            idx.sort_by(|&a, &b| entries[a].0.cmp(&entries[b].0).then(a.cmp(&b)));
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
        /// Writes a double-quoted RFC 8259 JSON string using SIMD escaping.
        fn write_str(st: &str) => |s| write_json_escaped_str(st.as_bytes(), false, &mut s.buf);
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
        /// Writes an IEEE-754 `f32` (`null` if non-finite) without heap allocation.
        fn write_f32(v: f32) => |s| if v.is_finite() { let _ = write!(VecFmt(&mut s.buf), "{v}"); } else { s.write_null(); };
        /// Writes an IEEE-754 `f64` (`null` if non-finite).
        fn write_f64(v: f64) => |s| if v.is_finite() { write_f64_json_bytes(v, &mut s.buf); } else { s.write_null(); };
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

/// Parses an ASCII unsigned 64-bit decimal integer using SWAR 8-digit blocks.
#[inline]
pub(crate) fn parse_u64_digits(digits: &[u8]) -> Option<u64> {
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
    fn decode_json(cur: &mut JsonCursor<'de>) -> Result<Self, ParseError> {
        cur.begin_array()?;
        let (mut out, mut first) = (Vec::new(), true);
        while cur.has_next(&mut first)? {
            out.push(T::decode_json(cur)?);
        }
        cur.end_array()?;
        Ok(out)
    }
    #[inline]
    fn accepts_kind(k: JsonKind) -> bool {
        k == JsonKind::Array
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
        let (start, mut first) = (cur.pos, true);
        let arr = try_init_array::<T, ParseError, N>(|_| {
            if !cur.has_next(&mut first)? {
                return Err(parse_err(start, ParseErrorKind::UnexpectedByte));
            }
            T::decode_json(cur)
        })?;
        if cur.has_next(&mut first)? {
            return Err(cur.err(ParseErrorKind::UnexpectedByte));
        }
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
                cur.begin_array()?; let mut first = true;
                let res = ($({ if !cur.has_next(&mut first)? { return Err(cur.err(ParseErrorKind::UnexpectedByte)); } $T::decode_json(cur)? },)+);
                if cur.has_next(&mut first)? { return Err(cur.err(ParseErrorKind::UnexpectedByte)); }
                cur.end_array()?; Ok(res)
            }
            #[inline] fn accepts_kind(k: JsonKind) -> bool { k == JsonKind::Array }
        }
        impl<$($T: SturyEncode),+> SturyEncode for ($($T,)+) {
            fn encode_json(&self, enc: &mut JsonEncoder) { enc.begin_array(); let mut f = true; $(enc.array_sep(&mut f); self.$idx.encode_json(enc);)+ enc.end_array(); }
        }
    )*};
}
impl_tuples!((0: T0), (0: T0, 1: T1), (0: T0, 1: T1, 2: T2), (0: T0, 1: T1, 2: T2, 3: T3), (0: T0, 1: T1, 2: T2, 3: T3, 4: T4), (0: T0, 1: T1, 2: T2, 3: T3, 4: T4, 5: T5), (0: T0, 1: T1, 2: T2, 3: T3, 4: T4, 5: T5, 6: T6), (0: T0, 1: T1, 2: T2, 3: T3, 4: T4, 5: T5, 6: T6, 7: T7));
