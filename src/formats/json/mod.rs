//! Strict RFC 8259 JSON parsing and parallel NDJSON / RFC 7464 / concatenated stream processing.
//!
//! # Examples
//!
//! Validate or build a zero-copy [`TreeTape`](crate::model::TreeTape):
//!
//! ```
//! use stury::formats::json;
//!
//! let src = br#"{"ok": true, "n": 42}"#;
//! json::validate(src).unwrap();
//! let tape = json::build(src).unwrap();
//! assert_eq!(tape.container_len(0), Some(2));
//! ```
//!
//! Validate or build a large single JSON document in parallel across a caller-owned
//! [`Executor`](crate::host::Executor):
//!
//! ```
//! use stury::formats::json::{ParseOptions, build_parallel, validate_parallel};
//! use stury::host::{InlineExecutor, NeverCancel};
//!
//! let src = br#"{"items": [1, 2, 3], "ok": true}"#;
//! validate_parallel(src, ParseOptions::default(), &InlineExecutor, &NeverCancel).unwrap();
//! let tape = build_parallel(src, ParseOptions::default(), &InlineExecutor, &NeverCancel).unwrap();
//! assert_eq!(tape.container_len(0), Some(2));
//! ```
//!
//! Validate an NDJSON stream:
//!
//! ```
//! use stury::formats::json::{Framing, StreamOptions, validate_stream};
//! use stury::host::{InlineExecutor, NeverCancel};
//!
//! let ndjson = b"{\"a\":1}\n{\"a\":2}\n";
//! let stats = validate_stream(
//!     ndjson,
//!     Framing::Ndjson,
//!     StreamOptions::default(),
//!     &InlineExecutor,
//!     &NeverCancel,
//! ).unwrap();
//! assert_eq!(stats.emitted, 2);
//! ```

mod common;
#[cfg(feature = "cst")]
pub mod cst;
pub mod cursor;
mod gaps;
mod ndjson;
mod numblocks;
mod parallel;
mod parser;
mod scan;
mod skip;
#[cfg(feature = "__columnar")]
mod source;
#[cfg(feature = "__columnar")]
pub mod stream;
mod tier;
pub mod write;

#[cfg(feature = "__columnar")]
#[doc(hidden)]
pub use crate::model::columnar::{ColSpec, Duplicates, ProjectionPlan};
pub use common::ParseOptions;
pub use cursor::{
    FlatObject, JsonCursor, JsonEncoder, JsonKind, SturyDecode, SturyEncode, from_json_slice,
    from_json_slice_with_options, to_json_vec,
};
#[allow(unused_imports)]
pub(crate) use gaps::MemberGaps;
pub use ndjson::{
    Framing, JsonChunkCtx, PrefilterMode, StreamOptions, StreamStats, StreamVisitor,
    process_stream, validate_stream,
};
#[doc(hidden)]
pub use ndjson::{process_stream_with_tier, validate_stream_with_tier};
pub use parallel::{build_parallel, validate_parallel};
#[doc(hidden)]
pub use parallel::{
    build_parallel_with_tier_and_chunk, validate_parallel_with_tier_and_chunk,
    validate_parallel_with_tier_chunk_and_wave,
};
#[allow(unused_imports)]
pub(crate) use parser::parse_with_gaps;
pub use parser::{
    build, build_with_options, parse, parse_with_options, validate, validate_with_options,
};
#[doc(hidden)]
pub use parser::{build_with_tier, parse_with_tier, validate_with_tier};
#[cfg(feature = "__columnar")]
#[doc(hidden)]
pub use source::{NdjsonMorsel, NdjsonReadAtMorsel, NdjsonWorkerState};
#[cfg(feature = "__columnar")]
pub use source::{NdjsonReadAtSource, NdjsonScanOptions, NdjsonSource};
#[cfg(feature = "__columnar")]
pub use stream::{fromstream_json_truncated, stream_json_zero_dom};
#[cfg(feature = "__columnar")]
pub use write::JsonBatchWriter;
pub use write::JsonWriter;

macro_rules! cursor_tier_fn {
    ($name:ident ( $($a:ident : $t:ty),* ) -> $ret:ty => $method:ident) => {
        #[inline(always)]
        unsafe fn $name(tier: crate::kern::IsaTier, $($a: $t),*) -> $ret {
            use tier::ParserTier as _;
            tier::dispatch_parser_tier!(tier, $method($($a),*))
        }
    };
}
cursor_tier_fn!(ct_scan_long(s: *const u8, p: *const u8, end: *const u8) -> scan::ScanRes => scan_string_long);
cursor_tier_fn!(ct_scan_escaped(p: *const u8, end: *const u8) -> scan::ScanRes => scan_string_escaped);
cursor_tier_fn!(ct_scan_utf8(p: *const u8, end: *const u8) -> scan::ScanRes => scan_string_utf8);
cursor_tier_fn!(ct_skip_value(p: *const u8, base: *const u8, end: *const u8, dk: usize, max_depth: usize) -> Result<*const u8, crate::model::ParseError> => skip_json_value);

/// Scans a JSON string starting at `start` (first byte after opening `"`), returning
/// `(closing_quote_pos, Some(&str))` when unescaped (already UTF-8 validated) or
/// `(closing_quote_pos, None)` when escapes require decoding.
#[inline]
pub(super) fn cursor_scan_string(
    src: &[u8],
    start: usize,
    tier: crate::kern::IsaTier,
) -> Result<(usize, Option<&str>), crate::model::ParseError> {
    use crate::model::{MAX_SCALAR_LEN, ParseError, ParseErrorKind, node_flags};

    let base = src.as_ptr();
    // SAFETY: Caller guarantees `start <= src.len()`.
    let (p0, end) = unsafe { (base.add(start), base.add(src.len())) };
    // 16B SWAR fast path for short keys/strings (never stops on legal ASCII 0x7F).
    // SAFETY: `rem >= 16` guarantees 16 readable bytes at `p0`; all pointers lie in `base..=end`.
    let sr = unsafe {
        if end.offset_from(p0) >= 16 {
            let m0 = crate::kern::json::string_stop_bytes_8(p0.cast::<u64>().read_unaligned());
            let k = if m0 != 0 {
                (m0.trailing_zeros() >> 3) as usize
            } else {
                let m1 = crate::kern::json::string_stop_bytes_8(
                    p0.add(8).cast::<u64>().read_unaligned(),
                );
                if m1 != 0 {
                    8 + (m1.trailing_zeros() >> 3) as usize
                } else {
                    16
                }
            };
            let q = p0.add(k);
            if k < 16 {
                let stop = *q;
                if stop == b'"' {
                    return Ok((
                        start + k,
                        Some(core::str::from_utf8_unchecked(&src[start..start + k])),
                    ));
                }
                if stop == b'\\' {
                    ct_scan_escaped(tier, q, end)
                } else {
                    ct_scan_utf8(tier, q, end)
                }
            } else {
                ct_scan_long(tier, p0, q, end)
            }
        } else {
            scan::scan_string_tail(p0, end)
        }
    };
    if sr.is_err() {
        // SAFETY: `sr.ptr` lies in `base..=end`.
        return Err(unsafe { sr.into_err(base) });
    }
    // SAFETY: `sr.ptr` points at the closing `'"'` inside `start..end`.
    let end_pos = unsafe { sr.ptr.offset_from(base) as usize };
    if end_pos - start > MAX_SCALAR_LEN {
        return Err(ParseError::new(start, ParseErrorKind::NodeLimitExceeded));
    }
    let unescaped = if (sr.flags() & node_flags::NEEDS_DECODE) == 0 {
        // SAFETY: The string scanners above strictly validated RFC 8259 UTF-8 on `start..end_pos`.
        Some(unsafe { core::str::from_utf8_unchecked(&src[start..end_pos]) })
    } else {
        None
    };
    Ok((end_pos, unescaped))
}

/// Unescapes an already-validated RFC 8259 JSON string span without re-running UTF-8 validation.
#[cold]
#[inline(never)]
pub(super) fn cursor_unescape_string(
    raw: &[u8],
    start: usize,
) -> Result<alloc::string::String, crate::model::ParseError> {
    let mut out = alloc::vec::Vec::with_capacity(raw.len());
    crate::model::unescape_json_string(raw, &mut out)
        .map_err(|k| crate::model::ParseError::new(start, k))?;
    // SAFETY: `raw` was already strictly UTF-8 & escape validated by `cursor_scan_string`, and
    // `unescape_json_string` only copies valid UTF-8 runs and emits valid UTF-8 escape sequences.
    Ok(unsafe { alloc::string::String::from_utf8_unchecked(out) })
}

/// Initializes a fixed-size array `[T; N]` on the stack without heap allocation, dropping any
/// already-initialized prefix cleanly on error or panic.
pub(super) fn try_init_array<T, E, const N: usize>(
    mut f: impl FnMut(usize) -> Result<T, E>,
) -> Result<[T; N], E> {
    struct Guard<T, const N: usize> {
        buf: [core::mem::MaybeUninit<T>; N],
        init: usize,
    }
    impl<T, const N: usize> Drop for Guard<T, N> {
        fn drop(&mut self) {
            for slot in &mut self.buf[..self.init] {
                // SAFETY: Slots `0..self.init` were initialized by `f`.
                unsafe { slot.assume_init_drop() };
            }
        }
    }
    let mut g = Guard {
        buf: [const { core::mem::MaybeUninit::uninit() }; N],
        init: 0,
    };
    for i in 0..N {
        g.buf[i].write(f(i)?);
        g.init = i + 1;
    }
    let md = core::mem::ManuallyDrop::new(g);
    // SAFETY: All `N` elements are initialized and `Guard::drop` is suppressed.
    Ok(unsafe { core::ptr::read((&raw const md.buf).cast::<[T; N]>()) })
}

#[inline]
pub(super) fn cursor_scan_number(
    src: &[u8],
    pos: usize,
) -> Result<(usize, &str, u16), crate::model::ParseError> {
    use crate::model::{MAX_SCALAR_LEN, ParseError, ParseErrorKind};

    let base = src.as_ptr();
    // SAFETY: Caller guarantees `pos < src.len()` and `src[pos]` is `'-'` or `'0'..='9'`.
    let (p, end) = unsafe { (base.add(pos), base.add(src.len())) };
    // SAFETY: `p < end` in one readable slice.
    let nr = unsafe { scan::scan_number_ptr(p, end) };
    if nr.is_err() {
        // SAFETY: `nr.ptr` lies in `base..=end`.
        return Err(unsafe { nr.into_err(base) });
    }
    // SAFETY: `nr.ptr` lies in `p..=end`.
    let end_pos = unsafe { nr.ptr.offset_from(base) as usize };
    if end_pos - pos > MAX_SCALAR_LEN {
        return Err(ParseError::new(pos, ParseErrorKind::NodeLimitExceeded));
    }
    // SAFETY: `scan_number_ptr` only accepts pure ASCII RFC 8259 number bytes (`0-9`, `-`, `+`, `.`, `e`, `E`).
    let num_str = unsafe { core::str::from_utf8_unchecked(&src[pos..end_pos]) };
    Ok((end_pos, num_str, nr.flags()))
}

#[inline]
pub(super) fn cursor_scan_literal(
    src: &[u8],
    pos: usize,
) -> Result<(usize, crate::model::NodeKind), crate::model::ParseError> {
    let base = src.as_ptr();
    // SAFETY: Caller guarantees `pos < src.len()`.
    let (p, end) = unsafe { (base.add(pos), base.add(src.len())) };
    // SAFETY: `p < end` in one readable slice.
    match unsafe { common::scan_literal_ptr(p, end) } {
        Ok((np, kind)) => {
            // SAFETY: `np` lies in `p..=end`.
            Ok((unsafe { np.offset_from(base) as usize }, kind))
        }
        Err((ep, kind)) => {
            // SAFETY: `ep` lies in `base..=end`.
            Err(crate::model::ParseError::new(
                unsafe { ep.offset_from(base) as usize },
                kind,
            ))
        }
    }
}

#[inline]
pub(super) fn cursor_skip_value(
    src: &[u8],
    pos: usize,
    depth: usize,
    max_depth: usize,
    tier: crate::kern::IsaTier,
) -> Result<usize, crate::model::ParseError> {
    let base = src.as_ptr();
    // SAFETY: `pos <= src.len()`, so `p` and `end` bound `src`.
    let np = unsafe {
        ct_skip_value(
            tier,
            base.add(pos.min(src.len())),
            base,
            base.add(src.len()),
            common::pack_dk(depth, false),
            max_depth,
        )?
    };
    // SAFETY: `np` lies in `base..=end`.
    Ok(unsafe { np.offset_from(base) as usize })
}

#[cfg(feature = "__columnar")]
crate::model::columnar::impl_format_morsel_source!(
    NdjsonSource<'src>, 'src, NdjsonMorsel, NdjsonWorkerState,
    |s, m, st, o, c| NdjsonSource::next_batch(s, m, st, o, c).map_err(Into::into);
    lt = 'src
);
#[cfg(feature = "__columnar")]
crate::model::columnar::impl_format_morsel_source!(
    NdjsonReadAtSource, 'static, NdjsonReadAtMorsel, NdjsonWorkerState,
    |s, m, st, o, c| NdjsonReadAtSource::next_batch(s, m, st, o, c)
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kern::IsaTier;
    use crate::model::{
        DemandSink, INLINE_DEPTH, NodeKind, NodeRole, ParseError, ParseErrorKind, SinkAction,
        node_flags, unescape_json_string, unescape_json_string_append,
    };

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct TestSpan {
        lo: u64,
        end: u64,
        kind: NodeKind,
    }

    struct TestFindFirstKey<'a> {
        src: &'a [u8],
        key: &'a [u8],
        depth: usize,
        matched_key: bool,
        capturing: Option<(u64, NodeKind)>,
        found: Option<TestSpan>,
        buf: alloc::vec::Vec<u8>,
    }

    impl DemandSink for TestFindFirstKey<'_> {
        type Regs = ();
        fn init_regs(&mut self) {}
        fn finish_regs(&mut self, _: ()) {}
        fn on_scalar(
            &mut self,
            _: (),
            lo: u64,
            len: u32,
            kind: NodeKind,
            role: NodeRole,
            flags: u16,
        ) -> ((), SinkAction) {
            if self.depth == 0 {
                return ((), SinkAction::Stop);
            }
            if self.depth == 1 {
                if role == NodeRole::Key {
                    let raw = &self.src[lo as usize..lo as usize + len as usize];
                    self.matched_key = if (flags & node_flags::NEEDS_DECODE) == 0 {
                        raw == self.key
                    } else {
                        unescape_json_string(raw, &mut self.buf).is_ok()
                            && self.buf.as_slice() == self.key
                    };
                    if !self.matched_key {
                        return ((), SinkAction::SkipSubtree);
                    }
                } else if self.matched_key {
                    self.found = Some(TestSpan {
                        lo,
                        end: lo + u64::from(len),
                        kind,
                    });
                    return ((), SinkAction::Stop);
                }
            }
            ((), SinkAction::Continue)
        }
        fn on_open(&mut self, _: (), lo: u64, kind: NodeKind, _: NodeRole) -> ((), SinkAction) {
            if self.depth == 0 && kind != NodeKind::Object {
                return ((), SinkAction::Stop);
            }
            if self.depth == 1 && self.matched_key {
                self.capturing = Some((lo, kind));
                self.matched_key = false;
            }
            self.depth += 1;
            ((), SinkAction::Continue)
        }
        fn on_close(&mut self, _: (), close_off: u64, _: NodeKind) -> ((), SinkAction) {
            self.depth -= 1;
            if self.depth == 1
                && let Some((lo, kind)) = self.capturing.take()
            {
                self.found = Some(TestSpan {
                    lo,
                    end: close_off + 1,
                    kind,
                });
                return ((), SinkAction::Stop);
            }
            ((), SinkAction::Continue)
        }
    }

    fn test_find_first_key(
        src: &[u8],
        key: &[u8],
        tier: IsaTier,
    ) -> Result<Option<TestSpan>, ParseError> {
        let mut sink = TestFindFirstKey {
            src,
            key,
            depth: 0,
            matched_key: false,
            capturing: None,
            found: None,
            buf: alloc::vec::Vec::new(),
        };
        let _ = parse_with_tier(src, &mut sink, tier, ParseOptions::default())?;
        Ok(sink.found)
    }

    #[test]
    fn simd_and_portable_agree_on_basic_documents() {
        let cases: &[&[u8]] = &[
            br#"null"#,
            br#"true"#,
            br#"false"#,
            br#"0"#,
            br#"-123.45e+6"#,
            br#""hello""#,
            br#""escaped \" \\ \n \u0041 \uD83D\uDE00""#,
            br#"[]"#,
            br#"{}"#,
            br#"[1, 2, 3, -4.5, true, false, null, "x"]"#,
            r#"{"a": [1, {"b": "café 🦀"}], "c": 42}"#.as_bytes(),
        ];
        let def = ParseOptions::default();
        for &src in cases {
            let t_port = build_with_tier(src, IsaTier::Portable, def).expect("portable build");
            for tier in IsaTier::ALL.into_iter().filter(|t| t.is_supported()) {
                assert!(validate_with_tier(src, tier, def).is_ok(), "{tier:?}");
                let t1 = build_with_tier(src, tier, def).expect("tier build");
                assert_eq!(
                    t1.nodes(),
                    t_port.nodes(),
                    "{tier:?} nodes differ on {src:?}"
                );
                assert_eq!(t1.root_close(), t_port.root_close(), "{tier:?}");
            }
        }
    }

    #[test]
    fn stop_early_stops_before_later_errors() {
        let src = br#"{"first": 123, "second": "bad \x", "third": 456}"#;
        let f1 =
            test_find_first_key(src, b"first", crate::kern::detect_tier()).expect("stop_early");
        let f2 = test_find_first_key(src, b"first", IsaTier::Portable).expect("portable");
        assert_eq!(f1, f2);
        let span = f1.expect("found");
        assert_eq!(span.kind, NodeKind::Number);
        assert_eq!(&src[span.lo as usize..span.end as usize], b"123");

        let tier = crate::kern::detect_tier();
        // Root scalar returns Ok(None) consistently across all scalar kinds.
        for scalar in [b"123".as_slice(), b"true", b"null", b"\"abc\"", b"[1]"] {
            assert_eq!(test_find_first_key(scalar, b"k", tier), Ok(None));
        }

        // Root `SinkAction::Stop` on trailing bytes reports `TrailingBytes` across all value types.
        for (bad, off) in [
            (b"123x".as_slice(), 3u64),
            (b"\"a\"x", 3),
            (b"true,", 4),
            (b"{}x", 2),
        ] {
            let err = test_find_first_key(bad, b"k", tier).unwrap_err();
            assert_eq!(err.kind, ParseErrorKind::TrailingBytes, "on {bad:?}");
            assert_eq!(err.offset, off, "on {bad:?}");
        }
        // Container `SinkAction::Stop` on invalid follow byte matches `validate` (`UnexpectedByte`).
        for (bad, off) in [
            (br#"{"a":123]}"#.as_slice(), 8u64),
            (br#"{"a":true]}"#, 9),
            (br#"{"a":123abc}"#, 8),
        ] {
            let err = test_find_first_key(bad, b"a", tier).unwrap_err();
            assert_eq!(err.kind, ParseErrorKind::UnexpectedByte, "on {bad:?}");
            assert_eq!(err.offset, off, "on {bad:?}");
        }
    }

    #[test]
    fn unescape_string_and_tape_decode_handle_inputs_safely() {
        let mut out = alloc::vec::Vec::new();
        for (bad, want) in [
            (b"abc\\".as_slice(), ParseErrorKind::UnexpectedEof),
            (b"\\u12", ParseErrorKind::UnexpectedEof),
            (b"\\uD800", ParseErrorKind::UnexpectedEof),
            (b"\\uD800\\u0041", ParseErrorKind::InvalidUnicodeEscape),
            (b"\\uD800\\x", ParseErrorKind::InvalidUnicodeEscape),
            (b"\\uDC00", ParseErrorKind::InvalidUnicodeEscape),
            (b"\\q", ParseErrorKind::InvalidEscape),
        ] {
            assert_eq!(unescape_json_string(bad, &mut out), Err(want), "{bad:?}");
        }
        unescape_json_string(br#"hi \" \u0041 \uD83D\uDE00"#, &mut out).unwrap();
        assert_eq!(out, "hi \" A 😀".as_bytes());
        unescape_json_string_append(br#"!"#, &mut out).unwrap();
        assert_eq!(out, "hi \" A 😀!".as_bytes());

        let tape = build(br#"["plain","hi \" \u0041"]"#).unwrap();
        tape.decode_string(tape.nodes()[1], &mut out)
            .unwrap()
            .unwrap();
        assert_eq!(out, b"plain");
        tape.decode_string(tape.nodes()[2], &mut out)
            .unwrap()
            .unwrap();
        assert_eq!(out, b"hi \" A");
    }

    #[test]
    fn trailing_comma_and_exact_error_classification() {
        let def = ParseOptions::default();
        // Reproducers for trailing-comma OOB edge cases (must return UnexpectedEof without reading past end).
        for src in [
            br#"{"a":0,"b":1234567890123456,"#.as_slice(),
            br#"{"a":0,"key_123456789":1,"#.as_slice(),
        ] {
            for tier in IsaTier::ALL.into_iter().filter(|t| t.is_supported()) {
                let err = validate_with_tier(src, tier, def).unwrap_err();
                assert_eq!(err.kind, ParseErrorKind::UnexpectedEof, "{tier:?}");
                assert_eq!(err.offset as usize, src.len(), "{tier:?}");
            }
        }

        // Truncated escapes, UTF-8 prefixes, numbers, and literals -> `UnexpectedEof` at `src.len()`.
        let eof_cases: &[&[u8]] = &[
            br#""\"#,
            br#""\u"#,
            br#""\u00"#,
            br#""\uD800"#,
            br#""\uD800\"#,
            br#""\uD800\u"#,
            br#""\uD800\uDC"#,
            b"\"\xC3",
            b"\"\xE0\xA0",
            b"\"\xED\x9F",
            b"\"\xF0\x9F\x98",
            b"-",
            b"1.",
            b"1e",
            b"1e+",
            b"1e-",
            b"t",
            b"tr",
            b"tru",
            b"f",
            b"fa",
            b"fal",
            b"fals",
            b"n",
            b"nu",
            b"nul",
        ];
        for &src in eof_cases {
            for tier in IsaTier::ALL.into_iter().filter(|t| t.is_supported()) {
                let err = validate_with_tier(src, tier, def).unwrap_err();
                assert_eq!(
                    err.kind,
                    ParseErrorKind::UnexpectedEof,
                    "{tier:?} on {src:?}"
                );
                assert_eq!(err.offset as usize, src.len(), "{tier:?} on {src:?}");
            }
        }

        // Already-ill-formed UTF-8 prefixes at EOF must still classify as `InvalidUtf8` at lead byte.
        for bad_utf8 in [
            b"\"\xE0\x80".as_slice(),
            b"\"\xED\xA0",
            b"\"\xF0\x80",
            b"\"\xF4\x90",
        ] {
            for tier in IsaTier::ALL.into_iter().filter(|t| t.is_supported()) {
                let err = validate_with_tier(bad_utf8, tier, def).unwrap_err();
                assert_eq!(err.kind, ParseErrorKind::InvalidUtf8, "{tier:?}");
                assert_eq!(err.offset, 1, "{tier:?}");
            }
        }

        // Already-ill-formed low-surrogate prefixes at EOF & malformed low-surrogate hex digits ->
        // `InvalidUnicodeEscape` consistently at high surrogate's `\` (offset 1).
        for bad_surr in [
            br#""\uD800\u0"#.as_slice(),
            br#""\uD800\u00"#,
            br#""\uD800\uD8"#,
            br#""\uD800\uDB0"#,
            br#""\uD800\uDCG0""#,
            br#""\uD800\uDC0""#,
        ] {
            for tier in IsaTier::ALL.into_iter().filter(|t| t.is_supported()) {
                let err = validate_with_tier(bad_surr, tier, def).unwrap_err();
                assert_eq!(
                    (err.kind, err.offset),
                    (ParseErrorKind::InvalidUnicodeEscape, 1),
                    "{tier:?} on {bad_surr:?}"
                );
            }
        }

        // Structural follow-byte & exact offending-byte offset parity across literals, numbers, escapes.
        let exact_cases: &[(&[u8], ParseErrorKind, u64)] = &[
            (b"123,", ParseErrorKind::TrailingBytes, 3),
            (b"true,", ParseErrorKind::TrailingBytes, 4),
            (b"true123", ParseErrorKind::TrailingBytes, 4),
            (b"false,", ParseErrorKind::TrailingBytes, 5),
            (b"null,", ParseErrorKind::TrailingBytes, 4),
            (b"[true}", ParseErrorKind::UnexpectedByte, 5),
            (br#"{"a":true]"#, ParseErrorKind::UnexpectedByte, 9),
            (b"[nul]", ParseErrorKind::InvalidLiteral, 4),
            (b"truX", ParseErrorKind::InvalidLiteral, 3),
            (b"falsX", ParseErrorKind::InvalidLiteral, 4),
            (b"-x", ParseErrorKind::InvalidNumber, 1),
            (b"1.x", ParseErrorKind::InvalidNumber, 2),
            (b"1e+x", ParseErrorKind::InvalidNumber, 3),
            (
                br#""\uD800\u0041""#,
                ParseErrorKind::InvalidUnicodeEscape,
                1,
            ),
            (br#""\uD800a""#, ParseErrorKind::InvalidUnicodeEscape, 1),
            (br#""\u00G0""#, ParseErrorKind::InvalidUnicodeEscape, 5),
            (br#""\q""#, ParseErrorKind::InvalidEscape, 2),
        ];
        for &(src, want_kind, want_off) in exact_cases {
            for tier in IsaTier::ALL.into_iter().filter(|t| t.is_supported()) {
                let err = validate_with_tier(src, tier, def).unwrap_err();
                assert_eq!(
                    (err.kind, err.offset),
                    (want_kind, want_off),
                    "{tier:?} on {src:?}"
                );
            }
        }

        // Exact offending byte offset on invalid UTF-8 inside long strings (matching across all tiers).
        let mut utf8_long = alloc::vec::Vec::new();
        utf8_long.push(b'"');
        utf8_long.extend_from_slice(&[b'a'; 20]);
        utf8_long.extend_from_slice("é".as_bytes());
        utf8_long.extend_from_slice(&[b'b'; 20]);
        let bad_off = utf8_long.len() as u64;
        utf8_long.push(0xFF);
        utf8_long.extend_from_slice(&[b'c'; 20]);
        utf8_long.push(b'"');
        for tier in IsaTier::ALL.into_iter().filter(|t| t.is_supported()) {
            let err = validate_with_tier(&utf8_long, tier, def).unwrap_err();
            assert_eq!(err.kind, ParseErrorKind::InvalidUtf8, "{tier:?}");
            assert_eq!(err.offset, bad_off, "{tier:?}");
        }
    }

    #[test]
    fn boundary_truncated_unicode_escapes_rejected_across_tiers() {
        let def = ParseOptions::default();
        // A truncated `\u...` immediately before a 64-byte boundary-straddling `\uXXXX` or
        // surrogate pair `\uD83D\uDE00` must fail across every SIMD tier and agree with `Portable`.
        let prefixes: &[&[u8]] = &[b"\\u", b"\\u0", b"\\u00", b"\\u000"];
        let suffixes: &[&[u8]] = &[b"\\u0041", b"\\uD83D\\uDE00"];
        for &pref in prefixes {
            for &suff in suffixes {
                for cut in 50usize..=63 {
                    let pad = cut.saturating_sub(2 + pref.len());
                    let mut src = alloc::vec::Vec::with_capacity(80);
                    src.push(b'"');
                    src.extend_from_slice(b"\\n");
                    src.resize(1 + 2 + pad, b'a');
                    src.extend_from_slice(pref);
                    src.extend_from_slice(suff);
                    src.extend_from_slice(b"tail\"");
                    let want = validate_with_tier(&src, IsaTier::Portable, def).unwrap_err();
                    assert_eq!(want.kind, ParseErrorKind::InvalidUnicodeEscape);
                    for tier in IsaTier::ALL.into_iter().filter(|t| t.is_supported()) {
                        let v_err = validate_with_tier(&src, tier, def).unwrap_err();
                        let b_err = build_with_tier(&src, tier, def).unwrap_err();
                        assert_eq!(
                            v_err, want,
                            "{tier:?} validate mismatch on cut={cut} pref={pref:?} suff={suff:?}"
                        );
                        assert_eq!(
                            b_err, want,
                            "{tier:?} build mismatch on cut={cut} pref={pref:?} suff={suff:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn deep_nesting_spills_past_inline_depth() {
        let depth = INLINE_DEPTH + 40;
        let mut arr = alloc::vec::Vec::with_capacity(depth * 2 + 1);
        arr.resize(depth, b'[');
        arr.push(b'1');
        arr.resize(depth * 2 + 1, b']');
        validate(&arr).expect("deep array validate");
        let tape = build(&arr).expect("deep array build");
        assert_eq!(tape.nodes().len(), depth + 1);

        // Mixed object + array nesting past `INLINE_DEPTH` exercises both `stack_ovf` and `m_stack_ovf`.
        let mut mixed = alloc::vec::Vec::new();
        for i in 0..depth {
            if i % 2 == 0 {
                mixed.extend_from_slice(b"{\"a\":");
            } else {
                mixed.push(b'[');
            }
        }
        mixed.push(b'0');
        for i in (0..depth).rev() {
            mixed.push(if i % 2 == 0 { b'}' } else { b']' });
        }
        validate(&mixed).expect("deep mixed validate");
        let tape_m = build(&mixed).expect("deep mixed build");
        assert_eq!(tape_m.root_close() as usize, mixed.len());

        // `SkipSubtree` across `INLINE_DEPTH` spill via `test_find_first_key`.
        let mut wrapped = alloc::vec::Vec::new();
        wrapped.extend_from_slice(b"{\"skip\":");
        wrapped.extend_from_slice(&mixed);
        wrapped.extend_from_slice(b",\"hit\":99}");
        let span = test_find_first_key(&wrapped, b"hit", crate::kern::detect_tier())
            .expect("deep skip")
            .expect("found");
        assert_eq!(&wrapped[span.lo as usize..span.end as usize], b"99");
    }

    #[test]
    fn miri_covers_number_blocks_skip_and_stop() {
        use crate::model::{DemandSink, NodeRole, SinkAction};

        let def = ParseOptions::default();
        // Long coordinate array-of-arrays (> 128 B) exercises `run_number_blocks` under Miri.
        let coords = br#"{"coords":[[1.25,-2.5],[3.75,-4.5],[5.125,-6.25],[7.5,-8.75],[9.0,-10.0],[11.5,-12.5],[13.25,-14.75]]}"#;
        let t_port = build_with_tier(coords, IsaTier::Portable, def).unwrap();
        for tier in IsaTier::ALL.into_iter().filter(|t| t.is_supported()) {
            let t_simd = build_with_tier(coords, tier, def).unwrap();
            assert_eq!(t_simd.nodes(), t_port.nodes(), "{tier:?}");
        }

        // Stop on `on_close` inside `run_number_blocks` when outer root is `{` (must NOT reject `]`).
        struct StopOnInnerClose {
            closes: usize,
            stop_on_open: bool,
        }
        impl DemandSink for StopOnInnerClose {
            type Regs = ();
            fn init_regs(&mut self) {}
            fn finish_regs(&mut self, _: ()) {}
            fn on_scalar(
                &mut self,
                _: (),
                _: u64,
                _: u32,
                _: NodeKind,
                _: NodeRole,
                _: u16,
            ) -> ((), SinkAction) {
                ((), SinkAction::Continue)
            }
            fn on_open(&mut self, _: (), _: u64, _: NodeKind, _: NodeRole) -> ((), SinkAction) {
                if self.stop_on_open {
                    self.closes += 1;
                    if self.closes == 5 {
                        return ((), SinkAction::Stop);
                    }
                }
                ((), SinkAction::Continue)
            }
            fn on_close(&mut self, _: (), _: u64, _: NodeKind) -> ((), SinkAction) {
                if !self.stop_on_open {
                    self.closes += 1;
                    if self.closes == 7 {
                        return ((), SinkAction::Stop);
                    }
                }
                ((), SinkAction::Continue)
            }
        }

        for tier in IsaTier::ALL.into_iter().filter(|t| t.is_supported()) {
            let mut s_close = StopOnInnerClose {
                closes: 0,
                stop_on_open: false,
            };
            parse_with_tier(coords, &mut s_close, tier, def).unwrap();

            let mut s_open = StopOnInnerClose {
                closes: 0,
                stop_on_open: true,
            };
            parse_with_tier(coords, &mut s_open, tier, def).unwrap();
        }

        // Canonical `SinkAction` state-machine test across all supported tiers (including Miri/`no_std`).
        struct SkipStateSink {
            opens: usize,
            closes: usize,
            scalars: usize,
            finished: bool,
            mode: u8,
        }
        impl DemandSink for SkipStateSink {
            const CAN_SKIP: bool = true;
            type Regs = ();
            fn init_regs(&mut self) {}
            fn finish_regs(&mut self, _: ()) {
                self.finished = true;
            }
            fn on_scalar(
                &mut self,
                _: (),
                _: u64,
                _: u32,
                _: NodeKind,
                role: NodeRole,
                _: u16,
            ) -> ((), SinkAction) {
                self.scalars += 1;
                if self.mode == 1 && role == NodeRole::Value {
                    return ((), SinkAction::SkipRestOfContainer);
                }
                if self.mode == 2 {
                    return ((), SinkAction::Abort);
                }
                ((), SinkAction::Continue)
            }
            fn on_open(&mut self, _: (), _: u64, _: NodeKind, _: NodeRole) -> ((), SinkAction) {
                self.opens += 1;
                if self.mode == 0 && self.opens == 2 {
                    return ((), SinkAction::SkipSubtree);
                }
                ((), SinkAction::Continue)
            }
            fn on_close(&mut self, _: (), _: u64, _: NodeKind) -> ((), SinkAction) {
                self.closes += 1;
                ((), SinkAction::Continue)
            }
        }

        for tier in IsaTier::ALL.into_iter().filter(|t| t.is_supported()) {
            let mut sm0 = SkipStateSink {
                opens: 0,
                closes: 0,
                scalars: 0,
                finished: false,
                mode: 0,
            };
            parse_with_tier(br#"[[1, 2, {"a": 3}], 4]"#, &mut sm0, tier, def).unwrap();
            assert_eq!((sm0.opens, sm0.closes, sm0.scalars), (2, 1, 1), "{tier:?}");
            assert!(sm0.finished);

            let mut sm1 = SkipStateSink {
                opens: 0,
                closes: 0,
                scalars: 0,
                finished: false,
                mode: 1,
            };
            parse_with_tier(br#"{"a": 1, "b": [2, 3], "c": 4}"#, &mut sm1, tier, def).unwrap();
            assert_eq!((sm1.opens, sm1.closes, sm1.scalars), (1, 1, 2), "{tier:?}");
            assert!(sm1.finished);

            let mut sm2 = SkipStateSink {
                opens: 0,
                closes: 0,
                scalars: 0,
                finished: false,
                mode: 2,
            };
            let err = parse_with_tier(br#"{"a": 123BAD}"#, &mut sm2, tier, def).unwrap_err();
            assert_eq!(err.kind, ParseErrorKind::SinkAborted, "{tier:?}");
            assert!(sm2.finished);
        }
    }

    #[test]
    fn miri_covers_ndjson_rfc7464_concat_prefilter_and_cancel() {
        use crate::host::{AtomicCancelToken, InlineExecutor, NeverCancel};

        let exec = InlineExecutor;

        // NDJSON: CRLF, blank lines, missing trailing newline, BOM at offset 0.
        let mut nd = alloc::vec![0xEF, 0xBB, 0xBF];
        nd.extend_from_slice(b"{\"a\":1}\r\n  \n{\"b\":\"ok\"}\n[1,2,3]");
        for cs in [1usize, 3, 7, 16, 64] {
            let opts = StreamOptions {
                chunk_size: cs,
                ..StreamOptions::default()
            };
            let st = validate_stream_with_tier(
                &nd,
                Framing::Ndjson,
                opts,
                IsaTier::Portable,
                &exec,
                &NeverCancel,
            )
            .unwrap();
            assert_eq!(st.emitted, 3);
        }

        // Mid-file BOM must fail.
        let mid_bom = b"{\"a\":1}\n\xEF\xBB\xBF{\"b\":2}\n";
        let err = validate_stream_with_tier(
            mid_bom,
            Framing::Ndjson,
            StreamOptions {
                chunk_size: 4,
                ..StreamOptions::default()
            },
            IsaTier::Portable,
            &exec,
            &NeverCancel,
        )
        .unwrap_err();
        assert_eq!(err.offset, 8);

        // RFC 7464: leading ws, ws-only stream, multi-line records, empty RS spans, cut-number & unframed rejection.
        let st_ws = validate_stream_with_tier(
            b"  \r\n\t ",
            Framing::Rfc7464,
            StreamOptions::default(),
            IsaTier::Portable,
            &exec,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(st_ws.emitted, 0);

        let seq = b" \n\x1E{\n  \"k\": 1\n}\n\x1E\x1E123\n\x1E\"hi\"";
        let st = validate_stream_with_tier(
            seq,
            Framing::Rfc7464,
            StreamOptions {
                chunk_size: 5,
                ..StreamOptions::default()
            },
            IsaTier::Portable,
            &exec,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(st.emitted, 3);

        let cut_num = b"\x1E123\x1E456\n";
        let err = validate_stream_with_tier(
            cut_num,
            Framing::Rfc7464,
            StreamOptions::default(),
            IsaTier::Portable,
            &exec,
            &NeverCancel,
        )
        .unwrap_err();
        assert_eq!(err.kind, ParseErrorKind::InvalidNumber);
        assert_eq!(err.offset, 4);

        let unframed = b"  123\n\x1E456\n";
        let err = validate_stream_with_tier(
            unframed,
            Framing::Rfc7464,
            StreamOptions::default(),
            IsaTier::Portable,
            &exec,
            &NeverCancel,
        )
        .unwrap_err();
        assert_eq!(err.kind, ParseErrorKind::UnexpectedByte);
        assert_eq!(err.offset, 2);

        // Concatenated JSON: accepts self-delimiting & ws-delimited, rejects 1\x1e2.
        let cat = b"{\"a\":1}{\"b\":2} 123 true\"x\"[1]";
        let st = validate_stream_with_tier(
            cat,
            Framing::Concatenated,
            StreamOptions::default(),
            IsaTier::Portable,
            &exec,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(st.emitted, 6);

        let err = validate_stream_with_tier(
            b"1\x1E2",
            Framing::Concatenated,
            StreamOptions {
                limit: Some(1),
                ..StreamOptions::default()
            },
            IsaTier::Portable,
            &exec,
            &NeverCancel,
        )
        .unwrap_err();
        assert_eq!(err.kind, ParseErrorKind::InvalidNumber);

        // Opt-in RelaxedSkip prefilter enforces backslash-absence gate.
        let pre = b"{\"k\":\"miss\"}\n{\"k\":\"\\u0068it\"}\n{\"k\":\"hit\"}\n";
        let st = validate_stream_with_tier(
            pre,
            Framing::Ndjson,
            StreamOptions {
                prefilter: PrefilterMode::RelaxedSkip { needles: &[b"hit"] },
                ..StreamOptions::default()
            },
            IsaTier::Portable,
            &exec,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(st.emitted, 2);
        assert_eq!(st.skipped_prefilter, 1);

        // Cancellation returns `ParseErrorKind::Cancelled`.
        let cancel = AtomicCancelToken::new();
        cancel.cancel();
        let err = validate_stream_with_tier(
            &nd,
            Framing::Ndjson,
            StreamOptions::default(),
            IsaTier::Portable,
            &exec,
            &cancel,
        )
        .unwrap_err();
        assert_eq!(err.kind, ParseErrorKind::Cancelled);
    }

    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    #[test]
    fn miri_covers_parallel_ndjson_with_member_gaps() {
        use crate::host::{NeverCancel, ThreadPoolExecutor};

        // Repeating objects across multiple waves and chunks activate `MemberGaps`,
        // `PrefixTracker`, and `SyncLock` under Miri Stacked/Tree Borrows and ASan.
        let mut nd = alloc::vec::Vec::new();
        for i in 0..30 {
            nd.extend_from_slice(
                alloc::format!(
                    "{{\"id\":{i},\"name\":\"user_{i}\",\"active\":true,\"score\":{i}.5}}\r\n"
                )
                .as_bytes(),
            );
        }
        let exec = ThreadPoolExecutor::new(2);
        let st = validate_stream_with_tier(
            &nd,
            Framing::Ndjson,
            StreamOptions {
                chunk_size: 160,
                ..StreamOptions::default()
            },
            IsaTier::Portable,
            &exec,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(st.emitted, 30);

        // Multi-chunk prefix limit (spans chunk 0 + chunk 1 + wave cutoff).
        let st_lim = validate_stream_with_tier(
            &nd,
            Framing::Ndjson,
            StreamOptions {
                chunk_size: 160,
                limit: Some(11),
                ..StreamOptions::default()
            },
            IsaTier::Portable,
            &exec,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(st_lim.emitted, 11);
    }

    #[test]
    fn miri_covers_parallel_single_doc_validate_build_and_errors() {
        use crate::host::{AtomicCancelToken, InlineExecutor, NeverCancel};

        let opts = ParseOptions::default();
        let exec = InlineExecutor;

        // Multi-chunk doc with nested arrays (`[[[[...]]]]`), objects, escapes, UTF-8, numbers,
        // and literals so `DisjointBuf`, `ParallelTapeBuf`, `LocalStack` SWAR runs, and Phase 2B
        // cross-chunk reconciliation all run under Miri (both `std` and `no_std + fmt-json`).
        let mut doc = alloc::vec::Vec::new();
        doc.extend_from_slice(
            r#"{"arr":[[[[[[[[[[[1,2,3,4,5,6,7,8,9,10]]]]]]]]]]],"s":"caf\u00e9 \uD83D\uDE00 \"hi\"","u":"zażółć gęślą jaźń","m":{"a":true,"b":false,"c":null,"d":-12.5e+2},"big":"#
                .as_bytes(),
        );
        doc.extend(core::iter::repeat_n(b'9', 80));
        doc.push(b'}');

        let ref_tape = build(&doc).unwrap();
        for cs in [64usize, 128] {
            for tier in [IsaTier::Portable, crate::kern::detect_tier()] {
                validate_parallel_with_tier_and_chunk(&doc, opts, &exec, &NeverCancel, tier, cs)
                    .unwrap();
                validate_parallel_with_tier_chunk_and_wave(
                    &doc,
                    opts,
                    &exec,
                    &NeverCancel,
                    tier,
                    cs,
                    cs,
                )
                .unwrap();
                let par_tape =
                    build_parallel_with_tier_and_chunk(&doc, opts, &exec, &NeverCancel, tier, cs)
                        .unwrap();
                assert_eq!(par_tape.nodes(), ref_tape.nodes());
                assert_eq!(par_tape.root_close(), ref_tape.root_close());
            }
        }

        // First-error precedence invariants + depth limit + cancellation.
        let bad = br#"[1 "bad\x"]"#;
        let ref_err = validate(bad).unwrap_err();
        let par_err = validate_parallel_with_tier_and_chunk(
            bad,
            opts,
            &exec,
            &NeverCancel,
            IsaTier::Portable,
            64,
        )
        .unwrap_err();
        assert_eq!(par_err, ref_err);

        let cancel = AtomicCancelToken::new();
        cancel.cancel();
        let c_err = validate_parallel(&doc, opts, &exec, &cancel).unwrap_err();
        assert_eq!(c_err.kind, ParseErrorKind::Cancelled);
    }

    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    #[test]
    fn miri_covers_parallel_single_doc_multithreaded() {
        use crate::host::{NeverCancel, ThreadPoolExecutor};

        let mut doc = alloc::vec::Vec::from(&b"["[..]);
        for i in 0..40 {
            if i > 0 {
                doc.push(b',');
            }
            doc.extend_from_slice(
                alloc::format!(
                    "{{\"id\":{i},\"nested\":[[[[[[[[[{i}]]]]]]]]],\"s\":\"v\\n{i} é\"}}"
                )
                .as_bytes(),
            );
        }
        doc.push(b']');
        let ref_tape = build(&doc).unwrap();
        let pool = ThreadPoolExecutor::new(2);
        let par_tape = build_parallel_with_tier_and_chunk(
            &doc,
            ParseOptions::default(),
            &pool,
            &NeverCancel,
            IsaTier::Portable,
            64,
        )
        .unwrap();
        assert_eq!(par_tape.nodes(), ref_tape.nodes());
        assert_eq!(par_tape.root_close(), ref_tape.root_close());
    }

    #[test]
    fn parallel_giant_number_leading_zero_after_minus_rejected() {
        use crate::host::{InlineExecutor, NeverCancel};

        let opts = ParseOptions::default();
        let exec = InlineExecutor;
        // Place `-` at byte 63 (the final byte of chunk 0 for chunk_size = 64) so chunk 1 is
        // an all-scalar, all-digits chunk starting with `0` (e.g. `05...` or `050...`).
        for &(tail, expect_ok) in &[
            (&b"05"[..], false),
            (&b"050"[..], false),
            (&b"0"[..], true),
            (&b"0.5"[..], true),
        ] {
            let mut doc = alloc::vec![b' '; 63];
            doc.push(b'-');
            doc.extend_from_slice(tail);
            // Make chunk 1 full-length when testing the all_scalar && all_digits fast path.
            if !expect_ok {
                doc.resize(64 + 64, b'5');
            }
            let serial_ok = validate(&doc).is_ok();
            assert_eq!(serial_ok, expect_ok, "serial check for tail={tail:?}");
            for tier in IsaTier::ALL.into_iter().filter(|t| t.is_supported()) {
                let par_res = validate_parallel_with_tier_and_chunk(
                    &doc,
                    opts,
                    &exec,
                    &NeverCancel,
                    tier,
                    64,
                );
                assert_eq!(
                    par_res.is_ok(),
                    serial_ok,
                    "parallel mismatch on tier={tier:?} tail={tail:?}"
                );
                if !expect_ok {
                    assert_eq!(par_res.unwrap_err().kind, ParseErrorKind::InvalidNumber);
                }
            }
        }
    }
}
