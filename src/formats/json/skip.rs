//! Non-generic strict RFC 8259 skippers for `SinkAction::SkipSubtree` and `SkipRestOfContainer`.

use alloc::vec::Vec;
use core::mem::MaybeUninit;

use crate::formats::json::common::{
    dk_close_byte, dk_depth, dk_from_parent, dk_is_obj, pack_dk, push_overflow, scan_literal_ptr,
};
use crate::formats::json::scan::{
    INDENT_CLOSE, INDENT_OPEN, INDENT_SAME, IndentState, dispatch_string_stop, expect_colon,
    scan_number_ptr, scan_string_tail, skip_ws, skip_ws_after_colon, skip_ws_indent,
};
use crate::formats::json::tier::ParserTier;
use crate::kern::json::JsonKernel;
use crate::model::{INLINE_DEPTH, MAX_SCALAR_LEN, ParseError, ParseErrorKind};

/// Non-generic strict RFC 8259 validate-only string scanner for `SkipSubtree`/`SkipRestOfContainer`.
#[inline(always)]
pub(super) unsafe fn skip_string_only<T: ParserTier>(
    quote_p: *const u8,
    base: *const u8,
    end: *const u8,
) -> Result<*const u8, ParseError> {
    // SAFETY: Caller guarantees `base <= quote_p < end`, `*quote_p == b'"'`, and `T`'s ISA tier is supported.
    unsafe {
        let start = quote_p.add(1);
        let sr = if end.offset_from(start) >= 16 {
            let k = T::Kernel::scan_string_16(start);
            let q = start.add(k);
            if k < 16 {
                if *q == b'"' {
                    return Ok(q.add(1));
                }
                dispatch_string_stop::<T>(q, end)
            } else {
                T::scan_string_long(start, q, end)
            }
        } else {
            scan_string_tail(start, end)
        };
        if sr.is_err() {
            return Err(sr.into_err(base));
        }
        if sr.ptr.offset_from(start) as usize > MAX_SCALAR_LEN {
            return Err(ParseError::new(
                start.offset_from(base) as usize,
                ParseErrorKind::NodeLimitExceeded,
            ));
        }
        Ok(sr.ptr.add(1))
    }
}

#[inline(always)]
unsafe fn skip_scalar_inline<T: ParserTier>(
    p: *const u8,
    base: *const u8,
    end: *const u8,
) -> Option<Result<*const u8, ParseError>> {
    // SAFETY: Caller guarantees `base <= p < end` and `T`'s ISA tier is supported.
    unsafe {
        match *p {
            b'"' => Some(skip_string_only::<T>(p, base, end)),
            b'-' | b'0'..=b'9' => {
                let nr = scan_number_ptr(p, end);
                Some(if nr.is_err() {
                    Err(nr.into_err(base))
                } else if nr.ptr.offset_from(p) as usize > MAX_SCALAR_LEN {
                    Err(ParseError::new(
                        p.offset_from(base) as usize,
                        ParseErrorKind::NodeLimitExceeded,
                    ))
                } else {
                    Ok(nr.ptr)
                })
            }
            b't' | b'f' | b'n' => Some(
                scan_literal_ptr(p, end)
                    .map(|(np, _)| np)
                    .map_err(|(ep, k)| ParseError::new(ep.offset_from(base) as usize, k)),
            ),
            _ => None,
        }
    }
}

/// Fast inline scalar skipper; falls back to out-of-line `T::skip_json_value` for containers/EOF.
#[inline(always)]
pub(super) unsafe fn skip_scalar_or_value<T: ParserTier>(
    p: *const u8,
    base: *const u8,
    end: *const u8,
    dk: usize,
    max_depth: usize,
) -> Result<*const u8, ParseError> {
    // SAFETY: Caller guarantees `base <= p <= end` and `T`'s ISA tier is supported.
    unsafe {
        if p < end
            && let Some(res) = skip_scalar_inline::<T>(p, base, end)
        {
            return res;
        }
        T::skip_json_value(p, base, end, dk, max_depth)
    }
}

/// Validates `"key" <ws> : <ws>` starting at `p` (`*p == b'"'`), returning the value-start pointer.
#[inline(always)]
unsafe fn skip_key_colon<T: ParserTier>(
    p: *const u8,
    base: *const u8,
    end: *const u8,
) -> Result<*const u8, ParseError> {
    // SAFETY: Caller guarantees `base <= p < end` and `*p == b'"'`.
    unsafe {
        let p = skip_string_only::<T>(p, base, end)?;
        let p = expect_colon::<T>(p, base, end)?;
        Ok(skip_ws_after_colon::<T>(p, end))
    }
}

/// Strictly validates and skips a single JSON value (scalar or nested container),
/// returning a pointer immediately past the skipped value. Non-generic over `DemandSink`.
#[inline(always)]
pub(super) unsafe fn skip_json_value_impl<T: ParserTier>(
    mut p: *const u8,
    base: *const u8,
    end: *const u8,
    parent_dk: usize,
    max_depth: usize,
) -> Result<*const u8, ParseError> {
    let base_depth = dk_depth(parent_dk);
    let mut stack = [MaybeUninit::<u8>::uninit(); INLINE_DEPTH];
    let mut overflow: Vec<u8> = Vec::new();
    let mut rel_dk = 0usize;
    let mut ind = IndentState::START;
    // SAFETY: All dereferences guarded by `p < end`; `rel < INLINE_DEPTH` guards inline stack writes.
    unsafe {
        'val: loop {
            if p >= end {
                return Err(ParseError::new(
                    end.offset_from(base) as usize,
                    ParseErrorKind::UnexpectedEof,
                ));
            }
            if let Some(res) = skip_scalar_inline::<T>(p, base, end) {
                p = res?;
            } else if matches!(*p, b'{' | b'[') {
                let is_obj = *p == b'{';
                let rel = dk_depth(rel_dk);
                if base_depth + rel >= max_depth {
                    return Err(ParseError::new(
                        p.offset_from(base) as usize,
                        ParseErrorKind::DepthExceeded,
                    ));
                }
                let parent_byte = dk_close_byte(rel_dk);
                if rel < INLINE_DEPTH {
                    stack.get_unchecked_mut(rel).write(parent_byte);
                } else {
                    push_overflow(&mut overflow, parent_byte, p.offset_from(base) as usize)?;
                }
                rel_dk = pack_dk(rel + 1, is_obj);
                (p, ind) = skip_ws_indent::<T, INDENT_OPEN>(p.add(1), end, ind);
                if p >= end {
                    return Err(ParseError::new(
                        end.offset_from(base) as usize,
                        ParseErrorKind::UnexpectedEof,
                    ));
                }
                let close_b = if is_obj { b'}' } else { b']' };
                if *p == close_b {
                    let pc = if rel < INLINE_DEPTH {
                        stack.get_unchecked(rel).assume_init()
                    } else {
                        overflow.pop().unwrap_or(0)
                    };
                    rel_dk = dk_from_parent(rel, pc);
                    p = p.add(1);
                } else if is_obj {
                    if *p != b'"' {
                        return Err(ParseError::new(
                            p.offset_from(base) as usize,
                            ParseErrorKind::UnexpectedByte,
                        ));
                    }
                    p = skip_key_colon::<T>(p, base, end)?;
                    continue 'val;
                } else {
                    continue 'val;
                }
            } else {
                return Err(ParseError::new(
                    p.offset_from(base) as usize,
                    ParseErrorKind::UnexpectedByte,
                ));
            }

            loop {
                if rel_dk < 2 {
                    return Ok(p);
                }
                (p, ind) = skip_ws_indent::<T, INDENT_CLOSE>(p, end, ind);
                if p >= end {
                    return Err(ParseError::new(
                        end.offset_from(base) as usize,
                        ParseErrorKind::UnexpectedEof,
                    ));
                }
                let sep = *p;
                if sep == b',' {
                    (p, ind) = skip_ws_indent::<T, INDENT_SAME>(p.add(1), end, ind);
                    if !dk_is_obj(rel_dk) {
                        continue 'val;
                    }
                    if p >= end {
                        return Err(ParseError::new(
                            end.offset_from(base) as usize,
                            ParseErrorKind::UnexpectedEof,
                        ));
                    }
                    if *p != b'"' {
                        return Err(ParseError::new(
                            p.offset_from(base) as usize,
                            ParseErrorKind::UnexpectedByte,
                        ));
                    }
                    p = skip_key_colon::<T>(p, base, end)?;
                    continue 'val;
                }
                if sep == dk_close_byte(rel_dk) {
                    let rel = dk_depth(rel_dk) - 1;
                    let pc = if rel < INLINE_DEPTH {
                        stack.get_unchecked(rel).assume_init()
                    } else {
                        overflow.pop().unwrap_or(0)
                    };
                    rel_dk = dk_from_parent(rel, pc);
                    p = p.add(1);
                } else {
                    return Err(ParseError::new(
                        p.offset_from(base) as usize,
                        ParseErrorKind::UnexpectedByte,
                    ));
                }
            }
        }
    }
}

/// Strictly validates remaining members/elements inside an open container, returning a pointer AT
/// the container's closing `}` or `]` byte.
/// - `need_comma == false`: entered immediately after `{` or `[` (`SkipSubtree` on `on_open`).
/// - `need_comma == true`: entered immediately after a completed value (`SkipRestOfContainer`).
#[inline(always)]
pub(super) unsafe fn skip_json_rest_of_container_impl<T: ParserTier>(
    mut p: *const u8,
    base: *const u8,
    end: *const u8,
    is_obj: bool,
    cur_depth: usize,
    max_depth: usize,
    mut need_comma: bool,
) -> Result<*const u8, ParseError> {
    let expect_close = if is_obj { b'}' } else { b']' };
    // SAFETY: All pointer reads guarded against `end`.
    unsafe {
        loop {
            p = skip_ws::<T>(p, end);
            if p >= end {
                return Err(ParseError::new(
                    end.offset_from(base) as usize,
                    ParseErrorKind::UnexpectedEof,
                ));
            }
            let sep = *p;
            if sep == expect_close {
                return Ok(p);
            }
            if need_comma {
                if sep != b',' {
                    return Err(ParseError::new(
                        p.offset_from(base) as usize,
                        ParseErrorKind::UnexpectedByte,
                    ));
                }
                p = skip_ws::<T>(p.add(1), end);
                if p >= end {
                    return Err(ParseError::new(
                        end.offset_from(base) as usize,
                        ParseErrorKind::UnexpectedEof,
                    ));
                }
            }
            need_comma = true;
            if is_obj {
                if *p != b'"' {
                    return Err(ParseError::new(
                        p.offset_from(base) as usize,
                        ParseErrorKind::UnexpectedByte,
                    ));
                }
                p = skip_key_colon::<T>(p, base, end)?;
            }
            p = T::skip_json_value(p, base, end, pack_dk(cur_depth, is_obj), max_depth)?;
        }
    }
}
