//! UTF-8 string manipulation and pattern matching (`LIKE`, `ILIKE`, `SIMILAR TO`) kernels.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use regex_automata::nfa::thompson::{self, pikevm::PikeVM};
use regex_automata::util::syntax;
use regex_automata::{Anchored, Input};

use crate::model::columnar::{
    BufferBackingList, ColumnData, ColumnVector, LogicalType, StringView,
};

use super::{
    EvalContext, RowState, check_args_valid, eval_bool_rows, eval_bytes_rows, eval_i64_rows,
    mark_null, req_bytes, req_i64, req_str, row_state, row_str, scalar_to_string,
};
use crate::engine::EngineError;
use crate::engine::filter::{ErrorPolicy, EvalErrorCode};
use crate::engine::row_store::{append_arena_view, flush_arena_chunk};

const MAX_STRING_GROWTH_BYTES: usize = 4 * 1024 * 1024;

fn eval_len_mode(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
    byte_len: bool,
) -> Result<ColumnVector<'static>, EngineError> {
    let as_bytes = byte_len || matches!(a[0].logical_type, LogicalType::Binary);
    eval_i64_rows(a, c, p, LogicalType::Int64, |r| {
        let b = req_bytes(&a[0], r)?;
        Ok(if as_bytes {
            b.len()
        } else {
            core::str::from_utf8(b).map_or(b.len(), |s| s.chars().count())
        } as i64)
    })
}

fn eval_str_unary(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
    f: fn(&str) -> String,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, LogicalType::Utf8, |r| {
        Ok(f(req_str(&a[0], r)?).into_bytes())
    })
}

fn eval_str_binary_pred(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
    mut f: impl FnMut(&str, &str) -> bool,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bool_rows(a, c, p, |r| Ok(f(req_str(&a[0], r)?, req_str(&a[1], r)?)))
}

fn eval_trim_mode(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
    l: bool,
    r_side: bool,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, LogicalType::Utf8, |r| {
        let s = req_str(&a[0], r)?;
        let out = if a.len() == 2 {
            let cs = req_str(&a[1], r)?;
            let pred = |ch| cs.contains(ch);
            let s = if l { s.trim_start_matches(pred) } else { s };
            if r_side { s.trim_end_matches(pred) } else { s }
        } else {
            let s = if l { s.trim_start() } else { s };
            if r_side { s.trim_end() } else { s }
        };
        Ok(out.as_bytes().to_vec())
    })
}

builtin_fns! {
    pub(super) eval_len_mode;
    eval_str_len => (false), eval_octet_len => (true),
}
builtin_fns! {
    pub(super) eval_str_unary;
    eval_lower => (str::to_lowercase),
    eval_upper => (str::to_uppercase),
    eval_reverse => (|s: &str| s.chars().rev().collect()),
}
builtin_fns! {
    pub(super) eval_str_binary_pred;
    eval_starts_with => (|s: &str, t: &str| s.starts_with(t)),
    eval_ends_with => (|s: &str, t: &str| s.ends_with(t)),
    eval_contains => (|s: &str, t: &str| s.contains(t)),
}
builtin_fns! {
    pub(super) eval_trim_mode;
    eval_trim => (true, true), eval_ltrim => (true, false), eval_rtrim => (false, true),
}
builtin_fns! {
    pub(super) eval_left_right;
    eval_left => (true), eval_right => (false),
}
builtin_fns! {
    pub(super) eval_pad;
    eval_lpad => (true), eval_rpad => (false),
}
builtin_fns! {
    pub(super) eval_concat_inner;
    eval_concat => (false), eval_concat_ws => (true),
}
builtin_fns! {
    pub(super) eval_like_mode;
    eval_like => (false), eval_ilike => (true),
}

pub(super) fn eval_substr(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    let one_based = c.dialect.config().index_base == 1;
    eval_bytes_rows(a, c, p, LogicalType::Utf8, |r| {
        let (s, raw_start) = (req_str(&a[0], r)?, req_i64(&a[1], r)?);
        let clen = s.chars().count();
        let signed_start = if raw_start < 0 {
            (clen as i64).saturating_add(raw_start)
        } else if one_based {
            raw_start.saturating_sub(1)
        } else {
            raw_start
        };
        let start = usize::try_from(signed_start.max(0))
            .unwrap_or(usize::MAX)
            .min(clen);
        let take = if a.len() == 3 {
            let n = req_i64(&a[2], r)?;
            let adj = if signed_start < 0 {
                n.saturating_add(signed_start)
            } else {
                n
            }
            .max(0);
            usize::try_from(adj).unwrap_or(usize::MAX).min(clen)
        } else {
            clen
        };
        Ok(s.chars()
            .skip(start)
            .take(take)
            .collect::<String>()
            .into_bytes())
    })
}

fn eval_bytes_oom(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
    mut f: impl FnMut(usize, &mut bool) -> Result<Vec<u8>, EvalErrorCode>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_oom_dyn(a, c, p, &mut f)
}

type OomBytesRowFn<'a> = &'a mut dyn FnMut(usize, &mut bool) -> Result<Vec<u8>, EvalErrorCode>;

#[inline(never)]
fn eval_bytes_oom_dyn(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
    f: OomBytesRowFn<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    let mut oom = false;
    let res = eval_bytes_rows(a, c, p, LogicalType::Utf8, |r| f(r, &mut oom))?;
    if oom {
        Err(EngineError::OutOfMemory)
    } else {
        Ok(res)
    }
}

pub(super) fn eval_replace(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_oom(a, c, p, |r, oom| {
        let (s, from, to) = (req_str(&a[0], r)?, req_str(&a[1], r)?, req_str(&a[2], r)?);
        if from.is_empty() {
            return Ok(s.as_bytes().to_vec());
        }
        let limit = MAX_STRING_GROWTH_BYTES.max(s.len());
        let (mut out, mut last) = (Vec::with_capacity(s.len().min(limit)), 0usize);
        for (idx, _) in s.match_indices(from) {
            let chunk = &s.as_bytes()[last..idx];
            if out
                .len()
                .saturating_add(chunk.len())
                .saturating_add(to.len())
                > limit
            {
                *oom = true;
                return Ok(Vec::new());
            }
            out.extend_from_slice(chunk);
            out.extend_from_slice(to.as_bytes());
            last = idx + from.len();
        }
        let tail = &s.as_bytes()[last..];
        if out.len().saturating_add(tail.len()) > limit {
            *oom = true;
            return Ok(Vec::new());
        }
        out.extend_from_slice(tail);
        Ok(out)
    })
}

pub(super) fn eval_split_part(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, LogicalType::Utf8, |r| {
        let (s, d, idx) = (req_str(&a[0], r)?, req_str(&a[1], r)?, req_i64(&a[2], r)?);
        let part = if idx == 0 {
            ""
        } else if d.is_empty() {
            if idx == 1 || idx == -1 { s } else { "" }
        } else if idx > 0 {
            usize::try_from(idx - 1)
                .ok()
                .and_then(|n| s.split(d).nth(n))
                .unwrap_or("")
        } else {
            let parts: Vec<&str> = s.split(d).collect();
            match usize::try_from(idx.unsigned_abs()) {
                Ok(neg) if neg <= parts.len() => parts[parts.len() - neg],
                _ => "",
            }
        };
        Ok(part.as_bytes().to_vec())
    })
}

pub(super) fn eval_string_split(
    args: &[ColumnVector<'_>],
    ctx: &EvalContext<'_>,
    policy: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    let (len, mut offsets, mut views, mut owned, mut buffers, mut val_bm, mut abs_bm) = (
        ctx.row_count,
        Vec::with_capacity(ctx.row_count + 1),
        Vec::new(),
        Vec::new(),
        BufferBackingList::Empty,
        None,
        None,
    );
    offsets.push(0u32);
    for row in 0..len {
        if !check_args_valid(args, ctx, row, policy, &mut val_bm, &mut abs_bm)? {
            offsets.push(views.len() as u32);
            continue;
        }
        let (Some(s), Some(delim)) = (row_str(&args[0], row), row_str(&args[1], row)) else {
            policy.record(row, EvalErrorCode::TypeMismatch)?;
            mark_null(&mut val_bm, len, row);
            offsets.push(views.len() as u32);
            continue;
        };
        {
            let mut push_part = |b: &[u8]| -> Result<(), EngineError> {
                views.push(append_arena_view(b, &mut owned, &mut buffers, None)?);
                Ok(())
            };
            if delim.is_empty() {
                for ch in s.chars() {
                    push_part(ch.encode_utf8(&mut [0u8; 4]).as_bytes())?;
                }
            } else {
                for part in s.split(delim) {
                    push_part(part.as_bytes())?;
                }
            }
        }
        offsets.push(views.len() as u32);
    }
    flush_arena_chunk(&mut owned, &mut buffers, None)?;
    let values = ColumnVector::new(
        LogicalType::Utf8,
        ColumnData::StringView {
            views,
            buffers: buffers.into_owned(),
        },
    );
    Ok(ColumnVector::with_validity_and_absent(
        LogicalType::List(Box::new(LogicalType::Utf8)),
        ColumnData::List {
            offsets,
            values: Box::new(values),
        },
        val_bm,
        abs_bm,
    ))
}

#[inline]
fn push_col_str(buf: &mut String, col: &ColumnVector<'_>, row: usize) {
    if let Some(s) = row_str(col, row) {
        buf.push_str(s);
    } else {
        buf.push_str(&scalar_to_string(&col.slice_row_typed_scalar(row)));
    }
}

fn eval_concat_inner(
    args: &[ColumnVector<'_>],
    ctx: &EvalContext<'_>,
    policy: &mut ErrorPolicy<'_>,
    with_sep: bool,
) -> Result<ColumnVector<'static>, EngineError> {
    let (len, mut views, mut owned, mut buffers, mut val_bm, mut buf) = (
        ctx.row_count,
        Vec::with_capacity(ctx.row_count),
        Vec::new(),
        BufferBackingList::Empty,
        None,
        String::new(),
    );
    for row in 0..len {
        let mut errored = false;
        let sep = if with_sep {
            if let Some(code) = ctx.arg_errors.first().and_then(|m| m.code_at(row)) {
                policy.record(row, code)?;
                errored = true;
                None
            } else if row_state(&args[0], row) != RowState::Valid {
                errored = true;
                None
            } else if let Some(s) = row_str(&args[0], row) {
                Some(s)
            } else {
                policy.record(row, EvalErrorCode::TypeMismatch)?;
                errored = true;
                None
            }
        } else {
            None
        };
        if !errored {
            buf.clear();
            let mut first = true;
            for (ai, col) in args.iter().enumerate().skip(usize::from(with_sep)) {
                if let Some(code) = ctx.arg_errors.get(ai).and_then(|m| m.code_at(row)) {
                    policy.record(row, code)?;
                    errored = true;
                    break;
                }
                if row_state(col, row) != RowState::Valid {
                    continue;
                }
                if let Some(sp) = sep
                    && !first
                {
                    buf.push_str(sp);
                }
                first = false;
                push_col_str(&mut buf, col, row);
            }
        }
        if errored {
            mark_null(&mut val_bm, len, row);
            views.push(StringView::EMPTY);
        } else {
            views.push(append_arena_view(
                buf.as_bytes(),
                &mut owned,
                &mut buffers,
                None,
            )?);
        }
    }
    flush_arena_chunk(&mut owned, &mut buffers, None)?;
    Ok(ColumnVector::with_validity(
        LogicalType::Utf8,
        ColumnData::StringView {
            views,
            buffers: buffers.into_owned(),
        },
        val_bm,
    ))
}

pub(super) fn eval_concat_strict(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, LogicalType::Utf8, |r| {
        let mut buf = String::new();
        for col in a {
            push_col_str(&mut buf, col, r);
        }
        Ok(buf.into_bytes())
    })
}

pub(super) fn eval_instr(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_i64_rows(a, c, p, LogicalType::Int64, |r| {
        let (hay, needle) = (req_str(&a[0], r)?, req_str(&a[1], r)?);
        Ok(hay
            .find(needle)
            .map_or(0, |b| (hay[..b].chars().count() + 1) as i64))
    })
}

fn eval_left_right(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
    is_left: bool,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, LogicalType::Utf8, |r| {
        let (s, n) = (req_str(&a[0], r)?, req_i64(&a[1], r)?);
        let chars: Vec<char> = s.chars().collect();
        let clen = chars.len() as i64;
        let cnt = if n >= 0 {
            n.min(clen) as usize
        } else {
            clen.saturating_add(n).max(0) as usize
        };
        let sub: String = if is_left {
            chars[..cnt].iter().collect()
        } else {
            chars[chars.len() - cnt..].iter().collect()
        };
        Ok(sub.into_bytes())
    })
}

fn eval_pad(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
    is_left: bool,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, LogicalType::Utf8, |r| {
        let (s, wi) = (req_str(&a[0], r)?, req_i64(&a[1], r)?);
        let pad = if a.len() == 3 {
            req_str(&a[2], r)?
        } else {
            " "
        };
        let w = wi.clamp(0, (MAX_STRING_GROWTH_BYTES / 4) as i64) as usize;
        let chars: Vec<char> = s.chars().collect();
        let res = if w <= chars.len() {
            chars[..w].iter().collect()
        } else if pad.is_empty() {
            String::from(s)
        } else {
            let pchars: Vec<char> = pad.chars().collect();
            let mut out = String::with_capacity(w);
            if !is_left {
                out.push_str(s);
            }
            for i in 0..(w - chars.len()) {
                out.push(pchars[i % pchars.len()]);
            }
            if is_left {
                out.push_str(s);
            }
            out
        };
        Ok(res.into_bytes())
    })
}

pub(super) fn eval_repeat(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_oom(a, c, p, |r, oom| {
        let (s, n) = (req_str(&a[0], r)?, req_i64(&a[1], r)?);
        if n <= 0 || s.is_empty() {
            return Ok(Vec::new());
        }
        if (n as u64) > ((MAX_STRING_GROWTH_BYTES / s.len()) as u64) {
            *oom = true;
            return Ok(Vec::new());
        }
        Ok(s.repeat(n as usize).into_bytes())
    })
}

#[inline]
fn match_like_slice<T: Copy + Eq>(
    text: &[T],
    pat: &[T],
    pct: T,
    under: T,
    esc: Option<T>,
    eq: impl Fn(T, T) -> bool,
) -> bool {
    let is_esc_pct = |pi: usize| esc.is_some_and(|e| eq(pct, e)) && pi + 1 < pat.len();
    let (mut ti, mut pi, mut star_pi, mut star_ti) = (0usize, 0usize, None, 0usize);
    while ti < text.len() {
        if pi < pat.len() {
            let p = pat[pi];
            if esc.is_some_and(|e| eq(p, e)) && pi + 1 < pat.len() {
                if eq(text[ti], pat[pi + 1]) {
                    ti += 1;
                    pi += 2;
                    continue;
                }
            } else if p == pct {
                while pi < pat.len() && pat[pi] == pct && !is_esc_pct(pi) {
                    pi += 1;
                }
                (star_pi, star_ti) = (Some(pi), ti);
                continue;
            } else if p == under || eq(text[ti], p) {
                ti += 1;
                pi += 1;
                continue;
            }
        }
        if let Some(sp) = star_pi {
            star_ti += 1;
            (ti, pi) = (star_ti, sp);
        } else {
            return false;
        }
    }
    while pi < pat.len() && pat[pi] == pct && !is_esc_pct(pi) {
        pi += 1;
    }
    pi == pat.len()
}

/// Linear O(n + m) SQL `LIKE` / `ILIKE` matcher supporting `%`, `_`, and optional `ESCAPE` char.
#[must_use]
pub(crate) fn match_like(
    text: &str,
    pattern: &str,
    escape: Option<char>,
    case_insensitive: bool,
) -> bool {
    if text.is_ascii() && pattern.is_ascii() && escape.is_none_or(|c| c.is_ascii()) {
        return match_like_slice(
            text.as_bytes(),
            pattern.as_bytes(),
            b'%',
            b'_',
            escape.map(|c| c as u8),
            |a, b| {
                if case_insensitive {
                    a.eq_ignore_ascii_case(&b)
                } else {
                    a == b
                }
            },
        );
    }
    let norm = |s: &str| -> Vec<char> {
        if case_insensitive {
            s.chars().flat_map(char::to_lowercase).collect()
        } else {
            s.chars().collect()
        }
    };
    let (t, p) = (norm(text), norm(pattern));
    let esc = escape.map(|c| {
        if case_insensitive {
            c.to_lowercase().next().unwrap_or(c)
        } else {
            c
        }
    });
    match_like_slice(&t, &p, '%', '_', esc, |a, b| a == b)
}

#[inline]
fn opt_escape(a: &[ColumnVector<'_>], r: usize) -> Result<Option<char>, EvalErrorCode> {
    Ok(if a.len() == 3 {
        req_str(&a[2], r)?.chars().next()
    } else {
        None
    })
}

fn eval_like_mode(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
    ci: bool,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bool_rows(a, c, p, |r| {
        Ok(match_like(
            req_str(&a[0], r)?,
            req_str(&a[1], r)?,
            opt_escape(a, r)?,
            ci,
        ))
    })
}

fn push_escaped(out: &mut String, c: char, specials: &str) {
    if specials.contains(c) {
        out.push('\\');
    }
    out.push(c);
}

const REGEX_LIT_SPECIALS: &str = r"\.+*?()|[]{}^$";
const REGEX_CC_SPECIALS: &str = r"\[]-^&~";

/// Translates a SQL `SIMILAR TO` pattern to an anchored `regex-automata` pattern.
fn similar_to_to_regex(pattern: &str, esc: Option<char>) -> Option<String> {
    let mut out = String::with_capacity(pattern.len() + 10);
    out.push_str(r"\A(?:");
    let mut chars = pattern.chars().peekable();
    let (mut depth, mut can_quant) = (0usize, false);
    while let Some(ch) = chars.next() {
        if esc == Some(ch) {
            push_escaped(&mut out, chars.next().unwrap_or(ch), REGEX_LIT_SPECIALS);
            can_quant = true;
            continue;
        }
        can_quant = match ch {
            '%' => {
                out.push_str("(?:.*)");
                true
            }
            '_' => {
                out.push('.');
                true
            }
            '(' => {
                if depth >= 32 {
                    return None;
                }
                depth += 1;
                out.push_str("(?:");
                false
            }
            ')' => {
                depth = depth.checked_sub(1)?;
                out.push(')');
                true
            }
            '|' => {
                out.push('|');
                false
            }
            '*' | '+' | '?' if can_quant => {
                out.push(ch);
                false
            }
            '[' => {
                let negated = chars.next_if_eq(&'^').is_some();
                let (mut body, mut closed, mut has_item) = (String::new(), false, false);
                while let Some(c) = chars.next() {
                    if c == ']' {
                        closed = true;
                        break;
                    }
                    let lo = if esc == Some(c) { chars.next()? } else { c };
                    if chars.peek() == Some(&'-') {
                        let mut look = chars.clone();
                        look.next();
                        if !matches!(look.peek(), None | Some(&']')) {
                            chars.next();
                            let c2 = chars.next()?;
                            let hi = if esc == Some(c2) { chars.next()? } else { c2 };
                            if lo <= hi {
                                push_escaped(&mut body, lo, REGEX_CC_SPECIALS);
                                body.push('-');
                                push_escaped(&mut body, hi, REGEX_CC_SPECIALS);
                                has_item = true;
                            }
                            continue;
                        }
                    }
                    push_escaped(&mut body, lo, REGEX_CC_SPECIALS);
                    has_item = true;
                }
                if !closed {
                    return None;
                }
                if has_item {
                    out.push('[');
                    if negated {
                        out.push('^');
                    }
                    out.push_str(&body);
                    out.push(']');
                } else {
                    out.push_str(if negated { "." } else { r"[^\s\S]" });
                }
                true
            }
            c => {
                push_escaped(&mut out, c, REGEX_LIT_SPECIALS);
                true
            }
        };
    }
    (depth == 0).then(|| {
        out.push_str(r")\z");
        out
    })
}

fn compile_similar_to(pattern: &str, esc: Option<char>) -> Option<PikeVM> {
    let re_src = similar_to_to_regex(pattern, esc)?;
    PikeVM::builder()
        .syntax(
            syntax::Config::new()
                .dot_matches_new_line(true)
                .nest_limit(32),
        )
        .thompson(thompson::Config::new().nfa_size_limit(Some(256 * 1024)))
        .build(&re_src)
        .ok()
}

/// SQL `SIMILAR TO` full-string linear-time matcher supporting `%`, `_`, `|`, `*`, `+`, `?`,
/// grouping `(...)`, character classes `[...]`, and optional `ESCAPE`.
#[must_use]
pub(crate) fn match_similar_to(text: &str, pattern: &str, escape: Option<char>) -> bool {
    let Some(vm) = compile_similar_to(pattern, escape) else {
        return false;
    };
    let mut cache = vm.create_cache();
    vm.is_match(
        &mut cache,
        Input::new(text.as_bytes()).anchored(Anchored::Yes),
    )
}

pub(super) fn eval_similar_to(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    fn const_utf8<'a>(col: &'a ColumnVector<'_>) -> Option<&'a str> {
        match &col.data {
            ColumnData::Constant {
                value: crate::model::columnar::ScalarValue::Utf8(s),
                ..
            } => Some(s.as_str()),
            _ => None,
        }
    }
    let const_esc = match a.get(2) {
        None => Some(None),
        Some(col) => const_utf8(col).map(|s| s.chars().next()),
    };
    if let (Some(pat), Some(esc)) = (const_utf8(&a[1]), const_esc) {
        let mut compiled = compile_similar_to(pat, esc).map(|vm| {
            let cache = vm.create_cache();
            (vm, cache)
        });
        return eval_bool_rows(a, c, p, |r| {
            let s = req_str(&a[0], r)?;
            Ok(compiled.as_mut().is_some_and(|(vm, cache)| {
                vm.is_match(cache, Input::new(s.as_bytes()).anchored(Anchored::Yes))
            }))
        });
    }
    eval_bool_rows(a, c, p, |r| {
        Ok(match_similar_to(
            req_str(&a[0], r)?,
            req_str(&a[1], r)?,
            opt_escape(a, r)?,
        ))
    })
}

const MAX_SEARCH_TOKEN_BYTES: usize = 128;

fn for_each_search_token(s: &str, buf: &mut String, mut on_tok: impl FnMut(&str) -> bool) -> bool {
    buf.clear();
    for ch in s.chars() {
        if ch.is_alphanumeric() {
            buf.extend(ch.to_lowercase());
        } else if !buf.is_empty() {
            let stop = buf.len() <= MAX_SEARCH_TOKEN_BYTES && on_tok(buf.as_str());
            buf.clear();
            if stop {
                return true;
            }
        }
    }
    !buf.is_empty() && buf.len() <= MAX_SEARCH_TOKEN_BYTES && on_tok(buf.as_str())
}

fn match_search(hay: &str, q_toks: &[String], hit: &mut Vec<bool>, buf: &mut String) -> bool {
    if q_toks.is_empty() {
        return false;
    }
    hit.clear();
    hit.resize(q_toks.len(), false);
    let mut rem = q_toks.len();
    for_each_search_token(hay, buf, |t| {
        if let Ok(i) = q_toks.binary_search_by(|q| q.as_str().cmp(t))
            && !hit[i]
        {
            hit[i] = true;
            rem -= 1;
        }
        rem == 0
    })
}

pub(super) fn eval_search(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    let (mut q_toks, mut hit, mut buf) = (Vec::new(), Vec::new(), String::new());
    let tok_q = |q: &str, buf: &mut String, out: &mut Vec<String>| {
        out.clear();
        for_each_search_token(q, buf, |t| {
            out.push(String::from(t));
            false
        });
        out.sort();
        out.dedup();
    };
    if let ColumnData::Constant {
        value: crate::model::columnar::ScalarValue::Utf8(q),
        ..
    } = &a[1].data
    {
        tok_q(q, &mut buf, &mut q_toks);
        return eval_bool_rows(a, c, p, |r| {
            Ok(match_search(
                req_str(&a[0], r)?,
                &q_toks,
                &mut hit,
                &mut buf,
            ))
        });
    }
    eval_bool_rows(a, c, p, |r| {
        let (hay, q) = (req_str(&a[0], r)?, req_str(&a[1], r)?);
        tok_q(q, &mut buf, &mut q_toks);
        Ok(match_search(hay, &q_toks, &mut hit, &mut buf))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::EvalDialect;
    use crate::model::columnar::ScalarValue;

    #[test]
    fn replace_growth_bomb_returns_oom_without_huge_alloc() {
        let a_big = "a".repeat(100_000);
        let b_big = "b".repeat(100_000);
        let args = [
            ColumnVector::new(
                LogicalType::Utf8,
                ColumnData::Constant {
                    value: ScalarValue::Utf8(a_big),
                    len: 1,
                },
            ),
            ColumnVector::new(
                LogicalType::Utf8,
                ColumnData::Constant {
                    value: ScalarValue::Utf8(String::from("a")),
                    len: 1,
                },
            ),
            ColumnVector::new(
                LogicalType::Utf8,
                ColumnData::Constant {
                    value: ScalarValue::Utf8(b_big),
                    len: 1,
                },
            ),
        ];
        let ctx = EvalContext {
            dialect: EvalDialect::Sql3vl,
            row_count: 1,
            arg_errors: &[],
            intervals: &[],
        };
        let mut pol = ErrorPolicy::FailFast;
        assert!(matches!(
            eval_replace(&args, &ctx, &mut pol),
            Err(EngineError::OutOfMemory)
        ));
    }

    #[test]
    fn match_like_escape_percent_trailing_wildcards() {
        for ci in [false, true] {
            assert!(!match_like("x", "x%%", Some('%'), ci));
            assert!(match_like("x%", "x%%", Some('%'), ci));
            assert!(match_like("x", "x%", Some('%'), ci));
            assert!(!match_like("x", "x%%%", Some('%'), ci));
            assert!(match_like("x%", "x%%%", Some('%'), ci));
            assert!(match_like("x%abc", "x%%%", Some('%'), ci));
            assert!(!match_like("é", "é%%", Some('%'), ci));
            assert!(match_like("é%", "é%%", Some('%'), ci));
            assert!(match_like("é", "é%", Some('%'), ci));
        }
    }

    #[test]
    fn string_builtins_large_i64_indices_and_repeat_cap() {
        let mk_str = |s: &str| {
            ColumnVector::new(
                LogicalType::Utf8,
                ColumnData::Constant {
                    value: ScalarValue::Utf8(String::from(s)),
                    len: 1,
                },
            )
        };
        let mk_i64 = |v: i64| {
            ColumnVector::new(
                LogicalType::Int64,
                ColumnData::Constant {
                    value: ScalarValue::Int64(v),
                    len: 1,
                },
            )
        };
        let ctx = EvalContext {
            dialect: EvalDialect::Sql3vl,
            row_count: 1,
            arg_errors: &[],
            intervals: &[],
        };
        let mut pol = ErrorPolicy::FailFast;

        let big = (1i64 << 32) + 1;
        assert!(matches!(
            eval_repeat(&[mk_str("a"), mk_i64(big)], &ctx, &mut pol),
            Err(EngineError::OutOfMemory)
        ));

        let sub = eval_substr(&[mk_str("abc"), mk_i64(big), mk_i64(2)], &ctx, &mut pol).unwrap();
        assert_eq!(row_str(&sub, 0), Some(""));

        let sub_take = eval_substr(
            &[mk_str("abc"), mk_i64(1), mk_i64(1i64 << 32)],
            &ctx,
            &mut pol,
        )
        .unwrap();
        assert_eq!(row_str(&sub_take, 0), Some("abc"));

        let sp_pos =
            eval_split_part(&[mk_str("a,b,c"), mk_str(","), mk_i64(big)], &ctx, &mut pol).unwrap();
        assert_eq!(row_str(&sp_pos, 0), Some(""));

        let sp_neg = eval_split_part(
            &[mk_str("a,b,c"), mk_str(","), mk_i64(-big)],
            &ctx,
            &mut pol,
        )
        .unwrap();
        assert_eq!(row_str(&sp_neg, 0), Some(""));
    }

    #[test]
    fn eval_search_unicode_case_fold_and_null_propagation() {
        let docs = ColumnVector::try_from_scalars(
            LogicalType::Utf8,
            &[
                ScalarValue::Utf8(String::from("Rust-2026: Über fast engine")),
                ScalarValue::Utf8(String::from("rust only")),
                ScalarValue::Null,
            ],
        )
        .unwrap();
        let query = ColumnVector::new(
            LogicalType::Utf8,
            ColumnData::Constant {
                value: ScalarValue::Utf8(String::from("RUST über 2026")),
                len: 3,
            },
        );
        let ctx = EvalContext {
            dialect: EvalDialect::Sql3vl,
            row_count: 3,
            arg_errors: &[],
            intervals: &[],
        };
        let mut pol = ErrorPolicy::FailFast;
        let out = eval_search(&[docs.clone(), query], &ctx, &mut pol).unwrap();
        assert_eq!(out.slice_row_typed_scalar(0), ScalarValue::Bool(true));
        assert_eq!(out.slice_row_typed_scalar(1), ScalarValue::Bool(false));
        assert_eq!(out.slice_row_typed_scalar(2), ScalarValue::Null);

        let empty_q = ColumnVector::new(
            LogicalType::Utf8,
            ColumnData::Constant {
                value: ScalarValue::Utf8(String::from("!!!")),
                len: 3,
            },
        );
        let out_empty = eval_search(&[docs, empty_q], &ctx, &mut pol).unwrap();
        assert_eq!(
            out_empty.slice_row_typed_scalar(0),
            ScalarValue::Bool(false)
        );
        assert_eq!(
            out_empty.slice_row_typed_scalar(1),
            ScalarValue::Bool(false)
        );
        assert_eq!(out_empty.slice_row_typed_scalar(2), ScalarValue::Null);
    }
}
