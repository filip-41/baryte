//! UTF-8 string manipulation and pattern matching (`LIKE`, `ILIKE`, `SIMILAR TO`) kernels.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::model::columnar::{
    BufferBackingList, ColumnData, ColumnVector, LogicalType, StringView,
};

use super::{
    EvalContext, RowState, check_args_valid, eval_bool_rows, eval_bytes_rows, eval_i64_rows,
    mark_null, row_bytes, row_i64, row_state, row_str, scalar_to_string,
};
use crate::engine::EngineError;
use crate::engine::filter::{ErrorPolicy, EvalErrorCode};
use crate::engine::row_store::{append_arena_view, flush_arena_chunk};

const MAX_STRING_GROWTH_BYTES: usize = 4 * 1024 * 1024;

pub(super) fn eval_str_len(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    let is_bin = matches!(a[0].logical_type, LogicalType::Binary);
    eval_i64_rows(a, c, p, LogicalType::Int64, |r| {
        let b = row_bytes(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?;
        Ok(if is_bin {
            b.len()
        } else {
            core::str::from_utf8(b).map_or(b.len(), |s| s.chars().count())
        } as i64)
    })
}

pub(super) fn eval_octet_len(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_i64_rows(a, c, p, LogicalType::Int64, |r| {
        Ok(row_bytes(&a[0], r)
            .ok_or(EvalErrorCode::TypeMismatch)?
            .len() as i64)
    })
}

pub(super) fn eval_lower(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, LogicalType::Utf8, |r| {
        Ok(row_str(&a[0], r)
            .ok_or(EvalErrorCode::TypeMismatch)?
            .to_lowercase()
            .into_bytes())
    })
}

pub(super) fn eval_upper(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, LogicalType::Utf8, |r| {
        Ok(row_str(&a[0], r)
            .ok_or(EvalErrorCode::TypeMismatch)?
            .to_uppercase()
            .into_bytes())
    })
}

pub(super) fn eval_reverse(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, LogicalType::Utf8, |r| {
        Ok(row_str(&a[0], r)
            .ok_or(EvalErrorCode::TypeMismatch)?
            .chars()
            .rev()
            .collect::<String>()
            .into_bytes())
    })
}

fn eval_trim_mode(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
    l: bool,
    r_side: bool,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, LogicalType::Utf8, |r| {
        let s = row_str(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?;
        let out = if a.len() == 2 {
            let cs = row_str(&a[1], r).ok_or(EvalErrorCode::TypeMismatch)?;
            match (l, r_side) {
                (true, true) => s.trim_matches(|ch| cs.contains(ch)),
                (true, false) => s.trim_start_matches(|ch| cs.contains(ch)),
                (false, true) => s.trim_end_matches(|ch| cs.contains(ch)),
                _ => s,
            }
        } else {
            match (l, r_side) {
                (true, true) => s.trim(),
                (true, false) => s.trim_start(),
                (false, true) => s.trim_end(),
                _ => s,
            }
        };
        Ok(out.as_bytes().to_vec())
    })
}

pub(super) fn eval_trim(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_trim_mode(a, c, p, true, true)
}
pub(super) fn eval_ltrim(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_trim_mode(a, c, p, true, false)
}
pub(super) fn eval_rtrim(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_trim_mode(a, c, p, false, true)
}

pub(super) fn eval_substr(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    let one_based = c.dialect.config().index_base == 1;
    eval_bytes_rows(a, c, p, LogicalType::Utf8, |r| {
        let (s, raw_start) = (
            row_str(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?,
            row_i64(&a[1], r).ok_or(EvalErrorCode::TypeMismatch)?,
        );
        let clen = s.chars().count() as i64;
        let signed_start = if one_based {
            if raw_start > 0 {
                raw_start.saturating_sub(1)
            } else if raw_start < 0 {
                clen.saturating_add(raw_start)
            } else {
                -1
            }
        } else if raw_start < 0 {
            clen.saturating_add(raw_start)
        } else {
            raw_start
        };
        let start = signed_start.max(0);
        let take = if a.len() == 3 {
            let n = row_i64(&a[2], r).ok_or(EvalErrorCode::TypeMismatch)?;
            if signed_start < 0 {
                n.saturating_add(signed_start).max(0)
            } else {
                n.max(0)
            }
        } else {
            clen
        };
        Ok(s.chars()
            .skip(start as usize)
            .take(take as usize)
            .collect::<String>()
            .into_bytes())
    })
}

pub(super) fn eval_replace(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, LogicalType::Utf8, |r| {
        let (s, from, to) = (
            row_str(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?,
            row_str(&a[1], r).ok_or(EvalErrorCode::TypeMismatch)?,
            row_str(&a[2], r).ok_or(EvalErrorCode::TypeMismatch)?,
        );
        Ok(if from.is_empty() {
            s.as_bytes().to_vec()
        } else {
            s.replace(from, to).into_bytes()
        })
    })
}

pub(super) fn eval_split_part(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, LogicalType::Utf8, |r| {
        let (s, d, idx) = (
            row_str(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?,
            row_str(&a[1], r).ok_or(EvalErrorCode::TypeMismatch)?,
            row_i64(&a[2], r).ok_or(EvalErrorCode::TypeMismatch)?,
        );
        let part = if idx == 0 {
            ""
        } else if d.is_empty() {
            if idx == 1 || idx == -1 { s } else { "" }
        } else if idx > 0 {
            s.split(d).nth((idx - 1) as usize).unwrap_or("")
        } else {
            let parts: Vec<&str> = s.split(d).collect();
            let neg = idx.unsigned_abs() as usize;
            if neg <= parts.len() {
                parts[parts.len() - neg]
            } else {
                ""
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
        if delim.is_empty() {
            for ch in s.chars() {
                let mut b = [0u8; 4];
                views.push(append_arena_view(
                    ch.encode_utf8(&mut b).as_bytes(),
                    &mut owned,
                    &mut buffers,
                    None,
                )?);
            }
        } else {
            for part in s.split(delim) {
                views.push(append_arena_view(
                    part.as_bytes(),
                    &mut owned,
                    &mut buffers,
                    None,
                )?);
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
        let sep = if with_sep {
            if let Some(code) = ctx.arg_errors.first().and_then(|m| m.code_at(row)) {
                policy.record(row, code)?;
                mark_null(&mut val_bm, len, row);
                views.push(StringView::EMPTY);
                continue;
            }
            if row_state(&args[0], row) != RowState::Valid {
                mark_null(&mut val_bm, len, row);
                views.push(StringView::EMPTY);
                continue;
            }
            let Some(s) = row_str(&args[0], row) else {
                policy.record(row, EvalErrorCode::TypeMismatch)?;
                mark_null(&mut val_bm, len, row);
                views.push(StringView::EMPTY);
                continue;
            };
            Some(s)
        } else {
            None
        };
        buf.clear();
        let (mut first, mut errored) = (true, false);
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
            if let Some(s) = row_str(col, row) {
                buf.push_str(s);
            } else {
                buf.push_str(&scalar_to_string(&col.slice_row_typed_scalar(row)));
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

pub(super) fn eval_concat(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_concat_inner(a, c, p, false)
}
pub(super) fn eval_concat_ws(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_concat_inner(a, c, p, true)
}

pub(super) fn eval_concat_strict(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, LogicalType::Utf8, |r| {
        let mut buf = String::new();
        for col in a {
            if let Some(s) = row_str(col, r) {
                buf.push_str(s);
            } else {
                buf.push_str(&scalar_to_string(&col.slice_row_typed_scalar(r)));
            }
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
        let (hay, needle) = (
            row_str(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?,
            row_str(&a[1], r).ok_or(EvalErrorCode::TypeMismatch)?,
        );
        Ok(hay
            .find(needle)
            .map_or(0, |b| (hay[..b].chars().count() + 1) as i64))
    })
}

pub(super) fn eval_starts_with(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bool_rows(a, c, p, |r| {
        Ok(row_str(&a[0], r)
            .ok_or(EvalErrorCode::TypeMismatch)?
            .starts_with(row_str(&a[1], r).ok_or(EvalErrorCode::TypeMismatch)?))
    })
}
pub(super) fn eval_ends_with(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bool_rows(a, c, p, |r| {
        Ok(row_str(&a[0], r)
            .ok_or(EvalErrorCode::TypeMismatch)?
            .ends_with(row_str(&a[1], r).ok_or(EvalErrorCode::TypeMismatch)?))
    })
}
pub(super) fn eval_contains(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bool_rows(a, c, p, |r| {
        Ok(row_str(&a[0], r)
            .ok_or(EvalErrorCode::TypeMismatch)?
            .contains(row_str(&a[1], r).ok_or(EvalErrorCode::TypeMismatch)?))
    })
}

fn eval_left_right(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
    is_left: bool,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, LogicalType::Utf8, |r| {
        let (s, n) = (
            row_str(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?,
            row_i64(&a[1], r).ok_or(EvalErrorCode::TypeMismatch)?,
        );
        let chars: Vec<char> = s.chars().collect();
        let clen = chars.len() as i64;
        let cnt = if n >= 0 {
            n.min(clen) as usize
        } else {
            (clen + n).max(0) as usize
        };
        let sub: String = if is_left {
            chars[..cnt].iter().collect()
        } else {
            chars[chars.len() - cnt..].iter().collect()
        };
        Ok(sub.into_bytes())
    })
}

pub(super) fn eval_left(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_left_right(a, c, p, true)
}
pub(super) fn eval_right(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_left_right(a, c, p, false)
}

fn eval_pad(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
    is_left: bool,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bytes_rows(a, c, p, LogicalType::Utf8, |r| {
        let (s, wi) = (
            row_str(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?,
            row_i64(&a[1], r).ok_or(EvalErrorCode::TypeMismatch)?,
        );
        let pad = if a.len() == 3 {
            row_str(&a[2], r).ok_or(EvalErrorCode::TypeMismatch)?
        } else {
            " "
        };
        let w = (wi.max(0) as usize).min(MAX_STRING_GROWTH_BYTES / 4);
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

pub(super) fn eval_lpad(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_pad(a, c, p, true)
}
pub(super) fn eval_rpad(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_pad(a, c, p, false)
}

pub(super) fn eval_repeat(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    let mut oom = false;
    let res = eval_bytes_rows(a, c, p, LogicalType::Utf8, |r| {
        let (s, n) = (
            row_str(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?,
            row_i64(&a[1], r).ok_or(EvalErrorCode::TypeMismatch)?,
        );
        if n <= 0 || s.is_empty() {
            return Ok(Vec::new());
        }
        let cnt = n as usize;
        if s.len().saturating_mul(cnt) > MAX_STRING_GROWTH_BYTES {
            oom = true;
            return Ok(Vec::new());
        }
        Ok(s.repeat(cnt).into_bytes())
    })?;
    if oom {
        return Err(EngineError::OutOfMemory);
    }
    Ok(res)
}

/// Linear O(n + m) SQL `LIKE` / `ILIKE` matcher supporting `%`, `_`, and optional `ESCAPE` char.
#[must_use]
pub fn match_like(text: &str, pattern: &str, escape: Option<char>, case_insensitive: bool) -> bool {
    let norm = |s: &str| -> Vec<char> {
        if case_insensitive {
            s.chars().flat_map(char::to_lowercase).collect()
        } else {
            s.chars().collect()
        }
    };
    let (t, raw_p) = (norm(text), norm(pattern));
    let esc = escape.map(|c| {
        if case_insensitive {
            c.to_lowercase().next().unwrap_or(c)
        } else {
            c
        }
    });
    #[derive(Clone, Copy)]
    enum Tok {
        AnySeq,
        AnyOne,
        Lit(char),
    }
    let (mut toks, mut i) = (Vec::with_capacity(raw_p.len()), 0);
    while i < raw_p.len() {
        let ch = raw_p[i];
        if esc == Some(ch) && i + 1 < raw_p.len() {
            toks.push(Tok::Lit(raw_p[i + 1]));
            i += 2;
        } else if ch == '%' {
            if !matches!(toks.last(), Some(Tok::AnySeq)) {
                toks.push(Tok::AnySeq);
            }
            i += 1;
        } else if ch == '_' {
            toks.push(Tok::AnyOne);
            i += 1;
        } else {
            toks.push(Tok::Lit(ch));
            i += 1;
        }
    }
    let (mut ti, mut pi, mut star_pi, mut star_ti) = (0, 0, None, 0);
    while ti < t.len() {
        if pi < toks.len() {
            match toks[pi] {
                Tok::AnySeq => {
                    star_pi = Some(pi);
                    star_ti = ti;
                    pi += 1;
                    continue;
                }
                Tok::AnyOne => {
                    ti += 1;
                    pi += 1;
                    continue;
                }
                Tok::Lit(c) if c == t[ti] => {
                    ti += 1;
                    pi += 1;
                    continue;
                }
                _ => {}
            }
        }
        if let Some(sp) = star_pi {
            star_ti += 1;
            ti = star_ti;
            pi = sp + 1;
        } else {
            return false;
        }
    }
    while pi < toks.len() && matches!(toks[pi], Tok::AnySeq) {
        pi += 1;
    }
    pi == toks.len()
}

fn eval_like_mode(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
    ci: bool,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_bool_rows(a, c, p, |r| {
        let (s, pat) = (
            row_str(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?,
            row_str(&a[1], r).ok_or(EvalErrorCode::TypeMismatch)?,
        );
        let esc = if a.len() == 3 {
            row_str(&a[2], r)
                .ok_or(EvalErrorCode::TypeMismatch)?
                .chars()
                .next()
        } else {
            None
        };
        Ok(match_like(s, pat, esc, ci))
    })
}

pub(super) fn eval_like(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_like_mode(a, c, p, false)
}
pub(super) fn eval_ilike(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    eval_like_mode(a, c, p, true)
}

/// SQL `SIMILAR TO` full-string Thompson NFA matcher supporting `%`, `_`, `|`, `*`, `+`, `?`,
/// grouping `(...)`, character classes `[...]`, and optional `ESCAPE`.
#[must_use]
pub fn match_similar_to(text: &str, pattern: &str, escape: Option<char>) -> bool {
    let (chars, pat): (Vec<char>, Vec<char>) = (text.chars().collect(), pattern.chars().collect());
    build_nfa(&pat, escape).is_ok_and(|nfa| run_nfa(&nfa, &chars))
}

#[derive(Clone)]
enum StepKind {
    Match,
    Eps(usize),
    Split(usize, usize),
    Any(usize),
    Lit(char, usize),
    Class {
        negated: bool,
        ranges: Vec<(char, char)>,
        next: usize,
    },
}
struct CleanNfa {
    states: Vec<StepKind>,
    start: usize,
}

fn build_nfa(pat: &[char], esc: Option<char>) -> Result<CleanNfa, ()> {
    struct B<'a> {
        pat: &'a [char],
        esc: Option<char>,
        pos: usize,
        st: Vec<StepKind>,
    }
    impl B<'_> {
        fn add(&mut self, k: StepKind) -> Result<usize, ()> {
            if self.st.len() >= 2048 {
                return Err(());
            }
            let id = self.st.len();
            self.st.push(k);
            Ok(id)
        }
        fn patch(&mut self, ids: &[usize], to: usize) {
            for &id in ids {
                match &mut self.st[id] {
                    StepKind::Eps(n)
                    | StepKind::Any(n)
                    | StepKind::Lit(_, n)
                    | StepKind::Class { next: n, .. }
                        if *n == usize::MAX =>
                    {
                        *n = to
                    }
                    StepKind::Split(a, b) => {
                        if *a == usize::MAX {
                            *a = to;
                        }
                        if *b == usize::MAX {
                            *b = to;
                        }
                    }
                    _ => {}
                }
            }
        }
        fn alt(&mut self, d: usize) -> Result<(usize, Vec<usize>), ()> {
            if d > 32 {
                return Err(());
            }
            let (mut s0, mut e0) = self.seq(d)?;
            while self.pos < self.pat.len() && self.pat[self.pos] == '|' {
                self.pos += 1;
                let (s1, e1) = self.seq(d)?;
                s0 = self.add(StepKind::Split(s0, s1))?;
                e0.extend(e1);
            }
            Ok((s0, e0))
        }
        fn seq(&mut self, d: usize) -> Result<(usize, Vec<usize>), ()> {
            let mut cur: Option<(usize, Vec<usize>)> = None;
            while self.pos < self.pat.len() && !matches!(self.pat[self.pos], '|' | ')') {
                let (s, e) = self.quant(d)?;
                cur = Some(match cur {
                    None => (s, e),
                    Some((cs, ce)) => {
                        self.patch(&ce, s);
                        (cs, e)
                    }
                });
            }
            match cur {
                Some(pair) => Ok(pair),
                None => {
                    let ep = self.add(StepKind::Eps(usize::MAX))?;
                    Ok((ep, vec![ep]))
                }
            }
        }
        fn quant(&mut self, d: usize) -> Result<(usize, Vec<usize>), ()> {
            let (s, e) = self.atom(d)?;
            match self.pat.get(self.pos).copied() {
                Some('*') => {
                    self.pos += 1;
                    let sp = self.add(StepKind::Split(s, usize::MAX))?;
                    self.patch(&e, sp);
                    Ok((sp, vec![sp]))
                }
                Some('+') => {
                    self.pos += 1;
                    let sp = self.add(StepKind::Split(s, usize::MAX))?;
                    self.patch(&e, sp);
                    Ok((s, vec![sp]))
                }
                Some('?') => {
                    self.pos += 1;
                    let sp = self.add(StepKind::Split(s, usize::MAX))?;
                    let mut ex = e;
                    ex.push(sp);
                    Ok((sp, ex))
                }
                _ => Ok((s, e)),
            }
        }
        fn next_class_char(&mut self) -> Result<char, ()> {
            let ch = *self.pat.get(self.pos).ok_or(())?;
            self.pos += 1;
            if self.esc == Some(ch) {
                let lit = *self.pat.get(self.pos).ok_or(())?;
                self.pos += 1;
                Ok(lit)
            } else {
                Ok(ch)
            }
        }
        fn atom(&mut self, d: usize) -> Result<(usize, Vec<usize>), ()> {
            let ch = self.pat[self.pos];
            self.pos += 1;
            if self.esc == Some(ch) && self.pos < self.pat.len() {
                let id = self.add(StepKind::Lit(self.pat[self.pos], usize::MAX))?;
                self.pos += 1;
                return Ok((id, vec![id]));
            }
            match ch {
                '%' => {
                    let any = self.add(StepKind::Any(usize::MAX))?;
                    let sp = self.add(StepKind::Split(any, usize::MAX))?;
                    self.patch(&[any], sp);
                    Ok((sp, vec![sp]))
                }
                '_' => {
                    let id = self.add(StepKind::Any(usize::MAX))?;
                    Ok((id, vec![id]))
                }
                '(' => {
                    let r = self.alt(d + 1)?;
                    if self.pat.get(self.pos) != Some(&')') {
                        return Err(());
                    }
                    self.pos += 1;
                    Ok(r)
                }
                '[' => {
                    let negated = self.pat.get(self.pos) == Some(&'^');
                    if negated {
                        self.pos += 1;
                    }
                    let mut ranges = Vec::new();
                    while self.pos < self.pat.len() && self.pat[self.pos] != ']' {
                        let a = self.next_class_char()?;
                        if self.pos + 1 < self.pat.len()
                            && self.pat[self.pos] == '-'
                            && self.pat[self.pos + 1] != ']'
                        {
                            self.pos += 1;
                            let b = self.next_class_char()?;
                            ranges.push((a, b));
                        } else {
                            ranges.push((a, a));
                        }
                    }
                    if self.pat.get(self.pos) != Some(&']') {
                        return Err(());
                    }
                    self.pos += 1;
                    let id = self.add(StepKind::Class {
                        negated,
                        ranges,
                        next: usize::MAX,
                    })?;
                    Ok((id, vec![id]))
                }
                c => {
                    let id = self.add(StepKind::Lit(c, usize::MAX))?;
                    Ok((id, vec![id]))
                }
            }
        }
    }
    let mut b = B {
        pat,
        esc,
        pos: 0,
        st: Vec::new(),
    };
    let (start, exits) = b.alt(0)?;
    if b.pos != b.pat.len() {
        return Err(());
    }
    let m = b.add(StepKind::Match)?;
    b.patch(&exits, m);
    Ok(CleanNfa {
        states: b.st,
        start,
    })
}

fn run_nfa(nfa: &CleanNfa, chars: &[char]) -> bool {
    let n = nfa.states.len();
    let (mut cur, mut next, mut stack) = (vec![false; n], vec![false; n], Vec::new());
    let add_eps = |st: usize, set: &mut [bool], stack: &mut Vec<usize>| {
        if st < n && !set[st] {
            set[st] = true;
            stack.push(st);
        }
        while let Some(s) = stack.pop() {
            match nfa.states[s] {
                StepKind::Eps(t) if t < n && !set[t] => {
                    set[t] = true;
                    stack.push(t);
                }
                StepKind::Split(a, b) => {
                    for t in [a, b] {
                        if t < n && !set[t] {
                            set[t] = true;
                            stack.push(t);
                        }
                    }
                }
                _ => {}
            }
        }
    };
    add_eps(nfa.start, &mut cur, &mut stack);
    for &ch in chars {
        next.fill(false);
        for (i, &active) in cur.iter().enumerate() {
            if !active {
                continue;
            }
            match &nfa.states[i] {
                StepKind::Any(t) => add_eps(*t, &mut next, &mut stack),
                StepKind::Lit(c, t) if *c == ch => add_eps(*t, &mut next, &mut stack),
                StepKind::Class {
                    negated,
                    ranges,
                    next: t,
                } if ranges.iter().any(|&(a, b)| ch >= a && ch <= b) != *negated => {
                    add_eps(*t, &mut next, &mut stack)
                }
                _ => {}
            }
        }
        core::mem::swap(&mut cur, &mut next);
    }
    cur.iter()
        .enumerate()
        .any(|(i, &a)| a && matches!(nfa.states[i], StepKind::Match))
}

pub(super) fn eval_similar_to(
    a: &[ColumnVector<'_>],
    c: &EvalContext<'_>,
    p: &mut ErrorPolicy<'_>,
) -> Result<ColumnVector<'static>, EngineError> {
    let const_pat = match &a[1].data {
        ColumnData::Constant {
            value: crate::model::columnar::ScalarValue::Utf8(s),
            ..
        } => Some(s.as_str()),
        _ => None,
    };
    let const_esc = match a.get(2).map(|col| &col.data) {
        None => Some(None),
        Some(ColumnData::Constant {
            value: crate::model::columnar::ScalarValue::Utf8(s),
            ..
        }) => Some(s.chars().next()),
        _ => None,
    };
    if let (Some(pat), Some(esc)) = (const_pat, const_esc) {
        let pat_chars: Vec<char> = pat.chars().collect();
        let compiled = build_nfa(&pat_chars, esc).ok();
        return eval_bool_rows(a, c, p, |r| {
            let s = row_str(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?;
            Ok(compiled.as_ref().is_some_and(|nfa| {
                let chars: Vec<char> = s.chars().collect();
                run_nfa(nfa, &chars)
            }))
        });
    }
    eval_bool_rows(a, c, p, |r| {
        let (s, pat) = (
            row_str(&a[0], r).ok_or(EvalErrorCode::TypeMismatch)?,
            row_str(&a[1], r).ok_or(EvalErrorCode::TypeMismatch)?,
        );
        let esc = if a.len() == 3 {
            row_str(&a[2], r)
                .ok_or(EvalErrorCode::TypeMismatch)?
                .chars()
                .next()
        } else {
            None
        };
        Ok(match_similar_to(s, pat, esc))
    })
}
