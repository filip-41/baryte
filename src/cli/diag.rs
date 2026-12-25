//! Unified CLI error representation, exit-code classification, and 2-line caret/tilde source
//! snippet formatting.

use std::env;
use std::io::{self, IsTerminal, Write};

pub(crate) const EXIT_OK: u8 = 0;
pub(crate) const EXIT_FALSE_OR_DIRTY: u8 = 1;
pub(crate) const EXIT_USAGE: u8 = 2;
pub(crate) const EXIT_COMPILE: u8 = 3;
pub(crate) const EXIT_NO_OUTPUT: u8 = 4;
pub(crate) const EXIT_RUNTIME: u8 = 5;

const SNIPPET_TAB_SPACES: &str = "    ";
const SNIPPET_TAB_WIDTH: usize = SNIPPET_TAB_SPACES.len();

#[derive(Debug, Clone)]
pub(crate) struct CliError {
    pub(crate) exit_code: u8,
    pub(crate) message: String,
    pub(crate) snippet: Option<String>,
}

impl CliError {
    pub(crate) fn usage(msg: impl Into<String>) -> Self {
        Self {
            exit_code: EXIT_USAGE,
            message: msg.into(),
            snippet: None,
        }
    }

    pub(crate) fn compile(
        msg: impl Into<String>,
        src: Option<&str>,
        offset: Option<usize>,
    ) -> Self {
        let snippet = src
            .zip(offset)
            .and_then(|(s, off)| format_snippet(s.as_bytes(), off, None, 120));
        Self {
            exit_code: EXIT_COMPILE,
            message: msg.into(),
            snippet,
        }
    }

    pub(crate) fn runtime(msg: impl Into<String>) -> Self {
        Self {
            exit_code: EXIT_RUNTIME,
            message: msg.into(),
            snippet: None,
        }
    }

    pub(crate) fn parse_with_snippet(msg: impl Into<String>, src: &[u8], offset: usize) -> Self {
        Self {
            exit_code: EXIT_RUNTIME,
            message: msg.into(),
            snippet: format_snippet(src, offset, None, 120),
        }
    }

    #[cfg(feature = "lang-jq")]
    pub(crate) fn with_code(exit_code: u8, msg: impl Into<String>) -> Self {
        Self {
            exit_code,
            message: msg.into(),
            snippet: None,
        }
    }
}

/// Computes 1-based `(line, col)` for a byte offset inside `src`.
pub(crate) fn line_col(src: &[u8], offset: usize) -> (usize, usize) {
    let end = offset.min(src.len());
    let mut line = 1usize;
    let mut col = 1usize;
    for &b in &src[..end] {
        if b == b'\n' {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    (line, col)
}

/// Prints a formatted diagnostic (and optional 2-line source caret snippet) to stderr.
pub(crate) fn print_error(err: &CliError) {
    let mut stderr = io::stderr().lock();
    if !err.message.is_empty() {
        let _ = writeln!(stderr, "{}", err.message);
    }
    if let Some(snip) = &err.snippet {
        let use_color =
            io::stderr().is_terminal() && env::var_os("NO_COLOR").is_none_or(|v| v.is_empty());
        if use_color && let Some((line1, line2)) = snip.split_once('\n') {
            let _ = writeln!(stderr, "{line1}");
            let _ = write!(stderr, "\x1b[1;31m{line2}\x1b[0m");
            if !line2.ends_with('\n') {
                let _ = writeln!(stderr);
            }
        } else {
            let _ = write!(stderr, "{snip}");
        }
    }
}

#[inline]
const fn is_utf8_cont(b: u8) -> bool {
    (b & 0xC0) == 0x80
}

#[inline]
const fn utf8_lead_width(b: u8) -> usize {
    if b < 0x80 {
        1
    } else if b < 0xE0 {
        2
    } else if b < 0xF0 {
        3
    } else {
        4
    }
}

fn trim_trailing_partial_utf8(src: &[u8], lo: usize, hi: usize) -> usize {
    let mut k = hi;
    let mut back = 0usize;
    while k > lo && back < 3 {
        k -= 1;
        back += 1;
        let b = src[k];
        if !is_utf8_cont(b) {
            let need = if (0xC2..=0xF4).contains(&b) {
                utf8_lead_width(b)
            } else {
                0
            };
            if need > 0 && k + need > hi {
                return k;
            }
            break;
        }
    }
    hi
}

/// Formats a bounded two-line source snippet with a column-aligned `^` caret (and optional `~`
/// span underline) pointing at byte offset `at` in `src`.
pub(crate) fn format_snippet(
    src: &[u8],
    at: usize,
    end_at: Option<usize>,
    max_cols: usize,
) -> Option<String> {
    if src.is_empty() {
        return None;
    }
    let cap_cols = if max_cols > 0 {
        max_cols.clamp(16, 4096)
    } else {
        120
    };
    let scan_limit = cap_cols * 4 + 32;

    let mut pos = at.min(src.len());
    if pos == src.len() && pos > 0 && src[pos - 1] == b'\n' {
        pos -= 1;
        if pos > 0 && src[pos - 1] == b'\r' {
            pos -= 1;
        }
    }

    let mut scan_lo = pos;
    while scan_lo > 0 && src[scan_lo - 1] != b'\n' && pos - scan_lo < scan_limit {
        scan_lo -= 1;
    }
    let left_cut = scan_lo > 0 && src[scan_lo - 1] != b'\n';
    if left_cut {
        let mut skipped = 0usize;
        while skipped < 3 && scan_lo < pos && is_utf8_cont(src[scan_lo]) {
            scan_lo += 1;
            skipped += 1;
        }
    }

    let mut scan_hi = pos;
    while scan_hi < src.len() && src[scan_hi] != b'\n' && scan_hi - pos < scan_limit {
        scan_hi += 1;
    }
    let right_cut = scan_hi < src.len() && src[scan_hi] != b'\n';
    if right_cut {
        scan_hi = trim_trailing_partial_utf8(src, scan_lo, scan_hi);
    }
    if !right_cut
        && scan_hi > scan_lo
        && scan_hi < src.len()
        && src[scan_hi] == b'\n'
        && src[scan_hi - 1] == b'\r'
    {
        scan_hi -= 1;
    }
    if pos > scan_hi {
        pos = scan_hi;
    }
    while pos > scan_lo && pos < scan_hi && is_utf8_cont(src[pos]) {
        pos -= 1;
    }

    let line = &src[scan_lo..scan_hi];
    let line_str = core::str::from_utf8(line).ok()?;

    let rel_pos = pos - scan_lo;
    let has_span = end_at.is_some_and(|e| e > at);
    let end_rel = if let Some(ea) = end_at.filter(|&e| e > at) {
        let mut ep = ea.min(scan_hi).max(pos);
        while ep > pos && ep < scan_hi && is_utf8_cont(src[ep]) {
            ep += 1;
        }
        ep - scan_lo
    } else {
        rel_pos
    };

    let (mut ctrl_cnt, mut char_cnt, mut pre_cols, mut end_cols, mut total_cols) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut i = 0usize;
    while i < line.len() {
        let b = line[i];
        if b == 0 {
            return None;
        }
        let (step, w) = if b < 0x80 {
            if b == b'\t' {
                (1, SNIPPET_TAB_WIDTH)
            } else {
                if b < 0x20 || b == 0x7f {
                    ctrl_cnt += 1;
                }
                (1, 1)
            }
        } else {
            (utf8_lead_width(b).min(line.len() - i), 1)
        };
        if i < rel_pos {
            pre_cols += w;
        }
        if i < end_rel {
            end_cols += w;
        }
        total_cols += w;
        char_cnt += 1;
        i += step;
    }
    if ctrl_cnt >= 2 && ctrl_cnt * 4 >= char_cnt {
        return None;
    }

    let (has_left, has_right, win_lo, win_hi) = if !left_cut && !right_cut && total_cols <= cap_cols
    {
        (false, false, 0, total_cols)
    } else if !left_cut && pre_cols <= cap_cols - 4 {
        (false, true, 0, total_cols.min(cap_cols - 3))
    } else if !right_cut && total_cols.saturating_sub(pre_cols) <= cap_cols - 4 {
        (
            true,
            false,
            total_cols.saturating_sub(cap_cols - 3),
            total_cols,
        )
    } else {
        let avail = cap_cols.saturating_sub(6).max(4);
        let mut lo = pre_cols.saturating_sub(avail / 2);
        let hi = total_cols.min(lo + avail);
        if hi - lo < avail && lo > 0 {
            lo = hi.saturating_sub(avail);
        }
        (true, true, lo, hi)
    };

    let caret_col =
        if has_left { 3 } else { 0 } + pre_cols.saturating_sub(win_lo).min(win_hi - win_lo);
    let tildes = if has_span && end_cols > pre_cols {
        let caret_end =
            if has_left { 3 } else { 0 } + end_cols.saturating_sub(win_lo).min(win_hi - win_lo);
        caret_end.saturating_sub(caret_col + 1)
    } else {
        0
    };

    let mut out = String::with_capacity(cap_cols + caret_col + tildes + 16);
    out.push_str("  ");
    if has_left {
        out.push_str("...");
    }

    let mut col = 0usize;
    for ch in line_str.chars() {
        if ch == '\t' {
            let lo_k = win_lo.saturating_sub(col);
            let hi_k = win_hi.saturating_sub(col).min(SNIPPET_TAB_WIDTH);
            if hi_k > lo_k {
                out.push_str(&SNIPPET_TAB_SPACES[..hi_k - lo_k]);
            }
            col += SNIPPET_TAB_WIDTH;
        } else {
            if col >= win_lo && col < win_hi {
                let b = ch as u32;
                if b < 0x20 || b == 0x7f {
                    out.push('?');
                } else {
                    out.push(ch);
                }
            }
            col += 1;
        }
    }
    if has_right {
        out.push_str("...");
    }
    out.push_str("\n  ");
    for _ in 0..caret_col {
        out.push(' ');
    }
    out.push('^');
    for _ in 0..tildes {
        out.push('~');
    }
    out.push('\n');
    Some(out)
}
