//! Unified CLI error representation, exit-code classification, and 2-line caret source snippets.

#![forbid(unsafe_code)]

use std::env;
use std::io::{self, IsTerminal, Write};

pub(crate) const EXIT_OK: u8 = 0;
pub(crate) const EXIT_FALSE_OR_DIRTY: u8 = 1;
pub(crate) const EXIT_USAGE: u8 = 2;
pub(crate) const EXIT_COMPILE: u8 = 3;
pub(crate) const EXIT_NO_OUTPUT: u8 = 4;
pub(crate) const EXIT_RUNTIME: u8 = 5;

const TAB_SPACES: &str = "    ";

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
    pub(crate) fn compile(msg: impl Into<String>, src: Option<&str>, off: Option<usize>) -> Self {
        let snippet = src
            .zip(off)
            .and_then(|(s, o)| format_snippet(s.as_bytes(), o, 120));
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
    pub(crate) fn rt(e: impl std::fmt::Display) -> Self {
        Self::runtime(format!("stury: {e}"))
    }
    pub(crate) fn rt_at(ctx: &str, e: impl std::fmt::Display) -> Self {
        Self::runtime(format!("stury: {ctx}: {e}"))
    }
    pub(crate) fn use_err(e: impl std::fmt::Display) -> Self {
        Self::usage(format!("stury: {e}"))
    }
    pub(crate) fn parse_with_snippet(msg: impl Into<String>, src: &[u8], off: usize) -> Self {
        Self {
            exit_code: EXIT_RUNTIME,
            message: msg.into(),
            snippet: format_snippet(src, off, 120),
        }
    }
    pub(crate) fn with_code(exit_code: u8, msg: impl Into<String>) -> Self {
        Self {
            exit_code,
            message: msg.into(),
            snippet: None,
        }
    }
}

pub(crate) fn line_col(src: &[u8], offset: usize) -> (usize, usize) {
    let (mut line, mut col) = (1usize, 1usize);
    for &b in &src[..offset.min(src.len())] {
        if b == b'\n' {
            (line, col) = (line + 1, 1);
        } else {
            col += 1;
        }
    }
    (line, col)
}

pub(crate) fn print_error(err: &CliError) {
    let mut se = io::stderr().lock();
    if !err.message.is_empty() {
        let _ = writeln!(se, "{}", err.message);
    }
    if let Some(snip) = &err.snippet {
        let color =
            io::stderr().is_terminal() && env::var_os("NO_COLOR").is_none_or(|v| v.is_empty());
        if color && let Some((l1, l2)) = snip.split_once('\n') {
            let _ = writeln!(se, "{l1}\n\x1b[1;31m{}\x1b[0m", l2.trim_end_matches('\n'));
        } else {
            let _ = write!(se, "{snip}");
        }
    }
}

#[inline]
const fn utf8_w(b: u8) -> usize {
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

pub(crate) fn format_snippet(src: &[u8], at: usize, max_cols: usize) -> Option<String> {
    if src.is_empty() {
        return None;
    }
    let cap = max_cols.clamp(16, 4096);
    let lim = cap * 4 + 32;
    let mut pos = at.min(src.len());
    if pos == src.len() && pos > 0 && src[pos - 1] == b'\n' {
        pos -= 1 + usize::from(pos > 1 && src[pos - 2] == b'\r');
    }
    let mut lo = pos;
    while lo > 0 && src[lo - 1] != b'\n' && pos - lo < lim {
        lo -= 1;
    }
    let left_cut = lo > 0 && src[lo - 1] != b'\n';
    if left_cut {
        let mut sk = 0;
        while sk < 3 && lo < pos && (src[lo] & 0xC0) == 0x80 {
            (lo, sk) = (lo + 1, sk + 1);
        }
    }
    let mut hi = pos;
    while hi < src.len() && src[hi] != b'\n' && hi - pos < lim {
        hi += 1;
    }
    let right_cut = hi < src.len() && src[hi] != b'\n';
    if right_cut {
        let mut k = hi;
        for _ in 0..3 {
            if k <= lo {
                break;
            }
            k -= 1;
            let b = src[k];
            if (b & 0xC0) != 0x80 {
                if (0xC2..=0xF4).contains(&b) && k + utf8_w(b) > hi {
                    hi = k;
                }
                break;
            }
        }
    } else if hi > lo && hi < src.len() && src[hi] == b'\n' && src[hi - 1] == b'\r' {
        hi -= 1;
    }
    pos = pos.min(hi);
    while pos > lo && pos < hi && (src[pos] & 0xC0) == 0x80 {
        pos -= 1;
    }
    let line = &src[lo..hi];
    let s = core::str::from_utf8(line).ok()?;
    let rel = pos - lo;
    let (mut ctrl, mut chars, mut pre, mut total, mut i) = (0usize, 0usize, 0usize, 0usize, 0usize);
    while i < line.len() {
        let b = line[i];
        if b == 0 {
            return None;
        }
        let (step, w) = if b == b'\t' {
            (1, 4)
        } else if b < 0x80 {
            ctrl += usize::from(b < 0x20 || b == 0x7f);
            (1, 1)
        } else {
            (utf8_w(b).min(line.len() - i), 1)
        };
        if i < rel {
            pre += w;
        }
        (total, chars, i) = (total + w, chars + 1, i + step);
    }
    if ctrl >= 2 && ctrl * 4 >= chars {
        return None;
    }
    let (hl, hr, wlo, whi) = if !left_cut && !right_cut && total <= cap {
        (false, false, 0, total)
    } else if !left_cut && pre <= cap - 4 {
        (false, true, 0, total.min(cap - 3))
    } else if !right_cut && total.saturating_sub(pre) <= cap - 4 {
        (true, false, total.saturating_sub(cap - 3), total)
    } else {
        let av = cap.saturating_sub(6).max(4);
        let mut wl = pre.saturating_sub(av / 2);
        let wh = total.min(wl + av);
        if wh - wl < av {
            wl = wh.saturating_sub(av);
        }
        (true, true, wl, wh)
    };
    let caret = if hl { 3 } else { 0 } + pre.saturating_sub(wlo).min(whi - wlo);
    let mut out = String::with_capacity(cap + caret + 16);
    out.push_str(if hl { "  ..." } else { "  " });
    let mut col = 0usize;
    for ch in s.chars() {
        if ch == '\t' {
            let (a, b) = (wlo.saturating_sub(col), whi.saturating_sub(col).min(4));
            if b > a {
                out.push_str(&TAB_SPACES[..b - a]);
            }
            col += 4;
        } else {
            if col >= wlo && col < whi {
                out.push(if (ch as u32) < 0x20 || ch as u32 == 0x7f {
                    '?'
                } else {
                    ch
                });
            }
            col += 1;
        }
    }
    if hr {
        out.push_str("...");
    }
    out.push_str("\n  ");
    for _ in 0..caret {
        out.push(' ');
    }
    out.push_str("^\n");
    Some(out)
}
