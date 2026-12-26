//! Unified CLI error representation, exit-code classification, color policy,
//! and line-numbered caret source snippets.

#![forbid(unsafe_code)]

use std::env;
use std::fmt::Write as _;
use std::io::{self, IsTerminal, Write};

use stury::formats::detect::SniffResult;
use stury::model::format::FormatId;
use stury::model::offset_to_line_col;

use super::args::ColorMode;

pub(crate) const EXIT_OK: u8 = 0;
pub(crate) const EXIT_FALSE_OR_DIRTY: u8 = 1;
pub(crate) const EXIT_USAGE: u8 = 2;
pub(crate) const EXIT_COMPILE: u8 = 3;
pub(crate) const EXIT_NO_OUTPUT: u8 = 4;
pub(crate) const EXIT_RUNTIME: u8 = 5;
pub(crate) const EXIT_SIGINT: u8 = 130;

const TAB_SPACES: &str = "    ";

#[derive(Debug, Clone)]
pub(crate) struct CliError {
    pub(crate) exit_code: u8,
    pub(crate) message: String,
    pub(crate) snippet: Option<String>,
    pub(crate) hint: Option<String>,
}

impl CliError {
    pub(crate) fn usage(msg: impl Into<String>) -> Self {
        Self {
            exit_code: EXIT_USAGE,
            message: msg.into(),
            snippet: None,
            hint: None,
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
            hint: None,
        }
    }
    pub(crate) fn runtime(msg: impl Into<String>) -> Self {
        Self {
            exit_code: EXIT_RUNTIME,
            message: msg.into(),
            snippet: None,
            hint: None,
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
        Self::parse_with_snippet_at_line(msg, src, off, 1)
    }
    pub(crate) fn parse_with_snippet_at_line(
        msg: impl Into<String>,
        src: &[u8],
        off: usize,
        base_line: usize,
    ) -> Self {
        Self {
            exit_code: EXIT_RUNTIME,
            message: msg.into(),
            snippet: format_snippet_with_line(src, off, 120, base_line),
            hint: None,
        }
    }
    pub(crate) fn with_code(exit_code: u8, msg: impl Into<String>) -> Self {
        Self {
            exit_code,
            message: msg.into(),
            snippet: None,
            hint: None,
        }
    }
    pub(crate) fn with_hint(mut self, hint: impl Into<String>) -> Self {
        let h = hint.into();
        if !h.is_empty() {
            self.hint = Some(h);
        }
        self
    }
}

/// Maps a zero-based byte offset in `src` to a 1-based UTF-8 `(line, col)` pair.
#[inline]
pub(crate) fn line_col(src: &[u8], offset: usize) -> (usize, usize) {
    offset_to_line_col(src, offset)
}

/// Unified color precedence:
/// `-C`/`-M`/`--color` > `NO_COLOR` > `CLICOLOR_FORCE` > `CLICOLOR` > `is_terminal()`.
pub(crate) fn should_color_stream(mode: ColorMode, is_tty: bool) -> bool {
    match mode {
        ColorMode::Always => true,
        ColorMode::Never => false,
        ColorMode::Auto => {
            if env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty()) {
                return false;
            }
            if env::var_os("CLICOLOR_FORCE").is_some_and(|v| !v.is_empty() && v != "0") {
                return true;
            }
            if env::var_os("CLICOLOR").is_some_and(|v| v == "0") {
                return false;
            }
            is_tty
        }
    }
}

#[inline]
pub(crate) fn should_color_stderr(mode: ColorMode) -> bool {
    should_color_stream(mode, io::stderr().is_terminal())
}

#[inline]
pub(crate) fn should_color_stdout(mode: ColorMode) -> bool {
    should_color_stream(mode, io::stdout().is_terminal())
}

pub(crate) fn print_error(err: &CliError, mode: ColorMode) {
    let mut se = io::stderr().lock();
    let color = should_color_stderr(mode);
    if !err.message.is_empty() {
        let _ = writeln!(se, "{}", err.message);
    }
    if let Some(snip) = &err.snippet {
        if color && let Some((l1, l2)) = snip.split_once('\n') {
            let _ = writeln!(se, "{l1}\n\x1b[1;31m{}\x1b[0m", l2.trim_end_matches('\n'));
        } else {
            let _ = write!(se, "{snip}");
        }
    }
    if let Some(hint) = &err.hint {
        if color {
            let _ = writeln!(se, "\x1b[36mhint:\x1b[0m {hint}");
        } else {
            let _ = writeln!(se, "hint: {hint}");
        }
    }
}

pub(crate) fn format_parse_error(
    file: &str,
    src: &[u8],
    offset: usize,
    msg: &str,
    hint: Option<String>,
) -> CliError {
    let (l, c) = line_col(src, offset);
    let err = CliError::parse_with_snippet(format!("stury: {file}:{l}:{c}: {msg}"), src, offset);
    match hint {
        Some(h) => err.with_hint(h),
        None => err,
    }
}

/// Suggests an explicit `--from` flag when auto-detection failed on JSONC/JSON5 features or
/// ambiguous inputs.
pub(crate) fn auto_detect_hint(
    sniff: Option<&SniffResult>,
    explicit_from: Option<FormatId>,
    raw: &[u8],
    fmt: FormatId,
) -> Option<String> {
    if explicit_from.is_some() {
        return None;
    }
    if fmt == FormatId::Json {
        let head = &raw[..raw.len().min(64 * 1024)];
        if head.windows(2).any(|w| w == b"//" || w == b"/*") {
            return Some("input contains comments; try --from jsonc or --from json5".to_owned());
        }
        let mut i = 0;
        while i + 1 < head.len() {
            if head[i] == b',' {
                let mut j = i + 1;
                while j < head.len() && head[j].is_ascii_whitespace() {
                    j += 1;
                }
                if matches!(head.get(j), Some(b'}' | b']')) {
                    return Some(
                        "input appears to contain trailing commas; try --from jsonc or --from json5"
                            .to_owned(),
                    );
                }
            }
            i += 1;
        }
    }
    if let Some(s) = sniff
        && s.ambiguous
        && !s.alternatives.is_empty()
    {
        let alts: Vec<&str> = s.alternatives.iter().map(|(f, _)| f.name()).collect();
        return Some(format!(
            "format detection was ambiguous (detected '{}', alternatives: {}); pass --from FORMAT to disambiguate",
            fmt.name(),
            alts.join(", ")
        ));
    }
    None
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
    format_snippet_with_line(src, at, max_cols, 1)
}

pub(crate) fn format_snippet_with_line(
    src: &[u8],
    at: usize,
    max_cols: usize,
    base_line: usize,
) -> Option<String> {
    if src.is_empty() {
        return None;
    }
    let cap = max_cols.clamp(16, 4096);
    let lim = cap * 4 + 32;
    let mut pos = at.min(src.len());
    if pos == src.len() && pos > 0 && src[pos - 1] == b'\n' {
        pos -= 1 + usize::from(pos > 1 && src[pos - 2] == b'\r');
    }
    let line_no = offset_to_line_col(src, pos)
        .0
        .saturating_add(base_line.saturating_sub(1));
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
    let num_str = line_no.to_string();
    let gw = num_str.len().max(2);
    let mut out = String::with_capacity(cap + caret + gw * 2 + 24);
    let _ = write!(out, " {num_str:>gw$} | ");
    if hl {
        out.push_str("...");
    }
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
    let _ = write!(out, "\n {:>gw$} | ", "");
    for _ in 0..caret {
        out.push(' ');
    }
    out.push_str("^\n");
    Some(out)
}

fn decode_for_diff(bytes: &[u8]) -> std::borrow::Cow<'_, str> {
    if let Some((rest, le)) = bytes
        .strip_prefix(b"\xFF\xFE\x00\x00")
        .map(|r| (r, true))
        .or_else(|| bytes.strip_prefix(b"\x00\x00\xFE\xFF").map(|r| (r, false)))
    {
        return std::borrow::Cow::Owned(
            rest.as_chunks::<4>()
                .0
                .iter()
                .map(|&w| {
                    char::from_u32(if le {
                        u32::from_le_bytes(w)
                    } else {
                        u32::from_be_bytes(w)
                    })
                    .unwrap_or(char::REPLACEMENT_CHARACTER)
                })
                .collect(),
        );
    }
    if let Some((rest, le)) = bytes
        .strip_prefix(b"\xFF\xFE")
        .map(|r| (r, true))
        .or_else(|| bytes.strip_prefix(b"\xFE\xFF").map(|r| (r, false)))
    {
        let units = rest.as_chunks::<2>().0.iter().map(|&w| {
            if le {
                u16::from_le_bytes(w)
            } else {
                u16::from_be_bytes(w)
            }
        });
        return std::borrow::Cow::Owned(
            char::decode_utf16(units)
                .map(|r| r.unwrap_or(char::REPLACEMENT_CHARACTER))
                .collect(),
        );
    }
    String::from_utf8_lossy(bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes))
}

/// Renders a compact unified diff between `old` and `new` with 3 lines of context (optional ANSI
/// colors on TTY/`-C`).
pub(crate) fn format_unified_diff(label: &str, old: &[u8], new: &[u8], color: bool) -> String {
    if old == new {
        return String::new();
    }
    let old_s = decode_for_diff(old);
    let new_s = decode_for_diff(new);
    let old_nl = old_s.ends_with('\n');
    let new_nl = new_s.ends_with('\n');
    let a: Vec<&str> = old_s.lines().collect();
    let b: Vec<&str> = new_s.lines().collect();
    let mut out = String::new();
    if color {
        let _ = writeln!(out, "\x1b[1m--- {label}\x1b[0m");
        let _ = writeln!(out, "\x1b[1m+++ {label}\x1b[0m");
    } else {
        let _ = writeln!(out, "--- {label}");
        let _ = writeln!(out, "+++ {label}");
    }
    let mut pre = 0usize;
    while pre < a.len() && pre < b.len() && a[pre] == b[pre] {
        pre += 1;
    }
    let (mut ai_end, mut bi_end) = (a.len(), b.len());
    while ai_end > pre && bi_end > pre && a[ai_end - 1] == b[bi_end - 1] {
        ai_end -= 1;
        bi_end -= 1;
    }
    if pre == ai_end && pre == bi_end && !a.is_empty() {
        // Only trailing newline / line-ending differed: show the affected final line.
        pre = a.len() - 1;
    }
    let ctx_lo = pre.saturating_sub(3);
    let ctx_hi_a = (ai_end + 3).min(a.len());
    let ctx_hi_b = (bi_end + 3).min(b.len());
    let a_cnt = ctx_hi_a.saturating_sub(ctx_lo);
    let b_cnt = ctx_hi_b.saturating_sub(ctx_lo);
    let hdr = format!(
        "@@ -{},{} +{},{} @@",
        if a_cnt == 0 { 0 } else { ctx_lo + 1 },
        a_cnt,
        if b_cnt == 0 { 0 } else { ctx_lo + 1 },
        b_cnt
    );
    if color {
        let _ = writeln!(out, "\x1b[36m{hdr}\x1b[0m");
    } else {
        let _ = writeln!(out, "{hdr}");
    }
    for line in &a[ctx_lo..pre] {
        let _ = writeln!(out, " {line}");
    }
    for line in &a[pre..ai_end] {
        if color {
            let _ = writeln!(out, "\x1b[31m-{line}\x1b[0m");
        } else {
            let _ = writeln!(out, "-{line}");
        }
    }
    if !a.is_empty() && ai_end == a.len() && !old_nl && (pre < ai_end || old_nl != new_nl) {
        let _ = writeln!(out, "\\ No newline at end of file");
    }
    for line in &b[pre..bi_end] {
        if color {
            let _ = writeln!(out, "\x1b[32m+{line}\x1b[0m");
        } else {
            let _ = writeln!(out, "+{line}");
        }
    }
    if !b.is_empty() && bi_end == b.len() && !new_nl && (pre < bi_end || old_nl != new_nl) {
        let _ = writeln!(out, "\\ No newline at end of file");
    }
    for line in &a[ai_end..ctx_hi_a] {
        let _ = writeln!(out, " {line}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unified_diff_trailing_newline_and_utf16() {
        let d = format_unified_diff("a.json", b"{\"a\":1}", b"{\"a\":1}\n", false);
        assert!(d.contains("-{\"a\":1}\n"), "{d}");
        assert!(d.contains("\\ No newline at end of file\n"), "{d}");
        assert!(d.contains("+{\"a\":1}\n"), "{d}");

        let mut u16_old = vec![0xFFu8, 0xFE];
        for cu in "{\"a\":1}\n".encode_utf16() {
            u16_old.extend_from_slice(&cu.to_le_bytes());
        }
        let mut u16_new = vec![0xFFu8, 0xFE];
        for cu in "{\"a\":2}\n".encode_utf16() {
            u16_new.extend_from_slice(&cu.to_le_bytes());
        }
        let du = format_unified_diff("u16.json", &u16_old, &u16_new, false);
        assert!(
            du.contains("-{\"a\":1}") && du.contains("+{\"a\":2}"),
            "{du}"
        );
    }
}
