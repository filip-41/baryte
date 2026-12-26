//! Thin query-language compilers lowering RFC 9535 JSONPath, W3C XPath 1.0, and static CSS
//! Selectors Level 4 onto the shared dialect-neutral [`crate::ir::nav::NavPlan`].
//!
//! Strictly pure compilation (`no_std + alloc`, zero engine/format/host dependencies).

#![forbid(unsafe_code)]

#[cfg(feature = "query-nav")]
pub mod css;
#[cfg(feature = "query-core")]
pub mod jq;
#[cfg(feature = "query-nav")]
pub mod jsonpath;
#[cfg(feature = "query-peg")]
pub mod peg;
#[cfg(feature = "query-core")]
pub mod sq;
#[cfg(feature = "query-core")]
pub mod sql;
#[cfg(feature = "query-nav")]
pub mod xpath;

use alloc::string::String;
use core::fmt;

/// Explicit module source loader shared by `jq` and `sq` compilers (zero ambient `std::fs`).
pub trait ModuleLoader: Send + Sync {
    /// Reads the UTF-8 contents of a module or data file at `path`, returning `None` if not found.
    fn load(&self, path: &str) -> Option<String>;
}

/// Validates a relative module import path, rejecting empty paths, empty components (`//` or
/// trailing `/`), backslashes, absolute paths, Windows drive prefixes, home-directory (`~`)
/// prefixes (including after any leading `./` segments), NUL bytes, and `..` traversals.
#[cfg(feature = "query-core")]
pub(crate) fn validate_module_rel_path(path: &str) -> Result<(), String> {
    if path.is_empty() {
        return Err(String::from("module path must not be empty"));
    }
    if path.contains('\0') {
        return Err(alloc::format!(
            "Modules must not contain NUL bytes ({path})"
        ));
    }
    if path.contains('\\') {
        return Err(alloc::format!(
            "Modules must be named by relative paths using '/', not '\\' ({path})"
        ));
    }
    let mut stripped = path;
    while let Some(rest) = stripped.strip_prefix("./") {
        stripped = rest;
    }
    if stripped.is_empty()
        || stripped == "."
        || stripped.starts_with(['/', '~'])
        || stripped.as_bytes().get(1) == Some(&b':')
    {
        return Err(alloc::format!(
            "Modules must be named by relative paths ({path})"
        ));
    }
    for part in stripped.split('/') {
        if part == ".." {
            return Err(alloc::format!(
                "Relative paths to modules may not traverse to parent directories ({path})"
            ));
        }
        if part.is_empty() {
            return Err(alloc::format!(
                "Modules must be named by relative paths ({path})"
            ));
        }
    }
    Ok(())
}

/// Default maximum expression/nesting depth enforced by query compilers.
pub const DEFAULT_MAX_QUERY_DEPTH: usize = 128;

/// Category of a query compilation error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CompileErrorKind {
    /// Lexical or grammatical syntax error.
    Syntax,
    /// Static semantic / type error (e.g. non-singular JSONPath query in comparison, bad arity).
    Semantic,
    /// Expression exceeded maximum allowed nesting depth.
    Depth,
}

/// Error returned when compiling a JSONPath, XPath 1.0, or CSS4 query string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompileError {
    /// Zero-based byte offset in the source query string where the error occurred.
    pub offset: usize,
    /// Classification of the compilation failure.
    pub kind: CompileErrorKind,
    /// Static human-readable diagnostic message.
    pub message: &'static str,
}

impl CompileError {
    /// Constructs a new [`CompileError`].
    #[inline]
    #[must_use]
    pub const fn new(offset: usize, kind: CompileErrorKind, message: &'static str) -> Self {
        Self {
            offset,
            kind,
            message,
        }
    }
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = match self.kind {
            CompileErrorKind::Syntax => "syntax",
            CompileErrorKind::Semantic => "semantic",
            CompileErrorKind::Depth => "depth",
        };
        write!(f, "{kind} error at byte {}: {}", self.offset, self.message)
    }
}

/// Returns the closest candidate to `needle` within a small edit distance (Damerau–Levenshtein
/// with ASCII case-insensitive comparison), or `None` if no candidate is sufficiently close.
///
/// Pure `no_std`, zero heap allocation.
#[doc(hidden)]
#[must_use]
pub fn did_you_mean<'a>(
    needle: &str,
    candidates: impl IntoIterator<Item = &'a str>,
) -> Option<&'a str> {
    if needle.is_empty() || needle.len() > 64 {
        return None;
    }
    let max_dist = match needle.len() {
        1 => 0,
        2 => 1,
        _ => 2,
    };
    let mut best: Option<(&'a str, usize, usize)> = None;
    for cand in candidates {
        if cand.is_empty() || cand.len() > 64 || cand == needle {
            continue;
        }
        if cand.len().abs_diff(needle.len()) > max_dist {
            continue;
        }
        let d = osa_distance(needle, cand, true);
        if d <= max_dist {
            let cs = osa_distance(needle, cand, false);
            if best.is_none_or(|(_, bd, bcs)| d < bd || (d == bd && cs < bcs)) {
                best = Some((cand, d, cs));
            }
        }
    }
    best.map(|(c, _, _)| c)
}

fn osa_distance(a: &str, b: &str, ascii_ci: bool) -> usize {
    let (ab, bb) = (a.as_bytes(), b.as_bytes());
    let (m, n) = (ab.len(), bb.len());
    let norm = |c: u8| if ascii_ci { c.to_ascii_lowercase() } else { c };
    let mut prev2 = [0u8; 65];
    let mut prev = [0u8; 65];
    let mut cur = [0u8; 65];
    for (j, slot) in prev.iter_mut().enumerate().take(n + 1) {
        *slot = j as u8;
    }
    for i in 1..=m {
        cur[0] = i as u8;
        let ai = norm(ab[i - 1]);
        for j in 1..=n {
            let bj = norm(bb[j - 1]);
            let cost = u8::from(ai != bj);
            let mut v = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
            if i > 1 && j > 1 && ai == norm(bb[j - 2]) && norm(ab[i - 2]) == bj {
                v = v.min(prev2[j - 2] + 1);
            }
            cur[j] = v;
        }
        prev2[..=n].copy_from_slice(&prev[..=n]);
        prev[..=n].copy_from_slice(&cur[..=n]);
    }
    usize::from(prev[n])
}

impl core::error::Error for CompileError {}

/// Returns `true` when `tag` names a data serialization format rather than an embedded query
/// language (`~json`, `~yaml`, `~csv`, etc.).
#[doc(hidden)]
#[must_use]
pub fn is_format_tag(tag: &str) -> bool {
    matches!(
        tag.to_ascii_lowercase().as_str(),
        "json"
            | "jsonc"
            | "json5"
            | "ndjson"
            | "jsonl"
            | "yaml"
            | "yml"
            | "toml"
            | "xml"
            | "html"
            | "csv"
            | "tsv"
            | "cbor"
            | "msgpack"
            | "arrow"
            | "parquet"
            | "ini"
            | "hcl"
            | "dotenv"
            | "properties"
            | "lua"
            | "xlsx"
            | "xlsm"
            | "ods"
    )
}

#[cfg(feature = "query-core")]
pub(crate) struct ScannedEmbed {
    pub lang: String,
    pub target_expr: Option<String>,
    pub target_offset: usize,
    pub explicit_mode: Option<crate::ir::EmbedMode>,
    pub mode: crate::ir::EmbedMode,
    pub raw: bool,
    pub body: String,
    pub next_pos: usize,
}

#[cfg(feature = "query-core")]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum EmbedScanErrKind {
    Syntax,
    FormatTag,
    BadMode,
    Depth,
}

#[cfg(feature = "query-core")]
pub(crate) struct EmbedScanError {
    pub offset: usize,
    pub kind: EmbedScanErrKind,
    pub message: String,
}

/// Scans a `~lang[(expr)][:mode][#...]{...}[#...]` embedded query starting at byte offset `start` (`'~'`).
#[cfg(feature = "query-core")]
pub(crate) fn scan_embed(
    src: &str,
    start: usize,
    max_depth: usize,
) -> Result<ScannedEmbed, EmbedScanError> {
    use crate::ir::EmbedMode;
    let err = |offset, kind, message| EmbedScanError {
        offset,
        kind,
        message,
    };
    let (bytes, n) = (src.as_bytes(), src.len());
    let mut i = start + 1;
    let lstart = i;
    while i < n && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'_' | b'-')) {
        i += 1;
    }
    if i == lstart {
        return Err(err(
            start,
            EmbedScanErrKind::Syntax,
            String::from("expected ~lang{...} embed expression"),
        ));
    }
    let lang = src[lstart..i].to_ascii_lowercase();
    if is_format_tag(&lang) {
        return Err(err(
            start,
            EmbedScanErrKind::FormatTag,
            alloc::format!(
                "~{lang}{{...}} is a data format, not a query language; supported embedded query languages are ~sq, ~jq, ~sql, ~jsonpath, ~xpath, ~css, ~peg"
            ),
        ));
    }
    let (target_expr, target_offset) = if i < n && bytes[i] == b'(' {
        let pstart = i + 1;
        i += 1;
        let mut pdepth = 1usize;
        while i < n && pdepth > 0 {
            match bytes[i] {
                b'(' => {
                    pdepth += 1;
                    if pdepth > max_depth {
                        return Err(err(
                            i,
                            EmbedScanErrKind::Depth,
                            String::from("embedded target expression nesting limit exceeded"),
                        ));
                    }
                    i += 1;
                }
                b')' => {
                    pdepth -= 1;
                    if pdepth == 0 {
                        break;
                    }
                    i += 1;
                }
                b'\'' | b'"' => {
                    let q = bytes[i];
                    i += 1;
                    while i < n {
                        if q == b'\'' && bytes[i] == b'\'' && i + 1 < n && bytes[i + 1] == b'\'' {
                            i += 2;
                        } else if bytes[i] == q {
                            i += 1;
                            break;
                        } else if q == b'"' && bytes[i] == b'\\' && i + 1 < n {
                            i += 2;
                        } else {
                            i += 1;
                        }
                    }
                }
                _ => i += 1,
            }
        }
        if pdepth != 0 {
            return Err(err(
                start,
                EmbedScanErrKind::Syntax,
                alloc::format!("unterminated target expression in ~{lang}(...){{...}}"),
            ));
        }
        let raw_slice = &src[pstart..i];
        let lead_ws = raw_slice.len() - raw_slice.trim_start().len();
        let expr_str = String::from(raw_slice.trim());
        i += 1; // skip ')'
        (Some(expr_str), pstart + lead_ws)
    } else {
        (None, start)
    };
    let explicit_mode = if i < n && bytes[i] == b':' {
        i += 1;
        let mstart = i;
        while i < n && bytes[i].is_ascii_alphabetic() {
            i += 1;
        }
        Some(match src[mstart..i].to_ascii_lowercase().as_str() {
            "scalar" => EmbedMode::Scalar,
            "table" => EmbedMode::Table,
            "text" => EmbedMode::Text,
            other => {
                return Err(err(
                    mstart,
                    EmbedScanErrKind::BadMode,
                    alloc::format!(
                        "unknown embed mode ':{other}'; expected :scalar, :table, or :text"
                    ),
                ));
            }
        })
    } else {
        None
    };
    let mode = explicit_mode.unwrap_or(match lang.as_str() {
        "sql" => EmbedMode::Table,
        "peg" => EmbedMode::Text,
        _ => EmbedMode::Scalar,
    });
    let mut hashes = 0usize;
    while i < n && bytes[i] == b'#' {
        hashes += 1;
        i += 1;
    }
    if i >= n || bytes[i] != b'{' {
        return Err(err(
            start,
            EmbedScanErrKind::Syntax,
            alloc::format!("expected ~{lang}{{...}} or ~{lang}#{{...}}# embed body"),
        ));
    }
    i += 1;
    let bstart = i;
    if hashes > 0 {
        while i < n {
            if bytes[i] == b'}'
                && i + hashes < n
                && bytes[i + 1..i + 1 + hashes].iter().all(|&c| c == b'#')
            {
                return Ok(ScannedEmbed {
                    lang,
                    target_expr,
                    target_offset,
                    explicit_mode,
                    mode,
                    raw: true,
                    body: String::from(&src[bstart..i]),
                    next_pos: i + 1 + hashes,
                });
            }
            i += 1;
        }
        return Err(err(
            start,
            EmbedScanErrKind::Syntax,
            alloc::format!("unterminated raw ~{lang}#{{...}}# embed"),
        ));
    }
    let is_sql = lang == "sql";
    let mut depth = 1usize;
    while i < n && depth > 0 {
        match bytes[i] {
            b'{' => {
                depth += 1;
                if depth > max_depth {
                    return Err(err(
                        i,
                        EmbedScanErrKind::Depth,
                        String::from("embedded query brace nesting limit exceeded"),
                    ));
                }
            }
            b'}' => depth -= 1,
            b'\'' | b'"' => {
                let q = bytes[i];
                i += 1;
                while i < n {
                    if is_sql && bytes[i] == q && i + 1 < n && bytes[i + 1] == q {
                        i += 2;
                    } else if bytes[i] == q {
                        break;
                    } else if !is_sql && bytes[i] == b'\\' && i + 1 < n {
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
            }
            _ => {}
        }
        if depth > 0 && i < n {
            i += 1;
        }
    }
    if depth != 0 {
        return Err(err(
            start,
            EmbedScanErrKind::Syntax,
            alloc::format!("unterminated ~{lang}{{...}} embed"),
        ));
    }
    Ok(ScannedEmbed {
        lang,
        target_expr,
        target_offset,
        explicit_mode,
        mode,
        raw: false,
        body: String::from(&src[bstart..i]),
        next_pos: i + 1,
    })
}

/// Parses an ASCII hexadecimal digit into `0..=15`.
#[inline]
pub(crate) const fn hex_nib(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Parses `n` consecutive hexadecimal ASCII digits starting at `b[i..]`.
#[cfg(any(feature = "query-core", feature = "query-nav", feature = "query-peg"))]
#[inline]
pub(crate) fn read_hex_n(b: &[u8], i: usize, n: usize) -> Option<u32> {
    (0..n).try_fold(0u32, |v, k| {
        Some((v << 4) | u32::from(hex_nib(*b.get(i + k)?)?))
    })
}

/// Decodes a JSON `\uXXXX` escape (and paired `\uXXXX\uYYYY` UTF-16 surrogate pair) starting
/// immediately after `\u`, advancing `*i` past all consumed hex digits.
///
/// When `allow_lone_low` is `true` (jq 1.8.2 semantics), an unpaired low surrogate maps to
/// `'\u{FFFD}'` instead of returning an error.
#[cfg(any(feature = "query-core", feature = "query-nav"))]
pub(crate) fn decode_json_unicode_escape(
    b: &[u8],
    i: &mut usize,
    allow_lone_low: bool,
) -> Result<char, &'static str> {
    let hi = read_hex_n(b, *i, 4).ok_or("invalid \\uXXXX escape")? as u16;
    *i += 4;
    let cp = if (0xD800..=0xDBFF).contains(&hi) {
        if b.get(*i..*i + 2) != Some(b"\\u") {
            return Err("unpaired UTF-16 high surrogate in \\uXXXX escape");
        }
        *i += 2;
        let lo = read_hex_n(b, *i, 4).ok_or("invalid \\uXXXX escape")? as u16;
        *i += 4;
        if !(0xDC00..=0xDFFF).contains(&lo) {
            return Err("invalid UTF-16 low surrogate in \\uXXXX escape");
        }
        0x10000 + ((u32::from(hi - 0xD800) << 10) | u32::from(lo - 0xDC00))
    } else if (0xDC00..=0xDFFF).contains(&hi) {
        return if allow_lone_low {
            Ok('\u{FFFD}')
        } else {
            Err("unpaired UTF-16 low surrogate in \\uXXXX escape")
        };
    } else {
        u32::from(hi)
    };
    char::from_u32(cp).ok_or("invalid unicode escape")
}

/// Returns `true` for XML / RFC 9535 whitespace (` `, `\t`, `\r`, `\n`).
#[cfg(feature = "query-nav")]
#[inline]
pub(crate) const fn is_ascii_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "query-core")]
    use super::validate_module_rel_path;
    use super::{CompileError, CompileErrorKind, did_you_mean};

    #[test]
    fn compile_error_display_uses_lowercase_kind() {
        let s = alloc::format!("{}", CompileError::new(3, CompileErrorKind::Syntax, "bad"));
        assert_eq!(s, "syntax error at byte 3: bad");
        let sem = alloc::format!(
            "{}",
            CompileError::new(5, CompileErrorKind::Semantic, "oops")
        );
        assert_eq!(sem, "semantic error at byte 5: oops");
        let dep = alloc::format!("{}", CompileError::new(9, CompileErrorKind::Depth, "deep"));
        assert_eq!(dep, "depth error at byte 9: deep");
    }

    #[test]
    fn did_you_mean_handles_typos_transpositions_and_case() {
        assert_eq!(did_you_mean("nmae", ["name", "other"]), Some("name"));
        assert_eq!(did_you_mean("usre", ["user", "id"]), Some("user"));
        assert_eq!(did_you_mean("COUTN", ["count", "sum"]), Some("count"));
        assert_eq!(did_you_mean("Name", ["name", "other"]), Some("name"));
        assert_eq!(did_you_mean("idd", ["id", "name"]), Some("id"));
        assert_eq!(did_you_mean("di", ["id", "name"]), Some("id"));
        assert_eq!(did_you_mean("xyz", ["name", "other"]), None);
        assert_eq!(did_you_mean("a", ["b", "c"]), None);
    }

    #[cfg(feature = "query-core")]
    #[test]
    fn validate_module_rel_path_rejects_drive_tilde_nul_and_traversal() {
        for bad in [
            "",
            "/etc/passwd",
            "C:/Windows/win.ini",
            "C:foo",
            "~/secret",
            "a\0b",
            "sub\\mod",
            "../escape",
            "a/../b",
        ] {
            assert!(
                validate_module_rel_path(bad).is_err(),
                "expected rejection for {bad:?}"
            );
        }
        for good in ["foo", "sub/foo", "./foo"] {
            assert!(
                validate_module_rel_path(good).is_ok(),
                "expected acceptance for {good:?}"
            );
        }
    }
}
