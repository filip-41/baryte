//! Thin query-language compilers lowering RFC 9535 JSONPath, W3C XPath 1.0, and static CSS
//! Selectors Level 4 onto the shared dialect-neutral [`crate::ir::nav::NavPlan`].
//!
//! Strictly pure compilation (`no_std + alloc`, zero engine/format/host dependencies).

#![forbid(unsafe_code)]

#[cfg(feature = "lang-nav")]
pub mod css;
#[cfg(feature = "lang-jq")]
pub mod jq;
#[cfg(feature = "lang-nav")]
pub mod jsonpath;
#[cfg(feature = "lang-peg")]
pub mod peg;
#[cfg(feature = "lang-sq")]
pub mod sq;
#[cfg(feature = "lang-sql")]
pub mod sql;
#[cfg(feature = "lang-nav")]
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
#[cfg(any(feature = "lang-sq", feature = "lang-jq"))]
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
        write!(
            f,
            "{:?} error at byte {}: {}",
            self.kind, self.offset, self.message
        )
    }
}

impl core::error::Error for CompileError {}

/// Returns `true` when `tag` names a data serialization format rather than an embedded query
/// language (`~json`, `~yaml`, `~csv`, etc.).
#[must_use]
pub fn is_format_tag(tag: &str) -> bool {
    matches!(
        tag.to_ascii_lowercase().as_str(),
        "json"
            | "jsonc"
            | "json5"
            | "ndjson"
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
            | "xlsx"
            | "ods"
    )
}

#[cfg(any(feature = "lang-jq", feature = "lang-sql", feature = "lang-sq"))]
pub(crate) struct ScannedEmbed {
    pub lang: String,
    #[cfg_attr(not(feature = "lang-sq"), allow(dead_code))]
    pub target_expr: Option<String>,
    #[cfg_attr(not(feature = "lang-sql"), allow(dead_code))]
    pub explicit_mode: Option<crate::ir::EmbedMode>,
    #[cfg_attr(not(any(feature = "lang-jq", feature = "lang-sq")), allow(dead_code))]
    pub mode: crate::ir::EmbedMode,
    #[cfg_attr(not(any(feature = "lang-jq", feature = "lang-sq")), allow(dead_code))]
    pub raw: bool,
    pub body: String,
    pub next_pos: usize,
}

#[cfg(any(feature = "lang-jq", feature = "lang-sql", feature = "lang-sq"))]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum EmbedScanErrKind {
    Syntax,
    FormatTag,
    BadMode,
    Depth,
}

#[cfg(any(feature = "lang-jq", feature = "lang-sql", feature = "lang-sq"))]
pub(crate) struct EmbedScanError {
    pub offset: usize,
    pub kind: EmbedScanErrKind,
    pub message: String,
}

/// Scans a `~lang[(expr)][:mode][#...]{...}[#...]` embedded query starting at byte offset `start` (`'~'`).
#[cfg(any(feature = "lang-jq", feature = "lang-sql", feature = "lang-sq"))]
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
    let target_expr = if i < n && bytes[i] == b'(' {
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
        let expr_str = String::from(src[pstart..i].trim());
        i += 1; // skip ')'
        Some(expr_str)
    } else {
        None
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
        explicit_mode,
        mode,
        raw: false,
        body: String::from(&src[bstart..i]),
        next_pos: i + 1,
    })
}

/// Parses an ASCII hexadecimal digit into `0..=15`.
#[cfg(any(
    feature = "lang-nav",
    feature = "lang-peg",
    feature = "lang-jq",
    feature = "lang-sq"
))]
#[inline]
pub(crate) const fn hex_nib(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Returns `true` for XML / RFC 9535 whitespace (` `, `\t`, `\r`, `\n`).
#[cfg(feature = "lang-nav")]
#[inline]
pub(crate) const fn is_ascii_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

#[cfg(all(test, feature = "lang-sq"))]
mod tests {
    use super::validate_module_rel_path;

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
