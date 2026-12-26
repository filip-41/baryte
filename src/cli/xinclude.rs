//! Sandboxed filesystem W3C XInclude 1.0 expander (`--xinclude` / `--xinclude-base DIR`).
//!
//! Enforces zero URI schemes, lexical + canonical symlink-resolved root-jail containment
//! (including dangling symlink detection before canonicalize), cycle detection, direct-child
//! `<xi:fallback>` on contained missing files only, and depth/include/live+output byte caps.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use stury::model::format::FormatId;

use super::args::CliOptions;
use super::diag::CliError as E;
use super::io::{lexical_clean, strip_win_verbatim_path};

const XINCLUDE_NS: &str = "http://www.w3.org/2001/XInclude";
const DEFAULT_MAX_DEPTH: usize = 32;
const DEFAULT_MAX_INCLUDES: usize = 256;
const DEFAULT_MAX_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoadStatus {
    NotFound,
    Forbidden,
    LimitExceeded,
    IoError,
}

struct XIncludeCtx {
    canon_root: PathBuf,
    max_depth: usize,
    max_includes: usize,
    max_bytes: usize,
    includes_seen: usize,
    total_bytes: usize,
    live_read_bytes: usize,
    active_stack: Vec<PathBuf>,
}

impl XIncludeCtx {
    fn remaining_bytes(&self) -> usize {
        self.max_bytes
            .saturating_sub(self.total_bytes.saturating_add(self.live_read_bytes))
    }

    fn push_bounded(&mut self, out: &mut String, s: &str) -> Result<(), String> {
        self.total_bytes = self.total_bytes.saturating_add(s.len());
        if self.total_bytes.saturating_add(self.live_read_bytes) > self.max_bytes {
            return Err("expansion or memory limit exceeded".into());
        }
        out.push_str(s);
        Ok(())
    }

    /// Streams XML-escaped text directly into `out` while enforcing `max_bytes` per chunk.
    fn push_xml_escaped_bounded(&mut self, out: &mut String, s: &str) -> Result<(), String> {
        let mut plain_start = 0usize;
        for (idx, ch) in s.char_indices() {
            let esc = match ch {
                '&' => "&amp;",
                '<' => "&lt;",
                '>' => "&gt;",
                '\r' => "&#13;",
                _ => continue,
            };
            if idx > plain_start {
                self.push_bounded(out, &s[plain_start..idx])?;
            }
            self.push_bounded(out, esc)?;
            plain_start = idx + ch.len_utf8();
        }
        if plain_start < s.len() {
            self.push_bounded(out, &s[plain_start..])?;
        }
        Ok(())
    }
}

/// Expands `<xi:include>` directives in `src` when `--xinclude` is enabled and `fmt == Xml`.
pub(crate) fn maybe_expand_xinclude(
    src: Vec<u8>,
    path: Option<&str>,
    fmt: FormatId,
    o: &CliOptions,
) -> Result<Vec<u8>, E> {
    if !o.xinclude || fmt != FormatId::Xml || src.is_empty() {
        return Ok(src);
    }
    let disp = path.filter(|&p| p != "-").unwrap_or("<stdin>");
    let root_raw = if let Some(ref b) = o.xinclude_base {
        PathBuf::from(b)
    } else if let Some(p) = path.filter(|&p| p != "-") {
        Path::new(p)
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
    } else {
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
    };

    let canon_root = fs::canonicalize(&root_raw)
        .map(|p| strip_win_verbatim_path(&p))
        .map_err(|_| {
            E::runtime(format!(
                "stury: {disp}: xinclude base directory '{}' cannot be resolved",
                root_raw.display()
            ))
        })?;
    if !canon_root.is_dir() {
        return Err(E::runtime(format!(
            "stury: {disp}: xinclude base '{}' is not a directory",
            root_raw.display()
        )));
    }

    let base_uri = path
        .filter(|&p| p != "-")
        .and_then(|p| fs::canonicalize(p).ok())
        .map(|p| strip_win_verbatim_path(&p))
        .filter(|p| p.starts_with(&canon_root))
        .unwrap_or_else(|| canon_root.clone());

    let max_bytes = o
        .max_memory
        .map_or(DEFAULT_MAX_BYTES, |m| DEFAULT_MAX_BYTES.min(m));
    let mut ctx = XIncludeCtx {
        canon_root,
        max_depth: DEFAULT_MAX_DEPTH,
        max_includes: DEFAULT_MAX_INCLUDES,
        max_bytes,
        includes_seen: 0,
        total_bytes: 0,
        live_read_bytes: 0,
        active_stack: Vec::new(),
    };
    if base_uri.is_file() {
        ctx.active_stack.push(base_uri.clone());
    }

    let text = core::str::from_utf8(&src)
        .map_err(|_| E::runtime(format!("stury: {disp}: xinclude requires UTF-8 XML input")))?;
    let mut out = String::with_capacity(text.len().min(max_bytes));
    expand_doc(&mut ctx, text, &base_uri, 0, &mut out)
        .map_err(|msg| E::runtime(format!("stury: {disp}: xinclude: {msg}")))?;
    Ok(out.into_bytes())
}

fn has_forbidden_scheme_or_nul(href: &str) -> bool {
    if href.is_empty() || href.as_bytes().contains(&0) || href.contains("://") {
        return true;
    }
    if href.starts_with("\\\\") || href.starts_with("//") {
        return true;
    }
    if let Some(colon) = href.find(':') {
        let scheme = &href[..colon];
        if !scheme.is_empty()
            && scheme.as_bytes()[0].is_ascii_alphabetic()
            && scheme
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
        {
            return true;
        }
    }
    false
}

fn percent_decode(href: &str) -> String {
    if !href.contains('%') {
        return href.to_owned();
    }
    let b = href.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%'
            && i + 2 < b.len()
            && let (Some(hi), Some(lo)) = (hex_nibble(b[i + 1]), hex_nibble(b[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Checks every path prefix from `canon_root` down to `cand` (inclusive) with `symlink_metadata`
/// BEFORE `canonicalize` so a dangling symlink escaping the jail ALWAYS returns `Forbidden`
/// (never `NotFound` / never triggers `<xi:fallback>`).
fn check_no_escaping_symlink(canon_root: &Path, cand: &Path, href: &str) -> Result<(), String> {
    let Ok(rel) = cand.strip_prefix(canon_root) else {
        return Err(format!("path traversal outside base directory: '{href}'"));
    };
    let mut cur = canon_root.to_path_buf();
    for comp in rel.components() {
        cur.push(comp);
        let Ok(lm) = fs::symlink_metadata(&cur) else {
            // Component does not exist (and is not a dangling symlink).
            break;
        };
        if lm.file_type().is_symlink() {
            match fs::canonicalize(&cur) {
                Ok(rc) => {
                    if !strip_win_verbatim_path(&rc).starts_with(canon_root) {
                        return Err(format!("symlink target escapes base directory: '{href}'"));
                    }
                }
                Err(_) => {
                    return Err(format!(
                        "dangling symlink escapes or cannot be resolved in base directory: '{href}'"
                    ));
                }
            }
        }
    }
    Ok(())
}

fn load_contained_file(
    ctx: &mut XIncludeCtx,
    base_uri: &Path,
    href: &str,
) -> Result<(Vec<u8>, PathBuf), (LoadStatus, String)> {
    let fail = |st, m: String| Err((st, m));
    if has_forbidden_scheme_or_nul(href) {
        return fail(
            LoadStatus::Forbidden,
            format!("forbidden href '{href}' (URI schemes and NUL bytes are disallowed)"),
        );
    }
    let decoded = percent_decode(href);
    if decoded != href && has_forbidden_scheme_or_nul(&decoded) {
        return fail(LoadStatus::Forbidden, format!("forbidden href '{href}'"));
    }
    let p_href = Path::new(&decoded);
    let cand = if p_href.is_absolute() || decoded.starts_with('/') || decoded.starts_with('\\') {
        lexical_clean(p_href)
    } else {
        let base_dir = if base_uri.is_dir() {
            base_uri
        } else {
            base_uri.parent().unwrap_or(&ctx.canon_root)
        };
        lexical_clean(&base_dir.join(p_href))
    };

    // Lexical containment + symlink check before `canonicalize` so escapes NEVER trigger fallback.
    if !cand.starts_with(&ctx.canon_root) {
        return fail(
            LoadStatus::Forbidden,
            format!("path traversal outside base directory: '{href}'"),
        );
    }
    check_no_escaping_symlink(&ctx.canon_root, &cand, href)
        .map_err(|m| (LoadStatus::Forbidden, m))?;

    let canon = match fs::canonicalize(&cand) {
        Ok(c) => strip_win_verbatim_path(&c),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return fail(
                LoadStatus::NotFound,
                format!("included file not found: '{href}'"),
            );
        }
        Err(e) => return fail(LoadStatus::IoError, format!("cannot resolve '{href}': {e}")),
    };
    if !canon.starts_with(&ctx.canon_root) {
        return fail(
            LoadStatus::Forbidden,
            format!("symlink target escapes base directory: '{href}'"),
        );
    }
    if ctx.active_stack.contains(&canon) {
        return fail(
            LoadStatus::Forbidden,
            format!("circular xinclude cycle detected for '{href}'"),
        );
    }

    let rem = ctx.remaining_bytes();
    let mut f = File::open(&canon)
        .map_err(|e| (LoadStatus::IoError, format!("cannot open '{href}': {e}")))?;
    let meta = f
        .metadata()
        .map_err(|e| (LoadStatus::IoError, format!("cannot stat '{href}': {e}")))?;
    if !meta.is_file() {
        return fail(
            LoadStatus::Forbidden,
            format!("include target is not a regular file: '{href}'"),
        );
    }
    if meta.len() > rem as u64 {
        return fail(
            LoadStatus::LimitExceeded,
            "expansion or memory limit exceeded".into(),
        );
    }
    let mut buf = Vec::new();
    f.by_ref()
        .take((rem as u64).saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| (LoadStatus::IoError, format!("cannot read '{href}': {e}")))?;
    if buf.len() > rem {
        return fail(
            LoadStatus::LimitExceeded,
            "expansion or memory limit exceeded".into(),
        );
    }
    ctx.live_read_bytes = ctx.live_read_bytes.saturating_add(buf.len());
    Ok((buf, canon))
}

// ============================================================================
// Shared lightweight XML token cursor & prolog/attribute helpers
// ============================================================================

enum XmlTok<'a> {
    Text(&'a str),
    Misc(&'a str),
    EndTag {
        raw: &'a str,
        name: &'a str,
    },
    StartTag {
        raw: &'a str,
        body: &'a str,
        self_closing: bool,
    },
}

fn next_xml_tok<'a>(src: &'a str, pos: &mut usize) -> Result<Option<XmlTok<'a>>, String> {
    let i = *pos;
    if i >= src.len() {
        return Ok(None);
    }
    let tail = &src[i..];
    if !tail.starts_with('<') {
        let len = tail.find('<').unwrap_or(tail.len());
        *pos = i + len;
        return Ok(Some(XmlTok::Text(&tail[..len])));
    }
    if tail.starts_with("<!--") {
        let end = tail.find("-->").ok_or("unclosed XML comment")? + 3;
        *pos = i + end;
        return Ok(Some(XmlTok::Misc(&tail[..end])));
    }
    if tail.starts_with("<![CDATA[") {
        let end = tail.find("]]>").ok_or("unclosed CDATA section")? + 3;
        *pos = i + end;
        return Ok(Some(XmlTok::Misc(&tail[..end])));
    }
    if tail.starts_with("<?") {
        let end = tail.find("?>").ok_or("unclosed processing instruction")? + 2;
        *pos = i + end;
        return Ok(Some(XmlTok::Misc(&tail[..end])));
    }
    if tail.starts_with("<!") {
        let end = find_doctype_end(tail).ok_or("unclosed declaration")?;
        *pos = i + end;
        return Ok(Some(XmlTok::Misc(&tail[..end])));
    }
    if tail.starts_with("</") {
        let end = find_tag_end(src, i + 2).ok_or("unclosed end tag")?;
        *pos = end;
        return Ok(Some(XmlTok::EndTag {
            raw: &src[i..end],
            name: src[i + 2..end - 1].trim(),
        }));
    }
    let end = find_tag_end(src, i + 1).ok_or("unclosed start tag")?;
    let body = &src[i + 1..end - 1];
    let self_closing = body.trim_end().ends_with('/');
    *pos = end;
    Ok(Some(XmlTok::StartTag {
        raw: &src[i..end],
        body,
        self_closing,
    }))
}

fn xml_unescape_attr(s: &str) -> String {
    if !s.contains('&') {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        rest = &rest[amp + 1..];
        if let Some(semi) = rest.find(';') {
            let ent = &rest[..semi];
            match ent {
                "amp" => out.push('&'),
                "lt" => out.push('<'),
                "gt" => out.push('>'),
                "quot" => out.push('"'),
                "apos" => out.push('\''),
                _ if ent.starts_with("#x") || ent.starts_with("#X") => {
                    if let Ok(cp) = u32::from_str_radix(&ent[2..], 16)
                        && let Some(c) = char::from_u32(cp)
                    {
                        out.push(c);
                    }
                }
                _ if ent.starts_with('#') => {
                    if let Ok(cp) = ent[1..].parse::<u32>()
                        && let Some(c) = char::from_u32(cp)
                    {
                        out.push(c);
                    }
                }
                _ => {
                    out.push('&');
                    out.push_str(ent);
                    out.push(';');
                }
            }
            rest = &rest[semi + 1..];
        } else {
            out.push('&');
        }
    }
    out.push_str(rest);
    out
}

/// Strips XML declaration and DOCTYPE prolog (even when separated by comments, PIs, or whitespace).
fn strip_xml_prolog(src: &str) -> &str {
    let s = src.strip_prefix('\u{FEFF}').unwrap_or(src);
    let mut i = 0usize;
    let mut cut = 0usize;
    while i < s.len() {
        let rest = &s[i..];
        let ws = rest.len() - rest.trim_start().len();
        i += ws;
        let t = &s[i..];
        if let Some(after) = t.strip_prefix("<?xml")
            && after.starts_with(|c: char| c.is_ascii_whitespace() || c == '?')
            && let Some(end) = t.find("?>")
        {
            i += end + 2;
            cut = i;
        } else if t.starts_with("<!DOCTYPE")
            && let Some(end) = find_doctype_end(t)
        {
            i += end;
            cut = i;
        } else if t.starts_with("<!--")
            && let Some(end) = t.find("-->")
        {
            i += end + 3;
        } else if t.starts_with("<?")
            && let Some(end) = t.find("?>")
        {
            i += end + 2;
        } else {
            break;
        }
    }
    &s[cut..]
}

fn find_doctype_end(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    let mut i = 0;
    let mut bracket = 0usize;
    let mut quote: u8 = 0;
    while i < b.len() {
        if quote != 0 {
            if b[i] == quote {
                quote = 0;
            }
            i += 1;
            continue;
        }
        if b[i..].starts_with(b"<!--") {
            let end = s[i + 4..].find("-->")?;
            i += 4 + end + 3;
            continue;
        }
        if b[i..].starts_with(b"<?") {
            let end = s[i + 2..].find("?>")?;
            i += 2 + end + 2;
            continue;
        }
        match b[i] {
            b'"' | b'\'' => quote = b[i],
            b'[' => bracket += 1,
            b']' => bracket = bracket.saturating_sub(1),
            b'>' if bracket == 0 => return Some(i + 1),
            _ => {}
        }
        i += 1;
    }
    None
}

fn find_tag_end(s: &str, start: usize) -> Option<usize> {
    let b = s.as_bytes();
    let mut i = start;
    let mut quote: u8 = 0;
    while i < b.len() {
        let c = b[i];
        if quote != 0 {
            if c == quote {
                quote = 0;
            }
        } else if c == b'"' || c == b'\'' {
            quote = c;
        } else if c == b'>' {
            return Some(i + 1);
        }
        i += 1;
    }
    None
}

fn parse_tag_attrs(tag_inner: &str) -> (&str, Vec<(String, String)>) {
    let trimmed = tag_inner.trim();
    let name_end = trimmed
        .find(|c: char| c.is_ascii_whitespace() || c == '/' || c == '>')
        .unwrap_or(trimmed.len());
    let name = &trimmed[..name_end];
    let mut rest = trimmed[name_end..].trim_start();
    let mut attrs = Vec::new();
    while !rest.is_empty() && !rest.starts_with('/') {
        let k_end = rest
            .find(|c: char| c.is_ascii_whitespace() || c == '=' || c == '/')
            .unwrap_or(rest.len());
        let key = &rest[..k_end];
        if key.is_empty() {
            break;
        }
        rest = rest[k_end..].trim_start();
        if let Some(after_eq) = rest.strip_prefix('=') {
            rest = after_eq.trim_start();
            let q = rest.as_bytes().first().copied().unwrap_or(0);
            if q == b'"' || q == b'\'' {
                rest = &rest[1..];
                if let Some(ve) = rest.find(q as char) {
                    attrs.push((key.to_owned(), xml_unescape_attr(&rest[..ve])));
                    rest = rest[ve + 1..].trim_start();
                    continue;
                }
            }
        }
        break;
    }
    (name, attrs)
}

fn is_xi_element(qname: &str, local_want: &str, ns_stack: &[BTreeMap<String, String>]) -> bool {
    let (pfx, local) = match qname.split_once(':') {
        Some((p, l)) => (p, l),
        None => ("", qname),
    };
    if local != local_want {
        return false;
    }
    for frame in ns_stack.iter().rev() {
        if let Some(uri) = frame.get(pfx) {
            return uri == XINCLUDE_NS;
        }
    }
    false
}

fn extract_ns_frame(attrs: &[(String, String)]) -> BTreeMap<String, String> {
    let mut frame = BTreeMap::new();
    for (k, v) in attrs {
        if k == "xmlns" {
            frame.insert(String::new(), v.clone());
        } else if let Some(pfx) = k.strip_prefix("xmlns:") {
            frame.insert(pfx.to_owned(), v.clone());
        }
    }
    frame
}

fn find_matching_close<'a>(
    src: &'a str,
    after_open: usize,
    open_qname: &str,
) -> Result<(&'a str, usize), String> {
    let mut depth = 1usize;
    let mut pos = after_open;
    while let Some(tok) = next_xml_tok(src, &mut pos)? {
        match tok {
            XmlTok::EndTag { raw, name } => {
                if name == open_qname {
                    depth -= 1;
                    if depth == 0 {
                        let start = pos - raw.len();
                        return Ok((&src[after_open..start], pos));
                    }
                }
            }
            XmlTok::StartTag {
                body, self_closing, ..
            } if !self_closing => {
                let (tname, _) = parse_tag_attrs(body);
                if tname == open_qname {
                    depth += 1;
                }
            }
            _ => {}
        }
    }
    Err(format!("unclosed <{open_qname}> element"))
}

/// Finds a direct-child `<xi:fallback>` element inside `<xi:include>` per W3C XInclude 1.0 §4.4,
/// tracking descendant depth and scoped `xmlns` bindings so nested `<other><xi:fallback>` never matches.
fn find_fallback_inner<'a>(
    inner: &'a str,
    ns_stack: &[BTreeMap<String, String>],
) -> Result<Option<&'a str>, String> {
    let mut ns = ns_stack.to_vec();
    let mut child_depth = 0usize;
    let mut pos = 0usize;
    while let Some(tok) = next_xml_tok(inner, &mut pos)? {
        match tok {
            XmlTok::StartTag {
                body, self_closing, ..
            } => {
                let (tname, attrs) = parse_tag_attrs(body);
                ns.push(extract_ns_frame(&attrs));
                if child_depth == 0 && is_xi_element(tname, "fallback", &ns) {
                    if self_closing {
                        return Ok(Some(""));
                    }
                    let (fb_inner, _) = find_matching_close(inner, pos, tname)?;
                    return Ok(Some(fb_inner));
                }
                if self_closing {
                    ns.pop();
                } else {
                    child_depth += 1;
                }
            }
            XmlTok::EndTag { .. } if child_depth > 0 => {
                child_depth -= 1;
                ns.pop();
            }
            _ => {}
        }
    }
    Ok(None)
}

fn expand_doc(
    ctx: &mut XIncludeCtx,
    src: &str,
    base_uri: &Path,
    depth: usize,
    out: &mut String,
) -> Result<(), String> {
    if depth > ctx.max_depth {
        return Err(format!(
            "maximum xinclude depth ({}) exceeded",
            ctx.max_depth
        ));
    }
    let mut ns_stack: Vec<BTreeMap<String, String>> = Vec::new();
    let mut pos = 0usize;
    while let Some(tok) = next_xml_tok(src, &mut pos)? {
        match tok {
            XmlTok::Text(s) | XmlTok::Misc(s) => ctx.push_bounded(out, s)?,
            XmlTok::EndTag { raw, .. } => {
                ctx.push_bounded(out, raw)?;
                ns_stack.pop();
            }
            XmlTok::StartTag {
                raw,
                body,
                self_closing,
            } => {
                let (tname, attrs) = parse_tag_attrs(body);
                ns_stack.push(extract_ns_frame(&attrs));
                if !is_xi_element(tname, "include", &ns_stack) {
                    ctx.push_bounded(out, raw)?;
                    if self_closing {
                        ns_stack.pop();
                    }
                    continue;
                }

                let (inner, next_pos) = if self_closing {
                    ("", pos)
                } else {
                    find_matching_close(src, pos, tname)?
                };
                ctx.includes_seen += 1;
                if ctx.includes_seen > ctx.max_includes {
                    return Err(format!(
                        "maximum xinclude count ({}) exceeded",
                        ctx.max_includes
                    ));
                }
                let attr = |k: &str| {
                    attrs
                        .iter()
                        .find(|(ak, _)| ak == k)
                        .map(|(_, v)| v.as_str())
                };
                if attr("xpointer").is_some() {
                    return Err("xinclude xpointer attribute is not supported".into());
                }
                let href = attr("href").unwrap_or("");
                let parse_mode = attr("parse").unwrap_or("xml");
                if parse_mode != "xml" && parse_mode != "text" {
                    return Err(format!(
                        "invalid xinclude parse attribute '{parse_mode}' (expected 'xml' or 'text')"
                    ));
                }
                if let Some(enc) = attr("encoding")
                    && !matches!(
                        enc.to_ascii_lowercase().as_str(),
                        "utf-8" | "utf8" | "us-ascii" | "ascii"
                    )
                {
                    return Err(format!(
                        "unsupported xinclude encoding '{enc}' (only UTF-8 is supported)"
                    ));
                }
                if href.is_empty() {
                    return Err("xi:include requires a non-empty href attribute".into());
                }

                match load_contained_file(ctx, base_uri, href) {
                    Ok((bytes, resolved)) => {
                        let byte_len = bytes.len();
                        let res = if parse_mode == "text" {
                            let body = bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(&bytes);
                            core::str::from_utf8(body)
                                .map_err(|_| "included text file is not valid UTF-8".to_owned())
                                .and_then(|s| ctx.push_xml_escaped_bounded(out, s))
                        } else {
                            core::str::from_utf8(&bytes)
                                .map_err(|_| {
                                    format!("included XML file '{href}' is not valid UTF-8")
                                })
                                .and_then(|s| {
                                    let body = strip_xml_prolog(s);
                                    ctx.active_stack.push(resolved.clone());
                                    let r = expand_doc(ctx, body, &resolved, depth + 1, out);
                                    ctx.active_stack.pop();
                                    r
                                })
                        };
                        drop(bytes);
                        ctx.live_read_bytes = ctx.live_read_bytes.saturating_sub(byte_len);
                        res?;
                    }
                    Err((LoadStatus::NotFound, err_msg)) => {
                        if let Some(fb) = find_fallback_inner(inner, &ns_stack)? {
                            expand_doc(ctx, fb, base_uri, depth + 1, out)?;
                        } else {
                            return Err(err_msg);
                        }
                    }
                    Err((_, err_msg)) => return Err(err_msg),
                }
                ns_stack.pop();
                pos = next_pos;
            }
        }
    }
    Ok(())
}
