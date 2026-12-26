//! Lightweight CLI syntax highlighter (TTY / `-C` only, post-writer/CST),
//! preserving every original UTF-8 byte verbatim (strip-ANSI invariant).

#![forbid(unsafe_code)]

use std::fmt::Write as _;

use stury::model::format::FormatId;

use super::args::CliOptions;
use super::out::resolve_stdout_color;

/// Highlights structured text formats (`YAML`, `TOML`, `XML`, `HTML`, `HCL`, `INI`, `Dotenv`,
/// `Properties`, `JSONC`, `JSON5`) on TTY/`-C` stdout without touching format writers.
pub(crate) fn maybe_highlight_output(
    o: &CliOptions,
    fmt: FormatId,
    bytes: &[u8],
) -> Option<Vec<u8>> {
    resolve_stdout_color(o, false)
        .then(|| highlight_bytes(fmt, bytes))
        .flatten()
}

fn highlight_bytes(fmt: FormatId, bytes: &[u8]) -> Option<Vec<u8>> {
    let text = core::str::from_utf8(bytes).ok()?;
    let mut out = String::with_capacity(text.len() + text.len() / 4);
    match fmt {
        FormatId::Xml | FormatId::Html => highlight_markup(text, &mut out),
        FormatId::Jsonc | FormatId::Json5 => highlight_json_like(text, &mut out),
        FormatId::Yaml
        | FormatId::Toml
        | FormatId::Hcl
        | FormatId::Ini
        | FormatId::Dotenv
        | FormatId::Properties => highlight_kv_lines(text, fmt, &mut out),
        _ => return None,
    }
    Some(out.into_bytes())
}

fn highlight_scalar_val(v: &str, out: &mut String) {
    let lead = v.len() - v.trim_start().len();
    let t = v[lead..].trim_end();
    if t.is_empty() {
        out.push_str(v);
        return;
    }
    out.push_str(&v[..lead]);
    let code = if t.starts_with('"') || t.starts_with('\'') {
        "\x1b[32m"
    } else if matches!(t, "true" | "false" | "True" | "False") {
        "\x1b[35m"
    } else if matches!(t, "null" | "~" | "Null" | "NULL") {
        "\x1b[2m"
    } else if t
        .bytes()
        .next()
        .is_some_and(|b| b.is_ascii_digit() || matches!(b, b'-' | b'+'))
        && t.bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E' | b'_'))
        && t.bytes().any(|b| b.is_ascii_digit())
    {
        "\x1b[33m"
    } else {
        ""
    };
    if code.is_empty() {
        out.push_str(t);
    } else {
        let _ = write!(out, "{code}{t}\x1b[0m");
    }
    out.push_str(&v[lead + t.len()..]);
}

fn find_toml_triple_close(s: &str, delim: &str) -> Option<usize> {
    let (bs, d, q, mut i) = (s.as_bytes(), delim.as_bytes(), delim.as_bytes()[0], 0);
    while i < bs.len() {
        if q == b'"' && bs[i] == b'\\' {
            i = (i + 2).min(bs.len());
        } else if bs[i..].starts_with(d) {
            let mut end = i + 3;
            while end < i + 5 && bs.get(end) == Some(&q) {
                end += 1;
            }
            return Some(end);
        } else {
            i += 1;
        }
    }
    None
}

fn find_unquoted_comment(line: &str, fmt: FormatId) -> Option<usize> {
    let (bs, mut q, mut esc, mut i) = (line.as_bytes(), 0u8, false, 0usize);
    while i < bs.len() {
        let b = bs[i];
        if q != 0 {
            if esc {
                esc = false;
            } else if b == b'\\' && q == b'"' {
                esc = true;
            } else if b == q {
                q = 0;
            }
            i += 1;
            continue;
        }
        if fmt == FormatId::Toml && (bs[i..].starts_with(b"\"\"\"") || bs[i..].starts_with(b"'''"))
        {
            let delim = if bs[i] == b'"' { "\"\"\"" } else { "'''" };
            i += 3 + find_toml_triple_close(&line[i + 3..], delim)?;
            continue;
        }
        let ws_prev = i == 0 || bs[i - 1].is_ascii_whitespace();
        if b == b'"' || b == b'\'' {
            q = b;
        } else if ws_prev
            && (b == b'#'
                || (fmt == FormatId::Ini && b == b';')
                || (fmt == FormatId::Hcl && bs[i..].starts_with(b"//")))
        {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn find_unquoted_sep(code: &str, fmt: FormatId) -> Option<usize> {
    let (bs, sep, mut q, mut esc) = (
        code.as_bytes(),
        if fmt == FormatId::Yaml { b':' } else { b'=' },
        0u8,
        false,
    );
    for (i, &b) in bs.iter().enumerate() {
        if q != 0 {
            if esc {
                esc = false;
            } else if b == b'\\' && q == b'"' {
                esc = true;
            } else if b == q {
                q = 0;
            }
        } else if b == b'"' || b == b'\'' {
            q = b;
        } else if b == sep
            && (fmt != FormatId::Yaml
                || bs
                    .get(i + 1)
                    .is_none_or(|&n| matches!(n, b' ' | b'\t' | b'\r')))
        {
            return Some(i);
        }
    }
    None
}

fn is_yaml_block(v: &str) -> bool {
    let mut bs = v.bytes();
    matches!(bs.next(), Some(b'|' | b'>')) && bs.all(|b| matches!(b, b'+' | b'-' | b'1'..=b'9'))
}

fn parse_hcl_heredoc(v: &str) -> Option<(String, bool)> {
    let (ind, rest) = v
        .strip_prefix("<<-")
        .map(|r| (true, r))
        .or_else(|| v.strip_prefix("<<").map(|r| (false, r)))?;
    (!rest.is_empty()
        && rest
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-')))
    .then(|| (rest.to_owned(), ind))
}

fn highlight_kv_lines(text: &str, fmt: FormatId, out: &mut String) {
    let sep = if fmt == FormatId::Yaml { ':' } else { '=' };
    let mut yaml_block: Option<usize> = None;
    let mut toml_delim: Option<&'static str> = None;
    let mut hcl_heredoc: Option<(String, bool)> = None;

    for seg in text.split_inclusive('\n') {
        let (line, nl) = seg.strip_suffix('\n').map_or((seg, ""), |l| (l, "\n"));
        if let Some(delim) = toml_delim {
            if let Some(end) = find_toml_triple_close(line, delim) {
                let _ = write!(out, "\x1b[32m{}\x1b[0m", &line[..end]);
                toml_delim = None;
                let rest = &line[end..];
                if let Some(ci) = find_unquoted_comment(rest, fmt) {
                    let _ = write!(out, "{}\x1b[2m{}\x1b[0m{nl}", &rest[..ci], &rest[ci..]);
                } else {
                    let _ = write!(out, "{rest}{nl}");
                }
            } else {
                let _ = write!(out, "\x1b[32m{line}\x1b[0m{nl}");
            }
            continue;
        }
        if let Some((ref marker, ind)) = hcl_heredoc {
            let body = line.trim_end_matches('\r');
            let _ = write!(out, "\x1b[32m{line}\x1b[0m{nl}");
            if (ind && body.trim() == marker) || (!ind && body == marker) {
                hcl_heredoc = None;
            }
            continue;
        }
        if let Some(p_ind) = yaml_block {
            if line.trim().is_empty() {
                let _ = write!(out, "{line}{nl}");
                continue;
            }
            if line.bytes().take_while(|&b| b == b' ').count() > p_ind {
                let _ = write!(out, "\x1b[32m{line}\x1b[0m{nl}");
                continue;
            }
            yaml_block = None;
        }

        let trimmed = line.trim_start();
        if trimmed.starts_with('#')
            || (fmt == FormatId::Ini && trimmed.starts_with(';'))
            || (fmt == FormatId::Properties && trimmed.starts_with('!'))
            || (fmt == FormatId::Hcl && trimmed.starts_with("//"))
        {
            let _ = write!(out, "\x1b[2m{line}\x1b[0m{nl}");
            continue;
        }
        let no_cr = trimmed.trim_end_matches('\r');
        if matches!(fmt, FormatId::Toml | FormatId::Ini)
            && no_cr.starts_with('[')
            && no_cr.ends_with(']')
        {
            let _ = write!(out, "\x1b[1;34m{line}\x1b[0m{nl}");
            continue;
        }
        let (code, comment) = match find_unquoted_comment(line, fmt) {
            Some(ci) => (&line[..ci], Some(&line[ci..])),
            None => (line, None),
        };
        if let Some(pos) = find_unquoted_sep(code, fmt) {
            let (lhs, rhs) = (&code[..pos], &code[pos + 1..]);
            let lead = lhs.len() - lhs.trim_start().len();
            let ks = lead
                + if fmt == FormatId::Yaml && lhs[lead..].starts_with("- ") {
                    2
                } else {
                    0
                };
            let _ = write!(out, "{}\x1b[36m{}\x1b[0m{sep}", &lhs[..ks], &lhs[ks..]);
            let rt = rhs.trim();
            if fmt == FormatId::Toml && (rt.starts_with("\"\"\"") || rt.starts_with("'''")) {
                let delim = if rt.starts_with("\"\"\"") {
                    "\"\"\""
                } else {
                    "'''"
                };
                if find_toml_triple_close(&rt[3..], delim).is_none() {
                    toml_delim = Some(delim);
                }
                let rl = rhs.len() - rhs.trim_start().len();
                let _ = write!(out, "{}\x1b[32m{}\x1b[0m", &rhs[..rl], &rhs[rl..]);
            } else {
                if fmt == FormatId::Yaml && is_yaml_block(rt) {
                    yaml_block = Some(lead);
                } else if fmt == FormatId::Hcl {
                    hcl_heredoc = parse_hcl_heredoc(rt);
                }
                highlight_scalar_val(rhs, out);
            }
        } else if fmt == FormatId::Yaml && trimmed.starts_with("- ") {
            let lead = line.len() - trimmed.len();
            let val = &code[lead + 2..];
            out.push_str(&code[..lead + 2]);
            if is_yaml_block(val.trim()) {
                yaml_block = Some(lead);
            }
            highlight_scalar_val(val, out);
        } else {
            out.push_str(code);
        }
        if let Some(c) = comment {
            let _ = write!(out, "\x1b[2m{c}\x1b[0m");
        }
        out.push_str(nl);
    }
}

fn find_tag_end(bs: &[u8], start: usize) -> usize {
    let (mut q, mut i) = (0u8, start + 1);
    while i < bs.len() {
        let b = bs[i];
        if q != 0 {
            if b == q {
                q = 0;
            }
        } else if b == b'"' || b == b'\'' {
            q = b;
        } else if b == b'>' {
            return i + 1;
        }
        i += 1;
    }
    bs.len()
}

fn highlight_tag_attrs(attrs: &str, out: &mut String) {
    let (bs, mut i) = (attrs.as_bytes(), 0);
    let eat_ws = |p: &mut usize, o: &mut String| {
        let s = *p;
        while *p < bs.len() && bs[*p].is_ascii_whitespace() {
            *p += 1;
        }
        o.push_str(&attrs[s..*p]);
    };
    while i < bs.len() {
        eat_ws(&mut i, out);
        if i >= bs.len() {
            break;
        }
        let ns = i;
        while i < bs.len() && !bs[i].is_ascii_whitespace() && !matches!(bs[i], b'=' | b'/' | b'>') {
            i += 1;
        }
        if i == ns {
            let ch = attrs[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        let _ = write!(out, "\x1b[36m{}\x1b[0m", &attrs[ns..i]);
        eat_ws(&mut i, out);
        if bs.get(i) == Some(&b'=') {
            out.push('=');
            i += 1;
            eat_ws(&mut i, out);
            let vs = i;
            if let Some(&q @ (b'"' | b'\'')) = bs.get(i) {
                i += 1;
                while i < bs.len() && bs[i] != q {
                    i += 1;
                }
                i = (i + 1).min(bs.len());
            } else {
                while i < bs.len() && !bs[i].is_ascii_whitespace() && !matches!(bs[i], b'/' | b'>')
                {
                    i += 1;
                }
            }
            if i > vs {
                let _ = write!(out, "\x1b[32m{}\x1b[0m", &attrs[vs..i]);
            }
        }
    }
}

fn highlight_markup(text: &str, out: &mut String) {
    let (bs, mut i) = (text.as_bytes(), 0);
    while i < bs.len() {
        if bs[i..].starts_with(b"<!--") {
            let end = text[i + 4..].find("-->").map_or(bs.len(), |r| i + 7 + r);
            let _ = write!(out, "\x1b[2m{}\x1b[0m", &text[i..end]);
            i = end;
        } else if bs[i..].starts_with(b"<![CDATA[") {
            let end = text[i + 9..].find("]]>").map_or(bs.len(), |r| i + 12 + r);
            out.push_str(&text[i..end]);
            i = end;
        } else if bs[i] == b'<' {
            let end = find_tag_end(bs, i);
            let tag = &text[i..end];
            if tag.starts_with("<!") || tag.starts_with("<?") {
                let _ = write!(out, "\x1b[2m{tag}\x1b[0m");
                i = end;
                continue;
            }
            let cl = if tag.ends_with("/>") {
                2
            } else {
                usize::from(tag.ends_with('>'))
            };
            let ie = tag.len() - cl;
            let head = if let Some(sp) = tag[..ie].find(|c: char| c.is_ascii_whitespace()) {
                let _ = write!(out, "\x1b[34m{}\x1b[0m", &tag[..sp]);
                highlight_tag_attrs(&tag[sp..ie], out);
                let _ = write!(out, "\x1b[34m{}\x1b[0m", &tag[ie..]);
                &tag[..sp]
            } else {
                let _ = write!(out, "\x1b[34m{tag}\x1b[0m");
                &tag[..ie]
            };
            i = end;
            let raw_pat = if cl == 1 && head.eq_ignore_ascii_case("<script") {
                Some(b"</script".as_slice())
            } else if cl == 1 && head.eq_ignore_ascii_case("<style") {
                Some(b"</style".as_slice())
            } else {
                None
            };
            if let Some(pat) = raw_pat {
                let mut k = i;
                while k + pat.len() <= bs.len()
                    && !(bs[k..k + pat.len()].eq_ignore_ascii_case(pat)
                        && bs
                            .get(k + pat.len())
                            .is_none_or(|&b| b.is_ascii_whitespace() || b == b'>' || b == b'/'))
                {
                    k += 1;
                }
                let raw_end = if k + pat.len() <= bs.len() {
                    k
                } else {
                    bs.len()
                };
                out.push_str(&text[i..raw_end]);
                i = raw_end;
            }
        } else {
            let next = text[i..].find('<').map_or(bs.len(), |r| i + r);
            out.push_str(&text[i..next]);
            i = next;
        }
    }
}

fn highlight_json_like(text: &str, out: &mut String) {
    let (bs, mut i) = (text.as_bytes(), 0);
    while i < bs.len() {
        if bs[i..].starts_with(b"//") {
            let end = memchr::memchr(b'\n', &bs[i..]).map_or(bs.len(), |r| i + r);
            let _ = write!(out, "\x1b[2m{}\x1b[0m", &text[i..end]);
            i = end;
        } else if bs[i..].starts_with(b"/*") {
            let end = text[i + 2..].find("*/").map_or(bs.len(), |r| i + 4 + r);
            let _ = write!(out, "\x1b[2m{}\x1b[0m", &text[i..end]);
            i = end;
        } else if bs[i] == b'"' || bs[i] == b'\'' {
            let (q, mut j) = (bs[i], i + 1);
            while j < bs.len() {
                if bs[j] == b'\\' {
                    j = (j + 2).min(bs.len());
                } else if bs[j] == q {
                    j += 1;
                    break;
                } else {
                    j += 1;
                }
            }
            let is_k = bs[j..].iter().find(|b| !b.is_ascii_whitespace()) == Some(&b':');
            let _ = write!(
                out,
                "{}{}\x1b[0m",
                if is_k { "\x1b[1;34m" } else { "\x1b[32m" },
                &text[i..j]
            );
            i = j;
        } else if bs[i].is_ascii_alphabetic() || bs[i] == b'_' || bs[i] == b'$' {
            let mut j = i + 1;
            while j < bs.len() && (bs[j].is_ascii_alphanumeric() || bs[j] == b'_' || bs[j] == b'$')
            {
                j += 1;
            }
            let word = &text[i..j];
            let is_k = bs[j..].iter().find(|b| !b.is_ascii_whitespace()) == Some(&b':');
            let code = if is_k {
                "\x1b[1;34m"
            } else if matches!(word, "true" | "false") {
                "\x1b[35m"
            } else if word == "null" {
                "\x1b[2m"
            } else if matches!(word, "Infinity" | "NaN") {
                "\x1b[33m"
            } else {
                ""
            };
            if code.is_empty() {
                out.push_str(word);
            } else {
                let _ = write!(out, "{code}{word}\x1b[0m");
            }
            i = j;
        } else if matches!(bs[i], b'-' | b'+')
            && (text[i + 1..].starts_with("Infinity") || text[i + 1..].starts_with("NaN"))
        {
            let j = i
                + 1
                + if text[i + 1..].starts_with("Infinity") {
                    8
                } else {
                    3
                };
            let _ = write!(out, "\x1b[33m{}\x1b[0m", &text[i..j]);
            i = j;
        } else if bs[i].is_ascii_digit()
            || (bs[i] == b'.' && bs.get(i + 1).is_some_and(u8::is_ascii_digit))
            || (matches!(bs[i], b'-' | b'+')
                && bs
                    .get(i + 1)
                    .is_some_and(|&b| b.is_ascii_digit() || b == b'.'))
        {
            let mut j = i + 1;
            while j < bs.len()
                && (bs[j].is_ascii_hexdigit()
                    || matches!(bs[j], b'.' | b'+' | b'-' | b'e' | b'E' | b'x' | b'X'))
            {
                j += 1;
            }
            let _ = write!(out, "\x1b[33m{}\x1b[0m", &text[i..j]);
            i = j;
        } else {
            let ch = text[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strip_ansi(s: &str) -> String {
        let (bs, mut out, mut i) = (s.as_bytes(), String::with_capacity(s.len()), 0);
        while i < bs.len() {
            if bs[i] == 0x1b && bs.get(i + 1) == Some(&b'[') {
                i += 2;
                while i < bs.len() && bs[i] != b'm' {
                    i += 1;
                }
                i = (i + 1).min(bs.len());
            } else {
                let ch = s[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
            }
        }
        out
    }

    #[test]
    fn highlight_preserves_bytes_and_fixes_p1_9() {
        let yaml = "port: 8080 # http\nflag: true # ok\n\"a:b\": 1\nurl: //cdn.example.com\nitems:\n  - https://example.com\nscript: |-\n  key: value\n  # inside block\nnext: 42\n";
        let hi =
            String::from_utf8(highlight_bytes(FormatId::Yaml, yaml.as_bytes()).unwrap()).unwrap();
        assert_eq!(strip_ansi(&hi), yaml);
        assert!(hi.contains("\x1b[33m8080\x1b[0m \x1b[2m# http\x1b[0m"));
        assert!(hi.contains("\x1b[35mtrue\x1b[0m \x1b[2m# ok\x1b[0m"));
        assert!(hi.contains("\x1b[36m\"a:b\"\x1b[0m:"));
        assert!(!hi.contains("\x1b[36m- https\x1b[0m"));
        assert!(hi.contains("\x1b[32m  key: value\x1b[0m"));
        assert!(!hi.contains("\x1b[2murl: //cdn.example.com"));

        let toml = "s = \"\"\"\na = 1 # inside\n\"\"\" # after\nk = 2\n";
        let ht =
            String::from_utf8(highlight_bytes(FormatId::Toml, toml.as_bytes()).unwrap()).unwrap();
        assert_eq!(strip_ansi(&ht), toml);
        assert!(ht.contains("\x1b[32ma = 1 # inside\x1b[0m"));
        assert!(ht.contains("\x1b[2m# after\x1b[0m"));

        let hcl = "// top\ntext = <<EOF\na = 1\nEOF\nx = 2\n";
        let hh =
            String::from_utf8(highlight_bytes(FormatId::Hcl, hcl.as_bytes()).unwrap()).unwrap();
        assert_eq!(strip_ansi(&hh), hcl);
        assert!(hh.contains("\x1b[2m// top\x1b[0m") && hh.contains("\x1b[32ma = 1\x1b[0m"));

        let html = "<a title=\"1 > 0\" href=\"https://ex?a=1\">ok</a><![CDATA[<x>]]><script>if (a < b) {}</script>";
        let hm =
            String::from_utf8(highlight_bytes(FormatId::Html, html.as_bytes()).unwrap()).unwrap();
        assert_eq!(strip_ansi(&hm), html);
        assert!(hm.contains("\x1b[32m\"1 > 0\"\x1b[0m") && hm.contains("<![CDATA[<x>]]>"));
        assert!(hm.contains("if (a < b) {}"));

        let j5 = "{a: .5, b: +1, c: Infinity, d: -Infinity, e: NaN}";
        let hj =
            String::from_utf8(highlight_bytes(FormatId::Json5, j5.as_bytes()).unwrap()).unwrap();
        assert_eq!(strip_ansi(&hj), j5);
        for tok in [".5", "+1", "Infinity", "-Infinity", "NaN"] {
            assert!(hj.contains(&format!("\x1b[33m{tok}\x1b[0m")), "{hj}");
        }
    }
}
