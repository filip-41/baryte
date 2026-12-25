//! HCL2 identifier validation, unified iterative string/template/heredoc scanning and decoding,
//! numeric parsing, and template-safe value formatting (`no_std + alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::{vec, vec::Vec};

use crate::model::DEFAULT_MAX_DEPTH;
use crate::model::cst::driver::ValueSpec;
use crate::model::cst::layout::EditError as EE;
use crate::model::cst::tree::token_flags as TF;
use crate::model::cst::{CstLimitError, TokenKind as TK};
use crate::model::write::{write_f64_display_bytes, write_i64_bytes};

/// Decoded HCL2 numeric literal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HclNumber {
    /// Signed 64-bit integer.
    Int(i64),
    /// IEEE-754 64-bit floating-point number.
    Float(f64),
}

macro_rules! fns {
    ($($(#[$m:meta])* $vis:vis fn $name:ident ($($a:tt)*) $(-> $r:ty)? = $b:expr;)*) => {$(
        $(#[$m])* $vis fn $name ($($a)*) $(-> $r)? { $b }
    )*};
}

/// Returns `true` if `b` is an ASCII HCL2 identifier start byte.
#[inline]
pub(crate) const fn is_ident_start_ascii(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}
#[inline]
const fn is_ident_cont_ascii(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

fns!(
    /// Decodes one UTF-8 scalar value at `src[i..]` in O(1) time (inspecting at most 4 bytes).
    #[inline] pub(crate) fn next_utf8_char(src: &[u8], i: usize) -> Option<char> = match core::str::from_utf8(&src[i..(i + 4).min(src.len())]) { Ok(s) => s.chars().next(), Err(e) if e.valid_up_to() > 0 => core::str::from_utf8(&src[i..i + e.valid_up_to()]).ok()?.chars().next(), Err(_) => None };
    /// Returns `true` if `s` is a valid non-empty HCL2 identifier.
    #[must_use] pub fn is_hcl_ident(s: &str) -> bool = { let mut cs = s.chars(); let Some(f) = cs.next() else { return false }; (if f.is_ascii() { is_ident_start_ascii(f as u8) } else { f.is_alphabetic() }) && cs.all(|c| if c.is_ascii() { is_ident_cont_ascii(c as u8) } else { c.is_alphabetic() || c.is_numeric() }) };
    #[inline] pub(crate) fn step_eol_at(src: &[u8], i: usize) -> Option<usize> = if src.get(i) == Some(&b'\n') { Some(i + 1) } else if src.get(i..i + 2) == Some(b"\r\n") { Some(i + 2) } else { None };
    /// Iteratively scans an HCL2 double-quoted string starting at `src[start]`, returning `(end, has_tpl)`.
    #[inline] pub(crate) fn scan_hcl_quoted(src: &[u8], start: usize, max_d: usize) -> Result<(usize, bool), EE> = { if src.get(start) != Some(&b'"') { return Err(EE::SyntaxError); } let (mut i, lim) = (start + 1, src.len()); while i < lim { for &b in &src[i..] { if STR_SAFE[b as usize] == 0 { break; } i += 1; } if i >= lim { return Err(EE::SyntaxError); } match src[i] { b'"' => return Ok((i + 1, false)), b'\\' => i = decode_hcl_escape(src, i)?.1, b @ (b'$' | b'%') if i + 2 < lim && src[i + 1] == b && src[i + 2] == b'{' => i += 3, b'$' | b'%' if i + 1 < lim && src[i + 1] == b'{' => { let (e, _, ht) = run_str_scan(src, i, StrFrame::Quoted(false, lim), max_d)?; return Ok((e, ht)); } b'$' | b'%' => i += 1, _ => return Err(EE::SyntaxError) } } Err(EE::SyntaxError) };
    /// Iteratively scans an HCL2 heredoc starting at `src[start]`, returning `(close_hi, indented, has_tpl)`.
    pub(crate) fn scan_hcl_heredoc(src: &[u8], start: usize, max_d: usize) -> Result<(usize, bool, bool), EE> = run_str_scan(src, start, open_heredoc_frame(src, start, src.len())?, max_d);
    /// Iteratively finds the closing `}` of a `${...}` / `%{...}` template starting just after `${` / `%{`.
    pub(crate) fn scan_hcl_template_close(src: &[u8], start: usize, lim: usize, max_d: usize) -> Result<usize, EE> = Ok(run_str_scan(src, start, StrFrame::Tpl(1, lim), max_d)?.0);
    /// Parses an HCL2 numeric literal (allowing leading zeros such as `08` or `-007`).
    pub(crate) fn parse_hcl_number(raw: &[u8]) -> Result<HclNumber, EE> = { let s = core::str::from_utf8(raw).map_err(|_| EE::SyntaxError)?; if !s.contains(['.', 'e', 'E']) && let Ok(v) = s.parse::<i64>() { return Ok(HclNumber::Int(v)); } Ok(HclNumber::Float(s.parse::<f64>().map_err(|_| EE::SyntaxError)?)) };
    /// Writes an HCL2 double-quoted plain string literal into `out`, escaping quotes, backslashes, controls, and `${`/`%{` when `escape_templates` is `true`.
    pub(crate) fn write_hcl_quoted_string(s: &[u8], ascii: bool, escape_templates: bool, out: &mut Vec<u8>) = { out.push(b'"'); write_hcl_lit(s, ascii, escape_templates, out); out.push(b'"'); };
    fn write_u_esc(cp: u32, out: &mut Vec<u8>) = { const H: &[u8; 16] = b"0123456789abcdef"; let (p, n) = if cp <= 0xFFFF { (b'u', 4) } else { (b'U', 8) }; out.extend_from_slice(&[b'\\', p]); for sh in (0..n).rev() { out.push(H[((cp >> (sh * 4)) & 0xF) as usize]); } };
    fn parse_hex_u32(src: &[u8], s: usize, n: usize) -> Result<u32, EE> = { let mut v = 0u32; for &b in src.get(s..s + n).ok_or(EE::SyntaxError)? { let d = match b { b'0'..=b'9' => b - b'0', b'a'..=b'f' => b - b'a' + 10, b'A'..=b'F' => b - b'A' + 10, _ => return Err(EE::SyntaxError) }; v = (v << 4) | u32::from(d); } Ok(v) };
    fn leading_ws(line: &str, lim: usize) -> (usize, usize, bool) = { let (mut c, mut b) = (0, 0); for ch in line.chars() { if !ch.is_whitespace() { return (c, b, false); } else if lim == 0 || c < lim { b += ch.len_utf8(); } c += 1; } (c, b, true) };
    /// Formats a primitive [`ValueSpec`] as an HCL2 CST token.
    pub(crate) fn format_hcl_scalar(val: &ValueSpec) -> Result<(TK, u8, Vec<u8>), EE> = {
        let mut out = Vec::new();
        match val {
            ValueSpec::Null => Ok((TK::NULL, 0, b"null".to_vec())),
            ValueSpec::Bool(b) => Ok((TK::BOOL, 0, if *b { b"true".as_slice() } else { b"false".as_slice() }.to_vec())),
            ValueSpec::Int(v) => { write_i64_bytes(*v, &mut out); Ok((TK::NUMBER, 0, out)) }
            ValueSpec::Float(f) if f.is_finite() => { write_f64_display_bytes(*f, &mut out); Ok((TK::NUMBER, 0, out)) }
            ValueSpec::Float(_) => Err(EE::UnspellableValue),
            ValueSpec::String(s) => { write_hcl_quoted_string(s.as_bytes(), false, true, &mut out); Ok((TK::STRING, TF::DOUBLE_QUOTED, out)) }
            _ => Err(EE::InvalidTarget),
        }
    };
);

const IDENT_CONT: [u8; 256] = {
    let (mut t, mut i) = ([0u8; 256], 0);
    while i < 256 {
        t[i] = if i >= 0x80 {
            2
        } else {
            is_ident_cont_ascii(i as u8) as u8
        };
        i += 1;
    }
    t
};
const STR_SAFE: [u8; 256] = {
    let (mut t, mut i) = ([0u8; 256], 0);
    while i < 256 {
        let b = i as u8;
        t[i] = (b == b'\t' || (b >= 0x20 && !matches!(b, b'"' | b'\\' | b'$' | b'%'))) as u8;
        i += 1;
    }
    t
};

/// Scans an HCL2 identifier starting at `src[start]`, returning its exclusive end offset.
#[inline]
pub(crate) fn scan_ident_end(src: &[u8], start: usize) -> Result<Option<usize>, EE> {
    let Some(&b) = src.get(start) else {
        return Ok(None);
    };
    let mut i = start;
    if b < 0x80 {
        if !is_ident_start_ascii(b) {
            return Ok(None);
        }
        i += 1;
    } else {
        let ch = next_utf8_char(src, i).ok_or(EE::SyntaxError)?;
        if !ch.is_alphabetic() {
            return Ok(None);
        }
        i += ch.len_utf8();
    }
    for &c in &src[i..] {
        if IDENT_CONT[c as usize] != 1 {
            break;
        }
        i += 1;
    }
    while i < src.len() {
        let cls = IDENT_CONT[src[i] as usize];
        if cls == 1 {
            i += 1;
        } else if cls == 0 {
            break;
        } else {
            let ch = next_utf8_char(src, i).ok_or(EE::SyntaxError)?;
            if !(ch.is_alphabetic() || ch.is_numeric()) {
                break;
            }
            i += ch.len_utf8();
        }
    }
    Ok(Some(i))
}

/// Decodes one HCL2 backslash escape at `src[i]` (including UTF-16 surrogate pairs `\uD83D\uDE00`).
pub(crate) fn decode_hcl_escape(src: &[u8], i: usize) -> Result<(char, usize), EE> {
    match *src.get(i + 1).ok_or(EE::SyntaxError)? {
        b'n' => Ok(('\n', i + 2)),
        b'r' => Ok(('\r', i + 2)),
        b't' => Ok(('\t', i + 2)),
        b'"' => Ok(('"', i + 2)),
        b'\\' => Ok(('\\', i + 2)),
        b'u' => {
            let u1 = parse_hex_u32(src, i + 2, 4)?;
            if (0xD800..=0xDBFF).contains(&u1) {
                if src.get(i + 6..i + 8) != Some(b"\\u") {
                    return Err(EE::SyntaxError);
                }
                let u2 = parse_hex_u32(src, i + 8, 4)?;
                if !(0xDC00..=0xDFFF).contains(&u2) {
                    return Err(EE::SyntaxError);
                }
                Ok((
                    char::from_u32(0x10000 + ((u1 - 0xD800) << 10) + (u2 - 0xDC00))
                        .ok_or(EE::SyntaxError)?,
                    i + 12,
                ))
            } else if (0xDC00..=0xDFFF).contains(&u1) {
                Err(EE::SyntaxError)
            } else {
                Ok((char::from_u32(u1).ok_or(EE::SyntaxError)?, i + 6))
            }
        }
        b'U' => Ok((
            char::from_u32(parse_hex_u32(src, i + 2, 8)?).ok_or(EE::SyntaxError)?,
            i + 10,
        )),
        _ => Err(EE::SyntaxError),
    }
}

#[derive(Clone, Copy)]
enum StrFrame {
    Quoted(bool, usize),
    Tpl(usize, usize),
    Hdoc(bool, bool, usize, usize, usize),
}

fn open_heredoc_frame(src: &[u8], start: usize, limit: usize) -> Result<StrFrame, EE> {
    let ind = src.get(start + 2) == Some(&b'-');
    let ms = start + 2 + usize::from(ind);
    let me = scan_ident_end(&src[..limit], ms)?.ok_or(EE::SyntaxError)?;
    let marker = &src[ms..me];
    let mut i = step_eol_at(&src[..limit], me).ok_or(EE::SyntaxError)?;
    let body_start = i;
    while i < limit {
        let lo = i;
        while i < limit && step_eol_at(&src[..limit], i).is_none() {
            i += 1;
        }
        let (mut c, mut hi) = (lo, i);
        if ind {
            while c < hi && matches!(src[c], b' ' | b'\t') {
                c += 1;
            }
        }
        while hi > c && matches!(src[hi - 1], b' ' | b'\t') {
            hi -= 1;
        }
        if &src[c..hi] == marker {
            if step_eol_at(&src[..limit], i).is_none() {
                return Err(EE::SyntaxError);
            }
            return Ok(StrFrame::Hdoc(ind, false, lo, i, body_start));
        }
        i = step_eol_at(&src[..limit], i).ok_or(EE::SyntaxError)?;
    }
    Err(EE::SyntaxError)
}

fn run_str_scan(
    src: &[u8],
    mut i: usize,
    init: StrFrame,
    max_d: usize,
) -> Result<(usize, bool, bool), EE> {
    let (mut st, mut depth) = (vec![init], 1usize);
    let chk = |d: usize| {
        (d <= max_d)
            .then_some(())
            .ok_or(EE::Limit(CstLimitError::NodeLimitExceeded))
    };
    while let Some(frame) = st.last_mut() {
        match *frame {
            StrFrame::Quoted(ref mut ht, lim) => {
                if i >= lim {
                    return Err(EE::SyntaxError);
                }
                match src[i] {
                    b'"' => {
                        let r = *ht;
                        i += 1;
                        st.pop();
                        if st.is_empty() {
                            return Ok((i, false, r));
                        }
                    }
                    b'\\' => i = decode_hcl_escape(&src[..lim], i)?.1,
                    b @ (b'$' | b'%') if i + 2 < lim && src[i + 1] == b && src[i + 2] == b'{' => {
                        i += 3
                    }
                    b'$' | b'%' if i + 1 < lim && src[i + 1] == b'{' => {
                        *ht = true;
                        depth += 1;
                        chk(depth)?;
                        i += 2;
                        st.push(StrFrame::Tpl(1, lim));
                    }
                    b'\n' | b'\r' | 0x00..=0x08 | 0x0B | 0x0C | 0x0E..=0x1F => {
                        return Err(EE::SyntaxError);
                    }
                    _ => i += 1,
                }
            }
            StrFrame::Tpl(ref mut bd, lim) => {
                if i >= lim {
                    return Err(EE::SyntaxError);
                }
                match src[i] {
                    b'{' => {
                        *bd += 1;
                        chk(depth + *bd)?;
                        i += 1;
                    }
                    b'}' => {
                        *bd -= 1;
                        i += 1;
                        if *bd == 0 {
                            st.pop();
                            depth = depth.saturating_sub(1);
                            if st.is_empty() {
                                return Ok((i, false, true));
                            }
                            if let Some(StrFrame::Hdoc(.., cur)) = st.last_mut() {
                                *cur = i;
                            }
                        }
                    }
                    b'"' => {
                        depth += 1;
                        chk(depth)?;
                        i += 1;
                        st.push(StrFrame::Quoted(false, lim));
                    }
                    b'<' if i + 1 < lim && src[i + 1] == b'<' => {
                        depth += 1;
                        chk(depth)?;
                        st.push(open_heredoc_frame(src, i, lim)?);
                    }
                    b'#' => {
                        while i < lim && src[i] != b'\n' {
                            i += 1;
                        }
                    }
                    b'/' if i + 1 < lim && src[i + 1] == b'/' => {
                        i += 2;
                        while i < lim && src[i] != b'\n' {
                            i += 1;
                        }
                    }
                    b'/' if i + 1 < lim && src[i + 1] == b'*' => {
                        i += 2;
                        let mut ok = false;
                        while i + 1 < lim {
                            if src[i] == b'*' && src[i + 1] == b'/' {
                                i += 2;
                                ok = true;
                                break;
                            }
                            i += 1;
                        }
                        if !ok {
                            return Err(EE::SyntaxError);
                        }
                    }
                    _ => i += 1,
                }
            }
            StrFrame::Hdoc(ind, ref mut ht, bend, chi, ref mut cur) => {
                if *cur >= bend {
                    let res = (chi, ind, *ht);
                    i = chi;
                    st.pop();
                    depth = depth.saturating_sub(1);
                    if st.is_empty() {
                        return Ok(res);
                    }
                } else {
                    let ch = src[*cur];
                    if matches!(ch, b'$' | b'%')
                        && *cur + 2 < bend
                        && src[*cur + 1] == ch
                        && src[*cur + 2] == b'{'
                    {
                        *cur += 3;
                    } else if matches!(ch, b'$' | b'%') && *cur + 1 < bend && src[*cur + 1] == b'{'
                    {
                        *ht = true;
                        depth += 1;
                        chk(depth)?;
                        i = *cur + 2;
                        st.push(StrFrame::Tpl(1, bend));
                    } else {
                        *cur += 1;
                    }
                }
            }
        }
    }
    Err(EE::SyntaxError)
}

/// Decodes a validated HCL2 double-quoted string token (`"..."`) into UTF-8.
pub fn decode_hcl_string(raw: &[u8]) -> Result<Cow<'_, str>, EE> {
    if raw.len() < 2 || raw[0] != b'"' || raw[raw.len() - 1] != b'"' {
        return Err(EE::SyntaxError);
    }
    let body = &raw[1..raw.len() - 1];
    let bs = core::str::from_utf8(body).map_err(|_| EE::SyntaxError)?;
    if !body.contains(&b'\\') && !body.contains(&b'$') && !body.contains(&b'%') {
        return Ok(Cow::Borrowed(bs));
    }
    let (mut out, mut i) = (String::with_capacity(body.len()), 0);
    while i < body.len() {
        match body[i] {
            b'\\' => {
                let (ch, n) = decode_hcl_escape(body, i)?;
                out.push(ch);
                i = n;
            }
            b @ (b'$' | b'%') if body.get(i + 1) == Some(&b) && body.get(i + 2) == Some(&b'{') => {
                out.push(b as char);
                out.push('{');
                i += 3;
            }
            b'$' | b'%' if body.get(i + 1) == Some(&b'{') => {
                let e = scan_hcl_template_close(body, i + 2, body.len(), DEFAULT_MAX_DEPTH)?;
                out.push_str(&bs[i..e]);
                i = e;
            }
            b @ (b'$' | b'%') => {
                out.push(b as char);
                i += 1;
            }
            _ => {
                let n = body[i..]
                    .iter()
                    .position(|&c| matches!(c, b'\\' | b'$' | b'%'))
                    .map_or(body.len(), |r| i + r);
                out.push_str(&bs[i..n]);
                i = n;
            }
        }
    }
    Ok(Cow::Owned(out))
}

/// Decodes a validated HCL2 heredoc token (`<<EOF\n...\nEOF` or `<<-EOF\n...\n  EOF`) into its
/// evaluated UTF-8 string value, preserving literal backslashes, template scopes, blank-whitespace
/// lines, and common-whitespace stripping for `<<-` indented heredocs.
pub fn decode_hcl_heredoc(raw: &[u8]) -> Result<String, EE> {
    if !raw.starts_with(b"<<") {
        return Err(EE::SyntaxError);
    }
    let ind = raw.get(2) == Some(&b'-');
    let bs = raw
        .iter()
        .position(|&b| b == b'\n')
        .ok_or(EE::SyntaxError)?
        + 1;
    let tr = raw
        .strip_suffix(b"\r\n")
        .or_else(|| raw.strip_suffix(b"\n"))
        .unwrap_or(raw);
    let last_nl = tr
        .iter()
        .rposition(|&b| b == b'\n')
        .ok_or(EE::SyntaxError)?;
    let body = &raw[bs..(last_nl + 1).max(bs)];
    let bstr = core::str::from_utf8(body).map_err(|_| EE::SyntaxError)?;
    if bstr.is_empty() {
        return Ok(String::new());
    }
    let lbounds = |p: usize| {
        let nl = body[p..]
            .iter()
            .position(|&b| b == b'\n')
            .map_or(body.len(), |r| p + r);
        (
            nl,
            if nl > p && body[nl - 1] == b'\r' {
                nl - 1
            } else {
                nl
            },
        )
    };
    let min_ind = if ind {
        let (mut m, mut p) = (usize::MAX, 0);
        while p < body.len() {
            let (mut nl, hi) = lbounds(p);
            let (ws, _, blank) = leading_ws(&bstr[p..hi], 0);
            if !blank {
                m = m.min(ws);
            }
            let mut q = p;
            while q < nl {
                let ch = body[q];
                if matches!(ch, b'$' | b'%')
                    && q + 2 < body.len()
                    && body[q + 1] == ch
                    && body[q + 2] == b'{'
                {
                    q += 3;
                } else if matches!(ch, b'$' | b'%') && q + 1 < body.len() && body[q + 1] == b'{' {
                    q = scan_hcl_template_close(body, q + 2, body.len(), DEFAULT_MAX_DEPTH)?;
                    if q > nl {
                        nl = lbounds(q).0;
                    }
                } else {
                    q += 1;
                }
            }
            p = (nl + 1).min(body.len());
        }
        if m == usize::MAX { 0 } else { m }
    } else {
        0
    };
    let (mut out, mut i, mut sol) = (String::with_capacity(body.len()), 0, true);
    while i < body.len() {
        if sol {
            if min_ind > 0 {
                let (_, hi) = lbounds(i);
                let (_, s, blank) = leading_ws(&bstr[i..hi], min_ind);
                if !blank {
                    i += s;
                }
            }
            sol = false;
            if i >= body.len() {
                break;
            }
        }
        match body[i] {
            b'\r' if body.get(i + 1) == Some(&b'\n') => {
                out.push('\n');
                i += 2;
                sol = true;
            }
            b'\r' => {
                out.push('\r');
                i += 1;
            }
            b'\n' => {
                out.push('\n');
                i += 1;
                sol = true;
            }
            b @ (b'$' | b'%') if body.get(i + 1) == Some(&b) && body.get(i + 2) == Some(&b'{') => {
                out.push(b as char);
                out.push('{');
                i += 3;
            }
            b'$' | b'%' if body.get(i + 1) == Some(&b'{') => {
                let e = scan_hcl_template_close(body, i + 2, body.len(), DEFAULT_MAX_DEPTH)?;
                for (k, part) in bstr[i..e].split("\r\n").enumerate() {
                    if k > 0 {
                        out.push('\n');
                    }
                    out.push_str(part);
                }
                i = e;
            }
            b @ (b'$' | b'%') => {
                out.push(b as char);
                i += 1;
            }
            _ => {
                let n = body[i..]
                    .iter()
                    .position(|&c| matches!(c, b'$' | b'%' | b'\n' | b'\r'))
                    .map_or(body.len(), |r| i + r);
                out.push_str(&bstr[i..n]);
                i = n;
            }
        }
    }
    Ok(out)
}

fn write_hcl_lit(s: &[u8], ascii: bool, esc_tpl: bool, out: &mut Vec<u8>) {
    let mut i = 0;
    while i < s.len() {
        match s[i] {
            b'"' => out.extend_from_slice(b"\\\""),
            b'\\' => out.extend_from_slice(b"\\\\"),
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\t' => out.extend_from_slice(b"\\t"),
            b @ (b'$' | b'%') if esc_tpl && s.get(i + 1) == Some(&b'{') => {
                out.push(b);
                out.push(b);
            }
            b @ (0x00..=0x1F | 0x7F) => write_u_esc(u32::from(b), out),
            b @ 0x20..=0x7E => out.push(b),
            b => {
                if let Some(ch) = next_utf8_char(s, i) {
                    if ascii {
                        write_u_esc(ch as u32, out);
                    } else {
                        out.extend_from_slice(&s[i..i + ch.len_utf8()]);
                    }
                    i += ch.len_utf8();
                    continue;
                }
                write_u_esc(u32::from(b), out);
            }
        }
        i += 1;
    }
}

/// Writes an HCL2 double-quoted string containing live `${...}` / `%{...}` templates, emitting
/// balanced template spans verbatim (without escaping inner `"`) while escaping literal segments.
pub(crate) fn write_hcl_template_string(s: &[u8], ascii: bool, out: &mut Vec<u8>) {
    out.push(b'"');
    let mut i = 0;
    while i < s.len() {
        let b = s[i];
        if matches!(b, b'$' | b'%') && s.get(i + 1) == Some(&b'{') {
            if let Ok(end) = scan_hcl_template_close(s, i + 2, s.len(), DEFAULT_MAX_DEPTH)
                && !s[i..end].iter().any(|&c| {
                    matches!(
                        c,
                        b'\n' | b'\r' | 0x00..=0x08 | 0x0B | 0x0C | 0x0E..=0x1F | 0x7F
                    )
                })
                && (!ascii || s[i..end].is_ascii())
            {
                out.extend_from_slice(&s[i..end]);
                i = end;
            } else {
                out.extend_from_slice(&[b, b, b'{']);
                i += 2;
            }
        } else {
            let n = s[i..]
                .windows(2)
                .position(|w| w == b"${" || w == b"%{")
                .map_or(s.len(), |r| i + r);
            if n < s.len() && n > i && s[n - 1] == s[n] {
                write_hcl_lit(&s[i..n - 1], ascii, true, out);
                write_u_esc(u32::from(s[n - 1]), out);
            } else {
                write_hcl_lit(&s[i..n], ascii, true, out);
            }
            i = n;
        }
    }
    out.push(b'"');
}
