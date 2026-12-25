//! HCL2 identifier validation, unified iterative string/template/heredoc scanning and decoding,
//! numeric parsing, and template-safe value formatting (`no_std + alloc`, `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::{vec, vec::Vec};

use crate::model::DEFAULT_MAX_DEPTH;
use crate::model::cst::driver::ValueSpec;
use crate::model::cst::helpers::{
    decode_unicode_escape, next_utf8_char, parse_hex_u32, write_escaped_u_str,
};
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
    /// Returns `true` if `s` is a valid non-empty HCL2 identifier.
    #[must_use] pub fn is_hcl_ident(s: &str) -> bool = { let mut cs = s.chars(); let Some(f) = cs.next() else { return false }; (if f.is_ascii() { is_ident_start_ascii(f as u8) } else { f.is_alphabetic() }) && cs.all(|c| if c.is_ascii() { is_ident_cont_ascii(c as u8) } else { c.is_alphabetic() || c.is_numeric() }) };
    #[inline] pub(crate) fn step_eol_at(src: &[u8], i: usize) -> Option<usize> = if src.get(i) == Some(&b'\n') { Some(i + 1) } else if src.get(i..i + 2) == Some(b"\r\n") { Some(i + 2) } else { None };
    /// Iteratively scans an HCL2 double-quoted string starting at `src[start]`, returning `(end, has_tpl)`.
    #[inline] pub(crate) fn scan_hcl_quoted_budgeted(src: &[u8], start: usize, max_d: usize, budget: &mut usize) -> Result<(usize, bool), EE> = {
        if src.get(start) != Some(&b'"') { return Err(EE::SyntaxError); }
        let (mut i, lim) = (start + 1, src.len());
        while i < lim {
            let (chunks, _) = src[i..].as_chunks::<8>();
            for &chunk in chunks {
                if swar_has_hcl_str_special(u64::from_ne_bytes(chunk)) {
                    break;
                }
                i += 8;
            }
            for &b in &src[i..] {
                if STR_SAFE[b as usize] == 0 { break; }
                i += 1;
            }
            if i >= lim { return Err(EE::SyntaxError); }
            match src[i] {
                b'"' => return Ok((i + 1, false)),
                b'\\' => i = decode_hcl_escape(src, i)?.1,
                b @ (b'$' | b'%') if i + 2 < lim && src[i + 1] == b && src[i + 2] == b'{' => i += 3,
                b'$' | b'%' if i + 1 < lim && src[i + 1] == b'{' => {
                    let (e, _, ht) = run_str_scan(src, i, StrFrame::Quoted(false, lim), max_d, budget)?;
                    return Ok((e, ht));
                }
                b'$' | b'%' => i += 1,
                _ => return Err(EE::SyntaxError),
            }
        }
        Err(EE::SyntaxError)
    };
    /// Iteratively scans an HCL2 heredoc starting at `src[start]`, returning `(close_hi, indented, has_tpl)`.
    pub(crate) fn scan_hcl_heredoc_budgeted(src: &[u8], start: usize, max_d: usize, budget: &mut usize) -> Result<(usize, bool, bool), EE> = { let frame = open_heredoc_frame(src, start, src.len(), budget)?; run_str_scan(src, start, frame, max_d, budget) };
    /// Iteratively finds the closing `}` of a `${...}` / `%{...}` template starting just after `${` / `%{`.
    pub(crate) fn scan_hcl_template_close(src: &[u8], start: usize, lim: usize, max_d: usize) -> Result<usize, EE> = { let mut budget = lim.saturating_sub(start).saturating_mul(4).max(64 * 1024); scan_hcl_template_close_budgeted(src, start, lim, max_d, &mut budget) };
    /// Parses an HCL2 numeric literal (allowing leading zeros such as `08` or `-007`).
    pub(crate) fn parse_hcl_number(raw: &[u8]) -> Result<HclNumber, EE> = { let s = core::str::from_utf8(raw).map_err(|_| EE::SyntaxError)?; if !s.contains(['.', 'e', 'E']) && let Ok(v) = s.parse::<i64>() { return Ok(HclNumber::Int(v)); } Ok(HclNumber::Float(s.parse::<f64>().map_err(|_| EE::SyntaxError)?)) };
    /// Writes an HCL2 double-quoted plain string literal into `out`, escaping quotes, backslashes, controls, and `${`/`%{` when `escape_templates` is `true`.
    pub(crate) fn write_hcl_quoted_string(s: &[u8], ascii: bool, escape_templates: bool, out: &mut Vec<u8>) = { out.push(b'"'); write_hcl_lit(s, ascii, escape_templates, out); out.push(b'"'); };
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

#[inline(always)]
const fn swar_has_zero(v: u64) -> u64 {
    v.wrapping_sub(0x0101_0101_0101_0101) & !v & 0x8080_8080_8080_8080
}

#[inline(always)]
const fn swar_has_hcl_str_special(w: u64) -> bool {
    let ctrl = w.wrapping_sub(0x2020_2020_2020_2020) & !w & 0x8080_8080_8080_8080;
    let q = swar_has_zero(w ^ 0x2222_2222_2222_2222);
    let bs = swar_has_zero(w ^ 0x5C5C_5C5C_5C5C_5C5C);
    // `$` (0x24) and `%` (0x25) differ only in bit 0.
    let tpl = swar_has_zero((w & !0x0101_0101_0101_0101) ^ 0x2424_2424_2424_2424);
    (ctrl | q | bs | tpl) != 0
}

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
            if c < 0x80 {
                return Ok(Some(i));
            }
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
            let (ch, step) = decode_unicode_escape(src, i)?;
            Ok((ch, i + step))
        }
        b'U' => Ok((
            char::from_u32(parse_hex_u32(&src[i + 2..], 8).ok_or(EE::SyntaxError)?)
                .ok_or(EE::SyntaxError)?,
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

fn open_heredoc_frame(
    src: &[u8],
    start: usize,
    limit: usize,
    budget: &mut usize,
) -> Result<StrFrame, EE> {
    let ind = src.get(start + 2) == Some(&b'-');
    let ms = start + 2 + usize::from(ind);
    let me = scan_ident_end(&src[..limit], ms)?.ok_or(EE::SyntaxError)?;
    let marker = &src[ms..me];
    let mut i = step_eol_at(&src[..limit], me).ok_or(EE::SyntaxError)?;
    let body_start = i;
    while i < limit {
        let lo = i;
        let rel = memchr::memchr(b'\n', &src[lo..limit]).ok_or(EE::SyntaxError)?;
        let nl = lo + rel;
        let line_end = nl - usize::from(nl > lo && src[nl - 1] == b'\r');
        let next_i = nl + 1;
        let step = next_i - lo;
        if step > *budget {
            return Err(EE::Limit(CstLimitError::NodeLimitExceeded));
        }
        *budget -= step;
        let (mut c, mut hi) = (lo, line_end);
        if ind {
            while c < hi && matches!(src[c], b' ' | b'\t') {
                c += 1;
            }
        }
        while hi > c && matches!(src[hi - 1], b' ' | b'\t') {
            hi -= 1;
        }
        if &src[c..hi] == marker {
            return Ok(StrFrame::Hdoc(ind, false, lo, line_end, body_start));
        }
        i = next_i;
    }
    Err(EE::SyntaxError)
}

fn scan_hcl_template_close_budgeted(
    src: &[u8],
    start: usize,
    lim: usize,
    max_d: usize,
    budget: &mut usize,
) -> Result<usize, EE> {
    let mut i = start;
    let res = run_str_scan_at(src, &mut i, StrFrame::Tpl(1, lim), max_d, budget);
    let scanned = i.saturating_sub(start).max(1);
    *budget = budget.saturating_sub(scanned);
    Ok(res?.0)
}

fn run_str_scan(
    src: &[u8],
    mut i: usize,
    init: StrFrame,
    max_d: usize,
    budget: &mut usize,
) -> Result<(usize, bool, bool), EE> {
    run_str_scan_at(src, &mut i, init, max_d, budget)
}

fn run_str_scan_at(
    src: &[u8],
    i_ref: &mut usize,
    init: StrFrame,
    max_d: usize,
    budget: &mut usize,
) -> Result<(usize, bool, bool), EE> {
    let mut i = *i_ref;
    let (mut st, mut depth) = (vec![init], 1usize);
    let chk = |d: usize| {
        (d <= max_d)
            .then_some(())
            .ok_or(EE::Limit(CstLimitError::NodeLimitExceeded))
    };
    let res = loop {
        let Some(frame) = st.last_mut() else {
            break Err(EE::SyntaxError);
        };
        match *frame {
            StrFrame::Quoted(ref mut ht, lim) => {
                if i >= lim {
                    break Err(EE::SyntaxError);
                }
                match src[i] {
                    b'"' => {
                        let r = *ht;
                        i += 1;
                        st.pop();
                        if st.is_empty() {
                            break Ok((i, false, r));
                        }
                    }
                    b'\\' => match decode_hcl_escape(&src[..lim], i) {
                        Ok((_, next)) => i = next,
                        Err(e) => break Err(e),
                    },
                    b @ (b'$' | b'%') if i + 2 < lim && src[i + 1] == b && src[i + 2] == b'{' => {
                        i += 3
                    }
                    b'$' | b'%' if i + 1 < lim && src[i + 1] == b'{' => {
                        *ht = true;
                        depth += 1;
                        if let Err(e) = chk(depth) {
                            break Err(e);
                        }
                        i += 2;
                        st.push(StrFrame::Tpl(1, lim));
                    }
                    b'\n' | b'\r' | 0x00..=0x08 | 0x0B | 0x0C | 0x0E..=0x1F => {
                        break Err(EE::SyntaxError);
                    }
                    _ => i += 1,
                }
            }
            StrFrame::Tpl(ref mut bd, lim) => {
                if i >= lim {
                    break Err(EE::SyntaxError);
                }
                match src[i] {
                    b'{' => {
                        *bd += 1;
                        if let Err(e) = chk(depth + *bd) {
                            break Err(e);
                        }
                        i += 1;
                    }
                    b'}' => {
                        *bd -= 1;
                        i += 1;
                        if *bd == 0 {
                            st.pop();
                            depth = depth.saturating_sub(1);
                            if st.is_empty() {
                                break Ok((i, false, true));
                            }
                            if let Some(StrFrame::Hdoc(.., cur)) = st.last_mut() {
                                *cur = i;
                            }
                        }
                    }
                    b'"' => {
                        depth += 1;
                        if let Err(e) = chk(depth) {
                            break Err(e);
                        }
                        i += 1;
                        st.push(StrFrame::Quoted(false, lim));
                    }
                    b'<' if i + 1 < lim && src[i + 1] == b'<' => {
                        depth += 1;
                        if let Err(e) = chk(depth) {
                            break Err(e);
                        }
                        match open_heredoc_frame(src, i, lim, budget) {
                            Ok(f) => st.push(f),
                            Err(e) => break Err(e),
                        }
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
                            break Err(EE::SyntaxError);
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
                        break Ok(res);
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
                        if let Err(e) = chk(depth) {
                            break Err(e);
                        }
                        i = *cur + 2;
                        st.push(StrFrame::Tpl(1, bend));
                    } else {
                        *cur += 1;
                    }
                }
            }
        }
    };
    *i_ref = i;
    res
}

/// Decodes a validated HCL2 double-quoted string token (`"..."`) into UTF-8.
pub fn decode_hcl_string(raw: &[u8]) -> Result<Cow<'_, str>, EE> {
    decode_hcl_string_preserving_tpl(raw, false)
}

/// Decodes a validated HCL2 double-quoted string token, optionally keeping `$${` / `%%{`
/// escapes intact so strings mixing live templates and escaped literals round-trip safely.
pub(crate) fn decode_hcl_string_preserving_tpl(
    raw: &[u8],
    preserve_tpl_esc: bool,
) -> Result<Cow<'_, str>, EE> {
    if raw.len() < 2 || raw[0] != b'"' || raw[raw.len() - 1] != b'"' {
        return Err(EE::SyntaxError);
    }
    let body = &raw[1..raw.len() - 1];
    let bs = core::str::from_utf8(body).map_err(|_| EE::SyntaxError)?;
    if memchr::memchr3(b'\\', b'$', b'%', body).is_none() {
        return Ok(Cow::Borrowed(bs));
    }
    let (mut out, mut i) = (String::with_capacity(body.len()), 0);
    while i < body.len() {
        match body[i] {
            b'\\' => {
                let (ch, n) = decode_hcl_escape(body, i)?;
                if preserve_tpl_esc {
                    if ch == '{'
                        && let Some(&prev) = out.as_bytes().last()
                        && matches!(prev, b'$' | b'%')
                    {
                        out.push(prev as char);
                    }
                    out.push(ch);
                    if matches!(ch, '$' | '%') && body.get(n) == Some(&b'{') {
                        out.push(ch);
                    }
                } else {
                    out.push(ch);
                }
                i = n;
            }
            b @ (b'$' | b'%') if body.get(i + 1) == Some(&b) && body.get(i + 2) == Some(&b'{') => {
                if preserve_tpl_esc {
                    out.push(b as char);
                }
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
    decode_hcl_heredoc_preserving_tpl(raw, false)
}

/// Decodes a validated HCL2 heredoc token, optionally keeping `$${` / `%%{` escapes intact.
pub(crate) fn decode_hcl_heredoc_preserving_tpl(
    raw: &[u8],
    preserve_tpl_esc: bool,
) -> Result<String, EE> {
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
                if preserve_tpl_esc {
                    out.push(b as char);
                }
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
    write_escaped_u_str(s, ascii, false, esc_tpl, out);
}

/// Writes an HCL2 double-quoted string containing live `${...}` / `%{...}` templates, emitting
/// balanced template spans verbatim (without escaping inner `"`) while preserving `$${` / `%%{`
/// escapes and bounding unclosed template rescans to O(N).
pub(crate) fn write_hcl_template_string(s: &[u8], ascii: bool, out: &mut Vec<u8>) {
    out.push(b'"');
    let mut scan_budget = s.len().saturating_mul(2).max(1024);
    let mut line_end = 0usize;
    let mut i = 0;
    while i < s.len() {
        let b = s[i];
        if matches!(b, b'$' | b'%') && s.get(i + 1) == Some(&b) && s.get(i + 2) == Some(&b'{') {
            out.extend_from_slice(&[b, b, b'{']);
            i += 3;
        } else if matches!(b, b'$' | b'%') && s.get(i + 1) == Some(&b'{') {
            let mut emitted_tpl = false;
            if scan_budget > 0 {
                if i >= line_end {
                    line_end = s[i..]
                        .iter()
                        .position(|&c| matches!(c, b'\n' | b'\r'))
                        .map_or(s.len(), |r| i + r);
                }
                if let Ok(end) = scan_hcl_template_close_budgeted(
                    s,
                    i + 2,
                    line_end,
                    DEFAULT_MAX_DEPTH,
                    &mut scan_budget,
                ) && !s[i..end].iter().any(|&c| {
                    matches!(
                        c,
                        b'\n' | b'\r' | 0x00..=0x08 | 0x0B | 0x0C | 0x0E..=0x1F | 0x7F
                    )
                }) && (!ascii || s[i..end].is_ascii())
                {
                    out.extend_from_slice(&s[i..end]);
                    i = end;
                    emitted_tpl = true;
                }
            }
            if !emitted_tpl {
                out.extend_from_slice(&[b, b, b'{']);
                i += 2;
            }
        } else {
            let mut n = i + 1;
            while n < s.len() {
                let c = s[n];
                if matches!(c, b'$' | b'%')
                    && (s.get(n + 1) == Some(&b'{')
                        || (s.get(n + 1) == Some(&c) && s.get(n + 2) == Some(&b'{')))
                {
                    break;
                }
                n += 1;
            }
            write_hcl_lit(&s[i..n], ascii, false, out);
            i = n;
        }
    }
    out.push(b'"');
}
