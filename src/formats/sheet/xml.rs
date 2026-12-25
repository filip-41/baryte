//! Compact zero-dependency streaming XML 1.0 pull-scanner and escaping helpers for OOXML and ODF.
//!
//! Tracks exact byte spans of start/end/self-closing tags so surgical patchers can splice edits
//! directly into original worksheet or `content.xml` buffers without re-serializing untouched XML.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use super::SheetError;

/// Parsed XML attribute borrowing the raw value slice from the input buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct XmlAttr<'a> {
    /// Full qualified name (e.g. `r:id`, `office:value-type`, `t`).
    pub name: &'a str,
    /// Unquoted raw attribute value (may still contain XML entity references).
    pub raw_value: &'a str,
    /// Byte start offset of the attribute value (inside quotes).
    pub val_start: usize,
    /// Byte end offset of the attribute value (before closing quote).
    pub val_end: usize,
}

impl<'a> XmlAttr<'a> {
    /// Local name with any namespace prefix stripped (`office:value` -> `value`).
    #[inline]
    #[must_use]
    pub fn local_name(&self) -> &'a str {
        xml_local_name(self.name)
    }

    /// Returns the decoded attribute value as an owned `String`.
    pub fn decode(&self) -> Result<String, SheetError> {
        let mut s = String::new();
        unescape_xml_append(self.raw_value, &mut s)?;
        Ok(s)
    }
}

/// Event yielded by [`XmlScanner::next_event`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum XmlEvent<'a> {
    /// Opening tag `<name ...>` (or `<name .../>` when `self_closing == true`).
    Start {
        name: &'a str,
        attrs: Vec<XmlAttr<'a>>,
        self_closing: bool,
        start: usize,
        end: usize,
    },
    /// Closing tag `</name>`.
    End {
        name: &'a str,
        start: usize,
        end: usize,
    },
    /// Character data between tags (raw slice, may contain entities) or CDATA payload.
    Text {
        raw: &'a str,
        is_cdata: bool,
        start: usize,
        end: usize,
    },
    /// End of input.
    Eof,
}

/// Streaming byte-span-preserving XML pull scanner with strict nesting-depth and DTD protection.
pub(crate) struct XmlScanner<'a> {
    src: &'a str,
    pos: usize,
    open_tags: Vec<&'a str>,
    max_depth: usize,
}

impl<'a> XmlScanner<'a> {
    /// Creates a new scanner over UTF-8 XML bytes (stripping a leading UTF-8 BOM if present).
    pub fn new(raw: &'a [u8], max_depth: usize) -> Result<Self, SheetError> {
        let src = core::str::from_utf8(raw)
            .map_err(|_| SheetError::InvalidXml("XML payload is not valid UTF-8"))?;
        Ok(Self {
            src,
            pos: usize::from(src.starts_with('\u{FEFF}')) * 3,
            open_tags: Vec::new(),
            max_depth: max_depth.max(1),
        })
    }

    /// Current element nesting depth (incremented on non-self-closing `Start`, decremented on `End`).
    #[inline]
    #[must_use]
    pub fn depth(&self) -> usize {
        self.open_tags.len()
    }

    /// Returns the next [`XmlEvent`].
    pub fn next_event(&mut self) -> Result<XmlEvent<'a>, SheetError> {
        let bytes = self.src.as_bytes();
        loop {
            if self.pos >= bytes.len() {
                if !self.open_tags.is_empty() {
                    return Err(SheetError::InvalidXml("unclosed XML element at EOF"));
                }
                return Ok(XmlEvent::Eof);
            }
            if bytes[self.pos] != b'<' {
                let start = self.pos;
                self.pos =
                    memchr::memchr(b'<', &bytes[self.pos..]).map_or(bytes.len(), |r| self.pos + r);
                return Ok(XmlEvent::Text {
                    raw: &self.src[start..self.pos],
                    is_cdata: false,
                    start,
                    end: self.pos,
                });
            }

            let tag_start = self.pos;
            let rest = &bytes[self.pos..];
            if rest.starts_with(b"<!--") {
                self.skip_delim(4, b"-->", "unterminated XML comment")?;
                continue;
            }
            if rest.starts_with(b"<![CDATA[") {
                let text_start = self.pos + 9;
                let end_rel = find_bytes(&rest[9..], b"]]>")
                    .ok_or(SheetError::InvalidXml("unterminated CDATA section"))?;
                self.pos = text_start + end_rel + 3;
                return Ok(XmlEvent::Text {
                    raw: &self.src[text_start..text_start + end_rel],
                    is_cdata: true,
                    start: tag_start,
                    end: self.pos,
                });
            }
            if rest.starts_with(b"<?") {
                self.skip_delim(2, b"?>", "unterminated XML PI")?;
                continue;
            }
            if rest.starts_with(b"<!DOCTYPE") || rest.starts_with(b"<!doctype") {
                self.pos += 9;
                let (mut quote, mut closed) = (0u8, false);
                while self.pos < bytes.len() {
                    let b = bytes[self.pos];
                    self.pos += 1;
                    if quote != 0 {
                        if b == quote {
                            quote = 0;
                        }
                    } else if b == b'"' || b == b'\'' {
                        quote = b;
                    } else if b == b'[' {
                        return Err(SheetError::InvalidXml(
                            "XML DOCTYPE internal subset is forbidden",
                        ));
                    } else if b == b'>' {
                        closed = true;
                        break;
                    }
                }
                if !closed {
                    return Err(SheetError::InvalidXml("unterminated XML DOCTYPE"));
                }
                continue;
            }
            if rest.starts_with(b"</") {
                self.pos += 2;
                let name = self.read_name()?;
                self.skip_ws();
                if bytes.get(self.pos) != Some(&b'>') {
                    return Err(SheetError::InvalidXml("expected '>' in closing tag"));
                }
                self.pos += 1;
                if self.open_tags.pop() != Some(name) {
                    return Err(SheetError::InvalidXml("mismatched XML closing tag"));
                }
                return Ok(XmlEvent::End {
                    name,
                    start: tag_start,
                    end: self.pos,
                });
            }
            self.pos += 1;
            let name = self.read_name()?;
            let mut attrs = Vec::new();
            let self_closing = loop {
                self.skip_ws();
                match bytes.get(self.pos) {
                    None => return Err(SheetError::InvalidXml("unterminated start tag")),
                    Some(&b'>') => {
                        self.pos += 1;
                        break false;
                    }
                    Some(&b'/') => {
                        if bytes.get(self.pos + 1) != Some(&b'>') {
                            return Err(SheetError::InvalidXml("expected '/>' in empty tag"));
                        }
                        self.pos += 2;
                        break true;
                    }
                    _ => {
                        let aname = self.read_name()?;
                        self.skip_ws();
                        if bytes.get(self.pos) != Some(&b'=') {
                            return Err(SheetError::InvalidXml(
                                "expected '=' after attribute name",
                            ));
                        }
                        self.pos += 1;
                        self.skip_ws();
                        let Some(&q @ (b'"' | b'\'')) = bytes.get(self.pos) else {
                            return Err(SheetError::InvalidXml("attribute value must be quoted"));
                        };
                        self.pos += 1;
                        let val_start = self.pos;
                        let rel = memchr::memchr(q, &bytes[self.pos..])
                            .ok_or(SheetError::InvalidXml("unterminated attribute value"))?;
                        let val_end = val_start + rel;
                        self.pos = val_end + 1;
                        attrs.push(XmlAttr {
                            name: aname,
                            raw_value: &self.src[val_start..val_end],
                            val_start,
                            val_end,
                        });
                    }
                }
            };
            if !self_closing {
                if self.open_tags.len() >= self.max_depth {
                    return Err(SheetError::LimitExceeded("XML nesting depth exceeded"));
                }
                self.open_tags.push(name);
            }
            return Ok(XmlEvent::Start {
                name,
                attrs,
                self_closing,
                start: tag_start,
                end: self.pos,
            });
        }
    }

    fn skip_delim(
        &mut self,
        prefix_len: usize,
        end_pat: &[u8],
        err: &'static str,
    ) -> Result<(), SheetError> {
        let end_rel = find_bytes(&self.src.as_bytes()[self.pos + prefix_len..], end_pat)
            .ok_or(SheetError::InvalidXml(err))?;
        self.pos += prefix_len + end_rel + end_pat.len();
        Ok(())
    }

    #[inline]
    fn skip_ws(&mut self) {
        let b = self.src.as_bytes();
        while self.pos < b.len() && is_xml_ws(b[self.pos]) {
            self.pos += 1;
        }
    }

    fn read_name(&mut self) -> Result<&'a str, SheetError> {
        let (b, start) = (self.src.as_bytes(), self.pos);
        while self.pos < b.len()
            && !is_xml_ws(b[self.pos])
            && !matches!(b[self.pos], b'>' | b'/' | b'=' | b'<' | b'"' | b'\'')
        {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(SheetError::InvalidXml("empty XML tag or attribute name"));
        }
        Ok(&self.src[start..self.pos])
    }
}

#[inline]
pub(crate) const fn is_xml_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

#[inline]
pub(crate) fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let (&first, mut off) = (needle.first()?, 0usize);
    while off + needle.len() <= haystack.len() {
        let pos = off + memchr::memchr(first, &haystack[off..])?;
        if haystack.get(pos..pos + needle.len()) == Some(needle) {
            return Some(pos);
        }
        off = pos + 1;
    }
    None
}

/// Strips an optional XML namespace prefix (`r:id` -> `id`).
#[inline]
#[must_use]
pub(crate) fn xml_local_name(name: &str) -> &str {
    match name.as_bytes().iter().position(|&b| b == b':') {
        Some(idx) => &name[idx + 1..],
        None => name,
    }
}

/// Returns the optional XML namespace prefix including trailing `:` (`x:row` -> `"x:"`, `row` -> `""`).
#[inline]
#[must_use]
pub(crate) fn xml_prefix(name: &str) -> &str {
    match name.as_bytes().iter().position(|&b| b == b':') {
        Some(idx) => &name[..=idx],
        None => "",
    }
}

/// Finds an attribute by exact name or local name.
#[inline]
#[must_use]
pub(crate) fn find_attr<'a>(attrs: &[XmlAttr<'a>], exact: &str) -> Option<XmlAttr<'a>> {
    attrs
        .iter()
        .copied()
        .find(|a| a.name == exact || a.local_name() == exact)
}

/// Decodes an optional attribute by name or local name.
pub(crate) fn attr_opt(attrs: &[XmlAttr<'_>], name: &str) -> Result<Option<String>, SheetError> {
    find_attr(attrs, name).map(|a| a.decode()).transpose()
}

/// Decodes an attribute by name or local name, defaulting to empty string when absent.
pub(crate) fn attr_str(attrs: &[XmlAttr<'_>], name: &str) -> Result<String, SheetError> {
    Ok(attr_opt(attrs, name)?.unwrap_or_default())
}

/// Parses an optional `u32` attribute by name or local name.
#[inline]
pub(crate) fn attr_u32(attrs: &[XmlAttr<'_>], name: &str) -> Option<u32> {
    find_attr(attrs, name)
        .and_then(|a| a.decode().ok())
        .and_then(|s| s.trim().parse::<u32>().ok())
}

/// Appends XML text or CDATA payload into `out`.
#[inline]
pub(crate) fn append_xml_text(
    raw: &str,
    is_cdata: bool,
    out: &mut String,
) -> Result<(), SheetError> {
    if is_cdata {
        out.push_str(raw);
        Ok(())
    } else {
        unescape_xml_append(raw, out)
    }
}

/// Appends XML-unescaped text from `raw` into `out`.
pub(crate) fn unescape_xml_append(raw: &str, out: &mut String) -> Result<(), SheetError> {
    let bytes = raw.as_bytes();
    if memchr::memchr(b'&', bytes).is_none() {
        out.push_str(raw);
        return Ok(());
    }
    let mut pos = 0usize;
    while pos < bytes.len() {
        let Some(rel) = memchr::memchr(b'&', &bytes[pos..]) else {
            out.push_str(&raw[pos..]);
            break;
        };
        out.push_str(&raw[pos..pos + rel]);
        let amp = pos + rel;
        let semi_rel = memchr::memchr(b';', &bytes[amp + 1..])
            .ok_or(SheetError::InvalidXml("unterminated XML entity reference"))?;
        let entity = &raw[amp + 1..amp + 1 + semi_rel];
        match entity {
            "lt" => out.push('<'),
            "gt" => out.push('>'),
            "amp" => out.push('&'),
            "apos" => out.push('\''),
            "quot" => out.push('"'),
            _ if entity.starts_with('#') => {
                let code = if let Some(h) = entity
                    .strip_prefix("#x")
                    .or_else(|| entity.strip_prefix("#X"))
                {
                    (!h.is_empty() && h.bytes().all(|b| b.is_ascii_hexdigit()))
                        .then(|| u32::from_str_radix(h, 16).ok())
                        .flatten()
                } else {
                    let d = &entity[1..];
                    (!d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
                        .then(|| d.parse::<u32>().ok())
                        .flatten()
                }
                .and_then(char::from_u32)
                .ok_or(SheetError::InvalidXml(
                    "invalid numeric XML character reference",
                ))?;
                out.push(code);
            }
            _ => return Err(SheetError::InvalidXml("unknown XML entity reference")),
        }
        pos = amp + 1 + semi_rel + 1;
    }
    Ok(())
}

fn parse_ooxml_hex4(b: &[u8], off: usize) -> Option<u32> {
    if off + 7 <= b.len()
        && b[off] == b'_'
        && b[off + 1] == b'x'
        && b[off + 6] == b'_'
        && b[off + 2..off + 6].iter().all(u8::is_ascii_hexdigit)
    {
        core::str::from_utf8(&b[off + 2..off + 6])
            .ok()
            .and_then(|hex| u32::from_str_radix(hex, 16).ok())
    } else {
        None
    }
}

/// Decodes OOXML `_xHHHH_` escape sequences (including UTF-16 surrogate pairs).
#[must_use]
pub(crate) fn decode_ooxml_escapes(s: &str) -> String {
    let b = s.as_bytes();
    if !s.contains("_x") {
        return String::from(s);
    }
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < b.len() {
        if let Some(code) = parse_ooxml_hex4(b, i) {
            if (0xD800..=0xDBFF).contains(&code)
                && let Some(low) = parse_ooxml_hex4(b, i + 7)
                && (0xDC00..=0xDFFF).contains(&low)
                && let Some(ch) = char::from_u32(0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00))
            {
                out.push(ch);
                i += 14;
                continue;
            }
            if let Some(ch) = char::from_u32(code) {
                out.push(ch);
                i += 7;
                continue;
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

#[inline]
fn push_ooxml_ctrl_escape(dst: &mut Vec<u8>, b: u8) {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let h = [
        b'_',
        b'x',
        b'0',
        b'0',
        HEX[(b >> 4) as usize],
        HEX[(b & 0xF) as usize],
        b'_',
    ];
    dst.extend_from_slice(&h);
}

fn push_xml_escaped(dst: &mut Vec<u8>, s: &str, is_attr: bool) {
    for b in s.bytes() {
        match b {
            b'&' => dst.extend_from_slice(b"&amp;"),
            b'<' => dst.extend_from_slice(b"&lt;"),
            b'>' => dst.extend_from_slice(b"&gt;"),
            b'"' if is_attr => dst.extend_from_slice(b"&quot;"),
            b'\r' => dst.extend_from_slice(b"&#xD;"),
            b'\n' if is_attr => dst.extend_from_slice(b"&#xA;"),
            b'\t' if is_attr => dst.extend_from_slice(b"&#x9;"),
            0x00..=0x08 | 0x0B | 0x0C | 0x0E..=0x1F => push_ooxml_ctrl_escape(dst, b),
            _ => dst.push(b),
        }
    }
}

/// Appends XML text content with `<`, `>`, `&`, `\r`, and XML-illegal control bytes escaped.
#[inline]
pub(crate) fn push_xml_text_escaped(dst: &mut Vec<u8>, s: &str) {
    push_xml_escaped(dst, s, false);
}

/// Appends an XML double-quoted attribute value with `&`, `<`, `>`, `"`, `\r`, `\n`, `\t`, and
/// XML-illegal control bytes escaped.
#[inline]
pub(crate) fn push_xml_attr_escaped(dst: &mut Vec<u8>, s: &str) {
    push_xml_escaped(dst, s, true);
}

/// Returns `true` when `s` has leading or trailing whitespace requiring `xml:space="preserve"`.
#[inline]
#[must_use]
pub(crate) fn needs_xml_space_preserve(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty() && (is_xml_ws(b[0]) || is_xml_ws(b[b.len() - 1]))
}
