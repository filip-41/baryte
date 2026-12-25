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

    /// Decodes XML entities in this attribute value into `out` (clearing `out` first).
    pub fn decode_into(&self, out: &mut String) -> Result<(), SheetError> {
        unescape_xml_into(self.raw_value, out)
    }

    /// Returns the decoded attribute value as an owned `String`.
    pub fn decode(&self) -> Result<String, SheetError> {
        let mut s = String::new();
        self.decode_into(&mut s)?;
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
    src: &'a [u8],
    pos: usize,
    depth: usize,
    max_depth: usize,
}

impl<'a> XmlScanner<'a> {
    /// Creates a new scanner over UTF-8 XML bytes (stripping a leading UTF-8 BOM if present).
    pub fn new(src: &'a [u8], max_depth: usize) -> Result<Self, SheetError> {
        let start = if src.starts_with(&[0xEF, 0xBB, 0xBF]) {
            3
        } else {
            0
        };
        if core::str::from_utf8(&src[start..]).is_err() {
            return Err(SheetError::InvalidXml("XML payload is not valid UTF-8"));
        }
        Ok(Self {
            src,
            pos: start,
            depth: 0,
            max_depth: max_depth.max(1),
        })
    }

    /// Current element nesting depth (incremented on non-self-closing `Start`, decremented on `End`).
    #[inline]
    #[must_use]
    pub const fn depth(&self) -> usize {
        self.depth
    }

    /// Returns the next [`XmlEvent`].
    pub fn next_event(&mut self) -> Result<XmlEvent<'a>, SheetError> {
        loop {
            if self.pos >= self.src.len() {
                return Ok(XmlEvent::Eof);
            }
            if self.src[self.pos] != b'<' {
                let start = self.pos;
                if let Some(rel) = memchr::memchr(b'<', &self.src[self.pos..]) {
                    self.pos += rel;
                } else {
                    self.pos = self.src.len();
                }
                let raw = core::str::from_utf8(&self.src[start..self.pos])
                    .map_err(|_| SheetError::InvalidXml("invalid UTF-8 in XML text"))?;
                return Ok(XmlEvent::Text {
                    raw,
                    is_cdata: false,
                    start,
                    end: self.pos,
                });
            }

            let tag_start = self.pos;
            let rest = &self.src[self.pos..];
            if rest.starts_with(b"<!--") {
                let end_rel = find_bytes(&rest[4..], b"-->")
                    .ok_or(SheetError::InvalidXml("unterminated XML comment"))?;
                self.pos += 4 + end_rel + 3;
                continue;
            }
            if rest.starts_with(b"<![CDATA[") {
                let end_rel = find_bytes(&rest[9..], b"]]>")
                    .ok_or(SheetError::InvalidXml("unterminated CDATA section"))?;
                let text_start = self.pos + 9;
                let text_end = text_start + end_rel;
                self.pos = text_end + 3;
                let raw = core::str::from_utf8(&self.src[text_start..text_end])
                    .map_err(|_| SheetError::InvalidXml("invalid UTF-8 in CDATA"))?;
                return Ok(XmlEvent::Text {
                    raw,
                    is_cdata: true,
                    start: tag_start,
                    end: self.pos,
                });
            }
            if rest.starts_with(b"<?") {
                let end_rel = find_bytes(&rest[2..], b"?>")
                    .ok_or(SheetError::InvalidXml("unterminated XML PI"))?;
                self.pos += 2 + end_rel + 2;
                continue;
            }
            if rest.starts_with(b"<!DOCTYPE") || rest.starts_with(b"<!doctype") {
                // Reject DOCTYPE with internal subset (`[`) to prevent billion-laughs XXE/DTD bombs.
                self.pos += 9;
                let mut quote = 0u8;
                while self.pos < self.src.len() {
                    let b = self.src[self.pos];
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
                        self.pos += 1;
                        break;
                    }
                    self.pos += 1;
                }
                continue;
            }
            if rest.starts_with(b"</") {
                self.pos += 2;
                let name = self.read_name()?;
                self.skip_ws();
                if self.pos >= self.src.len() || self.src[self.pos] != b'>' {
                    return Err(SheetError::InvalidXml("expected '>' in closing tag"));
                }
                self.pos += 1;
                self.depth = self.depth.saturating_sub(1);
                return Ok(XmlEvent::End {
                    name,
                    start: tag_start,
                    end: self.pos,
                });
            }
            // Start tag `<name ...>`
            self.pos += 1;
            let name = self.read_name()?;
            let mut attrs = Vec::new();
            let self_closing = loop {
                self.skip_ws();
                if self.pos >= self.src.len() {
                    return Err(SheetError::InvalidXml("unterminated start tag"));
                }
                match self.src[self.pos] {
                    b'>' => {
                        self.pos += 1;
                        break false;
                    }
                    b'/' => {
                        if self.pos + 1 >= self.src.len() || self.src[self.pos + 1] != b'>' {
                            return Err(SheetError::InvalidXml("expected '/>' in empty tag"));
                        }
                        self.pos += 2;
                        break true;
                    }
                    _ => {
                        let aname = self.read_name()?;
                        self.skip_ws();
                        if self.pos >= self.src.len() || self.src[self.pos] != b'=' {
                            return Err(SheetError::InvalidXml(
                                "expected '=' after attribute name",
                            ));
                        }
                        self.pos += 1;
                        self.skip_ws();
                        if self.pos >= self.src.len() {
                            return Err(SheetError::InvalidXml("missing attribute value"));
                        }
                        let q = self.src[self.pos];
                        if q != b'"' && q != b'\'' {
                            return Err(SheetError::InvalidXml("attribute value must be quoted"));
                        }
                        self.pos += 1;
                        let val_start = self.pos;
                        let rel = memchr::memchr(q, &self.src[self.pos..])
                            .ok_or(SheetError::InvalidXml("unterminated attribute value"))?;
                        let val_end = val_start + rel;
                        self.pos = val_end + 1;
                        let raw_value = core::str::from_utf8(&self.src[val_start..val_end])
                            .map_err(|_| SheetError::InvalidXml("invalid UTF-8 in attribute"))?;
                        attrs.push(XmlAttr {
                            name: aname,
                            raw_value,
                            val_start,
                            val_end,
                        });
                    }
                }
            };
            if !self_closing {
                self.depth += 1;
                if self.depth > self.max_depth {
                    return Err(SheetError::LimitExceeded("XML nesting depth exceeded"));
                }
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

    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.src.len() && is_xml_ws(self.src[self.pos]) {
            self.pos += 1;
        }
    }

    fn read_name(&mut self) -> Result<&'a str, SheetError> {
        let start = self.pos;
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            if is_xml_ws(b) || matches!(b, b'>' | b'/' | b'=' | b'<' | b'"' | b'\'') {
                break;
            }
            self.pos += 1;
        }
        if self.pos == start {
            return Err(SheetError::InvalidXml("empty XML tag or attribute name"));
        }
        core::str::from_utf8(&self.src[start..self.pos])
            .map_err(|_| SheetError::InvalidXml("invalid UTF-8 in XML name"))
    }
}

#[inline]
const fn is_xml_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n')
}

#[inline]
fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    let first = needle[0];
    let mut off = 0usize;
    while off + needle.len() <= haystack.len() {
        let rel = memchr::memchr(first, &haystack[off..])?;
        let pos = off + rel;
        if pos + needle.len() <= haystack.len() && &haystack[pos..pos + needle.len()] == needle {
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

/// Finds an attribute by exact name or local name.
#[inline]
#[must_use]
pub(crate) fn find_attr<'a>(attrs: &[XmlAttr<'a>], exact: &str) -> Option<XmlAttr<'a>> {
    attrs
        .iter()
        .copied()
        .find(|a| a.name == exact || a.local_name() == exact)
}

/// Decodes XML predefined entities and numeric character references into `out` (clearing `out`).
pub(crate) fn unescape_xml_into(raw: &str, out: &mut String) -> Result<(), SheetError> {
    out.clear();
    unescape_xml_append(raw, out)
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
                let code = if let Some(hex) = entity
                    .strip_prefix("#x")
                    .or_else(|| entity.strip_prefix("#X"))
                {
                    u32::from_str_radix(hex, 16)
                } else {
                    entity[1..].parse::<u32>()
                }
                .map_err(|_| SheetError::InvalidXml("invalid numeric XML character reference"))?;
                let ch = char::from_u32(code).ok_or(SheetError::InvalidXml(
                    "invalid Unicode scalar in XML entity",
                ))?;
                out.push(ch);
            }
            _ => {
                return Err(SheetError::InvalidXml("unknown XML entity reference"));
            }
        }
        pos = amp + 1 + semi_rel + 1;
    }
    Ok(())
}

/// Decodes OOXML `_xHHHH_` escape sequences used in spreadsheet shared strings and inline strings.
#[must_use]
pub(crate) fn decode_ooxml_escapes(s: &str) -> String {
    let b = s.as_bytes();
    if !s.contains("_x") {
        return String::from(s);
    }
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < b.len() {
        if i + 7 <= b.len()
            && b[i] == b'_'
            && b[i + 1] == b'x'
            && b[i + 6] == b'_'
            && let Ok(hex) = core::str::from_utf8(&b[i + 2..i + 6])
            && let Ok(code) = u32::from_str_radix(hex, 16)
            && let Some(ch) = char::from_u32(code)
        {
            out.push(ch);
            i += 7;
            continue;
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Appends XML text content with `<`, `>`, `&` (and `\r`) escaped.
pub(crate) fn push_xml_text_escaped(dst: &mut Vec<u8>, s: &str) {
    for b in s.bytes() {
        match b {
            b'&' => dst.extend_from_slice(b"&amp;"),
            b'<' => dst.extend_from_slice(b"&lt;"),
            b'>' => dst.extend_from_slice(b"&gt;"),
            b'\r' => dst.extend_from_slice(b"&#xD;"),
            _ => dst.push(b),
        }
    }
}

/// Appends an XML double-quoted attribute value with `&`, `<`, `>`, `"`, `\r`, `\n`, `\t` escaped.
pub(crate) fn push_xml_attr_escaped(dst: &mut Vec<u8>, s: &str) {
    for b in s.bytes() {
        match b {
            b'&' => dst.extend_from_slice(b"&amp;"),
            b'<' => dst.extend_from_slice(b"&lt;"),
            b'>' => dst.extend_from_slice(b"&gt;"),
            b'"' => dst.extend_from_slice(b"&quot;"),
            b'\r' => dst.extend_from_slice(b"&#xD;"),
            b'\n' => dst.extend_from_slice(b"&#xA;"),
            b'\t' => dst.extend_from_slice(b"&#x9;"),
            _ => dst.push(b),
        }
    }
}

/// Returns `true` when `s` has leading or trailing whitespace requiring `xml:space="preserve"`.
#[inline]
#[must_use]
pub(crate) fn needs_xml_space_preserve(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty() && (is_xml_ws(b[0]) || is_xml_ws(b[b.len() - 1]))
}
