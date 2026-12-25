//! Streaming XML 1.0 + Namespaces writer implementing [`crate::model::write::FormatWriter`] and
//! [`crate::model::write::FormatBatchWriter`] directly over [`crate::host::ByteWrite`]
//! (`no_std + alloc`, `#![forbid(unsafe_code)]`, zero global state).

#![forbid(unsafe_code)]

use alloc::collections::BTreeSet;
use alloc::string::String;
use alloc::vec::Vec;

use crate::host::ByteWrite;
use crate::model::facts::{FactKind, FactMask, PrefixId, TreeFacts};
use crate::model::format::FormatId;
use crate::model::write::{
    FormatWriter, WriteError, WriteOptions, WriteReport, encode_base64_std, present_facts,
    write_date32_bytes, write_decimal128_bytes, write_f64_display_bytes, write_i64_bytes,
    write_u64_bytes,
};
use crate::model::{Node, NodeKind, NodeRole, TreeTape, node_flags};

use super::cst::{is_valid_ncname, is_valid_qname, is_xml_char};

#[cfg(feature = "__columnar")]
use crate::model::columnar::{
    ColumnData, ColumnVector, LogicalType, ScalarValue, TimeUnit, VariantRef, VectorBatch,
    decode_variant_framed,
};
#[cfg(feature = "__columnar")]
use crate::model::write::{FormatBatchWriter, write_i128_bytes, write_timestamp64_bytes};

const FLUSH_THRESHOLD: usize = 64 * 1024;
const MAX_XML_WRITE_DEPTH: usize = 512;
const EMPTY_LIST_ERR: &str = "empty list cannot be represented in XML";

const NL_SPACES: [u8; 65] = {
    let mut b = [b' '; 65];
    b[0] = b'\n';
    b
};
const NL_TABS: [u8; 65] = {
    let mut b = [b'\t'; 65];
    b[0] = b'\n';
    b
};

/// ASCII XML name classes: `1` start (`A-Za-z_`), `2` cont (`0-9-.`), `0` invalid/colon/non-ASCII.
const XML_NAME_LUT: [u8; 256] = {
    let (mut t, mut i) = ([0u8; 256], 0usize);
    while i < 256 {
        t[i] = match i as u8 {
            b'A'..=b'Z' | b'a'..=b'z' | b'_' => 1,
            b'0'..=b'9' | b'-' | b'.' => 2,
            _ => 0,
        };
        i += 1;
    }
    t
};

/// XML escape classes: `0` plain in text+attr, `1` plain in text / escaped in attr (`"\n\t`),
/// `2` always escaped (`&<>\r`), `3` illegal ASCII control or non-ASCII (`>= 0x80`).
const XML_ESC_LUT: [u8; 256] = {
    let (mut t, mut i) = ([3u8; 256], 0usize);
    while i < 256 {
        t[i] = match i as u8 {
            b'&' | b'<' | b'>' | b'\r' => 2,
            b'"' | b'\n' | b'\t' => 1,
            0x20..=0x7F => 0,
            _ => 3,
        };
        i += 1;
    }
    t
};

#[inline(always)]
const fn swar_xml_esc_stop(w: u64) -> u64 {
    const HI: u64 = 0x8080_8080_8080_8080;
    const LO: u64 = 0x0101_0101_0101_0101;
    let amp = w ^ (LO * b'&' as u64);
    let lt = w ^ (LO * b'<' as u64);
    let gt = w ^ (LO * b'>' as u64);
    let qt = w ^ (LO * b'"' as u64);
    (w | w.wrapping_sub(LO * 0x20)
        | (amp.wrapping_sub(LO) & !amp)
        | (lt.wrapping_sub(LO) & !lt)
        | (gt.wrapping_sub(LO) & !gt)
        | (qt.wrapping_sub(LO) & !qt))
        & HI
}

/// Extended options for [`XmlWriter`] and [`XmlBatchWriter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XmlWriteOptions {
    /// Shared format-agnostic writer options (`indent`, `tab`, `compact`, `sort_keys`).
    pub base: WriteOptions,
    /// Emit `<?xml version="1.0" encoding="UTF-8"?>` declaration before each document.
    pub xml_declaration: bool,
    /// Wrapper element tag used when serializing non-markup roots or columnar batches.
    pub root_tag: String,
    /// Row wrapper element tag used by [`XmlBatchWriter`] (default `"row"`).
    pub row_tag: String,
}

impl Default for XmlWriteOptions {
    #[inline]
    fn default() -> Self {
        Self {
            base: WriteOptions::default(),
            xml_declaration: false,
            root_tag: String::from("root"),
            row_tag: String::from("row"),
        }
    }
}

fn validate_xml_opts(opts: &XmlWriteOptions) -> Result<(), WriteError> {
    if opts.base.indent > 7 {
        return Err(WriteError::BadOption("indent must be between 0 and 7"));
    }
    if !is_valid_ncname(&opts.root_tag) || !is_valid_ncname(&opts.row_tag) {
        return Err(WriteError::BadOption("invalid XML tag name"));
    }
    Ok(())
}

#[inline]
fn check_xml_name(name: &[u8], qname: bool) -> Result<(), WriteError> {
    if let Some(&b0) = name.first()
        && XML_NAME_LUT[b0 as usize] == 1
    {
        let mut i = 1;
        while i < name.len() {
            if XML_NAME_LUT[name[i] as usize] == 0 {
                return check_xml_name_slow(name, qname);
            }
            i += 1;
        }
        return Ok(());
    }
    check_xml_name_slow(name, qname)
}

#[cold]
fn check_xml_name_slow(name: &[u8], qname: bool) -> Result<(), WriteError> {
    let s = core::str::from_utf8(name)
        .map_err(|_| WriteError::UnsupportedValue("XML name is not valid UTF-8"))?;
    let ok = if qname {
        is_valid_qname(s)
    } else {
        is_valid_ncname(s)
    };
    ok.then_some(())
        .ok_or(WriteError::UnsupportedValue("invalid XML name"))
}

struct XmlSink<'a> {
    out: &'a mut dyn ByteWrite,
    buf: Vec<u8>,
    written: u64,
    compact: bool,
    indent: u8,
    tab: bool,
    sort_keys: bool,
}

impl<'a> XmlSink<'a> {
    fn new(out: &'a mut dyn ByteWrite, opts: &WriteOptions) -> Self {
        Self {
            out,
            buf: Vec::with_capacity(FLUSH_THRESHOLD),
            written: 0,
            compact: opts.compact,
            indent: opts.indent,
            tab: opts.tab,
            sort_keys: opts.sort_keys,
        }
    }

    fn flush_buf(&mut self) -> Result<(), WriteError> {
        if !self.buf.is_empty() {
            self.out.write_all(&self.buf)?;
            self.written += self.buf.len() as u64;
            self.buf.clear();
        }
        Ok(())
    }

    fn push_byte(&mut self, b: u8) -> Result<(), WriteError> {
        self.push_bytes(&[b])
    }

    fn push_bytes(&mut self, s: &[u8]) -> Result<(), WriteError> {
        self.push_buf_fn(|b| b.extend_from_slice(s))
    }

    #[inline]
    fn push_indent_noflush(&mut self, depth: usize) {
        if self.compact {
            return;
        }
        let n = if self.tab {
            depth
        } else {
            depth.saturating_mul(usize::from(self.indent))
        };
        if n < 65 {
            let src = if self.tab { &NL_TABS } else { &NL_SPACES };
            self.buf.extend_from_slice(&src[..=n]);
        } else {
            self.buf.push(b'\n');
            let ch = if self.tab { b'\t' } else { b' ' };
            self.buf.resize(self.buf.len() + n, ch);
        }
    }

    #[inline]
    fn push_indent(&mut self, depth: usize) -> Result<(), WriteError> {
        self.push_indent_noflush(depth);
        if self.buf.len() >= FLUSH_THRESHOLD {
            self.flush_buf()?;
        }
        Ok(())
    }

    #[inline]
    fn push_tag(&mut self, pfx: &[u8], tag: &[u8], sfx: &[u8]) -> Result<(), WriteError> {
        self.buf.reserve(pfx.len() + tag.len() + sfx.len());
        self.buf.extend_from_slice(pfx);
        self.buf.extend_from_slice(tag);
        self.buf.extend_from_slice(sfx);
        if self.buf.len() >= FLUSH_THRESHOLD {
            self.flush_buf()?;
        }
        Ok(())
    }

    #[inline]
    fn emit_wrapped(
        &mut self,
        tag: &[u8],
        body: impl FnOnce(&mut Self) -> Result<(), WriteError>,
    ) -> Result<(), WriteError> {
        self.buf.reserve(tag.len() * 2 + 5);
        self.buf.push(b'<');
        self.buf.extend_from_slice(tag);
        self.buf.push(b'>');
        body(self)?;
        self.buf.extend_from_slice(b"</");
        self.buf.extend_from_slice(tag);
        self.buf.push(b'>');
        if self.buf.len() >= FLUSH_THRESHOLD {
            self.flush_buf()?;
        }
        Ok(())
    }

    fn push_buf_fn(&mut self, f: impl FnOnce(&mut Vec<u8>)) -> Result<(), WriteError> {
        f(&mut self.buf);
        if self.buf.len() >= FLUSH_THRESHOLD {
            self.flush_buf()?;
        }
        Ok(())
    }

    fn push_f64(&mut self, f: f64) -> Result<(), WriteError> {
        if f.is_nan() {
            self.push_bytes(b"NaN")
        } else if f.is_infinite() {
            self.push_bytes(if f.is_sign_negative() {
                b"-INF"
            } else {
                b"INF"
            })
        } else {
            self.push_buf_fn(|b| write_f64_display_bytes(f, b))
        }
    }

    fn push_base64(&mut self, raw: &[u8]) -> Result<(), WriteError> {
        let mut b64 = String::new();
        encode_base64_std(raw, &mut b64);
        self.push_bytes(b64.as_bytes())
    }

    #[inline]
    fn push_escaped_noflush(&mut self, raw: &[u8], is_attr: bool) -> Result<(), WriteError> {
        let max_plain = u8::from(!is_attr);
        let (chunks, _) = raw.as_chunks::<8>();
        let mut i = 0;
        for c in chunks {
            let m = swar_xml_esc_stop(u64::from_le_bytes(*c));
            if m != 0 {
                i += (m.trailing_zeros() >> 3) as usize;
                break;
            }
            i += 8;
        }
        while i < raw.len() && XML_ESC_LUT[raw[i] as usize] <= max_plain {
            i += 1;
        }
        if i == raw.len() {
            if is_attr {
                self.buf.reserve(raw.len() + 2);
                self.buf.push(b'"');
                self.buf.extend_from_slice(raw);
                self.buf.push(b'"');
            } else {
                self.buf.extend_from_slice(raw);
            }
            return Ok(());
        }
        self.push_escaped_slow(raw, i, is_attr)
    }

    #[inline]
    fn push_escaped(&mut self, raw: &[u8], is_attr: bool) -> Result<(), WriteError> {
        self.push_escaped_noflush(raw, is_attr)?;
        if self.buf.len() >= FLUSH_THRESHOLD {
            self.flush_buf()?;
        }
        Ok(())
    }

    #[cold]
    fn push_escaped_slow(
        &mut self,
        raw: &[u8],
        first_special: usize,
        is_attr: bool,
    ) -> Result<(), WriteError> {
        let _ = Self::check_xml_str(&raw[first_special..], "XML string is not valid UTF-8")?;
        let max_plain = u8::from(!is_attr);
        self.buf.reserve(raw.len() + 16);
        if is_attr {
            self.buf.push(b'"');
        }
        self.buf.extend_from_slice(&raw[..first_special]);
        let (mut seg, mut i) = (first_special, first_special);
        while i < raw.len() {
            let b = raw[i];
            if XML_ESC_LUT[b as usize] <= max_plain || b >= 0x80 {
                i += 1;
                continue;
            }
            if i > seg {
                self.buf.extend_from_slice(&raw[seg..i]);
            }
            let esc: &[u8] = match b {
                b'&' => b"&amp;",
                b'<' => b"&lt;",
                b'>' => b"&gt;",
                b'\r' => b"&#13;",
                b'"' => b"&quot;",
                b'\n' => b"&#10;",
                b'\t' => b"&#9;",
                _ => unreachable!("validated by check_xml_str"),
            };
            self.buf.extend_from_slice(esc);
            i += 1;
            seg = i;
        }
        if seg < raw.len() {
            self.buf.extend_from_slice(&raw[seg..]);
        }
        if is_attr {
            self.buf.push(b'"');
        }
        if self.buf.len() >= FLUSH_THRESHOLD {
            self.flush_buf()?;
        }
        Ok(())
    }

    fn check_xml_str<'b>(raw: &'b [u8], msg: &'static str) -> Result<&'b str, WriteError> {
        let s = core::str::from_utf8(raw).map_err(|_| WriteError::UnsupportedValue(msg))?;
        s.chars()
            .all(is_xml_char)
            .then_some(s)
            .ok_or(WriteError::UnsupportedValue("illegal XML 1.0 character"))
    }

    fn push_cdata(&mut self, raw: &[u8]) -> Result<(), WriteError> {
        if raw.contains(&b'\r') {
            return self.push_escaped(raw, false);
        }
        let _ = Self::check_xml_str(raw, "XML CDATA is not valid UTF-8")?;
        self.push_bytes(b"<![CDATA[")?;
        let mut rest = raw;
        while let Some(pos) = rest.windows(3).position(|w| w == b"]]>") {
            self.push_tag(b"", &rest[..pos], b"]]]]><![CDATA[>")?;
            rest = &rest[pos + 3..];
        }
        self.push_tag(b"", rest, b"]]>")
    }

    fn push_comment(&mut self, raw: &[u8]) -> Result<(), WriteError> {
        let s = Self::check_xml_str(raw, "XML comment is not valid UTF-8")?;
        if s.contains("--") || s.ends_with('-') {
            return Err(WriteError::UnsupportedValue("invalid XML 1.0 comment"));
        }
        self.push_tag(b"<!--", raw, b"-->")
    }

    fn push_pi(&mut self, target: &[u8], data: &[u8]) -> Result<(), WriteError> {
        let ts = Self::check_xml_str(target, "XML PI target is not valid UTF-8")?;
        let ds = Self::check_xml_str(data, "XML PI data is not valid UTF-8")?;
        if !is_valid_ncname(ts) || ts.eq_ignore_ascii_case("xml") || ds.contains("?>") {
            return Err(WriteError::UnsupportedValue("invalid XML PI"));
        }
        self.push_tag(b"<?", target, if data.is_empty() { b"?>" } else { b" " })?;
        if !data.is_empty() {
            self.push_tag(b"", data, b"?>")?;
        }
        Ok(())
    }

    fn push_doctype(&mut self, raw: &[u8]) -> Result<(), WriteError> {
        let _ = Self::check_xml_str(raw, "XML DOCTYPE is not valid UTF-8")?;
        let bad = || WriteError::UnsupportedValue("invalid XML DOCTYPE");
        let (has_hdr, body) = if let Some(rest) = raw.strip_prefix(b"<!DOCTYPE") {
            let inner = rest
                .strip_suffix(b">")
                .filter(|s| s.first().is_some_and(u8::is_ascii_whitespace))
                .ok_or_else(bad)?;
            (true, inner)
        } else {
            (false, raw)
        };
        let trimmed = body.trim_ascii();
        let name_end = trimmed
            .iter()
            .position(|b| b.is_ascii_whitespace() || *b == b'[')
            .unwrap_or(trimmed.len());
        if name_end == 0 || check_xml_name(&trimmed[..name_end], true).is_err() {
            return Err(bad());
        }
        let rest = &trimmed[name_end..];
        let (mut i, mut quote, mut in_sub, mut after_sub) = (0usize, 0u8, false, false);
        while i < rest.len() {
            let b = rest[i];
            if quote != 0 {
                if b == quote {
                    quote = 0;
                }
                i += 1;
            } else if after_sub {
                if !b.is_ascii_whitespace() {
                    return Err(bad());
                }
                i += 1;
            } else if in_sub {
                if b.is_ascii_whitespace() {
                    i += 1;
                } else if b == b']' {
                    (in_sub, after_sub) = (false, true);
                    i += 1;
                } else if rest[i..].starts_with(b"<!--") {
                    let end = rest[i + 4..]
                        .windows(3)
                        .position(|w| w == b"-->")
                        .ok_or_else(bad)?;
                    let cbody = &rest[i + 4..i + 4 + end];
                    if cbody.windows(2).any(|w| w == b"--") || cbody.ends_with(b"-") {
                        return Err(bad());
                    }
                    i += 4 + end + 3;
                } else if rest[i..].starts_with(b"<?") {
                    let end = rest[i + 2..]
                        .windows(2)
                        .position(|w| w == b"?>")
                        .filter(|&e| e > 0)
                        .ok_or_else(bad)?;
                    let pi_inner = &rest[i + 2..i + 2 + end];
                    let t_end = pi_inner
                        .iter()
                        .position(u8::is_ascii_whitespace)
                        .unwrap_or(pi_inner.len());
                    let target = core::str::from_utf8(&pi_inner[..t_end]).map_err(|_| bad())?;
                    if !is_valid_ncname(target) || target.eq_ignore_ascii_case("xml") {
                        return Err(bad());
                    }
                    i += 2 + end + 2;
                } else {
                    return Err(bad());
                }
            } else {
                match b {
                    b'"' | b'\'' => quote = b,
                    b'[' => in_sub = true,
                    b'<' | b'>' | b']' => return Err(bad()),
                    _ => {}
                }
                i += 1;
            }
        }
        if quote != 0 || in_sub {
            return Err(bad());
        }
        if has_hdr {
            self.push_bytes(raw)
        } else {
            self.push_tag(b"<!DOCTYPE ", raw, b">")
        }
    }

    fn push_xml_decl(&mut self, enabled: bool) -> Result<(), WriteError> {
        if !enabled {
            return Ok(());
        }
        self.push_bytes(if self.compact {
            b"<?xml version=\"1.0\" encoding=\"UTF-8\"?>"
        } else {
            b"<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        })
    }
}

fn decode_tape_str<'a>(tape: &'a TreeTape<'_>, node: Node, scratch: &'a mut Vec<u8>) -> &'a [u8] {
    if (node.flags() & node_flags::NEEDS_DECODE) == 0 {
        tape.raw_bytes(node).unwrap_or(&[])
    } else {
        scratch.clear();
        let _ = tape.decode_string(node, scratch);
        scratch.as_slice()
    }
}

fn is_pi_at(nodes: &[Node], cur: usize, end: usize) -> bool {
    cur + 1 < end
        && nodes[cur].kind() == Some(NodeKind::String)
        && nodes[cur].role() == Some(NodeRole::Key)
        && nodes[cur + 1].kind() == Some(NodeKind::Pi)
}

fn collect_obj_pairs(tape: &TreeTape<'_>, idx: usize, end: usize) -> Vec<(usize, usize)> {
    let (mut pairs, mut ki) = (Vec::new(), idx + 1);
    while ki < end {
        let vi = tape.next_sibling(ki);
        if vi >= end {
            break;
        }
        pairs.push((ki, vi));
        ki = tape.next_sibling(vi);
    }
    pairs
}

struct SmallSeen<'a> {
    small: Vec<&'a [u8]>,
    large: Option<BTreeSet<&'a [u8]>>,
}

impl<'a> SmallSeen<'a> {
    #[inline]
    fn new() -> Self {
        Self {
            small: Vec::new(),
            large: None,
        }
    }

    #[inline]
    fn insert(&mut self, key: &'a [u8]) -> bool {
        if let Some(set) = self.large.as_mut() {
            return set.insert(key);
        }
        if self.small.contains(&key) {
            return false;
        }
        self.small.push(key);
        if self.small.len() > 16 {
            self.large = Some(self.small.iter().copied().collect());
        }
        true
    }
}

struct XmlTapeEmitter<'a, 'b, 'c> {
    tape: &'a TreeTape<'a>,
    facts: Option<&'a TreeFacts>,
    sink: &'b mut XmlSink<'c>,
    scratch: Vec<u8>,
    scratch2: Vec<u8>,
}

impl<'a, 'b, 'c> XmlTapeEmitter<'a, 'b, 'c> {
    fn emit_ns_binding(
        &mut self,
        pfx: Option<&'a [u8]>,
        is_def: bool,
        uri: &[u8],
        seen_def: &mut bool,
        seen_pfx: &mut SmallSeen<'a>,
    ) -> Result<(), WriteError> {
        if is_def {
            if core::mem::replace(seen_def, true) {
                return Err(WriteError::UnsupportedValue("duplicate XML namespace"));
            }
            self.sink.push_bytes(b" xmlns=")?;
        } else if let Some(p) = pfx {
            check_xml_name(p, false)?;
            if p == b"xmlns" || uri.is_empty() || !seen_pfx.insert(p) {
                return Err(WriteError::UnsupportedValue(
                    "invalid XML namespace declaration",
                ));
            }
            self.sink.push_tag(b" xmlns:", p, b"=")?;
        } else {
            return Ok(());
        }
        self.sink.push_escaped(uri, true)
    }

    fn emit_ns_decls(&mut self, elem_idx: u32) -> Result<(), WriteError> {
        let (mut seen_def, mut seen_pfx) = (false, SmallSeen::new());
        if let Some(facts) = self.facts {
            let ns = facts.namespaces();
            if let Some(sc_id) = ns.scope_at(elem_idx).filter(|&id| {
                ns.scopes()
                    .get(id as usize)
                    .is_some_and(|s| s.node == elem_idx)
            }) {
                for b in ns.scope_bindings(sc_id) {
                    self.emit_ns_binding(
                        ns.prefix_bytes(b.prefix),
                        b.prefix == PrefixId::DEFAULT,
                        ns.uri_bytes(b.uri).unwrap_or(&[]),
                        &mut seen_def,
                        &mut seen_pfx,
                    )?;
                }
            }
        } else if let Some(ns) = self.tape.ns_scopes() {
            for b in ns.declared_bindings(elem_idx) {
                self.emit_ns_binding(
                    ns.prefix_bytes(b.prefix),
                    b.prefix == PrefixId::DEFAULT,
                    ns.uri_bytes(b.uri).unwrap_or(&[]),
                    &mut seen_def,
                    &mut seen_pfx,
                )?;
            }
        }
        Ok(())
    }

    fn emit_markup_child(
        &mut self,
        range: (usize, usize),
        depth: usize,
        flags: (bool, bool, bool),
        emitted: &mut bool,
    ) -> Result<usize, WriteError> {
        let ((cur, end), (pretty, preserve_space, in_doc)) = (range, flags);
        let nodes = self.tape.nodes();
        let n = nodes[cur];
        let is_pi = is_pi_at(nodes, cur, end);
        let is_markup = (n.kind() == Some(NodeKind::Doctype) && in_doc)
            || matches!(n.kind(), Some(NodeKind::Comment | NodeKind::Element))
            || is_pi;
        if is_markup {
            if in_doc && *emitted && !self.sink.compact {
                self.sink.push_byte(b'\n')?;
            } else if !in_doc && pretty {
                self.sink.push_indent(depth)?;
            }
            *emitted = true;
        }
        match n.kind() {
            Some(NodeKind::Doctype) if in_doc => {
                self.sink
                    .push_doctype(self.tape.raw_bytes(n).unwrap_or(&[]))?;
                Ok(cur + 1)
            }
            Some(NodeKind::Comment) => {
                self.sink
                    .push_comment(self.tape.raw_bytes(n).unwrap_or(&[]))?;
                Ok(cur + 1)
            }
            _ if is_pi => {
                self.sink.push_pi(
                    self.tape.raw_bytes(n).unwrap_or(&[]),
                    self.tape.raw_bytes(nodes[cur + 1]).unwrap_or(&[]),
                )?;
                Ok(cur + 2)
            }
            Some(NodeKind::Element) => {
                self.emit_element(cur, depth, preserve_space)?;
                Ok(self.tape.next_sibling(cur))
            }
            Some(NodeKind::Text) if !in_doc => {
                if !(pretty && n.is_ws_only()) {
                    let tb = self.tape.raw_bytes(n).unwrap_or(&[]);
                    if !self.emit_cdata_if_exact(cur as u32, tb)? {
                        self.sink.push_escaped(tb, false)?;
                    }
                }
                Ok(cur + 1)
            }
            _ => Ok(self.tape.next_sibling(cur)),
        }
    }

    fn emit_document(&mut self, doc_idx: usize) -> Result<(), WriteError> {
        let nodes = self.tape.nodes();
        let end = doc_idx
            .saturating_add(nodes[doc_idx].n() as usize)
            .min(nodes.len());
        let (mut scan, mut elem_count) = (doc_idx + 1, 0usize);
        while scan < end {
            if nodes[scan].kind() == Some(NodeKind::Element) {
                elem_count += 1;
            }
            scan = if is_pi_at(nodes, scan, end) {
                scan + 2
            } else {
                self.tape.next_sibling(scan)
            };
        }
        if elem_count != 1 {
            return Err(WriteError::UnsupportedValue(
                "XML document must have exactly one root element",
            ));
        }
        let (mut cur, mut emitted) = (doc_idx + 1, false);
        while cur < end {
            cur = self.emit_markup_child((cur, end), 0, (false, false, true), &mut emitted)?;
        }
        Ok(())
    }

    fn check_qname_prefix(&self, elem_idx: u32, name: &[u8]) -> Result<(), WriteError> {
        let Some(colon) = name.iter().position(|&b| b == b':') else {
            return Ok(());
        };
        let pfx = &name[..colon];
        if pfx == b"xml" {
            return Ok(());
        }
        let bound = if let Some(facts) = self.facts {
            facts.namespaces().resolve_in_scope(elem_idx, pfx).is_some()
        } else if let Some(ns) = self.tape.ns_scopes() {
            ns.resolve_in_scope(elem_idx, pfx).is_some()
        } else {
            false
        };
        if !bound {
            return Err(WriteError::UnsupportedValue("unbound XML namespace prefix"));
        }
        Ok(())
    }

    #[inline]
    fn emit_element_attr(
        &mut self,
        elem_idx: u32,
        k_idx: usize,
        v_idx: usize,
        seen_attrs: &mut SmallSeen<'a>,
        elem_preserve: &mut bool,
    ) -> Result<(), WriteError> {
        let nodes = self.tape.nodes();
        let an = self.tape.raw_bytes(nodes[k_idx]).unwrap_or(&[]);
        check_xml_name(an, true)?;
        if an == b"xmlns" || an.starts_with(b"xmlns:") || !seen_attrs.insert(an) {
            return Err(WriteError::UnsupportedValue(
                "invalid or duplicate XML attribute",
            ));
        }
        self.check_qname_prefix(elem_idx, an)?;
        let av = self.tape.raw_bytes(nodes[v_idx]).unwrap_or(&[]);
        if an == b"xml:space" {
            match av {
                b"preserve" => *elem_preserve = true,
                b"default" => *elem_preserve = false,
                _ => {}
            }
        }
        self.sink.push_tag(b" ", an, b"=")?;
        self.sink.push_escaped(av, true)
    }

    fn emit_element(
        &mut self,
        idx: usize,
        depth: usize,
        preserve_space: bool,
    ) -> Result<(), WriteError> {
        if depth > MAX_XML_WRITE_DEPTH {
            return Err(WriteError::UnsupportedValue(
                "XML nesting depth limit exceeded",
            ));
        }
        let nodes = self.tape.nodes();
        let end = idx.saturating_add(nodes[idx].n() as usize).min(nodes.len());
        let tag = nodes
            .get(idx + 1)
            .and_then(|n| self.tape.raw_bytes(*n))
            .ok_or(WriteError::UnsupportedValue("XML element missing tag name"))?;
        check_xml_name(tag, true)?;
        if tag.starts_with(b"xmlns:") {
            return Err(WriteError::UnsupportedValue("illegal xmlns element prefix"));
        }
        self.check_qname_prefix(idx as u32, tag)?;
        self.sink.push_tag(b"<", tag, b"")?;
        self.emit_ns_decls(idx as u32)?;

        let mut cur = idx + 2;
        let (mut elem_preserve, mut seen_attrs) = (preserve_space, SmallSeen::new());
        if !self.sink.sort_keys {
            while cur + 1 < end
                && nodes[cur].role() == Some(NodeRole::Key)
                && nodes[cur + 1].kind() == Some(NodeKind::Attr)
            {
                self.emit_element_attr(
                    idx as u32,
                    cur,
                    cur + 1,
                    &mut seen_attrs,
                    &mut elem_preserve,
                )?;
                cur += 2;
            }
        } else {
            let mut attrs = Vec::new();
            while cur + 1 < end
                && nodes[cur].role() == Some(NodeRole::Key)
                && nodes[cur + 1].kind() == Some(NodeKind::Attr)
            {
                attrs.push((cur, cur + 1));
                cur += 2;
            }
            attrs.sort_by(|&(ka, _), &(kb, _)| {
                self.tape
                    .raw_bytes(nodes[ka])
                    .cmp(&self.tape.raw_bytes(nodes[kb]))
            });
            for (k_idx, v_idx) in attrs {
                self.emit_element_attr(
                    idx as u32,
                    k_idx,
                    v_idx,
                    &mut seen_attrs,
                    &mut elem_preserve,
                )?;
            }
        }

        let mut nodes_cur = cur;
        let (mut has_markup, mut has_text, mut has_any) = (false, false, false);
        while nodes_cur < end {
            let n = nodes[nodes_cur];
            if is_pi_at(nodes, nodes_cur, end) {
                (has_markup, has_any, nodes_cur) = (true, true, nodes_cur + 2);
            } else if matches!(n.kind(), Some(NodeKind::Element | NodeKind::Comment)) {
                (has_markup, has_any, nodes_cur) = (true, true, self.tape.next_sibling(nodes_cur));
            } else if n.kind() == Some(NodeKind::Text) {
                (has_text, has_any, nodes_cur) = (has_text || !n.is_ws_only(), true, nodes_cur + 1);
            } else {
                nodes_cur = self.tape.next_sibling(nodes_cur);
            }
        }
        if !has_any {
            return self.sink.push_bytes(b"/>");
        }
        self.sink.push_byte(b'>')?;
        let pretty = !self.sink.compact && !elem_preserve && has_markup && !has_text;
        let mut emitted = false;
        while cur < end {
            cur = self.emit_markup_child(
                (cur, end),
                depth + 1,
                (pretty, elem_preserve, false),
                &mut emitted,
            )?;
        }
        if pretty {
            self.sink.push_indent(depth)?;
        }
        self.sink.push_tag(b"</", tag, b">")
    }

    fn emit_cdata_if_exact(&mut self, node_idx: u32, text: &[u8]) -> Result<bool, WriteError> {
        let Some(facts) = self.facts.filter(|_| !text.contains(&b'\r')) else {
            return Ok(false);
        };
        let mut matched = None;
        for e in facts.facts_for(node_idx) {
            if let FactKind::XmlCdata(sp) = e.kind
                && let Some(b) = facts.resolve_span(sp, self.tape.src())
                && matched.replace(b).is_some()
            {
                return Ok(false);
            }
        }
        if matched == Some(text) {
            self.sink.push_cdata(text)?;
            return Ok(true);
        }
        Ok(false)
    }

    fn emit_data_root(&mut self, root_tag: &str) -> Result<(), WriteError> {
        let nodes = self.tape.nodes();
        let Some(&root) = nodes.first() else {
            return self.sink.push_tag(b"<", root_tag.as_bytes(), b"/>");
        };
        if root.kind() == Some(NodeKind::Object) {
            let end = (root.n() as usize).min(nodes.len());
            let ki = 1;
            if ki < end {
                let vi = self.tape.next_sibling(ki);
                if vi < end && self.tape.next_sibling(vi) >= end {
                    let kn = nodes[ki];
                    if nodes[vi].kind() != Some(NodeKind::Array) {
                        if (kn.flags() & node_flags::NEEDS_DECODE) == 0 {
                            let key = self.tape.raw_bytes(kn).unwrap_or(&[]);
                            if check_xml_name(key, false).is_ok() {
                                return self.emit_named_data(key, vi, 0, true);
                            }
                        } else {
                            let key = decode_tape_str(self.tape, kn, &mut self.scratch).to_vec();
                            if check_xml_name(&key, false).is_ok() {
                                return self.emit_named_data(&key, vi, 0, true);
                            }
                        }
                    }
                }
            }
        }
        self.emit_named_data(root_tag.as_bytes(), 0, 0, true)
    }

    #[inline]
    fn emit_obj_field(&mut self, ki: usize, vi: usize, depth: usize) -> Result<(), WriteError> {
        let kn = self.tape.nodes()[ki];
        self.sink.push_indent_noflush(depth);
        if (kn.flags() & node_flags::NEEDS_DECODE) == 0 {
            let k = self.tape.raw_bytes(kn).unwrap_or(&[]);
            self.emit_named_data(k, vi, depth, false)
        } else {
            let k = decode_tape_str(self.tape, kn, &mut self.scratch).to_vec();
            self.emit_named_data(&k, vi, depth, false)
        }
    }

    fn emit_named_data(
        &mut self,
        tag: &[u8],
        idx: usize,
        depth: usize,
        wrap_array: bool,
    ) -> Result<(), WriteError> {
        check_xml_name(tag, false)?;
        self.emit_named_data_checked(tag, idx, depth, wrap_array)
    }

    fn emit_named_data_checked(
        &mut self,
        tag: &[u8],
        idx: usize,
        depth: usize,
        wrap_array: bool,
    ) -> Result<(), WriteError> {
        if depth > MAX_XML_WRITE_DEPTH {
            return Err(WriteError::UnsupportedValue(
                "XML nesting depth limit exceeded",
            ));
        }
        let nodes = self.tape.nodes();
        let node = nodes[idx];
        match node.kind() {
            Some(NodeKind::Array) => {
                let end = idx.saturating_add(node.n() as usize).min(nodes.len());
                if idx + 1 >= end {
                    return Err(WriteError::UnsupportedValue(EMPTY_LIST_ERR));
                }
                if wrap_array {
                    self.sink.push_tag(b"<", tag, b">")?;
                }
                let (mut cur, mut first) = (idx + 1, true);
                while cur < end {
                    if wrap_array {
                        self.sink.push_indent_noflush(depth + 1);
                        self.emit_named_data_checked(b"item", cur, depth + 1, true)?;
                    } else {
                        if !first {
                            self.sink.push_indent_noflush(depth);
                        }
                        self.emit_named_data_checked(tag, cur, depth, true)?;
                    }
                    first = false;
                    cur = self.tape.next_sibling(cur);
                }
                if wrap_array {
                    self.sink.push_indent_noflush(depth);
                    self.sink.push_tag(b"</", tag, b">")?;
                }
                Ok(())
            }
            Some(NodeKind::Object) => {
                let end = idx.saturating_add(node.n() as usize).min(nodes.len());
                if idx + 1 >= end || self.tape.next_sibling(idx + 1) >= end {
                    return self.sink.push_tag(b"<", tag, b"/>");
                }
                self.sink.push_tag(b"<", tag, b">")?;
                if !self.sink.sort_keys {
                    let mut ki = idx + 1;
                    while ki < end {
                        let vi = self.tape.next_sibling(ki);
                        if vi >= end {
                            break;
                        }
                        self.emit_obj_field(ki, vi, depth + 1)?;
                        ki = self.tape.next_sibling(vi);
                    }
                } else {
                    let mut pairs = collect_obj_pairs(self.tape, idx, end);
                    let (tape, s1, s2) = (self.tape, &mut self.scratch, &mut self.scratch2);
                    pairs.sort_by(|&(ka, _), &(kb, _)| {
                        decode_tape_str(tape, nodes[ka], s1)
                            .cmp(decode_tape_str(tape, nodes[kb], s2))
                    });
                    for (ki, vi) in pairs {
                        self.emit_obj_field(ki, vi, depth + 1)?;
                    }
                }
                self.sink.push_indent_noflush(depth);
                self.sink.push_tag(b"</", tag, b">")
            }
            Some(NodeKind::Null) => self.sink.push_tag(b"<", tag, b"/>"),
            _ => self.sink.emit_wrapped(tag, |s| match node.kind() {
                Some(NodeKind::True) => {
                    s.buf.extend_from_slice(b"true");
                    Ok(())
                }
                Some(NodeKind::False) => {
                    s.buf.extend_from_slice(b"false");
                    Ok(())
                }
                Some(NodeKind::Number) => {
                    s.buf
                        .extend_from_slice(self.tape.raw_bytes(node).unwrap_or(b"0"));
                    Ok(())
                }
                Some(NodeKind::Int) => {
                    write_i64_bytes(node.lo() as i64, &mut s.buf);
                    Ok(())
                }
                Some(NodeKind::Uint) => {
                    write_u64_bytes(node.lo(), &mut s.buf);
                    Ok(())
                }
                Some(NodeKind::Float) => s.push_f64(f64::from_bits(node.lo())),
                Some(NodeKind::Date32) => {
                    write_date32_bytes(node.lo() as i32, &mut s.buf);
                    Ok(())
                }
                #[cfg(feature = "__columnar")]
                Some(NodeKind::Timestamp64) => {
                    use TimeUnit as U;
                    let u = [U::Second, U::Millisecond, U::Microsecond, U::Nanosecond]
                        [((node.n() >> 16) & 3) as usize];
                    write_timestamp64_bytes(
                        node.lo() as i64,
                        u,
                        (node.n() & 0xFFFF) as u16,
                        &mut s.buf,
                    );
                    Ok(())
                }
                Some(NodeKind::Decimal64) => {
                    write_decimal128_bytes(
                        i128::from(node.lo() as i64),
                        ((node.n() >> 8) & 0xFF) as i8,
                        &mut s.buf,
                    );
                    Ok(())
                }
                Some(NodeKind::Bytes) => s.push_base64(self.tape.raw_bytes(node).unwrap_or(&[])),
                Some(NodeKind::String | NodeKind::Text) => {
                    if (node.flags() & node_flags::NEEDS_DECODE) == 0 {
                        s.push_escaped_noflush(self.tape.raw_bytes(node).unwrap_or(&[]), false)
                    } else {
                        self.scratch.clear();
                        let _ = self.tape.decode_string(node, &mut self.scratch);
                        s.push_escaped_noflush(&self.scratch, false)
                    }
                }
                _ => Ok(()),
            }),
        }
    }
}

/// Streaming XML 1.0 + Namespaces document writer implementing [`FormatWriter`].
#[derive(Debug, Clone)]
pub struct XmlWriter {
    opts: XmlWriteOptions,
    bytes_written: u64,
}

impl XmlWriter {
    /// Creates a new [`XmlWriter`] from shared [`WriteOptions`].
    pub fn new(opts: WriteOptions) -> Result<Self, WriteError> {
        Self::with_options(XmlWriteOptions {
            base: opts,
            ..Default::default()
        })
    }

    /// Creates a new [`XmlWriter`] with full [`XmlWriteOptions`].
    pub fn with_options(opts: XmlWriteOptions) -> Result<Self, WriteError> {
        validate_xml_opts(&opts)?;
        Ok(Self {
            opts,
            bytes_written: 0,
        })
    }

    fn write_doc(
        &mut self,
        out: &mut dyn ByteWrite,
        dropped_facts: FactMask,
        body: impl FnOnce(&mut XmlSink<'_>) -> Result<(), WriteError>,
    ) -> Result<WriteReport, WriteError> {
        let mut sink = XmlSink::new(out, &self.opts.base);
        sink.push_xml_decl(self.opts.xml_declaration)?;
        body(&mut sink)?;
        sink.push_byte(b'\n')?;
        sink.flush_buf()?;
        self.bytes_written += sink.written;
        Ok(WriteReport {
            bytes_written: sink.written,
            dropped_facts,
        })
    }
}

impl FormatWriter for XmlWriter {
    #[inline]
    fn format(&self) -> FormatId {
        FormatId::Xml
    }

    fn write_tree(
        &mut self,
        tape: &TreeTape<'_>,
        facts: Option<&TreeFacts>,
        out: &mut dyn ByteWrite,
    ) -> Result<WriteReport, WriteError> {
        let dropped = present_facts(tape, facts) - FormatId::Xml.caps().native_facts;
        let root_tag = self.opts.root_tag.clone();
        self.write_doc(out, dropped, |sink| {
            let mut em = XmlTapeEmitter {
                tape,
                facts,
                sink,
                scratch: Vec::new(),
                scratch2: Vec::new(),
            };
            match tape.nodes().first().and_then(|n| n.kind()) {
                Some(NodeKind::Document) => em.emit_document(0),
                Some(NodeKind::Element) => em.emit_element(0, 0, false),
                _ => em.emit_data_root(&root_tag),
            }
        })
    }

    #[cfg(feature = "__columnar")]
    fn write_scalar(
        &mut self,
        value: &ScalarValue,
        out: &mut dyn ByteWrite,
    ) -> Result<WriteReport, WriteError> {
        let root_tag = self.opts.root_tag.clone();
        self.write_doc(out, FactMask::NONE, |sink| {
            write_scalar_xml(root_tag.as_bytes(), value, 0, true, sink)
        })
    }

    fn finish(&mut self, out: &mut dyn ByteWrite) -> Result<WriteReport, WriteError> {
        out.flush()?;
        Ok(WriteReport {
            bytes_written: self.bytes_written,
            dropped_facts: FactMask::NONE,
        })
    }
}

#[cfg(feature = "__columnar")]
fn variant_to_scalar(raw: &[u8]) -> ScalarValue {
    decode_variant_framed(raw)
        .and_then(|(m, v)| VariantRef::decode(m, v).map(|vr| vr.to_scalar(v, true)))
        .unwrap_or(ScalarValue::Null)
}

#[cfg(feature = "__columnar")]
fn write_scalar_xml(
    tag: &[u8],
    val: &ScalarValue,
    depth: usize,
    wrap_array: bool,
    sink: &mut XmlSink<'_>,
) -> Result<(), WriteError> {
    if depth > MAX_XML_WRITE_DEPTH {
        return Err(WriteError::UnsupportedValue(
            "XML nesting depth limit exceeded",
        ));
    }
    check_xml_name(tag, false)?;
    match val {
        ScalarValue::Null | ScalarValue::Absent => sink.push_tag(b"<", tag, b"/>"),
        ScalarValue::List(items) if items.is_empty() => {
            Err(WriteError::UnsupportedValue(EMPTY_LIST_ERR))
        }
        ScalarValue::List(items) if wrap_array => sink.emit_wrapped(tag, |s| {
            for item in items {
                s.push_indent(depth + 1)?;
                write_scalar_xml(b"item", item, depth + 1, true, s)?;
            }
            s.push_indent(depth)
        }),
        ScalarValue::List(items) => {
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    sink.push_indent(depth)?;
                }
                write_scalar_xml(tag, item, depth, true, sink)?;
            }
            Ok(())
        }
        ScalarValue::Struct(fields) if fields.is_empty() => sink.push_tag(b"<", tag, b"/>"),
        ScalarValue::Struct(fields) => sink.emit_wrapped(tag, |s| {
            if !s.sort_keys {
                for (name, val) in fields {
                    s.push_indent_noflush(depth + 1);
                    write_scalar_xml(name.as_bytes(), val, depth + 1, false, s)?;
                }
            } else {
                let mut order: Vec<usize> = (0..fields.len()).collect();
                order.sort_by(|&a, &b| fields[a].0.cmp(&fields[b].0));
                for idx in order {
                    s.push_indent_noflush(depth + 1);
                    write_scalar_xml(
                        fields[idx].0.as_bytes(),
                        &fields[idx].1,
                        depth + 1,
                        false,
                        s,
                    )?;
                }
            }
            s.push_indent_noflush(depth);
            Ok(())
        }),
        ScalarValue::Variant(raw) => {
            write_scalar_xml(tag, &variant_to_scalar(raw), depth, wrap_array, sink)
        }
        other => sink.emit_wrapped(tag, |s| match other {
            ScalarValue::Bool(b) => s.push_bytes(if *b { b"true" } else { b"false" }),
            ScalarValue::Int32(v) => s.push_buf_fn(|b| write_i64_bytes(i64::from(*v), b)),
            ScalarValue::Int64(v) => s.push_buf_fn(|b| write_i64_bytes(*v, b)),
            ScalarValue::UInt64(v) => s.push_buf_fn(|b| write_u64_bytes(*v, b)),
            ScalarValue::Int128(v) => s.push_buf_fn(|b| write_i128_bytes(*v, b)),
            ScalarValue::Decimal128 { value, scale, .. } => {
                s.push_buf_fn(|b| write_decimal128_bytes(*value, *scale, b))
            }
            ScalarValue::Date32(d) => s.push_buf_fn(|b| write_date32_bytes(*d, b)),
            ScalarValue::Timestamp64 { ticks, tz_id, unit } => {
                s.push_buf_fn(|b| write_timestamp64_bytes(*ticks, *unit, *tz_id, b))
            }
            ScalarValue::Float64(f) => s.push_f64(*f),
            ScalarValue::Utf8(st) => s.push_escaped(st.as_bytes(), false),
            ScalarValue::Binary(b) => s.push_base64(b),
            _ => unreachable!(),
        }),
    }
}

#[cfg(feature = "__columnar")]
fn write_col_row_xml(
    tag: &[u8],
    mut col: &ColumnVector<'_>,
    mut row: usize,
    depth: usize,
    sink: &mut XmlSink<'_>,
) -> Result<(), WriteError> {
    let mut dict_depth = 0usize;
    loop {
        if !col.is_valid(row) {
            return Ok(());
        }
        match &col.data {
            ColumnData::Dictionary { keys, values } => {
                dict_depth += 1;
                if dict_depth > MAX_XML_WRITE_DEPTH {
                    return Err(WriteError::UnsupportedValue(
                        "XML dictionary nesting depth limit exceeded",
                    ));
                }
                row = keys.get(row);
                col = values;
            }
            _ => break,
        }
    }
    sink.push_indent(depth)?;
    write_scalar_xml(tag, &col.slice_row_typed_scalar(row), depth, false, sink)
}

/// Streaming columnar XML 1.0 batch writer implementing [`FormatBatchWriter`], emitting
/// `<rows><row><col>...</col></row>...</rows>`.
#[cfg(feature = "__columnar")]
#[derive(Debug, Clone)]
pub struct XmlBatchWriter {
    opts: XmlWriteOptions,
    col_names: Vec<String>,
    col_order: Vec<usize>,
    started: bool,
    finished: bool,
    bytes_written: u64,
}

#[cfg(feature = "__columnar")]
impl XmlBatchWriter {
    /// Creates a new [`XmlBatchWriter`] from shared [`WriteOptions`].
    pub fn new(opts: WriteOptions) -> Result<Self, WriteError> {
        Self::with_options(XmlWriteOptions {
            base: opts,
            root_tag: String::from("rows"),
            ..XmlWriteOptions::default()
        })
    }

    /// Creates a new [`XmlBatchWriter`] with full [`XmlWriteOptions`].
    pub fn with_options(opts: XmlWriteOptions) -> Result<Self, WriteError> {
        validate_xml_opts(&opts)?;
        Ok(Self {
            opts,
            col_names: Vec::new(),
            col_order: Vec::new(),
            started: false,
            finished: false,
            bytes_written: 0,
        })
    }

    fn ensure_cols(&mut self, column_names: &[&str], ncols: usize) -> Result<(), WriteError> {
        if !column_names.is_empty() {
            self.col_names.clear();
            self.col_order.clear();
        }
        for i in self.col_names.len()..ncols {
            let name = column_names
                .get(i)
                .filter(|s| !s.is_empty())
                .map_or_else(|| alloc::format!("col_{i}"), |&s| String::from(s));
            check_xml_name(name.as_bytes(), false)?;
            self.col_names.push(name);
            self.col_order.push(i);
        }
        if self.opts.base.sort_keys {
            self.col_order
                .sort_by(|&a, &b| self.col_names[a].cmp(&self.col_names[b]));
        }
        Ok(())
    }

    fn with_sink(
        &mut self,
        out: &mut dyn ByteWrite,
        f: impl FnOnce(&mut Self, &mut XmlSink<'_>) -> Result<(), WriteError>,
    ) -> Result<(), WriteError> {
        let mut sink = XmlSink::new(out, &self.opts.base);
        if !self.started {
            sink.push_xml_decl(self.opts.xml_declaration)?;
            sink.push_tag(b"<", self.opts.root_tag.as_bytes(), b">")?;
            self.started = true;
        }
        f(self, &mut sink)?;
        sink.flush_buf()?;
        self.bytes_written += sink.written;
        Ok(())
    }
}

#[cfg(feature = "__columnar")]
impl FormatBatchWriter for XmlBatchWriter {
    #[inline]
    fn format(&self) -> FormatId {
        FormatId::Xml
    }

    fn begin(
        &mut self,
        column_names: &[&str],
        schema: &[LogicalType],
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        if self.finished {
            return Err(WriteError::BadOption(
                "cannot begin finished XmlBatchWriter",
            ));
        }
        self.ensure_cols(column_names, column_names.len().max(schema.len()))?;
        self.with_sink(out, |_, _| Ok(()))
    }

    fn write_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        if self.finished {
            return Err(WriteError::BadOption(
                "cannot write to finished XmlBatchWriter",
            ));
        }
        let ncols = batch.columns.len();
        self.ensure_cols(&[], ncols)?;
        let sel = batch.sel.as_deref();
        self.with_sink(out, |this, sink| {
            for row in 0..batch.len() {
                let phys = sel.map_or(row, |s| s[row] as usize);
                sink.push_indent(1)?;
                sink.emit_wrapped(this.opts.row_tag.as_bytes(), |s| {
                    for &ci in &this.col_order {
                        if ci < ncols {
                            write_col_row_xml(
                                this.col_names[ci].as_bytes(),
                                &batch.columns[ci],
                                phys,
                                2,
                                s,
                            )?;
                        }
                    }
                    s.push_indent(1)
                })?;
            }
            Ok(())
        })
    }

    fn finish(&mut self, out: &mut dyn ByteWrite) -> Result<WriteReport, WriteError> {
        if self.finished {
            return Ok(WriteReport {
                bytes_written: self.bytes_written,
                dropped_facts: FactMask::NONE,
            });
        }
        self.with_sink(out, |this, sink| {
            sink.push_indent(0)?;
            sink.push_tag(b"</", this.opts.root_tag.as_bytes(), b">\n")
        })?;
        out.flush()?;
        self.finished = true;
        Ok(WriteReport {
            bytes_written: self.bytes_written,
            dropped_facts: FactMask::NONE,
        })
    }
}
