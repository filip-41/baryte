//! Streaming XML 1.0 + Namespaces writer implementing [`crate::model::write::FormatWriter`] and
//! [`crate::model::write::FormatBatchWriter`] directly over [`crate::host::ByteWrite`]
//! (`no_std + alloc`, `#![forbid(unsafe_code)]`, zero global state).

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::host::ByteWrite;
use crate::model::facts::{FactKind, FactMask, NamespaceId, PrefixId, TreeFacts};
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

const FLUSH_THRESHOLD: usize = 16 * 1024;
const MAX_XML_WRITE_DEPTH: usize = 512;
const EMPTY_LIST_ERR: &str = "empty list cannot be represented in XML";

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
    if !is_valid_qname(&opts.root_tag) || !is_valid_qname(&opts.row_tag) {
        return Err(WriteError::BadOption("invalid XML tag name"));
    }
    Ok(())
}

fn check_qname(name: &[u8]) -> Result<&str, WriteError> {
    let s = core::str::from_utf8(name)
        .map_err(|_| WriteError::UnsupportedValue("XML name is not valid UTF-8"))?;
    is_valid_qname(s)
        .then_some(s)
        .ok_or(WriteError::UnsupportedValue("invalid XML QName"))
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

    #[inline]
    fn flush_buf(&mut self) -> Result<(), WriteError> {
        if !self.buf.is_empty() {
            self.out.write_all(&self.buf)?;
            self.written += self.buf.len() as u64;
            self.buf.clear();
        }
        Ok(())
    }

    #[inline]
    fn push_byte(&mut self, b: u8) -> Result<(), WriteError> {
        self.push_bytes(&[b])
    }

    #[inline]
    fn push_bytes(&mut self, s: &[u8]) -> Result<(), WriteError> {
        self.push_buf_fn(|b| b.extend_from_slice(s))
    }

    fn push_indent(&mut self, depth: usize) -> Result<(), WriteError> {
        if self.compact {
            return Ok(());
        }
        let (n, ch) = if self.tab {
            (depth, b'\t')
        } else {
            (depth.saturating_mul(usize::from(self.indent)), b' ')
        };
        self.push_buf_fn(|b| {
            b.push(b'\n');
            b.resize(b.len() + n, ch);
        })
    }

    fn push_tag(&mut self, pfx: &[u8], tag: &[u8], sfx: &[u8]) -> Result<(), WriteError> {
        self.push_bytes(pfx)?;
        self.push_bytes(tag)?;
        self.push_bytes(sfx)
    }

    #[cfg(feature = "__columnar")]
    fn emit_wrapped(
        &mut self,
        tag: &[u8],
        body: impl FnOnce(&mut Self) -> Result<(), WriteError>,
    ) -> Result<(), WriteError> {
        self.push_tag(b"<", tag, b">")?;
        body(self)?;
        self.push_tag(b"</", tag, b">")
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

    fn push_escaped(&mut self, raw: &[u8], is_attr: bool) -> Result<(), WriteError> {
        let s = Self::check_xml_str(raw, "XML string is not valid UTF-8")?;
        self.push_buf_fn(|buf| {
            if is_attr {
                buf.push(b'"');
            }
            let mut cbuf = [0u8; 4];
            for ch in s.chars() {
                let esc: Option<&[u8]> = match ch {
                    '&' => Some(b"&amp;"),
                    '<' => Some(b"&lt;"),
                    '>' => Some(b"&gt;"),
                    '\r' => Some(b"&#13;"),
                    '"' if is_attr => Some(b"&quot;"),
                    '\n' if is_attr => Some(b"&#10;"),
                    '\t' if is_attr => Some(b"&#9;"),
                    _ => None,
                };
                buf.extend_from_slice(esc.unwrap_or_else(|| ch.encode_utf8(&mut cbuf).as_bytes()));
            }
            if is_attr {
                buf.push(b'"');
            }
        })
    }

    fn check_xml_str<'b>(raw: &'b [u8], msg: &'static str) -> Result<&'b str, WriteError> {
        let s = core::str::from_utf8(raw).map_err(|_| WriteError::UnsupportedValue(msg))?;
        s.chars()
            .all(is_xml_char)
            .then_some(s)
            .ok_or(WriteError::UnsupportedValue("illegal XML 1.0 character"))
    }

    fn push_cdata(&mut self, raw: &[u8]) -> Result<(), WriteError> {
        let _ = Self::check_xml_str(raw, "XML CDATA is not valid UTF-8")?;
        self.push_bytes(b"<![CDATA[")?;
        let mut rest = raw;
        while let Some(pos) = rest.windows(3).position(|w| w == b"]]>") {
            self.push_bytes(&rest[..pos])?;
            self.push_bytes(b"]]]]><![CDATA[>")?;
            rest = &rest[pos + 3..];
        }
        self.push_bytes(rest)?;
        self.push_bytes(b"]]>")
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
            self.push_bytes(data)?;
            self.push_bytes(b"?>")?;
        }
        Ok(())
    }

    fn push_doctype(&mut self, raw: &[u8]) -> Result<(), WriteError> {
        let _ = Self::check_xml_str(raw, "XML DOCTYPE is not valid UTF-8")?;
        if raw.starts_with(b"<!DOCTYPE") {
            self.push_bytes(raw)
        } else {
            self.push_tag(b"<!DOCTYPE ", raw, b">")
        }
    }

    fn push_xml_decl(&mut self, enabled: bool) -> Result<(), WriteError> {
        if enabled {
            self.push_bytes(if self.compact {
                b"<?xml version=\"1.0\" encoding=\"UTF-8\"?>"
            } else {
                b"<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
            })?;
        }
        Ok(())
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
        pfx: Option<&[u8]>,
        is_def: bool,
        uri: &[u8],
    ) -> Result<(), WriteError> {
        if is_def {
            self.sink.push_bytes(b" xmlns=")?;
        } else if let Some(p) = pfx {
            self.sink.push_tag(b" xmlns:", p, b"=")?;
        } else {
            return Ok(());
        }
        self.sink.push_escaped(uri, true)
    }

    fn emit_ns_decls(&mut self, elem_idx: u32) -> Result<(), WriteError> {
        if let Some(facts) = self.facts {
            let ns = facts.namespaces();
            if let Some(sc_id) = ns.scope_at(elem_idx)
                && ns
                    .scopes()
                    .get(sc_id as usize)
                    .is_some_and(|s| s.node == elem_idx)
            {
                for b in ns.scope_bindings(sc_id) {
                    self.emit_ns_binding(
                        ns.prefix_bytes(b.prefix),
                        b.prefix == PrefixId::DEFAULT,
                        ns.uri_bytes(b.uri).unwrap_or(&[]),
                    )?;
                }
            }
            return Ok(());
        }
        if let Some(ns) = self.tape.ns_scopes()
            && let Some(sc) = ns.scope_at(elem_idx)
            && sc.node == elem_idx
        {
            let active = ns.in_scope_namespaces(elem_idx);
            let parent = ns
                .scopes()
                .get(sc.parent as usize)
                .filter(|_| sc.parent != crate::model::facts::NsScope::NO_PARENT)
                .map(|p| ns.in_scope_namespaces(p.node))
                .unwrap_or_default();
            for (p, u) in active {
                if p != PrefixId::XML && !parent.contains(&(p, u)) {
                    self.emit_ns_binding(
                        ns.prefix_bytes(p),
                        p == PrefixId::DEFAULT,
                        ns.uri_bytes(u).unwrap_or(&[]),
                    )?;
                }
            }
            if parent
                .iter()
                .any(|&(p, u)| p == PrefixId::DEFAULT && u != NamespaceId::EMPTY)
                && ns.resolve_in_scope(elem_idx, b"").is_none()
            {
                self.sink.push_bytes(b" xmlns=\"\"")?;
            }
        }
        Ok(())
    }

    fn emit_markup_child(
        &mut self,
        cur: usize,
        end: usize,
        depth: usize,
        pretty: bool,
        in_doc: bool,
        emitted: &mut bool,
    ) -> Result<usize, WriteError> {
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
                self.emit_element(cur, depth)?;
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
        let end = doc_idx
            .saturating_add(self.tape.nodes()[doc_idx].n() as usize)
            .min(self.tape.nodes().len());
        let (mut cur, mut emitted) = (doc_idx + 1, false);
        while cur < end {
            cur = self.emit_markup_child(cur, end, 0, false, true, &mut emitted)?;
        }
        Ok(())
    }

    fn emit_element(&mut self, idx: usize, depth: usize) -> Result<(), WriteError> {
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
        let _ = check_qname(tag)?;
        self.sink.push_tag(b"<", tag, b"")?;
        self.emit_ns_decls(idx as u32)?;

        let (mut cur, mut attrs) = (idx + 2, Vec::new());
        while cur + 1 < end
            && nodes[cur].kind() == Some(NodeKind::String)
            && nodes[cur].role() == Some(NodeRole::Key)
            && nodes[cur + 1].kind() == Some(NodeKind::Attr)
        {
            attrs.push((cur, cur + 1));
            cur += 2;
        }
        if self.sink.sort_keys {
            attrs.sort_by(|&(ka, _), &(kb, _)| {
                self.tape
                    .raw_bytes(nodes[ka])
                    .cmp(&self.tape.raw_bytes(nodes[kb]))
            });
        }
        for (k_idx, v_idx) in attrs {
            let an = self.tape.raw_bytes(nodes[k_idx]).unwrap_or(&[]);
            let _ = check_qname(an)?;
            self.sink.push_tag(b" ", an, b"=")?;
            self.sink
                .push_escaped(self.tape.raw_bytes(nodes[v_idx]).unwrap_or(&[]), true)?;
        }

        let (mut has_markup, mut has_text, mut has_any, mut scan) = (false, false, false, cur);
        while scan < end {
            let n = nodes[scan];
            if matches!(n.kind(), Some(NodeKind::Element | NodeKind::Comment))
                || is_pi_at(nodes, scan, end)
            {
                (has_markup, has_any) = (true, true);
                scan = if is_pi_at(nodes, scan, end) {
                    scan + 2
                } else {
                    self.tape.next_sibling(scan)
                };
            } else if n.kind() == Some(NodeKind::Text) {
                (has_text, has_any, scan) = (has_text || !n.is_ws_only(), true, scan + 1);
            } else {
                scan = self.tape.next_sibling(scan);
            }
        }
        if !has_any {
            return self.sink.push_bytes(b"/>");
        }
        self.sink.push_byte(b'>')?;
        let (pretty, mut child, mut emitted) =
            (!self.sink.compact && has_markup && !has_text, cur, false);
        while child < end {
            child = self.emit_markup_child(child, end, depth + 1, pretty, false, &mut emitted)?;
        }
        if pretty {
            self.sink.push_indent(depth)?;
        }
        self.sink.push_tag(b"</", tag, b">")
    }

    fn emit_cdata_if_exact(&mut self, node_idx: u32, text: &[u8]) -> Result<bool, WriteError> {
        let Some(facts) = self.facts else {
            return Ok(false);
        };
        let mut matched: Option<&[u8]> = None;
        for e in facts.facts_for(node_idx) {
            if let FactKind::XmlCdata(sp) = e.kind
                && let Some(b) = facts.resolve_span(sp, self.tape.src())
            {
                if matched.is_some() {
                    return Ok(false);
                }
                matched = Some(b);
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
            let pairs = collect_obj_pairs(self.tape, 0, (root.n() as usize).min(nodes.len()));
            if pairs.len() == 1 {
                let (ki, vi) = pairs[0];
                let key = decode_tape_str(self.tape, nodes[ki], &mut self.scratch).to_vec();
                if check_qname(&key).is_ok() && nodes[vi].kind() != Some(NodeKind::Array) {
                    return self.emit_named_data(&key, vi, 0);
                }
            }
        }
        self.emit_named_data(root_tag.as_bytes(), 0, 0)
    }

    fn emit_named_data(&mut self, tag: &[u8], idx: usize, depth: usize) -> Result<(), WriteError> {
        if depth > MAX_XML_WRITE_DEPTH {
            return Err(WriteError::UnsupportedValue(
                "XML nesting depth limit exceeded",
            ));
        }
        let _ = check_qname(tag)?;
        let nodes = self.tape.nodes();
        let node = nodes[idx];
        match node.kind() {
            Some(NodeKind::Array) => {
                let end = idx.saturating_add(node.n() as usize).min(nodes.len());
                if idx + 1 >= end {
                    return Err(WriteError::UnsupportedValue(EMPTY_LIST_ERR));
                }
                if depth == 0 {
                    self.sink.push_tag(b"<", tag, b">")?;
                }
                let (mut cur, mut first) = (idx + 1, true);
                while cur < end {
                    if depth == 0 {
                        self.sink.push_indent(1)?;
                        self.emit_named_data(b"item", cur, 1)?;
                    } else {
                        if !first {
                            self.sink.push_indent(depth)?;
                        }
                        self.emit_named_data(tag, cur, depth)?;
                    }
                    first = false;
                    cur = self.tape.next_sibling(cur);
                }
                if depth == 0 {
                    self.sink.push_indent(0)?;
                    self.sink.push_tag(b"</", tag, b">")?;
                }
                Ok(())
            }
            Some(NodeKind::Object) => {
                let end = idx.saturating_add(node.n() as usize).min(nodes.len());
                let mut pairs = collect_obj_pairs(self.tape, idx, end);
                if pairs.is_empty() {
                    return self.sink.push_tag(b"<", tag, b"/>");
                }
                if self.sink.sort_keys {
                    let (tape, s1, s2) = (self.tape, &mut self.scratch, &mut self.scratch2);
                    pairs.sort_by(|&(ka, _), &(kb, _)| {
                        decode_tape_str(tape, nodes[ka], s1)
                            .cmp(decode_tape_str(tape, nodes[kb], s2))
                    });
                }
                self.sink.push_tag(b"<", tag, b">")?;
                for (ki, vi) in pairs {
                    let k = decode_tape_str(self.tape, nodes[ki], &mut self.scratch).to_vec();
                    self.sink.push_indent(depth + 1)?;
                    self.emit_named_data(&k, vi, depth + 1)?;
                }
                self.sink.push_indent(depth)?;
                self.sink.push_tag(b"</", tag, b">")
            }
            Some(NodeKind::Null) => self.sink.push_tag(b"<", tag, b"/>"),
            _ => {
                self.sink.push_tag(b"<", tag, b">")?;
                match node.kind() {
                    Some(NodeKind::True) => self.sink.push_bytes(b"true")?,
                    Some(NodeKind::False) => self.sink.push_bytes(b"false")?,
                    Some(NodeKind::Number) => self
                        .sink
                        .push_bytes(self.tape.raw_bytes(node).unwrap_or(b"0"))?,
                    Some(NodeKind::Int) => self
                        .sink
                        .push_buf_fn(|b| write_i64_bytes(node.lo() as i64, b))?,
                    Some(NodeKind::Uint) => {
                        self.sink.push_buf_fn(|b| write_u64_bytes(node.lo(), b))?
                    }
                    Some(NodeKind::Float) => self.sink.push_f64(f64::from_bits(node.lo()))?,
                    Some(NodeKind::Date32) => self
                        .sink
                        .push_buf_fn(|b| write_date32_bytes(node.lo() as i32, b))?,
                    #[cfg(feature = "__columnar")]
                    Some(NodeKind::Timestamp64) => {
                        let u = [
                            TimeUnit::Second,
                            TimeUnit::Millisecond,
                            TimeUnit::Microsecond,
                            TimeUnit::Nanosecond,
                        ][((node.n() >> 16) & 3) as usize];
                        self.sink.push_buf_fn(|b| {
                            write_timestamp64_bytes(
                                node.lo() as i64,
                                u,
                                (node.n() & 0xFFFF) as u16,
                                b,
                            )
                        })?;
                    }
                    Some(NodeKind::Decimal64) => self.sink.push_buf_fn(|b| {
                        write_decimal128_bytes(
                            i128::from(node.lo() as i64),
                            ((node.n() >> 8) & 0xFF) as i8,
                            b,
                        )
                    })?,
                    Some(NodeKind::Bytes) => self
                        .sink
                        .push_base64(self.tape.raw_bytes(node).unwrap_or(&[]))?,
                    Some(NodeKind::String | NodeKind::Text) => {
                        let raw = decode_tape_str(self.tape, node, &mut self.scratch).to_vec();
                        self.sink.push_escaped(&raw, false)?;
                    }
                    _ => {}
                }
                self.sink.push_tag(b"</", tag, b">")
            }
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
                Some(NodeKind::Element) => em.emit_element(0, 0),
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
            write_scalar_xml(root_tag.as_bytes(), value, 0, sink)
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
    sink: &mut XmlSink<'_>,
) -> Result<(), WriteError> {
    if depth > MAX_XML_WRITE_DEPTH {
        return Err(WriteError::UnsupportedValue(
            "XML nesting depth limit exceeded",
        ));
    }
    let _ = check_qname(tag)?;
    match val {
        ScalarValue::Null | ScalarValue::Absent => sink.push_tag(b"<", tag, b"/>"),
        ScalarValue::List(items) if items.is_empty() => {
            Err(WriteError::UnsupportedValue(EMPTY_LIST_ERR))
        }
        ScalarValue::List(items) if depth == 0 => sink.emit_wrapped(tag, |s| {
            for item in items {
                s.push_indent(1)?;
                write_scalar_xml(b"item", item, 1, s)?;
            }
            s.push_indent(0)
        }),
        ScalarValue::List(items) => {
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    sink.push_indent(depth)?;
                }
                write_scalar_xml(tag, item, depth, sink)?;
            }
            Ok(())
        }
        ScalarValue::Struct(fields) if fields.is_empty() => sink.push_tag(b"<", tag, b"/>"),
        ScalarValue::Struct(fields) => {
            let mut order: Vec<usize> = (0..fields.len()).collect();
            if sink.sort_keys {
                order.sort_by(|&a, &b| fields[a].0.cmp(&fields[b].0));
            }
            sink.emit_wrapped(tag, |s| {
                for idx in order {
                    s.push_indent(depth + 1)?;
                    write_scalar_xml(fields[idx].0.as_bytes(), &fields[idx].1, depth + 1, s)?;
                }
                s.push_indent(depth)
            })
        }
        ScalarValue::Variant(raw) => write_scalar_xml(tag, &variant_to_scalar(raw), depth, sink),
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
    col: &ColumnVector<'_>,
    row: usize,
    depth: usize,
    sink: &mut XmlSink<'_>,
) -> Result<(), WriteError> {
    if !col.is_valid(row) {
        return Ok(());
    }
    if let ColumnData::Dictionary { keys, values } = &col.data {
        return write_col_row_xml(tag, values, keys.get(row), depth, sink);
    }
    sink.push_indent(depth)?;
    write_scalar_xml(tag, &col.slice_row_typed_scalar(row), depth, sink)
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
            let _ = check_qname(name.as_bytes())?;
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
        self.ensure_cols(column_names, column_names.len().max(schema.len()))?;
        self.with_sink(out, |_, _| Ok(()))
    }

    fn write_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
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
        self.with_sink(out, |this, sink| {
            sink.push_indent(0)?;
            sink.push_tag(b"</", this.opts.root_tag.as_bytes(), b">\n")
        })?;
        out.flush()?;
        Ok(WriteReport {
            bytes_written: self.bytes_written,
            dropped_facts: FactMask::NONE,
        })
    }
}
