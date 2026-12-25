//! Streaming YAML 1.2 writer implementing [`crate::model::write::FormatWriter`] and
//! [`crate::model::write::FormatBatchWriter`] directly over [`crate::host::ByteWrite`]
//! (`no_std + alloc`, `#![forbid(unsafe_code)]`, zero global state).

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::host::ByteWrite;
use crate::model::facts::{FactKind, FactMask, FactStyle, TreeFacts};
use crate::model::format::FormatId;
use crate::model::write::{
    FormatWriter, WriteError, WriteOptions, WriteReport, encode_base64_std, present_facts,
    write_date32_bytes, write_decimal128_bytes, write_f64_display_bytes, write_i64_bytes,
    write_u64_bytes,
};
use crate::model::{Node, NodeKind, NodeRole, TreeTape, node_flags};

use super::cst::{QuotingPolicy, YamlScalarStyle, format_yaml_string, needs_quoting};

#[cfg(feature = "__columnar")]
use crate::model::columnar::{
    ColumnData, ColumnVector, LogicalType, ScalarValue, TimeUnit, VariantRef, VectorBatch,
    decode_variant_framed,
};
#[cfg(feature = "__columnar")]
use crate::model::write::{FormatBatchWriter, write_i128_bytes, write_timestamp64_bytes};

const FLUSH_THRESHOLD: usize = 16 * 1024;
const MAX_YAML_WRITE_DEPTH: usize = 512;

/// Policy governing non-native semantic facts encountered when serializing a [`TreeTape`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FactsPolicy {
    /// Drop facts the target format cannot represent and report them in [`WriteReport::dropped_facts`].
    #[default]
    Drop,
    /// Refuse serialization with [`WriteError::UnsupportedValue`] when any fact would be dropped.
    Refuse,
}

/// Extended options for [`YamlWriter`] and [`YamlBatchWriter`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct YamlWriteOptions {
    /// Shared format-agnostic writer options (`indent`, `compact`, `sort_keys`, `ascii`, ...).
    pub base: WriteOptions,
    /// String quoting policy (`Yaml11Safe` default or `Yaml12Strict`).
    pub quoting: QuotingPolicy,
    /// Emit an explicit `---` document start marker before the first document as well as
    /// subsequent documents (multi-doc streams always separate documents with `---`).
    pub explicit_doc_start: bool,
    /// Policy for semantic facts outside YAML's native [`FactMask`].
    pub facts_policy: FactsPolicy,
}

impl Default for YamlWriteOptions {
    #[inline]
    fn default() -> Self {
        Self {
            base: WriteOptions::default(),
            quoting: QuotingPolicy::Yaml11Safe,
            explicit_doc_start: false,
            facts_policy: FactsPolicy::Drop,
        }
    }
}

fn validate_yaml_opts(opts: &WriteOptions) -> Result<(), WriteError> {
    if opts.tab {
        return Err(WriteError::BadOption(
            "YAML does not allow tab indentation (--tab)",
        ));
    }
    if opts.indent > 7 {
        return Err(WriteError::BadOption("indent must be between 0 and 7"));
    }
    Ok(())
}

struct YamlSink<'a> {
    out: &'a mut dyn ByteWrite,
    buf: Vec<u8>,
    written: u64,
    indent_step: usize,
    compact: bool,
    sort_keys: bool,
    ascii: bool,
    quoting: QuotingPolicy,
}

impl<'a> YamlSink<'a> {
    fn new(out: &'a mut dyn ByteWrite, opts: &YamlWriteOptions) -> Self {
        Self {
            out,
            buf: Vec::with_capacity(FLUSH_THRESHOLD),
            written: 0,
            indent_step: usize::from(opts.base.indent).max(1),
            compact: opts.base.compact,
            sort_keys: opts.base.sort_keys,
            ascii: opts.base.ascii,
            quoting: opts.quoting,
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
        self.emit_buf(|b| b.extend_from_slice(s))
    }

    #[inline]
    fn push_spaces(&mut self, cols: usize) -> Result<(), WriteError> {
        self.emit_buf(|b| b.resize(b.len() + cols, b' '))
    }

    #[inline]
    fn emit_buf(&mut self, f: impl FnOnce(&mut Vec<u8>)) -> Result<(), WriteError> {
        f(&mut self.buf);
        if self.buf.len() >= FLUSH_THRESHOLD {
            self.flush_buf()?;
        }
        Ok(())
    }

    fn emit_buf_str(
        &mut self,
        flow: bool,
        k: bool,
        ind: usize,
        f: impl FnOnce(&mut Vec<u8>),
    ) -> Result<(), WriteError> {
        let mut tmp = Vec::with_capacity(32);
        f(&mut tmp);
        self.emit_string(&tmp, flow, k, ind, None)
    }

    fn emit_binary(
        &mut self,
        raw: &[u8],
        flow: bool,
        k: bool,
        ind: usize,
    ) -> Result<(), WriteError> {
        let mut b64 = String::new();
        encode_base64_std(raw, &mut b64);
        self.push_bytes(b"!!binary ")?;
        self.emit_string(b64.as_bytes(), flow, k, ind, None)
    }

    fn emit_f64(&mut self, f: f64) -> Result<(), WriteError> {
        if f.is_nan() {
            self.push_bytes(b".nan")
        } else if f.is_infinite() {
            self.push_bytes(if f.is_sign_negative() {
                b"-.inf"
            } else {
                b".inf"
            })
        } else {
            self.emit_buf(|buf| {
                let start = buf.len();
                write_f64_display_bytes(f, buf);
                if !buf[start..]
                    .iter()
                    .any(|&b| matches!(b, b'.' | b'e' | b'E'))
                {
                    buf.extend_from_slice(b".0");
                }
            })
        }
    }

    fn emit_comments(
        &mut self,
        comments: &[&[u8]],
        indent: usize,
        mut at_ind: bool,
    ) -> Result<(), WriteError> {
        for &raw in comments {
            let s = raw.trim_ascii_end();
            for line in s.split(|&b| b == b'\n') {
                let line = line.strip_suffix(b"\r").unwrap_or(line);
                if !core::mem::take(&mut at_ind) {
                    self.push_spaces(indent)?;
                }
                if !line.starts_with(b"#") {
                    self.push_bytes(b"# ")?;
                }
                self.push_bytes(line)?;
                self.push_byte(b'\n')?;
            }
        }
        Ok(())
    }

    fn emit_string(
        &mut self,
        bytes: &[u8],
        flow: bool,
        is_key: bool,
        content_indent: usize,
        preferred: Option<YamlScalarStyle>,
    ) -> Result<(), WriteError> {
        let Ok(s) = core::str::from_utf8(bytes) else {
            return Err(WriteError::UnsupportedValue("invalid UTF-8 string in YAML"));
        };
        if self.ascii && !s.is_ascii() {
            return self.emit_buf(|b| write_yaml_dq_ascii(s, b));
        }
        let block_ok = !flow
            && !is_key
            && !s.contains('\r')
            && s.chars()
                .all(|c| matches!(c, '\n' | '\t') || is_yaml_printable(c));
        let eff = if block_ok && preferred.is_none() && s.contains('\n') {
            Some(YamlScalarStyle::Literal)
        } else {
            preferred
        };
        if block_ok
            && matches!(
                eff,
                Some(YamlScalarStyle::Literal | YamlScalarStyle::Folded)
            )
        {
            let (_, _, formatted) = format_yaml_string(
                s,
                Some(YamlScalarStyle::Literal),
                false,
                false,
                self.quoting,
                content_indent,
                b"\n",
            );
            return self.push_bytes(formatted.strip_suffix(b"\n").unwrap_or(&formatted));
        }
        if !needs_quoting(s, flow, is_key, self.quoting)
            && !matches!(eff, Some(YamlScalarStyle::Single | YamlScalarStyle::Double))
        {
            return self.push_bytes(bytes);
        }
        let (_, _, formatted) =
            format_yaml_string(s, eff, flow, is_key, self.quoting, content_indent, b"\n");
        self.push_bytes(&formatted)
    }
}

#[inline]
const fn is_yaml_printable(ch: char) -> bool {
    let cp = ch as u32;
    matches!(cp, 0x20..=0x7E | 0xA1..=0xD7FF | 0xE000..=0xFFFD | 0x1_0000..=0x10_FFFF)
        && !matches!(cp, 0x2028 | 0x2029 | 0xFEFF)
}

fn write_yaml_dq_ascii(s: &str, out: &mut Vec<u8>) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push(b'"');
    for ch in s.chars() {
        let esc = match ch {
            '\0' => b'0',
            '\x07' => b'a',
            '\x08' => b'b',
            '\t' => b't',
            '\n' => b'n',
            '\x0B' => b'v',
            '\x0C' => b'f',
            '\r' => b'r',
            '\x1B' => b'e',
            '"' => b'"',
            '\\' => b'\\',
            _ => 0,
        };
        if esc != 0 {
            out.extend_from_slice(&[b'\\', esc]);
        } else if matches!(ch as u32, 0x20..=0x7E) {
            out.push(ch as u8);
        } else {
            let cp = ch as u32;
            let (pfx, n) = match cp {
                ..=0xFF => (b'x', 2),
                0x100..=0xFFFF => (b'u', 4),
                _ => (b'U', 8),
            };
            out.extend_from_slice(&[b'\\', pfx]);
            for sh in (0..n).rev() {
                out.push(HEX[((cp >> (sh * 4)) & 0xF) as usize]);
            }
        }
    }
    out.push(b'"');
}

struct NodeDec<'a> {
    comments: Vec<&'a [u8]>,
    tag: Option<&'a [u8]>,
    anchor: Option<&'a [u8]>,
    alias: Option<&'a [u8]>,
    is_flow: bool,
    scalar_style: Option<YamlScalarStyle>,
}

fn inspect_facts<'a>(facts: Option<&'a TreeFacts>, src: &'a [u8], idx: usize) -> NodeDec<'a> {
    let mut dec = NodeDec {
        comments: Vec::new(),
        tag: None,
        anchor: None,
        alias: None,
        is_flow: false,
        scalar_style: None,
    };
    let Some(f) = facts else { return dec };
    for entry in f.facts_for(idx as u32) {
        match entry.kind {
            FactKind::Comment(sp) => {
                if let Some(b) = f.resolve_span(sp, src) {
                    dec.comments.push(b);
                }
            }
            FactKind::YamlTag(sp) => dec.tag = f.resolve_span(sp, src),
            FactKind::YamlAnchor(sp) => dec.anchor = f.resolve_span(sp, src),
            FactKind::YamlAlias(sp) => dec.alias = f.resolve_span(sp, src),
            FactKind::Style(FactStyle::Flow) => dec.is_flow = true,
            FactKind::Style(FactStyle::Plain) => dec.scalar_style = Some(YamlScalarStyle::Plain),
            FactKind::Style(FactStyle::Single) => dec.scalar_style = Some(YamlScalarStyle::Single),
            FactKind::Style(FactStyle::Double) => dec.scalar_style = Some(YamlScalarStyle::Double),
            FactKind::Style(FactStyle::Literal) => {
                dec.scalar_style = Some(YamlScalarStyle::Literal);
            }
            FactKind::Style(FactStyle::Folded) => dec.scalar_style = Some(YamlScalarStyle::Folded),
            _ => {}
        }
    }
    dec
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

struct TapeEmitter<'a, 'b, 'c> {
    tape: &'a TreeTape<'a>,
    facts: Option<&'a TreeFacts>,
    sink: &'b mut YamlSink<'c>,
    scratch: Vec<u8>,
    scratch2: Vec<u8>,
    emitted_anchors: Vec<Vec<u8>>,
    dropped_extra: FactMask,
}

impl<'a, 'b, 'c> TapeEmitter<'a, 'b, 'c> {
    fn emit_props(&mut self, dec: &NodeDec<'_>, trail_sp: bool) -> Result<bool, WriteError> {
        let mut wrote = false;
        if let Some(clean) = dec
            .anchor
            .map(|a| a.strip_prefix(b"&").unwrap_or(a))
            .filter(|a| !a.is_empty())
        {
            self.sink.push_byte(b'&')?;
            self.sink.push_bytes(clean)?;
            if !self.emitted_anchors.iter().any(|a| a.as_slice() == clean) {
                self.emitted_anchors.push(clean.to_vec());
            }
            wrote = true;
        }
        if let Some(tag) = dec.tag.filter(|t| !t.is_empty()) {
            if wrote {
                self.sink.push_byte(b' ')?;
            }
            if !tag.starts_with(b"!") {
                self.sink.push_byte(b'!')?;
            }
            self.sink.push_bytes(tag)?;
            wrote = true;
        }
        if wrote && trail_sp {
            self.sink.push_byte(b' ')?;
        }
        Ok(wrote)
    }

    fn emit_node(
        &mut self,
        idx: usize,
        indent: usize,
        flow: bool,
        depth: usize,
    ) -> Result<(), WriteError> {
        if depth > MAX_YAML_WRITE_DEPTH {
            return Err(WriteError::UnsupportedValue(
                "YAML nesting depth limit exceeded",
            ));
        }
        let nodes = self.tape.nodes();
        let Some(&node) = nodes.get(idx) else {
            return self.sink.push_bytes(b"null");
        };
        let dec = inspect_facts(self.facts, self.tape.src(), idx);
        if let Some(alias) = dec.alias {
            let clean = alias.strip_prefix(b"*").unwrap_or(alias);
            if !clean.is_empty() && self.emitted_anchors.iter().any(|a| a.as_slice() == clean) {
                self.sink.push_byte(b'*')?;
                return self.sink.push_bytes(clean);
            }
            self.dropped_extra.insert(FactMask::YAML_ALIAS);
        }
        let node_flow = flow || self.sink.compact || dec.is_flow;
        match node.kind() {
            Some(NodeKind::Array) => self.emit_array(idx, indent, node_flow, depth, &dec),
            Some(NodeKind::Object) => self.emit_object(idx, indent, node_flow, depth, &dec),
            Some(NodeKind::Document) => {
                let end = idx.saturating_add(node.n() as usize).min(nodes.len());
                let mut cur = idx + 1;
                while cur < end {
                    if nodes[cur].kind() == Some(NodeKind::Element) {
                        return self.emit_element(cur, indent, node_flow, depth);
                    }
                    cur = if nodes[cur].kind() == Some(NodeKind::String)
                        && nodes[cur].role() == Some(NodeRole::Key)
                    {
                        cur + 2
                    } else {
                        self.tape.next_sibling(cur)
                    };
                }
                self.sink.push_bytes(b"null")
            }
            Some(NodeKind::Element) => self.emit_element(idx, indent, node_flow, depth),
            _ => {
                self.emit_props(&dec, true)?;
                self.emit_scalar(node, node_flow, false, indent, dec.scalar_style)
            }
        }
    }

    fn emit_scalar(
        &mut self,
        node: Node,
        flow: bool,
        is_key: bool,
        indent: usize,
        preferred: Option<YamlScalarStyle>,
    ) -> Result<(), WriteError> {
        match node.kind() {
            Some(NodeKind::Null) => self.sink.push_bytes(b"null"),
            Some(NodeKind::True) => self.sink.push_bytes(b"true"),
            Some(NodeKind::False) => self.sink.push_bytes(b"false"),
            Some(NodeKind::Number) => self
                .sink
                .push_bytes(self.tape.raw_bytes(node).unwrap_or(b"0")),
            Some(NodeKind::Int) => self.sink.emit_buf(|b| write_i64_bytes(node.lo() as i64, b)),
            Some(NodeKind::Uint) => self.sink.emit_buf(|b| write_u64_bytes(node.lo(), b)),
            Some(NodeKind::Float) => self.sink.emit_f64(f64::from_bits(node.lo())),
            Some(NodeKind::Date32) => self.sink.emit_buf_str(flow, is_key, indent, |b| {
                write_date32_bytes(node.lo() as i32, b)
            }),
            #[cfg(feature = "__columnar")]
            Some(NodeKind::Timestamp64) => {
                let u = [
                    TimeUnit::Second,
                    TimeUnit::Millisecond,
                    TimeUnit::Microsecond,
                    TimeUnit::Nanosecond,
                ][((node.n() >> 16) & 3) as usize];
                self.sink.emit_buf_str(flow, is_key, indent, |b| {
                    write_timestamp64_bytes(node.lo() as i64, u, (node.n() & 0xFFFF) as u16, b)
                })
            }
            Some(NodeKind::Decimal64) => self.sink.emit_buf(|b| {
                write_decimal128_bytes(
                    i128::from(node.lo() as i64),
                    ((node.n() >> 8) & 0xFF) as i8,
                    b,
                )
            }),
            Some(NodeKind::Bytes) => self.sink.emit_binary(
                self.tape.raw_bytes(node).unwrap_or(&[]),
                flow,
                is_key,
                indent,
            ),
            Some(NodeKind::String | NodeKind::Text) => {
                let s = decode_tape_str(self.tape, node, &mut self.scratch);
                self.sink.emit_string(s, flow, is_key, indent, preferred)
            }
            _ => self.sink.push_bytes(b"null"),
        }
    }

    fn emit_block_lead(
        &mut self,
        first: bool,
        had_props: bool,
        indent: usize,
        comments: &[&[u8]],
    ) -> Result<(), WriteError> {
        if !first || had_props {
            self.sink.push_byte(b'\n')?;
        }
        if !comments.is_empty() {
            self.sink
                .emit_comments(comments, indent, first && !had_props)?;
            self.sink.push_spaces(indent)
        } else if !first || had_props {
            self.sink.push_spaces(indent)
        } else {
            Ok(())
        }
    }

    fn emit_array(
        &mut self,
        idx: usize,
        indent: usize,
        flow: bool,
        depth: usize,
        dec: &NodeDec<'_>,
    ) -> Result<(), WriteError> {
        let end = idx
            .saturating_add(self.tape.nodes()[idx].n() as usize)
            .min(self.tape.nodes().len());
        if idx + 1 >= end {
            self.emit_props(dec, true)?;
            return self.sink.push_bytes(b"[]");
        }
        let had_props = self.emit_props(dec, flow)?;
        if flow {
            self.sink.push_byte(b'[')?;
        }
        let (mut cur, mut first, child_ind) = (idx + 1, true, indent + self.sink.indent_step);
        while cur < end {
            if flow {
                if !first {
                    self.sink.push_bytes(b", ")?;
                }
                self.emit_node(cur, indent, true, depth + 1)?;
            } else {
                let item_dec = inspect_facts(self.facts, self.tape.src(), cur);
                self.emit_block_lead(first, had_props, indent, &item_dec.comments)?;
                if self.is_nonempty_block(cur) {
                    self.sink.push_bytes(b"-\n")?;
                    self.sink.push_spaces(child_ind)?;
                } else {
                    self.sink.push_bytes(b"- ")?;
                }
                self.emit_node(cur, child_ind, false, depth + 1)?;
            }
            first = false;
            cur = self.tape.next_sibling(cur);
        }
        if flow {
            self.sink.push_byte(b']')
        } else {
            Ok(())
        }
    }

    fn emit_object(
        &mut self,
        idx: usize,
        indent: usize,
        flow: bool,
        depth: usize,
        dec: &NodeDec<'_>,
    ) -> Result<(), WriteError> {
        let nodes = self.tape.nodes();
        let end = idx.saturating_add(nodes[idx].n() as usize).min(nodes.len());
        let (mut pairs, mut ki) = (Vec::new(), idx + 1);
        while ki < end {
            let vi = self.tape.next_sibling(ki);
            if vi >= end {
                break;
            }
            pairs.push((ki, vi));
            ki = self.tape.next_sibling(vi);
        }
        if pairs.is_empty() {
            self.emit_props(dec, true)?;
            return self.sink.push_bytes(b"{}");
        }
        if self.sink.sort_keys {
            let (tape, s1, s2) = (self.tape, &mut self.scratch, &mut self.scratch2);
            pairs.sort_by(|&(ka, _), &(kb, _)| {
                decode_tape_str(tape, nodes[ka], s1).cmp(decode_tape_str(tape, nodes[kb], s2))
            });
        }
        let had_props = self.emit_props(dec, flow)?;
        if flow {
            self.sink.push_byte(b'{')?;
        }
        let child_ind = indent + self.sink.indent_step;
        for (i, &(k_idx, v_idx)) in pairs.iter().enumerate() {
            if flow {
                if i > 0 {
                    self.sink.push_bytes(b", ")?;
                }
                self.emit_key(k_idx, true, indent)?;
                self.sink.push_bytes(b": ")?;
                self.emit_node(v_idx, indent, true, depth + 1)?;
                continue;
            }
            let kdec = inspect_facts(self.facts, self.tape.src(), k_idx);
            self.emit_block_lead(i == 0, had_props, indent, &kdec.comments)?;
            self.emit_key(k_idx, false, indent)?;
            if self.is_nonempty_block(v_idx) {
                self.sink.push_bytes(b":\n")?;
                self.sink.push_spaces(child_ind)?;
                self.emit_node(v_idx, child_ind, false, depth + 1)?;
            } else {
                self.sink.push_bytes(b": ")?;
                let (vstart, wbefore) = (self.sink.buf.len(), self.sink.written);
                self.emit_node(v_idx, child_ind, false, depth + 1)?;
                if self.sink.written == wbefore
                    && !self.sink.buf[vstart..].contains(&b'\n')
                    && let Some(&fc) = inspect_facts(self.facts, self.tape.src(), v_idx)
                        .comments
                        .first()
                {
                    let line = fc.split(|&b| b == b'\n').next().unwrap_or(&[]);
                    let line = line.strip_suffix(b"\r").unwrap_or(line);
                    if !line.is_empty() {
                        self.sink
                            .push_bytes(if line.starts_with(b"#") { b" " } else { b" # " })?;
                        self.sink.push_bytes(line)?;
                    }
                }
            }
        }
        if flow {
            self.sink.push_byte(b'}')
        } else {
            Ok(())
        }
    }

    fn emit_key(&mut self, k_idx: usize, flow: bool, indent: usize) -> Result<(), WriteError> {
        let dec = inspect_facts(self.facts, self.tape.src(), k_idx);
        self.emit_props(&dec, true)?;
        self.emit_scalar(
            self.tape.nodes()[k_idx],
            flow,
            true,
            indent,
            dec.scalar_style,
        )
    }

    fn emit_element(
        &mut self,
        idx: usize,
        indent: usize,
        flow: bool,
        depth: usize,
    ) -> Result<(), WriteError> {
        if depth > MAX_YAML_WRITE_DEPTH {
            return Err(WriteError::UnsupportedValue(
                "YAML nesting depth limit exceeded",
            ));
        }
        let nodes = self.tape.nodes();
        let end = idx.saturating_add(nodes[idx].n() as usize).min(nodes.len());
        let mut children: Vec<(&[u8], Vec<usize>)> = Vec::new();
        let (mut text, mut cur) = (Vec::new(), idx + 2);
        while cur < end {
            let n = nodes[cur];
            match n.kind() {
                Some(NodeKind::String) if n.role() == Some(NodeRole::Key) => cur += 2,
                Some(NodeKind::Element) => {
                    let tag = nodes
                        .get(cur + 1)
                        .and_then(|tn| self.tape.raw_bytes(*tn))
                        .unwrap_or(b"item");
                    if let Some((_, list)) = children.iter_mut().find(|(t, _)| *t == tag) {
                        list.push(cur);
                    } else {
                        children.push((tag, alloc::vec![cur]));
                    }
                    cur = self.tape.next_sibling(cur);
                }
                Some(NodeKind::Text) if !n.is_ws_only() => {
                    text.extend_from_slice(self.tape.raw_bytes(n).unwrap_or(&[]));
                    cur += 1;
                }
                _ => cur = self.tape.next_sibling(cur),
            }
        }
        if children.is_empty() {
            return self.sink.emit_string(&text, flow, false, indent, None);
        }
        if self.sink.sort_keys {
            children.sort_by(|a, b| a.0.cmp(b.0));
        }
        let child_ind = indent + self.sink.indent_step;
        if flow {
            self.sink.push_byte(b'{')?;
        }
        for (i, (tag, list)) in children.iter().enumerate() {
            if i > 0 {
                self.sink.push_bytes(if flow { b", " } else { b"\n" })?;
                if !flow {
                    self.sink.push_spaces(indent)?;
                }
            }
            self.sink.emit_string(tag, flow, true, indent, None)?;
            if list.len() == 1 {
                self.sink.push_bytes(b": ")?;
                self.emit_element(
                    list[0],
                    if flow { indent } else { child_ind },
                    flow,
                    depth + 1,
                )?;
            } else {
                self.sink.push_bytes(if flow { b": [" } else { b":\n" })?;
                for (j, &c) in list.iter().enumerate() {
                    if j > 0 {
                        self.sink.push_bytes(if flow { b", " } else { b"\n" })?;
                    }
                    if !flow {
                        self.sink.push_spaces(child_ind)?;
                        self.sink.push_bytes(b"- ")?;
                    }
                    let ci = if flow {
                        indent
                    } else {
                        child_ind + self.sink.indent_step
                    };
                    self.emit_element(c, ci, flow, depth + 1)?;
                }
                if flow {
                    self.sink.push_byte(b']')?;
                }
            }
        }
        if flow {
            self.sink.push_byte(b'}')
        } else {
            Ok(())
        }
    }

    fn is_nonempty_block(&self, idx: usize) -> bool {
        if self.sink.compact {
            return false;
        }
        let Some(&node) = self.tape.nodes().get(idx) else {
            return false;
        };
        if !matches!(node.kind(), Some(NodeKind::Array | NodeKind::Object)) {
            return false;
        }
        let dec = inspect_facts(self.facts, self.tape.src(), idx);
        if dec.is_flow {
            return false;
        }
        if let Some(alias) = dec.alias {
            let clean = alias.strip_prefix(b"*").unwrap_or(alias);
            if self.emitted_anchors.iter().any(|a| a.as_slice() == clean) {
                return false;
            }
        }
        idx + 1
            < idx
                .saturating_add(node.n() as usize)
                .min(self.tape.nodes().len())
    }
}

/// Streaming YAML 1.2 document writer implementing [`FormatWriter`].
#[derive(Debug, Clone)]
pub struct YamlWriter {
    opts: YamlWriteOptions,
    docs_written: u64,
    bytes_written: u64,
}

impl YamlWriter {
    /// Creates a new [`YamlWriter`] from shared [`WriteOptions`].
    pub fn new(opts: WriteOptions) -> Result<Self, WriteError> {
        Self::with_options(YamlWriteOptions {
            base: opts,
            ..Default::default()
        })
    }

    /// Creates a new [`YamlWriter`] with full [`YamlWriteOptions`].
    pub fn with_options(opts: YamlWriteOptions) -> Result<Self, WriteError> {
        validate_yaml_opts(&opts.base)?;
        Ok(Self {
            opts,
            docs_written: 0,
            bytes_written: 0,
        })
    }

    fn write_doc(
        &mut self,
        out: &mut dyn ByteWrite,
        f: impl FnOnce(&mut YamlSink<'_>) -> Result<FactMask, WriteError>,
    ) -> Result<WriteReport, WriteError> {
        let mut sink = YamlSink::new(out, &self.opts);
        if self.docs_written > 0 || self.opts.explicit_doc_start {
            sink.push_bytes(b"---\n")?;
        }
        let dropped_facts = f(&mut sink)?;
        sink.push_byte(b'\n')?;
        sink.flush_buf()?;
        self.docs_written += 1;
        self.bytes_written += sink.written;
        Ok(WriteReport {
            bytes_written: sink.written,
            dropped_facts,
        })
    }
}

impl FormatWriter for YamlWriter {
    #[inline]
    fn format(&self) -> FormatId {
        FormatId::Yaml
    }

    fn write_tree(
        &mut self,
        tape: &TreeTape<'_>,
        facts: Option<&TreeFacts>,
        out: &mut dyn ByteWrite,
    ) -> Result<WriteReport, WriteError> {
        let mut dropped = present_facts(tape, facts) - FormatId::Yaml.caps().native_facts;
        if self.opts.facts_policy == FactsPolicy::Refuse && !dropped.is_empty() {
            return Err(WriteError::UnsupportedValue(
                "cannot represent non-YAML facts under strict facts policy",
            ));
        }
        let refuse = self.opts.facts_policy == FactsPolicy::Refuse;
        self.write_doc(out, |sink| {
            let root_dec = inspect_facts(facts, tape.src(), 0);
            if !sink.compact && !root_dec.comments.is_empty() {
                sink.emit_comments(&root_dec.comments, 0, false)?;
            }
            let mut em = TapeEmitter {
                tape,
                facts,
                sink,
                scratch: Vec::new(),
                scratch2: Vec::new(),
                emitted_anchors: Vec::new(),
                dropped_extra: FactMask::NONE,
            };
            em.emit_node(0, 0, em.sink.compact, 0)?;
            dropped |= em.dropped_extra;
            if refuse && !dropped.is_empty() {
                return Err(WriteError::UnsupportedValue(
                    "cannot preserve YAML alias under strict facts policy",
                ));
            }
            Ok(dropped)
        })
    }

    #[cfg(feature = "__columnar")]
    fn write_scalar(
        &mut self,
        value: &ScalarValue,
        out: &mut dyn ByteWrite,
    ) -> Result<WriteReport, WriteError> {
        self.write_doc(out, |sink| {
            let compact = sink.compact;
            write_scalar_yaml(value, 0, compact, 0, sink)?;
            Ok(FactMask::NONE)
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
fn is_block_variant(vr: &VariantRef<'_>) -> bool {
    matches!(vr, VariantRef::Array(a) if !a.is_empty())
        || matches!(vr, VariantRef::Object(o) if !o.is_empty())
}

#[cfg(feature = "__columnar")]
fn is_block_scalar(val: &ScalarValue, flow: bool) -> bool {
    !flow
        && match val {
            ScalarValue::List(items) => !items.is_empty(),
            ScalarValue::Struct(fields) => !fields.is_empty(),
            ScalarValue::Variant(raw) => decode_variant_framed(raw)
                .and_then(|(m, v)| VariantRef::decode(m, v))
                .is_some_and(|vr| is_block_variant(&vr)),
            _ => false,
        }
}

#[cfg(feature = "__columnar")]
fn variant_to_scalar(raw: &[u8]) -> ScalarValue {
    decode_variant_framed(raw)
        .and_then(|(m, v)| VariantRef::decode(m, v).map(|vr| vr.to_scalar(v, true)))
        .unwrap_or(ScalarValue::Null)
}

#[cfg(feature = "__columnar")]
fn write_scalar_yaml(
    val: &ScalarValue,
    indent: usize,
    flow: bool,
    depth: usize,
    sink: &mut YamlSink<'_>,
) -> Result<(), WriteError> {
    if depth > MAX_YAML_WRITE_DEPTH {
        return Err(WriteError::UnsupportedValue(
            "YAML nesting depth limit exceeded",
        ));
    }
    match val {
        ScalarValue::Null | ScalarValue::Absent => sink.push_bytes(b"null"),
        ScalarValue::Bool(b) => sink.push_bytes(if *b { b"true" } else { b"false" }),
        ScalarValue::Int32(v) => sink.emit_buf(|b| write_i64_bytes(i64::from(*v), b)),
        ScalarValue::Int64(v) => sink.emit_buf(|b| write_i64_bytes(*v, b)),
        ScalarValue::UInt64(v) => sink.emit_buf(|b| write_u64_bytes(*v, b)),
        ScalarValue::Int128(v) => sink.emit_buf(|b| write_i128_bytes(*v, b)),
        ScalarValue::Decimal128 { value, scale, .. } => {
            sink.emit_buf(|b| write_decimal128_bytes(*value, *scale, b))
        }
        ScalarValue::Date32(d) => {
            sink.emit_buf_str(flow, false, indent, |b| write_date32_bytes(*d, b))
        }
        ScalarValue::Timestamp64 { ticks, tz_id, unit } => {
            sink.emit_buf_str(flow, false, indent, |b| {
                write_timestamp64_bytes(*ticks, *unit, *tz_id, b)
            })
        }
        ScalarValue::Float64(f) => sink.emit_f64(*f),
        ScalarValue::Utf8(s) => sink.emit_string(s.as_bytes(), flow, false, indent, None),
        ScalarValue::Binary(b) => sink.emit_binary(b, flow, false, indent),
        ScalarValue::Variant(raw) => {
            write_scalar_yaml(&variant_to_scalar(raw), indent, flow, depth + 1, sink)
        }
        ScalarValue::List(items) if items.is_empty() => sink.push_bytes(b"[]"),
        ScalarValue::List(items) => {
            if flow {
                sink.push_byte(b'[')?;
            }
            let child_ind = indent + sink.indent_step;
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    sink.push_bytes(if flow { b", " } else { b"\n" })?;
                    if !flow {
                        sink.push_spaces(indent)?;
                    }
                }
                if !flow {
                    let blk = is_block_scalar(item, false);
                    sink.push_bytes(if blk { b"-\n" } else { b"- " })?;
                    if blk {
                        sink.push_spaces(child_ind)?;
                    }
                }
                write_scalar_yaml(
                    item,
                    if flow { indent } else { child_ind },
                    flow,
                    depth + 1,
                    sink,
                )?;
            }
            if flow { sink.push_byte(b']') } else { Ok(()) }
        }
        ScalarValue::Struct(fields) if fields.is_empty() => sink.push_bytes(b"{}"),
        ScalarValue::Struct(fields) => {
            let mut order: Vec<usize> = (0..fields.len()).collect();
            if sink.sort_keys {
                order.sort_by(|&a, &b| fields[a].0.cmp(&fields[b].0));
            }
            if flow {
                sink.push_byte(b'{')?;
            }
            let child_ind = indent + sink.indent_step;
            for (i, idx) in order.into_iter().enumerate() {
                if i > 0 {
                    if flow {
                        sink.push_bytes(b", ")?;
                    } else {
                        sink.push_byte(b'\n')?;
                        sink.push_spaces(indent)?;
                    }
                }
                sink.emit_string(fields[idx].0.as_bytes(), flow, true, indent, None)?;
                let blk = !flow && is_block_scalar(&fields[idx].1, false);
                sink.push_bytes(if blk { b":\n" } else { b": " })?;
                if blk {
                    sink.push_spaces(child_ind)?;
                }
                let ci = if flow { indent } else { child_ind };
                write_scalar_yaml(&fields[idx].1, ci, flow, depth + 1, sink)?;
            }
            if flow { sink.push_byte(b'}') } else { Ok(()) }
        }
    }
}

#[cfg(feature = "__columnar")]
fn write_col_row_yaml(
    col: &ColumnVector<'_>,
    row: usize,
    indent: usize,
    flow: bool,
    sink: &mut YamlSink<'_>,
) -> Result<(), WriteError> {
    if !col.is_valid(row) {
        return sink.push_bytes(b"null");
    }
    if let ColumnData::Dictionary { keys, values } = &col.data {
        return write_col_row_yaml(values, keys.get(row), indent, flow, sink);
    }
    write_scalar_yaml(&col.slice_row_typed_scalar(row), indent, flow, 1, sink)
}

/// Streaming columnar YAML 1.2 batch writer implementing [`FormatBatchWriter`], emitting each row
/// as a YAML mapping document separated by `---`.
#[cfg(feature = "__columnar")]
#[derive(Debug, Clone)]
pub struct YamlBatchWriter {
    opts: YamlWriteOptions,
    col_names: Vec<String>,
    col_order: Vec<usize>,
    rows_written: u64,
    bytes_written: u64,
}

#[cfg(feature = "__columnar")]
impl YamlBatchWriter {
    /// Creates a new [`YamlBatchWriter`] from shared [`WriteOptions`].
    pub fn new(opts: WriteOptions) -> Result<Self, WriteError> {
        Self::with_options(YamlWriteOptions {
            base: opts,
            ..Default::default()
        })
    }

    /// Creates a new [`YamlBatchWriter`] with full [`YamlWriteOptions`].
    pub fn with_options(opts: YamlWriteOptions) -> Result<Self, WriteError> {
        validate_yaml_opts(&opts.base)?;
        Ok(Self {
            opts,
            col_names: Vec::new(),
            col_order: Vec::new(),
            rows_written: 0,
            bytes_written: 0,
        })
    }

    fn ensure_cols(&mut self, column_names: &[&str], ncols: usize) {
        if !column_names.is_empty() {
            self.col_names.clear();
            self.col_order.clear();
        }
        for i in self.col_names.len()..ncols {
            let name = column_names
                .get(i)
                .filter(|s| !s.is_empty())
                .map_or_else(|| alloc::format!("col_{i}"), |&s| String::from(s));
            self.col_names.push(name);
            self.col_order.push(i);
        }
        if self.opts.base.sort_keys {
            self.col_order
                .sort_by(|&a, &b| self.col_names[a].cmp(&self.col_names[b]));
        }
    }
}

#[cfg(feature = "__columnar")]
impl FormatBatchWriter for YamlBatchWriter {
    #[inline]
    fn format(&self) -> FormatId {
        FormatId::Yaml
    }

    fn begin(
        &mut self,
        column_names: &[&str],
        schema: &[LogicalType],
        _out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        self.ensure_cols(column_names, column_names.len().max(schema.len()));
        Ok(())
    }

    fn write_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        let ncols = batch.columns.len();
        self.ensure_cols(&[], ncols);
        let mut sink = YamlSink::new(out, &self.opts);
        let (compact, child_ind, sel) = (sink.compact, sink.indent_step, batch.sel.as_deref());
        for row in 0..batch.len() {
            let phys = sel.map_or(row, |s| s[row] as usize);
            if self.rows_written > 0 || self.opts.explicit_doc_start {
                sink.push_bytes(b"---\n")?;
            }
            if ncols == 0 {
                sink.push_bytes(b"{}\n")?;
                self.rows_written += 1;
                continue;
            }
            if compact {
                sink.push_byte(b'{')?;
            }
            let mut first = true;
            for &ci in &self.col_order {
                if ci >= ncols {
                    continue;
                }
                if !first && compact {
                    sink.push_bytes(b", ")?;
                }
                first = false;
                sink.emit_string(self.col_names[ci].as_bytes(), compact, true, 0, None)?;
                let col = &batch.columns[ci];
                let nested = !compact
                    && col.is_valid(phys)
                    && match &col.data {
                        ColumnData::Variant(vc) => {
                            vc.value_ref(phys).is_some_and(|vr| is_block_variant(&vr))
                        }
                        ColumnData::Struct { fields, .. } => !fields.is_empty(),
                        ColumnData::List { offsets, .. } => offsets[phys] < offsets[phys + 1],
                        _ => false,
                    };
                sink.push_bytes(if nested { b":\n" } else { b": " })?;
                if nested {
                    sink.push_spaces(child_ind)?;
                }
                write_col_row_yaml(
                    col,
                    phys,
                    if compact { 0 } else { child_ind },
                    compact,
                    &mut sink,
                )?;
                if !compact {
                    sink.push_byte(b'\n')?;
                }
            }
            if compact {
                sink.push_bytes(b"}\n")?;
            }
            self.rows_written += 1;
        }
        sink.flush_buf()?;
        self.bytes_written += sink.written;
        Ok(())
    }

    fn finish(&mut self, out: &mut dyn ByteWrite) -> Result<WriteReport, WriteError> {
        out.flush()?;
        Ok(WriteReport {
            bytes_written: self.bytes_written,
            dropped_facts: FactMask::NONE,
        })
    }
}
