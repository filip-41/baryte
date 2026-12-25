//! Streaming YAML 1.2 writer implementing [`crate::model::write::FormatWriter`] and
//! [`crate::model::write::FormatBatchWriter`] directly over [`crate::host::ByteWrite`]
//! (`no_std + alloc`, `#![forbid(unsafe_code)]`, zero global state).

#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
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

use super::cst::{
    QuotingPolicy, YamlScalarStyle, format_yaml_string, is_yaml_anchor_char, needs_quoting,
};

#[cfg(feature = "__columnar")]
use crate::model::columnar::{
    ColumnData, ColumnVector, LogicalType, ScalarValue, TimeUnit, VariantRef, VectorBatch,
    decode_variant_framed,
};
#[cfg(feature = "__columnar")]
use crate::model::write::{FormatBatchWriter, write_i128_bytes, write_timestamp64_bytes};

const FLUSH_THRESHOLD: usize = 64 * 1024;
const MAX_YAML_WRITE_DEPTH: usize = 512;
const NL_SPACES: &[u8; 65] = b"\n                                                                ";

#[inline]
fn is_fast_plain_ascii(b: &[u8], is_key: bool) -> bool {
    let Some(&c0) = b.first() else { return false };
    !(is_key && b.len() > 1024)
        && (c0.is_ascii_alphabetic() || c0 == b'_')
        && !matches!(
            (c0 | 0x20, b.len()),
            (b't', 4) | (b'f', 5) | (b'n', 1 | 2 | 4) | (b'y', 1 | 3) | (b'o', 2 | 3)
        )
        && b[1..]
            .iter()
            .all(|&c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-' | b'.' | b'/'))
}

pub use crate::model::write::FactsPolicy;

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

#[derive(Clone, Copy)]
struct YamlFmtCfg {
    indent_step: usize,
    compact: bool,
    sort_keys: bool,
    ascii: bool,
    quoting: QuotingPolicy,
}

struct YamlSink<'a> {
    out: &'a mut dyn ByteWrite,
    buf: Vec<u8>,
    written: u64,
    hold_flush: bool,
    cfg: YamlFmtCfg,
}

impl<'a> YamlSink<'a> {
    fn new(out: &'a mut dyn ByteWrite, opts: &YamlWriteOptions) -> Self {
        Self {
            out,
            buf: Vec::with_capacity(FLUSH_THRESHOLD + 4096),
            written: 0,
            hold_flush: false,
            cfg: YamlFmtCfg {
                indent_step: usize::from(opts.base.indent).max(1),
                compact: opts.base.compact,
                sort_keys: opts.base.sort_keys,
                ascii: opts.base.ascii,
                quoting: opts.quoting,
            },
        }
    }

    fn buf_pad(&mut self, nl: bool, cols: usize) {
        if cols <= 64 {
            self.buf
                .extend_from_slice(&NL_SPACES[usize::from(!nl)..=cols]);
        } else {
            if nl {
                self.buf.push(b'\n');
            }
            self.buf.resize(self.buf.len() + cols, b' ');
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
        self.emit_buf(|buf| buf.push(b))
    }

    fn push_bytes(&mut self, s: &[u8]) -> Result<(), WriteError> {
        self.emit_buf(|b| b.extend_from_slice(s))
    }

    fn push_spaces(&mut self, cols: usize) -> Result<(), WriteError> {
        self.buf_pad(false, cols);
        self.emit_buf(|_| {})
    }

    fn push_sep(
        &mut self,
        blk: bool,
        b_sep: &[u8],
        i_sep: &[u8],
        ind: usize,
    ) -> Result<(), WriteError> {
        self.buf.extend_from_slice(if blk { b_sep } else { i_sep });
        if blk { self.push_spaces(ind) } else { Ok(()) }
    }

    fn emit_buf(&mut self, f: impl FnOnce(&mut Vec<u8>)) -> Result<(), WriteError> {
        f(&mut self.buf);
        if !self.hold_flush && self.buf.len() >= FLUSH_THRESHOLD {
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
        if !f.is_finite() {
            return self.push_bytes(if f.is_nan() {
                b".nan"
            } else if f.is_sign_negative() {
                b"-.inf"
            } else {
                b".inf"
            });
        }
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

    fn emit_comments(
        &mut self,
        comments: &[&[u8]],
        indent: usize,
        mut at_ind: bool,
    ) -> Result<(), WriteError> {
        for &raw in comments {
            let Ok(s) = core::str::from_utf8(raw) else {
                return Err(WriteError::UnsupportedValue(
                    "invalid UTF-8 in YAML comment",
                ));
            };
            if s.chars().any(|c| {
                ((c as u32) < 0x20 && !matches!(c, '\t' | '\n' | '\r'))
                    || matches!(c, '\x7F' | '\u{0085}' | '\u{2028}' | '\u{2029}')
            }) {
                return Err(WriteError::UnsupportedValue(
                    "YAML comment contains forbidden control character",
                ));
            }
            let mut rest = raw.trim_ascii_end();
            loop {
                let pos = rest.iter().position(|&b| matches!(b, b'\n' | b'\r'));
                let line = pos.map_or(rest, |p| &rest[..p]);
                if !core::mem::take(&mut at_ind) {
                    self.push_spaces(indent)?;
                }
                if !line.starts_with(b"#") {
                    self.push_bytes(b"# ")?;
                }
                self.push_bytes(line)?;
                self.push_byte(b'\n')?;
                let Some(p) = pos else { break };
                rest = &rest
                    [p + 1 + usize::from(rest[p] == b'\r' && rest.get(p + 1) == Some(&b'\n'))..];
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
        if preferred.is_none_or(|st| st == YamlScalarStyle::Plain)
            && is_fast_plain_ascii(bytes, is_key)
        {
            return self.push_bytes(bytes);
        }
        let Ok(s) = core::str::from_utf8(bytes) else {
            return Err(WriteError::UnsupportedValue("invalid UTF-8 string in YAML"));
        };
        if self.cfg.ascii && !s.is_ascii() {
            let (_, _, dq) = format_yaml_string(
                s,
                Some(YamlScalarStyle::Double),
                true,
                false,
                self.cfg.quoting,
                0,
                b"\n",
            );
            return self.emit_buf(|out| {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                for ch in core::str::from_utf8(&dq).unwrap_or("").chars() {
                    if ch.is_ascii() {
                        out.push(ch as u8);
                        continue;
                    }
                    let cp = ch as u32;
                    let (pfx, n) = match cp {
                        0..=0xFF => (b'x', 2),
                        0x100..=0xFFFF => (b'u', 4),
                        _ => (b'U', 8),
                    };
                    out.extend_from_slice(&[b'\\', pfx]);
                    for sh in (0..n).rev() {
                        out.push(HEX[((cp >> (sh * 4)) & 0xF) as usize]);
                    }
                }
            });
        }
        let eff = (!flow && !is_key && preferred.is_none() && s.contains('\n'))
            .then_some(YamlScalarStyle::Literal)
            .or(preferred);
        if eff.is_none_or(|st| st == YamlScalarStyle::Plain)
            && !needs_quoting(s, flow, is_key, self.cfg.quoting)
        {
            return self.push_bytes(bytes);
        }
        let (_, _, mut fmt) = format_yaml_string(
            s,
            eff,
            flow,
            is_key,
            self.cfg.quoting,
            content_indent,
            b"\n",
        );
        if fmt.starts_with(b"|") {
            if fmt.starts_with(b"|2") && self.cfg.indent_step != 2 {
                fmt[1] = b'0' + self.cfg.indent_step as u8;
            }
            return self.push_bytes(fmt.strip_suffix(b"\n").unwrap_or(&fmt));
        }
        self.push_bytes(&fmt)
    }

    fn emit_key_str(&mut self, bytes: &[u8], flow: bool, indent: usize) -> Result<(), WriteError> {
        let start = self.buf.len();
        let prev = core::mem::replace(&mut self.hold_flush, true);
        let res = self.emit_string(bytes, flow, true, indent, None);
        self.hold_flush = prev;
        res?;
        if self.buf[start..].len() > 1024 || self.buf[start..].contains(&b'\n') {
            self.buf.splice(start..start, *b"? ");
            if !flow {
                self.buf_pad(true, indent);
            }
        }
        self.emit_buf(|_| {})
    }
}

fn is_valid_yaml_anchor(raw: &[u8]) -> bool {
    core::str::from_utf8(raw).is_ok_and(|s| !s.is_empty() && s.chars().all(is_yaml_anchor_char))
}

fn is_valid_yaml_uri(bytes: &[u8], tag_char_only: bool) -> bool {
    if bytes.is_empty() {
        return false;
    }
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'%' {
            if !bytes.get(i + 1).is_some_and(u8::is_ascii_hexdigit)
                || !bytes.get(i + 2).is_some_and(u8::is_ascii_hexdigit)
            {
                return false;
            }
            i += 3;
            continue;
        }
        if !matches!(b, 0x21..=0x7E)
            || matches!(
                b,
                b'<' | b'>' | b'"' | b'\\' | b'`' | b'^' | b'|' | b'{' | b'}'
            )
            || (tag_char_only && matches!(b, b'!' | b',' | b'[' | b']'))
        {
            return false;
        }
        i += 1;
    }
    true
}

fn is_valid_yaml_tag(raw: &[u8]) -> bool {
    if raw == b"!" {
        return true;
    }
    let Some(rest) = raw.strip_prefix(b"!") else {
        return is_valid_yaml_uri(raw, true);
    };
    if let Some(after_lt) = rest.strip_prefix(b"<") {
        return after_lt
            .strip_suffix(b">")
            .is_some_and(|inner| is_valid_yaml_uri(inner, false));
    }
    let suffix = if let Some(suf) = rest.strip_prefix(b"!") {
        suf
    } else if let Some(bang) = rest.iter().position(|&b| b == b'!') {
        let handle = &rest[..bang];
        if handle.is_empty()
            || !handle
                .iter()
                .all(|&b| b.is_ascii_alphanumeric() || b == b'-')
        {
            return false;
        }
        &rest[bang + 1..]
    } else {
        rest
    };
    is_valid_yaml_uri(suffix, true)
}

#[derive(Default)]
struct NodeDec<'a> {
    comments: Vec<&'a [u8]>,
    tag: Option<&'a [u8]>,
    anchor: Option<&'a [u8]>,
    alias: Option<&'a [u8]>,
    is_flow: bool,
    scalar_style: Option<YamlScalarStyle>,
}

fn inspect_facts<'a>(facts: Option<&'a TreeFacts>, src: &'a [u8], idx: usize) -> NodeDec<'a> {
    let mut dec = NodeDec::default();
    let Some(f) = facts else { return dec };
    for entry in f.facts_for(idx as u32) {
        match entry.kind {
            FactKind::Comment(sp) => dec.comments.extend(f.resolve_span(sp, src)),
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
    emitted_anchors: BTreeMap<&'a [u8], usize>,
    fact_anchors: BTreeMap<&'a [u8], Vec<usize>>,
    dropped_extra: FactMask,
}

impl<'a, 'b, 'c> TapeEmitter<'a, 'b, 'c> {
    fn can_emit_alias(&self, alias_node: usize, clean: &[u8]) -> bool {
        let Some(nodes) = self.fact_anchors.get(clean) else {
            return false;
        };
        let p = nodes.partition_point(|&n| n < alias_node);
        p.checked_sub(1)
            .is_some_and(|i| self.emitted_anchors.get(clean) == Some(&nodes[i]))
    }

    fn emit_props(
        &mut self,
        node_idx: usize,
        dec: Option<&NodeDec<'a>>,
        trail_sp: bool,
    ) -> Result<bool, WriteError> {
        let Some(dec) = dec else { return Ok(false) };
        let mut wrote = false;
        if let Some(raw) = dec.anchor {
            let clean = raw.strip_prefix(b"&").unwrap_or(raw);
            if !is_valid_yaml_anchor(clean) {
                return Err(WriteError::UnsupportedValue("invalid YAML anchor name"));
            }
            self.sink.push_byte(b'&')?;
            self.sink.push_bytes(clean)?;
            self.emitted_anchors.insert(clean, node_idx);
            wrote = true;
        }
        if let Some(tag) = dec.tag {
            if !is_valid_yaml_tag(tag) {
                return Err(WriteError::UnsupportedValue("invalid YAML tag property"));
            }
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
        if self.facts.is_none() {
            let nf = flow || self.sink.cfg.compact;
            match node.kind() {
                Some(NodeKind::Array) => return self.emit_array(idx, indent, nf, depth, None),
                Some(NodeKind::Object) => return self.emit_object(idx, indent, nf, depth, None),
                Some(NodeKind::Document | NodeKind::Element) => {}
                _ => return self.emit_scalar(node, nf, false, indent, None),
            }
        }
        let dec = inspect_facts(self.facts, self.tape.src(), idx);
        if let Some(alias) = dec.alias {
            let clean = alias.strip_prefix(b"*").unwrap_or(alias);
            if !is_valid_yaml_anchor(clean) {
                return Err(WriteError::UnsupportedValue("invalid YAML alias name"));
            }
            if self.can_emit_alias(idx, clean) {
                self.sink.push_byte(b'*')?;
                return self.sink.push_bytes(clean);
            }
            self.dropped_extra.insert(FactMask::YAML_ALIAS);
        }
        let node_flow = flow || self.sink.cfg.compact || dec.is_flow;
        match node.kind() {
            Some(NodeKind::Array) => self.emit_array(idx, indent, node_flow, depth, Some(&dec)),
            Some(NodeKind::Object) => self.emit_object(idx, indent, node_flow, depth, Some(&dec)),
            Some(NodeKind::Document) => {
                let (mut cur, end) = (
                    idx + 1,
                    idx.saturating_add(node.n() as usize).min(nodes.len()),
                );
                let mut root_elem = None;
                while cur < end {
                    match nodes[cur].kind() {
                        Some(NodeKind::Element) if root_elem.is_none() => root_elem = Some(cur),
                        Some(NodeKind::Comment) => {
                            self.dropped_extra.insert(FactMask::COMMENT);
                        }
                        _ => {}
                    }
                    cur = if nodes[cur].role() == Some(NodeRole::Key) {
                        cur + 2
                    } else {
                        self.tape.next_sibling(cur)
                    };
                }
                if let Some(el) = root_elem {
                    self.emit_element(el, indent, node_flow, depth)
                } else {
                    self.sink.push_bytes(b"null")
                }
            }
            Some(NodeKind::Element) => self.emit_element(idx, indent, node_flow, depth),
            _ => {
                self.emit_props(idx, Some(&dec), true)?;
                self.emit_scalar(node, node_flow, false, indent, dec.scalar_style)
            }
        }
    }

    #[inline]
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
                use TimeUnit as U;
                let u = [U::Second, U::Millisecond, U::Microsecond, U::Nanosecond]
                    [((node.n() >> 16) & 3) as usize];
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
        let nl = !first || had_props;
        if nl {
            self.sink.push_byte(b'\n')?;
        }
        if !comments.is_empty() {
            self.sink.emit_comments(comments, indent, !nl)?;
        }
        if nl || !comments.is_empty() {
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
        dec: Option<&NodeDec<'a>>,
    ) -> Result<(), WriteError> {
        let end = idx
            .saturating_add(self.tape.nodes()[idx].n() as usize)
            .min(self.tape.nodes().len());
        if idx + 1 >= end {
            self.emit_props(idx, dec, true)?;
            return self.sink.push_bytes(b"[]");
        }
        let had_props = self.emit_props(idx, dec, flow)?;
        if flow {
            self.sink.push_byte(b'[')?;
        }
        let (mut cur, mut first, child_ind) = (idx + 1, true, indent + self.sink.cfg.indent_step);
        while cur < end {
            if flow {
                let item_dec = inspect_facts(self.facts, self.tape.src(), cur);
                if !item_dec.comments.is_empty() {
                    self.dropped_extra.insert(FactMask::COMMENT);
                }
                if !first {
                    self.sink.push_bytes(b", ")?;
                }
                self.emit_node(cur, indent, true, depth + 1)?;
            } else {
                if self.facts.is_some() {
                    let item_dec = inspect_facts(self.facts, self.tape.src(), cur);
                    self.emit_block_lead(first, had_props, indent, &item_dec.comments)?;
                } else if !first {
                    self.sink.buf_pad(true, indent);
                }
                self.sink
                    .push_sep(self.is_nonempty_block(cur), b"-\n", b"- ", child_ind)?;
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
        dec: Option<&NodeDec<'a>>,
    ) -> Result<(), WriteError> {
        let nodes = self.tape.nodes();
        let end = idx.saturating_add(nodes[idx].n() as usize).min(nodes.len());
        let child_ind = indent + self.sink.cfg.indent_step;
        if self.facts.is_none() && !flow && !self.sink.cfg.sort_keys {
            let (mut ki, mut first) = (idx + 1, true);
            while ki < end {
                let vi = self.tape.next_sibling(ki);
                if vi >= end {
                    break;
                }
                if !first {
                    self.sink.buf_pad(true, indent);
                }
                first = false;
                if self.emit_key(ki, false, indent, depth, None)? {
                    self.sink.buf_pad(true, indent);
                }
                let (vnode, blk) = (nodes[vi], self.is_nonempty_block(vi));
                self.sink.push_sep(blk, b":\n", b": ", child_ind)?;
                if !blk && !vnode.is_container() && depth < MAX_YAML_WRITE_DEPTH {
                    self.emit_scalar(vnode, false, false, child_ind, None)?;
                } else {
                    self.emit_node(vi, child_ind, false, depth + 1)?;
                }
                ki = self.tape.next_sibling(vi);
            }
            return if first {
                self.sink.push_bytes(b"{}")
            } else {
                Ok(())
            };
        }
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
            self.emit_props(idx, dec, true)?;
            return self.sink.push_bytes(b"{}");
        }
        if self.sink.cfg.sort_keys {
            let (tape, s1, s2) = (self.tape, &mut self.scratch, &mut self.scratch2);
            pairs.sort_by(|&(ka, _), &(kb, _)| {
                decode_tape_str(tape, nodes[ka], s1).cmp(decode_tape_str(tape, nodes[kb], s2))
            });
        }
        let had_props = self.emit_props(idx, dec, flow)?;
        if flow {
            self.sink.push_byte(b'{')?;
        }
        for (i, &(k_idx, v_idx)) in pairs.iter().enumerate() {
            let kdec = inspect_facts(self.facts, self.tape.src(), k_idx);
            let vdec = inspect_facts(self.facts, self.tape.src(), v_idx);
            if flow {
                if !kdec.comments.is_empty() || !vdec.comments.is_empty() {
                    self.dropped_extra.insert(FactMask::COMMENT);
                }
                if i > 0 {
                    self.sink.push_bytes(b", ")?;
                }
                self.emit_key(k_idx, true, indent, depth, Some(&kdec))?;
                self.sink.push_bytes(b": ")?;
                self.emit_node(v_idx, indent, true, depth + 1)?;
                continue;
            }
            self.emit_block_lead(i == 0, had_props, indent, &kdec.comments)?;
            if self.emit_key(k_idx, false, indent, depth, Some(&kdec))? {
                self.sink.buf_pad(true, indent);
            }
            if self.is_nonempty_block(v_idx) {
                self.sink.push_bytes(b":\n")?;
                if !vdec.comments.is_empty() {
                    self.sink.emit_comments(&vdec.comments, child_ind, false)?;
                }
                self.sink.push_spaces(child_ind)?;
                self.emit_node(v_idx, child_ind, false, depth + 1)?;
            } else {
                self.sink.push_bytes(b": ")?;
                let (vstart, wbefore) = (self.sink.buf.len(), self.sink.written);
                self.emit_node(v_idx, child_ind, false, depth + 1)?;
                if !vdec.comments.is_empty() {
                    let t = vdec.comments[0].trim_ascii_end();
                    let ok = self.sink.written == wbefore
                        && !self.sink.buf[vstart..].contains(&b'\n')
                        && vdec.comments.len() == 1
                        && !t.contains(&b'\n')
                        && !t.contains(&b'\r');
                    if !ok {
                        self.dropped_extra.insert(FactMask::COMMENT);
                    } else if !t.is_empty() {
                        self.sink
                            .push_bytes(if t.starts_with(b"#") { b" " } else { b" # " })?;
                        self.sink.push_bytes(t)?;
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

    fn emit_key(
        &mut self,
        k_idx: usize,
        flow: bool,
        indent: usize,
        depth: usize,
        dec: Option<&NodeDec<'a>>,
    ) -> Result<bool, WriteError> {
        let node = self.tape.nodes()[k_idx];
        if dec.is_none()
            && node.kind() == Some(NodeKind::String)
            && (node.flags() & node_flags::NEEDS_DECODE) == 0
            && let Some(raw) = self.tape.raw_bytes(node)
            && is_fast_plain_ascii(raw, true)
        {
            self.sink.buf.extend_from_slice(raw);
            return Ok(false);
        }
        if let Some(alias) = dec.and_then(|d| d.alias) {
            let clean = alias.strip_prefix(b"*").unwrap_or(alias);
            if !is_valid_yaml_anchor(clean) {
                return Err(WriteError::UnsupportedValue("invalid YAML alias name"));
            }
            if self.can_emit_alias(k_idx, clean) {
                let explicit = clean.len() + 1 > 1024;
                if explicit {
                    self.sink.push_bytes(b"? ")?;
                }
                self.sink.push_byte(b'*')?;
                self.sink.push_bytes(clean)?;
                if flow || !explicit {
                    self.sink.push_byte(b' ')?;
                }
                return Ok(explicit);
            }
            self.dropped_extra.insert(FactMask::YAML_ALIAS);
        }
        if matches!(
            node.kind(),
            Some(NodeKind::Array | NodeKind::Object | NodeKind::Document | NodeKind::Element)
        ) {
            if flow {
                self.emit_node(k_idx, indent, true, depth + 1)?;
                return Ok(false);
            }
            let child_ind = indent + self.sink.cfg.indent_step;
            self.sink
                .push_sep(self.is_nonempty_block(k_idx), b"?\n", b"? ", child_ind)?;
            self.emit_node(k_idx, child_ind, false, depth + 1)?;
            return Ok(true);
        }
        let start = self.sink.buf.len();
        self.sink.hold_flush = true;
        let res = self.emit_props(k_idx, dec, true).and_then(|_| {
            self.emit_scalar(node, flow, true, indent, dec.and_then(|d| d.scalar_style))
        });
        self.sink.hold_flush = false;
        res?;
        let slice = &self.sink.buf[start..];
        let explicit = slice.len() > 1024 || slice.contains(&b'\n');
        if explicit {
            self.sink.buf.splice(start..start, *b"? ");
        }
        self.sink.emit_buf(|_| {})?;
        Ok(explicit)
    }

    fn element_has_child_elements(&self, idx: usize) -> bool {
        let nodes = self.tape.nodes();
        let (mut cur, end) = (
            idx + 2,
            idx.saturating_add(nodes[idx].n() as usize).min(nodes.len()),
        );
        while cur < end {
            if nodes[cur].kind() == Some(NodeKind::Element) {
                return true;
            }
            cur = if nodes[cur].kind() == Some(NodeKind::String)
                && nodes[cur].role() == Some(NodeRole::Key)
            {
                cur + 2
            } else {
                self.tape.next_sibling(cur)
            };
        }
        false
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
        let (mut cur, end) = (
            idx + 2,
            idx.saturating_add(nodes[idx].n() as usize).min(nodes.len()),
        );
        let (mut children, mut text) = (Vec::<(&[u8], Vec<usize>)>::new(), Vec::new());
        let mut tag_index: Option<BTreeMap<&[u8], usize>> = None;
        while cur < end {
            let n = nodes[cur];
            match n.kind() {
                Some(NodeKind::String) if n.role() == Some(NodeRole::Key) => cur += 2,
                Some(NodeKind::Element) => {
                    let tag = nodes
                        .get(cur + 1)
                        .and_then(|tn| self.tape.raw_bytes(*tn))
                        .unwrap_or(b"item");
                    if let Some(map) = tag_index.as_mut() {
                        if let Some(&pos) = map.get(tag) {
                            children[pos].1.push(cur);
                        } else {
                            let pos = children.len();
                            children.push((tag, alloc::vec![cur]));
                            map.insert(tag, pos);
                        }
                    } else if let Some((_, list)) = children.iter_mut().find(|(t, _)| *t == tag) {
                        list.push(cur);
                    } else {
                        children.push((tag, alloc::vec![cur]));
                        if children.len() == 16 {
                            let mut map = BTreeMap::new();
                            for (i, &(t, _)) in children.iter().enumerate() {
                                map.insert(t, i);
                            }
                            tag_index = Some(map);
                        }
                    }
                    cur = self.tape.next_sibling(cur);
                }
                Some(NodeKind::Text) if !n.is_ws_only() => {
                    text.extend_from_slice(self.tape.raw_bytes(n).unwrap_or(&[]));
                    cur += 1;
                }
                Some(NodeKind::Comment) => {
                    self.dropped_extra.insert(FactMask::COMMENT);
                    cur += 1;
                }
                _ => cur = self.tape.next_sibling(cur),
            }
        }
        if children.is_empty() {
            return self.sink.emit_string(&text, flow, false, indent, None);
        }
        if self.sink.cfg.sort_keys {
            children.sort_by(|a, b| a.0.cmp(b.0));
        }
        let child_ind = indent + self.sink.cfg.indent_step;
        if flow {
            self.sink.push_byte(b'{')?;
        }
        for (i, (tag, list)) in children.iter().enumerate() {
            if i > 0 {
                self.sink.push_sep(!flow, b"\n", b", ", indent)?;
            }
            self.sink.emit_key_str(tag, flow, indent)?;
            if list.len() == 1 {
                let ci = if flow { indent } else { child_ind };
                self.sink.push_sep(
                    !flow && self.element_has_child_elements(list[0]),
                    b":\n",
                    b": ",
                    child_ind,
                )?;
                self.emit_element(list[0], ci, flow, depth + 1)?;
            } else {
                self.sink.push_bytes(if flow { b": [" } else { b":\n" })?;
                let ci = if flow {
                    indent
                } else {
                    child_ind + self.sink.cfg.indent_step
                };
                for (j, &c) in list.iter().enumerate() {
                    if j > 0 {
                        self.sink.push_bytes(if flow { b", " } else { b"\n" })?;
                    }
                    if !flow {
                        self.sink.push_spaces(child_ind)?;
                        self.sink.push_sep(
                            self.element_has_child_elements(c),
                            b"-\n",
                            b"- ",
                            ci,
                        )?;
                    }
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
        if self.sink.cfg.compact {
            return false;
        }
        let nodes = self.tape.nodes();
        let Some(&node) = nodes.get(idx) else {
            return false;
        };
        if !matches!(node.kind(), Some(NodeKind::Array | NodeKind::Object))
            || idx + 1 >= idx.saturating_add(node.n() as usize).min(nodes.len())
        {
            return false;
        }
        self.facts.is_none() || {
            let dec = inspect_facts(self.facts, self.tape.src(), idx);
            !dec.is_flow
                && !dec
                    .alias
                    .is_some_and(|a| self.can_emit_alias(idx, a.strip_prefix(b"*").unwrap_or(a)))
        }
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
        let facts_policy = opts.facts_policy;
        Self::with_options(YamlWriteOptions {
            base: opts,
            facts_policy,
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
        let present = present_facts(tape, facts);
        let mut dropped = present - FormatId::Yaml.caps().native_facts;
        if self.opts.base.compact && present.contains(FactMask::COMMENT) {
            dropped.insert(FactMask::COMMENT);
        }
        let refuse = self.opts.facts_policy == FactsPolicy::Refuse;
        if refuse && !dropped.is_empty() {
            return Err(WriteError::UnsupportedValue(
                "cannot represent non-YAML facts under strict facts policy",
            ));
        }
        self.write_doc(out, |sink| {
            let root_dec = inspect_facts(facts, tape.src(), 0);
            if !sink.cfg.compact && !root_dec.comments.is_empty() {
                sink.emit_comments(&root_dec.comments, 0, false)?;
            }
            let mut fact_anchors: BTreeMap<&[u8], Vec<usize>> = BTreeMap::new();
            if let Some(f) = facts
                && f.mask().contains(FactMask::YAML_ALIAS)
            {
                let src = tape.src();
                for e in f.entries() {
                    if let FactKind::YamlAnchor(sp) = e.kind
                        && let Some(raw) = f.resolve_span(sp, src)
                    {
                        let clean = raw.strip_prefix(b"&").unwrap_or(raw);
                        fact_anchors.entry(clean).or_default().push(e.node as usize);
                    }
                }
            }
            let mut em = TapeEmitter {
                tape,
                facts,
                sink,
                scratch: Vec::new(),
                scratch2: Vec::new(),
                emitted_anchors: BTreeMap::new(),
                fact_anchors,
                dropped_extra: FactMask::NONE,
            };
            em.emit_node(0, 0, em.sink.cfg.compact, 0)?;
            let dropped = dropped | em.dropped_extra;
            if refuse && !dropped.is_empty() {
                return Err(WriteError::UnsupportedValue(
                    "cannot preserve YAML facts under strict facts policy",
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
            let compact = sink.cfg.compact;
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
fn is_block_scalar(val: &ScalarValue, flow: bool) -> bool {
    !flow
        && match val {
            ScalarValue::List(v) => !v.is_empty(),
            ScalarValue::Struct(f) => !f.is_empty(),
            ScalarValue::Variant(raw) => decode_variant_framed(raw)
                .and_then(|(m, v)| VariantRef::decode(m, v))
                .is_some_and(|vr| is_block_variant(&vr)),
            _ => false,
        }
}

#[cfg(feature = "__columnar")]
fn is_block_variant(vr: &VariantRef<'_>) -> bool {
    matches!(vr, VariantRef::Array(a) if !a.is_empty())
        || matches!(vr, VariantRef::Object(o) if !o.is_empty())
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
            let child_ind = indent + sink.cfg.indent_step;
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    sink.push_sep(!flow, b"\n", b", ", indent)?;
                }
                if !flow {
                    sink.push_sep(is_block_scalar(item, false), b"-\n", b"- ", child_ind)?;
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
            if sink.cfg.sort_keys {
                order.sort_by(|&a, &b| fields[a].0.cmp(&fields[b].0));
            }
            if flow {
                sink.push_byte(b'{')?;
            }
            let child_ind = indent + sink.cfg.indent_step;
            for (i, idx) in order.into_iter().enumerate() {
                if i > 0 {
                    sink.push_sep(!flow, b"\n", b", ", indent)?;
                }
                sink.emit_key_str(fields[idx].0.as_bytes(), flow, indent)?;
                let blk = !flow && is_block_scalar(&fields[idx].1, false);
                sink.push_sep(blk, b":\n", b": ", child_ind)?;
                write_scalar_yaml(
                    &fields[idx].1,
                    if flow { indent } else { child_ind },
                    flow,
                    depth + 1,
                    sink,
                )?;
            }
            if flow { sink.push_byte(b'}') } else { Ok(()) }
        }
    }
}

#[cfg(feature = "__columnar")]
fn unwrap_dict<'a>(
    mut col: &'a ColumnVector<'a>,
    mut row: usize,
) -> Result<Option<(&'a ColumnVector<'a>, usize)>, WriteError> {
    let mut depth = 0usize;
    loop {
        if !col.is_valid(row) {
            return Ok(None);
        }
        match &col.data {
            ColumnData::Dictionary { keys, values } => {
                depth += 1;
                if depth > MAX_YAML_WRITE_DEPTH {
                    return Err(WriteError::UnsupportedValue(
                        "YAML dictionary nesting depth limit exceeded",
                    ));
                }
                row = keys.get(row);
                col = values;
            }
            _ => return Ok(Some((col, row))),
        }
    }
}

#[cfg(feature = "__columnar")]
fn col_row_is_block(col: &ColumnVector<'_>, phys: usize) -> bool {
    let Ok(Some((col, phys))) = unwrap_dict(col, phys) else {
        return false;
    };
    match &col.data {
        ColumnData::Constant { value, .. } => is_block_scalar(value, false),
        ColumnData::Variant(vc) => vc.value_ref(phys).is_some_and(|vr| is_block_variant(&vr)),
        ColumnData::Struct { fields, .. } => !fields.is_empty(),
        ColumnData::List { offsets, .. } => offsets[phys] < offsets[phys + 1],
        _ => false,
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
    let Some((col, row)) = unwrap_dict(col, row)? else {
        return sink.push_bytes(b"null");
    };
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
        let facts_policy = opts.facts_policy;
        Self::with_options(YamlWriteOptions {
            base: opts,
            facts_policy,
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
        let (compact, child_ind, sel) =
            (sink.cfg.compact, sink.cfg.indent_step, batch.sel.as_deref());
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
                sink.emit_key_str(self.col_names[ci].as_bytes(), compact, 0)?;
                let col = &batch.columns[ci];
                sink.push_sep(
                    !compact && col_row_is_block(col, phys),
                    b":\n",
                    b": ",
                    child_ind,
                )?;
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
