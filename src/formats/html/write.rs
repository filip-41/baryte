//! Streaming HTML5 serializer implementing [`crate::model::write::FormatWriter`] directly over
//! [`crate::host::ByteWrite`] (`no_std + alloc`, zero `unsafe`, zero recursion).

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use super::atoms::TagAtom;
use super::tokenizer::{is_html_ws, is_tag_delimiter};
use crate::host::{ByteWrite, IoError};
use crate::model::facts::{FactKind, FactMask, PrefixId, TreeFacts};
use crate::model::format::FormatId;
use crate::model::write::{
    FormatWriter, WriteError, WriteOptions, WriteReport, present_facts, write_date32_bytes,
    write_decimal128_bytes, write_i64_bytes, write_timestamp64_raw_bytes, write_u64_bytes,
};
use crate::model::{NodeKind, NodeRole, TreeTape, node_flags, node_ns};

#[cfg(feature = "__columnar")]
use crate::model::columnar::ScalarValue;

const FLUSH_THRESHOLD: usize = 32 * 1024;
const MAX_SCALAR_DEPTH: usize = 512;

/// Shared HTML text/attribute escaper (`&`, `<`/`>` or `"`, and optionally U+00A0 -> `&nbsp;`).
pub(crate) fn write_html_escaped(
    out: &mut impl ByteWrite,
    bytes: &[u8],
    is_attr: bool,
    escape_nbsp: bool,
) -> Result<(), IoError> {
    write_html_escaped_inner(out, bytes, is_attr, !is_attr, escape_nbsp)
}

/// Escapes `&`, `"`, `<`, and `>` (and optionally U+00A0 -> `&nbsp;`) for attribute values in
/// contexts like `<noscript>` where raw `<`/`>` can cause scripting-differential mXSS.
pub(crate) fn write_html_escaped_all(
    out: &mut impl ByteWrite,
    bytes: &[u8],
    escape_nbsp: bool,
) -> Result<(), IoError> {
    write_html_escaped_inner(out, bytes, true, true, escape_nbsp)
}

fn write_html_escaped_inner(
    out: &mut impl ByteWrite,
    bytes: &[u8],
    escape_quote: bool,
    escape_angle: bool,
    escape_nbsp: bool,
) -> Result<(), IoError> {
    let mut i = 0;
    while i < bytes.len() {
        let stop = match (escape_quote, escape_angle) {
            (true, false) => memchr::memchr2(b'&', b'"', &bytes[i..]),
            (false, true) => memchr::memchr3(b'&', b'<', b'>', &bytes[i..]),
            (true, true) => {
                let a = memchr::memchr3(b'&', b'<', b'>', &bytes[i..]);
                let q = memchr::memchr(b'"', &bytes[i..i + a.unwrap_or(bytes.len() - i)]);
                q.or(a)
            }
            (false, false) => memchr::memchr(b'&', &bytes[i..]),
        }
        .map_or(bytes.len(), |o| i + o);
        let mut j = i;
        while escape_nbsp && j < stop {
            let Some(off) = memchr::memchr(0xC2, &bytes[j..stop]) else {
                break;
            };
            let pos = j + off;
            let is_nbsp = bytes.get(pos + 1) == Some(&0xA0);
            out.write_all(&bytes[j..pos + usize::from(!is_nbsp)])?;
            if is_nbsp {
                out.write_all(b"&nbsp;")?;
            }
            j = pos + 1 + usize::from(is_nbsp);
        }
        if j < stop {
            out.write_all(&bytes[j..stop])?;
        }
        i = stop;
        if i >= bytes.len() {
            break;
        }
        out.write_all(match bytes[i] {
            b'&' => b"&amp;",
            b'<' => b"&lt;",
            b'>' => b"&gt;",
            b'"' => b"&quot;",
            _ => unreachable!(),
        })?;
        i += 1;
    }
    Ok(())
}

/// Returns `true` if `name` is safe to serialize as an HTML tag name without markup injection.
#[inline]
pub(crate) fn is_valid_html_tag_name(name: &[u8]) -> bool {
    !name.is_empty()
        && name[0].is_ascii_alphabetic()
        && !name
            .iter()
            .any(|&b| is_html_ws(b) || matches!(b, b'<' | b'>' | b'/' | b'=' | b'"' | b'\'' | 0))
}

/// Returns `true` if `name` is safe to serialize as an HTML attribute name without markup injection.
#[inline]
pub(crate) fn is_valid_html_attr_name(name: &[u8]) -> bool {
    !name.is_empty()
        && !name
            .iter()
            .any(|&b| is_html_ws(b) || matches!(b, b'<' | b'>' | b'/' | b'=' | b'"' | b'\'' | 0))
}

/// Streaming HTML5 serializer targeting any [`ByteWrite`] (`FormatWriter`).
#[derive(Debug, Clone)]
pub struct HtmlWriter {
    opts: WriteOptions,
    bytes_written: u64,
}

impl HtmlWriter {
    /// Creates a new [`HtmlWriter`] with the given [`WriteOptions`].
    pub fn new(opts: WriteOptions) -> Result<Self, WriteError> {
        if opts.indent > 7 {
            return Err(WriteError::BadOption("indent must be between 0 and 7"));
        }
        Ok(Self {
            opts,
            bytes_written: 0,
        })
    }
}

/// Serializes `tape` (with optional [`TreeFacts`]) as HTML5 bytes into a newly allocated [`Vec`].
pub fn write_html(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    opts: &WriteOptions,
) -> Result<Vec<u8>, WriteError> {
    let mut writer = HtmlWriter::new(opts.clone())?;
    let mut out = Vec::with_capacity(tape.src().len().max(64));
    writer.write_tree(tape, facts, &mut out)?;
    writer.finish(&mut out)?;
    Ok(out)
}

impl FormatWriter for HtmlWriter {
    #[inline]
    fn format(&self) -> FormatId {
        FormatId::Html
    }

    fn write_tree(
        &mut self,
        tape: &TreeTape<'_>,
        facts: Option<&TreeFacts>,
        out: &mut dyn ByteWrite,
    ) -> Result<WriteReport, WriteError> {
        let present = present_facts(tape, facts);
        let mut dropped = present - FormatId::Html.caps().native_facts;
        if present.contains(FactMask::XML_CDATA) {
            dropped.insert(FactMask::XML_CDATA);
        }
        let mut sink = HtmlSink::new(out, &self.opts);
        let extra_dropped = serialize_tape(tape, facts, &mut sink)?;
        dropped |= extra_dropped;
        sink.flush()?;
        self.bytes_written += sink.written;
        Ok(WriteReport {
            bytes_written: sink.written,
            dropped_facts: dropped,
        })
    }

    #[cfg(feature = "__columnar")]
    fn write_scalar(
        &mut self,
        value: &ScalarValue,
        out: &mut dyn ByteWrite,
    ) -> Result<WriteReport, WriteError> {
        let mut sink = HtmlSink::new(out, &self.opts);
        serialize_scalar(value, 0, &mut sink)?;
        sink.flush()?;
        self.bytes_written += sink.written;
        Ok(WriteReport {
            bytes_written: sink.written,
            dropped_facts: FactMask::NONE,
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

struct HtmlSink<'a> {
    out: &'a mut dyn ByteWrite,
    buf: Vec<u8>,
    written: u64,
    compact: bool,
    indent: u8,
    tab: bool,
}

impl<'a> HtmlSink<'a> {
    fn new(out: &'a mut dyn ByteWrite, opts: &WriteOptions) -> Self {
        Self {
            out,
            buf: Vec::with_capacity(4096),
            written: 0,
            compact: opts.compact,
            indent: opts.indent,
            tab: opts.tab,
        }
    }

    #[inline]
    fn flush_if_needed(&mut self) -> Result<(), WriteError> {
        if self.buf.len() >= FLUSH_THRESHOLD {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), WriteError> {
        if !self.buf.is_empty() {
            self.out.write_all(&self.buf)?;
            self.written += self.buf.len() as u64;
            self.buf.clear();
        }
        Ok(())
    }

    #[inline]
    fn push_byte(&mut self, b: u8) -> Result<(), WriteError> {
        self.buf.push(b);
        self.flush_if_needed()
    }

    #[inline]
    fn push_bytes(&mut self, bytes: &[u8]) -> Result<(), WriteError> {
        self.buf.extend_from_slice(bytes);
        self.flush_if_needed()
    }

    fn push_indent(&mut self, depth: usize) -> Result<(), WriteError> {
        if self.compact {
            return Ok(());
        }
        self.buf.push(b'\n');
        let count = if self.tab {
            depth
        } else {
            depth.saturating_mul(usize::from(self.indent))
        };
        self.buf
            .resize(self.buf.len() + count, if self.tab { b'\t' } else { b' ' });
        self.flush_if_needed()
    }

    #[inline]
    fn indent_if(&mut self, cond: bool, depth: usize) -> Result<(), WriteError> {
        if cond {
            self.push_indent(depth)
        } else {
            Ok(())
        }
    }

    #[inline]
    fn push_wrapped(&mut self, pre: &[u8], body: &[u8], suf: &[u8]) -> Result<(), WriteError> {
        self.buf.extend_from_slice(pre);
        self.buf.extend_from_slice(body);
        self.buf.extend_from_slice(suf);
        self.flush_if_needed()
    }

    fn push_escaped(&mut self, bytes: &[u8], is_attr: bool) -> Result<(), WriteError> {
        write_html_escaped(&mut self.buf, bytes, is_attr, true)?;
        self.flush_if_needed()
    }

    fn push_escaped_attr_all(&mut self, bytes: &[u8]) -> Result<(), WriteError> {
        write_html_escaped_all(&mut self.buf, bytes, true)?;
        self.flush_if_needed()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScriptTagMatch {
    Close,
    EscapedClose,
    DoubleStart,
    DoubleEnd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum ScriptState {
    #[default]
    Data,
    LessThan,
    EscapeStart,
    EscapeStartDash,
    Escaped,
    EscapedDash(bool),
    EscapedLessThan,
    DoubleEscaped,
    DoubleEscapedDash(bool),
    DoubleEscapedLessThan,
    TagMatch(ScriptTagMatch, u8),
}

impl ScriptState {
    #[inline]
    const fn is_double_escaped(self) -> bool {
        matches!(
            self,
            Self::DoubleEscaped
                | Self::DoubleEscapedDash(_)
                | Self::DoubleEscapedLessThan
                | Self::TagMatch(ScriptTagMatch::DoubleEnd, _)
        )
    }
}

struct WriteFrame<'a> {
    tag: &'a [u8],
    end: usize,
    cur: usize,
    depth: usize,
    raw_text: bool,
    raw_atom: TagAtom,
    in_noscript: bool,
    script_state: ScriptState,
    raw_tail: [u8; 16],
    raw_tail_len: u8,
    preserve_ws: bool,
    pretty_children: bool,
    emitted_any: bool,
}

impl Default for WriteFrame<'_> {
    fn default() -> Self {
        Self {
            tag: b"",
            end: 0,
            cur: 0,
            depth: 0,
            raw_text: false,
            raw_atom: TagAtom::Other,
            in_noscript: false,
            script_state: ScriptState::Data,
            raw_tail: [0; 16],
            raw_tail_len: 0,
            preserve_ws: false,
            pretty_children: false,
            emitted_any: false,
        }
    }
}

fn emit_sanitized_fact_comment(
    raw: &[u8],
    in_noscript: bool,
    sink: &mut HtmlSink<'_>,
) -> Result<bool, WriteError> {
    if in_noscript && contains_ci_closing_tag(raw, b"noscript") {
        return Ok(false);
    }
    let mut clean = Vec::with_capacity(raw.len() + 2);
    let mut prev_dash = false;
    for &b in raw {
        let c = if b == 0 { b' ' } else { b };
        if c == b'-' && prev_dash {
            clean.push(b' ');
        }
        clean.push(c);
        prev_dash = c == b'-';
    }
    if clean.starts_with(b">") || clean.starts_with(b"->") {
        clean.insert(0, b' ');
    }
    if clean.ends_with(b"-") {
        clean.push(b' ');
    }
    sink.push_wrapped(b"<!--", &clean, b"-->")?;
    Ok(true)
}

fn emit_fact_comments_for(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    idx: usize,
    indent: Option<usize>,
    in_noscript: bool,
    sink: &mut HtmlSink<'_>,
    emitted: &mut usize,
) -> Result<bool, WriteError> {
    let Some(f) = facts else { return Ok(false) };
    let Ok(ni) = u32::try_from(idx) else {
        return Ok(false);
    };
    let mut wrote = false;
    for e in f.facts_for(ni) {
        if let FactKind::Comment(sp) = e.kind
            && let Some(raw) = f.resolve_span(sp, tape.src())
        {
            if let Some(d) = indent {
                sink.push_indent(d)?;
            }
            if emit_sanitized_fact_comment(raw, in_noscript, sink)? {
                *emitted += 1;
                wrote = true;
            }
        }
    }
    Ok(wrote)
}

#[allow(clippy::too_many_arguments)]
fn emit_element_ns_decls(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    elem_idx: u32,
    tag: &[u8],
    is_html: bool,
    seen_xmlns: &[&[u8]],
    in_noscript: bool,
    sink: &mut HtmlSink<'_>,
) -> Result<(), WriteError> {
    const SVG_URI: &[u8] = b"http://www.w3.org/2000/svg";
    const MATHML_URI: &[u8] = b"http://www.w3.org/1998/Math/MathML";
    const XLINK_URI: &[u8] = b"http://www.w3.org/1999/xlink";

    let mut emit_one =
        |prefix: Option<&[u8]>, is_default: bool, uri: &[u8]| -> Result<(), WriteError> {
            if is_default {
                if (is_html && uri.is_empty())
                    || (uri == SVG_URI && tag.eq_ignore_ascii_case(b"svg"))
                    || (uri == MATHML_URI && tag.eq_ignore_ascii_case(b"math"))
                    || seen_xmlns.contains(&b"xmlns".as_slice())
                {
                    return Ok(());
                }
                sink.push_bytes(b" xmlns=\"")?;
            } else {
                let Some(pfx) = prefix.filter(|p| !p.is_empty()) else {
                    return Ok(());
                };
                if (!is_html && pfx == b"xlink" && uri == XLINK_URI)
                    || !is_valid_html_attr_name(pfx)
                    || seen_xmlns
                        .iter()
                        .any(|k| k.strip_prefix(b"xmlns:").is_some_and(|rest| rest == pfx))
                {
                    return Ok(());
                }
                sink.push_bytes(b" xmlns:")?;
                sink.push_bytes(pfx)?;
                sink.push_bytes(b"=\"")?;
            }
            if in_noscript {
                sink.push_escaped_attr_all(uri)?;
            } else {
                sink.push_escaped(uri, true)?;
            }
            sink.push_byte(b'"')
        };

    if let Some(f) = facts {
        let ns = f.namespaces();
        if let Some(sc_id) = ns.scope_at(elem_idx).filter(|&id| {
            ns.scopes()
                .get(id as usize)
                .is_some_and(|s| s.node == elem_idx)
        }) {
            for b in ns.scope_bindings(sc_id) {
                emit_one(
                    ns.prefix_bytes(b.prefix),
                    b.prefix == PrefixId::DEFAULT,
                    ns.uri_bytes(b.uri).unwrap_or(&[]),
                )?;
            }
            return Ok(());
        }
    }
    if let Some(ns) = tape.ns_scopes() {
        for b in ns.declared_bindings(elem_idx) {
            emit_one(
                ns.prefix_bytes(b.prefix),
                b.prefix == PrefixId::DEFAULT,
                ns.uri_bytes(b.uri).unwrap_or(&[]),
            )?;
        }
    }
    Ok(())
}

fn serialize_tape(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    sink: &mut HtmlSink<'_>,
) -> Result<FactMask, WriteError> {
    let nodes = tape.nodes();
    let Some(&first) = nodes.first() else {
        return Ok(FactMask::NONE);
    };
    let total_fact_comments = facts.map_or(0, |f| {
        f.entries()
            .iter()
            .filter(|e| {
                matches!(e.kind, FactKind::Comment(_))
                    && nodes.get(e.node as usize).and_then(|n| n.kind()) != Some(NodeKind::Comment)
            })
            .count()
    });
    let mut emitted_fact_comments = 0usize;
    let mut stack: Vec<WriteFrame<'_>> = Vec::with_capacity(32);
    match first.kind() {
        Some(NodeKind::Document | NodeKind::Element) => {
            let is_doc = first.kind() == Some(NodeKind::Document);
            let end = (first.n().max(1) as usize).min(nodes.len());
            let mut emitted = false;
            if is_doc
                && !nodes[1..end]
                    .iter()
                    .any(|n| n.kind() == Some(NodeKind::Doctype))
                && let Some(f) = facts
            {
                for e in f.facts_for(0) {
                    if let FactKind::XmlDoctype(span) = e.kind
                        && let Some(raw) = f.resolve_span(span, tape.src())
                    {
                        emit_doctype_raw(raw, sink)?;
                        emitted = true;
                    }
                }
            }
            if is_doc
                && emit_fact_comments_for(
                    tape,
                    facts,
                    0,
                    (!sink.compact && emitted).then_some(0),
                    false,
                    sink,
                    &mut emitted_fact_comments,
                )?
            {
                emitted = true;
            }
            stack.push(WriteFrame {
                end,
                cur: usize::from(is_doc),
                pretty_children: !sink.compact,
                emitted_any: emitted,
                ..Default::default()
            });
        }
        _ => {
            serialize_data_tape(tape, facts, sink, &mut emitted_fact_comments)?;
            let mut extra = FactMask::NONE;
            if emitted_fact_comments < total_fact_comments {
                extra.insert(FactMask::COMMENT);
            }
            if let Some(f) = facts {
                extra |= f.mask()
                    & (FactMask::XML_NAMESPACE
                        | FactMask::XML_DOCTYPE
                        | FactMask::XML_PI
                        | FactMask::XML_ATTR);
            }
            return Ok(extra);
        }
    }

    while let Some(top) = stack.len().checked_sub(1) {
        if stack[top].cur >= stack[top].end {
            let done = stack.pop().expect("frame");
            if done.raw_text
                && done.raw_atom == TagAtom::Script
                && done.script_state.is_double_escaped()
            {
                return Err(WriteError::UnsupportedValue(
                    "HTML script content leaves unclosed double-escaped comment",
                ));
            }
            if !done.tag.is_empty() && done.raw_atom != TagAtom::Plaintext {
                sink.indent_if(
                    done.pretty_children && done.emitted_any && !done.preserve_ws,
                    done.depth,
                )?;
                sink.push_wrapped(b"</", done.tag, b">")?;
            }
            continue;
        }
        let frame = &mut stack[top];
        let idx = frame.cur;
        let node = nodes[idx];
        let child_depth = if frame.tag.is_empty() {
            0
        } else {
            frame.depth + 1
        };
        let (raw_text, preserve_ws, pretty_parent, had_prev, in_noscript) = (
            frame.raw_text,
            frame.preserve_ws,
            frame.pretty_children,
            frame.emitted_any,
            frame.in_noscript,
        );
        let indent_child = pretty_parent && !preserve_ws && (had_prev || !frame.tag.is_empty());

        match node.kind() {
            Some(NodeKind::Doctype) => {
                if raw_text {
                    return Err(WriteError::UnsupportedValue(
                        "HTML rawtext element cannot contain DOCTYPE nodes",
                    ));
                }
                frame.cur = idx + 1;
                sink.indent_if(pretty_parent && had_prev, child_depth)?;
                emit_doctype_raw(tape.raw_bytes(node).unwrap_or(b"DOCTYPE html"), sink)?;
                frame.emitted_any = true;
            }
            Some(NodeKind::Comment) => {
                if raw_text {
                    return Err(WriteError::UnsupportedValue(
                        "HTML rawtext element cannot contain comment nodes",
                    ));
                }
                frame.cur = idx + 1;
                let body = tape.raw_bytes(node).unwrap_or(&[]);
                validate_html_comment(body, in_noscript)?;
                sink.indent_if(indent_child, child_depth)?;
                sink.push_wrapped(b"<!--", body, b"-->")?;
                frame.emitted_any = true;
            }
            Some(NodeKind::String)
                if node.role() == Some(NodeRole::Key)
                    && idx + 1 < frame.end
                    && nodes[idx + 1].kind() == Some(NodeKind::Pi) =>
            {
                if raw_text {
                    return Err(WriteError::UnsupportedValue(
                        "HTML rawtext element cannot contain processing instructions",
                    ));
                }
                frame.cur = idx + 2;
                let target = tape.raw_bytes(node).unwrap_or(&[]);
                let data = tape.raw_bytes(nodes[idx + 1]).unwrap_or(&[]);
                validate_html_pi(target, data, in_noscript)?;
                sink.indent_if(indent_child, child_depth)?;
                sink.push_wrapped(b"<?", target, b"")?;
                sink.push_wrapped(if data.is_empty() { b"" } else { b" " }, data, b"?>")?;
                frame.emitted_any = true;
            }
            Some(NodeKind::Text) => {
                frame.cur = idx + 1;
                if let Some(raw) = tape.raw_bytes(node)
                    && !(!preserve_ws && pretty_parent && node.is_ws_only())
                {
                    if raw_text {
                        validate_rawtext_chunk(frame, raw)?;
                        sink.push_bytes(raw)?;
                    } else {
                        sink.push_escaped(raw, false)?;
                    }
                    frame.emitted_any = true;
                }
            }
            Some(NodeKind::Element) => {
                if raw_text {
                    return Err(WriteError::UnsupportedValue(
                        "HTML rawtext element cannot contain child elements",
                    ));
                }
                let elem_end = idx
                    .saturating_add(node.n().max(1) as usize)
                    .min(nodes.len());
                frame.cur = elem_end;
                frame.emitted_any = true;
                let tag = nodes
                    .get(idx + 1)
                    .and_then(|&n| tape.raw_bytes(n))
                    .unwrap_or(b"");
                if !is_valid_html_tag_name(tag) {
                    return Err(WriteError::UnsupportedValue("invalid HTML tag name"));
                }
                let is_html = node.is_html_ns() || node.ns_id() == node_ns::NONE;
                let atom = if is_html {
                    TagAtom::from_ascii_ci(tag)
                } else {
                    TagAtom::Other
                };
                if is_html && atom == TagAtom::Plaintext && stack.iter().any(|f| f.cur < f.end) {
                    return Err(WriteError::UnsupportedValue(
                        "HTML plaintext element cannot precede sibling nodes",
                    ));
                }
                let child_in_noscript = in_noscript || (is_html && atom == TagAtom::Noscript);
                let _ = emit_fact_comments_for(
                    tape,
                    facts,
                    idx,
                    indent_child.then_some(child_depth),
                    in_noscript,
                    sink,
                    &mut emitted_fact_comments,
                )?;
                sink.indent_if(indent_child, child_depth)?;
                sink.push_byte(b'<')?;
                sink.push_bytes(tag)?;
                let fc = tape.first_content(idx as u32).min(elem_end);
                let mut seen_xmlns: Vec<&[u8]> = Vec::new();
                let mut acur = idx + 2;
                while acur + 1 < fc {
                    if let Some(k) = tape.raw_bytes(nodes[acur]) {
                        if !is_valid_html_attr_name(k) {
                            return Err(WriteError::UnsupportedValue(
                                "invalid HTML attribute name",
                            ));
                        }
                        if k == b"xmlns" || k.starts_with(b"xmlns:") {
                            seen_xmlns.push(k);
                        }
                        sink.push_byte(b' ')?;
                        sink.push_bytes(k)?;
                        sink.push_bytes(b"=\"")?;
                        if let Some(v) = tape.raw_bytes(nodes[acur + 1]) {
                            if child_in_noscript {
                                sink.push_escaped_attr_all(v)?;
                            } else {
                                sink.push_escaped(v, true)?;
                            }
                        }
                        sink.push_byte(b'"')?;
                    }
                    acur += 2;
                }
                emit_element_ns_decls(
                    tape,
                    facts,
                    idx as u32,
                    tag,
                    is_html,
                    &seen_xmlns,
                    child_in_noscript,
                    sink,
                )?;
                sink.push_byte(b'>')?;
                if is_html && atom.is_serialize_void() {
                    continue;
                }
                if is_html
                    && matches!(atom, TagAtom::Pre | TagAtom::Textarea | TagAtom::Listing)
                    && fc < elem_end
                    && nodes[fc].kind() == Some(NodeKind::Text)
                    && tape
                        .raw_bytes(nodes[fc])
                        .is_some_and(|b| b.starts_with(b"\n"))
                {
                    sink.push_byte(b'\n')?;
                }
                let child_preserve = preserve_ws || (is_html && atom.preserves_ws());
                stack.push(WriteFrame {
                    tag,
                    end: elem_end,
                    cur: fc,
                    depth: child_depth,
                    raw_text: is_html && atom.is_raw_serialize(),
                    raw_atom: if is_html { atom } else { TagAtom::Other },
                    in_noscript: child_in_noscript,
                    preserve_ws: child_preserve,
                    pretty_children: !sink.compact
                        && !child_preserve
                        && should_pretty_children(tape, fc, elem_end),
                    ..Default::default()
                });
            }
            _ => frame.cur = tape.next_sibling(idx),
        }
    }
    Ok(if emitted_fact_comments < total_fact_comments {
        FactMask::COMMENT
    } else {
        FactMask::NONE
    })
}

fn should_pretty_children(tape: &TreeTape<'_>, first_content: usize, elem_end: usize) -> bool {
    let nodes = tape.nodes();
    let (mut cur, mut saw_elem) = (first_content, false);
    while cur < elem_end {
        let n = nodes[cur];
        match n.kind() {
            Some(NodeKind::Element) => {
                if n.is_html_ns() || n.ns_id() == node_ns::NONE {
                    let tag = nodes
                        .get(cur + 1)
                        .and_then(|&tn| tape.raw_bytes(tn))
                        .unwrap_or(b"");
                    if !TagAtom::from_ascii_ci(tag).is_pretty_block() {
                        return false;
                    }
                }
                saw_elem = true;
                cur = cur.saturating_add(n.n().max(1) as usize);
            }
            Some(NodeKind::Text) if !n.is_ws_only() => return false,
            _ => cur = tape.next_sibling(cur),
        }
    }
    saw_elem
}

fn contains_ci_closing_tag(haystack: &[u8], tag: &[u8]) -> bool {
    let need = 2 + tag.len();
    if haystack.len() <= need {
        return false;
    }
    let mut cur = 0;
    while let Some(off) = memchr::memchr(b'<', &haystack[cur..]) {
        cur += off;
        if cur + need < haystack.len()
            && haystack[cur + 1] == b'/'
            && haystack[cur + 2..cur + need].eq_ignore_ascii_case(tag)
            && is_tag_delimiter(haystack[cur + need])
        {
            return true;
        }
        cur += 1;
    }
    false
}

fn advance_script_state(state: &mut ScriptState, slice: &[u8]) -> Result<(), WriteError> {
    use ScriptState::*;
    use ScriptTagMatch as M;
    let mut i = 0;
    while i < slice.len() {
        match *state {
            Data => {
                let Some(off) = memchr::memchr(b'<', &slice[i..]) else {
                    break;
                };
                i += off + 1;
                *state = LessThan;
                continue;
            }
            Escaped | DoubleEscaped => {
                let Some(off) = memchr::memchr2(b'<', b'-', &slice[i..]) else {
                    break;
                };
                i += off;
                let dbl = *state == DoubleEscaped;
                *state = match (dbl, slice[i] == b'<') {
                    (false, true) => EscapedLessThan,
                    (false, false) => EscapedDash(false),
                    (true, true) => DoubleEscapedLessThan,
                    (true, false) => DoubleEscapedDash(false),
                };
                i += 1;
                continue;
            }
            _ => {}
        }
        let b = slice[i];
        match *state {
            LessThan => match b {
                b'!' => (*state, i) = (EscapeStart, i + 1),
                b'/' => (*state, i) = (TagMatch(M::Close, 0), i + 1),
                _ => *state = Data,
            },
            EscapeStart => match b {
                b'-' => (*state, i) = (EscapeStartDash, i + 1),
                _ => *state = Data,
            },
            EscapeStartDash => match b {
                b'-' => (*state, i) = (EscapedDash(true), i + 1),
                _ => *state = Data,
            },
            EscapedDash(dd) => match b {
                b'-' => (*state, i) = (EscapedDash(true), i + 1),
                b'>' if dd => (*state, i) = (Data, i + 1),
                _ => *state = Escaped,
            },
            EscapedLessThan => match b {
                b'/' => (*state, i) = (TagMatch(M::EscapedClose, 0), i + 1),
                b's' | b'S' => (*state, i) = (TagMatch(M::DoubleStart, 1), i + 1),
                _ => *state = Escaped,
            },
            DoubleEscapedDash(dd) => match b {
                b'-' => (*state, i) = (DoubleEscapedDash(true), i + 1),
                b'>' if dd => (*state, i) = (Data, i + 1),
                _ => *state = DoubleEscaped,
            },
            DoubleEscapedLessThan => match b {
                b'/' => (*state, i) = (TagMatch(M::DoubleEnd, 0), i + 1),
                _ => *state = DoubleEscaped,
            },
            TagMatch(kind, n) => {
                if (n as usize) < 6 && b.eq_ignore_ascii_case(&b"script"[n as usize]) {
                    (*state, i) = (TagMatch(kind, n + 1), i + 1);
                } else if n == 6 && is_tag_delimiter(b) {
                    match kind {
                        M::Close | M::EscapedClose => {
                            return Err(WriteError::UnsupportedValue(
                                "HTML script content contains closing </script> tag",
                            ));
                        }
                        M::DoubleStart => *state = DoubleEscaped,
                        M::DoubleEnd => *state = Escaped,
                    }
                    i += 1;
                } else {
                    *state = match kind {
                        M::Close => Data,
                        M::EscapedClose | M::DoubleStart => Escaped,
                        M::DoubleEnd => DoubleEscaped,
                    };
                }
            }
            Data | Escaped | DoubleEscaped => unreachable!(),
        }
    }
    Ok(())
}

fn validate_rawtext_chunk(frame: &mut WriteFrame<'_>, raw: &[u8]) -> Result<(), WriteError> {
    if raw.is_empty() {
        return Ok(());
    }
    if frame.raw_atom == TagAtom::Script {
        advance_script_state(&mut frame.script_state, raw)?;
    }
    let check_self_close = !matches!(frame.raw_atom, TagAtom::Script | TagAtom::Plaintext);
    if !check_self_close && !frame.in_noscript {
        return Ok(());
    }
    let tail_len = usize::from(frame.raw_tail_len);
    if tail_len > 0 {
        let mut bridge = [0u8; 32];
        let take = raw.len().min(16);
        bridge[..tail_len].copy_from_slice(&frame.raw_tail[..tail_len]);
        bridge[tail_len..tail_len + take].copy_from_slice(&raw[..take]);
        let spanned = &bridge[..tail_len + take];
        if check_self_close && contains_ci_closing_tag(spanned, frame.tag) {
            return Err(WriteError::UnsupportedValue(
                "HTML rawtext content contains closing tag sequence",
            ));
        }
        if frame.in_noscript && contains_ci_closing_tag(spanned, b"noscript") {
            return Err(WriteError::UnsupportedValue(
                "HTML rawtext inside <noscript> cannot contain </noscript>",
            ));
        }
    }
    if check_self_close && contains_ci_closing_tag(raw, frame.tag) {
        return Err(WriteError::UnsupportedValue(
            "HTML rawtext content contains closing tag sequence",
        ));
    }
    if frame.in_noscript && contains_ci_closing_tag(raw, b"noscript") {
        return Err(WriteError::UnsupportedValue(
            "HTML rawtext inside <noscript> cannot contain </noscript>",
        ));
    }
    let keep = raw.len().min(frame.raw_tail.len());
    if keep == frame.raw_tail.len() {
        frame.raw_tail.copy_from_slice(&raw[raw.len() - keep..]);
        frame.raw_tail_len = keep as u8;
    } else {
        let prev_keep = tail_len.min(frame.raw_tail.len() - keep);
        frame
            .raw_tail
            .copy_within(tail_len - prev_keep..tail_len, 0);
        frame.raw_tail[prev_keep..prev_keep + keep].copy_from_slice(&raw[raw.len() - keep..]);
        frame.raw_tail_len = (prev_keep + keep) as u8;
    }
    Ok(())
}

fn validate_html_comment(body: &[u8], in_noscript: bool) -> Result<(), WriteError> {
    if body.starts_with(b">")
        || body.starts_with(b"->")
        || body.ends_with(b"-")
        || body.ends_with(b"--!")
        || memchr::memchr(0, body).is_some()
        || body.windows(2).any(|w| w == b"--")
    {
        return Err(WriteError::UnsupportedValue(
            "HTML comment contains invalid delimiter sequence",
        ));
    }
    if in_noscript && contains_ci_closing_tag(body, b"noscript") {
        return Err(WriteError::UnsupportedValue(
            "HTML comment inside <noscript> cannot contain </noscript>",
        ));
    }
    Ok(())
}

fn validate_html_pi(target: &[u8], data: &[u8], in_noscript: bool) -> Result<(), WriteError> {
    if target.is_empty()
        || !target[0].is_ascii_alphabetic()
        || target.eq_ignore_ascii_case(b"xml")
        || target.eq_ignore_ascii_case(b"xml-stylesheet")
        || target
            .iter()
            .any(|&b| is_html_ws(b) || matches!(b, b'<' | b'>' | b'?' | b'/' | 0))
    {
        return Err(WriteError::UnsupportedValue(
            "HTML processing instruction has invalid target",
        ));
    }
    if memchr::memchr2(b'>', 0, data).is_some() {
        return Err(WriteError::UnsupportedValue(
            "HTML processing instruction data cannot contain '>' or NUL",
        ));
    }
    if in_noscript && contains_ci_closing_tag(data, b"noscript") {
        return Err(WriteError::UnsupportedValue(
            "HTML processing instruction inside <noscript> cannot contain </noscript>",
        ));
    }
    Ok(())
}

fn emit_doctype_raw(raw: &[u8], sink: &mut HtmlSink<'_>) -> Result<(), WriteError> {
    let inner = if let Some(rest) = raw.strip_prefix(b"<!") {
        rest.strip_suffix(b">").ok_or(WriteError::UnsupportedValue(
            "HTML DOCTYPE missing closing '>'",
        ))?
    } else {
        raw
    };
    if inner.len() < 7
        || !inner[..7].eq_ignore_ascii_case(b"doctype")
        || inner.get(7).is_some_and(|&b| !is_html_ws(b))
    {
        return Err(WriteError::UnsupportedValue("invalid HTML DOCTYPE"));
    }
    let mut quote = 0u8;
    for &b in &inner[7..] {
        if matches!(b, b'<' | b'>' | 0) {
            return Err(WriteError::UnsupportedValue(
                "HTML DOCTYPE contains invalid character",
            ));
        }
        if quote != 0 {
            if b == quote {
                quote = 0;
            }
        } else if matches!(b, b'"' | b'\'') {
            quote = b;
        } else if matches!(b, b'[' | b']') {
            return Err(WriteError::UnsupportedValue(
                "HTML DOCTYPE cannot contain internal subset",
            ));
        }
    }
    sink.push_wrapped(b"<!", inner, b">")
}

fn serialize_data_tape(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    sink: &mut HtmlSink<'_>,
    emitted_fact_comments: &mut usize,
) -> Result<(), WriteError> {
    enum Act {
        Node(usize, usize),
        Tag(&'static [u8]),
    }
    let nodes = tape.nodes();
    let mut stack = alloc::vec![Act::Node(0, 0)];
    let mut scratch = Vec::new();
    while let Some(act) = stack.pop() {
        match act {
            Act::Tag(tag) => sink.push_bytes(tag)?,
            Act::Node(idx, depth) => {
                if depth > MAX_SCALAR_DEPTH {
                    return Err(WriteError::UnsupportedValue(
                        "HTML serialization depth limit exceeded",
                    ));
                }
                let Some(&node) = nodes.get(idx) else {
                    continue;
                };
                let _ = emit_fact_comments_for(
                    tape,
                    facts,
                    idx,
                    None,
                    false,
                    sink,
                    emitted_fact_comments,
                )?;
                match node.kind() {
                    Some(NodeKind::Object) => {
                        let end = idx.saturating_add(node.n() as usize).min(nodes.len());
                        let mut pairs = Vec::new();
                        let mut cur = idx + 1;
                        while cur < end {
                            let vi = tape.next_sibling(cur);
                            if vi >= end {
                                break;
                            }
                            pairs.push((cur, vi));
                            cur = tape.next_sibling(vi);
                        }
                        sink.push_bytes(b"<dl>")?;
                        stack.push(Act::Tag(b"</dl>"));
                        for (ki, vi) in pairs.into_iter().rev() {
                            stack.push(Act::Tag(b"</dd>"));
                            stack.push(Act::Node(vi, depth + 1));
                            stack.push(Act::Tag(b"</dt><dd>"));
                            stack.push(Act::Node(ki, depth + 1));
                            stack.push(Act::Tag(b"<dt>"));
                        }
                    }
                    Some(NodeKind::Array) => {
                        let end = idx.saturating_add(node.n() as usize).min(nodes.len());
                        let mut items = Vec::new();
                        let mut cur = idx + 1;
                        while cur < end {
                            items.push(cur);
                            cur = tape.next_sibling(cur);
                        }
                        sink.push_bytes(b"<ul>")?;
                        stack.push(Act::Tag(b"</ul>"));
                        for item in items.into_iter().rev() {
                            stack.push(Act::Tag(b"</li>"));
                            stack.push(Act::Node(item, depth + 1));
                            stack.push(Act::Tag(b"<li>"));
                        }
                    }
                    Some(NodeKind::String | NodeKind::Text | NodeKind::Attr)
                        if (node.flags() & node_flags::NEEDS_DECODE) != 0 =>
                    {
                        scratch.clear();
                        let _ = tape.decode_string(node, &mut scratch);
                        sink.push_escaped(&scratch, false)?;
                    }
                    Some(NodeKind::String | NodeKind::Text | NodeKind::Attr | NodeKind::Number) => {
                        sink.push_escaped(tape.raw_bytes(node).unwrap_or(&[]), false)?;
                    }
                    Some(NodeKind::True) => sink.push_bytes(b"true")?,
                    Some(NodeKind::False) => sink.push_bytes(b"false")?,
                    Some(NodeKind::Null) => {}
                    Some(NodeKind::Int) => {
                        scratch.clear();
                        write_i64_bytes(node.lo() as i64, &mut scratch);
                        sink.push_bytes(&scratch)?;
                    }
                    Some(NodeKind::Uint) => {
                        scratch.clear();
                        write_u64_bytes(node.lo(), &mut scratch);
                        sink.push_bytes(&scratch)?;
                    }
                    Some(NodeKind::Float) => {
                        sink.push_bytes(
                            alloc::format!("{}", f64::from_bits(node.lo())).as_bytes(),
                        )?;
                    }
                    Some(NodeKind::Date32) => {
                        scratch.clear();
                        write_date32_bytes(node.lo() as i32, &mut scratch);
                        sink.push_bytes(&scratch)?;
                    }
                    Some(NodeKind::Timestamp64) => {
                        scratch.clear();
                        write_timestamp64_raw_bytes(
                            node.lo() as i64,
                            ((node.n() >> 16) & 3) as u8,
                            0,
                            &mut scratch,
                        );
                        sink.push_bytes(&scratch)?;
                    }
                    Some(NodeKind::Decimal64) => {
                        scratch.clear();
                        write_decimal128_bytes(
                            i128::from(node.lo() as i64),
                            ((node.n() >> 8) & 0xFF) as i8,
                            &mut scratch,
                        );
                        sink.push_bytes(&scratch)?;
                    }
                    _ => {
                        if let Some(raw) = tape.raw_bytes(node) {
                            sink.push_escaped(raw, false)?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(feature = "__columnar")]
fn serialize_scalar(
    val: &ScalarValue,
    depth: usize,
    sink: &mut HtmlSink<'_>,
) -> Result<(), WriteError> {
    if depth > MAX_SCALAR_DEPTH {
        return Err(WriteError::UnsupportedValue(
            "HTML serialization depth limit exceeded",
        ));
    }
    match val {
        ScalarValue::Null | ScalarValue::Absent => Ok(()),
        ScalarValue::Bool(b) => sink.push_bytes(if *b { b"true" } else { b"false" }),
        ScalarValue::Int32(v) => sink.push_bytes(alloc::format!("{v}").as_bytes()),
        ScalarValue::Int64(v) => sink.push_bytes(alloc::format!("{v}").as_bytes()),
        ScalarValue::UInt64(v) => sink.push_bytes(alloc::format!("{v}").as_bytes()),
        ScalarValue::Int128(v) => sink.push_bytes(alloc::format!("{v}").as_bytes()),
        ScalarValue::Float64(f) => sink.push_bytes(alloc::format!("{f}").as_bytes()),
        ScalarValue::Utf8(s) => sink.push_escaped(s.as_bytes(), false),
        ScalarValue::List(items) => {
            sink.push_bytes(b"<ul>")?;
            for item in items {
                sink.push_bytes(b"<li>")?;
                serialize_scalar(item, depth + 1, sink)?;
                sink.push_bytes(b"</li>")?;
            }
            sink.push_bytes(b"</ul>")
        }
        ScalarValue::Struct(fields) => {
            sink.push_bytes(b"<dl>")?;
            for (k, v) in fields {
                sink.push_bytes(b"<dt>")?;
                sink.push_escaped(k.as_bytes(), false)?;
                sink.push_bytes(b"</dt><dd>")?;
                serialize_scalar(v, depth + 1, sink)?;
                sink.push_bytes(b"</dd>")?;
            }
            sink.push_bytes(b"</dl>")
        }
        _ => Err(WriteError::UnsupportedValue(
            "unsupported scalar value for HTML writer",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{DemandSink as _, TapeSink};

    fn write_chunks(
        outer: Option<&[u8]>,
        tag: &[u8],
        chunks: &[&[u8]],
    ) -> Result<Vec<u8>, WriteError> {
        let mut sink = TapeSink::new(b"");
        let mut regs = sink.init_regs();
        (regs, _) = sink.on_open(regs, 0, NodeKind::Document, NodeRole::Value);
        if let Some(o) = outer {
            (regs, _) = sink.on_open(regs, 0, NodeKind::Element, NodeRole::Value);
            (regs, _) = sink.on_scalar_bytes(regs, o, NodeKind::String, NodeRole::Key, 0);
        }
        (regs, _) = sink.on_open(regs, 0, NodeKind::Element, NodeRole::Value);
        (regs, _) = sink.on_scalar_bytes(regs, tag, NodeKind::String, NodeRole::Key, 0);
        for &c in chunks {
            (regs, _) = sink.on_scalar_bytes(regs, c, NodeKind::Text, NodeRole::Value, 0);
        }
        (regs, _) = sink.on_close(regs, 0, NodeKind::Element);
        if outer.is_some() {
            (regs, _) = sink.on_close(regs, 0, NodeKind::Element);
        }
        (regs, _) = sink.on_close(regs, 0, NodeKind::Document);
        sink.finish_regs(regs);
        let tape = sink.finish(0).expect("tape");
        write_html(
            &tape,
            None,
            &WriteOptions {
                compact: true,
                ..WriteOptions::default()
            },
        )
    }

    #[test]
    fn multichunk_script_state_and_noscript_cross_chunk_bridge() {
        // Valid multi-chunk `<script>` preserves exact escaped/double-escaped state.
        assert_eq!(
            write_chunks(None, b"script", &[b"<!-- <script>", b"</script> -->"]).unwrap(),
            b"<script><!-- <script></script> --></script>"
        );
        let payload = b"<!-- <script></script> -->";
        let byte_chunks: Vec<&[u8]> = payload.chunks(1).collect();
        assert_eq!(
            write_chunks(None, b"script", &byte_chunks).unwrap(),
            b"<script><!-- <script></script> --></script>"
        );
        for bad in [
            [b"<!-- <scr".as_slice(), b"ipt>unclosed"].as_slice(),
            &[b"<!--", b">", b"<script>", b"</script>"],
            &[b"var x = 1;</scr", b"ipt>"],
        ] {
            assert!(matches!(
                write_chunks(None, b"script", bad),
                Err(WriteError::UnsupportedValue(_))
            ));
        }

        // Cross-chunk `</noscript>` rejected in all rawtext elements under `<noscript>`.
        for tag in [b"style".as_slice(), b"script", b"xmp", b"plaintext"] {
            assert!(matches!(
                write_chunks(Some(b"noscript"), tag, &[b"a</nos", b"cript><img src=x>"]),
                Err(WriteError::UnsupportedValue(_))
            ));
        }
    }
}
