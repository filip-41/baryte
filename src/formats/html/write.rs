//! Streaming HTML5 serializer implementing [`crate::model::write::FormatWriter`] directly over
//! [`crate::host::ByteWrite`] (`no_std + alloc`, zero `unsafe`, zero recursion).

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use super::atoms::TagAtom;
use crate::host::{ByteWrite, IoError};
use crate::model::facts::{FactKind, FactMask, TreeFacts};
use crate::model::format::FormatId;
use crate::model::write::{FormatWriter, WriteError, WriteOptions, WriteReport, present_facts};
use crate::model::{NodeKind, NodeRole, TreeTape, node_ns};

#[cfg(feature = "__columnar")]
use crate::model::columnar::ScalarValue;

const FLUSH_THRESHOLD: usize = 32 * 1024;
#[cfg(feature = "__columnar")]
const MAX_SCALAR_DEPTH: usize = 512;

/// Shared HTML text/attribute escaper (`&`, `<`/`>` or `"`, and optionally U+00A0 -> `&nbsp;`).
pub(crate) fn write_html_escaped(
    out: &mut impl ByteWrite,
    bytes: &[u8],
    is_attr: bool,
    escape_nbsp: bool,
) -> Result<(), IoError> {
    let mut i = 0;
    while i < bytes.len() {
        let stop = if is_attr {
            memchr::memchr2(b'&', b'"', &bytes[i..])
        } else {
            memchr::memchr3(b'&', b'<', b'>', &bytes[i..])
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
        let dropped = present_facts(tape, facts) - FormatId::Html.caps().native_facts;
        let mut sink = HtmlSink::new(out, &self.opts);
        serialize_tape(tape, facts, &mut sink)?;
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
}

#[derive(Default)]
struct WriteFrame<'a> {
    tag: &'a [u8],
    end: usize,
    cur: usize,
    depth: usize,
    raw_text: bool,
    preserve_ws: bool,
    pretty_children: bool,
    emitted_any: bool,
}

fn serialize_tape(
    tape: &TreeTape<'_>,
    facts: Option<&TreeFacts>,
    sink: &mut HtmlSink<'_>,
) -> Result<(), WriteError> {
    let nodes = tape.nodes();
    let Some(&first) = nodes.first() else {
        return Ok(());
    };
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
            stack.push(WriteFrame {
                end,
                cur: usize::from(is_doc),
                pretty_children: !sink.compact,
                emitted_any: emitted,
                ..Default::default()
            });
        }
        _ => {
            if let Some(raw) = tape.raw_bytes(first) {
                sink.push_escaped(raw, false)?;
            }
            return Ok(());
        }
    }

    while let Some(frame) = stack.last_mut() {
        if frame.cur >= frame.end {
            let done = stack.pop().expect("frame");
            if !done.tag.is_empty() {
                sink.indent_if(
                    done.pretty_children && done.emitted_any && !done.preserve_ws,
                    done.depth,
                )?;
                sink.push_wrapped(b"</", done.tag, b">")?;
            }
            continue;
        }
        let idx = frame.cur;
        let node = nodes[idx];
        let child_depth = if frame.tag.is_empty() {
            0
        } else {
            frame.depth + 1
        };
        let (raw_text, preserve_ws, pretty_parent, had_prev) = (
            frame.raw_text,
            frame.preserve_ws,
            frame.pretty_children,
            frame.emitted_any,
        );
        let indent_child = pretty_parent && !preserve_ws && (had_prev || !frame.tag.is_empty());

        match node.kind() {
            Some(NodeKind::Doctype) => {
                frame.cur = idx + 1;
                sink.indent_if(pretty_parent && had_prev, child_depth)?;
                emit_doctype_raw(tape.raw_bytes(node).unwrap_or(b"DOCTYPE html"), sink)?;
                frame.emitted_any = true;
            }
            Some(NodeKind::Comment) => {
                frame.cur = idx + 1;
                sink.indent_if(indent_child, child_depth)?;
                sink.push_wrapped(b"<!--", tape.raw_bytes(node).unwrap_or(&[]), b"-->")?;
                frame.emitted_any = true;
            }
            Some(NodeKind::String)
                if node.role() == Some(NodeRole::Key)
                    && idx + 1 < frame.end
                    && nodes[idx + 1].kind() == Some(NodeKind::Pi) =>
            {
                frame.cur = idx + 2;
                sink.indent_if(indent_child, child_depth)?;
                sink.push_wrapped(b"<?", tape.raw_bytes(node).unwrap_or(&[]), b"")?;
                let data = tape.raw_bytes(nodes[idx + 1]).unwrap_or(&[]);
                sink.push_wrapped(if data.is_empty() { b"" } else { b" " }, data, b"?>")?;
                frame.emitted_any = true;
            }
            Some(NodeKind::Text) => {
                frame.cur = idx + 1;
                if let Some(raw) = tape.raw_bytes(node)
                    && !(!preserve_ws && pretty_parent && node.is_ws_only())
                {
                    if raw_text {
                        sink.push_bytes(raw)?;
                    } else {
                        sink.push_escaped(raw, false)?;
                    }
                    frame.emitted_any = true;
                }
            }
            Some(NodeKind::Element) => {
                let elem_end = idx
                    .saturating_add(node.n().max(1) as usize)
                    .min(nodes.len());
                frame.cur = elem_end;
                frame.emitted_any = true;
                sink.indent_if(indent_child, child_depth)?;
                let tag = nodes
                    .get(idx + 1)
                    .and_then(|&n| tape.raw_bytes(n))
                    .unwrap_or(b"");
                let is_html = node.is_html_ns() || node.ns_id() == node_ns::NONE;
                let atom = if is_html {
                    TagAtom::from_ascii_ci(tag)
                } else {
                    TagAtom::Other
                };
                sink.push_byte(b'<')?;
                sink.push_bytes(tag)?;
                let fc = tape.first_content(idx as u32).min(elem_end);
                let mut acur = idx + 2;
                while acur + 1 < fc {
                    if let Some(k) = tape.raw_bytes(nodes[acur]) {
                        sink.push_byte(b' ')?;
                        sink.push_bytes(k)?;
                        sink.push_bytes(b"=\"")?;
                        if let Some(v) = tape.raw_bytes(nodes[acur + 1]) {
                            sink.push_escaped(v, true)?;
                        }
                        sink.push_byte(b'"')?;
                    }
                    acur += 2;
                }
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
                    preserve_ws: child_preserve,
                    pretty_children: !sink.compact
                        && !child_preserve
                        && should_pretty_children(tape, fc, elem_end),
                    emitted_any: false,
                });
            }
            _ => frame.cur = tape.next_sibling(idx),
        }
    }
    Ok(())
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

fn emit_doctype_raw(raw: &[u8], sink: &mut HtmlSink<'_>) -> Result<(), WriteError> {
    if raw.starts_with(b"<!") {
        sink.push_bytes(raw)
    } else {
        sink.push_wrapped(b"<!", raw, b">")
    }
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
