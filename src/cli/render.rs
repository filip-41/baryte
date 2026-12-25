//! Buffered stdout writer delegating JSON/NDJSON/RFC 7464 serialization directly to
//! `formats::json::write::JsonWriter` (zero ad-hoc CLI JSON serializer duplication).

use std::env;
use std::fmt::Write as _;
use std::io::{self, BufWriter, IsTerminal, Stdout};

#[cfg(feature = "engine-nav")]
use stury::engine::nav::{NavResult, NavValue};
#[cfg(feature = "lang-jq")]
use stury::engine::vm::{
    ValueHandle, ValueTag, VmStore, handle_to_scalar, write_handle_json_checked,
};
#[cfg(feature = "lang-sq")]
use stury::engine::{BatchSink, EngineError};
use stury::formats::json::write::JsonWriter;
use stury::host::{ByteWrite, IoError, StdWrite};
#[cfg(feature = "engine-nav")]
use stury::ir::nav::DisplaySuffix;
#[cfg(feature = "lang-sq")]
use stury::model::columnar::{OwnedBatch, ScalarValue};
use stury::model::format::FormatId;
use stury::model::write::{FormatWriter, WriteError, WriteOptions};
#[cfg(feature = "engine-nav")]
use stury::model::{NodeKind, NodeRole, TreeTape, node_flags};

use super::args::{CliOptions, ColorMode, OutputFormat};

const STDOUT_BUF_CAP: usize = 64 * 1024;

/// 64 KiB buffered stdout writer implementing [`ByteWrite`] with optional per-value flush.
pub(crate) struct OutWriter {
    inner: StdWrite<BufWriter<Stdout>>,
    flush_each: bool,
}

impl OutWriter {
    pub(crate) fn new(unbuffered: bool) -> Self {
        let is_tty = io::stdout().is_terminal();
        Self {
            inner: StdWrite::new(BufWriter::with_capacity(STDOUT_BUF_CAP, io::stdout())),
            flush_each: unbuffered || is_tty,
        }
    }

    #[inline]
    pub(crate) fn maybe_flush(&mut self) -> Result<(), IoError> {
        if self.flush_each {
            self.inner.flush()
        } else {
            Ok(())
        }
    }

    #[inline]
    pub(crate) fn flush_final(&mut self) -> Result<(), IoError> {
        self.inner.flush()
    }
}

impl ByteWrite for OutWriter {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> Result<usize, IoError> {
        self.inner.write(buf)
    }

    #[inline]
    fn write_all(&mut self, buf: &[u8]) -> Result<(), IoError> {
        self.inner.write_all(buf)
    }

    #[inline]
    fn flush(&mut self) -> Result<(), IoError> {
        self.inner.flush()
    }
}

/// Resolves effective [`WriteOptions`] and target [`FormatId`] from [`CliOptions`].
pub(crate) fn build_write_options(opts: &CliOptions) -> (FormatId, WriteOptions) {
    let mut raw_output = opts.raw_output;
    let format = match opts.to {
        Some(OutputFormat::Format(f)) => f,
        Some(OutputFormat::Raw) => {
            raw_output = true;
            FormatId::Json
        }
        None => FormatId::Json,
    };
    let color = match opts.color {
        ColorMode::Always => true,
        ColorMode::Never => false,
        ColorMode::Auto => {
            io::stdout().is_terminal()
                && env::var_os("NO_COLOR").is_none_or(|v| v.is_empty())
                && !raw_output
        }
    };
    let jq_colors = if color {
        env::var("JQ_COLORS").ok()
    } else {
        None
    };
    let indent = match opts.explicit_indent {
        Some(n) if n >= 0 => n as u8,
        _ => 2,
    };
    let compact = opts.compact || matches!(format, FormatId::Ndjson | FormatId::Rfc7464);
    let wopts = WriteOptions {
        indent,
        tab: opts.tab,
        compact,
        sort_keys: opts.sort_keys,
        ascii: opts.ascii_output,
        raw_output,
        join_output: opts.join_output,
        nul_terminated: opts.raw_output0,
        color,
        jq_colors,
        allow_non_finite: false,
        framing: format.caps().default_framing,
        delimiter: opts.delimiter,
        write_header: !opts.no_header,
        ..WriteOptions::default()
    };
    (format, wopts)
}

/// Thin streaming adapter writing jq [`ValueHandle`]s through `JsonWriter` (with zero-alloc
/// compact fast path via `write_handle_json_checked`).
#[cfg(feature = "lang-jq")]
pub(crate) struct HandleFormatter {
    format: FormatId,
    opts: WriteOptions,
    writer: JsonWriter,
    fast_compact: bool,
    scratch: String,
    tmp: Vec<u8>,
}

#[cfg(feature = "lang-jq")]
impl HandleFormatter {
    pub(crate) fn new(format: FormatId, opts: WriteOptions) -> Result<Self, WriteError> {
        let fast_compact = opts.compact && !opts.sort_keys && !opts.ascii && !opts.color;
        let writer = JsonWriter::new(format, opts.clone())?;
        Ok(Self {
            format,
            opts,
            writer,
            fast_compact,
            scratch: String::new(),
            tmp: Vec::new(),
        })
    }

    pub(crate) fn emit(
        &mut self,
        h: ValueHandle,
        store: &VmStore<'_>,
        out: &mut OutWriter,
    ) -> Result<(), WriteError> {
        if self.fast_compact {
            if self.format == FormatId::Rfc7464 {
                out.write_all(&[0x1E])?;
            }
            if !self.try_emit_raw_str(h, store, out)? {
                self.scratch.clear();
                write_handle_json_checked(
                    h,
                    store,
                    &mut self.scratch,
                    usize::MAX,
                    usize::MAX,
                    None,
                )
                .map_err(|_| WriteError::UnsupportedValue("JSON serialization failed"))?;
                out.write_all(self.scratch.as_bytes())?;
            }
            if self.opts.nul_terminated {
                out.write_all(&[0])?;
            } else if !self.opts.join_output {
                out.write_all(b"\n")?;
            }
            out.maybe_flush()?;
            return Ok(());
        }

        if let Some((tid, 0)) = h.as_tree_node()
            && let Some(tape) = store.tape(tid)
        {
            self.writer.write_tree(tape, None, out)?;
        } else {
            let sc = handle_to_scalar(h, store);
            self.writer.write_scalar(&sc, out)?;
        }
        out.maybe_flush()?;
        Ok(())
    }

    fn try_emit_raw_str(
        &mut self,
        h: ValueHandle,
        store: &VmStore<'_>,
        out: &mut OutWriter,
    ) -> Result<bool, WriteError> {
        if !self.opts.raw_output {
            return Ok(false);
        }
        let raw = if matches!(h.tag(), ValueTag::StrInline | ValueTag::StrSpan) {
            store.str_bytes(&h)
        } else if let Some((tid, idx)) = h.as_tree_node()
            && let Some(tape) = store.tape(tid)
            && let Some(&node) = tape.nodes().get(idx as usize)
            && node.kind() == Some(stury::model::NodeKind::String)
        {
            if (node.flags() & stury::model::node_flags::NEEDS_DECODE) == 0 {
                tape.raw_bytes(node).unwrap_or(&[])
            } else {
                self.tmp.clear();
                let _ = tape.decode_string(node, &mut self.tmp);
                self.tmp.as_slice()
            }
        } else {
            return Ok(false);
        };
        if self.opts.nul_terminated && raw.contains(&0) {
            return Err(WriteError::UnsupportedValue(
                "cannot write string containing NUL byte with --raw-output0",
            ));
        }
        out.write_all(raw)?;
        Ok(true)
    }
}

/// Renders a navigation query result (`jsonpath`, `xpath`, `css`) honoring `DisplaySuffix`.
#[cfg(feature = "engine-nav")]
pub(crate) fn write_nav_result(
    res: &NavResult,
    tape: &TreeTape<'_>,
    format: FormatId,
    opts: &WriteOptions,
    out: &mut OutWriter,
) -> Result<(u64, Option<bool>), WriteError> {
    use stury::model::columnar::ScalarValue;

    let mut jw = JsonWriter::new(format, opts.clone())?;
    let (mut emitted, mut last_truthy) = (0u64, None);

    let handles = match &res.value {
        NavValue::NodeSet(h) => h,
        scalar => {
            let (sc, tr) = match scalar {
                NavValue::Boolean(b) => (ScalarValue::Bool(*b), *b),
                NavValue::Number(n) => (ScalarValue::Float64(*n), true),
                NavValue::String(s) => (ScalarValue::Utf8(s.clone()), true),
                NavValue::NodeSet(_) => unreachable!(),
            };
            jw.write_scalar(&sc, out)?;
            out.maybe_flush()?;
            return Ok((1, Some(tr)));
        }
    };

    let mut scratch = Vec::new();
    for &h in handles {
        let idx = h as usize;
        if idx >= tape.nodes().len() {
            continue;
        }
        match &res.display_suffix {
            DisplaySuffix::Text | DisplaySuffix::Attr(_) | DisplaySuffix::Html => {
                let text = match &res.display_suffix {
                    DisplaySuffix::Text => collect_element_text(tape, idx),
                    DisplaySuffix::Attr(name) => {
                        let Some(val) = find_element_attr(tape, idx, name, &mut scratch) else {
                            continue;
                        };
                        val
                    }
                    DisplaySuffix::Html => render_element_xml(tape, idx, &mut scratch),
                    _ => unreachable!(),
                };
                out.write_all(text.as_bytes())?;
                out.write_all(b"\n")?;
                last_truthy = Some(true);
            }
            DisplaySuffix::Json => {
                let sc = element_to_pup_json(tape, idx, &mut scratch);
                jw.write_scalar(&sc, out)?;
                last_truthy = Some(true);
            }
            DisplaySuffix::Default => {
                let node = tape.nodes()[idx];
                let sc = match node.kind() {
                    Some(NodeKind::Element) => element_to_pup_json(tape, idx, &mut scratch),
                    Some(NodeKind::Attr) => ScalarValue::Utf8(node_lossy(tape, node)),
                    _ => tape.to_scalar(idx),
                };
                last_truthy = Some(!matches!(sc, ScalarValue::Null | ScalarValue::Bool(false)));
                jw.write_scalar(&sc, out)?;
            }
        }
        out.maybe_flush()?;
        emitted += 1;
    }
    Ok((emitted, last_truthy))
}

#[cfg(feature = "engine-nav")]
#[inline]
fn node_lossy(tape: &TreeTape<'_>, n: stury::model::Node) -> String {
    tape.raw_bytes(n)
        .map(|b| String::from_utf8_lossy(b).into_owned())
        .unwrap_or_default()
}

#[cfg(feature = "engine-nav")]
type ElemAttrs = (String, Vec<(String, String)>, usize, usize);

/// Extracts `(tag, attrs, first_child, end)` when `tape.nodes()[idx]` is an XML/HTML `Element`.
#[cfg(feature = "engine-nav")]
fn elem_attrs(tape: &TreeTape<'_>, idx: usize, scratch: &mut Vec<u8>) -> Option<ElemAttrs> {
    let nodes = tape.nodes();
    let n = *nodes.get(idx)?;
    if n.kind() != Some(NodeKind::Element) {
        return None;
    }
    let end = idx.saturating_add(n.n() as usize).min(nodes.len());
    let tag = nodes
        .get(idx + 1)
        .map_or_else(String::new, |&tn| node_lossy(tape, tn));
    let (mut attrs, mut cur) = (Vec::new(), idx + 2);
    while cur + 1 < end
        && nodes[cur].role() == Some(NodeRole::Key)
        && nodes[cur + 1].kind() == Some(NodeKind::Attr)
    {
        attrs.push((
            tape.decode_string_lossy(nodes[cur], scratch),
            node_lossy(tape, nodes[cur + 1]),
        ));
        cur += 2;
    }
    Some((tag, attrs, cur, end))
}

#[cfg(feature = "engine-nav")]
fn collect_element_text(tape: &TreeTape<'_>, idx: usize) -> String {
    let nodes = tape.nodes();
    let Some(&n) = nodes.get(idx) else {
        return String::new();
    };
    match n.kind() {
        Some(NodeKind::Text | NodeKind::Attr) => node_lossy(tape, n),
        Some(NodeKind::String) => tape.decode_string_lossy(n, &mut Vec::new()),
        _ if n.is_container() => {
            let end = idx.saturating_add(n.n() as usize).min(nodes.len());
            let mut out = String::new();
            for &c in &nodes[idx + 1..end] {
                if c.kind() == Some(NodeKind::Text) {
                    out.push_str(&node_lossy(tape, c));
                }
            }
            out
        }
        _ => String::new(),
    }
}

#[cfg(feature = "engine-nav")]
fn find_element_attr(
    tape: &TreeTape<'_>,
    idx: usize,
    name: &str,
    scratch: &mut Vec<u8>,
) -> Option<String> {
    elem_attrs(tape, idx, scratch)?
        .1
        .into_iter()
        .find(|(k, _)| k == name)
        .map(|(_, v)| v)
}

#[cfg(feature = "engine-nav")]
fn element_to_pup_json(
    tape: &TreeTape<'_>,
    idx: usize,
    scratch: &mut Vec<u8>,
) -> stury::model::columnar::ScalarValue {
    use stury::model::columnar::ScalarValue;
    let Some((tag, attrs, mut cur, end)) = elem_attrs(tape, idx, scratch) else {
        return if idx < tape.nodes().len() {
            tape.to_scalar(idx)
        } else {
            ScalarValue::Null
        };
    };
    let mut fields = Vec::with_capacity(attrs.len() + 3);
    fields.push((Box::from("tag"), ScalarValue::Utf8(tag)));
    for (k, v) in attrs {
        fields.push((k.into_boxed_str(), ScalarValue::Utf8(v)));
    }
    let (nodes, mut text, mut kids) = (tape.nodes(), String::new(), Vec::new());
    while cur < end {
        let cn = nodes[cur];
        if cn.kind() == Some(NodeKind::Element) {
            kids.push(element_to_pup_json(tape, cur, scratch));
            cur = tape.next_sibling(cur);
        } else if cn.kind() == Some(NodeKind::Text) && (cn.flags() & node_flags::IS_WS_ONLY) == 0 {
            text.push_str(&node_lossy(tape, cn));
            cur += 1;
        } else {
            cur = tape.next_sibling(cur);
        }
    }
    if !text.is_empty() {
        fields.push((Box::from("text"), ScalarValue::Utf8(text)));
    }
    if !kids.is_empty() {
        fields.push((Box::from("children"), ScalarValue::List(kids)));
    }
    ScalarValue::Struct(fields)
}

#[cfg(feature = "engine-nav")]
fn render_element_xml(tape: &TreeTape<'_>, idx: usize, scratch: &mut Vec<u8>) -> String {
    let Some((tag, attrs, mut cur, end)) = elem_attrs(tape, idx, scratch) else {
        return collect_element_text(tape, idx);
    };
    let mut out = format!("<{tag}");
    for (k, v) in attrs {
        let _ = write!(out, " {k}=\"{v}\"");
    }
    out.push('>');
    let nodes = tape.nodes();
    while cur < end {
        let cn = nodes[cur];
        if cn.kind() == Some(NodeKind::Element) {
            out.push_str(&render_element_xml(tape, cur, scratch));
            cur = tape.next_sibling(cur);
        } else if cn.kind() == Some(NodeKind::Text) {
            out.push_str(&node_lossy(tape, cn));
            cur += 1;
        } else {
            cur = tape.next_sibling(cur);
        }
    }
    let _ = write!(out, "</{tag}>");
    out
}

/// Emits evaluated `sq` [`ScalarValue`]s through [`JsonWriter`], skipping top-level `Absent`
/// and tracking emission count and jq/sq truthiness for `-e`/`--exit-status`.
#[cfg(feature = "lang-sq")]
pub(crate) fn write_sq_values(
    values: &[ScalarValue],
    writer: &mut JsonWriter,
    out: &mut OutWriter,
    emitted: &mut u64,
    last_truthy: &mut Option<bool>,
) -> Result<(), WriteError> {
    for v in values {
        if matches!(v, ScalarValue::Absent) {
            continue;
        }
        writer.write_scalar(v, out)?;
        out.maybe_flush()?;
        *emitted += 1;
        *last_truthy = Some(!matches!(v, ScalarValue::Null | ScalarValue::Bool(false)));
    }
    Ok(())
}

/// Streaming [`BatchSink`] for single-column scalar `sq` relational queries (`yield <expr>`)
/// emitting each non-`Absent` row value directly through [`JsonWriter`] in O(batch) RAM.
#[cfg(feature = "lang-sq")]
pub(crate) struct SqScalarBatchSink {
    writer: JsonWriter,
    out: OutWriter,
    emitted: u64,
    last_truthy: Option<bool>,
}

#[cfg(feature = "lang-sq")]
impl SqScalarBatchSink {
    pub(crate) fn new(writer: JsonWriter, out: OutWriter) -> Self {
        Self {
            writer,
            out,
            emitted: 0,
            last_truthy: None,
        }
    }

    pub(crate) const fn emitted(&self) -> u64 {
        self.emitted
    }

    pub(crate) const fn last_truthy(&self) -> Option<bool> {
        self.last_truthy
    }
}

#[cfg(feature = "lang-sq")]
impl BatchSink for SqScalarBatchSink {
    fn push_batch(&mut self, batch: OwnedBatch) -> Result<(), EngineError> {
        let Some(col) = batch.columns.first() else {
            return Ok(());
        };
        for r in 0..batch.len() {
            let phys = batch.sel.as_ref().map_or(r, |s| s[r] as usize);
            let sv = col.slice_row_typed_scalar(phys);
            if matches!(sv, ScalarValue::Absent) {
                continue;
            }
            self.writer.write_scalar(&sv, &mut self.out)?;
            self.out.maybe_flush().map_err(WriteError::Io)?;
            self.emitted += 1;
            self.last_truthy = Some(!matches!(sv, ScalarValue::Null | ScalarValue::Bool(false)));
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<(), EngineError> {
        self.out.flush_final().map_err(WriteError::Io)?;
        Ok(())
    }
}
