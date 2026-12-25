//! Buffered stdout writer delegating JSON/NDJSON/RFC 7464 serialization directly to
//! `formats::json::write::JsonWriter` (zero ad-hoc CLI JSON serializer duplication).

use std::env;
#[cfg(feature = "engine-nav")]
use std::fmt::Write as _;
use std::io::{self, BufWriter, IsTerminal, Stdout};

#[cfg(feature = "engine-nav")]
use stury::engine::nav::{NavResult, NavValue};
#[cfg(feature = "lang-jq")]
use stury::engine::vm::{
    ValueHandle, ValueTag, VmStore, handle_to_scalar, write_handle_json_checked,
};
use stury::engine::{BatchSink, EngineError, WriterBatchSink};
#[cfg(any(feature = "lang-jq", feature = "lang-sq", feature = "engine-nav"))]
use stury::formats::json::write::JsonWriter;
use stury::host::{ByteWrite, IoError, StdWrite};
#[cfg(feature = "engine-nav")]
use stury::ir::nav::DisplaySuffix;
use stury::model::columnar::{OwnedBatch, ScalarValue};
use stury::model::format::FormatId;
#[cfg(any(feature = "lang-jq", feature = "lang-sq", feature = "engine-nav"))]
use stury::model::write::FormatWriter;
use stury::model::write::{FormatBatchWriter, WriteError, WriteOptions};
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

        if let Some((tid, nidx)) = h.as_tree_node()
            && let Some(tape) = store.tape(tid)
        {
            if nidx == 0 {
                self.writer.write_tree(tape, None, out)?;
            } else {
                stury::model::write::write_tape_json_at(tape, nidx as usize, &self.opts, out)?;
            }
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
        } else if let Some((tid, idx)) = h.as_tree_node() {
            if let Some(tape) = store.tape(tid) {
                let Some(&node) = tape.nodes().get(idx as usize) else {
                    return Ok(false);
                };
                if node.kind() != Some(stury::model::NodeKind::String) {
                    return Ok(false);
                }
                if (node.flags() & stury::model::node_flags::NEEDS_DECODE) == 0 {
                    tape.raw_bytes(node).unwrap_or(&[])
                } else {
                    self.tmp.clear();
                    let _ = tape.decode_string(node, &mut self.tmp);
                    self.tmp.as_slice()
                }
            } else if let ScalarValue::Utf8(s) = handle_to_scalar(h, store) {
                self.tmp.clear();
                self.tmp.extend_from_slice(s.as_bytes());
                self.tmp.as_slice()
            } else {
                return Ok(false);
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

/// Output sink for evaluated `sq` VM values supporting streaming JSON/NDJSON/RFC 7464
/// (`JsonWriter`) and tabular CSV/TSV (`CsvBatchWriter`), tracking emission count and `-e` truthiness.
#[cfg(feature = "lang-sq")]
pub(crate) enum SqValueSink {
    Json(JsonWriter),
    #[cfg(feature = "fmt-csv")]
    Tabular(FormatId, WriteOptions, Vec<ScalarValue>),
}

#[cfg(feature = "lang-sq")]
impl SqValueSink {
    pub(crate) fn new(format: FormatId, wopts: WriteOptions) -> Result<Self, WriteError> {
        #[cfg(feature = "fmt-csv")]
        if matches!(format, FormatId::Csv | FormatId::Tsv) {
            let _ = stury::formats::csv::write::CsvBatchWriter::new(format, wopts.clone())?;
            return Ok(Self::Tabular(format, wopts, Vec::new()));
        }
        Ok(Self::Json(JsonWriter::new(format, wopts)?))
    }

    pub(crate) fn emit_values(
        &mut self,
        values: &[ScalarValue],
        out: &mut OutWriter,
        emitted: &mut u64,
        last_truthy: &mut Option<bool>,
    ) -> Result<(), WriteError> {
        for v in values {
            if matches!(v, ScalarValue::Absent) {
                continue;
            }
            match self {
                Self::Json(w) => {
                    w.write_scalar(v, out)?;
                    out.maybe_flush()?;
                }
                #[cfg(feature = "fmt-csv")]
                Self::Tabular(_, _, rows) => rows.push(v.clone()),
            }
            *emitted += 1;
            *last_truthy = Some(!matches!(v, ScalarValue::Null | ScalarValue::Bool(false)));
        }
        Ok(())
    }

    pub(crate) fn finish(self, out: &mut OutWriter) -> Result<(), WriteError> {
        match self {
            Self::Json(_) => Ok(()),
            #[cfg(feature = "fmt-csv")]
            Self::Tabular(fmt, wopts, rows) => write_scalars_as_table(fmt, wopts, rows, out),
        }
    }
}

#[cfg(all(feature = "lang-sq", feature = "fmt-csv"))]
fn write_scalars_as_table(
    format: FormatId,
    wopts: WriteOptions,
    rows: Vec<ScalarValue>,
    out: &mut OutWriter,
) -> Result<(), WriteError> {
    use stury::host::{InlineExecutor, NeverCancel};
    use stury::lang::sql::TableSchema;
    use stury::model::columnar::LogicalType;
    use stury::ops::query::{BatchTableSource, TableSource};

    if rows.is_empty() {
        return Ok(());
    }
    let items: Vec<ScalarValue> = match rows.as_slice() {
        [ScalarValue::List(es)]
            if !es.is_empty() && es.iter().all(|v| matches!(v, ScalarValue::Struct(_))) =>
        {
            es.clone()
        }
        _ => rows,
    };
    let (mut names, has_struct): (Vec<String>, bool) = (
        Vec::new(),
        items.iter().any(|v| matches!(v, ScalarValue::Struct(_))),
    );
    if has_struct {
        for item in &items {
            match item {
                ScalarValue::Struct(fs) => {
                    for (k, _) in fs {
                        if !names.iter().any(|n| n == k.as_ref()) {
                            names.push(k.as_ref().into());
                        }
                    }
                }
                _ if !names.iter().any(|n| n == "value") => names.push("value".into()),
                _ => {}
            }
        }
        if wopts.sort_keys {
            names.sort();
        }
    }
    if names.is_empty() {
        names.push("value".into());
    }
    let table_rows: Vec<Vec<ScalarValue>> = items
        .into_iter()
        .map(|item| {
            if !has_struct {
                return vec![item];
            }
            match item {
                ScalarValue::Struct(fs) => names
                    .iter()
                    .map(|c| {
                        fs.iter()
                            .find(|(k, _)| k.as_ref() == c.as_str())
                            .map_or(ScalarValue::Null, |(_, v)| v.clone())
                    })
                    .collect(),
                other => names
                    .iter()
                    .map(|c| {
                        if c == "value" {
                            other.clone()
                        } else {
                            ScalarValue::Null
                        }
                    })
                    .collect(),
            }
        })
        .collect();
    let tys = vec![LogicalType::Variant; names.len()];
    let schema = TableSchema::from_pairs(names.iter().cloned().zip(tys.iter().cloned()));
    let tbl = BatchTableSource::from_rows(schema, &table_rows)
        .map_err(|_| WriteError::UnsupportedValue("failed to materialize tabular rows"))?;
    let batches = tbl
        .scan(None, &[], &InlineExecutor, &NeverCancel)
        .map_err(|_| WriteError::UnsupportedValue("failed to scan tabular rows"))?;
    let mut writer = stury::formats::make_batch_writer(format, wopts)?;
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    writer.begin(&refs, &tys, out)?;
    for b in &batches {
        writer.write_batch(b, out)?;
    }
    let _ = writer.finish(out)?;
    Ok(())
}

/// Unified streaming [`BatchSink`] for SQL and relational `sq` queries (supports both
/// scalar-yield JSON output and tabular CSV/TSV/JSON batch output with real `-e` truthiness).
pub(crate) enum CliBatchSink {
    #[cfg(feature = "lang-sq")]
    ScalarJson {
        writer: JsonWriter,
        out: OutWriter,
        emitted: u64,
        last_truthy: Option<bool>,
    },
    Table {
        inner: WriterBatchSink<Box<dyn FormatBatchWriter>, OutWriter>,
        track_scalar: bool,
        last_truthy: Option<bool>,
    },
}

impl CliBatchSink {
    pub(crate) fn new(
        format: FormatId,
        wopts: WriteOptions,
        out: OutWriter,
        column_names: Vec<String>,
        schema: Vec<stury::model::columnar::LogicalType>,
        is_scalar_yield: bool,
    ) -> Result<Self, WriteError> {
        #[cfg(feature = "lang-sq")]
        if is_scalar_yield && !matches!(format, FormatId::Csv | FormatId::Tsv) {
            return Ok(Self::ScalarJson {
                writer: JsonWriter::new(format, wopts)?,
                out,
                emitted: 0,
                last_truthy: None,
            });
        }
        let writer = stury::formats::make_batch_writer(format, wopts)?;
        Ok(Self::Table {
            inner: WriterBatchSink::new(writer, out, column_names, schema),
            track_scalar: is_scalar_yield,
            last_truthy: None,
        })
    }

    pub(crate) const fn emitted(&self) -> u64 {
        match self {
            #[cfg(feature = "lang-sq")]
            Self::ScalarJson { emitted, .. } => *emitted,
            Self::Table { inner, .. } => inner.rows_written(),
        }
    }

    pub(crate) const fn last_truthy(&self) -> Option<bool> {
        match self {
            #[cfg(feature = "lang-sq")]
            Self::ScalarJson { last_truthy, .. } => *last_truthy,
            Self::Table { last_truthy, .. } => *last_truthy,
        }
    }
}

impl BatchSink for CliBatchSink {
    fn push_batch(&mut self, batch: OwnedBatch) -> Result<(), EngineError> {
        match self {
            #[cfg(feature = "lang-sq")]
            Self::ScalarJson {
                writer,
                out,
                emitted,
                last_truthy,
            } => {
                if let Some(col) = batch.columns.first() {
                    for r in 0..batch.len() {
                        let phys = batch.sel.as_ref().map_or(r, |s| s[r] as usize);
                        let sv = col.slice_row_typed_scalar(phys);
                        if matches!(sv, ScalarValue::Absent) {
                            continue;
                        }
                        writer.write_scalar(&sv, out)?;
                        out.maybe_flush().map_err(WriteError::Io)?;
                        *emitted += 1;
                        *last_truthy =
                            Some(!matches!(sv, ScalarValue::Null | ScalarValue::Bool(false)));
                    }
                }
                Ok(())
            }
            Self::Table {
                inner,
                track_scalar,
                last_truthy,
            } => {
                if !batch.is_empty() {
                    if *track_scalar && let Some(col) = batch.columns.first() {
                        for r in (0..batch.len()).rev() {
                            let phys = batch.sel.as_ref().map_or(r, |s| s[r] as usize);
                            let sv = col.slice_row_typed_scalar(phys);
                            if !matches!(sv, ScalarValue::Absent) {
                                *last_truthy = Some(!matches!(
                                    sv,
                                    ScalarValue::Null | ScalarValue::Bool(false)
                                ));
                                break;
                            }
                        }
                    } else {
                        *last_truthy = Some(true);
                    }
                }
                inner.push_batch(batch)
            }
        }
    }

    fn finish(&mut self) -> Result<(), EngineError> {
        match self {
            #[cfg(feature = "lang-sq")]
            Self::ScalarJson { out, .. } => Ok(out.flush_final().map_err(WriteError::Io)?),
            Self::Table { inner, .. } => inner.finish(),
        }
    }
}
