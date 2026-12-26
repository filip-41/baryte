//! Unified `HandleFormatter`, navigation result rendering, `SqValueSink`,
//! scalar-to-table conversion, and `CliBatchSink`.

#![forbid(unsafe_code)]

use stury::engine::nav::{
    NavResult, NavValue, extract_display_node, extract_display_text, node_pup_json, node_text,
};
use stury::engine::vm::{
    ValueHandle, ValueTag, VmStore, handle_to_scalar, write_handle_json_checked,
};
use stury::engine::{BatchSink, EngineError, WriterBatchSink};
use stury::formats::{make_batch_writer, make_tree_writer};
use stury::host::{ByteWrite, Executor, InlineExecutor, IoError, NeverCancel};
use stury::ir::nav::DisplaySuffix;
use stury::lang::sql::TableSchema;
use stury::model::columnar::{LogicalType, OwnedBatch, ScalarValue, VectorBatch};
use stury::model::format::{CapFlags, FormatId};
use stury::model::write::{FormatBatchWriter, FormatWriter, WriteError, WriteOptions};
use stury::model::{NodeKind, TreeTape};
use stury::ops::query::{BatchTableSource, TableSource};

use super::args::{CliOptions, OutputFormat};
use super::out::{
    OutWriter, build_write_options, compact_json_scalar, is_batch_only, is_table_output,
    resolve_stdout_color,
};
use super::table::{TableRenderer, project_scalar_rows, write_scalars_as_display_table};

#[inline]
fn is_truthy(v: &ScalarValue) -> bool {
    !matches!(v, ScalarValue::Null | ScalarValue::Bool(false))
}

pub(crate) struct HandleFormatter {
    format: FormatId,
    opts: WriteOptions,
    writer: Option<Box<dyn FormatWriter>>,
    tabular: Option<Vec<ScalarValue>>,
    display_table: bool,
    table_color: bool,
    fast: bool,
    scratch: String,
    tmp: Vec<u8>,
}

impl HandleFormatter {
    pub(crate) fn new(
        format: FormatId,
        opts: WriteOptions,
        display_table: bool,
        table_color: bool,
    ) -> Result<Self, WriteError> {
        if display_table {
            return Ok(Self {
                format,
                opts,
                writer: None,
                tabular: Some(Vec::new()),
                display_table: true,
                table_color,
                fast: false,
                scratch: String::new(),
                tmp: Vec::new(),
            });
        }
        let is_j = matches!(
            format,
            FormatId::Json | FormatId::Ndjson | FormatId::Rfc7464
        );
        let fast = is_j && opts.compact && !opts.sort_keys && !opts.ascii && !opts.color;
        let (writer, tabular) = if is_batch_only(format) {
            let _ = make_batch_writer(format, opts.clone())?;
            (None, Some(Vec::new()))
        } else {
            (Some(make_tree_writer(format, opts.clone())?), None)
        };
        Ok(Self {
            format,
            opts,
            writer,
            tabular,
            display_table: false,
            table_color,
            fast,
            scratch: String::new(),
            tmp: Vec::new(),
        })
    }

    pub(crate) fn emit(
        &mut self,
        h: ValueHandle,
        st: &VmStore<'_>,
        out: &mut OutWriter,
    ) -> Result<(), WriteError> {
        if let Some(ref mut rows) = self.tabular {
            rows.push(handle_to_scalar(h, st));
            return Ok(());
        }
        if self.fast {
            if self.format == FormatId::Rfc7464 {
                out.write_all(&[0x1E])?;
            }
            if !self.try_raw(h, st, out)? {
                self.scratch.clear();
                write_handle_json_checked(h, st, &mut self.scratch, usize::MAX, usize::MAX, None)
                    .map_err(|_| WriteError::UnsupportedValue("JSON serialization failed"))?;
                out.write_all(self.scratch.as_bytes())?;
            }
            if self.opts.nul_terminated {
                out.write_all(&[0])?;
            } else if !self.opts.join_output {
                out.write_all(b"\n")?;
            }
            return out.maybe_flush().map_err(WriteError::Io);
        }
        let w = self.writer.as_mut().unwrap();
        let is_j = matches!(
            self.format,
            FormatId::Json | FormatId::Ndjson | FormatId::Rfc7464
        );
        if let Some((tid, nidx)) = h.as_tree_node()
            && let Some(tape) = st.tape(tid)
        {
            if nidx == 0 {
                w.write_tree(tape, None, out)?;
            } else if is_j {
                stury::model::write::write_tape_json_at(tape, nidx as usize, &self.opts, out)?;
            } else {
                w.write_scalar(&tape.to_scalar(nidx as usize), out)?;
            }
        } else {
            w.write_scalar(&handle_to_scalar(h, st), out)?;
        }
        out.maybe_flush().map_err(WriteError::Io)
    }

    pub(crate) fn finish(&mut self, out: &mut OutWriter) -> Result<(), WriteError> {
        if let Some(rows) = self.tabular.take() {
            if self.display_table {
                return write_scalars_as_display_table(
                    &rows,
                    self.opts.sort_keys,
                    self.table_color,
                    out,
                )
                .map_err(WriteError::Io);
            }
            return write_scalars_as_table(self.format, self.opts.clone(), rows, out);
        }
        if let Some(ref mut w) = self.writer {
            let _ = w.finish(out)?;
        }
        Ok(())
    }

    fn try_raw(
        &mut self,
        h: ValueHandle,
        st: &VmStore<'_>,
        out: &mut OutWriter,
    ) -> Result<bool, WriteError> {
        if !self.opts.raw_output {
            return Ok(false);
        }
        let raw = if matches!(h.tag(), ValueTag::StrInline | ValueTag::StrSpan) {
            st.str_bytes(&h)
        } else if let Some((tid, idx)) = h.as_tree_node() {
            if let Some(tape) = st.tape(tid) {
                let Some(&n) = tape.nodes().get(idx as usize) else {
                    return Ok(false);
                };
                if n.kind() != Some(NodeKind::String) {
                    return Ok(false);
                }
                if (n.flags() & stury::model::node_flags::NEEDS_DECODE) == 0 {
                    tape.raw_bytes(n).unwrap_or(&[])
                } else {
                    self.tmp.clear();
                    let _ = tape.decode_string(n, &mut self.tmp);
                    &self.tmp
                }
            } else if let ScalarValue::Utf8(s) = handle_to_scalar(h, st) {
                self.tmp.clear();
                self.tmp.extend_from_slice(s.as_bytes());
                &self.tmp
            } else {
                return Ok(false);
            }
        } else {
            return Ok(false);
        };
        if self.opts.nul_terminated && raw.contains(&0) {
            return Err(WriteError::UnsupportedValue(
                "string contains NUL under --raw-output0",
            ));
        }
        out.write_all(raw)?;
        Ok(true)
    }
}

/// Emits a [`NavResult`] into `sink`/`out` reusing `stury::engine::nav` display helpers
/// (with `MAX_DISPLAY_DEPTH` protection and persistent writer across documents).
pub(crate) fn write_nav_result(
    res: &NavResult,
    tape: &TreeTape<'_>,
    fmt: FormatId,
    opts: &WriteOptions,
    sink: &mut SqValueSink,
    out: &mut OutWriter,
) -> Result<(u64, Option<bool>), WriteError> {
    let handles = match &res.value {
        NavValue::NodeSet(h) => h,
        scalar => {
            let (sc, b) = match scalar {
                NavValue::Boolean(b) => (ScalarValue::Bool(*b), *b),
                NavValue::Number(n) => (ScalarValue::Float64(*n), true),
                NavValue::String(s) => (ScalarValue::Utf8(s.clone()), true),
                NavValue::NodeSet(_) => unreachable!(),
            };
            let (mut em, mut tr) = (0u64, None);
            sink.emit_values(&[sc], out, &mut em, &mut tr)?;
            return Ok((em, Some(b)));
        }
    };
    let is_tree = matches!(sink, SqValueSink::Tree(_));
    let (mut em, mut tr) = (0u64, None);
    for &h in handles {
        let idx = h as usize;
        if idx >= tape.nodes().len() {
            continue;
        }
        match &res.display_suffix {
            DisplaySuffix::Table => {
                if let Some(ScalarValue::List(rows)) =
                    extract_display_node(tape, idx, &DisplaySuffix::Table)
                {
                    sink.emit_values(&rows, out, &mut em, &mut tr)?;
                }
            }
            DisplaySuffix::Text | DisplaySuffix::Attr(_) | DisplaySuffix::Html => {
                let Some(text) = extract_display_text(tape, idx, &res.display_suffix) else {
                    continue;
                };
                if is_tree {
                    out.write_all(text.as_bytes())?;
                    out.write_all(b"\n")?;
                    out.maybe_flush()?;
                    em += 1;
                    tr = Some(true);
                } else {
                    sink.emit_values(&[ScalarValue::Utf8(text)], out, &mut em, &mut tr)?;
                }
            }
            DisplaySuffix::Json => {
                sink.emit_values(&[node_pup_json(tape, idx)], out, &mut em, &mut tr)?;
            }
            DisplaySuffix::Default => {
                let kind = tape.nodes()[idx].kind();
                if opts.raw_output && kind == Some(NodeKind::Element) {
                    let txt = node_text(tape, idx);
                    if is_tree
                        && !opts.nul_terminated
                        && !opts.join_output
                        && matches!(fmt, FormatId::Json | FormatId::Ndjson)
                    {
                        out.write_all(txt.as_bytes())?;
                        out.write_all(b"\n")?;
                        out.maybe_flush()?;
                        em += 1;
                        tr = Some(true);
                    } else {
                        sink.emit_values(&[ScalarValue::Utf8(txt)], out, &mut em, &mut tr)?;
                    }
                } else {
                    let val = match kind {
                        Some(NodeKind::Element) => node_pup_json(tape, idx),
                        Some(NodeKind::Attr) => ScalarValue::Utf8(node_text(tape, idx)),
                        _ => tape.to_scalar(idx),
                    };
                    sink.emit_values(&[val], out, &mut em, &mut tr)?;
                }
            }
        }
    }
    Ok((em, tr))
}

pub(crate) enum SqValueSink {
    Tree(Box<dyn FormatWriter>),
    Tabular(FormatId, WriteOptions, Vec<ScalarValue>),
    DisplayTable {
        rows: Vec<ScalarValue>,
        sort_keys: bool,
        color: bool,
    },
}

impl SqValueSink {
    pub(crate) fn for_cli(o: &CliOptions) -> Result<Self, WriteError> {
        let (fmt, wo) = build_write_options(o);
        if is_table_output(o) {
            return Ok(Self::DisplayTable {
                rows: Vec::new(),
                sort_keys: o.sort_keys,
                color: resolve_stdout_color(o, false),
            });
        }
        Self::new(fmt, wo)
    }

    pub(crate) fn new(fmt: FormatId, wo: WriteOptions) -> Result<Self, WriteError> {
        if is_batch_only(fmt) {
            let _ = make_batch_writer(fmt, wo.clone())?;
            return Ok(Self::Tabular(fmt, wo, Vec::new()));
        }
        Ok(Self::Tree(make_tree_writer(fmt, wo)?))
    }

    pub(crate) fn emit_values(
        &mut self,
        vs: &[ScalarValue],
        out: &mut OutWriter,
        em: &mut u64,
        tr: &mut Option<bool>,
    ) -> Result<(), WriteError> {
        for v in vs {
            if matches!(v, ScalarValue::Absent) {
                continue;
            }
            match self {
                Self::Tree(w) => {
                    w.write_scalar(v, out)?;
                    out.maybe_flush()?;
                }
                Self::Tabular(_, _, rows) | Self::DisplayTable { rows, .. } => rows.push(v.clone()),
            }
            *em += 1;
            *tr = Some(is_truthy(v));
        }
        Ok(())
    }

    pub(crate) fn finish(self, out: &mut OutWriter) -> Result<(), WriteError> {
        match self {
            Self::Tree(mut w) => w.finish(out).map(|_| ()),
            Self::Tabular(f, wo, rows) => write_scalars_as_table(f, wo, rows, out),
            Self::DisplayTable {
                rows,
                sort_keys,
                color,
            } => {
                write_scalars_as_display_table(&rows, sort_keys, color, out).map_err(WriteError::Io)
            }
        }
    }
}

pub(crate) fn write_scalars_as_table(
    fmt: FormatId,
    wo: WriteOptions,
    rows: Vec<ScalarValue>,
    out: &mut dyn ByteWrite,
) -> Result<(), WriteError> {
    if rows.is_empty() {
        if fmt == FormatId::Parquet {
            return Err(WriteError::UnsupportedValue(
                "cannot write Parquet output with 0 columns (empty result)",
            ));
        }
        let mut w = make_batch_writer(fmt, wo)?;
        w.begin(&[], &[], out)?;
        let _ = w.finish(out)?;
        return Ok(());
    }
    let (names, mut trows) = project_scalar_rows(&rows, wo.sort_keys, false);
    let tys = infer_scalar_column_types(&mut trows, names.len());
    let sh = TableSchema::from_pairs(names.iter().cloned().zip(tys.iter().cloned()));
    let tbl = BatchTableSource::from_rows(sh, &trows)
        .map_err(|_| WriteError::UnsupportedValue("materialize rows failed"))?;
    let bs = tbl
        .scan(None, &[], &InlineExecutor, &NeverCancel)
        .map_err(|_| WriteError::UnsupportedValue("scan rows failed"))?;
    let mut w = make_batch_writer(fmt, wo)?;
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    w.begin(&refs, &tys, out)?;
    for b in &bs {
        w.write_batch(b, out)?;
    }
    let _ = w.finish(out)?;
    Ok(())
}

fn infer_scalar_column_types(trows: &mut [Vec<ScalarValue>], ncols: usize) -> Vec<LogicalType> {
    let mut tys = vec![LogicalType::Null; ncols];
    for row in trows.iter() {
        for (ci, val) in row.iter().enumerate() {
            let vty = match val.logical_type() {
                LogicalType::List(_) | LogicalType::Struct(_) => LogicalType::Variant,
                other => other,
            };
            tys[ci] = match (&tys[ci], &vty) {
                (LogicalType::Null, t) | (t, LogicalType::Null) => t.clone(),
                (a, b) if a == b => a.clone(),
                (LogicalType::Int32, LogicalType::Int64)
                | (LogicalType::Int64, LogicalType::Int32) => LogicalType::Int64,
                (LogicalType::Int32 | LogicalType::Int64, LogicalType::UInt64)
                | (LogicalType::UInt64, LogicalType::Int32 | LogicalType::Int64) => {
                    LogicalType::Decimal {
                        precision: 20,
                        scale: 0,
                    }
                }
                (
                    LogicalType::Int32
                    | LogicalType::Int64
                    | LogicalType::UInt64
                    | LogicalType::Decimal { .. },
                    LogicalType::Float64,
                )
                | (
                    LogicalType::Float64,
                    LogicalType::Int32
                    | LogicalType::Int64
                    | LogicalType::UInt64
                    | LogicalType::Decimal { .. },
                ) => LogicalType::Float64,
                (
                    LogicalType::Int32
                    | LogicalType::Int64
                    | LogicalType::UInt64
                    | LogicalType::Decimal { .. },
                    LogicalType::Decimal { .. },
                )
                | (
                    LogicalType::Decimal { .. },
                    LogicalType::Int32 | LogicalType::Int64 | LogicalType::UInt64,
                ) => LogicalType::Decimal {
                    precision: 38,
                    scale: 0,
                },
                _ => LogicalType::Variant,
            };
        }
    }
    for ty in &mut tys {
        if *ty == LogicalType::Null {
            *ty = LogicalType::Utf8;
        }
    }
    for row in trows.iter_mut() {
        for (ci, val) in row.iter_mut().enumerate() {
            match (&tys[ci], &*val) {
                (LogicalType::Int64, &ScalarValue::Int32(n)) => {
                    *val = ScalarValue::Int64(i64::from(n));
                }
                (LogicalType::Float64, &ScalarValue::Int32(n)) => {
                    *val = ScalarValue::Float64(f64::from(n));
                }
                (LogicalType::Float64, &ScalarValue::Int64(n)) => {
                    *val = ScalarValue::Float64(n as f64);
                }
                (LogicalType::Float64, &ScalarValue::UInt64(n)) => {
                    *val = ScalarValue::Float64(n as f64);
                }
                (
                    &LogicalType::Decimal {
                        precision,
                        scale: 0,
                    },
                    v,
                ) => {
                    let raw = match *v {
                        ScalarValue::Int32(n) => Some(i128::from(n)),
                        ScalarValue::Int64(n) => Some(i128::from(n)),
                        ScalarValue::UInt64(n) => Some(i128::from(n)),
                        _ => None,
                    };
                    if let Some(value) = raw {
                        *val = ScalarValue::Decimal128 {
                            value,
                            precision,
                            scale: 0,
                        };
                    }
                }
                _ => {}
            }
        }
    }
    tys
}

fn format_raw_tsv_cell(v: &ScalarValue) -> String {
    match v {
        ScalarValue::Null | ScalarValue::Absent => String::new(),
        ScalarValue::Bool(b) => if *b { "true" } else { "false" }.into(),
        ScalarValue::Int32(n) => n.to_string(),
        ScalarValue::Int64(n) => n.to_string(),
        ScalarValue::UInt64(n) => n.to_string(),
        ScalarValue::Float64(f) => format!("{f}"),
        ScalarValue::Utf8(s) => s.clone(),
        other => compact_json_scalar(other),
    }
}

pub(crate) enum CliBatchSink {
    Tree {
        writer: Box<dyn FormatWriter>,
        out: OutWriter,
        names: Vec<String>,
        scalar: bool,
        emitted: u64,
        truthy: Option<bool>,
    },
    Table {
        inner: WriterBatchSink<Box<dyn FormatBatchWriter>, OutWriter>,
        scalar: bool,
        truthy: Option<bool>,
    },
    DisplayTable {
        renderer: Option<TableRenderer>,
        out: OutWriter,
        emitted: u64,
        truthy: Option<bool>,
    },
    RawTsv {
        out: OutWriter,
        nul_term: bool,
        join: bool,
        emitted: u64,
        truthy: Option<bool>,
    },
}

impl CliBatchSink {
    pub(crate) fn new(
        o: &CliOptions,
        out: OutWriter,
        names: Vec<String>,
        schema: Vec<LogicalType>,
        scalar: bool,
    ) -> Result<Self, WriteError> {
        if is_table_output(o) {
            let color = resolve_stdout_color(o, false);
            return Ok(Self::DisplayTable {
                renderer: Some(TableRenderer::new(names, color)),
                out,
                emitted: 0,
                truthy: None,
            });
        }
        let raw_mode = o.raw_output || matches!(o.to, Some(OutputFormat::Raw));
        if raw_mode && !scalar && names.len() > 1 && matches!(o.to, None | Some(OutputFormat::Raw))
        {
            return Ok(Self::RawTsv {
                out,
                nul_term: o.raw_output0,
                join: o.join_output,
                emitted: 0,
                truthy: None,
            });
        }
        let eff_scalar = scalar || (raw_mode && names.len() == 1);
        let (fmt, wo) = build_write_options(o);
        let b_ok = fmt.caps().flags.contains(CapFlags::WRITE_BATCH);
        if (eff_scalar && !is_batch_only(fmt)) || !b_ok {
            let writer = make_tree_writer(fmt, wo)?;
            return Ok(Self::Tree {
                writer,
                out,
                names,
                scalar: eff_scalar,
                emitted: 0,
                truthy: None,
            });
        }
        let inner = WriterBatchSink::new(make_batch_writer(fmt, wo)?, out, names, schema);
        Ok(Self::Table {
            inner,
            scalar: eff_scalar,
            truthy: None,
        })
    }
    pub(crate) const fn emitted(&self) -> u64 {
        match self {
            Self::Tree { emitted, .. }
            | Self::DisplayTable { emitted, .. }
            | Self::RawTsv { emitted, .. } => *emitted,
            Self::Table { inner, .. } => inner.rows_written(),
        }
    }
    pub(crate) const fn last_truthy(&self) -> Option<bool> {
        match self {
            Self::Tree { truthy, .. }
            | Self::Table { truthy, .. }
            | Self::DisplayTable { truthy, .. }
            | Self::RawTsv { truthy, .. } => *truthy,
        }
    }

    /// Drains all batches from `src` into this sink, mapping `BrokenPipe` cleanly and returning
    /// the CLI exit status (honoring `-e`/`--exit-status`).
    pub(crate) fn drain_source(
        mut self,
        src: &dyn TableSource,
        ex: &dyn Executor,
        ctx: &str,
        exit_status_flag: bool,
    ) -> super::input::Res {
        let ms = src
            .open_source(None, &[], None, None, ex, &NeverCancel)
            .map_err(|e| super::diag::CliError::rt_at(ctx, e))?;
        let types = ms.schema().to_vec();
        let mut cursor = ms.new_cursor();
        let mut batch = VectorBatch::new_with_schema(&types, 0);
        while cursor
            .next_batch(&mut batch, &NeverCancel)
            .map_err(|e| super::diag::CliError::rt_at(ctx, e))?
        {
            if batch.is_empty() {
                continue;
            }
            let owned = core::mem::replace(&mut batch, VectorBatch::new_with_schema(&types, 0));
            match self.push_batch(owned) {
                Ok(()) => {}
                Err(EngineError::Io(IoError::BrokenPipe)) => return Ok(super::RunExit::BrokenPipe),
                Err(e) => return Err(super::diag::CliError::rt(e)),
            }
        }
        match self.finish() {
            Ok(()) => Ok(super::RunExit::Code(super::input::exit_status(
                exit_status_flag,
                self.emitted(),
                self.last_truthy(),
            ))),
            Err(EngineError::Io(IoError::BrokenPipe)) => Ok(super::RunExit::BrokenPipe),
            Err(e) => Err(super::diag::CliError::rt(e)),
        }
    }
}

impl BatchSink for CliBatchSink {
    fn push_batch(&mut self, batch: OwnedBatch) -> Result<(), EngineError> {
        match self {
            Self::Tree {
                writer,
                out,
                names,
                scalar,
                emitted,
                truthy,
            } => {
                for r in 0..batch.len() {
                    let p = batch.sel.as_ref().map_or(r, |s| s[r] as usize);
                    let sv = if *scalar {
                        let Some(c) = batch.columns.first() else {
                            continue;
                        };
                        c.slice_row_typed_scalar(p)
                    } else {
                        let fs = batch.columns.iter().enumerate().map(|(ci, c)| {
                            let n = names
                                .get(ci)
                                .cloned()
                                .unwrap_or_else(|| format!("col_{ci}"));
                            (n.into_boxed_str(), c.slice_row_typed_scalar(p))
                        });
                        ScalarValue::Struct(fs.collect())
                    };
                    if matches!(sv, ScalarValue::Absent) {
                        continue;
                    }
                    writer.write_scalar(&sv, out)?;
                    out.maybe_flush().map_err(WriteError::Io)?;
                    *emitted += 1;
                    *truthy = Some(is_truthy(&sv));
                }
                Ok(())
            }
            Self::Table {
                inner,
                scalar,
                truthy,
            } => {
                if !batch.is_empty() {
                    if *scalar && let Some(c) = batch.columns.first() {
                        for r in (0..batch.len()).rev() {
                            let p = batch.sel.as_ref().map_or(r, |s| s[r] as usize);
                            let sv = c.slice_row_typed_scalar(p);
                            if !matches!(sv, ScalarValue::Absent) {
                                *truthy = Some(is_truthy(&sv));
                                break;
                            }
                        }
                    } else {
                        *truthy = Some(true);
                    }
                }
                inner.push_batch(batch)
            }
            Self::DisplayTable {
                renderer,
                out,
                emitted,
                truthy,
            } => {
                if !batch.is_empty() {
                    if let Some(ren) = renderer.as_mut() {
                        ren.push_batch(&batch, out).map_err(WriteError::Io)?;
                    }
                    *emitted += batch.len() as u64;
                    *truthy = Some(true);
                }
                Ok(())
            }
            Self::RawTsv {
                out,
                nul_term,
                join,
                emitted,
                truthy,
            } => {
                for r in 0..batch.len() {
                    let p = batch.sel.as_ref().map_or(r, |s| s[r] as usize);
                    for (ci, c) in batch.columns.iter().enumerate() {
                        if ci > 0 {
                            out.write_all(b"\t").map_err(WriteError::Io)?;
                        }
                        let cell = format_raw_tsv_cell(&c.slice_row_typed_scalar(p));
                        if *nul_term && cell.as_bytes().contains(&0) {
                            return Err(WriteError::UnsupportedValue(
                                "value contains NUL under --raw-output0",
                            )
                            .into());
                        }
                        out.write_all(cell.as_bytes()).map_err(WriteError::Io)?;
                    }
                    if *nul_term {
                        out.write_all(&[0]).map_err(WriteError::Io)?;
                    } else if !*join {
                        out.write_all(b"\n").map_err(WriteError::Io)?;
                    }
                    out.maybe_flush().map_err(WriteError::Io)?;
                    *emitted += 1;
                    *truthy = Some(true);
                }
                Ok(())
            }
        }
    }
    fn finish(&mut self) -> Result<(), EngineError> {
        match self {
            Self::Tree { writer, out, .. } => {
                let _ = writer.finish(out)?;
                Ok(out.flush_final().map_err(WriteError::Io)?)
            }
            Self::Table { inner, .. } => {
                inner.finish()?;
                Ok(inner.out_mut().flush_final().map_err(WriteError::Io)?)
            }
            Self::DisplayTable { renderer, out, .. } => {
                if let Some(ren) = renderer.take() {
                    ren.finish(out).map_err(WriteError::Io)?;
                }
                Ok(out.flush_final().map_err(WriteError::Io)?)
            }
            Self::RawTsv { out, .. } => Ok(out.flush_final().map_err(WriteError::Io)?),
        }
    }
}
