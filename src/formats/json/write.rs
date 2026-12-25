//! Streaming JSON / NDJSON / RFC 7464 writers implementing
//! [`crate::model::write::FormatWriter`] and [`crate::model::write::FormatBatchWriter`] directly
//! over [`crate::host::ByteWrite`] (`no_std + alloc`, zero global state).

#![forbid(unsafe_code)]

#[cfg(feature = "__columnar")]
use alloc::string::String;
use alloc::vec::Vec;

use crate::host::ByteWrite;
use crate::model::facts::{FactMask, TreeFacts};
use crate::model::format::{FormatId, RecordFraming};
use crate::model::write::{
    ColorPalette, FormatWriter, JsonSink, WriteError, WriteOptions, WriteReport, present_facts,
    write_tape_json,
};
use crate::model::{NodeKind, TreeTape, node_flags};

pub use crate::model::write::write_json_escaped_str;

#[cfg(feature = "__columnar")]
use crate::model::columnar::{LogicalType, ScalarValue, VectorBatch};
#[cfg(feature = "__columnar")]
use crate::model::write::{C_FIELD, C_OBJ, FormatBatchWriter, write_scalar_json};

fn init_json_opts(
    format: FormatId,
    mut opts: WriteOptions,
) -> Result<(WriteOptions, Option<ColorPalette>), WriteError> {
    if !matches!(
        format,
        FormatId::Json | FormatId::Ndjson | FormatId::Rfc7464
    ) {
        return Err(WriteError::BadOption(
            "JSON writer supports only json, ndjson, or json-seq",
        ));
    }
    if opts.indent > 7 {
        return Err(WriteError::BadOption("indent must be between 0 and 7"));
    }
    if matches!(format, FormatId::Ndjson | FormatId::Rfc7464) {
        if opts.tab {
            return Err(WriteError::BadOption(
                "--tab is not supported with ndjson/json-seq",
            ));
        }
        opts.compact = true;
    }
    if opts.nul_terminated || opts.join_output {
        opts.raw_output = true;
    }
    let palette = opts
        .color
        .then(|| ColorPalette::from_opt(opts.jq_colors.as_deref()));
    Ok((opts, palette))
}

fn write_record_framed(
    fmt: FormatId,
    opts: &WriteOptions,
    sink: &mut JsonSink<'_>,
    body: impl FnOnce(&mut JsonSink<'_>) -> Result<(), WriteError>,
) -> Result<(), WriteError> {
    if fmt == FormatId::Rfc7464 || opts.framing == Some(RecordFraming::RecordSeparator) {
        sink.push_byte(0x1E)?;
    }
    body(sink)?;
    if opts.nul_terminated {
        sink.push_byte(0)?;
    } else if !opts.join_output {
        sink.push_byte(b'\n')?;
    }
    sink.flush_buf()
}

fn write_raw_bytes(
    raw: &[u8],
    opts: &WriteOptions,
    sink: &mut JsonSink<'_>,
) -> Result<(), WriteError> {
    if opts.nul_terminated && raw.contains(&0) {
        return Err(WriteError::UnsupportedValue(
            "cannot write string containing NUL byte with --raw-output0",
        ));
    }
    sink.push_bytes(raw)
}

/// Streaming JSON / NDJSON / RFC 7464 document writer implementing [`FormatWriter`].
#[derive(Debug, Clone)]
pub struct JsonWriter {
    format: FormatId,
    opts: WriteOptions,
    palette: Option<ColorPalette>,
    bytes_written: u64,
}

impl JsonWriter {
    /// Creates a new [`JsonWriter`] targeting `format` (`Json`, `Ndjson`, or `Rfc7464`).
    pub fn new(format: FormatId, opts: WriteOptions) -> Result<Self, WriteError> {
        let (opts, palette) = init_json_opts(format, opts)?;
        Ok(Self {
            format,
            opts,
            palette,
            bytes_written: 0,
        })
    }

    fn emit_doc(
        &mut self,
        out: &mut dyn ByteWrite,
        dropped_facts: FactMask,
        body: impl FnOnce(&WriteOptions, &mut JsonSink<'_>) -> Result<(), WriteError>,
    ) -> Result<WriteReport, WriteError> {
        let mut sink = JsonSink::new(out, &self.opts, self.palette.as_ref(), false);
        write_record_framed(self.format, &self.opts, &mut sink, |s| body(&self.opts, s))?;
        self.bytes_written += sink.written;
        Ok(WriteReport {
            bytes_written: sink.written,
            dropped_facts,
        })
    }
}

impl FormatWriter for JsonWriter {
    #[inline]
    fn format(&self) -> FormatId {
        self.format
    }

    fn write_tree(
        &mut self,
        tape: &TreeTape<'_>,
        facts: Option<&TreeFacts>,
        out: &mut dyn ByteWrite,
    ) -> Result<WriteReport, WriteError> {
        let dropped = present_facts(tape, facts) - self.format.caps().native_facts;
        self.emit_doc(out, dropped, |opts, sink| {
            let mut scratch = Vec::new();
            if opts.raw_output
                && tape
                    .nodes()
                    .first()
                    .is_some_and(|n| n.kind() == Some(NodeKind::String))
            {
                let node = tape.nodes()[0];
                let raw = if (node.flags() & node_flags::NEEDS_DECODE) == 0 {
                    tape.raw_bytes(node).unwrap_or(&[])
                } else {
                    let _ = tape.decode_string(node, &mut scratch);
                    scratch.as_slice()
                };
                write_raw_bytes(raw, opts, sink)
            } else {
                write_tape_json(tape, sink, &mut scratch, false)
            }
        })
    }

    #[cfg(feature = "__columnar")]
    fn write_scalar(
        &mut self,
        value: &ScalarValue,
        out: &mut dyn ByteWrite,
    ) -> Result<WriteReport, WriteError> {
        self.emit_doc(out, FactMask::NONE, |opts, sink| {
            if opts.raw_output
                && let ScalarValue::Utf8(s) = value
            {
                write_raw_bytes(s.as_bytes(), opts, sink)
            } else {
                write_scalar_json(value, 0, sink)
            }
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

/// Streaming columnar JSON / NDJSON / RFC 7464 batch writer implementing [`FormatBatchWriter`].
#[cfg(feature = "__columnar")]
#[derive(Debug, Clone)]
pub struct JsonBatchWriter {
    format: FormatId,
    opts: WriteOptions,
    palette: Option<ColorPalette>,
    col_names: Vec<String>,
    col_order: Vec<usize>,
    bytes_written: u64,
}

#[cfg(feature = "__columnar")]
impl JsonBatchWriter {
    /// Creates a new [`JsonBatchWriter`] targeting `format` (`Json`, `Ndjson`, or `Rfc7464`).
    pub fn new(format: FormatId, opts: WriteOptions) -> Result<Self, WriteError> {
        let (opts, palette) = init_json_opts(format, opts)?;
        Ok(Self {
            format,
            opts,
            palette,
            col_names: Vec::new(),
            col_order: Vec::new(),
            bytes_written: 0,
        })
    }

    fn ensure_cols(&mut self, column_names: &[&str], ncols: usize) {
        if !column_names.is_empty() {
            self.col_names.clear();
            self.col_order.clear();
        }
        if self.col_names.len() < ncols {
            for i in self.col_names.len()..ncols {
                let name = column_names
                    .get(i)
                    .filter(|s| !s.is_empty())
                    .map_or_else(|| alloc::format!("col_{i}"), |&s| String::from(s));
                self.col_names.push(name);
                self.col_order.push(i);
            }
            if self.opts.sort_keys {
                self.col_order.sort_by(|&a, &b| {
                    self.col_names[a]
                        .as_bytes()
                        .cmp(self.col_names[b].as_bytes())
                });
            }
        }
    }
}

#[cfg(feature = "__columnar")]
impl FormatBatchWriter for JsonBatchWriter {
    #[inline]
    fn format(&self) -> FormatId {
        self.format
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
        let mut sink = JsonSink::new(out, &self.opts, self.palette.as_ref(), false);
        let colon = sink.colon();
        for row in 0..batch.len() {
            let phys = batch.sel.as_ref().map_or(row, |s| s[row] as usize);
            write_record_framed(self.format, &self.opts, &mut sink, |sink| {
                if ncols == 0 {
                    return sink.push_colored(C_OBJ, b"{}");
                }
                sink.push_colored(C_OBJ, b"{")?;
                let mut first = true;
                for &ci in &self.col_order {
                    if ci >= ncols {
                        continue;
                    }
                    if !first {
                        sink.push_colored(C_OBJ, b",")?;
                    }
                    first = false;
                    sink.push_indent(1)?;
                    sink.push_json_str(self.col_names[ci].as_bytes(), C_FIELD)?;
                    sink.push_colored(C_OBJ, colon)?;
                    write_scalar_json(&batch.columns[ci].slice_row_typed_scalar(phys), 1, sink)?;
                }
                sink.push_indent(0)?;
                sink.push_colored(C_OBJ, b"}")
            })?;
        }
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
