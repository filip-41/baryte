//! Streaming JSON / NDJSON / RFC 7464 writers implementing
//! [`crate::model::write::FormatWriter`] and [`crate::model::write::FormatBatchWriter`] directly
//! over [`crate::host::ByteWrite`] (`no_std + alloc`, zero global state).

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use crate::host::ByteWrite;
use crate::model::facts::{FactMask, TreeFacts};
use crate::model::format::{FormatId, RecordFraming};
use crate::model::write::{
    ColorPalette, FormatWriter, JsonSink, WriteError, WriteOptions, WriteReport,
    present_facts_fast, write_tape_json,
};
use crate::model::{NodeKind, TreeTape, node_flags};

pub use crate::model::write::write_json_escaped_str;

#[cfg(feature = "__columnar")]
use crate::model::columnar::{LogicalType, ScalarValue, VectorBatch};
#[cfg(feature = "__columnar")]
use crate::model::write::{
    C_FIELD, C_OBJ, FormatBatchWriter, write_col_row_json, write_scalar_json,
};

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

#[derive(Debug, Clone, Default)]
struct JsonWriterScratch {
    buf: Vec<u8>,
    tmp: String,
    scratch: Vec<u8>,
}

/// Streaming JSON / NDJSON / RFC 7464 document writer implementing [`FormatWriter`].
#[derive(Debug, Clone)]
pub struct JsonWriter {
    format: FormatId,
    opts: WriteOptions,
    palette: Option<ColorPalette>,
    bytes_written: u64,
    scratch: Option<Box<JsonWriterScratch>>,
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
            scratch: None,
        })
    }

    fn emit_doc(
        &mut self,
        out: &mut dyn ByteWrite,
        dropped_facts: FactMask,
        body: impl FnOnce(&WriteOptions, &mut JsonSink<'_>, &mut Vec<u8>) -> Result<(), WriteError>,
    ) -> Result<WriteReport, WriteError> {
        let sc = self
            .scratch
            .get_or_insert_with(|| Box::new(JsonWriterScratch::default()));
        let buf = core::mem::take(&mut sc.buf);
        let tmp = core::mem::take(&mut sc.tmp);
        let mut sink =
            JsonSink::with_buffers(out, &self.opts, self.palette.as_ref(), false, buf, tmp);
        let res = write_record_framed(self.format, &self.opts, &mut sink, |s| {
            body(&self.opts, s, &mut sc.scratch)
        });
        let written = sink.written;
        (sc.buf, sc.tmp) = sink.into_buffers();
        res?;
        self.bytes_written += written;
        Ok(WriteReport {
            bytes_written: written,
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
        let dropped = present_facts_fast(tape, facts) - self.format.caps().native_facts;
        self.emit_doc(out, dropped, |opts, sink, scratch| {
            scratch.clear();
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
                    let _ = tape.decode_string(node, scratch);
                    scratch.as_slice()
                };
                write_raw_bytes(raw, opts, sink)
            } else {
                write_tape_json(tape, sink, scratch, false)
            }
        })
    }

    #[cfg(feature = "__columnar")]
    fn write_scalar(
        &mut self,
        value: &ScalarValue,
        out: &mut dyn ByteWrite,
    ) -> Result<WriteReport, WriteError> {
        self.emit_doc(out, FactMask::NONE, |opts, sink, _| {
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
    col_prefixes: Vec<Vec<u8>>,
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
            col_prefixes: Vec::new(),
            bytes_written: 0,
        })
    }

    fn ensure_cols(&mut self, column_names: &[&str], ncols: usize) {
        let mut rebuilt = false;
        if !column_names.is_empty() {
            self.col_names.clear();
            self.col_order.clear();
            rebuilt = true;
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
            rebuilt = true;
        }
        if rebuilt {
            self.col_prefixes.clear();
            self.col_prefixes.reserve(self.col_order.len());
            for (pos, &ci) in self.col_order.iter().enumerate() {
                let mut bytes = Vec::new();
                {
                    let mut tmp =
                        JsonSink::new(&mut bytes, &self.opts, self.palette.as_ref(), false);
                    let colon = tmp.colon();
                    let _ = tmp.push_colored(C_OBJ, if pos == 0 { b"{" } else { b"," });
                    let _ = tmp.push_indent(1);
                    let _ = tmp.push_json_str(self.col_names[ci].as_bytes(), C_FIELD);
                    let _ = tmp.push_colored(C_OBJ, colon);
                    let _ = tmp.flush_buf();
                }
                self.col_prefixes.push(bytes);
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
        let rs = self.format == FormatId::Rfc7464
            || self.opts.framing == Some(RecordFraming::RecordSeparator);
        let sel = batch.sel.as_deref();
        for row in 0..batch.len() {
            let phys = sel.map_or(row, |s| s[row] as usize);
            if rs {
                sink.push_byte(0x1E)?;
            }
            if ncols == 0 {
                sink.push_colored(C_OBJ, b"{}")?;
            } else if self.col_order.len() == ncols {
                for (pos, &ci) in self.col_order.iter().enumerate() {
                    sink.push_bytes(&self.col_prefixes[pos])?;
                    write_col_row_json(&batch.columns[ci], phys, 1, &mut sink)?;
                }
                sink.push_indent(0)?;
                sink.push_colored(C_OBJ, b"}")?;
            } else {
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
                    write_col_row_json(&batch.columns[ci], phys, 1, &mut sink)?;
                }
                sink.push_indent(0)?;
                sink.push_colored(C_OBJ, b"}")?;
            }
            if self.opts.nul_terminated {
                sink.push_byte(0)?;
            } else if !self.opts.join_output {
                sink.push_byte(b'\n')?;
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn write_compact(src: &[u8], sort_keys: bool) -> String {
        let tape = crate::formats::json::build(src).unwrap();
        let mut out = Vec::new();
        let mut w = JsonWriter::new(
            FormatId::Json,
            WriteOptions {
                compact: true,
                sort_keys,
                ..WriteOptions::default()
            },
        )
        .unwrap();
        w.write_tree(&tape, None, &mut out).unwrap();
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn wide_object_unique_duplicate_and_sorted_key_parity() {
        // 1,000-key unique object preserves exact key order.
        let mut s = String::from("{");
        for i in 0..1000usize {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&alloc::format!("\"k{i:04}\":{i}"));
        }
        s.push('}');
        let got = write_compact(s.as_bytes(), false);
        assert_eq!(got, alloc::format!("{s}\n"));

        // Wide object with duplicate keys (first-key order, last-value wins) + escaped duplicate.
        let mut dup = String::from(r#"{"\u0061":1,"b":2,"a":3"#);
        for i in 0..32usize {
            dup.push_str(&alloc::format!(",\"k{i:02}\":{i}"));
        }
        dup.push_str(r#","k05":555,"k30":3030}"#);
        let got_dup = write_compact(dup.as_bytes(), false);
        assert!(got_dup.starts_with(r#"{"a":3,"b":2,"k00":0,"#));
        assert!(got_dup.contains(r#""k05":555"#));
        assert!(got_dup.contains(r#""k30":3030,"k31":31}"#));
        assert!(!got_dup.contains(r#""k05":5,"#));

        // Sorted keys with duplicates.
        let got_sorted = write_compact(br#"{"z":1,"a":2,"m":3,"a":4}"#, true);
        assert_eq!(got_sorted, "{\"a\":4,\"m\":3,\"z\":1}\n");
    }
}
