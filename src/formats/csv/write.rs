//! Streaming RFC 4180 CSV / TSV columnar batch writer implementing
//! [`crate::model::write::FormatBatchWriter`] directly over [`crate::host::ByteWrite`]
//! (`no_std + alloc`, zero global state).

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use crate::host::ByteWrite;
use crate::model::columnar::{
    LogicalType, ScalarValue, VariantRef, VectorBatch, decode_variant_framed,
};
use crate::model::facts::FactMask;
use crate::model::format::FormatId;
use crate::model::write::{
    FormatBatchWriter, WriteError, WriteOptions, WriteReport, format_date32, format_decimal128,
    format_timestamp64,
};

const FLUSH_THRESHOLD: usize = 4096;

/// Streaming RFC 4180 CSV/TSV [`FormatBatchWriter`].
#[derive(Debug, Clone)]
pub struct CsvBatchWriter {
    format: FormatId,
    delimiter: u8,
    write_header: bool,
    header_written: bool,
    bytes_written: u64,
    buf: Vec<u8>,
    cell: String,
}

impl CsvBatchWriter {
    /// Creates a new [`CsvBatchWriter`] targeting [`FormatId::Csv`] or [`FormatId::Tsv`].
    pub fn new(format: FormatId, opts: WriteOptions) -> Result<Self, WriteError> {
        if !matches!(format, FormatId::Csv | FormatId::Tsv) {
            return Err(WriteError::BadOption(
                "CsvBatchWriter supports only csv or tsv",
            ));
        }
        let delimiter = opts.delimiter.unwrap_or(match format {
            FormatId::Tsv => b'\t',
            _ => b',',
        });
        if matches!(delimiter, b'"' | b'\r' | b'\n') {
            return Err(WriteError::BadOption(
                "CSV delimiter cannot be quote or newline",
            ));
        }
        Ok(Self {
            format,
            delimiter,
            write_header: opts.write_header,
            header_written: false,
            bytes_written: 0,
            buf: Vec::with_capacity(FLUSH_THRESHOLD),
            cell: String::new(),
        })
    }

    fn flush_buf(&mut self, out: &mut dyn ByteWrite) -> Result<(), WriteError> {
        if !self.buf.is_empty() {
            out.write_all(&self.buf)?;
            self.bytes_written += self.buf.len() as u64;
            self.buf.clear();
        }
        Ok(())
    }

    fn push_field(&mut self, raw: &[u8]) {
        if !raw
            .iter()
            .any(|&b| b == self.delimiter || b == b'"' || b == b'\n' || b == b'\r')
        {
            self.buf.extend_from_slice(raw);
            return;
        }
        self.buf.push(b'"');
        for &b in raw {
            if b == b'"' {
                self.buf.push(b'"');
            }
            self.buf.push(b);
        }
        self.buf.push(b'"');
    }

    fn format_scalar_cell(&mut self, val: &ScalarValue) {
        self.cell.clear();
        match val {
            ScalarValue::Null | ScalarValue::Absent => {}
            ScalarValue::Bool(b) => self.cell.push_str(if *b { "true" } else { "false" }),
            ScalarValue::Int32(v) => {
                let _ = write!(self.cell, "{v}");
            }
            ScalarValue::Int64(v) => {
                let _ = write!(self.cell, "{v}");
            }
            ScalarValue::UInt64(v) => {
                let _ = write!(self.cell, "{v}");
            }
            ScalarValue::Int128(v) => {
                let _ = write!(self.cell, "{v}");
            }
            ScalarValue::Float64(f) if f.is_finite() => {
                let _ = write!(self.cell, "{f}");
            }
            ScalarValue::Float64(_) => {}
            ScalarValue::Decimal128 { value, scale, .. } => {
                format_decimal128(*value, *scale, &mut self.cell);
            }
            ScalarValue::Date32(d) => format_date32(*d, &mut self.cell),
            ScalarValue::Timestamp64 { ticks, tz_id, unit } => {
                format_timestamp64(*ticks, *unit, *tz_id, &mut self.cell);
            }
            ScalarValue::Utf8(s) => {
                self.push_field(s.as_bytes());
                return;
            }
            ScalarValue::Binary(b) => {
                for &byte in b {
                    let _ = write!(self.cell, "{byte:02x}");
                }
            }
            other => format_nested_scalar(other, &mut self.cell),
        }
        let bytes = core::mem::take(&mut self.cell);
        self.push_field(bytes.as_bytes());
        self.cell = bytes;
    }
}

impl FormatBatchWriter for CsvBatchWriter {
    #[inline]
    fn format(&self) -> FormatId {
        self.format
    }

    fn begin(
        &mut self,
        column_names: &[&str],
        _schema: &[LogicalType],
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        if self.write_header && !self.header_written && !column_names.is_empty() {
            for (i, name) in column_names.iter().enumerate() {
                if i > 0 {
                    self.buf.push(self.delimiter);
                }
                self.push_field(name.as_bytes());
            }
            self.buf.push(b'\n');
            self.header_written = true;
            self.flush_buf(out)?;
        }
        Ok(())
    }

    fn write_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        let ncols = batch.columns.len();
        for row in 0..batch.len() {
            let phys = batch.sel.as_ref().map_or(row, |s| s[row] as usize);
            for ci in 0..ncols {
                if ci > 0 {
                    self.buf.push(self.delimiter);
                }
                let val = batch.columns[ci].slice_row_typed_scalar(phys);
                self.format_scalar_cell(&val);
            }
            self.buf.push(b'\n');
            if self.buf.len() >= FLUSH_THRESHOLD {
                self.flush_buf(out)?;
            }
        }
        self.flush_buf(out)
    }

    fn finish(&mut self, out: &mut dyn ByteWrite) -> Result<WriteReport, WriteError> {
        self.flush_buf(out)?;
        out.flush()?;
        Ok(WriteReport {
            bytes_written: self.bytes_written,
            dropped_facts: FactMask::NONE,
        })
    }
}

fn format_nested_scalar(val: &ScalarValue, out: &mut String) {
    match val {
        ScalarValue::Null | ScalarValue::Absent => out.push_str("null"),
        ScalarValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        ScalarValue::Int32(v) => {
            let _ = write!(out, "{v}");
        }
        ScalarValue::Int64(v) => {
            let _ = write!(out, "{v}");
        }
        ScalarValue::UInt64(v) => {
            let _ = write!(out, "{v}");
        }
        ScalarValue::Int128(v) => {
            let _ = write!(out, "{v}");
        }
        ScalarValue::Float64(f) => {
            if f.is_finite() {
                let _ = write!(out, "{f}");
            } else {
                out.push_str("null");
            }
        }
        ScalarValue::Decimal128 { value, scale, .. } => format_decimal128(*value, *scale, out),
        ScalarValue::Date32(d) => {
            out.push('"');
            format_date32(*d, out);
            out.push('"');
        }
        ScalarValue::Timestamp64 { ticks, tz_id, unit } => {
            out.push('"');
            format_timestamp64(*ticks, *unit, *tz_id, out);
            out.push('"');
        }
        ScalarValue::Utf8(s) => {
            out.push('"');
            for ch in s.chars() {
                match ch {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if (c as u32) < 0x20 => {
                        let _ = write!(out, "\\u{:04x}", c as u32);
                    }
                    c => out.push(c),
                }
            }
            out.push('"');
        }
        ScalarValue::Binary(b) => {
            out.push('"');
            for &byte in b {
                let _ = write!(out, "{byte:02x}");
            }
            out.push('"');
        }
        ScalarValue::List(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                format_nested_scalar(item, out);
            }
            out.push(']');
        }
        ScalarValue::Struct(fields) => {
            out.push('{');
            for (i, (k, v)) in fields.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                format_nested_scalar(&ScalarValue::Utf8(String::from(k.as_ref())), out);
                out.push(':');
                format_nested_scalar(v, out);
            }
            out.push('}');
        }
        ScalarValue::Variant(raw) => {
            if let Some((meta, val_bytes)) = decode_variant_framed(raw)
                && let Some(vref) = VariantRef::decode(meta, val_bytes)
            {
                format_nested_scalar(&vref.to_scalar(val_bytes, true), out);
            } else {
                out.push_str("null");
            }
        }
    }
}
