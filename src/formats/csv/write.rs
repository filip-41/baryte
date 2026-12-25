//! Streaming RFC 4180 CSV / TSV columnar batch writer implementing
//! [`crate::model::write::FormatBatchWriter`] directly over [`crate::host::ByteWrite`]
//! (`no_std + alloc`, zero global state).

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use crate::host::ByteWrite;
use crate::model::columnar::{
    BufferBacking, ColumnData, ColumnVector, DictKeys, LogicalType, ScalarValue, StringView,
    TimeUnit, ValidityBitmap, VectorBatch,
};
use crate::model::facts::FactMask;
use crate::model::format::FormatId;
use crate::model::write::{
    FormatBatchWriter, WriteError, WriteOptions, WriteReport, format_scalar_json,
    write_date32_bytes, write_decimal128_bytes, write_f64_display_bytes, write_i64_bytes,
    write_i128_bytes, write_timestamp64_bytes, write_u64_bytes,
};

const FLUSH_THRESHOLD: usize = 16 * 1024;
const HEX: &[u8; 16] = b"0123456789abcdef";

#[inline]
fn is_plain_delim(d: u8) -> bool {
    !matches!(
        d,
        b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E' | b':' | b'T' | b'Z' | b'a'..=b'z'
    )
}

#[inline]
fn write_hex_bytes(raw: &[u8], out: &mut Vec<u8>) {
    out.reserve(raw.len().saturating_mul(2));
    for &b in raw {
        out.push(HEX[(b >> 4) as usize]);
        out.push(HEX[(b & 0xF) as usize]);
    }
}

#[inline]
fn push_field_to(buf: &mut Vec<u8>, delim: u8, raw: &[u8]) {
    if crate::kern::write::find_csv_special(raw, delim) == raw.len() {
        buf.extend_from_slice(raw);
        return;
    }
    buf.push(b'"');
    let mut pos = 0usize;
    while let Some(rel) = memchr::memchr(b'"', &raw[pos..]) {
        buf.extend_from_slice(&raw[pos..pos + rel + 1]);
        buf.push(b'"');
        pos += rel + 1;
    }
    buf.extend_from_slice(&raw[pos..]);
    buf.push(b'"');
}

#[inline]
fn emit_plain(
    dst: &mut Vec<u8>,
    scratch: &mut Vec<u8>,
    plain: bool,
    delim: u8,
    f: impl FnOnce(&mut Vec<u8>),
) {
    if plain {
        f(dst);
    } else {
        scratch.clear();
        f(scratch);
        push_field_to(dst, delim, scratch);
    }
}

/// Per-column physical reader hoisted once per batch for zero-allocation row dispatch.
enum CsvCol<'a> {
    Null,
    I32(&'a [i32]),
    Date32(&'a [i32]),
    Dec32(&'a [i32], i8),
    I64(&'a [i64]),
    Ts64(&'a [i64], TimeUnit, u16),
    Dec64(&'a [i64], i8),
    U64(&'a [u64]),
    I128(&'a [i128]),
    Dec128(&'a [i128], i8),
    F64(&'a [f64]),
    Bool(&'a [u8]),
    Utf8(&'a [StringView], &'a [BufferBacking<'a>]),
    Binary(&'a [StringView], &'a [BufferBacking<'a>]),
    Dict(
        Vec<(&'a DictKeys, Option<&'a ValidityBitmap>)>,
        Box<CsvCol<'a>>,
    ),
    Const(Vec<u8>),
    Fallback(&'a ColumnVector<'a>),
}

/// Streaming RFC 4180 CSV/TSV [`FormatBatchWriter`].
#[derive(Debug, Clone)]
pub struct CsvBatchWriter {
    format: FormatId,
    delimiter: u8,
    plain_delim: bool,
    write_header: bool,
    header_written: bool,
    bytes_written: u64,
    buf: Vec<u8>,
    cell: String,
    scratch: Vec<u8>,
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
            plain_delim: is_plain_delim(delimiter),
            write_header: opts.write_header,
            header_written: false,
            bytes_written: 0,
            buf: Vec::with_capacity(FLUSH_THRESHOLD),
            cell: String::new(),
            scratch: Vec::new(),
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

    fn format_scalar_into(&mut self, val: &ScalarValue, dst: &mut Vec<u8>) {
        let (p, d) = (self.plain_delim, self.delimiter);
        match val {
            ScalarValue::Null | ScalarValue::Absent => {}
            ScalarValue::Bool(b) => emit_plain(dst, &mut self.scratch, p, d, |o| {
                o.extend_from_slice(if *b { b"true" } else { b"false" });
            }),
            ScalarValue::Int32(v) => emit_plain(dst, &mut self.scratch, p, d, |o| {
                write_i64_bytes(i64::from(*v), o)
            }),
            ScalarValue::Int64(v) => {
                emit_plain(dst, &mut self.scratch, p, d, |o| write_i64_bytes(*v, o))
            }
            ScalarValue::UInt64(v) => {
                emit_plain(dst, &mut self.scratch, p, d, |o| write_u64_bytes(*v, o))
            }
            ScalarValue::Int128(v) => {
                emit_plain(dst, &mut self.scratch, p, d, |o| write_i128_bytes(*v, o))
            }
            ScalarValue::Float64(f) if f.is_finite() => {
                emit_plain(dst, &mut self.scratch, p, d, |o| {
                    write_f64_display_bytes(*f, o)
                })
            }
            ScalarValue::Float64(_) => {}
            ScalarValue::Decimal128 { value, scale, .. } => {
                emit_plain(dst, &mut self.scratch, p, d, |o| {
                    write_decimal128_bytes(*value, *scale, o)
                })
            }
            ScalarValue::Date32(v) => {
                emit_plain(dst, &mut self.scratch, p, d, |o| write_date32_bytes(*v, o))
            }
            ScalarValue::Timestamp64 { ticks, tz_id, unit } => {
                emit_plain(dst, &mut self.scratch, p, d, |o| {
                    write_timestamp64_bytes(*ticks, *unit, *tz_id, o)
                })
            }
            ScalarValue::Utf8(s) => push_field_to(dst, d, s.as_bytes()),
            ScalarValue::Binary(raw) => {
                emit_plain(dst, &mut self.scratch, p, d, |o| write_hex_bytes(raw, o))
            }
            other => {
                self.cell.clear();
                format_scalar_json(other, &mut self.cell);
                push_field_to(dst, d, self.cell.as_bytes());
            }
        }
    }

    fn prepare_col<'a>(&mut self, mut col: &'a ColumnVector<'a>) -> CsvCol<'a> {
        let mut dict_layers = Vec::new();
        while let ColumnData::Dictionary { keys, values } = &col.data {
            dict_layers.push((keys, values.validity()));
            col = values;
        }
        let leaf = match &col.data {
            ColumnData::FlatI32(v) => match col.logical_type {
                LogicalType::Date32 => CsvCol::Date32(v),
                LogicalType::Decimal { scale, .. } => CsvCol::Dec32(v, scale),
                _ => CsvCol::I32(v),
            },
            ColumnData::FlatI64(v) => match col.logical_type {
                LogicalType::Timestamp64 { unit, tz_id } => CsvCol::Ts64(v, unit, tz_id),
                LogicalType::Decimal { scale, .. } => CsvCol::Dec64(v, scale),
                _ => CsvCol::I64(v),
            },
            ColumnData::FlatU64(v) => CsvCol::U64(v),
            ColumnData::FlatI128(v) => match col.logical_type {
                LogicalType::Decimal { scale, .. } => CsvCol::Dec128(v, scale),
                _ => CsvCol::I128(v),
            },
            ColumnData::FlatF64(v) => CsvCol::F64(v),
            ColumnData::FlatBool(v) => CsvCol::Bool(v),
            ColumnData::StringView { views, buffers } => {
                if matches!(col.logical_type, LogicalType::Binary) {
                    CsvCol::Binary(views, buffers.as_slice())
                } else {
                    CsvCol::Utf8(views, buffers.as_slice())
                }
            }
            ColumnData::Constant { value, .. } if value.is_null_or_absent() => CsvCol::Null,
            ColumnData::Constant { value, .. } => {
                let mut pre = Vec::new();
                self.format_scalar_into(value, &mut pre);
                CsvCol::Const(pre)
            }
            _ => CsvCol::Fallback(col),
        };
        if dict_layers.is_empty() {
            leaf
        } else {
            CsvCol::Dict(dict_layers, Box::new(leaf))
        }
    }

    #[inline]
    fn write_cell(&mut self, mut col: &CsvCol<'_>, mut phys: usize) {
        if let CsvCol::Dict(layers, inner) = col {
            for &(keys, inner_val) in layers {
                phys = keys.get(phys);
                if inner_val.is_some_and(|bm| !bm.is_valid(phys)) {
                    return;
                }
            }
            col = inner;
        }
        let (p, d) = (self.plain_delim, self.delimiter);
        match col {
            CsvCol::Null | CsvCol::Dict(..) => {}
            CsvCol::I32(v) => emit_plain(&mut self.buf, &mut self.scratch, p, d, |o| {
                write_i64_bytes(i64::from(v[phys]), o)
            }),
            CsvCol::Date32(v) => emit_plain(&mut self.buf, &mut self.scratch, p, d, |o| {
                write_date32_bytes(v[phys], o)
            }),
            CsvCol::Dec32(v, sc) => emit_plain(&mut self.buf, &mut self.scratch, p, d, |o| {
                write_decimal128_bytes(i128::from(v[phys]), *sc, o)
            }),
            CsvCol::I64(v) => emit_plain(&mut self.buf, &mut self.scratch, p, d, |o| {
                write_i64_bytes(v[phys], o)
            }),
            CsvCol::Ts64(v, u, tz) => emit_plain(&mut self.buf, &mut self.scratch, p, d, |o| {
                write_timestamp64_bytes(v[phys], *u, *tz, o)
            }),
            CsvCol::Dec64(v, sc) => emit_plain(&mut self.buf, &mut self.scratch, p, d, |o| {
                write_decimal128_bytes(i128::from(v[phys]), *sc, o)
            }),
            CsvCol::U64(v) => emit_plain(&mut self.buf, &mut self.scratch, p, d, |o| {
                write_u64_bytes(v[phys], o)
            }),
            CsvCol::I128(v) => emit_plain(&mut self.buf, &mut self.scratch, p, d, |o| {
                write_i128_bytes(v[phys], o)
            }),
            CsvCol::Dec128(v, sc) => emit_plain(&mut self.buf, &mut self.scratch, p, d, |o| {
                write_decimal128_bytes(v[phys], *sc, o)
            }),
            CsvCol::F64(v) if v[phys].is_finite() => {
                emit_plain(&mut self.buf, &mut self.scratch, p, d, |o| {
                    write_f64_display_bytes(v[phys], o)
                })
            }
            CsvCol::F64(_) => {}
            CsvCol::Bool(v) => emit_plain(&mut self.buf, &mut self.scratch, p, d, |o| {
                o.extend_from_slice(if v[phys] != 0 { b"true" } else { b"false" });
            }),
            CsvCol::Utf8(views, bufs) => {
                push_field_to(&mut self.buf, d, views[phys].as_bytes(bufs))
            }
            CsvCol::Binary(views, bufs) => {
                let raw = views[phys].as_bytes(bufs);
                emit_plain(&mut self.buf, &mut self.scratch, p, d, |o| {
                    write_hex_bytes(raw, o)
                });
            }
            CsvCol::Const(pre) => self.buf.extend_from_slice(pre),
            CsvCol::Fallback(c) => {
                let val = c.slice_row_typed_scalar(phys);
                let mut tmp = core::mem::take(&mut self.buf);
                self.format_scalar_into(&val, &mut tmp);
                self.buf = tmp;
            }
        }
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
                push_field_to(&mut self.buf, self.delimiter, name.as_bytes());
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
        let cols: Vec<(Option<&ValidityBitmap>, CsvCol<'_>)> = batch
            .columns
            .iter()
            .map(|c| (c.validity(), self.prepare_col(c)))
            .collect();
        let sel = batch.sel.as_deref();
        for row in 0..batch.len() {
            let phys = sel.map_or(row, |s| s[row] as usize);
            for (ci, (val_bm, col)) in cols.iter().enumerate() {
                if ci > 0 {
                    self.buf.push(self.delimiter);
                }
                if val_bm.is_none_or(|bm| bm.is_valid(phys)) {
                    self.write_cell(col, phys);
                }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::columnar::{
        BufferBackingList, ValidityBitmap, VariantColumn, VariantSubtreeEncoder,
    };
    use alloc::sync::Arc;
    use alloc::vec;

    #[test]
    fn csv_batch_writer_all_types_nulls_custom_delim_and_nested_variant() {
        let mut enc = VariantSubtreeEncoder::with_seed(11);
        enc.reset(false);
        assert!(enc.open_container(true));
        enc.push_key(b"n");
        assert!(enc.open_container(true));
        enc.push_key(b"k");
        enc.push_i64(1);
        assert!(!enc.close_container());
        enc.push_key(b"arr");
        assert!(enc.open_container(false));
        enc.push_i64(1);
        enc.push_i64(2);
        assert!(!enc.close_container());
        assert!(enc.close_container());
        let (mut meta, mut val) = (Vec::new(), Vec::new());
        assert!(enc.finish_into(&mut meta, &mut val));
        let mut vbufs = BufferBackingList::new();
        let _ = vbufs.push(BufferBacking::from_vec(val.clone()));
        let vc = VariantColumn::from_parts(
            meta,
            vec![
                StringView::try_from_slice(&val, 0, 0).unwrap(),
                VariantColumn::null_view(),
            ],
            vbufs,
        );

        let (s0, s1) = (
            b"clean_0123456789abcdef_long_value",
            b"has,comma and \"quote\"\nline2",
        );
        let mut sbuf = Vec::from(s0.as_slice());
        sbuf.extend_from_slice(s1);
        let mut sbufs = BufferBackingList::new();
        let _ = sbufs.push(BufferBacking::from_vec(sbuf));
        let dict_vals = Arc::new(ColumnVector::new(
            LogicalType::Utf8,
            ColumnData::StringView {
                views: vec![
                    StringView::new_inline(b"NY"),
                    StringView::new_inline(b"A,B"),
                ],
                buffers: BufferBackingList::Empty,
            },
        ));
        let mut null_bm = ValidityBitmap::all_valid(2);
        null_bm.set_null(1);

        let batch = VectorBatch {
            columns: vec![
                ColumnVector::with_validity(
                    LogicalType::Int64,
                    ColumnData::FlatI64(vec![-42, 99]),
                    Some(null_bm),
                ),
                ColumnVector::new(LogicalType::UInt64, ColumnData::FlatU64(vec![7, u64::MAX])),
                ColumnVector::new(
                    LogicalType::Float64,
                    ColumnData::FlatF64(vec![19.99, f64::NAN]),
                ),
                ColumnVector::new(LogicalType::Bool, ColumnData::FlatBool(vec![1, 0])),
                ColumnVector::new(LogicalType::Date32, ColumnData::FlatI32(vec![0, 19_723])),
                ColumnVector::new(
                    LogicalType::Timestamp64 {
                        unit: TimeUnit::Millisecond,
                        tz_id: 1,
                    },
                    ColumnData::FlatI64(vec![1_005, 0]),
                ),
                ColumnVector::new(
                    LogicalType::Decimal {
                        precision: 10,
                        scale: 2,
                    },
                    ColumnData::FlatI64(vec![-12345, 5]),
                ),
                ColumnVector::new(
                    LogicalType::Utf8,
                    ColumnData::StringView {
                        views: vec![
                            StringView::try_from_slice(s0, 0, 0).unwrap(),
                            StringView::try_from_slice(s1, 0, s0.len() as u32).unwrap(),
                        ],
                        buffers: sbufs,
                    },
                ),
                ColumnVector::new(
                    LogicalType::Dict {
                        key_bits: 16,
                        value_type: Box::new(LogicalType::Utf8),
                    },
                    ColumnData::Dictionary {
                        keys: DictKeys::U16(vec![0, 1]),
                        values: dict_vals,
                    },
                ),
                ColumnVector::new(LogicalType::Variant, ColumnData::Variant(Box::new(vc))),
                ColumnVector::new(
                    LogicalType::Utf8,
                    ColumnData::Constant {
                        value: ScalarValue::Utf8(String::from("k,v")),
                        len: 2,
                    },
                ),
            ],
            sel: None,
            raw_len: 2,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };

        let mut out = Vec::new();
        let mut w = CsvBatchWriter::new(FormatId::Csv, WriteOptions::default()).unwrap();
        w.begin(
            &["i", "u", "f", "b", "d", "ts", "dec", "s", "dict", "v", "c"],
            &[],
            &mut out,
        )
        .unwrap();
        w.write_batch(&batch, &mut out).unwrap();
        w.finish(&mut out).unwrap();
        assert_eq!(
            core::str::from_utf8(&out).unwrap(),
            concat!(
                "i,u,f,b,d,ts,dec,s,dict,v,c\n",
                "-42,7,19.99,true,1970-01-01,1970-01-01T00:00:01.005Z,-123.45,clean_0123456789abcdef_long_value,NY,\"{\"\"arr\"\":[1,2],\"\"n\"\":{\"\"k\"\":1}}\",\"k,v\"\n",
                ",18446744073709551615,,false,2024-01-01,1970-01-01T00:00:00Z,0.05,\"has,comma and \"\"quote\"\"\nline2\",\"A,B\",,\"k,v\"\n",
            )
        );

        let mut out2 = Vec::new();
        let mut w2 = CsvBatchWriter::new(
            FormatId::Csv,
            WriteOptions {
                delimiter: Some(b'-'),
                write_header: false,
                ..WriteOptions::default()
            },
        )
        .unwrap();
        let tiny = VectorBatch {
            columns: vec![
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![-5])),
                ColumnVector::new(LogicalType::Date32, ColumnData::FlatI32(vec![0])),
            ],
            sel: None,
            raw_len: 1,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        w2.write_batch(&tiny, &mut out2).unwrap();
        w2.finish(&mut out2).unwrap();
        assert_eq!(
            core::str::from_utf8(&out2).unwrap(),
            "\"-5\"-\"1970-01-01\"\n"
        );
    }
}
