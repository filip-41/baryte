//! Streaming `O(batch)` RAM Apache Arrow IPC File & Stream writer implementing
//! [`crate::model::write::FormatBatchWriter`] (`#![forbid(unsafe_code)]`, `no_std + alloc`).

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

use crate::host::ByteWrite;
use crate::model::columnar::{
    BufferBacking, ColumnData, ColumnVector, LogicalType, ScalarValue, StringView, VectorBatch,
};
use crate::model::facts::FactMask;
use crate::model::format::FormatId;
use crate::model::write::{FormatBatchWriter, WriteError, WriteOptions, WriteReport};

use super::compress::encode_compressed_buffer;
use super::flatbuf::FbBuilder;
use super::schema::{IpcBlock, encode_batch_message, encode_footer, encode_schema_message};
use super::{
    ARROW_MAGIC, ArrowCompression, ArrowDictEncoding, ArrowError, ArrowField, ArrowFormat,
    ArrowSchema, ArrowType, IPC_CONTINUATION,
};

const ZERO_PAD_64: [u8; 64] = [0u8; 64];

/// Options controlling Arrow IPC batch serialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArrowWriteOptions {
    /// Output framing: Arrow IPC [`ArrowFormat::File`] (default) or [`ArrowFormat::Stream`].
    pub format: ArrowFormat,
    /// Optional RecordBatch body compression (`None`, `Lz4Frame`, or `Zstd`).
    pub compression: ArrowCompression,
    /// Buffer alignment in bytes (`8` or `64`; default `8`).
    pub alignment: usize,
    /// Emit `Utf8View`/`BinaryView` (`true`, default) or classic `Utf8`/`Binary` with `i32` offsets.
    pub use_string_view: bool,
}

impl Default for ArrowWriteOptions {
    #[inline]
    fn default() -> Self {
        Self {
            format: ArrowFormat::File,
            compression: ArrowCompression::None,
            alignment: 8,
            use_string_view: true,
        }
    }
}

#[derive(Default)]
struct BatchBufs {
    nodes: Vec<u8>,
    bufs: Vec<Vec<u8>>,
    var: Vec<i64>,
}

/// Streaming `O(batch)` RAM Arrow IPC [`FormatBatchWriter`] supporting File & Stream framing,
/// `LZ4_FRAME`/`ZSTD` compression, and automatic DictionaryBatch emission (`isDelta` when growing).
pub struct ArrowBatchWriter {
    opts: ArrowWriteOptions,
    schema: Option<ArrowSchema>,
    features: Vec<i64>,
    pos: u64,
    fb: FbBuilder,
    dict_blocks: Vec<IpcBlock>,
    record_blocks: Vec<IpcBlock>,
    sent_dict_lens: BTreeMap<i64, usize>,
    finished: bool,
}

impl ArrowBatchWriter {
    /// Creates a new [`ArrowBatchWriter`] with explicit [`ArrowWriteOptions`].
    #[must_use]
    pub fn new(mut opts: ArrowWriteOptions) -> Self {
        opts.alignment = if opts.alignment >= 64 { 64 } else { 8 };
        Self {
            opts,
            schema: None,
            features: Vec::new(),
            pos: 0,
            fb: FbBuilder::new(),
            dict_blocks: Vec::new(),
            record_blocks: Vec::new(),
            sent_dict_lens: BTreeMap::new(),
            finished: false,
        }
    }

    /// Creates an [`ArrowBatchWriter`] from generic [`WriteOptions`].
    pub fn from_write_options(_opts: WriteOptions) -> Result<Self, WriteError> {
        Ok(Self::new(ArrowWriteOptions::default()))
    }

    /// Begins an Arrow IPC stream with an explicit [`ArrowSchema`].
    pub fn begin_arrow_schema(
        &mut self,
        schema: ArrowSchema,
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        self.features.clear();
        if self.opts.compression != ArrowCompression::None {
            self.features.push(2);
        }
        if schema.fields.iter().any(|f| f.dictionary.is_some()) {
            self.features.push(1);
        }
        if self.opts.format == ArrowFormat::File {
            out.write_all(b"ARROW1\0\0")?;
            self.pos += 8;
        }
        let fb = encode_schema_message(&mut self.fb, &schema, &self.features);
        write_meta(out, fb, self.opts.alignment, &mut self.pos)?;
        self.schema = Some(schema);
        Ok(())
    }

    fn emit_msg(
        &mut self,
        dict: Option<(i64, bool)>,
        rows: usize,
        mut bb: BatchBufs,
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        let (mut body, mut braw, mut cbuf) = (0usize, Vec::new(), Vec::new());
        for b in &mut bb.bufs {
            if self.opts.compression != ArrowCompression::None && !b.is_empty() {
                encode_compressed_buffer(self.opts.compression, b, &mut cbuf)
                    .map_err(err_to_write)?;
                core::mem::swap(b, &mut cbuf);
            }
            braw.extend_from_slice(&(body as i64).to_le_bytes());
            braw.extend_from_slice(&(b.len() as i64).to_le_bytes());
            body += b.len() + pad_len(b.len(), self.opts.alignment);
        }
        let blk_off = self.pos as i64;
        let fb = encode_batch_message(
            &mut self.fb,
            dict,
            rows as i64,
            &bb.nodes,
            &braw,
            self.opts.compression,
            &bb.var,
            body as i64,
        );
        let mlen = write_meta(out, fb, self.opts.alignment, &mut self.pos)?;
        for b in &bb.bufs {
            if !b.is_empty() {
                out.write_all(b)?;
                self.pos += b.len() as u64;
            }
            let pad = pad_len(b.len(), self.opts.alignment);
            if pad > 0 {
                out.write_all(&ZERO_PAD_64[..pad])?;
                self.pos += pad as u64;
            }
        }
        if self.opts.format == ArrowFormat::File {
            let blk = IpcBlock(blk_off, mlen as i32, body as i64);
            if dict.is_some() {
                self.dict_blocks.push(blk);
            } else {
                self.record_blocks.push(blk);
            }
        }
        Ok(())
    }

    fn emit_dicts(
        &mut self,
        sch: &ArrowSchema,
        cols: &[ColumnVector<'_>],
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        for (field, col) in sch.fields.iter().zip(cols) {
            let (Some(de), ColumnData::Dictionary { values, .. }) = (&field.dictionary, &col.data)
            else {
                continue;
            };
            let (new_len, prev) = (values.len(), self.sent_dict_lens.get(&de.id).copied());
            if prev == Some(new_len) {
                continue;
            }
            let mut d = (**values).clone();
            let is_delta = prev.is_some_and(|p| p > 0 && p < new_len);
            if is_delta {
                d.compact_by_sel(&(prev.unwrap() as u32..new_len as u32).collect::<Vec<_>>());
            }
            self.sent_dict_lens.insert(de.id, new_len);
            let mut bb = BatchBufs::default();
            collect_col(field, &d, false, &mut bb).map_err(err_to_write)?;
            self.emit_msg(Some((de.id, is_delta)), d.len(), bb, out)?;
        }
        Ok(())
    }
}

fn write_buf(
    n: &[&str],
    s: &[LogicalType],
    bs: &[VectorBatch<'_>],
    o: ArrowWriteOptions,
) -> Result<Vec<u8>, WriteError> {
    let (mut w, mut out) = (ArrowBatchWriter::new(o), Vec::new());
    w.begin(n, s, &mut out)?;
    for b in bs {
        w.write_batch(b, &mut out)?;
    }
    w.finish(&mut out)?;
    Ok(out)
}

/// Convenience helper serializing batches into an Arrow IPC File byte buffer.
pub fn write_arrow_file(
    n: &[&str],
    s: &[LogicalType],
    bs: &[VectorBatch<'_>],
    o: ArrowWriteOptions,
) -> Result<Vec<u8>, WriteError> {
    write_buf(
        n,
        s,
        bs,
        ArrowWriteOptions {
            format: ArrowFormat::File,
            ..o
        },
    )
}

/// Convenience helper serializing batches into an Arrow IPC Stream byte buffer.
pub fn write_arrow_stream(
    n: &[&str],
    s: &[LogicalType],
    bs: &[VectorBatch<'_>],
    o: ArrowWriteOptions,
) -> Result<Vec<u8>, WriteError> {
    write_buf(
        n,
        s,
        bs,
        ArrowWriteOptions {
            format: ArrowFormat::Stream,
            ..o
        },
    )
}

impl FormatBatchWriter for ArrowBatchWriter {
    #[inline]
    fn format(&self) -> FormatId {
        FormatId::ArrowIpc
    }

    fn begin(
        &mut self,
        names: &[&str],
        schema: &[LogicalType],
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        if names.len() != schema.len() {
            return Err(WriteError::BadOption("column_names mismatch"));
        }
        let mut did = 0i64;
        let fields = names
            .iter()
            .zip(schema)
            .map(|(&n, t)| to_field(n, t, self.opts.use_string_view, &mut did))
            .collect();
        self.begin_arrow_schema(
            ArrowSchema {
                fields,
                big_endian: false,
            },
            out,
        )
    }

    fn write_batch(
        &mut self,
        batch: &VectorBatch<'_>,
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        let Some(sch) = self.schema.clone() else {
            return Err(WriteError::BadOption("begin first"));
        };
        if batch.columns.len() != sch.fields.len() {
            return Err(WriteError::BadOption("col count"));
        }
        let compacted;
        let active = if batch.sel.is_some() {
            let mut c = batch.clone();
            c.compact();
            compacted = c;
            &compacted
        } else {
            batch
        };
        self.emit_dicts(&sch, &active.columns, out)?;
        let mut bb = BatchBufs::default();
        for (f, c) in sch.fields.iter().zip(&active.columns) {
            collect_col(f, c, true, &mut bb).map_err(err_to_write)?;
        }
        self.emit_msg(None, active.raw_len, bb, out)
    }

    fn finish(&mut self, out: &mut dyn ByteWrite) -> Result<WriteReport, WriteError> {
        if !self.finished {
            self.finished = true;
            out.write_all(&[0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0])?;
            self.pos += 8;
            if self.opts.format == ArrowFormat::File
                && let Some(sch) = &self.schema
            {
                let ftr = encode_footer(
                    &mut self.fb,
                    sch,
                    &self.features,
                    &self.dict_blocks,
                    &self.record_blocks,
                );
                out.write_all(ftr)?;
                out.write_all(&(ftr.len() as i32).to_le_bytes())?;
                out.write_all(ARROW_MAGIC)?;
                self.pos += (ftr.len() + 10) as u64;
            }
            out.flush()?;
        }
        Ok(WriteReport {
            bytes_written: self.pos,
            dropped_facts: FactMask::NONE,
        })
    }
}

fn to_field(name: &str, ty: &LogicalType, view: bool, did: &mut i64) -> ArrowField {
    if let LogicalType::Dict {
        key_bits,
        value_type,
    } = ty
    {
        let id = *did;
        *did += 1;
        let inner = to_field(name, value_type, view, did);
        let d = ArrowDictEncoding {
            id,
            index_bit_width: if *key_bits <= 16 { 16 } else { 32 },
            index_signed: true,
            is_ordered: false,
        };
        return ArrowField {
            name: String::from(name),
            data_type: inner.data_type,
            nullable: true,
            dictionary: Some(d),
        };
    }
    let data_type = match ty {
        LogicalType::Null => ArrowType::Null,
        LogicalType::Bool => ArrowType::Bool,
        LogicalType::Int32 => ArrowType::Int32,
        LogicalType::Int64 => ArrowType::Int64,
        LogicalType::UInt64 => ArrowType::UInt64,
        LogicalType::Float64 => ArrowType::Float64,
        LogicalType::Date32 => ArrowType::Date32,
        LogicalType::Timestamp64 { unit, tz_id } => ArrowType::Timestamp {
            unit: *unit,
            timezone: (*tz_id != 0).then(|| String::from("UTC")),
        },
        LogicalType::Decimal { precision, scale } => ArrowType::Decimal128 {
            precision: *precision,
            scale: *scale,
        },
        LogicalType::Utf8 => {
            if view {
                ArrowType::Utf8View
            } else {
                ArrowType::Utf8
            }
        }
        LogicalType::Binary | LogicalType::Variant => {
            if view {
                ArrowType::BinaryView
            } else {
                ArrowType::Binary
            }
        }
        LogicalType::List(el) => ArrowType::List(Box::new(to_field("item", el, view, did))),
        LogicalType::Struct(fs) => {
            ArrowType::Struct(fs.iter().map(|(n, t)| to_field(n, t, view, did)).collect())
        }
        LogicalType::Dict { .. } => unreachable!(),
    };
    ArrowField {
        name: String::from(name),
        data_type,
        nullable: true,
        dictionary: None,
    }
}

#[inline]
fn pad_len(len: usize, align: usize) -> usize {
    len.wrapping_neg() & (align - 1)
}

fn write_meta(
    out: &mut dyn ByteWrite,
    fb: &[u8],
    align: usize,
    pos: &mut u64,
) -> Result<usize, WriteError> {
    let pad = pad_len(8 + fb.len(), align);
    out.write_all(&IPC_CONTINUATION.to_le_bytes())?;
    out.write_all(&((fb.len() + pad) as i32).to_le_bytes())?;
    out.write_all(fb)?;
    if pad > 0 {
        out.write_all(&ZERO_PAD_64[..pad])?;
    }
    let w = 8 + fb.len() + pad;
    *pos += w as u64;
    Ok(w)
}

fn push_node(nodes: &mut Vec<u8>, len: usize, nulls: usize) {
    nodes.extend_from_slice(&(len as i64).to_le_bytes());
    nodes.extend_from_slice(&(nulls as i64).to_le_bytes());
}

fn encode_validity(col: &ColumnVector<'_>) -> (usize, Vec<u8>) {
    let rows = col.len();
    if col.is_fast_all_valid() || rows == 0 {
        return (0, Vec::new());
    }
    let (mut nulls, mut bytes) = (0usize, alloc::vec![0u8; rows.div_ceil(8)]);
    for i in 0..rows {
        if col.is_valid(i) {
            bytes[i >> 3] |= 1u8 << (i & 7);
        } else {
            nulls += 1;
        }
    }
    if nulls == 0 {
        (0, Vec::new())
    } else {
        (nulls, bytes)
    }
}

fn write_fixed(ty: &ArrowType, sv: ScalarValue, out: &mut Vec<u8>) {
    let w = match ty {
        ArrowType::Int8 | ArrowType::UInt8 => 1,
        ArrowType::Int16 | ArrowType::UInt16 => 2,
        ArrowType::Int32 | ArrowType::UInt32 | ArrowType::Float32 | ArrowType::Date32 => 4,
        ArrowType::Decimal128 { .. } => 16,
        _ => 8,
    };
    let bits: u128 = match (ty, sv) {
        (_, ScalarValue::Int32(x) | ScalarValue::Date32(x)) => (x as i64) as u128,
        (_, ScalarValue::Int64(x) | ScalarValue::Timestamp64 { ticks: x, .. }) => x as u128,
        (_, ScalarValue::UInt64(x)) => u128::from(x),
        (ArrowType::Float32, ScalarValue::Float64(x)) => u128::from((x as f32).to_bits()),
        (ArrowType::Float64, ScalarValue::Float64(x)) => u128::from(x.to_bits()),
        (_, ScalarValue::Decimal128 { value: x, .. } | ScalarValue::Int128(x)) => x as u128,
        _ => 0,
    };
    out.extend_from_slice(&bits.to_le_bytes()[..w]);
}

fn row_bytes(col: &ColumnVector<'_>, i: usize) -> Vec<u8> {
    if !col.is_valid(i) {
        return Vec::new();
    }
    match &col.data {
        ColumnData::StringView { views, buffers } => views[i]
            .as_bytes(buffers.as_slice() as &[BufferBacking<'_>])
            .to_vec(),
        _ => match col.slice_row_scalar(i) {
            ScalarValue::Utf8(s) => s.into_bytes(),
            ScalarValue::Binary(b) | ScalarValue::Variant(b) => b,
            _ => Vec::new(),
        },
    }
}

fn push_sv(sv: StringView, out: &mut Vec<u8>) {
    let (lo, hi) = sv.words_u64();
    out.extend_from_slice(&lo.to_le_bytes());
    out.extend_from_slice(&hi.to_le_bytes());
}

fn collect_col(
    f: &ArrowField,
    col: &ColumnVector<'_>,
    allow_dict: bool,
    bb: &mut BatchBufs,
) -> Result<(), ArrowError> {
    let (rows, (nulls, vbuf)) = (col.len(), encode_validity(col));
    if allow_dict && let Some(de) = &f.dictionary {
        push_node(&mut bb.nodes, rows, nulls);
        bb.bufs.push(vbuf);
        let ColumnData::Dictionary { keys, .. } = &col.data else {
            return Err(ArrowError::InvalidArgument("expected Dict"));
        };
        let mut out = Vec::new();
        for i in 0..keys.len() {
            let k = keys.get(i);
            if de.index_bit_width == 16 {
                out.extend_from_slice(&(k as i16).to_le_bytes());
            } else {
                out.extend_from_slice(&(k as i32).to_le_bytes());
            }
        }
        bb.bufs.push(out);
        return Ok(());
    }
    if matches!(f.data_type, ArrowType::Null) {
        push_node(&mut bb.nodes, rows, rows);
        return Ok(());
    }
    push_node(&mut bb.nodes, rows, nulls);
    bb.bufs.push(vbuf);
    match &f.data_type {
        ArrowType::Null => unreachable!(),
        ArrowType::Bool => {
            let mut bits = alloc::vec![0u8; rows.div_ceil(8)];
            for i in 0..rows {
                if matches!(col.slice_row_scalar(i), ScalarValue::Bool(true)) {
                    bits[i >> 3] |= 1u8 << (i & 7);
                }
            }
            bb.bufs.push(bits);
        }
        ArrowType::Utf8 | ArrowType::Binary | ArrowType::LargeUtf8 | ArrowType::LargeBinary => {
            let lg = matches!(f.data_type, ArrowType::LargeUtf8 | ArrowType::LargeBinary);
            let (mut offs, mut data) = (Vec::new(), Vec::new());
            for i in 0..=rows {
                if i > 0 {
                    data.extend_from_slice(&row_bytes(col, i - 1));
                }
                let o = data.len();
                if lg {
                    offs.extend_from_slice(&(o as i64).to_le_bytes());
                } else {
                    let v = i32::try_from(o).map_err(|_| ArrowError::OutOfMemory)?;
                    offs.extend_from_slice(&v.to_le_bytes());
                }
            }
            bb.bufs.extend([offs, data]);
        }
        ArrowType::Utf8View | ArrowType::BinaryView => {
            let mut vb = Vec::with_capacity(rows * 16);
            if let ColumnData::StringView { views, buffers } = &col.data {
                for &sv in views {
                    push_sv(sv, &mut vb);
                }
                bb.bufs.push(vb);
                bb.var.push(buffers.len() as i64);
                bb.bufs
                    .extend(buffers.as_slice().iter().map(|b| b.as_slice().to_vec()));
            } else {
                let mut db = Vec::new();
                for i in 0..rows {
                    let b = row_bytes(col, i);
                    let sv = if b.len() <= 12 {
                        StringView::new_inline(&b)
                    } else {
                        let o = db.len() as u32;
                        db.extend_from_slice(&b);
                        StringView::new_outline(&b, 0, o)
                    };
                    push_sv(sv, &mut vb);
                }
                bb.bufs.push(vb);
                bb.var.push(i64::from(!db.is_empty()));
                if !db.is_empty() {
                    bb.bufs.push(db);
                }
            }
        }
        ArrowType::List(cf) => {
            let ColumnData::List { offsets, values } = &col.data else {
                return Err(ArrowError::InvalidArgument("expected List"));
            };
            bb.bufs.push(
                offsets
                    .iter()
                    .flat_map(|&o| (o as i32).to_le_bytes())
                    .collect(),
            );
            collect_col(cf, values, true, bb)?;
        }
        ArrowType::Struct(cfs) => {
            let ColumnData::Struct { fields, .. } = &col.data else {
                return Err(ArrowError::InvalidArgument("expected Struct"));
            };
            for (cf, (_, cc)) in cfs.iter().zip(fields) {
                collect_col(cf, cc, true, bb)?;
            }
        }
        ty => {
            let mut out = Vec::new();
            for i in 0..rows {
                write_fixed(ty, col.slice_row_typed_scalar(i), &mut out);
            }
            bb.bufs.push(out);
        }
    }
    Ok(())
}

fn err_to_write(err: ArrowError) -> WriteError {
    match err {
        ArrowError::Io(e) => WriteError::Io(e),
        ArrowError::OutOfMemory => WriteError::Io(crate::host::IoError::OutOfMemory),
        ArrowError::InvalidArgument(m) => WriteError::BadOption(m),
        ArrowError::Unsupported(m) | ArrowError::Corrupt(m) => WriteError::UnsupportedValue(m),
        ArrowError::Compress(_) => WriteError::UnsupportedValue("Arrow compression failed"),
        ArrowError::Cancelled => WriteError::UnsupportedValue("Arrow write cancelled"),
    }
}
