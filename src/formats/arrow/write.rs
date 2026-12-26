//! Streaming `O(batch)` RAM Apache Arrow IPC File & Stream writer implementing
//! [`crate::model::write::FormatBatchWriter`] (`#![forbid(unsafe_code)]`, `no_std + alloc`).

#![forbid(unsafe_code)]

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

use crate::host::ByteWrite;
use crate::model::columnar::{
    BufferBacking, ColumnData, ColumnVector, LogicalType, ScalarValue, StringView, TimezoneTable,
    VARIANT_EMPTY_METADATA, VariantColumn, VariantMeta, VectorBatch, decode_variant_framed,
};
use crate::model::facts::FactMask;
use crate::model::format::{FormatId, RecordFraming};
use crate::model::write::{FormatBatchWriter, WriteError, WriteOptions, WriteReport};

use super::compress::encode_compressed_buffer;
use super::flatbuf::FbBuilder;
use super::read::append_cols;
use super::schema::{IpcBlock, encode_batch_message, encode_footer, encode_schema_message};
use super::{
    ARROW_MAGIC, ArrowCompression, ArrowDictEncoding, ArrowError, ArrowField, ArrowFormat,
    ArrowSchema, ArrowType, IPC_CONTINUATION,
};

const ZERO_PAD_64: [u8; 64] = [0u8; 64];

/// Options controlling Arrow IPC batch serialization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArrowWriteOptions {
    /// Output framing: Arrow IPC [`ArrowFormat::File`] (default) or [`ArrowFormat::Stream`].
    pub format: ArrowFormat,
    /// Optional RecordBatch body compression (`None`, `Lz4Frame`, or `Zstd`).
    pub compression: ArrowCompression,
    /// Buffer alignment in bytes (`8` or `64`; default `8`).
    pub alignment: usize,
    /// Emit `Utf8View`/`BinaryView` (`true`, default) or classic `Utf8`/`Binary` with `i32` offsets.
    pub use_string_view: bool,
    /// Optional interned timezone name table resolving `tz_id >= 2` (`0` = naive, `1` = `"UTC"`).
    pub timezones: TimezoneTable,
}

impl Default for ArrowWriteOptions {
    #[inline]
    fn default() -> Self {
        Self {
            format: ArrowFormat::File,
            compression: ArrowCompression::None,
            alignment: 8,
            use_string_view: true,
            timezones: TimezoneTable::new(),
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
    sent_dicts: BTreeMap<i64, ColumnVector<'static>>,
    finished: bool,
}

fn has_dict(fields: &[ArrowField]) -> bool {
    fields.iter().any(|f| {
        f.dictionary.is_some()
            || match &f.data_type {
                ArrowType::List(c) => has_dict(core::slice::from_ref(c.as_ref())),
                ArrowType::Struct(cs) => has_dict(cs),
                _ => false,
            }
    })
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
            sent_dicts: BTreeMap::new(),
            finished: false,
        }
    }

    /// Creates an [`ArrowBatchWriter`] with explicit [`ArrowFormat`] framing (`File` or `Stream`).
    #[must_use]
    pub fn with_format(format: ArrowFormat) -> Self {
        Self::new(ArrowWriteOptions {
            format,
            ..ArrowWriteOptions::default()
        })
    }

    /// Creates an [`ArrowBatchWriter`] from generic [`WriteOptions`], selecting
    /// [`ArrowFormat::Stream`] when explicit record framing is requested and defaulting to
    /// [`ArrowFormat::File`].
    pub fn from_write_options(opts: WriteOptions) -> Result<Self, WriteError> {
        let format = match opts.framing {
            Some(RecordFraming::Newline | RecordFraming::RecordSeparator) => ArrowFormat::Stream,
            None => ArrowFormat::File,
        };
        Ok(Self::with_format(format))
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
        if has_dict(&schema.fields) {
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
            let pad = pad_len(b.len(), self.opts.alignment);
            out.write_all(b)?;
            out.write_all(&ZERO_PAD_64[..pad])?;
            self.pos += (b.len() + pad) as u64;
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

    fn emit_dict_field(
        &mut self,
        field: &ArrowField,
        col: &ColumnVector<'_>,
        shifts: &mut BTreeMap<i64, u32>,
        batch_dicts: &mut BTreeMap<i64, ColumnVector<'static>>,
        out: &mut dyn ByteWrite,
    ) -> Result<(), WriteError> {
        if let (Some(de), ColumnData::Dictionary { values, .. }) = (&field.dictionary, &col.data) {
            let eq = |a: &ColumnVector<'_>, b: &ColumnVector<'_>, n| {
                (0..n).all(|i| a.slice_row_scalar(i) == b.slice_row_scalar(i))
            };
            let owned = (**values).clone().into_owned();
            if let Some(prev) = batch_dicts.get(&de.id) {
                return if prev.len() == owned.len() && eq(prev, &owned, owned.len()) {
                    Ok(())
                } else {
                    Err(WriteError::UnsupportedValue(
                        "conflicting dictionaries for shared dictionary id in batch",
                    ))
                };
            }
            batch_dicts.insert(de.id, owned.clone());
            let (to_send, is_delta, next_cum) = match self.sent_dicts.get(&de.id) {
                None => (owned.clone(), false, owned),
                Some(p) if p.len() == owned.len() && eq(p, &owned, owned.len()) => return Ok(()),
                Some(p) if owned.len() > p.len() && eq(p, &owned, p.len()) => {
                    let mut d = owned.clone();
                    d.compact_by_sel(&(p.len() as u32..owned.len() as u32).collect::<Vec<_>>());
                    (d, true, owned)
                }
                Some(_) if self.opts.format == ArrowFormat::Stream => (owned.clone(), false, owned),
                Some(p) => {
                    shifts.insert(
                        de.id,
                        u32::try_from(p.len()).map_err(|_| WriteError::UnsupportedValue("dict"))?,
                    );
                    let cum = append_cols(p, &owned).map_err(err_to_write)?;
                    (owned, true, cum)
                }
            };
            self.sent_dicts.insert(de.id, next_cum);
            let mut bb = BatchBufs::default();
            bb.collect(field, &to_send, false, shifts)
                .map_err(err_to_write)?;
            self.emit_msg(Some((de.id, is_delta)), to_send.len(), bb, out)?;
        } else if let (ArrowType::List(cf), ColumnData::List { values, .. }) =
            (&field.data_type, &col.data)
        {
            self.emit_dict_field(cf, values, shifts, batch_dicts, out)?;
        } else if let (ArrowType::Struct(cfs), ColumnData::Struct { fields: ccols, .. }) =
            (&field.data_type, &col.data)
        {
            for (cf, (_, cc)) in cfs.iter().zip(ccols) {
                self.emit_dict_field(cf, cc, shifts, batch_dicts, out)?;
            }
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
            .map(|(&n, t)| {
                to_field(
                    n,
                    t,
                    self.opts.use_string_view,
                    &self.opts.timezones,
                    &mut did,
                )
            })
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
        if active.ensure_no_outliers().is_err() {
            return Err(WriteError::UnsupportedValue(
                "cannot export VectorBatch with unresolved outlier rows to Arrow IPC",
            ));
        }
        let (mut shifts, mut batch_dicts) = (BTreeMap::new(), BTreeMap::new());
        for (f, c) in sch.fields.iter().zip(&active.columns) {
            self.emit_dict_field(f, c, &mut shifts, &mut batch_dicts, out)?;
        }
        let mut bb = BatchBufs::default();
        for (f, c) in sch.fields.iter().zip(&active.columns) {
            bb.collect(f, c, true, &shifts).map_err(err_to_write)?;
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

fn to_field(
    name: &str,
    ty: &LogicalType,
    view: bool,
    tzs: &TimezoneTable,
    did: &mut i64,
) -> ArrowField {
    let mut dictionary = None;
    let data_type = match ty {
        LogicalType::Dict {
            key_bits,
            value_type,
        } => {
            let id = *did;
            *did += 1;
            let bw = if *key_bits <= 8 { 16 } else { 32 };
            dictionary = Some(ArrowDictEncoding {
                id,
                index_bit_width: bw,
                index_signed: true,
                is_ordered: false,
            });
            to_field(name, value_type, view, tzs, did).data_type
        }
        LogicalType::Null => ArrowType::Null,
        LogicalType::Bool => ArrowType::Bool,
        LogicalType::Int32 => ArrowType::Int32,
        LogicalType::Int64 => ArrowType::Int64,
        LogicalType::UInt64 => ArrowType::UInt64,
        LogicalType::Float64 => ArrowType::Float64,
        LogicalType::Date32 => ArrowType::Date32,
        LogicalType::Timestamp64 { unit, tz_id } => ArrowType::Timestamp {
            unit: *unit,
            timezone: tzs.resolve_or_utc(*tz_id).map(String::from),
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
        LogicalType::Binary => {
            if view {
                ArrowType::BinaryView
            } else {
                ArrowType::Binary
            }
        }
        LogicalType::Variant => {
            let bin = if view {
                ArrowType::BinaryView
            } else {
                ArrowType::Binary
            };
            ArrowType::Variant(alloc::vec![
                ArrowField {
                    name: String::from("metadata"),
                    data_type: bin.clone(),
                    nullable: false,
                    dictionary: None,
                },
                ArrowField {
                    name: String::from("value"),
                    data_type: bin,
                    nullable: false,
                    dictionary: None,
                },
            ])
        }
        LogicalType::List(el) => ArrowType::List(Box::new(to_field("item", el, view, tzs, did))),
        LogicalType::Struct(fs) => ArrowType::Struct(
            fs.iter()
                .map(|(n, t)| to_field(n, t, view, tzs, did))
                .collect(),
        ),
    };
    ArrowField {
        name: String::from(name),
        data_type,
        nullable: true,
        dictionary,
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

fn write_dict_key(bits: i32, sgn: bool, k: u64, out: &mut Vec<u8>) -> Result<(), ArrowError> {
    let max: u64 = match (bits, sgn) {
        (8, true) => i8::MAX as u64,
        (8, false) => u64::from(u8::MAX),
        (16, true) => i16::MAX as u64,
        (16, false) => u64::from(u16::MAX),
        (32, true) => i32::MAX as u64,
        (32, false) => u64::from(u32::MAX),
        (64, true) => i64::MAX as u64,
        (64, false) => u64::MAX,
        _ => return Err(ArrowError::Unsupported("dict index width")),
    };
    if k > max {
        return Err(ArrowError::InvalidArgument("dict key overflow"));
    }
    out.extend_from_slice(&k.to_le_bytes()[..(bits / 8) as usize]);
    Ok(())
}

#[inline]
fn push_i32(v: usize, out: &mut Vec<u8>) -> Result<(), ArrowError> {
    out.extend_from_slice(
        &i32::try_from(v)
            .map_err(|_| ArrowError::OutOfMemory)?
            .to_le_bytes(),
    );
    Ok(())
}

impl BatchBufs {
    fn push_node(&mut self, len: usize, nulls: usize) {
        self.nodes.extend_from_slice(&(len as i64).to_le_bytes());
        self.nodes.extend_from_slice(&(nulls as i64).to_le_bytes());
    }

    fn collect(
        &mut self,
        f: &ArrowField,
        col: &ColumnVector<'_>,
        allow_dict: bool,
        shifts: &BTreeMap<i64, u32>,
    ) -> Result<(), ArrowError> {
        let (rows, (nulls, vbuf)) = (col.len(), encode_validity(col));
        if allow_dict && let Some(de) = &f.dictionary {
            self.push_node(rows, nulls);
            self.bufs.push(vbuf);
            let ColumnData::Dictionary { keys, .. } = &col.data else {
                return Err(ArrowError::InvalidArgument("expected Dict"));
            };
            let (shift, mut out) = (
                u64::from(shifts.get(&de.id).copied().unwrap_or(0)),
                Vec::new(),
            );
            for i in 0..keys.len() {
                let k = if col.is_valid(i) {
                    (keys.get(i) as u64) + shift
                } else {
                    0
                };
                write_dict_key(de.index_bit_width, de.index_signed, k, &mut out)?;
            }
            self.bufs.push(out);
            return Ok(());
        }
        if matches!(f.data_type, ArrowType::Null) {
            self.push_node(rows, rows);
            return Ok(());
        }
        self.push_node(rows, nulls);
        self.bufs.push(vbuf);
        match &f.data_type {
            ArrowType::Null => unreachable!(),
            ArrowType::Bool => {
                let mut bits = alloc::vec![0u8; rows.div_ceil(8)];
                for i in 0..rows {
                    if matches!(col.slice_row_scalar(i), ScalarValue::Bool(true)) {
                        bits[i >> 3] |= 1u8 << (i & 7);
                    }
                }
                self.bufs.push(bits);
            }
            ArrowType::Utf8 | ArrowType::Binary | ArrowType::LargeUtf8 | ArrowType::LargeBinary => {
                let lg = matches!(f.data_type, ArrowType::LargeUtf8 | ArrowType::LargeBinary);
                let (mut offs, mut data) = (Vec::new(), Vec::new());
                for i in 0..=rows {
                    if i > 0 {
                        data.extend_from_slice(&row_bytes(col, i - 1));
                    }
                    if lg {
                        offs.extend_from_slice(&(data.len() as i64).to_le_bytes());
                    } else {
                        push_i32(data.len(), &mut offs)?;
                    }
                }
                self.bufs.extend([offs, data]);
            }
            ArrowType::Utf8View | ArrowType::BinaryView => {
                let mut vb = Vec::with_capacity(rows * 16);
                let mut push_sv = |sv: StringView| {
                    let (lo, hi) = sv.words_u64();
                    vb.extend_from_slice(&lo.to_le_bytes());
                    vb.extend_from_slice(&hi.to_le_bytes());
                };
                let extra: Vec<Vec<u8>> =
                    if let ColumnData::StringView { views, buffers } = &col.data {
                        views.iter().for_each(|&sv| push_sv(sv));
                        buffers
                            .as_slice()
                            .iter()
                            .map(|b| b.as_slice().to_vec())
                            .collect()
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
                            push_sv(sv);
                        }
                        if db.is_empty() {
                            Vec::new()
                        } else {
                            alloc::vec![db]
                        }
                    };
                self.bufs.push(vb);
                self.var.push(extra.len() as i64);
                self.bufs.extend(extra);
            }
            ArrowType::List(cf) => {
                let ColumnData::List { offsets, values } = &col.data else {
                    return Err(ArrowError::InvalidArgument("expected List"));
                };
                let mut ob = Vec::with_capacity(offsets.len() * 4);
                for &o in offsets {
                    push_i32(o as usize, &mut ob)?;
                }
                self.bufs.push(ob);
                self.collect(cf, values, true, shifts)?;
            }
            ArrowType::Struct(cfs) => {
                let ColumnData::Struct { fields, .. } = &col.data else {
                    return Err(ArrowError::InvalidArgument("expected Struct"));
                };
                for (cf, (_, cc)) in cfs.iter().zip(fields) {
                    self.collect(cf, cc, true, shifts)?;
                }
            }
            ArrowType::Variant(cfs) => {
                self.collect_variant_children(cfs, col, rows)?;
            }
            ty => {
                let mut out = Vec::new();
                for i in 0..rows {
                    write_fixed(ty, col.slice_row_typed_scalar(i), &mut out);
                }
                self.bufs.push(out);
            }
        }
        Ok(())
    }

    fn push_views_child(&mut self, views: &[StringView], buffers: &[BufferBacking<'_>]) {
        let mut vb = Vec::with_capacity(views.len() * 16);
        for &sv in views {
            let (lo, hi) = sv.words_u64();
            vb.extend_from_slice(&lo.to_le_bytes());
            vb.extend_from_slice(&hi.to_le_bytes());
        }
        self.push_node(views.len(), 0);
        self.bufs.push(Vec::new());
        self.bufs.push(vb);
        self.var.push(buffers.len() as i64);
        self.bufs
            .extend(buffers.iter().map(|b| b.as_slice().to_vec()));
    }

    fn push_shared_view_child(&mut self, bytes: &[u8], rows: usize) {
        let mut vb = Vec::with_capacity(rows * 16);
        let (sv, extra) = if bytes.len() <= 12 {
            (StringView::new_inline(bytes), None)
        } else {
            (StringView::new_outline(bytes, 0, 0), Some(bytes.to_vec()))
        };
        let (lo, hi) = sv.words_u64();
        let (lo_b, hi_b) = (lo.to_le_bytes(), hi.to_le_bytes());
        for _ in 0..rows {
            vb.extend_from_slice(&lo_b);
            vb.extend_from_slice(&hi_b);
        }
        self.push_node(rows, 0);
        self.bufs.push(Vec::new());
        self.bufs.push(vb);
        if let Some(buf) = extra {
            self.var.push(1);
            self.bufs.push(buf);
        } else {
            self.var.push(0);
        }
    }

    fn push_offset_bytes_child<'a>(
        &mut self,
        large: bool,
        rows: usize,
        get_row: &dyn Fn(usize) -> &'a [u8],
    ) -> Result<(), ArrowError> {
        let (mut offs, mut data) = (Vec::new(), Vec::new());
        for i in 0..=rows {
            if i > 0 {
                data.extend_from_slice(get_row(i - 1));
            }
            if large {
                offs.extend_from_slice(&(data.len() as i64).to_le_bytes());
            } else {
                push_i32(data.len(), &mut offs)?;
            }
        }
        self.push_node(rows, 0);
        self.bufs.extend([Vec::new(), offs, data]);
        Ok(())
    }

    fn collect_variant_children(
        &mut self,
        cfs: &[ArrowField],
        col: &ColumnVector<'_>,
        rows: usize,
    ) -> Result<(), ArrowError> {
        let emit_from_vc =
            |this: &mut Self, cf: &ArrowField, vc: &VariantColumn<'_>| -> Result<(), ArrowError> {
                let is_meta = cf.name == "metadata";
                match &cf.data_type {
                    ArrowType::BinaryView => {
                        if is_meta {
                            match &vc.metadata {
                                VariantMeta::Shared(arc) => {
                                    this.push_shared_view_child(arc.as_ref(), rows);
                                }
                                VariantMeta::PerRow { views, buffers } => {
                                    this.push_views_child(views, buffers.as_slice());
                                }
                            }
                        } else {
                            this.push_views_child(&vc.values, vc.buffers.as_slice());
                        }
                        Ok(())
                    }
                    ArrowType::Binary | ArrowType::LargeBinary => {
                        let lg = matches!(cf.data_type, ArrowType::LargeBinary);
                        let get_row = |i: usize| -> &[u8] {
                            if is_meta {
                                vc.meta_for_row(i)
                            } else {
                                vc.raw_value(i)
                            }
                        };
                        this.push_offset_bytes_child(lg, rows, &get_row)
                    }
                    _ => Err(ArrowError::InvalidArgument("variant child must be binary")),
                }
            };

        if let ColumnData::Variant(vc) = &col.data {
            for cf in cfs {
                emit_from_vc(self, cf, vc)?;
            }
            return Ok(());
        }

        // Constant or fallback column: materialize split `(meta, value)` bytes.
        const NULL_VAL: [u8; 1] = [0];
        let mut owned_pairs: Vec<(Vec<u8>, Vec<u8>)> = Vec::with_capacity(rows);
        for i in 0..rows {
            if !col.is_valid(i) {
                owned_pairs.push((VARIANT_EMPTY_METADATA.to_vec(), NULL_VAL.to_vec()));
            } else if let ScalarValue::Variant(framed) = col.slice_row_scalar(i)
                && let Some((m, v)) = decode_variant_framed(&framed)
            {
                owned_pairs.push((m.to_vec(), v.to_vec()));
            } else {
                owned_pairs.push((VARIANT_EMPTY_METADATA.to_vec(), NULL_VAL.to_vec()));
            }
        }
        for cf in cfs {
            let is_meta = cf.name == "metadata";
            match &cf.data_type {
                ArrowType::BinaryView => {
                    let (mut vb, mut db) = (Vec::with_capacity(rows * 16), Vec::new());
                    for (m, v) in &owned_pairs {
                        let b = if is_meta { m.as_slice() } else { v.as_slice() };
                        let sv = if b.len() <= 12 {
                            StringView::new_inline(b)
                        } else {
                            let o = db.len() as u32;
                            db.extend_from_slice(b);
                            StringView::new_outline(b, 0, o)
                        };
                        let (lo, hi) = sv.words_u64();
                        vb.extend_from_slice(&lo.to_le_bytes());
                        vb.extend_from_slice(&hi.to_le_bytes());
                    }
                    self.push_node(rows, 0);
                    self.bufs.push(Vec::new());
                    self.bufs.push(vb);
                    if db.is_empty() {
                        self.var.push(0);
                    } else {
                        self.var.push(1);
                        self.bufs.push(db);
                    }
                }
                ArrowType::Binary | ArrowType::LargeBinary => {
                    let lg = matches!(cf.data_type, ArrowType::LargeBinary);
                    let get_row = |i: usize| -> &[u8] {
                        if is_meta {
                            owned_pairs[i].0.as_slice()
                        } else {
                            owned_pairs[i].1.as_slice()
                        }
                    };
                    self.push_offset_bytes_child(lg, rows, &get_row)?;
                }
                _ => return Err(ArrowError::InvalidArgument("variant child must be binary")),
            }
        }
        Ok(())
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::columnar::VectorBatch;

    #[test]
    fn from_write_options_honors_file_vs_stream_framing() {
        let mut batch = VectorBatch::new_with_schema(&[LogicalType::Int64], 2);
        if let ColumnData::FlatI64(v) = &mut batch.columns[0].data {
            v.extend_from_slice(&[7, 42]);
        }
        batch.raw_len = 2;

        let mut file_buf = Vec::new();
        let mut fw = ArrowBatchWriter::from_write_options(WriteOptions::default()).unwrap();
        fw.begin(&["x"], &[LogicalType::Int64], &mut file_buf)
            .unwrap();
        fw.write_batch(&batch, &mut file_buf).unwrap();
        fw.finish(&mut file_buf).unwrap();
        assert!(file_buf.starts_with(ARROW_MAGIC));
        assert!(file_buf.ends_with(ARROW_MAGIC));

        let mut stream_buf = Vec::new();
        let mut sw = ArrowBatchWriter::from_write_options(WriteOptions {
            framing: Some(RecordFraming::Newline),
            ..Default::default()
        })
        .unwrap();
        sw.begin(&["x"], &[LogicalType::Int64], &mut stream_buf)
            .unwrap();
        sw.write_batch(&batch, &mut stream_buf).unwrap();
        sw.finish(&mut stream_buf).unwrap();
        assert!(!stream_buf.starts_with(ARROW_MAGIC));
        assert_eq!(&stream_buf[..4], &IPC_CONTINUATION.to_le_bytes());
    }

    #[test]
    fn canonical_arrow_parquet_variant_roundtrip() {
        use super::super::read::{ArrowReadOptions, read_arrow_file, read_arrow_stream};
        use crate::host::{InlineExecutor, NeverCancel, OwnedReadAt};
        use crate::model::columnar::{
            BufferBackingList, ValidityBitmap, VariantMetadataBuilder, variant_enc,
        };
        use alloc::sync::Arc;

        let mut mb = VariantMetadataBuilder::new();
        let raw_a = mb.intern(b"a") as usize;
        let (meta, remap) = mb.finish();
        let k_a = remap[raw_a];
        let (mut v_num, mut obj_val, mut str_val) = (Vec::new(), Vec::new(), Vec::new());
        variant_enc::encode_i64(&mut v_num, 42);
        variant_enc::encode_object(&mut obj_val, &[(k_a, v_num.as_slice())]);
        variant_enc::encode_str(&mut str_val, b"hello world long string");

        let mut bufs = BufferBackingList::new();
        let v0 = if obj_val.len() <= 12 {
            StringView::new_inline(&obj_val)
        } else {
            let bi = bufs.push(BufferBacking::from_vec(obj_val.clone()));
            StringView::new_outline(&obj_val, bi, 0)
        };
        let v1 = StringView::new_inline(&[0]);
        let bi2 = bufs.push(BufferBacking::from_vec(str_val.clone()));
        let v2 = StringView::new_outline(&str_val, bi2, 0);
        let vc = VariantColumn::from_parts(meta.clone(), alloc::vec![v0, v1, v2], bufs);
        let mut bm = ValidityBitmap::all_valid(3);
        bm.set_null(1);
        let col = ColumnVector::with_validity(
            LogicalType::Variant,
            ColumnData::Variant(Box::new(vc)),
            Some(bm),
        );
        let batch = VectorBatch {
            columns: alloc::vec![col],
            sel: None,
            raw_len: 3,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };

        for use_string_view in [true, false] {
            let opts = ArrowWriteOptions {
                use_string_view,
                ..Default::default()
            };
            let file_bytes = write_arrow_file(
                &["v"],
                &[LogicalType::Variant],
                core::slice::from_ref(&batch),
                opts.clone(),
            )
            .unwrap();
            let rd = Arc::new(OwnedReadAt::new(Arc::from(file_bytes)));
            let (sch, batches) = read_arrow_file(
                rd,
                ArrowReadOptions::default(),
                &InlineExecutor,
                &NeverCancel,
            )
            .unwrap();
            assert!(matches!(sch.fields[0].data_type, ArrowType::Variant(_)));
            assert_eq!(sch.logical_types(), alloc::vec![LogicalType::Variant]);
            assert_eq!(batches.len(), 1);
            let out_col = &batches[0].columns[0];
            assert_eq!(out_col.logical_type, LogicalType::Variant);
            assert!(out_col.is_valid(0));
            assert!(!out_col.is_valid(1));
            assert!(out_col.is_valid(2));
            let ColumnData::Variant(out_vc) = &out_col.data else {
                panic!("expected Variant column");
            };
            assert_eq!(out_vc.meta_for_row(0), meta.as_slice());
            assert_eq!(out_vc.raw_value(0), obj_val.as_slice());
            assert_eq!(out_vc.raw_value(2), str_val.as_slice());

            let stream_bytes = write_arrow_stream(
                &["v"],
                &[LogicalType::Variant],
                core::slice::from_ref(&batch),
                opts,
            )
            .unwrap();
            let (ssch, sbatches) =
                read_arrow_stream(&mut stream_bytes.as_slice(), ArrowReadOptions::default())
                    .unwrap();
            assert!(matches!(ssch.fields[0].data_type, ArrowType::Variant(_)));
            assert_eq!(sbatches[0].columns[0].logical_type, LogicalType::Variant);
        }
    }

    #[test]
    fn named_timezones_naive_and_utc_roundtrip_file_and_stream() {
        use super::super::read::{
            ArrowFileSource, ArrowReadOptions, ArrowStreamReader, read_arrow_file,
            read_arrow_stream,
        };
        use crate::host::{InlineExecutor, NeverCancel, OwnedReadAt};
        use crate::model::columnar::TimeUnit;
        use alloc::sync::Arc;

        let mut tzs = TimezoneTable::new();
        let tz_naive = tzs.intern(None);
        let tz_utc = tzs.intern(Some("UTC"));
        let tz_ny = tzs.intern(Some("America/New_York"));
        let tz_zh = tzs.intern(Some("Europe/Zurich"));
        let tz_ist = tzs.intern(Some("+05:30"));
        assert_eq!(tz_naive, 0);
        assert_eq!(tz_utc, 1);
        assert_eq!(tz_ny, 2);
        assert_eq!(tz_zh, 3);
        assert_eq!(tz_ist, 4);

        let ts_naive = LogicalType::Timestamp64 {
            unit: TimeUnit::Microsecond,
            tz_id: tz_naive,
        };
        let ts_utc = LogicalType::Timestamp64 {
            unit: TimeUnit::Millisecond,
            tz_id: tz_utc,
        };
        let ts_ny = LogicalType::Timestamp64 {
            unit: TimeUnit::Microsecond,
            tz_id: tz_ny,
        };
        let ts_zh = LogicalType::Timestamp64 {
            unit: TimeUnit::Nanosecond,
            tz_id: tz_zh,
        };
        let ts_ist_list = LogicalType::List(Box::new(LogicalType::Timestamp64 {
            unit: TimeUnit::Second,
            tz_id: tz_ist,
        }));
        let schema = [ts_naive, ts_utc, ts_ny, ts_zh, ts_ist_list];
        let names = ["naive", "utc", "ny", "zurich", "ist_list"];

        let list_col = ColumnVector::new(
            schema[4].clone(),
            ColumnData::List {
                offsets: alloc::vec![0, 1, 2],
                values: Box::new(ColumnVector::new(
                    LogicalType::Timestamp64 {
                        unit: TimeUnit::Second,
                        tz_id: tz_ist,
                    },
                    ColumnData::FlatI64(alloc::vec![1_700_000_000, 1_700_000_060]),
                )),
            },
        );
        let batch = VectorBatch {
            columns: alloc::vec![
                ColumnVector::new(schema[0].clone(), ColumnData::FlatI64(alloc::vec![10, 20])),
                ColumnVector::new(schema[1].clone(), ColumnData::FlatI64(alloc::vec![30, 40])),
                ColumnVector::new(schema[2].clone(), ColumnData::FlatI64(alloc::vec![50, 60])),
                ColumnVector::new(schema[3].clone(), ColumnData::FlatI64(alloc::vec![70, 80])),
                list_col,
            ],
            sel: None,
            raw_len: 2,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };

        let opts = ArrowWriteOptions {
            timezones: tzs.clone(),
            ..Default::default()
        };
        let file_bytes =
            write_arrow_file(&names, &schema, core::slice::from_ref(&batch), opts.clone()).unwrap();
        let stream_bytes =
            write_arrow_stream(&names, &schema, core::slice::from_ref(&batch), opts).unwrap();

        let rd: Arc<dyn crate::host::ReadAt> = Arc::new(OwnedReadAt::new(Arc::from(file_bytes)));
        let src = ArrowFileSource::new(Arc::clone(&rd), ArrowReadOptions::default()).unwrap();
        assert_eq!(src.timezone_table(), &tzs);
        assert_eq!(src.projected_schema(), &schema);
        let (fsch, fbatches) = read_arrow_file(
            rd,
            ArrowReadOptions::default(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();

        let sreader =
            ArrowStreamReader::try_new(stream_bytes.as_slice(), ArrowReadOptions::default())
                .unwrap();
        assert_eq!(sreader.timezone_table(), &tzs);
        let (ssch, sbatches) =
            read_arrow_stream(stream_bytes.as_slice(), ArrowReadOptions::default()).unwrap();

        for (sch, batches) in [(fsch, fbatches), (ssch, sbatches)] {
            assert_eq!(sch.timezone_table(), tzs);
            assert_eq!(sch.logical_types(), schema);
            assert_eq!(
                sch.fields[0].data_type,
                ArrowType::Timestamp {
                    unit: TimeUnit::Microsecond,
                    timezone: None,
                }
            );
            assert_eq!(
                sch.fields[1].data_type,
                ArrowType::Timestamp {
                    unit: TimeUnit::Millisecond,
                    timezone: Some(String::from("UTC")),
                }
            );
            assert_eq!(
                sch.fields[2].data_type,
                ArrowType::Timestamp {
                    unit: TimeUnit::Microsecond,
                    timezone: Some(String::from("America/New_York")),
                }
            );
            assert_eq!(
                sch.fields[3].data_type,
                ArrowType::Timestamp {
                    unit: TimeUnit::Nanosecond,
                    timezone: Some(String::from("Europe/Zurich")),
                }
            );
            assert_eq!(batches.len(), 1);
            for (ci, expected) in schema.iter().enumerate() {
                assert_eq!(&batches[0].columns[ci].logical_type, expected);
            }
            assert_eq!(
                batches[0].columns[2].slice_row_typed_scalar(1),
                ScalarValue::Timestamp64 {
                    ticks: 60,
                    tz_id: tz_ny,
                    unit: TimeUnit::Microsecond,
                }
            );
        }

        // Legacy compatibility: writing tz_id >= 2 without a timezone table falls back to "UTC".
        let legacy_bytes = write_arrow_stream(
            &["ny"],
            &[LogicalType::Timestamp64 {
                unit: TimeUnit::Microsecond,
                tz_id: 2,
            }],
            &[VectorBatch {
                columns: alloc::vec![ColumnVector::new(
                    LogicalType::Timestamp64 {
                        unit: TimeUnit::Microsecond,
                        tz_id: 2,
                    },
                    ColumnData::FlatI64(alloc::vec![50]),
                )],
                sel: None,
                raw_len: 1,
                batch_seq: 0,
                batch_sub_seq: 0,
                outlier_mask: None,
                outlier_rows: None,
            }],
            ArrowWriteOptions::default(),
        )
        .unwrap();
        let (lsch, _) =
            read_arrow_stream(legacy_bytes.as_slice(), ArrowReadOptions::default()).unwrap();
        assert_eq!(
            lsch.fields[0].data_type,
            ArrowType::Timestamp {
                unit: TimeUnit::Microsecond,
                timezone: Some(String::from("UTC")),
            }
        );
    }

    #[test]
    fn write_batch_rejects_unresolved_outliers() {
        let mut batch = VectorBatch::new_with_schema(&[LogicalType::Int64], 2);
        if let ColumnData::FlatI64(v) = &mut batch.columns[0].data {
            v.extend_from_slice(&[1, 2]);
        }
        batch.raw_len = 2;
        batch.mark_outlier(1);

        let mut out = Vec::new();
        let mut w = ArrowBatchWriter::new(ArrowWriteOptions::default());
        w.begin(&["x"], &[LogicalType::Int64], &mut out).unwrap();
        assert!(matches!(
            w.write_batch(&batch, &mut out),
            Err(WriteError::UnsupportedValue(_))
        ));
    }
}
