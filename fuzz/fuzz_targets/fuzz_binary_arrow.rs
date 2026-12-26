#![no_main]

use std::io::Read;
use std::sync::Arc;

use arbitrary::{Arbitrary, Unstructured};
use libfuzzer_sys::fuzz_target;
use stury::formats::arrow::{
    ArrowBatchWriter, ArrowCompression, ArrowFileSource, ArrowFormat, ArrowReadOptions,
    ArrowWorkerState, ArrowWriteOptions, read_arrow_file, read_arrow_stream,
};
use stury::formats::cbor::{
    self, CborOptions, CborWriteOptions, CborWriter, parse as parse_cbor,
    parse_stream as parse_cbor_stream, validate as validate_cbor,
};
use stury::formats::detect::{DEFAULT_PEEK_BYTES, PeekReader, sniff_bytes, sniff_bytes_with_eof};
use stury::formats::msgpack::{
    self, MsgPackOptions, MsgPackWriteOptions, MsgPackWriter, parse as parse_msgpack,
    parse_stream as parse_msgpack_stream, validate as validate_msgpack,
};
use stury::host::{ByteRead, InlineExecutor, IoError, NeverCancel, OwnedReadAt};
use stury::model::columnar::{
    BufferBacking, BufferBackingList, ColumnData, ColumnVector, DictKeys, LogicalType,
    MorselSource, ScalarValue, StringView, TimeUnit, ValidityBitmap, VectorBatch,
};
use stury::model::write::{FormatBatchWriter, FormatWriter, WriteOptions};

const MAX_FUZZ_INPUT: usize = 32_768;
const MAX_DECODE_BYTES: usize = 128 * 1024;
const MAX_ARROW_BUFFER_BYTES: usize = 256 * 1024;

fn truncate_utf8(s: &mut String, max_bytes: usize) {
    if s.len() > max_bytes {
        let mut end = max_bytes;
        while !s.is_char_boundary(end) {
            end -= 1;
        }
        s.truncate(end);
    }
}

/// In-memory `std::io::Read` returning at most `max_read` bytes per `read` call.
struct ChunkedStdReader<'a> {
    data: &'a [u8],
    pos: usize,
    max_read: usize,
}

impl<'a> ChunkedStdReader<'a> {
    fn new(data: &'a [u8], max_read: usize) -> Self {
        Self {
            data,
            pos: 0,
            max_read: max_read.max(1),
        }
    }
}

impl Read for ChunkedStdReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.pos >= self.data.len() || buf.is_empty() {
            return Ok(0);
        }
        let n = (self.data.len() - self.pos)
            .min(buf.len())
            .min(self.max_read);
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

/// In-memory `stury::host::ByteRead` returning at most `max_read` bytes per `read` call.
struct ChunkedByteRead<'a> {
    data: &'a [u8],
    pos: usize,
    max_read: usize,
}

impl<'a> ChunkedByteRead<'a> {
    fn new(data: &'a [u8], max_read: usize) -> Self {
        Self {
            data,
            pos: 0,
            max_read: max_read.max(1),
        }
    }
}

impl ByteRead for ChunkedByteRead<'_> {
    fn read(&mut self, buf: &mut [u8]) -> Result<usize, IoError> {
        if self.pos >= self.data.len() || buf.is_empty() {
            return Ok(0);
        }
        let n = (self.data.len() - self.pos)
            .min(buf.len())
            .min(self.max_read);
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

fn build_scalar(u: &mut Unstructured<'_>, depth: usize, budget: &mut usize) -> ScalarValue {
    if *budget == 0 {
        return ScalarValue::Null;
    }
    *budget -= 1;
    let tag = u8::arbitrary(u).unwrap_or(0);
    let max_tag = if depth >= 4 { 12 } else { 14 };
    match tag % max_tag {
        0 => ScalarValue::Null,
        1 => ScalarValue::Bool(bool::arbitrary(u).unwrap_or(false)),
        2 => ScalarValue::Int32(i32::arbitrary(u).unwrap_or(0)),
        3 => ScalarValue::Int64(i64::arbitrary(u).unwrap_or(0)),
        4 => ScalarValue::UInt64(u64::arbitrary(u).unwrap_or(0)),
        5 => ScalarValue::Int128(i128::from(i64::arbitrary(u).unwrap_or(0)) * 1_000_000_007),
        6 => ScalarValue::Decimal128 {
            value: i128::from(i64::arbitrary(u).unwrap_or(0)),
            precision: 18,
            scale: (i8::arbitrary(u).unwrap_or(0)).clamp(-6, 6),
        },
        7 => {
            let f = match u8::arbitrary(u).unwrap_or(0) % 7 {
                0 => 0.0,
                1 => -0.0,
                2 => f64::NAN,
                3 => f64::INFINITY,
                4 => f64::NEG_INFINITY,
                5 => f64::from(i16::arbitrary(u).unwrap_or(0)) * 0.25,
                _ => f64::from(i32::arbitrary(u).unwrap_or(0)) / 3.0,
            };
            ScalarValue::Float64(f)
        }
        8 => {
            let mut s = String::arbitrary(u).unwrap_or_default();
            truncate_utf8(&mut s, 32);
            ScalarValue::Utf8(s)
        }
        9 => {
            let mut b = Vec::<u8>::arbitrary(u).unwrap_or_default();
            b.truncate(24);
            ScalarValue::Binary(b)
        }
        10 => ScalarValue::Date32(i32::from(i16::arbitrary(u).unwrap_or(0))),
        11 => {
            let unit = match u8::arbitrary(u).unwrap_or(0) % 4 {
                0 => TimeUnit::Second,
                1 => TimeUnit::Millisecond,
                2 => TimeUnit::Microsecond,
                _ => TimeUnit::Nanosecond,
            };
            ScalarValue::Timestamp64 {
                ticks: i64::from(i32::arbitrary(u).unwrap_or(0)),
                unit,
                tz_id: u16::from(bool::arbitrary(u).unwrap_or(true)),
            }
        }
        12 => {
            let len = usize::from(u8::arbitrary(u).unwrap_or(0) % 5);
            let mut items = Vec::with_capacity(len);
            for _ in 0..len {
                if *budget == 0 {
                    break;
                }
                items.push(build_scalar(u, depth + 1, budget));
            }
            ScalarValue::List(items)
        }
        _ => {
            let len = usize::from(u8::arbitrary(u).unwrap_or(0) % 5);
            let mut fields = Vec::with_capacity(len);
            for i in 0..len {
                if *budget == 0 {
                    break;
                }
                // Prefix with index so keys remain unique for deterministic CBOR encoding.
                let mut suffix = String::arbitrary(u).unwrap_or_default();
                truncate_utf8(&mut suffix, 10);
                let name = format!("k{i}_{suffix}");
                fields.push((name.into_boxed_str(), build_scalar(u, depth + 1, budget)));
            }
            ScalarValue::Struct(fields)
        }
    }
}

fn fuzz_cbor(payload: &[u8], flags: u8, scalar: &ScalarValue) {
    let opts = CborOptions {
        max_depth: 48,
        max_tag_chain: 8,
        max_empty_chunks: 32,
        max_bytes: MAX_DECODE_BYTES,
        strict_utf8: (flags & 1) == 0,
        validate_tags: (flags & 2) == 0,
    };

    let val_default = validate_cbor(payload);
    let parsed_default = parse_cbor(payload);
    assert_eq!(
        val_default.is_ok(),
        parsed_default.is_ok(),
        "cbor::validate and cbor::parse disagreed"
    );

    let val_opts = cbor::validate_with_options(payload, opts);
    let parsed_opts = cbor::parse_with_options(payload, opts);
    assert_eq!(
        val_opts.is_ok(),
        parsed_opts.is_ok(),
        "cbor::validate_with_options and cbor::parse_with_options disagreed"
    );

    let stream_default = parse_cbor_stream(payload);
    let _ = cbor::parse_stream_with_options(payload, opts);

    if let Ok(doc) = parsed_default {
        let stream_docs =
            stream_default.expect("cbor::parse_stream must accept valid single CBOR doc");
        assert_eq!(
            stream_docs.len(),
            1,
            "single valid CBOR doc must yield 1 document in parse_stream"
        );

        // Non-deterministic CborWriter round-trip.
        let mut nd_writer = CborWriter::new(CborWriteOptions {
            deterministic: false,
            legacy_length_first_keys: false,
            max_depth: 64,
        });
        let mut nd_out = Vec::new();
        if nd_writer
            .write_tree(&doc.tape, Some(&doc.facts), &mut nd_out)
            .is_ok()
            && nd_writer.finish(&mut nd_out).is_ok()
        {
            parse_cbor(&nd_out).expect("non-deterministic CborWriter output must re-parse");
        }

        // Deterministic CborWriter round-trip + idempotency check.
        let det_opts = CborWriteOptions {
            deterministic: true,
            legacy_length_first_keys: (flags & 4) != 0,
            max_depth: 64,
        };
        let mut det_writer = CborWriter::new(det_opts);
        let mut det1 = Vec::new();
        if det_writer
            .write_tree(&doc.tape, Some(&doc.facts), &mut det1)
            .is_ok()
            && det_writer.finish(&mut det1).is_ok()
        {
            let doc2 =
                parse_cbor(&det1).expect("deterministic CborWriter output must parse cleanly");
            let mut det_writer2 = CborWriter::new(det_opts);
            let mut det2 = Vec::new();
            if det_writer2
                .write_tree(&doc2.tape, Some(&doc2.facts), &mut det2)
                .is_ok()
                && det_writer2.finish(&mut det2).is_ok()
            {
                assert_eq!(
                    det1, det2,
                    "deterministic CborWriter must be idempotent across parse -> write"
                );
            }
        }
    }

    // Structured ScalarValue round-trip through CborWriter (non-det & deterministic).
    if let Ok(mut w) = CborWriter::from_write_options(WriteOptions {
        sort_keys: (flags & 8) != 0,
        ..WriteOptions::default()
    }) {
        let mut out = Vec::new();
        if w.write_scalar(scalar, &mut out).is_ok() && w.finish(&mut out).is_ok() {
            parse_cbor(&out).expect("CborWriter::write_scalar output must parse");
        }
    }

    let det_opts = CborWriteOptions {
        deterministic: true,
        legacy_length_first_keys: (flags & 16) != 0,
        max_depth: 64,
    };
    let mut det_w1 = CborWriter::new(det_opts);
    let mut det1 = Vec::new();
    if det_w1.write_scalar(scalar, &mut det1).is_ok() && det_w1.finish(&mut det1).is_ok() {
        let reparsed1 = parse_cbor(&det1)
            .expect("deterministic CborWriter::write_scalar output must parse cleanly");
        let mut det_w2 = CborWriter::new(det_opts);
        let mut det2 = Vec::new();
        if det_w2
            .write_tree(&reparsed1.tape, Some(&reparsed1.facts), &mut det2)
            .is_ok()
            && det_w2.finish(&mut det2).is_ok()
        {
            let reparsed2 = parse_cbor(&det2)
                .expect("second deterministic CBOR scalar re-encode must parse cleanly");
            let mut det_w3 = CborWriter::new(det_opts);
            let mut det3 = Vec::new();
            if det_w3
                .write_tree(&reparsed2.tape, Some(&reparsed2.facts), &mut det3)
                .is_ok()
                && det_w3.finish(&mut det3).is_ok()
            {
                assert_eq!(
                    det2, det3,
                    "deterministic CBOR tree re-encode after scalar round-trip must be idempotent"
                );
            }
        }
    }
}

fn fuzz_msgpack(payload: &[u8], flags: u8, scalar: &ScalarValue) {
    let opts = MsgPackOptions {
        max_depth: 48,
        max_bytes: MAX_DECODE_BYTES,
        strict_utf8: (flags & 1) == 0,
        validate_timestamps: (flags & 2) == 0,
    };

    let val_default = validate_msgpack(payload);
    let parsed_default = parse_msgpack(payload);
    assert_eq!(
        val_default.is_ok(),
        parsed_default.is_ok(),
        "msgpack::validate and msgpack::parse disagreed"
    );

    let val_opts = msgpack::validate_with_options(payload, opts);
    let parsed_opts = msgpack::parse_with_options(payload, opts);
    assert_eq!(
        val_opts.is_ok(),
        parsed_opts.is_ok(),
        "msgpack::validate_with_options and msgpack::parse_with_options disagreed"
    );

    let stream_default = parse_msgpack_stream(payload);
    let _ = msgpack::parse_stream_with_options(payload, opts);

    if let Ok(doc) = parsed_default {
        let stream_docs =
            stream_default.expect("msgpack::parse_stream must accept valid single MsgPack doc");
        assert_eq!(
            stream_docs.len(),
            1,
            "single valid MsgPack doc must yield 1 document in parse_stream"
        );

        let wopts = MsgPackWriteOptions {
            sort_keys: (flags & 4) != 0,
            compact_floats: (flags & 8) != 0,
            max_depth: 64,
        };
        let mut writer = MsgPackWriter::new(wopts);
        let mut out = Vec::new();
        if writer
            .write_tree(&doc.tape, Some(&doc.facts), &mut out)
            .is_ok()
            && writer.finish(&mut out).is_ok()
        {
            parse_msgpack(&out).expect("MsgPackWriter::write_tree output must re-parse");
        }
    }

    // Structured ScalarValue round-trip through MsgPackWriter.
    let wopts = MsgPackWriteOptions {
        sort_keys: (flags & 16) != 0,
        compact_floats: (flags & 32) != 0,
        max_depth: 64,
    };
    let mut writer = MsgPackWriter::new(wopts);
    let mut out = Vec::new();
    if writer.write_scalar(scalar, &mut out).is_ok() && writer.finish(&mut out).is_ok() {
        parse_msgpack(&out).expect("MsgPackWriter::write_scalar output must parse");
    }

    if let Ok(mut w) = MsgPackWriter::from_write_options(WriteOptions {
        sort_keys: (flags & 64) != 0,
        ..WriteOptions::default()
    }) {
        let mut out2 = Vec::new();
        if w.write_scalar(scalar, &mut out2).is_ok() && w.finish(&mut out2).is_ok() {
            parse_msgpack(&out2).expect("MsgPackWriter::from_write_options output must parse");
        }
    }
}

fn build_arrow_batch(
    u: &mut Unstructured<'_>,
    schema: &[LogicalType],
    dict_words: &[&[u8]],
    batch_seq: u64,
) -> VectorBatch<'static> {
    let nrows = usize::from(u8::arbitrary(u).unwrap_or(1) % 16) + 1;

    let mut bools = Vec::with_capacity(nrows);
    let mut i32s = Vec::with_capacity(nrows);
    let mut i64s = Vec::with_capacity(nrows);
    let mut u64s = Vec::with_capacity(nrows);
    let mut f64s = Vec::with_capacity(nrows);
    let mut s_views = Vec::with_capacity(nrows);
    let mut s_buf = Vec::new();
    let mut b_views = Vec::with_capacity(nrows);
    let mut b_buf = Vec::new();
    let mut dates = Vec::with_capacity(nrows);
    let mut ts = Vec::with_capacity(nrows);
    let mut decs = Vec::with_capacity(nrows);
    let mut dict_keys = Vec::with_capacity(nrows);
    let mut list_offsets = Vec::with_capacity(nrows + 1);
    let mut list_vals = Vec::new();
    let mut struct_a = Vec::with_capacity(nrows);
    let mut struct_b_views = Vec::with_capacity(nrows);
    let mut struct_b_buf = Vec::new();

    list_offsets.push(0u32);

    let mut null_map = ValidityBitmap::all_valid(nrows);
    let mut any_null = false;

    for r in 0..nrows {
        if u8::arbitrary(u).unwrap_or(1) % 5 == 0 {
            null_map.set_null(r);
            any_null = true;
        }
        bools.push(u8::from(bool::arbitrary(u).unwrap_or(false)));
        i32s.push(i32::arbitrary(u).unwrap_or(0));
        i64s.push(i64::arbitrary(u).unwrap_or(0));
        u64s.push(u64::arbitrary(u).unwrap_or(0));
        let f = match u8::arbitrary(u).unwrap_or(0) % 6 {
            0 => 0.0,
            1 => -0.0,
            2 => f64::NAN,
            3 => f64::INFINITY,
            _ => f64::from(i16::arbitrary(u).unwrap_or(0)) * 0.5,
        };
        f64s.push(f);

        let mut s = String::arbitrary(u).unwrap_or_default();
        truncate_utf8(&mut s, 24);
        let sb = s.as_bytes();
        if let Some(sv) = StringView::try_new_inline(sb) {
            s_views.push(sv);
        } else {
            let off = s_buf.len() as u32;
            s_buf.extend_from_slice(sb);
            s_views.push(StringView::new_outline(sb, 0, off));
        }

        let mut raw = Vec::<u8>::arbitrary(u).unwrap_or_default();
        raw.truncate(20);
        if let Some(bv) = StringView::try_new_inline(&raw) {
            b_views.push(bv);
        } else {
            let off = b_buf.len() as u32;
            b_buf.extend_from_slice(&raw);
            b_views.push(StringView::new_outline(&raw, 0, off));
        }

        dates.push(i32::from(i16::arbitrary(u).unwrap_or(0)));
        ts.push(i64::from(i32::arbitrary(u).unwrap_or(0)) * 1_000);
        decs.push(i128::from(i32::arbitrary(u).unwrap_or(0)));
        dict_keys.push((usize::from(u8::arbitrary(u).unwrap_or(0)) % dict_words.len()) as u16);

        let item_count = usize::from(u8::arbitrary(u).unwrap_or(0) % 4);
        for _ in 0..item_count {
            list_vals.push(i32::from(i16::arbitrary(u).unwrap_or(0)));
        }
        list_offsets.push(list_vals.len() as u32);

        struct_a.push(i32::from(i16::arbitrary(u).unwrap_or(0)));
        let mut st_s = String::arbitrary(u).unwrap_or_default();
        truncate_utf8(&mut st_s, 18);
        let stb = st_s.as_bytes();
        if let Some(sv) = StringView::try_new_inline(stb) {
            struct_b_views.push(sv);
        } else {
            let off = struct_b_buf.len() as u32;
            struct_b_buf.extend_from_slice(stb);
            struct_b_views.push(StringView::new_outline(stb, 0, off));
        }
    }

    let s_backing = if s_buf.is_empty() {
        BufferBackingList::Empty
    } else {
        BufferBackingList::One(BufferBacking::from_vec(s_buf))
    };
    let b_backing = if b_buf.is_empty() {
        BufferBackingList::Empty
    } else {
        BufferBackingList::One(BufferBacking::from_vec(b_buf))
    };
    let st_b_backing = if struct_b_buf.is_empty() {
        BufferBackingList::Empty
    } else {
        BufferBackingList::One(BufferBacking::from_vec(struct_b_buf))
    };
    let val_opt = any_null.then_some(null_map);

    let mut d_views = Vec::with_capacity(dict_words.len());
    let mut d_buf = Vec::new();
    for &w in dict_words {
        if let Some(sv) = StringView::try_new_inline(w) {
            d_views.push(sv);
        } else {
            let off = d_buf.len() as u32;
            d_buf.extend_from_slice(w);
            d_views.push(StringView::new_outline(w, 0, off));
        }
    }
    let d_backing = if d_buf.is_empty() {
        BufferBackingList::Empty
    } else {
        BufferBackingList::One(BufferBacking::from_vec(d_buf))
    };
    let dict_values = Arc::new(ColumnVector::new(
        LogicalType::Utf8,
        ColumnData::StringView {
            views: d_views,
            buffers: d_backing,
        },
    ));

    let list_col = ColumnVector::with_validity(
        schema[11].clone(),
        ColumnData::List {
            offsets: list_offsets,
            values: Box::new(ColumnVector::new(
                LogicalType::Int32,
                ColumnData::FlatI32(list_vals),
            )),
        },
        val_opt.clone(),
    );

    let struct_col = ColumnVector::with_validity(
        schema[12].clone(),
        ColumnData::Struct {
            fields: vec![
                (
                    Box::from("a"),
                    ColumnVector::new(LogicalType::Int32, ColumnData::FlatI32(struct_a)),
                ),
                (
                    Box::from("b"),
                    ColumnVector::new(
                        LogicalType::Utf8,
                        ColumnData::StringView {
                            views: struct_b_views,
                            buffers: st_b_backing,
                        },
                    ),
                ),
            ],
            len: nrows,
        },
        val_opt.clone(),
    );

    let columns = vec![
        ColumnVector::with_validity(
            LogicalType::Bool,
            ColumnData::FlatBool(bools),
            val_opt.clone(),
        ),
        ColumnVector::with_validity(
            LogicalType::Int32,
            ColumnData::FlatI32(i32s),
            val_opt.clone(),
        ),
        ColumnVector::with_validity(
            LogicalType::Int64,
            ColumnData::FlatI64(i64s),
            val_opt.clone(),
        ),
        ColumnVector::with_validity(
            LogicalType::UInt64,
            ColumnData::FlatU64(u64s),
            val_opt.clone(),
        ),
        ColumnVector::with_validity(
            LogicalType::Float64,
            ColumnData::FlatF64(f64s),
            val_opt.clone(),
        ),
        ColumnVector::with_validity(
            LogicalType::Utf8,
            ColumnData::StringView {
                views: s_views,
                buffers: s_backing,
            },
            val_opt.clone(),
        ),
        ColumnVector::with_validity(
            LogicalType::Binary,
            ColumnData::StringView {
                views: b_views,
                buffers: b_backing,
            },
            val_opt.clone(),
        ),
        ColumnVector::with_validity(
            LogicalType::Date32,
            ColumnData::FlatI32(dates),
            val_opt.clone(),
        ),
        ColumnVector::with_validity(schema[8].clone(), ColumnData::FlatI64(ts), val_opt.clone()),
        ColumnVector::with_validity(
            schema[9].clone(),
            ColumnData::FlatI128(decs),
            val_opt.clone(),
        ),
        ColumnVector::with_validity(
            schema[10].clone(),
            ColumnData::Dictionary {
                keys: DictKeys::U16(dict_keys),
                values: dict_values,
            },
            val_opt,
        ),
        list_col,
        struct_col,
        ColumnVector::new(
            LogicalType::Null,
            ColumnData::Constant {
                value: ScalarValue::Null,
                len: nrows,
            },
        ),
    ];

    let use_sel = bool::arbitrary(u).unwrap_or(false) && nrows > 1;
    let sel = if use_sel {
        let mut idx = Vec::new();
        for r in 0..nrows {
            if (r & 1) == 0 {
                idx.push(r as u32);
            }
        }
        Some(idx)
    } else {
        None
    };

    VectorBatch {
        columns,
        sel,
        raw_len: nrows,
        batch_seq,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    }
}

fn drain_file_source(
    src: &ArrowFileSource,
    max_morsels: usize,
) -> Result<usize, stury::formats::arrow::ArrowError> {
    let _ = src.arrow_schema();
    let _ = src.projected_schema();
    let _ = src.num_batches();
    let mut state = ArrowWorkerState::default();
    let mut total_rows = 0usize;
    let mut count = 0usize;
    while count < max_morsels {
        let Some(mut morsel) = src.claim_morsel() else {
            break;
        };
        let mut out = VectorBatch::new_with_schema(src.projected_schema(), 0);
        while src.read_morsel(&mut morsel, &mut state, &mut out)? {
            total_rows += out.len();
        }
        count += 1;
    }
    Ok(total_rows)
}

fn fuzz_arrow(payload: &[u8], b0: u8, b1: u8, b2: u8, u: &mut Unstructured<'_>) {
    let read_opts = ArrowReadOptions {
        projection: None,
        max_buffer_bytes: MAX_ARROW_BUFFER_BYTES,
        budget: None,
    };
    let proj_opts = ArrowReadOptions {
        projection: Some(vec![0]),
        max_buffer_bytes: MAX_ARROW_BUFFER_BYTES,
        budget: None,
    };
    let chunk_size = usize::from(b1 & 0x1F) + 1;

    // 1. Raw arbitrary bytes against Arrow IPC File, ArrowFileSource, and Stream readers.
    let shared_raw: Arc<[u8]> = Arc::from(payload);
    let _ = read_arrow_file(
        Arc::new(OwnedReadAt::new(Arc::clone(&shared_raw))),
        read_opts.clone(),
        &InlineExecutor,
        &NeverCancel,
    );
    if let Ok(src) = ArrowFileSource::from_shared(Arc::clone(&shared_raw), read_opts.clone()) {
        let _ = drain_file_source(&src, 16);
    }
    if let Ok(src) = ArrowFileSource::from_shared(shared_raw, proj_opts) {
        let _ = drain_file_source(&src, 16);
    }
    let _ = read_arrow_stream(ChunkedByteRead::new(payload, chunk_size), read_opts.clone());

    // 2. Structured ArrowBatchWriter round-trip (File + Stream, None/Lz4Frame/Zstd, dict/delta).
    let names = [
        "c_bool", "c_i32", "c_i64", "c_u64", "c_f64", "c_str", "c_bin", "c_date", "c_ts", "c_dec",
        "c_dict", "c_list", "c_struct", "c_null",
    ];
    let schema = vec![
        LogicalType::Bool,
        LogicalType::Int32,
        LogicalType::Int64,
        LogicalType::UInt64,
        LogicalType::Float64,
        LogicalType::Utf8,
        LogicalType::Binary,
        LogicalType::Date32,
        LogicalType::Timestamp64 {
            unit: TimeUnit::Microsecond,
            tz_id: 1,
        },
        LogicalType::Decimal {
            precision: 18,
            scale: 4,
        },
        LogicalType::Dict {
            key_bits: 16,
            value_type: Box::new(LogicalType::Utf8),
        },
        LogicalType::List(Box::new(LogicalType::Int32)),
        LogicalType::Struct(
            vec![
                (Box::from("a"), LogicalType::Int32),
                (Box::from("b"), LogicalType::Utf8),
            ]
            .into(),
        ),
        LogicalType::Null,
    ];

    let dict1: &[&[u8]] = &[b"alpha", b"beta", b"gamma_long_outline_dict_entry"];
    let dict2_grow: &[&[u8]] = &[
        b"alpha",
        b"beta",
        b"gamma_long_outline_dict_entry",
        b"delta",
        b"epsilon_outline_entry",
    ];
    let dict2_replace: &[&[u8]] = &[b"omega", b"sigma"];

    let batch1 = build_arrow_batch(u, &schema, dict1, 0);
    let send_second = (b0 & 1) != 0;
    let batch2 = if send_second {
        let d2 = if (b0 & 2) != 0 {
            dict2_grow
        } else {
            dict2_replace
        };
        Some(build_arrow_batch(u, &schema, d2, 1))
    } else {
        None
    };

    let expected_rows = batch1.len() + batch2.as_ref().map_or(0, VectorBatch::len);
    let compression = match b0 % 3 {
        0 => ArrowCompression::None,
        1 => ArrowCompression::Lz4Frame,
        _ => ArrowCompression::Zstd,
    };
    let alignment = if (b0 & 4) != 0 { 64 } else { 8 };
    let use_string_view = (b0 & 8) != 0;

    // 2a. Arrow IPC File round-trip.
    let file_opts = ArrowWriteOptions {
        format: ArrowFormat::File,
        compression,
        alignment,
        use_string_view,
        ..ArrowWriteOptions::default()
    };
    let mut fw = ArrowBatchWriter::new(file_opts);
    let mut file_bytes = Vec::new();
    if fw.begin(&names, &schema, &mut file_bytes).is_ok()
        && fw.write_batch(&batch1, &mut file_bytes).is_ok()
        && batch2
            .as_ref()
            .is_none_or(|b2| fw.write_batch(b2, &mut file_bytes).is_ok())
        && fw.finish(&mut file_bytes).is_ok()
    {
        let shared: Arc<[u8]> = Arc::from(file_bytes.as_slice());
        let (rd_schema, batches) = read_arrow_file(
            Arc::new(OwnedReadAt::new(Arc::clone(&shared))),
            read_opts.clone(),
            &InlineExecutor,
            &NeverCancel,
        )
        .expect("read_arrow_file must read back valid ArrowBatchWriter File output");
        assert_eq!(rd_schema.fields.len(), schema.len());
        let got_rows: usize = batches.iter().map(VectorBatch::len).sum();
        assert_eq!(
            got_rows, expected_rows,
            "Arrow File round-trip row count mismatch"
        );

        // Zero-copy ArrowFileSource with projection.
        let proj = vec![0usize, 5, 10, 12];
        let src = ArrowFileSource::from_shared(
            shared,
            ArrowReadOptions {
                projection: Some(proj.clone()),
                max_buffer_bytes: MAX_ARROW_BUFFER_BYTES,
                budget: None,
            },
        )
        .expect("ArrowFileSource::from_shared must open valid Arrow File");
        assert_eq!(src.projected_schema().len(), proj.len());
        let src_rows =
            drain_file_source(&src, 16).expect("ArrowFileSource morsel drain must succeed");
        assert_eq!(
            src_rows, expected_rows,
            "ArrowFileSource projected row count mismatch"
        );

        // Near-valid mutation stress: flip one byte in the serialized Arrow File.
        if !file_bytes.is_empty() {
            let idx = (usize::from(b2) * 31 + usize::from(b1)) % file_bytes.len();
            file_bytes[idx] ^= b2.max(1);
            let mut_shared: Arc<[u8]> = Arc::from(file_bytes.as_slice());
            let _ = read_arrow_file(
                Arc::new(OwnedReadAt::new(Arc::clone(&mut_shared))),
                read_opts.clone(),
                &InlineExecutor,
                &NeverCancel,
            );
            if let Ok(msrc) = ArrowFileSource::from_shared(mut_shared, read_opts.clone()) {
                let _ = drain_file_source(&msrc, 16);
            }
        }
    }

    // 2b. Arrow IPC Stream round-trip.
    let stream_opts = ArrowWriteOptions {
        format: ArrowFormat::Stream,
        compression,
        alignment,
        use_string_view,
        ..ArrowWriteOptions::default()
    };
    let mut sw = ArrowBatchWriter::new(stream_opts);
    let mut stream_bytes = Vec::new();
    if sw.begin(&names, &schema, &mut stream_bytes).is_ok()
        && sw.write_batch(&batch1, &mut stream_bytes).is_ok()
        && batch2
            .as_ref()
            .is_none_or(|b2| sw.write_batch(b2, &mut stream_bytes).is_ok())
        && sw.finish(&mut stream_bytes).is_ok()
    {
        let (rd_schema, batches) = read_arrow_stream(
            ChunkedByteRead::new(&stream_bytes, chunk_size),
            read_opts.clone(),
        )
        .expect("read_arrow_stream must read back valid ArrowBatchWriter Stream output");
        assert_eq!(rd_schema.fields.len(), schema.len());
        let got_rows: usize = batches.iter().map(VectorBatch::len).sum();
        assert_eq!(
            got_rows, expected_rows,
            "Arrow Stream round-trip row count mismatch"
        );

        // Near-valid mutation stress on Arrow Stream.
        if !stream_bytes.is_empty() {
            let idx = (usize::from(b1) * 17 + usize::from(b2)) % stream_bytes.len();
            stream_bytes[idx] ^= b1.max(1);
            let _ = read_arrow_stream(ChunkedByteRead::new(&stream_bytes, chunk_size), read_opts);
        }
    }
}

fn fuzz_detect(payload: &[u8], b0: u8, b1: u8, b2: u8) {
    let full = sniff_bytes(payload);
    let full_eof = sniff_bytes_with_eof(payload, true);
    assert_eq!(
        full, full_eof,
        "sniff_bytes must match sniff_bytes_with_eof(_, true)"
    );
    let _ = sniff_bytes_with_eof(payload, false);

    // Exercise PeekReader with arbitrary limit, input chunking, peek targets, and output chunking.
    let max_peek = match b0 & 7 {
        0 => 0,
        1 => 64,
        2 => DEFAULT_PEEK_BYTES,
        3 => 100_000,
        _ => usize::from(b0) * 16 + usize::from(b1 & 0x0F),
    };
    let in_chunk = usize::from(b1 >> 4) + 1;
    let out_chunk = usize::from(b2 & 0x0F) + 1;
    let peek_a = usize::from(b2 >> 4) * 8 + 1;
    let peek_b = usize::from(b0) * 4 + usize::from(b1 & 3);

    let mut pr = PeekReader::with_limit(ChunkedStdReader::new(payload, in_chunk), max_peek);

    let p1 = pr.peek(peek_a).expect("in-memory PeekReader::peek failed");
    assert_eq!(
        p1,
        &payload[..p1.len()],
        "PeekReader initial peek must match payload prefix"
    );

    let p2 = pr.peek(peek_b).expect("second PeekReader::peek failed");
    assert_eq!(
        p2,
        &payload[..p2.len()],
        "PeekReader second peek must match payload prefix"
    );

    let _ = pr.sniff().expect("PeekReader::sniff failed");

    let mut replayed = Vec::with_capacity(payload.len());
    let mut tmp = vec![0u8; out_chunk];

    // Partial read followed by another peek to exercise internal buffer draining (`self.cur > 0`).
    let first_n = pr.read(&mut tmp).expect("PeekReader::read failed");
    replayed.extend_from_slice(&tmp[..first_n]);

    let p3 = pr
        .peek(peek_a)
        .expect("PeekReader::peek after partial read failed");
    assert_eq!(
        p3,
        &payload[replayed.len()..replayed.len() + p3.len()],
        "PeekReader peek after partial read must match remaining prefix"
    );

    loop {
        let n = pr.read(&mut tmp).expect("PeekReader::read drain failed");
        if n == 0 {
            break;
        }
        replayed.extend_from_slice(&tmp[..n]);
    }
    assert_eq!(
        replayed, payload,
        "PeekReader must replay exact bytes verbatim"
    );

    // Also test default PeekReader::new + sniff parity when strictly under DEFAULT_PEEK_BYTES.
    let mut pr_def = PeekReader::new(ChunkedStdReader::new(payload, in_chunk));
    let def_sniff = pr_def.sniff().expect("default PeekReader::sniff failed");
    if payload.len() < DEFAULT_PEEK_BYTES {
        assert_eq!(
            def_sniff, full,
            "PeekReader::sniff must match sniff_bytes when full input fits inside peek limit"
        );
    }
    let mut replayed_def = Vec::with_capacity(payload.len());
    pr_def
        .read_to_end(&mut replayed_def)
        .expect("default PeekReader::read_to_end failed");
    assert_eq!(
        replayed_def, payload,
        "default PeekReader must replay exact bytes verbatim"
    );
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 4 || data.len() > MAX_FUZZ_INPUT {
        return;
    }

    let b0 = data[0];
    let b1 = data[1];
    let b2 = data[2];
    let payload = &data[3..];

    let mut u = Unstructured::new(payload);
    let mut scalar_budget = 40usize;
    let scalar = build_scalar(&mut u, 0, &mut scalar_budget);

    fuzz_cbor(payload, b0, &scalar);
    fuzz_msgpack(payload, b1, &scalar);
    fuzz_arrow(payload, b0, b1, b2, &mut u);
    fuzz_detect(payload, b0, b1, b2);
});
