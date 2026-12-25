#![no_main]

use std::sync::Arc;

use arbitrary::{Arbitrary, Unstructured};
use libfuzzer_sys::fuzz_target;
use stury::formats::json;
use stury::formats::parquet::write::{ParquetBatchWriter, ParquetWriteOptions};
use stury::formats::parquet::{CompressionCodec, read_parquet_batches};
use stury::formats::xml::cst::{parse_xml_cst, project_xml_tape};
use stury::formats::xml::write::{XmlBatchWriter, XmlWriteOptions, XmlWriter};
use stury::formats::yaml::cst::{QuotingPolicy, parse_yaml_cst, project_yaml_tape};
use stury::formats::yaml::write::{FactsPolicy, YamlBatchWriter, YamlWriteOptions, YamlWriter};
use stury::host::{ByteRead, InlineExecutor, IoError, NeverCancel, OwnedReadAt};
use stury::io::stream::{ChunkTranscoder, TextEncoding, TranscodePolicy, TranscodingReader};
use stury::model::columnar::{
    BufferBacking, BufferBackingList, ColumnData, ColumnVector, DictKeys, LogicalType, ScalarValue,
    StringView, TimeUnit, ValidityBitmap, VectorBatch,
};
use stury::model::cst::SourceBuf;
use stury::model::write::{FormatBatchWriter, FormatWriter, WriteOptions};

const MAX_FUZZ_INPUT: usize = 16_384;

fn truncate_utf8(s: &mut String, max_bytes: usize) {
    if s.len() > max_bytes {
        let mut end = max_bytes;
        while !s.is_char_boundary(end) {
            end -= 1;
        }
        s.truncate(end);
    }
}

const ALL_ENCODINGS: [TextEncoding; 7] = [
    TextEncoding::Auto,
    TextEncoding::Utf8,
    TextEncoding::Utf16Le,
    TextEncoding::Utf16Be,
    TextEncoding::Utf32Le,
    TextEncoding::Utf32Be,
    TextEncoding::Windows1252,
];

/// In-memory `ByteRead` returning at most `max_read` bytes per `read` call.
struct ChunkedSliceReader<'a> {
    data: &'a [u8],
    pos: usize,
    max_read: usize,
}

impl<'a> ChunkedSliceReader<'a> {
    fn new(data: &'a [u8], max_read: usize) -> Self {
        Self {
            data,
            pos: 0,
            max_read: max_read.max(1),
        }
    }
}

impl ByteRead for ChunkedSliceReader<'_> {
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

fn transcode_whole(
    encoding: TextEncoding,
    strip_bom: bool,
    policy: TranscodePolicy,
    input: &[u8],
) -> Result<Vec<u8>, stury::io::stream::TranscodeError> {
    let mut tx = ChunkTranscoder::new(encoding)
        .with_strip_bom(strip_bom)
        .with_policy(policy);
    let mut out = Vec::with_capacity(input.len());
    tx.push_chunk(input, &mut out)?;
    tx.finish(&mut out)?;
    Ok(out)
}

fn transcode_chunked(
    encoding: TextEncoding,
    strip_bom: bool,
    policy: TranscodePolicy,
    input: &[u8],
    chunk_size: usize,
) -> Result<Vec<u8>, stury::io::stream::TranscodeError> {
    let mut tx = ChunkTranscoder::new(encoding)
        .with_strip_bom(strip_bom)
        .with_policy(policy);
    let mut out = Vec::with_capacity(input.len());
    for chunk in input.chunks(chunk_size.max(1)) {
        tx.push_chunk(chunk, &mut out)?;
    }
    tx.finish(&mut out)?;
    Ok(out)
}

fn read_via_transcoding_reader(
    encoding: TextEncoding,
    strip_bom: bool,
    policy: TranscodePolicy,
    input: &[u8],
    in_chunk: usize,
    out_chunk: usize,
) -> Result<Vec<u8>, IoError> {
    let tx = ChunkTranscoder::new(encoding)
        .with_strip_bom(strip_bom)
        .with_policy(policy);
    let src = ChunkedSliceReader::new(input, in_chunk);
    let mut reader = TranscodingReader::with_chunk_size(src, tx, in_chunk);
    let mut out = Vec::with_capacity(input.len());
    let mut tmp = vec![0u8; out_chunk.max(1)];
    loop {
        let n = reader.read(&mut tmp)?;
        if n == 0 {
            break;
        }
        out.extend_from_slice(&tmp[..n]);
    }
    let _ = reader.detected_encoding();
    Ok(out)
}

fn fuzz_transcoders(payload: &[u8], b0: u8, b1: u8) {
    let encoding = ALL_ENCODINGS[usize::from(b0) % ALL_ENCODINGS.len()];
    let strip_bom = (b0 & 8) != 0;
    let policy = if (b0 & 16) == 0 {
        TranscodePolicy::Strict
    } else {
        TranscodePolicy::Lossy
    };
    let chunk_size = usize::from(b1 % 17) + 1;
    let out_chunk = usize::from((b1 >> 4) % 17) + 1;

    let whole = transcode_whole(encoding, strip_bom, policy, payload);
    let chunked = transcode_chunked(encoding, strip_bom, policy, payload, chunk_size);
    assert_eq!(
        whole, chunked,
        "ChunkTranscoder diverged for enc={encoding:?} strip={strip_bom} policy={policy:?} chunk={chunk_size}"
    );
    if let Ok(ref bytes) = whole {
        assert!(
            core::str::from_utf8(bytes).is_ok(),
            "ChunkTranscoder produced invalid UTF-8"
        );
    }

    // Also verify 1-byte chunks on shorter slices to split every BOM / multi-byte / surrogate boundary.
    if payload.len() <= 256 && chunk_size != 1 {
        let one = transcode_chunked(encoding, strip_bom, policy, payload, 1);
        assert_eq!(whole, one, "ChunkTranscoder diverged at chunk_size=1");
    }

    let reader_res =
        read_via_transcoding_reader(encoding, strip_bom, policy, payload, chunk_size, out_chunk);
    match (&whole, &reader_res) {
        (Ok(expected), Ok(actual)) => {
            assert_eq!(
                expected, actual,
                "TranscodingReader diverged from whole-buffer ChunkTranscoder"
            );
        }
        (Err(_), Err(IoError::Corrupt)) => {}
        (w, r) => {
            panic!("TranscodingReader result mismatch: whole={w:?}, reader={r:?}");
        }
    }
}

fn build_scalar(u: &mut Unstructured<'_>, depth: usize, budget: &mut usize) -> ScalarValue {
    if *budget == 0 {
        return ScalarValue::Null;
    }
    *budget -= 1;
    let tag = u8::arbitrary(u).unwrap_or(0);
    let max_tag = if depth >= 4 { 10 } else { 12 };
    match tag % max_tag {
        0 => ScalarValue::Null,
        1 => ScalarValue::Bool(bool::arbitrary(u).unwrap_or(false)),
        2 => ScalarValue::Int32(i32::from(i16::arbitrary(u).unwrap_or(0))),
        3 => ScalarValue::Int64(i64::from(i16::arbitrary(u).unwrap_or(0))),
        4 => ScalarValue::UInt64(u64::from(u16::arbitrary(u).unwrap_or(0))),
        5 => {
            let f = match u8::arbitrary(u).unwrap_or(0) % 6 {
                0 => 0.0,
                1 => -0.0,
                2 => f64::NAN,
                3 => f64::INFINITY,
                _ => f64::from(i16::arbitrary(u).unwrap_or(0)) * 0.25,
            };
            ScalarValue::Float64(f)
        }
        6 => {
            let mut s = String::arbitrary(u).unwrap_or_default();
            truncate_utf8(&mut s, 32);
            ScalarValue::Utf8(s)
        }
        7 => {
            let mut b = Vec::<u8>::arbitrary(u).unwrap_or_default();
            b.truncate(16);
            ScalarValue::Binary(b)
        }
        8 => ScalarValue::Date32(i32::from(i16::arbitrary(u).unwrap_or(0))),
        9 => ScalarValue::Timestamp64 {
            ticks: i64::from(i32::arbitrary(u).unwrap_or(0)),
            unit: TimeUnit::Microsecond,
            tz_id: 0,
        },
        10 => {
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
                let name = if bool::arbitrary(u).unwrap_or(true) {
                    format!("k{i}")
                } else {
                    let mut s = String::arbitrary(u).unwrap_or_default();
                    truncate_utf8(&mut s, 12);
                    s
                };
                fields.push((name.into_boxed_str(), build_scalar(u, depth + 1, budget)));
            }
            ScalarValue::Struct(fields)
        }
    }
}

fn build_fuzz_batch(
    u: &mut Unstructured<'_>,
) -> (Vec<&'static str>, Vec<LogicalType>, VectorBatch<'static>) {
    let nrows = usize::from(u8::arbitrary(u).unwrap_or(1) % 24) + 1;
    let names = vec![
        "c_bool", "c_i32", "c_i64", "c_f64", "c_str", "c_bin", "c_date", "c_dict",
    ];
    let schema = vec![
        LogicalType::Bool,
        LogicalType::Int32,
        LogicalType::Int64,
        LogicalType::Float64,
        LogicalType::Utf8,
        LogicalType::Binary,
        LogicalType::Date32,
        LogicalType::Dict {
            key_bits: 16,
            value_type: Box::new(LogicalType::Utf8),
        },
    ];

    let mut bools = Vec::with_capacity(nrows);
    let mut i32s = Vec::with_capacity(nrows);
    let mut i64s = Vec::with_capacity(nrows);
    let mut f64s = Vec::with_capacity(nrows);
    let mut s_views = Vec::with_capacity(nrows);
    let mut s_buf = Vec::new();
    let mut b_views = Vec::with_capacity(nrows);
    let mut b_buf = Vec::new();
    let mut dates = Vec::with_capacity(nrows);
    let mut dict_keys = Vec::with_capacity(nrows);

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
        let f = f64::from(i16::arbitrary(u).unwrap_or(0)) * 0.5;
        f64s.push(f);

        let mut s = String::arbitrary(u).unwrap_or_default();
        truncate_utf8(&mut s, 20);
        let sb = s.as_bytes();
        if let Some(sv) = StringView::try_new_inline(sb) {
            s_views.push(sv);
        } else {
            let off = s_buf.len() as u32;
            s_buf.extend_from_slice(sb);
            s_views.push(StringView::new_outline(sb, 0, off));
        }

        let mut raw = Vec::<u8>::arbitrary(u).unwrap_or_default();
        raw.truncate(16);
        if let Some(bv) = StringView::try_new_inline(&raw) {
            b_views.push(bv);
        } else {
            let off = b_buf.len() as u32;
            b_buf.extend_from_slice(&raw);
            b_views.push(StringView::new_outline(&raw, 0, off));
        }

        dates.push(i32::from(i16::arbitrary(u).unwrap_or(0)));
        dict_keys.push(u16::from(u8::arbitrary(u).unwrap_or(0) % 3));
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
    let val_opt = any_null.then_some(null_map);

    let dict_values = Arc::new(ColumnVector::new(
        LogicalType::Utf8,
        ColumnData::StringView {
            views: vec![
                StringView::new_inline(b"alpha"),
                StringView::new_inline(b"beta"),
                StringView::new_inline(b"gamma"),
            ],
            buffers: BufferBackingList::Empty,
        },
    ));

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
        ColumnVector::with_validity(
            schema[7].clone(),
            ColumnData::Dictionary {
                keys: DictKeys::U16(dict_keys),
                values: dict_values,
            },
            val_opt,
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

    let batch = VectorBatch {
        columns,
        sel,
        raw_len: nrows,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    (names, schema, batch)
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 4 || data.len() > MAX_FUZZ_INPUT {
        return;
    }

    let b0 = data[0];
    let b1 = data[1];
    let b2 = data[2];
    let payload = &data[3..];

    // 1. ChunkTranscoder + TranscodingReader across all encodings and chunk sizes 1..=17.
    fuzz_transcoders(payload, b0, b1);

    let base_opts = WriteOptions {
        indent: (b2 & 7).min(4),
        compact: (b2 & 8) != 0,
        sort_keys: (b2 & 16) != 0,
        ascii: (b2 & 32) != 0,
        ..WriteOptions::default()
    };

    let mut u = Unstructured::new(payload);
    let mut scalar_budget = 48usize;
    let scalar = build_scalar(&mut u, 0, &mut scalar_budget);
    let (col_names, schema, batch) = build_fuzz_batch(&mut u);
    let expected_rows = batch.len();

    // 2. YamlWriter + YamlBatchWriter.
    let yaml_opts = YamlWriteOptions {
        base: base_opts.clone(),
        quoting: if (b2 & 64) == 0 {
            QuotingPolicy::Yaml11Safe
        } else {
            QuotingPolicy::Yaml12Strict
        },
        explicit_doc_start: (b2 & 128) != 0,
        facts_policy: if (b0 & 32) == 0 {
            FactsPolicy::Drop
        } else {
            FactsPolicy::Refuse
        },
    };
    if let Ok(mut yw) = YamlWriter::with_options(yaml_opts.clone()) {
        let mut out = Vec::new();
        if yw.write_scalar(&scalar, &mut out).is_ok() && yw.finish(&mut out).is_ok() {
            if let Ok(src) = SourceBuf::from_utf8(out) {
                let _ = parse_yaml_cst(src);
            }
        }
    }
    if let Ok(tape) = json::build(payload)
        && let Ok(mut yw) = YamlWriter::with_options(yaml_opts.clone())
    {
        let mut out = Vec::new();
        let _ = yw.write_tree(&tape, None, &mut out);
        let _ = yw.finish(&mut out);
    } else if let Ok(src) = SourceBuf::from_utf8(payload.to_vec())
        && let Ok(tree) = parse_yaml_cst(src)
        && let Ok((tape, facts, _)) = project_yaml_tape(&tree)
        && let Ok(mut yw) = YamlWriter::with_options(yaml_opts.clone())
    {
        let mut out = Vec::new();
        let _ = yw.write_tree(&tape, facts.as_ref(), &mut out);
        let _ = yw.finish(&mut out);
    }
    if let Ok(mut ybw) = YamlBatchWriter::with_options(yaml_opts) {
        let mut out = Vec::new();
        if ybw.begin(&col_names, &schema, &mut out).is_ok()
            && ybw.write_batch(&batch, &mut out).is_ok()
        {
            let _ = ybw.finish(&mut out);
        }
    }

    // 3. XmlWriter + XmlBatchWriter.
    let xml_opts = XmlWriteOptions {
        base: WriteOptions {
            tab: (b0 & 64) != 0,
            ..base_opts
        },
        xml_declaration: (b0 & 128) != 0,
        root_tag: String::from("root"),
        row_tag: String::from("row"),
    };
    if let Ok(mut xw) = XmlWriter::with_options(xml_opts.clone()) {
        let mut out = Vec::new();
        if xw.write_scalar(&scalar, &mut out).is_ok() && xw.finish(&mut out).is_ok() {
            if let Ok(src) = SourceBuf::from_utf8(out) {
                let _ = parse_xml_cst(src);
            }
        }
    }
    if let Ok(src) = SourceBuf::from_utf8(payload.to_vec())
        && let Ok(tree) = parse_xml_cst(src)
        && let Ok((tape, facts, _)) = project_xml_tape(&tree)
        && let Ok(mut xw) = XmlWriter::with_options(xml_opts.clone())
    {
        let mut out = Vec::new();
        let _ = xw.write_tree(&tape, facts.as_ref(), &mut out);
        let _ = xw.finish(&mut out);
    }
    if let Ok(mut xbw) = XmlBatchWriter::with_options(xml_opts) {
        let mut out = Vec::new();
        if xbw.begin(&col_names, &schema, &mut out).is_ok()
            && xbw.write_batch(&batch, &mut out).is_ok()
        {
            let _ = xbw.finish(&mut out);
        }
    }

    // 4. ParquetBatchWriter + ParquetReader read-back verification.
    let compression = match b1 % 4 {
        0 => CompressionCodec::Uncompressed,
        1 => CompressionCodec::Snappy,
        2 => CompressionCodec::Gzip,
        _ => CompressionCodec::Zstd,
    };
    let pq_opts = ParquetWriteOptions {
        row_group_rows: usize::from((b1 >> 2) % 12) + 1,
        page_rows: usize::from((b2 >> 1) % 8) + 1,
        compression,
        dictionary_encoding: (b1 & 64) != 0,
        write_page_index: (b1 & 128) != 0,
        max_row_group_bytes: 256 * 1024,
        float32_columns: if (b2 & 1) != 0 { vec![3] } else { Vec::new() },
    };
    if let Ok(mut pw) = ParquetBatchWriter::with_options(pq_opts) {
        let mut pq_bytes = Vec::new();
        if pw.begin(&col_names, &schema, &mut pq_bytes).is_ok()
            && pw.write_batch(&batch, &mut pq_bytes).is_ok()
            && pw.finish(&mut pq_bytes).is_ok()
        {
            let reader = Arc::new(OwnedReadAt::from_vec(pq_bytes));
            let read_back =
                read_parquet_batches(reader, None, Vec::new(), &InlineExecutor, &NeverCancel)
                    .expect("ParquetReader must read back valid ParquetBatchWriter output");
            let read_rows: usize = read_back.iter().map(VectorBatch::len).sum();
            assert_eq!(
                read_rows, expected_rows,
                "ParquetBatchWriter -> ParquetReader row count mismatch"
            );
        }
    }
});
