#![no_main]

use std::sync::Arc;

use libfuzzer_sys::fuzz_target;
use stury::formats::csv::write::CsvBatchWriter;
use stury::formats::json::write::{JsonBatchWriter, JsonWriter, write_json_escaped_str};
use stury::formats::json::{self, ParseOptions};
use stury::model::columnar::{
    BufferBacking, BufferBackingList, ColumnData, ColumnVector, DictKeys, LogicalType, ScalarValue,
    StringView, TimeUnit, VARIANT_EMPTY_METADATA, ValidityBitmap, VariantColumn, VariantRef,
    VariantSubtreeEncoder, VectorBatch, variant_enc,
};
use stury::model::cst::FormatId;
use stury::model::write::{FormatBatchWriter, FormatWriter, WriteOptions};

const MAX_VARIANT_DEPTH: usize = 128;
const MAX_VARIANT_NODES: usize = 2048;

fn push_hex4(v: u16, out: &mut Vec<u8>) {
    const H: &[u8; 16] = b"0123456789abcdef";
    out.extend_from_slice(&[
        b'\\',
        b'u',
        H[((v >> 12) & 0xF) as usize],
        H[((v >> 8) & 0xF) as usize],
        H[((v >> 4) & 0xF) as usize],
        H[(v & 0xF) as usize],
    ]);
}

fn push_ctrl_ref(c: u8, out: &mut Vec<u8>) {
    match c {
        b'"' => out.extend_from_slice(b"\\\""),
        b'\\' => out.extend_from_slice(b"\\\\"),
        0x08 => out.extend_from_slice(b"\\b"),
        0x0c => out.extend_from_slice(b"\\f"),
        b'\n' => out.extend_from_slice(b"\\n"),
        b'\r' => out.extend_from_slice(b"\\r"),
        b'\t' => out.extend_from_slice(b"\\t"),
        _ => push_hex4(u16::from(c), out),
    }
}

/// Byte-by-byte scalar reference matching `write_json_escaped_str` (exercising both
/// `kern::write::find_json_escape_ascii` and `kern::write::find_json_escape_utf8`).
fn scalar_json_escape_ref(s: &[u8], ascii: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() + 2);
    out.push(b'"');
    let first_non_ascii = s.iter().position(|&b| b >= 0x80).unwrap_or(s.len());
    for &c in &s[..first_non_ascii] {
        if c < 0x20 || c == 0x7F || c == b'"' || c == b'\\' {
            push_ctrl_ref(c, &mut out);
        } else {
            out.push(c);
        }
    }
    let tail = &s[first_non_ascii..];
    if !tail.is_empty() {
        let tail_str = core::str::from_utf8(tail).ok();
        let mut i = 0usize;
        while i < tail.len() {
            let c = tail[i];
            if c < 0x80 {
                if c < 0x20 || c == 0x7F || c == b'"' || c == b'\\' {
                    push_ctrl_ref(c, &mut out);
                } else {
                    out.push(c);
                }
                i += 1;
            } else if !ascii && tail_str.is_some() {
                out.push(c);
                i += 1;
            } else if ascii && let Some(valid) = tail_str {
                let ch = valid[i..].chars().next().unwrap_or('\u{FFFD}');
                for u in ch.encode_utf16(&mut [0u16; 2]) {
                    push_hex4(*u, &mut out);
                }
                i += ch.len_utf8();
            } else {
                push_hex4(u16::from(c), &mut out);
                i += 1;
            }
        }
    }
    out.push(b'"');
    out
}

/// Byte-by-byte scalar RFC 4180 CSV field quoting reference (verifies `find_csv_special`).
fn scalar_csv_quote_ref(s: &[u8], delim: u8) -> Vec<u8> {
    let needs_quote = s
        .iter()
        .any(|&b| b == delim || b == b'"' || b == b'\n' || b == b'\r');
    if !needs_quote {
        return s.to_vec();
    }
    let mut out = Vec::with_capacity(s.len() + 2);
    out.push(b'"');
    for &b in s {
        if b == b'"' {
            out.push(b'"');
            out.push(b'"');
        } else {
            out.push(b);
        }
    }
    out.push(b'"');
    out
}

/// Iteratively checks that a decoded `VariantRef` has depth `<= max_depth` and total visited
/// nodes `<= max_nodes` so fuzz inputs cannot trigger unbounded recursion in `write_variant_ref_json`.
fn variant_within_bounds(root: VariantRef<'_>, max_depth: usize, max_nodes: usize) -> bool {
    let mut stack = vec![(root, 0usize)];
    let mut seen = 0usize;
    while let Some((v, depth)) = stack.pop() {
        if depth > max_depth {
            return false;
        }
        seen += 1;
        if seen > max_nodes {
            return false;
        }
        match v {
            VariantRef::Array(arr) => {
                if arr.len() > max_nodes {
                    return false;
                }
                for i in 0..arr.len() {
                    if let Some(elem) = arr.get(i) {
                        stack.push((elem, depth + 1));
                    }
                }
            }
            VariantRef::Object(obj) => {
                if obj.len() > max_nodes {
                    return false;
                }
                for i in 0..obj.len() {
                    if let Some((_, val)) = obj.get_at(i) {
                        stack.push((val, depth + 1));
                    }
                }
            }
            _ => {}
        }
    }
    true
}

/// Builds a valid, bounded-depth (`<= 64`) Parquet VARIANT v1 `(metadata, value)` pair driven by
/// `bytes`, exercising primitives, arrays, objects, and nested containers.
fn build_bounded_variant(bytes: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    let mut enc = VariantSubtreeEncoder::new();
    enc.reset(false);
    let mut depth = 0usize;
    let mut open_kinds: Vec<bool> = Vec::new();
    let max_depth = 64usize;

    let mut i = 0usize;
    let push_key_if_obj = |enc: &mut VariantSubtreeEncoder, open_kinds: &[bool], tag: u8| {
        if open_kinds.last().copied() == Some(true) {
            let k = [b'k', b'0' + (tag & 7)];
            enc.push_key(&k);
        }
    };

    if !enc.open_container(true) {
        return None;
    }
    open_kinds.push(true);
    depth += 1;

    while i < bytes.len() && i < 128 {
        let op = bytes[i];
        i += 1;
        match op & 7 {
            0 if depth < max_depth => {
                push_key_if_obj(&mut enc, &open_kinds, op >> 3);
                let is_obj = (op & 8) != 0;
                if enc.open_container(is_obj) {
                    open_kinds.push(is_obj);
                    depth += 1;
                }
            }
            1 if depth > 1 => {
                if enc.close_container() {
                    open_kinds.pop();
                    depth -= 1;
                }
            }
            2 => {
                push_key_if_obj(&mut enc, &open_kinds, op >> 3);
                enc.push_i64(i64::from(op as i8) * 100);
            }
            3 => {
                push_key_if_obj(&mut enc, &open_kinds, op >> 3);
                let end = (i + ((op >> 3) as usize & 15)).min(bytes.len());
                let slice = &bytes[i..end];
                enc.push_scalar_with(|out| variant_enc::encode_str(out, slice));
                i = end;
            }
            4 => {
                push_key_if_obj(&mut enc, &open_kinds, op >> 3);
                let end = (i + ((op >> 3) as usize & 7)).min(bytes.len());
                let slice = &bytes[i..end];
                enc.push_scalar_with(|out| variant_enc::encode_binary(out, slice));
                i = end;
            }
            5 => {
                push_key_if_obj(&mut enc, &open_kinds, op >> 3);
                enc.push_scalar_with(|out| {
                    variant_enc::encode_decimal(out, i128::from(op) * 105, 10, 2)
                });
            }
            6 => {
                push_key_if_obj(&mut enc, &open_kinds, op >> 3);
                enc.push_scalar_with(|out| variant_enc::encode_bool(out, (op & 8) != 0));
            }
            _ => {
                push_key_if_obj(&mut enc, &open_kinds, op >> 3);
                enc.push_scalar_with(variant_enc::encode_null);
            }
        }
    }
    while depth > 0 {
        if !enc.close_container() {
            return None;
        }
        depth -= 1;
    }

    let mut meta = Vec::new();
    let mut val = Vec::new();
    enc.finish_into(&mut meta, &mut val).then_some((meta, val))
}

fn frame_variant(meta: &[u8], val: &[u8]) -> Vec<u8> {
    let mut framed = Vec::with_capacity(4 + meta.len() + val.len());
    framed.extend_from_slice(&(meta.len() as u32).to_le_bytes());
    framed.extend_from_slice(meta);
    framed.extend_from_slice(val);
    framed
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 2 || data.len() > 8192 {
        return;
    }

    let b0 = data[0];
    let b1 = data[1];
    let payload = &data[2..];

    // 1. SIMD vs scalar parity for `write_json_escaped_str` (covers both
    //    `kern::write::find_json_escape_ascii` and `kern::write::find_json_escape_utf8`).
    for ascii in [false, true] {
        let mut simd_out = Vec::new();
        write_json_escaped_str(payload, ascii, &mut simd_out);
        let ref_out = scalar_json_escape_ref(payload, ascii);
        assert_eq!(
            simd_out,
            ref_out,
            "write_json_escaped_str SIMD vs scalar drift (ascii={ascii}, len={})",
            payload.len()
        );
    }

    // 2. SIMD vs scalar parity for `CsvBatchWriter` RFC 4180 quoting (`find_csv_special`).
    let csv_delim = match b0 & 3 {
        0 => b',',
        1 => b'\t',
        2 => b';',
        _ => b'|',
    };
    {
        let mut csv_w = CsvBatchWriter::new(
            FormatId::Csv,
            WriteOptions {
                delimiter: Some(csv_delim),
                write_header: false,
                ..WriteOptions::default()
            },
        )
        .unwrap();
        let sv = StringView::try_new_inline(payload)
            .unwrap_or_else(|| StringView::new_outline(payload, 0, 0));
        let bufs = if payload.len() <= 12 {
            BufferBackingList::Empty
        } else {
            BufferBackingList::One(BufferBacking::from_vec(payload.to_vec()))
        };
        let batch = VectorBatch {
            columns: vec![ColumnVector::new(
                LogicalType::Utf8,
                ColumnData::StringView {
                    views: vec![sv],
                    buffers: bufs,
                },
            )],
            sel: None,
            raw_len: 1,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        let mut csv_out = Vec::new();
        csv_w
            .begin(&["s"], &[LogicalType::Utf8], &mut csv_out)
            .unwrap();
        csv_w.write_batch(&batch, &mut csv_out).unwrap();
        csv_w.finish(&mut csv_out).unwrap();
        let mut exp = scalar_csv_quote_ref(payload, csv_delim);
        exp.push(b'\n');
        assert_eq!(
            csv_out, exp,
            "CsvBatchWriter RFC 4180 quoting mismatch (delim={csv_delim})"
        );
    }

    // 3. `JsonWriter` (non-strict `KeyDedupTable` path) over both raw JSON input and a
    //    synthetic duplicate-key JSON object derived from `payload`.
    let json_fmt = match (b0 >> 2) & 3 {
        0 => FormatId::Json,
        1 => FormatId::Ndjson,
        _ => FormatId::Rfc7464,
    };
    let opts = WriteOptions {
        indent: (b0 >> 4) & 7,
        tab: json_fmt == FormatId::Json && (b0 & 0x80) != 0,
        compact: (b1 & 1) != 0,
        sort_keys: (b1 & 2) != 0,
        ascii: (b1 & 4) != 0,
        raw_output: (b1 & 8) != 0,
        join_output: false,
        nul_terminated: false,
        color: (b1 & 16) != 0,
        allow_non_finite: (b1 & 32) != 0,
        ..WriteOptions::default()
    };

    if let Ok(tape) = json::build_with_options(
        payload,
        ParseOptions {
            max_depth: 128,
            ..ParseOptions::default()
        },
    ) && let Ok(mut w) = JsonWriter::new(json_fmt, opts.clone())
    {
        let mut out = Vec::new();
        if w.write_tree(&tape, None, &mut out).is_ok()
            && w.finish(&mut out).is_ok()
            && json_fmt == FormatId::Json
            && !opts.color
            && !opts.raw_output
            && !opts.allow_non_finite
        {
            assert!(
                json::validate(&out).is_ok(),
                "JsonWriter emitted invalid JSON for valid tape"
            );
        }
    }

    // Synthetic duplicate-key object to guarantee `KeyDedupTable` exercise on every iteration.
    {
        let mut dup_json = Vec::with_capacity(payload.len().min(64) * 3 + 64);
        dup_json.extend_from_slice(b"{\"k\":1,\"k\":2,\"");
        let mut esc = Vec::new();
        write_json_escaped_str(&payload[..payload.len().min(32)], false, &mut esc);
        // Strip outer quotes from `esc` and insert twice as duplicate keys.
        let inner = &esc[1..esc.len() - 1];
        dup_json.extend_from_slice(inner);
        dup_json.extend_from_slice(b"\":true,\"");
        dup_json.extend_from_slice(inner);
        dup_json.extend_from_slice(b"\":false,\"z\":3}");

        if let Ok(tape) = json::build(&dup_json)
            && let Ok(mut w) = JsonWriter::new(FormatId::Json, opts.clone())
        {
            let mut out = Vec::new();
            if w.write_tree(&tape, None, &mut out).is_ok()
                && w.finish(&mut out).is_ok()
                && !opts.color
                && !opts.raw_output
                && !opts.allow_non_finite
            {
                assert!(
                    json::validate(&out).is_ok(),
                    "JsonWriter dedup path emitted invalid JSON"
                );
            }
        }
    }

    // 4. Bounded-depth `write_variant_ref_json` via `JsonWriter::write_scalar` (both structured
    //    depth <= 64 and raw fuzz VariantRef verified iteratively to depth <= 128).
    let struct_variant = build_bounded_variant(payload);
    if let Some((ref meta, ref val)) = struct_variant {
        let framed = frame_variant(meta, val);
        if let Ok(mut w) = JsonWriter::new(FormatId::Json, opts.clone()) {
            let mut out = Vec::new();
            if w.write_scalar(&ScalarValue::Variant(framed), &mut out)
                .is_ok()
                && w.finish(&mut out).is_ok()
                && !opts.color
                && !opts.raw_output
                && !opts.allow_non_finite
            {
                assert!(
                    json::validate(&out).is_ok(),
                    "JsonWriter(Variant) emitted invalid JSON"
                );
            }
        }
    }
    if payload.len() >= 2 {
        let split = (payload[0] as usize).min(payload.len() - 1);
        let (raw_meta, raw_val) = if (b1 & 64) != 0 {
            (VARIANT_EMPTY_METADATA.as_slice(), &payload[1..])
        } else {
            (&payload[1..=split], &payload[split + 1..])
        };
        if let Some(vref) = VariantRef::decode(raw_meta, raw_val)
            && variant_within_bounds(vref, MAX_VARIANT_DEPTH, MAX_VARIANT_NODES)
        {
            let framed = frame_variant(raw_meta, raw_val);
            if let Ok(mut w) = JsonWriter::new(FormatId::Json, opts.clone()) {
                let mut out = Vec::new();
                let _ = w.write_scalar(&ScalarValue::Variant(framed), &mut out);
                let _ = w.finish(&mut out);
            }
        }
    }

    // 5. `JsonBatchWriter` and `CsvBatchWriter` over a rich multi-type columnar `VectorBatch`
    //    (FlatI32/I64/U64/F64/Bool/Date32/Timestamp64/Decimal, StringView, Binary, Dictionary,
    //    Constant, bounded Variant, NULLs, and optional selection vector).
    let sample_str = &payload[..payload.len().min(64)];
    let sv0 = StringView::try_new_inline(sample_str)
        .unwrap_or_else(|| StringView::new_outline(sample_str, 0, 0));
    let sv1 = StringView::new_inline(b"row1");
    let sv2 = StringView::new_inline(b"row2");
    let str_bufs = if sample_str.len() <= 12 {
        BufferBackingList::Empty
    } else {
        BufferBackingList::One(BufferBacking::from_vec(sample_str.to_vec()))
    };

    let mut val_map = ValidityBitmap::all_valid(3);
    val_map.set_null(2);

    let dict_vals = Arc::new(ColumnVector::new(
        LogicalType::Utf8,
        ColumnData::StringView {
            views: vec![
                StringView::new_inline(b"cat_a"),
                StringView::new_inline(b"cat_b"),
            ],
            buffers: BufferBackingList::Empty,
        },
    ));
    let dict_col = ColumnVector::with_validity(
        LogicalType::Dict {
            key_bits: 16,
            value_type: Box::new(LogicalType::Utf8),
        },
        ColumnData::Dictionary {
            keys: DictKeys::U16(vec![0, 1, 0]),
            values: dict_vals,
        },
        Some(val_map.clone()),
    );

    let (v_meta, v_bytes) = struct_variant.unwrap_or_else(|| {
        let mut raw = Vec::new();
        variant_enc::encode_i64(&mut raw, 7);
        (VARIANT_EMPTY_METADATA.to_vec(), raw)
    });
    let v_view = StringView::try_new_inline(&v_bytes)
        .unwrap_or_else(|| StringView::new_outline(&v_bytes, 0, 0));
    let v_bufs = if v_bytes.len() <= 12 {
        BufferBackingList::Empty
    } else {
        BufferBackingList::One(BufferBacking::from_vec(v_bytes))
    };
    let var_col = ColumnVector::new(
        LogicalType::Variant,
        ColumnData::Variant(Box::new(VariantColumn::from_parts(
            Arc::<[u8]>::from(v_meta),
            vec![v_view, VariantColumn::null_view(), v_view],
            v_bufs,
        ))),
    );

    let ts_ty = LogicalType::Timestamp64 {
        unit: TimeUnit::Microsecond,
        tz_id: 0,
    };
    let dec_ty = LogicalType::Decimal {
        precision: 10,
        scale: 2,
    };
    let schema = vec![
        LogicalType::Int64,
        LogicalType::Float64,
        dec_ty.clone(),
        LogicalType::Date32,
        ts_ty.clone(),
        LogicalType::Bool,
        LogicalType::Utf8,
        LogicalType::Dict {
            key_bits: 16,
            value_type: Box::new(LogicalType::Utf8),
        },
        LogicalType::Int64,
        LogicalType::Variant,
    ];
    let col_names = ["i", "f", "dec", "dt", "ts", "ok", "s", "cat", "cst", "var"];
    let sel = ((b1 & 128) != 0).then(|| vec![0u32, 2u32]);
    let batch = VectorBatch {
        columns: vec![
            ColumnVector::with_validity(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![1, -42, 0]),
                Some(val_map.clone()),
            ),
            ColumnVector::with_validity(
                LogicalType::Float64,
                ColumnData::FlatF64(vec![1.5, -0.0, f64::NAN]),
                Some(val_map.clone()),
            ),
            ColumnVector::with_validity(
                dec_ty,
                ColumnData::FlatI128(vec![1050, -25, 0]),
                Some(val_map.clone()),
            ),
            ColumnVector::new(
                LogicalType::Date32,
                ColumnData::FlatI32(vec![20_000, 0, -1]),
            ),
            ColumnVector::new(
                ts_ty,
                ColumnData::FlatI64(vec![1_720_051_200_000_000, 0, -1_000_000]),
            ),
            ColumnVector::new(LogicalType::Bool, ColumnData::FlatBool(vec![1, 0, 1])),
            ColumnVector::with_validity(
                LogicalType::Utf8,
                ColumnData::StringView {
                    views: vec![sv0, sv1, sv2],
                    buffers: str_bufs,
                },
                Some(val_map),
            ),
            dict_col,
            ColumnVector::new(
                LogicalType::Int64,
                ColumnData::Constant {
                    value: ScalarValue::Int64(99),
                    len: 3,
                },
            ),
            var_col,
        ],
        sel,
        raw_len: 3,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };

    if let Ok(mut jbw) = JsonBatchWriter::new(json_fmt, opts.clone()) {
        let mut out = Vec::new();
        if jbw.begin(&col_names, &schema, &mut out).is_ok()
            && jbw.write_batch(&batch, &mut out).is_ok()
            && jbw.finish(&mut out).is_ok()
            && json_fmt == FormatId::Ndjson
            && !opts.color
            && !opts.allow_non_finite
        {
            for line in out.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
                assert!(
                    json::validate(line).is_ok(),
                    "JsonBatchWriter emitted invalid NDJSON line"
                );
            }
        }
    }

    if let Ok(mut cbw) = CsvBatchWriter::new(
        if (b0 & 1) == 0 {
            FormatId::Csv
        } else {
            FormatId::Tsv
        },
        WriteOptions {
            delimiter: Some(csv_delim),
            write_header: (b1 & 2) != 0,
            ..WriteOptions::default()
        },
    ) {
        let mut out = Vec::new();
        let _ = cbw.begin(&col_names, &schema, &mut out);
        let _ = cbw.write_batch(&batch, &mut out);
        let _ = cbw.finish(&mut out);
    }
});
