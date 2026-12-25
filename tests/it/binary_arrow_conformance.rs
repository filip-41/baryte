//! Comprehensive conformance, round-trip, zero-copy, parallel SQL `TableSource`, differential
//! Odin `stury`, and adversarial DoS tests for Binary Formats (`cbor`, `msgpack`), Zero-Dep
//! Arrow IPC (`arrow`), and Non-Draining Format Sniffer (`detect`).

use std::error::Error;
use std::io::{Cursor, Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use stury::engine::{EngineError, MorselSource, PipelineGraph};
use stury::formats::arrow::{
    ArrowBatchWriter, ArrowCompression, ArrowDictEncoding, ArrowError, ArrowField, ArrowFileSource,
    ArrowFormat, ArrowReadOptions, ArrowSchema, ArrowStreamReader, ArrowType, ArrowWriteOptions,
    read_arrow_file, read_arrow_stream, write_arrow_file, write_arrow_stream,
};
use stury::formats::cbor::{
    self, CborError, CborOptions, CborWriteOptions, CborWriter, encode_cbor_float_deterministic,
    f16_to_f64_bits, f64_to_f16_rne,
};
use stury::formats::detect::{
    CompressionKind, PeekReader, SniffConfidence, TextEncoding, sniff_bytes, sniff_bytes_with_eof,
};
use stury::formats::make_batch_writer;
use stury::formats::msgpack::{
    self, MsgPackError, MsgPackOptions, MsgPackWriteOptions, MsgPackWriter,
};
use stury::host::{
    CancelToken, Executor, InlineExecutor, IoError, NeverCancel, NoopClock, OwnedReadAt, ReadAt,
    ThreadPoolExecutor,
};
use stury::lang::sql::TableSchema;
use stury::model::columnar::{
    BufferBacking, BufferBackingList, ColumnData, ColumnVector, DictKeys, LogicalType, OwnedBatch,
    ScalarValue, ScanPredicate, StringView, TimeUnit, ValidityBitmap, VectorBatch,
    eval_column_predicate,
};
use stury::model::facts::{FactKind, TreeFacts};
use stury::model::format::FormatId;
use stury::model::write::{FormatBatchWriter, FormatWriter, WriteOptions};
use stury::model::{NodeKind, NodeRole, TreeTape};
use stury::ops::query::{QueryEngine, TableSource};

const ODIN_STURY: &str = "/Users/filip/Projects/stury/build/stury";

fn run_odin_stury(args: &[&str], input: &[u8]) -> Option<Vec<u8>> {
    if !Path::new(ODIN_STURY).exists() {
        return None;
    }
    let mut child = Command::new(ODIN_STURY)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn odin stury");
    child.stdin.as_mut().unwrap().write_all(input).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "odin stury {:?} failed: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
    Some(out.stdout)
}

fn hex(s: &str) -> Vec<u8> {
    let clean: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    assert_eq!(clean.len() % 2, 0);
    (0..clean.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&clean[i..i + 2], 16).unwrap())
        .collect()
}

fn node_str<'a>(tape: &'a TreeTape<'a>, idx: usize) -> &'a str {
    std::str::from_utf8(tape.raw_bytes(tape.nodes()[idx]).unwrap()).unwrap()
}

fn node_bytes<'a>(tape: &'a TreeTape<'a>, idx: usize) -> &'a [u8] {
    tape.raw_bytes(tape.nodes()[idx]).unwrap()
}

fn cbor_tags(facts: &TreeFacts, idx: u32) -> Vec<u64> {
    facts
        .facts_for(idx)
        .iter()
        .filter_map(|e| match e.kind {
            FactKind::CborTag(t) => Some(t),
            _ => None,
        })
        .collect()
}

fn make_sv_col(vals: &[Option<&str>]) -> ColumnVector<'static> {
    let mut views = Vec::with_capacity(vals.len());
    let mut outline = Vec::new();
    let mut bm = ValidityBitmap::with_capacity(vals.len());
    let mut has_null = false;
    for v in vals {
        match v {
            None => {
                has_null = true;
                bm.push(false);
                views.push(StringView::new_inline(&[]));
            }
            Some(s) => {
                bm.push(true);
                let b = s.as_bytes();
                if b.len() <= 12 {
                    views.push(StringView::new_inline(b));
                } else {
                    let off = outline.len() as u32;
                    outline.extend_from_slice(b);
                    views.push(StringView::new_outline(b, 0, off));
                }
            }
        }
    }
    let mut buffers = BufferBackingList::new();
    if !outline.is_empty() {
        let _ = buffers.push(BufferBacking::from_vec(outline));
    }
    ColumnVector::with_validity(
        LogicalType::Utf8,
        ColumnData::StringView { views, buffers },
        has_null.then_some(bm),
    )
}

fn make_bin_col(vals: &[Option<&[u8]>]) -> ColumnVector<'static> {
    let mut views = Vec::with_capacity(vals.len());
    let mut outline = Vec::new();
    let mut bm = ValidityBitmap::with_capacity(vals.len());
    let mut has_null = false;
    for v in vals {
        match v {
            None => {
                has_null = true;
                bm.push(false);
                views.push(StringView::new_inline(&[]));
            }
            Some(b) => {
                bm.push(true);
                if b.len() <= 12 {
                    views.push(StringView::new_inline(b));
                } else {
                    let off = outline.len() as u32;
                    outline.extend_from_slice(b);
                    views.push(StringView::new_outline(b, 0, off));
                }
            }
        }
    }
    let mut buffers = BufferBackingList::new();
    if !outline.is_empty() {
        let _ = buffers.push(BufferBacking::from_vec(outline));
    }
    ColumnVector::with_validity(
        LogicalType::Binary,
        ColumnData::StringView { views, buffers },
        has_null.then_some(bm),
    )
}

fn collect_rows(batches: &[OwnedBatch]) -> Vec<Vec<ScalarValue>> {
    let mut out = Vec::new();
    for b in batches {
        for r in 0..b.len() {
            out.push(b.columns.iter().map(|c| c.slice_row_scalar(r)).collect());
        }
    }
    out
}

// =================================================================================================
// 1. CBOR (RFC 8949) CONFORMANCE, EDGE VECTORS, F16, TAGS, DETERMINISTIC WRITER, DOS, ODIN DIFF
// =================================================================================================

#[test]
fn cbor_rfc8949_appendix_a_vectors_and_f16() {
    let int_cases: &[(&str, i64)] = &[
        ("00", 0),
        ("01", 1),
        ("0a", 10),
        ("17", 23),
        ("18 18", 24),
        ("18 19", 25),
        ("18 64", 100),
        ("19 03 e8", 1000),
        ("1a 00 0f 42 40", 1_000_000),
        ("1b 00 00 00 e8 d4 a5 10 00", 1_000_000_000_000),
        ("20", -1),
        ("29", -10),
        ("38 63", -100),
        ("39 03 e7", -1000),
        ("3b 7f ff ff ff ff ff ff ff", i64::MIN),
    ];
    for &(h, expected) in int_cases {
        let raw = hex(h);
        let doc = cbor::parse(&raw).unwrap_or_else(|e| panic!("failed {h}: {e}"));
        let n = doc.tape.nodes()[0];
        assert_eq!(n.kind(), Some(NodeKind::Int), "case {h}");
        assert_eq!(n.lo() as i64, expected, "case {h}");
        let re = cbor::to_bytes(&doc.tape, Some(&doc.facts), true).unwrap();
        assert_eq!(re, raw, "deterministic round-trip mismatch on {h}");
    }

    // u64::MAX and -2^64 (below i64::MIN).
    let umax_raw = hex("1b ff ff ff ff ff ff ff ff");
    let umax = cbor::parse(&umax_raw).unwrap();
    assert_eq!(umax.tape.nodes()[0].kind(), Some(NodeKind::Uint));
    assert_eq!(umax.tape.nodes()[0].lo(), u64::MAX);
    assert_eq!(
        cbor::to_bytes(&umax.tape, Some(&umax.facts), true).unwrap(),
        umax_raw
    );

    let nmin_raw = hex("3b ff ff ff ff ff ff ff ff");
    let nmin = cbor::parse(&nmin_raw).unwrap();
    assert_eq!(nmin.tape.nodes()[0].kind(), Some(NodeKind::Number));
    assert_eq!(node_str(&nmin.tape, 0), "-18446744073709551616");

    // IEEE-754 f16 edge cases (RFC 8949 Appendix A).
    let f16_cases: &[(u16, f64)] = &[
        (0x0000, 0.0),
        (0x8000, -0.0),
        (0x0001, 5.960_464_477_539_063e-8), // min positive subnormal 2^-24
        (0x03FF, 6.097_555_160_522_461e-5), // max subnormal
        (0x0400, 6.103_515_625e-5),         // min normal 2^-14
        (0x3C00, 1.0),
        (0x3E00, 1.5),
        (0x7BFF, 65504.0),
        (0xC400, -4.0),
        (0x7C00, f64::INFINITY),
        (0xFC00, f64::NEG_INFINITY),
    ];
    for &(bits, val) in f16_cases {
        let decoded = f64::from_bits(f16_to_f64_bits(bits));
        assert_eq!(decoded.to_bits(), val.to_bits(), "f16 decode {bits:#06x}");
        assert_eq!(f64_to_f16_rne(val.to_bits()), bits, "f16 encode {val}");
        let wire = [0xF9, (bits >> 8) as u8, bits as u8];
        let doc = cbor::parse(&wire).unwrap();
        assert_eq!(doc.tape.nodes()[0].lo(), val.to_bits());
        assert_eq!(
            cbor::to_bytes(&doc.tape, Some(&doc.facts), true).unwrap(),
            wire
        );
    }
    // f16 NaN canonicalizes to 0x7E00 in deterministic encoding; 1.1 uses f64 (9 bytes).
    let nan_raw = hex("f9 7e 01");
    let nan_doc = cbor::parse(&nan_raw).unwrap();
    assert!(f64::from_bits(nan_doc.tape.nodes()[0].lo()).is_nan());
    assert_eq!(
        cbor::to_bytes(&nan_doc.tape, Some(&nan_doc.facts), true).unwrap(),
        hex("f9 7e 00")
    );
    let mut enc = Vec::new();
    encode_cbor_float_deterministic(1.1, &mut enc);
    assert_eq!(enc[0], 0xFB);
    assert_eq!(enc.len(), 9);
    // RNE tie-to-even: 1.0 + 2^-11 (exact halfway between 0x3C00 and 0x3C01) rounds to even 0x3C00.
    assert_eq!(f64_to_f16_rne((1.0 + 2.0f64.powi(-11)).to_bits()), 0x3C00);
    // 1.0 + 3*2^-11 (exact halfway between 0x3C01 and 0x3C02) rounds to even 0x3C02.
    assert_eq!(
        f64_to_f16_rne((1.0 + 3.0 * 2.0f64.powi(-11)).to_bits()),
        0x3C02
    );
}

#[test]
fn cbor_tags_indefinite_non_string_keys_multidoc_and_deterministic_writer() {
    // Tag 0: RFC 3339 date-time (incl. leap second :60).
    let t0 = hex("c0 74 32 30 31 33 2d 30 33 2d 32 31 54 32 30 3a 30 34 3a 30 30 5a");
    let d0 = cbor::parse(&t0).unwrap();
    assert_eq!(d0.tape.nodes()[0].kind(), Some(NodeKind::Timestamp64));
    assert_eq!(cbor_tags(&d0.facts, 0), vec![0]);

    let leap = hex("c0 74 32 30 31 36 2d 31 32 2d 33 31 54 32 33 3a 35 39 3a 36 30 5a");
    let dl = cbor::parse(&leap).unwrap();
    assert_eq!(dl.tape.nodes()[0].kind(), Some(NodeKind::Timestamp64));

    // Tag 1: epoch integer + fractional float.
    let t1_int = hex("c1 1a 51 4b 67 b0");
    let d1 = cbor::parse(&t1_int).unwrap();
    assert_eq!(d1.tape.nodes()[0].kind(), Some(NodeKind::Timestamp64));
    assert_eq!(
        d1.tape.nodes()[0].lo() as i64,
        1_363_896_240i64 * 1_000_000_000
    );

    let t1_flt = hex("c1 fb 41 d4 52 d9 ec 20 00 00");
    let d1f = cbor::parse(&t1_flt).unwrap();
    assert_eq!(d1f.tape.nodes()[0].kind(), Some(NodeKind::Timestamp64));

    // Tag 2/3: bignums (including empty h'' -> -1 and > u64::MAX).
    let t2 = hex("c2 49 01 00 00 00 00 00 00 00 00");
    let d2 = cbor::parse(&t2).unwrap();
    assert_eq!(node_str(&d2.tape, 0), "18446744073709551616");
    assert!(
        d2.facts
            .facts_for(0)
            .iter()
            .any(|e| matches!(e.kind, FactKind::RawBigInt(_)))
    );
    assert_eq!(cbor::to_bytes(&d2.tape, Some(&d2.facts), true).unwrap(), t2);

    let t3_empty = hex("c3 40");
    let d3e = cbor::parse(&t3_empty).unwrap();
    assert_eq!(node_str(&d3e.tape, 0), "-1");

    // Tag 4: decimal fraction [exp=-2, mant=27315] -> 273.15.
    let t4 = hex("c4 82 21 19 6a b3");
    let d4 = cbor::parse(&t4).unwrap();
    assert_eq!(d4.tape.nodes()[0].kind(), Some(NodeKind::Decimal64));
    assert!(
        d4.facts
            .facts_for(0)
            .iter()
            .any(|e| matches!(e.kind, FactKind::RawDecimal(_)))
    );
    assert_eq!(cbor::to_bytes(&d4.tape, Some(&d4.facts), true).unwrap(), t4);

    // Tag 24: embedded CBOR (valid passes, invalid inner CBOR fails).
    let t24_ok = hex("d8 18 43 82 01 02");
    let d24 = cbor::parse(&t24_ok).unwrap();
    assert_eq!(d24.tape.nodes()[0].kind(), Some(NodeKind::Bytes));
    assert_eq!(node_bytes(&d24.tape, 0), &[0x82, 0x01, 0x02]);
    assert_eq!(cbor_tags(&d24.facts, 0), vec![24]);

    let t24_bad = hex("d8 18 42 82 01");
    assert!(matches!(
        cbor::parse(&t24_bad),
        Err(CborError::InvalidTagContent(_, _))
    ));

    // Nested tag chain: Tag 55799 wrapping Tag 0.
    let mut t55799 = hex("d9 d9 f7");
    t55799.extend_from_slice(&t0);
    let d55 = cbor::parse(&t55799).unwrap();
    assert_eq!(cbor_tags(&d55.facts, 0), vec![55799, 0]);

    // Indefinite byte string, UTF-8 string, array, map.
    let indef_bytes = hex("5f 42 01 02 43 03 04 05 ff");
    let dib = cbor::parse(&indef_bytes).unwrap();
    assert_eq!(node_bytes(&dib.tape, 0), &[1, 2, 3, 4, 5]);

    let indef_str = hex("7f 65 73 74 72 65 61 64 6d 69 6e 67 ff");
    let dis = cbor::parse(&indef_str).unwrap();
    assert_eq!(node_str(&dis.tape, 0), "streaming");

    // UTF-8 split across indefinite text chunks MUST be rejected per RFC 8949 §3.2.3.
    let bad_utf8_chunk = hex("7f 61 c3 61 bc ff");
    assert!(matches!(
        cbor::parse(&bad_utf8_chunk),
        Err(CborError::InvalidUtf8(_))
    ));

    // Non-string map keys: integer key & array key (containers use NodeRole::Value per TapeSink).
    let non_str_map = hex("a2 01 61 61 82 02 03 61 62");
    let dmap = cbor::parse(&non_str_map).unwrap();
    assert_eq!(dmap.tape.nodes()[0].kind(), Some(NodeKind::Object));
    assert_eq!(dmap.tape.nodes()[1].role(), Some(NodeRole::Key));
    assert_eq!(dmap.tape.nodes()[3].kind(), Some(NodeKind::Array));
    assert_eq!(dmap.tape.nodes()[3].role(), Some(NodeRole::Value));
    assert_eq!(
        cbor::to_bytes(&dmap.tape, Some(&dmap.facts), true).unwrap(),
        non_str_map
    );

    // Multi-document stream (RFC 8742).
    let seq = hex("01 62 68 69 81 02");
    let docs = cbor::parse_stream(&seq).unwrap();
    assert_eq!(docs.len(), 3);
    assert_eq!(docs[0].tape.nodes()[0].lo() as i64, 1);
    assert_eq!(node_str(&docs[1].tape, 0), "hi");
    assert_eq!(docs[2].tape.nodes()[1].lo() as i64, 2);

    // Deterministic §4.2.1 sorting + duplicate-key rejection via FormatWriter::write_tree.
    let unsorted = hex("a3 62 7a 7a 01 61 61 02 62 61 61 03"); // {"zz":1,"a":2,"aa":3}
    let du = cbor::parse(&unsorted).unwrap();
    let mut out = Vec::new();
    let mut w = CborWriter::new(CborWriteOptions {
        deterministic: true,
        ..CborWriteOptions::default()
    });
    w.write_tree(&du.tape, Some(&du.facts), &mut out).unwrap();
    w.finish(&mut out).unwrap();
    // Bytewise lexicographical order of encoded keys: 0x61 "a" < 0x62 "aa" < 0x62 "zz".
    assert_eq!(out, hex("a3 61 61 02 62 61 61 03 62 7a 7a 01"));

    // Duplicate key rejected in deterministic mode.
    let dup = hex("a2 61 6b 01 61 6b 02"); // {"k":1,"k":2}
    let ddup = cbor::parse(&dup).unwrap();
    let mut dup_out = Vec::new();
    let mut wd = CborWriter::new(CborWriteOptions {
        deterministic: true,
        ..CborWriteOptions::default()
    });
    assert!(
        wd.write_tree(&ddup.tape, Some(&ddup.facts), &mut dup_out)
            .is_err()
    );

    // Non-deterministic writer preserves original key order and tag facts.
    let mut nd_out = Vec::new();
    let mut wnd = CborWriter::new(CborWriteOptions::default());
    wnd.write_tree(&du.tape, Some(&du.facts), &mut nd_out)
        .unwrap();
    wnd.finish(&mut nd_out).unwrap();
    assert_eq!(nd_out, unsorted);
}

#[test]
fn cbor_adversarial_dos_and_malformed() {
    assert!(matches!(cbor::parse(&[]), Err(CborError::Empty)));
    for bad in [&[0x1Cu8][..], &[0x1D], &[0x1E], &[0xF8, 0x1F], &[0xFF]] {
        assert!(cbor::parse(bad).is_err(), "expected error for {bad:02x?}");
    }
    // Length bombs MUST fail immediately with zero OOM.
    assert!(cbor::parse(&hex("5b ff ff ff ff ff ff ff ff")).is_err());
    assert!(cbor::parse(&hex("9b ff ff ff ff ff ff ff ff")).is_err());
    assert!(cbor::parse(&hex("bb ff ff ff ff ff ff ff ff")).is_err());
    // Depth limit.
    let deep = vec![0x81u8; 300];
    assert!(matches!(
        cbor::parse(&deep),
        Err(CborError::DepthExceeded(_))
    ));
    // Tag chain limit.
    let mut tags = vec![0xC6u8; 32];
    tags.push(0x00);
    assert!(matches!(
        cbor::parse(&tags),
        Err(CborError::TagChainExceeded(_))
    ));
    // Excessive empty chunks limit in indefinite string.
    let mut chunks = vec![0x5Fu8];
    chunks.extend(std::iter::repeat_n(0x40u8, 32));
    chunks.push(0xFF);
    let opts = CborOptions {
        max_empty_chunks: 8,
        ..CborOptions::default()
    };
    assert!(matches!(
        cbor::parse_with_options(&chunks, opts),
        Err(CborError::ExcessiveEmptyChunks(_))
    ));
    // Deeply nested Tag 24 inside Tag 24 MUST hit DepthExceeded (not stack overflow!).
    let mut nested = vec![0x00u8];
    for _ in 0..80 {
        let mut wrap = vec![0xD8, 0x18];
        if nested.len() < 24 {
            wrap.push(0x40 | nested.len() as u8);
        } else if nested.len() < 256 {
            wrap.push(0x58);
            wrap.push(nested.len() as u8);
        } else {
            wrap.push(0x59);
            wrap.extend_from_slice(&(nested.len() as u16).to_be_bytes());
        }
        wrap.extend_from_slice(&nested);
        nested = wrap;
    }
    assert!(cbor::parse(&nested).is_err());
    // Tag 1 rejects NaN/Inf.
    assert!(matches!(
        cbor::parse(&hex("c1 f9 7e 00")),
        Err(CborError::InvalidTagContent(_, _))
    ));
    assert!(matches!(
        cbor::parse(&hex("c1 f9 7c 00")),
        Err(CborError::InvalidTagContent(_, _))
    ));
}

#[test]
fn cbor_differential_against_odin_stury() {
    let json = br#"{"int":42,"neg":-999,"flt":3.5,"ok":true,"nil":null,"arr":[1,"hello",[false]]}"#;
    let Some(odin_cbor) = run_odin_stury(&["--to", "cbor"], json) else {
        return;
    };
    let doc = cbor::parse(&odin_cbor).expect("Rust CBOR failed to parse Odin CBOR output");
    let rust_cbor = cbor::to_bytes(&doc.tape, Some(&doc.facts), true).unwrap();
    let odin_back = run_odin_stury(&["--from", "cbor", "-S", "-c", "."], &rust_cbor).unwrap();
    let odin_orig = run_odin_stury(&["--from", "cbor", "-S", "-c", "."], &odin_cbor).unwrap();
    assert_eq!(
        String::from_utf8(odin_back).unwrap(),
        String::from_utf8(odin_orig).unwrap()
    );
}

// =================================================================================================
// 2. MESSAGEPACK CONFORMANCE, EXT -1 TIMESTAMPS, BIN/STR, MULTIDOC, DOS, ODIN DIFF
// =================================================================================================

#[test]
fn msgpack_roundtrip_timestamps_ext_bin_str_and_multidoc() {
    // 32-bit, 64-bit, and 96-bit ext -1 timestamps.
    let ts32 = hex("d6 ff 51 4b 67 b0");
    let d32 = msgpack::parse(&ts32).unwrap();
    assert_eq!(d32.tape.nodes()[0].kind(), Some(NodeKind::Timestamp64));
    assert_eq!(
        d32.tape.nodes()[0].lo() as i64,
        1_363_896_240i64 * 1_000_000_000
    );
    assert_eq!(
        msgpack::to_bytes(&d32.tape, Some(&d32.facts)).unwrap(),
        ts32
    );

    // 64-bit timestamp: sec = 1_700_000_000, nsec = 123_456_789.
    let packed64: u64 = (123_456_789u64 << 34) | 1_700_000_000u64;
    let mut ts64 = vec![0xD7, 0xFF];
    ts64.extend_from_slice(&packed64.to_be_bytes());
    let d64 = msgpack::parse(&ts64).unwrap();
    assert_eq!(d64.tape.nodes()[0].kind(), Some(NodeKind::Timestamp64));
    assert_eq!(
        d64.tape.nodes()[0].lo() as i64,
        1_700_000_000i64 * 1_000_000_000 + 123_456_789
    );
    assert_eq!(
        msgpack::to_bytes(&d64.tape, Some(&d64.facts)).unwrap(),
        ts64
    );

    // 96-bit timestamp: negative epoch sec = -10, nsec = 500_000_000.
    let mut ts96 = vec![0xC7, 12, 0xFF];
    ts96.extend_from_slice(&500_000_000u32.to_be_bytes());
    ts96.extend_from_slice(&(-10i64).to_be_bytes());
    let d96 = msgpack::parse(&ts96).unwrap();
    assert_eq!(d96.tape.nodes()[0].kind(), Some(NodeKind::Timestamp64));
    assert_eq!(
        d96.tape.nodes()[0].lo() as i64,
        -10i64 * 1_000_000_000 + 500_000_000
    );
    assert_eq!(
        msgpack::to_bytes(&d96.tape, Some(&d96.facts)).unwrap(),
        ts96
    );

    // Arbitrary application ext (type 7, payload 3 bytes) preserved via TreeFacts.
    let app_ext = hex("c7 03 07 aa bb cc");
    let dext = msgpack::parse(&app_ext).unwrap();
    assert_eq!(dext.tape.nodes()[0].kind(), Some(NodeKind::Bytes));
    assert!(
        dext.facts
            .facts_for(0)
            .iter()
            .any(|e| matches!(e.kind, FactKind::MsgPackExt { ext_type: 7, .. }))
    );
    assert_eq!(
        msgpack::to_bytes(&dext.tape, Some(&dext.facts)).unwrap(),
        app_ext
    );

    // bin vs str distinction + FormatWriter::write_tree round-trip.
    // {"str":"hello", "bin":bin([0x00,0xFF,0x80]), "u64":u64::MAX, "neg":i64::MIN}
    let raw_map = hex("84 a3 73 74 72 a5 68 65 6c 6c 6f \
         a3 62 69 6e c4 03 00 ff 80 \
         a3 75 36 34 cf ff ff ff ff ff ff ff ff \
         a3 6e 65 67 d3 80 00 00 00 00 00 00 00");
    let doc0 = msgpack::parse(&raw_map).unwrap();
    let mut out = Vec::new();
    let mut w = MsgPackWriter::new(MsgPackWriteOptions::default());
    w.write_tree(&doc0.tape, Some(&doc0.facts), &mut out)
        .unwrap();
    w.finish(&mut out).unwrap();
    assert_eq!(out, raw_map);

    let doc = msgpack::parse(&out).unwrap();
    assert_eq!(doc.tape.nodes()[2].kind(), Some(NodeKind::String));
    assert_eq!(node_str(&doc.tape, 2), "hello");
    assert_eq!(doc.tape.nodes()[4].kind(), Some(NodeKind::Bytes));
    assert_eq!(node_bytes(&doc.tape, 4), &[0x00, 0xFF, 0x80]);
    assert_eq!(doc.tape.nodes()[6].kind(), Some(NodeKind::Uint));
    assert_eq!(doc.tape.nodes()[6].lo(), u64::MAX);
    assert_eq!(doc.tape.nodes()[8].kind(), Some(NodeKind::Int));
    assert_eq!(doc.tape.nodes()[8].lo() as i64, i64::MIN);

    // Non-string array key parses and round-trips cleanly (containers use NodeRole::Value per TapeSink).
    let arr_key_map = hex("81 92 01 02 a1 76");
    let dak = msgpack::parse(&arr_key_map).unwrap();
    assert_eq!(dak.tape.nodes()[1].kind(), Some(NodeKind::Array));
    assert_eq!(dak.tape.nodes()[1].role(), Some(NodeRole::Value));
    assert_eq!(
        msgpack::to_bytes(&dak.tape, Some(&dak.facts)).unwrap(),
        arr_key_map
    );

    // Multi-document stream.
    let stream = hex("01 a2 6f 6b c3");
    let docs = msgpack::parse_stream(&stream).unwrap();
    assert_eq!(docs.len(), 3);
    assert_eq!(docs[0].tape.nodes()[0].lo() as i64, 1);
    assert_eq!(node_str(&docs[1].tape, 0), "ok");
    assert_eq!(docs[2].tape.nodes()[0].kind(), Some(NodeKind::True));
}

#[test]
fn msgpack_adversarial_and_odin_diff() {
    assert!(matches!(msgpack::parse(&[]), Err(MsgPackError::Empty)));
    assert!(matches!(
        msgpack::parse(&[0xC1]),
        Err(MsgPackError::ReservedByte(0))
    ));
    // Invalid timestamp ext -1 lengths and nsec >= 1e9.
    assert!(matches!(
        msgpack::parse(&hex("d4 ff 00")),
        Err(MsgPackError::InvalidTimestamp(0))
    ));
    let mut bad_ns = vec![0xD7, 0xFF];
    bad_ns.extend_from_slice(&(1_000_000_000u64 << 34).to_be_bytes());
    assert!(matches!(
        msgpack::parse(&bad_ns),
        Err(MsgPackError::InvalidTimestamp(0))
    ));
    // DoS length/count bombs & depth limit.
    assert!(msgpack::parse(&hex("dd ff ff ff ff")).is_err());
    assert!(msgpack::parse(&hex("df ff ff ff ff")).is_err());
    assert!(msgpack::parse(&hex("db ff ff ff ff")).is_err());
    assert!(msgpack::parse(&hex("c6 ff ff ff ff")).is_err());
    let deep = vec![0x91u8; 300];
    assert!(matches!(
        msgpack::parse_with_options(&deep, MsgPackOptions::default()),
        Err(MsgPackError::DepthExceeded(_))
    ));
    // Invalid UTF-8 in str.
    assert!(matches!(
        msgpack::parse(&hex("a2 ff fe")),
        Err(MsgPackError::InvalidUtf8(_))
    ));

    // Differential check against Odin stury.
    let json = br#"{"k":"val","nums":[-1,0,127,128,65535,-32768],"f":1.25,"b":false}"#;
    let Some(odin_mp) = run_odin_stury(&["--to", "msgpack"], json) else {
        return;
    };
    let doc = msgpack::parse(&odin_mp).expect("Rust MsgPack failed to parse Odin output");
    let rust_mp = msgpack::to_bytes(&doc.tape, Some(&doc.facts)).unwrap();
    let odin_back = run_odin_stury(&["--from", "msgpack", "-c", "."], &rust_mp).unwrap();
    let odin_orig = run_odin_stury(&["--from", "msgpack", "-c", "."], &odin_mp).unwrap();
    assert_eq!(
        String::from_utf8(odin_back).unwrap(),
        String::from_utf8(odin_orig).unwrap()
    );
}

// =================================================================================================
// 3. ZERO-DEP ARROW IPC (FILE & STREAM, ALL TYPES, COMPRESSION, DICT DELTA, ZERO-COPY, SQL, ODIN)
// =================================================================================================

fn build_all_types_batch() -> (ArrowSchema, VectorBatch<'static>) {
    let schema = ArrowSchema {
        big_endian: false,
        fields: vec![
            ArrowField {
                name: "c_null".into(),
                data_type: ArrowType::Null,
                nullable: true,
                dictionary: None,
            },
            ArrowField {
                name: "c_bool".into(),
                data_type: ArrowType::Bool,
                nullable: true,
                dictionary: None,
            },
            ArrowField {
                name: "c_i8".into(),
                data_type: ArrowType::Int8,
                nullable: true,
                dictionary: None,
            },
            ArrowField {
                name: "c_i16".into(),
                data_type: ArrowType::Int16,
                nullable: true,
                dictionary: None,
            },
            ArrowField {
                name: "c_i32".into(),
                data_type: ArrowType::Int32,
                nullable: true,
                dictionary: None,
            },
            ArrowField {
                name: "c_i64".into(),
                data_type: ArrowType::Int64,
                nullable: true,
                dictionary: None,
            },
            ArrowField {
                name: "c_u8".into(),
                data_type: ArrowType::UInt8,
                nullable: true,
                dictionary: None,
            },
            ArrowField {
                name: "c_u16".into(),
                data_type: ArrowType::UInt16,
                nullable: true,
                dictionary: None,
            },
            ArrowField {
                name: "c_u32".into(),
                data_type: ArrowType::UInt32,
                nullable: true,
                dictionary: None,
            },
            ArrowField {
                name: "c_u64".into(),
                data_type: ArrowType::UInt64,
                nullable: true,
                dictionary: None,
            },
            ArrowField {
                name: "c_f32".into(),
                data_type: ArrowType::Float32,
                nullable: true,
                dictionary: None,
            },
            ArrowField {
                name: "c_f64".into(),
                data_type: ArrowType::Float64,
                nullable: true,
                dictionary: None,
            },
            ArrowField {
                name: "c_utf8".into(),
                data_type: ArrowType::Utf8,
                nullable: true,
                dictionary: None,
            },
            ArrowField {
                name: "c_lutf8".into(),
                data_type: ArrowType::LargeUtf8,
                nullable: true,
                dictionary: None,
            },
            ArrowField {
                name: "c_uview".into(),
                data_type: ArrowType::Utf8View,
                nullable: true,
                dictionary: None,
            },
            ArrowField {
                name: "c_bin".into(),
                data_type: ArrowType::Binary,
                nullable: true,
                dictionary: None,
            },
            ArrowField {
                name: "c_lbin".into(),
                data_type: ArrowType::LargeBinary,
                nullable: true,
                dictionary: None,
            },
            ArrowField {
                name: "c_date".into(),
                data_type: ArrowType::Date32,
                nullable: true,
                dictionary: None,
            },
            ArrowField {
                name: "c_ts".into(),
                data_type: ArrowType::Timestamp {
                    unit: TimeUnit::Microsecond,
                    timezone: Some("UTC".into()),
                },
                nullable: true,
                dictionary: None,
            },
            ArrowField {
                name: "c_dec".into(),
                data_type: ArrowType::Decimal128 {
                    precision: 18,
                    scale: 2,
                },
                nullable: true,
                dictionary: None,
            },
            ArrowField {
                name: "c_list".into(),
                data_type: ArrowType::List(Box::new(ArrowField {
                    name: "item".into(),
                    data_type: ArrowType::Int32,
                    nullable: true,
                    dictionary: None,
                })),
                nullable: true,
                dictionary: None,
            },
            ArrowField {
                name: "c_struct".into(),
                data_type: ArrowType::Struct(vec![
                    ArrowField {
                        name: "a".into(),
                        data_type: ArrowType::Int64,
                        nullable: true,
                        dictionary: None,
                    },
                    ArrowField {
                        name: "b".into(),
                        data_type: ArrowType::Utf8,
                        nullable: true,
                        dictionary: None,
                    },
                ]),
                nullable: true,
                dictionary: None,
            },
        ],
    };

    let mut null_mid = ValidityBitmap::with_capacity(3);
    null_mid.push(true);
    null_mid.push(false);
    null_mid.push(true);

    let list_col = ColumnVector::with_validity(
        LogicalType::List(Box::new(LogicalType::Int32)),
        ColumnData::List {
            offsets: vec![0, 2, 2, 3],
            values: Box::new(ColumnVector::new(
                LogicalType::Int32,
                ColumnData::FlatI32(vec![10, 20, 30]),
            )),
        },
        Some(null_mid.clone()),
    );
    let struct_col = ColumnVector::with_validity(
        LogicalType::Struct(Arc::from([
            (Box::from("a"), LogicalType::Int64),
            (Box::from("b"), LogicalType::Utf8),
        ])),
        ColumnData::Struct {
            fields: vec![
                (
                    Box::from("a"),
                    ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![100, 0, 300])),
                ),
                (
                    Box::from("b"),
                    make_sv_col(&[Some("x"), None, Some("long-struct-string-val")]),
                ),
            ],
            len: 3,
        },
        Some(null_mid.clone()),
    );

    let batch = VectorBatch {
        columns: vec![
            ColumnVector::new(
                LogicalType::Null,
                ColumnData::Constant {
                    value: ScalarValue::Null,
                    len: 3,
                },
            ),
            ColumnVector::with_validity(
                LogicalType::Bool,
                ColumnData::FlatBool(vec![1, 0, 0]),
                Some(null_mid.clone()),
            ),
            ColumnVector::with_validity(
                LogicalType::Int32,
                ColumnData::FlatI32(vec![-128, 0, 127]),
                Some(null_mid.clone()),
            ),
            ColumnVector::with_validity(
                LogicalType::Int32,
                ColumnData::FlatI32(vec![-32768, 0, 32767]),
                Some(null_mid.clone()),
            ),
            ColumnVector::with_validity(
                LogicalType::Int32,
                ColumnData::FlatI32(vec![-1_000_000, 0, 1_000_000]),
                Some(null_mid.clone()),
            ),
            ColumnVector::with_validity(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![i64::MIN, 0, i64::MAX]),
                Some(null_mid.clone()),
            ),
            ColumnVector::with_validity(
                LogicalType::UInt64,
                ColumnData::FlatU64(vec![0, 0, 255]),
                Some(null_mid.clone()),
            ),
            ColumnVector::with_validity(
                LogicalType::UInt64,
                ColumnData::FlatU64(vec![1, 0, 65535]),
                Some(null_mid.clone()),
            ),
            ColumnVector::with_validity(
                LogicalType::UInt64,
                ColumnData::FlatU64(vec![2, 0, u64::from(u32::MAX)]),
                Some(null_mid.clone()),
            ),
            ColumnVector::with_validity(
                LogicalType::UInt64,
                ColumnData::FlatU64(vec![3, 0, u64::MAX]),
                Some(null_mid.clone()),
            ),
            ColumnVector::with_validity(
                LogicalType::Float64,
                ColumnData::FlatF64(vec![1.5, 0.0, -2.25]),
                Some(null_mid.clone()),
            ),
            ColumnVector::with_validity(
                LogicalType::Float64,
                ColumnData::FlatF64(vec![core::f64::consts::PI, 0.0, -0.125]),
                Some(null_mid.clone()),
            ),
            make_sv_col(&[
                Some("short"),
                None,
                Some("a string longer than twelve bytes"),
            ]),
            make_sv_col(&[
                Some("large-1"),
                None,
                Some("another string exceeding twelve bytes"),
            ]),
            make_sv_col(&[
                Some("view-inline"),
                None,
                Some("outline utf8 view buffer slice!"),
            ]),
            make_bin_col(&[
                Some(b"\x00\x01\x02"),
                None,
                Some(b"0123456789abcdef_binary"),
            ]),
            make_bin_col(&[Some(b"\xFE\xFF"), None, Some(b"large_binary_payload_12345")]),
            ColumnVector::with_validity(
                LogicalType::Date32,
                ColumnData::FlatI32(vec![19_723, 0, -10]),
                Some(null_mid.clone()),
            ),
            ColumnVector::with_validity(
                LogicalType::Timestamp64 {
                    unit: TimeUnit::Microsecond,
                    tz_id: 1,
                },
                ColumnData::FlatI64(vec![1_700_000_000_123_456, 0, -500]),
                Some(null_mid.clone()),
            ),
            ColumnVector::with_validity(
                LogicalType::Decimal {
                    precision: 18,
                    scale: 2,
                },
                ColumnData::FlatI128(vec![123_456_789_012, 0, -99_999]),
                Some(null_mid.clone()),
            ),
            list_col,
            struct_col,
        ],
        sel: None,
        raw_len: 3,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    (schema, batch)
}

#[test]
fn arrow_all_types_file_and_stream_roundtrip() {
    let (schema, batch) = build_all_types_batch();
    for fmt in [ArrowFormat::File, ArrowFormat::Stream] {
        let mut bytes = Vec::new();
        let mut w = ArrowBatchWriter::new(ArrowWriteOptions {
            format: fmt,
            ..ArrowWriteOptions::default()
        });
        w.begin_arrow_schema(schema.clone(), &mut bytes).unwrap();
        w.write_batch(&batch, &mut bytes).unwrap();
        let rep = w.finish(&mut bytes).unwrap();
        assert_eq!(rep.bytes_written as usize, bytes.len());

        let (dec_schema, batches) = match fmt {
            ArrowFormat::File => read_arrow_file(
                Arc::new(OwnedReadAt::new(Arc::from(bytes))),
                ArrowReadOptions::default(),
                &InlineExecutor,
                &NeverCancel,
            )
            .unwrap(),
            ArrowFormat::Stream => {
                read_arrow_stream(bytes.as_slice(), ArrowReadOptions::default()).unwrap()
            }
        };
        assert_eq!(dec_schema, schema);
        assert_eq!(batches.len(), 1);
        assert_eq!(batches[0].len(), 3);
        let expected_rows = collect_rows(std::slice::from_ref(&batch));
        let got_rows = collect_rows(&batches);
        assert_eq!(got_rows, expected_rows, "mismatch in format {fmt:?}");
    }
}

#[test]
fn arrow_compression_lz4_and_zstd_plus_dictionary_delta_and_factory() {
    let n = 512usize;
    let rep_strings: Vec<Option<&str>> = (0..n)
        .map(|i| {
            if i % 16 == 0 {
                None
            } else if i % 2 == 0 {
                Some("repetitive_payload_string_0000000000000000")
            } else {
                Some("another_repetitive_string_1111111111111111")
            }
        })
        .collect();
    let batch = VectorBatch {
        columns: vec![
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![42; n])),
            make_sv_col(&rep_strings),
        ],
        sel: None,
        raw_len: n,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let names = ["id", "msg"];
    let ltypes = [LogicalType::Int64, LogicalType::Utf8];

    let raw_file = write_arrow_file(
        &names,
        &ltypes,
        std::slice::from_ref(&batch),
        ArrowWriteOptions::default(),
    )
    .unwrap();
    for comp in [ArrowCompression::Lz4Frame, ArrowCompression::Zstd] {
        let f_bytes = write_arrow_file(
            &names,
            &ltypes,
            std::slice::from_ref(&batch),
            ArrowWriteOptions {
                compression: comp,
                ..ArrowWriteOptions::default()
            },
        )
        .unwrap();
        let s_bytes = write_arrow_stream(
            &names,
            &ltypes,
            std::slice::from_ref(&batch),
            ArrowWriteOptions {
                compression: comp,
                ..ArrowWriteOptions::default()
            },
        )
        .unwrap();
        if comp == ArrowCompression::Lz4Frame {
            assert!(
                f_bytes.len() < raw_file.len(),
                "LZ4 should compress repetitive batch"
            );
        }
        let (_, fb) = read_arrow_file(
            Arc::new(OwnedReadAt::new(Arc::from(f_bytes))),
            ArrowReadOptions::default(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let (_, sb) = read_arrow_stream(s_bytes.as_slice(), ArrowReadOptions::default()).unwrap();
        assert_eq!(
            collect_rows(&fb),
            collect_rows(std::slice::from_ref(&batch))
        );
        assert_eq!(
            collect_rows(&sb),
            collect_rows(std::slice::from_ref(&batch))
        );
    }

    // Dictionary batches with growing delta (`isDelta = true`) across 2 batches.
    let dict_schema = ArrowSchema {
        big_endian: false,
        fields: vec![ArrowField {
            name: "cat".into(),
            data_type: ArrowType::Utf8,
            nullable: true,
            dictionary: Some(ArrowDictEncoding {
                id: 7,
                index_bit_width: 32,
                index_signed: true,
                is_ordered: false,
            }),
        }],
    };
    let d1 = Arc::new(make_sv_col(&[
        Some("alpha"),
        Some("beta_long_string_value"),
    ]));
    let d2 = Arc::new(make_sv_col(&[
        Some("alpha"),
        Some("beta_long_string_value"),
        Some("gamma_delta_entry_value"),
    ]));
    let lt_dict = LogicalType::Dict {
        key_bits: 32,
        value_type: Box::new(LogicalType::Utf8),
    };
    let b1 = VectorBatch {
        columns: vec![ColumnVector::new(
            lt_dict.clone(),
            ColumnData::Dictionary {
                keys: DictKeys::from_u32_vec(vec![0, 1, 0], 2),
                values: d1,
            },
        )],
        sel: None,
        raw_len: 3,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let b2 = VectorBatch {
        columns: vec![ColumnVector::new(
            lt_dict,
            ColumnData::Dictionary {
                keys: DictKeys::from_u32_vec(vec![2, 1, 2], 3),
                values: d2,
            },
        )],
        sel: None,
        raw_len: 3,
        batch_seq: 1,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    for fmt in [ArrowFormat::File, ArrowFormat::Stream] {
        let mut buf = Vec::new();
        let mut w = ArrowBatchWriter::new(ArrowWriteOptions {
            format: fmt,
            ..ArrowWriteOptions::default()
        });
        w.begin_arrow_schema(dict_schema.clone(), &mut buf).unwrap();
        w.write_batch(&b1, &mut buf).unwrap();
        w.write_batch(&b2, &mut buf).unwrap();
        w.finish(&mut buf).unwrap();

        let (_, got) = match fmt {
            ArrowFormat::File => read_arrow_file(
                Arc::new(OwnedReadAt::new(Arc::from(buf))),
                ArrowReadOptions::default(),
                &InlineExecutor,
                &NeverCancel,
            )
            .unwrap(),
            ArrowFormat::Stream => {
                read_arrow_stream(buf.as_slice(), ArrowReadOptions::default()).unwrap()
            }
        };
        let rows: Vec<ScalarValue> = collect_rows(&got)
            .into_iter()
            .map(|mut r| r.remove(0))
            .collect();
        assert_eq!(
            rows,
            vec![
                ScalarValue::Utf8("alpha".into()),
                ScalarValue::Utf8("beta_long_string_value".into()),
                ScalarValue::Utf8("alpha".into()),
                ScalarValue::Utf8("gamma_delta_entry_value".into()),
                ScalarValue::Utf8("beta_long_string_value".into()),
                ScalarValue::Utf8("gamma_delta_entry_value".into()),
            ]
        );
    }

    // Factory dispatch check (`make_batch_writer(FormatId::ArrowIpc, ...)`).
    let mut bw = make_batch_writer(FormatId::ArrowIpc, WriteOptions::default()).unwrap();
    let mut fac_out = Vec::new();
    bw.begin(&names, &ltypes, &mut fac_out).unwrap();
    bw.write_batch(&batch, &mut fac_out).unwrap();
    bw.finish(&mut fac_out).unwrap();
    assert!(fac_out.starts_with(b"ARROW1\0\0"));
}

#[test]
fn arrow_zero_copy_tracked_buf_parallel_projection_and_sql_table_source() {
    let names = ["grp", "val", "note"];
    let ltypes = [LogicalType::Utf8, LogicalType::Int64, LogicalType::Utf8];
    let mut batches = Vec::new();
    for bi in 0..4usize {
        let gs: Vec<Option<&str>> = (0..10)
            .map(|r| {
                Some(if (bi + r) % 2 == 0 {
                    "even_group_name"
                } else {
                    "odd_group_name!"
                })
            })
            .collect();
        let vs: Vec<i64> = (0..10).map(|r| (bi * 10 + r + 1) as i64).collect();
        let ns: Vec<Option<&str>> = (0..10)
            .map(|r| {
                Some(if r % 2 == 0 {
                    "zero_copy_outline_string_payload_alpha"
                } else {
                    "short"
                })
            })
            .collect();
        batches.push(VectorBatch {
            columns: vec![
                make_sv_col(&gs),
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vs)),
                make_sv_col(&ns),
            ],
            sel: None,
            raw_len: 10,
            batch_seq: bi as u64,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        });
    }
    let file_bytes: Arc<[u8]> = Arc::from(
        write_arrow_file(&names, &ltypes, &batches, ArrowWriteOptions::default()).unwrap(),
    );
    let base_addr = file_bytes.as_ptr() as usize;
    let end_addr = base_addr + file_bytes.len();

    // 1. Verify ZERO-COPY TrackedBuf::from_shared slicing!
    let zc_src =
        ArrowFileSource::from_shared(Arc::clone(&file_bytes), ArrowReadOptions::default()).unwrap();
    let mut m = zc_src.claim_morsel().unwrap();
    let mut st = zc_src.new_worker_state();
    let mut out = VectorBatch::new_with_schema(&ltypes, 0);
    assert!(zc_src.read_morsel(&mut m, &mut st, &mut out).unwrap());
    match &out.columns[2].data {
        ColumnData::StringView { buffers, .. } => {
            assert!(!buffers.is_empty());
            let ptr = buffers.as_slice()[0].as_slice().as_ptr() as usize;
            assert!(
                ptr >= base_addr && ptr < end_addr,
                "expected zero-copy backing slice inside Arc<[u8]> [{base_addr:#x}..{end_addr:#x}), got {ptr:#x}"
            );
        }
        other => panic!("expected StringView, got {other:?}"),
    }

    // 2. Parallel ThreadPoolExecutor vs InlineExecutor + column projection [2, 1].
    let proj_opts = ArrowReadOptions {
        projection: Some(vec![2, 1]),
        ..ArrowReadOptions::default()
    };
    let rd: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::new(Arc::clone(&file_bytes)));
    let (_, par) = read_arrow_file(
        Arc::clone(&rd),
        proj_opts.clone(),
        &ThreadPoolExecutor::new(4),
        &NeverCancel,
    )
    .unwrap();
    let (_, seq) = read_arrow_file(rd, proj_opts, &InlineExecutor, &NeverCancel).unwrap();
    assert_eq!(collect_rows(&par), collect_rows(&seq));
    assert_eq!(collect_rows(&par).len(), 40);

    // 3. TableSource wrapper over ArrowFileSource running SQL via QueryEngine!
    struct ArrowTableSource {
        bytes: Arc<[u8]>,
        schema: TableSchema,
    }
    impl TableSource for ArrowTableSource {
        fn table_schema(&self) -> TableSchema {
            self.schema.clone()
        }
        fn scan(
            &self,
            projection: Option<&[usize]>,
            predicates: &[ScanPredicate],
            exec: &dyn Executor,
            cancel: &dyn CancelToken,
        ) -> Result<Vec<OwnedBatch>, EngineError> {
            let rd: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::new(Arc::clone(&self.bytes)));
            let (_, mut batches) = read_arrow_file(
                rd,
                ArrowReadOptions {
                    projection: projection.map(|p| p.to_vec()),
                    ..ArrowReadOptions::default()
                },
                exec,
                cancel,
            )
            .map_err(|e| EngineError::Source(e.into()))?;
            if !predicates.is_empty() {
                let mut sel = Vec::new();
                for b in &mut batches {
                    for pred in predicates {
                        if let Some(col) = b.columns.get(pred.col) {
                            eval_column_predicate(
                                col,
                                &pred.op,
                                b.sel.as_deref(),
                                b.raw_len,
                                &mut sel,
                            );
                            b.apply_selection(sel.clone());
                            if b.is_empty() {
                                break;
                            }
                        }
                    }
                }
                batches.retain(|b| !b.is_empty());
            }
            Ok(batches)
        }
    }
    let tbl_schema = TableSchema::from_pairs(
        names
            .iter()
            .zip(ltypes.iter())
            .map(|(&n, t)| (n, t.clone())),
    );
    let ts = Arc::new(ArrowTableSource {
        bytes: Arc::clone(&file_bytes),
        schema: tbl_schema,
    });
    let engine = QueryEngine::new().with_primary(ts);
    let res = engine
        .query_sql_serial(
            "SELECT grp, COUNT(*), SUM(val) FROM _ WHERE val > 10 GROUP BY grp ORDER BY grp",
        )
        .unwrap();
    let sql_rows = res.rows();
    // Rows 11..=40: 15 even_group_name, 15 odd_group_name!. Total sum 11..=40 = 765.
    assert_eq!(sql_rows.len(), 2);
    assert_eq!(sql_rows[0][0], ScalarValue::Utf8("even_group_name".into()));
    assert_eq!(sql_rows[1][0], ScalarValue::Utf8("odd_group_name!".into()));
    let as_i128 = |v: &ScalarValue| match *v {
        ScalarValue::Int64(x) => i128::from(x),
        ScalarValue::Int128(x) => x,
        ScalarValue::UInt64(x) => i128::from(x),
        ScalarValue::Decimal128 {
            value, scale: 0, ..
        } => value,
        ref other => panic!("unexpected numeric scalar: {other:?}"),
    };
    assert_eq!(as_i128(&sql_rows[0][1]) + as_i128(&sql_rows[1][1]), 30);
    assert_eq!(as_i128(&sql_rows[0][2]) + as_i128(&sql_rows[1][2]), 765);

    // Direct PipelineGraph execution over ArrowFileSource.
    let src =
        ArrowFileSource::from_shared(Arc::clone(&file_bytes), ArrowReadOptions::default()).unwrap();
    let (dag_out, _, _) = PipelineGraph::new()
        .execute_dag(&[&src], &InlineExecutor, &NeverCancel, &NoopClock)
        .unwrap();
    assert_eq!(collect_rows(&dag_out).len(), 40);
}

#[test]
fn arrow_differential_against_odin_stury_and_malformed() {
    // Adversarial / malformed Arrow inputs.
    let rd_empty: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::new(Arc::from(&b"ARROW1"[..])));
    assert!(matches!(
        ArrowFileSource::new(rd_empty, ArrowReadOptions::default()),
        Err(ArrowError::Corrupt(_))
    ));
    let rd_bad_magic: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::new(Arc::from(&[0u8; 32][..])));
    assert!(matches!(
        ArrowFileSource::new(rd_bad_magic, ArrowReadOptions::default()),
        Err(ArrowError::Corrupt(_))
    ));
    assert!(ArrowStreamReader::try_new(&b""[..], ArrowReadOptions::default()).is_err());
    // Stream with bogus 2 GiB metadata length rejected by max_buffer_bytes without OOM!
    let mut bomb = vec![0xFF, 0xFF, 0xFF, 0xFF];
    bomb.extend_from_slice(&(i32::MAX).to_le_bytes());
    assert!(matches!(
        ArrowStreamReader::try_new(
            bomb.as_slice(),
            ArrowReadOptions {
                max_buffer_bytes: 1024,
                ..ArrowReadOptions::default()
            }
        ),
        Err(ArrowError::OutOfMemory)
    ));

    // Differential check against Odin stury --to arrow / --from arrow.
    let json = br#"[{"id":1,"name":"alice"},{"id":2,"name":"bob_long_name_123"}]"#;
    let Some(odin_arrow) = run_odin_stury(&["--to", "arrow"], json) else {
        return;
    };
    let (sch, bs) = if odin_arrow.starts_with(b"ARROW1\0\0") {
        read_arrow_file(
            Arc::new(OwnedReadAt::new(Arc::from(odin_arrow.clone()))),
            ArrowReadOptions::default(),
            &InlineExecutor,
            &NeverCancel,
        )
        .expect("Rust Arrow File failed on Odin Arrow output")
    } else {
        read_arrow_stream(odin_arrow.as_slice(), ArrowReadOptions::default())
            .expect("Rust Arrow Stream failed on Odin Arrow output")
    };
    let rows = collect_rows(&bs);
    assert_eq!(rows.len(), 2);
    assert_eq!(sch.fields.len(), 2);

    // Write with classic Utf8 (for widest tool compatibility) and feed back to Odin stury!
    let mut rust_arrow = Vec::new();
    let mut w = ArrowBatchWriter::new(ArrowWriteOptions {
        format: if odin_arrow.starts_with(b"ARROW1\0\0") {
            ArrowFormat::File
        } else {
            ArrowFormat::Stream
        },
        use_string_view: false,
        ..ArrowWriteOptions::default()
    });
    w.begin(
        &["id", "name"],
        &[LogicalType::Int64, LogicalType::Utf8],
        &mut rust_arrow,
    )
    .unwrap();
    w.write_batch(&bs[0], &mut rust_arrow).unwrap();
    w.finish(&mut rust_arrow).unwrap();
    let odin_back = run_odin_stury(&["--from", "arrow", "-c", "."], &rust_arrow).unwrap();
    let odin_orig = run_odin_stury(&["--from", "arrow", "-c", "."], &odin_arrow).unwrap();
    assert_eq!(
        String::from_utf8(odin_back).unwrap(),
        String::from_utf8(odin_orig).unwrap()
    );
}

// =================================================================================================
// 4. NON-DRAINING FORMAT SNIFFER (MAGIC, COMPRESSION, BOM, BINARY, 15 TEXT FORMATS, PEEKREADER)
// =================================================================================================

#[test]
fn detect_magic_compression_archive_bom_and_text_formats() {
    // Magic formats + PAR1 CSV collision avoidance.
    assert_eq!(
        sniff_bytes(b"PAR1\x15\x00\x15\x00").format,
        Some(FormatId::Parquet)
    );
    assert_eq!(
        sniff_bytes(b"PAR1,100\nPAR2,200\n").format,
        Some(FormatId::Csv)
    );
    assert_eq!(
        sniff_bytes(b"ARROW1\0\0rest").format,
        Some(FormatId::ArrowIpc)
    );
    let mut ipc_stream = vec![0xFF, 0xFF, 0xFF, 0xFF];
    ipc_stream.extend_from_slice(&40i32.to_le_bytes());
    ipc_stream.extend_from_slice(&16u32.to_le_bytes());
    ipc_stream.resize(48, 0);
    assert_eq!(sniff_bytes(&ipc_stream).format, Some(FormatId::ArrowIpc));

    // Compression wrappers.
    assert_eq!(
        sniff_bytes(&[0x1F, 0x8B, 0x08, 0, 0, 0, 0, 0, 0, 3]).compression,
        CompressionKind::Gzip
    );
    assert_eq!(
        sniff_bytes(&[0x28, 0xB5, 0x2F, 0xFD, 0x00, 0x58]).compression,
        CompressionKind::Zstd
    );
    assert_eq!(
        sniff_bytes(&[0x04, 0x22, 0x4D, 0x18, 0x60, 0x40, 0x82]).compression,
        CompressionKind::Lz4
    );
    assert_eq!(
        sniff_bytes(&[0x02, 0x21, 0x4C, 0x18, 0x00]).compression,
        CompressionKind::Lz4
    );

    // ZIP vs XLSX vs ODS.
    let mut zip_generic = b"PK\x03\x04".to_vec();
    zip_generic.resize(30, 0);
    zip_generic[26] = 5;
    zip_generic.extend_from_slice(b"a.txt");
    let rz = sniff_bytes(&zip_generic);
    assert!(rz.is_zip && rz.format.is_none());

    let mut xlsx = b"PK\x03\x04".to_vec();
    xlsx.resize(30, 0);
    xlsx[26] = 15;
    xlsx.extend_from_slice(b"xl/workbook.xml");
    assert_eq!(sniff_bytes(&xlsx).format, Some(FormatId::Xlsx));

    let mut ods = b"PK\x03\x04".to_vec();
    ods.resize(30, 0);
    ods[26] = 8;
    ods.extend_from_slice(b"mimetypeapplication/vnd.oasis.opendocument.spreadsheet");
    assert_eq!(sniff_bytes(&ods).format, Some(FormatId::Ods));

    // UTF-8 / UTF-16LE / UTF-16BE / UTF-32LE / UTF-32BE BOMs.
    let utf8_bom = b"\xEF\xBB\xBF{\"k\":1}";
    let r8 = sniff_bytes(utf8_bom);
    assert_eq!(
        (r8.format, r8.encoding),
        (Some(FormatId::Json), TextEncoding::Utf8Bom)
    );

    let mut u16le = vec![0xFF, 0xFE];
    for ch in "{\"k\":1}".encode_utf16() {
        u16le.extend_from_slice(&ch.to_le_bytes());
    }
    assert_eq!(sniff_bytes(&u16le).encoding, TextEncoding::Utf16Le);
    assert_eq!(sniff_bytes(&u16le).format, Some(FormatId::Json));

    let mut u32be = vec![0x00, 0x00, 0xFE, 0xFF];
    for ch in "{\"k\":1}".chars() {
        u32be.extend_from_slice(&(ch as u32).to_be_bytes());
    }
    assert_eq!(sniff_bytes(&u32be).encoding, TextEncoding::Utf32Be);
    assert_eq!(sniff_bytes(&u32be).format, Some(FormatId::Json));

    // CBOR Tag 55799 definite & MessagePack ext.
    assert_eq!(
        sniff_bytes(&hex("d9 d9 f7 a1 61 61 01")).format,
        Some(FormatId::Cbor)
    );
    assert_eq!(
        sniff_bytes(&hex("d6 ff 51 4b 67 b0")).format,
        Some(FormatId::MsgPack)
    );

    // All 15 text formats.
    let cases: &[(&[u8], FormatId)] = &[
        (b"\x1E{\"a\":1}\n\x1E{\"a\":2}\n", FormatId::Rfc7464),
        (b"{\"a\":1}\n{\"a\":2}\n", FormatId::Ndjson),
        (b"{\"a\": [1, 2, true]}", FormatId::Json),
        (b"// comment\n{\"a\": 1}", FormatId::Jsonc),
        (b"{a: 1, b: 'hi',}", FormatId::Json5),
        (
            b"<?xml version=\"1.0\"?><root><x>1</x></root>",
            FormatId::Xml,
        ),
        (
            b"<!DOCTYPE html><html><body>hi</body></html>",
            FormatId::Html,
        ),
        (
            b"---\nname: alice\nitems:\n  - one\n  - two\n",
            FormatId::Yaml,
        ),
        (
            b"[server]\nhost = \"localhost\"\nport = 8080\n",
            FormatId::Toml,
        ),
        (
            b"resource \"aws_s3\" \"b\" {\n  acl = \"private\"\n}\n",
            FormatId::Hcl,
        ),
        (b"; comment\n[section]\nkey = value\n", FormatId::Ini),
        (
            b"export DB_HOST=localhost\nDB_PORT=5432\n",
            FormatId::Dotenv,
        ),
        (
            b"! props\napp.name = stury\napp.port = 80\n",
            FormatId::Properties,
        ),
        (b"return { a = 1, b = 2 }", FormatId::Lua),
        (b"a,b,c\n1,2,3\n4,5,6\n", FormatId::Csv),
        (b"a\tb\tc\n1\t2\t3\n4\t5\t6\n", FormatId::Tsv),
    ];
    for &(sample, expected) in cases {
        let r = sniff_bytes(sample);
        assert_eq!(
            r.format,
            Some(expected),
            "sample {:?} misclassified as {:?} (alts={:?})",
            String::from_utf8_lossy(sample),
            r.format,
            r.alternatives
        );
        assert!(r.confidence >= SniffConfidence::Medium);
    }

    // Partial non-EOF JSON prefix still classifies as JSON.
    let partial = sniff_bytes_with_eof(b"{\"big\": [1, 2, \"unterminated", false);
    assert_eq!(partial.format, Some(FormatId::Json));
}

#[test]
fn detect_peek_reader_does_not_drain_and_replays_verbatim() {
    struct CountingReader<R> {
        inner: R,
        bytes_read: Arc<AtomicUsize>,
    }
    impl<R: Read> Read for CountingReader<R> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = self.inner.read(buf)?;
            self.bytes_read.fetch_add(n, Ordering::Relaxed);
            Ok(n)
        }
    }

    let mut payload = b"{\"items\":[".to_vec();
    for i in 0..4000u32 {
        if i > 0 {
            payload.push(b',');
        }
        payload.extend_from_slice(i.to_string().as_bytes());
    }
    payload.extend_from_slice(b"]}");
    assert!(payload.len() > 16 * 1024);

    let counter = Arc::new(AtomicUsize::new(0));
    let cr = CountingReader {
        inner: Cursor::new(payload.clone()),
        bytes_read: Arc::clone(&counter),
    };
    let mut pr = PeekReader::with_limit(cr, 4096);
    let res = pr.sniff().unwrap();
    assert_eq!(res.format, Some(FormatId::Json));
    assert!(
        counter.load(Ordering::Relaxed) <= 4096,
        "PeekReader drained past 4096 limit: read {}",
        counter.load(Ordering::Relaxed)
    );

    // Replay entire stream verbatim through Read.
    let mut replayed = Vec::new();
    pr.read_to_end(&mut replayed).unwrap();
    assert_eq!(replayed, payload);
}

// =================================================================================================
// 5. ERROR::SOURCE() VERIFICATION
// =================================================================================================

#[test]
fn error_source_chains() {
    let ce = CborError::Io(IoError::UnexpectedEof);
    assert!(ce.source().is_some());
    assert!(CborError::Empty.source().is_none());

    let me = MsgPackError::Io(IoError::BrokenPipe);
    assert!(me.source().is_some());
    assert!(MsgPackError::Empty.source().is_none());

    let ae = ArrowError::Io(IoError::UnexpectedEof);
    assert!(ae.source().is_some());
    assert!(ArrowError::OutOfMemory.source().is_none());
}

// =================================================================================================
// 6. REGRESSION TESTS FOR ARROW IPC, CBOR, MESSAGEPACK, AND FORMAT SNIFFER EDGE CASES
// =================================================================================================

fn xxh32_seed0_test(d: &[u8]) -> u32 {
    const P: [u32; 5] = [
        2_654_435_761,
        2_246_822_519,
        3_266_489_917,
        668_265_263,
        374_761_393,
    ];
    let le32 = |o| u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]);
    let (mut i, mut h) = (0usize, P[4]);
    if d.len() >= 16 {
        let mut v = [P[0].wrapping_add(P[1]), P[1], 0, 0u32.wrapping_sub(P[0])];
        while i + 16 <= d.len() {
            for (k, a) in v.iter_mut().enumerate() {
                *a = a
                    .wrapping_add(le32(i + k * 4).wrapping_mul(P[1]))
                    .rotate_left(13)
                    .wrapping_mul(P[0]);
            }
            i += 16;
        }
        h = v[0]
            .rotate_left(1)
            .wrapping_add(v[1].rotate_left(7))
            .wrapping_add(v[2].rotate_left(12))
            .wrapping_add(v[3].rotate_left(18));
    }
    h = h.wrapping_add(d.len() as u32);
    while i + 4 <= d.len() {
        h = h
            .wrapping_add(le32(i).wrapping_mul(P[2]))
            .rotate_left(17)
            .wrapping_mul(P[3]);
        i += 4;
    }
    for &b in &d[i..] {
        h = h
            .wrapping_add(u32::from(b).wrapping_mul(P[4]))
            .rotate_left(11)
            .wrapping_mul(P[0]);
    }
    h = (h ^ (h >> 15)).wrapping_mul(P[1]);
    h = (h ^ (h >> 13)).wrapping_mul(P[2]);
    h ^ (h >> 16)
}

/// Locates the `(meta_range, body_range)` of the second encapsulated message (first RecordBatch)
/// in an Arrow IPC Stream produced by `ArrowBatchWriter`.
fn find_stream_rb_ranges(stream: &[u8]) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
    assert_eq!(&stream[0..4], &[0xFF; 4]);
    let s_mlen = i32::from_le_bytes(stream[4..8].try_into().unwrap()) as usize;
    let rb_off = 8 + s_mlen;
    assert_eq!(&stream[rb_off..rb_off + 4], &[0xFF; 4]);
    let rb_mlen = i32::from_le_bytes(stream[rb_off + 4..rb_off + 8].try_into().unwrap()) as usize;
    let body_off = rb_off + 8 + rb_mlen;
    let eos_off = stream.len() - 8;
    (rb_off + 8..rb_off + 8 + rb_mlen, body_off..eos_off)
}

/// Replaces the `i64` body of a single compressed buffer in a 1-column non-null Arrow Stream.
fn replace_single_compressed_body(
    mut stream: Vec<u8>,
    new_payload: &[u8],
    uncomp_len: i64,
) -> Vec<u8> {
    let (mrange, brange) = find_stream_rb_ranges(&stream);
    let old_body_len = brange.len() as i64;
    let mut new_buf = Vec::with_capacity(8 + new_payload.len());
    new_buf.extend_from_slice(&uncomp_len.to_le_bytes());
    new_buf.extend_from_slice(new_payload);
    let new_unpadded_len = new_buf.len() as i64;
    while !new_buf.len().is_multiple_of(8) {
        new_buf.push(0);
    }
    let new_body_len = new_buf.len() as i64;
    // Patch Buffer(0, old_unpadded) first (before bodyLength overwrite, since old_unpadded may == old_body_len),
    // then patch Message.bodyLength (which equals old_body_len).
    let meta = &mut stream[mrange.clone()];
    let mut buf_len_pos = None;
    for i in (0..=meta.len().saturating_sub(16)).step_by(8) {
        let off = i64::from_le_bytes(meta[i..i + 8].try_into().unwrap());
        let len = i64::from_le_bytes(meta[i + 8..i + 16].try_into().unwrap());
        if off == 0 && len > 0 && len <= old_body_len && len >= old_body_len - 7 {
            meta[i + 8..i + 16].copy_from_slice(&new_unpadded_len.to_le_bytes());
            buf_len_pos = Some(i + 8);
            break;
        }
    }
    assert!(
        buf_len_pos.is_some(),
        "failed to locate Buffer entry in metadata"
    );
    let mut patched_body = 0usize;
    for i in (0..=meta.len().saturating_sub(8)).step_by(8) {
        if Some(i) == buf_len_pos {
            continue;
        }
        let v = i64::from_le_bytes(meta[i..i + 8].try_into().unwrap());
        if v == old_body_len {
            meta[i..i + 8].copy_from_slice(&new_body_len.to_le_bytes());
            patched_body += 1;
        }
    }
    assert!(patched_body >= 1, "failed to locate bodyLength in metadata");
    let mut out = Vec::new();
    out.extend_from_slice(&stream[..brange.start]);
    out.extend_from_slice(&new_buf);
    out.extend_from_slice(&stream[brange.end..]);
    out
}

#[test]
fn arrow_dependent_lz4_blocks_and_odin_250_rows() {
    // 1. Self-contained multi-block dependent LZ4 frame (FLG=0x40, B.Indep=0):
    // Block 1 writes 16 uncompressed bytes (b"0123456789abcdef");
    // Block 2 is compressed with 0 literals and a match of length 16 at offset 16 (pointing into block 1!).
    let expected_vals: Vec<i64> = vec![
        i64::from_le_bytes(*b"01234567"),
        i64::from_le_bytes(*b"89abcdef"),
        i64::from_le_bytes(*b"01234567"),
        i64::from_le_bytes(*b"89abcdef"),
    ];
    let batch = VectorBatch {
        columns: vec![ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(expected_vals.clone()),
        )],
        sel: None,
        raw_len: 4,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let base_stream = write_arrow_stream(
        &["x"],
        &[LogicalType::Int64],
        std::slice::from_ref(&batch),
        ArrowWriteOptions {
            compression: ArrowCompression::Lz4Frame,
            ..ArrowWriteOptions::default()
        },
    )
    .unwrap();
    let mut lz4 = Vec::new();
    lz4.extend_from_slice(&0x184D_2204u32.to_le_bytes());
    let flg = 0x4C; // Version=01, B.Indep=0 (dependent!), C.Size=1, C.Checksum=1
    let bd = 0x40; // 64 KiB block max
    let mut desc = vec![flg, bd];
    desc.extend_from_slice(&32u64.to_le_bytes());
    let hchk = (xxh32_seed0_test(&desc) >> 8) as u8;
    lz4.extend_from_slice(&desc);
    lz4.push(hchk);
    // Block 1: uncompressed 16 bytes
    lz4.extend_from_slice(&(16u32 | 0x8000_0000).to_le_bytes());
    lz4.extend_from_slice(b"0123456789abcdef");
    // Block 2: compressed — token 0x0C (0 literals, match len = 12 + 4 = 16), offset = 16 (into Block 1!)
    let blk2 = [0x0Cu8, 16, 0];
    lz4.extend_from_slice(&(blk2.len() as u32).to_le_bytes());
    lz4.extend_from_slice(&blk2);
    // EndMark + Content Checksum
    lz4.extend_from_slice(&0u32.to_le_bytes());
    lz4.extend_from_slice(&xxh32_seed0_test(b"0123456789abcdef0123456789abcdef").to_le_bytes());

    let dep_stream = replace_single_compressed_body(base_stream, &lz4, 32);
    let (_, got) = read_arrow_stream(dep_stream.as_slice(), ArrowReadOptions::default()).unwrap();
    let rows: Vec<i64> = collect_rows(&got)
        .into_iter()
        .map(|r| match r[0] {
            ScalarValue::Int64(v) => v,
            ref o => panic!("expected Int64, got {o:?}"),
        })
        .collect();
    assert_eq!(rows, expected_vals);

    // 2. Real 250-row Odin `stury --to arrow` output (emits dependent LZ4 blocks FLG=0x4C).
    let mut big_json = String::from("[");
    for i in 0..250 {
        if i > 0 {
            big_json.push(',');
        }
        big_json.push_str(&format!(
            r#"{{"id":{i},"name":"user_record_payload_{i:04}","score":{}}}"#,
            i * 3
        ));
    }
    big_json.push(']');
    let Some(odin_arrow) = run_odin_stury(&["--to", "arrow"], big_json.as_bytes()) else {
        return;
    };
    let (_, bs) = if odin_arrow.starts_with(b"ARROW1\0\0") {
        read_arrow_file(
            Arc::new(OwnedReadAt::new(Arc::from(odin_arrow))),
            ArrowReadOptions::default(),
            &InlineExecutor,
            &NeverCancel,
        )
        .expect("read_arrow_file failed on 250-row Odin dependent-LZ4 Arrow output")
    } else {
        read_arrow_stream(odin_arrow.as_slice(), ArrowReadOptions::default())
            .expect("read_arrow_stream failed on 250-row Odin dependent-LZ4 Arrow output")
    };
    let rows = collect_rows(&bs);
    assert_eq!(rows.len(), 250);
    assert_eq!(rows[0][0], ScalarValue::Int64(0));
    assert_eq!(rows[249][0], ScalarValue::Int64(249));
}

#[test]
fn detect_xml_multibyte_char_at_512_boundary() {
    let two_byte = format!("<{}é>", "a".repeat(510));
    assert_eq!(sniff_bytes(two_byte.as_bytes()).format, Some(FormatId::Xml));
    let three_byte = format!("<{}€>", "a".repeat(510));
    assert_eq!(
        sniff_bytes(three_byte.as_bytes()).format,
        Some(FormatId::Xml)
    );
}

#[test]
fn arrow_rejects_oom_bombs_missing_validity_and_length_mismatch() {
    let make_utf8_stream = |vals: &[Option<&str>]| {
        let batch = VectorBatch {
            columns: vec![make_sv_col(vals)],
            sel: None,
            raw_len: vals.len(),
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        write_arrow_stream(
            &["s"],
            &[LogicalType::Utf8],
            std::slice::from_ref(&batch),
            ArrowWriteOptions {
                use_string_view: false,
                ..ArrowWriteOptions::default()
            },
        )
        .unwrap()
    };

    // (a) Utf8 FieldNode.length = 1_000_000_000 with tiny offset buffer -> fails fast without OOM.
    let mut bomb = make_utf8_stream(&[Some("a"), Some("b"), Some("c"), Some("d")]);
    let (mr, _) = find_stream_rb_ranges(&bomb);
    let mut patched = 0;
    for i in (mr.start..=mr.end - 8).step_by(8) {
        if i64::from_le_bytes(bomb[i..i + 8].try_into().unwrap()) == 4 {
            bomb[i..i + 8].copy_from_slice(&1_000_000_000i64.to_le_bytes());
            patched += 1;
        }
    }
    assert!(patched >= 2);
    assert!(read_arrow_stream(bomb.as_slice(), ArrowReadOptions::default()).is_err());

    // (b) 0-byte validity buffer with FieldNode{length: i64::MAX, null_count: 1} -> Corrupt, no OOM.
    let mut val_bomb = make_utf8_stream(&[Some("a"), Some("b"), Some("c"), Some("d")]);
    let (mr, _) = find_stream_rb_ranges(&val_bomb);
    // Find FieldNode (length=4, null_count=0) and overwrite with (i64::MAX, 1).
    let mut fn_hit = false;
    for i in (mr.start..=mr.end - 16).step_by(8) {
        let a = i64::from_le_bytes(val_bomb[i..i + 8].try_into().unwrap());
        let b = i64::from_le_bytes(val_bomb[i + 8..i + 16].try_into().unwrap());
        if a == 4 && b == 0 {
            val_bomb[i..i + 8].copy_from_slice(&i64::MAX.to_le_bytes());
            val_bomb[i + 8..i + 16].copy_from_slice(&1i64.to_le_bytes());
            fn_hit = true;
            break;
        }
    }
    assert!(fn_hit);
    assert!(matches!(
        read_arrow_stream(val_bomb.as_slice(), ArrowReadOptions::default()),
        Err(ArrowError::Corrupt(_))
    ));

    // (c) 0-byte validity buffer with partial nulls (length=4, null_count=2) -> Corrupt.
    let mut partial_null = make_utf8_stream(&[Some("a"), Some("b"), Some("c"), Some("d")]);
    let (mr, _) = find_stream_rb_ranges(&partial_null);
    for i in (mr.start..=mr.end - 16).step_by(8) {
        let a = i64::from_le_bytes(partial_null[i..i + 8].try_into().unwrap());
        let b = i64::from_le_bytes(partial_null[i + 8..i + 16].try_into().unwrap());
        if a == 4 && b == 0 {
            partial_null[i + 8..i + 16].copy_from_slice(&2i64.to_le_bytes());
            break;
        }
    }
    assert!(matches!(
        read_arrow_stream(partial_null.as_slice(), ArrowReadOptions::default()),
        Err(ArrowError::Corrupt(_))
    ));

    // (d) FieldNode.length != RecordBatch.length (1 vs 4) rejected on both decoded & skipped cols!
    let batch2 = VectorBatch {
        columns: vec![
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1, 2, 3, 4])),
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![5, 6, 7, 8])),
        ],
        sel: None,
        raw_len: 4,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let mut mismatch = write_arrow_stream(
        &["a", "b"],
        &[LogicalType::Int64, LogicalType::Int64],
        std::slice::from_ref(&batch2),
        ArrowWriteOptions::default(),
    )
    .unwrap();
    let (mr, _) = find_stream_rb_ranges(&mismatch);
    let mut changed_first = false;
    for i in (mr.start..=mr.end - 16).step_by(8) {
        let a = i64::from_le_bytes(mismatch[i..i + 8].try_into().unwrap());
        let b = i64::from_le_bytes(mismatch[i + 8..i + 16].try_into().unwrap());
        if a == 4 && b == 0 {
            mismatch[i..i + 8].copy_from_slice(&1i64.to_le_bytes());
            changed_first = true;
            break;
        }
    }
    assert!(changed_first);
    assert!(matches!(
        read_arrow_stream(mismatch.as_slice(), ArrowReadOptions::default()),
        Err(ArrowError::Corrupt(_))
    ));
    // Even when projecting only column 1 (skipping column 0), mismatch is still rejected.
    assert!(matches!(
        read_arrow_stream(
            mismatch.as_slice(),
            ArrowReadOptions {
                projection: Some(vec![1]),
                ..ArrowReadOptions::default()
            }
        ),
        Err(ArrowError::Corrupt(_))
    ));
}

#[test]
fn arrow_utf8_rejects_mid_codepoint_offset_split() {
    // Write two valid rows ["é", ""] -> data = [0xC3, 0xA9], offsets = [0, 2, 2].
    // Patch offsets[1] from 2 to 1 so row 0 = [0xC3] and row 1 = [0xA9] (mid-codepoint split!).
    let batch = VectorBatch {
        columns: vec![make_sv_col(&[Some("é"), Some("")])],
        sel: None,
        raw_len: 2,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let mut stream = write_arrow_stream(
        &["u"],
        &[LogicalType::Utf8],
        std::slice::from_ref(&batch),
        ArrowWriteOptions {
            use_string_view: false,
            ..ArrowWriteOptions::default()
        },
    )
    .unwrap();
    let (_, brange) = find_stream_rb_ranges(&stream);
    let body = &mut stream[brange];
    let want: [u8; 12] = [0, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0];
    let pos = body.windows(12).position(|w| w == want).unwrap();
    body[pos + 4..pos + 8].copy_from_slice(&1i32.to_le_bytes());
    assert!(matches!(
        read_arrow_stream(stream.as_slice(), ArrowReadOptions::default()),
        Err(ArrowError::Corrupt(_))
    ));
}

#[test]
fn arrow_utf8_view_null_row_sanitizes_untrusted_view() {
    let batch = VectorBatch {
        columns: vec![make_sv_col(&[Some("hello"), None])],
        sel: None,
        raw_len: 2,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let mut stream = write_arrow_stream(
        &["v"],
        &[LogicalType::Utf8],
        std::slice::from_ref(&batch),
        ArrowWriteOptions {
            use_string_view: true,
            ..ArrowWriteOptions::default()
        },
    )
    .unwrap();
    let (_, brange) = find_stream_rb_ranges(&stream);
    // Body layout: 8-byte padded validity bitmap, then two 16-byte StringView structs.
    // Corrupt row 1 (null) view to len=20, prefix="xxxx", buf_idx=i32::MAX, off=i32::MAX.
    let v1 = brange.start + 8 + 16;
    stream[v1..v1 + 4].copy_from_slice(&20i32.to_le_bytes());
    stream[v1 + 4..v1 + 8].copy_from_slice(b"xxxx");
    stream[v1 + 8..v1 + 12].copy_from_slice(&i32::MAX.to_le_bytes());
    stream[v1 + 12..v1 + 16].copy_from_slice(&i32::MAX.to_le_bytes());

    let (_, got) = read_arrow_stream(stream.as_slice(), ArrowReadOptions::default()).unwrap();
    assert_eq!(
        collect_rows(&got),
        vec![
            vec![ScalarValue::Utf8("hello".into())],
            vec![ScalarValue::Null],
        ]
    );
    // Ensure sanitized null view is StringView::EMPTY (no untrusted buf_idx/offset) and safe to read.
    if let ColumnData::StringView { views, buffers } = &got[0].columns[0].data {
        assert_eq!(views[1].words_u64(), StringView::EMPTY.words_u64());
        assert_eq!(views[1].as_bytes(buffers.as_slice()), b"");
    } else {
        panic!("expected StringView");
    }
}

#[test]
fn arrow_multibatch_dictionary_replacement_and_nested_dictionaries() {
    let lt_dict = LogicalType::Dict {
        key_bits: 16,
        value_type: Box::new(LogicalType::Utf8),
    };
    let mk_dict = |vals: &[&str], keys: &[u32]| {
        let dv = Arc::new(make_sv_col(
            &vals.iter().map(|s| Some(*s)).collect::<Vec<_>>(),
        ));
        ColumnVector::new(
            lt_dict.clone(),
            ColumnData::Dictionary {
                keys: DictKeys::from_u32_vec(keys.to_vec(), vals.len()),
                values: dv,
            },
        )
    };
    let b1 = VectorBatch {
        columns: vec![mk_dict(&["apple", "banana"], &[0, 1])],
        sel: None,
        raw_len: 2,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let b2 = VectorBatch {
        columns: vec![mk_dict(&["cherry", "date"], &[0, 1])],
        sel: None,
        raw_len: 2,
        batch_seq: 1,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let b3 = VectorBatch {
        columns: vec![mk_dict(&["elderberry_long_string"], &[0, 0])],
        sel: None,
        raw_len: 2,
        batch_seq: 2,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let b4 = VectorBatch {
        columns: vec![mk_dict(&["fig", "grape", "honeydew_long_value"], &[2, 0])],
        sel: None,
        raw_len: 2,
        batch_seq: 3,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let expected = vec![
        vec![ScalarValue::Utf8("apple".into())],
        vec![ScalarValue::Utf8("banana".into())],
        vec![ScalarValue::Utf8("cherry".into())],
        vec![ScalarValue::Utf8("date".into())],
        vec![ScalarValue::Utf8("elderberry_long_string".into())],
        vec![ScalarValue::Utf8("elderberry_long_string".into())],
        vec![ScalarValue::Utf8("honeydew_long_value".into())],
        vec![ScalarValue::Utf8("fig".into())],
    ];
    for fmt in [ArrowFormat::File, ArrowFormat::Stream] {
        let bytes = match fmt {
            ArrowFormat::File => write_arrow_file(
                &["fruit"],
                std::slice::from_ref(&lt_dict),
                &[b1.clone(), b2.clone(), b3.clone(), b4.clone()],
                ArrowWriteOptions::default(),
            )
            .unwrap(),
            ArrowFormat::Stream => write_arrow_stream(
                &["fruit"],
                std::slice::from_ref(&lt_dict),
                &[b1.clone(), b2.clone(), b3.clone(), b4.clone()],
                ArrowWriteOptions::default(),
            )
            .unwrap(),
        };
        let (_, got) = match fmt {
            ArrowFormat::File => read_arrow_file(
                Arc::new(OwnedReadAt::new(Arc::from(bytes))),
                ArrowReadOptions::default(),
                &InlineExecutor,
                &NeverCancel,
            )
            .unwrap(),
            ArrowFormat::Stream => {
                read_arrow_stream(bytes.as_slice(), ArrowReadOptions::default()).unwrap()
            }
        };
        assert_eq!(collect_rows(&got), expected, "failed for {fmt:?}");
    }

    // Nested dictionaries inside List<Dict<Utf8>> and Struct<{tag: Dict<Utf8>, n: Int64}>.
    let list_ty = LogicalType::List(Box::new(lt_dict.clone()));
    let struct_ty = LogicalType::Struct(Arc::from([
        (Box::from("tag"), lt_dict.clone()),
        (Box::from("n"), LogicalType::Int64),
    ]));
    let nb1 = VectorBatch {
        columns: vec![
            ColumnVector::new(
                list_ty.clone(),
                ColumnData::List {
                    offsets: vec![0, 2, 3],
                    values: Box::new(mk_dict(&["x", "y"], &[0, 1, 0])),
                },
            ),
            ColumnVector::new(
                struct_ty.clone(),
                ColumnData::Struct {
                    fields: vec![
                        (Box::from("tag"), mk_dict(&["red", "blue"], &[0, 1])),
                        (
                            Box::from("n"),
                            ColumnVector::new(
                                LogicalType::Int64,
                                ColumnData::FlatI64(vec![10, 20]),
                            ),
                        ),
                    ],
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
    let nb2 = VectorBatch {
        columns: vec![
            ColumnVector::new(
                list_ty.clone(),
                ColumnData::List {
                    offsets: vec![0, 1],
                    values: Box::new(mk_dict(&["z_replaced"], &[0])),
                },
            ),
            ColumnVector::new(
                struct_ty.clone(),
                ColumnData::Struct {
                    fields: vec![
                        (Box::from("tag"), mk_dict(&["green"], &[0])),
                        (
                            Box::from("n"),
                            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![30])),
                        ),
                    ],
                    len: 1,
                },
            ),
        ],
        sel: None,
        raw_len: 1,
        batch_seq: 1,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    for fmt in [ArrowFormat::File, ArrowFormat::Stream] {
        let bytes = match fmt {
            ArrowFormat::File => write_arrow_file(
                &["ls", "st"],
                &[list_ty.clone(), struct_ty.clone()],
                &[nb1.clone(), nb2.clone()],
                ArrowWriteOptions::default(),
            )
            .unwrap(),
            ArrowFormat::Stream => write_arrow_stream(
                &["ls", "st"],
                &[list_ty.clone(), struct_ty.clone()],
                &[nb1.clone(), nb2.clone()],
                ArrowWriteOptions::default(),
            )
            .unwrap(),
        };
        let (_, got) = match fmt {
            ArrowFormat::File => read_arrow_file(
                Arc::new(OwnedReadAt::new(Arc::from(bytes))),
                ArrowReadOptions::default(),
                &InlineExecutor,
                &NeverCancel,
            )
            .unwrap(),
            ArrowFormat::Stream => {
                read_arrow_stream(bytes.as_slice(), ArrowReadOptions::default()).unwrap()
            }
        };
        assert_eq!(
            collect_rows(&got),
            collect_rows(&[nb1.clone(), nb2.clone()]),
            "nested dict mismatch in {fmt:?}"
        );
    }
}

#[test]
fn arrow_16bit_dictionary_above_32767_and_8_64bit_dict_indices() {
    // 40,000 distinct dictionary entries using 16-bit unsigned keys (above i16::MAX = 32,767).
    let dict_strings: Vec<String> = (0..40_000).map(|i| format!("k{i:05}")).collect();
    let dict_refs: Vec<Option<&str>> = dict_strings.iter().map(|s| Some(s.as_str())).collect();
    let dv = Arc::new(make_sv_col(&dict_refs));
    let keys = vec![0u32, 32_767, 32_768, 35_000, 39_999];
    let dk = DictKeys::from_u32_vec(keys, 40_000);
    assert_eq!(dk.key_bits(), 16);
    let lt = LogicalType::Dict {
        key_bits: 16,
        value_type: Box::new(LogicalType::Utf8),
    };
    let batch = VectorBatch {
        columns: vec![ColumnVector::new(
            lt.clone(),
            ColumnData::Dictionary {
                keys: dk,
                values: dv,
            },
        )],
        sel: None,
        raw_len: 5,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let fbytes = write_arrow_file(
        &["big_dict"],
        &[lt],
        std::slice::from_ref(&batch),
        ArrowWriteOptions::default(),
    )
    .unwrap();
    let (_, got) = read_arrow_file(
        Arc::new(OwnedReadAt::new(Arc::from(fbytes))),
        ArrowReadOptions::default(),
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(
        collect_rows(&got),
        vec![
            vec![ScalarValue::Utf8("k00000".into())],
            vec![ScalarValue::Utf8("k32767".into())],
            vec![ScalarValue::Utf8("k32768".into())],
            vec![ScalarValue::Utf8("k35000".into())],
            vec![ScalarValue::Utf8("k39999".into())],
        ]
    );

    // Explicit 8-bit and 64-bit signed/unsigned dictionary index schemas.
    for (bw, signed) in [(8, true), (8, false), (64, true), (64, false)] {
        let sch = ArrowSchema {
            big_endian: false,
            fields: vec![ArrowField {
                name: "c".into(),
                data_type: ArrowType::Utf8,
                nullable: true,
                dictionary: Some(ArrowDictEncoding {
                    id: 1,
                    index_bit_width: bw,
                    index_signed: signed,
                    is_ordered: false,
                }),
            }],
        };
        let dv = Arc::new(make_sv_col(&[Some("zero"), Some("one"), Some("two")]));
        let b = VectorBatch {
            columns: vec![ColumnVector::new(
                LogicalType::Dict {
                    key_bits: 16,
                    value_type: Box::new(LogicalType::Utf8),
                },
                ColumnData::Dictionary {
                    keys: DictKeys::from_u32_vec(vec![2, 0, 1], 3),
                    values: dv,
                },
            )],
            sel: None,
            raw_len: 3,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        let mut buf = Vec::new();
        let mut w = ArrowBatchWriter::new(ArrowWriteOptions {
            format: ArrowFormat::Stream,
            ..ArrowWriteOptions::default()
        });
        w.begin_arrow_schema(sch, &mut buf).unwrap();
        w.write_batch(&b, &mut buf).unwrap();
        w.finish(&mut buf).unwrap();
        let (_, dec) = read_arrow_stream(buf.as_slice(), ArrowReadOptions::default()).unwrap();
        assert_eq!(
            collect_rows(&dec),
            vec![
                vec![ScalarValue::Utf8("two".into())],
                vec![ScalarValue::Utf8("zero".into())],
                vec![ScalarValue::Utf8("one".into())],
            ],
            "dict index ({bw}, signed={signed}) roundtrip failed"
        );
    }
}

#[test]
fn cbor_rejects_outer_semantic_tag_wrapping_another_tag() {
    // Tag 2 (positive bignum) wrapping Tag 0 (RFC 3339 date-time) MUST fail.
    let t2_t0 = hex("c2 c0 74 32 30 31 33 2d 30 33 2d 32 31 54 32 30 3a 30 34 3a 30 30 5a");
    assert!(matches!(
        cbor::parse(&t2_t0),
        Err(CborError::InvalidTagContent(_, _))
    ));
    // Tag 24 (embedded CBOR) wrapping Tag 2 MUST fail.
    let t24_t2 = hex("d8 18 c2 41 01");
    assert!(matches!(
        cbor::parse(&t24_t2),
        Err(CborError::InvalidTagContent(_, _))
    ));
    // Tag 0 wrapping Tag 24 MUST fail.
    let t0_t24 = hex("c0 d8 18 41 00");
    assert!(matches!(
        cbor::parse(&t0_t24),
        Err(CborError::InvalidTagContent(_, _))
    ));
}

#[test]
fn cbor_deterministic_writer_canonicalizes_indefinite_tag4_decimal() {
    // Indefinite Tag 4 decimal: c4 9f 21 19 6a b3 ff -> canonical definite c4 82 21 19 6a b3.
    let indef_t4 = hex("c4 9f 21 19 6a b3 ff");
    let doc = cbor::parse(&indef_t4).unwrap();
    let det = cbor::to_bytes(&doc.tape, Some(&doc.facts), true).unwrap();
    assert_eq!(det, hex("c4 82 21 19 6a b3"));

    // Huge indefinite bignum Tag 4 decimal -> canonical definite array + definite bignum bytes.
    let huge_indef = hex("c4 9f 21 c2 5f 45 01 00 00 00 00 44 00 00 00 00 ff ff");
    let hdoc = cbor::parse(&huge_indef).unwrap();
    let hdet = cbor::to_bytes(&hdoc.tape, Some(&hdoc.facts), true).unwrap();
    assert_eq!(hdet, hex("c4 82 21 c2 49 01 00 00 00 00 00 00 00 00"));
}

#[test]
fn detect_binary_structural_validation_cbor_msgpack_png_elf_brotli() {
    // MsgPack map {"hello":"world"} must classify as MsgPack, NOT CBOR.
    let mp_map = hex("81 a5 68 65 6c 6c 6f a5 77 6f 72 6c 64");
    assert_eq!(sniff_bytes(&mp_map).format, Some(FormatId::MsgPack));

    // PNG and ELF headers must NOT misclassify as CBOR or MsgPack.
    let png =
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00";
    assert_eq!(sniff_bytes(png).format, None);
    let elf = b"\x7fELF\x02\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x02\x00\x3e\x00";
    assert_eq!(sniff_bytes(elf).format, None);

    // Valid Brotli bitstream (not valid CBOR/MsgPack) must reach Brotli detection.
    let brotli = &[0x8b, 0x02, 0x80, b'h', b'e', b'l', b'l', b'o', 0x03];
    let br = sniff_bytes(brotli);
    assert_eq!(br.format, None);
    assert_eq!(br.compression, CompressionKind::Brotli);
}

#[test]
fn detect_strict_json_and_ndjson_validation() {
    assert_ne!(
        sniff_bytes(b"{\"a\":1}\n{\"broken\ngarbage\n").format,
        Some(FormatId::Ndjson)
    );
    assert_ne!(sniff_bytes(b"{]").format, Some(FormatId::Json));
    assert_ne!(sniff_bytes(b"1 2 3").format, Some(FormatId::Json));
    assert_ne!(sniff_bytes(b"inf").format, Some(FormatId::Json));
    assert_ne!(sniff_bytes(b"01").format, Some(FormatId::Json));
    assert_eq!(sniff_bytes(b".5").format, Some(FormatId::Json5));
    assert_eq!(sniff_bytes(b"5.").format, Some(FormatId::Json5));
}

#[test]
fn detect_peek_reader_refills_after_partial_read_and_empty_read() {
    struct CountingReader<R> {
        inner: R,
        calls: Arc<AtomicUsize>,
    }
    impl<R: Read> Read for CountingReader<R> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.inner.read(buf)
        }
    }

    let payload: Vec<u8> = (0..256u16).map(|i| (i & 0xFF) as u8).collect();
    let calls = Arc::new(AtomicUsize::new(0));
    let mut pr = PeekReader::with_limit(
        CountingReader {
            inner: Cursor::new(payload.clone()),
            calls: Arc::clone(&calls),
        },
        256,
    );
    // Empty read must not touch inner reader.
    assert_eq!(pr.read(&mut []).unwrap(), 0);
    assert_eq!(calls.load(Ordering::Relaxed), 0);

    assert_eq!(pr.peek(100).unwrap().len(), 100);
    let mut chunk = [0u8; 80];
    pr.read_exact(&mut chunk).unwrap();
    assert_eq!(&chunk, &payload[..80]);
    // Subsequent peek(60) must refill unread window to 60 bytes (not stale 20).
    let p2 = pr.peek(60).unwrap();
    assert_eq!(p2.len(), 60);
    assert_eq!(p2, &payload[80..140]);
}

#[test]
fn msgpack_sort_keys_matches_utf8_order_and_odin() {
    let raw = hex("82 a1 62 01 a2 61 61 02"); // {"b":1,"aa":2}
    let doc = msgpack::parse(&raw).unwrap();
    let sorted = msgpack::to_bytes_with_options(
        &doc.tape,
        Some(&doc.facts),
        MsgPackWriteOptions {
            sort_keys: true,
            ..MsgPackWriteOptions::default()
        },
    )
    .unwrap();
    let expected = hex("82 a2 61 61 02 a1 62 01"); // {"aa":2,"b":1}
    assert_eq!(sorted, expected);

    // Must match write_scalar(Struct) with sort_keys: true.
    let mut sc_out = Vec::new();
    let mut w = MsgPackWriter::new(MsgPackWriteOptions {
        sort_keys: true,
        ..MsgPackWriteOptions::default()
    });
    w.write_scalar(
        &ScalarValue::Struct(vec![
            ("b".into(), ScalarValue::Int64(1)),
            ("aa".into(), ScalarValue::Int64(2)),
        ]),
        &mut sc_out,
    )
    .unwrap();
    assert_eq!(sc_out, expected);

    // Must match Odin `stury -S --to msgpack`.
    if let Some(odin_sorted) = run_odin_stury(&["-S", "--to", "msgpack"], br#"{"b":1,"aa":2}"#) {
        assert_eq!(sorted, odin_sorted);
    }
}

#[test]
fn arrow_compression_rejects_corrupt_zstd_lz4_bombs_dictid_trailing() {
    let batch = VectorBatch {
        columns: vec![ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(vec![1, 2, 3, 4]),
        )],
        sel: None,
        raw_len: 4,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };

    // 1. Corrupt Zstd buffer claiming 256 MiB uncompressed fails fast without OOM.
    let zstd_base = write_arrow_stream(
        &["x"],
        &[LogicalType::Int64],
        std::slice::from_ref(&batch),
        ArrowWriteOptions {
            compression: ArrowCompression::Zstd,
            ..ArrowWriteOptions::default()
        },
    )
    .unwrap();
    let zstd_bomb = replace_single_compressed_body(zstd_base, b"not_a_zstd_frame", 256 << 20);
    assert!(matches!(
        read_arrow_stream(zstd_bomb.as_slice(), ArrowReadOptions::default()),
        Err(ArrowError::Corrupt(_))
    ));

    // 2. LZ4 bad magic (must NOT fall back to raw LZ4!), DictID flag, and trailing bytes.
    let lz4_base = write_arrow_stream(
        &["x"],
        &[LogicalType::Int64],
        std::slice::from_ref(&batch),
        ArrowWriteOptions {
            compression: ArrowCompression::Lz4Frame,
            ..ArrowWriteOptions::default()
        },
    )
    .unwrap();
    let lz4_bad_magic = replace_single_compressed_body(lz4_base.clone(), &[0x40, 1, 2, 3, 4], 32);
    assert!(matches!(
        read_arrow_stream(lz4_bad_magic.as_slice(), ArrowReadOptions::default()),
        Err(ArrowError::Corrupt(_))
    ));

    let mut lz4_dictid = vec![0x04, 0x22, 0x4D, 0x18, 0x61, 0x40, 1, 2, 3, 4, 0];
    let hchk = (xxh32_seed0_test(&lz4_dictid[4..10]) >> 8) as u8;
    lz4_dictid[10] = hchk;
    let s_dictid = replace_single_compressed_body(lz4_base.clone(), &lz4_dictid, 32);
    assert!(matches!(
        read_arrow_stream(s_dictid.as_slice(), ArrowReadOptions::default()),
        Err(ArrowError::Unsupported(_))
    ));

    // Valid LZ4 frame + extra trailing byte after EndMark -> Corrupt.
    let mut lz4_trail = vec![0x04, 0x22, 0x4D, 0x18, 0x60, 0x40];
    lz4_trail.push((xxh32_seed0_test(&lz4_trail[4..6]) >> 8) as u8);
    lz4_trail.extend_from_slice(&(32u32 | 0x8000_0000).to_le_bytes());
    lz4_trail.extend_from_slice(&[0u8; 32]);
    lz4_trail.extend_from_slice(&0u32.to_le_bytes());
    lz4_trail.push(0x99); // trailing garbage
    let s_trail = replace_single_compressed_body(lz4_base, &lz4_trail, 32);
    assert!(matches!(
        read_arrow_stream(s_trail.as_slice(), ArrowReadOptions::default()),
        Err(ArrowError::Corrupt(_))
    ));
}

#[test]
fn binary_and_detect_edge_cases() {
    // CBOR NodeKind::Number (-9223372036854775809) without facts emits exact MT 1 (no float loss).
    let raw_neg = hex("3b 80 00 00 00 00 00 00 00");
    let doc_neg = cbor::parse(&raw_neg).unwrap();
    assert_eq!(cbor::to_bytes(&doc_neg.tape, None, false).unwrap(), raw_neg);
    // ScalarValue::Int128 in u64 range emits MT 0 even when !deterministic.
    let mut w = CborWriter::new(CborWriteOptions::default());
    let mut out = Vec::new();
    w.write_scalar(&ScalarValue::Int128(i128::from(i64::MAX) + 1), &mut out)
        .unwrap();
    assert_eq!(out, hex("1b 80 00 00 00 00 00 00 00"));

    // CBOR Tag 24 preserves inner DepthExceeded; Tag 0 enforces uppercase T/Z & 23:59 leap second.
    let deep_inner = vec![0x81u8; 10];
    let mut t24_deep = vec![0xD8, 0x18, 0x40 | deep_inner.len() as u8];
    t24_deep.extend_from_slice(&deep_inner);
    assert!(matches!(
        cbor::parse_with_options(
            &t24_deep,
            CborOptions {
                max_depth: 4,
                ..CborOptions::default()
            }
        ),
        Err(CborError::DepthExceeded(_))
    ));
    for bad_ts in [
        b"2013-03-21t20:04:00Z".as_slice(),
        b"2013-03-21T20:04:00z",
        b"2013-03-21 20:04:00Z",
        b"2016-12-31T12:00:60Z",
    ] {
        let mut buf = vec![0xC0, 0x60 | bad_ts.len() as u8];
        buf.extend_from_slice(bad_ts);
        assert!(
            matches!(cbor::parse(&buf), Err(CborError::InvalidTagContent(_, _))),
            "expected Tag 0 rejection for {:?}",
            String::from_utf8_lossy(bad_ts)
        );
    }
    // Valid UTC 23:59:60 expressed in +01:00 offset (00:59:60+01:00) must pass.
    let mut good_leap = vec![0xC0, 0x78, 25];
    good_leap.extend_from_slice(b"2017-01-01T00:59:60+01:00");
    assert!(cbor::parse(&good_leap).is_ok());

    // detect.rs XML leading comment, UTF-16 surrogate pair, binary FF FE, deflated XLSX.
    assert_eq!(
        sniff_bytes(b"<!-- header comment -->\n<root><a/></root>").format,
        Some(FormatId::Xml)
    );
    let mut u16_emoji = vec![0xFF, 0xFE];
    for unit in "{\"e\":\"😀\"}".encode_utf16() {
        u16_emoji.extend_from_slice(&unit.to_le_bytes());
    }
    let re = sniff_bytes(&u16_emoji);
    assert_eq!(
        (re.format, re.encoding),
        (Some(FormatId::Json), TextEncoding::Utf16Le)
    );

    // Binary payload starting with FF FE + odd length / control byte must NOT be classified as UTF-16LE.
    let bin_fffe = &[0xFF, 0xFE, 0x00, 0x01, 0x02];
    assert_eq!(sniff_bytes(bin_fffe).encoding, TextEncoding::Binary);

    // Deflated [Content_Types].xml in XLSX ZIP archive.
    // Raw deflate bytes for b"<Types>spreadsheetml</Types>" (stored-block deflate: 01 len ~len data).
    let ct_xml = b"<Types>spreadsheetml</Types>";
    let mut deflated = vec![0x01u8];
    let n = ct_xml.len() as u16;
    deflated.extend_from_slice(&n.to_le_bytes());
    deflated.extend_from_slice(&(!n).to_le_bytes());
    deflated.extend_from_slice(ct_xml);
    let mut xlsx_def = b"PK\x03\x04".to_vec();
    xlsx_def.resize(30, 0);
    xlsx_def[8] = 8; // method = DEFLATE
    xlsx_def[18..22].copy_from_slice(&(deflated.len() as u32).to_le_bytes());
    xlsx_def[26] = 19; // "[Content_Types].xml"
    xlsx_def.extend_from_slice(b"[Content_Types].xml");
    xlsx_def.extend_from_slice(&deflated);
    assert_eq!(sniff_bytes(&xlsx_def).format, Some(FormatId::Xlsx));
}

#[test]
fn detect_deep_binary_and_arrow_zstd_shared_dict_guards() {
    // Deep indefinite CBOR (17 levels) must terminate immediately and classify as CBOR.
    let mut deep_indef = vec![0x9Fu8; 16];
    deep_indef.push(0x00);
    assert_eq!(sniff_bytes(&deep_indef).format, Some(FormatId::Cbor));

    // Streaming peek (eof = false) with huge container count at depth limit must not spin.
    let mut cbor_huge = vec![0x81u8; 15];
    cbor_huge.extend_from_slice(&[0x9B, 0x7F, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00]);
    assert_eq!(
        sniff_bytes_with_eof(&cbor_huge, false).format,
        Some(FormatId::Cbor)
    );
    let mut mp_huge = vec![0x91u8; 15];
    mp_huge.extend_from_slice(&[0xDF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00]);
    assert_eq!(
        sniff_bytes_with_eof(&mp_huge, false).format,
        Some(FormatId::MsgPack)
    );

    // Valid 17-deep CBOR and MsgPack documents must be recognized cleanly.
    let mut cbor_17 = vec![0x81u8; 16];
    cbor_17.push(0x00);
    assert_eq!(sniff_bytes(&cbor_17).format, Some(FormatId::Cbor));
    let mut mp_17 = vec![0x91u8; 16];
    mp_17.push(0x00);
    assert_eq!(sniff_bytes(&mp_17).format, Some(FormatId::MsgPack));

    // Forged 10-byte Zstd frame claiming 256 MiB output must be rejected before allocation.
    let batch = VectorBatch {
        columns: vec![ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(vec![1, 2, 3, 4]),
        )],
        sel: None,
        raw_len: 4,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let mut stream = write_arrow_stream(
        &["x"],
        &[LogicalType::Int64],
        std::slice::from_ref(&batch),
        ArrowWriteOptions {
            compression: ArrowCompression::Zstd,
            ..ArrowWriteOptions::default()
        },
    )
    .unwrap();
    // Locate the first Zstd magic in the RecordBatch body and forge a 10-byte 1 KiB window frame
    // whose preceding 8-byte Arrow uncompressed-length header claims 256 MiB.
    let magic_pos = stream
        .windows(4)
        .position(|w| w == [0x28, 0xB5, 0x2F, 0xFD])
        .expect("zstd frame in stream");
    assert!(magic_pos >= 8);
    let claimed = (256usize << 20) as i64;
    stream[magic_pos - 8..magic_pos].copy_from_slice(&claimed.to_le_bytes());
    let forged_frame = [0x28u8, 0xB5, 0x2F, 0xFD, 0x00, 0x00, 0x0D, 0x00, 0x00, 0x00];
    if magic_pos + forged_frame.len() <= stream.len() {
        stream[magic_pos..magic_pos + forged_frame.len()].copy_from_slice(&forged_frame);
    }
    assert!(matches!(
        read_arrow_stream(stream.as_slice(), ArrowReadOptions::default()),
        Err(ArrowError::Corrupt(_))
    ));

    // Two columns sharing one dictionary id with conflicting batch-local dictionaries must fail.
    let shared_dict_schema = ArrowSchema {
        big_endian: false,
        fields: vec![
            ArrowField {
                name: "c1".into(),
                data_type: ArrowType::Utf8,
                nullable: true,
                dictionary: Some(ArrowDictEncoding {
                    id: 1,
                    index_bit_width: 32,
                    index_signed: true,
                    is_ordered: false,
                }),
            },
            ArrowField {
                name: "c2".into(),
                data_type: ArrowType::Utf8,
                nullable: true,
                dictionary: Some(ArrowDictEncoding {
                    id: 1,
                    index_bit_width: 32,
                    index_signed: true,
                    is_ordered: false,
                }),
            },
        ],
    };
    let lt_dict = LogicalType::Dict {
        key_bits: 32,
        value_type: Box::new(LogicalType::Utf8),
    };
    let conflict_batch = VectorBatch {
        columns: vec![
            ColumnVector::new(
                lt_dict.clone(),
                ColumnData::Dictionary {
                    keys: DictKeys::from_u32_vec(vec![0], 1),
                    values: Arc::new(make_sv_col(&[Some("alpha")])),
                },
            ),
            ColumnVector::new(
                lt_dict,
                ColumnData::Dictionary {
                    keys: DictKeys::from_u32_vec(vec![0], 1),
                    values: Arc::new(make_sv_col(&[Some("beta")])),
                },
            ),
        ],
        sel: None,
        raw_len: 1,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let mut aw = ArrowBatchWriter::new(ArrowWriteOptions::default());
    let mut out = Vec::new();
    aw.begin_arrow_schema(shared_dict_schema, &mut out).unwrap();
    assert!(aw.write_batch(&conflict_batch, &mut out).is_err());
}

#[test]
fn cbor_and_msgpack_parse_stream_each_parity_and_errors() {
    #[derive(Debug, PartialEq, Eq)]
    enum StreamErr {
        Cbor(CborError),
        Mp(MsgPackError),
        StopAt(usize),
    }
    impl From<CborError> for StreamErr {
        fn from(e: CborError) -> Self {
            Self::Cbor(e)
        }
    }
    impl From<MsgPackError> for StreamErr {
        fn from(e: MsgPackError) -> Self {
            Self::Mp(e)
        }
    }

    // Empty streams invoke callback 0 times.
    let mut called = 0usize;
    cbor::parse_stream_each::<CborError>(b"", |_, _| {
        called += 1;
        Ok(())
    })
    .unwrap();
    msgpack::parse_stream_each::<MsgPackError>(b"", |_, _| {
        called += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(called, 0);

    // --- CBOR multi-doc sequence: tagged, untagged, indefinite, container key, wide map (>=24) ---
    let mut cbor_seq = Vec::new();
    // 0: tagged RFC3339 timestamp (produces TreeFacts)
    cbor_seq.extend_from_slice(&hex(
        "c0 74 32 30 31 33 2d 30 33 2d 32 31 54 32 30 3a 30 34 3a 30 30 5a",
    ));
    // 1: plain object with int/float/str/bool/null (must see facts == None after reset)
    cbor_seq.extend_from_slice(&hex(
        "a3 61 61 19 03 e8 61 62 fb 3f f8 00 00 00 00 00 00 61 63 f5",
    ));
    // 2: map with array key {[1, 2]: "ok"} + indefinite array
    cbor_seq.extend_from_slice(&hex("a1 82 01 02 9f 62 6f 6b ff"));
    // 3: wide map with 26 keys (exercises >23 header splice in CborWriter)
    cbor_seq.push(0xB8);
    cbor_seq.push(26);
    for i in 0u8..26 {
        cbor_seq.extend_from_slice(&[0x62, b'k', b'a' + i, i % 24]);
    }
    // 4: custom tag 999 wrapping bignum tag 2 (re-populates TreeFacts)
    cbor_seq.extend_from_slice(&hex("d9 03 e7 c2 49 01 00 00 00 00 00 00 00 00"));

    let expected_cbor = cbor::parse_stream(&cbor_seq).unwrap();
    assert_eq!(expected_cbor.len(), 5);
    let mut seen_cbor = Vec::new();
    let mut seen_has_facts = Vec::new();
    cbor::parse_stream_each::<CborError>(&cbor_seq, |tape, facts| {
        seen_has_facts.push(facts.is_some());
        seen_cbor.push(cbor::to_bytes(tape, facts, false)?);
        Ok(())
    })
    .unwrap();
    assert_eq!(seen_has_facts, vec![true, false, false, false, true]);
    let expected_cbor_bytes: Vec<Vec<u8>> = expected_cbor
        .iter()
        .map(|d| cbor::to_bytes(&d.tape, (!d.facts.is_empty()).then_some(&d.facts), false).unwrap())
        .collect();
    assert_eq!(seen_cbor, expected_cbor_bytes);

    // CBOR malformed trailing bytes: delivers valid prefix, then returns matching error.
    let mut cbor_bad_tail = cbor_seq.clone();
    cbor_bad_tail.extend_from_slice(&[0x1C]); // invalid additional info 28
    let mut count = 0usize;
    let err = cbor::parse_stream_each::<CborError>(&cbor_bad_tail, |_, _| {
        count += 1;
        Ok(())
    })
    .unwrap_err();
    assert_eq!(count, 5);
    assert_eq!(err, cbor::parse_stream(&cbor_bad_tail).unwrap_err());

    // CBOR callback error propagation stops immediately before malformed trailing doc.
    let mut count = 0usize;
    let err = cbor::parse_stream_each::<StreamErr>(&cbor_bad_tail, |_, _| {
        count += 1;
        if count == 2 {
            return Err(StreamErr::StopAt(2));
        }
        Ok(())
    })
    .unwrap_err();
    assert_eq!(count, 2);
    assert_eq!(err, StreamErr::StopAt(2));

    // CBOR options enforcement (max_depth).
    let cbor_depth = hex("01 81 81 81 00");
    let mut count = 0usize;
    let err = cbor::parse_stream_each_with_options::<CborError>(
        &cbor_depth,
        CborOptions {
            max_depth: 2,
            ..CborOptions::default()
        },
        |_, _| {
            count += 1;
            Ok(())
        },
    )
    .unwrap_err();
    assert_eq!(count, 1);
    assert!(matches!(err, CborError::DepthExceeded(_)));

    // --- MsgPack multi-doc sequence: ext timestamp, plain, container key, wide map (>=16), ext ---
    let mut mp_seq = Vec::new();
    // 0: ext -1 timestamp32 (produces TreeFacts)
    mp_seq.extend_from_slice(&[0xD6, 0xFF, 0x65, 0x00, 0x00, 0x01]);
    // 1: plain object with int/float32/float64/bin/bool/null (facts == None after reset)
    mp_seq.extend_from_slice(&[
        0x83, 0xA1, b'a', 0xCD, 0x03, 0xE8, 0xA1, b'b', 0xCA, 0x3F, 0xC0, 0x00, 0x00, 0xA1, b'c',
        0xC4, 0x02, 0xDE, 0xAD,
    ]);
    // 2: map with array key {[1, 2]: "ok"}
    mp_seq.extend_from_slice(&[0x81, 0x92, 0x01, 0x02, 0xA2, b'o', b'k']);
    // 3: wide map with 18 keys (exercises >15 header splice in MsgPackWriter)
    mp_seq.extend_from_slice(&[0xDE, 0x00, 0x12]);
    for i in 0u8..18 {
        mp_seq.extend_from_slice(&[0xA2, b'k', b'a' + i, i]);
    }
    // 4: custom ext type 7 (re-populates TreeFacts)
    mp_seq.extend_from_slice(&[0xD5, 0x07, 0xCA, 0xFE]);

    let expected_mp = msgpack::parse_stream(&mp_seq).unwrap();
    assert_eq!(expected_mp.len(), 5);
    let mut seen_mp = Vec::new();
    let mut seen_mp_facts = Vec::new();
    msgpack::parse_stream_each::<MsgPackError>(&mp_seq, |tape, facts| {
        seen_mp_facts.push(facts.is_some());
        seen_mp.push(msgpack::to_bytes(tape, facts)?);
        Ok(())
    })
    .unwrap();
    assert_eq!(seen_mp_facts, vec![true, false, false, false, true]);
    let expected_mp_bytes: Vec<Vec<u8>> = expected_mp
        .iter()
        .map(|d| msgpack::to_bytes(&d.tape, (!d.facts.is_empty()).then_some(&d.facts)).unwrap())
        .collect();
    assert_eq!(seen_mp, expected_mp_bytes);

    // MsgPack malformed trailing reserved byte 0xC1: delivers prefix, then returns exact error.
    let mut mp_bad_tail = mp_seq.clone();
    mp_bad_tail.push(0xC1);
    let mut count = 0usize;
    let err = msgpack::parse_stream_each::<MsgPackError>(&mp_bad_tail, |_, _| {
        count += 1;
        Ok(())
    })
    .unwrap_err();
    assert_eq!(count, 5);
    assert_eq!(err, msgpack::parse_stream(&mp_bad_tail).unwrap_err());
    assert!(matches!(err, MsgPackError::ReservedByte(_)));

    // MsgPack callback error propagation stops immediately before malformed trailing doc.
    let mut count = 0usize;
    let err = msgpack::parse_stream_each::<StreamErr>(&mp_bad_tail, |_, _| {
        count += 1;
        if count == 2 {
            return Err(StreamErr::StopAt(2));
        }
        Ok(())
    })
    .unwrap_err();
    assert_eq!(count, 2);
    assert_eq!(err, StreamErr::StopAt(2));

    // MsgPack options enforcement (max_depth).
    let mp_depth = [0x01, 0x91, 0x91, 0x91, 0x00];
    let mut count = 0usize;
    let err = msgpack::parse_stream_each_with_options::<MsgPackError>(
        &mp_depth,
        MsgPackOptions {
            max_depth: 2,
            ..MsgPackOptions::default()
        },
        |_, _| {
            count += 1;
            Ok(())
        },
    )
    .unwrap_err();
    assert_eq!(count, 1);
    assert!(matches!(err, MsgPackError::DepthExceeded(_)));
}

#[test]
fn arrow_ipc_security_caps_and_non_aliasing_guards() {
    // 1. Cumulative materialized bytes across columns enforce `max_buffer_bytes` per batch.
    let n = 1024usize;
    let batch = OwnedBatch {
        columns: (0..4)
            .map(|_| ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![7i64; n])))
            .collect(),
        sel: None,
        raw_len: n,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let stream = write_arrow_stream(
        &["c0", "c1", "c2", "c3"],
        &[const { LogicalType::Int64 }; 4],
        &[batch],
        ArrowWriteOptions {
            compression: ArrowCompression::Lz4Frame,
            ..Default::default()
        },
    )
    .unwrap();
    // 4 cols * 1024 * 8 bytes = 32 KiB decompressed/materialized > 16 KiB cap (compressed body < 2 KiB).
    let err = read_arrow_stream(
        stream.as_slice(),
        ArrowReadOptions {
            max_buffer_bytes: 16 * 1024,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, ArrowError::OutOfMemory));

    // 2. Shared dict_id with conflicting data_type across two fields is rejected.
    let dict_str_col = {
        let dvals = Arc::new(ColumnVector::new(
            LogicalType::Utf8,
            ColumnData::StringView {
                views: vec![StringView::new_inline(b"hi")],
                buffers: BufferBackingList::Empty,
            },
        ));
        ColumnVector::new(
            LogicalType::Dict {
                key_bits: 32,
                value_type: Box::new(LogicalType::Utf8),
            },
            ColumnData::Dictionary {
                keys: DictKeys::U32(vec![0]),
                values: dvals,
            },
        )
    };
    let dict_i32_col = {
        let dvals = Arc::new(ColumnVector::new(
            LogicalType::Int32,
            ColumnData::FlatI32(vec![42]),
        ));
        ColumnVector::new(
            LogicalType::Dict {
                key_bits: 32,
                value_type: Box::new(LogicalType::Int32),
            },
            ColumnData::Dictionary {
                keys: DictKeys::U32(vec![0]),
                values: dvals,
            },
        )
    };
    let mut mixed_dict_stream = write_arrow_stream(
        &["a", "b"],
        &[
            LogicalType::Dict {
                key_bits: 32,
                value_type: Box::new(LogicalType::Utf8),
            },
            LogicalType::Dict {
                key_bits: 32,
                value_type: Box::new(LogicalType::Int32),
            },
        ],
        &[OwnedBatch {
            columns: vec![dict_str_col, dict_i32_col],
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
    // Mutate the second field's DictionaryEncoding.id from 1i64 to 0i64 inside the Schema message
    // (making both fields share dict_id = 0 with conflicting Utf8 vs Int32 types).
    let schema_meta_len = i32::from_le_bytes(mixed_dict_stream[4..8].try_into().unwrap()) as usize;
    let schema_fb = &mut mixed_dict_stream[8..8 + schema_meta_len];
    let id1_pos = schema_fb
        .windows(8)
        .rposition(|w| w == 1i64.to_le_bytes())
        .expect("locate dict_id = 1 in Schema");
    schema_fb[id1_pos..id1_pos + 8].copy_from_slice(&0i64.to_le_bytes());
    let err =
        read_arrow_stream(mixed_dict_stream.as_slice(), ArrowReadOptions::default()).unwrap_err();
    assert!(matches!(err, ArrowError::Corrupt(_)));

    // 3. Delta dictionary cumulative bytes capped by `max_buffer_bytes`.
    let dict_schema = [LogicalType::Dict {
        key_bits: 32,
        value_type: Box::new(LogicalType::Utf8),
    }];
    let mut dict_batches = Vec::new();
    let (mut all_views, mut all_slab) = (Vec::new(), Vec::new());
    for b in 0..8usize {
        for r in 0..64usize {
            let s = format!("dict_entry_{b:02}_{r:03}_padding_bytes");
            let off = all_slab.len() as u32;
            all_slab.extend_from_slice(s.as_bytes());
            all_views.push(StringView::try_new_outline(s.as_bytes(), 0, off).unwrap());
        }
        let dvals = Arc::new(ColumnVector::new(
            LogicalType::Utf8,
            ColumnData::StringView {
                views: all_views.clone(),
                buffers: BufferBackingList::One(BufferBacking::from_vec(all_slab.clone())),
            },
        ));
        let col = ColumnVector::new(
            dict_schema[0].clone(),
            ColumnData::Dictionary {
                keys: DictKeys::U32((0..64u32).collect()),
                values: dvals,
            },
        );
        dict_batches.push(OwnedBatch {
            columns: vec![col],
            sel: None,
            raw_len: 64,
            batch_seq: b as u64,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        });
    }
    let dict_stream = write_arrow_stream(
        &["s"],
        &dict_schema,
        &dict_batches,
        ArrowWriteOptions::default(),
    )
    .unwrap();
    let err = read_arrow_stream(
        dict_stream.as_slice(),
        ArrowReadOptions {
            max_buffer_bytes: 8 * 1024,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, ArrowError::OutOfMemory));

    // 4. Utf8View batch with 20,000 rows aliasing one 64 KiB variadic buffer validates linearly.
    let big_str = "é".repeat(32_768); // 65,536 bytes of valid multi-byte UTF-8
    let view_rows = 20_000usize;
    let sv = StringView::try_new_outline(big_str.as_bytes(), 0, 0).unwrap();
    let view_batch = OwnedBatch {
        columns: vec![ColumnVector::new(
            LogicalType::Utf8,
            ColumnData::StringView {
                views: vec![sv; view_rows],
                buffers: BufferBackingList::One(BufferBacking::from_vec(
                    big_str.as_bytes().to_vec(),
                )),
            },
        )],
        sel: None,
        raw_len: view_rows,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let view_stream = write_arrow_stream(
        &["v"],
        &[LogicalType::Utf8],
        &[view_batch],
        ArrowWriteOptions {
            use_string_view: true,
            ..Default::default()
        },
    )
    .unwrap();
    let (_, decoded) =
        read_arrow_stream(view_stream.as_slice(), ArrowReadOptions::default()).unwrap();
    assert_eq!(decoded.len(), 1);
    assert_eq!(decoded[0].raw_len, view_rows);

    // 5. Overlapping Footer::batches blocks in an Arrow IPC File are rejected.
    let b1 = OwnedBatch {
        columns: vec![ColumnVector::new(
            LogicalType::Int32,
            ColumnData::FlatI32(vec![1, 2]),
        )],
        sel: None,
        raw_len: 2,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let mut file_bytes = write_arrow_file(
        &["x"],
        &[LogicalType::Int32],
        &[b1.clone(), b1],
        ArrowWriteOptions::default(),
    )
    .unwrap();
    // Corrupt the second IpcBlock in the Footer to duplicate the first IpcBlock's exact 24 bytes.
    let flen = i32::from_le_bytes(
        file_bytes[file_bytes.len() - 10..file_bytes.len() - 6]
            .try_into()
            .unwrap(),
    ) as usize;
    let fstart = file_bytes.len() - 10 - flen;
    let footer = &mut file_bytes[fstart..fstart + flen];
    // Locate the 2-element recordBatches struct vector (`count = 2u32` followed by 2 * 24-byte blocks).
    let pos = footer
        .windows(12)
        .position(|w| {
            w[0..4] == 2u32.to_le_bytes()
                && i64::from_le_bytes(w[4..12].try_into().unwrap()) >= 8
                && (i64::from_le_bytes(w[4..12].try_into().unwrap()) as usize) < fstart
        })
        .expect("locate Footer::recordBatches");
    let first_blk: [u8; 24] = footer[pos + 4..pos + 28].try_into().unwrap();
    footer[pos + 28..pos + 52].copy_from_slice(&first_blk);
    let err = ArrowFileSource::from_shared(Arc::from(file_bytes), ArrowReadOptions::default())
        .err()
        .expect("duplicate Footer::batches block must be rejected");
    assert!(matches!(err, ArrowError::Corrupt(_)));
}

#[test]
fn cbor_and_msgpack_parse_stream_enforces_cumulative_budget_without_amplification() {
    let tiny_items = vec![0x00u8; 50_000];
    let cbor_err = cbor::parse_stream_with_options(
        &tiny_items,
        CborOptions {
            max_bytes: 512 * 1024,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(cbor_err, CborError::LimitExceeded(_)));

    let mp_err = msgpack::parse_stream_with_options(
        &tiny_items,
        MsgPackOptions {
            max_bytes: 512 * 1024,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(mp_err, MsgPackError::LimitExceeded(_)));

    // Small stream parses cleanly with exact 1-node tapes.
    let small = vec![0x00u8; 64];
    let cdocs = cbor::parse_stream(&small).unwrap();
    let mdocs = msgpack::parse_stream(&small).unwrap();
    assert_eq!(cdocs.len(), 64);
    assert_eq!(mdocs.len(), 64);
    assert!(cdocs.iter().all(|d| d.tape.nodes().len() == 1));
    assert!(mdocs.iter().all(|d| d.tape.nodes().len() == 1));
}

#[test]
fn arrow_delta_dict_validity_growth_preserves_live_dict_budget() {
    let schema = ArrowSchema {
        big_endian: false,
        fields: vec![
            ArrowField {
                name: "d0".into(),
                data_type: ArrowType::Bool,
                nullable: true,
                dictionary: Some(ArrowDictEncoding {
                    id: 0,
                    index_bit_width: 32,
                    index_signed: true,
                    is_ordered: false,
                }),
            },
            ArrowField {
                name: "d1".into(),
                data_type: ArrowType::Int32,
                nullable: true,
                dictionary: Some(ArrowDictEncoding {
                    id: 1,
                    index_bit_width: 32,
                    index_signed: true,
                    is_ordered: false,
                }),
            },
        ],
    };
    let lt0 = LogicalType::Dict {
        key_bits: 32,
        value_type: Box::new(LogicalType::Bool),
    };
    let lt1 = LogicalType::Dict {
        key_bits: 32,
        value_type: Box::new(LogicalType::Int32),
    };

    // Batch 0: d0 has 8,192 all-valid Bools (8,192 bytes, no validity bitmap);
    // d1 has 2,048 Int32s (8,192 bytes). Total live dict bytes = 16,384.
    let d0_init = Arc::new(ColumnVector::new(
        LogicalType::Bool,
        ColumnData::FlatBool(vec![1; 8_192]),
    ));
    let d1_live = Arc::new(ColumnVector::new(
        LogicalType::Int32,
        ColumnData::FlatI32((0..2_048i32).collect()),
    ));
    let b0 = OwnedBatch {
        columns: vec![
            ColumnVector::new(
                lt0.clone(),
                ColumnData::Dictionary {
                    keys: DictKeys::U32(vec![0]),
                    values: Arc::clone(&d0_init),
                },
            ),
            ColumnVector::new(
                lt1.clone(),
                ColumnData::Dictionary {
                    keys: DictKeys::U32(vec![0]),
                    values: Arc::clone(&d1_live),
                },
            ),
        ],
        sel: None,
        raw_len: 1,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };

    // Batch 1: 1-row delta to d0 introducing a NULL (triggers a 1,032-byte validity bitmap on d0!).
    let mut d0_with_null_bm = ValidityBitmap::all_valid(8_193);
    d0_with_null_bm.set_null(8_192);
    let mut d0_ext_vals = vec![1u8; 8_193];
    d0_ext_vals[8_192] = 0;
    let d0_ext = Arc::new(ColumnVector::with_validity(
        LogicalType::Bool,
        ColumnData::FlatBool(d0_ext_vals),
        Some(d0_with_null_bm),
    ));
    let b1 = OwnedBatch {
        columns: vec![
            ColumnVector::new(
                lt0.clone(),
                ColumnData::Dictionary {
                    keys: DictKeys::U32(vec![8_192]),
                    values: d0_ext,
                },
            ),
            ColumnVector::new(
                lt1.clone(),
                ColumnData::Dictionary {
                    keys: DictKeys::U32(vec![1]),
                    values: Arc::clone(&d1_live),
                },
            ),
        ],
        sel: None,
        raw_len: 1,
        batch_seq: 1,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };

    // Batch 2: replace d0 (non-delta) with 12,288 all-valid Bools (12,288 bytes).
    // Combined live dict bytes = 8,192 (d1) + 12,288 (d0) = 20,480 bytes.
    let d0_rep = Arc::new(ColumnVector::new(
        LogicalType::Bool,
        ColumnData::FlatBool(vec![0; 12_288]),
    ));
    let b2 = OwnedBatch {
        columns: vec![
            ColumnVector::new(
                lt0,
                ColumnData::Dictionary {
                    keys: DictKeys::U32(vec![0]),
                    values: d0_rep,
                },
            ),
            ColumnVector::new(
                lt1,
                ColumnData::Dictionary {
                    keys: DictKeys::U32(vec![2]),
                    values: d1_live,
                },
            ),
        ],
        sel: None,
        raw_len: 1,
        batch_seq: 2,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };

    let mut stream = Vec::new();
    let mut w = ArrowBatchWriter::new(ArrowWriteOptions {
        format: ArrowFormat::Stream,
        ..ArrowWriteOptions::default()
    });
    w.begin_arrow_schema(schema, &mut stream).unwrap();
    w.write_batch(&b0, &mut stream).unwrap();
    w.write_batch(&b1, &mut stream).unwrap();
    w.write_batch(&b2, &mut stream).unwrap();
    w.finish(&mut stream).unwrap();

    // Streaming with dropped batches (no Arc clone amplification):
    // 1) Budget 16,600 allows b0 (16,384 B) but MUST reject b1 because d0's new validity bitmap
    //    adds 1,032 B (16,384 + 1 + 1,032 = 17,417 > 16,600).
    let mut r_tight = ArrowStreamReader::try_new(
        stream.as_slice(),
        ArrowReadOptions {
            max_buffer_bytes: 16_600,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(r_tight.next_batch().unwrap().is_some());
    assert!(matches!(r_tight.next_batch(), Err(ArrowError::OutOfMemory)));

    // 2) Budget 20,000 allows b0 (16,384 B) and b1 (17,417 B), and MUST reject b2 (20,480 B) —
    //    proving replacing d0 did NOT wipe d1's 8,192 B from `dict_bytes`!
    let mut r_rep = ArrowStreamReader::try_new(
        stream.as_slice(),
        ArrowReadOptions {
            max_buffer_bytes: 20_000,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(r_rep.next_batch().unwrap().is_some());
    assert!(r_rep.next_batch().unwrap().is_some());
    assert!(matches!(r_rep.next_batch(), Err(ArrowError::OutOfMemory)));

    // 3) Budget 24,000 succeeds for all 3 batches.
    let mut r_ok = ArrowStreamReader::try_new(
        stream.as_slice(),
        ArrowReadOptions {
            max_buffer_bytes: 24_000,
            ..Default::default()
        },
    )
    .unwrap();
    let mut count = 0usize;
    while let Some(_b) = r_ok.next_batch().unwrap() {
        count += 1;
    }
    assert_eq!(count, 3);
}

#[test]
fn arrow_delta_dict_many_single_row_null_deltas_and_retained_clone_budget() {
    let schema = ArrowSchema {
        big_endian: false,
        fields: vec![ArrowField {
            name: "n".into(),
            data_type: ArrowType::Int32,
            nullable: true,
            dictionary: Some(ArrowDictEncoding {
                id: 0,
                index_bit_width: 32,
                index_signed: true,
                is_ordered: false,
            }),
        }],
    };
    let lt = LogicalType::Dict {
        key_bits: 32,
        value_type: Box::new(LogicalType::Int32),
    };

    // Start with a 1,024-entry nullable dictionary (4 KiB + 128 B validity), then emit 32
    // alternating RecordBatch + 1-row delta DictionaryBatch messages.
    let mut vals: Vec<i32> = (0..1_024i32).collect();
    let mut bm = ValidityBitmap::all_valid(1_024);
    bm.set_null(0);
    let mut stream = Vec::new();
    let mut w = ArrowBatchWriter::new(ArrowWriteOptions {
        format: ArrowFormat::Stream,
        ..ArrowWriteOptions::default()
    });
    w.begin_arrow_schema(schema, &mut stream).unwrap();
    for step in 0..32usize {
        let dcol = Arc::new(ColumnVector::with_validity(
            LogicalType::Int32,
            ColumnData::FlatI32(vals.clone()),
            Some(bm.clone()),
        ));
        let idx = (vals.len() - 1) as u32;
        let b = OwnedBatch {
            columns: vec![ColumnVector::new(
                lt.clone(),
                ColumnData::Dictionary {
                    keys: DictKeys::U32(vec![idx]),
                    values: dcol,
                },
            )],
            sel: None,
            raw_len: 1,
            batch_seq: step as u64,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        w.write_batch(&b, &mut stream).unwrap();
        vals.push(1_024 + step as i32);
        bm.push(step % 2 == 0);
    }
    w.finish(&mut stream).unwrap();

    // Streaming reader dropping each batch keeps `Arc::strong_count == 1`, mutating the validity
    // bitmap in place with zero clones under a tight 16 KiB cap.
    let mut sr = ArrowStreamReader::try_new(
        stream.as_slice(),
        ArrowReadOptions {
            max_buffer_bytes: 16 * 1024,
            ..Default::default()
        },
    )
    .unwrap();
    let mut seen = Vec::new();
    while let Some(b) = sr.next_batch().unwrap() {
        seen.push(b.columns[0].slice_row_scalar(0));
    }
    assert_eq!(seen.len(), 32);
    assert_eq!(seen[0], ScalarValue::Int32(1_023));
    assert_eq!(seen[1], ScalarValue::Int32(1_024));
    assert_eq!(seen[2], ScalarValue::Null);
    assert_eq!(seen[3], ScalarValue::Int32(1_026));

    // `read_arrow_stream` retains every `OwnedBatch`, forcing `Arc::make_mut` to clone ~4.2 KiB
    // on each of the 31 deltas (~130 KiB cumulative) -> rejected under a 32 KiB cap!
    let err = read_arrow_stream(
        stream.as_slice(),
        ArrowReadOptions {
            max_buffer_bytes: 32 * 1024,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, ArrowError::OutOfMemory));
}

#[test]
fn arrow_utf8_view_aliased_variadic_buffers_validate_once() {
    let big_str = "é".repeat(32_768); // 65,536 bytes of valid multi-byte UTF-8
    let small_str = "0123456789abcdef"; // 16 bytes outline string
    let k = 2_000usize;
    let mut buffers = BufferBackingList::new();
    let _ = buffers.push(BufferBacking::from_vec(big_str.as_bytes().to_vec()));
    for _ in 1..k {
        let _ = buffers.push(BufferBacking::from_vec(small_str.as_bytes().to_vec()));
    }
    let mut views = Vec::with_capacity(k);
    views.push(StringView::try_new_outline(big_str.as_bytes(), 0, 0).unwrap());
    for bi in 1..k {
        views.push(StringView::try_new_outline(small_str.as_bytes(), bi as u32, 0).unwrap());
    }
    let batch = OwnedBatch {
        columns: vec![ColumnVector::new(
            LogicalType::Utf8,
            ColumnData::StringView { views, buffers },
        )],
        sel: None,
        raw_len: k,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let mut stream = write_arrow_stream(
        &["v"],
        &[LogicalType::Utf8],
        &[batch],
        ArrowWriteOptions {
            use_string_view: true,
            ..Default::default()
        },
    )
    .unwrap();

    // Locate the RecordBatch message (2nd IPC message after Schema).
    let schema_mlen = i32::from_le_bytes(stream[4..8].try_into().unwrap()) as usize;
    let rb_start = 8 + schema_mlen;
    assert_eq!(
        &stream[rb_start..rb_start + 4],
        &0xFFFF_FFFFu32.to_le_bytes()
    );
    let rb_mlen =
        i32::from_le_bytes(stream[rb_start + 4..rb_start + 8].try_into().unwrap()) as usize;
    let rb_meta = &mut stream[rb_start + 8..rb_start + 8 + rb_mlen];
    let body_start = rb_start + 8 + rb_mlen;

    // Locate the `buffers` vector (`count = k + 2` 16-byte `(offset, length)` structs):
    // buf[0] = validity (0, 0), buf[1] = views (0, k*16), buf[2] = variadic[0] (off0, 65536).
    let buf_count = (k + 2) as u32;
    let views_len = (k * 16) as i64;
    let vec_pos = rb_meta
        .windows(4 + 3 * 16)
        .position(|w| {
            w[0..4] == buf_count.to_le_bytes()
                && i64::from_le_bytes(w[4 + 16 + 8..4 + 32].try_into().unwrap()) == views_len
                && i64::from_le_bytes(w[4 + 32 + 8..4 + 48].try_into().unwrap()) == 65_536
        })
        .expect("locate RecordBatch::buffers vector");
    let views_off = i64::from_le_bytes(
        rb_meta[vec_pos + 4 + 16..vec_pos + 4 + 24]
            .try_into()
            .unwrap(),
    ) as usize;
    let var0_entry: [u8; 16] = rb_meta[vec_pos + 4 + 32..vec_pos + 4 + 48]
        .try_into()
        .unwrap();
    let var0_off = i64::from_le_bytes(var0_entry[0..8].try_into().unwrap());

    // 1. Point all `k` variadic buffers to the exact same `(var0_off, 65_536)` slice and point
    //    each row `bi` to `(bi, off=0, len=65_536)`.
    for bi in 1..k {
        let entry_off = vec_pos + 4 + (2 + bi) * 16;
        rb_meta[entry_off..entry_off + 16].copy_from_slice(&var0_entry);
    }
    let prefix = &big_str.as_bytes()[..4];
    let views_raw = &mut stream[body_start + views_off..body_start + views_off + k * 16];
    for bi in 1..k {
        let slot = &mut views_raw[bi * 16..(bi + 1) * 16];
        slot[0..4].copy_from_slice(&(65_536i32).to_le_bytes());
        slot[4..8].copy_from_slice(prefix);
        slot[8..12].copy_from_slice(&(bi as i32).to_le_bytes());
        slot[12..16].copy_from_slice(&0i32.to_le_bytes());
    }

    let (_, decoded) = read_arrow_stream(stream.as_slice(), ArrowReadOptions::default()).unwrap();
    assert_eq!(decoded.len(), 1);
    assert_eq!(decoded[0].raw_len, k);
    assert_eq!(
        decoded[0].columns[0].slice_row_scalar(k - 1),
        ScalarValue::Utf8(big_str.as_str().into())
    );

    // 2. Splitting a multi-byte UTF-8 character on an aliased buffer is still rejected.
    let mut bad_boundary = stream.clone();
    let bad_slot = &mut bad_boundary[body_start + views_off + 16..body_start + views_off + 32];
    bad_slot[0..4].copy_from_slice(&(65_534i32).to_le_bytes());
    bad_slot[4..8].copy_from_slice(&big_str.as_bytes()[1..5]);
    bad_slot[12..16].copy_from_slice(&1i32.to_le_bytes());
    let err = read_arrow_stream(bad_boundary.as_slice(), ArrowReadOptions::default()).unwrap_err();
    assert!(matches!(err, ArrowError::Corrupt(_)));

    // 3. Shifted overlapping variadic buffer slices (`off0 + 2*bi`) hit the total UTF-8 scan cap
    //    instead of quadratic validation.
    let mut shifted = stream;
    let rb_meta2 = &mut shifted[rb_start + 8..rb_start + 8 + rb_mlen];
    for bi in 1..k {
        let shift = (bi * 2) as i64;
        let entry_off = vec_pos + 4 + (2 + bi) * 16;
        rb_meta2[entry_off..entry_off + 8].copy_from_slice(&(var0_off + shift).to_le_bytes());
        rb_meta2[entry_off + 8..entry_off + 16].copy_from_slice(&(65_536 - shift).to_le_bytes());
    }
    let views_raw2 = &mut shifted[body_start + views_off..body_start + views_off + k * 16];
    for bi in 1..k {
        let len = (65_536 - bi * 2) as i32;
        views_raw2[bi * 16..bi * 16 + 4].copy_from_slice(&len.to_le_bytes());
    }
    let err_shift = read_arrow_stream(shifted.as_slice(), ArrowReadOptions::default()).unwrap_err();
    assert!(matches!(err_shift, ArrowError::OutOfMemory));
}

#[cfg(all(feature = "fmt-xml", feature = "fmt-html", feature = "fmt-json"))]
#[test]
fn xml_and_html_tapes_project_into_cbor_and_msgpack_matching_json() {
    use stury::formats::html::parse_html;
    use stury::formats::json::write::JsonWriter;
    use stury::formats::xml::parse_xml_to_tape;
    use stury::model::format::FormatId;
    use stury::model::write::{FormatWriter, WriteOptions};

    let (xml_tape, _) =
        parse_xml_to_tape(br#"<root id="1"><item>a</item><item>b</item></root>"#).unwrap();
    let (html_tape, _) = parse_html(b"<!DOCTYPE html><p class=\"hi\">hello</p>").unwrap();

    for tape in [&xml_tape, &html_tape] {
        let mut expected_json = Vec::new();
        let mut jw = JsonWriter::new(
            FormatId::Json,
            WriteOptions {
                compact: true,
                ..WriteOptions::default()
            },
        )
        .unwrap();
        jw.write_tree(tape, None, &mut expected_json).unwrap();
        jw.finish(&mut expected_json).unwrap();

        let mut cbor_bytes = Vec::new();
        let mut cw = CborWriter::new(CborWriteOptions::default());
        cw.write_tree(tape, None, &mut cbor_bytes).unwrap();
        cw.finish(&mut cbor_bytes).unwrap();
        assert_ne!(cbor_bytes, [0xF6], "CBOR must not emit silent null");
        let cbor_rt = cbor::parse(&cbor_bytes).unwrap();
        let mut cbor_json = Vec::new();
        let mut jw2 = JsonWriter::new(
            FormatId::Json,
            WriteOptions {
                compact: true,
                ..WriteOptions::default()
            },
        )
        .unwrap();
        jw2.write_tree(&cbor_rt.tape, None, &mut cbor_json).unwrap();
        jw2.finish(&mut cbor_json).unwrap();
        assert_eq!(cbor_json, expected_json);

        let mut mp_bytes = Vec::new();
        let mut mw = MsgPackWriter::new(MsgPackWriteOptions::default());
        mw.write_tree(tape, None, &mut mp_bytes).unwrap();
        mw.finish(&mut mp_bytes).unwrap();
        assert_ne!(mp_bytes, [0xC0], "MsgPack must not emit silent null");
        let mp_rt = msgpack::parse(&mp_bytes).unwrap();
        let mut mp_json = Vec::new();
        let mut jw3 = JsonWriter::new(
            FormatId::Json,
            WriteOptions {
                compact: true,
                ..WriteOptions::default()
            },
        )
        .unwrap();
        jw3.write_tree(&mp_rt.tape, None, &mut mp_json).unwrap();
        jw3.finish(&mut mp_json).unwrap();
        assert_eq!(mp_json, expected_json);
    }
}

#[test]
fn arrow_scattered_projection_avoids_unprojected_reads_and_late_materializes_predicates() {
    use stury::model::columnar::{CmpOp, PredicateOp};

    struct CountingReadAt {
        inner: OwnedReadAt,
        bytes_read: AtomicUsize,
    }
    impl ReadAt for CountingReadAt {
        fn len(&self) -> u64 {
            self.inner.len()
        }
        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
            self.bytes_read.fetch_add(buf.len(), Ordering::Relaxed);
            self.inner.read_exact_at(offset, buf)
        }
    }

    // 7-column schema: [0:id, 1:cat, 2:pad_big_utf8, 3:val, 4:pad_f64, 5:pad_i64, 6:tag_utf8]
    // 3 batches:
    //   batch 0: 0 rows match (cat >= 50)
    //   batch 1: ~20% rows match (cat < 20 && val > 100.0), mixed inline/outline/null tags
    //   batch 2: 100% rows match (cat < 20 && val > 100.0)
    let names = ["id", "cat", "pad_a", "val", "pad_b", "pad_c", "tag"];
    let ltypes = [
        LogicalType::Int64,
        LogicalType::Int64,
        LogicalType::Utf8,
        LogicalType::Float64,
        LogicalType::Float64,
        LogicalType::Int64,
        LogicalType::Utf8,
    ];
    let n_rows = 2_000usize;
    let big_pad = "P".repeat(128);
    let make_batch = |bi: usize| -> OwnedBatch {
        let mut ids = Vec::with_capacity(n_rows);
        let mut cats = Vec::with_capacity(n_rows);
        let mut pad_a = Vec::with_capacity(n_rows);
        let mut vals = Vec::with_capacity(n_rows);
        let mut pad_b = Vec::with_capacity(n_rows);
        let mut pad_c = Vec::with_capacity(n_rows);
        let mut tags: Vec<Option<String>> = Vec::with_capacity(n_rows);
        for r in 0..n_rows {
            ids.push((bi * n_rows + r) as i64);
            let cat = match bi {
                0 => 50 + (r % 50) as i64,
                1 => (r % 50) as i64,
                _ => (r % 10) as i64,
            };
            let val = match bi {
                0 => 50.0,
                1 => ((r * 7) % 200) as f64,
                _ => 150.0 + (r % 20) as f64,
            };
            cats.push(cat);
            pad_a.push(Some(big_pad.as_str()));
            vals.push(val);
            pad_b.push(val * 2.0);
            pad_c.push(cat * 10);
            if r % 11 == 0 {
                tags.push(None);
            } else if r % 2 == 0 {
                tags.push(Some(format!("t_{bi}_{r}"))); // inline <= 12B
            } else {
                tags.push(Some(format!("outline_tag_value_{bi}_{r:05}"))); // > 12B outline
            }
        }
        let tag_refs: Vec<Option<&str>> = tags.iter().map(|o| o.as_deref()).collect();
        OwnedBatch {
            columns: vec![
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(ids)),
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(cats)),
                make_sv_col(&pad_a),
                ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(vals)),
                ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(pad_b)),
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(pad_c)),
                make_sv_col(&tag_refs),
            ],
            sel: None,
            raw_len: n_rows,
            batch_seq: bi as u64,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        }
    };
    let input_batches = vec![make_batch(0), make_batch(1), make_batch(2)];
    let file_bytes: Arc<[u8]> = Arc::from(
        write_arrow_file(
            &names,
            &ltypes,
            &input_batches,
            ArrowWriteOptions::default(),
        )
        .unwrap(),
    );

    // 1. Projection-aware scattered read_exact_at skips unprojected columns (~50%+ I/O saved).
    let counting = Arc::new(CountingReadAt {
        inner: OwnedReadAt::new(Arc::clone(&file_bytes)),
        bytes_read: AtomicUsize::new(0),
    });
    let proj = vec![1, 3, 6]; // [cat, val, tag]
    let (_, proj_batches) = read_arrow_file(
        Arc::clone(&counting) as Arc<dyn ReadAt>,
        ArrowReadOptions {
            projection: Some(proj.clone()),
            ..ArrowReadOptions::default()
        },
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let bytes_proj = counting.bytes_read.load(Ordering::Relaxed);
    assert!(
        bytes_proj * 2 < file_bytes.len(),
        "expected scattered projection read ({bytes_proj} B) < 50% of file ({} B)",
        file_bytes.len()
    );
    let expected_proj_rows: Vec<Vec<ScalarValue>> = collect_rows(&input_batches)
        .into_iter()
        .map(|row| proj.iter().map(|&ci| row[ci].clone()).collect())
        .collect();
    assert_eq!(collect_rows(&proj_batches), expected_proj_rows);

    // 2. Predicate pushdown + late materialization across scattered ReadAt and shared Arc<[u8]>.
    let preds = vec![
        ScanPredicate {
            col: 0, // projected col 0 = cat
            op: PredicateOp::Cmp(CmpOp::Lt, ScalarValue::Int64(20)),
        },
        ScanPredicate {
            col: 1, // projected col 1 = val
            op: PredicateOp::Cmp(CmpOp::Gt, ScalarValue::Float64(100.0)),
        },
    ];
    let expected_filtered: Vec<Vec<ScalarValue>> = expected_proj_rows
        .into_iter()
        .filter(|r| {
            matches!((&r[0], &r[1]), (ScalarValue::Int64(c), ScalarValue::Float64(v)) if *c < 20 && *v > 100.0)
        })
        .collect();

    let counting_pred = Arc::new(CountingReadAt {
        inner: OwnedReadAt::new(Arc::clone(&file_bytes)),
        bytes_read: AtomicUsize::new(0),
    });
    let src_scattered = ArrowFileSource::new(
        Arc::clone(&counting_pred) as Arc<dyn ReadAt>,
        ArrowReadOptions {
            projection: Some(proj.clone()),
            ..ArrowReadOptions::default()
        },
    )
    .unwrap()
    .with_predicates(preds.clone());
    let (par_out, _, _) = PipelineGraph::new()
        .execute_dag(
            &[&src_scattered],
            &ThreadPoolExecutor::new(4),
            &NeverCancel,
            &NoopClock,
        )
        .unwrap();
    // Batch 0 had 0 matches and was skipped entirely without reading its tag buffers!
    assert_eq!(par_out.len(), 2);
    assert!(par_out.iter().all(|b| b.sel.is_none()));
    let mut par_sorted = par_out;
    par_sorted.sort_by_key(|b| b.batch_seq);
    assert_eq!(collect_rows(&par_sorted), expected_filtered);
    let bytes_pred = counting_pred.bytes_read.load(Ordering::Relaxed);
    assert!(
        bytes_pred < bytes_proj,
        "predicate pushdown ({bytes_pred} B) should read strictly fewer bytes than unpredicated projection ({bytes_proj} B)"
    );

    // Same predicates over zero-copy from_shared.
    let src_shared = ArrowFileSource::from_shared(
        Arc::clone(&file_bytes),
        ArrowReadOptions {
            projection: Some(proj),
            ..ArrowReadOptions::default()
        },
    )
    .unwrap()
    .with_predicates(preds.clone());
    let (sh_out, _, _) = PipelineGraph::new()
        .execute_dag(&[&src_shared], &InlineExecutor, &NeverCancel, &NoopClock)
        .unwrap();
    assert_eq!(collect_rows(&sh_out), expected_filtered);

    // 3. Late materialization over Utf8View + LZ4 compression.
    let view_bytes: Arc<[u8]> = Arc::from(
        write_arrow_file(
            &names,
            &ltypes,
            &input_batches,
            ArrowWriteOptions {
                use_string_view: true,
                compression: ArrowCompression::Lz4Frame,
                ..ArrowWriteOptions::default()
            },
        )
        .unwrap(),
    );
    let src_view = ArrowFileSource::new(
        Arc::new(OwnedReadAt::new(view_bytes)),
        ArrowReadOptions {
            projection: Some(vec![1, 3, 6]),
            ..ArrowReadOptions::default()
        },
    )
    .unwrap()
    .with_predicates(preds);
    let (view_out, _, _) = PipelineGraph::new()
        .execute_dag(&[&src_view], &InlineExecutor, &NeverCancel, &NoopClock)
        .unwrap();
    assert_eq!(collect_rows(&view_out), expected_filtered);
}

#[cfg(feature = "fmt-json")]
#[test]
fn cbor_zero_tape_stream_and_parallel_transcode_parity_and_dos() {
    use stury::formats::cbor::CborEncodeSink;
    use stury::formats::json::write::JsonWriter;
    use stury::host::AtomicCancelToken;

    // Build a >200 KiB multi-record NDJSON corpus exercising all JSON types, escapes,
    // surrogate pairs, >=24-element arrays/objects, and extreme integers/floats.
    let mut ndjson = Vec::with_capacity(256 * 1024);
    for i in 0..1_800usize {
        let neg = -(i as i64) * 1000 - 1;
        let flt = (i as f64) * 0.125 - 50.5;
        let line = format!(
            "{{\"id\":{i},\"neg\":{neg},\"flt\":{flt},\"ok\":{},\"nil\":null,\"esc\":\"hi\\n\\t\\\"\\\\\\u00e9\\uD83D\\uDE80_{i}\",\"arr\":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25],\"nested\":{{\"k\":\"val_{i}\",\"u\":{}}}}}\n",
            i % 2 == 0,
            if i == 0 { u64::MAX } else { i as u64 }
        );
        ndjson.extend_from_slice(line.as_bytes());
    }
    assert!(ndjson.len() > 200 * 1024);

    let exec = ThreadPoolExecutor::new(4);

    for det in [false, true] {
        let wopts = CborWriteOptions {
            deterministic: det,
            ..CborWriteOptions::default()
        };
        let mut ref_cbor = Vec::new();
        let mut cw = CborWriter::new(wopts);
        let mut sink = CborEncodeSink::new(&[], wopts);
        for line in ndjson.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
            let tape = stury::formats::json::build(line).unwrap();
            cw.write_tree(&tape, None, &mut ref_cbor).unwrap();
            sink.reset_for_next(line);
            stury::formats::json::parse(line, &mut sink).unwrap();
        }
        cw.finish(&mut ref_cbor).unwrap();
        let sink_cbor = sink.finish().unwrap();
        assert_eq!(sink_cbor, ref_cbor, "CborEncodeSink mismatch (det={det})");

        // Decode CBOR back to NDJSON and compare byte-for-byte against parse_stream_each + JsonWriter.
        let mut ref_json = Vec::new();
        let mut jw = JsonWriter::new(
            FormatId::Ndjson,
            WriteOptions {
                compact: true,
                ..WriteOptions::default()
            },
        )
        .unwrap();
        cbor::parse_stream_each::<CborError>(&ref_cbor, |tape, facts| {
            jw.write_tree(tape, facts, &mut ref_json).unwrap();
            Ok(())
        })
        .unwrap();

        let mut stream_json = Vec::new();
        let js_n = cbor::cbor_to_ndjson_stream(&ref_cbor, CborOptions::default(), &mut stream_json)
            .unwrap();
        assert_eq!(js_n as usize, stream_json.len());
        assert_eq!(stream_json, ref_json, "cbor_to_ndjson_stream mismatch");

        let mut par_json = Vec::new();
        let jp_n = cbor::cbor_to_ndjson_parallel(
            &ref_cbor,
            CborOptions::default(),
            &exec,
            &NeverCancel,
            &mut par_json,
        )
        .unwrap();
        assert_eq!(jp_n as usize, par_json.len());
        assert_eq!(par_json, ref_json, "cbor_to_ndjson_parallel mismatch");
    }

    // Special CBOR items (Tags 0, 1, 2, 3, 4, 24, bytes, indefinite str, non-string & container keys, NaN).
    let mut special = Vec::new();
    special.extend_from_slice(&hex(
        "c0 74 32 30 31 33 2d 30 33 2d 32 31 54 32 30 3a 30 34 3a 30 30 5a",
    ));
    special.extend_from_slice(&hex("c1 1a 51 4b 67 b0"));
    special.extend_from_slice(&hex("c2 49 01 00 00 00 00 00 00 00 00"));
    special.extend_from_slice(&hex("c4 82 21 19 6a b3"));
    special.extend_from_slice(&hex("d8 18 43 82 01 02"));
    special.extend_from_slice(&hex("7f 65 73 74 72 65 61 64 6d 69 6e 67 ff"));
    special.extend_from_slice(&hex("a2 01 61 61 f9 7e 00 f9 7c 00"));
    special.extend_from_slice(&hex("a1 82 01 02 61 76"));
    let mut ref_spec = Vec::new();
    let mut jw = JsonWriter::new(
        FormatId::Ndjson,
        WriteOptions {
            compact: true,
            ..WriteOptions::default()
        },
    )
    .unwrap();
    cbor::parse_stream_each::<CborError>(&special, |tape, facts| {
        jw.write_tree(tape, facts, &mut ref_spec).unwrap();
        Ok(())
    })
    .unwrap();
    let mut got_spec = Vec::new();
    cbor::cbor_to_ndjson_stream(&special, CborOptions::default(), &mut got_spec).unwrap();
    assert_eq!(got_spec, ref_spec);

    // Adversarial DoS / malformed / deterministic duplicate key / cancellation guards.
    let deep = vec![0x81u8; 300];
    assert!(matches!(
        cbor::cbor_to_ndjson_stream(&deep, CborOptions::default(), &mut Vec::new()),
        Err(CborError::DepthExceeded(_))
    ));
    let dup = br#"{"a":1,"a":2}"#;
    let mut dup_sink = CborEncodeSink::new(
        dup,
        CborWriteOptions {
            deterministic: true,
            ..CborWriteOptions::default()
        },
    );
    let _ = stury::formats::json::parse(dup, &mut dup_sink);
    assert!(matches!(
        dup_sink.finish(),
        Err(CborError::DuplicateCanonicalKey)
    ));
    let mut shallow_sink = CborEncodeSink::new(
        b"[[[1]]]",
        CborWriteOptions {
            max_depth: 2,
            ..CborWriteOptions::default()
        },
    );
    let _ = stury::formats::json::parse(b"[[[1]]]", &mut shallow_sink);
    assert!(matches!(
        shallow_sink.finish(),
        Err(CborError::DepthExceeded(_))
    ));
    let tok = AtomicCancelToken::new();
    tok.cancel();
    assert!(matches!(
        cbor::cbor_to_ndjson_parallel(
            &special,
            CborOptions::default(),
            &exec,
            &tok,
            &mut Vec::new()
        ),
        Err(CborError::Cancelled)
    ));
}

#[cfg(feature = "fmt-json")]
#[test]
fn msgpack_zero_tape_stream_and_parallel_transcode_parity_and_dos() {
    use stury::formats::json::write::JsonWriter;
    use stury::formats::msgpack::MsgPackEncodeSink;
    use stury::host::AtomicCancelToken;

    let mut ndjson = Vec::with_capacity(256 * 1024);
    for i in 0..1_800usize {
        let neg = -(i as i64) * 500 - 1;
        let flt = (i as f64) * 0.25 - 12.5;
        let line = format!(
            "{{\"z\":{i},\"a\":{neg},\"f\":{flt},\"b\":{},\"n\":null,\"s\":\"msg\\n\\\"\\\\\\u00e9\\uD83D\\uDE80_{i}\",\"xs\":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17]}}\n",
            i % 2 == 1
        );
        ndjson.extend_from_slice(line.as_bytes());
    }
    let exec = ThreadPoolExecutor::new(4);

    for sort_keys in [false, true] {
        let wopts = MsgPackWriteOptions {
            sort_keys,
            compact_floats: sort_keys,
            ..MsgPackWriteOptions::default()
        };
        let mut ref_mp = Vec::new();
        let mut mw = MsgPackWriter::new(wopts);
        let mut sink = MsgPackEncodeSink::new(&[], wopts);
        for line in ndjson.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
            let tape = stury::formats::json::build(line).unwrap();
            mw.write_tree(&tape, None, &mut ref_mp).unwrap();
            sink.reset_for_next(line);
            stury::formats::json::parse(line, &mut sink).unwrap();
        }
        mw.finish(&mut ref_mp).unwrap();
        let sink_mp = sink.finish().unwrap();
        assert_eq!(
            sink_mp, ref_mp,
            "MsgPackEncodeSink mismatch (sort={sort_keys})"
        );

        let mut ref_json = Vec::new();
        let mut jw = JsonWriter::new(
            FormatId::Ndjson,
            WriteOptions {
                compact: true,
                ..WriteOptions::default()
            },
        )
        .unwrap();
        msgpack::parse_stream_each::<MsgPackError>(&ref_mp, |tape, facts| {
            jw.write_tree(tape, facts, &mut ref_json).unwrap();
            Ok(())
        })
        .unwrap();

        let mut stream_json = Vec::new();
        msgpack::msgpack_to_ndjson_stream(&ref_mp, MsgPackOptions::default(), &mut stream_json)
            .unwrap();
        assert_eq!(stream_json, ref_json);

        let mut par_json = Vec::new();
        msgpack::msgpack_to_ndjson_parallel(
            &ref_mp,
            MsgPackOptions::default(),
            &exec,
            &NeverCancel,
            &mut par_json,
        )
        .unwrap();
        assert_eq!(par_json, ref_json);
    }

    // Special MsgPack items: ext -1 timestamps, app ext, bin, non-string & container keys.
    let mut special = Vec::new();
    special.extend_from_slice(&hex("d6 ff 51 4b 67 b0"));
    special.extend_from_slice(&hex("c7 03 07 aa bb cc"));
    special.extend_from_slice(&hex("c4 03 00 ff 80"));
    special.extend_from_slice(&hex("81 01 a2 6f 6b"));
    special.extend_from_slice(&hex("81 92 01 02 a1 76"));
    let mut ref_spec = Vec::new();
    let mut jw = JsonWriter::new(
        FormatId::Ndjson,
        WriteOptions {
            compact: true,
            ..WriteOptions::default()
        },
    )
    .unwrap();
    msgpack::parse_stream_each::<MsgPackError>(&special, |tape, facts| {
        jw.write_tree(tape, facts, &mut ref_spec).unwrap();
        Ok(())
    })
    .unwrap();
    let mut got_spec = Vec::new();
    msgpack::msgpack_to_ndjson_stream(&special, MsgPackOptions::default(), &mut got_spec).unwrap();
    assert_eq!(got_spec, ref_spec);

    // Adversarial & cancellation guards.
    assert!(matches!(
        msgpack::msgpack_to_ndjson_stream(&[0xC1], MsgPackOptions::default(), &mut Vec::new()),
        Err(MsgPackError::ReservedByte(0))
    ));
    let deep = vec![0x91u8; 300];
    assert!(matches!(
        msgpack::msgpack_to_ndjson_stream(&deep, MsgPackOptions::default(), &mut Vec::new()),
        Err(MsgPackError::DepthExceeded(_))
    ));
    let mut shallow_sink = MsgPackEncodeSink::new(
        b"[[[1]]]",
        MsgPackWriteOptions {
            max_depth: 2,
            ..MsgPackWriteOptions::default()
        },
    );
    let _ = stury::formats::json::parse(b"[[[1]]]", &mut shallow_sink);
    assert!(matches!(
        shallow_sink.finish(),
        Err(MsgPackError::DepthExceeded(_))
    ));
    let tok = AtomicCancelToken::new();
    tok.cancel();
    assert!(matches!(
        msgpack::msgpack_to_ndjson_parallel(
            &special,
            MsgPackOptions::default(),
            &exec,
            &tok,
            &mut Vec::new()
        ),
        Err(MsgPackError::Cancelled)
    ));
}
