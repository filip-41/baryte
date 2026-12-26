//! Comprehensive integration conformance suite for the native `.sty` (`STYF v1.0`) container.
//!
//! Covers:
//! - Bit-exact round-trip of all `ColumnData` variants (integers, ALP/ALPrd floats including
//!   NaN payloads, `-0.0`, subnormals, `±Inf`, booleans, strings, binary, dicts, decimals,
//!   dates, timestamps, lists, structs, constants, shredded variants, nulls & `absent` bitmaps)
//!   across all Stage-1 codecs (`Lz4Raw` default, `Uncompressed`, `Snappy`, `Zstd`, `Gzip`) and
//!   compressed footers.
//! - Lossless `"sty.cst"` CST round-trip verifying byte-for-byte rendering, `FormatId`,
//!   `SourceEncoding`, trivia, and `CstNode::meta: u32` (including root node `meta`).
//! - Multi-stripe parallel write determinism, scattered projected reads, zone-map + SBBF pruning,
//!   4-state VARIANT predicate-skip soundness, late materialization, `DynamicFilterSlot`, and
//!   `CancelToken`.
//! - Adversarial corruption suite (bad magics, bad CRCs, truncation, overlapping/OOB offsets,
//!   decompression bombs, invalid cascade depth, corrupted ALP/SVS1/CST payloads) with zero panics.
//! - End-to-end SQL (`QueryEngine` on `StyTableSource`, including zero-I/O `COUNT(*)`) and CLI
//!   (`fmt --to sty`, `validate`, `fmt --to csv`, `--sql`).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use stury::formats::sty::{
    StyError, StyFileSource, StyReadOptions, StyReader, StyWriteOptions, StyWriter,
    read_sty_batches, validate_sty, write_sty_batches,
};
use stury::host::{
    CancelToken, InlineExecutor, IoError, NeverCancel, OwnedReadAt, ReadAt, ThreadPoolExecutor,
};
use stury::io::checksum::{crc32c, mask_crc32c};
use stury::model::columnar::{
    BufferBacking, BufferBackingList, CmpOp, ColumnData, ColumnPredicate, ColumnVector, DictKeys,
    DynamicFilter, DynamicFilterConfig, DynamicFilterSlot, LogicalType, OwnedBatch, PredicateOp,
    ScalarValue, ScanPredicate, StringView, TimeUnit, ValidityBitmap, VariantColumn,
    VariantMetadataBuilder, VectorBatch, variant_enc,
};
use stury::model::write::FormatBatchWriter;

// ============================================================================
// Shared Test Helpers
// ============================================================================

struct CountingReadAt {
    inner: OwnedReadAt,
    reads: AtomicUsize,
    bytes: AtomicUsize,
}

impl CountingReadAt {
    fn new(data: Vec<u8>) -> Self {
        Self {
            inner: OwnedReadAt::new(data.into()),
            reads: AtomicUsize::new(0),
            bytes: AtomicUsize::new(0),
        }
    }

    fn reset(&self) {
        self.reads.store(0, Ordering::SeqCst);
        self.bytes.store(0, Ordering::SeqCst);
    }

    fn reads(&self) -> usize {
        self.reads.load(Ordering::SeqCst)
    }

    fn bytes(&self) -> usize {
        self.bytes.load(Ordering::SeqCst)
    }
}

impl ReadAt for CountingReadAt {
    fn len(&self) -> u64 {
        self.inner.len()
    }

    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
        self.reads.fetch_add(1, Ordering::SeqCst);
        self.bytes.fetch_add(buf.len(), Ordering::SeqCst);
        self.inner.read_exact_at(offset, buf)
    }
}

struct FlagCancel(AtomicBool);

impl CancelToken for FlagCancel {
    fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }
}

fn dense_batch(cols: Vec<ColumnVector<'static>>, raw_len: usize, seq: u64) -> VectorBatch<'static> {
    VectorBatch {
        columns: cols,
        sel: None,
        raw_len,
        batch_seq: seq,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    }
}

fn make_string_col(ty: LogicalType, items: &[Option<&[u8]>]) -> ColumnVector<'static> {
    let mut views = Vec::with_capacity(items.len());
    let mut backing = Vec::new();
    let mut validity = ValidityBitmap::all_valid(items.len());
    let mut any_null = false;
    for (i, item) in items.iter().enumerate() {
        match item {
            Some(b) => {
                if let Some(sv) = StringView::try_new_inline(b) {
                    views.push(sv);
                } else {
                    let off = backing.len() as u32;
                    backing.extend_from_slice(b);
                    views.push(StringView::new_outline(b, 0, off));
                }
            }
            None => {
                any_null = true;
                validity.set_null(i);
                views.push(StringView::EMPTY);
            }
        }
    }
    let buffers = if backing.is_empty() {
        BufferBackingList::Empty
    } else {
        BufferBackingList::One(BufferBacking::from_vec(backing))
    };
    ColumnVector::with_validity(
        ty,
        ColumnData::StringView { views, buffers },
        any_null.then_some(validity),
    )
}

fn make_shredded_variant_col(
    rows: usize,
    include_drift: bool,
    base_price: i64,
) -> ColumnVector<'static> {
    let mut mb = VariantMetadataBuilder::new();
    let r_id = mb.intern(b"id") as usize;
    let r_price = mb.intern(b"price") as usize;
    let r_tag = mb.intern(b"tag") as usize;
    let r_extra = mb.intern(b"extra") as usize;
    let (meta, remap) = mb.finish();
    let (k_id, k_price, k_tag, k_extra) =
        (remap[r_id], remap[r_price], remap[r_tag], remap[r_extra]);

    let mut views = Vec::with_capacity(rows);
    let mut pack = Vec::new();
    let mut validity = ValidityBitmap::all_valid(rows);
    let mut any_null = false;
    let mut v_id = Vec::new();
    let mut v_price = Vec::new();
    let mut v_tag = Vec::new();
    let mut v_extra = Vec::new();
    let mut obj_buf = Vec::new();

    for r in 0..rows {
        if r % 19 == 0 {
            any_null = true;
            validity.set_null(r);
            views.push(VariantColumn::null_view());
            continue;
        }
        v_id.clear();
        v_price.clear();
        v_tag.clear();
        v_extra.clear();
        obj_buf.clear();

        variant_enc::encode_i64(&mut v_id, r as i64);
        if include_drift && r == rows - 1 {
            // Type drift in residual fallback: string instead of int64 for `price`.
            variant_enc::encode_str(&mut v_price, b"free");
        } else {
            variant_enc::encode_i64(&mut v_price, base_price + (r as i64 % 40));
        }
        variant_enc::encode_str(&mut v_tag, if r % 2 == 0 { b"even" } else { b"odd" });

        let mut fields: Vec<(u32, &[u8])> = vec![
            (k_id, v_id.as_slice()),
            (k_price, v_price.as_slice()),
            (k_tag, v_tag.as_slice()),
        ];
        if include_drift && r % 11 == 0 {
            variant_enc::encode_bool(&mut v_extra, true);
            fields.push((k_extra, v_extra.as_slice()));
        }
        fields.sort_unstable_by_key(|&(fid, _)| fid);
        variant_enc::encode_object(&mut obj_buf, &fields);
        let sv = StringView::try_new_inline(&obj_buf).unwrap_or_else(|| {
            let off = pack.len() as u32;
            pack.extend_from_slice(&obj_buf);
            StringView::new_outline(&obj_buf, 0, off)
        });
        views.push(sv);
    }

    let buffers = if pack.is_empty() {
        BufferBackingList::Empty
    } else {
        BufferBackingList::One(BufferBacking::from_vec(pack))
    };
    let vc = VariantColumn::from_parts(meta, views, buffers);
    ColumnVector::with_validity(
        LogicalType::Variant,
        ColumnData::Variant(Box::new(vc)),
        any_null.then_some(validity),
    )
}

fn flatten_owned_rows(batches: &[OwnedBatch], col_idx: usize) -> Vec<ScalarValue> {
    let mut out = Vec::new();
    for b in batches {
        let c = &b.columns[col_idx];
        if let Some(ref sel) = b.sel {
            for &r in sel {
                out.push(c.slice_row_typed_scalar(r as usize));
            }
        } else {
            for r in 0..b.raw_len {
                out.push(c.slice_row_typed_scalar(r));
            }
        }
    }
    out
}

fn assert_scalar_bit_exact(actual: &ScalarValue, expected: &ScalarValue, ctx: &str) {
    match (actual, expected) {
        (ScalarValue::Float64(a), ScalarValue::Float64(b)) => {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{ctx}: float bit mismatch ({a:?} vs {b:?}, {:#018x} vs {:#018x})",
                a.to_bits(),
                b.to_bits()
            );
        }
        (ScalarValue::List(a), ScalarValue::List(b)) => {
            assert_eq!(a.len(), b.len(), "{ctx}: list len mismatch");
            for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                assert_scalar_bit_exact(x, y, &format!("{ctx}[{i}]"));
            }
        }
        (ScalarValue::Struct(a), ScalarValue::Struct(b)) => {
            assert_eq!(a.len(), b.len(), "{ctx}: struct len mismatch");
            for ((ka, va), (kb, vb)) in a.iter().zip(b.iter()) {
                assert_eq!(ka, kb, "{ctx}: struct key mismatch");
                assert_scalar_bit_exact(va, vb, &format!("{ctx}.{ka}"));
            }
        }
        _ => assert_eq!(actual, expected, "{ctx}: scalar mismatch"),
    }
}

fn patch_crc32c_at(buf: &mut [u8], data_range: std::ops::Range<usize>, crc_offset: usize) {
    let crc = mask_crc32c(crc32c(&buf[data_range]));
    buf[crc_offset..crc_offset + 4].copy_from_slice(&crc.to_le_bytes());
}

// ============================================================================
// 1. All ColumnData Variants + ALP/ALPrd IEEE-754 + Codecs + Nulls/Absent
// ============================================================================

#[test]
fn roundtrip_all_column_data_variants_and_codecs() {
    let n = 160usize;

    // Integers (i32, i64, u64) with nulls + absent bitmaps on i32.
    let mut i32_valid = ValidityBitmap::all_valid(n);
    let mut i32_absent = ValidityBitmap::all_null(n);
    let mut i32_vals = Vec::with_capacity(n);
    for r in 0..n {
        if r % 13 == 0 {
            i32_valid.set_null(r);
            i32_absent.set_valid(r);
            i32_vals.push(0);
        } else if r % 17 == 0 {
            i32_valid.set_null(r);
            i32_vals.push(0);
        } else {
            i32_vals.push(-5000 + (r as i32) * 37);
        }
    }
    let col_i32 = ColumnVector::with_validity_and_absent(
        LogicalType::Int32,
        ColumnData::FlatI32(i32_vals),
        Some(i32_valid),
        Some(Box::new(i32_absent)),
    );
    let col_i64 = ColumnVector::new(
        LogicalType::Int64,
        ColumnData::FlatI64((0..n as i64).map(|i| 1_000_000_000 + i * 17).collect()),
    );
    let col_u64 = ColumnVector::new(
        LogicalType::UInt64,
        ColumnData::FlatU64((0..n as u64).map(|i| u64::MAX - i * 11).collect()),
    );

    // ALP financial decimals with special IEEE-754 edge bit patterns mixed in!
    let special_bits: [u64; 8] = [
        0.0f64.to_bits(),
        (-0.0f64).to_bits(),
        0x7FF8_DEAD_BEEF_CAFE, // custom quiet NaN payload
        0xFFF8_1234_5678_9ABC, // negative quiet NaN payload
        1u64,                  // smallest positive subnormal
        0x8000_0000_0000_0001, // smallest negative subnormal
        f64::INFINITY.to_bits(),
        f64::NEG_INFINITY.to_bits(),
    ];
    let mut alp_f64 = Vec::with_capacity(n);
    let mut alp_valid = ValidityBitmap::all_valid(n);
    for r in 0..n {
        if r < special_bits.len() {
            alp_f64.push(f64::from_bits(special_bits[r]));
        } else if r % 23 == 0 {
            alp_valid.set_null(r);
            alp_f64.push(0.0);
        } else {
            // Exact 2-decimal-place financial figures -> triggers Stage0Codec::Alp.
            alp_f64.push(((r as i64 - 50) as f64) * 0.25 + 100.0);
        }
    }
    let col_alp_f64 = ColumnVector::with_validity(
        LogicalType::Float64,
        ColumnData::FlatF64(alp_f64),
        Some(alp_valid),
    );

    // High-entropy scientific floats with narrow exponent distribution -> triggers ALPrd.
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let alprd_f64: Vec<f64> = (0..n)
        .map(|i| {
            if i == 0 {
                return f64::from_bits(0x7FF8_0000_0000_0042);
            }
            if i == 1 {
                return -0.0;
            }
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            // Shared upper 12 bits (exponent ~1023..1026), random 52-bit mantissa.
            let exp = 1023u64 + (x & 3);
            f64::from_bits((exp << 52) | (x & ((1u64 << 52) - 1)))
        })
        .collect();
    let col_alprd_f64 = ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(alprd_f64));

    // Booleans, Utf8 (inline + outline + nulls), Binary, Dictionary.
    let col_bool = ColumnVector::new(
        LogicalType::Bool,
        ColumnData::FlatBool((0..n).map(|i| u8::from(i % 3 == 0)).collect()),
    );
    let utf8_owned: Vec<Option<String>> = (0..n)
        .map(|i| {
            if i % 15 == 0 {
                None
            } else if i % 2 == 0 {
                Some(format!("s{i}"))
            } else {
                Some(format!("outline-utf8-string-payload-{i:04}-λ"))
            }
        })
        .collect();
    let utf8_refs: Vec<Option<&[u8]>> = utf8_owned
        .iter()
        .map(|o| o.as_deref().map(str::as_bytes))
        .collect();
    let col_utf8 = make_string_col(LogicalType::Utf8, &utf8_refs);

    let bin_owned: Vec<Option<Vec<u8>>> = (0..n)
        .map(|i| {
            if i % 11 == 0 {
                None
            } else {
                Some(vec![
                    0x00,
                    0xFF,
                    (i & 0xFF) as u8,
                    0x7E,
                    0x80,
                    0x01,
                    0x02,
                    0x03,
                    0x04,
                    0x05,
                    0x06,
                    0x07,
                    0x08,
                ])
            }
        })
        .collect();
    let bin_refs: Vec<Option<&[u8]>> = bin_owned.iter().map(|o| o.as_deref()).collect();
    let col_bin = make_string_col(LogicalType::Binary, &bin_refs);

    let dict_vals = make_string_col(
        LogicalType::Utf8,
        &[
            Some(b"alpha"),
            Some(b"beta"),
            Some(b"gamma-outline-dict-entry"),
        ],
    );
    let col_dict = ColumnVector::new(
        LogicalType::Dict {
            key_bits: 16,
            value_type: Box::new(LogicalType::Utf8),
        },
        ColumnData::Dictionary {
            keys: DictKeys::U16((0..n).map(|i| (i % 3) as u16).collect()),
            values: Arc::new(dict_vals),
        },
    );

    // Decimals (all 3 physical widths: 4B, 8B, 16B), Date32, Timestamp64.
    let col_dec4 = ColumnVector::new(
        LogicalType::Decimal {
            precision: 9,
            scale: 2,
        },
        ColumnData::FlatI32((0..n as i32).map(|i| i * 125 - 500).collect()),
    );
    let col_dec8 = ColumnVector::new(
        LogicalType::Decimal {
            precision: 18,
            scale: 4,
        },
        ColumnData::FlatI64((0..n as i64).map(|i| i * 100_005 - 9_999_999).collect()),
    );
    let col_dec16 = ColumnVector::new(
        LogicalType::Decimal {
            precision: 38,
            scale: 6,
        },
        ColumnData::FlatI128(
            (0..n as i128)
                .map(|i| i * 1_000_000_000_000_000_007i128 - 10_000_000)
                .collect(),
        ),
    );
    let col_date = ColumnVector::new(
        LogicalType::Date32,
        ColumnData::FlatI32((0..n as i32).map(|i| 19_000 + i).collect()),
    );
    let col_ts = ColumnVector::new(
        LogicalType::Timestamp64 {
            unit: TimeUnit::Microsecond,
            tz_id: 0,
        },
        ColumnData::FlatI64(
            (0..n as i64)
                .map(|i| 1_700_000_000_000_000 + i * 1_000)
                .collect(),
        ),
    );

    // List<Int64>, Struct<{a: Int32, b: Utf8}>, Constant, Shredded Variant.
    let mut list_offs = Vec::with_capacity(n + 1);
    let mut list_elems = Vec::new();
    list_offs.push(0u32);
    for r in 0..n {
        let cnt = r % 4;
        for k in 0..cnt {
            list_elems.push((r * 10 + k) as i64);
        }
        list_offs.push(list_elems.len() as u32);
    }
    let col_list = ColumnVector::new(
        LogicalType::List(Box::new(LogicalType::Int64)),
        ColumnData::List {
            offsets: list_offs,
            values: Box::new(ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(list_elems),
            )),
        },
    );

    let struct_ty = LogicalType::Struct(Arc::from([
        (Box::from("a"), LogicalType::Int32),
        (Box::from("b"), LogicalType::Utf8),
    ]));
    let s_b_owned: Vec<Option<String>> = (0..n).map(|i| Some(format!("sf-{i}"))).collect();
    let s_b_refs: Vec<Option<&[u8]>> = s_b_owned
        .iter()
        .map(|s| s.as_deref().map(str::as_bytes))
        .collect();
    let col_struct = ColumnVector::new(
        struct_ty,
        ColumnData::Struct {
            fields: vec![
                (
                    Box::from("a"),
                    ColumnVector::new(
                        LogicalType::Int32,
                        ColumnData::FlatI32((0..n as i32).collect()),
                    ),
                ),
                (
                    Box::from("b"),
                    make_string_col(LogicalType::Utf8, &s_b_refs),
                ),
            ],
            len: n,
        },
    );

    let col_const = ColumnVector::new(
        LogicalType::Int64,
        ColumnData::Constant {
            value: ScalarValue::Int64(42),
            len: n,
        },
    );
    let col_variant = make_shredded_variant_col(n, true, 10);

    let names = [
        "c_i32", "c_i64", "c_u64", "c_alp", "c_alprd", "c_bool", "c_utf8", "c_bin", "c_dict",
        "c_dec4", "c_dec8", "c_dec16", "c_date", "c_ts", "c_list", "c_struct", "c_const", "c_var",
    ];
    let cols = vec![
        col_i32,
        col_i64,
        col_u64,
        col_alp_f64,
        col_alprd_f64,
        col_bool,
        col_utf8,
        col_bin,
        col_dict,
        col_dec4,
        col_dec8,
        col_dec16,
        col_date,
        col_ts,
        col_list,
        col_struct,
        col_const,
        col_variant,
    ];
    let schema: Vec<LogicalType> = cols.iter().map(|c| c.logical_type.clone()).collect();
    let batch = dense_batch(cols, n, 0);

    // Verify default Stage-1 codec is pure-Rust LZ4_RAW.
    assert_eq!(
        StyWriteOptions::default(),
        StyWriteOptions::default().with_lz4()
    );

    let mut cfg_comp_footer = StyWriteOptions::default();
    cfg_comp_footer.compress_footer = true;
    cfg_comp_footer.stripe_row_limit = 64;
    let mut configs = vec![
        StyWriteOptions::default(), // LZ4_RAW
        StyWriteOptions::default().with_uncompressed(),
        StyWriteOptions::default().with_snappy(),
        cfg_comp_footer,
    ];
    #[cfg(feature = "io-zstd")]
    {
        let mut z = StyWriteOptions::default().with_zstd();
        z.compress_footer = true;
        configs.push(z);
    }
    #[cfg(feature = "io-gzip")]
    configs.push(StyWriteOptions::default().with_gzip());

    for opts in configs {
        let bytes = write_sty_batches(
            &names,
            &schema,
            std::slice::from_ref(&batch),
            opts,
            &InlineExecutor,
            &NeverCancel,
        )
        .expect("write_sty_batches");

        let ra = Arc::new(OwnedReadAt::new(bytes.into()));
        validate_sty(
            Arc::clone(&ra) as Arc<dyn ReadAt>,
            &InlineExecutor,
            &NeverCancel,
        )
        .expect("validate_sty");

        let reader = StyReader::open(
            Arc::clone(&ra) as Arc<dyn ReadAt>,
            &StyReadOptions::default(),
        )
        .expect("StyReader::open");
        assert_eq!(reader.meta().row_count(), n as u64);
        assert!(
            reader.meta().has_shredded_variant(),
            "expected auto-shredded VARIANT metadata"
        );
        let shred_paths = reader.meta().variant_shred_paths(17);
        assert!(
            shred_paths.iter().any(|(p, _)| p == "price"),
            "expected `price` in variant_shred_paths: {shred_paths:?}"
        );

        let decoded = reader
            .read_all_batches(StyReadOptions::default(), &InlineExecutor, &NeverCancel)
            .expect("read_all_batches");
        let total_rows: usize = decoded.iter().map(|b| b.raw_len).sum();
        assert_eq!(total_rows, n);

        // Verify bit-exact round-trip of every single column and row, plus absent bitmap on col 0.
        for (ci, name) in names.iter().enumerate() {
            let got = flatten_owned_rows(&decoded, ci);
            assert_eq!(got.len(), n);
            for (r, actual) in got.iter().enumerate() {
                let expected = batch.columns[ci].slice_row_typed_scalar(r);
                assert_scalar_bit_exact(actual, &expected, &format!("{name}[{r}]"));
            }
        }
        // Explicitly check `is_absent` vs explicit null on col 0.
        let mut cursor = 0usize;
        for b in &decoded {
            let c0 = &b.columns[0];
            for r in 0..b.raw_len {
                assert_eq!(
                    c0.is_absent(r),
                    batch.columns[0].is_absent(cursor),
                    "absent bitmap mismatch at row {cursor}"
                );
                assert_eq!(
                    c0.is_valid(r),
                    batch.columns[0].is_valid(cursor),
                    "validity bitmap mismatch at row {cursor}"
                );
                cursor += 1;
            }
        }
    }
}

// ============================================================================
// 2. `"sty.cst"` Lossless CST Round-Trip (incl. `CstNode::meta` & `FormatId`)
// ============================================================================

#[cfg(feature = "cst")]
#[test]
fn cst_slab_lossless_roundtrip_and_meta_preservation() {
    use stury::model::cst::{
        CstBuilder, CstTree, FormatId, NodeId, SourceBuf, SourceEncoding, SpanRef, SyntaxKind,
        TokenKind, TriviaKind, TriviaPiece,
    };

    fn assert_cst_roundtrip(tree: &CstTree, label: &str, opts: StyWriteOptions) {
        let mut writer = StyWriter::new(opts);
        writer.attach_cst_tree(tree).expect("attach_cst_tree");
        let mut bytes = Vec::new();
        writer
            .begin(&["id"], &[LogicalType::Int64], &mut bytes)
            .expect("begin");
        let batch = dense_batch(
            vec![ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![1, 2, 3]),
            )],
            3,
            0,
        );
        writer.write_batch(&batch, &mut bytes).expect("write_batch");
        writer.finish(&mut bytes).expect("finish");

        let ra: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::new(bytes.into()));
        validate_sty(Arc::clone(&ra), &InlineExecutor, &NeverCancel)
            .expect("validate_sty with CST");

        let reader = StyReader::open(Arc::clone(&ra), &StyReadOptions::default()).expect("open");
        assert!(reader.meta().has_aux_slab("sty.cst"));
        let decoded = reader
            .read_cst_tree()
            .expect("read_cst_tree")
            .expect("Some(CstTree)");
        assert_eq!(decoded.format(), tree.format(), "{label}: format mismatch");
        assert_eq!(
            decoded.source().encoding(),
            tree.source().encoding(),
            "{label}: encoding mismatch"
        );
        assert_eq!(
            decoded.render(),
            tree.render(),
            "{label}: byte-for-byte render mismatch"
        );
        assert_eq!(
            decoded.node(decoded.root()).unwrap().meta,
            tree.node(tree.root()).unwrap().meta,
            "{label}: root CstNode::meta mismatch"
        );
        assert_eq!(
            decoded.nodes().len(),
            tree.nodes().len(),
            "{label}: node_count mismatch"
        );
        for i in 0..tree.nodes().len() {
            let id = NodeId(i as u32);
            assert_eq!(
                decoded.node(id).unwrap().meta,
                tree.node(id).unwrap().meta,
                "{label}: node {i} meta mismatch"
            );
            assert_eq!(
                decoded.node(id).unwrap().kind,
                tree.node(id).unwrap().kind,
                "{label}: node {i} kind mismatch"
            );
        }

        // Also verify StyFileSource::read_cst_tree().
        let src = reader
            .into_source(StyReadOptions::default())
            .expect("into_source");
        let via_src = src
            .read_cst_tree()
            .expect("src.read_cst_tree")
            .expect("Some");
        assert_eq!(
            via_src.render(),
            tree.render(),
            "{label}: StyFileSource CST render mismatch"
        );
        assert_eq!(
            via_src.node(via_src.root()).unwrap().meta,
            tree.node(tree.root()).unwrap().meta,
            "{label}: StyFileSource root meta mismatch"
        );
    }

    // Synthetic CST exercising FormatId::Sty, BOM encoding, non-zero root meta, non-zero child meta, trivia.
    {
        let raw = b"\xEF\xBB\xBF// header\n{a: 1}\n";
        let enc = SourceBuf::detect_encoding(raw);
        let src = SourceBuf::from_encoded(raw, enc).expect("SourceBuf");
        let mut b = CstBuilder::new(FormatId::Sty, src);
        b.start_node(SyntaxKind::ROOT, 0, 0xCAFE_BABE).unwrap();
        b.start_node(SyntaxKind(7), 0, 0xDEAD_BEEF).unwrap();
        let lead = [
            TriviaPiece::new(TriviaKind::LineComment, false, 0, 9).unwrap(),
            TriviaPiece::new(TriviaKind::Newline, false, 9, 1).unwrap(),
        ];
        let trail = [TriviaPiece::new(TriviaKind::Newline, false, 16, 1).unwrap()];
        b.push_token(
            TokenKind::IDENT,
            0,
            SpanRef::source(10, 6).unwrap(),
            &lead,
            &trail,
        )
        .unwrap();
        b.finish_node().unwrap();
        b.finish_node().unwrap();
        let tree = b.finish().unwrap();
        assert_eq!(
            tree.source().encoding(),
            SourceEncoding::Utf8 { has_bom: true }
        );
        assert_cst_roundtrip(&tree, "synthetic-sty-meta", StyWriteOptions::default());
        assert_cst_roundtrip(
            &tree,
            "synthetic-sty-meta-uncomp",
            StyWriteOptions::default().with_uncompressed(),
        );
    }

    #[cfg(feature = "fmt-json")]
    {
        let src = SourceBuf::from_utf8(b"// comment\n{ \"k\": [1, 2, /* mid */ 3,], }\n".to_vec())
            .unwrap();
        let tree = stury::formats::json::cst::parse_json_cst(
            src,
            stury::formats::json::cst::JsonDialect::Jsonc,
        )
        .expect("parse jsonc cst");
        assert_cst_roundtrip(&tree, "jsonc", StyWriteOptions::default());
    }

    #[cfg(feature = "fmt-yaml")]
    {
        let src = SourceBuf::from_utf8(
            b"# yaml hdr\ndefaults: &def\n  retries: 3\nservice:\n  <<: *def\n  name: api\n"
                .to_vec(),
        )
        .unwrap();
        let tree = stury::formats::yaml::cst::parse_yaml_cst(src).expect("parse yaml cst");
        assert_cst_roundtrip(&tree, "yaml", StyWriteOptions::default());
    }

    #[cfg(feature = "fmt-xml")]
    {
        let src = SourceBuf::from_utf8(
            b"<?xml version=\"1.0\"?><!-- c --><root xmlns:x=\"urn:x\"><x:a><![CDATA[1<2]]></x:a></root>"
                .to_vec(),
        )
        .unwrap();
        let tree = stury::formats::xml::cst::parse_xml_cst(src).expect("parse xml cst");
        assert_cst_roundtrip(&tree, "xml", StyWriteOptions::default());
    }

    #[cfg(feature = "fmt-config")]
    {
        let src = SourceBuf::from_utf8(b"# toml 1.1\n[pkg]\nname = \"stury\"\nver = 1\n".to_vec())
            .unwrap();
        let tree = stury::formats::toml::parse_toml_cst(src).expect("parse toml cst");
        assert_ne!(
            tree.node(tree.root()).unwrap().meta,
            0,
            "TOML 1.1 root meta should be non-zero so root-meta preservation is exercised"
        );
        assert_cst_roundtrip(&tree, "toml11", StyWriteOptions::default());
    }
}

// ============================================================================
// 3. Parallel Write, Projection, Zone-Map/SBBF/Variant Pruning, Late Mat, DynamicFilter, Cancel
// ============================================================================

#[test]
fn parallel_write_projection_pruning_late_mat_dynamic_filter_and_cancel() {
    let stripes = 6usize;
    let per_stripe = 128usize;
    let total = stripes * per_stripe;

    let mut batches = Vec::with_capacity(stripes);
    for s in 0..stripes {
        let base = (s * 1_000) as i64;
        let ids: Vec<i64> = (0..per_stripe as i64).map(|i| base + i).collect();
        let tags_owned: Vec<String> = (0..per_stripe)
            .map(|i| format!("s{s}-tag-{:03}", i % 16))
            .collect();
        let tags_refs: Vec<Option<&[u8]>> = tags_owned.iter().map(|t| Some(t.as_bytes())).collect();
        let payload_owned: Vec<String> = (0..per_stripe)
            .map(|i| format!("heavy-unprojected-payload-column-stripe-{s}-row-{i:04}-xxxxxxxxxxxx"))
            .collect();
        let payload_refs: Vec<Option<&[u8]>> =
            payload_owned.iter().map(|t| Some(t.as_bytes())).collect();
        // Stripes 0..4 have pure shredded VARIANT (`price in [base..base+39]`), stripe 5 has drift!
        let var_col = make_shredded_variant_col(per_stripe, s == 5, base);
        batches.push(dense_batch(
            vec![
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(ids)),
                make_string_col(LogicalType::Utf8, &tags_refs),
                make_string_col(LogicalType::Utf8, &payload_refs),
                var_col,
            ],
            per_stripe,
            s as u64,
        ));
    }

    let names = ["id", "tag", "heavy", "doc"];
    let schema = [
        LogicalType::Int64,
        LogicalType::Utf8,
        LogicalType::Utf8,
        LogicalType::Variant,
    ];
    let mut opts = StyWriteOptions::default();
    opts.stripe_row_limit = per_stripe;

    // Deterministic parallel write vs serial write: MUST be byte-for-byte identical.
    let serial_bytes = write_sty_batches(
        &names,
        &schema,
        &batches,
        opts.clone(),
        &InlineExecutor,
        &NeverCancel,
    )
    .expect("serial write");
    let pool = ThreadPoolExecutor::new(4);
    let parallel_bytes =
        write_sty_batches(&names, &schema, &batches, opts.clone(), &pool, &NeverCancel)
            .expect("parallel write");
    assert_eq!(
        serial_bytes, parallel_bytes,
        "parallel STYF write must be byte-identical"
    );

    // CountingReadAt proves scattered projected reads skip unprojected columns (data-page I/O after open).
    let io_ra = Arc::new(CountingReadAt::new(serial_bytes.clone()));
    let io_reader = StyReader::open(
        Arc::clone(&io_ra) as Arc<dyn ReadAt>,
        &StyReadOptions::default(),
    )
    .expect("open");
    io_ra.reset();
    let full_batches = io_reader
        .read_all_batches(StyReadOptions::default(), &pool, &NeverCancel)
        .expect("full read");
    assert_eq!(full_batches.iter().map(|b| b.raw_len).sum::<usize>(), total);
    let full_bytes_read = io_ra.bytes();

    io_ra.reset();
    let proj_batches = io_reader
        .read_all_batches(
            StyReadOptions {
                projection: Some(vec![0]),
                ..StyReadOptions::default()
            },
            &pool,
            &NeverCancel,
        )
        .expect("projected read");
    assert_eq!(proj_batches[0].columns.len(), 1);
    let proj_bytes_read = io_ra.bytes();
    assert!(
        proj_bytes_read < full_bytes_read / 4,
        "projected read should read far fewer data bytes: {proj_bytes_read} vs {full_bytes_read}"
    );

    // Zone-map + SBBF pruning + late materialization.
    let prune_ra = Arc::new(CountingReadAt::new(serial_bytes.clone()));
    let prune_opts = StyReadOptions {
        projection: Some(vec![0, 1, 2]),
        predicates: vec![
            ScanPredicate {
                col: 0,
                op: PredicateOp::Cmp(CmpOp::Ge, ScalarValue::Int64(3_000)),
            },
            ScanPredicate {
                col: 1,
                op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Utf8(String::from("s3-tag-005"))),
            },
        ],
        ..StyReadOptions::default()
    };
    let src = StyFileSource::open(Arc::clone(&prune_ra) as Arc<dyn ReadAt>, prune_opts.clone())
        .expect("StyFileSource::open");
    assert_eq!(
        src.surviving_stripe_count(),
        1,
        "zone-map + SBBF must prune 5 of 6 stripes"
    );
    let (_pruned_meta, pruned_batches) = read_sty_batches(
        Arc::clone(&prune_ra) as Arc<dyn ReadAt>,
        prune_opts,
        &pool,
        &NeverCancel,
    )
    .expect("pruned read");
    let matched_ids = flatten_owned_rows(&pruned_batches, 0);
    assert_eq!(matched_ids.len(), 8); // 128 / 16 rows in stripe 3 match `s3-tag-005`.

    // Late materialization: predicate matches 0 rows inside stripe 0 (`id == 50` AND `tag == "s0-tag-000"`
    // where 50 % 16 == 2 != 0) => `heavy` column (col 2) must NEVER be fetched!
    let lm_ra = Arc::new(CountingReadAt::new(serial_bytes.clone()));
    let lm_reader = StyReader::open(
        Arc::clone(&lm_ra) as Arc<dyn ReadAt>,
        &StyReadOptions::default(),
    )
    .expect("open");
    lm_ra.reset();
    let lm_res = lm_reader
        .read_all_batches(
            StyReadOptions {
                projection: Some(vec![0, 1, 2]),
                predicates: vec![
                    ScanPredicate {
                        col: 0,
                        op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(50)),
                    },
                    ScanPredicate {
                        col: 1,
                        op: PredicateOp::Cmp(
                            CmpOp::Eq,
                            ScalarValue::Utf8(String::from("s0-tag-000")),
                        ),
                    },
                ],
                ..StyReadOptions::default()
            },
            &InlineExecutor,
            &NeverCancel,
        )
        .expect("late mat read");
    assert!(lm_res.is_empty());
    let lm_bytes_no_match = lm_ra.bytes();

    lm_ra.reset();
    let lm_hit = lm_reader
        .read_all_batches(
            StyReadOptions {
                projection: Some(vec![0, 1, 2]),
                predicates: vec![
                    ScanPredicate {
                        col: 0,
                        op: PredicateOp::Cmp(CmpOp::Eq, ScalarValue::Int64(48)),
                    },
                    ScanPredicate {
                        col: 1,
                        op: PredicateOp::Cmp(
                            CmpOp::Eq,
                            ScalarValue::Utf8(String::from("s0-tag-000")),
                        ),
                    },
                ],
                ..StyReadOptions::default()
            },
            &InlineExecutor,
            &NeverCancel,
        )
        .expect("late mat hit");
    assert_eq!(lm_hit.len(), 1);
    assert!(
        lm_bytes_no_match < lm_ra.bytes(),
        "late materialization must avoid fetching heavy col when predicate yields 0 rows: {} vs {}",
        lm_bytes_no_match,
        lm_ra.bytes()
    );

    // Sound 4-state VARIANT predicate-skip gate:
    // File 1: pure shredded file (no drift on any stripe) => stripe 0 (`price in [0..39]`) skips `price > 500`.
    let pure_var_batches = vec![
        dense_batch(vec![make_shredded_variant_col(64, false, 0)], 64, 0),
        dense_batch(vec![make_shredded_variant_col(64, false, 1_000)], 64, 1),
    ];
    let mut pure_opts = StyWriteOptions::default();
    pure_opts.stripe_row_limit = 64;
    let pure_bytes = write_sty_batches(
        &["doc"],
        &[LogicalType::Variant],
        &pure_var_batches,
        pure_opts,
        &InlineExecutor,
        &NeverCancel,
    )
    .expect("write pure variant");
    let pure_ra: Arc<dyn stury::host::ReadAt> = Arc::new(OwnedReadAt::new(pure_bytes.into()));
    let pure_reader = StyReader::open(Arc::clone(&pure_ra), &StyReadOptions::default())
        .expect("open pure variant");
    assert!(
        !pure_reader
            .variant_field_may_match(
                0,
                0,
                &["price"],
                &PredicateOp::Cmp(CmpOp::Gt, ScalarValue::Int64(500)),
            )
            .expect("variant_field_may_match"),
        "pure shredded stripe 0 (`price in 0..39`) must skip `price > 500`"
    );
    assert!(
        pure_reader
            .variant_field_may_match(
                0,
                1,
                &["price"],
                &PredicateOp::Cmp(CmpOp::Gt, ScalarValue::Int64(500)),
            )
            .expect("variant_field_may_match"),
        "pure shredded stripe 1 (`price in 1000..1039`) must match `price > 500`"
    );
    // Verify `StyFileSource` wires `variant_predicates` directly into `stripe_may_match`:
    let vp_opts = StyReadOptions {
        variant_predicates: vec![stury::formats::sty::StyVariantPredicate {
            col: 0,
            field_path: vec![String::from("price")],
            op: PredicateOp::Cmp(CmpOp::Gt, ScalarValue::Int64(500)),
        }],
        ..Default::default()
    };
    let pure_src = StyFileSource::with_meta(
        Arc::clone(&pure_ra),
        pure_reader.meta_arc(),
        vp_opts.clone(),
    )
    .expect("open pure variant source with variant_predicates");
    assert_eq!(pure_src.surviving_stripe_count(), 1);
    assert_eq!(pure_src.scan_stats().stripes_pruned, 1);
    let vbatches = pure_reader
        .read_all_batches(vp_opts, &InlineExecutor, &NeverCancel)
        .expect("read pruned variant batches");
    let vrows: usize = vbatches.iter().map(VectorBatch::len).sum();
    assert_eq!(vrows, 64, "only stripe 1 (64 rows) should be scanned");
    // File 2 (original `serial_bytes` where stripe 5 has residual drift): gate MUST soundly return `true`!
    assert!(
        lm_reader
            .variant_field_may_match(
                3,
                5,
                &["price"],
                &PredicateOp::Cmp(CmpOp::Gt, ScalarValue::Int64(999_999)),
            )
            .expect("variant_field_may_match drift"),
        "stripe with residual fallback row must NEVER be skipped"
    );

    // DynamicFilterSlot: always_false + runtime predicate pushdown.
    let slot_false = Arc::new(DynamicFilterSlot::new());
    slot_false.publish_filters(vec![Arc::new(DynamicFilter::build_from_i64(
        0,
        Vec::new(),
        0,
        DynamicFilterConfig::default(),
        None,
    ))]);
    let df_empty = lm_reader
        .read_all_batches(
            StyReadOptions {
                dynamic_filter: Some(slot_false),
                ..StyReadOptions::default()
            },
            &InlineExecutor,
            &NeverCancel,
        )
        .expect("df always_false");
    assert!(df_empty.is_empty());

    let slot_pred = Arc::new(DynamicFilterSlot::new());
    slot_pred.publish(Arc::new(ColumnPredicate::single(ScanPredicate {
        col: 0,
        op: PredicateOp::Cmp(CmpOp::Ge, ScalarValue::Int64(5_100)),
    })));
    let df_rows = lm_reader
        .read_all_batches(
            StyReadOptions {
                projection: Some(vec![0]),
                dynamic_filter: Some(slot_pred),
                ..StyReadOptions::default()
            },
            &InlineExecutor,
            &NeverCancel,
        )
        .expect("df pred");
    assert_eq!(flatten_owned_rows(&df_rows, 0).len(), 28); // 5100..=5127

    // CancelToken abort on write, read, and validate.
    let cancelled = FlagCancel(AtomicBool::new(true));
    assert_eq!(
        write_sty_batches(&names, &schema, &batches, opts, &InlineExecutor, &cancelled),
        Err(StyError::Cancelled)
    );
    assert_eq!(
        lm_reader
            .read_all_batches(StyReadOptions::default(), &InlineExecutor, &cancelled)
            .unwrap_err(),
        StyError::Cancelled
    );
    assert_eq!(
        validate_sty(
            Arc::new(OwnedReadAt::new(serial_bytes.into())),
            &InlineExecutor,
            &cancelled,
        )
        .unwrap_err(),
        StyError::Cancelled
    );
}

// ============================================================================
// 4. Adversarial Corruption Suite (Zero Panics, Always `Err(StyError::...)`)
// ============================================================================

#[test]
fn adversarial_corruption_zero_panics() {
    let n = 64usize;
    let batch = dense_batch(
        vec![
            ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64((0..n as i64).collect()),
            ),
            ColumnVector::new(
                LogicalType::Float64,
                ColumnData::FlatF64((0..n).map(|i| (i as f64) * 0.25 + 10.0).collect()),
            ),
            make_shredded_variant_col(n, false, 100),
        ],
        n,
        0,
    );
    let schema = [
        LogicalType::Int64,
        LogicalType::Float64,
        LogicalType::Variant,
    ];

    // Write valid baseline with uncompressed footer (so we can surgically corrupt fields & recompute CRCs).
    let mut writer = StyWriter::new(StyWriteOptions::default().with_uncompressed());
    #[cfg(feature = "cst")]
    {
        use stury::model::cst::{CstBuilder, FormatId, SourceBuf, SpanRef, SyntaxKind, TokenKind};
        let src = SourceBuf::from_utf8(b"hello".to_vec()).unwrap();
        let mut b = CstBuilder::new(FormatId::Sty, src);
        b.start_node(SyntaxKind::ROOT, 0, 7).unwrap();
        b.push_token(
            TokenKind::IDENT,
            0,
            SpanRef::source(0, 5).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.finish_node().unwrap();
        writer.attach_cst_tree(&b.finish().unwrap()).unwrap();
    }
    let mut valid = Vec::new();
    writer
        .begin(&["id", "amt", "doc"], &schema, &mut valid)
        .unwrap();
    writer.write_batch(&batch, &mut valid).unwrap();
    writer.finish(&mut valid).unwrap();

    let assert_rejects = |mutated: Vec<u8>, label: &str| {
        let ra: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::new(mutated.into()));
        let res = validate_sty(ra, &InlineExecutor, &NeverCancel);
        assert!(res.is_err(), "{label}: expected Err(StyError), got Ok(())");
    };

    // (a) Truncations at every key boundary.
    for cut in [0, 1, 32, 63, 64, 128, 319, valid.len() / 2, valid.len() - 1] {
        if cut < valid.len() {
            assert_rejects(valid[..cut].to_vec(), &format!("trunc-{cut}"));
        }
    }

    // (b) Bad header magic & bad trailer magic.
    {
        let mut bad = valid.clone();
        bad[0] ^= 0xFF;
        assert_rejects(bad, "bad-header-magic");
    }
    {
        let mut bad = valid.clone();
        let len = bad.len();
        bad[len - 1] ^= 0xFF;
        assert_rejects(bad, "bad-trailer-magic");
    }

    // (c) Bad header CRC, bad footer CRC, bad page CRC.
    {
        let mut bad = valid.clone();
        bad[60] ^= 0x01;
        assert_rejects(bad, "bad-header-crc");
    }
    {
        let mut bad = valid.clone();
        let tr_off = bad.len() - 64;
        let f_off = u64::from_le_bytes(bad[tr_off..tr_off + 8].try_into().unwrap()) as usize;
        bad[f_off + 8] ^= 0x55;
        assert_rejects(bad, "bad-footer-crc");
    }
    {
        let mut bad = valid.clone();
        bad[128] ^= 0xAA;
        assert_rejects(bad, "bad-page-crc");
    }

    // (d) Huge uncompressed-len footer decompression bomb (with valid trailer CRC!).
    {
        let mut bad = valid.clone();
        let tr = bad.len() - 64;
        bad[tr + 12..tr + 16].copy_from_slice(&(512u32 * 1024 * 1024).to_le_bytes());
        bad[tr + 16] = 2;
        patch_crc32c_at(&mut bad, tr..tr + 56, tr + 56);
        assert_rejects(bad, "footer-decompression-bomb");
    }

    // (e) Overlapping / out-of-bounds footer section offsets (with recomputed footer + trailer CRCs!).
    {
        let mut bad = valid.clone();
        let tr = bad.len() - 64;
        let f_off = u64::from_le_bytes(bad[tr..tr + 8].try_into().unwrap()) as usize;
        let f_len = u32::from_le_bytes(bad[tr + 8..tr + 12].try_into().unwrap()) as usize;
        bad[f_off + 48 + 16..f_off + 48 + 20].copy_from_slice(&0u32.to_le_bytes());
        patch_crc32c_at(&mut bad, f_off..f_off + f_len, tr + 44);
        patch_crc32c_at(&mut bad, tr..tr + 56, tr + 56);
        assert_rejects(bad, "overlapping-footer-sections");
    }

    // (f) Invalid cascade_depth = 3 on first page frame (with valid page header CRC!).
    {
        let mut bad = valid.clone();
        bad[64 + 1] = 3;
        patch_crc32c_at(&mut bad, 64..64 + 60, 64 + 60);
        assert_rejects(bad, "invalid-cascade-depth");
    }

    // (g) Corrupted ALP page payload + recomputed page payload CRC & header CRC.
    {
        let mut bad = valid.clone();
        for off in (64..bad.len().saturating_sub(128)).step_by(64) {
            if bad[off] == 0 && (bad[off + 2] == 3 || bad[off + 2] == 4) {
                let plen = u32::from_le_bytes(bad[off + 24..off + 28].try_into().unwrap()) as usize;
                if off + 64 + plen <= bad.len() && plen >= 16 {
                    bad[off + 64] = 0x99;
                    let new_crc = mask_crc32c(crc32c(&bad[off + 64..off + 64 + plen]));
                    bad[off + 56..off + 60].copy_from_slice(&new_crc.to_le_bytes());
                    patch_crc32c_at(&mut bad, off..off + 60, off + 60);
                    assert_rejects(bad.clone(), "corrupt-alp-payload");
                    break;
                }
            }
        }
    }

    // (h) Corrupted SVS1 shredded variant payload.
    {
        if let Some(pos) = valid.windows(4).position(|w| w == b"SVS1") {
            let mut bad = valid.clone();
            bad[pos] = b'X';
            assert_rejects(bad, "corrupt-svs1-magic");
        }
    }

    // (i) Corrupted `"sty.cst"` slab payload.
    #[cfg(feature = "cst")]
    {
        if let Some(pos) = valid.windows(4).position(|w| w == b"STYC") {
            let mut bad = valid.clone();
            bad[pos] = b'Z';
            assert_rejects(bad, "corrupt-styc-magic");
        }
    }
}

// ============================================================================
// 5. End-to-End SQL (`QueryEngine` on `StyTableSource`, Zero-I/O `COUNT(*)`)
// ============================================================================

#[cfg(feature = "query-core")]
#[test]
fn sql_end_to_end_zero_io_count_group_by_and_pushdown() {
    use stury::ops::query::{QueryEngine, StyTableSource, TableSource};

    let n = 600usize;
    let ids: Vec<i64> = (0..n as i64).collect();
    let grps: Vec<i64> = (0..n as i64).map(|i| i % 5).collect();
    let vals: Vec<f64> = (0..n).map(|i| ((i % 10) as f64) * 1.5).collect();
    let tags_owned: Vec<String> = (0..n)
        .map(|i| {
            if i % 20 == 0 {
                String::from("hit")
            } else {
                String::from("miss")
            }
        })
        .collect();
    let tags_refs: Vec<Option<&[u8]>> = tags_owned.iter().map(|s| Some(s.as_bytes())).collect();
    let batch = dense_batch(
        vec![
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(ids)),
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(grps)),
            ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(vals)),
            make_string_col(LogicalType::Utf8, &tags_refs),
        ],
        n,
        0,
    );
    let mut sql_opts = StyWriteOptions::default();
    sql_opts.stripe_row_limit = 100;
    let bytes = write_sty_batches(
        &["id", "grp", "val", "tag"],
        &[
            LogicalType::Int64,
            LogicalType::Int64,
            LogicalType::Float64,
            LogicalType::Utf8,
        ],
        &[batch],
        sql_opts,
        &InlineExecutor,
        &NeverCancel,
    )
    .expect("write sql fixture");

    let ra = Arc::new(CountingReadAt::new(bytes));
    let src =
        Arc::new(StyTableSource::from_read_at(Arc::clone(&ra) as Arc<dyn ReadAt>).expect("open"));
    assert_eq!(src.exact_row_count(), Some(600));

    // Reset I/O counter after open: `SELECT COUNT(*) FROM t` must perform ZERO data page reads!
    ra.reset();
    let eng = QueryEngine::new().with_table("t", src);
    let cnt = eng
        .query_sql_serial("SELECT COUNT(*) FROM t")
        .expect("COUNT(*)");
    assert_eq!(
        cnt.batches[0].columns[0].slice_row_typed_scalar(0),
        ScalarValue::Int64(600)
    );
    assert_eq!(
        ra.reads(),
        0,
        "SELECT COUNT(*) on StyTableSource must be zero-I/O after open"
    );

    // GROUP BY + ORDER BY.
    let grp = eng
        .query_sql_serial("SELECT grp, COUNT(*) AS c FROM t GROUP BY grp ORDER BY grp")
        .expect("GROUP BY");
    let mut got_grps = Vec::new();
    for b in &grp.batches {
        for r in 0..b.raw_len {
            got_grps.push((
                b.columns[0].slice_row_typed_scalar(r),
                b.columns[1].slice_row_typed_scalar(r),
            ));
        }
    }
    assert_eq!(
        got_grps,
        (0..5i64)
            .map(|g| (ScalarValue::Int64(g), ScalarValue::Int64(120)))
            .collect::<Vec<_>>()
    );

    // WHERE pushdown (zone-map on `id >= 400` + SBBF on `tag = 'hit'`).
    let filt = eng
        .query_sql_serial("SELECT COUNT(*) FROM t WHERE id >= 400 AND tag = 'hit'")
        .expect("WHERE pushdown");
    assert_eq!(
        filt.batches[0].columns[0].slice_row_typed_scalar(0),
        ScalarValue::Int64(10)
    );
}

// ============================================================================
// 6. End-to-End CLI (`fmt --to sty`, `validate`, `fmt --to csv`, `--sql`)
// ============================================================================

#[cfg(feature = "cli")]
#[test]
fn cli_end_to_end_fmt_validate_and_sql() {
    use std::fs;
    use std::process::Command;

    let dir = std::env::temp_dir().join(format!("stury-sty-cli-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("mkdir");
    let csv_in = dir.join("input.csv");
    let sty_out = dir.join("out.sty");
    fs::write(
        &csv_in,
        "id,name,amt\n1,alice,10.5\n2,bob,20.25\n3,carol,30.75\n",
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_stury");

    // 1. `stury fmt --to sty input.csv -o out.sty`
    let out = Command::new(bin)
        .args([
            "fmt",
            "--to",
            "sty",
            csv_in.to_str().unwrap(),
            "-o",
            sty_out.to_str().unwrap(),
        ])
        .output()
        .expect("run fmt --to sty");
    assert!(
        out.status.success(),
        "fmt --to sty failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let raw = fs::read(&sty_out).expect("read out.sty");
    assert_eq!(&raw[..4], b"STYF", "out.sty must start with STYF magic");

    // 2. `stury validate out.sty`
    let val = Command::new(bin)
        .args(["validate", sty_out.to_str().unwrap()])
        .output()
        .expect("run validate");
    assert!(
        val.status.success(),
        "validate out.sty failed: {}",
        String::from_utf8_lossy(&val.stderr)
    );

    // 3. `stury fmt --to csv out.sty`
    let csv_rt = Command::new(bin)
        .args(["fmt", "--to", "csv", sty_out.to_str().unwrap()])
        .output()
        .expect("run fmt --to csv");
    assert!(
        csv_rt.status.success(),
        "fmt --to csv failed: {}",
        String::from_utf8_lossy(&csv_rt.stderr)
    );
    let csv_text = String::from_utf8(csv_rt.stdout).expect("utf8 csv");
    assert!(csv_text.contains("alice") && csv_text.contains("bob") && csv_text.contains("carol"));

    // 4. `stury --sql -c "SELECT COUNT(*) AS n FROM _" out.sty`
    let sql = Command::new(bin)
        .args([
            "--sql",
            "-c",
            "SELECT COUNT(*) AS n FROM _",
            sty_out.to_str().unwrap(),
        ])
        .output()
        .expect("run --sql");
    assert!(
        sql.status.success(),
        "--sql on out.sty failed: {}",
        String::from_utf8_lossy(&sql.stderr)
    );
    let sql_text = String::from_utf8(sql.stdout).expect("utf8 sql");
    assert!(
        sql_text.contains('3'),
        "expected COUNT(*) = 3 in SQL output, got: {sql_text:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 7. Security / P0 Regression Suite, Parquet SBBF Interop & M4.2 API Seams
// ============================================================================

fn resign_sty_footer_and_trailer(buf: &mut [u8], footer_off: usize, footer_len: usize) {
    let f = &mut buf[footer_off..footer_off + footer_len];
    // Re-sign all 10 section CRCs in StyFooterHeader (32B header + 10 * 16B entries = 192B).
    for i in 0..10usize {
        let eo = 32 + i * 16;
        let rel = u32::from_le_bytes(f[eo..eo + 4].try_into().unwrap()) as usize;
        let len = u32::from_le_bytes(f[eo + 4..eo + 8].try_into().unwrap()) as usize;
        let scrc = mask_crc32c(crc32c(&f[rel..rel + len]));
        f[eo + 12..eo + 16].copy_from_slice(&scrc.to_le_bytes());
    }
    let fcrc = mask_crc32c(crc32c(&buf[footer_off..footer_off + footer_len]));
    let tr = buf.len() - 64;
    buf[tr + 40..tr + 44].copy_from_slice(&fcrc.to_le_bytes());
    let tcrc = mask_crc32c(crc32c(&buf[tr..tr + 56]));
    buf[tr + 56..tr + 60].copy_from_slice(&tcrc.to_le_bytes());
}

fn trailer_footer_span(buf: &[u8]) -> (usize, usize) {
    let tr = buf.len() - 64;
    let foff = u64::from_le_bytes(buf[tr..tr + 8].try_into().unwrap()) as usize;
    let flen = u32::from_le_bytes(buf[tr + 8..tr + 12].try_into().unwrap()) as usize;
    (foff, flen)
}

#[test]
fn p0_1_run_end_integer_with_nulls_rejected() {
    // 64 identical i64 values -> encoder selects Stage0Codec::RunEnd (code 6).
    let batch = dense_batch(
        vec![ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(vec![42i64; 64]),
        )],
        64,
        0,
    );
    let mut raw = write_sty_batches(
        &["x"],
        &[LogicalType::Int64],
        &[batch],
        StyWriteOptions::default().with_uncompressed(),
        &InlineExecutor,
        &NeverCancel,
    )
    .expect("write RunEnd fixture");
    let styp = raw
        .windows(4)
        .position(|w| w == b"STYP")
        .expect("STYP frame");
    assert_eq!(raw[styp + 6], 6, "expected Stage0Codec::RunEnd");

    // Mutate header + FooterPageDesc to claim null_count = 1 with an 8-byte validity bitmap
    // inserted before the RunEnd payload (whose logical_len = 63 valid rows).
    let old_pay_len = u32::from_le_bytes(raw[styp + 28..styp + 32].try_into().unwrap()) as usize;
    let mut new_pay = Vec::with_capacity(8 + old_pay_len);
    new_pay.extend_from_slice(&(!1u64).to_le_bytes()); // row 0 null, rows 1..64 valid (63 ones)
    let mut run_body = raw[styp + 64..styp + 64 + old_pay_len].to_vec();
    run_body[4..8].copy_from_slice(&63u32.to_le_bytes()); // logical_len = 63
    run_body[16..18].copy_from_slice(&63u16.to_le_bytes()); // single run end = 63
    new_pay.extend_from_slice(&run_body);

    // Build a standalone crafted frame and probe via direct decoder (plus validate rejection).
    let mut frame = vec![0u8; 1 + 64 + new_pay.len()];
    frame[0] = 1; // LogicalType::Int64
    frame[1..65].copy_from_slice(&raw[styp..styp + 64]);
    frame[1 + 24..1 + 28].copy_from_slice(&1u32.to_le_bytes()); // null_count = 1
    frame[1 + 28..1 + 32].copy_from_slice(&(new_pay.len() as u32).to_le_bytes());
    frame[1 + 32..1 + 36].copy_from_slice(&(new_pay.len() as u32).to_le_bytes());
    frame[1 + 40..1 + 44].copy_from_slice(&8u32.to_le_bytes()); // validity_byte_len = 8
    frame[1 + 48..1 + 52].copy_from_slice(&0u32.to_le_bytes()); // clear NO_NULLS flag
    let pcrc = mask_crc32c(crc32c(&new_pay));
    frame[1 + 56..1 + 60].copy_from_slice(&pcrc.to_le_bytes());
    frame[65..].copy_from_slice(&new_pay);
    // Direct probe must not panic on RunEnd + nulls.
    stury::formats::sty::fuzz_probe_internal(5, &frame);

    // Also test container-level footer vs page header null_count mismatch rejection (P0-6).
    raw[styp + 24..styp + 28].copy_from_slice(&1u32.to_le_bytes());
    patch_crc32c_at(&mut raw, styp..styp + 60, styp + 60);
    let ra: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::new(raw.into()));
    let r = StyReader::open(ra, &StyReadOptions::default()).expect("open");
    assert!(
        r.read_all_batches(StyReadOptions::default(), &InlineExecutor, &NeverCancel)
            .is_err()
    );
}

#[test]
fn p0_2_and_p0_3_oom_and_svs1_bombs_rejected_cleanly() {
    // P0-2a: all-null page claiming row_count = u32::MAX (must fail cap without OOM/panic).
    let mut f = vec![0u8; 1 + 64];
    f[0] = 1; // Int64
    f[1..5].copy_from_slice(b"STYP");
    f[5] = 1; // PageKind::Data
    f[1 + 20..1 + 24].copy_from_slice(&u32::MAX.to_le_bytes());
    f[1 + 24..1 + 28].copy_from_slice(&u32::MAX.to_le_bytes());
    f[1 + 48..1 + 52].copy_from_slice(&1u32.to_le_bytes()); // ALL_NULL
    stury::formats::sty::fuzz_probe_internal(5, &f);

    // P0-2b: BitPackFoR bw=0 claiming huge row_count.
    let mut bp = vec![0u8; 1 + 64 + 24];
    bp[0] = 1;
    bp[1..5].copy_from_slice(b"STYP");
    bp[5..9].copy_from_slice(&[1, 1, 1, 0]); // Data, depth=1, BitPackFoR, None
    bp[1 + 20..1 + 24].copy_from_slice(&10_000_000u32.to_le_bytes());
    bp[1 + 28..1 + 32].copy_from_slice(&24u32.to_le_bytes());
    bp[1 + 32..1 + 36].copy_from_slice(&24u32.to_le_bytes());
    bp[65..69].copy_from_slice(&[0, 0, 8, 0]);
    bp[69..73].copy_from_slice(&10_000_000u32.to_le_bytes());
    stury::formats::sty::fuzz_probe_internal(5, &bp);

    // P0-2c: Truncated 16B ALP payload claiming huge total_values.
    let mut alp_bomb = vec![0u8; 2 + 16];
    alp_bomb[0..2].copy_from_slice(&8192u16.to_le_bytes());
    alp_bomb[2] = 0; // ALP_SCHEME_DECIMAL
    alp_bomb[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    stury::formats::sty::fuzz_probe_internal(1, &alp_bomb);

    // P0-3a: SVS1 metadata_len = u32::MAX pre-bounds bomb.
    let mut svs_meta = Vec::new();
    svs_meta.extend_from_slice(&1u16.to_le_bytes());
    svs_meta.extend_from_slice(b"SVS1");
    svs_meta.extend_from_slice(&1u32.to_le_bytes());
    svs_meta.extend_from_slice(&u32::MAX.to_le_bytes());
    stury::formats::sty::fuzz_probe_internal(3, &svs_meta);

    // P0-3b: SVS1 Array with offsets [0, 100_000_000] amplification bomb.
    let mut svs_arr = Vec::new();
    svs_arr.extend_from_slice(&1u16.to_le_bytes());
    svs_arr.extend_from_slice(b"SVS1");
    svs_arr.extend_from_slice(&1u32.to_le_bytes());
    svs_arr.extend_from_slice(&3u32.to_le_bytes());
    svs_arr.extend_from_slice(&[1, 0, 0]); // empty variant metadata
    svs_arr.push(3 << 1); // Array, no residual
    svs_arr.push(0); // all valid bm
    svs_arr.extend_from_slice(&0u32.to_le_bytes());
    svs_arr.extend_from_slice(&100_000_000u32.to_le_bytes());
    svs_arr.push(0); // empty child node
    stury::formats::sty::fuzz_probe_internal(3, &svs_arr);
}

#[test]
fn p0_4_overlapping_sketch_blobs_rejected() {
    let batch = dense_batch(
        vec![
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64((0..64).collect())),
            ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64((100..164).collect()),
            ),
        ],
        64,
        0,
    );
    let mut raw = write_sty_batches(
        &["a", "b"],
        &[LogicalType::Int64, LogicalType::Int64],
        &[batch],
        StyWriteOptions::default().with_uncompressed(),
        &InlineExecutor,
        &NeverCancel,
    )
    .expect("write 2-col sketch fixture");

    let (foff, flen) = trailer_footer_span(&raw);
    // Section 7 (sketches) directory entry is at footer_off + 32 + 7*16.
    let s7_ent = foff + 32 + 7 * 16;
    let s7_rel = u32::from_le_bytes(raw[s7_ent..s7_ent + 4].try_into().unwrap()) as usize;
    let s7_cnt = u32::from_le_bytes(raw[s7_ent + 8..s7_ent + 12].try_into().unwrap());
    assert_eq!(s7_cnt, 2, "expected 2 ULL sketches");
    // Point sketch 1's blob_rel_offset (stride 24, field at +12) to sketch 0's blob_rel_offset!
    let off0 = u32::from_le_bytes(
        raw[foff + s7_rel + 12..foff + s7_rel + 16]
            .try_into()
            .unwrap(),
    );
    let len0 = u32::from_le_bytes(
        raw[foff + s7_rel + 16..foff + s7_rel + 20]
            .try_into()
            .unwrap(),
    );
    let crc0 = u32::from_le_bytes(
        raw[foff + s7_rel + 20..foff + s7_rel + 24]
            .try_into()
            .unwrap(),
    );
    let e1 = foff + s7_rel + 24;
    raw[e1 + 12..e1 + 16].copy_from_slice(&off0.to_le_bytes());
    raw[e1 + 16..e1 + 20].copy_from_slice(&len0.to_le_bytes());
    raw[e1 + 20..e1 + 24].copy_from_slice(&crc0.to_le_bytes());
    resign_sty_footer_and_trailer(&mut raw, foff, flen);

    let ra: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::new(raw.into()));
    let err = StyReader::open(ra, &StyReadOptions::default())
        .err()
        .expect("overlapping sketch blobs MUST be rejected");
    assert!(
        matches!(err, StyError::CorruptFormat(_)),
        "expected CorruptFormat, got {err:?}"
    );
}

#[cfg(feature = "cst")]
#[test]
fn p0_5_cst_slab_shared_trivia_and_tree_overlap_rejected() {
    use stury::model::cst::{
        CstBuilder, SourceBuf, SyntaxKind, TokenKind, TriviaKind, TriviaPiece,
    };
    use stury::model::format::FormatId;

    // Build a minimal valid CST with 2 tokens, each having 1 leading space trivia (" a b").
    let src = " a b";
    let mut b = CstBuilder::new(
        FormatId::Json,
        SourceBuf::from_utf8(src.as_bytes().to_vec()).unwrap(),
    );
    b.start_node(SyntaxKind(1), 0, 0).unwrap();
    let l0 = b.mark_trivia();
    b.push_trivia(TriviaPiece::new(TriviaKind::Space, false, 0, 1).unwrap())
        .unwrap();
    let l1 = b.mark_trivia();
    b.push_token_marked(
        TokenKind(2),
        0,
        stury::model::cst::SpanRef::source(1, 1).unwrap(),
        l0,
        l1,
        l1,
    )
    .unwrap();
    let l2 = b.mark_trivia();
    b.push_trivia(TriviaPiece::new(TriviaKind::Space, false, 2, 1).unwrap())
        .unwrap();
    let l3 = b.mark_trivia();
    b.push_token_marked(
        TokenKind(2),
        0,
        stury::model::cst::SpanRef::source(3, 1).unwrap(),
        l2,
        l3,
        l3,
    )
    .unwrap();
    b.finish_node().unwrap();
    let tree = b.finish().unwrap();

    let mut w = StyWriter::new(StyWriteOptions::default().with_uncompressed());
    w.attach_cst_tree(&tree).expect("attach cst");
    let mut out = Vec::new();
    w.begin(&["x"], &[LogicalType::Int64], &mut out).unwrap();
    w.write_batch(
        &dense_batch(
            vec![ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![1]),
            )],
            1,
            0,
        ),
        &mut out,
    )
    .unwrap();
    w.finish(&mut out).unwrap();

    let styc = out
        .windows(4)
        .position(|w| w == b"STYC")
        .expect("STYC slab");
    // Locate tokens section (trees=16->64, nodes=20->64, tokens starts at styc+64+128).
    // Token 1 starts at +24; its trivia_start is at +12..+16: point token 1 to trivia index 0!
    let tok1_triv_start = styc + 64 + 128 + 24 + 12;
    out[tok1_triv_start..tok1_triv_start + 4].copy_from_slice(&0u32.to_le_bytes());
    // Re-sign STYC payload CRC and header CRC, plus aux slab CRC in footer.
    let (foff, flen) = trailer_footer_span(&out);
    let s9_ent = foff + 32 + 9 * 16;
    let s9_rel = u32::from_le_bytes(out[s9_ent..s9_ent + 4].try_into().unwrap()) as usize;
    let aux_len = u64::from_le_bytes(
        out[foff + s9_rel + 16..foff + s9_rel + 24]
            .try_into()
            .unwrap(),
    ) as usize;
    let pcrc = mask_crc32c(crc32c(&out[styc + 64..styc + aux_len]));
    out[styc + 0x38..styc + 0x3C].copy_from_slice(&pcrc.to_le_bytes());
    patch_crc32c_at(&mut out, styc..styc + 0x3C, styc + 0x3C);
    let scrc = mask_crc32c(crc32c(&out[styc..styc + aux_len]));
    out[foff + s9_rel + 24..foff + s9_rel + 28].copy_from_slice(&scrc.to_le_bytes());
    resign_sty_footer_and_trailer(&mut out, foff, flen);

    let ra: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::new(out.into()));
    let r = StyReader::open(ra, &StyReadOptions::default()).expect("open");
    assert!(
        r.read_cst_tree().is_err(),
        "shared CST trivia piece MUST be rejected"
    );
}

#[test]
fn p0_6_dict_crc_and_dict_page_idx_kind_validated() {
    let items: Vec<Option<&[u8]>> = (0..128)
        .map(|i| {
            Some(if i % 2 == 0 {
                b"alpha".as_slice()
            } else {
                b"beta".as_slice()
            })
        })
        .collect();
    let batch = dense_batch(vec![make_string_col(LogicalType::Utf8, &items)], 128, 0);
    let valid = write_sty_batches(
        &["s"],
        &[LogicalType::Utf8],
        &[batch],
        StyWriteOptions::default().with_uncompressed(),
        &InlineExecutor,
        &NeverCancel,
    )
    .expect("write dict fixture");

    // 1. Corrupt 1 byte of the uncompressed Dict page payload (first STYP frame is Dict, kind=2).
    let dict_pos = valid
        .windows(5)
        .position(|w| w == [b'S', b'T', b'Y', b'P', 2])
        .expect("Dict STYP frame");
    let mut bad_crc = valid.clone();
    bad_crc[dict_pos + 64] ^= 0xFF;
    let r = StyReader::open(
        Arc::new(OwnedReadAt::new(bad_crc.into())),
        &StyReadOptions::default(),
    )
    .expect("open");
    assert!(
        matches!(
            r.read_all_batches(StyReadOptions::default(), &InlineExecutor, &NeverCancel),
            Err(StyError::ChecksumMismatch(_))
        ),
        "corrupted uncompressed Dict payload CRC MUST fail with ChecksumMismatch"
    );

    // 2. Point chunk.dict_page_idx to the Data page index (1) instead of Dict page index (0).
    let mut bad_idx = valid.clone();
    let (foff, flen) = trailer_footer_span(&bad_idx);
    let s4_ent = foff + 32 + 4 * 16;
    let s4_rel = u32::from_le_bytes(bad_idx[s4_ent..s4_ent + 4].try_into().unwrap()) as usize;
    // StyColumnChunkDesc: dict_page_idx is at offset 40..44 (u32).
    bad_idx[foff + s4_rel + 40..foff + s4_rel + 44].copy_from_slice(&1u32.to_le_bytes());
    resign_sty_footer_and_trailer(&mut bad_idx, foff, flen);
    assert!(
        StyReader::open(
            Arc::new(OwnedReadAt::new(bad_idx.into())),
            &StyReadOptions::default()
        )
        .is_err(),
        "dict_page_idx pointing to a Data page MUST be rejected in validate_layout"
    );
}

#[test]
fn p0_7_variant_is_null_with_outer_sql_nulls_and_dotted_key_escaping() {
    // 1. Outer SQL NULL rows + non-null objects where EVERY object has non-null `price`.
    let col = make_shredded_variant_col(64, false, 100);
    let bytes = write_sty_batches(
        &["v"],
        &[LogicalType::Variant],
        &[dense_batch(vec![col], 64, 0)],
        StyWriteOptions::default().with_uncompressed(),
        &InlineExecutor,
        &NeverCancel,
    )
    .expect("write shredded variant");
    let r = StyReader::open(
        Arc::new(OwnedReadAt::new(bytes.into())),
        &StyReadOptions::default(),
    )
    .expect("open");
    // Row 0, 19, 38, 57 are outer SQL NULLs -> `price IS NULL` MUST NOT skip this stripe!
    assert!(
        r.variant_field_may_match(0, 0, &["price"], &PredicateOp::IsNull)
            .expect("variant_field_may_match"),
        "P0-7: outer SQL NULLs must prevent IsNull skip even when all non-null objects have non-null price"
    );
    // Meanwhile `price > 500` CAN still safely skip (max price is 139).
    assert!(
        !r.variant_field_may_match(
            0,
            0,
            &["price"],
            &PredicateOp::Cmp(CmpOp::Gt, ScalarValue::Int64(500))
        )
        .expect("variant_field_may_match > 500"),
        "price > 500 should still skip soundly"
    );

    // 2. P2-1: literal dotted key `"a.b"` must NOT collide with nested path `["a", "b"]`!
    let mut mb = VariantMetadataBuilder::new();
    let r_ab = mb.intern(b"a.b") as usize;
    let r_a = mb.intern(b"a") as usize;
    let r_b = mb.intern(b"b") as usize;
    let (meta, remap) = mb.finish();
    let (k_ab, k_a, k_b) = (remap[r_ab], remap[r_a], remap[r_b]);
    let (mut views, mut pack) = (Vec::new(), Vec::new());
    for i in 0..32i64 {
        let (mut v1, mut v2, mut inner, mut outer) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        variant_enc::encode_i64(&mut v1, 10 + i);
        variant_enc::encode_i64(&mut v2, 900 + i);
        variant_enc::encode_object(&mut inner, &[(k_b, v2.as_slice())]);
        let mut fields = vec![(k_ab, v1.as_slice()), (k_a, inner.as_slice())];
        fields.sort_by_key(|&(id, _)| id);
        variant_enc::encode_object(&mut outer, &fields);
        let sv = StringView::try_new_inline(&outer).unwrap_or_else(|| {
            let off = pack.len() as u32;
            pack.extend_from_slice(&outer);
            StringView::new_outline(&outer, 0, off)
        });
        views.push(sv);
    }
    let bufs = if pack.is_empty() {
        BufferBackingList::Empty
    } else {
        BufferBackingList::One(BufferBacking::from_vec(pack))
    };
    let vc = VariantColumn::from_parts(meta, views, bufs);
    let col2 = ColumnVector::new(LogicalType::Variant, ColumnData::Variant(Box::new(vc)));
    let bytes2 = write_sty_batches(
        &["v"],
        &[LogicalType::Variant],
        &[dense_batch(vec![col2], 32, 0)],
        StyWriteOptions::default().with_uncompressed(),
        &InlineExecutor,
        &NeverCancel,
    )
    .expect("write dotted key variant");
    let r2 = StyReader::open(
        Arc::new(OwnedReadAt::new(bytes2.into())),
        &StyReadOptions::default(),
    )
    .expect("open");
    // Literal `"a.b"` is in [10..41] -> `> 500` skips; nested `["a", "b"]` is in [900..931] -> `> 500` matches!
    assert!(
        !r2.variant_field_may_match(
            0,
            0,
            &["a.b"],
            &PredicateOp::Cmp(CmpOp::Gt, ScalarValue::Int64(500))
        )
        .unwrap()
    );
    assert!(
        r2.variant_field_may_match(
            0,
            0,
            &["a", "b"],
            &PredicateOp::Cmp(CmpOp::Gt, ScalarValue::Int64(500))
        )
        .unwrap()
    );
}

#[test]
fn p0_8_nested_stage1_compression_inside_compressed_list_rejected() {
    // Craft an outer List<Int64> frame with stage1=Lz4Raw whose embedded child frame also sets stage1=Lz4Raw.
    let child_pay = vec![0u8; 64];
    let mut child_hdr = [0u8; 64];
    child_hdr[..4].copy_from_slice(b"STYP");
    child_hdr[4..8].copy_from_slice(&[1, 1, 0, 2]); // Data, depth=1, Plain, Lz4Raw
    child_hdr[20..24].copy_from_slice(&8u32.to_le_bytes()); // row_count=8
    child_hdr[28..32].copy_from_slice(&(child_pay.len() as u32).to_le_bytes());
    child_hdr[32..36].copy_from_slice(&64u32.to_le_bytes());
    child_hdr[36..40].copy_from_slice(&64u32.to_le_bytes());
    let ccrc = mask_crc32c(crc32c(&child_pay));
    child_hdr[56..60].copy_from_slice(&ccrc.to_le_bytes());
    patch_crc32c_at(&mut child_hdr, 0..60, 60);

    let mut logical = Vec::new();
    // List offsets for 1 row with 8 elements: [0, 8], padded to 8B.
    logical.extend_from_slice(&0u32.to_le_bytes());
    logical.extend_from_slice(&8u32.to_le_bytes());
    logical.extend_from_slice(&((64 + child_pay.len()) as u32).to_le_bytes());
    logical.extend_from_slice(&0u32.to_le_bytes());
    logical.extend_from_slice(&child_hdr);
    logical.extend_from_slice(&child_pay);

    let mut comp = Vec::new();
    stury::io::compress::compress_block(stury::io::compress::Codec::Lz4Raw, &logical, &mut comp)
        .unwrap();
    let mut frame = vec![0u8; 1 + 64 + comp.len()];
    frame[0] = 7; // LogicalType::List(Int64)
    frame[1..5].copy_from_slice(b"STYP");
    frame[5..9].copy_from_slice(&[1, 1, 0, 2]); // Data, depth=1, Plain, Lz4Raw
    frame[1 + 20..1 + 24].copy_from_slice(&1u32.to_le_bytes()); // 1 list row
    frame[1 + 28..1 + 32].copy_from_slice(&(comp.len() as u32).to_le_bytes());
    frame[1 + 32..1 + 36].copy_from_slice(&(logical.len() as u32).to_le_bytes());
    frame[1 + 36..1 + 40].copy_from_slice(&(logical.len() as u32).to_le_bytes());
    frame[65..].copy_from_slice(&comp);
    stury::formats::sty::fuzz_probe_internal(5, &frame);
}

#[test]
fn parquet_sbbf_wire_spec_interop_and_m42_api_seams() {
    use stury::formats::detect::sniff_bytes;
    use stury::host::{OsStoreVfs, StoreVfs, WriteAtByteWrite};
    use stury::io::checksum::xxh64_seed0;
    use stury::model::format::FormatId;

    // 1. Sniff non-collision: `STYF: true\n` must NOT sniff as Sty!
    assert_ne!(sniff_bytes(b"STYF: true\n").format, Some(FormatId::Sty));

    // 2. Write via `WriteAtByteWrite` onto `OsStoreVfs` with M4.2 flags + custom aux slab.
    let dir = std::env::temp_dir().join(format!("stury-sty-m42-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let vfs = OsStoreVfs::new(dir.clone());
    let sf = vfs.create_file("seg0.sty").unwrap();
    let mut sink = WriteAtByteWrite::new(sf);

    let mut wopts = StyWriteOptions::default()
        .with_sorted_by_pk(true)
        .with_immutable_dbsty_segment(true);
    wopts.stripe_row_limit = 50;
    let mut writer = StyWriter::new(wopts);
    writer.add_aux_slab(String::from("dbsty.meta"), 7, 0, b"epoch=42".to_vec());

    let n = 120usize;
    let keys: Vec<i64> = (0..n as i64).map(|i| i * 10).collect();
    let vals: Vec<Option<&[u8]>> = (0..n)
        .map(|i| {
            Some(if i % 3 == 0 {
                b"red".as_slice()
            } else {
                b"blue".as_slice()
            })
        })
        .collect();
    writer
        .begin(
            &["pk", "color"],
            &[LogicalType::Int64, LogicalType::Utf8],
            &mut sink,
        )
        .unwrap();
    for (seq, chunk_range) in [0..50usize, 50..100, 100..120].into_iter().enumerate() {
        let len = chunk_range.len();
        let b = dense_batch(
            vec![
                ColumnVector::new(
                    LogicalType::Int64,
                    ColumnData::FlatI64(keys[chunk_range.clone()].to_vec()),
                ),
                make_string_col(LogicalType::Utf8, &vals[chunk_range]),
            ],
            len,
            seq as u64,
        );
        writer.write_batch(&b, &mut sink).unwrap();
    }
    let report = writer.finish(&mut sink).unwrap();
    let sf = sink.into_inner();
    assert_eq!(report.bytes_written, sf.len());

    // Open back from disk and exercise every M4.2 API seam!
    let raw = std::fs::read(dir.join("seg0.sty")).unwrap();
    assert_eq!(sniff_bytes(&raw).format, Some(FormatId::Sty));
    let ra: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::new(raw.clone().into()));
    let reader = StyReader::open(Arc::clone(&ra), &StyReadOptions::default()).unwrap();
    let meta = reader.meta();
    assert_eq!(meta.stripe_count(), 3);
    assert_eq!(meta.stripe_row_count(0), Some(50));
    assert_eq!(meta.stripe_first_row(1), Some(50));
    assert_eq!(meta.stripe_row_count(2), Some(20));
    assert_eq!(meta.stripe_first_row(2), Some(100));
    assert_eq!(
        meta.header_flags() & 0b110,
        0b110,
        "SORTED_BY_PK + IMMUTABLE_DBSTY_SEGMENT"
    );
    assert_eq!(
        reader.read_aux_slab("dbsty.meta").unwrap().as_deref(),
        Some(b"epoch=42".as_slice())
    );

    let col_ps = meta.column_pruning_stats(0).expect("col pruning stats");
    assert_eq!(col_ps.column.min, Some(ScalarValue::Int64(0)));
    assert_eq!(col_ps.column.max, Some(ScalarValue::Int64(1190)));
    let ull = meta.column_ull_sketch(0).expect("ULL sketch");
    assert!(ull.estimate_i64() >= 100);

    // 3. Independent Apache Parquet Split Block Bloom Filter wire-spec verification!
    const PARQUET_SALT: [u32; 8] = [
        0x47b6_137b,
        0x4497_4d91,
        0x8824_ad5b,
        0xa2b7_289d,
        0x7054_95c7,
        0x2df1_424b,
        0x9efc_4947,
        0x5c6b_fb31,
    ];
    let chk_ps = meta.chunk_pruning_stats(0, 0).expect("chunk pruning stats");
    assert!(chk_ps.has_bloom_filter);
    let sb_off = chk_ps.bloom_filter_offset.unwrap() as usize;
    let sb_len = chk_ps.bloom_filter_length.unwrap() as usize;
    let sb_bytes = &raw[sb_off..sb_off + sb_len];
    assert_eq!(sb_len % 32, 0);
    let num_blocks = (sb_len / 32) as u64;
    for &k in &keys[..50] {
        let h = xxh64_seed0(&k.to_le_bytes());
        let bidx = (((h >> 32) * num_blocks) >> 32) as usize;
        let blk = &sb_bytes[bidx * 32..(bidx + 1) * 32];
        let low = h as u32;
        for (j, &salt) in PARQUET_SALT.iter().enumerate() {
            let word = u32::from_le_bytes(blk[j * 4..(j + 1) * 4].try_into().unwrap());
            let bit = 1u32 << (low.wrapping_mul(salt) >> 27);
            assert_ne!(
                word & bit,
                0,
                "Parquet SBBF wire-spec check failed for key {k} word {j}"
            );
        }
    }

    // 4. `read_stripe` and `fetch_rows` (unsorted + duplicates + OOB rejection).
    let s1 = reader
        .read_stripe(1, Some(&[0]), &StyReadOptions::default(), &NeverCancel)
        .unwrap();
    assert_eq!(s1.raw_len, 50);
    assert_eq!(
        s1.columns[0].slice_row_typed_scalar(0),
        ScalarValue::Int64(500)
    );

    let fetched = reader
        .fetch_rows(
            &[119, 0, 55, 0, 100],
            Some(&[0, 1]),
            &StyReadOptions::default(),
            &NeverCancel,
        )
        .unwrap();
    assert_eq!(fetched.raw_len, 5);
    assert_eq!(
        flatten_owned_rows(&[fetched], 0),
        vec![
            ScalarValue::Int64(1190),
            ScalarValue::Int64(0),
            ScalarValue::Int64(550),
            ScalarValue::Int64(0),
            ScalarValue::Int64(1000),
        ]
    );
    assert!(
        reader
            .fetch_rows(&[120], None, &StyReadOptions::default(), &NeverCancel)
            .is_err()
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn multi_col_predicate_and_page_zone_map_pruning_soundness() {
    // 2,000 rows in ONE stripe with small page_target_bytes -> multiple pages per column.
    let n = 2_000usize;
    let a: Vec<i64> = (0..n as i64).collect();
    let b: Vec<i64> = (0..n as i64).map(|i| (i / 100) * 10 + (i % 5)).collect();
    let c: Vec<i64> = (0..n as i64).map(|i| i * 3).collect();
    let mut wopts = StyWriteOptions::default().with_uncompressed();
    wopts.stripe_row_limit = 4_000;
    wopts.page_target_bytes = 4_096; // ~512 i64 rows per page -> 4 pages per column in 1 stripe
    let bytes = write_sty_batches(
        &["a", "b", "c"],
        &[LogicalType::Int64, LogicalType::Int64, LogicalType::Int64],
        &[dense_batch(
            vec![
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(a.clone())),
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(b.clone())),
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(c.clone())),
            ],
            n,
            0,
        )],
        wopts,
        &InlineExecutor,
        &NeverCancel,
    )
    .expect("write multi-page stripe");

    let ra: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::new(bytes.into()));
    let preds = vec![
        ScanPredicate {
            col: 0,
            op: PredicateOp::Cmp(CmpOp::Ge, ScalarValue::Int64(600)),
        },
        ScanPredicate {
            col: 1,
            op: PredicateOp::Between {
                lo: ScalarValue::Int64(120),
                hi: ScalarValue::Int64(145),
                lo_inclusive: true,
                hi_inclusive: true,
            },
        },
    ];
    let src = StyFileSource::open(
        ra,
        StyReadOptions {
            predicates: preds,
            ..StyReadOptions::default()
        },
    )
    .expect("open source");

    let mut state = stury::model::columnar::MorselSource::new_worker_state(&src);
    let mut scratch =
        VectorBatch::new_with_schema(stury::model::columnar::MorselSource::schema(&src), 2048);
    let mut got = Vec::new();
    while let Some(mut m) = stury::model::columnar::MorselSource::claim_morsel(&src) {
        while stury::model::columnar::MorselSource::next_batch(
            &src,
            &mut m,
            &mut state,
            &mut scratch,
            &NeverCancel,
        )
        .unwrap()
        {
            for r in 0..scratch.raw_len {
                got.push((
                    scratch.columns[0].slice_row_typed_scalar(r),
                    scratch.columns[1].slice_row_typed_scalar(r),
                    scratch.columns[2].slice_row_typed_scalar(r),
                ));
            }
        }
    }
    let stats = src.scan_stats();
    assert!(
        stats.pages_pruned > 0,
        "expected page zone maps to prune pages, stats={stats:?}"
    );

    let expected: Vec<_> = (0..n)
        .filter(|&i| a[i] >= 600 && b[i] >= 120 && b[i] <= 145)
        .map(|i| {
            (
                ScalarValue::Int64(a[i]),
                ScalarValue::Int64(b[i]),
                ScalarValue::Int64(c[i]),
            )
        })
        .collect();
    assert_eq!(
        got, expected,
        "multi-col page-zone-map pruned scan MUST match exact ground truth"
    );
}

#[test]
fn p1_1_stripe_accum_logical_type_compat_and_dict_key_widening() {
    // Batch 0: Decimal(9, 2) + Utf8 + Dict<U16, Utf8>
    // Batch 1: Decimal(9, 4) + Binary(non-UTF8) + Dict<U32, Utf8> (shared dict values)
    let shared_dict_vals = Arc::new(make_string_col(
        LogicalType::Utf8,
        &[Some(b"alpha-shared-dict"), Some(b"beta-shared-dict")],
    ));
    let b0 = dense_batch(
        vec![
            ColumnVector::new(
                LogicalType::Decimal {
                    precision: 9,
                    scale: 2,
                },
                ColumnData::FlatI32(vec![100, 250]),
            ),
            make_string_col(
                LogicalType::Utf8,
                &[Some(b"hello-utf8-value"), Some(b"world-utf8-value")],
            ),
            ColumnVector::new(
                LogicalType::Dict {
                    key_bits: 16,
                    value_type: Box::new(LogicalType::Utf8),
                },
                ColumnData::Dictionary {
                    keys: DictKeys::U16(vec![0, 1]),
                    values: Arc::clone(&shared_dict_vals),
                },
            ),
        ],
        2,
        0,
    );
    let b1 = dense_batch(
        vec![
            ColumnVector::new(
                LogicalType::Decimal {
                    precision: 9,
                    scale: 4,
                },
                ColumnData::FlatI32(vec![12_345, 50_000]),
            ),
            make_string_col(
                LogicalType::Binary,
                &[
                    Some(b"\xFF\xFE\x80\x81-raw-binary-0"),
                    Some(b"\x00\x01\xFF\xFE-raw-binary-1"),
                ],
            ),
            ColumnVector::new(
                LogicalType::Dict {
                    key_bits: 32,
                    value_type: Box::new(LogicalType::Utf8),
                },
                ColumnData::Dictionary {
                    keys: DictKeys::U32(vec![1, 0]),
                    values: Arc::clone(&shared_dict_vals),
                },
            ),
        ],
        2,
        1,
    );

    let schema = [
        LogicalType::Variant,
        LogicalType::Variant,
        LogicalType::Dict {
            key_bits: 32,
            value_type: Box::new(LogicalType::Utf8),
        },
    ];
    let mut wopts = StyWriteOptions::default();
    wopts.stripe_row_limit = 64; // force both batches into one stripe
    let bytes = write_sty_batches(
        &["dec_var", "str_bin_var", "dict_wide"],
        &schema,
        &[b0, b1],
        wopts,
        &InlineExecutor,
        &NeverCancel,
    )
    .expect("write mixed-type batches");

    let ra: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::new(bytes.into()));
    validate_sty(Arc::clone(&ra), &InlineExecutor, &NeverCancel).expect("validate_sty");
    let (_, decoded) =
        read_sty_batches(ra, StyReadOptions::default(), &InlineExecutor, &NeverCancel)
            .expect("read_sty_batches");

    let dec_rows = flatten_owned_rows(&decoded, 0);
    assert_eq!(
        dec_rows,
        vec![
            ScalarValue::Decimal128 {
                value: 100,
                precision: 9,
                scale: 2,
            },
            ScalarValue::Decimal128 {
                value: 250,
                precision: 9,
                scale: 2,
            },
            ScalarValue::Decimal128 {
                value: 12_345,
                precision: 9,
                scale: 4,
            },
            ScalarValue::Decimal128 {
                value: 50_000,
                precision: 9,
                scale: 4,
            },
        ]
    );

    let sb_rows = flatten_owned_rows(&decoded, 1);
    assert_eq!(
        sb_rows,
        vec![
            ScalarValue::Utf8("hello-utf8-value".into()),
            ScalarValue::Utf8("world-utf8-value".into()),
            ScalarValue::Binary(b"\xFF\xFE\x80\x81-raw-binary-0".to_vec()),
            ScalarValue::Binary(b"\x00\x01\xFF\xFE-raw-binary-1".to_vec()),
        ]
    );

    let dict_rows = flatten_owned_rows(&decoded, 2);
    assert_eq!(
        dict_rows,
        vec![
            ScalarValue::Utf8("alpha-shared-dict".into()),
            ScalarValue::Utf8("beta-shared-dict".into()),
            ScalarValue::Utf8("beta-shared-dict".into()),
            ScalarValue::Utf8("alpha-shared-dict".into()),
        ]
    );
}

#[test]
fn p1_2_dictionary_zonemap_nan_count_and_null_dict_slot() {
    // 1. Dictionary<Float64> with 5 repeated NaN rows + 1 outer null + 2 finite rows.
    let f64_vals = Arc::new(ColumnVector::new(
        LogicalType::Float64,
        ColumnData::FlatF64(vec![1.5, f64::NAN, 4.25]),
    ));
    let mut outer_val = ValidityBitmap::all_valid(8);
    outer_val.set_null(3);
    let col_f64_dict = ColumnVector::with_validity(
        LogicalType::Dict {
            key_bits: 16,
            value_type: Box::new(LogicalType::Float64),
        },
        ColumnData::Dictionary {
            keys: DictKeys::U16(vec![0, 1, 1, 1, 1, 2, 1, 1]),
            values: f64_vals,
        },
        Some(outer_val),
    );

    // 2. Small Dictionary<StringView> (vlen <= 4096) with a NULL slot inside `values`.
    let small_str_vals = Arc::new(make_string_col(
        LogicalType::Utf8,
        &[None, Some(b"mango"), Some(b"zebra")],
    ));
    let col_small_str_dict = ColumnVector::new(
        LogicalType::Dict {
            key_bits: 16,
            value_type: Box::new(LogicalType::Utf8),
        },
        ColumnData::Dictionary {
            keys: DictKeys::U16(vec![1, 0, 2, 1, 0, 2, 1, 2]),
            values: small_str_vals,
        },
    );

    // 3. Large Dictionary<StringView> (vlen > 4096) with a NULL slot inside `values`.
    let mut big_items: Vec<Option<String>> = vec![None];
    big_items.extend((0..4105).map(|i| Some(format!("zval-{i:04}"))));
    let big_refs: Vec<Option<&[u8]>> = big_items
        .iter()
        .map(|o| o.as_deref().map(str::as_bytes))
        .collect();
    let big_str_vals = Arc::new(make_string_col(LogicalType::Utf8, &big_refs));
    let col_big_str_dict = ColumnVector::new(
        LogicalType::Dict {
            key_bits: 16,
            value_type: Box::new(LogicalType::Utf8),
        },
        ColumnData::Dictionary {
            keys: DictKeys::U16(vec![10, 0, 200, 0, 50, 0, 4100, 10]),
            values: big_str_vals,
        },
    );

    let batch = dense_batch(
        vec![col_f64_dict, col_small_str_dict, col_big_str_dict],
        8,
        0,
    );
    let schema: Vec<LogicalType> = batch
        .columns
        .iter()
        .map(|c| c.logical_type.clone())
        .collect();
    let bytes = write_sty_batches(
        &["f64_d", "small_s", "big_s"],
        &schema,
        &[batch],
        StyWriteOptions::default(),
        &InlineExecutor,
        &NeverCancel,
    )
    .expect("write dict stats");

    let reader = StyReader::open(
        Arc::new(OwnedReadAt::new(bytes.into())),
        &StyReadOptions::default(),
    )
    .expect("open");
    let meta = reader.meta();

    for stats in [
        meta.column_pruning_stats(0).unwrap(),
        meta.chunk_pruning_stats(0, 0).unwrap(),
    ] {
        assert_eq!(
            stats.nan_count,
            Some(5),
            "Dictionary<Float64> MUST count every NaN row, not deduplicate to 1"
        );
        assert_eq!(stats.column.null_count, Some(1));
        assert_eq!(stats.column.min, Some(ScalarValue::Float64(1.5)));
        assert_eq!(stats.column.max, Some(ScalarValue::Float64(4.25)));
    }

    for stats in [
        meta.column_pruning_stats(1).unwrap(),
        meta.chunk_pruning_stats(0, 1).unwrap(),
    ] {
        assert_eq!(
            stats.column.min,
            Some(ScalarValue::Utf8("mango".into())),
            "null slot in small Dictionary<StringView> MUST NOT inject empty string into min"
        );
        assert_eq!(stats.column.max, Some(ScalarValue::Utf8("zebra".into())));
    }

    for stats in [
        meta.column_pruning_stats(2).unwrap(),
        meta.chunk_pruning_stats(0, 2).unwrap(),
    ] {
        assert_eq!(
            stats.column.min,
            Some(ScalarValue::Utf8("zval-0009".into())),
            "null slot in large Dictionary<StringView> MUST NOT inject empty string into min"
        );
        assert_eq!(
            stats.column.max,
            Some(ScalarValue::Utf8("zval-4099".into()))
        );
    }
}

#[test]
fn p1_3_sparse_filtered_stringview_bounded_memory_and_roundtrip() {
    // 1. Mix one initial dense Owned batch (pins buf 0) with 120 sparsely-filtered batches where
    //    each batch's Owned backing buffer is 256 KiB (~30 MiB raw) but only 2 ~24-byte strings
    //    survive selection (must compact into `str_bufs` instead of pinning 30 MiB into `db`).
    let mut batches: Vec<VectorBatch<'static>> = Vec::with_capacity(121);
    let mut expected: Vec<String> = Vec::new();

    // Dense batch 0 (uses Owned fast path -> db.len() == 1).
    let mut d_backing = Vec::new();
    let mut d_views = Vec::with_capacity(64);
    for i in 0..64usize {
        let s = format!("dense-initial-row-{i:04}-payload");
        let off = d_backing.len() as u32;
        d_backing.extend_from_slice(s.as_bytes());
        d_views.push(StringView::new_outline(s.as_bytes(), 0, off));
        expected.push(s);
    }
    batches.push(dense_batch(
        vec![ColumnVector::new(
            LogicalType::Utf8,
            ColumnData::StringView {
                views: d_views,
                buffers: BufferBackingList::One(BufferBacking::from_vec(d_backing)),
            },
        )],
        64,
        0,
    ));

    // 120 sparse filtered batches: 256 KiB Owned buffer each, only 2 surviving rows per batch.
    for bi in 0..120usize {
        let mut backing = vec![b'X'; 256 * 1024];
        let s0 = format!("sparse-b{bi:03}-row-a-outline-str");
        let s1 = format!("sparse-b{bi:03}-row-b-outline-str");
        let off0 = 128usize;
        let off1 = 200_000usize;
        backing[off0..off0 + s0.len()].copy_from_slice(s0.as_bytes());
        backing[off1..off1 + s1.len()].copy_from_slice(s1.as_bytes());
        let mut views = vec![StringView::new_outline(&backing[0..20], 0, 0); 1024];
        views[7] = StringView::new_outline(s0.as_bytes(), 0, off0 as u32);
        views[999] = StringView::new_outline(s1.as_bytes(), 0, off1 as u32);
        expected.push(s0);
        expected.push(s1);
        batches.push(VectorBatch {
            columns: vec![ColumnVector::new(
                LogicalType::Utf8,
                ColumnData::StringView {
                    views,
                    buffers: BufferBackingList::One(BufferBacking::from_vec(backing)),
                },
            )],
            sel: Some(vec![7, 999]),
            raw_len: 1024,
            batch_seq: (bi + 1) as u64,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        });
    }

    let mut wopts = StyWriteOptions::default();
    wopts.stripe_byte_limit = 256 * 1024; // 256 KiB cap vs 30 MiB of raw sparse backing buffers
    wopts.stripe_row_limit = 10_000;
    let bytes = write_sty_batches(
        &["s"],
        &[LogicalType::Utf8],
        &batches,
        wopts,
        &InlineExecutor,
        &NeverCancel,
    )
    .expect("write sparse filtered stringviews");

    let ra: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::new(bytes.into()));
    let meta = validate_sty(Arc::clone(&ra), &InlineExecutor, &NeverCancel).expect("validate_sty");
    assert_eq!(
        meta.stripe_count(),
        1,
        "sparse filtered StringViews must compact dead buffer bytes into str_bufs instead of pinning 30 MiB"
    );
    let (_, decoded) =
        read_sty_batches(ra, StyReadOptions::default(), &InlineExecutor, &NeverCancel)
            .expect("read back");
    let got: Vec<String> = flatten_owned_rows(&decoded, 0)
        .into_iter()
        .map(|v| match v {
            ScalarValue::Utf8(s) => s,
            other => panic!("expected Utf8, got {other:?}"),
        })
        .collect();
    assert_eq!(got, expected);

    // 2. Also verify > 64 distinct dense Owned buffers trigger the `db.len() >= 64` compaction
    //    cutoff without O(B^2) growth and round-trip every row bit-exact.
    let mut many_batches = Vec::with_capacity(96);
    let mut many_expected = Vec::new();
    for bi in 0..96usize {
        let mut backing = Vec::new();
        let mut views = Vec::with_capacity(4);
        for r in 0..4usize {
            let s = format!("many-owned-buf-{bi:03}-row-{r}");
            let off = backing.len() as u32;
            backing.extend_from_slice(s.as_bytes());
            views.push(StringView::new_outline(s.as_bytes(), 0, off));
            many_expected.push(s);
        }
        many_batches.push(dense_batch(
            vec![ColumnVector::new(
                LogicalType::Utf8,
                ColumnData::StringView {
                    views,
                    buffers: BufferBackingList::One(BufferBacking::from_vec(backing)),
                },
            )],
            4,
            bi as u64,
        ));
    }
    let bytes2 = write_sty_batches(
        &["s"],
        &[LogicalType::Utf8],
        &many_batches,
        StyWriteOptions::default(),
        &InlineExecutor,
        &NeverCancel,
    )
    .expect("write >64 distinct owned buffers");
    let ra2: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::new(bytes2.into()));
    validate_sty(Arc::clone(&ra2), &InlineExecutor, &NeverCancel).expect("validate_sty 2");
    let (_, decoded2) = read_sty_batches(
        ra2,
        StyReadOptions::default(),
        &InlineExecutor,
        &NeverCancel,
    )
    .expect("read back 2");
    let got2: Vec<String> = flatten_owned_rows(&decoded2, 0)
        .into_iter()
        .map(|v| match v {
            ScalarValue::Utf8(s) => s,
            other => panic!("expected Utf8, got {other:?}"),
        })
        .collect();
    assert_eq!(got2, many_expected);
}
