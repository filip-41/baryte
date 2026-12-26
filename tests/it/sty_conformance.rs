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
    let pure_reader = StyReader::open(
        Arc::new(OwnedReadAt::new(pure_bytes.into())),
        &StyReadOptions::default(),
    )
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
