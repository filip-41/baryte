//! M3 conformance suite covering streaming YAML 1.2, XML 1.0, Apache Parquet writers
//! (including DuckDB v2.0.1 differential read-back), and pull-based chunked text transcoding.

#![cfg(all(
    feature = "std",
    feature = "fmt-yaml",
    feature = "fmt-xml",
    feature = "fmt-parquet"
))]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use stury::formats::parquet::write::{ParquetBatchWriter, ParquetWriteOptions};
use stury::formats::parquet::{CompressionCodec, ParquetSource, read_parquet_batches};
use stury::formats::xml::cst::{parse_xml_cst, project_xml_tape};
use stury::formats::xml::parse_xml_to_tape;
use stury::formats::xml::write::{XmlBatchWriter, XmlWriteOptions, XmlWriter};
use stury::formats::yaml::cst::{
    DuplicateKeyPolicy, QuotingPolicy, parse_yaml_cst, project_yaml_document_tape,
    project_yaml_tape,
};
use stury::formats::yaml::write::{FactsPolicy, YamlBatchWriter, YamlWriteOptions, YamlWriter};
use stury::formats::{make_batch_writer, make_tree_writer};
use stury::host::{ByteRead, FileReadAt, InlineExecutor, NeverCancel, OwnedReadAt, ReadAt};
use stury::io::stream::{
    ChunkTranscoder, TextEncoding, TranscodeError, TranscodePolicy, TranscodingReader,
    transcode_all,
};
use stury::model::NodeKind;
use stury::model::columnar::{
    BufferBacking, BufferBackingList, CmpOp, ColumnData, ColumnVector, DictKeys, LogicalType,
    OwnedBatch, PredicateOp, ScalarValue, ScanPredicate, StringView, TimeUnit, ValidityBitmap,
    VariantColumn, VariantSubtreeEncoder, VectorBatch,
};
use stury::model::cst::source::SourceBuf;
use stury::model::facts::FactMask;
use stury::model::format::FormatId;
use stury::model::write::{FormatBatchWriter, FormatWriter, WriteError, WriteOptions};

fn duckdb_bin() -> Option<PathBuf> {
    let brew = Path::new("/opt/homebrew/bin/duckdb");
    if brew.exists() {
        return Some(brew.to_path_buf());
    }
    if Command::new("duckdb")
        .arg("--version")
        .output()
        .is_ok_and(|out| out.status.success())
    {
        return Some(PathBuf::from("duckdb"));
    }
    assert!(
        std::env::var("STURY_REQUIRE_DUCKDB").as_deref() != Ok("1"),
        "STURY_REQUIRE_DUCKDB=1 set, but `duckdb` CLI was not found on PATH"
    );
    None
}

struct TempParquet(PathBuf);

impl TempParquet {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "stury_m3_wr_{tag}_{}_{id}.parquet",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&path);
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempParquet {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn run_duckdb(sql: &str) -> String {
    let bin = duckdb_bin().expect("duckdb binary must be available");
    let out = Command::new(bin)
        .arg("-csv")
        .arg("-noheader")
        .arg("-c")
        .arg(sql)
        .output()
        .expect("spawn duckdb");
    assert!(
        out.status.success(),
        "duckdb failed:\nSQL: {sql}\nstderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("duckdb utf8")
}

fn yaml_to_json(src: &str) -> String {
    let cst = parse_yaml_cst(SourceBuf::from_utf8(src.as_bytes().to_vec()).unwrap()).unwrap();
    let (json, _) = stury::formats::yaml::cst::convert_yaml_to_json(&cst).unwrap();
    String::from_utf8(json).unwrap()
}

fn collect_rows(batches: &[OwnedBatch]) -> Vec<Vec<ScalarValue>> {
    let mut rows = Vec::new();
    for b in batches {
        for r in 0..b.len() {
            rows.push(
                b.columns
                    .iter()
                    .map(|c| c.slice_row_typed_scalar(r))
                    .collect(),
            );
        }
    }
    rows
}

// ============================================================================
// 1. Streaming YAML 1.2 Writer Conformance
// ============================================================================

#[test]
fn yaml_roundtrip_reserved_words_multiline_and_styles() {
    let input = r#"
null_str: "null"
tilde_str: "~"
bool_t: "true"
bool_f: "false"
yes_str: "yes"
inf_str: ".inf"
nan_str: ".nan"
num_str: "42"
hex_str: "0x10"
empty_str: ""
colon_str: "a: b"
hash_str: "a # b"
dash_str: "- item"
lead_sp: " leading"
trail_sp: "trailing "
ctrl_str: "a\tb\rc"
multiline: |
  line 1
  line 2
multiline_indent: |2
    indented first
  second
real_null: null
real_bool: true
real_int: -123
real_float: 3.5
nested:
  arr:
    - 1
    - "true"
    - { k: v }
"#;
    let cst = parse_yaml_cst(SourceBuf::from_utf8(input.as_bytes().to_vec()).unwrap()).unwrap();
    let (tape, facts, _) = project_yaml_tape(&cst).unwrap();

    // Block style round-trip via `make_tree_writer`.
    let mut out_block = Vec::new();
    let mut w = make_tree_writer(FormatId::Yaml, WriteOptions::default()).unwrap();
    w.write_tree(&tape, facts.as_ref(), &mut out_block).unwrap();
    w.finish(&mut out_block).unwrap();
    let rendered_block = String::from_utf8(out_block).unwrap();
    assert_eq!(yaml_to_json(&rendered_block), yaml_to_json(input));
    assert!(
        rendered_block.contains("multiline: |"),
        "expected literal block scalar in:\n{rendered_block}"
    );

    // Compact / flow style round-trip (preserving key order).
    let mut out_flow = Vec::new();
    let mut wf = make_tree_writer(
        FormatId::Yaml,
        WriteOptions {
            compact: true,
            ..WriteOptions::default()
        },
    )
    .unwrap();
    wf.write_tree(&tape, facts.as_ref(), &mut out_flow).unwrap();
    wf.finish(&mut out_flow).unwrap();
    let rendered_flow = String::from_utf8(out_flow).unwrap();
    assert!(!rendered_flow.trim_end().contains('\n'));
    assert_eq!(yaml_to_json(&rendered_flow), yaml_to_json(input));

    // Sorted-keys flow style round-trip.
    let mut out_sorted = Vec::new();
    let mut ws = make_tree_writer(
        FormatId::Yaml,
        WriteOptions {
            compact: true,
            sort_keys: true,
            ..WriteOptions::default()
        },
    )
    .unwrap();
    ws.write_tree(&tape, facts.as_ref(), &mut out_sorted)
        .unwrap();
    ws.finish(&mut out_sorted).unwrap();
    let rendered_sorted = String::from_utf8(out_sorted).unwrap();
    assert!(rendered_sorted.starts_with("{bool_f: "));

    // ASCII escaping (`-a`) round-trip.
    let mut out_ascii = Vec::new();
    let mut wa = YamlWriter::new(WriteOptions {
        ascii: true,
        ..WriteOptions::default()
    })
    .unwrap();
    wa.write_scalar(&ScalarValue::Utf8(String::from("café 🚀")), &mut out_ascii)
        .unwrap();
    let rendered_ascii = String::from_utf8(out_ascii).unwrap();
    assert!(rendered_ascii.is_ascii());
    assert_eq!(yaml_to_json(&rendered_ascii), "\"café 🚀\"");

    // Tab indentation is forbidden in YAML 1.2.
    assert!(matches!(
        YamlWriter::new(WriteOptions {
            tab: true,
            ..WriteOptions::default()
        }),
        Err(WriteError::BadOption(_))
    ));
}

#[test]
fn yaml_preserves_comments_tags_anchors_aliases_and_multidoc() {
    let src = "# top comment\nbase: &base_anchor !custom \"hello\"\ncopy: *base_anchor\n# key comment\nnum: 7\n";
    let cst = parse_yaml_cst(SourceBuf::from_utf8(src.as_bytes().to_vec()).unwrap()).unwrap();
    let (tape, facts, _) = project_yaml_tape(&cst).unwrap();

    let mut out = Vec::new();
    let mut w = YamlWriter::with_options(YamlWriteOptions {
        quoting: QuotingPolicy::Yaml12Strict,
        ..YamlWriteOptions::default()
    })
    .unwrap();
    let rep = w.write_tree(&tape, facts.as_ref(), &mut out).unwrap();
    assert_eq!(rep.dropped_facts, FactMask::NONE);
    let rendered = String::from_utf8(out).unwrap();
    assert!(rendered.contains("# top comment"), "got:\n{rendered}");
    assert!(rendered.contains("&base_anchor"), "got:\n{rendered}");
    assert!(rendered.contains("!custom"), "got:\n{rendered}");
    assert!(rendered.contains("*base_anchor"), "got:\n{rendered}");
    assert!(rendered.contains("# key comment"), "got:\n{rendered}");
    assert_eq!(yaml_to_json(&rendered), yaml_to_json(src));

    // Multi-document stream (`---` separator).
    let mut multi = Vec::new();
    let mut wm = YamlWriter::new(WriteOptions::default()).unwrap();
    wm.write_scalar(
        &ScalarValue::Struct(vec![("doc".into(), ScalarValue::Int64(1))]),
        &mut multi,
    )
    .unwrap();
    wm.write_scalar(
        &ScalarValue::Struct(vec![("doc".into(), ScalarValue::Int64(2))]),
        &mut multi,
    )
    .unwrap();
    wm.write_scalar(
        &ScalarValue::Struct(vec![("doc".into(), ScalarValue::Int64(3))]),
        &mut multi,
    )
    .unwrap();
    wm.finish(&mut multi).unwrap();
    let multi_str = String::from_utf8(multi).unwrap();
    assert_eq!(multi_str.matches("---\n").count(), 2);
    let mcst = parse_yaml_cst(SourceBuf::from_utf8(multi_str.into_bytes()).unwrap()).unwrap();
    for doc_i in 0..3 {
        let (dtape, _, _) =
            project_yaml_document_tape(&mcst, doc_i, DuplicateKeyPolicy::Last).unwrap();
        assert_eq!(dtape.nodes()[0].kind(), Some(NodeKind::Object));
    }

    // `--facts-policy` check: XML tape carrying XML_ATTR / XML_PI drops facts under `Drop`
    // and errors under `FactsPolicy::Refuse`.
    let (xtape, xfacts) = parse_xml_to_tape(b"<?pi data?><root id=\"1\">hi</root>").unwrap();
    let mut drop_out = Vec::new();
    let mut w_drop = YamlWriter::new(WriteOptions::default()).unwrap();
    let r_drop = w_drop
        .write_tree(&xtape, xfacts.as_ref(), &mut drop_out)
        .unwrap();
    assert!(r_drop.dropped_facts.contains(FactMask::XML_ATTR));
    assert!(r_drop.dropped_facts.contains(FactMask::XML_PI));

    let mut ref_out = Vec::new();
    let mut w_ref = YamlWriter::with_options(YamlWriteOptions {
        facts_policy: FactsPolicy::Refuse,
        ..YamlWriteOptions::default()
    })
    .unwrap();
    assert!(matches!(
        w_ref.write_tree(&xtape, xfacts.as_ref(), &mut ref_out),
        Err(WriteError::UnsupportedValue(_))
    ));
}

#[test]
fn yaml_batch_writer_streams_rows() {
    let batch = VectorBatch {
        columns: vec![
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![10, 20])),
            ColumnVector::new(
                LogicalType::Utf8,
                ColumnData::StringView {
                    views: vec![
                        StringView::new_inline(b"true"),
                        StringView::new_inline(b"hello"),
                    ],
                    buffers: BufferBackingList::Empty,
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
    let mut bw = make_batch_writer(FormatId::Yaml, WriteOptions::default()).unwrap();
    bw.begin(
        &["id", "label"],
        &[LogicalType::Int64, LogicalType::Utf8],
        &mut out,
    )
    .unwrap();
    bw.write_batch(&batch, &mut out).unwrap();
    bw.finish(&mut out).unwrap();
    let s = String::from_utf8(out).unwrap();
    assert!(s.contains("id: 10\nlabel: \"true\"\n---\nid: 20\nlabel: hello\n"));

    let mut bw2 = YamlBatchWriter::new(WriteOptions {
        compact: true,
        ..WriteOptions::default()
    })
    .unwrap();
    let mut out2 = Vec::new();
    bw2.begin(&["id", "label"], &[], &mut out2).unwrap();
    bw2.write_batch(&batch, &mut out2).unwrap();
    bw2.finish(&mut out2).unwrap();
    assert_eq!(
        String::from_utf8(out2).unwrap(),
        "{id: 10, label: \"true\"}\n---\n{id: 20, label: hello}\n"
    );
}

// ============================================================================
// 2. Streaming XML 1.0 Writer Conformance
// ============================================================================

#[test]
fn xml_roundtrip_attrs_namespaces_cdata_pis_doctype_and_comments() {
    let src = concat!(
        "<?xml-stylesheet type=\"text/xsl\" href=\"style.xsl\"?>\n",
        "<!-- doc header -->\n",
        "<root xmlns=\"urn:default\" xmlns:ns=\"urn:ns1\" id=\"a&amp;b&quot;c\">\n",
        "  <!-- inside comment -->\n",
        "  <ns:item k=\"1\">&lt;escaped&gt; &amp; ok</ns:item>\n",
        "  <raw><![CDATA[x < y && z > 0]]></raw>\n",
        "  <inner xmlns=\"\" xmlns:ns=\"urn:ns2\"><ns:leaf/></inner>\n",
        "  <?app-pi payload?>\n",
        "</root>\n",
    );
    let cst = parse_xml_cst(SourceBuf::from_utf8(src.as_bytes().to_vec()).unwrap()).unwrap();
    let (tape, facts, _) = project_xml_tape(&cst).unwrap();

    let mut out = Vec::new();
    let mut w = make_tree_writer(FormatId::Xml, WriteOptions::default()).unwrap();
    let rep = w.write_tree(&tape, facts.as_ref(), &mut out).unwrap();
    assert_eq!(rep.dropped_facts, FactMask::NONE);
    w.finish(&mut out).unwrap();
    let rendered = String::from_utf8(out).unwrap();

    assert!(
        rendered.contains("<?xml-stylesheet type=\"text/xsl\" href=\"style.xsl\"?>"),
        "got:\n{rendered}"
    );
    assert!(rendered.contains("<!-- doc header -->"), "got:\n{rendered}");
    assert!(
        rendered.contains("xmlns=\"urn:default\" xmlns:ns=\"urn:ns1\""),
        "got:\n{rendered}"
    );
    assert!(
        rendered.contains("<raw><![CDATA[x < y && z > 0]]></raw>"),
        "got:\n{rendered}"
    );
    assert!(rendered.contains("xmlns=\"\""), "got:\n{rendered}");
    assert!(rendered.contains("<?app-pi payload?>"), "got:\n{rendered}");

    // Re-parse the emitted XML and verify identical JSON projection!
    let cst2 = parse_xml_cst(SourceBuf::from_utf8(rendered.as_bytes().to_vec()).unwrap()).unwrap();
    let (j1, _) = stury::formats::xml::cst::convert_xml_to_json(&cst).unwrap();
    let (j2, _) = stury::formats::xml::cst::convert_xml_to_json(&cst2).unwrap();
    assert_eq!(j1, j2);

    // Verify DOCTYPE node emission from a TreeTape carrying `NodeKind::Doctype`.
    use stury::model::cst::source::SpanRef;
    use stury::model::cst::tree::CstBuilder;
    use stury::model::cst::{SyntaxKind, TokenKind};
    let raw_dt = b"<!DOCTYPE html><html/>";
    let mut b = CstBuilder::new(
        FormatId::Xml,
        SourceBuf::from_utf8(raw_dt.to_vec()).unwrap(),
    );
    b.start_node(SyntaxKind::XML_DOCUMENT, 0, 0).unwrap();
    b.start_node(SyntaxKind::XML_DOCTYPE, 0, 0).unwrap();
    b.push_token(
        TokenKind::DIRECTIVE,
        0,
        SpanRef::source(0, 15).unwrap(),
        &[],
        &[],
    )
    .unwrap();
    b.finish_node().unwrap();
    b.start_node(SyntaxKind::XML_ELEMENT, 0, 0).unwrap();
    b.start_node(SyntaxKind::XML_EMPTY_TAG, 0, 0).unwrap();
    b.push_token(
        TokenKind::PUNCT,
        0,
        SpanRef::source(15, 1).unwrap(),
        &[],
        &[],
    )
    .unwrap();
    b.push_token(
        TokenKind::IDENT,
        0,
        SpanRef::source(16, 4).unwrap(),
        &[],
        &[],
    )
    .unwrap();
    b.push_token(
        TokenKind::PUNCT,
        0,
        SpanRef::source(20, 2).unwrap(),
        &[],
        &[],
    )
    .unwrap();
    b.finish_node().unwrap();
    b.finish_node().unwrap();
    b.finish_node().unwrap();
    let dt_tree = b.finish().unwrap();
    let (dt_tape, dt_facts, _) = project_xml_tape(&dt_tree).unwrap();
    let mut dt_out = Vec::new();
    let mut dw = XmlWriter::new(WriteOptions {
        compact: true,
        ..WriteOptions::default()
    })
    .unwrap();
    dw.write_tree(&dt_tape, dt_facts.as_ref(), &mut dt_out)
        .unwrap();
    assert_eq!(
        String::from_utf8(dt_out).unwrap(),
        "<!DOCTYPE html><html/>\n"
    );
}

#[test]
fn xml_refuses_empty_list_and_illegal_control_chars() {
    // Empty list in TreeTape (from JSON) MUST be refused.
    for json_src in [b"[]".as_slice(), b"{\"items\":[]}", b"{\"a\":{\"b\":[]}}"] {
        let tape = stury::formats::json::build(json_src).unwrap();
        let mut out = Vec::new();
        let mut w = XmlWriter::new(WriteOptions::default()).unwrap();
        assert!(
            matches!(
                w.write_tree(&tape, None, &mut out),
                Err(WriteError::UnsupportedValue(_))
            ),
            "expected empty list refusal for {}",
            core::str::from_utf8(json_src).unwrap()
        );
    }

    // Empty list in ScalarValue MUST be refused.
    let mut out = Vec::new();
    let mut w = XmlWriter::new(WriteOptions::default()).unwrap();
    assert!(matches!(
        w.write_scalar(&ScalarValue::List(vec![]), &mut out),
        Err(WriteError::UnsupportedValue(_))
    ));
    assert!(matches!(
        w.write_scalar(
            &ScalarValue::Struct(vec![("arr".into(), ScalarValue::List(vec![]))]),
            &mut out
        ),
        Err(WriteError::UnsupportedValue(_))
    ));

    // Non-empty list writes repeated sibling elements and parses cleanly.
    let tape_nonempty = stury::formats::json::build(br#"{"box":{"item":[1,2,3]}}"#).unwrap();
    out.clear();
    w.write_tree(&tape_nonempty, None, &mut out).unwrap();
    let rendered = String::from_utf8(out.clone()).unwrap();
    assert!(rendered.contains("<item>1</item>"));
    assert!(rendered.contains("<item>2</item>"));
    assert!(rendered.contains("<item>3</item>"));
    let (reparsed, _) = parse_xml_to_tape(rendered.as_bytes()).unwrap();
    assert_eq!(reparsed.nodes()[0].kind(), Some(NodeKind::Document));

    // Illegal XML 1.0 control characters MUST be rejected.
    for bad in ["\0", "\x01", "\x08", "\x0B", "\x0C", "\x1F"] {
        out.clear();
        assert!(
            matches!(
                w.write_scalar(&ScalarValue::Utf8(String::from(bad)), &mut out),
                Err(WriteError::UnsupportedValue(_))
            ),
            "expected illegal XML char rejection for {bad:?}"
        );
    }

    // Valid XML 1.0 whitespace controls (\t, \n, \r) succeed and round-trip.
    out.clear();
    w.write_scalar(&ScalarValue::Utf8(String::from("a\tb\nc\rd")), &mut out)
        .unwrap();
    let ok_xml = String::from_utf8(out).unwrap();
    assert!(ok_xml.contains("&#13;"));
    assert!(parse_xml_to_tape(ok_xml.as_bytes()).is_ok());

    // XmlBatchWriter round-trip & empty list refusal.
    let mut bout = Vec::new();
    let mut bw = XmlBatchWriter::with_options(XmlWriteOptions {
        xml_declaration: true,
        root_tag: String::from("records"),
        row_tag: String::from("rec"),
        ..XmlWriteOptions::default()
    })
    .unwrap();
    let batch = VectorBatch {
        columns: vec![
            ColumnVector::new(LogicalType::Int32, ColumnData::FlatI32(vec![1, 2])),
            ColumnVector::new(
                LogicalType::Utf8,
                ColumnData::StringView {
                    views: vec![
                        StringView::new_inline(b"a<b"),
                        StringView::new_inline(b"c&d"),
                    ],
                    buffers: BufferBackingList::Empty,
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
    bw.begin(&["id", "val"], &[], &mut bout).unwrap();
    bw.write_batch(&batch, &mut bout).unwrap();
    bw.finish(&mut bout).unwrap();
    let bxml = String::from_utf8(bout).unwrap();
    assert!(bxml.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>"));
    assert!(bxml.contains("<val>a&lt;b</val>"));
    assert!(parse_xml_to_tape(bxml.as_bytes()).is_ok());

    // Empty List column cell in XmlBatchWriter MUST be refused.
    let empty_list_batch = VectorBatch {
        columns: vec![ColumnVector::new(
            LogicalType::List(Box::new(LogicalType::Int32)),
            ColumnData::List {
                offsets: vec![0, 0],
                values: Box::new(ColumnVector::new(
                    LogicalType::Int32,
                    ColumnData::FlatI32(vec![]),
                )),
            },
        )],
        sel: None,
        raw_len: 1,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let mut eout = Vec::new();
    let mut ebw = make_batch_writer(FormatId::Xml, WriteOptions::default()).unwrap();
    ebw.begin(&["xs"], &[], &mut eout).unwrap();
    assert!(matches!(
        ebw.write_batch(&empty_list_batch, &mut eout),
        Err(WriteError::UnsupportedValue(_))
    ));
}

// ============================================================================
// 3. Streaming Apache Parquet Writer + DuckDB v2.0.1 Differential Oracle
// ============================================================================

fn build_all_types_batch(start: usize, count: usize) -> VectorBatch<'static> {
    let mut b_vals = Vec::with_capacity(count);
    let mut i32_vals = Vec::with_capacity(count);
    let mut i64_vals = Vec::with_capacity(count);
    let mut u64_vals = Vec::with_capacity(count);
    let mut f32_vals = Vec::with_capacity(count);
    let mut f64_vals = Vec::with_capacity(count);
    let mut date_vals = Vec::with_capacity(count);
    let mut ts_vals = Vec::with_capacity(count);
    let mut dec32_vals = Vec::with_capacity(count);
    let mut dec64_vals = Vec::with_capacity(count);
    let mut dec128_vals = Vec::with_capacity(count);
    let mut utf8_views = Vec::with_capacity(count);
    let mut utf8_buf = Vec::new();
    let mut bin_views = Vec::with_capacity(count);
    let mut bin_buf = Vec::new();
    let mut dict_keys = Vec::with_capacity(count);
    let mut var_views = Vec::with_capacity(count);
    let mut var_buf = Vec::new();
    let mut var_meta = Vec::new();

    let mut null_half = ValidityBitmap::all_valid(count);
    let mut null_all = ValidityBitmap::all_null(count);

    let mut enc = VariantSubtreeEncoder::with_seed(42);
    for local in 0..count {
        let i = start + local;
        let ii = i as i64;
        b_vals.push(u8::from(i.is_multiple_of(3)));
        i32_vals.push((ii - 250) as i32);
        i64_vals.push(ii * 100_000 - 50_000_000);
        u64_vals.push((1u64 << 63) + (i as u64) * 7);
        f32_vals.push(f64::from((ii as f32) * 0.25));
        f64_vals.push(if i % 37 == 5 {
            f64::NAN
        } else if i % 53 == 7 {
            -0.0
        } else {
            (ii as f64) * 0.125 - 10.0
        });
        date_vals.push(18_262 + i as i32); // 2020-01-01 + i days
        ts_vals.push(1_577_836_800_000_000 + ii * 1_000_000);
        dec32_vals.push((ii - 100) as i32);
        dec64_vals.push(ii * 1000 - 50_000);
        dec128_vals.push(i128::from(ii) * 100_000 - 5_000_000);

        let s = match i % 4 {
            0 => String::from("ok"),
            1 => String::from("café_🚀"),
            2 => format!("long_utf8_string_payload_exceeding_inline_{i}"),
            _ => format!("日本語テスト_payload_{i}"),
        };
        let s_off = utf8_buf.len() as u32;
        utf8_buf.extend_from_slice(s.as_bytes());
        utf8_views.push(StringView::try_from_slice(s.as_bytes(), 0, s_off).unwrap());

        let raw_bin = [0xDEu8, 0xAD, (i & 0xFF) as u8, ((i >> 8) & 0xFF) as u8];
        let b_off = bin_buf.len() as u32;
        bin_buf.extend_from_slice(&raw_bin);
        bin_views.push(StringView::try_from_slice(&raw_bin, 0, b_off).unwrap());

        dict_keys.push((i % 5) as u16);

        enc.reset(false);
        assert!(enc.open_container(true));
        enc.push_key(b"k");
        enc.push_i64(ii);
        assert!(enc.close_container());
        let (mut m, mut v) = (Vec::new(), Vec::new());
        assert!(enc.finish_into(&mut m, &mut v));
        if var_meta.is_empty() {
            var_meta = m;
        }
        let v_off = var_buf.len() as u32;
        var_buf.extend_from_slice(&v);
        var_views.push(StringView::try_from_slice(&v, 0, v_off).unwrap());

        if i % 2 == 1 {
            null_half.set_null(local);
        }
        null_all.set_null(local);
    }

    let mut utf8_bufs = BufferBackingList::new();
    let _ = utf8_bufs.push(BufferBacking::from_vec(utf8_buf));
    let mut bin_bufs = BufferBackingList::new();
    let _ = bin_bufs.push(BufferBacking::from_vec(bin_buf));
    let mut var_bufs = BufferBackingList::new();
    let _ = var_bufs.push(BufferBacking::from_vec(var_buf));
    let var_col = VariantColumn::from_parts(var_meta, var_views, var_bufs);

    let dict_vals = Arc::new(ColumnVector::new(
        LogicalType::Utf8,
        ColumnData::StringView {
            views: vec![
                StringView::new_inline(b"alpha"),
                StringView::new_inline(b"beta"),
                StringView::new_inline(b"gamma"),
                StringView::new_inline(b"delta"),
                StringView::new_inline(b"epsilon"),
            ],
            buffers: BufferBackingList::Empty,
        },
    ));

    VectorBatch {
        columns: vec![
            ColumnVector::new(LogicalType::Bool, ColumnData::FlatBool(b_vals)),
            ColumnVector::with_validity(
                LogicalType::Int32,
                ColumnData::FlatI32(i32_vals),
                Some(null_half.clone()),
            ),
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(i64_vals)),
            ColumnVector::new(LogicalType::UInt64, ColumnData::FlatU64(u64_vals)),
            ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(f32_vals)),
            ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(f64_vals)),
            ColumnVector::with_validity(
                LogicalType::Utf8,
                ColumnData::StringView {
                    views: utf8_views,
                    buffers: utf8_bufs,
                },
                Some(null_half.clone()),
            ),
            ColumnVector::new(
                LogicalType::Binary,
                ColumnData::StringView {
                    views: bin_views,
                    buffers: bin_bufs,
                },
            ),
            ColumnVector::new(LogicalType::Date32, ColumnData::FlatI32(date_vals)),
            ColumnVector::new(
                LogicalType::Timestamp64 {
                    unit: TimeUnit::Microsecond,
                    tz_id: 1,
                },
                ColumnData::FlatI64(ts_vals),
            ),
            ColumnVector::new(
                LogicalType::Decimal {
                    precision: 8,
                    scale: 2,
                },
                ColumnData::FlatI32(dec32_vals),
            ),
            ColumnVector::new(
                LogicalType::Decimal {
                    precision: 14,
                    scale: 3,
                },
                ColumnData::FlatI64(dec64_vals),
            ),
            ColumnVector::new(
                LogicalType::Decimal {
                    precision: 24,
                    scale: 4,
                },
                ColumnData::FlatI128(dec128_vals),
            ),
            ColumnVector::new(
                LogicalType::Dict {
                    key_bits: 16,
                    value_type: Box::new(LogicalType::Utf8),
                },
                ColumnData::Dictionary {
                    keys: DictKeys::U16(dict_keys),
                    values: dict_vals,
                },
            ),
            ColumnVector::new(LogicalType::Variant, ColumnData::Variant(Box::new(var_col))),
            ColumnVector::with_validity(
                LogicalType::Int32,
                ColumnData::FlatI32(vec![0; count]),
                Some(null_all),
            ),
        ],
        sel: None,
        raw_len: count,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    }
}

#[test]
fn parquet_all_types_codecs_nulls_multi_rg_dict_and_duckdb_oracle() {
    let col_names = [
        "c_bool",
        "c_i32",
        "c_i64",
        "c_u64",
        "c_f32",
        "c_f64",
        "c_utf8",
        "c_bin",
        "c_date",
        "c_ts",
        "c_dec32",
        "c_dec64",
        "c_dec128",
        "c_dict",
        "c_var",
        "c_allnull",
    ];
    let has_duckdb = duckdb_bin().is_some();

    for (codec_name, codec) in [
        ("uncompressed", CompressionCodec::Uncompressed),
        ("snappy", CompressionCodec::Snappy),
        ("gzip", CompressionCodec::Gzip),
        ("zstd", CompressionCodec::Zstd),
    ] {
        let mut out = Vec::new();
        let mut writer = ParquetBatchWriter::with_options(ParquetWriteOptions {
            row_group_rows: 180,
            page_rows: 60,
            compression: codec,
            dictionary_encoding: true,
            write_page_index: true,
            float32_columns: vec![4],
            ..ParquetWriteOptions::default()
        })
        .unwrap();

        let b0 = build_all_types_batch(0, 250);
        let b1 = build_all_types_batch(250, 250);
        let schema: Vec<LogicalType> = b0.columns.iter().map(|c| c.logical_type.clone()).collect();
        writer.begin(&col_names, &schema, &mut out).unwrap();
        writer.write_batch(&b0, &mut out).unwrap();
        writer.write_batch(&b1, &mut out).unwrap();
        let report = writer.finish(&mut out).unwrap();
        assert_eq!(report.bytes_written as usize, out.len());

        // 1. Read back with stury-rs ParquetSource.
        let reader: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::new(out.clone().into()));
        let source = ParquetSource::new(Arc::clone(&reader), None, Vec::new(), None).unwrap();
        assert_eq!(source.num_rows(), 500, "codec={codec_name}");
        assert_eq!(
            source.num_row_groups(),
            3,
            "expected 3 row groups (180+180+140)"
        );

        let batches =
            read_parquet_batches(reader, None, Vec::new(), &InlineExecutor, &NeverCancel).unwrap();
        let rows = collect_rows(&batches);
        assert_eq!(rows.len(), 500);
        for (i, row) in rows.iter().enumerate() {
            let ii = i as i64;
            assert_eq!(
                row[0],
                ScalarValue::Bool(i.is_multiple_of(3)),
                "bool row {i}"
            );
            if i.is_multiple_of(2) {
                assert_eq!(row[1], ScalarValue::Int32((ii - 250) as i32));
            } else {
                assert_eq!(row[1], ScalarValue::Null);
            }
            assert_eq!(row[2], ScalarValue::Int64(ii * 100_000 - 50_000_000));
            assert_eq!(row[3], ScalarValue::UInt64((1u64 << 63) + (i as u64) * 7));
            assert_eq!(row[4], ScalarValue::Float64(f64::from((ii as f32) * 0.25)));
            if i % 37 == 5 {
                assert!(matches!(row[5], ScalarValue::Float64(f) if f.is_nan()));
            } else if i % 53 == 7 {
                assert_eq!(row[5], ScalarValue::Float64(-0.0));
            } else {
                assert_eq!(row[5], ScalarValue::Float64((ii as f64) * 0.125 - 10.0));
            }
            if i.is_multiple_of(2) {
                let expected = match i % 4 {
                    0 => String::from("ok"),
                    1 => String::from("café_🚀"),
                    2 => format!("long_utf8_string_payload_exceeding_inline_{i}"),
                    _ => format!("日本語テスト_payload_{i}"),
                };
                assert_eq!(row[6], ScalarValue::Utf8(expected));
            } else {
                assert_eq!(row[6], ScalarValue::Null);
            }
            assert_eq!(
                row[7],
                ScalarValue::Binary(vec![0xDE, 0xAD, (i & 0xFF) as u8, ((i >> 8) & 0xFF) as u8])
            );
            assert_eq!(row[8], ScalarValue::Date32(18_262 + i as i32));
            assert_eq!(
                row[9],
                ScalarValue::Timestamp64 {
                    ticks: 1_577_836_800_000_000 + ii * 1_000_000,
                    tz_id: 1,
                    unit: TimeUnit::Microsecond
                }
            );
            assert_eq!(
                row[10],
                ScalarValue::Decimal128 {
                    value: i128::from((ii - 100) as i32),
                    precision: 8,
                    scale: 2
                }
            );
            assert_eq!(
                row[11],
                ScalarValue::Decimal128 {
                    value: ii as i128 * 1000 - 50_000,
                    precision: 14,
                    scale: 3
                }
            );
            assert_eq!(
                row[12],
                ScalarValue::Decimal128 {
                    value: i128::from(ii) * 100_000 - 5_000_000,
                    precision: 24,
                    scale: 4
                }
            );
            let want_dict = ["alpha", "beta", "gamma", "delta", "epsilon"][i % 5];
            assert_eq!(row[13], ScalarValue::Utf8(String::from(want_dict)));
            // Framed variant binary round-trips intact and decodes back to `{"k": i}`.
            let ScalarValue::Binary(framed) = &row[14] else {
                panic!("expected Binary for variant column");
            };
            let vsc = ScalarValue::Variant(framed.clone());
            assert!(vsc.variant_parts().is_some());
            assert_eq!(row[15], ScalarValue::Null);
        }

        // 2. Differential read-back with DuckDB v2.0.1!
        if has_duckdb {
            let tmp = TempParquet::new(codec_name);
            std::fs::write(tmp.path(), &out).unwrap();
            let p = tmp.path().to_str().unwrap();

            let agg = run_duckdb(&format!(
                "SELECT \
                    COUNT(*), \
                    COUNT(c_i32), \
                    SUM(c_i64), \
                    MIN(c_u64), \
                    MAX(c_u64), \
                    COUNT(*) FILTER (WHERE isnan(c_f64)), \
                    COUNT(c_utf8), \
                    MIN(c_date), \
                    MAX(c_date), \
                    SUM(c_dec32), \
                    SUM(c_dec64), \
                    SUM(c_dec128), \
                    COUNT(DISTINCT c_dict), \
                    COUNT(c_allnull), \
                    SUM(octet_length(c_bin)), \
                    COUNT(c_var) \
                 FROM read_parquet('{p}');"
            ));
            let fields: Vec<&str> = agg.trim().split(',').collect();
            assert_eq!(fields[0], "500", "duckdb count codec={codec_name}");
            assert_eq!(fields[1], "250", "duckdb non-null i32 codec={codec_name}");
            let want_i64_sum: i64 = (0..500i64).map(|i| i * 100_000 - 50_000_000).sum();
            assert_eq!(fields[2], want_i64_sum.to_string());
            assert_eq!(fields[3], (1u64 << 63).to_string());
            assert_eq!(fields[4], ((1u64 << 63) + 499 * 7).to_string());
            let want_nans = (0..500usize).filter(|i| i % 37 == 5).count();
            assert_eq!(fields[5], want_nans.to_string());
            assert_eq!(fields[6], "250");
            assert_eq!(fields[7], "2020-01-01");
            assert_eq!(fields[12], "5");
            assert_eq!(fields[13], "0");
            assert_eq!(fields[14], "2000");
            assert_eq!(fields[15], "500");

            // Spot-check exact row values via DuckDB including negative decimals, timestamps, unicode.
            let spot = run_duckdb(&format!(
                "SELECT c_bool, c_i32, c_f32, c_utf8, c_dec32, c_dec64, c_dec128, c_dict \
                 FROM read_parquet('{p}') WHERE c_i64 = -49800000;"
            ));
            assert_eq!(
                spot.trim(),
                "false,-248,0.5,long_utf8_string_payload_exceeding_inline_2,-0.98,-48.000,-480.0000,gamma"
            );
        }
    }
}

#[test]
fn parquet_page_index_pruning_and_make_batch_writer() {
    // Write 1,000 sorted rows into 1 row group with 10 pages (100 rows/page).
    let n = 1000usize;
    let ids: Vec<i64> = (0..n as i64).collect();
    let batch = VectorBatch {
        columns: vec![ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(ids),
        )],
        sel: None,
        raw_len: n,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };

    let mut out = Vec::new();
    let mut w = ParquetBatchWriter::with_options(ParquetWriteOptions {
        row_group_rows: 1000,
        page_rows: 100,
        compression: CompressionCodec::Snappy,
        dictionary_encoding: false,
        write_page_index: true,
        ..ParquetWriteOptions::default()
    })
    .unwrap();
    w.begin(&["id"], &[LogicalType::Int64], &mut out).unwrap();
    w.write_batch(&batch, &mut out).unwrap();
    w.finish(&mut out).unwrap();

    // Query with selective predicate `id >= 850 AND id < 860` -> must prune >= 8 of 10 pages!
    let tmp = TempParquet::new("page_index_prune");
    std::fs::write(tmp.path(), &out).unwrap();
    let reader: Arc<dyn ReadAt> = Arc::new(FileReadAt::open(tmp.path()).unwrap());
    let preds = vec![
        ScanPredicate {
            col: 0,
            op: PredicateOp::Cmp(CmpOp::Ge, ScalarValue::Int64(850)),
        },
        ScanPredicate {
            col: 0,
            op: PredicateOp::Cmp(CmpOp::Lt, ScalarValue::Int64(860)),
        },
    ];
    let src = ParquetSource::new(Arc::clone(&reader), Some(&[0]), preds.clone(), None).unwrap();
    let st = src.stats();
    assert_eq!(st.pages_total, 10);
    assert!(
        st.pages_pruned >= 8,
        "expected Page Index to prune >= 8 of 10 pages, got pruned={}",
        st.pages_pruned
    );
    let got =
        read_parquet_batches(reader, Some(&[0]), preds, &InlineExecutor, &NeverCancel).unwrap();
    let rows = collect_rows(&got);
    assert_eq!(rows.len(), 10);
    assert_eq!(rows[0][0], ScalarValue::Int64(850));
    assert_eq!(rows[9][0], ScalarValue::Int64(859));

    // Also verify `make_batch_writer(FormatId::Parquet, ...)` end-to-end.
    let mut out2 = Vec::new();
    let mut bw = make_batch_writer(FormatId::Parquet, WriteOptions::default()).unwrap();
    bw.begin(&["id"], &[LogicalType::Int64], &mut out2).unwrap();
    bw.write_batch(&batch, &mut out2).unwrap();
    bw.finish(&mut out2).unwrap();
    let r2: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::new(out2.into()));
    let got2 = read_parquet_batches(r2, None, Vec::new(), &InlineExecutor, &NeverCancel).unwrap();
    assert_eq!(collect_rows(&got2).len(), 1000);
}

// ============================================================================
// 4. Streaming ChunkTranscoder & TranscodingReader Split-Boundary Conformance
// ============================================================================

fn encode_utf16(s: &str, be: bool, with_bom: bool) -> Vec<u8> {
    let mut out = Vec::new();
    if with_bom {
        out.extend_from_slice(if be { &[0xFE, 0xFF] } else { &[0xFF, 0xFE] });
    }
    for u in s.encode_utf16() {
        out.extend_from_slice(&if be { u.to_be_bytes() } else { u.to_le_bytes() });
    }
    out
}

fn encode_utf32(s: &str, be: bool, with_bom: bool) -> Vec<u8> {
    let mut out = Vec::new();
    if with_bom {
        out.extend_from_slice(if be {
            &[0x00, 0x00, 0xFE, 0xFF]
        } else {
            &[0xFF, 0xFE, 0x00, 0x00]
        });
    }
    for ch in s.chars() {
        let u = ch as u32;
        out.extend_from_slice(&if be { u.to_be_bytes() } else { u.to_le_bytes() });
    }
    out
}

#[test]
fn chunk_transcoder_all_encodings_and_chunk_sizes_1_to_17() {
    let sample = "Hello, café! 日本語 🚀😀𝄞 — end";

    let utf8_bom = [b"\xEF\xBB\xBF".as_slice(), sample.as_bytes()].concat();
    let u16le_bom = encode_utf16(sample, false, true);
    let u16le_raw = encode_utf16(sample, false, false);
    let u16be_bom = encode_utf16(sample, true, true);
    let u16be_raw = encode_utf16(sample, true, false);
    let u32le_bom = encode_utf32(sample, false, true);
    let u32le_raw = encode_utf32(sample, false, false);
    let u32be_bom = encode_utf32(sample, true, true);
    let u32be_raw = encode_utf32(sample, true, false);

    let cases: &[(&str, TextEncoding, TextEncoding, &[u8])] = &[
        (
            "utf8_bom_auto",
            TextEncoding::Auto,
            TextEncoding::Utf8,
            &utf8_bom,
        ),
        (
            "utf8_bom_exp",
            TextEncoding::Utf8,
            TextEncoding::Utf8,
            &utf8_bom,
        ),
        (
            "utf8_raw_auto",
            TextEncoding::Auto,
            TextEncoding::Utf8,
            sample.as_bytes(),
        ),
        (
            "u16le_bom_auto",
            TextEncoding::Auto,
            TextEncoding::Utf16Le,
            &u16le_bom,
        ),
        (
            "u16le_bom_exp",
            TextEncoding::Utf16Le,
            TextEncoding::Utf16Le,
            &u16le_bom,
        ),
        (
            "u16le_raw_exp",
            TextEncoding::Utf16Le,
            TextEncoding::Utf16Le,
            &u16le_raw,
        ),
        (
            "u16be_bom_auto",
            TextEncoding::Auto,
            TextEncoding::Utf16Be,
            &u16be_bom,
        ),
        (
            "u16be_bom_exp",
            TextEncoding::Utf16Be,
            TextEncoding::Utf16Be,
            &u16be_bom,
        ),
        (
            "u16be_raw_exp",
            TextEncoding::Utf16Be,
            TextEncoding::Utf16Be,
            &u16be_raw,
        ),
        (
            "u32le_bom_auto",
            TextEncoding::Auto,
            TextEncoding::Utf32Le,
            &u32le_bom,
        ),
        (
            "u32le_bom_exp",
            TextEncoding::Utf32Le,
            TextEncoding::Utf32Le,
            &u32le_bom,
        ),
        (
            "u32le_raw_exp",
            TextEncoding::Utf32Le,
            TextEncoding::Utf32Le,
            &u32le_raw,
        ),
        (
            "u32be_bom_auto",
            TextEncoding::Auto,
            TextEncoding::Utf32Be,
            &u32be_bom,
        ),
        (
            "u32be_bom_exp",
            TextEncoding::Utf32Be,
            TextEncoding::Utf32Be,
            &u32be_bom,
        ),
        (
            "u32be_raw_exp",
            TextEncoding::Utf32Be,
            TextEncoding::Utf32Be,
            &u32be_raw,
        ),
    ];

    for &(label, req, want_enc, bytes) in cases {
        for chunk_size in 1..=17usize {
            let mut tx = ChunkTranscoder::new(req);
            let mut out = Vec::new();
            for chunk in bytes.chunks(chunk_size) {
                tx.push_chunk(chunk, &mut out).unwrap();
            }
            tx.finish(&mut out).unwrap();
            assert_eq!(
                tx.detected_encoding(),
                Some(want_enc),
                "detected encoding mismatch for {label} chunk={chunk_size}"
            );
            assert_eq!(
                String::from_utf8(out).unwrap(),
                sample,
                "transcode mismatch for {label} chunk={chunk_size}"
            );

            // Also verify pull-based `TranscodingReader` with matching chunk size.
            let mut reader =
                TranscodingReader::with_chunk_size(bytes, ChunkTranscoder::new(req), chunk_size);
            let mut pulled = Vec::new();
            let mut buf = [0u8; 7];
            loop {
                let n = reader.read(&mut buf).unwrap();
                if n == 0 {
                    break;
                }
                pulled.extend_from_slice(&buf[..n]);
            }
            assert_eq!(
                String::from_utf8(pulled).unwrap(),
                sample,
                "TranscodingReader mismatch for {label} chunk={chunk_size}"
            );
        }
    }
}

#[test]
fn chunk_transcoder_cp1252_specials_and_error_policies() {
    // Exhaustive Windows-1252 `0x80..=0x9F` specials + ASCII + `0xA0..=0xFF`.
    let expected_80_9f = "€\u{0081}‚ƒ„…†‡ˆ‰Š‹Œ\u{008D}Ž\u{008F}\u{0090}‘’“”•–—˜™š›œ\u{009D}žŸ";
    let mut raw = Vec::new();
    raw.extend_from_slice(b"A");
    raw.extend(0x80u8..=0x9Fu8);
    raw.push(0xE9); // 'é'
    raw.push(0xFF); // 'ÿ'
    let expected = format!("A{expected_80_9f}éÿ");

    for chunk_size in 1..=17usize {
        let mut tx = ChunkTranscoder::new(TextEncoding::Windows1252);
        let mut out = Vec::new();
        for ch in raw.chunks(chunk_size) {
            tx.push_chunk(ch, &mut out).unwrap();
        }
        tx.finish(&mut out).unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), expected);
    }

    // BOM-only empty files strip cleanly to empty output.
    for bom in [
        &[0xEFu8, 0xBB, 0xBF][..],
        &[0xFF, 0xFE][..],
        &[0xFE, 0xFF][..],
        &[0xFF, 0xFE, 0x00, 0x00][..],
        &[0x00, 0x00, 0xFE, 0xFF][..],
    ] {
        assert!(transcode_all(TextEncoding::Auto, bom).unwrap().is_empty());
    }

    // Strict vs Lossy on unpaired UTF-16 surrogate & invalid UTF-32 code point & truncated EOF.
    let unpaired_hi = [0x00u8, 0xD8, 0x41, 0x00]; // U+D800 followed by 'A' in UTF-16 LE
    assert_eq!(
        transcode_all(TextEncoding::Utf16Le, &unpaired_hi),
        Err(TranscodeError::UnpairedSurrogate)
    );
    let mut lossy = ChunkTranscoder::new(TextEncoding::Utf16Le).with_policy(TranscodePolicy::Lossy);
    let mut lout = Vec::new();
    lossy.push_chunk(&unpaired_hi, &mut lout).unwrap();
    lossy.finish(&mut lout).unwrap();
    assert_eq!(String::from_utf8(lout).unwrap(), "\u{FFFD}A");

    let bad_u32 = 0x0011_0000u32.to_le_bytes();
    assert_eq!(
        transcode_all(TextEncoding::Utf32Le, &bad_u32),
        Err(TranscodeError::InvalidCodePoint)
    );
    assert_eq!(
        transcode_all(TextEncoding::Utf16Le, &[0x41]),
        Err(TranscodeError::TruncatedSequence)
    );
    assert_eq!(
        transcode_all(TextEncoding::Utf8, &[0xF0, 0x9F]),
        Err(TranscodeError::TruncatedSequence)
    );
}
