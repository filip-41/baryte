//! Deterministic replay of all tracked `fuzz/regressions/` seeds under standard `cargo test`.
//!
//! Runs in `< 200 ms` with zero nightly or libFuzzer requirement, enforcing the same semantic
//! oracles used by the fuzz targets (JSON SIMD parity + stream round-trip, CST Law 1/2/3 +
//! `apply_batch` rollback, Parquet exact predicate parity, SQL opt==unopt parity, jq
//! hybrid==pure-VM parity, nav bounds + normalized paths, PEG memo & regex backend parity).

#![cfg(all(
    feature = "std",
    feature = "cst",
    feature = "fmt-json",
    feature = "fmt-yaml",
    feature = "fmt-xml",
    feature = "fmt-parquet",
    feature = "engine-vec",
    feature = "engine-nav",
    feature = "engine-peg",
    feature = "lang-nav",
    feature = "lang-sql",
    feature = "lang-peg",
    feature = "lang-jq",
    feature = "lang-sq",
    feature = "ops-query"
))]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use stury::engine::auto::{
    CompiledRegex, PegEngine, PegError, PegLimits, PegScratch, RegexOptions,
};
use stury::engine::nav::{NavOptions, NavValue, eval_plan, is_vns};
use stury::engine::opt::OptimizerConfig;
use stury::engine::vm::{
    JqRunConfig, JqRuntimeHooks, ValueHandle, VmStore, eval_jq_program, handle_to_scalar,
};
use stury::formats::json::cst::{JsonDialect, parse_json_cst, project_json_tape};
use stury::formats::json::{
    self, Framing, ParseOptions, StreamOptions, build_with_tier, validate_stream_with_tier,
    validate_with_tier,
};
use stury::formats::parquet::{ParquetReadOptions, ParquetSource, read_parquet_batches};
use stury::formats::xml::cst::{parse_xml_cst, project_xml_tape};
use stury::formats::yaml::cst::{parse_yaml_cst, project_yaml_tape};
use stury::host::{InlineExecutor, NeverCancel, NoopClock, OwnedReadAt};
use stury::kern::IsaTier;
use stury::lang::jq::{JqCompileOptions, compile_jq_with_options};
use stury::lang::sq::SqCompileOptions;
use stury::lang::sql::{SqlOptions, TableSchema};
use stury::lang::{css, jsonpath, peg, xpath};
use stury::model::columnar::{
    BATCH_SIZE, CmpOp, LogicalType, PredicateOp, ScalarValue, ScanPredicate, TimeUnit,
    VARIANT_EMPTY_METADATA, VectorBatch, eval_column_predicate, variant_enc,
};
use stury::model::cst::{FormatId, SourceBuf, apply_edits};
use stury::ops::edit::{BatchEditOp, EditOptions, EditSession, EditStep, ValueSpec};
use stury::ops::query::{
    BatchTableSource, FusedFromStream, JsonStreamConfig, QueryEngine, QueryOptions, SqRunOptions,
    stream_json_zero_dom,
};

fn seed_files(subdir: &str) -> Vec<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("fuzz")
        .join("regressions")
        .join(subdir);
    let mut paths: Vec<PathBuf> = fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", dir.display()))
        .map(|entry| entry.unwrap().path())
        .filter(|p| p.is_file())
        .collect();
    paths.sort();
    assert!(
        !paths.is_empty(),
        "expected tracked seeds in {}",
        dir.display()
    );
    paths
}

fn canonical_scalar(v: &ScalarValue) -> String {
    match v {
        ScalarValue::Null | ScalarValue::Absent => String::from("null"),
        ScalarValue::Bool(b) => b.to_string(),
        ScalarValue::Int32(x) => x.to_string(),
        ScalarValue::Int64(x) => x.to_string(),
        ScalarValue::UInt64(x) => x.to_string(),
        ScalarValue::Int128(x) => x.to_string(),
        ScalarValue::Float64(f) if f.is_nan() => String::from("NaN"),
        ScalarValue::Float64(f) if *f == 0.0 => String::from("0"),
        ScalarValue::Float64(f) if f.fract() == 0.0 && f.abs() < 9_007_199_254_740_992.0 => {
            format!("{}", *f as i64)
        }
        ScalarValue::Float64(f) => format!("{f:?}"),
        ScalarValue::Utf8(s) => format!("{s:?}"),
        ScalarValue::List(items) => {
            let parts: Vec<String> = items.iter().map(canonical_scalar).collect();
            format!("[{}]", parts.join(","))
        }
        ScalarValue::Struct(fields) => {
            let mut map = std::collections::BTreeMap::new();
            for (k, val) in fields {
                map.insert(k.as_ref(), canonical_scalar(val));
            }
            let parts: Vec<String> = map.into_iter().map(|(k, v)| format!("{k:?}:{v}")).collect();
            format!("{{{}}}", parts.join(","))
        }
        other => format!("{other:?}"),
    }
}

#[test]
fn replay_json_regressions() {
    let tiers: Vec<IsaTier> = IsaTier::ALL
        .into_iter()
        .filter(|t| t.is_supported())
        .collect();
    let opts = ParseOptions::default();
    let exec = InlineExecutor;

    for path in seed_files("json") {
        let bytes = fs::read(&path).unwrap();
        let is_ndjson = path.extension().is_some_and(|e| e == "ndjson");
        if is_ndjson {
            let port = validate_stream_with_tier(
                &bytes,
                Framing::Ndjson,
                StreamOptions::default(),
                IsaTier::Portable,
                &exec,
                &NeverCancel,
            );
            for &tier in &tiers {
                let got = validate_stream_with_tier(
                    &bytes,
                    Framing::Ndjson,
                    StreamOptions::default(),
                    tier,
                    &exec,
                    &NeverCancel,
                );
                assert_eq!(got.is_ok(), port.is_ok(), "{}: {tier:?}", path.display());
                if let (Ok(g), Ok(p)) = (got, &port) {
                    assert_eq!(g.emitted, p.emitted, "{}: {tier:?}", path.display());
                }
            }
            continue;
        }

        let v_port = validate_with_tier(&bytes, IsaTier::Portable, opts).is_ok();
        let b_port = build_with_tier(&bytes, IsaTier::Portable, opts).ok();
        for &tier in &tiers {
            assert_eq!(
                validate_with_tier(&bytes, tier, opts).is_ok(),
                v_port,
                "{}: {tier:?}",
                path.display()
            );
            let b = build_with_tier(&bytes, tier, opts).ok();
            assert_eq!(b.is_some(), b_port.is_some());
            if let (Some(t1), Some(t2)) = (b, &b_port) {
                assert_eq!(t1.nodes(), t2.nodes());
            }
        }

        // Verify `--stream` -> `FusedFromStream` round-trip on valid JSON seeds.
        let mut store = VmStore::new(&bytes);
        if let Ok(in_h) = QueryEngine::parse_json_strict_to_handle(&bytes, &mut store) {
            let expected = handle_to_scalar(in_h, &store);
            let scfg = JsonStreamConfig {
                stream_errors: false,
                max_depth: 64,
                max_nodes: 2048,
            };
            let mut recon = FusedFromStream::new(0, scfg.max_depth, scfg.max_nodes);
            let mut docs = Vec::new();
            stream_json_zero_dom(&bytes, scfg, |ev| {
                if let Some(v) = recon.push_event(&ev).unwrap() {
                    docs.push(v);
                }
                true
            })
            .unwrap();
            assert_eq!(docs.len(), 1, "{}", path.display());
            assert_eq!(
                canonical_scalar(&docs[0]),
                canonical_scalar(&expected),
                "stream round-trip mismatch on {}",
                path.display()
            );
        }
    }
}

#[test]
fn replay_cst_regressions() {
    for path in seed_files("cst") {
        let bytes = fs::read(&path).unwrap();
        let fmt = match path.extension().and_then(|e| e.to_str()) {
            Some("jsonc") => FormatId::Jsonc,
            Some("json5") => FormatId::Json5,
            Some("yaml") => FormatId::Yaml,
            Some("xml") => FormatId::Xml,
            _ => FormatId::Json,
        };

        let buf = SourceBuf::from_utf8(bytes.clone()).unwrap();
        let tree = match fmt {
            FormatId::Json => parse_json_cst(buf, JsonDialect::Json),
            FormatId::Jsonc => parse_json_cst(buf, JsonDialect::Jsonc),
            FormatId::Json5 => parse_json_cst(buf, JsonDialect::Json5),
            FormatId::Yaml => parse_yaml_cst(buf),
            FormatId::Xml => parse_xml_cst(buf),
            _ => unreachable!(),
        }
        .unwrap_or_else(|e| panic!("failed parsing {}: {e:?}", path.display()));
        assert_eq!(tree.render(), bytes, "Law 1: {}", path.display());
        assert!(tree.is_clean());

        // Law 2: Tape/provenance projection.
        match fmt {
            FormatId::Json | FormatId::Jsonc | FormatId::Json5 => {
                let (t, _, p) = project_json_tape(&tree).unwrap();
                assert_eq!(t.nodes().len(), p.len());
            }
            FormatId::Yaml => {
                let (t, _, p) = project_yaml_tape(&tree).unwrap();
                assert_eq!(t.nodes().len(), p.len());
            }
            FormatId::Xml => {
                let (t, _, p) = project_xml_tape(&tree).unwrap();
                assert_eq!(t.nodes().len(), p.len());
            }
            _ => unreachable!(),
        }

        // Law 3: `apply_batch` atomic rollback on error.
        let mut session = EditSession::parse(&bytes, fmt).unwrap();
        let pre = session.tree().render();
        let missing = [EditStep::Key("__definitely_missing_key__")];
        let rollback_ops = [BatchEditOp::Delete { path: &missing }];
        assert!(session.apply_batch(&rollback_ops).is_err());
        assert_eq!(session.tree().render(), pre, "rollback {}", path.display());
        assert!(session.tree().is_clean());

        // Valid `apply_batch` commit + minimal `TextEdit` verification on JSONC/JSON5.
        if matches!(fmt, FormatId::Jsonc | FormatId::Json5) {
            let mut s2 = EditSession::parse(&bytes, fmt).unwrap();
            let p_idx0 = [
                EditStep::Key(if fmt == FormatId::Jsonc {
                    "arr"
                } else {
                    "list"
                }),
                EditStep::Index(0),
            ];
            let p_idx2 = [
                EditStep::Key(if fmt == FormatId::Jsonc {
                    "arr"
                } else {
                    "list"
                }),
                EditStep::Index(2),
            ];
            let ops = [
                BatchEditOp::Delete { path: &p_idx0 },
                BatchEditOp::Delete { path: &p_idx2 },
                BatchEditOp::Delete { path: &p_idx0 }, // duplicate delete dedup
                BatchEditOp::Set {
                    path: &[EditStep::Key(if fmt == FormatId::Jsonc {
                        "a"
                    } else {
                        "unquoted"
                    })],
                    value: ValueSpec::Int(999),
                },
            ];
            s2.apply_batch(&ops).unwrap();
            let res = s2
                .commit(EditOptions {
                    verify: true,
                    ..EditOptions::default()
                })
                .unwrap();
            assert_eq!(apply_edits(&bytes, &res.edits), res.bytes);
        }
    }
}

#[test]
fn replay_parquet_regressions() {
    for path in seed_files("parquet") {
        let bytes = fs::read(&path).unwrap();
        let reader = Arc::new(OwnedReadAt::from_vec(bytes));
        let opts = ParquetReadOptions {
            projection: None,
            predicates: Vec::new(),
            budget: None,
            max_page_bytes: 64 * 1024,
            target_parallelism: 2,
            dynamic_filter: None,
        };
        let Ok(src) = ParquetSource::with_options(Arc::clone(&reader) as Arc<_>, opts) else {
            // Corrupt seed must fail cleanly with Err, never panic.
            continue;
        };
        let schema = src.logical_schema();
        let all_batches = read_parquet_batches(
            Arc::clone(&reader) as Arc<_>,
            None,
            Vec::new(),
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();

        // Test exact filtered vs unfiltered parity with scaled Decimal / typed predicate on col 0.
        let pred_val = match &schema[0] {
            LogicalType::Decimal { precision, scale } => ScalarValue::Decimal128 {
                value: 1500,
                precision: *precision,
                scale: *scale,
            },
            LogicalType::Int64 => ScalarValue::Int64(2),
            LogicalType::Int32 => ScalarValue::Int32(2),
            _ => ScalarValue::Null,
        };
        for cmp in [CmpOp::Eq, CmpOp::Gt, CmpOp::Le] {
            let pred = ScanPredicate {
                col: 0,
                op: PredicateOp::Cmp(cmp, pred_val.clone()),
            };
            let f_opts = ParquetReadOptions {
                projection: None,
                predicates: vec![pred.clone()],
                budget: None,
                max_page_bytes: 64 * 1024,
                target_parallelism: 2,
                dynamic_filter: None,
            };
            let f_src = ParquetSource::with_options(Arc::clone(&reader) as Arc<_>, f_opts).unwrap();
            let mut st = f_src.new_worker_state();
            let mut batch = VectorBatch::new_with_schema(&schema, BATCH_SIZE);
            let mut got = Vec::new();
            while let Some(mut m) = f_src.claim_morsel() {
                while f_src.next_batch(&mut m, &mut st, &mut batch).unwrap() {
                    for i in 0..batch.len() {
                        let phys = batch.sel.as_ref().map_or(i, |s| s[i] as usize);
                        got.push(
                            batch
                                .columns
                                .iter()
                                .map(|c| canonical_scalar(&c.slice_row_typed_scalar(phys)))
                                .collect::<Vec<_>>(),
                        );
                    }
                }
            }
            got.sort();

            let mut exp = Vec::new();
            let mut scratch = Vec::new();
            for b in &all_batches {
                eval_column_predicate(
                    &b.columns[0],
                    &pred.op,
                    b.sel.as_deref(),
                    b.raw_len,
                    &mut scratch,
                );
                for &phys in &scratch {
                    exp.push(
                        b.columns
                            .iter()
                            .map(|c| canonical_scalar(&c.slice_row_typed_scalar(phys as usize)))
                            .collect::<Vec<_>>(),
                    );
                }
            }
            exp.sort();
            assert_eq!(
                got,
                exp,
                "Parquet predicate parity failed on {} ({pred:?})",
                path.display()
            );
        }
    }
}

#[test]
fn replay_sql_regressions() {
    let mut raw_v = Vec::new();
    variant_enc::encode_i64(&mut raw_v, 10);
    let mut framed = Vec::new();
    framed.extend_from_slice(&(VARIANT_EMPTY_METADATA.len() as u32).to_le_bytes());
    framed.extend_from_slice(&VARIANT_EMPTY_METADATA);
    framed.extend_from_slice(&raw_v);

    let schema = TableSchema::from_pairs([
        ("id", LogicalType::Int64),
        ("name", LogicalType::Utf8),
        ("val", LogicalType::Float64),
        (
            "price",
            LogicalType::Decimal {
                precision: 10,
                scale: 2,
            },
        ),
        ("dt", LogicalType::Date32),
        (
            "ts",
            LogicalType::Timestamp64 {
                unit: TimeUnit::Microsecond,
                tz_id: 0,
            },
        ),
        ("flag", LogicalType::Bool),
        ("v", LogicalType::Variant),
    ]);
    let rows = vec![
        vec![
            ScalarValue::Int64(1),
            ScalarValue::Utf8("alice".into()),
            ScalarValue::Float64(1.5),
            ScalarValue::Decimal128 {
                value: 1050,
                precision: 10,
                scale: 2,
            },
            ScalarValue::Date32(20_000),
            ScalarValue::Timestamp64 {
                ticks: 1_720_051_200_000_000,
                unit: TimeUnit::Microsecond,
                tz_id: 0,
            },
            ScalarValue::Bool(true),
            ScalarValue::Variant(framed),
        ],
        vec![
            ScalarValue::Int64(2),
            ScalarValue::Utf8("bob".into()),
            ScalarValue::Float64(-2.25),
            ScalarValue::Decimal128 {
                value: 2500,
                precision: 10,
                scale: 2,
            },
            ScalarValue::Date32(20_001),
            ScalarValue::Timestamp64 {
                ticks: 1_720_137_600_000_000,
                unit: TimeUnit::Microsecond,
                tz_id: 0,
            },
            ScalarValue::Bool(false),
            ScalarValue::Null,
        ],
    ];
    let src = Arc::new(BatchTableSource::from_rows(schema, &rows).unwrap());
    let mut opt_opts = QueryOptions {
        sql: SqlOptions {
            max_depth: 24,
            ..SqlOptions::default()
        },
        ..QueryOptions::default()
    };
    let eng_opt = QueryEngine::new()
        .with_options(opt_opts.clone())
        .with_primary(Arc::clone(&src) as Arc<_>);
    opt_opts.optimizer = OptimizerConfig {
        enable_decorrelation: true,
        enable_aegraph: false,
        enable_passes: false,
        enable_join_reorder: false,
        ..OptimizerConfig::default()
    };
    let eng_unopt = QueryEngine::new().with_options(opt_opts).with_primary(src);

    for path in seed_files("sql") {
        let sql = fs::read_to_string(&path).unwrap();
        let o = eng_opt.query_sql_serial(&sql).unwrap();
        let u = eng_unopt.query_sql_serial(&sql).unwrap();
        let mut o_rows: Vec<Vec<String>> = o
            .rows()
            .iter()
            .map(|r| r.iter().map(canonical_scalar).collect())
            .collect();
        let mut u_rows: Vec<Vec<String>> = u
            .rows()
            .iter()
            .map(|r| r.iter().map(canonical_scalar).collect())
            .collect();
        o_rows.sort();
        u_rows.sort();
        assert_eq!(
            o_rows,
            u_rows,
            "SQL opt==unopt mismatch: {}",
            path.display()
        );
    }
}

#[test]
fn replay_jq_regressions() {
    let schema = TableSchema::from_pairs([("a", LogicalType::Int64), ("b", LogicalType::Utf8)]);
    let rows = vec![
        vec![ScalarValue::Int64(1), ScalarValue::Utf8("x".into())],
        vec![ScalarValue::Int64(2), ScalarValue::Utf8("y".into())],
        vec![ScalarValue::Int64(5), ScalarValue::Utf8("z".into())],
    ];
    let src = Arc::new(BatchTableSource::from_rows(schema, &rows).unwrap());
    let eng = QueryEngine::new().with_primary(src);
    let cfg = JqRunConfig::default();

    for path in seed_files("jq") {
        let filter = fs::read_to_string(&path).unwrap();
        let c_hybrid = compile_jq_with_options(
            &filter,
            &JqCompileOptions {
                enable_hybrid_split: true,
                ..JqCompileOptions::default()
            },
        )
        .unwrap();
        let c_pure = compile_jq_with_options(
            &filter,
            &JqCompileOptions {
                enable_hybrid_split: false,
                ..JqCompileOptions::default()
            },
        )
        .unwrap();

        let sample = br#"[{"k":"a","v":1},{"k":"a","v":2},{"k":"b","v":3}]"#;
        let mut store = VmStore::new(sample);
        let input = QueryEngine::parse_json_strict_to_handle(sample, &mut store)
            .unwrap_or(ValueHandle::NULL);
        let mut hooks = JqRuntimeHooks {
            json_parse: Some(QueryEngine::json_parse_hook()),
            ..JqRuntimeHooks::default()
        };
        let _ = eval_jq_program(&c_hybrid.program, input, &mut store, cfg, &mut hooks);

        if c_hybrid.hybrid.is_some() {
            let rh = eng
                .query_jq_table(&c_hybrid, cfg, &InlineExecutor, &NeverCancel, &NoopClock)
                .unwrap();
            let rp = eng
                .query_jq_table(&c_pure, cfg, &InlineExecutor, &NeverCancel, &NoopClock)
                .unwrap();
            assert_eq!(
                rh.values.iter().map(canonical_scalar).collect::<Vec<_>>(),
                rp.values.iter().map(canonical_scalar).collect::<Vec<_>>(),
                "jq hybrid vs pure mismatch on {}",
                path.display()
            );
        }
    }
}

#[test]
fn replay_nav_regressions() {
    let json_tape = json::build(br#"{"a":[1,2,{"b":"x"}]}"#).unwrap();
    let xml_buf = SourceBuf::from_utf8(
        b"<r id='1' xmlns:p='http://ex.test/p'><div class='c'><span/></div><a k='v'>hi</a></r>"
            .to_vec(),
    )
    .unwrap();
    let xml_tree = parse_xml_cst(xml_buf).unwrap();
    let (xml_tape, _, _) = project_xml_tape(&xml_tree).unwrap();

    for path in seed_files("nav") {
        let q = fs::read_to_string(&path).unwrap();
        let q = q.trim();
        for &(html_mode, quirks_mode) in
            &[(false, false), (true, false), (false, true), (true, true)]
        {
            let opts = NavOptions {
                max_steps: 20_000,
                track_normalized_paths: true,
                html_mode,
                quirks_mode,
            };
            if q.starts_with('$') {
                let plan = jsonpath::compile_with_paths(q).unwrap();
                let res = eval_plan(&json_tape, &plan, &opts).unwrap();
                if let NavValue::NodeSet(nodes) = &res.value {
                    assert_eq!(res.normalized_paths.len(), nodes.len());
                    assert!(
                        nodes
                            .iter()
                            .all(|&h| (h as usize) < json_tape.nodes().len())
                    );
                }
            } else if q.starts_with('/') {
                let plan = xpath::compile(q).unwrap();
                let res = eval_plan(&xml_tape, &plan, &opts).unwrap();
                if let NavValue::NodeSet(nodes) = &res.value {
                    assert!(
                        nodes
                            .iter()
                            .all(|&h| is_vns(h) || (h as usize) < xml_tape.nodes().len())
                    );
                }
            } else {
                let plan = css::compile(q).unwrap();
                let res = eval_plan(&xml_tape, &plan, &opts).unwrap();
                if let NavValue::NodeSet(nodes) = &res.value {
                    assert!(
                        nodes
                            .iter()
                            .all(|&h| is_vns(h) || (h as usize) < xml_tape.nodes().len())
                    );
                }
            }
        }
    }
}

#[test]
fn replay_peg_regressions() {
    let limits = PegLimits {
        max_steps: 50_000,
        max_depth: 128,
        max_captures: 4_096,
    };
    let inputs: &[&[u8]] = &[b"key=42", b"ab", b"ac", b"FooBar12", b"nomatch"];

    for path in seed_files("peg") {
        let src = fs::read_to_string(&path).unwrap();
        let src = src.trim();
        if path.extension().is_some_and(|e| e == "re") {
            let dense = CompiledRegex::compile(src, &RegexOptions::default()).unwrap();
            let hybrid = CompiledRegex::compile(
                src,
                &RegexOptions {
                    dense_dfa_limit: 0,
                    onepass_limit: 0,
                    ..RegexOptions::default()
                },
            )
            .unwrap();
            let pike = CompiledRegex::compile(
                src,
                &RegexOptions {
                    dense_dfa_limit: 0,
                    hybrid_cache_capacity: 0,
                    onepass_limit: 0,
                    ..RegexOptions::default()
                },
            )
            .unwrap();
            let (mut sd, mut sh, mut sp) = (
                dense.new_scratch(),
                hybrid.new_scratch(),
                pike.new_scratch(),
            );
            for &inp in inputs {
                assert_eq!(dense.is_match(inp, &mut sd), hybrid.is_match(inp, &mut sh));
                assert_eq!(dense.is_match(inp, &mut sd), pike.is_match(inp, &mut sp));
                assert_eq!(dense.find(inp, &mut sd), hybrid.find(inp, &mut sh));
                assert_eq!(dense.find(inp, &mut sd), pike.find(inp, &mut sp));
            }
            continue;
        }

        let prog = peg::compile(src).unwrap();
        let mut prog_nm = prog.clone();
        prog_nm.memo_count = 0;
        let eng_m = PegEngine::new(prog).unwrap();
        let eng_nm = PegEngine::new(prog_nm).unwrap();
        let (mut sc_m, mut sc_nm) = (PegScratch::new(), PegScratch::new());
        for &inp in inputs {
            let matched = eng_m.matches(inp, &mut sc_m);
            let rm = eng_m.parse_to_tape(inp, false, &limits, &mut sc_m);
            let rnm = eng_nm.parse_to_tape(inp, false, &limits, &mut sc_nm);
            match (&rm, &rnm) {
                (Ok(a), Ok(b)) => {
                    assert!(matched);
                    assert_eq!(a.tape.nodes(), b.tape.nodes());
                    assert_eq!(a.spans, b.spans);
                    assert_eq!(a.tape.nodes().len(), a.spans.len());
                }
                (Err(PegError::NoMatch(_)), Err(PegError::NoMatch(_))) => {
                    assert!(!matched);
                }
                _ => panic!("PEG memo/matches disagreement on {}", path.display()),
            }
        }
    }
}

#[test]
fn replay_sq_regressions() {
    let schema = TableSchema::from_pairs([
        ("a", LogicalType::Int64),
        ("b", LogicalType::Utf8),
        ("x", LogicalType::Float64),
        ("ok", LogicalType::Bool),
    ]);
    let rows = vec![
        vec![
            ScalarValue::Int64(1),
            ScalarValue::Utf8("alpha".into()),
            ScalarValue::Float64(1.5),
            ScalarValue::Bool(true),
        ],
        vec![
            ScalarValue::Int64(2),
            ScalarValue::Utf8("beta".into()),
            ScalarValue::Float64(-2.25),
            ScalarValue::Bool(false),
        ],
        vec![
            ScalarValue::Int64(5),
            ScalarValue::Utf8("gamma".into()),
            ScalarValue::Float64(0.0),
            ScalarValue::Bool(true),
        ],
    ];
    let src = Arc::new(BatchTableSource::from_rows(schema, &rows).unwrap());
    let eng = QueryEngine::new().with_primary(src);
    let run_opts = SqRunOptions {
        compile: SqCompileOptions {
            max_depth: 32,
            ..SqCompileOptions::default()
        },
        max_steps: 4096,
        max_call_depth: 32,
        max_mem_bytes: 256 * 1024,
        ..SqRunOptions::default()
    };
    let docs: &[(FormatId, &[u8])] = &[
        (FormatId::Json, br#"{"a":1,"b":[2,3],"s":"hello"}"#),
        (
            FormatId::Jsonc,
            b"{\n  // header\n  \"a\": 1,\n  \"b\": [2, 3],\n  \"s\": \"hello\"\n}\n",
        ),
        (FormatId::Yaml, b"# cfg\na: 1\nb:\n  - 2\n  - 3\ns: hello\n"),
        (
            FormatId::Xml,
            b"<!-- cfg --><root><a>1</a><s>hello</s></root>",
        ),
    ];

    for path in seed_files("sq") {
        let src_text = fs::read_to_string(&path).unwrap();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");

        if name == "relational_query.sq" {
            let res = eng
                .query_sq_with_options(&src_text, &run_opts)
                .unwrap_or_else(|e| panic!("relational sq seed failed ({name}): {e}"));
            assert!(
                res.used_relational_plan,
                "expected relational plan for {name}"
            );
            assert_eq!(res.values.len(), 2, "expected 2 rows for {name}");
        } else if name.contains("check") {
            let chk = eng
                .check_sq_doc(&src_text, docs[0].1, FormatId::Json, &run_opts)
                .unwrap_or_else(|e| panic!("check sq seed failed ({name}): {e}"));
            assert_eq!(chk.error_count, 0, "unexpected check error on {name}");
        } else if name.contains("update") || name.contains("edit") {
            for &(fmt, doc) in &docs[..3] {
                let res = eng
                    .update_doc_sq(
                        &src_text,
                        doc,
                        fmt,
                        EditOptions {
                            verify: true,
                            ..EditOptions::default()
                        },
                        &run_opts,
                    )
                    .unwrap_or_else(|e| panic!("update sq seed failed ({name}, {fmt:?}): {e}"));
                assert_eq!(
                    apply_edits(doc, &res.edits),
                    res.bytes,
                    "TextEdit mismatch on {name} ({fmt:?})"
                );
            }
        }

        // Also exercise all 4 formats without panicking regardless of seed kind.
        for &(fmt, doc) in docs {
            let _ = eng.query_sq_doc(&src_text, doc, fmt, &run_opts);
            let _ = eng.check_sq_doc(&src_text, doc, fmt, &run_opts);
            if let Ok(res) = eng.update_doc_sq(
                &src_text,
                doc,
                fmt,
                EditOptions {
                    verify: true,
                    ..EditOptions::default()
                },
                &run_opts,
            ) {
                assert_eq!(
                    apply_edits(doc, &res.edits),
                    res.bytes,
                    "TextEdit mismatch on {name} ({fmt:?})"
                );
            }
        }
    }
}
