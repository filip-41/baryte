//! Deterministic replay of all tracked `fuzz/regressions/` seeds under standard `cargo test`.
//!
//! Runs in `< 200 ms` with zero nightly or libFuzzer requirement, enforcing the same semantic
//! oracles used by the fuzz targets (JSON SIMD parity + stream round-trip, CST Law 1/2/3 +
//! `apply_batch` rollback, Parquet exact predicate parity, SQL opt==unopt parity, jq
//! hybrid==pure-VM parity, nav bounds + normalized paths, PEG memo & regex backend parity).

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
fn replay_json_corpus() {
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
fn replay_cst_corpus() {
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
fn replay_parquet_corpus() {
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
fn replay_sql_corpus() {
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
fn replay_jq_corpus() {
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
fn replay_nav_corpus() {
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
fn replay_peg_corpus() {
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
fn replay_sq_corpus() {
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

/// Loads up to `max_files` compact seed files (`<= 64 KiB` each) from `fuzz/corpus/<subdir>`
/// when present on disk; returns an empty vector cleanly if the untracked fuzz corpus directory
/// does not exist or is empty.
fn optional_fuzz_corpus_seeds(subdir: &str, max_files: usize) -> Vec<(String, Vec<u8>)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("fuzz")
        .join("corpus")
        .join(subdir);
    let Ok(entries) = fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    paths.sort();
    let mut out = Vec::new();
    for p in paths.into_iter().take(max_files) {
        if let Ok(meta) = fs::metadata(&p)
            && meta.len() <= 64 * 1024
            && let Ok(bytes) = fs::read(&p)
        {
            out.push((p.display().to_string(), bytes));
        }
    }
    out
}

#[cfg(feature = "fmt-config")]
#[test]
fn replay_m3_config_and_cst_edit_corpus() {
    use stury::formats::dotenv::{
        self, DotenvOptions, DotenvWriter, parse_dotenv_cst_with_options,
        project_dotenv_tape_with_options,
    };
    use stury::formats::hcl::{
        self, HclLimits, parse_hcl_cst_with_limits, project_hcl_tape, write_hcl,
    };
    use stury::formats::ini::{
        self, IniOptions, IniWriter, parse_ini_cst_with_options, project_ini_tape_with_options,
    };
    use stury::formats::lua::{
        self, LuaOptions, LuaWriter, parse_lua_cst_with_options, project_lua_tape_with_options,
    };
    use stury::formats::properties::{
        self, PropertiesOptions, PropertiesWriter, parse_properties_cst_with_options,
        project_properties_tape_with_options,
    };
    use stury::formats::toml::{
        self, TomlLimits, TomlSpec, parse_toml_cst_with_limits, project_toml_tape, write_toml,
    };
    use stury::model::write::{FormatWriter, WriteOptions};

    // Embedded compact regression seeds for TOML, HCL, INI, Dotenv, Properties, and Lua.
    let toml_valid = b"# header\ntitle = \"stury\"\nport = 8080\n[db]\nurl = \"pg://localhost\"\ntags = [\"a\", \"b\"]\n";
    let toml_invalid = b"a = 1\na = 2\n";
    assert!(toml::validate_with_spec(toml_valid, TomlSpec::V1_0).is_ok());
    assert!(toml::validate_with_spec(toml_valid, TomlSpec::V1_1).is_ok());
    assert!(toml::validate_with_spec(toml_invalid, TomlSpec::V1_0).is_err());
    let toml_tree = parse_toml_cst_with_limits(
        SourceBuf::from_utf8(toml_valid.to_vec()).unwrap(),
        TomlSpec::V1_1,
        TomlLimits::default(),
    )
    .unwrap();
    assert_eq!(toml_tree.render(), toml_valid);
    let (toml_tape, toml_facts, _) = project_toml_tape(&toml_tree).unwrap();
    let mut toml_out = Vec::new();
    write_toml(
        &toml_tape,
        toml_facts.as_ref(),
        WriteOptions::default(),
        &mut toml_out,
    )
    .unwrap();
    assert!(toml::validate_with_spec(&toml_out, TomlSpec::V1_1).is_ok());

    let hcl_valid = b"# tf\nregion = \"us-east-1\"\nresource \"aws_s3_bucket\" \"logs\" {\n  acl    = \"private\"\n  active = true\n}\n";
    let hcl_invalid = b"resource \"broken\" { a = \n";
    assert!(hcl::validate(hcl_valid).is_ok());
    assert!(hcl::validate(hcl_invalid).is_err());
    let hcl_tree = parse_hcl_cst_with_limits(
        SourceBuf::from_utf8(hcl_valid.to_vec()).unwrap(),
        HclLimits::default(),
    )
    .unwrap();
    assert_eq!(hcl_tree.render(), hcl_valid);
    let (hcl_tape, hcl_facts, _) = project_hcl_tape(&hcl_tree).unwrap();
    let mut hcl_out = Vec::new();
    write_hcl(
        &hcl_tape,
        hcl_facts.as_ref(),
        WriteOptions::default(),
        &mut hcl_out,
    )
    .unwrap();
    assert!(hcl::validate(&hcl_out).is_ok());

    let ini_valid = b"; cfg\n[server]\nhost = 127.0.0.1\nport = 8080\n";
    let ini_opts = IniOptions::default();
    assert!(ini::validate_with_options(ini_valid, ini_opts).is_ok());
    let ini_tree =
        parse_ini_cst_with_options(SourceBuf::from_utf8(ini_valid.to_vec()).unwrap(), ini_opts)
            .unwrap();
    assert_eq!(ini_tree.render(), ini_valid);
    let (ini_tape, ini_facts, _) = project_ini_tape_with_options(&ini_tree, ini_opts).unwrap();
    let mut ini_w = IniWriter::new(WriteOptions::default()).unwrap();
    let mut ini_out = Vec::new();
    ini_w
        .write_tree(&ini_tape, ini_facts.as_ref(), &mut ini_out)
        .unwrap();
    ini_w.finish(&mut ini_out).unwrap();
    assert!(ini::validate_with_options(&ini_out, ini_opts).is_ok());

    let dotenv_valid = b"# env\nexport HOST=\"localhost\"\nPORT=5432\nEMPTY=\n";
    let dotenv_opts = DotenvOptions::default();
    assert!(dotenv::validate_with_options(dotenv_valid, dotenv_opts).is_ok());
    let dotenv_tree = parse_dotenv_cst_with_options(
        SourceBuf::from_utf8(dotenv_valid.to_vec()).unwrap(),
        dotenv_opts,
    )
    .unwrap();
    assert_eq!(dotenv_tree.render(), dotenv_valid);
    let (dotenv_tape, dotenv_facts, _) =
        project_dotenv_tape_with_options(&dotenv_tree, dotenv_opts).unwrap();
    let mut dotenv_w = DotenvWriter::new(WriteOptions::default()).unwrap();
    let mut dotenv_out = Vec::new();
    dotenv_w
        .write_tree(&dotenv_tape, dotenv_facts.as_ref(), &mut dotenv_out)
        .unwrap();
    dotenv_w.finish(&mut dotenv_out).unwrap();
    assert!(dotenv::validate_with_options(&dotenv_out, dotenv_opts).is_ok());

    let props_valid = b"! java props\napp.name = stury\napp.port: 9090\nunicode = \\u00E9\n";
    let props_opts = PropertiesOptions::default();
    assert!(properties::validate_with_options(props_valid, props_opts).is_ok());
    let props_tree = parse_properties_cst_with_options(
        SourceBuf::from_utf8(props_valid.to_vec()).unwrap(),
        props_opts,
    )
    .unwrap();
    assert_eq!(props_tree.render(), props_valid);
    let (props_tape, props_facts, _) =
        project_properties_tape_with_options(&props_tree, props_opts).unwrap();
    let mut props_w = PropertiesWriter::new(WriteOptions::default()).unwrap();
    let mut props_out = Vec::new();
    props_w
        .write_tree(&props_tape, props_facts.as_ref(), &mut props_out)
        .unwrap();
    props_w.finish(&mut props_out).unwrap();
    assert!(properties::validate_with_options(&props_out, props_opts).is_ok());

    let lua_valid =
        b"-- lua config\nreturn {\n  name = \"stury\",\n  port = 4000,\n  list = {1, 2, 3},\n}\n";
    let lua_invalid = b"return { a = ";
    let lua_opts = LuaOptions::default();
    assert!(lua::validate_with_options(lua_valid, lua_opts).is_ok());
    assert!(lua::validate_with_options(lua_invalid, lua_opts).is_err());
    let lua_tree =
        parse_lua_cst_with_options(SourceBuf::from_utf8(lua_valid.to_vec()).unwrap(), lua_opts)
            .unwrap();
    assert_eq!(lua_tree.render(), lua_valid);
    let (lua_tape, lua_facts, _) = project_lua_tape_with_options(&lua_tree, lua_opts).unwrap();
    let mut lua_w = LuaWriter::new(WriteOptions::default()).unwrap();
    let mut lua_out = Vec::new();
    lua_w
        .write_tree(&lua_tape, lua_facts.as_ref(), &mut lua_out)
        .unwrap();
    lua_w.finish(&mut lua_out).unwrap();
    assert!(lua::validate_with_options(&lua_out, lua_opts).is_ok());

    // CST EditSession commit (`verify: true` + `apply_edits` parity) & atomic rollback across all 6.
    let edit_cases: &[(FormatId, &[u8], &[EditStep<'_>])] = &[
        (FormatId::Toml, toml_valid, &[EditStep::Key("port")]),
        (FormatId::Hcl, hcl_valid, &[EditStep::Key("region")]),
        (
            FormatId::Ini,
            ini_valid,
            &[EditStep::Key("server"), EditStep::Key("port")],
        ),
        (FormatId::Dotenv, dotenv_valid, &[EditStep::Key("PORT")]),
        (
            FormatId::Properties,
            props_valid,
            &[EditStep::Key("app.port")],
        ),
        (FormatId::Lua, lua_valid, &[EditStep::Key("port")]),
    ];
    for &(fmt, raw, path) in edit_cases {
        let mut s = EditSession::parse(raw, fmt).unwrap();
        let pre = s.tree().render();
        assert_eq!(pre, raw, "CST Law 1 mismatch for {fmt:?}");
        let missing = [EditStep::Key("__missing_m3_key__")];
        assert!(
            s.apply_batch(&[BatchEditOp::Delete { path: &missing }])
                .is_err()
        );
        assert_eq!(s.tree().render(), pre, "rollback mismatch for {fmt:?}");

        s.apply_batch(&[BatchEditOp::Set {
            path,
            value: ValueSpec::Int(9999),
        }])
        .unwrap_or_else(|e| panic!("Set failed for {fmt:?}: {e:?}"));
        let commit = s
            .commit(EditOptions {
                verify: true,
                ..EditOptions::default()
            })
            .unwrap_or_else(|e| panic!("Commit failed for {fmt:?}: {e:?}"));
        assert_eq!(
            apply_edits(raw, &commit.edits),
            commit.bytes,
            "TextEdit mismatch for {fmt:?}"
        );
    }

    // Replay optional untracked `fuzz/corpus/fuzz_config_cst_edit` seeds without panicking.
    for (name, bytes) in optional_fuzz_corpus_seeds("fuzz_config_cst_edit", 64) {
        let payload = if bytes.len() > 2 { &bytes[2..] } else { &bytes };
        let _ = toml::validate_with_spec(payload, TomlSpec::V1_1);
        let _ = hcl::validate(payload);
        let _ = ini::validate_with_options(payload, ini_opts);
        let _ = dotenv::validate_with_options(payload, dotenv_opts);
        let _ = properties::validate_with_options(payload, props_opts);
        let _ = lua::validate_with_options(payload, lua_opts);
        if let Ok(src) = SourceBuf::from_utf8(payload.to_vec()) {
            if let Ok(t) =
                parse_toml_cst_with_limits(src.clone(), TomlSpec::V1_1, TomlLimits::default())
            {
                assert_eq!(t.render(), payload, "TOML corpus Law 1: {name}");
            }
            if let Ok(t) = parse_hcl_cst_with_limits(src.clone(), HclLimits::default()) {
                assert_eq!(t.render(), payload, "HCL corpus Law 1: {name}");
            }
            if let Ok(t) = parse_ini_cst_with_options(src.clone(), ini_opts) {
                assert_eq!(t.render(), payload, "INI corpus Law 1: {name}");
            }
            if let Ok(t) = parse_dotenv_cst_with_options(src.clone(), dotenv_opts) {
                assert_eq!(t.render(), payload, "Dotenv corpus Law 1: {name}");
            }
            if let Ok(t) = parse_properties_cst_with_options(src.clone(), props_opts) {
                assert_eq!(t.render(), payload, "Properties corpus Law 1: {name}");
            }
            if let Ok(t) = parse_lua_cst_with_options(src, lua_opts) {
                assert_eq!(t.render(), payload, "Lua corpus Law 1: {name}");
            }
        }
    }
}

#[cfg(feature = "fmt-html")]
#[test]
fn replay_m3_html_corpus() {
    use stury::formats::html::{
        ContentType, HtmlParseOptions, HtmlRewriter, RewriterConfig, parse_html_fragment,
        parse_html_with_options, write_html,
    };
    use stury::model::write::WriteOptions;

    let embedded: &[&[u8]] = &[
        b"<!DOCTYPE html><html><head><title>Hi</title></head><body><div id=\"x\" class=\"a\"><p>hello &amp; world</p><br><img src=\"a.png\"></div></body></html>",
        b"<!-- c --><svg><g><rect width=\"10\"/></g></svg><script>if (a < b) { x(); }</script>",
        b"<p><b><i>overlap</b></i></p><table><tr><td>cell</table>",
        b"<template><span>inside</span></template><style>a > b { color: red; }</style>",
    ];

    let mut inputs: Vec<(String, Vec<u8>)> = embedded
        .iter()
        .enumerate()
        .map(|(i, b)| (format!("embedded_html_{i}"), b.to_vec()))
        .collect();
    for (name, bytes) in optional_fuzz_corpus_seeds("fuzz_html_parse_rewrite", 64) {
        let html = if bytes.len() > 3 { &bytes[3..] } else { &bytes };
        inputs.push((name, html.to_vec()));
    }

    let parse_opts = HtmlParseOptions::default();
    let write_opts = WriteOptions::default();
    for (name, html) in &inputs {
        if let Ok(doc) = parse_html_with_options(html, &parse_opts) {
            match write_html(&doc.tape, doc.facts.as_ref(), &write_opts) {
                Ok(serialized) => {
                    assert!(
                        parse_html_with_options(&serialized, &parse_opts).is_ok(),
                        "write_html output failed re-parse on {name}"
                    );
                }
                Err(_) if !name.starts_with("embedded_html_") => {
                    // Arbitrary fuzz inputs can yield WHATWG tag names like `<d=>` that
                    // `write_html` intentionally rejects as unsafe/invalid tag names.
                }
                Err(e) => panic!("write_html failed on {name}: {e:?}"),
            }
        }
        let _ = parse_html_fragment(html, "div", &parse_opts);

        let run_rw = |chunk_size: usize| {
            let cfg = RewriterConfig {
                max_depth: 64,
                max_buffer_bytes: html.len().saturating_mul(2).saturating_add(1024),
            };
            let mut rw = HtmlRewriter::new(cfg, Vec::with_capacity(html.len()));
            rw.on_element("p, img", |el| {
                el.set_attribute("data-replayed", "1");
                el.before("[", ContentType::Text);
                Ok(())
            })
            .unwrap();
            if chunk_size == 0 {
                rw.write(html)?;
            } else {
                for ch in html.chunks(chunk_size) {
                    rw.write(ch)?;
                }
            }
            rw.end()
        };
        let whole = run_rw(0);
        assert_eq!(
            whole,
            run_rw(3),
            "HtmlRewriter chunk=3 parity failed on {name}"
        );
        if html.len() <= 512 {
            assert_eq!(
                whole,
                run_rw(1),
                "HtmlRewriter chunk=1 parity failed on {name}"
            );
        }
    }
}

#[test]
fn replay_m3_xml_yaml_writers_and_cst_edit_corpus() {
    use stury::formats::xml::write::XmlWriter;
    use stury::formats::yaml::write::YamlWriter;
    use stury::model::write::{FormatWriter, WriteOptions};

    let xml_seed = b"<?xml version=\"1.0\"?><!-- hdr --><root xmlns:p=\"http://ex.test/p\"><p:item id=\"1\">hi</p:item><![CDATA[raw]]></root>";
    let xml_tree = parse_xml_cst(SourceBuf::from_utf8(xml_seed.to_vec()).unwrap()).unwrap();
    assert_eq!(xml_tree.render(), xml_seed);
    let (xml_tape, xml_facts, _) = project_xml_tape(&xml_tree).unwrap();
    let mut xml_w = XmlWriter::new(WriteOptions::default()).unwrap();
    let mut xml_out = Vec::new();
    xml_w
        .write_tree(&xml_tape, xml_facts.as_ref(), &mut xml_out)
        .unwrap();
    xml_w.finish(&mut xml_out).unwrap();
    assert!(parse_xml_cst(SourceBuf::from_utf8(xml_out).unwrap()).is_ok());

    let mut xml_s = EditSession::parse(xml_seed, FormatId::Xml).unwrap();
    xml_s
        .apply_batch(&[BatchEditOp::Set {
            path: &[EditStep::Key("root"), EditStep::Key("p:item")],
            value: ValueSpec::String(String::from("updated")),
        }])
        .unwrap();
    let xml_commit = xml_s
        .commit(EditOptions {
            verify: true,
            ..EditOptions::default()
        })
        .unwrap();
    assert_eq!(apply_edits(xml_seed, &xml_commit.edits), xml_commit.bytes);

    let yaml_seed = b"# cfg\nbase: &b\n  k: 1\nchild:\n  <<: *b\n  name: stury\nitems: [1, 2]\n";
    let yaml_tree = parse_yaml_cst(SourceBuf::from_utf8(yaml_seed.to_vec()).unwrap()).unwrap();
    assert_eq!(yaml_tree.render(), yaml_seed);
    let (yaml_tape, yaml_facts, _) = project_yaml_tape(&yaml_tree).unwrap();
    let mut yaml_w = YamlWriter::new(WriteOptions::default()).unwrap();
    let mut yaml_out = Vec::new();
    yaml_w
        .write_tree(&yaml_tape, yaml_facts.as_ref(), &mut yaml_out)
        .unwrap();
    yaml_w.finish(&mut yaml_out).unwrap();
    assert!(parse_yaml_cst(SourceBuf::from_utf8(yaml_out).unwrap()).is_ok());

    let mut yaml_s = EditSession::parse(yaml_seed, FormatId::Yaml).unwrap();
    yaml_s
        .apply_batch(&[BatchEditOp::Set {
            path: &[EditStep::Key("child"), EditStep::Key("name")],
            value: ValueSpec::String(String::from("stury-rs")),
        }])
        .unwrap();
    let yaml_commit = yaml_s
        .commit(EditOptions {
            verify: true,
            ..EditOptions::default()
        })
        .unwrap();
    assert_eq!(
        apply_edits(yaml_seed, &yaml_commit.edits),
        yaml_commit.bytes
    );

    for (name, bytes) in optional_fuzz_corpus_seeds("cst_roundtrip_and_edit", 64) {
        if let Ok(src) = SourceBuf::from_utf8(bytes.clone()) {
            if let Ok(t) = parse_xml_cst(src.clone()) {
                assert_eq!(t.render(), bytes, "XML corpus Law 1: {name}");
            }
            if let Ok(t) = parse_yaml_cst(src) {
                assert_eq!(t.render(), bytes, "YAML corpus Law 1: {name}");
            }
        }
    }
}

#[cfg(all(feature = "fmt-binary", feature = "fmt-arrow"))]
#[test]
fn replay_m3_binary_and_arrow_corpus() {
    use stury::formats::arrow::{
        ArrowReadOptions, ArrowWriteOptions, read_arrow_file, read_arrow_stream, write_arrow_file,
        write_arrow_stream,
    };
    use stury::formats::cbor::{self, CborWriteOptions, CborWriter};
    use stury::formats::msgpack::{self, MsgPackWriteOptions, MsgPackWriter};
    use stury::host::ByteRead;
    use stury::model::columnar::{
        BufferBackingList, ColumnData, ColumnVector, StringView, ValidityBitmap,
    };
    use stury::model::write::FormatWriter;

    // 1. CBOR valid & malformed seeds.
    let cbor_seeds: &[&[u8]] = &[
        // {"a": 1, "b": [true, null, -5]}
        &[0xa2, 0x61, b'a', 0x01, 0x61, b'b', 0x83, 0xf5, 0xf6, 0x24],
        // float16(1.5) + byte string inside 2-elem array
        &[0x82, 0xf9, 0x3e, 0x00, 0x43, 0xde, 0xad, 0xbe],
        // truncated map (invalid)
        &[0xa2, 0x61, b'a'],
    ];
    for (idx, seed) in cbor_seeds.iter().enumerate() {
        let v = cbor::validate(seed);
        let p = cbor::parse(seed);
        assert_eq!(v.is_ok(), p.is_ok(), "CBOR validate/parse mismatch #{idx}");
        if let Ok(doc) = p {
            let docs = cbor::parse_stream(seed).unwrap();
            assert_eq!(docs.len(), 1);
            let mut w = CborWriter::new(CborWriteOptions {
                deterministic: true,
                legacy_length_first_keys: false,
                max_depth: 64,
            });
            let mut out1 = Vec::new();
            w.write_tree(&doc.tape, Some(&doc.facts), &mut out1)
                .unwrap();
            w.finish(&mut out1).unwrap();
            let doc2 = cbor::parse(&out1).unwrap();
            let mut w2 = CborWriter::new(CborWriteOptions {
                deterministic: true,
                legacy_length_first_keys: false,
                max_depth: 64,
            });
            let mut out2 = Vec::new();
            w2.write_tree(&doc2.tape, Some(&doc2.facts), &mut out2)
                .unwrap();
            w2.finish(&mut out2).unwrap();
            assert_eq!(out1, out2, "CBOR deterministic idempotency failed #{idx}");
        }
    }

    // 2. MsgPack valid & malformed seeds.
    let mp_seeds: &[&[u8]] = &[
        // {"k": [1, "hi", true, nil]}
        &[0x81, 0xa1, b'k', 0x94, 0x01, 0xa2, b'h', b'i', 0xc3, 0xc0],
        // bin8 [0xca, 0xfe]
        &[0xc4, 0x02, 0xca, 0xfe],
        // truncated fixmap (invalid)
        &[0x82, 0xa1, b'a'],
    ];
    for (idx, seed) in mp_seeds.iter().enumerate() {
        let v = msgpack::validate(seed);
        let p = msgpack::parse(seed);
        assert_eq!(
            v.is_ok(),
            p.is_ok(),
            "MsgPack validate/parse mismatch #{idx}"
        );
        if let Ok(doc) = p {
            let docs = msgpack::parse_stream(seed).unwrap();
            assert_eq!(docs.len(), 1);
            let mut w = MsgPackWriter::new(MsgPackWriteOptions::default());
            let mut out = Vec::new();
            w.write_tree(&doc.tape, Some(&doc.facts), &mut out).unwrap();
            w.finish(&mut out).unwrap();
            assert!(msgpack::parse(&out).is_ok());
        }
    }

    // 3. Arrow IPC File + Stream round-trip + malformed magic rejection.
    let names = ["id", "name", "score"];
    let schema = [LogicalType::Int64, LogicalType::Utf8, LogicalType::Float64];
    let id_col = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![10, 20, 30]));
    let mut name_val = ValidityBitmap::all_valid(3);
    name_val.set_null(1);
    let name_col = ColumnVector::with_validity(
        LogicalType::Utf8,
        ColumnData::StringView {
            views: vec![
                StringView::new_inline(b"alpha"),
                StringView::new_inline(b""),
                StringView::new_inline(b"gamma"),
            ],
            buffers: BufferBackingList::new(),
        },
        Some(name_val),
    );
    let score_col = ColumnVector::new(
        LogicalType::Float64,
        ColumnData::FlatF64(vec![1.5, -2.25, 0.0]),
    );
    let batch = VectorBatch {
        columns: vec![id_col, name_col, score_col],
        sel: None,
        raw_len: 3,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };

    let arrow_file = write_arrow_file(
        &names,
        &schema,
        std::slice::from_ref(&batch),
        ArrowWriteOptions::default(),
    )
    .unwrap();
    let (file_sch, file_batches) = read_arrow_file(
        Arc::new(OwnedReadAt::from_vec(arrow_file)),
        ArrowReadOptions::default(),
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(file_sch.fields.len(), 3);
    let file_rows: usize = file_batches.iter().map(|b| b.len()).sum();
    assert_eq!(file_rows, 3);

    struct SliceByteRead<'a>(&'a [u8]);
    impl ByteRead for SliceByteRead<'_> {
        fn read(&mut self, buf: &mut [u8]) -> Result<usize, stury::host::IoError> {
            let n = self.0.len().min(buf.len());
            buf[..n].copy_from_slice(&self.0[..n]);
            self.0 = &self.0[n..];
            Ok(n)
        }
    }
    let arrow_stream =
        write_arrow_stream(&names, &schema, &[batch], ArrowWriteOptions::default()).unwrap();
    let (stream_sch, stream_batches) =
        read_arrow_stream(SliceByteRead(&arrow_stream), ArrowReadOptions::default()).unwrap();
    assert_eq!(stream_sch.fields.len(), 3);
    let stream_rows: usize = stream_batches.iter().map(|b| b.len()).sum();
    assert_eq!(stream_rows, 3);

    // Malformed Arrow IPC bytes must return Err without panicking.
    let bad_arrow = b"ARROW1\0\0\xff\xff\xff\xff";
    assert!(
        read_arrow_file(
            Arc::new(OwnedReadAt::from_vec(bad_arrow.to_vec())),
            ArrowReadOptions::default(),
            &InlineExecutor,
            &NeverCancel,
        )
        .is_err()
    );
    assert!(read_arrow_stream(SliceByteRead(bad_arrow), ArrowReadOptions::default()).is_err());

    // Optional untracked fuzz corpus replay.
    for (_, bytes) in optional_fuzz_corpus_seeds("fuzz_binary_arrow", 64) {
        let payload = if bytes.len() > 2 { &bytes[2..] } else { &bytes };
        assert_eq!(
            cbor::validate(payload).is_ok(),
            cbor::parse(payload).is_ok()
        );
        assert_eq!(
            msgpack::validate(payload).is_ok(),
            msgpack::parse(payload).is_ok()
        );
        let _ = read_arrow_stream(SliceByteRead(payload), ArrowReadOptions::default());
    }
}

#[cfg(feature = "fmt-sheet")]
#[test]
fn replay_m3_sheet_xlsx_ods_xls_corpus() {
    use stury::formats::sheet::formula::{parse_formula, recalculate_workbook};
    use stury::formats::sheet::{
        CellCoord, CellData, CellEdit, CellValue, PatchOptions, SheetData, SheetFormat,
        SheetLimits, SheetReadOptions, SheetReader, SheetTarget, WorkbookData, patch_ods,
        patch_workbook, patch_xlsx, write_ods_workbook, write_xlsx_workbook,
    };

    let limits = SheetLimits::default();
    let make_wb = |fmt: SheetFormat| {
        let mut wb = WorkbookData::new(fmt);
        let mut sh = SheetData::new("Sheet1");
        sh.set(0, 0, CellData::value(CellValue::Str(String::from("item"))));
        sh.set(0, 1, CellData::value(CellValue::Str(String::from("val"))));
        sh.set(1, 0, CellData::value(CellValue::Str(String::from("a"))));
        sh.set(1, 1, CellData::value(CellValue::Int(10)));
        sh.set(2, 0, CellData::value(CellValue::Str(String::from("b"))));
        sh.set(2, 1, CellData::value(CellValue::Int(25)));
        sh.set(
            3,
            1,
            CellData::formula(String::from("SUM(B2:B3)"), CellValue::Float(35.0)),
        );
        wb.sheets.push(sh);
        wb
    };

    let edits = [CellEdit::SetValue {
        sheet: SheetTarget::Index(0),
        coord: CellCoord::new(1, 1),
        value: CellValue::Int(15),
    }];
    let patch_opts = PatchOptions {
        recalculate: true,
        limits,
    };

    // XLSX round-trip + formula recalc + surgical patch.
    let xlsx_bytes = write_xlsx_workbook(&make_wb(SheetFormat::Xlsx)).unwrap();
    let xlsx_rd = SheetReader::open_with_limits(&xlsx_bytes, limits).unwrap();
    assert_eq!(xlsx_rd.format(), SheetFormat::Xlsx);
    let mut xlsx_wb = xlsx_rd.read_workbook(&SheetReadOptions::default()).unwrap();
    recalculate_workbook(&mut xlsx_wb, None, &limits).unwrap();
    let _ = xlsx_rd.read_batches(&SheetReadOptions::default()).unwrap();
    let _ = xlsx_rd.to_tree_tape(&SheetReadOptions::default()).unwrap();
    let xlsx_patched = patch_xlsx(&xlsx_bytes, &edits, &patch_opts).unwrap();
    assert!(SheetReader::open_with_limits(&xlsx_patched, limits).is_ok());

    // ODS round-trip + formula recalc + surgical patch.
    let ods_bytes = write_ods_workbook(&make_wb(SheetFormat::Ods)).unwrap();
    let ods_rd = SheetReader::open_with_limits(&ods_bytes, limits).unwrap();
    assert_eq!(ods_rd.format(), SheetFormat::Ods);
    let mut ods_wb = ods_rd.read_workbook(&SheetReadOptions::default()).unwrap();
    recalculate_workbook(&mut ods_wb, None, &limits).unwrap();
    let _ = ods_rd.read_batches(&SheetReadOptions::default()).unwrap();
    let _ = ods_rd.to_tree_tape(&SheetReadOptions::default()).unwrap();
    let ods_patched = patch_ods(&ods_bytes, &edits, &patch_opts).unwrap();
    assert!(SheetReader::open_with_limits(&ods_patched, limits).is_ok());

    // Legacy XLS (OLE2 CFB header) & truncated ZIP must fail cleanly without panicking.
    let xls_ole2_header: &[u8] = &[
        0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ];
    let trunc_zip: &[u8] = b"PK\x03\x04\x14\x00\x00\x00";
    assert!(SheetReader::open_with_limits(xls_ole2_header, limits).is_err());
    assert!(SheetReader::open_with_limits(trunc_zip, limits).is_err());
    assert!(patch_workbook(xls_ole2_header, &edits, &patch_opts).is_err());

    // Formula parser valid & malformed seeds.
    assert!(parse_formula("SUM(A1:B2)+10*2", limits.max_formula_depth).is_ok());
    assert!(parse_formula("=(((1+", limits.max_formula_depth).is_err());

    // Optional untracked fuzz corpus replay.
    for (_, bytes) in optional_fuzz_corpus_seeds("fuzz_sheet_zip_formula", 64) {
        let _ = SheetReader::open_with_limits(&bytes, limits);
        let _ = patch_workbook(&bytes, &edits, &patch_opts);
    }
}

#[test]
fn replay_m3_diff_and_merge_corpus() {
    use stury::ops::diff::{
        ConflictStrategy, DiffOptions, DiffValue, MergeOptions, MergeResult, apply_patch_value,
        diff_to_json_patch, diff_values, merge_cst, merge_values, parse_json_patch,
    };

    // 1. Value diff + RFC 6902 JSON Patch round-trip invariant.
    let a = DiffValue::Object(vec![
        (String::from("name"), DiffValue::String(String::from("v1"))),
        (
            String::from("items"),
            DiffValue::Array(vec![
                DiffValue::Object(vec![
                    (String::from("id"), DiffValue::Int(1)),
                    (String::from("v"), DiffValue::Int(10)),
                ]),
                DiffValue::Object(vec![
                    (String::from("id"), DiffValue::Int(2)),
                    (String::from("v"), DiffValue::Int(20)),
                ]),
            ]),
        ),
        (String::from("drop_me"), DiffValue::Bool(true)),
    ]);
    let b = DiffValue::Object(vec![
        (String::from("name"), DiffValue::String(String::from("v2"))),
        (
            String::from("items"),
            DiffValue::Array(vec![
                DiffValue::Object(vec![
                    (String::from("id"), DiffValue::Int(2)),
                    (String::from("v"), DiffValue::Int(25)),
                ]),
                DiffValue::Object(vec![
                    (String::from("id"), DiffValue::Int(3)),
                    (String::from("v"), DiffValue::Int(30)),
                ]),
            ]),
        ),
        (String::from("added"), DiffValue::Int(99)),
    ]);
    for array_key in [None, Some("id")] {
        let opts = DiffOptions {
            array_key,
            detect_moves: true,
            ..DiffOptions::default()
        };
        let ops = diff_values(&a, &b, &opts).unwrap();
        let patched = apply_patch_value(&a, &ops).unwrap();
        assert_eq!(patched, b);
        let patch_json = diff_to_json_patch(&ops).unwrap();
        let reparsed = parse_json_patch(patch_json.as_bytes()).unwrap();
        assert_eq!(apply_patch_value(&a, &reparsed).unwrap(), b);
    }
    assert!(parse_json_patch(br#"[{"op":"bogus","path":"/a"}]"#).is_err());

    // 2. 3-way `merge_values` across strategies.
    let ours = DiffValue::Object(vec![
        (String::from("a"), DiffValue::Int(2)),
        (String::from("b"), DiffValue::Int(10)),
    ]);
    let theirs = DiffValue::Object(vec![
        (String::from("a"), DiffValue::Int(1)),
        (String::from("b"), DiffValue::Int(20)),
    ]);
    let base = DiffValue::Object(vec![
        (String::from("a"), DiffValue::Int(1)),
        (String::from("b"), DiffValue::Int(10)),
    ]);
    let (_merged, conflicts) =
        merge_values(&base, &ours, &theirs, &MergeOptions::default()).unwrap();
    assert!(conflicts.is_empty());

    // 3. 3-way lossless `merge_cst` across JSONC, YAML, XML.
    type CstMergeCase<'a> = (FormatId, &'a [u8], &'a [u8], &'a [u8]);
    let cst_merge_cases: &[CstMergeCase<'_>] = &[
        (
            FormatId::Jsonc,
            b"// hdr\n{\n  \"a\": 1,\n  \"b\": 10\n}\n",
            b"// hdr\n{\n  \"a\": 2,\n  \"b\": 10\n}\n",
            b"// hdr\n{\n  \"a\": 1,\n  \"b\": 20\n}\n",
        ),
        (
            FormatId::Yaml,
            b"# hdr\na: 1\nb: 10\n",
            b"# hdr\na: 2\nb: 10\n",
            b"# hdr\na: 1\nb: 20\n",
        ),
        (
            FormatId::Xml,
            b"<root><a>1</a><b>10</b></root>",
            b"<root><a>2</a><b>10</b></root>",
            b"<root><a>1</a><b>20</b></root>",
        ),
    ];
    for &(fmt, b_doc, o_doc, t_doc) in cst_merge_cases {
        let res = merge_cst(b_doc, o_doc, t_doc, fmt, &MergeOptions::default()).unwrap();
        match res {
            MergeResult::Clean(out) => {
                assert!(
                    EditSession::parse(&out, fmt).is_ok(),
                    "merge_cst Clean output failed re-parse for {fmt:?}"
                );
            }
            MergeResult::Conflicts { .. } => {
                panic!("expected Clean 3-way merge_cst for non-overlapping edits ({fmt:?})");
            }
        }
    }

    // Optional untracked `fuzz/corpus/fuzz_diff_merge` replay.
    for (_, bytes) in optional_fuzz_corpus_seeds("fuzz_diff_merge", 64) {
        let payload = if bytes.len() > 2 { &bytes[2..] } else { &bytes };
        let _ = parse_json_patch(payload);
        let third = payload.len() / 3;
        if third > 0 {
            let opts = MergeOptions {
                strategy: ConflictStrategy::Ours,
                ..MergeOptions::default()
            };
            let _ = merge_cst(
                &payload[..third],
                &payload[third..third * 2],
                &payload[third * 2..],
                FormatId::Jsonc,
                &opts,
            );
        }
    }
}
