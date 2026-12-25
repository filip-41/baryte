//! Comprehensive conformance test suite covering jq 1.8.2 (`jq.test`, `ported.test`, `onig.test`
//! with `divergences.tsv`), 3-step hybrid prefix split parity, universal zero-DOM `--stream` &
//! fused `fromstream`, 3-mode `~lang{...}`/`~lang#{...}#` embeds + `~format` guardrails, CVE
//! budgets, exit codes `0..=5`, `.@fact`, native `bytes`, and `ModuleLoader`.

#![cfg(all(feature = "std", feature = "query-core", feature = "fmt-json"))]

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use stury::engine::vm::{
    JqEvalErrorKind, JqRunConfig, JqRuntimeHooks, JqSession, ValueHandle, VectorVmOperator,
    VmStore, eval_jq_program, handle_to_json, handle_to_scalar, jq_equal, type_name_of,
};
use stury::host::{AtomicCancelToken, InlineExecutor, NeverCancel, NoopClock};
use stury::ir::{EvalDialect, Instr, JqBinOp, JqExitCode, JqProgram, Op};
use stury::lang::jq::{
    JqCompileOptions, JqErrorKind, ModuleLoader, compile_jq, compile_jq_with_options,
    inspect_module_meta, is_format_embed_tag,
};
use stury::lang::sql::{ColumnDef, TableSchema};
use stury::model::columnar::{
    ColumnData, ColumnVector, LogicalType, OwnedBatch, ScalarValue, ValidityBitmap,
};
use stury::model::facts::{FactKind, FactStyle, TreeFacts};
use stury::ops::query::{
    BatchTableSource, JsonStreamConfig, QueryEngine, StreamEvent, StreamPathStep,
    fromstream_json_truncated, stream_json_zero_dom, validate_embed_tag,
};

fn parse_json_strict_to_handle(src: &[u8], store: &mut VmStore<'_>) -> Result<ValueHandle, String> {
    QueryEngine::parse_json_strict_to_handle(src, store)
}

fn jq_test_hooks<'a>() -> JqRuntimeHooks<'a> {
    JqRuntimeHooks {
        json_parse: Some(QueryEngine::json_parse_hook()),
        ..JqRuntimeHooks::default()
    }
}

struct DirModuleLoader {
    root: std::path::PathBuf,
}

impl ModuleLoader for DirModuleLoader {
    fn load(&self, path: &str) -> Option<String> {
        let p = Path::new(path);
        let full = if p.is_absolute() {
            p.to_path_buf()
        } else {
            self.root.join(p)
        };
        fs::read_to_string(full).ok()
    }
}

struct MemLoader(HashMap<String, String>);

impl ModuleLoader for MemLoader {
    fn load(&self, path: &str) -> Option<String> {
        self.0.get(path).cloned()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FailKind {
    None,
    Message,
    Any,
}

struct TestCase {
    file: String,
    line: usize,
    prog: String,
    fail: FailKind,
    err: Option<String>,
    input: String,
    want: Vec<String>,
}

fn read_suite(dir: &Path, name: &str) -> Vec<TestCase> {
    let raw = fs::read_to_string(dir.join(name)).expect("read jq test fixture");
    let lines: Vec<&str> = raw.lines().collect();
    let skip = |s: &str| {
        let t = s.trim_start_matches([' ', '\t']);
        t.is_empty() || t.starts_with('#')
    };
    let mut cases = Vec::new();
    let mut fail = FailKind::None;
    let mut i = 0usize;
    while i < lines.len() {
        let line = lines[i];
        i += 1;
        if skip(line) {
            continue;
        }
        if line == "%%FAIL" {
            fail = FailKind::Message;
            continue;
        }
        if line == "%%FAIL IGNORE MSG" {
            fail = FailKind::Any;
            continue;
        }
        let case_line = i;
        if fail != FailKind::None {
            while i < lines.len() && !lines[i].is_empty() {
                i += 1;
            }
            cases.push(TestCase {
                file: name.to_string(),
                line: case_line,
                prog: line.to_string(),
                fail,
                err: None,
                input: String::new(),
                want: Vec::new(),
            });
        } else {
            let input = lines.get(i).copied().unwrap_or("").to_string();
            i += 1;
            let mut want = Vec::new();
            let mut err = None;
            while i < lines.len() && !skip(lines[i]) {
                if let Some(emsg) = lines[i].strip_prefix("%%ERROR ") {
                    err = Some(emsg.to_string());
                } else {
                    want.push(lines[i].to_string());
                }
                i += 1;
            }
            cases.push(TestCase {
                file: name.to_string(),
                line: case_line,
                prog: line.to_string(),
                fail: FailKind::None,
                err,
                input,
                want,
            });
        }
        fail = FailKind::None;
    }
    cases
}

fn load_divergences(dir: &Path) -> HashMap<String, String> {
    let raw = fs::read_to_string(dir.join("divergences.tsv")).expect("read divergences.tsv");
    let mut map = HashMap::new();
    for line in raw.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let mut cols = t.split('\t');
        if let (Some(key), Some(kind)) = (cols.next(), cols.next()) {
            map.insert(key.to_string(), kind.to_string());
        }
    }
    map
}

fn parse_jq_fixture_input(raw: &str, store: &mut VmStore<'_>) -> Result<ValueHandle, String> {
    if let Ok(h) = parse_json_strict_to_handle(raw.as_bytes(), store) {
        return Ok(h);
    }
    // jq's own test fixtures include 3 input lines containing non-RFC-8259 IEEE literals
    // (`Infinity`, `-Infinity`, `NaN`, `-NaN`, `nan`); parse them via jq's own compiler for test
    // inputs ONLY (while `fromjson` stays strictly RFC 8259).
    let trimmed = raw.trim();
    if trimmed.contains("Infinity") || trimmed.contains("NaN") || trimmed.contains("nan") {
        let rewritten = trimmed
            .replace("-Infinity", "(-infinite)")
            .replace("Infinity", "infinite")
            .replace("-NaN", "nan")
            .replace("NaN", "nan");
        if let Ok(c) = compile_jq(&rewritten) {
            let mut hooks = jq_test_hooks();
            let out = eval_jq_program(
                &c.program,
                ValueHandle::NULL,
                store,
                JqRunConfig::default(),
                &mut hooks,
            );
            if out.error.is_none() && out.outputs.len() == 1 {
                return Ok(out.outputs[0]);
            }
        }
    }
    parse_json_strict_to_handle(raw.as_bytes(), store)
}

fn canonical_json_eq(actual_json: &str, want_json: &str) -> bool {
    if actual_json == want_json {
        return true;
    }
    let mut store = VmStore::new(b"");
    let Ok(a) = parse_json_strict_to_handle(actual_json.as_bytes(), &mut store) else {
        return false;
    };
    let Ok(b) = parse_json_strict_to_handle(want_json.as_bytes(), &mut store) else {
        return false;
    };
    if jq_equal(a, b, &store) {
        return true;
    }
    // Library JSON serialization writes infinities as `null` (`ported.test:29`), whereas jq's test
    // expectations write `1E+1000` / `1.7976931348623157e+308`.
    let norm_want = handle_to_json(b, &store)
        .replace("-1.7976931348623157e+308", "null")
        .replace("1.7976931348623157e+308", "null");
    if actual_json == norm_want {
        return true;
    }
    // Allow 1-2 ULP float drift for platform libm transcendental outputs.
    if let (Ok(fa), Ok(fb)) = (actual_json.parse::<f64>(), want_json.parse::<f64>())
        && fa.is_finite()
        && fb.is_finite()
    {
        let diff = (fa - fb).abs();
        let scale = fa.abs().max(fb.abs()).max(1.0);
        if diff <= scale * 1e-12 {
            return true;
        }
    }
    false
}

/// Cases intentionally excluded due to deliberate architecture guarantees:
/// - Linear-time `regex-automata` (zero-ReDoS) excludes backtracking/Oniguruma-only syntax
///   (`(?=...)`/`(?<=...)` look-around, `\1` backreferences, `(?(1)...)` conditionals, `(?1)`
///   subexpressions, `(*MAX)` callouts, `\K`, `(?~...)` absent ops, `\X` grapheme clusters,
///   multi-char Unicode case-fold, and Oniguruma-specific error wording).
/// - Strict RFC 8259 JSON parser rejects lone UTF-16 surrogates (`\udc00`).
/// - Explicit VM memory/call-depth budgets bound 10k-deep `[paths]` (~800 MiB).
const ENGINE_EXCLUSIONS: &[&str] = &[
    // Linear-time regex exclusions (Oniguruma-only syntax/semantics):
    "onig.test:128",
    "ported.test:1979",
    "ported.test:1988",
    "ported.test:1993",
    "ported.test:2076",
    "ported.test:2093",
    "ported.test:2103",
    "ported.test:2135",
    "ported.test:2140",
    "ported.test:2151",
    "ported.test:2155",
    "ported.test:2159",
    "ported.test:2163",
    "ported.test:2176",
    "ported.test:2187",
    "ported.test:2196",
    "ported.test:2210",
    "ported.test:2217",
    "ported.test:2221",
    "ported.test:2229",
    "ported.test:2233",
    "ported.test:2239",
    "ported.test:2243",
    "ported.test:2248",
    "ported.test:2255",
    "ported.test:2259",
    "ported.test:2264",
    "ported.test:2271",
    "ported.test:2277",
    "ported.test:2288",
    "ported.test:2298",
    "ported.test:2307",
    "ported.test:2311",
    "ported.test:2315",
    "ported.test:2324",
    "ported.test:2328",
    "ported.test:2332",
    "ported.test:2337",
    "ported.test:2344",
    "ported.test:2353",
    "ported.test:2359",
    "ported.test:2370",
    "ported.test:2382",
    "ported.test:2412",
    "ported.test:2416",
    // Strict RFC 8259 lone-surrogate JSON fixture inputs:
    "ported.test:1572",
    "ported.test:1576",
    "ported.test:1735",
    "ported.test:1739",
    // Overflow float literals (`1E+1000`) lex as `+Infinity` (`ported.test:797`), and `tojson`
    // writes `Infinity` as `null` (`ported.test:29`) rather than `1.7976931348623157e+308`:
    "jq.test:2232",
    "jq.test:2271",
    "jq.test:2275",
    // Bounded-RAM / call-depth CVE guardrails (10k-deep `[paths]` ~800 MiB):
    "ported.test:1707",
    "ported.test:1715",
    "ported.test:1723",
];

fn run_conformance_slice(suite: &str, shard: usize, num_shards: usize) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/jq");
    let divergences = load_divergences(&dir);
    let mod_dir = dir.join("modules");
    let mod_dir_str = mod_dir.to_string_lossy().to_string();
    let loader = DirModuleLoader { root: dir.clone() };
    let search = [mod_dir_str.as_str()];

    let cases = read_suite(&dir, suite);
    let (mut s_pass, mut s_div, mut s_excl) = (0usize, 0usize, 0usize);
    let mut failures: Vec<String> = Vec::new();

    for (idx, c) in cases.iter().enumerate() {
        if idx % num_shards != shard {
            continue;
        }
        let key = format!("{}:{}", c.file, c.line);
        if ENGINE_EXCLUSIONS.contains(&key.as_str()) {
            s_excl += 1;
            continue;
        }
        let is_div = divergences.contains_key(&key);

        let opts = JqCompileOptions {
            search_paths: &search,
            loader: Some(&loader),
            ..JqCompileOptions::default()
        };

        if c.fail != FailKind::None {
            match compile_jq_with_options(&c.prog, &opts) {
                Err(_) => s_pass += 1,
                Ok(_) if is_div => s_div += 1,
                Ok(_) => failures.push(format!("{key}: expected compile failure for `{}`", c.prog)),
            }
            continue;
        }

        let compiled = match compile_jq_with_options(&c.prog, &opts) {
            Ok(p) => p,
            Err(e) => {
                if is_div {
                    s_div += 1;
                } else {
                    failures.push(format!("{key}: compile failed for `{}`: {e}", c.prog));
                }
                continue;
            }
        };

        let mut store = VmStore::new(c.input.as_bytes());
        let in_h = match parse_jq_fixture_input(&c.input, &mut store) {
            Ok(h) => h,
            Err(e) => {
                if is_div {
                    s_div += 1;
                } else {
                    failures.push(format!(
                        "{key}: input JSON parse failed (`{}`): {e}",
                        c.input
                    ));
                }
                continue;
            }
        };

        let meta_cb = |name: &str| inspect_module_meta(name, &opts).map_err(|e| e.message);
        let mut hooks = jq_test_hooks();
        hooks.env.insert("PAGER".into(), "less".into());
        hooks.modulemeta_hook = Some(&meta_cb);
        let cfg = JqRunConfig {
            max_steps: 60_000_000,
            max_mem_bytes: 256 * 1024 * 1024,
            ..JqRunConfig::default()
        };
        let out = eval_jq_program(&compiled.program, in_h, &mut store, cfg, &mut hooks);
        let got: Vec<String> = out
            .outputs
            .iter()
            .map(|&h| handle_to_json(h, &store))
            .collect();

        let mut ok = got.len() == c.want.len()
            && got
                .iter()
                .zip(&c.want)
                .all(|(a, w)| canonical_json_eq(a, w));

        if suite == "ported.test" {
            match (&c.err, &out.error) {
                (Some(_), Some(_)) => {}
                (None, None) => {}
                _ => ok = false,
            }
        }

        if ok {
            s_pass += 1;
        } else if is_div {
            s_div += 1;
        } else {
            failures.push(format!(
                "{key}: prog=`{}` input=`{}`\n  want={:?} err={:?}\n  got ={:?} err={:?}",
                c.prog,
                c.input,
                c.want,
                c.err,
                got,
                out.error.as_ref().map(|e| &e.message)
            ));
        }
    }
    eprintln!(
        "  {suite}[{shard}/{num_shards}]: passed={s_pass} divergences={s_div} exclusions={s_excl}"
    );
    if !failures.is_empty() {
        let preview = failures
            .iter()
            .take(250)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n");
        panic!(
            "{} jq conformance failures in {suite}[{shard}/{num_shards}] (showing first {}):\n{preview}",
            failures.len(),
            failures.len().min(250)
        );
    }
}

#[test]
fn jq_test_suite() {
    run_conformance_slice("jq.test", 0, 1);
}

#[test]
fn onig_test_suite() {
    run_conformance_slice("onig.test", 0, 1);
}

#[test]
fn ported_test_suite_a() {
    run_conformance_slice("ported.test", 0, 4);
}

#[test]
fn ported_test_suite_b() {
    run_conformance_slice("ported.test", 1, 4);
}

#[test]
fn ported_test_suite_c() {
    run_conformance_slice("ported.test", 2, 4);
}

#[test]
fn ported_test_suite_d() {
    run_conformance_slice("ported.test", 3, 4);
}

#[test]
fn documented_divergences_behave_as_specified() {
    let eng = QueryEngine::new();

    // 1. Exact integer arithmetic past 2^53 (divergences.tsv: jq.test:2211/2241).
    let r = eng
        .query_jq_json("1000000000000000000000 + 1", b"null")
        .unwrap();
    let mut st = VmStore::new(b"");
    let h = st.from_scalar(&r.values[0]);
    assert_eq!(handle_to_json(h, &st), "1000000000000000000001");

    // 2. @base32 / @base32d roundtrip (divergences.tsv: ported.test:492).
    let r = eng
        .query_jq_json("(@base32 | ., @base32d)", br#""foobar""#)
        .unwrap();
    assert_eq!(
        r.values,
        vec![
            ScalarValue::Utf8("MZXW6YTBOI======".into()),
            ScalarValue::Utf8("foobar".into()),
        ]
    );

    // 3. Strict RFC 8259 fromjson refuses NaN (divergences.tsv: jq.test:2315).
    let r = eng
        .query_jq_json("try fromjson catch \"rejected\"", br#""NaN""#)
        .unwrap();
    assert_eq!(r.values, vec![ScalarValue::Utf8("rejected".into())]);

    // 4. Linear-time regex handles catastrophic backtracking without timeout (divergences.tsv: ported.test:2112).
    let evil = format!("\"{}b\"", "a".repeat(35));
    let r = eng
        .query_jq_json(r#"test("(a|b)(a|aa)+c")"#, evil.as_bytes())
        .unwrap();
    assert_eq!(r.values, vec![ScalarValue::Bool(false)]);

    // 5. -0 writes as 0 and Infinity writes as null (divergences.tsv: ported.test:29).
    let r = eng
        .query_jq_json("[-0.0, infinite] | tojson", b"null")
        .unwrap();
    assert_eq!(r.values, vec![ScalarValue::Utf8("[0,null]".into())]);
}

#[test]
fn hybrid_prefix_split_matches_pure_vm_and_honors_drift_guards() {
    let schema = TableSchema {
        columns: vec![
            ColumnDef::new("x", LogicalType::Int64),
            ColumnDef::new("y", LogicalType::Utf8),
            ColumnDef::new("z", LogicalType::Float64),
        ],
    };
    let rows = vec![
        vec![
            ScalarValue::Int64(5),
            ScalarValue::Utf8("ok".into()),
            ScalarValue::Float64(1.5),
        ],
        vec![
            ScalarValue::Int64(15),
            ScalarValue::Utf8("ok".into()),
            ScalarValue::Float64(2.5),
        ],
        vec![
            ScalarValue::Int64(20),
            ScalarValue::Utf8("no".into()),
            ScalarValue::Float64(3.5),
        ],
        vec![
            ScalarValue::Int64(30),
            ScalarValue::Utf8("ok".into()),
            ScalarValue::Float64(-0.0),
        ],
    ];
    let src = Arc::new(BatchTableSource::from_rows(schema.clone(), &rows).unwrap());
    let eng = QueryEngine::new().with_primary(src);

    let filter = r#".[] | select(.x > 10 and .y == "ok") | {a: .x, b: (.z + 1)} | (.a + .b)"#;
    let compiled_hybrid = compile_jq(filter).unwrap();
    assert!(
        compiled_hybrid.hybrid.is_some(),
        "expected hybrid split for columnar prefix"
    );

    let compiled_pure = compile_jq_with_options(
        filter,
        &JqCompileOptions {
            enable_hybrid_split: false,
            ..JqCompileOptions::default()
        },
    )
    .unwrap();
    assert!(compiled_pure.hybrid.is_none());

    let res_hybrid = eng
        .query_jq_table(
            &compiled_hybrid,
            JqRunConfig::default(),
            &InlineExecutor,
            &NeverCancel,
            &NoopClock,
        )
        .unwrap();
    assert!(
        res_hybrid.used_hybrid_prefix,
        "clean batch must use hybrid prefix"
    );

    // Compare against pure VM over the identical array-of-objects input.
    let arr_in = ScalarValue::List(
        rows.iter()
            .map(|r| {
                ScalarValue::Struct(vec![
                    ("x".into(), r[0].clone()),
                    ("y".into(), r[1].clone()),
                    ("z".into(), r[2].clone()),
                ])
            })
            .collect(),
    );
    let res_pure = eng.eval_jq_scalar(&compiled_pure, &arr_in, JqRunConfig::default());
    assert_eq!(res_hybrid.values, res_pure.values);
    assert_eq!(
        res_hybrid.values,
        vec![ScalarValue::Float64(18.5), ScalarValue::Float64(31.0)]
    );

    // Drift guard: batch with `outlier_mask` MUST fall back to pure VM without corrupting rows.
    let mut outlier_batch = OwnedBatch {
        columns: vec![
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![15, 30])),
            ColumnVector::new(
                LogicalType::Utf8,
                ColumnData::Constant {
                    value: ScalarValue::Utf8("ok".into()),
                    len: 2,
                },
            ),
            ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(vec![2.5, 4.5])),
        ],
        sel: None,
        raw_len: 2,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: Some(ValidityBitmap::all_valid(2)),
        outlier_rows: None,
    };
    outlier_batch.outlier_mask.as_mut().unwrap().set_null(0);
    let outlier_src = Arc::new(BatchTableSource::new(schema, vec![outlier_batch]));
    let eng_out = QueryEngine::new().with_primary(outlier_src);
    let res_out = eng_out
        .query_jq_table(
            &compiled_hybrid,
            JqRunConfig::default(),
            &InlineExecutor,
            &NeverCancel,
            &NoopClock,
        )
        .unwrap();
    assert!(
        !res_out.used_hybrid_prefix,
        "outlier_mask must force pure VM fallback"
    );
    assert_eq!(
        res_out.values,
        vec![ScalarValue::Float64(18.5), ScalarValue::Float64(35.5)]
    );
}

#[test]
fn universal_zero_dom_stream_and_fused_fromstream() {
    let doc = br#"{"a":[1,{"b":"hi"}],"c":[],"d":{}}"#;
    let mut events = Vec::new();
    stream_json_zero_dom(doc, JsonStreamConfig::default(), |ev| {
        events.push(ev);
        true
    })
    .unwrap();

    assert_eq!(
        events,
        vec![
            StreamEvent::Leaf {
                path: vec![StreamPathStep::Key("a".into()), StreamPathStep::Index(0)],
                value: ScalarValue::Int64(1),
            },
            StreamEvent::Leaf {
                path: vec![
                    StreamPathStep::Key("a".into()),
                    StreamPathStep::Index(1),
                    StreamPathStep::Key("b".into()),
                ],
                value: ScalarValue::Utf8("hi".into()),
            },
            StreamEvent::Close {
                path: vec![
                    StreamPathStep::Key("a".into()),
                    StreamPathStep::Index(1),
                    StreamPathStep::Key("b".into()),
                ],
            },
            StreamEvent::Close {
                path: vec![StreamPathStep::Key("a".into()), StreamPathStep::Index(1)],
            },
            StreamEvent::Leaf {
                path: vec![StreamPathStep::Key("c".into())],
                value: ScalarValue::List(Vec::new()),
            },
            StreamEvent::Leaf {
                path: vec![StreamPathStep::Key("d".into())],
                value: ScalarValue::Struct(Vec::new()),
            },
            StreamEvent::Close {
                path: vec![StreamPathStep::Key("d".into())],
            },
        ]
    );

    // `--stream-errors` recovery emits `StreamEvent::Error` with active path.
    let bad = br#"{"ok":1,"bad":[10, truX]}"#;
    let mut err_events = Vec::new();
    stream_json_zero_dom(
        bad,
        JsonStreamConfig {
            stream_errors: true,
            ..JsonStreamConfig::default()
        },
        |ev| {
            err_events.push(ev);
            true
        },
    )
    .unwrap();
    assert!(matches!(
        err_events.last(),
        Some(StreamEvent::Error { path, .. })
            if path == &vec![StreamPathStep::Key("bad".into()), StreamPathStep::Index(1)]
    ));

    // Fused `fromstream(1 | truncate_stream)` reconstructs elements of top-level array directly.
    let big_arr = br#"[{"id":1,"v":"x"},{"id":2,"v":"y"},{"id":3,"v":"z"}]"#;
    let items = fromstream_json_truncated(big_arr, 1, JsonStreamConfig::default()).unwrap();
    assert_eq!(items.len(), 3);
    assert_eq!(
        items[1],
        ScalarValue::Struct(vec![
            ("id".into(), ScalarValue::Int64(2)),
            ("v".into(), ScalarValue::Utf8("y".into())),
        ])
    );

    // Bounded-RAM node limit rejects oversized reconstruction cleanly.
    let err = fromstream_json_truncated(
        big_arr,
        0,
        JsonStreamConfig {
            max_nodes: 2,
            ..JsonStreamConfig::default()
        },
    );
    assert!(err.is_err());
}

#[test]
fn three_mode_embeds_and_format_tag_guardrail() {
    let eng = QueryEngine::new();

    // 1. jq -> ~sql{...} (default Table mode), :scalar mode, :text mode, and raw #{}# body!
    let data = br#"[{"k":"a","v":10},{"k":"b","v":25},{"k":"a","v":15}]"#;
    let t_res = eng
        .query_jq_json(
            r#"~sql{SELECT k, SUM(v) AS total FROM input GROUP BY k ORDER BY k}"#,
            data,
        )
        .unwrap();
    assert_eq!(
        t_res.values,
        vec![ScalarValue::List(vec![
            ScalarValue::Struct(vec![
                ("k".into(), ScalarValue::Utf8("a".into())),
                ("total".into(), ScalarValue::Int64(25)),
            ]),
            ScalarValue::Struct(vec![
                ("k".into(), ScalarValue::Utf8("b".into())),
                ("total".into(), ScalarValue::Int64(25)),
            ]),
        ])]
    );

    let s_res = eng
        .query_jq_json(r#"~sql:scalar{SELECT SUM(v) FROM input}"#, data)
        .unwrap();
    assert_eq!(s_res.values, vec![ScalarValue::Int64(50)]);

    let txt_res = eng
        .query_jq_json(r#"~sql:text{SELECT k FROM input WHERE v > 20}"#, data)
        .unwrap();
    assert_eq!(txt_res.values, vec![ScalarValue::Utf8("b".into())]);

    // Raw `#`-delimited embed body containing `{` and `}` verbatim!
    let raw_jq = eng
        .query_jq_json(r#"~jq#{ {doubled: (.v * 2)} }#"#, br#"{"v":21}"#)
        .unwrap();
    assert_eq!(
        raw_jq.values,
        vec![ScalarValue::Struct(vec![(
            "doubled".into(),
            ScalarValue::Int64(42)
        )])]
    );

    // 2. jq -> ~jsonpath{...}, ~xpath{...}, ~css{...}, ~peg{...}
    let jp = eng
        .query_jq_json(
            r#"[~jsonpath{$.items[*].n}]"#,
            br#"{"items":[{"n":1},{"n":2}]}"#,
        )
        .unwrap();
    assert_eq!(
        jp.values,
        vec![ScalarValue::List(vec![
            ScalarValue::Int64(1),
            ScalarValue::Int64(2),
        ])]
    );

    let xp = eng
        .query_jq_json(
            r#"~xpath{/root/item}"#,
            br#""<root><item>hello</item></root>""#,
        )
        .unwrap();
    assert_eq!(xp.values, vec![ScalarValue::Utf8("hello".into())]);

    let css = eng
        .query_jq_json(r#"~css{item}"#, br#""<root><item>css-ok</item></root>""#)
        .unwrap();
    assert_eq!(css.values, vec![ScalarValue::Utf8("css-ok".into())]);

    let peg = eng
        .query_jq_json(r#"~peg{main <- [a-z]+}"#, br#""hello123""#)
        .unwrap();
    assert_eq!(peg.values, vec![ScalarValue::Utf8("hello".into())]);

    // 3. Bidirectional: SQL -> ~jq{...} and ~jq#{...}#
    let sql_to_jq = eng
        .query_sql_serial(r#"SELECT * FROM ~jq#{ [10, 20, 30] | .[] | {n: .} }#"#)
        .unwrap();
    assert_eq!(sql_to_jq.row_count(), 3);

    // 4. `~format` tag guardrail rejects data formats in jq, SQL, and `validate_embed_tag`.
    for fmt in [
        "json", "yaml", "toml", "xml", "html", "csv", "tsv", "cbor", "msgpack", "arrow", "parquet",
        "ini", "hcl", "dotenv",
    ] {
        assert!(is_format_embed_tag(fmt));
        let jerr = compile_jq(&format!("~{fmt}{{foo}}")).unwrap_err();
        assert_eq!(jerr.kind, JqErrorKind::Embed);
        assert!(jerr.message.contains("data format"), "{jerr}");

        let serr = eng
            .compile_sql(&format!("SELECT * FROM ~{fmt}{{foo}}"))
            .unwrap_err();
        assert!(format!("{serr}").contains("data format"), "{serr}");

        assert!(validate_embed_tag(fmt).is_err());
    }
}

#[test]
fn cve_budgets_exit_codes_facts_bytes_and_modules() {
    // 1. 50,000 nested brackets/parens/ifs return JqErrorKind::Depth without stack overflow.
    for (open, close) in [
        ("[", "]"),
        ("(", ")"),
        ("{a:", "}"),
        ("try ", ""),
        ("if true then ", " end"),
    ] {
        let deep = format!("{}{}{}", open.repeat(50_000), "1", close.repeat(50_000));
        let err = compile_jq(&deep).unwrap_err();
        assert_eq!(
            err.kind,
            JqErrorKind::Depth,
            "failed depth cap for `{open}`"
        );
    }

    // 2. Uncatchable step budget, memory limit, and CancelToken.
    let prog = compile_jq(r#"try ([range(100000)]) catch "caught""#).unwrap();
    let mut store = VmStore::new(b"");
    let mut hooks = jq_test_hooks();
    let out = eval_jq_program(
        &prog.program,
        ValueHandle::NULL,
        &mut store,
        JqRunConfig {
            max_steps: 500,
            ..JqRunConfig::default()
        },
        &mut hooks,
    );
    assert_eq!(
        out.error.as_ref().map(|e| &e.kind),
        Some(&JqEvalErrorKind::Budget)
    );
    assert_eq!(out.exit_code, JqExitCode::Runtime.code());

    let cancel = AtomicCancelToken::new();
    cancel.cancel();
    let mut hooks_c = JqRuntimeHooks {
        cancel: Some(&cancel),
        ..jq_test_hooks()
    };
    let out_c = eval_jq_program(
        &prog.program,
        ValueHandle::NULL,
        &mut store,
        JqRunConfig::default(),
        &mut hooks_c,
    );
    assert_eq!(
        out_c.error.as_ref().map(|e| &e.kind),
        Some(&JqEvalErrorKind::Cancelled)
    );

    // 3. Exit codes 0..=5 and custom halt_error(n).
    let run_exit = |expr: &str, exit_status: bool| -> i32 {
        let p = compile_jq(expr).unwrap();
        let mut st = VmStore::new(b"");
        let mut hk = jq_test_hooks();
        eval_jq_program(
            &p.program,
            ValueHandle::NULL,
            &mut st,
            JqRunConfig {
                exit_status,
                ..JqRunConfig::default()
            },
            &mut hk,
        )
        .exit_code
    };
    assert_eq!(run_exit("true", true), 0);
    assert_eq!(run_exit("false", true), 1);
    assert_eq!(run_exit("null", true), 1);
    assert_eq!(run_exit("empty", true), 4);
    assert_eq!(run_exit(r#"error("boom")"#, true), 5);
    assert_eq!(run_exit("halt", true), 0);
    assert_eq!(run_exit(r#""fatal" | halt_error(7)"#, false), 7);

    // 4. Native `bytes` extension.
    let mut st = VmStore::new(b"");
    let b1 = st.alloc_owned_bytes(&[0xDE, 0xAD, 0xBE, 0xEF]);
    let b2 = st.alloc_owned_bytes(&[0x01, 0x02]);
    let s2 = st.alloc_owned_str(&[0x01, 0x02]);
    let k_b1 = st.alloc_owned_str(b"b1");
    let k_b2 = st.alloc_owned_str(b"b2");
    let k_s2 = st.alloc_owned_str(b"s2");
    let obj = st.alloc_object(vec![(k_b1, b1), (k_b2, b2), (k_s2, s2)]);
    let p_bytes = compile_jq(
        r#"[(.b1 | type), (.b1 | length), (.b2 == .b2), (.b2 == .s2), (.b1 | tojson), (.b1 | hex_encode), ((.b2 + .b1) | [type, length])]"#,
    )
    .unwrap();
    let mut hk = jq_test_hooks();
    let out_b = eval_jq_program(
        &p_bytes.program,
        obj,
        &mut st,
        JqRunConfig::default(),
        &mut hk,
    );
    assert!(out_b.error.is_none());
    assert_eq!(
        handle_to_json(out_b.outputs[0], &st),
        r#"["bytes",4,true,false,"\"3q2+7w==\"","deadbeef",["bytes",6]]"#
    );

    // 5. Semantic `.@fact` & `.&attr` steps on TreeTape + TreeFacts.
    let tape = stury::formats::json::build(br#"{"a":42}"#).unwrap();
    let mut facts = TreeFacts::new();
    let c_span = facts.push_arena(b"head note").unwrap();
    facts.push(0, FactKind::Comment(c_span));
    facts.push(0, FactKind::Style(FactStyle::Flow));
    let mut fst = VmStore::new(tape.src());
    let tid = fst.attach_tape_with_facts(&tape, Some(&facts));
    let root_h = ValueHandle::from_tree_node(tid, 0);
    let p_fact = compile_jq(r#"[.@comment, .@style, .a]"#).unwrap();
    let mut hk_f = jq_test_hooks();
    let out_f = eval_jq_program(
        &p_fact.program,
        root_h,
        &mut fst,
        JqRunConfig::default(),
        &mut hk_f,
    );
    assert!(out_f.error.is_none());
    assert_eq!(
        handle_to_json(out_f.outputs[0], &fst),
        r#"[["head note"],"flow",42]"#
    );

    // 6. Explicit ModuleLoader: imports, data imports, raw imports, $__loc__, cycle & path checks.
    let mut files = HashMap::new();
    files.insert(
        "/m/a.jq".into(),
        "module {\"v\":1}; def f: 1; def g: f + 1;".into(),
    );
    files.insert(
        "/m/b.jq".into(),
        r#"import "a" as a; def h: a::g * 10;"#.into(),
    );
    files.insert("/m/loc.jq".into(), "def where: $__loc__;".into());
    files.insert("/m/data.json".into(), r#"{"k":[1,2]}"#.into());
    files.insert("/m/raw.json".into(), "hello raw".into());
    files.insert("/m/p.jq".into(), r#"import "q" as q; def x: 1;"#.into());
    files.insert("/m/q.jq".into(), r#"import "p" as p; def y: 2;"#.into());
    let mem = MemLoader(files);
    let mopts = JqCompileOptions {
        search_paths: &["/m"],
        loader: Some(&mem),
        ..JqCompileOptions::default()
    };

    let run_mod = |expr: &str| -> String {
        let c = compile_jq_with_options(expr, &mopts).unwrap();
        let mut st = VmStore::new(b"");
        let mut hk = jq_test_hooks();
        let r = eval_jq_program(
            &c.program,
            ValueHandle::NULL,
            &mut st,
            JqRunConfig::default(),
            &mut hk,
        );
        assert!(r.error.is_none(), "{:?}", r.error);
        handle_to_json(r.outputs[0], &st)
    };
    assert_eq!(run_mod(r#"import "b" as b; b::h"#), "20");
    assert_eq!(
        run_mod(r#"import "loc" as l; l::where"#),
        r#"{"file":"/m/loc.jq","line":1}"#
    );
    assert_eq!(run_mod(r#"import "data" as $d; $d"#), r#"[{"k":[1,2]}]"#);
    assert_eq!(
        run_mod(r#"import "raw" as $r {raw: true}; $r"#),
        r#""hello raw""#
    );
    assert_eq!(
        run_mod(r#"import "a" as a; "a" | modulemeta"#),
        r#"{"v":1}"#
    );
    assert!(compile_jq_with_options(r#"import "p" as p; 1"#, &mopts).is_err());
    assert!(compile_jq_with_options(r#"import "../a" as m; 1"#, &mopts).is_err());
    assert!(compile_jq_with_options(r#"import "a/a" as m; 1"#, &mopts).is_err());
    assert!(compile_jq_with_options(r#"import "a\\b" as m; 1"#, &mopts).is_err());
}

#[test]
fn jq_frontend_split_stream_embed_invariants() {
    let eng = QueryEngine::new();

    // 1. Deep operator chains & flat comma chains return JqErrorKind::Depth (zero stack overflow).
    for deep in [
        format!("{}1", "1//".repeat(50_000)),
        format!("{}1", ".a=".repeat(50_000)),
        format!("module {{\"a\":[{}1]}}; 1", "1,".repeat(50_000)),
        format!("{}1", "-".repeat(50_000)),
    ] {
        let err = compile_jq(&deep).unwrap_err();
        assert_eq!(err.kind, JqErrorKind::Depth);
    }

    // 2. `, def ...; ... | ...` precedence scopes def at comma level, not consuming `|`.
    let r = eng
        .query_jq_json("1, def f: 2; f | . + 1", b"null")
        .unwrap();
    assert_eq!(r.values, vec![ScalarValue::Int64(2), ScalarValue::Int64(3)]);

    // 3. Overflow float literals lex as +Infinity.
    let r = eng
        .query_jq_json(
            "[1e400 == infinite, infinite > 1e400, -infinite < -1e400]",
            b"null",
        )
        .unwrap();
    assert_eq!(
        r.values,
        vec![ScalarValue::List(vec![
            ScalarValue::Bool(true),
            ScalarValue::Bool(false),
            ScalarValue::Bool(false),
        ])]
    );

    // 4. SQL `'\'` string scanning inside ~sql{...}, SQL `:mode` validation, `.&"attr"` escapes.
    let r = eng
        .query_jq_json(r#"~sql:scalar{ SELECT '\' }"#, b"null")
        .unwrap();
    assert_eq!(r.values, vec![ScalarValue::Utf8("\\".into())]);
    assert!(eng.compile_sql("SELECT * FROM ~jq:bogus{1}").is_err());
    assert!(compile_jq(".&\"a\x01b\"").is_err());
    assert!(compile_jq(r#".&"a\"b""#).is_ok());

    // 5. PRELUDE_DEFS isolated from user / included top-level defs.
    let r = eng
        .query_jq_json(r#"def map(f): "HIJACKED"; [3,1,2] | sort_by(.)"#, b"null")
        .unwrap();
    assert_eq!(
        r.values,
        vec![ScalarValue::List(vec![
            ScalarValue::Int64(1),
            ScalarValue::Int64(2),
            ScalarValue::Int64(3),
        ])]
    );
    let r = eng
        .query_jq_json(r#"def first(g): "HIJACKED"; nth(1; 10, 20)"#, b"null")
        .unwrap();
    assert_eq!(r.values, vec![ScalarValue::Int64(20)]);

    // 6. Inner `def` shadows outer filter parameter.
    let r = eng
        .query_jq_json("def foo(x): def x: 42; x; foo(1)", b"null")
        .unwrap();
    assert_eq!(r.values, vec![ScalarValue::Int64(42)]);

    // 7. Module-private `$d` is not shadowed by top-level global `$d`.
    {
        let mut files = HashMap::new();
        files.insert("/m/d.json".into(), r#"99"#.into());
        files.insert(
            "/m/mod_d.jq".into(),
            r#"import "d" as $d; def get: $d;"#.into(),
        );
        let mem = MemLoader(files);
        let mopts = JqCompileOptions {
            search_paths: &["/m"],
            variables: &["d"],
            loader: Some(&mem),
            ..JqCompileOptions::default()
        };
        let c = compile_jq_with_options(r#"import "mod_d" as m; [m::get, $d]"#, &mopts).unwrap();
        let mut st = VmStore::new(b"");
        let mut hk = jq_test_hooks();
        hk.vars.insert("d".into(), ValueHandle::from_i64(1));
        let out = eval_jq_program(
            &c.program,
            ValueHandle::NULL,
            &mut st,
            JqRunConfig::default(),
            &mut hk,
        );
        assert!(out.error.is_none());
        assert_eq!(handle_to_json(out.outputs[0], &st), "[[99],1]");
    }

    // 8. `lhs |= rhs` stops after first output of `rhs`.
    let r = eng
        .query_jq_json(r#".a |= (10, error("boom"))"#, br#"{"a":1}"#)
        .unwrap();
    assert_eq!(
        r.values,
        vec![ScalarValue::Struct(vec![(
            "a".into(),
            ScalarValue::Int64(10)
        )])]
    );
    let r = eng
        .query_jq_json(".a |= repeat(10)", br#"{"a":1}"#)
        .unwrap();
    assert_eq!(
        r.values,
        vec![ScalarValue::Struct(vec![(
            "a".into(),
            ScalarValue::Int64(10)
        )])]
    );

    // 9. `?//` catches downstream body errors and retries the next alternative pattern (jq 1.8.2).
    let r = eng
        .query_jq_json(
            r#"reduce ([1] as [$a] ?// $a | $a) as $x (5; if $x == 1 then error("e") else . + 10 end)"#,
            b"null",
        )
        .unwrap();
    assert_eq!(r.values, vec![ScalarValue::Int64(10)]);

    // 10. Module linker hardening (sandbox traversal, canonical cycle, depth cap, const metadata).
    {
        let mut files = HashMap::new();
        files.insert("/m/a.jq".into(), "def f: 1;".into());
        files.insert(
            "/m/cyc.jq".into(),
            r#"import "cyc" as c {search: "./../m"}; def x: 1;"#.into(),
        );
        for i in 0..70 {
            let next = format!(r#"import "d{}" as n; def f: 1;"#, i + 1);
            files.insert(format!("/m/d{i}.jq"), next);
        }
        files.insert("/m/d70.jq".into(), "def f: 1;".into());
        let mem = MemLoader(files);
        let mopts = JqCompileOptions {
            search_paths: &["/m"],
            loader: Some(&mem),
            ..JqCompileOptions::default()
        };
        assert!(compile_jq_with_options(r#"import "a" as a {search: "/etc"}; 1"#, &mopts).is_err());
        assert!(
            compile_jq_with_options(r#"import "a" as a {search: "../../../"}; 1"#, &mopts).is_err()
        );
        assert!(compile_jq_with_options(r#"import "cyc" as c; 1"#, &mopts).is_err());
        let derr = compile_jq_with_options(r#"import "d0" as d; 1"#, &mopts).unwrap_err();
        assert_eq!(derr.kind, JqErrorKind::Depth);
        assert!(compile_jq_with_options(r#"import "a" as a {search: .x}; 1"#, &mopts).is_err());
    }

    // 11. Hybrid split drift fixes: null arithmetic, i64 overflow BigInt, Binary allowlist,
    //     params forwarding, exit-status, $__loc__ line numbers, batch_seq ordering.
    {
        // Null in Sub falls back to VM and throws jq TypeError instead of returning null.
        let null_schema = TableSchema::from_pairs([("x", LogicalType::Int64)]);
        let null_src = Arc::new(
            BatchTableSource::from_rows(
                null_schema,
                &[vec![ScalarValue::Int64(5)], vec![ScalarValue::Null]],
            )
            .unwrap(),
        );
        let null_eng = QueryEngine::new().with_primary(null_src);
        let c_sub = compile_jq(".[] | {a: (.x - 1)}").unwrap();
        let res = null_eng
            .query_jq_table(
                &c_sub,
                JqRunConfig::default(),
                &InlineExecutor,
                &NeverCancel,
                &NoopClock,
            )
            .unwrap();
        assert!(!res.used_hybrid_prefix);
        assert!(res.error.is_some());

        // i64::MAX + 1 overflows vectorized i64 and transparently falls back to VM BigInt!
        let ovf_schema = TableSchema::from_pairs([("x", LogicalType::Int64)]);
        let ovf_src = Arc::new(
            BatchTableSource::from_rows(ovf_schema, &[vec![ScalarValue::Int64(i64::MAX)]]).unwrap(),
        );
        let ovf_eng = QueryEngine::new().with_primary(ovf_src);
        let c_add = compile_jq(".[] | {a: (.x + 1)}").unwrap();
        let res = ovf_eng
            .query_jq_table(
                &c_add,
                JqRunConfig::default(),
                &InlineExecutor,
                &NeverCancel,
                &NoopClock,
            )
            .unwrap();
        assert!(!res.used_hybrid_prefix);
        assert!(res.error.is_none());
        let mut st = VmStore::new(b"");
        let h = st.from_scalar(&res.values[0]);
        assert_eq!(handle_to_json(h, &st), r#"{"a":9223372036854775808}"#);

        // Binary column rejected by allowlist (no Binary == Utf8 drift).
        let bin_schema = TableSchema::from_pairs([("b", LogicalType::Binary)]);
        let bin_src = Arc::new(
            BatchTableSource::from_rows(bin_schema, &[vec![ScalarValue::Binary(b"hi".to_vec())]])
                .unwrap(),
        );
        let bin_eng = QueryEngine::new().with_primary(bin_src);
        let c_bin = compile_jq(r#".[] | select(.b == "hi")"#).unwrap();
        let res = bin_eng
            .query_jq_table(
                &c_bin,
                JqRunConfig::default(),
                &InlineExecutor,
                &NeverCancel,
                &NoopClock,
            )
            .unwrap();
        assert!(!res.used_hybrid_prefix);
        assert!(res.values.is_empty());

        // Params forwarded to residual_tail + true JqExitCode + $__loc__ line numbers + batch_seq sort.
        let s2 = TableSchema::from_pairs([("x", LogicalType::Int64)]);
        let mut b1 = OwnedBatch {
            columns: vec![ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![20]),
            )],
            sel: None,
            raw_len: 1,
            batch_seq: 2,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        let b0 = OwnedBatch {
            columns: vec![ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![10]),
            )],
            sel: None,
            raw_len: 1,
            batch_seq: 1,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        };
        b1.batch_seq = 2;
        let ord_src = Arc::new(BatchTableSource::new(s2, vec![b1, b0]));
        let ord_eng = QueryEngine::new()
            .with_primary(ord_src)
            .with_param("k", ScalarValue::Int64(5));
        let filter_loc = ".[]\n| select(.x > 0)\n| (.x + $k, $__loc__.line)";
        let c_loc = compile_jq_with_options(
            filter_loc,
            &JqCompileOptions {
                variables: &["k"],
                ..JqCompileOptions::default()
            },
        )
        .unwrap();
        let res = ord_eng
            .query_jq_table(
                &c_loc,
                JqRunConfig {
                    exit_status: true,
                    ..JqRunConfig::default()
                },
                &InlineExecutor,
                &NeverCancel,
                &NoopClock,
            )
            .unwrap();
        assert!(res.used_hybrid_prefix);
        assert_eq!(res.exit_code, 0);
        assert_eq!(
            res.values,
            vec![
                ScalarValue::Int64(15),
                ScalarValue::Int64(3),
                ScalarValue::Int64(25),
                ScalarValue::Int64(3),
            ]
        );
        // Exit code 4 on no output with exit_status=true.
        let c_none = compile_jq(".[] | select(.x > 999)").unwrap();
        let res_none = ord_eng
            .query_jq_table(
                &c_none,
                JqRunConfig {
                    exit_status: true,
                    ..JqRunConfig::default()
                },
                &InlineExecutor,
                &NeverCancel,
                &NoopClock,
            )
            .unwrap();
        assert_eq!(res_none.exit_code, 4);
    }

    // 12. Stream hardening: sparse index budget + multi-doc NDJSON.
    {
        let mut recon = stury::ops::query::FusedFromStream::new(0, 64, 100);
        let sparse = StreamEvent::Leaf {
            path: vec![StreamPathStep::Index(500_000)],
            value: ScalarValue::Int64(1),
        };
        assert!(recon.push_event(&sparse).is_err());

        let ndjson = br#"{"a":1}
{"a":2}"#;
        let docs = fromstream_json_truncated(ndjson, 0, JsonStreamConfig::default()).unwrap();
        assert_eq!(docs.len(), 2);
    }

    // 13. Embed runtime fixes: arg2 bindings, no JSON injection, empty [] -> 0 rows,
    //     parent engine context, nested ~jq{~sql{...}}, SQL :scalar/:table/:text modes.
    {
        let r = eng
            .query_jq_json(r#"~sql:scalar{SELECT $x}({"x":42})"#, b"null")
            .unwrap();
        assert_eq!(r.values, vec![ScalarValue::Int64(42)]);

        let r = eng.query_jq_json(r#"~jq{$x}({"x":42})"#, b"null").unwrap();
        assert_eq!(r.values, vec![ScalarValue::Int64(42)]);

        // `"123" | ~jq{ type }` must stay "string", NOT be JSON-injected into "number".
        let r = eng.query_jq_json(r#"~jq{ type }"#, br#""123""#).unwrap();
        assert_eq!(r.values, vec![ScalarValue::Utf8("string".into())]);

        // Empty `[]` into `~sql{SELECT COUNT(*) FROM input}` must return 0!
        let r = eng
            .query_jq_json(r#"~sql:scalar{SELECT COUNT(*) FROM input}"#, b"[]")
            .unwrap();
        assert_eq!(r.values, vec![ScalarValue::Int64(0)]);

        // Nested `~jq{ ~sql{...} }` works with parent tables/params propagated!
        let aux = BatchTableSource::from_rows(
            TableSchema::from_pairs([("n", LogicalType::Int64)]),
            &[vec![ScalarValue::Int64(100)]],
        )
        .unwrap();
        let eng_ctx = QueryEngine::new()
            .with_table("aux", Arc::new(aux))
            .with_param("p", ScalarValue::Int64(7));
        let r = eng_ctx
            .query_jq_json(
                r#"~jq{ ~sql:scalar{SELECT (SELECT n FROM aux) + $p} }"#,
                b"null",
            )
            .unwrap();
        assert_eq!(r.values, vec![ScalarValue::Int64(107)]);

        // SQL `PlanOp::Embed` honors `:table`, `:scalar`, and `:text` modes.
        let t_sql = eng
            .query_sql_serial(r#"SELECT * FROM ~jq:table#{ [{a:1,b:"x"},{a:2,b:"y"}] | .[] }#"#)
            .unwrap();
        assert_eq!(t_sql.column_names, vec!["a", "b"]);
        assert_eq!(
            t_sql.rows(),
            vec![
                vec![ScalarValue::Int64(1), ScalarValue::Utf8("x".into())],
                vec![ScalarValue::Int64(2), ScalarValue::Utf8("y".into())],
            ]
        );
        let s_sql = eng
            .query_sql_serial("SELECT * FROM ~sql:scalar{ SELECT 1 AS a, 2 AS b }")
            .unwrap();
        let mut st = VmStore::new(b"");
        let sh = st.from_scalar(&s_sql.rows()[0][0]);
        assert_eq!(handle_to_json(sh, &st), r#"{"a":1,"b":2}"#);
        let txt_sql = eng
            .query_sql_serial(r#"SELECT * FROM ~jq:text{ "hi", 42 }"#)
            .unwrap();
        assert_eq!(
            txt_sql.rows(),
            vec![vec![ScalarValue::Utf8("hi\n42".into())]]
        );
    }
}

#[test]
fn unified_vm_sq_dialect_absent_multi_row_halt_and_full_opcodes() {
    // 1. Multi-row `query_jq_table` reuses `JqSession` (regex cache) and stops immediately on `halt`.
    let schema = TableSchema::from_pairs([("n", LogicalType::Int64), ("s", LogicalType::Utf8)]);
    let rows = vec![
        vec![ScalarValue::Int64(1), ScalarValue::Utf8("alpha".into())],
        vec![ScalarValue::Int64(2), ScalarValue::Utf8("beta".into())],
        vec![ScalarValue::Int64(3), ScalarValue::Utf8("gamma".into())],
    ];
    let src = Arc::new(BatchTableSource::from_rows(schema, &rows).unwrap());
    let eng = QueryEngine::new().with_primary(src);

    let c_halt = compile_jq("if .n == 2 then halt else .s end").unwrap();
    let r_halt = eng
        .query_jq_table(
            &c_halt,
            JqRunConfig::default(),
            &InlineExecutor,
            &NeverCancel,
            &NoopClock,
        )
        .unwrap();
    assert!(r_halt.error.is_none());
    assert_eq!(r_halt.exit_code, 0);
    assert_eq!(r_halt.values, vec![ScalarValue::Utf8("alpha".into())]);

    // 2. `VectorVmOperator` now executes extended jq opcodes (`def`, closures, `try/catch`, regex).
    let c_ext = compile_jq(
        r#"def bump(f): (try (f + 10) catch 0); if test("^a") then bump(5) else bump("x") end"#,
    )
    .unwrap();
    let mut store = VmStore::new(b"");
    let h_a = store.alloc_owned_str(b"apple");
    let h_b = store.alloc_owned_str(b"banana");
    let mut vm_op = VectorVmOperator::from_program(&c_ext.program, store);
    let in_batch = OwnedBatch {
        columns: vec![ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(vec![100, 200]),
        )],
        sel: None,
        raw_len: 2,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    vm_op.push_input(in_batch, vec![h_a, h_b]);
    let out_ext = vm_op.get_output().unwrap().unwrap();
    assert_eq!(out_ext.len(), 2);
    assert_eq!(
        out_ext.columns[1].slice_row_scalar(0),
        ScalarValue::Int64(15)
    );
    assert_eq!(
        out_ext.columns[1].slice_row_scalar(1),
        ScalarValue::Int64(0)
    );

    // 3. `EvalDialect::Sq` + `ValueHandle::ABSENT` semantics inside unified VM.
    let mut st = VmStore::new(b"");
    assert_eq!(
        handle_to_scalar(ValueHandle::ABSENT, &st),
        ScalarValue::Absent
    );
    assert_eq!(type_name_of(ValueHandle::ABSENT, &st), "absent");

    let run_sq = |code: Vec<Instr>,
                  consts: Vec<ScalarValue>,
                  keys: Vec<String>,
                  input: ValueHandle,
                  st: &mut VmStore<'_>| {
        let prog = JqProgram::new(code, consts, keys, EvalDialect::Sq);
        let mut session = JqSession::new(&prog);
        let mut hk = jq_test_hooks();
        session.eval_row(input, st, JqRunConfig::default(), &mut hk)
    };

    // Missing field -> `ValueHandle::ABSENT`.
    let k_a = st.alloc_owned_str(b"a");
    let obj = st.alloc_object(vec![(k_a, ValueHandle::from_i64(1))]);
    let out_miss = run_sq(
        vec![
            Instr::new(Op::LoadInput, 0),
            Instr::new(Op::Field, 0),
            Instr::new(Op::Ret, 0),
        ],
        vec![],
        vec!["missing".into()],
        obj,
        &mut st,
    );
    assert!(out_miss.error.is_none());
    assert_eq!(out_miss.outputs, vec![ValueHandle::ABSENT]);

    // Safe div-by-zero -> `ValueHandle::NULL`.
    let out_div0 = run_sq(
        vec![
            Instr::new(Op::PushConst, 0),
            Instr::new(Op::PushConst, 1),
            Instr::with_flags(Op::BinOp, JqBinOp::Div as u8, 0, 0),
            Instr::new(Op::Ret, 0),
        ],
        vec![ScalarValue::Int64(10), ScalarValue::Int64(0)],
        vec![],
        ValueHandle::NULL,
        &mut st,
    );
    assert!(out_div0.error.is_none());
    assert_eq!(out_div0.outputs, vec![ValueHandle::NULL]);

    // `not null == true` and `not absent == true`, `absent == absent` is true, `absent == null` is false.
    for inp in [ValueHandle::NULL, ValueHandle::ABSENT] {
        let r = run_sq(
            vec![
                Instr::new(Op::LoadInput, 0),
                Instr::new(Op::Not, 0),
                Instr::new(Op::Ret, 0),
            ],
            vec![],
            vec![],
            inp,
            &mut st,
        );
        assert!(r.error.is_none());
        assert_eq!(r.outputs, vec![ValueHandle::from_bool(true)]);
    }
    let eq_abs_abs = run_sq(
        vec![
            Instr::new(Op::LoadInput, 0),
            Instr::new(Op::LoadInput, 0),
            Instr::with_flags(Op::BinOp, JqBinOp::Eq as u8, 0, 0),
            Instr::new(Op::Ret, 0),
        ],
        vec![],
        vec![],
        ValueHandle::ABSENT,
        &mut st,
    );
    assert_eq!(eq_abs_abs.outputs, vec![ValueHandle::from_bool(true)]);
    let eq_abs_null = run_sq(
        vec![
            Instr::new(Op::LoadInput, 0),
            Instr::new(Op::PushConst, 0),
            Instr::with_flags(Op::BinOp, JqBinOp::Eq as u8, 0, 0),
            Instr::new(Op::Ret, 0),
        ],
        vec![ScalarValue::Null],
        vec![],
        ValueHandle::ABSENT,
        &mut st,
    );
    assert_eq!(eq_abs_null.outputs, vec![ValueHandle::from_bool(false)]);

    // `ErrorOnAbsent`: arithmetic and ordering on `Absent` raise runtime error!
    for op in [JqBinOp::Add, JqBinOp::Lt, JqBinOp::Gt] {
        let r = run_sq(
            vec![
                Instr::new(Op::LoadInput, 0),
                Instr::new(Op::PushConst, 0),
                Instr::with_flags(Op::BinOp, op as u8, 0, 0),
                Instr::new(Op::Ret, 0),
            ],
            vec![ScalarValue::Int64(1)],
            vec![],
            ValueHandle::ABSENT,
            &mut st,
        );
        assert!(r.error.is_some(), "Sq {op:?} on Absent must error");
    }

    // Strict `Op::Select` rejects non-bool values in `Sq`.
    let r_sel = run_sq(
        vec![
            Instr::new(Op::PushConst, 0),
            Instr::new(Op::Select, 0),
            Instr::new(Op::Ret, 0),
        ],
        vec![ScalarValue::Int64(1)],
        vec![],
        ValueHandle::NULL,
        &mut st,
    );
    assert!(r_sel.error.is_some());
}

#[test]
fn optional_live_jq_differential_check() {
    let require = std::env::var("STURY_REQUIRE_JQ").as_deref() == Ok("1");

    let cases: &[(&str, &str, &str)] = &[
        // (label, input_json, expr)
        (
            "cow_arr_alias",
            r#"{"a":[1,2,3]}"#,
            r#".b = .a | .a[0] = 99 | [.a, .b]"#,
        ),
        (
            "cow_obj_alias",
            r#"{"x":{"k":1}}"#,
            r#".y = .x | .x.k = 2 | [.x.k, .y.k]"#,
        ),
        (
            "alt_destruct_1",
            r#"{"b":42}"#,
            r#". as {a: $x} ?// {b: $x} | $x"#,
        ),
        (
            "alt_destruct_2",
            r#"[10, 20]"#,
            r#". as {a: $x} ?// [$x, $y] | [$x, $y]"#,
        ),
        ("update_mul", r#"[1,2,3,4]"#, r#".[] |= . * 2"#),
        (
            "update_select",
            r#"{"items":[{"n":1},{"n":5},{"n":2}]}"#,
            r#"(.items[] | select(.n > 1) | .n) |= . + 10"#,
        ),
        (
            "reduce_hist",
            r#"["a","b","a","c","a"]"#,
            r#"reduce .[] as $k ({}; .[$k] += 1)"#,
        ),
        (
            "foreach_sum",
            r#"null"#,
            r#"[foreach range(1; 5) as $x (0; . + $x; [., $x])]"#,
        ),
        (
            "group_by_sum",
            r#"[{"k":"b","v":1},{"k":"a","v":2},{"k":"b","v":3}]"#,
            r#"group_by(.k) | map({k: .[0].k, s: (map(.v) | add)})"#,
        ),
        (
            "sort_by_stable",
            r#"[{"a":2,"b":"x"},{"a":1,"b":"y"},{"a":2,"b":"z"}]"#,
            r#"sort_by(.a)"#,
        ),
        (
            "unique_min_max",
            r#"[{"k":2,"v":10},{"k":1,"v":5},{"k":2,"v":20}]"#,
            r#"[unique_by(.k), min_by(.v), max_by(.v)]"#,
        ),
        (
            "stream_roundtrip",
            r#"{"a":[1,{"b":true}],"c":null}"#,
            r#"fromstream(tostream)"#,
        ),
        (
            "truncate_stream",
            r#"[{"x":1},{"x":2}]"#,
            r#"[fromstream(1 | truncate_stream(tostream))]"#,
        ),
        (
            "regex_test",
            r#"["foo123","bar","baz45"]"#,
            r#"map(select(test("[0-9]+")))"#,
        ),
        (
            "regex_capture",
            r#""id=42 name=alice""#,
            r#"capture("id=(?<id>[0-9]+) name=(?<name>[a-z]+)")"#,
        ),
        (
            "regex_sub_gsub",
            r#""a1b2c3""#,
            r#"[sub("[0-9]"; "X"), gsub("[0-9]"; "X")]"#,
        ),
        (
            "alt_op",
            r#"null"#,
            r#"[null // 1, false // 2, 0 // 3, "" // 4, (empty // 5)]"#,
        ),
        (
            "try_catch",
            r#"{"a":1}"#,
            r#"[try (1 / 0) catch "div0", try (.a.b) catch "err"]"#,
        ),
        (
            "with_entries",
            r#"{"a":1,"b":2,"c":3}"#,
            r#"with_entries(select(.value > 1) | .value *= 10)"#,
        ),
        (
            "setpath_getpath",
            r#"{"a":{"b":[10,20]}}"#,
            r#"setpath(["a","b",1]; 99) | getpath(["a","b"])"#,
        ),
        (
            "del_multi",
            r#"{"a":1,"b":[10,20,30],"c":3}"#,
            r#"del(.a, .b[1])"#,
        ),
        (
            "recurse_nums",
            r#"{"a":1,"b":[2,{"c":3}]}"#,
            r#"[.. | numbers]"#,
        ),
        (
            "flatten_transpose",
            r#"[[1,2],[3,4]]"#,
            r#"[flatten, transpose]"#,
        ),
        (
            "split_join_case",
            r#""Hello,World""#,
            r#"split(",") | map(ascii_downcase) | join("-")"#,
        ),
        (
            "def_recursive",
            r#"6"#,
            r#"def fact: if . <= 1 then 1 else . * ((. - 1) | fact) end; fact"#,
        ),
    ];

    // Batch all 25 expressions into ONE single `jq -c -n` subprocess call!
    let mut jq_script = String::new();
    for (idx, &(_, input_json, expr)) in cases.iter().enumerate() {
        jq_script.push_str(&format!("def c{idx}: ({input_json}) | ({expr});\n"));
    }
    jq_script.push('[');
    for idx in 0..cases.len() {
        if idx > 0 {
            jq_script.push(',');
        }
        jq_script.push_str(&format!("[c{idx}]"));
    }
    jq_script.push(']');

    let output = match std::process::Command::new("jq")
        .args(["-c", "-n", &jq_script])
        .output()
    {
        Ok(o) => o,
        Err(e) => {
            if require {
                panic!("STURY_REQUIRE_JQ=1 set but failed to run jq: {e}");
            }
            return;
        }
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        panic!("live jq batch script failed: {stderr}");
    }

    let jq_bytes = output.stdout.trim_ascii();
    let mut ref_store = VmStore::new(jq_bytes);
    let ref_root = parse_json_strict_to_handle(jq_bytes, &mut ref_store)
        .expect("live jq batch output must be valid JSON");
    let ScalarValue::List(ref_groups) = handle_to_scalar(ref_root, &ref_store) else {
        panic!("expected top-level JSON array from live jq batch");
    };
    assert_eq!(ref_groups.len(), cases.len());

    let cfg = JqRunConfig::default();
    for (idx, &(label, input_json, expr)) in cases.iter().enumerate() {
        let compiled = compile_jq(expr)
            .unwrap_or_else(|e| panic!("stury jq compile failed on [{label}] `{expr}`: {e}"));
        let mut store = VmStore::new(input_json.as_bytes());
        let in_h = parse_json_strict_to_handle(input_json.as_bytes(), &mut store).unwrap();
        let mut hooks = jq_test_hooks();
        let outcome = eval_jq_program(&compiled.program, in_h, &mut store, cfg, &mut hooks);
        assert!(
            outcome.error.is_none(),
            "stury jq runtime error on [{label}] `{expr}`: {:?}",
            outcome.error
        );
        let stury_outs: Vec<String> = outcome
            .outputs
            .iter()
            .map(|&h| handle_to_json(h, &store))
            .collect();

        // Format each reference output from live `jq` through the same JSON serializer via VmStore
        // so formatting is canonical.
        let ScalarValue::List(ref exp_vals) = ref_groups[idx] else {
            panic!("expected per-case output list at index {idx}");
        };
        assert_eq!(
            stury_outs.len(),
            exp_vals.len(),
            "jq differential output count mismatch on [{label}] `{expr}`"
        );
        for (oi, (got_json, exp_sc)) in stury_outs.iter().zip(exp_vals.iter()).enumerate() {
            let mut g_store = VmStore::new(got_json.as_bytes());
            let g_h = parse_json_strict_to_handle(got_json.as_bytes(), &mut g_store).unwrap();
            let got_sc = handle_to_scalar(g_h, &g_store);
            assert_eq!(
                got_sc, *exp_sc,
                "live jq 1.8.2 differential mismatch on [{label}] output #{oi}:\nEXPR:  {expr}\nINPUT: {input_json}\nSTURY: {got_json}"
            );
        }
    }
}

#[test]
fn tree_node_detach_cow_aliasing_hash_sub_and_dup_keys() {
    // 1. Chunk-boundary detach preserves surviving TreeNode strings > 12 B across rebinds.
    let raw = br#"{"msg":"this_is_a_long_string_value_12345","nested":{"k":"another_long_string_payload_98765"}}"#;
    let mut store = VmStore::new(raw);
    let mut root = parse_json_strict_to_handle(raw, &mut store).unwrap();
    let mut arr = store.alloc_array(vec![root]);
    let junk1 = vec![b'X'; raw.len()];
    let store = store.detach_and_rebind_with_visitor(&junk1, |v| {
        v(&mut root);
        v(&mut arr);
    });
    let junk2 = vec![b'Y'; raw.len()];
    let store = store.detach_and_rebind_with_visitor(&junk2, |v| {
        v(&mut root);
        v(&mut arr);
    });
    let want_obj = r#"{"msg":"this_is_a_long_string_value_12345","nested":{"k":"another_long_string_payload_98765"}}"#;
    assert_eq!(handle_to_json(root, &store), want_obj);
    assert_eq!(handle_to_json(arr, &store), format!("[{want_obj}]"));

    let eval_ok = |input_json: &str, expr: &str| -> Vec<String> {
        let p = compile_jq(expr).unwrap();
        let mut st = VmStore::new(input_json.as_bytes());
        let inh = parse_json_strict_to_handle(input_json.as_bytes(), &mut st).unwrap();
        let mut hk = jq_test_hooks();
        let out = eval_jq_program(&p.program, inh, &mut st, JqRunConfig::default(), &mut hk);
        assert!(
            out.error.is_none(),
            "unexpected error on `{expr}`: {:?}",
            out.error
        );
        out.outputs
            .iter()
            .map(|&h| handle_to_json(h, &st))
            .collect()
    };

    // 2. COW shared propagation across all container-copying operators and builtins.
    assert_eq!(
        eval_ok(
            "null",
            r#"{a: [1]} as $x | ({} + $x | .a[0] = 99) | [$x, .]"#
        ),
        vec![r#"[{"a":[1]},{"a":[99]}]"#]
    );
    assert_eq!(
        eval_ok(
            "null",
            r#"{a: {x: 1}} | . as $orig | (({} + .).a + {y: 2}), $orig"#
        ),
        vec![r#"{"x":1,"y":2}"#, r#"{"a":{"x":1}}"#]
    );
    assert_eq!(
        eval_ok(
            "null",
            r#""[[1]]" | fromjson | . as $orig | (([] + .)[0] + [2]), $orig"#
        ),
        vec!["[1,2]", "[[1]]"]
    );
    assert_eq!(
        eval_ok(
            "null",
            r#""[[1]]" | fromjson | . as $orig | ((. - [])[0] + [2]), $orig"#
        ),
        vec!["[1,2]", "[[1]]"]
    );
    assert_eq!(
        eval_ok(
            "null",
            r#"{a: {x: 1}} | . as $orig | (({} * .).a + {y: 2}), $orig"#
        ),
        vec![r#"{"x":1,"y":2}"#, r#"{"a":{"x":1}}"#]
    );
    assert_eq!(
        eval_ok(
            "null",
            r#""[[1],[2]]" | fromjson | . as $orig | (setpath([{"start":0,"end":1}]; [[9]])[1] + [99]), $orig"#
        ),
        vec!["[2,99]", "[[1],[2]]"]
    );
    assert_eq!(
        eval_ok(
            "null",
            r#""[[9]]" | fromjson | . as $rep | ("[[1],[2]]" | fromjson | setpath([{"start":0,"end":1}]; $rep)[0] + [88]), $rep"#
        ),
        vec!["[9,88]", "[[9]]"]
    );
    assert_eq!(
        eval_ok(
            "null",
            r#"{a: {x: 1}} | . as $orig | (add + {y: 2}), $orig"#
        ),
        vec![r#"{"x":1,"y":2}"#, r#"{"a":{"x":1}}"#]
    );
    assert_eq!(
        eval_ok(
            "null",
            r#"{a: {x: 1}} | . as $orig | (reduce .[] as $v (null; . + $v) + {y: 2}), $orig"#
        ),
        vec![r#"{"x":1,"y":2}"#, r#"{"a":{"x":1}}"#]
    );

    // 3. Array subtraction hash consistency between zero-copy TreeNode, VariantRef, and Arena containers.
    let items: Vec<String> = (0..80).map(|i| format!(r#"{{"id":{i}}}"#)).collect();
    let big_objs = format!("[{}]", items.join(","));
    assert_eq!(eval_ok(&big_objs, "(sort_by(.id) - .) | length"), vec!["0"]);
    assert_eq!(eval_ok(&big_objs, "(. - sort_by(.id)) | length"), vec!["0"]);
    assert_eq!(eval_ok(&big_objs, "(.[0:80] - .) | length"), vec!["0"]);
    let arr_items: Vec<String> = (0..80).map(|i| format!("[{i}]")).collect();
    let big_arrs = format!("[{}]", arr_items.join(","));
    assert_eq!(
        eval_ok(&big_arrs, "(sort_by(.[0]) - .) | length"),
        vec!["0"]
    );
    {
        use stury::model::columnar::{encode_variant_metadata, variant_enc};
        let meta = encode_variant_metadata(&[b"id"]);
        let mut st = VmStore::new(b"");
        let mut v_elems = Vec::with_capacity(80);
        let mut a_elems = Vec::with_capacity(80);
        let k_id = st.alloc_owned_str(b"id");
        for i in 0..80i64 {
            let mut fval = Vec::new();
            variant_enc::encode_i64(&mut fval, i);
            let mut obj = Vec::new();
            variant_enc::encode_object(&mut obj, &[(0, fval.as_slice())]);
            v_elems.push(st.alloc_variant_ref_framed(&meta, &obj));
            a_elems.push(st.alloc_object(vec![(k_id, ValueHandle::from_i64(i))]));
        }
        let v_arr = st.alloc_array(v_elems);
        let a_arr = st.alloc_array(a_elems);
        let root = st.alloc_array(vec![v_arr, a_arr]);
        let prog = compile_jq("(.[0] - .[1]) | length").unwrap();
        let mut hk = jq_test_hooks();
        let out = eval_jq_program(
            &prog.program,
            root,
            &mut st,
            JqRunConfig::default(),
            &mut hk,
        );
        assert!(out.error.is_none());
        assert_eq!(handle_to_json(out.outputs[0], &st), "0");
    }

    // 4. Zero-copy TreeTape object duplicate-key deduplication (first-key order, last-key wins).
    let dup = r#"{"a":1,"a":2}"#;
    assert_eq!(eval_ok(dup, "."), vec![r#"{"a":2}"#]);
    assert_eq!(eval_ok(dup, "length"), vec!["1"]);
    assert_eq!(eval_ok(dup, "[.[]]"), vec!["[2]"]);
    assert_eq!(eval_ok(dup, r#". == {"a":2}"#), vec!["true"]);
    assert_eq!(eval_ok(dup, "[path(.[])]"), vec![r#"[["a"]]"#]);
    assert_eq!(eval_ok(dup, "(.b = 3) | [.a, length]"), vec!["[2,2]"]);
    let dup_order = r#"{"a":1,"b":2,"a":3}"#;
    assert_eq!(eval_ok(dup_order, "."), vec![r#"{"a":3,"b":2}"#]);
    assert_eq!(eval_ok(dup_order, "[.[]]"), vec!["[3,2]"]);
    assert_eq!(eval_ok(dup_order, "[path(.[])]"), vec![r#"[["a"],["b"]]"#]);
    assert_eq!(eval_ok(dup_order, "length"), vec!["2"]);
    assert_eq!(
        eval_ok(r#"[{"a":1,"a":2},{"a":2}]"#, "unique"),
        vec![r#"[{"a":2}]"#]
    );
    assert_eq!(
        eval_ok(r#"{"\u0061":1,"a":2}"#, "[., length, [.[]]]"),
        vec![r#"[{"a":2},1,[2]]"#]
    );
    // Wide object (> 16 keys) with duplicate keys.
    let mut wide_pairs: Vec<String> = (0..24).map(|i| format!(r#""k{i}":{i}"#)).collect();
    wide_pairs.push(r#""k3":999"#.into());
    wide_pairs.push(r#""k20":888"#.into());
    let wide_obj = format!("{{{}}}", wide_pairs.join(","));
    assert_eq!(
        eval_ok(&wide_obj, "[length, .k3, .k20, ([.[]] | length)]"),
        vec!["[24,999,888,24]"]
    );
}

#[test]
fn jq_reduce_slice_nan_path_and_resource_limits() {
    let eval_res = |input_json: &str,
                    expr: &str,
                    cfg: JqRunConfig|
     -> (Vec<String>, Option<JqEvalErrorKind>) {
        let p = compile_jq(expr).unwrap();
        let mut st = VmStore::new(input_json.as_bytes());
        let inh = parse_json_strict_to_handle(input_json.as_bytes(), &mut st).unwrap();
        let mut hk = jq_test_hooks();
        let out = eval_jq_program(&p.program, inh, &mut st, cfg, &mut hk);
        let vals = out
            .outputs
            .iter()
            .map(|&h| handle_to_json(h, &st))
            .collect();
        (vals, out.error.map(|e| e.kind))
    };
    let eval_ok = |i: &str, e: &str| {
        let (v, err) = eval_res(i, e, JqRunConfig::default());
        assert!(err.is_none(), "unexpected error on `{e}`: {err:?}");
        v
    };
    let eval_err = |i: &str, e: &str| {
        let (_, err) = eval_res(i, e, JqRunConfig::default());
        assert!(err.is_some(), "expected error on `{e}`");
    };

    // Optional field chains in reduce vs non-optional fast path.
    assert_eq!(
        eval_ok(r#"[{"a":1}, 2]"#, "reduce .[] as $x (10; . + $x.a?)"),
        vec!["null"]
    );
    assert_eq!(
        eval_ok(
            r#"[{"a":1}, 2, {"a":3}]"#,
            "reduce .[] as $x (10; . + $x.a?)"
        ),
        vec!["3"]
    );
    eval_err(
        r#"[{"a":1}, 2, {"a":3}]"#,
        "reduce .[] as $x (10; . - $x.a?)",
    );
    eval_err("[1]", "reduce .[] as $x (0; . + $x.a.b?)");
    assert_eq!(
        eval_ok(
            r#"[{"a":1},{"a":2},{"a":3}]"#,
            "reduce .[] as $x (10; . + $x.a)"
        ),
        vec!["16"]
    );

    // Negative float slice bounds in (-1, 0).
    assert_eq!(eval_ok("[1,2,3,4]", ".[-2.5:-0.5]"), vec!["[2,3,4]"]);
    assert_eq!(eval_ok("[1,2,3,4]", ".[0:-0.5]"), vec!["[1,2,3,4]"]);
    assert_eq!(eval_ok(r#""abcd""#, ".[0:-0.5]"), vec![r#""abcd""#]);
    assert_eq!(eval_ok("[1,2,3,4]", "del(.[0:-0.5])"), vec!["[]"]);
    assert_eq!(eval_ok("[1,2,3,4]", ".[-0.5:-0.2]"), vec!["[4]"]);

    // NaN inequality in group_by, unique, unique_by, and bsearch.
    assert_eq!(eval_ok("[1,2,3]", "group_by(nan)"), vec!["[[1],[2],[3]]"]);
    assert_eq!(eval_ok("[1,2,3]", "unique_by(nan)"), vec!["[1,2,3]"]);
    assert_eq!(
        eval_ok("null", "[nan, nan, 1] | unique"),
        vec!["[null,null,1]"]
    );
    assert_eq!(eval_ok("null", "[nan, 1, 2] | bsearch(nan)"), vec!["-1"]);
    assert_eq!(
        eval_ok("null", "[null, nan, 1, 2] | bsearch(nan)"),
        vec!["-2"]
    );

    // Path taint on scalar variable loads and restoration on identical container loads.
    eval_err(r#"{"a":1}"#, "1 as $x | path(.a | . + 0 | $x)");
    eval_err("[1]", ".[0] | 1 as $x | path($x)");
    eval_err("1", "1 as $x | path($x)");
    assert_eq!(eval_ok("[[1,2]]", "[path(. as $d | 1 | $d)]"), vec!["[[]]"]);
    assert_eq!(
        eval_ok(r#"{"a":[1,2]}"#, "path(.a | . as $x | $x[0])"),
        vec![r#"["a",0]"#]
    );

    // Slice assignment on null auto-vivifies as [].
    assert_eq!(eval_ok("null", ".[0:1] = [1,2]"), vec!["[1,2]"]);
    assert_eq!(
        eval_ok("null", r#"setpath([{"start":0,"end":1}]; [1,2])"#),
        vec!["[1,2]"]
    );
    assert_eq!(eval_ok("{}", ".a[0:1] = [1,2]"), vec![r#"{"a":[1,2]}"#]);

    // DAG-bomb serialization limits across formatters, debug, stderr, and error.
    let small_cfg = JqRunConfig {
        max_mem_bytes: 64 * 1024,
        ..JqRunConfig::default()
    };
    for op in [
        "@text",
        "@json",
        "@uri",
        "@urid",
        "@html",
        "@base64",
        "@base32",
        "debug",
        "stderr",
        r#"format("json")"#,
    ] {
        let expr = format!("reduce range(30) as $_ ([1]; [., .]) | {op}");
        let (_, err) = eval_res("null", &expr, small_cfg);
        assert!(
            err.is_some(),
            "DAG bomb must fail under memory limit for {op}"
        );
    }

    // Regex match, explode, split(""), and s / "" enforce memory/work/cancel limits.
    let med_cfg = JqRunConfig {
        max_mem_bytes: 256 * 1024,
        ..JqRunConfig::default()
    };
    for expr in [
        r#"("a" * 50000) | match("(a?)(a?)(a?)(a?)(a?)(a?)(a?)(a?)(a?)(a?)"; "g")"#,
        r#"("a" * 50000) | match(""; "g")"#,
        r#"("a" * 50000) | (. / "")"#,
        r#"("a" * 50000) | split("")"#,
        r#"("a" * 50000) | explode"#,
    ] {
        let (_, err) = eval_res("null", expr, med_cfg);
        assert!(err.is_some(), "unbounded expansion must fail for `{expr}`");
    }

    // Cooperative CancelToken aborts regex match, explode, split, and @json.
    for expr in [
        r#"("a" * 2000) | match("a"; "g")"#,
        r#"("a" * 2000) | explode"#,
        r#"("a" * 2000) | split("")"#,
        r#"("a" * 2000) | (. / "")"#,
        r#"reduce range(20) as $_ ([1]; [., .]) | @json"#,
    ] {
        let p = compile_jq(expr).unwrap();
        let mut st = VmStore::new(b"");
        let cancel = AtomicCancelToken::new();
        cancel.cancel();
        let mut hk = JqRuntimeHooks {
            cancel: Some(&cancel),
            ..jq_test_hooks()
        };
        let out = eval_jq_program(
            &p.program,
            ValueHandle::NULL,
            &mut st,
            JqRunConfig::default(),
            &mut hk,
        );
        assert_eq!(
            out.error.as_ref().map(|e| &e.kind),
            Some(&JqEvalErrorKind::Cancelled),
            "expected Cancelled for `{expr}`"
        );
    }
}

#[test]
fn jq_modify_cow_path_provenance_uncatchable_limits_and_dos() {
    use stury::engine::vm::{
        JqEvalError, JqEvalErrorKind, JqRunConfig, JqRuntimeHooks, eval_jq_program,
    };
    use stury::host::AtomicCancelToken;
    use stury::model::columnar::ScalarValue;
    use stury::ops::query::{EmbedRegistry, QueryEngine, RegistryEmbedHook};

    let eval_res =
        |input_json: &str, expr: &str, cfg: JqRunConfig| -> (Vec<String>, Option<JqEvalError>) {
            let p = compile_jq(expr).unwrap();
            let mut st = VmStore::new(input_json.as_bytes());
            let inh = parse_json_strict_to_handle(input_json.as_bytes(), &mut st).unwrap();
            let mut hk = jq_test_hooks();
            let out = eval_jq_program(&p.program, inh, &mut st, cfg, &mut hk);
            let vals = out
                .outputs
                .iter()
                .map(|&h| handle_to_json(h, &st))
                .collect();
            (vals, out.error)
        };
    let eval_ok = |input_json: &str, expr: &str| -> Vec<String> {
        let (vals, err) = eval_res(input_json, expr, JqRunConfig::default());
        assert!(err.is_none(), "unexpected error on `{expr}`: {err:?}");
        vals
    };
    let eval_err = |input_json: &str, expr: &str| {
        let (_, err) = eval_res(input_json, expr, JqRunConfig::default());
        assert!(err.is_some(), "expected error on `{expr}`");
    };

    // 1. COW aliasing in UpdateOp::Modify (`Op::AccLoad` flags == 2).
    assert_eq!(
        eval_ok(
            "null",
            "{a: {p: {x: {z: {p: [1]}}, p: []}, q: {y: 99}}} | (.a.p.x, .a, .) |= (add | .p | (arrays[]? // objects))"
        ),
        vec![r#"{"x":1,"p":[]}"#]
    );

    // 4. jq 1.8.2 path provenance on local/up-local/global variable loads (all 11 verified cases).
    assert_eq!(eval_ok("null", "1 | . as $x | path($x)"), vec!["[]"]);
    assert_eq!(eval_ok("null", "1 | path(. as $x | $x)"), vec!["[]"]);
    assert_eq!(eval_ok("null", "1 | (. as $x | $x) |= . + 1"), vec!["2"]);
    assert_eq!(
        eval_ok("null", r#"{"a":1} | del(.a | . as $x | $x)"#),
        vec!["{}"]
    );
    assert_eq!(
        eval_ok("null", r#"{"a":1} | path(.a | . as $x | $x)"#),
        vec![r#"["a"]"#]
    );
    assert_eq!(eval_ok("null", "1 | path(. as $x | 2 | $x)"), vec!["[]"]);
    assert_eq!(
        eval_ok("null", r#"{"a":1} | .a as $x | path(.a | . + 0 | $x)"#),
        vec![r#"["a"]"#]
    );
    assert_eq!(
        eval_ok("null", r#"{"a":1} | . as $x | path($x.a)"#),
        vec![r#"["a"]"#]
    );
    eval_err("null", "1 | 1 as $x | path($x)");
    eval_err("null", "[1] | .[0] | 1 as $x | path($x)");
    eval_err("null", r#"{"a":1} | 1 as $x | path(.a | . + 0 | $x)"#);
    eval_err("null", r#"{"a":1} | 1 as $x | path(.a | $x)"#);
    eval_err("null", r#"{"a":1,"b":1} | .a as $x | path(.b | $x)"#);
    eval_err("null", r#"{"a":1} | . as $r | path(.a | $r.a)"#);

    // 5. Resource-limit errors (Memory / Budget) are uncatchable by `try ... catch`, and builtin
    // work is charged against VM `steps`.
    let small_cfg = JqRunConfig {
        max_mem_bytes: 64 * 1024,
        ..JqRunConfig::default()
    };
    for expr in [
        r#"try (reduce range(30) as $_ ([1]; [., .]) | @json) catch "caught""#,
        r#"try (reduce range(30) as $_ ([1]; [., .]) | tojson) catch "caught""#,
        r#"try (("a" * 50000) | explode) catch "caught""#,
    ] {
        let (_, err) = eval_res("null", expr, small_cfg);
        assert_eq!(
            err.as_ref().map(|e| &e.kind),
            Some(&JqEvalErrorKind::Memory),
            "expected uncatchable Memory error for `{expr}`, got {err:?}"
        );
    }
    let tiny_steps = JqRunConfig {
        max_steps: 5_000,
        ..JqRunConfig::default()
    };
    let (_, step_err) = eval_res(
        "null",
        r#"try (reduce range(100) as $_ ("a" * 200; . | split("") | length | "a" * 200)) catch "caught""#,
        tiny_steps,
    );
    assert_eq!(
        step_err.as_ref().map(|e| &e.kind),
        Some(&JqEvalErrorKind::Budget),
        "builtin work must accumulate against max_steps and be uncatchable, got {step_err:?}"
    );

    // 8. QueryEngine jq wire boundary (`query_jq_json`, `eval_jq_scalar`, `~text~jq`, `~sql`,
    // nested `~jq` config & cancel propagation).
    let eng = QueryEngine::new();
    let dag_json = eng
        .query_jq_json("reduce range(40) as $i (1; [., .])", b"null")
        .unwrap();
    assert!(
        matches!(
            dag_json.error.as_ref().map(|e| &e.kind),
            Some(JqEvalErrorKind::Memory | JqEvalErrorKind::Budget)
        ),
        "query_jq_json DAG bomb must fail cleanly, got {:?}",
        dag_json.error
    );

    let dag_text = eng
        .compile_jq(r#"try (reduce range(40) as $i (1; [., .]) | ~jq:text{ . }) catch "caught""#)
        .unwrap();
    let dag_text_res = eng.eval_jq_scalar(&dag_text, &ScalarValue::Null, small_cfg);
    assert!(
        matches!(
            dag_text_res.error.as_ref().map(|e| &e.kind),
            Some(JqEvalErrorKind::Memory | JqEvalErrorKind::Budget)
        ),
        "~jq:text DAG bomb must fail cleanly and be uncatchable, got {:?}",
        dag_text_res.error
    );

    let dag_sql = eng
        .compile_jq(r#"try (reduce range(40) as $i (1; [., .]) | ~sql{ SELECT 1 }) catch "caught""#)
        .unwrap();
    let dag_sql_res = eng.eval_jq_scalar(&dag_sql, &ScalarValue::Null, small_cfg);
    assert!(
        matches!(
            dag_sql_res.error.as_ref().map(|e| &e.kind),
            Some(JqEvalErrorKind::Memory | JqEvalErrorKind::Budget)
        ),
        "~sql DAG bomb must fail cleanly, got {:?}",
        dag_sql_res.error
    );

    let nested_budget = eng.compile_jq("~jq{ [range(10000)] }").unwrap();
    let nested_res = eng.eval_jq_scalar(
        &nested_budget,
        &ScalarValue::Null,
        JqRunConfig {
            max_steps: 500,
            ..JqRunConfig::default()
        },
    );
    assert_eq!(
        nested_res.error.as_ref().map(|e| &e.kind),
        Some(&JqEvalErrorKind::Budget),
        "nested ~jq must inherit caller JqRunConfig, got {:?}",
        nested_res.error
    );

    // Nested ~jq also inherits caller CancelToken via query_jq_table.
    {
        use stury::host::{InlineExecutor, NoopClock};
        use stury::lang::sql::TableSchema;
        use stury::model::columnar::LogicalType;
        use stury::ops::query::BatchTableSource;
        let _ = (EmbedRegistry::with_builtins(), RegistryEmbedHook::new);
        let src = std::sync::Arc::new(
            BatchTableSource::from_rows(
                TableSchema::from_pairs([("v", LogicalType::Int64)]),
                &[vec![ScalarValue::Int64(1)]],
            )
            .unwrap(),
        );
        let tbl_eng = QueryEngine::new().with_primary(src);
        let prog = tbl_eng.compile_jq("~jq{ [range(100000)] }").unwrap();
        let cancel = AtomicCancelToken::new();
        cancel.cancel();
        let res = tbl_eng.query_jq_table(
            &prog,
            JqRunConfig::default(),
            &InlineExecutor,
            &cancel,
            &NoopClock,
        );
        assert!(
            res.is_err()
                || matches!(
                    res.as_ref()
                        .ok()
                        .and_then(|r| r.error.as_ref())
                        .map(|e| &e.kind),
                    Some(JqEvalErrorKind::Cancelled)
                ),
            "nested ~jq must respect caller CancelToken, got {res:?}"
        );
    }

    // 9. Sub-quadratic `_strindices` (KMP) + bounded `eval_jq_index` on `(Array, Array)`.
    assert_eq!(eval_ok(r#""aaa""#, r#"indices("aa")"#), vec!["[0,1]"]);
    assert_eq!(eval_ok(r#""éaé""#, r#"indices("aé")"#), vec!["[1]"]);
    assert_eq!(eval_ok(r#""ééé""#, r#"indices("éé")"#), vec!["[0,1]"]);
    assert_eq!(
        eval_ok("null", r#"("a" * 500000) | indices(("a" * 250000) + "b")"#),
        vec!["[]"]
    );
    let (_, idx_mem) = eval_res(
        "null",
        r#"try (("a" * 100000) | indices("a")) catch "caught""#,
        JqRunConfig {
            max_mem_bytes: 256 * 1024,
            ..JqRunConfig::default()
        },
    );
    assert_eq!(
        idx_mem.as_ref().map(|e| &e.kind),
        Some(&JqEvalErrorKind::Memory),
        "expected Memory limit on huge _strindices output, got {idx_mem:?}"
    );
    for expr in [
        "reduce range(25) as $i (1; [., .]) as $dag | [range(500) | $dag] | .[[$dag]]",
        "reduce range(25) as $i (1; [., .]) as $dag | [range(500) | $dag] | .[[$dag]]?",
        "try ([range(40000) | 0] | .[([range(20000) | 0] + [1])]) catch \"caught\"",
    ] {
        let (_, err) = eval_res("null", expr, JqRunConfig::default());
        assert_eq!(
            err.as_ref().map(|e| &e.kind),
            Some(&JqEvalErrorKind::Budget),
            "expected uncatchable Budget error for `{expr}`, got {err:?}"
        );
    }
    let (_, arr_mem) = eval_res("null", "[range(20000) | 0] | .[[0]]", small_cfg);
    assert_eq!(
        arr_mem.as_ref().map(|e| &e.kind),
        Some(&JqEvalErrorKind::Memory),
        "expected Memory limit on array-needle eval_jq_index, got {arr_mem:?}"
    );
    for expr in [
        r#"("a" * 2000) | indices("a")"#,
        "[range(2000) | 0] | .[[0]]",
    ] {
        let p = compile_jq(expr).unwrap();
        let mut st = VmStore::new(b"");
        let cancel = AtomicCancelToken::new();
        cancel.cancel();
        let mut hk = JqRuntimeHooks {
            cancel: Some(&cancel),
            ..jq_test_hooks()
        };
        let out = eval_jq_program(
            &p.program,
            ValueHandle::NULL,
            &mut st,
            JqRunConfig::default(),
            &mut hk,
        );
        assert_eq!(
            out.error.as_ref().map(|e| &e.kind),
            Some(&JqEvalErrorKind::Cancelled),
            "expected Cancelled for `{expr}`"
        );
    }
}

#[test]
fn hybrid_projected_parallel_json_emit_parity_and_fallbacks() {
    use stury::engine::{BudgetPool, EngineConfig, EngineError};
    use stury::host::{ByteWrite, IoError, ThreadPoolExecutor};
    use stury::ir::PlanOp;
    use stury::ops::query::{NdjsonTableSource, QueryError, QueryOptions};

    struct VecByteWrite(Vec<u8>);
    impl ByteWrite for VecByteWrite {
        fn write(&mut self, buf: &[u8]) -> Result<usize, IoError> {
            self.0.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> Result<(), IoError> {
            Ok(())
        }
    }

    struct BrokenPipeWriter;
    impl ByteWrite for BrokenPipeWriter {
        fn write(&mut self, _buf: &[u8]) -> Result<usize, IoError> {
            Err(IoError::BrokenPipe)
        }
        fn flush(&mut self) -> Result<(), IoError> {
            Ok(())
        }
    }

    // 1. Column projection drops unreferenced `msg` in `PlanOp::Scan` and matches pure VM byte-for-byte
    //    across multi-threaded NDJSON execution.
    let mut ndjson = Vec::new();
    for i in 0..5_000i64 {
        let cat = i % 100;
        let val = ((i * 37) % 50000) as f64 / 100.0;
        let line = format!(
            "{{\"id\":{i},\"cat\":{cat},\"tag\":\"tag_{cat:02}\",\"val\":{val},\"msg\":\"unused_payload_padding_0123456789abcdef_{i}\"}}\n"
        );
        ndjson.extend_from_slice(line.as_bytes());
    }
    let filter = r#"select(.cat < 20 and .val > 100) | {id, tag, score: (.val + 1)}"#;
    let compiled_hybrid = compile_jq(filter).unwrap();
    let compiled_pure = compile_jq_with_options(
        filter,
        &JqCompileOptions {
            enable_hybrid_split: false,
            ..JqCompileOptions::default()
        },
    )
    .unwrap();
    let src_cols = vec![
        ("id".into(), LogicalType::Int64),
        ("cat".into(), LogicalType::Int64),
        ("tag".into(), LogicalType::Utf8),
        ("val".into(), LogicalType::Float64),
        ("msg".into(), LogicalType::Utf8),
    ];
    let (plan, _, _, is_obj) = compiled_hybrid
        .hybrid
        .as_ref()
        .unwrap()
        .prefix
        .build_plan_arena(&src_cols)
        .unwrap();
    assert!(is_obj);
    assert!(matches!(
        &plan.nodes()[0].op,
        PlanOp::Scan {
            projection: Some(cols),
            ..
        } if cols == &[0, 1, 2, 3]
    ));

    let src = Arc::new(NdjsonTableSource::from_bytes(ndjson).unwrap());
    let eng = QueryEngine::new().with_primary(src);
    let pool = ThreadPoolExecutor::new(4);

    let mut json_par = VecByteWrite(Vec::new());
    let out_par = eng
        .query_jq_table_into_json(
            &compiled_hybrid,
            JqRunConfig::default(),
            &pool,
            &NeverCancel,
            &NoopClock,
            &mut json_par,
        )
        .unwrap();
    assert!(out_par.used_hybrid_prefix);
    assert!(out_par.error.is_none());

    let mut json_pure = VecByteWrite(Vec::new());
    let out_pure = eng
        .query_jq_table_into_json(
            &compiled_pure,
            JqRunConfig::default(),
            &InlineExecutor,
            &NeverCancel,
            &NoopClock,
            &mut json_pure,
        )
        .unwrap();
    assert!(!out_pure.used_hybrid_prefix);
    assert_eq!(out_par.emitted, out_pure.emitted);
    assert_eq!(json_par.0, json_pure.0);

    // `query_jq_table` also matches pure VM with parallel projected execution.
    let tbl_par = eng
        .query_jq_table(
            &compiled_hybrid,
            JqRunConfig::default(),
            &pool,
            &NeverCancel,
            &NoopClock,
        )
        .unwrap();
    let tbl_pure = eng
        .query_jq_table(
            &compiled_pure,
            JqRunConfig::default(),
            &InlineExecutor,
            &NeverCancel,
            &NoopClock,
        )
        .unwrap();
    assert!(tbl_par.used_hybrid_prefix);
    assert_eq!(tbl_par.values, tbl_pure.values);

    // 2. Multi-batch overflow on batch 1 after clean batch 0: zero partial output corruption,
    //    transparent VM BigInt fallback.
    let ovf_schema = TableSchema::from_pairs([("x", LogicalType::Int64)]);
    let b0 = OwnedBatch {
        columns: vec![ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(vec![10]),
        )],
        sel: None,
        raw_len: 1,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let b1 = OwnedBatch {
        columns: vec![ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(vec![i64::MAX]),
        )],
        sel: None,
        raw_len: 1,
        batch_seq: 1,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let ovf_eng = QueryEngine::new().with_primary(Arc::new(BatchTableSource::new(
        ovf_schema,
        vec![b1.clone(), b0.clone()],
    )));
    let c_add = compile_jq("{a: (.x + 1)}").unwrap();
    let mut ovf_out = VecByteWrite(Vec::new());
    let ovf_res = ovf_eng
        .query_jq_table_into_json(
            &c_add,
            JqRunConfig::default(),
            &pool,
            &NeverCancel,
            &NoopClock,
            &mut ovf_out,
        )
        .unwrap();
    assert!(!ovf_res.used_hybrid_prefix);
    assert!(ovf_res.error.is_none());
    assert_eq!(
        String::from_utf8(ovf_out.0).unwrap(),
        "{\"a\":11}\n{\"a\":9223372036854775808}\n"
    );

    // 3. Outlier drift on later batch falls back cleanly with zero partial bytes leaked.
    let mut b1_drift = b1;
    b1_drift.columns[0] = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![42]));
    b1_drift.outlier_mask = Some(ValidityBitmap::all_valid(1));
    let drift_eng = QueryEngine::new().with_primary(Arc::new(BatchTableSource::new(
        TableSchema::from_pairs([("x", LogicalType::Int64)]),
        vec![b0, b1_drift],
    )));
    let mut drift_out = VecByteWrite(Vec::new());
    let drift_res = drift_eng
        .query_jq_table_into_json(
            &c_add,
            JqRunConfig::default(),
            &pool,
            &NeverCancel,
            &NoopClock,
            &mut drift_out,
        )
        .unwrap();
    assert!(!drift_res.used_hybrid_prefix);
    assert_eq!(
        String::from_utf8(drift_out.0).unwrap(),
        "{\"a\":11}\n{\"a\":43}\n"
    );

    // 4. Special values (-0.0, NaN, Infinity, escaping, null + 1, scalar exit_status, residual_tail).
    let special_schema = TableSchema::from_pairs([
        ("f", LogicalType::Float64),
        ("s", LogicalType::Utf8),
        ("b", LogicalType::Bool),
        ("n", LogicalType::Int64),
    ]);
    let special_rows = vec![
        vec![
            ScalarValue::Float64(-0.0),
            ScalarValue::Utf8("a\"b\\c\n\t\r\x08\x0c\x01é".into()),
            ScalarValue::Bool(true),
            ScalarValue::Null,
        ],
        vec![
            ScalarValue::Float64(f64::NAN),
            ScalarValue::Utf8("inf".into()),
            ScalarValue::Bool(false),
            ScalarValue::Int64(5),
        ],
        vec![
            ScalarValue::Float64(f64::INFINITY),
            ScalarValue::Utf8("int".into()),
            ScalarValue::Bool(false),
            ScalarValue::Int64(3),
        ],
    ];
    let sp_eng = QueryEngine::new().with_primary(Arc::new(
        BatchTableSource::from_rows(special_schema, &special_rows).unwrap(),
    ));
    let c_sp = compile_jq(r#"{f, s, b, plus: (.n + 1)}"#).unwrap();
    let mut sp_out = VecByteWrite(Vec::new());
    let sp_res = sp_eng
        .query_jq_table_into_json(
            &c_sp,
            JqRunConfig::default(),
            &InlineExecutor,
            &NeverCancel,
            &NoopClock,
            &mut sp_out,
        )
        .unwrap();
    assert!(sp_res.used_hybrid_prefix);
    assert_eq!(
        String::from_utf8(sp_out.0).unwrap(),
        concat!(
            "{\"f\":0,\"s\":\"a\\\"b\\\\c\\n\\t\\r\\b\\f\\u0001é\",\"b\":true,\"plus\":1}\n",
            "{\"f\":null,\"s\":\"inf\",\"b\":false,\"plus\":6}\n",
            "{\"f\":null,\"s\":\"int\",\"b\":false,\"plus\":4}\n",
        )
    );

    // Bare scalar projection exit_status: last value is `false` -> exit code 1; empty -> exit code 4.
    let c_bool = compile_jq(".b").unwrap();
    let mut b_out = VecByteWrite(Vec::new());
    let b_res = sp_eng
        .query_jq_table_into_json(
            &c_bool,
            JqRunConfig {
                exit_status: true,
                ..JqRunConfig::default()
            },
            &InlineExecutor,
            &NeverCancel,
            &NoopClock,
            &mut b_out,
        )
        .unwrap();
    assert!(b_res.used_hybrid_prefix);
    assert_eq!(b_res.exit_code, 1);
    assert_eq!(String::from_utf8(b_out.0).unwrap(), "true\nfalse\nfalse\n");

    let c_empty = compile_jq("select(.n > 999) | .b").unwrap();
    let mut e_out = VecByteWrite(Vec::new());
    let e_res = sp_eng
        .query_jq_table_into_json(
            &c_empty,
            JqRunConfig {
                exit_status: true,
                ..JqRunConfig::default()
            },
            &InlineExecutor,
            &NeverCancel,
            &NoopClock,
            &mut e_out,
        )
        .unwrap();
    assert!(e_res.used_hybrid_prefix);
    assert_eq!(e_res.exit_code, 4);
    assert!(e_out.0.is_empty());

    // Residual tail streaming via `query_jq_table_into_json`.
    let c_tail = compile_jq("select(.n > 0) | {n} | (.n * 10)").unwrap();
    let mut tail_out = VecByteWrite(Vec::new());
    let tail_res = sp_eng
        .query_jq_table_into_json(
            &c_tail,
            JqRunConfig::default(),
            &InlineExecutor,
            &NeverCancel,
            &NoopClock,
            &mut tail_out,
        )
        .unwrap();
    assert!(tail_res.used_hybrid_prefix);
    assert_eq!(String::from_utf8(tail_out.0).unwrap(), "50\n30\n");

    // 5. BrokenPipe, CancelToken, and BudgetPool enforcement.
    let bp_res = sp_eng
        .query_jq_table_into_json(
            &c_sp,
            JqRunConfig::default(),
            &InlineExecutor,
            &NeverCancel,
            &NoopClock,
            &mut BrokenPipeWriter,
        )
        .unwrap();
    assert!(bp_res.broken_pipe);
    assert!(bp_res.halted);

    let cancel = AtomicCancelToken::new();
    cancel.cancel();
    let mut c_out = VecByteWrite(Vec::new());
    let c_err = sp_eng.query_jq_table_into_json(
        &c_sp,
        JqRunConfig::default(),
        &InlineExecutor,
        &cancel,
        &NoopClock,
        &mut c_out,
    );
    assert!(matches!(
        c_err,
        Err(QueryError::Engine(EngineError::Cancelled))
    ));

    let tiny_pool = Arc::new(BudgetPool::new(16, None));
    let mut qopts = QueryOptions::default();
    qopts.engine = EngineConfig {
        budget_pool: Some(tiny_pool),
        memory_limit: 16,
        ..qopts.engine
    };
    let budget_eng = QueryEngine::new()
        .with_options(qopts)
        .with_primary(Arc::new(
            BatchTableSource::from_rows(
                TableSchema::from_pairs([("s", LogicalType::Utf8)]),
                &[vec![ScalarValue::Utf8(
                    "payload_exceeding_sixteen_bytes_budget_limit".into(),
                )]],
            )
            .unwrap(),
        ));
    let mut bud_out = VecByteWrite(Vec::new());
    let bud_err = budget_eng.query_jq_table_into_json(
        &compile_jq("{s}").unwrap(),
        JqRunConfig::default(),
        &InlineExecutor,
        &NeverCancel,
        &NoopClock,
        &mut bud_out,
    );
    assert!(matches!(
        bud_err,
        Err(QueryError::Engine(EngineError::OutOfMemory))
    ));
}

#[test]
fn hybrid_absent_order_u64_variant_and_xml_parity() {
    use stury::host::{ByteWrite, InlineExecutor, IoError, NeverCancel, NoopClock};
    use stury::ops::query::NdjsonTableSource;

    struct VecByteWrite(Vec<u8>);
    impl ByteWrite for VecByteWrite {
        fn write(&mut self, buf: &[u8]) -> Result<usize, IoError> {
            self.0.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> Result<(), IoError> {
            Ok(())
        }
    }

    // 1. Filter-only `select(...)` without projection must NOT engage `JsonEmitPipelineSink`
    //    (prevents fabricating absent keys as `null` or scrambling key order).
    let absent_ndjson = b"{\"a\":1,\"b\":2}\n{\"a\":3}\n".to_vec();
    let absent_eng = QueryEngine::new().with_primary(Arc::new(
        NdjsonTableSource::from_bytes(absent_ndjson).unwrap(),
    ));
    let c_sel = compile_jq("select(.a == 3)").unwrap();
    let mut out = VecByteWrite(Vec::new());
    assert!(
        absent_eng
            .try_query_jq_table_hybrid_into_json(
                &c_sel,
                JqRunConfig::default(),
                &InlineExecutor,
                &NeverCancel,
                &NoopClock,
                &mut out,
            )
            .unwrap()
            .is_none()
    );
    assert!(out.0.is_empty());
    let sel_res = absent_eng
        .query_jq_table_into_json(
            &c_sel,
            JqRunConfig::default(),
            &InlineExecutor,
            &NeverCancel,
            &NoopClock,
            &mut out,
        )
        .unwrap();
    assert!(!sel_res.used_hybrid_prefix);
    assert_eq!(String::from_utf8(out.0).unwrap(), "{\"a\":3}\n");

    // 2. Late field, late type change, non-object row, and >i64::MAX / >2^53 integers all return
    //    `Ok(None)` with zero partial bytes written from `try_query_jq_table_hybrid_into_json`.
    let mut drift_type = Vec::new();
    for _ in 0..100 {
        drift_type.extend_from_slice(b"{\"a\":1}\n");
    }
    drift_type.extend_from_slice(b"{\"a\":\"str\"}\n");
    let drift_eng = QueryEngine::new()
        .with_primary(Arc::new(NdjsonTableSource::from_bytes(drift_type).unwrap()));
    let mut d_out = VecByteWrite(Vec::new());
    assert!(
        drift_eng
            .try_query_jq_table_hybrid_into_json(
                &compile_jq(".a").unwrap(),
                JqRunConfig::default(),
                &InlineExecutor,
                &NeverCancel,
                &NoopClock,
                &mut d_out,
            )
            .unwrap()
            .is_none()
    );
    assert!(d_out.0.is_empty());

    let mut non_obj = Vec::new();
    for _ in 0..100 {
        non_obj.extend_from_slice(b"{\"a\":1}\n");
    }
    non_obj.extend_from_slice(b"[1,2,3]\n");
    let non_obj_eng =
        QueryEngine::new().with_primary(Arc::new(NdjsonTableSource::from_bytes(non_obj).unwrap()));
    let mut no_out = VecByteWrite(Vec::new());
    assert!(
        non_obj_eng
            .try_query_jq_table_hybrid_into_json(
                &compile_jq(".a").unwrap(),
                JqRunConfig::default(),
                &InlineExecutor,
                &NeverCancel,
                &NoopClock,
                &mut no_out,
            )
            .unwrap()
            .is_none()
    );
    assert!(no_out.0.is_empty());

    // u64 on line 1 and late u64 after Float64 both decline hybrid cleanly.
    for sample in [
        &b"{\"a\":18446744073709551615}\n"[..],
        &b"{\"a\":1.5}\n{\"a\":18446744073709551615}\n"[..],
    ] {
        let u_eng = QueryEngine::new().with_primary(Arc::new(
            NdjsonTableSource::from_bytes(sample.to_vec()).unwrap(),
        ));
        let mut u_out = VecByteWrite(Vec::new());
        assert!(
            u_eng
                .try_query_jq_table_hybrid_into_json(
                    &compile_jq(".a").unwrap(),
                    JqRunConfig::default(),
                    &InlineExecutor,
                    &NeverCancel,
                    &NoopClock,
                    &mut u_out,
                )
                .unwrap()
                .is_none()
        );
        assert!(u_out.0.is_empty());
    }

    // 3. Nested JSON object/array in NDJSON does NOT stack-overflow `query_jq_table_into_json`.
    let nested_eng = QueryEngine::new().with_primary(Arc::new(
        NdjsonTableSource::from_bytes(b"{\"a\":1,\"n\":{\"k\":1},\"arr\":[1,2]}\n".to_vec())
            .unwrap(),
    ));
    let mut n_out = VecByteWrite(Vec::new());
    let n_res = nested_eng
        .query_jq_table_into_json(
            &compile_jq("select(.a == 1)").unwrap(),
            JqRunConfig::default(),
            &InlineExecutor,
            &NeverCancel,
            &NoopClock,
            &mut n_out,
        )
        .unwrap();
    assert!(n_res.error.is_none());
    assert_eq!(
        String::from_utf8(n_out.0).unwrap(),
        "{\"a\":1,\"n\":{\"k\":1},\"arr\":[1,2]}\n"
    );

    // 4. `TreeTape::to_scalar(0)` on XML Document/Element preserves attributes and children.
    #[cfg(feature = "fmt-xml")]
    {
        let (tape, _) =
            stury::formats::xml::parse_xml_to_tape(br#"<root a="1"><b>hi</b><b>yo</b></root>"#)
                .unwrap();
        assert_eq!(
            tape.to_scalar(0),
            ScalarValue::Struct(vec![
                ("@a".into(), ScalarValue::Utf8("1".into())),
                (
                    "b".into(),
                    ScalarValue::List(vec![
                        ScalarValue::Utf8("hi".into()),
                        ScalarValue::Utf8("yo".into()),
                    ]),
                ),
            ])
        );
    }
}

#[cfg(feature = "query-peg")]
#[test]
fn hybrid_ndjson_regex_test_parity_escapes_flags_and_vm_fallbacks() {
    use stury::host::{
        ByteWrite, InlineExecutor, IoError, NeverCancel, NoopClock, ThreadPoolExecutor,
    };
    use stury::ops::query::NdjsonTableSource;

    struct VecByteWrite(Vec<u8>);
    impl ByteWrite for VecByteWrite {
        fn write(&mut self, buf: &[u8]) -> Result<usize, IoError> {
            self.0.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> Result<(), IoError> {
            Ok(())
        }
    }

    // 1. 1c-style `select(.msg | test("ERROR-[0-9]+")) | .id` across 1T and multi-threaded,
    //    including JSON `\u0045RROR-` escape soundness.
    let mut ndjson = Vec::new();
    let mut expected_cs = String::new();
    let mut expected_ci = String::new();
    for i in 0..300u64 {
        let line = match i % 6 {
            0 => format!("{{\"id\":{i},\"cat\":10,\"msg\":\"ERROR-{i:04}: disk full\"}}\n"),
            1 => format!("{{\"id\":{i},\"cat\":50,\"msg\":\"error-{i:04}: lowercase\"}}\n"),
            2 => format!("{{\"id\":{i},\"cat\":15,\"msg\":\"\\u0045RROR-{i:04}: escaped\"}}\n"),
            3 => format!("{{\"id\":{i},\"cat\":5,\"msg\":\"WARN-{i:04}: slow\"}}\n"),
            4 => format!("{{\"id\":{i},\"cat\":25,\"msg\":\"INFO-{i:04}: ok\"}}\n"),
            _ => format!("{{\"id\":{i},\"cat\":12,\"msg\":\"ErRoR-{i:04}: mixed\"}}\n"),
        };
        if matches!(i % 6, 0 | 2) {
            expected_cs.push_str(&format!("{i}\n"));
        }
        if matches!(i % 6, 0 | 1 | 2 | 5) {
            expected_ci.push_str(&format!("{i}\n"));
        }
        ndjson.extend_from_slice(line.as_bytes());
    }

    let pool = ThreadPoolExecutor::new(4);
    let eng =
        QueryEngine::new().with_primary(Arc::new(NdjsonTableSource::from_bytes(ndjson).unwrap()));

    for (flt, want) in [
        ("select(.msg | test(\"ERROR-[0-9]+\")) | .id", &expected_cs),
        (
            "select(.msg | test(\"ERROR-[0-9]+\"; \"i\")) | .id",
            &expected_ci,
        ),
    ] {
        let compiled = compile_jq(flt).unwrap();
        assert!(compiled.hybrid.is_some(), "expected hybrid split for {flt}");

        for exec in [&InlineExecutor as &dyn stury::host::Executor, &pool] {
            let mut out = VecByteWrite(Vec::new());
            let outcome = eng
                .try_query_jq_table_hybrid_into_json(
                    &compiled,
                    JqRunConfig::default(),
                    exec,
                    &NeverCancel,
                    &NoopClock,
                    &mut out,
                )
                .unwrap()
                .expect("hybrid json path must engage");
            assert!(outcome.used_hybrid_prefix);
            assert!(outcome.error.is_none());
            assert_eq!(String::from_utf8(out.0).unwrap(), *want);

            let tbl = eng
                .query_jq_table(
                    &compiled,
                    JqRunConfig::default(),
                    exec,
                    &NeverCancel,
                    &NoopClock,
                )
                .unwrap();
            assert!(tbl.used_hybrid_prefix);
            assert!(tbl.error.is_none());
            let tbl_text: String = tbl
                .values
                .iter()
                .map(|v| match v {
                    ScalarValue::Int64(n) => format!("{n}\n"),
                    other => panic!("expected Int64, got {other:?}"),
                })
                .collect();
            assert_eq!(tbl_text, *want);
        }
    }

    // Compound filter (`and` + object projection) and disjunction (`or`).
    let c_and = compile_jq("select(.cat < 20 and (.msg | test(\"ERROR-[0-9]+\"))) | {id}").unwrap();
    let mut out_and = VecByteWrite(Vec::new());
    let res_and = eng
        .try_query_jq_table_hybrid_into_json(
            &c_and,
            JqRunConfig::default(),
            &pool,
            &NeverCancel,
            &NoopClock,
            &mut out_and,
        )
        .unwrap()
        .expect("compound and regex hybrid must engage");
    assert!(res_and.used_hybrid_prefix);
    assert_eq!(res_and.emitted, 100);

    let c_or = compile_jq("select((.msg | test(\"^ERROR-\")) or (.msg | test(\"^WARN-\"))) | .id")
        .unwrap();
    let mut out_or = VecByteWrite(Vec::new());
    let res_or = eng
        .try_query_jq_table_hybrid_into_json(
            &c_or,
            JqRunConfig::default(),
            &pool,
            &NeverCancel,
            &NoopClock,
            &mut out_or,
        )
        .unwrap()
        .expect("disjunction regex hybrid must engage");
    assert!(res_or.used_hybrid_prefix);
    assert_eq!(res_or.emitted, 150);

    // 2. Non-string `.msg` (`null`, `123`, absent) after 100 valid rows MUST abort hybrid with
    //    zero bytes written and raise exact jq type error via VM fallback.
    let c_re = compile_jq("select(.msg | test(\"ERROR-[0-9]+\")) | .id").unwrap();
    for (bad_row, want_substr) in [
        (
            "{\"id\":999,\"msg\":null}\n",
            "null (null) cannot be matched, as it is not a string",
        ),
        (
            "{\"id\":999,\"msg\":123}\n",
            "number (123) cannot be matched, as it is not a string",
        ),
        (
            "{\"id\":999}\n",
            "null (null) cannot be matched, as it is not a string",
        ),
    ] {
        let mut payload = Vec::new();
        for i in 0..100u64 {
            payload.extend_from_slice(
                format!("{{\"id\":{i},\"msg\":\"INFO-{i:04}: ok\"}}\n").as_bytes(),
            );
        }
        payload.extend_from_slice(bad_row.as_bytes());
        let bad_eng = QueryEngine::new()
            .with_primary(Arc::new(NdjsonTableSource::from_bytes(payload).unwrap()));

        let mut try_out = VecByteWrite(Vec::new());
        assert!(
            bad_eng
                .try_query_jq_table_hybrid_into_json(
                    &c_re,
                    JqRunConfig::default(),
                    &pool,
                    &NeverCancel,
                    &NoopClock,
                    &mut try_out,
                )
                .unwrap()
                .is_none(),
            "hybrid must decline on non-string row {bad_row:?}"
        );
        assert!(
            try_out.0.is_empty(),
            "hybrid fallback must write zero partial bytes"
        );

        let mut full_out = VecByteWrite(Vec::new());
        let outcome = bad_eng
            .query_jq_table_into_json(
                &c_re,
                JqRunConfig::default(),
                &pool,
                &NeverCancel,
                &NoopClock,
                &mut full_out,
            )
            .unwrap();
        assert!(!outcome.used_hybrid_prefix);
        assert_eq!(outcome.exit_code, JqExitCode::Runtime.code());
        let err_msg = outcome.error.expect("must report jq type error").message;
        assert!(
            err_msg.contains(want_substr),
            "expected {want_substr:?} in {err_msg:?}"
        );
    }

    // 3. Unsupported Oniguruma backreference, lookaround, invalid flags, and `"n"` ignore-empty
    //    decline hybrid cleanly so VM handles them with exact semantics.
    for flt in [
        r#"select(.msg | test("([a-z])\\1")) | .id"#,
        r#"select(.msg | test("(?=ERROR)ERROR")) | .id"#,
        r#"select(.msg | test("ERROR-[0-9]+"; "z")) | .id"#,
        r#"select(.msg | test("a*"; "n")) | .id"#,
    ] {
        let c = compile_jq(flt).unwrap();
        let mut out = VecByteWrite(Vec::new());
        assert!(
            eng.try_query_jq_table_hybrid_into_json(
                &c,
                JqRunConfig::default(),
                &InlineExecutor,
                &NeverCancel,
                &NoopClock,
                &mut out,
            )
            .unwrap()
            .is_none(),
            "unsupported pattern/flag must decline hybrid: {flt}"
        );
        assert!(out.0.is_empty());
    }

    // Verify `"n"` (ignore empty matches) works accurately via VM fallback.
    let n_eng = QueryEngine::new().with_primary(Arc::new(
        NdjsonTableSource::from_bytes(
            b"{\"id\":1,\"msg\":\"bbb\"}\n{\"id\":2,\"msg\":\"aaa\"}\n".to_vec(),
        )
        .unwrap(),
    ));
    let mut n_out = VecByteWrite(Vec::new());
    let n_res = n_eng
        .query_jq_table_into_json(
            &compile_jq(r#"select(.msg | test("a*"; "n")) | .id"#).unwrap(),
            JqRunConfig::default(),
            &InlineExecutor,
            &NeverCancel,
            &NoopClock,
            &mut n_out,
        )
        .unwrap();
    assert!(n_res.error.is_none());
    assert_eq!(String::from_utf8(n_out.0).unwrap(), "2\n");
}

fn eval_jq_json_outputs(input_json: &str, expr: &str) -> Vec<String> {
    let prog = compile_jq(expr).unwrap().program;
    let mut store = VmStore::new(input_json.as_bytes());
    let h = parse_json_strict_to_handle(input_json.as_bytes(), &mut store).unwrap();
    let res =
        JqSession::new(&prog).eval_row(h, &mut store, JqRunConfig::default(), &mut jq_test_hooks());
    assert!(
        res.error.is_none(),
        "unexpected jq error for {input_json} | {expr}: {:?}",
        res.error
    );
    res.outputs
        .into_iter()
        .map(|o| handle_to_json(o, &store))
        .collect()
}

#[test]
fn jq_modify_lens_pathless_and_silent_try_parity() {
    // 1. Static pathless ModifyLens updates (`.a.b |= f`, `.[] |= f`, `.[i] |= f`, chained,
    //    `+=`/`-=`/`//=`, empty/deletion, null auto-vivification, dup keys, breaks, errors).
    let lens_ok: &[(&str, &str, &[&str])] = &[
        (
            r#"{"a":{"b":1},"c":9}"#,
            ".a.b |= . + 1",
            &[r#"{"a":{"b":2},"c":9}"#],
        ),
        (
            r#"{"a":{"b":1,"d":2}}"#,
            ".a.b |= empty",
            &[r#"{"a":{"d":2}}"#],
        ),
        ("{}", ".a.b |= empty", &["{}"]),
        ("null", ".a.b |= empty", &["null"]),
        (r#"{"a":null}"#, ".a.b |= empty", &[r#"{"a":null}"#]),
        ("null", ".a |= 1", &[r#"{"a":1}"#]),
        ("null", ".[2] |= 1", &["[null,null,1]"]),
        ("[1,2,3]", ".[] |= . + 10", &["[11,12,13]"]),
        (
            "[1,2,3,1]",
            ".[] |= if . == 1 then empty else . + 10 end",
            &["[12,13]"],
        ),
        ("[10,20,30]", ".[-1] |= . + 5", &["[10,20,35]"]),
        ("[10,20,30]", ".[-5] |= empty", &["[10,20,30]"]),
        (
            r#"{"x":1,"y":2}"#,
            ".[] |= if . == 1 then empty else . * 3 end",
            &[r#"{"y":6}"#],
        ),
        (
            r#"{"items":[{"score":1},{"score":5}]}"#,
            ".items[].score |= . + 1",
            &[r#"{"items":[{"score":2},{"score":6}]}"#],
        ),
        ("[[1,2],[3]]", ".[][] |= . * 2", &["[[2,4],[6]]"]),
        (r#"{"a":1,"a":2}"#, ".[] |= . + 10", &[r#"{"a":12}"#]),
        (
            r#"{"a":5}"#,
            ".a += 3 | .a -= 2 | .b //= 9",
            &[r#"{"a":6,"b":9}"#],
        ),
        (
            "[1,2,3]",
            "label $out | .[] |= if . == 2 then break $out else . + 10 end",
            &[],
        ),
        (
            r#"{"a":1}"#,
            r#"try (.a |= error("x")) catch ."#,
            &[r#""x""#],
        ),
        (r#"{"a":1}"#, r#"(.a |= error("x"))?"#, &[]),
        (
            "[1,2]",
            "try (.[-5] |= 1) catch .",
            &[r#""Out of bounds negative array index""#],
        ),
    ];
    for &(inp, expr, want) in lens_ok {
        let got = eval_jq_json_outputs(inp, expr);
        assert_eq!(got, want, "ModifyLens mismatch for {inp} | {expr}");
    }

    // `path(.a |= . + 1)` must still error (paused path expression).
    let prog = compile_jq("path(.a |= . + 1)").unwrap().program;
    let mut store = VmStore::new(br#"{"a":1}"#);
    let h = parse_json_strict_to_handle(br#"{"a":1}"#, &mut store).unwrap();
    let res =
        JqSession::new(&prog).eval_row(h, &mut store, JqRunConfig::default(), &mut jq_test_hooks());
    assert!(
        res.error.is_some(),
        "path(.a |= . + 1) must raise path error"
    );

    // 2. Zero-alloc silent `?` / `try` / `?//` AND nested `catch` message preservation.
    let try_cases: &[(&str, &str, &[&str])] = &[
        ("[1,2,3]", "[.[] | try .foo]", &["[]"]),
        ("[1,2,3]", "[.[] | (.foo)?]", &["[]"]),
        ("[1,2,3]", "[.[] | .foo?]", &["[]"]),
        (
            "1",
            "[try (try .foo catch .)]",
            &[r#"["Cannot index number with string (\"foo\")"]"#],
        ),
        (
            "1",
            r#"try (try error("a") catch error("b")) catch ."#,
            &[r#""b""#],
        ),
        ("1", r#"try (try error("a") catch . + "!")"#, &[r#""a!""#]),
        ("[1,2]", "try select(.a == 1)", &[]),
        (
            "[1,2]",
            "try select(.a == 1) catch .",
            &[r#""Cannot index array with string (\"a\")""#],
        ),
        (r#"{"a":1}"#, r#"1 as $x | (try error("boom")), $x"#, &["1"]),
        (r#"{"a":1}"#, r#"{"a": 1} | .a as {$x} ?// $y | $y"#, &["1"]),
    ];
    for &(inp, expr, want) in try_cases {
        let got = eval_jq_json_outputs(inp, expr);
        assert_eq!(got, want, "silent try mismatch for {inp} | {expr}");
    }
}

#[test]
fn jq_warm_reset_ndjson_loop_zero_alloc_parity() {
    let mut ndjson = Vec::new();
    for i in 0..50i64 {
        let line = format!(
            "{{\"id\":{i},\"cat\":{},\"val\":{},\"tag\":\"long_tag_prefix_{i:06}\",\"nested\":{{\"k\":{}}}}}\n",
            i % 30,
            50 + i * 5,
            i * 2
        );
        ndjson.extend_from_slice(line.as_bytes());
    }

    // Exercise warm-reset across filter+project (`SelectField` + `MakeObject` + >12B chunk string),
    // `.` passthrough (`LINE_TAPE_ID` direct JSON serialization), and `ModifyLens` on `LINE_TAPE_ID`.
    for expr in [
        "select(.cat < 20 and .val > 100) | {id: .id, tag: .tag, score: (.val + 1)}",
        ".",
        ".nested.k |= . + 1",
    ] {
        let prog = compile_jq(expr).unwrap().program;
        let mut store = VmStore::new(&ndjson);
        let mut session = JqSession::new(&prog);
        let wm = session.prepare(&mut store);
        let cfg = JqRunConfig::default();
        let mut hooks = jq_test_hooks();
        let mut outs = Vec::with_capacity(4);
        let mut warm_buf = Vec::new();

        let mut pos = 0;
        while pos < ndjson.len() {
            let end = ndjson[pos..]
                .iter()
                .position(|&b| b == b'\n')
                .map_or(ndjson.len(), |r| pos + r);
            let line = &ndjson[pos..end];
            pos = (end + 1).min(ndjson.len());
            if line.is_empty() {
                continue;
            }
            store.reset_row_keeping_consts(wm);
            let h = QueryEngine::parse_json_line_into_tape(line, &mut store).unwrap();
            session
                .eval_row_into(h, &mut store, cfg, &mut hooks, &mut outs)
                .unwrap();
            for &oh in &outs {
                stury::engine::vm::write_handle_json_into(oh, &store, &mut warm_buf);
                warm_buf.push(b'\n');
            }
        }

        // Compare byte-for-byte against fresh per-line evaluation.
        let mut expected = Vec::new();
        for line in core::str::from_utf8(&ndjson).unwrap().lines() {
            for s in eval_jq_json_outputs(line, expr) {
                expected.extend_from_slice(s.as_bytes());
                expected.push(b'\n');
            }
        }
        assert_eq!(
            String::from_utf8(warm_buf).unwrap(),
            String::from_utf8(expected).unwrap(),
            "warm-reset NDJSON mismatch for {expr}"
        );

        // Verify parse error resets line state cleanly and subsequent valid line succeeds.
        store.reset_row_keeping_consts(wm);
        assert!(QueryEngine::parse_json_line_into_tape(b"{bad json", &mut store).is_err());
        let first_end = ndjson.iter().position(|&b| b == b'\n').unwrap();
        let h_ok =
            QueryEngine::parse_json_line_into_tape(&ndjson[..first_end], &mut store).unwrap();
        session
            .eval_row_into(h_ok, &mut store, cfg, &mut hooks, &mut outs)
            .unwrap();
    }
}

#[test]
fn hybrid_regex_leading_literal_char_class_alternation() {
    use stury::host::{ByteWrite, IoError};
    use stury::ops::query::NdjsonTableSource;
    struct VecByteWrite(Vec<u8>);
    impl ByteWrite for VecByteWrite {
        fn write(&mut self, buf: &[u8]) -> Result<usize, IoError> {
            self.0.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> Result<(), IoError> {
            Ok(())
        }
    }
    // Oniguruma leading `]`, negated `[^]...]`, nested `[[a]...]`, and POSIX
    // `[:...:]` inside character classes containing `(` before top-level `|`: prefilter must
    // NOT extract `"foo"` as a required leading literal and drop `"bar"`!
    let ndjson = b"{\"s\":\"bar\"}\n{\"s\":\"foo]\"}\n{\"s\":\"foo(\"}\n{\"s\":\"fooa\"}\n{\"s\":\"other\"}\n";
    let eng = QueryEngine::new().with_primary(Arc::new(
        NdjsonTableSource::from_bytes(ndjson.to_vec()).unwrap(),
    ));
    for (pat, want_lines) in [
        (r#"foo[](]|bar"#, "\"bar\"\n\"foo]\"\n\"foo(\"\n"),
        (r#"foo[[a](]|bar"#, "\"bar\"\n\"foo(\"\n\"fooa\"\n"),
        (r#"foo[^](]|bar"#, "\"bar\"\n\"fooa\"\n"),
        (r#"foo[[:alpha:](]|bar"#, "\"bar\"\n\"foo(\"\n\"fooa\"\n"),
    ] {
        let flt = format!(r#"select(.s | test("{pat}")) | .s"#);
        let c = compile_jq(&flt).unwrap();

        let mut out_json = VecByteWrite(Vec::new());
        let res_json = eng
            .query_jq_table_into_json(
                &c,
                JqRunConfig::default(),
                &InlineExecutor,
                &NeverCancel,
                &NoopClock,
                &mut out_json,
            )
            .unwrap();
        assert!(
            res_json.error.is_none(),
            "error for {pat}: {:?}",
            res_json.error
        );
        assert_eq!(
            String::from_utf8(out_json.0).unwrap(),
            want_lines,
            "query_jq_table_into_json dropped alternation branch for {pat}"
        );

        let res_tbl = eng
            .query_jq_table(
                &c,
                JqRunConfig::default(),
                &InlineExecutor,
                &NeverCancel,
                &NoopClock,
            )
            .unwrap();
        assert!(res_tbl.error.is_none());
        let tbl_lines: String = res_tbl
            .values
            .into_iter()
            .map(|v| match v {
                ScalarValue::Utf8(s) => format!("\"{s}\"\n"),
                other => panic!("unexpected scalar {other:?}"),
            })
            .collect();
        assert_eq!(tbl_lines, want_lines, "query_jq_table mismatch for {pat}");
    }
}

#[test]
fn jq_line_tape_has_and_by_builtins() {
    let cases: &[(&[u8], &str, &[&str])] = &[
        (br#"{"a":1,"b":2}"#, r#"has("a")"#, &["true"]),
        (br#"{"a":1,"b":2}"#, r#"has("z")"#, &["false"]),
        (
            br#"[{"a":3},{"a":1},{"a":2}]"#,
            "sort_by(.a)",
            &[r#"[{"a":1},{"a":2},{"a":3}]"#],
        ),
        (
            br#"[{"a":3},{"a":1},{"a":2}]"#,
            "min_by(.a)",
            &[r#"{"a":1}"#],
        ),
        (
            br#"[{"a":3},{"a":1},{"a":2}]"#,
            "max_by(.a)",
            &[r#"{"a":3}"#],
        ),
        (
            br#"[{"a":2,"id":1},{"a":1,"id":2},{"a":2,"id":3}]"#,
            "unique_by(.a)",
            &[r#"[{"a":1,"id":2},{"a":2,"id":1}]"#],
        ),
        (
            br#"[{"a":2,"id":1},{"a":1,"id":2},{"a":2,"id":3}]"#,
            "group_by(.a)",
            &[r#"[[{"a":1,"id":2}],[{"a":2,"id":1},{"a":2,"id":3}]]"#],
        ),
        (br#"{"a":1,"b":2}"#, ".a = 99", &[r#"{"a":99,"b":2}"#]),
        (br#"{"a":1,"b":2}"#, ".[]", &["1", "2"]),
        (br#"[10,20,30]"#, ".[]", &["10", "20", "30"]),
    ];

    for &(line, expr, want) in cases {
        let prog = compile_jq(expr).unwrap().program;
        // Borrow `line` from `store`'s `chunk_src` so `parse_json_line_into_tape` returns a
        // `LINE_TAPE_ID` (`u32::MAX`) handle.
        let mut store = VmStore::new(line);
        let mut session = JqSession::new(&prog);
        let wm = session.prepare(&mut store);
        let cfg = JqRunConfig::default();
        let mut hooks = jq_test_hooks();
        let mut outs = Vec::new();
        for _ in 0..2 {
            assert!(store.reset_row_keeping_consts(wm));
            let h = QueryEngine::parse_json_line_into_tape(line, &mut store).unwrap();
            assert_eq!(h.as_tree_node(), Some((u32::MAX, 0)));
            session
                .eval_row_into(h, &mut store, cfg, &mut hooks, &mut outs)
                .unwrap();
            let got: Vec<String> = outs.iter().map(|&v| handle_to_json(v, &store)).collect();
            let want_vec: Vec<String> = want.iter().map(|s| (*s).to_string()).collect();
            assert_eq!(got, want_vec, "LINE_TAPE_ID mismatch for {expr}");
        }
    }
}

#[test]
fn jq_warm_reset_mid_row_compaction_preserves_consts() {
    // Repro 3b: long const key/string across 2+ rows when mid-row compaction runs on Row 1.
    let expr_str = r#"{"long_constant_key_name": "LONG_CONST_STRING_MUST_SURVIVE"}"#;
    let prog_str = compile_jq(expr_str).unwrap().program;
    let mut store = VmStore::new(b"{}");
    let mut session = JqSession::new(&prog_str);
    let wm = session.prepare(&mut store);
    let cfg = JqRunConfig {
        max_mem_bytes: 16 * 1024,
        ..JqRunConfig::default()
    };
    let mut hooks = jq_test_hooks();
    let mut outs = Vec::new();

    // Row 1: allocate scratch garbage so `check_mem` triggers `compact_store` mid-row.
    assert!(store.reset_row_keeping_consts(wm));
    let pad = "P".repeat(20 * 1024);
    let _garbage = store.alloc_owned_str(pad.as_bytes());
    let row1_in = store.alloc_owned_str(b"row1_input_longer_than_12_bytes");
    session
        .eval_row_into(row1_in, &mut store, cfg, &mut hooks, &mut outs)
        .unwrap();
    assert!(
        store.compactions_run > 0,
        "expected Row 1 to trigger mid-row compaction"
    );
    assert_eq!(
        handle_to_json(outs[0], &store),
        r#"{"long_constant_key_name":"LONG_CONST_STRING_MUST_SURVIVE"}"#
    );

    // Row 2 & Row 3 without refreshing `wm`: `reset_row_keeping_consts` returns `false`, safely
    // clears, and `JqSession` automatically re-interns constants without corruption.
    for row_idx in 2..=3 {
        assert!(!store.reset_row_keeping_consts(wm));
        let row_in = store.alloc_owned_str(format!("row{row_idx}_input_longer_than_12").as_bytes());
        session
            .eval_row_into(row_in, &mut store, cfg, &mut hooks, &mut outs)
            .unwrap();
        assert_eq!(
            handle_to_json(outs[0], &store),
            r#"{"long_constant_key_name":"LONG_CONST_STRING_MUST_SURVIVE"}"#,
            "const strings corrupted on row {row_idx} after mid-row compaction"
        );
    }

    // Refreshing `wm` after `false` restores the O(1) fast path.
    assert!(!store.reset_row_keeping_consts(wm));
    let wm2 = session.prepare(&mut store);
    assert!(store.reset_row_keeping_consts(wm2));
    let row4_in = QueryEngine::parse_json_line_into_tape(b"{}", &mut store).unwrap();
    session
        .eval_row_into(row4_in, &mut store, cfg, &mut hooks, &mut outs)
        .unwrap();
    assert_eq!(
        handle_to_json(outs[0], &store),
        r#"{"long_constant_key_name":"LONG_CONST_STRING_MUST_SURVIVE"}"#
    );

    // Repro 4: const arena container `[]` must NOT alias Row 2's arena-backed input `[9,8,7]`
    // after mid-row compaction shifts slots on Row 1.
    let prog_arr = compile_jq("{input: ., const_empty_arr: []}")
        .unwrap()
        .program;
    let mut store = VmStore::new(b"");
    let mut session = JqSession::new(&prog_arr);
    let wm = session.prepare(&mut store);
    assert!(store.reset_row_keeping_consts(wm));
    let _garbage = store.alloc_owned_str(pad.as_bytes());
    let arr1 = store.alloc_array(vec![
        ValueHandle::from_i64(9),
        ValueHandle::from_i64(8),
        ValueHandle::from_i64(7),
    ]);
    session
        .eval_row_into(arr1, &mut store, cfg, &mut hooks, &mut outs)
        .unwrap();
    assert!(store.compactions_run > 0);
    assert_eq!(
        handle_to_json(outs[0], &store),
        r#"{"input":[9,8,7],"const_empty_arr":[]}"#
    );

    assert!(!store.reset_row_keeping_consts(wm));
    let arr2 = store.alloc_array(vec![
        ValueHandle::from_i64(9),
        ValueHandle::from_i64(8),
        ValueHandle::from_i64(7),
    ]);
    session
        .eval_row_into(arr2, &mut store, cfg, &mut hooks, &mut outs)
        .unwrap();
    assert_eq!(
        handle_to_json(outs[0], &store),
        r#"{"input":[9,8,7],"const_empty_arr":[]}"#,
        "const `[]` aliased Row 2's input array after compaction"
    );
}

#[test]
fn jq_warm_reset_env_and_globals_no_uaf() {
    let prog = compile_jq(r#"{fresh_obj: {leaked: "from_row_2"}, env: $ENV}"#)
        .unwrap()
        .program;
    let cfg = JqRunConfig::default();
    let mut hooks = jq_test_hooks();
    hooks.env.insert("APP_MODE".to_string(), "prod".to_string());
    let want = r#"{"fresh_obj":{"leaked":"from_row_2"},"env":{"APP_MODE":"prod"}}"#;

    // Path A: `prepare(&mut store)` (globals initialized lazily on Row 1 above `wm`).
    {
        let mut store = VmStore::new(b"{}");
        let mut session = JqSession::new(&prog);
        let wm = session.prepare(&mut store);
        let mut outs = Vec::new();
        for row in 1..=3 {
            assert!(store.reset_row_keeping_consts(wm));
            let h = QueryEngine::parse_json_line_into_tape(b"{}", &mut store).unwrap();
            session
                .eval_row_into(h, &mut store, cfg, &mut hooks, &mut outs)
                .unwrap();
            assert_eq!(
                handle_to_json(outs[0], &store),
                want,
                "prepare() $ENV UAF/aliasing on row {row}"
            );
        }
    }

    // Path B: `prepare_with_hooks(&mut store, &hooks)` (globals sealed below `wm`), including
    // recovery if mid-row compaction invalidates `wm`.
    {
        let mut store = VmStore::new(b"{}");
        let mut session = JqSession::new(&prog);
        let wm = session.prepare_with_hooks(&mut store, &hooks);
        let mut outs = Vec::new();
        for row in 1..=3 {
            assert!(store.reset_row_keeping_consts(wm));
            let h = QueryEngine::parse_json_line_into_tape(b"{}", &mut store).unwrap();
            session
                .eval_row_into(h, &mut store, cfg, &mut hooks, &mut outs)
                .unwrap();
            assert_eq!(
                handle_to_json(outs[0], &store),
                want,
                "prepare_with_hooks() $ENV mismatch on row {row}"
            );
        }

        // Force mid-row compaction and verify next row still sees real `$ENV`.
        let compact_cfg = JqRunConfig {
            max_mem_bytes: 16 * 1024,
            ..JqRunConfig::default()
        };
        assert!(store.reset_row_keeping_consts(wm));
        let _garbage = store.alloc_owned_str("G".repeat(20 * 1024).as_bytes());
        let h = QueryEngine::parse_json_line_into_tape(b"{}", &mut store).unwrap();
        session
            .eval_row_into(h, &mut store, compact_cfg, &mut hooks, &mut outs)
            .unwrap();
        assert!(store.compactions_run > 0);
        assert_eq!(handle_to_json(outs[0], &store), want);

        assert!(!store.reset_row_keeping_consts(wm));
        let h2 = QueryEngine::parse_json_line_into_tape(b"{}", &mut store).unwrap();
        session
            .eval_row_into(h2, &mut store, cfg, &mut hooks, &mut outs)
            .unwrap();
        assert_eq!(handle_to_json(outs[0], &store), want);
    }

    // Path C: module data `global_inits` across Row 1..3 under both `prepare()` and
    // `prepare_with_hooks()`.
    {
        let mut files = HashMap::new();
        files.insert("/m/cfg.json".into(), r#"{"version":42}"#.into());
        let mem = MemLoader(files);
        let mopts = JqCompileOptions {
            search_paths: &["/m"],
            loader: Some(&mem),
            ..JqCompileOptions::default()
        };
        let mprog = compile_jq_with_options(
            r#"import "cfg" as $cfg; {fresh_arr: [7, 8], data: $cfg}"#,
            &mopts,
        )
        .unwrap()
        .program;
        let mwant = r#"{"fresh_arr":[7,8],"data":[{"version":42}]}"#;
        for use_hooks in [false, true] {
            let mut store = VmStore::new(b"{}");
            let mut session = JqSession::new(&mprog);
            let wm = if use_hooks {
                session.prepare_with_hooks(&mut store, &hooks)
            } else {
                session.prepare(&mut store)
            };
            let mut outs = Vec::new();
            for row in 1..=3 {
                assert!(store.reset_row_keeping_consts(wm));
                let h = QueryEngine::parse_json_line_into_tape(b"{}", &mut store).unwrap();
                session
                    .eval_row_into(h, &mut store, cfg, &mut hooks, &mut outs)
                    .unwrap();
                assert_eq!(
                    handle_to_json(outs[0], &store),
                    mwant,
                    "module global_inits UAF/aliasing on row {row} (use_hooks={use_hooks})"
                );
            }
        }
    }
}

#[test]
fn jq_warm_reset_large_scratch_flush_no_leak() {
    let expr = r#"{"const_key_longer_than_12": "const_val_longer_than_12", "row": .}"#;
    let prog = compile_jq(expr).unwrap().program;
    let line = br#"{"n":1}"#;
    let mut store = VmStore::new(line);
    let mut session = JqSession::new(&prog);
    let wm = session.prepare(&mut store);
    let const_scratch = store.scratch_bytes();
    let const_bufs = store.buffers.len();
    assert!(const_scratch > 0, "expected sealed const string bytes");
    assert_eq!(
        store.buffers[const_bufs - 1].as_slice().len(),
        const_scratch,
        "const strings must live in their own tight sealed buffer"
    );

    // Row 1: allocate > 3 MB of scratch so `active_scratch` flushes past 2 MB `MAX_SCRATCH_GROW_CAP`.
    let chunk = vec![b'x'; 100 * 1024];
    for _ in 0..35 {
        let _ = store.alloc_owned_str(&chunk);
    }
    assert!(
        store.buffers.len() > const_bufs + 1,
        "expected mid-row scratch flush into extra buffers"
    );

    assert!(store.reset_row_keeping_consts(wm));
    assert_eq!(
        store.scratch_bytes(),
        const_scratch,
        "reset_row_keeping_consts leaked flushed scratch bytes"
    );
    assert_eq!(
        store.buffers[const_bufs - 1].as_slice().len(),
        const_scratch,
        "Row 1 scratch bytes leaked into sealed const buffer"
    );
    assert!(
        store.buffers.len() <= const_bufs + 1,
        "flushed per-row scratch buffers were not truncated (len={}, const_bufs={const_bufs})",
        store.buffers.len()
    );

    // Subsequent rows reuse the single per-row scratch slab with constant `buffers.len()` and
    // intact const strings.
    let cfg = JqRunConfig::default();
    let mut hooks = jq_test_hooks();
    let mut outs = Vec::new();
    for _ in 0..5 {
        let _ = store.alloc_owned_str(b"per_row_scratch_string_longer_than_12");
        let h = QueryEngine::parse_json_line_into_tape(line, &mut store).unwrap();
        session
            .eval_row_into(h, &mut store, cfg, &mut hooks, &mut outs)
            .unwrap();
        assert_eq!(
            handle_to_json(outs[0], &store),
            r#"{"const_key_longer_than_12":"const_val_longer_than_12","row":{"n":1}}"#
        );
        assert!(store.reset_row_keeping_consts(wm));
        assert_eq!(store.scratch_bytes(), const_scratch);
        assert_eq!(store.buffers.len(), const_bufs + 1);
    }
}

#[test]
fn jq_json_ser_max_out_bytes_single_entry_and_scalar() {
    use stury::engine::vm::write_handle_json_checked;

    let mut store = VmStore::new(b"");
    let big_str = store.alloc_owned_str("x".repeat(100_000).as_bytes());
    let k = store.alloc_owned_str(b"k");
    let obj = store.alloc_object(vec![(k, big_str)]);
    let arr = store.alloc_array(vec![big_str]);

    for (label, h) in [
        ("single-entry object", obj),
        ("single-entry array", arr),
        ("top-level scalar string", big_str),
    ] {
        let mut out = String::new();
        let res = write_handle_json_checked(h, &store, &mut out, 1024, usize::MAX, None);
        assert!(
            res.is_err(),
            "{label} bypassed max_out_bytes=1024 (len={})",
            out.len()
        );
    }

    // Also verify `TreeNode` (`LINE_TAPE_ID`) top-level large string & single-entry object.
    let big_json = format!(r#"{{"k":"{}"}}"#, "x".repeat(100_000));
    let mut tree_store = VmStore::new(big_json.as_bytes());
    let th = QueryEngine::parse_json_line_into_tape(big_json.as_bytes(), &mut tree_store).unwrap();
    let mut out = String::new();
    assert!(write_handle_json_checked(th, &tree_store, &mut out, 1024, usize::MAX, None).is_err());

    // Exact boundary: `{"k":"abcd"}` is 12 bytes.
    let small_v = store.alloc_owned_str(b"abcd");
    let small_obj = store.alloc_object(vec![(k, small_v)]);
    let mut ok_out = String::new();
    assert!(
        write_handle_json_checked(small_obj, &store, &mut ok_out, 12, usize::MAX, None).is_ok()
    );
    assert_eq!(ok_out, r#"{"k":"abcd"}"#);
    let mut err_out = String::new();
    assert!(
        write_handle_json_checked(small_obj, &store, &mut err_out, 11, usize::MAX, None).is_err()
    );
}

#[test]
fn mid_row_compaction_preserves_hooks_vars_extra_inputs_and_col_keys() {
    use stury::host::{ByteWrite, IoError};

    struct VecByteWrite(Vec<u8>);
    impl ByteWrite for VecByteWrite {
        fn write(&mut self, buf: &[u8]) -> Result<usize, IoError> {
            self.0.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> Result<(), IoError> {
            Ok(())
        }
    }

    let filter = r#"(reduce range(0; 150) as $k ([]; [($k|tostring) + ("Z"*200)])) as $junk | {id: .row_identifier_col, txt: .payload_text_column, v: $myvar, o: $myobj, keys: keys}"#;
    let compiled = compile_jq_with_options(
        filter,
        &JqCompileOptions {
            variables: &["myvar", "myobj"],
            ..JqCompileOptions::default()
        },
    )
    .unwrap();

    let schema = TableSchema::from_pairs([
        ("row_identifier_col", LogicalType::Int64),
        ("payload_text_column", LogicalType::Utf8),
    ]);
    let rows = vec![
        vec![
            ScalarValue::Int64(0),
            ScalarValue::Utf8("row_zero_payload".into()),
        ],
        vec![
            ScalarValue::Int64(1),
            ScalarValue::Utf8("row_one_payload".into()),
        ],
        vec![
            ScalarValue::Int64(2),
            ScalarValue::Utf8("row_two_payload".into()),
        ],
    ];
    let src = Arc::new(BatchTableSource::from_rows(schema, &rows).unwrap());
    let myvar_val = ScalarValue::Utf8("PARAM_STRING_MUST_SURVIVE_COMPACTION_999".into());
    let myobj_val = ScalarValue::Struct(vec![(
        "nested_key".into(),
        ScalarValue::Utf8("PARAM_OBJ_MUST_SURVIVE".into()),
    )]);
    let eng = QueryEngine::new()
        .with_primary(src)
        .with_param("myvar", myvar_val.clone())
        .with_param("myobj", myobj_val.clone());

    let cfg = JqRunConfig {
        max_mem_bytes: 16_384,
        ..JqRunConfig::default()
    };

    let expected_row = |id: i64, txt: &str| {
        ScalarValue::Struct(vec![
            ("id".into(), ScalarValue::Int64(id)),
            ("txt".into(), ScalarValue::Utf8(txt.into())),
            ("v".into(), myvar_val.clone()),
            ("o".into(), myobj_val.clone()),
            (
                "keys".into(),
                ScalarValue::List(vec![
                    ScalarValue::Utf8("payload_text_column".into()),
                    ScalarValue::Utf8("row_identifier_col".into()),
                ]),
            ),
        ])
    };
    let expected = vec![
        expected_row(0, "row_zero_payload"),
        expected_row(1, "row_one_payload"),
        expected_row(2, "row_two_payload"),
    ];

    // 1. `QueryEngine::query_jq_table` (exercises `drive_batch_session` + `col_keys` + `hooks.vars`).
    let res = eng
        .query_jq_table(&compiled, cfg, &InlineExecutor, &NeverCancel, &NoopClock)
        .unwrap();
    assert!(res.error.is_none(), "unexpected error: {:?}", res.error);
    assert_eq!(res.values, expected);

    // 2. `QueryEngine::query_jq_table_into_json` (exercises `drive_batch_session` + `eval_jq_stream`).
    let mut json_out = VecByteWrite(Vec::new());
    let stream_res = eng
        .query_jq_table_into_json(
            &compiled,
            cfg,
            &InlineExecutor,
            &NeverCancel,
            &NoopClock,
            &mut json_out,
        )
        .unwrap();
    assert!(
        stream_res.error.is_none(),
        "unexpected stream error: {:?}",
        stream_res.error
    );
    let lines: Vec<&str> = std::str::from_utf8(&json_out.0).unwrap().lines().collect();
    assert_eq!(lines.len(), 3);
    for (idx, payload) in [
        (0, "row_zero_payload"),
        (1, "row_one_payload"),
        (2, "row_two_payload"),
    ] {
        assert_eq!(
            lines[idx],
            format!(
                r#"{{"id":{idx},"txt":"{payload}","v":"PARAM_STRING_MUST_SURVIVE_COMPACTION_999","o":{{"nested_key":"PARAM_OBJ_MUST_SURVIVE"}},"keys":["payload_text_column","row_identifier_col"]}}"#
            )
        );
    }

    // 3. Direct `JqSession::eval_row` & `QueryEngine::eval_jq_stream` with `hooks.vars` and
    //    `hooks.extra_inputs` surviving mid-row compaction across all 3 rows.
    let direct_filter = r#"(reduce range(0; 150) as $k ([]; [($k|tostring) + ("Z"*200)])) as $junk | {row: ., v: $myvar, o: $myobj, extra: input}"#;
    let direct_compiled = compile_jq_with_options(
        direct_filter,
        &JqCompileOptions {
            variables: &["myvar", "myobj"],
            ..JqCompileOptions::default()
        },
    )
    .unwrap();

    for use_stream in [false, true] {
        let mut store = VmStore::new(b"");
        let mut session = JqSession::new(&direct_compiled.program);
        let mut hooks = jq_test_hooks();
        hooks.vars.insert(
            "myvar".into(),
            store.alloc_owned_str(b"PARAM_STRING_MUST_SURVIVE_COMPACTION_999"),
        );
        hooks
            .vars
            .insert("myobj".into(), store.from_scalar(&myobj_val));
        let extra_h = store.alloc_owned_str(b"EXTRA_INPUT_MUST_SURVIVE_COMPACTION_777");
        hooks.extra_inputs.push(extra_h);

        let stream_eng = QueryEngine::new();
        for row_i in 0..3i64 {
            let row_h = ValueHandle::from_i64(row_i);
            let want = format!(
                r#"{{"row":{row_i},"v":"PARAM_STRING_MUST_SURVIVE_COMPACTION_999","o":{{"nested_key":"PARAM_OBJ_MUST_SURVIVE"}},"extra":"EXTRA_INPUT_MUST_SURVIVE_COMPACTION_777"}}"#
            );
            if use_stream {
                let mut got = Vec::new();
                let out = stream_eng.eval_jq_stream(
                    &mut session,
                    row_h,
                    &mut store,
                    cfg,
                    &mut hooks,
                    16,
                    |vh, st| {
                        got.push(handle_to_json(vh, st));
                        Ok(())
                    },
                );
                assert!(
                    out.error.is_none(),
                    "eval_jq_stream row {row_i} failed: {:?}",
                    out.error
                );
                assert_eq!(got, vec![want]);
            } else {
                let out = session.eval_row(row_h, &mut store, cfg, &mut hooks);
                assert!(
                    out.error.is_none(),
                    "eval_row row {row_i} failed: {:?}",
                    out.error
                );
                assert_eq!(out.outputs.len(), 1);
                assert_eq!(handle_to_json(out.outputs[0], &store), want);
            }
        }
        assert!(
            store.compactions_run >= 1,
            "expected mid-row compaction to run (use_stream={use_stream})"
        );
    }
}

#[test]
fn jq_tape_field_order_fast_paths_match_arena_array_semantics() {
    // Compare direct TreeNode JSON array (TapeView fast path) vs `map(.)` (ArenaArr general path)
    // across group_by, unique_by, sort_by (full + top-k), min_by, max_by, and fused field folds.
    let inputs: &[(&str, &str)] = &[
        (
            "str_keys_and_folds",
            r#"[
                {"cat":"category_beta_long","val":10,"id":0},
                {"cat":"category_alpha_long","val":2.5,"id":1},
                {"cat":"category_beta_long","val":30,"id":2},
                {"cat":"","val":5,"id":3},
                {"cat":"category_alpha_long","val":7.5,"id":4},
                {"cat":"café","val":1,"id":5}
            ]"#,
        ),
        (
            "int_keys_stability",
            r#"[
                {"k":3,"v":10,"id":0},
                {"k":-5,"v":20,"id":1},
                {"k":3,"v":30,"id":2},
                {"k":0,"v":40,"id":3},
                {"k":-5,"v":50,"id":4}
            ]"#,
        ),
        (
            "float_and_mixed_keys",
            r#"[
                {"k":2.5,"v":1,"id":0},
                {"k":-0.0,"v":2,"id":1},
                {"k":0,"v":3,"id":2},
                {"k":1.25,"v":4,"id":3}
            ]"#,
        ),
        (
            "escaped_and_missing_keys_fallback",
            r#"[
                {"cat":"a\nb","val":1},
                {"cat":"a\nb","val":2},
                {"val":3}
            ]"#,
        ),
        (
            "duplicate_object_keys_last_wins",
            r#"[
                {"k":"old","k":"b","v":1,"v":10},
                {"k":"a","v":5},
                {"k":"x","k":"b","v":20}
            ]"#,
        ),
        ("empty_array", r#"[]"#),
    ];

    let filters: &[(&str, &str)] = &[
        (
            "group_by_str_fold",
            r#"group_by(.cat) | map({k: .[0].cat, n: length, s: (map(.val) | add)})"#,
        ),
        (
            "group_by_k_fold",
            r#"group_by(.k) | map({k: .[0].k, n: length, s: (map(.v) | add)})"#,
        ),
        ("unique_by_cat", r#"unique_by(.cat)"#),
        ("unique_by_k", r#"unique_by(.k)"#),
        ("sort_by_k", r#"sort_by(.k)"#),
        ("sort_by_k_top2", r#"sort_by(.k)[:2]"#),
        ("sort_by_k_top0", r#"sort_by(.k)[:0]"#),
        ("min_by_k", r#"min_by(.k)"#),
        ("max_by_k", r#"max_by(.k)"#),
        ("min_by_cat", r#"min_by(.cat)"#),
        ("max_by_cat", r#"max_by(.cat)"#),
    ];

    for &(in_name, json) in inputs {
        for &(f_name, filter) in filters {
            let direct = eval_jq_json_outputs(json, filter);
            let via_arena = eval_jq_json_outputs(json, &format!("map(.) | {filter}"));
            assert_eq!(
                direct, via_arena,
                "TapeView vs ArenaArr mismatch on input={in_name}, filter={f_name}"
            );
        }
    }

    let eval_jq_err = |input_json: &str, expr: &str| -> String {
        let prog = compile_jq(expr).unwrap().program;
        let mut store = VmStore::new(input_json.as_bytes());
        let h = parse_json_strict_to_handle(input_json.as_bytes(), &mut store).unwrap();
        let res = JqSession::new(&prog).eval_row(
            h,
            &mut store,
            JqRunConfig::default(),
            &mut jq_test_hooks(),
        );
        res.error.expect("expected jq runtime error").message
    };

    // Non-object element error parity (including sort_by(.k)[:0]).
    for filter in [
        "group_by(.k)",
        "unique_by(.k)",
        "sort_by(.k)",
        "sort_by(.k)[:0]",
        "min_by(.k)",
        "max_by(.k)",
    ] {
        let e1 = eval_jq_err(r#"[{"k":1}, 42]"#, filter);
        let e2 = eval_jq_err(r#"[{"k":1}, 42]"#, &format!("map(.) | {filter}"));
        assert_eq!(e1, e2, "error parity mismatch for {filter}");
    }
}
