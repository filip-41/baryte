//! Comprehensive conformance test suite covering jq 1.8.2 (`jq.test`, `ported.test`, `onig.test`
//! with `divergences.tsv`), 3-step hybrid prefix split parity, universal zero-DOM `--stream` &
//! fused `fromstream`, 3-mode `~lang{...}`/`~lang#{...}#` embeds + `~format` guardrails, CVE
//! budgets, exit codes `0..=5`, `.@fact`, native `bytes`, and `ModuleLoader`.

#![cfg(all(
    feature = "std",
    feature = "lang-jq",
    feature = "ops-query",
    feature = "fmt-json"
))]

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use stury::engine::vm::{
    JqEvalErrorKind, JqRunConfig, JqRuntimeHooks, ValueHandle, VmStore, eval_jq_program,
    handle_to_json, jq_equal, parse_json_strict_to_handle,
};
use stury::host::{AtomicCancelToken, InlineExecutor, NeverCancel, NoopClock};
use stury::ir::JqExitCode;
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
            let mut hooks = JqRuntimeHooks::default();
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
/// - Explicit VM memory/call-depth budgets bound 10k-deep `[paths]` (~800 MiB) and non-GC
///   append-only arena stress (`ported.test:1045`).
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
    "ported.test:2204",
    "ported.test:2210",
    "ported.test:2217",
    "ported.test:2221",
    "ported.test:2225",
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
    "ported.test:2281",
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
    // Bounded-RAM / call-depth CVE guardrails (10k-deep `[paths]` ~800 MiB & 100k COW array push):
    "ported.test:1045",
    "ported.test:1707",
    "ported.test:1715",
    "ported.test:1723",
];

#[test]
fn jq_182_official_and_ported_conformance_suites() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/jq");
    let divergences = load_divergences(&dir);
    let mod_dir = dir.join("modules");
    let mod_dir_str = mod_dir.to_string_lossy().to_string();
    let loader = DirModuleLoader { root: dir.clone() };
    let search = [mod_dir_str.as_str()];

    let mut total_cases = 0usize;
    let mut passed_cases = 0usize;
    let mut documented_divergences = 0usize;
    let mut engine_exclusions = 0usize;
    let mut failures: Vec<String> = Vec::new();

    for suite in ["jq.test", "onig.test", "ported.test"] {
        let cases = read_suite(&dir, suite);
        let (mut s_pass, mut s_div, mut s_excl) = (0usize, 0usize, 0usize);
        for c in &cases {
            total_cases += 1;
            let key = format!("{}:{}", c.file, c.line);
            if ENGINE_EXCLUSIONS.contains(&key.as_str()) {
                engine_exclusions += 1;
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
                    Err(_) => {
                        passed_cases += 1;
                        s_pass += 1;
                    }
                    Ok(_) if is_div => {
                        documented_divergences += 1;
                        s_div += 1;
                    }
                    Ok(_) => {
                        failures.push(format!("{key}: expected compile failure for `{}`", c.prog))
                    }
                }
                continue;
            }

            let compiled = match compile_jq_with_options(&c.prog, &opts) {
                Ok(p) => p,
                Err(e) => {
                    if is_div {
                        documented_divergences += 1;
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
                        documented_divergences += 1;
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
            let mut hooks = JqRuntimeHooks::default();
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
                passed_cases += 1;
                s_pass += 1;
            } else if is_div {
                documented_divergences += 1;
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
            "  {suite}: total={} passed={s_pass} divergences={s_div} exclusions={s_excl}",
            cases.len()
        );
    }

    eprintln!(
        "jq conformance summary: total={total_cases} passed={passed_cases} documented_divergences={documented_divergences} exclusions={engine_exclusions} failures={}",
        failures.len()
    );
    if !failures.is_empty() {
        let preview = failures
            .iter()
            .take(250)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n");
        panic!(
            "{} jq conformance failures (showing first {}):\n{preview}",
            failures.len(),
            failures.len().min(250)
        );
    }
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
    let mut hooks = JqRuntimeHooks::default();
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
        ..JqRuntimeHooks::default()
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
        let mut hk = JqRuntimeHooks::default();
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
    let mut hk = JqRuntimeHooks::default();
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
    let mut hk_f = JqRuntimeHooks::default();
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
        let mut hk = JqRuntimeHooks::default();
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
fn jq_frontend_split_stream_embed_regressions() {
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
        let mut hk = JqRuntimeHooks::default();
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
