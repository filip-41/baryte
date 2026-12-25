#![no_main]

use std::sync::{Arc, OnceLock};

use libfuzzer_sys::fuzz_target;
use stury::engine::vm::{
    JqRunConfig, JqRuntimeHooks, ValueHandle, VmStore, eval_jq_program, handle_to_scalar,
};
use stury::host::{InlineExecutor, NeverCancel, NoopClock, ThreadPoolExecutor};
use stury::lang::jq::{JqCompileOptions, compile_jq_with_options};
use stury::lang::sql::TableSchema;
use stury::model::columnar::{LogicalType, ScalarValue, VARIANT_EMPTY_METADATA, variant_enc};
use stury::ops::query::{
    BatchTableSource, FusedFromStream, JsonStreamConfig, QueryEngine, fromstream_json_truncated,
    stream_json_zero_dom,
};

fn shared_pool() -> &'static ThreadPoolExecutor {
    static POOL: OnceLock<ThreadPoolExecutor> = OnceLock::new();
    POOL.get_or_init(|| ThreadPoolExecutor::new(2))
}

fn make_variant(sc: &ScalarValue) -> ScalarValue {
    let mut raw = Vec::new();
    variant_enc::encode_scalar(&mut raw, sc);
    let mut framed = Vec::with_capacity(4 + VARIANT_EMPTY_METADATA.len() + raw.len());
    framed.extend_from_slice(&(VARIANT_EMPTY_METADATA.len() as u32).to_le_bytes());
    framed.extend_from_slice(&VARIANT_EMPTY_METADATA);
    framed.extend_from_slice(&raw);
    ScalarValue::Variant(framed)
}

fn canonical_scalar(v: &ScalarValue) -> String {
    match v {
        ScalarValue::Null | ScalarValue::Absent => String::from("null"),
        ScalarValue::Bool(b) => b.to_string(),
        ScalarValue::Int32(x) => x.to_string(),
        ScalarValue::Int64(x) => x.to_string(),
        ScalarValue::UInt64(x) => x.to_string(),
        ScalarValue::Int128(x) => x.to_string(),
        ScalarValue::Float64(f) => {
            if f.is_nan() {
                String::from("NaN")
            } else if *f == 0.0 {
                String::from("0")
            } else if f.fract() == 0.0 && f.abs() < 9_007_199_254_740_992.0 {
                format!("{}", *f as i64)
            } else {
                format!("{f:?}")
            }
        }
        ScalarValue::Utf8(s) => format!("{s:?}"),
        ScalarValue::List(items) => {
            let parts: Vec<String> = items.iter().map(canonical_scalar).collect();
            format!("[{}]", parts.join(","))
        }
        ScalarValue::Struct(fields) => {
            // Dedup last-wins and sort keys so duplicate-key JSON objects compare canonically.
            let mut map = std::collections::BTreeMap::new();
            for (k, val) in fields {
                map.insert(k.as_ref(), canonical_scalar(val));
            }
            let parts: Vec<String> = map
                .into_iter()
                .map(|(k, val)| format!("{k:?}:{val}"))
                .collect();
            format!("{{{}}}", parts.join(","))
        }
        other => format!("{other:?}"),
    }
}

fn parse_ndjson_canonical(bytes: &[u8]) -> Option<Vec<String>> {
    let mut out = Vec::new();
    for line in bytes.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
        let mut store = VmStore::new(line);
        let h = QueryEngine::parse_json_strict_to_handle(line, &mut store).ok()?;
        out.push(canonical_scalar(&handle_to_scalar(h, &store)));
    }
    Some(out)
}

fn check_stream_fromstream_parity(json_bytes: &[u8]) {
    let mut store = VmStore::new(json_bytes);
    let Ok(in_h) = QueryEngine::parse_json_strict_to_handle(json_bytes, &mut store) else {
        return;
    };
    let expected = handle_to_scalar(in_h, &store);
    let scfg = JsonStreamConfig {
        stream_errors: false,
        max_depth: 64,
        max_nodes: 2048,
    };
    let mut recon = FusedFromStream::new(0, scfg.max_depth, scfg.max_nodes);
    let mut docs = Vec::new();
    let mut push_err = false;
    let stream_res = stream_json_zero_dom(json_bytes, scfg, |ev| match recon.push_event(&ev) {
        Ok(Some(v)) => {
            docs.push(v);
            true
        }
        Ok(None) => true,
        Err(_) => {
            push_err = true;
            false
        }
    });
    if stream_res.is_ok() && !push_err && docs.len() == 1 {
        assert_eq!(
            canonical_scalar(&docs[0]),
            canonical_scalar(&expected),
            "--stream -> FusedFromStream round-trip drift on valid JSON"
        );
    }
}

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > 8192 {
        return;
    }
    // Split fuzz bytes into jq filter + JSON input on first NUL (or reuse as both).
    let (filter_bytes, json_bytes) = match data.iter().position(|&b| b == 0) {
        Some(pos) => (&data[..pos], &data[pos + 1..]),
        None => (data, br#"{"a":1,"b":[2,3]}"#.as_slice()),
    };

    // 1. Fuzz zero-DOM `--stream` + `--stream-errors` + fused `fromstream(1 | truncate_stream)`
    //    AND assert exact `--stream` -> `FusedFromStream` round-trip parity on valid JSON.
    let scfg = JsonStreamConfig {
        stream_errors: true,
        max_depth: 64,
        max_nodes: 2048,
    };
    let mut ev_count = 0usize;
    let _ = stream_json_zero_dom(json_bytes, scfg, |_| {
        ev_count += 1;
        ev_count < 256
    });
    let _ = fromstream_json_truncated(json_bytes, 1, scfg);
    check_stream_fromstream_parity(json_bytes);

    // 2. Fuzz jq lexer + parser + compiler + bounded-step VM evaluation + hybrid vs pure-VM
    //    parity (both `query_jq_table` and direct-JSON `query_jq_table_into_json`).
    if let Ok(filter) = core::str::from_utf8(filter_bytes) {
        let hybrid_opts = JqCompileOptions {
            max_depth: 64,
            enable_hybrid_split: true,
            ..JqCompileOptions::default()
        };
        let pure_opts = JqCompileOptions {
            max_depth: 64,
            enable_hybrid_split: false,
            ..JqCompileOptions::default()
        };
        if let Ok(compiled_hybrid) = compile_jq_with_options(filter, &hybrid_opts) {
            let mut store = VmStore::new(json_bytes);
            let input = QueryEngine::parse_json_strict_to_handle(json_bytes, &mut store)
                .unwrap_or(ValueHandle::NULL);
            let cfg = JqRunConfig {
                max_steps: 2_000,
                max_mem_bytes: 256 * 1024,
                max_stack_depth: 128,
                max_fork_depth: 256,
                max_call_depth: 64,
                exit_status: true,
            };
            let mut hooks = JqRuntimeHooks::default();
            let _ = eval_jq_program(&compiled_hybrid.program, input, &mut store, cfg, &mut hooks);

            // When hybrid split activated, verify exact output parity against pure VM over a
            // mixed-type table containing NULLs and Variant values (both `query_jq_table` and
            // `query_jq_table_into_json` on 2-thread `ThreadPoolExecutor`).
            if compiled_hybrid.hybrid.is_some()
                && let Ok(compiled_pure) = compile_jq_with_options(filter, &pure_opts)
            {
                let schema = TableSchema::from_pairs([
                    ("a", LogicalType::Int64),
                    ("b", LogicalType::Utf8),
                    ("x", LogicalType::Float64),
                    ("ok", LogicalType::Bool),
                    ("v", LogicalType::Variant),
                ]);
                let rows = vec![
                    vec![
                        ScalarValue::Int64(1),
                        ScalarValue::Utf8("alpha".into()),
                        ScalarValue::Float64(1.5),
                        ScalarValue::Bool(true),
                        make_variant(&ScalarValue::Int64(7)),
                    ],
                    vec![
                        ScalarValue::Null,
                        ScalarValue::Utf8("beta".into()),
                        ScalarValue::Float64(-3.0),
                        ScalarValue::Null,
                        make_variant(&ScalarValue::Utf8("mix".into())),
                    ],
                    vec![
                        ScalarValue::Int64(2),
                        ScalarValue::Null,
                        ScalarValue::Null,
                        ScalarValue::Bool(false),
                        ScalarValue::Null,
                    ],
                    vec![
                        ScalarValue::Int64(10),
                        ScalarValue::Utf8("gamma_123".into()),
                        ScalarValue::Float64(0.0),
                        ScalarValue::Bool(true),
                        make_variant(&ScalarValue::Bool(false)),
                    ],
                    vec![
                        ScalarValue::Int64(-5),
                        ScalarValue::Utf8("alpha_beta".into()),
                        ScalarValue::Float64(4.25),
                        ScalarValue::Bool(false),
                        make_variant(&ScalarValue::Float64(2.5)),
                    ],
                    vec![
                        ScalarValue::Null,
                        ScalarValue::Null,
                        ScalarValue::Null,
                        ScalarValue::Null,
                        ScalarValue::Null,
                    ],
                ];
                let src = Arc::new(BatchTableSource::from_rows(schema, &rows).unwrap());
                let eng = QueryEngine::new().with_primary(src);
                let clock = NoopClock;
                if let (Ok(rh), Ok(rp)) = (
                    eng.query_jq_table(&compiled_hybrid, cfg, shared_pool(), &NeverCancel, &clock),
                    eng.query_jq_table(&compiled_pure, cfg, &InlineExecutor, &NeverCancel, &clock),
                ) && rh.error.is_none()
                    && rp.error.is_none()
                {
                    let h_vals: Vec<String> = rh.values.iter().map(canonical_scalar).collect();
                    let p_vals: Vec<String> = rp.values.iter().map(canonical_scalar).collect();
                    assert_eq!(
                        h_vals, p_vals,
                        "jq hybrid-split vs pure-VM parity mismatch for filter: {filter:?}"
                    );

                    // Direct parallel JSON slab writer (`query_jq_table_into_json`) parity vs
                    // pure VM JSON writer and `query_jq_table`.
                    let mut hybrid_json = Vec::new();
                    let mut pure_json = Vec::new();
                    if let (Ok(oh), Ok(op)) = (
                        eng.query_jq_table_into_json(
                            &compiled_hybrid,
                            cfg,
                            shared_pool(),
                            &NeverCancel,
                            &clock,
                            &mut hybrid_json,
                        ),
                        eng.query_jq_table_into_json(
                            &compiled_pure,
                            cfg,
                            &InlineExecutor,
                            &NeverCancel,
                            &clock,
                            &mut pure_json,
                        ),
                    ) && oh.error.is_none()
                        && op.error.is_none()
                    {
                        assert_eq!(
                            oh.emitted, op.emitted,
                            "query_jq_table_into_json emitted count mismatch for {filter:?}"
                        );
                        assert_eq!(
                            oh.last_truthy, op.last_truthy,
                            "query_jq_table_into_json last_truthy mismatch for {filter:?}"
                        );
                        if let (Some(hj), Some(pj)) = (
                            parse_ndjson_canonical(&hybrid_json),
                            parse_ndjson_canonical(&pure_json),
                        ) {
                            assert_eq!(
                                hj, pj,
                                "query_jq_table_into_json hybrid vs pure JSON mismatch for {filter:?}"
                            );
                            assert_eq!(
                                hj, p_vals,
                                "query_jq_table_into_json vs query_jq_table mismatch for {filter:?}"
                            );
                        }
                    }
                }
            }
        }
    }
});
