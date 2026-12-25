#![no_main]

use libfuzzer_sys::fuzz_target;
use stury::engine::vm::{
    JqRunConfig, JqRuntimeHooks, ValueHandle, VmStore, eval_jq_program, parse_json_strict_to_handle,
};
use stury::lang::jq::{JqCompileOptions, compile_jq_with_options};
use stury::ops::query::{JsonStreamConfig, fromstream_json_truncated, stream_json_zero_dom};

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > 8192 {
        return;
    }
    // Split fuzz bytes into jq filter + JSON input on first NUL (or reuse as both).
    let (filter_bytes, json_bytes) = match data.iter().position(|&b| b == 0) {
        Some(pos) => (&data[..pos], &data[pos + 1..]),
        None => (data, br#"{"a":1,"b":[2,3]}"#.as_slice()),
    };

    // 1. Fuzz zero-DOM `--stream` + `--stream-errors` + fused `fromstream(1 | truncate_stream)`.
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

    // 2. Fuzz jq lexer + parser + compiler + bounded-step VM evaluation.
    if let Ok(filter) = core::str::from_utf8(filter_bytes) {
        let opts = JqCompileOptions {
            max_depth: 64,
            ..JqCompileOptions::default()
        };
        if let Ok(compiled) = compile_jq_with_options(filter, &opts) {
            let mut store = VmStore::new(json_bytes);
            let input = parse_json_strict_to_handle(json_bytes, &mut store)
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
            let _ = eval_jq_program(&compiled.program, input, &mut store, cfg, &mut hooks);
        }
    }
});
