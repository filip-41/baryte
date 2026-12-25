#![no_main]

use libfuzzer_sys::fuzz_target;
use stury::lang::sq::{SqCompileOptions, compile_sq_with_options};
use stury::model::cst::FormatId;
use stury::ops::edit::EditOptions;
use stury::ops::query::{QueryEngine, SqRunOptions};

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > 8192 {
        return;
    }
    let (src_bytes, doc_bytes) = match data.iter().position(|&b| b == 0) {
        Some(pos) => (&data[..pos], &data[pos + 1..]),
        None => (data, br#"{"a":1,"b":[2,3],"s":"hello"}"#.as_slice()),
    };
    let Ok(src) = core::str::from_utf8(src_bytes) else {
        return;
    };

    let compile_opts = SqCompileOptions {
        max_depth: 32,
        ..SqCompileOptions::default()
    };
    let compiled = compile_sq_with_options(src, &compile_opts);
    if compiled.is_err() {
        return;
    }

    let engine = QueryEngine::new();
    let run_opts = SqRunOptions {
        compile: compile_opts,
        max_steps: 4096,
        max_call_depth: 32,
        max_mem_bytes: 256 * 1024,
        ..SqRunOptions::default()
    };
    let _ = engine.query_sq_doc(src, doc_bytes, FormatId::Json, &run_opts);
    let _ = engine.check_sq_doc(src, doc_bytes, FormatId::Json, &run_opts);
    let _ = engine.update_doc_sq(
        src,
        doc_bytes,
        FormatId::Json,
        EditOptions::default(),
        &run_opts,
    );
});
