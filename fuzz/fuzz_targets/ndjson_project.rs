#![no_main]

use libfuzzer_sys::fuzz_target;
use stury::formats::json::{
    ColSpec, Duplicates, Framing, NdjsonScanOptions, NdjsonSource, ParseOptions, ProjectionPlan,
    validate_stream,
};
use stury::host::{InlineExecutor, NeverCancel};
use stury::model::columnar::{BATCH_SIZE, NumericDriftMode, VectorBatch};

const MAX_FUZZ_INPUT: usize = 32_768;

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > MAX_FUZZ_INPUT {
        return;
    }
    let flags = data[0];
    let payload = &data[1..];
    let dups = if (flags & 1) == 0 {
        Duplicates::First
    } else {
        Duplicates::Last
    };
    let drift = if (flags & 2) == 0 {
        NumericDriftMode::Sql3vl
    } else {
        NumericDriftMode::StrictExact
    };
    let framing = if (flags & 4) == 0 {
        Framing::Ndjson
    } else {
        Framing::Rfc7464
    };
    let chunk_size = match (flags >> 3) & 3 {
        0 => 1,
        1 => 7,
        2 => 32,
        _ => 256,
    };

    let plan = ProjectionPlan::compile(
        &[
            (&["a"], ColSpec::AdaptiveNumeric),
            (&["b", "c"], ColSpec::Int64),
            (&["b", "s"], ColSpec::Utf8),
            (&["flag"], ColSpec::Bool),
        ],
        dups,
        drift,
    )
    .expect("static projection plan is valid");
    let scan_opts = NdjsonScanOptions {
        framing,
        parse: ParseOptions::default(),
        chunk_size,
        ..NdjsonScanOptions::default()
    };

    let stream_valid = validate_stream(
        payload,
        framing,
        stury::formats::json::StreamOptions::default(),
        &InlineExecutor,
        &NeverCancel,
    )
    .is_ok();

    let Ok(src) = NdjsonSource::new(payload, plan, scan_opts) else {
        assert!(!stream_valid, "NdjsonSource::new rejected a valid stream");
        return;
    };

    let mut state = src.new_worker_state();
    let mut batch = VectorBatch::new_with_schema(src.projected_types(), BATCH_SIZE);
    let mut any_err = false;
    while let Some(mut morsel) = src.claim_morsel() {
        loop {
            match src.next_batch(&mut morsel, &mut state, &mut batch, &NeverCancel) {
                Ok(true) => {
                    for col in &batch.columns {
                        assert_eq!(col.len(), batch.raw_len());
                    }
                    let _ = batch.compact_dead_buffers();
                }
                Ok(false) => break,
                Err(_) => {
                    any_err = true;
                    break;
                }
            }
        }
        if any_err {
            break;
        }
    }

    // Soundness invariant: valid JSON streams must never error during columnar projection,
    // and invalid streams must never silently succeed.
    assert_eq!(
        !any_err, stream_valid,
        "NdjsonSource validity disagreed with validate_stream (flags={flags:#x})"
    );
});
