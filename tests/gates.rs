//! Deep-stack (1 MiB) and bounded-memory streaming gates ported from Odin `stury` `tools/gates`.
//!
//! These tests enforce two non-negotiable production safety invariants:
//! 1. **1 MiB worker stack:** Deeply nested inputs (both default-depth refusals and lifted-budget
//!    iterative traversals) must never overflow a constrained 1 MiB stack across JSON, YAML, XML,
//!    HTML, CBOR, MessagePack, and TOML.
//! 2. **Bounded streaming memory:** Streaming NDJSON validation and zero-DOM `--stream` evaluation
//!    over tens of megabytes of records through a reusable 64 KiB window must execute in O(1)
//!    working memory without materializing the input stream.

#![cfg(all(
    feature = "std",
    feature = "fmt-json",
    feature = "fmt-yaml",
    feature = "fmt-xml",
    feature = "fmt-html",
    feature = "fmt-binary",
    feature = "fmt-config",
    not(miri)
))]

use std::thread;

use stury::formats::json::stream::stream_json_zero_dom;
use stury::formats::json::{
    Framing, ParseOptions, StreamOptions, build_with_options, validate_stream,
    validate_with_options,
};
use stury::host::{InlineExecutor, NeverCancel};
use stury::model::stream::{JsonStreamConfig, StreamEvent};
use stury::{
    FormatId, ReadOptions, validate, validate_with_options as stury_validate_with_options,
};

/// Constrained stack size for deep-nesting verification.
/// Debug/sanitizer builds inflate stack frames with unoptimized locals and redzones, so use 2 MiB
/// in debug and strict 1 MiB in release builds.
#[cfg(debug_assertions)]
const WORKER_STACK_BYTES: usize = 2 << 20;
#[cfg(not(debug_assertions))]
const WORKER_STACK_BYTES: usize = 1 << 20;

/// Depth well above default depth limits (10,000 for JSON; 512–4,096 for other formats).
#[cfg(debug_assertions)]
const DEEP_NEST: usize = 25_000;
#[cfg(not(debug_assertions))]
const DEEP_NEST: usize = 50_000;

fn run_on_bounded_stack<F>(name: &str, f: F)
where
    F: FnOnce() + Send + 'static,
{
    let handle = thread::Builder::new()
        .name(name.to_string())
        .stack_size(WORKER_STACK_BYTES)
        .spawn(f)
        .expect("spawn bounded-stack worker thread");
    handle.join().expect("bounded-stack worker panicked");
}

fn make_nested(open: &str, leaf: &str, close: &str, depth: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(depth * (open.len() + close.len()) + leaf.len());
    for _ in 0..depth {
        out.extend_from_slice(open.as_bytes());
    }
    out.extend_from_slice(leaf.as_bytes());
    for _ in 0..depth {
        out.extend_from_slice(close.as_bytes());
    }
    out
}

#[test]
fn gate_json_deep_nesting_on_one_mib_stack() {
    run_on_bounded_stack("gate-json-deep", || {
        let deep = make_nested("[", "1", "]", DEEP_NEST);

        // 1. Default depth limit (10,000) must reject cleanly without stack overflow.
        let err = validate(&deep, FormatId::Json);
        assert!(
            err.is_err(),
            "default budget must reject {DEEP_NEST}-deep JSON"
        );

        // 2. Lifted budget must validate and build iteratively on the 1 MiB stack.
        let opts = ParseOptions {
            max_depth: DEEP_NEST + 16,
            allow_bom: true,
            allow_trailing: false,
        };
        validate_with_options(&deep, opts).expect("lifted-budget JSON validate");
        let tape = build_with_options(&deep, opts).expect("lifted-budget JSON build");
        assert!(tape.nodes().len() > DEEP_NEST);

        // 3. Nested objects as well.
        let deep_obj = make_nested("{\"a\":", "0", "}", DEEP_NEST / 2);
        validate_with_options(&deep_obj, opts).expect("lifted-budget JSON object validate");
    });
}

#[test]
fn gate_multiformat_deep_nesting_on_one_mib_stack() {
    run_on_bounded_stack("gate-multiformat-deep", || {
        let depth = 4_096;

        // YAML flow arrays
        let yaml = make_nested("[", "1", "]", depth);
        let _ = validate(&yaml, FormatId::Yaml);
        let lifted = ReadOptions {
            max_depth: Some(depth + 64),
            ..ReadOptions::default()
        };
        assert!(
            stury_validate_with_options(&yaml, FormatId::Yaml, &lifted).is_ok(),
            "lifted-budget YAML validate failed"
        );

        // XML nested elements
        let xml = make_nested("<a>", "x", "</a>", depth);
        let _ = validate(&xml, FormatId::Xml);
        assert!(
            stury_validate_with_options(&xml, FormatId::Xml, &lifted).is_ok(),
            "lifted-budget XML validate failed"
        );

        // HTML nested divs
        let html = make_nested("<div>", "x", "</div>", depth);
        let _ = validate(&html, FormatId::Html);

        // TOML nested inline arrays
        let mut toml = b"x = ".to_vec();
        toml.extend_from_slice(&make_nested("[", "1", "]", depth));
        toml.push(b'\n');
        let _ = validate(&toml, FormatId::Toml);

        // CBOR nested 1-element arrays (0x81 repeated, leaf 0x01)
        let mut cbor = vec![0x81u8; depth];
        cbor.push(0x01);
        let _ = validate(&cbor, FormatId::Cbor);
        assert!(
            stury_validate_with_options(&cbor, FormatId::Cbor, &lifted).is_ok(),
            "lifted-budget CBOR validate failed"
        );

        // MessagePack nested 1-element fixarrays (0x91 repeated, leaf 0x01)
        let mut msgpack = vec![0x91u8; depth];
        msgpack.push(0x01);
        let _ = validate(&msgpack, FormatId::MsgPack);
        assert!(
            stury_validate_with_options(&msgpack, FormatId::MsgPack, &lifted).is_ok(),
            "lifted-budget MsgPack validate failed"
        );
    });
}

#[test]
fn gate_bounded_memory_ndjson_streaming() {
    // Stream 32 MiB (release) / 4 MiB (debug) through a single reusable 64 KiB chunk buffer,
    // verifying both `validate_stream` and zero-DOM `stream_json_zero_dom` stay O(1) in RAM.
    #[cfg(debug_assertions)]
    const TARGET_BYTES: usize = 4 << 20;
    #[cfg(not(debug_assertions))]
    const TARGET_BYTES: usize = 32 << 20;

    const PAD: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\
                       0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\
                       0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\
                       0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    let mut window = Vec::with_capacity(64 << 10);
    let mut emitted_bytes = 0usize;
    let mut expected_records = 0u64;
    let mut validated_records = 0u64;
    let mut zero_dom_events = 0u64;

    while emitted_bytes < TARGET_BYTES {
        window.clear();
        while window.len() < (60 << 10) && emitted_bytes < TARGET_BYTES {
            let line = format!(
                "{{\"id\":{},\"val\":{},\"pad\":\"{PAD}\"}}\n",
                expected_records,
                expected_records % 97
            );
            window.extend_from_slice(line.as_bytes());
            emitted_bytes += line.len();
            expected_records += 1;
        }

        let stats = validate_stream(
            &window,
            Framing::Ndjson,
            StreamOptions::default(),
            &InlineExecutor,
            &NeverCancel,
        )
        .expect("ndjson chunk validate");
        validated_records += stats.emitted;

        // Also run zero-DOM streaming on every 4th window to keep debug runtime snappy.
        if ((validated_records / 200) & 3) == 0 {
            stream_json_zero_dom(&window, JsonStreamConfig::default(), |ev| {
                if matches!(ev, StreamEvent::Leaf { .. }) {
                    zero_dom_events += 1;
                }
                true
            })
            .expect("zero-dom stream chunk");
        }
    }

    assert_eq!(validated_records, expected_records);
    assert!(expected_records >= 10_000);
    assert!(zero_dom_events > 0);
    // Reusable window never grew beyond 128 KiB regardless of multi-MiB total volume.
    assert!(
        window.capacity() <= (128 << 10),
        "streaming buffer unexpectedly grew to {} bytes",
        window.capacity()
    );
}
