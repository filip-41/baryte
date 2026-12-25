#![no_main]

use std::sync::Arc;

use libfuzzer_sys::fuzz_target;
use stury::lang::sq::SqCompileOptions;
use stury::lang::sql::TableSchema;
use stury::model::columnar::{LogicalType, ScalarValue};
use stury::model::cst::{FormatId, apply_edits};
use stury::ops::edit::EditOptions;
use stury::ops::query::{BatchTableSource, QueryEngine, SqRunOptions};

const DEFAULT_JSON: &[u8] = br#"{"a":1,"b":[2,3],"s":"hello"}"#;
const DEFAULT_JSONC: &[u8] =
    b"{\n  // header\n  \"a\": 1,\n  \"b\": [2, 3],\n  \"s\": \"hello\"\n}\n";
const DEFAULT_YAML: &[u8] = b"# cfg\na: 1\nb:\n  - 2\n  - 3\ns: hello\n";
const DEFAULT_XML: &[u8] = b"<!-- cfg --><root><a>1</a><s>hello</s></root>";

fn build_relational_engine() -> QueryEngine {
    let input_schema = TableSchema::from_pairs([
        ("a", LogicalType::Int64),
        ("b", LogicalType::Utf8),
        ("x", LogicalType::Float64),
        ("ok", LogicalType::Bool),
    ]);
    let input_rows = vec![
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
            ScalarValue::Null,
            ScalarValue::Float64(0.0),
            ScalarValue::Null,
        ],
    ];
    let t_schema = TableSchema::from_pairs([
        ("a", LogicalType::Int64),
        ("k", LogicalType::Utf8),
        ("v", LogicalType::Int64),
    ]);
    let t_rows = vec![
        vec![
            ScalarValue::Int64(1),
            ScalarValue::Utf8("x".into()),
            ScalarValue::Int64(10),
        ],
        vec![
            ScalarValue::Int64(2),
            ScalarValue::Utf8("y".into()),
            ScalarValue::Int64(20),
        ],
    ];
    let src_in = Arc::new(BatchTableSource::from_rows(input_schema, &input_rows).unwrap());
    let src_t = Arc::new(BatchTableSource::from_rows(t_schema, &t_rows).unwrap());
    QueryEngine::new()
        .with_primary(src_in)
        .with_table("t", src_t)
}

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > 8192 {
        return;
    }

    let fmt = match (data[0] ^ (data.len() as u8)) & 3 {
        0 => FormatId::Json,
        1 => FormatId::Jsonc,
        2 => FormatId::Yaml,
        _ => FormatId::Xml,
    };
    let default_doc = match fmt {
        FormatId::Json => DEFAULT_JSON,
        FormatId::Jsonc => DEFAULT_JSONC,
        FormatId::Yaml => DEFAULT_YAML,
        FormatId::Xml => DEFAULT_XML,
        _ => DEFAULT_JSON,
    };

    let (src_bytes, doc_bytes) = match data.iter().position(|&b| b == 0) {
        Some(pos) => (&data[..pos], &data[pos + 1..]),
        None => (data, default_doc),
    };
    let Ok(src) = core::str::from_utf8(src_bytes) else {
        return;
    };

    let compile_opts = SqCompileOptions {
        max_depth: 32,
        ..SqCompileOptions::default()
    };
    let run_opts = SqRunOptions {
        compile: compile_opts,
        max_steps: 4096,
        max_call_depth: 32,
        max_mem_bytes: 256 * 1024,
        ..SqRunOptions::default()
    };

    // 1. Relational table engine: exercises `lang/sq/lower_plan.rs` (`PlanArena` + optimizer +
    //    vectorized pipeline) alongside VM fallback.
    let engine = build_relational_engine();
    let _ = engine.query_sq_with_options(src, &run_opts);

    // 2. Direct in-memory scalar evaluation.
    let scalar_doc = ScalarValue::Struct(vec![
        (Box::from("a"), ScalarValue::Int64(1)),
        (
            Box::from("b"),
            ScalarValue::List(vec![ScalarValue::Int64(2), ScalarValue::Int64(3)]),
        ),
        (Box::from("s"), ScalarValue::Utf8("hello".into())),
    ]);
    let _ = engine.query_sq_value(src, scalar_doc, &run_opts);

    // 3. Document query, check (unwrapped & wrapped), and verified CST update across formats.
    //    Do NOT gate on Query-mode compilation so unwrapped `check` and `edit` inputs reach
    //    `check_sq_doc` and `update_doc_sq`.
    let _ = engine.query_sq_doc(src, doc_bytes, fmt, &run_opts);
    let _ = engine.check_sq_doc(src, doc_bytes, fmt, &run_opts);

    let edit_opts = EditOptions {
        verify: true,
        ..EditOptions::default()
    };
    if let Ok(res) = engine.update_doc_sq(src, doc_bytes, fmt, edit_opts, &run_opts) {
        assert_eq!(
            apply_edits(doc_bytes, &res.edits),
            res.bytes,
            "sq update CST TextEdit reconstruction drift for format={fmt:?}"
        );
    }
});
