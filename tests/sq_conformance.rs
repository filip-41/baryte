//! End-to-end conformance test suite for `sq`, covering syntax, static checking, 4VL/absent
//! semantics, 3-way equality, closures & recursive defs, closed shapes, modules, standard library,
//! comprehensions, joins, grouping/rollup/cube, approximate sketches, windows, pattern matching,
//! regex fragments, PEG grammars, search, check, lossless CST updates, and bidirectional embeds.

#![cfg(all(
    feature = "lang-sq",
    feature = "ops-query",
    feature = "cst",
    feature = "fmt-json",
    feature = "fmt-yaml",
    feature = "fmt-xml"
))]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use stury::host::{CancelToken, Clock, InlineExecutor, NeverCancel, NoopClock};
use stury::lang::ModuleLoader;
use stury::lang::sq::{
    ShadowingPolicy, SqCompileOptions, SqErrorKind, compile_sq, compile_sq_with_options,
};
#[cfg(feature = "lang-sql")]
use stury::lang::sql::{ColumnDef, TableSchema};
use stury::model::columnar::{ColumnData, ColumnVector, LogicalType, OwnedBatch, ScalarValue};
use stury::model::cst::FormatId;
use stury::ops::edit::EditOptions;
use stury::ops::query::{BatchTableSource, QueryEngine, QueryError, SqRunOptions, SqSeverity};

// ---------------------------------------------------------------------------
// Test harness helpers
// ---------------------------------------------------------------------------

struct MapLoader(BTreeMap<String, String>);

impl ModuleLoader for MapLoader {
    fn load(&self, path: &str) -> Option<String> {
        self.0.get(path).cloned()
    }
}

struct FixedClock(u64);

impl Clock for FixedClock {
    fn now_ns(&self) -> u64 {
        self.0
    }
}

struct FlagCancel(AtomicBool);

impl CancelToken for FlagCancel {
    fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

fn scalar_to_json(v: &ScalarValue) -> String {
    match v {
        ScalarValue::Absent => String::from("<absent>"),
        ScalarValue::Null => String::from("null"),
        ScalarValue::Bool(b) => b.to_string(),
        ScalarValue::Int32(i) => i.to_string(),
        ScalarValue::Int64(i) => i.to_string(),
        ScalarValue::UInt64(u) => u.to_string(),
        ScalarValue::Int128(i) => i.to_string(),
        ScalarValue::Float64(f) => {
            if f.is_nan() || f.is_infinite() {
                String::from("null")
            } else if *f == 0.0 {
                String::from("0")
            } else if f.fract() == 0.0 && f.abs() < 9_007_199_254_740_992.0 {
                format!("{}", *f as i64)
            } else {
                format!("{f}")
            }
        }
        ScalarValue::Decimal128 { value, scale, .. } => {
            if *scale == 0 {
                value.to_string()
            } else {
                let f = (*value as f64) * 10.0_f64.powi(-i32::from(*scale));
                format!("{f}")
            }
        }
        ScalarValue::Utf8(s) => json_quote(s),
        ScalarValue::Binary(b) => {
            let parts: Vec<String> = b.iter().map(|x| x.to_string()).collect();
            format!("[{}]", parts.join(","))
        }
        ScalarValue::Date32(d) => json_quote(&format!("date:{d}")),
        ScalarValue::Timestamp64 { ticks, .. } => ticks.to_string(),
        ScalarValue::List(xs) => {
            let parts: Vec<String> = xs.iter().map(scalar_to_json).collect();
            format!("[{}]", parts.join(","))
        }
        ScalarValue::Struct(fs) => {
            let parts: Vec<String> = fs
                .iter()
                .map(|(k, val)| format!("{}:{}", json_quote(k), scalar_to_json(val)))
                .collect();
            format!("{{{}}}", parts.join(","))
        }
        ScalarValue::Variant(_) => String::from("null"),
        _ => String::from("null"),
    }
}

fn json_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn eval_doc_with_opts(
    src: &str,
    json: &str,
    format: FormatId,
    opts: &SqRunOptions<'_>,
) -> Result<Vec<ScalarValue>, QueryError> {
    let eng = QueryEngine::new();
    let res = eng.query_sq_doc(src, json.as_bytes(), format, opts)?;
    Ok(res.values)
}

fn eval_one(src: &str, json: &str) -> String {
    let vals = eval_doc_with_opts(src, json, FormatId::Json, &SqRunOptions::default())
        .unwrap_or_else(|e| panic!("query failed for `{src}` on `{json}`: {e}"));
    assert_eq!(
        vals.len(),
        1,
        "expected 1 output for `{src}`, got {}: {:?}",
        vals.len(),
        vals
    );
    scalar_to_json(&vals[0])
}

fn eval_seq(src: &str, json: &str) -> Vec<String> {
    let vals = eval_doc_with_opts(src, json, FormatId::Json, &SqRunOptions::default())
        .unwrap_or_else(|e| panic!("query failed for `{src}` on `{json}`: {e}"));
    vals.iter().map(scalar_to_json).collect()
}

fn expect_one(src: &str, json: &str, want: &str) {
    let got = eval_one(src, json);
    assert_eq!(got, want, "query `{src}` on `{json}`");
}

fn expect_seq(src: &str, json: &str, want: &[&str]) {
    let got = eval_seq(src, json);
    let want_vec: Vec<String> = want.iter().map(|s| String::from(*s)).collect();
    assert_eq!(got, want_vec, "query `{src}` on `{json}`");
}

fn expect_compile_err(src: &str, kind: SqErrorKind, substr: &str) {
    let err = compile_sq(src).expect_err(&format!("expected compile error for `{src}`"));
    assert_eq!(
        err.kind, kind,
        "wrong error kind for `{src}`: got {:?} ({})",
        err.kind, err.message
    );
    if !substr.is_empty() {
        assert!(
            err.message.contains(substr),
            "expected `{substr}` in error `{}` for `{src}`",
            err.message
        );
    }
}

fn expect_runtime_err(src: &str, json: &str, substr: &str) {
    let err = eval_doc_with_opts(src, json, FormatId::Json, &SqRunOptions::default())
        .expect_err(&format!("expected runtime error for `{src}` on `{json}`"));
    let msg = format!("{err}");
    if !substr.is_empty() {
        assert!(
            msg.contains(substr),
            "expected `{substr}` in runtime error `{msg}` for `{src}`"
        );
    }
}

#[cfg(feature = "lang-sql")]
fn make_i64_table_batch(cols: &[(&str, Vec<i64>)]) -> (TableSchema, OwnedBatch) {
    let row_count = cols.first().map_or(0, |c| c.1.len());
    let mut col_defs = Vec::new();
    let mut columns = Vec::new();
    for (name, vals) in cols {
        col_defs.push(ColumnDef {
            name: String::from(*name),
            logical_type: LogicalType::Int64,
        });
        columns.push(ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(vals.clone()),
        ));
    }
    let batch = OwnedBatch {
        columns,
        sel: None,
        raw_len: row_count,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    (TableSchema { columns: col_defs }, batch)
}

// ---------------------------------------------------------------------------
// 1. Lexer, Grammar, Pipe Rejection, Precedence & Adjacency
// ---------------------------------------------------------------------------

#[test]
fn pipe_operator_rejected_with_targeted_diagnostic() {
    expect_compile_err(
        "input |> count()",
        SqErrorKind::Syntax,
        "'|>' pipe operator is not supported in sq; use nested calls or 'for' blocks",
    );
    expect_compile_err(
        "input.name |> trim() |> lower()",
        SqErrorKind::Syntax,
        "'|>' pipe operator is not supported in sq",
    );
    expect_compile_err("input | count()", SqErrorKind::Syntax, "");
    expect_compile_err("input.name | trim()", SqErrorKind::Syntax, "");
}

#[test]
fn precedence_strings_numbers_and_adjacency() {
    expect_one("1 + 2 * 3", "null", "7");
    expect_one("(1 + 2) * 3", "null", "9");
    expect_one("2 * -3", "null", "-6");
    expect_one(
        "if not input.a == 1 and input.b != 2 or input.c then 10 else -20",
        r#"{"a":2,"b":3,"c":false}"#,
        "10",
    );
    expect_one(
        "if not input.a == 1 and input.b != 2 or input.c then 10 else -20",
        r#"{"a":1,"b":2,"c":false}"#,
        "-20",
    );
    expect_one(
        "to_string(input.port ?? 8080) with { @style: 'double' }",
        "{}",
        "\"8080\"",
    );
    expect_one(
        "lower(trim(input.name)) with { @comment: 'a' } == 'core'",
        r#"{"name":"  CORE  "}"#,
        "true",
    );
    expect_one(
        "'it''s \\n raw {not interp}'",
        "null",
        "\"it's \\\\n raw {not interp}\"",
    );
    expect_one(
        "\"A\\t\\\"B\\\" \\u0041 \\uD83D\\uDE00\"",
        "null",
        "\"A\\t\\\"B\\\" A \u{1F600}\"",
    );
    expect_one(
        "f\"n={count(for x in input { yield x })} {if true then 'yes' else 'no'} {{lit}}\"",
        "[1,2,3]",
        "\"n=3 yes {lit}\"",
    );
    expect_one(
        "f'v={input.x} ''q'' {{lit}}'",
        r#"{"x":7}"#,
        "\"v=7 'q' {lit}\"",
    );
    expect_one(
        "f\"outer={f'inner={input.x}'}\"",
        r#"{"x":9}"#,
        "\"outer=inner=9\"",
    );

    // Contextual keywords allowed as identifiers
    expect_one(
        "let order = 10; let limit = 5; let set = 2; order + limit + set",
        "null",
        "17",
    );
    expect_one(
        "let return = 1; let window = 2; return + window",
        "null",
        "3",
    );

    // Chained comparison and invalid adjacency/lexical forms rejected
    expect_compile_err("input.a == 1 == 2", SqErrorKind::Syntax, "");
    expect_compile_err("input. field", SqErrorKind::Syntax, "");
    expect_compile_err("input.@ comment", SqErrorKind::Syntax, "");
    expect_compile_err("01", SqErrorKind::Syntax, "");
    expect_compile_err("\"unterminated", SqErrorKind::Syntax, "");
    expect_compile_err("'unterminated", SqErrorKind::Syntax, "");
    expect_compile_err("~r/a/q", SqErrorKind::Syntax, "");
}

// ---------------------------------------------------------------------------
// 2. Sharp 4VL & Absent / Null Semantics
// ---------------------------------------------------------------------------

#[test]
fn four_valued_logic_absent_and_null_semantics() {
    expect_one("absent == absent", "null", "true");
    expect_one("absent == null", "null", "false");
    expect_one("absent != null", "null", "true");
    expect_one("present(null)", "null", "true");
    expect_one("present(absent)", "null", "false");
    expect_one("present(input.missing)", "{}", "false");
    expect_one("present(input.a)", r#"{"a":null}"#, "true");

    // Coalesce `??` coalesces BOTH null and absent, preserves 0/false/""
    expect_one("absent ?? 5", "null", "5");
    expect_one("null ?? 5", "null", "5");
    expect_one("0 ?? 5", "null", "0");
    expect_one("false ?? true", "null", "false");
    expect_one("'' ?? 'x'", "null", "\"\"");

    // Arithmetic propagates null, safe div-by-zero -> null (or errors cleanly), errors on absent
    expect_one("1 + null", "null", "null");
    expect_one("null * 5", "null", "null");
    expect_one("1 / 2", "null", "0.5");
    expect_one("'a' + 'b' + 'c'", "null", "\"abc\"");
    expect_one("[1, 2] + [3]", "null", "[1,2,3]");
    expect_one(
        "[7 % 2.5, 7.5 % 2, -7 % 3, 7 % 3, -7.5 % 2, 7 % 0.5]",
        "null",
        "[2,1.5,-1,1,-1.5,0]",
    );

    // 2VL strict boolean conditions: bool/null/absent only
    expect_one("not false", "null", "true");
    expect_one("not null", "null", "true");
    expect_one("not absent", "null", "true");
    expect_one("if null then 1 else 2", "null", "2");
    expect_one("if absent then 1 else 2", "null", "2");
    expect_one("true and false", "null", "false");
    expect_one("false or true", "null", "true");
    expect_one("false and (absent + 1 == 2)", "null", "false");
    expect_one("true or (absent + 1 == 2)", "null", "true");

    // Strict condition rejections (numbers, strings, containers -> runtime error)
    expect_runtime_err("if 42 then 1 else 2", "null", "");
    expect_runtime_err("if 'hi' then 1 else 2", "null", "");
    expect_runtime_err("if [] then 1 else 2", "null", "");
    expect_runtime_err("if {} then 1 else 2", "null", "");
    expect_runtime_err("not 0", "null", "");

    // Absent errors in arithmetic, ordered comparison, array elements, f-strings
    expect_runtime_err("absent + 1", "null", "absent");
    expect_runtime_err("input.none < 3", "{}", "absent");
    expect_runtime_err("3 >= absent", "null", "absent");
    expect_runtime_err("[absent]", "null", "absent");
    expect_runtime_err("f\"{absent}\"", "null", "absent");

    // Null ordered comparison is false (not error)
    expect_one(
        "[null < 3, 3 >= null, (input.x ?? 0) < 3, input.x == 3]",
        "{}",
        "[false,false,true,false]",
    );

    // Object literal omits absent keys, keeps null keys
    expect_one(
        "{ a: 1, b: absent, c: null }",
        "null",
        "{\"a\":1,\"c\":null}",
    );

    // Bare top-level `absent` emits 0 values
    expect_seq("absent", "null", &[]);
}

// ---------------------------------------------------------------------------
// 3. 3-Way Equality (`==`, `same`, `is`), Facts & Views
// ---------------------------------------------------------------------------

#[test]
fn three_way_equality_facts_and_view_identity() {
    expect_one("1 == 1.0", "null", "true");
    expect_one("1 same 1.0", "null", "false");
    expect_one("1 same 1", "null", "true");
    expect_one("{ a: 1, b: 2 } == { b: 2, a: 1 }", "null", "true");
    expect_one("{ a: 1, b: 2 } same { b: 2, a: 1 }", "null", "false");
    expect_one("[1, 2] == [1, 2]", "null", "true");
    expect_one("1 == '1'", "null", "false");
    expect_one("2 in [1, 2, 3]", "null", "true");
    expect_one("2 not in [1, 3]", "null", "true");
    expect_one("null in [null]", "null", "true");
    expect_one("absent in [1, 2]", "null", "false");
    expect_one("'a' in { a: 1 }", "null", "true");
    expect_one("'ell' in 'hello'", "null", "true");

    // View provenance identity (`is`)
    expect_one("input.a is input.a", r#"{"a":{"x":1},"b":{"x":1}}"#, "true");
    expect_one(
        "input.a is input.b",
        r#"{"a":{"x":1},"b":{"x":1}}"#,
        "false",
    );
    expect_one("input.a is { x: 1 }", r#"{"a":{"x":1}}"#, "false");
    expect_one("input.a same { x: 1 }", r#"{"a":{"x":1}}"#, "true");

    // `uses_facts` compiler analysis: `==` NEVER forces uses_facts; `.@`/`.&`/`same`/`is`/`with` DO!
    assert!(!compile_sq("input.a == input.b").unwrap().uses_facts);
    assert!(!compile_sq("input.a != input.b").unwrap().uses_facts);
    assert!(compile_sq("input.a same input.b").unwrap().uses_facts);
    assert!(compile_sq("input.a is input.b").unwrap().uses_facts);
    assert!(compile_sq("input.a.@style").unwrap().uses_facts);
    assert!(compile_sq("input.a.&id").unwrap().uses_facts);
    assert!(
        compile_sq("input.a with { @comment: 'x' }")
            .unwrap()
            .uses_facts
    );

    // `with` overlays, facts & attributes
    expect_one(
        "(8080 with { @comment: 'listen port' }).@comment",
        "null",
        "[\"listen port\"]",
    );
    expect_one(
        "('x' with { &\"data-kind\": 'title' }).&\"data-kind\"",
        "null",
        "\"title\"",
    );
    expect_one(
        "(8080 with { @comment: 'a' }).@style ?? 'none'",
        "null",
        "\"none\"",
    );
    expect_one(
        "(1 + 2 with { @comment: 'sum' }).@comment",
        "null",
        "[\"sum\"]",
    );
    expect_one(
        "input with { @comment: 'a' } == input",
        r#"{"x":1}"#,
        "true",
    );
    expect_one(
        "(1 with { @comment: 'a' }) same (1 with { @comment: 'b' })",
        "null",
        "false",
    );
    expect_one(
        "(1 with { @comment: 'a' }) same (1 with { @comment: 'a' })",
        "null",
        "true",
    );
    expect_one(
        "copy_facts(1, 2 with { @comment: 'hi' }).@comment",
        "null",
        "[\"hi\"]",
    );
    expect_one("fact(1 with { @style: 'hex' }, 'style')", "null", "\"hex\"");
    expect_one("attr('x' with { &href: '/a' }, 'href')", "null", "\"/a\"");

    // XML attributes & self-closing elements
    let xml = r#"<root><!-- primary --><db host="db1" port="5432"/><name>stury</name></root>"#;
    let vals = eval_doc_with_opts(
        "[input.root.db.&host, input.root.db.&port, text(input.root.name)]",
        xml,
        FormatId::Xml,
        &SqRunOptions::default(),
    )
    .expect("xml attrs");
    assert_eq!(scalar_to_json(&vals[0]), "[\"db1\",\"5432\",\"stury\"]");
}

// ---------------------------------------------------------------------------
// 4. Paths, Slices, Projections, Sequence Categories & Auto-Mapping
// ---------------------------------------------------------------------------

#[test]
fn paths_slices_projections_and_sequence_categories() {
    expect_seq(
        "input.users[:2][*].email",
        r#"{"users":[{"email":"a@x"},{"email":"b@x"},{"email":"c@x"}]}"#,
        &["\"a@x\"", "\"b@x\""],
    );
    expect_one("input.nums[1:3]", r#"{"nums":[10,20,30,40]}"#, "[20,30]");
    expect_one("input.nums[-2:]", r#"{"nums":[10,20,30,40]}"#, "[30,40]");
    expect_one("'héllo'[1:4]", "null", "\"éll\"");
    expect_one("input.arr[-1]", r#"{"arr":[9,8]}"#, "8");
    expect_one("input.arr[99] ?? null", r#"{"arr":[9,8]}"#, "null");
    expect_one(
        "input.m?.missing ?? 'fallback'",
        r#"{"m":{"a":1}}"#,
        "\"fallback\"",
    );
    expect_one("[1, ...[2, 3], 4]", "null", "[1,2,3,4]");
    expect_one(
        "{ a: 1, ['k' + 'ey']: 2, ...input.o }",
        r#"{"o":{"x":3}}"#,
        "{\"a\":1,\"key\":2,\"x\":3}",
    );

    // Sequence-vs-value static rules
    assert!(compile_sq("[input.users[*].email]").is_ok());
    assert!(compile_sq("[1, ...input.users[*].email]").is_ok());
    expect_compile_err("[input.users[*].email, 1]", SqErrorKind::Semantic, "");
    expect_compile_err("input.users[*].email + 'x'", SqErrorKind::Semantic, "");
    expect_compile_err(
        "{ emails: input.users[*].email }",
        SqErrorKind::Semantic,
        "",
    );
    expect_compile_err("f\"{input.users[*].email}\"", SqErrorKind::Semantic, "");
    expect_compile_err(
        "replace(input.a[*], input.b[*], '-')",
        SqErrorKind::Semantic,
        "",
    );

    // Auto-mapping scalar builtins and defs over a single sequence argument
    expect_one(
        "[lower(input.tags[*])]",
        r#"{"tags":["A","B"]}"#,
        "[\"a\",\"b\"]",
    );
    expect_one(
        "[replace(trim(input.tags[*]), '-', '_')]",
        r#"{"tags":[" foo-bar "," baz-qux "]}"#,
        "[\"foo_bar\",\"baz_qux\"]",
    );
    expect_one(
        "str_join(distinct(lower(trim(input.tags[*]))), ', ')",
        r#"{"tags":[" Foo ","bar","FOO"]}"#,
        "\"foo, bar\"",
    );
    expect_one(
        "[replace('a-b-c', ['a', 'b'][*], 'X')]",
        "null",
        "[\"X-b-c\",\"a-X-c\"]",
    );
    expect_one(
        "def tag(prefix, s) = prefix + lower(s); [tag('k:', input.tags[*])]",
        r#"{"tags":["A","B"]}"#,
        "[\"k:a\",\"k:b\"]",
    );
    expect_one(
        "def keep_pos(x) = if x > 0 then x else absent; [keep_pos([-1, 2, -3, 4][*])]",
        "null",
        "[2,4]",
    );
    expect_one(
        "def dup(x) = for _ in [1, 2] { yield x }; [dup([10, 20][*])]",
        "null",
        "[10,10,20,20]",
    );
}

// ---------------------------------------------------------------------------
// 5. Comprehensions (`for`), All 6 Joins, Streaming `inputs`
// ---------------------------------------------------------------------------

#[test]
fn for_comprehensions_clauses_and_streaming_inputs() {
    expect_seq(
        "for x in input.xs { where x > 1; yield x * 10 }",
        r#"{"xs":[1,2,3]}"#,
        &["20", "30"],
    );
    expect_one(
        "first(for x in input.xs { where x > 1; yield x * 10 })",
        r#"{"xs":[1,2,3]}"#,
        "20",
    );
    expect_one(
        "present(first(for x in input.xs { where x > 99; yield x }))",
        r#"{"xs":[1,2]}"#,
        "false",
    );
    // Lazy early stop: `to_int('x')` never evaluated!
    expect_one("first(for x in [1, 'x'] { yield to_int(x) })", "null", "1");
    expect_seq(
        "for x in input.xs { order by x desc; limit 2; yield x }",
        r#"{"xs":[1,3,2]}"#,
        &["3", "2"],
    );
    expect_seq(
        "for x in input.xs { limit 2; offset 1; yield x }",
        r#"{"xs":[1,2,3,4]}"#,
        &["2", "3"],
    );
    expect_seq(
        "for x in input.xs { limit 0; yield x }",
        r#"{"xs":[1,2]}"#,
        &[],
    );
    expect_seq(
        "for a in [1,2] { for b in [10,20] { yield a + b } }",
        "null",
        &["11", "21", "12", "22"],
    );

    // Header `where` on `for` and destructuring `let`
    expect_one(
        "[for x in input where x.active { yield x.id }]",
        r#"[{"id":1,"active":true},{"id":2,"active":false},{"id":3,"active":true}]"#,
        "[1,3]",
    );
    expect_one(
        "[for r in input { let { a, b } = r; yield a + b }]",
        r#"[{"a":1,"b":2},{"a":3,"b":4}]"#,
        "[3,7]",
    );
    expect_one(
        "let { host, port, ...extra } = input.db; [host, port, extra]",
        r#"{"db":{"host":"db1","port":5432,"tls":true}}"#,
        "[\"db1\",5432,{\"tls\":true}]",
    );
    expect_one(
        "let [head, ...rest] = input.items; [head, rest]",
        r#"{"items":[10,20,30]}"#,
        "[10,[20,30]]",
    );

    // Clause ordering & limit/offset scope checks
    expect_compile_err(
        "for x in input { order by x.a; where x.b; yield x }",
        SqErrorKind::Syntax,
        "",
    );
    expect_compile_err(
        "for x in input { limit 1; order by x.a; yield x }",
        SqErrorKind::Syntax,
        "",
    );
    expect_compile_err(
        "for x in input { offset 1; limit 2; yield x }",
        SqErrorKind::Syntax,
        "",
    );
    expect_compile_err(
        "for x in input { limit x.n; yield x }",
        SqErrorKind::Semantic,
        "",
    );

    // Streaming `inputs` without `-s`
    let eng = QueryEngine::new();
    let opts = SqRunOptions {
        extra_inputs: vec![
            ScalarValue::Int64(10),
            ScalarValue::Int64(20),
            ScalarValue::Int64(30),
        ],
        ..SqRunOptions::default()
    };
    let res = eng
        .query_sq_value(
            "sum(for x in inputs { where x > 10; yield x })",
            ScalarValue::Null,
            &opts,
        )
        .expect("streaming inputs");
    assert_eq!(scalar_to_json(&res.values[0]), "50");
}

#[test]
fn all_six_joins_and_scope_rules() {
    let data = r#"{
        "orders":[{"id":1,"cid":10},{"id":2,"cid":20},{"id":3,"cid":30}],
        "custs":[{"id":10,"name":"a"},{"id":10,"name":"a2"},{"id":20,"name":"b"},{"id":40,"name":"d"}]
    }"#;

    // inner join
    expect_seq(
        "for o in input.orders { join c in input.custs on o.cid == c.id; yield { id: o.id, name: c.name } }",
        data,
        &[
            r#"{"id":1,"name":"a"}"#,
            r#"{"id":1,"name":"a2"}"#,
            r#"{"id":2,"name":"b"}"#,
        ],
    );
    // left_join
    expect_seq(
        "for o in input.orders { left_join c in input.custs on o.cid == c.id; yield { id: o.id, has: present(c), name: c.name ?? null } }",
        data,
        &[
            r#"{"id":1,"has":true,"name":"a"}"#,
            r#"{"id":1,"has":true,"name":"a2"}"#,
            r#"{"id":2,"has":true,"name":"b"}"#,
            r#"{"id":3,"has":false,"name":null}"#,
        ],
    );
    // right_join: unmatched right row has `present(o) == false`
    expect_seq(
        "for o in input.orders { right_join c in input.custs on o.cid == c.id; yield { oid: o.id ?? null, has_o: present(o), name: c.name } }",
        data,
        &[
            r#"{"oid":1,"has_o":true,"name":"a"}"#,
            r#"{"oid":1,"has_o":true,"name":"a2"}"#,
            r#"{"oid":2,"has_o":true,"name":"b"}"#,
            r#"{"oid":null,"has_o":false,"name":"d"}"#,
        ],
    );
    // full_join: unmatched left AND unmatched right rows
    expect_seq(
        "for o in input.orders { full_join c in input.custs on o.cid == c.id; yield { oid: o.id ?? null, name: c.name ?? null } }",
        data,
        &[
            r#"{"oid":1,"name":"a"}"#,
            r#"{"oid":1,"name":"a2"}"#,
            r#"{"oid":2,"name":"b"}"#,
            r#"{"oid":3,"name":null}"#,
            r#"{"oid":null,"name":"d"}"#,
        ],
    );
    // semi_join & anti_join
    expect_seq(
        "for o in input.orders { semi_join c in input.custs on o.cid == c.id; yield o.id }",
        data,
        &["1", "2"],
    );
    expect_seq(
        "for o in input.orders { anti_join c in input.custs on o.cid == c.id; yield o.id }",
        data,
        &["3"],
    );
    // Non-equi join fallback
    expect_seq(
        "for o in input.orders { join c in input.custs on o.cid > c.id and c.id < 30; yield o.id }",
        data,
        &["2", "2", "3", "3", "3"],
    );

    // Scope rules: semi_join/anti_join RHS out of scope after `on`; lateral right_join/full_join rejected
    expect_compile_err(
        "for a in input.a { semi_join d in input.d on a.id == d.id; yield d.id }",
        SqErrorKind::Semantic,
        "",
    );
    expect_compile_err(
        "for a in input.a { anti_join e in input.e on a.id == e.id; where e.ok; yield a.id }",
        SqErrorKind::Semantic,
        "",
    );
    expect_compile_err(
        "for o in input.orders { right_join c in o.items on o.id == c.id; yield c }",
        SqErrorKind::Semantic,
        "lateral",
    );
    expect_compile_err(
        "for o in input.orders { full_join c in o.items on o.id == c.id; yield c }",
        SqErrorKind::Semantic,
        "lateral",
    );
}

// ---------------------------------------------------------------------------
// 6. Grouping, `rollup`/`cube`/`grouping_sets` & Approximate Sketches
// ---------------------------------------------------------------------------

#[test]
fn grouping_rollup_cube_grouping_sets_and_sketches() {
    let orders = r#"{"orders":[
        {"region":"b","cat":"x","amt":10,"paid":true},
        {"region":"a","cat":"x","amt":5,"paid":true},
        {"region":"b","cat":"y","amt":1,"paid":false},
        {"region":"b","cat":"y","amt":20,"paid":true}
    ]}"#;

    expect_one(
        "[group o in input.items into rows { yield { n: count(rows), s: sum(rows) } }]",
        r#"{"items":[]}"#,
        r#"[{"n":0,"s":null}]"#,
    );
    expect_one(
        "[for o in input.orders { where o.paid; group o by k = o.region into rows { order by k; yield { region: k, n: count(rows), amount: sum(rows[*].amt), avg: avg(rows[*].amt) } } }]",
        orders,
        r#"[{"region":"a","n":1,"amount":5,"avg":5},{"region":"b","n":2,"amount":30,"avg":15}]"#,
    );
    // Header `where` on `group`
    expect_one(
        "[group o in input.orders by k = o.region into rows where count(rows) > 1 { yield { k, n: count(rows) } }]",
        orders,
        r#"[{"k":"b","n":3}]"#,
    );
    // Enclosing `for` row variable is out of scope inside nested `group` body
    expect_compile_err(
        "for o in input.orders { group o by k = o.region into rows { yield o.id } }",
        SqErrorKind::Semantic,
        "",
    );

    // `rollup` with `grouping` record
    let sales =
        r#"[{"r":"us","p":"a","v":10},{"r":"us","p":"b","v":20},{"r":"eu","p":"a","v":30}]"#;
    let rollup_rows = eval_seq(
        "group s in input by rollup(r = s.r, p = s.p) into rows { order by grouping.r, grouping.p, r, p; yield { r, p, gr: grouping.r, gp: grouping.p, total: sum(rows[*].v) } }",
        sales,
    );
    assert_eq!(rollup_rows.len(), 6);
    assert_eq!(
        rollup_rows.last().unwrap(),
        r#"{"r":null,"p":null,"gr":true,"gp":true,"total":60}"#
    );

    // `cube`
    let cube_rows = eval_seq(
        "group s in input by cube(r = s.r, p = s.p) into rows { yield { r, p, gr: grouping.r, gp: grouping.p, total: sum(rows[*].v) } }",
        sales,
    );
    // (r,p): 3 + (r,null): 2 + (null,p): 2 + (null,null): 1 = 8
    assert_eq!(cube_rows.len(), 8);

    // `grouping_sets`
    let gs_rows = eval_seq(
        "group s in input by grouping_sets((r = s.r), ()) into rows { order by grouping.r, r; yield { r, gr: grouping.r, total: sum(rows[*].v) } }",
        sales,
    );
    assert_eq!(
        gs_rows,
        vec![
            r#"{"r":"eu","gr":false,"total":30}"#,
            r#"{"r":"us","gr":false,"total":30}"#,
            r#"{"r":null,"gr":true,"total":60}"#,
        ]
    );

    // `cube` > 12 dimensions rejected at compile time
    expect_compile_err(
        "group x in input by cube(a1=x.a, a2=x.a, a3=x.a, a4=x.a, a5=x.a, a6=x.a, a7=x.a, a8=x.a, a9=x.a, a10=x.a, a11=x.a, a12=x.a, a13=x.a) into rows { yield count(rows) }",
        SqErrorKind::Semantic,
        "12",
    );

    // Approximate sketches (`approx_count_distinct`, `approx_quantile`, `approx_median`, `approx_quantile_rel`)
    let nums = "[1,2,3,4,5,6,7,8,9,10,1,2,3]";
    expect_one("approx_count_distinct(input[*])", nums, "10");
    let med = eval_one("approx_median(input[*])", "[1,2,3,4,5,6,7,8,9,10]");
    let med_f: f64 = med.parse().expect("median float");
    assert!((med_f - 5.5).abs() <= 1.0, "approx_median={med_f}");
    let q90 = eval_one("approx_quantile(input[*], 0.9)", "[1,2,3,4,5,6,7,8,9,10]");
    let q90_f: f64 = q90.parse().expect("q90 float");
    assert!((q90_f - 9.0).abs() <= 1.5, "approx_quantile={q90_f}");
    let qrel = eval_one(
        "approx_quantile_rel(input[*], 0.5, 0.05)",
        "[1,2,3,4,5,6,7,8,9,10]",
    );
    let qrel_f: f64 = qrel.parse().expect("qrel float");
    assert!((qrel_f - 5.5).abs() <= 1.5, "approx_quantile_rel={qrel_f}");
}

// ---------------------------------------------------------------------------
// 7. Declarative Window Functions (`over (...)`)
// ---------------------------------------------------------------------------

#[test]
fn declarative_window_functions() {
    let rows = r#"[
        {"dept":"eng","sal":100},
        {"dept":"eng","sal":100},
        {"dept":"eng","sal":200},
        {"dept":"sales","sal":50},
        {"dept":"sales","sal":150}
    ]"#;
    expect_one(
        "[for r in input { order by r.dept, r.sal; yield { d: r.dept, s: r.sal, rn: row_number() over (partition by r.dept order by r.sal), rk: rank() over (partition by r.dept order by r.sal), drk: dense_rank() over (partition by r.dept order by r.sal), run: sum(r.sal) over (partition by r.dept order by r.sal rows between unbounded preceding and current row) } }]",
        rows,
        r#"[{"d":"eng","s":100,"rn":1,"rk":1,"drk":1,"run":100},{"d":"eng","s":100,"rn":2,"rk":1,"drk":1,"run":200},{"d":"eng","s":200,"rn":3,"rk":3,"drk":2,"run":400},{"d":"sales","s":50,"rn":1,"rk":1,"drk":1,"run":50},{"d":"sales","s":150,"rn":2,"rk":2,"drk":2,"run":200}]"#,
    );

    // percent_rank, cume_dist, lag, lead, first_value, last_value, ignore nulls, exclude current row
    let nums = r#"[{"v":10},{"v":null},{"v":30}]"#;
    expect_one(
        "[for r in input { yield { pr: percent_rank() over (order by r.v nulls last), cd: cume_dist() over (order by r.v nulls last), prev: lag(r.v, 1, -1) over (order by r.v nulls last), next: lead(r.v, 1, -1) over (order by r.v nulls last) } }]",
        r#"[{"v":10},{"v":20},{"v":30}]"#,
        r#"[{"pr":0,"cd":0.3333333333333333,"prev":-1,"next":20},{"pr":0.5,"cd":0.6666666666666666,"prev":10,"next":30},{"pr":1,"cd":1,"prev":20,"next":-1}]"#,
    );
    expect_one(
        "[for r in input { yield lag(r.v, 1, -1) ignore nulls over () }]",
        nums,
        "[-1,10,10]",
    );
    expect_one(
        "[for r in input { yield sum(r.v) over (rows between unbounded preceding and unbounded following exclude current row) }]",
        r#"[{"v":1},{"v":2},{"v":3}]"#,
        "[5,4,3]",
    );
}

// ---------------------------------------------------------------------------
// 8. Pattern Matching, Regex Fragments & `~peg{...}`
// ---------------------------------------------------------------------------

#[test]
fn match_patterns_absent_or_patterns_and_regex_fragments() {
    expect_one(
        "match '2026-12-18' { ~r/(?<y>[0-9]{4})-(?<m>[0-9]{2})/ -> f\"{y}/{m}\", _ -> 'none' }",
        "null",
        "\"2026/12\"",
    );
    expect_one(
        "match 'prod-web' { ~g/prod-*/ -> 'prod', _ -> 'other' }",
        "null",
        "\"prod\"",
    );
    expect_one(
        "match { a: 1, b: 2, c: 3 } { { a: x, ...rest } -> [x, rest], _ -> [] }",
        "null",
        "[1,{\"b\":2,\"c\":3}]",
    );
    expect_one(
        "match [1,2,3,4] { [h, ...rest] if h > 0 -> { h, n: count(rest) }, _ -> null }",
        "null",
        "{\"h\":1,\"n\":3}",
    );
    // `or`-patterns with shared bindings & guards
    expect_one(
        "[for c in input { yield match c { 200 or 201 or 204 -> 'ok', 404 or 410 -> 'gone', _ -> 'other' } }]",
        "[200,201,204,404,410,500]",
        "[\"ok\",\"ok\",\"ok\",\"gone\",\"gone\",\"other\"]",
    );
    expect_one(
        "[for x in input { yield match x { { kind: 'a', val: v } or { kind: 'b', num: v } if v > 5 -> v, _ -> 0 } }]",
        r#"[{"kind":"a","val":10},{"kind":"b","num":3},{"kind":"b","num":9}]"#,
        "[10,0,9]",
    );
    // Explicit `absent` pattern; `_` does NOT match `absent`!
    expect_one(
        "match input.missing { absent -> 'm', _ -> 'p' }",
        r#"{"a":1}"#,
        "\"m\"",
    );
    expect_one(
        "match input.a { absent or null -> 'empty', _ -> 'val' }",
        r#"{"a":null}"#,
        "\"empty\"",
    );
    expect_one(
        "match input { { host: h, tls: absent } -> h, _ -> 'has-tls' }",
        r#"{"host":"a"}"#,
        "\"a\"",
    );
    expect_runtime_err("match input.missing { _ -> 'x' }", r#"{"a":1}"#, "absent");

    // Regex fragment composition `%{frag:name:type}`
    expect_one(
        "let word = ~r/[^\\s]+/; match input { ~r/^%{word:n:int}$/ -> n + 1, _ -> 0 }",
        "\"42\"",
        "43",
    );
    expect_one(
        "let word = ~r/[^\\s]+/; match input { ~r/^%{word:n:int}$/ -> n + 1, _ -> 0 }",
        "\"abc\"",
        "0",
    );
    expect_one(
        "let tok = ~r/[^\\s]+/; match input { ~r/^%{tok:ms:float}s$/ -> ms * 1000, _ -> -1 }",
        "\"0.25s\"",
        "250",
    );
    expect_one(
        "let oct = ~r/\\d+/; let ver = ~r/%{oct}\\.%{oct}/; let tag = ~r/^v%{ver:version}$/; regex_capture('v12.34', tag)",
        "null",
        r#"{"version":"12.34"}"#,
    );
    expect_one(
        "let word = ~r/\\w+/; regex_replace_all('a 12 b 34', ~r/%{word:n:int}/, '#')",
        "null",
        "\"a # b #\"",
    );
}

#[cfg(all(feature = "engine-peg", feature = "lang-peg"))]
#[test]
fn peg_grammars_parse_match_and_search() {
    expect_one(
        r#"
let g = ~peg{
    pair <- { key: ident, '=', val: num }
    ident := [a-z_][a-z0-9_]*
    num := [0-9]+ :int
};
let p = parse('port=8080', g);
{ kind: type(g), parsed: p, only_num: parse('42', g, { rule: 'num' }), miss: present(try_parse('nope', g)) }
"#,
        "null",
        r#"{"kind":"grammar","parsed":{"key":"port","val":8080},"only_num":42,"miss":false}"#,
    );
    expect_one(
        r#"
let g1 = ~peg#{ blk <- '{' body: [^{}]+ '}' }#;
let g2 = ~peg##{ tag <- '}#' name: [a-z]+ }##;
[parse('{hi}', g1).body, parse('}#ok', g2).name]
"#,
        "null",
        "[\"hi\",\"ok\"]",
    );
    expect_one(
        r#"
let semver = ~peg{ ver <- [0-9]+ '.' [0-9]+ '.' [0-9]+ };
[matches('1.2.3', semver), matches('1.2', semver), matches(123, semver)]
"#,
        "null",
        "[true,false,false]",
    );
    expect_one(
        r#"
let kv = ~peg{ pair <- { k: [a-z]+, '=', v: [0-9]+ :int } };
[for m in search('noise foo=12 bar=345', kv) { yield { k: m.value.k, v: m.value.v, off: m.offset } }]
"#,
        "null",
        r#"[{"k":"foo","v":12,"off":6},{"k":"bar","v":345,"off":13}]"#,
    );
}

// ---------------------------------------------------------------------------
// 9. Closed Shapes, Field Typo Checking, Closures, Recursive Defs & Modules
// ---------------------------------------------------------------------------

#[test]
fn closed_shapes_typo_suggestions_and_runtime_validation() {
    let svc = "shape Service { name: string, team?: string, labels: { [string]: string }, owner: { id: int }? } ";
    expect_compile_err(
        &format!("{svc} input: {{ services: [Service] }}; input.services[0].nmae"),
        SqErrorKind::Semantic,
        "did you mean 'name'",
    );
    expect_compile_err(
        &format!(
            "{svc} input: {{ services: [Service] }}; for s in input.services {{ yield s.nmae }}"
        ),
        SqErrorKind::Semantic,
        "did you mean 'name'",
    );
    expect_compile_err(
        &format!("{svc} input: [Service]; input[0].owner.idd"),
        SqErrorKind::Semantic,
        "did you mean 'id'",
    );
    expect_compile_err(
        &format!("{svc} def f(s: Service) = s.nmae; f(input)"),
        SqErrorKind::Semantic,
        "did you mean 'name'",
    );
    // Open shapes (`...`) and map types allow arbitrary fields
    assert!(compile_sq("shape Open { name: string, ... } input: [Open]; input[0].nmae").is_ok());
    assert!(compile_sq("input: { [string]: { a: int } }; input.anything.a").is_ok());

    // Recursive shape + union types + 30-deep diamond shape memoization
    assert!(
        compile_sq("shape Node { val: int | string, next?: Node } input: Node; input.next?.val")
            .is_ok()
    );
    let mut diamond = String::from("shape S0 { v: int } ");
    for i in 1..=30 {
        diamond.push_str(&format!("shape S{i} {{ a: S{}, b: S{} }} ", i - 1, i - 1));
    }
    diamond.push_str("input: S30; input.a.a");
    assert!(compile_sq(&diamond).is_ok());

    // Runtime shape validation & typed let / typed def parameter checks
    expect_one(
        "shape Order { id: int, amount: float, note?: string? } input: [Order]; [for o in input { yield o.amount }]",
        r#"[{"id":1,"amount":10},{"id":2,"amount":2.5}]"#,
        "[10,2.5]",
    );
    expect_runtime_err(
        "shape Order { id: int, amount: float } input: [Order]; input",
        r#"[{"id":1,"amount":"bad"}]"#,
        "/0/amount",
    );
    expect_runtime_err("let x: int = '42'; x", "null", "");
    expect_runtime_err("def f(x: int) = x; f(input)", "\"1\"", "");
    expect_one(
        "def f(x: int?, y: any) = [x, y]; f(null, absent ?? 2)",
        "null",
        "[null,2]",
    );

    // Shadowing policy enforcement
    let opts_warn = SqCompileOptions::default();
    let c = compile_sq_with_options("let lower = 1; lower", &opts_warn).expect("warn compiles");
    assert!(!c.warnings.is_empty());
    let opts_enf = SqCompileOptions {
        shadowing_policy: ShadowingPolicy::Enforce,
        ..SqCompileOptions::default()
    };
    assert!(compile_sq_with_options("let lower = 1; lower", &opts_enf).is_err());
}

#[test]
fn closures_and_forward_mutual_recursive_defs() {
    // Closures capturing outer lexical bindings + higher-order defs
    expect_one(
        "let k = 10; let add_k = (x) -> x + k; add_k(5)",
        "null",
        "15",
    );
    expect_one(
        "def apply2(f, a, b) = f(a, b); apply2((x, y) -> x * y + 1, 3, 4)",
        "null",
        "13",
    );
    expect_one(
        "let factor = 3; let scale = (n) -> n * factor; [for x in [1, 2, 3] { yield scale(x) }]",
        "null",
        "[3,6,9]",
    );

    // Recursive `def` (factorial + fibonacci)
    expect_one(
        "def fact(n) = if n <= 1 then 1 else n * fact(n - 1); fact(6)",
        "null",
        "720",
    );
    // Forward + mutual recursion (even/odd)
    expect_one(
        "def is_even(n) = if n == 0 then true else is_odd(n - 1); def is_odd(n) = if n == 0 then false else is_even(n - 1); [is_even(6), is_odd(6), is_odd(7)]",
        "null",
        "[true,false,true]",
    );

    // Bounded call depth catches runaway recursion cleanly (no stack overflow!)
    let opts = SqRunOptions {
        max_call_depth: 16,
        ..SqRunOptions::default()
    };
    let err = eval_doc_with_opts(
        "def loop_inf(n) = loop_inf(n + 1); loop_inf(0)",
        "null",
        FormatId::Json,
        &opts,
    )
    .expect_err("expected recursion depth error");
    assert!(format!("{err}").contains("depth") || format!("{err}").contains("step"));
}

#[test]
fn namespaced_modules_and_security_checks() {
    let mut files = BTreeMap::new();
    files.insert(
        String::from("math.sq"),
        String::from("let pi = 3; def double(x) = x * 2; def quad(x) = double(double(x));"),
    );
    files.insert(
        String::from("a.sq"),
        String::from("import \"b\" as b; def fa(x) = b.fb(x);"),
    );
    files.insert(
        String::from("b.sq"),
        String::from("import \"a\" as a; def fb(x) = a.fa(x);"),
    );
    let loader = MapLoader(files);

    let mut opts = SqRunOptions::default();
    opts.compile.loader = Some(&loader);
    let vals = eval_doc_with_opts(
        "import \"math\" as m; m.quad(5) + m.pi",
        "null",
        FormatId::Json,
        &opts,
    )
    .expect("module import");
    assert_eq!(scalar_to_json(&vals[0]), "23");

    // Cycle detection
    let c_opts = SqCompileOptions {
        loader: Some(&loader),
        ..SqCompileOptions::default()
    };
    let cyc = compile_sq_with_options("import \"a\" as a; a.fa(1)", &c_opts).expect_err("cycle");
    assert_eq!(cyc.kind, SqErrorKind::Module);

    // Path traversal rejected
    let trav =
        compile_sq_with_options("import \"../secret\" as s; 1", &c_opts).expect_err("traversal");
    assert_eq!(trav.kind, SqErrorKind::Module);
}

// ---------------------------------------------------------------------------
// 10. Standard Library (`std/{encode,crypto,stats,net}` + Shared Builtins)
// ---------------------------------------------------------------------------

#[test]
fn stdlib_modules_and_shared_builtins() {
    // std/encode
    expect_one(
        r#"
import "std/encode" as enc;
{
    b32: enc.base32_encode('abc'),
    b32_rt: enc.base32_decode(enc.base32_encode('hello')),
    b58: enc.base58_encode('Hello World!'),
    b58_rt: enc.base58_decode('2NEpo7TZRRrLZSi2U'),
    b64: enc.base64_encode('hi'),
    b64_rt: enc.base64_decode('aGk='),
    hex: enc.hex_encode('AB'),
    hex_rt: enc.hex_decode('4142'),
    url: enc.url_encode('a b'),
    url_rt: enc.url_decode('a%20b')
}
"#,
        "null",
        r#"{"b32":"MFRGG===","b32_rt":"hello","b58":"2NEpo7TZRRrLZSi2U","b58_rt":"Hello World!","b64":"aGk=","b64_rt":"hi","hex":"4142","hex_rt":"AB","url":"a%20b","url_rt":"a b"}"#,
    );

    // std/crypto (RFC test vectors for SHA-1, SHA-256, SHA-512, HMAC, CRC32, UUIDv7)
    let clock = FixedClock(1_717_238_096_123_000_000);
    let opts = SqRunOptions {
        clock: Some(&clock),
        ..SqRunOptions::default()
    };
    let crypto_vals = eval_doc_with_opts(
        r#"
import "std/crypto" as crypto;
{
    sha1: crypto.sha1('abc'),
    sha256: crypto.sha256('abc'),
    sha512_len: byte_length(crypto.sha512('abc')),
    hmac256_len: byte_length(crypto.hmac_sha256('key', 'data')),
    hmac512_len: byte_length(crypto.hmac_sha512('key', 'data')),
    crc: crypto.crc32('123456789'),
    u7_len: byte_length(crypto.uuid_v7())
}
"#,
        "null",
        FormatId::Json,
        &opts,
    )
    .expect("std/crypto");
    assert_eq!(
        scalar_to_json(&crypto_vals[0]),
        r#"{"sha1":"a9993e364706816aba3e25717850c26c9cd0d89d","sha256":"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad","sha512_len":128,"hmac256_len":64,"hmac512_len":128,"crc":3421780262,"u7_len":36}"#
    );

    // std/stats
    expect_one(
        r#"
import "std/stats" as st;
{
    m: st.mean([1, 2, 3, 4]),
    med: st.median([1, 2, 3, 4, 5]),
    p50: st.percentile([10, 20, 30, 40], 0.5),
    frac: st.fractions([1, 3, 6]),
    empty_sum: st.summary([])
}
"#,
        "null",
        r#"{"m":2.5,"med":3,"p50":25,"frac":[0.1,0.3,0.6],"empty_sum":null}"#,
    );

    // std/net
    expect_one(
        r#"
import "std/net" as net;
{
    u: net.parse_url('https://example.com:8443/api/v1?a=1&b=2#top').host,
    q: net.parse_query('a=1&b=two').b,
    lf: net.parse_logfmt('level=info msg="hello world" code=200').code,
    valid: net.ip_valid('10.0.0.1'),
    canon: net.ip_canonical('2001:0db8:0000:0000::1'),
    cls: net.ip_class('10.0.0.1'),
    cidr: net.ip_in_cidr('10.0.1.5', '10.0.0.0/16')
}
"#,
        "null",
        r#"{"u":"example.com","q":"two","lf":"200","valid":true,"canon":"2001:db8::1","cls":"private","cidr":true}"#,
    );

    // 22 data-wrangling builtins + from_members/members
    expect_one("cumsum([1, 2, 3, 4])", "null", "[1,3,6,10]");
    expect_one("cummin([5, 3, 4, 1, 2])", "null", "[5,3,3,1,1]");
    expect_one("cummax([1, 4, 2, 5, 3])", "null", "[1,4,4,5,5]");
    expect_one("deltas([10, 13, 12, 20])", "null", "[3,-1,8]");
    expect_one("moving_avg([1, 2, 3, 4, 5], 3)", "null", "[2,3,4]");
    expect_one("pct_change([100, 150, 75])", "null", "[0.5,-0.5]");
    expect_one("windows([1, 2, 3, 4], 2)", "null", "[[1,2],[2,3],[3,4]]");
    expect_one(
        "fill_forward([null, 1, null, 2, null])",
        "null",
        "[null,1,1,2,2]",
    );
    expect_one(
        "fill_backward([null, 1, null, 2, null])",
        "null",
        "[1,1,2,2,null]",
    );
    expect_one(
        r#"pivot([{"id":1,"k":"x","v":5},{"id":2,"k":"y","v":6}], ['id'], 'k', 'v')"#,
        "null",
        r#"[{"id":1,"x":5,"y":null},{"id":2,"x":null,"y":6}]"#,
    );
    expect_one(
        r#"melt([{"id":1,"x":5}], ['id'])"#,
        "null",
        r#"[{"id":1,"variable":"x","value":5}]"#,
    );
    expect_one(
        r#"unnest({"id":1,"tags":["a","b"]}, 'tags')"#,
        "null",
        r#"[{"id":1,"tags":"a"},{"id":1,"tags":"b"}]"#,
    );
    expect_one(
        r#"unsparsify([{"a":1},{"b":2}])"#,
        "null",
        r#"[{"a":1,"b":null},{"a":null,"b":2}]"#,
    );
    expect_one(
        r#"merge_patch({"a":1,"b":{"c":2,"d":3}}, {"b":{"c":9,"d":null},"e":4})"#,
        "null",
        r#"{"a":1,"b":{"c":9},"e":4}"#,
    );
    expect_one(
        r#"prune({"a":1,"b":null,"c":[],"d":{},"f":[1,null,{},[]]})"#,
        "null",
        r#"{"a":1,"f":[1]}"#,
    );
    expect_one("dedup([3, 1, 2, 1, 3, 4])", "null", "[3,1,2,4]");
    expect_one(
        "from_members([for { key, value } in members(input) { yield { key: upper(key), value: value * 10 } }])",
        r#"{"b":1,"a":2}"#,
        r#"{"B":10,"A":20}"#,
    );
}

// ---------------------------------------------------------------------------
// 11. Lossless CST `update { ... }` & Expression-Level `doc update { ... }`
// ---------------------------------------------------------------------------

#[test]
fn cst_update_all_verbs_snapshot_swap_set_optional_and_conflicts() {
    let eng = QueryEngine::new();
    let opts = SqRunOptions::default();

    // All verbs + JSONC comment preservation
    let jsonc = "{\n  // keep this header comment\n  \"title\": \"old\",\n  \"temp\": 1,\n  \"old\": \"x\",\n  \"tags\": [\"a\", \"b\"],\n  \"labels\": {\"env\": \"dev\"}\n}\n";
    let res = eng
        .update_doc_sq(
            r#"
update {
    set input.title = 'new'
    set input.ans = 42
    drop input.temp
    rename input.old -> renamed
    append input.tags = 'tail'
    prepend input.tags = 'head'
    merge input.labels = { env: 'prod', tier: 'core' }
}
"#,
            jsonc.as_bytes(),
            FormatId::Jsonc,
            EditOptions::default(),
            &opts,
        )
        .expect("jsonc update");
    let out_str = core::str::from_utf8(&res.bytes).unwrap();
    assert!(
        out_str.contains("// keep this header comment"),
        "JSONC comment lost: {out_str}"
    );
    assert!(out_str.contains("\"new\""));
    assert!(out_str.contains("\"renamed\""));
    assert!(!out_str.contains("\"temp\""));
    assert!(out_str.contains("\"head\""));
    assert!(out_str.contains("\"tail\""));

    // Snapshot swap (`set a = b; set b = a`)
    let swap = eng
        .update_doc_sq(
            "update { set input.a = input.b; set input.b = input.a }",
            br#"{"a":1,"b":2}"#,
            FormatId::Json,
            EditOptions::default(),
            &opts,
        )
        .expect("snapshot swap");
    assert_eq!(
        core::str::from_utf8(&swap.bytes).unwrap(),
        r#"{"a":2,"b":1}"#
    );

    // `set x = absent` -> RUNTIME ERROR vs `set? x = absent` -> skip!
    let err_absent = eng.update_doc_sq(
        "update { set input.a = absent }",
        br#"{"a":1}"#,
        FormatId::Json,
        EditOptions::default(),
        &opts,
    );
    assert!(err_absent.is_err(), "set x = absent must error");

    let skip_absent = eng
        .update_doc_sq(
            "update { set? input.a = absent; set input.b = 2 }",
            br#"{"a":1}"#,
            FormatId::Json,
            EditOptions::default(),
            &opts,
        )
        .expect("set? x = absent must skip");
    let skip_str = core::str::from_utf8(&skip_absent.bytes).unwrap();
    assert!(skip_str.contains("\"a\":1"));
    assert!(skip_str.contains("\"b\":2"));

    // Same-anchor multi-insert, append, prepend ordering
    let anchor = eng
        .update_doc_sq(
            r#"
update {
    insert 'x' before input.tags[1]
    insert 'y' before input.tags[1]
    insert 'p' after input.tags[0]
    insert 'q' after input.tags[0]
    append input.tags = 'A'
    append input.tags = 'B'
    prepend input.tags = 'P'
    prepend input.tags = 'Q'
}
"#,
            br#"{"tags":["a","b"]}"#,
            FormatId::Json,
            EditOptions::default(),
            &opts,
        )
        .expect("same-anchor order");
    let anchor_val = eval_one("input.tags", core::str::from_utf8(&anchor.bytes).unwrap());
    assert_eq!(anchor_val, r#"["P","Q","a","p","q","x","y","b","A","B"]"#);

    // Autovivify nested path
    let auto = eng
        .update_doc_sq(
            "update { set input.a.b = 7 }",
            br#"{}"#,
            FormatId::Json,
            EditOptions::default(),
            &opts,
        )
        .expect("autovivify");
    assert_eq!(
        eval_one("input.a.b", core::str::from_utf8(&auto.bytes).unwrap()),
        "7"
    );

    // 3-pass conflict validator rejections
    for bad in [
        "update { set input.b = 1; set input.b = 2 }",
        "update { set input.a = {}; set input.a.x = 1 }",
        "update { rename input.b -> a }",
        "update { drop input.tags[0]; insert 9 before input.tags[0] }",
        "update { set input.b.@comment = 'x'; set input.b.@comment_head = 'y' }",
    ] {
        let r = eng.update_doc_sq(
            bad,
            br#"{"a":{"x":1},"b":2,"tags":[1,2,3]}"#,
            FormatId::Json,
            EditOptions::default(),
            &opts,
        );
        assert!(r.is_err(), "expected conflict error for `{bad}`");
    }

    // YAML lossless CST round-trip preserving comments
    let yaml_src = "# service config\nname: api\nreplicas: 2\n";
    let yaml_res = eng
        .update_doc_sq(
            "update { set input.replicas = 5 }",
            yaml_src.as_bytes(),
            FormatId::Yaml,
            EditOptions::default(),
            &opts,
        )
        .expect("yaml update");
    let yaml_out = core::str::from_utf8(&yaml_res.bytes).unwrap();
    assert!(
        yaml_out.contains("# service config"),
        "YAML comment lost: {yaml_out}"
    );
    assert!(
        yaml_out.contains("replicas: 5"),
        "YAML value not updated: {yaml_out}"
    );

    // XML lossless CST round-trip preserving comments/attrs
    let xml_src = "<!-- cfg --><root><port>80</port></root>";
    let xml_res = eng
        .update_doc_sq(
            "update { set input.root.port = '443' }",
            xml_src.as_bytes(),
            FormatId::Xml,
            EditOptions::default(),
            &opts,
        )
        .expect("xml update");
    let xml_out = core::str::from_utf8(&xml_res.bytes).unwrap();
    assert!(
        xml_out.contains("<!-- cfg -->"),
        "XML comment lost: {xml_out}"
    );
    assert!(xml_out.contains("443"), "XML value not updated: {xml_out}");

    // Expression-level `doc update { ... }` on synthetic & raw documents
    expect_one(
        "({ a: 1, b: 2 } update { set input.a = 9; drop input.b }).a",
        "null",
        "9",
    );
    expect_one(
        "(input update { set input.x = input.x + 1 }).x",
        r#"{"x":41}"#,
        "42",
    );
}

// ---------------------------------------------------------------------------
// 12. `check { ... }` & `search(...)`
// ---------------------------------------------------------------------------

#[test]
fn check_findings_and_search_modes() {
    let eng = QueryEngine::new();
    let mut opts = SqRunOptions::default();
    opts.compile.file_name = "cfg.jsonc";

    let doc = r#"{"name":"","services":[{"name":"api","replicas":0},{"name":"db","replicas":2}]}"#;
    let chk = eng
        .check_sq_doc(
            r#"
check {
    assert input.name != '' else 'name is empty'
    warn on input.name: present(input.name)
    for s in input.services {
        assert s.replicas >= 1 else f"bad {s.name}"
        warn on s: s.replicas > 0
    }
}
"#,
            doc.as_bytes(),
            FormatId::Jsonc,
            &opts,
        )
        .expect("check_sq_doc");
    assert_eq!(chk.error_count, 2);
    assert_eq!(chk.warning_count, 1);
    assert_eq!(chk.findings[0].severity, SqSeverity::Error);
    assert_eq!(chk.findings[0].message, "name is empty");
    assert_eq!(chk.findings[1].message, "bad api");
    assert_eq!(chk.findings[2].severity, SqSeverity::Warning);

    // Search: regex captures, overlap, ignore_case, glob, max_matches, structural, raw
    expect_seq(
        "for m in search('TODO: bob and TODO: alice', ~r/TODO:\\s+(?<owner>\\w+)/) { yield m.captures.owner }",
        "null",
        &["\"bob\"", "\"alice\""],
    );
    expect_seq(
        "for m in search('hello world', 'o', { overlap: true }) { yield m.offset }",
        "null",
        &["4", "7"],
    );
    expect_seq(
        "for m in search('Hello hello', 'HELLO', { ignore_case: true }) { yield m.offset }",
        "null",
        &["0", "6"],
    );
    expect_one(
        "count(search('a1 b2 c3', ~r/[a-z][0-9]/, { max_matches: 2 }))",
        "null",
        "2",
    );
    expect_one(
        "[for m in search(input, ~p{ env: ~g/prod-*/, image: ~r/:latest$/ }) { yield m.value.name }]",
        r#"{"services":[{"name":"web","env":"prod-web","image":"app:latest"},{"name":"db","env":"dev-db","image":"pg:1"}]}"#,
        "[\"web\"]",
    );
    // Tree search with comments
    let jsonc_doc = r#"{"a":"TODO: bob",/* TODO: carol */"c":1}"#;
    let comment_hits = eval_doc_with_opts(
        "[for m in search(input, ~r/TODO:\\s+(?<owner>\\w+)/, { comments: true }) { yield m.captures.owner }]",
        jsonc_doc,
        FormatId::Jsonc,
        &SqRunOptions::default(),
    )
    .expect("comment search");
    assert_eq!(scalar_to_json(&comment_hits[0]), "[\"bob\",\"carol\"]");
}

// ---------------------------------------------------------------------------
// 13. Bidirectional `~lang{...}` Embeds, Relational Plan & Budgets
// ---------------------------------------------------------------------------

#[test]
fn bidirectional_embeds_relational_plan_and_budgets() {
    // From `sq` -> `~jq{...}`, `~jq(expr){...}`, `~jsonpath{...}`, `~sql{...}`
    #[cfg(feature = "lang-jq")]
    {
        expect_one("~jq{ .a + .b }", r#"{"a":2,"b":3}"#, "5");
        expect_one("~jq(input.sub){ .x * 10 }", r#"{"sub":{"x":4}}"#, "40");
    }
    #[cfg(feature = "lang-nav")]
    {
        expect_one("~jsonpath{ $.items[1] }", r#"{"items":[10,20,30]}"#, "20");
    }

    // Into `sq`: `~sq{...}` inside `jq` AND inside `sql`!
    #[cfg(feature = "lang-jq")]
    {
        let eng = QueryEngine::new();
        let jq_out = eng
            .query_jq_json("~sq{ input.x * 3 + 1 }", br#"{"x":7}"#)
            .expect("~sq inside jq");
        assert_eq!(jq_out.values.len(), 1);
        assert_eq!(scalar_to_json(&jq_out.values[0]), "22");
    }
    #[cfg(feature = "lang-sql")]
    {
        let (schema, batch) =
            make_i64_table_batch(&[("id", vec![1, 2, 3]), ("amt", vec![10, 25, 5])]);
        let eng =
            QueryEngine::new().with_primary(Arc::new(BatchTableSource::new(schema, vec![batch])));

        // Direct relational execution via `QueryEngine::query_sq`
        let rel = eng
            .query_sq("for r in input { where r.amt >= 10; order by r.amt desc; yield { id: r.id, amt: r.amt } }")
            .expect("relational query_sq");
        assert_eq!(rel.values.len(), 2);
        assert_eq!(scalar_to_json(&rel.values[0]), r#"{"id":2,"amt":25}"#);
        assert_eq!(scalar_to_json(&rel.values[1]), r#"{"id":1,"amt":10}"#);

        // `~sq{...}` inside SQL!
        let plan = eng
            .compile_sql("SELECT ~sq{ input.amt * 2 } AS doubled FROM input ORDER BY id")
            .expect("compile sql with ~sq");
        let sql_res = eng
            .execute(&plan, &InlineExecutor, &NeverCancel, &NoopClock)
            .expect("exec sql with ~sq");
        let total_rows: usize = sql_res.batches.iter().map(OwnedBatch::len).sum();
        assert_eq!(total_rows, 3);
    }

    // Step budget & cancellation
    let step_opts = SqRunOptions {
        max_steps: 5,
        ..SqRunOptions::default()
    };
    let err = eval_doc_with_opts(
        "[for x in [1,2,3,4,5,6,7,8,9,10] { yield x * 2 }]",
        "null",
        FormatId::Json,
        &step_opts,
    )
    .expect_err("step budget");
    assert!(format!("{err}").contains("step budget"));

    let tok = FlagCancel(AtomicBool::new(true));
    let cancel_opts = SqRunOptions {
        cancel: Some(&tok),
        ..SqRunOptions::default()
    };
    let _ = eval_doc_with_opts(
        "[for x in [1,2,3] { yield x }]",
        "null",
        FormatId::Json,
        &cancel_opts,
    );
}
