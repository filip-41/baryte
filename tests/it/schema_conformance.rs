//! End-to-end integration conformance tests for the Schema Engine (`ops::schema`) and CLI
//! (`stury check --schema`, `stury schema <infer|impact|migrate|codegen>`).

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use stury::formats::json;
use stury::model::columnar::{
    BufferBackingList, ColumnData, ColumnVector, LogicalType, ScalarValue, StringView, VectorBatch,
};
use stury::ops::schema::codegen::{self, CodegenOptions, CodegenTarget, PythonStyle};
use stury::ops::schema::{
    CompatMode, CompatVerdict, EmptyResolver, ExecTier, InferOptions, MapResolver, SchemaDialect,
    SchemaDoc, SchemaError, SchemaInferrer, SchemaLoadOptions, SubsumptionOptions,
    SubsumptionVerdict, ValidateOptions, ValidateScratch, analyze_impact,
    analyze_json_schema_impact, infer_json, infer_json_two_pass, infer_ndjson_two_pass,
    is_subschema, load_ddl_schema, load_json_schema, load_xsd_schema, parse_ddl_tables,
    plan_migration, validate_batch_named, validate_json_bytes, validate_tape, validate_xml_bytes,
};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_stury")
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("stury-schema-it-{tag}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
    fn write(&self, name: &str, data: impl AsRef<[u8]>) -> PathBuf {
        let p = self.path(name);
        fs::write(&p, data.as_ref()).expect("write fixture");
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run_cli(args: &[&str], stdin: Option<&[u8]>) -> Output {
    let mut cmd = Command::new(bin());
    cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
    if stdin.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    let mut child = cmd.spawn().expect("spawn stury");
    if let Some(input) = stdin {
        let mut sin = child.stdin.take().expect("stdin");
        let _ = sin.write_all(input);
    }
    child.wait_with_output().expect("wait stury")
}

fn stdout_s(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned()
}
fn stderr_s(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}
fn code(o: &Output) -> i32 {
    o.status.code().unwrap_or(-1)
}

fn parse_json(raw: &[u8]) -> ScalarValue {
    let tape = json::build(raw).unwrap_or_else(|e| {
        panic!(
            "expected valid JSON, got parse error {e} for:\n{}",
            String::from_utf8_lossy(raw)
        )
    });
    tape.to_scalar(0)
}

fn jget<'a>(v: &'a ScalarValue, key: &str) -> &'a ScalarValue {
    let ScalarValue::Struct(fields) = v else {
        panic!("expected JSON object, got {v:?}");
    };
    fields
        .iter()
        .find(|(k, _)| k.as_ref() == key)
        .map(|(_, val)| val)
        .unwrap_or_else(|| panic!("missing JSON key '{key}' in {v:?}"))
}

fn jstr<'a>(v: &'a ScalarValue, key: &str) -> &'a str {
    let ScalarValue::Utf8(s) = jget(v, key) else {
        panic!("expected string for '{key}', got {:?}", jget(v, key));
    };
    s.as_str()
}

fn jbool(v: &ScalarValue, key: &str) -> bool {
    let ScalarValue::Bool(b) = jget(v, key) else {
        panic!("expected bool for '{key}', got {:?}", jget(v, key));
    };
    *b
}

fn ju64(v: &ScalarValue, key: &str) -> u64 {
    match jget(v, key) {
        ScalarValue::Int64(n) => u64::try_from(*n).expect("non-negative int"),
        ScalarValue::UInt64(n) => *n,
        other => panic!("expected integer for '{key}', got {other:?}"),
    }
}

fn jlist<'a>(v: &'a ScalarValue, key: &str) -> &'a [ScalarValue] {
    let ScalarValue::List(xs) = jget(v, key) else {
        panic!("expected array for '{key}', got {:?}", jget(v, key));
    };
    xs.as_slice()
}

fn load_js(src: &[u8]) -> SchemaDoc {
    load_json_schema(src, &SchemaLoadOptions::default(), &EmptyResolver).expect("load json schema")
}

fn check_js(doc: &SchemaDoc, input: &[u8]) -> bool {
    let mut sc = ValidateScratch::new();
    validate_json_bytes(doc, input, &ValidateOptions::default(), &mut sc).valid
}

fn assert_subschema_no_verified(s1: &SchemaDoc, s2: &SchemaDoc, is_xml: bool) {
    let v = is_subschema(s1, s2, &SubsumptionOptions::default());
    let SubsumptionVerdict::No(ce) = v else {
        panic!("expected SubsumptionVerdict::No, got {v:?}");
    };
    let mut sc = ValidateScratch::new();
    let opts = ValidateOptions::default();
    if is_xml {
        assert!(
            validate_xml_bytes(s1, ce.witness_json.as_bytes(), &opts, &mut sc).valid,
            "0%-FP violated: witness rejected by s1: {ce:?}"
        );
        assert!(
            !validate_xml_bytes(s2, ce.witness_json.as_bytes(), &opts, &mut sc).valid,
            "0%-FP violated: witness accepted by s2: {ce:?}"
        );
    } else {
        assert!(
            validate_json_bytes(s1, ce.witness_json.as_bytes(), &opts, &mut sc).valid,
            "0%-FP violated: witness rejected by s1: {ce:?}"
        );
        assert!(
            !validate_json_bytes(s2, ce.witness_json.as_bytes(), &opts, &mut sc).valid,
            "0%-FP violated: witness accepted by s2: {ce:?}"
        );
    }
}

#[test]
fn json_schema_drafts_04_07_201909_202012() {
    // Draft-04 boolean exclusiveMinimum + id
    let d04 = load_js(
        br##"{
            "$schema": "http://json-schema.org/draft-04/schema#",
            "type": "number",
            "minimum": 10,
            "exclusiveMinimum": true
        }"##,
    );
    assert_eq!(d04.dialect, SchemaDialect::JsonDraft04);
    assert!(!check_js(&d04, b"10"));
    assert!(check_js(&d04, b"10.5"));

    // Draft-07 if/then/else + definitions + format
    let d07 = load_js(
        br##"{
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "properties": {
                "kind": { "type": "string" },
                "value": {}
            },
            "if": { "properties": { "kind": { "const": "num" } }, "required": ["kind"] },
            "then": { "properties": { "value": { "type": "integer", "minimum": 0 } }, "required": ["value"] },
            "else": { "properties": { "value": { "type": "string", "minLength": 1 } } }
        }"##,
    );
    assert_eq!(d07.dialect, SchemaDialect::JsonDraft07);
    assert!(check_js(&d07, br#"{"kind":"num","value":42}"#));
    assert!(!check_js(&d07, br#"{"kind":"num","value":-1}"#));
    assert!(check_js(&d07, br#"{"kind":"txt","value":"ok"}"#));
    assert!(!check_js(&d07, br#"{"kind":"txt","value":""}"#));

    // Draft 2019-09 unevaluatedProperties + $defs
    let d19 = load_js(
        br##"{
            "$schema": "https://json-schema.org/draft/2019-09/schema",
            "$defs": { "base": { "properties": { "id": { "type": "integer" } }, "required": ["id"] } },
            "allOf": [{ "$ref": "#/$defs/base" }],
            "properties": { "name": { "type": "string" } },
            "unevaluatedProperties": false
        }"##,
    );
    assert_eq!(d19.dialect, SchemaDialect::JsonDraft201909);
    assert!(check_js(&d19, br#"{"id":1,"name":"ada"}"#));
    assert!(!check_js(&d19, br#"{"id":1,"extra":true}"#));

    // Draft 2020-12 prefixItems + items + $dynamicRef + external MapResolver
    let mut resolver = MapResolver::new();
    resolver.insert(
        "https://example.test/common.json",
        br#"{"$id":"https://example.test/common.json","type":"string","minLength":2}"#.to_vec(),
    );
    let d20 = load_json_schema(
        br#"{
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "pair": { "type": "array", "prefixItems": [{ "$ref": "https://example.test/common.json" }, { "type": "integer" }], "items": false }
            },
            "required": ["pair"]
        }"#,
        &SchemaLoadOptions::default(),
        &resolver,
    )
    .expect("load 2020-12 with resolver");
    assert_eq!(d20.dialect, SchemaDialect::JsonDraft202012);
    assert!(check_js(&d20, br#"{"pair":["hi",7]}"#));
    assert!(!check_js(&d20, br#"{"pair":["x",7]}"#));
    assert!(!check_js(&d20, br#"{"pair":["hi",7,9]}"#));
}

#[test]
fn sql_ddl_and_xsd_10_conformance() {
    let sql = "
        CREATE TABLE users (
            id BIGINT NOT NULL,
            name VARCHAR(16) NOT NULL,
            age INT CHECK (age >= 0 AND age <= 150)
        );
        ALTER TABLE users ADD COLUMN active BOOLEAN NOT NULL;
    ";
    let ddl = load_ddl_schema(sql).expect("load ddl");
    assert_eq!(ddl.dialect, SchemaDialect::SqlDdl);
    assert!(check_js(
        &ddl,
        br#"{"id":1,"name":"ada","age":30,"active":true}"#
    ));
    assert!(!check_js(
        &ddl,
        br#"{"id":1,"name":"ada","age":200,"active":true}"#
    ));
    assert!(!check_js(&ddl, br#"{"id":1,"name":"ada"}"#));
    assert_eq!(parse_ddl_tables(sql).unwrap().len(), 1);

    let xsd = br#"
        <xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
            <xs:element name="order">
                <xs:complexType>
                    <xs:sequence>
                        <xs:element name="item" type="xs:string" minOccurs="1" maxOccurs="2"/>
                        <xs:element name="qty" type="xs:integer"/>
                    </xs:sequence>
                    <xs:attribute name="id" type="xs:integer" use="required"/>
                </xs:complexType>
            </xs:element>
        </xs:schema>
    "#;
    let xdoc = load_xsd_schema(xsd, &SchemaLoadOptions::default(), &EmptyResolver).unwrap();
    assert_eq!(xdoc.dialect, SchemaDialect::Xsd10);
    let mut sc = ValidateScratch::new();
    let opts = ValidateOptions::default();
    assert!(
        validate_xml_bytes(
            &xdoc,
            br#"<order id="7"><item>book</item><qty>3</qty></order>"#,
            &opts,
            &mut sc
        )
        .valid
    );
    assert!(
        !validate_xml_bytes(
            &xdoc,
            br#"<order><item>book</item><qty>3</qty></order>"#,
            &opts,
            &mut sc
        )
        .valid
    );
    assert!(
        !validate_xml_bytes(
            &xdoc,
            br#"<order id="7"><item>a</item><item>b</item><item>c</item><qty>3</qty></order>"#,
            &opts,
            &mut sc
        )
        .valid
    );

    // XSD 1.1 xs:assert must be rejected explicitly.
    let xsd11 = br#"
        <xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema">
            <xs:element name="x">
                <xs:complexType>
                    <xs:sequence/>
                    <xs:assert test="@a &gt; 0"/>
                </xs:complexType>
            </xs:element>
        </xs:schema>
    "#;
    assert!(matches!(
        load_xsd_schema(xsd11, &SchemaLoadOptions::default(), &EmptyResolver),
        Err(SchemaError::UnsupportedDialectFeature { .. })
    ));
}

#[test]
fn tier1_tier2_tier3_and_columnar_batch_parity() {
    let schemas: &[(&[u8], &[&[u8]])] = &[
        // Tier 1 pure streaming schema
        (
            br#"{
                "type": "object",
                "properties": {
                    "id": { "type": "integer", "minimum": 1, "maximum": 100 },
                    "code": { "type": "string", "pattern": "^[A-Z]{2}[0-9]+$" },
                    "tags": { "type": "array", "items": { "type": "string", "minLength": 1 } }
                },
                "required": ["id", "code"],
                "additionalProperties": false
            }"#,
            &[
                br#"{"id":10,"code":"AB12","tags":["x","y"]}"#,
                br#"{"id":0,"code":"AB12"}"#,
                br#"{"id":10,"code":"ab12"}"#,
                br#"{"id":10,"code":"AB12","extra":1}"#,
                br#"{"id":10,"code":"AB12","tags":[""]}"#,
            ],
        ),
        // Tier 2 schema (uniqueItems / oneOf)
        (
            br#"{
                "oneOf": [
                    { "type": "object", "properties": { "a": { "type": "integer" } }, "required": ["a"], "additionalProperties": false },
                    { "type": "object", "properties": { "b": { "type": "string" } }, "required": ["b"], "additionalProperties": false }
                ]
            }"#,
            &[
                br#"{"a":1}"#,
                br#"{"b":"hi"}"#,
                br#"{"a":1,"b":"hi"}"#,
                br#"{}"#,
            ],
        ),
        // Tier 3 schema (unevaluatedProperties)
        (
            br#"{
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "allOf": [{ "properties": { "x": { "type": "integer" } }, "required": ["x"] }],
                "unevaluatedProperties": false
            }"#,
            &[br#"{"x":1}"#, br#"{"x":1,"y":2}"#, br#"{}"#],
        ),
    ];

    let mut sc = ValidateScratch::new();
    let opts = ValidateOptions::default();
    for (si, (raw_schema, samples)) in schemas.iter().enumerate() {
        let doc = load_js(raw_schema);
        if si == 0 {
            assert_eq!(doc.node(doc.root).unwrap().tier, ExecTier::Tier1Stream);
        }
        for sample in *samples {
            let r_bytes = validate_json_bytes(&doc, sample, &opts, &mut sc);
            let tape = json::build(sample).expect("build json tape");
            let r_tape = validate_tape(&doc, &tape, &opts, &mut sc);
            assert_eq!(
                r_bytes.valid,
                r_tape.valid,
                "schema {si} parity mismatch for {}",
                String::from_utf8_lossy(sample)
            );
        }
    }

    // Columnar validate_batch_named == validate_tape parity
    let col_schema = load_js(
        br#"{
            "type": "object",
            "properties": {
                "score": { "type": "integer", "minimum": 0, "maximum": 100 },
                "label": { "type": "string", "minLength": 2 }
            },
            "required": ["score", "label"]
        }"#,
    );
    let make_batch = |scores: Vec<i64>, labels: &[&str]| {
        let mut b =
            VectorBatch::new_with_schema(&[LogicalType::Int64, LogicalType::Utf8], scores.len());
        b.columns[0] = ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(scores));
        let views = labels
            .iter()
            .map(|s| StringView::new_inline(s.as_bytes()))
            .collect();
        b.columns[1] = ColumnVector::new(
            LogicalType::Utf8,
            ColumnData::StringView {
                views,
                buffers: BufferBackingList::Empty,
            },
        );
        b.raw_len = labels.len();
        b
    };

    let good_batch = make_batch(vec![10, 50, 100], &["ok", "yes", "great"]);
    assert!(
        validate_batch_named(
            &col_schema,
            &good_batch,
            &["score", "label"],
            &opts,
            &mut sc
        )
        .valid
    );
    for (s, l) in [(10, "ok"), (50, "yes"), (100, "great")] {
        let j = format!(r#"{{"score":{s},"label":"{l}"}}"#);
        let t = json::build(j.as_bytes()).unwrap();
        assert!(validate_tape(&col_schema, &t, &opts, &mut sc).valid);
    }

    let bad_batch = make_batch(vec![10, 150, 20], &["ok", "yes", "x"]);
    assert!(
        !validate_batch_named(&col_schema, &bad_batch, &["score", "label"], &opts, &mut sc).valid
    );
    let bad_tape = json::build(br#"{"score":150,"label":"yes"}"#).unwrap();
    assert!(!validate_tape(&col_schema, &bad_tape, &opts, &mut sc).valid);
}

#[test]
fn subsumption_zero_fp_witness_verification_across_domains() {
    let sub_opts = SubsumptionOptions::default();

    // Numeric bounds + multipleOf
    let n1 = load_js(br#"{"type":"integer","minimum":0,"maximum":20,"multipleOf":4}"#);
    let n2 = load_js(br#"{"type":"integer","minimum":0,"maximum":20,"multipleOf":2}"#);
    assert_eq!(is_subschema(&n1, &n2, &sub_opts), SubsumptionVerdict::Yes);
    assert_subschema_no_verified(&n2, &n1, false);

    // Regex containment
    let r1 = load_js(br#"{"type":"string","pattern":"^[a-z]+$"}"#);
    let r2 = load_js(br#"{"type":"string","pattern":"^[a-z0-9]+$"}"#);
    assert_eq!(is_subschema(&r1, &r2, &sub_opts), SubsumptionVerdict::Yes);
    assert_subschema_no_verified(&r2, &r1, false);

    // Object properties & required
    let o1 = load_js(br#"{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false}"#);
    let o2 = load_js(br#"{"type":"object","properties":{"a":{"type":"number"},"b":{"type":"string"}},"required":["a"]}"#);
    assert_eq!(is_subschema(&o1, &o2, &sub_opts), SubsumptionVerdict::Yes);
    assert_subschema_no_verified(&o2, &o1, false);

    // Array items & bounds
    let a1 = load_js(
        br#"{"type":"array","items":{"type":"integer","minimum":1},"minItems":2,"maxItems":4}"#,
    );
    let a2 = load_js(br#"{"type":"array","items":{"type":"number"},"minItems":1}"#);
    assert_eq!(is_subschema(&a1, &a2, &sub_opts), SubsumptionVerdict::Yes);
    assert_subschema_no_verified(&a2, &a1, false);

    // Recursive $ref schemas
    let rec1 = load_js(
        br##"{
            "$defs": { "node": { "type":"object", "properties": { "v":{"type":"integer"}, "next":{"$ref":"#/$defs/node"} }, "required":["v"], "additionalProperties":false } },
            "$ref": "#/$defs/node"
        }"##,
    );
    let rec2 = load_js(
        br##"{
            "$defs": { "node": { "type":"object", "properties": { "v":{"type":"number"}, "next":{"$ref":"#/$defs/node"} }, "required":["v"] } },
            "$ref": "#/$defs/node"
        }"##,
    );
    assert_eq!(
        is_subschema(&rec1, &rec2, &sub_opts),
        SubsumptionVerdict::Yes
    );
    assert_subschema_no_verified(&rec2, &rec1, false);

    // XSD 1.0 content model subsumption (CountingAutomaton)
    let x1 = load_xsd_schema(
        br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="doc"><xs:complexType><xs:sequence><xs:element name="a" type="xs:int" minOccurs="2" maxOccurs="3"/></xs:sequence></xs:complexType></xs:element></xs:schema>"#,
        &SchemaLoadOptions::default(),
        &EmptyResolver,
    )
    .unwrap();
    let x2 = load_xsd_schema(
        br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="doc"><xs:complexType><xs:sequence><xs:element name="a" type="xs:int" minOccurs="1" maxOccurs="5"/></xs:sequence></xs:complexType></xs:element></xs:schema>"#,
        &SchemaLoadOptions::default(),
        &EmptyResolver,
    )
    .unwrap();
    assert_eq!(is_subschema(&x1, &x2, &sub_opts), SubsumptionVerdict::Yes);
    let xv = is_subschema(&x2, &x1, &sub_opts);
    assert!(!xv.is_yes(), "x2 is not a subschema of x1");
    if let SubsumptionVerdict::No(ce) = xv {
        let mut sc = ValidateScratch::new();
        let opts = ValidateOptions::default();
        assert!(validate_xml_bytes(&x2, ce.witness_json.as_bytes(), &opts, &mut sc).valid);
        assert!(!validate_xml_bytes(&x1, ce.witness_json.as_bytes(), &opts, &mut sc).valid);
    }
}

#[test]
fn impact_analysis_and_phased_migration_planning() {
    let old_js = br#"{
        "title": "accounts",
        "type": "object",
        "properties": {
            "id": { "type": "integer" },
            "email": { "type": "string" }
        },
        "required": ["id"],
        "additionalProperties": false
    }"#;
    let compat_js = br#"{
        "title": "accounts",
        "type": "object",
        "properties": {
            "id": { "type": "integer" },
            "email": { "type": "string" },
            "nickname": { "type": "string" }
        },
        "required": ["id"],
        "additionalProperties": false
    }"#;
    let breaking_js = br#"{
        "title": "accounts",
        "type": "object",
        "properties": {
            "id": { "type": "integer" },
            "email": { "type": "string" },
            "org_id": { "type": "integer" }
        },
        "required": ["id", "org_id"]
    }"#;

    let rep_ok = analyze_json_schema_impact(
        old_js,
        compat_js,
        CompatMode::Backward,
        &SchemaLoadOptions::default(),
        &EmptyResolver,
        &SubsumptionOptions::default(),
    )
    .unwrap();
    assert_eq!(rep_ok.verdict, CompatVerdict::Compatible);
    assert!(
        rep_ok
            .migration
            .safe_ddl
            .iter()
            .any(|s| s.contains("ADD COLUMN \"nickname\"") || s.contains("ADD COLUMN nickname")),
        "safe_ddl={:?}",
        rep_ok.migration.safe_ddl
    );

    let rep_brk = analyze_json_schema_impact(
        old_js,
        breaking_js,
        CompatMode::Backward,
        &SchemaLoadOptions::default(),
        &EmptyResolver,
        &SubsumptionOptions::default(),
    )
    .unwrap();
    assert_eq!(rep_brk.verdict, CompatVerdict::Breaking);
    assert!(rep_brk.migration.requires_data_scan);
    assert!(!rep_brk.migration.phases.is_empty());

    let d_old = load_js(old_js);
    let d_new = load_js(breaking_js);
    let direct = analyze_impact(
        &d_old,
        &d_new,
        CompatMode::Full,
        &SubsumptionOptions::default(),
    );
    assert_eq!(direct.verdict, CompatVerdict::Breaking);
    let plan = plan_migration(&d_old, &d_new, &direct);
    assert!(plan.requires_data_scan);
}

#[test]
fn infer_one_pass_and_two_pass_guarantee_100_percent_validation() {
    let ndjson = concat!(
        r#"{"id":1,"status":"open","date":"2024-02-30","meta":{"k1":1,"k2":2}}"#,
        "\n",
        r#"{"id":2,"status":"closed","date":"2024-02-30","meta":{"k3":3,"k4":4}}"#,
        "\n",
        r#"{"id":3,"status":"open","date":"2024-05-01","meta":{"k5":5,"k6":6}}"#,
        "\n",
        r#"{"id":4,"status":"pending","date":"2024-05-02","meta":{"k7":7,"k8":8}}"#,
        "\n",
        r#"{"id":5,"status":"open","date":"2024-05-03","extra":true}"#,
        "\n",
    );
    let vopts = ValidateOptions::default();
    let doc2 = infer_ndjson_two_pass(ndjson.as_bytes(), InferOptions::default(), &vopts)
        .expect("two-pass ndjson infer");
    let mut sc = ValidateScratch::new();
    for line in ndjson.lines() {
        let rep = validate_json_bytes(&doc2, line.as_bytes(), &vopts, &mut sc);
        assert!(
            rep.valid,
            "2-pass record failed validation: {line} -> {:?}",
            rep.details
        );
    }

    // Single JSON two-pass + SchemaInferrer::finish_two_pass_json
    let single = br#"{"when":"2024-02-30","score":42,"tags":["a","b"]}"#;
    let sdoc = infer_json_two_pass(single, InferOptions::default(), &vopts).unwrap();
    assert!(validate_json_bytes(&sdoc, single, &vopts, &mut sc).valid);

    let recs: &[&[u8]] = &[
        br#"{"kind":"a","v":1}"#,
        br#"{"kind":"a","v":2}"#,
        br#"{"kind":"b","w":"x"}"#,
        br#"{"kind":"b","w":"y"}"#,
        br#"{"kind":"a","v":3,"extra":"surprise"}"#,
    ];
    let mut inf = SchemaInferrer::new(InferOptions::default());
    for r in recs {
        inf.observe_json(r).unwrap();
    }
    let two = inf.finish_two_pass_json(recs, &vopts).unwrap();
    for r in recs {
        assert!(
            validate_json_bytes(&two, r, &vopts, &mut sc).valid,
            "finish_two_pass_json failed for {}",
            String::from_utf8_lossy(r)
        );
    }

    // 1-pass convenience
    assert!(
        infer_json(br#"{"ok":true}"#, InferOptions::default())
            .unwrap()
            .compiled
    );
}

#[test]
fn codegen_all_five_targets_and_recursive_cycle_boxing() {
    let rec_schema = load_js(
        br##"{
            "title": "TreeNode",
            "type": "object",
            "properties": {
                "label": { "type": "string" },
                "count": { "type": "integer" },
                "next": { "$ref": "#" }
            },
            "required": ["label"]
        }"##,
    );

    let mut opts = CodegenOptions::default();
    opts.root_name = "TreeNode".into();
    opts.rust_serde = true;

    let rust = codegen::emit(&rec_schema, CodegenTarget::Rust, &opts).unwrap();
    assert!(rust.contains("pub struct TreeNode"), "{rust}");
    assert!(
        rust.contains("Box<TreeNode>"),
        "cycle must be boxed: {rust}"
    );
    assert!(rust.contains("Serialize"), "{rust}");

    let ts = codegen::emit(&rec_schema, CodegenTarget::TypeScript, &opts).unwrap();
    assert!(ts.contains("export interface TreeNode"), "{ts}");

    let py_dc = codegen::emit(&rec_schema, CodegenTarget::Python, &opts).unwrap();
    assert!(py_dc.contains("@dataclass"), "{py_dc}");
    assert!(py_dc.contains("class TreeNode"), "{py_dc}");

    opts.python_style = PythonStyle::TypedDict;
    let py_td = codegen::emit(&rec_schema, CodegenTarget::Python, &opts).unwrap();
    assert!(py_td.contains("TypedDict"), "{py_td}");

    let sql = codegen::emit(&rec_schema, CodegenTarget::SqlDdl, &opts).unwrap();
    assert!(sql.contains("CREATE TABLE"), "{sql}");

    let js_out = codegen::emit(&rec_schema, CodegenTarget::JsonSchema202012, &opts).unwrap();
    let reparsed = load_js(js_out.as_bytes());
    assert!(check_js(&reparsed, br#"{"label":"root","count":1}"#));
}

#[test]
fn cli_check_schema_and_schema_subcommands_smoke() {
    let dir = TempDir::new("cli");
    let schema = dir.write(
        "user.schema.json",
        br#"{
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "id": { "type": "integer", "minimum": 1 },
                "name": { "type": "string", "minLength": 1 }
            },
            "required": ["id", "name"],
            "additionalProperties": false
        }"#,
    );
    let schema_v2_ok = dir.write(
        "user_v2_ok.schema.json",
        br#"{
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "id": { "type": "integer", "minimum": 1 },
                "name": { "type": "string", "minLength": 1 },
                "nick": { "type": "string" }
            },
            "required": ["id", "name"]
        }"#,
    );
    let schema_v2_brk = dir.write(
        "user_v2_brk.schema.json",
        br#"{
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "id": { "type": "integer", "minimum": 100 },
                "name": { "type": "string", "minLength": 1 },
                "org_id": { "type": "integer" }
            },
            "required": ["id", "name", "org_id"]
        }"#,
    );
    let good_json = dir.write("good.json", br#"{"id":1,"name":"ada"}"#);
    let bad_json = dir.write("bad.json", br#"{"id":0,"name":""}"#);
    let good_ndjson = dir.write(
        "good.ndjson",
        b"{\"id\":1,\"name\":\"a\"}\n{\"id\":2,\"name\":\"b\"}\n",
    );
    let bad_ndjson = dir.write(
        "bad.ndjson",
        b"{\"id\":1,\"name\":\"a\"}\n{\"id\":-5,\"name\":\"b\"}\n",
    );
    let good_yaml = dir.write("good.yaml", b"id: 7\nname: grace\n");
    let good_csv = dir.write("good.csv", b"id,name\n1,ada\n2,bob\n");
    let xsd = dir.write(
        "note.xsd",
        br#"<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema"><xs:element name="note" type="xs:string"/></xs:schema>"#,
    );
    let good_xml = dir.write("note.xml", b"<note>hello</note>");
    let ddl = dir.write(
        "t.sql",
        b"CREATE TABLE t (id BIGINT NOT NULL, name TEXT NOT NULL);",
    );
    let bad_schema = dir.write("broken.schema.json", b"{not valid json");

    // help schema & help check
    let hs = run_cli(&["help", "schema"], None);
    assert_eq!(code(&hs), 0);
    assert!(stdout_s(&hs).contains("stury schema"));
    let hc = run_cli(&["help", "check"], None);
    assert_eq!(code(&hc), 0);
    assert!(stdout_s(&hc).contains("--schema"));

    // check --schema & validate --schema across JSON, NDJSON, YAML, CSV, XML, SQL DDL
    let sp = schema.to_str().unwrap();
    assert_eq!(
        code(&run_cli(
            &["check", "--schema", sp, good_json.to_str().unwrap()],
            None
        )),
        0
    );
    assert_eq!(
        code(&run_cli(
            &["validate", "--schema", sp, good_json.to_str().unwrap()],
            None
        )),
        0
    );
    assert_eq!(
        code(&run_cli(
            &["check", "--schema", sp, good_ndjson.to_str().unwrap()],
            None
        )),
        0
    );
    assert_eq!(
        code(&run_cli(
            &["check", "--schema", sp, good_yaml.to_str().unwrap()],
            None
        )),
        0
    );
    assert_eq!(
        code(&run_cli(
            &["check", "--schema", sp, good_csv.to_str().unwrap()],
            None
        )),
        0
    );
    assert_eq!(
        code(&run_cli(
            &[
                "check",
                "--schema",
                xsd.to_str().unwrap(),
                good_xml.to_str().unwrap()
            ],
            None
        )),
        0
    );
    assert_eq!(
        code(&run_cli(
            &[
                "check",
                "--schema",
                ddl.to_str().unwrap(),
                good_json.to_str().unwrap()
            ],
            None
        )),
        0
    );

    // validation failures -> exit 1 (text & json)
    let fail_txt = run_cli(&["check", "--schema", sp, bad_json.to_str().unwrap()], None);
    assert_eq!(code(&fail_txt), 1, "stderr={}", stderr_s(&fail_txt));
    assert!(!stderr_s(&fail_txt).is_empty());

    let fail_js = run_cli(
        &[
            "check",
            "--schema",
            sp,
            "--format",
            "json",
            bad_ndjson.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code(&fail_js), 1);
    let fail_val = parse_json(&fail_js.stdout);
    assert!(!jbool(&fail_val, "valid"));
    assert_eq!(ju64(&fail_val, "files_checked"), 1);
    assert!(ju64(&fail_val, "error_count") >= 1);
    let fail_errs = jlist(&fail_val, "errors");
    assert_eq!(ju64(&fail_errs[0], "record"), 2);

    // broken schema -> exit 2
    assert_eq!(
        code(&run_cli(
            &[
                "check",
                "--schema",
                bad_schema.to_str().unwrap(),
                good_json.to_str().unwrap()
            ],
            None
        )),
        2
    );

    // schema infer (--two-pass, --dialect, --out)
    let inferred_path = dir.path("out.schema.json");
    let inf_out = run_cli(
        &[
            "schema",
            "infer",
            "--two-pass",
            "--dialect",
            "json-schema",
            "--out",
            inferred_path.to_str().unwrap(),
            good_ndjson.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code(&inf_out), 0, "stderr={}", stderr_s(&inf_out));
    assert_eq!(
        code(&run_cli(
            &[
                "check",
                "--schema",
                inferred_path.to_str().unwrap(),
                good_ndjson.to_str().unwrap()
            ],
            None
        )),
        0
    );
    let inf_sql = run_cli(
        &[
            "schema",
            "infer",
            "--dialect",
            "sql-ddl",
            good_ndjson.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code(&inf_sql), 0);
    assert!(stdout_s(&inf_sql).contains("CREATE TABLE"));

    // schema impact (compatible -> 0, breaking -> 1, --format json)
    let imp_ok = run_cli(
        &[
            "schema",
            "impact",
            sp,
            schema_v2_ok.to_str().unwrap(),
            "--mode",
            "backward",
        ],
        None,
    );
    assert_eq!(
        code(&imp_ok),
        0,
        "out={} err={}",
        stdout_s(&imp_ok),
        stderr_s(&imp_ok)
    );

    let imp_brk = run_cli(
        &[
            "schema",
            "impact",
            sp,
            schema_v2_brk.to_str().unwrap(),
            "--mode",
            "backward",
            "--format",
            "json",
        ],
        None,
    );
    assert_eq!(code(&imp_brk), 1);
    let imp_val = parse_json(&imp_brk.stdout);
    assert_eq!(jstr(&imp_val, "mode"), "backward");
    assert_eq!(jstr(&imp_val, "verdict"), "breaking");
    assert!(jbool(&imp_val, "requires_data_scan"));
    assert!(!jlist(&imp_val, "findings").is_empty());

    // schema migrate (--table + --format text|json)
    let mig = run_cli(
        &[
            "schema",
            "migrate",
            sp,
            schema_v2_brk.to_str().unwrap(),
            "--table",
            "users",
        ],
        None,
    );
    assert_eq!(code(&mig), 0);
    assert!(stdout_s(&mig).contains("users"), "{}", stdout_s(&mig));
    let mig_js = run_cli(
        &[
            "schema",
            "migrate",
            sp,
            schema_v2_ok.to_str().unwrap(),
            "--table",
            "users",
            "--format",
            "json",
        ],
        None,
    );
    assert_eq!(code(&mig_js), 0);
    let mig_val = parse_json(&mig_js.stdout);
    assert_eq!(jstr(&mig_val, "verdict"), "compatible");
    assert!(!jbool(&mig_val, "requires_data_scan"));
    let safe_ddl = jlist(&mig_val, "safe_ddl");
    assert!(
        safe_ddl.iter().any(|v| {
            matches!(v, ScalarValue::Utf8(s) if s.contains("ADD COLUMN \"nick\"") || s.contains("ADD COLUMN nick"))
        }),
        "safe_ddl={safe_ddl:?}"
    );

    // schema codegen (all 5 targets)
    let cg_rs = run_cli(
        &[
            "schema", "codegen", sp, "--target", "rust", "--name", "User", "--serde",
        ],
        None,
    );
    assert_eq!(code(&cg_rs), 0);
    assert!(stdout_s(&cg_rs).contains("pub struct User"));
    assert!(stdout_s(&cg_rs).contains("Serialize"));

    let cg_ts = run_cli(
        &["schema", "codegen", sp, "--target", "ts", "--name", "User"],
        None,
    );
    assert_eq!(code(&cg_ts), 0);
    assert!(stdout_s(&cg_ts).contains("interface User"));

    let cg_py = run_cli(
        &[
            "schema",
            "codegen",
            sp,
            "--target",
            "python",
            "--name",
            "User",
            "--python-style",
            "typeddict",
        ],
        None,
    );
    assert_eq!(code(&cg_py), 0);
    assert!(stdout_s(&cg_py).contains("TypedDict"));

    let cg_sql = run_cli(
        &["schema", "codegen", sp, "--target", "sql", "--name", "User"],
        None,
    );
    assert_eq!(code(&cg_sql), 0);
    assert!(stdout_s(&cg_sql).contains("CREATE TABLE"));

    let cg_js = run_cli(&["schema", "codegen", sp, "--target", "json-schema"], None);
    assert_eq!(code(&cg_js), 0);
    let cg_val = parse_json(&cg_js.stdout);
    assert!(jstr(&cg_val, "$schema").contains("json-schema.org"));
}

#[test]
fn cli_fs_resolver_external_ref_and_security_guards() {
    let root = TempDir::new("fsres");
    let schemas_dir = root.path("schemas");
    let sub_dir = schemas_dir.join("sub");
    fs::create_dir_all(&sub_dir).expect("mkdir sub");

    let outside = root.write("outside.json", br#"{"type":"string"}"#);
    fs::write(
        schemas_dir.join("common.json"),
        br#"{"type":"integer","minimum":10}"#,
    )
    .unwrap();
    fs::write(
        sub_dir.join("leaf.json"),
        br#"{"type":"string","minLength":3}"#,
    )
    .unwrap();
    let valid_ref_schema = schemas_dir.join("main.schema.json");
    fs::write(
        &valid_ref_schema,
        br#"{
            "type": "object",
            "properties": {
                "n": { "$ref": "common.json" },
                "s": { "$ref": "sub/leaf.json" }
            },
            "required": ["n", "s"]
        }"#,
    )
    .unwrap();

    let good = root.write("good.json", br#"{"n":15,"s":"abc"}"#);
    let bad = root.write("bad.json", br#"{"n":5,"s":"ab"}"#);

    assert_eq!(
        code(&run_cli(
            &[
                "check",
                "--schema",
                valid_ref_schema.to_str().unwrap(),
                good.to_str().unwrap()
            ],
            None
        )),
        0
    );
    let bad_out = run_cli(
        &[
            "check",
            "--schema",
            valid_ref_schema.to_str().unwrap(),
            "--format",
            "json",
            bad.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code(&bad_out), 1);
    let bad_val = parse_json(&bad_out.stdout);
    assert!(!jbool(&bad_val, "valid"));
    assert_eq!(ju64(&bad_val, "error_count"), 2);

    // Reject file:// URI
    let file_uri = schemas_dir.join("file_uri.schema.json");
    fs::write(&file_uri, br#"{"$ref":"file:///etc/passwd"}"#).unwrap();
    assert_eq!(
        code(&run_cli(
            &[
                "check",
                "--schema",
                file_uri.to_str().unwrap(),
                good.to_str().unwrap()
            ],
            None
        )),
        2
    );

    // Reject ../ parent directory traversal even when target exists
    let trav = schemas_dir.join("trav.schema.json");
    fs::write(&trav, br#"{"$ref":"../outside.json"}"#).unwrap();
    assert_eq!(
        code(&run_cli(
            &[
                "check",
                "--schema",
                trav.to_str().unwrap(),
                good.to_str().unwrap()
            ],
            None
        )),
        2
    );

    // Reject absolute path $ref
    let abs_schema = schemas_dir.join("abs.schema.json");
    let abs_ref = format!(r#"{{"$ref":"{}"}}"#, outside.to_str().unwrap());
    fs::write(&abs_schema, abs_ref.as_bytes()).unwrap();
    assert_eq!(
        code(&run_cli(
            &[
                "check",
                "--schema",
                abs_schema.to_str().unwrap(),
                good.to_str().unwrap()
            ],
            None
        )),
        2
    );

    // Reject symlink escaping schema directory
    #[cfg(unix)]
    {
        let escape_link = schemas_dir.join("escape.json");
        std::os::unix::fs::symlink(&outside, &escape_link).expect("create symlink");
        let sym_schema = schemas_dir.join("sym.schema.json");
        fs::write(&sym_schema, br#"{"$ref":"escape.json"}"#).unwrap();
        assert_eq!(
            code(&run_cli(
                &[
                    "check",
                    "--schema",
                    sym_schema.to_str().unwrap(),
                    good.to_str().unwrap()
                ],
                None
            )),
            2
        );
    }

    // Cumulative resolved bytes capped by --max-memory across multiple $refs
    let pad = " ".repeat(200);
    let p1 = format!(r#"{{"type":"integer","description":"{pad}"}}"#);
    let p2 = format!(r#"{{"type":"string","description":"{pad}"}}"#);
    fs::write(schemas_dir.join("big1.json"), p1.as_bytes()).unwrap();
    fs::write(schemas_dir.join("big2.json"), p2.as_bytes()).unwrap();
    let multi_ref = schemas_dir.join("multi_ref.schema.json");
    fs::write(
        &multi_ref,
        br#"{"type":"object","properties":{"a":{"$ref":"big1.json"},"b":{"$ref":"big2.json"}}}"#,
    )
    .unwrap();
    // Each ref file is ~235 bytes; cap of 350 allows schema + first ref, rejects cumulative second ref.
    let capped = run_cli(
        &[
            "check",
            "--schema",
            multi_ref.to_str().unwrap(),
            "--max-memory",
            "350",
            good.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code(&capped), 2, "stderr={}", stderr_s(&capped));
}

#[test]
fn cli_schema_load_bounds_and_dialect_detection() {
    let dir = TempDir::new("bounds");
    let js = dir.write(
        "s.schema.json",
        br#"{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"string"}},"required":["a","b"]}"#,
    );
    let ddl = dir.write(
        "t.sql",
        b"CREATE TABLE t (id BIGINT NOT NULL, name TEXT NOT NULL, score INT NOT NULL);",
    );
    let good = dir.write(
        "good.json",
        br#"{"a":1,"b":"ok","id":1,"name":"x","score":2}"#,
    );

    // Bounded schema file read enforces --max-memory
    let oom = run_cli(
        &[
            "check",
            "--schema",
            js.to_str().unwrap(),
            "--max-memory",
            "16",
            good.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code(&oom), 5, "stderr={}", stderr_s(&oom));

    // --max-nodes wired to both JSON Schema and SQL DDL loaders
    let js_nodes = run_cli(
        &[
            "check",
            "--schema",
            js.to_str().unwrap(),
            "--max-nodes",
            "1",
            good.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code(&js_nodes), 2, "stderr={}", stderr_s(&js_nodes));
    let ddl_nodes = run_cli(
        &[
            "check",
            "--schema",
            ddl.to_str().unwrap(),
            "--max-nodes",
            "1",
            good.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code(&ddl_nodes), 2, "stderr={}", stderr_s(&ddl_nodes));

    // detect_dialect: multi-byte UTF-8 straddling byte 16 + tab/newline whitespace on extensionless DDL
    let utf8_ddl = dir.write(
        "ddl_noext_comment",
        "-- hello world ééé\nCREATE\tTABLE items (id BIGINT NOT NULL);\n".as_bytes(),
    );
    let nl_ddl = dir.write(
        "ddl_noext_nl",
        b"CREATE\nTABLE items (id BIGINT NOT NULL);\n",
    );
    let item = dir.write("item.json", br#"{"id":42}"#);
    let r1 = run_cli(
        &[
            "check",
            "--schema",
            utf8_ddl.to_str().unwrap(),
            item.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code(&r1), 0, "stderr={}", stderr_s(&r1));
    let r2 = run_cli(
        &[
            "check",
            "--schema",
            nl_ddl.to_str().unwrap(),
            item.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code(&r2), 0, "stderr={}", stderr_s(&r2));
}

#[test]
fn cli_check_schema_piped_stdin_multifile_syntax_and_precedence() {
    let dir = TempDir::new("check_ext");
    let schema = dir.write(
        "s.schema.json",
        br#"{
            "type": "object",
            "properties": {
                "id": { "type": "integer", "minimum": 1 },
                "name": { "type": "string" }
            },
            "required": ["id", "name"]
        }"#,
    );
    let sp = schema.to_str().unwrap();
    let good = dir.write("good.json", br#"{"id":1,"name":"ada"}"#);
    let bad = dir.write("bad.json", br#"{"id":0,"name":"ada"}"#);

    // Piped stdin: valid and invalid
    let stdin_ok = run_cli(
        &["check", "--schema", sp],
        Some(br#"{"id":2,"name":"grace"}"#),
    );
    assert_eq!(code(&stdin_ok), 0, "stderr={}", stderr_s(&stdin_ok));
    let stdin_bad = run_cli(
        &["check", "--schema", sp, "--format", "json"],
        Some(br#"{"id":-1,"name":"grace"}"#),
    );
    assert_eq!(code(&stdin_bad), 1);
    let sb_val = parse_json(&stdin_bad.stdout);
    assert!(!jbool(&sb_val, "valid"));
    assert_eq!(jstr(&jlist(&sb_val, "errors")[0], "file"), "<stdin>");

    // Multi-file check --schema
    let multi = run_cli(
        &[
            "check",
            "--schema",
            sp,
            "--format",
            "json",
            good.to_str().unwrap(),
            bad.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code(&multi), 1);
    let mv = parse_json(&multi.stdout);
    assert!(!jbool(&mv, "valid"));
    assert_eq!(ju64(&mv, "files_checked"), 2);
    assert_eq!(ju64(&mv, "error_count"), 1);
    assert!(jstr(&jlist(&mv, "errors")[0], "file").ends_with("bad.json"));

    // Corrupt YAML, TOML, and CSV normalize to exit 1 + valid JSON syntax finding
    let bad_yaml = dir.write("bad.yaml", b"id: [unclosed\n");
    let bad_toml = dir.write("bad.toml", b"id = [unclosed\n");
    let bad_csv = dir.write("bad.csv", b"id,name\n\"unclosed,val\n");
    for corrupt in [&bad_yaml, &bad_toml, &bad_csv] {
        let out = run_cli(
            &[
                "check",
                "--schema",
                sp,
                "--format",
                "json",
                corrupt.to_str().unwrap(),
            ],
            None,
        );
        assert_eq!(
            code(&out),
            1,
            "file={corrupt:?} stdout={} stderr={}",
            stdout_s(&out),
            stderr_s(&out)
        );
        let v = parse_json(&out.stdout);
        assert!(!jbool(&v, "valid"));
        let errs = jlist(&v, "errors");
        assert!(!errs.is_empty());
        assert_eq!(jstr(&errs[0], "rule"), "syntax");
    }

    // --to json --format text respects explicit --format text
    let prec = run_cli(
        &[
            "check",
            "--schema",
            sp,
            "--to",
            "json",
            "--format",
            "text",
            bad.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code(&prec), 1);
    assert!(stdout_s(&prec).is_empty(), "stdout={}", stdout_s(&prec));
    assert!(!stderr_s(&prec).is_empty());

    // -n / --null-input rejected cleanly with exit 2 (never hangs)
    assert_eq!(code(&run_cli(&["check", "--schema", sp, "-n"], None)), 2);
    assert_eq!(
        code(&run_cli(&["check", "--schema", sp, "--null-input"], None)),
        2
    );
}

#[test]
fn cli_schema_infer_two_pass_bounds_stdin_and_formats() {
    let dir = TempDir::new("infer_ext");

    // Piped stdin with --two-pass
    let stdin_inf = run_cli(
        &["schema", "infer", "--two-pass"],
        Some(br#"{"id":1,"tag":"ok"}"#),
    );
    assert_eq!(code(&stdin_inf), 0, "stderr={}", stderr_s(&stdin_inf));
    let stdin_schema_val = parse_json(&stdin_inf.stdout);
    assert!(jstr(&stdin_schema_val, "$schema").contains("json-schema.org"));

    // Non-JSON --two-pass (YAML and CSV)
    let yaml_f = dir.write("data.yaml", b"id: 1\nname: ada\n");
    let csv_f = dir.write("data.csv", b"id,name\n1,ada\n2,bob\n");
    let yaml_schema = dir.path("yaml.schema.json");
    let csv_schema = dir.path("csv.schema.json");
    let y_out = run_cli(
        &[
            "schema",
            "infer",
            "--two-pass",
            "--max-depth",
            "32",
            "--max-steps",
            "50000",
            "--out",
            yaml_schema.to_str().unwrap(),
            yaml_f.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code(&y_out), 0, "stderr={}", stderr_s(&y_out));
    assert_eq!(
        code(&run_cli(
            &[
                "check",
                "--schema",
                yaml_schema.to_str().unwrap(),
                yaml_f.to_str().unwrap()
            ],
            None
        )),
        0
    );

    let c_out = run_cli(
        &[
            "schema",
            "infer",
            "--two-pass",
            "--out",
            csv_schema.to_str().unwrap(),
            csv_f.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code(&c_out), 0, "stderr={}", stderr_s(&c_out));
    assert_eq!(
        code(&run_cli(
            &[
                "check",
                "--schema",
                csv_schema.to_str().unwrap(),
                csv_f.to_str().unwrap()
            ],
            None
        )),
        0
    );

    // Corrupt YAML fails instead of silently swallowing errors
    let bad_yaml = dir.write("corrupt.yaml", b"id: [unclosed\n");
    let bad_y_out = run_cli(
        &["schema", "infer", "--two-pass", bad_yaml.to_str().unwrap()],
        None,
    );
    assert_eq!(code(&bad_y_out), 5, "stderr={}", stderr_s(&bad_y_out));

    // Cumulative --max-memory enforced across NDJSON lines in --two-pass mode
    let mut nd = String::new();
    for i in 0..20 {
        nd.push_str(&format!(r#"{{"id":{i},"payload":"0123456789abcdef"}}"#));
        nd.push('\n');
    }
    let nd_f = dir.write("many.ndjson", nd.as_bytes());
    // Each line is ~40 bytes, total ~800 bytes -> cap 150 must fail cumulatively.
    let oom_inf = run_cli(
        &[
            "schema",
            "infer",
            "--two-pass",
            "--max-memory",
            "150",
            nd_f.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code(&oom_inf), 5, "stderr={}", stderr_s(&oom_inf));
}

#[test]
fn cli_schema_impact_cross_dir_refs_modes_and_migrate() {
    let dir = TempDir::new("impact_ext");
    let v1 = dir.path("v1");
    let v2_ok = dir.path("v2_ok");
    let v2_brk = dir.path("v2_brk");
    fs::create_dir_all(&v1).unwrap();
    fs::create_dir_all(&v2_ok).unwrap();
    fs::create_dir_all(&v2_brk).unwrap();

    let main_ref =
        br#"{"type":"object","properties":{"n":{"$ref":"common.json"}},"required":["n"]}"#;
    fs::write(v1.join("a.json"), main_ref).unwrap();
    fs::write(
        v1.join("common.json"),
        br#"{"type":"integer","minimum":10}"#,
    )
    .unwrap();

    fs::write(v2_ok.join("a.json"), main_ref).unwrap();
    fs::write(
        v2_ok.join("common.json"),
        br#"{"type":"integer","minimum":1}"#,
    )
    .unwrap();

    fs::write(v2_brk.join("a.json"), main_ref).unwrap();
    fs::write(
        v2_brk.join("common.json"),
        br#"{"type":"integer","minimum":100}"#,
    )
    .unwrap();

    // Cross-directory relative $ref: v1 -> v2_ok is backward compatible
    let ok_out = run_cli(
        &[
            "schema",
            "impact",
            v1.join("a.json").to_str().unwrap(),
            v2_ok.join("a.json").to_str().unwrap(),
            "--mode",
            "backward",
            "--format",
            "json",
        ],
        None,
    );
    assert_eq!(code(&ok_out), 0, "stderr={}", stderr_s(&ok_out));
    let ok_val = parse_json(&ok_out.stdout);
    assert_eq!(jstr(&ok_val, "verdict"), "compatible");

    // Cross-directory relative $ref: v1 -> v2_brk is breaking (would wrongly pass if resolved against v1)
    let brk_out = run_cli(
        &[
            "schema",
            "impact",
            v1.join("a.json").to_str().unwrap(),
            v2_brk.join("a.json").to_str().unwrap(),
            "--mode",
            "backward",
            "--format",
            "json",
        ],
        None,
    );
    assert_eq!(
        code(&brk_out),
        1,
        "out={} err={}",
        stdout_s(&brk_out),
        stderr_s(&brk_out)
    );
    let brk_val = parse_json(&brk_out.stdout);
    assert_eq!(jstr(&brk_val, "verdict"), "breaking");
    assert!(!jlist(&brk_val, "findings").is_empty());

    // --mode forward (v1 -> v2_brk is forward-compatible because L(v2_brk) ⊆ L(v1); v1 -> v2_ok is breaking)
    let fwd_ok = run_cli(
        &[
            "schema",
            "impact",
            v1.join("a.json").to_str().unwrap(),
            v2_brk.join("a.json").to_str().unwrap(),
            "--mode",
            "forward",
            "--format",
            "json",
        ],
        None,
    );
    assert_eq!(code(&fwd_ok), 0, "out={}", stdout_s(&fwd_ok));
    let fwd_ok_v = parse_json(&fwd_ok.stdout);
    assert_eq!(jstr(&fwd_ok_v, "mode"), "forward");
    assert_eq!(jstr(&fwd_ok_v, "verdict"), "compatible");

    let fwd_brk = run_cli(
        &[
            "schema",
            "impact",
            v1.join("a.json").to_str().unwrap(),
            v2_ok.join("a.json").to_str().unwrap(),
            "--mode",
            "forward",
            "--format",
            "json",
        ],
        None,
    );
    assert_eq!(code(&fwd_brk), 1);
    assert_eq!(jstr(&parse_json(&fwd_brk.stdout), "verdict"), "breaking");

    // --mode full (both directions checked)
    let full_brk = run_cli(
        &[
            "schema",
            "impact",
            v1.join("a.json").to_str().unwrap(),
            v2_ok.join("a.json").to_str().unwrap(),
            "--mode",
            "full",
            "--format",
            "json",
        ],
        None,
    );
    assert_eq!(code(&full_brk), 1);
    let full_v = parse_json(&full_brk.stdout);
    assert_eq!(jstr(&full_v, "mode"), "full");
    assert_eq!(jstr(&full_v, "verdict"), "breaking");

    // --to json --format text precedence on impact
    let imp_txt = run_cli(
        &[
            "schema",
            "impact",
            v1.join("a.json").to_str().unwrap(),
            v2_ok.join("a.json").to_str().unwrap(),
            "--to",
            "json",
            "--format",
            "text",
        ],
        None,
    );
    assert_eq!(code(&imp_txt), 0);
    assert!(stdout_s(&imp_txt).starts_with("mode: backward\n"));

    // migrate breaking JSON phases & no-op text output
    let old_m = dir.write(
        "old_m.json",
        br#"{"type":"object","properties":{"id":{"type":"integer"}},"required":["id"]}"#,
    );
    let new_m = dir.write(
        "new_m.json",
        br#"{"type":"object","properties":{"id":{"type":"integer"},"org":{"type":"integer"}},"required":["id","org"]}"#,
    );
    let mig_brk = run_cli(
        &[
            "schema",
            "migrate",
            old_m.to_str().unwrap(),
            new_m.to_str().unwrap(),
            "--table",
            "items",
            "--format",
            "json",
        ],
        None,
    );
    assert_eq!(code(&mig_brk), 0);
    let mv = parse_json(&mig_brk.stdout);
    assert_eq!(jstr(&mv, "verdict"), "breaking");
    assert!(jbool(&mv, "requires_data_scan"));
    let phases = jlist(&mv, "phases");
    assert!(!phases.is_empty());
    assert_eq!(ju64(&phases[0], "phase"), 1);
    assert!(!jlist(&phases[0], "sql").is_empty());

    let mig_noop = run_cli(
        &[
            "schema",
            "migrate",
            old_m.to_str().unwrap(),
            old_m.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(code(&mig_noop), 0);
    assert_eq!(
        stdout_s(&mig_noop),
        "-- No migration statements required.\n"
    );
}

#[test]
fn cli_schema_invalid_flags_arity_and_help() {
    let dir = TempDir::new("flags");
    let s = dir.write("s.json", br#"{"type":"object"}"#);
    let sp = s.to_str().unwrap();

    // Per-subcommand invalid flags and arity errors all exit 2
    for args in [
        &["schema", "migrate", sp, sp, "--mode", "forward"][..],
        &["schema", "infer", sp, "--mode", "backward"][..],
        &["schema", "infer", sp, "--target", "rust"][..],
        &["schema", "infer", sp, "--serde"][..],
        &["schema", "infer", sp, "--format", "json"][..],
        &["schema", "impact", sp, sp, "--two-pass"][..],
        &["schema", "impact", sp, sp, "--dialect", "sql-ddl"][..],
        &["schema", "impact", sp, sp, "--table", "t"][..],
        &["schema", "impact", sp, sp, "--name", "N"][..],
        &["schema", "impact", sp, sp, "--serde"][..],
        &[
            "schema", "codegen", sp, "--target", "rust", "--format", "json",
        ][..],
        &[
            "schema", "codegen", sp, "--target", "rust", "--mode", "backward",
        ][..],
        &["schema", "codegen", sp, "--target", "rust", "--two-pass"][..],
        &["schema", "impact", sp][..],
        &["schema", "migrate", sp][..],
        &["schema", "codegen"][..],
        &["schema", "codegen", sp, sp, "--target", "rust"][..],
        &["schema", "codegen", sp][..],
    ] {
        let out = run_cli(args, None);
        assert_eq!(
            code(&out),
            2,
            "expected exit 2 for {args:?}, got {} stderr={}",
            code(&out),
            stderr_s(&out)
        );
    }

    // Help text accuracy
    let hs = stdout_s(&run_cli(&["help", "schema"], None));
    for needle in [
        "--no-serde",
        "--out",
        "--table",
        "--max-nodes",
        "migrate",
        "5",
    ] {
        assert!(hs.contains(needle), "help schema missing '{needle}':\n{hs}");
    }
    let hc = stdout_s(&run_cli(&["help", "check"], None));
    for needle in ["--max-nodes", "--schema", "EXIT CODES"] {
        assert!(hc.contains(needle), "help check missing '{needle}':\n{hc}");
    }
}
