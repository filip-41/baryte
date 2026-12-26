//! End-to-end integration conformance tests for the Schema Engine (`ops::schema`) and CLI
//! (`stury check --schema`, `stury schema <infer|impact|migrate|codegen>`).

use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use stury::formats::json;
use stury::model::columnar::{
    BufferBackingList, ColumnData, ColumnVector, LogicalType, StringView, VectorBatch,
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
            .any(|s| s.contains("ADD COLUMN nickname"))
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
    assert!(
        stdout_s(&fail_js).contains("\"valid\":false"),
        "{}",
        stdout_s(&fail_js)
    );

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
    assert!(
        stdout_s(&imp_brk).contains("\"verdict\":\"breaking\""),
        "{}",
        stdout_s(&imp_brk)
    );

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
    assert!(
        stdout_s(&mig_js).contains("ALTER TABLE users ADD COLUMN nick"),
        "{}",
        stdout_s(&mig_js)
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
    assert!(stdout_s(&cg_js).contains("\"$schema\""));
}
