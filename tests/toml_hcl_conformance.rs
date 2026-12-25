//! Conformance, lossless CST round-trip, surgical editing, writer round-trip, and Odin
//! differential test suite for TOML 1.0/1.1 and HCL2 (`fmt-config`).

#![cfg(all(
    feature = "std",
    feature = "fmt-config",
    feature = "fmt-json",
    feature = "__columnar"
))]

use stury::formats::hcl::{
    self, HclAlignmentPolicy, HclCstAdapter, HclLimits, HclWriter, parse_hcl_cst,
    parse_hcl_cst_with_limits, project_hcl_tape, write_hcl,
};
use stury::formats::json::write::JsonWriter;
use stury::formats::toml::{
    self, TomlCstAdapter, TomlDateTimeKind, TomlLimits, TomlNumber, TomlParseOptions, TomlSpec,
    TomlWriter, parse_toml_cst_with_limits, parse_toml_cst_with_spec, parse_toml_datetime,
    parse_toml_number, parse_toml_tape, parse_toml_tape_with_options, project_toml_tape,
    validate_with_options, write_toml,
};
use stury::model::cst::driver::{
    EditStep, FactEdit, FactSelector, InsertSpec, Position, ValueSpec,
};
use stury::model::cst::editor::apply_edits;
use stury::model::cst::layout::EditError;
use stury::model::cst::source::SourceBuf;
use stury::model::cst::trivia::CommentPolicy;
use stury::model::facts::{FactKind, FactMask, FactStyle};
use stury::model::format::FormatId;
use stury::model::write::{FormatWriter, WriteError, WriteOptions};
use stury::model::{NodeKind, TreeTape};

fn tape_to_json(tape: &TreeTape<'_>) -> String {
    let mut out = Vec::new();
    let mut w = JsonWriter::new(
        FormatId::Json,
        WriteOptions {
            compact: true,
            ..WriteOptions::default()
        },
    )
    .expect("json writer");
    w.write_tree(tape, None, &mut out).expect("write json");
    String::from_utf8(out).expect("utf8").trim_end().to_owned()
}

fn parse_toml_str(s: &str, spec: TomlSpec) -> Result<stury::model::cst::CstTree, EditError> {
    parse_toml_cst_with_spec(SourceBuf::from_utf8(s.as_bytes().to_vec())?, spec)
}

fn parse_hcl_str(s: &str) -> Result<stury::model::cst::CstTree, EditError> {
    parse_hcl_cst(SourceBuf::from_utf8(s.as_bytes().to_vec())?)
}

fn run_odin_stury(fmt: &str, input: &str) -> Option<String> {
    let bin = std::path::Path::new("/Users/filip/Projects/stury/build/stury");
    if !bin.exists() {
        return None;
    }
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut child = Command::new(bin)
        .args(["--from", fmt, "-c"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(input.as_bytes()).ok()?;
    }
    let out = child.wait_with_output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8(out.stdout).ok()?.trim_end().to_owned())
}

// ================================================================================================
// TOML 1.0 / 1.1 SPEC & CST CONFORMANCE
// ================================================================================================

#[test]
fn toml_scalars_numbers_strings_and_escapes() {
    let src = r#"
# Header comment
bare_key = "hello\tworld\n\"\\"
'literal-key' = 'C:\Users\name\file.txt'
"" = "empty key"
"unicode \u00E9" = "caf\u00e9 \U0001F600"
ml_basic = """
Line 1 \
   continued
Has "one" and ""two"" quotes ""
"""
ml_lit = '''
Raw \n \t 'one' ''two''
'''
dec_pos = +1_000_000
dec_neg = -42
dec_min = -9223372036854775808
dec_max = 9223372036854775807
hex_val = 0xdead_beef
oct_val = 0o755
bin_val = 0b1101_0110
flt_std = 3.14_15
flt_exp = -1e+3
flt_inf = inf
flt_ninf = -inf
flt_nan = nan
b_true = true
b_false = false
v11_esc = "\e\x41"
"#;
    let tree = parse_toml_str(src, TomlSpec::V1_1).expect("parse toml 1.1");
    assert_eq!(tree.render(), src.as_bytes(), "lossless CST round-trip");

    let (tape, facts, prov) = project_toml_tape(&tree).expect("project toml");
    assert_eq!(tape.nodes().len(), prov.len());
    let facts = facts.expect("style and comment facts");
    assert!(facts.mask().contains(FactMask::COMMENT));
    assert!(facts.mask().contains(FactMask::STYLE));

    // Verify numeric parsing edge cases directly.
    assert_eq!(
        parse_toml_number(b"0x7fff_ffff_ffff_ffff"),
        Ok(TomlNumber::Int(i64::MAX, Some(FactStyle::Hex)))
    );
    assert!(parse_toml_number(b"0x8000_0000_0000_0000").is_err());
    assert_eq!(
        parse_toml_number(b"-9223372036854775808"),
        Ok(TomlNumber::Int(i64::MIN, None))
    );
    assert!(matches!(
        parse_toml_number(b"-inf"),
        Ok(TomlNumber::Float(f)) if f.is_infinite() && f.is_sign_negative()
    ));
    assert!(matches!(
        parse_toml_number(b"nan"),
        Ok(TomlNumber::Float(f)) if f.is_nan()
    ));

    // TOML 1.0 must reject `\e` and `\x41`.
    assert!(parse_toml_str(r#"a = "\e""#, TomlSpec::V1_0).is_err());
    assert!(parse_toml_str(r#"a = "\x41""#, TomlSpec::V1_0).is_err());
    assert!(parse_toml_str(r#"a = "\e\x41""#, TomlSpec::V1_1).is_ok());
}

#[test]
fn toml_temporal_forms_and_tape_projection() {
    let src = "\
odt_z = 1979-05-27T07:32:00Z\r\n\
odt_off = 1979-05-27T00:32:00-07:00\r\n\
odt_frac = 1979-05-27 07:32:00.999999Z\r\n\
ldt = 1979-05-27T07:32:00\r\n\
ld = 2024-02-29\r\n\
lt = 07:32:00.5\r\n\
v11_nosec = 1979-05-27T07:32Z\r\n\
v11_time = 07:32\r\n";

    // CRLF preserved losslessly.
    let tree = parse_toml_str(src, TomlSpec::V1_1).expect("parse temporal v1.1");
    assert_eq!(tree.render(), src.as_bytes());

    let (tape, _, _) = project_toml_tape(&tree).expect("project temporal");
    let mut kinds = Vec::new();
    let mut ki = 1;
    let end = tape.nodes().len();
    while ki < end {
        let vi = tape.next_sibling(ki);
        kinds.push(tape.nodes()[vi].kind());
        ki = tape.next_sibling(vi);
    }
    assert_eq!(
        kinds,
        vec![
            Some(NodeKind::Timestamp64),
            Some(NodeKind::Timestamp64),
            Some(NodeKind::Timestamp64),
            Some(NodeKind::Timestamp64),
            Some(NodeKind::Date32),
            Some(NodeKind::String),
            Some(NodeKind::Timestamp64),
            Some(NodeKind::String),
        ]
    );

    // Offset datetime and equivalent UTC datetime produce identical UTC ticks.
    let dt1 = parse_toml_datetime(b"1979-05-27T07:32:00Z", TomlSpec::V1_1).unwrap();
    let dt2 = parse_toml_datetime(b"1979-05-27T00:32:00-07:00", TomlSpec::V1_1).unwrap();
    assert_eq!(dt1.kind, TomlDateTimeKind::OffsetDateTime);
    assert_eq!(dt1.ticks, dt2.ticks);
    assert_eq!(dt1.tz_id, 1);

    let ldt = parse_toml_datetime(b"1979-05-27T07:32:00", TomlSpec::V1_1).unwrap();
    assert_eq!(ldt.kind, TomlDateTimeKind::LocalDateTime);
    assert_eq!(ldt.tz_id, 0);

    // TOML 1.0 rejects omitted seconds.
    assert!(parse_toml_datetime(b"1979-05-27T07:32Z", TomlSpec::V1_0).is_err());
    assert!(parse_toml_datetime(b"07:32", TomlSpec::V1_0).is_err());
    // Invalid dates/times rejected in both specs.
    for bad in [
        b"2023-02-29".as_slice(),
        b"2024-13-01",
        b"2024-01-32",
        b"25:00:00",
        b"07:32:60Z",
        b"1979-05-27T07:32:00+25:00",
    ] {
        assert!(
            parse_toml_datetime(bad, TomlSpec::V1_1).is_err(),
            "should reject {:?}",
            core::str::from_utf8(bad)
        );
    }
}

#[test]
fn toml_tables_dotted_keys_inline_tables_and_invalid_matrix() {
    // Valid complex table/dotted/AoT/inline-table document.
    let valid = r#"
a.b.c = 1
a.b.d = 2

inline_v11 = {
  k1 = 1, # trailing inline comment
  k2 = [1, 2, 3,],
}

[a.b.e]
f = 3

[super.sub]
x = 1

[super]
y = 2

[[fruits]]
name = "apple"

[fruits.physical]
color = "red"

[[fruits]]
name = "banana"
"#;
    let tree = parse_toml_str(valid, TomlSpec::V1_1).expect("valid toml 1.1");
    assert_eq!(tree.render(), valid.as_bytes());
    let (tape, _, _) = project_toml_tape(&tree).expect("project valid");
    let j = tape_to_json(&tape);
    assert!(j.contains(r#""a":{"b":{"c":1,"d":2,"e":{"f":3}}}"#));
    assert!(j.contains(r#""super":{"sub":{"x":1},"y":2}"#));
    assert!(
        j.contains(r#""fruits":[{"name":"apple","physical":{"color":"red"}},{"name":"banana"}]"#)
    );

    // TOML 1.0 rejects multiline inline tables and trailing commas in inline tables.
    assert!(parse_toml_str("t = {\n a = 1\n}\n", TomlSpec::V1_0).is_err());
    assert!(parse_toml_str("t = { a = 1, }\n", TomlSpec::V1_0).is_err());
    assert!(parse_toml_str("t = { a = 1, }\n", TomlSpec::V1_1).is_ok());

    // Invalid TOML matrix: duplicate keys, table redefinitions, inline/static extensions, bad syntax.
    let invalid_cases = [
        "a = 1\na = 2\n",
        "\"a\" = 1\na = 2\n",
        "a.b = 1\na.b = 2\n",
        "[a]\nx = 1\n[a]\ny = 2\n",
        "a.b = 1\n[a]\nc = 2\n",
        "[a.b]\nx = 1\n[a]\nb.y = 2\n",
        "a = { b = 1 }\na.c = 2\n",
        "a = { b = 1 }\n[a.c]\nd = 2\n",
        "a = []\n[[a]]\nb = 1\n",
        "a = [{ b = 1 }]\n[a.c]\nd = 2\n",
        "[[a]]\nb = 1\n[a]\nc = 2\n",
        "x = 01\n",
        "x = 1__0\n",
        "x = 1_\n",
        "x = +0x10\n",
        "x = 1.\n",
        "x = .5\n",
        "x = INF\n",
        "x = \"bad\x01ctrl\"\n",
        "x = \"line1\nline2\"\n",
        "x = \"\\uD800\"\n",
        "x = \"\"\"\"\"\"\"\"\"\"\n",
        "x = 1\ry = 2\n", // lone CR
    ];
    for case in invalid_cases {
        assert!(
            toml::validate(case.as_bytes()).is_err(),
            "expected invalid TOML to be rejected: {case:?}"
        );
    }

    // Depth & node budgets.
    let deep = "a = [[[[[1]]]]]\n";
    assert!(
        parse_toml_cst_with_limits(
            SourceBuf::from_utf8(deep.as_bytes().to_vec()).unwrap(),
            TomlSpec::V1_1,
            TomlLimits {
                max_depth: 3,
                max_nodes: 0,
            },
        )
        .is_err()
    );
    assert!(
        parse_toml_cst_with_limits(
            SourceBuf::from_utf8(b"a = 1\nb = 2\nc = 3\n".to_vec()).unwrap(),
            TomlSpec::V1_1,
            TomlLimits {
                max_depth: 64,
                max_nodes: 2,
            },
        )
        .is_err()
    );
}

#[test]
fn toml_lossless_edits_preserve_comments_headers_and_formatting() {
    let src = "\
# File banner comment

title = 'My App' # app title
port = 0x1f90

# Server section banner
[server]
  host = \"127.0.0.1\" # loopback
  workers = 4

# Fruits array
[[fruits]]
name = \"apple\"

[fruits.physical]
color = \"red\"
";
    let adapter = TomlCstAdapter::new(TomlSpec::V1_1);
    let mut tree = adapter
        .parse_tree(SourceBuf::from_utf8(src.as_bytes().to_vec()).unwrap())
        .expect("parse");

    // 1. Set scalar preserving single-quote style, inline comment, and hex radix style.
    adapter
        .set_path(
            &mut tree,
            &[EditStep::Key("title")],
            ValueSpec::String("Stury App".into()),
        )
        .expect("set title");
    adapter
        .set_path(&mut tree, &[EditStep::Key("port")], ValueSpec::Int(8080))
        .expect("set port");

    // 2. Insert into `[server]` preserving 2-space indentation and staying before `# Fruits array`!
    adapter
        .insert_at(
            &mut tree,
            &[EditStep::Key("server")],
            Position::Last,
            InsertSpec::Member {
                key: "tls".into(),
                value: ValueSpec::Bool(true),
            },
        )
        .expect("insert tls");

    // 3. Rename `workers` -> `threads` in `[server]`.
    adapter
        .rename_path(
            &mut tree,
            &[EditStep::Key("server"), EditStep::Key("workers")],
            "threads",
        )
        .expect("rename workers");

    // 4. Append new `[[fruits]]` element strictly after `[fruits.physical]`!
    adapter
        .append_at(
            &mut tree,
            &[EditStep::Key("fruits")],
            ValueSpec::Object(vec![("name".into(), ValueSpec::String("pear".into()))]),
        )
        .expect("append fruits");

    // 5. Delete `host` in `[server]`.
    adapter
        .delete_path(
            &mut tree,
            &[EditStep::Key("server"), EditStep::Key("host")],
            CommentPolicy::PreserveDetached,
        )
        .expect("delete host");

    let rendered = String::from_utf8(tree.render()).expect("utf8");
    // Also verify minimal-diff TextEdit application matches `tree.render()` byte-for-byte!
    let edits = tree.render_edits();
    assert_eq!(
        apply_edits(src.as_bytes(), &edits),
        rendered.as_bytes(),
        "apply_edits must match tree.render()"
    );
    assert!(rendered.contains("title = 'Stury App' # app title"));
    assert!(rendered.contains("port = 0x1f90"));
    assert!(rendered.contains("# Server section banner\n[server]\n  threads = 4\n  tls = true\n"));
    assert!(
        rendered.contains("[fruits.physical]\ncolor = \"red\"\n\n[[fruits]]\nname = \"pear\"\n")
    );

    // Reparse rendered output to prove semantic validity!
    let reparsed = parse_toml_str(&rendered, TomlSpec::V1_1).expect("reparse edited toml");
    let (tape, _, _) = project_toml_tape(&reparsed).expect("project edited");
    let j = tape_to_json(&tape);
    assert!(j.contains(r#""title":"Stury App""#));
    assert!(j.contains(r#""tls":true"#));
    assert!(j.contains(r#""threads":4"#));
    assert!(
        j.contains(r#""fruits":[{"name":"apple","physical":{"color":"red"}},{"name":"pear"}]"#)
    );
}

#[test]
fn toml_writer_round_trip_and_options() {
    let src = r#"
# Top comment
name = 'stury'
count = 0xff
pi = 3.14
date = 2024-06-15
ts = 2024-06-15T12:30:00Z
tags = ["fast", "lossless"]

[database]
host = "localhost"
port = 5432

[[servers]]
ip = "10.0.0.1"

[[servers]]
ip = "10.0.0.2"
"#;
    let tree = parse_toml_str(src, TomlSpec::V1_1).expect("parse");
    let (tape, facts, _) = project_toml_tape(&tree).expect("project");

    let mut out = Vec::new();
    let report = write_toml(
        &tape,
        facts.as_ref(),
        WriteOptions {
            sort_keys: true,
            ..WriteOptions::default()
        },
        &mut out,
    )
    .expect("write_toml");
    assert_eq!(report.bytes_written as usize, out.len());
    assert_eq!(report.dropped_facts, FactMask::NONE);

    let emitted = String::from_utf8(out).expect("utf8");
    assert!(emitted.contains("count = 0xff"));
    assert!(emitted.contains("name = 'stury'"));
    assert!(emitted.contains("date = 2024-06-15"));
    assert!(emitted.contains("ts = 2024-06-15T12:30:00Z"));
    assert!(emitted.contains("[[servers]]"));

    // Round-trip emitted TOML back to tape and verify identical JSON projection!
    let tree2 = parse_toml_str(&emitted, TomlSpec::V1_1).expect("reparse emitted toml");
    let (tape2, _, _) = project_toml_tape(&tree2).expect("reproject");
    let j1 = tape_to_json(&tape);
    let j2 = tape_to_json(&tape2);
    // Compare as JSON objects via stury's JSON parser + sorted writer.
    let jt1 = stury::formats::json::build(j1.as_bytes()).unwrap();
    let jt2 = stury::formats::json::build(j2.as_bytes()).unwrap();
    let mut s1 = Vec::new();
    let mut s2 = Vec::new();
    let mut jw = JsonWriter::new(
        FormatId::Json,
        WriteOptions {
            compact: true,
            sort_keys: true,
            ..WriteOptions::default()
        },
    )
    .unwrap();
    jw.write_tree(&jt1, None, &mut s1).unwrap();
    jw.write_tree(&jt2, None, &mut s2).unwrap();
    assert_eq!(s1, s2, "TOML writer round-trip semantic mismatch");

    // TOML writer rejects null and non-object root.
    let mut w = TomlWriter::new(WriteOptions::default()).unwrap();
    let arr_tape = stury::formats::json::build(b"[1, 2]").unwrap();
    assert!(matches!(
        w.write_tree(&arr_tape, None, &mut Vec::new()),
        Err(WriteError::UnsupportedValue(_))
    ));
    let null_tape = stury::formats::json::build(br#"{"a": null}"#).unwrap();
    assert!(matches!(
        w.write_tree(&null_tape, None, &mut Vec::new()),
        Err(WriteError::UnsupportedValue(_))
    ));
}

#[test]
fn toml_differential_against_odin_stury() {
    let cases = [
        "a = 1\nb = \"hello\"\nc = [1, 2, 3]\n",
        "[pkg]\nname = \"stury\"\nversion = \"1.0\"\n[pkg.meta]\nedition = 2024\n",
        "[[items]]\nid = 1\n[[items]]\nid = 2\n[items.extra]\ntag = \"ok\"\n",
        "x.y.z = true\nx.y.w = 0x10\nd = 2024-01-02\nt = 2024-01-02T03:04:05Z\n",
    ];
    for case in cases {
        let Some(odin_json) = run_odin_stury("toml", case) else {
            return; // Odin binary not present in this environment.
        };
        let tree = parse_toml_str(case, TomlSpec::V1_1).expect("rust parse toml");
        let (tape, _, _) = project_toml_tape(&tree).expect("rust project toml");
        let rust_json = tape_to_json(&tape);
        assert_eq!(rust_json, odin_json, "TOML diff mismatch on:\n{case}");
    }
}

// ================================================================================================
// HCL2 SPEC, CST, EDITING & WRITER CONFORMANCE
// ================================================================================================

#[test]
fn hcl_blocks_labels_heredocs_templates_expressions_and_comments() {
    let src = r#"
# Top hash comment
// Top slash comment
/* Block
   comment */
locals {
  count   = 42
  leading = 08
  ratio   = 3.5
  flag    = true
  nothing = null
  interp  = "hello ${var.name}!"
  escaped = "$${not_a_var} and %%{not_a_dir}"
  calc    = var.base + 1
  cond    = var.enabled ? "on" : "off"
  comp    = [for x in var.items : x if x != ""]
  raw_doc = <<EOF
# not a comment
path = C:\Windows\System32
EOF
  ind_doc = <<-EOT
    line 1
      line 2
  EOT
}

resource "aws_instance" "web" {
  ami           = "ami-123456"
  instance_type = "t3.micro"
  tags = {
    Name = "web"
    "env:tier" : "prod",
  }
  ports = [80, 443,]
}

resource "aws_instance" "db" {
  ami = "ami-999999"
}

ingress {
  port = 80
}

ingress {
  port = 443
}

one_line "lbl" { enabled = true }
"#;
    let tree = parse_hcl_str(src).expect("parse hcl");
    assert_eq!(tree.render(), src.as_bytes(), "lossless HCL CST round-trip");

    let (tape, facts, prov) = project_hcl_tape(&tree).expect("project hcl");
    assert_eq!(tape.nodes().len(), prov.len());
    let facts = facts.expect("hcl facts");
    assert!(facts.mask().contains(FactMask::COMMENT));
    assert!(facts.mask().contains(FactMask::STYLE));

    let j = tape_to_json(&tape);
    assert!(j.contains(r#""count":42"#));
    assert!(j.contains(r#""leading":8"#));
    assert!(j.contains(r#""nothing":null"#));
    assert!(j.contains(r#""interp":"hello ${var.name}!""#));
    assert!(j.contains(r#""escaped":"${not_a_var} and %{not_a_dir}""#));
    assert!(j.contains(r#""calc":"var.base + 1""#));
    assert!(j.contains(r##""raw_doc":"# not a comment\npath = C:\\Windows\\System32\n""##));
    assert!(j.contains(r#""ind_doc":"line 1\n  line 2\n""#));
    assert!(j.contains(r#""aws_instance":{"web":{"ami":"ami-123456""#));
    assert!(j.contains(r#""db":{"ami":"ami-999999"}"#));
    assert!(j.contains(r#""ingress":[{"port":80},{"port":443}]"#));
    assert!(j.contains(r#""one_line":{"lbl":{"enabled":true}}"#));

    // Invalid HCL cases.
    assert!(hcl::validate(b"a = 1\na = 2\n").is_err(), "duplicate attr");
    assert!(hcl::validate(b"a = \"unterminated\n").is_err());
    assert!(hcl::validate(b"a = <<EOF\nno end\n").is_err());
    assert!(hcl::validate(b"/* unterminated").is_err());
    assert!(hcl::validate(b"block { a = 1").is_err());

    // Depth and node budgets.
    assert!(
        parse_hcl_cst_with_limits(
            SourceBuf::from_utf8(b"a { b { c { d = 1 } } }\n".to_vec()).unwrap(),
            HclLimits {
                max_depth: 2,
                max_nodes: 0,
            },
        )
        .is_err()
    );
    assert!(
        parse_hcl_cst_with_limits(
            SourceBuf::from_utf8(b"a = 1\nb = 2\nc = 3\n".to_vec()).unwrap(),
            HclLimits {
                max_depth: 64,
                max_nodes: 2,
            },
        )
        .is_err()
    );
}

#[test]
fn hcl_lossless_edits_alignment_heredocs_and_line_comment_invariant() {
    let src = "\
resource \"aws_instance\" \"web\" {
  ami           = \"ami-111\" # base image
  instance_type = \"t3.micro\"

  user_data = <<EOF
#!/bin/bash
echo hi
EOF
}
";
    // 1. MinimalDiff alignment: inserting a shorter key matches sibling `=` column without touching
    //    any untouched sibling line or heredoc!
    let minimal = HclCstAdapter::new(HclAlignmentPolicy::MinimalDiff);
    let mut tree = minimal
        .parse_tree(SourceBuf::from_utf8(src.as_bytes().to_vec()).unwrap())
        .expect("parse");

    minimal
        .set_path(
            &mut tree,
            &[
                EditStep::Key("resource"),
                EditStep::Key("aws_instance"),
                EditStep::Key("web"),
                EditStep::Key("ami"),
            ],
            ValueSpec::String("ami-222".into()),
        )
        .expect("set ami");

    let target_block = minimal
        .resolve_path(
            &tree,
            &[
                EditStep::Key("resource"),
                EditStep::Key("aws_instance"),
                EditStep::Key("web"),
            ],
        )
        .expect("resolve web block");
    let ami_node = minimal
        .resolve_path(
            &tree,
            &[
                EditStep::Key("resource"),
                EditStep::Key("aws_instance"),
                EditStep::Key("web"),
                EditStep::Key("ami"),
            ],
        )
        .expect("resolve ami");
    let ami_attr = stury::model::cst::NodeId(tree.node(ami_node).unwrap().parent);
    // Insert `subnet_id` right after `ami` (inside first contiguous group, leaving `user_data` untouched).
    minimal
        .insert_at(
            &mut tree,
            &[
                EditStep::Key("resource"),
                EditStep::Key("aws_instance"),
                EditStep::Key("web"),
            ],
            Position::After(stury::model::cst::ChildId::node(ami_attr).unwrap()),
            InsertSpec::Member {
                key: "az".into(),
                value: ValueSpec::String("us-east-1a".into()),
            },
        )
        .expect("insert az");
    let _ = target_block;

    let out_min = String::from_utf8(tree.render()).expect("utf8");
    let edits = tree.render_edits();
    assert_eq!(apply_edits(src.as_bytes(), &edits), out_min.as_bytes());
    assert!(out_min.contains("  ami           = \"ami-222\" # base image\n"));
    assert!(out_min.contains("  az            = \"us-east-1a\"\n"));
    assert!(out_min.contains("  user_data = <<EOF\n#!/bin/bash\necho hi\nEOF\n"));

    // 2. CanonicalGroupFmt alignment: inserting a longer key re-pads ONLY the contiguous group!
    let canon = HclCstAdapter::new(HclAlignmentPolicy::CanonicalGroupFmt);
    let mut tree2 = canon
        .parse_tree(SourceBuf::from_utf8(src.as_bytes().to_vec()).unwrap())
        .expect("parse");
    let ami_val2 = canon
        .resolve_path(
            &tree2,
            &[
                EditStep::Key("resource"),
                EditStep::Key("aws_instance"),
                EditStep::Key("web"),
                EditStep::Key("ami"),
            ],
        )
        .unwrap();
    let ami_attr2 = stury::model::cst::NodeId(tree2.node(ami_val2).unwrap().parent);
    canon
        .insert_at(
            &mut tree2,
            &[
                EditStep::Key("resource"),
                EditStep::Key("aws_instance"),
                EditStep::Key("web"),
            ],
            Position::After(stury::model::cst::ChildId::node(ami_attr2).unwrap()),
            InsertSpec::Member {
                key: "availability_zone".into(),
                value: ValueSpec::String("us-west-2a".into()),
            },
        )
        .expect("insert long key");
    let out_canon = String::from_utf8(tree2.render()).expect("utf8");
    assert!(out_canon.contains("  ami               = \"ami-111\" # base image\n"));
    assert!(out_canon.contains("  availability_zone = \"us-west-2a\"\n"));
    assert!(out_canon.contains("  instance_type     = \"t3.micro\"\n"));
    // Unrelated group (`user_data`) stays byte-identical!
    assert!(out_canon.contains("\n  user_data = <<EOF\n#!/bin/bash\necho hi\nEOF\n"));

    // 3. Rename & delete on HCL attributes and object members.
    canon
        .rename_path(
            &mut tree2,
            &[
                EditStep::Key("resource"),
                EditStep::Key("aws_instance"),
                EditStep::Key("web"),
                EditStep::Key("instance_type"),
            ],
            "size",
        )
        .expect("rename");
    canon
        .delete_path(
            &mut tree2,
            &[
                EditStep::Key("resource"),
                EditStep::Key("aws_instance"),
                EditStep::Key("web"),
                EditStep::Key("availability_zone"),
            ],
            CommentPolicy::PreserveDetached,
        )
        .expect("delete");
    let out_final = String::from_utf8(tree2.render()).expect("utf8");
    assert!(out_final.contains("size"));
    assert!(!out_final.contains("availability_zone"));
    assert!(hcl::validate(out_final.as_bytes()).is_ok());

    // 4. Fact deletion on inline comment preserves newline invariant (never merges lines!).
    let lc_src = "a = 1 # inline comment\nb = 2\n";
    let mut lc_tree = minimal
        .parse_tree(SourceBuf::from_utf8(lc_src.as_bytes().to_vec()).unwrap())
        .unwrap();
    minimal
        .delete_fact_at(
            &mut lc_tree,
            &[EditStep::Key("a")],
            FactSelector::InlineComment,
        )
        .expect("delete inline comment");
    let lc_out = String::from_utf8(lc_tree.render()).unwrap();
    assert_eq!(lc_out, "a = 1\nb = 2\n");
    assert!(hcl::validate(lc_out.as_bytes()).is_ok());

    minimal
        .set_fact_at(
            &mut lc_tree,
            &[EditStep::Key("a")],
            FactEdit::InlineComment("updated".into()),
        )
        .expect("set inline comment");
    let lc_out2 = String::from_utf8(lc_tree.render()).unwrap();
    assert_eq!(lc_out2, "a = 1 # updated\nb = 2\n");
    assert!(hcl::validate(lc_out2.as_bytes()).is_ok());
}

#[test]
fn hcl_writer_round_trip_and_differential_against_odin() {
    let src = r#"
locals {
  a = 1
  b = var.foo + 1
  c = "hello ${var.name}"
  d = <<EOF
line 1
  line 2
EOF
  e = <<-EOT
    indented 1
      indented 2
  EOT
}

resource "aws_instance" "web" {
  ami = "ami-123"
  tags = {
    env = "prod"
  }
}

resource "aws_instance" "db" {
  ami = "ami-456"
}

ingress {
  port = 80
}

ingress {
  port = 443
}
"#;
    let tree = parse_hcl_str(src).expect("parse hcl");
    let (tape, facts, _) = project_hcl_tape(&tree).expect("project hcl");

    // 1. Differential check against Odin `stury --from hcl`.
    if let Some(odin_json) = run_odin_stury("hcl", src) {
        let rust_json = tape_to_json(&tape);
        assert_eq!(rust_json, odin_json, "HCL Odin differential mismatch");
    }

    // 2. Streaming HclWriter round-trip!
    let mut out = Vec::new();
    let report =
        write_hcl(&tape, facts.as_ref(), WriteOptions::default(), &mut out).expect("write_hcl");
    assert_eq!(report.bytes_written as usize, out.len());
    assert_eq!(report.dropped_facts, FactMask::NONE);

    let emitted = String::from_utf8(out).expect("utf8");
    assert!(emitted.contains("resource \"aws_instance\" \"web\" {"));
    assert!(emitted.contains("ingress {"));

    let tree2 = parse_hcl_str(&emitted).expect("reparse emitted hcl");
    let (tape2, _, _) = project_hcl_tape(&tree2).expect("reproject emitted hcl");
    assert_eq!(tape_to_json(&tape), tape_to_json(&tape2));

    // Reject non-object root and non-finite float in HclWriter.
    let mut hw = HclWriter::new(WriteOptions::default()).unwrap();
    let arr_tape = stury::formats::json::build(b"[1, 2]").unwrap();
    assert!(matches!(
        hw.write_tree(&arr_tape, None, &mut Vec::new()),
        Err(WriteError::UnsupportedValue(_))
    ));
}

// ================================================================================================
// DEEP NESTING, TEMPLATE ESCAPING, CST EDIT INVARIANTS, VALIDATION & CROSS-FORMAT REGRESSIONS
// ================================================================================================

#[test]
fn toml_deep_nesting_inline_tables_arrays_and_writer_iterative() {
    // 5,000-deep inline tables: parse, project, write, and reparse without stack overflow.
    let d_tbl = 5_000usize;
    let mut tbl_src = String::with_capacity(d_tbl * 4 + 8);
    tbl_src.push_str("a = ");
    for _ in 0..d_tbl {
        tbl_src.push_str("{a=");
    }
    tbl_src.push('1');
    for _ in 0..d_tbl {
        tbl_src.push('}');
    }
    tbl_src.push('\n');
    let tree = parse_toml_str(&tbl_src, TomlSpec::V1_1).expect("parse 5000-deep inline table");
    let (tape, facts, _) = project_toml_tape(&tree).expect("project 5000-deep inline table");
    let mut out = Vec::new();
    write_toml(&tape, facts.as_ref(), WriteOptions::default(), &mut out)
        .expect("write 5000-deep inline table");
    toml::validate(&out).expect("re-validate 5000-deep written inline table");

    // 9,500-deep arrays (just under DEFAULT_MAX_DEPTH = 10_000).
    let d_arr = 9_500usize;
    let mut arr_src = String::with_capacity(d_arr * 2 + 8);
    arr_src.push_str("a = ");
    arr_src.push_str(&"[".repeat(d_arr));
    arr_src.push('1');
    arr_src.push_str(&"]".repeat(d_arr));
    arr_src.push('\n');
    let atree = parse_toml_str(&arr_src, TomlSpec::V1_1).expect("parse 9500-deep array");
    let (atape, afacts, _) = project_toml_tape(&atree).expect("project 9500-deep array");
    let mut aout = Vec::new();
    write_toml(&atape, afacts.as_ref(), WriteOptions::default(), &mut aout)
        .expect("write 9500-deep array");
    toml::validate(&aout).expect("re-validate 9500-deep written array");

    // Exceeding default depth budget returns an error cleanly instead of overflowing the stack.
    let over = format!("a = {}1{}\n", "[".repeat(10_005), "]".repeat(10_005));
    assert!(toml::validate(over.as_bytes()).is_err());

    // Writer handles a 5,000-deep JSON array tape iteratively.
    let json_deep = format!(r#"{{"a":{}1{}}}"#, "[".repeat(5_000), "]".repeat(5_000));
    let jtape = stury::formats::json::build(json_deep.as_bytes()).expect("build deep json");
    let mut jout = Vec::new();
    write_toml(&jtape, None, WriteOptions::default(), &mut jout).expect("write deep json as toml");
    toml::validate(&jout).expect("validate deep json written as toml");
}

#[test]
fn hcl_deep_nesting_blocks_arrays_and_writer_iterative() {
    // 5,000-deep nested HCL blocks.
    let d = 5_000usize;
    let mut blk_src = String::with_capacity(d * 3 + 4);
    for _ in 0..d {
        blk_src.push_str("a{");
    }
    for _ in 0..d {
        blk_src.push('}');
    }
    blk_src.push('\n');
    let btree = parse_hcl_str(&blk_src).expect("parse 5000-deep hcl blocks");
    let (btape, bfacts, _) = project_hcl_tape(&btree).expect("project 5000-deep hcl blocks");
    let mut bout = Vec::new();
    write_hcl(&btape, bfacts.as_ref(), WriteOptions::default(), &mut bout)
        .expect("write 5000-deep hcl blocks");
    hcl::validate(&bout).expect("re-validate 5000-deep written hcl blocks");

    // 5,000-deep nested HCL arrays (also exercises memoized bracket matching).
    let arr_src = format!("a = {}1{}\n", "[".repeat(d), "]".repeat(d));
    let atree = parse_hcl_str(&arr_src).expect("parse 5000-deep hcl arrays");
    let (atape, afacts, _) = project_hcl_tape(&atree).expect("project 5000-deep hcl arrays");
    let mut aout = Vec::new();
    write_hcl(&atape, afacts.as_ref(), WriteOptions::default(), &mut aout)
        .expect("write 5000-deep hcl arrays");
    hcl::validate(&aout).expect("re-validate 5000-deep written hcl arrays");

    // Exceeding default depth budget returns an error cleanly.
    let over = format!("a = {}1{}\n", "[".repeat(10_005), "]".repeat(10_005));
    assert!(hcl::validate(over.as_bytes()).is_err());

    // Writer handles a 5,000-deep JSON array tape iteratively.
    let json_deep = format!(r#"{{"a":{}1{}}}"#, "[".repeat(5_000), "]".repeat(5_000));
    let jtape = stury::formats::json::build(json_deep.as_bytes()).expect("build deep json");
    let mut jout = Vec::new();
    write_hcl(&jtape, None, WriteOptions::default(), &mut jout).expect("write deep json as hcl");
    hcl::validate(&jout).expect("validate deep json written as hcl");
}

#[test]
fn hcl_writer_escapes_plain_templates_and_preserves_live_templates() {
    // 1. Foreign JSON strings containing unclosed `${` or `%{` must be escaped to `$${` / `%%{`.
    let jsrc = br#"{"bad":"cost is ${unclosed","dir":"%{if x","both":"${a} and %{b}"}"#;
    let jtape = stury::formats::json::build(jsrc).expect("build json");
    let mut out = Vec::new();
    write_hcl(&jtape, None, WriteOptions::default(), &mut out).expect("write foreign json to hcl");
    let hcl_text = String::from_utf8(out).expect("utf8");
    assert!(
        hcl_text.contains(r#""cost is $${unclosed""#),
        "got:\n{hcl_text}"
    );
    assert!(hcl_text.contains(r#""%%{if x""#), "got:\n{hcl_text}");
    let reparsed = parse_hcl_str(&hcl_text).expect("reparse escaped hcl");
    let (rtape, _, _) = project_hcl_tape(&reparsed).expect("reproject");
    assert_eq!(tape_to_json(&rtape), core::str::from_utf8(jsrc).unwrap());

    // 2. HCL literal escaped sequences `$${` / `%%{` stay escaped when rewritten.
    let esc_src = "a = \"$${unclosed\"\nb = \"%%{literal\"\n";
    let etree = parse_hcl_str(esc_src).expect("parse escaped hcl");
    let (etape, efacts, _) = project_hcl_tape(&etree).expect("project escaped hcl");
    let mut eout = Vec::new();
    write_hcl(&etape, efacts.as_ref(), WriteOptions::default(), &mut eout).expect("write escaped");
    let e_reparsed = parse_hcl_str(core::str::from_utf8(&eout).unwrap()).expect("reparse");
    let (e_rtape, _, _) = project_hcl_tape(&e_reparsed).expect("reproject");
    assert_eq!(tape_to_json(&etape), tape_to_json(&e_rtape));

    // 3. Live HCL templates with inner double quotes round-trip without mangling inner quotes.
    let live_src = "a = \"${join(\",\", [\"x\", \"y\"])}\"\nb = <<EOF\nhello ${var.name}\nEOF\n";
    let ltree = parse_hcl_str(live_src).expect("parse live template");
    let (ltape, lfacts, _) = project_hcl_tape(&ltree).expect("project live template");
    let mut lout = Vec::new();
    write_hcl(&ltape, lfacts.as_ref(), WriteOptions::default(), &mut lout).expect("write live");
    let ltext = String::from_utf8(lout).expect("utf8");
    assert!(
        ltext.contains(r#"a = "${join(",", ["x", "y"])}""#),
        "live template quotes mangled:\n{ltext}"
    );
    let l_reparsed = parse_hcl_str(&ltext).expect("reparse live template");
    let (l_rtape, _, _) = project_hcl_tape(&l_reparsed).expect("reproject live");
    assert_eq!(tape_to_json(&ltape), tape_to_json(&l_rtape));
}

#[test]
fn toml_cst_edits_comments_aot_cascade_raw_validation_and_dup_keys() {
    let adapter = TomlCstAdapter::new(TomlSpec::V1_1);

    // 1. HeadComment and InlineComment on resolved value attach to owning entry, never after `=`.
    let mut t1 = adapter
        .parse_tree(SourceBuf::from_utf8(b"a = 1\nb = 2\n".to_vec()).unwrap())
        .unwrap();
    adapter
        .set_fact_at(
            &mut t1,
            &[EditStep::Key("a")],
            FactEdit::HeadComment("top note".into()),
        )
        .expect("head comment on entry");
    adapter
        .set_fact_at(
            &mut t1,
            &[EditStep::Key("b")],
            FactEdit::InlineComment("side note".into()),
        )
        .expect("inline comment on entry");
    let r1 = String::from_utf8(t1.render()).unwrap();
    assert_eq!(r1, "# top note\na = 1\nb = 2 # side note\n");
    toml::validate(r1.as_bytes()).expect("valid toml after comments");

    // 2. Deleting an `[[fruits]]` element cascades to its `[fruits.physical]` and `[[fruits.varieties]]`.
    let aot_src = "\
[[fruits]]
name = \"apple\"

[fruits.physical]
color = \"red\"

[[fruits.varieties]]
name = \"gala\"

[[fruits]]
name = \"banana\"

[fruits.physical]
color = \"yellow\"
";
    let mut t2 = adapter
        .parse_tree(SourceBuf::from_utf8(aot_src.as_bytes().to_vec()).unwrap())
        .unwrap();
    adapter
        .delete_path(
            &mut t2,
            &[EditStep::Key("fruits"), EditStep::Index(0)],
            CommentPolicy::PreserveDetached,
        )
        .expect("delete first AoT element");
    let r2 = String::from_utf8(t2.render()).unwrap();
    let rep2 = parse_toml_str(&r2, TomlSpec::V1_1).expect("valid toml after AoT delete");
    let (tape2, _, _) = project_toml_tape(&rep2).unwrap();
    assert_eq!(
        tape_to_json(&tape2),
        r#"{"fruits":[{"name":"banana","physical":{"color":"yellow"}}]}"#
    );

    // 3. `replace_raw` and nested `ValueSpec::Raw` reject injection payloads.
    let mut t3 = adapter
        .parse_tree(SourceBuf::from_utf8(b"a = 1\n".to_vec()).unwrap())
        .unwrap();
    for bad in ["1\nb = 2", "1 # comment", "1\n", "1\r\nb = 2", ""] {
        assert!(
            adapter
                .set_path(&mut t3, &[EditStep::Key("a")], ValueSpec::Raw(bad.into()))
                .is_err(),
            "should reject raw payload {bad:?}"
        );
        assert!(
            adapter
                .set_path(
                    &mut t3,
                    &[EditStep::Key("a")],
                    ValueSpec::Array(vec![ValueSpec::Raw(bad.into())]),
                )
                .is_err(),
            "should reject nested raw payload {bad:?}"
        );
    }
    adapter
        .set_path(
            &mut t3,
            &[EditStep::Key("a")],
            ValueSpec::Raw("0xff".into()),
        )
        .expect("valid single raw value");
    assert_eq!(String::from_utf8(t3.render()).unwrap(), "a = 0xff\n");

    // 4. Duplicate key rejection on insert and rename.
    let mut t4 = adapter
        .parse_tree(SourceBuf::from_utf8(b"a = 1\nb = 2\n[sec]\nx = 1\n".to_vec()).unwrap())
        .unwrap();
    assert_eq!(
        adapter.insert_at(
            &mut t4,
            &[],
            Position::Last,
            InsertSpec::Member {
                key: "a".into(),
                value: ValueSpec::Int(3)
            },
        ),
        Err(EditError::BadName)
    );
    assert_eq!(
        adapter.insert_at(
            &mut t4,
            &[],
            Position::Last,
            InsertSpec::Member {
                key: "sec".into(),
                value: ValueSpec::Int(3)
            },
        ),
        Err(EditError::BadName)
    );
    assert_eq!(
        adapter.rename_path(&mut t4, &[EditStep::Key("b")], "a"),
        Err(EditError::BadName)
    );

    // 5. Inserting into a comment-only document keeps the file header comment above the new entry.
    let mut t5 = adapter
        .parse_tree(SourceBuf::from_utf8(b"# header comment\n".to_vec()).unwrap())
        .unwrap();
    adapter
        .insert_at(
            &mut t5,
            &[],
            Position::Last,
            InsertSpec::Member {
                key: "a".into(),
                value: ValueSpec::Int(1),
            },
        )
        .expect("insert into comment-only doc");
    let r5 = String::from_utf8(t5.render()).unwrap();
    assert_eq!(r5, "# header comment\na = 1\n");
    toml::validate(r5.as_bytes()).expect("valid toml");
}

#[test]
fn hcl_cst_edits_heredocs_comments_raw_validation_and_dup_keys() {
    let minimal = HclCstAdapter::new(HclAlignmentPolicy::MinimalDiff);

    // 1. HeadComment on resolved attribute attaches above the attribute, never after `=`.
    let mut t1 = minimal
        .parse_tree(SourceBuf::from_utf8(b"a = 1\n".to_vec()).unwrap())
        .unwrap();
    minimal
        .set_fact_at(
            &mut t1,
            &[EditStep::Key("a")],
            FactEdit::HeadComment("doc".into()),
        )
        .expect("head comment");
    let r1 = String::from_utf8(t1.render()).unwrap();
    assert_eq!(r1, "# doc\na = 1\n");
    hcl::validate(r1.as_bytes()).expect("valid hcl");

    // 2. Inserting after a heredoc inside an object or array keeps closing marker clean.
    let obj_src = "x = {\n  a = <<EOF\nhi\nEOF\n}\n";
    let mut t2 = minimal
        .parse_tree(SourceBuf::from_utf8(obj_src.as_bytes().to_vec()).unwrap())
        .unwrap();
    minimal
        .insert_at(
            &mut t2,
            &[EditStep::Key("x")],
            Position::Last,
            InsertSpec::Member {
                key: "b".into(),
                value: ValueSpec::Int(2),
            },
        )
        .expect("insert after heredoc in object");
    let r2 = String::from_utf8(t2.render()).unwrap();
    assert!(
        !r2.contains("EOF,"),
        "comma must never land on heredoc marker:\n{r2}"
    );
    let rep2 = parse_hcl_str(&r2).expect("reparse object with heredoc");
    let (tape2, _, _) = project_hcl_tape(&rep2).unwrap();
    assert_eq!(tape_to_json(&tape2), r#"{"x":{"a":"hi\n","b":2}}"#);

    let arr_src = "x = [\n  <<EOF\nhi\nEOF\n]\n";
    let mut t3 = minimal
        .parse_tree(SourceBuf::from_utf8(arr_src.as_bytes().to_vec()).unwrap())
        .unwrap();
    minimal
        .insert_at(
            &mut t3,
            &[EditStep::Key("x")],
            Position::Last,
            InsertSpec::Item(ValueSpec::Int(2)),
        )
        .expect("insert after heredoc in array");
    let r3 = String::from_utf8(t3.render()).unwrap();
    assert!(
        !r3.contains("EOF,"),
        "comma must never land on heredoc marker:\n{r3}"
    );
    let rep3 = parse_hcl_str(&r3).expect("reparse array with heredoc");
    let (tape3, _, _) = project_hcl_tape(&rep3).unwrap();
    assert_eq!(tape_to_json(&tape3), r#"{"x":["hi\n",2]}"#);

    // 3. InlineComment on a heredoc attribute is rejected as LayoutConflict.
    let mut t4 = minimal
        .parse_tree(SourceBuf::from_utf8(b"a = <<EOF\nhi\nEOF\n".to_vec()).unwrap())
        .unwrap();
    assert_eq!(
        minimal.set_fact_at(
            &mut t4,
            &[EditStep::Key("a")],
            FactEdit::InlineComment("bad".into())
        ),
        Err(EditError::LayoutConflict)
    );

    // 4. `replace_raw` and nested `ValueSpec::Raw` reject injection payloads.
    let mut t5 = minimal
        .parse_tree(SourceBuf::from_utf8(b"a = 1\n".to_vec()).unwrap())
        .unwrap();
    for bad in ["1\nb = 2", "1 # comment", "1\n2", ""] {
        assert!(
            minimal
                .set_path(&mut t5, &[EditStep::Key("a")], ValueSpec::Raw(bad.into()))
                .is_err(),
            "should reject raw payload {bad:?}"
        );
        assert!(
            minimal
                .set_path(
                    &mut t5,
                    &[EditStep::Key("a")],
                    ValueSpec::Array(vec![ValueSpec::Raw(bad.into())]),
                )
                .is_err(),
            "should reject nested raw payload {bad:?}"
        );
    }
    minimal
        .set_path(
            &mut t5,
            &[EditStep::Key("a")],
            ValueSpec::Raw("var.x + 1".into()),
        )
        .expect("valid single raw expr");
    assert_eq!(String::from_utf8(t5.render()).unwrap(), "a = var.x + 1\n");

    // 5. Duplicate names rejected on insert & rename in bodies and objects.
    let mut t6 = minimal
        .parse_tree(
            SourceBuf::from_utf8(b"a = 1\nb = 2\nblk {}\no = { k1 = 1, k2 = 2 }\n".to_vec())
                .unwrap(),
        )
        .unwrap();
    assert_eq!(
        minimal.insert_at(
            &mut t6,
            &[],
            Position::Last,
            InsertSpec::Member {
                key: "a".into(),
                value: ValueSpec::Int(9)
            },
        ),
        Err(EditError::BadName)
    );
    assert_eq!(
        minimal.insert_at(
            &mut t6,
            &[],
            Position::Last,
            InsertSpec::Member {
                key: "blk".into(),
                value: ValueSpec::Int(9)
            },
        ),
        Err(EditError::BadName)
    );
    assert_eq!(
        minimal.rename_path(&mut t6, &[EditStep::Key("b")], "a"),
        Err(EditError::BadName)
    );
    assert_eq!(
        minimal.insert_at(
            &mut t6,
            &[EditStep::Key("o")],
            Position::Last,
            InsertSpec::Member {
                key: "k1".into(),
                value: ValueSpec::Int(9)
            },
        ),
        Err(EditError::BadName)
    );
    assert_eq!(
        minimal.rename_path(&mut t6, &[EditStep::Key("o"), EditStep::Key("k2")], "k1"),
        Err(EditError::BadName)
    );

    // 6. CanonicalGroupFmt preserves inline block comments between key and `=`.
    let canon = HclCstAdapter::new(HclAlignmentPolicy::CanonicalGroupFmt);
    let mut t7 = canon
        .parse_tree(SourceBuf::from_utf8(b"a /* keep */ = 1\nb = 2\n".to_vec()).unwrap())
        .unwrap();
    canon
        .insert_at(
            &mut t7,
            &[],
            Position::Last,
            InsertSpec::Member {
                key: "very_long_key".into(),
                value: ValueSpec::Int(3),
            },
        )
        .expect("insert with canonical alignment");
    let r7 = String::from_utf8(t7.render()).unwrap();
    assert!(r7.contains("/* keep */"), "block comment lost:\n{r7}");
    hcl::validate(r7.as_bytes()).expect("valid hcl after canonical align");
}

#[test]
fn toml_and_hcl_linear_utf8_large_tables_and_deep_brackets() {
    // 20,000 non-ASCII characters in strings and comments must parse/decode linearly.
    let big_utf8 = "é".repeat(20_000);
    let toml_utf8 = format!("# {big_utf8}\na = \"{big_utf8}\"\nb = '{big_utf8}'\n");
    let tt = parse_toml_str(&toml_utf8, TomlSpec::V1_1).expect("parse 20k utf8 toml");
    let (ttape, _, _) = project_toml_tape(&tt).expect("project 20k utf8 toml");
    assert!(ttape.nodes().len() >= 5);

    let hcl_utf8 = format!("a = \"{big_utf8}\"\nb = <<EOF\n{big_utf8}\nEOF\n");
    let ht = parse_hcl_str(&hcl_utf8).expect("parse 20k utf8 hcl");
    let (htape, _, _) = project_hcl_tape(&ht).expect("project 20k utf8 hcl");
    assert!(htape.nodes().len() >= 5);

    // 4,000 flat keys in TOML table and HCL body (exercises BTreeMap side-index).
    let mut flat = String::with_capacity(4_000 * 14);
    for i in 0..4_000 {
        flat.push_str(&format!("k{i} = {i}\n"));
    }
    let t_flat = parse_toml_str(&flat, TomlSpec::V1_1).expect("parse 4k keys toml");
    let (t_ftape, _, _) = project_toml_tape(&t_flat).expect("project 4k keys toml");
    assert!(t_ftape.nodes().len() > 8_000);

    let h_flat = parse_hcl_str(&flat).expect("parse 4k attrs hcl");
    let (h_ftape, _, _) = project_hcl_tape(&h_flat).expect("project 4k attrs hcl");
    assert!(h_ftape.nodes().len() > 8_000);
}

#[test]
fn hcl_semantic_validation_bodies_objects_blocks_and_expressions() {
    let invalid = [
        "a { b = 2 }\na = 1\n",
        "a = 1\na { b = 2 }\n",
        "foo \"a\" \"b\" {}\nfoo \"c\" {}\n",
        "foo {}\nfoo \"a\" {}\n",
        "x = { a = 1, a = 2 }\n",
        "x = { \"a\" = 1, a = 2 }\n",
        "a {} b {}\n",
        "a = # comment\n1\n",
        "a = // comment\n1\n",
        "a = ([)]\n",
        "a = 1 +\n",
        "a = 1.\n",
        "a = (\0)\n",
        "a = 1, 2\n",
    ];
    for case in invalid {
        assert!(
            hcl::validate(case.as_bytes()).is_err(),
            "expected invalid HCL to be rejected: {case:?}"
        );
    }

    // Valid unparenthesized expression object keys, splats, ellipsis, ternary, and nested one-line blocks.
    let valid = "\
x = { var.k = 1, local.a[0] = 2 }
s = var.list.*.id
e = merge(var.a...)
t = var.flag ? 1 : 2
m = (1 +
  2)
f = { for k, v in var.m : k => v }
a { b {} }
";
    let tree = parse_hcl_str(valid).expect("valid hcl expressions");
    assert_eq!(tree.render(), valid.as_bytes());
    let (tape, _, _) = project_hcl_tape(&tree).expect("project valid hcl expressions");
    let j = tape_to_json(&tape);
    assert!(j.contains(r#""var.k":1"#));
    assert!(j.contains(r#""s":"var.list.*.id""#));
}

#[test]
fn hcl_heredoc_whitespace_templates_bom_and_surrogate_pairs() {
    // 1. Indented heredoc strips common tabs and preserves blank whitespace-only lines.
    let hd_src = "tabs = <<-EOF\n\t\thello\n\tEOF\nblank = <<-BW\n  \n    hello\nBW\n";
    let t1 = parse_hcl_str(hd_src).expect("parse indented heredocs");
    let (tape1, _, _) = project_hcl_tape(&t1).expect("project indented heredocs");
    assert_eq!(
        tape_to_json(&tape1),
        r#"{"tabs":"hello\n","blank":"  \nhello\n"}"#
    );

    // 2. Heredoc missing final line break after closing marker is rejected.
    assert!(hcl::validate(b"a = <<EOF\nhi\nEOF").is_err());

    // 3. Comments inside `${...}` and `$${x}` inside live `${...}` in strings & heredocs.
    let tpl_src = "s = \"${ /* } */ \"$${x}\" }\"\nh = <<EOF\n${\"$${x}\"}\nEOF\n";
    let t2 = parse_hcl_str(tpl_src).expect("parse template with comment and escaped dollar");
    let (tape2, _, _) = project_hcl_tape(&t2).expect("project template");
    let j2 = tape_to_json(&tape2);
    assert!(j2.contains(r#""s":"${ /* } */ \"$${x}\" }""#), "got: {j2}");
    assert!(j2.contains(r#""h":"${\"$${x}\"}\n""#), "got: {j2}");

    // 4. UTF-8 BOM accepted and preserved losslessly.
    let bom_src = "\u{FEFF}a = 1\n";
    let t3 = parse_hcl_str(bom_src).expect("parse bom hcl");
    assert_eq!(t3.render(), bom_src.as_bytes());
    let (tape3, _, _) = project_hcl_tape(&t3).expect("project bom hcl");
    assert_eq!(tape_to_json(&tape3), r#"{"a":1}"#);

    // 5. UTF-16 surrogate pairs decode cleanly; lone surrogates are rejected.
    let sur_src = "emoji = \"\\uD83D\\uDE00\"\n";
    let t4 = parse_hcl_str(sur_src).expect("parse surrogate pair");
    let (tape4, _, _) = project_hcl_tape(&t4).expect("project surrogate pair");
    assert_eq!(tape_to_json(&tape4), "{\"emoji\":\"😀\"}");
    assert!(hcl::validate(b"bad = \"\\uD83D\"\n").is_err());
    assert!(hcl::validate(b"bad = \"\\uDE00\"\n").is_err());
}

#[test]
fn toml_and_hcl_writers_edge_cases_and_single_comment_facts() {
    // 1. TomlWriter rejects unsigned integers exceeding i64::MAX.
    let big_u64 = stury::formats::json::build(br#"{"big": 99999999999999999999}"#).unwrap();
    let mut out = Vec::new();
    assert!(matches!(
        write_toml(&big_u64, None, WriteOptions::default(), &mut out),
        Err(WriteError::UnsupportedValue(_))
    ));

    // 2. TomlWriter splits multiline block comments carried over from HCL into valid `#` lines.
    let hcl_cm = "/* line one\nline two */\na = 1\n";
    let htree = parse_hcl_str(hcl_cm).unwrap();
    let (htape, hfacts, _) = project_hcl_tape(&htree).unwrap();
    let mut toml_from_hcl = Vec::new();
    write_toml(
        &htape,
        hfacts.as_ref(),
        WriteOptions::default(),
        &mut toml_from_hcl,
    )
    .expect("write hcl with block comment to toml");
    let toml_str = String::from_utf8(toml_from_hcl).unwrap();
    toml::validate(toml_str.as_bytes()).expect("multiline comment rendered as valid toml");
    assert!(
        toml_str.contains("line one\n# ") && toml_str.contains("line two"),
        "expected every line of multiline comment prefixed with `# `:\n{toml_str}"
    );

    // 3. TOML section header comments are recorded once (never duplicated on super-table or rewrite).
    let toml_sec =
        "# banner\n[server]\nhost = \"x\"\n\n# on ab\n[a.b]\nx = 1\n\n# on a\n[a]\ny = 2\n";
    let ttree = parse_toml_str(toml_sec, TomlSpec::V1_1).unwrap();
    let (ttape, tfacts, _) = project_toml_tape(&ttree).unwrap();
    let tf = tfacts.as_ref().expect("toml facts");
    let cm_count = tf
        .entries()
        .iter()
        .filter(|e| matches!(e.kind, FactKind::Comment(_)))
        .count();
    assert_eq!(
        cm_count, 3,
        "each TOML header comment must appear exactly once"
    );
    let mut rewritten = Vec::new();
    write_toml(&ttape, Some(tf), WriteOptions::default(), &mut rewritten).unwrap();
    let rw_str = String::from_utf8(rewritten).unwrap();
    assert_eq!(rw_str.matches("# banner\n").count(), 1, "got:\n{rw_str}");
    assert_eq!(rw_str.matches("# on ab\n").count(), 1, "got:\n{rw_str}");
    assert_eq!(rw_str.matches("# on a\n").count(), 1, "got:\n{rw_str}");

    // 4. HCL labeled block leading comments are recorded once and emitted once.
    let hcl_blk = "# web comment\nresource \"aws_instance\" \"web\" {\n  ami = \"x\"\n}\n";
    let btree = parse_hcl_str(hcl_blk).unwrap();
    let (btape, bfacts, _) = project_hcl_tape(&btree).unwrap();
    let bf = bfacts.as_ref().expect("hcl facts");
    let b_cm_count = bf
        .entries()
        .iter()
        .filter(|e| matches!(e.kind, FactKind::Comment(_)))
        .count();
    assert_eq!(b_cm_count, 1, "labeled block comment must be recorded once");
    let mut b_rw = Vec::new();
    write_hcl(&btape, Some(bf), WriteOptions::default(), &mut b_rw).unwrap();
    let b_rw_str = String::from_utf8(b_rw).unwrap();
    assert_eq!(
        b_rw_str.matches("# web comment").count(),
        1,
        "got:\n{b_rw_str}"
    );

    // 5. Cross-format write_hcl handles TOML `[[fruits]]`, Date32, Timestamp64, and Plain strings.
    let toml_x = "\
d = 2024-06-15
ts = 2024-06-15T12:30:00Z
lt = 07:32:00

[[fruits]]
name = \"apple\"

[[fruits]]
name = \"banana\"
";
    let xtree = parse_toml_str(toml_x, TomlSpec::V1_1).unwrap();
    let (xtape, xfacts, _) = project_toml_tape(&xtree).unwrap();
    let mut hcl_x = Vec::new();
    write_hcl(&xtape, xfacts.as_ref(), WriteOptions::default(), &mut hcl_x)
        .expect("cross-format toml -> hcl");
    let hcl_x_str = String::from_utf8(hcl_x).unwrap();
    let hx_tree = parse_hcl_str(&hcl_x_str).expect("cross-format hcl must parse cleanly");
    let (hx_tape, _, _) = project_hcl_tape(&hx_tree).unwrap();
    let j = tape_to_json(&hx_tape);
    assert!(j.contains(r#""d":"2024-06-15""#), "got: {j}");
    assert!(j.contains(r#""ts":"2024-06-15T12:30:00Z""#), "got: {j}");
    assert!(j.contains(r#""lt":"07:32:00""#), "got: {j}");
    assert!(
        j.contains(r#""fruits":[{"name":"apple"},{"name":"banana"}]"#),
        "got: {j}"
    );
}

#[test]
fn toml_and_hcl_resolve_step_multilevel_paths_and_labeled_blocks() {
    // TOML step-by-step resolution across dotted keys, inline dotted tables, out-of-order super
    // tables, and nested `[[fruits]]` / `[fruits.physical]` / `[[fruits.varieties]]`.
    let toml_src = "\
p.q.r = 1
t = { x.y = 2 }

[a.b]
c = 3

[a]
y = 4

[[fruits]]
name = \"apple\"

[fruits.physical]
color = \"red\"

[[fruits.varieties]]
name = \"gala\"

[[fruits.varieties]]
name = \"fuji\"
";
    let tdrv = TomlCstAdapter::new(TomlSpec::V1_1);
    let ttree = tdrv
        .parse_tree(SourceBuf::from_utf8(toml_src.as_bytes().to_vec()).unwrap())
        .unwrap();
    for (path, want) in [
        (
            &[EditStep::Key("p"), EditStep::Key("q"), EditStep::Key("r")][..],
            b"1".as_slice(),
        ),
        (
            &[EditStep::Key("t"), EditStep::Key("x"), EditStep::Key("y")][..],
            b"2",
        ),
        (
            &[EditStep::Key("a"), EditStep::Key("b"), EditStep::Key("c")][..],
            b"3",
        ),
        (&[EditStep::Key("a"), EditStep::Key("y")][..], b"4"),
        (
            &[
                EditStep::Key("fruits"),
                EditStep::Index(0),
                EditStep::Key("physical"),
                EditStep::Key("color"),
            ][..],
            b"\"red\"",
        ),
        (
            &[
                EditStep::Key("fruits"),
                EditStep::Index(0),
                EditStep::Key("varieties"),
                EditStep::Index(1),
                EditStep::Key("name"),
            ][..],
            b"\"fuji\"",
        ),
    ] {
        let nid = tdrv.resolve_path(&ttree, path).expect("toml resolve_path");
        let tok = ttree.first_token(nid).unwrap();
        assert_eq!(ttree.token_bytes(tok), want);
    }

    // HCL step-by-step resolution across labeled blocks and repeated unlabeled blocks.
    let hcl_src = "\
resource \"aws_instance\" \"web\" {
  ami = \"ami-1\"
}
resource \"aws_instance\" \"db\" {
  ami = \"ami-2\"
}
ingress {
  port = 80
}
ingress {
  port = 443
}
";
    let hdrv = HclCstAdapter::default();
    let htree = hdrv
        .parse_tree(SourceBuf::from_utf8(hcl_src.as_bytes().to_vec()).unwrap())
        .unwrap();
    let db_ami = hdrv
        .resolve_path(
            &htree,
            &[
                EditStep::Key("resource"),
                EditStep::Key("aws_instance"),
                EditStep::Key("db"),
                EditStep::Key("ami"),
            ],
        )
        .expect("hcl labeled block resolve_path");
    assert_eq!(
        htree.token_bytes(htree.first_token(db_ami).unwrap()),
        b"\"ami-2\""
    );

    let port2 = hdrv
        .resolve_path(
            &htree,
            &[
                EditStep::Key("ingress"),
                EditStep::Index(1),
                EditStep::Key("port"),
            ],
        )
        .expect("hcl repeated block resolve_path");
    assert_eq!(htree.token_bytes(htree.first_token(port2).unwrap()), b"443");
}

#[test]
fn toml_and_hcl_comment_facts_reject_synthetic_segments_and_same_line_conflicts() {
    let tdrv = TomlCstAdapter::new(TomlSpec::V1_1);
    let hdrv = HclCstAdapter::default();

    // Synthetic key/block segment targets must be rejected for comment facts.
    for src in ["[a.b]\nx = 1\n", "a.b = 1\n"] {
        let mut tree = parse_toml_str(src, TomlSpec::V1_1).unwrap();
        assert_eq!(
            tdrv.set_fact_at(
                &mut tree,
                &[EditStep::Key("a")],
                FactEdit::HeadComment("note".into())
            ),
            Err(EditError::InvalidTarget)
        );
        assert_eq!(
            tdrv.set_fact_at(
                &mut tree,
                &[EditStep::Key("a")],
                FactEdit::InlineComment("side".into())
            ),
            Err(EditError::InvalidTarget)
        );
    }
    let mut hblk = parse_hcl_str("resource \"aws\" \"web\" {\n  ami = \"1\"\n}\n").unwrap();
    for fact in [
        FactEdit::HeadComment("note".into()),
        FactEdit::InlineComment("side".into()),
    ] {
        assert_eq!(
            hdrv.set_fact_at(
                &mut hblk,
                &[EditStep::Key("resource"), EditStep::Key("aws")],
                fact
            ),
            Err(EditError::InvalidTarget)
        );
    }

    // InlineComment must reject targets followed by another token on the same line.
    let mut tarr = parse_toml_str("a = [1, 2]\n", TomlSpec::V1_1).unwrap();
    for idx in [0, 1] {
        assert_eq!(
            tdrv.set_fact_at(
                &mut tarr,
                &[EditStep::Key("a"), EditStep::Index(idx)],
                FactEdit::InlineComment("oops".into())
            ),
            Err(EditError::LayoutConflict)
        );
    }
    let mut ttbl = parse_toml_str("t = {\n  a = 1, b = 2\n}\n", TomlSpec::V1_1).unwrap();
    assert_eq!(
        tdrv.set_fact_at(
            &mut ttbl,
            &[EditStep::Key("t"), EditStep::Key("a")],
            FactEdit::InlineComment("oops".into())
        ),
        Err(EditError::LayoutConflict)
    );

    // InlineComment on a TOML section targets the header's `]` and preserves inner comments.
    let mut tsec = parse_toml_str("[server]\nhost = \"x\" # keep me\n", TomlSpec::V1_1).unwrap();
    tdrv.set_fact_at(
        &mut tsec,
        &[EditStep::Key("server")],
        FactEdit::InlineComment("sec".into()),
    )
    .expect("inline comment on section header");
    let rendered = String::from_utf8(tsec.render()).unwrap();
    assert_eq!(rendered, "[server] # sec\nhost = \"x\" # keep me\n");
    toml::validate(rendered.as_bytes()).unwrap();
    tdrv.delete_fact_at(
        &mut tsec,
        &[EditStep::Key("server")],
        FactSelector::InlineComment,
    )
    .expect("delete inline comment on section header");
    assert_eq!(
        String::from_utf8(tsec.render()).unwrap(),
        "[server]\nhost = \"x\" # keep me\n"
    );

    // InlineComment at EOF (no following token) remains allowed.
    let mut teof = parse_toml_str("a = 1", TomlSpec::V1_1).unwrap();
    tdrv.set_fact_at(
        &mut teof,
        &[EditStep::Key("a")],
        FactEdit::InlineComment("end".into()),
    )
    .expect("inline comment at EOF");
    assert_eq!(String::from_utf8(teof.render()).unwrap(), "a = 1 # end");

    // HCL single-line flow items, members, and one-line block attributes reject InlineComment.
    for (src, path) in [
        ("a = [1, 2]\n", vec![EditStep::Key("a"), EditStep::Index(0)]),
        (
            "a = { x = 1, y = 2 }\n",
            vec![EditStep::Key("a"), EditStep::Key("x")],
        ),
        (
            "b { a = 1 }\n",
            vec![EditStep::Key("b"), EditStep::Key("a")],
        ),
    ] {
        let mut tree = parse_hcl_str(src).unwrap();
        assert_eq!(
            hdrv.set_fact_at(&mut tree, &path, FactEdit::InlineComment("oops".into())),
            Err(EditError::LayoutConflict),
            "expected LayoutConflict on {src:?}"
        );
    }
}

#[test]
fn hcl_heredoc_insert_and_replace_raw_preserve_valid_layout() {
    let hdrv = HclCstAdapter::default();

    // (a) Inserting a heredoc into single-line/empty arrays and objects emits a trailing newline.
    for (src, spec) in [
        (
            "x = [1]\n",
            InsertSpec::Item(ValueSpec::Raw("<<EOF\nhi\nEOF".into())),
        ),
        (
            "x = []\n",
            InsertSpec::Item(ValueSpec::Raw("<<EOF\nhi\nEOF".into())),
        ),
        (
            "x = { a = 1 }\n",
            InsertSpec::Member {
                key: "b".into(),
                value: ValueSpec::Raw("<<EOF\nhi\nEOF".into()),
            },
        ),
    ] {
        let mut tree = parse_hcl_str(src).unwrap();
        hdrv.insert_at(&mut tree, &[EditStep::Key("x")], Position::Last, spec)
            .expect("insert heredoc");
        let rendered = String::from_utf8(tree.render()).unwrap();
        let reparsed = parse_hcl_str(&rendered)
            .unwrap_or_else(|e| panic!("invalid HCL after heredoc insert ({e:?}):\n{rendered}"));
        let (tape, _, _) = project_hcl_tape(&reparsed).unwrap();
        assert!(tape_to_json(&tape).contains("\"hi\\n\""));
    }

    // (b) Inserting a non-heredoc item after a heredoc item before another item emits a comma.
    let mut t_mid = parse_hcl_str("x = [\n  <<EOF\nhi\nEOF\n  ,\n  3\n]\n").unwrap();
    hdrv.insert_at(
        &mut t_mid,
        &[EditStep::Key("x")],
        Position::At(1),
        InsertSpec::Item(ValueSpec::Int(2)),
    )
    .expect("insert after heredoc");
    let r_mid = String::from_utf8(t_mid.render()).unwrap();
    let p_mid = parse_hcl_str(&r_mid)
        .unwrap_or_else(|e| panic!("invalid HCL after mid insert ({e:?}):\n{r_mid}"));
    let (tape_mid, _, _) = project_hcl_tape(&p_mid).unwrap();
    assert_eq!(tape_to_json(&tape_mid), r#"{"x":["hi\n",2,3]}"#);

    // (c) replace_raw with a heredoc rejects inline comments and adds a newline before `}`.
    let mut t_cm = parse_hcl_str("a = 1 # note\n").unwrap();
    assert_eq!(
        hdrv.set_path(
            &mut t_cm,
            &[EditStep::Key("a")],
            ValueSpec::Raw("<<EOF\nhi\nEOF".into())
        ),
        Err(EditError::LayoutConflict)
    );
    let mut t_one = parse_hcl_str("b { a = 1 }\n").unwrap();
    hdrv.set_path(
        &mut t_one,
        &[EditStep::Key("b"), EditStep::Key("a")],
        ValueSpec::Raw("<<EOF\nhi\nEOF".into()),
    )
    .expect("replace one-line block attr with heredoc");
    let r_one = String::from_utf8(t_one.render()).unwrap();
    let p_one = parse_hcl_str(&r_one)
        .unwrap_or_else(|e| panic!("invalid HCL after replace_raw ({e:?}):\n{r_one}"));
    let (tape_one, _, _) = project_hcl_tape(&p_one).unwrap();
    assert_eq!(tape_to_json(&tape_one), r#"{"b":{"a":"hi\n"}}"#);
}

#[test]
fn toml_section_rename_checks_entry_collisions_and_nested_aot_append_targets_parent_slice() {
    let tdrv = TomlCstAdapter::new(TomlSpec::V1_1);

    // Section rename collides with root entries and parent-section entries.
    let mut t1 = parse_toml_str("a = 1\n[b]\nx = 2\n", TomlSpec::V1_1).unwrap();
    assert_eq!(
        tdrv.rename_path(&mut t1, &[EditStep::Key("b")], "a"),
        Err(EditError::BadName)
    );
    let mut t2 = parse_toml_str("[a]\nb = 1\n[a.c]\nx = 2\n", TomlSpec::V1_1).unwrap();
    assert_eq!(
        tdrv.rename_path(&mut t2, &[EditStep::Key("a"), EditStep::Key("c")], "b"),
        Err(EditError::BadName)
    );
    let mut t3 = parse_toml_str("[[fruits]]\nb = 1\n[fruits.c]\nx = 2\n", TomlSpec::V1_1).unwrap();
    assert_eq!(
        tdrv.rename_path(
            &mut t3,
            &[
                EditStep::Key("fruits"),
                EditStep::Index(0),
                EditStep::Key("c")
            ],
            "b"
        ),
        Err(EditError::BadName)
    );

    // append_at on a nested AoT inserts inside the targeted parent slice, not after later siblings.
    let nested_src = "\
[[fruits]]
name = \"apple\"
[[fruits.items]]
id = 1
[[fruits]]
name = \"banana\"
[[fruits.items]]
id = 2
";
    let mut tn = parse_toml_str(nested_src, TomlSpec::V1_1).unwrap();
    tdrv.append_at(
        &mut tn,
        &[
            EditStep::Key("fruits"),
            EditStep::Index(0),
            EditStep::Key("items"),
        ],
        ValueSpec::Object(vec![("id".into(), ValueSpec::Int(99))]),
    )
    .expect("append to fruits[0].items");
    let rendered = String::from_utf8(tn.render()).unwrap();
    let reparsed = parse_toml_str(&rendered, TomlSpec::V1_1).expect("reparse nested AoT");
    let (tape, _, _) = project_toml_tape(&reparsed).unwrap();
    assert_eq!(
        tape_to_json(&tape),
        r#"{"fruits":[{"name":"apple","items":[{"id":1},{"id":99}]},{"name":"banana","items":[{"id":2}]}]}"#
    );
}

#[test]
fn hcl_writer_uniform_block_label_arity_templates_and_foreign_comments() {
    // Non-uniform implicit table depths from TOML must fall back to HCL object attributes.
    for toml_src in [
        "[a.b]\nx = 1\n\n[a.c.d]\ny = 2\n",
        "[a.b.c]\n\n[a.\"b.c\"]\n",
    ] {
        let ttree = parse_toml_str(toml_src, TomlSpec::V1_1).unwrap();
        let (ttape, tfacts, _) = project_toml_tape(&ttree).unwrap();
        let mut out = Vec::new();
        write_hcl(&ttape, tfacts.as_ref(), WriteOptions::default(), &mut out)
            .expect("write_hcl cross-format");
        let hcl_str = String::from_utf8(out).unwrap();
        let htree = parse_hcl_str(&hcl_str)
            .unwrap_or_else(|e| panic!("invalid cross-format HCL ({e:?}):\n{hcl_str}"));
        let (htape, _, _) = project_hcl_tape(&htree).unwrap();
        assert_eq!(tape_to_json(&htape), tape_to_json(&ttape));
    }

    // Template strings with literal `$` before `${...}` and escaped `\n` round-trip cleanly.
    for hcl_src in [
        "a = \"${var.x} $$${var.y}\"\n",
        "a = \"${var.x} $${foo\\nbar}\"\n",
    ] {
        let h1 = parse_hcl_str(hcl_src).unwrap();
        let (t1, f1, _) = project_hcl_tape(&h1).unwrap();
        let mut out = Vec::new();
        write_hcl(&t1, f1.as_ref(), WriteOptions::default(), &mut out).unwrap();
        let emitted = String::from_utf8(out).unwrap();
        assert_eq!(
            emitted.lines().count(),
            1,
            "quoted template string must not emit raw newlines:\n{emitted}"
        );
        let h2 = parse_hcl_str(&emitted)
            .unwrap_or_else(|e| panic!("emitted template string invalid ({e:?}):\n{emitted}"));
        let (t2, _, _) = project_hcl_tape(&h2).unwrap();
        assert_eq!(tape_to_json(&t2), tape_to_json(&t1));
    }

    // Unsafe foreign `/*` comments are prefixed with `# ` instead of emitting invalid HCL.
    let base_tape = stury::formats::json::build(br#"{"a": 1}"#).unwrap();
    for bad_cm in [
        b"/* unclosed".as_slice(),
        b"/* a */ b",
        b"/* a */ b /* c */",
        b"/*/",
    ] {
        let mut facts = stury::model::facts::TreeFacts::new();
        let sp = facts.push_arena(bad_cm).unwrap();
        facts.push(1, FactKind::Comment(sp));
        let mut out = Vec::new();
        write_hcl(&base_tape, Some(&facts), WriteOptions::default(), &mut out).unwrap();
        let emitted = String::from_utf8(out).unwrap();
        hcl::validate(emitted.as_bytes())
            .unwrap_or_else(|e| panic!("unsafe comment broke HCL ({e:?}):\n{emitted}"));
    }
}

#[test]
fn toml_deep_inline_tables_seal_linearly_and_hcl_expr_keys_and_parens() {
    // Deeply nested TOML inline tables seal in linear time without quadratic re-walking.
    let depth = 1_500usize;
    let mut deep = String::with_capacity(depth * 4 + 16);
    deep.push_str("a = ");
    for _ in 0..depth {
        deep.push_str("{a=");
    }
    deep.push('1');
    for _ in 0..depth {
        deep.push('}');
    }
    deep.push('\n');
    let tree = parse_toml_cst_with_limits(
        SourceBuf::from_utf8(deep.into_bytes()).unwrap(),
        TomlSpec::V1_1,
        TomlLimits {
            max_depth: 4_096,
            max_nodes: 0,
        },
    )
    .expect("deep inline tables parse and validate");
    assert!(!tree.render().is_empty());

    // Expression object keys starting with `"` decode by token kind, not leading quote byte.
    for (src, want_key) in [
        ("x = { \"a\"[0] = 1 }\n", "\"a\"[0]"),
        ("x = { \"a\" == \"b\" = 1 }\n", "\"a\" == \"b\""),
    ] {
        let htree = parse_hcl_str(src).expect("parse expr key starting with quote");
        let (tape, _, _) = project_hcl_tape(&htree).expect("project expr key starting with quote");
        let want_json = format!("{{\"x\":{{{}:1}}}}", serde_quote_ascii(want_key));
        assert_eq!(tape_to_json(&tape), want_json);
    }

    // Object keys with `?` inside strings/parens before `:` parse; dangling op before `)` fails.
    for valid_src in [
        "x = { (\"a?b\") : 1 }\n",
        "x = { local.a[\"?\"] : 1 }\n",
        "x = { (a ? b : c) : 1 }\n",
        "a = foo()\nb = foo(1,)\nc = var.list[*]\n",
    ] {
        let t = parse_hcl_str(valid_src)
            .unwrap_or_else(|e| panic!("expected valid HCL ({e:?}): {valid_src}"));
        let (tape, _, _) = project_hcl_tape(&t).expect("project valid hcl");
        assert!(!tape.nodes().is_empty());
    }
    for invalid_src in ["a = (1 + )\n", "a = [1 + ]\n", "a = x ? y\n"] {
        assert!(
            hcl::validate(invalid_src.as_bytes()).is_err(),
            "expected invalid HCL to fail: {invalid_src:?}"
        );
    }
}

fn serde_quote_ascii(s: &str) -> String {
    let mut out = String::from("\"");
    for ch in s.chars() {
        if ch == '"' {
            out.push_str("\\\"");
        } else {
            out.push(ch);
        }
    }
    out.push('"');
    out
}

#[test]
fn toml_direct_tape_matches_cst_projection_and_passes_toml_test_v10_v11() {
    // Differential parity between `parse_toml_tape` and `parse_toml_cst + project_toml_tape`.
    let cases = [
        "",
        "# comment only\n",
        "a = 1\nb = 0\nc = -42\nd = 3.14\ne = true\nf = false\n",
        "bare_key = \"hello\\tworld\\n\\\"\\\\\"\n'lit' = 'raw \\n'\n\"\" = \"empty\"\n\"u\\u00E9\" = \"caf\\u00e9\"\n",
        "ml = \"\"\"\nline1 \\\n  cont\n\"q\" \"\"qq\"\" \"\"\"\"\"\nraw = '''\nhello 'one' ''two''\n'''\n",
        "d = 2024-02-29\nt = 07:32:00.5\nodt = 1979-05-27T07:32:00Z\nldt = 1979-05-27T07:32:00\n",
        "a.b.c = 1\na.b.d = 2\n[a.b.e]\nf = 3\n[super.sub]\nx = 1\n[super]\ny = 2\n",
        "[[fruits]]\nname = \"apple\"\n[fruits.physical]\ncolor = \"red\"\n[[fruits]]\nname = \"banana\"\n",
        "inline = { a.b = 1, a.c = [1, 2, { x = \"ok\" }], }\n",
    ];
    for case in cases {
        let tree = parse_toml_str(case, TomlSpec::V1_1).expect("cst parse");
        let (cst_tape, _, _) = project_toml_tape(&tree).expect("cst project");
        let direct_tape = parse_toml_tape(case.as_bytes()).expect("direct tape");
        assert_eq!(
            tape_to_json(&direct_tape),
            tape_to_json(&cst_tape),
            "JSON parity mismatch on:\n{case}"
        );
        assert_eq!(
            direct_tape.nodes().len(),
            cst_tape.nodes().len(),
            "tape node count mismatch on:\n{case}"
        );
        toml::validate(case.as_bytes()).expect("direct validate");
    }

    // Large table (> 16 keys) triggers hash-index promotion; verify lookup + dup rejection.
    let mut big = String::new();
    for i in 0..64 {
        big.push_str(&format!("k_{i:02} = {i}\n"));
    }
    let big_cst = parse_toml_str(&big, TomlSpec::V1_1).expect("big cst");
    let (big_cst_tape, _, _) = project_toml_tape(&big_cst).expect("big cst project");
    let big_direct = parse_toml_tape(big.as_bytes()).expect("big direct");
    assert_eq!(tape_to_json(&big_direct), tape_to_json(&big_cst_tape));
    let mut big_dup = big.clone();
    big_dup.push_str("k_00 = 999\n");
    assert!(parse_toml_tape(big_dup.as_bytes()).is_err());
    assert!(toml::validate(big_dup.as_bytes()).is_err());

    // Limits parity.
    assert!(
        parse_toml_tape_with_options(
            b"a = [[[[[1]]]]]\n",
            &TomlParseOptions {
                spec: TomlSpec::V1_1,
                limits: TomlLimits {
                    max_depth: 3,
                    max_nodes: 0,
                },
            },
        )
        .is_err()
    );
    assert!(
        validate_with_options(
            b"a = 1\nb = 2\nc = 3\n",
            &TomlParseOptions {
                spec: TomlSpec::V1_1,
                limits: TomlLimits {
                    max_depth: 64,
                    max_nodes: 2,
                },
            },
        )
        .is_err()
    );

    // Official `toml-test` V1.0 (208 valid / 509 invalid) & V1.1 (218 valid / 502 invalid)
    // when the local conformance corpus is present.
    let corpus = std::path::Path::new(
        "/Users/filip/Projects/stury/src/formats/toml/test/conformance/toml-test",
    );
    if !corpus.exists() {
        return;
    }
    for (manifest, spec) in [
        ("files-toml-1.0.0", TomlSpec::V1_0),
        ("files-toml-1.1.0", TomlSpec::V1_1),
    ] {
        let list = std::fs::read_to_string(corpus.join(manifest)).expect("read manifest");
        let opts = TomlParseOptions {
            spec,
            limits: TomlLimits::default(),
        };
        let (mut valid_ok, mut invalid_ok) = (0usize, 0usize);
        let mut failures = Vec::new();
        for line in list.lines().map(str::trim).filter(|l| l.ends_with(".toml")) {
            let bytes = std::fs::read(corpus.join(line)).expect("read toml case");
            if line.starts_with("valid/") {
                let direct_res = parse_toml_tape_with_options(&bytes, &opts);
                let val_res = validate_with_options(&bytes, &opts);
                if direct_res.is_err() || val_res.is_err() {
                    failures.push(format!(
                        "[{manifest}] VALID rejected: {line} (tape={direct_res:?}, val={val_res:?})"
                    ));
                    continue;
                }
                let direct_tape = direct_res.unwrap();
                let cst =
                    parse_toml_cst_with_spec(SourceBuf::from_utf8(bytes.clone()).unwrap(), spec);
                match cst.and_then(|t| project_toml_tape(&t).map(|(tp, _, _)| tape_to_json(&tp))) {
                    Ok(cst_json) => {
                        let direct_json = tape_to_json(&direct_tape);
                        if direct_json != cst_json {
                            failures.push(format!(
                                "[{manifest}] JSON mismatch on {line}:\ndirect: {direct_json}\ncst:    {cst_json}"
                            ));
                            continue;
                        }
                    }
                    Err(e) => {
                        failures.push(format!("[{manifest}] CST rejected VALID {line}: {e:?}"));
                        continue;
                    }
                }
                valid_ok += 1;
            } else if line.starts_with("invalid/") {
                let direct_res = parse_toml_tape_with_options(&bytes, &opts);
                let val_res = validate_with_options(&bytes, &opts);
                if direct_res.is_ok() || val_res.is_ok() {
                    failures.push(format!(
                        "[{manifest}] INVALID accepted: {line} (tape_ok={}, val_ok={})",
                        direct_res.is_ok(),
                        val_res.is_ok()
                    ));
                    continue;
                }
                invalid_ok += 1;
            }
        }
        assert!(
            failures.is_empty(),
            "[{manifest}] {} failures (valid_ok={valid_ok}, invalid_ok={invalid_ok}):\n{}",
            failures.len(),
            failures.join("\n")
        );
        if spec == TomlSpec::V1_0 {
            assert_eq!((valid_ok, invalid_ok), (208, 509));
        } else {
            assert_eq!((valid_ok, invalid_ok), (218, 502));
        }
    }
}

#[test]
fn hcl_optimistic_container_rollback_and_wide_object_dup_detection() {
    // Container literals followed by expression continuations must roll back cleanly to SK_EXPR
    // and preserve every byte losslessly.
    let expr_src = "\
# leading comment
a = [1, 2][0]
b = { x = 1, y = 2 }.x
c = { x = 1 } == { x = 1 }
d = [[1, 2][0], { k = \"v\" }.k]
e = { nested = [10, 20][1], plain = [3, 4] }
";
    let tree = parse_hcl_str(expr_src).expect("parse expr continuations");
    assert_eq!(tree.render(), expr_src.as_bytes());
    let (tape, _, _) = project_hcl_tape(&tree).expect("project expr continuations");
    let json = tape_to_json(&tape);
    assert!(json.contains("\"[1, 2][0]\""), "got {json}");
    assert!(json.contains("\"{ x = 1, y = 2 }.x\""), "got {json}");
    assert!(json.contains("\"{ x = 1 } == { x = 1 }\""), "got {json}");

    // Wide object (> 16 keys) triggers seeded open-addressed NameIndex; verify both valid parse
    // and duplicate detection (including escaped key colliding with unquoted key).
    let mut wide = String::from("m = {\n");
    for i in 0..40 {
        wide.push_str(&format!("  k{i} = {i}\n"));
    }
    let valid_wide = format!("{wide}}}\n");
    let wtree = parse_hcl_str(&valid_wide).expect("parse wide object");
    assert_eq!(wtree.render(), valid_wide.as_bytes());

    let dup_plain = format!("{wide}  k17 = 999\n}}\n");
    assert!(parse_hcl_str(&dup_plain).is_err());

    let dup_escaped = format!("{wide}  \"k\\u0031\\u0037\" = 999\n}}\n");
    assert!(parse_hcl_str(&dup_escaped).is_err());
}

#[test]
fn hcl_template_escape_preservation_label_depth_and_rescan_guards() {
    use stury::model::cst::{CstLimitError, EditError};
    use stury::model::facts::{FactKind, FactStyle, TreeFacts};

    // 1. Mixed live `${...}` and escaped `$${...}` / `%%{...}` must not inject live templates.
    let mixed = concat!(
        "a = \"hi ${var.x} and $${not_live} and %%{not_dir}\"\n",
        "b = <<EOF\nhi ${var.x}\n$${not_live}\n%%{not_dir}\nEOF\n",
    );
    let h1 = parse_hcl_str(mixed).unwrap();
    let (t1, f1, _) = project_hcl_tape(&h1).unwrap();
    let mut out = Vec::new();
    write_hcl(&t1, f1.as_ref(), WriteOptions::default(), &mut out).unwrap();
    let emitted = String::from_utf8(out).unwrap();
    assert!(
        emitted.contains("hi ${var.x} and $${not_live} and %%{not_dir}"),
        "escaped template sequence became live:\n{emitted}"
    );
    assert!(
        emitted.contains("hi ${var.x}\\n$${not_live}\\n%%{not_dir}\\n"),
        "heredoc escaped template sequence became live:\n{emitted}"
    );
    let h2 = parse_hcl_str(&emitted).unwrap();
    let (t2, _, _) = project_hcl_tape(&h2).unwrap();
    assert_eq!(tape_to_json(&t2), tape_to_json(&t1));

    // 2. Unclosed `${#` / `${//` / `${/*` sequences under FactStyle::Template stay linear.
    let mut adv_tpl = String::with_capacity(96 * 1024);
    for _ in 0..8_000 {
        adv_tpl.push_str("${#${//${/*");
    }
    let jsrc = format!("{{\"s\":\"{adv_tpl}\"}}");
    let jtape = stury::formats::json::build(jsrc.as_bytes()).unwrap();
    let mut facts = TreeFacts::new();
    facts.push(2, FactKind::Style(FactStyle::Template));
    let mut wout = Vec::new();
    write_hcl(&jtape, Some(&facts), WriteOptions::default(), &mut wout).unwrap();
    hcl::validate(&wout).expect("escaped unclosed templates must produce valid HCL");

    // 3. Block label count is charged against `HclLimits::max_depth`.
    let lbls_ok = "blk \"l1\" \"l2\" \"l3\" \"l4\" \"l5\" \"l6\" \"l7\" {}\n";
    parse_hcl_cst_with_limits(
        SourceBuf::from_utf8(lbls_ok.as_bytes().to_vec()).unwrap(),
        HclLimits {
            max_depth: 8,
            max_nodes: 0,
        },
    )
    .expect("7 labels + block body fits max_depth 8");
    let lbls_over = "blk \"l1\" \"l2\" \"l3\" \"l4\" \"l5\" \"l6\" \"l7\" \"l8\" {}\n";
    assert_eq!(
        parse_hcl_cst_with_limits(
            SourceBuf::from_utf8(lbls_over.as_bytes().to_vec()).unwrap(),
            HclLimits {
                max_depth: 8,
                max_nodes: 0,
            },
        )
        .unwrap_err(),
        EditError::Limit(CstLimitError::NodeLimitExceeded)
    );

    // 4. Nested rollback-to-expr and nested heredoc rescans are capped by rescan budget.
    let mut rollback_bomb = String::from("a = ");
    for _ in 0..40 {
        rollback_bomb.push('[');
    }
    rollback_bomb.push_str(&"1,".repeat(2_000));
    rollback_bomb.push('1');
    for _ in 0..40 {
        rollback_bomb.push_str("]+1");
    }
    rollback_bomb.push('\n');
    assert_eq!(
        parse_hcl_cst(SourceBuf::from_utf8(rollback_bomb.into_bytes()).unwrap()).unwrap_err(),
        EditError::Limit(CstLimitError::NodeLimitExceeded)
    );

    let mut hdoc_bomb = String::from("a = <<E0\n");
    for i in 1..40 {
        hdoc_bomb.push_str(&format!("${{<<E{i}\n"));
    }
    hdoc_bomb.push_str(&"payload_line\n".repeat(1_000));
    for i in (1..40).rev() {
        hdoc_bomb.push_str(&format!("E{i}\n}}\n"));
    }
    hdoc_bomb.push_str("E0\n");
    assert_eq!(
        parse_hcl_cst(SourceBuf::from_utf8(hdoc_bomb.into_bytes()).unwrap()).unwrap_err(),
        EditError::Limit(CstLimitError::NodeLimitExceeded)
    );
}

#[test]
fn hcl_unicode_escapes_in_template_strings_stay_literal_and_linear() {
    // Escaped `$`/`%` or `{` next to a live `${x}` must stay escaped literals after round-trip.
    let src = concat!(
        "a = \"${x}\\u0024{evil}\"\n",
        "b = \"${x}\\u0025{evil}\"\n",
        "c = \"${x}$\\u007bevil}\"\n",
        "d = \"${x}%\\u007bevil}\"\n",
        "e = \"${x}\\u0024\\u007bevil}\"\n",
        "f = \"${x}$$\\u007bevil}\"\n",
        "g = \"${x}\\U00000024{evil}\"\n",
    );
    let tree = parse_hcl_str(src).expect("parse unicode-escaped hcl");
    let (tape, facts, _) = project_hcl_tape(&tree).expect("project unicode-escaped hcl");
    let mut out = Vec::new();
    write_hcl(&tape, facts.as_ref(), WriteOptions::default(), &mut out).expect("write hcl");
    let emitted = String::from_utf8(out).expect("utf8");
    assert!(
        emitted.contains("a = \"${x}$${evil}\""),
        "\\u0024{{ became live template:\n{emitted}"
    );
    assert!(
        emitted.contains("b = \"${x}%%{evil}\""),
        "\\u0025{{ became live template:\n{emitted}"
    );
    assert!(
        emitted.contains("c = \"${x}$${evil}\""),
        "$\\u007b became live template:\n{emitted}"
    );
    assert!(
        emitted.contains("d = \"${x}%%{evil}\""),
        "%\\u007b became live template:\n{emitted}"
    );
    assert!(
        emitted.contains("e = \"${x}$${evil}\""),
        "\\u0024\\u007b became live template:\n{emitted}"
    );
    assert!(
        emitted.contains("f = \"${x}$$${evil}\""),
        "$$\\u007b lost literal dollar:\n{emitted}"
    );
    assert!(
        emitted.contains("g = \"${x}$${evil}\""),
        "\\U00000024{{ became live template:\n{emitted}"
    );
    let tree2 = parse_hcl_str(&emitted).expect("reparse emitted hcl");
    let (tape2, _, _) = project_hcl_tape(&tree2).expect("reproject emitted hcl");
    assert_eq!(tape_to_json(&tape), tape_to_json(&tape2));

    // Many repeated `\u0024{` on a single line stay strictly linear in `write_hcl_template_string`.
    let mut long_src = String::from("a = \"${x}");
    for _ in 0..50_000 {
        long_src.push_str("\\u0024{");
    }
    long_src.push_str("\"\n");
    let ltree = parse_hcl_str(&long_src).expect("parse long unicode-escaped template");
    let (ltape, lfacts, _) = project_hcl_tape(&ltree).expect("project long template");
    let mut lout = Vec::new();
    write_hcl(&ltape, lfacts.as_ref(), WriteOptions::default(), &mut lout)
        .expect("write long template");
    hcl::validate(&lout).expect("valid long template HCL");
}

#[test]
fn toml_and_hcl_writers_preserve_root_node_comments() {
    let lua_src = b"-- leading lua comment\nreturn { a = 1 }\n";
    let jsonc_src = b"// leading jsonc comment\n{\"a\": 1}\n";
    let strict = WriteOptions {
        facts_policy: stury::model::write::FactsPolicy::Refuse,
        ..WriteOptions::default()
    };

    for (src, from, expected_frag) in [
        (lua_src.as_slice(), FormatId::Lua, "leading lua comment"),
        (
            jsonc_src.as_slice(),
            FormatId::Jsonc,
            "leading jsonc comment",
        ),
    ] {
        let toml_bytes =
            stury::convert(src, from, FormatId::Toml, &strict).expect("strict convert to toml");
        let toml_s = String::from_utf8(toml_bytes).expect("utf8");
        assert!(
            toml_s.contains(expected_frag) && toml_s.contains("a = 1"),
            "TOML dropped root comment:\n{toml_s}"
        );
        toml::validate(toml_s.as_bytes()).expect("valid TOML with root comment");

        let hcl_bytes =
            stury::convert(src, from, FormatId::Hcl, &strict).expect("strict convert to hcl");
        let hcl_s = String::from_utf8(hcl_bytes).expect("utf8");
        assert!(
            hcl_s.contains(expected_frag) && hcl_s.contains("a = 1"),
            "HCL dropped root comment:\n{hcl_s}"
        );
        hcl::validate(hcl_s.as_bytes()).expect("valid HCL with root comment");
    }
}

#[test]
fn toml_tape_decimal_float_fast_path_matches_std_parse() {
    let cases = [
        ("a", "0.0"),
        ("b", "2.28"),
        ("c", "0.00000000000001"),
        ("d", "99999999999999.9"),
        ("e", "1234567890123456.5"),
        ("f", "1.25e3"),
        ("g", "0.123456789012345"),
        ("h", "100.000000000001"),
        ("i", "3.14159265358979"),
        ("j", "-2.28"),
    ];
    let mut src = String::new();
    for (k, v) in cases {
        src.push_str(&format!("{k} = {v}\n"));
    }
    let direct = toml::parse_toml_tape(src.as_bytes()).expect("direct tape");
    let cst = parse_toml_str(&src, TomlSpec::V1_1).expect("cst");
    let (projected, _, _) = project_toml_tape(&cst).expect("project");
    assert_eq!(tape_to_json(&direct), tape_to_json(&projected));

    // Verify exact f64 bit parity with std str::parse::<f64>() for every case.
    let nodes = direct.nodes();
    let mut ki = 1usize;
    for (_, raw) in cases {
        let vi = direct.next_sibling(ki);
        assert_eq!(nodes[vi].kind(), Some(stury::model::NodeKind::Float));
        let stury::model::columnar::ScalarValue::Float64(got) = direct.to_scalar(vi) else {
            panic!("expected Float64 scalar for {raw}");
        };
        let want_bits = raw.parse::<f64>().unwrap().to_bits();
        assert_eq!(got.to_bits(), want_bits, "f64 bit mismatch for {raw}");
        ki = direct.next_sibling(vi);
    }

    // Leading-zero and trailing-dot floats remain strictly rejected on the direct tape path.
    assert!(toml::parse_toml_tape(b"x = 00.5\n").is_err());
    assert!(toml::parse_toml_tape(b"x = 2.\n").is_err());
    assert!(toml::parse_toml_tape(b"x = 2.5x\n").is_err());
}

#[test]
fn toml_tape_string_simd_bloom_transition_and_header_cache_edge_cases() {
    // 1. Single-line string boundary lengths (0..128) with tabs, escapes, UTF-8 across 8B/16B/64B.
    let mut src = String::new();
    for len in [0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 63, 64, 65, 108] {
        let payload = "a".repeat(len);
        src.push_str(&format!("p_{len} = \"{payload}\"\n"));
        src.push_str(&format!("t_{len} = \"{payload}\trest\"\n"));
        src.push_str(&format!("e_{len} = \"{payload}\\nrest\"\n"));
        src.push_str(&format!("u_{len} = \"{payload}\u{00E9}rest\"\n"));
    }

    // 2. Bloom -> hash-index transition at INDEXED_AFTER (16 -> 24 keys) + consecutive dotted headers.
    src.push_str("[wide]\n");
    for i in 0..24 {
        src.push_str(&format!("k_{i:02} = {i}\n"));
    }
    for i in 0..20 {
        src.push_str(&format!(
            "[service.svc_{i:04}]\nid = {i}\nname = \"svc_{i:04}\"\n"
        ));
    }
    src.push_str("[service.svc_0000.nested]\nflag = true\n");

    // 3. Array-of-tables must NOT reuse a cached dotted-header parent across `[[aot]]` instances.
    src.push_str("[[aot]]\n[aot.sub]\nv = 1\n[[aot]]\n[aot.sub]\nv = 2\n");

    let direct = toml::parse_toml_tape(src.as_bytes()).expect("direct parse");
    let cst = parse_toml_str(&src, TomlSpec::V1_1).expect("cst parse");
    let (projected, _, _) = project_toml_tape(&cst).expect("project");
    assert_eq!(tape_to_json(&direct), tape_to_json(&projected));

    // Reject duplicate keys across bloom-to-index boundary and duplicate cached dotted headers.
    let mut dup_idx = String::from("[wide]\n");
    for i in 0..20 {
        dup_idx.push_str(&format!("k_{i:02} = {i}\n"));
    }
    dup_idx.push_str("k_00 = 99\n");
    assert!(toml::parse_toml_tape(dup_idx.as_bytes()).is_err());

    let dup_hdr = b"[service.svc_0]\na = 1\n[service.svc_1]\na = 2\n[service.svc_0]\na = 3\n";
    assert!(toml::parse_toml_tape(dup_hdr).is_err());

    // Reject raw control bytes & DEL at 7B/8B/15B/16B/17B/64B boundaries in basic strings.
    for len in [0usize, 7, 8, 15, 16, 17, 64] {
        for bad in *b"\x00\x01\x1F\x7F" {
            let mut s = format!("k = \"{}", "a".repeat(len)).into_bytes();
            s.push(bad);
            s.extend_from_slice(b"\"\n");
            assert!(
                toml::parse_toml_tape(&s).is_err(),
                "expected reject for control byte 0x{bad:02x} at offset {len}"
            );
        }
    }
}

#[test]
fn hcl_fast_edit_matches_cst_session_byte_for_byte_across_paths_comments_and_encodings() {
    use stury::ops::edit::{BatchEditOp, EditOptions, EditSession, EditStep};

    let assert_fast_parity = |raw: &[u8], ops: &[BatchEditOp<'_>], label: &str| {
        let fast = EditSession::try_fast_hcl_commit(raw, ops, EditOptions::default())
            .unwrap_or_else(|e| panic!("{label}: fast_edit unexpected err: {e:?}"))
            .unwrap_or_else(|| panic!("{label}: expected fast path hit, got fallback"));
        let mut sess = EditSession::parse_encoded(raw, None, FormatId::Hcl)
            .unwrap_or_else(|e| panic!("{label}: CST parse err: {e:?}"));
        sess.apply_batch(ops)
            .unwrap_or_else(|e| panic!("{label}: CST apply_batch err: {e:?}"));
        let cst = sess
            .commit(EditOptions::default())
            .unwrap_or_else(|e| panic!("{label}: CST commit err: {e:?}"));
        assert_eq!(fast.bytes, cst.bytes, "{label}: bytes mismatch");
        assert_eq!(fast.edits, cst.edits, "{label}: TextEdit mismatch");
        assert_eq!(fast.encoding, cst.encoding, "{label}: encoding mismatch");
        assert_eq!(
            fast.render_original_encoding(),
            cst.render_original_encoding(),
            "{label}: re-encoded bytes mismatch"
        );
    };

    // 1. Normal top-level + commented + block-nested + repeated block + object + tuple + heredoc + rollback expr.
    let doc = concat!(
        "# header comment\n",
        "region = /* pre */ \"us-east-1\" /* post */ # inline\n",
        "replicas = 3 // slash comment\n",
        "enabled = true\n",
        "tpl = \"${var.env}\"\n",
        "note = <<-EOF\n",
        "  multi-line\n",
        "  heredoc body\n",
        "EOF\n",
        "expr_obj = { a = 1 }.a\n",
        "expr_tup = [1, 2] + [3, 4]\n",
        "locals {\n",
        "  tags = {\n",
        "    \"env\\nkey\" = \"dev\"\n",
        "    owner = \"ops\", tier = 2\n",
        "  }\n",
        "  ports = [80, 443, 8080]\n",
        "}\n",
        "resource \"aws_instance\" \"web\" {\n",
        "  ami           = \"ami-old-0\"\n",
        "  instance_type = \"t3.micro\"\n",
        "}\n",
        "resource \"aws_instance\" \"web\" {\n",
        "  ami = \"ami-old-1\"\n",
        "}\n",
        "resource \"aws_instance\" \"esc\\\"lbl\" {\n",
        "  ami = \"ami-esc\"\n",
        "}\n",
    );

    assert_fast_parity(
        doc.as_bytes(),
        &[
            BatchEditOp::Set {
                path: &[EditStep::Key("region")],
                value: ValueSpec::String("eu-west-1".into()),
            },
            BatchEditOp::Set {
                path: &[EditStep::Key("replicas")],
                value: ValueSpec::Int(12),
            },
            BatchEditOp::Set {
                path: &[EditStep::Key("enabled")],
                value: ValueSpec::Bool(false),
            },
            BatchEditOp::Set {
                path: &[EditStep::Key("tpl")],
                value: ValueSpec::String("literal ${not_tpl} %{also}".into()),
            },
            BatchEditOp::Set {
                path: &[EditStep::Key("note")],
                value: ValueSpec::String("short".into()),
            },
            BatchEditOp::Set {
                path: &[EditStep::Key("expr_obj")],
                value: ValueSpec::Float(2.5),
            },
            BatchEditOp::Set {
                path: &[EditStep::Key("expr_tup")],
                value: ValueSpec::Null,
            },
            BatchEditOp::Set {
                path: &[
                    EditStep::Key("locals"),
                    EditStep::Key("tags"),
                    EditStep::Key("env\nkey"),
                ],
                value: ValueSpec::String("prod".into()),
            },
            BatchEditOp::Set {
                path: &[
                    EditStep::Key("locals"),
                    EditStep::Key("ports"),
                    EditStep::Index(1),
                ],
                value: ValueSpec::Int(8443),
            },
            BatchEditOp::Set {
                path: &[
                    EditStep::Key("resource"),
                    EditStep::Key("aws_instance"),
                    EditStep::Key("web"),
                    EditStep::Key("ami"),
                ],
                value: ValueSpec::String("ami-new-0".into()),
            },
            BatchEditOp::Set {
                path: &[
                    EditStep::Key("resource"),
                    EditStep::Key("aws_instance"),
                    EditStep::Key("web"),
                    EditStep::Index(1),
                    EditStep::Key("ami"),
                ],
                value: ValueSpec::String("ami-new-1".into()),
            },
            BatchEditOp::Set {
                path: &[
                    EditStep::Key("resource"),
                    EditStep::Key("aws_instance"),
                    EditStep::Key("esc\"lbl"),
                    EditStep::Key("ami"),
                ],
                value: ValueSpec::String("ami-esc-new".into()),
            },
        ],
        "multi-path full HCL matrix",
    );

    // 2. Replacing a whole container value (object/tuple) with a scalar.
    assert_fast_parity(
        doc.as_bytes(),
        &[BatchEditOp::Set {
            path: &[EditStep::Key("locals"), EditStep::Key("ports")],
            value: ValueSpec::Null,
        }],
        "replace container with scalar",
    );

    // 3. No-op edit (identical value) produces empty TextEdits matching CST.
    assert_fast_parity(
        doc.as_bytes(),
        &[BatchEditOp::Set {
            path: &[EditStep::Key("replicas")],
            value: ValueSpec::Int(3),
        }],
        "no-op identical scalar",
    );

    // 4. UTF-8 BOM and UTF-16LE BOM encoding round-trip parity.
    let mut with_bom = vec![0xEF, 0xBB, 0xBF];
    with_bom.extend_from_slice(b"a = 1\n");
    assert_fast_parity(
        &with_bom,
        &[BatchEditOp::Set {
            path: &[EditStep::Key("a")],
            value: ValueSpec::Int(99),
        }],
        "utf8-bom",
    );
    let mut utf16le = vec![0xFF, 0xFE];
    for cu in "a = \"old\"\n".encode_utf16() {
        utf16le.extend_from_slice(&cu.to_le_bytes());
    }
    assert_fast_parity(
        &utf16le,
        &[BatchEditOp::Set {
            path: &[EditStep::Key("a")],
            value: ValueSpec::String("new".into()),
        }],
        "utf16le-bom",
    );
}

#[test]
fn hcl_fast_edit_falls_back_cleanly_and_rejects_duplicate_or_invalid_inputs() {
    use stury::ops::edit::{BatchEditOp, EditOptions, EditSession, EditStep};

    let valid = b"a = 1\nexpr = { k = 1 }.k\nresource \"aws\" \"web\" {\n  ami = \"x\"\n}\n";

    // Complex ops, verify=true, reflow, cross-format, non-scalar, duplicate paths, missing/block targets -> Ok(None).
    assert!(
        EditSession::try_fast_hcl_commit(
            valid,
            &[BatchEditOp::Set {
                path: &[EditStep::Key("a")],
                value: ValueSpec::Int(2),
            }],
            EditOptions {
                verify: true,
                ..Default::default()
            },
        )
        .unwrap()
        .is_none()
    );
    assert!(
        EditSession::try_fast_hcl_commit(
            valid,
            &[BatchEditOp::Set {
                path: &[EditStep::Key("a")],
                value: ValueSpec::Int(2),
            }],
            EditOptions {
                target_format: Some(FormatId::Json),
                ..Default::default()
            },
        )
        .unwrap()
        .is_none()
    );
    assert!(
        EditSession::try_fast_hcl_commit(
            valid,
            &[BatchEditOp::Delete {
                path: &[EditStep::Key("a")],
            }],
            EditOptions::default(),
        )
        .unwrap()
        .is_none()
    );
    assert!(
        EditSession::try_fast_hcl_commit(
            valid,
            &[BatchEditOp::Set {
                path: &[EditStep::Key("a")],
                value: ValueSpec::Float(f64::NAN),
            }],
            EditOptions::default(),
        )
        .unwrap()
        .is_none()
    );
    // Target pointing into a rolled-back expression `{ k = 1 }.k` must NOT match inner `k`.
    assert!(
        EditSession::try_fast_hcl_commit(
            valid,
            &[BatchEditOp::Set {
                path: &[EditStep::Key("expr"), EditStep::Key("k")],
                value: ValueSpec::Int(9),
            }],
            EditOptions::default(),
        )
        .unwrap()
        .is_none()
    );
    // Target pointing directly at a block or block label segment must fall back.
    assert!(
        EditSession::try_fast_hcl_commit(
            valid,
            &[BatchEditOp::Set {
                path: &[
                    EditStep::Key("resource"),
                    EditStep::Key("aws"),
                    EditStep::Key("web"),
                ],
                value: ValueSpec::Int(1),
            }],
            EditOptions::default(),
        )
        .unwrap()
        .is_none()
    );
    assert!(
        EditSession::try_fast_hcl_commit(
            valid,
            &[BatchEditOp::Set {
                path: &[EditStep::Key("resource")],
                value: ValueSpec::Int(1),
            }],
            EditOptions::default(),
        )
        .unwrap()
        .is_none()
    );

    // Invalid HCL & duplicate keys anywhere AFTER the matched attribute must fail identically to CST.
    let invalid_cases: &[(&str, &[u8])] = &[
        ("duplicate root attr", b"a = 1\nb = 2\na = 3\n"),
        ("attr vs block collision", b"a = 1\na {}\n"),
        (
            "mismatched block arity",
            b"a = 1\nblk \"x\" {}\nblk \"x\" \"y\" {}\n",
        ),
        ("duplicate object key", b"a = 1\nobj = { x = 1, x = 2 }\n"),
        ("unclosed block comment", b"a = 1\n/* unclosed\n"),
        ("unclosed string", b"a = 1\nb = \"unterminated\n"),
        ("unclosed block", b"a = 1\nblk {\n  x = 2\n"),
        ("invalid UTF-8 tail", b"a = 1\n# \xFF\xFE\n"),
    ];
    let op = [BatchEditOp::Set {
        path: &[EditStep::Key("a")],
        value: ValueSpec::Int(42),
    }];
    for &(name, bad) in invalid_cases {
        let fast_err = EditSession::try_fast_hcl_commit(bad, &op, EditOptions::default());
        let cst_err = EditSession::parse_encoded(bad, None, FormatId::Hcl);
        assert!(fast_err.is_err(), "{name}: fast_edit accepted invalid HCL");
        assert!(cst_err.is_err(), "{name}: CST accepted invalid HCL");
        assert_eq!(
            fast_err.unwrap_err(),
            cst_err.unwrap_err(),
            "{name}: error variant mismatch"
        );
    }
}
