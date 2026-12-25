//! Conformance, lossless CST round-trip, surgical editing, writer round-trip, and Odin
//! differential test suite for TOML 1.0/1.1 (`fmt-toml`) and HCL2 (`fmt-hcl`).

#![cfg(all(feature = "std", feature = "fmt-toml", feature = "fmt-hcl"))]

use stury::formats::hcl::{
    self, HclAlignmentPolicy, HclCstAdapter, HclLimits, HclWriter, parse_hcl_cst,
    parse_hcl_cst_with_limits, project_hcl_tape, write_hcl,
};
use stury::formats::json::write::JsonWriter;
use stury::formats::toml::{
    self, TomlCstAdapter, TomlDateTimeKind, TomlLimits, TomlNumber, TomlSpec, TomlWriter,
    parse_toml_cst_with_limits, parse_toml_cst_with_spec, parse_toml_datetime, parse_toml_number,
    project_toml_tape, write_toml,
};
use stury::model::cst::driver::{
    EditStep, FactEdit, FactSelector, InsertSpec, Position, ValueSpec,
};
use stury::model::cst::editor::apply_edits;
use stury::model::cst::layout::EditError;
use stury::model::cst::source::SourceBuf;
use stury::model::cst::trivia::CommentPolicy;
use stury::model::facts::{FactMask, FactStyle};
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
