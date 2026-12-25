//! YAML 1.2 lossless CST conformance, Core Schema, `Yaml11Safe` quoting, alias/merge projection,
//! Δ-indent editing, and `Flow <-> Block` layout conversion test suite.

#![cfg(all(feature = "cst", feature = "fmt-yaml"))]

use stury::formats::yaml::cst::{
    DuplicateKeyPolicy, QuotingPolicy, YamlProjectionLimits, YamlScalarStyle, decode_block_scalar,
    decode_double_quoted, decode_single_quoted, document_nodes, format_yaml_string, needs_quoting,
    parse_yaml_cst, parse_yaml_cst_with_depth, project_yaml_document_tape,
    project_yaml_document_tape_with_limits, project_yaml_tape, project_yaml_tape_with_policy,
};
use stury::model::NodeKind;
use stury::model::cst::{
    ChildId, CommentPolicy, CstLimitError, FormatId, SourceBuf, SourceEncoding, TapeProvenance,
    apply_edits,
};
use stury::model::facts::{FactKind, FactMask, FactStyle};
use stury::ops::edit::path::is_node_reachable_from_root;
use stury::ops::edit::{
    EditError, EditOptions, EditSession, EditStep, EditTarget, FactEdit, FactSelector, InsertSpec,
    Position, ValueSpec,
};

fn verify_opts() -> EditOptions {
    EditOptions {
        verify: true,
        ..Default::default()
    }
}

fn find_tape_member_val(
    tape: &stury::model::TreeTape<'_>,
    obj_idx: usize,
    key: &str,
) -> Option<usize> {
    let len = tape.container_len(obj_idx as u32)?;
    let mut cur = obj_idx + 1;
    let mut buf = Vec::new();
    for _ in 0..len {
        let kn = tape.nodes()[cur];
        let matched = match kn.kind() {
            Some(NodeKind::String) => {
                matches!(tape.decode_string(kn, &mut buf), Some(Ok(())))
                    && buf.as_slice() == key.as_bytes()
            }
            Some(NodeKind::Number) => tape.raw_bytes(kn) == Some(key.as_bytes()),
            Some(NodeKind::True) => key == "true",
            Some(NodeKind::False) => key == "false",
            Some(NodeKind::Null) => key == "null",
            _ => false,
        };
        let val_idx = cur + 1;
        if matched {
            return Some(val_idx);
        }
        cur = if tape.nodes()[val_idx].is_container() {
            val_idx + tape.nodes()[val_idx].n() as usize
        } else {
            val_idx + 1
        };
    }
    None
}

fn decode_tape_str(tape: &stury::model::TreeTape<'_>, idx: usize) -> String {
    let mut buf = Vec::new();
    assert!(matches!(
        tape.decode_string(tape.nodes()[idx], &mut buf),
        Some(Ok(()))
    ));
    String::from_utf8(buf).unwrap()
}

#[test]
fn lossless_roundtrip_real_world_configs_bom_crlf_multidoc() {
    let k8s = "\
# Deployment manifest
apiVersion: apps/v1
kind: Deployment
metadata:
  name: web-api # service name
  labels: {app: web, tier: backend}
spec:
  replicas: 3
  template:
    spec:
      containers:
      - name: api
        image: ghcr.io/org/api:1.2.3
        env:
          - name: LOG_LEVEL
            value: \"info\"
          - name: EMPTY_VAR
            value:
        args: [\"--port\", \"8080\",]
# footer comment
";

    let compose = "\
%YAML 1.2
---
x-logging: &default-log
  driver: json-file
  options:
    max-size: \"10m\"

services:
  app:
    <<: *default-log
    ports:
      - \"8080:80\"
    command: |
      set -euo pipefail
      exec ./server
    notes: >2-
        folded paragraph
        continues here

        second paragraph
...
";

    let gha_crlf = "name: CI\r\n\"on\":\r\n  push:\r\n    branches: [main]\r\njobs:\r\n  test:\r\n    runs-on: ubuntu-latest\r\n    steps:\r\n      - uses: actions/checkout@v4\r\n      - run: |\r\n          cargo test\r\n";

    let complex = "\
\u{FEFF}%TAG !e! tag:example.com,2024:
---
? [a, b]
: explicit_val
? explicit_only_key
compact_nested:
  - - one
    - two
  - k1: v1
    k2: v2
multiline_flow: {
  # inside flow
  a: 1, # inline flow
  b: [
    'single''quote',
    \"esc\\x41\\u00e9\\U0001F600\\0\\a\\b\\t\\n\\v\\f\\r\\e\\ \\/\\N\\_\\L\\P\",
  ],
  # flow footer
}
typed: !e!custom 42
---
second_doc: true
...
";

    for (label, raw) in [
        ("k8s", k8s.as_bytes()),
        ("compose", compose.as_bytes()),
        ("gha_crlf", gha_crlf.as_bytes()),
        ("complex_multidoc", complex.as_bytes()),
    ] {
        let tree = parse_yaml_cst(SourceBuf::from_utf8(raw.to_vec()).unwrap())
            .unwrap_or_else(|e| panic!("{label} parse failed: {e}"));
        assert!(tree.is_clean(), "{label} should be clean");
        assert_eq!(tree.render(), raw, "{label} round-trip mismatch");
        assert!(tree.render_edits().is_empty(), "{label} edits not empty");
    }

    // Verify multi-document stream projects both documents cleanly.
    let multi_tree =
        parse_yaml_cst(SourceBuf::from_utf8(complex.as_bytes().to_vec()).unwrap()).unwrap();
    assert_eq!(document_nodes(&multi_tree).len(), 2);
    let (doc0, _, _) =
        project_yaml_document_tape(&multi_tree, 0, DuplicateKeyPolicy::Last).unwrap();
    let (doc1, _, _) =
        project_yaml_document_tape(&multi_tree, 1, DuplicateKeyPolicy::Last).unwrap();
    assert_eq!(doc0.nodes()[0].kind(), Some(NodeKind::Object));
    let sec = find_tape_member_val(&doc1, 0, "second_doc").unwrap();
    assert_eq!(doc1.nodes()[sec].kind(), Some(NodeKind::True));
}

#[test]
fn scalar_decoding_escapes_and_block_chomping() {
    assert_eq!(decode_single_quoted(b"'it''s'").unwrap(), b"it's");
    assert_eq!(decode_single_quoted(b"'a\n\n  b'").unwrap(), b"a\nb");
    assert_eq!(
        decode_double_quoted(b"\"\\0\\a\\b\\t\\n\\v\\f\\r\\e\\ \\\"\\/\\\\\"").unwrap(),
        b"\x00\x07\x08\t\n\x0b\x0c\r\x1b \"/\\"
    );
    assert_eq!(
        decode_double_quoted(b"\"\\N\\_\\L\\P\\x41\\u00e9\\U0001F600\"").unwrap(),
        "\u{0085}\u{00A0}\u{2028}\u{2029}A\u{00e9}\u{1F600}".as_bytes()
    );
    assert_eq!(decode_double_quoted(b"\"a\\\n   b\"").unwrap(), b"ab");

    // Literal and folded block scalars with strip/clip/keep and explicit indent indicators.
    assert_eq!(
        decode_block_scalar(b"|\n  a\n   b\n", 0).unwrap().bytes,
        b"a\n b\n"
    );
    assert_eq!(decode_block_scalar(b"|-\n  a\n\n", 0).unwrap().bytes, b"a");
    assert_eq!(
        decode_block_scalar(b"|+\n  a\n\n", 0).unwrap().bytes,
        b"a\n\n"
    );
    assert_eq!(
        decode_block_scalar(b"|2\n   a\n", 0).unwrap().bytes,
        b" a\n"
    );
    assert_eq!(
        decode_block_scalar(b">\n  a\n  b\n\n  c\n", 0)
            .unwrap()
            .bytes,
        b"a b\nc\n"
    );
    assert_eq!(
        decode_block_scalar(b">-\n  a\n    b\n  c\n", 0)
            .unwrap()
            .bytes,
        b"a\n  b\nc"
    );
    assert_eq!(
        decode_block_scalar(b">2-\n    a\n  b\n", 0).unwrap().bytes,
        b"  a\nb"
    );
    let hdr = decode_block_scalar(b"| # header note\n  hi\n", 0).unwrap();
    assert_eq!(hdr.bytes, b"hi\n");
    assert_eq!(hdr.header_comment, Some((2, 15)));
}

#[test]
fn core_schema_types_tags_and_resolved_key_distinction() {
    let src = "\
i_dec: 42
i_hex: 0x1F
i_oct: 0o17
i_zero: -0
f_dot: .5
f_trail: 5.
f_inf: .inf
f_ninf: -.inf
f_nan: .nan
b_true: True
b_false: FALSE
n_tilde: ~
n_empty:
s_num: \"42\"
s_bool: 'true'
s_null: \"null\"
t_str: !!str 123
t_int: !!int \"456\"
t_float: !!float 3
t_local: !custom 99
";
    let tree = parse_yaml_cst(SourceBuf::from_utf8(src.as_bytes().to_vec()).unwrap()).unwrap();
    let (tape, facts, _) = project_yaml_tape(&tree).unwrap();
    let facts = facts.unwrap();

    assert_eq!(
        tape.raw_bytes(tape.nodes()[find_tape_member_val(&tape, 0, "i_dec").unwrap()]),
        Some(b"42".as_slice())
    );
    assert_eq!(
        tape.raw_bytes(tape.nodes()[find_tape_member_val(&tape, 0, "i_hex").unwrap()]),
        Some(b"31".as_slice())
    );
    assert_eq!(
        tape.raw_bytes(tape.nodes()[find_tape_member_val(&tape, 0, "i_oct").unwrap()]),
        Some(b"15".as_slice())
    );
    assert_eq!(
        tape.raw_bytes(tape.nodes()[find_tape_member_val(&tape, 0, "i_zero").unwrap()]),
        Some(b"0".as_slice())
    );
    assert_eq!(
        tape.raw_bytes(tape.nodes()[find_tape_member_val(&tape, 0, "f_dot").unwrap()]),
        Some(b"0.5".as_slice())
    );
    assert_eq!(
        tape.raw_bytes(tape.nodes()[find_tape_member_val(&tape, 0, "f_trail").unwrap()]),
        Some(b"5.0".as_slice())
    );

    let f_inf = tape.nodes()[find_tape_member_val(&tape, 0, "f_inf").unwrap()];
    assert_eq!(f_inf.kind(), Some(NodeKind::Float));
    assert_eq!(f64::from_bits(f_inf.lo()), f64::INFINITY);
    let f_ninf = tape.nodes()[find_tape_member_val(&tape, 0, "f_ninf").unwrap()];
    assert_eq!(f64::from_bits(f_ninf.lo()), f64::NEG_INFINITY);
    let f_nan = tape.nodes()[find_tape_member_val(&tape, 0, "f_nan").unwrap()];
    assert!(f64::from_bits(f_nan.lo()).is_nan());

    assert_eq!(
        tape.nodes()[find_tape_member_val(&tape, 0, "b_true").unwrap()].kind(),
        Some(NodeKind::True)
    );
    assert_eq!(
        tape.nodes()[find_tape_member_val(&tape, 0, "b_false").unwrap()].kind(),
        Some(NodeKind::False)
    );
    assert_eq!(
        tape.nodes()[find_tape_member_val(&tape, 0, "n_tilde").unwrap()].kind(),
        Some(NodeKind::Null)
    );
    assert_eq!(
        tape.nodes()[find_tape_member_val(&tape, 0, "n_empty").unwrap()].kind(),
        Some(NodeKind::Null)
    );

    assert_eq!(
        tape.nodes()[find_tape_member_val(&tape, 0, "s_num").unwrap()].kind(),
        Some(NodeKind::String)
    );
    assert_eq!(
        tape.nodes()[find_tape_member_val(&tape, 0, "s_bool").unwrap()].kind(),
        Some(NodeKind::String)
    );
    assert_eq!(
        tape.nodes()[find_tape_member_val(&tape, 0, "s_null").unwrap()].kind(),
        Some(NodeKind::String)
    );

    let t_str = find_tape_member_val(&tape, 0, "t_str").unwrap();
    assert_eq!(tape.nodes()[t_str].kind(), Some(NodeKind::String));
    assert_eq!(decode_tape_str(&tape, t_str), "123");
    assert!(
        facts
            .facts_for(t_str as u32)
            .iter()
            .any(|f| matches!(f.kind, FactKind::YamlTag(_)))
    );
    let t_int = find_tape_member_val(&tape, 0, "t_int").unwrap();
    assert_eq!(tape.nodes()[t_int].kind(), Some(NodeKind::Number));
    assert_eq!(tape.raw_bytes(tape.nodes()[t_int]), Some(b"456".as_slice()));
    let t_local = find_tape_member_val(&tape, 0, "t_local").unwrap();
    assert_eq!(tape.nodes()[t_local].kind(), Some(NodeKind::String));

    // Resolved key comparison: `1` (int) and `"1"` (string) DIFFER! `0x10` and `16` COLLIDE!
    let distinct = parse_yaml_cst(
        SourceBuf::from_utf8(
            b"1: int_one\n\"1\": str_one\ntrue: bool_t\n\"true\": str_t\n".to_vec(),
        )
        .unwrap(),
    )
    .unwrap();
    let (dtape, _, _) =
        project_yaml_tape_with_policy(&distinct, DuplicateKeyPolicy::Refuse).unwrap();
    assert_eq!(dtape.container_len(0), Some(4));

    let dup_hex =
        parse_yaml_cst(SourceBuf::from_utf8(b"16: first\n0x10: second\n".to_vec()).unwrap())
            .unwrap();
    assert_eq!(
        project_yaml_tape_with_policy(&dup_hex, DuplicateKeyPolicy::Refuse).unwrap_err(),
        EditError::SyntaxError
    );
    let (t_last, _, _) = project_yaml_tape_with_policy(&dup_hex, DuplicateKeyPolicy::Last).unwrap();
    assert_eq!(t_last.container_len(0), Some(1));
    assert_eq!(decode_tape_str(&t_last, 2), "second");

    let (t_first, _, _) =
        project_yaml_tape_with_policy(&dup_hex, DuplicateKeyPolicy::First).unwrap();
    assert_eq!(t_first.container_len(0), Some(1));
    assert_eq!(decode_tape_str(&t_first, 2), "first");

    let (t_all, _, _) = project_yaml_tape_with_policy(&dup_hex, DuplicateKeyPolicy::All).unwrap();
    assert_eq!(t_all.container_len(0), Some(2));

    // `%TAG !!` override prevents `!!int` from triggering Core Schema integer tag.
    let retagged = parse_yaml_cst(
        SourceBuf::from_utf8(b"%TAG !! tag:example.com,2024:\n---\na: !!int not_an_int\n".to_vec())
            .unwrap(),
    )
    .unwrap();
    let (rtape, _, _) = project_yaml_tape(&retagged).unwrap();
    let a = find_tape_member_val(&rtape, 0, "a").unwrap();
    assert_eq!(rtape.nodes()[a].kind(), Some(NodeKind::String));
    assert_eq!(decode_tape_str(&rtape, a), "not_an_int");
}

#[test]
fn yaml11_safe_default_quoting_vs_yaml12_strict() {
    let traps = [
        "yes",
        "no",
        "on",
        "off",
        "y",
        "n",
        "YES",
        "NO",
        "ON",
        "OFF",
        "true",
        "false",
        "null",
        "~",
        "3.10",
        "0123",
        "12:34",
        "2026-12-23",
        "=",
        "<<",
        "a: b",
        "a # b",
        " leading",
        "trailing ",
        "line1\nline2",
    ];
    for trap in traps {
        assert!(
            needs_quoting(trap, false, false, QuotingPolicy::Yaml11Safe),
            "{trap:?} must be quoted under Yaml11Safe"
        );
    }
    // `yes` and `on` are plain-safe under Yaml12Strict, whereas `true` and `a: b` still need quotes.
    assert!(!needs_quoting(
        "yes",
        false,
        false,
        QuotingPolicy::Yaml12Strict
    ));
    assert!(!needs_quoting(
        "on",
        false,
        false,
        QuotingPolicy::Yaml12Strict
    ));
    assert!(needs_quoting(
        "true",
        false,
        false,
        QuotingPolicy::Yaml12Strict
    ));
    assert!(needs_quoting(
        "a: b",
        false,
        false,
        QuotingPolicy::Yaml12Strict
    ));

    // Editing a plain value to a YAML 1.1 trap upgrades it to quoted automatically!
    let mut s =
        EditSession::parse(b"mode: auto\nversion: v1\ntime: now\n", FormatId::Yaml).unwrap();
    s.set(
        EditTarget::Path(&[EditStep::Key("mode")]),
        ValueSpec::String("on".into()),
    )
    .unwrap();
    s.set(
        EditTarget::Path(&[EditStep::Key("version")]),
        ValueSpec::String("3.10".into()),
    )
    .unwrap();
    s.set(
        EditTarget::Path(&[EditStep::Key("time")]),
        ValueSpec::String("12:34".into()),
    )
    .unwrap();
    let res = s.commit(verify_opts()).unwrap();
    let got = std::str::from_utf8(&res.bytes).unwrap();
    assert_eq!(got, "mode: \"on\"\nversion: \"3.10\"\ntime: \"12:34\"\n");

    let (_, _, bytes) = format_yaml_string(
        "plain_ok",
        None,
        false,
        false,
        QuotingPolicy::Yaml11Safe,
        0,
        b"\n",
    );
    assert_eq!(bytes, b"plain_ok");
    let (_, _, single) = format_yaml_string(
        "hello",
        Some(YamlScalarStyle::Single),
        false,
        false,
        QuotingPolicy::Yaml11Safe,
        0,
        b"\n",
    );
    assert_eq!(single, b"'hello'");
}

#[test]
fn set_insert_delete_rename_reorder_and_replace_raw() {
    // `set` preserves anchors, tags, scalar styles, and inline comments on empty values.
    let src = "\
name: 'alice'
port: 0x1F
anchored: &a !custom old
empty_val: # keep inline
empty_bare:
";
    let mut s = EditSession::parse(src.as_bytes(), FormatId::Yaml).unwrap();
    s.set(
        EditTarget::Path(&[EditStep::Key("name")]),
        ValueSpec::String("bob".into()),
    )
    .unwrap();
    s.set(
        EditTarget::Path(&[EditStep::Key("port")]),
        ValueSpec::Int(255),
    )
    .unwrap();
    s.set(
        EditTarget::Path(&[EditStep::Key("anchored")]),
        ValueSpec::String("new_val".into()),
    )
    .unwrap();
    s.set(
        EditTarget::Path(&[EditStep::Key("empty_val")]),
        ValueSpec::Int(7),
    )
    .unwrap();
    s.set(
        EditTarget::Path(&[EditStep::Key("empty_bare")]),
        ValueSpec::Bool(true),
    )
    .unwrap();
    let res = s.commit(verify_opts()).unwrap();
    let got = std::str::from_utf8(&res.bytes).unwrap();
    assert_eq!(
        got,
        "name: 'bob'\nport: 0xFF\nanchored: &a !custom new_val\nempty_val: 7 # keep inline\nempty_bare: true\n"
    );

    // `insert` into block, flow, and empty `{}` / `[]` inside block parent + root `{}`.
    let mut si = EditSession::parse(b"cfg: {}\nitems: []\nflow: {a: 1}\n", FormatId::Yaml).unwrap();
    si.insert(
        EditTarget::Path(&[EditStep::Key("cfg")]),
        Position::Last,
        InsertSpec::Member {
            key: "host".into(),
            value: ValueSpec::String("localhost".into()),
        },
    )
    .unwrap();
    si.insert(
        EditTarget::Path(&[EditStep::Key("items")]),
        Position::Last,
        InsertSpec::Item(ValueSpec::String("yes".into())),
    )
    .unwrap();
    si.insert(
        EditTarget::Path(&[EditStep::Key("flow")]),
        Position::Last,
        InsertSpec::Member {
            key: "b".into(),
            value: ValueSpec::Int(2),
        },
    )
    .unwrap();
    let ri = si.commit(verify_opts()).unwrap();
    assert_eq!(
        std::str::from_utf8(&ri.bytes).unwrap(),
        "cfg:\n  host: localhost\nitems:\n  - \"yes\"\nflow: {a: 1, b: 2}\n"
    );

    // Root `{}` stays flow on insert.
    let mut sr = EditSession::parse(b"{}", FormatId::Yaml).unwrap();
    sr.insert(
        EditTarget::Path(&[]),
        Position::Last,
        InsertSpec::Member {
            key: "x".into(),
            value: ValueSpec::Int(1),
        },
    )
    .unwrap();
    assert_eq!(sr.commit(verify_opts()).unwrap().bytes, b"{x: 1}");

    // `rename`, `replace_raw`, `reorder` on block and compact nested mappings.
    let mut sm = EditSession::parse(b"- a: 1\n  b: 2\n  c: 3\n", FormatId::Yaml).unwrap();
    sm.rename(
        EditTarget::Path(&[EditStep::Index(0), EditStep::Key("a")]),
        "alpha",
    )
    .unwrap();
    sm.replace_raw(
        EditTarget::Path(&[EditStep::Index(0), EditStep::Key("b")]),
        "[10, 20]",
    )
    .unwrap();
    sm.reorder(EditTarget::Path(&[EditStep::Index(0)]), &[2, 0, 1])
        .unwrap();
    let rm = sm.commit(verify_opts()).unwrap();
    assert_eq!(
        std::str::from_utf8(&rm.bytes).unwrap(),
        "- c: 3\n  alpha: 1\n  b: [10, 20]\n"
    );

    // Delete first entry of compact `- a: 1\n  b: 2\n` -> `- b: 2\n`.
    let mut sc = EditSession::parse(b"- a: 1\n  b: 2\n", FormatId::Yaml).unwrap();
    sc.delete(EditTarget::Path(&[EditStep::Index(0), EditStep::Key("a")]))
        .unwrap();
    assert_eq!(sc.commit(verify_opts()).unwrap().bytes, b"- b: 2\n");
}

#[test]
fn delete_comment_policies_chained_hoisting_and_empty_block_guard() {
    let src = "\
# detached banner

# attached to a
a: 1 # inline a
# detached before b

# attached to b
b: 2
c: 3
";
    // PreserveDetached keeps detached comments, removes attached comments.
    let mut sp = EditSession::parse(src.as_bytes(), FormatId::Yaml).unwrap();
    sp.delete(EditTarget::Path(&[EditStep::Key("a")])).unwrap();
    let rp = sp.commit(verify_opts()).unwrap();
    let gp = std::str::from_utf8(&rp.bytes).unwrap();
    assert!(gp.contains("# detached banner"), "{gp}");
    assert!(!gp.contains("# attached to a"), "{gp}");
    assert!(!gp.contains("# inline a"), "{gp}");
    assert!(gp.contains("b: 2\nc: 3\n"), "{gp}");

    // Commit-time DeleteAttached strips previously hoisted detached comments cleanly.
    let mut sd = EditSession::parse(src.as_bytes(), FormatId::Yaml).unwrap();
    sd.delete(EditTarget::Path(&[EditStep::Key("a")])).unwrap();
    sd.delete(EditTarget::Path(&[EditStep::Key("b")])).unwrap();
    let rd = sd
        .commit(EditOptions {
            comment_policy: CommentPolicy::DeleteAttached,
            verify: true,
            ..Default::default()
        })
        .unwrap();
    let gd = std::str::from_utf8(&rd.bytes).unwrap();
    assert!(!gd.contains("# detached banner"), "{gd}");
    assert!(!gd.contains("# detached before b"), "{gd}");
    assert_eq!(gd, "c: 3\n");

    // Empty-block guard refuses deleting the only entry of a nested block mapping.
    let mut se = EditSession::parse(b"parent:\n  only: 1\nnext: 2\n", FormatId::Yaml).unwrap();
    assert_eq!(
        se.delete(EditTarget::Path(&[
            EditStep::Key("parent"),
            EditStep::Key("only")
        ]))
        .unwrap_err(),
        EditError::LayoutConflict
    );

    // Deleting the only entry of a root block mapping turns it into `{}` cleanly.
    let mut sroot = EditSession::parse(b"only: 1\n", FormatId::Yaml).unwrap();
    sroot
        .delete(EditTarget::Path(&[EditStep::Key("only")]))
        .unwrap();
    assert_eq!(sroot.commit(verify_opts()).unwrap().bytes, b"{}\n");
}

#[test]
fn move_node_delta_indent_positive_and_negative_with_block_scalars_and_comments() {
    // Positive Δ-indent (+4): move col 0 entry (with nested map, seq, block scalar `|2`, comments)
    // down into a nested mapping at col 4!
    let src_pos = "\
# service comment
svc: # svc inline
  host: localhost
  ports:
    - 80
    - 443
  script: |2
    echo hi
    echo bye
outer:
  inner:
    existing: true
";
    let mut sp = EditSession::parse(src_pos.as_bytes(), FormatId::Yaml).unwrap();
    sp.move_node(
        EditTarget::Path(&[EditStep::Key("svc")]),
        EditTarget::Path(&[EditStep::Key("outer"), EditStep::Key("inner")]),
        Position::Last,
    )
    .unwrap();
    let rp = sp.commit(verify_opts()).unwrap();
    let gp = std::str::from_utf8(&rp.bytes).unwrap();
    assert_eq!(
        gp,
        "\
outer:
  inner:
    existing: true
    # service comment
    svc: # svc inline
      host: localhost
      ports:
        - 80
        - 443
      script: |2
        echo hi
        echo bye
"
    );

    // Negative Δ-indent (-4): move col 4 entry back up to root col 0!
    let mut sn = EditSession::parse(rp.bytes.as_slice(), FormatId::Yaml).unwrap();
    sn.move_node(
        EditTarget::Path(&[
            EditStep::Key("outer"),
            EditStep::Key("inner"),
            EditStep::Key("svc"),
        ]),
        EditTarget::Path(&[]),
        Position::First,
    )
    .unwrap();
    let rn = sn.commit(verify_opts()).unwrap();
    let gn = std::str::from_utf8(&rn.bytes).unwrap();
    assert_eq!(gn, src_pos);
}

#[test]
fn flow_block_conversion_and_layout_conflict_guard() {
    // Flow -> Block
    let mut sf = EditSession::parse(b"cfg: {a: 1, b: [2, 3]}\n", FormatId::Yaml).unwrap();
    sf.flow_to_block(EditTarget::Path(&[EditStep::Key("cfg")]), 2, false)
        .unwrap();
    let rf = sf.commit(verify_opts()).unwrap();
    assert_eq!(
        std::str::from_utf8(&rf.bytes).unwrap(),
        "cfg:\n  a: 1\n  b:\n    - 2\n    - 3\n"
    );

    // Tab indentation in block YAML is refused with LayoutConflict.
    let mut st = EditSession::parse(b"{a: 1}", FormatId::Yaml).unwrap();
    assert_eq!(
        st.flow_to_block(EditTarget::Path(&[]), 2, true)
            .unwrap_err(),
        EditError::LayoutConflict
    );

    // Block -> Flow (including literal block scalar converted to double-quoted string).
    let blk = "cfg:\n  a: 1\n  msg: |-\n    hello\n    world\n  list:\n    - x\n    - y\n";
    let mut sb = EditSession::parse(blk.as_bytes(), FormatId::Yaml).unwrap();
    sb.block_to_flow(EditTarget::Path(&[EditStep::Key("cfg")]))
        .unwrap();
    let rb = sb.commit(verify_opts()).unwrap();
    assert_eq!(
        std::str::from_utf8(&rb.bytes).unwrap(),
        "cfg: {a: 1, msg: \"hello\\nworld\", list: [x, y]}\n"
    );

    // Block -> Flow MUST reject with LayoutConflict when internal `#` comments would be lost.
    let blk_comment = "cfg:\n  # important comment\n  a: 1\n  b: 2\n";
    let mut sc = EditSession::parse(blk_comment.as_bytes(), FormatId::Yaml).unwrap();
    assert_eq!(
        sc.block_to_flow(EditTarget::Path(&[EditStep::Key("cfg")]))
            .unwrap_err(),
        EditError::LayoutConflict
    );
}

#[test]
fn anchors_aliases_merge_precedence_cycle_and_billion_laughs_guard() {
    // Merge precedence: direct keys > earlier sequence merge > later sequence merge.
    let src = "\
a: &a
  x: 1
  y: 2
b: &b
  y: 20
  z: 30
merged:
  <<: [*a, *b]
  x: 100
ref_a: *a
";
    let tree = parse_yaml_cst(SourceBuf::from_utf8(src.as_bytes().to_vec()).unwrap()).unwrap();
    let (tape, facts, prov) = project_yaml_tape(&tree).unwrap();
    let facts = facts.unwrap();
    assert_eq!(tape.nodes().len(), prov.len());

    let merged = find_tape_member_val(&tape, 0, "merged").unwrap();
    assert_eq!(tape.container_len(merged as u32), Some(3));
    let mx = find_tape_member_val(&tape, merged, "x").unwrap();
    let my = find_tape_member_val(&tape, merged, "y").unwrap();
    let mz = find_tape_member_val(&tape, merged, "z").unwrap();
    assert_eq!(tape.raw_bytes(tape.nodes()[mx]), Some(b"100".as_slice()));
    assert_eq!(tape.raw_bytes(tape.nodes()[my]), Some(b"2".as_slice()));
    assert_eq!(tape.raw_bytes(tape.nodes()[mz]), Some(b"30".as_slice()));

    assert!(matches!(prov[mx], TapeProvenance::Direct(_)));
    assert!(matches!(prov[my], TapeProvenance::YamlInherited { .. }));
    assert!(matches!(prov[mz], TapeProvenance::YamlInherited { .. }));

    let ref_a = find_tape_member_val(&tape, 0, "ref_a").unwrap();
    assert!(matches!(prov[ref_a], TapeProvenance::YamlAlias { .. }));
    assert!(
        facts
            .mask()
            .contains(FactMask::YAML_ANCHOR | FactMask::YAML_ALIAS | FactMask::STYLE)
    );
    assert!(
        facts
            .facts_for(ref_a as u32)
            .iter()
            .any(|f| matches!(f.kind, FactKind::YamlAlias(_)))
    );
    assert!(
        facts
            .facts_for(merged as u32)
            .iter()
            .any(|f| matches!(f.kind, FactKind::Style(FactStyle::Block)))
    );

    // Direct self-cycle alias MUST fail cleanly (never infinite recursion).
    let cycle = parse_yaml_cst(SourceBuf::from_utf8(b"a: &a [*a]\n".to_vec()).unwrap()).unwrap();
    assert!(project_yaml_tape(&cycle).is_err());

    // Billion-laughs exponential alias bomb MUST hit expansion cap cleanly (never OOM).
    let bomb = "\
a: &a [x, x, x, x, x, x, x, x, x, x]
b: &b [*a, *a, *a, *a, *a, *a, *a, *a, *a, *a]
c: &c [*b, *b, *b, *b, *b, *b, *b, *b, *b, *b]
d: &d [*c, *c, *c, *c, *c, *c, *c, *c, *c, *c]
e: &e [*d, *d, *d, *d, *d, *d, *d, *d, *d, *d]
f: [*e, *e, *e, *e, *e, *e, *e, *e, *e, *e]
";
    let bomb_tree =
        parse_yaml_cst(SourceBuf::from_utf8(bomb.as_bytes().to_vec()).unwrap()).unwrap();
    assert!(project_yaml_tape(&bomb_tree).is_err());
}

#[test]
fn fact_mutations_tape_provenance_utf16_detached_not_found_and_json_export() {
    // Fact mutations: HeadComment, InlineComment, FooterComment, YamlTag, YamlAnchor.
    let mut sf = EditSession::parse(b"a: 1\nb: 2\n", FormatId::Yaml).unwrap();
    sf.set_fact(
        EditTarget::Path(&[EditStep::Key("a")]),
        FactEdit::HeadComment("section a".into()),
    )
    .unwrap();
    sf.set_fact(
        EditTarget::Path(&[EditStep::Key("a")]),
        FactEdit::InlineComment("inline a".into()),
    )
    .unwrap();
    sf.set_fact(
        EditTarget::Path(&[EditStep::Key("b")]),
        FactEdit::YamlAnchor("anc_b".into()),
    )
    .unwrap();
    sf.set_fact(
        EditTarget::Path(&[EditStep::Key("b")]),
        FactEdit::YamlTag("!!int".into()),
    )
    .unwrap();
    sf.set_fact(
        EditTarget::Path(&[]),
        FactEdit::FooterComment("end of doc".into()),
    )
    .unwrap();
    let rf = sf.commit(verify_opts()).unwrap();
    let gf = std::str::from_utf8(&rf.bytes).unwrap();
    assert!(gf.contains("# section a\na: 1 # inline a\n"), "{gf}");
    assert!(
        gf.contains("b: !!int &anc_b 2\n") || gf.contains("b: &anc_b !!int 2\n"),
        "{gf}"
    );
    assert!(gf.contains("# end of doc\n"), "{gf}");

    // Delete anchor & inline comment facts cleanly.
    sf.delete_fact(
        EditTarget::Path(&[EditStep::Key("a")]),
        FactSelector::InlineComment,
    )
    .unwrap();
    sf.delete_fact(
        EditTarget::Path(&[EditStep::Key("b")]),
        FactSelector::YamlAnchor,
    )
    .unwrap();
    let rf2 = sf.commit(verify_opts()).unwrap();
    let gf2 = std::str::from_utf8(&rf2.bytes).unwrap();
    assert!(!gf2.contains("# inline a"), "{gf2}");
    assert!(!gf2.contains("&anc_b"), "{gf2}");

    // Cross-spec YAML -> JSON export reports dropped facts.
    #[cfg(feature = "fmt-json")]
    {
        let json_res = sf
            .commit(EditOptions {
                target_format: Some(FormatId::Json),
                verify: true,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(json_res.bytes, br#"{"a": 1, "b": 2}"#);
        assert!(
            json_res
                .dropped
                .contains(FactMask::COMMENT | FactMask::YAML_TAG)
        );
    }

    // Provenance targeting + detached node `NotFound` check.
    let mut sd = EditSession::parse(b"k1: 10\nk2: 20\n", FormatId::Yaml).unwrap();
    let k1_cid = sd
        .resolve(EditTarget::Path(&[EditStep::Key("k1")]))
        .unwrap();
    let k1_nid = k1_cid.as_node().unwrap();
    assert!(is_node_reachable_from_root(sd.tree(), k1_nid));
    // Tape node index 2 is value `10` (0=Object, 1=Key("k1"), 2=Number(10)).
    let val_prov = sd.project_tape().unwrap().2[2];
    let val_cid = sd.resolve_provenance(val_prov).unwrap();
    sd.set(EditTarget::Node(val_cid), ValueSpec::Int(11))
        .unwrap();
    sd.delete(EditTarget::Node(k1_cid)).unwrap();
    assert!(!is_node_reachable_from_root(sd.tree(), k1_nid));
    assert_eq!(
        sd.set(EditTarget::Node(k1_cid), ValueSpec::Int(99))
            .unwrap_err(),
        EditError::NotFound
    );
    assert_eq!(
        sd.delete(EditTarget::Node(k1_cid)).unwrap_err(),
        EditError::NotFound
    );
    assert_eq!(sd.commit(verify_opts()).unwrap().bytes, b"k2: 20\n");

    // UTF-16LE with BOM + OffsetMap minimal edit mapping.
    let utf8_src = "emoji: \"😀\"\ncount: 1\n";
    let enc = SourceEncoding::Utf16Le { has_bom: true };
    let raw16 = SourceBuf::encode_from_utf8(utf8_src.as_bytes(), enc).unwrap();
    let mut s16 = EditSession::parse_encoded(&raw16, None, FormatId::Yaml).unwrap();
    s16.set(
        EditTarget::Path(&[EditStep::Key("count")]),
        ValueSpec::Int(2),
    )
    .unwrap();
    let r16 = s16.commit(verify_opts()).unwrap();
    assert_eq!(r16.edits.len(), 1);
    assert_eq!(apply_edits(utf8_src.as_bytes(), &r16.edits), r16.bytes);
    let orig_range = r16.edits[0].orig_range(s16.tree().source().offset_map());
    let reencoded = r16.render_original_encoding();
    assert_eq!(
        reencoded,
        SourceBuf::encode_from_utf8("emoji: \"😀\"\ncount: 2\n".as_bytes(), enc).unwrap()
    );
    assert_eq!(&raw16[orig_range], b"1\x00");
}

#[test]
fn syntax_errors_rejected_cleanly() {
    let bad_inputs: &[&[u8]] = &[
        b"a: \"unterminated",
        b"a: 'unterminated",
        b"a: \"bad\\qescape\"",
        b"a: [1, 2",
        b"a: {k: 1",
        b"a: |0\n  hi\n",
        b"a:\n\tbad_tab: 1\n",
        b"%YAML 1.2\na: 1\n",
        b"a: &\n",
        b"a: *\n",
    ];
    for &bad in bad_inputs {
        assert!(
            EditSession::parse(bad, FormatId::Yaml).is_err(),
            "expected syntax error for {:?}",
            String::from_utf8_lossy(bad)
        );
    }

    // Undefined alias fails during tape projection.
    let undef = parse_yaml_cst(SourceBuf::from_utf8(b"a: *missing\n".to_vec()).unwrap()).unwrap();
    assert!(project_yaml_tape(&undef).is_err());

    // Invalid non-mapping merge target fails during tape projection.
    let bad_merge = parse_yaml_cst(SourceBuf::from_utf8(b"<<: 42\n".to_vec()).unwrap()).unwrap();
    assert!(project_yaml_tape(&bad_merge).is_err());

    // Detached node passed to Position::Before returns NotFound.
    let mut s = EditSession::parse(b"a: 1\nb: 2\n", FormatId::Yaml).unwrap();
    let a = s.resolve(EditTarget::Path(&[EditStep::Key("a")])).unwrap();
    s.delete(EditTarget::Node(a)).unwrap();
    assert_eq!(
        s.insert(
            EditTarget::Path(&[]),
            Position::Before(a),
            InsertSpec::Member {
                key: "c".into(),
                value: ValueSpec::Int(3),
            },
        )
        .unwrap_err(),
        EditError::NotFound
    );
    let _ = ChildId::node(s.tree().root()).unwrap();
}

#[test]
fn edge_cases_block_scalar_replace_zero_indent_seq_wide_map_and_positions() {
    // Replacing a literal block scalar with an int keeps newline before sibling, and replacing
    // a block scalar with a multiline string preserves literal `|` style.
    let mut sb = EditSession::parse(b"msg: |\n  old\nnext: 1\n", FormatId::Yaml).unwrap();
    sb.set(
        EditTarget::Path(&[EditStep::Key("msg")]),
        ValueSpec::String("line1\nline2\n".into()),
    )
    .unwrap();
    assert_eq!(
        std::str::from_utf8(&sb.commit(verify_opts()).unwrap().bytes).unwrap(),
        "msg: |\n  line1\n  line2\nnext: 1\n"
    );
    sb.set(
        EditTarget::Path(&[EditStep::Key("msg")]),
        ValueSpec::Int(42),
    )
    .unwrap();
    assert_eq!(
        std::str::from_utf8(&sb.commit(verify_opts()).unwrap().bytes).unwrap(),
        "msg: 42\nnext: 1\n"
    );

    // Scalar <-> container replacement preserves anchor and inline comment cleanly.
    let mut sc = EditSession::parse(b"a: &anc 1\nb: # keep\n  k: 2\n", FormatId::Yaml).unwrap();
    sc.set(
        EditTarget::Path(&[EditStep::Key("a")]),
        ValueSpec::Object(vec![("x".into(), ValueSpec::Int(10))]),
    )
    .unwrap();
    sc.set(EditTarget::Path(&[EditStep::Key("b")]), ValueSpec::Int(99))
        .unwrap();
    let rc = sc.commit(verify_opts()).unwrap();
    assert_eq!(
        std::str::from_utf8(&rc.bytes).unwrap(),
        "a: &anc\n  x: 10\nb: 99 # keep\n"
    );

    // Zero-indented block sequence inside mapping: insert + move_node with Δ-indent +2.
    let zsrc = "items:\n- one\n- two\nbox:\n  keep: true\n";
    let mut sz = EditSession::parse(zsrc.as_bytes(), FormatId::Yaml).unwrap();
    let one = sz
        .resolve(EditTarget::Path(&[
            EditStep::Key("items"),
            EditStep::Index(0),
        ]))
        .unwrap();
    sz.insert(
        EditTarget::Path(&[EditStep::Key("items")]),
        Position::After(one),
        InsertSpec::Item(ValueSpec::String("middle".into())),
    )
    .unwrap();
    sz.move_node(
        EditTarget::Path(&[EditStep::Key("items")]),
        EditTarget::Path(&[EditStep::Key("box")]),
        Position::Last,
    )
    .unwrap();
    let rz = sz.commit(verify_opts()).unwrap();
    assert_eq!(
        std::str::from_utf8(&rz.bytes).unwrap(),
        "box:\n  keep: true\n  items:\n  - one\n  - middle\n  - two\n"
    );

    // Negative Δ-indent move of multiline quoted scalar + multiline flow array.
    let msrc = "\
outer:
  inner:
    note: \"hello
      world\"
    arr: [
      1,
      2
    ]
    stay: true
";
    let mut sm = EditSession::parse(msrc.as_bytes(), FormatId::Yaml).unwrap();
    sm.move_node(
        EditTarget::Path(&[
            EditStep::Key("outer"),
            EditStep::Key("inner"),
            EditStep::Key("note"),
        ]),
        EditTarget::Path(&[]),
        Position::Last,
    )
    .unwrap();
    sm.move_node(
        EditTarget::Path(&[
            EditStep::Key("outer"),
            EditStep::Key("inner"),
            EditStep::Key("arr"),
        ]),
        EditTarget::Path(&[]),
        Position::Last,
    )
    .unwrap();
    let rm = sm.commit(verify_opts()).unwrap();
    let gm = std::str::from_utf8(&rm.bytes).unwrap();
    assert!(gm.contains("\nnote: \"hello\n  world\"\n"), "{gm}");
    assert!(gm.contains("\narr: [\n  1,\n  2\n ]\n"), "{gm}");

    // Wide mapping (> 64 entries) exercises ContainerHashIndex lazy build & invalidation.
    let mut wide = String::new();
    for i in 0..80 {
        wide.push_str(&format!("k{i}: {i}\n"));
    }
    let mut sw = EditSession::parse(wide.as_bytes(), FormatId::Yaml).unwrap();
    sw.set(
        EditTarget::Path(&[EditStep::Key("k75")]),
        ValueSpec::Int(750),
    )
    .unwrap();
    sw.rename(EditTarget::Path(&[EditStep::Key("k10")]), "k10_new")
        .unwrap();
    sw.delete(EditTarget::Path(&[EditStep::Key("k50")]))
        .unwrap();
    assert_eq!(
        sw.resolve(EditTarget::Path(&[EditStep::Key("k10")]))
            .unwrap_err(),
        EditError::NotFound
    );
    assert!(
        sw.resolve(EditTarget::Path(&[EditStep::Key("k10_new")]))
            .is_ok()
    );
    let rw = sw.commit(verify_opts()).unwrap();
    let gw = std::str::from_utf8(&rw.bytes).unwrap();
    assert!(gw.contains("k75: 750\n"));
    assert!(gw.contains("k10_new: 10\n"));
    assert!(!gw.contains("k50: 50\n"));

    // Multiline flow -> block preserves banner + item comments cleanly.
    let mf = "cfg: { # banner\n  # item a\n  a: 1, # inline a\n  b: 2\n}\n";
    let mut sf = EditSession::parse(mf.as_bytes(), FormatId::Yaml).unwrap();
    sf.flow_to_block(EditTarget::Path(&[EditStep::Key("cfg")]), 2, false)
        .unwrap();
    let rf = sf.commit(verify_opts()).unwrap();
    let gf = std::str::from_utf8(&rf.bytes).unwrap();
    assert!(gf.contains("# banner"), "{gf}");
    assert!(gf.contains("# item a"), "{gf}");
    assert!(gf.contains("# inline a"), "{gf}");
}

#[test]
fn alias_merge_bombs_stack_depth_and_tag_expansion_guards() {
    // 1. 3-wide x 17-deep `<<` exponential merge DAG bomb fails fast.
    let mut dag = String::from("a0: &a0 {x: 1}\n");
    for i in 1..=17 {
        let prev = i - 1;
        dag.push_str(&format!(
            "a{i}: &a{i} {{<<: [*a{prev}, *a{prev}, *a{prev}]}}\n"
        ));
    }
    let dag_tree = parse_yaml_cst(SourceBuf::from_utf8(dag.into_bytes()).unwrap()).unwrap();
    let t0 = std::time::Instant::now();
    assert!(matches!(
        project_yaml_tape(&dag_tree),
        Err(EditError::Limit(CstLimitError::NodeLimitExceeded))
    ));
    assert!(
        t0.elapsed().as_secs() < 10,
        "merge DAG bomb took {:?}",
        t0.elapsed()
    );

    // 2. Suppressed-duplicate `<<` CPU bomb: 1,000-key `&base` merged into 500 overriding maps.
    let mut sup = String::from("base: &base\n");
    for i in 0..1000 {
        sup.push_str(&format!("  k{i}: {i}\n"));
    }
    for m in 0..500 {
        sup.push_str(&format!("m{m}:\n  <<: *base\n  k0: {m}\n"));
    }
    let sup_tree = parse_yaml_cst(SourceBuf::from_utf8(sup.into_bytes()).unwrap()).unwrap();
    assert!(project_yaml_tape(&sup_tree).is_err());

    // 3. Byte-amplification alias bomb: deterministic tight-limit test AND real 1 MiB x 100 bomb.
    let small_amp = format!(
        "big: &big \"{}\"\nrefs: [*big, *big, *big, *big]\n",
        "a".repeat(2048)
    );
    let small_tree = parse_yaml_cst(SourceBuf::from_utf8(small_amp.into_bytes()).unwrap()).unwrap();
    let tight = YamlProjectionLimits {
        max_alias_bytes: 4096,
        ..YamlProjectionLimits::default()
    };
    assert!(
        project_yaml_document_tape_with_limits(&small_tree, 0, DuplicateKeyPolicy::Last, tight)
            .is_err()
    );

    let mut big_amp = String::with_capacity(1_100_000);
    big_amp.push_str("big: &big \"");
    big_amp.extend(std::iter::repeat_n('x', 1024 * 1024));
    big_amp.push_str("\"\nrefs: [");
    for i in 0..100 {
        if i > 0 {
            big_amp.push_str(", ");
        }
        big_amp.push_str("*big");
    }
    big_amp.push_str("]\n");
    let big_tree = parse_yaml_cst(SourceBuf::from_utf8(big_amp.into_bytes()).unwrap()).unwrap();
    let t1 = std::time::Instant::now();
    assert!(matches!(
        project_yaml_tape(&big_tree),
        Err(EditError::Limit(CstLimitError::NodeLimitExceeded))
    ));
    assert!(
        t1.elapsed().as_secs() < 10,
        "byte-amp alias bomb took {:?}",
        t1.elapsed()
    );

    // 4. 60 x 200 alias-chained deep nesting bomb fails cleanly without stack overflow.
    let open = "[".repeat(120);
    let close = "]".repeat(120);
    let mut deep = format!("a0: &a0 {open}1{close}\n");
    for i in 1..60 {
        let prev = i - 1;
        deep.push_str(&format!("a{i}: &a{i} {open}*a{prev}{close}\n"));
    }
    let deep_tree = parse_yaml_cst(SourceBuf::from_utf8(deep.into_bytes()).unwrap()).unwrap();
    assert!(project_yaml_tape(&deep_tree).is_err());

    // Deep ValueSpec recursion in builder hits depth limit cleanly.
    let mut nested_spec = ValueSpec::Int(1);
    for _ in 0..300 {
        nested_spec = ValueSpec::Array(vec![nested_spec]);
    }
    let mut s_deep = EditSession::parse(b"a: 1\n", FormatId::Yaml).unwrap();
    assert!(
        s_deep
            .set(EditTarget::Path(&[EditStep::Key("a")]), nested_spec)
            .is_err()
    );

    // 5. `%TAG` primary handle resolution, undeclared handle rejection, directive validation,
    // and cumulative expanded tag byte cap.
    let primary_tag = b"%TAG ! tag:yaml.org,2002:\n---\nn: !int 42\n";
    let pt_tree = parse_yaml_cst(SourceBuf::from_utf8(primary_tag.to_vec()).unwrap()).unwrap();
    let (pt_tape, _, _) = project_yaml_tape(&pt_tree).unwrap();
    let n_idx = find_tape_member_val(&pt_tape, 0, "n").unwrap();
    assert_eq!(pt_tape.nodes()[n_idx].kind(), Some(NodeKind::Number));
    assert_eq!(
        pt_tape.raw_bytes(pt_tape.nodes()[n_idx]),
        Some(b"42".as_slice())
    );

    let undef_tag =
        parse_yaml_cst(SourceBuf::from_utf8(b"a: !undef!foo bar\n".to_vec()).unwrap()).unwrap();
    assert_eq!(
        project_yaml_tape(&undef_tag).unwrap_err(),
        EditError::SyntaxError
    );

    for bad_dir in [
        b"%YAML\n---\na: 1\n".as_slice(),
        b"%YAML 1\n---\na: 1\n",
        b"%YAML 1.2 extra\n---\na: 1\n",
        b"%YAML 1.2\n%YAML 1.2\n---\na: 1\n",
        b"%TAG !a!\n---\na: 1\n",
        b"%TAG !a! x\n%TAG !a! y\n---\na: 1\n",
    ] {
        assert_eq!(
            EditSession::parse(bad_dir, FormatId::Yaml).unwrap_err(),
            EditError::SyntaxError,
            "expected syntax error for {:?}",
            String::from_utf8_lossy(bad_dir)
        );
    }

    let mut tag_bomb = format!("%TAG !b! tag:example.com/{}\n---\n[", "a".repeat(2000));
    for i in 0..100 {
        if i > 0 {
            tag_bomb.push_str(", ");
        }
        tag_bomb.push_str("!b!x 1");
    }
    tag_bomb.push_str("]\n");
    let tb_tree = parse_yaml_cst(SourceBuf::from_utf8(tag_bomb.into_bytes()).unwrap()).unwrap();
    let tight_tag = YamlProjectionLimits {
        max_expanded_tag_bytes: 16_384,
        ..YamlProjectionLimits::default()
    };
    assert!(
        project_yaml_document_tape_with_limits(&tb_tree, 0, DuplicateKeyPolicy::Last, tight_tag)
            .is_err()
    );
}

#[test]
fn col0_block_scalar_strict_doc_boundaries_compact_moves_and_raw_block_replace() {
    // Col-0 empty block scalar `a: |\nb: 1\n` parses as `{a: "", b: 1}`.
    let tree = parse_yaml_cst(SourceBuf::from_utf8(b"a: |\nb: 1\n".to_vec()).unwrap()).unwrap();
    assert_eq!(tree.render(), b"a: |\nb: 1\n");
    let (tape, _, _) = project_yaml_tape(&tree).unwrap();
    assert_eq!(tape.container_len(0), Some(2));
    assert_eq!(
        decode_tape_str(&tape, find_tape_member_val(&tape, 0, "a").unwrap()),
        ""
    );
    assert_eq!(
        tape.raw_bytes(tape.nodes()[find_tape_member_val(&tape, 0, "b").unwrap()]),
        Some(b"1".as_slice())
    );

    // Strict multi-document boundary & trailing garbage rejection.
    for garbage in [
        b"a: 1\ninvalid garbage\n".as_slice(),
        b"{a: 1} {b: 2}",
        b"[1, 2] junk",
        b"\"a\" \"b\"",
        b"a: {x: 1} junk\nb: 2\n",
        b"a: 1\n... junk\n",
    ] {
        assert_eq!(
            EditSession::parse(garbage, FormatId::Yaml).unwrap_err(),
            EditError::SyntaxError,
            "expected SyntaxError for {:?}",
            String::from_utf8_lossy(garbage)
        );
    }

    // `validate_raw_value` / `replace_raw` rejects multi-document raw inputs.
    let mut s_raw = EditSession::parse(b"a: 1\n", FormatId::Yaml).unwrap();
    assert_eq!(
        s_raw
            .replace_raw(EditTarget::Path(&[EditStep::Key("a")]), "1\n---\n2")
            .unwrap_err(),
        EditError::SyntaxError
    );

    // Compact `- a: 1\n  b: 2\n` same-container `move_node` (both directions) & Raw `First`.
    let mut sm1 = EditSession::parse(b"- a: 1\n  b: 2\n", FormatId::Yaml).unwrap();
    sm1.move_node(
        EditTarget::Path(&[EditStep::Index(0), EditStep::Key("a")]),
        EditTarget::Path(&[EditStep::Index(0)]),
        Position::Last,
    )
    .unwrap();
    assert_eq!(
        sm1.commit(verify_opts()).unwrap().bytes,
        b"- b: 2\n  a: 1\n"
    );

    let mut sm2 = EditSession::parse(b"- a: 1\n  b: 2\n", FormatId::Yaml).unwrap();
    sm2.move_node(
        EditTarget::Path(&[EditStep::Index(0), EditStep::Key("b")]),
        EditTarget::Path(&[EditStep::Index(0)]),
        Position::First,
    )
    .unwrap();
    assert_eq!(
        sm2.commit(verify_opts()).unwrap().bytes,
        b"- b: 2\n  a: 1\n"
    );

    let mut sr = EditSession::parse(b"- a: 1\n  b: 2\n", FormatId::Yaml).unwrap();
    sr.insert(
        EditTarget::Path(&[EditStep::Index(0)]),
        Position::First,
        InsertSpec::Raw("x: 0".into()),
    )
    .unwrap();
    assert_eq!(
        sr.commit(verify_opts()).unwrap().bytes,
        b"- x: 0\n  a: 1\n  b: 2\n"
    );

    // `replace_raw` with multiline block map & block scalar inside nested block.
    let mut s_blk =
        EditSession::parse(b"outer:\n  cfg: 1\n  msg: old\n  next: 2\n", FormatId::Yaml).unwrap();
    s_blk
        .replace_raw(
            EditTarget::Path(&[EditStep::Key("outer"), EditStep::Key("cfg")]),
            "x: 1\ny: 2",
        )
        .unwrap();
    s_blk
        .replace_raw(
            EditTarget::Path(&[EditStep::Key("outer"), EditStep::Key("msg")]),
            "|\n  hello\n  world\n",
        )
        .unwrap();
    let r_blk = s_blk.commit(verify_opts()).unwrap();
    assert_eq!(
        std::str::from_utf8(&r_blk.bytes).unwrap(),
        "outer:\n  cfg:\n    x: 1\n    y: 2\n  msg: |\n    hello\n    world\n  next: 2\n"
    );

    // Block raw inside flow container refused with LayoutConflict.
    let mut s_fl = EditSession::parse(b"{a: 1}", FormatId::Yaml).unwrap();
    assert_eq!(
        s_fl.replace_raw(EditTarget::Path(&[EditStep::Key("a")]), "x: 1\ny: 2")
            .unwrap_err(),
        EditError::LayoutConflict
    );
}

#[test]
fn fact_soundness_flow_guards_and_alias_unshare_workflow() {
    // FooterComment on nested block preserves sibling indent & attached comments.
    let nested = "outer:\n  inner:\n    a: 1\n  # sib note\n  sibling: 2\n";
    let mut sf = EditSession::parse(nested.as_bytes(), FormatId::Yaml).unwrap();
    sf.set_fact(
        EditTarget::Path(&[EditStep::Key("outer"), EditStep::Key("inner")]),
        FactEdit::FooterComment("end inner".into()),
    )
    .unwrap();
    let rf = sf.commit(verify_opts()).unwrap();
    assert_eq!(
        std::str::from_utf8(&rf.bytes).unwrap(),
        "outer:\n  inner:\n    a: 1\n    # end inner\n  # sib note\n  sibling: 2\n"
    );
    sf.delete_fact(
        EditTarget::Path(&[EditStep::Key("outer"), EditStep::Key("inner")]),
        FactSelector::FooterComment,
    )
    .unwrap();
    assert_eq!(sf.commit(verify_opts()).unwrap().bytes, nested.as_bytes());

    // HeadComment preserves detached banner and handles compact `- a: 1` cleanly.
    let mut sh = EditSession::parse(b"# banner\n\n# old\na: 1\n", FormatId::Yaml).unwrap();
    sh.set_fact(
        EditTarget::Path(&[EditStep::Key("a")]),
        FactEdit::HeadComment("new head".into()),
    )
    .unwrap();
    assert_eq!(
        std::str::from_utf8(&sh.commit(verify_opts()).unwrap().bytes).unwrap(),
        "# banner\n\n# new head\na: 1\n"
    );

    let mut shc = EditSession::parse(b"- a: 1\n  b: 2\n", FormatId::Yaml).unwrap();
    shc.set_fact(
        EditTarget::Path(&[EditStep::Index(0), EditStep::Key("a")]),
        FactEdit::HeadComment("first key".into()),
    )
    .unwrap();
    assert_eq!(
        std::str::from_utf8(&shc.commit(verify_opts()).unwrap().bytes).unwrap(),
        "- # first key\n  a: 1\n  b: 2\n"
    );

    // YamlAnchor/YamlTag on empty-null and multi-decoration block container.
    let mut sd = EditSession::parse(b"a:\ncfg: !!map &anc\n  k: 1\n", FormatId::Yaml).unwrap();
    sd.set_fact(
        EditTarget::Path(&[EditStep::Key("a")]),
        FactEdit::YamlAnchor("x".into()),
    )
    .unwrap();
    sd.delete_fact(
        EditTarget::Path(&[EditStep::Key("cfg")]),
        FactSelector::YamlAnchor,
    )
    .unwrap();
    assert_eq!(
        std::str::from_utf8(&sd.commit(verify_opts()).unwrap().bytes).unwrap(),
        "a: &x\ncfg: !!map\n  k: 1\n"
    );

    // InlineComment on block scalar & nested single-line flow entry.
    let mut si =
        EditSession::parse(b"msg: |\n  hi\nouter:\n  f: {a: 1, b: 2}\n", FormatId::Yaml).unwrap();
    si.set_fact(
        EditTarget::Path(&[EditStep::Key("msg")]),
        FactEdit::InlineComment("header note".into()),
    )
    .unwrap();
    si.set_fact(
        EditTarget::Path(&[
            EditStep::Key("outer"),
            EditStep::Key("f"),
            EditStep::Key("a"),
        ]),
        FactEdit::InlineComment("flow note".into()),
    )
    .unwrap();
    let ri = si.commit(verify_opts()).unwrap();
    let gi = std::str::from_utf8(&ri.bytes).unwrap();
    assert!(gi.starts_with("msg: | # header note\n  hi\n"), "{gi}");
    assert!(gi.contains("# flow note"), "{gi}");
    si.delete_fact(
        EditTarget::Path(&[EditStep::Key("msg")]),
        FactSelector::InlineComment,
    )
    .unwrap();
    assert!(
        std::str::from_utf8(&si.commit(verify_opts()).unwrap().bytes)
            .unwrap()
            .starts_with("msg: |\n  hi\n")
    );

    // `flow_to_block` rejects flow-inside-flow and preserves Zone 4 footer comments.
    let mut sf_in_fl = EditSession::parse(b"{a: [1, 2]}", FormatId::Yaml).unwrap();
    assert_eq!(
        sf_in_fl
            .flow_to_block(EditTarget::Path(&[EditStep::Key("a")]), 2, false)
            .unwrap_err(),
        EditError::LayoutConflict
    );
    let z4 = b"cfg: {\n  a: 1,\n  # zone4 footer\n}\nnext: 2\n";
    let mut sz4 = EditSession::parse(z4, FormatId::Yaml).unwrap();
    sz4.flow_to_block(EditTarget::Path(&[EditStep::Key("cfg")]), 2, false)
        .unwrap();
    let rz4 = sz4.commit(verify_opts()).unwrap();
    let gz4 = std::str::from_utf8(&rz4.bytes).unwrap();
    assert!(gz4.contains("# zone4 footer"), "{gz4}");
    assert!(gz4.contains("next: 2\n"), "{gz4}");

    // `EditOptions::edit_anchors = false` refuses with `AliasUnshare`; `true` unshares
    // cleanly, populates `CommitResult::unshared`, and passes `verify: true`.
    let shared = "\
base: &base
  x: 1
  y: 2
copy: *base
merged:
  <<: *base
  z: 3
";
    // Default (`edit_anchors = false`) refuses editing anchor, alias, inherited TapeNode, and anchor deletion.
    let mut s_refuse = EditSession::parse(shared.as_bytes(), FormatId::Yaml).unwrap();
    assert_eq!(
        s_refuse
            .set(
                EditTarget::Path(&[EditStep::Key("base"), EditStep::Key("x")]),
                ValueSpec::Int(99)
            )
            .unwrap_err(),
        EditError::AliasUnshare
    );
    assert_eq!(
        s_refuse
            .set(
                EditTarget::Path(&[EditStep::Key("copy"), EditStep::Key("x")]),
                ValueSpec::Int(42)
            )
            .unwrap_err(),
        EditError::AliasUnshare
    );
    assert_eq!(
        s_refuse
            .delete_fact(
                EditTarget::Path(&[EditStep::Key("base")]),
                FactSelector::YamlAnchor
            )
            .unwrap_err(),
        EditError::AliasUnshare
    );
    let inherited_prov = {
        let (tape, _, prov) = s_refuse.project_tape().unwrap();
        let merged = find_tape_member_val(&tape, 0, "merged").unwrap();
        let mx = find_tape_member_val(&tape, merged, "x").unwrap();
        assert!(matches!(prov[mx], TapeProvenance::YamlInherited { .. }));
        prov[mx]
    };
    assert_eq!(
        s_refuse
            .resolve_provenance_for_edit(inherited_prov)
            .unwrap_err(),
        EditError::AliasUnshare
    );

    // `edit_anchors = true`: mutating anchored `base.x` unshares `copy` & `merged` cleanly.
    let mut s_anc = EditSession::parse(shared.as_bytes(), FormatId::Yaml).unwrap();
    s_anc.set_edit_anchors(true);
    s_anc
        .set(
            EditTarget::Path(&[EditStep::Key("base"), EditStep::Key("x")]),
            ValueSpec::Int(99),
        )
        .unwrap();
    // Committing with `edit_anchors: false` rejects unshared edits.
    assert_eq!(
        s_anc.commit(verify_opts()).unwrap_err(),
        EditError::AliasUnshare
    );
    let r_anc = s_anc
        .commit(EditOptions {
            edit_anchors: true,
            verify: true,
            ..Default::default()
        })
        .unwrap();
    assert!(r_anc.unshared.iter().any(|u| u.anchor == "base"));
    let (t_anc, _, _) = s_anc.project_tape().unwrap();
    let base_idx = find_tape_member_val(&t_anc, 0, "base").unwrap();
    let copy_idx = find_tape_member_val(&t_anc, 0, "copy").unwrap();
    let mrg_idx = find_tape_member_val(&t_anc, 0, "merged").unwrap();
    assert_eq!(
        t_anc.raw_bytes(t_anc.nodes()[find_tape_member_val(&t_anc, base_idx, "x").unwrap()]),
        Some(b"99".as_slice())
    );
    assert_eq!(
        t_anc.raw_bytes(t_anc.nodes()[find_tape_member_val(&t_anc, copy_idx, "x").unwrap()]),
        Some(b"1".as_slice())
    );
    assert_eq!(
        t_anc.raw_bytes(t_anc.nodes()[find_tape_member_val(&t_anc, mrg_idx, "x").unwrap()]),
        Some(b"1".as_slice())
    );

    // `edit_anchors = true`: mutating through alias (`copy.x`) and inherited `TapeNode` leaves `&base` intact.
    let mut s_alias = EditSession::parse(shared.as_bytes(), FormatId::Yaml).unwrap();
    s_alias.set_edit_anchors(true);
    s_alias
        .set(
            EditTarget::Path(&[EditStep::Key("copy"), EditStep::Key("x")]),
            ValueSpec::Int(42),
        )
        .unwrap();
    let inh2_prov = {
        let (tape, _, prov) = s_alias.project_tape().unwrap();
        let m = find_tape_member_val(&tape, 0, "merged").unwrap();
        prov[find_tape_member_val(&tape, m, "y").unwrap()]
    };
    let inh2_cid = s_alias.resolve_provenance_for_edit(inh2_prov).unwrap();
    s_alias
        .set(EditTarget::Node(inh2_cid), ValueSpec::Int(88))
        .unwrap();
    let r_al = s_alias
        .commit(EditOptions {
            edit_anchors: true,
            verify: true,
            ..Default::default()
        })
        .unwrap();
    assert!(r_al.unshared.len() >= 2);
    let (t_al, _, _) = s_alias.project_tape().unwrap();
    let b_al = find_tape_member_val(&t_al, 0, "base").unwrap();
    let c_al = find_tape_member_val(&t_al, 0, "copy").unwrap();
    let m_al = find_tape_member_val(&t_al, 0, "merged").unwrap();
    assert_eq!(
        t_al.raw_bytes(t_al.nodes()[find_tape_member_val(&t_al, b_al, "x").unwrap()]),
        Some(b"1".as_slice())
    );
    assert_eq!(
        t_al.raw_bytes(t_al.nodes()[find_tape_member_val(&t_al, c_al, "x").unwrap()]),
        Some(b"42".as_slice())
    );
    assert_eq!(
        t_al.raw_bytes(t_al.nodes()[find_tape_member_val(&t_al, m_al, "y").unwrap()]),
        Some(b"88".as_slice())
    );
}

#[test]
fn scalar_projector_lookup_and_cross_spec_edge_cases() {
    // `"\n"` and `"\n "` literal block scalar round-trips & EOF block scalar without `\n`.
    let (_, _, nl_blk) = format_yaml_string(
        "\n",
        Some(YamlScalarStyle::Literal),
        false,
        false,
        QuotingPolicy::Yaml11Safe,
        2,
        b"\n",
    );
    assert_eq!(decode_block_scalar(&nl_blk, 0).unwrap().bytes, b"\n");
    let (_, _, sp_blk) = format_yaml_string(
        "\n ",
        Some(YamlScalarStyle::Literal),
        false,
        false,
        QuotingPolicy::Yaml11Safe,
        2,
        b"\n",
    );
    assert_eq!(decode_block_scalar(&sp_blk, 0).unwrap().bytes, b"\n ");
    assert_eq!(decode_block_scalar(b"|\n  hi", 0).unwrap().bytes, b"hi");

    // Escaped trailing whitespace before unescaped newline preserved.
    assert_eq!(
        decode_double_quoted(b"\"foo\\t\n  bar\"").unwrap(),
        b"foo\t bar"
    );
    assert_eq!(
        decode_double_quoted(b"\"foo\\ \n  bar\"").unwrap(),
        b"foo  bar"
    );

    // `<<` quoted as key under Yaml12Strict too.
    assert!(needs_quoting(
        "<<",
        false,
        true,
        QuotingPolicy::Yaml12Strict
    ));

    // Flow rejections (`{,}`, `%`, `[|foo]`, `[>foo]`), escaped-nl continuation, tab indent.
    for bad in [
        b"{,}".as_slice(),
        b"{,,,}",
        b"a: %foo\n",
        b"[|foo]",
        b"[>foo]",
        b"a:\n  k: \"foo\\\nbar\"\n",
        b"a:\n\tplain\n",
    ] {
        assert_eq!(
            EditSession::parse(bad, FormatId::Yaml).unwrap_err(),
            EditError::SyntaxError,
            "expected SyntaxError for {:?}",
            String::from_utf8_lossy(bad)
        );
    }

    // `[!t "a: b"]` and `[{a: 1}: 2]` in flow sequences.
    let tagged_seq =
        parse_yaml_cst(SourceBuf::from_utf8(b"[!t \"a: b\"]\n".to_vec()).unwrap()).unwrap();
    let (ts_tape, _, _) = project_yaml_tape(&tagged_seq).unwrap();
    assert_eq!(ts_tape.nodes()[0].kind(), Some(NodeKind::Array));
    assert_eq!(ts_tape.container_len(0), Some(1));
    assert_eq!(decode_tape_str(&ts_tape, 1), "a: b");

    let complex_pair =
        parse_yaml_cst(SourceBuf::from_utf8(b"[{a: 1}: 2]\n".to_vec()).unwrap()).unwrap();
    let (cp_tape, _, _) = project_yaml_tape(&complex_pair).unwrap();
    assert_eq!(cp_tape.nodes()[0].kind(), Some(NodeKind::Array));
    assert_eq!(cp_tape.nodes()[1].kind(), Some(NodeKind::Object));

    // Huge hex literal does not quadratic-hang; overflow/high-precision float keys don't collide.
    let huge_hex = format!("h: 0x{}\n", "f".repeat(10_000));
    let hh_tree = parse_yaml_cst(SourceBuf::from_utf8(huge_hex.into_bytes()).unwrap()).unwrap();
    let (hh_tape, _, _) = project_yaml_tape(&hh_tree).unwrap();
    assert_eq!(
        hh_tape.nodes()[find_tape_member_val(&hh_tape, 0, "h").unwrap()].kind(),
        Some(NodeKind::String)
    );

    let float_keys = parse_yaml_cst(
        SourceBuf::from_utf8(
            b"1e400: a\n.inf: b\n1.00000000000000001: c\n1.00000000000000002: d\n".to_vec(),
        )
        .unwrap(),
    )
    .unwrap();
    let (fk_tape, _, _) =
        project_yaml_tape_with_policy(&float_keys, DuplicateKeyPolicy::Refuse).unwrap();
    assert_eq!(fk_tape.container_len(0), Some(4));

    // Merge respects DuplicateKeyPolicy; skipped duplicate still registers `&anchor`;
    // alias node does NOT emit `YamlAnchor` fact; EOF comment only on final doc.
    let mdup = parse_yaml_cst(
        SourceBuf::from_utf8(b"a: &a\n  x: 1\n  x: 2\nb:\n  <<: *a\n".to_vec()).unwrap(),
    )
    .unwrap();
    let (mt_last, _, _) = project_yaml_tape_with_policy(&mdup, DuplicateKeyPolicy::Last).unwrap();
    let mb = find_tape_member_val(&mt_last, 0, "b").unwrap();
    assert_eq!(
        mt_last.raw_bytes(mt_last.nodes()[find_tape_member_val(&mt_last, mb, "x").unwrap()]),
        Some(b"2".as_slice())
    );
    assert_eq!(
        project_yaml_tape_with_policy(&mdup, DuplicateKeyPolicy::Refuse).unwrap_err(),
        EditError::SyntaxError
    );

    let dup_anc =
        parse_yaml_cst(SourceBuf::from_utf8(b"k: &a 1\nk: *a\n".to_vec()).unwrap()).unwrap();
    let (da_tape, da_facts, _) = project_yaml_tape(&dup_anc).unwrap();
    let kv = find_tape_member_val(&da_tape, 0, "k").unwrap();
    assert_eq!(
        da_tape.raw_bytes(da_tape.nodes()[kv]),
        Some(b"1".as_slice())
    );
    if let Some(f) = da_facts {
        assert!(
            !f.facts_for(kv as u32)
                .iter()
                .any(|x| matches!(x.kind, FactKind::YamlAnchor(_)))
        );
    }

    let multidoc =
        parse_yaml_cst(SourceBuf::from_utf8(b"a: 1\n---\nb: 2\n# final eof\n".to_vec()).unwrap())
            .unwrap();
    let (_, f0, _) = project_yaml_document_tape(&multidoc, 0, DuplicateKeyPolicy::Last).unwrap();
    let (_, f1, _) = project_yaml_document_tape(&multidoc, 1, DuplicateKeyPolicy::Last).unwrap();
    assert!(
        f0.is_none_or(|f| !f.mask().contains(FactMask::COMMENT)),
        "doc 0 should not carry final EOF comment"
    );
    assert!(f1.is_some_and(|f| f.mask().contains(FactMask::COMMENT)));

    // First-match key lookup on `a: 1\n"a": 2\n` targets `a: 1`, NOT `"a": 2`.
    let mut s_dup = EditSession::parse(b"a: 1\n\"a\": 2\n", FormatId::Yaml).unwrap();
    s_dup
        .set(EditTarget::Path(&[EditStep::Key("a")]), ValueSpec::Int(9))
        .unwrap();
    assert_eq!(
        s_dup.commit(verify_opts()).unwrap().bytes,
        b"a: 9\n\"a\": 2\n"
    );

    // Synthetic Bool/Null project cleanly and non-string YAML keys convert to JSON with verify: true.
    #[cfg(feature = "fmt-json")]
    {
        let mut s_ns = EditSession::parse(b"1: one\ntrue: t\nflag: 0\n", FormatId::Yaml).unwrap();
        s_ns.set(
            EditTarget::Path(&[EditStep::Key("flag")]),
            ValueSpec::Bool(true),
        )
        .unwrap();
        let jres = s_ns
            .commit(EditOptions {
                target_format: Some(FormatId::Json),
                verify: true,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(jres.bytes, br#"{"1": "one", "true": "t", "flag": true}"#);
    }
}

#[test]
fn yaml_parser_and_edit_edge_cases() {
    // 1. Parser grammar rejections caught by ASan fuzzing: C0 control bytes, unseparated tags,
    // inline block containers after `:` / `---`, `ns-plain-first` indicators, undeclared named
    // tag handle on containers, and outdented continuation properties.
    for bad in [
        b"!tag\x00val\n".as_slice(),
        b"a: b: 1\n",
        b"a: - 1\n",
        b"--- a: 1\n",
        b" 0: &b\r\r!",
    ] {
        assert_eq!(
            EditSession::parse(bad, FormatId::Yaml).unwrap_err(),
            EditError::SyntaxError,
            "expected SyntaxError for {:?}",
            String::from_utf8_lossy(bad)
        );
    }
    let bad_tag_seq =
        parse_yaml_cst(SourceBuf::from_utf8(b"!i!nt\r- G".to_vec()).unwrap()).unwrap();
    assert_eq!(
        project_yaml_tape(&bad_tag_seq).unwrap_err(),
        EditError::SyntaxError
    );

    // 2. Parser grammar acceptances: flow comment after nested `}`/`]`, flow prop + newline before
    // `:`, block mapping key starting with `:`, and multiline plain scalar containing `-` line.
    for good in [
        b"{a: {b: 1} # comment\n}\n".as_slice(),
        b"\n{&apos;\n  : -0.25}\n",
        b":foo: 1\n",
        b"- b...\n -\n 0e\n",
    ] {
        let tree = parse_yaml_cst(SourceBuf::from_utf8(good.to_vec()).unwrap()).unwrap();
        assert_eq!(tree.render(), good);
        assert!(project_yaml_tape(&tree).is_ok());
    }

    // 3. `set` on `---` without trailing ws, comment-only / tab-only empty doc, EOF comment,
    // missing-colon flow/explicit entries, CR-terminated block scalar, and Core Schema tag checks.
    for (src, val) in [
        (b"---".as_slice(), ValueSpec::Float(-0.25)),
        (b"\n  \n# comment", ValueSpec::Int(1337)),
        (b"\t\t", ValueSpec::String("quoted".into())),
        (b"-\n#R", ValueSpec::String("quoted".into())),
        (b"|\r\r\r\r'\r\r\r!2\r\r\r---\n1\n", ValueSpec::Null),
    ] {
        let mut s = EditSession::parse(src, FormatId::Yaml).unwrap();
        let target = if src.starts_with(b"-") && !src.starts_with(b"---") {
            EditTarget::Path(&[EditStep::Index(0)])
        } else {
            EditTarget::Path(&[])
        };
        s.set(target, val).unwrap();
        assert!(s.commit(verify_opts()).is_ok());
    }

    // Core Schema tag incompatibility rejected instead of producing invalid YAML.
    let mut s_tag = EditSession::parse(b"a: !!null \n", FormatId::Yaml).unwrap();
    assert_eq!(
        s_tag
            .set(EditTarget::Path(&[EditStep::Key("a")]), ValueSpec::Int(42))
            .unwrap_err(),
        EditError::UnspellableValue
    );

    // 4. `HeadComment` on bare `---` inserts newline before `#`.
    let mut s_dm = EditSession::parse(b"---", FormatId::Yaml).unwrap();
    s_dm.set_fact(
        EditTarget::Path(&[]),
        FactEdit::HeadComment("line1\nline2".into()),
    )
    .unwrap();
    let dm_out = s_dm.commit(verify_opts()).unwrap().bytes;
    assert_eq!(dm_out, b"---\n# line1\n# line2\n");

    // 5. Adding a second decoration on an indented decorated block mapping preserves indent;
    // adding + deleting a decoration on `a: #30;` preserves space after `:`; undelimited
    // single-pair flow mapping `[2, : ]` rejects decoration with LayoutConflict.
    let mut s_dec2 = EditSession::parse(b"p:\n &top:\n ~ src:\n~ src:\n", FormatId::Yaml).unwrap();
    s_dec2
        .set_fact(
            EditTarget::Path(&[EditStep::Key("p")]),
            FactEdit::YamlTag("!custom".into()),
        )
        .unwrap();
    assert!(s_dec2.commit(verify_opts()).is_ok());

    let mut s_col = EditSession::parse(b"a: #30;", FormatId::Yaml).unwrap();
    s_col
        .set_fact(
            EditTarget::Path(&[EditStep::Key("a")]),
            FactEdit::YamlAnchor("anc".into()),
        )
        .unwrap();
    s_col
        .delete_fact(
            EditTarget::Path(&[EditStep::Key("a")]),
            FactSelector::YamlAnchor,
        )
        .unwrap();
    assert_eq!(s_col.commit(verify_opts()).unwrap().bytes, b"a: #30;");

    let mut s_sp = EditSession::parse(b"[2, : ]\n", FormatId::Yaml).unwrap();
    assert_eq!(
        s_sp.set_fact(
            EditTarget::Path(&[EditStep::Index(1)]),
            FactEdit::YamlTag("!!str".into()),
        )
        .unwrap_err(),
        EditError::LayoutConflict
    );

    // 6. `rename` on block-scalar explicit key preserves newline before `---`; `reorder` guards
    // literal U+FEFF token from landing at byte 0 as a stream BOM.
    let mut s_ren = EditSession::parse(b"? |\n---\n", FormatId::Yaml).unwrap();
    s_ren
        .rename(EditTarget::Path(&[EditStep::Key("")]), "null")
        .unwrap();
    assert!(s_ren.commit(verify_opts()).is_ok());

    let bom_key = "a: 1\n\u{feff}  k: 2\n";
    let mut s_bom = EditSession::parse(bom_key.as_bytes(), FormatId::Yaml).unwrap();
    s_bom.reorder(EditTarget::Path(&[]), &[1, 0]).unwrap();
    assert!(s_bom.commit(verify_opts()).is_ok());

    // 7. `flow_to_block`: preserves EOF clip block scalar without adding newline, shifts decorated
    // multiline scalars (`&anc\nval`) and `-` continuation lines, and rejects decorated map + key.
    let mut s_bs = EditSession::parse(b"a: >\n \n  ,", FormatId::Yaml).unwrap();
    s_bs.flow_to_block(EditTarget::Path(&[]), 2, false).unwrap();
    assert_eq!(s_bs.commit(verify_opts()).unwrap().bytes, b"a: >\n \n  ,");

    let mut s_f2b = EditSession::parse(b"[b...\n-\n0e, &a\nval]\n", FormatId::Yaml).unwrap();
    s_f2b
        .flow_to_block(EditTarget::Path(&[]), 2, false)
        .unwrap();
    assert!(s_f2b.commit(verify_opts()).is_ok());

    let mut s_amb = EditSession::parse(b"!!int\n{&a 1: 2}\n", FormatId::Yaml).unwrap();
    assert_eq!(
        s_amb
            .flow_to_block(EditTarget::Path(&[]), 2, false)
            .unwrap_err(),
        EditError::LayoutConflict
    );

    // 8. `move_node` with leading blank lines into a compact sequence slot preserves indent shift.
    let mut s_mv =
        EditSession::parse(b" - -- 5\n\n\n - -  - - 5\n\n\n - -  - - ", FormatId::Yaml).unwrap();
    s_mv.move_node(
        EditTarget::Path(&[EditStep::Index(2)]),
        EditTarget::Path(&[EditStep::Index(1), EditStep::Index(0), EditStep::Index(0)]),
        Position::First,
    )
    .unwrap();
    assert!(s_mv.commit(verify_opts()).is_ok());
}

#[test]
fn yaml_explicit_heap_stack_deep_nesting_no_stack_overflow() {
    // Default depth cap (128) cleanly rejects 135-deep flow and block nesting without stack overflow.
    let mut deep_flow_135 = String::new();
    for _ in 0..135 {
        deep_flow_135.push('[');
    }
    deep_flow_135.push('1');
    for _ in 0..135 {
        deep_flow_135.push(']');
    }
    assert_eq!(
        parse_yaml_cst(SourceBuf::from_utf8(deep_flow_135.into_bytes()).unwrap()).unwrap_err(),
        EditError::Limit(CstLimitError::NodeLimitExceeded)
    );

    // Explicit heap stacks in both YamlParser and YamlProjector handle 400-deep nesting cleanly
    // without overflowing debug or 1 MiB Wasm native stacks.
    let depth = 400;
    let mut deep_flow = String::with_capacity(depth * 2 + 1);
    for _ in 0..depth {
        deep_flow.push('[');
    }
    deep_flow.push('7');
    for _ in 0..depth {
        deep_flow.push(']');
    }
    let flow_bytes = deep_flow.into_bytes();
    let tree = parse_yaml_cst_with_depth(SourceBuf::from_utf8(flow_bytes.clone()).unwrap(), 500)
        .expect("400-deep flow YAML parses on heap stack");
    assert_eq!(tree.render(), flow_bytes);
    let limits = YamlProjectionLimits {
        max_depth: 500,
        ..YamlProjectionLimits::default()
    };
    let (tape, _, prov) =
        project_yaml_document_tape_with_limits(&tree, 0, DuplicateKeyPolicy::Last, limits)
            .expect("400-deep flow YAML projects on heap stack");
    assert_eq!(tape.nodes().len(), depth + 1);
    assert_eq!(prov.len(), depth + 1);
    assert_eq!(tape.raw_bytes(tape.nodes()[depth]), Some(b"7".as_slice()));

    // 400-deep block mapping also parses and projects iteratively without native recursion.
    let mut deep_block = String::new();
    for i in 0..depth {
        for _ in 0..i {
            deep_block.push(' ');
        }
        deep_block.push_str("a:\n");
    }
    for _ in 0..depth {
        deep_block.push(' ');
    }
    deep_block.push_str("42\n");
    let block_bytes = deep_block.into_bytes();
    let btree = parse_yaml_cst_with_depth(SourceBuf::from_utf8(block_bytes.clone()).unwrap(), 500)
        .expect("400-deep block YAML parses on heap stack");
    assert_eq!(btree.render(), block_bytes);
    let (btape, _, bprov) =
        project_yaml_document_tape_with_limits(&btree, 0, DuplicateKeyPolicy::Last, limits)
            .expect("400-deep block YAML projects on heap stack");
    assert_eq!(btape.nodes().len(), depth * 2 + 1);
    assert_eq!(bprov.len(), depth * 2 + 1);
    assert_eq!(
        btape.raw_bytes(btape.nodes()[depth * 2]),
        Some(b"42".as_slice())
    );
}

#[test]
fn yaml_same_mapping_anchor_merge_and_shadowing() {
    // Same-mapping anchor defined before `<<: *alias` resolves cleanly in document order.
    let same_map = b"base: &b {x: 1, y: 2}\n<<: *b\ny: 20\n";
    let tree = parse_yaml_cst(SourceBuf::from_utf8(same_map.to_vec()).unwrap()).unwrap();
    let (tape, _, _) = project_yaml_tape(&tree).unwrap();
    assert_eq!(tape.container_len(0), Some(3));
    let x_idx = find_tape_member_val(&tape, 0, "x").unwrap();
    let y_idx = find_tape_member_val(&tape, 0, "y").unwrap();
    assert_eq!(tape.raw_bytes(tape.nodes()[x_idx]), Some(b"1".as_slice()));
    assert_eq!(tape.raw_bytes(tape.nodes()[y_idx]), Some(b"20".as_slice()));

    // Same-mapping anchor shadowing an outer anchor must resolve the inner anchor, not outer.
    let shadowed = b"outer: &b {x: 999}\nmap:\n  inner: &b {x: 1}\n  <<: *b\n";
    let stree = parse_yaml_cst(SourceBuf::from_utf8(shadowed.to_vec()).unwrap()).unwrap();
    let (stape, _, _) = project_yaml_tape(&stree).unwrap();
    let map_idx = find_tape_member_val(&stape, 0, "map").unwrap();
    let sx_idx = find_tape_member_val(&stape, map_idx, "x").unwrap();
    assert_eq!(
        stape.raw_bytes(stape.nodes()[sx_idx]),
        Some(b"1".as_slice())
    );

    // Merge placed before a shadowing anchor still sees the outer anchor in document order,
    // and multiple `<<` keys deduplicate merged keys across merges.
    let multi = b"outer: &b {x: 999, z: 3}\nmap:\n  <<: *b\n  inner: &b {x: 1, w: 4}\n  <<: *b\n";
    let mtree = parse_yaml_cst(SourceBuf::from_utf8(multi.to_vec()).unwrap()).unwrap();
    let (mtape, _, _) = project_yaml_tape(&mtree).unwrap();
    let mmap = find_tape_member_val(&mtape, 0, "map").unwrap();
    assert_eq!(
        mtape.raw_bytes(mtape.nodes()[find_tape_member_val(&mtape, mmap, "x").unwrap()]),
        Some(b"999".as_slice())
    );
    assert_eq!(
        mtape.raw_bytes(mtape.nodes()[find_tape_member_val(&mtape, mmap, "z").unwrap()]),
        Some(b"3".as_slice())
    );
    assert_eq!(
        mtape.raw_bytes(mtape.nodes()[find_tape_member_val(&mtape, mmap, "w").unwrap()]),
        Some(b"4".as_slice())
    );

    // DuplicateKeyPolicy::Refuse still rejects duplicate direct keys in merged mappings.
    let dup_refuse = b"base: &b {x: 1}\n<<: *b\nk: 1\nk: 2\n";
    let dtree = parse_yaml_cst(SourceBuf::from_utf8(dup_refuse.to_vec()).unwrap()).unwrap();
    assert_eq!(
        project_yaml_document_tape(&dtree, 0, DuplicateKeyPolicy::Refuse).unwrap_err(),
        EditError::SyntaxError
    );
}

#[test]
fn yaml_exact_max_depth_consistency_between_parser_and_projector() {
    // Helper generating `n` nested flow sequences around a leaf scalar.
    let make_flow_seq = |n: usize| -> Vec<u8> {
        let mut s = String::with_capacity(n * 2 + 1);
        for _ in 0..n {
            s.push('[');
        }
        s.push('1');
        for _ in 0..n {
            s.push(']');
        }
        s.into_bytes()
    };

    // Exact default max_depth (128) containers parse AND project cleanly; 129 fails both.
    let ok_128 = make_flow_seq(128);
    let tree_128 = parse_yaml_cst(SourceBuf::from_utf8(ok_128).unwrap())
        .expect("128 nested containers must parse at default max_depth=128");
    let (tape_128, _, _) = project_yaml_tape(&tree_128)
        .expect("128 nested containers must project at default max_depth=128");
    assert_eq!(tape_128.nodes().len(), 129);

    let fail_129 = make_flow_seq(129);
    assert_eq!(
        parse_yaml_cst(SourceBuf::from_utf8(fail_129.clone()).unwrap()).unwrap_err(),
        EditError::Limit(CstLimitError::NodeLimitExceeded)
    );
    let tree_129 = parse_yaml_cst_with_depth(SourceBuf::from_utf8(fail_129).unwrap(), 130).unwrap();
    assert_eq!(
        project_yaml_tape(&tree_129).unwrap_err(),
        EditError::Limit(CstLimitError::NodeLimitExceeded)
    );

    // Explicit `max_depth = 4` across flow map, block map, and flow-sequence single-pair implicit
    // mappings (`[a: [b: 1]]` has 4 containers: seq -> implicit map -> seq -> implicit map).
    let limits_4 = YamlProjectionLimits {
        max_depth: 4,
        ..YamlProjectionLimits::default()
    };
    for ok_src in [
        b"{a: {b: {c: {d: 1}}}}".as_slice(),
        b"a:\n  b:\n    c:\n      d: 1\n",
        b"[a: [b: 1]]",
    ] {
        let tree = parse_yaml_cst_with_depth(SourceBuf::from_utf8(ok_src.to_vec()).unwrap(), 4)
            .expect("exact max_depth=4 document must parse");
        project_yaml_document_tape_with_limits(&tree, 0, DuplicateKeyPolicy::Last, limits_4)
            .expect("exact max_depth=4 document must project");
    }

    for over_src in [
        b"{a: {b: {c: {d: {e: 1}}}}}".as_slice(),
        b"a:\n  b:\n    c:\n      d:\n        e: 1\n",
        b"[a: [b: [1]]]",
        b"[a: [b: [c: 1]]]",
    ] {
        assert_eq!(
            parse_yaml_cst_with_depth(SourceBuf::from_utf8(over_src.to_vec()).unwrap(), 4)
                .unwrap_err(),
            EditError::Limit(CstLimitError::NodeLimitExceeded),
            "depth > 4 must fail parser for {:?}",
            String::from_utf8_lossy(over_src)
        );
        let parsed_loose =
            parse_yaml_cst_with_depth(SourceBuf::from_utf8(over_src.to_vec()).unwrap(), 16)
                .unwrap();
        assert_eq!(
            project_yaml_document_tape_with_limits(
                &parsed_loose,
                0,
                DuplicateKeyPolicy::Last,
                limits_4
            )
            .unwrap_err(),
            EditError::Limit(CstLimitError::NodeLimitExceeded),
            "depth > 4 must fail projector for {:?}",
            String::from_utf8_lossy(over_src)
        );
    }
}

#[test]
fn yaml_apply_batch_preserves_comments_and_rolls_back_atomically() {
    use stury::ops::edit::{
        BatchEditOp, EditOptions, EditSession, EditStep, InsertSpec, Position, ValueSpec,
    };

    let raw = b"# top comment\nservice:\n  # keep host\n  host: localhost\n  port: 8080\nitems:\n  - zero\n  - one\n  - two\n  - three\n";
    let mut sess = EditSession::parse(raw, FormatId::Yaml).unwrap();

    // Rollback on failure leaves tree clean.
    assert_eq!(
        sess.apply_batch(&[
            BatchEditOp::Set {
                path: &[EditStep::Key("service"), EditStep::Key("port")],
                value: ValueSpec::Int(9090),
            },
            BatchEditOp::Set {
                path: &[EditStep::Key("missing")],
                value: ValueSpec::Int(1),
            },
        ]),
        Err(EditError::NotFound)
    );
    assert!(sess.tree().is_clean());

    sess.apply_batch(&[
        BatchEditOp::Set {
            path: &[EditStep::Key("service"), EditStep::Key("port")],
            value: ValueSpec::Int(9000),
        },
        BatchEditOp::Insert {
            container: &[EditStep::Key("service")],
            pos: Position::Last,
            spec: InsertSpec::Member {
                key: "tls".into(),
                value: ValueSpec::Bool(true),
            },
        },
        BatchEditOp::Delete {
            path: &[EditStep::Key("items"), EditStep::Index(1)],
        },
        BatchEditOp::Delete {
            path: &[EditStep::Key("items"), EditStep::Index(3)],
        },
    ])
    .unwrap();
    let res = sess
        .commit(EditOptions {
            verify: true,
            ..Default::default()
        })
        .unwrap();
    let out = core::str::from_utf8(&res.bytes).unwrap();
    assert!(out.contains("# top comment"), "{out}");
    assert!(out.contains("# keep host"), "{out}");
    assert!(out.contains("host: localhost"), "{out}");
    assert!(out.contains("port: 9000"), "{out}");
    assert!(out.contains("tls: true"), "{out}");
    assert!(out.contains("- zero") && out.contains("- two"), "{out}");
    assert!(!out.contains("- one") && !out.contains("- three"), "{out}");
    let keep_host_end = raw.windows(11).position(|w| w == b"# keep host").unwrap() + 11;
    assert!(res.edits.iter().all(|e| e.start >= keep_host_end));
}

fn verify_opts_unshare() -> EditOptions {
    EditOptions {
        verify: true,
        edit_anchors: true,
        ..Default::default()
    }
}

#[test]
fn yaml_block_scalar_comments_merge_anchors_and_compact_seq() {
    // 1. Block-scalar replace_raw & alias unshare with inline `# comment`.
    let mut s = EditSession::parse(b"a: 1 # keep\nb: 2\n", FormatId::Yaml).unwrap();
    s.replace_raw(EditTarget::Path(&[EditStep::Key("a")]), "|\n  hello\n")
        .unwrap();
    let out = s.commit(verify_opts()).unwrap();
    let txt = core::str::from_utf8(&out.bytes).unwrap();
    assert!(txt.contains("# keep"), "{txt}");
    assert!(txt.contains("\nb: 2\n"), "{txt}");

    let mut s2 =
        EditSession::parse(b"a: &s |\n  hello\nb: *s # keep\nc: 2\n", FormatId::Yaml).unwrap();
    s2.set_edit_anchors(true);
    s2.set(
        EditTarget::Path(&[EditStep::Key("a")]),
        ValueSpec::String("x".into()),
    )
    .unwrap();
    let out2 = s2.commit(verify_opts_unshare()).unwrap();
    let txt2 = core::str::from_utf8(&out2.bytes).unwrap();
    assert!(txt2.contains("# keep"), "{txt2}");
    assert!(txt2.contains("\nc: 2\n"), "{txt2}");

    // 2. materialize_inherited_entry: anchored block container + flow entries merged into block.
    let mut m1 = EditSession::parse(
        b"base: &b\n  a: &v\n    k: 1\nderived:\n  <<: *b\n",
        FormatId::Yaml,
    )
    .unwrap();
    m1.set_edit_anchors(true);
    m1.set(
        EditTarget::Path(&[
            EditStep::Key("derived"),
            EditStep::Key("a"),
            EditStep::Key("k"),
        ]),
        ValueSpec::Int(9),
    )
    .unwrap();
    let mo1 = m1.commit(verify_opts_unshare()).unwrap();
    let mt1 = core::str::from_utf8(&mo1.bytes).unwrap();
    assert!(mt1.contains("k: 9"), "{mt1}");

    let mut m2 = EditSession::parse(
        b"base: &b {a: &v 1, \"c\":2, d}\nderived:\n  <<: *b\n",
        FormatId::Yaml,
    )
    .unwrap();
    m2.set_edit_anchors(true);
    m2.set(
        EditTarget::Path(&[EditStep::Key("derived"), EditStep::Key("a")]),
        ValueSpec::Int(10),
    )
    .unwrap();
    m2.set(
        EditTarget::Path(&[EditStep::Key("derived"), EditStep::Key("c")]),
        ValueSpec::Int(20),
    )
    .unwrap();
    m2.set(
        EditTarget::Path(&[EditStep::Key("derived"), EditStep::Key("d")]),
        ValueSpec::Int(30),
    )
    .unwrap();
    let mo2 = m2.commit(verify_opts_unshare()).unwrap();
    let mt2 = core::str::from_utf8(&mo2.bytes).unwrap();
    assert_eq!(mt2.matches("&v").count(), 1, "anchor duplicated: {mt2}");

    // 3. delete & rename on merge-inherited key expand & remove `<<: *b`.
    let mut md = EditSession::parse(
        b"base: &b\n  k: 1\n  m: 2\nderived:\n  <<: *b\n  x: 3\n",
        FormatId::Yaml,
    )
    .unwrap();
    md.set_edit_anchors(true);
    md.delete(EditTarget::Path(&[
        EditStep::Key("derived"),
        EditStep::Key("k"),
    ]))
    .unwrap();
    let mdo = md.commit(verify_opts_unshare()).unwrap();
    let mdo_tree = parse_yaml_cst(SourceBuf::from_utf8(mdo.bytes).unwrap()).unwrap();
    let (tape, _, _) = project_yaml_tape(&mdo_tree).unwrap();
    let d_idx = find_tape_member_val(&tape, 0, "derived").unwrap();
    assert!(find_tape_member_val(&tape, d_idx, "k").is_none());
    assert!(find_tape_member_val(&tape, d_idx, "m").is_some());

    let mut mr = EditSession::parse(
        b"base: &b\n  k: 1\nderived:\n  <<: *b\n  x: 2\n",
        FormatId::Yaml,
    )
    .unwrap();
    mr.set_edit_anchors(true);
    mr.rename(
        EditTarget::Path(&[EditStep::Key("derived"), EditStep::Key("k")]),
        "k2",
    )
    .unwrap();
    let mro = mr.commit(verify_opts_unshare()).unwrap();
    let mro_tree = parse_yaml_cst(SourceBuf::from_utf8(mro.bytes).unwrap()).unwrap();
    let (rtape, _, _) = project_yaml_tape(&mro_tree).unwrap();
    let rd = find_tape_member_val(&rtape, 0, "derived").unwrap();
    assert!(find_tape_member_val(&rtape, rd, "k").is_none());
    assert!(find_tape_member_val(&rtape, rd, "k2").is_some());

    // 4. Key anchor safety on delete/rename & anchor order inversion on reorder.
    let mut ka = EditSession::parse(b"&k key: 1\nb: *k\n", FormatId::Yaml).unwrap();
    assert_eq!(
        ka.delete(EditTarget::Path(&[EditStep::Key("key")])),
        Err(EditError::AliasUnshare)
    );
    assert_eq!(
        ka.rename(EditTarget::Path(&[EditStep::Key("key")]), "k2"),
        Err(EditError::AliasUnshare)
    );
    ka.set_edit_anchors(true);
    ka.delete(EditTarget::Path(&[EditStep::Key("key")]))
        .unwrap();
    let kao = ka.commit(verify_opts_unshare()).unwrap();
    assert_eq!(core::str::from_utf8(&kao.bytes).unwrap(), "b: key\n");

    let mut ro = EditSession::parse(b"a: &anc 1\nb: *anc\n", FormatId::Yaml).unwrap();
    assert_eq!(
        ro.reorder(EditTarget::Path(&[]), &[1, 0]),
        Err(EditError::AliasUnshare)
    );

    // 5. Compact sequence-item mapping indentation after HeadComment / delete of commented key.
    let mut cs = EditSession::parse(b"- a: 1\n  b: 2\n  c: 3\n", FormatId::Yaml).unwrap();
    cs.set_fact(
        EditTarget::Path(&[EditStep::Index(0), EditStep::Key("a")]),
        FactEdit::HeadComment("note".into()),
    )
    .unwrap();
    cs.insert(
        EditTarget::Path(&[EditStep::Index(0)]),
        Position::First,
        InsertSpec::Member {
            key: "z".into(),
            value: ValueSpec::Int(0),
        },
    )
    .unwrap();
    let cso = cs.commit(verify_opts()).unwrap();
    let cstxt = core::str::from_utf8(&cso.bytes).unwrap();
    assert_eq!(cstxt, "- # note\n  z: 0\n  a: 1\n  b: 2\n  c: 3\n");

    let mut cs2 =
        EditSession::parse(b"- a: 1\n  # note\n  b: 2\n  c: 3\n", FormatId::Yaml).unwrap();
    cs2.delete(EditTarget::Path(&[EditStep::Index(0), EditStep::Key("a")]))
        .unwrap();
    cs2.insert(
        EditTarget::Path(&[EditStep::Index(0)]),
        Position::First,
        InsertSpec::Member {
            key: "z".into(),
            value: ValueSpec::Int(0),
        },
    )
    .unwrap();
    let cso2 = cs2.commit(verify_opts()).unwrap();
    assert_eq!(
        core::str::from_utf8(&cso2.bytes).unwrap(),
        "- # note\n  z: 0\n  b: 2\n  c: 3\n"
    );
}

#[test]
fn yaml_rollback_explicit_indent_projection_flow_and_merge_insert() {
    // 1. EditSession single-op failure rolls back YAML alias unshare mutations.
    let src = b"a: &anc\n  only: 1\nb: *anc\n";
    let mut s = EditSession::parse(src, FormatId::Yaml).unwrap();
    s.set_edit_anchors(true);
    assert_eq!(
        s.delete(EditTarget::Path(&[
            EditStep::Key("a"),
            EditStep::Key("only")
        ])),
        Err(EditError::LayoutConflict)
    );
    let res = s.commit(verify_opts()).unwrap();
    assert_eq!(res.bytes, src);
    assert!(res.unshared.is_empty());

    // 2. replace_raw explicit block-scalar indent (`|1`, `>1`) preserves exact leading spaces.
    let mut bi = EditSession::parse(b"a: old\n", FormatId::Yaml).unwrap();
    bi.replace_raw(EditTarget::Path(&[EditStep::Key("a")]), "|1\n hello\n")
        .unwrap();
    let bio = bi.commit(verify_opts()).unwrap();
    let bio_tree = parse_yaml_cst(SourceBuf::from_utf8(bio.bytes).unwrap()).unwrap();
    let (btape, _, _) = project_yaml_tape(&bio_tree).unwrap();
    let a_idx = find_tape_member_val(&btape, 0, "a").unwrap();
    assert_eq!(decode_tape_str(&btape, a_idx), "hello\n");

    // 3. Projection: same-mapping alias keys, `<<: *seq_of_maps`, nested alias provenance.
    for doc in [
        b"a: &k foo\n*k : 1\n".as_slice(),
        b"&k a: 1\n*k : 2\n".as_slice(),
    ] {
        let t = parse_yaml_cst(SourceBuf::from_utf8(doc.to_vec()).unwrap()).unwrap();
        let (tape, _, _) = project_yaml_tape(&t).unwrap();
        assert!(tape.container_len(0).unwrap() >= 1);
    }

    let seq_merge = b"bases: &bases\n  - x: 1\n  - y: 2\nderived:\n  <<: *bases\n";
    let smt = parse_yaml_cst(SourceBuf::from_utf8(seq_merge.to_vec()).unwrap()).unwrap();
    let (sm_tape, _, _) = project_yaml_tape(&smt).unwrap();
    let drv = find_tape_member_val(&sm_tape, 0, "derived").unwrap();
    assert!(find_tape_member_val(&sm_tape, drv, "x").is_some());
    assert!(find_tape_member_val(&sm_tape, drv, "y").is_some());

    let nested_prov = b"v: &v 1\nbase: &b\n  k: *v\nderived:\n  <<: *b\n";
    let mut np_sess = EditSession::parse(nested_prov, FormatId::Yaml).unwrap();
    np_sess.set_edit_anchors(true);
    let prov = {
        let (tape, _, provs) = np_sess.project_tape().unwrap();
        let drv = find_tape_member_val(&tape, 0, "derived").unwrap();
        let kv = find_tape_member_val(&tape, drv, "k").unwrap();
        provs[kv]
    };
    assert!(matches!(prov, TapeProvenance::YamlInherited { .. }));
    let cid = np_sess.resolve_provenance_for_edit(prov).unwrap();
    np_sess
        .set(EditTarget::Node(cid), ValueSpec::Int(99))
        .unwrap();
    let np_out = np_sess.commit(verify_opts_unshare()).unwrap();
    let np_txt = core::str::from_utf8(&np_out.bytes).unwrap();
    assert!(
        np_txt.contains("base: &b\n  k: *v\n"),
        "mutated base instead of derived: {np_txt}"
    );

    // 4. block_to_flow `{*k : 1}` spacing & tagged empty scalar `!!str`.
    let mut bf1 = EditSession::parse(b"k: &k foo\nm:\n  *k : 1\n", FormatId::Yaml).unwrap();
    bf1.block_to_flow(EditTarget::Path(&[EditStep::Key("m")]))
        .unwrap();
    let bf1_out = bf1.commit(verify_opts()).unwrap();
    assert!(
        core::str::from_utf8(&bf1_out.bytes)
            .unwrap()
            .contains("{*k : 1}")
    );

    let mut bf2 = EditSession::parse(b"m:\n  x: !!str\n  y: 1\n", FormatId::Yaml).unwrap();
    bf2.block_to_flow(EditTarget::Path(&[EditStep::Key("m")]))
        .unwrap();
    let bf2_out = bf2.commit(verify_opts()).unwrap();
    let bf2_tree = parse_yaml_cst(SourceBuf::from_utf8(bf2_out.bytes).unwrap()).unwrap();
    let (bf2_tape, _, _) = project_yaml_tape(&bf2_tree).unwrap();
    let m_idx = find_tape_member_val(&bf2_tape, 0, "m").unwrap();
    let x_idx = find_tape_member_val(&bf2_tape, m_idx, "x").unwrap();
    assert_eq!(decode_tape_str(&bf2_tape, x_idx), "");

    // 5. Inserting `<<: *b` merge key sets `node_flags::MERGED_MAP`.
    let mut mi =
        EditSession::parse(b"base: &b\n  x: 1\nderived:\n  y: 2\n", FormatId::Yaml).unwrap();
    mi.set_edit_anchors(true);
    mi.insert(
        EditTarget::Path(&[EditStep::Key("derived")]),
        Position::Last,
        InsertSpec::Raw("<<: *b".into()),
    )
    .unwrap();
    mi.set(
        EditTarget::Path(&[EditStep::Key("derived"), EditStep::Key("x")]),
        ValueSpec::Int(99),
    )
    .unwrap();
    let mi_out = mi.commit(verify_opts_unshare()).unwrap();
    let mi_txt = core::str::from_utf8(&mi_out.bytes).unwrap();
    assert!(mi_txt.contains("x: 99"), "{mi_txt}");
}

#[cfg(feature = "__columnar")]
#[test]
fn yaml_non_finite_float_and_null_keys_match_across_scalar_jq_and_sq() {
    use stury::model::columnar::ScalarValue;

    let yaml = ".nan: 1\n.inf: 2\n-.inf: 3\nnull: 4\n";
    let tree = parse_yaml_cst(SourceBuf::from_utf8(yaml.as_bytes().to_vec()).unwrap()).unwrap();
    let (tape, _, _) = project_yaml_tape(&tree).unwrap();
    let expected_json = r#"{"NaN":1,"Infinity":2,"-Infinity":3,"null":4}"#;

    // 1. `TreeTape::to_scalar` preserves non-finite float and null keys without collapsing to `""`.
    assert_eq!(
        tape.to_scalar(0),
        ScalarValue::Struct(vec![
            ("NaN".into(), ScalarValue::Int64(1)),
            ("Infinity".into(), ScalarValue::Int64(2)),
            ("-Infinity".into(), ScalarValue::Int64(3)),
            ("null".into(), ScalarValue::Int64(4)),
        ])
    );

    // Also verify `~`, bool, int, and finite float keys in `TreeTape::to_scalar`.
    let extra_yaml = "~: 10\ntrue: 11\nfalse: 12\n42: 13\n1.5: 14\n";
    let extra_tree =
        parse_yaml_cst(SourceBuf::from_utf8(extra_yaml.as_bytes().to_vec()).unwrap()).unwrap();
    let (extra_tape, _, _) = project_yaml_tape(&extra_tree).unwrap();
    assert_eq!(
        extra_tape.to_scalar(0),
        ScalarValue::Struct(vec![
            ("null".into(), ScalarValue::Int64(10)),
            ("true".into(), ScalarValue::Int64(11)),
            ("false".into(), ScalarValue::Int64(12)),
            ("42".into(), ScalarValue::Int64(13)),
            ("1.5".into(), ScalarValue::Int64(14)),
        ])
    );

    // 2. Canonical `JsonWriter` (`write_tape_json`) baseline.
    #[cfg(feature = "fmt-json")]
    {
        use stury::formats::json::write::JsonWriter;
        use stury::host::{ByteWrite, IoError};
        use stury::model::write::{FormatWriter, WriteOptions};

        struct VecWriter(Vec<u8>);
        impl ByteWrite for VecWriter {
            fn write(&mut self, buf: &[u8]) -> Result<usize, IoError> {
                self.0.extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> Result<(), IoError> {
                Ok(())
            }
        }

        let mut writer = JsonWriter::new(
            FormatId::Json,
            WriteOptions {
                compact: true,
                ..WriteOptions::default()
            },
        )
        .unwrap();
        let mut out = VecWriter(Vec::new());
        writer.write_tree(&tape, None, &mut out).unwrap();
        assert_eq!(
            core::str::from_utf8(&out.0).unwrap().trim_end_matches('\n'),
            expected_json
        );
    }

    // 3. `jq` VM over attached YAML `TreeTape` agrees 100% with `write_tape_json`.
    #[cfg(all(feature = "lang-jq", feature = "engine-vec"))]
    {
        use stury::engine::vm::{
            JqRunConfig, JqRuntimeHooks, ValueHandle, VmStore, eval_jq_program, handle_to_json,
        };
        use stury::lang::jq::compile_jq;

        let eval_jq = |filter: &str| -> String {
            let compiled = compile_jq(filter).unwrap();
            let mut store = VmStore::new(tape.src());
            let tid = store.attach_tape(&tape);
            let mut hooks = JqRuntimeHooks::default();
            let out = eval_jq_program(
                &compiled.program,
                ValueHandle::from_tree_node(tid, 0),
                &mut store,
                JqRunConfig::default(),
                &mut hooks,
            );
            assert!(out.error.is_none(), "jq `{filter}` failed: {:?}", out.error);
            assert_eq!(out.outputs.len(), 1);
            handle_to_json(out.outputs[0], &store)
        };

        assert_eq!(eval_jq("."), expected_json);
        assert_eq!(eval_jq(".NaN"), "1");
        assert_eq!(eval_jq(".Infinity"), "2");
        assert_eq!(eval_jq(r#"."-Infinity""#), "3");
        assert_eq!(eval_jq(".null"), "4");
        assert_eq!(eval_jq(".\"\""), "null");
        assert_eq!(eval_jq("keys"), r#"["-Infinity","Infinity","NaN","null"]"#);
        assert_eq!(eval_jq(". + {}"), expected_json);
        assert_eq!(
            eval_jq(".[] += 10"),
            r#"{"NaN":11,"Infinity":12,"-Infinity":13,"null":14}"#
        );
        assert_eq!(
            eval_jq("to_entries"),
            r#"[{"key":"NaN","value":1},{"key":"Infinity","value":2},{"key":"-Infinity","value":3},{"key":"null","value":4}]"#
        );
    }

    // 4. `sq` over YAML document agrees 100% with `write_tape_json`.
    #[cfg(all(feature = "lang-sq", feature = "ops-query"))]
    {
        use stury::ops::query::{QueryEngine, SqRunOptions};

        let eng = QueryEngine::new();
        let eval_sq = |src: &str| -> Vec<ScalarValue> {
            eng.query_sq_doc(
                src,
                yaml.as_bytes(),
                FormatId::Yaml,
                &SqRunOptions::default(),
            )
            .unwrap_or_else(|e| panic!("sq `{src}` failed: {e}"))
            .values
        };

        assert_eq!(
            eval_sq("input"),
            vec![ScalarValue::Struct(vec![
                ("NaN".into(), ScalarValue::Int64(1)),
                ("Infinity".into(), ScalarValue::Int64(2)),
                ("-Infinity".into(), ScalarValue::Int64(3)),
                ("null".into(), ScalarValue::Int64(4)),
            ])]
        );
        assert_eq!(eval_sq("input.NaN"), vec![ScalarValue::Int64(1)]);
        assert_eq!(eval_sq("input.Infinity"), vec![ScalarValue::Int64(2)]);
        assert_eq!(
            eval_sq(r#"input["-Infinity"]"#),
            vec![ScalarValue::Int64(3)]
        );
        assert_eq!(eval_sq(r#"input["null"]"#), vec![ScalarValue::Int64(4)]);
        assert!(eval_sq(r#"input[""]"#).is_empty());
        assert_eq!(
            eval_sq(r#"present(input[""])"#),
            vec![ScalarValue::Bool(false)]
        );
        assert_eq!(eval_sq("present(input.NaN)"), vec![ScalarValue::Bool(true)]);
    }
}
