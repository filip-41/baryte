//! JSON / JSONC / JSON5 lossless CST conformance and byte-preserving editing suite.

#![cfg(all(feature = "cst", feature = "fmt-json"))]

use stury::formats::json;
use stury::formats::json::cst::{JsonDialect, parse_json_cst, project_json_tape};
use stury::model::cst::{
    ChildId, CommentPolicy, FormatId, RefusalGroup, ScalarEdit, SourceBuf, SourceEncoding,
    apply_edits,
};
use stury::model::facts::FactMask;
use stury::model::{NodeKind, node_flags as tape_flags};
use stury::ops::edit::path::is_node_reachable_from_root;
use stury::ops::edit::verify::{tapes_semantically_equal, verify_commit};
use stury::ops::edit::{
    CommitResult, EditError, EditOptions, EditSession, EditStep, EditTarget, FactEdit,
    FactSelector, InsertSpec, Position, ValueSpec,
};

fn verify_opts() -> EditOptions {
    EditOptions {
        verify: true,
        ..Default::default()
    }
}

#[test]
fn cst_roundtrip_noop_and_minimal_edit() {
    let inputs: &[(&[u8], FormatId)] = &[
        (
            br#"{"a": 1, "b": "hello\u00e9", "c": [true, false, null, 1e2]}"#,
            FormatId::Json,
        ),
        (
            b"// file header\n{\n  // lead a\n  \"a\": 1, // trail a\n  \"b\":   2,\n  /* block */\n  \"c\": [ 10,  20 ],\n  // footer\n}\n// post-root\n",
            FormatId::Jsonc,
        ),
        (
            b"{\n  a: 'single',\n  b: 0xDEAD,\n  c: +.5,\n  d: 5.,\n  e: Infinity,\n  f: NaN,\n}\n",
            FormatId::Json5,
        ),
    ];

    for &(raw, fmt) in inputs {
        let mut session = EditSession::parse(raw, fmt).expect("parse");
        // Lossless round-trip and clean fast path on no-op commit.
        assert!(session.tree().is_clean());
        let res = session.commit(verify_opts()).expect("noop commit");
        assert_eq!(res.bytes, raw);
        assert!(res.edits.is_empty());
        assert!(res.dropped.is_empty());
    }

    // Targeted edit touches only the targeted bytes and passes post-commit verification.
    let src = b"// lead\n{\"b\":1, \"a\":\"\\u00e9\\/\", \"n\":1e2}\n";
    let mut s = EditSession::parse(src, FormatId::Jsonc).unwrap();
    s.set(EditTarget::Path(&[EditStep::Key("b")]), ValueSpec::Int(2))
        .unwrap();
    let res = s.commit(verify_opts()).unwrap();
    assert_eq!(
        res.bytes,
        b"// lead\n{\"b\":2, \"a\":\"\\u00e9\\/\", \"n\":1e2}\n"
    );
    assert_eq!(res.edits.len(), 1);
    assert_eq!(apply_edits(src, &res.edits), res.bytes);
    assert_eq!(&src[res.edits[0].start..res.edits[0].end], b"1");
    assert_eq!(res.edits[0].replacement, b"2");
}

#[test]
fn jsonc_preserves_untargeted_bytes_and_zone3_inline_comma_splice() {
    let src = "{\n  // lead a\n  \"a\": 1, // trail a\n  \"b\":   2,\n  \"c\": [ 10,  20 ],\n}\n";
    let mut s = EditSession::parse(src.as_bytes(), FormatId::Jsonc).unwrap();
    s.set(EditTarget::Path(&[EditStep::Key("a")]), ValueSpec::Int(42))
        .unwrap();
    s.insert(
        EditTarget::Path(&[]),
        Position::Last,
        InsertSpec::Member {
            key: "d".into(),
            value: ValueSpec::String("hi".into()),
        },
    )
    .unwrap();
    let res = s.commit(verify_opts()).unwrap();
    let got = core::str::from_utf8(&res.bytes).unwrap();
    assert!(got.contains("// lead a"), "{got}");
    assert!(got.contains("\"a\": 42, // trail a"), "{got}");
    assert!(got.contains("\"b\":   2,"), "{got}");
    assert!(got.contains("\"c\": [ 10,  20 ],"), "{got}");
    assert!(got.contains("\"d\": \"hi\","), "{got}");

    // Zone 3 inline-comment comma splicing on tail insert: `,` splices BEFORE `// keep`!
    let src2 = "{\n  \"a\": 1 // keep\n}\n";
    let mut s2 = EditSession::parse(src2.as_bytes(), FormatId::Jsonc).unwrap();
    s2.insert(
        EditTarget::Path(&[]),
        Position::Last,
        InsertSpec::Member {
            key: "b".into(),
            value: ValueSpec::Int(2),
        },
    )
    .unwrap();
    let res2 = s2.commit(verify_opts()).unwrap();
    assert_eq!(
        core::str::from_utf8(&res2.bytes).unwrap(),
        "{\n  \"a\": 1, // keep\n  \"b\": 2\n}\n"
    );
}

#[test]
fn trailing_comma_inheritance_insert_and_delete() {
    // JSON5 trailing comma inherited on tail delete without leaving `,,`.
    let mut s = EditSession::parse(b"{a: 1, b: 2, c: 3,}", FormatId::Json5).unwrap();
    s.delete(EditTarget::Path(&[EditStep::Key("c")])).unwrap();
    assert_eq!(s.commit(verify_opts()).unwrap().bytes, b"{a: 1, b: 2,}");

    s.delete(EditTarget::Path(&[EditStep::Key("b")])).unwrap();
    assert_eq!(s.commit(verify_opts()).unwrap().bytes, b"{a: 1,}");

    // Inserting into a container with a trailing comma keeps the trailing comma.
    let mut s2 = EditSession::parse(b"{\n  \"a\": 1,\n}\n", FormatId::Jsonc).unwrap();
    s2.insert(
        EditTarget::Path(&[]),
        Position::Last,
        InsertSpec::Member {
            key: "b".into(),
            value: ValueSpec::Int(2),
        },
    )
    .unwrap();
    assert_eq!(
        core::str::from_utf8(&s2.commit(verify_opts()).unwrap().bytes).unwrap(),
        "{\n  \"a\": 1,\n  \"b\": 2,\n}\n"
    );
}

#[test]
fn empty_container_insert_delete_only_child_and_compact_layout() {
    // Compact `{}` root stays compact on insert.
    let mut s = EditSession::parse(b"{}", FormatId::Json).unwrap();
    s.insert(
        EditTarget::Path(&[]),
        Position::Last,
        InsertSpec::Member {
            key: "a".into(),
            value: ValueSpec::Object(vec![(
                "b".into(),
                ValueSpec::Object(vec![("c".into(), ValueSpec::Int(1))]),
            )]),
        },
    )
    .unwrap();
    assert_eq!(
        s.commit(verify_opts()).unwrap().bytes,
        br#"{"a":{"b":{"c":1}}}"#
    );

    // Compact `{"a":1}` keeps compact comma & colon spacing.
    let mut sc = EditSession::parse(br#"{"a":1}"#, FormatId::Json).unwrap();
    sc.insert(
        EditTarget::Path(&[]),
        Position::Last,
        InsertSpec::Member {
            key: "b".into(),
            value: ValueSpec::Array(vec![ValueSpec::Int(1)]),
        },
    )
    .unwrap();
    assert_eq!(
        sc.commit(verify_opts()).unwrap().bytes,
        br#"{"a":1,"b":[1]}"#
    );

    // Multiline empty `{\n  "a": {\n  }\n}\n` inherits multiline indent.
    let mut sm = EditSession::parse(b"{\n  \"a\": {\n  }\n}\n", FormatId::Json).unwrap();
    sm.insert(
        EditTarget::Path(&[EditStep::Key("a")]),
        Position::Last,
        InsertSpec::Member {
            key: "b".into(),
            value: ValueSpec::Array(vec![ValueSpec::Int(1)]),
        },
    )
    .unwrap();
    assert_eq!(
        core::str::from_utf8(&sm.commit(verify_opts()).unwrap().bytes).unwrap(),
        "{\n  \"a\": {\n    \"b\": [\n      1\n    ]\n  }\n}\n"
    );

    // Delete only child -> empty `[]` -> re-insert two items.
    let mut sa = EditSession::parse(b"[1]", FormatId::Json).unwrap();
    sa.delete(EditTarget::Path(&[EditStep::Index(0)])).unwrap();
    assert_eq!(sa.commit(verify_opts()).unwrap().bytes, b"[]");
    sa.insert(
        EditTarget::Path(&[]),
        Position::Last,
        InsertSpec::Item(ValueSpec::Int(10)),
    )
    .unwrap();
    sa.insert(
        EditTarget::Path(&[]),
        Position::Last,
        InsertSpec::Item(ValueSpec::Int(20)),
    )
    .unwrap();
    assert_eq!(sa.commit(verify_opts()).unwrap().bytes, b"[10,20]");

    // Single-line empty container with block comment `{/* keep */}` preserves comment on insert.
    let mut sb = EditSession::parse(b"{/* keep */}", FormatId::Jsonc).unwrap();
    sb.insert(
        EditTarget::Path(&[]),
        Position::Last,
        InsertSpec::Member {
            key: "a".into(),
            value: ValueSpec::Int(1),
        },
    )
    .unwrap();
    let got_b = core::str::from_utf8(&sb.commit(verify_opts()).unwrap().bytes)
        .unwrap()
        .to_owned();
    assert!(
        got_b.contains("/* keep */") && got_b.contains("\"a\""),
        "{got_b}"
    );

    // Multiline empty container with footer comment `{\n  // keep\n}\n` preserves comment on insert.
    let mut sf = EditSession::parse(b"{\n  // keep\n}\n", FormatId::Jsonc).unwrap();
    sf.insert(
        EditTarget::Path(&[]),
        Position::Last,
        InsertSpec::Member {
            key: "a".into(),
            value: ValueSpec::Int(1),
        },
    )
    .unwrap();
    let got_f = core::str::from_utf8(&sf.commit(verify_opts()).unwrap().bytes)
        .unwrap()
        .to_owned();
    assert!(
        got_f.contains("// keep") && got_f.contains("\"a\": 1"),
        "{got_f}"
    );
}

#[test]
fn block_comment_before_comma_delete_and_multiline_array_delete() {
    // Deleting the last item strips `,` while preserving `/* keep */` before the comma!
    let mut s = EditSession::parse(b"[1 /* keep */, 2]", FormatId::Jsonc).unwrap();
    s.delete(EditTarget::Path(&[EditStep::Index(1)])).unwrap();
    let res = s.commit(verify_opts()).unwrap();
    assert_eq!(core::str::from_utf8(&res.bytes).unwrap(), "[1 /* keep */]");

    // Deleting element 0 removes its comma cleanly with no dangling comma.
    let mut s0 = EditSession::parse(b"[1 /* keep */, 2]", FormatId::Jsonc).unwrap();
    s0.delete(EditTarget::Path(&[EditStep::Index(0)])).unwrap();
    let res0 = s0.commit(verify_opts()).unwrap();
    assert_eq!(core::str::from_utf8(&res0.bytes).unwrap(), "[2]");

    // Deleting element 0 in multiline JSONC array preserves siblings' inline comments verbatim.
    let arr_src = "{\n  \"list\": [\n    \"a\", // first\n    \"b\", // second\n    \"c\"  // third\n  ]\n}\n";
    let mut sm = EditSession::parse(arr_src.as_bytes(), FormatId::Jsonc).unwrap();
    sm.delete(EditTarget::Path(&[
        EditStep::Key("list"),
        EditStep::Index(0),
    ]))
    .unwrap();
    assert_eq!(
        core::str::from_utf8(&sm.commit(verify_opts()).unwrap().bytes).unwrap(),
        "{\n  \"list\": [\n    \"b\", // second\n    \"c\"  // third\n  ]\n}\n"
    );
}

#[test]
fn four_zone_banner_footer_and_detached_vs_attached_comment_policies() {
    // Zone 1 banner + Zone 4 footer preserved when deleting item.
    let bf = "{ // zone1 banner\n  \"a\": 1,\n  \"b\": 2\n  // zone4 footer\n}\n";
    let mut s = EditSession::parse(bf.as_bytes(), FormatId::Jsonc).unwrap();
    s.delete(EditTarget::Path(&[EditStep::Key("a")])).unwrap();
    let got = core::str::from_utf8(&s.commit(verify_opts()).unwrap().bytes)
        .unwrap()
        .to_owned();
    assert!(got.contains("// zone1 banner"), "{got}");
    assert!(got.contains("// zone4 footer"), "{got}");
    assert!(!got.contains("\"a\""), "{got}");

    // Zone 2 detached (`>= 2` newlines) vs attached (`< 2` newlines) comments:
    let src = "{\n  \"a\": 1,\n  // detached\n\n  // attached\n  \"b\": 2\n}\n";

    // PreserveDetached (default): keeps `// detached`, deletes `// attached` and `"b"`.
    let mut sp = EditSession::parse(src.as_bytes(), FormatId::Jsonc).unwrap();
    sp.delete(EditTarget::Path(&[EditStep::Key("b")])).unwrap();
    let res_p = sp.commit(verify_opts()).unwrap();
    let got_p = core::str::from_utf8(&res_p.bytes).unwrap();
    assert!(got_p.contains("// detached"), "{got_p}");
    assert!(!got_p.contains("// attached"), "{got_p}");
    assert!(!got_p.contains("\"b\""), "{got_p}");

    // DeleteAttached via EditOptions::comment_policy strips both detached and attached!
    let mut sd = EditSession::parse(src.as_bytes(), FormatId::Jsonc).unwrap();
    sd.delete(EditTarget::Path(&[EditStep::Key("b")])).unwrap();
    let res_d = sd
        .commit(EditOptions {
            comment_policy: CommentPolicy::DeleteAttached,
            verify: true,
            ..Default::default()
        })
        .unwrap();
    let got_d = core::str::from_utf8(&res_d.bytes).unwrap();
    assert!(!got_d.contains("// detached"), "{got_d}");
    assert!(!got_d.contains("// attached"), "{got_d}");
    assert_eq!(got_d, "{\n  \"a\": 1\n}\n");

    // DeleteAttached via explicit delete_with_policy also strips both.
    let mut sd2 = EditSession::parse(src.as_bytes(), FormatId::Jsonc).unwrap();
    sd2.delete_with_policy(
        EditTarget::Path(&[EditStep::Key("b")]),
        CommentPolicy::DeleteAttached,
    )
    .unwrap();
    assert_eq!(
        core::str::from_utf8(&sd2.commit(verify_opts()).unwrap().bytes).unwrap(),
        "{\n  \"a\": 1\n}\n"
    );
}

#[test]
fn json5_style_inheritance_hex_case_del_escape_and_u2028_terminator() {
    // Single-quoted strings, unquoted keys, and hex integer prefix/case inheritance.
    let mut s = EditSession::parse(
        b"{a: 'hello', u: 0xFF, p: 0XFF, l: 0xab, neg: -0xFF, d: \"double\"}",
        FormatId::Json5,
    )
    .unwrap();
    s.set(
        EditTarget::Path(&[EditStep::Key("a")]),
        ValueSpec::String("hello!".into()),
    )
    .unwrap();
    s.set(EditTarget::Path(&[EditStep::Key("u")]), ValueSpec::Int(254))
        .unwrap();
    s.set(EditTarget::Path(&[EditStep::Key("p")]), ValueSpec::Int(16))
        .unwrap();
    s.set(EditTarget::Path(&[EditStep::Key("l")]), ValueSpec::Int(255))
        .unwrap();
    s.set(
        EditTarget::Path(&[EditStep::Key("neg")]),
        ValueSpec::Int(254),
    )
    .unwrap();
    s.set(
        EditTarget::Path(&[EditStep::Key("d")]),
        ValueSpec::String("double!".into()),
    )
    .unwrap();
    assert_eq!(
        core::str::from_utf8(&s.commit(verify_opts()).unwrap().bytes).unwrap(),
        "{a: 'hello!', u: 0xFE, p: 0X10, l: 0xff, neg: 0xFE, d: \"double!\"}"
    );

    // Inserting into single-quoted unquoted-key JSON5 object inherits unquoted key & single quotes!
    let mut s2 = EditSession::parse(b"{\n  a: 'one',\n  b: 'two',\n}\n", FormatId::Json5).unwrap();
    s2.insert(
        EditTarget::Path(&[]),
        Position::Last,
        InsertSpec::Member {
            key: "c".into(),
            value: ValueSpec::String("three".into()),
        },
    )
    .unwrap();
    assert_eq!(
        core::str::from_utf8(&s2.commit(verify_opts()).unwrap().bytes).unwrap(),
        "{\n  a: 'one',\n  b: 'two',\n  c: 'three',\n}\n"
    );

    // DEL byte (0x7F) escapes to `\u007f` in keys and values.
    let mut sd = EditSession::parse(br#"{"a":"x"}"#, FormatId::Json).unwrap();
    sd.set(
        EditTarget::Path(&[EditStep::Key("a")]),
        ValueSpec::String("v\x7fw".into()),
    )
    .unwrap();
    sd.insert(
        EditTarget::Path(&[]),
        Position::Last,
        InsertSpec::Member {
            key: "k\x7f".into(),
            value: ValueSpec::String("ok".into()),
        },
    )
    .unwrap();
    let got_d = core::str::from_utf8(&sd.commit(verify_opts()).unwrap().bytes)
        .unwrap()
        .to_owned();
    assert!(!got_d.contains('\x7f'));
    assert!(
        got_d.contains(r#""v\u007fw""#) && got_d.contains(r#""k\u007f""#),
        "{got_d}"
    );

    // JSON5 U+2028 line-comment terminator before comma: deleting `a` cleanly drops comma.
    let u2028 = "{a: 1 // ls\u{2028}, b: 2}";
    let mut su = EditSession::parse(u2028.as_bytes(), FormatId::Json5).unwrap();
    su.delete(EditTarget::Path(&[EditStep::Key("a")])).unwrap();
    let res_u = su.commit(verify_opts()).unwrap();
    let got_u = core::str::from_utf8(&res_u.bytes).unwrap();
    assert!(got_u.contains("b: 2") && !got_u.contains("a: 1"), "{got_u}");
}

#[test]
fn cross_spec_jsonc_and_json5_to_strict_json_strips_and_reports_dropped() {
    let src = "{\n  // drop me\n  \"a\": 1, /* inline */\n  \"b\": 2,\n}\n";
    let mut s = EditSession::parse(src.as_bytes(), FormatId::Jsonc).unwrap();
    s.set(EditTarget::Path(&[EditStep::Key("a")]), ValueSpec::Int(99))
        .unwrap();
    let res = s
        .commit(EditOptions {
            target_format: Some(FormatId::Json),
            verify: true,
            ..Default::default()
        })
        .unwrap();
    let got = core::str::from_utf8(&res.bytes).unwrap();
    assert!(!got.contains("drop me") && !got.contains("/*"), "{got}");
    assert!(
        got.contains('\n'),
        "multiline JSONC layout preserved: {got}"
    );
    assert!(
        got.contains("  \"a\": 99,") && got.contains("  \"b\": 2\n"),
        "{got}"
    );
    assert!(res.dropped.contains(FactMask::COMMENT));
    assert!(!res.dropped.contains(FactMask::STYLE));
    json::validate(&res.bytes).expect("strict RFC 8259 JSON valid");

    // Standard RFC 8259 escapes inside JSON5 strings must not falsely report dropped STYLE.
    let j5_rfc_escapes = r#"{"msg": "a\nb\"\\\/\u0041"}"#;
    let mut s_esc = EditSession::parse(j5_rfc_escapes.as_bytes(), FormatId::Json5).unwrap();
    let res_esc = s_esc
        .commit(EditOptions {
            target_format: Some(FormatId::Json),
            verify: true,
            ..Default::default()
        })
        .unwrap();
    assert!(!res_esc.dropped.contains(FactMask::STYLE));
    assert_eq!(res_esc.bytes, j5_rfc_escapes.as_bytes());

    // JSON5 -> strict JSON normalizes unquoted keys, single quotes, hex, leading/trailing dots, `+`.
    let j5 = "{a: 'hi', h: 0x10, f: +.5, t: 5., /* c */}\n";
    let mut s5 = EditSession::parse(j5.as_bytes(), FormatId::Json5).unwrap();
    let res5 = s5
        .commit(EditOptions {
            target_format: Some(FormatId::Json),
            verify: true,
            ..Default::default()
        })
        .unwrap();
    assert!(res5.dropped.contains(FactMask::COMMENT));
    assert!(res5.dropped.contains(FactMask::STYLE));
    json::validate(&res5.bytes).expect("normalized JSON5 is strict JSON");
    let got5 = core::str::from_utf8(&res5.bytes).unwrap();
    assert!(
        got5.contains("\"a\": \"hi\"") && got5.contains("\"h\": 16"),
        "{got5}"
    );
    assert!(
        got5.contains("\"f\": 0.5") && got5.contains("\"t\": 5.0"),
        "{got5}"
    );

    // JSON5 with Infinity cannot convert to strict JSON -> FormatImpossible refusal.
    let mut sinf = EditSession::parse(b"{x: Infinity}", FormatId::Json5).unwrap();
    let err = sinf
        .commit(EditOptions {
            target_format: Some(FormatId::Json),
            ..Default::default()
        })
        .unwrap_err();
    assert_eq!(err, EditError::UnspellableValue);
    assert_eq!(err.refusal_group(), Some(RefusalGroup::FormatImpossible));
}

#[test]
fn format_impossible_refusals_and_malformed_raw_rejected() {
    let mut s = EditSession::parse(br#"{"x": 1, "r": 2}"#, FormatId::Json).unwrap();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let err = s
            .set(
                EditTarget::Path(&[EditStep::Key("x")]),
                ValueSpec::Float(bad),
            )
            .unwrap_err();
        assert_eq!(err, EditError::UnspellableValue);
        assert_eq!(err.refusal_group(), Some(RefusalGroup::FormatImpossible));
    }

    // Malformed `replace_raw` fragments are refused cleanly without dirtying the tree.
    for bad_raw in ["1, 2", "{bad", "", "[1,]"] {
        assert_eq!(
            s.replace_raw(EditTarget::Path(&[EditStep::Key("r")]), bad_raw),
            Err(EditError::SyntaxError)
        );
    }
    assert!(s.tree().is_clean());

    // Valid `replace_raw` and `set_scalar` succeed.
    s.replace_raw(EditTarget::Path(&[EditStep::Key("r")]), "[10, 20]")
        .unwrap();
    s.set_scalar(
        EditTarget::Path(&[EditStep::Key("x")]),
        ScalarEdit::Logical("ok"),
    )
    .unwrap();
    assert_eq!(
        s.commit(verify_opts()).unwrap().bytes,
        br#"{"x": "ok", "r": [10, 20]}"#
    );
}

#[test]
fn utf16_le_be_bom_crlf_and_surrogate_pair_end_to_end() {
    let text = "{\r\n  \"emoji\": \"😀\",\r\n  \"val\": 1,\r\n  \"keep\": \"café\"\r\n}\r\n";
    let expected = "{\r\n  \"emoji\": \"😀\",\r\n  \"val\": 42,\r\n  \"keep\": \"café\"\r\n}\r\n";

    for enc in [
        SourceEncoding::Utf16Le { has_bom: true },
        SourceEncoding::Utf16Be { has_bom: true },
        SourceEncoding::Utf16Le { has_bom: false },
        SourceEncoding::Utf8 { has_bom: true },
    ] {
        let encoded = SourceBuf::encode_from_utf8(text.as_bytes(), enc).unwrap();
        let passed_enc = match enc {
            SourceEncoding::Utf16Le { has_bom: false } => Some(enc),
            _ => None, // auto-detect BOM!
        };
        let mut s = EditSession::parse_encoded(&encoded, passed_enc, FormatId::Jsonc).unwrap();
        s.set(
            EditTarget::Path(&[EditStep::Key("val")]),
            ValueSpec::Int(42),
        )
        .unwrap();
        let res = s.commit(verify_opts()).unwrap();
        assert_eq!(res.encoding, enc);
        assert_eq!(res.bytes, expected.as_bytes());
        assert_eq!(res.edits.len(), 1);

        // Verify `TextEdit::orig_range` maps accurately to UTF-16 byte offsets past `😀` (surrogate pair!).
        let orig_range = res.edits[0].orig_range(s.tree().source().offset_map());
        let expected_orig_1 = SourceBuf::encode_from_utf8(
            b"1",
            match enc {
                SourceEncoding::Utf8 { .. } => SourceEncoding::Utf8 { has_bom: false },
                SourceEncoding::Utf16Le { .. } => SourceEncoding::Utf16Le { has_bom: false },
                SourceEncoding::Utf16Be { .. } => SourceEncoding::Utf16Be { has_bom: false },
            },
        )
        .unwrap();
        assert_eq!(&encoded[orig_range], expected_orig_1.as_slice());

        // `render_original_encoding()` matches full re-encoded expected output byte-for-byte.
        let reencoded = res.render_original_encoding();
        let want_encoded = SourceBuf::encode_from_utf8(expected.as_bytes(), enc).unwrap();
        assert_eq!(reencoded, want_encoded);
    }
}

#[test]
fn wide_object_over_100_keys_exercises_container_hash_index_invalidation() {
    let mut raw = String::from("{");
    for i in 0..120 {
        if i > 0 {
            raw.push_str(", ");
        }
        raw.push_str(&format!("\"k{i}\": {i}"));
    }
    raw.push('}');

    let mut s = EditSession::parse(raw.as_bytes(), FormatId::Json).unwrap();
    let root_obj = stury::formats::json::cst::root_value_node(s.tree()).unwrap();
    // 1st lookup uses linear scan (deferred ContainerHashIndex).
    assert!(s.resolve(EditTarget::Path(&[EditStep::Key("k50")])).is_ok());
    assert!(!s.tree().has_container_index(root_obj));
    // 2nd lookup on the same container builds the lazy ContainerHashIndex on the 120-key object.
    assert!(s.resolve(EditTarget::Path(&[EditStep::Key("k60")])).is_ok());
    assert!(s.tree().has_container_index(root_obj));
    s.set(
        EditTarget::Path(&[EditStep::Key("k50")]),
        ValueSpec::Int(5000),
    )
    .unwrap();

    // Rename `k50` -> `renamed_50`, invalidating the cached ContainerHashIndex.
    s.rename(EditTarget::Path(&[EditStep::Key("k50")]), "renamed_50")
        .unwrap();
    assert!(!s.tree().has_container_index(root_obj));
    assert_eq!(
        s.resolve(EditTarget::Path(&[EditStep::Key("k50")])),
        Err(EditError::NotFound)
    );
    s.set(
        EditTarget::Path(&[EditStep::Key("renamed_50")]),
        ValueSpec::Int(5001),
    )
    .unwrap();

    // Delete `k100` and verify missing while neighbors remain intact.
    s.delete(EditTarget::Path(&[EditStep::Key("k100")]))
        .unwrap();
    assert_eq!(
        s.resolve(EditTarget::Path(&[EditStep::Key("k100")])),
        Err(EditError::NotFound)
    );
    let res = s.commit(verify_opts()).unwrap();
    let got = core::str::from_utf8(&res.bytes).unwrap();
    assert!(got.contains("\"renamed_50\": 5001"));
    assert!(!got.contains("\"k50\""));
    assert!(!got.contains("\"k100\""));
    assert!(got.contains("\"k119\": 119"));
}

#[test]
fn facts_reorder_move_flow_block_and_tape_node_target() {
    // Facts (head, inline, footer) + delete_fact + TapeNode target resolution.
    let src = "{\n  \"a\": 1,\n  \"b\": 2\n}\n";
    let mut s = EditSession::parse(src.as_bytes(), FormatId::Jsonc).unwrap();
    s.set_fact(
        EditTarget::Path(&[EditStep::Key("a")]),
        FactEdit::HeadComment("head note".into()),
    )
    .unwrap();
    s.set_fact(
        EditTarget::Path(&[EditStep::Key("a")]),
        FactEdit::InlineComment("inline note".into()),
    )
    .unwrap();
    s.set_fact(
        EditTarget::Path(&[]),
        FactEdit::FooterComment("foot note".into()),
    )
    .unwrap();
    let res = s.commit(verify_opts()).unwrap();
    let got = core::str::from_utf8(&res.bytes).unwrap();
    assert!(got.contains("// head note"), "{got}");
    assert!(got.contains("// inline note"), "{got}");
    assert!(got.contains("// foot note"), "{got}");

    // `project_tape` populates comments in `TreeFacts` and `prov[2]` targets `"a"`'s value (`1`).
    let a_val_prov = {
        let (tape, facts, prov) = s.project_tape().unwrap();
        assert_eq!(tape.nodes().len(), prov.len());
        assert!(facts.unwrap().mask().contains(FactMask::COMMENT));
        prov[2]
    };
    let a_val_cid = s.resolve_provenance(a_val_prov).unwrap();
    s.set(EditTarget::Node(a_val_cid), ValueSpec::Int(77))
        .unwrap();
    s.delete_fact(
        EditTarget::Path(&[EditStep::Key("a")]),
        FactSelector::InlineComment,
    )
    .unwrap();
    let res2 = s.commit(verify_opts()).unwrap();
    let got2 = core::str::from_utf8(&res2.bytes).unwrap();
    assert!(got2.contains("\"a\": 77,"), "{got2}");
    assert!(!got2.contains("// inline note"), "{got2}");

    // Reorder + move_node + flow_to_block + block_to_flow.
    let mut sr = EditSession::parse(
        b"{\"src\": {\"x\": 1, \"y\": 2}, \"dst\": {\"z\": 3}}",
        FormatId::Jsonc,
    )
    .unwrap();
    sr.reorder(EditTarget::Path(&[EditStep::Key("src")]), &[1, 0])
        .unwrap();
    sr.move_node(
        EditTarget::Path(&[EditStep::Key("src"), EditStep::Key("x")]),
        EditTarget::Path(&[EditStep::Key("dst")]),
        Position::First,
    )
    .unwrap();
    sr.flow_to_block(EditTarget::Path(&[]), 2, false).unwrap();
    let pretty = sr.commit(verify_opts()).unwrap();
    assert!(core::str::from_utf8(&pretty.bytes).unwrap().contains('\n'));
    sr.block_to_flow(EditTarget::Path(&[])).unwrap();
    let compact = sr.commit(verify_opts()).unwrap();
    let cs = core::str::from_utf8(&compact.bytes).unwrap();
    assert!(!cs.contains('\n'), "{cs}");
    assert!(cs.contains("\"x\": 1") && cs.contains("\"z\": 3"), "{cs}");

    // Deeply nested JSON (500 levels) parses and projects iteratively without stack overflow.
    let mut deep = vec![b'['; 500];
    deep.push(b'1');
    deep.resize(1001, b']');
    let tree = parse_json_cst(
        SourceBuf::from_utf8(deep.clone()).unwrap(),
        JsonDialect::Json,
    )
    .unwrap();
    assert_eq!(tree.render(), deep);
    let (tape, _, prov) = project_json_tape(&tree).unwrap();
    assert_eq!(tape.nodes().len(), 501);
    assert_eq!(prov.len(), 501);
}

#[test]
fn reorder_comments_shared_close_line_escaped_keys_and_positions() {
    // Multi-item single-line flow array with comments reorders cleanly and keeps all comments.
    let mut s = EditSession::parse(b"[1, /* first */ 2, /* second */ 3]", FormatId::Jsonc).unwrap();
    s.reorder(EditTarget::Path(&[]), &[2, 0, 1]).unwrap();
    let res = s.commit(verify_opts()).unwrap();
    let got = core::str::from_utf8(&res.bytes).unwrap();
    assert!(
        got.contains("/* first */") && got.contains("/* second */"),
        "{got}"
    );

    // Multiline tail insert when closing `}` shares the last item's line stays before `}`.
    let mut sm = EditSession::parse(b"{\n  a: 1, }", FormatId::Json5).unwrap();
    sm.insert(
        EditTarget::Path(&[]),
        Position::Last,
        InsertSpec::Member {
            key: "b".into(),
            value: ValueSpec::Int(2),
        },
    )
    .unwrap();
    let got_m = core::str::from_utf8(&sm.commit(verify_opts()).unwrap().bytes)
        .unwrap()
        .to_owned();
    assert!(got_m.contains("b: 2"), "{got_m}");

    // Escaped key lookup + Position::First / At / Before / After + EditTarget::Node.
    let mut se = EditSession::parse(br#"{"\u0061": 1, "c": 3}"#, FormatId::Json).unwrap();
    let a_cid = se
        .resolve(EditTarget::Path(&[EditStep::Key("a")]))
        .expect("decoded escaped key lookup");
    se.set(EditTarget::Node(a_cid), ValueSpec::Int(10)).unwrap();
    se.insert(
        EditTarget::Path(&[]),
        Position::After(a_cid),
        InsertSpec::Member {
            key: "b".into(),
            value: ValueSpec::Int(20),
        },
    )
    .unwrap();
    let b_cid = se.resolve(EditTarget::Path(&[EditStep::Key("b")])).unwrap();
    se.insert(
        EditTarget::Path(&[]),
        Position::Before(b_cid),
        InsertSpec::Member {
            key: "ab".into(),
            value: ValueSpec::Int(15),
        },
    )
    .unwrap();
    let got_e = core::str::from_utf8(&se.commit(verify_opts()).unwrap().bytes)
        .unwrap()
        .to_owned();
    assert_eq!(got_e, r#"{"\u0061": 10, "ab": 15, "b": 20, "c": 3}"#);

    // Syntax error rejections across dialects.
    assert_eq!(
        EditSession::parse(b"// no comments\n{}", FormatId::Json).unwrap_err(),
        EditError::SyntaxError
    );
    assert_eq!(
        EditSession::parse(b"[1,]", FormatId::Json).unwrap_err(),
        EditError::SyntaxError
    );
    assert_eq!(
        EditSession::parse(b"/* unterminated", FormatId::Jsonc).unwrap_err(),
        EditError::SyntaxError
    );
    assert_eq!(
        EditSession::parse(b"{} {}", FormatId::Json).unwrap_err(),
        EditError::SyntaxError
    );
    assert_eq!(
        EditSession::parse(b"   ", FormatId::Json).unwrap_err(),
        EditError::SyntaxError
    );
}

#[test]
fn set_and_replace_raw_on_inserted_member_and_item_node_ids() {
    let mut s = EditSession::parse(b"{\n  \"a\": 1,\n}\n", FormatId::Jsonc).unwrap();
    let member_id = s
        .insert(
            EditTarget::Path(&[]),
            Position::Last,
            InsertSpec::Member {
                key: "b".into(),
                value: ValueSpec::Int(2),
            },
        )
        .unwrap();
    s.set(
        EditTarget::Node(ChildId::node(member_id).unwrap()),
        ValueSpec::Int(20),
    )
    .unwrap();
    let res1 = s.commit(verify_opts()).unwrap();
    assert_eq!(
        core::str::from_utf8(&res1.bytes).unwrap(),
        "{\n  \"a\": 1,\n  \"b\": 20,\n}\n"
    );

    s.replace_raw(
        EditTarget::Node(ChildId::node(member_id).unwrap()),
        "[1, 2]",
    )
    .unwrap();
    let res2 = s.commit(verify_opts()).unwrap();
    assert_eq!(
        core::str::from_utf8(&res2.bytes).unwrap(),
        "{\n  \"a\": 1,\n  \"b\": [1, 2],\n}\n"
    );

    let item_id = s
        .insert(
            EditTarget::Path(&[EditStep::Key("b")]),
            Position::Last,
            InsertSpec::Item(ValueSpec::Int(3)),
        )
        .unwrap();
    s.set(
        EditTarget::Node(ChildId::node(item_id).unwrap()),
        ValueSpec::String("three".into()),
    )
    .unwrap();
    let res3 = s.commit(verify_opts()).unwrap();
    assert_eq!(
        core::str::from_utf8(&res3.bytes).unwrap(),
        "{\n  \"a\": 1,\n  \"b\": [1, 2, \"three\"],\n}\n"
    );
}

#[test]
fn projected_tape_synthetic_bool_null_pure_ascii_int_fast_and_punct_comments() {
    // Synthetic Bool and Null tokens must route through the tape arena with exact raw bytes.
    let mut s = EditSession::parse(br#"{"a": 1}"#, FormatId::Json).unwrap();
    s.set(
        EditTarget::Path(&[EditStep::Key("a")]),
        ValueSpec::Bool(true),
    )
    .unwrap();
    s.insert(
        EditTarget::Path(&[]),
        Position::Last,
        InsertSpec::Member {
            key: "b".into(),
            value: ValueSpec::Bool(false),
        },
    )
    .unwrap();
    s.insert(
        EditTarget::Path(&[]),
        Position::Last,
        InsertSpec::Member {
            key: "c".into(),
            value: ValueSpec::Null,
        },
    )
    .unwrap();
    let (tape, _, _) = s.project_tape().unwrap();
    let vals: Vec<(NodeKind, &[u8])> = tape
        .nodes()
        .iter()
        .filter(|n| {
            matches!(
                n.kind(),
                Some(NodeKind::True | NodeKind::False | NodeKind::Null)
            )
        })
        .map(|&n| (n.kind().unwrap(), tape.raw_bytes(n).unwrap()))
        .collect();
    assert_eq!(
        vals,
        vec![
            (NodeKind::True, b"true".as_slice()),
            (NodeKind::False, b"false".as_slice()),
            (NodeKind::Null, b"null".as_slice()),
        ]
    );

    // PURE_ASCII and INT_FAST flags must match `formats::json::build` exactly.
    let flag_src = br#"{"e":"hello\u00e9","s":"\uD83D\uDE00","a":"\u0041","p":"plain","i18":123456789012345678,"i19":1234567890123456789,"neg18":-123456789012345678,"flt":1.5}"#;
    let built = json::build(flag_src).unwrap();
    let tree = parse_json_cst(
        SourceBuf::from_utf8(flag_src.to_vec()).unwrap(),
        JsonDialect::Json,
    )
    .unwrap();
    let (proj, _, _) = project_json_tape(&tree).unwrap();
    assert_eq!(proj.nodes().len(), built.nodes().len());
    let mask = tape_flags::NEEDS_DECODE
        | tape_flags::PURE_ASCII
        | tape_flags::INT_FAST
        | tape_flags::HAS_FRAC_OR_EXP;
    for (pn, bn) in proj.nodes().iter().zip(built.nodes().iter()) {
        assert_eq!(pn.kind(), bn.kind());
        assert_eq!(
            pn.flags() & mask,
            bn.flags() & mask,
            "flag mismatch on {:?}",
            pn.kind()
        );
    }

    // Comments living on `:`, `,`, and `EOF` are recorded in TreeFacts.
    let comment_src = b"{\"a\" : /* colon */ 1, // comma\n \"b\": 2}\n// eof\n";
    let ctree = parse_json_cst(
        SourceBuf::from_utf8(comment_src.to_vec()).unwrap(),
        JsonDialect::Jsonc,
    )
    .unwrap();
    let (_, facts, _) = project_json_tape(&ctree).unwrap();
    let facts = facts.expect("comments must populate TreeFacts");
    assert!(facts.mask().contains(FactMask::COMMENT));
    assert_eq!(facts.entries().len(), 3);
}

#[test]
fn strict_json_conversion_control_bytes_lone_surrogates_and_live_tree() {
    // JSON5 double-quoted string with raw tab (0x09), raw NUL (0x00), and DEL (0x7F).
    let raw_ctrl = b"{\"s\": \"a\tb\x00c\x7fd\"}";
    let mut s = EditSession::parse(raw_ctrl, FormatId::Json5).unwrap();
    let res = s
        .commit(EditOptions {
            target_format: Some(FormatId::Json),
            verify: true,
            ..Default::default()
        })
        .unwrap();
    json::validate(&res.bytes).expect("converted control chars are valid RFC 8259 JSON");
    assert_eq!(
        core::str::from_utf8(&res.bytes).unwrap(),
        r#"{"s": "a\tb\u0000c\u007fd"}"#
    );
    assert!(res.dropped.contains(FactMask::STYLE));

    // Lone high/low surrogates in JSON5 strings are rejected with UnspellableValue.
    for bad in [br#"{"s": "\uD800"}"#.as_slice(), br#"{"s": "\uDC00"}"#] {
        let mut sl = EditSession::parse(bad, FormatId::Json5).unwrap();
        let err = sl
            .commit(EditOptions {
                target_format: Some(FormatId::Json),
                ..Default::default()
            })
            .unwrap_err();
        assert_eq!(err, EditError::UnspellableValue);
    }

    // Deleting a container with a trailing comma must not affect strict-JSON conversion.
    let mut sd = EditSession::parse(b"{dead: [1, 2,], live: [3, 4,]}", FormatId::Json5).unwrap();
    sd.delete(EditTarget::Path(&[EditStep::Key("dead")]))
        .unwrap();
    let res_d = sd
        .commit(EditOptions {
            target_format: Some(FormatId::Json),
            verify: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(
        core::str::from_utf8(&res_d.bytes).unwrap(),
        r#"{"live": [3, 4]}"#
    );
}

#[test]
fn hoisted_detached_comments_four_edge_scenarios() {
    // 1. Multiple deletes hoisting detached comments onto the same anchor token (`}`).
    let src1 = "{\n  // d1\n\n  \"a\": 1,\n  // d2\n\n  \"b\": 2\n  // footer\n}\n";
    let mut s1 = EditSession::parse(src1.as_bytes(), FormatId::Jsonc).unwrap();
    s1.delete(EditTarget::Path(&[EditStep::Key("b")])).unwrap();
    s1.delete(EditTarget::Path(&[EditStep::Key("a")])).unwrap();
    let r1 = s1
        .commit(EditOptions {
            comment_policy: CommentPolicy::DeleteAttached,
            verify: true,
            ..Default::default()
        })
        .unwrap();
    let g1 = core::str::from_utf8(&r1.bytes).unwrap();
    assert!(!g1.contains("// d1") && !g1.contains("// d2"), "{g1}");
    assert!(g1.contains("// footer"), "{g1}");

    // 2. `set_fact` replacing anchor trivia before `commit(DeleteAttached)` never corrupts the new footer.
    let src2 = "{\n  \"a\": 1,\n  // detached\n\n  \"b\": 2\n}\n";
    let mut s2 = EditSession::parse(src2.as_bytes(), FormatId::Jsonc).unwrap();
    s2.delete(EditTarget::Path(&[EditStep::Key("b")])).unwrap();
    s2.set_fact(
        EditTarget::Path(&[]),
        FactEdit::FooterComment("fresh footer".into()),
    )
    .unwrap();
    let r2 = s2
        .commit(EditOptions {
            comment_policy: CommentPolicy::DeleteAttached,
            verify: true,
            ..Default::default()
        })
        .unwrap();
    let g2 = core::str::from_utf8(&r2.bytes).unwrap();
    assert!(g2.contains("// fresh footer"), "{g2}");
    assert!(!g2.contains("// detached"), "{g2}");

    // 3. Anchor deletion: `a` hoists onto `b`, then `b` is deleted (both PreserveDetached and DeleteAttached).
    let src3 = "{\n  // d1\n\n  \"a\": 1,\n  // d2\n\n  \"b\": 2,\n  \"c\": 3\n}\n";
    let mut s3a = EditSession::parse(src3.as_bytes(), FormatId::Jsonc).unwrap();
    s3a.delete(EditTarget::Path(&[EditStep::Key("a")])).unwrap();
    s3a.delete_with_policy(
        EditTarget::Path(&[EditStep::Key("b")]),
        CommentPolicy::DeleteAttached,
    )
    .unwrap();
    let r3a = s3a
        .commit(EditOptions {
            comment_policy: CommentPolicy::DeleteAttached,
            verify: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(
        core::str::from_utf8(&r3a.bytes).unwrap(),
        "{\n  \"c\": 3\n}\n"
    );

    let mut s3b = EditSession::parse(src3.as_bytes(), FormatId::Jsonc).unwrap();
    s3b.delete(EditTarget::Path(&[EditStep::Key("a")])).unwrap();
    s3b.delete(EditTarget::Path(&[EditStep::Key("b")])).unwrap();
    let r3b = s3b
        .commit(EditOptions {
            comment_policy: CommentPolicy::DeleteAttached,
            verify: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(
        core::str::from_utf8(&r3b.bytes).unwrap(),
        "{\n  \"c\": 3\n}\n"
    );

    // 4. Consecutive PreserveDetached -> DeleteAttached commits never double-slice or corrupt trivia.
    let mut s4 = EditSession::parse(src2.as_bytes(), FormatId::Jsonc).unwrap();
    s4.delete(EditTarget::Path(&[EditStep::Key("b")])).unwrap();
    let r4_keep = s4.commit(verify_opts()).unwrap();
    assert!(
        core::str::from_utf8(&r4_keep.bytes)
            .unwrap()
            .contains("// detached")
    );
    let r4_second = s4
        .commit(EditOptions {
            comment_policy: CommentPolicy::DeleteAttached,
            verify: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(r4_second.bytes, r4_keep.bytes);
}

#[test]
fn stale_node_and_token_targets_rejected_with_not_found() {
    let mut s = EditSession::parse(br#"{"a": 1, "b": 2}"#, FormatId::Json).unwrap();
    let a_val = s.resolve(EditTarget::Path(&[EditStep::Key("a")])).unwrap();
    let a_nid = a_val.as_node().unwrap();
    assert!(is_node_reachable_from_root(s.tree(), a_nid));

    // Delete `a` -> previously resolved ChildId is now detached and must return NotFound.
    s.delete(EditTarget::Node(a_val)).unwrap();
    assert!(!is_node_reachable_from_root(s.tree(), a_nid));
    assert_eq!(s.resolve(EditTarget::Node(a_val)), Err(EditError::NotFound));
    assert_eq!(
        s.set(EditTarget::Node(a_val), ValueSpec::Int(9)),
        Err(EditError::NotFound)
    );
    assert_eq!(
        s.insert(
            EditTarget::Path(&[]),
            Position::After(a_val),
            InsertSpec::Member {
                key: "c".into(),
                value: ValueSpec::Int(3),
            },
        ),
        Err(EditError::NotFound)
    );

    // Replacing a value subtree detaches the old value node as well.
    let b_val = s.resolve(EditTarget::Path(&[EditStep::Key("b")])).unwrap();
    s.set(EditTarget::Node(b_val), ValueSpec::Array(vec![]))
        .unwrap();
    assert_eq!(s.resolve(EditTarget::Node(b_val)), Err(EditError::NotFound));
}

#[test]
fn json5_ident_unicode_escape_validation() {
    for bad in [b"{\\uD800: 1}".as_slice(), b"{\\u0020: 1}", b"{\\u0030: 1}"] {
        assert_eq!(
            EditSession::parse(bad, FormatId::Json5).unwrap_err(),
            EditError::SyntaxError
        );
    }
    let mut ok1 = EditSession::parse(b"{\\u0061: 1, a\\u0030: 2}", FormatId::Json5).unwrap();
    ok1.set(EditTarget::Path(&[EditStep::Key("a")]), ValueSpec::Int(10))
        .unwrap();
    ok1.set(EditTarget::Path(&[EditStep::Key("a0")]), ValueSpec::Int(20))
        .unwrap();
    assert_eq!(
        core::str::from_utf8(&ok1.commit(verify_opts()).unwrap().bytes).unwrap(),
        "{\\u0061: 10, a\\u0030: 20}"
    );
}

#[test]
fn duplicate_key_lookup_always_resolves_first_in_document_order() {
    for (src, fmt, expect) in [
        (
            br#"{"\u0061": 1, "a": 2}"#.as_slice(),
            FormatId::Json,
            r#"{"\u0061": 99, "a": 2}"#,
        ),
        (b"{a: 1, \"a\": 2}", FormatId::Json5, "{a: 99, \"a\": 2}"),
        (
            b"{'a': 1, \"a\": 2}",
            FormatId::Json5,
            "{'a': 99, \"a\": 2}",
        ),
    ] {
        let mut s = EditSession::parse(src, fmt).unwrap();
        s.set(EditTarget::Path(&[EditStep::Key("a")]), ValueSpec::Int(99))
            .unwrap();
        assert_eq!(
            core::str::from_utf8(&s.commit(verify_opts()).unwrap().bytes).unwrap(),
            expect
        );
    }

    // Wide object (> 64 keys) using ContainerHashIndex also resolves first duplicate in order.
    let mut wide = String::from(r#"{"\u0061": 1"#);
    for i in 0..80 {
        wide.push_str(&format!(r#", "k{i}": {i}"#));
    }
    wide.push_str(r#", "a": 2}"#);
    let mut sw = EditSession::parse(wide.as_bytes(), FormatId::Json).unwrap();
    sw.set(EditTarget::Path(&[EditStep::Key("a")]), ValueSpec::Int(77))
        .unwrap();
    let got = core::str::from_utf8(&sw.commit(verify_opts()).unwrap().bytes)
        .unwrap()
        .to_owned();
    assert!(got.starts_with(r#"{"\u0061": 77"#), "{got}");
    assert!(got.ends_with(r#""a": 2}"#), "{got}");
}

#[test]
fn fact_edits_validate_collection_nested_indent_and_json5_line_terminators() {
    // FooterComment on a scalar is rejected with InvalidTarget.
    let mut s = EditSession::parse(
        b"{\n  \"a\": 1,\n  \"nested\": {\n    \"x\": 2\n  }\n}\n",
        FormatId::Json5,
    )
    .unwrap();
    assert_eq!(
        s.set_fact(
            EditTarget::Path(&[EditStep::Key("a")]),
            FactEdit::FooterComment("bad".into()),
        ),
        Err(EditError::InvalidTarget)
    );
    assert_eq!(
        s.delete_fact(
            EditTarget::Path(&[EditStep::Key("a")]),
            FactSelector::FooterComment,
        ),
        Err(EditError::InvalidTarget)
    );

    // FooterComment on nested container preserves nested closing-brace indent (`  }`).
    s.set_fact(
        EditTarget::Path(&[EditStep::Key("nested")]),
        FactEdit::FooterComment("end nested".into()),
    )
    .unwrap();
    let r1 = s.commit(verify_opts()).unwrap();
    assert_eq!(
        core::str::from_utf8(&r1.bytes).unwrap(),
        "{\n  \"a\": 1,\n  \"nested\": {\n    \"x\": 2\n    // end nested\n  }\n}\n"
    );

    // JSON5 U+2028 / U+2029 line terminators in comment text emit block comments safely.
    s.set_fact(
        EditTarget::Path(&[EditStep::Key("a")]),
        FactEdit::HeadComment("line1\u{2028}line2".into()),
    )
    .unwrap();
    s.set_fact(
        EditTarget::Path(&[EditStep::Key("a")]),
        FactEdit::InlineComment("in\u{2029}line".into()),
    )
    .unwrap();
    let r2 = s.commit(verify_opts()).unwrap();
    let g2 = core::str::from_utf8(&r2.bytes).unwrap();
    assert!(g2.contains("/* line1\u{2028}line2 */"), "{g2}");
    assert!(g2.contains("/* in\u{2029}line */"), "{g2}");
}

#[test]
fn flow_to_block_nested_indent_and_block_to_flow_interior_trivia() {
    // flow_to_block on nested container uses `container_base_indent`.
    let src = "{\n  \"nested\": {\"a\": 1, \"b\": [2, 3]}\n}\n";
    let mut s = EditSession::parse(src.as_bytes(), FormatId::Jsonc).unwrap();
    s.flow_to_block(EditTarget::Path(&[EditStep::Key("nested")]), 2, false)
        .unwrap();
    let res = s.commit(verify_opts()).unwrap();
    assert_eq!(
        core::str::from_utf8(&res.bytes).unwrap(),
        "{\n  \"nested\": {\n    \"a\": 1,\n    \"b\": [\n      2,\n      3\n    ]\n  }\n}\n"
    );

    // block_to_flow collapses interior newlines and `//` comments around `:`, values, and `,`.
    let messy = "{\n  \"a\" // key\n  : // colon\n    1 // val\n  ,\n  \"b\": 2\n}\n";
    let mut sb = EditSession::parse(messy.as_bytes(), FormatId::Jsonc).unwrap();
    sb.block_to_flow(EditTarget::Path(&[])).unwrap();
    let flat = sb.commit(verify_opts()).unwrap();
    let fs = core::str::from_utf8(&flat.bytes).unwrap();
    assert!(!fs.trim_end().contains('\n'), "{fs}");
    assert!(
        fs.contains("/* key */") && fs.contains("/* colon */") && fs.contains("/* val */"),
        "{fs}"
    );

    // Line comment containing `*/` refuses block_to_flow with LayoutConflict.
    let conflict = "{\n  \"a\": // bad */ comment\n    1\n}\n";
    let mut sc = EditSession::parse(conflict.as_bytes(), FormatId::Jsonc).unwrap();
    assert_eq!(
        sc.block_to_flow(EditTarget::Path(&[])),
        Err(EditError::LayoutConflict)
    );
}

#[test]
fn move_node_preserves_comments_policy_spacing_and_atomicity() {
    let src = "{\n  \"src\": {\n    // keep detached\n\n    // head x\n    \"x\": 1, // inline x\n    \"y\": 2\n  },\n  \"dst\": {\n    \"z\": 3\n  }\n}\n";
    let mut s = EditSession::parse(src.as_bytes(), FormatId::Jsonc).unwrap();
    s.move_node(
        EditTarget::Path(&[EditStep::Key("src"), EditStep::Key("x")]),
        EditTarget::Path(&[EditStep::Key("dst")]),
        Position::Last,
    )
    .unwrap();
    let res = s.commit(verify_opts()).unwrap();
    let got = core::str::from_utf8(&res.bytes).unwrap();
    assert!(got.contains("// keep detached"), "{got}");
    assert!(got.contains("// head x"), "{got}");
    assert!(got.contains("\"x\": 1 // inline x"), "{got}");

    // Same-container move (forward and backward) in compact single-line and trailing-comma objects.
    let mut sc = EditSession::parse(br#"{"a":1,"b":2,"c":3}"#, FormatId::Json).unwrap();
    sc.move_node(
        EditTarget::Path(&[EditStep::Key("a")]),
        EditTarget::Path(&[]),
        Position::Last,
    )
    .unwrap();
    assert_eq!(
        core::str::from_utf8(&sc.commit(verify_opts()).unwrap().bytes).unwrap(),
        r#"{"b":2,"c":3,"a":1}"#
    );

    // Moving a container into its own descendant fails atomically without dropping it.
    let mut scyc = EditSession::parse(br#"{"a": {"b": {}}}"#, FormatId::Json).unwrap();
    assert_eq!(
        scyc.move_node(
            EditTarget::Path(&[EditStep::Key("a")]),
            EditTarget::Path(&[EditStep::Key("a"), EditStep::Key("b")]),
            Position::Last,
        ),
        Err(EditError::InvalidTarget)
    );
    assert!(scyc.tree().is_clean());
}

#[test]
fn insert_raw_strips_stray_comma_and_preserves_comments() {
    // Stray trailing comma in InsertSpec::Raw is stripped in a no-trailing-comma container.
    let mut s = EditSession::parse(br#"{"a": 1}"#, FormatId::Jsonc).unwrap();
    s.insert(
        EditTarget::Path(&[]),
        Position::Last,
        InsertSpec::Raw(r#"/* head */ "b": 2 /* tail */,"#.into()),
    )
    .unwrap();
    let res = s.commit(verify_opts()).unwrap();
    let got = core::str::from_utf8(&res.bytes).unwrap();
    assert!(!got.ends_with(",}"), "{got}");
    assert!(
        got.contains("/* head */") && got.contains("/* tail */"),
        "{got}"
    );

    // Multiline object raw member with `//` comments and stray comma.
    let mut sm = EditSession::parse(b"{\n  \"a\": 1\n}\n", FormatId::Jsonc).unwrap();
    sm.insert(
        EditTarget::Path(&[]),
        Position::Last,
        InsertSpec::Raw("// lead\n\"b\": 2, // inline".into()),
    )
    .unwrap();
    let got_m = core::str::from_utf8(&sm.commit(verify_opts()).unwrap().bytes)
        .unwrap()
        .to_owned();
    assert!(
        got_m.contains("// lead") && got_m.contains("// inline") && !got_m.contains("2,"),
        "{got_m}"
    );

    // Array InsertSpec::Raw also strips stray trailing comma and preserves comments.
    let mut sa = EditSession::parse(b"[1]", FormatId::Jsonc).unwrap();
    sa.insert(
        EditTarget::Path(&[]),
        Position::Last,
        InsertSpec::Raw("/* item */ 2,".into()),
    )
    .unwrap();
    let got_a = core::str::from_utf8(&sa.commit(verify_opts()).unwrap().bytes)
        .unwrap()
        .to_owned();
    assert!(
        got_a.contains("/* item */") && !got_a.ends_with(",]"),
        "{got_a}"
    );
}

#[test]
fn reorder_scalar_rejection_compact_trailing_comma_and_shared_close_line() {
    // 1. Scalar target rejected with InvalidTarget.
    let mut ss = EditSession::parse(br#"{"a": 1}"#, FormatId::Json).unwrap();
    assert_eq!(
        ss.reorder(EditTarget::Path(&[EditStep::Key("a")]), &[]),
        Err(EditError::InvalidTarget)
    );

    // 2. Compact single-line preserves compact comma spacing.
    let mut sc = EditSession::parse(br#"{"a":1,"b":2}"#, FormatId::Json).unwrap();
    sc.reorder(EditTarget::Path(&[]), &[1, 0]).unwrap();
    assert_eq!(
        core::str::from_utf8(&sc.commit(verify_opts()).unwrap().bytes).unwrap(),
        r#"{"b":2,"a":1}"#
    );

    // 3. Single-line trailing comma keeps spacing between items and none after final comma.
    let mut st = EditSession::parse(br#"{"a": 1, "b": 2,}"#, FormatId::Jsonc).unwrap();
    st.reorder(EditTarget::Path(&[]), &[1, 0]).unwrap();
    assert_eq!(
        core::str::from_utf8(&st.commit(verify_opts()).unwrap().bytes).unwrap(),
        r#"{"b": 2, "a": 1,}"#
    );

    // 4. Multiline where last item shares `}`'s line inserts newline before next item.
    let mut sm = EditSession::parse(b"{\n  \"a\": 1,\n  \"b\": 2 }", FormatId::Json).unwrap();
    sm.reorder(EditTarget::Path(&[]), &[1, 0]).unwrap();
    assert_eq!(
        core::str::from_utf8(&sm.commit(verify_opts()).unwrap().bytes).unwrap(),
        "{\n  \"b\": 2,\n  \"a\": 1\n}"
    );
}

#[test]
fn json5_hex_over_u128_max_and_exact_verifier_numbers_and_cross_spec_edits() {
    // Arbitrary-length JSON5 hex (> u128::MAX) converts and projects cleanly.
    let hex_src =
        b"{big: 0x100000000000000000000000000000000, neg: -0x100000000000000000000000000000001}";
    let mut s = EditSession::parse(hex_src, FormatId::Json5).unwrap();
    let res = s
        .commit(EditOptions {
            target_format: Some(FormatId::Json),
            verify: true,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(
        core::str::from_utf8(&res.bytes).unwrap(),
        r#"{"big": 340282366920938463463374607431768211456, "neg": -340282366920938463463374607431768211457}"#
    );

    // Verifier decimal comparison distinguishes 2^53 vs 2^53 + 1 while equating 1e2 == 100.0.
    let t_a = json::build(b"9007199254740992").unwrap();
    let t_b = json::build(b"9007199254740993").unwrap();
    assert!(!tapes_semantically_equal(&t_a, &t_b));
    let t_e1 = json::build(b"1e2").unwrap();
    let t_e2 = json::build(b"100.0").unwrap();
    assert!(tapes_semantically_equal(&t_e1, &t_e2));

    // Verifier checks `result.edits` even when `cross_spec == true`.
    let bad_cross = CommitResult {
        bytes: res.bytes.clone(),
        edits: Vec::new(), // wrong: source != bytes
        dropped: res.dropped,
        unshared: Vec::new(),
        encoding: res.encoding,
    };
    assert_eq!(
        verify_commit(s.tree(), FormatId::Json, &bad_cross, true),
        Err(EditError::InvalidResult)
    );
}

#[test]
fn linear_time_ident_and_bool_scanning_20000_tokens() {
    // Regression guard against O(N^2) suffix `from_utf8(&b[i..])` validation inside `scan_ident`.
    let mut src = String::with_capacity(20_000 * 14);
    src.push('{');
    for i in 0..20_000usize {
        if i > 0 {
            src.push(',');
        }
        src.push_str(match i % 3 {
            0 => "a:true",
            1 => "b:false",
            _ => "c:null",
        });
    }
    src.push('}');
    let tree = parse_json_cst(
        SourceBuf::from_utf8(src.as_bytes().to_vec()).unwrap(),
        JsonDialect::Json5,
    )
    .unwrap();
    assert_eq!(tree.render(), src.as_bytes());
}

#[test]
fn tape_is_all_scalar_array_and_key_name_hash16() {
    use stury::model::hash_name16;

    let t_scalar = json::build(br#"[1, "two", true, null, []]"#).unwrap();
    assert!(t_scalar.is_all_scalar_array(0));
    let t_nested = json::build(br#"[1, [2], 3]"#).unwrap();
    assert!(!t_nested.is_all_scalar_array(0));
    let mut t_obj = json::build(br#"{"alpha": 1, "esc\nkey": 2}"#).unwrap();
    assert!(!t_obj.is_all_scalar_array(0));
    assert_eq!(t_obj.nodes()[1].name_hash16(), 0);
    t_obj.ensure_key_hashes();
    assert_eq!(t_obj.nodes()[1].name_hash16(), hash_name16(b"alpha"));
    assert_eq!(t_obj.nodes()[3].name_hash16(), 0);
}

#[test]
fn jsonc_apply_batch_minimal_edits_rollback_and_wide_linear_scaling() {
    use stury::ops::edit::{
        BatchEditOp, EditOptions, EditSession, EditStep, InsertSpec, Position, ValueSpec,
    };

    let raw = b"{\n  // header comment\n  \"a\": {\n    // keep x\n    \"x\": 1,\n    \"y\": 2\n  },\n  // keep b\n  \"b\": [10, 20, 30, 40],\n  \"c\": 3\n}\n";
    let mut sess = EditSession::parse(raw, FormatId::Jsonc).unwrap();

    // Atomic rollback on invalid path leaves session clean.
    assert_eq!(
        sess.apply_batch(&[
            BatchEditOp::Set {
                path: &[EditStep::Key("c")],
                value: ValueSpec::Int(99),
            },
            BatchEditOp::Delete {
                path: &[EditStep::Key("no_such_key")],
            },
        ]),
        Err(EditError::NotFound)
    );
    assert!(sess.tree().is_clean());

    // Bulk batch: dirty parent + dirty nested child + descending indexed deletes + coalesced sets.
    sess.apply_batch(&[
        BatchEditOp::Set {
            path: &[EditStep::Key("a"), EditStep::Key("y")],
            value: ValueSpec::Int(200),
        },
        BatchEditOp::Set {
            path: &[EditStep::Key("a"), EditStep::Key("y")],
            value: ValueSpec::Int(202),
        },
        BatchEditOp::Insert {
            container: &[EditStep::Key("a")],
            pos: Position::Last,
            spec: InsertSpec::Member {
                key: "z".into(),
                value: ValueSpec::Int(303),
            },
        },
        BatchEditOp::Delete {
            path: &[EditStep::Key("b"), EditStep::Index(1)],
        },
        BatchEditOp::Delete {
            path: &[EditStep::Key("b"), EditStep::Index(3)],
        },
        BatchEditOp::Insert {
            container: &[],
            pos: Position::Last,
            spec: InsertSpec::Member {
                key: "d".into(),
                value: ValueSpec::Bool(true),
            },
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
    assert!(out.contains("// header comment"), "{out}");
    assert!(out.contains("// keep x"), "{out}");
    assert!(out.contains("// keep b"), "{out}");
    assert!(out.contains("\"y\": 202"), "{out}");
    assert!(out.contains("\"z\": 303"), "{out}");
    assert!(out.contains("\"b\": [10, 30]"), "{out}");
    assert!(out.contains("\"d\": true"), "{out}");
    // Dirty parent + dirty child `a` must still emit minimal edits that never rewrite `// keep x`.
    let keep_x_pos = raw.windows(9).position(|w| w == b"// keep x").unwrap();
    assert!(
        res.edits
            .iter()
            .all(|e| e.end <= keep_x_pos || e.start >= keep_x_pos + 9),
        "edits rewrote untouched comment inside dirty child: {:?}",
        res.edits
    );

    // Wide container scaling: 1,500 keys, 400 updates + 100 inserts in one batch -> zero slab blowup.
    let mut wide = String::from("{\n");
    for i in 0..1500usize {
        if i > 0 {
            wide.push_str(",\n");
        }
        wide.push_str(&format!("  \"k{i}\": {i}"));
    }
    wide.push_str("\n}\n");
    let mut ws = EditSession::parse(wide.as_bytes(), FormatId::Jsonc).unwrap();
    let slab_before = ws.tree().children_slab().len();
    let key_names: Vec<String> = (0..400usize).map(|i| format!("k{}", i * 3)).collect();
    let key_steps: Vec<[EditStep<'_>; 1]> = key_names
        .iter()
        .map(|k| [EditStep::Key(k.as_str())])
        .collect();
    let mut batch_ops: Vec<BatchEditOp<'_>> = key_steps
        .iter()
        .enumerate()
        .map(|(i, p)| BatchEditOp::Set {
            path: p.as_slice(),
            value: ValueSpec::Int((i as i64) * 10 + 1),
        })
        .collect();
    for i in 0..100usize {
        batch_ops.push(BatchEditOp::Insert {
            container: &[],
            pos: Position::Last,
            spec: InsertSpec::Member {
                key: format!("new_{i}"),
                value: ValueSpec::Int(i as i64),
            },
        });
    }
    ws.apply_batch(&batch_ops).unwrap();
    // Epoch-0 child slab did NOT grow by O(K * N) copies; only new synthetic member nodes were added.
    let slab_after = ws.tree().children_slab().len();
    assert!(
        slab_after - slab_before < 1000,
        "child slab blew up: before={slab_before}, after={slab_after}"
    );
    let wres = ws
        .commit(EditOptions {
            verify: true,
            ..Default::default()
        })
        .unwrap();
    assert!(
        wres.edits.len() <= 405,
        "expected minimal per-target edits, got {}",
        wres.edits.len()
    );
    // Untouched siblings (e.g. `k1`, `k2`, `k1498`) must have zero overlapping edits.
    let k1498_pos = wide.find("\"k1498\": 1498").unwrap();
    assert!(
        wres.edits
            .iter()
            .all(|e| e.end <= k1498_pos || e.start >= k1498_pos + 13)
    );
}

#[test]
fn jsonc_trailing_line_comment_insert_nl_and_batch_hoisted_rollback() {
    use stury::ops::edit::BatchEditOp;

    // 1. JSONC/JSON5 replace_raw & ValueSpec::Raw with trailing `//` comment before `,` or `}`.
    for fmt in [FormatId::Jsonc, FormatId::Json5] {
        let mut s = EditSession::parse(br#"{"a": 1, "b": 2}"#, fmt).unwrap();
        s.replace_raw(EditTarget::Path(&[EditStep::Key("a")]), "42 // c")
            .unwrap();
        let out = s.commit(verify_opts()).unwrap();
        assert_eq!(
            core::str::from_utf8(&out.bytes).unwrap(),
            r#"{"a": 42 /* c */, "b": 2}"#
        );

        let mut s2 = EditSession::parse(b"{\n  \"a\": 1,\n  \"b\": 2\n}", fmt).unwrap();
        s2.set(
            EditTarget::Path(&[EditStep::Key("a")]),
            ValueSpec::Raw("42\n// c".into()),
        )
        .unwrap();
        let out2 = s2.commit(verify_opts()).unwrap();
        assert!(
            core::str::from_utf8(&out2.bytes)
                .unwrap()
                .contains("\"b\": 2")
        );

        // Single-line `// a */ b` cannot become `/* ... */` -> LayoutConflict.
        let mut s3 = EditSession::parse(br#"{"a": 1, "b": 2}"#, fmt).unwrap();
        assert_eq!(
            s3.replace_raw(EditTarget::Path(&[EditStep::Key("a")]), "42 // a */ b"),
            Err(EditError::LayoutConflict)
        );

        // Multiline `// a */ b` terminates safely with `\n` before `,`.
        let mut s4 = EditSession::parse(b"{\n  \"a\": 1,\n  \"b\": 2\n}", fmt).unwrap();
        s4.replace_raw(EditTarget::Path(&[EditStep::Key("a")]), "42 // a */ b")
            .unwrap();
        let out4 = s4.commit(verify_opts()).unwrap();
        let txt4 = core::str::from_utf8(&out4.bytes).unwrap();
        assert!(txt4.contains("42 // a */ b\n,"), "{txt4}");
    }

    // 2. JSON insert & move_node when previous item lacked trailing `\n` before `}`.
    let mut s = EditSession::parse(b"{\n  \"a\": 1,\n  \"b\": 2}", FormatId::Jsonc).unwrap();
    s.insert(
        EditTarget::Path(&[]),
        Position::Last,
        InsertSpec::Member {
            key: "c".into(),
            value: ValueSpec::Int(3),
        },
    )
    .unwrap();
    let res = s.commit(verify_opts()).unwrap();
    assert_eq!(
        core::str::from_utf8(&res.bytes).unwrap(),
        "{\n  \"a\": 1,\n  \"b\": 2,\n  \"c\": 3\n}"
    );

    let mut sm = EditSession::parse(
        b"{\n  \"src\": {\n    \"x\": 10,\n    \"y\": 20\n  },\n  \"dst\": {\n    \"a\": 1,\n    \"b\": 2}\n}\n",
        FormatId::Jsonc,
    )
    .unwrap();
    sm.move_node(
        EditTarget::Path(&[EditStep::Key("src"), EditStep::Key("x")]),
        EditTarget::Path(&[EditStep::Key("dst")]),
        Position::Last,
    )
    .unwrap();
    let mres = sm.commit(verify_opts()).unwrap();
    let mtxt = core::str::from_utf8(&mres.bytes).unwrap();
    assert!(mtxt.contains("\"b\": 2,\n    \"x\": 10\n"), "{mtxt}");

    // 3. apply_batch rollback restores pre-existing hoisted_detached comments.
    let mut sb = EditSession::parse(
        b"{\n  // detached comment\n\n  \"a\": 1,\n  \"b\": 2,\n  \"c\": 3\n}\n",
        FormatId::Jsonc,
    )
    .unwrap();
    sb.set_comment_policy(CommentPolicy::PreserveDetached);
    sb.delete(EditTarget::Path(&[EditStep::Key("a")])).unwrap();
    assert_eq!(
        sb.apply_batch(&[
            BatchEditOp::Delete {
                path: &[EditStep::Key("b")],
            },
            BatchEditOp::Set {
                path: &[EditStep::Key("missing")],
                value: ValueSpec::Int(1),
            },
        ]),
        Err(EditError::NotFound)
    );
    let bres = sb
        .commit(EditOptions {
            verify: true,
            comment_policy: CommentPolicy::DeleteAttached,
            ..Default::default()
        })
        .unwrap();
    let btxt = core::str::from_utf8(&bres.bytes).unwrap();
    assert!(
        !btxt.contains("detached comment"),
        "rolled-back batch lost pre-existing hoisted_detached: {btxt}"
    );
}
