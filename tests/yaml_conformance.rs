//! YAML 1.2 projection budgets, CST unshare/depth limits, parser lookahead, and writer hardening.

#![cfg(all(feature = "cst", feature = "fmt-yaml", feature = "fmt-xml"))]

use stury::formats::xml::parse_xml_to_tape;
use stury::formats::yaml::cst::{
    DuplicateKeyPolicy, YamlProjectionLimits, parse_yaml_cst,
    project_yaml_document_tape_with_limits, project_yaml_tape,
};
use stury::formats::yaml::write::{YamlWriteOptions, YamlWriter};
use stury::model::NodeKind;
use stury::model::cst::tree::{TriviaKind, TriviaPiece};
use stury::model::cst::{
    CstBuilder, CstLimitError, FormatId, SourceBuf, SpanRef, SyntaxKind, TokenKind,
};
use stury::model::write::{FormatWriter, WriteError, WriteOptions};
use stury::ops::edit::{
    EditError, EditOptions, EditSession, EditStep, EditTarget, FactEdit, InsertSpec, Position,
    ValueSpec,
};

fn write_yaml_default(
    tape: &stury::model::TreeTape<'_>,
    facts: Option<&stury::model::facts::TreeFacts>,
) -> Result<Vec<u8>, WriteError> {
    let mut w = YamlWriter::new(WriteOptions::default())?;
    let mut out = Vec::new();
    w.write_tree(tape, facts, &mut out)?;
    w.finish(&mut out)?;
    Ok(out)
}

#[test]
fn yaml_aliased_complex_key_and_merge_budget_enforced() {
    let big_elem = "x".repeat(4096);
    let mut doc = format!("base: &k [{big_elem}, {big_elem}]\n");
    for i in 0..40 {
        doc.push_str(&format!("m{i}:\n  *k : {i}\n"));
    }
    let tree = parse_yaml_cst(SourceBuf::from_utf8(doc.into_bytes()).unwrap()).expect("parse");
    let tight = YamlProjectionLimits {
        max_alias_bytes: 32 * 1024,
        ..YamlProjectionLimits::default()
    };
    let err = project_yaml_document_tape_with_limits(&tree, 0, DuplicateKeyPolicy::Last, tight)
        .expect_err("aliased complex key must respect alias byte budget");
    assert_eq!(err, EditError::Limit(CstLimitError::NodeLimitExceeded));

    // Merge key referencing aliased complex key also charges expansion budget.
    let mut merge_doc = format!("a: &k [{big_elem}, {big_elem}]\nb: &m\n  *k : 1\n");
    for i in 0..20 {
        merge_doc.push_str(&format!("c{i}:\n  <<: *m\n"));
    }
    let mtree =
        parse_yaml_cst(SourceBuf::from_utf8(merge_doc.into_bytes()).unwrap()).expect("parse");
    let merr = project_yaml_document_tape_with_limits(&mtree, 0, DuplicateKeyPolicy::Last, tight)
        .expect_err("merged complex key must respect alias byte budget");
    assert_eq!(merr, EditError::Limit(CstLimitError::NodeLimitExceeded));
}

#[test]
fn yaml_long_radix_literal_stays_string_without_quadratic_conversion() {
    let hex = format!("v: 0x{}\n", "f".repeat(32_768));
    let tree = parse_yaml_cst(SourceBuf::from_utf8(hex.into_bytes()).unwrap()).expect("parse");
    let (tape, _, _) = project_yaml_tape(&tree).expect("project");
    assert_eq!(tape.nodes()[2].kind(), Some(NodeKind::String));
}

#[test]
fn yaml_unshare_clone_budget_caps_multiplicative_alias_expansion() {
    // Nested anchored ancestors each aliased twice by their parent multiply size by 2^N on unshare.
    let levels = 15usize;
    let mut doc = String::new();
    for d in 0..levels {
        let ind = "  ".repeat(d);
        doc.push_str(&format!("{ind}n: &a{d}\n"));
    }
    let leaf_ind = "  ".repeat(levels);
    doc.push_str(&format!("{leaf_ind}leaf: [1, 2, 3, 4]\n"));
    for d in (0..levels).rev() {
        let ind = "  ".repeat(d);
        doc.push_str(&format!("{ind}u{d}: [*a{d}, *a{d}]\n"));
    }
    let mut sess = EditSession::parse(doc.as_bytes(), FormatId::Yaml).expect("parse");
    sess.set_edit_anchors(true);
    let path: Vec<EditStep<'_>> = std::iter::repeat_n(EditStep::Key("n"), levels)
        .chain([EditStep::Key("leaf"), EditStep::Index(0)])
        .collect();
    let err = sess
        .set(EditTarget::Path(&path), ValueSpec::Int(99))
        .expect_err("exponential unshare must hit clone budget");
    assert_eq!(err, EditError::Limit(CstLimitError::NodeLimitExceeded));
}

#[test]
fn yaml_writer_many_anchors_aliases_and_xml_element_tags_linear_scaling() {
    let mut doc = String::new();
    for i in 0..512 {
        doc.push_str(&format!("k{i}: &a{i} v{i}\n"));
    }
    for i in 0..512 {
        doc.push_str(&format!("r{i}: *a{i}\n"));
    }
    let tree = parse_yaml_cst(SourceBuf::from_utf8(doc.into_bytes()).unwrap()).expect("parse");
    let (tape, facts, _) = project_yaml_tape(&tree).expect("project");
    let out = write_yaml_default(&tape, facts.as_ref()).expect("write yaml");
    let text = String::from_utf8(out).expect("utf8");
    assert!(text.contains("&a511"));
    assert!(text.contains("*a511"));

    // XML element with >16 distinct child tags groups via indexed map cleanly.
    let mut xml = String::from("<root>");
    for i in 0..64 {
        xml.push_str(&format!("<tag_{i}>v</tag_{i}>"));
    }
    xml.push_str("</root>");
    let (xml_tape, _) = parse_xml_to_tape(xml.as_bytes()).expect("xml tape");
    let yml = write_yaml_default(&xml_tape, None).expect("xml to yaml");
    let yml_str = String::from_utf8(yml).expect("utf8");
    assert!(yml_str.contains("tag_63: v"));
}

#[test]
fn yaml_deep_flow_lookahead_with_comments_and_nested_mappings_linear_scaling() {
    // Nested flow sequence with `# ]]]` comments inside must not misbalance lookahead.
    let mut flow = String::new();
    for _ in 0..80 {
        flow.push('[');
    }
    flow.push_str(" # ]]]]]]]]\n 1");
    for _ in 0..80 {
        flow.push(']');
    }
    flow.push('\n');
    let tree = parse_yaml_cst(SourceBuf::from_utf8(flow.into_bytes()).unwrap()).expect("parse");
    let (tape, _, _) = project_yaml_tape(&tree).expect("project");
    assert!(!tape.nodes().is_empty());

    // Deeply nested block mappings without alias keys project linearly.
    let mut nested = String::new();
    for d in 0..90 {
        nested.push_str(&"  ".repeat(d));
        nested.push_str("k:\n");
    }
    nested.push_str(&"  ".repeat(90));
    nested.push_str("leaf: 1\n");
    let ntree = parse_yaml_cst(SourceBuf::from_utf8(nested.into_bytes()).unwrap()).expect("parse");
    let (ntape, _, _) = project_yaml_tape(&ntree).expect("project nested");
    assert!(!ntape.nodes().is_empty());
}

#[test]
fn yaml_writer_comment_validation_edit_depth_cap_reorder_and_unicode_anchors() {
    // YamlWriter rejects forbidden control chars / Unicode line breaks in comments.
    for bad_comment in ["# bad\x00nul", "# line\u{2028}sep", "# nel\u{0085}char"] {
        let mut raw = bad_comment.as_bytes().to_vec();
        let c_hi = raw.len();
        raw.extend_from_slice(b"\nok\n");
        let src = SourceBuf::from_utf8(raw).expect("utf8");
        let mut b = CstBuilder::new(FormatId::Yaml, src);
        b.start_node(SyntaxKind::ROOT, 0, 0).unwrap();
        b.start_node(SyntaxKind::YAML_DOCUMENT, 0, 0).unwrap();
        b.start_node(SyntaxKind::SCALAR, 0, 0).unwrap();
        let mut lead = Vec::new();
        TriviaPiece::push_split(&mut lead, TriviaKind::LineComment, false, 0, c_hi).unwrap();
        TriviaPiece::push_split(&mut lead, TriviaKind::Newline, false, c_hi, 1).unwrap();
        b.push_token(
            TokenKind::STRING,
            0,
            SpanRef::source(c_hi + 1, 2).unwrap(),
            &lead,
            &[],
        )
        .unwrap();
        b.finish_node().unwrap();
        b.finish_node().unwrap();
        b.push_token(
            TokenKind::EOF,
            0,
            SpanRef::source(c_hi + 4, 0).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.finish_node().unwrap();
        let tree = b.finish().unwrap();
        let (tape, facts, _) = project_yaml_tape(&tree).expect("project");
        let mut w = YamlWriter::with_options(YamlWriteOptions::default()).unwrap();
        let mut out = Vec::new();
        assert!(matches!(
            w.write_tree(&tape, facts.as_ref(), &mut out),
            Err(WriteError::UnsupportedValue(_))
        ));
    }

    // CST edit enforces cumulative depth <= DEFAULT_YAML_MAX_DEPTH (128).
    let mut deep = String::new();
    for d in 0..100 {
        deep.push_str(&"  ".repeat(d));
        deep.push_str("a:\n");
    }
    deep.push_str(&"  ".repeat(100));
    deep.push_str("leaf: 1\n");
    let mut sess = EditSession::parse(deep.as_bytes(), FormatId::Yaml).expect("parse");
    let path: Vec<EditStep<'_>> = std::iter::repeat_n(EditStep::Key("a"), 100)
        .chain(std::iter::once(EditStep::Key("leaf")))
        .collect();
    let mut nested_val = ValueSpec::Int(1);
    for _ in 0..40 {
        nested_val = ValueSpec::Array(vec![nested_val]);
    }
    assert_eq!(
        sess.set(EditTarget::Path(&path), nested_val),
        Err(EditError::Limit(CstLimitError::NodeLimitExceeded))
    );

    // Reorder preserves fast O(N log N) anchor ordering checks.
    let mut reord = String::new();
    for i in 0..128 {
        reord.push_str(&format!("k{i}: &a{i} {i}\n"));
    }
    reord.push_str("use: *a0\n");
    let mut rsess = EditSession::parse(reord.as_bytes(), FormatId::Yaml).expect("parse");
    let mut bad_order: Vec<usize> = (0..129).collect();
    bad_order.swap(0, 128);
    assert_eq!(
        rsess.reorder(EditTarget::Path(&[]), &bad_order),
        Err(EditError::AliasUnshare)
    );

    // Unicode line breaks / BOM rejected in YAML anchor names consistently.
    let mut asess = EditSession::parse(b"k: 1\n", FormatId::Yaml).unwrap();
    for bad_anchor in ["a\u{0085}b", "a\u{2028}b", "a\u{2029}b", "a\u{FEFF}b"] {
        assert_eq!(
            asess.set_fact(
                EditTarget::Path(&[EditStep::Key("k")]),
                FactEdit::YamlAnchor(String::from(bad_anchor)),
            ),
            Err(EditError::BadName)
        );
    }

    // Insert deep value also checked against depth cap.
    let mut isess = EditSession::parse(b"a: {}\n", FormatId::Yaml).unwrap();
    let mut deep_spec = ValueSpec::Int(1);
    for _ in 0..130 {
        deep_spec = ValueSpec::Array(vec![deep_spec]);
    }
    assert_eq!(
        isess.insert(
            EditTarget::Path(&[EditStep::Key("a")]),
            Position::Last,
            InsertSpec::Member {
                key: String::from("deep"),
                value: deep_spec,
            },
        ),
        Err(EditError::Limit(CstLimitError::NodeLimitExceeded))
    );
    let _ = EditOptions::default();
}

#[test]
fn yaml_complex_key_anchors_consistent_between_dedup_and_projection() {
    use stury::formats::yaml::cst::project_yaml_tape_with_policy;

    // 1. Anchor on a complex key resolves identically in mapping dedup and alias emission.
    let same_key = b"? &k [1, 2]\n: first\n*k : second\n";
    let tree = parse_yaml_cst(SourceBuf::from_utf8(same_key.to_vec()).unwrap()).expect("parse");

    let (all_tape, _, _) =
        project_yaml_tape_with_policy(&tree, DuplicateKeyPolicy::All).expect("all policy");
    assert_eq!(all_tape.container_len(0), Some(2));

    let (last_tape, _, _) =
        project_yaml_tape_with_policy(&tree, DuplicateKeyPolicy::Last).expect("last policy");
    assert_eq!(last_tape.container_len(0), Some(1));
    assert_eq!(
        last_tape.raw_bytes(last_tape.nodes()[2]),
        Some(b"second".as_slice())
    );

    let (first_tape, _, _) =
        project_yaml_tape_with_policy(&tree, DuplicateKeyPolicy::First).expect("first policy");
    assert_eq!(first_tape.container_len(0), Some(1));
    assert_eq!(
        first_tape.raw_bytes(first_tape.nodes()[2]),
        Some(b"first".as_slice())
    );

    assert_eq!(
        project_yaml_tape_with_policy(&tree, DuplicateKeyPolicy::Refuse).unwrap_err(),
        EditError::SyntaxError
    );

    // 2. Redefined anchor nested inside a complex key overrides earlier anchor in both dedup and emission.
    let no_dup = b"a: &x old\nold: 0\n? [&x new]\n: 1\n*x : 2\n";
    let nd_tree = parse_yaml_cst(SourceBuf::from_utf8(no_dup.to_vec()).unwrap()).expect("parse");
    let (nd_tape, _, _) =
        project_yaml_tape_with_policy(&nd_tree, DuplicateKeyPolicy::Refuse).expect("no collision");
    assert_eq!(nd_tape.container_len(0), Some(4));
    let last_key = nd_tape.raw_bytes(nd_tape.nodes()[7]);
    assert_eq!(last_key, Some(b"new".as_slice()));

    let with_dup = b"a: &x old\nnew: 0\n? [&x new]\n: 1\n*x : 2\n";
    let wd_tree = parse_yaml_cst(SourceBuf::from_utf8(with_dup.to_vec()).unwrap()).expect("parse");
    assert_eq!(
        project_yaml_tape_with_policy(&wd_tree, DuplicateKeyPolicy::Refuse).unwrap_err(),
        EditError::SyntaxError
    );

    // 3. Value alias after a complex key resolves to the nested complex-key anchor.
    let val_ref = b"? [&x inner_val]\n: 1\nafter: *x\n";
    let vr_tree = parse_yaml_cst(SourceBuf::from_utf8(val_ref.to_vec()).unwrap()).expect("parse");
    let (vr_tape, _, _) = project_yaml_tape(&vr_tree).expect("project value alias");
    assert_eq!(
        vr_tape.raw_bytes(vr_tape.nodes()[4]),
        Some(b"inner_val".as_slice())
    );
}

#[test]
fn yaml_cst_large_merge_and_multi_anchor_unshare_linear_scaling() {
    // 1. Expanding a wide merge key when deleting an overridden entry deduplicates keys linearly.
    let mut merge_doc = String::from("base: &b\n");
    for i in 0..256 {
        merge_doc.push_str(&format!("  k{i}: {i}\n"));
    }
    merge_doc.push_str("child:\n  <<: *b\n");
    for i in 0..128 {
        merge_doc.push_str(&format!("  k{i}: override_{i}\n"));
    }
    let mut sess = EditSession::parse(merge_doc.as_bytes(), FormatId::Yaml).expect("parse");
    sess.set_edit_anchors(true);
    sess.delete(EditTarget::Path(&[
        EditStep::Key("child"),
        EditStep::Key("k0"),
    ]))
    .expect("delete overridden merge key");
    let unshare_opts = EditOptions {
        verify: true,
        edit_anchors: true,
        ..EditOptions::default()
    };
    let committed = sess.commit(unshare_opts).expect("commit");
    let tree = parse_yaml_cst(SourceBuf::from_utf8(committed.bytes).unwrap()).expect("reparse");
    let (tape, _, _) = project_yaml_tape(&tree).expect("project");
    assert!(!tape.nodes().is_empty());

    // 2. Deleting a mapping containing many anchored entries + key/value cross-reference unshares cleanly.
    let mut doc = String::from("victim:\n  &kref kname: &vref\n    ref: *kref\n");
    for i in 0..128 {
        doc.push_str(&format!("  m{i}: &a{i} {i}\n"));
    }
    doc.push_str("keep_v: *vref\n");
    for i in 0..128 {
        doc.push_str(&format!("u{i}: *a{i}\n"));
    }
    let mut dsess = EditSession::parse(doc.as_bytes(), FormatId::Yaml).expect("parse");
    dsess.set_edit_anchors(true);
    dsess
        .delete(EditTarget::Path(&[EditStep::Key("victim")]))
        .expect("delete victim");
    let dcommit = dsess.commit(unshare_opts).expect("commit");
    let dtext = String::from_utf8(dcommit.bytes.clone()).expect("utf8");
    assert!(
        !dtext.contains("*kref"),
        "dangling key alias remained:\n{dtext}"
    );
    assert!(
        !dtext.contains("*vref"),
        "dangling val alias remained:\n{dtext}"
    );
    let dtree = parse_yaml_cst(SourceBuf::from_utf8(dcommit.bytes).unwrap()).expect("reparse");
    let (dtape, _, _) = project_yaml_tape(&dtree).expect("project after unshare");
    assert!(!dtape.nodes().is_empty());
}
