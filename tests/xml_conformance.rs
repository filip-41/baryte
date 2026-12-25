//! XML 1.0 writer, namespace scaling, and CST namespace-fixup hardening conformance tests.

#![cfg(all(feature = "cst", feature = "fmt-xml"))]

use stury::formats::xml::cst::project_xml_tape;
use stury::formats::xml::parse_xml_to_tape;
use stury::formats::xml::write::{XmlWriteOptions, XmlWriter};
use stury::model::cst::{CstBuilder, FormatId, SourceBuf, SpanRef, SyntaxKind, TokenKind};
use stury::model::write::{FormatWriter, WriteError, WriteOptions};
use stury::ops::edit::{EditOptions, EditSession, EditStep, EditTarget, Position};

fn write_xml_compact(
    tape: &stury::model::TreeTape<'_>,
    facts: Option<&stury::model::facts::TreeFacts>,
) -> Vec<u8> {
    let mut w = XmlWriter::new(WriteOptions {
        compact: true,
        ..WriteOptions::default()
    })
    .unwrap();
    let mut out = Vec::new();
    w.write_tree(tape, facts, &mut out).unwrap();
    w.finish(&mut out).unwrap();
    out
}

#[test]
fn xml_writer_many_attributes_and_namespaces_linear_scaling() {
    let mut xml = String::from("<root");
    for i in 0..1024 {
        xml.push_str(&format!(" xmlns:p{i}=\"urn:ns:{i}\""));
    }
    for i in 0..1024 {
        xml.push_str(&format!(" p{i}:a=\"{i}\""));
    }
    xml.push_str("><child/></root>");

    let (tape, facts) = parse_xml_to_tape(xml.as_bytes()).expect("parse wide xml");
    let facts = facts.expect("namespace facts");
    let active = facts.namespaces().in_scope_namespaces(1);
    assert!(active.len() >= 1025);
    assert!(facts.namespaces().resolve_in_scope(1, b"p1023").is_some());

    let with_facts = write_xml_compact(&tape, Some(&facts));
    let without_facts = write_xml_compact(&tape, None);
    assert_eq!(with_facts, without_facts);
    let out = String::from_utf8(with_facts).expect("utf8");
    assert!(out.contains("xmlns:p1023=\"urn:ns:1023\""));
    assert!(out.contains("p1023:a=\"1023\""));
}

#[test]
fn xml_writer_doctype_rejects_angle_brackets_bad_pi_and_entity_subsets() {
    let make_doctype_tape = |dt: &'static [u8]| {
        let mut raw = dt.to_vec();
        raw.extend_from_slice(b"<root/>");
        let dt_len = dt.len();
        let src = SourceBuf::from_utf8(raw).expect("utf8");
        let mut b = CstBuilder::new(FormatId::Xml, src);
        b.start_node(SyntaxKind::XML_DOCUMENT, 0, 0).unwrap();
        b.start_node(SyntaxKind::XML_DOCTYPE, 0, 0).unwrap();
        b.push_token(
            TokenKind::DIRECTIVE,
            0,
            SpanRef::source(0, dt_len).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.finish_node().unwrap();
        b.start_node(SyntaxKind::XML_ELEMENT, 0, 0).unwrap();
        b.start_node(SyntaxKind::XML_EMPTY_TAG, 0, 0).unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(dt_len, 1).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::IDENT,
            0,
            SpanRef::source(dt_len + 1, 4).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(dt_len + 5, 2).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.finish_node().unwrap();
        b.finish_node().unwrap();
        b.push_token(
            TokenKind::EOF,
            0,
            SpanRef::source(dt_len + 7, 0).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.finish_node().unwrap();
        b.finish().unwrap()
    };

    for bad in [
        b"<!DOCTYPE root <injected>".as_slice(),
        b"<!DOCTYPE root ]>",
        b"<!DOCTYPE root [ <!ENTITY x \"y\"> ]>",
        b"<!DOCTYPE root [ ><injected/> ]>",
        b"<!DOCTYPE root [ %pe; ]>",
        b"<!DOCTYPE root [ <!ELEMENT a ANY> ]>",
        b"<!DOCTYPE root [ <unclosed ]>",
        b"<!DOCTYPE root [ <?xml version=\"1.0\"?> ]>",
        b"<!DOCTYPE root [ <?1bad data?> ]>",
    ] {
        let tree = make_doctype_tape(bad);
        let (tape, facts, _) = project_xml_tape(&tree).expect("project");
        let mut writer = XmlWriter::with_options(XmlWriteOptions::default()).unwrap();
        let mut out = Vec::new();
        assert!(
            matches!(
                writer.write_tree(&tape, facts.as_ref(), &mut out),
                Err(WriteError::UnsupportedValue(_))
            ),
            "expected bad DOCTYPE rejection for {:?}",
            String::from_utf8_lossy(bad)
        );
    }

    for good in [
        b"<!DOCTYPE root [ <!-- ok --> ]>".as_slice(),
        b"<!DOCTYPE root [ <?valid-pi payload?> ]>",
    ] {
        let tree = make_doctype_tape(good);
        let (tape, facts, _) = project_xml_tape(&tree).expect("project");
        let mut writer = XmlWriter::with_options(XmlWriteOptions::default()).unwrap();
        let mut out = Vec::new();
        writer
            .write_tree(&tape, facts.as_ref(), &mut out)
            .expect("valid DOCTYPE accepted");
    }
}

#[test]
fn xml_cst_move_with_many_local_namespaces_linear_scaling() {
    let mut xml = String::from("<root><src xmlns:outer=\"urn:outer\"><item");
    for i in 0..256 {
        xml.push_str(&format!(" xmlns:p{i}=\"urn:local:{i}\""));
    }
    xml.push_str(" outer:k=\"1\" p255:v=\"2\"/></src><dst/></root>");

    let mut sess = EditSession::parse(xml.as_bytes(), FormatId::Xml).expect("parse");
    sess.move_node(
        EditTarget::Path(&[
            EditStep::Key("root"),
            EditStep::Key("src"),
            EditStep::Key("item"),
        ]),
        EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("dst")]),
        Position::Last,
    )
    .expect("move");
    let committed = sess.commit(EditOptions::default()).expect("commit");
    let out = String::from_utf8(committed.bytes).expect("utf8");
    assert!(out.contains("xmlns:outer=\"urn:outer\""));
    assert!(out.contains("outer:k=\"1\""));
}

#[test]
fn xml_direct_tape_swar_and_leaf_element_edge_cases_match_cst() {
    use stury::formats::xml::cst::{parse_xml_cst, project_xml_tape};
    use stury::formats::xml::parse_xml_to_tape;

    let valid: &[&[u8]] = &[
        // Boundary lengths (7, 8, 9, 16, 32) across SWAR chunks in text & attrs
        b"<r a=\"1234567\" b=\"12345678\" c=\"123456789\" d=\"0123456789abcdef0123456789abcdef\"><t>1234567</t><u/><i>12345678</i><j>123456789</j><k>0123456789abcdef0123456789abcdef</k></r>",
        // Opposite quotes inside attrs + `]` allowed in text + entity/UTF-8 after >=8B ASCII
        b"<r a=\"12345678'ok'\" b='12345678\"ok\"' c=\"12345678&amp;tail\" d=\"12345678\xC3\xA9\"><t>12345678]ok]1</t><t>12345678&lt;ref</t><t>12345678\xE6\x97\xA5</t><t>12345678\x7F</t></r>",
        // Leaf-element fast-path fallbacks: child markup, comment, CDATA, entity, leading newline
        b"<r><t>plain_lead<b>child</b></t><t>plain_lead<!--c-->more</t><t>plain_lead<![CDATA[cd]]>more</t><t>plain_lead\r\nnext</t><t>\n  indented</t></r>",
    ];
    for &xml in valid {
        let (direct, dfacts) = parse_xml_to_tape(xml).expect("direct parse");
        let cst = parse_xml_cst(SourceBuf::from_utf8(xml.to_vec()).unwrap()).expect("cst parse");
        let (projected, pfacts, _) = project_xml_tape(&cst).expect("project");
        assert_eq!(direct.nodes().len(), projected.nodes().len());
        for (i, (&dn, &pn)) in direct
            .nodes()
            .iter()
            .zip(projected.nodes().iter())
            .enumerate()
        {
            assert_eq!(
                (
                    dn.kind(),
                    dn.role(),
                    dn.flags(),
                    dn.n(),
                    dn.ns_id(),
                    dn.name_hash16()
                ),
                (
                    pn.kind(),
                    pn.role(),
                    pn.flags(),
                    pn.n(),
                    pn.ns_id(),
                    pn.name_hash16()
                ),
                "node {i} mismatch"
            );
            assert_eq!(direct.raw_bytes(dn), projected.raw_bytes(pn));
        }
        assert_eq!(dfacts, pfacts);
    }

    let invalid: &[&[u8]] = &[
        b"<r a=\"0123456789<bad\"/>",
        b"<r a=\"0123456789\x01bad\"/>",
        b"<r><t>0123456789]]>bad</t></r>",
        b"<r><t>0123456789\x00bad</t></r>",
        b"<r><t>0123456789\xFF\xFE</t></r>",
        b"<r><t>plain_text</wrong></r>",
    ];
    for &xml in invalid {
        assert!(
            parse_xml_to_tape(xml).is_err(),
            "expected error for {:?}",
            String::from_utf8_lossy(xml)
        );
    }
}
