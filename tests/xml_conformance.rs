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
