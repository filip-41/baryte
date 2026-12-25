//! XML 1.0 + Namespaces lossless CST conformance, W3C Namespaces validation, repeated-element
//! virtual arrays, mandatory namespace fixup pass, 4-zone comments, and XML-to-JSON conversion
//! test suite.

#![cfg(all(feature = "cst", feature = "fmt-xml"))]

use stury::formats::xml::cst::{
    MAX_XML_DEPTH, convert_xml_to_json, parse_xml_cst, parse_xml_cst_with_depth, project_xml_tape,
    xml_tape_to_json_bytes,
};
use stury::model::cst::{
    CommentPolicy, CstBuilder, CstLimitError, FormatId, SourceBuf, SourceEncoding, SpanRef,
    SyntaxKind, TapeProvenance, TokenKind, apply_edits,
};
use stury::model::facts::{FactKind, FactMask};
use stury::model::{NodeKind, NodeRole, node_flags as tape_flags};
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

/// Returns the raw/decoded UTF-8 text of a markup or string node at `idx`.
fn node_text(tape: &stury::model::TreeTape<'_>, idx: usize) -> String {
    let n = tape.nodes()[idx];
    if n.kind() == Some(NodeKind::String) {
        let mut buf = Vec::new();
        assert!(matches!(tape.decode_string(n, &mut buf), Some(Ok(()))));
        String::from_utf8(buf).unwrap()
    } else {
        String::from_utf8(tape.raw_bytes(n).unwrap().to_vec()).unwrap()
    }
}

/// Locates the root `Element` index inside a `Document`-wrapped XML `TreeTape`.
fn doc_root_elem(tape: &stury::model::TreeTape<'_>) -> usize {
    assert_eq!(tape.nodes()[0].kind(), Some(NodeKind::Document));
    let len = tape.container_len(0).unwrap();
    let mut cur = 1usize;
    for _ in 0..len {
        if tape.nodes()[cur].role() == Some(NodeRole::Key) {
            cur += 2;
            continue;
        }
        if tape.nodes()[cur].kind() == Some(NodeKind::Element) {
            return cur;
        }
        cur += 1;
    }
    panic!("Document tape missing root Element");
}

/// Returns direct ordered child `(NodeKind, index)` items of `Document` at index 0.
fn doc_children(tape: &stury::model::TreeTape<'_>) -> Vec<(NodeKind, usize)> {
    assert_eq!(tape.nodes()[0].kind(), Some(NodeKind::Document));
    let len = tape.container_len(0).unwrap();
    let mut cur = 1usize;
    let mut out = Vec::new();
    for _ in 0..len {
        if tape.nodes()[cur].role() == Some(NodeRole::Key) {
            let val_idx = cur + 1;
            out.push((tape.nodes()[val_idx].kind().unwrap(), val_idx));
            cur += 2;
            continue;
        }
        let k = tape.nodes()[cur].kind().unwrap();
        out.push((k, cur));
        cur = if tape.nodes()[cur].is_container() {
            cur + tape.nodes()[cur].n() as usize
        } else {
            cur + 1
        };
    }
    out
}

/// Returns direct child element indices (with tag name) inside an `Element` at `elem_idx`
/// in exact document order.
fn elem_child_elements(tape: &stury::model::TreeTape<'_>, elem_idx: usize) -> Vec<(String, usize)> {
    assert_eq!(tape.nodes()[elem_idx].kind(), Some(NodeKind::Element));
    let len = tape.container_len(elem_idx as u32).unwrap();
    let mut cur = elem_idx + 2; // skip Element + tag-name String(Key)
    let mut out = Vec::new();
    for _ in 0..len {
        if tape.nodes()[cur].role() == Some(NodeRole::Key) {
            cur += 2; // (Key, Attr) or (Key, Pi)
            continue;
        }
        if tape.nodes()[cur].kind() == Some(NodeKind::Element) {
            out.push((node_text(tape, cur + 1), cur));
            cur += tape.nodes()[cur].n() as usize;
        } else {
            cur += 1;
        }
    }
    out
}

/// Finds the first direct child `Element` named `tag` inside `elem_idx`.
fn find_child_elem(tape: &stury::model::TreeTape<'_>, elem_idx: usize, tag: &str) -> Option<usize> {
    elem_child_elements(tape, elem_idx)
        .into_iter()
        .find_map(|(name, idx)| (name == tag).then_some(idx))
}

/// Collects direct ordered content items (`Element`, `Text`, `Comment`, `Pi`) inside `elem_idx`
/// (skipping `(Key, Attr)` attribute pairs).
fn elem_content_nodes(
    tape: &stury::model::TreeTape<'_>,
    elem_idx: usize,
) -> Vec<(NodeKind, usize)> {
    assert_eq!(tape.nodes()[elem_idx].kind(), Some(NodeKind::Element));
    let len = tape.container_len(elem_idx as u32).unwrap();
    let mut cur = elem_idx + 2;
    let mut out = Vec::new();
    for _ in 0..len {
        if tape.nodes()[cur].role() == Some(NodeRole::Key) {
            let val_idx = cur + 1;
            let vk = tape.nodes()[val_idx].kind().unwrap();
            if vk == NodeKind::Pi {
                out.push((vk, val_idx));
            }
            cur += 2;
            continue;
        }
        let k = tape.nodes()[cur].kind().unwrap();
        out.push((k, cur));
        cur = if tape.nodes()[cur].is_container() {
            cur + tape.nodes()[cur].n() as usize
        } else {
            cur + 1
        };
    }
    out
}

#[test]
fn lossless_roundtrip_real_world_xml_bom_crlf_pis_cdata_comments_entities() {
    let maven_pom = "\
<?xml version=\"1.0\" encoding=\"UTF-8\"?>
<?xml-stylesheet type=\"text/xsl\" href=\"pom.xsl\"?>
<!-- Project Object Model -->
<project xmlns=\"http://maven.apache.org/POM/4.0.0\"
         xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\"> <!-- banner -->
  <modelVersion>4.0.0</modelVersion>
  <groupId>org.example</groupId>
  <artifactId>demo</artifactId>

  <!-- detached section -->

  <!-- attached deps -->
  <dependencies>
    <dependency scope='compile'>
      <groupId>io.stury</groupId>
      <artifactId>core</artifactId>
      <version>1.0.0</version>
    </dependency> <!-- first dep -->
    <dependency scope=\"test\">
      <groupId>junit</groupId>
      <artifactId>junit</artifactId>
      <optional />
    </dependency>
  </dependencies>
  <description>A &lt; B &amp; C &gt; &quot;D&quot; &apos;E&apos; &#65; &#x42; &#x1F600;</description>
  <!-- footer comment -->
</project>
<!-- epilog comment -->
<?epilog-pi done?>
";

    let svg = "\u{FEFF}<?xml version='1.0' encoding='UTF-8' standalone='yes'?>\r\n\
<svg xmlns=\"http://www.w3.org/2000/svg\" xmlns:xlink='http://www.w3.org/1999/xlink' viewBox=\"0 0 100 100\">\r\n\
  <style><![CDATA[rect { fill: #f00; /* a < b & c > d */ }]]></style>\r\n\
  <rect x='0' y='0' width='10' height='10'/>\r\n\
  <path d=\"M0 0 L10 10\" xlink:href=\"#r\" />\r\n\
  <text xml:space=\"preserve\">  kept   spaces  </text>\r\n\
</svg>\r\n";

    let soap_mixed = "\
<soap:Envelope xmlns:soap=\"http://schemas.xmlsoap.org/soap/envelope/\" xmlns:m=\"http://example.org/ns\">
  <soap:Header/>
  <soap:Body>
    <m:Note xml:lang=\"en\">Hello <b>world</b> and <i>friends</i>!</m:Note>
    <m:Split>hel<!-- mid -->lo</m:Split>
  </soap:Body>
</soap:Envelope>
";

    for (label, raw) in [
        ("maven_pom", maven_pom),
        ("svg_bom_crlf", svg),
        ("soap_mixed", soap_mixed),
    ] {
        let mut sess = EditSession::parse(raw.as_bytes(), FormatId::Xml)
            .unwrap_or_else(|e| panic!("{label} parse failed: {e:?}"));
        assert!(sess.tree().is_clean(), "{label} should start clean");
        assert_eq!(sess.tree().render(), raw.as_bytes(), "{label} round-trip");
        let res = sess.commit(verify_opts()).expect("verify clean commit");
        assert_eq!(res.bytes, raw.as_bytes());
        assert!(res.edits.is_empty());
    }
}

#[test]
fn security_and_w3c_xml_well_formedness_rejections() {
    let invalid_cases: &[(&str, &str)] = &[
        (
            "doctype_xxe",
            "<!DOCTYPE foo [<!ENTITY xxe SYSTEM \"file:///etc/passwd\">]><a/>",
        ),
        ("doctype_simple", "<!DOCTYPE html><html/>"),
        ("entity_decl", "<!ENTITY a \"b\"><root/>"),
        ("doctype_inside_elem", "<root><!DOCTYPE x></root>"),
        ("mismatched_tags", "<a><b></a></b>"),
        ("unclosed_tag", "<a><b>"),
        ("extra_close_tag", "<a/></a>"),
        ("unclosed_comment", "<a><!-- oops</a>"),
        ("double_dash_in_comment", "<a><!-- bad -- comment --></a>"),
        ("triple_dash_end_comment", "<a><!-- bad ---></a>"),
        ("short_comment", "<a><!---></a>"),
        ("unclosed_cdata", "<a><![CDATA[oops</a>"),
        ("cdata_in_prolog", "<![CDATA[hi]]><a/>"),
        ("cdata_end_in_text", "<a>bad ]]> text</a>"),
        ("unclosed_pi", "<?pi oops<a/>"),
        ("pi_reserved_xml_upper", "<?XML version=\"1.0\"?><a/>"),
        ("pi_with_colon", "<?a:b data?><a/>"),
        ("ws_before_xmldecl", " <?xml version=\"1.0\"?><a/>"),
        ("bad_xmldecl_version", "<?xml version=\"2.0\"?><a/>"),
        (
            "bom_non_utf8_decl",
            "\u{FEFF}<?xml version=\"1.0\" encoding=\"ISO-8859-1\"?><a/>",
        ),
        (
            "bom_utf16_decl",
            "\u{FEFF}<?xml version=\"1.0\" encoding=\"UTF-16\"?><a/>",
        ),
        ("empty_doc", "   \n  "),
        ("comments_only", "<!-- no root -->"),
        ("two_roots", "<a/><b/>"),
        ("trailing_text", "<a/>trailing"),
        ("bad_elem_name_digit", "<1a/>"),
        ("bad_elem_qname_multi_colon", "<a:b:c/>"),
        ("bad_elem_qname_leading_colon", "<:a/>"),
        ("bad_elem_qname_trailing_colon", "<a:/>"),
        ("missing_ws_between_attrs", "<a x=\"1\"y=\"2\"/>"),
        ("lt_in_attr", "<a x=\"1<2\"/>"),
        ("unknown_entity", "<a>&nbsp;</a>"),
        ("nul_char_ref", "<a>&#0;</a>"),
        ("ctrl_char_ref", "<a>&#x0B;</a>"),
        ("surrogate_char_ref", "<a>&#xD800;</a>"),
        ("uppercase_hex_ref", "<a>&#X41;</a>"),
        ("raw_dup_attr", "<a x=\"1\" x=\"2\"/>"),
        (
            "raw_dup_xmlns",
            "<a xmlns:p=\"http://a\" xmlns:p=\"http://b\"/>",
        ),
    ];

    for &(name, src) in invalid_cases {
        let res = parse_xml_cst(SourceBuf::from_utf8(src.as_bytes().to_vec()).unwrap());
        assert_eq!(
            res.err(),
            Some(EditError::SyntaxError),
            "case `{name}` should fail with SyntaxError"
        );
    }

    // UTF-8 BOM via `parse_encoded` paired with non-UTF-8 encoding declaration must also fail.
    let bom_raw = b"\xEF\xBB\xBF<?xml version=\"1.0\" encoding=\"ISO-8859-1\"?><a/>";
    assert_eq!(
        EditSession::parse_encoded(bom_raw, None, FormatId::Xml).err(),
        Some(EditError::SyntaxError)
    );

    // Depth cap: MAX_XML_DEPTH (256) succeeds; MAX_XML_DEPTH + 1 (257) fails.
    let make_nested = |depth: usize| {
        let mut s = String::new();
        for _ in 0..depth - 1 {
            s.push_str("<e>");
        }
        s.push_str("<e/>");
        for _ in 0..depth - 1 {
            s.push_str("</e>");
        }
        s
    };
    let ok_256 = make_nested(MAX_XML_DEPTH);
    let tree_256 = parse_xml_cst(SourceBuf::from_utf8(ok_256.into_bytes()).unwrap()).unwrap();
    let (tape_256, _, _) = project_xml_tape(&tree_256).unwrap();
    assert!(!tape_256.nodes().is_empty());

    let fail_257 = make_nested(MAX_XML_DEPTH + 1);
    assert_eq!(
        parse_xml_cst(SourceBuf::from_utf8(fail_257.into_bytes()).unwrap()).err(),
        Some(EditError::Limit(CstLimitError::NodeLimitExceeded))
    );
}

#[test]
fn w3c_namespaces_1_0_rules_and_defaulting_asymmetry() {
    // Valid: built-in `xml` prefix, explicit `xmlns:xml` with canonical URI, default `xmlns=""`
    // undeclaration, and §6.2 element-vs-attribute defaulting asymmetry.
    let valid_cases = [
        "<good xmlns=\"http://u\" xmlns:a=\"http://u\" x=\"1\" a:x=\"2\"/>",
        "<root xml:lang=\"en\" xml:space=\"preserve\"><child xmlns=\"\"/></root>",
        "<root xmlns:xml=\"http://www.w3.org/XML/1998/namespace\" xml:id=\"i1\"/>",
        "<a:root xmlns:a=\"http://a\" a:k=\"1\"/>",
    ];
    for src in valid_cases {
        let tree = parse_xml_cst(SourceBuf::from_utf8(src.as_bytes().to_vec()).unwrap())
            .unwrap_or_else(|e| panic!("expected valid NS XML `{src}`, got {e:?}"));
        assert_eq!(tree.render(), src.as_bytes());
    }

    // Invalid W3C Namespaces 1.0 cases.
    let invalid_ns_cases = [
        (
            "redeclare_xmlns_prefix",
            "<a xmlns:xmlns=\"http://www.w3.org/2000/xmlns/\"/>",
        ),
        ("xmlns_prefix_on_elem", "<xmlns:a/>"),
        ("empty_xmlns_prefix", "<a xmlns:=\"http://p\"/>"),
        (
            "xml_wrong_uri",
            "<a xmlns:xml=\"http://example.org/wrong\"/>",
        ),
        (
            "other_prefix_xml_uri",
            "<a xmlns:p=\"http://www.w3.org/XML/1998/namespace\"/>",
        ),
        (
            "other_prefix_xmlns_uri",
            "<a xmlns:p=\"http://www.w3.org/2000/xmlns/\"/>",
        ),
        (
            "default_xml_uri",
            "<a xmlns=\"http://www.w3.org/XML/1998/namespace\"/>",
        ),
        (
            "default_xmlns_uri",
            "<a xmlns=\"http://www.w3.org/2000/xmlns/\"/>",
        ),
        ("empty_prefix_binding", "<a xmlns:p=\"\"/>"),
        ("undeclared_elem_prefix", "<p:a/>"),
        ("undeclared_attr_prefix", "<a p:x=\"1\"/>"),
        (
            "expanded_qname_dup_attr",
            "<bad xmlns:a=\"http://u\" xmlns:b=\"http://u\" a:x=\"1\" b:x=\"2\"/>",
        ),
        (
            "expanded_qname_dup_via_parent",
            "<r xmlns:a=\"http://u\"><bad xmlns:b=\"http://u\" a:x=\"1\" b:x=\"2\"/></r>",
        ),
    ];
    for &(name, src) in &invalid_ns_cases {
        assert_eq!(
            parse_xml_cst(SourceBuf::from_utf8(src.as_bytes().to_vec()).unwrap()).err(),
            Some(EditError::SyntaxError),
            "NS case `{name}` should fail"
        );
    }

    // Verify §6.2 attribute namespace projection: attributes live directly in the Markup tape
    // under the root Element (child of Document at index 1), while NamespaceTable scopes resolve
    // `a` to `"http://u"` and unprefixed `x` carries no prefix.
    let asym = b"<good xmlns=\"http://u\" xmlns:a=\"http://u\" x=\"1\" a:x=\"2\"/>";
    let tree = parse_xml_cst(SourceBuf::from_utf8(asym.to_vec()).unwrap()).unwrap();
    let (tape, facts, _) = project_xml_tape(&tree).unwrap();
    assert_eq!(tape.nodes()[0].kind(), Some(NodeKind::Document));
    let root_elem = doc_root_elem(&tape);
    assert_eq!(root_elem, 1);
    assert_eq!(node_text(&tape, root_elem + 1), "good");
    assert_eq!(node_text(&tape, root_elem + 2), "x");
    assert_eq!(tape.nodes()[root_elem + 3].kind(), Some(NodeKind::Attr));
    assert_eq!(node_text(&tape, root_elem + 3), "1");
    assert_eq!(node_text(&tape, root_elem + 4), "a:x");
    assert_eq!(tape.nodes()[root_elem + 5].kind(), Some(NodeKind::Attr));
    assert_eq!(node_text(&tape, root_elem + 5), "2");
    let facts = facts.expect("facts present");
    assert!(facts.mask().contains(FactMask::XML_NAMESPACE));
    assert!(!facts.mask().contains(FactMask::XML_ATTR));
    let scope = facts
        .namespaces()
        .scope_at(root_elem as u32)
        .expect("root namespace scope");
    let a_pfx = facts
        .namespaces()
        .scope_bindings(scope)
        .iter()
        .find(|b| facts.namespaces().prefix_bytes(b.prefix) == Some(b"a".as_slice()))
        .expect("a prefix binding");
    assert_eq!(
        facts.namespaces().uri_bytes(a_pfx.uri),
        Some(b"http://u".as_slice())
    );
}

#[test]
fn tape_projection_canonical_flags_facts_and_mixed_content() {
    let raw = b"<?xml version=\"1.0\"?>\n<?style foo?>\n<doc xmlns=\"http://d\" id=\"a &amp; b\">\n  <ascii>a &lt; b</ascii>\n  <utf8><![CDATA[hi \xF0\x9F\x98\x80]]></utf8>\n  <plain>hello</plain>\n  <empty/>\n  <mix>pre <b>bold</b> post</mix>\n  <split>hel<!-- c -->lo</split>\n</doc>\n";
    let tree = parse_xml_cst(SourceBuf::from_utf8(raw.to_vec()).unwrap()).unwrap();
    let (tape, facts, prov) = project_xml_tape(&tree).unwrap();
    assert_eq!(tape.nodes().len(), prov.len());

    // Root node 0 is `Document`, followed by prolog `Pi("style" -> "foo")` and root `Element("doc")`.
    assert_eq!(tape.nodes()[0].kind(), Some(NodeKind::Document));
    let top_items = doc_children(&tape);
    assert_eq!(top_items.len(), 2);
    assert_eq!(top_items[0].0, NodeKind::Pi);
    assert_eq!(node_text(&tape, top_items[0].1 - 1), "style");
    assert_eq!(node_text(&tape, top_items[0].1), "foo");
    assert_eq!(top_items[1].0, NodeKind::Element);
    let root_elem = top_items[1].1;
    assert_eq!(node_text(&tape, root_elem + 1), "doc");
    assert_eq!(node_text(&tape, root_elem + 2), "id");
    assert_eq!(tape.nodes()[root_elem + 3].kind(), Some(NodeKind::Attr));
    assert_eq!(node_text(&tape, root_elem + 3), "a & b");

    let ascii_elem = find_child_elem(&tape, root_elem, "ascii").unwrap();
    let utf8_elem = find_child_elem(&tape, root_elem, "utf8").unwrap();
    let plain_elem = find_child_elem(&tape, root_elem, "plain").unwrap();
    let empty_elem = find_child_elem(&tape, root_elem, "empty").unwrap();
    let mix_elem = find_child_elem(&tape, root_elem, "mix").unwrap();
    let split_elem = find_child_elem(&tape, root_elem, "split").unwrap();

    // Decoded entities and CDATA emit `NodeKind::Text` in arena with IN_ARENA, NEEDS_DECODE == 0, accurate PURE_ASCII.
    let ascii_items = elem_content_nodes(&tape, ascii_elem);
    assert_eq!(ascii_items.len(), 1);
    assert_eq!(ascii_items[0].0, NodeKind::Text);
    let n_ascii = tape.nodes()[ascii_items[0].1];
    assert_ne!(n_ascii.flags() & tape_flags::IN_ARENA, 0);
    assert_eq!(n_ascii.flags() & tape_flags::NEEDS_DECODE, 0);
    assert_ne!(n_ascii.flags() & tape_flags::PURE_ASCII, 0);
    assert_eq!(node_text(&tape, ascii_items[0].1), "a < b");

    let utf8_items = elem_content_nodes(&tape, utf8_elem);
    assert_eq!(utf8_items.len(), 1);
    assert_eq!(utf8_items[0].0, NodeKind::Text);
    let n_utf8 = tape.nodes()[utf8_items[0].1];
    assert_ne!(n_utf8.flags() & tape_flags::IN_ARENA, 0);
    assert_eq!(n_utf8.flags() & tape_flags::NEEDS_DECODE, 0);
    assert_eq!(n_utf8.flags() & tape_flags::PURE_ASCII, 0);
    assert_eq!(node_text(&tape, utf8_items[0].1), "hi 😀");

    // Plain ASCII text stays zero-copy in source with PURE_ASCII.
    let plain_items = elem_content_nodes(&tape, plain_elem);
    assert_eq!(plain_items.len(), 1);
    assert_eq!(plain_items[0].0, NodeKind::Text);
    let n_plain = tape.nodes()[plain_items[0].1];
    assert_eq!(n_plain.flags() & tape_flags::IN_ARENA, 0);
    assert_ne!(n_plain.flags() & tape_flags::PURE_ASCII, 0);
    assert_eq!(node_text(&tape, plain_items[0].1), "hello");

    // Empty element has zero content children.
    assert!(elem_content_nodes(&tape, empty_elem).is_empty());

    // Interleaved comment inside text preserves exact document order: `Text("hel")`, `Comment(" c ")`, `Text("lo")`.
    let split_items = elem_content_nodes(&tape, split_elem);
    assert_eq!(split_items.len(), 3);
    assert_eq!(split_items[0].0, NodeKind::Text);
    assert_eq!(node_text(&tape, split_items[0].1), "hel");
    assert_eq!(split_items[1].0, NodeKind::Comment);
    assert_eq!(node_text(&tape, split_items[1].1), " c ");
    assert_eq!(
        tape.nodes()[split_items[1].1].flags() & tape_flags::IN_ARENA,
        0
    );
    assert_eq!(split_items[2].0, NodeKind::Text);
    assert_eq!(node_text(&tape, split_items[2].1), "lo");

    // Mixed content preserves exact document order: `Text("pre ")`, `Element("b")`, `Text(" post")`.
    let mix_items = elem_content_nodes(&tape, mix_elem);
    assert_eq!(mix_items.len(), 3);
    assert_eq!(mix_items[0].0, NodeKind::Text);
    assert_eq!(node_text(&tape, mix_items[0].1), "pre ");
    assert_eq!(mix_items[1].0, NodeKind::Element);
    assert_eq!(node_text(&tape, mix_items[1].1 + 1), "b");
    let b_items = elem_content_nodes(&tape, mix_items[1].1);
    assert_eq!(b_items.len(), 1);
    assert_eq!(node_text(&tape, b_items[0].1), "bold");
    assert_eq!(mix_items[2].0, NodeKind::Text);
    assert_eq!(node_text(&tape, mix_items[2].1), " post");

    // On-demand XML-as-JSON view produces the canonical JSON object projection.
    let json_bytes = xml_tape_to_json_bytes(&tape).unwrap();
    let json_str = core::str::from_utf8(&json_bytes).unwrap();
    assert!(json_str.contains(r#""ascii": "a < b""#), "{json_str}");
    assert!(json_str.contains(r#""plain": "hello""#), "{json_str}");
    assert!(json_str.contains(r#""empty": null"#), "{json_str}");
    assert!(json_str.contains(r#""split": "hello""#), "{json_str}");
    assert!(
        json_str.contains(r##""mix": {"#text": ["pre ", " post"], "b": "bold"}"##),
        "{json_str}"
    );

    // TreeFacts keeps only facts not carried by TreeTape nodes (Namespace, CDATA), without
    // duplicating Attr/Comment/Pi.
    let facts = facts.expect("facts");
    assert!(
        facts
            .mask()
            .contains(FactMask::XML_NAMESPACE | FactMask::XML_CDATA)
    );
    assert!(
        !facts
            .mask()
            .intersects(FactMask::XML_ATTR | FactMask::XML_PI | FactMask::COMMENT)
    );
    // XML-to-JSON conversion still reports all dropped XML facts including tape-carried ones.
    let (_, dropped) = convert_xml_to_json(&tree).unwrap();
    assert!(dropped.contains(
        FactMask::XML_PI
            | FactMask::XML_ATTR
            | FactMask::XML_NAMESPACE
            | FactMask::XML_CDATA
            | FactMask::COMMENT
    ));
}

#[test]
fn repeated_element_virtual_arrays_read_set_insert_delete_reorder() {
    let raw = b"<root>\n  <head>h</head>\n  <item id=\"1\">one</item>\n  <mid>m</mid>\n  <item id=\"2\">two</item>\n  <item id=\"3\">three</item>\n</root>\n";
    let mut sess = EditSession::parse(raw, FormatId::Xml).unwrap();

    // Canonical Markup TreeTape preserves exact interleaved document order (no BTreeMap grouping!),
    // so CSS `b + a` / `:nth-child` and XPath `following-sibling::*` stay exact.
    let (tape, _, prov) = sess.project_tape().unwrap();
    assert_eq!(tape.nodes().len(), prov.len());
    let root_elem = doc_root_elem(&tape);
    let children = elem_child_elements(&tape, root_elem);
    let tags: Vec<&str> = children.iter().map(|(t, _)| t.as_str()).collect();
    assert_eq!(tags, vec!["head", "item", "mid", "item", "item"]);
    for &(_, idx) in &children {
        assert!(matches!(prov[idx], TapeProvenance::Direct(_)));
    }
    assert_eq!(
        node_text(&tape, elem_content_nodes(&tape, children[1].1)[0].1),
        "one"
    );
    assert_eq!(
        node_text(&tape, elem_content_nodes(&tape, children[3].1)[0].1),
        "two"
    );
    assert_eq!(
        node_text(&tape, elem_content_nodes(&tape, children[4].1)[0].1),
        "three"
    );
    // On-demand JSON view groups repeated `<item>` siblings into an array in document order.
    let json_view = String::from_utf8(xml_tape_to_json_bytes(&tape).unwrap()).unwrap();
    assert_eq!(
        json_view,
        r#"{"root": {"head": "h", "item": ["one", "two", "three"], "mid": "m"}}"#
    );

    // Set second `<item>` via index path.
    sess.set(
        EditTarget::Path(&[
            EditStep::Key("root"),
            EditStep::Key("item"),
            EditStep::Index(1),
        ]),
        ValueSpec::String("TWO & 2".into()),
    )
    .unwrap();
    assert!(
        String::from_utf8(sess.tree().render())
            .unwrap()
            .contains("<item id=\"2\">TWO &amp; 2</item>")
    );

    // Insert into repeated-element virtual array via `InsertSpec::Item`.
    sess.insert(
        EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("item")]),
        Position::Last,
        InsertSpec::Item(ValueSpec::String("four".into())),
    )
    .unwrap();

    // Delete one element of the group, leaving siblings intact.
    sess.delete(EditTarget::Path(&[
        EditStep::Key("root"),
        EditStep::Key("item"),
        EditStep::Index(0),
    ]))
    .unwrap();

    // Reorder the remaining 3 `<item>` siblings in place (without moving `<head>` / `<mid>`).
    sess.reorder(
        EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("item")]),
        &[2, 0, 1],
    )
    .unwrap();

    let res = sess.commit(verify_opts()).unwrap();
    let out = String::from_utf8(res.bytes).unwrap();
    assert!(out.contains("<head>h</head>"), "{out}");
    assert!(out.contains("<mid>m</mid>"), "{out}");
    let p_four = out.find("<item>four</item>").unwrap();
    let p_two = out.find("<item id=\"2\">TWO &amp; 2</item>").unwrap();
    let p_three = out.find("<item id=\"3\">three</item>").unwrap();
    assert!(p_four < p_two && p_two < p_three, "{out}");

    // Empty array `[]` must be refused with `EditError::EmptyMarkupArray` in set & insert.
    assert_eq!(
        sess.set(
            EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("item")]),
            ValueSpec::Array(Vec::new()),
        ),
        Err(EditError::EmptyMarkupArray)
    );
    assert_eq!(
        sess.insert(
            EditTarget::Path(&[EditStep::Key("root")]),
            Position::Last,
            InsertSpec::Member {
                key: "empty_list".into(),
                value: ValueSpec::Array(Vec::new()),
            },
        ),
        Err(EditError::EmptyMarkupArray)
    );
    assert_eq!(
        sess.set(
            EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("head")]),
            ValueSpec::Object(vec![("bad".into(), ValueSpec::Array(Vec::new()))]),
        ),
        Err(EditError::EmptyMarkupArray)
    );
    // Nested arrays `[[...]]` remain `EditError::UnspellableValue`.
    assert_eq!(
        sess.set(
            EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("item")]),
            ValueSpec::Array(vec![ValueSpec::Array(vec![ValueSpec::Int(1)])]),
        ),
        Err(EditError::UnspellableValue)
    );
}

#[test]
fn set_insert_delete_rename_replace_raw_and_hoisted_comments() {
    let raw = b"<root>\n  <empty id='e1'/>\n  <box>\n    <x>1</x>\n  </box>\n  <!-- detached -->\n\n  <!-- attached -->\n  <drop1>d1</drop1>\n  <drop2>d2</drop2>\n  <keep>k</keep>\n</root>\n";
    let mut sess = EditSession::parse(raw, FormatId::Xml).unwrap();

    // Expanding self-closing `<empty id='e1'/>` via `set` preserves its attribute.
    sess.set(
        EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("empty")]),
        ValueSpec::String("a < b & c > d".into()),
    )
    .unwrap();
    assert!(
        String::from_utf8(sess.tree().render())
            .unwrap()
            .contains("<empty id='e1'>a &lt; b &amp; c &gt; d</empty>")
    );

    // Replacing container `<box>` with a scalar cleans interior whitespace cleanly.
    sess.set(
        EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("box")]),
        ValueSpec::Int(42),
    )
    .unwrap();

    // Inserting into a self-closing element expands `<parent/>` -> `<parent>\n  <k>v</k>\n</parent>`.
    sess.insert(
        EditTarget::Path(&[EditStep::Key("root")]),
        Position::Last,
        InsertSpec::Member {
            key: "parent".into(),
            value: ValueSpec::Null,
        },
    )
    .unwrap();
    sess.insert(
        EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("parent")]),
        Position::Last,
        InsertSpec::Member {
            key: "k".into(),
            value: ValueSpec::String("v".into()),
        },
    )
    .unwrap();
    let after_expand = String::from_utf8(sess.tree().render()).unwrap();
    assert!(
        after_expand.contains("<parent>\n    <k>v</k>\n  </parent>"),
        "{after_expand}"
    );

    // Chained deletes with PreserveDetached hoist `<!-- detached -->` onto `<keep>`.
    let drop1_cid = sess
        .resolve(EditTarget::Path(&[
            EditStep::Key("root"),
            EditStep::Key("drop1"),
        ]))
        .unwrap();
    sess.delete(EditTarget::Node(drop1_cid)).unwrap();
    assert!(!is_node_reachable_from_root(
        sess.tree(),
        drop1_cid.as_node().unwrap()
    ));
    // Detached node handle must return NotFound on reuse.
    assert_eq!(
        sess.set(
            EditTarget::Node(drop1_cid),
            ValueSpec::String("nope".into())
        ),
        Err(EditError::NotFound)
    );
    sess.delete(EditTarget::Path(&[
        EditStep::Key("root"),
        EditStep::Key("drop2"),
    ]))
    .unwrap();

    // Root element deletion must be refused with `InvalidTarget`.
    assert_eq!(
        sess.delete(EditTarget::Path(&[EditStep::Key("root")])),
        Err(EditError::InvalidTarget)
    );

    // Rename synchronizes start tag AND end tag (including root element!).
    sess.rename(
        EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("keep")]),
        "kept",
    )
    .unwrap();
    sess.rename(EditTarget::Path(&[EditStep::Key("root")]), "config")
        .unwrap();
    // Invalid QName or undeclared prefix on rename must be refused.
    assert_eq!(
        sess.rename(EditTarget::Path(&[EditStep::Key("config")]), "1bad"),
        Err(EditError::BadName)
    );
    assert_eq!(
        sess.rename(EditTarget::Path(&[EditStep::Key("config")]), "nope:tag"),
        Err(EditError::BadName)
    );

    // replace_raw validates and shifts indentation cleanly.
    sess.replace_raw(
        EditTarget::Path(&[EditStep::Key("config"), EditStep::Key("box")]),
        "<replaced a=\"1\">\n  <inner>ok</inner>\n</replaced>",
    )
    .unwrap();
    assert_eq!(
        sess.replace_raw(
            EditTarget::Path(&[EditStep::Key("config"), EditStep::Key("replaced")]),
            "<bad></mismatch>",
        ),
        Err(EditError::SyntaxError)
    );

    let res = sess.commit(verify_opts()).unwrap();
    let out = String::from_utf8(res.bytes).unwrap();
    assert!(out.starts_with("<config>"), "{out}");
    assert!(out.trim_end().ends_with("</config>"), "{out}");
    assert!(out.contains("<!-- detached -->"), "{out}");
    assert!(!out.contains("<!-- attached -->"), "{out}");
    assert!(out.contains("<kept>k</kept>"), "{out}");
    assert!(
        out.contains("<replaced a=\"1\">\n    <inner>ok</inner>\n  </replaced>"),
        "{out}"
    );

    // Verify `CommentPolicy::DeleteAttached` strips previously hoisted detached comments on commit.
    let mut sess_del = EditSession::parse(raw, FormatId::Xml).unwrap();
    sess_del
        .delete(EditTarget::Path(&[
            EditStep::Key("root"),
            EditStep::Key("drop1"),
        ]))
        .unwrap();
    let res_del = sess_del
        .commit(EditOptions {
            comment_policy: CommentPolicy::DeleteAttached,
            verify: true,
            ..Default::default()
        })
        .unwrap();
    let out_del = String::from_utf8(res_del.bytes).unwrap();
    assert!(!out_del.contains("<!-- detached -->"), "{out_del}");
    assert!(!out_del.contains("<!-- attached -->"), "{out_del}");
}

#[test]
fn facts_xml_attr_ns_pi_and_comments_and_cross_driver_refusal() {
    let raw = b"<root xmlns:a=\"http://a\" xmlns:b=\"http://b\" id='1'>\n  <a:item>hi</a:item>\n</root>\n";
    let mut sess = EditSession::parse(raw, FormatId::Xml).unwrap();

    // XmlAttr: add/update preserving single-quote style, reject expanded-QName collision.
    sess.set_fact(
        EditTarget::Path(&[EditStep::Key("root")]),
        FactEdit::XmlAttr {
            name: "role".into(),
            value: "main".into(),
        },
    )
    .unwrap();
    assert!(
        String::from_utf8(sess.tree().render())
            .unwrap()
            .contains("role='main'")
    );
    sess.set_fact(
        EditTarget::Path(&[EditStep::Key("root")]),
        FactEdit::XmlAttr {
            name: "id".into(),
            value: "2".into(),
        },
    )
    .unwrap();
    // Add `a:k="1"` then try colliding `b:k="2"` after rebinding `b` to `http://a`.
    sess.set_fact(
        EditTarget::Path(&[EditStep::Key("root")]),
        FactEdit::XmlAttr {
            name: "a:k".into(),
            value: "1".into(),
        },
    )
    .unwrap();
    assert_eq!(
        sess.set_fact(
            EditTarget::Path(&[EditStep::Key("root")]),
            FactEdit::XmlAttr {
                name: "unknown:k".into(),
                value: "1".into(),
            },
        ),
        Err(EditError::BadName)
    );

    // XmlNs: deleting `xmlns:a` while `<a:item>` still uses prefix `a` MUST be refused!
    assert_eq!(
        sess.delete_fact(
            EditTarget::Path(&[EditStep::Key("root")]),
            FactSelector::XmlNs("a".into()),
        ),
        Err(EditError::InvalidTarget)
    );
    // Deleting unused `xmlns:b` succeeds.
    sess.delete_fact(
        EditTarget::Path(&[EditStep::Key("root")]),
        FactSelector::XmlNs("b".into()),
    )
    .unwrap();
    // Adding new `xmlns:c` and updating `xmlns` works; invalid prefix/URI refused.
    sess.set_fact(
        EditTarget::Path(&[EditStep::Key("root")]),
        FactEdit::XmlNs {
            prefix: "c".into(),
            uri: "http://c".into(),
        },
    )
    .unwrap();
    assert_eq!(
        sess.set_fact(
            EditTarget::Path(&[EditStep::Key("root")]),
            FactEdit::XmlNs {
                prefix: "c".into(),
                uri: String::new(),
            },
        ),
        Err(EditError::BadName)
    );

    // XmlPi on document and element (set, update, delete).
    sess.set_fact(
        EditTarget::Path(&[]),
        FactEdit::XmlPi {
            target: "style".into(),
            data: "v=1".into(),
        },
    )
    .unwrap();
    sess.set_fact(
        EditTarget::Path(&[]),
        FactEdit::XmlPi {
            target: "style".into(),
            data: "v=2".into(),
        },
    )
    .unwrap();
    assert!(
        String::from_utf8(sess.tree().render())
            .unwrap()
            .contains("<?style v=2?>")
    );
    sess.set_fact(
        EditTarget::Path(&[EditStep::Key("root")]),
        FactEdit::XmlPi {
            target: "local-pi".into(),
            data: "ok".into(),
        },
    )
    .unwrap();
    sess.delete_fact(
        EditTarget::Path(&[EditStep::Key("root")]),
        FactSelector::XmlPi("local-pi".into()),
    )
    .unwrap();

    // Comments: Head, Inline, Footer + BadXmlComment on `--`.
    sess.set_fact(
        EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("a:item")]),
        FactEdit::HeadComment("item head".into()),
    )
    .unwrap();
    sess.set_fact(
        EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("a:item")]),
        FactEdit::InlineComment("item inline".into()),
    )
    .unwrap();
    sess.set_fact(
        EditTarget::Path(&[EditStep::Key("root")]),
        FactEdit::FooterComment("root footer".into()),
    )
    .unwrap();
    assert_eq!(
        sess.set_fact(
            EditTarget::Path(&[EditStep::Key("root")]),
            FactEdit::HeadComment("bad -- comment".into()),
        ),
        Err(EditError::BadXmlComment)
    );
    // YAML facts refused on XML.
    assert_eq!(
        sess.set_fact(
            EditTarget::Path(&[EditStep::Key("root")]),
            FactEdit::YamlTag("!!str".into()),
        ),
        Err(EditError::UnspellableValue)
    );

    // Delete `role` attribute.
    sess.delete_fact(
        EditTarget::Path(&[EditStep::Key("root")]),
        FactSelector::XmlAttr("role".into()),
    )
    .unwrap();

    let res = sess.commit(verify_opts()).unwrap();
    let out = String::from_utf8(res.bytes).unwrap();
    assert!(out.contains("id='2'"), "{out}");
    assert!(!out.contains("role='main'"), "{out}");
    assert!(!out.contains("xmlns:b="), "{out}");
    assert!(out.contains("xmlns:c='http://c'"), "{out}");
    assert!(out.contains("<!-- item head -->"), "{out}");
    assert!(out.contains("<!-- item inline -->"), "{out}");
    assert!(out.contains("<!-- root footer -->"), "{out}");

    // Cross-driver refusal: JSON and YAML drivers must return `UnspellableValue` for XML facts.
    #[cfg(feature = "fmt-json")]
    {
        let mut js = EditSession::parse(b"{\"a\": 1}", FormatId::Jsonc).unwrap();
        assert_eq!(
            js.set_fact(
                EditTarget::Path(&[]),
                FactEdit::XmlAttr {
                    name: "id".into(),
                    value: "1".into(),
                },
            ),
            Err(EditError::UnspellableValue)
        );
        assert_eq!(
            js.delete_fact(EditTarget::Path(&[]), FactSelector::XmlNs("p".into())),
            Err(EditError::UnspellableValue)
        );
    }
    #[cfg(feature = "fmt-yaml")]
    {
        let mut ys = EditSession::parse(b"a: 1\n", FormatId::Yaml).unwrap();
        assert_eq!(
            ys.set_fact(
                EditTarget::Path(&[]),
                FactEdit::XmlPi {
                    target: "t".into(),
                    data: "d".into(),
                },
            ),
            Err(EditError::UnspellableValue)
        );
        assert_eq!(
            ys.delete_fact(EditTarget::Path(&[]), FactSelector::XmlAttr("id".into())),
            Err(EditError::UnspellableValue)
        );
    }
}

#[test]
fn move_node_mandatory_namespace_fixup_all_cases_and_delta_indent() {
    // 1. Missing prefix restored + 2. Shadowed prefix re-declared + 3. Unprefixed element
    // moved into default `xmlns` receives `xmlns=""` + 4. Descendant attr prefix restored +
    // 5. Element moved OUT of default `xmlns` receives `xmlns="<src>"` + Δ-indent & comments!
    let raw = "\
<root>
  <src_ns xmlns:p=\"http://p-src\" xmlns:q=\"http://q-src\" xmlns:attrns=\"http://attr\">
    <deep>
      <!-- move me -->
      <p:widget attrns:flag=\"on\">
        <q:child>val</q:child>
      </p:widget> <!-- widget inline -->
    </deep>
  </src_ns>
  <src_plain>
    <plain>unnamespaced</plain>
  </src_plain>
  <src_def xmlns=\"http://def-src\">
    <in_def>belongs to def-src</in_def>
  </src_def>
  <dst_shadow xmlns=\"http://dst-default\" xmlns:p=\"http://p-SHADOWED\"/>
  <dst_plain/>
</root>
";
    let mut sess = EditSession::parse(raw.as_bytes(), FormatId::Xml).unwrap();

    // Move `<p:widget>` from depth 4 (6-space indent) into `<dst_shadow>` (depth 2 -> 4-space indent).
    // - `p` is shadowed in dst (`http://p-SHADOWED` != `http://p-src`) -> emits `xmlns:p="http://p-src"`
    // - `q` is missing in dst -> emits `xmlns:q="http://q-src"`
    // - `attrns` is missing in dst -> emits `xmlns:attrns="http://attr"`
    sess.move_node(
        EditTarget::Path(&[
            EditStep::Key("root"),
            EditStep::Key("src_ns"),
            EditStep::Key("deep"),
            EditStep::Key("p:widget"),
        ]),
        EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("dst_shadow")]),
        Position::Last,
    )
    .unwrap();

    // Move unprefixed `<plain>` (default ns = None) into `<dst_shadow xmlns="http://dst-default">`.
    // Must emit `xmlns=""` so `<plain>` does NOT silently inherit `http://dst-default`!
    sess.move_node(
        EditTarget::Path(&[
            EditStep::Key("root"),
            EditStep::Key("src_plain"),
            EditStep::Key("plain"),
        ]),
        EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("dst_shadow")]),
        Position::Last,
    )
    .unwrap();

    // Move unprefixed `<in_def>` (default ns = `http://def-src`) into unnamespaced `<dst_plain>`.
    // Must emit `xmlns="http://def-src"` so its expanded name stays `(http://def-src, in_def)`!
    sess.move_node(
        EditTarget::Path(&[
            EditStep::Key("root"),
            EditStep::Key("src_def"),
            EditStep::Key("in_def"),
        ]),
        EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("dst_plain")]),
        Position::Last,
    )
    .unwrap();

    // Refuse moving root or moving an ancestor into its own descendant.
    assert_eq!(
        sess.move_node(
            EditTarget::Path(&[EditStep::Key("root")]),
            EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("dst_plain")]),
            Position::Last,
        ),
        Err(EditError::InvalidTarget)
    );
    assert_eq!(
        sess.move_node(
            EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("dst_shadow")]),
            EditTarget::Path(&[
                EditStep::Key("root"),
                EditStep::Key("dst_shadow"),
                EditStep::Key("p:widget"),
            ]),
            Position::Last,
        ),
        Err(EditError::InvalidTarget)
    );

    let res = sess.commit(verify_opts()).unwrap();
    let out = String::from_utf8(res.bytes).unwrap();
    assert!(out.contains("xmlns:p=\"http://p-src\""), "{out}");
    assert!(out.contains("xmlns:q=\"http://q-src\""), "{out}");
    assert!(out.contains("xmlns:attrns=\"http://attr\""), "{out}");
    assert!(
        out.contains("<plain xmlns=\"\">unnamespaced</plain>"),
        "{out}"
    );
    assert!(
        out.contains("<in_def xmlns=\"http://def-src\">belongs to def-src</in_def>"),
        "{out}"
    );
    // Verify Δ-indent (-2 spaces: 6 -> 4 for widget, 8 -> 6 for q:child) + comments preserved!
    assert!(out.contains("    <!-- move me -->\n    <p:widget"), "{out}");
    assert!(
        out.contains("      <q:child>val</q:child>\n    </p:widget> <!-- widget inline -->"),
        "{out}"
    );

    // Verify expanded-name lookup confirms exact semantic namespace preservation after move!
    let mut reparsed = EditSession::parse(out.as_bytes(), FormatId::Xml).unwrap();
    assert!(
        reparsed
            .resolve(EditTarget::Path(&[
                EditStep::Key("root"),
                EditStep::Key("dst_shadow"),
                EditStep::ExpandedName {
                    uri: "http://p-src",
                    local: "widget",
                },
            ]))
            .is_ok()
    );
    assert!(
        reparsed
            .resolve(EditTarget::Path(&[
                EditStep::Key("root"),
                EditStep::Key("dst_shadow"),
                EditStep::ExpandedName {
                    uri: "",
                    local: "plain",
                },
            ]))
            .is_ok()
    );
    assert!(
        reparsed
            .resolve(EditTarget::Path(&[
                EditStep::Key("root"),
                EditStep::Key("dst_plain"),
                EditStep::ExpandedName {
                    uri: "http://def-src",
                    local: "in_def",
                },
            ]))
            .is_ok()
    );
}

#[test]
fn utf16_offset_map_minimal_text_edits_and_xml_to_json_conversion() {
    let utf8_src = "<catalog xmlns=\"http://cat\">\n  <book id=\"1\">Rust 😀</book>\n  <book id=\"2\">XML</book>\n</catalog>\n";
    let enc = SourceEncoding::Utf16Le { has_bom: true };
    let encoded = SourceBuf::encode_from_utf8(utf8_src.as_bytes(), enc).unwrap();

    let mut sess = EditSession::parse_encoded(&encoded, None, FormatId::Xml).unwrap();
    sess.set(
        EditTarget::Path(&[
            EditStep::Key("catalog"),
            EditStep::Key("book"),
            EditStep::Index(1),
        ]),
        ValueSpec::String("XML 1.0".into()),
    )
    .unwrap();

    let res = sess.commit(verify_opts()).unwrap();
    assert_eq!(res.encoding, enc);
    assert_eq!(res.edits.len(), 1);
    assert_eq!(
        apply_edits(sess.tree().source().as_bytes(), &res.edits),
        res.bytes
    );
    // Original UTF-16LE byte range maps cleanly via OffsetMap, and original encoding re-encodes!
    let orig_range = res.edits[0].orig_range(sess.tree().source().offset_map());
    assert!(orig_range.start >= 2 && orig_range.end <= encoded.len());
    let reencoded = res.render_original_encoding();
    assert!(reencoded.starts_with(&[0xFF, 0xFE]));
    let roundtrip_sess = EditSession::parse_encoded(&reencoded, None, FormatId::Xml).unwrap();
    assert_eq!(roundtrip_sess.tree().render(), res.bytes);

    // Cross-spec XML -> JSON conversion via `EditOptions::target_format` with `verify: true`!
    #[cfg(feature = "fmt-json")]
    {
        let json_res = sess
            .commit(EditOptions {
                target_format: Some(FormatId::Json),
                verify: true,
                ..Default::default()
            })
            .unwrap();
        assert!(
            json_res
                .dropped
                .contains(FactMask::XML_ATTR | FactMask::XML_NAMESPACE)
        );
        let json_str = String::from_utf8(json_res.bytes).unwrap();
        assert_eq!(
            json_str,
            "{\"catalog\": {\"book\": [\"Rust 😀\", \"XML 1.0\"]}}"
        );
    }

    // Direct `convert_xml_to_json` helper check.
    let (json_bytes, dropped) = convert_xml_to_json(sess.tree()).unwrap();
    assert!(dropped.contains(FactMask::XML_ATTR | FactMask::XML_NAMESPACE));
    assert_eq!(
        String::from_utf8(json_bytes).unwrap(),
        "{\"catalog\": {\"book\": [\"Rust 😀\", \"XML 1.0\"]}}"
    );
}

#[test]
fn layout_flow_to_block_block_to_flow_and_xml_space_preserve() {
    let raw = b"<root><a>1</a><pre xml:space=\"preserve\">  <b>2</b>  </pre></root>";
    let mut sess = EditSession::parse(raw, FormatId::Xml).unwrap();
    sess.flow_to_block(EditTarget::Path(&[EditStep::Key("root")]), 2, false)
        .unwrap();
    let res = sess.commit(verify_opts()).unwrap();
    let pretty = String::from_utf8(res.bytes).unwrap();
    assert!(
        pretty.contains(
            "<root>\n  <a>1</a>\n  <pre xml:space=\"preserve\">  <b>2</b>  </pre>\n</root>"
        ),
        "{pretty}"
    );

    sess.block_to_flow(EditTarget::Path(&[EditStep::Key("root")]))
        .unwrap();
    let res2 = sess.commit(verify_opts()).unwrap();
    assert_eq!(
        String::from_utf8(res2.bytes).unwrap(),
        "<root><a>1</a><pre xml:space=\"preserve\">  <b>2</b>  </pre></root>"
    );
}

#[test]
fn linear_time_scan_name_end_20000_tags() {
    let mut xml = String::with_capacity(20_000 * 24 + 32);
    xml.push_str("<root>");
    for i in 0..20_000 {
        xml.push_str("<item_");
        xml.push_str(&i.to_string());
        xml.push_str(" a=\"1\"/>");
    }
    xml.push_str("</root>");
    let start = std::time::Instant::now();
    let tree = parse_xml_cst(SourceBuf::from_utf8(xml.into_bytes()).unwrap()).unwrap();
    let elapsed = start.elapsed();
    assert!(
        elapsed.as_secs() < 10,
        "20,000-tag XML parse took too long (expected linear O(N)): {elapsed:?}"
    );
    assert!(!tree.render().is_empty());
}

#[test]
fn head_comment_after_xmldecl_and_preserves_detached_banners() {
    let raw = b"<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<root>\n  <!-- zone1 banner -->\n\n  <!-- old head -->\n  <item>v</item>\n</root>\n";
    let mut sess = EditSession::parse(raw, FormatId::Xml).unwrap();

    // Document HeadComment must land AFTER `<?xml ...?>`, never before it.
    sess.set_fact(
        EditTarget::Path(&[]),
        FactEdit::HeadComment("doc head".into()),
    )
    .unwrap();
    let after_doc_head = String::from_utf8(sess.tree().render()).unwrap();
    assert!(
        after_doc_head
            .starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!-- doc head -->\n<root>"),
        "{after_doc_head}"
    );

    // Element HeadComment set + delete must preserve the Zone-1 detached banner (`<!-- zone1 banner -->\n\n`).
    sess.set_fact(
        EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("item")]),
        FactEdit::HeadComment("new head".into()),
    )
    .unwrap();
    let after_set = String::from_utf8(sess.tree().render()).unwrap();
    assert!(
        after_set.contains("  <!-- zone1 banner -->\n\n  <!-- new head -->\n  <item>v</item>"),
        "{after_set}"
    );
    assert!(!after_set.contains("<!-- old head -->"), "{after_set}");

    sess.delete_fact(
        EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("item")]),
        FactSelector::HeadComment,
    )
    .unwrap();
    let res = sess.commit(verify_opts()).unwrap();
    let out = String::from_utf8(res.bytes).unwrap();
    assert!(
        out.contains("  <!-- zone1 banner -->\n\n  <item>v</item>"),
        "{out}"
    );
    assert!(!out.contains("<!-- new head -->"), "{out}");
}

#[test]
fn value_spec_raw_respects_depth_ancestor_ns_and_closing_comments() {
    // Ancestor `xmlns:p` scope and closing comments inside `ValueSpec::Raw` member body.
    let raw = b"<root xmlns:p=\"http://p\"/>";
    let mut sess = EditSession::parse(raw, FormatId::Xml).unwrap();
    sess.insert(
        EditTarget::Path(&[EditStep::Key("root")]),
        Position::Last,
        InsertSpec::Member {
            key: "box".into(),
            value: ValueSpec::Raw("<p:child>ok</p:child>\n  <!-- closing note -->\n".into()),
        },
    )
    .unwrap();
    let res = sess.commit(verify_opts()).unwrap();
    let out = String::from_utf8(res.bytes).unwrap();
    assert!(out.contains("<p:child>ok</p:child>"), "{out}");
    assert!(out.contains("<!-- closing note -->"), "{out}");

    // `ValueSpec::Raw` must enforce `MAX_XML_DEPTH` and leave `<parent/>` untouched on overflow.
    let mut deep_xml = String::new();
    for _ in 0..MAX_XML_DEPTH - 2 {
        deep_xml.push_str("<a>");
    }
    deep_xml.push_str("<parent/>");
    for _ in 0..MAX_XML_DEPTH - 2 {
        deep_xml.push_str("</a>");
    }
    let mut deep_sess = EditSession::parse(deep_xml.as_bytes(), FormatId::Xml).unwrap();
    let mut path: Vec<EditStep<'_>> = vec![EditStep::Key("a"); MAX_XML_DEPTH - 2];
    path.push(EditStep::Key("parent"));
    // `parent` is at depth MAX_XML_DEPTH - 1 (255). A child `<c>` is at 256, so `<c><too_deep/></c>` reaches 257!
    assert_eq!(
        deep_sess.insert(
            EditTarget::Path(&path),
            Position::Last,
            InsertSpec::Member {
                key: "c".into(),
                value: ValueSpec::Raw("<too_deep/>".into()),
            },
        ),
        Err(EditError::Limit(CstLimitError::NodeLimitExceeded))
    );
    assert_eq!(deep_sess.tree().render(), deep_xml.as_bytes());

    // Depth-256 empty `<leaf/>` via `ValueSpec::Object(vec![])` succeeds!
    deep_sess
        .insert(
            EditTarget::Path(&path),
            Position::Last,
            InsertSpec::Member {
                key: "leaf".into(),
                value: ValueSpec::Object(Vec::new()),
            },
        )
        .unwrap();
    let deep_res = deep_sess.commit(verify_opts()).unwrap();
    assert!(
        String::from_utf8(deep_res.bytes)
            .unwrap()
            .contains("<leaf/>")
    );
}

#[test]
fn atomic_edits_leave_self_closing_parent_untouched_on_failure() {
    let raw = b"<parent/>";
    let mut sess = EditSession::parse(raw, FormatId::Xml).unwrap();

    // Failing `insert` with invalid raw XML, NaN float, illegal NUL char, empty array.
    assert_eq!(
        sess.insert(
            EditTarget::Path(&[EditStep::Key("parent")]),
            Position::Last,
            InsertSpec::Raw("<bad></mismatch>".into()),
        ),
        Err(EditError::SyntaxError)
    );
    assert_eq!(sess.tree().render(), raw);

    assert_eq!(
        sess.insert(
            EditTarget::Path(&[EditStep::Key("parent")]),
            Position::Last,
            InsertSpec::Member {
                key: "n".into(),
                value: ValueSpec::Float(f64::NAN),
            },
        ),
        Err(EditError::UnspellableValue)
    );
    assert_eq!(sess.tree().render(), raw);

    assert_eq!(
        sess.insert(
            EditTarget::Path(&[EditStep::Key("parent")]),
            Position::Last,
            InsertSpec::Member {
                key: "s".into(),
                value: ValueSpec::String("bad\0nul".into()),
            },
        ),
        Err(EditError::UnspellableValue)
    );
    assert_eq!(sess.tree().render(), raw);

    // Failing `set(Object)` containing nested NaN or invalid raw XML must leave `<parent/>` untouched.
    assert_eq!(
        sess.set(
            EditTarget::Path(&[EditStep::Key("parent")]),
            ValueSpec::Object(vec![
                ("ok".into(), ValueSpec::Int(1)),
                ("bad".into(), ValueSpec::Float(f64::INFINITY)),
            ]),
        ),
        Err(EditError::UnspellableValue)
    );
    assert_eq!(sess.tree().render(), raw);

    assert_eq!(
        sess.set(
            EditTarget::Path(&[EditStep::Key("parent")]),
            ValueSpec::Object(vec![(
                "bad_raw".into(),
                ValueSpec::Raw("<unclosed>".into()),
            )]),
        ),
        Err(EditError::SyntaxError)
    );
    assert_eq!(sess.tree().render(), raw);
}

#[test]
fn whitespace_only_strings_in_insert_and_object_array_verify_cleanly() {
    let raw = b"<root><box/><item>x</item></root>";
    let mut sess = EditSession::parse(raw, FormatId::Xml).unwrap();

    sess.insert(
        EditTarget::Path(&[EditStep::Key("root")]),
        Position::Last,
        InsertSpec::Member {
            key: "ws".into(),
            value: ValueSpec::String("   ".into()),
        },
    )
    .unwrap();
    sess.set(
        EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("box")]),
        ValueSpec::Object(vec![("inner".into(), ValueSpec::String("\t  ".into()))]),
    )
    .unwrap();
    sess.set(
        EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("item")]),
        ValueSpec::Array(vec![
            ValueSpec::String("   ".into()),
            ValueSpec::String("ok".into()),
        ]),
    )
    .unwrap();

    let res = sess.commit(verify_opts()).unwrap();
    let out = String::from_utf8(res.bytes).unwrap();
    assert!(out.contains("<ws>&#32;  </ws>"), "{out}");
    assert!(out.contains("<inner>&#9;  </inner>"), "{out}");
    assert!(out.contains("<item>&#32;  </item>"), "{out}");
}

#[test]
fn doc_level_xml_pi_preserves_raw_utf8_bom() {
    let raw = "\u{FEFF}<root/>".as_bytes();
    let mut sess = EditSession::parse(raw, FormatId::Xml).unwrap();

    sess.set_fact(
        EditTarget::Path(&[]),
        FactEdit::XmlPi {
            target: "style".into(),
            data: "href=\"a.xsl\"".into(),
        },
    )
    .unwrap();
    let res = sess.commit(verify_opts()).unwrap();
    assert!(
        res.bytes
            .starts_with(b"\xEF\xBB\xBF<?style href=\"a.xsl\"?>\n<root/>"),
        "{:?}",
        String::from_utf8_lossy(&res.bytes)
    );

    // Deleting the slot-0 PI must transfer the raw UTF-8 BOM back onto `<root/>`.
    sess.delete_fact(EditTarget::Path(&[]), FactSelector::XmlPi("style".into()))
        .unwrap();
    let res2 = sess.commit(verify_opts()).unwrap();
    assert_eq!(res2.bytes, raw);
}

#[test]
fn reorder_virtual_array_takes_precedence_over_matching_child_count() {
    let raw = b"<root><item><a/><b/></item><item><c/><d/></item></root>";
    let mut sess = EditSession::parse(raw, FormatId::Xml).unwrap();

    sess.reorder(
        EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("item")]),
        &[1, 0],
    )
    .unwrap();
    let res = sess.commit(verify_opts()).unwrap();
    assert_eq!(
        String::from_utf8(res.bytes).unwrap(),
        "<root><item><c/><d/></item><item><a/><b/></item></root>"
    );
}

#[test]
fn block_to_flow_and_flow_to_block_mixed_content_and_pi_children() {
    let raw = b"<root>\n  <p><b>foo</b> <i>bar</i></p>\n  <m>hi <b>foo</b>\n    <i>bar</i></m>\n  <box>\n    <?pi a?>\n    <x/>\n  </box>\n</root>\n";
    let mut sess = EditSession::parse(raw, FormatId::Xml).unwrap();

    sess.block_to_flow(EditTarget::Path(&[EditStep::Key("root")]))
        .unwrap();
    let res = sess.commit(verify_opts()).unwrap();
    let compact = String::from_utf8(res.bytes).unwrap();
    assert_eq!(
        compact,
        "<root><p><b>foo</b> <i>bar</i></p><m>hi <b>foo</b>\n    <i>bar</i></m><box><?pi a?><x/></box></root>\n"
    );

    sess.flow_to_block(EditTarget::Path(&[EditStep::Key("root")]), 2, false)
        .unwrap();
    let res2 = sess.commit(verify_opts()).unwrap();
    let pretty = String::from_utf8(res2.bytes).unwrap();
    assert_eq!(
        pretty,
        "<root>\n  <p>\n    <b>foo</b>\n    <i>bar</i>\n  </p>\n  <m>hi <b>foo</b>\n    <i>bar</i></m>\n  <box>\n    <?pi a?>\n    <x/>\n  </box>\n</root>\n"
    );
}

#[test]
fn xml_space_default_override_dynamic_updates_and_move_across_boundary() {
    // 1. `xml:space="default"` nested inside `xml:space="preserve"` overrides preserve!
    let raw = b"<root><pre xml:space=\"preserve\">  <inner xml:space=\"default\"><leaf>x</leaf><a/><b/></inner>  </pre><dst/></root>";
    let mut sess = EditSession::parse(raw, FormatId::Xml).unwrap();

    // Setting `<leaf>` (under `xml:space="default"`) to `"   "` must escape leading space so `verify: true` passes.
    sess.set(
        EditTarget::Path(&[
            EditStep::Key("root"),
            EditStep::Key("pre"),
            EditStep::Key("inner"),
            EditStep::Key("leaf"),
        ]),
        ValueSpec::String("   ".into()),
    )
    .unwrap();
    let res = sess.commit(verify_opts()).unwrap();
    let out = String::from_utf8(res.bytes).unwrap();
    assert!(out.contains("<leaf>&#32;  </leaf>"), "{out}");

    // 2. Dynamic `xml:space` mutation propagates down descendants (stopping at explicit overrides),
    // including attribute rename (`xml:space` <-> custom attr).
    sess.set_fact(
        EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("pre")]),
        FactEdit::XmlAttr {
            name: "xml:space".into(),
            value: "default".into(),
        },
    )
    .unwrap();
    sess.rename(
        EditTarget::Path(&[
            EditStep::Key("root"),
            EditStep::Key("pre"),
            EditStep::Attr("xml:space"),
        ]),
        "data-space",
    )
    .unwrap();
    sess.rename(
        EditTarget::Path(&[
            EditStep::Key("root"),
            EditStep::Key("pre"),
            EditStep::Attr("data-space"),
        ]),
        "xml:space",
    )
    .unwrap();
    sess.delete_fact(
        EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("pre")]),
        FactSelector::XmlAttr("xml:space".into()),
    )
    .unwrap();

    // Verify `XmlPi` fact set/delete also accepts a tag-name token target via `resolve_element_node`.
    let root_key_tok = {
        let (tape_pi, _, prov_pi) = sess.project_tape().unwrap();
        let root_elem = doc_root_elem(&tape_pi);
        assert!(matches!(prov_pi[root_elem + 1], TapeProvenance::Direct(_)));
        prov_pi[root_elem + 1]
    };
    let root_key_cid = sess.resolve_provenance(root_key_tok).unwrap();
    sess.set_fact(
        EditTarget::Node(root_key_cid),
        FactEdit::XmlPi {
            target: "tok-pi".into(),
            data: "1".into(),
        },
    )
    .unwrap();
    sess.delete_fact(
        EditTarget::Node(root_key_cid),
        FactSelector::XmlPi("tok-pi".into()),
    )
    .unwrap();

    // 3. Moving a subtree across an `xml:space` boundary emits explicit `xml:space` for parity.
    let raw_move = b"<root>\n  <pre xml:space=\"preserve\"><kept>   </kept></pre>\n  <normal>\n    <box>\n      <a/>\n    </box>\n  </normal>\n  <dst/>\n</root>\n";
    let mut ms = EditSession::parse(raw_move, FormatId::Xml).unwrap();
    // Move `<kept>   </kept>` OUT of `xml:space="preserve"` into `<dst/>`.
    ms.move_node(
        EditTarget::Path(&[
            EditStep::Key("root"),
            EditStep::Key("pre"),
            EditStep::Key("kept"),
        ]),
        EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("dst")]),
        Position::Last,
    )
    .unwrap();
    // Move `<box>` INTO `<pre xml:space="preserve">`.
    ms.move_node(
        EditTarget::Path(&[
            EditStep::Key("root"),
            EditStep::Key("normal"),
            EditStep::Key("box"),
        ]),
        EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("pre")]),
        Position::Last,
    )
    .unwrap();
    let mres = ms.commit(verify_opts()).unwrap();
    let mout = String::from_utf8(mres.bytes).unwrap();
    assert!(
        mout.contains("<kept xml:space=\"preserve\">   </kept>"),
        "{mout}"
    );
    assert!(mout.contains("<box xml:space=\"default\">"), "{mout}");
}

#[test]
fn resolve_virtual_array_raw_rejections_tabs_multiline_noop_move_utf16_and_sorted_ns() {
    // 1. Read-only `resolve_provenance` on direct sibling `Element` succeeds in document order.
    let raw = b"<root><item>1</item><item>2</item></root>";
    let mut sess = EditSession::parse(raw, FormatId::Xml).unwrap();
    let first_item_prov = {
        let (tape, _, prov) = sess.project_tape().unwrap();
        let root_elem = doc_root_elem(&tape);
        let children = elem_child_elements(&tape, root_elem);
        assert_eq!(children.len(), 2);
        assert!(matches!(prov[children[0].1], TapeProvenance::Direct(_)));
        prov[children[0].1]
    };
    let resolved = sess.resolve_provenance(first_item_prov).unwrap();
    assert!(resolved.as_node().is_some());

    // 2. `import_raw_xml_element` rejects `<?xml ...?>` and sibling `XML_PI` even with empty NS scope.
    assert_eq!(
        sess.replace_raw(
            EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("item")]),
            "<?xml version=\"1.0\"?><item>x</item>",
        ),
        Err(EditError::SyntaxError)
    );
    assert_eq!(
        sess.insert(
            EditTarget::Path(&[EditStep::Key("root")]),
            Position::Last,
            InsertSpec::Raw("<?pi stray?><item>x</item>".into()),
        ),
        Err(EditError::SyntaxError)
    );

    // 3. Tab-indented & multi-line comments preserved across `move_node`, plus same-parent no-op
    // `move_node` preserves detached banners verbatim.
    let raw_comments = "\
<root>
  <!-- detached banner -->

  <first/>
  <deep>
    <inner>
\t<!-- tab comment -->
      <!-- line1
      line2 -->
      <moved>v</moved>
    </inner>
  </deep>
  <dst/>
</root>
";
    let mut cs = EditSession::parse(raw_comments.as_bytes(), FormatId::Xml).unwrap();
    // Same-parent no-op move must not displace `<!-- detached banner -->`.
    cs.move_node(
        EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("first")]),
        EditTarget::Path(&[EditStep::Key("root")]),
        Position::First,
    )
    .unwrap();
    assert_eq!(cs.tree().render(), raw_comments.as_bytes());

    // Move `<moved>` from 6 spaces to 4 spaces (delta = -2): tab comment keeps `\t`, multi-line
    // space comment shifts both lines by -2.
    cs.move_node(
        EditTarget::Path(&[
            EditStep::Key("root"),
            EditStep::Key("deep"),
            EditStep::Key("inner"),
            EditStep::Key("moved"),
        ]),
        EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("dst")]),
        Position::Last,
    )
    .unwrap();
    let cres = cs.commit(verify_opts()).unwrap();
    let cout = String::from_utf8(cres.bytes).unwrap();
    assert!(cout.contains("\t<!-- tab comment -->\n"), "{cout}");
    assert!(
        cout.contains("    <!-- line1\n    line2 -->\n    <moved>v</moved>"),
        "{cout}"
    );

    // 4. UTF-16LE/BE BOM paired with conflicting `encoding="UTF-8"` must fail; matching UTF-16 passes.
    for enc in [
        SourceEncoding::Utf16Le { has_bom: true },
        SourceEncoding::Utf16Be { has_bom: true },
    ] {
        let bad =
            SourceBuf::encode_from_utf8(b"<?xml version=\"1.0\" encoding=\"UTF-8\"?><a/>", enc)
                .unwrap();
        assert_eq!(
            EditSession::parse_encoded(&bad, None, FormatId::Xml).err(),
            Some(EditError::SyntaxError)
        );
        let ok =
            SourceBuf::encode_from_utf8(b"<?xml version=\"1.0\" encoding=\"UTF-16\"?><a/>", enc)
                .unwrap();
        assert!(EditSession::parse_encoded(&ok, None, FormatId::Xml).is_ok());
    }

    // 5. Deterministic sorted multi-NS fixup order on `move_node`.
    let raw_ns = b"<root>\n  <src xmlns:z=\"http://z\" xmlns:a=\"http://a\" xmlns:m=\"http://m\">\n    <z:el a:k=\"1\" m:k=\"2\"/>\n  </src>\n  <dst/>\n</root>\n";
    let mut ns_sess = EditSession::parse(raw_ns, FormatId::Xml).unwrap();
    ns_sess
        .move_node(
            EditTarget::Path(&[
                EditStep::Key("root"),
                EditStep::Key("src"),
                EditStep::Key("z:el"),
            ]),
            EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("dst")]),
            Position::Last,
        )
        .unwrap();
    let ns_res = ns_sess.commit(verify_opts()).unwrap();
    let ns_out = String::from_utf8(ns_res.bytes).unwrap();
    let pa = ns_out.find("xmlns:a=\"http://a\"").unwrap();
    let pm = ns_out.find("xmlns:m=\"http://m\"").unwrap();
    let pz = ns_out.find("xmlns:z=\"http://z\"").unwrap();
    // Locate the moved copy inside `<dst>` (after `<dst>`) to assert deterministic sorted order.
    let dst_pos = ns_out.find("<dst>").unwrap();
    let dst_slice = &ns_out[dst_pos..];
    let da = dst_slice.find("xmlns:a=\"http://a\"").unwrap();
    let dm = dst_slice.find("xmlns:m=\"http://m\"").unwrap();
    let dz = dst_slice.find("xmlns:z=\"http://z\"").unwrap();
    assert!(pa < ns_out.len() && pm < ns_out.len() && pz < ns_out.len());
    assert!(
        da < dm && dm < dz,
        "expected sorted NS fixups in: {dst_slice}"
    );
}

#[test]
fn xml_mixed_content_whitespace_edge_cases() {
    // 1. `FooterComment` on a text-bearing element must not inject whitespace into character data.
    let mut s_fc = EditSession::parse(b"<root>+b/></root>", FormatId::Xml).unwrap();
    s_fc.set_fact(
        EditTarget::Path(&[EditStep::Key("root")]),
        FactEdit::FooterComment("footer note".into()),
    )
    .unwrap();
    let res_fc = s_fc.commit(verify_opts()).unwrap();
    assert_eq!(res_fc.bytes, b"<root>+b/><!-- footer note --></root>");

    // 2. Deleting + inserting raw element into mixed-content parent must not inject whitespace
    // that alters adjacent `XML_TEXT` on re-parse.
    let mixed = b"<root xmlns:a=\"http://a\">\nt>0x10<sr b=\"http://other\"/>\n</root>\n";
    let mut s_mx = EditSession::parse(mixed, FormatId::Xml).unwrap();
    s_mx.delete(EditTarget::Path(&[
        EditStep::Key("root"),
        EditStep::Key("sr"),
    ]))
    .unwrap();
    s_mx.insert(
        EditTarget::Path(&[EditStep::Key("root")]),
        Position::Last,
        InsertSpec::Raw("<empty a=\"1\"/>".into()),
    )
    .unwrap();
    assert!(s_mx.commit(verify_opts()).is_ok());
}

#[test]
fn document_wrapper_prolog_epilog_order_stripped_comments_and_doctype_fact() {
    let raw = b"<?xml version=\"1.0\"?>\n<!-- p1 --><?pi1 a=1?><!-- p2 --><root>v<!-- inner --></root><!-- e1 --><?pi2 b=2?><!-- e2 -->";
    let tree = parse_xml_cst(SourceBuf::from_utf8(raw.to_vec()).unwrap()).unwrap();
    let (tape, facts, prov) = project_xml_tape(&tree).unwrap();
    assert_eq!(tape.nodes().len(), prov.len());
    // No namespaces, CDATA, or DOCTYPE => TreeFacts is empty (no duplicated Attr/Comment/Pi!).
    assert!(facts.is_none());

    let top = doc_children(&tape);
    let summary: Vec<(NodeKind, String)> = top
        .iter()
        .map(|&(k, idx)| {
            let txt = match k {
                NodeKind::Element => node_text(&tape, idx + 1),
                NodeKind::Pi => format!("{}:{}", node_text(&tape, idx - 1), node_text(&tape, idx)),
                _ => node_text(&tape, idx),
            };
            (k, txt)
        })
        .collect();
    assert_eq!(
        summary,
        vec![
            (NodeKind::Comment, " p1 ".into()),
            (NodeKind::Pi, "pi1:a=1".into()),
            (NodeKind::Comment, " p2 ".into()),
            (NodeKind::Element, "root".into()),
            (NodeKind::Comment, " e1 ".into()),
            (NodeKind::Pi, "pi2:b=2".into()),
            (NodeKind::Comment, " e2 ".into()),
        ]
    );
    // Every Comment node is zero-copy in source with delimiters stripped.
    for &(k, idx) in &top {
        if k == NodeKind::Comment {
            assert_eq!(tape.nodes()[idx].flags() & tape_flags::IN_ARENA, 0);
        }
    }
    let root_elem = top[3].1;
    let root_body = elem_content_nodes(&tape, root_elem);
    assert_eq!(root_body.len(), 2);
    assert_eq!(root_body[0].0, NodeKind::Text);
    assert_eq!(node_text(&tape, root_body[0].1), "v");
    assert_eq!(root_body[1].0, NodeKind::Comment);
    assert_eq!(node_text(&tape, root_body[1].1), " inner ");

    // Verify `XML_DOCTYPE` under `XML_DOCUMENT` records `FactKind::XmlDoctype` on node 0.
    let raw_dt = b"<!DOCTYPE html><html/>";
    let src = SourceBuf::from_utf8(raw_dt.to_vec()).unwrap();
    let mut b = CstBuilder::new(FormatId::Xml, src);
    b.start_node(SyntaxKind::XML_DOCUMENT, 0, 0).unwrap();
    b.start_node(SyntaxKind::XML_DOCTYPE, 0, 0).unwrap();
    b.push_token(
        TokenKind::DIRECTIVE,
        0,
        SpanRef::source(0, 15).unwrap(),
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
        SpanRef::source(15, 1).unwrap(),
        &[],
        &[],
    )
    .unwrap();
    b.push_token(
        TokenKind::IDENT,
        0,
        SpanRef::source(16, 4).unwrap(),
        &[],
        &[],
    )
    .unwrap();
    b.push_token(
        TokenKind::PUNCT,
        0,
        SpanRef::source(20, 2).unwrap(),
        &[],
        &[],
    )
    .unwrap();
    b.finish_node().unwrap();
    b.finish_node().unwrap();
    b.finish_node().unwrap();
    let dt_tree = b.finish().unwrap();
    let (dt_tape, dt_facts, _) = project_xml_tape(&dt_tree).unwrap();
    assert_eq!(dt_tape.nodes()[0].kind(), Some(NodeKind::Document));
    assert_eq!(dt_tape.nodes()[1].kind(), Some(NodeKind::Doctype));
    assert_eq!(
        dt_tape.raw_bytes(dt_tape.nodes()[1]),
        Some(b"<!DOCTYPE html>".as_slice())
    );
    let dt_facts = dt_facts.expect("doctype fact present");
    assert!(dt_facts.mask().contains(FactMask::XML_DOCTYPE));
    let doc_facts = dt_facts.facts_for(0);
    assert_eq!(doc_facts.len(), 1);
    match doc_facts[0].kind {
        FactKind::XmlDoctype(span) => {
            assert_eq!(
                dt_facts.resolve_span(span, raw_dt),
                Some(b"<!DOCTYPE html>".as_slice())
            );
        }
        other => panic!("expected XmlDoctype fact, got {other:?}"),
    }
}

#[test]
fn adjacent_text_and_cdata_coalesce_to_maximal_text_node() {
    let raw = b"<root><p>a<![CDATA[b]]>c</p><q>only</q><r>a<![CDATA[b]]><!-- sep -->c<![CDATA[d]]></r></root>";
    let tree = parse_xml_cst(SourceBuf::from_utf8(raw.to_vec()).unwrap()).unwrap();
    let (tape, facts, prov) = project_xml_tape(&tree).unwrap();
    assert_eq!(tape.nodes().len(), prov.len());
    let root_elem = doc_root_elem(&tape);

    // `<p>a<![CDATA[b]]>c</p>` emits a single maximal `NodeKind::Text("abc")` with `XmlCdata`.
    let p_elem = find_child_elem(&tape, root_elem, "p").unwrap();
    let p_items = elem_content_nodes(&tape, p_elem);
    assert_eq!(p_items.len(), 1);
    assert_eq!(p_items[0].0, NodeKind::Text);
    assert_eq!(node_text(&tape, p_items[0].1), "abc");
    assert_ne!(tape.nodes()[p_items[0].1].flags() & tape_flags::IN_ARENA, 0);
    let facts = facts.expect("cdata facts present");
    assert!(
        facts
            .facts_for(p_items[0].1 as u32)
            .iter()
            .any(|e| matches!(e.kind, FactKind::XmlCdata(_)))
    );

    // `<q>only</q>` stays zero-copy in source.
    let q_elem = find_child_elem(&tape, root_elem, "q").unwrap();
    let q_items = elem_content_nodes(&tape, q_elem);
    assert_eq!(q_items.len(), 1);
    assert_eq!(q_items[0].0, NodeKind::Text);
    assert_eq!(node_text(&tape, q_items[0].1), "only");
    assert_eq!(tape.nodes()[q_items[0].1].flags() & tape_flags::IN_ARENA, 0);

    // `<r>a<![CDATA[b]]><!-- sep -->c<![CDATA[d]]></r>` coalesces each side of the comment.
    let r_elem = find_child_elem(&tape, root_elem, "r").unwrap();
    let r_items = elem_content_nodes(&tape, r_elem);
    assert_eq!(r_items.len(), 3);
    assert_eq!(r_items[0].0, NodeKind::Text);
    assert_eq!(node_text(&tape, r_items[0].1), "ab");
    assert_eq!(r_items[1].0, NodeKind::Comment);
    assert_eq!(node_text(&tape, r_items[1].1), " sep ");
    assert_eq!(r_items[2].0, NodeKind::Text);
    assert_eq!(node_text(&tape, r_items[2].1), "cd");
}

#[test]
fn iterative_xml_projection_and_json_handles_400_deep_nesting() {
    let depth = 400usize;
    let mut xml = String::with_capacity(depth * 8 + 16);
    for _ in 0..depth - 1 {
        xml.push_str("<n>");
    }
    xml.push_str("<n>leaf</n>");
    for _ in 0..depth - 1 {
        xml.push_str("</n>");
    }
    let tree =
        parse_xml_cst_with_depth(SourceBuf::from_utf8(xml.into_bytes()).unwrap(), depth).unwrap();
    let (tape, _, prov) = project_xml_tape(&tree).unwrap();
    assert_eq!(tape.nodes().len(), prov.len());
    assert_eq!(tape.nodes()[0].kind(), Some(NodeKind::Document));
    // 1 Document + 400 * (Element + key) + 1 Text = 802 nodes.
    assert_eq!(tape.nodes().len(), 1 + depth * 2 + 1);

    let json = xml_tape_to_json_bytes(&tape).unwrap();
    let json_str = String::from_utf8(json).unwrap();
    assert!(json_str.contains(r#""n": "leaf""#));
    assert!(json_str.starts_with(r#"{"n": {"n": "#));
}

#[test]
fn xml_tape_packed_metadata_first_content_ws_only_and_ns_scope_table() {
    use stury::model::{hash_name16, node_ns};

    let raw = b"<html xmlns=\"http://www.w3.org/1999/xhtml\" xmlns:svg=\"http://www.w3.org/2000/svg\" lang=\"en\" svg:v=\"1\">\n  <body class=\"main\">\n    <ws xml:space=\"preserve\">   \t\n</ws><svg:svg xmlns=\"\" xmlns:svg=\"urn:shadow\"><svg:rect x=\"10\"/>plain</svg:svg>\n  </body>\n</html>";
    let tree = parse_xml_cst(SourceBuf::from_utf8(raw.to_vec()).unwrap()).unwrap();
    let (tape, _, prov) = project_xml_tape(&tree).unwrap();
    assert_eq!(tape.nodes().len(), prov.len());

    assert_eq!(tape.nodes()[0].kind(), Some(NodeKind::Document));
    let html_idx = doc_root_elem(&tape);
    let html = tape.nodes()[html_idx];
    assert_eq!(html.kind(), Some(NodeKind::Element));
    assert_eq!(html.ns_id(), node_ns::HTML);
    assert!(html.is_html_ns());
    assert!(html.has_attr_or_ns());
    assert_eq!(html.attr_count(), 2);
    assert_eq!(html.ns_decl_count(), 2);
    assert_eq!(html.name_hash16(), hash_name16(b"html"));

    // Unprefixed `lang` has ns_id == 0 (XML Namespaces §6.2); prefixed `svg:v` has custom ns_id >= 3.
    let lang_attr = tape.nodes()[html_idx + 3];
    assert_eq!(lang_attr.kind(), Some(NodeKind::Attr));
    assert_eq!(lang_attr.ns_id(), node_ns::NONE);
    assert_eq!(lang_attr.name_hash16(), hash_name16(b"lang"));
    let svg_v_attr = tape.nodes()[html_idx + 5];
    assert_eq!(svg_v_attr.kind(), Some(NodeKind::Attr));
    assert!(svg_v_attr.ns_id() >= node_ns::FIRST_INTERNED);
    assert_eq!(svg_v_attr.name_hash16(), hash_name16(b"v"));

    // O(1) `first_content` jumps directly past tag key + 2 attribute pairs to `<body>`.
    let first_c = tape.first_content(html_idx as u32);
    assert_eq!(first_c, html_idx + 6);
    assert_eq!(tape.nodes()[first_c].kind(), Some(NodeKind::Element));

    let body_idx = find_child_elem(&tape, html_idx, "body").unwrap();
    assert_eq!(first_c, body_idx);
    assert_eq!(tape.nodes()[body_idx].ns_id(), node_ns::HTML);
    assert_eq!(tape.nodes()[body_idx].attr_count(), 1);
    assert_eq!(tape.nodes()[body_idx].ns_decl_count(), 0);

    // Whitespace-only text inside `<ws xml:space="preserve">   \t\n</ws>` carries `IS_WS_ONLY`,
    // and its `xml:space` attribute resolves to built-in `node_ns::XML`.
    let ws_idx = find_child_elem(&tape, body_idx, "ws").unwrap();
    assert_eq!(tape.nodes()[ws_idx + 3].ns_id(), node_ns::XML);
    let ws_text_idx = tape.first_content(ws_idx as u32);
    assert_eq!(tape.nodes()[ws_text_idx].kind(), Some(NodeKind::Text));
    assert!(tape.nodes()[ws_text_idx].is_ws_only());

    let svg_idx = find_child_elem(&tape, body_idx, "svg:svg").unwrap();
    let svg_node = tape.nodes()[svg_idx];
    assert_eq!(svg_node.name_hash16(), hash_name16(b"svg"));
    assert_eq!(svg_node.attr_count(), 0);
    assert_eq!(svg_node.ns_decl_count(), 2);
    let svg_first = tape.first_content(svg_idx as u32);
    assert_eq!(tape.nodes()[svg_first].kind(), Some(NodeKind::Element));
    let plain_txt_idx = svg_first + tape.nodes()[svg_first].n() as usize;
    assert_eq!(tape.nodes()[plain_txt_idx].kind(), Some(NodeKind::Text));
    assert!(!tape.nodes()[plain_txt_idx].is_ws_only());

    // Sparse read-only `NsScopeTable` on `TreeTape` tracks shadowing & `xmlns=""` undeclaration.
    let scopes = tape.ns_scopes().expect("NsScopeTable attached");
    let html_def = scopes
        .resolve_in_scope(html_idx as u32, b"")
        .expect("html default ns");
    assert_eq!(
        scopes.uri_bytes(html_def),
        Some(b"http://www.w3.org/1999/xhtml".as_slice())
    );
    let svg_outer = scopes
        .resolve_in_scope(body_idx as u32, b"svg")
        .expect("inherited svg");
    assert_eq!(
        scopes.uri_bytes(svg_outer),
        Some(b"http://www.w3.org/2000/svg".as_slice())
    );
    // Inside `<svg:svg xmlns="" xmlns:svg="urn:shadow">`: default undeclared, `svg` shadowed.
    assert_eq!(scopes.resolve_in_scope(svg_idx as u32, b""), None);
    let svg_inner = scopes
        .resolve_in_scope(svg_idx as u32, b"svg")
        .expect("shadowed svg");
    assert_eq!(scopes.uri_bytes(svg_inner), Some(b"urn:shadow".as_slice()));
    let active = scopes.in_scope_namespaces(svg_idx as u32);
    assert!(
        active
            .iter()
            .any(|&(p, u)| scopes.prefix_bytes(p) == Some(b"xml".as_slice())
                && scopes.uri_bytes(u) == Some(b"http://www.w3.org/XML/1998/namespace".as_slice()))
    );
    assert!(
        active
            .iter()
            .any(|&(p, u)| scopes.prefix_bytes(p) == Some(b"svg".as_slice())
                && scopes.uri_bytes(u) == Some(b"urn:shadow".as_slice()))
    );
    assert!(
        !active
            .iter()
            .any(|&(p, _)| scopes.prefix_bytes(p) == Some(b"".as_slice()))
    );
}

#[test]
fn xml_apply_batch_minimal_edits_and_atomic_rollback() {
    use stury::ops::edit::{
        BatchEditOp, EditOptions, EditSession, EditStep, FactEdit, InsertSpec, Position, ValueSpec,
    };

    let raw = b"<config>\n  <!-- keep banner -->\n  <a id=\"1\">old_a</a>\n  <!-- keep middle -->\n  <b id=\"2\">old_b</b>\n  <c>old_c</c>\n</config>\n";
    let mut sess = EditSession::parse(raw, FormatId::Xml).unwrap();

    // Atomic rollback on error leaves session completely untouched.
    let bad = sess.apply_batch(&[
        BatchEditOp::Set {
            path: &[EditStep::Key("config"), EditStep::Key("a")],
            value: ValueSpec::String("changed".into()),
        },
        BatchEditOp::Set {
            path: &[EditStep::Key("config"), EditStep::Key("missing_elem")],
            value: ValueSpec::String("fail".into()),
        },
    ]);
    assert_eq!(bad, Err(EditError::NotFound));
    assert!(sess.tree().is_clean());

    // Coalesced batch update preserves comments & formatting with minimal TextEdits.
    sess.apply_batch(&[
        BatchEditOp::Set {
            path: &[EditStep::Key("config"), EditStep::Key("a")],
            value: ValueSpec::String("first".into()),
        },
        BatchEditOp::Set {
            path: &[EditStep::Key("config"), EditStep::Key("a")],
            value: ValueSpec::String("new_a".into()),
        },
        BatchEditOp::Set {
            path: &[EditStep::Key("config"), EditStep::Key("c")],
            value: ValueSpec::String("new_c".into()),
        },
        BatchEditOp::SetFact {
            path: &[EditStep::Key("config"), EditStep::Key("b")],
            fact: FactEdit::XmlAttr {
                name: "role".into(),
                value: "core".into(),
            },
        },
        BatchEditOp::Insert {
            container: &[EditStep::Key("config")],
            pos: Position::Last,
            spec: InsertSpec::Member {
                key: "d".into(),
                value: ValueSpec::String("new_d".into()),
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
    assert!(out.contains("<!-- keep banner -->"), "{out}");
    assert!(out.contains("<!-- keep middle -->"), "{out}");
    assert!(out.contains("<a id=\"1\">new_a</a>"), "{out}");
    assert!(out.contains("role=\"core\""), "{out}");
    assert!(out.contains("<c>new_c</c>"), "{out}");
    assert!(out.contains("<d>new_d</d>"), "{out}");
    // Verify minimal edits never rewrite the untouched `<!-- keep banner -->` prefix.
    let banner_end = raw
        .windows(20)
        .position(|w| w == b"<!-- keep banner -->")
        .unwrap()
        + 20;
    assert!(res.edits.iter().all(|e| e.start >= banner_end));
}

#[test]
fn xml_space_preserve_raw_move_comments_and_attr_toggles() {
    // 1. parse_raw_xml_element threads preserve_space on insert(Raw) & replace_raw.
    let mut s1 =
        EditSession::parse(b"<root xml:space=\"preserve\"><a/></root>", FormatId::Xml).unwrap();
    s1.insert(
        EditTarget::Path(&[EditStep::Key("root")]),
        Position::Last,
        InsertSpec::Raw("<b>   </b>".into()),
    )
    .unwrap();
    let r1 = s1.commit(verify_opts()).unwrap();
    assert_eq!(
        core::str::from_utf8(&r1.bytes).unwrap(),
        "<root xml:space=\"preserve\"><a/><b>   </b></root>"
    );

    let mut s2 =
        EditSession::parse(b"<root xml:space=\"preserve\"><a/></root>", FormatId::Xml).unwrap();
    s2.replace_raw(
        EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("a")]),
        "<b>   </b>",
    )
    .unwrap();
    let r2 = s2.commit(verify_opts()).unwrap();
    assert_eq!(
        core::str::from_utf8(&r2.bytes).unwrap(),
        "<root xml:space=\"preserve\"><b>   </b></root>"
    );

    // 2. move_xml_element strips non-comment whitespace trivia into xml:space="preserve".
    let mut sm = EditSession::parse(
        b"<root>\n  <src>\n    <!-- note -->\n    <item/> <!-- inline -->\n  </src>\n  <dst xml:space=\"preserve\"><keep/></dst>\n</root>\n",
        FormatId::Xml,
    )
    .unwrap();
    sm.move_node(
        EditTarget::Path(&[
            EditStep::Key("root"),
            EditStep::Key("src"),
            EditStep::Key("item"),
        ]),
        EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("dst")]),
        Position::Last,
    )
    .unwrap();
    let rm = sm.commit(verify_opts()).unwrap();
    let mtxt = core::str::from_utf8(&rm.bytes).unwrap();
    assert!(
        mtxt.contains("<dst xml:space=\"preserve\"><keep/><!-- note --><item xml:space=\"default\"/><!-- inline --></dst>"),
        "{mtxt}"
    );

    // 3. Comments inside xml:space="preserve" do not inject whitespace trivia.
    let mut sc = EditSession::parse(b"<p xml:space=\"preserve\"><a/></p>", FormatId::Xml).unwrap();
    sc.set_fact(
        EditTarget::Path(&[EditStep::Key("p"), EditStep::Key("a")]),
        FactEdit::HeadComment("h".into()),
    )
    .unwrap();
    sc.set_fact(
        EditTarget::Path(&[EditStep::Key("p"), EditStep::Key("a")]),
        FactEdit::InlineComment("i".into()),
    )
    .unwrap();
    sc.set_fact(
        EditTarget::Path(&[EditStep::Key("p")]),
        FactEdit::FooterComment("f".into()),
    )
    .unwrap();
    let rc = sc.commit(verify_opts()).unwrap();
    assert_eq!(
        core::str::from_utf8(&rc.bytes).unwrap(),
        "<p xml:space=\"preserve\"><!-- h --><a/><!-- i --><!-- f --></p>"
    );

    // 4. Dynamic xml:space attribute toggle promotes/demotes whitespace trivia <-> XML_TEXT.
    let mut st =
        EditSession::parse(b"<root>\n  <a>\n    <b/>\n  </a>\n</root>\n", FormatId::Xml).unwrap();
    st.set_fact(
        EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("a")]),
        FactEdit::XmlAttr {
            name: "xml:space".into(),
            value: "preserve".into(),
        },
    )
    .unwrap();
    let rt1 = st.commit(verify_opts()).unwrap();
    assert!(
        core::str::from_utf8(&rt1.bytes)
            .unwrap()
            .contains("<a xml:space=\"preserve\">")
    );

    st.delete_fact(
        EditTarget::Path(&[EditStep::Key("root"), EditStep::Key("a")]),
        FactSelector::XmlAttr("xml:space".into()),
    )
    .unwrap();
    let rt2 = st.commit(verify_opts()).unwrap();
    assert_eq!(
        core::str::from_utf8(&rt2.bytes).unwrap(),
        "<root>\n  <a>\n    <b/>\n  </a>\n</root>\n"
    );
}

#[test]
fn xml_decl_directive_token_excludes_trailing_trivia_and_roundtrips_dirty() {
    use stury::model::cst::TokenKind;

    for src in [
        "<?xml version=\"1.0\"?>\n<a/>",
        "<?xml version=\"1.0\"?> <!-- c -->\n<a/>",
    ] {
        let tree = parse_xml_cst(SourceBuf::from_utf8(src.as_bytes().to_vec()).unwrap()).unwrap();
        let directive_tid = tree
            .first_token(tree.root())
            .expect("XML declaration DIRECTIVE token");
        assert_eq!(
            tree.token(directive_tid).unwrap().kind,
            TokenKind::DIRECTIVE.0
        );
        assert_eq!(
            tree.token_bytes(directive_tid),
            b"<?xml version=\"1.0\"?>",
            "DIRECTIVE token must exclude trailing trivia for `{src}`"
        );
        assert!(
            !tree.trailing_trivia(directive_tid).is_empty(),
            "trailing newline/comment trivia must be attached separately for `{src}`"
        );
        assert_eq!(tree.render(), src.as_bytes());

        // Dirtying the document must not duplicate trailing newline/comment bytes after <?xml ...?>.
        let mut sess = EditSession::parse(src.as_bytes(), FormatId::Xml).unwrap();
        sess.set_fact(
            EditTarget::Path(&[EditStep::Key("a")]),
            FactEdit::XmlAttr {
                name: "x".into(),
                value: "1".into(),
            },
        )
        .unwrap();
        let committed = sess.commit(verify_opts()).unwrap();
        let expected = src.replace("<a/>", "<a x=\"1\"/>");
        assert_eq!(
            core::str::from_utf8(&committed.bytes).unwrap(),
            expected,
            "dirty round-trip must not duplicate XML decl trailing trivia"
        );
    }
}

#[test]
fn xml_preserves_whitespace_between_adjacent_cdata_in_tape_and_cst() {
    use stury::formats::xml::parse_xml_to_tape;
    use stury::model::{NodeKind, TreeTape};

    let cases: &[(&[u8], &[&str])] = &[
        (
            b"<root><![CDATA[hello]]>   <![CDATA[world]]></root>",
            &["hello   world"],
        ),
        (
            b"<root>hello<![CDATA[ ]]>   <![CDATA[world]]></root>",
            &["hello    world"],
        ),
        (b"<root>   <![CDATA[hello]]></root>", &["   hello"]),
        (b"<root><![CDATA[hello]]>   </root>", &["hello   "]),
        (
            b"<root><![CDATA[hello]]>   <!-- c -->   <![CDATA[world]]></root>",
            &["hello   ", "   world"],
        ),
        // Element-only indentation whitespace remains ignored when xml:space != "preserve".
        (b"<root>\n  <a/>\n</root>", &[]),
    ];

    for &(xml, expected_texts) in cases {
        let (direct_tape, _) = parse_xml_to_tape(xml).unwrap();
        let tree = parse_xml_cst(SourceBuf::from_utf8(xml.to_vec()).unwrap()).unwrap();
        assert_eq!(tree.render(), xml, "CST lossless render failed");
        let (cst_tape, _, _) = project_xml_tape(&tree).unwrap();

        let extract_texts = |tape: &TreeTape<'_>| -> Vec<String> {
            tape.nodes()
                .iter()
                .filter(|n| n.kind() == Some(NodeKind::Text))
                .map(|&n| {
                    core::str::from_utf8(tape.raw_bytes(n).unwrap())
                        .unwrap()
                        .to_string()
                })
                .collect()
        };

        let direct_texts = extract_texts(&direct_tape);
        let cst_texts = extract_texts(&cst_tape);
        let want: Vec<String> = expected_texts.iter().map(|s| (*s).to_string()).collect();
        assert_eq!(
            direct_texts,
            want,
            "direct tape mismatch for {:?}",
            core::str::from_utf8(xml)
        );
        assert_eq!(
            cst_texts,
            want,
            "CST projected tape mismatch for {:?}",
            core::str::from_utf8(xml)
        );
    }
}
