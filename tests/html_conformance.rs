//! Comprehensive conformance and integration test suite for WHATWG HTML5:
//! - Tokenizer & tree builder conformance (void tags, Adoption Agency Algorithm, implicit closing,
//!   foster parenting, RCDATA/RAWTEXT/Script, SVG/MathML foreign content, all entity forms, quirks
//!   mode, 2026 PI vs legacy mode, fragments, malformed/EOF/DoS bounds).
//! - Live `engine::nav` CSS4 and XPath 1.0 queries directly over parsed HTML `TreeTape` + `TreeFacts`.
//! - Streaming `HtmlWriter` / `write_html` serialization (void tags, rawtext, escaping, pretty/compact).
//! - Constant-RAM streaming `HtmlRewriter` (verbatim byte preservation, all mutations, selectors,
//!   1-byte chunked streaming equivalence, DoS caps).

#![cfg(feature = "fmt-html")]

use std::error::Error as _;

use stury::formats::html::{
    ContentType, HtmlError, HtmlParseOptions, HtmlRewriter, HtmlWriter, QuirksMode, RewriterConfig,
    RewriterError, SpecMode, is_void_element, parse_html, parse_html_fragment,
    parse_html_with_options, rewrite_html, write_html,
};
use stury::host::IoError;
use stury::model::facts::{FactKind, FactMask};
use stury::model::format::FormatId;
use stury::model::write::{FormatWriter, WriteError, WriteOptions};
use stury::model::{NodeKind, TreeTape};

fn serialize_compact(tape: &TreeTape<'_>) -> String {
    let opts = WriteOptions {
        compact: true,
        ..WriteOptions::default()
    };
    let bytes = write_html(tape, None, &opts).expect("write_html");
    String::from_utf8(bytes).expect("utf8")
}

// ================================================================================================
// 1. WHATWG HTML5 Tokenizer & Tree Builder Conformance
// ================================================================================================

#[test]
fn html5_void_elements_and_implicit_closing() {
    let src = b"<!DOCTYPE html><p>one<br><img src='a.png' alt=\"hi\"><hr><p>two<ul><li>a<li>b<li>c</ul><dl><dt>k1<dd>v1<dt>k2<dd>v2</dl>";
    let doc = parse_html_with_options(src, &HtmlParseOptions::default()).expect("parse");
    assert_eq!(doc.quirks_mode, QuirksMode::NoQuirks);
    let out = serialize_compact(&doc.tape);
    assert_eq!(
        out,
        "<!DOCTYPE html><html><head></head><body><p>one<br><img src=\"a.png\" alt=\"hi\"></p><hr><p>two</p><ul><li>a</li><li>b</li><li>c</li></ul><dl><dt>k1</dt><dd>v1</dd><dt>k2</dt><dd>v2</dd></dl></body></html>"
    );

    for v in [
        "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source",
        "track", "wbr", "BR", "Img",
    ] {
        assert!(is_void_element(v.as_bytes()), "{v} should be void");
    }
    assert!(!is_void_element(b"div"));
    assert!(!is_void_element(b"script"));
}

#[test]
fn html5_implicit_tables_and_foster_parenting() {
    // Implicit <tbody>, implicit </tr>/</td>/</th> closing.
    let tbl = b"<!DOCTYPE html><table><tr><th>H1<th>H2<tr><td>A<td>B</table>";
    let (tape, _) = parse_html(tbl).expect("parse table");
    assert_eq!(
        serialize_compact(&tape),
        "<!DOCTYPE html><html><head></head><body><table><tbody><tr><th>H1</th><th>H2</th></tr><tr><td>A</td><td>B</td></tr></tbody></table></body></html>"
    );

    // Foster parenting: misplaced <div> and non-whitespace text inside <table> move BEFORE <table>!
    let foster = b"<!DOCTYPE html><table><div>fostered</div>text<tr><td>cell</td></tr></table>";
    let (ftape, _) = parse_html(foster).expect("parse foster");
    assert_eq!(
        serialize_compact(&ftape),
        "<!DOCTYPE html><html><head></head><body><div>fostered</div>text<table><tbody><tr><td>cell</td></tr></tbody></table></body></html>"
    );

    // Select & implicit <option>/<optgroup> closing.
    let sel = b"<!DOCTYPE html><select><option>1<option>2<optgroup label=g><option>3</select>";
    let (stape, _) = parse_html(sel).expect("parse select");
    assert_eq!(
        serialize_compact(&stape),
        "<!DOCTYPE html><html><head></head><body><select><option>1</option><option>2</option><optgroup label=\"g\"><option>3</option></optgroup></select></body></html>"
    );
}

#[test]
fn html5_adoption_agency_and_formatting_recovery() {
    // Classic misnested formatting: `<b><i></b></i>` and `<p><b>1<i>2</b>3</i></p>`.
    let (t1, _) = parse_html(b"<!DOCTYPE html><p><b>1<i>2</b>3</i></p>").expect("aaa1");
    assert_eq!(
        serialize_compact(&t1),
        "<!DOCTYPE html><html><head></head><body><p><b>1<i>2</i></b><i>3</i></p></body></html>"
    );

    // Furthest block (<div>) inside formatting element: `<p><b>1<div>2</b>3</div></p>`.
    let (t2, _) = parse_html(b"<!DOCTYPE html><p><b>1<div>2</b>3</div></p>").expect("aaa2");
    assert_eq!(
        serialize_compact(&t2),
        "<!DOCTYPE html><html><head></head><body><p><b>1</b></p><div><b>2</b>3</div><p></p></body></html>"
    );

    // Nested formatting across block boundary without <p> auto-closing:
    let (t3, _) =
        parse_html(b"<!DOCTYPE html><div><b>1<i>2<div>3</b>4</div></i></div>").expect("aaa3");
    assert_eq!(
        serialize_compact(&t3),
        "<!DOCTYPE html><html><head></head><body><div><b>1<i>2</i></b><i><div><b>3</b>4</div></i></div></body></html>"
    );

    // Nested <a> closes prior <a> via AAA.
    let (t4, _) = parse_html(b"<!DOCTYPE html><a href=1>one<a href=2>two</a>").expect("aaa4");
    assert_eq!(
        serialize_compact(&t4),
        "<!DOCTYPE html><html><head></head><body><a href=\"1\">one</a><a href=\"2\">two</a></body></html>"
    );

    // Noah's Ark clause (max 3 identical formatting elements reconstructed).
    let (t5, _) =
        parse_html(b"<!DOCTYPE html><b class=x><b class=x><b class=x><b class=x><p>hi</p></b>")
            .expect("noah");
    let s5 = serialize_compact(&t5);
    assert!(s5.contains("<p>"), "got: {s5}");
}

#[test]
fn html5_rcdata_rawtext_script_and_leading_newline() {
    let src = b"<!DOCTYPE html><head><title>A &amp; <b>B</b></title><style>.x > .y &amp; { content: \"</p>\"; }</style></head><body><textarea>\nline1 &lt;2&gt;</textarea><pre>\nfirst</pre><script>if (a < b && c > d) { var s = \"<b>x</b>\"; }</script><script><!-- <script></script> still script -->ok()</script></body>";
    let (tape, _) = parse_html(src).expect("parse rawtext");
    let out = serialize_compact(&tape);
    assert!(
        out.contains("<title>A &amp; &lt;b&gt;B&lt;/b&gt;</title>"),
        "title rcdata: {out}"
    );
    assert!(
        out.contains("<style>.x > .y &amp; { content: \"</p>\"; }</style>"),
        "style rawtext: {out}"
    );
    assert!(
        out.contains("<textarea>line1 &lt;2&gt;</textarea>"),
        "textarea rcdata + leading LF strip: {out}"
    );
    assert!(
        out.contains("<pre>first</pre>"),
        "pre leading LF strip: {out}"
    );
    assert!(
        out.contains("<script>if (a < b && c > d) { var s = \"<b>x</b>\"; }</script>"),
        "script unescaped: {out}"
    );
    assert!(
        out.contains("<script><!-- <script></script> still script -->ok()</script>"),
        "script double-escaped: {out}"
    );
}

#[test]
fn html5_foreign_svg_and_mathml_case_preservation_and_cdata() {
    let src = b"<!DOCTYPE html><div>\
        <svg viewBox=\"0 0 100 100\" preserveAspectRatio=\"xMidYMid\">\
            <defs><linearGradient id=\"g1\"><stop offset=\"0\"/></linearGradient></defs>\
            <clipPath id=\"cp\"><rect width=\"10\" height=\"10\"/></clipPath>\
            <feGaussianBlur stdDeviation=\"2\"/>\
            <a xlink:href=\"#top\"><textPath>hi</textPath></a>\
            <foreignObject><p>HTML in SVG</p></foreignObject>\
            <desc><![CDATA[raw <tag> & data]]></desc>\
        </svg>\
        <math>\
            <mrow><mi>x</mi><mo>+</mo><mn>1</mn></mrow>\
            <csymbol definitionURL=\"http://example.com\">f</csymbol>\
            <annotation-xml encoding=\"text/html\"><span>html</span></annotation-xml>\
        </math>\
    </div>";
    let (tape, facts) = parse_html(src).expect("parse foreign");
    let out = serialize_compact(&tape);
    assert!(
        out.contains("<svg viewBox=\"0 0 100 100\" preserveAspectRatio=\"xMidYMid\">"),
        "{out}"
    );
    assert!(
        out.contains("<linearGradient id=\"g1\"><stop offset=\"0\"></stop></linearGradient>"),
        "{out}"
    );
    assert!(
        out.contains("<clipPath id=\"cp\"><rect width=\"10\" height=\"10\"></rect></clipPath>"),
        "{out}"
    );
    assert!(
        out.contains("<feGaussianBlur stdDeviation=\"2\"></feGaussianBlur>"),
        "{out}"
    );
    assert!(
        out.contains("<a xlink:href=\"#top\"><textPath>hi</textPath></a>"),
        "{out}"
    );
    assert!(
        out.contains("<foreignObject><p>HTML in SVG</p></foreignObject>"),
        "{out}"
    );
    assert!(
        out.contains("<desc>raw &lt;tag&gt; &amp; data</desc>"),
        "{out}"
    );
    assert!(
        out.contains("<csymbol definitionURL=\"http://example.com\">f</csymbol>"),
        "{out}"
    );
    assert!(
        out.contains("<annotation-xml encoding=\"text/html\"><span>html</span></annotation-xml>"),
        "{out}"
    );

    // TreeFacts must record SVG + MathML namespace scopes.
    let f = facts.expect("facts present");
    assert!(f.mask().contains(FactMask::XML_NAMESPACE));
    assert!(f.mask().contains(FactMask::XML_DOCTYPE));

    // Foreign breakout tag (`<div>` inside `<svg>`) pops back to HTML!
    let (btape, _) =
        parse_html(b"<!DOCTYPE html><svg><g><div>escaped</div></svg>").expect("breakout");
    assert_eq!(
        serialize_compact(&btape),
        "<!DOCTYPE html><html><head></head><body><svg><g></g></svg><div>escaped</div></body></html>"
    );
}

#[test]
fn html5_entities_numeric_legacy_ambiguous_and_win1252() {
    let src = b"<!DOCTYPE html><p data-url=\"?a=1&not=2&copy=3&amp;ok=1\">&amp;&lt;&gt;&quot;&copy;&copy&notit;&#65;&#x1F600;&#128;&#147;&#0;&#xD800;&#x110000;&acE;</p>";
    let (tape, _) = parse_html(src).expect("parse entities");
    let nodes = tape.nodes();
    // Find `<p>` attribute `data-url` and text node.
    let attr_val = nodes
        .iter()
        .find(|n| n.kind() == Some(NodeKind::Attr))
        .and_then(|&n| tape.raw_bytes(n))
        .expect("attr");
    // Ambiguous ampersands `&not=` and `&copy=` stay literal in attributes, while `&amp;` decodes!
    assert_eq!(
        std::str::from_utf8(attr_val).unwrap(),
        "?a=1&not=2&copy=3&ok=1"
    );

    let text_val = nodes
        .iter()
        .find(|n| n.kind() == Some(NodeKind::Text))
        .and_then(|&n| tape.raw_bytes(n))
        .expect("text");
    let s = std::str::from_utf8(text_val).unwrap();
    // &amp; &lt; &gt; &quot; &copy; &copy &notit; &#65; &#x1F600; &#128;(€) &#147;(“) &#0;(FFFD) &#xD800;(FFFD) &#x110000;(FFFD) &acE;(∾̳)
    // Note: `&notit;` matches legacy `&not` -> `¬`, leaving literal `it;` per WHATWG!
    assert_eq!(
        s,
        "&<>\"\u{00A9}\u{00A9}\u{00AC}it;A\u{1F600}\u{20AC}\u{201C}\u{FFFD}\u{FFFD}\u{FFFD}\u{223E}\u{0333}"
    );
}

#[test]
fn html5_quirks_modes_spec_modes_and_fragments() {
    let d1 =
        parse_html_with_options(b"<!DOCTYPE html><p>a</p>", &HtmlParseOptions::default()).unwrap();
    assert_eq!(d1.quirks_mode, QuirksMode::NoQuirks);

    let d2 = parse_html_with_options(b"<p>no doctype</p>", &HtmlParseOptions::default()).unwrap();
    assert_eq!(d2.quirks_mode, QuirksMode::Quirks);

    let d3 = parse_html_with_options(
        b"<!DOCTYPE HTML PUBLIC \"-//W3C//DTD HTML 4.01 Transitional//EN\"><p>q</p>",
        &HtmlParseOptions::default(),
    )
    .unwrap();
    assert_eq!(d3.quirks_mode, QuirksMode::Quirks);

    let d4 = parse_html_with_options(
        b"<!DOCTYPE HTML PUBLIC \"-//W3C//DTD HTML 4.01 Transitional//EN\" \"http://www.w3.org/TR/html4/loose.dtd\"><p>lq</p>",
        &HtmlParseOptions::default(),
    )
    .unwrap();
    assert_eq!(d4.quirks_mode, QuirksMode::LimitedQuirks);

    // SpecMode::Living2026 emits native Pi nodes for `<?target data?>`, while `<?xml ...?>` falls
    // back to a bogus comment; SpecMode::Html5LibLegacy treats all `<?...>` as comments.
    let pi_src = b"<!DOCTYPE html><?custom hello world?><?xml version=\"1.0\"?><p>ok</p>";
    let living = parse_html_with_options(
        pi_src,
        &HtmlParseOptions {
            spec_mode: SpecMode::Living2026,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        living
            .tape
            .nodes()
            .iter()
            .any(|n| n.kind() == Some(NodeKind::Pi)),
        "expected Pi node in Living2026"
    );
    let legacy = parse_html_with_options(
        pi_src,
        &HtmlParseOptions {
            spec_mode: SpecMode::Html5LibLegacy,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        !legacy
            .tape
            .nodes()
            .iter()
            .any(|n| n.kind() == Some(NodeKind::Pi)),
        "expected no Pi node in Html5LibLegacy"
    );

    // Fragment parsing in `tbody` context.
    let frag = parse_html_fragment(
        b"<tr><td>1</td><td>2</td></tr>",
        "tbody",
        &HtmlParseOptions::default(),
    )
    .expect("fragment");
    assert_eq!(
        serialize_compact(&frag.tape),
        "<tr><td>1</td><td>2</td></tr>"
    );
    assert!(matches!(
        parse_html_fragment(b"<p>x</p>", "", &HtmlParseOptions::default()),
        Err(HtmlError::InvalidOption(_))
    ));
}

#[test]
fn html5_malformed_eof_dos_caps_and_linear_scaling() {
    // Malformed & abrupt EOF inputs must never panic.
    for bad in [
        &b""[..],
        b"\xEF\xBB\xBF<p>bom\r\nline\rnext</p>",
        b"<div a=\"unclosed",
        b"<p>hi<",
        b"<p>hi</",
        b"<p></>ok</p>",
        b"<!-->",
        b"<!--->",
        b"<!-- ok --!>",
        b"<!-- unclosed",
        b"<!DOCTYPE",
        b"<script>unclosed script",
        b"<title>unclosed &amp",
        b"<a href=http://example.com/>x</a>",
        b"<div a=1 a=2>dup attr</div>",
        b"\0\0<p>nuls\0here</p>",
    ] {
        let _ = parse_html(bad).expect("tolerant HTML5 parse");
    }

    // Strict depth DoS cap returns `Err(HtmlError::DepthExceeded)`.
    let deep = "<div>".repeat(120);
    let strict_opts = HtmlParseOptions {
        max_depth: 64,
        strict_depth: true,
        ..Default::default()
    };
    assert_eq!(
        parse_html_with_options(deep.as_bytes(), &strict_opts).unwrap_err(),
        HtmlError::DepthExceeded
    );

    // Strict node-count DoS cap returns `Err(HtmlError::NodeLimitExceeded)`.
    let many = "<p>x</p>".repeat(200);
    let node_cap_opts = HtmlParseOptions {
        max_nodes: 50,
        ..Default::default()
    };
    assert_eq!(
        parse_html_with_options(many.as_bytes(), &node_cap_opts).unwrap_err(),
        HtmlError::NodeLimitExceeded
    );

    // Adversarial 10,000 nested `<div>` + 2,000 foster-parented `<table><div>` under sibling
    // folding completes rapidly in O(N) time without stack overflow or quadratic blowup.
    let mut bomb = String::with_capacity(60_000);
    for _ in 0..10_000 {
        bomb.push_str("<div>");
    }
    bomb.push_str("<p>leaf</p>");
    let fold_opts = HtmlParseOptions {
        max_depth: 512,
        strict_depth: false,
        ..Default::default()
    };
    let doc = parse_html_with_options(bomb.as_bytes(), &fold_opts).expect("folded deep parse");
    assert!(doc.tape.nodes().len() > 10_000);

    let mut foster_bomb = String::from("<table>");
    for _ in 0..2_000 {
        foster_bomb.push_str("<div>x</div>");
    }
    foster_bomb.push_str("<tr><td>end</td></tr></table>");
    let fdoc = parse_html_with_options(foster_bomb.as_bytes(), &fold_opts).expect("foster bomb");
    assert!(fdoc.tape.nodes().len() > 4_000);

    // Error::source() delegation on HtmlError & RewriterError.
    let h_err = HtmlError::Write(WriteError::Io(IoError::BrokenPipe));
    assert!(h_err.source().is_some());
    assert!(HtmlError::DepthExceeded.source().is_none());
    let r_err = RewriterError::Io(IoError::BrokenPipe);
    assert!(r_err.source().is_some());
    assert!(RewriterError::DepthExceeded.source().is_none());
}

// ================================================================================================
// 2. Integration with `engine::nav` CSS4 & XPath 1.0 over Parsed HTML `TreeTape` + `TreeFacts`
// ================================================================================================

#[cfg(feature = "query-nav")]
#[test]
fn html5_tape_queries_with_css4_and_xpath() {
    use stury::engine::nav::{
        ElementView, NavOptions, NavValue, TapeElementView, eval_nodes, eval_plan,
    };
    use stury::lang::{css, xpath};

    let html = br#"<!DOCTYPE html>
    <html lang="en">
      <head>
        <meta charset="utf-8">
        <title>Stury &amp; HTML5</title>
      </head>
      <body>
        <!-- banner -->
        <nav id="top-nav">
          <ul>
            <li><a id="l1" class="nav-link active" href="https://example.com/home">Home</a></li>
            <li><a id="l2" class="nav-link" href="https://example.com/docs">Docs</a></li>
            <li><a id="l3" class="nav-link disabled" href="/about">About</a></li>
          </ul>
        </nav>
        <main id="content">
          <h1>Welcome</h1>
          <p id="p1">First paragraph
          <p id="p2">Second <b>bold <i>italic</b> text</i></p>
          <select>
            <optgroup disabled><option id="o1">Off</option></optgroup>
            <option id="o2">On</option>
          </select>
          <svg viewBox="0 0 24 24"><clipPath id="cp1"><rect width="10" height="10"/></clipPath></svg>
        </main>
      </body>
    </html>"#;

    let (tape, facts) = parse_html(html).expect("parse html");
    let facts = facts.expect("facts present");
    assert!(facts.mask().contains(FactMask::XML_DOCTYPE));
    assert!(facts.mask().contains(FactMask::COMMENT));
    assert!(facts.mask().contains(FactMask::XML_NAMESPACE));
    assert!(
        facts
            .entries()
            .iter()
            .any(|e| matches!(e.kind, FactKind::XmlDoctype(_)))
    );
    assert!(
        facts
            .entries()
            .iter()
            .any(|e| matches!(e.kind, FactKind::Comment(_)))
    );

    let ids = |handles: &[u32]| -> Vec<String> {
        handles
            .iter()
            .map(|&h| {
                let v = TapeElementView::new(&tape, h);
                v.attr_value(b"id", false)
                    .map(|b| String::from_utf8_lossy(b).into_owned())
                    .unwrap_or_else(|| String::from_utf8_lossy(v.tag_qname()).into_owned())
            })
            .collect()
    };

    // CSS4 selectors (case-insensitive HTML tags, classes, attrs, combinators, :has, :not, :nth-child, :disabled)
    assert_eq!(
        ids(&eval_nodes(&tape, &css::compile("NAV > ul li a.active").unwrap()).unwrap()),
        vec!["l1"]
    );
    assert_eq!(
        ids(&eval_nodes(&tape, &css::compile(r#"a[href^="https://"]"#).unwrap()).unwrap()),
        vec!["l1", "l2"]
    );
    assert_eq!(
        ids(&eval_nodes(&tape, &css::compile("a.nav-link:not(.disabled)").unwrap()).unwrap()),
        vec!["l1", "l2"]
    );
    assert_eq!(
        ids(&eval_nodes(&tape, &css::compile("li:has(> a.active) > a").unwrap()).unwrap()),
        vec!["l1"]
    );
    assert_eq!(
        ids(&eval_nodes(&tape, &css::compile("h1 + p").unwrap()).unwrap()),
        vec!["p1"]
    );
    assert_eq!(
        ids(&eval_nodes(&tape, &css::compile("h1 ~ p").unwrap()).unwrap()),
        vec!["p1", "p2"]
    );
    assert_eq!(
        ids(&eval_nodes(&tape, &css::compile("option:disabled").unwrap()).unwrap()),
        vec!["o1"]
    );
    assert_eq!(
        ids(&eval_nodes(&tape, &css::compile("option:enabled").unwrap()).unwrap()),
        vec!["o2"]
    );
    // Foreign SVG camelCase tag & attribute matching!
    assert_eq!(
        ids(&eval_nodes(&tape, &css::compile("svg[viewBox] clipPath").unwrap()).unwrap()),
        vec!["cp1"]
    );

    // XPath 1.0 queries directly over parsed HTML TreeTape!
    let title = eval_plan(
        &tape,
        &xpath::compile("string(//title)").unwrap(),
        &NavOptions::default(),
    )
    .unwrap();
    assert_eq!(title.value, NavValue::String(String::from("Stury & HTML5")));

    let link_cnt = eval_plan(
        &tape,
        &xpath::compile("count(//nav[@id='top-nav']//a)").unwrap(),
        &NavOptions::default(),
    )
    .unwrap();
    assert_eq!(link_cnt.value, NavValue::Number(3.0));

    let second_href = eval_plan(
        &tape,
        &xpath::compile("string(//ul/li[2]/a/@href)").unwrap(),
        &NavOptions::default(),
    )
    .unwrap();
    assert_eq!(
        second_href.value,
        NavValue::String(String::from("https://example.com/docs"))
    );

    let comments = eval_nodes(&tape, &xpath::compile("//comment()").unwrap()).unwrap();
    assert_eq!(comments.len(), 1);
    assert_eq!(
        tape.raw_bytes(tape.nodes()[comments[0] as usize]),
        Some(b" banner ".as_slice())
    );

    let p2_text = eval_plan(
        &tape,
        &xpath::compile("normalize-space(//p[@id='p2'])").unwrap(),
        &NavOptions::default(),
    )
    .unwrap();
    assert_eq!(
        p2_text.value,
        NavValue::String(String::from("Second bold italic text"))
    );

    #[cfg(feature = "fmt-xml")]
    {
        let svg_ns = eval_plan(
            &tape,
            &xpath::compile("namespace-uri(//*[local-name()='svg'])").unwrap(),
            &NavOptions::default(),
        )
        .unwrap();
        assert_eq!(
            svg_ns.value,
            NavValue::String(String::from("http://www.w3.org/2000/svg"))
        );
    }
}

// ================================================================================================
// 3. HTML5 Serializer / Writer (`HtmlWriter` + `write_html`)
// ================================================================================================

#[test]
fn html5_writer_compact_pretty_escaping_rawtext_and_roundtrip() {
    let src = b"<!DOCTYPE html><!-- header --><html><head><meta charset=\"utf-8\"><style>body > p { color: red; }</style></head><body><p title=\"a &amp; &quot;b&quot;\">x &lt; y &amp; z\xC2\xA0end<br><img src=\"x.png\"></p><pre>  keep\n    indent</pre><script>1 < 2 && 3 > 1</script></body></html>";
    let (tape, facts) = parse_html(src).expect("parse");

    // Compact mode via `HtmlWriter` (`FormatWriter`).
    let mut writer = HtmlWriter::new(WriteOptions {
        compact: true,
        ..Default::default()
    })
    .expect("writer");
    assert_eq!(writer.format(), FormatId::Html);
    let mut out = Vec::new();
    let rep = writer
        .write_tree(&tape, facts.as_ref(), &mut out)
        .expect("write_tree");
    let fin = writer.finish(&mut out).expect("finish");
    assert_eq!(rep.bytes_written, out.len() as u64);
    assert_eq!(fin.bytes_written, out.len() as u64);
    let compact_str = String::from_utf8(out.clone()).expect("utf8");
    assert_eq!(
        compact_str,
        "<!DOCTYPE html><!-- header --><html><head><meta charset=\"utf-8\"><style>body > p { color: red; }</style></head><body><p title=\"a &amp; &quot;b&quot;\">x &lt; y &amp; z&nbsp;end<br><img src=\"x.png\"></p><pre>  keep\n    indent</pre><script>1 < 2 && 3 > 1</script></body></html>"
    );

    // Pretty mode with 2-space indent preserves `<pre>` and `<script>` verbatim while formatting block tags.
    let pretty_bytes = write_html(
        &tape,
        facts.as_ref(),
        &WriteOptions {
            compact: false,
            indent: 2,
            ..Default::default()
        },
    )
    .expect("pretty write");
    let pretty_str = String::from_utf8(pretty_bytes).expect("utf8");
    assert!(pretty_str.contains("\n  <head>"), "{pretty_str}");
    assert!(
        pretty_str.contains("<pre>  keep\n    indent</pre>"),
        "{pretty_str}"
    );
    assert!(
        pretty_str.contains("<script>1 < 2 && 3 > 1</script>"),
        "{pretty_str}"
    );

    // Round-trip: parsing compact serialized output produces identical canonical serialization!
    let (tape2, _) = parse_html(&out).expect("reparse");
    assert_eq!(serialize_compact(&tape2), compact_str);

    // Invalid indent rejected cleanly.
    assert!(matches!(
        HtmlWriter::new(WriteOptions {
            indent: 9,
            ..Default::default()
        }),
        Err(WriteError::BadOption(_))
    ));
}

// ================================================================================================
// 4. Constant-RAM Streaming `HtmlRewriter`
// ================================================================================================

#[test]
fn html_rewriter_verbatim_preservation_and_mutations() {
    // Untouched document (including quirky whitespace, single quotes, uppercase, comments, rawtext)
    // MUST round-trip byte-for-byte identically!
    let quirky = b"<!DOCTYPE HTML>\n<!-- keep  me -->\n<DIV   CLASS = 'hero'  data-x=1 >\n  Hello   &amp;  world\n  <IMG SRC='a.jpg' />\n  <script>var html = '<a href=\"unmodified\">hi</a>';</script>\n</DIV>\n";
    let untouched = rewrite_html(quirky, RewriterConfig::default(), |rw| {
        rw.on_element("span.never-matches", |el| {
            el.remove();
            Ok(())
        })?;
        Ok(())
    })
    .expect("verbatim rewrite");
    assert_eq!(
        untouched, quirky,
        "untouched HTML must be byte-for-byte identical"
    );

    // Targeted mutations: untouched siblings keep exact original spelling!
    let page = b"<!DOCTYPE html><main><DIV  class='keep'>Keep</DIV><a id=\"cta\" class=\"btn primary\" href=\"http://old.example/x\" data-drop=\"1\">Click</a><p class=\"note\">old</p><div class=\"ad\"><span>bye</span></div><div class=\"wrap\"><em>kept</em></div></main>";
    let out = rewrite_html(page, RewriterConfig::default(), |rw| {
        rw.on_element("main > a#cta.btn.primary[href^=\"http://\"]", |el| {
            assert_eq!(el.tag_name(), "a");
            assert_eq!(el.get_attribute("href"), Some("http://old.example/x"));
            el.set_attribute("href", "https://new.example/x?a=1&b=\"2\"");
            el.remove_attribute("data-drop");
            el.set_attribute("rel", "noopener");
            el.before("<!-- cta -->", ContentType::Html);
            el.prepend("[", ContentType::Text);
            el.append("]", ContentType::Text);
            el.after("!", ContentType::Text);
            Ok(())
        })?;
        rw.on_element("p.note", |el| {
            el.set_inner_content("a < b & c", ContentType::Text);
            Ok(())
        })?;
        rw.on_element("div.ad", |el| {
            el.remove();
            Ok(())
        })?;
        rw.on_element("div.wrap", |el| {
            el.remove_and_keep_content();
            Ok(())
        })?;
        Ok(())
    })
    .expect("mutated rewrite");
    let got = String::from_utf8(out).expect("utf8");
    assert_eq!(
        got,
        "<!DOCTYPE html><main><DIV  class='keep'>Keep</DIV><!-- cta --><a id=\"cta\" class=\"btn primary\" href=\"https://new.example/x?a=1&amp;b=&quot;2&quot;\" rel=\"noopener\">[Click]</a>!<p class=\"note\">a &lt; b &amp; c</p><em>kept</em></main>"
    );

    // Replace + rename + void element mutations.
    let snippet = b"<section><h2 class=\"t\">Title</h2><img src=\"a.png\"><b class=\"kill\">gone</b></section>";
    let out2 = rewrite_html(snippet, RewriterConfig::default(), |rw| {
        rw.on_element("section h2.t", |el| {
            el.set_tag_name("h3");
            Ok(())
        })?;
        rw.on_element("img[src$=\".png\"]", |el| {
            assert!(el.is_void());
            el.set_attribute("loading", "lazy");
            el.after("<figcaption>pic</figcaption>", ContentType::Html);
            Ok(())
        })?;
        rw.on_element("b.kill", |el| {
            el.replace("<span>replaced</span>", ContentType::Html);
            Ok(())
        })?;
        Ok(())
    })
    .expect("replace/rename");
    assert_eq!(
        String::from_utf8(out2).unwrap(),
        "<section><h3 class=\"t\">Title</h3><img src=\"a.png\" loading=\"lazy\"><figcaption>pic</figcaption><span>replaced</span></section>"
    );
}

#[test]
fn html_rewriter_chunked_streaming_equivalence_and_limits() {
    let input = b"<!DOCTYPE html><!-- multi-chunk comment --><html><body>\
        <ul class=\"list\">\
            <li data-k=\"a-1\">First</li>\
            <li data-k=\"b-2\">Second</li>\
        </ul>\
        <script>const x = \"<li data-k='a-1'>not real</li>\"; <!-- </li> --></script>\
        <p class=\"tail\">done</p>\
    </body></html>";

    let run_with_chunk_size = |chunk_sz: usize| -> Vec<u8> {
        let mut rw = HtmlRewriter::new(RewriterConfig::default(), Vec::new());
        rw.on_element("ul.list > li[data-k|=\"a\"], p.tail", |el| {
            el.set_attribute("data-hit", "yes");
            el.prepend("*", ContentType::Text);
            Ok(())
        })
        .unwrap();
        for chunk in input.chunks(chunk_sz) {
            rw.write(chunk).unwrap();
        }
        rw.end().unwrap()
    };

    let whole = run_with_chunk_size(input.len());
    let expected = "<!DOCTYPE html><!-- multi-chunk comment --><html><body>\
        <ul class=\"list\">\
            <li data-k=\"a-1\" data-hit=\"yes\">*First</li>\
            <li data-k=\"b-2\">Second</li>\
        </ul>\
        <script>const x = \"<li data-k='a-1'>not real</li>\"; <!-- </li> --></script>\
        <p class=\"tail\" data-hit=\"yes\">*done</p>\
    </body></html>";
    assert_eq!(String::from_utf8(whole.clone()).unwrap(), expected);

    // Every streaming chunk boundary (1, 2, 3, 5, 7, 13 bytes) MUST match whole-buffer output!
    for sz in [1, 2, 3, 5, 7, 13] {
        assert_eq!(
            run_with_chunk_size(sz),
            whole,
            "chunk size {sz} diverged from whole-buffer output"
        );
    }

    // Invalid selectors rejected cleanly.
    let mut bad_rw = HtmlRewriter::new(RewriterConfig::default(), Vec::new());
    for bad in ["", "div,", "#", ".", "[attr", "div >"] {
        assert!(
            matches!(
                bad_rw.on_element(bad, |_| Ok(())),
                Err(RewriterError::InvalidSelector(_))
            ),
            "expected InvalidSelector for {bad:?}"
        );
    }

    // Depth limit enforced.
    let mut depth_rw = HtmlRewriter::new(
        RewriterConfig {
            max_depth: 8,
            ..Default::default()
        },
        Vec::new(),
    );
    assert_eq!(
        depth_rw.write("<div>".repeat(20).as_bytes()),
        Err(RewriterError::DepthExceeded)
    );

    // Unclosed-token carry buffer limit enforced.
    let mut buf_rw = HtmlRewriter::new(
        RewriterConfig {
            max_buffer_bytes: 32,
            ..Default::default()
        },
        Vec::new(),
    );
    assert_eq!(
        buf_rw.write(b"<div class=\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
        Err(RewriterError::BufferExceeded)
    );

    // Multi-byte UTF-8 attribute selector prefix/suffix/escape safety (must never panic on char boundaries)
    // and double-escaped `<script><!-- <script></script> --></script>` preservation.
    let utf8_doc =
        "<p title=\"é\" data-lang=\"é-1\">ok</p><script><!-- <script></script> <p title=\"é\"></p> --></script>".as_bytes();
    let utf8_out = rewrite_html(utf8_doc, RewriterConfig::default(), |rw| {
        rw.on_element(
            r#"p[title^="a"], p[title$="a"], p[data-lang|="a"], p[title="\é"]"#,
            |el| {
                el.set_attribute("data-utf8", "1");
                Ok(())
            },
        )?;
        Ok(())
    })
    .expect("utf8 rewriter");
    assert_eq!(
        String::from_utf8(utf8_out).unwrap(),
        "<p title=\"é\" data-lang=\"é-1\" data-utf8=\"1\">ok</p><script><!-- <script></script> <p title=\"é\"></p> --></script>"
    );

    // Overly deep CSS selector rejected cleanly (no recursion stack overflow).
    let deep_sel = "div ".repeat(100) + "span";
    let mut deep_sel_rw = HtmlRewriter::new(RewriterConfig::default(), Vec::new());
    assert!(matches!(
        deep_sel_rw.on_element(&deep_sel, |_| Ok(())),
        Err(RewriterError::InvalidSelector(_))
    ));
}

#[test]
fn html_rewriter_chunked_script_double_escaped_state_consistency() {
    let input = b"<script><!-- 1234567890123<script>a</script><p class=\"x\">INSIDE</p> --></script><p class=\"x\">OUTSIDE</p>";
    let run = |src: &[u8], chunk_sz: usize| -> String {
        let mut rw = HtmlRewriter::new(RewriterConfig::default(), Vec::new());
        rw.on_element("p.x", |el| {
            el.set_attribute("data-hit", "1");
            Ok(())
        })
        .unwrap();
        for c in src.chunks(chunk_sz) {
            rw.write(c).unwrap();
        }
        String::from_utf8(rw.end().unwrap()).unwrap()
    };
    let expected = "<script><!-- 1234567890123<script>a</script><p class=\"x\">INSIDE</p> --></script><p class=\"x\" data-hit=\"1\">OUTSIDE</p>";
    for sz in [1, 2, 3, 5, 7, 13, 17, input.len()] {
        assert_eq!(run(input, sz), expected, "chunk size {sz}");
    }

    // Script comment dash-dash close (`<!-->`, `<!--->`, `<!---->`) exits comment state immediately.
    for prefix in [
        &b"<script><!--><script></script><p class=\"x\">real</p>"[..],
        b"<script><!---><script></script><p class=\"x\">real</p>",
        b"<script><!----><script></script><p class=\"x\">real</p>",
    ] {
        let (tape, _) = parse_html(prefix).expect("parse script dash-dash");
        let ser = serialize_compact(&tape);
        assert!(
            ser.ends_with("<p class=\"x\">real</p></body></html>"),
            "parsed {ser}"
        );
        let want_rw = String::from_utf8_lossy(prefix)
            .replace("<p class=\"x\">", "<p class=\"x\" data-hit=\"1\">");
        for sz in [1, 2, 3, 5, prefix.len()] {
            assert_eq!(run(prefix, sz), want_rw, "dash-dash chunk size {sz}");
        }
    }
}

#[test]
fn html_rewriter_unquoted_attribute_and_end_tag_quote_boundaries() {
    let run = |src: &[u8], chunk_sz: usize| -> String {
        let mut rw = HtmlRewriter::new(RewriterConfig::default(), Vec::new());
        rw.on_element("p.x", |el| {
            el.set_attribute("data-ok", "1");
            Ok(())
        })
        .unwrap();
        for c in src.chunks(chunk_sz) {
            rw.write(c).unwrap();
        }
        String::from_utf8(rw.end().unwrap()).unwrap()
    };

    // Quotes inside unquoted attribute values or attribute names must remain literal.
    let unquoted =
        b"<a data-x=it's data-y=a\"b data-z'w=1 href=\"/home\"><p class=\"x\">Secret</p></a>";
    assert_eq!(
        run(unquoted, unquoted.len()),
        "<a data-x=it's data-y=a\"b data-z'w=1 href=\"/home\"><p class=\"x\" data-ok=\"1\">Secret</p></a>"
    );
    assert_eq!(run(unquoted, 1), run(unquoted, unquoted.len()));

    // Quoted `>` inside end tag attributes must not prematurely close the end tag.
    let end_q = b"<div><p class=\"x\">in</p></div data-a=\"1>2\"><p class=\"x\">out</p>";
    assert_eq!(
        run(end_q, end_q.len()),
        "<div><p class=\"x\" data-ok=\"1\">in</p></div data-a=\"1>2\"><p class=\"x\" data-ok=\"1\">out</p>"
    );

    let script_end_q = b"<script>var a=1;</script data-a=\"1>2\"><p class=\"x\">out</p>";
    let want_sq = "<script>var a=1;</script data-a=\"1>2\"><p class=\"x\" data-ok=\"1\">out</p>";
    for sz in [1, 3, 7, script_end_q.len()] {
        assert_eq!(run(script_end_q, sz), want_sq, "script end quote sz {sz}");
    }
}

#[test]
fn html5_foster_parented_text_and_repeated_root_attr_merge_linear_scaling() {
    // Interleaved foster-parented text + CR-normalized comments must coalesce in linear time.
    let n = 2_000usize;
    let mut foster = String::with_capacity(n * 270 + 32);
    foster.push_str("<table>");
    let chunk = "a".repeat(256);
    for _ in 0..n {
        foster.push_str(&chunk);
        foster.push_str("<!--\r-->");
    }
    foster.push_str("</table>");
    let (ftape, _) = parse_html(foster.as_bytes()).expect("foster text");
    let text_len: usize = ftape
        .nodes()
        .iter()
        .filter(|node| node.kind() == Some(NodeKind::Text))
        .filter_map(|&node| ftape.raw_bytes(node))
        .map(<[u8]>::len)
        .sum();
    assert_eq!(text_len, n * 256);

    // Repeated `<html>` and `<body>` attribute merging must scale linearly with first-attr-wins.
    let k_html = 4_000usize;
    let mut merge_doc = String::with_capacity(k_html * 24 + 40_000);
    merge_doc.push_str("<!DOCTYPE html><html a0=\"first\"><body>");
    for i in 0..k_html {
        use std::fmt::Write as _;
        let _ = write!(merge_doc, "<html a{i}=\"v{i}\">");
    }
    for i in 0..2_000usize {
        use std::fmt::Write as _;
        let _ = write!(merge_doc, "<body b{i}=\"w{i}\">");
    }
    merge_doc.push_str("<body b0=\"override\"></body></html>");
    let (mtape, _) = parse_html(merge_doc.as_bytes()).expect("repeated attr merge");
    let mser = serialize_compact(&mtape);
    assert!(mser.contains("<html a0=\"first\" a1=\"v1\""));
    assert!(mser.contains("a3999=\"v3999\""));
    assert!(mser.contains("<body b0=\"w0\" b1=\"w1\""));
    assert!(!mser.contains("override"));

    // Large attribute list on a single tag must scale linearly in both parser and rewriter.
    let mut wide = String::from("<div a0=\"first\"");
    for i in 0..4_000usize {
        use std::fmt::Write as _;
        let _ = write!(wide, " a{i}=\"{i}\"");
    }
    wide.push_str("></div>");
    let (wtape, _) = parse_html(wide.as_bytes()).expect("wide attrs parse");
    let wser = serialize_compact(&wtape);
    assert!(wser.contains("<div a0=\"first\" a1=\"1\""));
    assert!(wser.contains("a3999=\"3999\""));

    let mut attr_count = 0usize;
    {
        let mut rw = HtmlRewriter::new(RewriterConfig::default(), Vec::new());
        rw.on_element("div", |el| {
            attr_count = el.attributes().len();
            assert_eq!(el.get_attribute("a0"), Some("first"));
            assert_eq!(el.get_attribute("a3999"), Some("3999"));
            Ok(())
        })
        .unwrap();
        rw.write(wide.as_bytes()).unwrap();
        let _ = rw.end().unwrap();
    }
    assert_eq!(attr_count, 4_000);
}

#[test]
fn html_rewriter_deep_descendant_selector_linear_matching() {
    let deep = format!("{}<a></a>", "<div>".repeat(40));
    let mut sel = String::from("span");
    for _ in 0..19 {
        sel.push_str(" div");
    }
    sel.push_str(" a");
    let mut hits = 0usize;
    let out = {
        let mut rw = HtmlRewriter::new(RewriterConfig::default(), Vec::new());
        rw.on_element(&sel, |_| {
            hits += 1;
            Ok(())
        })
        .unwrap();
        rw.write(deep.as_bytes()).unwrap();
        rw.end().unwrap()
    };
    assert_eq!(hits, 0);
    assert_eq!(out, deep.as_bytes());

    // Mixed child `>` and descendant ` ` chains match accurately.
    let doc = b"<div><section><article><div><ul><li><a id=\"y\">ok</a></li></ul></div></article></section></div>";
    let out_mixed = rewrite_html(doc, RewriterConfig::default(), |rw| {
        rw.on_element("div > section div > ul > li a", |el| {
            el.set_attribute("data-match", "yes");
            Ok(())
        })?;
        rw.on_element("div > article a", |el| {
            el.set_attribute("data-wrong", "1");
            Ok(())
        })?;
        Ok(())
    })
    .expect("mixed combinators");
    let mixed_str = String::from_utf8(out_mixed).unwrap();
    assert!(mixed_str.contains("data-match=\"yes\""), "{mixed_str}");
    assert!(!mixed_str.contains("data-wrong"), "{mixed_str}");
}

#[test]
fn html5_adoption_agency_inner_limit_and_anchor_scope() {
    // AAA `inner > 3` must still remove skipped formatting elements (`<i>`) from the open-element
    // stack so `z` lands in `<body>` after `</u>` rather than teleporting inside `<i>`.
    let (t1, _) = parse_html(b"<!DOCTYPE html><b><i><u><s><em><div>x</b>y</div></em></s></u>z")
        .expect("aaa inner limit");
    assert_eq!(
        serialize_compact(&t1),
        "<!DOCTYPE html><html><head></head><body><b><i><u><s><em></em></s></u></i></b><u><s><em><div><b>x</b>y</div></em></s></u>z</body></html>"
    );

    // Formatting element behind a default-scope barrier (`<object>`) must not be adopted across it.
    let (t2, _) =
        parse_html(b"<!DOCTYPE html><b><object><b>x</b></object>y</b>").expect("aaa barrier");
    assert_eq!(
        serialize_compact(&t2),
        "<!DOCTYPE html><html><head></head><body><b><object><b>x</b></object>y</b></body></html>"
    );

    // Nested `<a>` inside `<template>` or `<object>` must only close the inner `<a>` after the
    // marker, leaving the outer `<a href="1">` open for trailing text `z`.
    for container in ["template", "object"] {
        let src = format!(
            "<!DOCTYPE html><a href=1><{container}><a href=2>x<a href=3>y</{container}>z</a>"
        );
        let (tape, _) = parse_html(src.as_bytes()).expect("nested anchor barrier");
        let out = serialize_compact(&tape);
        assert!(
            out.contains(&format!("</{container}>z</a>")),
            "outer <a> must still wrap z for <{container}>, got: {out}"
        );
    }
}

#[test]
fn html5_living2026_select_option_optgroup_nesting() {
    let cases = [
        (
            "<!DOCTYPE html><select><div><option>1</option></select><p>after</p>",
            "<!DOCTYPE html><html><head></head><body><select><div><option>1</option></div></select><p>after</p></body></html>",
        ),
        (
            "<!DOCTYPE html><select><option>a<select><option>b</select>",
            "<!DOCTYPE html><html><head></head><body><select><option>a</option></select><option>b</option></body></html>",
        ),
        (
            "<!DOCTYPE html><select><option><span>1<option>2</select>",
            "<!DOCTYPE html><html><head></head><body><select><option><span>1</span></option><option>2</option></select></body></html>",
        ),
        (
            "<!DOCTYPE html><select><option><div>1</option></select>",
            "<!DOCTYPE html><html><head></head><body><select><option><div>1</div></option></select></body></html>",
        ),
        (
            "<!DOCTYPE html><select><optgroup label=a><div><option>1</optgroup><option>2</select>",
            "<!DOCTYPE html><html><head></head><body><select><optgroup label=\"a\"><div><option>1</option></div></optgroup><option>2</option></select></body></html>",
        ),
    ];
    for (input, expected) in cases {
        let (tape, _) = parse_html(input.as_bytes()).expect("select living2026");
        assert_eq!(serialize_compact(&tape), expected, "input: {input}");
    }
}

#[test]
fn html5_foreign_namespace_scopes_and_container_len_consistency() {
    // `container_len` for the same HTML subtree must be identical regardless of whether foreign
    // `<svg>` namespace scopes exist elsewhere in the document.
    let (plain, _) = parse_html(b"<!DOCTYPE html><div a=1 b=2><p>x</p></div>").expect("plain");
    let (with_svg, _) =
        parse_html(b"<!DOCTYPE html><div a=1 b=2><p>x</p></div><svg></svg>").expect("with_svg");
    let div_len = |tape: &TreeTape<'_>| -> Option<u32> {
        tape.nodes().iter().enumerate().find_map(|(i, &n)| {
            (n.kind() == Some(NodeKind::Element)
                && tape.raw_bytes(tape.nodes()[i + 1]) == Some(b"div".as_slice()))
            .then(|| tape.container_len(i as u32))
            .flatten()
        })
    };
    assert_eq!(div_len(&plain), div_len(&with_svg));

    #[cfg(all(feature = "query-nav", feature = "fmt-xml"))]
    {
        use stury::engine::nav::{NavOptions, NavValue, eval_plan};
        use stury::lang::xpath;

        let src = b"<!DOCTYPE html><svg><foreignObject><p>hi</p></foreignObject><a xlink:href=\"#top\">link</a></svg><math><annotation-xml encoding=\"text/html\"><span>ok</span></annotation-xml></math>";
        let (tape, _) = parse_html(src).expect("foreign ns");
        let eval_str = |expr: &str| {
            eval_plan(
                &tape,
                &xpath::compile(expr).unwrap(),
                &NavOptions::default(),
            )
            .unwrap()
            .value
        };
        assert_eq!(eval_str("count(//p)"), NavValue::Number(1.0));
        assert_eq!(
            eval_str("namespace-uri(//*[local-name()='p'])"),
            NavValue::String(String::new())
        );
        assert_eq!(
            eval_str("namespace-uri(//*[local-name()='span'])"),
            NavValue::String(String::new())
        );
        assert_eq!(
            eval_str("namespace-uri(//*[local-name()='svg'])"),
            NavValue::String(String::from("http://www.w3.org/2000/svg"))
        );
        assert_eq!(
            eval_str("namespace-uri(//*[local-name()='math'])"),
            NavValue::String(String::from("http://www.w3.org/1998/Math/MathML"))
        );
        assert_eq!(
            eval_str("namespace-uri(//@*[local-name()='href'])"),
            NavValue::String(String::from("http://www.w3.org/1999/xlink"))
        );
    }
}

#[test]
fn html5_sibling_folded_depth_limit_preserves_ancestors() {
    let opts = HtmlParseOptions {
        max_depth: 4,
        strict_depth: false,
        ..Default::default()
    };
    let doc = parse_html_with_options(
        b"<!DOCTYPE html><div><div><script>alert(1)</script>after</div></div>",
        &opts,
    )
    .expect("folded script");
    assert_eq!(
        serialize_compact(&doc.tape),
        "<!DOCTYPE html><html><head></head><body><div><div><script>alert(1)</script>after</div></div></body></html>"
    );

    // Folded formatting elements at depth limit must not enter AFE or clone on later text tokens.
    let fmt_doc = parse_html_with_options(
        b"<!DOCTYPE html><div><div><b>a</b><i>b</i><span>c</span></div></div>",
        &opts,
    )
    .expect("folded formatting");
    assert_eq!(
        serialize_compact(&fmt_doc.tape),
        "<!DOCTYPE html><html><head></head><body><div><div><b></b>a<i></i>b<span></span>c</div></div></body></html>"
    );
}

#[test]
fn html_rewriter_html5_semantics_and_mutation_combinations() {
    // 1. HTML elements ignore `/>` self-closing slash; foreign SVG elements honor `/>` and camelCase.
    let self_close = b"<script/><p class=\"x\">in script</p></script><div class=\"a\"/>secret</div><svg viewBox=\"0 0 10 10\"><rect width=\"10\"/><p class=\"x\">after rect</p></svg>";
    let out1 = rewrite_html(self_close, RewriterConfig::default(), |rw| {
        rw.on_element("p.x", |el| {
            el.set_attribute("data-hit", "1");
            Ok(())
        })?;
        rw.on_element("div.a", |el| {
            el.remove();
            Ok(())
        })?;
        rw.on_element("svg", |el| {
            el.set_attribute("viewBox", "0 0 20 20");
            Ok(())
        })?;
        Ok(())
    })
    .expect("self-closing semantics");
    assert_eq!(
        String::from_utf8(out1).unwrap(),
        "<script/><p class=\"x\">in script</p></script><svg viewBox=\"0 0 20 20\"><rect width=\"10\"/><p class=\"x\" data-hit=\"1\">after rect</p></svg>"
    );

    // 2. `<plaintext>` consumes the rest of the stream verbatim.
    let plain = b"<p class=\"x\">before</p><plaintext><p class=\"x\">plain</p></plaintext><p class=\"x\">still plain</p>";
    let out2 = rewrite_html(plain, RewriterConfig::default(), |rw| {
        rw.on_element("p.x", |el| {
            el.set_attribute("data-hit", "1");
            Ok(())
        })?;
        Ok(())
    })
    .expect("plaintext");
    assert_eq!(
        String::from_utf8(out2).unwrap(),
        "<p class=\"x\" data-hit=\"1\">before</p><plaintext><p class=\"x\">plain</p></plaintext><p class=\"x\">still plain</p>"
    );

    // 3. `<![CDATA[` is bogus comment in HTML context, but true CDATA inside foreign SVG context.
    let cdata = b"<![CDATA[ > <p class=\"x\">html</p> ]]><svg><g><![CDATA[ > <p class=\"x\">svg</p> ]]></g></svg>";
    let out3 = rewrite_html(cdata, RewriterConfig::default(), |rw| {
        rw.on_element("p.x", |el| {
            el.set_attribute("data-hit", "1");
            Ok(())
        })?;
        Ok(())
    })
    .expect("cdata gating");
    assert_eq!(
        String::from_utf8(out3).unwrap(),
        "<![CDATA[ > <p class=\"x\" data-hit=\"1\">html</p> ]]><svg><g><![CDATA[ > <p class=\"x\">svg</p> ]]></g></svg>"
    );

    // 4. Implicit closing for `<li>` and `<p>` (including while suppressing removed `<p>`).
    let implicit = b"<ul><li>a<li>b</ul><p class=\"rm\">one<p class=\"keep\">two</p><p>rest</p>";
    let out4 = rewrite_html(implicit, RewriterConfig::default(), |rw| {
        rw.on_element("ul > li", |el| {
            el.set_attribute("data-li", "1");
            Ok(())
        })?;
        rw.on_element("p.rm", |el| {
            el.remove();
            Ok(())
        })?;
        Ok(())
    })
    .expect("implicit closing");
    assert_eq!(
        String::from_utf8(out4).unwrap(),
        "<ul><li data-li=\"1\">a<li data-li=\"1\">b</ul><p class=\"keep\">two</p><p>rest</p>"
    );

    // 5. `remove_and_keep_content` combined with `replace` vs `prepend`/`append`.
    let combo = b"<div class=\"a\">OLD</div><div class=\"b\">MID</div>";
    let out5 = rewrite_html(combo, RewriterConfig::default(), |rw| {
        rw.on_element("div.a", |el| {
            el.remove_and_keep_content();
            el.replace("<span>NEW</span>", ContentType::Html);
            Ok(())
        })?;
        rw.on_element("div.b", |el| {
            el.remove_and_keep_content();
            el.prepend("[", ContentType::Text);
            el.append("]", ContentType::Text);
            Ok(())
        })?;
        Ok(())
    })
    .expect("mutation combos");
    assert_eq!(String::from_utf8(out5).unwrap(), "<span>NEW</span>[MID]");
}

#[test]
fn html5_tokenizer_serializer_and_roundtrip_edge_cases() {
    // 1. EOF in comment end-dash state strips single trailing `-`.
    let (c1, _) = parse_html(b"<!--foo-").expect("comment end-dash");
    assert_eq!(
        serialize_compact(&c1),
        "<!--foo--><html><head></head><body></body></html>"
    );
    let (c2, _) = parse_html(b"<!---").expect("comment triple-dash eof");
    assert_eq!(
        serialize_compact(&c2),
        "<!----><html><head></head><body></body></html>"
    );

    // 2. `Living2026` PI without `?>` before `>` falls back to bogus comment without swallowing HTML.
    let (pi_doc, _) = parse_html(b"<!DOCTYPE html><?foo><p>hi</p><?bar?>").expect("pi fallback");
    assert_eq!(
        serialize_compact(&pi_doc),
        "<!DOCTYPE html><!--?foo--><html><head></head><body><p>hi</p><?bar?></body></html>"
    );

    // 3. Malformed DOCTYPE junk / `>` inside quotes forces quirks; CR/NUL in raw DOCTYPE normalized.
    let dq1 = parse_html_with_options(
        b"<!DOCTYPE html PUBLIC \"-//W3C//DTD XHTML 1.0 Strict//EN\" bogus>",
        &HtmlParseOptions::default(),
    )
    .expect("doctype junk");
    assert_eq!(dq1.quirks_mode, QuirksMode::Quirks);
    let dq2 = parse_html_with_options(
        b"<!DOCTYPE html PUBLIC \"foo>bar\">",
        &HtmlParseOptions::default(),
    )
    .expect("doctype gt in quote");
    assert_eq!(dq2.quirks_mode, QuirksMode::Quirks);
    let dq3 = parse_html_with_options(b"<!DOCTYPE html\r\n><p>a</p>", &HtmlParseOptions::default())
        .expect("doctype crlf");
    assert!(!serialize_compact(&dq3.tape).contains('\r'));

    // 4. All-NUL text after closed `<p>` does not reconstruct active formatting elements.
    let (nul_doc, _) = parse_html(b"<!DOCTYPE html><p><b>a</p>\0").expect("nul no afe");
    assert_eq!(
        serialize_compact(&nul_doc),
        "<!DOCTYPE html><html><head></head><body><p><b>a</b></p></body></html>"
    );

    // 5. Obsolete void elements serialize without closing tags per WHATWG §13.3.
    let (ov_doc, _) = parse_html(b"<!DOCTYPE html><object><param name=x value=1></object><keygen>")
        .expect("obsolete void");
    let ov_ser = serialize_compact(&ov_doc);
    assert!(
        ov_ser.contains("<param name=\"x\" value=\"1\">"),
        "{ov_ser}"
    );
    assert!(!ov_ser.contains("</param>"), "{ov_ser}");
    assert!(!ov_ser.contains("</keygen>"), "{ov_ser}");

    // 6. Pretty-printing preserves inline sibling elements on a single line (no added whitespace).
    let (inl_doc, _) =
        parse_html(b"<!DOCTYPE html><p><span>a</span><span>b</span></p>").expect("inline");
    let pretty = String::from_utf8(
        write_html(
            &inl_doc,
            None,
            &WriteOptions {
                compact: false,
                indent: 2,
                ..Default::default()
            },
        )
        .expect("pretty inline"),
    )
    .unwrap();
    assert!(
        pretty.contains("<p><span>a</span><span>b</span></p>"),
        "{pretty}"
    );

    // 7. Leading newline inside `<pre>`/`<textarea>` round-trips losslessly.
    for tag in ["pre", "textarea"] {
        let src = format!("<!DOCTYPE html><{tag}>\n\nhello</{tag}>");
        let (t1, _) = parse_html(src.as_bytes()).expect("roundtrip 1");
        let s1 = serialize_compact(&t1);
        assert!(
            s1.contains(&format!("<{tag}>\n\nhello</{tag}>")),
            "s1: {s1}"
        );
        let (t2, _) = parse_html(s1.as_bytes()).expect("roundtrip 2");
        assert_eq!(serialize_compact(&t2), s1);
    }
}

#[test]
fn html5_noahs_ark_exact_16_attrs_deduplication() {
    for attr_count in [15usize, 16, 17] {
        let mut tag = String::from("<b");
        for i in 0..attr_count {
            use std::fmt::Write as _;
            let _ = write!(tag, " a{i}=\"{i}\"");
        }
        tag.push('>');
        let mut src = String::from("<!DOCTYPE html><p>");
        for _ in 0..20 {
            src.push_str(&tag);
        }
        src.push_str("first</p><p>second</p>");
        let (tape, _) = parse_html(src.as_bytes()).expect("parse noah attrs");
        let ser = serialize_compact(&tape);
        let second_p = ser.rsplit("<p>").next().expect("second <p>");
        let reconstructed = second_p.matches("<b ").count();
        assert_eq!(
            reconstructed, 3,
            "attr_count={attr_count}: expected 3 reconstructed <b> in second <p>, got {reconstructed} in {ser}"
        );
    }
}

#[test]
fn html_rewriter_foreign_breakout_autoclose_inner_keep_and_long_script_dashes() {
    // 1. WHATWG FOREIGN_BREAKOUT (`<div>`, `<font color=...>` inside `<svg>`/`<math>`) pops back
    //    to the nearest HTML/integration frame so `<script>` enters ScriptData and ignores JS HTML.
    let breakout_cases = [
        "<svg><div><script>var s = \"<p class='x'>XSS</p>\";</script></div></svg>",
        "<math><font color=\"red\"><script>var s = \"<p class='x'>XSS</p>\";</script></font></math>",
        "<svg><foreignObject><svg><div><script>var s = \"<p class='x'>XSS</p>\";</script></div></svg></foreignObject></svg>",
    ];
    for src in breakout_cases {
        let out = rewrite_html(src.as_bytes(), RewriterConfig::default(), |rw| {
            rw.on_element("p.x", |el| {
                el.set_attribute("data-pwn", "1");
                Ok(())
            })?;
            Ok(())
        })
        .expect("foreign breakout");
        assert_eq!(String::from_utf8(out).unwrap(), src, "case: {src}");
    }
    // `<foreignObject>` ancestor remains on stack after inner `<svg>` breakout.
    let fo_src = b"<svg><foreignObject><svg><div class=\"in\">ok</div></svg></foreignObject></svg>";
    let fo_out = rewrite_html(fo_src, RewriterConfig::default(), |rw| {
        rw.on_element("svg > foreignObject > div.in", |el| {
            el.set_attribute("data-ok", "1");
            Ok(())
        })?;
        Ok(())
    })
    .expect("foreignObject integration");
    assert_eq!(
        String::from_utf8(fo_out).unwrap(),
        "<svg><foreignObject><svg><div class=\"in\" data-ok=\"1\">ok</div></svg></foreignObject></svg>"
    );

    // 2. Implicit closing for `<caption>`, `<form>`/`<xmp>` closing `<p>`, and `<select>` closing `<select>`.
    let c1 = rewrite_html(
        b"<table><caption class=\"rm\">Cap<tr><td>Keep</td></tr></table>",
        RewriterConfig::default(),
        |rw| {
            rw.on_element("caption.rm", |el| {
                el.remove();
                Ok(())
            })?;
            Ok(())
        },
    )
    .expect("caption autoclose");
    assert_eq!(
        String::from_utf8(c1).unwrap(),
        "<table><tr><td>Keep</td></tr></table>"
    );

    let c2 = rewrite_html(
        b"<p class=\"rm\">one<form><p class=\"keep\">two</p></form><p>after</p>",
        RewriterConfig::default(),
        |rw| {
            rw.on_element("p.rm", |el| {
                el.remove();
                Ok(())
            })?;
            Ok(())
        },
    )
    .expect("form closes p");
    assert_eq!(
        String::from_utf8(c2).unwrap(),
        "<form><p class=\"keep\">two</p></form><p>after</p>"
    );

    let c3 = rewrite_html(
        b"<p class=\"rm\">one<xmp><p>raw</p></xmp><p>after</p>",
        RewriterConfig::default(),
        |rw| {
            rw.on_element("p.rm", |el| {
                el.remove();
                Ok(())
            })?;
            Ok(())
        },
    )
    .expect("xmp closes p");
    assert_eq!(
        String::from_utf8(c3).unwrap(),
        "<xmp><p>raw</p></xmp><p>after</p>"
    );

    let c4 = rewrite_html(
        b"<select><option class=\"rm\">1<select><option class=\"keep\">2</select>",
        RewriterConfig::default(),
        |rw| {
            rw.on_element("option.rm", |el| {
                el.remove();
                Ok(())
            })?;
            Ok(())
        },
    )
    .expect("select closes select");
    assert_eq!(
        String::from_utf8(c4).unwrap(),
        "<select><select><option class=\"keep\">2</select>"
    );

    // 3. `set_inner_content` + `remove_and_keep_content` emits inner override in either order.
    let inner_keep = rewrite_html(
        b"<div class=\"a\">OLD</div><div class=\"b\">OLD</div>",
        RewriterConfig::default(),
        |rw| {
            rw.on_element("div.a", |el| {
                el.set_inner_content("NEW1", ContentType::Text);
                el.remove_and_keep_content();
                Ok(())
            })?;
            rw.on_element("div.b", |el| {
                el.remove_and_keep_content();
                el.set_inner_content("NEW2", ContentType::Text);
                Ok(())
            })?;
            Ok(())
        },
    )
    .expect("inner + remove_and_keep_content");
    assert_eq!(String::from_utf8(inner_keep).unwrap(), "NEW1NEW2");

    // 4. Long `-` runs after `<!--` inside `<script>` stream in bounded carry buffer.
    let dashes = "-".repeat(128);
    let long_dash_open = format!(
        "<script><!--{dashes}a<script></script><p class=\"x\">in</p>--></script><p class=\"x\">out</p>"
    );
    let long_dash_close = format!("<script><!--{dashes}><script></script><p class=\"x\">out</p>");
    let cfg = RewriterConfig {
        max_buffer_bytes: 32,
        ..Default::default()
    };
    for (src, want) in [
        (
            long_dash_open.as_bytes(),
            format!(
                "<script><!--{dashes}a<script></script><p class=\"x\">in</p>--></script><p class=\"x\" data-ok=\"1\">out</p>"
            ),
        ),
        (
            long_dash_close.as_bytes(),
            format!("<script><!--{dashes}><script></script><p class=\"x\" data-ok=\"1\">out</p>"),
        ),
    ] {
        for sz in [1, 2, 3, 5, 7, src.len()] {
            let mut rw = HtmlRewriter::new(cfg, Vec::new());
            rw.on_element("p.x", |el| {
                el.set_attribute("data-ok", "1");
                Ok(())
            })
            .unwrap();
            for c in src.chunks(sz) {
                rw.write(c).unwrap();
            }
            let got = String::from_utf8(rw.end().unwrap()).unwrap();
            assert_eq!(got, want, "long dash chunk sz {sz}");
        }
    }
}

#[test]
fn html_rewriter_foreign_namespace_integration_points_and_end_tag_breakouts() {
    // 1. SVG-only integration points (`title`, `desc`, `foreignObject`) are NOT HTML integration
    //    points inside `<math>`, and `annotation-xml` is NOT an HTML integration point inside
    //    `<svg>` or without `encoding="text/html"` / `"application/xhtml+xml"`.
    //    In all these cases `<style>` stays foreign (non-RAWTEXT), so `<img>` breaks out to HTML
    //    and MUST be caught/removed by a sanitizer handler.
    for (src, want) in [
        (
            "<math><title><style><img src=x onerror=alert(1)></style></title></math>",
            "<math><title><style></style></title></math>",
        ),
        (
            "<math><desc><style><img src=x onerror=alert(1)></style></desc></math>",
            "<math><desc><style></style></desc></math>",
        ),
        (
            "<math><foreignObject><style><img src=x onerror=alert(1)></style></foreignObject></math>",
            "<math><foreignObject><style></style></foreignObject></math>",
        ),
        (
            "<svg><annotation-xml encoding=\"text/html\"><style><img src=x onerror=alert(1)></style></annotation-xml></svg>",
            "<svg><annotation-xml encoding=\"text/html\"><style></style></annotation-xml></svg>",
        ),
        (
            "<math><annotation-xml encoding=\"text/plain\"><style><img src=x onerror=alert(1)></style></annotation-xml></math>",
            "<math><annotation-xml encoding=\"text/plain\"><style></style></annotation-xml></math>",
        ),
        (
            "<math><svg><title><style><img src=x onerror=alert(1)></style></title></svg></math>",
            "<math><svg><title><style></style></title></svg></math>",
        ),
        // Inside MathML text integration point, ONLY `mglyph` and `malignmark` stay foreign.
        (
            "<math><mtext><mglyph><style><img src=x onerror=alert(1)></style></mglyph></mtext></math>",
            "<math><mtext><mglyph><style></style></mglyph></mtext></math>",
        ),
        (
            "<math><mtext><malignmark><style><img src=x onerror=alert(1)></style></malignmark></mtext></math>",
            "<math><mtext><malignmark><style></style></malignmark></mtext></math>",
        ),
    ] {
        let out = rewrite_html(src.as_bytes(), RewriterConfig::default(), |rw| {
            rw.on_element("img", |el| {
                el.remove();
                Ok(())
            })?;
            Ok(())
        })
        .expect("foreign sanitizer");
        assert_eq!(String::from_utf8(out).unwrap(), want, "case: {src}");
    }

    // True HTML integration points DO put `<style>` into HTML RAWTEXT, so `<img>` inside `<style>`
    // is inert text and stays untouched (matching `parse_html`).
    for src in [
        "<svg><title><style><img src=x onerror=alert(1)></style></title></svg>",
        "<svg><desc><style><img src=x onerror=alert(1)></style></desc></svg>",
        "<svg><foreignObject><style><img src=x onerror=alert(1)></style></foreignObject></svg>",
        "<math><annotation-xml encoding=\"text/html\"><style><img src=x onerror=alert(1)></style></annotation-xml></math>",
        "<math><annotation-xml encoding=\"APPLICATION/XHTML+XML\"><style><img src=x onerror=alert(1)></style></annotation-xml></math>",
        "<math><annotation-xml><svg><title><style><img src=x onerror=alert(1)></style></title></svg></annotation-xml></math>",
    ] {
        let out = rewrite_html(src.as_bytes(), RewriterConfig::default(), |rw| {
            rw.on_element("img", |el| {
                el.remove();
                Ok(())
            })?;
            Ok(())
        })
        .expect("true html integration");
        assert_eq!(String::from_utf8(out).unwrap(), src, "case: {src}");
    }

    // 2. MathML text integration points (`mi`, `mo`, `mn`, `ms`, `mtext`) switch all non-mglyph /
    //    non-malignmark start tags (including `<script>`) to HTML mode (`ScriptData`), so JS
    //    string literals are never mutated.
    for tag in ["mi", "mo", "mn", "ms", "mtext"] {
        let src = format!(
            "<math><{tag}><script>var s = \"<p class='x'>XSS</p>\";</script></{tag}></math>"
        );
        let out = rewrite_html(src.as_bytes(), RewriterConfig::default(), |rw| {
            rw.on_element("p.x", |el| {
                el.set_attribute("data-pwn", "1");
                Ok(())
            })?;
            Ok(())
        })
        .expect("mathml text integration");
        assert_eq!(String::from_utf8(out).unwrap(), src, "tag: {tag}");
    }

    // 3. Foreign breakout end tags `</br>` and `</p>` pop foreign frames back to the nearest HTML
    //    or integration frame so a subsequent `<script>` enters HTML `ScriptData`.
    for src in [
        "<svg></br><script>var s = \"<p class='x'>XSS</p>\";</script></svg>",
        "<svg></p><script>var s = \"<p class='x'>XSS</p>\";</script></svg>",
        "<math></br><script>var s = \"<p class='x'>XSS</p>\";</script></math>",
        "<math></p><script>var s = \"<p class='x'>XSS</p>\";</script></math>",
        "<svg><foreignObject><svg></br><script>var s = \"<p class='x'>XSS</p>\";</script></svg></foreignObject></svg>",
        "<math><mtext><mglyph></p><script>var s = \"<p class='x'>XSS</p>\";</script></mglyph></mtext></math>",
    ] {
        let out = rewrite_html(src.as_bytes(), RewriterConfig::default(), |rw| {
            rw.on_element("p.x", |el| {
                el.set_attribute("data-pwn", "1");
                Ok(())
            })?;
            Ok(())
        })
        .expect("foreign end tag breakout");
        assert_eq!(String::from_utf8(out).unwrap(), src, "case: {src}");
    }

    // `</p>` inside `<svg><foreignObject>` must NOT pop `<foreignObject>` or close an outer `<p>`.
    let fo_end_p =
        b"<p><svg><foreignObject></p><div class=\"in\">ok</div></foreignObject></svg></p>";
    let fo_end_p_out = rewrite_html(fo_end_p, RewriterConfig::default(), |rw| {
        rw.on_element("svg > foreignObject > div.in", |el| {
            el.set_attribute("data-ok", "1");
            Ok(())
        })?;
        Ok(())
    })
    .expect("foreignObject barrier on </p>");
    assert_eq!(
        String::from_utf8(fo_end_p_out).unwrap(),
        "<p><svg><foreignObject></p><div class=\"in\" data-ok=\"1\">ok</div></foreignObject></svg></p>"
    );

    // 4. CDATA inside SVG integration point (`<desc>`) stays true CDATA (ns != Html).
    let desc_cdata = b"<svg><desc><![CDATA[ > <p class=\"x\">in</p> ]]></desc></svg>";
    let desc_out = rewrite_html(desc_cdata, RewriterConfig::default(), |rw| {
        rw.on_element("p.x", |el| {
            el.set_attribute("data-pwn", "1");
            Ok(())
        })?;
        Ok(())
    })
    .expect("svg desc cdata");
    assert_eq!(
        String::from_utf8(desc_out).unwrap(),
        "<svg><desc><![CDATA[ > <p class=\"x\">in</p> ]]></desc></svg>"
    );

    // 5. `<li>`, `<dt>`, and `<dd>` implicitly close an open `<p>` in button scope.
    for (src, want) in [
        ("<p class=\"rm\">one<li>two</li>", "<li>two</li>"),
        ("<p class=\"rm\">one<dt>k<dd>v", "<dt>k<dd>v"),
        ("<p class=\"rm\">one<dd>v", "<dd>v"),
    ] {
        let out = rewrite_html(src.as_bytes(), RewriterConfig::default(), |rw| {
            rw.on_element("p.rm", |el| {
                el.remove();
                Ok(())
            })?;
            Ok(())
        })
        .expect("li/dt/dd closes p");
        assert_eq!(String::from_utf8(out).unwrap(), want, "case: {src}");
    }
}

#[test]
fn html5_clone_element_tape_node_and_arena_amplification_capped() {
    let mut src = String::from("<!DOCTYPE html><div><b");
    for i in 0..1000 {
        src.push_str(&format!(" a{i}=\"&amp;v\""));
    }
    src.push_str("></div>");
    for _ in 0..1500 {
        src.push_str("<div>x</div>");
    }
    let opts = HtmlParseOptions {
        max_nodes: 20_000,
        ..Default::default()
    };
    assert_eq!(
        parse_html_with_options(src.as_bytes(), &opts).unwrap_err(),
        HtmlError::NodeLimitExceeded
    );
}

#[test]
fn html5_afe_marker_unwind_and_unclosed_pi_linear_scaling() {
    // Implicitly closed `<object>` inside table cells must unwind enclosed AFE markers without leaking.
    let mut afe_src = String::from("<!DOCTYPE html><table>");
    for _ in 0..4000 {
        afe_src.push_str("<tr><td><b><object><td>x");
    }
    afe_src.push_str("</table>");
    let (tape, _) = parse_html(afe_src.as_bytes()).expect("bounded AFE unwind");
    assert!(!tape.nodes().is_empty());

    // Repeated `<?a >` without any `?>` falls back to bogus comments in O(1) after EOF scan.
    let mut pi_src = String::from("<!DOCTYPE html>");
    for _ in 0..20_000 {
        pi_src.push_str("<?a >");
    }
    let (pi_tape, _) = parse_html(pi_src.as_bytes()).expect("unclosed PI linear");
    assert!(!pi_tape.nodes().is_empty());
}

#[cfg(feature = "fmt-xml")]
#[test]
fn html5_writer_noscript_mxss_pi_rawtext_comment_doctype_and_name_guards() {
    use stury::formats::xml::cst::project_xml_tape;
    use stury::formats::xml::parse_xml_to_tape;
    use stury::model::cst::{CstBuilder, SourceBuf, SyntaxKind, TokenKind};

    // 1. `<noscript>` inside `<body>` escapes `<`/`>` inside attribute values to prevent scripting-differential mXSS.
    let noscript = b"<!DOCTYPE html><body><noscript><p title=\"</noscript><img src=x onerror=alert(1)>\"></noscript></body>";
    let (ns_tape, _) = parse_html(noscript).expect("parse noscript");
    let ns_out = serialize_compact(&ns_tape);
    assert!(
        !ns_out.contains("title=\"</noscript>"),
        "raw </noscript> leaked in attribute: {ns_out}"
    );
    assert!(ns_out.contains("&lt;/noscript&gt;&lt;img src=x onerror=alert(1)&gt;"));

    // 2. `<?pi ><img ...> ?>` rejected on serialization to prevent browser-differential mXSS.
    let (pi_tape, _) = parse_html(b"<!DOCTYPE html><?pi ><img src=x> ?>").expect("parse pi");
    assert!(matches!(
        write_html(&pi_tape, None, &WriteOptions::default()),
        Err(WriteError::UnsupportedValue(_))
    ));

    // 3. Rawtext closing-tag & `<script><!--<script>` double-escape breakouts rejected
    //    (XML entity-decodes `&lt;` into literal `<` inside rawtext elements on the tape).
    for xml in [
        b"<style>&lt;/style&gt;&lt;img src=x&gt;</style>".as_slice(),
        b"<script>&lt;/script&gt;&lt;img src=x&gt;</script>",
        b"<script>&lt;!-- &lt;script&gt;alert(1)</script>",
        b"<iframe>&lt;/IFRAME&gt;&lt;script&gt;x&lt;/script&gt;</iframe>",
    ] {
        let (t, _) = parse_xml_to_tape(xml).expect("parse xml");
        assert!(
            matches!(
                write_html(&t, None, &WriteOptions::default()),
                Err(WriteError::UnsupportedValue(_))
            ),
            "expected rawtext rejection for {:?}",
            String::from_utf8_lossy(xml)
        );
    }

    // 4. Invalid tag & attribute names on synthetic tapes rejected.
    use stury::model::cst::SpanRef;
    use stury::model::cst::tree::{TriviaKind, TriviaPiece};
    let make_xml_elem = |tag: &[u8], attr: Option<&[u8]>| {
        let mut raw = Vec::new();
        raw.push(b'<');
        let t_lo = raw.len();
        raw.extend_from_slice(tag);
        let t_hi = raw.len();
        let a_span = attr.map(|a| {
            raw.push(b' ');
            let alo = raw.len();
            raw.extend_from_slice(a);
            let ahi = raw.len();
            raw.extend_from_slice(b"=\"1\"");
            (alo, ahi)
        });
        let close_lo = raw.len();
        raw.extend_from_slice(b"/>");
        let close_hi = raw.len();
        let src = SourceBuf::from_utf8(raw).expect("utf8");
        let mut b = CstBuilder::new(FormatId::Xml, src);
        b.start_node(SyntaxKind::XML_DOCUMENT, 0, 0).unwrap();
        b.start_node(SyntaxKind::XML_ELEMENT, 0, 0).unwrap();
        b.start_node(SyntaxKind::XML_EMPTY_TAG, 0, 0).unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(0, 1).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::IDENT,
            0,
            SpanRef::source(t_lo, t_hi - t_lo).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        if let Some((alo, ahi)) = a_span {
            b.start_node(SyntaxKind::XML_ATTR, 0, 0).unwrap();
            b.push_token(
                TokenKind::IDENT,
                0,
                SpanRef::source(alo, ahi - alo).unwrap(),
                &[],
                &[],
            )
            .unwrap();
            b.push_token(
                TokenKind::PUNCT,
                0,
                SpanRef::source(ahi, 1).unwrap(),
                &[],
                &[],
            )
            .unwrap();
            b.push_token(
                TokenKind::STRING,
                0,
                SpanRef::source(ahi + 1, 3).unwrap(),
                &[],
                &[],
            )
            .unwrap();
            b.finish_node().unwrap();
        }
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(close_lo, close_hi - close_lo).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.finish_node().unwrap();
        b.finish_node().unwrap();
        b.push_token(
            TokenKind::EOF,
            0,
            SpanRef::source(close_hi, 0).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.finish_node().unwrap();
        b.finish().unwrap()
    };
    for bad_tag in [b"div onclick=x".as_slice(), b"div><script", b"1div"] {
        let tree = make_xml_elem(bad_tag, None);
        let (t, f, _) = project_xml_tape(&tree).expect("project");
        assert!(matches!(
            write_html(&t, f.as_ref(), &WriteOptions::default()),
            Err(WriteError::UnsupportedValue(_))
        ));
    }
    for bad_attr in [b"a=b".as_slice(), b"a b", b"a\"onclick=1"] {
        let tree = make_xml_elem(b"div", Some(bad_attr));
        let (t, f, _) = project_xml_tape(&tree).expect("project");
        assert!(matches!(
            write_html(&t, f.as_ref(), &WriteOptions::default()),
            Err(WriteError::UnsupportedValue(_))
        ));
    }

    // 5. Invalid comments (`--`, `--!>`, leading `>`, trailing `-`) and XML DOCTYPE internal subsets rejected.
    for bad_c in [
        b"<!--a--b-->".as_slice(),
        b"<!-->x-->",
        b"<!--->x-->",
        b"<!--x--->",
    ] {
        let mut raw = bad_c.to_vec();
        let c_hi = raw.len();
        raw.extend_from_slice(b"<p/>");
        let end = raw.len();
        let src = SourceBuf::from_utf8(raw).expect("utf8");
        let mut b = CstBuilder::new(FormatId::Xml, src);
        b.start_node(SyntaxKind::XML_DOCUMENT, 0, 0).unwrap();
        b.start_node(SyntaxKind::XML_ELEMENT, 0, 0).unwrap();
        b.start_node(SyntaxKind::XML_EMPTY_TAG, 0, 0).unwrap();
        let mut lead = Vec::new();
        TriviaPiece::push_split(&mut lead, TriviaKind::BlockComment, false, 0, c_hi).unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(c_hi, 1).unwrap(),
            &lead,
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::IDENT,
            0,
            SpanRef::source(c_hi + 1, 1).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(c_hi + 2, 2).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.finish_node().unwrap();
        b.finish_node().unwrap();
        b.push_token(
            TokenKind::EOF,
            0,
            SpanRef::source(end, 0).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.finish_node().unwrap();
        let tree = b.finish().unwrap();
        let (t, f, _) = project_xml_tape(&tree).expect("project");
        assert!(matches!(
            write_html(&t, f.as_ref(), &WriteOptions::default()),
            Err(WriteError::UnsupportedValue(_))
        ));
    }
    for bad_dt in [
        b"<!DOCTYPE html [ <!ENTITY x \"y\"> ]>".as_slice(),
        b"<!DOCTYPE html><script>alert(1)</script>>",
    ] {
        let mut raw = bad_dt.to_vec();
        let n_hi = raw.len();
        raw.extend_from_slice(b"<p/>");
        let end = raw.len();
        let src = SourceBuf::from_utf8(raw).expect("utf8");
        let mut b = CstBuilder::new(FormatId::Xml, src);
        b.start_node(SyntaxKind::XML_DOCUMENT, 0, 0).unwrap();
        b.start_node(SyntaxKind::XML_DOCTYPE, 0, 0).unwrap();
        b.push_token(
            TokenKind::DIRECTIVE,
            0,
            SpanRef::source(0, n_hi).unwrap(),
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
            SpanRef::source(n_hi, 1).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::IDENT,
            0,
            SpanRef::source(n_hi + 1, 1).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.push_token(
            TokenKind::PUNCT,
            0,
            SpanRef::source(n_hi + 2, 2).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.finish_node().unwrap();
        b.finish_node().unwrap();
        b.push_token(
            TokenKind::EOF,
            0,
            SpanRef::source(end, 0).unwrap(),
            &[],
            &[],
        )
        .unwrap();
        b.finish_node().unwrap();
        let tree = b.finish().unwrap();
        let (t, f, _) = project_xml_tape(&tree).expect("project");
        assert!(matches!(
            write_html(&t, f.as_ref(), &WriteOptions::default()),
            Err(WriteError::UnsupportedValue(_))
        ));
    }
}

#[test]
fn html5_fragment_rawtext_context_attr_cap_and_nested_template_eof() {
    // WHATWG §13.4: fragment context element does not set last start tag, so `</textarea>` stays text.
    let frag = parse_html_fragment(
        b"</textarea><script>alert(1)</script>",
        "textarea",
        &HtmlParseOptions::default(),
    )
    .expect("textarea fragment");
    assert!(
        !frag
            .tape
            .nodes()
            .iter()
            .any(|n| n.kind() == Some(NodeKind::Element)),
        "fragment </textarea> must not break out into <script> element"
    );
    assert_eq!(
        serialize_compact(&frag.tape),
        "&lt;/textarea&gt;&lt;script&gt;alert(1)&lt;/script&gt;"
    );

    // Per-tag attribute count cap rejects excessive unique attributes on one tag.
    let mut wide = String::from("<!DOCTYPE html><div");
    for i in 0..4200 {
        wide.push_str(&format!(" a{i}=1"));
    }
    wide.push('>');
    assert_eq!(
        parse_html(wide.as_bytes()).unwrap_err(),
        HtmlError::NodeLimitExceeded
    );

    // Nested `<template>` EOF unwinding is iterative and handles 400 levels cleanly.
    let tmpl = "<template>".repeat(400);
    let (ttape, _) = parse_html(tmpl.as_bytes()).expect("nested template eof");
    assert!(!ttape.nodes().is_empty());
}

#[test]
fn html_rewriter_incremental_cursor_buffer_cap_noscript_and_attr_hardening() {
    // 1. Single-chunk token longer than `max_buffer_bytes` returns `BufferExceeded`.
    let big_tag = format!("<div class=\"{}\">", "a".repeat(64));
    let mut rw = HtmlRewriter::new(
        RewriterConfig {
            max_buffer_bytes: 32,
            ..Default::default()
        },
        Vec::new(),
    );
    assert_eq!(
        rw.write(big_tag.as_bytes()),
        Err(RewriterError::BufferExceeded)
    );

    // 2. Large chunk following tiny carry enforces `max_buffer_bytes` before extending carry.
    let mut rw2 = HtmlRewriter::new(
        RewriterConfig {
            max_buffer_bytes: 32,
            ..Default::default()
        },
        Vec::new(),
    );
    rw2.write(b"<div ").unwrap();
    let tail = format!("class=\"{}\">", "b".repeat(128));
    assert_eq!(
        rw2.write(tail.as_bytes()),
        Err(RewriterError::BufferExceeded)
    );

    // 3. 1-byte chunked large tag & comment complete linearly via incremental cursor.
    let big_comment = format!("<!--{}--><p>ok</p>", "c".repeat(16_384));
    let mut rw3 = HtmlRewriter::new(RewriterConfig::default(), Vec::new());
    rw3.on_element("p", |el| {
        el.set_attribute("data-ok", "1");
        Ok(())
    })
    .unwrap();
    for b in big_comment.as_bytes().chunks(1) {
        rw3.write(b).unwrap();
    }
    let out3 = String::from_utf8(rw3.end().unwrap()).unwrap();
    assert!(out3.ends_with("<p data-ok=\"1\">ok</p>"));

    // 4. Default `scripting: true` treats `<noscript>` as rawtext so `</noscript>` closes it cleanly.
    let ns_src = b"<noscript><p title=\"</noscript><img src=x>\"></noscript>";
    let ns_out = rewrite_html(ns_src, RewriterConfig::default(), |rw| {
        rw.on_element("img", |el| {
            el.remove();
            Ok(())
        })?;
        Ok(())
    })
    .expect("noscript default rawtext");
    assert_eq!(
        String::from_utf8(ns_out).unwrap(),
        "<noscript><p title=\"</noscript>\"></noscript>"
    );

    // With `scripting(false)`, rewritten attributes inside `<noscript>` escape `<`/`>`.
    let mut ns_rw = HtmlRewriter::new(RewriterConfig::default(), Vec::new()).with_scripting(false);
    ns_rw
        .on_element("p", |el| {
            el.set_attribute("title", "</noscript><img src=x>");
            Ok(())
        })
        .unwrap();
    ns_rw.write(b"<noscript><p></p></noscript>").unwrap();
    let ns_off_out = String::from_utf8(ns_rw.end().unwrap()).unwrap();
    assert_eq!(
        ns_off_out,
        "<noscript><p title=\"&lt;/noscript&gt;&lt;img src=x&gt;\"></p></noscript>"
    );

    // 5. Leading `=` in attribute name is consumed as part of the name (WHATWG §13.2.5.32).
    let eq_out = rewrite_html(b"<a =href=x>hi</a>", RewriterConfig::default(), |rw| {
        rw.on_element("a[href]", |el| {
            el.set_attribute("data-wrong", "1");
            Ok(())
        })?;
        rw.on_element("a", |el| {
            assert_eq!(el.get_attribute("=href"), Some("x"));
            assert_eq!(el.get_attribute("href"), None);
            Ok(())
        })?;
        Ok(())
    })
    .expect("leading eq attr");
    assert_eq!(String::from_utf8(eq_out).unwrap(), "<a =href=x>hi</a>");

    // 6. Mutators reject invalid tag and attribute names.
    assert!(matches!(
        rewrite_html(b"<div></div>", RewriterConfig::default(), |rw| {
            rw.on_element("div", |el| {
                el.set_tag_name("div onclick=alert(1)");
                Ok(())
            })?;
            Ok(())
        }),
        Err(RewriterError::Handler(_))
    ));
    assert!(matches!(
        rewrite_html(b"<div></div>", RewriterConfig::default(), |rw| {
            rw.on_element("div", |el| {
                el.set_attribute("x\" onclick=1", "y");
                Ok(())
            })?;
            Ok(())
        }),
        Err(RewriterError::Handler(_))
    ));
}

#[test]
fn html5_tokenizer_attr_limit_aborts_without_panic_above_table_growth() {
    // Exceeding MAX_ATTRS_PER_TAG past NameIndex's 8192 resize boundary must return
    // NodeLimitExceeded cleanly without desyncing NameIndex or panicking.
    let mut wide = String::from("<!DOCTYPE html><div");
    for i in 0..8193 {
        wide.push_str(&format!(" a{i}=1"));
    }
    wide.push('>');
    assert_eq!(
        parse_html(wide.as_bytes()).unwrap_err(),
        HtmlError::NodeLimitExceeded
    );

    // Exact MAX_ATTRS_PER_TAG (4096) unique attributes still parses cleanly.
    let mut exact = String::from("<!DOCTYPE html><div");
    for i in 0..4096 {
        exact.push_str(&format!(" a{i}=1"));
    }
    exact.push('>');
    assert!(parse_html(exact.as_bytes()).is_ok());
}

#[cfg(feature = "fmt-xml")]
#[test]
fn html5_writer_rawtext_noscript_multichunk_script_and_plaintext_guards() {
    use stury::formats::xml::parse_xml_to_tape;

    // 1. Rawtext elements inside `<noscript>` reject `</noscript>` breakouts.
    for src in [
        b"<!DOCTYPE html><body><noscript><style></noscript><img src=x onerror=alert(1)></style></noscript></body>".as_slice(),
        b"<!DOCTYPE html><body><noscript><xmp></noscript><img src=x></xmp></noscript></body>",
        b"<!DOCTYPE html><body><noscript><iframe></noscript><img src=x></iframe></noscript></body>",
        b"<!DOCTYPE html><body><noscript><script></noscript><img src=x></script></noscript></body>",
    ] {
        let (tape, _) = parse_html(src).expect("parse noscript rawtext");
        assert!(
            matches!(
                write_html(&tape, None, &WriteOptions::default()),
                Err(WriteError::UnsupportedValue(_))
            ),
            "expected </noscript> rejection for {:?}",
            String::from_utf8_lossy(src)
        );
    }

    // 2. Comment and PI nodes inside rawtext elements are rejected.
    for bad_xml in [
        b"<style><!-- hi --></style>".as_slice(),
        b"<script><?pi data?></script>",
    ] {
        let (tape, _) = parse_xml_to_tape(bad_xml).expect("parse xml rawtext child");
        assert!(
            matches!(
                write_html(&tape, None, &WriteOptions::default()),
                Err(WriteError::UnsupportedValue(_))
            ),
            "expected rawtext non-text rejection for {:?}",
            String::from_utf8_lossy(bad_xml)
        );
    }

    // 3. Valid `<script>` with balanced escaped/double-escaped comment serializes cleanly,
    //    while `<!-->` followed by `<script></script>` is rejected.
    let (ok_script, _) =
        parse_xml_to_tape(b"<script><![CDATA[<!-- <script></script> -->]]></script>")
            .expect("valid script");
    assert_eq!(
        serialize_compact(&ok_script),
        "<script><!-- <script></script> --></script>"
    );
    let (bad_script, _) = parse_xml_to_tape(b"<script><![CDATA[<!--><script></script>]]></script>")
        .expect("bad script");
    assert!(matches!(
        write_html(&bad_script, None, &WriteOptions::default()),
        Err(WriteError::UnsupportedValue(_))
    ));

    // 4. `<plaintext>` omits `</plaintext>` and rejects remaining siblings in any ancestor frame.
    let (plain_tape, _) = parse_html(b"<!DOCTYPE html><body><plaintext>hello").expect("plaintext");
    let plain_out = serialize_compact(&plain_tape);
    assert!(
        !plain_out.contains("</plaintext>"),
        "unexpected end tag: {plain_out}"
    );
    assert_eq!(
        plain_out,
        "<!DOCTYPE html><html><head></head><body><plaintext>hello</body></html>"
    );

    // Ancestor frame (`body`) has a sibling `<p>` after `<div><plaintext>...</plaintext></div>`.
    for bad_plain in [
        b"<body><plaintext>hi</plaintext><p/></body>".as_slice(),
        b"<body><div><plaintext>hi</plaintext></div><p/></body>",
    ] {
        let (tape, _) = parse_xml_to_tape(bad_plain).expect("parse plaintext siblings");
        assert!(
            matches!(
                write_html(&tape, None, &WriteOptions::default()),
                Err(WriteError::UnsupportedValue(_))
            ),
            "expected plaintext sibling rejection for {:?}",
            String::from_utf8_lossy(bad_plain)
        );
    }
}

#[cfg(feature = "fmt-json")]
#[test]
fn html_writer_write_tree_renders_non_markup_tapes() {
    let obj_tape = stury::formats::json::build(br#"{"name":"a&b","nums":[1,true,false,"<x>"]}"#)
        .expect("json obj tape");
    let obj_html = serialize_compact(&obj_tape);
    assert_eq!(
        obj_html,
        "<dl><dt>name</dt><dd>a&amp;b</dd><dt>nums</dt><dd><ul><li>1</li><li>true</li><li>false</li><li>&lt;x&gt;</li></ul></dd></dl>"
    );

    let bool_tape = stury::formats::json::build(b"true").expect("json bool tape");
    assert_eq!(serialize_compact(&bool_tape), "true");

    let str_tape = stury::formats::json::build(br#""hi\n<b>""#).expect("json escaped str tape");
    assert_eq!(serialize_compact(&str_tape), "hi\n&lt;b&gt;");
}

#[cfg(all(feature = "fmt-xml", feature = "fmt-config"))]
#[test]
fn html_writer_emits_tree_facts_comments_xmlns_and_reports_dropped_cdata() {
    use stury::formats::toml::{TomlSpec, parse_toml_cst_with_spec, project_toml_tape};
    use stury::formats::xml::parse_xml_to_tape;
    use stury::model::cst::source::SourceBuf;
    use stury::model::facts::FactMask;
    use stury::model::format::FormatId;
    use stury::model::write::{FactsPolicy, FormatWriter, WriteOptions};

    // 1. Custom XML namespaces and comments are emitted with zero dropped facts.
    let xml_ns =
        b"<root xmlns=\"urn:example\" xmlns:x=\"urn:x\"><!-- note --><x:item>ok</x:item></root>";
    let (xtape, xfacts) = parse_xml_to_tape(xml_ns).expect("parse xml");
    let mut out = Vec::new();
    let rep = HtmlWriter::new(WriteOptions {
        compact: true,
        ..Default::default()
    })
    .unwrap()
    .write_tree(&xtape, xfacts.as_ref(), &mut out)
    .unwrap();
    let html = String::from_utf8(out).unwrap();
    assert_eq!(rep.dropped_facts, FactMask::NONE);
    assert!(html.contains("xmlns=\"urn:example\""), "got: {html}");
    assert!(html.contains("xmlns:x=\"urn:x\""), "got: {html}");
    assert!(html.contains("<!-- note -->"), "got: {html}");

    // 2. XML CDATA is accurately reported as dropped and refused under FactsPolicy::Refuse.
    let xml_cdata = b"<root><![CDATA[raw <tag>]]></root>";
    let (ctape, cfacts) = parse_xml_to_tape(xml_cdata).expect("parse cdata xml");
    let mut cout = Vec::new();
    let crep = HtmlWriter::new(WriteOptions {
        compact: true,
        ..Default::default()
    })
    .unwrap()
    .write_tree(&ctape, cfacts.as_ref(), &mut cout)
    .unwrap();
    assert!(crep.dropped_facts.contains(FactMask::XML_CDATA));
    assert!(
        stury::api::convert(
            xml_cdata,
            FormatId::Xml,
            FormatId::Html,
            &WriteOptions {
                facts_policy: FactsPolicy::Refuse,
                ..Default::default()
            }
        )
        .is_err(),
        "XML CDATA -> HTML under FactsPolicy::Refuse must refuse"
    );

    // 3. Non-markup TreeFacts comments (e.g. TOML -> HTML) are emitted and not dropped.
    let toml_src = b"# top note\na = 1 # inline note\n";
    let ttree = parse_toml_cst_with_spec(
        SourceBuf::from_utf8(toml_src.to_vec()).unwrap(),
        TomlSpec::V1_1,
    )
    .unwrap();
    let (ttape, tfacts, _) = project_toml_tape(&ttree).unwrap();
    let mut tout = Vec::new();
    let trep = HtmlWriter::new(WriteOptions {
        compact: true,
        ..Default::default()
    })
    .unwrap()
    .write_tree(&ttape, tfacts.as_ref(), &mut tout)
    .unwrap();
    let thtml = String::from_utf8(tout).unwrap();
    assert!(!trep.dropped_facts.contains(FactMask::COMMENT));
    assert!(thtml.contains("<!--# top note-->"), "got: {thtml}");
    assert!(thtml.contains("<!--# inline note-->"), "got: {thtml}");
}
