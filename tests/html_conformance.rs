//! Comprehensive conformance and integration test suite for M3 WHATWG HTML5:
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

#[cfg(all(feature = "engine-nav", feature = "lang-nav"))]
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
