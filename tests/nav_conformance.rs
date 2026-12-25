//! Comprehensive conformance integration suite for unified preorder-tape tree navigation:
//! - RFC 9535 JSONPath (including Errata 8343 & 8352, §2.4 functions, RFC 9485 I-Regexp, §2.7 paths)
//! - W3C XPath 1.0 (all 13 axes, virtual namespaces, all 27 §4 functions, existential comparisons)
//! - CSS Selectors Level 4 (all combinators, 7 attr ops + 46 HTML CI attrs, :nth-child of S, all 4 :has() scopes, pup suffixes)

#![cfg(all(
    feature = "cst",
    feature = "fmt-json",
    feature = "fmt-xml",
    feature = "engine-nav",
    feature = "lang-nav"
))]

use stury::engine::nav::{
    ElementView, IRegexp, NavError, NavOptions, NavValue, TapeElementView, TapeIndex, eval_nodes,
    eval_plan, eval_plan_indexed, is_valid_iregexp, is_vns,
};
use stury::formats::json;
use stury::formats::xml::cst::{parse_xml_cst, project_xml_tape};
use stury::ir::nav::{
    CssPseudo, DisplaySuffix, HasScope, NavAxis, NavDialect, NavOp, NavPlan, NavPred, NodeTest,
};
use stury::lang::{CompileErrorKind, css, jsonpath, xpath};
use stury::model::cst::SourceBuf;
use stury::model::{NodeKind, TreeTape};

fn parse_xml(src: &str) -> stury::model::cst::CstTree {
    parse_xml_cst(SourceBuf::from_utf8(src.as_bytes().to_vec()).expect("utf8")).expect("valid XML")
}

fn json_vals_as_strings(tape: &TreeTape<'_>, handles: &[u32]) -> Vec<String> {
    let mut out = Vec::new();
    let mut buf = Vec::new();
    for &h in handles {
        let n = tape.nodes()[h as usize];
        let s = match n.kind() {
            Some(NodeKind::String) => {
                tape.decode_string(n, &mut buf).unwrap().unwrap();
                String::from_utf8(buf.clone()).unwrap()
            }
            Some(NodeKind::Number) => {
                String::from_utf8(tape.raw_bytes(n).unwrap().to_vec()).unwrap()
            }
            Some(NodeKind::True) => String::from("true"),
            Some(NodeKind::False) => String::from("false"),
            Some(NodeKind::Null) => String::from("null"),
            Some(NodeKind::Array) => String::from("[array]"),
            Some(NodeKind::Object) => String::from("{object}"),
            _ => String::from("?"),
        };
        out.push(s);
    }
    out
}

fn elem_ids(tape: &TreeTape<'_>, handles: &[u32]) -> Vec<String> {
    handles
        .iter()
        .map(|&h| {
            let v = TapeElementView::new(tape, h);
            v.attr_value(b"id", false)
                .map(|b| String::from_utf8_lossy(b).into_owned())
                .unwrap_or_else(|| String::from_utf8_lossy(v.tag_qname()).into_owned())
        })
        .collect()
}

// ================================================================================================
// 1. RFC 9535 JSONPath Conformance
// ================================================================================================

#[test]
fn jsonpath_basic_slices_negative_and_preserve_list_duplicates() {
    let src = br#"{"a": [10, 20, 30, 40, 50], "b": {"x": 1, "y": 2}}"#;
    let mut tape = json::build(src).unwrap();

    // PreserveList MUST NOT deduplicate and MUST preserve selector order.
    let p_dup = jsonpath::compile("$.a[2, 0, 2, -1]").unwrap();
    let hits = eval_nodes(&tape, &p_dup).unwrap();
    assert_eq!(
        json_vals_as_strings(&tape, &hits),
        vec!["30", "10", "30", "50"]
    );

    // Negative-step slices & zero-step slices per RFC 9535 §2.3.4.
    let p_rev = jsonpath::compile("$.a[3:0:-1]").unwrap();
    assert_eq!(
        json_vals_as_strings(&tape, &eval_nodes(&tape, &p_rev).unwrap()),
        vec!["40", "30", "20"]
    );
    let p_full_rev = jsonpath::compile("$.a[::-2]").unwrap();
    assert_eq!(
        json_vals_as_strings(&tape, &eval_nodes(&tape, &p_full_rev).unwrap()),
        vec!["50", "30", "10"]
    );
    let p_zero_step = jsonpath::compile("$.a[0:5:0]").unwrap();
    assert!(eval_nodes(&tape, &p_zero_step).unwrap().is_empty());

    // Hash-populated tape must match unhashed immutable tape identically.
    tape.ensure_key_hashes();
    let p_key = jsonpath::compile("$.b['x', 'y', 'x']").unwrap();
    assert_eq!(
        json_vals_as_strings(&tape, &eval_nodes(&tape, &p_key).unwrap()),
        vec!["1", "2", "1"]
    );
}

#[test]
fn jsonpath_singular_query_errata_8343_8352_and_strict_grammar() {
    // Reject leading/trailing whitespace, empty [], trailing comma, -0 index, leading zeros, dot-space.
    for bad in [
        " $",
        "$ ",
        "$[]",
        "$[0,]",
        "$[-0]",
        "$[01]",
        "$. a",
        "$.. a",
        "$[?@.a == 1 &&]",
        "$[?1]",                       // bare literal not allowed as test-expr
        "$[?true]",                    // bare boolean literal not allowed as test-expr
        "$[?!true]",                   // cannot negate keyword literal
        "$[?length(@.a)]",             // ValueType function cannot be bare test-expr
        "$[?!length(@.a)]",            // ValueType function cannot be negated
        "$[?match(@.a, 'x') == true]", // LogicalType function cannot be in comparison
        "$[?count (@.a) == 1]",        // no space between func name and '('
        "$[?@.* == 1]",                // non-singular query in comparison
        "$[?@..a == 1]",               // non-singular descendant in comparison
        "$[?@[ 'a' ] == 1]",           // whitespace inside brackets breaks singular-query rule!
        "$[?@[0:1] == 1]",             // slice is non-singular
        "$[?!@.a == 1]",               // cannot negate comparison without parens
        "$['\\uD800']",                // lone high surrogate
        "$['\\\"']",                   // \" invalid inside single quotes
        "$[\"\\'\"]",                  // \' invalid inside double quotes
    ] {
        assert!(
            jsonpath::compile(bad).is_err(),
            "expected RFC 9535 compile error for: {bad}"
        );
    }

    // Valid per RFC 9535 & Errata 8343/8352:
    for good in [
        "$[ 'a' ]",                    // whitespace inside brackets valid outside singular-query
        "$[?@['a'] == 1]",             // singular query without bracket whitespace
        "$[?!(@.a == 1)]",             // Erratum 8343: negated parenthesized comparison
        "$[?!@.a]",                    // negated existence test
        "$[?!match(@.a, 'foo')]",      // negated LogicalType function
        "$[?count(@.*) == 2]",         // NodesType arg to count()
        "$[?value(@.a) == 1]",         // NodesType arg to value()
        "$[?length(@.a) == 3]",        // singular query promoted to ValueType
        "$[?@.a == -0]",               // -0 IS valid as filter number literal
        "$[?match(@.a, '[unclosed')]", // invalid I-Regexp compiles cleanly -> LogicalFalse!
    ] {
        assert!(
            jsonpath::compile(good).is_ok(),
            "expected valid RFC 9535 query: {good}"
        );
    }
}

#[test]
fn jsonpath_nothing_vs_null_functions_iregexp_and_normalized_paths() {
    let src = br#"{
        "items": [
            {"id": "a", "v": null, "s": "caf\u00e9", "t": "^abc$"},
            {"id": "b", "s": "line1\nline2", "t": "123"},
            {"id": "c", "v": [1, 2], "s": "Hello World", "t": "abc"}
        ],
        "nested": {"a'b": {"c\\d": [10, 20]}}
    }"#;
    let tape = json::build(src).unwrap();

    // Nothing != null, Nothing == Nothing!
    let p_eq_null = jsonpath::compile("$.items[?@.v == null].id").unwrap();
    assert_eq!(
        json_vals_as_strings(&tape, &eval_nodes(&tape, &p_eq_null).unwrap()),
        vec!["a"]
    );

    let p_missing = jsonpath::compile("$.items[?@.v == @.missing].id").unwrap();
    assert_eq!(
        json_vals_as_strings(&tape, &eval_nodes(&tape, &p_missing).unwrap()),
        vec!["b"]
    );

    let p_ne_null = jsonpath::compile("$.items[?@.v != null].id").unwrap();
    assert_eq!(
        json_vals_as_strings(&tape, &eval_nodes(&tape, &p_ne_null).unwrap()),
        vec!["b", "c"]
    );

    // All 5 §2.4 functions: length (Unicode scalar count!), count, value, match, search.
    let p_len = jsonpath::compile("$.items[?length(@.s) == 4].id").unwrap(); // "café" = 4 chars
    assert_eq!(
        json_vals_as_strings(&tape, &eval_nodes(&tape, &p_len).unwrap()),
        vec!["a"]
    );

    let p_len_arr = jsonpath::compile("$.items[?length(@.v) == 2].id").unwrap();
    assert_eq!(
        json_vals_as_strings(&tape, &eval_nodes(&tape, &p_len_arr).unwrap()),
        vec!["c"]
    );

    let p_count = jsonpath::compile("$.items[?count(@.v[*]) == 2].id").unwrap();
    assert_eq!(
        json_vals_as_strings(&tape, &eval_nodes(&tape, &p_count).unwrap()),
        vec!["c"]
    );

    let p_val = jsonpath::compile("$.items[?value(@.v[0]) == 1].id").unwrap();
    assert_eq!(
        json_vals_as_strings(&tape, &eval_nodes(&tape, &p_val).unwrap()),
        vec!["c"]
    );

    // RFC 9485 I-Regexp: '^' and '$' are LITERAL chars; '.' excludes '\r'/'\n'; \p{...} categories!
    let p_lit_anchors = jsonpath::compile(r#"$.items[?match(@.t, "^abc$")].id"#).unwrap();
    assert_eq!(
        json_vals_as_strings(&tape, &eval_nodes(&tape, &p_lit_anchors).unwrap()),
        vec!["a"] // matches literal "^abc$", NOT "abc"!
    );

    let p_dot_nl = jsonpath::compile(r#"$.items[?match(@.s, "line1.line2")].id"#).unwrap();
    assert!(eval_nodes(&tape, &p_dot_nl).unwrap().is_empty());

    let p_unicat = jsonpath::compile(r#"$.items[?match(@.t, "\\p{Nd}+")].id"#).unwrap();
    assert_eq!(
        json_vals_as_strings(&tape, &eval_nodes(&tape, &p_unicat).unwrap()),
        vec!["b"]
    );

    let p_search = jsonpath::compile(r#"$.items[?search(@.s, "World")].id"#).unwrap();
    assert_eq!(
        json_vals_as_strings(&tape, &eval_nodes(&tape, &p_search).unwrap()),
        vec!["c"]
    );

    // Invalid I-Regexp returns LogicalFalse (not an error).
    let p_bad_re = jsonpath::compile(r#"$.items[?match(@.t, "\\d+")].id"#).unwrap();
    assert!(eval_nodes(&tape, &p_bad_re).unwrap().is_empty());
    assert!(!is_valid_iregexp(r"\d+"));
    assert!(is_valid_iregexp(r"\p{Lu}[a-z]+"));

    // Linear-time Thompson NFA: pathological pattern must not hang or blow up!
    let evil_json = br#"{"s": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa!"}"#;
    let evil_tape = json::build(evil_json).unwrap();
    let p_evil = jsonpath::compile(r#"$[?match(@.s, "(a+)+b")]"#).unwrap();
    assert!(eval_nodes(&evil_tape, &p_evil).unwrap().is_empty());

    // RFC 9535 §2.7 normalized path escaping.
    let p_norm = jsonpath::compile_with_paths("$.nested..[1]").unwrap();
    let res = eval_plan(&tape, &p_norm, &NavOptions::default()).unwrap();
    assert_eq!(
        res.normalized_paths,
        vec![r#"$['nested']['a\'b']['c\\d'][1]"#]
    );
}

#[test]
fn jsonpath_multi_step_filter_duplicate_keys_parity() {
    let dup = br#"[{"a":{"x":1},"a":{"b":2}},{"a":{"b":2},"a":{"b":2}},{"a":{"b":3}}]"#;
    let mut tape = json::build(dup).unwrap();

    for hashed in [false, true] {
        if hashed {
            tape.ensure_key_hashes();
        }
        // Existence test must inspect later duplicate `"a"` members instead of breaking on the first.
        let p_exist = jsonpath::compile("$[?@.a.b]").unwrap();
        let p_exist_slow = jsonpath::compile(r#"$[?@["a","nonexistent"]["b"]]"#).unwrap();
        assert_eq!(
            eval_nodes(&tape, &p_exist).unwrap(),
            eval_nodes(&tape, &p_exist_slow).unwrap()
        );
        assert_eq!(eval_nodes(&tape, &p_exist).unwrap().len(), 3);

        // Singular comparison must fall back when an intermediate key is duplicated:
        // item 0 yields exactly 1 `.a.b` node (`2`) -> match;
        // item 1 yields 2 `.a.b` nodes (`[2, 2]`) -> Nothing -> no match;
        // item 2 yields 1 `.a.b` node (`3`) -> != 2 -> no match.
        let p_cmp = jsonpath::compile("$[?@.a.b == 2]").unwrap();
        let p_cnt = jsonpath::compile("$[?count(@.a.b) == 1 && value(@.a.b) == 2]").unwrap();
        let got = eval_nodes(&tape, &p_cmp).unwrap();
        assert_eq!(got, eval_nodes(&tape, &p_cnt).unwrap());
        assert_eq!(got.len(), 1);
    }
}

// ================================================================================================
// 2. W3C XPath 1.0 Conformance
// ================================================================================================

#[test]
fn xpath_all_13_axes_attr_ns_traps_and_doc_order() {
    let xml = r#"<?xml version="1.0"?>
<?pi-a hello?>
<!-- top comment -->
<root xmlns="http://ex.org/def" xmlns:p="http://ex.org/p" id="r">
  <p:item id="i1" p:k="v1">first<sub id="s1">10</sub></p:item>
  <!-- mid -->
  <p:item id="i2" xmlns="" xmlns:p="http://ex.org/p2"><plain id="s2">20</plain></p:item>
  <p:item id="i3">30</p:item>
</root>"#;
    let cst = parse_xml(xml);
    let (tape, _, _) = project_xml_tape(&cst).unwrap();
    let idx = TapeIndex::new(&tape);

    let opts = xpath::XPathOptions {
        namespaces: vec![
            (String::from("d"), String::from("http://ex.org/def")),
            (String::from("p"), String::from("http://ex.org/p")),
            (String::from("p2"), String::from("http://ex.org/p2")),
        ],
        ..Default::default()
    };

    // Child + descendant + namespace-aware QName matching + shadowed prefix!
    let p1 = xpath::compile_with_options("/d:root/p:item", &opts).unwrap();
    assert_eq!(
        elem_ids(&tape, &eval_nodes(&tape, &p1).unwrap()),
        vec!["i1", "i3"]
    );

    let p2 = xpath::compile_with_options("/d:root/p2:item", &opts).unwrap();
    assert_eq!(
        elem_ids(&tape, &eval_nodes(&tape, &p2).unwrap()),
        vec!["i2"]
    );

    // Unprefixed `plain` inside `xmlns=""` (default ns undeclared) matches unnamespaced `plain`.
    let p_plain = xpath::compile_with_options("//plain", &opts).unwrap();
    assert_eq!(
        elem_ids(&tape, &eval_nodes(&tape, &p_plain).unwrap()),
        vec!["s2"]
    );

    // CRITICAL XPath trap #1: `following::*` from an Attribute starts at `first_content(owner_elem)`!
    let p_attr_foll =
        xpath::compile_with_options("//p:item[@id='i1']/@id/following::*", &opts).unwrap();
    let foll = eval_nodes(&tape, &p_attr_foll).unwrap();
    assert_eq!(elem_ids(&tape, &foll), vec!["s1", "i2", "s2", "i3"]);

    // CRITICAL XPath trap #2: `following::*` from a Namespace node also starts at `first_content(owner_elem)`!
    let p_ns_foll =
        xpath::compile_with_options("//p:item[@id='i1']/namespace::xml/following::*", &opts)
            .unwrap();
    let ns_foll = eval_nodes(&tape, &p_ns_foll).unwrap();
    assert_eq!(elem_ids(&tape, &ns_foll), vec!["s1", "i2", "s2", "i3"]);

    // CRITICAL XPath trap #3: `parent::*` of an Attribute or Namespace node is its owning Element!
    let p_attr_par =
        xpath::compile_with_options("//p:item[@id='i1']/@id/parent::*", &opts).unwrap();
    assert_eq!(
        elem_ids(&tape, &eval_nodes(&tape, &p_attr_par).unwrap()),
        vec!["i1"]
    );

    let p_ns_par =
        xpath::compile_with_options("//p:item[@id='i1']/namespace::xml/parent::*", &opts).unwrap();
    assert_eq!(
        elem_ids(&tape, &eval_nodes(&tape, &p_ns_par).unwrap()),
        vec!["i1"]
    );

    // CRITICAL XPath trap #4: `preceding::*` of an Attribute excludes owner_elem and its ancestors!
    let p_attr_prec =
        xpath::compile_with_options("//p:item[@id='i3']/@id/preceding::*", &opts).unwrap();
    assert_eq!(
        elem_ids(&tape, &eval_nodes(&tape, &p_attr_prec).unwrap()),
        vec!["i1", "s1", "i2", "s2"]
    );

    // `preceding-sibling::*[1]` uses reverse-axis proximity position (closest sibling = i2)!
    let p_prec_sib1 =
        xpath::compile_with_options("//p:item[@id='i3']/preceding-sibling::*[1]", &opts).unwrap();
    assert_eq!(
        elem_ids(&tape, &eval_nodes(&tape, &p_prec_sib1).unwrap()),
        vec!["i2"]
    );

    // Rightmost-Spine Climbing `prev_sibling` unit verification directly on TapeIndex!
    let i2_handle = eval_nodes(&tape, &p2).unwrap()[0];
    let i3_handle = eval_nodes(
        &tape,
        &xpath::compile_with_options("//p:item[@id='i3']", &opts).unwrap(),
    )
    .unwrap()[0];
    assert_eq!(idx.prev_sibling(i3_handle), Some(i2_handle));

    // `following-sibling::*`, `ancestor::*`, `ancestor-or-self::*`, `self::*`.
    let p_fsib =
        xpath::compile_with_options("//p:item[@id='i1']/following-sibling::*", &opts).unwrap();
    assert_eq!(
        elem_ids(&tape, &eval_nodes(&tape, &p_fsib).unwrap()),
        vec!["i2", "i3"]
    );

    let p_anc = xpath::compile_with_options("//plain/ancestor::*[1]", &opts).unwrap();
    assert_eq!(
        elem_ids(&tape, &eval_nodes(&tape, &p_anc).unwrap()),
        vec!["i2"]
    );

    // Virtual namespace axis: implicit `xml` binding + shadowed `p` binding + single-u64 W3C doc order!
    let p_order = xpath::compile_with_options(
        "//p:item[@id='i1']/* | //p:item[@id='i1']/@id | //p:item[@id='i1']/namespace::xml | //p:item[@id='i1']",
        &opts,
    )
    .unwrap();
    let res = eval_plan_indexed(&idx, &p_order, &NavOptions::default()).unwrap();
    let ordered = res.value.as_nodes().unwrap();
    assert_eq!(ordered.len(), 4);
    assert_eq!(
        tape.nodes()[ordered[0] as usize].kind(),
        Some(NodeKind::Element)
    ); // owner elem first
    assert!(is_vns(ordered[1])); // virtual namespace second
    assert_eq!(
        tape.nodes()[ordered[2] as usize].kind(),
        Some(NodeKind::Attr)
    ); // attribute third
    assert_eq!(
        tape.nodes()[ordered[3] as usize].kind(),
        Some(NodeKind::Element)
    ); // child element fourth

    // Comments and processing instructions.
    let p_pi = xpath::compile("/processing-instruction('pi-a')").unwrap();
    let pi_nodes = eval_nodes(&tape, &p_pi).unwrap();
    assert_eq!(pi_nodes.len(), 1);
    assert_eq!(idx.xpath_string_value(pi_nodes[0]), "hello");

    let p_comm = xpath::compile("//comment()").unwrap();
    assert_eq!(eval_nodes(&tape, &p_comm).unwrap().len(), 2);
}

#[test]
fn xpath_all_27_functions_ieee_rules_existential_cmp_and_disambiguation() {
    let xml = r#"<doc xml:lang="en-US">
        <ul id="u1"><li id="a">10</li><li id="b">20</li></ul>
        <ul id="u2"><li id="c">30</li><li id="d">40</li></ul>
        <div id="d1"><mod><and><or>ok</or></and></mod></div>
        <mix id="m">  hello   world  </mix>
    </doc>"#;
    let cst = parse_xml(xml);
    let (tape, _, _) = project_xml_tape(&cst).unwrap();

    let eval_num = |q: &str| -> f64 {
        let p = xpath::compile(q).unwrap();
        match eval_plan(&tape, &p, &NavOptions::default()).unwrap().value {
            NavValue::Number(n) => n,
            other => panic!("expected Number for `{q}`, got {other:?}"),
        }
    };
    let eval_str = |q: &str| -> String {
        let p = xpath::compile(q).unwrap();
        match eval_plan(&tape, &p, &NavOptions::default()).unwrap().value {
            NavValue::String(s) => s,
            other => panic!("expected String for `{q}`, got {other:?}"),
        }
    };
    let eval_bool = |q: &str| -> bool {
        let p = xpath::compile(q).unwrap();
        match eval_plan(&tape, &p, &NavOptions::default()).unwrap().value {
            NavValue::Boolean(b) => b,
            other => panic!("expected Boolean for `{q}`, got {other:?}"),
        }
    };

    // Per-parent `//ul/li[1]` vs global `(//ul/li)[1]`.
    assert_eq!(
        elem_ids(
            &tape,
            &eval_nodes(&tape, &xpath::compile("//ul/li[1]").unwrap()).unwrap()
        ),
        vec!["a", "c"]
    );
    assert_eq!(
        elem_ids(
            &tape,
            &eval_nodes(&tape, &xpath::compile("(//ul/li)[1]").unwrap()).unwrap()
        ),
        vec!["a"]
    );
    // `last()` and `position()`.
    assert_eq!(
        elem_ids(
            &tape,
            &eval_nodes(
                &tape,
                &xpath::compile("//ul/li[position() = last()]").unwrap()
            )
            .unwrap()
        ),
        vec!["b", "d"]
    );

    // Lexical disambiguation: `/doc/div/mod/and/or`.
    assert_eq!(eval_str("string(/doc/div/mod/and/or)"), "ok");

    // Existential node-set comparison: BOTH `//li = '10'` AND `//li != '10'` are TRUE!
    assert!(eval_bool("//li = '10'"));
    assert!(eval_bool("//li != '10'"));
    assert!(eval_bool("//li > 35"));
    assert!(!eval_bool("//li > 50"));

    // Numeric functions: count, sum, number, floor, ceiling, round (-0.5 -> -0.0!).
    assert_eq!(eval_num("count(//li)"), 4.0);
    assert_eq!(eval_num("sum(//li)"), 100.0);
    assert_eq!(eval_num("number('  -42.5  ')"), -42.5);
    assert!(eval_num("number('1e5')").is_nan());
    assert_eq!(eval_num("floor(2.9)"), 2.0);
    assert_eq!(eval_num("floor(-2.1)"), -3.0);
    assert_eq!(eval_num("ceiling(2.1)"), 3.0);
    let r_neg_half = eval_num("round(-0.5)");
    assert_eq!(r_neg_half, 0.0);
    assert!(
        r_neg_half.is_sign_negative(),
        "XPath round(-0.5) must be -0.0"
    );
    assert_eq!(eval_num("round(-1.5)"), -1.0);
    assert_eq!(eval_num("round(0.5)"), 1.0);

    // String functions: concat, starts-with, contains, substring-before/after, substring (IEEE rules!),
    // string-length (Unicode scalar values!), normalize-space, translate.
    assert_eq!(eval_str("concat('a', '-', 'b', 'c')"), "a-bc");
    assert!(eval_bool("starts-with('stury', 'stu')"));
    assert!(eval_bool("contains('stury', 'ur')"));
    assert_eq!(eval_str("substring-before('a:b:c', ':')"), "a");
    assert_eq!(eval_str("substring-after('a:b:c', ':')"), "b:c");
    assert_eq!(eval_str("substring('12345', 1.5, 2.6)"), "234");
    assert_eq!(eval_str("substring('12345', 0, 3)"), "12");
    assert_eq!(eval_str("substring('12345', 0 div 0, 3)"), "");
    assert_eq!(eval_str("substring('12345', 1, 0 div 0)"), "");
    assert_eq!(eval_str("substring('12345', -42, 1 div 0)"), "12345");
    assert_eq!(eval_str("substring('12345', -1 div 0, 1 div 0)"), "");
    assert_eq!(eval_num("string-length('café')"), 4.0);
    assert_eq!(eval_str("normalize-space(//mix)"), "hello world");
    assert_eq!(eval_str("translate('--aaa--', 'abc-', 'ABC')"), "AAA");

    // Node-set & boolean functions: id(), local-name(), namespace-uri(), name(), boolean(), not(), true(), false(), lang().
    assert_eq!(
        elem_ids(
            &tape,
            &eval_nodes(&tape, &xpath::compile("id('b d')").unwrap()).unwrap()
        ),
        vec!["b", "d"]
    );
    assert_eq!(eval_str("local-name(/doc)"), "doc");
    assert_eq!(eval_str("name(/doc)"), "doc");
    assert_eq!(eval_str("namespace-uri(/doc)"), "");
    assert!(eval_bool("boolean(//li) and not(false()) and true()"));
    assert_eq!(
        elem_ids(
            &tape,
            &eval_nodes(&tape, &xpath::compile("//mix[lang('en')]").unwrap()).unwrap()
        ),
        vec!["m"]
    );
    assert!(
        eval_nodes(&tape, &xpath::compile("//mix[lang('fr')]").unwrap())
            .unwrap()
            .is_empty()
    );

    // Fast-path Interval-Frontier ASTA (`//doc//ul//li`) and Bit-Parallel ASTA (`/doc/ul/li`).
    assert_eq!(
        elem_ids(
            &tape,
            &eval_nodes(&tape, &xpath::compile("//doc//ul//li").unwrap()).unwrap()
        ),
        vec!["a", "b", "c", "d"]
    );
    assert_eq!(
        elem_ids(
            &tape,
            &eval_nodes(&tape, &xpath::compile("/doc/ul/li").unwrap()).unwrap()
        ),
        vec!["a", "b", "c", "d"]
    );
}

// ================================================================================================
// 3. CSS Selectors Level 4 Conformance
// ================================================================================================

#[test]
fn css4_combinators_attrs_46_html_ci_pseudo_and_pup_suffix() {
    let xml = r#"<html id="root">
        <body id="b">
            <div id="d1" class="card featured" data-role="Hero" type="SUBMIT" lang="en-US">
                <span id="s1">   <!-- comment --> </span>
                <p id="p1" class="lead">Hello world</p>
                <p id="p2" class="note">Second</p>
                <span id="s2">non-empty</span>
            </div>
            <form id="f1">
                <input id="cb1" type="checkbox" checked="checked"/>
                <input id="cb2" type="checkbox" disabled="disabled"/>
                <button id="btn1">Go</button>
            </form>
        </body>
    </html>"#;
    let cst = parse_xml(xml);
    let (tape, _, _) = project_xml_tape(&cst).unwrap();

    let sel = |q: &str| -> Vec<String> {
        let p = css::compile(q).unwrap();
        elem_ids(&tape, &eval_nodes(&tape, &p).unwrap())
    };

    // Combinators: descendant, child, next-sibling `+`, subsequent-sibling `~`.
    assert_eq!(sel("div > p"), vec!["p1", "p2"]);
    assert_eq!(sel("span + p"), vec!["p1"]);
    assert_eq!(sel("span ~ p"), vec!["p1", "p2"]);
    assert_eq!(sel("p + span"), vec!["s2"]);

    // All 7 attribute operators + 46 HTML CI attrs vs non-CI attrs + `i`/`s` flags.
    assert_eq!(sel("[type]"), vec!["d1", "cb1", "cb2"]);
    assert_eq!(sel("[type=submit]"), vec!["d1"]); // HTML CI attr: `SUBMIT` matches `submit`!
    assert!(sel("[type=submit s]").is_empty()); // `s` flag overrides HTML CI!
    assert!(sel("[data-role=hero]").is_empty()); // non-HTML-CI attr is case-sensitive!
    assert_eq!(sel("[data-role=hero i]"), vec!["d1"]); // `i` flag enables ASCII CI!
    assert_eq!(sel("[class~=featured]"), vec!["d1"]);
    assert_eq!(sel("[lang|=en]"), vec!["d1"]);
    assert_eq!(sel("[data-role^=He]"), vec!["d1"]);
    assert_eq!(sel("[data-role$=ro]"), vec!["d1"]);
    assert_eq!(sel("[data-role*=er]"), vec!["d1"]);

    // Quirks mode `.class` / `#id` case-insensitivity.
    let q_opts = css::CssOptions {
        quirks_mode: true,
        ..Default::default()
    };
    let q_plan = css::compile_with_options(".FEATURED", &q_opts).unwrap();
    assert_eq!(
        elem_ids(&tape, &eval_nodes(&tape, &q_plan).unwrap()),
        vec!["d1"]
    );

    // Structural pseudo-classes: :root, :empty (IS_WS_ONLY + comments), :first-child, :last-child,
    // :nth-child(An+B of S), :nth-of-type.
    assert_eq!(sel(":root"), vec!["root"]);
    assert_eq!(sel("div > :empty"), vec!["s1"]);
    assert_eq!(sel("div > :first-child"), vec!["s1"]);
    assert_eq!(sel("div > :last-child"), vec!["s2"]);
    assert_eq!(sel("div > :nth-child(2n of p)"), vec!["p2"]);
    assert_eq!(sel("div > :nth-last-child(1 of span)"), vec!["s2"]);
    assert_eq!(sel("div > :nth-of-type(2)"), vec!["p2", "s2"]);

    // Logical pseudo-classes: :is(), :where(), :not().
    assert_eq!(sel("div > :is(p.lead, span:not(:empty))"), vec!["p1", "s2"]);
    assert_eq!(sel("div > :where(p):not(.note)"), vec!["p1"]);

    // Form & content pseudo-classes: :checked, :disabled, :enabled, :contains().
    assert_eq!(sel(":checked"), vec!["cb1"]);
    assert_eq!(sel(":disabled"), vec!["cb2"]);
    assert_eq!(sel(":enabled"), vec!["cb1", "btn1"]);
    assert_eq!(sel("p:contains('Hello')"), vec!["p1"]);

    // `pup` display suffixes.
    assert_eq!(
        css::compile("div > p json{}").unwrap().display_suffix,
        DisplaySuffix::Json
    );
    assert_eq!(
        css::compile("div > p text{}").unwrap().display_suffix,
        DisplaySuffix::Text
    );
    assert_eq!(
        css::compile("div > p html{}").unwrap().display_suffix,
        DisplaySuffix::Html
    );
    assert_eq!(
        css::compile("div > p attr{class}").unwrap().display_suffix,
        DisplaySuffix::Attr(String::from("class"))
    );
}

#[test]
fn css4_all_has_scopes_and_deep_linear_time() {
    let xml = r#"<root id="r">
        <a id="a1"><b id="b1"><c id="c1"/></b></a>
        <a id="a2"><x id="x1"><c id="c2"/></x></a>
        <a id="a3"/>
        <d id="d1"/>
        <e id="e1"><f id="f1"/></e>
        <g id="g1"/>
    </root>"#;
    let cst = parse_xml(xml);
    let (tape, _, _) = project_xml_tape(&cst).unwrap();

    let sel = |q: &str| -> Vec<String> {
        let p = css::compile(q).unwrap();
        elem_ids(&tape, &eval_nodes(&tape, &p).unwrap())
    };

    // 1. Descendant `:has(c)`
    assert_eq!(sel("a:has(c)"), vec!["a1", "a2"]);
    // 2. Child `:has(> b)`
    assert_eq!(sel("a:has(> b)"), vec!["a1"]);
    // 3. NextSibling `:has(+ d)` and multi-step `:has(+ e f)`
    assert_eq!(sel("a:has(+ d)"), vec!["a3"]);
    assert_eq!(sel("d:has(+ e f)"), vec!["d1"]);
    // 4. SubsequentSibling `:has(~ g)` and multi-step `:has(~ e f)`
    assert_eq!(sel("a:has(~ g)"), vec!["a1", "a2", "a3"]);
    assert_eq!(sel("a:has(~ e f)"), vec!["a1", "a2", "a3"]);

    // Deep nested tree + wide sibling linear-time test: Reverse-Preorder Sibling-Folding Stack
    // Automaton resolves `div:has(span)` and `p:has(~ span)` in O(N) with <= depth + 1 frames!
    let depth = 128usize;
    let width = 1_000usize;
    let mut deep = String::with_capacity(depth * 12 + width * 8 + 64);
    deep.push_str("<root>");
    for _ in 0..depth {
        deep.push_str("<div>");
    }
    deep.push_str("<span/>");
    for _ in 0..depth {
        deep.push_str("</div>");
    }
    for _ in 0..width {
        deep.push_str("<p/>");
    }
    deep.push_str("<span/>");
    deep.push_str("</root>");
    let deep_cst = parse_xml(&deep);
    let (deep_tape, _, _) = project_xml_tape(&deep_cst).unwrap();
    assert_eq!(
        eval_nodes(&deep_tape, &css::compile("div:has(span)").unwrap())
            .unwrap()
            .len(),
        depth
    );
    assert_eq!(
        eval_nodes(&deep_tape, &css::compile("p:has(~ span)").unwrap())
            .unwrap()
            .len(),
        width
    );
}

#[test]
fn css4_namespaces_complex_is_not_and_element_view() {
    let xml = r#"<r xmlns="http://ex.org/a" xmlns:s="http://ex.org/svg">
        <s:rect id="r1" width="10"/>
        <box id="b1" xmlns=""><solo id="u1">text</solo></box>
    </r>"#;
    let cst = parse_xml(xml);
    let (tape, _, _) = project_xml_tape(&cst).unwrap();

    let opts = css::CssOptions {
        namespaces: vec![
            (String::from("svg"), String::from("http://ex.org/svg")),
            (String::from("a"), String::from("http://ex.org/a")),
        ],
        html_mode: false,
        ..Default::default()
    };

    assert_eq!(
        elem_ids(
            &tape,
            &eval_nodes(
                &tape,
                &css::compile_with_options("svg|rect", &opts).unwrap()
            )
            .unwrap()
        ),
        vec!["r1"]
    );
    assert_eq!(
        elem_ids(
            &tape,
            &eval_nodes(&tape, &css::compile_with_options("*|rect", &opts).unwrap()).unwrap()
        ),
        vec!["r1"]
    );
    assert_eq!(
        elem_ids(
            &tape,
            &eval_nodes(&tape, &css::compile_with_options("|box", &opts).unwrap()).unwrap()
        ),
        vec!["b1"]
    );
    assert_eq!(
        elem_ids(
            &tape,
            &eval_nodes(
                &tape,
                &css::compile_with_options("a|r > |box > :only-child", &opts).unwrap()
            )
            .unwrap()
        ),
        vec!["u1"]
    );
    assert_eq!(
        elem_ids(
            &tape,
            &eval_nodes(
                &tape,
                &css::compile_with_options(":is(|box > |solo)", &opts).unwrap()
            )
            .unwrap()
        ),
        vec!["u1"]
    );

    // Verify ElementView trait methods directly on projected tape.
    let r1 = eval_nodes(
        &tape,
        &css::compile_with_options("svg|rect", &opts).unwrap(),
    )
    .unwrap()[0];
    let view = TapeElementView::new(&tape, r1);
    assert_eq!(view.tag_qname(), b"s:rect");
    assert_eq!(view.local_name(), b"rect");
    assert_eq!(view.ns_uri(), b"http://ex.org/svg");
    assert_eq!(view.attr_value(b"width", false), Some(b"10".as_slice()));
    assert!(view.is_empty_element());
}

// ================================================================================================
// 4. UTF-8 Boundaries, Arithmetic Bounds, Ordering, Semantics, and Complexity Guarantees
// ================================================================================================

#[test]
fn css_multibyte_utf8_display_suffix_and_nth_child_extreme_bounds() {
    // Multi-byte UTF-8 characters preceding `{...}` must slice on char boundaries.
    for q in [
        "դ7{}}}}}}",
        "日本語{}",
        "étext{}",
        "div > café text{}",
        "a/* 日本語 */ > b",
        "p:contains(日本語)",
    ] {
        let _ = css::compile(q);
    }
    let ok = css::compile("café text{}").unwrap();
    assert_eq!(ok.display_suffix, DisplaySuffix::Text);

    // Extreme An+B values (including `i32::MIN` and `-1n-2147483647`) must never overflow or panic.
    let xml = r#"<root><a id="a1"/><a id="a2"/><a id="a3"/></root>"#;
    let cst = parse_xml(xml);
    let (tape, _, _) = project_xml_tape(&cst).unwrap();

    for sel in [
        "a:nth-child(-1n-2147483647)",
        "a:nth-child(1n-2147483647)",
        "a:nth-child(-1n+2147483647)",
        "a:nth-child(-2147483647n-2147483647)",
        "a:nth-child(0n-2147483647)",
    ] {
        let plan = css::compile(sel).unwrap();
        let _ = eval_nodes(&tape, &plan).unwrap();
    }

    // Direct IR check covering exact `i32::MIN` with `a = -1`.
    let extreme = NavPlan::with_ops(
        NavDialect::Css,
        vec![
            NavOp::Root,
            NavOp::Step {
                axis: NavAxis::Descendant,
                test: NodeTest::element(None, true, Some(String::from("a")), true),
            },
            NavOp::Filter(NavPred::CssPseudo(CssPseudo::NthChild {
                a: -1,
                b: i32::MIN,
                from_end: false,
                of_filter: None,
            })),
        ],
    );
    assert!(eval_nodes(&tape, &extreme).unwrap().is_empty());
}

#[test]
fn xpath_id_in_paths_unions_predicates_xml_id_and_unary_minus_depth() {
    let xml = r#"<doc>
        <ul id="u1"><li id="a">1</li><li id="b">2</li></ul>
        <ul id="other" xml:id="u2"><li id="c">3</li></ul>
    </doc>"#;
    let cst = parse_xml(xml);
    let (tape, _, _) = project_xml_tape(&cst).unwrap();

    assert_eq!(
        elem_ids(
            &tape,
            &eval_nodes(&tape, &xpath::compile("id('u1')/li").unwrap()).unwrap()
        ),
        vec!["a", "b"]
    );
    assert_eq!(
        elem_ids(
            &tape,
            &eval_nodes(&tape, &xpath::compile("id('b') | id('a')").unwrap()).unwrap()
        ),
        vec!["a", "b"]
    );
    assert_eq!(
        elem_ids(
            &tape,
            &eval_nodes(&tape, &xpath::compile("id('a b')[1]").unwrap()).unwrap()
        ),
        vec!["a"]
    );
    let cnt = eval_plan(
        &tape,
        &xpath::compile("count(id('u1')/li)").unwrap(),
        &NavOptions::default(),
    )
    .unwrap();
    assert_eq!(cnt.value, NavValue::Number(2.0));

    // Non-matching `id` attribute must not shadow a matching `xml:id`.
    assert_eq!(
        elem_ids(
            &tape,
            &eval_nodes(&tape, &xpath::compile("id('u2')/li").unwrap()).unwrap()
        ),
        vec!["c"]
    );

    // Non-node-set EvalExpr inside a multi-step path returns `NavError::TypeError`.
    let bad_path = NavPlan::with_ops(
        NavDialect::XPath,
        vec![
            NavOp::EvalExpr(NavPred::Number(1.0)),
            NavOp::Step {
                axis: NavAxis::Child,
                test: NodeTest::Any,
            },
        ],
    );
    assert!(matches!(
        eval_nodes(&tape, &bad_path),
        Err(NavError::TypeError(_))
    ));

    // Unary `-` parses iteratively and enforces `max_depth` without stack overflow.
    let deep_neg = format!("{}1", "-".repeat(100_000));
    let err = xpath::compile(&deep_neg).unwrap_err();
    assert_eq!(err.kind, CompileErrorKind::Depth);
    assert_eq!(
        eval_plan(
            &tape,
            &xpath::compile("---5").unwrap(),
            &NavOptions::default()
        )
        .unwrap()
        .value,
        NavValue::Number(-5.0)
    );
}

#[test]
fn jsonpath_multi_selector_order_duplicate_key_deep_eq_and_iregexp_unicat() {
    // RFC 9535 §2.5.1.2: node-major selector ordering matches `compile_with_paths`.
    let arr = br#"[{"a":1,"b":2},{"a":3,"b":4}]"#;
    let tape = json::build(arr).unwrap();
    let p_plain = jsonpath::compile("$[*]['a', 'b']").unwrap();
    let p_paths = jsonpath::compile_with_paths("$[*]['a', 'b']").unwrap();
    let plain_vals = json_vals_as_strings(&tape, &eval_nodes(&tape, &p_plain).unwrap());
    let path_res = eval_plan(&tape, &p_paths, &NavOptions::default()).unwrap();
    let path_vals = json_vals_as_strings(&tape, path_res.value.as_nodes().unwrap());
    assert_eq!(plain_vals, vec!["1", "2", "3", "4"]);
    assert_eq!(path_vals, plain_vals);
    assert_eq!(
        path_res.normalized_paths,
        vec!["$[0]['a']", "$[0]['b']", "$[1]['a']", "$[1]['b']"]
    );

    // Deep object equality with duplicate keys compares resolved unique key-value sets.
    let dup_src = br#"[
        {"lhs": {"x": 1, "x": 1}, "rhs": {"x": 1, "y": 2}},
        {"lhs": {"x": 1, "x": 2}, "rhs": {"x": 2}},
        {"lhs": {"x": 1, "x": 2}, "rhs": {"x": 2, "x": 1}}
    ]"#;
    let dup_tape = json::build(dup_src).unwrap();
    let eq_q = jsonpath::compile("$[?@.lhs == @.rhs]").unwrap();
    let eq_hits = eval_nodes(&dup_tape, &eq_q).unwrap();
    assert_eq!(eq_hits.len(), 1);
    let idx_hit = eval_plan(
        &dup_tape,
        &jsonpath::compile_with_paths("$[?@.lhs == @.rhs]").unwrap(),
        &NavOptions::default(),
    )
    .unwrap();
    assert_eq!(idx_hit.normalized_paths, vec!["$[1]"]);

    // Exact RFC 9485 Unicode General Category matching across scripts and unassigned slots.
    assert!(IRegexp::compile(r"\p{Nl}").unwrap().is_full_match("Ⅰ"));
    assert!(!IRegexp::compile(r"\p{Nd}").unwrap().is_full_match("Ⅰ"));
    assert!(IRegexp::compile(r"\p{Mc}").unwrap().is_full_match("ा"));
    assert!(!IRegexp::compile(r"\p{Mn}").unwrap().is_full_match("ा"));
    assert!(IRegexp::compile(r"\p{Lm}").unwrap().is_full_match("ʰ"));
    assert!(IRegexp::compile(r"\p{Nd}+").unwrap().is_full_match("๕৫09"));
    assert!(
        IRegexp::compile(r"\p{Cn}")
            .unwrap()
            .is_full_match("\u{0378}")
    );
    assert!(
        IRegexp::compile(r"\P{L}")
            .unwrap()
            .is_full_match("\u{0378}")
    );
    assert!(
        IRegexp::compile(r"\p{Co}")
            .unwrap()
            .is_full_match("\u{E000}")
    );

    // Quantifiers above 256 compile within `MAX_NFA_STATES`; excessive states reject cleanly.
    let re300 = IRegexp::compile("a{300}").unwrap();
    assert!(re300.is_full_match(&"a".repeat(300)));
    assert!(!re300.is_full_match(&"a".repeat(299)));
    assert!(IRegexp::compile("a{5000}").is_none());
    assert!(IRegexp::compile("(){1000000}").unwrap().is_full_match(""));

    // Cached regex compilation across thousands of items.
    let mut big = String::from("[");
    for i in 0..2_000 {
        if i > 0 {
            big.push(',');
        }
        if i % 2 == 0 {
            big.push_str(r#"{"x":"alpha"}"#);
        } else {
            big.push_str(r#"{"x":"123"}"#);
        }
    }
    big.push(']');
    let big_tape = json::build(big.as_bytes()).unwrap();
    let re_q = jsonpath::compile(r#"$[?match(@.x, "[a-z]+")]"#).unwrap();
    assert_eq!(eval_nodes(&big_tape, &re_q).unwrap().len(), 1_000);
}

#[test]
fn css_html_mode_class_id_optgroup_disabled_and_custom_plan_invariants() {
    // Uppercase CLASS/ID attributes match in HTML mode and stay case-sensitive in XML mode.
    let xml = r#"<root>
        <div CLASS="card primary" ID="d1"/>
        <select>
            <optgroup disabled="disabled">
                <option id="o1">One</option>
            </optgroup>
            <optgroup>
                <option id="o2">Two</option>
            </optgroup>
        </select>
    </root>"#;
    let cst = parse_xml(xml);
    let (tape, _, _) = project_xml_tape(&cst).unwrap();

    assert_eq!(
        eval_nodes(&tape, &css::compile(".card").unwrap())
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        eval_nodes(&tape, &css::compile("#d1").unwrap())
            .unwrap()
            .len(),
        1
    );

    let xml_opts = css::CssOptions {
        html_mode: false,
        ..Default::default()
    };
    assert!(
        eval_nodes(
            &tape,
            &css::compile_with_options(".card", &xml_opts).unwrap()
        )
        .unwrap()
        .is_empty()
    );
    assert!(
        eval_nodes(&tape, &css::compile_with_options("#d1", &xml_opts).unwrap())
            .unwrap()
            .is_empty()
    );

    // `<option>` inside `<optgroup disabled>` matches `:disabled` and not `:enabled`.
    assert_eq!(
        elem_ids(
            &tape,
            &eval_nodes(&tape, &css::compile("option:disabled").unwrap()).unwrap()
        ),
        vec!["o1"]
    );
    assert_eq!(
        elem_ids(
            &tape,
            &eval_nodes(&tape, &css::compile("option:enabled").unwrap()).unwrap()
        ),
        vec!["o2"]
    );

    // Custom `RelativeHas` with a single `NavAxis::Child` step respects its axis (grandparent match).
    let tree = r#"<r id="r"><a id="a1"><b id="b1"><c id="c1"/></b></a></r>"#;
    let tree_cst = parse_xml(tree);
    let (tree_tape, _, _) = project_xml_tape(&tree_cst).unwrap();
    let custom_has = NavPlan::with_ops(
        NavDialect::Css,
        vec![
            NavOp::Root,
            NavOp::Step {
                axis: NavAxis::Descendant,
                test: NodeTest::element(None, true, None, true),
            },
            NavOp::RelativeHas {
                scope: HasScope::Child,
                sub: NavPlan::with_ops(
                    NavDialect::Css,
                    vec![NavOp::Step {
                        axis: NavAxis::Child,
                        test: NodeTest::element(None, true, Some(String::from("c")), true),
                    }],
                ),
            },
        ],
    );
    assert_eq!(
        elem_ids(&tree_tape, &eval_nodes(&tree_tape, &custom_has).unwrap()),
        vec!["a1"]
    );

    // Empty intermediate node-set followed by `NavOp::Root` (directly or via `Union`) resets to root.
    let reset_plan = NavPlan::with_ops(
        NavDialect::XPath,
        vec![
            NavOp::Step {
                axis: NavAxis::Child,
                test: NodeTest::element(None, false, Some(String::from("missing")), false),
            },
            NavOp::Union(vec![NavPlan::with_ops(
                NavDialect::XPath,
                vec![
                    NavOp::Root,
                    NavOp::Step {
                        axis: NavAxis::Descendant,
                        test: NodeTest::element(None, false, Some(String::from("c")), false),
                    },
                ],
            )]),
        ],
    );
    assert_eq!(
        elem_ids(&tree_tape, &eval_nodes(&tree_tape, &reset_plan).unwrap()),
        vec!["c1"]
    );
}

#[test]
fn doc_order_staircase_preceding_vns_and_linear_nested_has_scaling() {
    // `DescendantOrSelf` with mixed element + attribute + virtual namespace inputs stays in W3C doc order.
    let xml = r#"<r xmlns:p="http://ex.org/p" id="r"><a id="a1" k="v"><b id="b1"/></a></r>"#;
    let cst = parse_xml(xml);
    let (tape, _, _) = project_xml_tape(&cst).unwrap();
    let idx = TapeIndex::new(&tape);

    let dos_q =
        xpath::compile("(//a | //a/@k | //a/namespace::xml)/descendant-or-self::node()").unwrap();
    let dos_res = eval_plan_indexed(&idx, &dos_q, &NavOptions::default()).unwrap();
    let dos_nodes = dos_res.value.as_nodes().unwrap();
    assert_eq!(dos_nodes.len(), 4);
    for pair in dos_nodes.windows(2) {
        assert!(
            idx.doc_order_key(pair[0]) < idx.doc_order_key(pair[1]),
            "out-of-order handles: {dos_nodes:?}"
        );
    }

    // Wide document verifying linear-time nested `:has()`, comma `:has(a, b)`, `:not(:has(...))`,
    // `preceding::*`, `preceding-sibling::*[1]`, `:is(item + item)`, and `namespace::*`.
    let n = 800usize;
    let mut wide = String::with_capacity(n * 48 + 128);
    wide.push_str(r#"<root xmlns:a="http://ex.org/a" xmlns:b="http://ex.org/b">"#);
    for i in 0..n {
        if i % 4 == 0 {
            wide.push_str("<div><p><span/></p></div>");
        } else {
            wide.push_str("<div><p/></div>");
        }
    }
    wide.push_str("<!-- c --><?pi x?><tail/></root>");
    let wide_cst = parse_xml(&wide);
    let (wide_tape, _, _) = project_xml_tape(&wide_cst).unwrap();

    // Tight step budget proves O(N) scaling (an O(N^2) or O(N^3) loop would blow past 80_000 steps).
    let tight = NavOptions {
        max_steps: 80_000,
        ..Default::default()
    };
    let nested_has = css::compile("div:has(p:has(span))").unwrap();
    assert_eq!(
        eval_plan(&wide_tape, &nested_has, &tight)
            .unwrap()
            .value
            .as_nodes()
            .unwrap()
            .len(),
        n / 4
    );
    let comma_has = css::compile("div:has(span, b)").unwrap();
    assert_eq!(
        eval_plan(&wide_tape, &comma_has, &tight)
            .unwrap()
            .value
            .as_nodes()
            .unwrap()
            .len(),
        n / 4
    );
    let not_has = css::compile("div:not(:has(span))").unwrap();
    assert_eq!(
        eval_plan(&wide_tape, &not_has, &tight)
            .unwrap()
            .value
            .as_nodes()
            .unwrap()
            .len(),
        n - n / 4
    );

    // Grust Staircase `preceding::*` across all `div`s runs in O(N) and enforces `max_steps`.
    let prec_q = xpath::compile("//div/preceding::div").unwrap();
    assert_eq!(
        eval_plan(&wide_tape, &prec_q, &tight)
            .unwrap()
            .value
            .as_nodes()
            .unwrap()
            .len(),
        n - 1
    );
    let tiny = NavOptions {
        max_steps: 20,
        ..Default::default()
    };
    assert_eq!(
        eval_plan(&wide_tape, &prec_q, &tiny),
        Err(NavError::StepLimitExceeded)
    );

    // Single-step `preceding-sibling::*[1]` and CSS `:is(div + div)` run via `prev_sibling` in O(N).
    let ps1 = xpath::compile("//div/preceding-sibling::*[1]").unwrap();
    assert_eq!(
        eval_plan(&wide_tape, &ps1, &tight)
            .unwrap()
            .value
            .as_nodes()
            .unwrap()
            .len(),
        n - 1
    );
    let css_adj = css::compile(":is(div + div)").unwrap();
    assert_eq!(
        eval_plan(&wide_tape, &css_adj, &tight)
            .unwrap()
            .value
            .as_nodes()
            .unwrap()
            .len(),
        n - 1
    );
    // Skipping comment + PI siblings backward lands on the last `div`.
    let tail_prev = xpath::compile("//tail/preceding-sibling::*[1]").unwrap();
    assert_eq!(eval_nodes(&wide_tape, &tail_prev).unwrap().len(), 1);

    // Virtual namespace lookup across all elements is indexed by owner and stable across calls.
    let wide_idx = TapeIndex::new(&wide_tape);
    let ns_q = xpath::compile("//div/namespace::*").unwrap();
    let ns1 = eval_plan_indexed(&wide_idx, &ns_q, &tight).unwrap();
    let ns2 = eval_plan_indexed(&wide_idx, &ns_q, &tight).unwrap();
    assert_eq!(ns1.value.as_nodes().unwrap().len(), n * 3); // xml + a + b
    assert_eq!(ns1.value, ns2.value);
}

#[test]
fn nav_ancestor_bloom_reverse_axis_last_and_unescape_regressions() {
    use stury::model::{ParseErrorKind, unescape_json_string, unescape_json_string_append};

    // 1. Ancestor bloom filter soundness: subject class inside `:is()`/`:not()` must not leak
    //    into ancestor bloom requirements, and deep CSS/XPath ancestor chains stay exact.
    let xml = r#"<root id="r">
        <div id="d1" class="a"><section class="b"><article class="c">
            <div id="hit" class="inner"><p id="p1">ok</p></div>
        </article></section></div>
        <div id="d2" class="a"><section class="x"><article class="c">
            <div id="miss" class="inner"><p id="p2">no</p></div>
        </article></section></div>
    </root>"#;
    let cst = parse_xml(xml);
    let (tape, _, _) = project_xml_tape(&cst).unwrap();
    let sel = |q: &str| {
        elem_ids(
            &tape,
            &eval_nodes(&tape, &css::compile(q).unwrap()).unwrap(),
        )
    };
    let xp = |q: &str| {
        elem_ids(
            &tape,
            &eval_nodes(&tape, &xpath::compile(q).unwrap()).unwrap(),
        )
    };

    assert_eq!(sel(".a .b .c div.inner"), vec!["hit"]);
    assert_eq!(sel("div.inner:is(.a .b .c div.inner)"), vec!["hit"]);
    assert_eq!(sel("div.inner:not(.a .b .c div.inner)"), vec!["miss"]);
    assert_eq!(sel("p:is(div section article p)"), vec!["p1", "p2"]);
    assert_eq!(sel("#d1 section article p"), vec!["p1"]);
    assert_eq!(
        xp("//p[ancestor::article/ancestor::section]"),
        vec!["p1", "p2"]
    );

    // 2. Reverse-axis `[last()]`, `[position() = last()]`, and `[1]` early-exit parity (including
    //    chained predicates, attribute/namespace origins, and strict document order).
    let list = r#"<root id="r"><g id="g1"><i id="i1" k="1"/><i id="i2" k="2"/><i id="i3" k="3"/></g><g id="g2"><i id="i4" k="4"/></g></root>"#;
    let list_cst = parse_xml(list);
    let (lt, _, _) = project_xml_tape(&list_cst).unwrap();
    let lxp = |q: &str| elem_ids(&lt, &eval_nodes(&lt, &xpath::compile(q).unwrap()).unwrap());

    assert_eq!(lxp("//i[@id='i4']/preceding::i[last()]"), vec!["i1"]);
    assert_eq!(
        lxp("//i[@id='i4']/preceding::i[position() = last()]"),
        vec!["i1"]
    );
    assert_eq!(lxp("//i[@id='i4']/preceding::i[1]"), vec!["i3"]);
    assert_eq!(
        lxp("//i[@id='i4']/preceding::i[last()][@k='1']"),
        vec!["i1"]
    );
    assert_eq!(
        lxp("//i[@id='i4']/preceding::i[last()][@k='9']"),
        Vec::<String>::new()
    );
    assert_eq!(lxp("//i[@id='i4']/@k/preceding::i[last()]"), vec!["i1"]);
    assert_eq!(
        lxp("//i[@id='i3']/preceding-sibling::i[last()]"),
        vec!["i1"]
    );
    assert_eq!(
        lxp("//i[@id='i3']/preceding-sibling::i[position() = last()]"),
        vec!["i1"]
    );
    assert_eq!(lxp("//i[@id='i3']/preceding-sibling::i[1]"), vec!["i2"]);
    assert_eq!(lxp("//i[@id='i1']/ancestor::*[last()]"), vec!["r"]);
    assert_eq!(lxp("//i[@id='i1']/ancestor::*[1]"), vec!["g1"]);
    assert_eq!(lxp("//i[@id='i1']/ancestor-or-self::*[last()]"), vec!["r"]);
    assert_eq!(lxp("//i[@id='i1']/ancestor-or-self::*[1]"), vec!["i1"]);

    // 3. `unescape_json_string`: long clean spans, dense escapes, consecutive `\uXXXX`, surrogates,
    //    and strict error parity.
    let mut out = Vec::new();
    let long_clean = b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    unescape_json_string(long_clean, &mut out).unwrap();
    assert_eq!(out, long_clean);
    unescape_json_string(
        br#"pre\u0041\u00e9\u65e5\u672c\uD83D\uDE00\uD83D\uDE01\n\t\"\\\/post"#,
        &mut out,
    )
    .unwrap();
    assert_eq!(out, "preAé日本😀😁\n\t\"\\/post".as_bytes());
    unescape_json_string_append(br#"!\u0021"#, &mut out).unwrap();
    assert_eq!(out, "preAé日本😀😁\n\t\"\\/post!!".as_bytes());
    for (bad, want) in [
        (&b"abc\\"[..], ParseErrorKind::UnexpectedEof),
        (&b"\\x"[..], ParseErrorKind::InvalidEscape),
        (&b"\\u123"[..], ParseErrorKind::UnexpectedEof),
        (&b"\\u123G"[..], ParseErrorKind::InvalidUnicodeEscape),
        (&b"\\uDC00"[..], ParseErrorKind::InvalidUnicodeEscape),
        (&b"\\uD83D"[..], ParseErrorKind::UnexpectedEof),
        (&b"\\uD83D\\u12"[..], ParseErrorKind::UnexpectedEof),
        (&b"\\uD83D\\n"[..], ParseErrorKind::InvalidUnicodeEscape),
        (&b"\\uD83D\\u0041"[..], ParseErrorKind::InvalidUnicodeEscape),
        (&b"\\uD83Dabc"[..], ParseErrorKind::InvalidUnicodeEscape),
    ] {
        assert_eq!(unescape_json_string(bad, &mut out), Err(want), "{bad:?}");
    }
}
