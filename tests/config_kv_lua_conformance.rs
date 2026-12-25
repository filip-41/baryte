//! Conformance, writer round-trip, lossless CST editing, DoS/malformed, and Odin `stury`
//! differential parity test suite for INI, Dotenv, Java `.properties`, and Lua Tables.

#![cfg(all(
    feature = "fmt-ini",
    feature = "fmt-dotenv",
    feature = "fmt-properties",
    feature = "fmt-lua"
))]

use std::collections::BTreeMap;
use std::path::Path;
use std::process::{Command, Stdio};

use stury::formats::dotenv::{
    DotenvCstAdapter, DotenvOptions, DotenvWriter, decode_dotenv_value, expand_dotenv_vars,
    parse_dotenv_cst, parse_dotenv_cst_with_options, project_dotenv_tape,
    project_dotenv_tape_with_options, validate as validate_dotenv,
};
use stury::formats::ini::{
    IniCstAdapter, IniOptions, IniWriter, decode_ini_value, parse_ini_cst,
    parse_ini_cst_with_options, project_ini_tape, project_ini_tape_with_options,
    validate as validate_ini,
};
use stury::formats::lua::{
    LuaCstAdapter, LuaNumber, LuaOptions, LuaWriter, decode_lua_string, parse_lua_cst,
    parse_lua_cst_with_options, parse_lua_number, project_lua_tape, project_lua_tape_with_options,
    validate as validate_lua,
};
use stury::formats::make_tree_writer;
use stury::formats::properties::{
    PropertiesCstAdapter, PropertiesOptions, PropertiesWriter, decode_properties_text,
    parse_properties_cst, parse_properties_cst_with_options, project_properties_tape,
    project_properties_tape_with_options, validate as validate_properties,
};
use stury::model::cst::{ChildId, CommentPolicy, FormatId, SourceBuf, token_flags};
use stury::model::facts::TreeFacts;
use stury::model::format::Duplicates;
use stury::model::write::{FormatWriter, WriteOptions};
use stury::model::{NodeKind, TreeTape};
use stury::ops::edit::{EditStep, FactEdit, FactSelector, InsertSpec, Position, ValueSpec};

#[cfg(feature = "__columnar")]
use stury::model::columnar::ScalarValue;

fn render_tape_json(tape: &TreeTape<'_>) -> String {
    let mut w = make_tree_writer(
        FormatId::Json,
        WriteOptions {
            compact: true,
            ..Default::default()
        },
    )
    .expect("json writer");
    let mut out = Vec::new();
    w.write_tree(tape, None, &mut out).expect("write json");
    w.finish(&mut out).expect("finish json");
    String::from_utf8(out).expect("utf8").trim_end().to_string()
}

fn write_with<W: FormatWriter>(mut w: W, tape: &TreeTape<'_>, facts: Option<&TreeFacts>) -> String {
    let mut out = Vec::new();
    let rep = w.write_tree(tape, facts, &mut out).expect("write_tree");
    let fin = w.finish(&mut out).expect("finish");
    assert_eq!(rep.bytes_written, out.len() as u64);
    assert_eq!(fin.bytes_written, out.len() as u64);
    String::from_utf8(out).expect("utf8")
}

fn parse_ini_json(src: &str, opts: IniOptions) -> String {
    let tree =
        parse_ini_cst_with_options(SourceBuf::from_utf8(src.as_bytes().to_vec()).unwrap(), opts)
            .expect("parse ini");
    assert_eq!(tree.render(), src.as_bytes(), "INI lossless CST round-trip");
    let (tape, _, _) = project_ini_tape_with_options(&tree, opts).expect("project ini");
    render_tape_json(&tape)
}

fn parse_dotenv_json(src: &str, opts: DotenvOptions) -> String {
    let tree =
        parse_dotenv_cst_with_options(SourceBuf::from_utf8(src.as_bytes().to_vec()).unwrap(), opts)
            .expect("parse dotenv");
    assert_eq!(
        tree.render(),
        src.as_bytes(),
        "Dotenv lossless CST round-trip"
    );
    let (tape, _, _) = project_dotenv_tape_with_options(&tree, opts).expect("project dotenv");
    render_tape_json(&tape)
}

fn parse_props_json(src: &str, opts: PropertiesOptions) -> String {
    let tree = parse_properties_cst_with_options(
        SourceBuf::from_utf8(src.as_bytes().to_vec()).unwrap(),
        opts,
    )
    .expect("parse properties");
    assert_eq!(
        tree.render(),
        src.as_bytes(),
        "Properties lossless CST round-trip"
    );
    let (tape, _, _) = project_properties_tape_with_options(&tree, opts).expect("project props");
    render_tape_json(&tape)
}

fn parse_lua_json(src: &str, opts: LuaOptions) -> String {
    let tree =
        parse_lua_cst_with_options(SourceBuf::from_utf8(src.as_bytes().to_vec()).unwrap(), opts)
            .expect("parse lua");
    assert_eq!(tree.render(), src.as_bytes(), "Lua lossless CST round-trip");
    let (tape, _, _) = project_lua_tape_with_options(&tree, opts).expect("project lua");
    render_tape_json(&tape)
}

// ---------------------------------------------------------------------------
// 1. INI
// ---------------------------------------------------------------------------

#[test]
fn ini_parse_sections_subsections_escapes_continuations_and_scalars() {
    let src = "\u{FEFF}; leading comment\r\n\
        global = hello\r\n\
        flag = true\r\n\
        off = false\r\n\
        num = -42\r\n\
        flt = 3.25e1\r\n\
        negzero = -0\r\n\
        empty =\r\n\
        color = #ff0000 # trailing hash comment\r\n\
        colon : value ; inline semi\r\n\
        cont = line one \\\r\n  line two\r\n\
        sq = 'raw \\n #notcomment'\r\n\
        dq = \"a\\nb\\tc\\x41\\u00e9\\uD83D\\uDE00\\U0001F600\"\r\n\
        \r\n\
        [db]\r\n\
        host = localhost\r\n\
        [remote \"origin\"]\r\n\
        url = https://example.com\r\n\
        [db]\r\n\
        port = 5432\r\n";

    let got = parse_ini_json(src, IniOptions::default());
    let expected = concat!(
        r##"{"global":"hello","flag":true,"off":false,"num":-42,"flt":3.25e1,"negzero":"-0","##,
        r##""empty":"","color":"#ff0000","colon":"value","cont":"line one line two","##,
        r##""sq":"raw \\n #notcomment","dq":"a\nb\tcAé😀😀","##,
        r##""db":{"host":"localhost","port":5432},"remote \"origin\"":{"url":"https://example.com"}}"##
    );
    assert_eq!(got, expected);
    assert_eq!(parse_ini_json("", IniOptions::default()), "{}");
    assert!(validate_ini(src.as_bytes()).is_ok());
    assert_eq!(
        decode_ini_value(b"'a\\nb'", token_flags::SINGLE_QUOTED)
            .unwrap()
            .as_ref(),
        b"a\\nb"
    );
}

#[test]
fn ini_duplicate_policies_and_collisions() {
    let dup = "a = 1\na = 2\n[s]\nx = 10\nx = 20\n";
    assert_eq!(
        parse_ini_json(
            dup,
            IniOptions {
                duplicates: Duplicates::Last,
                max_nodes: 0
            }
        ),
        r#"{"a":2,"s":{"x":20}}"#
    );
    assert_eq!(
        parse_ini_json(
            dup,
            IniOptions {
                duplicates: Duplicates::First,
                max_nodes: 0
            }
        ),
        r#"{"a":1,"s":{"x":10}}"#
    );
    let all_tree = parse_ini_cst(SourceBuf::from_utf8(dup.as_bytes().to_vec()).unwrap()).unwrap();
    let (all_tape, _, _) = project_ini_tape_with_options(
        &all_tree,
        IniOptions {
            duplicates: Duplicates::All,
            max_nodes: 0,
        },
    )
    .unwrap();
    assert_eq!(
        all_tape.container_len(0),
        Some(3),
        "2 globals 'a' + 1 section 's'"
    );
    assert!(
        validate_ini(b"a = 1\n[a]\nk = 2\n").is_err(),
        "global key colliding with section must fail"
    );
    assert!(validate_ini(b"[a]\nk = 2\n").is_ok());
    let tree = parse_ini_cst(SourceBuf::from_utf8(dup.as_bytes().to_vec()).unwrap()).unwrap();
    assert!(
        project_ini_tape_with_options(
            &tree,
            IniOptions {
                duplicates: Duplicates::Refuse,
                max_nodes: 0
            }
        )
        .is_err()
    );
}

#[test]
fn ini_writer_roundtrip_and_scalar() {
    let src = "b = \"true\"\na = 1\n[z]\nc = 'hi'\n[m]\nk = \"a;b\"\nu = \"café\"\n";
    let tree = parse_ini_cst(SourceBuf::from_utf8(src.as_bytes().to_vec()).unwrap()).unwrap();
    let (tape, facts, _) = project_ini_tape(&tree).unwrap();

    let out = write_with(
        IniWriter::new(WriteOptions {
            sort_keys: true,
            ascii: true,
            ..Default::default()
        })
        .expect("IniWriter::new"),
        &tape,
        facts.as_ref(),
    );
    assert!(out.contains("a = 1\nb = \"true\"\n"));
    assert!(out.contains("u = \"caf\\u00e9\"\n"));
    let rt_tree = parse_ini_cst(SourceBuf::from_utf8(out.into_bytes()).unwrap()).unwrap();
    let (rt_tape, _, _) = project_ini_tape(&rt_tree).unwrap();
    assert_eq!(
        render_tape_json(&rt_tape),
        r#"{"a":1,"b":"true","m":{"k":"a;b","u":"café"},"z":{"c":"hi"}}"#
    );

    #[cfg(feature = "__columnar")]
    {
        let sv = ScalarValue::Struct(vec![
            ("g".into(), ScalarValue::Int64(7)),
            (
                "sec".into(),
                ScalarValue::Struct(vec![("flag".into(), ScalarValue::Bool(true))]),
            ),
        ]);
        let mut w = IniWriter::new(WriteOptions::default()).unwrap();
        let mut buf = Vec::new();
        w.write_scalar(&sv, &mut buf).unwrap();
        w.finish(&mut buf).unwrap();
        assert_eq!(
            String::from_utf8(buf).unwrap(),
            "g = 7\n\n[sec]\nflag = true\n"
        );
    }
}

#[test]
fn ini_lossless_cst_edits_preserve_comments_delimiters_and_crlf() {
    let src = "; header comment\r\n\
        [server]\r\n\
        ; keep host comment\r\n\
        host : 'old.local' ; inline\r\n\
        port : 8080\r\n";
    let adapter = IniCstAdapter::default();
    let mut tree = adapter
        .parse(SourceBuf::from_utf8(src.as_bytes().to_vec()).unwrap())
        .unwrap();

    let host = adapter
        .resolve_path(&mut tree, &[EditStep::Key("server"), EditStep::Key("host")])
        .unwrap();
    adapter
        .set(
            &mut tree,
            ChildId::node(host).unwrap(),
            ValueSpec::String("new.local".into()),
        )
        .unwrap();

    let sec = adapter
        .resolve_path(&mut tree, &[EditStep::Key("server")])
        .unwrap();
    adapter
        .insert(
            &mut tree,
            ChildId::node(sec).unwrap(),
            Position::Last,
            InsertSpec::Member {
                key: "tls".into(),
                value: ValueSpec::Bool(true),
            },
        )
        .unwrap();

    let port = adapter
        .resolve_path(&mut tree, &[EditStep::Key("server"), EditStep::Key("port")])
        .unwrap();
    adapter
        .replace_raw(&mut tree, ChildId::node(port).unwrap(), "9090")
        .unwrap();
    adapter
        .rename(&mut tree, ChildId::node(port).unwrap(), "listen_port")
        .unwrap();
    adapter
        .set_fact(
            &mut tree,
            ChildId::node(sec).unwrap(),
            FactEdit::FooterComment("footer note".into()),
        )
        .unwrap();

    let rendered = String::from_utf8(tree.render()).unwrap();
    assert!(rendered.contains("; header comment\r\n"));
    assert!(rendered.contains("; keep host comment\r\n"));
    assert!(rendered.contains("host : 'new.local' ; inline\r\n"));
    assert!(rendered.contains("listen_port : 9090\r\n"));
    assert!(rendered.contains("tls : true\r\n"));
    assert!(rendered.contains("; footer note"));
    adapter
        .delete_fact(
            &mut tree,
            ChildId::node(sec).unwrap(),
            FactSelector::FooterComment,
        )
        .unwrap();
    assert!(
        !String::from_utf8(tree.render())
            .unwrap()
            .contains("; footer note")
    );

    // Delete with PreserveDetached keeps leading comment, DeleteAttached removes it.
    let del_src = "; detached\n\n; attached\na = 1\nb = 2\n";
    let mut t1 = adapter
        .parse(SourceBuf::from_utf8(del_src.as_bytes().to_vec()).unwrap())
        .unwrap();
    let a1 = adapter
        .resolve_path(&mut t1, &[EditStep::Key("a")])
        .unwrap();
    adapter
        .delete(
            &mut t1,
            ChildId::node(a1).unwrap(),
            CommentPolicy::PreserveDetached,
        )
        .unwrap();
    let r1 = String::from_utf8(t1.render()).unwrap();
    assert!(r1.contains("; detached"));
    assert!(!r1.contains("a = 1"));
    assert!(r1.contains("b = 2"));

    // Reorder keys inside section.
    let mut t2 = adapter
        .parse(SourceBuf::from_utf8(b"[s]\na = 1\nb = 2\nc = 3\n".to_vec()).unwrap())
        .unwrap();
    let s2 = adapter
        .resolve_path(&mut t2, &[EditStep::Key("s")])
        .unwrap();
    adapter
        .reorder(&mut t2, ChildId::node(s2).unwrap(), &[2, 0, 1])
        .unwrap();
    assert_eq!(
        String::from_utf8(t2.render()).unwrap(),
        "[s]\nc = 3\na = 1\nb = 2\n"
    );
}

#[test]
fn ini_malformed_and_dos() {
    for bad in [
        "[unclosed\n",
        "[]\n",
        "no_delim\n",
        "=nokey\n",
        "k = \"unclosed\n",
        "k = 'unclosed\n",
        "k = \"\\u123\"\n",
        "k = \"\\uD83D\"\n",
        "k = \"\\xZZ\"\n",
        "k = \"\\q\"\n",
        "k = bad\x01ctrl\n",
    ] {
        assert!(
            validate_ini(bad.as_bytes()).is_err(),
            "expected INI error on {bad:?}"
        );
    }
    let big = "a = 1\nb = 2\nc = 3\n";
    assert!(
        parse_ini_cst_with_options(
            SourceBuf::from_utf8(big.as_bytes().to_vec()).unwrap(),
            IniOptions {
                duplicates: Duplicates::Last,
                max_nodes: 2
            }
        )
        .is_err()
    );
}

// ---------------------------------------------------------------------------
// 2. Dotenv
// ---------------------------------------------------------------------------

#[test]
fn dotenv_parse_quotes_multiline_export_and_comments() {
    let src = "\u{FEFF}# top comment\r\n\
        PLAIN=hello world\r\n\
        export EXPORTED=yes # inline comment\r\n\
        export=literal_key\r\n\
        COLOR=#ff0000 # still color\r\n\
        EMPTY= # empty with comment\r\n\
        DQ=\"line1\\nline2\\t\\$KEEP\\u00e9\"\r\n\
        SQ='raw\\n$NO'\r\n\
        BT=`multi\r\nline \"with\" 'quotes'`\r\n";

    let got = parse_dotenv_json(src, DotenvOptions::default());
    let expected = concat!(
        r##"{"PLAIN":"hello world","EXPORTED":"yes","export":"literal_key","##,
        r##""COLOR":"#ff0000","EMPTY":"","DQ":"line1\nline2\t$KEEPé","##,
        "\"SQ\":\"raw\\\\n$NO\",\"BT\":\"multi\\r\\nline \\\"with\\\" 'quotes'\"}"
    );
    assert_eq!(got, expected);
    assert_eq!(parse_dotenv_json("", DotenvOptions::default()), "{}");
    assert!(validate_dotenv(src.as_bytes()).is_ok());
    assert_eq!(
        decode_dotenv_value(b"`abc`", token_flags::BLOCK_SCALAR)
            .unwrap()
            .as_ref(),
        b"abc"
    );
}

#[test]
fn dotenv_expansion_and_duplicate_policies() {
    let src = "HOST=localhost\nEMPTY=\nURL=\"http://$HOST:${PORT:-8080}/${EMPTY-fallback}/${EMPTY:-nonempty}/${HOST:+ok}/${EMPTY+set}\"\nESC=\"\\$HOST\"\nRAW='$HOST'\nBARE=$HOST:9000\n";
    let exp_opts = DotenvOptions {
        duplicates: Duplicates::Last,
        expand: true,
        max_nodes: 0,
    };
    let got = parse_dotenv_json(src, exp_opts);
    assert_eq!(
        got,
        r#"{"HOST":"localhost","EMPTY":"","URL":"http://localhost:8080//nonempty/ok/set","ESC":"$HOST","RAW":"$HOST","BARE":"localhost:9000"}"#
    );

    // Deep nested expansion must not overflow the stack.
    let mut deep = String::new();
    for _ in 0..200 {
        deep.push_str("${UNSET:-");
    }
    deep.push('x');
    for _ in 0..200 {
        deep.push('}');
    }
    let _ = expand_dotenv_vars(&deep, &BTreeMap::new(), false);

    // Duplicate policies.
    let dup = "A=1\nA=2\n";
    assert_eq!(
        parse_dotenv_json(
            dup,
            DotenvOptions {
                duplicates: Duplicates::First,
                expand: false,
                max_nodes: 0
            }
        ),
        r#"{"A":"1"}"#
    );
    let all_tree =
        parse_dotenv_cst(SourceBuf::from_utf8(dup.as_bytes().to_vec()).unwrap()).unwrap();
    let (all_tape, _, _) = project_dotenv_tape_with_options(
        &all_tree,
        DotenvOptions {
            duplicates: Duplicates::All,
            expand: false,
            max_nodes: 0,
        },
    )
    .unwrap();
    assert_eq!(all_tape.container_len(0), Some(2));
    let tree = parse_dotenv_cst(SourceBuf::from_utf8(dup.as_bytes().to_vec()).unwrap()).unwrap();
    assert!(
        project_dotenv_tape_with_options(
            &tree,
            DotenvOptions {
                duplicates: Duplicates::Refuse,
                expand: false,
                max_nodes: 0
            }
        )
        .is_err()
    );
}

#[test]
fn dotenv_writer_roundtrip_and_lossless_edits() {
    let src = "# header\r\nexport B='two'\r\nA=\"one # hash\"\r\nC=bare # trail\r\n";
    let adapter = DotenvCstAdapter::default();
    let mut tree = adapter
        .parse(SourceBuf::from_utf8(src.as_bytes().to_vec()).unwrap())
        .unwrap();
    let (tape, facts, _) = project_dotenv_tape(&tree).unwrap();

    let out = write_with(
        DotenvWriter::new(WriteOptions {
            sort_keys: true,
            ..Default::default()
        })
        .expect("DotenvWriter::new"),
        &tape,
        facts.as_ref(),
    );
    assert_eq!(out, "A=\"one # hash\"\nB='two'\nC=bare\n");

    let b = adapter
        .resolve_path(&mut tree, &[EditStep::Key("B")])
        .unwrap();
    adapter
        .set(
            &mut tree,
            ChildId::node(b).unwrap(),
            ValueSpec::String("updated".into()),
        )
        .unwrap();
    adapter
        .rename(&mut tree, ChildId::node(b).unwrap(), "B_NEW")
        .unwrap();
    let root = stury::formats::dotenv::root_value_node(&tree).unwrap();
    adapter
        .insert(
            &mut tree,
            ChildId::node(root).unwrap(),
            Position::Last,
            InsertSpec::Member {
                key: "D".into(),
                value: ValueSpec::String("has # space".into()),
            },
        )
        .unwrap();
    adapter
        .set_fact(
            &mut tree,
            ChildId::node(b).unwrap(),
            FactEdit::InlineComment("edited".into()),
        )
        .unwrap();
    let rendered = String::from_utf8(tree.render()).unwrap();
    assert!(rendered.contains("# header\r\n"));
    assert!(rendered.contains("export B_NEW='updated' # edited\r\n"));
    assert!(rendered.contains("A=\"one # hash\"\r\n"));
    assert!(rendered.contains("C=bare # trail\r\n"));
    assert!(rendered.contains("D=\"has # space\"\r\n"));

    #[cfg(feature = "__columnar")]
    {
        let sv = ScalarValue::Struct(vec![("K".into(), ScalarValue::Int64(42))]);
        let mut w = DotenvWriter::new(WriteOptions::default()).unwrap();
        let mut buf = Vec::new();
        w.write_scalar(&sv, &mut buf).unwrap();
        w.finish(&mut buf).unwrap();
        assert_eq!(String::from_utf8(buf).unwrap(), "K=42\n");
    }
}

#[test]
fn dotenv_malformed_and_dos() {
    for bad in [
        "1BAD=x\n",
        "=nokey\n",
        "NO_EQ\n",
        "A=\"unclosed\n",
        "A='unclosed\n",
        "A=`unclosed\n",
        "A=\"ok\" garbage\n",
        "A=\"\\u12\"\n",
    ] {
        assert!(
            validate_dotenv(bad.as_bytes()).is_err(),
            "expected Dotenv error on {bad:?}"
        );
    }
    assert!(
        parse_dotenv_cst_with_options(
            SourceBuf::from_utf8(b"A=1\nB=2\nC=3\n".to_vec()).unwrap(),
            DotenvOptions {
                duplicates: Duplicates::Last,
                expand: false,
                max_nodes: 2
            }
        )
        .is_err()
    );
}

// ---------------------------------------------------------------------------
// 3. Java .properties
// ---------------------------------------------------------------------------

#[test]
fn properties_parse_separators_continuations_escapes_and_comments() {
    let src = "\u{FEFF}# hash comment with trailing backslash \\\r\n\
        ! bang comment\r\n\
        eq = value1\r\n\
        colon : value2\r\n\
        ws   value3\r\n\
        onlykey\r\n\
        empty=\r\n\
        cont = hello \\\r\n   world\r\n\
        key\\=eq\\:colon\\ sp = \\t\\n\\u00e9\\uD83D\\uDE00\r\n";
    let got = parse_props_json(src, PropertiesOptions::default());
    let expected = concat!(
        r#"{"eq":"value1","colon":"value2","ws":"value3","onlykey":"","empty":"","#,
        r#""cont":"hello world","key=eq:colon sp":"\t\né😀"}"#
    );
    assert_eq!(got, expected);
    assert_eq!(parse_props_json("", PropertiesOptions::default()), "{}");
    assert!(validate_properties(src.as_bytes()).is_ok());
    assert_eq!(
        decode_properties_text(b"a\\u0041b").unwrap().as_ref(),
        b"aAb"
    );
}

#[test]
fn properties_duplicates_writer_and_lossless_edits() {
    let dup = "k=1\nk=2\n";
    assert_eq!(
        parse_props_json(
            dup,
            PropertiesOptions {
                duplicates: Duplicates::First,
                max_nodes: 0
            }
        ),
        r#"{"k":"1"}"#
    );
    let dtree =
        parse_properties_cst(SourceBuf::from_utf8(dup.as_bytes().to_vec()).unwrap()).unwrap();
    let (all_tape, _, _) = project_properties_tape_with_options(
        &dtree,
        PropertiesOptions {
            duplicates: Duplicates::All,
            max_nodes: 0,
        },
    )
    .unwrap();
    assert_eq!(all_tape.container_len(0), Some(2));
    assert!(
        project_properties_tape_with_options(
            &dtree,
            PropertiesOptions {
                duplicates: Duplicates::Refuse,
                max_nodes: 0
            }
        )
        .is_err()
    );

    let src = "! header\r\n#key\\:1 : val1\r\nonlykey\r\nb\\=2 :  lead\r\n";
    let adapter = PropertiesCstAdapter::default();
    let mut tree = adapter
        .parse(SourceBuf::from_utf8(src.as_bytes().to_vec()).unwrap())
        .unwrap();
    let (tape, facts, _) = project_properties_tape(&tree).unwrap();

    let out = write_with(
        PropertiesWriter::new(WriteOptions {
            sort_keys: true,
            ascii: true,
            ..Default::default()
        })
        .expect("PropertiesWriter::new"),
        &tape,
        facts.as_ref(),
    );
    let rt = parse_props_json(&out, PropertiesOptions::default());
    assert_eq!(rt, r#"{"b=2":"lead","onlykey":""}"#);

    let ok = adapter
        .resolve_path(&mut tree, &[EditStep::Key("onlykey")])
        .unwrap();
    adapter
        .set(
            &mut tree,
            ChildId::node(ok).unwrap(),
            ValueSpec::String("now_has_val".into()),
        )
        .unwrap();
    let b2 = adapter
        .resolve_path(&mut tree, &[EditStep::Key("b=2")])
        .unwrap();
    adapter
        .rename(&mut tree, ChildId::node(b2).unwrap(), "new:key")
        .unwrap();
    let root = stury::formats::properties::root_value_node(&tree).unwrap();
    adapter
        .insert(
            &mut tree,
            ChildId::node(root).unwrap(),
            Position::Last,
            InsertSpec::Member {
                key: "added".into(),
                value: ValueSpec::String("v".into()),
            },
        )
        .unwrap();
    adapter
        .set_fact(
            &mut tree,
            ChildId::node(b2).unwrap(),
            FactEdit::HeadComment("bang style".into()),
        )
        .unwrap();
    let rendered = String::from_utf8(tree.render()).unwrap();
    assert!(rendered.contains("! header\r\n"));
    assert!(rendered.contains("onlykey=now_has_val\r\n"));
    assert!(rendered.contains("! bang style\r\nnew\\:key :  lead\r\n"));
    assert!(rendered.contains("added=v\r\n"));
    let mut colon_tree = adapter
        .parse(SourceBuf::from_utf8(b"k1 : v1\r\n".to_vec()).unwrap())
        .unwrap();
    let cr = stury::formats::properties::root_value_node(&colon_tree).unwrap();
    adapter
        .insert(
            &mut colon_tree,
            ChildId::node(cr).unwrap(),
            Position::Last,
            InsertSpec::Member {
                key: "k2".into(),
                value: ValueSpec::String("v2".into()),
            },
        )
        .unwrap();
    assert_eq!(
        String::from_utf8(colon_tree.render()).unwrap(),
        "k1 : v1\r\nk2 : v2\r\n"
    );

    #[cfg(feature = "__columnar")]
    {
        let sv = ScalarValue::Struct(vec![("a=b".into(), ScalarValue::Utf8(" café".into()))]);
        let mut w = PropertiesWriter::new(WriteOptions {
            ascii: true,
            ..Default::default()
        })
        .unwrap();
        let mut buf = Vec::new();
        w.write_scalar(&sv, &mut buf).unwrap();
        w.finish(&mut buf).unwrap();
        assert_eq!(String::from_utf8(buf).unwrap(), "a\\=b=\\ caf\\u00e9\n");
    }
}

#[test]
fn properties_malformed_and_dos() {
    for bad in [
        "k=\\u123\n",
        "k=\\uZZZZ\n",
        "k=\\uD83D\n",
        "k=\\uD83D\\u0041\n",
    ] {
        assert!(
            validate_properties(bad.as_bytes()).is_err(),
            "expected Properties error on {bad:?}"
        );
    }
    assert!(
        parse_properties_cst_with_options(
            SourceBuf::from_utf8(b"a=1\nb=2\nc=3\n".to_vec()).unwrap(),
            PropertiesOptions {
                duplicates: Duplicates::Last,
                max_nodes: 2
            }
        )
        .is_err()
    );
}

// ---------------------------------------------------------------------------
// 4. Lua Tables
// ---------------------------------------------------------------------------

#[test]
fn lua_parse_forms_tables_strings_numbers_and_comments() {
    // 1. Bare table
    assert_eq!(
        parse_lua_json("{ 1, 2, 3 }", LuaOptions::default()),
        "[1,2,3]"
    );
    // 2. Empty input -> {}
    assert_eq!(parse_lua_json("", LuaOptions::default()), "{}");
    // 3. Return scalar
    assert_eq!(parse_lua_json("return 42", LuaOptions::default()), "42");
    // 4. Leading local/global preamble assignments + return table
    let preamble = "#!/usr/bin/env lua\n-- header\nlocal ver = 1;\nmeta = \"ok\"\nreturn {\n  --[[ block ]]\n  arr = {10, 20},\n  [\"k-1\"] = 'a\\z   \n  b',\n  long = [==[\nhello\r\nworld]==],\n  esc = \"\\a\\b\\f\\n\\r\\t\\v\\x41\\65\\u{1F600}\",\n  hex = 0x10,\n  hflt = 0x1.8p+1,\n  flag = true,\n  none = nil,\n}\n";
    let got = parse_lua_json(preamble, LuaOptions::default());
    let expected = concat!(
        r#"{"arr":[10,20],"k-1":"ab","long":"hello\nworld","#,
        r#""esc":"\u0007\b\f\n\r\t\u000bAA😀","hex":16,"hflt":3,"flag":true,"none":null}"#
    );
    assert_eq!(got, expected);

    // 5. Top-level assignments (config file without return)
    assert_eq!(
        parse_lua_json("a = 1\nb = {10, 20}\n", LuaOptions::default()),
        r#"{"a":1,"b":[10,20]}"#
    );

    // 6. Mixed array/keyed table uses 1-based positional string keys
    assert_eq!(
        parse_lua_json("return { 10, a = 2, 20 }", LuaOptions::default()),
        r#"{"1":10,"a":2,"2":20}"#
    );

    // 7. Non-finite floats: 0/0, 1/0, -1/0, math.huge, -math.huge
    let nf_src =
        "return { nan = 0/0, pinf = 1/0, ninf = -1/0, huge = math.huge, nhuge = -math.huge }";
    let nf_tree = parse_lua_cst(SourceBuf::from_utf8(nf_src.as_bytes().to_vec()).unwrap()).unwrap();
    let (nf_tape, _, _) = project_lua_tape(&nf_tree).unwrap();
    let mut vals = Vec::new();
    for n in nf_tape.nodes() {
        if n.kind() == Some(NodeKind::Float) {
            vals.push(f64::from_bits(n.lo()));
        }
    }
    assert_eq!(vals.len(), 5);
    assert!(vals[0].is_nan());
    assert!(vals[1].is_infinite() && vals[1].is_sign_positive());
    assert!(vals[2].is_infinite() && vals[2].is_sign_negative());
    assert!(vals[3].is_infinite() && vals[3].is_sign_positive());
    assert!(vals[4].is_infinite() && vals[4].is_sign_negative());

    // 8. Hex float subnormal & edge cases
    assert_eq!(
        parse_lua_number(b"0x1p-1074").unwrap(),
        LuaNumber::Float(f64::from_bits(1))
    );
    assert_eq!(
        parse_lua_number(b"0xffffffffffffffff").unwrap(),
        LuaNumber::Uint(u64::MAX)
    );
    assert_eq!(
        decode_lua_string(b"[[\nline]]", token_flags::BLOCK_SCALAR)
            .unwrap()
            .as_ref(),
        b"line"
    );
    assert!(validate_lua(preamble.as_bytes()).is_ok());
}

#[test]
fn lua_duplicates_writer_and_lossless_edits() {
    let dup = "return { a = 1, a = 2 }";
    assert_eq!(
        parse_lua_json(
            dup,
            LuaOptions {
                duplicates: Duplicates::First,
                ..Default::default()
            }
        ),
        r#"{"a":1}"#
    );
    let dtree = parse_lua_cst(SourceBuf::from_utf8(dup.as_bytes().to_vec()).unwrap()).unwrap();
    let (all_tape, _, _) = project_lua_tape_with_options(
        &dtree,
        LuaOptions {
            duplicates: Duplicates::All,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(all_tape.container_len(0), Some(2));
    assert!(
        project_lua_tape_with_options(
            &dtree,
            LuaOptions {
                duplicates: Duplicates::Refuse,
                ..Default::default()
            }
        )
        .is_err()
    );

    // Writer round-trip (pretty, compact, tab, sort_keys, ascii, non-finite floats)
    let src = "return { b = [[multi\nline]], a = { 1, 2 }, [\"c-1\"] = \"café\", inf = math.huge, ninf = -1/0, nan = 0/0 }\n";
    let tree = parse_lua_cst(SourceBuf::from_utf8(src.as_bytes().to_vec()).unwrap()).unwrap();
    let (tape, facts, _) = project_lua_tape(&tree).unwrap();
    let pretty = write_with(
        LuaWriter::new(WriteOptions {
            indent: 2,
            sort_keys: true,
            ascii: true,
            ..Default::default()
        })
        .expect("LuaWriter::new"),
        &tape,
        facts.as_ref(),
    );
    assert!(pretty.contains("[\"c-1\"] = \"caf\\u{e9}\""));
    assert!(pretty.contains("inf = math.huge"));
    assert!(pretty.contains("ninf = -math.huge"));
    assert!(pretty.contains("nan = 0/0"));
    assert!(validate_lua(pretty.as_bytes()).is_ok());

    // Lossless CST edits
    let edit_src =
        "-- top\r\nreturn {\r\n  -- keep\r\n  a = 'hello', -- inline\r\n  arr = { 1, 2 },\r\n}\r\n";
    let adapter = LuaCstAdapter::default();
    let mut et = adapter
        .parse(SourceBuf::from_utf8(edit_src.as_bytes().to_vec()).unwrap())
        .unwrap();
    let a = adapter
        .resolve_path(&mut et, &[EditStep::Key("a")])
        .unwrap();
    adapter
        .set(
            &mut et,
            ChildId::node(a).unwrap(),
            ValueSpec::String("world".into()),
        )
        .unwrap();
    adapter
        .rename(&mut et, ChildId::node(a).unwrap(), "not-ident")
        .unwrap();
    let arr1 = adapter
        .resolve_path(&mut et, &[EditStep::Key("arr"), EditStep::Index(1)])
        .unwrap();
    adapter
        .set(&mut et, ChildId::node(arr1).unwrap(), ValueSpec::Int(99))
        .unwrap();
    let arr = adapter
        .resolve_path(&mut et, &[EditStep::Key("arr")])
        .unwrap();
    adapter
        .insert(
            &mut et,
            ChildId::node(arr).unwrap(),
            Position::Last,
            InsertSpec::Item(ValueSpec::Int(100)),
        )
        .unwrap();
    let root = stury::formats::lua::root_value_node(&et).unwrap();
    adapter
        .insert(
            &mut et,
            ChildId::node(root).unwrap(),
            Position::Last,
            InsertSpec::Member {
                key: "nested".into(),
                value: ValueSpec::Object(vec![("x".into(), ValueSpec::Bool(true))]),
            },
        )
        .unwrap();
    adapter
        .set_fact(
            &mut et,
            ChildId::node(root).unwrap(),
            FactEdit::FooterComment("end".into()),
        )
        .unwrap();
    let rendered = String::from_utf8(et.render()).unwrap();
    assert!(rendered.contains("-- top\r\n"));
    assert!(rendered.contains("-- keep\r\n"));
    assert!(rendered.contains("[\"not-ident\"] = 'world', -- inline\r\n"));
    assert!(rendered.contains("arr = { 1, 99, 100 }"));
    assert!(rendered.contains("nested = {x = true}"));
    assert!(rendered.contains("-- end"));
    assert!(validate_lua(rendered.as_bytes()).is_ok());

    #[cfg(feature = "__columnar")]
    {
        let sv = ScalarValue::Struct(vec![(
            "items".into(),
            ScalarValue::List(vec![ScalarValue::Int64(1), ScalarValue::Bool(false)]),
        )]);
        let mut w = LuaWriter::new(WriteOptions {
            compact: true,
            ..Default::default()
        })
        .unwrap();
        let mut buf = Vec::new();
        w.write_scalar(&sv, &mut buf).unwrap();
        w.finish(&mut buf).unwrap();
        assert_eq!(
            String::from_utf8(buf).unwrap(),
            "return {items={1,false}}\n"
        );
    }
}

#[test]
fn lua_malformed_and_dos() {
    for bad in [
        "return function() end",
        "return 1 + 2",
        "return foo",
        "return { 1",
        "return { a = \"unclosed }",
        "return { a = [=[unclosed }",
        "return --[[ unclosed",
        "return { a = \"\\q\" }",
        "return { a = \"\\999\" }",
        "return { [0/0] = 1 }",
        "return 1/0.0x",
        "return 0x1p",
    ] {
        assert!(
            validate_lua(bad.as_bytes()).is_err(),
            "expected Lua error on {bad:?}"
        );
    }

    // Deep nesting (500 levels) must return LimitExceeded without stack overflow.
    let mut deep = String::from("return ");
    for _ in 0..500 {
        deep.push('{');
    }
    for _ in 0..500 {
        deep.push('}');
    }
    assert!(
        parse_lua_cst_with_options(
            SourceBuf::from_utf8(deep.into_bytes()).unwrap(),
            LuaOptions {
                max_depth: 64,
                ..Default::default()
            }
        )
        .is_err()
    );

    // max_nodes budget
    assert!(
        parse_lua_cst_with_options(
            SourceBuf::from_utf8(b"return { 1, 2, 3, 4, 5 }".to_vec()).unwrap(),
            LuaOptions {
                max_nodes: 3,
                ..Default::default()
            }
        )
        .is_err()
    );
}

// ---------------------------------------------------------------------------
// 5. Odin `stury` Differential Parity across ALL 4 Formats
// ---------------------------------------------------------------------------

#[test]
fn odin_stury_differential_parity_all_four_formats() {
    let odin_bin = Path::new("/Users/filip/Projects/stury/build/stury");
    if !odin_bin.exists() {
        return;
    }

    let run_odin = |from: &str, input: &str| -> String {
        let mut child = Command::new(odin_bin)
            .args(["--from", from, "-c", "."])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn odin stury");
        use std::io::Write;
        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(input.as_bytes())
            .unwrap();
        let out = child.wait_with_output().expect("wait odin stury");
        assert!(
            out.status.success(),
            "odin stury --from {from} failed on {input:?}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout)
            .unwrap()
            .trim_end()
            .to_string()
    };

    for ini_case in [
        "",
        "a = 1\nb = true\nc = false\nd = -0\ne = hello\n",
        "; comment\n[sec]\nk : val ; inline\n[sec \"sub\"]\nx = \"a\\nb\"\n[sec]\nk2 = hello \\\n  world\n",
        "color = #ff0000 # comment\nsq = 'a # b'\nempty =\n",
    ] {
        assert_eq!(
            parse_ini_json(ini_case, IniOptions::default()),
            run_odin("ini", ini_case),
            "INI parity mismatch on {ini_case:?}"
        );
    }

    for env_case in [
        "",
        "A=1\nexport B=two # comment\nexport=val\nCOLOR=#ff0000 # c\nEMPTY= # c\n",
        "DQ=\"a\\nb\\tc\"\nSQ='raw\\n'\nBT=`multi\nline`\n",
    ] {
        assert_eq!(
            parse_dotenv_json(env_case, DotenvOptions::default()),
            run_odin("dotenv", env_case),
            "Dotenv parity mismatch on {env_case:?}"
        );
    }

    for prop_case in [
        "",
        "# c \\\na=1\nb : 2\nc   3\nonlykey\nempty=\n",
        "k\\=1\\:2\\ 3 = hello \\\n  world\\n\\u00e9\n! bang\n",
    ] {
        assert_eq!(
            parse_props_json(prop_case, PropertiesOptions::default()),
            run_odin("properties", prop_case),
            "Properties parity mismatch on {prop_case:?}"
        );
    }

    for lua_case in [
        "",
        "return {}",
        "return { 1, 2, 3 }",
        "return { 10, a = 2, 20 }",
        "a = 1\nb = { 10, 20 }\n",
        "return { s = \"a\\nb\\x41\\u{e9}\", l = [[\nraw]], n = 0x10, t = true, f = false, u = nil }",
    ] {
        assert_eq!(
            parse_lua_json(lua_case, LuaOptions::default()),
            run_odin("lua", lua_case),
            "Lua parity mismatch on {lua_case:?}"
        );
    }
}
