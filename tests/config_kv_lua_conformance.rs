//! Conformance, writer round-trip, lossless CST editing, DoS/malformed, and Odin `stury`
//! differential parity test suite for INI, Dotenv, Java `.properties`, and Lua Tables.

#![cfg(all(feature = "fmt-config", feature = "fmt-json"))]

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
            "g = 7\n\n[sec]\n  flag = true\n"
        );

        let mut wt = IniWriter::new(WriteOptions {
            tab: true,
            ..Default::default()
        })
        .unwrap();
        let mut tbuf = Vec::new();
        wt.write_scalar(&sv, &mut tbuf).unwrap();
        wt.finish(&mut tbuf).unwrap();
        assert_eq!(
            String::from_utf8(tbuf).unwrap(),
            "g = 7\n\n[sec]\n\tflag = true\n"
        );

        let mut wc = IniWriter::new(WriteOptions {
            compact: true,
            ..Default::default()
        })
        .unwrap();
        let mut cbuf = Vec::new();
        wc.write_scalar(&sv, &mut cbuf).unwrap();
        wc.finish(&mut cbuf).unwrap();
        assert_eq!(
            String::from_utf8(cbuf).unwrap(),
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
    assert_eq!(out, "A=\"one # hash\"\n# header\nB='two'\nC=bare # trail\n");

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

// ---------------------------------------------------------------------------
// 6. Security, Boundary, Layout & Fact-Tracking Regressions
// ---------------------------------------------------------------------------

#[test]
fn multiline_comment_edits_preserve_structure_in_ini_dotenv_and_properties() {
    use stury::model::cst::EditError;

    // INI head/footer multiline comments prefix every line (LF and bare CR); inline rejects breaks.
    let ini = IniCstAdapter::default();
    let mut t = ini
        .parse(SourceBuf::from_utf8(b"a = 1\n".to_vec()).unwrap())
        .unwrap();
    let a = ini.resolve_path(&mut t, &[EditStep::Key("a")]).unwrap();
    assert_eq!(
        ini.set_fact(
            &mut t,
            ChildId::node(a).unwrap(),
            FactEdit::InlineComment("ok\nevil = 2".into())
        ),
        Err(EditError::UnspellableValue)
    );
    assert_eq!(
        ini.set_fact(
            &mut t,
            ChildId::node(a).unwrap(),
            FactEdit::InlineComment("ok\revil = 2".into())
        ),
        Err(EditError::UnspellableValue)
    );
    ini.set_fact(
        &mut t,
        ChildId::node(a).unwrap(),
        FactEdit::HeadComment("line1\nevil = 2\r[bad]".into()),
    )
    .unwrap();
    ini.set_fact(
        &mut t,
        ChildId::node(a).unwrap(),
        FactEdit::FooterComment("foot1\nevil2 = 3".into()),
    )
    .unwrap();
    let rendered = String::from_utf8(t.render()).unwrap();
    assert_eq!(
        parse_ini_json(&rendered, IniOptions::default()),
        r#"{"a":1}"#
    );

    // Dotenv head/footer multiline comments prefix every line; inline rejects breaks.
    let env = DotenvCstAdapter::default();
    let mut dt = env
        .parse(SourceBuf::from_utf8(b"A=1\n".to_vec()).unwrap())
        .unwrap();
    let da = env.resolve_path(&mut dt, &[EditStep::Key("A")]).unwrap();
    assert_eq!(
        env.set_fact(
            &mut dt,
            ChildId::node(da).unwrap(),
            FactEdit::InlineComment("ok\nEVIL=2".into())
        ),
        Err(EditError::UnspellableValue)
    );
    env.set_fact(
        &mut dt,
        ChildId::node(da).unwrap(),
        FactEdit::HeadComment("note\nEVIL=2\rEVIL2=3".into()),
    )
    .unwrap();
    env.set_fact(
        &mut dt,
        ChildId::node(da).unwrap(),
        FactEdit::FooterComment("end\nEVIL3=4".into()),
    )
    .unwrap();
    let d_rendered = String::from_utf8(dt.render()).unwrap();
    assert_eq!(
        parse_dotenv_json(&d_rendered, DotenvOptions::default()),
        r#"{"A":"1"}"#
    );

    // Properties head/footer multiline comments prefix every line (even without trailing newline).
    let props = PropertiesCstAdapter::default();
    let mut pt = props
        .parse(SourceBuf::from_utf8(b"a=1".to_vec()).unwrap())
        .unwrap();
    let pa = props.resolve_path(&mut pt, &[EditStep::Key("a")]).unwrap();
    props
        .set_fact(
            &mut pt,
            ChildId::node(pa).unwrap(),
            FactEdit::HeadComment("h1\nevil=2\revil2=3".into()),
        )
        .unwrap();
    props
        .set_fact(
            &mut pt,
            ChildId::node(pa).unwrap(),
            FactEdit::FooterComment("f1\nevil3=4".into()),
        )
        .unwrap();
    let p_rendered = String::from_utf8(pt.render()).unwrap();
    assert_eq!(
        parse_props_json(&p_rendered, PropertiesOptions::default()),
        r#"{"a":"1"}"#
    );
}

#[test]
fn raw_value_replacement_rejects_injection_and_trailing_continuations() {
    use stury::model::cst::EditError;

    // Properties raw replacement: reject multi-member injection, leading ws, and odd trailing `\`.
    let props = PropertiesCstAdapter::default();
    let mut pt = props
        .parse(SourceBuf::from_utf8(b"a=1\nb=2\n".to_vec()).unwrap())
        .unwrap();
    let pa = props.resolve_path(&mut pt, &[EditStep::Key("a")]).unwrap();
    for bad in ["1\nevil=99", "foo\\", "foo\\\\\\", " lead", "1\n#comment"] {
        assert_eq!(
            props.replace_raw(&mut pt, ChildId::node(pa).unwrap(), bad),
            Err(EditError::SyntaxError),
            "properties replace_raw should reject {bad:?}"
        );
    }
    props
        .replace_raw(&mut pt, ChildId::node(pa).unwrap(), "foo\\\\")
        .unwrap();
    assert_eq!(
        parse_props_json(
            &String::from_utf8(pt.render()).unwrap(),
            PropertiesOptions::default()
        ),
        r#"{"a":"foo\\","b":"2"}"#
    );

    // INI raw replacement: reject extra members, inline comments, and unquoted trailing `\`.
    let ini = IniCstAdapter::default();
    let mut it = ini
        .parse(SourceBuf::from_utf8(b"a = 1\nb = 2\n".to_vec()).unwrap())
        .unwrap();
    let ia = ini.resolve_path(&mut it, &[EditStep::Key("a")]).unwrap();
    for bad in ["2\nevil = 3", "2 ; extra", "foo\\"] {
        assert_eq!(
            ini.replace_raw(&mut it, ChildId::node(ia).unwrap(), bad),
            Err(EditError::SyntaxError),
            "INI replace_raw should reject {bad:?}"
        );
    }

    // Dotenv raw replacement: reject extra members and inline comments.
    let env = DotenvCstAdapter::default();
    let mut dt = env
        .parse(SourceBuf::from_utf8(b"A=1\nB=2\n".to_vec()).unwrap())
        .unwrap();
    let da = env.resolve_path(&mut dt, &[EditStep::Key("A")]).unwrap();
    for bad in ["2\nEVIL=3", "2 # extra"] {
        assert_eq!(
            env.replace_raw(&mut dt, ChildId::node(da).unwrap(), bad),
            Err(EditError::SyntaxError),
            "Dotenv replace_raw should reject {bad:?}"
        );
    }
}

#[test]
fn dotenv_expansion_enforces_global_limits_and_single_pass_escapes() {
    use stury::model::cst::{CstLimitError, EditError};

    let exp_opts = DotenvOptions {
        duplicates: Duplicates::Last,
        expand: true,
        max_nodes: 0,
    };

    // Single-pass double-quoted escape + expansion semantics.
    assert_eq!(
        parse_dotenv_json("B=hello\nA=\"\\\\$B\"\n", exp_opts),
        r#"{"B":"hello","A":"\\hello"}"#
    );
    assert_eq!(
        parse_dotenv_json("A=\"${UNSET:-\\$LITERAL}\"\n", exp_opts),
        r#"{"A":"$LITERAL"}"#
    );
    assert_eq!(
        parse_dotenv_json(
            "B=world\nA=\"${UNSET:-\\\\$B}\"\nC=\"${B:+\\$KEEP}\"\n",
            exp_opts
        ),
        r#"{"B":"world","A":"\\world","C":"$KEEP"}"#
    );
    assert_eq!(
        expand_dotenv_vars("${UNSET:-\\$LIT}", &BTreeMap::new(), true),
        "$LIT"
    );

    // Exponential expansion bomb must return Limit error instead of OOM or silent truncation.
    let mut bomb = String::from("A=0123456789abcdef\n");
    for _ in 0..24 {
        bomb.push_str("A=$A$A\n");
    }
    let btree = parse_dotenv_cst(SourceBuf::from_utf8(bomb.into_bytes()).unwrap()).unwrap();
    assert_eq!(
        project_dotenv_tape_with_options(&btree, exp_opts).unwrap_err(),
        EditError::Limit(CstLimitError::NodeLimitExceeded)
    );

    // Excessive nested expansion depth returns Limit error.
    let mut deep = String::from("A=\"");
    for _ in 0..40 {
        deep.push_str("${UNSET:-");
    }
    deep.push('x');
    for _ in 0..40 {
        deep.push('}');
    }
    deep.push_str("\"\n");
    let dtree = parse_dotenv_cst(SourceBuf::from_utf8(deep.into_bytes()).unwrap()).unwrap();
    assert_eq!(
        project_dotenv_tape_with_options(&dtree, exp_opts).unwrap_err(),
        EditError::Limit(CstLimitError::NodeLimitExceeded)
    );
}

#[test]
fn ini_empty_section_insert_root_scope_and_reopened_sections() {
    use stury::model::cst::EditError;

    let ini = IniCstAdapter::default();

    // Insert into empty `[sec]` without trailing newline produces valid INI.
    let mut t = ini
        .parse(SourceBuf::from_utf8(b"[sec]".to_vec()).unwrap())
        .unwrap();
    let sec = ini.resolve_path(&mut t, &[EditStep::Key("sec")]).unwrap();
    ini.insert(
        &mut t,
        ChildId::node(sec).unwrap(),
        Position::Last,
        InsertSpec::Member {
            key: "a".into(),
            value: ValueSpec::Int(1),
        },
    )
    .unwrap();
    assert_eq!(
        parse_ini_json(
            &String::from_utf8(t.render()).unwrap(),
            IniOptions::default()
        ),
        r#"{"sec":{"a":1}}"#
    );

    // Root `insert(Last, global)` clamps before `[sec]`; explicit after-section / bad reorder / collisions fail.
    let mut r = ini
        .parse(SourceBuf::from_utf8(b"[sec]\na = 1\n".to_vec()).unwrap())
        .unwrap();
    let root = stury::formats::ini::root_value_node(&r).unwrap();
    let rsec = ini.resolve_path(&mut r, &[EditStep::Key("sec")]).unwrap();
    assert_eq!(
        ini.insert(
            &mut r,
            ChildId::node(root).unwrap(),
            Position::After(ChildId::node(rsec).unwrap()),
            InsertSpec::Member {
                key: "bad".into(),
                value: ValueSpec::Int(9)
            }
        ),
        Err(EditError::LayoutConflict)
    );
    ini.insert(
        &mut r,
        ChildId::node(root).unwrap(),
        Position::Last,
        InsertSpec::Member {
            key: "g".into(),
            value: ValueSpec::Int(2),
        },
    )
    .unwrap();
    assert_eq!(
        parse_ini_json(
            &String::from_utf8(r.render()).unwrap(),
            IniOptions::default()
        ),
        r#"{"g":2,"sec":{"a":1}}"#
    );
    assert_eq!(
        ini.reorder(&mut r, ChildId::node(root).unwrap(), &[1, 0]),
        Err(EditError::LayoutConflict)
    );
    let g = ini.resolve_path(&mut r, &[EditStep::Key("g")]).unwrap();
    assert_eq!(
        ini.move_node(
            &mut r,
            ChildId::node(g).unwrap(),
            ChildId::node(root).unwrap(),
            Position::After(ChildId::node(rsec).unwrap()),
            CommentPolicy::PreserveDetached,
        ),
        Err(EditError::LayoutConflict)
    );
    assert_eq!(
        ini.rename(&mut r, ChildId::node(g).unwrap(), "sec"),
        Err(EditError::BadName)
    );
    assert_eq!(
        ini.rename(&mut r, ChildId::node(rsec).unwrap(), "g"),
        Err(EditError::BadName)
    );

    // Reopened `[sec]`: preserves comments on both headers, accurate close span, full rename & delete.
    let reopened = "; first\n[s]\na = 1\n[other]\nx = 9\n; second\n[s]\nb = 2\n";
    let mut rt = ini
        .parse(SourceBuf::from_utf8(reopened.as_bytes().to_vec()).unwrap())
        .unwrap();
    let (tape, facts, _) = project_ini_tape(&rt).unwrap();
    let comments: Vec<_> = facts
        .as_ref()
        .unwrap()
        .entries()
        .iter()
        .filter(|e| matches!(e.kind, stury::model::facts::FactKind::Comment(_)))
        .collect();
    assert_eq!(
        comments.len(),
        2,
        "both reopened [s] header comments must be kept"
    );
    assert_eq!(
        render_tape_json(&tape),
        r#"{"s":{"a":1,"b":2},"other":{"x":9}}"#
    );

    let s_nid = ini.resolve_path(&mut rt, &[EditStep::Key("s")]).unwrap();
    ini.rename(&mut rt, ChildId::node(s_nid).unwrap(), "renamed")
        .unwrap();
    assert_eq!(
        parse_ini_json(
            &String::from_utf8(rt.render()).unwrap(),
            IniOptions::default()
        ),
        r#"{"renamed":{"a":1,"b":2},"other":{"x":9}}"#
    );
    let ren_nid = ini
        .resolve_path(&mut rt, &[EditStep::Key("renamed")])
        .unwrap();
    ini.delete(
        &mut rt,
        ChildId::node(ren_nid).unwrap(),
        CommentPolicy::DeleteAttached,
    )
    .unwrap();
    assert_eq!(
        parse_ini_json(
            &String::from_utf8(rt.render()).unwrap(),
            IniOptions::default()
        ),
        r#"{"other":{"x":9}}"#
    );
}

#[test]
fn ini_and_dotenv_preserve_inline_comments_on_empty_and_raw_scalar_edits() {
    let ini = IniCstAdapter::default();
    let mut t1 = ini
        .parse(SourceBuf::from_utf8(b"a = 1 #comment\n".to_vec()).unwrap())
        .unwrap();
    let a1 = ini.resolve_path(&mut t1, &[EditStep::Key("a")]).unwrap();
    ini.set(
        &mut t1,
        ChildId::node(a1).unwrap(),
        ValueSpec::String(String::new()),
    )
    .unwrap();
    let r1 = String::from_utf8(t1.render()).unwrap();
    assert!(r1.contains("#comment"));
    assert_eq!(parse_ini_json(&r1, IniOptions::default()), r#"{"a":""}"#);

    let mut t2 = ini
        .parse(SourceBuf::from_utf8(b"a = \"1\"#comment\n".to_vec()).unwrap())
        .unwrap();
    let a2 = ini.resolve_path(&mut t2, &[EditStep::Key("a")]).unwrap();
    ini.replace_raw(&mut t2, ChildId::node(a2).unwrap(), "2")
        .unwrap();
    let r2 = String::from_utf8(t2.render()).unwrap();
    assert!(r2.contains("#comment"));
    assert_eq!(parse_ini_json(&r2, IniOptions::default()), r#"{"a":2}"#);

    let env = DotenvCstAdapter::default();
    let mut dt = env
        .parse(SourceBuf::from_utf8(b"A=\"1\"#comment\n".to_vec()).unwrap())
        .unwrap();
    let da = env.resolve_path(&mut dt, &[EditStep::Key("A")]).unwrap();
    env.replace_raw(&mut dt, ChildId::node(da).unwrap(), "2")
        .unwrap();
    let dr = String::from_utf8(dt.render()).unwrap();
    assert!(dr.contains("#comment"));
    assert_eq!(
        parse_dotenv_json(&dr, DotenvOptions::default()),
        r#"{"A":"2"}"#
    );
}

#[test]
fn properties_space_separated_and_eof_backslash_edits() {
    let props = PropertiesCstAdapter::default();

    // Space-separated set and insert must escape leading `=` / `:`.
    let mut t = props
        .parse(SourceBuf::from_utf8(b"a b\n".to_vec()).unwrap())
        .unwrap();
    let a = props.resolve_path(&mut t, &[EditStep::Key("a")]).unwrap();
    props
        .set(
            &mut t,
            ChildId::node(a).unwrap(),
            ValueSpec::String("=val".into()),
        )
        .unwrap();
    let root = stury::formats::properties::root_value_node(&t).unwrap();
    props
        .insert(
            &mut t,
            ChildId::node(root).unwrap(),
            Position::Last,
            InsertSpec::Member {
                key: "c".into(),
                value: ValueSpec::String(":colon".into()),
            },
        )
        .unwrap();
    assert_eq!(
        parse_props_json(
            &String::from_utf8(t.render()).unwrap(),
            PropertiesOptions::default()
        ),
        r#"{"a":"=val","c":":colon"}"#
    );

    // Insert after EOF entry ending with dangling `\` must not swallow the new entry.
    let mut t2 = props
        .parse(SourceBuf::from_utf8(b"a=foo\\".to_vec()).unwrap())
        .unwrap();
    let r2 = stury::formats::properties::root_value_node(&t2).unwrap();
    props
        .insert(
            &mut t2,
            ChildId::node(r2).unwrap(),
            Position::Last,
            InsertSpec::Member {
                key: "b".into(),
                value: ValueSpec::String("bar".into()),
            },
        )
        .unwrap();
    assert_eq!(
        parse_props_json(
            &String::from_utf8(t2.render()).unwrap(),
            PropertiesOptions::default()
        ),
        r#"{"a":"foo","b":"bar"}"#
    );
}

#[test]
fn lua_semicolon_delimiters_move_node_preamble_comments_and_scaling() {
    use stury::model::facts::{FactKind, FactMask};

    let lua = LuaCstAdapter::default();

    // Semicolon-separated tables: insert, reorder, delete all stay valid Lua.
    let mut st = lua
        .parse(SourceBuf::from_utf8(b"return { a = 1; b = 2 }".to_vec()).unwrap())
        .unwrap();
    let sroot = stury::formats::lua::root_value_node(&st).unwrap();
    lua.insert(
        &mut st,
        ChildId::node(sroot).unwrap(),
        Position::At(1),
        InsertSpec::Member {
            key: "c".into(),
            value: ValueSpec::Int(3),
        },
    )
    .unwrap();
    assert_eq!(
        parse_lua_json(
            &String::from_utf8(st.render()).unwrap(),
            LuaOptions::default()
        ),
        r#"{"a":1,"c":3,"b":2}"#
    );
    lua.reorder(&mut st, ChildId::node(sroot).unwrap(), &[2, 0, 1])
        .unwrap();
    assert_eq!(
        parse_lua_json(
            &String::from_utf8(st.render()).unwrap(),
            LuaOptions::default()
        ),
        r#"{"b":2,"a":1,"c":3}"#
    );
    let c_nid = lua.resolve_path(&mut st, &[EditStep::Key("c")]).unwrap();
    lua.delete(
        &mut st,
        ChildId::node(c_nid).unwrap(),
        CommentPolicy::DeleteAttached,
    )
    .unwrap();
    assert_eq!(
        parse_lua_json(
            &String::from_utf8(st.render()).unwrap(),
            LuaOptions::default()
        ),
        r#"{"b":2,"a":1}"#
    );

    // Same-container move_node rebalances commas; cross-container move strips commas for top-level.
    let mut mt = lua
        .parse(SourceBuf::from_utf8(b"return { a = 1, b = 2 }".to_vec()).unwrap())
        .unwrap();
    let mroot = stury::formats::lua::root_value_node(&mt).unwrap();
    let ma = lua.resolve_path(&mut mt, &[EditStep::Key("a")]).unwrap();
    let mb = lua.resolve_path(&mut mt, &[EditStep::Key("b")]).unwrap();
    lua.move_node(
        &mut mt,
        ChildId::node(mb).unwrap(),
        ChildId::node(mroot).unwrap(),
        Position::Before(ChildId::node(ma).unwrap()),
        CommentPolicy::PreserveDetached,
    )
    .unwrap();
    assert_eq!(
        parse_lua_json(
            &String::from_utf8(mt.render()).unwrap(),
            LuaOptions::default()
        ),
        r#"{"b":2,"a":1}"#
    );

    let mut ct = lua
        .parse(SourceBuf::from_utf8(b"x = 2\nt = { a = 1, b = 2 }\n".to_vec()).unwrap())
        .unwrap();
    let croot = stury::formats::lua::root_value_node(&ct).unwrap();
    let ta = lua
        .resolve_path(&mut ct, &[EditStep::Key("t"), EditStep::Key("a")])
        .unwrap();
    lua.move_node(
        &mut ct,
        ChildId::node(ta).unwrap(),
        ChildId::node(croot).unwrap(),
        Position::Last,
        CommentPolicy::PreserveDetached,
    )
    .unwrap();
    assert_eq!(
        parse_lua_json(
            &String::from_utf8(ct.render()).unwrap(),
            LuaOptions::default()
        ),
        r#"{"x":2,"t":{"b":2},"a":1}"#
    );

    // Cross-container braced->braced move preserves valid delimiters in both source and destination.
    let mut bt = lua
        .parse(
            SourceBuf::from_utf8(b"return { x = { a = 1, b = 2 }, y = { c = 3 } }".to_vec())
                .unwrap(),
        )
        .unwrap();
    let xa = lua
        .resolve_path(&mut bt, &[EditStep::Key("x"), EditStep::Key("a")])
        .unwrap();
    let y = lua.resolve_path(&mut bt, &[EditStep::Key("y")]).unwrap();
    lua.move_node(
        &mut bt,
        ChildId::node(xa).unwrap(),
        ChildId::node(y).unwrap(),
        Position::Last,
        CommentPolicy::PreserveDetached,
    )
    .unwrap();
    assert_eq!(
        parse_lua_json(
            &String::from_utf8(bt.render()).unwrap(),
            LuaOptions::default()
        ),
        r#"{"x":{"b":2},"y":{"c":3,"a":1}}"#
    );

    // Top-level assignment root set to scalar inserts `return`.
    let mut rt = lua
        .parse(SourceBuf::from_utf8(b"a = 1\n".to_vec()).unwrap())
        .unwrap();
    let rroot = stury::formats::lua::root_value_node(&rt).unwrap();
    lua.set(&mut rt, ChildId::node(rroot).unwrap(), ValueSpec::Int(42))
        .unwrap();
    assert_eq!(
        parse_lua_json(
            &String::from_utf8(rt.render()).unwrap(),
            LuaOptions::default()
        ),
        "42"
    );

    // Hex float overflow matches decimal overflow (both rejected).
    assert!(parse_lua_number(b"0x1p2000").is_err());
    assert!(parse_lua_number(b"1e400").is_err());

    // Preamble variable bindings resolve cleanly; self-referential preamble fails.
    assert_eq!(
        parse_lua_json("local x = { a = 1 }; return x", LuaOptions::default()),
        r#"{"a":1}"#
    );
    assert_eq!(
        parse_lua_json(
            "local a = 1\nlocal b = { k = a }\nreturn b\n",
            LuaOptions::default()
        ),
        r#"{"k":1}"#
    );
    assert!(validate_lua(b"local x = x; return x").is_err());

    // Comment facts: no double-record on top-level root; bracketed key head + post-comma inline captured.
    let top_t = lua
        .parse(SourceBuf::from_utf8(b"-- top\na = 1\nb = 2 -- tail\n".to_vec()).unwrap())
        .unwrap();
    let (_, top_f, _) = project_lua_tape(&top_t).unwrap();
    let top_c = top_f
        .as_ref()
        .unwrap()
        .entries()
        .iter()
        .filter(|e| matches!(e.kind, FactKind::Comment(_)))
        .count();
    assert_eq!(top_c, 2, "top-level comments must not be recorded twice");

    let brk_t = lua
        .parse(
            SourceBuf::from_utf8(b"return {\n  -- head\n  [\"k\"] = 1, -- inline\n}\n".to_vec())
                .unwrap(),
        )
        .unwrap();
    let (brk_tape, brk_f, _) = project_lua_tape(&brk_t).unwrap();
    let brk_c = brk_f
        .as_ref()
        .unwrap()
        .entries()
        .iter()
        .filter(|e| matches!(e.kind, FactKind::Comment(_)))
        .count();
    assert_eq!(
        brk_c, 2,
        "bracketed key head and post-comma inline comments must be captured"
    );

    // Comments and style are preserved by LuaWriter.
    let mut lw = LuaWriter::new(WriteOptions::default()).unwrap();
    let mut out = Vec::new();
    let rep = lw.write_tree(&brk_tape, brk_f.as_ref(), &mut out).unwrap();
    assert!(!rep.dropped_facts.contains(FactMask::COMMENT));
    assert!(!rep.dropped_facts.contains(FactMask::STYLE));
    let out_s = String::from_utf8(out).unwrap();
    assert!(out_s.contains("-- head"), "got: {out_s}");
    assert!(out_s.contains("-- inline"), "got: {out_s}");
    assert!(validate_lua(out_s.as_bytes()).is_ok());

    // Mixed indent insert produces valid trivia & Lua.
    let mut mi = lua
        .parse(SourceBuf::from_utf8(b"return {\n\t  a = 1,\n}\n".to_vec()).unwrap())
        .unwrap();
    let mi_root = stury::formats::lua::root_value_node(&mi).unwrap();
    lua.insert(
        &mut mi,
        ChildId::node(mi_root).unwrap(),
        Position::Last,
        InsertSpec::Member {
            key: "b".into(),
            value: ValueSpec::Int(2),
        },
    )
    .unwrap();
    assert_eq!(
        parse_lua_json(
            &String::from_utf8(mi.render()).unwrap(),
            LuaOptions::default()
        ),
        r#"{"a":1,"b":2}"#
    );

    // Long-bracket level selection stays linear on adversarial `]=^k]` input.
    let mut adv = String::new();
    for k in 0..400 {
        adv.push(']');
        for _ in 0..k {
            adv.push('=');
        }
        adv.push(']');
    }
    let eq_pad = "=".repeat(401);
    let valid_lit = format!("return [{eq_pad}[\n{adv}]{eq_pad}]");
    let at = lua
        .parse(SourceBuf::from_utf8(valid_lit.into_bytes()).unwrap())
        .unwrap();
    let (atape, afacts, _) = project_lua_tape(&at).unwrap();
    let rendered = write_with(
        LuaWriter::new(WriteOptions::default()).unwrap(),
        &atape,
        afacts.as_ref(),
    );
    let rt2 = lua
        .parse(SourceBuf::from_utf8(rendered.into_bytes()).unwrap())
        .unwrap();
    let (rtape2, _, _) = project_lua_tape(&rt2).unwrap();
    assert_eq!(render_tape_json(&rtape2), render_tape_json(&atape));
}

#[test]
fn lua_preamble_byte_budget_and_lexical_scoping() {
    use stury::model::cst::{CstLimitError, EditError};

    // DAG byte-amplification bomb (11,111 nodes * 10 KiB string) must fail with NodeLimitExceeded.
    let big = "x".repeat(10_000);
    let bomb = format!(
        "local s = \"{big}\"\n\
         local a = {{s,s,s,s,s,s,s,s,s,s}}\n\
         local b = {{a,a,a,a,a,a,a,a,a,a}}\n\
         local c = {{b,b,b,b,b,b,b,b,b,b}}\n\
         local d = {{c,c,c,c,c,c,c,c,c,c}}\n\
         return d\n"
    );
    let tree = parse_lua_cst(SourceBuf::from_utf8(bomb.into_bytes()).unwrap()).unwrap();
    assert_eq!(
        project_lua_tape(&tree).unwrap_err(),
        EditError::Limit(CstLimitError::NodeLimitExceeded)
    );

    // Lexical scoping: rebinding `a` later must not corrupt earlier `b`, and self-shadowing works.
    assert_eq!(
        parse_lua_json(
            "local a = 1; local b = { x = a }; local a = 2; return b",
            LuaOptions::default()
        ),
        r#"{"x":1}"#
    );
    assert_eq!(
        parse_lua_json(
            "local x = 1; local x = { a = x }; return x",
            LuaOptions::default()
        ),
        r#"{"a":1}"#
    );
    assert_eq!(
        parse_lua_json("local a = 1; local a = 2; return a", LuaOptions::default()),
        "2"
    );
    assert_eq!(
        parse_lua_json("local x = 1; local x = x; return x", LuaOptions::default()),
        "1"
    );
}

#[test]
fn reorder_and_move_preserve_line_boundaries_without_trailing_newline() {
    // INI reorder & move_node without trailing newline (including empty section & trailing `\`).
    let ini = IniCstAdapter::default();
    let mut t = ini
        .parse(SourceBuf::from_utf8(b"a = 1\nb = 2".to_vec()).unwrap())
        .unwrap();
    let r = stury::formats::ini::root_value_node(&t).unwrap();
    ini.reorder(&mut t, ChildId::node(r).unwrap(), &[1, 0])
        .unwrap();
    assert_eq!(
        parse_ini_json(
            &String::from_utf8(t.render()).unwrap(),
            IniOptions::default()
        ),
        r#"{"b":2,"a":1}"#
    );

    let mut t = ini
        .parse(SourceBuf::from_utf8(b"[s1]\na = 1\n[s2]".to_vec()).unwrap())
        .unwrap();
    let r = stury::formats::ini::root_value_node(&t).unwrap();
    ini.reorder(&mut t, ChildId::node(r).unwrap(), &[1, 0])
        .unwrap();
    assert_eq!(
        parse_ini_json(
            &String::from_utf8(t.render()).unwrap(),
            IniOptions::default()
        ),
        r#"{"s2":{},"s1":{"a":1}}"#
    );

    let mut t = ini
        .parse(SourceBuf::from_utf8(b"[s1]\na = 1\n[s2]\nb = 2".to_vec()).unwrap())
        .unwrap();
    let s1 = ini.resolve_path(&mut t, &[EditStep::Key("s1")]).unwrap();
    let b = ini
        .resolve_path(&mut t, &[EditStep::Key("s2"), EditStep::Key("b")])
        .unwrap();
    ini.move_node(
        &mut t,
        ChildId::node(b).unwrap(),
        ChildId::node(s1).unwrap(),
        Position::First,
        CommentPolicy::DeleteAttached,
    )
    .unwrap();
    assert_eq!(
        parse_ini_json(
            &String::from_utf8(t.render()).unwrap(),
            IniOptions::default()
        ),
        r#"{"s1":{"b":2,"a":1},"s2":{}}"#
    );

    let mut t = ini
        .parse(SourceBuf::from_utf8(b"[sec]\na = 1".to_vec()).unwrap())
        .unwrap();
    let r = stury::formats::ini::root_value_node(&t).unwrap();
    let a = ini
        .resolve_path(&mut t, &[EditStep::Key("sec"), EditStep::Key("a")])
        .unwrap();
    ini.move_node(
        &mut t,
        ChildId::node(a).unwrap(),
        ChildId::node(r).unwrap(),
        Position::Last,
        CommentPolicy::DeleteAttached,
    )
    .unwrap();
    assert_eq!(
        parse_ini_json(
            &String::from_utf8(t.render()).unwrap(),
            IniOptions::default()
        ),
        r#"{"a":1,"sec":{}}"#
    );

    // Move EOF entry into an earlier empty section before another section.
    let mut t = ini
        .parse(SourceBuf::from_utf8(b"[s1]\n[s2]\na = 1".to_vec()).unwrap())
        .unwrap();
    let s1 = ini.resolve_path(&mut t, &[EditStep::Key("s1")]).unwrap();
    let a = ini
        .resolve_path(&mut t, &[EditStep::Key("s2"), EditStep::Key("a")])
        .unwrap();
    ini.move_node(
        &mut t,
        ChildId::node(a).unwrap(),
        ChildId::node(s1).unwrap(),
        Position::First,
        CommentPolicy::DeleteAttached,
    )
    .unwrap();
    assert_eq!(
        parse_ini_json(
            &String::from_utf8(t.render()).unwrap(),
            IniOptions::default()
        ),
        r#"{"s1":{"a":1},"s2":{}}"#
    );

    // Dotenv reorder without trailing newline (including inline comment).
    let env = DotenvCstAdapter::default();
    let mut dt = env
        .parse(SourceBuf::from_utf8(b"A=1\nB=2 # comment".to_vec()).unwrap())
        .unwrap();
    let dr = stury::formats::dotenv::root_value_node(&dt).unwrap();
    env.reorder(&mut dt, ChildId::node(dr).unwrap(), &[1, 0])
        .unwrap();
    assert_eq!(
        parse_dotenv_json(
            &String::from_utf8(dt.render()).unwrap(),
            DotenvOptions::default()
        ),
        r#"{"B":"2","A":"1"}"#
    );

    // Properties reorder without trailing newline (including EOF `\`).
    let props = PropertiesCstAdapter::default();
    let mut pt = props
        .parse(SourceBuf::from_utf8(b"a=1\nb=foo\\".to_vec()).unwrap())
        .unwrap();
    let pr = stury::formats::properties::root_value_node(&pt).unwrap();
    props
        .reorder(&mut pt, ChildId::node(pr).unwrap(), &[1, 0])
        .unwrap();
    assert_eq!(
        parse_props_json(
            &String::from_utf8(pt.render()).unwrap(),
            PropertiesOptions::default()
        ),
        r#"{"b":"foo","a":"1"}"#
    );

    // Lua top-level reorder & move_node without trailing newline (including inline comment).
    let lua = LuaCstAdapter::default();
    let mut lt = lua
        .parse(SourceBuf::from_utf8(b"a = 1\nb = 2".to_vec()).unwrap())
        .unwrap();
    let lr = stury::formats::lua::root_value_node(&lt).unwrap();
    lua.reorder(&mut lt, ChildId::node(lr).unwrap(), &[1, 0])
        .unwrap();
    assert_eq!(
        parse_lua_json(
            &String::from_utf8(lt.render()).unwrap(),
            LuaOptions::default()
        ),
        r#"{"b":2,"a":1}"#
    );

    let mut lt2 = lua
        .parse(SourceBuf::from_utf8(b"a = 1\nb = 2 -- note".to_vec()).unwrap())
        .unwrap();
    let lr2 = stury::formats::lua::root_value_node(&lt2).unwrap();
    let lb = lua.resolve_path(&mut lt2, &[EditStep::Key("b")]).unwrap();
    lua.move_node(
        &mut lt2,
        ChildId::node(lb).unwrap(),
        ChildId::node(lr2).unwrap(),
        Position::First,
        CommentPolicy::DeleteAttached,
    )
    .unwrap();
    assert_eq!(
        parse_lua_json(
            &String::from_utf8(lt2.render()).unwrap(),
            LuaOptions::default()
        ),
        r#"{"b":2,"a":1}"#
    );
}

#[test]
fn raw_value_crlf_dotenv_space_footer_backslash_and_ini_cont_quote() {
    use stury::model::cst::EditError;

    // P1 #2: Properties & INI reject trailing `\r`/`\n` in replace_raw.
    let props = PropertiesCstAdapter::default();
    let mut pt = props
        .parse(SourceBuf::from_utf8(b"a=1\nb=2\n".to_vec()).unwrap())
        .unwrap();
    let pa = props.resolve_path(&mut pt, &[EditStep::Key("a")]).unwrap();
    for bad in ["foo\\\r", "foo\\\n", "foo\\\r\n", "1\r"] {
        assert_eq!(
            props.replace_raw(&mut pt, ChildId::node(pa).unwrap(), bad),
            Err(EditError::SyntaxError),
            "properties replace_raw must reject {bad:?}"
        );
    }

    let ini = IniCstAdapter::default();
    let mut it = ini
        .parse(SourceBuf::from_utf8(b"a = 1\nb = 2\n".to_vec()).unwrap())
        .unwrap();
    let ia = ini.resolve_path(&mut it, &[EditStep::Key("a")]).unwrap();
    for bad in ["foo\\\r", "foo\\\n", "foo\\\r\n", "1\r"] {
        assert_eq!(
            ini.replace_raw(&mut it, ChildId::node(ia).unwrap(), bad),
            Err(EditError::SyntaxError),
            "INI replace_raw must reject {bad:?}"
        );
    }

    // P1 #2: Dotenv rejects bare `#...` when `=` has trailing whitespace, allows quoted or no-ws.
    let env = DotenvCstAdapter::default();
    let mut dt = env
        .parse(SourceBuf::from_utf8(b"A = 1\n".to_vec()).unwrap())
        .unwrap();
    let da = env.resolve_path(&mut dt, &[EditStep::Key("A")]).unwrap();
    assert_eq!(
        env.replace_raw(&mut dt, ChildId::node(da).unwrap(), "#ff0000"),
        Err(EditError::SyntaxError)
    );
    env.replace_raw(&mut dt, ChildId::node(da).unwrap(), "\"#ff0000\"")
        .unwrap();
    assert_eq!(
        parse_dotenv_json(
            &String::from_utf8(dt.render()).unwrap(),
            DotenvOptions::default()
        ),
        r##"{"A":"#ff0000"}"##
    );
    let mut dt_nows = env
        .parse(SourceBuf::from_utf8(b"A=1\n".to_vec()).unwrap())
        .unwrap();
    let da2 = env
        .resolve_path(&mut dt_nows, &[EditStep::Key("A")])
        .unwrap();
    env.replace_raw(&mut dt_nows, ChildId::node(da2).unwrap(), "#ff0000")
        .unwrap();
    assert_eq!(
        parse_dotenv_json(
            &String::from_utf8(dt_nows.render()).unwrap(),
            DotenvOptions::default()
        ),
        r##"{"A":"#ff0000"}"##
    );

    // P1 #3: Properties & INI FooterComment on EOF entry ending with `\`.
    let mut pft = props
        .parse(SourceBuf::from_utf8(b"a=foo\\".to_vec()).unwrap())
        .unwrap();
    let pfa = props.resolve_path(&mut pft, &[EditStep::Key("a")]).unwrap();
    props
        .set_fact(
            &mut pft,
            ChildId::node(pfa).unwrap(),
            FactEdit::FooterComment("note".into()),
        )
        .unwrap();
    assert_eq!(
        parse_props_json(
            &String::from_utf8(pft.render()).unwrap(),
            PropertiesOptions::default()
        ),
        r#"{"a":"foo"}"#
    );

    let mut pft2 = props
        .parse(SourceBuf::from_utf8(b"onlykey\\".to_vec()).unwrap())
        .unwrap();
    let pfk = props
        .resolve_path(&mut pft2, &[EditStep::Key("onlykey")])
        .unwrap();
    props
        .set_fact(
            &mut pft2,
            ChildId::node(pfk).unwrap(),
            FactEdit::FooterComment("note".into()),
        )
        .unwrap();
    assert_eq!(
        parse_props_json(
            &String::from_utf8(pft2.render()).unwrap(),
            PropertiesOptions::default()
        ),
        r#"{"onlykey":""}"#
    );

    let mut ift = ini
        .parse(SourceBuf::from_utf8(b"a = foo\\".to_vec()).unwrap())
        .unwrap();
    let ifa = ini.resolve_path(&mut ift, &[EditStep::Key("a")]).unwrap();
    ini.set_fact(
        &mut ift,
        ChildId::node(ifa).unwrap(),
        FactEdit::FooterComment("note".into()),
    )
    .unwrap();
    assert_eq!(
        parse_ini_json(
            &String::from_utf8(ift.render()).unwrap(),
            IniOptions::default()
        ),
        r#"{"a":"foo\\"}"#
    );

    // P1 #4: INI ensure_prev_nl decodes continuation value before quoting.
    let mut ic = ini
        .parse(SourceBuf::from_utf8(b"a = foo\\\n  bar\\".to_vec()).unwrap())
        .unwrap();
    let ic_root = stury::formats::ini::root_value_node(&ic).unwrap();
    ini.insert(
        &mut ic,
        ChildId::node(ic_root).unwrap(),
        Position::Last,
        InsertSpec::Member {
            key: "b".into(),
            value: ValueSpec::Int(1),
        },
    )
    .unwrap();
    assert_eq!(
        parse_ini_json(
            &String::from_utf8(ic.render()).unwrap(),
            IniOptions::default()
        ),
        r#"{"a":"foobar\\","b":1}"#
    );

    // P2: Lua replace_raw rejects trailing `;`, comments, and extra whitespace.
    let lua = LuaCstAdapter::default();
    let mut lt = lua
        .parse(SourceBuf::from_utf8(b"return { a = 1 }".to_vec()).unwrap())
        .unwrap();
    let la = lua.resolve_path(&mut lt, &[EditStep::Key("a")]).unwrap();
    for bad in ["2; -- evil", "2;", "2 -- evil", " 2", "2 ", "-- evil\n2"] {
        assert_eq!(
            lua.replace_raw(&mut lt, ChildId::node(la).unwrap(), bad),
            Err(EditError::SyntaxError),
            "Lua replace_raw must reject {bad:?}"
        );
    }
    lua.replace_raw(&mut lt, ChildId::node(la).unwrap(), "0x10")
        .unwrap();
    assert_eq!(
        parse_lua_json(
            &String::from_utf8(lt.render()).unwrap(),
            LuaOptions::default()
        ),
        r#"{"a":16}"#
    );
}

#[test]
fn file_prefix_bom_and_shebang_stay_at_byte_zero_across_edits() {
    // Dotenv BOM on insert(First), reorder, move_node, delete.
    let env = DotenvCstAdapter::default();
    let mut dt = env
        .parse(SourceBuf::from_utf8("\u{FEFF}A=1\n".as_bytes().to_vec()).unwrap())
        .unwrap();
    let dr = stury::formats::dotenv::root_value_node(&dt).unwrap();
    env.insert(
        &mut dt,
        ChildId::node(dr).unwrap(),
        Position::First,
        InsertSpec::Member {
            key: "Z".into(),
            value: ValueSpec::Int(0),
        },
    )
    .unwrap();
    let out = String::from_utf8(dt.render()).unwrap();
    assert!(out.starts_with('\u{FEFF}'), "Dotenv BOM displaced: {out:?}");
    assert_eq!(
        parse_dotenv_json(&out, DotenvOptions::default()),
        r#"{"Z":"0","A":"1"}"#
    );
    env.reorder(&mut dt, ChildId::node(dr).unwrap(), &[1, 0])
        .unwrap();
    let out = String::from_utf8(dt.render()).unwrap();
    assert!(out.starts_with('\u{FEFF}'), "Dotenv BOM displaced: {out:?}");
    assert_eq!(
        parse_dotenv_json(&out, DotenvOptions::default()),
        r#"{"A":"1","Z":"0"}"#
    );

    // INI BOM on insert(First) & reorder.
    let ini = IniCstAdapter::default();
    let mut it = ini
        .parse(SourceBuf::from_utf8("\u{FEFF}a = 1\n".as_bytes().to_vec()).unwrap())
        .unwrap();
    let ir = stury::formats::ini::root_value_node(&it).unwrap();
    ini.insert(
        &mut it,
        ChildId::node(ir).unwrap(),
        Position::First,
        InsertSpec::Member {
            key: "z".into(),
            value: ValueSpec::Int(0),
        },
    )
    .unwrap();
    let out = String::from_utf8(it.render()).unwrap();
    assert!(out.starts_with('\u{FEFF}'), "INI BOM displaced: {out:?}");
    assert_eq!(
        parse_ini_json(&out, IniOptions::default()),
        r#"{"z":0,"a":1}"#
    );
    ini.reorder(&mut it, ChildId::node(ir).unwrap(), &[1, 0])
        .unwrap();
    let out = String::from_utf8(it.render()).unwrap();
    assert!(out.starts_with('\u{FEFF}'), "INI BOM displaced: {out:?}");
    assert_eq!(
        parse_ini_json(&out, IniOptions::default()),
        r#"{"a":1,"z":0}"#
    );

    // Properties BOM on insert(First) & reorder.
    let props = PropertiesCstAdapter::default();
    let mut pt = props
        .parse(SourceBuf::from_utf8("\u{FEFF}a=1\n".as_bytes().to_vec()).unwrap())
        .unwrap();
    let pr = stury::formats::properties::root_value_node(&pt).unwrap();
    props
        .insert(
            &mut pt,
            ChildId::node(pr).unwrap(),
            Position::First,
            InsertSpec::Member {
                key: "z".into(),
                value: ValueSpec::Int(0),
            },
        )
        .unwrap();
    let out = String::from_utf8(pt.render()).unwrap();
    assert!(
        out.starts_with('\u{FEFF}'),
        "Properties BOM displaced: {out:?}"
    );
    assert_eq!(
        parse_props_json(&out, PropertiesOptions::default()),
        r#"{"z":"0","a":"1"}"#
    );
    props
        .reorder(&mut pt, ChildId::node(pr).unwrap(), &[1, 0])
        .unwrap();
    let out = String::from_utf8(pt.render()).unwrap();
    assert!(
        out.starts_with('\u{FEFF}'),
        "Properties BOM displaced: {out:?}"
    );
    assert_eq!(
        parse_props_json(&out, PropertiesOptions::default()),
        r#"{"a":"1","z":"0"}"#
    );

    // Lua BOM and `#!` shebang on insert(First), reorder, move_node, delete.
    let lua = LuaCstAdapter::default();
    for prefix in [
        "\u{FEFF}",
        "#!/usr/bin/env lua\n",
        "\u{FEFF}#!/usr/bin/env lua\n",
    ] {
        let src = format!("{prefix}a = 1\n");
        let mut lt = lua
            .parse(SourceBuf::from_utf8(src.into_bytes()).unwrap())
            .unwrap();
        let lr = stury::formats::lua::root_value_node(&lt).unwrap();
        lua.insert(
            &mut lt,
            ChildId::node(lr).unwrap(),
            Position::First,
            InsertSpec::Member {
                key: "z".into(),
                value: ValueSpec::Int(0),
            },
        )
        .unwrap();
        let out = String::from_utf8(lt.render()).unwrap();
        assert!(
            out.starts_with(prefix),
            "Lua prefix {prefix:?} displaced on insert: {out:?}"
        );
        assert_eq!(
            parse_lua_json(&out, LuaOptions::default()),
            r#"{"z":0,"a":1}"#
        );

        lua.reorder(&mut lt, ChildId::node(lr).unwrap(), &[1, 0])
            .unwrap();
        let out = String::from_utf8(lt.render()).unwrap();
        assert!(
            out.starts_with(prefix),
            "Lua prefix {prefix:?} displaced on reorder: {out:?}"
        );
        assert_eq!(
            parse_lua_json(&out, LuaOptions::default()),
            r#"{"a":1,"z":0}"#
        );

        let lz = lua.resolve_path(&mut lt, &[EditStep::Key("z")]).unwrap();
        lua.move_node(
            &mut lt,
            ChildId::node(lz).unwrap(),
            ChildId::node(lr).unwrap(),
            Position::First,
            CommentPolicy::DeleteAttached,
        )
        .unwrap();
        let out = String::from_utf8(lt.render()).unwrap();
        assert!(
            out.starts_with(prefix),
            "Lua prefix {prefix:?} displaced on move_node: {out:?}"
        );
        assert_eq!(
            parse_lua_json(&out, LuaOptions::default()),
            r#"{"z":0,"a":1}"#
        );

        let lz2 = lua.resolve_path(&mut lt, &[EditStep::Key("z")]).unwrap();
        lua.delete(
            &mut lt,
            ChildId::node(lz2).unwrap(),
            CommentPolicy::DeleteAttached,
        )
        .unwrap();
        let out = String::from_utf8(lt.render()).unwrap();
        assert!(
            out.starts_with(prefix),
            "Lua prefix {prefix:?} lost on delete: {out:?}"
        );
        assert_eq!(parse_lua_json(&out, LuaOptions::default()), r#"{"a":1}"#);
    }
}

#[test]
fn config_escape_expansion_ini_index_and_lua_security_and_leading_comments() {
    use stury::formats::dotenv::{decode_dotenv_value, expand_dotenv_vars};
    use stury::formats::lua::{LuaNumber, parse_lua_number};
    use stury::formats::properties::decode_properties_text;
    use stury::model::cst::tree::token_flags as TF;
    use stury::model::cst::{CstLimitError, EditError};
    use stury::model::facts::FactKind;
    use stury::model::format::FormatId;
    use stury::model::write::FactsPolicy;

    // 1. Dotenv and Properties decode escaped multibyte UTF-8 in O(N).
    let mut env_esc = Vec::from(b"\"");
    let mut prop_esc = Vec::new();
    for _ in 0..10_000 {
        env_esc.extend_from_slice("\\é".as_bytes());
        prop_esc.extend_from_slice("\\é".as_bytes());
    }
    env_esc.push(b'"');
    let want_utf8 = "é".repeat(10_000);
    assert_eq!(
        decode_dotenv_value(&env_esc, TF::DOUBLE_QUOTED)
            .unwrap()
            .as_ref(),
        want_utf8.as_bytes()
    );
    assert_eq!(
        decode_properties_text(&prop_esc).unwrap().as_ref(),
        want_utf8.as_bytes()
    );

    // 2. Dotenv expansion avoids O(N^2) EOF rescan on unclosed `${`.
    let unclosed = "${".repeat(20_000);
    assert_eq!(
        expand_dotenv_vars(&unclosed, &Default::default(), false),
        unclosed
    );
    let unclosed_tail = format!("A={}}}\n", "${".repeat(10_000));
    let dt = parse_dotenv_cst(SourceBuf::from_utf8(unclosed_tail.into_bytes()).unwrap()).unwrap();
    assert_eq!(
        project_dotenv_tape_with_options(
            &dt,
            DotenvOptions {
                expand: true,
                ..Default::default()
            }
        )
        .unwrap_err(),
        EditError::Limit(CstLimitError::NodeLimitExceeded)
    );

    // 3. INI parser & writer index past 16 sections and detect collisions linearly.
    let mut big_ini = String::from("g0 = 1\n");
    for i in 0..2_000 {
        big_ini.push_str(&format!("[s{i}]\nk = {i}\n"));
    }
    let it = parse_ini_cst(SourceBuf::from_utf8(big_ini.clone().into_bytes()).unwrap()).unwrap();
    let (itape, _, _) = project_ini_tape(&it).unwrap();
    let written = write_with(
        IniWriter::new(WriteOptions::default()).unwrap(),
        &itape,
        None,
    );
    assert!(written.contains("[s1999]"));

    let collide_ini = format!("{big_ini}[g0]\nx = 1\n");
    let cit = parse_ini_cst(SourceBuf::from_utf8(collide_ini.into_bytes()).unwrap()).unwrap();
    assert_eq!(project_ini_tape(&cit).unwrap_err(), EditError::SyntaxError);

    // 4. Lua preamble lookup scales linearly, duplicate-key DAG is budgeted, and max_depth applies
    //    uniformly across aliased tables, recursive build_val, and hex-float exponents.
    let mut wide_pre = String::new();
    for i in 0..2_000 {
        wide_pre.push_str(&format!("local v{i} = {i}\n"));
    }
    wide_pre.push_str("return { first = v0, last = v1999 }\n");
    assert_eq!(
        parse_lua_json(&wide_pre, LuaOptions::default()),
        r#"{"first":0,"last":1999}"#
    );

    let dup_body = "k = 1, ".repeat(200);
    let dup_dag = format!(
        "local a = {{{dup_body}}}\n\
         local b = {{a,a,a,a,a,a,a,a,a,a}}\n\
         local c = {{b,b,b,b,b,b,b,b,b,b}}\n\
         local d = {{c,c,c,c,c,c,c,c,c,c}}\n\
         local e = {{d,d,d,d,d,d,d,d,d,d}}\n\
         return e\n"
    );
    let dtree = parse_lua_cst(SourceBuf::from_utf8(dup_dag.into_bytes()).unwrap()).unwrap();
    assert_eq!(
        project_lua_tape(&dtree).unwrap_err(),
        EditError::Limit(CstLimitError::NodeLimitExceeded)
    );

    let alias_deep =
        parse_lua_cst(SourceBuf::from_utf8(b"local a = {{{1}}}; return {{{a}}}".to_vec()).unwrap())
            .unwrap();
    assert_eq!(
        project_lua_tape_with_options(
            &alias_deep,
            LuaOptions {
                max_depth: 4,
                ..Default::default()
            }
        )
        .unwrap_err(),
        EditError::Limit(CstLimitError::NodeLimitExceeded)
    );

    let lua = LuaCstAdapter::default();
    let mut lt = lua
        .parse(SourceBuf::from_utf8(b"return { a = 1 }".to_vec()).unwrap())
        .unwrap();
    let la = lua.resolve_path(&mut lt, &[EditStep::Key("a")]).unwrap();
    let mut deep_spec = ValueSpec::Int(1);
    for _ in 0..300 {
        deep_spec = ValueSpec::Array(vec![deep_spec]);
    }
    assert_eq!(
        lua.set(&mut lt, ChildId::node(la).unwrap(), deep_spec),
        Err(EditError::Limit(CstLimitError::NodeLimitExceeded))
    );

    let hex_underflow = format!("0x0.{}1", "0".repeat(100_000));
    assert_eq!(
        parse_lua_number(hex_underflow.as_bytes()).unwrap(),
        LuaNumber::Float(0.0)
    );

    // 5. Leading comments before `return { ... }` are preserved in TreeFacts so FactsPolicy::Refuse sees them.
    let commented_lua = b"-- top-of-file comment\nreturn { a = 1 }\n";
    let ctree = parse_lua_cst(SourceBuf::from_utf8(commented_lua.to_vec()).unwrap()).unwrap();
    let (_, cfacts, _) = project_lua_tape(&ctree).unwrap();
    assert!(
        cfacts.is_some_and(|f| f
            .facts_for(0)
            .iter()
            .any(|e| matches!(e.kind, FactKind::Comment(_)))),
        "leading comment before `return` must be recorded in TreeFacts"
    );
    let refused = stury::api::convert(
        commented_lua,
        FormatId::Lua,
        FormatId::Json,
        &WriteOptions {
            facts_policy: FactsPolicy::Refuse,
            ..Default::default()
        },
    );
    assert!(
        refused.is_err(),
        "Lua->JSON under FactsPolicy::Refuse must reject dropped leading comment"
    );
}

#[test]
fn hcl_template_expr_uses_dedicated_fact_mask_and_refuses_lossy_writes() {
    use stury::formats::hcl::{parse_hcl_cst, project_hcl_tape};
    use stury::formats::toml::TomlWriter;
    use stury::model::facts::FactMask;
    use stury::model::write::{FactsPolicy, FormatWriter};

    let hcl_src = b"expr = var.foo + 1\ntpl = \"hello ${var.name}\"\n";
    let tree = parse_hcl_cst(SourceBuf::from_utf8(hcl_src.to_vec()).unwrap()).unwrap();
    let (tape, facts, _) = project_hcl_tape(&tree).unwrap();
    let facts = facts.expect("HCL facts present");
    assert!(facts.mask().contains(FactMask::TEMPLATE_EXPR));
    assert!(!facts.mask().contains(FactMask::STYLE));

    // TomlWriter, IniWriter, DotenvWriter, LuaWriter all report TEMPLATE_EXPR as dropped.
    let mut out = Vec::new();
    let rep_toml = TomlWriter::new(WriteOptions::default())
        .unwrap()
        .write_tree(&tape, Some(&facts), &mut out)
        .unwrap();
    assert!(rep_toml.dropped_facts.contains(FactMask::TEMPLATE_EXPR));

    let mut out_ini = Vec::new();
    let rep_ini = IniWriter::new(WriteOptions::default())
        .unwrap()
        .write_tree(&tape, Some(&facts), &mut out_ini)
        .unwrap();
    assert!(rep_ini.dropped_facts.contains(FactMask::TEMPLATE_EXPR));

    let mut out_lua = Vec::new();
    let rep_lua = LuaWriter::new(WriteOptions::default())
        .unwrap()
        .write_tree(&tape, Some(&facts), &mut out_lua)
        .unwrap();
    assert!(rep_lua.dropped_facts.contains(FactMask::TEMPLATE_EXPR));

    // FactsPolicy::Refuse must refuse HCL -> TOML/INI/Dotenv/Lua/YAML when TEMPLATE_EXPR is present.
    let refuse = WriteOptions {
        facts_policy: FactsPolicy::Refuse,
        ..Default::default()
    };
    for dst in [FormatId::Toml, FormatId::Ini, FormatId::Lua] {
        assert!(
            stury::api::convert(hcl_src, FormatId::Hcl, dst, &refuse).is_err(),
            "expected FactsPolicy::Refuse error converting HCL template/expr to {dst}"
        );
    }
    #[cfg(feature = "fmt-yaml")]
    assert!(
        stury::api::convert(hcl_src, FormatId::Hcl, FormatId::Yaml, &refuse).is_err(),
        "expected FactsPolicy::Refuse error converting HCL template/expr to YAML"
    );
}

#[test]
fn toml_writer_quotes_foreign_plain_datetime_strings_and_emits_value_inline_comments() {
    use stury::formats::toml::{TomlSpec, parse_toml_cst_with_spec, project_toml_tape, write_toml};
    use stury::model::NodeKind;
    use stury::model::facts::{FactKind, FactMask, FactStyle};

    // 1. Plain strings from INI/Dotenv matching TOML datetime syntax must stay quoted strings.
    let ini_src = b"d = 2024-01-15\nt = 12:30:00\nts = 2024-01-15T12:30:00Z\n";
    let ini_tree = parse_ini_cst(SourceBuf::from_utf8(ini_src.to_vec()).unwrap()).unwrap();
    let (ini_tape, ini_facts, _) = project_ini_tape(&ini_tree).unwrap();
    let mut toml_out = Vec::new();
    write_toml(
        &ini_tape,
        ini_facts.as_ref(),
        WriteOptions::default(),
        &mut toml_out,
    )
    .unwrap();
    let toml_s = String::from_utf8(toml_out).unwrap();
    assert!(toml_s.contains("d = \"2024-01-15\""), "got:\n{toml_s}");
    assert!(toml_s.contains("t = \"12:30:00\""), "got:\n{toml_s}");
    assert!(
        toml_s.contains("ts = \"2024-01-15T12:30:00Z\""),
        "got:\n{toml_s}"
    );
    let rt_tree = parse_toml_cst_with_spec(
        SourceBuf::from_utf8(toml_s.into_bytes()).unwrap(),
        TomlSpec::V1_1,
    )
    .unwrap();
    let (rt_tape, _, _) = project_toml_tape(&rt_tree).unwrap();
    assert!(
        rt_tape
            .nodes()
            .iter()
            .all(|n| !matches!(n.kind(), Some(NodeKind::Date32 | NodeKind::Timestamp64))),
        "foreign plain strings must NOT be retyped into TOML temporals"
    );

    // 2. Explicit FactStyle::Temporal on a valid TOML local-time string emits unquoted.
    let raw_tape = stury::formats::json::build(br#"{"lt":"07:32:00"}"#).unwrap();
    let mut tf = stury::model::facts::TreeFacts::new();
    tf.push(2, FactKind::Style(FactStyle::Temporal));
    let mut temporal_out = Vec::new();
    write_toml(
        &raw_tape,
        Some(&tf),
        WriteOptions::default(),
        &mut temporal_out,
    )
    .unwrap();
    assert_eq!(String::from_utf8(temporal_out).unwrap(), "lt = 07:32:00\n");

    // 3. Value-node inline comments in TOML are emitted cleanly without dropping COMMENT.
    let commented_toml =
        b"# head\na = 1 # inline note\narr = [\n  # item note\n  2\n] # arr note\n";
    let ct = parse_toml_cst_with_spec(
        SourceBuf::from_utf8(commented_toml.to_vec()).unwrap(),
        TomlSpec::V1_1,
    )
    .unwrap();
    let (ctape, cfacts, _) = project_toml_tape(&ct).unwrap();
    let mut cout = Vec::new();
    let crep = write_toml(&ctape, cfacts.as_ref(), WriteOptions::default(), &mut cout).unwrap();
    assert_eq!(crep.dropped_facts, FactMask::NONE);
    let cs = String::from_utf8(cout).unwrap();
    assert!(cs.contains("# head"), "got:\n{cs}");
    assert!(cs.contains("a = 1 # inline note"), "got:\n{cs}");
    assert!(cs.contains("# item note"), "got:\n{cs}");
    assert!(cs.contains("# arr note"), "got:\n{cs}");
    assert!(stury::formats::toml::validate(cs.as_bytes()).is_ok());
}

#[test]
fn ini_dotenv_properties_and_lua_writers_emit_tree_facts_comments() {
    use stury::model::facts::FactMask;
    use stury::model::write::FormatWriter;

    // 1. INI comments (root/section/key/inline) round-trip cleanly.
    let ini_src = b"# top\na = 1 # inline a\n# sec note\n[srv]\n# host note\nhost = localhost # inline host\n";
    let itree = parse_ini_cst(SourceBuf::from_utf8(ini_src.to_vec()).unwrap()).unwrap();
    let (itape, ifacts, _) = project_ini_tape(&itree).unwrap();
    let mut iout = Vec::new();
    let irep = IniWriter::new(WriteOptions::default())
        .unwrap()
        .write_tree(&itape, ifacts.as_ref(), &mut iout)
        .unwrap();
    assert!(!irep.dropped_facts.contains(FactMask::COMMENT));
    let is = String::from_utf8(iout).unwrap();
    for frag in [
        "# top",
        "# inline a",
        "# sec note",
        "# host note",
        "# inline host",
    ] {
        assert!(is.contains(frag), "INI missing {frag:?} in:\n{is}");
    }
    let irt = parse_ini_cst(SourceBuf::from_utf8(is.into_bytes()).unwrap()).unwrap();
    let (irt_tape, _, _) = project_ini_tape(&irt).unwrap();
    assert_eq!(render_tape_json(&irt_tape), render_tape_json(&itape));

    // 2. Dotenv comments (head + inline) round-trip cleanly.
    let env_src = b"# env head\nFOO=bar # env inline\n";
    let etree = parse_dotenv_cst(SourceBuf::from_utf8(env_src.to_vec()).unwrap()).unwrap();
    let (etape, efacts, _) = project_dotenv_tape(&etree).unwrap();
    let mut eout = Vec::new();
    let erep = DotenvWriter::new(WriteOptions::default())
        .unwrap()
        .write_tree(&etape, efacts.as_ref(), &mut eout)
        .unwrap();
    assert!(!erep.dropped_facts.contains(FactMask::COMMENT));
    let es = String::from_utf8(eout).unwrap();
    assert!(
        es.contains("# env head") && es.contains("FOO=bar # env inline"),
        "got:\n{es}"
    );
    let ert = parse_dotenv_cst(SourceBuf::from_utf8(es.into_bytes()).unwrap()).unwrap();
    let (ert_tape, _, _) = project_dotenv_tape(&ert).unwrap();
    assert_eq!(render_tape_json(&ert_tape), render_tape_json(&etape));

    // 3. Properties comments round-trip cleanly (full-line, never corrupting values).
    let prop_src = b"! prop header\n# key comment\nk = val\n";
    let ptree = parse_properties_cst(SourceBuf::from_utf8(prop_src.to_vec()).unwrap()).unwrap();
    let (ptape, pfacts, _) = project_properties_tape(&ptree).unwrap();
    let mut pout = Vec::new();
    let prep = PropertiesWriter::new(WriteOptions::default())
        .unwrap()
        .write_tree(&ptape, pfacts.as_ref(), &mut pout)
        .unwrap();
    assert!(!prep.dropped_facts.contains(FactMask::COMMENT));
    let ps = String::from_utf8(pout).unwrap();
    assert!(
        ps.contains("! prop header") && ps.contains("# key comment"),
        "got:\n{ps}"
    );
    let prt = parse_properties_cst(SourceBuf::from_utf8(ps.into_bytes()).unwrap()).unwrap();
    let (prt_tape, _, _) = project_properties_tape(&prt).unwrap();
    assert_eq!(render_tape_json(&prt_tape), render_tape_json(&ptape));

    // 4. Lua comments round-trip cleanly in BOTH pretty and compact mode.
    let lua_src = b"-- file lead\nreturn {\n  -- entry note\n  a = 1, -- inline a\n}\n";
    let ltree = parse_lua_cst(SourceBuf::from_utf8(lua_src.to_vec()).unwrap()).unwrap();
    let (ltape, lfacts, _) = project_lua_tape(&ltree).unwrap();
    for compact in [false, true] {
        let mut lout = Vec::new();
        let lrep = LuaWriter::new(WriteOptions {
            compact,
            ..Default::default()
        })
        .unwrap()
        .write_tree(&ltape, lfacts.as_ref(), &mut lout)
        .unwrap();
        assert!(!lrep.dropped_facts.contains(FactMask::COMMENT));
        let ls = String::from_utf8(lout).unwrap();
        assert!(
            ls.contains("file lead") && ls.contains("entry note") && ls.contains("inline a"),
            "compact={compact} got:\n{ls}"
        );
        assert!(
            validate_lua(ls.as_bytes()).is_ok(),
            "invalid lua compact={compact}:\n{ls}"
        );
        let lrt = parse_lua_cst(SourceBuf::from_utf8(ls.into_bytes()).unwrap()).unwrap();
        let (lrt_tape, _, _) = project_lua_tape(&lrt).unwrap();
        assert_eq!(render_tape_json(&lrt_tape), render_tape_json(&ltape));
    }
}
