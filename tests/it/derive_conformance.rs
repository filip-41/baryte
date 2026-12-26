//! Comprehensive conformance tests for `stury-derive`, non-generic `JsonCursor`,
//! `SturyDecode` / `SturyEncode`, and opt-in `stury::serde_bridge`.

#[cfg(feature = "derive")]
mod derive_tests {
    use std::borrow::Cow;
    use std::collections::BTreeMap;
    use std::marker::PhantomData;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use stury::formats::json::{JsonCursor, JsonKind, ParseOptions};
    use stury::model::ParseErrorKind;
    use stury::{
        SturyDecode, SturyEncode, from_json_slice, from_json_slice_with_options, to_json_vec,
    };

    // ---------------------------------------------------------------------------
    // 1. Direct JsonCursor & primitive/collection SturyDecode / SturyEncode tests
    // ---------------------------------------------------------------------------

    #[test]
    fn cursor_pull_api_and_bom_and_skip() {
        let mut input = vec![0xEF, 0xBB, 0xBF];
        input.extend_from_slice(
        br#" { "n": null, "b": true, "i": -42, "u": 18446744073709551615, "f": 3.25, "s": "plain", "e": "a\nb\u0041\uD83D\uDE00", "skip": {"nested": [1, true, "ok"]}, "arr": [10, 20], "bytes": [1, 2, 255] } "#,
    );
        let mut cur = JsonCursor::new(&input);
        assert_eq!(cur.peek_kind().unwrap(), JsonKind::Object);
        cur.begin_object().unwrap();
        let mut first = true;
        let mut got_arr = Vec::new();
        let mut got_bytes = Vec::new();
        while let Some(k) = cur.next_key(&mut first).unwrap() {
            match k.as_ref() {
                "n" => cur.next_null().unwrap(),
                "b" => assert!(cur.next_bool().unwrap()),
                "i" => assert_eq!(cur.next_i64().unwrap(), -42),
                "u" => assert_eq!(cur.next_u64().unwrap(), u64::MAX),
                "f" => assert_eq!(cur.next_f64().unwrap(), 3.25),
                "s" => {
                    let s = cur.next_str().unwrap();
                    assert!(matches!(s, Cow::Borrowed("plain")));
                }
                "e" => {
                    let s = cur.next_str().unwrap();
                    assert!(matches!(s, Cow::Owned(_)));
                    assert_eq!(s.as_ref(), "a\nbA😀");
                }
                "skip" => cur.skip_value().unwrap(),
                "arr" => {
                    cur.begin_array().unwrap();
                    let mut af = true;
                    while cur.has_next(&mut af).unwrap() {
                        got_arr.push(cur.next_i64().unwrap());
                    }
                    cur.end_array().unwrap();
                }
                "bytes" => got_bytes = cur.next_bytes().unwrap(),
                other => panic!("unexpected key {other}"),
            }
        }
        cur.end_object().unwrap();
        cur.finish().unwrap();
        assert_eq!(got_arr, vec![10, 20]);
        assert_eq!(got_bytes, vec![1, 2, 255]);
    }

    #[test]
    fn primitives_collections_arrays_and_tuples_round_trip() {
        #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
        struct AllPrims {
            b: bool,
            i8v: i8,
            i16v: i16,
            i32v: i32,
            i64v: i64,
            i128v: i128,
            isv: isize,
            u8v: u8,
            u16v: u16,
            u32v: u32,
            u64v: u64,
            u128v: u128,
            usv: usize,
            f32v: f32,
            f64v: f64,
            ch: char,
            unit: (),
            pair: (i32, String),
            triple: (bool, u16, char),
            arr: [i32; 4],
            vec: Vec<String>,
            boxed: Box<i64>,
            map: BTreeMap<String, u32>,
        }

        let mut map = BTreeMap::new();
        map.insert("alpha".to_owned(), 1);
        map.insert("beta".to_owned(), 2);

        let orig = AllPrims {
            b: true,
            i8v: i8::MIN,
            i16v: i16::MIN,
            i32v: i32::MIN,
            i64v: i64::MIN,
            i128v: i128::MIN,
            isv: -12345,
            u8v: u8::MAX,
            u16v: u16::MAX,
            u32v: u32::MAX,
            u64v: u64::MAX,
            u128v: u128::MAX,
            usv: 67890,
            f32v: 1.5,
            f64v: -123.456789,
            ch: '🦀',
            unit: (),
            pair: (7, "seven".to_owned()),
            triple: (false, 99, 'Z'),
            arr: [1, -2, 3, -4],
            vec: vec!["one".to_owned(), "two\"three".to_owned()],
            boxed: Box::new(999_999_999_999),
            map,
        };

        let bytes = to_json_vec(&orig);
        let back: AllPrims = from_json_slice(&bytes).expect("round-trip AllPrims");
        assert_eq!(back, orig);

        // Overflow and non-integer rejections.
        assert_eq!(
            from_json_slice::<u8>(b"256").unwrap_err().kind,
            ParseErrorKind::InvalidNumber
        );
        assert_eq!(
            from_json_slice::<u64>(b"-1").unwrap_err().kind,
            ParseErrorKind::InvalidNumber
        );
        assert_eq!(
            from_json_slice::<i64>(b"1.5").unwrap_err().kind,
            ParseErrorKind::InvalidNumber
        );
        assert_eq!(
            from_json_slice::<f64>(b"1e500").unwrap_err().kind,
            ParseErrorKind::InvalidNumber
        );
        assert_eq!(to_json_vec(&f64::NAN), b"null");
        assert_eq!(to_json_vec(&f32::INFINITY), b"null");
    }

    // ---------------------------------------------------------------------------
    // 2. Named, Tuple, Newtype, Unit Structs & Generics & Zero-Copy Borrowing
    // ---------------------------------------------------------------------------

    #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
    struct UnitStruct;

    #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
    struct NewtypeStruct(u64);

    #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
    struct TupleStruct(i32, String, bool);

    #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
    struct GenericEnvelope<'a, T, const N: usize>
    where
        T: PartialEq,
    {
        #[stury(borrow)]
        label: &'a str,
        #[stury(borrow = "'a")]
        note: Cow<'a, str>,
        payload: T,
        fixed: [i32; N],
        r#type: String,
    }

    #[test]
    fn struct_shapes_generics_and_zero_copy_borrowing() {
        assert_eq!(to_json_vec(&UnitStruct), b"null");
        assert_eq!(from_json_slice::<UnitStruct>(b"null").unwrap(), UnitStruct);

        assert_eq!(to_json_vec(&NewtypeStruct(42)), b"42");
        assert_eq!(
            from_json_slice::<NewtypeStruct>(b"42").unwrap(),
            NewtypeStruct(42)
        );

        let ts = TupleStruct(-3, "hi".to_owned(), true);
        assert_eq!(to_json_vec(&ts), br#"[-3,"hi",true]"#);
        assert_eq!(
            from_json_slice::<TupleStruct>(br#"[-3,"hi",true]"#).unwrap(),
            ts
        );
        assert!(from_json_slice::<TupleStruct>(br#"[-3,"hi"]"#).is_err());
        assert!(from_json_slice::<TupleStruct>(br#"[-3,"hi",true,0]"#).is_err());

        let raw = br#"{"label":"zero-copy","note":"also-borrowed","payload":[1,2,3],"fixed":[9,8],"type":"event"}"#;
        let env: GenericEnvelope<'_, Vec<i32>, 2> = from_json_slice(raw).unwrap();
        assert_eq!(env.label, "zero-copy");
        assert!(matches!(env.note, Cow::Borrowed("also-borrowed")));
        assert!(raw.as_ptr_range().contains(&env.label.as_ptr()));
        if let Cow::Borrowed(n) = env.note {
            assert!(raw.as_ptr_range().contains(&n.as_ptr()));
        }
        assert_eq!(env.payload, vec![1, 2, 3]);
        assert_eq!(env.fixed, [9, 8]);
        assert_eq!(env.r#type, "event");
        assert_eq!(to_json_vec(&env), raw);

        // Escaped string allocates into Cow::Owned while `&'a str` rejects escapes cleanly.
        let escaped =
            br#"{"label":"plain","note":"line1\nline2","payload":[],"fixed":[0,0],"type":"x"}"#;
        let env2: GenericEnvelope<'_, Vec<i32>, 2> = from_json_slice(escaped).unwrap();
        assert!(matches!(env2.note, Cow::Owned(ref s) if s == "line1\nline2"));

        let bad_borrow =
            br#"{"label":"has\nescape","note":"ok","payload":[],"fixed":[0,0],"type":"x"}"#;
        assert_eq!(
            from_json_slice::<GenericEnvelope<'_, Vec<i32>, 2>>(bad_borrow)
                .unwrap_err()
                .kind,
            ParseErrorKind::InvalidEscape
        );
    }

    #[test]
    fn multi_lifetime_borrowing() {
        #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
        struct MultiLt<'a, 'b> {
            first: &'a str,
            second: Cow<'b, str>,
        }

        let raw = br#"{"first":"aaa","second":"bbb"}"#;
        let val: MultiLt<'_, '_> = from_json_slice(raw).unwrap();
        assert_eq!(val.first, "aaa");
        assert!(matches!(val.second, Cow::Borrowed("bbb")));
    }

    // ---------------------------------------------------------------------------
    // 3. All #[stury(...)] attributes: rename, rename_all, default, skip,
    //    skip_serializing_if, deny_unknown_fields, flatten
    // ---------------------------------------------------------------------------

    mod defaults_helper {
        pub fn default_port() -> u16 {
            8080
        }
        pub fn is_zero(v: &u32) -> bool {
            *v == 0
        }
    }

    #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
    #[stury(rename_all = "camelCase", deny_unknown_fields)]
    struct Config {
        #[stury(rename = "host_name")]
        host: String,
        #[stury(default = "defaults_helper::default_port")]
        server_port: u16,
        #[stury(default)]
        enable_tls: bool,
        #[stury(skip_serializing_if = "Option::is_none")]
        api_token: Option<String>,
        #[stury(default, skip_serializing_if = "defaults_helper::is_zero")]
        retry_count: u32,
        #[stury(skip)]
        runtime_tag: u8,
    }

    #[test]
    fn attributes_rename_default_skip_and_deny_unknown() {
        let cfg: Config = from_json_slice(br#"{"host_name":"localhost"}"#).unwrap();
        assert_eq!(
            cfg,
            Config {
                host: "localhost".to_owned(),
                server_port: 8080,
                enable_tls: false,
                api_token: None,
                retry_count: 0,
                runtime_tag: 0,
            }
        );
        // `api_token` (None), `retry_count` (0), and `runtime_tag` (skip) are all omitted.
        assert_eq!(
            String::from_utf8(to_json_vec(&cfg)).unwrap(),
            r#"{"host_name":"localhost","serverPort":8080,"enableTls":false}"#
        );

        let full = Config {
            host: "db.internal".to_owned(),
            server_port: 5432,
            enable_tls: true,
            api_token: Some("secret".to_owned()),
            retry_count: 3,
            runtime_tag: 77,
        };
        let encoded = to_json_vec(&full);
        assert_eq!(
            String::from_utf8(encoded.clone()).unwrap(),
            r#"{"host_name":"db.internal","serverPort":5432,"enableTls":true,"apiToken":"secret","retryCount":3}"#
        );
        let decoded: Config = from_json_slice(&encoded).unwrap();
        assert_eq!(decoded.runtime_tag, 0);
        assert_eq!(decoded.api_token.as_deref(), Some("secret"));
        assert_eq!(decoded.retry_count, 3);

        // Unknown field rejected because of `deny_unknown_fields`.
        assert!(from_json_slice::<Config>(br#"{"host_name":"x","extra":1}"#).is_err());
        // Skipped field name sent on wire is also treated as unknown.
        assert!(from_json_slice::<Config>(br#"{"host_name":"x","runtimeTag":1}"#).is_err());
    }

    #[test]
    fn all_rename_all_rules_and_container_default() {
        #[derive(Debug, Default, PartialEq, SturyDecode, SturyEncode)]
        #[stury(rename_all = "kebab-case", default)]
        struct Kebab {
            max_items: u32,
            user_id: String,
        }
        let k: Kebab = from_json_slice(br#"{"max-items":5}"#).unwrap();
        assert_eq!(
            k,
            Kebab {
                max_items: 5,
                user_id: String::new()
            }
        );
        assert_eq!(
            String::from_utf8(to_json_vec(&k)).unwrap(),
            r#"{"max-items":5,"user-id":""}"#
        );

        #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
        #[stury(rename_all = "PascalCase")]
        struct Pascal {
            first_name: String,
        }
        assert_eq!(
            String::from_utf8(to_json_vec(&Pascal {
                first_name: "Ada".into()
            }))
            .unwrap(),
            r#"{"FirstName":"Ada"}"#
        );

        #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
        #[stury(rename_all = "SCREAMING_SNAKE_CASE")]
        struct Screaming {
            http_status: u16,
        }
        assert_eq!(
            String::from_utf8(to_json_vec(&Screaming { http_status: 200 })).unwrap(),
            r#"{"HTTP_STATUS":200}"#
        );

        #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
        #[stury(rename_all = "snake_case")]
        enum SnakeEnum {
            NotFound,
            HTTPServerError,
        }
        assert_eq!(to_json_vec(&SnakeEnum::NotFound), br#""not_found""#);
        assert_eq!(
            to_json_vec(&SnakeEnum::HTTPServerError),
            br#""http_server_error""#
        );
        assert_eq!(
            from_json_slice::<SnakeEnum>(br#""http_server_error""#).unwrap(),
            SnakeEnum::HTTPServerError
        );
    }

    #[test]
    fn flatten_nested_structs_zero_copy_and_extra_map() {
        #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
        struct Meta<'a> {
            author: &'a str,
            version: u32,
        }

        #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
        struct Doc<'a> {
            id: u64,
            #[stury(flatten)]
            meta: Meta<'a>,
            #[stury(flatten)]
            extra: BTreeMap<String, i64>,
        }

        // Interleaved keys in arbitrary order!
        let raw = br#"{"author":"filip","x":10,"id":7,"y":20,"version":2}"#;
        let doc: Doc<'_> = from_json_slice(raw).unwrap();
        assert_eq!(doc.id, 7);
        assert_eq!(doc.meta.author, "filip");
        assert!(raw.as_ptr_range().contains(&doc.meta.author.as_ptr()));
        assert_eq!(doc.meta.version, 2);
        assert_eq!(doc.extra.get("x"), Some(&10));
        assert_eq!(doc.extra.get("y"), Some(&20));
        assert_eq!(doc.extra.len(), 2);

        let re = to_json_vec(&doc);
        let back: Doc<'_> = from_json_slice(&re).unwrap();
        assert_eq!(back, doc);

        // Flatten + deny_unknown_fields.
        #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
        #[stury(deny_unknown_fields)]
        struct StrictFlat<'a> {
            id: u64,
            #[stury(flatten)]
            meta: Meta<'a>,
        }
        assert!(from_json_slice::<StrictFlat<'_>>(br#"{"id":1,"author":"a","version":1}"#).is_ok());
        assert!(
            from_json_slice::<StrictFlat<'_>>(br#"{"id":1,"author":"a","version":1,"bogus":true}"#)
                .is_err()
        );
    }

    // ---------------------------------------------------------------------------
    // 4. All 4 Enum Tagging Modes (External, Internal, Adjacent, Untagged)
    // ---------------------------------------------------------------------------

    #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
    #[stury(rename_all = "camelCase")]
    enum ExternalMsg {
        Ping,
        Echo(String),
        Coords(i32, i32),
        #[stury(rename_all = "kebab-case")]
        MoveTo {
            dest_x: i32,
            dest_y: i32,
        },
    }

    #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
    struct Payload {
        x: i32,
        y: i32,
    }

    #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
    #[stury(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
    enum InternalEvent {
        Heartbeat,
        Point(Payload),
        Click { button: u8, double_click: bool },
    }

    #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
    #[stury(tag = "t", content = "c")]
    enum AdjacentEvent {
        Empty,
        Num(i64),
        Pair(u8, u8),
        Named { key: String, val: i32 },
    }

    #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
    #[stury(untagged)]
    enum UntaggedVal {
        Null,
        Int(i64),
        Text(String),
        Pair(i32, i32),
        Obj { name: String },
    }

    #[test]
    fn enum_all_four_tagging_modes() {
        // Externally tagged
        for (v, want) in [
            (ExternalMsg::Ping, r#""ping""#),
            (ExternalMsg::Echo("hi".into()), r#"{"echo":"hi"}"#),
            (ExternalMsg::Coords(3, 4), r#"{"coords":[3,4]}"#),
            (
                ExternalMsg::MoveTo {
                    dest_x: 1,
                    dest_y: 2,
                },
                r#"{"moveTo":{"dest-x":1,"dest-y":2}}"#,
            ),
        ] {
            let encoded = to_json_vec(&v);
            assert_eq!(String::from_utf8(encoded.clone()).unwrap(), want);
            assert_eq!(from_json_slice::<ExternalMsg>(&encoded).unwrap(), v);
        }

        // Internally tagged (including when `"type"` is NOT the first key!)
        for (v, want) in [
            (InternalEvent::Heartbeat, r#"{"type":"heartbeat"}"#),
            (
                InternalEvent::Point(Payload { x: 10, y: 20 }),
                r#"{"type":"point","x":10,"y":20}"#,
            ),
            (
                InternalEvent::Click {
                    button: 1,
                    double_click: true,
                },
                r#"{"type":"click","button":1,"double_click":true}"#,
            ),
        ] {
            let encoded = to_json_vec(&v);
            assert_eq!(String::from_utf8(encoded.clone()).unwrap(), want);
            assert_eq!(from_json_slice::<InternalEvent>(&encoded).unwrap(), v);
        }
        // Tag key appearing LAST in JSON object!
        assert_eq!(
            from_json_slice::<InternalEvent>(
                br#"{"double_click":false,"button":2,"type":"click"}"#
            )
            .unwrap(),
            InternalEvent::Click {
                button: 2,
                double_click: false
            }
        );
        assert_eq!(
            from_json_slice::<InternalEvent>(br#"{"y":9,"x":8,"type":"point"}"#).unwrap(),
            InternalEvent::Point(Payload { x: 8, y: 9 })
        );
        // `deny_unknown_fields` on internally tagged enum rejects extra fields.
        assert!(from_json_slice::<InternalEvent>(br#"{"type":"heartbeat","extra":1}"#).is_err());
        assert!(
            from_json_slice::<InternalEvent>(br#"{"type":"point","x":1,"y":2,"extra":3}"#).is_err()
        );

        // Adjacently tagged (including `"c"` BEFORE `"t"`!)
        for (v, want) in [
            (AdjacentEvent::Empty, r#"{"t":"Empty"}"#),
            (AdjacentEvent::Num(-7), r#"{"t":"Num","c":-7}"#),
            (AdjacentEvent::Pair(4, 5), r#"{"t":"Pair","c":[4,5]}"#),
            (
                AdjacentEvent::Named {
                    key: "k".into(),
                    val: 9,
                },
                r#"{"t":"Named","c":{"key":"k","val":9}}"#,
            ),
        ] {
            let encoded = to_json_vec(&v);
            assert_eq!(String::from_utf8(encoded.clone()).unwrap(), want);
            assert_eq!(from_json_slice::<AdjacentEvent>(&encoded).unwrap(), v);
        }
        assert_eq!(
            from_json_slice::<AdjacentEvent>(br#"{"c":[7,8],"t":"Pair"}"#).unwrap(),
            AdjacentEvent::Pair(7, 8)
        );

        // Untagged
        for (v, want) in [
            (UntaggedVal::Null, "null"),
            (UntaggedVal::Int(42), "42"),
            (UntaggedVal::Text("abc".into()), r#""abc""#),
            (UntaggedVal::Pair(1, 2), "[1,2]"),
            (UntaggedVal::Obj { name: "x".into() }, r#"{"name":"x"}"#),
        ] {
            let encoded = to_json_vec(&v);
            assert_eq!(String::from_utf8(encoded.clone()).unwrap(), want);
            assert_eq!(from_json_slice::<UntaggedVal>(&encoded).unwrap(), v);
        }
    }

    // ---------------------------------------------------------------------------
    // 5. Strict RFC 8259 validation on skipped fields, duplicates, missing fields
    // ---------------------------------------------------------------------------

    #[test]
    fn strict_rfc8259_on_skipped_fields_duplicates_missing_and_limits() {
        #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
        struct Small {
            a: i64,
            opt: Option<String>,
        }

        // Duplicate keys: last wins (including escaped key matching raw key).
        let d: Small = from_json_slice(br#"{"a":1,"\u0061":99}"#).unwrap();
        assert_eq!(d, Small { a: 99, opt: None });

        // Missing required field fails; missing Option defaults to None.
        assert!(from_json_slice::<Small>(br#"{"opt":"hi"}"#).is_err());

        // Empty and trailing bytes rejected.
        assert_eq!(
            from_json_slice::<Small>(b"   \n\t ").unwrap_err().kind,
            ParseErrorKind::Empty
        );
        assert_eq!(
            from_json_slice::<Small>(br#"{"a":1} trailing"#)
                .unwrap_err()
                .kind,
            ParseErrorKind::TrailingBytes
        );

        // Every skipped unknown field MUST undergo strict RFC 8259 validation!
        let bad_skipped_cases: &[&[u8]] = &[
            br#"{"skip":"\q","a":1}"#,
            br#"{"skip":"\uD800","a":1}"#,
            b"{\"skip\":\"bad\x01ctrl\",\"a\":1}",
            b"{\"skip\":\"bad\xFFutf8\",\"a\":1}",
            br#"{"skip":01,"a":1}"#,
            br#"{"skip":[1,],"a":1}"#,
            br#"{"skip":{"x":1,},"a":1}"#,
            br#"{"skip":tru,"a":1}"#,
            br#"{"skip":[1,{"k":123abc}],"a":1}"#,
            br#"{"a":1,"skip":1e}"#,
        ];
        for &bad in bad_skipped_cases {
            assert!(
                from_json_slice::<Small>(bad).is_err(),
                "expected strict RFC 8259 failure on skipped unknown field in {bad:?}"
            );
        }

        // Nesting depth enforced for both decoded and skipped subtrees.
        let deep = br#"{"a":1,"skip":[[[[[1]]]]]}"#;
        let opts = ParseOptions {
            max_depth: 3,
            ..ParseOptions::default()
        };
        assert_eq!(
            from_json_slice_with_options::<Small>(deep, opts)
                .unwrap_err()
                .kind,
            ParseErrorKind::DepthExceeded
        );
    }

    #[test]
    fn p0_deep_json_no_stack_overflow_and_ascii_7f_and_array_no_oom() {
        // P0-2: 10,000-deep nested JSON must fail cleanly with DepthExceeded (no stack overflow).
        let mut deep = vec![b'['; 10_000];
        deep.push(b'1');
        deep.extend(std::iter::repeat_n(b']', 10_000));
        #[allow(dead_code)]
        #[derive(Debug, SturyDecode)]
        struct Nest(Vec<Nest>);
        assert_eq!(
            from_json_slice::<Nest>(&deep).unwrap_err().kind,
            ParseErrorKind::DepthExceeded
        );

        // P0-3: legal ASCII 0x7F in unescaped string borrows zero-copy.
        let src = b"\"hello\x7fworld\"";
        let s: &str = from_json_slice(src).unwrap();
        assert_eq!(s, "hello\x7fworld");
        assert!(src.as_ptr_range().contains(&s.as_ptr()));

        // P1-6: [T; N] on empty `[]` does NOT eagerly allocate heap Vec capacity.
        assert!(from_json_slice::<[String; 1024]>(b"[]").is_err());

        // P1-7: allow_trailing checks RFC 8259 value-follow byte.
        let trail = ParseOptions {
            allow_trailing: true,
            ..ParseOptions::default()
        };
        assert_eq!(
            from_json_slice_with_options::<i64>(b"123abc", trail)
                .unwrap_err()
                .kind,
            ParseErrorKind::InvalidNumber
        );
        assert!(from_json_slice_with_options::<bool>(b"truefalse", trail).is_err());
        assert!(from_json_slice_with_options::<()>(b"nullx", trail).is_err());
        assert!(from_json_slice_with_options::<i64>(b"1\x1e2", trail).is_err());
        assert_eq!(
            from_json_slice_with_options::<i64>(b"123 {}", trail).unwrap(),
            123
        );
        assert_eq!(
            from_json_slice_with_options::<&str>(br#""hi"123"#, trail).unwrap(),
            "hi"
        );
    }

    #[test]
    fn p1_macro_edge_cases_discriminants_where_empty_enum_borrows_and_lazy_default() {
        // Discriminants with `<<` and `<` must NOT swallow subsequent variants.
        #[repr(u32)]
        #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
        enum Flags {
            A = 1 << 0,
            B = 1 << 1,
            C = (1 < 2) as u32 + 3,
        }
        for v in [Flags::A, Flags::B, Flags::C] {
            let j = to_json_vec(&v);
            assert_eq!(from_json_slice::<Flags>(&j).unwrap(), v);
        }

        // `where` clause containing const-generic `{ 1 + 2 }` braces.
        struct ConstTag<const M: usize>;
        #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
        struct WhereConst<const N: usize>
        where
            ConstTag<{ 1 + 2 }>: Sized,
        {
            x: [u8; N],
        }
        let wc = WhereConst { x: [1, 2] };
        assert_eq!(
            from_json_slice::<WhereConst<2>>(&to_json_vec(&wc)).unwrap(),
            wc
        );

        // Empty enum `enum Never {}` compiles for both SturyDecode and SturyEncode.
        #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
        enum Never {}
        assert!(from_json_slice::<Never>(br#""anything""#).is_err());
        fn _accept_never(n: &Never) -> Vec<u8> {
            to_json_vec(n)
        }

        // Selective lifetime borrowing: non-borrowed `'a` (PhantomData) allows `NonBor<'static>` from local buf.
        #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
        struct NonBor<'a> {
            id: u64,
            _m: PhantomData<&'a ()>,
        }
        fn decode_static_from_local() -> NonBor<'static> {
            let local = br#"{"id":42}"#.to_vec();
            from_json_slice(&local).unwrap()
        }
        assert_eq!(
            decode_static_from_local(),
            NonBor {
                id: 42,
                _m: PhantomData
            }
        );

        // Newtype with skipped field supports flatten.
        #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
        struct SkippedNewtype(#[stury(skip)] u8, Payload);
        #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
        struct FlatWrap {
            id: u32,
            #[stury(flatten)]
            p: SkippedNewtype,
        }
        let fw: FlatWrap = from_json_slice(br#"{"id":1,"x":2,"y":3}"#).unwrap();
        assert_eq!(
            fw,
            FlatWrap {
                id: 1,
                p: SkippedNewtype(0, Payload { x: 2, y: 3 })
            }
        );
        assert_eq!(from_json_slice::<FlatWrap>(&to_json_vec(&fw)).unwrap(), fw);

        // Flattened enums across tagging modes.
        #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
        struct FlatInternal {
            id: u32,
            #[stury(flatten)]
            ev: InternalEvent,
        }
        let fi: FlatInternal =
            from_json_slice(br#"{"id":5,"type":"click","button":1,"double_click":true}"#).unwrap();
        assert_eq!(
            fi,
            FlatInternal {
                id: 5,
                ev: InternalEvent::Click {
                    button: 1,
                    double_click: true
                }
            }
        );
        assert_eq!(
            from_json_slice::<FlatInternal>(&to_json_vec(&fi)).unwrap(),
            fi
        );

        // Lazy `Self::default()` in `#[stury(default)]` structs.
        static DEF_CALLS: AtomicUsize = AtomicUsize::new(0);
        #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
        #[stury(default)]
        struct LazyDef {
            a: u32,
            b: u32,
        }
        impl Default for LazyDef {
            fn default() -> Self {
                DEF_CALLS.fetch_add(1, Ordering::Relaxed);
                Self { a: 10, b: 20 }
            }
        }
        DEF_CALLS.store(0, Ordering::Relaxed);
        let full: LazyDef = from_json_slice(br#"{"a":1,"b":2}"#).unwrap();
        assert_eq!(full, LazyDef { a: 1, b: 2 });
        assert_eq!(DEF_CALLS.load(Ordering::Relaxed), 0);
        let part: LazyDef = from_json_slice(br#"{"a":1}"#).unwrap();
        assert_eq!(part, LazyDef { a: 1, b: 20 });
        assert_eq!(DEF_CALLS.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn p1_option_flatten_rollback_and_large_flat_object() {
        #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
        struct OptInner {
            x: i32,
            y: i32,
        }
        #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
        struct WithOpt {
            id: u32,
            #[stury(flatten)]
            inner: Option<OptInner>,
            #[stury(flatten)]
            extra: BTreeMap<String, i64>,
        }

        // Present inner
        let w1: WithOpt = from_json_slice(br#"{"id":1,"x":2,"y":3,"z":9}"#).unwrap();
        assert_eq!(w1.inner, Some(OptInner { x: 2, y: 3 }));
        assert_eq!(w1.extra.get("z"), Some(&9));
        // Absent inner leaves extra intact
        let w2: WithOpt = from_json_slice(br#"{"id":1,"z":9}"#).unwrap();
        assert_eq!(w2.inner, None);
        assert_eq!(w2.extra.get("z"), Some(&9));
        // Partial inner (x present, y missing) MUST error (not silently swallowed!)
        assert!(from_json_slice::<WithOpt>(br#"{"id":1,"x":2,"z":9}"#).is_err());
        // Malformed inner field type (x is string) MUST error (not swallowed!)
        assert!(from_json_slice::<WithOpt>(br#"{"id":1,"x":"bad","y":3}"#).is_err());

        // All-optional inner with only unrelated keys returns None
        #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
        struct AllOpt {
            opt_a: Option<i32>,
        }
        #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
        struct WrapAllOpt {
            #[stury(flatten)]
            inner: Option<AllOpt>,
            #[stury(flatten)]
            extra: BTreeMap<String, i64>,
        }
        let w3: WrapAllOpt = from_json_slice(br#"{"other":7}"#).unwrap();
        assert_eq!(w3.inner, None);
        assert_eq!(w3.extra.get("other"), Some(&7));

        // Large >16-field FlatObject (exercises sorted `by_key` index + duplicate last-wins)
        #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
        struct BigFlat {
            a: i32,
            #[stury(flatten)]
            rest: BTreeMap<String, i32>,
        }
        let mut j = String::from(r#"{"a":1,"#);
        for i in 0..24 {
            j.push_str(&format!(r#""k{i:02}":{i},"#));
        }
        j.push_str(r#""a":99}"#);
        let bf: BigFlat = from_json_slice(j.as_bytes()).unwrap();
        assert_eq!(bf.a, 99);
        assert_eq!(bf.rest.len(), 24);
        assert_eq!(bf.rest.get("k23"), Some(&23));
    }

    #[test]
    #[should_panic(expected = "cannot flatten non-object JSON value")]
    fn p1_flatten_non_object_encode_panics() {
        #[derive(SturyEncode)]
        struct BadFlat {
            #[stury(flatten)]
            not_obj: i32,
        }
        let _ = to_json_vec(&BadFlat { not_obj: 42 });
    }

    // Hygiene test: `#![no_implicit_prelude]` + shadowed `Result` + colliding inherent methods & helpers.
    mod hygiene_no_prelude {
        #![no_implicit_prelude]

        extern crate std;
        #[allow(dead_code)]
        type Result<T> = ::core::result::Result<T, ()>;

        fn e(v: &u32) -> bool {
            *v == 0
        }
        fn cur() -> u32 {
            7
        }

        #[derive(
            ::core::fmt::Debug, ::core::cmp::PartialEq, ::stury::SturyDecode, ::stury::SturyEncode,
        )]
        struct Shadowed {
            #[stury(default = "cur", skip_serializing_if = "e")]
            val: u32,
        }
        impl Shadowed {
            #[allow(dead_code)]
            fn encode_json_fields(&self) {}
            #[allow(dead_code)]
            fn decode_json_flat() {}
        }

        #[test]
        fn no_implicit_prelude_and_shadowed_result_hygiene() {
            let s: Shadowed = ::stury::from_json_slice(b"{}").unwrap();
            ::core::assert_eq!(s, Shadowed { val: 7 });
            let enc = ::stury::to_json_vec(&Shadowed { val: 0 });
            ::core::assert_eq!(enc.as_slice(), b"{}");
        }
    }

    #[test]
    fn inline_f64_bit_exact_parity_and_rejections() {
        let cases = [
            "0",
            "-0",
            "0.0",
            "-0.0",
            "0.00000000000000000000",
            "-0.0e99999",
            "0.0e-99999",
            "1",
            "-1",
            "0.5",
            "0.25",
            "0.125",
            "-65.625",
            "-65.613616999999977",
            "43.420273000000009",
            "-65.619720000000029",
            "43.418052999999986",
            "-65.636123999999882",
            "0.0000001234567890123456789",
            "1234567890123456789",
            "9007199254740992",
            "9007199254740993",
            "9007199254740992.5",
            "9007199254740993.5",
            "1.0000000000000001",
            "1.00000000000000011102230246251565404236316680908203125",
            "1.7976931348623157e308",
            "-1.7976931348623157e308",
            "2.2250738585072014e-308",
            "2.225073858507201e-308",
            "5e-324",
            "-5e-324",
            "1e-400",
            "-1e-400",
            "1.2345678901234567890123456789e10",
            "99999999999999999999999999999.0",
        ];
        for s in cases {
            let expected: f64 = s.parse().unwrap();
            let got: f64 = from_json_slice(s.as_bytes()).expect(s);
            assert_eq!(got.to_bits(), expected.to_bits(), "mismatch on {s}");
        }
        // Exhaustive Eisel-Lemire exponent sweep (-326..=308) with 17-digit mantissas.
        for q in -326i32..=308 {
            for prefix in [
                "1.2345678901234567",
                "-9.8765432109876543",
                "3.1415926535897932",
            ] {
                let s = format!("{prefix}e{q}");
                let expected: f64 = s.parse().unwrap();
                if expected.is_finite() {
                    let got: f64 = from_json_slice(s.as_bytes()).expect(&s);
                    assert_eq!(got.to_bits(), expected.to_bits(), "exp sweep mismatch {s}");
                } else {
                    assert!(
                        from_json_slice::<f64>(s.as_bytes()).is_err(),
                        "expected inf reject {s}"
                    );
                }
            }
        }
        // Rejections: overflow to infinity and invalid RFC 8259 syntax.
        for bad in [
            "1.7976931348623159e308",
            "-1.7976931348623159e308",
            "1e309",
            "-1e500",
            "01",
            "-01",
            "1.",
            ".5",
            "1e",
            "1e+",
            "1e-",
            "-",
            "+1",
            "1.2.3",
            "1.5a",
            "NaN",
            "Infinity",
        ] {
            assert!(
                from_json_slice::<f64>(bad.as_bytes()).is_err(),
                "expected error for {bad}"
            );
        }
    }

    #[test]
    fn speculative_keys_preencoded_escapes_and_tight_arrays() {
        fn is_zero(v: &u32) -> bool {
            *v == 0
        }
        #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
        struct EscapedKeys {
            #[stury(rename = "a\"b\\c\n\t\x01", skip_serializing_if = "is_zero", default)]
            first_cond: u32,
            #[stury(rename = "café🦀")]
            second: Option<i64>,
            third: [f64; 2],
        }
        #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
        #[stury(deny_unknown_fields)]
        struct StrictOrder {
            a: i32,
            b: Option<i32>,
            c: bool,
        }
        #[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
        #[stury(tag = "t\"k", content = "c\\v")]
        enum EscEnum {
            #[stury(rename = "u\n1")]
            U,
            #[stury(rename = "v\"2")]
            V {
                #[stury(rename = "x\ty")]
                x: i32,
            },
        }

        // Pre-encoded escaped keys: conditional first field omitted vs present.
        let v0 = EscapedKeys {
            first_cond: 0,
            second: Some(-42),
            third: [-65.613_616_999_999_98, 43.420_273_000_000_01],
        };
        let b0 = to_json_vec(&v0);
        assert_eq!(from_json_slice::<EscapedKeys>(&b0).unwrap(), v0);

        let v1 = EscapedKeys {
            first_cond: 9,
            ..v0
        };
        let b1 = to_json_vec(&v1);
        assert_eq!(from_json_slice::<EscapedKeys>(&b1).unwrap(), v1);

        // Pre-encoded escaped enum tags.
        for ev in [EscEnum::U, EscEnum::V { x: 77 }] {
            let eb = to_json_vec(&ev);
            assert_eq!(from_json_slice::<EscEnum>(&eb).unwrap(), ev);
        }

        // Speculative in-order key matching across compact, pretty, omitted middle, reversed,
        // duplicate last-wins, escaped keys, and space before colon.
        let want = StrictOrder {
            a: 1,
            b: Some(2),
            c: true,
        };
        for ok in [
            r#"{"a":1,"b":2,"c":true}"#,
            "{\n  \"a\": 1,\r\n\t\"b\": 2,\n  \"c\": true\n}",
            r#"{"a" : 1 , "b" : 2 , "c" : true}"#,
            r#"{"c":true,"b":2,"a":1}"#,
            r#"{"a":99,"b":2,"c":true,"a":1}"#,
            r#"{"\u0061":1,"b":2,"c":true}"#,
        ] {
            assert_eq!(
                from_json_slice::<StrictOrder>(ok.as_bytes()).unwrap(),
                want,
                "{ok}"
            );
        }
        assert_eq!(
            from_json_slice::<StrictOrder>(br#"{"a":1,"c":false}"#).unwrap(),
            StrictOrder {
                a: 1,
                b: None,
                c: false
            }
        );
        // Rejections: trailing comma, unknown field under deny_unknown_fields, bad array lengths.
        for bad in [
            r#"{"a":1,"c":true,}"#,
            r#"{"a":1,"extra":0,"c":true}"#,
            r#"{"a":1,"c":true"#,
        ] {
            assert!(
                from_json_slice::<StrictOrder>(bad.as_bytes()).is_err(),
                "{bad}"
            );
        }
        // Tight Vec / [f64; 2] loops: empty, compact, pretty, trailing comma & bad lengths.
        assert_eq!(
            from_json_slice::<Vec<[f64; 2]>>(b"[]").unwrap(),
            Vec::<[f64; 2]>::new()
        );
        assert_eq!(
            from_json_slice::<Vec<[f64; 2]>>(b"[[-1.5,2.5], [ 3.0 , 4.25 ]]").unwrap(),
            vec![[-1.5, 2.5], [3.0, 4.25]]
        );
        for bad_arr in ["[1.0,]", "[1.0]", "[1.0,2.0,3.0]", "[]"] {
            assert!(
                from_json_slice::<[f64; 2]>(bad_arr.as_bytes()).is_err(),
                "{bad_arr}"
            );
        }
        assert!(from_json_slice::<Vec<f64>>(b"[1.0,]").is_err());
    }
} // mod derive_tests

// ---------------------------------------------------------------------------
// 6. Opt-In serde Bridge Conformance across JSON, YAML, TOML, CBOR, XML & ScalarValue
// ---------------------------------------------------------------------------

#[cfg(feature = "serde")]
mod serde_tests {
    use std::borrow::Cow;
    use std::collections::BTreeMap;

    use serde::de::{self, MapAccess, Visitor};
    use serde::ser::SerializeStruct;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use stury::serde_bridge;

    #[derive(Debug, PartialEq)]
    struct ServiceRecord {
        name: String,
        port: u16,
        active: bool,
        tags: Vec<String>,
    }

    impl Serialize for ServiceRecord {
        fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
            let mut st = s.serialize_struct("ServiceRecord", 4)?;
            st.serialize_field("name", &self.name)?;
            st.serialize_field("port", &self.port)?;
            st.serialize_field("active", &self.active)?;
            st.serialize_field("tags", &self.tags)?;
            st.end()
        }
    }

    impl<'de> Deserialize<'de> for ServiceRecord {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            struct V;
            impl<'de> Visitor<'de> for V {
                type Value = ServiceRecord;
                fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                    f.write_str("ServiceRecord map")
                }
                fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                    let mut name = None;
                    let mut port = None;
                    let mut active = None;
                    let mut tags = None;
                    while let Some(k) = map.next_key::<Cow<'de, str>>()? {
                        match k.as_ref() {
                            "name" => name = Some(map.next_value()?),
                            "port" => port = Some(map.next_value()?),
                            "active" => active = Some(map.next_value()?),
                            "tags" => tags = Some(map.next_value()?),
                            _ => {
                                let _: de::IgnoredAny = map.next_value()?;
                            }
                        }
                    }
                    Ok(ServiceRecord {
                        name: name.ok_or_else(|| de::Error::missing_field("name"))?,
                        port: port.ok_or_else(|| de::Error::missing_field("port"))?,
                        active: active.ok_or_else(|| de::Error::missing_field("active"))?,
                        tags: tags.ok_or_else(|| de::Error::missing_field("tags"))?,
                    })
                }
            }
            d.deserialize_struct("ServiceRecord", &["name", "port", "active", "tags"], V)
        }
    }

    #[cfg(feature = "fmt-json")]
    #[test]
    fn serde_json_zero_dom_round_trip_borrow_and_strict_skip() {
        let orig = ServiceRecord {
            name: "stury-api".into(),
            port: 8443,
            active: true,
            tags: vec!["fast".into(), "zero-dom".into()],
        };
        let encoded = serde_bridge::to_json_vec(&orig).unwrap();
        assert_eq!(
            String::from_utf8(encoded.clone()).unwrap(),
            r#"{"name":"stury-api","port":8443,"active":true,"tags":["fast","zero-dom"]}"#
        );
        let decoded: ServiceRecord = serde_bridge::from_json_slice(&encoded).unwrap();
        assert_eq!(decoded, orig);

        // Zero-copy `&'de str` borrowing through serde_bridge::from_json_slice.
        let src = br#"{"k":"borrowed-val"}"#;
        let map: BTreeMap<&str, &str> = serde_bridge::from_json_slice(src).unwrap();
        assert_eq!(map.get("k"), Some(&"borrowed-val"));
        assert!(src.as_ptr_range().contains(&map["k"].as_ptr()));

        // Strict RFC 8259 validation on ignored unknown field via `IgnoredAny`.
        let bad = br#"{"name":"x","port":1,"active":true,"tags":[],"junk":"\q"}"#;
        assert!(serde_bridge::from_json_slice::<ServiceRecord>(bad).is_err());
    }

    #[cfg(feature = "fmt-json")]
    #[test]
    fn serde_from_tape_across_json_yaml_toml_cbor() {
        let want = ServiceRecord {
            name: "gateway".into(),
            port: 9000,
            active: true,
            tags: vec!["edge".into(), "v2".into()],
        };

        // 1. JSON TreeTape
        let json_src = br#"{"name":"gateway","port":9000,"active":true,"tags":["edge","v2"]}"#;
        let json_tape = stury::formats::json::build(json_src).unwrap();
        let from_json: ServiceRecord = serde_bridge::from_tape(&json_tape).unwrap();
        assert_eq!(from_json, want);

        // 2. YAML TreeTape
        #[cfg(feature = "fmt-yaml")]
        {
            let yaml_src = b"name: gateway\nport: 9000\nactive: true\ntags:\n  - edge\n  - v2\n";
            let yaml_tape = stury::formats::yaml::cst::parse_yaml_to_tape(yaml_src).unwrap();
            let from_yaml: ServiceRecord = serde_bridge::from_tape(&yaml_tape).unwrap();
            assert_eq!(from_yaml, want);
        }

        // 3. TOML TreeTape
        #[cfg(feature = "fmt-config")]
        {
            let toml_src =
                b"name = \"gateway\"\nport = 9000\nactive = true\ntags = [\"edge\", \"v2\"]\n";
            let toml_tape = stury::formats::toml::parse_toml_tape(toml_src).unwrap();
            let from_toml: ServiceRecord = serde_bridge::from_tape(&toml_tape).unwrap();
            assert_eq!(from_toml, want);
        }

        // 4. CBOR TreeTape
        #[cfg(feature = "fmt-binary")]
        {
            let cbor_bytes = stury::formats::cbor::to_bytes(&json_tape, None, false).unwrap();
            let cbor_doc = stury::formats::cbor::parse(&cbor_bytes).unwrap();
            let from_cbor: ServiceRecord = serde_bridge::from_tape(&cbor_doc.tape).unwrap();
            assert_eq!(from_cbor, want);
        }
    }

    #[cfg(all(feature = "__columnar", feature = "fmt-json"))]
    #[test]
    fn serde_scalar_value_round_trip() {
        use stury::model::columnar::ScalarValue;

        let val = ScalarValue::Struct(vec![
            ("nil".into(), ScalarValue::Null),
            ("flag".into(), ScalarValue::Bool(true)),
            ("neg".into(), ScalarValue::Int64(-42)),
            ("big".into(), ScalarValue::UInt64(u64::MAX)),
            ("pi".into(), ScalarValue::Float64(3.25)),
            ("msg".into(), ScalarValue::Utf8("hello \"world\"".into())),
            (
                "list".into(),
                ScalarValue::List(vec![ScalarValue::Int64(1), ScalarValue::Utf8("two".into())]),
            ),
        ]);

        let json = serde_bridge::to_json_vec(&val).unwrap();
        let back: ScalarValue = serde_bridge::from_json_slice(&json).unwrap();
        assert_eq!(back, val);

        // Also round-trip through TreeTape -> ScalarValue!
        let tape = stury::formats::json::build(&json).unwrap();
        let back_tape: ScalarValue = serde_bridge::from_tape(&tape).unwrap();
        assert_eq!(back_tape, val);

        // Decimal128, Date32, Binary serialization coverage.
        let dec = ScalarValue::Decimal128 {
            value: 12345,
            precision: 10,
            scale: 2,
        };
        assert_eq!(serde_bridge::to_json_vec(&dec).unwrap(), br#""123.45""#);
        let date = ScalarValue::Date32(0);
        assert_eq!(
            serde_bridge::to_json_vec(&date).unwrap(),
            br#""1970-01-01""#
        );
        let bin = ScalarValue::Binary(vec![1, 2, 3]);
        assert_eq!(serde_bridge::to_json_vec(&bin).unwrap(), b"[1,2,3]");
    }

    #[cfg(feature = "fmt-xml")]
    #[test]
    fn serde_from_tape_xml_element_and_attrs() {
        let xml = b"<service id=\"42\"><name>edge &amp; core</name><region>eu</region></service>";
        let (tape, _facts) = stury::formats::xml::parse_xml_to_tape(xml).unwrap();
        let map: BTreeMap<String, String> = serde_bridge::from_tape(&tape).unwrap();
        assert_eq!(map.get("@id").map(String::as_str), Some("42"));
        assert_eq!(map.get("name").map(String::as_str), Some("edge & core"));
        assert_eq!(map.get("region").map(String::as_str), Some("eu"));

        // P1-8: Repeated XML sibling elements grouped into a sequence in document order!
        let xml_rep = b"<root><item>a</item><item>b</item><item>c</item></root>";
        let (rtape, _) = stury::formats::xml::parse_xml_to_tape(xml_rep).unwrap();
        let rep: BTreeMap<String, Vec<String>> = serde_bridge::from_tape(&rtape).unwrap();
        assert_eq!(
            rep.get("item"),
            Some(&vec!["a".into(), "b".into(), "c".into()])
        );
    }

    #[cfg(all(feature = "__columnar", feature = "fmt-json"))]
    #[test]
    fn p0_1_variant_array_and_object_no_infinite_recursion() {
        use stury::model::columnar::{ScalarValue, VariantSubtreeEncoder, variant_enc};

        let mut enc = VariantSubtreeEncoder::new();
        assert!(enc.open_container(true));
        enc.push_key(b"arr");
        assert!(enc.open_container(false));
        enc.push_i64(1);
        enc.push_scalar_with(|b| variant_enc::encode_str(b, b"two"));
        assert!(enc.open_container(true));
        enc.push_key(b"nested");
        enc.push_scalar_with(|b| variant_enc::encode_bool(b, true));
        assert!(!enc.close_container());
        assert!(!enc.close_container());
        assert!(enc.close_container());

        let (mut meta, mut val) = (Vec::new(), Vec::new());
        assert!(enc.finish_into(&mut meta, &mut val));
        let sv = ScalarValue::variant(&meta, &val);
        let json = serde_bridge::to_json_vec(&sv).unwrap();
        assert_eq!(
            String::from_utf8(json).unwrap(),
            r#"{"arr":[1,"two",{"nested":true}]}"#
        );
    }

    #[cfg(feature = "fmt-json")]
    #[test]
    fn p0_2_and_p0_4_serde_bridge_depth_numbers_bytes_enums_and_errors() {
        use std::error::Error as _;
        use stury::formats::json::ParseOptions;
        use stury::model::ParseErrorKind;

        // P0-2: 10,000-deep JSON via serde_bridge::from_json_slice & 10,000-deep TreeTape via from_tape.
        let mut deep = vec![b'['; 10_000];
        deep.push(b'1');
        deep.extend(std::iter::repeat_n(b']', 10_000));
        let err = serde_bridge::from_json_slice::<de::IgnoredAny>(&deep).unwrap_err();
        assert_eq!(err.kind(), Some(ParseErrorKind::DepthExceeded));
        assert!(err.source().is_some());

        let deep_tape = stury::formats::json::build_with_options(
            &deep,
            ParseOptions {
                max_depth: 10_005,
                ..ParseOptions::default()
            },
        )
        .unwrap();
        #[derive(Debug)]
        struct DeepList;
        impl<'de> Deserialize<'de> for DeepList {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                struct V;
                impl<'de> Visitor<'de> for V {
                    type Value = DeepList;
                    fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                        f.write_str("nested")
                    }
                    fn visit_seq<A: de::SeqAccess<'de>>(
                        self,
                        mut seq: A,
                    ) -> Result<DeepList, A::Error> {
                        while seq.next_element::<DeepList>()?.is_some() {}
                        Ok(DeepList)
                    }
                    fn visit_u64<E: de::Error>(self, _: u64) -> Result<DeepList, E> {
                        Ok(DeepList)
                    }
                    fn visit_i64<E: de::Error>(self, _: i64) -> Result<DeepList, E> {
                        Ok(DeepList)
                    }
                }
                d.deserialize_any(V)
            }
        }
        let terr = serde_bridge::from_tape::<DeepList>(&deep_tape).unwrap_err();
        assert_eq!(terr.kind(), Some(ParseErrorKind::DepthExceeded));

        // P0-4: 20-39 digit ints into f64/f32, -0 into f64 (-0.0) & u64 (err), f32 overflow on tape!
        let big = b"100000000000000000000";
        assert_eq!(serde_bridge::from_json_slice::<f64>(big).unwrap(), 1e20_f64);
        assert_eq!(serde_bridge::from_json_slice::<f32>(big).unwrap(), 1e20_f32);
        let big_tape = stury::formats::json::build(big).unwrap();
        assert_eq!(serde_bridge::from_tape::<f64>(&big_tape).unwrap(), 1e20_f64);
        assert_eq!(serde_bridge::from_tape::<f32>(&big_tape).unwrap(), 1e20_f32);

        let nz: f64 = serde_bridge::from_json_slice(b"-0").unwrap();
        assert!(nz == 0.0 && nz.is_sign_negative());
        assert!(serde_bridge::from_json_slice::<u64>(b"-0").is_err());

        let ovf_tape = stury::formats::json::build(b"1e40").unwrap();
        assert!(serde_bridge::from_tape::<f32>(&ovf_tape).is_err());

        // allow_trailing follow-byte validation in serde_bridge
        let trail = ParseOptions {
            allow_trailing: true,
            ..ParseOptions::default()
        };
        assert!(serde_bridge::from_json_slice_with_options::<i64>(b"123abc", trail).is_err());
        assert_eq!(
            serde_bridge::from_json_slice_with_options::<i64>(b"123 {}", trail).unwrap(),
            123
        );

        // OOB tape index caught even by IgnoredAny
        assert!(serde_bridge::from_tape_at::<de::IgnoredAny>(&big_tape, 999_999).is_err());

        // Int and bool map keys round-trip through JSON
        let mut imap = BTreeMap::new();
        imap.insert(-7i32, String::from("neg"));
        imap.insert(42i32, String::from("pos"));
        let ij = serde_bridge::to_json_vec(&imap).unwrap();
        assert_eq!(
            serde_bridge::from_json_slice::<BTreeMap<i32, String>>(&ij).unwrap(),
            imap
        );

        // Zero-copy deserialize_bytes from unescaped JSON string
        struct BorrowedBytes<'a>(&'a [u8]);
        impl<'de> Deserialize<'de> for BorrowedBytes<'de> {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                struct V;
                impl<'de> Visitor<'de> for V {
                    type Value = BorrowedBytes<'de>;
                    fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                        f.write_str("bytes")
                    }
                    fn visit_borrowed_bytes<E: de::Error>(
                        self,
                        v: &'de [u8],
                    ) -> Result<Self::Value, E> {
                        Ok(BorrowedBytes(v))
                    }
                }
                d.deserialize_bytes(V)
            }
        }
        let bsrc = br#""rawbytes""#;
        let bb: BorrowedBytes<'_> = serde_bridge::from_json_slice(bsrc).unwrap();
        assert_eq!(bb.0, b"rawbytes");
        assert!(bsrc.as_ptr_range().contains(&bb.0.as_ptr()));

        // Enum unit_variant requires null in both JSON and Tape
        #[derive(Debug, PartialEq)]
        enum SimpleEnum {
            Unit,
            Val(i32),
        }
        impl<'de> Deserialize<'de> for SimpleEnum {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                struct V;
                impl<'de> Visitor<'de> for V {
                    type Value = SimpleEnum;
                    fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                        f.write_str("SimpleEnum")
                    }
                    fn visit_enum<A: de::EnumAccess<'de>>(
                        self,
                        a: A,
                    ) -> Result<Self::Value, A::Error> {
                        use de::VariantAccess as _;
                        let (tag, v): (String, _) = a.variant()?;
                        match tag.as_str() {
                            "Unit" => {
                                v.unit_variant()?;
                                Ok(SimpleEnum::Unit)
                            }
                            "Val" => Ok(SimpleEnum::Val(v.newtype_variant()?)),
                            _ => Err(de::Error::custom("unknown")),
                        }
                    }
                }
                d.deserialize_enum("SimpleEnum", &["Unit", "Val"], V)
            }
        }
        assert_eq!(
            serde_bridge::from_json_slice::<SimpleEnum>(br#""Unit""#).unwrap(),
            SimpleEnum::Unit
        );
        assert_eq!(
            serde_bridge::from_json_slice::<SimpleEnum>(br#"{"Val":9}"#).unwrap(),
            SimpleEnum::Val(9)
        );
        assert!(serde_bridge::from_json_slice::<SimpleEnum>(br#"{"Unit":123}"#).is_err());
        let bad_unit_tape = stury::formats::json::build(br#"{"Unit":123}"#).unwrap();
        assert!(serde_bridge::from_tape::<SimpleEnum>(&bad_unit_tape).is_err());
        let ok_val_tape = stury::formats::json::build(br#"{"Val":9}"#).unwrap();
        assert_eq!(
            serde_bridge::from_tape::<SimpleEnum>(&ok_val_tape).unwrap(),
            SimpleEnum::Val(9)
        );

        // CBOR Bytes -> [u8; 4] and CBOR Tag-4 Decimal64 -> f64
        #[cfg(feature = "fmt-binary")]
        {
            // CBOR byte string (major 2, len 4): [1, 2, 3, 4]
            let cbor_bytes = [0x44u8, 1, 2, 3, 4];
            let doc = stury::formats::cbor::parse(&cbor_bytes).unwrap();
            assert_eq!(
                serde_bridge::from_tape::<[u8; 4]>(&doc.tape).unwrap(),
                [1, 2, 3, 4]
            );
            // CBOR Tag 4 decimal fraction: [-2, 12345] => 123.45
            let cbor_dec = [0xC4u8, 0x82, 0x21, 0x19, 0x30, 0x39];
            let ddoc = stury::formats::cbor::parse(&cbor_dec).unwrap();
            assert!((serde_bridge::from_tape::<f64>(&ddoc.tape).unwrap() - 123.45).abs() < 1e-9);
        }

        // ScalarValue non-string YAML map keys stringified cleanly
        #[cfg(all(feature = "__columnar", feature = "fmt-yaml"))]
        {
            use stury::model::columnar::ScalarValue;
            let y = stury::formats::yaml::cst::parse_yaml_to_tape(b"1: one\ntrue: yes\n").unwrap();
            let sv: ScalarValue = serde_bridge::from_tape(&y).unwrap();
            assert_eq!(
                sv,
                ScalarValue::Struct(vec![
                    ("1".into(), ScalarValue::Utf8("one".into())),
                    ("true".into(), ScalarValue::Utf8("yes".into())),
                ])
            );
        }
    }
}
