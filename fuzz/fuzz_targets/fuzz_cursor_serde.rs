#![no_main]

use std::borrow::Cow;
use std::collections::BTreeMap;

use libfuzzer_sys::fuzz_target;
use serde::{Deserialize, Serialize};
use stury::formats::json::{
    FlatObject, JsonCursor, JsonKind, ParseOptions, build_with_options,
    from_json_slice_with_options, to_json_vec, validate_with_options,
};
use stury::model::ParseError;
use stury::model::columnar::ScalarValue;
use stury::serde_bridge;
use stury::{SturyDecode, SturyEncode};

const MAX_FUZZ_INPUT: usize = 8 * 1024;
const FUZZ_MAX_DEPTH: usize = 64;

#[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
struct FlatMeta<'a> {
    #[stury(borrow)]
    tag: Cow<'a, str>,
    #[stury(default)]
    ver: u32,
}

#[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
#[stury(rename_all = "camelCase")]
struct DeriveEnvelope<'a> {
    id: i64,
    #[stury(default)]
    active: bool,
    #[stury(skip_serializing_if = "Option::is_none")]
    note: Option<Cow<'a, str>>,
    #[stury(default)]
    nums: Vec<i64>,
    #[stury(flatten)]
    meta: FlatMeta<'a>,
    #[stury(flatten)]
    extra: BTreeMap<String, i64>,
}

#[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
#[stury(deny_unknown_fields)]
struct StrictFlat<'a> {
    id: u64,
    #[stury(flatten)]
    meta: FlatMeta<'a>,
}

#[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
#[stury(rename_all = "camelCase")]
enum ExternalEnum {
    Unit,
    Text(String),
    Pair(i32, bool),
    Obj { x: i64, y: i64 },
}

#[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
#[stury(tag = "type", rename_all = "snake_case")]
enum InternalEnum {
    Ping,
    Item { id: i64, name: String },
}

#[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
#[stury(tag = "t", content = "c")]
enum AdjacentEnum {
    Empty,
    Num(i64),
    Pair(u16, u16),
    Named { k: String, v: bool },
}

#[derive(Debug, PartialEq, SturyDecode, SturyEncode)]
#[stury(untagged)]
enum UntaggedEnum {
    Null,
    Bool(bool),
    Int(i64),
    Text(String),
    Arr(Vec<i64>),
    Map(BTreeMap<String, i64>),
}

#[derive(Debug, PartialEq, Deserialize, Serialize)]
struct SerdeRecord<'a> {
    id: i64,
    #[serde(borrow)]
    label: Option<Cow<'a, str>>,
    #[serde(default)]
    items: Vec<i64>,
}

#[derive(Debug, PartialEq, Deserialize, Serialize)]
enum SerdeEnum {
    Unit,
    Num(i64),
    Pair(i32, String),
    Obj { a: bool, b: i64 },
}

fn walk_cursor(cur: &mut JsonCursor<'_>) -> Result<(), ParseError> {
    match cur.peek_kind()? {
        JsonKind::Null => cur.next_null(),
        JsonKind::Bool => cur.next_bool().map(|_| ()),
        JsonKind::Number => cur.next_number_raw().map(|_| ()),
        JsonKind::String => cur.next_str().map(|_| ()),
        JsonKind::Array => {
            cur.begin_array()?;
            let mut first = true;
            while cur.has_next(&mut first)? {
                walk_cursor(cur)?;
            }
            cur.end_array()
        }
        JsonKind::Object => {
            cur.begin_object()?;
            let mut first = true;
            while cur.next_key(&mut first)?.is_some() {
                walk_cursor(cur)?;
            }
            cur.end_object()
        }
        _ => cur.skip_value(),
    }
}

macro_rules! check_derive_type {
    ($ty:ty, $payload:expr, $opts:expr, $valid:expr) => {
        if let Ok(val) = from_json_slice_with_options::<$ty>($payload, $opts) {
            assert!(
                $valid,
                "SturyDecode accepted invalid RFC 8259 JSON (opts={:?})",
                $opts
            );
            let encoded = to_json_vec(&val);
            validate_with_options(&encoded, ParseOptions::default())
                .expect("SturyEncode emitted invalid RFC 8259 JSON");
            let redecoded: $ty = from_json_slice_with_options(
                &encoded,
                ParseOptions {
                    max_depth: FUZZ_MAX_DEPTH,
                    ..ParseOptions::default()
                },
            )
            .expect("SturyDecode failed to re-decode SturyEncode output");
            assert_eq!(
                val, redecoded,
                "SturyDecode/SturyEncode round-trip mismatch"
            );
        }
    };
}

fuzz_target!(|data: &[u8]| {
    if data.is_empty() || data.len() > MAX_FUZZ_INPUT {
        return;
    }

    let flags = data[0];
    let payload = &data[1..];
    let allow_bom = (flags & 1) != 0;
    let opts = ParseOptions {
        allow_bom,
        allow_trailing: false,
        max_depth: FUZZ_MAX_DEPTH,
    };

    let valid = validate_with_options(payload, opts).is_ok();

    // 1. JsonCursor::skip_value + finish parity against validate_with_options.
    let skip_ok = {
        let mut cur = JsonCursor::with_options(payload, opts);
        !cur.is_eof() && cur.skip_value().and_then(|()| cur.finish()).is_ok()
    };
    assert_eq!(
        skip_ok, valid,
        "JsonCursor::skip_value disagreed with validate_with_options (flags={flags:#x})"
    );

    // 2. Full pull-cursor walk parity against validate_with_options.
    let walk_ok = {
        let mut cur = JsonCursor::with_options(payload, opts);
        !cur.is_eof() && walk_cursor(&mut cur).and_then(|()| cur.finish()).is_ok()
    };
    assert_eq!(
        walk_ok, valid,
        "JsonCursor pull walk disagreed with validate_with_options (flags={flags:#x})"
    );

    // 3. FlatObject collection + key operations when input begins with an object.
    {
        let mut cur = JsonCursor::with_options(payload, opts);
        if cur.peek_kind() == Ok(JsonKind::Object) {
            let flat_res = FlatObject::collect(&mut cur).and_then(|mut flat| {
                cur.finish()?;
                if let Some(mut vc) = flat.take_last("a") {
                    vc.skip_value()?;
                }
                flat.mark_consumed("skip");
                flat.drain_remaining(|_k, mut vc| vc.skip_value())?;
                flat.check_all_consumed()?;
                Ok(())
            });
            assert_eq!(
                flat_res.is_ok(),
                valid,
                "FlatObject disagreed with validate_with_options (flags={flags:#x})"
            );
        }
    }

    // 4. #[derive(SturyDecode, SturyEncode)] structs, flatten, and all 4 enum tagging modes.
    check_derive_type!(DeriveEnvelope<'_>, payload, opts, valid);
    check_derive_type!(StrictFlat<'_>, payload, opts, valid);
    check_derive_type!(ExternalEnum, payload, opts, valid);
    check_derive_type!(InternalEnum, payload, opts, valid);
    check_derive_type!(AdjacentEnum, payload, opts, valid);
    check_derive_type!(UntaggedEnum, payload, opts, valid);

    // 5. serde_bridge::from_json_slice_with_options parity for IgnoredAny and typed serde models.
    let ignored_ok =
        serde_bridge::from_json_slice_with_options::<serde::de::IgnoredAny>(payload, opts).is_ok();
    assert_eq!(
        ignored_ok, valid,
        "serde_bridge::from_json_slice_with_options::<IgnoredAny> disagreed with validate_with_options"
    );

    if let Ok(rec) = serde_bridge::from_json_slice_with_options::<SerdeRecord<'_>>(payload, opts) {
        assert!(valid, "serde_bridge accepted invalid JSON for SerdeRecord");
        let enc = serde_bridge::to_json_vec(&rec).expect("to_json_vec(SerdeRecord) failed");
        validate_with_options(&enc, ParseOptions::default())
            .expect("serde_bridge::to_json_vec emitted invalid JSON");
        let back: SerdeRecord<'_> = serde_bridge::from_json_slice_with_options(
            &enc,
            ParseOptions {
                max_depth: FUZZ_MAX_DEPTH,
                ..ParseOptions::default()
            },
        )
        .expect("SerdeRecord round-trip failed");
        assert_eq!(rec, back);
    }

    if let Ok(en) = serde_bridge::from_json_slice_with_options::<SerdeEnum>(payload, opts) {
        assert!(valid, "serde_bridge accepted invalid JSON for SerdeEnum");
        let enc = serde_bridge::to_json_vec(&en).expect("to_json_vec(SerdeEnum) failed");
        validate_with_options(&enc, ParseOptions::default())
            .expect("serde_bridge::to_json_vec emitted invalid JSON");
        let back: SerdeEnum = serde_bridge::from_json_slice_with_options(
            &enc,
            ParseOptions {
                max_depth: FUZZ_MAX_DEPTH,
                ..ParseOptions::default()
            },
        )
        .expect("SerdeEnum round-trip failed");
        assert_eq!(en, back);
    }

    // 6. serde_bridge::from_json_slice_with_options vs serde_bridge::from_tape parity on ScalarValue
    //    (tape built with explicit `max_depth = FUZZ_MAX_DEPTH` so recursion is always bounded).
    let direct_sv = serde_bridge::from_json_slice_with_options::<ScalarValue>(payload, opts);
    if direct_sv.is_ok() {
        assert!(valid, "serde_bridge accepted invalid JSON for ScalarValue");
    }

    match build_with_options(payload, opts) {
        Ok(tape) => {
            assert!(
                valid,
                "build_with_options disagreed with validate_with_options"
            );
            let tape_sv = serde_bridge::from_tape::<ScalarValue>(&tape);
            assert_eq!(
                direct_sv.is_ok(),
                tape_sv.is_ok(),
                "JsonDeserializer and TapeDeserializer ScalarValue status diverged"
            );
            if let (Ok(a), Ok(b)) = (direct_sv, tape_sv) {
                assert_eq!(
                    a, b,
                    "JsonDeserializer and TapeDeserializer ScalarValue diverged"
                );
                let enc = serde_bridge::to_json_vec(&a).expect("to_json_vec(ScalarValue) failed");
                validate_with_options(&enc, ParseOptions::default())
                    .expect("serde_bridge::to_json_vec(ScalarValue) emitted invalid JSON");
            }
            let _ = serde_bridge::from_tape::<SerdeRecord<'_>>(&tape);
            let _ = serde_bridge::from_tape::<SerdeEnum>(&tape);
        }
        Err(_) => {
            assert!(
                !valid,
                "build_with_options rejected JSON accepted by validate_with_options"
            );
        }
    }
});
