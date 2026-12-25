#![no_main]

use std::collections::BTreeSet;

use arbitrary::{Arbitrary, Unstructured};
use libfuzzer_sys::fuzz_target;
use stury::model::cst::FormatId;
use stury::ops::diff::{
    ConflictStrategy, DiffOptions, DiffValue, MergeOptions, MergeResult, apply_patch_value,
    diff_to_json_patch, diff_values, merge_cst, merge_values, parse_json_patch,
};
use stury::ops::edit::{EditOptions, EditSession};

const MAX_FUZZ_INPUT: usize = 16_384;
const MAX_VALUE_DEPTH: usize = 5;
const MAX_VALUE_NODES: usize = 64;

fn truncate_utf8(s: &mut String, max_bytes: usize) {
    if s.len() > max_bytes {
        let mut end = max_bytes;
        while !s.is_char_boundary(end) {
            end -= 1;
        }
        s.truncate(end);
    }
}

fn build_diff_value(
    u: &mut Unstructured<'_>,
    depth: usize,
    budget: &mut usize,
    json_safe: bool,
) -> DiffValue {
    if *budget == 0 {
        return DiffValue::Null;
    }
    *budget -= 1;

    let tag = u8::arbitrary(u).unwrap_or(0);
    let max_tag = if depth >= MAX_VALUE_DEPTH { 6 } else { 9 };
    match tag % max_tag {
        0 => DiffValue::Null,
        1 => DiffValue::Bool(bool::arbitrary(u).unwrap_or(false)),
        2 => DiffValue::Int(i64::from(i16::arbitrary(u).unwrap_or(0))),
        3 => DiffValue::UInt(u64::from(u16::arbitrary(u).unwrap_or(0))),
        4 => {
            let f = match u8::arbitrary(u).unwrap_or(0) % 8 {
                0 => 0.0,
                1 => -0.0,
                2 if !json_safe => f64::NAN,
                3 if !json_safe => f64::INFINITY,
                4 if !json_safe => f64::NEG_INFINITY,
                _ => f64::from(i16::arbitrary(u).unwrap_or(0)) * 0.25,
            };
            DiffValue::Float(f)
        }
        5 => {
            let mut s = String::arbitrary(u).unwrap_or_default();
            truncate_utf8(&mut s, 24);
            DiffValue::String(s)
        }
        6 if !json_safe => {
            let mut b = Vec::<u8>::arbitrary(u).unwrap_or_default();
            b.truncate(16);
            DiffValue::Bytes(b)
        }
        6 | 7 => {
            let len = usize::from(u8::arbitrary(u).unwrap_or(0) % 6);
            let mut items = Vec::with_capacity(len);
            for _ in 0..len {
                if *budget == 0 {
                    break;
                }
                items.push(build_diff_value(u, depth + 1, budget, json_safe));
            }
            DiffValue::Array(items)
        }
        _ => {
            let len = usize::from(u8::arbitrary(u).unwrap_or(0) % 6);
            let mut entries = Vec::with_capacity(len);
            let mut seen = BTreeSet::new();
            for _ in 0..len {
                if *budget == 0 {
                    break;
                }
                let key = match u8::arbitrary(u).unwrap_or(0) % 8 {
                    0 => String::from("id"),
                    1 => String::from("a"),
                    2 => String::from("b"),
                    3 => String::from("c"),
                    4 => String::from("a/b"),
                    5 => String::from("a~b"),
                    6 => String::new(),
                    _ => {
                        let mut k = String::arbitrary(u).unwrap_or_default();
                        truncate_utf8(&mut k, 12);
                        k
                    }
                };
                if seen.insert(key.clone()) {
                    let v = build_diff_value(u, depth + 1, budget, json_safe);
                    entries.push((key, v));
                }
            }
            DiffValue::Object(entries)
        }
    }
}

fn format_for_byte(b: u8) -> FormatId {
    match b % 3 {
        0 => FormatId::Jsonc,
        1 => FormatId::Yaml,
        _ => FormatId::Xml,
    }
}

fn strategy_for_byte(b: u8) -> ConflictStrategy {
    match b % 4 {
        0 => ConflictStrategy::Fail,
        1 => ConflictStrategy::Ours,
        2 => ConflictStrategy::Theirs,
        _ => ConflictStrategy::Markers,
    }
}

fn run_merge_cst_and_verify(
    base: &[u8],
    ours: &[u8],
    theirs: &[u8],
    fmt: FormatId,
    opts: &MergeOptions<'_>,
) {
    if let Ok(res) = merge_cst(base, ours, theirs, fmt, opts) {
        if let MergeResult::Clean(merged) = res {
            assert!(
                EditSession::parse(&merged, fmt).is_ok(),
                "merge_cst Clean output failed to re-parse for {fmt:?}: {:?}",
                String::from_utf8_lossy(&merged)
            );
        }
    }
}

fn build_structured_doc(fmt: FormatId, k1: i16, k2: i16, add_extra: bool) -> Vec<u8> {
    match fmt {
        FormatId::Jsonc => {
            if add_extra {
                format!("// head\n{{\n  \"a\": {k1},\n  \"b\": {k2},\n  \"c\": true\n}}\n")
                    .into_bytes()
            } else {
                format!("// head\n{{\n  \"a\": {k1},\n  \"b\": {k2}\n}}\n").into_bytes()
            }
        }
        FormatId::Yaml => {
            if add_extra {
                format!("# head\na: {k1}\nb: {k2}\nc: true\n").into_bytes()
            } else {
                format!("# head\na: {k1}\nb: {k2}\n").into_bytes()
            }
        }
        FormatId::Xml => {
            if add_extra {
                format!("<root><a>{k1}</a><b>{k2}</b><c>true</c></root>").into_bytes()
            } else {
                format!("<root><a>{k1}</a><b>{k2}</b></root>").into_bytes()
            }
        }
        _ => unreachable!(),
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 4 || data.len() > MAX_FUZZ_INPUT {
        return;
    }

    let b0 = data[0];
    let b1 = data[1];
    let payload = &data[2..];

    // 1. Fuzz RFC 6902 `parse_json_patch` on raw input bytes.
    if let Ok(ops) = parse_json_patch(payload)
        && ops.len() <= 64
    {
        if let Ok(serialized) = diff_to_json_patch(&ops) {
            let _ = parse_json_patch(serialized.as_bytes());
        }
        let sample = DiffValue::Object(vec![
            (String::from("a"), DiffValue::Int(1)),
            (
                String::from("arr"),
                DiffValue::Array(vec![DiffValue::Int(10), DiffValue::Int(20)]),
            ),
        ]);
        let _ = apply_patch_value(&sample, &ops);
    }

    // 2. Fuzz `diff_values` + `apply_patch_value` strict round-trip invariant:
    //    `apply_patch_value(&a, &diff_values(&a, &b, opts)?) == b`.
    let mut u = Unstructured::new(payload);
    let json_safe = (b0 & 1) != 0;
    let mut budget_a = MAX_VALUE_NODES;
    let mut budget_b = MAX_VALUE_NODES;
    let mut budget_c = MAX_VALUE_NODES;
    let a = build_diff_value(&mut u, 0, &mut budget_a, json_safe);
    let b = build_diff_value(&mut u, 0, &mut budget_b, json_safe);
    let c = build_diff_value(&mut u, 0, &mut budget_c, json_safe);

    let diff_opts = DiffOptions {
        array_key: if (b0 & 2) != 0 { Some("id") } else { None },
        detect_moves: (b0 & 4) != 0,
        max_myers_edits: usize::from((b0 >> 3) & 7) * 4 + 2,
        max_depth: 32,
        seed: u64::from(b1),
        max_ops: None,
        include_old_values: (b0 & 64) != 0,
    };

    if let Ok(ops) = diff_values(&a, &b, &diff_opts) {
        let patched = apply_patch_value(&a, &ops)
            .expect("apply_patch_value must succeed on diff_values output");
        assert_eq!(
            patched, b,
            "apply_patch_value(a, diff_values(a, b)) != b (opts={diff_opts:?})"
        );

        // Also round-trip RFC 6902 JSON Patch serialization when values are JSON-spellable.
        if let Ok(patch_json) = diff_to_json_patch(&ops)
            && let Ok(reparsed_ops) = parse_json_patch(patch_json.as_bytes())
        {
            let _ = apply_patch_value(&a, &reparsed_ops);
        }
    }

    // 3. Fuzz `merge_values` on structured DiffValues.
    let merge_opts = MergeOptions {
        strategy: strategy_for_byte(b1),
        array_key: if (b1 & 4) != 0 { Some("id") } else { None },
        guard_duplicate_keys: (b1 & 8) != 0,
        guard_yaml_anchors: (b1 & 16) != 0,
        edit_options: EditOptions::default(),
        max_depth: 32,
    };
    let _ = merge_values(&a, &b, &c, &merge_opts);

    // 4. Fuzz `merge_cst` on JSONC, YAML, and XML with both raw split bytes and structured
    //    3-way revisions, verifying zero panics and valid re-parse on Clean outputs.
    let fmt = format_for_byte(b0 >> 5);
    let third = payload.len() / 3;
    let raw_base = &payload[..third];
    let raw_ours = &payload[third..third * 2];
    let raw_theirs = &payload[third * 2..];
    run_merge_cst_and_verify(raw_base, raw_ours, raw_theirs, fmt, &merge_opts);

    let k_base_1 = i16::arbitrary(&mut u).unwrap_or(1);
    let k_base_2 = i16::arbitrary(&mut u).unwrap_or(2);
    let k_ours_1 = i16::arbitrary(&mut u).unwrap_or(k_base_1);
    let k_ours_2 = i16::arbitrary(&mut u).unwrap_or(k_base_2);
    let k_theirs_1 = i16::arbitrary(&mut u).unwrap_or(k_base_1);
    let k_theirs_2 = i16::arbitrary(&mut u).unwrap_or(k_base_2);
    let s_base = build_structured_doc(fmt, k_base_1, k_base_2, false);
    let s_ours = build_structured_doc(fmt, k_ours_1, k_ours_2, (b1 & 32) != 0);
    let s_theirs = build_structured_doc(fmt, k_theirs_1, k_theirs_2, (b1 & 64) != 0);
    run_merge_cst_and_verify(&s_base, &s_ours, &s_theirs, fmt, &merge_opts);
});
