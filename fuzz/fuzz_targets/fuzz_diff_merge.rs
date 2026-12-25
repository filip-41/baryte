#![no_main]

use std::collections::BTreeSet;

use arbitrary::{Arbitrary, Unstructured};
use libfuzzer_sys::fuzz_target;
use stury::model::columnar::{
    BufferBacking, ColumnData, LogicalType, OwnedBatch, StringView, ValidityBitmap, VectorBatch,
};
use stury::model::cst::{FormatId, SourceEncoding, apply_edits};
use stury::ops::diff::{
    ColumnarDiffOptions, ConflictStrategy, DiffOp, DiffOptions, DiffValue, MergeOptions,
    MergeResult, apply_patch_cst, apply_patch_value, diff_batches, diff_batches_with_options,
    diff_tapes, diff_to_json_patch, diff_values, merge_cst, merge_values, parse_json_patch,
};
use stury::ops::edit::{EditOptions, EditSession};

const MAX_FUZZ_INPUT: usize = 16_384;
const MAX_VALUE_DEPTH: usize = 5;
const MAX_VALUE_NODES: usize = 64;

const ALL_CST_FORMATS: [FormatId; 11] = [
    FormatId::Json,
    FormatId::Jsonc,
    FormatId::Json5,
    FormatId::Yaml,
    FormatId::Xml,
    FormatId::Toml,
    FormatId::Hcl,
    FormatId::Ini,
    FormatId::Dotenv,
    FormatId::Properties,
    FormatId::Lua,
];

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
    ALL_CST_FORMATS[usize::from(b) % ALL_CST_FORMATS.len()]
}

fn strategy_for_byte(b: u8) -> ConflictStrategy {
    match b % 4 {
        0 => ConflictStrategy::Fail,
        1 => ConflictStrategy::Ours,
        2 => ConflictStrategy::Theirs,
        _ => ConflictStrategy::Markers,
    }
}

fn build_structured_doc(
    fmt: FormatId,
    k1: i16,
    k2: i16,
    add_extra: bool,
    alt_shape: bool,
) -> Vec<u8> {
    match fmt {
        FormatId::Json => {
            if add_extra {
                format!("{{\"a\":{k1},\"b\":{k2},\"c\":true}}\n").into_bytes()
            } else {
                format!("{{\"a\":{k1},\"b\":{k2}}}\n").into_bytes()
            }
        }
        FormatId::Jsonc => {
            if add_extra {
                format!("// head\n{{\n  \"a\": {k1},\n  \"b\": {k2},\n  \"c\": true\n}}\n")
                    .into_bytes()
            } else {
                format!("// head\n{{\n  \"a\": {k1},\n  \"b\": {k2}\n}}\n").into_bytes()
            }
        }
        FormatId::Json5 => {
            if add_extra {
                format!("// head\n{{\n  a: {k1},\n  b: {k2},\n  c: true,\n}}\n").into_bytes()
            } else {
                format!("// head\n{{\n  a: {k1},\n  b: {k2},\n}}\n").into_bytes()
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
        FormatId::Toml => {
            if alt_shape {
                if add_extra {
                    format!("# aot\na = {k1}\n[[items]]\nid = 1\nv = {k2}\nextra = true\n")
                        .into_bytes()
                } else {
                    format!("# aot\na = {k1}\n[[items]]\nid = 1\nv = {k2}\n").into_bytes()
                }
            } else if add_extra {
                format!("# cfg\na = {k1}\n\n[s]\nb = {k2}\nc = true\n").into_bytes()
            } else {
                format!("# cfg\na = {k1}\n\n[s]\nb = {k2}\n").into_bytes()
            }
        }
        FormatId::Hcl => {
            if add_extra {
                format!("# hcl\na = {k1}\nserver \"web\" {{\n  b = {k2}\n  c = true\n}}\n")
                    .into_bytes()
            } else {
                format!("# hcl\na = {k1}\nserver \"web\" {{\n  b = {k2}\n}}\n").into_bytes()
            }
        }
        FormatId::Ini => {
            if add_extra {
                format!("; ini\n[s]\na = {k1}\nb = {k2}\nc = true\n").into_bytes()
            } else {
                format!("; ini\n[s]\na = {k1}\nb = {k2}\n").into_bytes()
            }
        }
        FormatId::Dotenv => {
            if add_extra {
                format!("# env\nA={k1}\nB={k2}\nC=true\n").into_bytes()
            } else {
                format!("# env\nA={k1}\nB={k2}\n").into_bytes()
            }
        }
        FormatId::Properties => {
            if add_extra {
                format!("# props\na={k1}\nb={k2}\nc=true\n").into_bytes()
            } else {
                format!("# props\na={k1}\nb={k2}\n").into_bytes()
            }
        }
        FormatId::Lua => {
            if add_extra {
                format!("-- lua\nreturn {{\n  a = {k1},\n  b = {k2},\n  c = true\n}}\n")
                    .into_bytes()
            } else {
                format!("-- lua\nreturn {{\n  a = {k1},\n  b = {k2}\n}}\n").into_bytes()
            }
        }
        _ => unreachable!(),
    }
}

fn verify_cst_patch_determinism(
    src: &[u8],
    fmt: FormatId,
    ops: &[DiffOp],
    opts: EditOptions,
    check_repeat: bool,
) -> Option<Vec<u8>> {
    let res = apply_patch_cst(src, fmt, ops, opts).ok()?;
    assert!(
        EditSession::parse(&res.bytes, fmt).is_ok(),
        "apply_patch_cst output failed to re-parse for {fmt:?}: {:?}",
        String::from_utf8_lossy(&res.bytes)
    );
    if matches!(res.encoding, SourceEncoding::Utf8 { has_bom: false }) {
        assert_eq!(
            apply_edits(src, &res.edits),
            res.bytes,
            "apply_patch_cst TextEdits did not reproduce bytes for {fmt:?}"
        );
    }
    if check_repeat {
        let res2 = apply_patch_cst(src, fmt, ops, opts)
            .expect("apply_patch_cst must be deterministic on identical input");
        assert_eq!(
            res.bytes, res2.bytes,
            "apply_patch_cst bytes were non-deterministic for {fmt:?}"
        );
        assert_eq!(
            res.edits, res2.edits,
            "apply_patch_cst TextEdits were non-deterministic for {fmt:?}"
        );
    }
    Some(res.bytes)
}

fn run_cst_diff_patch_roundtrip(
    src_a: &[u8],
    src_b: &[u8],
    fmt_a: FormatId,
    fmt_b: FormatId,
    diff_opts: &DiffOptions<'_>,
    edit_opts: EditOptions,
    strict_same_format: bool,
) {
    let Ok(sess_a) = EditSession::parse(src_a, fmt_a) else {
        return;
    };
    let Ok(sess_b) = EditSession::parse(src_b, fmt_b) else {
        return;
    };
    let Ok((tape_a, _, _)) = sess_a.project_tape() else {
        return;
    };
    let Ok((tape_b, _, _)) = sess_b.project_tape() else {
        return;
    };

    let Ok(ops) = diff_tapes(&tape_a, &tape_b, diff_opts) else {
        return;
    };

    if diff_opts.max_ops.is_none() {
        let val_a = if tape_a.nodes().is_empty() {
            DiffValue::Null
        } else {
            DiffValue::from_tape(&tape_a, 0)
        };
        let val_b = if tape_b.nodes().is_empty() {
            DiffValue::Null
        } else {
            DiffValue::from_tape(&tape_b, 0)
        };
        let patched = apply_patch_value(&val_a, &ops)
            .expect("apply_patch_value must succeed on diff_tapes output");
        assert_eq!(
            patched, val_b,
            "apply_patch_value(tape_a, diff_tapes(tape_a, tape_b)) != tape_b ({fmt_a:?} -> {fmt_b:?})"
        );

        if strict_same_format && fmt_a == fmt_b {
            let check_repeat = src_a.len() <= 1024;
            if let Some(patched_bytes) =
                verify_cst_patch_determinism(src_a, fmt_a, &ops, edit_opts, check_repeat)
                && let Ok(reparsed) = EditSession::parse(&patched_bytes, fmt_a)
                && let Ok((rtape, _, _)) = reparsed.project_tape()
            {
                let rval = if rtape.nodes().is_empty() {
                    DiffValue::Null
                } else {
                    DiffValue::from_tape(&rtape, 0)
                };
                assert_eq!(
                    rval,
                    val_b,
                    "apply_patch_cst semantic round-trip mismatch for {fmt_a:?}: {:?}",
                    String::from_utf8_lossy(&patched_bytes)
                );
            }
        }
    } else if fmt_a == fmt_b {
        let _ = verify_cst_patch_determinism(src_a, fmt_a, &ops, edit_opts, false);
    }
}

fn run_merge_cst_and_verify(
    base: &[u8],
    ours: &[u8],
    theirs: &[u8],
    fmt: FormatId,
    opts: &MergeOptions<'_>,
    check_repeat: bool,
) {
    let res = merge_cst(base, ours, theirs, fmt, opts);
    match &res {
        Ok(MergeResult::Clean(merged)) => {
            assert!(
                EditSession::parse(merged, fmt).is_ok(),
                "merge_cst Clean output failed to re-parse for {fmt:?}: {:?}",
                String::from_utf8_lossy(merged)
            );
            if check_repeat {
                let res2 = merge_cst(base, ours, theirs, fmt, opts)
                    .expect("merge_cst Clean must be deterministic");
                assert_eq!(
                    res.as_ref().ok(),
                    Some(&res2),
                    "merge_cst output was non-deterministic for {fmt:?}"
                );
            }
        }
        Ok(MergeResult::Conflicts { output, conflicts }) => {
            assert!(
                !conflicts.is_empty(),
                "merge_cst Conflicts must report at least one conflict for {fmt:?}"
            );
            if opts.strategy != ConflictStrategy::Markers {
                assert!(
                    EditSession::parse(output, fmt).is_ok(),
                    "merge_cst non-marker Conflicts output failed to re-parse for {fmt:?}: {:?}",
                    String::from_utf8_lossy(output)
                );
            }
        }
        Err(_) => {}
    }
}

fn build_fuzz_owned_batch(u: &mut Unstructured<'_>, batch_idx: u64) -> OwnedBatch {
    let nrows = usize::from(u8::arbitrary(u).unwrap_or(0) % 10);
    let schema = [
        LogicalType::Int64,
        LogicalType::Utf8,
        LogicalType::Float64,
        LogicalType::Bool,
        LogicalType::Decimal {
            precision: 24,
            scale: 4,
        },
    ];
    let mut batch = VectorBatch::new_with_schema(&schema, nrows);

    let mut blob = Vec::new();
    let mut str_spans = Vec::with_capacity(nrows);
    let mut key_nulls = ValidityBitmap::all_valid(nrows);
    let mut val_nulls = ValidityBitmap::all_valid(nrows);

    for r in 0..nrows {
        let id = i64::from(i8::arbitrary(u).unwrap_or(0) % 12);
        if let ColumnData::FlatI64(v) = &mut batch.columns[0].data {
            v.push(id);
        }
        if u8::arbitrary(u).unwrap_or(1) % 7 == 0 {
            key_nulls.set_null(r);
        }

        let s = match u8::arbitrary(u).unwrap_or(0) % 6 {
            0 => String::from("alpha"),
            1 => String::from("beta"),
            2 => String::from("long_outline_string_key_value"),
            3 => String::new(),
            _ => {
                let mut raw = String::arbitrary(u).unwrap_or_default();
                truncate_utf8(&mut raw, 20);
                raw
            }
        };
        let start = blob.len();
        blob.extend_from_slice(s.as_bytes());
        str_spans.push((start, s.len()));

        let f = match u8::arbitrary(u).unwrap_or(0) % 6 {
            0 => 0.0,
            1 => -0.0,
            2 => f64::NAN,
            3 => 1.5,
            _ => f64::from(i8::arbitrary(u).unwrap_or(0)) * 0.5,
        };
        if let ColumnData::FlatF64(v) = &mut batch.columns[2].data {
            v.push(f);
        }

        let flag = u8::from(bool::arbitrary(u).unwrap_or(false));
        if let ColumnData::FlatBool(v) = &mut batch.columns[3].data {
            v.push(flag);
        }
        if u8::arbitrary(u).unwrap_or(1) % 5 == 0 {
            val_nulls.set_null(r);
        }

        let dec = i128::from(i16::arbitrary(u).unwrap_or(0)) * 100;
        if let ColumnData::FlatI128(v) = &mut batch.columns[4].data {
            v.push(dec);
        }
    }

    let backing = BufferBacking::from_vec(blob);
    let raw_blob = backing.as_slice().to_vec();
    if let ColumnData::StringView { views, buffers } = &mut batch.columns[1].data {
        let bidx = buffers.push(backing);
        for &(start, len) in &str_spans {
            let slice = &raw_blob[start..start + len];
            let sv = StringView::try_new_inline(slice)
                .unwrap_or_else(|| StringView::new_outline(slice, bidx, start as u32));
            views.push(sv);
        }
    }

    if !key_nulls.all_are_valid() {
        batch.columns[0].set_arrow_validity(Some(key_nulls));
    }
    if !val_nulls.all_are_valid() {
        batch.columns[3].set_arrow_validity(Some(val_nulls));
    }
    batch.raw_len = nrows;
    batch.batch_seq = batch_idx;
    let mut owned = batch.into_owned();

    if nrows > 1 && bool::arbitrary(u).unwrap_or(false) {
        let sel: Vec<u32> = (0..nrows as u32)
            .filter(|&i| (i & 1) == 0 || bool::arbitrary(u).unwrap_or(false))
            .collect();
        owned.apply_selection(sel);
    }
    owned
}

fn fuzz_diff_batches(u: &mut Unstructured<'_>, b0: u8, b1: u8) {
    let n_left = usize::from(b0 % 3) + 1;
    let n_right = usize::from(b1 % 3) + 1;
    let left: Vec<OwnedBatch> = (0..n_left)
        .map(|i| build_fuzz_owned_batch(u, i as u64))
        .collect();
    let right: Vec<OwnedBatch> = (0..n_right)
        .map(|i| build_fuzz_owned_batch(u, i as u64))
        .collect();

    let key_cols: &[usize] = match (b0 >> 2) % 6 {
        0 => &[0],
        1 => &[1],
        2 => &[0, 1],
        3 => &[2],
        4 => &[4],
        _ => &[0, 3],
    };

    let total_left: usize = left.iter().map(OwnedBatch::len).sum();
    let total_right: usize = right.iter().map(OwnedBatch::len).sum();
    let ncols = 5usize;

    let res = diff_batches(&left, &right, key_cols).expect("diff_batches must succeed on valid");
    assert_eq!(
        res.unchanged + res.modified.len() + res.removed.len(),
        total_left,
        "diff_batches left row conservation violated"
    );
    assert_eq!(
        res.unchanged + res.modified.len() + res.added.len(),
        total_right,
        "diff_batches right row conservation violated"
    );
    assert!(
        res.added.iter().all(|&r| r < total_right) && res.added.windows(2).all(|w| w[0] < w[1]),
        "diff_batches added indices out of range or unsorted"
    );
    assert!(
        res.removed.iter().all(|&l| l < total_left) && res.removed.windows(2).all(|w| w[0] < w[1]),
        "diff_batches removed indices out of range or unsorted"
    );
    for m in &res.modified {
        assert!(m.left_row < total_left && m.right_row < total_right);
        assert!(!m.changed_columns.is_empty());
        assert!(
            m.changed_columns
                .iter()
                .all(|&c| c < ncols && !key_cols.contains(&c))
        );
    }

    // Seed invariance and determinism.
    let seeded_opts = ColumnarDiffOptions {
        reject_duplicate_keys: false,
        seed: u64::from(b1).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 1,
    };
    let res_seeded = diff_batches_with_options(&left, &right, key_cols, &seeded_opts)
        .expect("diff_batches_with_options must succeed with custom seed");
    assert_eq!(
        res, res_seeded,
        "diff_batches result must be invariant across hash seeds"
    );

    // Self-diff identity invariant.
    let self_res = diff_batches(&left, &left, key_cols).expect("self diff_batches must succeed");
    assert!(self_res.added.is_empty());
    assert!(self_res.removed.is_empty());
    assert!(self_res.modified.is_empty());
    assert_eq!(self_res.unchanged, total_left);

    // Duplicate-key rejection path & invalid column error paths must never panic.
    let _ = diff_batches_with_options(
        &left,
        &right,
        key_cols,
        &ColumnarDiffOptions {
            reject_duplicate_keys: true,
            seed: u64::from(b0),
        },
    );
    let _ = diff_batches(&left, &right, &[]);
    let _ = diff_batches(&left, &right, &[ncols]);
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 4 || data.len() > MAX_FUZZ_INPUT {
        return;
    }

    let b0 = data[0];
    let b1 = data[1];
    let payload = &data[2..];

    // 1. Fuzz RFC 6902 `parse_json_patch` on raw input bytes.
    let parsed_raw_patch = parse_json_patch(payload).ok().filter(|ops| ops.len() <= 64);
    if let Some(ref ops) = parsed_raw_patch {
        if let Ok(serialized) = diff_to_json_patch(ops) {
            let _ = parse_json_patch(serialized.as_bytes());
        }
        let sample = DiffValue::Object(vec![
            (String::from("a"), DiffValue::Int(1)),
            (
                String::from("arr"),
                DiffValue::Array(vec![DiffValue::Int(10), DiffValue::Int(20)]),
            ),
        ]);
        let _ = apply_patch_value(&sample, ops);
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
    let edit_opts = EditOptions {
        verify: (b0 & 128) != 0,
        ..EditOptions::default()
    };
    let merge_opts = MergeOptions {
        strategy: strategy_for_byte(b1),
        array_key: if (b1 & 4) != 0 { Some("id") } else { None },
        guard_duplicate_keys: (b1 & 8) != 0,
        guard_yaml_anchors: (b1 & 16) != 0,
        edit_options: edit_opts,
        max_depth: 32,
    };
    let _ = merge_values(&a, &b, &c, &merge_opts);

    // 4. Fuzz lossless `diff_tapes`, `apply_patch_cst`, and `merge_cst` across ALL 11 CST
    //    formats (JSON, JSONC, JSON5, YAML, XML, TOML, HCL, INI, Dotenv, Properties, Lua).
    let fmt = format_for_byte(b0);
    let fmt_cross = format_for_byte(b0.wrapping_add(1));
    let third = payload.len() / 3;
    let raw_base = &payload[..third];
    let raw_ours = &payload[third..third * 2];
    let raw_theirs = &payload[third * 2..];

    run_cst_diff_patch_roundtrip(raw_base, raw_ours, fmt, fmt, &diff_opts, edit_opts, false);
    run_merge_cst_and_verify(raw_base, raw_ours, raw_theirs, fmt, &merge_opts, false);

    let k_base_1 = i16::arbitrary(&mut u).unwrap_or(1);
    let k_base_2 = i16::arbitrary(&mut u).unwrap_or(2);
    let k_ours_1 = i16::arbitrary(&mut u).unwrap_or(k_base_1);
    let k_ours_2 = i16::arbitrary(&mut u).unwrap_or(k_base_2);
    let k_theirs_1 = i16::arbitrary(&mut u).unwrap_or(k_base_1);
    let k_theirs_2 = i16::arbitrary(&mut u).unwrap_or(k_base_2);
    let alt_shape = (b1 & 128) != 0;

    let s_base = build_structured_doc(fmt, k_base_1, k_base_2, false, alt_shape);
    let s_ours = build_structured_doc(fmt, k_ours_1, k_ours_2, (b1 & 32) != 0, alt_shape);
    let s_theirs = build_structured_doc(fmt, k_theirs_1, k_theirs_2, (b1 & 64) != 0, alt_shape);
    let s_cross = build_structured_doc(fmt_cross, k_ours_1, k_ours_2, (b1 & 32) != 0, false);

    // Same-format structured diff_tapes -> apply_patch_cst lossless round-trip + verify.
    run_cst_diff_patch_roundtrip(&s_base, &s_ours, fmt, fmt, &diff_opts, edit_opts, true);
    // Cross-format diff_tapes semantic round-trip.
    run_cst_diff_patch_roundtrip(
        &s_base, &s_cross, fmt, fmt_cross, &diff_opts, edit_opts, false,
    );
    // Structured 3-way lossless merge_cst with determinism & re-parse checks.
    run_merge_cst_and_verify(&s_base, &s_ours, &s_theirs, fmt, &merge_opts, true);

    // Raw RFC 6902 patch ops applied to structured CST doc across all 11 formats.
    if let Some(ref ops) = parsed_raw_patch {
        let _ = verify_cst_patch_determinism(&s_base, fmt, ops, edit_opts, false);
    }

    // 5. Fuzz O(N) primary-key columnar `diff_batches` / `diff_batches_with_options`.
    fuzz_diff_batches(&mut u, b0, b1);
});
