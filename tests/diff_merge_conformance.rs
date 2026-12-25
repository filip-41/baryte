//! Conformance, property, columnar, and lossless 3-way CST merge tests for `stury::ops::diff`.

#![cfg(all(
    feature = "ops-diff",
    feature = "__columnar",
    feature = "fmt-json",
    feature = "fmt-yaml",
    feature = "fmt-xml"
))]

use std::error::Error;

use stury::formats::json;
use stury::model::columnar::{
    BufferBacking, ColumnData, LogicalType, OwnedBatch, ScalarValue, StringView, ValidityBitmap,
    VectorBatch,
};
use stury::ops::diff::{
    ColumnarDiffOptions, ConflictKind, ConflictStrategy, DiffError, DiffOp, DiffOptions, DiffValue,
    MergeError, MergeOptions, MergeResult, PatchError, apply_patch_cst, apply_patch_scalar,
    apply_patch_to_session, apply_patch_value, diff_batches, diff_batches_with_options,
    diff_scalars, diff_tapes, diff_to_json_patch, diff_values, merge_cst, merge_values,
    parse_json_patch,
};
use stury::ops::edit::{EditOptions, EditSession, FormatId};

// ============================================================================
// Deterministic PRNG & random tree generator for round-trip property tests
// ============================================================================

struct Rng64(u64);

impl Rng64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn range(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

fn gen_value(rng: &mut Rng64, depth: usize, allow_nan: bool) -> DiffValue {
    let kind = if depth >= 3 {
        rng.range(6)
    } else {
        rng.range(8)
    };
    match kind {
        0 => DiffValue::Null,
        1 => DiffValue::Bool(rng.range(2) == 1),
        2 => DiffValue::Int((rng.range(41) as i64) - 20),
        3 => {
            if allow_nan && rng.range(8) == 0 {
                DiffValue::Float(f64::NAN)
            } else {
                let choices = [-0.0, 0.0, 1.5, -2.25, 3.75, 10.0];
                DiffValue::Float(choices[rng.range(choices.len())])
            }
        }
        4 | 5 => {
            let pool = ["alpha", "beta", "gamma", "a/b", "x~y", "", "héllo", "0"];
            DiffValue::String(pool[rng.range(pool.len())].to_owned())
        }
        6 => {
            let len = rng.range(6);
            let mut items = Vec::with_capacity(len);
            for _ in 0..len {
                items.push(gen_value(rng, depth + 1, allow_nan));
            }
            DiffValue::Array(items)
        }
        _ => {
            let keys = ["a", "b", "c", "d", "k/1", "t~0", "nested", "0"];
            let count = rng.range(5);
            let mut entries = Vec::with_capacity(count);
            for _ in 0..count {
                let k = keys[rng.range(keys.len())];
                if entries.iter().any(|(ek, _)| ek == k) {
                    continue;
                }
                entries.push((k.to_owned(), gen_value(rng, depth + 1, allow_nan)));
            }
            DiffValue::Object(entries)
        }
    }
}

fn parse_cst_value(bytes: &[u8], format: FormatId) -> DiffValue {
    let sess = EditSession::parse(bytes, format).expect("valid merged/patched document");
    let (tape, _, _) = sess.project_tape().expect("project tape");
    DiffValue::from_tape(&tape, 0)
}

// ============================================================================
// 1. Round-Trip Property Tests & Semantic/Cross-Format Diff
// ============================================================================

#[test]
fn round_trip_property_nested_values_and_rfc6902_json() {
    let mut rng = Rng64(0x9e37_79b9_7f4a_7c15);

    for case in 0..220 {
        let allow_nan = case % 5 == 0;
        let base = gen_value(&mut rng, 0, allow_nan);
        let target = gen_value(&mut rng, 0, allow_nan);

        for detect_moves in [true, false] {
            let opts = DiffOptions {
                detect_moves,
                ..DiffOptions::default()
            };
            let ops = diff_values(&base, &target, &opts).expect("diff_values");
            let patched = apply_patch_value(&base, &ops).expect("apply_patch_value");
            assert!(
                patched.semantically_eq(&target),
                "round-trip mismatch (case={case}, moves={detect_moves}):\nbase={base:?}\ntarget={target:?}\nops={ops:?}\npatched={patched:?}"
            );

            // Also verify ScalarValue round-trip.
            let base_sc = base.to_scalar();
            let target_sc = target.to_scalar();
            let ops_sc = diff_scalars(&base_sc, &target_sc, &opts).expect("diff_scalars");
            let patched_sc = apply_patch_scalar(&base_sc, &ops_sc).expect("apply_patch_scalar");
            assert!(
                DiffValue::from_scalar(&patched_sc).semantically_eq(&target),
                "ScalarValue round-trip mismatch at case={case}"
            );

            // Verify RFC 6902 JSON Patch serialization -> parse -> apply when finite.
            if !allow_nan {
                let json_patch = diff_to_json_patch(&ops).expect("serialize RFC 6902");
                let reparsed = parse_json_patch(json_patch.as_bytes()).expect("parse RFC 6902");
                let patched2 = apply_patch_value(&base, &reparsed).expect("apply reparsed patch");
                assert!(
                    patched2.semantically_eq(&target),
                    "RFC 6902 JSON round-trip mismatch at case={case}: {json_patch}"
                );
            }
        }
    }
}

#[test]
fn diff_special_values_null_nan_signed_zero_and_cross_numeric() {
    let opts = DiffOptions::default();

    // NaN == NaN -> empty diff.
    let nan = DiffValue::Float(f64::NAN);
    assert!(diff_values(&nan, &nan, &opts).unwrap().is_empty());

    // 1.0 -> NaN -> 1.0 round-trip.
    let one_f = DiffValue::Float(1.0);
    let to_nan = diff_values(&one_f, &nan, &opts).unwrap();
    assert_eq!(to_nan.len(), 1);
    assert!(
        apply_patch_value(&one_f, &to_nan)
            .unwrap()
            .semantically_eq(&nan)
    );

    let from_nan = diff_values(&nan, &one_f, &opts).unwrap();
    assert!(
        apply_patch_value(&nan, &from_nan)
            .unwrap()
            .semantically_eq(&one_f)
    );

    // -0.0 == +0.0 == Int(0) == UInt(0).
    let neg_zero = DiffValue::Float(-0.0);
    let pos_zero = DiffValue::Float(0.0);
    let int_zero = DiffValue::Int(0);
    let uint_zero = DiffValue::UInt(0);
    assert!(diff_values(&neg_zero, &pos_zero, &opts).unwrap().is_empty());
    assert!(diff_values(&neg_zero, &int_zero, &opts).unwrap().is_empty());
    assert!(
        diff_values(&int_zero, &uint_zero, &opts)
            .unwrap()
            .is_empty()
    );

    // Null -> object -> null.
    let obj = DiffValue::Object(vec![("k".into(), DiffValue::Null)]);
    let ops = diff_values(&DiffValue::Null, &obj, &opts).unwrap();
    assert!(
        apply_patch_value(&DiffValue::Null, &ops)
            .unwrap()
            .semantically_eq(&obj)
    );
    let ops_back = diff_values(&obj, &DiffValue::Null, &opts).unwrap();
    assert!(
        apply_patch_value(&obj, &ops_back)
            .unwrap()
            .semantically_eq(&DiffValue::Null)
    );

    // Strict JSON Patch refuses NaN serialization.
    assert!(matches!(
        diff_to_json_patch(&to_nan),
        Err(DiffError::UnspellableValue(_))
    ));
}

#[test]
fn diff_primary_key_object_array_matching_avoids_index_drift() {
    let make_row = |id: i64, name: &str, price: i64| {
        DiffValue::Object(vec![
            ("id".into(), DiffValue::Int(id)),
            ("name".into(), DiffValue::String(name.into())),
            ("price".into(), DiffValue::Int(price)),
        ])
    };
    let base = DiffValue::Object(vec![(
        "items".into(),
        DiffValue::Array(vec![
            make_row(1, "apple", 100),
            make_row(2, "banana", 200),
            make_row(3, "cherry", 300),
            make_row(4, "date", 400),
        ]),
    )]);
    // Delete id=2, reorder id=4 to front and change its price, edit id=1's price, add id=5.
    let target = DiffValue::Object(vec![(
        "items".into(),
        DiffValue::Array(vec![
            make_row(4, "date", 450),
            make_row(1, "apple", 110),
            make_row(3, "cherry", 300),
            make_row(5, "elderberry", 500),
        ]),
    )]);

    let opts = DiffOptions {
        array_key: Some("id"),
        detect_moves: true,
        ..DiffOptions::default()
    };
    let ops = diff_values(&base, &target, &opts).expect("keyed array diff");

    // Must emit targeted field-level replaces and move rather than replacing whole objects!
    assert!(
        ops.iter().any(|op| matches!(op, DiffOp::Move { .. })),
        "expected Move op for reordered keyed row, got: {ops:?}"
    );
    assert!(
        ops.iter()
            .any(|op| matches!(op, DiffOp::Replace { path, .. } if path.ends_with("/price"))),
        "expected field-level /price Replace, got: {ops:?}"
    );

    let patched = apply_patch_value(&base, &ops).expect("apply keyed patch");
    assert!(patched.semantically_eq(&target));
}

#[test]
fn diff_large_dense_array_patience_histogram_subquadratic() {
    // 600 elements with dense edits + reorders exceeding max_myers_edits (forces Patience/Histogram).
    let base_items: Vec<DiffValue> = (0..600).map(DiffValue::Int).collect();
    let mut target_items: Vec<DiffValue> = (0..600)
        .filter(|i| i % 5 != 0) // remove 120 items
        .map(|i| {
            if i % 7 == 0 {
                DiffValue::Int(i + 10_000) // modify ~85 items
            } else {
                DiffValue::Int(i)
            }
        })
        .collect();
    // Insert 80 new elements in the middle and reverse a slice.
    for k in 0..80 {
        target_items.insert(100 + k, DiffValue::Int(50_000 + k as i64));
    }
    target_items[250..310].reverse();

    let base = DiffValue::Array(base_items);
    let target = DiffValue::Array(target_items);
    let opts = DiffOptions {
        max_myers_edits: 32,
        detect_moves: true,
        ..DiffOptions::default()
    };
    let ops = diff_values(&base, &target, &opts).expect("large dense diff");
    let patched = apply_patch_value(&base, &ops).expect("apply large dense patch");
    assert!(patched.semantically_eq(&target));
}

#[test]
fn diff_cross_container_move_detection() {
    let payload = DiffValue::Object(vec![
        ("host".into(), DiffValue::String("db.internal".into())),
        ("port".into(), DiffValue::Int(5432)),
    ]);
    let base = DiffValue::Object(vec![
        ("old_db".into(), payload.clone()),
        ("keep".into(), DiffValue::Bool(true)),
    ]);
    let target = DiffValue::Object(vec![
        ("keep".into(), DiffValue::Bool(true)),
        ("primary_db".into(), payload),
    ]);

    let ops = diff_values(&base, &target, &DiffOptions::default()).unwrap();
    assert_eq!(
        ops,
        vec![DiffOp::Move {
            from: "/old_db".into(),
            path: "/primary_db".into(),
        }]
    );
    let patched = apply_patch_value(&base, &ops).unwrap();
    assert!(patched.semantically_eq(&target));
}

#[test]
fn diff_cross_format_json_and_yaml_tapes() {
    let json_bytes = br#"{"service":"api","port":8080,"tags":["v1","prod"],"debug":false}"#;
    let yaml_bytes =
        b"# service config\nservice: api\nport: 9090\ntags:\n  - v1\n  - staging\nretries: 3\n";

    let json_tape = json::build(json_bytes).expect("build json tape");
    let yaml_sess = EditSession::parse(yaml_bytes, FormatId::Yaml).expect("parse yaml cst");
    let (yaml_tape, _, _) = yaml_sess.project_tape().expect("project yaml tape");

    let ops = diff_tapes(&json_tape, &yaml_tape, &DiffOptions::default()).expect("cross diff");
    let json_val = DiffValue::from_tape(&json_tape, 0);
    let yaml_val = DiffValue::from_tape(&yaml_tape, 0);
    let patched = apply_patch_value(&json_val, &ops).expect("apply cross-format patch");
    assert!(patched.semantically_eq(&yaml_val));

    // Also lower the cross-format diff directly onto the JSON CST!
    let res = apply_patch_cst(json_bytes, FormatId::Json, &ops, EditOptions::default())
        .expect("apply cross-format patch to JSON CST");
    assert!(parse_cst_value(&res.bytes, FormatId::Json).semantically_eq(&yaml_val));
}

// ============================================================================
// 2. Atomic Semantic & Lossless CST Patch Application
// ============================================================================

#[test]
fn patch_application_is_atomic_and_handles_copy_test_and_errors() {
    let base = ScalarValue::Struct(vec![
        ("a".into(), ScalarValue::Int64(1)),
        (
            "b".into(),
            ScalarValue::List(vec![ScalarValue::Int64(10), ScalarValue::Int64(20)]),
        ),
    ]);

    // Valid copy + test + replace.
    let ok_ops = vec![
        DiffOp::Test {
            path: "/a".into(),
            value: DiffValue::Int(1),
        },
        DiffOp::Copy {
            from: "/b/1".into(),
            path: "/copied".into(),
        },
        DiffOp::Add {
            path: "/b/-".into(),
            value: DiffValue::Int(30),
        },
    ];
    let patched = apply_patch_scalar(&base, &ok_ops).expect("apply ok_ops");
    let expected = DiffValue::Object(vec![
        ("a".into(), DiffValue::Int(1)),
        (
            "b".into(),
            DiffValue::Array(vec![
                DiffValue::Int(10),
                DiffValue::Int(20),
                DiffValue::Int(30),
            ]),
        ),
        ("copied".into(), DiffValue::Int(20)),
    ]);
    assert!(DiffValue::from_scalar(&patched).semantically_eq(&expected));

    // Failing test rolls back CST session completely.
    let src = b"{\n  // keep comment\n  \"a\": 1,\n  \"b\": 2\n}\n";
    let mut sess = EditSession::parse(src, FormatId::Jsonc).unwrap();
    let bad_ops = vec![
        DiffOp::Replace {
            path: "/a".into(),
            old_value: None,
            value: DiffValue::Int(999),
        },
        DiffOp::Test {
            path: "/b".into(),
            value: DiffValue::Int(42), // fails!
        },
    ];
    let err = apply_patch_to_session(&mut sess, &bad_ops).unwrap_err();
    assert!(matches!(err, PatchError::TestFailed { .. }));
    let committed = sess.commit(EditOptions::default()).unwrap();
    assert_eq!(
        committed.bytes, src,
        "failed batch must leave CST session untouched"
    );

    // Reject move into own descendant and leading-zero index.
    let desc_err = apply_patch_value(
        &DiffValue::from_scalar(&base),
        &[DiffOp::Move {
            from: "/b".into(),
            path: "/b/0".into(),
        }],
    )
    .unwrap_err();
    assert!(matches!(desc_err, PatchError::InvalidTarget { .. }));

    let zero_err = apply_patch_value(
        &DiffValue::from_scalar(&base),
        &[DiffOp::Remove {
            path: "/b/01".into(),
        }],
    )
    .unwrap_err();
    assert!(matches!(zero_err, PatchError::IndexOutOfBounds { .. }));
}

#[test]
fn lossless_cst_patch_preserves_comments_in_jsonc_yaml_and_xml() {
    // JSONC
    let jsonc = br#"{
  // database settings
  "host": "localhost", // keep inline
  "port": 5432
}
"#;
    let ops = vec![
        DiffOp::Replace {
            path: "/port".into(),
            old_value: None,
            value: DiffValue::Int(5433),
        },
        DiffOp::Add {
            path: "/ssl".into(),
            value: DiffValue::Bool(true),
        },
    ];
    let res = apply_patch_cst(jsonc, FormatId::Jsonc, &ops, EditOptions::default()).unwrap();
    let text = core::str::from_utf8(&res.bytes).unwrap();
    assert!(
        text.contains("// database settings"),
        "lost head comment: {text}"
    );
    assert!(
        text.contains("// keep inline"),
        "lost inline comment: {text}"
    );
    assert!(text.contains("5433"), "missing updated port: {text}");
    assert!(text.contains("\"ssl\": true"), "missing added key: {text}");

    // YAML
    let yaml = b"# top banner\n\nhost: localhost # inline note\nport: 5432\n";
    let yres = apply_patch_cst(yaml, FormatId::Yaml, &ops, EditOptions::default()).unwrap();
    let ytext = core::str::from_utf8(&yres.bytes).unwrap();
    assert!(ytext.contains("# top banner"), "lost yaml banner: {ytext}");
    assert!(
        ytext.contains("# inline note"),
        "lost yaml inline comment: {ytext}"
    );
    assert!(ytext.contains("5433"), "missing updated port: {ytext}");
    assert!(
        ytext.contains("ssl: true"),
        "missing added yaml key: {ytext}"
    );

    // XML
    let xml = b"<?xml version=\"1.0\"?>\n<config>\n  <!-- network -->\n  <host env=\"dev\">localhost</host>\n  <port>5432</port>\n</config>\n";
    let xops = vec![
        DiffOp::Replace {
            path: "/config/port".into(),
            old_value: None,
            value: DiffValue::String("5433".into()),
        },
        DiffOp::Replace {
            path: "/config/host/@env".into(),
            old_value: None,
            value: DiffValue::String("prod".into()),
        },
    ];
    let xres = apply_patch_cst(xml, FormatId::Xml, &xops, EditOptions::default()).unwrap();
    let xtext = core::str::from_utf8(&xres.bytes).unwrap();
    assert!(
        xtext.contains("<!-- network -->"),
        "lost xml comment: {xtext}"
    );
    assert!(
        xtext.contains("env=\"prod\""),
        "missing xml attr update: {xtext}"
    );
    assert!(
        xtext.contains("<port>5433</port>"),
        "missing xml elem update: {xtext}"
    );
}

// ============================================================================
// 3. Columnar OwnedBatch Primary-Key Diff (10,000 rows)
// ============================================================================

fn build_test_batch(rows: &[(i64, &str, f64, Option<bool>)]) -> OwnedBatch {
    let mut batch = VectorBatch::new_with_schema(
        &[
            LogicalType::Int64,
            LogicalType::Utf8,
            LogicalType::Float64,
            LogicalType::Bool,
        ],
        rows.len(),
    );
    let mut blob = Vec::new();
    let mut offsets = Vec::with_capacity(rows.len());
    for &(_, s, _, _) in rows {
        let start = blob.len();
        blob.extend_from_slice(s.as_bytes());
        offsets.push((start, s.len()));
    }
    let backing = BufferBacking::from_vec(blob);
    let raw_blob = backing.as_slice().to_vec();

    if let ColumnData::FlatI64(v) = &mut batch.columns[0].data {
        for &(id, _, _, _) in rows {
            v.push(id);
        }
    }
    if let ColumnData::StringView { views, buffers } = &mut batch.columns[1].data {
        let bidx = buffers.push(backing);
        for &(start, len) in &offsets {
            let slice = &raw_blob[start..start + len];
            let sv = StringView::try_new_inline(slice)
                .unwrap_or_else(|| StringView::new_outline(slice, bidx, start as u32));
            views.push(sv);
        }
    }
    if let ColumnData::FlatF64(v) = &mut batch.columns[2].data {
        for &(_, _, score, _) in rows {
            v.push(score);
        }
    }
    let mut bm = ValidityBitmap::all_valid(rows.len());
    if let ColumnData::FlatBool(v) = &mut batch.columns[3].data {
        for (i, &(_, _, _, flag)) in rows.iter().enumerate() {
            match flag {
                Some(b) => v.push(u8::from(b)),
                None => {
                    v.push(0);
                    bm.set_null(i);
                }
            }
        }
    }
    if !bm.all_are_valid() {
        batch.columns[3].set_arrow_validity(Some(bm));
    }
    batch.raw_len = rows.len();
    batch.into_owned()
}

#[test]
fn columnar_diff_10k_rows_multi_batch_added_removed_modified_unchanged() {
    const N: usize = 10_000;
    const CHUNK: usize = 2_000;

    let mut left_names = Vec::with_capacity(N);
    let mut right_names = Vec::with_capacity(N);
    for i in 0..N {
        left_names.push(format!("user_payload_long_string_{i:05}"));
        right_names.push(if i % 100 == 1 {
            format!("user_payload_UPDATED_{i:05}")
        } else {
            format!("user_payload_long_string_{i:05}")
        });
    }

    let mut left_rows = Vec::with_capacity(N);
    for (i, name) in left_names.iter().enumerate() {
        let score = if i % 500 == 0 {
            f64::NAN
        } else if i == 42 {
            -0.0
        } else {
            (i as f64) * 0.5
        };
        let flag = if i % 10 == 0 { None } else { Some(i % 2 == 0) };
        left_rows.push((i as i64, name.as_str(), score, flag));
    }

    // Build right: remove rows 0..200, keep 200..N (with modifications), add 300 new rows.
    let added_names: Vec<String> = (N..N + 300)
        .map(|i| format!("brand_new_user_{i}"))
        .collect();
    let mut right_rows = Vec::with_capacity(N - 200 + 300);
    let mut expected_modified = 0usize;
    let mut expected_unchanged = 0usize;
    for (i, name) in right_names.iter().enumerate().skip(200) {
        let mut score = if i % 500 == 0 {
            f64::NAN
        } else if i == 42 {
            0.0
        } else {
            (i as f64) * 0.5
        };
        let mut flag = if i % 10 == 0 { None } else { Some(i % 2 == 0) };
        let name_changed = i % 100 == 1;
        let score_changed = i % 250 == 7;
        let flag_changed = i % 500 == 13;
        if score_changed {
            score += 99.0;
        }
        if flag_changed {
            flag = Some(true);
        }
        if name_changed || score_changed || flag_changed {
            expected_modified += 1;
        } else {
            expected_unchanged += 1;
        }
        right_rows.push((i as i64, name.as_str(), score, flag));
    }
    for (off, name) in added_names.iter().enumerate() {
        right_rows.push(((N + off) as i64, name.as_str(), 1.0, Some(true)));
    }

    let left_batches: Vec<OwnedBatch> = left_rows.chunks(CHUNK).map(build_test_batch).collect();
    let right_batches: Vec<OwnedBatch> = right_rows.chunks(CHUNK).map(build_test_batch).collect();

    let res = diff_batches(&left_batches, &right_batches, &[0]).expect("diff 10k batches");
    assert_eq!(res.removed.len(), 200);
    assert_eq!(res.removed[0], 0);
    assert_eq!(*res.removed.last().unwrap(), 199);
    assert_eq!(res.added.len(), 300);
    assert_eq!(res.added[0], N - 200);
    assert_eq!(res.modified.len(), expected_modified);
    assert_eq!(res.unchanged, expected_unchanged);

    // Spot-check exact changed columns on a modified row (i = 201 -> name changed -> col 1).
    let m201 = res
        .modified
        .iter()
        .find(|m| m.left_row == 201)
        .expect("row 201 modified");
    assert_eq!(m201.right_row, 1);
    assert_eq!(m201.changed_columns, vec![1]);

    // Spot-check duplicate-key rejection option & selection-vector support.
    let dup_batch = build_test_batch(&[(1, "a", 1.0, Some(true)), (1, "b", 2.0, Some(false))]);
    let dup_err = diff_batches_with_options(
        std::slice::from_ref(&dup_batch),
        std::slice::from_ref(&dup_batch),
        &[0],
        &ColumnarDiffOptions {
            reject_duplicate_keys: true,
            seed: 0,
        },
    )
    .unwrap_err();
    assert_eq!(dup_err, DiffError::DuplicateKey { row: 1 });

    // Selection vector filtering: keep only active rows.
    let mut sel_left = build_test_batch(&[
        (10, "x", 1.0, Some(true)),
        (20, "y", 2.0, Some(false)),
        (30, "z", 3.0, Some(true)),
    ]);
    sel_left.apply_selection(vec![0, 2]);
    let sel_right = build_test_batch(&[(10, "x", 1.0, Some(true)), (30, "z_mod", 3.0, Some(true))]);
    let sel_res = diff_batches(&[sel_left], &[sel_right], &[0]).unwrap();
    assert!(sel_res.added.is_empty());
    assert!(sel_res.removed.is_empty());
    assert_eq!(sel_res.unchanged, 1);
    assert_eq!(sel_res.modified.len(), 1);
    assert_eq!(sel_res.modified[0].left_row, 1);
    assert_eq!(sel_res.modified[0].changed_columns, vec![1]);
}

// ============================================================================
// 4. Guarded Semistructured 3-Way Lossless CST Merge (JSONC, YAML, XML)
// ============================================================================

#[test]
fn merge_jsonc_commutative_preserves_comments_and_auto_resolves_identical() {
    let base = br#"{
  // Application settings
  "name": "stury",
  "port": 8080, // default port
  "debug": false
}
"#;
    let ours = br#"{
  // Application settings
  "name": "stury-pro", // updated by ours
  "port": 8080, // default port
  "debug": true,
  "ours_only": 1
}
"#;
    let theirs = br#"{
  // Application settings
  "name": "stury",
  "port": 9090,
  "debug": true,
  "theirs_only": 2
}
"#;

    let res = merge_cst(
        base,
        ours,
        theirs,
        FormatId::Jsonc,
        &MergeOptions::default(),
    )
    .expect("clean commutative JSONC merge");
    let MergeResult::Clean(bytes) = res else {
        panic!("expected clean merge, got {res:?}");
    };
    let text = core::str::from_utf8(&bytes).unwrap();
    assert!(
        text.contains("// Application settings"),
        "banner comment lost: {text}"
    );
    assert!(
        text.contains("// updated by ours"),
        "ours inline comment lost: {text}"
    );
    assert!(
        text.contains("// default port"),
        "port inline comment lost: {text}"
    );

    let val = parse_cst_value(&bytes, FormatId::Jsonc);
    let expected = DiffValue::Object(vec![
        ("name".into(), DiffValue::String("stury-pro".into())),
        ("port".into(), DiffValue::Int(9090)),
        ("debug".into(), DiffValue::Bool(true)), // identical concurrent edit auto-resolved!
        ("ours_only".into(), DiffValue::Int(1)),
        ("theirs_only".into(), DiffValue::Int(2)),
    ]);
    assert!(
        val.semantically_eq(&expected),
        "merged value mismatch: {val:?}"
    );
}

#[test]
fn merge_jsonc_conflicts_strategies_and_git_markers() {
    let base = br#"{
  // keep me
  "host": "localhost",
  "port": 8080,
  "mode": "dev",
  "list": [1, 2, 3],
  "shape": {"a": 1}
}
"#;
    let ours = br#"{
  // keep me
  "host": "ours.local",
  "port": 8081,
  "mode": "dev",
  "list": [1, 2, 3, 4],
  "shape": "flattened"
}
"#;
    let theirs = br#"{
  // keep me
  "host": "theirs.local",
  "port": 8080,
  "mode": "prod",
  "list": [1, 9, 3],
  "shape": {"a": 2}
}
"#;

    // 1. Default Fail strategy reports exact conflict paths, kinds, and values.
    let res = merge_cst(
        base,
        ours,
        theirs,
        FormatId::Jsonc,
        &MergeOptions::default(),
    )
    .unwrap();
    let MergeResult::Conflicts { output, conflicts } = res else {
        panic!("expected conflicts");
    };
    assert_eq!(conflicts.len(), 3, "expected 3 conflicts: {conflicts:?}");
    let c_host = conflicts.iter().find(|c| c.path == "/host").unwrap();
    assert_eq!(c_host.kind, ConflictKind::ModifyModify);
    assert_eq!(c_host.base, Some(DiffValue::String("localhost".into())));
    assert_eq!(c_host.ours, Some(DiffValue::String("ours.local".into())));
    assert_eq!(
        c_host.theirs,
        Some(DiffValue::String("theirs.local".into()))
    );

    let c_list = conflicts.iter().find(|c| c.path == "/list").unwrap();
    assert_eq!(c_list.kind, ConflictKind::ArrayConcurrentEdit);

    let c_shape = conflicts.iter().find(|c| c.path == "/shape").unwrap();
    assert_eq!(c_shape.kind, ConflictKind::TypeChange);

    // Non-conflicting edit (/mode -> "prod") IS applied to output while preserving comment!
    let out_str = core::str::from_utf8(&output).unwrap();
    assert!(out_str.contains("// keep me"));
    assert!(out_str.contains("\"prod\""));

    // 2. Strategy::Ours resolves cleanly in favor of ours.
    let ours_res = merge_cst(
        base,
        ours,
        theirs,
        FormatId::Jsonc,
        &MergeOptions {
            strategy: ConflictStrategy::Ours,
            ..MergeOptions::default()
        },
    )
    .unwrap();
    let MergeResult::Clean(ours_bytes) = ours_res else {
        panic!("expected clean with Strategy::Ours");
    };
    let ours_val = parse_cst_value(&ours_bytes, FormatId::Jsonc);
    assert_eq!(
        ours_val.get_field("host"),
        Some(&DiffValue::String("ours.local".into()))
    );
    assert_eq!(
        ours_val.get_field("mode"),
        Some(&DiffValue::String("prod".into()))
    );

    // 3. Strategy::Theirs resolves cleanly in favor of theirs.
    let theirs_res = merge_cst(
        base,
        ours,
        theirs,
        FormatId::Jsonc,
        &MergeOptions {
            strategy: ConflictStrategy::Theirs,
            ..MergeOptions::default()
        },
    )
    .unwrap();
    let MergeResult::Clean(theirs_bytes) = theirs_res else {
        panic!("expected clean with Strategy::Theirs");
    };
    let theirs_val = parse_cst_value(&theirs_bytes, FormatId::Jsonc);
    assert_eq!(
        theirs_val.get_field("host"),
        Some(&DiffValue::String("theirs.local".into()))
    );
    assert_eq!(theirs_val.get_field("port"), Some(&DiffValue::Int(8081)));

    // 4. Strategy::Markers renders git-style conflict markers.
    let mark_res = merge_cst(
        base,
        ours,
        theirs,
        FormatId::Jsonc,
        &MergeOptions {
            strategy: ConflictStrategy::Markers,
            ..MergeOptions::default()
        },
    )
    .unwrap();
    let MergeResult::Conflicts {
        output: marked,
        conflicts: mconflicts,
    } = mark_res
    else {
        panic!("expected Conflicts with Strategy::Markers");
    };
    assert_eq!(mconflicts.len(), 3);
    let mtext = core::str::from_utf8(&marked).unwrap();
    assert!(
        mtext.contains("<<<<<<< ours (/host)"),
        "missing ours marker: {mtext}"
    );
    assert!(
        mtext.contains("======="),
        "missing separator marker: {mtext}"
    );
    assert!(
        mtext.contains(">>>>>>> theirs"),
        "missing theirs marker: {mtext}"
    );
}

#[test]
fn merge_keyed_array_merges_concurrent_row_edits_and_preserves_comments() {
    let base = br#"{
  "users": [
    // admin user
    {"id": 1, "name": "Alice", "role": "user"},
    {"id": 2, "name": "Bob", "role": "user"},
    {"id": 3, "name": "Carol", "role": "guest"}
  ]
}
"#;
    let ours = br#"{
  "users": [
    // admin user
    {"id": 1, "name": "Alice Smith", "role": "user"},
    {"id": 2, "name": "Bob", "role": "user"},
    {"id": 3, "name": "Carol", "role": "guest"}
  ]
}
"#;
    let theirs = br#"{
  "users": [
    {"id": 1, "name": "Alice", "role": "admin"},
    {"id": 3, "name": "Carol", "role": "guest"},
    {"id": 4, "name": "Dave", "role": "ops"}
  ]
}
"#;

    let opts = MergeOptions {
        array_key: Some("id"),
        ..MergeOptions::default()
    };
    let res = merge_cst(base, ours, theirs, FormatId::Jsonc, &opts).unwrap();
    let MergeResult::Clean(bytes) = res else {
        panic!("expected clean keyed-array merge, got {res:?}");
    };
    let text = core::str::from_utf8(&bytes).unwrap();
    assert!(
        text.contains("// admin user"),
        "lost comment on keyed row: {text}"
    );

    let val = parse_cst_value(&bytes, FormatId::Jsonc);
    let expected = DiffValue::Object(vec![(
        "users".into(),
        DiffValue::Array(vec![
            DiffValue::Object(vec![
                ("id".into(), DiffValue::Int(1)),
                ("name".into(), DiffValue::String("Alice Smith".into())),
                ("role".into(), DiffValue::String("admin".into())),
            ]),
            DiffValue::Object(vec![
                ("id".into(), DiffValue::Int(3)),
                ("name".into(), DiffValue::String("Carol".into())),
                ("role".into(), DiffValue::String("guest".into())),
            ]),
            DiffValue::Object(vec![
                ("id".into(), DiffValue::Int(4)),
                ("name".into(), DiffValue::String("Dave".into())),
                ("role".into(), DiffValue::String("ops".into())),
            ]),
        ]),
    )]);
    assert!(
        val.semantically_eq(&expected),
        "keyed merge mismatch: {val:?}"
    );
}

#[test]
fn merge_duplicate_key_guard_refuses_json_and_yaml_duplicates() {
    // JSON duplicate key (including escaped duplicate `\u0061` == `a`).
    let base = br#"{"a": 1, "b": 2}"#;
    let ours = br#"{"a": 1, "\u0061": 3, "b": 2}"#;
    let theirs = br#"{"a": 1, "b": 4}"#;
    let err = merge_cst(
        base,
        ours,
        theirs,
        FormatId::Jsonc,
        &MergeOptions::default(),
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            MergeError::DuplicateKey {
                revision: "ours",
                ref key,
                ..
            } if key == "a"
        ),
        "expected DuplicateKey guard error, got {err:?}"
    );

    // YAML duplicate key across plain & quoted spellings.
    let ybase = b"port: 80\nhost: a\n";
    let yours = b"port: 80\nhost: b\n";
    let ytheirs = b"port: 80\n\"port\": 443\nhost: a\n";
    let yerr = merge_cst(
        ybase,
        yours,
        ytheirs,
        FormatId::Yaml,
        &MergeOptions::default(),
    )
    .unwrap_err();
    assert!(
        matches!(
            yerr,
            MergeError::DuplicateKey {
                revision: "theirs",
                ref key,
                ..
            } if key == "port"
        ),
        "expected YAML DuplicateKey guard error, got {yerr:?}"
    );
}

#[test]
fn merge_yaml_preserves_comments_and_enforces_anchor_alias_guard() {
    // 1. Commutative YAML merge preserving banner, leading, and inline comments.
    let base = b"# Service manifest\n\n# network section\nhost: localhost # local bind\nport: 8080\nworkers: 2\n";
    let ours = b"# Service manifest\n\n# network section\nhost: 0.0.0.0 # updated bind\nport: 8080\nworkers: 4\n";
    let theirs = b"# Service manifest\n\n# network section\nhost: localhost\nport: 9090\nworkers: 4\ntls: true\n";

    let res = merge_cst(base, ours, theirs, FormatId::Yaml, &MergeOptions::default()).unwrap();
    let MergeResult::Clean(bytes) = res else {
        panic!("expected clean YAML merge, got {res:?}");
    };
    let text = core::str::from_utf8(&bytes).unwrap();
    assert!(text.contains("# Service manifest"), "lost banner: {text}");
    assert!(
        text.contains("# network section"),
        "lost head comment: {text}"
    );
    assert!(
        text.contains("# updated bind"),
        "lost inline comment: {text}"
    );
    let val = parse_cst_value(&bytes, FormatId::Yaml);
    assert_eq!(
        val.get_field("host"),
        Some(&DiffValue::String("0.0.0.0".into()))
    );
    assert_eq!(val.get_field("port"), Some(&DiffValue::Int(9090)));
    assert_eq!(val.get_field("workers"), Some(&DiffValue::Int(4)));
    assert_eq!(val.get_field("tls"), Some(&DiffValue::Bool(true)));

    // 2. YAML anchor/alias guard: mutating an anchored/aliased subtree is REFUSED!
    let anchor_base = b"defaults: &def\n  timeout: 30\nservice:\n  cfg: *def\nother: 1\n";
    let anchor_ours = b"defaults: &def\n  timeout: 30\nservice:\n  cfg: *def\nother: 2\n";
    let anchor_theirs_mut_alias =
        b"defaults: &def\n  timeout: 30\nservice:\n  cfg:\n    timeout: 60\nother: 1\n";

    let guard_err = merge_cst(
        anchor_base,
        anchor_ours,
        anchor_theirs_mut_alias,
        FormatId::Yaml,
        &MergeOptions::default(),
    )
    .unwrap_err();
    assert!(
        matches!(guard_err, MergeError::YamlAnchorGuard { .. }),
        "expected YamlAnchorGuard, got {guard_err:?}"
    );

    // 3. Unrelated sibling edit outside the anchored/aliased subtree succeeds & keeps &def/*def!
    let anchor_theirs_safe =
        b"defaults: &def\n  timeout: 30\nservice:\n  cfg: *def\nother: 1\nextra: ok\n";
    let safe_res = merge_cst(
        anchor_base,
        anchor_ours,
        anchor_theirs_safe,
        FormatId::Yaml,
        &MergeOptions::default(),
    )
    .unwrap();
    let MergeResult::Clean(safe_bytes) = safe_res else {
        panic!("expected clean merge for disjoint edit outside YAML anchor");
    };
    let safe_text = core::str::from_utf8(&safe_bytes).unwrap();
    assert!(safe_text.contains("&def"), "lost YAML anchor: {safe_text}");
    assert!(safe_text.contains("*def"), "lost YAML alias: {safe_text}");
    assert!(
        safe_text.contains("extra: ok"),
        "missing added key: {safe_text}"
    );
    assert!(
        safe_text.contains("other: 2"),
        "lost ours edit: {safe_text}"
    );
}

#[test]
fn merge_xml_commutative_element_and_attr_edits_preserve_comments() {
    let base = b"<?xml version=\"1.0\"?>\n<config env=\"dev\" region=\"us\">\n  <!-- service -->\n  <host>localhost</host>\n  <port>8080</port>\n</config>\n";
    let ours = b"<?xml version=\"1.0\"?>\n<config env=\"staging\" region=\"us\">\n  <!-- service -->\n  <host>api.internal</host>\n  <port>8080</port>\n</config>\n";
    let theirs = b"<?xml version=\"1.0\"?>\n<config env=\"dev\" region=\"eu\">\n  <!-- service -->\n  <host>localhost</host>\n  <port>9090</port>\n</config>\n";

    let res = merge_cst(base, ours, theirs, FormatId::Xml, &MergeOptions::default()).unwrap();
    let MergeResult::Clean(bytes) = res else {
        panic!("expected clean XML merge, got {res:?}");
    };
    let text = core::str::from_utf8(&bytes).unwrap();
    assert!(
        text.contains("<!-- service -->"),
        "lost xml comment: {text}"
    );
    assert!(text.contains("env=\"staging\""), "lost ours attr: {text}");
    assert!(
        text.contains("region=\"eu\""),
        "missing theirs attr: {text}"
    );
    assert!(
        text.contains("<host>api.internal</host>"),
        "lost ours elem: {text}"
    );
    assert!(
        text.contains("<port>9090</port>"),
        "missing theirs elem: {text}"
    );

    // Conflicting XML element edit reports exact path & values.
    let conflict_theirs = b"<?xml version=\"1.0\"?>\n<config env=\"dev\" region=\"us\">\n  <!-- service -->\n  <host>other.internal</host>\n  <port>8080</port>\n</config>\n";
    let cres = merge_cst(
        base,
        ours,
        conflict_theirs,
        FormatId::Xml,
        &MergeOptions::default(),
    )
    .unwrap();
    let MergeResult::Conflicts { conflicts, .. } = cres else {
        panic!("expected XML conflict");
    };
    assert_eq!(conflicts.len(), 1);
    assert_eq!(conflicts[0].path, "/config/host");
    assert_eq!(conflicts[0].kind, ConflictKind::ModifyModify);
    assert_eq!(
        conflicts[0].ours,
        Some(DiffValue::String("api.internal".into()))
    );
    assert_eq!(
        conflicts[0].theirs,
        Some(DiffValue::String("other.internal".into()))
    );
}

#[test]
fn merge_safety_laws_and_error_source_chains() {
    let base = br#"{"a": 1, "b": 2}"#;
    let rev = br#"{"a": 10, "b": 2}"#;
    let opts = MergeOptions::default();

    // Identity laws: merge(B, B, R) == R, merge(B, L, B) == L, merge(B, X, X) == X.
    assert_eq!(
        merge_cst(base, base, rev, FormatId::Json, &opts).unwrap(),
        MergeResult::Clean(rev.to_vec())
    );
    assert_eq!(
        merge_cst(base, rev, base, FormatId::Json, &opts).unwrap(),
        MergeResult::Clean(rev.to_vec())
    );
    assert_eq!(
        merge_cst(base, rev, rev, FormatId::Json, &opts).unwrap(),
        MergeResult::Clean(rev.to_vec())
    );

    // Semantic merge_values Delete/Modify & Add/Add.
    let bv = DiffValue::Object(vec![("x".into(), DiffValue::Int(1))]);
    let ov = DiffValue::Object(vec![("y".into(), DiffValue::Int(10))]);
    let tv = DiffValue::Object(vec![
        ("x".into(), DiffValue::Int(2)),
        ("y".into(), DiffValue::Int(20)),
    ]);
    let (_, conflicts) = merge_values(&bv, &ov, &tv, &opts).unwrap();
    assert_eq!(conflicts.len(), 2);
    assert!(
        conflicts
            .iter()
            .any(|c| c.path == "/x" && c.kind == ConflictKind::DeleteModify)
    );
    assert!(
        conflicts
            .iter()
            .any(|c| c.path == "/y" && c.kind == ConflictKind::AddAdd)
    );

    // Error::source() delegation checks.
    let pe = PatchError::CstEdit(stury::ops::edit::EditError::NotFound);
    assert!(pe.source().is_some());
    let me = MergeError::Patch(pe);
    assert!(me.source().is_some());
    let me2 = MergeError::CstEdit(stury::ops::edit::EditError::SyntaxError);
    assert!(me2.source().is_some());
}

#[test]
fn merge_yaml_anchor_definition_and_merge_key_guards_and_cst_moves() {
    // 1. Mutating an anchored definition itself (`defaults.timeout`) triggers YamlAnchorGuard!
    let anchor_base = b"defaults: &def\n  timeout: 30\nservice:\n  cfg: *def\nother: 1\n";
    let anchor_ours = b"defaults: &def\n  timeout: 30\nservice:\n  cfg: *def\nother: 2\n";
    let anchor_theirs_mut_def = b"defaults: &def\n  timeout: 45\nservice:\n  cfg: *def\nother: 1\n";
    let err = merge_cst(
        anchor_base,
        anchor_ours,
        anchor_theirs_mut_def,
        FormatId::Yaml,
        &MergeOptions::default(),
    )
    .unwrap_err();
    assert!(
        matches!(err, MergeError::YamlAnchorGuard { .. }),
        "expected YamlAnchorGuard when mutating anchor definition, got {err:?}"
    );

    // 2. Mutating a `<<` merge-key inherited field triggers YamlAnchorGuard!
    let mk_base = b"base: &b\n  retries: 3\napp:\n  <<: *b\n  name: web\n";
    let mk_ours = b"base: &b\n  retries: 3\napp:\n  <<: *b\n  name: api\n";
    let mk_theirs = b"base: &b\n  retries: 3\napp:\n  <<: *b\n  retries: 5\n  name: web\n";
    let mk_err = merge_cst(
        mk_base,
        mk_ours,
        mk_theirs,
        FormatId::Yaml,
        &MergeOptions::default(),
    )
    .unwrap_err();
    assert!(
        matches!(mk_err, MergeError::YamlAnchorGuard { .. }),
        "expected YamlAnchorGuard for merge-key mutation, got {mk_err:?}"
    );

    // 3. Lossless CST Move (same-object rename + array item reorder) preserves comments!
    let jsonc = br#"{
  // rename me
  "old_name": 42,
  "items": [
    // first item
    "a",
    // second item
    "b",
    "c"
  ]
}
"#;
    let move_ops = vec![
        DiffOp::Move {
            from: "/old_name".into(),
            path: "/new_name".into(),
        },
        DiffOp::Move {
            from: "/items/0".into(),
            path: "/items/2".into(),
        },
    ];
    let res = apply_patch_cst(jsonc, FormatId::Jsonc, &move_ops, EditOptions::default()).unwrap();
    let text = core::str::from_utf8(&res.bytes).unwrap();
    assert!(
        text.contains("// rename me"),
        "lost comment on renamed key: {text}"
    );
    assert!(
        text.contains("// first item"),
        "lost comment on moved array item: {text}"
    );
    let val = parse_cst_value(&res.bytes, FormatId::Jsonc);
    assert_eq!(val.get_field("new_name"), Some(&DiffValue::Int(42)));
    assert_eq!(val.get_field("old_name"), None);
    assert_eq!(
        val.get_field("items"),
        Some(&DiffValue::Array(vec![
            DiffValue::String("b".into()),
            DiffValue::String("c".into()),
            DiffValue::String("a".into()),
        ]))
    );
}

#[test]
fn columnar_diff_composite_keys_and_edge_cases() {
    let left = build_test_batch(&[
        (1, "us", 10.0, Some(true)),
        (1, "eu", 20.0, Some(false)),
        (2, "us", 30.0, Some(true)),
    ]);
    let right = build_test_batch(&[
        (1, "us", 10.0, Some(true)),
        (1, "eu", 25.0, Some(false)),
        (2, "ap", 40.0, Some(true)),
    ]);
    let res = diff_batches(&[left], &[right], &[0, 1]).unwrap();
    assert_eq!(res.unchanged, 1);
    assert_eq!(res.removed, vec![2]);
    assert_eq!(res.added, vec![2]);
    assert_eq!(res.modified.len(), 1);
    assert_eq!(res.modified[0].left_row, 1);
    assert_eq!(res.modified[0].right_row, 1);
    assert_eq!(res.modified[0].changed_columns, vec![2]);

    // Empty batches & invalid key column.
    let empty = diff_batches(&[], &[], &[0]).unwrap();
    assert!(empty.added.is_empty() && empty.removed.is_empty() && empty.modified.is_empty());
    assert!(matches!(
        diff_batches(&[], &[], &[]),
        Err(DiffError::InvalidColumn { .. })
    ));
}
