#![no_main]

use std::sync::Arc;

use libfuzzer_sys::fuzz_target;
use stury::engine::{
    BudgetPool, EngineError, hash_join_batches, sort_batches, sort_merge_join_batches,
};
use stury::host::{InlineExecutor, MemSpillIo, NeverCancel, SpillIo};
use stury::ir::{CmpMode, DynamicFilterPushdown, JoinKind, JoinSpec, SortKey};
use stury::model::columnar::{
    ColumnData, ColumnVector, LogicalType, OwnedBatch, ScalarValue, ValidityBitmap, VectorBatch,
};

fn build_two_key_batch(rows: &[(Option<i64>, Option<i64>, i64)]) -> OwnedBatch {
    let n = rows.len();
    let mut k0 = Vec::with_capacity(n);
    let mut k1 = Vec::with_capacity(n);
    let mut v = Vec::with_capacity(n);
    let mut bm0 = ValidityBitmap::all_valid(n);
    let mut bm1 = ValidityBitmap::all_valid(n);
    let (mut any0, mut any1) = (false, false);
    for (i, &(a, b, val)) in rows.iter().enumerate() {
        match a {
            Some(x) => k0.push(x),
            None => {
                k0.push(0);
                bm0.set_null(i);
                any0 = true;
            }
        }
        match b {
            Some(x) => k1.push(x),
            None => {
                k1.push(0);
                bm1.set_null(i);
                any1 = true;
            }
        }
        v.push(val);
    }
    VectorBatch {
        columns: vec![
            ColumnVector::with_validity(
                LogicalType::Int64,
                ColumnData::FlatI64(k0),
                any0.then_some(bm0),
            ),
            ColumnVector::with_validity(
                LogicalType::Int64,
                ColumnData::FlatI64(k1),
                any1.then_some(bm1),
            ),
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(v)),
        ],
        sel: None,
        raw_len: n,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    }
}

fn collect_sorted_rows(
    batches: &[OwnedBatch],
    kind: JoinKind,
    n_keys: usize,
) -> Vec<Vec<ScalarValue>> {
    let mut rows = Vec::new();
    for b in batches {
        for r in 0..b.len() {
            rows.push(
                b.columns
                    .iter()
                    .map(|c| c.slice_row_typed_scalar(r))
                    .collect::<Vec<_>>(),
            );
        }
    }
    normalize_and_sort_rows(&mut rows, kind, n_keys);
    rows
}

fn normalize_and_sort_rows(rows: &mut [Vec<ScalarValue>], kind: JoinKind, n_keys: usize) {
    // Delim joins keep one arbitrary representative row per distinct key on the deduplicated
    // side; mask that side's non-key payload columns so unstable sort / partition order does not
    // affect parity checks while keeping all keys and non-deduplicated payloads exact.
    if kind == JoinKind::LeftDelim {
        for r in rows.iter_mut() {
            for col in &mut r[n_keys..3] {
                *col = ScalarValue::Null;
            }
        }
    } else if kind == JoinKind::RightDelim {
        for r in rows.iter_mut() {
            for col in &mut r[3 + n_keys..6] {
                *col = ScalarValue::Null;
            }
        }
    }
    rows.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));
}

fn key_eq(a: Option<i64>, b: Option<i64>, null_eq: bool) -> Option<bool> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x == y),
        (None, None) => {
            if null_eq {
                Some(true)
            } else {
                None
            }
        }
        _ => {
            if null_eq {
                Some(false)
            } else {
                None
            }
        }
    }
}

fn row_pair_match(
    l: (Option<i64>, Option<i64>, i64),
    r: (Option<i64>, Option<i64>, i64),
    n_keys: usize,
    null_eq: &[bool],
) -> Option<bool> {
    let mut any_unknown = false;
    let pairs = [(l.0, r.0), (l.1, r.1)];
    for i in 0..n_keys {
        match key_eq(pairs[i].0, pairs[i].1, null_eq[i]) {
            Some(false) => return Some(false),
            None => any_unknown = true,
            Some(true) => {}
        }
    }
    if any_unknown { None } else { Some(true) }
}

fn to_scalar(v: Option<i64>) -> ScalarValue {
    v.map_or(ScalarValue::Null, ScalarValue::Int64)
}

fn reference_nested_loop(
    left: &[(Option<i64>, Option<i64>, i64)],
    right: &[(Option<i64>, Option<i64>, i64)],
    kind: JoinKind,
    n_keys: usize,
    null_eq: &[bool],
) -> Result<Vec<Vec<ScalarValue>>, ()> {
    let mut out = Vec::new();
    let mut right_matched = vec![false; right.len()];
    let mut seen_left: Vec<(Option<i64>, Option<i64>)> = Vec::new();
    let mut eff_right: Vec<(Option<i64>, Option<i64>, i64)> = right.to_vec();
    if kind == JoinKind::RightDelim {
        let mut deduped = Vec::new();
        for &r in right {
            let exists = deduped
                .iter()
                .any(|&prev| row_pair_match(prev, r, n_keys, null_eq) == Some(true));
            if !exists {
                deduped.push(r);
            }
        }
        eff_right = deduped;
        right_matched = vec![false; eff_right.len()];
    }

    for &l in left {
        if kind == JoinKind::LeftDelim {
            let k = (l.0, if n_keys > 1 { l.1 } else { None });
            if seen_left.contains(&k) {
                continue;
            }
            seen_left.push(k);
        }
        let mut matches = Vec::new();
        let mut saw_unknown = false;
        for (ri, &r) in eff_right.iter().enumerate() {
            match row_pair_match(l, r, n_keys, null_eq) {
                Some(true) => matches.push(ri),
                None => saw_unknown = true,
                Some(false) => {}
            }
        }
        let l_cols = vec![to_scalar(l.0), to_scalar(l.1), ScalarValue::Int64(l.2)];
        match kind {
            JoinKind::Semi => {
                if !matches.is_empty() {
                    out.push(l_cols);
                }
            }
            JoinKind::Anti => {
                if matches.is_empty() {
                    out.push(l_cols);
                }
            }
            JoinKind::Mark => {
                let mut row = l_cols;
                let mark = if !matches.is_empty() {
                    ScalarValue::Bool(true)
                } else if saw_unknown {
                    ScalarValue::Null
                } else {
                    ScalarValue::Bool(false)
                };
                row.push(mark);
                out.push(row);
            }
            JoinKind::Single => {
                if matches.len() > 1 {
                    return Err(());
                }
                let mut row = l_cols;
                if let Some(&ri) = matches.first() {
                    let r = eff_right[ri];
                    row.extend([to_scalar(r.0), to_scalar(r.1), ScalarValue::Int64(r.2)]);
                } else {
                    row.extend([ScalarValue::Null, ScalarValue::Null, ScalarValue::Null]);
                }
                out.push(row);
            }
            JoinKind::Inner
            | JoinKind::Left
            | JoinKind::Right
            | JoinKind::Full
            | JoinKind::LeftDelim
            | JoinKind::RightDelim => {
                if matches.is_empty() {
                    if matches!(kind, JoinKind::Left | JoinKind::Full) {
                        let mut row = l_cols;
                        row.extend([ScalarValue::Null, ScalarValue::Null, ScalarValue::Null]);
                        out.push(row);
                    }
                } else {
                    for &ri in &matches {
                        right_matched[ri] = true;
                        let r = eff_right[ri];
                        let mut row = l_cols.clone();
                        row.extend([to_scalar(r.0), to_scalar(r.1), ScalarValue::Int64(r.2)]);
                        out.push(row);
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    if matches!(kind, JoinKind::Right | JoinKind::Full) {
        for (ri, &matched) in right_matched.iter().enumerate() {
            if !matched {
                let r = eff_right[ri];
                out.push(vec![
                    ScalarValue::Null,
                    ScalarValue::Null,
                    ScalarValue::Null,
                    to_scalar(r.0),
                    to_scalar(r.1),
                    ScalarValue::Int64(r.2),
                ]);
            }
        }
    }
    normalize_and_sort_rows(&mut out, kind, n_keys);
    Ok(out)
}

fuzz_target!(|data: &[u8]| {
    if data.len() < 4 {
        return;
    }
    let kind = match data[0] % 10 {
        0 => JoinKind::Inner,
        1 => JoinKind::Left,
        2 => JoinKind::Right,
        3 => JoinKind::Full,
        4 => JoinKind::Semi,
        5 => JoinKind::Anti,
        6 => JoinKind::Mark,
        7 => JoinKind::Single,
        8 => JoinKind::LeftDelim,
        _ => JoinKind::RightDelim,
    };
    let n_keys = if (data[1] & 1) == 0 { 1 } else { 2 };
    let default_neq = matches!(kind, JoinKind::LeftDelim | JoinKind::RightDelim);
    let null_eq = if default_neq {
        vec![true; n_keys]
    } else {
        vec![(data[1] & 2) != 0, (data[1] & 4) != 0][..n_keys].to_vec()
    };
    let enable_df = (data[1] & 8) != 0;
    let tight_spill = (data[1] & 16) != 0;
    let domain = ((data[2] % 12) + 2) as i64;
    let n_left = (data[3] % 48) as usize;
    let rest = &data[4..];

    let decode_key = |b: u8| -> Option<i64> {
        if b.is_multiple_of(7) {
            None
        } else {
            Some((b as i64) % domain - domain / 2)
        }
    };

    let mut left_rows = Vec::with_capacity(n_left);
    let mut right_rows = Vec::new();
    for (idx, chunk) in rest.chunks(2).enumerate() {
        let a = decode_key(chunk[0]);
        let b = decode_key(*chunk.get(1).unwrap_or(&chunk[0]));
        if left_rows.len() < n_left {
            left_rows.push((a, b, idx as i64));
        } else if right_rows.len() < 64 {
            right_rows.push((a, b, 1000 + idx as i64));
        }
    }

    let schema = [LogicalType::Int64, LogicalType::Int64, LogicalType::Int64];
    let lb = build_two_key_batch(&left_rows);
    let rb = build_two_key_batch(&right_rows);
    let keys: Vec<usize> = (0..n_keys).collect();
    let spec = JoinSpec::new(kind, keys.clone(), keys.clone())
        .with_null_eq(null_eq.clone())
        .with_dynamic_filter(DynamicFilterPushdown {
            enabled: enable_df,
            high_penalty_pushdown: (data[1] & 32) != 0,
        });

    let expected = reference_nested_loop(&left_rows, &right_rows, kind, n_keys, &null_eq);

    // 1. In-memory hash join parity against nested-loop oracle.
    let mem_pool = BudgetPool::new(usize::MAX, None);
    let actual = hash_join_batches(
        std::slice::from_ref(&lb),
        &schema,
        std::slice::from_ref(&rb),
        &schema,
        &spec,
        &mem_pool,
        0x1234_5678,
        &InlineExecutor,
        &NeverCancel,
    );
    match (expected.as_ref(), actual) {
        (Err(()), Err(EngineError::CardinalityViolation(_))) => {}
        (Ok(exp), Ok((batches, _))) => {
            assert_eq!(
                collect_sorted_rows(&batches, kind, n_keys),
                *exp,
                "hash_join mismatch for {kind:?}"
            );
        }
        (exp, act) => panic!("unexpected result parity: exp={exp:?}, act={act:?}"),
    }

    // 2. Grace spill parity under tight BudgetPool (when spillable).
    if tight_spill && !(kind == JoinKind::Mark && n_keys > 1) {
        let spill_io = Arc::new(MemSpillIo::new(64 * 1024 * 1024));
        let tight_pool = BudgetPool::new(4096, Some(Arc::clone(&spill_io) as Arc<dyn SpillIo>));
        let spilled = hash_join_batches(
            std::slice::from_ref(&lb),
            &schema,
            std::slice::from_ref(&rb),
            &schema,
            &spec,
            &tight_pool,
            0x1234_5678,
            &InlineExecutor,
            &NeverCancel,
        );
        match (expected.as_ref(), spilled) {
            (Err(()), Err(EngineError::CardinalityViolation(_))) => {}
            (Ok(exp), Ok((batches, _))) => {
                assert_eq!(
                    collect_sorted_rows(&batches, kind, n_keys),
                    *exp,
                    "grace_spill mismatch for {kind:?}"
                );
            }
            (_, Err(EngineError::OutOfMemory)) => {}
            (exp, act) => panic!("unexpected spill parity: exp={exp:?}, act={act:?}"),
        }
        assert_eq!(spill_io.spill_bytes(), 0, "spill handle leaked");
    }

    // 3. Streaming SortMergeJoin parity for sorted inputs (single-key or non-Mark).
    if kind != JoinKind::Mark {
        let sort_keys: Vec<SortKey> = (0..n_keys).map(SortKey::asc).collect();
        let ls = sort_batches(
            &[lb],
            &sort_keys,
            CmpMode::Sql3vl,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let rs = sort_batches(
            &[rb],
            &sort_keys,
            CmpMode::Sql3vl,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let smj = sort_merge_join_batches(&ls, &schema, &rs, &schema, &spec, &NeverCancel);
        match (expected.as_ref(), smj) {
            (Err(()), Err(EngineError::CardinalityViolation(_))) => {}
            (Ok(exp), Ok(batches)) => {
                assert_eq!(
                    collect_sorted_rows(&batches, kind, n_keys),
                    *exp,
                    "sort_merge_join mismatch for {kind:?}"
                );
            }
            (exp, act) => panic!("unexpected sort_merge_join parity: exp={exp:?}, act={act:?}"),
        }
    }
});
