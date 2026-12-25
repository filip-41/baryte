//! Unconditional integration conformance suite covering:
//! - All 10 join kinds (`Inner`, `Left`, `Right`, `Full`, `Semi`, `Anti`, 3VL `Mark`, `Single`,
//!   `LeftDelim`, `RightDelim`), `PerfectArrayTable` vs `UnchainedTable`, `SortMergeJoin`,
//!   95%-skew Grace `ProbeAndSpill` under tight `BudgetPool`, and `PipelineGraph` DAG execution.
//! - 4-tier `DynamicFilter` pushdown parity over Parquet (RowGroup/PageIndex/dictionary/
//!   tautological `Between`/late materialization) and CSV (raw-slice pre-parse pushdown).
//! - UltraLogLog, KLL (`K=200`), and DDSketch (`alpha=0.01`) streaming sketches (ungrouped,
//!   grouped, parallel merge, external spill serialization).
//! - `ROLLUP` / `CUBE` / `GROUPING SETS` + `GROUPING(...)` bitmasks.
//! - Advanced window frames (`GROUPS`, `EXCLUDE CURRENT ROW`/`GROUP`/`TIES`, `IGNORE NULLS` on
//!   `FIRST_VALUE`/`LAST_VALUE`/`NTH_VALUE`/`LAG`/`LEAD`, and `INTERVAL` `RANGE` offsets).

#![cfg(all(
    feature = "std",
    feature = "engine-vec",
    feature = "fmt-csv",
    feature = "fmt-parquet"
))]

use std::sync::Arc;

use stury::engine::{
    BatchSliceSource, BudgetPool, EngineConfig, EngineError, HashJoinBuildSink, HashJoinProbeOp,
    HashJoinRightEmitSource, JoinBuildArtifact, JoinTableKind, LimitSink, PipelineGraph,
    PipelineStage, Sink, aggregate_batches, eval_window, hash_join_batches, sort_batches,
    sort_merge_join_batches,
};
use stury::formats::csv::{CsvOptions, CsvSchema, CsvSource, sniff_csv};
use stury::formats::parquet::{ParquetReadOptions, ParquetSource};
use stury::host::{
    InlineExecutor, MemSpillIo, MonotonicClock, NeverCancel, OwnedReadAt, ReadAt, SpillIo,
    ThreadPoolExecutor,
};
use stury::ir::{
    AggOp, AggregateSpec, BinaryOp, CmpMode, ColId, DynamicFilterPushdown, ExprArena, FrameBound,
    FrameExclude, FrameInterval, FrameKind, JoinKind, JoinSpec, NullTreatment, SortKey,
    WindowFrame, WindowOp, WindowSpec,
};
use stury::model::columnar::{
    BATCH_SIZE, ColumnData, ColumnVector, DynamicFilter, DynamicFilterConfig, DynamicFilterSlot,
    DynamicFilterTier, LogicalType, OwnedBatch, PredicateOp, ScalarValue, ScanPredicate,
    SelectivityGate, StringView, TimeUnit, ValidityBitmap, VectorBatch,
};

fn make_i64_pair_batch(rows: &[(Option<i64>, i64)]) -> OwnedBatch {
    let n = rows.len();
    let mut keys = Vec::with_capacity(n);
    let mut vals = Vec::with_capacity(n);
    let mut bm = ValidityBitmap::all_valid(n);
    let mut any_null = false;
    for (i, &(k, v)) in rows.iter().enumerate() {
        match k {
            Some(x) => keys.push(x),
            None => {
                keys.push(0);
                bm.set_null(i);
                any_null = true;
            }
        }
        vals.push(v);
    }
    VectorBatch {
        columns: vec![
            ColumnVector::with_validity(
                LogicalType::Int64,
                ColumnData::FlatI64(keys),
                any_null.then_some(bm),
            ),
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vals)),
        ],
        sel: None,
        raw_len: n,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    }
}

fn make_two_key_batch(rows: &[(Option<i64>, Option<i64>, i64)]) -> OwnedBatch {
    let n = rows.len();
    let (mut k0, mut k1, mut vals) = (
        Vec::with_capacity(n),
        Vec::with_capacity(n),
        Vec::with_capacity(n),
    );
    let (mut bm0, mut bm1) = (ValidityBitmap::all_valid(n), ValidityBitmap::all_valid(n));
    let (mut any0, mut any1) = (false, false);
    for (i, &(a, b, v)) in rows.iter().enumerate() {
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
        vals.push(v);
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
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vals)),
        ],
        sel: None,
        raw_len: n,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    }
}

fn collect_rows(batches: &[OwnedBatch]) -> Vec<Vec<ScalarValue>> {
    let mut out = Vec::new();
    for b in batches {
        for r in 0..b.len() {
            out.push(
                b.columns
                    .iter()
                    .map(|c| c.slice_row_typed_scalar(r))
                    .collect(),
            );
        }
    }
    out
}

fn collect_rows_sorted(batches: &[OwnedBatch]) -> Vec<Vec<ScalarValue>> {
    let mut rows = collect_rows(batches);
    rows.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));
    rows
}

fn ref_nested_loop_single_key(
    left: &[(Option<i64>, i64)],
    right: &[(Option<i64>, i64)],
    kind: JoinKind,
    null_eq: bool,
) -> Result<Vec<Vec<ScalarValue>>, ()> {
    let sc = |o: Option<i64>| o.map_or(ScalarValue::Null, ScalarValue::Int64);
    let mut eff_right = right.to_vec();
    if kind == JoinKind::RightDelim {
        let mut d = Vec::new();
        for &r in right {
            if !d.iter().any(|&(pk, _)| pk == r.0) {
                d.push(r);
            }
        }
        eff_right = d;
    }
    let mut r_matched = vec![false; eff_right.len()];
    let mut seen_l = Vec::new();
    let mut out = Vec::new();

    for &(lk, lv) in left {
        if kind == JoinKind::LeftDelim {
            if seen_l.contains(&lk) {
                continue;
            }
            seen_l.push(lk);
        }
        let mut hits = Vec::new();
        let mut unknown = false;
        for (ri, &(rk, _)) in eff_right.iter().enumerate() {
            match (lk, rk) {
                (Some(a), Some(b)) if a == b => hits.push(ri),
                (None, None) if null_eq => hits.push(ri),
                (None, _) | (_, None) if !null_eq => unknown = true,
                _ => {}
            }
        }
        match kind {
            JoinKind::Semi => {
                if !hits.is_empty() {
                    out.push(vec![sc(lk), ScalarValue::Int64(lv)]);
                }
            }
            JoinKind::Anti => {
                if hits.is_empty() {
                    out.push(vec![sc(lk), ScalarValue::Int64(lv)]);
                }
            }
            JoinKind::Mark => {
                let mark = if !hits.is_empty() {
                    ScalarValue::Bool(true)
                } else if unknown {
                    ScalarValue::Null
                } else {
                    ScalarValue::Bool(false)
                };
                out.push(vec![sc(lk), ScalarValue::Int64(lv), mark]);
            }
            JoinKind::Single => {
                if hits.len() > 1 {
                    return Err(());
                }
                if let Some(&ri) = hits.first() {
                    out.push(vec![
                        sc(lk),
                        ScalarValue::Int64(lv),
                        sc(eff_right[ri].0),
                        ScalarValue::Int64(eff_right[ri].1),
                    ]);
                } else {
                    out.push(vec![
                        sc(lk),
                        ScalarValue::Int64(lv),
                        ScalarValue::Null,
                        ScalarValue::Null,
                    ]);
                }
            }
            _ => {
                if hits.is_empty() {
                    if matches!(kind, JoinKind::Left | JoinKind::Full) {
                        out.push(vec![
                            sc(lk),
                            ScalarValue::Int64(lv),
                            ScalarValue::Null,
                            ScalarValue::Null,
                        ]);
                    }
                } else {
                    for &ri in &hits {
                        r_matched[ri] = true;
                        out.push(vec![
                            sc(lk),
                            ScalarValue::Int64(lv),
                            sc(eff_right[ri].0),
                            ScalarValue::Int64(eff_right[ri].1),
                        ]);
                    }
                }
            }
        }
    }
    if matches!(kind, JoinKind::Right | JoinKind::Full) {
        for (ri, &m) in r_matched.iter().enumerate() {
            if !m {
                out.push(vec![
                    ScalarValue::Null,
                    ScalarValue::Null,
                    sc(eff_right[ri].0),
                    ScalarValue::Int64(eff_right[ri].1),
                ]);
            }
        }
    }
    out.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));
    Ok(out)
}

// ============================================================================
// 1. All 10 Join Kinds + PerfectArray vs Unchained + SortMergeJoin Parity
// ============================================================================

#[test]
fn all_ten_join_kinds_match_reference_and_sort_merge_join() {
    let left_rows = vec![
        (Some(1), 10),
        (Some(2), 20),
        (Some(2), 21),
        (Some(3), 30),
        (Some(4), 40),
        (None, 99),
        (None, 100),
    ];
    let right_rows = vec![
        (Some(2), 200),
        (Some(2), 201),
        (Some(3), 300),
        (Some(5), 500),
        (None, 900),
    ];
    let schema = [LogicalType::Int64, LogicalType::Int64];
    let lb = make_i64_pair_batch(&left_rows);
    let rb = make_i64_pair_batch(&right_rows);
    let pool = BudgetPool::new(usize::MAX, None);

    let ls = sort_batches(
        std::slice::from_ref(&lb),
        &[SortKey::asc(0)],
        CmpMode::Sql3vl,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let rs = sort_batches(
        std::slice::from_ref(&rb),
        &[SortKey::asc(0)],
        CmpMode::Sql3vl,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();

    for kind in [
        JoinKind::Inner,
        JoinKind::Left,
        JoinKind::Right,
        JoinKind::Full,
        JoinKind::Semi,
        JoinKind::Anti,
        JoinKind::Mark,
        JoinKind::Single,
        JoinKind::LeftDelim,
        JoinKind::RightDelim,
    ] {
        let null_eq = matches!(kind, JoinKind::LeftDelim | JoinKind::RightDelim);
        let spec = JoinSpec::new(kind, vec![0], vec![0])
            .with_null_eq(vec![null_eq])
            .with_dynamic_filter(DynamicFilterPushdown {
                enabled: true,
                high_penalty_pushdown: false,
            });
        let expected = ref_nested_loop_single_key(&left_rows, &right_rows, kind, null_eq);
        let hj = hash_join_batches(
            std::slice::from_ref(&lb),
            &schema,
            std::slice::from_ref(&rb),
            &schema,
            &spec,
            &pool,
            42,
            &InlineExecutor,
            &NeverCancel,
        );
        match (expected.as_ref(), hj) {
            (Err(()), Err(EngineError::CardinalityViolation(_))) => {}
            (Ok(exp), Ok((batches, _))) => {
                assert_eq!(
                    collect_rows_sorted(&batches),
                    *exp,
                    "hash_join failed for {kind:?}"
                );
            }
            (exp, act) => panic!("hash_join mismatch for {kind:?}: exp={exp:?} act={act:?}"),
        }

        if kind != JoinKind::Mark {
            let smj = sort_merge_join_batches(&ls, &schema, &rs, &schema, &spec, &NeverCancel);
            match (expected.as_ref(), smj) {
                (Err(()), Err(EngineError::CardinalityViolation(_))) => {}
                (Ok(exp), Ok(batches)) => {
                    assert_eq!(
                        collect_rows_sorted(&batches),
                        *exp,
                        "sort_merge_join failed for {kind:?}"
                    );
                }
                (exp, act) => panic!("smj mismatch for {kind:?}: exp={exp:?} act={act:?}"),
            }
        }
    }

    // Verify `Single` succeeds cleanly when build keys are unique (0 or 1 match per probe row).
    let unique_right = make_i64_pair_batch(&[(Some(2), 200), (Some(3), 300)]);
    let single_spec = JoinSpec::new(JoinKind::Single, vec![0], vec![0]);
    let (single_out, _) = hash_join_batches(
        &[lb],
        &schema,
        &[unique_right],
        &schema,
        &single_spec,
        &pool,
        7,
        &InlineExecutor,
        &NeverCancel,
    )
    .expect("unique Single join succeeds");
    assert_eq!(collect_rows(&single_out).len(), left_rows.len());
}

#[test]
fn multi_key_mark_join_3vl_with_partial_nulls_and_residual_predicate() {
    let schema = [LogicalType::Int64, LogicalType::Int64, LogicalType::Int64];
    // (a, b, payload)
    let left = make_two_key_batch(&[
        (Some(1), Some(10), 100), // exact match on (1, 10) -> TRUE
        (Some(1), None, 101),     // matches build (1, 10) on col 0, NULL on col 1 -> NULL
        (Some(2), None, 102),     // build has (2, 20) -> matches col 0 -> NULL
        (Some(9), None, 103),     // build has NO row with col0==9 or col0==NULL -> FALSE
        (Some(3), Some(30), 104), // build has (3, NULL) -> matches col 0, build col 1 NULL -> NULL
        (Some(4), Some(40), 105), // build has (4, 99) -> definite FALSE on col 1 -> FALSE
    ]);
    let right = make_two_key_batch(&[
        (Some(1), Some(10), 1),
        (Some(2), Some(20), 2),
        (Some(3), None, 3),
        (Some(4), Some(99), 4),
    ]);
    let pool = BudgetPool::new(usize::MAX, None);
    let spec = JoinSpec::new(JoinKind::Mark, vec![0, 1], vec![0, 1]);
    let (out, _) = hash_join_batches(
        &[left],
        &schema,
        &[right],
        &schema,
        &spec,
        &pool,
        99,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let rows = collect_rows(&out);
    let marks: Vec<ScalarValue> = rows.iter().map(|r| r[3].clone()).collect();
    assert_eq!(
        marks,
        vec![
            ScalarValue::Bool(true),
            ScalarValue::Null,
            ScalarValue::Null,
            ScalarValue::Bool(false),
            ScalarValue::Null,
            ScalarValue::Bool(false),
        ]
    );

    // Residual predicate test: inner join on key 0 AND left.val (col 1) < right.val (col 3).
    let s2 = [LogicalType::Int64, LogicalType::Int64];
    let l2 = make_i64_pair_batch(&[(Some(1), 50), (Some(1), 150)]);
    let r2 = make_i64_pair_batch(&[(Some(1), 100)]);
    let mut ra = ExprArena::new();
    let (rc1, rc3) = (ra.col(ColId(1)), ra.col(ColId(3)));
    let rid = ra.binary(BinaryOp::Lt, rc1, rc3);
    let res_spec = JoinSpec::new(JoinKind::Inner, vec![0], vec![0]).with_residual_arena(ra, rid);
    let (res_out, _) = hash_join_batches(
        &[l2],
        &s2,
        &[r2],
        &s2,
        &res_spec,
        &pool,
        11,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let rrows = collect_rows(&res_out);
    assert_eq!(rrows.len(), 1);
    assert_eq!(rrows[0][1], ScalarValue::Int64(50));
}

#[test]
fn perfect_array_vs_unchained_table_selection_and_parity() {
    let schema = [LogicalType::Int64, LogicalType::Int64];
    let pool = BudgetPool::new(usize::MAX, None);
    let spec = JoinSpec::new(JoinKind::Inner, vec![0], vec![0]);

    // Dense span (0..500) -> PerfectArrayTable.
    let dense_build = make_i64_pair_batch(&(0..500).map(|i| (Some(i), i * 10)).collect::<Vec<_>>());
    let art_dense = JoinBuildArtifact::build_from_batches(
        std::slice::from_ref(&dense_build),
        &schema,
        &spec,
        17,
        &pool,
        Some(&InlineExecutor),
    )
    .unwrap();
    assert_eq!(art_dense.table_kind(), JoinTableKind::PerfectArray);

    // Sparse span (> 1_048_576) -> UnchainedTable.
    let sparse_build = make_i64_pair_batch(
        &(0..500)
            .map(|i| (Some(i * 10_000), i * 10))
            .collect::<Vec<_>>(),
    );
    let art_sparse = JoinBuildArtifact::build_from_batches(
        std::slice::from_ref(&sparse_build),
        &schema,
        &spec,
        17,
        &pool,
        Some(&InlineExecutor),
    )
    .unwrap();
    assert_eq!(art_sparse.table_kind(), JoinTableKind::Unchained);

    // Verify exact parity between dense join and sparse (scaled) join.
    let dense_probe =
        make_i64_pair_batch(&(0..1000).map(|i| (Some(i % 600), i)).collect::<Vec<_>>());
    let sparse_probe = make_i64_pair_batch(
        &(0..1000)
            .map(|i| (Some((i % 600) * 10_000), i))
            .collect::<Vec<_>>(),
    );
    let (d_out, _) = hash_join_batches(
        &[dense_probe],
        &schema,
        &[dense_build],
        &schema,
        &spec,
        &pool,
        17,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let (s_out, _) = hash_join_batches(
        &[sparse_probe],
        &schema,
        &[sparse_build],
        &schema,
        &spec,
        &pool,
        17,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(collect_rows(&d_out).len(), collect_rows(&s_out).len());
}

// ============================================================================
// 2. 95%-Skew Grace ProbeAndSpill Under Tight BudgetPool
// ============================================================================

#[test]
fn grace_probe_and_spill_95pct_skew_matches_in_memory_without_oom_or_leak() {
    let schema = [LogicalType::Int64, LogicalType::Int64];
    // 95% of build rows share heavy-hitter key `7` (creates massive N:M skew!).
    let build_rows: Vec<(Option<i64>, i64)> = (0..4_000i64)
        .map(|i| {
            let k = if i % 20 == 0 { (i / 20) + 100 } else { 7 };
            (Some(k), i)
        })
        .collect();
    let probe_rows: Vec<(Option<i64>, i64)> = (0..200i64)
        .map(|i| {
            let k = if i % 5 == 0 {
                7
            } else if i % 5 == 1 {
                100 + (i % 50)
            } else {
                99_999 + i
            };
            (Some(k), i * 3)
        })
        .collect();

    let lb = make_i64_pair_batch(&probe_rows);
    let rb = make_i64_pair_batch(&build_rows);
    let mem_pool = BudgetPool::new(usize::MAX, None);

    for kind in [
        JoinKind::Inner,
        JoinKind::Left,
        JoinKind::Right,
        JoinKind::Full,
        JoinKind::Semi,
        JoinKind::Anti,
    ] {
        let spec = JoinSpec::new(kind, vec![0], vec![0]);
        let (expected_batches, _) = hash_join_batches(
            std::slice::from_ref(&lb),
            &schema,
            std::slice::from_ref(&rb),
            &schema,
            &spec,
            &mem_pool,
            123,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();

        let spill_io = Arc::new(MemSpillIo::new(64 * 1024 * 1024));
        // Tight 128 KiB budget forces Grace spill AND >= 80% skew horizontal chunk-sliced rounds!
        let tight_pool =
            BudgetPool::new(128 * 1024, Some(Arc::clone(&spill_io) as Arc<dyn SpillIo>));
        let (spilled_batches, stats) = hash_join_batches(
            std::slice::from_ref(&lb),
            &schema,
            std::slice::from_ref(&rb),
            &schema,
            &spec,
            &tight_pool,
            123,
            &InlineExecutor,
            &NeverCancel,
        )
        .expect("95% skew spill join must complete without OOM");

        assert!(stats.spilled_bytes > 0, "expected spill for {kind:?}");
        assert!(
            stats.horizontal_skew_rounds > 0 && stats.horizontal_chunks > 1,
            "expected >= 80% horizontal skew chunk rounds for {kind:?}: {stats:?}"
        );
        assert_eq!(tight_pool.used(), 0, "budget leaked for {kind:?}");
        assert_eq!(
            spill_io.spill_bytes(),
            0,
            "spill handles leaked for {kind:?}"
        );
        assert_eq!(
            collect_rows_sorted(&spilled_batches),
            collect_rows_sorted(&expected_batches),
            "95% skew Grace spill parity failed for {kind:?}"
        );
    }
}

// ============================================================================
// 3. 4-Tier DynamicFilter Pushdown Parity on Parquet & CSV + PipelineGraph DAG
// ============================================================================

struct ThriftWriter(Vec<u8>);
impl ThriftWriter {
    fn new() -> Self {
        Self(Vec::new())
    }
    fn uleb(&mut self, mut v: u64) {
        loop {
            let mut b = (v & 0x7F) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            self.0.push(b);
            if v == 0 {
                break;
            }
        }
    }
    fn zigzag_i32(&mut self, v: i32) {
        self.uleb(((v << 1) ^ (v >> 31)) as u32 as u64);
    }
    fn zigzag_i64(&mut self, v: i64) {
        self.uleb(((v << 1) ^ (v >> 63)) as u64);
    }
    fn field(&mut self, last: &mut i16, fid: i16, ty: u8) {
        let d = fid - *last;
        self.0.push(((d as u8) << 4) | ty);
        *last = fid;
    }
    fn field_i32(&mut self, last: &mut i16, fid: i16, v: i32) {
        self.field(last, fid, 5);
        self.zigzag_i32(v);
    }
    fn field_i64(&mut self, last: &mut i16, fid: i16, v: i64) {
        self.field(last, fid, 6);
        self.zigzag_i64(v);
    }
    fn field_bytes(&mut self, last: &mut i16, fid: i16, b: &[u8]) {
        self.field(last, fid, 8);
        self.uleb(b.len() as u64);
        self.0.extend_from_slice(b);
    }
    fn list_hdr(&mut self, elem_ty: u8, len: usize) {
        if len < 15 {
            self.0.push(((len as u8) << 4) | elem_ty);
        } else {
            self.0.push(0xF0 | elem_ty);
            self.uleb(len as u64);
        }
    }
    fn stop(&mut self) {
        self.0.push(0);
    }
}

/// Builds a multi-RowGroup, PageIndex-annotated pure-Rust Parquet file `(k: INT64, v: INT64)`.
fn build_multi_rg_parquet(n_rgs: usize, pages_per_rg: usize, rows_per_page: usize) -> Vec<u8> {
    let mut file = Vec::new();
    file.extend_from_slice(b"PAR1");
    let rows_per_rg = (pages_per_rg * rows_per_page) as i64;
    let total_rows = (n_rgs as i64) * rows_per_rg;

    struct ColMeta {
        data_offset: i64,
        total_bytes: i64,
        ci_offset: i64,
        ci_len: i32,
        oi_offset: i64,
        oi_len: i32,
        rg_min: Vec<u8>,
        rg_max: Vec<u8>,
    }

    let mut rg_cols_all: Vec<Vec<ColMeta>> = Vec::new();
    for rg_i in 0..n_rgs {
        let rg_base = (rg_i as i64) * rows_per_rg;
        let mut cols = Vec::new();
        for col_id in 0..2 {
            let data_offset = file.len() as i64;
            let (mut locs, mut mins, mut maxs) = (Vec::new(), Vec::new(), Vec::new());
            let (mut rg_min, mut rg_max) = (i64::MAX, i64::MIN);
            for p in 0..pages_per_rg {
                let first_row = (p * rows_per_page) as i64;
                let mut payload = Vec::with_capacity(rows_per_page * 8);
                let (mut pmin, mut pmax) = (i64::MAX, i64::MIN);
                for r in 0..rows_per_page {
                    let g = rg_base + first_row + r as i64;
                    let v = if col_id == 0 { g * 2 } else { g * 5 + 1 };
                    pmin = pmin.min(v);
                    pmax = pmax.max(v);
                    payload.extend_from_slice(&v.to_le_bytes());
                }
                rg_min = rg_min.min(pmin);
                rg_max = rg_max.max(pmax);

                let page_offset = file.len() as i64;
                let mut ph = ThriftWriter::new();
                let mut last = 0i16;
                ph.field_i32(&mut last, 1, 0);
                ph.field_i32(&mut last, 2, payload.len() as i32);
                ph.field_i32(&mut last, 3, payload.len() as i32);
                ph.field(&mut last, 5, 12);
                {
                    let mut dl = 0i16;
                    ph.field_i32(&mut dl, 1, rows_per_page as i32);
                    ph.field_i32(&mut dl, 2, 0);
                    ph.field_i32(&mut dl, 3, 3);
                    ph.field_i32(&mut dl, 4, 3);
                    ph.stop();
                }
                ph.stop();
                let sz = (ph.0.len() + payload.len()) as i32;
                file.extend_from_slice(&ph.0);
                file.extend_from_slice(&payload);
                locs.push((page_offset, sz, first_row));
                mins.push(pmin.to_le_bytes().to_vec());
                maxs.push(pmax.to_le_bytes().to_vec());
            }
            let total_bytes = file.len() as i64 - data_offset;

            let mut ci = ThriftWriter::new();
            let mut last = 0i16;
            ci.field(&mut last, 1, 9);
            ci.list_hdr(2, locs.len());
            for _ in 0..locs.len() {
                ci.0.push(2);
            }
            ci.field(&mut last, 2, 9);
            ci.list_hdr(8, mins.len());
            for m in &mins {
                ci.uleb(m.len() as u64);
                ci.0.extend_from_slice(m);
            }
            ci.field(&mut last, 3, 9);
            ci.list_hdr(8, maxs.len());
            for m in &maxs {
                ci.uleb(m.len() as u64);
                ci.0.extend_from_slice(m);
            }
            ci.field_i32(&mut last, 4, 1);
            ci.field(&mut last, 5, 9);
            ci.list_hdr(6, locs.len());
            for _ in 0..locs.len() {
                ci.zigzag_i64(0);
            }
            ci.stop();
            let ci_offset = file.len() as i64;
            let ci_len = ci.0.len() as i32;
            file.extend_from_slice(&ci.0);

            let mut oi = ThriftWriter::new();
            let mut ol = 0i16;
            oi.field(&mut ol, 1, 9);
            oi.list_hdr(12, locs.len());
            for &(off, sz, first_row) in &locs {
                let mut pl = 0i16;
                oi.field_i64(&mut pl, 1, off);
                oi.field_i32(&mut pl, 2, sz);
                oi.field_i64(&mut pl, 3, first_row);
                oi.stop();
            }
            oi.stop();
            let oi_offset = file.len() as i64;
            let oi_len = oi.0.len() as i32;
            file.extend_from_slice(&oi.0);

            cols.push(ColMeta {
                data_offset,
                total_bytes,
                ci_offset,
                ci_len,
                oi_offset,
                oi_len,
                rg_min: rg_min.to_le_bytes().to_vec(),
                rg_max: rg_max.to_le_bytes().to_vec(),
            });
        }
        rg_cols_all.push(cols);
    }

    let mut fm = ThriftWriter::new();
    let mut flast = 0i16;
    fm.field_i32(&mut flast, 1, 2);
    fm.field(&mut flast, 2, 9);
    fm.list_hdr(12, 3);
    {
        let mut sl = 0i16;
        fm.field_bytes(&mut sl, 4, b"schema");
        fm.field_i32(&mut sl, 5, 2);
        fm.stop();
    }
    for name in [b"k".as_slice(), b"v".as_slice()] {
        let mut sl = 0i16;
        fm.field_i32(&mut sl, 1, 2);
        fm.field_i32(&mut sl, 3, 0);
        fm.field_bytes(&mut sl, 4, name);
        fm.stop();
    }
    fm.field_i64(&mut flast, 3, total_rows);
    fm.field(&mut flast, 4, 9);
    fm.list_hdr(12, n_rgs);
    for cols in &rg_cols_all {
        let mut rgl = 0i16;
        fm.field(&mut rgl, 1, 9);
        fm.list_hdr(12, 2);
        for (idx, col) in cols.iter().enumerate() {
            let cname = if idx == 0 {
                b"k".as_slice()
            } else {
                b"v".as_slice()
            };
            let mut ccl = 0i16;
            fm.field_i64(&mut ccl, 2, col.data_offset);
            fm.field(&mut ccl, 3, 12);
            {
                let mut ml = 0i16;
                fm.field_i32(&mut ml, 1, 2);
                fm.field(&mut ml, 2, 9);
                fm.list_hdr(5, 1);
                fm.zigzag_i32(0);
                fm.field(&mut ml, 3, 9);
                fm.list_hdr(8, 1);
                fm.uleb(cname.len() as u64);
                fm.0.extend_from_slice(cname);
                fm.field_i32(&mut ml, 4, 0);
                fm.field_i64(&mut ml, 5, rows_per_rg);
                fm.field_i64(&mut ml, 6, col.total_bytes);
                fm.field_i64(&mut ml, 7, col.total_bytes);
                fm.field_i64(&mut ml, 9, col.data_offset);
                fm.field(&mut ml, 12, 12);
                {
                    let mut stl = 0i16;
                    fm.field_i64(&mut stl, 3, 0);
                    fm.field_bytes(&mut stl, 5, &col.rg_max);
                    fm.field_bytes(&mut stl, 6, &col.rg_min);
                    fm.stop();
                }
                fm.stop();
            }
            fm.field_i64(&mut ccl, 4, col.oi_offset);
            fm.field_i32(&mut ccl, 5, col.oi_len);
            fm.field_i64(&mut ccl, 6, col.ci_offset);
            fm.field_i32(&mut ccl, 7, col.ci_len);
            fm.stop();
        }
        fm.field_i64(&mut rgl, 2, cols.iter().map(|c| c.total_bytes).sum());
        fm.field_i64(&mut rgl, 3, rows_per_rg);
        fm.stop();
    }
    fm.stop();
    let footer_len = fm.0.len() as u32;
    file.extend_from_slice(&fm.0);
    file.extend_from_slice(&footer_len.to_le_bytes());
    file.extend_from_slice(b"PAR1");
    file
}

#[test]
fn dynamic_filter_parquet_and_csv_pushdown_and_pipeline_dag_parity() {
    let pq_bytes = build_multi_rg_parquet(4, 4, 64); // 1,024 rows: k = 0, 2, 4, ..., 2046
    let reader: Arc<dyn ReadAt> = Arc::new(OwnedReadAt::new(pq_bytes.into()));

    // Also build a matching CSV dataset with integers and strings.
    let mut csv_buf = String::from("k,v,tag\n");
    for i in 0..1_024i64 {
        csv_buf.push_str(&format!("{},{},tag_{:04}\n", i * 2, i * 5 + 1, i));
    }
    let csv_bytes = csv_buf.into_bytes();
    let csv_schema: CsvSchema = sniff_csv(&csv_bytes, &CsvOptions::default()).unwrap();

    // Test Tier 0 (AlwaysFalse), Tier 1 (ExactDenseBitset), and Tier 2 (Sbbf256) pushdowns
    // plus tautological `Between` skip on Parquet!
    let build_cases: Vec<(Vec<i64>, DynamicFilterTier)> = vec![
        (vec![], DynamicFilterTier::Tier0AlwaysFalse),
        (vec![100, 102, 500, 504], DynamicFilterTier::Tier1Exact),
        (
            (0..200i64).map(|i| 400 + i * 6).collect(),
            DynamicFilterTier::Tier2Sbbf256,
        ),
    ];

    let exec = ThreadPoolExecutor::new(4);
    let clock = MonotonicClock::new();

    for (build_keys, expected_tier) in build_cases {
        let dyn_slot = Arc::new(DynamicFilterSlot::new());
        let build_batch = make_i64_pair_batch(
            &build_keys
                .iter()
                .map(|&k| (Some(k), k * 10))
                .collect::<Vec<_>>(),
        );
        let build_schema = vec![LogicalType::Int64, LogicalType::Int64];
        let build_batches = [build_batch];
        let build_src = BatchSliceSource::new(build_schema.clone(), &build_batches);

        let join_spec = JoinSpec::new(JoinKind::Inner, vec![0], vec![0]).with_dynamic_filter(
            DynamicFilterPushdown {
                enabled: true,
                high_penalty_pushdown: true,
            },
        );

        // Stage 0: Build join table and publish 4-tier DynamicFilter into `dyn_slot`.
        // Stage 1: Probe ParquetSource with `dyn_slot` AND tautological `Between` predicate!
        let pq_opts = ParquetReadOptions {
            predicates: vec![ScanPredicate {
                col: 0,
                op: PredicateOp::Between {
                    lo: ScalarValue::Int64(-10),
                    hi: ScalarValue::Int64(10_000),
                    lo_inclusive: true,
                    hi_inclusive: true,
                },
            }],
            dynamic_filter: Some(Arc::clone(&dyn_slot)),
            ..Default::default()
        };
        let pq_src = stury::formats::parquet::ParquetMorselSource::new(
            ParquetSource::with_options(Arc::clone(&reader), pq_opts).unwrap(),
        );

        let build_sink = Arc::new(
            HashJoinBuildSink::new(join_spec.clone())
                .with_dynamic_filter_slot(Arc::clone(&dyn_slot)),
        );
        let mut build_graph = PipelineGraph::empty(EngineConfig::default());
        let s0 = build_graph.add_source_stage(
            0,
            vec![],
            PipelineStage::new().with_pipeline_sink(build_sink),
        );
        let (_, artifacts, _) = build_graph
            .execute_dag(&[&build_src], &exec, &NeverCancel, &clock)
            .unwrap();
        let art = artifacts
            .custom::<JoinBuildArtifact>(s0)
            .expect("JoinBuildArtifact published");
        let df = art.dynamic_filter().expect("DynamicFilter published");
        assert_eq!(df.tier(), expected_tier);

        // Run Parquet probe through `HashJoinProbeOp` in a PipelineGraph!
        let art_for_op = Arc::clone(&art);
        let probe_graph = PipelineGraph::new().with_operator_factory(Arc::new(move || {
            Box::new(HashJoinProbeOp::new(Arc::clone(&art_for_op)))
        }));
        let (pq_out, _) = probe_graph
            .execute(&pq_src, &exec, &NeverCancel, &clock)
            .unwrap();

        // Run CSV probe with `with_dynamic_filter(dyn_slot)` raw-slice pushdown!
        let csv_src = CsvSource::new(
            &csv_bytes,
            csv_schema.clone(),
            CsvOptions::default(),
            Some(&[0, 1]),
            vec![],
            &exec,
            &NeverCancel,
        )
        .unwrap()
        .with_dynamic_filter(Arc::clone(&dyn_slot));
        let (csv_out, _) = probe_graph
            .execute(&csv_src, &exec, &NeverCancel, &clock)
            .unwrap();

        // Expected exact inner-join rows (keys are even numbers in 0..=2046).
        let expected_cnt = build_keys
            .iter()
            .filter(|&&k| (0..=2046).contains(&k) && k % 2 == 0)
            .count();
        assert_eq!(collect_rows(&pq_out).len(), expected_cnt);
        assert_eq!(
            collect_rows_sorted(&pq_out),
            collect_rows_sorted(&csv_out),
            "Parquet and CSV dynamic-filter pushdown results diverged"
        );
    }

    // Verify `HashJoinRightEmitSource` emits unmatched build rows after a `Right` join probe!
    let r_schema = vec![LogicalType::Int64, LogicalType::Int64];
    let right_b = make_i64_pair_batch(&[(Some(2), 20), (Some(999), 9990)]);
    let left_b = make_i64_pair_batch(&[(Some(2), 200)]);
    let spec_right = JoinSpec::new(JoinKind::Right, vec![0], vec![0]);
    let pool = BudgetPool::new(usize::MAX, None);
    let art = Arc::new(
        JoinBuildArtifact::build_from_batches(
            &[right_b],
            &r_schema,
            &spec_right,
            55,
            &pool,
            Some(&exec),
        )
        .unwrap(),
    );
    let art_probe = Arc::clone(&art);
    let probe_g = PipelineGraph::new().with_operator_factory(Arc::new(move || {
        Box::new(HashJoinProbeOp::new(Arc::clone(&art_probe)))
    }));
    let left_batches = [left_b];
    let (matched_out, _) = probe_g
        .execute(
            &BatchSliceSource::new(r_schema.clone(), &left_batches),
            &exec,
            &NeverCancel,
            &clock,
        )
        .unwrap();
    let right_emit = HashJoinRightEmitSource::new(Arc::clone(&art), r_schema);
    let (unmatched_out, _) = PipelineGraph::new()
        .execute(&right_emit, &exec, &NeverCancel, &clock)
        .unwrap();
    assert_eq!(collect_rows(&matched_out).len(), 1);
    let unm_rows = collect_rows(&unmatched_out);
    assert_eq!(unm_rows.len(), 1);
    assert_eq!(unm_rows[0][0], ScalarValue::Null);
    assert_eq!(unm_rows[0][2], ScalarValue::Int64(999));

    // Verify `SelectivityGate` bypasses cleanly at > 60% pass rate.
    let mut gate = SelectivityGate::new();
    let all_hit_df = DynamicFilter::build_from_i64(
        0,
        (0..500).map(|i| i * 10).collect(),
        42,
        DynamicFilterConfig::default(),
        None,
    );
    let probe_col = ColumnVector::new(
        LogicalType::Int64,
        ColumnData::FlatI64((0..4_096).map(|i| (i % 500) * 10).collect()),
    );
    let mut sel = Vec::new();
    all_hit_df.eval_column(&probe_col, None, 4_096, &mut sel, Some(&mut gate));
    assert!(gate.is_bypassed());
    assert_eq!(sel.len(), 4_096);
}

// ============================================================================
// 4. Streaming Sketches (UltraLogLog, KLL, DDSketch) + Parallel & Spill Merge
// ============================================================================

#[test]
fn sketches_ungrouped_grouped_parallel_and_external_spill_parity() {
    let n = 4_000usize;
    let mut grp_vals = Vec::with_capacity(n);
    let mut int_vals = Vec::with_capacity(n);
    let mut flt_vals = Vec::with_capacity(n);
    let mut str_views = Vec::with_capacity(n);
    for i in 0..n {
        grp_vals.push((i % 4) as i64);
        int_vals.push((i / 4) as i64); // 1,000 distinct ints per group: 0..1000
        flt_vals.push(((i / 4) as f64) + 1.0); // 1.0..=1000.0 per group
        let s = format!("s_{:04}", i / 4);
        let sv = StringView::try_new_inline(s.as_bytes()).unwrap();
        str_views.push(sv);
    }
    let schema = vec![
        LogicalType::Int64,
        LogicalType::Int64,
        LogicalType::Float64,
        LogicalType::Utf8,
    ];
    let batch = VectorBatch {
        columns: vec![
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(grp_vals)),
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(int_vals)),
            ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(flt_vals)),
            ColumnVector::new(
                LogicalType::Utf8,
                ColumnData::StringView {
                    views: str_views,
                    buffers: Default::default(),
                },
            ),
        ],
        sel: None,
        raw_len: n,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };

    let aggs = vec![
        AggOp::ApproxCountDistinct(1),
        AggOp::ApproxQuantile { col: 1, q: 0.50 },
        AggOp::ApproxQuantile { col: 3, q: 0.50 },
        AggOp::ApproxQuantileRel {
            col: 2,
            q: 0.90,
            alpha: 0.01,
        },
    ];

    // 1. Ungrouped parallel execution via PipelineGraph.
    let exec = ThreadPoolExecutor::new(4);
    let ug_spec = AggregateSpec::new(vec![], aggs.clone());
    let ug_batches = [batch.clone()];
    let (ug_out, _) = PipelineGraph::new()
        .with_sink(Sink::HashAggregate(ug_spec))
        .execute(
            &BatchSliceSource::new(schema.clone(), &ug_batches),
            &exec,
            &NeverCancel,
            &MonotonicClock::new(),
        )
        .unwrap();
    let ug_row = &collect_rows(&ug_out)[0];
    let ScalarValue::Int64(ndv) = ug_row[0] else {
        panic!("expected Int64 NDV")
    };
    assert!((ndv - 1000).abs() <= 40, "ungrouped ULL ndv={ndv}");
    let ScalarValue::Int64(q50_i) = ug_row[1] else {
        panic!("expected Int64 KLL")
    };
    assert!((q50_i - 500).abs() <= 35, "ungrouped KLL int p50={q50_i}");
    let ScalarValue::Utf8(ref q50_s) = ug_row[2] else {
        panic!("expected Utf8 KLL")
    };
    assert!(
        q50_s.as_str() >= "s_0450" && q50_s.as_str() <= "s_0550",
        "ungrouped KLL str p50={q50_s}"
    );
    let ScalarValue::Float64(q90_dd) = ug_row[3] else {
        panic!("expected Float64 DDSketch")
    };
    assert!(
        ((q90_dd - 900.0) / 900.0).abs() < 0.025,
        "ungrouped DDSketch p90={q90_dd}"
    );

    // 2. Grouped in-memory vs tight-budget external spill parity!
    let grp_spec = AggregateSpec::new(vec![0], aggs);
    let mem_pool = BudgetPool::new(usize::MAX, None);
    let (mem_out, _) = aggregate_batches(
        std::slice::from_ref(&batch),
        &schema,
        &grp_spec,
        &mem_pool,
        77,
        &exec,
        &NeverCancel,
    )
    .unwrap();

    let spill_io = Arc::new(MemSpillIo::new(64 * 1024 * 1024));
    let tight_pool = BudgetPool::new(64 * 1024, Some(Arc::clone(&spill_io) as Arc<dyn SpillIo>));
    let (spill_out, spilled_bytes) = aggregate_batches(
        &[batch],
        &schema,
        &grp_spec,
        &tight_pool,
        77,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert!(spilled_bytes > 0, "expected sketch HashAgg to spill");
    assert_eq!(spill_io.spill_bytes(), 0, "sketch spill handle leaked");
    let mem_rows = collect_rows_sorted(&mem_out);
    let spill_rows = collect_rows_sorted(&spill_out);
    assert_eq!(mem_rows.len(), 4);
    assert_eq!(spill_rows.len(), 4);
    for (mr, sr) in mem_rows.iter().zip(&spill_rows) {
        assert_eq!(mr[0], sr[0]);
        assert_eq!(mr[1], sr[1], "ULL must be exact across spill serialization");
        assert_eq!(
            mr[4], sr[4],
            "DDSketch must be exact across spill serialization"
        );
    }
}

// ============================================================================
// 5. ROLLUP / CUBE / GROUPING SETS + GROUPING(...)
// ============================================================================

#[test]
fn rollup_cube_grouping_sets_and_grouping_bitmasks() {
    let schema = vec![LogicalType::Int64, LogicalType::Int64, LogicalType::Int64];
    let batch = make_two_key_batch(&[
        (Some(1), Some(10), 5),
        (Some(1), Some(10), 7),
        (Some(1), Some(20), 3),
        (Some(2), Some(10), 4),
    ]);
    let pool = BudgetPool::new(usize::MAX, None);

    // ROLLUP(0, 1): sets ([0, 1], [0], []) -> 3 + 2 + 1 = 6 rows.
    let rollup_spec = AggregateSpec::rollup(
        vec![0, 1],
        vec![
            AggOp::Sum(2),
            AggOp::Grouping(0b01), // GROUPING(col 0)
            AggOp::Grouping(0b10), // GROUPING(col 1)
            AggOp::Grouping(0b11), // GROUPING(col 0, col 1)
        ],
    );
    let (rollup_out, _) = aggregate_batches(
        std::slice::from_ref(&batch),
        &schema,
        &rollup_spec,
        &pool,
        13,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let rrows = collect_rows_sorted(&rollup_out);
    assert_eq!(rrows.len(), 6);
    let dec = |v: i128| ScalarValue::Decimal128 {
        value: v,
        precision: 38,
        scale: 0,
    };
    // Grand total row: (NULL, NULL, sum=19, g0=1, g1=1, g01=3).
    assert!(rrows.contains(&vec![
        ScalarValue::Null,
        ScalarValue::Null,
        dec(19),
        ScalarValue::Int64(1),
        ScalarValue::Int64(1),
        ScalarValue::Int64(3),
    ]));
    // Sub-total for col0=1: (1, NULL, sum=15, g0=0, g1=1, g01=1).
    assert!(rrows.contains(&vec![
        ScalarValue::Int64(1),
        ScalarValue::Null,
        dec(15),
        ScalarValue::Int64(0),
        ScalarValue::Int64(1),
        ScalarValue::Int64(1),
    ]));

    // CUBE(0, 1): sets ([0, 1], [0], [1], []) -> 3 + 2 + 2 + 1 = 8 rows via PipelineGraph!
    let cube_spec = AggregateSpec::cube(vec![0, 1], vec![AggOp::Sum(2), AggOp::Grouping(0b11)]);
    let cube_batches = [batch];
    let (cube_out, _) = PipelineGraph::new()
        .with_sink(Sink::HashAggregate(cube_spec))
        .execute(
            &BatchSliceSource::new(schema.clone(), &cube_batches),
            &ThreadPoolExecutor::new(2),
            &NeverCancel,
            &MonotonicClock::new(),
        )
        .unwrap();
    let crows = collect_rows_sorted(&cube_out);
    assert_eq!(crows.len(), 8);
    // Col1=10 subtotal: (NULL, 10, sum=16, g01=2).
    assert!(crows.contains(&vec![
        ScalarValue::Null,
        ScalarValue::Int64(10),
        dec(16),
        ScalarValue::Int64(2),
    ]));

    // Empty input with GROUPING SETS (()) emits 1 grand-total row.
    let empty_batch = make_two_key_batch(&[]);
    let empty_gs = AggregateSpec::with_grouping_sets(
        vec![0, 1],
        vec![AggOp::CountStar, AggOp::Grouping(0b11)],
        vec![vec![]],
    );
    let (empty_out, _) = aggregate_batches(
        &[empty_batch],
        &schema,
        &empty_gs,
        &pool,
        13,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let erows = collect_rows(&empty_out);
    assert_eq!(erows.len(), 1);
    assert_eq!(
        erows[0],
        vec![
            ScalarValue::Null,
            ScalarValue::Null,
            ScalarValue::Int64(0),
            ScalarValue::Int64(3),
        ]
    );
}

// ============================================================================
// 6. Advanced Window Frames (GROUPS, EXCLUDE, IGNORE NULLS, INTERVAL RANGE)
// ============================================================================

#[test]
fn window_groups_exclude_ignore_nulls_and_interval_range() {
    // Dataset with ties on order key `k`:
    // row 0: k=1, v=10
    // row 1: k=1, v=NULL
    // row 2: k=2, v=20
    // row 3: k=2, v=30
    // row 4: k=5, v=40
    let mut v_bm = ValidityBitmap::all_valid(5);
    v_bm.set_null(1);
    let batch = VectorBatch {
        columns: vec![
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1, 1, 2, 2, 5])),
            ColumnVector::with_validity(
                LogicalType::Int64,
                ColumnData::FlatI64(vec![10, 0, 20, 30, 40]),
                Some(v_bm),
            ),
        ],
        sel: None,
        raw_len: 5,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };

    // 1. GROUPS BETWEEN 1 PRECEDING AND CURRENT ROW + EXCLUDE TIES / GROUP / CURRENT ROW.
    let groups_spec = WindowSpec::new(
        vec![],
        vec![SortKey::asc(0)],
        WindowFrame::new(
            FrameKind::Groups,
            FrameBound::Preceding(1),
            FrameBound::CurrentRow,
        ),
        vec![
            WindowOp::Sum(1),
            WindowOp::CountStar,
            WindowOp::FirstValue {
                col: 1,
                null_treatment: NullTreatment::IgnoreNulls,
            },
            WindowOp::LastValue {
                col: 1,
                null_treatment: NullTreatment::IgnoreNulls,
            },
            WindowOp::NthValue {
                col: 1,
                n: 2,
                null_treatment: NullTreatment::IgnoreNulls,
            },
            WindowOp::Lag {
                col: 1,
                offset: 1,
                default: Some(ScalarValue::Int64(-1)),
                null_treatment: NullTreatment::IgnoreNulls,
            },
            WindowOp::Lead {
                col: 1,
                offset: 1,
                default: Some(ScalarValue::Int64(-1)),
                null_treatment: NullTreatment::IgnoreNulls,
            },
        ],
    );
    let g_out = eval_window(
        std::slice::from_ref(&batch),
        &groups_spec,
        CmpMode::Sql3vl,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let grows = collect_rows(&g_out);
    let dec = |v: i128| ScalarValue::Decimal128 {
        value: v,
        precision: 38,
        scale: 0,
    };
    // Group 0 (rows 0,1): frame = rows 0..=1 -> sum=10, cnt*=2, first_nn=10, last_nn=10, nth2_nn=NULL
    // Group 1 (rows 2,3): frame = rows 0..=3 -> sum=60, cnt*=4, first_nn=10, last_nn=30, nth2_nn=20
    // Group 2 (row 4):    frame = rows 2..=4 -> sum=90, cnt*=3, first_nn=20, last_nn=40, nth2_nn=30
    assert_eq!(grows[0][2], dec(10));
    assert_eq!(grows[2][2], dec(60));
    assert_eq!(grows[2][3], ScalarValue::Int64(4));
    assert_eq!(grows[2][6], ScalarValue::Int64(20)); // nth_value(2) IGNORE NULLS skips row 1!
    assert_eq!(grows[4][2], dec(90));
    // LAG(v, 1, -1) IGNORE NULLS at row 2 (v=20): skips NULL at row 1 -> returns 10!
    assert_eq!(grows[2][7], ScalarValue::Int64(10));
    // LEAD(v, 1, -1) IGNORE NULLS at row 0 (v=10): skips NULL at row 1 -> returns 20!
    assert_eq!(grows[0][8], ScalarValue::Int64(20));

    // 2. EXCLUDE CURRENT ROW, EXCLUDE GROUP, EXCLUDE TIES over UNBOUNDED..UNBOUNDED.
    for (excl, expected_row2_sum) in [
        (FrameExclude::CurrentRow, 80i128), // total 100 - 20 = 80
        (FrameExclude::Group, 50i128),      // total 100 - (20+30) = 50
        (FrameExclude::Ties, 70i128),       // total 100 - 30 (peer row 3) = 70
    ] {
        let ex_spec = WindowSpec::new(
            vec![],
            vec![SortKey::asc(0)],
            WindowFrame::new(
                FrameKind::Rows,
                FrameBound::UnboundedPreceding,
                FrameBound::UnboundedFollowing,
            )
            .with_exclude(excl),
            vec![WindowOp::Sum(1)],
        );
        let ex_out = eval_window(
            std::slice::from_ref(&batch),
            &ex_spec,
            CmpMode::Sql3vl,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let ex_rows = collect_rows(&ex_out);
        assert_eq!(
            ex_rows[2][2],
            dec(expected_row2_sum),
            "exclude {excl:?} mismatch"
        );
    }

    // 3. INTERVAL RANGE over Date32 (calendar month including Jan 31 -> Feb 28 clamping!)
    // Dates (days since 1970-01-01):
    // 2023-01-31 = 19388
    // 2023-02-28 = 19416 (exactly +1 calendar month from 2023-01-31!)
    // 2023-03-01 = 19417 (> +1 calendar month from 2023-01-31!)
    let date_batch = VectorBatch {
        columns: vec![
            ColumnVector::new(
                LogicalType::Date32,
                ColumnData::FlatI32(vec![19_388, 19_416, 19_417]),
            ),
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1, 10, 100])),
        ],
        sel: None,
        raw_len: 3,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let date_spec = WindowSpec::new(
        vec![],
        vec![SortKey::asc(0)],
        WindowFrame::new(
            FrameKind::Range,
            FrameBound::CurrentRow,
            FrameBound::FollowingInterval(FrameInterval::from_months(1)),
        ),
        vec![WindowOp::Sum(1)],
    );
    let d_out = eval_window(
        &[date_batch],
        &date_spec,
        CmpMode::Sql3vl,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let drows = collect_rows(&d_out);
    // 2023-01-31 + 1 month = 2023-02-28 -> includes rows 0 & 1 (1 + 10 = 11), excludes 2023-03-01!
    assert_eq!(drows[0][2], dec(11));
    assert_eq!(drows[1][2], dec(110));
    assert_eq!(drows[2][2], dec(100));

    // 4. INTERVAL RANGE over Timestamp64 (nanosecond / second precision).
    let ts_ty = LogicalType::Timestamp64 {
        unit: TimeUnit::Second,
        tz_id: 0,
    };
    let ts_batch = VectorBatch {
        columns: vec![
            ColumnVector::new(ts_ty, ColumnData::FlatI64(vec![100, 105, 111, 120])),
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1, 2, 4, 8])),
        ],
        sel: None,
        raw_len: 4,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let ts_spec = WindowSpec::new(
        vec![],
        vec![SortKey::asc(0)],
        WindowFrame::new(
            FrameKind::Range,
            FrameBound::PrecedingInterval(FrameInterval::from_nanos(10_000_000_000)),
            FrameBound::CurrentRow,
        ),
        vec![WindowOp::Sum(1)],
    );
    let t_out = eval_window(
        &[ts_batch],
        &ts_spec,
        CmpMode::Sql3vl,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let trows = collect_rows(&t_out);
    assert_eq!(trows[0][2], dec(1)); // [90..100] -> {100}
    assert_eq!(trows[1][2], dec(3)); // [95..105] -> {100, 105}
    assert_eq!(trows[2][2], dec(6)); // [101..111] -> {105, 111}
    assert_eq!(trows[3][2], dec(12)); // [110..120] -> {111, 120}
}

#[test]
fn sort_merge_join_multi_key_partial_nulls_and_single_parity() {
    let schema = [LogicalType::Int64, LogicalType::Int64, LogicalType::Int64];
    let sort_keys = [SortKey::asc(0), SortKey::asc(1)];

    // Single join with null_eq = [true, false]: right has (-1, NULL) before (0, 0).
    let lb = make_two_key_batch(&[(Some(0), Some(0), 0)]);
    let rb = make_two_key_batch(&[(Some(-1), None, 1001), (Some(0), Some(0), 1002)]);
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
    let spec_single =
        JoinSpec::new(JoinKind::Single, vec![0, 1], vec![0, 1]).with_null_eq(vec![true, false]);
    let smj =
        sort_merge_join_batches(&ls, &schema, &rs, &schema, &spec_single, &NeverCancel).unwrap();
    assert_eq!(
        collect_rows_sorted(&smj),
        vec![vec![
            ScalarValue::Int64(0),
            ScalarValue::Int64(0),
            ScalarValue::Int64(0),
            ScalarValue::Int64(0),
            ScalarValue::Int64(0),
            ScalarValue::Int64(1002),
        ]]
    );

    // Multi-key partial-NULLs on both sides followed by matching (2, 10).
    let lb2 = make_two_key_batch(&[(Some(1), None, 1), (Some(2), Some(10), 2)]);
    let rb2 = make_two_key_batch(&[(Some(1), None, 101), (Some(2), Some(10), 102)]);
    let ls2 = sort_batches(
        &[lb2],
        &sort_keys,
        CmpMode::Sql3vl,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let rs2 = sort_batches(
        &[rb2],
        &sort_keys,
        CmpMode::Sql3vl,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    for kind in [
        JoinKind::Inner,
        JoinKind::Left,
        JoinKind::Right,
        JoinKind::Full,
        JoinKind::Semi,
        JoinKind::Anti,
    ] {
        let spec = JoinSpec::new(kind, vec![0, 1], vec![0, 1]);
        let (hj, _) = hash_join_batches(
            &ls2,
            &schema,
            &rs2,
            &schema,
            &spec,
            &BudgetPool::new(usize::MAX, None),
            7,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let smj2 =
            sort_merge_join_batches(&ls2, &schema, &rs2, &schema, &spec, &NeverCancel).unwrap();
        assert_eq!(
            collect_rows_sorted(&smj2),
            collect_rows_sorted(&hj),
            "sort_merge_join vs hash_join mismatch for {kind:?}"
        );
    }
}

#[test]
fn cross_type_numeric_and_temporal_hash_join_equality() {
    let pool = BudgetPool::new(usize::MAX, None);
    let single_batch = |ty: LogicalType, data: ColumnData<'static>| -> OwnedBatch {
        let len = match &data {
            ColumnData::FlatI32(v) => v.len(),
            ColumnData::FlatI64(v) => v.len(),
            ColumnData::FlatU64(v) => v.len(),
            ColumnData::FlatI128(v) => v.len(),
            ColumnData::FlatF64(v) => v.len(),
            _ => unreachable!(),
        };
        VectorBatch {
            columns: vec![ColumnVector::new(ty, data)],
            sel: None,
            raw_len: len,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        }
    };

    // Dense Int64 build (PerfectArrayTable) and sparse Int64 build (UnchainedTable inline_i64).
    for (build_vals, expected_kind) in [
        (vec![1000i64, 1001], JoinTableKind::PerfectArray),
        (vec![1000i64, 5_000_000], JoinTableKind::Unchained),
    ] {
        let r_ty = LogicalType::Int64;
        let rb = single_batch(r_ty.clone(), ColumnData::FlatI64(build_vals));
        let spec = JoinSpec::new(JoinKind::Inner, vec![0], vec![0]);
        let art = JoinBuildArtifact::build_from_batches(
            std::slice::from_ref(&rb),
            std::slice::from_ref(&r_ty),
            &spec,
            11,
            &pool,
            None,
        )
        .unwrap();
        assert_eq!(art.table_kind(), expected_kind);

        // Float64 probe matches exact integer 1000.0 and rejects 1000.5.
        let lb_f64 = single_batch(
            LogicalType::Float64,
            ColumnData::FlatF64(vec![1000.0, 1000.5]),
        );
        let (out, _) = hash_join_batches(
            &[lb_f64],
            &[LogicalType::Float64],
            std::slice::from_ref(&rb),
            std::slice::from_ref(&r_ty),
            &spec,
            &pool,
            11,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(
            collect_rows_sorted(&out),
            vec![vec![ScalarValue::Float64(1000.0), ScalarValue::Int64(1000)]]
        );

        // UInt64 probe matches 1000 and rejects 9999.
        let lb_u64 = single_batch(LogicalType::UInt64, ColumnData::FlatU64(vec![1000, 9999]));
        let (out, _) = hash_join_batches(
            &[lb_u64],
            &[LogicalType::UInt64],
            std::slice::from_ref(&rb),
            std::slice::from_ref(&r_ty),
            &spec,
            &pool,
            11,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(
            collect_rows_sorted(&out),
            vec![vec![ScalarValue::UInt64(1000), ScalarValue::Int64(1000)]]
        );

        // Decimal(18, 2) probe: 1000.00 (unscaled 100_000) matches 1000; 10.00 (unscaled 1000) must not.
        let dec2 = LogicalType::Decimal {
            precision: 18,
            scale: 2,
        };
        let lb_dec = single_batch(dec2.clone(), ColumnData::FlatI64(vec![100_000, 1000]));
        let (out, _) = hash_join_batches(
            &[lb_dec],
            std::slice::from_ref(&dec2),
            std::slice::from_ref(&rb),
            std::slice::from_ref(&r_ty),
            &spec,
            &pool,
            11,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(
            collect_rows_sorted(&out),
            vec![vec![
                ScalarValue::Decimal128 {
                    value: 100_000,
                    precision: 18,
                    scale: 2,
                },
                ScalarValue::Int64(1000),
            ]]
        );

        // Date32 and Timestamp64 probes must never match Int64 build keys.
        let lb_date = single_batch(LogicalType::Date32, ColumnData::FlatI32(vec![1000]));
        let (out, _) = hash_join_batches(
            &[lb_date],
            &[LogicalType::Date32],
            std::slice::from_ref(&rb),
            std::slice::from_ref(&r_ty),
            &spec,
            &pool,
            11,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert!(collect_rows(&out).is_empty());

        let ts_s = LogicalType::Timestamp64 {
            unit: TimeUnit::Second,
            tz_id: 0,
        };
        let lb_ts = single_batch(ts_s.clone(), ColumnData::FlatI64(vec![1000]));
        let (out, _) = hash_join_batches(
            &[lb_ts],
            &[ts_s],
            &[rb],
            &[r_ty],
            &spec,
            &pool,
            11,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert!(collect_rows(&out).is_empty());
    }

    // Mismatched Decimal scales and Timestamp64 units via RowBlockStore equality.
    let dec2 = LogicalType::Decimal {
        precision: 18,
        scale: 2,
    };
    let dec4 = LogicalType::Decimal {
        precision: 18,
        scale: 4,
    };
    let rb_dec = single_batch(dec2.clone(), ColumnData::FlatI64(vec![10_000])); // 100.00
    let lb_dec = single_batch(dec4.clone(), ColumnData::FlatI64(vec![1_000_000, 10_000])); // 100.0000, 1.0000
    let (out, _) = hash_join_batches(
        &[lb_dec],
        &[dec4],
        &[rb_dec],
        &[dec2],
        &JoinSpec::new(JoinKind::Inner, vec![0], vec![0]),
        &pool,
        13,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(collect_rows(&out).len(), 1);

    let ts_s = LogicalType::Timestamp64 {
        unit: TimeUnit::Second,
        tz_id: 0,
    };
    let ts_ms = LogicalType::Timestamp64 {
        unit: TimeUnit::Millisecond,
        tz_id: 0,
    };
    let rb_ts = single_batch(ts_s.clone(), ColumnData::FlatI64(vec![5]));
    let lb_ts = single_batch(ts_ms.clone(), ColumnData::FlatI64(vec![5_000, 5]));
    let (out, _) = hash_join_batches(
        &[lb_ts],
        &[ts_ms],
        &[rb_ts],
        &[ts_s],
        &JoinSpec::new(JoinKind::Inner, vec![0], vec![0]),
        &pool,
        17,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(
        collect_rows(&out),
        vec![vec![
            ScalarValue::Timestamp64 {
                ticks: 5_000,
                unit: TimeUnit::Millisecond,
                tz_id: 0,
            },
            ScalarValue::Timestamp64 {
                ticks: 5,
                unit: TimeUnit::Second,
                tz_id: 0,
            },
        ]]
    );

    // Date32 build matches Date32 probe only, rejecting Int32/Int64.
    let rb_d = single_batch(LogicalType::Date32, ColumnData::FlatI32(vec![10, 20]));
    let lb_i32 = single_batch(LogicalType::Int32, ColumnData::FlatI32(vec![10]));
    let (out, _) = hash_join_batches(
        &[lb_i32],
        &[LogicalType::Int32],
        &[rb_d],
        &[LogicalType::Date32],
        &JoinSpec::new(JoinKind::Inner, vec![0], vec![0]),
        &pool,
        19,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert!(collect_rows(&out).is_empty());
}

#[test]
fn semi_join_exact_dynamic_filter_cross_type_and_nan_bounds() {
    let pool = BudgetPool::new(usize::MAX, None);
    let rb_i64 = VectorBatch {
        columns: vec![ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(vec![1, 2, 3]),
        )],
        sel: None,
        raw_len: 3,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let lb_f64 = VectorBatch {
        columns: vec![ColumnVector::new(
            LogicalType::Float64,
            ColumnData::FlatF64(vec![1.0, 999.0]),
        )],
        sel: None,
        raw_len: 2,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let spec_semi = JoinSpec::new(JoinKind::Semi, vec![0], vec![0]).with_dynamic_filter(
        DynamicFilterPushdown {
            enabled: true,
            high_penalty_pushdown: false,
        },
    );
    let (out, _) = hash_join_batches(
        &[lb_f64],
        &[LogicalType::Float64],
        std::slice::from_ref(&rb_i64),
        &[LogicalType::Int64],
        &spec_semi,
        &pool,
        23,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(collect_rows(&out), vec![vec![ScalarValue::Float64(1.0)]]);

    let lb_date = VectorBatch {
        columns: vec![ColumnVector::new(
            LogicalType::Date32,
            ColumnData::FlatI32(vec![1, 2]),
        )],
        sel: None,
        raw_len: 2,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let (out_d, _) = hash_join_batches(
        &[lb_date],
        &[LogicalType::Date32],
        &[rb_i64],
        &[LogicalType::Int64],
        &spec_semi,
        &pool,
        23,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert!(collect_rows(&out_d).is_empty());

    // Build column containing NaN must not emit NaN bounds in DynamicFilter.
    let rb_nan = VectorBatch {
        columns: vec![ColumnVector::new(
            LogicalType::Float64,
            ColumnData::FlatF64(vec![1.0, f64::NAN, 10.0]),
        )],
        sel: None,
        raw_len: 3,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let spec_in = JoinSpec::new(JoinKind::Inner, vec![0], vec![0]).with_dynamic_filter(
        DynamicFilterPushdown {
            enabled: true,
            high_penalty_pushdown: false,
        },
    );
    let art = JoinBuildArtifact::build_from_batches(
        &[rb_nan],
        &[LogicalType::Float64],
        &spec_in,
        23,
        &pool,
        None,
    )
    .unwrap();
    let df = art.dynamic_filter().unwrap();
    assert!(df.bounds().is_none());
    assert!(df.to_scan_predicates().is_empty());
}

#[test]
fn build_sink_gates_dynamic_filter_pushdown_by_join_kind() {
    let exec = InlineExecutor;
    let clock = MonotonicClock::new();
    let build_schema = vec![LogicalType::Int64, LogicalType::Int64];
    let build_batches = [make_i64_pair_batch(&[(Some(1), 10), (Some(2), 20)])];

    for (kind, null_eq, should_publish) in [
        (JoinKind::Inner, false, true),
        (JoinKind::Right, false, true),
        (JoinKind::Semi, false, true),
        (JoinKind::Inner, true, false),
        (JoinKind::Left, false, false),
        (JoinKind::Full, false, false),
        (JoinKind::Anti, false, false),
        (JoinKind::Mark, false, false),
        (JoinKind::Single, false, false),
        (JoinKind::LeftDelim, true, false),
    ] {
        let slot = Arc::new(DynamicFilterSlot::new());
        let src = BatchSliceSource::new(build_schema.clone(), &build_batches);
        let spec = JoinSpec::new(kind, vec![0], vec![0])
            .with_null_eq(vec![null_eq])
            .with_dynamic_filter(DynamicFilterPushdown {
                enabled: true,
                high_penalty_pushdown: false,
            });
        let sink =
            Arc::new(HashJoinBuildSink::new(spec).with_dynamic_filter_slot(Arc::clone(&slot)));
        let mut g = PipelineGraph::empty(EngineConfig::default());
        g.add_source_stage(0, vec![], PipelineStage::new().with_pipeline_sink(sink));
        g.execute_dag(&[&src], &exec, &NeverCancel, &clock).unwrap();
        assert_eq!(
            slot.generation() > 0,
            should_publish,
            "unexpected slot publication for kind={kind:?}, null_eq={null_eq}"
        );
    }
}

#[test]
fn mark_join_3vl_null_eq_wide_keys_residual_grace_and_sort_merge() {
    let pool = BudgetPool::new(usize::MAX, None);

    // 1. Multi-key Mark with null_eq = [true, false]: probe (NULL, NULL) vs build (1, 2)
    //    yields FALSE (NULL IS NOT DISTINCT FROM 1 is definite FALSE).
    let schema2 = [LogicalType::Int64, LogicalType::Int64, LogicalType::Int64];
    let lb_nn = make_two_key_batch(&[(None, None, 0)]);
    let rb_12 = make_two_key_batch(&[(Some(1), Some(2), 10)]);
    let spec_neq =
        JoinSpec::new(JoinKind::Mark, vec![0, 1], vec![0, 1]).with_null_eq(vec![true, false]);
    let (out, _) = hash_join_batches(
        &[lb_nn],
        &schema2,
        &[rb_12],
        &schema2,
        &spec_neq,
        &pool,
        31,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(collect_rows(&out)[0][3], ScalarValue::Bool(false));

    // 2. Wide-key Mark (18 keys > 16) with partial NULLs.
    let make_wide = |rows: &[Vec<Option<i64>>]| -> OwnedBatch {
        let ncols = rows[0].len();
        let n = rows.len();
        let mut cols = Vec::with_capacity(ncols);
        for c in 0..ncols {
            let mut vals = Vec::with_capacity(n);
            let mut bm = ValidityBitmap::all_valid(n);
            let mut any = false;
            for (r, row) in rows.iter().enumerate() {
                match row[c] {
                    Some(v) => vals.push(v),
                    None => {
                        vals.push(0);
                        bm.set_null(r);
                        any = true;
                    }
                }
            }
            cols.push(ColumnVector::with_validity(
                LogicalType::Int64,
                ColumnData::FlatI64(vals),
                any.then_some(bm),
            ));
        }
        VectorBatch {
            columns: cols,
            sel: None,
            raw_len: n,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        }
    };
    let n_wide = 18usize;
    let wide_schema = vec![LogicalType::Int64; n_wide];
    let mut p_match = vec![Some(1); n_wide];
    p_match[17] = None; // matches build on 0..17, NULL on 17 -> UNKNOWN (NULL)
    let mut p_false = vec![Some(1); n_wide];
    p_false[0] = Some(99);
    p_false[17] = None; // definite FALSE on key 0 -> FALSE
    let b_row = vec![Some(1); n_wide];
    let keys_wide: Vec<usize> = (0..n_wide).collect();
    let (out_w, _) = hash_join_batches(
        &[make_wide(&[p_match, p_false])],
        &wide_schema,
        &[make_wide(&[b_row])],
        &wide_schema,
        &JoinSpec::new(JoinKind::Mark, keys_wide.clone(), keys_wide),
        &pool,
        37,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let w_rows = collect_rows(&out_w);
    assert_eq!(w_rows[0][n_wide], ScalarValue::Null);
    assert_eq!(w_rows[1][n_wide], ScalarValue::Bool(false));

    // 3. Mark with residual_expr: UNKNOWN key AND FALSE residual = FALSE; TRUE residual = NULL.
    let schema1 = [LogicalType::Int64, LogicalType::Int64];
    let lb_res = make_i64_pair_batch(&[(None, 10), (None, 30)]);
    let rb_res = make_i64_pair_batch(&[(Some(1), 20)]);
    let mut ra = ExprArena::new();
    let (rc1, rc3) = (ra.col(ColId(1)), ra.col(ColId(3)));
    let rid = ra.binary(BinaryOp::Gt, rc1, rc3);
    let spec_res = JoinSpec::new(JoinKind::Mark, vec![0], vec![0]).with_residual_arena(ra, rid);
    let (out_r, _) = hash_join_batches(
        &[lb_res],
        &schema1,
        &[rb_res],
        &schema1,
        &spec_res,
        &pool,
        41,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let r_rows = collect_rows(&out_r);
    assert_eq!(r_rows[0][2], ScalarValue::Bool(false)); // 10 > 20 is FALSE -> UNKNOWN AND FALSE = FALSE
    assert_eq!(r_rows[1][2], ScalarValue::Null); // 30 > 20 is TRUE -> UNKNOWN AND TRUE = NULL

    // 4. Grace spill Mark: propagate global_build_non_empty (NULL probe against non-empty non-null build)
    //    and global_build_has_null (non-null probe missing its partition while another partition has NULL).
    let spill_io = Arc::new(MemSpillIo::new(64 * 1024 * 1024));
    let tight_pool = BudgetPool::new(128 * 1024, Some(Arc::clone(&spill_io) as Arc<dyn SpillIo>));
    let lb_g = make_i64_pair_batch(&[(Some(999_999), 1), (Some(5), 2), (None, 3)]);
    let rb_non_null: Vec<(Option<i64>, i64)> = (0..4_000i64).map(|i| (Some(i), i)).collect();
    let rb_g1 = make_i64_pair_batch(&rb_non_null);
    let spec_m = JoinSpec::new(JoinKind::Mark, vec![0], vec![0]);
    let (out_g1, stats_g1) = hash_join_batches(
        std::slice::from_ref(&lb_g),
        &schema1,
        &[rb_g1],
        &schema1,
        &spec_m,
        &tight_pool,
        43,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert!(stats_g1.spilled_bytes > 0);
    assert_eq!(
        collect_rows_sorted(&out_g1),
        vec![
            vec![
                ScalarValue::Int64(5),
                ScalarValue::Int64(2),
                ScalarValue::Bool(true)
            ],
            vec![
                ScalarValue::Int64(999_999),
                ScalarValue::Int64(1),
                ScalarValue::Bool(false),
            ],
            vec![ScalarValue::Null, ScalarValue::Int64(3), ScalarValue::Null],
        ]
    );
    let mut rb_with_null = rb_non_null;
    rb_with_null.push((None, -1));
    let rb_g2 = make_i64_pair_batch(&rb_with_null);
    let (out_g2, stats_g2) = hash_join_batches(
        &[lb_g],
        &schema1,
        &[rb_g2],
        &schema1,
        &spec_m,
        &tight_pool,
        43,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert!(stats_g2.spilled_bytes > 0);
    assert_eq!(
        collect_rows_sorted(&out_g2),
        vec![
            vec![
                ScalarValue::Int64(5),
                ScalarValue::Int64(2),
                ScalarValue::Bool(true)
            ],
            vec![
                ScalarValue::Int64(999_999),
                ScalarValue::Int64(1),
                ScalarValue::Null,
            ],
            vec![ScalarValue::Null, ScalarValue::Int64(3), ScalarValue::Null],
        ]
    );
    assert_eq!(spill_io.spill_bytes(), 0);

    // 5. SortMergeJoin Mark: Left=[1], Right=[2, NULL] emits NULL, not FALSE.
    let lb_smj = make_i64_pair_batch(&[(Some(1), 10)]);
    let rb_smj = make_i64_pair_batch(&[(Some(2), 20), (None, 30)]);
    let sk = [SortKey::asc(0)];
    let ls = sort_batches(
        &[lb_smj],
        &sk,
        CmpMode::Sql3vl,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let rs = sort_batches(
        &[rb_smj],
        &sk,
        CmpMode::Sql3vl,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let smj_m =
        sort_merge_join_batches(&ls, &schema1, &rs, &schema1, &spec_m, &NeverCancel).unwrap();
    assert_eq!(
        collect_rows(&smj_m),
        vec![vec![
            ScalarValue::Int64(1),
            ScalarValue::Int64(10),
            ScalarValue::Null,
        ]]
    );
}

#[test]
fn skew_horizontal_delim_joins_and_parallel_left_delim_probe() {
    let schema = [LogicalType::Int64, LogicalType::Int64];
    // 95% heavy-hitter key 42 across 4,000 build rows triggers multi-chunk horizontal skew.
    let mut right_rows = Vec::with_capacity(4_000);
    for i in 0..4_000i64 {
        let k = if i < 3_800 { 42 } else { i };
        right_rows.push((Some(k), i));
    }
    let left_rows: Vec<(Option<i64>, i64)> = vec![
        (Some(42), 1),
        (Some(42), 2),
        (Some(3_950), 3),
        (Some(3_950), 4),
    ];
    let lb = make_i64_pair_batch(&left_rows);
    let rb = make_i64_pair_batch(&right_rows);

    let mem_pool = BudgetPool::new(usize::MAX, None);
    let spill_io = Arc::new(MemSpillIo::new(64 * 1024 * 1024));
    let tight_pool = BudgetPool::new(128 * 1024, Some(Arc::clone(&spill_io) as Arc<dyn SpillIo>));

    for kind in [JoinKind::LeftDelim, JoinKind::RightDelim] {
        let spec = JoinSpec::new(kind, vec![0], vec![0]);
        let (exp, _) = hash_join_batches(
            std::slice::from_ref(&lb),
            &schema,
            std::slice::from_ref(&rb),
            &schema,
            &spec,
            &mem_pool,
            51,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let (got, stats) = hash_join_batches(
            std::slice::from_ref(&lb),
            &schema,
            std::slice::from_ref(&rb),
            &schema,
            &spec,
            &tight_pool,
            51,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert!(
            stats.horizontal_skew_rounds >= 1,
            "expected horizontal skew round for {kind:?}"
        );
        assert_eq!(
            collect_rows_sorted(&got).len(),
            collect_rows_sorted(&exp).len(),
            "horizontal skew {kind:?} row count diverged"
        );
        if kind == JoinKind::RightDelim {
            // Heavy-hitter key 42 must appear only once per probe row across all horizontal chunks.
            let key42_matches = collect_rows(&got)
                .into_iter()
                .filter(|r| r[0] == ScalarValue::Int64(42))
                .count();
            assert_eq!(key42_matches, 2);
        }
    }
    assert_eq!(spill_io.spill_bytes(), 0);

    // Parallel HashJoinProbeOp with LeftDelim must deduplicate globally across workers.
    let exec = ThreadPoolExecutor::new(4);
    let clock = MonotonicClock::new();
    let spec_ld = JoinSpec::new(JoinKind::LeftDelim, vec![0], vec![0]);
    let art = Arc::new(
        JoinBuildArtifact::build_from_batches(
            &[make_i64_pair_batch(&[(Some(1), 100), (Some(2), 200)])],
            &schema,
            &spec_ld,
            53,
            &mem_pool,
            Some(&exec),
        )
        .unwrap(),
    );
    let probe_batches: Vec<OwnedBatch> = (0..16)
        .map(|i| make_i64_pair_batch(&[(Some(1), i), (Some(2), i + 100)]))
        .collect();
    let probe_src = BatchSliceSource::new(schema.to_vec(), &probe_batches);
    let art_for_op = Arc::clone(&art);
    let graph = PipelineGraph::new().with_operator_factory(Arc::new(move || {
        Box::new(HashJoinProbeOp::new(Arc::clone(&art_for_op)))
    }));
    let (out, _) = graph
        .execute(&probe_src, &exec, &NeverCancel, &clock)
        .unwrap();
    assert_eq!(collect_rows(&out).len(), 2);
}

#[test]
fn window_calendar_month_timestamp_range_clamping_and_saturation() {
    // 2024 is a leap year:
    // 2024-02-29 12:00:00Z = 1709208000
    // 2024-03-30 23:59:59Z = 1711843199 (minus 1 month = 2024-02-29 23:59:59Z)
    // 2024-03-31 00:00:00Z = 1711843200 (minus 1 month = 2024-02-29 00:00:00Z -> includes Feb 29 12:00!)
    let ts_ty = LogicalType::Timestamp64 {
        unit: TimeUnit::Second,
        tz_id: 0,
    };
    let batch = VectorBatch {
        columns: vec![
            ColumnVector::new(
                ts_ty.clone(),
                ColumnData::FlatI64(vec![1_709_208_000, 1_711_843_199, 1_711_843_200]),
            ),
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1, 10, 100])),
        ],
        sel: None,
        raw_len: 3,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let spec = WindowSpec::new(
        vec![],
        vec![SortKey::asc(0)],
        WindowFrame::new(
            FrameKind::Range,
            FrameBound::PrecedingInterval(FrameInterval::from_months(1)),
            FrameBound::CurrentRow,
        ),
        vec![WindowOp::Sum(1)],
    );
    let out = eval_window(
        &[batch],
        &spec,
        CmpMode::Sql3vl,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let rows = collect_rows(&out);
    let dec = |v: i128| ScalarValue::Decimal128 {
        value: v,
        precision: 38,
        scale: 0,
    };
    assert_eq!(rows[0][2], dec(1));
    assert_eq!(rows[1][2], dec(10)); // Feb 29 12:00 < Feb 29 23:59:59 -> excluded
    assert_eq!(rows[2][2], dec(111)); // Feb 29 12:00 >= Feb 29 00:00:00 -> included!

    // Extreme month offset saturates cleanly without overflow panic.
    let extreme_batch = VectorBatch {
        columns: vec![
            ColumnVector::new(ts_ty, ColumnData::FlatI64(vec![1_700_000_000])),
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![7])),
        ],
        sel: None,
        raw_len: 1,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let extreme_spec = WindowSpec::new(
        vec![],
        vec![SortKey::asc(0)],
        WindowFrame::new(
            FrameKind::Range,
            FrameBound::CurrentRow,
            FrameBound::FollowingInterval(FrameInterval::from_months(i32::MAX)),
        ),
        vec![WindowOp::Sum(1)],
    );
    let e_out = eval_window(
        &[extreme_batch],
        &extreme_spec,
        CmpMode::Sql3vl,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(collect_rows(&e_out)[0][2], dec(7));
}

#[test]
fn grouping_sets_duplicate_columns_and_bitmask_limit() {
    let pool = BudgetPool::new(usize::MAX, None);
    let schema = [LogicalType::Int64, LogicalType::Int64];
    let batch = make_i64_pair_batch(&[(Some(1), 10), (Some(1), 20), (Some(2), 30)]);

    // Duplicate column index in group_by and grouping_sets must clone safely without panicking.
    let spec_dup = AggregateSpec::with_grouping_sets(
        vec![0, 0],
        vec![AggOp::Sum(1), AggOp::Grouping(0)],
        vec![vec![0, 0], vec![0], vec![]],
    );
    let (out, _) = aggregate_batches(
        &[batch],
        &schema,
        &spec_dup,
        &pool,
        7,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(collect_rows(&out).len(), 5);

    // 64 grouping columns with GROUPING(0) must return InvalidPlan instead of overflowing i64.
    let wide_schema = vec![LogicalType::Int64; 64];
    let wide_gb: Vec<usize> = (0..64).collect();
    let wide_spec = AggregateSpec::with_grouping_sets(
        wide_gb.clone(),
        vec![AggOp::Grouping(0)],
        vec![wide_gb, vec![]],
    );
    let wide_batch = VectorBatch {
        columns: (0..64)
            .map(|_| ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![1])))
            .collect(),
        sel: None,
        raw_len: 1,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let err = aggregate_batches(
        &[wide_batch],
        &wide_schema,
        &wide_spec,
        &pool,
        7,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap_err();
    assert!(matches!(err, EngineError::InvalidPlan(_)));
}

#[test]
fn join_large_batch_exceeding_batch_size_preserves_all_rows() {
    let n = BATCH_SIZE + 500;
    let schema = [LogicalType::Int64, LogicalType::Int64];
    let left_rows: Vec<(Option<i64>, i64)> = (0..n as i64).map(|i| (Some(i % 10), i)).collect();
    let right_rows: Vec<(Option<i64>, i64)> = (0..10i64).map(|i| (Some(i), i * 10)).collect();
    let lb = make_i64_pair_batch(&left_rows);
    let rb = make_i64_pair_batch(&right_rows);
    let pool = BudgetPool::new(usize::MAX, None);

    for kind in [
        JoinKind::Semi,
        JoinKind::Mark,
        JoinKind::Left,
        JoinKind::Inner,
    ] {
        let spec =
            JoinSpec::new(kind, vec![0], vec![0]).with_dynamic_filter(DynamicFilterPushdown {
                enabled: true,
                high_penalty_pushdown: false,
            });
        let (out, _) = hash_join_batches(
            std::slice::from_ref(&lb),
            &schema,
            std::slice::from_ref(&rb),
            &schema,
            &spec,
            &pool,
            61,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        assert_eq!(
            collect_rows(&out).len(),
            n,
            "row loss on large batch {kind:?}"
        );
    }

    // Batched residual evaluation across > BATCH_SIZE candidate pairs for a single probe row.
    let single_probe = make_i64_pair_batch(&[(Some(1), 5000)]);
    let many_build: Vec<(Option<i64>, i64)> = (0..n as i64).map(|i| (Some(1), i)).collect();
    let rb_many = make_i64_pair_batch(&many_build);
    let mut ra = ExprArena::new();
    let (rc1, rc3) = (ra.col(ColId(1)), ra.col(ColId(3)));
    let rid = ra.binary(BinaryOp::Gt, rc1, rc3);
    let spec_res = JoinSpec::new(JoinKind::Inner, vec![0], vec![0]).with_residual_arena(ra, rid);
    let (out_res, _) = hash_join_batches(
        &[single_probe],
        &schema,
        &[rb_many],
        &schema,
        &spec_res,
        &pool,
        67,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(collect_rows(&out_res).len(), n);
}

#[test]
fn csv_dynamic_filter_preserves_parse_errors_when_reject_errors_enabled() {
    let csv_bytes = b"k,v\n999,not_an_int\n1,42\n";
    let schema = CsvSchema {
        columns: vec![
            stury::formats::csv::CsvColumn {
                name: "k".into(),
                logical_type: LogicalType::Int64,
            },
            stury::formats::csv::CsvColumn {
                name: "v".into(),
                logical_type: LogicalType::Int64,
            },
        ],
        delimiter: b',',
        quote: b'"',
        has_header: true,
        data_start: 4,
    };
    let slot = Arc::new(DynamicFilterSlot::new());
    slot.publish_filters(vec![Arc::new(DynamicFilter::build_from_i64(
        0,
        vec![1],
        7,
        DynamicFilterConfig::default(),
        None,
    ))]);

    // Strict mode (`reject_errors: true`): malformed non-key column on row 0 must still fail.
    let strict_src = CsvSource::new(
        csv_bytes,
        schema.clone(),
        CsvOptions {
            reject_errors: true,
            ..Default::default()
        },
        Some(&[0, 1]),
        vec![],
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap()
    .with_dynamic_filter(Arc::clone(&slot));
    let mut st = strict_src.new_worker_state();
    let mut batch = strict_src.new_batch();
    let mut morsel = strict_src.claim_morsel().unwrap();
    let err = strict_src.next_batch(&mut morsel, &mut st, &mut batch);
    assert!(err.is_err(), "expected parse error when reject_errors=true");

    // Lenient mode (`reject_errors: false`): raw dynamic filter skips row 0 and emits row 1.
    let lenient_src = CsvSource::new(
        csv_bytes,
        schema,
        CsvOptions {
            reject_errors: false,
            ..Default::default()
        },
        Some(&[0, 1]),
        vec![],
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap()
    .with_dynamic_filter(slot);
    let mut st2 = lenient_src.new_worker_state();
    let mut batch2 = lenient_src.new_batch();
    let mut morsel2 = lenient_src.claim_morsel().unwrap();
    assert!(
        lenient_src
            .next_batch(&mut morsel2, &mut st2, &mut batch2)
            .unwrap()
    );
    assert_eq!(batch2.len(), 1);
    assert_eq!(
        batch2.columns[0].slice_row_typed_scalar(0),
        ScalarValue::Int64(1)
    );
    assert_eq!(
        batch2.columns[1].slice_row_typed_scalar(0),
        ScalarValue::Int64(42)
    );
}

#[test]
fn csv_always_false_df_with_reject_errors_and_zero_col_projection() {
    let valid_csv = b"k,v\n1,10\n2,20\n";
    let bad_csv = b"k,v\n1,not_int\n2,20\n";
    let schema = CsvSchema {
        columns: vec![
            stury::formats::csv::CsvColumn {
                name: "k".into(),
                logical_type: LogicalType::Int64,
            },
            stury::formats::csv::CsvColumn {
                name: "v".into(),
                logical_type: LogicalType::Int64,
            },
        ],
        delimiter: b',',
        quote: b'"',
        has_header: true,
        data_start: 4,
    };
    let slot = Arc::new(DynamicFilterSlot::new());
    slot.publish_filters(vec![Arc::new(DynamicFilter::always_false(0, 7))]);

    // 0-column projection with `reject_errors: true` + `AlwaysFalse` DF must emit 0 rows.
    let src_zero = CsvSource::new(
        valid_csv,
        schema.clone(),
        CsvOptions {
            reject_errors: true,
            ..Default::default()
        },
        Some(&[]),
        vec![],
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap()
    .with_dynamic_filter(Arc::clone(&slot));
    let mut st = src_zero.new_worker_state();
    let mut b = src_zero.new_batch();
    let mut m = src_zero.claim_morsel().unwrap();
    assert!(!src_zero.next_batch(&mut m, &mut st, &mut b).unwrap());

    // Non-empty projection with `reject_errors: true` + `AlwaysFalse` DF must still reject bad rows.
    let src_bad = CsvSource::new(
        bad_csv,
        schema,
        CsvOptions {
            reject_errors: true,
            ..Default::default()
        },
        Some(&[0, 1]),
        vec![],
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap()
    .with_dynamic_filter(slot);
    let mut st2 = src_bad.new_worker_state();
    let mut b2 = src_bad.new_batch();
    let mut m2 = src_bad.claim_morsel().unwrap();
    assert!(src_bad.next_batch(&mut m2, &mut st2, &mut b2).is_err());
}

#[test]
fn decimal_zero_extreme_scale_and_repeated_nan_dedup_edge_cases() {
    let pool = BudgetPool::new(16 * 1024 * 1024, None);
    let one_col = |col: ColumnVector<'static>| -> OwnedBatch {
        let raw_len = col.len();
        VectorBatch {
            columns: vec![col],
            sel: None,
            raw_len,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        }
    };

    // 1. Decimal(0) with |scale| >= 39 must match Int64(0) in both PerfectArray & Unchained.
    for scale in [39i8, -39i8] {
        let dec_ty = LogicalType::Decimal {
            precision: 38,
            scale,
        };
        let left_batch = one_col(ColumnVector::new(
            dec_ty.clone(),
            ColumnData::FlatI128(vec![0, 1]),
        ));
        let right_batch = one_col(ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(vec![0, 5]),
        ));
        let spec = JoinSpec::new(JoinKind::Inner, vec![0], vec![0]);
        let (out, _) = hash_join_batches(
            &[left_batch],
            &[dec_ty],
            &[right_batch],
            &[LogicalType::Int64],
            &spec,
            &pool,
            13,
            &InlineExecutor,
            &NeverCancel,
        )
        .unwrap();
        let rows = collect_rows(&out);
        assert_eq!(
            rows.len(),
            1,
            "Decimal(0, scale={scale}) must match Int64(0)"
        );
        assert_eq!(rows[0][1], ScalarValue::Int64(0));
    }

    // 2. Repeated Float64(NaN) build keys must deduplicate in Tier 1 exact list (not bloat to Tier 2).
    let nans = one_col(ColumnVector::new(
        LogicalType::Float64,
        ColumnData::FlatF64(vec![f64::NAN; 200]),
    ));
    let spec = JoinSpec::new(JoinKind::Inner, vec![0], vec![0]).with_dynamic_filter(
        DynamicFilterPushdown {
            enabled: true,
            high_penalty_pushdown: false,
        },
    );
    let art = JoinBuildArtifact::build_from_batches(
        &[nans],
        &[LogicalType::Float64],
        &spec,
        17,
        &pool,
        None,
    )
    .unwrap();
    let df = art.dynamic_filter().expect("dynamic filter built");
    assert_eq!(df.tier(), DynamicFilterTier::Tier1Exact);
    assert_eq!(df.build_rows(), 1);

    // 3. Date32 Semi join with exact DynamicFilter matches exactly.
    let l_dates = one_col(ColumnVector::new(
        LogicalType::Date32,
        ColumnData::FlatI32(vec![100, 5000, 10000]),
    ));
    let r_dates = one_col(ColumnVector::new(
        LogicalType::Date32,
        ColumnData::FlatI32(vec![5000, 20000]),
    ));
    let spec_semi = JoinSpec::new(JoinKind::Semi, vec![0], vec![0]).with_dynamic_filter(
        DynamicFilterPushdown {
            enabled: true,
            high_penalty_pushdown: false,
        },
    );
    let (semi_out, _) = hash_join_batches(
        &[l_dates],
        &[LogicalType::Date32],
        &[r_dates],
        &[LogicalType::Date32],
        &spec_semi,
        &pool,
        19,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(
        collect_rows(&semi_out),
        vec![vec![ScalarValue::Date32(5000)]]
    );
}

#[test]
fn variant_join_typed_perfect_array_exact_in_list_and_utf8() {
    use stury::model::columnar::{
        BufferBacking, BufferBackingList, VARIANT_EMPTY_METADATA, VariantColumn, VariantMeta,
        variant_enc,
    };

    let make_variant_col = |vals: &[ScalarValue]| -> ColumnVector<'static> {
        let mut arena = Vec::new();
        let mut views = Vec::with_capacity(vals.len());
        let mut bm = ValidityBitmap::all_valid(vals.len());
        let mut any_null = false;
        let mut tmp = Vec::new();
        for (i, sc) in vals.iter().enumerate() {
            if sc.is_null() {
                bm.set_null(i);
                any_null = true;
                views.push(VariantColumn::null_view());
                continue;
            }
            tmp.clear();
            variant_enc::encode_scalar(&mut tmp, sc);
            if let Some(inline) = StringView::try_new_inline(&tmp) {
                views.push(inline);
            } else {
                let off = arena.len() as u32;
                arena.extend_from_slice(&tmp);
                views.push(StringView::new_outline(&tmp, 0, off));
            }
        }
        let mut bufs = BufferBackingList::new();
        if !arena.is_empty() {
            let _ = bufs.push(BufferBacking::from_vec(arena));
        }
        let vc = VariantColumn::from_meta_parts(
            VariantMeta::Shared(Arc::from(VARIANT_EMPTY_METADATA.as_slice())),
            views,
            bufs,
        );
        ColumnVector::with_validity(
            LogicalType::Variant,
            ColumnData::Variant(Box::new(vc)),
            any_null.then_some(bm),
        )
    };
    let one_col = |col: ColumnVector<'static>| -> OwnedBatch {
        let raw_len = col.len();
        VectorBatch {
            columns: vec![col],
            sel: None,
            raw_len,
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        }
    };
    let pool = BudgetPool::new(16 * 1024 * 1024, None);
    let df_spec = JoinSpec::new(JoinKind::Inner, vec![0], vec![0]).with_dynamic_filter(
        DynamicFilterPushdown {
            enabled: true,
            high_penalty_pushdown: false,
        },
    );

    // 1. Variant probe JOIN dense Int64 build (PerfectArray + ExactDenseBitset DF).
    let v_probe_dense = one_col(make_variant_col(&[
        ScalarValue::Int64(1),
        ScalarValue::Float64(2.0),
        ScalarValue::Decimal128 {
            value: 300,
            precision: 10,
            scale: 2,
        },
        ScalarValue::Float64(2.5),
        ScalarValue::Utf8("1".into()),
        ScalarValue::Null,
    ]));
    let i64_build_dense = one_col(ColumnVector::new(
        LogicalType::Int64,
        ColumnData::FlatI64(vec![1, 2, 3, 4, 5]),
    ));
    let art_dense = JoinBuildArtifact::build_from_batches(
        std::slice::from_ref(&i64_build_dense),
        &[LogicalType::Int64],
        &df_spec,
        11,
        &pool,
        None,
    )
    .unwrap();
    assert_eq!(art_dense.table_kind(), JoinTableKind::PerfectArray);
    let (out_dense, _) = hash_join_batches(
        &[v_probe_dense],
        &[LogicalType::Variant],
        &[i64_build_dense],
        &[LogicalType::Int64],
        &df_spec,
        &pool,
        11,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let mut matched_dense: Vec<i64> = collect_rows(&out_dense)
        .into_iter()
        .map(|r| match r[1] {
            ScalarValue::Int64(v) => v,
            ref other => panic!("expected Int64, got {other:?}"),
        })
        .collect();
    matched_dense.sort_unstable();
    assert_eq!(matched_dense, vec![1, 2, 3]);

    // 2. Variant probe JOIN sparse Int64 build (Unchained + <= 150 ExactInList DF).
    let v_probe_sparse = one_col(make_variant_col(&[
        ScalarValue::Int64(10_000),
        ScalarValue::Float64(50_000.0),
        ScalarValue::Decimal128 {
            value: 9_000_000,
            precision: 12,
            scale: 2,
        },
        ScalarValue::Float64(10_000.5),
    ]));
    let i64_build_sparse = one_col(ColumnVector::new(
        LogicalType::Int64,
        ColumnData::FlatI64(vec![10_000, 50_000, 90_000]),
    ));
    let (out_sparse, _) = hash_join_batches(
        &[v_probe_sparse],
        &[LogicalType::Variant],
        &[i64_build_sparse],
        &[LogicalType::Int64],
        &df_spec,
        &pool,
        13,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let mut matched_sparse: Vec<i64> = collect_rows(&out_sparse)
        .into_iter()
        .map(|r| match r[1] {
            ScalarValue::Int64(v) => v,
            ref other => panic!("expected Int64, got {other:?}"),
        })
        .collect();
    matched_sparse.sort_unstable();
    assert_eq!(matched_sparse, vec![10_000, 50_000, 90_000]);

    // 3. Int64 probe JOIN Variant build (<= 150 ExactInList DF with Variant scalars).
    let i64_probe = one_col(ColumnVector::new(
        LogicalType::Int64,
        ColumnData::FlatI64(vec![10, 20, 30, 40]),
    ));
    let v_build_num = one_col(make_variant_col(&[
        ScalarValue::Int64(10),
        ScalarValue::Float64(20.0),
        ScalarValue::Decimal128 {
            value: 3000,
            precision: 10,
            scale: 2,
        },
        ScalarValue::Utf8("not-a-number".into()),
    ]));
    let (out_i64_v, _) = hash_join_batches(
        &[i64_probe],
        &[LogicalType::Int64],
        &[v_build_num],
        &[LogicalType::Variant],
        &df_spec,
        &pool,
        17,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let mut matched_i64_v: Vec<i64> = collect_rows(&out_i64_v)
        .into_iter()
        .map(|r| match r[0] {
            ScalarValue::Int64(v) => v,
            ref other => panic!("expected Int64, got {other:?}"),
        })
        .collect();
    matched_i64_v.sort_unstable();
    assert_eq!(matched_i64_v, vec![10, 20, 30]);

    // 4. Utf8 probe JOIN Variant build (<= 150 ExactInList DF `may_match_bytes`).
    let mut s_views = Vec::new();
    let mut s_arena = Vec::new();
    for s in [
        "alpha",
        "gamma",
        "beta_long_string_value",
        "missing_long_string",
    ] {
        let b = s.as_bytes();
        if let Some(sv) = StringView::try_new_inline(b) {
            s_views.push(sv);
        } else {
            let off = s_arena.len() as u32;
            s_arena.extend_from_slice(b);
            s_views.push(StringView::new_outline(b, 0, off));
        }
    }
    let mut s_bufs = BufferBackingList::new();
    let _ = s_bufs.push(BufferBacking::from_vec(s_arena));
    let utf8_probe = one_col(ColumnVector::new(
        LogicalType::Utf8,
        ColumnData::StringView {
            views: s_views,
            buffers: s_bufs,
        },
    ));
    let v_build_str = one_col(make_variant_col(&[
        ScalarValue::Utf8("alpha".into()),
        ScalarValue::Utf8("beta_long_string_value".into()),
        ScalarValue::Int64(42),
    ]));
    let (out_str_v, _) = hash_join_batches(
        &[utf8_probe],
        &[LogicalType::Utf8],
        &[v_build_str],
        &[LogicalType::Variant],
        &df_spec,
        &pool,
        19,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let mut matched_str: Vec<String> = collect_rows(&out_str_v)
        .into_iter()
        .map(|r| match &r[0] {
            ScalarValue::Utf8(s) => s.clone(),
            other => panic!("expected Utf8, got {other:?}"),
        })
        .collect();
    matched_str.sort();
    assert_eq!(
        matched_str,
        vec![
            String::from("alpha"),
            String::from("beta_long_string_value")
        ]
    );
}

#[test]
fn inline_unchained_sparse_i64_f64_joins_and_pipeline_df_pushdown() {
    let exec = ThreadPoolExecutor::new(4);
    let clock = MonotonicClock::new();
    let pool = BudgetPool::new(64 * 1024 * 1024, None);

    // Sparse keys spanning > PERFECT_ARRAY_MAX_SPAN so `UnchainedTable` inline `(i64, f64)` path
    // is chosen (skipping `RowBlockStore`), including duplicate build keys.
    let make_i64_f64 = |rows: &[(i64, f64)]| -> OwnedBatch {
        let mut ks = Vec::with_capacity(rows.len());
        let mut vs = Vec::with_capacity(rows.len());
        for &(k, v) in rows {
            ks.push(k);
            vs.push(v);
        }
        VectorBatch {
            columns: vec![
                ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(ks)),
                ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(vs)),
            ],
            sel: None,
            raw_len: rows.len(),
            batch_seq: 0,
            batch_sub_seq: 0,
            outlier_mask: None,
            outlier_rows: None,
        }
    };

    let build_rows: Vec<(i64, f64)> = (0..20_000i64)
        .map(|i| (i * 1_000_003, (i as f64) * 0.5))
        .chain(std::iter::once((0i64, 999.25))) // duplicate key 0
        .collect();
    let probe_rows: Vec<(i64, f64)> = (0..5_000i64)
        .map(|i| {
            let k = if i % 5 == 0 {
                (i / 5) * 1_000_003
            } else {
                i * 1_000_003 + 7
            };
            (k, i as f64)
        })
        .collect();
    let schema = vec![LogicalType::Int64, LogicalType::Float64];
    let build_batches: Vec<OwnedBatch> = build_rows
        .chunks(BATCH_SIZE)
        .enumerate()
        .map(|(seq, c)| {
            let mut b = make_i64_f64(c);
            b.batch_seq = seq as u64;
            b
        })
        .collect();
    let probe_batches: Vec<OwnedBatch> = probe_rows
        .chunks(BATCH_SIZE)
        .enumerate()
        .map(|(seq, c)| {
            let mut b = make_i64_f64(c);
            b.batch_seq = seq as u64;
            b
        })
        .collect();

    // Inner: 1000 matching probe rows (key 0 matches twice -> 1001 rows).
    let inner_spec = JoinSpec::new(JoinKind::Inner, vec![0], vec![0]).with_dynamic_filter(
        DynamicFilterPushdown {
            enabled: true,
            high_penalty_pushdown: false,
        },
    );
    let (inner_out, _) = hash_join_batches(
        &probe_batches,
        &schema,
        &build_batches,
        &schema,
        &inner_spec,
        &pool,
        42,
        &exec,
        &NeverCancel,
    )
    .unwrap();
    let inner_rows = collect_rows(&inner_out);
    assert_eq!(inner_rows.len(), 1001);
    for r in &inner_rows {
        assert_eq!(r[0], r[2]);
    }

    // Left: 5000 probe rows + 1 extra row from duplicate key 0 -> 5001 rows.
    let (left_out, _) = hash_join_batches(
        &probe_batches,
        &schema,
        &build_batches,
        &schema,
        &JoinSpec::new(JoinKind::Left, vec![0], vec![0]),
        &pool,
        42,
        &exec,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(collect_rows(&left_out).len(), 5001);

    // Semi: 1000 rows; Anti: 4000 rows.
    let (semi_out, _) = hash_join_batches(
        &probe_batches,
        &schema,
        &build_batches,
        &schema,
        &JoinSpec::new(JoinKind::Semi, vec![0], vec![0]),
        &pool,
        42,
        &exec,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(collect_rows(&semi_out).len(), 1000);

    let (anti_out, _) = hash_join_batches(
        &probe_batches,
        &schema,
        &build_batches,
        &schema,
        &JoinSpec::new(JoinKind::Anti, vec![0], vec![0]),
        &pool,
        42,
        &exec,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(collect_rows(&anti_out).len(), 4000);

    // PipelineGraph with HashJoinBuildSink + DynamicFilterSlot + HashJoinProbeOp matches exact inner rows.
    let slot = Arc::new(DynamicFilterSlot::new());
    let build_src = BatchSliceSource::new(schema.clone(), &build_batches);
    let build_sink =
        Arc::new(HashJoinBuildSink::new(inner_spec).with_dynamic_filter_slot(Arc::clone(&slot)));
    let mut bg = PipelineGraph::empty(EngineConfig::default());
    let s0 = bg.add_source_stage(
        0,
        vec![],
        PipelineStage::new().with_pipeline_sink(build_sink),
    );
    let (_, arts, _) = bg
        .execute_dag(&[&build_src], &exec, &NeverCancel, &clock)
        .unwrap();
    let art = arts.custom::<JoinBuildArtifact>(s0).unwrap();
    assert_eq!(art.build_rows(), build_rows.len());
    assert_eq!(art.table_kind(), JoinTableKind::Unchained);
    assert_eq!(
        art.dynamic_filter().unwrap().tier(),
        DynamicFilterTier::Tier2Sbbf256
    );
    let probe_src = BatchSliceSource::new(schema, &probe_batches);
    let art_op = Arc::clone(&art);
    let pg = PipelineGraph::new().with_operator_factory(Arc::new(move || {
        Box::new(HashJoinProbeOp::new(Arc::clone(&art_op)))
    }));
    let (pipe_out, _) = pg.execute(&probe_src, &exec, &NeverCancel, &clock).unwrap();
    assert_eq!(collect_rows(&pipe_out).len(), 1001);
}

#[test]
fn parallel_hash_join_probe_op_with_limit_sink_preserves_batch_seq_and_order() {
    let schema = vec![LogicalType::Int64, LogicalType::Int64];
    let pool = BudgetPool::new(usize::MAX, None);
    let exec = ThreadPoolExecutor::new(4);
    let clock = MonotonicClock::new();

    // Build side matches keys 1..=63 (key 0 is intentionally unmatched so batch_seq = 0 emits 0
    // rows while batch_seq = 1..64 each emit 5 rows, directly exercising LimitSink cutoff_seq).
    let build_rows: Vec<(Option<i64>, i64)> = (1..64i64).map(|k| (Some(k), k * 1000)).collect();
    let build_batch = make_i64_pair_batch(&build_rows);
    let spec = JoinSpec::new(JoinKind::Inner, vec![0], vec![0]);
    let art = Arc::new(
        JoinBuildArtifact::build_from_batches(
            std::slice::from_ref(&build_batch),
            &schema,
            &spec,
            42,
            &pool,
            Some(&exec),
        )
        .unwrap(),
    );

    let probe_batches: Vec<OwnedBatch> = (0..64u64)
        .map(|seq| {
            let rows: Vec<(Option<i64>, i64)> = (0..5i64)
                .map(|r| (Some(seq as i64), (seq as i64) * 100 + r))
                .collect();
            let mut b = make_i64_pair_batch(&rows);
            b.batch_seq = seq;
            b
        })
        .collect();

    let expected_limit15: Vec<Vec<ScalarValue>> = (1..=3i64)
        .flat_map(|seq| {
            (0..5i64).map(move |r| {
                vec![
                    ScalarValue::Int64(seq),
                    ScalarValue::Int64(seq * 100 + r),
                    ScalarValue::Int64(seq),
                    ScalarValue::Int64(seq * 1000),
                ]
            })
        })
        .collect();

    for _ in 0..8 {
        let probe_src = BatchSliceSource::new(schema.clone(), &probe_batches);
        let art_op = Arc::clone(&art);
        let pg = PipelineGraph::new()
            .with_operator_factory(Arc::new(move || {
                Box::new(HashJoinProbeOp::new(Arc::clone(&art_op)))
            }))
            .with_pipeline_sink(Arc::new(LimitSink::new(15)));
        let (out, _) = pg.execute(&probe_src, &exec, &NeverCancel, &clock).unwrap();
        assert_eq!(collect_rows(&out), expected_limit15);
    }

    // Verify multi-chunk per-batch expansion assigns monotonic batch_sub_seq and preserves exact
    // deterministic order under parallel Collect and LimitSink.
    let dup_build_rows: Vec<(Option<i64>, i64)> = (0..4i64)
        .flat_map(|k| (0..1200i64).map(move |m| (Some(k), k * 10_000 + m)))
        .collect();
    let dup_build_batch = make_i64_pair_batch(&dup_build_rows);
    let dup_art = Arc::new(
        JoinBuildArtifact::build_from_batches(
            std::slice::from_ref(&dup_build_batch),
            &schema,
            &spec,
            7,
            &pool,
            Some(&exec),
        )
        .unwrap(),
    );
    let dup_probes: Vec<OwnedBatch> = (0..4u64)
        .map(|seq| {
            // 3 probe rows * 1200 matching build rows = 3600 rows > BATCH_SIZE -> multiple sub_seqs.
            let rows = vec![
                (Some(seq as i64), (seq as i64) * 10),
                (Some(seq as i64), (seq as i64) * 10 + 1),
                (Some(seq as i64), (seq as i64) * 10 + 2),
            ];
            let mut b = make_i64_pair_batch(&rows);
            b.batch_seq = seq;
            b
        })
        .collect();

    let dup_src = BatchSliceSource::new(schema.clone(), &dup_probes);
    let dup_op = Arc::clone(&dup_art);
    let (all_out, _) = PipelineGraph::new()
        .with_operator_factory(Arc::new(move || {
            Box::new(HashJoinProbeOp::new(Arc::clone(&dup_op)))
        }))
        .with_sink(Sink::Collect)
        .execute(&dup_src, &exec, &NeverCancel, &clock)
        .unwrap();
    assert_eq!(collect_rows(&all_out).len(), 4 * 3600);
    // Chunks must be strictly ordered by (batch_seq, batch_sub_seq) and cover multi-chunk sub_seqs.
    assert!(all_out.iter().any(|b| b.batch_sub_seq > 0));
    for w in all_out.windows(2) {
        assert!(
            w[0].seq() < w[1].seq(),
            "expected strictly increasing BatchSeq: {:?} vs {:?}",
            w[0].seq(),
            w[1].seq()
        );
    }

    let dup_lim_src = BatchSliceSource::new(schema, &dup_probes);
    let dup_op2 = Arc::clone(&dup_art);
    let (lim_out, _) = PipelineGraph::new()
        .with_operator_factory(Arc::new(move || {
            Box::new(HashJoinProbeOp::new(Arc::clone(&dup_op2)))
        }))
        .with_pipeline_sink(Arc::new(LimitSink::new(5000)))
        .execute(&dup_lim_src, &exec, &NeverCancel, &clock)
        .unwrap();
    let expected_first_5000: Vec<Vec<ScalarValue>> =
        collect_rows(&all_out).into_iter().take(5000).collect();
    assert_eq!(collect_rows(&lim_out), expected_first_5000);
}

#[test]
fn decimal_flat_i128_parallel_row_store_and_inline_hash_join_parity() {
    use stury::host::ThreadPoolExecutor;

    let dec10_2 = LogicalType::Decimal {
        precision: 10,
        scale: 2,
    };
    let build_schema = vec![LogicalType::Int64, dec10_2.clone()];
    let probe_schema = vec![LogicalType::Int64];

    // 1. Parallel RowBlockStore build with >= 8_192 rows and Decimal(10, 2) backed by FlatI128.
    let n = 8_200usize;
    let build_dense = VectorBatch {
        columns: vec![
            ColumnVector::new(
                LogicalType::Int64,
                ColumnData::FlatI64((0..n as i64).collect()),
            ),
            ColumnVector::new(
                dec10_2.clone(),
                ColumnData::FlatI128((0..n as i128).map(|i| i * 100 + 25).collect()),
            ),
        ],
        sel: None,
        raw_len: n,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let probe_dense = VectorBatch {
        columns: vec![ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(vec![0, 4096, 8199]),
        )],
        sel: None,
        raw_len: 3,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let pool = BudgetPool::new(usize::MAX, None);
    let exec = ThreadPoolExecutor::new(2);
    let spec = JoinSpec::new(JoinKind::Inner, vec![0], vec![0]);
    let (out, _) = hash_join_batches(
        &[probe_dense],
        &probe_schema,
        &[build_dense],
        &build_schema,
        &spec,
        &pool,
        17,
        &exec,
        &NeverCancel,
    )
    .unwrap();
    let mut rows = collect_rows(&out);
    rows.sort_by_key(|r| match r[0] {
        ScalarValue::Int64(k) => k,
        _ => -1,
    });
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0][0], ScalarValue::Int64(0));
    assert_eq!(rows[1][0], ScalarValue::Int64(4096));
    assert_eq!(rows[2][0], ScalarValue::Int64(8199));

    // 2. Sparse Int64 keys with Decimal(10, 2) in FlatI128 must not hit inline-layout mismatch.
    let build_sparse = VectorBatch {
        columns: vec![
            ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![0, 2_000_000])),
            ColumnVector::new(dec10_2, ColumnData::FlatI128(vec![1234, 5678])),
        ],
        sel: None,
        raw_len: 2,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let probe_sparse = VectorBatch {
        columns: vec![ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(vec![0, 2_000_000]),
        )],
        sel: None,
        raw_len: 2,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };
    let (sparse_out, _) = hash_join_batches(
        &[probe_sparse],
        &probe_schema,
        &[build_sparse],
        &build_schema,
        &spec,
        &pool,
        19,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    let mut srows = collect_rows(&sparse_out);
    srows.sort_by_key(|r| match r[0] {
        ScalarValue::Int64(k) => k,
        _ => -1,
    });
    assert_eq!(srows.len(), 2);
    assert_eq!(srows[0][0], ScalarValue::Int64(0));
    assert_eq!(srows[1][0], ScalarValue::Int64(2_000_000));
}

#[test]
fn grace_spill_mark_join_preserves_null_marks_with_build_null() {
    // Single-key non-residual Mark join under Grace spill must mark every unmatched
    // non-NULL probe row as NULL (UNKNOWN) whenever ANY build partition contains a NULL key.
    let probe_keys: Vec<i64> = (0..500).map(|i| i * 2).collect();
    let probe_batch = VectorBatch {
        columns: vec![ColumnVector::new(
            LogicalType::Int64,
            ColumnData::FlatI64(probe_keys),
        )],
        sel: None,
        raw_len: 500,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };

    let mut build_keys: Vec<i64> = (0..1200).map(|i| i * 2 + 1).collect();
    build_keys.push(0);
    let mut build_bm = ValidityBitmap::all_valid(1201);
    build_bm.set_null(1200);
    let build_batch = VectorBatch {
        columns: vec![ColumnVector::with_validity(
            LogicalType::Int64,
            ColumnData::FlatI64(build_keys),
            Some(build_bm),
        )],
        sel: None,
        raw_len: 1201,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };

    let schema = [LogicalType::Int64];
    let spec = JoinSpec::new(JoinKind::Mark, vec![0], vec![0]);

    let count_marks = |batches: &[OwnedBatch]| -> (usize, usize, usize) {
        let (mut t, mut f, mut n) = (0usize, 0usize, 0usize);
        for row in collect_rows(batches) {
            match row[1] {
                ScalarValue::Bool(true) => t += 1,
                ScalarValue::Bool(false) => f += 1,
                ScalarValue::Null => n += 1,
                ref other => panic!("unexpected mark value: {other:?}"),
            }
        }
        (t, f, n)
    };

    let mem_pool = BudgetPool::new(16 * 1024 * 1024, None);
    let (mem_out, _) = hash_join_batches(
        std::slice::from_ref(&probe_batch),
        &schema,
        std::slice::from_ref(&build_batch),
        &schema,
        &spec,
        &mem_pool,
        42,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert_eq!(count_marks(&mem_out), (0, 0, 500));

    let spill_io: Arc<dyn SpillIo> = Arc::new(MemSpillIo::new(16 * 1024 * 1024));
    let spill_pool = BudgetPool::new(48 * 1024, Some(spill_io));
    let (spill_out, stats) = hash_join_batches(
        std::slice::from_ref(&probe_batch),
        &schema,
        std::slice::from_ref(&build_batch),
        &schema,
        &spec,
        &spill_pool,
        42,
        &InlineExecutor,
        &NeverCancel,
    )
    .unwrap();
    assert!(
        stats.spilled_bytes > 0,
        "expected Grace spill to engage, got stats={stats:?}"
    );
    assert_eq!(count_marks(&spill_out), (0, 0, 500));
}

#[test]
fn join_build_parallel_handles_fallback_and_nested_active_workers() {
    use stury::host::Executor;

    struct FallbackExec {
        reported: usize,
        active: usize,
    }
    impl Executor for FallbackExec {
        fn parallelism(&self) -> usize {
            self.reported
        }
        fn run_parallel(&self, workers: usize, task: &(dyn Fn(usize, usize) + Sync)) {
            let a = self.active.min(workers).max(1);
            for wid in 0..a {
                task(wid, a);
            }
        }
    }

    const N: usize = 20_000;
    let schema = [LogicalType::Int64, LogicalType::Int64];
    let pool = BudgetPool::new(usize::MAX, None);

    // Dense keys (0..N) exercise `PerfectArrayTable::build_from_store_parallel` -> `parallel_range_chunks`.
    let dense_rows: Vec<(Option<i64>, i64)> = (0..N as i64).map(|i| (Some(i), i * 3)).collect();
    let dense_build = make_i64_pair_batch(&dense_rows);
    let dense_probe = make_i64_pair_batch(&dense_rows);
    let spec_perfect = JoinSpec::new(JoinKind::Inner, vec![0], vec![0]);

    // Sparse keys with `JoinKind::Right` exercise `RowBlockStore` + `UnchainedTable` -> `parallel_range_chunks`.
    let sparse_rows: Vec<(Option<i64>, i64)> =
        (0..N as i64).map(|i| (Some(i * 1_000), i * 5)).collect();
    let sparse_build = make_i64_pair_batch(&sparse_rows);
    let sparse_probe = make_i64_pair_batch(&sparse_rows);
    let spec_unchained = JoinSpec::new(JoinKind::Right, vec![0], vec![0]);

    let verify_exec = |exec: &dyn Executor| {
        let art_perfect = JoinBuildArtifact::build_from_batches(
            std::slice::from_ref(&dense_build),
            &schema,
            &spec_perfect,
            101,
            &pool,
            Some(exec),
        )
        .unwrap();
        assert_eq!(art_perfect.table_kind(), JoinTableKind::PerfectArray);
        let (out_p, _) = hash_join_batches(
            std::slice::from_ref(&dense_probe),
            &schema,
            std::slice::from_ref(&dense_build),
            &schema,
            &spec_perfect,
            &pool,
            101,
            exec,
            &NeverCancel,
        )
        .unwrap();
        let matched_p: usize = out_p.iter().map(VectorBatch::len).sum();
        assert_eq!(matched_p, N);

        let art_unchained = JoinBuildArtifact::build_from_batches(
            std::slice::from_ref(&sparse_build),
            &schema,
            &spec_unchained,
            202,
            &pool,
            Some(exec),
        )
        .unwrap();
        assert_eq!(art_unchained.table_kind(), JoinTableKind::Unchained);
        let (out_u, _) = hash_join_batches(
            std::slice::from_ref(&sparse_probe),
            &schema,
            std::slice::from_ref(&sparse_build),
            &schema,
            &spec_unchained,
            &pool,
            202,
            exec,
            &NeverCancel,
        )
        .unwrap();
        let matched_u: usize = out_u.iter().map(VectorBatch::len).sum();
        assert_eq!(matched_u, N);
    };

    for active in [1usize, 2] {
        let fb = FallbackExec {
            reported: 4,
            active,
        };
        verify_exec(&fb);
    }

    // Real nested `ThreadPoolExecutor::new(4)` call triggers deterministic `active = 1` fallback.
    let tp = ThreadPoolExecutor::new(4);
    tp.run_parallel(4, &|wid, _| {
        if wid == 0 {
            verify_exec(&tp);
        }
    });
}
