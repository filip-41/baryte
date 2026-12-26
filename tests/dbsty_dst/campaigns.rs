//! VOPR Deterministic Simulation Testing (DST) campaigns for `.dbsty/`:
//!
//! 1. Exhaustive `OnWriteOp(k)` & `OnSyncOp(k)` crash-prefix sweeps across `DropAllUnsynced`,
//!    `TearAllUnsynced`, and `ReorderSubset`.
//! 2. Multi-seed randomized VOPR sweep (48 seeds) mixing `WriteTx`, `OptimisticTx`, pinned
//!    `ReadTx`, `step_maintenance`, `ENOSPC`, `WouldBlock`, `ShortIo`, `FsyncGate`, clock skew,
//!    and mid-flight power losses.
//! 3. Bit-rot corruption sweep across `CURRENT` (single-slot ping-pong survival & dual-slot
//!    rejection), `MANIFEST`, `WAL` (interior vs tail), `VLOG`, `INDEX`, and `SEG-*.sty`.
//! 4. Focused MVCC Snapshot Isolation, 64-slot `SnapshotTracker`, `OptimisticTx` FCW beyond the
//!    256-entry `ConflictRing`, pinned-VLog GC safety, and zero space/file leak verification.

use std::sync::Arc;

use stury::host::{Clock, IoError, StoreVfs};
use stury::model::columnar::{LogicalType, ScalarValue};
use stury::ops::query::{QueryEngine, TableSource};
use stury::ops::store::{
    ColumnSpec, CommitSeq, DbEngine, DbError, DbOptions, DbTableSource, Durability, EngineState,
    IndexKind, ReadTx, SearchOptions, TxError,
};

use crate::oracle::{ModelOp, ShadowOracle};
use crate::sim_vfs::{
    CrashPolicy, CrashTrigger, FaultConfig, FaultRule, FaultSchedule, InjectedFault, OpKind,
    SectorSize, SimClock, SimRng, SimVfs,
};

// ============================================================================
// Shared Schema & Row Helpers
// ============================================================================

fn users_cols() -> Vec<ColumnSpec> {
    vec![
        ColumnSpec {
            name: String::from("id"),
            logical_type: LogicalType::Int64,
            nullable: false,
        },
        ColumnSpec {
            name: String::from("name"),
            logical_type: LogicalType::Utf8,
            nullable: true,
        },
        ColumnSpec {
            name: String::from("score"),
            logical_type: LogicalType::Float64,
            nullable: true,
        },
    ]
}

fn blobs_cols() -> Vec<ColumnSpec> {
    vec![
        ColumnSpec {
            name: String::from("id"),
            logical_type: LogicalType::Int64,
            nullable: false,
        },
        ColumnSpec {
            name: String::from("tag"),
            logical_type: LogicalType::Utf8,
            nullable: false,
        },
        ColumnSpec {
            name: String::from("payload"),
            logical_type: LogicalType::Utf8,
            nullable: true,
        },
    ]
}

fn user_row(id: i64, name: Option<&str>, score: Option<f64>) -> Vec<ScalarValue> {
    vec![
        ScalarValue::Int64(id),
        name.map_or(ScalarValue::Null, |s| ScalarValue::Utf8(String::from(s))),
        score.map_or(ScalarValue::Null, ScalarValue::Float64),
    ]
}

fn blob_row(id: i64, tag: &str, payload: &str) -> Vec<ScalarValue> {
    vec![
        ScalarValue::Int64(id),
        ScalarValue::Utf8(String::from(tag)),
        ScalarValue::Utf8(String::from(payload)),
    ]
}

fn large_payload(tag: &str, len: usize) -> String {
    let mut s = String::with_capacity(len + tag.len() + 4);
    s.push_str(tag);
    s.push(':');
    let pat = b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ-_";
    for i in 0..len {
        s.push(pat[(i.wrapping_mul(17).wrapping_add(tag.len())) % pat.len()] as char);
    }
    s
}

fn compact_opts(seed: u64, durability: Durability) -> DbOptions {
    let mut opts = DbOptions::read_write();
    opts.init_seed = seed;
    opts.durability = durability;
    opts.page_size_exp = 12; // 4 KiB pages for faster splits & tighter space-leak checks
    opts.memtable_flush_bytes = 2048;
    opts.wal_checkpoint_bytes = 16 * 1024;
    opts.vlog_threshold_bytes = 512; // >1 KiB payloads always hit VLOG
    opts.vlog_rollover_bytes = 16 * 1024;
    opts.manifest_rollover_bytes = 32 * 1024;
    opts.l0_compaction_trigger = 2;
    opts.auto_maintenance_mult = 0;
    opts
}

fn apply_model_ops_to_write_tx(
    tx: &mut stury::ops::store::WriteTx<'_>,
    ops: &[ModelOp],
) -> Result<(), TxError> {
    for op in ops {
        match op {
            ModelOp::CreateTable {
                name,
                columns,
                pk_cols,
            } => {
                let _ = tx.create_table(name, columns.clone(), pk_cols.clone())?;
            }
            ModelOp::DropTable { name } => {
                tx.drop_table(name)?;
            }
            ModelOp::CreateIndex {
                table,
                name,
                cols,
                kind,
            } => {
                let _ = tx.create_index(table, name, cols.clone(), *kind)?;
            }
            ModelOp::DropIndex { name } => {
                tx.drop_index(name)?;
            }
            ModelOp::Put { table, row } => {
                tx.put(table, row.clone())?;
            }
            ModelOp::Delete { table, pk } => {
                tx.delete(table, pk)?;
            }
        }
    }
    Ok(())
}

/// Executes a single `WriteTx` tracked by `oracle`. Returns `Ok(seq)` if committed, or
/// `Err(err)` if aborted or crashed.
fn exec_tracked_write(
    db: &Arc<DbEngine>,
    oracle: &mut ShadowOracle,
    durability: Durability,
    ops: Vec<ModelOp>,
    speculative_rollback_ops: Option<Vec<ModelOp>>,
) -> Result<CommitSeq, TxError> {
    let mut w = db.begin_write()?;
    apply_model_ops_to_write_tx(&mut w, &ops)?;
    if let Some(rolled_back) = speculative_rollback_ops {
        let sp = w.savepoint();
        apply_model_ops_to_write_tx(&mut w, &rolled_back)?;
        w.rollback_to(sp);
    }
    oracle.stage_commit(ops);
    match w.commit() {
        Ok(seq) => {
            oracle.confirm_staged(seq, durability);
            Ok(seq)
        }
        Err(e) => {
            // If engine is still Ready (e.g. StorageFull clean abort before WAL write),
            // discard staged commit; if poisoned/detached (crash), keep staged as InFlight!
            if db.state() == EngineState::Ready {
                oracle.discard_staged();
            }
            Err(e)
        }
    }
}

// ============================================================================
// Campaign 1: Exhaustive OnWriteOp(k) & OnSyncOp(k) Crash-Prefix Sweep
// ============================================================================

/// Runs a rich deterministic lifecycle workload exercising bootstrap, DDL, multi-row inline puts,
/// large (`>1 KiB`) VLog puts, deletes, savepoint rollback, flush to `SEG-*.sty`, L0 compaction,
/// VLog GC, and clean shutdown. Returns `true` if the full workload completed without crashing.
fn run_crash_prefix_workload(
    vfs: &Arc<SimVfs>,
    opts: &DbOptions,
    oracle: &mut ShadowOracle,
) -> bool {
    let Ok(db) = DbEngine::open(Arc::clone(vfs) as Arc<dyn StoreVfs>, opts.clone()) else {
        return false;
    };

    // Commit 1: DDL + multi-row inline puts + >1 KiB VLog put.
    let c1 = vec![
        ModelOp::CreateTable {
            name: String::from("users"),
            columns: users_cols(),
            pk_cols: vec![0],
        },
        ModelOp::CreateTable {
            name: String::from("blobs"),
            columns: blobs_cols(),
            pk_cols: vec![0],
        },
        ModelOp::CreateIndex {
            table: String::from("users"),
            name: String::from("idx_users_name_uniq"),
            cols: vec![1],
            kind: IndexKind::Unique,
        },
        ModelOp::CreateIndex {
            table: String::from("users"),
            name: String::from("idx_users_name_srch"),
            cols: vec![1],
            kind: IndexKind::Search,
        },
        ModelOp::CreateIndex {
            table: String::from("blobs"),
            name: String::from("idx_blobs_tag"),
            cols: vec![1],
            kind: IndexKind::Secondary,
        },
        ModelOp::CreateIndex {
            table: String::from("blobs"),
            name: String::from("idx_blobs_srch"),
            cols: vec![1, 2],
            kind: IndexKind::Search,
        },
        ModelOp::Put {
            table: String::from("users"),
            row: user_row(1, Some("alice"), Some(10.5)),
        },
        ModelOp::Put {
            table: String::from("users"),
            row: user_row(2, Some("bob"), None),
        },
        ModelOp::Put {
            table: String::from("users"),
            row: user_row(3, None, Some(-0.0)),
        },
        ModelOp::Put {
            table: String::from("users"),
            row: user_row(6, None, Some(6.0)),
        },
        ModelOp::Put {
            table: String::from("blobs"),
            row: blob_row(100, "v1", &large_payload("b100_v1", 1200)),
        },
    ];
    if exec_tracked_write(&db, oracle, opts.durability, c1, None).is_err() {
        return false;
    }

    // Commit 2: savepoint rollback + overwrite + second >1 KiB VLog row + delete.
    let c2 = vec![
        ModelOp::Put {
            table: String::from("users"),
            row: user_row(1, Some("alice_v2"), Some(22.25)),
        },
        ModelOp::Delete {
            table: String::from("users"),
            pk: vec![ScalarValue::Int64(3)],
        },
        ModelOp::Put {
            table: String::from("blobs"),
            row: blob_row(200, "v1", &large_payload("b200_v1", 1350)),
        },
    ];
    let rollback_ops = vec![
        ModelOp::Put {
            table: String::from("users"),
            row: user_row(999, Some("ghost_rolled_back"), Some(999.0)),
        },
        ModelOp::Delete {
            table: String::from("users"),
            pk: vec![ScalarValue::Int64(2)],
        },
    ];
    if exec_tracked_write(&db, oracle, opts.durability, c2, Some(rollback_ops)).is_err() {
        return false;
    }

    // Flush #1 -> SEG-*.sty (L0), CoW B+Tree (Pk + SecIdx) atomic update, WAL roll, CURRENT flip.
    if db.flush_and_checkpoint().is_err() {
        return false;
    }
    oracle.mark_durable_up_to(oracle.head_seq());

    // Commit 3: overwrite blob 100 & delete blob 200 (generating >50% dead VLog bytes) + inline put
    // reusing "alice" freed by Commit 2 + DropIndex on secondary index!
    let c3 = vec![
        ModelOp::Put {
            table: String::from("users"),
            row: user_row(4, Some("alice"), Some(44.0)),
        },
        ModelOp::Put {
            table: String::from("blobs"),
            row: blob_row(100, "v2", &large_payload("b100_v2", 1250)),
        },
        ModelOp::Delete {
            table: String::from("blobs"),
            pk: vec![ScalarValue::Int64(200)],
        },
        ModelOp::DropIndex {
            name: String::from("idx_blobs_tag"),
        },
        ModelOp::DropIndex {
            name: String::from("idx_blobs_srch"),
        },
    ];
    if exec_tracked_write(&db, oracle, opts.durability, c3, None).is_err() {
        return false;
    }

    // Flush #2 -> second L0 SEG-*.sty segment.
    if db.flush_and_checkpoint().is_err() {
        return false;
    }
    oracle.mark_durable_up_to(oracle.head_seq());

    // Compact all -> L0->L3 merge + VLog GC + PendingFree reclaim + retired unlink.
    if db.compact_all().is_err() {
        return false;
    }

    // Commit 4: post-compaction inline + VLog write.
    let c4 = vec![
        ModelOp::Put {
            table: String::from("users"),
            row: user_row(5, Some("erin"), Some(55.5)),
        },
        ModelOp::Put {
            table: String::from("blobs"),
            row: blob_row(300, "v1", &large_payload("b300_v1", 1150)),
        },
    ];
    if exec_tracked_write(&db, oracle, opts.durability, c4, None).is_err() {
        return false;
    }

    db.close().is_ok()
}

fn verify_crash_point(
    trigger: CrashTrigger,
    policy: CrashPolicy,
    seed: u64,
    ctx: &str,
) -> (bool, bool) {
    let cfg = FaultConfig::default()
        .with_sector_size(SectorSize::Bytes512)
        .with_crash_trigger(trigger)
        .with_crash_policy(policy);
    let vfs = Arc::new(SimVfs::with_config(seed, cfg));
    let opts = compact_opts(0xA11C_E001, Durability::Immediate);
    let mut oracle = ShadowOracle::new();

    let completed = run_crash_prefix_workload(&vfs, &opts, &mut oracle);
    let crashed = vfs.crash_count() > 0;
    vfs.clear_faults();

    let durable_files = vfs.durable_file_names();
    let has_durable_current = durable_files.iter().any(|n| n == "CURRENT");

    let mut reopen_opts = opts.clone();
    reopen_opts.create_if_missing = false;

    if !has_durable_current {
        // Crashed during initial bootstrap before CURRENT became durable: reopen must return
        // a clean typed error (never panic!).
        let res = DbEngine::open(Arc::clone(&vfs) as Arc<dyn StoreVfs>, reopen_opts);
        assert!(
            matches!(
                res,
                Err(DbError::NotFound(_) | DbError::CorruptSuperblock(_))
            ),
            "[{ctx}] expected NotFound/CorruptSuperblock before durable CURRENT, got {:?}",
            res.err()
        );
        return (crashed, completed);
    }

    // CURRENT is durable: recovery MUST succeed, preserve all durable commits, pass verify(),
    // and survive a subsequent write + flush_and_checkpoint + reopen cycle!
    let db_rec = DbEngine::open(Arc::clone(&vfs) as Arc<dyn StoreVfs>, reopen_opts.clone())
        .unwrap_or_else(|e| {
            panic!(
                "[{ctx}] recovery DbEngine::open failed after crash: {e}; durable_files={durable_files:?}"
            )
        });
    oracle.verify_and_adopt_recovery(&db_rec, ctx);
    ShadowOracle::assert_zero_leaks(&db_rec, &vfs, false, ctx);

    // Post-crash continuation: commit one follow-up row if `users` exists, checkpoint, close,
    // and reopen read-only to catch any post-recovery manifest/VLog/WAL desync!
    if oracle.latest_snapshot().tables.contains_key("users") {
        let follow_up = vec![ModelOp::Put {
            table: String::from("users"),
            row: user_row(777, Some("post_crash_ok"), Some(7.7)),
        }];
        exec_tracked_write(&db_rec, &mut oracle, Durability::Immediate, follow_up, None)
            .unwrap_or_else(|e| panic!("[{ctx}] post-crash follow-up write failed: {e}"));
    }
    db_rec
        .flush_and_checkpoint()
        .unwrap_or_else(|e| panic!("[{ctx}] post-crash flush_and_checkpoint failed: {e}"));
    oracle.mark_durable_up_to(oracle.head_seq());
    db_rec
        .compact_all()
        .unwrap_or_else(|e| panic!("[{ctx}] post-crash compact_all failed: {e}"));
    ShadowOracle::assert_zero_leaks(&db_rec, &vfs, true, ctx);
    db_rec
        .close()
        .unwrap_or_else(|e| panic!("[{ctx}] post-crash close failed: {e}"));
    drop(db_rec);

    let ro = DbEngine::open_read_only(
        Arc::clone(&vfs) as Arc<dyn StoreVfs>,
        DbOptions::read_only(),
    )
    .unwrap_or_else(|e| panic!("[{ctx}] post-crash read-only reopen failed: {e}"));
    oracle.verify_and_adopt_recovery(&ro, ctx);
    ShadowOracle::assert_zero_leaks(&ro, &vfs, true, ctx);

    (crashed, completed)
}

/// Exhaustively crashes the rich workload at EVERY single write op `k = 1..=N_w` and EVERY single
/// sync op `k = 1..=N_s` across `DropAllUnsynced`, `TearAllUnsynced`, and `ReorderSubset`.
pub fn run_exhaustive_crash_prefix_sweep() -> (u64, u64, usize) {
    // Baseline clean run to discover exact write & sync op counts and assert clean invariants.
    let base_vfs = Arc::new(SimVfs::new(0xB45E_1111));
    let base_opts = compact_opts(0xA11C_E001, Durability::Immediate);
    let mut base_oracle = ShadowOracle::new();
    assert!(
        run_crash_prefix_workload(&base_vfs, &base_opts, &mut base_oracle),
        "baseline crash-prefix workload must complete cleanly"
    );
    let total_writes = base_vfs.write_op_count();
    let total_syncs = base_vfs.sync_op_count();
    assert!(
        total_writes >= 20,
        "expected rich write op count, got {total_writes}"
    );
    assert!(
        total_syncs >= 10,
        "expected rich sync op count, got {total_syncs}"
    );

    // Verify clean baseline reopen & zero leaks.
    let base_ro = DbEngine::open_read_only(
        Arc::clone(&base_vfs) as Arc<dyn StoreVfs>,
        DbOptions::read_only(),
    )
    .expect("baseline read-only reopen");
    base_oracle.verify_and_adopt_recovery(&base_ro, "baseline");
    ShadowOracle::assert_zero_leaks(&base_ro, &base_vfs, true, "baseline");
    drop(base_ro);

    let policies = [
        CrashPolicy::DropAllUnsynced,
        CrashPolicy::TearAllUnsynced,
        CrashPolicy::ReorderSubset,
    ];
    let mut crash_points_tested = 0usize;

    for (p_idx, &policy) in policies.iter().enumerate() {
        for k in 1..=total_writes {
            let seed = 0x5701_0000u64 ^ ((p_idx as u64) << 16) ^ k;
            let ctx = format!("OnWriteOp({k}/{total_writes}) policy={policy:?} seed={seed:#x}");
            let (crashed, _) = verify_crash_point(CrashTrigger::OnWriteOp(k), policy, seed, &ctx);
            assert!(crashed, "[{ctx}] expected crash trigger to fire");
            crash_points_tested += 1;
        }
        for k in 1..=total_syncs {
            let seed = 0x5702_0000u64 ^ ((p_idx as u64) << 16) ^ k;
            let ctx = format!("OnSyncOp({k}/{total_syncs}) policy={policy:?} seed={seed:#x}");
            let (crashed, _) = verify_crash_point(CrashTrigger::OnSyncOp(k), policy, seed, &ctx);
            assert!(crashed, "[{ctx}] expected crash trigger to fire");
            crash_points_tested += 1;
        }
    }

    (total_writes, total_syncs, crash_points_tested)
}

// ============================================================================
// Campaign 2: Randomized Multi-Seed VOPR Sweep (48 Deterministic Seeds)
// ============================================================================

struct PinnedSnapshot {
    tx: Arc<ReadTx>,
    seq: CommitSeq,
}

fn verify_pinned_snapshots(oracle: &ShadowOracle, pinned: &[PinnedSnapshot], ctx: &str) {
    for p in pinned {
        oracle.assert_snapshot_matches(&p.tx, p.seq, ctx);
    }
}

fn reopen_after_fault_or_crash(
    vfs: &Arc<SimVfs>,
    opts: &DbOptions,
    oracle: &mut ShadowOracle,
    ctx: &str,
) -> Arc<DbEngine> {
    vfs.clear_faults();
    let mut reopen_opts = opts.clone();
    reopen_opts.create_if_missing = false;
    let db = DbEngine::open(Arc::clone(vfs) as Arc<dyn StoreVfs>, reopen_opts)
        .unwrap_or_else(|e| panic!("[{ctx}] reopen failed: {e}"));
    oracle.verify_and_adopt_recovery(&db, ctx);
    ShadowOracle::assert_zero_leaks(&db, vfs, false, ctx);
    db
}

fn run_single_vopr_seed(seed_idx: u64) -> (u64, u64) {
    let seed =
        0xD857_0000_0000_0000u64 ^ seed_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x1234_5678;
    let mut rng = SimRng::new(seed);
    let clock = SimClock::new(1_000_000);

    let durability = if seed_idx.is_multiple_of(4) {
        Durability::Buffered
    } else {
        Durability::Immediate
    };
    let sector_size = if seed_idx.is_multiple_of(2) {
        SectorSize::Bytes512
    } else {
        SectorSize::Bytes4096
    };
    let mut opts = compact_opts(seed ^ 0x55AA, durability);
    opts.page_size_exp = if seed_idx.is_multiple_of(3) { 13 } else { 12 };
    opts.vlog_threshold_bytes = if seed_idx.is_multiple_of(2) {
        256
    } else {
        1024
    };
    opts.auto_maintenance_mult = if seed_idx.is_multiple_of(3) { 4 } else { 0 };

    let vfs = Arc::new(SimVfs::with_config(
        seed ^ 0xCAFE_BABE,
        FaultConfig::default()
            .with_sector_size(sector_size)
            .with_crash_policy(CrashPolicy::Randomized),
    ));
    let mut oracle = ShadowOracle::new();
    let ctx_base = format!("vopr_seed={seed_idx}({seed:#x}) dur={durability:?}");

    let mut db = DbEngine::open(Arc::clone(&vfs) as Arc<dyn StoreVfs>, opts.clone())
        .unwrap_or_else(|e| panic!("[{ctx_base}] initial open failed: {e}"));

    // Bootstrap two initial tables (`items` and `blobs`).
    let init_ops = vec![
        ModelOp::CreateTable {
            name: String::from("items"),
            columns: users_cols(),
            pk_cols: vec![0],
        },
        ModelOp::CreateTable {
            name: String::from("blobs"),
            columns: blobs_cols(),
            pk_cols: vec![0],
        },
    ];
    exec_tracked_write(&db, &mut oracle, durability, init_ops, None)
        .unwrap_or_else(|e| panic!("[{ctx_base}] init tables failed: {e}"));
    if durability == Durability::Buffered {
        db.flush_and_checkpoint()
            .unwrap_or_else(|e| panic!("[{ctx_base}] initial checkpoint failed: {e}"));
        oracle.mark_durable_up_to(oracle.head_seq());
    }

    let mut pinned: Vec<PinnedSnapshot> = Vec::new();
    let mut commits_ok = 1u64;
    let mut crashes_survived = 0u64;
    let key_space: i64 = 24;

    for step in 0..34u64 {
        let step_ctx = format!("{ctx_base} step={step}");

        // Periodically inject clock skew (`0`, backward, `+2^32`) and feed monotonic watermark.
        if step.is_multiple_of(7) {
            match rng.gen_range(3) {
                0 => clock.set_now_ns(0),
                1 => clock.set_now_ns(clock.now_ns().saturating_sub(500_000)),
                _ => clock.set_now_ns(clock.now_ns().saturating_add(1u64 << 32)),
            }
            let wm = db.advance_logical_clock(clock.now_ns());
            assert!(wm >= clock.now_ns() || clock.now_ns() < wm);
        }

        // Occasionally enable transient ShortIo / WouldBlock faults on reads & writes.
        let transient_faults = step % 9 == 4;
        if transient_faults {
            vfs.set_fault_config(
                FaultConfig::default()
                    .with_sector_size(sector_size)
                    .with_crash_policy(CrashPolicy::Randomized)
                    .with_fault_schedule(
                        FaultSchedule::new()
                            .with_max_consecutive_would_block(4)
                            .with_rule(FaultRule::probabilistic(
                                OpKind::Write,
                                250_000,
                                InjectedFault::ShortIo { max_bytes: 97 },
                            ))
                            .with_rule(FaultRule::probabilistic(
                                OpKind::Read,
                                250_000,
                                InjectedFault::ShortIo { max_bytes: 83 },
                            )),
                    ),
            );
        }

        let action = rng.gen_range(100);
        match action {
            // 0..=39: WriteTx (puts, large VLog puts, deletes, optional savepoint rollback)
            0..=39 => {
                let n_ops = 1 + rng.gen_range_usize(4);
                let mut ops = Vec::with_capacity(n_ops);
                for _ in 0..n_ops {
                    let is_blob = rng.chance_ppm(350_000);
                    let id = rng.gen_range(key_space as u64) as i64;
                    if is_blob {
                        if rng.chance_ppm(250_000) {
                            ops.push(ModelOp::Delete {
                                table: String::from("blobs"),
                                pk: vec![ScalarValue::Int64(id)],
                            });
                        } else {
                            let len = if rng.chance_ppm(700_000) {
                                1100 + rng.gen_range_usize(600)
                            } else {
                                40 + rng.gen_range_usize(120)
                            };
                            let tag = format!("s{step}_k{id}");
                            ops.push(ModelOp::Put {
                                table: String::from("blobs"),
                                row: blob_row(id, &tag, &large_payload(&tag, len)),
                            });
                        }
                    } else if rng.chance_ppm(250_000) {
                        ops.push(ModelOp::Delete {
                            table: String::from("items"),
                            pk: vec![ScalarValue::Int64(id)],
                        });
                    } else {
                        let name = if rng.chance_ppm(150_000) {
                            None
                        } else {
                            Some(format!("u{id}_s{step}"))
                        };
                        let score = match rng.gen_range(5) {
                            0 => None,
                            1 => Some(-0.0),
                            2 => Some(f64::NAN),
                            _ => Some((step as f64) * 1.5 - (id as f64)),
                        };
                        ops.push(ModelOp::Put {
                            table: String::from("items"),
                            row: user_row(id, name.as_deref(), score),
                        });
                    }
                }
                let sp_ops = if rng.chance_ppm(300_000) {
                    Some(vec![ModelOp::Put {
                        table: String::from("items"),
                        row: user_row(9000 + step as i64, Some("rolled_back"), Some(-1.0)),
                    }])
                } else {
                    None
                };
                match exec_tracked_write(&db, &mut oracle, durability, ops, sp_ops) {
                    Ok(_) => commits_ok += 1,
                    Err(TxError::IoPoisoned) => {
                        pinned.clear();
                        drop(db);
                        db = reopen_after_fault_or_crash(&vfs, &opts, &mut oracle, &step_ctx);
                        crashes_survived += 1;
                    }
                    Err(e) => panic!("[{step_ctx}] unexpected WriteTx error: {e}"),
                }
            }

            // 40..=54: OptimisticTx FCW conflict & non-conflict check
            40..=54 => {
                let k1 = rng.gen_range(key_space as u64) as i64;
                let k2 = (k1 + 1) % key_space;
                let mut o_conflict = db
                    .begin_optimistic_tx()
                    .unwrap_or_else(|e| panic!("[{step_ctx}] begin_optimistic_tx failed: {e}"));
                let mut o_disjoint = db
                    .begin_optimistic_tx()
                    .unwrap_or_else(|e| panic!("[{step_ctx}] begin_optimistic_tx 2 failed: {e}"));

                let _ = o_conflict
                    .get_for_update("items", &[ScalarValue::Int64(k1)])
                    .unwrap_or_else(|e| panic!("[{step_ctx}] get_for_update failed: {e}"));
                o_conflict
                    .put(
                        "items",
                        user_row(k1, Some(&format!("opt_lose_{step}")), Some(1.0)),
                    )
                    .unwrap();
                o_disjoint
                    .put(
                        "items",
                        user_row(k2, Some(&format!("opt_win_{step}")), Some(2.0)),
                    )
                    .unwrap();

                // Concurrent WriteTx modifies k1 -> must cause `o_conflict` to fail FCW,
                // while `o_disjoint` on k2 must still commit!
                let win_row = user_row(k1, Some(&format!("wt_win_{step}")), Some(3.0));
                exec_tracked_write(
                    &db,
                    &mut oracle,
                    durability,
                    vec![ModelOp::Put {
                        table: String::from("items"),
                        row: win_row,
                    }],
                    None,
                )
                .unwrap_or_else(|e| panic!("[{step_ctx}] concurrent WriteTx failed: {e}"));
                commits_ok += 1;

                assert_eq!(
                    o_conflict.commit(),
                    Err(TxError::WriteConflict),
                    "[{step_ctx}] INVARIANT 3 VIOLATION: overlapping OptimisticTx did not fail with WriteConflict"
                );

                oracle.stage_commit(vec![ModelOp::Put {
                    table: String::from("items"),
                    row: user_row(k2, Some(&format!("opt_win_{step}")), Some(2.0)),
                }]);
                let seq = o_disjoint
                    .commit()
                    .unwrap_or_else(|e| panic!("[{step_ctx}] disjoint OptimisticTx failed: {e}"));
                oracle.confirm_staged(seq, durability);
                commits_ok += 1;
            }

            // 55..=66: Pin or verify & drop a ReadTx snapshot
            55..=66 => {
                if pinned.len() < 3 && rng.chance_ppm(650_000) {
                    let rtx = Arc::new(
                        db.begin_read()
                            .unwrap_or_else(|e| panic!("[{step_ctx}] begin_read failed: {e}")),
                    );
                    let seq = rtx.read_seq();
                    oracle.assert_snapshot_matches(&rtx, seq, &step_ctx);
                    pinned.push(PinnedSnapshot { tx: rtx, seq });
                } else if let Some(p) = pinned.pop() {
                    oracle.assert_snapshot_matches(&p.tx, p.seq, &step_ctx);
                    drop(p);
                }
            }

            // 67..=78: Maintenance (step_maintenance, flush_and_checkpoint, or compact_all)
            67..=78 => {
                match rng.gen_range(3) {
                    0 => {
                        let budget = 64 + rng.gen_range_usize(16_384);
                        db.step_maintenance(budget).unwrap_or_else(|e| {
                            panic!("[{step_ctx}] step_maintenance failed: {e}")
                        });
                    }
                    1 => {
                        db.flush_and_checkpoint().unwrap_or_else(|e| {
                            panic!("[{step_ctx}] flush_and_checkpoint failed: {e}")
                        });
                        oracle.mark_durable_up_to(oracle.head_seq());
                    }
                    _ => {
                        db.compact_all()
                            .unwrap_or_else(|e| panic!("[{step_ctx}] compact_all failed: {e}"));
                        oracle.mark_durable_up_to(oracle.head_seq());
                    }
                }
                // All pinned snapshots MUST remain bit-identical across flush/compaction/VLog GC!
                verify_pinned_snapshots(&oracle, &pinned, &step_ctx);
            }

            // 79..=84: ENOSPC injection -> verify clean abort & recovery after quota lifted
            79..=84 => {
                vfs.clear_faults();
                let cur_bytes = vfs.total_volatile_bytes();
                vfs.set_byte_quota(Some(cur_bytes.saturating_add(16)));
                let before_seq = db.status().published_commit_seq;

                let mut w = db.begin_write().unwrap();
                w.put(
                    "blobs",
                    blob_row(888, "enospc", &large_payload("enospc_denied", 1400)),
                )
                .unwrap();
                let res = w.commit();
                vfs.clear_faults();
                assert_eq!(
                    res,
                    Err(TxError::Db(DbError::Io(IoError::StorageFull))),
                    "[{step_ctx}] expected StorageFull on tight byte quota, got {res:?}"
                );
                assert_eq!(
                    db.state(),
                    EngineState::Ready,
                    "[{step_ctx}] ENOSPC must leave engine Ready (clean abort)"
                );
                assert_eq!(
                    db.status().published_commit_seq,
                    before_seq,
                    "[{step_ctx}] ENOSPC must not advance published_commit_seq"
                );
            }

            // 85..=89: FsyncGate injection (only for Immediate durability where sync_data fires)
            85..=89 if durability == Durability::Immediate => {
                vfs.clear_faults();
                vfs.push_fault_rule(
                    FaultRule::next_matching(OpKind::SyncData, 1, InjectedFault::FsyncGate)
                        .with_file_prefix("WAL-"),
                );
                let ops = vec![ModelOp::Put {
                    table: String::from("items"),
                    row: user_row(
                        rng.gen_range(key_space as u64) as i64,
                        Some("fsyncgate_row"),
                        Some(0.5),
                    ),
                }];
                let res = exec_tracked_write(&db, &mut oracle, durability, ops, None);
                assert_eq!(
                    res,
                    Err(TxError::IoPoisoned),
                    "[{step_ctx}] fsyncgate on WAL sync_data must return IoPoisoned"
                );
                assert_eq!(
                    db.state(),
                    EngineState::IoPoisoned,
                    "[{step_ctx}] engine must enter IoPoisoned after fsyncgate"
                );
                assert!(matches!(db.begin_write(), Err(TxError::IoPoisoned)));
                assert!(matches!(db.close(), Err(DbError::IoPoisoned)));

                // Verify pinned snapshots still drop cleanly; reopen on clean disk & verify oracle.
                pinned.clear();
                drop(db);
                db = reopen_after_fault_or_crash(&vfs, &opts, &mut oracle, &step_ctx);
                crashes_survived += 1;
            }

            // 90..=99 (and Buffered fallback): Mid-flight simulated power loss!
            _ => {
                vfs.clear_faults();
                verify_pinned_snapshots(&oracle, &pinned, &step_ctx);
                let crash_policy = match rng.gen_range(4) {
                    0 => CrashPolicy::DropAllUnsynced,
                    1 => CrashPolicy::TearAllUnsynced,
                    2 => CrashPolicy::ReorderSubset,
                    _ => CrashPolicy::Randomized,
                };
                vfs.simulate_power_loss_with_policy(rng.next_u64(), crash_policy);
                pinned.clear();
                drop(db);
                db = reopen_after_fault_or_crash(&vfs, &opts, &mut oracle, &step_ctx);
                crashes_survived += 1;
            }
        }

        if transient_faults {
            vfs.clear_faults();
        }
    }

    // Final check: verify all remaining pinned snapshots, drop them, compact, verify zero leaks,
    // close cleanly, and verify a final read-only reopen!
    vfs.clear_faults();
    verify_pinned_snapshots(&oracle, &pinned, &ctx_base);
    pinned.clear();

    db.compact_all()
        .unwrap_or_else(|e| panic!("[{ctx_base}] final compact_all failed: {e}"));
    oracle.mark_durable_up_to(oracle.head_seq());
    ShadowOracle::assert_zero_leaks(&db, &vfs, true, &ctx_base);

    let final_rtx = Arc::new(db.begin_read().unwrap());
    oracle.assert_snapshot_matches(&final_rtx, oracle.head_seq(), &ctx_base);
    drop(final_rtx);

    db.close()
        .unwrap_or_else(|e| panic!("[{ctx_base}] final close failed: {e}"));
    drop(db);

    let ro = DbEngine::open_read_only(
        Arc::clone(&vfs) as Arc<dyn StoreVfs>,
        DbOptions::read_only(),
    )
    .unwrap_or_else(|e| panic!("[{ctx_base}] final read-only reopen failed: {e}"));
    oracle.verify_and_adopt_recovery(&ro, &ctx_base);
    ShadowOracle::assert_zero_leaks(&ro, &vfs, true, &ctx_base);

    (commits_ok, crashes_survived)
}

/// Runs 48 deterministic randomized VOPR seeds and returns `(total_commits, total_crashes_survived)`.
pub fn run_randomized_vopr_sweep(num_seeds: u64) -> (u64, u64) {
    let mut total_commits = 0u64;
    let mut total_crashes = 0u64;
    for seed_idx in 0..num_seeds {
        let (c, k) = run_single_vopr_seed(seed_idx);
        total_commits += c;
        total_crashes += k;
    }
    (total_commits, total_crashes)
}

// ============================================================================
// Campaign 3: Bit-Rot Corruption Sweep Across Every On-Disk File Type
// ============================================================================

/// Exercises deterministic bit-rot across `CURRENT` (single-slot ping-pong survival, dual-slot
/// rejection, equal-generation split-brain), `MANIFEST`, `WAL` (interior vs tail), `VLOG`,
/// `INDEX`, and `SEG-*.sty`. Verifies ZERO panics and crisp `DbError` detection.
pub fn run_bit_rot_corruption_sweep() -> usize {
    let base_vfs = Arc::new(SimVfs::new(0xB17A_0701));
    let opts = compact_opts(0xB17A_0701, Durability::Immediate);
    let mut oracle = ShadowOracle::new();

    let db = DbEngine::open(Arc::clone(&base_vfs) as Arc<dyn StoreVfs>, opts.clone()).unwrap();
    // Commit 1 + flush -> writes Slot 1 (gen 2) so BOTH CURRENT slots (0 and 1) are valid!
    exec_tracked_write(
        &db,
        &mut oracle,
        Durability::Immediate,
        vec![
            ModelOp::CreateTable {
                name: String::from("t"),
                columns: blobs_cols(),
                pk_cols: vec![0],
            },
            ModelOp::CreateIndex {
                table: String::from("t"),
                name: String::from("idx_t_srch"),
                cols: vec![1, 2],
                kind: IndexKind::Search,
            },
            ModelOp::Put {
                table: String::from("t"),
                row: blob_row(1, "sty_row", "short_inline_row_in_sty alpha beta gamma"),
            },
            ModelOp::Put {
                table: String::from("t"),
                row: blob_row(2, "vlog_row", &large_payload("vlog_bitrot_payload", 1200)),
            },
            ModelOp::Put {
                table: String::from("t"),
                row: blob_row(5, "sty_row_two", "delta epsilon zeta eta theta iota"),
            },
        ],
        None,
    )
    .unwrap();
    db.flush_and_checkpoint().unwrap();
    oracle.mark_durable_up_to(oracle.head_seq());

    // Commit 2 & Commit 3 stay in active WAL (giving us an interior record + tail record!).
    exec_tracked_write(
        &db,
        &mut oracle,
        Durability::Immediate,
        vec![ModelOp::Put {
            table: String::from("t"),
            row: blob_row(3, "wal_interior", "wal_record_one"),
        }],
        None,
    )
    .unwrap();
    exec_tracked_write(
        &db,
        &mut oracle,
        Durability::Immediate,
        vec![ModelOp::Put {
            table: String::from("t"),
            row: blob_row(4, "wal_tail", "wal_record_two"),
        }],
        None,
    )
    .unwrap();
    // Drop without close() so the two WAL commits remain live in the active WAL!
    drop(db);

    let files = base_vfs.durable_file_names();
    let manifest_name = files
        .iter()
        .find(|n| n.starts_with("MANIFEST-"))
        .cloned()
        .expect("MANIFEST file present");
    let wal_name = files
        .iter()
        .find(|n| n.starts_with("WAL-"))
        .cloned()
        .expect("WAL file present");
    let vlog_name = files
        .iter()
        .find(|n| n.starts_with("VLOG-"))
        .cloned()
        .expect("VLOG file present");
    let index_name = files
        .iter()
        .find(|n| n.starts_with("INDEX-"))
        .cloned()
        .expect("INDEX file present");
    let sty_name = files
        .iter()
        .find(|n| n.starts_with("SEG-"))
        .cloned()
        .expect("SEG-.sty file present");
    let sidx_name = files
        .iter()
        .find(|n| n.starts_with("SRCH-"))
        .cloned()
        .expect("SRCH-.sidx file present");

    let mut cases_checked = 0usize;

    // 1. CURRENT single-slot corruption -> MUST survive via ping-pong quorum!
    // Slot 0 (offset 0..4096) has gen 1; Slot 1 (offset 4096..8192) has gen 2.
    {
        let s0 = Arc::new(base_vfs.clone_durable_snapshot());
        s0.corrupt_file_bit("CURRENT", 20, 0x01).unwrap();
        let ro =
            DbEngine::open_read_only(Arc::clone(&s0) as Arc<dyn StoreVfs>, DbOptions::read_only())
                .expect("corrupting inactive slot 0 must survive via slot 1");
        let rtx = ro.begin_read().unwrap();
        assert!(rtx.get("t", &[ScalarValue::Int64(4)]).unwrap().is_some());
        cases_checked += 1;

        let s1 = Arc::new(base_vfs.clone_durable_snapshot());
        s1.corrupt_file_bit("CURRENT", 4096 + 20, 0x01).unwrap();
        // Corrupting active slot 1 falls back to valid slot 0 (gen 1, before checkpoint);
        // must open cleanly or detect missing earlier WAL without panicking.
        let res =
            DbEngine::open_read_only(Arc::clone(&s1) as Arc<dyn StoreVfs>, DbOptions::read_only());
        assert!(
            res.is_ok()
                || matches!(
                    res,
                    Err(DbError::MissingLiveSegment(_) | DbError::CorruptWalInterior(_))
                ),
            "unexpected result when falling back from slot 1 to slot 0: {:?}",
            res.err()
        );
        cases_checked += 1;

        // Dual-slot corruption -> MUST fail cleanly with CorruptSuperblock!
        let s_both = Arc::new(base_vfs.clone_durable_snapshot());
        s_both.corrupt_file_bit("CURRENT", 20, 0xFF).unwrap();
        s_both.corrupt_file_bit("CURRENT", 4096 + 20, 0xFF).unwrap();
        assert!(matches!(
            DbEngine::open_read_only(
                Arc::clone(&s_both) as Arc<dyn StoreVfs>,
                DbOptions::read_only()
            ),
            Err(DbError::CorruptSuperblock(_))
        ));
        cases_checked += 1;
    }

    // 2. CURRENT ping-pong quorum when BOTH slots share the same live WAL (post-close gen 2 vs gen 3):
    {
        let v_clean = Arc::new(base_vfs.clone_durable_snapshot());
        let mut o2 = opts.clone();
        o2.create_if_missing = false;
        let d = DbEngine::open(Arc::clone(&v_clean) as Arc<dyn StoreVfs>, o2).unwrap();
        d.flush_and_checkpoint().unwrap();
        d.close().unwrap();
        drop(d);

        // Corrupt slot 0 (gen 3 or 2) -> other slot survives cleanly!
        for slot_off in [16u64, 4096 + 16] {
            let v_one = Arc::new(v_clean.clone_durable_snapshot());
            v_one.corrupt_file_bit("CURRENT", slot_off, 0x80).unwrap();
            let ro = DbEngine::open_read_only(
                Arc::clone(&v_one) as Arc<dyn StoreVfs>,
                DbOptions::read_only(),
            );
            assert!(
                ro.is_ok() || matches!(ro, Err(DbError::MissingLiveSegment(_))),
                "single-slot corruption at {slot_off} must not panic: {:?}",
                ro.err()
            );
            cases_checked += 1;
        }
    }

    // 3. MANIFEST bit-rot -> ChecksumMismatch or CorruptManifest (never panic!).
    for &off in &[0u64, 8, 24, 48] {
        let vm = Arc::new(base_vfs.clone_durable_snapshot());
        if vm.corrupt_file_bit(&manifest_name, off, 0x40).is_ok() {
            let res = DbEngine::open_read_only(
                Arc::clone(&vm) as Arc<dyn StoreVfs>,
                DbOptions::read_only(),
            );
            assert!(
                matches!(
                    res,
                    Err(DbError::ChecksumMismatch(_) | DbError::CorruptManifest(_))
                ),
                "MANIFEST bit-rot at {off} must return ChecksumMismatch/CorruptManifest, got {:?}",
                res.err()
            );
            cases_checked += 1;
        }
    }

    // 4. WAL interior bit-rot (in record 1 while record 2 is still CRC-valid) -> CorruptWalInterior!
    {
        let vw_int = Arc::new(base_vfs.clone_durable_snapshot());
        // Byte 20 lies inside record 1 payload (after 16-byte WAL fragment header), keeping
        // record 1's payload_len intact so `has_later_valid_record` finds valid record 2!
        vw_int.corrupt_file_bit(&wal_name, 20, 0x01).unwrap();
        let res = DbEngine::open_read_only(
            Arc::clone(&vw_int) as Arc<dyn StoreVfs>,
            DbOptions::read_only(),
        );
        assert!(
            matches!(res, Err(DbError::CorruptWalInterior(_))),
            "WAL interior corruption must return CorruptWalInterior, got {:?}",
            res.err()
        );
        cases_checked += 1;
    }

    // 5. WAL tail bit-rot (corrupt last byte of newest WAL) -> cleanly drops torn tail record 2,
    //    preserves record 1!
    {
        let vw_tail = Arc::new(base_vfs.clone_durable_snapshot());
        let wlen = vw_tail.durable_bytes(&wal_name).unwrap().len() as u64;
        vw_tail.corrupt_file_bit(&wal_name, wlen - 2, 0x01).unwrap();
        let ro = DbEngine::open_read_only(
            Arc::clone(&vw_tail) as Arc<dyn StoreVfs>,
            DbOptions::read_only(),
        )
        .expect("torn tail on newest WAL must recover up to prior commit");
        let rtx = ro.begin_read().unwrap();
        assert!(rtx.get("t", &[ScalarValue::Int64(3)]).unwrap().is_some());
        assert!(rtx.get("t", &[ScalarValue::Int64(4)]).unwrap().is_none());
        cases_checked += 1;
    }

    // 6. VLOG header & payload bit-rot -> ChecksumMismatch / CorruptVLog on verify() & get()!
    for &off in &[0u64, 16, 48, 200] {
        let vv = Arc::new(base_vfs.clone_durable_snapshot());
        if vv.corrupt_file_bit(&vlog_name, off, 0x10).is_ok() {
            let ro = DbEngine::open_read_only(
                Arc::clone(&vv) as Arc<dyn StoreVfs>,
                DbOptions::read_only(),
            )
            .expect("read-only open defers VLOG read until get/verify");
            let vres = ro.verify();
            assert!(
                matches!(
                    vres,
                    Err(DbError::ChecksumMismatch(_) | DbError::CorruptVLog(_))
                ),
                "VLOG bit-rot at {off} must be caught by verify(), got {:?}",
                vres
            );
            let rtx = ro.begin_read().unwrap();
            let gres = rtx.get("t", &[ScalarValue::Int64(2)]);
            assert!(
                matches!(
                    gres,
                    Err(DbError::ChecksumMismatch(_) | DbError::CorruptVLog(_))
                ),
                "VLOG bit-rot at {off} must be caught by get(), got {:?}",
                gres
            );
            drop(rtx);
            drop(ro);

            // P0-1 regression: RW open MUST reject committed VLog bit-rot and NEVER truncate it!
            let orig_len = vv.durable_bytes(&vlog_name).unwrap().len();
            let mut rw_opts = opts.clone();
            rw_opts.create_if_missing = false;
            let rw_res = DbEngine::open(Arc::clone(&vv) as Arc<dyn StoreVfs>, rw_opts);
            assert!(
                matches!(
                    rw_res,
                    Err(DbError::ChecksumMismatch(_) | DbError::CorruptVLog(_))
                ),
                "RW open must reject committed VLOG bit-rot at {off}, got {:?}",
                rw_res.err()
            );
            assert_eq!(
                vv.durable_bytes(&vlog_name).unwrap().len(),
                orig_len,
                "RW open must NOT truncate VLOG file on committed interior bit-rot"
            );
            cases_checked += 1;
        }
    }

    // 7. INDEX page bit-rot -> ChecksumMismatch / CorruptIndex on open() or verify()!
    let idx_len = base_vfs.durable_bytes(&index_name).unwrap().len() as u64;
    for page_idx in 0..(idx_len / 4096) {
        for &in_page in &[4u64, 64, 512] {
            let off = page_idx * 4096 + in_page;
            let vi = Arc::new(base_vfs.clone_durable_snapshot());
            vi.corrupt_file_bit(&index_name, off, 0x20).unwrap();
            let open_res = DbEngine::open_read_only(
                Arc::clone(&vi) as Arc<dyn StoreVfs>,
                DbOptions::read_only(),
            );
            match open_res {
                Err(DbError::ChecksumMismatch(_) | DbError::CorruptIndex(_)) => {}
                Ok(ro) => {
                    // If the bit landed in a free/unused page, verify() or get() may still pass
                    // or reject cleanly — assert zero panics and verify if reachable!
                    let _ = ro.verify();
                    if let Ok(rtx) = ro.begin_read() {
                        let _ = rtx.get("t", &[ScalarValue::Int64(1)]);
                    }
                }
                Err(other) => {
                    panic!("INDEX bit-rot at {off} returned unexpected error: {other:?}")
                }
            }
            cases_checked += 1;
        }
    }

    // 8. SEG-*.sty header, payload, and footer bit-rot -> DbError::Sty(_) on open()/verify()/get()!
    let sty_len = base_vfs.durable_bytes(&sty_name).unwrap().len() as u64;
    for &off in &[0u64, 12, sty_len / 2, sty_len - 16, sty_len - 4] {
        let vs = Arc::new(base_vfs.clone_durable_snapshot());
        vs.corrupt_file_bit(&sty_name, off, 0x80).unwrap();
        let open_res =
            DbEngine::open_read_only(Arc::clone(&vs) as Arc<dyn StoreVfs>, DbOptions::read_only());
        match open_res {
            Err(DbError::Sty(_)) => {}
            Ok(ro) => {
                assert!(
                    matches!(ro.verify(), Err(DbError::Sty(_))),
                    "SEG-.sty bit-rot at {off} must be caught by open() or verify()"
                );
            }
            Err(other) => panic!("SEG-.sty bit-rot at {off} returned unexpected error: {other:?}"),
        }
        cases_checked += 1;
    }

    // 9. SRCH-*.sidx bit-rot across header, SBBF, term dict, trigram dict, postings, and trailer
    //    (1..=8 bit flips) + forged-CRC doc_count/bound_sty_id mismatch -> CorruptSearch / ChecksumMismatch!
    let sidx_bytes = base_vfs.durable_bytes(&sidx_name).unwrap();
    let sidx_len = sidx_bytes.len() as u64;
    let tbase = (sidx_len - 64) as usize;
    let mut sidx_offs: Vec<u64> = vec![0, 8, 24, 56, 60, sidx_len - 60, sidx_len - 8, sidx_len - 2];
    for s in 0..4 {
        let blk64 = u32::from_le_bytes(
            sidx_bytes[tbase + s * 12..tbase + s * 12 + 4]
                .try_into()
                .unwrap(),
        );
        let blen = u32::from_le_bytes(
            sidx_bytes[tbase + s * 12 + 4..tbase + s * 12 + 8]
                .try_into()
                .unwrap(),
        );
        if blen > 0 {
            sidx_offs.push(u64::from(blk64) * 64 + u64::from(blen / 2));
        }
    }
    for (idx_i, &off) in sidx_offs.iter().enumerate() {
        let vx = Arc::new(base_vfs.clone_durable_snapshot());
        let flips = (idx_i % 8) + 1;
        let mask = ((1u16 << flips) - 1) as u8;
        vx.corrupt_file_bit(&sidx_name, off, mask).unwrap();
        let open_res =
            DbEngine::open_read_only(Arc::clone(&vx) as Arc<dyn StoreVfs>, DbOptions::read_only());
        match open_res {
            Err(DbError::CorruptSearch(_) | DbError::ChecksumMismatch(_)) => {}
            Ok(ro) => {
                let vres = ro.verify();
                assert!(
                    matches!(
                        vres,
                        Err(DbError::CorruptSearch(_) | DbError::ChecksumMismatch(_))
                    ),
                    "SRCH-.sidx bit-rot at {off} must be rejected by open() or verify(), got {vres:?}"
                );
            }
            Err(other) => panic!("SRCH-.sidx bit-rot at {off} unexpected error: {other:?}"),
        }
        cases_checked += 1;
    }
    // Forged header CRC with mismatched `doc_count` (offset 40..44) and `bound_sty_id` (offset 16..24):
    for (label, off, patch) in [
        ("doc_count", 40usize, 99u32.to_le_bytes().to_vec()),
        (
            "bound_sty_id",
            16usize,
            0xDEAD_BEEFu64.to_le_bytes().to_vec(),
        ),
    ] {
        let mut tampered = sidx_bytes.clone();
        tampered[off..off + patch.len()].copy_from_slice(&patch);
        let crc = stury::io::checksum::mask_crc32c(stury::io::checksum::crc32c(&tampered[..60]));
        tampered[60..64].copy_from_slice(&crc.to_le_bytes());
        let vx = Arc::new(base_vfs.clone_durable_snapshot());
        vx.corrupt_durable_bytes(&sidx_name, 0, &tampered).unwrap();
        let res =
            DbEngine::open_read_only(Arc::clone(&vx) as Arc<dyn StoreVfs>, DbOptions::read_only());
        assert!(
            matches!(res, Err(DbError::CorruptSearch(_))),
            "forged-CRC {label} mismatch in SRCH-.sidx must fail with CorruptSearch, got {:?}",
            res.err()
        );
        cases_checked += 1;
    }

    // 10. Orphan `SRCH-deadbeef00000001.sidx` test: read-only `verify()` rejects, RW reopen P5 sweeps!
    {
        let vo = Arc::new(base_vfs.clone_durable_snapshot());
        let mut o_rw = opts.clone();
        o_rw.create_if_missing = false;
        let d = DbEngine::open(Arc::clone(&vo) as Arc<dyn StoreVfs>, o_rw.clone()).unwrap();
        d.flush_and_checkpoint().unwrap();
        d.close().unwrap();
        drop(d);

        let orphan = "SRCH-deadbeef00000001.sidx";
        let f = vo.create_file(orphan).unwrap();
        f.write_at(0, b"STYS_ORPHAN_PAYLOAD").unwrap();
        f.sync_data().unwrap();
        vo.sync_dir().unwrap();
        drop(f);
        assert!(vo.durable_file_names().iter().any(|n| n == orphan));

        let ro =
            DbEngine::open_read_only(Arc::clone(&vo) as Arc<dyn StoreVfs>, DbOptions::read_only())
                .unwrap();
        assert!(
            matches!(ro.verify(), Err(DbError::CorruptManifest(_))),
            "read-only verify() must reject orphan SRCH-.sidx file"
        );
        drop(ro);

        let rw = DbEngine::open(Arc::clone(&vo) as Arc<dyn StoreVfs>, o_rw).unwrap();
        assert!(
            !vo.durable_file_names().iter().any(|n| n == orphan),
            "RW reopen P5 must sweep orphan SRCH-.sidx file"
        );
        let rep = rw.verify().unwrap();
        assert!(rep.verified_sidx_segments >= 1);
        rw.close().unwrap();
        cases_checked += 1;
    }

    cases_checked
}

// ============================================================================
// Campaign 4: MVCC SI, 64-Slot Tracker, FCW > ConflictRing, Pinned VLog GC
// ============================================================================

/// Stresses strict MVCC Snapshot Isolation, 64-slot `SnapshotTracker` saturation & reuse,
/// `OptimisticTx` FCW beyond the 256-slot `ConflictRing` fallback path, VLog GC pinned by an
/// active `ReadTx`, and strict zero space/file leaks after snapshot release + compaction + close.
pub fn run_mvcc_si_fcw_and_space_leak_campaign() {
    let vfs = Arc::new(SimVfs::new(0x4ACC_5151));
    let opts = compact_opts(0x4ACC_5151, Durability::Immediate);
    let mut oracle = ShadowOracle::new();
    let db = DbEngine::open(Arc::clone(&vfs) as Arc<dyn StoreVfs>, opts).unwrap();

    // Create table and insert initial inline + >1 KiB VLog rows.
    let v1_blob = large_payload("pinned_v1_blob", 1300);
    exec_tracked_write(
        &db,
        &mut oracle,
        Durability::Immediate,
        vec![
            ModelOp::CreateTable {
                name: String::from("kv"),
                columns: blobs_cols(),
                pk_cols: vec![0],
            },
            ModelOp::Put {
                table: String::from("kv"),
                row: blob_row(1, "v1", &v1_blob),
            },
            ModelOp::Put {
                table: String::from("kv"),
                row: blob_row(2, "inline", "small_v1"),
            },
        ],
        None,
    )
    .unwrap();

    // 1. Pin ReadTx at seq 1 (referencing `v1_blob` in VLog #1).
    let pinned_snap1 = Arc::new(db.begin_read().unwrap());
    assert_eq!(pinned_snap1.read_seq(), 1);
    oracle.assert_snapshot_matches(&pinned_snap1, 1, "mvcc_pin1_initial");

    // 2. Saturate remaining 63 slots of the 64-slot SnapshotTracker!
    let mut extra_snaps = Vec::with_capacity(63);
    for _ in 0..63 {
        extra_snaps.push(db.begin_read().unwrap());
    }
    assert_eq!(db.status().active_snapshots, 64);
    assert!(
        matches!(db.begin_read(), Err(DbError::InvalidArgument(_))),
        "65th concurrent snapshot must fail cleanly"
    );
    extra_snaps.pop();
    assert_eq!(db.status().active_snapshots, 63);
    let reused = db.begin_read().unwrap();
    assert_eq!(db.status().active_snapshots, 64);
    drop(reused);
    extra_snaps.clear();
    assert_eq!(db.status().active_snapshots, 1);

    // 3. Overwrite & delete VLog row 1 while `pinned_snap1` is active, then flush & compact!
    //    VLog GC MUST NOT destroy `v1_blob` while `pinned_snap1` holds seq 1!
    let v2_blob = large_payload("overwritten_v2_blob", 1400);
    exec_tracked_write(
        &db,
        &mut oracle,
        Durability::Immediate,
        vec![ModelOp::Put {
            table: String::from("kv"),
            row: blob_row(1, "v2", &v2_blob),
        }],
        None,
    )
    .unwrap();
    db.flush_and_checkpoint().unwrap();

    exec_tracked_write(
        &db,
        &mut oracle,
        Durability::Immediate,
        vec![ModelOp::Delete {
            table: String::from("kv"),
            pk: vec![ScalarValue::Int64(1)],
        }],
        None,
    )
    .unwrap();
    db.flush_and_checkpoint().unwrap();
    db.compact_all().unwrap();

    // `pinned_snap1` MUST still read `v1_blob` bit-identically across flush + compaction + VLog GC!
    oracle.assert_snapshot_matches(&pinned_snap1, 1, "mvcc_pin1_after_compaction_and_vlog_gc");

    // 4. Test OptimisticTx FCW BEYOND the 256-slot ConflictRing (fallback to B+Tree/MemTable)!
    let mut opt_conflict_deep = db.begin_optimistic_tx().unwrap();
    let mut opt_clean_deep = db.begin_optimistic_tx().unwrap();
    opt_conflict_deep
        .put("kv", blob_row(2, "opt_stale", "should_conflict"))
        .unwrap();
    opt_clean_deep
        .put("kv", blob_row(999, "opt_disjoint", "should_succeed"))
        .unwrap();

    // Commit 262 transactions (exceeding CONFLICT_RING_LEN = 256), including one touching PK=2!
    exec_tracked_write(
        &db,
        &mut oracle,
        Durability::Immediate,
        vec![ModelOp::Put {
            table: String::from("kv"),
            row: blob_row(2, "touched_early", "winner_value"),
        }],
        None,
    )
    .unwrap();
    for i in 0..261i64 {
        let mut w = db.begin_write().unwrap();
        let row = blob_row(100 + (i % 8), "churn", &format!("v_{i}"));
        w.put("kv", row.clone()).unwrap();
        oracle.stage_commit(vec![ModelOp::Put {
            table: String::from("kv"),
            row,
        }]);
        let seq = w.commit().unwrap();
        oracle.confirm_staged(seq, Durability::Immediate);
        if i == 120 {
            // Flush mid-way so key 2 lives in B+Tree (not just MemTable) during fallback FCW check!
            db.flush_and_checkpoint().unwrap();
        }
    }

    assert_eq!(
        opt_conflict_deep.commit(),
        Err(TxError::WriteConflict),
        "FCW beyond 256-entry ConflictRing must still detect conflict on PK=2"
    );
    oracle.stage_commit(vec![ModelOp::Put {
        table: String::from("kv"),
        row: blob_row(999, "opt_disjoint", "should_succeed"),
    }]);
    let ok_seq = opt_clean_deep
        .commit()
        .expect("disjoint OptimisticTx beyond 256-entry ConflictRing must commit cleanly");
    oracle.confirm_staged(ok_seq, Durability::Immediate);

    // `pinned_snap1` MUST STILL see exact seq 1 after 260+ commits & flushes!
    oracle.assert_snapshot_matches(&pinned_snap1, 1, "mvcc_pin1_after_265_commits");

    // 4b. Create & drop an ephemeral table while `pinned_snap1` is still active; verify DDL SI!
    exec_tracked_write(
        &db,
        &mut oracle,
        Durability::Immediate,
        vec![
            ModelOp::CreateTable {
                name: String::from("temp_ddl"),
                columns: users_cols(),
                pk_cols: vec![0],
            },
            ModelOp::Put {
                table: String::from("temp_ddl"),
                row: user_row(1, Some("ephemeral"), Some(1.0)),
            },
        ],
        None,
    )
    .unwrap();
    let mid_ddl_snap = Arc::new(db.begin_read().unwrap());
    let mid_ddl_seq = mid_ddl_snap.read_seq();
    oracle.assert_snapshot_matches(&mid_ddl_snap, mid_ddl_seq, "mvcc_mid_ddl_visible");
    exec_tracked_write(
        &db,
        &mut oracle,
        Durability::Immediate,
        vec![ModelOp::DropTable {
            name: String::from("temp_ddl"),
        }],
        None,
    )
    .unwrap();
    oracle.assert_snapshot_matches(&mid_ddl_snap, mid_ddl_seq, "mvcc_mid_ddl_after_drop");
    oracle.assert_snapshot_matches(&pinned_snap1, 1, "mvcc_pin1_after_ddl_drop");
    drop(mid_ddl_snap);
    drop(pinned_snap1);

    // 5. Now with zero active snapshots, `compact_all` + `close` MUST reclaim all obsolete VLogs,
    //    `PendingFree` pages, and retired files with ZERO space or file leaks!
    assert_eq!(db.status().active_snapshots, 0);
    db.compact_all().unwrap();
    oracle.mark_durable_up_to(oracle.head_seq());
    ShadowOracle::assert_zero_leaks(&db, &vfs, true, "mvcc_final_clean");

    let final_rtx = Arc::new(db.begin_read().unwrap());
    oracle.assert_snapshot_matches(&final_rtx, oracle.head_seq(), "mvcc_final_read");
    drop(final_rtx);

    db.close().unwrap();
    drop(db);

    let ro = DbEngine::open_read_only(
        Arc::clone(&vfs) as Arc<dyn StoreVfs>,
        DbOptions::read_only(),
    )
    .unwrap();
    oracle.verify_and_adopt_recovery(&ro, "mvcc_final_ro");
    ShadowOracle::assert_zero_leaks(&ro, &vfs, true, "mvcc_final_ro_leaks");
}

// ============================================================================
// Campaign 5: Targeted P0/P1 ACID, Fault, Rollover & Security Regressions
// ============================================================================

/// Covers every VOPR blind spot identified in audit `#756`:
/// 1. `DropTable` + flush + reopen + `compact_all()` (purges dropped table & still compacts higher tids).
/// 2. `ENOSPC` during `flush_and_checkpoint()` and `compact_all()` (clean abort, no desync/orphans).
/// 3. `FsyncGate` on `CURRENT`, `MANIFEST-`, `INDEX-`, `VLOG-`, `WAL-`, and `SyncDir`.
/// 4. `Immediate` <-> `Buffered` durability mode switching across reopens.
/// 5. `DbTableSource` snapshot-pinned-before-flush `ExactEmpty` regression.
/// 6. Aggressive `MANIFEST` & `VLOG` rollover under power-loss crashes.
pub fn run_p0_p1_acid_and_fault_regressions() {
    // 1. DropTable + flush + reopen + compact_all() must purge dropped table & compact higher tid.
    {
        let vfs = Arc::new(SimVfs::new(0xD801_0001));
        let opts = compact_opts(0xD801_0001, Durability::Immediate);
        let mut oracle = ShadowOracle::new();
        let db = DbEngine::open(Arc::clone(&vfs) as Arc<dyn StoreVfs>, opts.clone()).unwrap();
        exec_tracked_write(
            &db,
            &mut oracle,
            Durability::Immediate,
            vec![
                ModelOp::CreateTable {
                    name: String::from("dropped_tbl"),
                    columns: blobs_cols(),
                    pk_cols: vec![0],
                },
                ModelOp::CreateTable {
                    name: String::from("live_tbl"),
                    columns: users_cols(),
                    pk_cols: vec![0],
                },
                ModelOp::Put {
                    table: String::from("dropped_tbl"),
                    row: blob_row(1, "v", &large_payload("drop_me", 900)),
                },
                ModelOp::Put {
                    table: String::from("dropped_tbl"),
                    row: blob_row(2, "s", "inline"),
                },
                ModelOp::Put {
                    table: String::from("live_tbl"),
                    row: user_row(1, Some("keep1"), Some(1.0)),
                },
            ],
            None,
        )
        .unwrap();
        db.flush_and_checkpoint().unwrap();
        exec_tracked_write(
            &db,
            &mut oracle,
            Durability::Immediate,
            vec![
                ModelOp::Put {
                    table: String::from("live_tbl"),
                    row: user_row(2, Some("keep2"), Some(2.0)),
                },
                ModelOp::DropTable {
                    name: String::from("dropped_tbl"),
                },
            ],
            None,
        )
        .unwrap();
        db.flush_and_checkpoint().unwrap();
        oracle.mark_durable_up_to(oracle.head_seq());
        db.close().unwrap();
        drop(db);

        let mut ropts = opts.clone();
        ropts.create_if_missing = false;
        let db2 = DbEngine::open(Arc::clone(&vfs) as Arc<dyn StoreVfs>, ropts).unwrap();
        oracle.verify_and_adopt_recovery(&db2, "drop_reopen");
        db2.compact_all().unwrap();
        assert_eq!(db2.status().live_sty_segments, 1);
        assert_eq!(db2.status().live_vlog_segments, 0);
        ShadowOracle::assert_zero_leaks(&db2, &vfs, true, "drop_reopen_compact");
        db2.close().unwrap();
    }

    // 2. ENOSPC during flush_and_checkpoint() and compact_all() -> clean abort, Ready, zero desync.
    {
        let vfs = Arc::new(SimVfs::new(0xD801_0002));
        let opts = compact_opts(0xD801_0002, Durability::Immediate);
        let mut oracle = ShadowOracle::new();
        let db = DbEngine::open(Arc::clone(&vfs) as Arc<dyn StoreVfs>, opts).unwrap();
        exec_tracked_write(
            &db,
            &mut oracle,
            Durability::Immediate,
            vec![
                ModelOp::CreateTable {
                    name: String::from("t"),
                    columns: users_cols(),
                    pk_cols: vec![0],
                },
                ModelOp::Put {
                    table: String::from("t"),
                    row: user_row(1, Some("a"), Some(1.0)),
                },
            ],
            None,
        )
        .unwrap();

        // Trigger ENOSPC during flush_and_checkpoint().
        let cur = vfs.total_volatile_bytes();
        vfs.set_byte_quota(Some(cur + 64));
        assert!(matches!(
            db.flush_and_checkpoint(),
            Err(DbError::Io(IoError::StorageFull))
        ));
        vfs.clear_faults();
        assert_eq!(db.state(), EngineState::Ready);
        db.flush_and_checkpoint().unwrap();
        oracle.mark_durable_up_to(oracle.head_seq());

        // Second segment so compact_all() has real merge work, then fail compact_all() with ENOSPC.
        exec_tracked_write(
            &db,
            &mut oracle,
            Durability::Immediate,
            vec![ModelOp::Put {
                table: String::from("t"),
                row: user_row(2, Some("b"), Some(2.0)),
            }],
            None,
        )
        .unwrap();
        db.flush_and_checkpoint().unwrap();
        oracle.mark_durable_up_to(oracle.head_seq());

        let cur2 = vfs.total_volatile_bytes();
        vfs.set_byte_quota(Some(cur2 + 64));
        assert!(matches!(
            db.compact_all(),
            Err(DbError::Io(IoError::StorageFull))
        ));
        vfs.clear_faults();
        assert_eq!(db.state(), EngineState::Ready);
        db.compact_all().unwrap();
        ShadowOracle::assert_zero_leaks(&db, &vfs, true, "enospc_flush_compact_recovered");
        db.close().unwrap();
    }

    // 3. FsyncGate on CURRENT, MANIFEST-, INDEX-, VLOG-, and SyncDir -> ALL must poison engine!
    for (idx, (op_kind, prefix, trigger_action)) in [
        (OpKind::SyncData, Some("CURRENT"), "flush"),
        (OpKind::SyncData, Some("MANIFEST-"), "flush"),
        (OpKind::SyncData, Some("INDEX-"), "flush"),
        (OpKind::SyncData, Some("VLOG-"), "vlog_put"),
        (OpKind::SyncDir, None, "flush"),
    ]
    .into_iter()
    .enumerate()
    {
        let seed = 0xD801_0100 + idx as u64;
        let vfs = Arc::new(SimVfs::new(seed));
        let opts = compact_opts(seed, Durability::Immediate);
        let mut oracle = ShadowOracle::new();
        let db = DbEngine::open(Arc::clone(&vfs) as Arc<dyn StoreVfs>, opts.clone()).unwrap();
        exec_tracked_write(
            &db,
            &mut oracle,
            Durability::Immediate,
            vec![
                ModelOp::CreateTable {
                    name: String::from("t"),
                    columns: blobs_cols(),
                    pk_cols: vec![0],
                },
                ModelOp::Put {
                    table: String::from("t"),
                    row: blob_row(1, "init", "small"),
                },
            ],
            None,
        )
        .unwrap();

        let mut rule = FaultRule::next_matching(op_kind, 1, InjectedFault::FsyncGate);
        if let Some(p) = prefix {
            rule = rule.with_file_prefix(p);
        }
        vfs.push_fault_rule(rule);

        let res = if trigger_action == "vlog_put" {
            exec_tracked_write(
                &db,
                &mut oracle,
                Durability::Immediate,
                vec![ModelOp::Put {
                    table: String::from("t"),
                    row: blob_row(2, "big", &large_payload("fsync_vlog", 1000)),
                }],
                None,
            )
            .map(|_| ())
            .map_err(|e| match e {
                TxError::IoPoisoned => DbError::IoPoisoned,
                TxError::Db(d) => d,
                _ => DbError::InvalidArgument("other"),
            })
        } else {
            db.flush_and_checkpoint().map(|_| ())
        };
        assert_eq!(
            res,
            Err(DbError::IoPoisoned),
            "FsyncGate on ({op_kind:?}, {prefix:?}) must return IoPoisoned"
        );
        assert_eq!(db.state(), EngineState::IoPoisoned);
        drop(db);

        let ctx = format!("fsyncgate_{op_kind:?}_{prefix:?}");
        let db2 = reopen_after_fault_or_crash(&vfs, &opts, &mut oracle, &ctx);
        db2.close().unwrap();
    }

    // 4. Immediate <-> Buffered reopen switching:
    //    (a) Immediate -> reopen Buffered -> ReorderSubset crash -> recovers cleanly.
    //    (b) Buffered -> reopen Immediate -> interior WAL bit-rot -> CorruptWalInterior.
    {
        let vfs = Arc::new(SimVfs::new(0xD801_0200));
        let imm = compact_opts(0xD801_0200, Durability::Immediate);
        let mut oracle = ShadowOracle::new();
        let db = DbEngine::open(Arc::clone(&vfs) as Arc<dyn StoreVfs>, imm.clone()).unwrap();
        exec_tracked_write(
            &db,
            &mut oracle,
            Durability::Immediate,
            vec![
                ModelOp::CreateTable {
                    name: String::from("t"),
                    columns: users_cols(),
                    pk_cols: vec![0],
                },
                ModelOp::Put {
                    table: String::from("t"),
                    row: user_row(1, Some("imm"), Some(1.0)),
                },
            ],
            None,
        )
        .unwrap();
        db.close().unwrap();
        drop(db);

        let mut buf_opts = compact_opts(0xD801_0200, Durability::Buffered);
        buf_opts.create_if_missing = false;
        let db_buf =
            DbEngine::open(Arc::clone(&vfs) as Arc<dyn StoreVfs>, buf_opts.clone()).unwrap();
        exec_tracked_write(
            &db_buf,
            &mut oracle,
            Durability::Buffered,
            vec![ModelOp::Put {
                table: String::from("t"),
                row: user_row(2, Some("buf1"), Some(2.0)),
            }],
            None,
        )
        .unwrap();
        exec_tracked_write(
            &db_buf,
            &mut oracle,
            Durability::Buffered,
            vec![ModelOp::Put {
                table: String::from("t"),
                row: user_row(3, Some("buf2"), Some(3.0)),
            }],
            None,
        )
        .unwrap();
        vfs.simulate_power_loss_with_policy(0x9999, CrashPolicy::ReorderSubset);
        drop(db_buf);

        let mut imm_reopen = imm.clone();
        imm_reopen.create_if_missing = false;
        let db_imm = DbEngine::open(Arc::clone(&vfs) as Arc<dyn StoreVfs>, imm_reopen).unwrap();
        oracle.verify_and_adopt_recovery(&db_imm, "buffered_to_immediate_reopen");
        // Write 2 Immediate WAL records and verify interior corruption is NOW strictly rejected!
        exec_tracked_write(
            &db_imm,
            &mut oracle,
            Durability::Immediate,
            vec![ModelOp::Put {
                table: String::from("t"),
                row: user_row(10, Some("strict1"), Some(10.0)),
            }],
            None,
        )
        .unwrap();
        exec_tracked_write(
            &db_imm,
            &mut oracle,
            Durability::Immediate,
            vec![ModelOp::Put {
                table: String::from("t"),
                row: user_row(11, Some("strict2"), Some(11.0)),
            }],
            None,
        )
        .unwrap();
        drop(db_imm);

        let wal = vfs
            .durable_file_names()
            .into_iter()
            .filter(|n| n.starts_with("WAL-"))
            .max()
            .unwrap();
        vfs.corrupt_file_bit(&wal, 20, 0x01).unwrap();
        assert!(matches!(
            DbEngine::open_read_only(
                Arc::clone(&vfs) as Arc<dyn StoreVfs>,
                DbOptions::read_only()
            ),
            Err(DbError::CorruptWalInterior(_))
        ));
    }

    // 5. DbTableSource snapshot-pinned-before-flush ExactEmpty regression (P0-7).
    {
        let vfs = Arc::new(SimVfs::new(0xD801_0300));
        let opts = compact_opts(0xD801_0300, Durability::Immediate);
        let mut oracle = ShadowOracle::new();
        let db = DbEngine::open(Arc::clone(&vfs) as Arc<dyn StoreVfs>, opts).unwrap();
        exec_tracked_write(
            &db,
            &mut oracle,
            Durability::Immediate,
            vec![
                ModelOp::CreateTable {
                    name: String::from("t"),
                    columns: users_cols(),
                    pk_cols: vec![0],
                },
                ModelOp::Put {
                    table: String::from("t"),
                    row: user_row(1, Some("pre_flush"), Some(1.0)),
                },
            ],
            None,
        )
        .unwrap();
        let pinned_before_flush = Arc::new(db.begin_read().unwrap());
        db.flush_and_checkpoint().unwrap();
        oracle.mark_durable_up_to(oracle.head_seq());
        // Oracle Access Path E opens DbTableSource AFTER flush on the pre-flush ReadTx!
        oracle.assert_snapshot_matches(&pinned_before_flush, 1, "pinned_before_flush_sql");
        drop(pinned_before_flush);
        db.close().unwrap();
    }

    // 6. Aggressive MANIFEST & VLOG rollover under TearAllUnsynced + DropAllUnsynced crashes!
    for (pidx, policy) in [CrashPolicy::DropAllUnsynced, CrashPolicy::TearAllUnsynced]
        .into_iter()
        .enumerate()
    {
        let seed = 0xD801_0400 + pidx as u64;
        let vfs = Arc::new(SimVfs::new(seed));
        let mut opts = compact_opts(seed, Durability::Immediate);
        opts.manifest_rollover_bytes = 256; // triggers MANIFEST rollover on every checkpoint!
        opts.vlog_rollover_bytes = 2048; // triggers VLOG rollover every ~2 large rows!
        let mut oracle = ShadowOracle::new();
        let mut db = DbEngine::open(Arc::clone(&vfs) as Arc<dyn StoreVfs>, opts.clone()).unwrap();
        exec_tracked_write(
            &db,
            &mut oracle,
            Durability::Immediate,
            vec![ModelOp::CreateTable {
                name: String::from("b"),
                columns: blobs_cols(),
                pk_cols: vec![0],
            }],
            None,
        )
        .unwrap();
        for round in 0..6i64 {
            exec_tracked_write(
                &db,
                &mut oracle,
                Durability::Immediate,
                vec![
                    ModelOp::Put {
                        table: String::from("b"),
                        row: blob_row(round * 2, "r", &large_payload(&format!("v{round}a"), 1200)),
                    },
                    ModelOp::Put {
                        table: String::from("b"),
                        row: blob_row(
                            round * 2 + 1,
                            "r",
                            &large_payload(&format!("v{round}b"), 1200),
                        ),
                    },
                ],
                None,
            )
            .unwrap();
            db.flush_and_checkpoint().unwrap();
            oracle.mark_durable_up_to(oracle.head_seq());
            if round % 2 == 1 {
                vfs.simulate_power_loss_with_policy(seed ^ (round as u64), policy);
                drop(db);
                db = reopen_after_fault_or_crash(
                    &vfs,
                    &opts,
                    &mut oracle,
                    &format!("rollover_{policy:?}_r{round}"),
                );
            }
        }
        db.compact_all().unwrap();
        ShadowOracle::assert_zero_leaks(&db, &vfs, true, "rollover_final");
        db.close().unwrap();
    }
}

// ============================================================================
// Campaign 6: Secondary Unique & Non-Unique Index Concurrency, SQL & MVCC GC
// ============================================================================

/// Stresses `PageDomain::SecIdx` across:
/// 1. SQL NULL-distinct uniqueness, self-upsert, key-change freeing, delete-then-reinsert,
///    savepoint rollback after `UniqueViolation`, and `CreateIndex` backfill collision rejection.
/// 2. Concurrent `OptimisticTx` unique-constraint races (disjoint PKs, update skew, delete-vs-insert)
///    across MemTable, flush, and compaction boundaries.
/// 3. MVCC Snapshot Isolation for `get_by_index` & SQL `WHERE` across `DropIndex` + `compact_all`,
///    plus zero leaked `SecIdx` pages after snapshot release + purge + reopen.
pub fn run_secidx_concurrency_and_unique_campaign() {
    let vfs = Arc::new(SimVfs::new(0x5EC1_0001));
    let opts = compact_opts(0x5EC1_0001, Durability::Immediate);
    let mut oracle = ShadowOracle::new();
    let db = DbEngine::open(Arc::clone(&vfs) as Arc<dyn StoreVfs>, opts.clone()).unwrap();

    // 1. Create table with composite & single-col columns, insert initial rows with duplicate
    //    email to verify CreateIndex(Unique) aborts cleanly before WAL write.
    let emp_cols = vec![
        ColumnSpec {
            name: String::from("id"),
            logical_type: LogicalType::Int64,
            nullable: false,
        },
        ColumnSpec {
            name: String::from("email"),
            logical_type: LogicalType::Utf8,
            nullable: true,
        },
        ColumnSpec {
            name: String::from("dept"),
            logical_type: LogicalType::Utf8,
            nullable: true,
        },
        ColumnSpec {
            name: String::from("rank"),
            logical_type: LogicalType::Int64,
            nullable: true,
        },
    ];
    let emp = |id: i64, email: Option<&str>, dept: Option<&str>, rank: Option<i64>| {
        vec![
            ScalarValue::Int64(id),
            email.map_or(ScalarValue::Null, |s| ScalarValue::Utf8(String::from(s))),
            dept.map_or(ScalarValue::Null, |s| ScalarValue::Utf8(String::from(s))),
            rank.map_or(ScalarValue::Null, ScalarValue::Int64),
        ]
    };

    exec_tracked_write(
        &db,
        &mut oracle,
        Durability::Immediate,
        vec![
            ModelOp::CreateTable {
                name: String::from("emp"),
                columns: emp_cols,
                pk_cols: vec![0],
            },
            ModelOp::Put {
                table: String::from("emp"),
                row: emp(1, Some("dup@x.com"), Some("eng"), Some(1)),
            },
            ModelOp::Put {
                table: String::from("emp"),
                row: emp(2, Some("dup@x.com"), Some("eng"), Some(2)),
            },
        ],
        None,
    )
    .unwrap();

    // Populated-table CreateIndex(Unique) with duplicate -> UniqueViolation, zero WAL side effects.
    assert_eq!(
        db.create_index("emp", "uq_email", vec![1], IndexKind::Unique),
        Err(TxError::UniqueViolation {
            index: String::from("uq_email")
        })
    );
    assert_eq!(db.status().published_commit_seq, 1);

    // Fix duplicate, add multiple NULLs (SQL NULL-distinct), then create Unique + Secondary + Composite Unique.
    exec_tracked_write(
        &db,
        &mut oracle,
        Durability::Immediate,
        vec![
            ModelOp::Put {
                table: String::from("emp"),
                row: emp(2, Some("bob@x.com"), Some("eng"), Some(2)),
            },
            ModelOp::Put {
                table: String::from("emp"),
                row: emp(3, None, Some("ops"), None),
            },
            ModelOp::Put {
                table: String::from("emp"),
                row: emp(4, None, Some("ops"), None),
            },
            ModelOp::CreateIndex {
                table: String::from("emp"),
                name: String::from("uq_email"),
                cols: vec![1],
                kind: IndexKind::Unique,
            },
            ModelOp::CreateIndex {
                table: String::from("emp"),
                name: String::from("idx_dept"),
                cols: vec![2],
                kind: IndexKind::Secondary,
            },
            ModelOp::CreateIndex {
                table: String::from("emp"),
                name: String::from("uq_dept_rank"),
                cols: vec![2, 3],
                kind: IndexKind::Unique,
            },
        ],
        None,
    )
    .unwrap();

    // Eager WriteTx::put UniqueViolation + savepoint cleanliness + self-upsert + key-change reuse.
    {
        let mut w = db.begin_write().unwrap();
        let bad_row = emp(5, Some("bob@x.com"), Some("sales"), Some(1));
        assert_eq!(
            oracle.latest_snapshot().check_unique_put("emp", &bad_row),
            Some(String::from("uq_email"))
        );
        assert_eq!(
            w.put("emp", bad_row),
            Err(TxError::UniqueViolation {
                index: String::from("uq_email")
            })
        );
        // Self-upsert keeping same email & changing dept/rank succeeds.
        let r1 = emp(1, Some("dup@x.com"), Some("eng"), Some(10));
        w.put("emp", r1.clone()).unwrap();
        // Savepoint -> change PK=2 email to "bob2@x.com", reuse "bob@x.com" on PK=5 -> rollback!
        let sp = w.savepoint();
        w.put("emp", emp(2, Some("bob2@x.com"), Some("eng"), Some(2)))
            .unwrap();
        w.put("emp", emp(5, Some("bob@x.com"), Some("sales"), Some(1)))
            .unwrap();
        w.rollback_to(sp);
        // After rollback, "bob@x.com" is owned by PK=2 again!
        assert_eq!(
            w.put("emp", emp(5, Some("bob@x.com"), Some("sales"), Some(1))),
            Err(TxError::UniqueViolation {
                index: String::from("uq_email")
            })
        );
        // Composite unique with one NULL column (SQL NULL-distinct) succeeds twice!
        let r5 = emp(5, Some("erin@x.com"), Some("eng"), None);
        let r6 = emp(6, Some("frank@x.com"), Some("eng"), None);
        w.put("emp", r5.clone()).unwrap();
        w.put("emp", r6.clone()).unwrap();
        oracle.stage_commit(vec![
            ModelOp::Put {
                table: String::from("emp"),
                row: r1,
            },
            ModelOp::Put {
                table: String::from("emp"),
                row: r5,
            },
            ModelOp::Put {
                table: String::from("emp"),
                row: r6,
            },
        ]);
        let seq = w.commit().unwrap();
        oracle.confirm_staged(seq, Durability::Immediate);
    }

    let snap_pre_race = Arc::new(db.begin_read().unwrap());
    let snap_pre_seq = snap_pre_race.read_seq();
    oracle.assert_snapshot_matches(&snap_pre_race, snap_pre_seq, "secidx_pre_race_mem");

    // 2. Concurrent OptimisticTx Race A (MemTable): disjoint PKs inserting same unique key!
    {
        let mut t1 = db.begin_optimistic_tx().unwrap();
        let mut t2 = db.begin_optimistic_tx().unwrap();
        let row_t1 = emp(101, Some("race_mem@x.com"), Some("eng"), Some(101));
        let row_t2 = emp(102, Some("race_mem@x.com"), Some("ops"), Some(102));
        t1.put("emp", row_t1.clone()).unwrap();
        t2.put("emp", row_t2).unwrap();

        oracle.stage_commit(vec![ModelOp::Put {
            table: String::from("emp"),
            row: row_t1,
        }]);
        let s1 = t1.commit().expect("first optimistic unique insert wins");
        oracle.confirm_staged(s1, Durability::Immediate);

        assert_eq!(
            t2.commit(),
            Err(TxError::UniqueViolation {
                index: String::from("uq_email")
            }),
            "second overlapping OptimisticTx with disjoint PK & same unique key must fail with UniqueViolation"
        );
    }

    // Flush to PageDomain::SecIdx B+Tree + SEG-*.sty, then run Races B & C across flushed B+Tree!
    db.flush_and_checkpoint().unwrap();
    oracle.mark_durable_up_to(oracle.head_seq());

    // Race B (flushed B+Tree): update skew where two disjoint PKs move onto the same unique key.
    {
        let mut t1 = db.begin_optimistic_tx().unwrap();
        let mut t2 = db.begin_optimistic_tx().unwrap();
        let r1 = emp(5, Some("moved@x.com"), Some("eng"), Some(50));
        let r2 = emp(6, Some("moved@x.com"), Some("eng"), Some(60));
        t1.put("emp", r1.clone()).unwrap();
        t2.put("emp", r2).unwrap();

        oracle.stage_commit(vec![ModelOp::Put {
            table: String::from("emp"),
            row: r1,
        }]);
        let s1 = t1.commit().unwrap();
        oracle.confirm_staged(s1, Durability::Immediate);
        assert_eq!(
            t2.commit(),
            Err(TxError::UniqueViolation {
                index: String::from("uq_email")
            })
        );
    }

    // Race C (flushed B+Tree): delete-vs-insert race on "bob@x.com" (owned by PK=2).
    // C1: insert commits first while PK=2 still alive -> UniqueViolation.
    {
        let mut t_ins = db.begin_optimistic_tx().unwrap();
        t_ins
            .put("emp", emp(200, Some("bob@x.com"), Some("ops"), Some(200)))
            .unwrap();
        assert_eq!(
            t_ins.commit(),
            Err(TxError::UniqueViolation {
                index: String::from("uq_email")
            })
        );
    }
    // C2: t_del deletes PK=2 and commits BEFORE t_ins (started at same S_snap) commits -> t_ins succeeds!
    {
        let mut t_del = db.begin_optimistic_tx().unwrap();
        let mut t_ins = db.begin_optimistic_tx().unwrap();
        t_del.delete("emp", &[ScalarValue::Int64(2)]).unwrap();
        let r_ins = emp(201, Some("bob@x.com"), Some("ops"), Some(201));
        t_ins.put("emp", r_ins.clone()).unwrap();

        oracle.stage_commit(vec![ModelOp::Delete {
            table: String::from("emp"),
            pk: vec![ScalarValue::Int64(2)],
        }]);
        let s1 = t_del.commit().unwrap();
        oracle.confirm_staged(s1, Durability::Immediate);

        oracle.stage_commit(vec![ModelOp::Put {
            table: String::from("emp"),
            row: r_ins,
        }]);
        let s2 = t_ins
            .commit()
            .expect("insert after concurrent delete freed unique key must commit cleanly");
        oracle.confirm_staged(s2, Durability::Immediate);
    }

    // Verify P4 WAL redo preserves SecIdx entries cleanly across crash without flush!
    let pre_crash_rtx = Arc::new(db.begin_read().unwrap());
    oracle.assert_snapshot_matches(&pre_crash_rtx, oracle.head_seq(), "secidx_pre_crash");
    drop(pre_crash_rtx);
    drop(snap_pre_race);

    vfs.simulate_power_loss_with_policy(0x5EC1_C0DE, CrashPolicy::DropAllUnsynced);
    drop(db);
    let db2 = reopen_after_fault_or_crash(&vfs, &opts, &mut oracle, "secidx_wal_redo_reopen");

    // 3. Pin snapshot before DropIndex + flush + compaction -> verify SI then purge!
    let snap_before_drop = Arc::new(db2.begin_read().unwrap());
    let snap_before_drop_seq = snap_before_drop.read_seq();
    oracle.assert_snapshot_matches(
        &snap_before_drop,
        snap_before_drop_seq,
        "secidx_pin_before_drop",
    );

    exec_tracked_write(
        &db2,
        &mut oracle,
        Durability::Immediate,
        vec![
            ModelOp::DropIndex {
                name: String::from("idx_dept"),
            },
            ModelOp::DropIndex {
                name: String::from("uq_dept_rank"),
            },
            ModelOp::Put {
                table: String::from("emp"),
                row: emp(202, Some("post_drop@x.com"), Some("eng"), Some(10)),
            },
        ],
        None,
    )
    .unwrap();
    db2.flush_and_checkpoint().unwrap();
    oracle.mark_durable_up_to(oracle.head_seq());
    db2.compact_all().unwrap();

    // Pinned snapshot MUST still see dropped indexes & exact rows via get_by_index + SQL!
    oracle.assert_snapshot_matches(
        &snap_before_drop,
        snap_before_drop_seq,
        "secidx_pin_after_compact",
    );
    drop(snap_before_drop);

    // Now compact_all with 0 pinned snapshots -> purges dropped index prefixes & reclaims SecIdx pages!
    db2.compact_all().unwrap();
    ShadowOracle::assert_zero_leaks(&db2, &vfs, true, "secidx_final_clean");
    let final_rtx = Arc::new(db2.begin_read().unwrap());
    oracle.assert_snapshot_matches(&final_rtx, oracle.head_seq(), "secidx_final_verify");
    drop(final_rtx);
    db2.close().unwrap();
}

/// Regression suite for all M4.2b audit `#834` P0/P1/P2 fixes:
/// - P0-1: `next_index_id` persisted across `DropIndex` + manifest rollover + reopen (no ID reuse).
/// - P0-2: `persist_superblock_flip(..., ckpt = None)` (compaction / `dur_changed`) with pending DDL.
/// - P0-4: Multi-threaded concurrent `begin_read` + flush/compaction/VLog-GC stress (zero UAF).
/// - P1-1: Unflushed MemTable VLog/SecIdx safety + reopened VLog-only dropped table purge.
/// - P1-2: `ENOSPC` atomicity on `tables_mvcc`/`indexes_mvcc` + cross-table `indexes_mvcc` preservation.
/// - P1-4: `ReadTx::get_by_index` scalar type/scale/unit validation (`SchemaMismatch`).
/// - P1-5: Unique overlay index scaling, delete+reinsert, and multi-unique-index atomicity.
/// - P2-1: Concurrent `OptimisticTx::create_index` same-name conflict -> `TxError::WriteConflict`.
/// - P2-2: `put_batch` statement atomicity via savepoint/rollback on mid-batch `UniqueViolation`.
pub fn run_m42b_audit_p0_p1_p2_regressions() {
    let emp_cols = || {
        vec![
            ColumnSpec {
                name: String::from("id"),
                logical_type: LogicalType::Int64,
                nullable: false,
            },
            ColumnSpec {
                name: String::from("email"),
                logical_type: LogicalType::Utf8,
                nullable: true,
            },
            ColumnSpec {
                name: String::from("tag"),
                logical_type: LogicalType::Utf8,
                nullable: true,
            },
        ]
    };

    // P0-1: DropIndex + manifest rollover + reopen must NOT reuse index_id = 1!
    {
        let vfs = Arc::new(SimVfs::new(0x8340_0001));
        let mut opts = compact_opts(0x8340_0001, Durability::Immediate);
        opts.manifest_rollover_bytes = 1; // force rollover on every flush!
        let db = DbEngine::open(Arc::clone(&vfs) as Arc<dyn StoreVfs>, opts.clone()).unwrap();
        let mut w = db.begin_write().unwrap();
        w.create_table("t1", emp_cols(), vec![0]).unwrap();
        let iid1 = w
            .create_index("t1", "i1", vec![1], IndexKind::Unique)
            .unwrap();
        assert_eq!(iid1, 1);
        w.put(
            "t1",
            vec![
                ScalarValue::Int64(10),
                ScalarValue::Utf8(String::from("collide@x.com")),
                ScalarValue::Utf8(String::from("a")),
            ],
        )
        .unwrap();
        w.commit().unwrap();
        db.flush_and_checkpoint().unwrap();

        // Drop i1 and flush (triggers manifest rollover while stale id=1 keys remain in SecIdx B+Tree).
        db.drop_index("i1").unwrap();
        db.flush_and_checkpoint().unwrap();
        db.close().unwrap();
        drop(db);

        let mut ropts = opts;
        ropts.create_if_missing = false;
        let db2 = DbEngine::open(Arc::clone(&vfs) as Arc<dyn StoreVfs>, ropts).unwrap();
        let mut w2 = db2.begin_write().unwrap();
        w2.create_table("t2", emp_cols(), vec![0]).unwrap();
        w2.create_index("t2", "i2", vec![1], IndexKind::Unique)
            .unwrap();
        w2.put(
            "t2",
            vec![
                ScalarValue::Int64(99),
                ScalarValue::Utf8(String::from("collide@x.com")),
                ScalarValue::Utf8(String::from("b")),
            ],
        )
        .unwrap();
        w2.commit().unwrap();
        let i2_def = db2
            .list_indexes()
            .into_iter()
            .find(|i| i.name == "i2")
            .unwrap();
        assert!(
            i2_def.index_id >= 2,
            "P0-1: index_id reused after DropIndex + rollover + reopen: {}",
            i2_def.index_id
        );
        let rtx = db2.begin_read().unwrap();
        let hits = rtx
            .get_by_index(
                "t2",
                "i2",
                &[ScalarValue::Utf8(String::from("collide@x.com"))],
            )
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0][0], ScalarValue::Int64(99));
        drop(rtx);
        db2.verify().unwrap();
        db2.compact_all().unwrap();
        db2.verify().unwrap();
        db2.close().unwrap();
    }

    // P0-2: persist_superblock_flip(..., ckpt = None) via compact_table AND dur_changed with pending DDL.
    {
        let vfs = Arc::new(SimVfs::new(0x8340_0002));
        let mut opts = compact_opts(0x8340_0002, Durability::Immediate);
        opts.memtable_flush_bytes = 64 * 1024 * 1024; // prevent step_maintenance from flushing
        opts.wal_checkpoint_bytes = 64 * 1024 * 1024;
        opts.l0_compaction_trigger = 2;
        opts.auto_maintenance_mult = 0;
        let db = DbEngine::open(Arc::clone(&vfs) as Arc<dyn StoreVfs>, opts.clone()).unwrap();

        // Create t0 with 2 flushed L0 segments so step_maintenance picks t0 for compaction.
        let mut w = db.begin_write().unwrap();
        w.create_table("t0", users_cols(), vec![0]).unwrap();
        w.put("t0", user_row(1, Some("a"), Some(1.0))).unwrap();
        w.commit().unwrap();
        db.flush_and_checkpoint().unwrap();
        let mut w = db.begin_write().unwrap();
        w.put("t0", user_row(2, Some("b"), Some(2.0))).unwrap();
        w.commit().unwrap();
        db.flush_and_checkpoint().unwrap();

        // Commit uncheckpointed DDL (CreateTable + CreateIndex) WITHOUT flushing!
        let mut w = db.begin_write().unwrap();
        w.create_table("t_ddl", emp_cols(), vec![0]).unwrap();
        w.create_index("t_ddl", "idx_ddl", vec![1], IndexKind::Unique)
            .unwrap();
        w.put(
            "t_ddl",
            vec![
                ScalarValue::Int64(1),
                ScalarValue::Utf8(String::from("ddl@x.com")),
                ScalarValue::Null,
            ],
        )
        .unwrap();
        w.commit().unwrap();

        // Trigger compact_table_inner on t0 (ckpt = None) while DDL is pending in WAL!
        let cstats = db.step_maintenance(65_536).unwrap();
        assert!(
            cstats.merged_segments >= 2,
            "expected t0 compaction during step_maintenance"
        );
        // Immediate verify MUST pass (zero dup table_id / dup index_id).
        db.verify().unwrap();

        // Crash reopen with Durability::Buffered (triggers dur_changed flip with ckpt = None!).
        vfs.simulate_power_loss_with_policy(0x8340_C001, CrashPolicy::DropAllUnsynced);
        drop(db);
        let mut ropts = opts;
        ropts.create_if_missing = false;
        ropts.durability = Durability::Buffered;
        let db2 = DbEngine::open(Arc::clone(&vfs) as Arc<dyn StoreVfs>, ropts.clone()).unwrap();
        db2.verify().unwrap();
        let rtx = db2.begin_read().unwrap();
        let hits = rtx
            .get_by_index(
                "t_ddl",
                "idx_ddl",
                &[ScalarValue::Utf8(String::from("ddl@x.com"))],
            )
            .unwrap();
        assert_eq!(hits.len(), 1);
        drop(rtx);

        // Crash again and reopen after dur_changed flip -> MUST STILL PASS!
        vfs.simulate_power_loss_with_policy(0x8340_C002, CrashPolicy::DropAllUnsynced);
        drop(db2);
        let db3 = DbEngine::open(Arc::clone(&vfs) as Arc<dyn StoreVfs>, ropts).unwrap();
        db3.verify().unwrap();
        db3.close().unwrap();
    }

    // P0-4: Multi-threaded concurrent begin_read + flush/compaction/VLog-GC stress (zero UAF!).
    {
        use std::sync::atomic::{AtomicBool, Ordering};
        let vfs = Arc::new(SimVfs::new(0x8340_0004));
        let mut opts = compact_opts(0x8340_0004, Durability::Buffered);
        opts.vlog_threshold_bytes = 64;
        opts.l0_compaction_trigger = 2;
        let db = DbEngine::open(Arc::clone(&vfs) as Arc<dyn StoreVfs>, opts).unwrap();
        {
            let mut w = db.begin_write().unwrap();
            w.create_table("mt", blobs_cols(), vec![0]).unwrap();
            w.create_index("mt", "idx_tag", vec![1], IndexKind::Secondary)
                .unwrap();
            for i in 0..20i64 {
                w.put("mt", blob_row(i, "init", &large_payload("v0", 120)))
                    .unwrap();
            }
            w.commit().unwrap();
            db.flush_and_checkpoint().unwrap();
        }
        let done = Arc::new(AtomicBool::new(false));
        let mut handles = Vec::new();
        for _ in 0..4 {
            let db_r = Arc::clone(&db);
            let d = Arc::clone(&done);
            handles.push(std::thread::spawn(move || {
                while !d.load(Ordering::Relaxed) {
                    let rtx = db_r.begin_read().unwrap();
                    let rows = rtx.scan_rows("mt").unwrap();
                    assert_eq!(rows.len(), 20);
                    let _ = rtx.get("mt", &[ScalarValue::Int64(5)]).unwrap();
                    let _ = rtx
                        .get_by_index("mt", "idx_tag", &[ScalarValue::Utf8(String::from("tag"))])
                        .unwrap();
                }
            }));
        }
        for round in 0..40u64 {
            let mut w = db.begin_write().unwrap();
            for i in 0..5u64 {
                let k = ((round * 5 + i) % 20) as i64;
                w.put(
                    "mt",
                    blob_row(k, "tag", &large_payload(&format!("r{round}_{k}"), 120)),
                )
                .unwrap();
            }
            w.commit().unwrap();
            if round.is_multiple_of(3) {
                db.flush_and_checkpoint().unwrap();
            }
            if round.is_multiple_of(6) {
                db.compact_all().unwrap();
            }
        }
        done.store(true, Ordering::Relaxed);
        for h in handles {
            h.join().unwrap();
        }
        db.compact_all().unwrap();
        db.verify().unwrap();
        db.close().unwrap();
    }

    // P1-1: Unflushed DropTable VLog/SecIdx safety + reopened VLog-only dropped table purge.
    {
        let vfs = Arc::new(SimVfs::new(0x8340_0011));
        let mut opts = compact_opts(0x8340_0011, Durability::Immediate);
        opts.vlog_threshold_bytes = 64;
        opts.memtable_flush_bytes = 64 * 1024 * 1024;
        opts.wal_checkpoint_bytes = 64 * 1024 * 1024;
        opts.auto_maintenance_mult = 0;
        let db = DbEngine::open(Arc::clone(&vfs) as Arc<dyn StoreVfs>, opts.clone()).unwrap();
        let mut w = db.begin_write().unwrap();
        w.create_table("vonly", blobs_cols(), vec![0]).unwrap();
        w.create_index("vonly", "v_idx", vec![1], IndexKind::Secondary)
            .unwrap();
        w.put("vonly", blob_row(1, "k1", &large_payload("big1", 200)))
            .unwrap();
        w.commit().unwrap();
        db.flush_and_checkpoint().unwrap();

        // Write another VLog row and drop the table in MemTable (not flushed yet).
        let mut w = db.begin_write().unwrap();
        w.put("vonly", blob_row(2, "k2", &large_payload("big2", 200)))
            .unwrap();
        w.drop_table("vonly").unwrap();
        w.commit().unwrap();
        // Step maintenance BEFORE flush: must NOT purge tables_mvcc early!
        db.step_maintenance(65_536).unwrap();
        // Flush, close, and reopen with a VLog-only dropped table (0 .sty segments!).
        db.flush_and_checkpoint().unwrap();
        db.close().unwrap();
        drop(db);

        let mut ropts = opts;
        ropts.create_if_missing = false;
        let db2 = DbEngine::open(Arc::clone(&vfs) as Arc<dyn StoreVfs>, ropts).unwrap();
        db2.compact_all().unwrap();
        assert_eq!(
            db2.status().live_vlog_segments,
            0,
            "P1-1: reopened VLog-only dropped table leaked VLog segment"
        );
        ShadowOracle::assert_zero_leaks(&db2, &vfs, true, "p1_1_vlog_only_dropped_reopen");
        db2.close().unwrap();
    }

    // P1-2, P1-4, P1-5, P2-1, P2-2 regressions.
    {
        let vfs = Arc::new(SimVfs::new(0x8340_0012));
        let opts = compact_opts(0x8340_0012, Durability::Immediate);
        let db = DbEngine::open(Arc::clone(&vfs) as Arc<dyn StoreVfs>, opts).unwrap();
        let typed_cols = vec![
            ColumnSpec {
                name: String::from("id"),
                logical_type: LogicalType::Int64,
                nullable: false,
            },
            ColumnSpec {
                name: String::from("price"),
                logical_type: LogicalType::Decimal {
                    precision: 10,
                    scale: 2,
                },
                nullable: true,
            },
            ColumnSpec {
                name: String::from("code"),
                logical_type: LogicalType::Utf8,
                nullable: true,
            },
        ];
        let mut w = db.begin_write().unwrap();
        w.create_table("items", typed_cols.clone(), vec![0])
            .unwrap();
        w.create_table("other", typed_cols, vec![0]).unwrap();
        w.create_index("items", "uq_price", vec![1], IndexKind::Unique)
            .unwrap();
        w.create_index("items", "uq_code", vec![2], IndexKind::Unique)
            .unwrap();
        let dec = |value: i128, scale: i8| ScalarValue::Decimal128 {
            value,
            precision: 10,
            scale,
        };
        w.put(
            "items",
            vec![
                ScalarValue::Int64(1),
                dec(1234, 2),
                ScalarValue::Utf8(String::from("c1")),
            ],
        )
        .unwrap();
        // P1-5: multi-unique-index atomicity: price is new (5678), code collides ("c1") ->
        // uq_price MUST NOT record 5678 in overlay sec map after failing on uq_code!
        assert_eq!(
            w.put(
                "items",
                vec![
                    ScalarValue::Int64(2),
                    dec(5678, 2),
                    ScalarValue::Utf8(String::from("c1")),
                ],
            ),
            Err(TxError::UniqueViolation {
                index: String::from("uq_code")
            })
        );
        // Inserting price=5678 with fresh code "c2" MUST succeed!
        w.put(
            "items",
            vec![
                ScalarValue::Int64(2),
                dec(5678, 2),
                ScalarValue::Utf8(String::from("c2")),
            ],
        )
        .unwrap();
        w.commit().unwrap();

        // P1-4: ReadTx::get_by_index must reject mismatched types and wrong Decimal scales!
        let rtx = db.begin_read().unwrap();
        assert!(matches!(
            rtx.get_by_index("items", "uq_price", &[dec(1234, 3)]),
            Err(DbError::SchemaMismatch(_))
        ));
        assert!(matches!(
            rtx.get_by_index("items", "uq_code", &[ScalarValue::Int64(1)]),
            Err(DbError::SchemaMismatch(_))
        ));
        assert_eq!(
            rtx.get_by_index("items", "uq_price", &[dec(1234, 2)])
                .unwrap()
                .len(),
            1
        );
        drop(rtx);

        // P1-5: delete + reinsert same unique key in same WriteTx + newly created unique index.
        let mut w = db.begin_write().unwrap();
        w.delete("items", &[ScalarValue::Int64(1)]).unwrap();
        w.put(
            "items",
            vec![
                ScalarValue::Int64(10),
                dec(1234, 2),
                ScalarValue::Utf8(String::from("c1")),
            ],
        )
        .unwrap();
        w.commit().unwrap();

        // P2-1: Concurrent OptimisticTx::create_index with same name on disjoint tables -> WriteConflict!
        let mut o1 = db.begin_optimistic_tx().unwrap();
        let mut o2 = db.begin_optimistic_tx().unwrap();
        o1.create_index("items", "shared_idx_name", vec![2], IndexKind::Secondary)
            .unwrap();
        o2.create_index("other", "shared_idx_name", vec![2], IndexKind::Secondary)
            .unwrap();
        o1.commit().unwrap();
        assert_eq!(o2.commit(), Err(TxError::WriteConflict));

        // P2-2: put_batch statement atomicity on mid-batch UniqueViolation.
        {
            use stury::model::columnar::{ColumnData, ColumnVector, VectorBatch};
            let mut w = db.begin_write().unwrap();
            // Pre-existing row in same tx BEFORE put_batch must survive batch rollback!
            w.put(
                "items",
                vec![
                    ScalarValue::Int64(50),
                    dec(9999, 2),
                    ScalarValue::Utf8(String::from("keep_me")),
                ],
            )
            .unwrap();
            let bad_batch = VectorBatch {
                columns: vec![
                    ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(vec![60, 61])),
                    ColumnVector::try_from_scalars(
                        LogicalType::Decimal {
                            precision: 10,
                            scale: 2,
                        },
                        &[dec(6000, 2), dec(6000, 2)],
                    )
                    .unwrap(),
                    ColumnVector::try_from_scalars(
                        LogicalType::Utf8,
                        &[
                            ScalarValue::Utf8(String::from("b60")),
                            ScalarValue::Utf8(String::from("b61")),
                        ],
                    )
                    .unwrap(),
                ],
                sel: None,
                raw_len: 2,
                batch_seq: 0,
                batch_sub_seq: 0,
                outlier_mask: None,
                outlier_rows: None,
            };
            assert_eq!(
                w.put_batch("items", &bad_batch),
                Err(TxError::UniqueViolation {
                    index: String::from("uq_price")
                })
            );
            // Row 60 from the failed batch MUST be rolled back; row 50 MUST remain!
            assert_eq!(w.get("items", &[ScalarValue::Int64(60)]).unwrap(), None);
            assert!(w.get("items", &[ScalarValue::Int64(50)]).unwrap().is_some());
            w.commit().unwrap();
        }

        // P1-2: ENOSPC during compact_all with dropped index must keep engine Ready & atomic.
        db.drop_index("shared_idx_name").unwrap();
        db.flush_and_checkpoint().unwrap();
        let cur = vfs.total_volatile_bytes();
        vfs.set_byte_quota(Some(cur + 32));
        let _ = db.compact_all();
        vfs.clear_faults();
        assert_eq!(db.state(), EngineState::Ready);
        db.compact_all().unwrap();
        ShadowOracle::assert_zero_leaks(&db, &vfs, true, "p1_2_enospc_index_atomic");
        db.close().unwrap();
    }
}

/// End-to-end campaign for `.sidx` BM25F ranking (weights + tie-break), `CreateIndex(Search)`
/// backfill on populated multi-segment tables, unified `.sidx` + `MemSearchDelta` + VLog fallback
/// search, pinned MVCC snapshots across `DropIndex`/`DropTable`/compaction, `ReadTx::search_source`,
/// and ZERO `.sty` I/O on 0-hit segments (verified directly via `SimVfs::op_trace()`).
pub fn run_sidx_search_bm25f_sql_zero_io_and_mvcc_campaign() {
    let vfs = Arc::new(SimVfs::new(0x51D7_2026));
    let mut opts = compact_opts(0x51D7_2026, Durability::Immediate);
    opts.vlog_threshold_bytes = 256;
    let db = DbEngine::open(Arc::clone(&vfs) as Arc<dyn StoreVfs>, opts).unwrap();

    let cols = vec![
        ColumnSpec {
            name: String::from("id"),
            logical_type: LogicalType::Int64,
            nullable: false,
        },
        ColumnSpec {
            name: String::from("title"),
            logical_type: LogicalType::Utf8,
            nullable: true,
        },
        ColumnSpec {
            name: String::from("body"),
            logical_type: LogicalType::Utf8,
            nullable: true,
        },
    ];
    let doc = |id: i64, title: &str, body: &str| {
        vec![
            ScalarValue::Int64(id),
            ScalarValue::Utf8(String::from(title)),
            ScalarValue::Utf8(String::from(body)),
        ]
    };

    // Segment 1 (pre-populated BEFORE Search index exists -> exercises backfill on CreateIndex!).
    let mut w = db.begin_write().unwrap();
    w.create_table("docs", cols, vec![0]).unwrap();
    w.put("docs", doc(1, "rust storage", "columnar engine fast"))
        .unwrap();
    w.put(
        "docs",
        doc(2, "python notes", "rust rust mentioned in body"),
    )
    .unwrap();
    w.put("docs", doc(3, "tie doc", "alpha beta")).unwrap();
    w.put("docs", doc(4, "tie doc", "alpha beta")).unwrap();
    w.commit().unwrap();
    db.flush_and_checkpoint().unwrap();

    // Segment 2 (disjoint vocabulary + one VLog row > 256B!).
    let mut w = db.begin_write().unwrap();
    w.put("docs", doc(5, "zig compiler", "manual memory safety"))
        .unwrap();
    w.put(
        "docs",
        doc(
            6,
            "vlog giant",
            &format!("rust columnar {}", "x".repeat(400)),
        ),
    )
    .unwrap();
    w.commit().unwrap();
    db.flush_and_checkpoint().unwrap();

    // Create weighted BM25F Search index (title weight 4.0 = 64, body weight 1.0 = 16) on populated table!
    db.create_index_with_weights(
        "docs",
        "idx_docs_srch",
        vec![1, 2],
        IndexKind::Search,
        vec![64, 16],
    )
    .unwrap();
    let st = db.status();
    assert_eq!(st.live_sty_segments, 2);
    assert_eq!(st.live_sidx_segments, 2);
    assert_eq!(db.verify().unwrap().verified_sidx_segments, 2);

    // Add an unflushed MemTable row (in MemSearchDelta) + overwrite row 3 (shadowing seg 1 ord 2!).
    let mut w = db.begin_write().unwrap();
    w.put("docs", doc(7, "rust memtable", "unflushed delta row"))
        .unwrap();
    w.put("docs", doc(3, "updated doc", "completely replaced"))
        .unwrap();
    w.commit().unwrap();

    let rtx = Arc::new(db.begin_read().unwrap());
    // 1. Weighted BM25F: title-match docs (1, 7) outrank body-only match (2, 6); VLog row 6 included!
    let hits = rtx
        .search("docs", "idx_docs_srch", "rust", &SearchOptions::default())
        .unwrap();
    let hit_ids: Vec<i64> = hits
        .iter()
        .map(|h| match h.pk[0] {
            ScalarValue::Int64(n) => n,
            _ => unreachable!(),
        })
        .collect();
    assert_eq!(hit_ids.len(), 4);
    assert!(
        hit_ids.contains(&1)
            && hit_ids.contains(&2)
            && hit_ids.contains(&6)
            && hit_ids.contains(&7)
    );
    assert!(
        hits[0].pk[0] == ScalarValue::Int64(1) || hits[0].pk[0] == ScalarValue::Int64(7),
        "4x title weight must rank title match above body match: {hits:?}"
    );
    // 2. Shadowed row 3 must NOT match "alpha" anymore; row 4 still matches!
    let alpha_hits = rtx
        .search("docs", "idx_docs_srch", "alpha", &SearchOptions::default())
        .unwrap();
    assert_eq!(alpha_hits.len(), 1);
    assert_eq!(alpha_hits[0].pk[0], ScalarValue::Int64(4));

    // 3. ReadTx::search_source returns `[id, title, body, _score]` queryable by SQL!
    let ssrc = rtx
        .search_source(
            "docs",
            "idx_docs_srch",
            "rust columnar",
            &SearchOptions {
                require_all_terms: true,
                ..SearchOptions::default()
            },
        )
        .unwrap();
    let srows = QueryEngine::new()
        .with_table("s", Arc::new(ssrc) as Arc<dyn TableSource>)
        .query_sql_serial("SELECT id, _score FROM s ORDER BY _score DESC, id ASC")
        .unwrap()
        .rows();
    assert_eq!(srows.len(), 2); // rows 1 (.sidx) and 6 (VLog fallback)!

    // 4. Pin snapshot `rtx` BEFORE compact_all() & DropIndex — must stay bit-exact!
    db.compact_all().unwrap();
    let st_after = db.status();
    assert_eq!(st_after.live_sty_segments, 1);
    assert_eq!(st_after.live_sidx_segments, 1);

    // 5. ZERO `.sty` I/O on 0-hit query (SingleCleanSty after compact + Drop of VLog row 6)!
    let mut w = db.begin_write().unwrap();
    w.delete("docs", &[ScalarValue::Int64(6)]).unwrap();
    w.commit().unwrap();
    db.flush_and_checkpoint().unwrap();
    db.compact_all().unwrap();
    // Pinned `rtx` still sees old snapshot including row 6 and old .sidx!
    assert_eq!(
        rtx.search("docs", "idx_docs_srch", "rust", &SearchOptions::default())
            .unwrap()
            .len(),
        4
    );
    drop(rtx);
    // Now gc_horizon advances: compact_all unlinks retired .sidx & .sty!
    db.compact_all().unwrap();
    assert_eq!(db.status().live_sidx_segments, 1);

    // Enable SimVfs tracing and verify ZERO Read ops on `SEG-*.sty` for 0-hit SQL & Regex queries!
    let rtx2 = Arc::new(db.begin_read().unwrap());
    let src2 = Arc::new(DbTableSource::from_read_tx(Arc::clone(&rtx2), "docs").unwrap());
    let qe2 = QueryEngine::new().with_table("docs", Arc::clone(&src2) as Arc<dyn TableSource>);
    vfs.set_tracing(true);
    let before_trace = vfs.op_trace().len();
    for sql in [
        "SELECT * FROM docs WHERE search(body, 'nonexistenttokenxyz')",
        "SELECT * FROM docs WHERE title LIKE '%zzzzmissing%'",
        "SELECT * FROM docs WHERE title ILIKE '%ZZZZMISSING%'",
        "SELECT * FROM docs WHERE contains(body, 'qqqqabsent')",
    ] {
        let rows = qe2.query_sql_serial(sql).unwrap().rows();
        assert!(rows.is_empty(), "expected 0 rows for `{sql}`");
    }
    let mut re_miss = stury::ops::query::ScanHint::default();
    re_miss.text_hints.push((
        2,
        stury::ops::query::TextSearchHint::Regex(String::from("qqqqabsent|zzzzmissing")),
    ));
    let re_msrc = src2
        .open_source_with_hint(
            None,
            &[],
            None,
            None,
            &re_miss,
            &stury::host::InlineExecutor,
            &stury::host::NeverCancel,
        )
        .unwrap();
    let mut re_cur = re_msrc.new_cursor();
    let mut re_batch = stury::model::columnar::OwnedBatch::new_with_schema(&[], 0);
    assert!(
        !re_cur
            .next_batch(&mut re_batch, &stury::host::NeverCancel)
            .unwrap(),
        "expected 0 rows for 0-hit TextSearchHint::Regex"
    );
    let sty_reads: usize = vfs.op_trace()[before_trace..]
        .iter()
        .filter(|r| r.op == OpKind::Read && r.file.starts_with("SEG-"))
        .count();
    assert_eq!(
        sty_reads, 0,
        "0-hit .sidx queries must perform ZERO SEG-*.sty reads, got {sty_reads}"
    );
    vfs.set_tracing(false);

    // Positive SQL text_hints queries return exact rows.
    let q_rust = qe2
        .query_sql_serial("SELECT id FROM docs WHERE search(title, 'rust') ORDER BY id")
        .unwrap()
        .rows();
    assert_eq!(
        q_rust,
        vec![vec![ScalarValue::Int64(1)], vec![ScalarValue::Int64(7)]]
    );
    let q_ilike = qe2
        .query_sql_serial("SELECT id FROM docs WHERE title ILIKE '%ZIG%' ORDER BY id")
        .unwrap()
        .rows();
    assert_eq!(q_ilike, vec![vec![ScalarValue::Int64(5)]]);
    drop(re_cur);
    drop(re_msrc);
    drop(qe2);
    drop(src2);
    drop(rtx2);

    // 6. Variant column Search + SQL pushdown (short len 20, short len 40 with 0xA1 header, long len 160).
    let var_str = |s: &str| {
        let mut raw = Vec::new();
        stury::model::columnar::variant_enc::encode_str(&mut raw, s.as_bytes());
        ScalarValue::variant(&stury::model::columnar::VARIANT_EMPTY_METADATA, &raw)
    };
    let mut w = db.begin_write().unwrap();
    w.create_table(
        "vdocs",
        vec![
            ColumnSpec {
                name: String::from("id"),
                logical_type: LogicalType::Int64,
                nullable: false,
            },
            ColumnSpec {
                name: String::from("payload"),
                logical_type: LogicalType::Variant,
                nullable: true,
            },
        ],
        vec![0],
    )
    .unwrap();
    // Len 20 (header 0x51 = 'Q'), len 40 (header 0xA1 invalid UTF-8!), len 160 (long string).
    w.put(
        "vdocs",
        vec![ScalarValue::Int64(1), var_str("alpha beta gamma 123")],
    )
    .unwrap();
    w.put(
        "vdocs",
        vec![
            ScalarValue::Int64(2),
            var_str("delta needle forty chars variant string!"),
        ],
    )
    .unwrap();
    let long_s = format!("omega needle {}", "padding ".repeat(20));
    w.put("vdocs", vec![ScalarValue::Int64(3), var_str(&long_s)])
        .unwrap();
    w.commit().unwrap();
    db.create_index("vdocs", "idx_vdocs_srch", vec![1], IndexKind::Search)
        .unwrap();
    // Verify in MemTable BEFORE flush AND after flush+compact (.sidx)!
    for phase in 0..2 {
        if phase == 1 {
            db.flush_and_checkpoint().unwrap();
            db.compact_all().unwrap();
        }
        let vrtx = Arc::new(db.begin_read().unwrap());
        let vhits = vrtx
            .search(
                "vdocs",
                "idx_vdocs_srch",
                "needle",
                &SearchOptions::default(),
            )
            .unwrap();
        let vpks: Vec<i64> = vhits
            .iter()
            .map(|h| match h.pk[0] {
                ScalarValue::Int64(id) => id,
                _ => panic!("expected Int64 pk"),
            })
            .collect();
        let mut vpks_sorted = vpks.clone();
        vpks_sorted.sort_unstable();
        assert_eq!(
            vpks_sorted,
            vec![2, 3],
            "Variant search failed at phase {phase}"
        );
        let vsrc = Arc::new(DbTableSource::from_read_tx(Arc::clone(&vrtx), "vdocs").unwrap());
        let vqe = QueryEngine::new().with_table("vdocs", vsrc as Arc<dyn TableSource>);
        let sql_ids = vqe
            .query_sql_serial("SELECT id FROM vdocs WHERE payload LIKE '%needle%' ORDER BY id")
            .unwrap()
            .rows();
        assert_eq!(
            sql_ids,
            vec![vec![ScalarValue::Int64(2)], vec![ScalarValue::Int64(3)]],
            "Variant SQL LIKE failed at phase {phase}"
        );
        let sql_ilike = vqe
            .query_sql_serial("SELECT id FROM vdocs WHERE payload ILIKE '%GAMMA%' ORDER BY id")
            .unwrap()
            .rows();
        assert_eq!(
            sql_ilike,
            vec![vec![ScalarValue::Int64(1)]],
            "Variant SQL ILIKE failed at phase {phase}"
        );
    }

    // DropIndex + compact_all unlinks SRCH-*.sidx cleanly with zero leaks!
    db.drop_index("idx_docs_srch").unwrap();
    db.drop_index("idx_vdocs_srch").unwrap();
    db.flush_and_checkpoint().unwrap();
    db.compact_all().unwrap();
    assert_eq!(db.status().live_sidx_segments, 0);
    ShadowOracle::assert_zero_leaks(&db, &vfs, true, "sidx_campaign_final");
    db.close().unwrap();
}
