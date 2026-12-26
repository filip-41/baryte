use super::*;
use crate::host::WriteAt;
use crate::ops::store::test_vfs::MemStoreVfs;
use crate::ops::store::wire::SUPERBLOCK_SLOT_LEN;

fn user_cols() -> Vec<ColumnSpec> {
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
fn test_opts() -> DbOptions {
    let mut o = DbOptions::read_write();
    (
        o.page_size_exp,
        o.vlog_threshold_bytes,
        o.auto_maintenance_mult,
    ) = (12, 128, 0);
    o
}

struct FaultFile {
    inner: Box<dyn StoreFile>,
    fail_sync: Arc<AtomicBool>,
    fail_enospc: Arc<AtomicBool>,
}
impl ReadAt for FaultFile {
    fn len(&self) -> u64 {
        self.inner.len()
    }
    fn read_exact_at(&self, o: u64, b: &mut [u8]) -> Result<(), IoError> {
        self.inner.read_exact_at(o, b)
    }
}
impl WriteAt for FaultFile {
    fn write_at(&self, o: u64, b: &[u8]) -> Result<usize, IoError> {
        if self.fail_enospc.load(Ordering::Acquire) {
            return Err(IoError::StorageFull);
        }
        self.inner.write_at(o, b)
    }
}
impl StoreFile for FaultFile {
    fn set_len(&self, n: u64) -> Result<(), IoError> {
        self.inner.set_len(n)
    }
    fn sync_data(&self) -> Result<(), IoError> {
        if self.fail_sync.load(Ordering::Acquire) {
            return Err(IoError::Other);
        }
        self.inner.sync_data()
    }
    fn sync_all(&self) -> Result<(), IoError> {
        self.sync_data()
    }
}
struct FaultVfs {
    inner: MemStoreVfs,
    fail_sync: Arc<AtomicBool>,
    fail_enospc: Arc<AtomicBool>,
}
impl FaultVfs {
    fn new() -> Self {
        Self {
            inner: MemStoreVfs::new(),
            fail_sync: Arc::new(AtomicBool::new(false)),
            fail_enospc: Arc::new(AtomicBool::new(false)),
        }
    }
}
impl StoreVfs for FaultVfs {
    fn open_file(&self, n: &str) -> Result<Box<dyn StoreFile>, IoError> {
        Ok(Box::new(FaultFile {
            inner: self.inner.open_file(n)?,
            fail_sync: Arc::clone(&self.fail_sync),
            fail_enospc: Arc::clone(&self.fail_enospc),
        }))
    }
    fn open_read_only(&self, n: &str) -> Result<Box<dyn ReadAt>, IoError> {
        self.inner.open_read_only(n)
    }
    fn create_file(&self, n: &str) -> Result<Box<dyn StoreFile>, IoError> {
        Ok(Box::new(FaultFile {
            inner: self.inner.create_file(n)?,
            fail_sync: Arc::clone(&self.fail_sync),
            fail_enospc: Arc::clone(&self.fail_enospc),
        }))
    }
    fn rename(&self, f: &str, t: &str) -> Result<(), IoError> {
        self.inner.rename(f, t)
    }
    fn remove_file(&self, n: &str) -> Result<(), IoError> {
        self.inner.remove_file(n)
    }
    fn read_dir_names(&self) -> Result<Vec<String>, IoError> {
        self.inner.read_dir_names()
    }
    fn sync_dir(&self) -> Result<(), IoError> {
        if self.fail_sync.load(Ordering::Acquire) {
            return Err(IoError::Other);
        }
        self.inner.sync_dir()
    }
    fn try_lock_exclusive(&self, n: &str) -> Result<Box<dyn StoreLock>, IoError> {
        self.inner.try_lock_exclusive(n)
    }
}

#[test]
fn write_tx_ryow_savepoints_snapshot_isolation_flush_and_drop_table() {
    let vfs = Arc::new(MemStoreVfs::new());
    let db = DbEngine::open(vfs.clone(), test_opts()).unwrap();
    assert_eq!(db.state(), EngineState::Ready);
    assert_eq!(db.advance_logical_clock(100), 100);
    assert_eq!(db.advance_logical_clock(0), 100);
    assert_eq!(db.advance_logical_clock(1u64 << 32), 1u64 << 32);

    let mut w = db.begin_write().unwrap();
    assert_eq!(w.create_table("users", user_cols(), vec![0]).unwrap(), 1);
    w.put(
        "users",
        vec![
            ScalarValue::Int64(1),
            ScalarValue::Utf8("alice".into()),
            ScalarValue::Float64(10.0),
        ],
    )
    .unwrap();
    let sp = w.savepoint();
    w.put(
        "users",
        vec![
            ScalarValue::Int64(1),
            ScalarValue::Utf8("tmp".into()),
            ScalarValue::Float64(99.0),
        ],
    )
    .unwrap();
    w.put(
        "users",
        vec![
            ScalarValue::Int64(2),
            ScalarValue::Utf8("bob_tmp".into()),
            ScalarValue::Float64(20.0),
        ],
    )
    .unwrap();
    w.rollback_to(sp);
    assert_eq!(w.get("users", &[ScalarValue::Int64(2)]).unwrap(), None);
    assert_eq!(
        w.get("users", &[ScalarValue::Int64(1)]).unwrap().unwrap()[1],
        ScalarValue::Utf8("alice".into())
    );
    assert_eq!(w.commit().unwrap(), 1);

    let snap1 = db.begin_read().unwrap();
    assert_eq!(snap1.snapshot_seq(), 1);
    assert_eq!(db.status().active_snapshots, 1);

    let batch = rows_to_owned_batch(
        &[
            vec![
                ScalarValue::Int64(1),
                ScalarValue::Utf8("alice_v2".into()),
                ScalarValue::Float64(25.0),
            ],
            vec![
                ScalarValue::Int64(2),
                ScalarValue::Utf8("bob".into()),
                ScalarValue::Float64(30.0),
            ],
        ],
        &[LogicalType::Int64, LogicalType::Utf8, LogicalType::Float64],
    )
    .unwrap();
    let mut w2 = db.begin_write().unwrap();
    assert_eq!(w2.put_batch("users", &batch).unwrap(), 2);
    assert_eq!(w2.commit().unwrap(), 2);
    assert_eq!(db.flush_and_checkpoint().unwrap().flushed_rows, 3);

    let mut w3 = db.begin_write().unwrap();
    w3.delete("users", &[ScalarValue::Int64(1)]).unwrap();
    w3.put(
        "users",
        vec![
            ScalarValue::Int64(3),
            ScalarValue::Utf8("carol".into()),
            ScalarValue::Float64(40.0),
        ],
    )
    .unwrap();
    assert_eq!(w3.commit().unwrap(), 3);
    db.flush_and_checkpoint().unwrap();
    db.compact_all().unwrap();

    assert_eq!(
        snap1
            .get("users", &[ScalarValue::Int64(1)])
            .unwrap()
            .unwrap()[1],
        ScalarValue::Utf8("alice".into())
    );
    assert_eq!(snap1.scan_rows("users").unwrap().len(), 1);

    let mut w4 = db.begin_write().unwrap();
    w4.drop_table("users").unwrap();
    assert_eq!(w4.commit().unwrap(), 4);
    assert!(snap1.table_def("users").is_some());
    drop(snap1);

    let snap4 = db.begin_read().unwrap();
    assert!(snap4.table_def("users").is_none());
    assert!(matches!(
        snap4.get("users", &[ScalarValue::Int64(2)]),
        Err(DbError::NotFound(_))
    ));
    drop(snap4);

    db.compact_all().unwrap();
    assert_eq!(db.status().live_sty_segments, 0);
    let rep = db.verify().unwrap();
    assert_eq!(
        rep.verified_index_pages + rep.free_index_pages,
        db.status().index_allocated_pages
    );
    db.close().unwrap();
    assert_eq!(db.state(), EngineState::Closed);
}

#[test]
fn drop_table_reopen_compact_all_does_not_wedge_or_leak() {
    let vfs = Arc::new(MemStoreVfs::new());
    let db = DbEngine::open(vfs.clone(), test_opts()).unwrap();
    let mut w = db.begin_write().unwrap();
    w.create_table("t1", user_cols(), vec![0]).unwrap();
    w.create_table("t2", user_cols(), vec![0]).unwrap();
    for i in 1..=5i64 {
        w.put(
            "t1",
            vec![
                ScalarValue::Int64(i),
                ScalarValue::Utf8(format!("a{i}")),
                ScalarValue::Float64(1.0),
            ],
        )
        .unwrap();
        w.put(
            "t2",
            vec![
                ScalarValue::Int64(i),
                ScalarValue::Utf8(format!("b{i}")),
                ScalarValue::Float64(2.0),
            ],
        )
        .unwrap();
    }
    w.commit().unwrap();
    db.flush_and_checkpoint().unwrap();

    let mut w2 = db.begin_write().unwrap();
    w2.drop_table("t1").unwrap();
    w2.put(
        "t2",
        vec![
            ScalarValue::Int64(6),
            ScalarValue::Utf8("b6".into()),
            ScalarValue::Float64(3.0),
        ],
    )
    .unwrap();
    w2.commit().unwrap();
    db.flush_and_checkpoint().unwrap();
    db.close().unwrap();

    let db2 = DbEngine::open(vfs.clone(), test_opts()).unwrap();
    let stats = db2.compact_all().unwrap();
    assert!(stats.merged_segments >= 2);
    assert_eq!(db2.status().live_sty_segments, 1);
    assert!(db2.verify().is_ok());
    db2.close().unwrap();
}

#[test]
fn optimistic_tx_fcw_get_for_update_savepoints_and_disjoint_ddl() {
    let vfs = Arc::new(MemStoreVfs::new());
    let db = DbEngine::open(vfs, test_opts()).unwrap();
    let mut w = db.begin_write().unwrap();
    w.create_table("kv", user_cols(), vec![0]).unwrap();
    w.put(
        "kv",
        vec![
            ScalarValue::Int64(1),
            ScalarValue::Utf8("init".into()),
            ScalarValue::Float64(1.0),
        ],
    )
    .unwrap();
    w.commit().unwrap();

    let (mut t1, mut t2, mut t3, mut t4, mut t_readlock) = (
        db.begin_optimistic_tx().unwrap(),
        db.begin_optimistic_tx().unwrap(),
        db.begin_optimistic_tx().unwrap(),
        db.begin_optimistic_tx().unwrap(),
        db.begin_optimistic_tx().unwrap(),
    );
    t1.put(
        "kv",
        vec![
            ScalarValue::Int64(1),
            ScalarValue::Utf8("t1".into()),
            ScalarValue::Float64(2.0),
        ],
    )
    .unwrap();
    t2.put(
        "kv",
        vec![
            ScalarValue::Int64(1),
            ScalarValue::Utf8("t2".into()),
            ScalarValue::Float64(3.0),
        ],
    )
    .unwrap();
    let sp = t3.savepoint();
    t3.put(
        "kv",
        vec![
            ScalarValue::Int64(1),
            ScalarValue::Utf8("rolled_back".into()),
            ScalarValue::Float64(0.0),
        ],
    )
    .unwrap();
    t3.rollback_to(sp);
    t3.put(
        "kv",
        vec![
            ScalarValue::Int64(2),
            ScalarValue::Utf8("t3".into()),
            ScalarValue::Float64(4.0),
        ],
    )
    .unwrap();
    assert!(
        t4.get_for_update("kv", &[ScalarValue::Int64(1)])
            .unwrap()
            .is_some()
    );
    t4.put(
        "kv",
        vec![
            ScalarValue::Int64(3),
            ScalarValue::Utf8("t4".into()),
            ScalarValue::Float64(5.0),
        ],
    )
    .unwrap();
    assert!(
        t_readlock
            .get_for_update("kv", &[ScalarValue::Int64(1)])
            .unwrap()
            .is_some()
    );

    assert!(t1.commit().is_ok());
    assert_eq!(t2.commit(), Err(TxError::WriteConflict));
    assert!(t3.commit().is_ok());
    assert_eq!(t4.commit(), Err(TxError::WriteConflict));
    assert_eq!(t_readlock.commit(), Err(TxError::WriteConflict));

    let (mut da, mut db_tx) = (
        db.begin_optimistic_tx().unwrap(),
        db.begin_optimistic_tx().unwrap(),
    );
    da.create_table("a", user_cols(), vec![0]).unwrap();
    db_tx.create_table("b", user_cols(), vec![0]).unwrap();
    assert!(da.commit().is_ok());
    assert!(db_tx.commit().is_ok());
}

#[test]
fn wal_crash_recovery_cp01_cp05_cp07_cp08_vlog_gc_and_bitrot() {
    let vfs = Arc::new(MemStoreVfs::new());
    let db = DbEngine::open(vfs.clone(), test_opts()).unwrap();
    assert!(matches!(
        DbEngine::open(vfs.clone(), test_opts()),
        Err(DbError::Locked)
    ));

    let (big_v1, big_v2) = ("V".repeat(256), "W".repeat(256));
    let mut w = db.begin_write().unwrap();
    w.create_table("blobs", user_cols(), vec![0]).unwrap();
    w.put(
        "blobs",
        vec![
            ScalarValue::Int64(10),
            ScalarValue::Utf8(big_v1.clone()),
            ScalarValue::Float64(1.0),
        ],
    )
    .unwrap();
    w.put(
        "blobs",
        vec![
            ScalarValue::Int64(20),
            ScalarValue::Utf8(big_v1.clone()),
            ScalarValue::Float64(2.0),
        ],
    )
    .unwrap();
    w.commit().unwrap();
    let mut w2 = db.begin_write().unwrap();
    w2.put(
        "blobs",
        vec![
            ScalarValue::Int64(10),
            ScalarValue::Utf8(big_v2.clone()),
            ScalarValue::Float64(3.0),
        ],
    )
    .unwrap();
    w2.commit().unwrap();

    drop(db);
    for (fname, garbage) in [
        (
            SegmentKind::Wal.file_name(3),
            vec![0xDE, 0xAD, 0xBE, 0xEF, 0x42],
        ),
        (
            SegmentKind::Manifest.file_name(1),
            vec![0xBA, 0xAD, 0xF0, 0x0D],
        ),
        (SegmentKind::Index.file_name(2), vec![0xAA; 4096]),
    ] {
        let mut raw = vfs.raw_bytes(&fname).unwrap();
        raw.extend_from_slice(&garbage);
        vfs.overwrite_raw(&fname, raw);
    }
    let vname = vfs
        .read_dir_names()
        .unwrap()
        .into_iter()
        .find(|n| matches!(parse_segment_name(n), Some((SegmentKind::VLog, _))))
        .unwrap();
    let mut vraw = vfs.raw_bytes(&vname).unwrap();
    vraw.extend_from_slice(&[0x53, 0x54, 0x59, 0x56, 0xFF]);
    vfs.overwrite_raw(&vname, vraw);
    let mut cur_raw = vfs.raw_bytes(CURRENT_FILE_NAME).unwrap();
    cur_raw[SUPERBLOCK_SLOT_LEN + 10] ^= 0xFF;
    vfs.overwrite_raw(CURRENT_FILE_NAME, cur_raw);
    vfs.overwrite_raw(&SegmentKind::Sty.file_name(999), b"orphan".to_vec());

    let db2 = DbEngine::open(vfs.clone(), test_opts()).unwrap();
    assert!(vfs.raw_bytes(&SegmentKind::Sty.file_name(999)).is_none());
    let r = db2.begin_read().unwrap();
    assert_eq!(
        r.get("blobs", &[ScalarValue::Int64(10)]).unwrap().unwrap()[1],
        ScalarValue::Utf8(big_v2)
    );
    assert_eq!(
        r.get("blobs", &[ScalarValue::Int64(20)]).unwrap().unwrap()[1],
        ScalarValue::Utf8(big_v1)
    );
    drop(r);

    let cstats = db2.compact_all().unwrap();
    assert!(cstats.vlog_relocated_bytes > 0 && cstats.unlinked_files > 0);
    assert!(db2.verify().is_ok());
    db2.close().unwrap();

    let ro = DbEngine::open_read_only(vfs.clone(), DbOptions::read_only()).unwrap();
    assert_eq!(ro.state(), EngineState::ReadOnly);
    assert!(matches!(ro.begin_write(), Err(TxError::ReadOnly)));
    assert!(ro.verify().is_ok());

    let live_vlg = vfs
        .read_dir_names()
        .unwrap()
        .into_iter()
        .find(|n| matches!(parse_segment_name(n), Some((SegmentKind::VLog, _))))
        .unwrap();
    let mut bad = vfs.raw_bytes(&live_vlg).unwrap();
    bad[40] ^= 0x80;
    vfs.overwrite_raw(&live_vlg, bad);
    assert!(matches!(ro.verify(), Err(DbError::ChecksumMismatch(_))));
    assert!(matches!(
        DbEngine::open(vfs, test_opts()),
        Err(DbError::ChecksumMismatch(_))
    ));
}

#[test]
fn enospc_clean_abort_fsyncgate_poison_and_maintenance_stepper() {
    let fvfs = Arc::new(FaultVfs::new());
    let mut opts = test_opts();
    (opts.memtable_flush_bytes, opts.l0_compaction_trigger) = (64, 2);
    let db = DbEngine::open(fvfs.clone(), opts.clone()).unwrap();

    let mut w = db.begin_write().unwrap();
    w.create_table("t", user_cols(), vec![0]).unwrap();
    w.put(
        "t",
        vec![
            ScalarValue::Int64(1),
            ScalarValue::Utf8("a".into()),
            ScalarValue::Float64(1.0),
        ],
    )
    .unwrap();
    assert_eq!(w.commit().unwrap(), 1);

    fvfs.fail_enospc.store(true, Ordering::Release);
    let mut w_full = db.begin_write().unwrap();
    w_full
        .put(
            "t",
            vec![
                ScalarValue::Int64(2),
                ScalarValue::Utf8("b".into()),
                ScalarValue::Float64(2.0),
            ],
        )
        .unwrap();
    assert_eq!(
        w_full.commit(),
        Err(TxError::Db(DbError::Io(IoError::StorageFull)))
    );
    assert_eq!(db.state(), EngineState::Ready);
    assert_eq!(db.status().published_commit_seq, 1);
    assert_eq!(
        db.flush_and_checkpoint(),
        Err(DbError::Io(IoError::StorageFull))
    );
    assert_eq!(db.state(), EngineState::Ready);

    fvfs.fail_enospc.store(false, Ordering::Release);
    let mut w_ok = db.begin_write().unwrap();
    w_ok.put(
        "t",
        vec![
            ScalarValue::Int64(2),
            ScalarValue::Utf8("b".into()),
            ScalarValue::Float64(2.0),
        ],
    )
    .unwrap();
    assert_eq!(w_ok.commit().unwrap(), 2);
    assert_eq!(db.step_maintenance(100).unwrap().flushed_rows, 0);
    assert!(db.step_maintenance(8192).unwrap().flushed_rows > 0);
    assert!(db.verify().is_ok());

    fvfs.fail_sync.store(true, Ordering::Release);
    let mut w_boom = db.begin_write().unwrap();
    w_boom
        .put(
            "t",
            vec![
                ScalarValue::Int64(3),
                ScalarValue::Utf8("c".into()),
                ScalarValue::Float64(3.0),
            ],
        )
        .unwrap();
    assert_eq!(w_boom.commit(), Err(TxError::IoPoisoned));
    assert_eq!(db.state(), EngineState::IoPoisoned);
    assert!(matches!(db.begin_write(), Err(TxError::IoPoisoned)));
    assert!(matches!(db.close(), Err(DbError::IoPoisoned)));
    drop(db);

    fvfs.fail_sync.store(false, Ordering::Release);
    let db_rec = DbEngine::open(fvfs, opts).unwrap();
    let r = db_rec.begin_read().unwrap();
    assert!(r.get("t", &[ScalarValue::Int64(1)]).unwrap().is_some());
    assert!(r.get("t", &[ScalarValue::Int64(2)]).unwrap().is_some());
}

#[test]
fn variant_dictionary_metadata_survives_flush_and_scan() {
    let vfs = Arc::new(MemStoreVfs::new());
    let db = DbEngine::open(vfs, test_opts()).unwrap();
    let obj = ScalarValue::Struct(vec![
        (Box::from("city"), ScalarValue::Utf8("zurich".into())),
        (Box::from("pop"), ScalarValue::Int64(420_000)),
    ]);
    let v_scalar =
        crate::model::columnar::variant_column_from_scalars(&[obj]).slice_row_typed_scalar(0);
    let mut w = db.begin_write().unwrap();
    w.create_table(
        "docs",
        vec![
            ColumnSpec {
                name: String::from("id"),
                logical_type: LogicalType::Int64,
                nullable: false,
            },
            ColumnSpec {
                name: String::from("doc"),
                logical_type: LogicalType::Variant,
                nullable: true,
            },
        ],
        vec![0],
    )
    .unwrap();
    w.put("docs", vec![ScalarValue::Int64(1), v_scalar.clone()])
        .unwrap();
    w.commit().unwrap();
    db.flush_and_checkpoint().unwrap();

    let r = db.begin_read().unwrap();
    assert_eq!(
        r.get("docs", &[ScalarValue::Int64(1)]).unwrap().unwrap()[1],
        v_scalar
    );
    assert_eq!(
        r.scan_table("docs", None, &NeverCancel).unwrap()[0].columns[1].slice_row_typed_scalar(0),
        v_scalar
    );
}

#[test]
fn write_tx_is_owned_and_try_begin_write_returns_busy() {
    let vfs = Arc::new(MemStoreVfs::new());
    let db = DbEngine::open(vfs, test_opts()).unwrap();
    let w1: WriteTx = db.try_begin_write().unwrap();
    assert!(matches!(db.try_begin_write(), Err(TxError::Busy)));
    drop(w1);
    let w2: WriteTx = db.try_begin_write().unwrap();
    w2.commit().unwrap();
    assert!(db.try_begin_write().is_ok());
}

#[test]
fn buffered_close_does_not_mark_clean_and_recovers_torn_wal_tail() {
    let vfs: Arc<dyn StoreVfs> = Arc::new(MemStoreVfs::new());
    let mut opts = test_opts();
    opts.durability = Durability::Buffered;
    let db = DbEngine::open(Arc::clone(&vfs), opts.clone()).unwrap();
    let mut w = db.begin_write().unwrap();
    w.create_table(
        "t",
        vec![
            ColumnSpec {
                name: String::from("id"),
                logical_type: LogicalType::Int64,
                nullable: false,
            },
            ColumnSpec {
                name: String::from("v"),
                logical_type: LogicalType::Utf8,
                nullable: false,
            },
        ],
        vec![0],
    )
    .unwrap();
    w.put(
        "t",
        vec![ScalarValue::Int64(1), ScalarValue::Utf8("alpha".into())],
    )
    .unwrap();
    w.commit().unwrap();
    db.close().unwrap();

    let slot =
        read_superblock_quorum(vfs.open_read_only(CURRENT_FILE_NAME).unwrap().as_ref()).unwrap();
    assert_eq!(
        slot.state_flags & SUPERBLOCK_FLAG_CLEAN_SHUTDOWN,
        0,
        "Buffered close must not write SUPERBLOCK_FLAG_CLEAN_SHUTDOWN with unsynced WAL"
    );

    // Simulate a torn WAL tail after crash-after-close.
    let wal_name = vfs
        .read_dir_names()
        .unwrap()
        .into_iter()
        .find(|n| n.starts_with("WAL-"))
        .expect("live WAL file");
    let wf = vfs.open_file(&wal_name).unwrap();
    let cur_len = wf.len();
    wf.write_all_at(cur_len, &[0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03])
        .unwrap();
    drop(wf);

    let db2 = DbEngine::open(Arc::clone(&vfs), opts).unwrap();
    let rep = db2.verify().unwrap();
    assert!(rep.generation >= 1);
    let r = db2.begin_read().unwrap();
    assert_eq!(
        r.get("t", &[ScalarValue::Int64(1)]).unwrap(),
        Some(vec![
            ScalarValue::Int64(1),
            ScalarValue::Utf8("alpha".into())
        ])
    );
}

#[test]
fn stripe_cache_budget_enforces_cap_and_releases_on_drop() {
    let budget = StripeCacheBudget::new(8192);
    let g1 = budget.try_reserve(4096).expect("first 4KiB fits");
    assert_eq!(budget.used_bytes(), 4096);
    let g2 = budget.try_reserve(4096).expect("second 4KiB fits");
    assert_eq!(budget.used_bytes(), 8192);
    assert!(budget.try_reserve(1).is_none(), "budget cap enforced");
    drop(g1);
    assert_eq!(budget.used_bytes(), 4096);
    let g3 = budget.try_reserve(4096).expect("freed slot reusable");
    assert_eq!(budget.used_bytes(), 8192);
    drop(g2);
    drop(g3);
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn tx_overlay_lazy_ryow_index_handles_interleaved_gets_and_rollbacks() {
    let vfs = Arc::new(MemStoreVfs::new());
    let db = DbEngine::open(vfs, test_opts()).unwrap();
    let mut w = db.begin_write().unwrap();
    w.create_table(
        "kv",
        vec![
            ColumnSpec {
                name: String::from("k"),
                logical_type: LogicalType::Int64,
                nullable: false,
            },
            ColumnSpec {
                name: String::from("v"),
                logical_type: LogicalType::Int64,
                nullable: false,
            },
        ],
        vec![0],
    )
    .unwrap();
    for i in 0..128i64 {
        w.put(
            "kv",
            vec![ScalarValue::Int64(i), ScalarValue::Int64(i * 10)],
        )
        .unwrap();
    }
    for i in 0..128i64 {
        assert_eq!(
            w.get("kv", &[ScalarValue::Int64(i)]).unwrap(),
            Some(vec![ScalarValue::Int64(i), ScalarValue::Int64(i * 10)])
        );
    }
    let sp = w.savepoint();
    w.put("kv", vec![ScalarValue::Int64(5), ScalarValue::Int64(999)])
        .unwrap();
    w.delete("kv", &[ScalarValue::Int64(6)]).unwrap();
    assert_eq!(
        w.get("kv", &[ScalarValue::Int64(5)]).unwrap(),
        Some(vec![ScalarValue::Int64(5), ScalarValue::Int64(999)])
    );
    assert_eq!(w.get("kv", &[ScalarValue::Int64(6)]).unwrap(), None);
    w.rollback_to(sp);
    assert_eq!(
        w.get("kv", &[ScalarValue::Int64(5)]).unwrap(),
        Some(vec![ScalarValue::Int64(5), ScalarValue::Int64(50)])
    );
    assert_eq!(
        w.get("kv", &[ScalarValue::Int64(6)]).unwrap(),
        Some(vec![ScalarValue::Int64(6), ScalarValue::Int64(60)])
    );
    w.commit().unwrap();

    let mut opt = db.begin_optimistic_tx().unwrap();
    opt.put("kv", vec![ScalarValue::Int64(1), ScalarValue::Int64(777)])
        .unwrap();
    opt.delete("kv", &[ScalarValue::Int64(2)]).unwrap();
    assert_eq!(
        opt.get("kv", &[ScalarValue::Int64(1)]).unwrap(),
        Some(vec![ScalarValue::Int64(1), ScalarValue::Int64(777)])
    );
    assert_eq!(opt.get("kv", &[ScalarValue::Int64(2)]).unwrap(), None);
    assert_eq!(
        opt.get("kv", &[ScalarValue::Int64(3)]).unwrap(),
        Some(vec![ScalarValue::Int64(3), ScalarValue::Int64(30)])
    );
    opt.commit().unwrap();
}
