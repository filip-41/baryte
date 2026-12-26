//! Standalone VOPR Deterministic Simulation Testing (DST) harness for `.dbsty/` and `.sty`.
//!
//! All simulation infrastructure (`SimVfs`, fault schedules, crash triggers, deterministic clock
//! and PRNG) lives strictly inside `tests/dbsty_dst/` (0 production LOC).

#![forbid(unsafe_code)]

#[cfg(feature = "dbsty")]
mod campaigns;
#[cfg(feature = "dbsty")]
mod oracle;
mod sim_vfs;

use sim_vfs::{
    CrashPolicy, CrashSchedule, CrashTrigger, FaultConfig, FaultRule, FaultSchedule, InjectedFault,
    OpKind, OpOutcome, SectorSize, SimClock, SimRng, SimStoreVfs, SimVfs,
};
use stury::host::{Clock, IoError, Rng, StoreVfs, WriteAt};

#[test]
fn sim_vfs_unsynced_writes_lost_and_fsynced_survive() {
    let vfs = SimVfs::with_config(
        0x1111_2222,
        FaultConfig::default().with_crash_policy(CrashPolicy::DropAllUnsynced),
    );

    let f = vfs.create_file("WAL-0000000000000001.wal").unwrap();
    f.write_all_at(0, b"durable_prefix_v1").unwrap();
    f.sync_data().unwrap();
    vfs.sync_dir().unwrap();

    // Un-fsynced overwrite + append + set_len.
    f.write_all_at(0, b"UNSYNCED_OVERWRITE_AND_APPEND_DATA")
        .unwrap();
    assert!(vfs.has_unsynced_changes());
    assert_eq!(
        vfs.volatile_bytes("WAL-0000000000000001.wal").unwrap(),
        b"UNSYNCED_OVERWRITE_AND_APPEND_DATA"
    );
    assert_eq!(
        vfs.durable_bytes("WAL-0000000000000001.wal").unwrap(),
        b"durable_prefix_v1"
    );

    vfs.simulate_power_loss(42);
    assert!(!vfs.has_unsynced_changes());
    assert_eq!(
        vfs.durable_bytes("WAL-0000000000000001.wal").unwrap(),
        b"durable_prefix_v1"
    );

    // Reopen, update, sync_all(), and verify survival across crash.
    let f2 = vfs.open_file("WAL-0000000000000001.wal").unwrap();
    f2.set_len(8).unwrap();
    f2.write_all_at(8, b"_v2_synced").unwrap();
    f2.sync_all().unwrap();
    drop(f2);

    vfs.simulate_power_loss(43);
    let ro = vfs.open_read_only("WAL-0000000000000001.wal").unwrap();
    assert_eq!(ro.len(), 18);
    let mut got = vec![0u8; 18];
    ro.read_exact_at(0, &mut got).unwrap();
    assert_eq!(&got, b"durable__v2_synced");
}

#[test]
fn sim_vfs_unsynced_dir_ops_reverted_until_sync_dir() {
    let vfs = SimVfs::with_config(
        0x2222_3333,
        FaultConfig::default().with_crash_policy(CrashPolicy::DropAllUnsynced),
    );

    // 1. create_file + sync_data WITHOUT sync_dir -> file vanishes on crash!
    let f = vfs.create_file("ORPHAN.sty").unwrap();
    f.write_all_at(0, b"synced_data_unsynced_dir").unwrap();
    f.sync_data().unwrap();
    assert_eq!(vfs.all_file_names(), vec!["ORPHAN.sty"]);
    assert!(vfs.durable_file_names().is_empty());

    vfs.simulate_power_loss(1);
    assert!(vfs.all_file_names().is_empty());
    assert!(vfs.durable_file_names().is_empty());
    assert_eq!(vfs.open_file("ORPHAN.sty").err(), Some(IoError::NotFound));

    // 2. create_file + sync_data + sync_dir -> file survives crash.
    let fa = vfs.create_file("A.mnf").unwrap();
    fa.write_all_at(0, b"payload_a").unwrap();
    fa.sync_data().unwrap();
    vfs.sync_dir().unwrap();
    drop(fa);

    // 3. rename without sync_dir -> reverted on crash.
    vfs.rename("A.mnf", "B.mnf").unwrap();
    assert_eq!(vfs.all_file_names(), vec!["B.mnf"]);
    assert_eq!(vfs.durable_file_names(), vec!["A.mnf"]);
    vfs.simulate_power_loss(2);
    assert_eq!(vfs.all_file_names(), vec!["A.mnf"]);
    assert_eq!(vfs.durable_bytes("A.mnf").unwrap(), b"payload_a");

    // 4. rename WITH sync_dir -> survives crash.
    vfs.rename("A.mnf", "B.mnf").unwrap();
    vfs.sync_dir().unwrap();
    vfs.simulate_power_loss(3);
    assert_eq!(vfs.all_file_names(), vec!["B.mnf"]);
    assert_eq!(vfs.durable_bytes("B.mnf").unwrap(), b"payload_a");

    // 5. remove_file WITHOUT sync_dir -> resurrected on crash!
    vfs.remove_file("B.mnf").unwrap();
    assert!(vfs.all_file_names().is_empty());
    assert_eq!(vfs.durable_file_names(), vec!["B.mnf"]);
    vfs.simulate_power_loss(4);
    assert_eq!(vfs.all_file_names(), vec!["B.mnf"]);
    assert_eq!(vfs.durable_bytes("B.mnf").unwrap(), b"payload_a");

    // 6. remove_file + create_file same name WITHOUT sync_dir -> old inode restored on crash.
    vfs.remove_file("B.mnf").unwrap();
    let fb_new = vfs.create_file("B.mnf").unwrap();
    fb_new.write_all_at(0, b"brand_new_inode").unwrap();
    fb_new.sync_data().unwrap();
    drop(fb_new);
    vfs.simulate_power_loss(5);
    assert_eq!(vfs.durable_bytes("B.mnf").unwrap(), b"payload_a");

    // 7. remove_file WITH sync_dir -> stays deleted across crash.
    vfs.remove_file("B.mnf").unwrap();
    vfs.sync_dir().unwrap();
    vfs.simulate_power_loss(6);
    assert!(vfs.all_file_names().is_empty());
    assert!(vfs.durable_file_names().is_empty());
}

#[test]
fn sim_vfs_torn_sector_writes_and_reordering_deterministic() {
    for sector_size in [SectorSize::Bytes512, SectorSize::Bytes4096] {
        assert_eq!(sector_size.as_usize() as u64, sector_size.bytes());
        let base = SimVfs::with_config(
            0x3333_4444,
            FaultConfig::default()
                .with_sector_size(sector_size)
                .with_crash_policy(CrashPolicy::TearAllUnsynced),
        );
        let f = base.create_file("CURRENT").unwrap();
        let initial = vec![0xAAu8; 8192];
        f.write_all_at(0, &initial).unwrap();
        f.sync_data().unwrap();
        base.sync_dir().unwrap();

        // Write a full 8192-byte replacement WITHOUT sync_data().
        let replacement = vec![0x55u8; 8192];
        f.write_all_at(0, &replacement).unwrap();
        drop(f);

        // Fork the exact pre-crash dirty state and crash both clones with the same seed.
        let c1 = base.clone_full_state(99);
        let c2 = base.clone_full_state(99);
        c1.simulate_power_loss_with_policy(0xBEEF_0001, CrashPolicy::TearAllUnsynced);
        c2.simulate_power_loss_with_policy(0xBEEF_0001, CrashPolicy::TearAllUnsynced);

        let b1 = c1.durable_bytes("CURRENT").unwrap();
        let b2 = c2.durable_bytes("CURRENT").unwrap();
        assert_eq!(b1, b2, "same crash seed must produce identical torn image");
        assert_eq!(b1.len(), 8192);
        // Must be strictly partial: some new 0x55 bytes prefix followed by old 0xAA bytes.
        let new_bytes = b1.iter().filter(|&&b| b == 0x55).count();
        let old_bytes = b1.iter().filter(|&&b| b == 0xAA).count();
        assert!(
            new_bytes > 0 && old_bytes > 0 && new_bytes + old_bytes == 8192,
            "expected torn prefix (new={new_bytes}, old={old_bytes}, sector={sector_size:?})"
        );
        assert!(b1[..new_bytes].iter().all(|&b| b == 0x55));
        assert!(b1[new_bytes..].iter().all(|&b| b == 0xAA));

        // Verify ReorderSubset produces deterministic out-of-order sector persistence.
        let r1 = base.clone_full_state(7);
        let r2 = base.clone_full_state(7);
        r1.simulate_power_loss_with_policy(0xCAFE_1234, CrashPolicy::ReorderSubset);
        r2.simulate_power_loss_with_policy(0xCAFE_1234, CrashPolicy::ReorderSubset);
        assert_eq!(
            r1.durable_bytes("CURRENT").unwrap(),
            r2.durable_bytes("CURRENT").unwrap()
        );

        // Verify PersistAllUnsynced persists all pending sectors.
        let p = base.clone_full_state(8);
        p.simulate_power_loss_with_policy(0xCAFE_5678, CrashPolicy::PersistAllUnsynced);
        assert_eq!(p.durable_bytes("CURRENT").unwrap(), replacement);
    }

    // Verify Randomized policy explores multiple distinct outcomes across seeds.
    let base = SimVfs::new(0x4444_5555);
    let f = base.create_file("WAL-0000000000000002.wal").unwrap();
    f.write_all_at(0, &[0x11u8; 4096]).unwrap();
    f.sync_data().unwrap();
    base.sync_dir().unwrap();
    f.write_all_at(0, &[0x22u8; 4096]).unwrap();
    drop(f);

    let mut saw_drop = false;
    let mut saw_partial = false;
    let mut saw_full = false;
    for seed in 1..=64u64 {
        let c = base.clone_full_state(seed);
        c.simulate_power_loss_with_policy(seed, CrashPolicy::Randomized);
        let got = c.durable_bytes("WAL-0000000000000002.wal").unwrap();
        if got == [0x11u8; 4096] {
            saw_drop = true;
        } else if got == [0x22u8; 4096] {
            saw_full = true;
        } else {
            saw_partial = true;
        }
    }
    assert!(saw_drop && saw_partial && saw_full);
}

#[test]
fn sim_vfs_detached_handles_and_exclusive_locks_across_crash() {
    let vfs = SimStoreVfs::new(0x5555_6666);

    let f = vfs.create_file("DATA.bin").unwrap();
    f.write_all_at(0, b"0123456789abcdef").unwrap();
    f.sync_data().unwrap();
    vfs.sync_dir().unwrap();
    let ro = vfs.open_read_only("DATA.bin").unwrap();

    // Acquire exclusive lock, write 64-byte LOCK frame, verify contention.
    let lock1 = vfs.try_lock_exclusive("LOCK").unwrap();
    let frame = [0xA5u8; 64];
    lock1.write_all_at(0, &frame).unwrap();
    lock1.sync_data().unwrap();
    vfs.sync_dir().unwrap();
    assert_eq!(lock1.file_len(), Ok(64));
    assert_eq!(lock1.len(), 64);
    let mut read_back = [0u8; 64];
    lock1.read_exact_at(0, &mut read_back).unwrap();
    assert_eq!(read_back, frame);
    assert_eq!(
        vfs.try_lock_exclusive("LOCK").err(),
        Some(IoError::WouldBlock)
    );

    // Normal drop releases lock cleanly.
    drop(lock1);
    let lock_pre_crash = vfs.try_lock_exclusive("LOCK").unwrap();
    assert_eq!(lock_pre_crash.file_len(), Ok(64));

    // Crash detaches ALL open handles (SimFile, SimReadOnlyFile, SimLock) and releases locks.
    let prev_epoch = vfs.epoch();
    vfs.simulate_power_loss(0xABCD);
    assert_eq!(vfs.epoch(), prev_epoch + 1);
    assert_eq!(vfs.crash_count(), 1);

    let mut scratch = [0u8; 8];
    assert_eq!(f.read_at(0, &mut scratch), Err(IoError::Detached));
    assert_eq!(f.read_exact_at(0, &mut scratch), Err(IoError::Detached));
    assert_eq!(f.read_exact_at(0, &mut []), Err(IoError::Detached));
    assert_eq!(f.write_at(0, b"x"), Err(IoError::Detached));
    assert_eq!(f.write_all_at(0, b"x"), Err(IoError::Detached));
    assert_eq!(f.write_all_at(0, b""), Err(IoError::Detached));
    assert_eq!(f.file_len(), Err(IoError::Detached));
    assert_eq!(f.set_len(0), Err(IoError::Detached));
    assert_eq!(f.sync_data(), Err(IoError::Detached));
    assert_eq!(f.sync_all(), Err(IoError::Detached));

    assert_eq!(ro.read_at(0, &mut scratch), Err(IoError::Detached));
    assert_eq!(ro.read_exact_at(0, &mut scratch), Err(IoError::Detached));
    assert_eq!(ro.read_exact_at(0, &mut []), Err(IoError::Detached));

    assert_eq!(lock_pre_crash.write_all_at(0, b"z"), Err(IoError::Detached));
    assert_eq!(lock_pre_crash.sync_data(), Err(IoError::Detached));
    assert_eq!(lock_pre_crash.file_len(), Err(IoError::Detached));

    // Post-crash lock acquisition succeeds immediately.
    let lock_post_crash = vfs.try_lock_exclusive("LOCK").unwrap();
    // Dropping the detached pre-crash lock MUST NOT release `lock_post_crash`.
    drop(lock_pre_crash);
    drop(f);
    drop(ro);
    assert_eq!(
        vfs.try_lock_exclusive("LOCK").err(),
        Some(IoError::WouldBlock)
    );
    drop(lock_post_crash);
    // Now lock is free again.
    let _lock_again = vfs.try_lock_exclusive("LOCK").unwrap();
}

#[test]
fn sim_vfs_enospc_byte_quota_preserves_durable_state() {
    let cfg = FaultConfig::default()
        .with_fault_schedule(FaultSchedule::new().with_byte_quota(4096))
        .with_crash_policy(CrashPolicy::DropAllUnsynced);
    let vfs = SimVfs::with_config(0x6666_7777, cfg);

    let f = vfs.create_file("VLOG-0000000000000001.vlg").unwrap();
    let durable_payload = vec![0x3Cu8; 2048];
    f.write_all_at(0, &durable_payload).unwrap();
    f.sync_data().unwrap();
    vfs.sync_dir().unwrap();
    assert_eq!(vfs.total_volatile_bytes(), 2048);
    assert_eq!(vfs.total_durable_bytes(), 2048);

    // Extending past 4096 bytes must fail cleanly with StorageFull without mutating state.
    let big = vec![0xEEu8; 3000];
    assert_eq!(f.write_all_at(2048, &big), Err(IoError::StorageFull));
    assert_eq!(f.file_len(), Ok(2048));
    assert_eq!(
        vfs.durable_bytes("VLOG-0000000000000001.vlg").unwrap(),
        durable_payload
    );
    assert_eq!(
        vfs.volatile_bytes("VLOG-0000000000000001.vlg").unwrap(),
        durable_payload
    );

    // set_len past quota also fails cleanly.
    assert_eq!(f.set_len(5000), Err(IoError::StorageFull));
    assert_eq!(f.file_len(), Ok(2048));

    // Filling right up to quota succeeds, and in-place overwrite at quota succeeds.
    f.write_all_at(2048, &[0x7Au8; 2048]).unwrap();
    assert_eq!(vfs.total_volatile_bytes(), 4096);
    f.write_all_at(0, &[0x11u8; 16]).unwrap();
    assert_eq!(f.write_at(4096, b"!"), Err(IoError::StorageFull));

    // Crash drops un-fsynced extension; durable 2048 B survives intact.
    vfs.simulate_power_loss(999);
    assert_eq!(vfs.total_durable_bytes(), 2048);
    assert_eq!(
        vfs.durable_bytes("VLOG-0000000000000001.vlg").unwrap(),
        durable_payload
    );

    // Removing file + sync_dir frees quota.
    vfs.remove_file("VLOG-0000000000000001.vlg").unwrap();
    vfs.sync_dir().unwrap();
    assert_eq!(vfs.total_volatile_bytes(), 0);
    let f2 = vfs.create_file("VLOG-0000000000000002.vlg").unwrap();
    f2.write_all_at(0, &[0x99u8; 4096]).unwrap();
    assert_eq!(f2.file_len(), Ok(4096));
}

#[test]
fn sim_vfs_crash_triggers_on_write_sync_op_and_probabilistic() {
    // 1. OnWriteOp(k)
    let vfs = SimVfs::with_config(
        101,
        FaultConfig::default()
            .with_crash_trigger(CrashTrigger::OnWriteOp(2))
            .with_crash_policy(CrashPolicy::DropAllUnsynced),
    );
    let f = vfs.create_file("W.wal").unwrap();
    f.write_all_at(0, b"first_write").unwrap();
    f.sync_data().unwrap();
    vfs.sync_dir().unwrap();
    assert_eq!(vfs.write_op_count(), 1);
    assert_eq!(f.write_all_at(11, b"second_write"), Err(IoError::Detached));
    assert_eq!(vfs.crash_count(), 1);
    assert!(vfs.last_crash_op().is_some());
    // Trigger disarmed after firing: recovery opens and reads cleanly.
    let ro = vfs.open_read_only("W.wal").unwrap();
    assert_eq!(ro.len(), 11);

    // 2. OnSyncOp(k)
    let vfs2 = SimVfs::with_config(
        202,
        FaultConfig::default()
            .with_crash_trigger(CrashTrigger::OnSyncOp(2))
            .with_crash_policy(CrashPolicy::DropAllUnsynced),
    );
    let f2 = vfs2.create_file("S.wal").unwrap();
    f2.write_all_at(0, b"abc").unwrap();
    f2.sync_data().unwrap(); // sync #1
    assert_eq!(vfs2.sync_dir(), Err(IoError::Detached)); // sync #2 triggers crash before dir sync!
    assert!(vfs2.durable_file_names().is_empty());

    // 3. OnDirOp(k)
    let vfs3 = SimVfs::with_config(
        303,
        FaultConfig::default()
            .with_crash_trigger(CrashTrigger::OnDirOp(2))
            .with_crash_policy(CrashPolicy::DropAllUnsynced),
    );
    let _f3 = vfs3.create_file("D1").unwrap(); // dir op #1
    vfs3.sync_dir().unwrap();
    assert_eq!(vfs3.rename("D1", "D2"), Err(IoError::Detached)); // dir op #2 crashes!
    assert_eq!(vfs3.durable_file_names(), vec!["D1"]);

    // 4. OnOp(k)
    let vfs4 = SimVfs::with_config(
        404,
        FaultConfig::default()
            .with_crash_trigger(CrashTrigger::OnOp(3))
            .with_crash_policy(CrashPolicy::DropAllUnsynced),
    );
    let f4 = vfs4.create_file("O1").unwrap(); // op #1
    f4.write_all_at(0, b"hi").unwrap(); // op #2
    assert_eq!(f4.sync_data(), Err(IoError::Detached)); // op #3 crashes!

    // 5. Probabilistic crash trigger
    let vfs5 = SimVfs::with_config(
        505,
        FaultConfig::default()
            .with_crash_trigger(CrashTrigger::Probabilistic { ppm: 250_000 })
            .with_crash_policy(CrashPolicy::Randomized),
    );
    let mut crashes_seen = 0u32;
    for i in 0..40u32 {
        let name = format!("P-{i:02}.dat");
        if let Ok(fh) = vfs5.create_file(&name) {
            if fh.write_all_at(0, b"payload_bytes_for_prob").is_err() {
                crashes_seen += 1;
                continue;
            }
            if fh.sync_data().is_err() {
                crashes_seen += 1;
                continue;
            }
            if vfs5.sync_dir().is_err() {
                crashes_seen += 1;
            }
        } else {
            crashes_seen += 1;
        }
    }
    assert!(crashes_seen > 0 && vfs5.crash_count() > 0);
}

#[test]
fn sim_vfs_transient_faults_fsyncgate_short_io_misdirected_and_bitrot() {
    // 1. fsyncgate: sync_data fails with Other AND evicts dirty writes from volatile cache.
    let vfs = SimVfs::new(0x7777_8888);
    let f = vfs.create_file("WAL-0000000000000001.wal").unwrap();
    f.write_all_at(0, b"committed_v1").unwrap();
    f.sync_data().unwrap();
    vfs.sync_dir().unwrap();

    vfs.push_fault_rule(
        FaultRule::next_matching(OpKind::SyncData, 1, InjectedFault::FsyncGate)
            .with_file_prefix("WAL-"),
    );
    f.write_all_at(12, b"_lost_in_fsyncgate").unwrap();
    assert_eq!(f.sync_data(), Err(IoError::Other));
    // Naive retry returns Ok(()), yet the dirty bytes were evicted (faithful fsyncgate model!).
    assert_eq!(f.sync_data(), Ok(()));
    assert_eq!(
        vfs.durable_bytes("WAL-0000000000000001.wal").unwrap(),
        b"committed_v1"
    );

    // 2. Transient WouldBlock bounded by max_consecutive_would_block.
    vfs.set_fault_config(
        FaultConfig::default().with_fault_schedule(
            FaultSchedule::new()
                .with_max_consecutive_would_block(2)
                .with_rule(FaultRule::next_matching(
                    OpKind::Write,
                    5,
                    InjectedFault::Error(IoError::WouldBlock),
                )),
        ),
    );
    assert_eq!(f.write_at(12, b"ok"), Err(IoError::WouldBlock));
    assert_eq!(f.write_at(12, b"ok"), Err(IoError::WouldBlock));
    // 3rd consecutive attempt breaks out of the cap and succeeds!
    assert_eq!(f.write_at(12, b"ok"), Ok(2));
    vfs.clear_faults();

    // 3. TornPrefixError writes a strict partial prefix and returns configured IoError.
    vfs.push_fault_rule(FaultRule::next_matching(
        OpKind::Write,
        1,
        InjectedFault::TornPrefixError {
            error: IoError::Other,
        },
    ));
    let before_len = f.file_len().unwrap();
    assert_eq!(
        f.write_at(before_len, b"0123456789ABCDEF"),
        Err(IoError::Other)
    );
    let after_len = f.file_len().unwrap();
    assert!(
        after_len > before_len && after_len < before_len + 16,
        "expected strict torn prefix: before={before_len}, after={after_len}"
    );

    // 4. ShortIo on both writes and reads: write_all_at & read_exact_at loop cleanly.
    vfs.set_fault_config(
        FaultConfig::default()
            .with_fault_schedule(
                FaultSchedule::new()
                    .with_rule(FaultRule::probabilistic(
                        OpKind::Write,
                        1_000_000,
                        InjectedFault::ShortIo { max_bytes: 7 },
                    ))
                    .with_rule(FaultRule::probabilistic(
                        OpKind::Read,
                        1_000_000,
                        InjectedFault::ShortIo { max_bytes: 5 },
                    )),
            )
            .with_tracing(true),
    );
    let short_f = vfs.create_file("SHORT.bin").unwrap();
    let payload: Vec<u8> = (0..64u8).collect();
    assert!(short_f.write_at(0, &payload).unwrap() <= 7);
    short_f.write_all_at(0, &payload).unwrap();
    let mut buf = vec![0u8; 64];
    assert!(short_f.read_at(0, &mut buf).unwrap() <= 5);
    short_f.read_exact_at(0, &mut buf).unwrap();
    assert_eq!(buf, payload);
    assert!(
        vfs.op_trace()
            .iter()
            .any(|r| matches!(r.outcome, OpOutcome::Short(_)))
    );
    vfs.clear_faults();

    // 5. MisdirectedOffset: reading CURRENT slot 0 (0..4096) shifted +8 sectors (+4096) yields slot 1!
    let cur = vfs.create_file("CURRENT").unwrap();
    cur.write_all_at(0, &[0x11u8; 4096]).unwrap();
    cur.write_all_at(4096, &[0x22u8; 4096]).unwrap();
    cur.sync_data().unwrap();
    vfs.sync_dir().unwrap();

    vfs.push_fault_rule(
        FaultRule::next_matching(
            OpKind::Read,
            1,
            InjectedFault::MisdirectedOffset { delta_sectors: 8 },
        )
        .with_file_prefix("CURRENT"),
    );
    let mut misread = [0u8; 64];
    cur.read_exact_at(0, &mut misread).unwrap();
    assert_eq!(misread, [0x22u8; 64]);

    // 6. Deterministic bit-rot: corrupt_file_bit & corrupt_random_bits.
    vfs.corrupt_file_bit("CURRENT", 10, 0x04).unwrap();
    let mut check = [0u8; 16];
    cur.read_exact_at(0, &mut check).unwrap();
    assert_eq!(check[10], 0x11 ^ 0x04);
    assert_eq!(vfs.durable_bytes("CURRENT").unwrap()[10], 0x11 ^ 0x04);

    let flips = vfs.corrupt_random_bits("CURRENT", 0x9999, 4).unwrap();
    assert_eq!(flips.len(), 4);
    // Out-of-bounds corruption returns UnexpectedEof.
    assert_eq!(
        vfs.corrupt_file_bit("CURRENT", 99_999, 0x01),
        Err(IoError::UnexpectedEof)
    );
    assert_eq!(
        vfs.corrupt_file_bit("NO_SUCH_FILE", 0, 0x01),
        Err(IoError::NotFound)
    );
}

#[test]
fn sim_vfs_segment_validation_and_inspection_snapshots() {
    let vfs = SimVfs::new(0x8888_9999);

    for bad in [
        "",
        ".",
        "..",
        "../escape",
        "a/b",
        "a\\b",
        "/abs",
        "nul\0byte",
        "C:drive",
    ] {
        assert_eq!(vfs.create_file(bad).err(), Some(IoError::InvalidInput));
        assert_eq!(vfs.open_file(bad).err(), Some(IoError::InvalidInput));
        assert_eq!(vfs.open_read_only(bad).err(), Some(IoError::InvalidInput));
        assert_eq!(vfs.remove_file(bad), Err(IoError::InvalidInput));
        assert_eq!(vfs.rename(bad, "OK"), Err(IoError::InvalidInput));
        assert_eq!(vfs.rename("OK", bad), Err(IoError::InvalidInput));
        assert_eq!(
            vfs.try_lock_exclusive(bad).err(),
            Some(IoError::InvalidInput)
        );
    }

    let f = vfs.create_file("MANIFEST-0000000000000001.mnf").unwrap();
    f.write_all_at(0, b"durable_manifest").unwrap();
    f.sync_data().unwrap();
    vfs.sync_dir().unwrap();
    assert_eq!(
        vfs.create_file("MANIFEST-0000000000000001.mnf").err(),
        Some(IoError::AlreadyExists)
    );

    // Dirty un-synced write + un-synced extra file.
    f.write_all_at(16, b"_dirty_tail").unwrap();
    let tmp = vfs.create_file("TEMP.tmp").unwrap();
    tmp.write_all_at(0, b"ephemeral").unwrap();

    // Snapshot captures ONLY durable state and is completely isolated from subsequent mutations.
    let snap = vfs.clone_durable_snapshot();
    assert_eq!(
        snap.durable_file_names(),
        vec!["MANIFEST-0000000000000001.mnf"]
    );
    assert_eq!(snap.all_file_names(), vec!["MANIFEST-0000000000000001.mnf"]);
    assert_eq!(
        snap.durable_bytes("MANIFEST-0000000000000001.mnf").unwrap(),
        b"durable_manifest"
    );
    assert!(!snap.has_unsynced_changes());

    // Mutate original further and verify snapshot is unaffected.
    f.sync_data().unwrap();
    vfs.sync_dir().unwrap();
    assert_eq!(
        snap.durable_bytes("MANIFEST-0000000000000001.mnf").unwrap(),
        b"durable_manifest"
    );
    assert!(vfs.io_op_count() >= 6);
    assert!(vfs.dir_op_count() >= 2);
    assert_eq!(vfs.read_op_count(), 0);
}

fn run_seeded_dst_workload(seed: u64) -> SimVfs {
    let mut workload_rng = SimRng::new(seed ^ 0xF00D_FACE);
    let cfg = FaultConfig::default()
        .with_sector_size(SectorSize::Bytes512)
        .with_crash_trigger(CrashTrigger::Probabilistic { ppm: 80_000 })
        .with_crash_policy(CrashPolicy::Randomized)
        .with_fault_schedule(
            FaultSchedule::new()
                .with_byte_quota(64 * 1024)
                .with_rule(FaultRule::probabilistic(
                    OpKind::Write,
                    150_000,
                    InjectedFault::ShortIo { max_bytes: 113 },
                ))
                .with_rule(FaultRule::probabilistic(
                    OpKind::Write,
                    40_000,
                    InjectedFault::Error(IoError::WouldBlock),
                ))
                .with_rule(FaultRule::probabilistic(
                    OpKind::Read,
                    100_000,
                    InjectedFault::ShortIo { max_bytes: 79 },
                )),
        )
        .with_tracing(true);

    let vfs = SimVfs::with_config(seed, cfg);
    let names = ["CURRENT", "MANIFEST-01.mnf", "WAL-01.wal", "VLOG-01.vlg"];

    for step in 0..80u64 {
        let name = names[workload_rng.gen_range_usize(names.len())];
        match workload_rng.gen_range(6) {
            0 => {
                if let Ok(f) = vfs.create_file(name) {
                    let len = 32 + workload_rng.gen_range_usize(1500);
                    let mut buf = vec![0u8; len];
                    workload_rng.fill_bytes(&mut buf);
                    let _ = f.write_all_at(0, &buf);
                    if step.is_multiple_of(2) {
                        let _ = f.sync_data();
                    }
                }
            }
            1 => {
                if let Ok(f) = vfs.open_file(name) {
                    let off = workload_rng.gen_range(1024);
                    let len = 16 + workload_rng.gen_range_usize(1024);
                    let mut buf = vec![0u8; len];
                    workload_rng.fill_bytes(&mut buf);
                    let _ = f.write_all_at(off, &buf);
                    if workload_rng.chance_ppm(500_000) {
                        let _ = f.sync_data();
                    }
                }
            }
            2 => {
                let _ = vfs.sync_dir();
            }
            3 => {
                if let Ok(ro) = vfs.open_read_only(name) {
                    let flen = ro.len() as usize;
                    if flen > 0 {
                        let mut buf = vec![0u8; flen.min(512)];
                        let _ = ro.read_exact_at(0, &mut buf);
                    }
                }
            }
            4 => {
                let _ = vfs.read_dir_names();
            }
            _ => {
                if let Ok(lock) = vfs.try_lock_exclusive("LOCK") {
                    let _ = lock.write_all_at(0, &step.to_le_bytes());
                    let _ = lock.sync_data();
                }
            }
        }
    }
    vfs.simulate_power_loss(seed ^ 0xDEAD_C0DE);
    vfs
}

#[test]
fn sim_vfs_same_seed_deterministic_replay() {
    let seed = 0x5EED_CAFE_1234_5678;
    let run1 = run_seeded_dst_workload(seed);
    let run2 = run_seeded_dst_workload(seed);

    assert_eq!(run1.io_op_count(), run2.io_op_count());
    assert_eq!(run1.write_op_count(), run2.write_op_count());
    assert_eq!(run1.sync_op_count(), run2.sync_op_count());
    assert_eq!(run1.crash_count(), run2.crash_count());
    assert_eq!(run1.epoch(), run2.epoch());
    assert_eq!(run1.op_trace(), run2.op_trace());
    assert_eq!(run1.durable_file_names(), run2.durable_file_names());
    for name in run1.durable_file_names() {
        assert_eq!(
            run1.durable_bytes(&name),
            run2.durable_bytes(&name),
            "durable mismatch on file {name}"
        );
    }

    // Different seed produces a distinct trace.
    let other = run_seeded_dst_workload(seed ^ 1);
    assert_ne!(run1.op_trace(), other.op_trace());
}

#[test]
fn sim_vfs_sim_clock_and_sim_rng_contracts() {
    let mut r1 = SimRng::new(0x1234_5678_9ABC_DEF0);
    let mut r2 = SimRng::new(0x1234_5678_9ABC_DEF0);
    assert_eq!(r1.seed(), 0x1234_5678_9ABC_DEF0);

    let mut b1 = [0u8; 73];
    let mut b2 = [0u8; 73];
    Rng::fill_bytes(&mut r1, &mut b1);
    Rng::fill_bytes(&mut r2, &mut b2);
    assert_eq!(b1, b2);
    assert_ne!(b1, [0u8; 73]);

    let mut child1 = r1.fork();
    let mut child2 = r2.fork();
    assert_eq!(child1.next_u64(), child2.next_u64());
    assert!(!child1.chance_ppm(0));
    assert!(child1.chance_ppm(1_000_000));

    let clk0 = SimClock::new(42);
    assert_eq!(clk0.now_ns(), 42);
    assert_eq!(clk0.wall_ns(), 42);

    let clk = SimClock::with_wall(1_000, 1_700_000_000_000_000_000);
    assert_eq!(clk.now_ns(), 1_000);
    assert_eq!(clk.wall_ns(), 1_700_000_000_000_000_000);
    assert_eq!(clk.advance(500), 1_500);
    assert_eq!(clk.wall_ns(), 1_700_000_000_000_000_500);

    // Inject clock skew: backward jump, zero, and +2^32 jump.
    clk.set_now_ns(0);
    assert_eq!(clk.now_ns(), 0);
    clk.set_now_ns(1u64 << 32);
    assert_eq!(clk.now_ns(), 1u64 << 32);
    clk.set_wall_ns(10_000);
    assert_eq!(clk.skew_wall_ns(-2_500), 7_500);
    assert_eq!(clk.skew_wall_ns(1_000), 8_500);
    let stepped = clk.step_with_rng(&mut child1, 10_000);
    assert!(stepped >= (1u64 << 32));
}

#[cfg(feature = "fmt-sty")]
#[test]
fn sim_vfs_sty_writer_and_reader_roundtrip_across_crash_and_bitrot() {
    use std::sync::Arc;
    use stury::formats::sty::{StyError, StyReadOptions, StyReader, StyWriteOptions, StyWriter};
    use stury::host::{InlineExecutor, NeverCancel, WriteAtByteWrite};
    use stury::model::columnar::{
        BufferBacking, BufferBackingList, ColumnData, ColumnVector, LogicalType, ScalarValue,
        StringView, ValidityBitmap, VectorBatch,
    };
    use stury::model::write::FormatBatchWriter;

    let n = 32usize;
    let ids: Vec<i64> = (0..n).map(|i| 1000 + i as i64).collect();
    let scores: Vec<f64> = (0..n).map(|i| (i as f64) * 1.25 - 4.0).collect();

    let mut raw_strs = Vec::new();
    let mut views = Vec::with_capacity(n);
    let mut bm = ValidityBitmap::all_valid(n);
    for i in 0..n {
        if i.is_multiple_of(7) {
            bm.set_null(i);
            views.push(StringView::EMPTY);
        } else {
            let s = format!("dbsty_row_value_number_{i:04}");
            let off = raw_strs.len() as u32;
            raw_strs.extend_from_slice(s.as_bytes());
            views.push(StringView::new_outline(s.as_bytes(), 0, off));
        }
    }
    let mut buffers = BufferBackingList::Empty;
    let _ = buffers.push(BufferBacking::from_vec(raw_strs));

    let cols = vec![
        ColumnVector::new(LogicalType::Int64, ColumnData::FlatI64(ids.clone())),
        ColumnVector::with_validity(
            LogicalType::Utf8,
            ColumnData::StringView { views, buffers },
            Some(bm),
        ),
        ColumnVector::new(LogicalType::Float64, ColumnData::FlatF64(scores.clone())),
    ];
    let schema = vec![LogicalType::Int64, LogicalType::Utf8, LogicalType::Float64];
    let names = ["id", "label", "score"];
    let batch = VectorBatch {
        columns: cols,
        sel: None,
        raw_len: n,
        batch_seq: 0,
        batch_sub_seq: 0,
        outlier_mask: None,
        outlier_rows: None,
    };

    // Enable short writes during StyWriter emission to stress WriteAtByteWrite looping!
    let vfs = SimVfs::with_config(
        0x5771_2026,
        FaultConfig::default()
            .with_crash_policy(CrashPolicy::Randomized)
            .with_fault_schedule(FaultSchedule::new().with_rule(FaultRule::probabilistic(
                OpKind::Write,
                500_000,
                InjectedFault::ShortIo { max_bytes: 97 },
            ))),
    );

    let seg_name = "SEG-0000000000000001.sty";
    let file = vfs.create_file(seg_name).unwrap();
    let mut cursor = WriteAtByteWrite::new(file.as_ref());
    let mut writer = StyWriter::new(
        StyWriteOptions::default()
            .with_sorted_by_pk(true)
            .with_immutable_dbsty_segment(true),
    );
    writer.begin(&names, &schema, &mut cursor).unwrap();
    writer.write_batch(&batch, &mut cursor).unwrap();
    let report = writer.finish(&mut cursor).unwrap();
    assert_eq!(cursor.position(), report.bytes_written);

    // Durability barrier: file.sync_data() + vfs.sync_dir() (Law 2).
    file.sync_data().unwrap();
    vfs.sync_dir().unwrap();

    // Simulate power loss; pre-crash handle must detach while synced .sty survives!
    vfs.clear_faults();
    vfs.simulate_power_loss(0xC0DE_FEED);
    assert_eq!(file.file_len(), Err(IoError::Detached));
    drop(file);

    // Reopen read-only and verify StyReader::open + validate + stripe & point fetch_rows.
    let ro = vfs.open_read_only(seg_name).unwrap();
    assert_eq!(ro.len(), report.bytes_written);
    let reader = StyReader::open(Arc::from(ro), &StyReadOptions::default()).unwrap();
    reader.validate(&InlineExecutor, &NeverCancel).unwrap();
    assert_eq!(reader.meta().row_count(), n as u64);
    assert_eq!(reader.meta().column_names(), names);

    let stripe = reader
        .read_stripe(0, None, &StyReadOptions::default(), &NeverCancel)
        .unwrap();
    assert_eq!(stripe.raw_len, n);
    for r in 0..n {
        assert_eq!(
            stripe.columns[0].slice_row_typed_scalar(r),
            ScalarValue::Int64(ids[r])
        );
        assert_eq!(
            stripe.columns[2].slice_row_typed_scalar(r),
            ScalarValue::Float64(scores[r])
        );
        if r.is_multiple_of(7) {
            assert!(stripe.columns[1].is_null(r));
        } else {
            assert_eq!(
                stripe.columns[1].slice_row_typed_scalar(r),
                ScalarValue::Utf8(format!("dbsty_row_value_number_{r:04}"))
            );
        }
    }

    let picked = reader
        .fetch_rows(&[0, 5, 19], None, &StyReadOptions::default(), &NeverCancel)
        .unwrap();
    assert_eq!(picked.raw_len, 3);
    assert_eq!(
        picked.columns[0].slice_row_typed_scalar(1),
        ScalarValue::Int64(ids[5])
    );
    assert_eq!(
        picked.columns[0].slice_row_typed_scalar(2),
        ScalarValue::Int64(ids[19])
    );

    // Bit-rot in header must surface as ChecksumMismatch on reopen.
    let corrupt_vfs = vfs.clone_durable_snapshot();
    corrupt_vfs.corrupt_file_bit(seg_name, 12, 0x80).unwrap();
    let corrupt_ro = corrupt_vfs.open_read_only(seg_name).unwrap();
    assert!(matches!(
        StyReader::open(Arc::from(corrupt_ro), &StyReadOptions::default()),
        Err(StyError::ChecksumMismatch(_))
    ));

    // Un-fsynced .sty segment subjected to torn-sector crash is rejected cleanly (zero panics).
    let torn_name = "SEG-0000000000000002.sty";
    let torn_file = vfs.create_file(torn_name).unwrap();
    vfs.sync_dir().unwrap(); // File entry exists, data un-fsynced!
    let mut torn_cursor = WriteAtByteWrite::new(torn_file.as_ref());
    let mut torn_writer = StyWriter::new(StyWriteOptions::default());
    torn_writer
        .begin(&names, &schema, &mut torn_cursor)
        .unwrap();
    torn_writer.write_batch(&batch, &mut torn_cursor).unwrap();
    torn_writer.finish(&mut torn_cursor).unwrap();
    drop(torn_file);

    vfs.simulate_power_loss_with_policy(0x70A5_7001, CrashPolicy::TearAllUnsynced);
    let torn_ro = vfs.open_read_only(torn_name).unwrap();
    assert!(matches!(
        StyReader::open(Arc::from(torn_ro), &StyReadOptions::default()),
        Err(StyError::CorruptFormat(_) | StyError::ChecksumMismatch(_))
    ));
}

#[test]
fn sim_vfs_crash_schedule_and_global_op_fault_rule() {
    let sched = CrashSchedule::new(CrashTrigger::Never, CrashPolicy::DropAllUnsynced);
    let cfg = FaultConfig {
        sector_size: SectorSize::Bytes512,
        crash: sched,
        faults: FaultSchedule::new()
            .with_rule(FaultRule::on_global_op(
                2,
                InjectedFault::Error(IoError::Other),
            ))
            .with_rule(FaultRule::on_kind_op(
                OpKind::Write,
                2,
                InjectedFault::Error(IoError::StorageFull),
            )),
        trace_enabled: true,
    };
    let vfs = SimVfs::with_config(0xAAAA_BBBB, cfg);
    let f = vfs.create_file("F.dat").unwrap(); // global op 1
    assert_eq!(f.write_at(0, b"first"), Err(IoError::Other)); // global op 2, write op 1
    assert_eq!(f.write_at(0, b"second"), Err(IoError::StorageFull)); // global op 3, write op 2
    assert_eq!(f.write_at(0, b"third"), Ok(5)); // global op 4, write op 3

    // Verify dynamic setters also work cleanly.
    vfs.set_crash_policy(CrashPolicy::DropAllUnsynced);
    vfs.set_crash_trigger(CrashTrigger::Never);
    vfs.set_byte_quota(Some(1024));
    vfs.set_tracing(false);
    assert_eq!(vfs.op_trace().len(), 4);
}

#[cfg(feature = "dbsty")]
#[test]
fn vopr_exhaustive_crash_prefix_sweep() {
    let (writes, syncs, crash_points) = campaigns::run_exhaustive_crash_prefix_sweep();
    assert!(writes >= 20 && syncs >= 10 && crash_points == (writes + syncs) as usize * 3);
}

#[cfg(feature = "dbsty")]
#[test]
fn vopr_randomized_multi_seed_48() {
    let (commits, crashes) = campaigns::run_randomized_vopr_sweep(48);
    assert!(
        commits >= 400,
        "expected >= 400 commits across 48 seeds, got {commits}"
    );
    assert!(
        crashes >= 48,
        "expected >= 48 crashes survived across 48 seeds, got {crashes}"
    );
}

#[cfg(feature = "dbsty")]
#[test]
fn vopr_bit_rot_corruption_sweep() {
    let checked = campaigns::run_bit_rot_corruption_sweep();
    assert!(
        checked >= 20,
        "expected >= 20 bit-rot cases checked, got {checked}"
    );
}

#[cfg(feature = "dbsty")]
#[test]
fn vopr_mvcc_si_fcw_and_space_leak_stress() {
    campaigns::run_mvcc_si_fcw_and_space_leak_campaign();
}

#[cfg(feature = "dbsty")]
#[test]
fn vopr_p0_p1_acid_fault_and_rollover_regressions() {
    campaigns::run_p0_p1_acid_and_fault_regressions();
}

#[cfg(feature = "dbsty")]
#[test]
fn vopr_secidx_unique_concurrency_and_mvcc_gc() {
    campaigns::run_secidx_concurrency_and_unique_campaign();
}

#[cfg(feature = "dbsty")]
#[test]
fn vopr_m42b_audit_p0_p1_p2_regressions() {
    campaigns::run_m42b_audit_p0_p1_p2_regressions();
}

#[cfg(feature = "dbsty")]
#[test]
fn vopr_sidx_search_bm25f_sql_zero_io_and_mvcc() {
    campaigns::run_sidx_search_bm25f_sql_zero_io_and_mvcc_campaign();
}
