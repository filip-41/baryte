//! Deterministic in-memory virtual filesystem (`SimVfs`) and fault-injection engine for
//! VOPR-style Deterministic Simulation Testing (DST) of `.dbsty/` and `.sty` storage layers.
//!
//! Design invariants:
//! - `#![forbid(unsafe_code)]`, zero ambient OS I/O (`std::fs`, `std::time`, `HashMap`/`HashSet`).
//! - All directory and inode maps use `BTreeMap` for deterministic iteration order.
//! - Separates durable on-disk state (`durable_dir` + per-inode `durable` bytes) from volatile
//!   page-cache state (`volatile_dir` + per-inode `volatile` bytes + sector-granularity
//!   `pending_writes`).
//! - Models `sync_data()`/`sync_all()` (file data only) independently from `sync_dir()`
//!   (directory creates/renames/removes).
//! - Models simulated power loss (`simulate_power_loss`) with sector reordering, sub-sector torn
//!   writes, un-synced directory reversion, handle detachment (`IoError::Detached`), and clean
//!   advisory lock release without letting stale dropped handles release post-crash locks.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use stury::host::{Clock, IoError, ReadAt, Rng, StoreFile, StoreLock, StoreVfs, WriteAt};

/// Alias matching the PDF §10 / blueprint naming (`SimStoreVfs`) alongside `SimVfs`.
#[allow(dead_code)]
pub type SimStoreVfs = SimVfs;

// ============================================================================
// Deterministic PRNG (`SimRng`: pure-Rust ChaCha8 seeded via SplitMix64)
// ============================================================================

/// Deterministic ChaCha8 pseudorandom number generator seeded from a `u64`.
#[derive(Debug, Clone)]
pub struct SimRng {
    seed: u64,
    key: [u32; 8],
    nonce: [u32; 3],
    counter: u32,
    buf: [u32; 16],
    idx: usize,
}

impl SimRng {
    /// Creates a new deterministic [`SimRng`] from `seed`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        let mut sm = stury::host::SplitMix64::new(seed ^ 0xA076_1D64_78BD_642F);
        let mut key = [0u32; 8];
        for pair in key.as_chunks_mut::<2>().0 {
            let w = sm.next_word();
            pair[0] = w as u32;
            pair[1] = (w >> 32) as u32;
        }
        let n01 = sm.next_word();
        let n2 = sm.next_word();
        let nonce = [n01 as u32, (n01 >> 32) as u32, n2 as u32];
        Self {
            seed,
            key,
            nonce,
            counter: 0,
            buf: [0u32; 16],
            idx: 16,
        }
    }

    /// Returns the original 64-bit seed used to initialize this generator.
    #[inline]
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    #[inline]
    fn quarter_round(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
        state[a] = state[a].wrapping_add(state[b]);
        state[d] = (state[d] ^ state[a]).rotate_left(16);
        state[c] = state[c].wrapping_add(state[d]);
        state[b] = (state[b] ^ state[c]).rotate_left(12);
        state[a] = state[a].wrapping_add(state[b]);
        state[d] = (state[d] ^ state[a]).rotate_left(8);
        state[c] = state[c].wrapping_add(state[d]);
        state[b] = (state[b] ^ state[c]).rotate_left(7);
    }

    fn refill(&mut self) {
        const CONSTS: [u32; 4] = [0x6170_7865, 0x3320_646E, 0x7962_2D32, 0x6B20_6574];
        let mut init = [0u32; 16];
        init[0..4].copy_from_slice(&CONSTS);
        init[4..12].copy_from_slice(&self.key);
        init[12] = self.counter;
        init[13..16].copy_from_slice(&self.nonce);

        let mut x = init;
        for _ in 0..4 {
            // Column rounds
            Self::quarter_round(&mut x, 0, 4, 8, 12);
            Self::quarter_round(&mut x, 1, 5, 9, 13);
            Self::quarter_round(&mut x, 2, 6, 10, 14);
            Self::quarter_round(&mut x, 3, 7, 11, 15);
            // Diagonal rounds
            Self::quarter_round(&mut x, 0, 5, 10, 15);
            Self::quarter_round(&mut x, 1, 6, 11, 12);
            Self::quarter_round(&mut x, 2, 7, 8, 13);
            Self::quarter_round(&mut x, 3, 4, 9, 14);
        }
        for (dst, (a, b)) in self.buf.iter_mut().zip(x.iter().zip(init.iter())) {
            *dst = a.wrapping_add(*b);
        }
        self.counter = self.counter.wrapping_add(1);
        self.idx = 0;
    }

    /// Returns the next deterministic `u32`.
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.idx >= 16 {
            self.refill();
        }
        let v = self.buf[self.idx];
        self.idx += 1;
        v
    }

    /// Returns the next deterministic `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let lo = u64::from(self.next_u32());
        let hi = u64::from(self.next_u32());
        lo | (hi << 32)
    }

    /// Returns a uniform integer in `0..upper`.
    ///
    /// # Panics
    /// Panics if `upper == 0`.
    #[inline]
    pub fn gen_range(&mut self, upper: u64) -> u64 {
        assert!(upper > 0, "SimRng::gen_range called with upper == 0");
        if upper == 1 {
            return 0;
        }
        let zone = u64::MAX - (u64::MAX % upper);
        loop {
            let v = self.next_u64();
            if v < zone {
                return v % upper;
            }
        }
    }

    /// Returns a uniform `usize` in `0..upper`.
    ///
    /// # Panics
    /// Panics if `upper == 0`.
    #[inline]
    pub fn gen_range_usize(&mut self, upper: usize) -> usize {
        self.gen_range(upper as u64) as usize
    }

    /// Returns `true` with probability `ppm / 1_000_000` (exact integer arithmetic).
    #[inline]
    pub fn chance_ppm(&mut self, ppm: u32) -> bool {
        if ppm == 0 {
            return false;
        }
        if ppm >= 1_000_000 {
            return true;
        }
        self.gen_range(1_000_000) < u64::from(ppm)
    }

    /// Derives an independent deterministic child generator.
    #[must_use]
    pub fn fork(&mut self) -> Self {
        Self::new(self.next_u64())
    }
}

impl Rng for SimRng {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        SimRng::next_u64(self)
    }
}

// ============================================================================
// Deterministic Clock (`SimClock`)
// ============================================================================

/// Deterministic thread-safe [`Clock`] supporting controlled advancement and skew injection.
#[derive(Debug)]
pub struct SimClock {
    mono_ns: AtomicU64,
    wall_ns: AtomicU64,
}

impl SimClock {
    /// Creates a deterministic clock with both monotonic and wall time initialized to `initial_ns`.
    #[must_use]
    pub const fn new(initial_ns: u64) -> Self {
        Self {
            mono_ns: AtomicU64::new(initial_ns),
            wall_ns: AtomicU64::new(initial_ns),
        }
    }

    /// Creates a deterministic clock with independent monotonic and wall-clock origins.
    #[must_use]
    pub const fn with_wall(mono_ns: u64, wall_ns: u64) -> Self {
        Self {
            mono_ns: AtomicU64::new(mono_ns),
            wall_ns: AtomicU64::new(wall_ns),
        }
    }

    /// Advances both monotonic and wall clocks by `delta_ns` (saturating) and returns the new
    /// monotonic timestamp.
    #[allow(deprecated)] // MSRV 1.89: AtomicU64::try_update was added after 1.89
    pub fn advance(&self, delta_ns: u64) -> u64 {
        let next_mono = self
            .mono_ns
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                Some(cur.saturating_add(delta_ns))
            })
            .unwrap_or(0)
            .saturating_add(delta_ns);
        let _ = self
            .wall_ns
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                Some(cur.saturating_add(delta_ns))
            });
        next_mono
    }

    /// Directly sets the monotonic clock (enabling zero, backward, or `+2^32` skew tests).
    pub fn set_now_ns(&self, ns: u64) {
        self.mono_ns.store(ns, Ordering::Release);
    }

    /// Directly sets the wall clock timestamp.
    pub fn set_wall_ns(&self, ns: u64) {
        self.wall_ns.store(ns, Ordering::Release);
    }

    /// Applies a signed skew delta (positive or negative, saturating) to the wall clock.
    #[allow(deprecated)] // MSRV 1.89: AtomicU64::try_update was added after 1.89
    pub fn skew_wall_ns(&self, delta: i64) -> u64 {
        let prev = self
            .wall_ns
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                let next = if delta >= 0 {
                    cur.saturating_add(delta as u64)
                } else {
                    cur.saturating_sub(delta.unsigned_abs())
                };
                Some(next)
            })
            .unwrap_or(0);
        if delta >= 0 {
            prev.saturating_add(delta as u64)
        } else {
            prev.saturating_sub(delta.unsigned_abs())
        }
    }

    /// Advances the clock by a deterministic random step in `0..=max_step_ns`.
    pub fn step_with_rng(&self, rng: &mut SimRng, max_step_ns: u64) -> u64 {
        let step = if max_step_ns == u64::MAX {
            rng.next_u64()
        } else {
            rng.gen_range(max_step_ns + 1)
        };
        self.advance(step)
    }
}

impl Clock for SimClock {
    #[inline]
    fn now_ns(&self) -> u64 {
        self.mono_ns.load(Ordering::Acquire)
    }

    #[inline]
    fn wall_ns(&self) -> u64 {
        self.wall_ns.load(Ordering::Acquire)
    }
}

// ============================================================================
// Fault-Injection & Crash Schedule Types
// ============================================================================

/// Physical atomic sector size used to split un-fsynced writes for reordering and torn-write
/// simulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SectorSize {
    /// 512-byte legacy/NVMe sector granularity.
    Bytes512 = 512,
    /// 4,096-byte Advanced Format / OS page granularity.
    Bytes4096 = 4096,
}

impl SectorSize {
    /// Returns the sector size in bytes as `u64`.
    #[inline]
    #[must_use]
    pub const fn bytes(self) -> u64 {
        self as u64
    }

    /// Returns the sector size in bytes as `usize`.
    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self as usize
    }
}

/// Strategy governing how un-fsynced per-inode writes collapse during simulated power loss.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CrashPolicy {
    /// PRNG selects per inode among drop-all, prefix+tear, random sector subset, suffix reorder,
    /// and persist-all.
    #[default]
    Randomized,
    /// Strictly discards all un-fsynced writes (clean rollback to last `sync_data`/`sync_all`).
    DropAllUnsynced,
    /// Tears every inode that has un-fsynced writes at a deterministic sub-sector byte boundary.
    TearAllUnsynced,
    /// Independently persists a PRNG-selected non-contiguous subset of pending sectors.
    ReorderSubset,
    /// Persists all pending writes (modeling dirty cache flush right before power cut; still
    /// reverts un-synced directory ops and detaches handles).
    PersistAllUnsynced,
}

/// Automatic power-loss trigger evaluated during VFS and file operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CrashTrigger {
    /// Never crash automatically; only explicit `simulate_power_loss()` crashes the store.
    #[default]
    Never,
    /// One-shot crash on the `k`-th total VFS/file operation (1-indexed).
    OnOp(u64),
    /// One-shot crash on the `k`-th write or `set_len` operation (1-indexed).
    OnWriteOp(u64),
    /// One-shot crash on the `k`-th `sync_data`, `sync_all`, or `sync_dir` operation (1-indexed).
    OnSyncOp(u64),
    /// One-shot crash on the `k`-th `create_file`, `rename`, or `remove_file` operation
    /// (1-indexed).
    OnDirOp(u64),
    /// Per-mutating-I/O probabilistic crash (`ppm` out of `1_000_000`).
    Probabilistic {
        /// Crash probability in parts per million (`0..=1_000_000`).
        ppm: u32,
    },
}

/// Crash trigger paired with its un-fsynced write collapse policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CrashSchedule {
    /// When power loss triggers automatically.
    pub trigger: CrashTrigger,
    /// How un-fsynced writes collapse when power loss fires.
    pub policy: CrashPolicy,
}

impl CrashSchedule {
    /// Creates a [`CrashSchedule`] with the given trigger and [`CrashPolicy::Randomized`].
    #[must_use]
    pub const fn new(trigger: CrashTrigger, policy: CrashPolicy) -> Self {
        Self { trigger, policy }
    }
}

/// Category of VFS or file operation for fault matching and tracing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum OpKind {
    Read = 0,
    Write = 1,
    SetLen = 2,
    SyncData = 3,
    SyncAll = 4,
    SyncDir = 5,
    Open = 6,
    Create = 7,
    Rename = 8,
    Remove = 9,
    ReadDir = 10,
    TryLock = 11,
}

impl OpKind {
    const COUNT: usize = 12;

    #[inline]
    const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    const fn is_write(self) -> bool {
        matches!(self, Self::Write | Self::SetLen)
    }

    #[inline]
    const fn is_sync(self) -> bool {
        matches!(self, Self::SyncData | Self::SyncAll | Self::SyncDir)
    }

    #[inline]
    const fn is_dir_mutation(self) -> bool {
        matches!(self, Self::Create | Self::Rename | Self::Remove)
    }

    #[inline]
    const fn is_mutating(self) -> bool {
        self.is_write() || self.is_sync() || self.is_dir_mutation()
    }
}

/// Condition determining when a [`FaultRule`] fires.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FaultWhen {
    /// Fires once when global `io_op_count` equals `op` (1-indexed).
    OnGlobalOp(u64),
    /// Fires once when the per-[`OpKind`] operation count equals `k` (1-indexed).
    OnKindOp(u64),
    /// Fires on the next `remaining` matching operations (decremented on each trigger).
    NextMatching {
        /// Number of remaining times this rule will fire.
        remaining: u32,
    },
    /// Fires probabilistically on matching operations (`ppm` out of `1_000_000`).
    Probabilistic {
        /// Fault probability in parts per million (`0..=1_000_000`).
        ppm: u32,
    },
}

/// Concrete fault behavior applied when a [`FaultRule`] matches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InjectedFault {
    /// Fails the operation immediately with `IoError` without mutating state.
    Error(IoError),
    /// Simulates Linux `fsyncgate` on sync operations: returns `Err(IoError::Other)` AND evicts
    /// dirty un-fsynced writes from volatile cache without persisting them to durable storage.
    FsyncGate,
    /// On write operations, writes a deterministic strict prefix `1..len` bytes into volatile
    /// cache / pending log and then fails with `error`.
    TornPrefixError {
        /// Error returned after writing the torn prefix.
        error: IoError,
    },
    /// Caps a single `read_at` or `write_at` call to at most `max_bytes` bytes (clamped to
    /// `1..len` when `len > 1`), exercising caller retry loops (`read_exact_at` / `write_all_at`).
    ShortIo {
        /// Maximum bytes transferred in a single `read_at` / `write_at` call.
        max_bytes: usize,
    },
    /// Shifts the effective offset of a read or write by `delta_sectors * sector_size`,
    /// simulating misdirected storage I/O.
    MisdirectedOffset {
        /// Signed sector offset shift applied to the operation.
        delta_sectors: i64,
    },
}

/// Targeted or probabilistic I/O fault rule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FaultRule {
    /// Optional operation filter (`None` matches any operation).
    pub op_filter: Option<OpKind>,
    /// Optional filename prefix filter (e.g. `"CURRENT"`, `"WAL-"`, `"SEG-"`).
    pub file_prefix: Option<String>,
    /// When this rule fires.
    pub when: FaultWhen,
    /// Fault behavior injected when triggered.
    pub fault: InjectedFault,
}

impl FaultRule {
    /// Creates a rule that fires once on the `k`-th call (1-indexed) to `op`.
    #[must_use]
    pub const fn on_kind_op(op: OpKind, k: u64, fault: InjectedFault) -> Self {
        Self {
            op_filter: Some(op),
            file_prefix: None,
            when: FaultWhen::OnKindOp(k),
            fault,
        }
    }

    /// Creates a rule that fires once when global `io_op_count` equals `op_idx` (1-indexed).
    #[must_use]
    pub const fn on_global_op(op_idx: u64, fault: InjectedFault) -> Self {
        Self {
            op_filter: None,
            file_prefix: None,
            when: FaultWhen::OnGlobalOp(op_idx),
            fault,
        }
    }

    /// Creates a rule that fires on the next `count` calls to `op`.
    #[must_use]
    pub const fn next_matching(op: OpKind, count: u32, fault: InjectedFault) -> Self {
        Self {
            op_filter: Some(op),
            file_prefix: None,
            when: FaultWhen::NextMatching { remaining: count },
            fault,
        }
    }

    /// Creates a probabilistic fault rule on `op` (`ppm` out of `1_000_000`).
    #[must_use]
    pub const fn probabilistic(op: OpKind, ppm: u32, fault: InjectedFault) -> Self {
        Self {
            op_filter: Some(op),
            file_prefix: None,
            when: FaultWhen::Probabilistic { ppm },
            fault,
        }
    }

    /// Restricts this rule to files whose name starts with `prefix`.
    #[must_use]
    pub fn with_file_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.file_prefix = Some(prefix.into());
        self
    }

    fn matches_target(&self, op: OpKind, file: &str) -> bool {
        if let Some(expected_op) = self.op_filter
            && expected_op != op
        {
            return false;
        }
        if let Some(prefix) = &self.file_prefix
            && !file.starts_with(prefix.as_str())
        {
            return false;
        }
        true
    }
}

/// Collection of I/O fault rules, ENOSPC byte quota, and retry safety bounds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FaultSchedule {
    /// Ordered list of fault injection rules evaluated on every VFS/file operation.
    pub rules: Vec<FaultRule>,
    /// Optional maximum total bytes across all live volatile files (`ENOSPC` / `StorageFull`).
    pub max_total_bytes: Option<u64>,
    /// Hard ceiling on consecutive injected `IoError::WouldBlock` faults so caller retry loops
    /// always terminate cleanly (default `1_024`, per PDF §10).
    pub max_consecutive_would_block: u32,
}

impl Default for FaultSchedule {
    fn default() -> Self {
        Self {
            rules: Vec::new(),
            max_total_bytes: None,
            max_consecutive_would_block: 1_024,
        }
    }
}

impl FaultSchedule {
    /// Creates an empty fault schedule with no quotas or rules.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the ENOSPC total byte quota across all live volatile files.
    #[must_use]
    pub const fn with_byte_quota(mut self, max_total_bytes: u64) -> Self {
        self.max_total_bytes = Some(max_total_bytes);
        self
    }

    /// Appends a [`FaultRule`] to this schedule.
    #[must_use]
    pub fn with_rule(mut self, rule: FaultRule) -> Self {
        self.rules.push(rule);
        self
    }

    /// Sets the consecutive injected `WouldBlock` ceiling.
    #[must_use]
    pub const fn with_max_consecutive_would_block(mut self, cap: u32) -> Self {
        self.max_consecutive_would_block = cap;
        self
    }
}

/// Complete configuration for [`SimVfs`], combining sector size, crash schedule, fault rules, and
/// optional deterministic operation tracing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FaultConfig {
    /// Physical atomic sector size (`512` B default or `4096` B).
    pub sector_size: SectorSize,
    /// Power-loss crash trigger and collapse policy.
    pub crash: CrashSchedule,
    /// I/O fault rules and ENOSPC byte quota.
    pub faults: FaultSchedule,
    /// When `true`, records every operation and injected fault in `op_trace()`.
    pub trace_enabled: bool,
}

impl Default for FaultConfig {
    fn default() -> Self {
        Self {
            sector_size: SectorSize::Bytes512,
            crash: CrashSchedule::default(),
            faults: FaultSchedule::default(),
            trace_enabled: false,
        }
    }
}

impl FaultConfig {
    /// Sets the physical sector size.
    #[must_use]
    pub const fn with_sector_size(mut self, sector_size: SectorSize) -> Self {
        self.sector_size = sector_size;
        self
    }

    /// Sets the automatic crash trigger.
    #[must_use]
    pub const fn with_crash_trigger(mut self, trigger: CrashTrigger) -> Self {
        self.crash.trigger = trigger;
        self
    }

    /// Sets the crash write-collapse policy.
    #[must_use]
    pub const fn with_crash_policy(mut self, policy: CrashPolicy) -> Self {
        self.crash.policy = policy;
        self
    }

    /// Replaces the [`FaultSchedule`].
    #[must_use]
    pub fn with_fault_schedule(mut self, schedule: FaultSchedule) -> Self {
        self.faults = schedule;
        self
    }

    /// Enables or disables deterministic operation tracing.
    #[must_use]
    pub const fn with_tracing(mut self, enabled: bool) -> Self {
        self.trace_enabled = enabled;
        self
    }
}

/// Outcome recorded for each traced VFS/file operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpOutcome {
    /// Completed normally.
    Ok,
    /// Completed as a short transfer (`n` bytes).
    Short(usize),
    /// Completed with a misdirected offset shift.
    Misdirected(u64),
    /// Rejected with an error (natural or fault-injected).
    Error(IoError),
    /// Interrupted by an automatic simulated power loss.
    CrashTriggered,
}

/// Deterministic trace entry for verifying exact seed replay and debugging DST failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IoOpRecord {
    /// 1-based global operation sequence number.
    pub seq: u64,
    /// Power-loss epoch at the start of the operation.
    pub epoch: u64,
    /// Kind of operation.
    pub op: OpKind,
    /// File name associated with the operation (or `""` for directory-level ops).
    pub file: String,
    /// Byte offset (0 for non-positional ops).
    pub offset: u64,
    /// Byte length or requested size (0 for non-sized ops).
    pub len: u64,
    /// Result of the operation.
    pub outcome: OpOutcome,
}

// ============================================================================
// Internal Inode & VFS State
// ============================================================================

#[derive(Debug, Clone)]
enum PendingOp {
    WriteSector { offset: u64, data: Vec<u8> },
    SetLen { new_len: u64 },
}

#[derive(Debug, Clone)]
struct Inode {
    durable: Vec<u8>,
    volatile: Vec<u8>,
    pending_writes: Vec<PendingOp>,
    open_handles: usize,
    last_name: String,
}

impl Inode {
    fn new(name: &str) -> Self {
        Self {
            durable: Vec::new(),
            volatile: Vec::new(),
            pending_writes: Vec::new(),
            open_handles: 0,
            last_name: String::from(name),
        }
    }

    fn apply_write_to_buf(buf: &mut Vec<u8>, offset: u64, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let start = offset as usize;
        let end = start + data.len();
        if buf.len() < end {
            buf.resize(end, 0);
        }
        buf[start..end].copy_from_slice(data);
    }

    fn record_sector_writes(&mut self, offset: u64, data: &[u8], sector_size: u64) {
        let mut cur_off = offset;
        let mut rem = data;
        while !rem.is_empty() {
            let rem_in_sector = (sector_size - (cur_off % sector_size)) as usize;
            let take = rem.len().min(rem_in_sector);
            self.pending_writes.push(PendingOp::WriteSector {
                offset: cur_off,
                data: rem[..take].to_vec(),
            });
            cur_off += take as u64;
            rem = &rem[take..];
        }
    }

    fn apply_pending_op_durable(&mut self, op: &PendingOp) {
        match op {
            PendingOp::WriteSector { offset, data } => {
                Self::apply_write_to_buf(&mut self.durable, *offset, data);
            }
            PendingOp::SetLen { new_len } => {
                self.durable.resize(*new_len as usize, 0);
            }
        }
    }

    fn apply_torn_pending_op_durable(&mut self, op: &PendingOp, rng: &mut SimRng) {
        match op {
            PendingOp::WriteSector { offset, data } => {
                if data.len() >= 2 {
                    let prefix = 1 + rng.gen_range_usize(data.len() - 1);
                    Self::apply_write_to_buf(&mut self.durable, *offset, &data[..prefix]);
                } else if data.len() == 1 {
                    // Single-byte write torn into a flipped bit or dropped.
                    if rng.next_u64() & 1 == 0 {
                        let torn = [data[0] ^ 0x5A];
                        Self::apply_write_to_buf(&mut self.durable, *offset, &torn);
                    }
                }
            }
            PendingOp::SetLen { new_len } => {
                let cur = self.durable.len() as u64;
                if *new_len != cur {
                    let mid = cur.min(*new_len) + cur.abs_diff(*new_len) / 2;
                    self.durable.resize(mid as usize, 0);
                }
            }
        }
    }

    fn collapse_on_power_loss(&mut self, policy: CrashPolicy, rng: &mut SimRng) {
        if self.pending_writes.is_empty() {
            self.volatile.clone_from(&self.durable);
            return;
        }
        let ops = core::mem::take(&mut self.pending_writes);
        let mode = match policy {
            CrashPolicy::Randomized => match rng.gen_range(100) {
                0..=24 => 0,  // DropAll
                25..=49 => 1, // Prefix + tear
                50..=74 => 2, // Random out-of-order subset
                75..=89 => 3, // Suffix / later-sector-only reorder
                _ => 4,       // PersistAll
            },
            CrashPolicy::DropAllUnsynced => 0,
            CrashPolicy::TearAllUnsynced => 1,
            CrashPolicy::ReorderSubset => 2,
            CrashPolicy::PersistAllUnsynced => 4,
        };

        match mode {
            0 => {
                // Drop all un-fsynced writes.
            }
            1 => {
                // Persist a prefix [0..tear_idx] and tear op[tear_idx].
                let tear_idx = rng.gen_range_usize(ops.len());
                for op in &ops[..tear_idx] {
                    self.apply_pending_op_durable(op);
                }
                self.apply_torn_pending_op_durable(&ops[tear_idx], rng);
            }
            2 => {
                // Random non-contiguous subset (sector write-cache reordering).
                for op in &ops {
                    match rng.gen_range(8) {
                        0..=3 => self.apply_pending_op_durable(op),
                        4 => self.apply_torn_pending_op_durable(op, rng),
                        _ => {}
                    }
                }
            }
            3 => {
                // Persist only a suffix starting at split > 0 (or torn last write if len == 1).
                if ops.len() == 1 {
                    self.apply_torn_pending_op_durable(&ops[0], rng);
                } else {
                    let start = 1 + rng.gen_range_usize(ops.len() - 1);
                    for op in &ops[start..] {
                        self.apply_pending_op_durable(op);
                    }
                }
            }
            _ => {
                for op in &ops {
                    self.apply_pending_op_durable(op);
                }
            }
        }
        self.volatile.clone_from(&self.durable);
    }
}

struct SimVfsInner {
    seed: u64,
    rng: SimRng,
    epoch: u64,
    next_inode_id: u64,
    next_lock_token: u64,
    durable_dir: BTreeMap<String, u64>,
    volatile_dir: BTreeMap<String, u64>,
    inodes: BTreeMap<u64, Inode>,
    locked_inodes: BTreeMap<u64, u64>,
    config: FaultConfig,
    io_op_count: u64,
    kind_counts: [u64; OpKind::COUNT],
    crash_count: u64,
    last_crash_op: Option<u64>,
    consecutive_would_block: u32,
    trace: Vec<IoOpRecord>,
}

impl SimVfsInner {
    fn new(seed: u64, config: FaultConfig) -> Self {
        Self {
            seed,
            rng: SimRng::new(seed),
            epoch: 0,
            next_inode_id: 1,
            next_lock_token: 1,
            durable_dir: BTreeMap::new(),
            volatile_dir: BTreeMap::new(),
            inodes: BTreeMap::new(),
            locked_inodes: BTreeMap::new(),
            config,
            io_op_count: 0,
            kind_counts: [0; OpKind::COUNT],
            crash_count: 0,
            last_crash_op: None,
            consecutive_would_block: 0,
            trace: Vec::new(),
        }
    }

    fn record_trace(
        &mut self,
        seq: u64,
        epoch: u64,
        op: OpKind,
        file: &str,
        (offset, len): (u64, u64),
        outcome: OpOutcome,
    ) {
        if self.config.trace_enabled {
            self.trace.push(IoOpRecord {
                seq,
                epoch,
                op,
                file: String::from(file),
                offset,
                len,
                outcome,
            });
        }
    }

    fn next_op_counters(&mut self, op: OpKind) -> (u64, u64) {
        self.io_op_count += 1;
        let idx = op.index();
        self.kind_counts[idx] += 1;
        (self.io_op_count, self.kind_counts[idx])
    }

    fn write_op_total(&self) -> u64 {
        self.kind_counts[OpKind::Write.index()] + self.kind_counts[OpKind::SetLen.index()]
    }

    fn sync_op_total(&self) -> u64 {
        self.kind_counts[OpKind::SyncData.index()]
            + self.kind_counts[OpKind::SyncAll.index()]
            + self.kind_counts[OpKind::SyncDir.index()]
    }

    fn dir_op_total(&self) -> u64 {
        self.kind_counts[OpKind::Create.index()]
            + self.kind_counts[OpKind::Rename.index()]
            + self.kind_counts[OpKind::Remove.index()]
    }

    fn check_crash_trigger(&mut self, op: OpKind) -> bool {
        let triggered = match self.config.crash.trigger {
            CrashTrigger::Never => false,
            CrashTrigger::OnOp(k) => self.io_op_count == k,
            CrashTrigger::OnWriteOp(k) => op.is_write() && self.write_op_total() == k,
            CrashTrigger::OnSyncOp(k) => op.is_sync() && self.sync_op_total() == k,
            CrashTrigger::OnDirOp(k) => op.is_dir_mutation() && self.dir_op_total() == k,
            CrashTrigger::Probabilistic { ppm } => op.is_mutating() && self.rng.chance_ppm(ppm),
        };
        if triggered
            && !matches!(
                self.config.crash.trigger,
                CrashTrigger::Probabilistic { .. }
            )
        {
            // One-shot trigger disarms once fired so post-crash recovery runs cleanly.
            self.config.crash.trigger = CrashTrigger::Never;
        }
        triggered
    }

    fn evaluate_fault_rule(
        &mut self,
        op: OpKind,
        file: &str,
        global_op: u64,
        kind_op: u64,
    ) -> Option<InjectedFault> {
        let mut matched_fault = None;
        for rule in &mut self.config.faults.rules {
            if !rule.matches_target(op, file) {
                continue;
            }
            let fires = match &mut rule.when {
                FaultWhen::OnGlobalOp(target) => *target == global_op,
                FaultWhen::OnKindOp(target) => *target == kind_op,
                FaultWhen::NextMatching { remaining } => {
                    if *remaining > 0 {
                        *remaining -= 1;
                        true
                    } else {
                        false
                    }
                }
                FaultWhen::Probabilistic { ppm } => self.rng.chance_ppm(*ppm),
            };
            if fires {
                matched_fault = Some(rule.fault);
                break;
            }
        }
        if let Some(InjectedFault::Error(IoError::WouldBlock)) = matched_fault {
            if self.consecutive_would_block >= self.config.faults.max_consecutive_would_block {
                self.consecutive_would_block = 0;
                return None;
            }
            self.consecutive_would_block += 1;
        } else {
            self.consecutive_would_block = 0;
        }
        matched_fault
    }

    fn total_volatile_bytes(&self) -> u64 {
        let mut total = 0u64;
        for (&inode_id, inode) in &self.inodes {
            let live =
                inode.open_handles > 0 || self.volatile_dir.values().any(|&id| id == inode_id);
            if live {
                total = total.saturating_add(inode.volatile.len() as u64);
            }
        }
        total
    }

    fn total_durable_bytes(&self) -> u64 {
        let mut total = 0u64;
        for &inode_id in self.durable_dir.values() {
            if let Some(inode) = self.inodes.get(&inode_id) {
                total = total.saturating_add(inode.durable.len() as u64);
            }
        }
        total
    }

    fn gc_unreachable_inodes(&mut self) {
        let keep: Vec<u64> = self
            .inodes
            .iter()
            .filter_map(|(&id, inode)| {
                let needed = inode.open_handles > 0
                    || self.volatile_dir.values().any(|&v| v == id)
                    || self.durable_dir.values().any(|&d| d == id);
                needed.then_some(id)
            })
            .collect();
        self.inodes.retain(|id, _| keep.binary_search(id).is_ok());
    }

    fn simulate_power_loss_locked(&mut self, crash_seed: u64, policy: CrashPolicy) {
        self.epoch = self.epoch.wrapping_add(1);
        self.crash_count += 1;
        self.last_crash_op = Some(self.io_op_count);
        self.locked_inodes.clear();
        self.consecutive_would_block = 0;

        let mut crash_rng = SimRng::new(crash_seed);
        for inode in self.inodes.values_mut() {
            inode.collapse_on_power_loss(policy, &mut crash_rng);
            // All pre-crash handles are now detached via `epoch`; reset handle count.
            inode.open_handles = 0;
        }
        // Revert un-synced directory creations, renames, and removals.
        self.volatile_dir.clone_from(&self.durable_dir);
        self.gc_unreachable_inodes();
    }

    fn file_name_for_inode(&self, inode_id: u64) -> String {
        for (name, &id) in &self.volatile_dir {
            if id == inode_id {
                return name.clone();
            }
        }
        self.inodes
            .get(&inode_id)
            .map(|i| i.last_name.clone())
            .unwrap_or_default()
    }

    fn begin_simple_op(&mut self, op: OpKind, file: &str) -> Result<(u64, u64), IoError> {
        let epoch = self.epoch;
        let (seq, kind_op) = self.next_op_counters(op);
        if self.check_crash_trigger(op) {
            let cseed = self.rng.next_u64();
            let policy = self.config.crash.policy;
            self.simulate_power_loss_locked(cseed, policy);
            self.record_trace(seq, epoch, op, file, (0, 0), OpOutcome::CrashTriggered);
            return Err(IoError::Detached);
        }
        if let Some(InjectedFault::Error(err)) = self.evaluate_fault_rule(op, file, seq, kind_op) {
            self.record_trace(seq, epoch, op, file, (0, 0), OpOutcome::Error(err));
            return Err(err);
        }
        Ok((seq, epoch))
    }

    fn read_inode_at(
        &mut self,
        inode_id: u64,
        handle_epoch: u64,
        offset: u64,
        buf: &mut [u8],
    ) -> Result<usize, IoError> {
        if handle_epoch != self.epoch {
            return Err(IoError::Detached);
        }
        let name = self.file_name_for_inode(inode_id);
        let (seq, kind_op) = self.next_op_counters(OpKind::Read);
        if self.check_crash_trigger(OpKind::Read) {
            let cseed = self.rng.next_u64();
            let policy = self.config.crash.policy;
            self.simulate_power_loss_locked(cseed, policy);
            self.record_trace(
                seq,
                handle_epoch,
                OpKind::Read,
                &name,
                (offset, buf.len() as u64),
                OpOutcome::CrashTriggered,
            );
            return Err(IoError::Detached);
        }
        let mut effective_offset = offset;
        let mut max_read = buf.len();
        let mut outcome_override = None;

        if let Some(fault) = self.evaluate_fault_rule(OpKind::Read, &name, seq, kind_op) {
            match fault {
                InjectedFault::Error(err) => {
                    self.record_trace(
                        seq,
                        handle_epoch,
                        OpKind::Read,
                        &name,
                        (offset, buf.len() as u64),
                        OpOutcome::Error(err),
                    );
                    return Err(err);
                }
                InjectedFault::ShortIo { max_bytes } => {
                    if buf.len() > 1 {
                        let cap = max_bytes.max(1).min(buf.len() - 1);
                        max_read = cap;
                        outcome_override = Some(OpOutcome::Short(cap));
                    }
                }
                InjectedFault::MisdirectedOffset { delta_sectors } => {
                    let shift =
                        delta_sectors.saturating_mul(self.config.sector_size.bytes() as i64);
                    effective_offset = if shift >= 0 {
                        offset.saturating_add(shift as u64)
                    } else {
                        offset.saturating_sub(shift.unsigned_abs())
                    };
                    outcome_override = Some(OpOutcome::Misdirected(effective_offset));
                }
                _ => {}
            }
        }

        let Some(inode) = self.inodes.get(&inode_id) else {
            return Err(IoError::Detached);
        };
        let total = inode.volatile.len() as u64;
        if effective_offset >= total || buf.is_empty() {
            self.record_trace(
                seq,
                handle_epoch,
                OpKind::Read,
                &name,
                (offset, 0),
                outcome_override.unwrap_or(OpOutcome::Ok),
            );
            return Ok(0);
        }
        let avail = (total - effective_offset).min(max_read as u64) as usize;
        let start = effective_offset as usize;
        buf[..avail].copy_from_slice(&inode.volatile[start..start + avail]);
        self.record_trace(
            seq,
            handle_epoch,
            OpKind::Read,
            &name,
            (offset, avail as u64),
            outcome_override.unwrap_or(OpOutcome::Ok),
        );
        Ok(avail)
    }
}

fn validate_store_segment(name: &str) -> Result<&str, IoError> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name
            .bytes()
            .any(|b| matches!(b, b'/' | b'\\' | b'\0' | b':'))
    {
        return Err(IoError::InvalidInput);
    }
    Ok(name)
}

// ============================================================================
// Public `SimVfs`, `SimFile`, `SimReadOnlyFile`, `SimLock`
// ============================================================================

/// Deterministic in-memory [`StoreVfs`] with dual durable/volatile storage, sector-level
/// crash-consistency simulation, fault injection, and bit-rot injection.
pub struct SimVfs {
    inner: Arc<Mutex<SimVfsInner>>,
}

impl core::fmt::Debug for SimVfs {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let g = self.lock_inner();
        f.debug_struct("SimVfs")
            .field("seed", &g.seed)
            .field("epoch", &g.epoch)
            .field("io_op_count", &g.io_op_count)
            .field("crash_count", &g.crash_count)
            .field("durable_files", &g.durable_dir.len())
            .field("volatile_files", &g.volatile_dir.len())
            .finish()
    }
}

impl SimVfs {
    /// Creates a new empty [`SimVfs`] with default [`FaultConfig`] seeded by `seed`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self::with_config(seed, FaultConfig::default())
    }

    /// Creates a new empty [`SimVfs`] with explicit [`FaultConfig`] seeded by `seed`.
    #[must_use]
    pub fn with_config(seed: u64, config: FaultConfig) -> Self {
        Self {
            inner: Arc::new(Mutex::new(SimVfsInner::new(seed, config))),
        }
    }

    fn lock_inner(&self) -> std::sync::MutexGuard<'_, SimVfsInner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    // ---- Power-Loss & Fault Control ----

    /// Simulates an abrupt power loss using `seed` and the configured [`CrashPolicy`].
    ///
    /// Detaches all open `SimFile`/`SimReadOnlyFile`/`SimLock` handles, releases all exclusive
    /// locks, collapses un-fsynced writes into durable storage per `CrashPolicy`, and reverts all
    /// un-synced directory operations (`create_file`, `rename`, `remove_file`).
    pub fn simulate_power_loss(&self, seed: u64) {
        let mut g = self.lock_inner();
        let policy = g.config.crash.policy;
        let seq = g.io_op_count;
        let epoch = g.epoch;
        g.simulate_power_loss_locked(seed, policy);
        g.record_trace(
            seq,
            epoch,
            OpKind::SyncDir,
            "<POWER_LOSS>",
            (0, 0),
            OpOutcome::CrashTriggered,
        );
    }

    /// Simulates an abrupt power loss with an explicit [`CrashPolicy`] override.
    pub fn simulate_power_loss_with_policy(&self, seed: u64, policy: CrashPolicy) {
        let mut g = self.lock_inner();
        let seq = g.io_op_count;
        let epoch = g.epoch;
        g.simulate_power_loss_locked(seed, policy);
        g.record_trace(
            seq,
            epoch,
            OpKind::SyncDir,
            "<POWER_LOSS>",
            (0, 0),
            OpOutcome::CrashTriggered,
        );
    }

    /// Replaces the active [`FaultConfig`].
    pub fn set_fault_config(&self, config: FaultConfig) {
        self.lock_inner().config = config;
    }

    /// Updates only the automatic [`CrashTrigger`].
    pub fn set_crash_trigger(&self, trigger: CrashTrigger) {
        self.lock_inner().config.crash.trigger = trigger;
    }

    /// Updates only the [`CrashPolicy`].
    pub fn set_crash_policy(&self, policy: CrashPolicy) {
        self.lock_inner().config.crash.policy = policy;
    }

    /// Sets or clears the ENOSPC total byte quota.
    pub fn set_byte_quota(&self, max_total_bytes: Option<u64>) {
        self.lock_inner().config.faults.max_total_bytes = max_total_bytes;
    }

    /// Appends a [`FaultRule`] to the active fault schedule.
    pub fn push_fault_rule(&self, rule: FaultRule) {
        self.lock_inner().config.faults.rules.push(rule);
    }

    /// Clears all fault rules, byte quotas, and resets [`CrashTrigger::Never`].
    pub fn clear_faults(&self) {
        let mut g = self.lock_inner();
        g.config.crash.trigger = CrashTrigger::Never;
        g.config.faults.rules.clear();
        g.config.faults.max_total_bytes = None;
        g.consecutive_would_block = 0;
    }

    /// Enables or disables deterministic operation tracing.
    pub fn set_tracing(&self, enabled: bool) {
        self.lock_inner().config.trace_enabled = enabled;
    }

    // ---- Bit-Rot / Corruption Injection ----

    /// Deterministically XORs `bit_mask` into `name` at `byte_offset` in both durable and volatile
    /// representations (testing CRC32C detection across `CURRENT`, `MANIFEST`, `WAL`, `VLOG`,
    /// `INDEX`, and `SEG-*.sty`).
    pub fn corrupt_file_bit(
        &self,
        name: &str,
        byte_offset: u64,
        bit_mask: u8,
    ) -> Result<(), IoError> {
        self.corrupt_durable_bytes(name, byte_offset, &[bit_mask])
    }

    /// Deterministically XORs `xor_mask` starting at `byte_offset` in `name` (affecting both
    /// durable and volatile buffers where in bounds).
    pub fn corrupt_durable_bytes(
        &self,
        name: &str,
        byte_offset: u64,
        xor_mask: &[u8],
    ) -> Result<(), IoError> {
        validate_store_segment(name)?;
        let mut g = self.lock_inner();
        let inode_id = g
            .volatile_dir
            .get(name)
            .copied()
            .or_else(|| g.durable_dir.get(name).copied())
            .ok_or(IoError::NotFound)?;
        let inode = g.inodes.get_mut(&inode_id).ok_or(IoError::NotFound)?;
        let start = usize::try_from(byte_offset).map_err(|_| IoError::UnexpectedEof)?;
        let end = start
            .checked_add(xor_mask.len())
            .ok_or(IoError::UnexpectedEof)?;
        let in_durable = end <= inode.durable.len();
        let in_volatile = end <= inode.volatile.len();
        if !in_durable && !in_volatile {
            return Err(IoError::UnexpectedEof);
        }
        if in_durable {
            for (dst, &m) in inode.durable[start..end].iter_mut().zip(xor_mask.iter()) {
                *dst ^= m;
            }
        }
        if in_volatile {
            for (dst, &m) in inode.volatile[start..end].iter_mut().zip(xor_mask.iter()) {
                *dst ^= m;
            }
        }
        Ok(())
    }

    /// Deterministically flips `num_bits` single bits in `name` driven by `seed`, returning the
    /// exact `(byte_offset, bit_mask)` sequence applied.
    pub fn corrupt_random_bits(
        &self,
        name: &str,
        seed: u64,
        num_bits: usize,
    ) -> Result<Vec<(u64, u8)>, IoError> {
        validate_store_segment(name)?;
        let file_len = {
            let g = self.lock_inner();
            let inode_id = g
                .volatile_dir
                .get(name)
                .copied()
                .or_else(|| g.durable_dir.get(name).copied())
                .ok_or(IoError::NotFound)?;
            let inode = g.inodes.get(&inode_id).ok_or(IoError::NotFound)?;
            inode.durable.len().max(inode.volatile.len()) as u64
        };
        if file_len == 0 {
            return Err(IoError::UnexpectedEof);
        }
        let mut rng = SimRng::new(seed);
        let mut flipped = Vec::with_capacity(num_bits);
        for _ in 0..num_bits {
            let off = rng.gen_range(file_len);
            let mask = 1u8 << (rng.gen_range(8) as u8);
            self.corrupt_file_bit(name, off, mask)?;
            flipped.push((off, mask));
        }
        Ok(flipped)
    }

    // ---- Inspection & Snapshot Helpers for `ShadowOracle` ----

    /// Returns sorted file names currently persisted in durable directory metadata.
    #[must_use]
    pub fn durable_file_names(&self) -> Vec<String> {
        self.lock_inner().durable_dir.keys().cloned().collect()
    }

    /// Returns sorted file names currently visible in volatile directory metadata.
    #[must_use]
    pub fn all_file_names(&self) -> Vec<String> {
        self.lock_inner().volatile_dir.keys().cloned().collect()
    }

    /// Returns a clone of the durable bytes of `name`, or `None` if `name` is not durably linked.
    #[must_use]
    pub fn durable_bytes(&self, name: &str) -> Option<Vec<u8>> {
        let g = self.lock_inner();
        let &id = g.durable_dir.get(name)?;
        g.inodes.get(&id).map(|i| i.durable.clone())
    }

    /// Returns a clone of the volatile bytes of `name`, or `None` if `name` is not currently
    /// present in the directory.
    #[must_use]
    pub fn volatile_bytes(&self, name: &str) -> Option<Vec<u8>> {
        let g = self.lock_inner();
        let &id = g.volatile_dir.get(name)?;
        g.inodes.get(&id).map(|i| i.volatile.clone())
    }

    /// Returns total VFS + file operations executed since construction.
    #[must_use]
    pub fn io_op_count(&self) -> u64 {
        self.lock_inner().io_op_count
    }

    /// Returns total write (`write_at` + `set_len`) operations executed.
    #[must_use]
    pub fn write_op_count(&self) -> u64 {
        self.lock_inner().write_op_total()
    }

    /// Returns total sync (`sync_data` + `sync_all` + `sync_dir`) operations executed.
    #[must_use]
    pub fn sync_op_count(&self) -> u64 {
        self.lock_inner().sync_op_total()
    }

    /// Returns total directory mutation (`create_file` + `rename` + `remove_file`) operations.
    #[must_use]
    pub fn dir_op_count(&self) -> u64 {
        self.lock_inner().dir_op_total()
    }

    /// Returns total read (`read_at` / `read_exact_at`) operations executed.
    #[must_use]
    pub fn read_op_count(&self) -> u64 {
        self.lock_inner().kind_counts[OpKind::Read.index()]
    }

    /// Returns the number of simulated power-loss crashes triggered so far.
    #[must_use]
    pub fn crash_count(&self) -> u64 {
        self.lock_inner().crash_count
    }

    /// Returns the global `io_op_count` at which the most recent crash occurred, if any.
    #[must_use]
    pub fn last_crash_op(&self) -> Option<u64> {
        self.lock_inner().last_crash_op
    }

    /// Returns the current crash epoch (incremented on every power loss).
    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.lock_inner().epoch
    }

    /// Returns the total byte count across all live volatile files.
    #[must_use]
    pub fn total_volatile_bytes(&self) -> u64 {
        self.lock_inner().total_volatile_bytes()
    }

    /// Returns the total byte count across all durable files.
    #[must_use]
    pub fn total_durable_bytes(&self) -> u64 {
        self.lock_inner().total_durable_bytes()
    }

    /// Returns `true` if any directory entry or file data is dirty (un-synced).
    #[must_use]
    pub fn has_unsynced_changes(&self) -> bool {
        let g = self.lock_inner();
        if g.volatile_dir != g.durable_dir {
            return true;
        }
        g.inodes.values().any(|i| !i.pending_writes.is_empty())
    }

    /// Returns a cloned snapshot of the recorded operation trace.
    #[must_use]
    pub fn op_trace(&self) -> Vec<IoOpRecord> {
        self.lock_inner().trace.clone()
    }

    /// Clones ONLY the durable disk state into a fresh, clean [`SimVfs`] (zero dirty writes,
    /// zero active locks, faults cleared, preserving `sector_size` and `seed`).
    #[must_use]
    pub fn clone_durable_snapshot(&self) -> Self {
        let g = self.lock_inner();
        let clean_cfg = FaultConfig::default().with_sector_size(g.config.sector_size);
        let mut snap = SimVfsInner::new(g.seed, clean_cfg);
        snap.next_inode_id = g.next_inode_id;
        snap.durable_dir = g.durable_dir.clone();
        snap.volatile_dir = g.durable_dir.clone();
        for &id in g.durable_dir.values() {
            if let Some(src) = g.inodes.get(&id) {
                snap.inodes.insert(
                    id,
                    Inode {
                        durable: src.durable.clone(),
                        volatile: src.durable.clone(),
                        pending_writes: Vec::new(),
                        open_handles: 0,
                        last_name: src.last_name.clone(),
                    },
                );
            }
        }
        Self {
            inner: Arc::new(Mutex::new(snap)),
        }
    }

    /// Clones both durable AND volatile/pending state into a fresh [`SimVfs`] seeded with
    /// `new_seed` (for branching multiple crash-policy / seed outcomes from one exact dirty
    /// state).
    #[must_use]
    pub fn clone_full_state(&self, new_seed: u64) -> Self {
        let g = self.lock_inner();
        let cfg = FaultConfig::default()
            .with_sector_size(g.config.sector_size)
            .with_crash_policy(g.config.crash.policy);
        let mut clone = SimVfsInner::new(new_seed, cfg);
        clone.next_inode_id = g.next_inode_id;
        clone.durable_dir = g.durable_dir.clone();
        clone.volatile_dir = g.volatile_dir.clone();
        for (&id, src) in &g.inodes {
            let mut copy = src.clone();
            copy.open_handles = 0;
            clone.inodes.insert(id, copy);
        }
        Self {
            inner: Arc::new(Mutex::new(clone)),
        }
    }
}

impl StoreVfs for SimVfs {
    fn open_file(&self, name: &str) -> Result<Box<dyn StoreFile>, IoError> {
        validate_store_segment(name)?;
        let mut g = self.lock_inner();
        let (seq, epoch) = g.begin_simple_op(OpKind::Open, name)?;
        let Some(&inode_id) = g.volatile_dir.get(name) else {
            g.record_trace(
                seq,
                epoch,
                OpKind::Open,
                name,
                (0, 0),
                OpOutcome::Error(IoError::NotFound),
            );
            return Err(IoError::NotFound);
        };
        if let Some(inode) = g.inodes.get_mut(&inode_id) {
            inode.open_handles += 1;
        }
        g.record_trace(seq, epoch, OpKind::Open, name, (0, 0), OpOutcome::Ok);
        Ok(Box::new(SimFile {
            inner: Arc::clone(&self.inner),
            inode_id,
            epoch,
        }))
    }

    fn open_read_only(&self, name: &str) -> Result<Box<dyn ReadAt>, IoError> {
        validate_store_segment(name)?;
        let mut g = self.lock_inner();
        let (seq, epoch) = g.begin_simple_op(OpKind::Open, name)?;
        let Some(&inode_id) = g.volatile_dir.get(name) else {
            g.record_trace(
                seq,
                epoch,
                OpKind::Open,
                name,
                (0, 0),
                OpOutcome::Error(IoError::NotFound),
            );
            return Err(IoError::NotFound);
        };
        let cached_len = match g.inodes.get_mut(&inode_id) {
            Some(inode) => {
                inode.open_handles += 1;
                inode.volatile.len() as u64
            }
            None => return Err(IoError::NotFound),
        };
        g.record_trace(
            seq,
            epoch,
            OpKind::Open,
            name,
            (0, cached_len),
            OpOutcome::Ok,
        );
        Ok(Box::new(SimReadOnlyFile {
            inner: Arc::clone(&self.inner),
            inode_id,
            epoch,
            cached_len,
        }))
    }

    fn create_file(&self, name: &str) -> Result<Box<dyn StoreFile>, IoError> {
        validate_store_segment(name)?;
        let mut g = self.lock_inner();
        let (seq, epoch) = g.begin_simple_op(OpKind::Create, name)?;
        if g.volatile_dir.contains_key(name) {
            g.record_trace(
                seq,
                epoch,
                OpKind::Create,
                name,
                (0, 0),
                OpOutcome::Error(IoError::AlreadyExists),
            );
            return Err(IoError::AlreadyExists);
        }
        let inode_id = g.next_inode_id;
        g.next_inode_id += 1;
        let mut inode = Inode::new(name);
        inode.open_handles = 1;
        g.inodes.insert(inode_id, inode);
        g.volatile_dir.insert(String::from(name), inode_id);
        g.record_trace(seq, epoch, OpKind::Create, name, (0, 0), OpOutcome::Ok);
        Ok(Box::new(SimFile {
            inner: Arc::clone(&self.inner),
            inode_id,
            epoch,
        }))
    }

    fn rename(&self, from: &str, to: &str) -> Result<(), IoError> {
        validate_store_segment(from)?;
        validate_store_segment(to)?;
        let mut g = self.lock_inner();
        let (seq, epoch) = g.begin_simple_op(OpKind::Rename, from)?;
        let Some(inode_id) = g.volatile_dir.remove(from) else {
            g.record_trace(
                seq,
                epoch,
                OpKind::Rename,
                from,
                (0, 0),
                OpOutcome::Error(IoError::NotFound),
            );
            return Err(IoError::NotFound);
        };
        if let Some(inode) = g.inodes.get_mut(&inode_id) {
            inode.last_name = String::from(to);
        }
        g.volatile_dir.insert(String::from(to), inode_id);
        g.gc_unreachable_inodes();
        g.record_trace(seq, epoch, OpKind::Rename, to, (0, 0), OpOutcome::Ok);
        Ok(())
    }

    fn remove_file(&self, name: &str) -> Result<(), IoError> {
        validate_store_segment(name)?;
        let mut g = self.lock_inner();
        let (seq, epoch) = g.begin_simple_op(OpKind::Remove, name)?;
        if g.volatile_dir.remove(name).is_none() {
            g.record_trace(
                seq,
                epoch,
                OpKind::Remove,
                name,
                (0, 0),
                OpOutcome::Error(IoError::NotFound),
            );
            return Err(IoError::NotFound);
        }
        g.gc_unreachable_inodes();
        g.record_trace(seq, epoch, OpKind::Remove, name, (0, 0), OpOutcome::Ok);
        Ok(())
    }

    fn read_dir_names(&self) -> Result<Vec<String>, IoError> {
        let mut g = self.lock_inner();
        let (seq, epoch) = g.begin_simple_op(OpKind::ReadDir, "")?;
        let names: Vec<String> = g.volatile_dir.keys().cloned().collect();
        g.record_trace(
            seq,
            epoch,
            OpKind::ReadDir,
            "",
            (0, names.len() as u64),
            OpOutcome::Ok,
        );
        Ok(names)
    }

    fn sync_dir(&self) -> Result<(), IoError> {
        let mut g = self.lock_inner();
        let epoch = g.epoch;
        let (seq, kind_op) = g.next_op_counters(OpKind::SyncDir);
        if g.check_crash_trigger(OpKind::SyncDir) {
            let cseed = g.rng.next_u64();
            let policy = g.config.crash.policy;
            g.simulate_power_loss_locked(cseed, policy);
            g.record_trace(
                seq,
                epoch,
                OpKind::SyncDir,
                "",
                (0, 0),
                OpOutcome::CrashTriggered,
            );
            return Err(IoError::Detached);
        }
        if let Some(fault) = g.evaluate_fault_rule(OpKind::SyncDir, "", seq, kind_op) {
            match fault {
                InjectedFault::Error(err) => {
                    g.record_trace(
                        seq,
                        epoch,
                        OpKind::SyncDir,
                        "",
                        (0, 0),
                        OpOutcome::Error(err),
                    );
                    return Err(err);
                }
                InjectedFault::FsyncGate => {
                    // Revert dirty directory changes on fsyncgate failure.
                    g.volatile_dir = g.durable_dir.clone();
                    g.gc_unreachable_inodes();
                    g.record_trace(
                        seq,
                        epoch,
                        OpKind::SyncDir,
                        "",
                        (0, 0),
                        OpOutcome::Error(IoError::Other),
                    );
                    return Err(IoError::Other);
                }
                _ => {}
            }
        }
        g.durable_dir = g.volatile_dir.clone();
        g.gc_unreachable_inodes();
        g.record_trace(seq, epoch, OpKind::SyncDir, "", (0, 0), OpOutcome::Ok);
        Ok(())
    }

    fn try_lock_exclusive(&self, name: &str) -> Result<Box<dyn StoreLock>, IoError> {
        validate_store_segment(name)?;
        let mut g = self.lock_inner();
        let (seq, epoch) = g.begin_simple_op(OpKind::TryLock, name)?;

        let inode_id = if let Some(&existing) = g.volatile_dir.get(name) {
            existing
        } else {
            let id = g.next_inode_id;
            g.next_inode_id += 1;
            g.inodes.insert(id, Inode::new(name));
            g.volatile_dir.insert(String::from(name), id);
            id
        };

        if g.locked_inodes.contains_key(&inode_id) {
            g.record_trace(
                seq,
                epoch,
                OpKind::TryLock,
                name,
                (0, 0),
                OpOutcome::Error(IoError::WouldBlock),
            );
            return Err(IoError::WouldBlock);
        }

        let lock_token = g.next_lock_token;
        g.next_lock_token += 1;
        g.locked_inodes.insert(inode_id, lock_token);
        if let Some(inode) = g.inodes.get_mut(&inode_id) {
            inode.open_handles += 1;
        }
        g.record_trace(seq, epoch, OpKind::TryLock, name, (0, 0), OpOutcome::Ok);
        Ok(Box::new(SimLock {
            file: SimFile {
                inner: Arc::clone(&self.inner),
                inode_id,
                epoch,
            },
            lock_token,
        }))
    }
}

// ============================================================================
// `SimFile`, `SimReadOnlyFile`, `SimLock`
// ============================================================================

/// Read-write positional file handle backed by [`SimVfs`].
///
/// Detaches automatically on simulated power loss; every post-crash operation returns
/// [`IoError::Detached`].
pub struct SimFile {
    inner: Arc<Mutex<SimVfsInner>>,
    inode_id: u64,
    epoch: u64,
}

impl core::fmt::Debug for SimFile {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SimFile")
            .field("inode_id", &self.inode_id)
            .field("epoch", &self.epoch)
            .finish()
    }
}

impl SimFile {
    fn lock_inner(&self) -> std::sync::MutexGuard<'_, SimVfsInner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn read_at_internal(&self, offset: u64, buf: &mut [u8]) -> Result<usize, IoError> {
        self.lock_inner()
            .read_inode_at(self.inode_id, self.epoch, offset, buf)
    }

    fn sync_file_internal(&self, op: OpKind) -> Result<(), IoError> {
        let mut g = self.lock_inner();
        if self.epoch != g.epoch {
            return Err(IoError::Detached);
        }
        let name = g.file_name_for_inode(self.inode_id);
        let (seq, kind_op) = g.next_op_counters(op);
        if g.check_crash_trigger(op) {
            let cseed = g.rng.next_u64();
            let policy = g.config.crash.policy;
            g.simulate_power_loss_locked(cseed, policy);
            g.record_trace(
                seq,
                self.epoch,
                op,
                &name,
                (0, 0),
                OpOutcome::CrashTriggered,
            );
            return Err(IoError::Detached);
        }
        if let Some(fault) = g.evaluate_fault_rule(op, &name, seq, kind_op) {
            match fault {
                InjectedFault::Error(err) => {
                    g.record_trace(seq, self.epoch, op, &name, (0, 0), OpOutcome::Error(err));
                    return Err(err);
                }
                InjectedFault::FsyncGate => {
                    if let Some(inode) = g.inodes.get_mut(&self.inode_id) {
                        // Evict un-fsynced dirty pages (Linux fsyncgate model): subsequent naive
                        // retries will return Ok(()) even though the data never hit durable disk.
                        inode.pending_writes.clear();
                        inode.volatile.clone_from(&inode.durable);
                    }
                    g.record_trace(
                        seq,
                        self.epoch,
                        op,
                        &name,
                        (0, 0),
                        OpOutcome::Error(IoError::Other),
                    );
                    return Err(IoError::Other);
                }
                _ => {}
            }
        }
        let Some(inode) = g.inodes.get_mut(&self.inode_id) else {
            return Err(IoError::Detached);
        };
        inode.durable.clone_from(&inode.volatile);
        inode.pending_writes.clear();
        let len = inode.durable.len() as u64;
        g.record_trace(seq, self.epoch, op, &name, (0, len), OpOutcome::Ok);
        Ok(())
    }
}

impl Drop for SimFile {
    fn drop(&mut self) {
        let mut g = self.lock_inner();
        if self.epoch == g.epoch {
            if let Some(inode) = g.inodes.get_mut(&self.inode_id) {
                inode.open_handles = inode.open_handles.saturating_sub(1);
            }
            g.gc_unreachable_inodes();
        }
    }
}

impl ReadAt for SimFile {
    fn len(&self) -> u64 {
        self.file_len().unwrap_or(0)
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, IoError> {
        self.read_at_internal(offset, buf)
    }

    fn read_exact_at(&self, mut offset: u64, mut buf: &mut [u8]) -> Result<(), IoError> {
        if buf.is_empty() {
            let flen = self.file_len()?;
            return if offset <= flen {
                Ok(())
            } else {
                Err(IoError::UnexpectedEof)
            };
        }
        while !buf.is_empty() {
            let n = self.read_at_internal(offset, buf)?;
            if n == 0 {
                return Err(IoError::UnexpectedEof);
            }
            offset = offset.checked_add(n as u64).ok_or(IoError::InvalidInput)?;
            buf = &mut buf[n..];
        }
        Ok(())
    }
}

impl WriteAt for SimFile {
    fn write_at(&self, offset: u64, buf: &[u8]) -> Result<usize, IoError> {
        let mut g = self.lock_inner();
        if self.epoch != g.epoch {
            return Err(IoError::Detached);
        }
        if buf.is_empty() {
            return Ok(0);
        }
        let name = g.file_name_for_inode(self.inode_id);
        let (seq, kind_op) = g.next_op_counters(OpKind::Write);
        let sector_size = g.config.sector_size.bytes();

        // Pre-validate offset + len arithmetic.
        let requested_end = offset
            .checked_add(buf.len() as u64)
            .ok_or(IoError::InvalidInput)?;
        let _ = usize::try_from(requested_end).map_err(|_| IoError::OutOfMemory)?;

        // If an automatic crash triggers on this write op, push the in-flight write into the
        // pending queue so `CrashPolicy` can drop, reorder, or tear it cleanly before power loss.
        if g.check_crash_trigger(OpKind::Write) {
            let cseed = g.rng.next_u64();
            let policy = g.config.crash.policy;
            if let Some(inode) = g.inodes.get_mut(&self.inode_id) {
                inode.record_sector_writes(offset, buf, sector_size);
            }
            g.simulate_power_loss_locked(cseed, policy);
            g.record_trace(
                seq,
                self.epoch,
                OpKind::Write,
                &name,
                (offset, buf.len() as u64),
                OpOutcome::CrashTriggered,
            );
            return Err(IoError::Detached);
        }

        let mut effective_offset = offset;
        let mut write_len = buf.len();
        let mut fail_after_prefix: Option<IoError> = None;
        let mut outcome_override = None;

        if let Some(fault) = g.evaluate_fault_rule(OpKind::Write, &name, seq, kind_op) {
            match fault {
                InjectedFault::Error(err) => {
                    g.record_trace(
                        seq,
                        self.epoch,
                        OpKind::Write,
                        &name,
                        (offset, buf.len() as u64),
                        OpOutcome::Error(err),
                    );
                    return Err(err);
                }
                InjectedFault::TornPrefixError { error } => {
                    write_len = if buf.len() >= 2 {
                        1 + g.rng.gen_range_usize(buf.len() - 1)
                    } else {
                        0
                    };
                    fail_after_prefix = Some(error);
                }
                InjectedFault::ShortIo { max_bytes } => {
                    if buf.len() > 1 {
                        let cap = max_bytes.max(1).min(buf.len() - 1);
                        write_len = cap;
                        outcome_override = Some(OpOutcome::Short(cap));
                    }
                }
                InjectedFault::MisdirectedOffset { delta_sectors } => {
                    let shift = delta_sectors.saturating_mul(sector_size as i64);
                    effective_offset = if shift >= 0 {
                        offset.saturating_add(shift as u64)
                    } else {
                        offset.saturating_sub(shift.unsigned_abs())
                    };
                    outcome_override = Some(OpOutcome::Misdirected(effective_offset));
                }
                InjectedFault::FsyncGate => {}
            }
        }

        let slice = &buf[..write_len];
        let new_end = effective_offset
            .checked_add(slice.len() as u64)
            .ok_or(IoError::InvalidInput)?;
        let _ = usize::try_from(new_end).map_err(|_| IoError::OutOfMemory)?;

        // Enforce ENOSPC byte quota atomically before mutating volatile state.
        if let Some(quota) = g.config.faults.max_total_bytes {
            let old_len = g
                .inodes
                .get(&self.inode_id)
                .map(|i| i.volatile.len() as u64)
                .ok_or(IoError::Detached)?;
            let growth = new_end.saturating_sub(old_len);
            if growth > 0 && g.total_volatile_bytes().saturating_add(growth) > quota {
                g.record_trace(
                    seq,
                    self.epoch,
                    OpKind::Write,
                    &name,
                    (effective_offset, slice.len() as u64),
                    OpOutcome::Error(IoError::StorageFull),
                );
                return Err(IoError::StorageFull);
            }
        }

        let Some(inode) = g.inodes.get_mut(&self.inode_id) else {
            return Err(IoError::Detached);
        };
        if !slice.is_empty() {
            Inode::apply_write_to_buf(&mut inode.volatile, effective_offset, slice);
            inode.record_sector_writes(effective_offset, slice, sector_size);
        }

        if let Some(err) = fail_after_prefix {
            g.record_trace(
                seq,
                self.epoch,
                OpKind::Write,
                &name,
                (effective_offset, slice.len() as u64),
                OpOutcome::Error(err),
            );
            return Err(err);
        }

        g.record_trace(
            seq,
            self.epoch,
            OpKind::Write,
            &name,
            (effective_offset, write_len as u64),
            outcome_override.unwrap_or(OpOutcome::Ok),
        );
        Ok(write_len)
    }

    fn write_all_at(&self, mut offset: u64, mut buf: &[u8]) -> Result<(), IoError> {
        if buf.is_empty() {
            let g = self.lock_inner();
            return if self.epoch == g.epoch {
                Ok(())
            } else {
                Err(IoError::Detached)
            };
        }
        while !buf.is_empty() {
            let n = self.write_at(offset, buf)?;
            if n == 0 {
                return Err(IoError::Other);
            }
            offset = offset.checked_add(n as u64).ok_or(IoError::InvalidInput)?;
            buf = &buf[n..];
        }
        Ok(())
    }
}

impl StoreFile for SimFile {
    fn file_len(&self) -> Result<u64, IoError> {
        let g = self.lock_inner();
        if self.epoch != g.epoch {
            return Err(IoError::Detached);
        }
        let inode = g.inodes.get(&self.inode_id).ok_or(IoError::Detached)?;
        Ok(inode.volatile.len() as u64)
    }

    fn set_len(&self, new_len: u64) -> Result<(), IoError> {
        let mut g = self.lock_inner();
        if self.epoch != g.epoch {
            return Err(IoError::Detached);
        }
        let target = usize::try_from(new_len).map_err(|_| IoError::OutOfMemory)?;
        let name = g.file_name_for_inode(self.inode_id);
        let (seq, kind_op) = g.next_op_counters(OpKind::SetLen);
        if g.check_crash_trigger(OpKind::SetLen) {
            let cseed = g.rng.next_u64();
            let policy = g.config.crash.policy;
            if let Some(inode) = g.inodes.get_mut(&self.inode_id) {
                inode.pending_writes.push(PendingOp::SetLen { new_len });
            }
            g.simulate_power_loss_locked(cseed, policy);
            g.record_trace(
                seq,
                self.epoch,
                OpKind::SetLen,
                &name,
                (0, new_len),
                OpOutcome::CrashTriggered,
            );
            return Err(IoError::Detached);
        }
        if let Some(InjectedFault::Error(err)) =
            g.evaluate_fault_rule(OpKind::SetLen, &name, seq, kind_op)
        {
            g.record_trace(
                seq,
                self.epoch,
                OpKind::SetLen,
                &name,
                (0, new_len),
                OpOutcome::Error(err),
            );
            return Err(err);
        }
        if let Some(quota) = g.config.faults.max_total_bytes {
            let old_len = g
                .inodes
                .get(&self.inode_id)
                .map(|i| i.volatile.len() as u64)
                .ok_or(IoError::Detached)?;
            let growth = new_len.saturating_sub(old_len);
            if growth > 0 && g.total_volatile_bytes().saturating_add(growth) > quota {
                g.record_trace(
                    seq,
                    self.epoch,
                    OpKind::SetLen,
                    &name,
                    (0, new_len),
                    OpOutcome::Error(IoError::StorageFull),
                );
                return Err(IoError::StorageFull);
            }
        }
        let Some(inode) = g.inodes.get_mut(&self.inode_id) else {
            return Err(IoError::Detached);
        };
        inode.volatile.resize(target, 0);
        inode.pending_writes.push(PendingOp::SetLen { new_len });
        g.record_trace(
            seq,
            self.epoch,
            OpKind::SetLen,
            &name,
            (0, new_len),
            OpOutcome::Ok,
        );
        Ok(())
    }

    fn sync_data(&self) -> Result<(), IoError> {
        self.sync_file_internal(OpKind::SyncData)
    }

    fn sync_all(&self) -> Result<(), IoError> {
        self.sync_file_internal(OpKind::SyncAll)
    }
}

/// Read-only positional handle returned by [`SimVfs::open_read_only`].
///
/// Detaches on simulated power loss (returning [`IoError::Detached`] on subsequent reads).
pub struct SimReadOnlyFile {
    inner: Arc<Mutex<SimVfsInner>>,
    inode_id: u64,
    epoch: u64,
    cached_len: u64,
}

impl SimReadOnlyFile {
    fn lock_inner(&self) -> std::sync::MutexGuard<'_, SimVfsInner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn read_at_internal(&self, offset: u64, buf: &mut [u8]) -> Result<usize, IoError> {
        self.lock_inner()
            .read_inode_at(self.inode_id, self.epoch, offset, buf)
    }
}

impl Drop for SimReadOnlyFile {
    fn drop(&mut self) {
        let mut g = self.lock_inner();
        if self.epoch == g.epoch {
            if let Some(inode) = g.inodes.get_mut(&self.inode_id) {
                inode.open_handles = inode.open_handles.saturating_sub(1);
            }
            g.gc_unreachable_inodes();
        }
    }
}

impl ReadAt for SimReadOnlyFile {
    fn len(&self) -> u64 {
        let g = self.lock_inner();
        if self.epoch != g.epoch {
            return self.cached_len;
        }
        g.inodes
            .get(&self.inode_id)
            .map_or(self.cached_len, |i| i.volatile.len() as u64)
    }

    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, IoError> {
        self.read_at_internal(offset, buf)
    }

    fn read_exact_at(&self, mut offset: u64, mut buf: &mut [u8]) -> Result<(), IoError> {
        if buf.is_empty() {
            let g = self.lock_inner();
            if self.epoch != g.epoch {
                return Err(IoError::Detached);
            }
            let flen = g
                .inodes
                .get(&self.inode_id)
                .map_or(0, |i| i.volatile.len() as u64);
            return if offset <= flen {
                Ok(())
            } else {
                Err(IoError::UnexpectedEof)
            };
        }
        while !buf.is_empty() {
            let n = self.read_at_internal(offset, buf)?;
            if n == 0 {
                return Err(IoError::UnexpectedEof);
            }
            offset = offset.checked_add(n as u64).ok_or(IoError::InvalidInput)?;
            buf = &mut buf[n..];
        }
        Ok(())
    }
}

/// Exclusive advisory lock handle returned by [`SimVfs::try_lock_exclusive`].
///
/// Implements [`StoreLock`] (and [`StoreFile`]). Releases the lock automatically on drop unless
/// already detached by simulated power loss (in which case dropping never disturbs a newer
/// post-crash lock).
#[derive(Debug)]
pub struct SimLock {
    file: SimFile,
    lock_token: u64,
}

impl ReadAt for SimLock {
    #[inline]
    fn len(&self) -> u64 {
        self.file.len()
    }

    #[inline]
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> Result<usize, IoError> {
        self.file.read_at(offset, buf)
    }

    #[inline]
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
        self.file.read_exact_at(offset, buf)
    }
}

impl WriteAt for SimLock {
    #[inline]
    fn write_at(&self, offset: u64, buf: &[u8]) -> Result<usize, IoError> {
        self.file.write_at(offset, buf)
    }

    #[inline]
    fn write_all_at(&self, offset: u64, buf: &[u8]) -> Result<(), IoError> {
        self.file.write_all_at(offset, buf)
    }
}

impl StoreFile for SimLock {
    #[inline]
    fn file_len(&self) -> Result<u64, IoError> {
        self.file.file_len()
    }

    #[inline]
    fn set_len(&self, new_len: u64) -> Result<(), IoError> {
        self.file.set_len(new_len)
    }

    #[inline]
    fn sync_data(&self) -> Result<(), IoError> {
        self.file.sync_data()
    }

    #[inline]
    fn sync_all(&self) -> Result<(), IoError> {
        self.file.sync_all()
    }
}

impl StoreLock for SimLock {}

impl Drop for SimLock {
    fn drop(&mut self) {
        let mut g = self.file.lock_inner();
        if self.file.epoch == g.epoch
            && g.locked_inodes.get(&self.file.inode_id) == Some(&self.lock_token)
        {
            g.locked_inodes.remove(&self.file.inode_id);
        }
    }
}
