//! `.dbsty/` ACID/MVCC embedded database engine (`DbEngine`), 6-phase crash recovery (P0–P5),
//! lock-free Snapshot Isolation (`ReadTx`), exclusive & optimistic transactions (`WriteTx`,
//! `OptimisticTx`), `.sty` flush/compaction, VLog GC, and deterministic `MaintenanceStepper`.

use alloc::boxed::Box;
use alloc::collections::btree_map::Entry;
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::ops::Bound;
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

use crate::formats::sty::{StyReadOptions, StyReader, StyWriteOptions, StyWriter};
use crate::host::{
    CachePadded, CancelToken, InlineExecutor, IoError, NeverCancel, ReadAt, StoreFile, StoreLock,
    StoreVfs, SyncLock, WriteAtByteWrite,
};
use crate::model::columnar::{
    BATCH_SIZE, BufferBacking, BufferBackingList, ColumnData, ColumnVector, LogicalType,
    OwnedBatch, Sbbf256, ScalarValue, StringView, VARIANT_EMPTY_METADATA, ValidityBitmap,
    VariantColumn, VariantMeta, VectorBatch,
};
use crate::model::write::FormatBatchWriter;

use super::btree::{
    CowBTreeStore, CowRoots, PageDomain, StoreFileReadAt, prefix_upper_bound, scan_prefix_from,
    seek_mvcc_from, verify_index_file,
};
use super::manifest::{
    CatalogState, ManifestLog, StySegmentMeta, VLogFileMeta, VersionEdit, bootstrap_current_file,
    read_superblock_quorum, write_superblock_slot,
};
use super::vlog::{
    VLogPtr, VLogWriter, compact_live_values, read_vlog_frame, scan_vlog_live_frames,
};
use super::wal::{
    BlockLogWriter, WalCommitBatch, WalOp, WalSegmentWriter, scan_block_log,
    scan_block_log_with_mode,
};
use super::wire::{
    AdvisoryLockFrame, DEFAULT_WAL_BLOCK_EXP, LOCK_MODE_EXCLUSIVE_WRITER, LeafValue, ROW_OP_DELETE,
    ROW_OP_PUT, RowLocator, STORAGE_TIER_STY_SEG, STORAGE_TIER_TOMBSTONE, STORAGE_TIER_VLOG_INLINE,
    SUPERBLOCK_FLAG_CLEAN_SHUTDOWN, SUPERBLOCK_FLAG_STRICT_DURABILITY, SuperblockSlot,
    decode_row_payload, derive_db_uuid, encode_mvcc_key, encode_pk_key, encode_row_payload,
    split_mvcc_key, try_reserve_exact_checked, xxh64_seed0,
};
use super::{
    CURRENT_FILE_NAME, ColumnSpec, CommitSeq, CompactStats, DbError, DbOptions, DbStatus,
    Durability, EngineState, LOCK_FILE_NAME, SegmentId, SegmentKind, TableDef, TableId,
    TableStatus, TxError, VerifyReport, parse_segment_name, seg_name_index, seg_name_manifest,
    seg_name_sty, seg_name_vlog, seg_name_wal,
};

type OptCheck<'a> = (CommitSeq, &'a BTreeSet<Vec<u8>>, &'a BTreeSet<TableId>);

const MAX_SNAPSHOTS: usize = 64;
const PIN_ACTIVE_BIT: u64 = 1u64 << 63;
const CONFLICT_RING_LEN: usize = 256;
const STATE_READY: u8 = 0;
const STATE_READ_ONLY: u8 = 1;
const STATE_IO_POISONED: u8 = 2;
const STATE_CLOSED: u8 = 3;

const fn u8_to_state(v: u8) -> EngineState {
    match v {
        STATE_READY => EngineState::Ready,
        STATE_READ_ONLY => EngineState::ReadOnly,
        STATE_IO_POISONED => EngineState::IoPoisoned,
        _ => EngineState::Closed,
    }
}
fn map_missing(name: &str, e: IoError) -> DbError {
    match e {
        IoError::NotFound => DbError::MissingLiveSegment(String::from(name)),
        other => DbError::from(other),
    }
}
fn add_signed(base: u64, delta: i64) -> u64 {
    if delta >= 0 {
        base.saturating_add(delta as u64)
    } else {
        base.saturating_sub(delta.unsigned_abs())
    }
}
fn write_lock_frame(
    lock: &dyn StoreLock,
    db_uuid: [u8; 16],
    nonce: u64,
    generation: u64,
    epoch: u64,
) -> Result<(), DbError> {
    AdvisoryLockFrame {
        lock_mode: LOCK_MODE_EXCLUSIVE_WRITER,
        db_uuid,
        holder_nonce: nonce,
        opened_generation: generation,
        logical_epoch: epoch,
    }
    .write_and_sync(lock)
}
fn open_ro_required(vfs: &dyn StoreVfs, name: &str) -> Result<Arc<dyn ReadAt>, DbError> {
    vfs.open_read_only(name)
        .map(Arc::from)
        .map_err(|e| map_missing(name, e))
}
fn open_rw_required(vfs: &dyn StoreVfs, name: &str) -> Result<Box<dyn StoreFile>, DbError> {
    vfs.open_file(name).map_err(|e| map_missing(name, e))
}
fn apply_catalog_edit(
    cat: &mut CatalogState,
    tables_mvcc: &mut BTreeMap<TableId, VersionedTable>,
    seq: CommitSeq,
    edit: VersionEdit,
) -> Result<(), DbError> {
    match &edit {
        VersionEdit::CreateTable(d) => {
            tables_mvcc.insert(
                d.table_id,
                VersionedTable {
                    def: d.clone(),
                    born_seq: seq,
                    dropped_seq: None,
                },
            );
        }
        VersionEdit::DropTable(t) => {
            if let Some(vt) = tables_mvcc.get_mut(t) {
                vt.dropped_seq = Some(seq);
            }
        }
        _ => {}
    }
    cat.apply_edit(edit)
}
fn open_sty(vfs: &dyn StoreVfs, id: SegmentId) -> Result<Arc<StyReader>, DbError> {
    let ra = open_ro_required(vfs, &seg_name_sty(id))?;
    Ok(Arc::new(StyReader::open(ra, &StyReadOptions::default())?))
}
fn row_from_batch(b: &VectorBatch<'_>, r: usize) -> Vec<ScalarValue> {
    b.columns
        .iter()
        .map(|c| c.slice_row_typed_scalar(r))
        .collect()
}
fn encode_leaf(
    op: u8,
    tier: u8,
    ord: u32,
    seg: SegmentId,
    ptr: Option<VLogPtr>,
) -> Result<Vec<u8>, DbError> {
    let mut enc = Vec::new();
    let locator = RowLocator {
        op_kind: op,
        storage_tier: tier,
        row_ordinal: ord,
        segment_id: seg,
    };
    LeafValue {
        locator,
        vlog_ptr: ptr,
    }
    .encode(&mut enc)?;
    Ok(enc)
}
fn leaf_sty(seg: SegmentId, ord: u32) -> Result<Vec<u8>, DbError> {
    encode_leaf(ROW_OP_PUT, STORAGE_TIER_STY_SEG, ord, seg, None)
}
fn leaf_vlog(ptr: VLogPtr) -> Result<Vec<u8>, DbError> {
    encode_leaf(
        ROW_OP_PUT,
        STORAGE_TIER_VLOG_INLINE,
        0,
        ptr.vlog_file_id,
        Some(ptr),
    )
}
fn leaf_tomb() -> Result<Vec<u8>, DbError> {
    encode_leaf(ROW_OP_DELETE, STORAGE_TIER_TOMBSTONE, 0, 0, None)
}
fn fetch_sty_rows(
    r: &StyReader,
    ords: &[u64],
    proj: &[usize],
    c: &dyn CancelToken,
) -> Result<OwnedBatch, DbError> {
    Ok(r.fetch_rows(ords, Some(proj), &StyReadOptions::default(), c)?)
}

// ============================================================================
// Lock-Free 64-Slot SnapshotTracker & Exclusive Writer Permit
// ============================================================================

struct SnapshotTracker {
    slots: [CachePadded<AtomicU64>; MAX_SNAPSHOTS],
}

impl SnapshotTracker {
    fn new() -> Self {
        Self {
            slots: core::array::from_fn(|_| CachePadded::new(AtomicU64::new(0))),
        }
    }
    fn pin(&self, pub_seq: &AtomicU64) -> Result<(usize, CommitSeq), DbError> {
        for (idx, slot) in self.slots.iter().enumerate() {
            if slot.load(Ordering::Relaxed) != 0 {
                continue;
            }
            let mut s = pub_seq.load(Ordering::Acquire);
            if slot
                .compare_exchange(0, PIN_ACTIVE_BIT | s, Ordering::SeqCst, Ordering::Relaxed)
                .is_ok()
            {
                loop {
                    let s2 = pub_seq.load(Ordering::Acquire);
                    if s2 == s {
                        return Ok((idx, s));
                    }
                    s = s2;
                    slot.store(PIN_ACTIVE_BIT | s, Ordering::SeqCst);
                }
            }
        }
        Err(DbError::InvalidArgument(
            "maximum 64 concurrent snapshots exceeded",
        ))
    }
    #[inline]
    fn unpin(&self, idx: usize) {
        self.slots[idx].store(0, Ordering::Release);
    }
    fn snapshot_stats(&self) -> (usize, Option<CommitSeq>) {
        let (mut cnt, mut min_s) = (0usize, None::<CommitSeq>);
        for slot in &self.slots {
            let v = slot.load(Ordering::Acquire);
            if (v & PIN_ACTIVE_BIT) != 0 {
                let s = v & !PIN_ACTIVE_BIT;
                cnt += 1;
                min_s = Some(min_s.map_or(s, |m| m.min(s)));
            }
        }
        (cnt, min_s)
    }
    #[inline]
    fn min_active_seq(&self) -> Option<CommitSeq> {
        self.snapshot_stats().1
    }
}

struct WritePermit<'a>(&'a AtomicBool);
impl<'a> WritePermit<'a> {
    fn acquire(flag: &'a AtomicBool) -> Self {
        while flag.load(Ordering::Relaxed)
            || flag
                .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_err()
        {
            core::hint::spin_loop();
        }
        Self(flag)
    }
}
impl Drop for WritePermit<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

// ============================================================================
// In-Memory MVCC Layers & Lock-Free PublishedView
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq)]
enum MemEntry {
    PutInline(Vec<u8>),
    PutVLog(VLogPtr),
    Delete,
}
impl MemEntry {
    fn est_bytes(&self) -> usize {
        match self {
            Self::PutInline(b) => b.len().saturating_add(24),
            Self::PutVLog(_) => 32,
            Self::Delete => 16,
        }
    }
}

#[derive(Debug, Clone)]
struct VersionedTable {
    def: TableDef,
    born_seq: CommitSeq,
    dropped_seq: Option<CommitSeq>,
}
impl VersionedTable {
    #[inline]
    fn visible_at(&self, seq: CommitSeq) -> bool {
        self.born_seq <= seq && self.dropped_seq.is_none_or(|d| seq < d)
    }
}

fn lookup_mem_layers<'a>(
    layers: &'a [Arc<BTreeMap<Vec<u8>, MemEntry>>],
    uk: &[u8],
    seq: CommitSeq,
) -> Option<(CommitSeq, &'a MemEntry)> {
    let mut probe = Vec::with_capacity(uk.len() + 8);
    encode_mvcc_key(uk, seq, &mut probe);
    let mut best: Option<(CommitSeq, &'a MemEntry)> = None;
    for layer in layers {
        if let Some((k, v)) = layer
            .range::<[u8], _>((Bound::Included(probe.as_slice()), Bound::Unbounded))
            .next()
            && let Ok((k_uk, k_seq)) = split_mvcc_key(k)
            && k_uk == uk
            && k_seq <= seq
            && best.is_none_or(|(bs, _)| k_seq > bs)
        {
            best = Some((k_seq, v));
        }
    }
    best
}

enum ResolvedLatest<'a> {
    Mem(&'a MemEntry),
    Leaf(LeafValue),
    Absent,
}

fn resolve_latest<'a>(
    layers: &'a [Arc<BTreeMap<Vec<u8>, MemEntry>>],
    idx: &dyn ReadAt,
    exp: u8,
    roots: CowRoots,
    uk: &[u8],
    seq: CommitSeq,
) -> Result<ResolvedLatest<'a>, DbError> {
    let m = lookup_mem_layers(layers, uk, seq);
    let b = if roots.pages[1] != 0 {
        seek_mvcc_from(idx, exp, roots.root(1), uk, seq)?
    } else {
        None
    };
    match (m, b) {
        (Some((ms, me)), Some((bs, _))) if ms >= bs => Ok(ResolvedLatest::Mem(me)),
        (Some((_, me)), None) => Ok(ResolvedLatest::Mem(me)),
        (_, Some((_, raw))) => Ok(ResolvedLatest::Leaf(LeafValue::decode(&raw)?)),
        (None, None) => Ok(ResolvedLatest::Absent),
    }
}

#[derive(Clone)]
enum RowSrc {
    Inline(Vec<u8>),
    VLog(VLogPtr),
    Sty(SegmentId, u32),
    Delete,
}
fn leaf_to_src(lv: LeafValue) -> Result<RowSrc, DbError> {
    if lv.locator.op_kind == ROW_OP_DELETE || lv.locator.storage_tier == STORAGE_TIER_TOMBSTONE {
        Ok(RowSrc::Delete)
    } else if lv.locator.storage_tier == STORAGE_TIER_STY_SEG {
        Ok(RowSrc::Sty(lv.locator.segment_id, lv.locator.row_ordinal))
    } else if lv.locator.storage_tier == STORAGE_TIER_VLOG_INLINE {
        Ok(RowSrc::VLog(
            lv.vlog_ptr
                .ok_or(DbError::CorruptIndex("missing VLogPtr"))?,
        ))
    } else {
        Err(DbError::CorruptIndex("unknown LeafValue tier"))
    }
}

struct PublishedView {
    roots: CowRoots,
    page_size_exp: u8,
    index_reader: Arc<dyn ReadAt>,
    mem_layers: Vec<Arc<BTreeMap<Vec<u8>, MemEntry>>>,
    tables: BTreeMap<TableId, VersionedTable>,
    segments: BTreeMap<SegmentId, StySegmentMeta>,
    sty_readers: BTreeMap<SegmentId, Arc<StyReader>>,
    vlog_readers: BTreeMap<SegmentId, Arc<dyn ReadAt>>,
}

impl PublishedView {
    fn table_by_name(&self, name: &str, seq: CommitSeq) -> Option<&TableDef> {
        self.tables
            .values()
            .find(|t| t.visible_at(seq) && t.def.name == name)
            .map(|t| &t.def)
    }
    fn visible_tables(&self, seq: CommitSeq) -> Vec<TableDef> {
        self.tables
            .values()
            .filter(|t| t.visible_at(seq))
            .map(|t| t.def.clone())
            .collect()
    }
    fn get_sty(&self, vfs: &dyn StoreVfs, id: SegmentId) -> Result<Arc<StyReader>, DbError> {
        self.sty_readers
            .get(&id)
            .cloned()
            .map_or_else(|| open_sty(vfs, id), Ok)
    }
    fn get_vlog(&self, vfs: &dyn StoreVfs, id: SegmentId) -> Result<Arc<dyn ReadAt>, DbError> {
        self.vlog_readers
            .get(&id)
            .cloned()
            .map_or_else(|| open_ro_required(vfs, &seg_name_vlog(id)), Ok)
    }
    fn decode_vlog_row(
        &self,
        vfs: &dyn StoreVfs,
        ptr: VLogPtr,
        uk: &[u8],
        cols: &[ColumnSpec],
    ) -> Result<Vec<ScalarValue>, DbError> {
        let (_, pay) = read_vlog_frame(
            self.get_vlog(vfs, ptr.vlog_file_id)?.as_ref(),
            ptr,
            Some(uk),
        )?;
        decode_row_payload(&pay, cols)
    }

    fn get_by_encoded_pk(
        &self,
        vfs: &dyn StoreVfs,
        cols: &[ColumnSpec],
        uk: &[u8],
        seq: CommitSeq,
    ) -> Result<Option<Vec<ScalarValue>>, DbError> {
        let src = match resolve_latest(
            &self.mem_layers,
            self.index_reader.as_ref(),
            self.page_size_exp,
            self.roots,
            uk,
            seq,
        )? {
            ResolvedLatest::Absent | ResolvedLatest::Mem(MemEntry::Delete) => return Ok(None),
            ResolvedLatest::Mem(MemEntry::PutInline(b)) => RowSrc::Inline(b.clone()),
            ResolvedLatest::Mem(MemEntry::PutVLog(p)) => RowSrc::VLog(*p),
            ResolvedLatest::Leaf(lv) => leaf_to_src(lv)?,
        };
        match src {
            RowSrc::Delete => Ok(None),
            RowSrc::Inline(b) => Ok(Some(decode_row_payload(&b, cols)?)),
            RowSrc::VLog(p) => Ok(Some(self.decode_vlog_row(vfs, p, uk, cols)?)),
            RowSrc::Sty(sid, ord) => {
                let proj: Vec<usize> = (0..cols.len()).collect();
                let b = fetch_sty_rows(
                    self.get_sty(vfs, sid)?.as_ref(),
                    &[u64::from(ord)],
                    &proj,
                    &NeverCancel,
                )?;
                if b.is_empty() {
                    return Err(DbError::CorruptIndex("RowLocator ordinal OOB"));
                }
                Ok(Some(row_from_batch(&b, 0)))
            }
        }
    }

    fn collect_visible_rows(
        &self,
        vfs: &dyn StoreVfs,
        def: &TableDef,
        read_seq: CommitSeq,
        projection: Option<&[usize]>,
        cancel: &dyn CancelToken,
    ) -> Result<Vec<Vec<ScalarValue>>, DbError> {
        if cancel.is_cancelled() {
            return Err(DbError::Cancelled);
        }
        let proj: Vec<usize> = match projection {
            Some(p) if p.iter().any(|&c| c >= def.columns.len()) => {
                return Err(DbError::InvalidArgument("projection OOB"));
            }
            Some(p) => p.to_vec(),
            None => (0..def.columns.len()).collect(),
        };
        let tid_pfx = def.table_id.to_be_bytes();
        let mut merged: BTreeMap<Vec<u8>, (CommitSeq, RowSrc)> = BTreeMap::new();
        let mut put_vis = |uk: &[u8], seq: CommitSeq, src: RowSrc| {
            if seq <= read_seq && merged.get(uk).is_none_or(|(s, _)| *s < seq) {
                merged.insert(uk.to_vec(), (seq, src));
            }
        };
        if self.roots.pages[1] != 0 {
            for (mk, val) in scan_prefix_from(
                self.index_reader.as_ref(),
                self.page_size_exp,
                self.roots.root(1),
                &tid_pfx,
            )? {
                if cancel.is_cancelled() {
                    return Err(DbError::Cancelled);
                }
                let (uk, seq) = split_mvcc_key(&mk)?;
                put_vis(uk, seq, leaf_to_src(LeafValue::decode(&val)?)?);
            }
        }
        let end = prefix_upper_bound(&tid_pfx);
        let hi = end.as_deref().map_or(Bound::Unbounded, Bound::Excluded);
        for layer in &self.mem_layers {
            for (mk, entry) in layer.range::<[u8], _>((Bound::Included(tid_pfx.as_slice()), hi)) {
                let (uk, seq) = split_mvcc_key(mk)?;
                let src = match entry {
                    MemEntry::PutInline(b) => RowSrc::Inline(b.clone()),
                    MemEntry::PutVLog(p) => RowSrc::VLog(*p),
                    MemEntry::Delete => RowSrc::Delete,
                };
                put_vis(uk, seq, src);
            }
        }
        let (mut sty_reqs, mut surviving) =
            (BTreeMap::<SegmentId, Vec<(usize, u64)>>::new(), Vec::new());
        for (uk, (_, src)) in merged {
            if matches!(src, RowSrc::Delete) {
                continue;
            }
            if let RowSrc::Sty(sid, ord) = src {
                sty_reqs
                    .entry(sid)
                    .or_default()
                    .push((surviving.len(), u64::from(ord)));
            }
            surviving.push((uk, src));
        }
        let mut rows: Vec<Option<Vec<ScalarValue>>> = vec![None; surviving.len()];
        for (sid, reqs) in sty_reqs {
            if cancel.is_cancelled() {
                return Err(DbError::Cancelled);
            }
            let ords: Vec<u64> = reqs.iter().map(|&(_, o)| o).collect();
            let b = fetch_sty_rows(self.get_sty(vfs, sid)?.as_ref(), &ords, &proj, cancel)?;
            for (bi, &(oi, _)) in reqs.iter().enumerate() {
                rows[oi] = Some(row_from_batch(&b, bi));
            }
        }
        for (i, (uk, src)) in surviving.into_iter().enumerate() {
            if cancel.is_cancelled() {
                return Err(DbError::Cancelled);
            }
            let full = match src {
                RowSrc::Sty(_, _) | RowSrc::Delete => continue,
                RowSrc::Inline(b) => decode_row_payload(&b, &def.columns)?,
                RowSrc::VLog(ptr) => self.decode_vlog_row(vfs, ptr, &uk, &def.columns)?,
            };
            rows[i] = Some(proj.iter().map(|&c| full[c].clone()).collect());
        }
        Ok(rows.into_iter().flatten().collect())
    }
}

// ============================================================================
// ConflictRing & MaintenanceStepper
// ============================================================================

struct ConflictEntry {
    commit_seq: CommitSeq,
    filter: Sbbf256,
    keys: Vec<Vec<u8>>,
    ddl_tables: Vec<TableId>,
}

struct ConflictRing {
    slots: Vec<Option<ConflictEntry>>,
    head: usize,
}

impl ConflictRing {
    fn new() -> Self {
        Self {
            slots: (0..CONFLICT_RING_LEN).map(|_| None).collect(),
            head: 0,
        }
    }
    fn record(&mut self, commit_seq: CommitSeq, keys: Vec<Vec<u8>>, ddl_tables: Vec<TableId>) {
        let mut filter = Sbbf256::with_ndv(keys.len().max(1));
        for k in &keys {
            filter.insert_hash(xxh64_seed0(k));
        }
        self.slots[self.head] = Some(ConflictEntry {
            commit_seq,
            filter,
            keys,
            ddl_tables,
        });
        self.head = (self.head + 1) % CONFLICT_RING_LEN;
    }
    fn has_conflict(
        &self,
        snap: CommitSeq,
        keys: &BTreeSet<Vec<u8>>,
        tables: &BTreeSet<TableId>,
    ) -> bool {
        self.slots.iter().flatten().any(|e| {
            e.commit_seq > snap
                && (e.ddl_tables.iter().any(|t| tables.contains(t))
                    || keys.iter().any(|k| {
                        e.filter.contains_hash(xxh64_seed0(k)) && e.keys.iter().any(|ek| ek == k)
                    }))
        })
    }
}

/// Deterministic byte-budgeted maintenance controller driving MemTable flushes, leveled `.sty`
/// compactions, CoW index checkpoints, VLog garbage collection, and retired-file cleanup.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MaintenanceStepper {
    credit_bytes: usize,
    total_steps: u64,
    total_budget_spent: u64,
}

impl MaintenanceStepper {
    /// Creates an idle [`MaintenanceStepper`] with zero accumulated byte credit.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            credit_bytes: 0,
            total_steps: 0,
            total_budget_spent: 0,
        }
    }
    /// Returns the unspent byte credit accumulated across small `step_maintenance` calls.
    #[inline]
    #[must_use]
    pub const fn credit_bytes(&self) -> usize {
        self.credit_bytes
    }
    /// Returns the cumulative number of maintenance steps executed.
    #[inline]
    #[must_use]
    pub const fn total_steps(&self) -> u64 {
        self.total_steps
    }
    /// Returns total byte budget processed across all maintenance calls.
    #[inline]
    #[must_use]
    pub const fn total_budget_spent(&self) -> u64 {
        self.total_budget_spent
    }
}

// ============================================================================
// WriterState & DbEngine
// ============================================================================

struct WriterState {
    _lock: Option<Box<dyn StoreLock>>,
    current_file: Option<Box<dyn StoreFile>>,
    current_slot: SuperblockSlot,
    manifest: Option<ManifestLog>,
    catalog: CatalogState,
    wal: Option<WalSegmentWriter>,
    active_vlog: Option<VLogWriter>,
    btree: CowBTreeStore,
    roots: CowRoots,
    index_allocated_pages: u64,
    next_file_id: SegmentId,
    live_rows: u64,
    mem_layers: Vec<Arc<BTreeMap<Vec<u8>, MemEntry>>>,
    mem_bytes: usize,
    tables_mvcc: BTreeMap<TableId, VersionedTable>,
    sty_readers: BTreeMap<SegmentId, Arc<StyReader>>,
    vlog_readers: BTreeMap<SegmentId, Arc<dyn ReadAt>>,
    conflict_ring: ConflictRing,
    stepper: MaintenanceStepper,
    live_wal_ids: BTreeSet<SegmentId>,
    pending_manifest_edits: Vec<VersionEdit>,
}

impl WriterState {
    fn from_core(
        slot: SuperblockSlot,
        catalog: CatalogState,
        btree: CowBTreeStore,
        roots: CowRoots,
        next_file_id: SegmentId,
        live_rows: u64,
    ) -> Self {
        Self {
            _lock: None,
            current_file: None,
            index_allocated_pages: slot.index_allocated_pages,
            current_slot: slot,
            manifest: None,
            catalog,
            wal: None,
            active_vlog: None,
            btree,
            roots,
            next_file_id,
            live_rows,
            mem_layers: Vec::new(),
            mem_bytes: 0,
            tables_mvcc: BTreeMap::new(),
            sty_readers: BTreeMap::new(),
            vlog_readers: BTreeMap::new(),
            conflict_ring: ConflictRing::new(),
            stepper: MaintenanceStepper::new(),
            live_wal_ids: BTreeSet::new(),
            pending_manifest_edits: Vec::new(),
        }
    }
    #[inline]
    fn alloc_file_id(&mut self) -> SegmentId {
        let id = self.next_file_id;
        self.next_file_id = self.next_file_id.saturating_add(1);
        id
    }
    fn has_write_conflict(
        &self,
        snap: CommitSeq,
        cur_pub: CommitSeq,
        keys: &BTreeSet<Vec<u8>>,
        tables: &BTreeSet<TableId>,
    ) -> Result<bool, DbError> {
        if cur_pub <= snap {
            return Ok(false);
        }
        if cur_pub - snap <= CONFLICT_RING_LEN as u64 {
            return Ok(self.conflict_ring.has_conflict(snap, keys, tables));
        }
        if tables.iter().any(|t| {
            self.tables_mvcc
                .get(t)
                .is_some_and(|vt| vt.born_seq > snap || vt.dropped_seq.is_some_and(|d| d > snap))
        }) {
            return Ok(true);
        }
        let idx_r = self.btree.reader_arc();
        for k in keys {
            if lookup_mem_layers(&self.mem_layers, k, cur_pub).is_some_and(|(s, _)| s > snap)
                || (self.roots.pages[1] != 0
                    && seek_mvcc_from(
                        idx_r.as_ref(),
                        self.btree.page_size_exp(),
                        self.roots.root(1),
                        k,
                        cur_pub,
                    )?
                    .is_some_and(|(s, _)| s > snap))
            {
                return Ok(true);
            }
        }
        Ok(false)
    }
    fn push_mem_layer(&mut self, layer: BTreeMap<Vec<u8>, MemEntry>, bytes: usize) {
        if layer.is_empty() {
            return;
        }
        self.mem_bytes = self.mem_bytes.saturating_add(bytes);
        self.mem_layers.push(Arc::new(layer));
        while self.mem_layers.len() >= 2 {
            let n = self.mem_layers.len();
            if self.mem_layers[n - 2].len() > self.mem_layers[n - 1].len().saturating_mul(2) {
                break;
            }
            let (top, prev) = (
                self.mem_layers.pop().unwrap(),
                self.mem_layers.pop().unwrap(),
            );
            let mut merged = (*prev).clone();
            for (k, v) in top.iter() {
                merged.insert(k.clone(), v.clone());
            }
            self.mem_layers.push(Arc::new(merged));
        }
    }
    fn build_published_view(&self) -> Arc<PublishedView> {
        Arc::new(PublishedView {
            roots: self.roots,
            page_size_exp: self.btree.page_size_exp(),
            index_reader: self.btree.reader_arc(),
            mem_layers: self.mem_layers.clone(),
            tables: self.tables_mvcc.clone(),
            segments: self.catalog.segments.clone(),
            sty_readers: self.sty_readers.clone(),
            vlog_readers: self.vlog_readers.clone(),
        })
    }
}

/// Embedded ACID/MVCC `.dbsty/` directory database engine over [`StoreVfs`].
pub struct DbEngine {
    vfs: Arc<dyn StoreVfs>,
    opts: DbOptions,
    state_flag: AtomicU8,
    published_commit_seq: AtomicU64,
    next_tx_id: AtomicU64,
    logical_clock: AtomicU64,
    write_busy: AtomicBool,
    snapshots: SnapshotTracker,
    published: SyncLock<Arc<PublishedView>>,
    writer: SyncLock<WriterState>,
}

impl DbEngine {
    /// Opens an existing `.dbsty/` database or bootstraps a new one if `opts.create_if_missing`.
    pub fn open(vfs: Arc<dyn StoreVfs>, opts: DbOptions) -> Result<Arc<Self>, DbError> {
        opts.validate()?;
        if opts.read_only {
            return Self::open_read_only(vfs, opts);
        }
        Self::open_impl(vfs, opts)
    }

    /// Opens an existing `.dbsty/` database strictly read-only without acquiring `LOCK` or
    /// mutating any files in the directory.
    pub fn open_read_only(
        vfs: Arc<dyn StoreVfs>,
        mut opts: DbOptions,
    ) -> Result<Arc<Self>, DbError> {
        opts.read_only = true;
        opts.create_if_missing = false;
        opts.validate()?;
        Self::open_impl(vfs, opts)
    }

    fn finish_open(
        vfs: Arc<dyn StoreVfs>,
        opts: DbOptions,
        ws: WriterState,
        published_seq: CommitSeq,
        next_tx_id: u64,
        clock: u64,
        state_flag: u8,
    ) -> Arc<Self> {
        let view = ws.build_published_view();
        Arc::new(Self {
            vfs,
            opts,
            state_flag: AtomicU8::new(state_flag),
            published_commit_seq: AtomicU64::new(published_seq),
            next_tx_id: AtomicU64::new(next_tx_id.max(1)),
            logical_clock: AtomicU64::new(clock),
            write_busy: AtomicBool::new(false),
            snapshots: SnapshotTracker::new(),
            published: SyncLock::new(view),
            writer: SyncLock::new(ws),
        })
    }

    fn open_impl(vfs: Arc<dyn StoreVfs>, opts: DbOptions) -> Result<Arc<Self>, DbError> {
        // P0: Acquire exclusive LOCK (RW only) and inventory directory.
        let lock = (!opts.read_only)
            .then(|| {
                vfs.try_lock_exclusive(LOCK_FILE_NAME).map_err(|e| match e {
                    IoError::WouldBlock => DbError::Locked,
                    other => DbError::from(other),
                })
            })
            .transpose()?;

        let mut dir_names = vfs.read_dir_names()?;
        dir_names.sort();
        if !dir_names.iter().any(|n| n == CURRENT_FILE_NAME) {
            if dir_names
                .iter()
                .any(|n| n != LOCK_FILE_NAME && parse_segment_name(n).is_some())
            {
                return Err(DbError::CorruptSuperblock(
                    "missing CURRENT in non-empty directory",
                ));
            }
            if opts.read_only || !opts.create_if_missing {
                return Err(DbError::NotFound(String::from(
                    "CURRENT superblock not found",
                )));
            }
            return Self::bootstrap_fresh(vfs, opts, lock.unwrap());
        }

        // P1: CURRENT dual-slot quorum & advisory lock metadata.
        let (current_file, slot) = if opts.read_only {
            (
                None,
                read_superblock_quorum(vfs.open_read_only(CURRENT_FILE_NAME)?.as_ref())?,
            )
        } else {
            let rw = vfs.open_file(CURRENT_FILE_NAME)?;
            let s = read_superblock_quorum(rw.as_ref())?;
            (Some(rw), s)
        };
        if let Some(ref l) = lock {
            let nonce = slot.generation.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ opts.init_seed;
            write_lock_frame(
                l.as_ref(),
                slot.db_uuid,
                nonce,
                slot.generation,
                slot.logical_clock_watermark,
            )?;
        }

        // P2: Verify CoW B+Tree INDEX roots and truncate uncheckpointed tail (CP-07).
        let roots = CowRoots {
            pages: slot.root_pages,
            crcs: slot.root_crcs,
        };
        let idx_name = seg_name_index(slot.index_file_id);
        let (idx_r, idx_w) = if opts.read_only {
            (open_ro_required(vfs.as_ref(), &idx_name)?, None)
        } else {
            let wf: Arc<dyn StoreFile> = Arc::from(open_rw_required(vfs.as_ref(), &idx_name)?);
            (
                Arc::new(StoreFileReadAt(Arc::clone(&wf))) as Arc<dyn ReadAt>,
                Some(wf),
            )
        };
        let btree = CowBTreeStore::open_verified(
            idx_r,
            idx_w,
            slot.page_size_exp,
            slot.index_allocated_pages,
            roots,
        )?;

        // P3: Replay MANIFEST snapshot + deltas strictly at CURRENT checkpoint (CP-05/CP-06)
        // and verify live .sty / .vlg files.
        let replay = ManifestLog::open_at_checkpoint(
            vfs.as_ref(),
            slot.active_manifest_id,
            slot.active_manifest_valid_len,
            slot.active_manifest_crc32c_masked,
            opts.read_only,
        )?;
        let (mut catalog, manifest_log) = (replay.state, replay.log);
        let mut pending_manifest_edits = Vec::new();
        let mut sty_readers = BTreeMap::new();
        for &sid in catalog.segments.keys() {
            sty_readers.insert(sid, open_sty(vfs.as_ref(), sid)?);
        }
        let (mut vlog_readers, mut active_vlog) = (BTreeMap::new(), None);
        let max_vid = catalog.vlogs.keys().next_back().copied();
        for &vid in catalog.vlogs.keys() {
            let name = seg_name_vlog(vid);
            if !opts.read_only && max_vid == Some(vid) {
                let f = open_rw_required(vfs.as_ref(), &name)?;
                truncate_torn_vlog_tail(f.as_ref())?;
                active_vlog = Some(VLogWriter::open_append(f, vid)?);
            }
            vlog_readers.insert(vid, open_ro_required(vfs.as_ref(), &name)?);
        }
        let mut tables_mvcc: BTreeMap<TableId, VersionedTable> = catalog
            .tables
            .iter()
            .map(|(&tid, d)| {
                (
                    tid,
                    VersionedTable {
                        def: d.clone(),
                        born_seq: 0,
                        dropped_seq: None,
                    },
                )
            })
            .collect();

        // P4: Scan & redo WAL segments (`>= min_live_wal_id`) in ascending ID order.
        let min_wal = slot.min_live_wal_id.max(catalog.min_live_wal_id);
        let mut wal_ids: Vec<SegmentId> = dir_names
            .iter()
            .filter_map(|n| match parse_segment_name(n) {
                Some((SegmentKind::Wal, id)) if id >= min_wal => Some(id),
                _ => None,
            })
            .collect();
        wal_ids.sort_unstable();
        wal_ids.dedup();
        if !wal_ids.contains(&min_wal) {
            return Err(DbError::MissingLiveSegment(seg_name_wal(min_wal)));
        }
        let strict_durability = (slot.state_flags & SUPERBLOCK_FLAG_STRICT_DURABILITY) != 0;
        let (mut pub_seq, mut next_tx_id, mut live_rows) =
            (slot.checkpoint_commit_seq, slot.next_tx_id, slot.live_rows);
        let (mut redo_map, mut redo_bytes, mut newest_wal_len) = (BTreeMap::new(), 0usize, 0u64);
        for (idx, &wid) in wal_ids.iter().enumerate() {
            let is_newest = idx + 1 == wal_ids.len();
            let wname = seg_name_wal(wid);
            let scan = scan_block_log_with_mode(
                vfs.open_read_only(&wname)?.as_ref(),
                wid,
                is_newest,
                !is_newest || strict_durability,
            )?;
            if is_newest {
                newest_wal_len = scan.valid_len;
                if scan.had_torn_tail && !opts.read_only {
                    BlockLogWriter::open_append(vfs.open_file(&wname)?, wid, scan.valid_len)?
                        .truncate_to(scan.valid_len)?;
                }
            }
            for (payload, _) in scan.records {
                let batch = WalCommitBatch::decode(&payload)?;
                next_tx_id = next_tx_id.max(batch.tx_id.saturating_add(1));
                if batch.commit_seq <= slot.checkpoint_commit_seq {
                    continue;
                }
                if batch.commit_seq
                    != pub_seq
                        .checked_add(1)
                        .ok_or(DbError::CorruptWalInterior("seq ovf"))?
                {
                    return Err(DbError::CorruptWalInterior(
                        "non-contiguous commit_seq in WAL",
                    ));
                }
                let mut push_redo = |uk: &[u8], entry: MemEntry, delta: i64| {
                    let mut mk = Vec::with_capacity(uk.len() + 8);
                    encode_mvcc_key(uk, batch.commit_seq, &mut mk);
                    redo_bytes = redo_bytes.saturating_add(mk.len() + entry.est_bytes());
                    redo_map.insert(mk, entry);
                    live_rows = add_signed(live_rows, delta);
                };
                for op in batch.ops {
                    match op {
                        WalOp::CreateTable(def) if catalog.tables.contains_key(&def.table_id) => {
                            tables_mvcc.insert(
                                def.table_id,
                                VersionedTable {
                                    def,
                                    born_seq: batch.commit_seq,
                                    dropped_seq: None,
                                },
                            );
                        }
                        WalOp::CreateTable(def) => {
                            pending_manifest_edits.push(VersionEdit::CreateTable(def.clone()));
                            apply_catalog_edit(
                                &mut catalog,
                                &mut tables_mvcc,
                                batch.commit_seq,
                                VersionEdit::CreateTable(def),
                            )?;
                        }
                        WalOp::DropTable(tid) => {
                            pending_manifest_edits.push(VersionEdit::DropTable(tid));
                            apply_catalog_edit(
                                &mut catalog,
                                &mut tables_mvcc,
                                batch.commit_seq,
                                VersionEdit::DropTable(tid),
                            )?;
                        }
                        WalOp::PutInline {
                            user_key,
                            row_bytes,
                            ..
                        } => push_redo(&user_key, MemEntry::PutInline(row_bytes), 1),
                        WalOp::PutVLogPtr { user_key, ptr, .. } => {
                            let vid = ptr.vlog_file_id;
                            let vf = match vlog_readers.get(&vid) {
                                Some(r) => Arc::clone(r),
                                None => {
                                    let name = seg_name_vlog(vid);
                                    if !opts.read_only {
                                        let rw = open_rw_required(vfs.as_ref(), &name)?;
                                        truncate_torn_vlog_tail(rw.as_ref())?;
                                    }
                                    let ra = open_ro_required(vfs.as_ref(), &name)?;
                                    let meta = VLogFileMeta {
                                        vlog_id: vid,
                                        total_bytes: ra.len(),
                                        dead_bytes: 0,
                                    };
                                    vlog_readers.insert(vid, Arc::clone(&ra));
                                    if let Entry::Vacant(e) = catalog.vlogs.entry(vid) {
                                        e.insert(meta);
                                        pending_manifest_edits.push(VersionEdit::AddVLog(meta));
                                    }
                                    ra
                                }
                            };
                            let _ = read_vlog_frame(vf.as_ref(), ptr, Some(&user_key))?;
                            push_redo(&user_key, MemEntry::PutVLog(ptr), 1);
                        }
                        WalOp::DeleteKey { user_key, .. } => {
                            push_redo(&user_key, MemEntry::Delete, -1)
                        }
                    }
                }
                pub_seq = batch.commit_seq;
            }
        }
        let wal_writer = if opts.read_only {
            None
        } else {
            let newest = *wal_ids.last().unwrap();
            let f = vfs.open_file(&seg_name_wal(newest))?;
            Some(WalSegmentWriter::from_block_writer(
                BlockLogWriter::open_append(f, newest, newest_wal_len)?,
            ))
        };

        // P5: Advance next_file_id and sweep unreferenced orphan/retired files.
        let max_dir_id = dir_names
            .iter()
            .filter_map(|n| parse_segment_name(n).map(|(_, id)| id))
            .max()
            .unwrap_or(0);
        let next_file_id = slot.next_file_id.max(max_dir_id.saturating_add(1));
        let live_wal_ids: BTreeSet<SegmentId> = wal_ids.into_iter().collect();
        if !opts.read_only {
            let live_files = build_live_file_set(&slot, &catalog, &live_wal_ids, false);
            let mut removed = false;
            for name in &dir_names {
                if parse_segment_name(name).is_some() && !live_files.contains(name) {
                    removed |= remove_ignore_not_found(vfs.as_ref(), name)?;
                }
            }
            if !catalog.retired_files.is_empty() {
                catalog.retired_files.clear();
                pending_manifest_edits.push(VersionEdit::ClearRetiredBefore(u64::MAX));
            }
            if removed {
                vfs.sync_dir()?;
            }
        }

        let mut ws = WriterState::from_core(slot, catalog, btree, roots, next_file_id, live_rows);
        (ws._lock, ws.current_file, ws.manifest) = (lock, current_file, manifest_log);
        (ws.wal, ws.active_vlog, ws.live_wal_ids) = (wal_writer, active_vlog, live_wal_ids);
        (ws.tables_mvcc, ws.sty_readers, ws.vlog_readers) =
            (tables_mvcc, sty_readers, vlog_readers);
        ws.pending_manifest_edits = pending_manifest_edits;
        ws.push_mem_layer(redo_map, redo_bytes);
        let state = if opts.read_only {
            STATE_READ_ONLY
        } else {
            STATE_READY
        };
        Ok(Self::finish_open(
            vfs,
            opts,
            ws,
            pub_seq,
            next_tx_id,
            slot.logical_clock_watermark,
            state,
        ))
    }

    fn bootstrap_fresh(
        vfs: Arc<dyn StoreVfs>,
        opts: DbOptions,
        lock: Box<dyn StoreLock>,
    ) -> Result<Arc<Self>, DbError> {
        let db_uuid = derive_db_uuid(opts.init_seed);
        let (mid, iid, wid, next_id) = (1u64, 2u64, 3u64, 4u64);
        let init_cat = CatalogState {
            next_table_id: 1,
            min_live_wal_id: wid,
            ..CatalogState::default()
        };
        let (mlog, mlen, mcrc) = ManifestLog::bootstrap(vfs.as_ref(), mid, &init_cat)?;
        let idx_f: Arc<dyn StoreFile> = Arc::from(vfs.create_file(&seg_name_index(iid))?);
        let idx_r: Arc<dyn ReadAt> = Arc::new(StoreFileReadAt(Arc::clone(&idx_f)));
        let (btree, roots, alloc_pages) =
            CowBTreeStore::bootstrap(idx_f, idx_r, opts.page_size_exp)?;
        vfs.sync_dir()?;
        let wal = WalSegmentWriter::create_synced(vfs.as_ref(), wid)?;
        let flags = if opts.durability == Durability::Immediate {
            SUPERBLOCK_FLAG_STRICT_DURABILITY
        } else {
            0
        };
        let slot = SuperblockSlot {
            slot_index: 0,
            state_flags: flags,
            page_size_exp: opts.page_size_exp,
            wal_block_exp: DEFAULT_WAL_BLOCK_EXP,
            generation: 1,
            db_uuid,
            checkpoint_commit_seq: 0,
            next_tx_id: 1,
            next_file_id: next_id,
            active_manifest_id: mid,
            active_manifest_valid_len: mlen,
            active_manifest_crc32c_masked: mcrc,
            min_live_wal_id: wid,
            index_file_id: iid,
            index_allocated_pages: alloc_pages,
            root_pages: roots.pages,
            root_crcs: roots.crcs,
            logical_clock_watermark: 0,
            live_rows: 0,
        };
        let cur = bootstrap_current_file(vfs.as_ref(), &slot)?;
        write_lock_frame(
            lock.as_ref(),
            db_uuid,
            opts.init_seed ^ 0x4442_5354_5901_0001,
            1,
            0,
        )?;
        let mut ws = WriterState::from_core(slot, init_cat, btree, roots, next_id, 0);
        (ws._lock, ws.current_file, ws.manifest, ws.wal) =
            (Some(lock), Some(cur), Some(mlog), Some(wal));
        ws.live_wal_ids.insert(wid);
        Ok(Self::finish_open(vfs, opts, ws, 0, 1, 0, STATE_READY))
    }

    /// Returns the current lifecycle state of this engine.
    #[inline]
    #[must_use]
    pub fn state(&self) -> EngineState {
        u8_to_state(self.state_flag.load(Ordering::Acquire))
    }

    #[inline]
    fn poison_io(&self) {
        self.state_flag.store(STATE_IO_POISONED, Ordering::Release);
    }

    fn check_writable(&self) -> Result<(), TxError> {
        match self.state() {
            EngineState::Ready => Ok(()),
            EngineState::ReadOnly => Err(TxError::ReadOnly),
            EngineState::IoPoisoned => Err(TxError::IoPoisoned),
            EngineState::Closed => Err(TxError::Db(DbError::InvalidArgument("database is closed"))),
        }
    }
    fn check_readable(&self) -> Result<(), DbError> {
        match self.state() {
            EngineState::Ready | EngineState::ReadOnly => Ok(()),
            EngineState::IoPoisoned => Err(DbError::IoPoisoned),
            EngineState::Closed => Err(DbError::InvalidArgument("database is closed")),
        }
    }
    fn guard_sync(&self, res: Result<(), DbError>) -> Result<(), DbError> {
        if res.is_err() {
            self.poison_io();
            return Err(DbError::IoPoisoned);
        }
        Ok(())
    }
    fn guard_write<T>(&self, res: Result<T, DbError>) -> Result<T, DbError> {
        match res {
            Ok(v) => Ok(v),
            Err(DbError::Io(IoError::Detached)) => {
                self.poison_io();
                Err(DbError::IoPoisoned)
            }
            Err(e) => Err(e),
        }
    }

    /// Returns all currently live tables in the catalog.
    #[must_use]
    pub fn list_tables(&self) -> Vec<TableDef> {
        self.published
            .with(|v| Arc::clone(v))
            .visible_tables(self.published_commit_seq.load(Ordering::Acquire))
    }
    /// Looks up a currently live table schema by name.
    #[must_use]
    pub fn table_def(&self, name: &str) -> Option<TableDef> {
        self.published
            .with(|v| Arc::clone(v))
            .table_by_name(name, self.published_commit_seq.load(Ordering::Acquire))
            .cloned()
    }
    /// Advances the monotonic logical clock watermark (`max(current, watermark)`).
    pub fn advance_logical_clock(&self, watermark: u64) -> u64 {
        let mut cur = self.logical_clock.load(Ordering::Acquire);
        while watermark > cur {
            match self.logical_clock.compare_exchange_weak(
                cur,
                watermark,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return watermark,
                Err(a) => cur = a,
            }
        }
        cur
    }

    /// Begins a lock-free Snapshot Isolation read transaction pinned in `SnapshotTracker`.
    pub fn begin_read(self: &Arc<Self>) -> Result<ReadTx, DbError> {
        self.check_readable()?;
        let (slot_idx, read_seq) = self.snapshots.pin(&self.published_commit_seq)?;
        let view = self.published.with(|v| Arc::clone(v));
        Ok(ReadTx {
            engine: Arc::clone(self),
            slot_idx,
            read_seq,
            view,
        })
    }
    /// Begins an exclusive read-write transaction (RYOW + savepoints + conflict-free commit).
    pub fn begin_write(self: &Arc<Self>) -> Result<WriteTx<'_>, TxError> {
        self.check_writable()?;
        let permit = WritePermit::acquire(&self.write_busy);
        self.check_writable()?;
        let read_seq = self.published_commit_seq.load(Ordering::Acquire);
        let view = self.published.with(|v| Arc::clone(v));
        Ok(WriteTx {
            engine: self,
            _permit: permit,
            read_seq,
            view,
            overlay: TxOverlay::new(),
        })
    }
    /// Begins an optimistic Snapshot Isolation transaction with First-Committer-Wins detection.
    pub fn begin_optimistic_tx(self: &Arc<Self>) -> Result<OptimisticTx, TxError> {
        self.check_writable()?;
        let (slot_idx, read_seq) = self.snapshots.pin(&self.published_commit_seq)?;
        let view = self.published.with(|v| Arc::clone(v));
        Ok(OptimisticTx {
            engine: Arc::clone(self),
            slot_idx: Some(slot_idx),
            read_seq,
            view,
            overlay: TxOverlay::new(),
        })
    }

    fn gc_params(&self) -> (CommitSeq, CommitSeq, bool) {
        let pub_seq = self.published_commit_seq.load(Ordering::Acquire);
        let min_s = self.snapshots.min_active_seq();
        let cap = min_s.unwrap_or_else(|| pub_seq.saturating_add(1));
        let gc_h = if self.opts.history_retention_seq > 0 {
            cap.min(self.opts.history_retention_seq)
        } else {
            cap
        };
        (
            pub_seq,
            gc_h,
            min_s.is_none() && self.opts.history_retention_seq == 0,
        )
    }

    fn with_write_permit<R>(
        &self,
        f: impl FnOnce(&mut WriterState) -> Result<R, DbError>,
    ) -> Result<R, DbError> {
        self.check_writable().map_err(tx_err_to_db)?;
        let _p = WritePermit::acquire(&self.write_busy);
        self.check_writable().map_err(tx_err_to_db)?;
        self.writer.with(f)
    }

    /// Steps deterministic background maintenance within `byte_budget`.
    pub fn step_maintenance(&self, byte_budget: usize) -> Result<CompactStats, DbError> {
        self.with_write_permit(|ws| self.step_maintenance_inner(ws, byte_budget))
    }

    fn step_maintenance_inner(
        &self,
        ws: &mut WriterState,
        byte_budget: usize,
    ) -> Result<CompactStats, DbError> {
        const COST: usize = 4096;
        ws.stepper.credit_bytes = ws.stepper.credit_bytes.saturating_add(byte_budget);
        ws.stepper.total_steps = ws.stepper.total_steps.saturating_add(1);
        ws.stepper.total_budget_spent = ws
            .stepper
            .total_budget_spent
            .saturating_add(byte_budget as u64);
        let (pub_seq, gc_h, elide) = self.gc_params();
        let mut stats = CompactStats::default();
        let wlen = ws.wal.as_ref().map_or(0, WalSegmentWriter::len);
        let need_flush = !ws.mem_layers.is_empty()
            && (ws.mem_bytes >= self.opts.memtable_flush_bytes
                || (self.opts.wal_checkpoint_bytes > 0 && wlen >= self.opts.wal_checkpoint_bytes));
        if need_flush && ws.stepper.credit_bytes >= COST {
            ws.stepper.credit_bytes -= COST;
            merge_stats(&mut stats, &self.flush_locked_inner(ws, pub_seq, gc_h)?);
        }
        if self.find_compaction_candidate(&ws.catalog).is_some() && ws.stepper.credit_bytes >= COST
        {
            ws.stepper.credit_bytes -= COST;
            merge_stats(
                &mut stats,
                &self.compact_table_inner(ws, false, pub_seq, gc_h, elide)?,
            );
        }
        let need_vlog = ws
            .catalog
            .vlogs
            .values()
            .any(|v| v.total_bytes > 0 && v.dead_bytes.saturating_mul(2) >= v.total_bytes);
        if need_vlog && ws.stepper.credit_bytes >= COST {
            ws.stepper.credit_bytes -= COST;
            merge_stats(
                &mut stats,
                &self.gc_vlogs_inner(ws, false, pub_seq, gc_h, elide)?,
            );
        }
        stats.unlinked_files = stats
            .unlinked_files
            .saturating_add(self.unlink_retired_inner(ws, gc_h)?);
        Ok(stats)
    }

    /// Flushes MemTable entries into sorted immutable `SEG-*.sty` segments, updates `CowBTreeStore`,
    /// rolls the WAL, and atomically advances `CURRENT`.
    pub fn flush_and_checkpoint(&self) -> Result<CompactStats, DbError> {
        self.with_write_permit(|ws| {
            let (pub_seq, gc_h, _) = self.gc_params();
            self.flush_locked_inner(ws, pub_seq, gc_h)
        })
    }

    /// Flushes MemTable, compacts all `.sty` segments per table, compacts eligible `VLOG` files,
    /// drains `PendingFree`, and unlinks retired files.
    pub fn compact_all(&self) -> Result<CompactStats, DbError> {
        self.with_write_permit(|ws| {
            let (pub_seq, gc_h, elide) = self.gc_params();
            let mut total = self.flush_locked_inner(ws, pub_seq, gc_h)?;
            loop {
                let s = self.compact_table_inner(ws, true, pub_seq, gc_h, elide)?;
                if s.merged_segments == 0 {
                    break;
                }
                merge_stats(&mut total, &s);
            }
            merge_stats(
                &mut total,
                &self.gc_vlogs_inner(ws, true, pub_seq, gc_h, elide)?,
            );
            if ws.roots.pages[4] != 0 {
                let r = self.apply_cow_and_flip(ws, &[], &[], pub_seq, gc_h, None)?;
                total.reclaimed_pages = total.reclaimed_pages.saturating_add(r);
            }
            total.unlinked_files = total
                .unlinked_files
                .saturating_add(self.unlink_retired_inner(ws, gc_h)?);
            Ok(total)
        })
    }

    /// Performs a full CRC32C and structural integrity audit across `CURRENT`, `MANIFEST`,
    /// `INDEX`, `VLOG`, `SEG-*.sty`, and `WAL` files.
    pub fn verify(&self) -> Result<VerifyReport, DbError> {
        let vfs = self.vfs.as_ref();
        let slot = read_superblock_quorum(vfs.open_read_only(CURRENT_FILE_NAME)?.as_ref())?;
        let replay = ManifestLog::open_at_checkpoint(
            vfs,
            slot.active_manifest_id,
            slot.active_manifest_valid_len,
            slot.active_manifest_crc32c_masked,
            true,
        )?;
        let mut cat = replay.state;
        let idx_ro = open_ro_required(vfs, &seg_name_index(slot.index_file_id))?;
        let roots = CowRoots {
            pages: slot.root_pages,
            crcs: slot.root_crcs,
        };
        let (reach, pend, free) = verify_index_file(
            idx_ro.as_ref(),
            slot.page_size_exp,
            roots,
            slot.index_allocated_pages,
        )?;
        let min_wal = slot.min_live_wal_id.max(cat.min_live_wal_id);
        let mut dir_names = vfs.read_dir_names()?;
        dir_names.sort();
        let mut wal_ids: Vec<SegmentId> = dir_names
            .iter()
            .filter_map(|n| match parse_segment_name(n) {
                Some((SegmentKind::Wal, id)) if id >= min_wal => Some(id),
                _ => None,
            })
            .collect();
        wal_ids.sort_unstable();
        wal_ids.dedup();
        let mut live_wals = BTreeSet::new();
        for &id in &wal_ids {
            let name = seg_name_wal(id);
            let scan = scan_block_log(vfs.open_read_only(&name)?.as_ref(), id, false)?;
            for (payload, _) in scan.records {
                let batch = WalCommitBatch::decode(&payload)?;
                if batch.commit_seq <= slot.checkpoint_commit_seq {
                    continue;
                }
                for op in batch.ops {
                    match op {
                        WalOp::CreateTable(def) if !cat.tables.contains_key(&def.table_id) => {
                            cat.apply_edit(VersionEdit::CreateTable(def))?;
                        }
                        WalOp::DropTable(tid) => {
                            cat.apply_edit(VersionEdit::DropTable(tid))?;
                        }
                        WalOp::PutVLogPtr { ptr, .. } => {
                            let vid = ptr.vlog_file_id;
                            if let Entry::Vacant(e) = cat.vlogs.entry(vid) {
                                let ra = open_ro_required(vfs, &seg_name_vlog(vid))?;
                                e.insert(VLogFileMeta {
                                    vlog_id: vid,
                                    total_bytes: ra.len(),
                                    dead_bytes: 0,
                                });
                            }
                        }
                        _ => {}
                    }
                }
            }
            live_wals.insert(id);
        }
        for &sid in cat.segments.keys() {
            open_sty(vfs, sid)?.validate(&InlineExecutor, &NeverCancel)?;
        }
        for &vid in cat.vlogs.keys() {
            let _ =
                scan_vlog_live_frames(open_ro_required(vfs, &seg_name_vlog(vid))?.as_ref(), vid)?;
        }
        let known = build_live_file_set(&slot, &cat, &live_wals, true);
        if dir_names
            .iter()
            .any(|n| parse_segment_name(n).is_some() && !known.contains(n))
        {
            return Err(DbError::CorruptManifest(
                "unreferenced orphan file during verify",
            ));
        }
        Ok(VerifyReport {
            generation: slot.generation,
            verified_sty_segments: cat.segments.len(),
            verified_vlog_segments: cat.vlogs.len(),
            verified_index_pages: reach + pend,
            free_index_pages: free,
            live_tables: cat.tables.len(),
        })
    }

    /// Returns a point-in-time diagnostic [`DbStatus`] snapshot.
    #[must_use]
    pub fn status(&self) -> DbStatus {
        let (state, pub_seq) = (
            self.state(),
            self.published_commit_seq.load(Ordering::Acquire),
        );
        let (active_snapshots, min_active_snapshot_seq) = self.snapshots.snapshot_stats();
        self.writer.with(|ws| {
            let tables = ws
                .catalog
                .tables
                .values()
                .map(|def| {
                    let segs = ws
                        .catalog
                        .segments
                        .values()
                        .filter(|s| s.table_id == def.table_id);
                    let (cnt, rows) = segs.fold((0usize, 0u64), |(c, r), s| {
                        (c + 1, r.saturating_add(s.row_count))
                    });
                    TableStatus {
                        def: def.clone(),
                        segment_count: cnt,
                        row_count_estimate: rows,
                    }
                })
                .collect();
            DbStatus {
                db_uuid: ws.current_slot.db_uuid,
                state,
                generation: ws.current_slot.generation,
                checkpoint_commit_seq: ws.current_slot.checkpoint_commit_seq,
                published_commit_seq: pub_seq,
                active_snapshots,
                min_active_snapshot_seq,
                live_rows_estimate: ws.live_rows,
                tables,
                live_sty_segments: ws.catalog.segments.len(),
                live_wal_segments: ws.live_wal_ids.len(),
                live_vlog_segments: ws.catalog.vlogs.len(),
                index_allocated_pages: ws.index_allocated_pages,
                vlog_total_bytes: ws.catalog.vlogs.values().map(|v| v.total_bytes).sum(),
                vlog_dead_bytes: ws.catalog.vlogs.values().map(|v| v.dead_bytes).sum(),
            }
        })
    }

    /// Cleanly flushes pending state, writes a `CLEAN_SHUTDOWN` superblock slot, unlinks
    /// retired files, releases `LOCK`, and transitions to [`EngineState::Closed`].
    pub fn close(&self) -> Result<(), DbError> {
        match self.state() {
            EngineState::Closed => return Ok(()),
            EngineState::ReadOnly => {
                self.state_flag.store(STATE_CLOSED, Ordering::Release);
                return Ok(());
            }
            EngineState::IoPoisoned => return Err(DbError::IoPoisoned),
            EngineState::Ready => {}
        }
        let _p = WritePermit::acquire(&self.write_busy);
        if self.state() != EngineState::Ready {
            return if self.state() == EngineState::Closed {
                Ok(())
            } else {
                Err(DbError::IoPoisoned)
            };
        }
        self.writer.with(|ws| -> Result<(), DbError> {
            let (pub_seq, gc_h, _) = self.gc_params();
            let _ = self.flush_locked_inner(ws, pub_seq, gc_h)?;
            if ws.roots.pages[4] != 0 {
                let _ = self.apply_cow_and_flip(ws, &[], &[], pub_seq, gc_h, None)?;
            }
            let _ = self.unlink_retired_inner(ws, gc_h)?;
            self.persist_superblock_flip(ws, &[], ws.roots, ws.index_allocated_pages, None, true)?;
            ws._lock = None;
            Ok(())
        })?;
        self.state_flag.store(STATE_CLOSED, Ordering::Release);
        Ok(())
    }

    // ---- Shared Law-3 Superblock Flip, Commit & Maintenance Internals ----

    fn persist_superblock_flip(
        &self,
        ws: &mut WriterState,
        edits: &[VersionEdit],
        new_roots: CowRoots,
        new_alloc: u64,
        ckpt: Option<(CommitSeq, SegmentId)>,
        clean: bool,
    ) -> Result<(), DbError> {
        let mlog = ws
            .manifest
            .as_mut()
            .ok_or(DbError::CorruptManifest("missing ManifestLog"))?;
        let mut all_edits = Vec::with_capacity(ws.pending_manifest_edits.len() + edits.len());
        all_edits.extend_from_slice(&ws.pending_manifest_edits);
        all_edits.extend_from_slice(edits);
        let (mlen, mcrc) = self.guard_write(mlog.append_edits(&all_edits))?;
        self.guard_sync(mlog.sync_data())?;
        let mid = mlog.manifest_id();
        let mut next = ws.current_slot;
        next.slot_index = next.next_slot_index();
        next.generation = next
            .generation
            .checked_add(1)
            .ok_or(DbError::CorruptSuperblock("gen ovf"))?;
        if clean {
            next.state_flags |= SUPERBLOCK_FLAG_CLEAN_SHUTDOWN;
        } else {
            next.state_flags &= !SUPERBLOCK_FLAG_CLEAN_SHUTDOWN;
        }
        if let Some((s, w)) = ckpt {
            (next.checkpoint_commit_seq, next.min_live_wal_id) = (s, w);
        }
        next.next_tx_id = self.next_tx_id.load(Ordering::Acquire);
        next.next_file_id = ws.next_file_id;
        next.active_manifest_id = mid;
        next.active_manifest_valid_len = mlen;
        next.active_manifest_crc32c_masked = mcrc;
        next.index_allocated_pages = new_alloc;
        (next.root_pages, next.root_crcs) = (new_roots.pages, new_roots.crcs);
        next.logical_clock_watermark = self.logical_clock.load(Ordering::Acquire);
        next.live_rows = ws.live_rows;

        let cur = ws
            .current_file
            .as_ref()
            .ok_or(DbError::InvalidArgument("missing CURRENT"))?;
        self.guard_write(write_superblock_slot(cur.as_ref(), &next))?;
        self.guard_sync(cur.sync_data().map_err(DbError::from))?;
        ws.btree.on_superblock_synced();
        ws.pending_manifest_edits.clear();
        for e in edits {
            ws.catalog.apply_edit(e.clone())?;
        }
        (ws.roots, ws.index_allocated_pages, ws.current_slot) = (new_roots, new_alloc, next);
        Ok(())
    }

    fn apply_cow_and_flip(
        &self,
        ws: &mut WriterState,
        pk_ops: &[(Vec<u8>, Option<Vec<u8>>)],
        edits: &[VersionEdit],
        pub_seq: CommitSeq,
        gc_h: CommitSeq,
        ckpt: Option<(CommitSeq, SegmentId)>,
    ) -> Result<u64, DbError> {
        let res = ws.btree.apply_batch(
            ws.roots,
            ws.index_allocated_pages,
            PageDomain::Pk,
            pub_seq,
            pk_ops,
            gc_h,
        );
        let (new_roots, new_alloc, reclaimed) = self.guard_write(res)?;
        self.guard_sync(ws.btree.sync_data())?;
        self.persist_superblock_flip(ws, edits, new_roots, new_alloc, ckpt, false)?;
        let nv = ws.build_published_view();
        self.published.with(|s| *s = nv);
        Ok(reclaimed)
    }

    fn write_sty_and_index(
        &self,
        ws: &mut WriterState,
        def: &TableDef,
        level: u8,
        entries: &[(Vec<u8>, CommitSeq, Vec<ScalarValue>)],
        pk_ops: &mut Vec<(Vec<u8>, Option<Vec<u8>>)>,
        edits: &mut Vec<VersionEdit>,
    ) -> Result<(), DbError> {
        let seg_id = ws.alloc_file_id();
        let meta = self.write_sty_segment(seg_id, def, level, entries)?;
        for (ord, (uk, seq, _)) in entries.iter().enumerate() {
            let mut mk = Vec::with_capacity(uk.len() + 8);
            encode_mvcc_key(uk, *seq, &mut mk);
            pk_ops.push((mk, Some(leaf_sty(seg_id, ord as u32)?)));
        }
        ws.sty_readers
            .insert(seg_id, open_sty(self.vfs.as_ref(), seg_id)?);
        edits.push(VersionEdit::AddSegment(meta));
        Ok(())
    }

    fn ensure_active_vlog(
        &self,
        ws: &mut WriterState,
        edits: &mut Vec<VersionEdit>,
    ) -> Result<(), DbError> {
        if ws
            .active_vlog
            .as_ref()
            .is_some_and(|v| !v.should_rollover(self.opts.vlog_rollover_bytes))
        {
            return Ok(());
        }
        let vid = ws.alloc_file_id();
        if let Some(ref mut existing) = ws.active_vlog {
            self.guard_sync(existing.sync_data())?;
            self.guard_write(existing.rollover(self.vfs.as_ref(), vid))?;
        } else {
            ws.active_vlog = Some(self.guard_write(VLogWriter::create(self.vfs.as_ref(), vid))?);
        }
        ws.vlog_readers.insert(
            vid,
            open_ro_required(self.vfs.as_ref(), &seg_name_vlog(vid))?,
        );
        edits.push(VersionEdit::AddVLog(VLogFileMeta {
            vlog_id: vid,
            total_bytes: 0,
            dead_bytes: 0,
        }));
        Ok(())
    }

    fn commit_overlay_with_permit(
        &self,
        overlay: TxOverlay,
        opt_check: Option<OptCheck<'_>>,
    ) -> Result<CommitSeq, TxError> {
        self.check_writable()?;
        if overlay.ops.is_empty() {
            return Ok(self.published_commit_seq.load(Ordering::Acquire));
        }
        let (new_seq, written_bytes) = self
            .writer
            .with(|ws| self.commit_locked(ws, overlay, opt_check))?;
        if self.opts.auto_maintenance_mult > 0 && written_bytes > 0 {
            let budget = written_bytes.saturating_mul(self.opts.auto_maintenance_mult);
            let _ = self
                .writer
                .with(|ws| self.step_maintenance_inner(ws, budget));
        }
        Ok(new_seq)
    }

    fn commit_locked(
        &self,
        ws: &mut WriterState,
        overlay: TxOverlay,
        opt_check: Option<OptCheck<'_>>,
    ) -> Result<(CommitSeq, usize), TxError> {
        let cur_pub = self.published_commit_seq.load(Ordering::Acquire);
        if let Some((snap, ckeys, ctbls)) = opt_check
            && ws.has_write_conflict(snap, cur_pub, ckeys, ctbls)?
        {
            return Err(TxError::WriteConflict);
        }
        let commit_seq = cur_pub
            .checked_add(1)
            .ok_or(DbError::CorruptWalInterior("seq ovf"))?;
        let tx_id = self.next_tx_id.fetch_add(1, Ordering::AcqRel);
        let (mut st_tables, mut st_names, mut st_next_tid) = (
            ws.catalog.tables.clone(),
            ws.catalog.table_names.clone(),
            ws.catalog.next_table_id,
        );
        let (mut wal_ops, mut new_mem) = (Vec::with_capacity(overlay.ops.len()), BTreeMap::new());
        let (mut mem_added, mut written_bytes, mut live_delta, mut wrote_vlog) =
            (0usize, 0usize, 0i64, false);
        let (mut written_keys, mut ddl_tables, mut edits, mut vlog_dead) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());

        let mut created_vlog_id: Option<SegmentId> = None;
        for op in overlay.ops {
            let is_put = matches!(op, OverlayOp::Put { .. });
            match op {
                OverlayOp::CreateTable(mut def) => {
                    if st_names.contains_key(&def.name) {
                        return Err(TxError::Db(DbError::AlreadyExists(def.name)));
                    }
                    if def.table_id == 0 || st_tables.contains_key(&def.table_id) {
                        def.table_id = st_next_tid.max(1);
                    }
                    let tid = def.table_id;
                    st_next_tid = st_next_tid.max(tid.saturating_add(1));
                    def.validate()?;
                    st_names.insert(def.name.clone(), tid);
                    st_tables.insert(tid, def.clone());
                    ddl_tables.push(tid);
                    edits.push(VersionEdit::CreateTable(def.clone()));
                    wal_ops.push(WalOp::CreateTable(def));
                }
                OverlayOp::DropTable { name } => {
                    let tid = st_names
                        .remove(&name)
                        .ok_or(TxError::Db(DbError::NotFound(name)))?;
                    st_tables.remove(&tid);
                    ddl_tables.push(tid);
                    edits.push(VersionEdit::DropTable(tid));
                    wal_ops.push(WalOp::DropTable(tid));
                }
                OverlayOp::Put { table_name, row }
                | OverlayOp::Delete {
                    table_name,
                    pk: row,
                } => {
                    let tid = st_names
                        .get(&table_name)
                        .copied()
                        .ok_or(TxError::Db(DbError::NotFound(table_name)))?;
                    let def = &st_tables[&tid];
                    let mut uk = Vec::new();
                    let rbytes = if is_put {
                        validate_row_against_def(&row, def)?;
                        let pk_vals: Vec<_> = def.pk_cols.iter().map(|&i| row[i].clone()).collect();
                        encode_pk_key(tid, &pk_vals, &mut uk)?;
                        let mut rb = Vec::new();
                        encode_row_payload(&row, &mut rb)?;
                        Some(rb)
                    } else {
                        validate_pk_len(&row, def)?;
                        encode_pk_key(tid, &row, &mut uk)?;
                        None
                    };
                    if let Some(p) = find_latest_vlog_ptr(ws, &uk, cur_pub)? {
                        vlog_dead.push((p.vlog_file_id, u64::from(p.stored_val_len) + 32));
                    }
                    written_bytes = written_bytes
                        .saturating_add(uk.len() + rbytes.as_ref().map_or(0, Vec::len));
                    let mut mk = Vec::with_capacity(uk.len() + 8);
                    encode_mvcc_key(&uk, commit_seq, &mut mk);
                    written_keys.push(uk.clone());
                    let (entry, wop) = match rbytes {
                        Some(rb) if rb.len() >= self.opts.vlog_threshold_bytes => {
                            let prev_vid = ws.active_vlog.as_ref().map(VLogWriter::file_id);
                            self.ensure_active_vlog(ws, &mut edits)?;
                            let new_vid = ws.active_vlog.as_ref().map(VLogWriter::file_id);
                            if new_vid != prev_vid {
                                created_vlog_id = new_vid;
                            }
                            let vw = ws.active_vlog.as_mut().unwrap();
                            let ptr = match self
                                .guard_write(vw.append_frame(commit_seq, &uk, &rb, true))
                            {
                                Ok(p) => p,
                                Err(e) => {
                                    if let Some(vid) = created_vlog_id
                                        && self.state() == EngineState::Ready
                                    {
                                        ws.active_vlog = None;
                                        ws.vlog_readers.remove(&vid);
                                        let _ = remove_ignore_not_found(
                                            self.vfs.as_ref(),
                                            &seg_name_vlog(vid),
                                        );
                                        let _ = self.vfs.sync_dir();
                                    }
                                    return Err(TxError::from(e));
                                }
                            };
                            wrote_vlog = true;
                            (
                                MemEntry::PutVLog(ptr),
                                WalOp::PutVLogPtr {
                                    table_id: tid,
                                    user_key: uk,
                                    ptr,
                                },
                            )
                        }
                        Some(rb) => (
                            MemEntry::PutInline(rb.clone()),
                            WalOp::PutInline {
                                table_id: tid,
                                user_key: uk,
                                row_bytes: rb,
                            },
                        ),
                        None => (
                            MemEntry::Delete,
                            WalOp::DeleteKey {
                                table_id: tid,
                                user_key: uk,
                            },
                        ),
                    };
                    mem_added = mem_added.saturating_add(mk.len() + entry.est_bytes());
                    new_mem.insert(mk, entry);
                    wal_ops.push(wop);
                    live_delta += if is_put { 1 } else { -1 };
                }
            }
        }

        let sync_wal = self.opts.durability == Durability::Immediate;
        // Law 1: Sync VLog BEFORE WAL write/sync unconditionally (even under Buffered) so no
        // surviving WAL record can ever reference an un-fsynced/torn VLog frame.
        if wrote_vlog && let Some(ref vw) = ws.active_vlog {
            self.guard_sync(vw.sync_data())?;
            let (vid, new_len) = (vw.file_id(), vw.len());
            let bump: u64 = vlog_dead
                .iter()
                .filter(|&&(v, _)| v == vid)
                .map(|&(_, d)| d)
                .sum();
            let dead = ws
                .catalog
                .vlogs
                .get(&vid)
                .map_or(0, |m| m.dead_bytes)
                .saturating_add(bump)
                .min(new_len);
            edits.push(VersionEdit::UpdateVLogStats {
                vlog_id: vid,
                total_bytes: new_len,
                dead_bytes: dead,
            });
        }

        let batch = WalCommitBatch {
            tx_id,
            commit_seq,
            prev_commit_seq_low32: cur_pub as u32,
            ops: wal_ops,
        };
        let wal = ws
            .wal
            .as_mut()
            .ok_or(DbError::InvalidArgument("WAL writer closed"))?;
        if let Err(e) = self.guard_write(wal.append_batch(&batch, true, false)) {
            if let Some(vid) = created_vlog_id
                && self.state() == EngineState::Ready
            {
                ws.active_vlog = None;
                ws.vlog_readers.remove(&vid);
                let _ = remove_ignore_not_found(self.vfs.as_ref(), &seg_name_vlog(vid));
                let _ = self.vfs.sync_dir();
            }
            return Err(TxError::from(e));
        }
        if sync_wal {
            self.guard_sync(wal.sync_data())?;
        }
        for e in edits {
            ws.pending_manifest_edits.push(e.clone());
            apply_catalog_edit(&mut ws.catalog, &mut ws.tables_mvcc, commit_seq, e)?;
        }
        for (vid, d) in vlog_dead {
            if let Some(vm) = ws.catalog.vlogs.get_mut(&vid) {
                vm.dead_bytes = vm.dead_bytes.saturating_add(d).min(vm.total_bytes);
            }
        }
        ws.live_rows = add_signed(ws.live_rows, live_delta);
        ws.push_mem_layer(new_mem, mem_added);
        ws.conflict_ring
            .record(commit_seq, written_keys, ddl_tables);
        let nv = ws.build_published_view();
        self.published.with(|s| *s = nv);
        self.published_commit_seq
            .store(commit_seq, Ordering::Release);
        Ok((commit_seq, written_bytes))
    }

    fn flush_locked_inner(
        &self,
        ws: &mut WriterState,
        pub_seq: CommitSeq,
        gc_h: CommitSeq,
    ) -> Result<CompactStats, DbError> {
        let mut stats = CompactStats::default();
        let mut flat = BTreeMap::new();
        for l in &ws.mem_layers {
            for (k, v) in l.iter() {
                flat.insert(k.clone(), v.clone());
            }
        }
        if flat.is_empty() && ws.current_slot.checkpoint_commit_seq == pub_seq {
            return Ok(stats);
        }
        let (mut per_tbl, mut pk_ops) = (
            BTreeMap::<TableId, Vec<(Vec<u8>, CommitSeq, Vec<ScalarValue>)>>::new(),
            Vec::new(),
        );
        for (mk, entry) in &flat {
            let (uk, seq) = split_mvcc_key(mk)?;
            if uk.len() < 4 {
                return Err(DbError::CorruptIndex("truncated table_id"));
            }
            let tid = u32::from_be_bytes([uk[0], uk[1], uk[2], uk[3]]);
            match entry {
                MemEntry::PutInline(b) => {
                    if let Some(vt) = ws.tables_mvcc.get(&tid) {
                        per_tbl.entry(tid).or_default().push((
                            uk.to_vec(),
                            seq,
                            decode_row_payload(b, &vt.def.columns)?,
                        ));
                        stats.flushed_rows += 1;
                    }
                }
                MemEntry::PutVLog(ptr) => {
                    pk_ops.push((mk.clone(), Some(leaf_vlog(*ptr)?)));
                    stats.flushed_rows += 1;
                }
                MemEntry::Delete => pk_ops.push((mk.clone(), Some(leaf_tomb()?))),
            }
        }
        let mut edits = Vec::new();
        for (tid, entries) in per_tbl {
            if let Some(def) = ws.tables_mvcc.get(&tid).map(|v| v.def.clone()) {
                self.write_sty_and_index(ws, &def, 0, &entries, &mut pk_ops, &mut edits)?;
            }
        }
        if let Some(ref vw) = ws.active_vlog {
            self.guard_sync(vw.sync_data())?;
            let vid = vw.file_id();
            edits.push(VersionEdit::UpdateVLogStats {
                vlog_id: vid,
                total_bytes: vw.len(),
                dead_bytes: ws.catalog.vlogs.get(&vid).map_or(0, |m| m.dead_bytes),
            });
        }
        let new_wal_id = ws.alloc_file_id();
        let old_wals: Vec<SegmentId> = ws.live_wal_ids.iter().copied().collect();
        if let Some(ref mut wal) = ws.wal {
            self.guard_write(wal.rollover(self.vfs.as_ref(), new_wal_id))?;
        }
        edits.push(VersionEdit::SetMinLiveWal(new_wal_id));
        stats.reclaimed_pages = self.apply_cow_and_flip(
            ws,
            &pk_ops,
            &edits,
            pub_seq,
            gc_h,
            Some((pub_seq, new_wal_id)),
        )?;
        ws.mem_layers.clear();
        ws.mem_bytes = 0;
        ws.live_wal_ids.clear();
        ws.live_wal_ids.insert(new_wal_id);
        let nv = ws.build_published_view();
        self.published.with(|s| *s = nv);

        // Old WAL files are never read by active ReadTx snapshots; unlink them immediately once
        // CURRENT has atomically advanced to `new_wal_id`.
        let mut unlinked_now = 0usize;
        for ow in old_wals {
            unlinked_now += usize::from(remove_ignore_not_found(
                self.vfs.as_ref(),
                &seg_name_wal(ow),
            )?);
        }
        if self.opts.manifest_rollover_bytes > 0
            && ws.current_slot.active_manifest_valid_len >= self.opts.manifest_rollover_bytes
        {
            let next_mid = ws.alloc_file_id();
            let (cur_ref, cur_slot) = (ws.current_file.as_ref().unwrap().as_ref(), ws.current_slot);
            let (rslot, omid) =
                self.guard_write(ws.manifest.as_mut().unwrap().rollover_snapshot(
                    self.vfs.as_ref(),
                    next_mid,
                    cur_ref,
                    &cur_slot,
                ))?;
            ws.current_slot = rslot;
            unlinked_now += usize::from(remove_ignore_not_found(
                self.vfs.as_ref(),
                &seg_name_manifest(omid),
            )?);
        }
        if unlinked_now > 0 {
            self.guard_sync(self.vfs.sync_dir().map_err(DbError::from))?;
        }
        stats.unlinked_files = unlinked_now.saturating_add(self.unlink_retired_inner(ws, gc_h)?);
        Ok(stats)
    }

    fn write_sty_segment(
        &self,
        seg_id: SegmentId,
        def: &TableDef,
        level: u8,
        entries: &[(Vec<u8>, CommitSeq, Vec<ScalarValue>)],
    ) -> Result<StySegmentMeta, DbError> {
        let vfs = self.vfs.as_ref();
        let file = self.guard_write(
            vfs.create_file(&seg_name_sty(seg_id))
                .map_err(DbError::from),
        )?;
        let mut names: Vec<&str> = def.columns.iter().map(|c| c.name.as_str()).collect();
        names.extend(["__dbsty_seq", "__dbsty_op"]);
        let mut schema: Vec<LogicalType> =
            def.columns.iter().map(|c| c.logical_type.clone()).collect();
        schema.extend([LogicalType::UInt64, LogicalType::Int32]);
        let min_seq = entries.iter().map(|(_, s, _)| *s).min().unwrap_or(0);
        let max_seq = entries.iter().map(|(_, s, _)| *s).max().unwrap_or(0);
        let mut opts = StyWriteOptions::default()
            .with_sorted_by_pk(true)
            .with_immutable_dbsty_segment(true);
        opts.writer_epoch = max_seq;
        let (mut writer, mut sink) = (StyWriter::new(opts), WriteAtByteWrite::new(file.as_ref()));
        let map_e = |e: crate::model::write::WriteError| match e {
            crate::model::write::WriteError::Io(io) => DbError::from(io),
            crate::model::write::WriteError::OutOfMemory => DbError::OutOfMemory,
            _ => DbError::InvalidArgument("failed writing .sty segment"),
        };
        writer.begin(&names, &schema, &mut sink).map_err(map_e)?;
        for chunk in entries.chunks(BATCH_SIZE) {
            let rows: Vec<Vec<ScalarValue>> = chunk
                .iter()
                .map(|(_, s, r)| {
                    [
                        r.as_slice(),
                        &[
                            ScalarValue::UInt64(*s),
                            ScalarValue::Int32(i32::from(ROW_OP_PUT)),
                        ],
                    ]
                    .concat()
                })
                .collect();
            writer
                .write_batch(&rows_to_owned_batch(&rows, &schema)?, &mut sink)
                .map_err(map_e)?;
        }
        writer.finish(&mut sink).map_err(map_e)?;
        self.guard_sync(file.sync_data().map_err(DbError::from))?;
        self.guard_sync(vfs.sync_dir().map_err(DbError::from))?;
        Ok(StySegmentMeta {
            seg_id,
            table_id: def.table_id,
            level,
            row_count: entries.len() as u64,
            min_user_key: entries.first().map_or_else(Vec::new, |(k, _, _)| k.clone()),
            max_user_key: entries.last().map_or_else(Vec::new, |(k, _, _)| k.clone()),
            min_seq,
            max_seq,
            deleted_bitmap: vec![0u8; entries.len().div_ceil(8)],
        })
    }

    fn find_compaction_candidate(&self, cat: &CatalogState) -> Option<TableId> {
        let mut l0 = BTreeMap::<TableId, usize>::new();
        for s in cat.segments.values() {
            if s.level == 0 {
                *l0.entry(s.table_id).or_default() += 1;
            }
            let del: u64 = s
                .deleted_bitmap
                .iter()
                .map(|b| u64::from(b.count_ones()))
                .sum();
            if s.row_count > 0 && del.saturating_mul(4) >= s.row_count {
                return Some(s.table_id);
            }
        }
        l0.into_iter()
            .find(|&(_, c)| c >= self.opts.l0_compaction_trigger.max(2))
            .map(|(t, _)| t)
    }

    fn compact_table_inner(
        &self,
        ws: &mut WriterState,
        force_all: bool,
        pub_seq: CommitSeq,
        gc_h: CommitSeq,
        elide_tomb: bool,
    ) -> Result<CompactStats, DbError> {
        let mut stats = CompactStats::default();
        let tid = if force_all {
            let mut m = BTreeMap::<TableId, (usize, bool)>::new();
            for s in ws.catalog.segments.values() {
                let e = m.entry(s.table_id).or_insert((0, false));
                e.0 += 1;
                e.1 |= s.level < 3;
            }
            m.into_iter()
                .find(|&(_, (c, low))| c >= 2 || low)
                .map(|(t, _)| t)
        } else {
            self.find_compaction_candidate(&ws.catalog)
        };
        let (Some(tid), Some(def)) = (
            tid,
            tid.and_then(|t| ws.tables_mvcc.get(&t).map(|v| v.def.clone())),
        ) else {
            return Ok(stats);
        };
        let inputs: Vec<_> = ws
            .catalog
            .segments
            .values()
            .filter(|s| s.table_id == tid)
            .cloned()
            .collect();
        if inputs.is_empty() {
            return Ok(stats);
        }
        let in_ids: BTreeSet<_> = inputs.iter().map(|s| s.seg_id).collect();
        let tgt_lvl = if force_all {
            3
        } else {
            inputs
                .iter()
                .map(|s| s.level)
                .max()
                .unwrap_or(0)
                .saturating_add(1)
                .min(3)
        };
        let (mut surv_sty, mut pk_ops) = (Vec::new(), Vec::new());
        let proj: Vec<usize> = (0..def.columns.len()).collect();
        for (uk, seq, lv) in
            prune_mvcc_btree(ws, &tid.to_be_bytes(), gc_h, elide_tomb, &mut pk_ops)?
        {
            if lv.locator.storage_tier == STORAGE_TIER_STY_SEG
                && in_ids.contains(&lv.locator.segment_id)
            {
                let rdr = ws
                    .sty_readers
                    .get(&lv.locator.segment_id)
                    .cloned()
                    .ok_or_else(|| {
                        DbError::MissingLiveSegment(seg_name_sty(lv.locator.segment_id))
                    })?;
                let b = fetch_sty_rows(
                    &rdr,
                    &[u64::from(lv.locator.row_ordinal)],
                    &proj,
                    &NeverCancel,
                )?;
                surv_sty.push((uk, seq, row_from_batch(&b, 0)));
            }
        }
        let mut edits = Vec::new();
        if !surv_sty.is_empty() {
            self.write_sty_and_index(ws, &def, tgt_lvl, &surv_sty, &mut pk_ops, &mut edits)?;
        }
        for s in &inputs {
            edits.push(VersionEdit::RetireSegment {
                seg_id: s.seg_id,
                retired_seq: pub_seq,
            });
        }
        stats.reclaimed_pages =
            self.apply_cow_and_flip(ws, &pk_ops, &edits, pub_seq, gc_h, None)?;
        stats.merged_segments = inputs.len();
        stats.unlinked_files = self.unlink_retired_inner(ws, gc_h)?;
        Ok(stats)
    }

    fn gc_vlogs_inner(
        &self,
        ws: &mut WriterState,
        force: bool,
        pub_seq: CommitSeq,
        gc_h: CommitSeq,
        elide_tomb: bool,
    ) -> Result<CompactStats, DbError> {
        let mut stats = CompactStats::default();
        if ws.catalog.vlogs.is_empty() {
            return Ok(stats);
        }
        let (mut live_ptrs, mut pk_ops) = (BTreeSet::new(), Vec::new());
        for (_, _, lv) in prune_mvcc_btree(ws, &[], gc_h, elide_tomb, &mut pk_ops)? {
            if let Some(p) = lv.vlog_ptr {
                live_ptrs.insert((p.vlog_file_id, p.frame_offset));
            }
        }
        // Any VLog still referenced by uncheckpointed MemTable/WAL entries cannot be retired
        // until `flush_locked_inner` flushes MemTable and rolls the WAL.
        let mut pinned_by_mem_wal = BTreeSet::new();
        for l in &ws.mem_layers {
            for e in l.values() {
                if let MemEntry::PutVLog(p) = e {
                    live_ptrs.insert((p.vlog_file_id, p.frame_offset));
                    pinned_by_mem_wal.insert(p.vlog_file_id);
                }
            }
        }
        let cands: Vec<SegmentId> = ws
            .catalog
            .vlogs
            .values()
            .filter(|v| {
                v.total_bytes > 0
                    && !pinned_by_mem_wal.contains(&v.vlog_id)
                    && if force {
                        v.dead_bytes > 0 || !live_ptrs.iter().any(|&(id, _)| id == v.vlog_id)
                    } else {
                        v.dead_bytes.saturating_mul(2) >= v.total_bytes
                    }
            })
            .map(|v| v.vlog_id)
            .collect();
        if cands.is_empty() && pk_ops.is_empty() {
            return Ok(stats);
        }
        let mut edits = Vec::new();
        if !cands.is_empty() {
            let dest_id = ws.alloc_file_id();
            let mut dest = self.guard_write(VLogWriter::create(self.vfs.as_ref(), dest_id))?;
            for &src_id in &cands {
                let src_ra = open_ro_required(self.vfs.as_ref(), &seg_name_vlog(src_id))?;
                for (_, np, pk, seq) in
                    compact_live_values(src_ra.as_ref(), src_id, &mut dest, true, |p, _, _| {
                        live_ptrs.contains(&(p.vlog_file_id, p.frame_offset))
                    })?
                {
                    stats.vlog_relocated_bytes = stats
                        .vlog_relocated_bytes
                        .saturating_add(u64::from(np.stored_val_len));
                    let mut mk = Vec::with_capacity(pk.len() + 8);
                    encode_mvcc_key(&pk, seq, &mut mk);
                    pk_ops.push((mk, Some(leaf_vlog(np)?)));
                }
                edits.push(VersionEdit::RetireVLog {
                    vlog_id: src_id,
                    retired_seq: pub_seq,
                });
            }
            if dest.len() > 0 {
                self.guard_sync(dest.sync_data())?;
                self.guard_sync(self.vfs.sync_dir().map_err(DbError::from))?;
                edits.push(VersionEdit::AddVLog(VLogFileMeta {
                    vlog_id: dest_id,
                    total_bytes: dest.len(),
                    dead_bytes: 0,
                }));
                ws.vlog_readers.insert(
                    dest_id,
                    open_ro_required(self.vfs.as_ref(), &seg_name_vlog(dest_id))?,
                );
                ws.active_vlog = Some(dest);
            } else {
                drop(dest);
                let _ = self.vfs.remove_file(&seg_name_vlog(dest_id));
                self.guard_sync(self.vfs.sync_dir().map_err(DbError::from))?;
                if ws
                    .active_vlog
                    .as_ref()
                    .is_some_and(|v| cands.contains(&v.file_id()))
                {
                    ws.active_vlog = None;
                }
            }
        }
        stats.reclaimed_pages =
            self.apply_cow_and_flip(ws, &pk_ops, &edits, pub_seq, gc_h, None)?;
        stats.unlinked_files = self.unlink_retired_inner(ws, gc_h)?;
        Ok(stats)
    }

    fn unlink_retired_inner(
        &self,
        ws: &mut WriterState,
        gc_h: CommitSeq,
    ) -> Result<usize, DbError> {
        if ws.catalog.retired_files.is_empty() {
            return Ok(0);
        }
        let (mut keep, mut unlinked) = (Vec::new(), 0usize);
        for (rseq, name) in core::mem::take(&mut ws.catalog.retired_files) {
            if rseq < gc_h {
                unlinked += usize::from(remove_ignore_not_found(self.vfs.as_ref(), &name)?);
                match parse_segment_name(&name) {
                    Some((SegmentKind::Sty, id)) => {
                        ws.sty_readers.remove(&id);
                    }
                    Some((SegmentKind::VLog, id)) => {
                        ws.vlog_readers.remove(&id);
                    }
                    _ => {}
                }
            } else {
                keep.push((rseq, name));
            }
        }
        ws.catalog.retired_files = keep;
        if unlinked > 0 {
            self.guard_sync(self.vfs.sync_dir().map_err(DbError::from))?;
            ws.pending_manifest_edits
                .push(VersionEdit::ClearRetiredBefore(gc_h));
        }
        Ok(unlinked)
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn vfs(&self) -> &Arc<dyn StoreVfs> {
        &self.vfs
    }
}

// ============================================================================
// ReadTx & RowIter
// ============================================================================

/// Iterator over visible rows returned by [`ReadTx::scan_rows`] in primary-key order.
pub struct RowIter {
    rows: alloc::vec::IntoIter<Vec<ScalarValue>>,
}
impl RowIter {
    /// Returns the remaining number of rows in this iterator.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.len()
    }
    /// Returns `true` if no rows remain.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.len() == 0
    }
}
impl Iterator for RowIter {
    type Item = Vec<ScalarValue>;
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.rows.next()
    }
    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.rows.size_hint()
    }
}
impl ExactSizeIterator for RowIter {}

/// Lock-free Snapshot Isolation read transaction pinned at a fixed [`CommitSeq`].
pub struct ReadTx {
    engine: Arc<DbEngine>,
    slot_idx: usize,
    read_seq: CommitSeq,
    view: Arc<PublishedView>,
}
impl ReadTx {
    /// Returns the MVCC commit sequence pinned by this snapshot.
    #[must_use]
    pub const fn read_seq(&self) -> CommitSeq {
        self.read_seq
    }
    /// Alias for [`Self::read_seq`].
    #[must_use]
    pub const fn snapshot_seq(&self) -> CommitSeq {
        self.read_seq
    }
    /// Looks up a table schema visible at this snapshot's commit sequence.
    #[must_use]
    pub fn table_def(&self, name: &str) -> Option<TableDef> {
        self.view.table_by_name(name, self.read_seq).cloned()
    }
    /// Lists all tables visible at this snapshot's commit sequence.
    #[must_use]
    pub fn tables(&self) -> Vec<TableDef> {
        self.view.visible_tables(self.read_seq)
    }
    fn table_req(&self, name: &str) -> Result<&TableDef, DbError> {
        self.view
            .table_by_name(name, self.read_seq)
            .ok_or_else(|| DbError::NotFound(String::from(name)))
    }
    /// Point-fetches a single row by primary key at this snapshot's commit sequence.
    pub fn get(
        &self,
        table: &str,
        pk: &[ScalarValue],
    ) -> Result<Option<Vec<ScalarValue>>, DbError> {
        let def = self.table_req(table)?;
        validate_pk_len(pk, def)?;
        let mut uk = Vec::new();
        encode_pk_key(def.table_id, pk, &mut uk)?;
        self.view
            .get_by_encoded_pk(self.engine.vfs.as_ref(), &def.columns, &uk, self.read_seq)
    }
    /// Scans all visible rows of `table` at this snapshot's commit sequence into columnar batches.
    pub fn scan_table(
        &self,
        table: &str,
        proj: Option<&[usize]>,
        cancel: &dyn CancelToken,
    ) -> Result<Vec<OwnedBatch>, DbError> {
        let def = self.table_req(table)?;
        let rows = self.view.collect_visible_rows(
            self.engine.vfs.as_ref(),
            def,
            self.read_seq,
            proj,
            cancel,
        )?;
        let schema: Vec<_> = match proj {
            Some(p) => p
                .iter()
                .map(|&c| def.columns[c].logical_type.clone())
                .collect(),
            None => def.columns.iter().map(|c| c.logical_type.clone()).collect(),
        };
        rows.chunks(BATCH_SIZE)
            .enumerate()
            .map(|(seq, c)| {
                let mut b = rows_to_owned_batch(c, &schema)?;
                b.batch_seq = seq as u64;
                Ok(b)
            })
            .collect()
    }
    /// Scans all visible rows of `table` in primary-key order as a [`RowIter`].
    pub fn scan_rows(&self, table: &str) -> Result<RowIter, DbError> {
        let def = self.table_req(table)?;
        let rows = self.view.collect_visible_rows(
            self.engine.vfs.as_ref(),
            def,
            self.read_seq,
            None,
            &NeverCancel,
        )?;
        Ok(RowIter {
            rows: rows.into_iter(),
        })
    }
    #[allow(dead_code)]
    pub(crate) fn engine(&self) -> &Arc<DbEngine> {
        &self.engine
    }
    #[allow(dead_code)]
    pub(crate) fn table_segments(&self, tid: TableId) -> Vec<StySegmentMeta> {
        self.view
            .segments
            .values()
            .filter(|s| s.table_id == tid)
            .cloned()
            .collect()
    }
}
impl Drop for ReadTx {
    fn drop(&mut self) {
        self.engine.snapshots.unpin(self.slot_idx);
    }
}

// ============================================================================
// TxOverlay, WriteTx & OptimisticTx
// ============================================================================

#[derive(Debug, Clone)]
enum OverlayOp {
    CreateTable(TableDef),
    DropTable {
        name: String,
    },
    Put {
        table_name: String,
        row: Vec<ScalarValue>,
    },
    Delete {
        table_name: String,
        pk: Vec<ScalarValue>,
    },
}
#[derive(Clone)]
enum OverlayVal {
    Put(Vec<ScalarValue>),
    Delete,
}

struct TxOverlay {
    ops: Vec<OverlayOp>,
    rows: BTreeMap<(String, Vec<u8>), OverlayVal>,
    conflict_keys: BTreeSet<Vec<u8>>,
    touched_tables: BTreeSet<TableId>,
    next_temp_tid: TableId,
}

impl TxOverlay {
    fn new() -> Self {
        Self {
            ops: Vec::new(),
            rows: BTreeMap::new(),
            conflict_keys: BTreeSet::new(),
            touched_tables: BTreeSet::new(),
            next_temp_tid: 0,
        }
    }
    fn resolve_table(
        &self,
        view: &PublishedView,
        seq: CommitSeq,
        name: &str,
    ) -> Option<(TableDef, bool)> {
        for op in self.ops.iter().rev() {
            match op {
                OverlayOp::CreateTable(d) if d.name == name => return Some((d.clone(), true)),
                OverlayOp::DropTable { name: n } if n == name => return None,
                _ => {}
            }
        }
        view.table_by_name(name, seq).map(|d| (d.clone(), false))
    }
    fn create_table(
        &mut self,
        view: &PublishedView,
        seq: CommitSeq,
        name: &str,
        cols: Vec<ColumnSpec>,
        pk_cols: Vec<usize>,
    ) -> Result<TableId, TxError> {
        if self.resolve_table(view, seq, name).is_some() {
            return Err(TxError::Db(DbError::AlreadyExists(String::from(name))));
        }
        let max_id = view
            .tables
            .keys()
            .copied()
            .max()
            .unwrap_or(0)
            .max(self.next_temp_tid);
        let tid = max_id.saturating_add(1);
        self.next_temp_tid = tid;
        let def = TableDef {
            table_id: tid,
            name: String::from(name),
            columns: cols,
            pk_cols,
        };
        def.validate()?;
        self.touched_tables.insert(tid);
        self.ops.push(OverlayOp::CreateTable(def));
        Ok(tid)
    }
    fn drop_table(
        &mut self,
        view: &PublishedView,
        seq: CommitSeq,
        name: &str,
    ) -> Result<(), TxError> {
        let (def, _) = self
            .resolve_table(view, seq, name)
            .ok_or_else(|| TxError::Db(DbError::NotFound(String::from(name))))?;
        self.rows.retain(|(t, _), _| t != name);
        self.touched_tables.insert(def.table_id);
        self.ops.push(OverlayOp::DropTable {
            name: String::from(name),
        });
        Ok(())
    }
    fn put(
        &mut self,
        view: &PublishedView,
        seq: CommitSeq,
        table: &str,
        row: Vec<ScalarValue>,
    ) -> Result<(), TxError> {
        let (def, _) = self
            .resolve_table(view, seq, table)
            .ok_or_else(|| TxError::Db(DbError::NotFound(String::from(table))))?;
        validate_row_against_def(&row, &def)?;
        let pk_vals: Vec<_> = def.pk_cols.iter().map(|&i| row[i].clone()).collect();
        let mut uk = Vec::new();
        encode_pk_key(def.table_id, &pk_vals, &mut uk)?;
        self.touched_tables.insert(def.table_id);
        self.conflict_keys.insert(uk.clone());
        self.rows
            .insert((String::from(table), uk), OverlayVal::Put(row.clone()));
        self.ops.push(OverlayOp::Put {
            table_name: String::from(table),
            row,
        });
        Ok(())
    }
    fn put_batch(
        &mut self,
        view: &PublishedView,
        seq: CommitSeq,
        table: &str,
        batch: &VectorBatch<'_>,
    ) -> Result<usize, TxError> {
        let rows = vector_batch_to_rows(batch);
        let n = rows.len();
        for r in rows {
            self.put(view, seq, table, r)?;
        }
        Ok(n)
    }
    fn resolve_pk(
        &self,
        view: &PublishedView,
        seq: CommitSeq,
        table: &str,
        pk: &[ScalarValue],
    ) -> Result<(TableDef, bool, Vec<u8>), DbError> {
        let (def, is_new) = self
            .resolve_table(view, seq, table)
            .ok_or_else(|| DbError::NotFound(String::from(table)))?;
        validate_pk_len(pk, &def)?;
        let mut uk = Vec::new();
        encode_pk_key(def.table_id, pk, &mut uk)?;
        Ok((def, is_new, uk))
    }
    fn delete(
        &mut self,
        view: &PublishedView,
        seq: CommitSeq,
        table: &str,
        pk: &[ScalarValue],
    ) -> Result<(), TxError> {
        let (def, _, uk) = self.resolve_pk(view, seq, table, pk)?;
        self.touched_tables.insert(def.table_id);
        self.conflict_keys.insert(uk.clone());
        self.rows
            .insert((String::from(table), uk), OverlayVal::Delete);
        self.ops.push(OverlayOp::Delete {
            table_name: String::from(table),
            pk: pk.to_vec(),
        });
        Ok(())
    }
    fn get(
        &self,
        vfs: &dyn StoreVfs,
        view: &PublishedView,
        seq: CommitSeq,
        table: &str,
        pk: &[ScalarValue],
    ) -> Result<Option<Vec<ScalarValue>>, DbError> {
        let (def, is_new, uk) = self.resolve_pk(view, seq, table, pk)?;
        if let Some(ov) = self.rows.get(&(String::from(table), uk.clone())) {
            return Ok(match ov {
                OverlayVal::Put(r) => Some(r.clone()),
                OverlayVal::Delete => None,
            });
        }
        if is_new {
            return Ok(None);
        }
        view.get_by_encoded_pk(vfs, &def.columns, &uk, seq)
    }
    fn rollback_to(&mut self, view: &PublishedView, seq: CommitSeq, sp: usize) {
        if sp >= self.ops.len() {
            return;
        }
        self.ops.truncate(sp);
        let replay = core::mem::take(&mut self.ops);
        (self.rows, self.next_temp_tid) = (BTreeMap::new(), 0);
        for op in replay {
            let _ = match op {
                OverlayOp::CreateTable(d) => self
                    .create_table(view, seq, &d.name, d.columns, d.pk_cols)
                    .map(|_| ()),
                OverlayOp::DropTable { name } => self.drop_table(view, seq, &name),
                OverlayOp::Put { table_name, row } => self.put(view, seq, &table_name, row),
                OverlayOp::Delete { table_name, pk } => self.delete(view, seq, &table_name, &pk),
            };
        }
    }
}

macro_rules! impl_tx_overlay_methods {
    () => {
        /// Creates a new table in the database catalog.
        pub fn create_table(
            &mut self,
            name: &str,
            cols: Vec<ColumnSpec>,
            pk_cols: Vec<usize>,
        ) -> Result<TableId, TxError> {
            self.overlay
                .create_table(&self.view, self.read_seq, name, cols, pk_cols)
        }
        /// Drops an existing table from the database catalog.
        pub fn drop_table(&mut self, name: &str) -> Result<(), TxError> {
            self.overlay.drop_table(&self.view, self.read_seq, name)
        }
        /// Inserts or replaces a row in `table`.
        pub fn put(&mut self, table: &str, row: Vec<ScalarValue>) -> Result<(), TxError> {
            self.overlay.put(&self.view, self.read_seq, table, row)
        }
        /// Inserts or replaces every active row of a columnar [`VectorBatch`] into `table`.
        pub fn put_batch(
            &mut self,
            table: &str,
            batch: &VectorBatch<'_>,
        ) -> Result<usize, TxError> {
            self.overlay
                .put_batch(&self.view, self.read_seq, table, batch)
        }
        /// Deletes the row identified by `pk` from `table`.
        pub fn delete(&mut self, table: &str, pk: &[ScalarValue]) -> Result<(), TxError> {
            self.overlay.delete(&self.view, self.read_seq, table, pk)
        }
        /// Point-fetches a row by primary key, reflecting uncommitted writes in this transaction (RYOW).
        pub fn get(
            &self,
            table: &str,
            pk: &[ScalarValue],
        ) -> Result<Option<Vec<ScalarValue>>, DbError> {
            self.overlay.get(
                self.engine.vfs.as_ref(),
                &self.view,
                self.read_seq,
                table,
                pk,
            )
        }
        /// Records a savepoint handle for [`Self::rollback_to`].
        #[must_use]
        pub fn savepoint(&mut self) -> usize {
            self.overlay.ops.len()
        }
        /// Discards all mutations made after savepoint `sp`.
        pub fn rollback_to(&mut self, sp: usize) {
            self.overlay.rollback_to(&self.view, self.read_seq, sp);
        }
        /// Aborts this transaction, discarding all uncommitted writes.
        pub fn abort(self) {}
        /// Alias for [`Self::abort`].
        pub fn rollback(self) {}
    };
}

/// Exclusive read-write transaction with Read-Your-Own-Writes, savepoints, and atomic WAL commit.
pub struct WriteTx<'a> {
    engine: &'a DbEngine,
    _permit: WritePermit<'a>,
    read_seq: CommitSeq,
    view: Arc<PublishedView>,
    overlay: TxOverlay,
}
impl WriteTx<'_> {
    impl_tx_overlay_methods!();
    /// Atomically commits all buffered mutations to VLog/WAL and publishes the new [`CommitSeq`].
    pub fn commit(self) -> Result<CommitSeq, TxError> {
        let Self {
            engine,
            _permit,
            overlay,
            ..
        } = self;
        engine.commit_overlay_with_permit(overlay, None)
    }
}

/// Optimistic Snapshot Isolation transaction enforcing First-Committer-Wins at [`Self::commit`].
pub struct OptimisticTx {
    engine: Arc<DbEngine>,
    slot_idx: Option<usize>,
    read_seq: CommitSeq,
    view: Arc<PublishedView>,
    overlay: TxOverlay,
}
impl OptimisticTx {
    /// Returns the MVCC commit sequence pinned when this transaction began.
    #[must_use]
    pub const fn read_seq(&self) -> CommitSeq {
        self.read_seq
    }
    /// Alias for [`Self::read_seq`].
    #[must_use]
    pub const fn snapshot_seq(&self) -> CommitSeq {
        self.read_seq
    }
    impl_tx_overlay_methods!();
    /// Point-fetches a row and registers its primary key in the write-conflict set (FCW intent).
    pub fn get_for_update(
        &mut self,
        table: &str,
        pk: &[ScalarValue],
    ) -> Result<Option<Vec<ScalarValue>>, DbError> {
        let (def, _, uk) = self
            .overlay
            .resolve_pk(&self.view, self.read_seq, table, pk)?;
        self.overlay.touched_tables.insert(def.table_id);
        self.overlay.conflict_keys.insert(uk);
        self.get(table, pk)
    }
    /// Validates First-Committer-Wins against commits since `read_seq` and commits atomically.
    pub fn commit(mut self) -> Result<CommitSeq, TxError> {
        let permit = WritePermit::acquire(&self.engine.write_busy);
        let mut overlay = core::mem::replace(&mut self.overlay, TxOverlay::new());
        let (ckeys, ctbls) = (
            core::mem::take(&mut overlay.conflict_keys),
            core::mem::take(&mut overlay.touched_tables),
        );
        let res = self
            .engine
            .commit_overlay_with_permit(overlay, Some((self.read_seq, &ckeys, &ctbls)));
        drop(permit);
        if let Some(idx) = self.slot_idx.take() {
            self.engine.snapshots.unpin(idx);
        }
        res
    }
}
impl Drop for OptimisticTx {
    fn drop(&mut self) {
        if let Some(idx) = self.slot_idx.take() {
            self.engine.snapshots.unpin(idx);
        }
    }
}

// ============================================================================
// Pure Helpers: MVCC Retention, Validation, File Sets, Row <-> VectorBatch
// ============================================================================

fn prune_mvcc_btree(
    ws: &mut WriterState,
    prefix: &[u8],
    gc_h: CommitSeq,
    elide_tomb: bool,
    pk_ops: &mut Vec<(Vec<u8>, Option<Vec<u8>>)>,
) -> Result<Vec<(Vec<u8>, CommitSeq, LeafValue)>, DbError> {
    if ws.roots.pages[1] == 0 {
        return Ok(Vec::new());
    }
    let raw = scan_prefix_from(
        ws.btree.reader_arc().as_ref(),
        ws.btree.page_size_exp(),
        ws.roots.root(1),
        prefix,
    )?;
    let (mut kept, mut cur_uk, mut saw_anc) = (Vec::new(), None::<Vec<u8>>, false);
    for (mk, val) in raw {
        let (uk, seq) = split_mvcc_key(&mk)?;
        if cur_uk.as_deref() != Some(uk) {
            cur_uk = Some(uk.to_vec());
            saw_anc = false;
        }
        let lv = LeafValue::decode(&val)?;
        if !mvcc_should_keep(seq, gc_h, &mut saw_anc, &lv, elide_tomb) {
            pk_ops.push((mk, None));
            bump_vlog_dead_for_leaf(ws, &lv);
        } else {
            kept.push((uk.to_vec(), seq, lv));
        }
    }
    Ok(kept)
}

#[inline]
fn mvcc_should_keep(
    seq: CommitSeq,
    gc_h: CommitSeq,
    saw_anc: &mut bool,
    lv: &LeafValue,
    elide_tomb: bool,
) -> bool {
    if seq > gc_h {
        return true;
    }
    if !*saw_anc {
        *saw_anc = true;
        return !((lv.locator.op_kind == ROW_OP_DELETE
            || lv.locator.storage_tier == STORAGE_TIER_TOMBSTONE)
            && elide_tomb);
    }
    false
}
#[inline]
fn bump_vlog_dead_for_leaf(ws: &mut WriterState, lv: &LeafValue) {
    if let Some(p) = lv.vlog_ptr
        && let Some(vm) = ws.catalog.vlogs.get_mut(&p.vlog_file_id)
    {
        vm.dead_bytes = vm
            .dead_bytes
            .saturating_add(u64::from(p.stored_val_len) + 32)
            .min(vm.total_bytes);
    }
}
fn build_live_file_set(
    slot: &SuperblockSlot,
    cat: &CatalogState,
    wals: &BTreeSet<SegmentId>,
    inc_ret: bool,
) -> BTreeSet<String> {
    let mut s = BTreeSet::from([
        String::from(LOCK_FILE_NAME),
        String::from(CURRENT_FILE_NAME),
        seg_name_manifest(slot.active_manifest_id),
        seg_name_index(slot.index_file_id),
    ]);
    for &id in wals {
        s.insert(seg_name_wal(id));
    }
    for &id in cat.segments.keys() {
        s.insert(seg_name_sty(id));
    }
    for &id in cat.vlogs.keys() {
        s.insert(seg_name_vlog(id));
    }
    if inc_ret {
        for (_, r) in &cat.retired_files {
            s.insert(r.clone());
        }
    }
    s
}
fn remove_ignore_not_found(vfs: &dyn StoreVfs, name: &str) -> Result<bool, DbError> {
    match vfs.remove_file(name) {
        Ok(()) => Ok(true),
        Err(IoError::NotFound) => Ok(false),
        Err(e) => Err(DbError::from(e)),
    }
}
fn tx_err_to_db(e: TxError) -> DbError {
    match e {
        TxError::Db(d) => d,
        TxError::IoPoisoned => DbError::IoPoisoned,
        TxError::ReadOnly => DbError::ReadOnly,
        TxError::WriteConflict => DbError::InvalidArgument("write conflict"),
    }
}
fn merge_stats(d: &mut CompactStats, s: &CompactStats) {
    d.flushed_rows = d.flushed_rows.saturating_add(s.flushed_rows);
    d.merged_segments = d.merged_segments.saturating_add(s.merged_segments);
    d.reclaimed_pages = d.reclaimed_pages.saturating_add(s.reclaimed_pages);
    d.vlog_relocated_bytes = d
        .vlog_relocated_bytes
        .saturating_add(s.vlog_relocated_bytes);
    d.unlinked_files = d.unlinked_files.saturating_add(s.unlinked_files);
}
#[inline]
fn validate_pk_len(pk: &[ScalarValue], def: &TableDef) -> Result<(), DbError> {
    if pk.len() != def.pk_cols.len() {
        return Err(DbError::SchemaMismatch(format!(
            "PK length {} != {}",
            pk.len(),
            def.pk_cols.len()
        )));
    }
    Ok(())
}
fn validate_row_against_def(row: &[ScalarValue], def: &TableDef) -> Result<(), DbError> {
    if row.len() != def.columns.len() {
        return Err(DbError::SchemaMismatch(format!(
            "row cols {} != {}",
            row.len(),
            def.columns.len()
        )));
    }
    use LogicalType as LT;
    use ScalarValue as SV;
    for (col, val) in def.columns.iter().zip(row) {
        if matches!(val, SV::Null | SV::Absent) {
            if !col.nullable {
                return Err(DbError::SchemaMismatch(format!(
                    "non-nullable `{}` is null",
                    col.name
                )));
            }
            continue;
        }
        let ok = matches!(
            (col.logical_type.unwrap_dict(), val),
            (LT::Null, SV::Null)
                | (LT::Bool, SV::Bool(_))
                | (LT::Int32, SV::Int32(_))
                | (LT::Int64, SV::Int64(_))
                | (LT::UInt64, SV::UInt64(_))
                | (LT::Float64, SV::Float64(_))
                | (LT::Date32, SV::Date32(_))
                | (LT::Timestamp64 { .. }, SV::Timestamp64 { .. })
                | (LT::Decimal { .. }, SV::Decimal128 { .. })
                | (LT::Utf8, SV::Utf8(_))
                | (LT::Binary, SV::Binary(_))
                | (LT::Variant, SV::Variant(_))
                | (LT::List(_), SV::List(_))
                | (LT::Struct(_), SV::Struct(_))
        );
        if !ok {
            return Err(DbError::SchemaMismatch(format!(
                "column `{}` type mismatch",
                col.name
            )));
        }
    }
    Ok(())
}
fn find_latest_vlog_ptr(
    ws: &WriterState,
    uk: &[u8],
    seq: CommitSeq,
) -> Result<Option<VLogPtr>, DbError> {
    let idx = ws.btree.reader_arc();
    match resolve_latest(
        &ws.mem_layers,
        idx.as_ref(),
        ws.btree.page_size_exp(),
        ws.roots,
        uk,
        seq,
    )? {
        ResolvedLatest::Mem(MemEntry::PutVLog(p)) => Ok(Some(*p)),
        ResolvedLatest::Leaf(lv) => Ok(lv.vlog_ptr),
        _ => Ok(None),
    }
}
fn truncate_torn_vlog_tail(file: &dyn StoreFile) -> Result<(), DbError> {
    let flen = file.file_len()?;
    if flen == 0 || (flen.is_multiple_of(8) && scan_vlog_live_frames(file, 0).is_ok()) {
        return Ok(());
    }
    let (mut off, mut hdr) = (0u64, [0u8; 32]);
    while off + 32 <= flen && file.read_exact_at(off, &mut hdr).is_ok() {
        let klen = u16::from_le_bytes(hdr[6..8].try_into().unwrap());
        let slen = u32::from_le_bytes(hdr[16..20].try_into().unwrap());
        let crc = u32::from_le_bytes(hdr[24..28].try_into().unwrap());
        let ptr = VLogPtr {
            vlog_file_id: 0,
            frame_offset: off,
            stored_val_len: slen,
            expected_payload_crc32c_masked: crc,
        };
        if read_vlog_frame(file, ptr, None).is_err() {
            break;
        }
        let aligned = (32u64 + u64::from(klen) + u64::from(slen) + 7) & !7;
        if off.saturating_add(aligned) > flen {
            break;
        }
        off += aligned;
    }
    if off < flen {
        file.set_len(off)?;
        file.sync_data()?;
    }
    Ok(())
}
fn vector_batch_to_rows(batch: &VectorBatch<'_>) -> Vec<Vec<ScalarValue>> {
    match &batch.sel {
        Some(sel) => sel
            .iter()
            .map(|&p| row_from_batch(batch, p as usize))
            .collect(),
        None => (0..batch.raw_len)
            .map(|r| row_from_batch(batch, r))
            .collect(),
    }
}
fn rows_to_owned_batch(
    rows: &[Vec<ScalarValue>],
    schema: &[LogicalType],
) -> Result<OwnedBatch, DbError> {
    let mut cols = Vec::with_capacity(schema.len());
    for (ci, ty) in schema.iter().enumerate() {
        let vals: Vec<_> = rows.iter().map(|r| &r[ci]).collect();
        cols.push(scalars_to_column_vector(&vals, ty)?);
    }
    Ok(VectorBatch::dense(cols, rows.len(), 0))
}
fn push_sv_view(
    views: &mut Vec<StringView>,
    raw: &mut Vec<u8>,
    bytes: &[u8],
) -> Result<(), DbError> {
    if let Some(inline) = StringView::try_new_inline(bytes) {
        views.push(inline);
    } else {
        let off = u32::try_from(raw.len()).map_err(|_| DbError::OutOfMemory)?;
        try_reserve_exact_checked(raw, bytes.len())?;
        raw.extend_from_slice(bytes);
        views.push(StringView::new_outline(bytes, 0, off));
    }
    Ok(())
}
fn build_string_views(
    n: usize,
    vals: &[&ScalarValue],
    extract: impl Fn(&ScalarValue) -> Option<&[u8]>,
) -> Result<(Vec<StringView>, BufferBackingList<'static>), DbError> {
    let (mut views, mut raw, mut buffers) = (Vec::new(), Vec::new(), BufferBackingList::Empty);
    try_reserve_exact_checked(&mut views, n)?;
    for s in vals {
        match extract(s) {
            Some(b) => push_sv_view(&mut views, &mut raw, b)?,
            None => views.push(VariantColumn::null_view()),
        }
    }
    if !raw.is_empty() {
        let _ = buffers.push(BufferBacking::from_vec(raw));
    }
    Ok((views, buffers))
}
fn scalars_to_column_vector(
    vals: &[&ScalarValue],
    ty: &LogicalType,
) -> Result<ColumnVector<'static>, DbError> {
    let n = vals.len();
    let (mut val_bm, mut any_null) = (ValidityBitmap::all_valid(n), false);
    for (i, v) in vals.iter().enumerate() {
        if matches!(v, ScalarValue::Null | ScalarValue::Absent) {
            val_bm.set_null(i);
            any_null = true;
        }
    }
    macro_rules! flat {
        ($var:ident, $d:expr, $($p:pat => $e:expr),+) => {{
            let mut v = Vec::new();
            try_reserve_exact_checked(&mut v, n)?;
            for s in vals { v.push(match *s { $($p => $e,)+ _ => $d }); }
            ColumnData::$var(v)
        }};
    }
    use LogicalType as LT;
    use ScalarValue as SV;
    let data = match ty.unwrap_dict() {
        LT::Null => ColumnData::Constant {
            value: SV::Null,
            len: n,
        },
        LT::Bool => flat!(FlatBool, 0, SV::Bool(b) => u8::from(*b)),
        LT::Int32
        | LT::Date32
        | LT::Decimal {
            precision: 0..=9, ..
        } => flat!(
            FlatI32, 0, SV::Int32(x) | SV::Date32(x) => *x, SV::Decimal128 { value: x, .. } => *x as i32
        ),
        LT::Int64
        | LT::Timestamp64 { .. }
        | LT::Decimal {
            precision: 10..=18, ..
        } => flat!(
            FlatI64, 0, SV::Int64(x) | SV::Timestamp64 { ticks: x, .. } => *x, SV::Decimal128 { value: x, .. } => *x as i64
        ),
        LT::UInt64 => flat!(FlatU64, 0, SV::UInt64(x) => *x),
        LT::Decimal { .. } => {
            flat!(FlatI128, 0, SV::Decimal128 { value: x, .. } | SV::Int128(x) => *x)
        }
        LT::Float64 => flat!(FlatF64, 0.0, SV::Float64(x) => *x),
        LT::Utf8 | LT::Binary => {
            let (views, buffers) = build_string_views(n, vals, |s| match s {
                SV::Utf8(st) => Some(st.as_bytes()),
                SV::Binary(b) => Some(b.as_slice()),
                _ => Some(&[]),
            })?;
            ColumnData::StringView { views, buffers }
        }
        LT::Variant => {
            let (values, buffers) = build_string_views(n, vals, |s| match s {
                SV::Variant(b) => Some(s.variant_parts().unwrap_or((&[], b)).1),
                _ => None,
            })?;
            let metadata = VariantMeta::from_shared(VARIANT_EMPTY_METADATA.to_vec());
            ColumnData::Variant(Box::new(VariantColumn {
                metadata,
                values,
                buffers,
            }))
        }
        LT::List(elem_ty) => {
            let (mut offs, mut flat) = (Vec::new(), Vec::new());
            try_reserve_exact_checked(&mut offs, n + 1)?;
            offs.push(0u32);
            for s in vals {
                if let SV::List(items) = s {
                    flat.extend(items.iter());
                }
                offs.push(u32::try_from(flat.len()).map_err(|_| DbError::OutOfMemory)?);
            }
            ColumnData::List {
                offsets: offs,
                values: Box::new(scalars_to_column_vector(&flat, elem_ty)?),
            }
        }
        LT::Struct(fields) => {
            let mut cols = Vec::with_capacity(fields.len());
            for (fi, (fname, fty)) in fields.iter().enumerate() {
                let fv: Vec<_> = vals
                    .iter()
                    .map(|s| match s {
                        SV::Struct(sf) => sf.get(fi).map_or(&SV::Null, |(_, v)| v),
                        _ => &SV::Null,
                    })
                    .collect();
                cols.push((fname.clone(), scalars_to_column_vector(&fv, fty)?));
            }
            ColumnData::Struct {
                fields: cols,
                len: n,
            }
        }
        LT::Dict { .. } => unreachable!(),
    };
    Ok(ColumnVector::with_validity(
        ty.unwrap_dict().clone(),
        data,
        any_null.then_some(val_bm),
    ))
}

#[cfg(test)]
mod tests {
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
        o.page_size_exp = 12;
        o.vlog_threshold_bytes = 128;
        o.auto_maintenance_mult = 0;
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
        let rep = db.verify().unwrap();
        assert_eq!(
            rep.verified_index_pages + rep.free_index_pages,
            db.status().index_allocated_pages
        );
        db.close().unwrap();
        assert_eq!(db.state(), EngineState::Closed);
    }

    #[test]
    fn optimistic_tx_fcw_get_for_update_and_savepoints() {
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

        let (mut t1, mut t2, mut t3, mut t4) = (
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
                ScalarValue::Int64(99),
                ScalarValue::Utf8("gone".into()),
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

        assert!(t1.commit().is_ok());
        assert_eq!(t2.commit(), Err(TxError::WriteConflict));
        assert!(t3.commit().is_ok());
        assert_eq!(t4.commit(), Err(TxError::WriteConflict));

        let r = db.begin_read().unwrap();
        assert_eq!(
            r.get("kv", &[ScalarValue::Int64(1)]).unwrap().unwrap()[1],
            ScalarValue::Utf8("t1".into())
        );
        assert_eq!(
            r.get("kv", &[ScalarValue::Int64(2)]).unwrap().unwrap()[1],
            ScalarValue::Utf8("t3".into())
        );
        assert_eq!(r.get("kv", &[ScalarValue::Int64(99)]).unwrap(), None);
        assert_eq!(r.get("kv", &[ScalarValue::Int64(3)]).unwrap(), None);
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
            (seg_name_wal(3), vec![0xDE, 0xAD, 0xBE, 0xEF, 0x42]),
            (seg_name_manifest(1), vec![0xBA, 0xAD, 0xF0, 0x0D]),
            (seg_name_index(2), vec![0xAA; 4096]),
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
        vfs.overwrite_raw(&seg_name_sty(999), b"orphan".to_vec());

        let db2 = DbEngine::open(vfs.clone(), test_opts()).unwrap();
        assert!(vfs.raw_bytes(&seg_name_sty(999)).is_none());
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
    }

    #[test]
    fn enospc_clean_abort_fsyncgate_poison_and_maintenance_stepper() {
        let fvfs = Arc::new(FaultVfs::new());
        let mut opts = test_opts();
        opts.memtable_flush_bytes = 64;
        opts.l0_compaction_trigger = 2;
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
}
