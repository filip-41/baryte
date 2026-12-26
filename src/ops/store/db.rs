//! `.dbsty/` ACID/MVCC embedded database engine (`DbEngine`), 6-phase crash recovery (P0–P5),
//! lock-free Snapshot Isolation (`ReadTx`), exclusive & optimistic transactions (`WriteTx`,
//! `OptimisticTx`), `.sty` flush/compaction, VLog GC, and deterministic byte-budgeted maintenance.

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

#[cfg(feature = "query-core")]
use crate::formats::sty::StyFileMeta;
use crate::formats::sty::{StyReadOptions, StyReader, StyWriteOptions, StyWriter};
use crate::host::{
    CachePadded, CancelToken, InlineExecutor, IoError, NeverCancel, ReadAt, StoreFile, StoreLock,
    StoreVfs, SyncLock, WriteAtByteWrite,
};
use crate::io::checksum::xxh64_seed0;
use crate::model::columnar::{
    BATCH_SIZE, ColumnVector, LogicalType, OwnedBatch, Sbbf256, ScalarValue, VectorBatch,
};
use crate::model::write::FormatBatchWriter;

use super::btree::{
    CowBTreeStore, CowRoots, PageDomain, prefix_upper_bound, scan_prefix_from, seek_mvcc_from,
    verify_index_file,
};
use super::manifest::{
    CatalogState, ManifestLog, StySegmentMeta, VLogFileMeta, VersionEdit, bootstrap_current_file,
    is_retirable_segment, read_superblock_quorum, write_superblock_slot,
};
use super::vlog::{
    VLogPtr, VLogWriter, compact_live_values, read_vlog_frame_with_len, recover_vlog_tail,
    verify_vlog_file,
};
use super::wal::{BlockLogWriter, WalCommitBatch, WalOp, scan_block_log_with_mode};
use super::wire::{
    DEFAULT_WAL_BLOCK_EXP, LeafValue, ROW_OP_DELETE, ROW_OP_PUT, STORAGE_TIER_STY_SEG,
    STORAGE_TIER_TOMBSTONE, STORAGE_TIER_VLOG_INLINE, SUPERBLOCK_FLAG_CLEAN_SHUTDOWN,
    SUPERBLOCK_FLAG_STRICT_DURABILITY, SuperblockSlot, decode_row_payload, derive_db_uuid,
    encode_pk_key, encode_row_payload, mvcc_key, split_mvcc_key, try_reserve_exact_checked,
    write_lock_frame,
};
use super::{
    CURRENT_FILE_NAME, ColumnSpec, CommitSeq, CompactStats, DbError, DbOptions, DbStatus,
    Durability, EngineState, LOCK_FILE_NAME, SegmentId, SegmentKind, TableDef, TableId,
    TableStatus, TxError, TxId, VerifyReport, ensure, parse_segment_name,
    validate_row_against_cols,
};

type OptCheck<'a> = (
    CommitSeq,
    &'a BTreeSet<Vec<u8>>,
    &'a BTreeSet<TableId>,
    &'a BTreeSet<String>,
);
type StyEntry = (Arc<dyn ReadAt>, Arc<StyReader>);
type VlogMap = BTreeMap<SegmentId, Arc<dyn ReadAt>>;
type FlorMap = BTreeMap<SegmentId, u64>;
type ConflictSlot = (CommitSeq, Sbbf256, Vec<Vec<u8>>, Vec<TableId>, Vec<String>);
#[cfg(feature = "query-core")]
type CachedSegTuple = (StySegmentMeta, Arc<dyn ReadAt>, Arc<StyFileMeta>);

const MAX_SNAPSHOTS: usize = 64;
const PIN_ACTIVE_BIT: u64 = 1u64 << 63;
const CONFLICT_RING_LEN: usize = 256;
const STATE_READY: u8 = 0;
const STATE_READ_ONLY: u8 = 1;
const STATE_IO_POISONED: u8 = 2;
const STATE_CLOSED: u8 = 3;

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
fn open_ro(vfs: &dyn StoreVfs, name: &str) -> Result<Arc<dyn ReadAt>, DbError> {
    vfs.open_read_only(name)
        .map(Arc::from)
        .map_err(|e| map_missing(name, e))
}
fn open_rw(vfs: &dyn StoreVfs, name: &str) -> Result<Box<dyn StoreFile>, DbError> {
    vfs.open_file(name).map_err(|e| map_missing(name, e))
}
fn open_vlogs(vfs: &dyn StoreVfs, cat: &CatalogState) -> Result<(VlogMap, FlorMap), DbError> {
    let (mut readers, mut floors) = (BTreeMap::new(), BTreeMap::new());
    for (&vid, vm) in &cat.vlogs {
        readers.insert(vid, open_ro(vfs, &SegmentKind::VLog.file_name(vid))?);
        floors.insert(vid, vm.total_bytes);
    }
    Ok((readers, floors))
}
fn open_sty(
    vfs: &dyn StoreVfs,
    id: SegmentId,
    def: Option<&TableDef>,
) -> Result<StyEntry, DbError> {
    let ra = open_ro(vfs, &SegmentKind::Sty.file_name(id))?;
    let sty = Arc::new(StyReader::open(
        Arc::clone(&ra),
        &StyReadOptions::default(),
    )?);
    if let Some(d) = def {
        let tys = sty.meta().logical_types();
        if tys.len() != d.columns.len() + 2
            || d.columns
                .iter()
                .enumerate()
                .any(|(i, c)| tys[i].unwrap_dict() != c.logical_type.unwrap_dict())
        {
            return Err(DbError::SchemaMismatch(format!(
                "sty schema mismatch for `{}`",
                d.name
            )));
        }
    }
    Ok((ra, sty))
}
fn row_from_batch(b: &VectorBatch<'_>, r: usize) -> Vec<ScalarValue> {
    b.columns
        .iter()
        .map(|c| c.slice_row_typed_scalar(r))
        .collect()
}
fn fetch_batched_sty(
    reqs: BTreeMap<SegmentId, Vec<(usize, u64)>>,
    slots: usize,
    proj: &[usize],
    cancel: &dyn CancelToken,
    mut get_sty: impl FnMut(SegmentId) -> Result<Arc<StyReader>, DbError>,
) -> Result<Vec<Option<Vec<ScalarValue>>>, DbError> {
    let mut rows = Vec::new();
    try_reserve_exact_checked(&mut rows, slots)?;
    rows.resize(slots, None);
    for (sid, list) in reqs {
        if cancel.is_cancelled() {
            return Err(DbError::Cancelled);
        }
        let ords: Vec<u64> = list.iter().map(|&(_, o)| o).collect();
        let b = get_sty(sid)?.fetch_rows(&ords, Some(proj), &StyReadOptions::default(), cancel)?;
        if b.len() != list.len() {
            return Err(DbError::CorruptIndex("RowLocator ordinal OOB"));
        }
        for (bi, &(slot, _)) in list.iter().enumerate() {
            rows[slot] = Some(row_from_batch(&b, bi));
        }
    }
    Ok(rows)
}
fn collect_live_wal_ids(names: &[String], min_wal: SegmentId) -> Result<Vec<SegmentId>, DbError> {
    let mut ids: Vec<_> = names
        .iter()
        .filter_map(|n| match parse_segment_name(n) {
            Some((SegmentKind::Wal, id)) if id >= min_wal => Some(id),
            _ => None,
        })
        .collect();
    ids.sort_unstable();
    ids.dedup();
    ids.contains(&min_wal)
        .then_some(ids)
        .ok_or_else(|| DbError::MissingLiveSegment(SegmentKind::Wal.file_name(min_wal)))
}
fn apply_catalog_edit(
    cat: &mut CatalogState,
    tm: Option<&mut BTreeMap<TableId, VersionedTable>>,
    seq: CommitSeq,
    edit: VersionEdit,
) -> Result<(), DbError> {
    if let Some(m) = tm {
        match &edit {
            VersionEdit::CreateTable(d) => {
                m.insert(
                    d.table_id,
                    VersionedTable {
                        def: d.clone(),
                        born_seq: seq,
                        dropped_seq: None,
                    },
                );
            }
            VersionEdit::DropTable(t) => {
                if let Some(vt) = m.get_mut(t) {
                    vt.dropped_seq = Some(seq);
                }
            }
            _ => {}
        }
    }
    cat.apply_edit(edit)
}

#[allow(clippy::too_many_arguments)]
fn replay_wal_segments(
    vfs: &dyn StoreVfs,
    wal_ids: &[SegmentId],
    mode: (CommitSeq, bool, bool, bool),
    cat: &mut CatalogState,
    mut tm: Option<&mut BTreeMap<TableId, VersionedTable>>,
    vlogs: &mut VlogMap,
    floors: &mut FlorMap,
    mut pending: Option<&mut Vec<VersionEdit>>,
    mut on_op: impl FnMut(CommitSeq, TxId, &WalOp) -> Result<(), DbError>,
) -> Result<(CommitSeq, u64, u64), DbError> {
    let (ckpt_seq, allow_torn, strict_dur, trunc_rw) = mode;
    let (mut pub_seq, mut max_tx, mut last_len) = (ckpt_seq, 0u64, 0u64);
    for (idx, &wid) in wal_ids.iter().enumerate() {
        let (is_last, wname) = (idx + 1 == wal_ids.len(), SegmentKind::Wal.file_name(wid));
        let scan = scan_block_log_with_mode(
            vfs.open_read_only(&wname)?.as_ref(),
            wid,
            allow_torn && is_last,
            !is_last || strict_dur,
        )?;
        if is_last {
            last_len = scan.valid_len;
            if scan.had_torn_tail && trunc_rw {
                BlockLogWriter::open_append(vfs.open_file(&wname)?, wid, scan.valid_len)?
                    .truncate_to(scan.valid_len)?;
            }
        }
        for (payload, _) in scan.records {
            let batch = WalCommitBatch::decode(&payload)?;
            max_tx = max_tx.max(batch.tx_id);
            if batch.commit_seq <= ckpt_seq {
                continue;
            }
            let exp_seq = pub_seq
                .checked_add(1)
                .ok_or(DbError::CorruptWalInterior("seq ovf"))?;
            ensure!(
                batch.commit_seq == exp_seq,
                DbError::CorruptWalInterior("non-contiguous commit_seq")
            );
            for op in &batch.ops {
                match op {
                    WalOp::CreateTable(def) => {
                        ensure!(
                            !cat.tables.contains_key(&def.table_id),
                            DbError::CorruptWalInterior("dup table_id")
                        );
                        let e = VersionEdit::CreateTable(def.clone());
                        if let Some(pe) = pending.as_deref_mut() {
                            pe.push(e.clone());
                        }
                        apply_catalog_edit(cat, tm.as_deref_mut(), batch.commit_seq, e)?;
                    }
                    WalOp::DropTable(tid) => {
                        let e = VersionEdit::DropTable(*tid);
                        if let Some(pe) = pending.as_deref_mut() {
                            pe.push(e.clone());
                        }
                        apply_catalog_edit(cat, tm.as_deref_mut(), batch.commit_seq, e)?;
                    }
                    WalOp::PutVLogPtr(_, user_key, ptr) => {
                        let vid = ptr.vlog_file_id;
                        let vf = match vlogs.get(&vid) {
                            Some(r) => Arc::clone(r),
                            None => {
                                let ra = open_ro(vfs, &SegmentKind::VLog.file_name(vid))?;
                                let m = VLogFileMeta {
                                    vlog_id: vid,
                                    total_bytes: ra.len(),
                                    dead_bytes: 0,
                                };
                                vlogs.insert(vid, Arc::clone(&ra));
                                if let Entry::Vacant(e) = cat.vlogs.entry(vid) {
                                    e.insert(m);
                                    if let Some(pe) = pending.as_deref_mut() {
                                        pe.push(VersionEdit::AddVLog(m));
                                    }
                                }
                                ra
                            }
                        };
                        let (_, _, alen) =
                            read_vlog_frame_with_len(vf.as_ref(), *ptr, Some(user_key))?;
                        let end = ptr
                            .frame_offset
                            .checked_add(alen)
                            .ok_or(DbError::CorruptVLog("end ovf"))?;
                        let fl = floors.entry(vid).or_insert(0);
                        *fl = (*fl).max(end);
                    }
                    WalOp::PutInline(..) | WalOp::DeleteKey(..) => {}
                }
                on_op(batch.commit_seq, batch.tx_id, op)?;
            }
            pub_seq = batch.commit_seq;
        }
    }
    Ok((pub_seq, max_tx, last_len))
}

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
        Err(DbError::InvalidArgument("max 64 concurrent snapshots"))
    }
    fn unpin(&self, idx: usize) {
        self.slots[idx].store(0, Ordering::Release);
    }
    fn snapshot_stats(&self) -> (usize, Option<CommitSeq>) {
        self.slots
            .iter()
            .fold((0usize, None::<CommitSeq>), |(c, m), sl| {
                let v = sl.load(Ordering::Acquire);
                if (v & PIN_ACTIVE_BIT) != 0 {
                    let s = v & !PIN_ACTIVE_BIT;
                    (c + 1, Some(m.map_or(s, |cur| cur.min(s))))
                } else {
                    (c, m)
                }
            })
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
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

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
    fn to_row_src(&self) -> RowSrc {
        match self {
            Self::PutInline(b) => RowSrc::Inline(b.clone()),
            Self::PutVLog(p) => RowSrc::VLog(*p),
            Self::Delete => RowSrc::Delete,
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
    fn visible_at(&self, seq: CommitSeq) -> bool {
        self.born_seq <= seq && self.dropped_seq.is_none_or(|d| seq < d)
    }
}

fn lookup_mem_layers<'a>(
    layers: &'a [Arc<BTreeMap<Vec<u8>, MemEntry>>],
    uk: &[u8],
    seq: CommitSeq,
) -> Result<Option<(CommitSeq, &'a MemEntry)>, DbError> {
    let probe = mvcc_key(uk, seq)?;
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
    Ok(best)
}

fn resolve_latest(
    layers: &[Arc<BTreeMap<Vec<u8>, MemEntry>>],
    idx: &dyn ReadAt,
    exp: u8,
    roots: CowRoots,
    uk: &[u8],
    seq: CommitSeq,
) -> Result<Option<RowSrc>, DbError> {
    let m = lookup_mem_layers(layers, uk, seq)?;
    let b = (roots.pages[1] != 0)
        .then(|| seek_mvcc_from(idx, exp, roots.root(1), uk, seq))
        .transpose()?
        .flatten();
    match (m, b) {
        (Some((ms, me)), Some((bs, _))) if ms >= bs => Ok(Some(me.to_row_src())),
        (Some((_, me)), None) => Ok(Some(me.to_row_src())),
        (_, Some((_, raw))) => Ok(Some(leaf_to_src(LeafValue::decode(&raw)?)?)),
        (None, None) => Ok(None),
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
    if lv.op_kind == ROW_OP_DELETE || lv.storage_tier == STORAGE_TIER_TOMBSTONE {
        Ok(RowSrc::Delete)
    } else if lv.storage_tier == STORAGE_TIER_STY_SEG {
        Ok(RowSrc::Sty(lv.segment_id, lv.row_ordinal))
    } else if lv.storage_tier == STORAGE_TIER_VLOG_INLINE {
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
    #[cfg(feature = "query-core")]
    live_rows: u64,
    index_reader: Arc<dyn ReadAt>,
    mem_layers: Vec<Arc<BTreeMap<Vec<u8>, MemEntry>>>,
    tables: BTreeMap<TableId, VersionedTable>,
    #[cfg(feature = "query-core")]
    segments: BTreeMap<SegmentId, StySegmentMeta>,
    sty_readers: BTreeMap<SegmentId, StyEntry>,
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
    fn get_sty(&self, vfs: &dyn StoreVfs, id: SegmentId) -> Result<StyEntry, DbError> {
        self.sty_readers
            .get(&id)
            .cloned()
            .map_or_else(|| open_sty(vfs, id, None), Ok)
    }
    fn get_vlog(&self, vfs: &dyn StoreVfs, id: SegmentId) -> Result<Arc<dyn ReadAt>, DbError> {
        self.vlog_readers
            .get(&id)
            .cloned()
            .map_or_else(|| open_ro(vfs, &SegmentKind::VLog.file_name(id)), Ok)
    }
    #[cfg(feature = "query-core")]
    fn table_has_mem_entries(&self, tid: TableId, read_seq: CommitSeq) -> bool {
        let pfx = tid.to_be_bytes();
        let end = prefix_upper_bound(&pfx);
        let hi = end.as_deref().map_or(Bound::Unbounded, Bound::Excluded);
        self.mem_layers.iter().any(|l| {
            l.range::<[u8], _>((Bound::Included(pfx.as_slice()), hi))
                .any(|(mk, _)| split_mvcc_key(mk).is_ok_and(|(_, s)| s <= read_seq))
        })
    }
    fn decode_vlog_row(
        &self,
        vfs: &dyn StoreVfs,
        ptr: VLogPtr,
        uk: &[u8],
        cols: &[ColumnSpec],
    ) -> Result<Vec<ScalarValue>, DbError> {
        let (_, pay, _) = read_vlog_frame_with_len(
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
        proj: Option<&[usize]>,
    ) -> Result<Option<Vec<ScalarValue>>, DbError> {
        let Some(src) = resolve_latest(
            &self.mem_layers,
            self.index_reader.as_ref(),
            self.page_size_exp,
            self.roots,
            uk,
            seq,
        )?
        else {
            return Ok(None);
        };
        if proj.is_some_and(<[usize]>::is_empty) {
            return Ok((!matches!(src, RowSrc::Delete)).then_some(Vec::new()));
        }
        let project = |full: Vec<ScalarValue>| match proj {
            Some(p) => p.iter().map(|&c| full[c].clone()).collect(),
            None => full,
        };
        match src {
            RowSrc::Delete => Ok(None),
            RowSrc::Inline(b) => Ok(Some(project(decode_row_payload(&b, cols)?))),
            RowSrc::VLog(p) => Ok(Some(project(self.decode_vlog_row(vfs, p, uk, cols)?))),
            RowSrc::Sty(sid, ord) => {
                let pvec: Vec<usize> =
                    proj.map_or_else(|| (0..cols.len()).collect(), <[usize]>::to_vec);
                let b = self.get_sty(vfs, sid)?.1.fetch_rows(
                    &[u64::from(ord)],
                    Some(&pvec),
                    &StyReadOptions::default(),
                    &NeverCancel,
                )?;
                if b.is_empty() {
                    return Err(DbError::CorruptIndex("RowLocator ordinal OOB"));
                }
                Ok(Some(row_from_batch(&b, 0)))
            }
        }
    }
    fn collect_visible_sources(
        &self,
        tid: TableId,
        read_seq: CommitSeq,
        cancel: &dyn CancelToken,
    ) -> Result<BTreeMap<Vec<u8>, (CommitSeq, RowSrc)>, DbError> {
        if cancel.is_cancelled() {
            return Err(DbError::Cancelled);
        }
        let tid_pfx = tid.to_be_bytes();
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
                put_vis(uk, seq, entry.to_row_src());
            }
        }
        Ok(merged)
    }
    fn count_visible_rows(
        &self,
        def: &TableDef,
        read_seq: CommitSeq,
        cancel: &dyn CancelToken,
    ) -> Result<u64, DbError> {
        Ok(self
            .collect_visible_sources(def.table_id, read_seq, cancel)?
            .into_values()
            .filter(|(_, src)| !matches!(src, RowSrc::Delete))
            .count() as u64)
    }
    fn collect_visible_rows(
        &self,
        vfs: &dyn StoreVfs,
        def: &TableDef,
        read_seq: CommitSeq,
        projection: Option<&[usize]>,
        cancel: &dyn CancelToken,
    ) -> Result<Vec<Vec<ScalarValue>>, DbError> {
        let proj: Vec<usize> = match projection {
            Some(p) if p.iter().any(|&c| c >= def.columns.len()) => {
                return Err(DbError::InvalidArgument("projection OOB"));
            }
            Some(p) => p.to_vec(),
            None => (0..def.columns.len()).collect(),
        };
        let mut sty_reqs = BTreeMap::<SegmentId, Vec<(usize, u64)>>::new();
        let mut surviving = Vec::new();
        for (uk, (_, src)) in self.collect_visible_sources(def.table_id, read_seq, cancel)? {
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
        let mut rows = fetch_batched_sty(sty_reqs, surviving.len(), &proj, cancel, |sid| {
            Ok(self.get_sty(vfs, sid)?.1)
        })?;
        for (i, (uk, src)) in surviving.into_iter().enumerate() {
            ensure!(!cancel.is_cancelled(), DbError::Cancelled);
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

#[derive(Default)]
struct ConflictRing {
    slots: Vec<ConflictSlot>,
    head: usize,
}
impl ConflictRing {
    fn record(
        &mut self,
        seq: CommitSeq,
        keys: Vec<Vec<u8>>,
        ddl_tables: Vec<TableId>,
        created_names: Vec<String>,
    ) {
        let mut filter = Sbbf256::with_ndv(keys.len().max(1));
        for k in &keys {
            filter.insert_hash(xxh64_seed0(k));
        }
        let e = (seq, filter, keys, ddl_tables, created_names);
        if self.slots.len() < CONFLICT_RING_LEN {
            self.slots.push(e);
        } else {
            self.slots[self.head] = e;
            self.head = (self.head + 1) % CONFLICT_RING_LEN;
        }
    }
    fn has_conflict(
        &self,
        snap: CommitSeq,
        keys: &BTreeSet<Vec<u8>>,
        tables: &BTreeSet<TableId>,
        created_names: &BTreeSet<String>,
    ) -> bool {
        self.slots.iter().any(|(seq, f, ks, dt, cn)| {
            *seq > snap
                && (dt.iter().any(|t| tables.contains(t))
                    || cn.iter().any(|n| created_names.contains(n))
                    || keys
                        .iter()
                        .any(|k| f.contains_hash(xxh64_seed0(k)) && ks.iter().any(|ek| ek == k)))
        })
    }
}

#[derive(Default)]
struct WriterRuntime {
    _lock: Option<Box<dyn StoreLock>>,
    current_file: Option<Box<dyn StoreFile>>,
    manifest: Option<ManifestLog>,
    wal: Option<BlockLogWriter>,
    active_vlog: Option<VLogWriter>,
    mem_layers: Vec<Arc<BTreeMap<Vec<u8>, MemEntry>>>,
    mem_bytes: usize,
    tables_mvcc: BTreeMap<TableId, VersionedTable>,
    sty_readers: BTreeMap<SegmentId, StyEntry>,
    vlog_readers: BTreeMap<SegmentId, Arc<dyn ReadAt>>,
    conflict_ring: ConflictRing,
    maintenance_credit: usize,
    live_wal_ids: BTreeSet<SegmentId>,
    pending_manifest_edits: Vec<VersionEdit>,
}

struct WriterState {
    current_slot: SuperblockSlot,
    catalog: CatalogState,
    btree: CowBTreeStore,
    roots: CowRoots,
    index_allocated_pages: u64,
    next_file_id: SegmentId,
    live_rows: u64,
    rt: WriterRuntime,
}

impl WriterState {
    fn alloc_file_id(&mut self) -> SegmentId {
        let id = self.next_file_id;
        self.next_file_id = self.next_file_id.saturating_add(1);
        id
    }
    fn bump_vlog_dead(&mut self, vid: SegmentId, bytes: u64) {
        if let Some(vm) = self.catalog.vlogs.get_mut(&vid) {
            vm.dead_bytes = vm.dead_bytes.saturating_add(bytes).min(vm.total_bytes);
        }
    }
    fn has_write_conflict(
        &self,
        snap: CommitSeq,
        cur_pub: CommitSeq,
        keys: &BTreeSet<Vec<u8>>,
        tables: &BTreeSet<TableId>,
        created_names: &BTreeSet<String>,
    ) -> Result<bool, DbError> {
        if cur_pub <= snap {
            return Ok(false);
        }
        if cur_pub - snap <= CONFLICT_RING_LEN as u64 {
            return Ok(self
                .rt
                .conflict_ring
                .has_conflict(snap, keys, tables, created_names));
        }
        if tables.iter().any(|t| {
            self.rt
                .tables_mvcc
                .get(t)
                .is_some_and(|vt| vt.born_seq > snap || vt.dropped_seq.is_some_and(|d| d > snap))
        }) || created_names.iter().any(|n| {
            self.rt
                .tables_mvcc
                .values()
                .any(|vt| vt.def.name == *n && vt.born_seq > snap)
        }) {
            return Ok(true);
        }
        let idx_r = self.btree.reader_arc();
        for k in keys {
            if lookup_mem_layers(&self.rt.mem_layers, k, cur_pub)?.is_some_and(|(s, _)| s > snap)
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
        self.rt.mem_bytes = self.rt.mem_bytes.saturating_add(bytes);
        self.rt.mem_layers.push(Arc::new(layer));
        while self.rt.mem_layers.len() >= 2 {
            let n = self.rt.mem_layers.len();
            if self.rt.mem_layers[n - 2].len() > self.rt.mem_layers[n - 1].len().saturating_mul(2) {
                break;
            }
            let (top, prev) = (
                self.rt.mem_layers.pop().unwrap(),
                self.rt.mem_layers.pop().unwrap(),
            );
            let mut merged = (*prev).clone();
            for (k, v) in top.iter() {
                merged.insert(k.clone(), v.clone());
            }
            self.rt.mem_layers.push(Arc::new(merged));
        }
    }
    fn build_published_view(&self) -> Arc<PublishedView> {
        Arc::new(PublishedView {
            roots: self.roots,
            page_size_exp: self.btree.page_size_exp(),
            #[cfg(feature = "query-core")]
            live_rows: self.live_rows,
            index_reader: self.btree.reader_arc(),
            mem_layers: self.rt.mem_layers.clone(),
            tables: self.rt.tables_mvcc.clone(),
            #[cfg(feature = "query-core")]
            segments: self.catalog.segments.clone(),
            sty_readers: self.rt.sty_readers.clone(),
            vlog_readers: self.rt.vlog_readers.clone(),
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
        let idx_name = SegmentKind::Index.file_name(slot.index_file_id);
        let (idx_r, idx_w) = if opts.read_only {
            (open_ro(vfs.as_ref(), &idx_name)?, None)
        } else {
            let wf: Arc<dyn StoreFile> = Arc::from(open_rw(vfs.as_ref(), &idx_name)?);
            (Arc::clone(&wf) as Arc<dyn ReadAt>, Some(wf))
        };
        let btree = CowBTreeStore::open_verified(
            idx_r,
            idx_w,
            slot.page_size_exp,
            slot.index_allocated_pages,
            roots,
        )?;

        // P3: Replay MANIFEST strictly at CURRENT checkpoint and open live .sty / .vlg handles.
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
        for (&sid, smeta) in &catalog.segments {
            sty_readers.insert(
                sid,
                open_sty(vfs.as_ref(), sid, catalog.tables.get(&smeta.table_id))?,
            );
        }
        let (mut vlog_readers, mut vlog_floors) = open_vlogs(vfs.as_ref(), &catalog)?;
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

        // P4: Scan & redo WAL segments (`>= min_live_wal_id`) BEFORE truncating VLog tails.
        let wal_ids = collect_live_wal_ids(
            &dir_names,
            slot.min_live_wal_id.max(catalog.min_live_wal_id),
        )?;
        let strict_dur = (slot.state_flags & SUPERBLOCK_FLAG_STRICT_DURABILITY) != 0;
        let (mut live_rows, mut redo_map, mut redo_bytes) =
            (slot.live_rows, BTreeMap::new(), 0usize);
        let (pub_seq, max_tx, newest_wal_len) = replay_wal_segments(
            vfs.as_ref(),
            &wal_ids,
            (
                slot.checkpoint_commit_seq,
                true,
                strict_dur,
                !opts.read_only,
            ),
            &mut catalog,
            Some(&mut tables_mvcc),
            &mut vlog_readers,
            &mut vlog_floors,
            Some(&mut pending_manifest_edits),
            |seq, _, op| {
                let (uk, entry, delta) = match op {
                    WalOp::PutInline(_, uk, rb) => {
                        (uk.as_slice(), MemEntry::PutInline(rb.clone()), 1)
                    }
                    WalOp::PutVLogPtr(_, uk, p) => (uk.as_slice(), MemEntry::PutVLog(*p), 1),
                    WalOp::DeleteKey(_, uk) => (uk.as_slice(), MemEntry::Delete, -1),
                    _ => return Ok(()),
                };
                let mk = mvcc_key(uk, seq)?;
                redo_bytes = redo_bytes.saturating_add(mk.len() + entry.est_bytes());
                redo_map.insert(mk, entry);
                live_rows = add_signed(live_rows, delta);
                Ok(())
            },
        )?;
        let next_tx_id = slot.next_tx_id.max(max_tx.saturating_add(1));

        // Recover VLog tails strictly above committed floor (P0-1).
        let mut active_vlog = None;
        if !opts.read_only {
            let max_vid = catalog.vlogs.keys().next_back().copied();
            for vid in catalog.vlogs.keys().copied().collect::<Vec<_>>() {
                let name = SegmentKind::VLog.file_name(vid);
                let f = open_rw(vfs.as_ref(), &name)?;
                let vlen = recover_vlog_tail(
                    f.as_ref(),
                    vid,
                    vlog_floors.get(&vid).copied().unwrap_or(0),
                )?;
                if let Some(vm) = catalog.vlogs.get_mut(&vid) {
                    (vm.total_bytes, vm.dead_bytes) = (vlen, vm.dead_bytes.min(vlen));
                }
                if max_vid == Some(vid) {
                    active_vlog = Some(VLogWriter::open_append(f, vid)?);
                }
                vlog_readers.insert(vid, open_ro(vfs.as_ref(), &name)?);
            }
        }
        let wal_writer = (!opts.read_only)
            .then(|| {
                let newest = *wal_ids.last().unwrap();
                BlockLogWriter::open_append(
                    vfs.open_file(&SegmentKind::Wal.file_name(newest))?,
                    newest,
                    newest_wal_len,
                )
            })
            .transpose()?;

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

        let dur_changed =
            !opts.read_only && (strict_dur != (opts.durability == Durability::Immediate));
        let mut ws = WriterState {
            index_allocated_pages: slot.index_allocated_pages,
            current_slot: slot,
            catalog,
            btree,
            roots,
            next_file_id,
            live_rows,
            rt: WriterRuntime {
                _lock: lock,
                current_file,
                manifest: manifest_log,
                wal: wal_writer,
                active_vlog,
                tables_mvcc,
                sty_readers,
                vlog_readers,
                live_wal_ids,
                pending_manifest_edits,
                ..WriterRuntime::default()
            },
        };
        ws.push_mem_layer(redo_map, redo_bytes);
        let ro = opts.read_only;
        let eng = Self::finish_open(
            vfs,
            opts,
            ws,
            pub_seq,
            next_tx_id,
            slot.logical_clock_watermark,
            if ro { STATE_READ_ONLY } else { STATE_READY },
        );
        if dur_changed {
            eng.writer.with(|ws| {
                eng.persist_superblock_flip(
                    ws,
                    &[],
                    ws.roots,
                    ws.index_allocated_pages,
                    None,
                    false,
                )
            })?;
        }
        Ok(eng)
    }

    /// Opens an existing `.dbsty/` database strictly read-only without acquiring `LOCK`.
    pub fn open_read_only(
        vfs: Arc<dyn StoreVfs>,
        mut opts: DbOptions,
    ) -> Result<Arc<Self>, DbError> {
        (opts.read_only, opts.create_if_missing) = (true, false);
        Self::open(vfs, opts)
    }

    fn finish_open(
        vfs: Arc<dyn StoreVfs>,
        opts: DbOptions,
        ws: WriterState,
        pub_seq: CommitSeq,
        next_tx_id: u64,
        clock: u64,
        state: u8,
    ) -> Arc<Self> {
        let view = ws.build_published_view();
        Arc::new(Self {
            vfs,
            opts,
            state_flag: AtomicU8::new(state),
            published_commit_seq: AtomicU64::new(pub_seq),
            next_tx_id: AtomicU64::new(next_tx_id.max(1)),
            logical_clock: AtomicU64::new(clock),
            write_busy: AtomicBool::new(false),
            snapshots: SnapshotTracker::new(),
            published: SyncLock::new(view),
            writer: SyncLock::new(ws),
        })
    }

    fn publish_view(&self, ws: &WriterState) {
        let nv = ws.build_published_view();
        self.published.with(|s| *s = nv);
    }

    fn cleanup_staged_if_ready(&self, names: &[String]) {
        if self.state() == EngineState::Ready && !names.is_empty() {
            for n in names {
                let _ = remove_ignore_not_found(self.vfs.as_ref(), n);
            }
            let _ = self.vfs.sync_dir();
        }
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
        let idx_f: Arc<dyn StoreFile> =
            Arc::from(vfs.create_file(&SegmentKind::Index.file_name(iid))?);
        let idx_r: Arc<dyn ReadAt> = Arc::clone(&idx_f) as Arc<dyn ReadAt>;
        let (btree, roots, alloc_pages) =
            CowBTreeStore::bootstrap(idx_f, idx_r, opts.page_size_exp)?;
        vfs.sync_dir()?;
        let wal = BlockLogWriter::create(vfs.as_ref(), &SegmentKind::Wal.file_name(wid), wid)?;
        wal.sync_data()?;
        vfs.sync_dir()?;
        let slot = SuperblockSlot {
            slot_index: 0,
            state_flags: if opts.durability == Durability::Immediate {
                SUPERBLOCK_FLAG_STRICT_DURABILITY
            } else {
                0
            },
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
        let ws = WriterState {
            current_slot: slot,
            catalog: init_cat,
            btree,
            roots,
            index_allocated_pages: alloc_pages,
            next_file_id: next_id,
            live_rows: 0,
            rt: WriterRuntime {
                _lock: Some(lock),
                current_file: Some(cur),
                manifest: Some(mlog),
                wal: Some(wal),
                live_wal_ids: BTreeSet::from([wid]),
                ..WriterRuntime::default()
            },
        };
        Ok(Self::finish_open(vfs, opts, ws, 0, 1, 0, STATE_READY))
    }

    /// Returns the current lifecycle state of this engine.
    #[inline]
    #[must_use]
    pub fn state(&self) -> EngineState {
        match self.state_flag.load(Ordering::Acquire) {
            STATE_READY => EngineState::Ready,
            STATE_READ_ONLY => EngineState::ReadOnly,
            STATE_IO_POISONED => EngineState::IoPoisoned,
            _ => EngineState::Closed,
        }
    }
    fn poison_io(&self) {
        self.state_flag.store(STATE_IO_POISONED, Ordering::Release);
    }
    fn check_state(&self, write: bool) -> Result<(), TxError> {
        match self.state() {
            EngineState::Ready => Ok(()),
            EngineState::ReadOnly if !write => Ok(()),
            EngineState::ReadOnly => Err(TxError::ReadOnly),
            EngineState::IoPoisoned => Err(TxError::IoPoisoned),
            EngineState::Closed => Err(TxError::Db(DbError::InvalidArgument("database is closed"))),
        }
    }
    fn sync_dir(&self) -> Result<(), DbError> {
        self.guard_sync(self.vfs.sync_dir().map_err(DbError::from))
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
        self.check_state(false).map_err(tx_err_to_db)?;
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
        self.check_state(true)?;
        let permit = WritePermit::acquire(&self.write_busy);
        self.check_state(true)?;
        Ok(WriteTx {
            engine: self,
            _permit: permit,
            read_seq: self.published_commit_seq.load(Ordering::Acquire),
            view: self.published.with(|v| Arc::clone(v)),
            overlay: TxOverlay::new(),
        })
    }
    /// Begins an optimistic Snapshot Isolation transaction with First-Committer-Wins detection.
    pub fn begin_optimistic_tx(self: &Arc<Self>) -> Result<OptimisticTx, TxError> {
        self.check_state(true)?;
        let (slot_idx, read_seq) = self.snapshots.pin(&self.published_commit_seq)?;
        Ok(OptimisticTx {
            engine: Arc::clone(self),
            slot_idx: Some(slot_idx),
            read_seq,
            view: self.published.with(|v| Arc::clone(v)),
            overlay: TxOverlay::new(),
        })
    }

    fn gc_params(&self) -> (CommitSeq, CommitSeq, bool) {
        let pub_seq = self.published_commit_seq.load(Ordering::Acquire);
        let min_s = self.snapshots.snapshot_stats().1;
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
        self.check_state(true).map_err(tx_err_to_db)?;
        let _p = WritePermit::acquire(&self.write_busy);
        self.check_state(true).map_err(tx_err_to_db)?;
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
        ws.rt.maintenance_credit = ws.rt.maintenance_credit.saturating_add(byte_budget);
        let (pub_seq, gc_h, elide) = self.gc_params();
        let mut stats = CompactStats::default();
        let wlen = ws.rt.wal.as_ref().map_or(0, BlockLogWriter::len);
        if !ws.rt.mem_layers.is_empty()
            && (ws.rt.mem_bytes >= self.opts.memtable_flush_bytes
                || (self.opts.wal_checkpoint_bytes > 0 && wlen >= self.opts.wal_checkpoint_bytes))
            && ws.rt.maintenance_credit >= COST
        {
            ws.rt.maintenance_credit -= COST;
            merge_stats(&mut stats, &self.flush_locked_inner(ws, pub_seq, gc_h)?);
        }
        if let Some((tid, is_purge)) =
            self.pick_compaction_candidate(ws, false, gc_h, elide, &BTreeSet::new())
            && ws.rt.maintenance_credit >= COST
        {
            ws.rt.maintenance_credit -= COST;
            merge_stats(
                &mut stats,
                &self.compact_table_inner(ws, tid, is_purge, false, pub_seq, gc_h, elide)?,
            );
        }
        if ws
            .catalog
            .vlogs
            .values()
            .any(|v| v.total_bytes > 0 && v.dead_bytes.saturating_mul(2) >= v.total_bytes)
            && ws.rt.maintenance_credit >= COST
        {
            ws.rt.maintenance_credit -= COST;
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

    /// Flushes MemTable, compacts all `.sty` segments per table (and purges dropped tables),
    /// compacts eligible `VLOG` files, drains `PendingFree`, and unlinks retired files.
    pub fn compact_all(&self) -> Result<CompactStats, DbError> {
        self.with_write_permit(|ws| {
            let (pub_seq, gc_h, elide) = self.gc_params();
            let mut total = self.flush_locked_inner(ws, pub_seq, gc_h)?;
            let mut compacted = BTreeSet::new();
            while let Some((tid, is_purge)) =
                self.pick_compaction_candidate(ws, true, gc_h, elide, &compacted)
            {
                compacted.insert(tid);
                merge_stats(
                    &mut total,
                    &self.compact_table_inner(ws, tid, is_purge, true, pub_seq, gc_h, elide)?,
                );
            }
            merge_stats(
                &mut total,
                &self.gc_vlogs_inner(ws, true, pub_seq, gc_h, elide)?,
            );
            if ws.roots.pages[4] != 0 {
                let r = self.apply_cow_and_flip(ws, &[], &[], pub_seq, gc_h, None, &[])?;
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
        let _permit = (!self.opts.read_only && self.state() == EngineState::Ready)
            .then(|| WritePermit::acquire(&self.write_busy));
        let vfs = self.vfs.as_ref();
        let slot = read_superblock_quorum(vfs.open_read_only(CURRENT_FILE_NAME)?.as_ref())?;
        let mut cat = ManifestLog::open_at_checkpoint(
            vfs,
            slot.active_manifest_id,
            slot.active_manifest_valid_len,
            slot.active_manifest_crc32c_masked,
            true,
        )?
        .state;
        let idx_ro = open_ro(vfs, &SegmentKind::Index.file_name(slot.index_file_id))?;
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
        let clean = (slot.state_flags & SUPERBLOCK_FLAG_CLEAN_SHUTDOWN) != 0;
        let strict_dur = (slot.state_flags & SUPERBLOCK_FLAG_STRICT_DURABILITY) != 0;

        let mut dir_names = vfs.read_dir_names()?;
        dir_names.sort();
        let wal_ids =
            collect_live_wal_ids(&dir_names, slot.min_live_wal_id.max(cat.min_live_wal_id))?;
        let (mut vlog_readers, mut vlog_floors) = open_vlogs(vfs, &cat)?;
        replay_wal_segments(
            vfs,
            &wal_ids,
            (slot.checkpoint_commit_seq, !clean, strict_dur, false),
            &mut cat,
            None,
            &mut vlog_readers,
            &mut vlog_floors,
            None,
            |_, _, _| Ok(()),
        )?;
        let mut sty_counts = BTreeMap::new();
        for (&sid, smeta) in &cat.segments {
            let (_, sty) = open_sty(vfs, sid, cat.tables.get(&smeta.table_id))?;
            sty.validate(&InlineExecutor, &NeverCancel)?;
            sty_counts.insert(sid, sty.meta().row_count());
        }
        if roots.pages[1] != 0 {
            for (mk, val) in
                scan_prefix_from(idx_ro.as_ref(), slot.page_size_exp, roots.root(1), &[])?
            {
                let (uk, _) = split_mvcc_key(&mk)?;
                let lv = LeafValue::decode(&val)?;
                match lv.storage_tier {
                    STORAGE_TIER_STY_SEG => {
                        let rc = sty_counts
                            .get(&lv.segment_id)
                            .copied()
                            .ok_or(DbError::CorruptIndex("B+Tree leaf references missing .sty"))?;
                        ensure!(
                            u64::from(lv.row_ordinal) < rc,
                            DbError::CorruptIndex("RowLocator OOB")
                        );
                    }
                    STORAGE_TIER_VLOG_INLINE => {
                        let ptr = lv
                            .vlog_ptr
                            .ok_or(DbError::CorruptIndex("missing VLogPtr"))?;
                        let vf = vlog_readers
                            .get(&ptr.vlog_file_id)
                            .ok_or(DbError::CorruptIndex("missing VLog"))?;
                        let (_, _, alen) = read_vlog_frame_with_len(vf.as_ref(), ptr, Some(uk))?;
                        let end = ptr
                            .frame_offset
                            .checked_add(alen)
                            .ok_or(DbError::CorruptVLog("end ovf"))?;
                        let fl = vlog_floors.entry(ptr.vlog_file_id).or_insert(0);
                        *fl = (*fl).max(end);
                    }
                    _ => {}
                }
            }
        }
        let max_vid = cat.vlogs.keys().next_back().copied();
        for (&vid, vf) in &vlog_readers {
            let floor = vlog_floors.get(&vid).copied().unwrap_or(0);
            verify_vlog_file(vf.as_ref(), vid, floor, !clean && max_vid == Some(vid))?;
        }
        let live_wals: BTreeSet<_> = wal_ids.into_iter().collect();
        let known = build_live_file_set(&slot, &cat, &live_wals, true);
        if clean
            && dir_names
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
                    let (segment_count, row_count_estimate) = ws
                        .catalog
                        .segments
                        .values()
                        .filter(|s| s.table_id == def.table_id)
                        .fold((0, 0u64), |(c, r), s| {
                            (c + 1, r.saturating_add(s.row_count))
                        });
                    TableStatus {
                        def: def.clone(),
                        segment_count,
                        row_count_estimate,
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
                live_wal_segments: ws.rt.live_wal_ids.len(),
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
        self.with_write_permit(|ws| {
            let (pub_seq, gc_h, _) = self.gc_params();
            let _ = self.flush_locked_inner(ws, pub_seq, gc_h)?;
            if ws.roots.pages[4] != 0 {
                let _ = self.apply_cow_and_flip(ws, &[], &[], pub_seq, gc_h, None, &[])?;
            }
            let _ = self.unlink_retired_inner(ws, gc_h)?;
            self.persist_superblock_flip(ws, &[], ws.roots, ws.index_allocated_pages, None, true)?;
            ws.rt._lock = None;
            Ok(())
        })?;
        self.state_flag.store(STATE_CLOSED, Ordering::Release);
        Ok(())
    }

    // ---- Shared Law-3 Superblock Flip, Commit & Maintenance Internals ----

    #[allow(clippy::too_many_arguments)]
    fn build_next_superblock(
        &self,
        ws: &WriterState,
        new_roots: CowRoots,
        new_alloc: u64,
        ckpt: Option<(CommitSeq, SegmentId)>,
        clean: bool,
        mid: SegmentId,
        mlen: u64,
        mcrc: u32,
    ) -> Result<SuperblockSlot, DbError> {
        let mut next = ws.current_slot;
        next.slot_index = next.next_slot_index();
        next.generation = next
            .generation
            .checked_add(1)
            .ok_or(DbError::CorruptSuperblock("gen ovf"))?;
        next.state_flags = if clean {
            SUPERBLOCK_FLAG_CLEAN_SHUTDOWN
        } else {
            0
        } | if self.opts.durability == Durability::Immediate {
            SUPERBLOCK_FLAG_STRICT_DURABILITY
        } else {
            0
        };
        if let Some((s, w)) = ckpt {
            (next.checkpoint_commit_seq, next.min_live_wal_id) = (s, w);
        }
        (next.next_tx_id, next.next_file_id) =
            (self.next_tx_id.load(Ordering::Acquire), ws.next_file_id);
        (
            next.active_manifest_id,
            next.active_manifest_valid_len,
            next.active_manifest_crc32c_masked,
        ) = (mid, mlen, mcrc);
        (next.index_allocated_pages, next.root_pages, next.root_crcs) =
            (new_alloc, new_roots.pages, new_roots.crcs);
        (next.logical_clock_watermark, next.live_rows) =
            (self.logical_clock.load(Ordering::Acquire), ws.live_rows);
        Ok(next)
    }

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
            .rt
            .manifest
            .as_mut()
            .ok_or(DbError::CorruptManifest("missing ManifestLog"))?;
        let mlog_ckpt = mlog.checkpoint();
        let all_edits: Vec<_> = ws
            .rt
            .pending_manifest_edits
            .iter()
            .chain(edits)
            .cloned()
            .collect();
        let (mlen, mcrc) = self.guard_write(mlog.append_edits(&all_edits))?;
        self.guard_sync(mlog.sync_data())?;
        let mid = mlog.manifest_id();
        let next =
            self.build_next_superblock(ws, new_roots, new_alloc, ckpt, clean, mid, mlen, mcrc)?;
        let cur = ws
            .rt
            .current_file
            .as_ref()
            .ok_or(DbError::InvalidArgument("missing CURRENT"))?;
        if let Err(e) = self.guard_write(write_superblock_slot(cur.as_ref(), &next)) {
            if self.state() == EngineState::Ready
                && ws
                    .rt
                    .manifest
                    .as_mut()
                    .unwrap()
                    .rollback(mlog_ckpt)
                    .is_err()
            {
                self.poison_io();
                return Err(DbError::IoPoisoned);
            }
            return Err(e);
        }
        self.guard_sync(cur.sync_data().map_err(DbError::from))?;
        ws.btree.on_superblock_synced();
        ws.rt.pending_manifest_edits.clear();
        for e in edits {
            ws.catalog.apply_edit(e.clone())?;
        }
        (ws.roots, ws.index_allocated_pages, ws.current_slot) = (new_roots, new_alloc, next);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_cow_and_flip(
        &self,
        ws: &mut WriterState,
        pk_ops: &[(Vec<u8>, Option<Vec<u8>>)],
        edits: &[VersionEdit],
        pub_seq: CommitSeq,
        gc_h: CommitSeq,
        ckpt: Option<(CommitSeq, SegmentId)>,
        staged: &[String],
    ) -> Result<u64, DbError> {
        let res = (|| -> Result<u64, DbError> {
            let (nr, na, rec) = self.guard_write(ws.btree.apply_batch(
                ws.roots,
                ws.index_allocated_pages,
                PageDomain::Pk,
                pub_seq,
                pk_ops,
                gc_h,
            ))?;
            self.guard_sync(ws.btree.sync_data())?;
            self.persist_superblock_flip(ws, edits, nr, na, ckpt, false)?;
            self.publish_view(ws);
            Ok(rec)
        })();
        if res.is_err() {
            self.cleanup_staged_if_ready(staged);
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn write_sty_and_index(
        &self,
        ws: &mut WriterState,
        def: &TableDef,
        level: u8,
        entries: &[(Vec<u8>, CommitSeq, Vec<ScalarValue>)],
        shadowed_ords: &[usize],
        pk_ops: &mut Vec<(Vec<u8>, Option<Vec<u8>>)>,
        edits: &mut Vec<VersionEdit>,
        staged_segs: &mut Vec<(SegmentId, StyEntry)>,
    ) -> Result<(), DbError> {
        let seg_id = ws.alloc_file_id();
        let meta = self.write_sty_segment(seg_id, def, level, entries, shadowed_ords)?;
        for (ord, (uk, seq, _)) in entries.iter().enumerate() {
            pk_ops.push((
                mvcc_key(uk, *seq)?,
                Some(LeafValue::encode_sty(seg_id, ord as u32)?),
            ));
        }
        staged_segs.push((seg_id, open_sty(self.vfs.as_ref(), seg_id, Some(def))?));
        edits.push(VersionEdit::AddSegment(meta));
        Ok(())
    }

    fn create_synced_vlog(&self, vid: SegmentId) -> Result<VLogWriter, DbError> {
        let vw = self.guard_write(VLogWriter::create_unsynced(self.vfs.as_ref(), vid))?;
        self.guard_sync(vw.sync_data())?;
        self.sync_dir()?;
        Ok(vw)
    }

    fn ensure_active_vlog(
        &self,
        ws: &mut WriterState,
        edits: &mut Vec<VersionEdit>,
        created_vlogs: &mut Vec<SegmentId>,
    ) -> Result<(), DbError> {
        if ws
            .rt
            .active_vlog
            .as_ref()
            .is_some_and(|v| !v.should_rollover(self.opts.vlog_rollover_bytes))
        {
            return Ok(());
        }
        if let Some(ref existing) = ws.rt.active_vlog {
            self.guard_sync(existing.sync_data())?;
        }
        let vid = ws.alloc_file_id();
        ws.rt.active_vlog = Some(self.create_synced_vlog(vid)?);
        created_vlogs.push(vid);
        ws.rt.vlog_readers.insert(
            vid,
            open_ro(self.vfs.as_ref(), &SegmentKind::VLog.file_name(vid))?,
        );
        edits.push(VersionEdit::AddVLog(VLogFileMeta {
            vlog_id: vid,
            total_bytes: 0,
            dead_bytes: 0,
        }));
        Ok(())
    }

    fn rollback_created_vlogs(
        &self,
        ws: &mut WriterState,
        created_vlogs: &[SegmentId],
        prev_vlog: Option<(SegmentId, u64)>,
    ) {
        if self.state() != EngineState::Ready {
            return;
        }
        if !created_vlogs.is_empty() {
            ws.rt.active_vlog = None;
            let names: Vec<_> = created_vlogs
                .iter()
                .map(|&vid| {
                    ws.rt.vlog_readers.remove(&vid);
                    SegmentKind::VLog.file_name(vid)
                })
                .collect();
            self.cleanup_staged_if_ready(&names);
            if let Some((pid, plen)) = prev_vlog
                && let Ok(f) = self.vfs.open_file(&SegmentKind::VLog.file_name(pid))
                && let Ok(mut vw) = VLogWriter::open_append(f, pid)
            {
                let _ = vw.truncate_unsynced(plen);
                ws.rt.active_vlog = Some(vw);
            }
        } else if let Some((pid, plen)) = prev_vlog
            && let Some(ref mut vw) = ws.rt.active_vlog
            && vw.file_id() == pid
            && vw.len() > plen
        {
            let _ = vw.truncate_unsynced(plen);
        }
    }

    fn commit_overlay_with_permit(
        &self,
        overlay: TxOverlay,
        opt_check: Option<OptCheck<'_>>,
    ) -> Result<CommitSeq, TxError> {
        self.check_state(true)?;
        if overlay.ops.is_empty() {
            let cur_pub = self.published_commit_seq.load(Ordering::Acquire);
            if let Some((snap, ckeys, ctbls, cnames)) = opt_check
                && self
                    .writer
                    .with(|ws| ws.has_write_conflict(snap, cur_pub, ckeys, ctbls, cnames))?
            {
                return Err(TxError::WriteConflict);
            }
            return Ok(cur_pub);
        }
        let (new_seq, written_bytes) = self
            .writer
            .with(|ws| self.commit_locked(ws, overlay, opt_check))?;
        if self.opts.auto_maintenance_mult > 0 && written_bytes > 0 {
            let budget = written_bytes.saturating_mul(self.opts.auto_maintenance_mult);
            if let Err(DbError::IoPoisoned) = self
                .writer
                .with(|ws| self.step_maintenance_inner(ws, budget))
            {
                return Err(TxError::IoPoisoned);
            }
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
        if let Some((snap, ck, ct, cn)) = opt_check {
            ensure!(
                !ws.has_write_conflict(snap, cur_pub, ck, ct, cn)?,
                TxError::WriteConflict
            );
        }
        let commit_seq = cur_pub
            .checked_add(1)
            .ok_or(DbError::CorruptWalInterior("seq ovf"))?;
        let tx_id = self.next_tx_id.fetch_add(1, Ordering::AcqRel);
        let prev_vlog = ws.rt.active_vlog.as_ref().map(|v| (v.file_id(), v.len()));
        let mut created_vlogs = Vec::new();
        let (mut st_tables, mut st_names, mut st_next_tid) = (
            ws.catalog.tables.clone(),
            ws.catalog.table_names.clone(),
            ws.catalog.next_table_id,
        );
        let (mut wal_ops, mut new_mem) = (Vec::with_capacity(overlay.ops.len()), BTreeMap::new());
        let (mut mem_added, mut written_bytes, mut live_delta, mut wrote_vlog) =
            (0usize, 0usize, 0i64, false);
        let (mut wkeys, mut ddl_t, mut cnames, mut edits, mut vdead) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());

        let stage_res: Result<(), TxError> = (|| {
            for op in overlay.ops {
                let is_put = matches!(op, OverlayOp::Put(..));
                match op {
                    OverlayOp::CreateTable(mut def) => {
                        ensure!(
                            !st_names.contains_key(&def.name),
                            TxError::Db(DbError::AlreadyExists(def.name))
                        );
                        if def.table_id == 0 || st_tables.contains_key(&def.table_id) {
                            def.table_id = st_next_tid.max(1);
                        }
                        let tid = def.table_id;
                        st_next_tid = st_next_tid.max(tid.saturating_add(1));
                        def.validate()?;
                        st_names.insert(def.name.clone(), tid);
                        st_tables.insert(tid, def.clone());
                        ddl_t.push(tid);
                        cnames.push(def.name.clone());
                        edits.push(VersionEdit::CreateTable(def.clone()));
                        wal_ops.push(WalOp::CreateTable(def));
                    }
                    OverlayOp::DropTable(name) => {
                        let Some(tid) = st_names.remove(&name) else {
                            return Err(TxError::Db(DbError::NotFound(name)));
                        };
                        st_tables.remove(&tid);
                        ddl_t.push(tid);
                        edits.push(VersionEdit::DropTable(tid));
                        wal_ops.push(WalOp::DropTable(tid));
                    }
                    OverlayOp::Put(table_name, mut user_key, row)
                    | OverlayOp::Delete(table_name, mut user_key, row) => {
                        let Some(&tid) = st_names.get(&table_name) else {
                            return Err(TxError::Db(DbError::NotFound(table_name)));
                        };
                        user_key[0..4].copy_from_slice(&tid.to_be_bytes());
                        let rbytes = is_put
                            .then(|| {
                                let mut rb = Vec::new();
                                encode_row_payload(&row, &mut rb).map(|()| rb)
                            })
                            .transpose()?;
                        if let Some(p) = find_latest_vlog_ptr(ws, &user_key, cur_pub)? {
                            vdead.push((p.vlog_file_id, u64::from(p.stored_val_len) + 32));
                        }
                        written_bytes = written_bytes
                            .saturating_add(user_key.len() + rbytes.as_ref().map_or(0, Vec::len));
                        let mk = mvcc_key(&user_key, commit_seq)?;
                        wkeys.push(user_key.clone());
                        let (entry, wop) = match rbytes {
                            Some(rb) if rb.len() >= self.opts.vlog_threshold_bytes => {
                                self.ensure_active_vlog(ws, &mut edits, &mut created_vlogs)?;
                                let vw = ws.rt.active_vlog.as_mut().unwrap();
                                let ptr = self.guard_write(
                                    vw.append_frame(commit_seq, &user_key, &rb, true),
                                )?;
                                wrote_vlog = true;
                                (
                                    MemEntry::PutVLog(ptr),
                                    WalOp::PutVLogPtr(tid, user_key, ptr),
                                )
                            }
                            Some(rb) => (
                                MemEntry::PutInline(rb.clone()),
                                WalOp::PutInline(tid, user_key, rb),
                            ),
                            None => (MemEntry::Delete, WalOp::DeleteKey(tid, user_key)),
                        };
                        mem_added = mem_added.saturating_add(mk.len() + entry.est_bytes());
                        new_mem.insert(mk, entry);
                        wal_ops.push(wop);
                        live_delta += if is_put { 1 } else { -1 };
                    }
                }
            }
            Ok(())
        })();
        if let Err(e) = stage_res {
            self.rollback_created_vlogs(ws, &created_vlogs, prev_vlog);
            return Err(e);
        }
        if wrote_vlog && let Some(ref vw) = ws.rt.active_vlog {
            self.guard_sync(vw.sync_data())?;
            let (vid, nlen) = (vw.file_id(), vw.len());
            let bump: u64 = vdead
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
                .min(nlen);
            edits.push(VersionEdit::UpdateVLogStats(VLogFileMeta {
                vlog_id: vid,
                total_bytes: nlen,
                dead_bytes: dead,
            }));
        }
        let batch = WalCommitBatch {
            tx_id,
            commit_seq,
            prev_commit_seq_low32: cur_pub as u32,
            ops: wal_ops,
        };
        let wal = ws
            .rt
            .wal
            .as_mut()
            .ok_or(DbError::InvalidArgument("WAL writer closed"))?;
        if let Err(e) = self.guard_write(wal.append_batch(&batch, true, false)) {
            self.rollback_created_vlogs(ws, &created_vlogs, prev_vlog);
            return Err(TxError::from(e));
        }
        if self.opts.durability == Durability::Immediate {
            self.guard_sync(wal.sync_data())?;
        }
        for e in edits {
            ws.rt.pending_manifest_edits.push(e.clone());
            apply_catalog_edit(&mut ws.catalog, Some(&mut ws.rt.tables_mvcc), commit_seq, e)?;
        }
        for (vid, d) in vdead {
            ws.bump_vlog_dead(vid, d);
        }
        ws.live_rows = add_signed(ws.live_rows, live_delta);
        ws.push_mem_layer(new_mem, mem_added);
        ws.rt.conflict_ring.record(commit_seq, wkeys, ddl_t, cnames);
        self.publish_view(ws);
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
        for l in &ws.rt.mem_layers {
            for (k, v) in l.iter() {
                flat.insert(k.clone(), v.clone());
            }
        }
        if flat.is_empty() && ws.current_slot.checkpoint_commit_seq == pub_seq {
            return Ok(stats);
        }
        let (mut per_tbl, mut shadowed, mut pk_ops) = (
            BTreeMap::<TableId, Vec<(Vec<u8>, CommitSeq, Vec<ScalarValue>)>>::new(),
            BTreeMap::<TableId, Vec<usize>>::new(),
            Vec::new(),
        );
        let (mut seg_del_updates, mut seen_uk) = (
            BTreeMap::<SegmentId, Vec<u8>>::new(),
            BTreeSet::<Vec<u8>>::new(),
        );
        let idx_r = ws.btree.reader_arc();
        for (mk, entry) in &flat {
            let (uk, seq) = split_mvcc_key(mk)?;
            if uk.len() < 4 {
                return Err(DbError::CorruptIndex("truncated table_id"));
            }
            let tid = u32::from_be_bytes(uk[0..4].as_chunks::<4>().0[0]);
            let is_shadowed = !seen_uk.insert(uk.to_vec());
            if !is_shadowed
                && ws.roots.pages[1] != 0
                && let Some((_, prev_raw)) = seek_mvcc_from(
                    idx_r.as_ref(),
                    ws.btree.page_size_exp(),
                    ws.roots.root(1),
                    uk,
                    seq.saturating_sub(1),
                )?
            {
                let prev_lv = LeafValue::decode(&prev_raw)?;
                if prev_lv.storage_tier == STORAGE_TIER_STY_SEG
                    && let Some(sm) = ws.catalog.segments.get(&prev_lv.segment_id)
                {
                    let bm = seg_del_updates
                        .entry(sm.seg_id)
                        .or_insert_with(|| sm.deleted_bitmap.clone());
                    set_bitmap_bit(bm, prev_lv.row_ordinal as usize);
                }
            }
            match entry {
                MemEntry::PutInline(b) => {
                    if let Some(vt) = ws.rt.tables_mvcc.get(&tid) {
                        let list = per_tbl.entry(tid).or_default();
                        if is_shadowed {
                            shadowed.entry(tid).or_default().push(list.len());
                        }
                        list.push((uk.to_vec(), seq, decode_row_payload(b, &vt.def.columns)?));
                        stats.flushed_rows += 1;
                    }
                }
                MemEntry::PutVLog(ptr) => {
                    pk_ops.push((mk.clone(), Some(LeafValue::encode_vlog(*ptr)?)));
                    stats.flushed_rows += 1;
                }
                MemEntry::Delete => pk_ops.push((mk.clone(), Some(LeafValue::encode_tomb()?))),
            }
        }
        let mut edits: Vec<_> = seg_del_updates
            .into_iter()
            .map(|(sid, bm)| VersionEdit::UpdateSegmentDeletes(sid, bm))
            .collect();
        let (mut staged_segs, mut staged_names) = (Vec::new(), Vec::new());
        for (tid, entries) in per_tbl {
            if let Some(def) = ws.rt.tables_mvcc.get(&tid).map(|v| v.def.clone()) {
                let sh = shadowed.remove(&tid).unwrap_or_default();
                if let Err(e) = self.write_sty_and_index(
                    ws,
                    &def,
                    0,
                    &entries,
                    &sh,
                    &mut pk_ops,
                    &mut edits,
                    &mut staged_segs,
                ) {
                    staged_names.extend(
                        staged_segs
                            .iter()
                            .map(|(s, _)| SegmentKind::Sty.file_name(*s)),
                    );
                    self.cleanup_staged_if_ready(&staged_names);
                    return Err(e);
                }
            }
        }
        staged_names.extend(
            staged_segs
                .iter()
                .map(|(s, _)| SegmentKind::Sty.file_name(*s)),
        );
        if let Some(ref vw) = ws.rt.active_vlog {
            self.guard_sync(vw.sync_data())?;
            let vid = vw.file_id();
            edits.push(VersionEdit::UpdateVLogStats(VLogFileMeta {
                vlog_id: vid,
                total_bytes: vw.len(),
                dead_bytes: ws.catalog.vlogs.get(&vid).map_or(0, |m| m.dead_bytes),
            }));
        }
        let (new_wal_id, old_wals) = (
            ws.alloc_file_id(),
            ws.rt.live_wal_ids.iter().copied().collect::<Vec<_>>(),
        );
        if let Some(ref wal) = ws.rt.wal {
            self.guard_sync(wal.sync_data())?;
        }
        let wname = SegmentKind::Wal.file_name(new_wal_id);
        staged_names.push(wname.clone());
        let staged_wal = match self.guard_write(BlockLogWriter::create(
            self.vfs.as_ref(),
            &wname,
            new_wal_id,
        )) {
            Ok(w) => {
                self.guard_sync(w.sync_data())?;
                self.sync_dir()?;
                w
            }
            Err(e) => {
                self.cleanup_staged_if_ready(&staged_names);
                return Err(e);
            }
        };
        edits.push(VersionEdit::SetMinLiveWal(new_wal_id));
        stats.reclaimed_pages = self.apply_cow_and_flip(
            ws,
            &pk_ops,
            &edits,
            pub_seq,
            gc_h,
            Some((pub_seq, new_wal_id)),
            &staged_names,
        )?;
        ws.rt.sty_readers.extend(staged_segs);
        ws.rt.wal = Some(staged_wal);
        ws.rt.mem_layers.clear();
        ws.rt.mem_bytes = 0;
        ws.rt.live_wal_ids.clear();
        ws.rt.live_wal_ids.insert(new_wal_id);
        self.publish_view(ws);

        let mut unlinked = 0usize;
        for ow in old_wals {
            unlinked += usize::from(remove_ignore_not_found(
                self.vfs.as_ref(),
                &SegmentKind::Wal.file_name(ow),
            )?);
        }
        if self.opts.manifest_rollover_bytes > 0
            && ws.current_slot.active_manifest_valid_len >= self.opts.manifest_rollover_bytes
        {
            unlinked += self.rollover_manifest(ws)?;
        }
        if unlinked > 0 {
            self.sync_dir()?;
        }
        stats.unlinked_files = unlinked.saturating_add(self.unlink_retired_inner(ws, gc_h)?);
        Ok(stats)
    }

    fn rollover_manifest(&self, ws: &mut WriterState) -> Result<usize, DbError> {
        let next_mid = ws.alloc_file_id();
        let (new_mlog, new_len, new_crc) = self.guard_write(
            ManifestLog::create_snapshot_unsynced(self.vfs.as_ref(), next_mid, &ws.catalog),
        )?;
        self.guard_sync(new_mlog.sync_data())?;
        self.sync_dir()?;
        let next_slot = self.build_next_superblock(
            ws,
            ws.roots,
            ws.index_allocated_pages,
            None,
            false,
            next_mid,
            new_len,
            new_crc,
        )?;
        let cur = ws.rt.current_file.as_ref().unwrap().as_ref();
        if let Err(e) = self.guard_write(write_superblock_slot(cur, &next_slot)) {
            drop(new_mlog);
            self.cleanup_staged_if_ready(&[SegmentKind::Manifest.file_name(next_mid)]);
            return Err(e);
        }
        self.guard_sync(cur.sync_data().map_err(DbError::from))?;
        let old_mid = ws.rt.manifest.as_ref().unwrap().manifest_id();
        (ws.rt.manifest, ws.current_slot) = (Some(new_mlog), next_slot);
        Ok(usize::from(remove_ignore_not_found(
            self.vfs.as_ref(),
            &SegmentKind::Manifest.file_name(old_mid),
        )?))
    }

    fn write_sty_segment(
        &self,
        seg_id: SegmentId,
        def: &TableDef,
        level: u8,
        entries: &[(Vec<u8>, CommitSeq, Vec<ScalarValue>)],
        shadowed_ords: &[usize],
    ) -> Result<StySegmentMeta, DbError> {
        let vfs = self.vfs.as_ref();
        let seg_name = SegmentKind::Sty.file_name(seg_id);
        let file = self.guard_write(vfs.create_file(&seg_name).map_err(DbError::from))?;
        let names: Vec<&str> = def
            .columns
            .iter()
            .map(|c| c.name.as_str())
            .chain(["__dbsty_seq", "__dbsty_op"])
            .collect();
        let schema: Vec<_> = def
            .columns
            .iter()
            .map(|c| c.logical_type.clone())
            .chain([LogicalType::UInt64, LogicalType::Int32])
            .collect();
        let (min_seq, max_seq) = (
            entries.iter().map(|(_, s, _)| *s).min().unwrap_or(0),
            entries.iter().map(|(_, s, _)| *s).max().unwrap_or(0),
        );
        let mut opts = StyWriteOptions::default()
            .with_sorted_by_pk(true)
            .with_immutable_dbsty_segment(true);
        opts.writer_epoch = max_seq;
        let map_e = |e: crate::model::write::WriteError| match e {
            crate::model::write::WriteError::Io(io) => DbError::from(io),
            crate::model::write::WriteError::OutOfMemory => DbError::OutOfMemory,
            _ => DbError::InvalidArgument("write .sty failed"),
        };
        let write_res: Result<(), DbError> = (|| {
            let (mut writer, mut sink) =
                (StyWriter::new(opts), WriteAtByteWrite::new(file.as_ref()));
            self.guard_write(writer.begin(&names, &schema, &mut sink).map_err(map_e))?;
            for chunk in entries.chunks(BATCH_SIZE) {
                let rows: Vec<_> = chunk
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
                self.guard_write(
                    writer
                        .write_batch(&rows_to_owned_batch(&rows, &schema)?, &mut sink)
                        .map_err(map_e),
                )?;
            }
            self.guard_write(writer.finish(&mut sink).map_err(map_e))?;
            self.guard_sync(file.sync_data().map_err(DbError::from))?;
            self.sync_dir()
        })();
        drop(file);
        if let Err(e) = write_res {
            self.cleanup_staged_if_ready(&[seg_name]);
            return Err(e);
        }
        let mut deleted_bitmap = vec![0u8; entries.len().div_ceil(8)];
        for &ord in shadowed_ords {
            set_bitmap_bit(&mut deleted_bitmap, ord);
        }
        Ok(StySegmentMeta {
            seg_id,
            table_id: def.table_id,
            level,
            row_count: entries.len() as u64,
            min_user_key: entries.first().map_or_else(Vec::new, |(k, _, _)| k.clone()),
            max_user_key: entries.last().map_or_else(Vec::new, |(k, _, _)| k.clone()),
            min_seq,
            max_seq,
            deleted_bitmap,
        })
    }

    fn is_dropped_unpinned(&self, ws: &WriterState, tid: TableId, gc_h: CommitSeq) -> bool {
        !ws.catalog.tables.contains_key(&tid)
            && ws
                .rt
                .tables_mvcc
                .get(&tid)
                .is_none_or(|vt| vt.dropped_seq.is_some_and(|d| d < gc_h))
    }

    fn pick_compaction_candidate(
        &self,
        ws: &WriterState,
        force_all: bool,
        gc_h: CommitSeq,
        elide: bool,
        skip: &BTreeSet<TableId>,
    ) -> Option<(TableId, bool)> {
        if let Some(s) =
            ws.catalog.segments.values().find(|s| {
                !skip.contains(&s.table_id) && self.is_dropped_unpinned(ws, s.table_id, gc_h)
            })
        {
            return Some((s.table_id, true));
        }
        if force_all
            && let Some(&tid) = ws
                .rt
                .tables_mvcc
                .keys()
                .find(|&&t| !skip.contains(&t) && self.is_dropped_unpinned(ws, t, gc_h))
        {
            return Some((tid, true));
        }
        let mut per_tbl = BTreeMap::<TableId, (usize, usize, bool, bool)>::new();
        for s in ws.catalog.segments.values() {
            if skip.contains(&s.table_id) || !ws.catalog.tables.contains_key(&s.table_id) {
                continue;
            }
            let e = per_tbl.entry(s.table_id).or_insert((0, 0, false, false));
            (e.0, e.1, e.2) = (
                e.0 + 1,
                e.1 + usize::from(s.level == 0),
                e.2 | (s.level < 3),
            );
            let del: u64 = s
                .deleted_bitmap
                .iter()
                .map(|b| u64::from(b.count_ones()))
                .sum();
            e.3 |= elide && s.row_count > 0 && del.saturating_mul(4) >= s.row_count;
        }
        let trigger = self.opts.l0_compaction_trigger.max(2);
        per_tbl
            .into_iter()
            .find(|&(_, (total, l0, low, high_del))| {
                if force_all {
                    total >= 2 || low || high_del
                } else {
                    high_del || l0 >= trigger
                }
            })
            .map(|(tid, _)| (tid, false))
    }

    #[allow(clippy::too_many_arguments)]
    fn compact_table_inner(
        &self,
        ws: &mut WriterState,
        tid: TableId,
        is_purge: bool,
        force_all: bool,
        pub_seq: CommitSeq,
        gc_h: CommitSeq,
        elide_tomb: bool,
    ) -> Result<CompactStats, DbError> {
        let mut stats = CompactStats::default();
        let inputs: Vec<_> = ws
            .catalog
            .segments
            .values()
            .filter(|s| s.table_id == tid)
            .cloned()
            .collect();
        if is_purge {
            let mut pk_ops = Vec::new();
            if ws.roots.pages[1] != 0 {
                for (mk, val) in scan_prefix_from(
                    ws.btree.reader_arc().as_ref(),
                    ws.btree.page_size_exp(),
                    ws.roots.root(1),
                    &tid.to_be_bytes(),
                )? {
                    if let Some(p) = LeafValue::decode(&val)?.vlog_ptr {
                        ws.bump_vlog_dead(p.vlog_file_id, u64::from(p.stored_val_len) + 32);
                    }
                    pk_ops.push((mk, None));
                }
            }
            let edits: Vec<_> = inputs
                .iter()
                .map(|s| VersionEdit::RetireSegment(s.seg_id, pub_seq))
                .collect();
            ws.rt.tables_mvcc.remove(&tid);
            if !pk_ops.is_empty() || !edits.is_empty() {
                stats.reclaimed_pages =
                    self.apply_cow_and_flip(ws, &pk_ops, &edits, pub_seq, gc_h, None, &[])?;
                stats.merged_segments = inputs.len().max(usize::from(!pk_ops.is_empty()));
                stats.unlinked_files = self.unlink_retired_inner(ws, gc_h)?;
            }
            return Ok(stats);
        }

        let Some(def) = ws.rt.tables_mvcc.get(&tid).map(|v| v.def.clone()) else {
            return Ok(stats);
        };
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
        let mut pk_ops = Vec::new();
        let (mut sty_reqs, mut surv_meta, mut shadowed, mut seen_uk) = (
            BTreeMap::<SegmentId, Vec<(usize, u64)>>::new(),
            Vec::new(),
            Vec::new(),
            BTreeSet::<Vec<u8>>::new(),
        );
        for (uk, seq, lv) in
            prune_mvcc_btree(ws, &tid.to_be_bytes(), gc_h, elide_tomb, &mut pk_ops)?
        {
            let is_sh = !seen_uk.insert(uk.clone());
            if lv.storage_tier == STORAGE_TIER_STY_SEG && in_ids.contains(&lv.segment_id) {
                if is_sh {
                    shadowed.push(surv_meta.len());
                }
                sty_reqs
                    .entry(lv.segment_id)
                    .or_default()
                    .push((surv_meta.len(), u64::from(lv.row_ordinal)));
                surv_meta.push((uk, seq));
            }
        }
        let proj: Vec<usize> = (0..def.columns.len()).collect();
        let fetched = fetch_batched_sty(sty_reqs, surv_meta.len(), &proj, &NeverCancel, |sid| {
            ws.rt
                .sty_readers
                .get(&sid)
                .map(|(_, r)| Arc::clone(r))
                .ok_or_else(|| DbError::MissingLiveSegment(SegmentKind::Sty.file_name(sid)))
        })?;
        let surv_sty: Vec<_> = surv_meta
            .into_iter()
            .zip(fetched)
            .filter_map(|((u, s), r)| r.map(|v| (u, s, v)))
            .collect();
        let (mut edits, mut staged_segs) = (Vec::new(), Vec::new());
        if !surv_sty.is_empty() {
            self.write_sty_and_index(
                ws,
                &def,
                tgt_lvl,
                &surv_sty,
                &shadowed,
                &mut pk_ops,
                &mut edits,
                &mut staged_segs,
            )?;
        }
        edits.extend(
            inputs
                .iter()
                .map(|s| VersionEdit::RetireSegment(s.seg_id, pub_seq)),
        );
        let staged_names: Vec<_> = staged_segs
            .iter()
            .map(|(s, _)| SegmentKind::Sty.file_name(*s))
            .collect();
        stats.reclaimed_pages =
            self.apply_cow_and_flip(ws, &pk_ops, &edits, pub_seq, gc_h, None, &staged_names)?;
        ws.rt.sty_readers.extend(staged_segs);
        self.publish_view(ws);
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
        let (mut live_ptrs, mut pk_ops, mut pinned_mem) =
            (BTreeSet::new(), Vec::new(), BTreeSet::new());
        for (_, _, lv) in prune_mvcc_btree(ws, &[], gc_h, elide_tomb, &mut pk_ops)? {
            if let Some(p) = lv.vlog_ptr {
                live_ptrs.insert((p.vlog_file_id, p.frame_offset));
            }
        }
        for l in &ws.rt.mem_layers {
            for e in l.values() {
                if let MemEntry::PutVLog(p) = e {
                    live_ptrs.insert((p.vlog_file_id, p.frame_offset));
                    pinned_mem.insert(p.vlog_file_id);
                }
            }
        }
        let cands: Vec<SegmentId> = ws
            .catalog
            .vlogs
            .values()
            .filter(|v| {
                v.total_bytes > 0
                    && !pinned_mem.contains(&v.vlog_id)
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
        let (mut edits, mut staged_dest) = (Vec::new(), None);
        if !cands.is_empty() {
            let dest_id = ws.alloc_file_id();
            let mut dest = self.create_synced_vlog(dest_id)?;
            for &src_id in &cands {
                let src_ra = open_ro(self.vfs.as_ref(), &SegmentKind::VLog.file_name(src_id))?;
                let reloc = match self.guard_write(compact_live_values(
                    src_ra.as_ref(),
                    src_id,
                    &mut dest,
                    true,
                    |p, _, _| live_ptrs.contains(&(p.vlog_file_id, p.frame_offset)),
                )) {
                    Ok(r) => r,
                    Err(e) => {
                        drop(dest);
                        self.cleanup_staged_if_ready(&[SegmentKind::VLog.file_name(dest_id)]);
                        return Err(e);
                    }
                };
                for (_, np, pk, seq) in reloc {
                    stats.vlog_relocated_bytes = stats
                        .vlog_relocated_bytes
                        .saturating_add(u64::from(np.stored_val_len));
                    pk_ops.push((mvcc_key(&pk, seq)?, Some(LeafValue::encode_vlog(np)?)));
                }
                edits.push(VersionEdit::RetireVLog(src_id, pub_seq));
            }
            if dest.len() > 0 {
                self.guard_sync(dest.sync_data())?;
                self.sync_dir()?;
                edits.push(VersionEdit::AddVLog(VLogFileMeta {
                    vlog_id: dest_id,
                    total_bytes: dest.len(),
                    dead_bytes: 0,
                }));
                staged_dest = Some((
                    dest_id,
                    dest,
                    open_ro(self.vfs.as_ref(), &SegmentKind::VLog.file_name(dest_id))?,
                ));
            } else {
                drop(dest);
                let _ = remove_ignore_not_found(
                    self.vfs.as_ref(),
                    &SegmentKind::VLog.file_name(dest_id),
                );
                self.sync_dir()?;
            }
        }
        let staged_names: Vec<_> = staged_dest
            .as_ref()
            .map(|(id, _, _)| SegmentKind::VLog.file_name(*id))
            .into_iter()
            .collect();
        stats.reclaimed_pages =
            self.apply_cow_and_flip(ws, &pk_ops, &edits, pub_seq, gc_h, None, &staged_names)?;
        if let Some((did, dest, ro)) = staged_dest {
            ws.rt.vlog_readers.insert(did, ro);
            ws.rt.active_vlog = Some(dest);
        } else if ws
            .rt
            .active_vlog
            .as_ref()
            .is_some_and(|v| cands.contains(&v.file_id()))
        {
            ws.rt.active_vlog = None;
        }
        self.publish_view(ws);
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
        let live = build_live_file_set(&ws.current_slot, &ws.catalog, &ws.rt.live_wal_ids, false);
        let (mut keep, mut drop_names) = (Vec::new(), Vec::new());
        for (rseq, name) in core::mem::take(&mut ws.catalog.retired_files) {
            if rseq >= gc_h {
                keep.push((rseq, name));
            } else if is_retirable_segment(&name) && !live.contains(&name) {
                match parse_segment_name(&name) {
                    Some((SegmentKind::Sty, id)) => {
                        ws.rt.sty_readers.remove(&id);
                    }
                    Some((SegmentKind::VLog, id)) => {
                        ws.rt.vlog_readers.remove(&id);
                    }
                    _ => {}
                }
                drop_names.push(name);
            }
        }
        ws.catalog.retired_files = keep;
        if drop_names.is_empty() {
            return Ok(0);
        }
        self.publish_view(ws);
        let mut unlinked = 0usize;
        for name in drop_names {
            unlinked += usize::from(remove_ignore_not_found(self.vfs.as_ref(), &name)?);
        }
        if unlinked > 0 {
            self.sync_dir()?;
            ws.rt
                .pending_manifest_edits
                .push(VersionEdit::ClearRetiredBefore(gc_h));
        }
        Ok(unlinked)
    }
}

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
        self.get_projected(table, pk, None)
    }
    pub(crate) fn get_projected(
        &self,
        table: &str,
        pk: &[ScalarValue],
        proj: Option<&[usize]>,
    ) -> Result<Option<Vec<ScalarValue>>, DbError> {
        let def = self.table_req(table)?;
        validate_pk_len(pk, def)?;
        let mut uk = Vec::new();
        encode_pk_key(def.table_id, pk, &mut uk)?;
        self.view.get_by_encoded_pk(
            self.engine.vfs.as_ref(),
            &def.columns,
            &uk,
            self.read_seq,
            proj,
        )
    }
    #[cfg(feature = "query-core")]
    pub(crate) fn count_visible_rows(
        &self,
        table: &str,
        cancel: &dyn CancelToken,
    ) -> Result<u64, DbError> {
        self.view
            .count_visible_rows(self.table_req(table)?, self.read_seq, cancel)
    }
    /// Scans all visible rows of `table` at this snapshot's commit sequence into columnar batches.
    pub fn scan_table(
        &self,
        table: &str,
        proj: Option<&[usize]>,
        cancel: &dyn CancelToken,
    ) -> Result<Vec<OwnedBatch>, DbError> {
        let def = self.table_req(table)?;
        if let Some(&[]) = proj {
            let mut rem = self.view.count_visible_rows(def, self.read_seq, cancel)? as usize;
            let (mut out, mut seq) = (Vec::new(), 0u64);
            while rem > 0 {
                let take = rem.min(BATCH_SIZE);
                out.push(VectorBatch::dense(Vec::new(), take, seq));
                (rem, seq) = (rem - take, seq + 1);
            }
            return Ok(out);
        }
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
    #[cfg(feature = "query-core")]
    pub(crate) fn table_cached_segments(
        &self,
        tid: TableId,
    ) -> Result<Vec<CachedSegTuple>, DbError> {
        self.view
            .segments
            .values()
            .filter(|s| s.table_id == tid)
            .map(|sm| {
                let (ra, sty) = self.view.get_sty(self.engine.vfs.as_ref(), sm.seg_id)?;
                Ok((sm.clone(), ra, sty.meta_arc()))
            })
            .collect()
    }
    #[cfg(feature = "query-core")]
    pub(crate) fn table_clean_info(&self, tid: TableId) -> (bool, bool, u64) {
        (
            self.view.table_has_mem_entries(tid, self.read_seq),
            !self.view.vlog_readers.is_empty(),
            self.view.live_rows,
        )
    }
}
impl Drop for ReadTx {
    fn drop(&mut self) {
        self.engine.snapshots.unpin(self.slot_idx);
    }
}

#[derive(Debug, Clone)]
enum OverlayOp {
    CreateTable(TableDef),
    DropTable(String),
    Put(String, Vec<u8>, Vec<ScalarValue>),
    Delete(String, Vec<u8>, Vec<ScalarValue>),
}
#[derive(Clone)]
enum OverlayVal {
    Put(Vec<ScalarValue>),
    Delete,
}

#[derive(Default)]
struct TxOverlay {
    ops: Vec<OverlayOp>,
    rows: BTreeMap<(String, Vec<u8>), OverlayVal>,
    read_lock_keys: BTreeSet<Vec<u8>>,
    read_lock_tables: BTreeSet<TableId>,
    write_conflict_keys: BTreeSet<Vec<u8>>,
    write_touched_tables: BTreeSet<TableId>,
    created_table_names: BTreeSet<String>,
    next_temp_tid: TableId,
}

impl TxOverlay {
    fn new() -> Self {
        Self::default()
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
                OverlayOp::DropTable(n) if n == name => return None,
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
        ensure!(
            self.resolve_table(view, seq, name).is_none(),
            TxError::Db(DbError::AlreadyExists(String::from(name)))
        );
        let tid = view
            .tables
            .keys()
            .copied()
            .max()
            .unwrap_or(0)
            .max(self.next_temp_tid)
            .saturating_add(1);
        self.next_temp_tid = tid;
        let def = TableDef {
            table_id: tid,
            name: String::from(name),
            columns: cols,
            pk_cols,
        };
        def.validate()?;
        self.created_table_names.insert(String::from(name));
        self.ops.push(OverlayOp::CreateTable(def));
        Ok(tid)
    }
    fn drop_table(
        &mut self,
        view: &PublishedView,
        seq: CommitSeq,
        name: &str,
    ) -> Result<(), TxError> {
        let (def, is_new) = self
            .resolve_table(view, seq, name)
            .ok_or_else(|| TxError::Db(DbError::NotFound(String::from(name))))?;
        self.rows.retain(|(t, _), _| t != name);
        if !is_new {
            self.write_touched_tables.insert(def.table_id);
        }
        self.ops.push(OverlayOp::DropTable(String::from(name)));
        Ok(())
    }
    fn track_write(&mut self, tid: TableId, is_new: bool, uk: &[u8]) {
        if !is_new {
            self.write_touched_tables.insert(tid);
            self.write_conflict_keys.insert(uk.to_vec());
        }
    }
    fn put(
        &mut self,
        view: &PublishedView,
        seq: CommitSeq,
        table: &str,
        row: Vec<ScalarValue>,
    ) -> Result<(), TxError> {
        let (def, is_new) = self
            .resolve_table(view, seq, table)
            .ok_or_else(|| TxError::Db(DbError::NotFound(String::from(table))))?;
        validate_row_against_cols(&row, &def.columns)?;
        let pk_vals: Vec<_> = def.pk_cols.iter().map(|&i| row[i].clone()).collect();
        let mut uk = Vec::new();
        encode_pk_key(def.table_id, &pk_vals, &mut uk)?;
        self.track_write(def.table_id, is_new, &uk);
        self.rows.insert(
            (String::from(table), uk.clone()),
            OverlayVal::Put(row.clone()),
        );
        self.ops.push(OverlayOp::Put(String::from(table), uk, row));
        Ok(())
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
        let (def, is_new, uk) = self.resolve_pk(view, seq, table, pk)?;
        self.track_write(def.table_id, is_new, &uk);
        self.rows
            .insert((String::from(table), uk.clone()), OverlayVal::Delete);
        self.ops
            .push(OverlayOp::Delete(String::from(table), uk, pk.to_vec()));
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
            Ok(None)
        } else {
            view.get_by_encoded_pk(vfs, &def.columns, &uk, seq, None)
        }
    }
    fn rollback_to(&mut self, view: &PublishedView, seq: CommitSeq, sp: usize) {
        if sp >= self.ops.len() {
            return;
        }
        self.ops.truncate(sp);
        let replay = core::mem::take(&mut self.ops);
        self.rows.clear();
        self.write_conflict_keys.clear();
        self.write_touched_tables.clear();
        self.created_table_names.clear();
        self.next_temp_tid = 0;
        for op in replay {
            let _ = match op {
                OverlayOp::CreateTable(d) => self
                    .create_table(view, seq, &d.name, d.columns, d.pk_cols)
                    .map(|_| ()),
                OverlayOp::DropTable(n) => self.drop_table(view, seq, &n),
                OverlayOp::Put(t, _, r) => self.put(view, seq, &t, r),
                OverlayOp::Delete(t, _, p) => self.delete(view, seq, &t, &p),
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
            let n = match &batch.sel {
                Some(sel) => {
                    for &p in sel {
                        self.overlay.put(
                            &self.view,
                            self.read_seq,
                            table,
                            row_from_batch(batch, p as usize),
                        )?;
                    }
                    sel.len()
                }
                None => {
                    for r in 0..batch.raw_len {
                        self.overlay.put(
                            &self.view,
                            self.read_seq,
                            table,
                            row_from_batch(batch, r),
                        )?;
                    }
                    batch.raw_len
                }
            };
            Ok(n)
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
        let (def, is_new, uk) = self
            .overlay
            .resolve_pk(&self.view, self.read_seq, table, pk)?;
        if !is_new {
            self.overlay.read_lock_tables.insert(def.table_id);
            self.overlay.read_lock_keys.insert(uk);
        }
        self.get(table, pk)
    }
    /// Validates First-Committer-Wins against commits since `read_seq` and commits atomically.
    pub fn commit(mut self) -> Result<CommitSeq, TxError> {
        let permit = WritePermit::acquire(&self.engine.write_busy);
        let mut overlay = core::mem::take(&mut self.overlay);
        let mut ckeys = core::mem::take(&mut overlay.write_conflict_keys);
        ckeys.extend(core::mem::take(&mut overlay.read_lock_keys));
        let mut ctbls = core::mem::take(&mut overlay.write_touched_tables);
        ctbls.extend(core::mem::take(&mut overlay.read_lock_tables));
        let cnames = core::mem::take(&mut overlay.created_table_names);
        let res = self
            .engine
            .commit_overlay_with_permit(overlay, Some((self.read_seq, &ckeys, &ctbls, &cnames)));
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

fn set_bitmap_bit(bm: &mut Vec<u8>, idx: usize) {
    let bi = idx / 8;
    if bm.len() <= bi {
        bm.resize(bi + 1, 0);
    }
    bm[bi] |= 1u8 << (idx % 8);
}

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
            (cur_uk, saw_anc) = (Some(uk.to_vec()), false);
        }
        let lv = LeafValue::decode(&val)?;
        let keep = if seq > gc_h {
            true
        } else if !saw_anc {
            saw_anc = true;
            !((lv.op_kind == ROW_OP_DELETE || lv.storage_tier == STORAGE_TIER_TOMBSTONE)
                && elide_tomb)
        } else {
            false
        };
        if !keep {
            pk_ops.push((mk, None));
            if let Some(p) = lv.vlog_ptr {
                ws.bump_vlog_dead(p.vlog_file_id, u64::from(p.stored_val_len) + 32);
            }
        } else {
            kept.push((uk.to_vec(), seq, lv));
        }
    }
    Ok(kept)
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
        SegmentKind::Manifest.file_name(slot.active_manifest_id),
        SegmentKind::Index.file_name(slot.index_file_id),
    ]);
    s.extend(wals.iter().map(|&id| SegmentKind::Wal.file_name(id)));
    s.extend(
        cat.segments
            .keys()
            .map(|&id| SegmentKind::Sty.file_name(id)),
    );
    s.extend(cat.vlogs.keys().map(|&id| SegmentKind::VLog.file_name(id)));
    if inc_ret {
        s.extend(cat.retired_files.iter().map(|(_, r)| r.clone()));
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
fn find_latest_vlog_ptr(
    ws: &WriterState,
    uk: &[u8],
    seq: CommitSeq,
) -> Result<Option<VLogPtr>, DbError> {
    let idx = ws.btree.reader_arc();
    Ok(
        match resolve_latest(
            &ws.rt.mem_layers,
            idx.as_ref(),
            ws.btree.page_size_exp(),
            ws.roots,
            uk,
            seq,
        )? {
            Some(RowSrc::VLog(p)) => Some(p),
            _ => None,
        },
    )
}
fn rows_to_owned_batch(
    rows: &[Vec<ScalarValue>],
    schema: &[LogicalType],
) -> Result<OwnedBatch, DbError> {
    let (mut cols, mut col_vals) = (Vec::new(), Vec::new());
    try_reserve_exact_checked(&mut cols, schema.len())?;
    try_reserve_exact_checked(&mut col_vals, rows.len())?;
    for (ci, ty) in schema.iter().enumerate() {
        col_vals.clear();
        col_vals.extend(rows.iter().map(|r| r[ci].clone()));
        cols.push(
            ColumnVector::try_from_scalars(ty.clone(), &col_vals).ok_or(DbError::OutOfMemory)?,
        );
    }
    Ok(VectorBatch::dense(cols, rows.len(), 0))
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
            r.scan_table("docs", None, &NeverCancel).unwrap()[0].columns[1]
                .slice_row_typed_scalar(0),
            v_scalar
        );
    }
}
