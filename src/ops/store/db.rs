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
    ByteWrite, CachePadded, CancelToken, InlineExecutor, IoError, NeverCancel, ReadAt, StoreFile,
    StoreLock, StoreVfs, SyncLock, WriteAtByteWrite,
};
use crate::io::checksum::xxh64_seed0;
#[cfg(feature = "query-core")]
use crate::model::columnar::BudgetAccount;
use crate::model::columnar::{
    BATCH_SIZE, ColumnVector, LogicalType, OwnedBatch, Sbbf256, ScalarValue, VariantRef,
    VectorBatch, decode_variant_framed,
};
use crate::model::write::FormatBatchWriter;

use super::btree::{
    CowBTreeStore, CowRoots, IdxPageCache, KvOp, PageDomain, prefix_upper_bound, scan_prefix_in,
    seek_mvcc_cached, seek_mvcc_in, verify_index_file,
};
use super::manifest::{
    CatalogState, ManifestLog, SidxSegmentMeta, StySegmentMeta, VLogFileMeta, VersionEdit,
    bootstrap_current_file, is_retirable_segment, read_superblock_quorum, write_superblock_slot,
};
use super::sidx::{
    Bm25fDocInput, MODE_HAS_TERMS, MemSearchDelta, SearchOptions, SidxBuildSpec, SidxReader,
    SidxWriter, bm25f_merge_hits, tokenize_unique, tokenize_utf8,
};
#[cfg(feature = "query-core")]
use super::sidx::{CandidateDocs, MemTrigramResult, TrigramQuery};
use super::vlog::{
    VLogPtr, VLogWriter, compact_live_values, read_vlog_frame_with_len, recover_vlog_tail,
    verify_vlog_file,
};
use super::wal::{BlockLogWriter, WalCommitBatch, WalOp, scan_block_log_with_mode};
use super::wire::{
    DEFAULT_WAL_BLOCK_EXP, LeafValue, ROW_OP_DELETE, ROW_OP_PUT, STORAGE_TIER_STY_SEG,
    STORAGE_TIER_TOMBSTONE, STORAGE_TIER_VLOG_INLINE, SUPERBLOCK_FLAG_CLEAN_SHUTDOWN,
    SUPERBLOCK_FLAG_STRICT_DURABILITY, SuperblockSlot, decode_row_payload, decode_sec_leaf,
    derive_db_uuid, encode_pk_key, encode_row_payload, encode_sec_put_val, encode_sec_user_key,
    mvcc_key, split_mvcc_key, try_reserve_exact_checked, write_lock_frame,
};
use super::{
    CURRENT_FILE_NAME, ColumnSpec, CommitSeq, CompactStats, DbError, DbOptions, DbStatus,
    Durability, EngineState, IndexDef, IndexId, IndexKind, LOCK_FILE_NAME, SegmentId, SegmentKind,
    TableDef, TableId, TableStatus, TxError, TxId, VerifyReport, ensure, parse_segment_name,
    seg_name_search, validate_row_against_cols, validate_scalar_against_col,
};

type MvccCatalog<'a> = (
    &'a mut BTreeMap<TableId, Versioned<TableDef>>,
    &'a mut BTreeMap<IndexId, Versioned<IndexDef>>,
);
type OptCheck<'a> = (
    CommitSeq,
    &'a BTreeSet<Vec<u8>>,
    &'a BTreeSet<TableId>,
    (&'a BTreeSet<String>, &'a BTreeSet<String>),
);
type PkRow = (Vec<u8>, Vec<ScalarValue>);
type StyEntry = (Arc<dyn ReadAt>, Arc<StyReader>);
type VlogMap = BTreeMap<SegmentId, Arc<dyn ReadAt>>;
type FlorMap = BTreeMap<SegmentId, u64>;
type ConflictSlot = (
    CommitSeq,
    Sbbf256,
    Vec<Vec<u8>>,
    Vec<TableId>,
    (Vec<String>, Vec<String>),
);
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
fn retire_sidx_for_index(
    cat: &CatalogState,
    iid: IndexId,
    seq: CommitSeq,
    out: &mut Vec<VersionEdit>,
) {
    for sm in cat.sidx_segments.values() {
        if sm.index_id == iid {
            out.push(VersionEdit::RetireSidx(sm.sidx_id, seq.max(sm.max_seq)));
        }
    }
}
fn open_sidx(
    vfs: &dyn StoreVfs,
    id: SegmentId,
    smeta: &SidxSegmentMeta,
    sty_rc: u64,
    expected_fc: Option<usize>,
) -> Result<Arc<SidxReader>, DbError> {
    let ra = open_ro(vfs, &seg_name_search(id))?;
    let sr = SidxReader::open(ra, Some(id), Some(smeta.bound_sty_id))?;
    let h = sr.header();
    ensure!(
        h.index_id == smeta.index_id
            && h.doc_count == smeta.doc_count
            && u64::from(h.doc_count) == sty_rc
            && h.min_seq == smeta.min_seq
            && h.max_seq == smeta.max_seq
            && (h.mode_flags & MODE_HAS_TERMS) != 0,
        DbError::CorruptSearch("sidx metadata mismatch")
    );
    if let Some(fc) = expected_fc {
        ensure!(
            usize::from(sr.field_count()?) == fc,
            DbError::CorruptSearch("sidx field_count mismatch")
        );
    }
    Ok(Arc::new(sr))
}
#[inline]
fn scalar_as_search_str(v: &ScalarValue) -> &str {
    match v {
        ScalarValue::Utf8(s) => s.as_str(),
        ScalarValue::Variant(b) => {
            match decode_variant_framed(b).and_then(|(m, val)| VariantRef::decode(m, val)) {
                Some(VariantRef::Str(s) | VariantRef::Binary(s)) => {
                    core::str::from_utf8(s).unwrap_or("")
                }
                _ => "",
            }
        }
        _ => "",
    }
}
fn staged_file_names(
    segs: &[(SegmentId, StyEntry)],
    sidxs: &[(SegmentId, Arc<SidxReader>)],
) -> Vec<String> {
    let mut ns = Vec::with_capacity(segs.len() + sidxs.len());
    ns.extend(segs.iter().map(|(s, _)| SegmentKind::Sty.file_name(*s)));
    ns.extend(sidxs.iter().map(|(s, _)| seg_name_search(*s)));
    ns
}
fn check_vlog_ptr_floor(
    vf: &dyn ReadAt,
    ptr: VLogPtr,
    uk: &[u8],
    floors: &mut FlorMap,
) -> Result<(), DbError> {
    let (_, _, alen) = read_vlog_frame_with_len(vf, ptr, Some(uk))?;
    let end = ptr
        .frame_offset
        .checked_add(alen)
        .ok_or(DbError::CorruptVLog("end ovf"))?;
    let fl = floors.entry(ptr.vlog_file_id).or_insert(0);
    *fl = (*fl).max(end);
    Ok(())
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
    for (sid, mut list) in reqs {
        if cancel.is_cancelled() {
            return Err(DbError::Cancelled);
        }
        list.sort_unstable_by_key(|&(_, o)| o);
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
    mvcc: Option<MvccCatalog<'_>>,
    seq: CommitSeq,
    edit: VersionEdit,
) -> Result<(), DbError> {
    if let Some((tm, im)) = mvcc {
        match &edit {
            VersionEdit::CreateTable(d) => {
                tm.insert(d.table_id, Versioned::born(d.clone(), seq));
            }
            VersionEdit::CreateIndex(d) => {
                im.insert(d.index_id, Versioned::born(d.clone(), seq));
            }
            VersionEdit::DropIndex(id) => {
                if let Some(v) = im.get_mut(id) {
                    v.dropped_seq = Some(seq);
                }
            }
            VersionEdit::DropTable(t, _) => {
                if let Some(v) = tm.get_mut(t) {
                    v.dropped_seq = Some(seq);
                }
                im.values_mut()
                    .filter(|v| v.def.table_id == *t && v.dropped_seq.is_none())
                    .for_each(|v| v.dropped_seq = Some(seq));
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
    mut mvcc: Option<MvccCatalog<'_>>,
    vlogs: (&mut VlogMap, &mut FlorMap),
    mut pending: Option<&mut Vec<VersionEdit>>,
    mut on_op: impl FnMut(CommitSeq, TxId, &WalOp, &CatalogState, &VlogMap) -> Result<(), DbError>,
) -> Result<(CommitSeq, u64, u64), DbError> {
    let ((ckpt_seq, allow_torn, strict_dur, trunc_rw), (vlogs, floors)) = (mode, vlogs);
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
                let ddl_edit = match op {
                    WalOp::CreateTable(d) => {
                        ensure!(
                            !cat.tables.contains_key(&d.table_id),
                            DbError::CorruptWalInterior("dup table_id")
                        );
                        Some(VersionEdit::CreateTable(d.clone()))
                    }
                    WalOp::DropTable(tid) => Some(VersionEdit::DropTable(*tid, batch.commit_seq)),
                    WalOp::CreateIndex(d) => {
                        ensure!(
                            !cat.indexes.contains_key(&d.index_id),
                            DbError::CorruptWalInterior("dup index_id")
                        );
                        Some(VersionEdit::CreateIndex(d.clone()))
                    }
                    WalOp::DropIndex { index_id, .. } => {
                        let mut rets = Vec::new();
                        retire_sidx_for_index(cat, *index_id, batch.commit_seq, &mut rets);
                        for re in rets {
                            if let Some(pe) = pending.as_deref_mut() {
                                pe.push(re.clone());
                            }
                            cat.apply_edit(re)?;
                        }
                        Some(VersionEdit::DropIndex(*index_id))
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
                        check_vlog_ptr_floor(vf.as_ref(), *ptr, user_key, floors)?;
                        None
                    }
                    WalOp::PutInline(..) | WalOp::DeleteKey(..) => None,
                };
                if let Some(e) = ddl_edit {
                    if let Some(pe) = pending.as_deref_mut() {
                        pe.push(e.clone());
                    }
                    let m = mvcc.as_mut().map(|(t, i)| (&mut **t, &mut **i));
                    apply_catalog_edit(cat, m, batch.commit_seq, e)?;
                }
                on_op(batch.commit_seq, batch.tx_id, op, cat, vlogs)?;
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
struct Versioned<T> {
    def: T,
    born_seq: CommitSeq,
    dropped_seq: Option<CommitSeq>,
}
impl<T> Versioned<T> {
    const fn born(def: T, born_seq: CommitSeq) -> Self {
        Self {
            def,
            born_seq,
            dropped_seq: None,
        }
    }
    fn visible_at(&self, seq: CommitSeq) -> bool {
        self.born_seq <= seq && self.dropped_seq.is_none_or(|d| seq < d)
    }
}

fn vis<K, T>(m: &BTreeMap<K, Versioned<T>>, seq: CommitSeq) -> impl Iterator<Item = &T> {
    m.values()
        .filter(move |v| v.visible_at(seq))
        .map(|v| &v.def)
}

fn lookup_mvcc_map<'a, V>(
    map: &'a BTreeMap<Vec<u8>, V>,
    probe: &[u8],
    uk: &[u8],
    seq: CommitSeq,
) -> Option<(CommitSeq, &'a V)> {
    let (k, v) = map
        .range::<[u8], _>((Bound::Included(probe), Bound::Unbounded))
        .next()?;
    let (k_uk, k_seq) = split_mvcc_key(k).ok()?;
    (k_uk == uk && k_seq <= seq).then_some((k_seq, v))
}

fn lookup_mvcc_layers<'a, V>(
    layers: &'a [Arc<BTreeMap<Vec<u8>, V>>],
    uk: &[u8],
    seq: CommitSeq,
) -> Result<Option<(CommitSeq, &'a V)>, DbError> {
    let probe = mvcc_key(uk, seq)?;
    Ok(layers
        .iter()
        .filter_map(|l| lookup_mvcc_map(l, &probe, uk, seq))
        .max_by_key(|&(s, _)| s))
}

#[derive(Clone, Copy)]
struct StoreRead<'a> {
    vfs: &'a dyn StoreVfs,
    idx: &'a IdxPageCache,
    exp: u8,
    roots: CowRoots,
    sty: &'a BTreeMap<SegmentId, StyEntry>,
    vlogs: &'a VlogMap,
}

impl<'a> StoreRead<'a> {
    fn resolve_latest<'m, M>(
        &self,
        dom: PageDomain,
        m: Option<(CommitSeq, &'m M)>,
        uk: &[u8],
        seq: CommitSeq,
    ) -> Result<Option<Result<&'m M, Vec<u8>>>, DbError> {
        let r = self.roots.root(dom.root_index());
        let b = if r.0 == 0 {
            None
        } else {
            seek_mvcc_cached(self.idx, dom, r, uk, seq)?
        };
        Ok(match (m, b) {
            (Some((ms, mv)), Some((bs, _))) if ms >= bs => Some(Ok(mv)),
            (Some((_, mv)), None) => Some(Ok(mv)),
            (_, Some((_, bv))) => Some(Err(bv)),
            (None, None) => None,
        })
    }
    fn resolve_pk(
        &self,
        m: Option<(CommitSeq, &MemEntry)>,
        uk: &[u8],
        seq: CommitSeq,
    ) -> Result<Option<RowSrc>, DbError> {
        match self.resolve_latest(PageDomain::Pk, m, uk, seq)? {
            Some(Ok(me)) => Ok(Some(me.to_row_src())),
            Some(Err(raw)) => Ok(Some(leaf_to_src(LeafValue::decode(&raw)?)?)),
            None => Ok(None),
        }
    }
    fn get_row(
        &self,
        layers: &[Arc<BTreeMap<Vec<u8>, MemEntry>>],
        cols: &[ColumnSpec],
        uk: &[u8],
        seq: CommitSeq,
        proj: Option<&[usize]>,
    ) -> Result<Option<Vec<ScalarValue>>, DbError> {
        let m = lookup_mvcc_layers(layers, uk, seq)?;
        match self.resolve_pk(m, uk, seq)? {
            Some(src) => self.decode_row_src(cols, uk, src, proj),
            None => Ok(None),
        }
    }
    fn resolve_sec_unique(
        &self,
        layers: &[Arc<BTreeMap<Vec<u8>, Vec<u8>>>],
        sec_uk: &[u8],
        seq: CommitSeq,
    ) -> Result<Option<Vec<u8>>, DbError> {
        let m = lookup_mvcc_layers(layers, sec_uk, seq)?;
        match self.resolve_latest(PageDomain::SecIdx, m, sec_uk, seq)? {
            Some(Ok(v)) => Ok(decode_sec_leaf(v)?.map(<[u8]>::to_vec)),
            Some(Err(v)) => Ok(decode_sec_leaf(&v)?.map(<[u8]>::to_vec)),
            None => Ok(None),
        }
    }
    fn decode_row_src(
        &self,
        cols: &[ColumnSpec],
        uk: &[u8],
        src: RowSrc,
        proj: Option<&[usize]>,
    ) -> Result<Option<Vec<ScalarValue>>, DbError> {
        if matches!(src, RowSrc::Delete) {
            return Ok(None);
        }
        if proj.is_some_and(<[usize]>::is_empty) {
            return Ok(Some(Vec::new()));
        }
        let project = |full: Vec<ScalarValue>| match proj {
            Some(p) => p.iter().map(|&c| full[c].clone()).collect(),
            None => full,
        };
        match src {
            RowSrc::Delete => unreachable!(),
            RowSrc::Inline(b) => Ok(Some(project(decode_row_payload(&b, cols)?))),
            RowSrc::VLog(ptr) => {
                let vf = self.vlogs.get(&ptr.vlog_file_id).cloned().map_or_else(
                    || open_ro(self.vfs, &SegmentKind::VLog.file_name(ptr.vlog_file_id)),
                    Ok,
                )?;
                let (_, pay, _) = read_vlog_frame_with_len(vf.as_ref(), ptr, Some(uk))?;
                Ok(Some(project(decode_row_payload(&pay, cols)?)))
            }
            RowSrc::Sty(sid, ord) => {
                let sty = self
                    .sty
                    .get(&sid)
                    .map(|(_, s)| Arc::clone(s))
                    .map_or_else(|| open_sty(self.vfs, sid, None).map(|(_, s)| s), Ok)?;
                let pv: Vec<usize> =
                    proj.map_or_else(|| (0..cols.len()).collect(), <[usize]>::to_vec);
                let b = sty.fetch_rows(
                    &[u64::from(ord)],
                    Some(&pv),
                    &StyReadOptions::default(),
                    &NeverCancel,
                )?;
                ensure!(
                    !b.is_empty(),
                    DbError::CorruptIndex("RowLocator ordinal OOB")
                );
                Ok(Some(row_from_batch(&b, 0)))
            }
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn merge_prefix<'b, V: 'b, R>(
        &self,
        dom: PageDomain,
        layers: impl IntoIterator<Item = &'b BTreeMap<Vec<u8>, V>>,
        prefix: &[u8],
        read_seq: CommitSeq,
        cancel: &dyn CancelToken,
        mut from_bt: impl FnMut(Vec<u8>) -> Result<R, DbError>,
        mut from_mem: impl FnMut(&V) -> R,
    ) -> Result<BTreeMap<Vec<u8>, (CommitSeq, R)>, DbError> {
        ensure!(!cancel.is_cancelled(), DbError::Cancelled);
        let (root, mut merged) = (
            self.roots.root(dom.root_index()),
            BTreeMap::<Vec<u8>, (CommitSeq, R)>::new(),
        );
        let mut put_vis = |uk: &[u8], s: CommitSeq, v: R| {
            if s <= read_seq && merged.get(uk).is_none_or(|(cs, _)| *cs < s) {
                merged.insert(uk.to_vec(), (s, v));
            }
        };
        if root.0 != 0 {
            for (mk, val) in scan_prefix_in(self.idx, self.exp, dom, root, prefix)? {
                ensure!(!cancel.is_cancelled(), DbError::Cancelled);
                let (uk, s) = split_mvcc_key(&mk)?;
                put_vis(uk, s, from_bt(val)?);
            }
        }
        let end = prefix_upper_bound(prefix);
        let hi = end.as_deref().map_or(Bound::Unbounded, Bound::Excluded);
        for layer in layers {
            for (mk, entry) in layer.range::<[u8], _>((Bound::Included(prefix), hi)) {
                let (uk, s) = split_mvcc_key(mk)?;
                put_vis(uk, s, from_mem(entry));
            }
        }
        Ok(merged)
    }
}

fn flatten_layers<V: Clone>(layers: &[Arc<BTreeMap<Vec<u8>, V>>]) -> BTreeMap<Vec<u8>, V> {
    layers
        .iter()
        .flat_map(|l| l.iter().map(|(k, v)| (k.clone(), v.clone())))
        .collect()
}

fn push_layer<V: Clone>(
    layers: &mut Vec<Arc<BTreeMap<Vec<u8>, V>>>,
    mem_bytes: &mut usize,
    layer: BTreeMap<Vec<u8>, V>,
    bytes: usize,
) {
    if layer.is_empty() {
        return;
    }
    *mem_bytes = mem_bytes.saturating_add(bytes);
    layers.push(Arc::new(layer));
    while layers.len() >= 2
        && layers[layers.len() - 2].len() <= layers[layers.len() - 1].len().saturating_mul(2)
    {
        let (top, prev) = (layers.pop().unwrap(), layers.pop().unwrap());
        let mut merged = (*prev).clone();
        merged.extend(top.iter().map(|(k, v)| (k.clone(), v.clone())));
        layers.push(Arc::new(merged));
    }
}

fn active_indexes(
    indexes: &BTreeMap<IndexId, IndexDef>,
    tid: TableId,
    search: bool,
) -> Vec<IndexDef> {
    indexes
        .values()
        .filter(|i| i.table_id == tid && ((i.kind == IndexKind::Search) == search))
        .cloned()
        .collect()
}
fn search_field_names(idx: &IndexDef, def: &TableDef) -> Vec<String> {
    idx.cols
        .iter()
        .map(|&c| def.columns[c].name.clone())
        .collect()
}
fn upsert_mem_search(
    deltas: &mut BTreeMap<IndexId, Arc<MemSearchDelta>>,
    idxs: &[IndexDef],
    uk: &[u8],
    row: Option<&[ScalarValue]>,
) {
    let mut texts = Vec::new();
    for idx in idxs {
        let d = Arc::make_mut(
            deltas
                .entry(idx.index_id)
                .or_insert_with(|| Arc::new(MemSearchDelta::new(idx.cols.len()))),
        );
        if let Some(r) = row {
            texts.clear();
            texts.extend(idx.cols.iter().map(|&c| scalar_as_search_str(&r[c])));
            d.upsert_doc(uk.to_vec(), &texts);
        } else {
            d.remove_doc(uk);
        }
    }
}
fn populate_mem_search_from_layers<'a>(
    deltas: &mut BTreeMap<IndexId, Arc<MemSearchDelta>>,
    idx: &IndexDef,
    def: &TableDef,
    layers: impl IntoIterator<Item = &'a BTreeMap<Vec<u8>, MemEntry>>,
    rctx: &StoreRead<'_>,
) -> Result<(), DbError> {
    let (pfx, mut latest) = (
        def.table_id.to_be_bytes(),
        BTreeMap::<Vec<u8>, (CommitSeq, RowSrc)>::new(),
    );
    let end = prefix_upper_bound(&pfx);
    let hi = end.as_deref().map_or(Bound::Unbounded, Bound::Excluded);
    for layer in layers {
        for (mk, entry) in layer.range::<[u8], _>((Bound::Included(pfx.as_slice()), hi)) {
            let (uk, seq) = split_mvcc_key(mk)?;
            match latest.get_mut(uk) {
                Some((s, src)) if seq > *s => (*s, *src) = (seq, entry.to_row_src()),
                None => {
                    latest.insert(uk.to_vec(), (seq, entry.to_row_src()));
                }
                _ => {}
            }
        }
    }
    deltas
        .entry(idx.index_id)
        .or_insert_with(|| Arc::new(MemSearchDelta::new(idx.cols.len())));
    for (uk, (_, src)) in latest {
        if let Some(row) = rctx.decode_row_src(&def.columns, &uk, src, None)? {
            upsert_mem_search(deltas, core::slice::from_ref(idx), &uk, Some(&row));
        }
    }
    Ok(())
}

#[cfg(feature = "query-core")]
pub(crate) enum SearchFilterOp {
    Trigram(TrigramQuery),
    FullText {
        query: String,
        col_name: Option<String>,
    },
}
#[cfg(feature = "query-core")]
impl SearchFilterOp {
    fn eval_sidx(&self, sr: &SidxReader) -> Result<CandidateDocs, DbError> {
        Ok(match self {
            Self::Trigram(tq) => sr.eval_trigram(tq)?,
            Self::FullText { query, col_name } => {
                CandidateDocs::Docs(sr.eval_col_fulltext_and(query, col_name.as_deref())?)
            }
        })
    }
    fn eval_mem(&self, d: &MemSearchDelta) -> MemTrigramResult {
        match self {
            Self::Trigram(tq) => d.eval_trigram(tq),
            Self::FullText { query, .. } => MemTrigramResult::Keys(
                d.eval_terms(&tokenize_unique(query), true)
                    .into_iter()
                    .map(|c| c.key)
                    .collect(),
            ),
        }
    }
}

fn backfill_sec_index(
    def: &IndexDef,
    rows: impl IntoIterator<Item = (Vec<u8>, Vec<ScalarValue>)>,
    mut sec_out: Option<&mut BTreeMap<Vec<u8>, Vec<u8>>>,
) -> Result<(), TxError> {
    let mut seen = BTreeSet::new();
    for (pk_uk, row) in rows {
        if let Some(sec_uk) = encode_sec_user_key(def, &row, &pk_uk)? {
            ensure!(
                def.kind != IndexKind::Unique || seen.insert(sec_uk.clone()),
                TxError::UniqueViolation {
                    index: def.name.clone()
                }
            );
            if let Some(out) = sec_out.as_deref_mut() {
                out.insert(sec_uk, encode_sec_put_val(&pk_uk)?);
            }
        }
    }
    Ok(())
}

fn flush_sec_batch(
    seq: CommitSeq,
    batch_sec: &mut BTreeMap<Vec<u8>, Vec<u8>>,
    out: &mut BTreeMap<Vec<u8>, Vec<u8>>,
    bytes: &mut usize,
) -> Result<(), DbError> {
    for (k, v) in core::mem::take(batch_sec) {
        let mk = mvcc_key(&k, seq)?;
        *bytes = bytes.saturating_add(mk.len() + v.len() + 24);
        out.insert(mk, v);
    }
    Ok(())
}

fn check_unique_owner(
    idx: &IndexDef,
    sec_uk: &[u8],
    pk_uk: &[u8],
    staged: &BTreeMap<Vec<u8>, Vec<u8>>,
    lookup_base: impl FnOnce() -> Result<Option<Vec<u8>>, DbError>,
) -> Result<(), TxError> {
    let owner = match staged.get(sec_uk) {
        Some(raw) => decode_sec_leaf(raw)?.map(<[u8]>::to_vec),
        None => lookup_base()?,
    };
    ensure!(
        owner.as_deref().is_none_or(|opk| opk == pk_uk),
        TxError::UniqueViolation {
            index: idx.name.clone()
        }
    );
    Ok(())
}

fn apply_sec_row_delta(
    indexes: &[IndexDef],
    pk_uk: &[u8],
    old_row: Option<&[ScalarValue]>,
    new_row: Option<&[ScalarValue]>,
    sec_out: &mut BTreeMap<Vec<u8>, Vec<u8>>,
    mut check_unique: impl FnMut(&IndexDef, &[u8], &BTreeMap<Vec<u8>, Vec<u8>>) -> Result<(), TxError>,
) -> Result<(), TxError> {
    let mut deltas = Vec::with_capacity(indexes.len());
    for idx in indexes {
        let ok = old_row
            .map(|r| encode_sec_user_key(idx, r, pk_uk))
            .transpose()?
            .flatten();
        let nk = new_row
            .map(|r| encode_sec_user_key(idx, r, pk_uk))
            .transpose()?
            .flatten();
        if ok != nk {
            if idx.kind == IndexKind::Unique
                && let Some(ref k) = nk
            {
                check_unique(idx, k, sec_out)?;
            }
            deltas.push((ok, nk));
        }
    }
    for (ok, nk) in deltas {
        if let Some(k) = ok {
            sec_out.insert(k, vec![ROW_OP_DELETE]);
        }
        if let Some(k) = nk {
            sec_out.insert(k, encode_sec_put_val(pk_uk)?);
        }
    }
    Ok(())
}

#[derive(Clone)]
pub(crate) enum RowSrc {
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

pub(crate) struct StyDeltaPlan {
    pub shadowed_by_seg: BTreeMap<SegmentId, Vec<u32>>,
    pub mem_live: Vec<(Vec<u8>, RowSrc)>,
}

struct PublishedView {
    roots: CowRoots,
    page_size_exp: u8,
    next_table_id: TableId,
    next_index_id: IndexId,
    #[cfg(feature = "query-core")]
    live_rows: u64,
    index_cache: Arc<IdxPageCache>,
    mem_layers: Vec<Arc<BTreeMap<Vec<u8>, MemEntry>>>,
    mem_sec_layers: Vec<Arc<BTreeMap<Vec<u8>, Vec<u8>>>>,
    mem_search: BTreeMap<IndexId, Arc<MemSearchDelta>>,
    mem_search_seq: CommitSeq,
    tables: BTreeMap<TableId, Versioned<TableDef>>,
    indexes: BTreeMap<IndexId, Versioned<IndexDef>>,
    segments: BTreeMap<SegmentId, StySegmentMeta>,
    sidx_segments: BTreeMap<SegmentId, SidxSegmentMeta>,
    sty_readers: BTreeMap<SegmentId, StyEntry>,
    sidx_readers: BTreeMap<SegmentId, Arc<SidxReader>>,
    vlog_readers: BTreeMap<SegmentId, Arc<dyn ReadAt>>,
}

impl PublishedView {
    fn ctx<'a>(&'a self, vfs: &'a dyn StoreVfs) -> StoreRead<'a> {
        StoreRead {
            vfs,
            idx: self.index_cache.as_ref(),
            exp: self.page_size_exp,
            roots: self.roots,
            sty: &self.sty_readers,
            vlogs: &self.vlog_readers,
        }
    }
    fn table_by_name(&self, name: &str, seq: CommitSeq) -> Option<&TableDef> {
        vis(&self.tables, seq).find(|t| t.name == name)
    }
    fn get_sty(&self, vfs: &dyn StoreVfs, id: SegmentId) -> Result<StyEntry, DbError> {
        self.sty_readers
            .get(&id)
            .cloned()
            .map_or_else(|| open_sty(vfs, id, None), Ok)
    }
    fn table_has_mem_entries(&self, tid: TableId, read_seq: CommitSeq) -> bool {
        let pfx = tid.to_be_bytes();
        let end = prefix_upper_bound(&pfx);
        let hi = end.as_deref().map_or(Bound::Unbounded, Bound::Excluded);
        self.mem_layers.iter().any(|l| {
            l.range::<[u8], _>((Bound::Included(pfx.as_slice()), hi))
                .any(|(mk, _)| split_mvcc_key(mk).is_ok_and(|(_, s)| s <= read_seq))
        })
    }
    fn single_clean_sty(&self, tid: TableId, read_seq: CommitSeq) -> Option<&StySegmentMeta> {
        if self.mem_search_seq != read_seq
            || !self.vlog_readers.is_empty()
            || self.table_has_mem_entries(tid, read_seq)
        {
            return None;
        }
        let mut it = self.segments.values().filter(|s| s.table_id == tid);
        let seg = it.next()?;
        (it.next().is_none()
            && seg.max_seq <= read_seq
            && seg.deleted_bitmap.iter().all(|&b| b == 0))
        .then_some(seg)
    }
    fn can_stream_sty_delta(&self, tid: TableId, read_seq: CommitSeq) -> bool {
        if self.mem_search_seq != read_seq || !self.vlog_readers.is_empty() {
            return false;
        }
        let mut any = false;
        for s in self.segments.values().filter(|s| s.table_id == tid) {
            if s.max_seq > read_seq {
                return false;
            }
            any = true;
        }
        any
    }
    fn collect_sty_delta(
        &self,
        tid: TableId,
        read_seq: CommitSeq,
        cancel: &dyn CancelToken,
    ) -> Result<StyDeltaPlan, DbError> {
        let pfx = tid.to_be_bytes();
        let end = prefix_upper_bound(&pfx);
        let hi = end.as_deref().map_or(Bound::Unbounded, Bound::Excluded);
        let mut latest = BTreeMap::<Vec<u8>, (CommitSeq, RowSrc)>::new();
        for l in &self.mem_layers {
            ensure!(!cancel.is_cancelled(), DbError::Cancelled);
            for (mk, entry) in l.range::<[u8], _>((Bound::Included(pfx.as_slice()), hi)) {
                let (uk, s) = split_mvcc_key(mk)?;
                if s <= read_seq && latest.get(uk).is_none_or(|(cs, _)| *cs < s) {
                    latest.insert(uk.to_vec(), (s, entry.to_row_src()));
                }
            }
        }
        let mut shadowed_by_seg = BTreeMap::<SegmentId, Vec<u32>>::new();
        let mut mem_live = Vec::new();
        let pk_root = self.roots.root(PageDomain::Pk.root_index());
        for (uk, (_, src)) in latest {
            ensure!(!cancel.is_cancelled(), DbError::Cancelled);
            if pk_root.0 != 0
                && let Some((_, raw)) = seek_mvcc_cached(
                    self.index_cache.as_ref(),
                    PageDomain::Pk,
                    pk_root,
                    &uk,
                    read_seq,
                )?
                && let RowSrc::Sty(sid, ord) = leaf_to_src(LeafValue::decode(&raw)?)?
            {
                shadowed_by_seg.entry(sid).or_default().push(ord);
            }
            if !matches!(src, RowSrc::Delete) {
                mem_live.push((uk, src));
            }
        }
        Ok(StyDeltaPlan {
            shadowed_by_seg,
            mem_live,
        })
    }
    fn visible_sources(
        &self,
        vfs: &dyn StoreVfs,
        tid: TableId,
        seq: CommitSeq,
        cancel: &dyn CancelToken,
    ) -> Result<BTreeMap<Vec<u8>, (CommitSeq, RowSrc)>, DbError> {
        self.ctx(vfs).merge_prefix(
            PageDomain::Pk,
            self.mem_layers.iter().map(Arc::as_ref),
            &tid.to_be_bytes(),
            seq,
            cancel,
            |v| leaf_to_src(LeafValue::decode(&v)?),
            MemEntry::to_row_src,
        )
    }
    fn materialize_sources(
        &self,
        vfs: &dyn StoreVfs,
        def: &TableDef,
        surviving: Vec<(Vec<u8>, RowSrc)>,
        proj: &[usize],
        cancel: &dyn CancelToken,
    ) -> Result<Vec<PkRow>, DbError> {
        let mut sty_reqs = BTreeMap::<SegmentId, Vec<(usize, u64)>>::new();
        for (i, (_, src)) in surviving.iter().enumerate() {
            if let RowSrc::Sty(sid, ord) = *src {
                sty_reqs.entry(sid).or_default().push((i, u64::from(ord)));
            }
        }
        let mut rows = fetch_batched_sty(sty_reqs, surviving.len(), proj, cancel, |sid| {
            Ok(self.get_sty(vfs, sid)?.1)
        })?;
        let (ctx, mut out) = (self.ctx(vfs), Vec::with_capacity(surviving.len()));
        for (i, (uk, src)) in surviving.into_iter().enumerate() {
            ensure!(!cancel.is_cancelled(), DbError::Cancelled);
            let row = match src {
                RowSrc::Sty(_, _) => rows[i].take().unwrap(),
                RowSrc::Delete => continue,
                other => ctx
                    .decode_row_src(&def.columns, &uk, other, Some(proj))?
                    .unwrap(),
            };
            out.push((uk, row));
        }
        Ok(out)
    }
    fn collect_visible_rows_with_pks(
        &self,
        vfs: &dyn StoreVfs,
        def: &TableDef,
        read_seq: CommitSeq,
        projection: Option<&[usize]>,
        cancel: &dyn CancelToken,
    ) -> Result<Vec<PkRow>, DbError> {
        let proj: Vec<usize> = match projection {
            Some(p) if p.iter().any(|&c| c >= def.columns.len()) => {
                return Err(DbError::InvalidArgument("projection OOB"));
            }
            Some(p) => p.to_vec(),
            None => (0..def.columns.len()).collect(),
        };
        let surviving: Vec<_> = self
            .visible_sources(vfs, def.table_id, read_seq, cancel)?
            .into_iter()
            .filter_map(|(uk, (_, src))| (!matches!(src, RowSrc::Delete)).then_some((uk, src)))
            .collect();
        self.materialize_sources(vfs, def, surviving, &proj, cancel)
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
        created_names: (Vec<String>, Vec<String>),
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
        created: (&BTreeSet<String>, &BTreeSet<String>),
    ) -> bool {
        self.slots.iter().any(|(seq, f, ks, dt, (ctn, cin))| {
            *seq > snap
                && (dt.iter().any(|t| tables.contains(t))
                    || ctn.iter().any(|n| created.0.contains(n))
                    || cin.iter().any(|n| created.1.contains(n))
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
    mem_sec_layers: Vec<Arc<BTreeMap<Vec<u8>, Vec<u8>>>>,
    mem_search: BTreeMap<IndexId, Arc<MemSearchDelta>>,
    mem_bytes: usize,
    tables_mvcc: BTreeMap<TableId, Versioned<TableDef>>,
    indexes_mvcc: BTreeMap<IndexId, Versioned<IndexDef>>,
    sty_readers: BTreeMap<SegmentId, StyEntry>,
    sidx_readers: BTreeMap<SegmentId, Arc<SidxReader>>,
    vlog_readers: BTreeMap<SegmentId, Arc<dyn ReadAt>>,
    conflict_ring: ConflictRing,
    maintenance_credit: usize,
    live_wal_ids: BTreeSet<SegmentId>,
    /// WAL-backed DDL/VLog edits flushed to `MANIFEST` ONLY when `checkpoint_commit_seq` advances.
    pending_wal_edits: Vec<VersionEdit>,
    /// Maintenance-only edits (e.g. `ClearRetiredBefore`) safe on any superblock flip.
    pending_maint_edits: Vec<VersionEdit>,
}

struct WriterState {
    current_slot: SuperblockSlot,
    catalog: CatalogState,
    btree: CowBTreeStore,
    roots: CowRoots,
    index_allocated_pages: u64,
    next_file_id: SegmentId,
    live_rows: u64,
    published_seq: CommitSeq,
    rt: WriterRuntime,
}

impl WriterState {
    fn alloc_file_id(&mut self) -> SegmentId {
        let id = self.next_file_id;
        self.next_file_id = self.next_file_id.saturating_add(1);
        id
    }
    fn apply_vdead(&mut self, vdead: impl IntoIterator<Item = (SegmentId, u64)>) {
        for (vid, bytes) in vdead {
            if let Some(vm) = self.catalog.vlogs.get_mut(&vid) {
                vm.dead_bytes = vm.dead_bytes.saturating_add(bytes).min(vm.total_bytes);
            }
        }
    }
    fn has_write_conflict(
        &self,
        snap: CommitSeq,
        cur_pub: CommitSeq,
        keys: &BTreeSet<Vec<u8>>,
        tables: &BTreeSet<TableId>,
        created: (&BTreeSet<String>, &BTreeSet<String>),
    ) -> Result<bool, DbError> {
        if cur_pub <= snap {
            return Ok(false);
        }
        if cur_pub - snap <= CONFLICT_RING_LEN as u64 {
            return Ok(self
                .rt
                .conflict_ring
                .has_conflict(snap, keys, tables, created));
        }
        if tables.iter().any(|t| {
            self.rt
                .tables_mvcc
                .get(t)
                .is_some_and(|vt| vt.born_seq > snap || vt.dropped_seq.is_some_and(|d| d > snap))
                || self.rt.indexes_mvcc.values().any(|vi| {
                    vi.def.table_id == *t
                        && (vi.born_seq > snap || vi.dropped_seq.is_some_and(|d| d > snap))
                })
        }) || created.0.iter().any(|n| {
            self.rt
                .tables_mvcc
                .values()
                .any(|vt| vt.def.name == *n && vt.born_seq > snap)
        }) || created.1.iter().any(|n| {
            self.rt
                .indexes_mvcc
                .values()
                .any(|vi| vi.def.name == *n && vi.born_seq > snap)
        }) {
            return Ok(true);
        }
        let idx_r = self.btree.reader_arc();
        for k in keys {
            if lookup_mvcc_layers(&self.rt.mem_layers, k, cur_pub)?.is_some_and(|(s, _)| s > snap)
                || (self.roots.pages[1] != 0
                    && seek_mvcc_in(
                        idx_r.as_ref(),
                        self.btree.page_size_exp(),
                        PageDomain::Pk,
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
    fn ctx<'a>(&'a self, vfs: &'a dyn StoreVfs, idx: &'a IdxPageCache) -> StoreRead<'a> {
        StoreRead {
            vfs,
            idx,
            exp: self.btree.page_size_exp(),
            roots: self.roots,
            sty: &self.rt.sty_readers,
            vlogs: &self.rt.vlog_readers,
        }
    }
    fn build_published_view(&self) -> Arc<PublishedView> {
        Arc::new(PublishedView {
            roots: self.roots,
            page_size_exp: self.btree.page_size_exp(),
            next_table_id: self.catalog.next_table_id,
            next_index_id: self.catalog.next_index_id,
            #[cfg(feature = "query-core")]
            live_rows: self.live_rows,
            index_cache: self.btree.page_cache(),
            mem_layers: self.rt.mem_layers.clone(),
            mem_sec_layers: self.rt.mem_sec_layers.clone(),
            mem_search: self.rt.mem_search.clone(),
            mem_search_seq: self.published_seq,
            tables: self.rt.tables_mvcc.clone(),
            indexes: self.rt.indexes_mvcc.clone(),
            segments: self.catalog.segments.clone(),
            sidx_segments: self.catalog.sidx_segments.clone(),
            sty_readers: self.rt.sty_readers.clone(),
            sidx_readers: self.rt.sidx_readers.clone(),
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
        let (mut pending_wal_edits, mut pending_maint_edits) = (Vec::new(), Vec::new());
        let mut sty_readers = BTreeMap::new();
        for (&sid, smeta) in &catalog.segments {
            let entry = open_sty(vfs.as_ref(), sid, catalog.tables.get(&smeta.table_id))?;
            ensure!(
                smeta.row_count == entry.1.meta().row_count(),
                DbError::CorruptManifest("segment row_count mismatch")
            );
            sty_readers.insert(sid, entry);
        }
        let mut sidx_readers = BTreeMap::new();
        for (&sid, smeta) in &catalog.sidx_segments {
            let sty_rc = sty_readers
                .get(&smeta.bound_sty_id)
                .map(|(_, s)| s.meta().row_count())
                .ok_or(DbError::CorruptSearch("sidx bound to missing .sty"))?;
            let exp_fc = catalog.indexes.get(&smeta.index_id).map(|i| i.cols.len());
            sidx_readers.insert(sid, open_sidx(vfs.as_ref(), sid, smeta, sty_rc, exp_fc)?);
        }
        let (mut vlog_readers, mut vlog_floors) = open_vlogs(vfs.as_ref(), &catalog)?;
        let mut tables_mvcc: BTreeMap<TableId, Versioned<TableDef>> = catalog
            .tables
            .iter()
            .map(|(&tid, d)| (tid, Versioned::born(d.clone(), 0)))
            .collect();
        let mut indexes_mvcc: BTreeMap<IndexId, Versioned<IndexDef>> = catalog
            .indexes
            .iter()
            .map(|(&iid, d)| (iid, Versioned::born(d.clone(), 0)))
            .collect();

        // P4: Scan & redo WAL segments (`>= min_live_wal_id`) BEFORE truncating VLog tails.
        let wal_ids = collect_live_wal_ids(
            &dir_names,
            slot.min_live_wal_id.max(catalog.min_live_wal_id),
        )?;
        let strict_dur = (slot.state_flags & SUPERBLOCK_FLAG_STRICT_DURABILITY) != 0;
        let (idx_c_p4, exp_p4) = (btree.page_cache(), btree.page_size_exp());
        let (mut live_rows, mut redo_map, mut redo_bytes) =
            (slot.live_rows, BTreeMap::new(), 0usize);
        let (mut redo_sec_map, mut redo_sec_bytes, mut cur_seq) = (BTreeMap::new(), 0usize, 0u64);
        let mut batch_sec = BTreeMap::<Vec<u8>, Vec<u8>>::new();
        let mut mem_search = BTreeMap::<IndexId, Arc<MemSearchDelta>>::new();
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
            Some((&mut tables_mvcc, &mut indexes_mvcc)),
            (&mut vlog_readers, &mut vlog_floors),
            Some(&mut pending_wal_edits),
            |seq, _, op, cat, vlogs| {
                if seq != cur_seq {
                    if cur_seq != 0 {
                        flush_sec_batch(
                            cur_seq,
                            &mut batch_sec,
                            &mut redo_sec_map,
                            &mut redo_sec_bytes,
                        )?;
                    }
                    cur_seq = seq;
                }
                let rctx = StoreRead {
                    vfs: vfs.as_ref(),
                    idx: idx_c_p4.as_ref(),
                    exp: exp_p4,
                    roots,
                    sty: &sty_readers,
                    vlogs,
                };
                match op {
                    WalOp::DropIndex { index_id, .. } => {
                        mem_search.remove(index_id);
                        return Ok(());
                    }
                    WalOp::DropTable(_) => {
                        mem_search.retain(|id, _| cat.indexes.contains_key(id));
                        return Ok(());
                    }
                    WalOp::CreateIndex(def) => {
                        if let Some(td) = cat.tables.get(&def.table_id) {
                            if matches!(def.kind, IndexKind::Unique | IndexKind::Secondary) {
                                let mut rows = Vec::new();
                                for (uk, (_, src)) in rctx.merge_prefix(
                                    PageDomain::Pk,
                                    core::iter::once(&redo_map),
                                    &td.table_id.to_be_bytes(),
                                    seq,
                                    &NeverCancel,
                                    |v| leaf_to_src(LeafValue::decode(&v)?),
                                    MemEntry::to_row_src,
                                )? {
                                    if let Some(r) =
                                        rctx.decode_row_src(&td.columns, &uk, src, None)?
                                    {
                                        rows.push((uk, r));
                                    }
                                }
                                backfill_sec_index(def, rows, Some(&mut batch_sec))
                                    .map_err(tx_err_to_db)?;
                            } else if def.kind == IndexKind::Search {
                                populate_mem_search_from_layers(
                                    &mut mem_search,
                                    def,
                                    td,
                                    core::iter::once(&redo_map),
                                    &rctx,
                                )?;
                            }
                        }
                        return Ok(());
                    }
                    _ => {}
                }
                let (tid, uk, entry, delta) = match op {
                    WalOp::PutInline(t, uk, rb) => {
                        (*t, uk.as_slice(), MemEntry::PutInline(rb.clone()), 1)
                    }
                    WalOp::PutVLogPtr(t, uk, p) => (*t, uk.as_slice(), MemEntry::PutVLog(*p), 1),
                    WalOp::DeleteKey(t, uk) => (*t, uk.as_slice(), MemEntry::Delete, -1),
                    _ => return Ok(()),
                };
                let (active, search_idxs) = (
                    active_indexes(&cat.indexes, tid, false),
                    active_indexes(&cat.indexes, tid, true),
                );
                if (!active.is_empty() || !search_idxs.is_empty())
                    && let Some(td) = cat.tables.get(&tid)
                {
                    let new_r = rctx.decode_row_src(&td.columns, uk, entry.to_row_src(), None)?;
                    if !active.is_empty() {
                        let probe = mvcc_key(uk, seq)?;
                        let old_r = rctx
                            .resolve_pk(lookup_mvcc_map(&redo_map, &probe, uk, seq), uk, seq)?
                            .and_then(|s| rctx.decode_row_src(&td.columns, uk, s, None).transpose())
                            .transpose()?;
                        apply_sec_row_delta(
                            &active,
                            uk,
                            old_r.as_deref(),
                            new_r.as_deref(),
                            &mut batch_sec,
                            |_, _, _| Ok(()),
                        )
                        .map_err(tx_err_to_db)?;
                    }
                    if !search_idxs.is_empty() {
                        upsert_mem_search(&mut mem_search, &search_idxs, uk, new_r.as_deref());
                    }
                }
                let mk = mvcc_key(uk, seq)?;
                redo_bytes = redo_bytes.saturating_add(mk.len() + entry.est_bytes());
                redo_map.insert(mk, entry);
                live_rows = add_signed(live_rows, delta);
                Ok(())
            },
        )?;
        if cur_seq != 0 {
            flush_sec_batch(
                cur_seq,
                &mut batch_sec,
                &mut redo_sec_map,
                &mut redo_sec_bytes,
            )?;
        }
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
                pending_maint_edits.push(VersionEdit::ClearRetiredBefore(u64::MAX));
            }
            if removed {
                vfs.sync_dir()?;
            }
        }

        sidx_readers.retain(|id, _| catalog.sidx_segments.contains_key(id));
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
            published_seq: pub_seq,
            rt: WriterRuntime {
                _lock: lock,
                current_file,
                manifest: manifest_log,
                wal: wal_writer,
                active_vlog,
                mem_search,
                tables_mvcc,
                indexes_mvcc,
                sty_readers,
                sidx_readers,
                vlog_readers,
                live_wal_ids,
                pending_wal_edits,
                pending_maint_edits,
                ..WriterRuntime::default()
            },
        };
        push_layer(
            &mut ws.rt.mem_layers,
            &mut ws.rt.mem_bytes,
            redo_map,
            redo_bytes,
        );
        push_layer(
            &mut ws.rt.mem_sec_layers,
            &mut ws.rt.mem_bytes,
            redo_sec_map,
            redo_sec_bytes,
        );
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
            next_index_id: 1,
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
            published_seq: 0,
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
        let s = self.published_commit_seq.load(Ordering::Acquire);
        vis(&self.published.with(|v| Arc::clone(v)).tables, s)
            .cloned()
            .collect()
    }
    /// Looks up a currently live table schema by name.
    #[must_use]
    pub fn table_def(&self, name: &str) -> Option<TableDef> {
        let s = self.published_commit_seq.load(Ordering::Acquire);
        self.published
            .with(|v| Arc::clone(v))
            .table_by_name(name, s)
            .cloned()
    }
    /// Returns all currently live secondary and search indexes across all tables.
    #[must_use]
    pub fn list_indexes(&self) -> Vec<IndexDef> {
        let s = self.published_commit_seq.load(Ordering::Acquire);
        vis(&self.published.with(|v| Arc::clone(v)).indexes, s)
            .cloned()
            .collect()
    }
    /// Creates a secondary or search index on `table` in a single committed write transaction.
    pub fn create_index(
        self: &Arc<Self>,
        table: &str,
        name: &str,
        cols: Vec<usize>,
        kind: IndexKind,
    ) -> Result<IndexId, TxError> {
        self.create_index_with_weights(table, name, cols, kind, Vec::new())
    }
    /// Creates an index with explicit BM25F column weights (for [`IndexKind::Search`]).
    pub fn create_index_with_weights(
        self: &Arc<Self>,
        table: &str,
        name: &str,
        cols: Vec<usize>,
        kind: IndexKind,
        col_weights: Vec<u16>,
    ) -> Result<IndexId, TxError> {
        let mut w = self.begin_write()?;
        let id = w.overlay.create_index(
            self.vfs.as_ref(),
            &w.view,
            w.read_seq,
            table,
            (name, cols, kind, col_weights),
            true,
        )?;
        w.commit()?;
        Ok(id)
    }
    /// Drops a live secondary or search index by globally unique `name`.
    pub fn drop_index(self: &Arc<Self>, name: &str) -> Result<(), TxError> {
        let mut w = self.begin_write()?;
        w.drop_index(name)?;
        w.commit()?;
        Ok(())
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
    fn try_maint(
        &self,
        ws: &mut WriterState,
        stats: &mut CompactStats,
        cond: bool,
        f: impl FnOnce(&mut WriterState) -> Result<CompactStats, DbError>,
    ) -> Result<(), DbError> {
        const COST: usize = 4096;
        if cond && ws.rt.maintenance_credit >= COST {
            ws.rt.maintenance_credit -= COST;
            merge_stats(stats, &f(ws)?);
        }
        Ok(())
    }
    fn drain_pending_free(&self, ws: &mut WriterState) -> Result<u64, DbError> {
        let (pub_seq, gc_h, _) = self.gc_params();
        if ws.roots.pages[4] != 0 && pub_seq < gc_h {
            self.apply_cow_and_flip(ws, (&[], &[]), &[], (pub_seq, gc_h), None, &[], |_| {})
        } else {
            Ok(0)
        }
    }
    fn step_maintenance_inner(
        &self,
        ws: &mut WriterState,
        byte_budget: usize,
    ) -> Result<CompactStats, DbError> {
        ws.rt.maintenance_credit = ws.rt.maintenance_credit.saturating_add(byte_budget);
        let mut stats = CompactStats::default();
        let wlen = ws.rt.wal.as_ref().map_or(0, BlockLogWriter::len);
        let need_flush = (!ws.rt.mem_layers.is_empty()
            || !ws.rt.mem_sec_layers.is_empty()
            || !ws.rt.pending_wal_edits.is_empty())
            && (ws.rt.mem_bytes >= self.opts.memtable_flush_bytes
                || (self.opts.wal_checkpoint_bytes > 0 && wlen >= self.opts.wal_checkpoint_bytes));
        self.try_maint(ws, &mut stats, need_flush, |ws| {
            let (pub_seq, gc_h, _) = self.gc_params();
            self.flush_locked_inner(ws, pub_seq, gc_h)
        })?;
        let (pub_seq, gc_h, elide) = self.gc_params();
        if let Some((tid, is_purge)) =
            self.pick_compaction_candidate(ws, false, gc_h, elide, &BTreeSet::new())
        {
            self.try_maint(ws, &mut stats, true, |ws| {
                self.compact_table_inner(ws, tid, is_purge, false, pub_seq, gc_h, elide)
            })?;
        }
        let need_vgc = ws
            .catalog
            .vlogs
            .values()
            .any(|v| v.total_bytes > 0 && v.dead_bytes.saturating_mul(2) >= v.total_bytes);
        self.try_maint(ws, &mut stats, need_vgc, |ws| {
            let (pub_seq, gc_h, elide) = self.gc_params();
            self.gc_vlogs_inner(ws, false, pub_seq, gc_h, elide)
        })?;
        stats.unlinked_files = stats
            .unlinked_files
            .saturating_add(self.unlink_retired_inner(ws)?);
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
            let (pub_seq, gc_h, _) = self.gc_params();
            let mut total = self.flush_locked_inner(ws, pub_seq, gc_h)?;
            let mut compacted = BTreeSet::new();
            while let Some((tid, is_purge)) = {
                let (_, gc_h, elide) = self.gc_params();
                self.pick_compaction_candidate(ws, true, gc_h, elide, &compacted)
            } {
                compacted.insert(tid);
                let (pub_seq, gc_h, elide) = self.gc_params();
                merge_stats(
                    &mut total,
                    &self.compact_table_inner(ws, tid, is_purge, true, pub_seq, gc_h, elide)?,
                );
            }
            let (pub_seq, gc_h, elide) = self.gc_params();
            merge_stats(
                &mut total,
                &self.gc_vlogs_inner(ws, true, pub_seq, gc_h, elide)?,
            );
            let (pub_seq, gc_h, elide) = self.gc_params();
            let (mut pk_ops, mut sec_ops) = (Vec::new(), Vec::new());
            let vdead = if ws.catalog.vlogs.is_empty() && ws.roots.pages[1] != 0 {
                prune_mvcc_btree(ws, &[], gc_h, elide, &mut pk_ops)?.1
            } else {
                Vec::new()
            };
            prune_sec_btree(ws, None, gc_h, elide, &mut sec_ops)?;
            if !pk_ops.is_empty() || !sec_ops.is_empty() || ws.roots.pages[4] != 0 {
                let r = self.apply_cow_and_flip(
                    ws,
                    (&pk_ops, &sec_ops),
                    &[],
                    (pub_seq, gc_h),
                    None,
                    &[],
                    |ws| {
                        ws.apply_vdead(vdead);
                        prune_dropped_indexes_mvcc(ws, None, gc_h);
                    },
                )?;
                total.reclaimed_pages = total.reclaimed_pages.saturating_add(r);
            } else {
                prune_dropped_indexes_mvcc(ws, None, gc_h);
            }
            total.reclaimed_pages = total
                .reclaimed_pages
                .saturating_add(self.drain_pending_free(ws)?);
            total.unlinked_files = total
                .unlinked_files
                .saturating_add(self.unlink_retired_inner(ws)?);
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
            (&mut vlog_readers, &mut vlog_floors),
            None,
            |_, _, _, _, _| Ok(()),
        )?;
        let mut sty_counts = BTreeMap::new();
        for (&sid, smeta) in &cat.segments {
            let (_, sty) = open_sty(vfs, sid, cat.tables.get(&smeta.table_id))?;
            sty.validate(&InlineExecutor, &NeverCancel)?;
            let rc = sty.meta().row_count();
            ensure!(
                smeta.row_count == rc,
                DbError::CorruptManifest("segment row_count mismatch")
            );
            sty_counts.insert(sid, rc);
        }
        for (&sidx_id, smeta) in &cat.sidx_segments {
            let sty_rc = sty_counts
                .get(&smeta.bound_sty_id)
                .copied()
                .ok_or(DbError::CorruptSearch("sidx bound to missing .sty"))?;
            let exp_fc = cat.indexes.get(&smeta.index_id).map(|i| i.cols.len());
            open_sidx(vfs, sidx_id, smeta, sty_rc, exp_fc)?.verify()?;
        }
        if roots.pages[1] != 0 {
            for (mk, val) in scan_prefix_in(
                idx_ro.as_ref(),
                slot.page_size_exp,
                PageDomain::Pk,
                roots.root(1),
                &[],
            )? {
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
                        check_vlog_ptr_floor(vf.as_ref(), ptr, uk, &mut vlog_floors)?;
                    }
                    _ => {}
                }
            }
        }
        if roots.pages[2] != 0 {
            for (mk, val) in scan_prefix_in(
                idx_ro.as_ref(),
                slot.page_size_exp,
                PageDomain::SecIdx,
                roots.root(2),
                &[],
            )? {
                ensure!(
                    split_mvcc_key(&mk)?.0.len() >= 4,
                    DbError::CorruptIndex("short SecIdx key")
                );
                decode_sec_leaf(&val)?;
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
            verified_sidx_segments: cat.sidx_segments.len(),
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
                indexes: ws.catalog.indexes.values().cloned().collect(),
                live_sty_segments: ws.catalog.segments.len(),
                live_sidx_segments: ws.catalog.sidx_segments.len(),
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
            let _ = self.drain_pending_free(ws)?;
            let _ = self.unlink_retired_inner(ws)?;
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
        let wal_slice: &[VersionEdit] = if ckpt.is_some() {
            &ws.rt.pending_wal_edits
        } else {
            &[]
        };
        let all_edits: Vec<_> = wal_slice
            .iter()
            .chain(&ws.rt.pending_maint_edits)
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
        if ckpt.is_some() {
            ws.rt.pending_wal_edits.clear();
        }
        ws.rt.pending_maint_edits.clear();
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
        ops: (&[KvOp], &[KvOp]),
        edits: &[VersionEdit],
        seqs: (CommitSeq, CommitSeq),
        ckpt: Option<(CommitSeq, SegmentId)>,
        staged: &[String],
        on_synced: impl FnOnce(&mut WriterState),
    ) -> Result<u64, DbError> {
        let res = (|| -> Result<u64, DbError> {
            let mut batches = Vec::with_capacity(2);
            if !ops.0.is_empty() {
                batches.push((PageDomain::Pk, ops.0));
            }
            if !ops.1.is_empty() {
                batches.push((PageDomain::SecIdx, ops.1));
            }
            let (nr, na, rec) = self.guard_write(ws.btree.apply_batches(
                ws.roots,
                ws.index_allocated_pages,
                seqs.0,
                &batches,
                seqs.1,
            ))?;
            self.guard_sync(ws.btree.sync_data())?;
            self.persist_superblock_flip(ws, edits, nr, na, ckpt, false)?;
            on_synced(ws);
            self.publish_view(ws);
            Ok(rec)
        })();
        if res.is_err() {
            self.cleanup_staged_if_ready(staged);
        }
        res
    }

    fn write_sidx_segment<D: AsRef<[S]>, S: AsRef<str>>(
        &self,
        ids: (SegmentId, SegmentId),
        seqs: (CommitSeq, CommitSeq),
        idx: &IndexDef,
        def: &TableDef,
        docs: &[D],
    ) -> Result<(SidxSegmentMeta, Arc<SidxReader>), DbError> {
        let (sidx_id, sty_id) = ids;
        let name = seg_name_search(sidx_id);
        let spec = SidxBuildSpec::standard(
            sidx_id,
            sty_id,
            seqs.0,
            seqs.1,
            idx.index_id,
            search_field_names(idx, def),
        );
        let bytes = SidxWriter::write_to_vec(&spec, docs)?;
        let file = self.guard_write(self.vfs.create_file(&name).map_err(DbError::from))?;
        let res = (|| {
            self.guard_write(
                WriteAtByteWrite::new(file.as_ref())
                    .write_all(&bytes)
                    .map_err(DbError::from),
            )?;
            self.guard_sync(file.sync_data().map_err(DbError::from))?;
            self.sync_dir()
        })();
        drop(file);
        if let Err(e) = res {
            self.cleanup_staged_if_ready(&[name]);
            return Err(e);
        }
        let smeta = SidxSegmentMeta {
            sidx_id,
            bound_sty_id: sty_id,
            table_id: def.table_id,
            index_id: idx.index_id,
            doc_count: docs.len() as u32,
            min_seq: seqs.0,
            max_seq: seqs.1,
        };
        Ok((
            smeta,
            open_sidx(
                self.vfs.as_ref(),
                sidx_id,
                &smeta,
                docs.len() as u64,
                Some(idx.cols.len()),
            )?,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_sidx_segment<D: AsRef<[S]>, S: AsRef<str>>(
        &self,
        ws: &mut WriterState,
        sty_id: SegmentId,
        seqs: (CommitSeq, CommitSeq),
        idx: &IndexDef,
        def: &TableDef,
        docs: &[D],
        edits: &mut Vec<VersionEdit>,
        staged_sidxs: &mut Vec<(SegmentId, Arc<SidxReader>)>,
    ) -> Result<SegmentId, DbError> {
        let sidx_id = ws.alloc_file_id();
        let (smeta, sr) = self.write_sidx_segment((sidx_id, sty_id), seqs, idx, def, docs)?;
        staged_sidxs.push((sidx_id, sr));
        edits.push(VersionEdit::AddSidx(smeta));
        Ok(sidx_id)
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
        staged_sidxs: &mut Vec<(SegmentId, Arc<SidxReader>)>,
    ) -> Result<(), DbError> {
        let seg_id = ws.alloc_file_id();
        let meta = self.write_sty_segment(seg_id, def, level, entries, shadowed_ords)?;
        let (sidx_base, edit_base, pk_base) = (staged_sidxs.len(), edits.len(), pk_ops.len());
        let res: Result<StyEntry, DbError> = (|| {
            for idx in active_indexes(&ws.catalog.indexes, def.table_id, true) {
                let docs: Vec<Vec<&str>> = entries
                    .iter()
                    .map(|(_, _, r)| {
                        idx.cols
                            .iter()
                            .map(|&c| scalar_as_search_str(&r[c]))
                            .collect()
                    })
                    .collect();
                self.emit_sidx_segment(
                    ws,
                    seg_id,
                    (meta.min_seq, meta.max_seq),
                    &idx,
                    def,
                    &docs,
                    edits,
                    staged_sidxs,
                )?;
            }
            for (ord, (uk, seq, _)) in entries.iter().enumerate() {
                pk_ops.push((
                    mvcc_key(uk, *seq)?,
                    Some(LeafValue::encode_sty(seg_id, ord as u32)?),
                ));
            }
            open_sty(self.vfs.as_ref(), seg_id, Some(def))
        })();
        match res {
            Ok(entry) => {
                staged_segs.push((seg_id, entry));
                edits.push(VersionEdit::AddSegment(meta));
                Ok(())
            }
            Err(e) => {
                let mut ns = vec![SegmentKind::Sty.file_name(seg_id)];
                ns.extend(
                    staged_sidxs
                        .drain(sidx_base..)
                        .map(|(id, _)| seg_name_search(id)),
                );
                edits.truncate(edit_base);
                pk_ops.truncate(pk_base);
                self.cleanup_staged_if_ready(&ns);
                Err(e)
            }
        }
    }

    fn missing_sidx_pairs(ws: &WriterState) -> Vec<(IndexDef, StySegmentMeta)> {
        let mut out = Vec::new();
        for idx in ws.catalog.indexes.values() {
            if idx.kind != IndexKind::Search {
                continue;
            }
            for sm in ws.catalog.segments.values() {
                if sm.table_id == idx.table_id
                    && !ws
                        .catalog
                        .sidx_segments
                        .values()
                        .any(|sx| sx.bound_sty_id == sm.seg_id && sx.index_id == idx.index_id)
                {
                    out.push((idx.clone(), sm.clone()));
                }
            }
        }
        out
    }

    fn backfill_missing_sidx(
        &self,
        ws: &mut WriterState,
        edits: &mut Vec<VersionEdit>,
        staged_sidxs: &mut Vec<(SegmentId, Arc<SidxReader>)>,
    ) -> Result<(), DbError> {
        let ropts = StyReadOptions::default();
        for (idx, sm) in Self::missing_sidx_pairs(ws) {
            let Some(def) = ws.catalog.tables.get(&idx.table_id).cloned() else {
                continue;
            };
            let sty = ws
                .rt
                .sty_readers
                .get(&sm.seg_id)
                .map(|(_, r)| Arc::clone(r))
                .ok_or_else(|| {
                    DbError::MissingLiveSegment(SegmentKind::Sty.file_name(sm.seg_id))
                })?;
            let rc = usize::try_from(sty.meta().row_count()).map_err(|_| DbError::OutOfMemory)?;
            let mut docs = Vec::new();
            try_reserve_exact_checked(&mut docs, rc.min(4096))?;
            for st in 0..sty.meta().stripe_count() {
                let b = sty.read_stripe(st, Some(&idx.cols), &ropts, &NeverCancel)?;
                for r in 0..b.raw_len {
                    docs.push(
                        b.columns
                            .iter()
                            .map(|c| {
                                String::from(scalar_as_search_str(&c.slice_row_typed_scalar(r)))
                            })
                            .collect::<Vec<_>>(),
                    );
                }
            }
            self.emit_sidx_segment(
                ws,
                sm.seg_id,
                (sm.min_seq, sm.max_seq),
                &idx,
                &def,
                &docs,
                edits,
                staged_sidxs,
            )?;
        }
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
        let (new_seq, written_bytes, need_sidx_backfill) = self
            .writer
            .with(|ws| self.commit_locked(ws, overlay, opt_check))?;
        if need_sidx_backfill {
            let (pub_seq, gc_h, _) = self.gc_params();
            match self
                .writer
                .with(|ws| self.flush_locked_inner(ws, pub_seq, gc_h))
            {
                Ok(_) | Err(DbError::Io(_)) => {}
                Err(DbError::IoPoisoned) => return Err(TxError::IoPoisoned),
                Err(e) => return Err(TxError::Db(e)),
            }
        }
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
    ) -> Result<(CommitSeq, usize, bool), TxError> {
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
        let (mut st_cat, mut st_rows, mut st_sec) = (
            ws.catalog.clone(),
            BTreeMap::<Vec<u8>, Option<Vec<ScalarValue>>>::new(),
            BTreeMap::<Vec<u8>, Vec<u8>>::new(),
        );
        let (mut wal_ops, mut new_mem) = (Vec::with_capacity(overlay.ops.len()), BTreeMap::new());
        let (mut mem_added, mut written_bytes, mut live_delta, mut wrote_vlog) =
            (0usize, 0usize, 0i64, false);
        let (mut wkeys, mut ddl_t, mut cnames, mut cidx_names, mut edits, mut vdead) = (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        let is_exclusive = opt_check.is_none();
        let mut old_base = overlay.old_base;
        let idx_cache = ws.btree.page_cache();
        let mut active_sec_cache = BTreeMap::<TableId, Vec<IndexDef>>::new();
        let mut created_search = Vec::new();
        let mut staged_mem_search = None::<BTreeMap<IndexId, Arc<MemSearchDelta>>>;

        let stage_res: Result<(), TxError> = (|| {
            for op in overlay.ops {
                let is_put = matches!(op, OverlayOp::Put(..));
                match op {
                    OverlayOp::CreateTable(mut def) => {
                        ensure!(
                            !st_cat.table_names.contains_key(&def.name),
                            TxError::Db(DbError::AlreadyExists(def.name))
                        );
                        def.table_id = st_cat.next_table_id.max(1);
                        def.validate()?;
                        ddl_t.push(def.table_id);
                        cnames.push(def.name.clone());
                        let e = VersionEdit::CreateTable(def.clone());
                        st_cat.apply_edit(e.clone())?;
                        edits.push(e);
                        wal_ops.push(WalOp::CreateTable(def));
                    }
                    OverlayOp::DropTable(name) => {
                        let Some(&tid) = st_cat.table_names.get(&name) else {
                            return Err(TxError::Db(DbError::NotFound(name)));
                        };
                        st_rows.retain(|k, _| !k.starts_with(&tid.to_be_bytes()));
                        active_sec_cache.remove(&tid);
                        ddl_t.push(tid);
                        let e = VersionEdit::DropTable(tid, commit_seq);
                        st_cat.apply_edit(e.clone())?;
                        edits.push(e);
                        wal_ops.push(WalOp::DropTable(tid));
                    }
                    OverlayOp::CreateIndex(table_name, mut def) => {
                        let Some(&tid) = st_cat.table_names.get(&table_name) else {
                            return Err(TxError::Db(DbError::NotFound(table_name)));
                        };
                        ensure!(
                            !st_cat.index_names.contains_key(&def.name),
                            TxError::Db(DbError::AlreadyExists(def.name))
                        );
                        def.table_id = tid;
                        def.index_id = st_cat.next_index_id.max(1);
                        let tdef = st_cat.tables.get(&tid).unwrap().clone();
                        def.validate(&tdef)?;
                        if matches!(def.kind, IndexKind::Unique | IndexKind::Secondary) {
                            let mut cur: BTreeMap<_, _> = if ws.catalog.tables.contains_key(&tid) {
                                ws.build_published_view()
                                    .collect_visible_rows_with_pks(
                                        self.vfs.as_ref(),
                                        &tdef,
                                        cur_pub,
                                        None,
                                        &NeverCancel,
                                    )?
                                    .into_iter()
                                    .collect()
                            } else {
                                BTreeMap::new()
                            };
                            for (k, v) in &st_rows {
                                if k.starts_with(&tid.to_be_bytes()) {
                                    match v {
                                        Some(r) => {
                                            cur.insert(k.clone(), r.clone());
                                        }
                                        None => {
                                            cur.remove(k);
                                        }
                                    }
                                }
                            }
                            backfill_sec_index(&def, cur, Some(&mut st_sec))?;
                        }
                        if def.kind == IndexKind::Search {
                            created_search.push(def.clone());
                        }
                        active_sec_cache.remove(&tid);
                        ddl_t.push(tid);
                        cidx_names.push(def.name.clone());
                        let e = VersionEdit::CreateIndex(def.clone());
                        st_cat.apply_edit(e.clone())?;
                        edits.push(e);
                        wal_ops.push(WalOp::CreateIndex(def));
                    }
                    OverlayOp::DropIndex(name) => {
                        let Some(&iid) = st_cat.index_names.get(&name) else {
                            return Err(TxError::Db(DbError::NotFound(name)));
                        };
                        let tid = st_cat.indexes.get(&iid).unwrap().table_id;
                        active_sec_cache.remove(&tid);
                        retire_sidx_for_index(&ws.catalog, iid, commit_seq, &mut edits);
                        ddl_t.push(tid);
                        st_cat.apply_edit(VersionEdit::DropIndex(iid))?;
                        edits.push(VersionEdit::DropIndex(iid));
                        wal_ops.push(WalOp::DropIndex {
                            table_id: tid,
                            index_id: iid,
                        });
                    }
                    OverlayOp::Put(table_name, mut user_key, row)
                    | OverlayOp::Delete(table_name, mut user_key, row) => {
                        let Some(&tid) = st_cat.table_names.get(&table_name) else {
                            return Err(TxError::Db(DbError::NotFound(table_name)));
                        };
                        user_key[0..4].copy_from_slice(&tid.to_be_bytes());
                        let rctx = ws.ctx(self.vfs.as_ref(), idx_cache.as_ref());
                        let active_idxs = active_sec_cache
                            .entry(tid)
                            .or_insert_with(|| active_indexes(&st_cat.indexes, tid, false));
                        let first_touch = !st_rows.contains_key(&user_key);
                        let mut known_absent_base = false;
                        if !active_idxs.is_empty() {
                            let tdef = st_cat.tables.get(&tid).unwrap();
                            let old_row = if let Some(o) = st_rows.get(&user_key) {
                                o.clone()
                            } else if is_exclusive
                                && let Some(cached) =
                                    old_base.remove(&(table_name.clone(), user_key.clone()))
                            {
                                known_absent_base = cached.is_none();
                                cached
                            } else if ws.catalog.tables.contains_key(&tid) {
                                let r = rctx.get_row(
                                    &ws.rt.mem_layers,
                                    &tdef.columns,
                                    &user_key,
                                    cur_pub,
                                    None,
                                )?;
                                known_absent_base = r.is_none();
                                r
                            } else {
                                known_absent_base = true;
                                None
                            };
                            apply_sec_row_delta(
                                active_idxs,
                                &user_key,
                                old_row.as_deref(),
                                is_put.then_some(row.as_slice()),
                                &mut st_sec,
                                |idx, k, cur_sec| {
                                    if is_exclusive {
                                        return Ok(());
                                    }
                                    check_unique_owner(idx, k, &user_key, cur_sec, || {
                                        if ws.catalog.indexes.contains_key(&idx.index_id) {
                                            rctx.resolve_sec_unique(
                                                &ws.rt.mem_sec_layers,
                                                k,
                                                cur_pub,
                                            )
                                        } else {
                                            Ok(None)
                                        }
                                    })
                                },
                            )?;
                        }
                        st_rows.insert(user_key.clone(), is_put.then_some(row.clone()));

                        let rbytes = is_put
                            .then(|| {
                                let mut rb = Vec::new();
                                encode_row_payload(&row, &mut rb).map(|()| rb)
                            })
                            .transpose()?;
                        if !ws.catalog.vlogs.is_empty() && first_touch && !known_absent_base {
                            let m = lookup_mvcc_layers(&ws.rt.mem_layers, &user_key, cur_pub)?;
                            if let Some(RowSrc::VLog(p)) = rctx.resolve_pk(m, &user_key, cur_pub)? {
                                vdead.push((p.vlog_file_id, u64::from(p.stored_val_len) + 32));
                            }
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
            let has_search = !ws.rt.mem_search.is_empty()
                || !created_search.is_empty()
                || st_cat.indexes.values().any(|i| i.kind == IndexKind::Search);
            if has_search {
                let mut deltas = ws.rt.mem_search.clone();
                deltas.retain(|id, _| st_cat.indexes.contains_key(id));
                let rctx = ws.ctx(self.vfs.as_ref(), idx_cache.as_ref());
                for sd in &created_search {
                    if st_cat.indexes.contains_key(&sd.index_id)
                        && let Some(td) = st_cat.tables.get(&sd.table_id)
                    {
                        populate_mem_search_from_layers(
                            &mut deltas,
                            sd,
                            td,
                            ws.rt.mem_layers.iter().map(Arc::as_ref),
                            &rctx,
                        )?;
                    }
                }
                for (uk, row_opt) in &st_rows {
                    if uk.len() >= 4 {
                        let tid = u32::from_be_bytes(uk[0..4].as_chunks::<4>().0[0]);
                        let sidxs = active_indexes(&st_cat.indexes, tid, true);
                        if !sidxs.is_empty() {
                            upsert_mem_search(&mut deltas, &sidxs, uk, row_opt.as_deref());
                        }
                    }
                }
                staged_mem_search = Some(deltas);
            }
            Ok(())
        })();
        if let Err(e) = stage_res {
            self.rollback_created_vlogs(ws, &created_vlogs, prev_vlog);
            return Err(e);
        }
        let (mut new_sec, mut sec_added) = (BTreeMap::new(), 0usize);
        flush_sec_batch(commit_seq, &mut st_sec, &mut new_sec, &mut sec_added)?;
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
            ws.rt.pending_wal_edits.push(e.clone());
            apply_catalog_edit(
                &mut ws.catalog,
                Some((&mut ws.rt.tables_mvcc, &mut ws.rt.indexes_mvcc)),
                commit_seq,
                e,
            )?;
        }
        ws.apply_vdead(vdead);
        ws.live_rows = add_signed(ws.live_rows, live_delta);
        if let Some(deltas) = staged_mem_search {
            ws.rt.mem_search = deltas;
        }
        push_layer(
            &mut ws.rt.mem_layers,
            &mut ws.rt.mem_bytes,
            new_mem,
            mem_added,
        );
        push_layer(
            &mut ws.rt.mem_sec_layers,
            &mut ws.rt.mem_bytes,
            new_sec,
            sec_added,
        );
        ws.rt
            .conflict_ring
            .record(commit_seq, wkeys, ddl_t, (cnames, cidx_names));
        ws.published_seq = commit_seq;
        self.publish_view(ws);
        self.published_commit_seq
            .store(commit_seq, Ordering::Release);
        let need_backfill = created_search.iter().any(|sd| {
            ws.catalog.indexes.contains_key(&sd.index_id)
                && ws
                    .catalog
                    .segments
                    .values()
                    .any(|s| s.table_id == sd.table_id)
        });
        Ok((commit_seq, written_bytes, need_backfill))
    }

    fn flush_locked_inner(
        &self,
        ws: &mut WriterState,
        pub_seq: CommitSeq,
        gc_h: CommitSeq,
    ) -> Result<CompactStats, DbError> {
        let mut stats = CompactStats::default();
        let (flat, flat_sec) = (
            flatten_layers(&ws.rt.mem_layers),
            flatten_layers(&ws.rt.mem_sec_layers),
        );
        if flat.is_empty()
            && flat_sec.is_empty()
            && ws.current_slot.checkpoint_commit_seq == pub_seq
            && Self::missing_sidx_pairs(ws).is_empty()
        {
            return Ok(stats);
        }
        let sec_ops: Vec<_> = flat_sec.into_iter().map(|(k, v)| (k, Some(v))).collect();
        let (mut per_tbl, mut shadowed, mut pk_ops) = (
            BTreeMap::<TableId, Vec<(Vec<u8>, CommitSeq, Vec<ScalarValue>)>>::new(),
            BTreeMap::<TableId, Vec<usize>>::new(),
            Vec::new(),
        );
        let (mut seg_del_updates, mut seen_uk) =
            (BTreeMap::<SegmentId, Vec<u8>>::new(), BTreeSet::new());
        let idx_c = ws.btree.page_cache();
        for (mk, entry) in &flat {
            let (uk, seq) = split_mvcc_key(mk)?;
            ensure!(uk.len() >= 4, DbError::CorruptIndex("truncated table_id"));
            let tid = u32::from_be_bytes(uk[0..4].as_chunks::<4>().0[0]);
            let is_shadowed = !seen_uk.insert(uk.to_vec());
            if !is_shadowed
                && ws.roots.pages[1] != 0
                && let Some((_, prev_raw)) = seek_mvcc_cached(
                    idx_c.as_ref(),
                    PageDomain::Pk,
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
        let (mut staged_segs, mut staged_sidxs) = (Vec::new(), Vec::new());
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
                    &mut staged_sidxs,
                ) {
                    self.cleanup_staged_if_ready(&staged_file_names(&staged_segs, &staged_sidxs));
                    return Err(e);
                }
            }
        }
        if let Err(e) = self.backfill_missing_sidx(ws, &mut edits, &mut staged_sidxs) {
            self.cleanup_staged_if_ready(&staged_file_names(&staged_segs, &staged_sidxs));
            return Err(e);
        }
        let mut staged_names = staged_file_names(&staged_segs, &staged_sidxs);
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
            (&pk_ops, &sec_ops),
            &edits,
            (pub_seq, gc_h),
            Some((pub_seq, new_wal_id)),
            &staged_names,
            |ws| {
                ws.rt.sty_readers.extend(staged_segs);
                ws.rt.sidx_readers.extend(staged_sidxs);
                (ws.rt.wal, ws.rt.mem_bytes) = (Some(staged_wal), 0);
                ws.rt.mem_layers.clear();
                ws.rt.mem_sec_layers.clear();
                ws.rt.mem_search.clear();
                ws.rt.live_wal_ids = BTreeSet::from([new_wal_id]);
            },
        )?;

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
        stats.unlinked_files = unlinked.saturating_add(self.unlink_retired_inner(ws)?);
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
            bound_sidx_id: 0,
            deleted_bitmap,
        })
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
                !skip.contains(&s.table_id) && is_dropped_unpinned_tid(ws, s.table_id, gc_h)
            })
        {
            return Some((s.table_id, true));
        }
        if let Some(&tid) = ws
            .rt
            .tables_mvcc
            .keys()
            .find(|&&t| !skip.contains(&t) && is_dropped_unpinned_tid(ws, t, gc_h))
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
            let (mut pk_ops, mut sec_ops, mut vdead) = (Vec::new(), Vec::new(), Vec::new());
            if ws.roots.pages[1] != 0 {
                for (mk, val) in scan_prefix_in(
                    ws.btree.reader_arc().as_ref(),
                    ws.btree.page_size_exp(),
                    PageDomain::Pk,
                    ws.roots.root(1),
                    &tid.to_be_bytes(),
                )? {
                    if let Some(p) = LeafValue::decode(&val)?.vlog_ptr {
                        vdead.push((p.vlog_file_id, u64::from(p.stored_val_len) + 32));
                    }
                    pk_ops.push((mk, None));
                }
            }
            prune_sec_btree(ws, Some(tid), gc_h, elide_tomb, &mut sec_ops)?;
            let edits: Vec<_> = inputs
                .iter()
                .map(|s| VersionEdit::RetireSegment(s.seg_id, pub_seq))
                .collect();
            let finish_purge = |ws: &mut WriterState| {
                ws.apply_vdead(vdead);
                ws.rt.tables_mvcc.remove(&tid);
                prune_dropped_indexes_mvcc(ws, Some(tid), gc_h);
            };
            if !pk_ops.is_empty() || !sec_ops.is_empty() || !edits.is_empty() {
                stats.reclaimed_pages = self.apply_cow_and_flip(
                    ws,
                    (&pk_ops, &sec_ops),
                    &edits,
                    (pub_seq, gc_h),
                    None,
                    &[],
                    finish_purge,
                )?;
                stats.merged_segments = inputs
                    .len()
                    .max(usize::from(!pk_ops.is_empty() || !sec_ops.is_empty()));
                stats.unlinked_files = self.unlink_retired_inner(ws)?;
            } else {
                finish_purge(ws);
                self.publish_view(ws);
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
        let (kept_pk, vdead) =
            prune_mvcc_btree(ws, &tid.to_be_bytes(), gc_h, elide_tomb, &mut pk_ops)?;
        for (uk, seq, lv) in kept_pk {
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
        let (mut edits, mut staged_segs, mut staged_sidxs) = (Vec::new(), Vec::new(), Vec::new());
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
                &mut staged_sidxs,
            )?;
        }
        for s in &inputs {
            for (&sid, sm) in &ws.catalog.sidx_segments {
                if sm.bound_sty_id == s.seg_id {
                    edits.push(VersionEdit::RetireSidx(sid, pub_seq));
                }
            }
            edits.push(VersionEdit::RetireSegment(s.seg_id, pub_seq));
        }
        let mut sec_ops = Vec::new();
        prune_sec_btree(ws, Some(tid), gc_h, elide_tomb, &mut sec_ops)?;
        let staged_names = staged_file_names(&staged_segs, &staged_sidxs);
        stats.reclaimed_pages = self.apply_cow_and_flip(
            ws,
            (&pk_ops, &sec_ops),
            &edits,
            (pub_seq, gc_h),
            None,
            &staged_names,
            |ws| {
                ws.apply_vdead(vdead);
                ws.rt.sty_readers.extend(staged_segs);
                ws.rt.sidx_readers.extend(staged_sidxs);
                prune_dropped_indexes_mvcc(ws, Some(tid), gc_h);
            },
        )?;
        stats.merged_segments = inputs.len();
        stats.unlinked_files = self.unlink_retired_inner(ws)?;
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
        let (kept_pk, vdead) = prune_mvcc_btree(ws, &[], gc_h, elide_tomb, &mut pk_ops)?;
        for (_, _, lv) in kept_pk {
            if let Some(p) = lv.vlog_ptr {
                live_ptrs.insert((p.vlog_file_id, p.frame_offset));
            }
        }
        let mut pending_dead = BTreeMap::<SegmentId, u64>::new();
        for &(vid, bytes) in &vdead {
            let e = pending_dead.entry(vid).or_insert(0);
            *e = e.saturating_add(bytes);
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
                let dead = v
                    .dead_bytes
                    .saturating_add(pending_dead.get(&v.vlog_id).copied().unwrap_or(0))
                    .min(v.total_bytes);
                v.total_bytes > 0
                    && !pinned_mem.contains(&v.vlog_id)
                    && if force {
                        dead > 0 || !live_ptrs.iter().any(|&(id, _)| id == v.vlog_id)
                    } else {
                        dead.saturating_mul(2) >= v.total_bytes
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
        stats.reclaimed_pages = self.apply_cow_and_flip(
            ws,
            (&pk_ops, &[]),
            &edits,
            (pub_seq, gc_h),
            None,
            &staged_names,
            |ws| {
                ws.apply_vdead(vdead);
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
            },
        )?;
        stats.unlinked_files = self.unlink_retired_inner(ws)?;
        Ok(stats)
    }

    fn unlink_retired_inner(&self, ws: &mut WriterState) -> Result<usize, DbError> {
        if ws.catalog.retired_files.is_empty() {
            return Ok(0);
        }
        // Re-sample SnapshotTracker AFTER the preceding publish_view so concurrent readers
        // that cloned the previous view cannot observe unlinked files.
        let (_, gc_h, _) = self.gc_params();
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
                    Some((SegmentKind::Search, id)) => {
                        ws.rt.sidx_readers.remove(&id);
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
                .pending_maint_edits
                .push(VersionEdit::ClearRetiredBefore(gc_h));
        }
        Ok(unlinked)
    }
}

/// Ranked full-text search hit returned by [`ReadTx::search`].
#[derive(Debug, Clone, PartialEq)]
pub struct SearchHit {
    /// Primary-key scalar values of the matched row.
    pub pk: Vec<ScalarValue>,
    /// Full row values in table column order.
    pub row: Vec<ScalarValue>,
    /// BM25F relevance score (`> 0.0`).
    pub score: f64,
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
        vis(&self.view.tables, self.read_seq).cloned().collect()
    }
    /// Lists all secondary and search indexes visible at this snapshot's commit sequence.
    #[must_use]
    pub fn indexes(&self) -> Vec<IndexDef> {
        vis(&self.view.indexes, self.read_seq).cloned().collect()
    }
    /// Lists all indexes belonging to `table_id` visible at this snapshot's commit sequence.
    #[must_use]
    pub fn table_indexes(&self, table_id: TableId) -> Vec<IndexDef> {
        vis(&self.view.indexes, self.read_seq)
            .filter(|i| i.table_id == table_id)
            .cloned()
            .collect()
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
    /// Resolves all visible rows in `table` matching `key_vals` on secondary index `index_name`.
    pub fn get_by_index(
        &self,
        table: &str,
        index_name: &str,
        key_vals: &[ScalarValue],
    ) -> Result<Vec<Vec<ScalarValue>>, DbError> {
        self.get_by_index_projected(table, index_name, key_vals, None)
    }
    pub(crate) fn get_by_index_projected(
        &self,
        table: &str,
        index_name: &str,
        key_vals: &[ScalarValue],
        proj: Option<&[usize]>,
    ) -> Result<Vec<Vec<ScalarValue>>, DbError> {
        let def = self.table_req(table)?;
        let idx = vis(&self.view.indexes, self.read_seq)
            .find(|i| i.name == index_name && i.table_id == def.table_id)
            .ok_or_else(|| DbError::NotFound(String::from(index_name)))?;
        ensure!(
            matches!(idx.kind, IndexKind::Unique | IndexKind::Secondary),
            DbError::InvalidArgument("get_by_index requires Unique or Secondary index")
        );
        ensure!(
            key_vals.len() == idx.cols.len(),
            DbError::SchemaMismatch(format!(
                "index key len {} != {}",
                key_vals.len(),
                idx.cols.len()
            ))
        );
        for (&ci, val) in idx.cols.iter().zip(key_vals) {
            validate_scalar_against_col(val, &def.columns[ci], false)?;
        }
        if idx.kind == IndexKind::Unique && key_vals.iter().any(ScalarValue::is_null_or_absent) {
            return Ok(Vec::new());
        }
        let mut pfx = Vec::new();
        encode_pk_key(idx.index_id, key_vals, &mut pfx)?;
        let ctx = self.view.ctx(self.engine.vfs.as_ref());
        let pks: Vec<Vec<u8>> = if idx.kind == IndexKind::Unique {
            ctx.resolve_sec_unique(&self.view.mem_sec_layers, &pfx, self.read_seq)?
                .into_iter()
                .collect()
        } else {
            ctx.merge_prefix(
                PageDomain::SecIdx,
                self.view.mem_sec_layers.iter().map(Arc::as_ref),
                &pfx,
                self.read_seq,
                &NeverCancel,
                Ok,
                Clone::clone,
            )?
            .into_values()
            .filter_map(|(_, v)| {
                decode_sec_leaf(&v)
                    .map(|o| o.map(<[u8]>::to_vec))
                    .transpose()
            })
            .collect::<Result<_, _>>()?
        };
        if pks.len() <= 1 {
            let mut rows = Vec::with_capacity(pks.len());
            for pk in pks {
                if let Some(r) = ctx.get_row(
                    &self.view.mem_layers,
                    &def.columns,
                    &pk,
                    self.read_seq,
                    proj,
                )? {
                    rows.push(r);
                }
            }
            return Ok(rows);
        }
        let mut surviving = Vec::with_capacity(pks.len());
        for pk in pks {
            let m = lookup_mvcc_layers(&self.view.mem_layers, &pk, self.read_seq)?;
            if let Some(src) = ctx.resolve_pk(m, &pk, self.read_seq)?
                && !matches!(src, RowSrc::Delete)
            {
                surviving.push((pk, src));
            }
        }
        if proj.is_some_and(<[usize]>::is_empty) {
            return Ok(vec![Vec::new(); surviving.len()]);
        }
        let proj_vec: Vec<usize> = match proj {
            Some(p) => p.to_vec(),
            None => (0..def.columns.len()).collect(),
        };
        Ok(self
            .view
            .materialize_sources(
                self.engine.vfs.as_ref(),
                def,
                surviving,
                &proj_vec,
                &NeverCancel,
            )?
            .into_iter()
            .map(|(_, r)| r)
            .collect())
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
        self.view.ctx(self.engine.vfs.as_ref()).get_row(
            &self.view.mem_layers,
            &def.columns,
            &uk,
            self.read_seq,
            proj,
        )
    }
    pub(crate) fn count_visible_rows(
        &self,
        table: &str,
        cancel: &dyn CancelToken,
    ) -> Result<u64, DbError> {
        let def = self.table_req(table)?;
        if self.view.can_stream_sty_delta(def.table_id, self.read_seq) {
            let plan = self
                .view
                .collect_sty_delta(def.table_id, self.read_seq, cancel)?;
            let mut total = plan.mem_live.len() as u64;
            for sm in self
                .view
                .segments
                .values()
                .filter(|s| s.table_id == def.table_id)
            {
                let mut live = sm.row_count.saturating_sub(bitmap_ones(&sm.deleted_bitmap));
                if let Some(mut ords) = plan.shadowed_by_seg.get(&sm.seg_id).cloned() {
                    ords.sort_unstable();
                    ords.dedup();
                    for ord in ords {
                        if u64::from(ord) < sm.row_count
                            && !bitmap_get(&sm.deleted_bitmap, ord as usize)
                        {
                            live = live.saturating_sub(1);
                        }
                    }
                }
                total = total.saturating_add(live);
            }
            return Ok(total);
        }
        Ok(self
            .view
            .visible_sources(
                self.engine.vfs.as_ref(),
                def.table_id,
                self.read_seq,
                cancel,
            )?
            .into_values()
            .filter(|(_, src)| !matches!(src, RowSrc::Delete))
            .count() as u64)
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
            let mut rem = self.count_visible_rows(table, cancel)? as usize;
            let (mut out, mut seq) = (Vec::new(), 0u64);
            while rem > 0 {
                let take = rem.min(BATCH_SIZE);
                out.push(VectorBatch::dense(Vec::new(), take, seq));
                (rem, seq) = (rem - take, seq + 1);
            }
            return Ok(out);
        }
        let rows: Vec<_> = self
            .view
            .collect_visible_rows_with_pks(
                self.engine.vfs.as_ref(),
                def,
                self.read_seq,
                proj,
                cancel,
            )?
            .into_iter()
            .map(|(_, r)| r)
            .collect();
        let schema: Vec<_> = match proj {
            Some(p) => p
                .iter()
                .map(|&c| def.columns[c].logical_type.clone())
                .collect(),
            None => def.columns.iter().map(|c| c.logical_type.clone()).collect(),
        };
        rows_to_batches(&rows, &schema)
    }
    /// Scans all visible rows of `table` in primary-key order as a [`RowIter`].
    pub fn scan_rows(&self, table: &str) -> Result<RowIter, DbError> {
        let def = self.table_req(table)?;
        let rows: Vec<_> = self
            .view
            .collect_visible_rows_with_pks(
                self.engine.vfs.as_ref(),
                def,
                self.read_seq,
                None,
                &NeverCancel,
            )?
            .into_iter()
            .map(|(_, r)| r)
            .collect();
        Ok(RowIter {
            rows: rows.into_iter(),
        })
    }
    /// Runs a BM25F full-text query against search index `index_name` on `table` at this
    /// snapshot's commit sequence, returning hits ranked by `(score DESC, pk ASC)`.
    pub fn search(
        &self,
        table: &str,
        index_name: &str,
        query: &str,
        opts: &SearchOptions,
    ) -> Result<Vec<SearchHit>, DbError> {
        let def = self.table_req(table)?;
        let idx = vis(&self.view.indexes, self.read_seq)
            .find(|i| i.name == index_name && i.table_id == def.table_id)
            .ok_or_else(|| DbError::NotFound(String::from(index_name)))?;
        ensure!(
            idx.kind == IndexKind::Search,
            DbError::InvalidArgument("search requires Search index")
        );
        let toks = tokenize_unique(query);
        if toks.is_empty() {
            return Ok(Vec::new());
        }
        let mut eff = opts.clone();
        if eff.field_weights.is_empty() && !idx.col_weights.is_empty() {
            eff.field_weights = idx
                .col_weights
                .iter()
                .map(|&w| f64::from(w) / 16.0)
                .collect();
        }
        let fnames: Vec<&str> = idx
            .cols
            .iter()
            .map(|&c| def.columns[c].name.as_str())
            .collect();
        let fc = idx.cols.len();
        let vfs = self.engine.vfs.as_ref();
        let sidx_by_sty: BTreeMap<SegmentId, Arc<SidxReader>> = self
            .view
            .sidx_segments
            .values()
            .filter(|s| s.index_id == idx.index_id && s.table_id == def.table_id)
            .filter_map(|s| {
                self.view
                    .sidx_readers
                    .get(&s.sidx_id)
                    .map(|r| (s.bound_sty_id, Arc::clone(r)))
            })
            .collect();

        // SingleCleanSty fast path: zero B+Tree scan when one clean `.sty` + bound `.sidx` covers all rows.
        if let Some(seg) = self.view.single_clean_sty(def.table_id, self.read_seq)
            && let Some(sr) = sidx_by_sty.get(&seg.seg_id)
        {
            let dc = sr.header().doc_count;
            if dc == 0 {
                return Ok(Vec::new());
            }
            let (sdfs, scands) =
                sr.collect_bm25f_candidates(&toks, &fnames, eff.require_all_terms)?;
            if scands.is_empty() {
                return Ok(Vec::new());
            }
            let avg_dls = sr.avg_dl_x16()?;
            ensure!(
                avg_dls.len() == fc,
                DbError::CorruptSearch("sidx field_count mismatch")
            );
            let avg_fl: Vec<f64> = avg_dls.into_iter().map(|a| f64::from(a) / 16.0).collect();
            let scored = bm25f_merge_hits(u64::from(dc), &sdfs, &avg_fl, scands, &eff);
            if scored.is_empty() {
                return Ok(Vec::new());
            }
            let (_, sty) = self.view.get_sty(vfs, seg.seg_id)?;
            let proj: Vec<usize> = (0..def.columns.len()).collect();
            let ords: Vec<u64> = scored.iter().map(|sd| u64::from(sd.key)).collect();
            let b = sty.fetch_rows(&ords, Some(&proj), &StyReadOptions::default(), &NeverCancel)?;
            ensure!(
                b.len() == scored.len(),
                DbError::CorruptIndex("RowLocator ordinal OOB")
            );
            return Ok(scored
                .into_iter()
                .enumerate()
                .map(|(i, sd)| {
                    let row = row_from_batch(&b, i);
                    SearchHit {
                        pk: def.pk_cols.iter().map(|&c| row[c].clone()).collect(),
                        row,
                        score: sd.score,
                    }
                })
                .collect());
        }

        let vis_map = self
            .view
            .visible_sources(vfs, def.table_id, self.read_seq, &NeverCancel)?;
        let delta = (self.read_seq == self.view.mem_search_seq)
            .then(|| self.view.mem_search.get(&idx.index_id))
            .flatten();

        let (mut total_docs, mut srcs, mut sty_live) = (
            0u64,
            BTreeMap::<Vec<u8>, RowSrc>::new(),
            BTreeMap::<SegmentId, BTreeMap<u32, Vec<u8>>>::new(),
        );
        let (mut mem_live, mut fb_list) = (BTreeSet::<Vec<u8>>::new(), Vec::new());
        for (uk, (_, src)) in vis_map {
            if matches!(src, RowSrc::Delete) {
                continue;
            }
            total_docs += 1;
            match &src {
                RowSrc::Sty(sid, ord) if sidx_by_sty.contains_key(sid) => {
                    sty_live.entry(*sid).or_default().insert(*ord, uk.clone());
                }
                _ if delta.is_some_and(|d| d.contains_doc(&uk)) => {
                    mem_live.insert(uk.clone());
                }
                _ => fb_list.push((uk.clone(), src.clone())),
            }
            srcs.insert(uk, src);
        }
        if total_docs == 0 {
            return Ok(Vec::new());
        }

        let (mut fl_sums, mut term_dfs, mut cands) =
            (vec![0.0f64; fc], vec![0u64; toks.len()], Vec::new());
        let mut seen_t = vec![false; toks.len()];
        for (sid, ords) in &sty_live {
            let sr = &sidx_by_sty[sid];
            let (dc, clean) = (
                sr.header().doc_count,
                ords.len() == sr.header().doc_count as usize,
            );
            let (sdfs, scands) =
                sr.collect_bm25f_candidates(&toks, &fnames, clean && eff.require_all_terms)?;
            if clean {
                let avg_dls = sr.avg_dl_x16()?;
                ensure!(
                    avg_dls.len() == fl_sums.len(),
                    DbError::CorruptSearch("sidx field_count mismatch")
                );
                for (fi, avg) in avg_dls.into_iter().enumerate() {
                    fl_sums[fi] += (f64::from(avg) / 16.0) * f64::from(dc);
                }
                for (d, sd) in term_dfs.iter_mut().zip(sdfs) {
                    *d += sd;
                }
            } else {
                sr.sum_doc_lens(ords.keys().copied(), &mut fl_sums)?;
            }
            for c in scands {
                if let Some(uk) = ords.get(&c.key) {
                    if !clean {
                        seen_t.fill(false);
                        for &(ti, _, _) in &c.term_field_tfs {
                            if !core::mem::replace(&mut seen_t[ti], true) {
                                term_dfs[ti] += 1;
                            }
                        }
                    }
                    cands.push(Bm25fDocInput {
                        key: uk.clone(),
                        field_lens: c.field_lens,
                        term_field_tfs: c.term_field_tfs,
                    });
                }
            }
        }
        if let Some(d) = delta
            && !mem_live.is_empty()
        {
            for (sum, &s) in fl_sums.iter_mut().zip(d.field_len_sums()) {
                *sum += s as f64;
            }
            for (df, tok) in term_dfs.iter_mut().zip(&toks) {
                *df += d.term_df(tok);
            }
            cands.extend(
                d.eval_terms(&toks, eff.require_all_terms)
                    .into_iter()
                    .filter(|c| mem_live.contains(&c.key)),
            );
        }
        if !fb_list.is_empty() {
            let (mut tbuf, mut tfm) = (Vec::new(), BTreeMap::<usize, u32>::new());
            for (uk, vals) in
                self.view
                    .materialize_sources(vfs, def, fb_list, &idx.cols, &NeverCancel)?
            {
                let (mut flens, mut tfs) = (vec![0.0f64; fc], Vec::new());
                seen_t.fill(false);
                for (fi, val) in vals.iter().enumerate() {
                    tbuf.clear();
                    tokenize_utf8(scalar_as_search_str(val), &mut tbuf);
                    flens[fi] = tbuf.len() as f64;
                    fl_sums[fi] += flens[fi];
                    tfm.clear();
                    for tok in tbuf.drain(..) {
                        if let Ok(ti) = toks.binary_search(&tok) {
                            *tfm.entry(ti).or_insert(0) += 1;
                        }
                    }
                    for (&ti, &tf) in &tfm {
                        if !core::mem::replace(&mut seen_t[ti], true) {
                            term_dfs[ti] += 1;
                        }
                        tfs.push((ti, fi, tf));
                    }
                }
                if !tfs.is_empty() {
                    tfs.sort_unstable_by_key(|&(ti, fi, _)| (ti, fi));
                    cands.push(Bm25fDocInput {
                        key: uk,
                        field_lens: flens,
                        term_field_tfs: tfs,
                    });
                }
            }
        }
        if cands.is_empty() {
            return Ok(Vec::new());
        }

        let avg_fl: Vec<f64> = fl_sums
            .into_iter()
            .map(|s| s / (total_docs as f64))
            .collect();
        let scored = bm25f_merge_hits(total_docs, &term_dfs, &avg_fl, cands, &eff);
        if scored.is_empty() {
            return Ok(Vec::new());
        }
        let proj: Vec<usize> = (0..def.columns.len()).collect();
        let hit_srcs: Vec<_> = scored
            .iter()
            .map(|sd| (sd.key.clone(), srcs.remove(&sd.key).unwrap()))
            .collect();
        let mat = self
            .view
            .materialize_sources(vfs, def, hit_srcs, &proj, &NeverCancel)?;
        Ok(scored
            .into_iter()
            .zip(mat)
            .map(|(sd, (_, row))| SearchHit {
                pk: def.pk_cols.iter().map(|&c| row[c].clone()).collect(),
                row,
                score: sd.score,
            })
            .collect())
    }

    #[cfg(feature = "query-core")]
    pub(crate) fn eval_seg_text_filters(
        &self,
        sty_id: SegmentId,
        filters: &[(IndexId, SearchFilterOp)],
    ) -> Result<Option<CandidateDocs>, DbError> {
        let mut acc: Option<CandidateDocs> = None;
        for (iid, op) in filters {
            let sr = self
                .view
                .sidx_segments
                .values()
                .find(|s| s.bound_sty_id == sty_id && s.index_id == *iid)
                .and_then(|s| self.view.sidx_readers.get(&s.sidx_id));
            if let Some(sr) = sr {
                let c = op.eval_sidx(sr)?;
                acc = Some(acc.map_or(c.clone(), |p| p.intersect(c)));
                if acc.as_ref().is_some_and(CandidateDocs::is_empty) {
                    break;
                }
            }
        }
        Ok(acc)
    }

    #[cfg(feature = "query-core")]
    pub(crate) fn fetch_sty_ordinals(
        &self,
        sty_id: SegmentId,
        ords: &[u32],
        proj: &[usize],
        budget: Option<Arc<dyn BudgetAccount>>,
        cancel: &dyn CancelToken,
    ) -> Result<Vec<OwnedBatch>, DbError> {
        if ords.is_empty() {
            return Ok(Vec::new());
        }
        let (_, sty) = self.view.get_sty(self.engine.vfs.as_ref(), sty_id)?;
        let ropts = StyReadOptions {
            budget,
            ..Default::default()
        };
        let ords64: Vec<u64> = ords.iter().map(|&o| u64::from(o)).collect();
        ords64
            .chunks(BATCH_SIZE)
            .enumerate()
            .map(|(bi, ch)| {
                ensure!(!cancel.is_cancelled(), DbError::Cancelled);
                let mut b = sty.fetch_rows(ch, Some(proj), &ropts, cancel)?;
                b.batch_seq = bi as u64;
                Ok(b)
            })
            .filter(|r| !matches!(r, Ok(b) if b.is_empty()))
            .collect()
    }

    #[cfg(feature = "query-core")]
    pub(crate) fn scan_table_text_prefiltered(
        &self,
        table: &str,
        proj: &[usize],
        filters: &[(IndexId, SearchFilterOp)],
        cancel: &dyn CancelToken,
    ) -> Result<Vec<OwnedBatch>, DbError> {
        let (def, vfs) = (self.table_req(table)?, self.engine.vfs.as_ref());
        let vis_map = self
            .view
            .visible_sources(vfs, def.table_id, self.read_seq, cancel)?;
        let mut mem_keep: BTreeMap<IndexId, Option<BTreeSet<Vec<u8>>>> = BTreeMap::new();
        if self.read_seq == self.view.mem_search_seq {
            for (iid, op) in filters {
                if let Some(d) = self.view.mem_search.get(iid)
                    && let MemTrigramResult::Keys(ks) = op.eval_mem(d)
                {
                    let e = mem_keep.entry(*iid).or_insert(None);
                    *e = Some(
                        e.take()
                            .map_or(ks.clone(), |p| p.intersection(&ks).cloned().collect()),
                    );
                }
            }
        }
        let (mut seg_cands, mut surviving) = (
            BTreeMap::<SegmentId, Option<CandidateDocs>>::new(),
            Vec::new(),
        );
        for (uk, (_, src)) in vis_map {
            let keep = match &src {
                RowSrc::Delete => false,
                RowSrc::Sty(sid, ord) => {
                    let cands = match seg_cands.entry(*sid) {
                        Entry::Occupied(e) => e.into_mut(),
                        Entry::Vacant(e) => e.insert(self.eval_seg_text_filters(*sid, filters)?),
                    };
                    !matches!(cands, Some(CandidateDocs::All(0)))
                        && !matches!(cands, Some(CandidateDocs::Docs(v)) if v.binary_search(ord).is_err())
                }
                _ => {
                    self.read_seq != self.view.mem_search_seq
                        || !mem_keep.iter().any(|(iid, ks)| {
                            self.view
                                .mem_search
                                .get(iid)
                                .is_some_and(|d| d.contains_doc(&uk))
                                && ks.as_ref().is_some_and(|s| !s.contains(&uk))
                        })
                }
            };
            if keep {
                surviving.push((uk, src));
            }
        }
        if surviving.is_empty() {
            return Ok(Vec::new());
        }
        let rows: Vec<_> = self
            .view
            .materialize_sources(vfs, def, surviving, proj, cancel)?
            .into_iter()
            .map(|(_, r)| r)
            .collect();
        let schema: Vec<_> = proj
            .iter()
            .map(|&c| def.columns[c].logical_type.clone())
            .collect();
        rows_to_batches(&rows, &schema)
    }

    #[cfg(feature = "query-core")]
    pub(crate) fn can_stream_sty_delta(&self, tid: TableId) -> bool {
        self.view.can_stream_sty_delta(tid, self.read_seq)
    }
    #[cfg(feature = "query-core")]
    pub(crate) fn collect_sty_delta(
        &self,
        tid: TableId,
        cancel: &dyn CancelToken,
    ) -> Result<StyDeltaPlan, DbError> {
        self.view.collect_sty_delta(tid, self.read_seq, cancel)
    }
    #[cfg(feature = "query-core")]
    pub(crate) fn materialize_mem_delta_batches(
        &self,
        def: &TableDef,
        mem_live: Vec<(Vec<u8>, RowSrc)>,
        proj: &[usize],
        cancel: &dyn CancelToken,
    ) -> Result<Vec<OwnedBatch>, DbError> {
        if mem_live.is_empty() {
            return Ok(Vec::new());
        }
        let rows: Vec<_> = self
            .view
            .materialize_sources(self.engine.vfs.as_ref(), def, mem_live, proj, cancel)?
            .into_iter()
            .map(|(_, r)| r)
            .collect();
        let schema: Vec<_> = proj
            .iter()
            .map(|&c| def.columns[c].logical_type.clone())
            .collect();
        rows_to_batches(&rows, &schema)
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
    CreateIndex(String, IndexDef),
    DropIndex(String),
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
    ddl_tables: BTreeMap<String, Option<TableDef>>,
    ddl_index_ops: Vec<OverlayOp>,
    rows: BTreeMap<(String, Vec<u8>), OverlayVal>,
    old_base: BTreeMap<(String, Vec<u8>), Option<Vec<ScalarValue>>>,
    sec: BTreeMap<Vec<u8>, Vec<u8>>,
    read_lock_keys: BTreeSet<Vec<u8>>,
    read_lock_tables: BTreeSet<TableId>,
    write_conflict_keys: BTreeSet<Vec<u8>>,
    write_touched_tables: BTreeSet<TableId>,
    created_table_names: BTreeSet<String>,
    created_index_names: BTreeSet<String>,
    next_temp_tid: TableId,
    next_temp_iid: IndexId,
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
        if let Some(ov) = self.ddl_tables.get(name) {
            return ov.as_ref().map(|d| (d.clone(), true));
        }
        view.table_by_name(name, seq).map(|d| (d.clone(), false))
    }
    fn live_indexes(&self, view: &PublishedView, seq: CommitSeq) -> Vec<(String, IndexDef, bool)> {
        let mut out: Vec<_> = vis(&view.indexes, seq)
            .filter_map(|i| {
                Some((
                    view.tables.get(&i.table_id)?.def.name.clone(),
                    i.clone(),
                    false,
                ))
            })
            .collect();
        for op in &self.ddl_index_ops {
            match op {
                OverlayOp::CreateTable(d) => out.retain(|(t, _, _)| t != &d.name),
                OverlayOp::DropTable(n) => out.retain(|(t, _, _)| t != n),
                OverlayOp::CreateIndex(t, d) => out.push((t.clone(), d.clone(), true)),
                OverlayOp::DropIndex(n) => out.retain(|(_, i, _)| i.name != *n),
                _ => {}
            }
        }
        out
    }
    fn effective_rows(
        &self,
        vfs: &dyn StoreVfs,
        view: &PublishedView,
        seq: CommitSeq,
        tdef: &TableDef,
        load_view: bool,
    ) -> Result<BTreeMap<Vec<u8>, Vec<ScalarValue>>, DbError> {
        let mut cur: BTreeMap<_, _> = if load_view {
            view.collect_visible_rows_with_pks(vfs, tdef, seq, None, &NeverCancel)?
                .into_iter()
                .collect()
        } else {
            BTreeMap::new()
        };
        for ((t, k), v) in &self.rows {
            if t == &tdef.name {
                match v {
                    OverlayVal::Put(r) => {
                        cur.insert(k.clone(), r.clone());
                    }
                    OverlayVal::Delete => {
                        cur.remove(k);
                    }
                }
            }
        }
        Ok(cur)
    }
    fn next_temp_id<T>(m: &BTreeMap<u32, T>, floor: u32, cur: &mut u32) -> u32 {
        let next = m
            .keys()
            .next_back()
            .map_or(1, |k| k.saturating_add(1))
            .max(floor)
            .max(*cur)
            .max(1);
        *cur = next.saturating_add(1);
        next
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
        let tid = Self::next_temp_id(&view.tables, view.next_table_id, &mut self.next_temp_tid);
        let def = TableDef {
            table_id: tid,
            name: String::from(name),
            columns: cols,
            pk_cols,
        };
        def.validate()?;
        self.created_table_names.insert(String::from(name));
        self.ddl_tables
            .insert(String::from(name), Some(def.clone()));
        let op = OverlayOp::CreateTable(def);
        self.ddl_index_ops.push(op.clone());
        self.ops.push(op);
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
        let drop_iids: BTreeSet<_> = self
            .live_indexes(view, seq)
            .into_iter()
            .filter(|(t, _, _)| t == name)
            .map(|(_, i, _)| i.index_id)
            .collect();
        self.sec.retain(|k, _| {
            k.len() < 4 || !drop_iids.contains(&u32::from_be_bytes(k[0..4].as_chunks::<4>().0[0]))
        });
        self.rows.retain(|(t, _), _| t != name);
        self.old_base.retain(|(t, _), _| t != name);
        if !is_new {
            self.write_touched_tables.insert(def.table_id);
        }
        self.ddl_tables.insert(String::from(name), None);
        let op = OverlayOp::DropTable(String::from(name));
        self.ddl_index_ops.push(op.clone());
        self.ops.push(op);
        Ok(())
    }
    fn create_index(
        &mut self,
        vfs: &dyn StoreVfs,
        view: &PublishedView,
        seq: CommitSeq,
        table: &str,
        spec: (&str, Vec<usize>, IndexKind, Vec<u16>),
        eager_view_check: bool,
    ) -> Result<IndexId, TxError> {
        let (tdef, is_new) = self
            .resolve_table(view, seq, table)
            .ok_or_else(|| TxError::Db(DbError::NotFound(String::from(table))))?;
        let (name, cols, kind, col_weights) = spec;
        ensure!(
            self.live_indexes(view, seq)
                .iter()
                .all(|(_, i, _)| i.name != name),
            TxError::Db(DbError::AlreadyExists(String::from(name)))
        );
        let iid = Self::next_temp_id(&view.indexes, view.next_index_id, &mut self.next_temp_iid);
        let def = IndexDef {
            index_id: iid,
            table_id: tdef.table_id,
            name: String::from(name),
            cols,
            kind,
            col_weights,
        };
        def.validate(&tdef)?;
        if def.kind == IndexKind::Unique {
            let cur = self.effective_rows(vfs, view, seq, &tdef, eager_view_check && !is_new)?;
            let mut tmp = BTreeMap::new();
            backfill_sec_index(&def, cur, Some(&mut tmp))?;
            self.sec.extend(tmp);
        }
        if !is_new {
            self.write_touched_tables.insert(tdef.table_id);
        }
        self.created_index_names.insert(String::from(name));
        let op = OverlayOp::CreateIndex(String::from(table), def);
        self.ddl_index_ops.push(op.clone());
        self.ops.push(op);
        Ok(iid)
    }
    fn drop_index(
        &mut self,
        view: &PublishedView,
        seq: CommitSeq,
        name: &str,
    ) -> Result<(), TxError> {
        let (_, def, is_new) = self
            .live_indexes(view, seq)
            .into_iter()
            .find(|(_, i, _)| i.name == name)
            .ok_or_else(|| TxError::Db(DbError::NotFound(String::from(name))))?;
        let pfx = def.index_id.to_be_bytes();
        self.sec.retain(|k, _| !k.starts_with(&pfx));
        if !is_new {
            self.write_touched_tables.insert(def.table_id);
        }
        let op = OverlayOp::DropIndex(String::from(name));
        self.ddl_index_ops.push(op.clone());
        self.ops.push(op);
        Ok(())
    }
    fn track_write(&mut self, tid: TableId, is_new: bool, uk: &[u8]) {
        if !is_new {
            self.write_touched_tables.insert(tid);
            self.write_conflict_keys.insert(uk.to_vec());
        }
    }
    fn uniq_indexes_for(
        &self,
        view: &PublishedView,
        seq: CommitSeq,
        table: &str,
    ) -> (Vec<IndexDef>, BTreeSet<IndexId>) {
        let mut idxs = Vec::new();
        let mut new_iids = BTreeSet::new();
        for (t, i, ni) in self.live_indexes(view, seq) {
            if t == table && i.kind == IndexKind::Unique {
                if ni {
                    new_iids.insert(i.index_id);
                }
                idxs.push(i);
            }
        }
        (idxs, new_iids)
    }
    #[allow(clippy::too_many_arguments)]
    fn update_unique_sec_with(
        &mut self,
        env: (&dyn StoreVfs, &PublishedView, CommitSeq, bool),
        def: &TableDef,
        is_new: bool,
        idxs: &[IndexDef],
        new_iids: &BTreeSet<IndexId>,
        uk: &[u8],
        new_row: Option<&[ScalarValue]>,
    ) -> Result<(), TxError> {
        if idxs.is_empty() {
            return Ok(());
        }
        let (vfs, view, seq, eager) = env;
        let rctx = view.ctx(vfs);
        let row_key = (def.name.clone(), uk.to_vec());
        let old_row = match self.rows.get(&row_key) {
            Some(OverlayVal::Put(r)) => Some(r.clone()),
            Some(OverlayVal::Delete) => None,
            None if eager && !is_new => {
                let base = rctx.get_row(&view.mem_layers, &def.columns, uk, seq, None)?;
                self.old_base.insert(row_key, base.clone());
                base
            }
            None => None,
        };
        apply_sec_row_delta(
            idxs,
            uk,
            old_row.as_deref(),
            new_row,
            &mut self.sec,
            |idx, k, staged| {
                check_unique_owner(idx, k, uk, staged, || {
                    if eager && !is_new && !new_iids.contains(&idx.index_id) {
                        rctx.resolve_sec_unique(&view.mem_sec_layers, k, seq)
                    } else {
                        Ok(None)
                    }
                })
            },
        )
    }
    fn update_unique_sec(
        &mut self,
        env: (&dyn StoreVfs, &PublishedView, CommitSeq, bool),
        def: &TableDef,
        is_new: bool,
        uk: &[u8],
        new_row: Option<&[ScalarValue]>,
    ) -> Result<(), TxError> {
        let (idxs, new_iids) = self.uniq_indexes_for(env.1, env.2, &def.name);
        self.update_unique_sec_with(env, def, is_new, &idxs, &new_iids, uk, new_row)
    }
    fn put_with(
        &mut self,
        env: (&dyn StoreVfs, &PublishedView, CommitSeq, bool),
        def: &TableDef,
        is_new: bool,
        uniq: (&[IndexDef], &BTreeSet<IndexId>),
        row: Vec<ScalarValue>,
    ) -> Result<(), TxError> {
        validate_row_against_cols(&row, &def.columns)?;
        let pk_vals: Vec<_> = def.pk_cols.iter().map(|&i| row[i].clone()).collect();
        let mut uk = Vec::new();
        encode_pk_key(def.table_id, &pk_vals, &mut uk)?;
        self.update_unique_sec_with(env, def, is_new, uniq.0, uniq.1, &uk, Some(&row))?;
        self.track_write(def.table_id, is_new, &uk);
        self.rows
            .insert((def.name.clone(), uk.clone()), OverlayVal::Put(row.clone()));
        self.ops.push(OverlayOp::Put(def.name.clone(), uk, row));
        Ok(())
    }
    fn put(
        &mut self,
        vfs: &dyn StoreVfs,
        view: &PublishedView,
        seq: CommitSeq,
        table: &str,
        row: Vec<ScalarValue>,
        eager: bool,
    ) -> Result<(), TxError> {
        let (def, is_new) = self
            .resolve_table(view, seq, table)
            .ok_or_else(|| TxError::Db(DbError::NotFound(String::from(table))))?;
        let (idxs, new_iids) = self.uniq_indexes_for(view, seq, &def.name);
        self.put_with(
            (vfs, view, seq, eager),
            &def,
            is_new,
            (&idxs, &new_iids),
            row,
        )
    }
    fn put_batch(
        &mut self,
        vfs: &dyn StoreVfs,
        view: &PublishedView,
        seq: CommitSeq,
        table: &str,
        batch: &VectorBatch<'_>,
        eager: bool,
    ) -> Result<usize, TxError> {
        let (def, is_new) = self
            .resolve_table(view, seq, table)
            .ok_or_else(|| TxError::Db(DbError::NotFound(String::from(table))))?;
        let (idxs, new_iids) = self.uniq_indexes_for(view, seq, &def.name);
        let env = (vfs, view, seq, eager);
        let uniq = (idxs.as_slice(), &new_iids);
        match &batch.sel {
            Some(sel) => {
                for &p in sel {
                    self.put_with(env, &def, is_new, uniq, row_from_batch(batch, p as usize))?;
                }
                Ok(sel.len())
            }
            None => {
                for r in 0..batch.raw_len {
                    self.put_with(env, &def, is_new, uniq, row_from_batch(batch, r))?;
                }
                Ok(batch.raw_len)
            }
        }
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
        vfs: &dyn StoreVfs,
        view: &PublishedView,
        seq: CommitSeq,
        table: &str,
        pk: &[ScalarValue],
        eager: bool,
    ) -> Result<(), TxError> {
        let (def, is_new, uk) = self.resolve_pk(view, seq, table, pk)?;
        self.update_unique_sec((vfs, view, seq, eager), &def, is_new, &uk, None)?;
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
            view.ctx(vfs)
                .get_row(&view.mem_layers, &def.columns, &uk, seq, None)
        }
    }
    fn rollback_to(
        &mut self,
        vfs: &dyn StoreVfs,
        view: &PublishedView,
        seq: CommitSeq,
        sp: usize,
        eager: bool,
    ) {
        if sp >= self.ops.len() {
            return;
        }
        self.ops.truncate(sp);
        let (replay, rlk, rlt) = (
            core::mem::take(&mut self.ops),
            core::mem::take(&mut self.read_lock_keys),
            core::mem::take(&mut self.read_lock_tables),
        );
        *self = Self {
            read_lock_keys: rlk,
            read_lock_tables: rlt,
            ..Self::default()
        };
        for op in replay {
            let _ = match op {
                OverlayOp::CreateTable(d) => self
                    .create_table(view, seq, &d.name, d.columns, d.pk_cols)
                    .map(|_| ()),
                OverlayOp::DropTable(n) => self.drop_table(view, seq, &n),
                OverlayOp::CreateIndex(t, d) => self
                    .create_index(
                        vfs,
                        view,
                        seq,
                        &t,
                        (&d.name, d.cols, d.kind, d.col_weights),
                        eager,
                    )
                    .map(|_| ()),
                OverlayOp::DropIndex(n) => self.drop_index(view, seq, &n),
                OverlayOp::Put(t, _, r) => self.put(vfs, view, seq, &t, r, eager),
                OverlayOp::Delete(t, _, p) => self.delete(vfs, view, seq, &t, &p, eager),
            };
        }
    }
}

macro_rules! impl_tx_overlay_methods {
    ($eager:expr) => {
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
        /// Creates a secondary or search index on `table`.
        pub fn create_index(
            &mut self,
            table: &str,
            name: &str,
            cols: Vec<usize>,
            kind: IndexKind,
        ) -> Result<IndexId, TxError> {
            self.overlay.create_index(
                self.engine.vfs.as_ref(),
                &self.view,
                self.read_seq,
                table,
                (name, cols, kind, Vec::new()),
                $eager,
            )
        }
        /// Drops an existing secondary or search index by globally unique `name`.
        pub fn drop_index(&mut self, name: &str) -> Result<(), TxError> {
            self.overlay.drop_index(&self.view, self.read_seq, name)
        }
        /// Inserts or replaces a row in `table`.
        pub fn put(&mut self, table: &str, row: Vec<ScalarValue>) -> Result<(), TxError> {
            self.overlay.put(
                self.engine.vfs.as_ref(),
                &self.view,
                self.read_seq,
                table,
                row,
                $eager,
            )
        }
        /// Inserts or replaces every active row of a columnar [`VectorBatch`] into `table`.
        pub fn put_batch(
            &mut self,
            table: &str,
            batch: &VectorBatch<'_>,
        ) -> Result<usize, TxError> {
            let sp = self.savepoint();
            let res = self.overlay.put_batch(
                self.engine.vfs.as_ref(),
                &self.view,
                self.read_seq,
                table,
                batch,
                $eager,
            );
            if res.is_err() {
                self.rollback_to(sp);
            }
            res
        }
        /// Deletes the row identified by `pk` from `table`.
        pub fn delete(&mut self, table: &str, pk: &[ScalarValue]) -> Result<(), TxError> {
            self.overlay.delete(
                self.engine.vfs.as_ref(),
                &self.view,
                self.read_seq,
                table,
                pk,
                $eager,
            )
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
            self.overlay.rollback_to(
                self.engine.vfs.as_ref(),
                &self.view,
                self.read_seq,
                sp,
                $eager,
            );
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
    impl_tx_overlay_methods!(true);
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
    impl_tx_overlay_methods!(false);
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
        let cidx_names = core::mem::take(&mut overlay.created_index_names);
        let res = self.engine.commit_overlay_with_permit(
            overlay,
            Some((self.read_seq, &ckeys, &ctbls, (&cnames, &cidx_names))),
        );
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

pub(crate) fn set_bitmap_bit(bm: &mut Vec<u8>, idx: usize) {
    let bi = idx / 8;
    if bm.len() <= bi {
        bm.resize(bi + 1, 0);
    }
    bm[bi] |= 1u8 << (idx % 8);
}
#[inline]
pub(crate) fn bitmap_get(bm: &[u8], idx: usize) -> bool {
    bm.get(idx / 8)
        .is_some_and(|&b| (b & (1u8 << (idx % 8))) != 0)
}
#[inline]
fn bitmap_ones(bm: &[u8]) -> u64 {
    bm.iter().map(|b| u64::from(b.count_ones())).sum()
}

fn mvcc_keep(seq: CommitSeq, gc_h: CommitSeq, anc: &mut bool, del: bool, elide: bool) -> bool {
    seq > gc_h || !(core::mem::replace(anc, true) || (del && elide))
}

fn scan_prune_btree(
    ws: &WriterState,
    dom: PageDomain,
    prefix: &[u8],
    ops: &mut Vec<(Vec<u8>, Option<Vec<u8>>)>,
    mut keep: impl FnMut(&[u8], CommitSeq, &[u8], &mut bool) -> Result<bool, DbError>,
) -> Result<(), DbError> {
    let root = ws.roots.root(dom.root_index());
    if root.0 == 0 {
        return Ok(());
    }
    let idx_r = ws.btree.reader_arc();
    let (mut cur_uk, mut anc) = (None::<Vec<u8>>, false);
    for (mk, val) in scan_prefix_in(idx_r.as_ref(), ws.btree.page_size_exp(), dom, root, prefix)? {
        let (uk, seq) = split_mvcc_key(&mk)?;
        if cur_uk.as_deref() != Some(uk) {
            (cur_uk, anc) = (Some(uk.to_vec()), false);
        }
        if !keep(uk, seq, &val, &mut anc)? {
            ops.push((mk, None));
        }
    }
    Ok(())
}

fn is_dropped_unpinned_tid(ws: &WriterState, tid: TableId, gc_h: CommitSeq) -> bool {
    !ws.catalog.tables.contains_key(&tid)
        && ws.rt.tables_mvcc.get(&tid).is_none_or(|vt| {
            vt.dropped_seq
                .is_some_and(|d| d < gc_h && d <= ws.current_slot.checkpoint_commit_seq)
        })
}

type PrunedPk = (Vec<(Vec<u8>, CommitSeq, LeafValue)>, Vec<(SegmentId, u64)>);

fn prune_mvcc_btree(
    ws: &WriterState,
    prefix: &[u8],
    gc_h: CommitSeq,
    elide: bool,
    pk_ops: &mut Vec<(Vec<u8>, Option<Vec<u8>>)>,
) -> Result<PrunedPk, DbError> {
    let (mut kept, mut vdead) = (Vec::new(), Vec::new());
    scan_prune_btree(ws, PageDomain::Pk, prefix, pk_ops, |uk, seq, val, anc| {
        let lv = LeafValue::decode(val)?;
        let dropped = uk.len() >= 4
            && is_dropped_unpinned_tid(
                ws,
                u32::from_be_bytes(uk[0..4].as_chunks::<4>().0[0]),
                gc_h,
            );
        let del = lv.op_kind == ROW_OP_DELETE || lv.storage_tier == STORAGE_TIER_TOMBSTONE;
        let k = !dropped && mvcc_keep(seq, gc_h, anc, del, elide);
        if k {
            kept.push((uk.to_vec(), seq, lv));
        } else if let Some(p) = lv.vlog_ptr {
            vdead.push((p.vlog_file_id, u64::from(p.stored_val_len) + 32));
        }
        Ok(k)
    })?;
    Ok((kept, vdead))
}

fn prune_sec_btree(
    ws: &WriterState,
    tid: Option<TableId>,
    gc_h: CommitSeq,
    elide: bool,
    sec_ops: &mut Vec<(Vec<u8>, Option<Vec<u8>>)>,
) -> Result<(), DbError> {
    scan_prune_btree(ws, PageDomain::SecIdx, &[], sec_ops, |uk, seq, val, anc| {
        ensure!(uk.len() >= 4, DbError::CorruptIndex("short SecIdx key"));
        let iid = u32::from_be_bytes(uk[0..4].as_chunks::<4>().0[0]);
        if tid.is_some_and(|t| {
            ws.rt
                .indexes_mvcc
                .get(&iid)
                .is_some_and(|v| v.def.table_id != t)
        }) {
            return Ok(true);
        }
        let dropped = !ws.catalog.indexes.contains_key(&iid)
            && ws.rt.indexes_mvcc.get(&iid).is_none_or(|v| {
                v.dropped_seq
                    .is_some_and(|d| d < gc_h && d <= ws.current_slot.checkpoint_commit_seq)
            });
        Ok(!dropped && mvcc_keep(seq, gc_h, anc, decode_sec_leaf(val)?.is_none(), elide))
    })
}

fn prune_dropped_indexes_mvcc(ws: &mut WriterState, tid: Option<TableId>, gc_h: CommitSeq) {
    ws.rt.indexes_mvcc.retain(|id, v| {
        tid.is_some_and(|t| v.def.table_id != t)
            || ws.catalog.indexes.contains_key(id)
            || v.dropped_seq
                .is_none_or(|d| d >= gc_h || d > ws.current_slot.checkpoint_commit_seq)
    });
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
    s.extend(
        cat.sidx_segments
            .keys()
            .map(|&id| SegmentKind::Search.file_name(id)),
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
        TxError::UniqueViolation { .. } => DbError::InvalidArgument("unique violation"),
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
pub(crate) fn rows_to_batches(
    rows: &[Vec<ScalarValue>],
    schema: &[LogicalType],
) -> Result<Vec<OwnedBatch>, DbError> {
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    if schema.is_empty() {
        return Ok(vec![VectorBatch::dense(Vec::new(), rows.len(), 0)]);
    }
    rows.chunks(BATCH_SIZE)
        .enumerate()
        .map(|(seq, c)| {
            let mut b = rows_to_owned_batch(c, schema)?;
            b.batch_seq = seq as u64;
            Ok(b)
        })
        .collect()
}
pub(crate) fn rows_to_owned_batch(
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
