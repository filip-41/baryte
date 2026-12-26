//! `.dbsty/` ACID/MVCC embedded database engine (`DbEngine`), 6-phase crash recovery (P0–P5),
//! lock-free Snapshot Isolation (`ReadTx`), exclusive & optimistic transactions (`WriteTx`,
//! `OptimisticTx`), `.sty` flush/compaction, VLog GC, and deterministic byte-budgeted maintenance.

mod maint;
mod open;
mod read;
#[cfg(test)]
mod tests;
mod tx;

#[cfg(feature = "query-core")]
pub(crate) use read::SearchFilterOp;
use read::{PublishedView, RowSrc, leaf_to_src};
pub use read::{ReadTx, RowIter, SearchHit};
use tx::ConflictRing;
pub use tx::{OptimisticTx, WriteTx};

use alloc::boxed::Box;
use alloc::collections::btree_map::{self, Entry};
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
    seek_mvcc_cached, seek_mvcc_pk_cached, verify_index_file,
};
use super::manifest::{
    CatalogState, ManifestLog, SidxSegmentMeta, StySegmentMeta, VLogFileMeta, VersionEdit,
    bootstrap_current_file_opt_sync, is_retirable_segment, read_superblock_quorum,
    write_superblock_slot,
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
use super::wal::{
    BlockLogWriter, WalBatchEncoder, WalCommitBatch, WalOp, scan_block_log_with_mode,
};
use super::wire::{
    DEFAULT_WAL_BLOCK_EXP, LeafValue, ROW_OP_DELETE, ROW_OP_PUT, STORAGE_TIER_STY_SEG,
    STORAGE_TIER_TOMBSTONE, STORAGE_TIER_VLOG_INLINE, SUPERBLOCK_FLAG_CLEAN_SHUTDOWN,
    SUPERBLOCK_FLAG_STRICT_DURABILITY, SuperblockSlot, decode_row_payload, decode_sec_leaf,
    derive_db_uuid, encode_pk_key, encode_pk_key_from_row, encode_pk_key_inline,
    encode_row_payload, encode_sec_put_val, encode_sec_user_key, key_prefix_u32, mvcc_key,
    mvcc_key_inline, split_mvcc_key, try_reserve_exact_checked, write_lock_frame,
    write_lock_frame_opt_sync,
};
use super::{
    CURRENT_FILE_NAME, ColumnSpec, CommitSeq, CompactStats, DbError, DbOptions, DbStatus,
    Durability, EngineState, IndexDef, IndexId, IndexKind, LOCK_FILE_NAME, SegmentId, SegmentKind,
    TableDef, TableId, TableStatus, TxError, TxId, VerifyReport, ensure, parse_segment_name,
    validate_row_against_cols, validate_scalar_against_col,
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
const MAX_CACHED_STRIPE_BYTES: u64 = 16 * 1024 * 1024;
const DEFAULT_MAX_STRIPE_CACHE_BYTES: u64 = 32 * 1024 * 1024;
const MAX_CACHED_STRIPE_ROWS: u32 = 65_536;

pub(super) struct StripeCacheBudget {
    used: AtomicU64,
    cap: u64,
}

impl StripeCacheBudget {
    pub(super) fn new(cap: u64) -> Arc<Self> {
        Arc::new(Self {
            used: AtomicU64::new(0),
            cap,
        })
    }

    fn try_reserve(self: &Arc<Self>, bytes: u64) -> Option<StripeBudgetGuard> {
        let mut cur = self.used.load(Ordering::Relaxed);
        loop {
            let next = cur.checked_add(bytes)?;
            if next > self.cap {
                return None;
            }
            match self
                .used
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => {
                    return Some(StripeBudgetGuard {
                        budget: Arc::clone(self),
                        bytes,
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }

    #[cfg(test)]
    pub(super) fn used_bytes(&self) -> u64 {
        self.used.load(Ordering::Acquire)
    }
}

struct StripeBudgetGuard {
    budget: Arc<StripeCacheBudget>,
    bytes: u64,
}

impl Drop for StripeBudgetGuard {
    fn drop(&mut self) {
        self.budget.used.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

struct CachedStripe {
    stripe_idx: usize,
    batch: Arc<OwnedBatch>,
    _guard: StripeBudgetGuard,
}

type CachedStyStripe = Arc<SyncLock<Option<CachedStripe>>>;

#[derive(Clone)]
pub(super) struct StyEntry {
    #[cfg_attr(not(feature = "query-core"), allow(dead_code))]
    pub(super) ra: Arc<dyn ReadAt>,
    pub(super) reader: Arc<StyReader>,
    stripe_cache: CachedStyStripe,
    cache_budget: Arc<StripeCacheBudget>,
}

impl StyEntry {
    fn new(
        ra: Arc<dyn ReadAt>,
        reader: Arc<StyReader>,
        cache_budget: Arc<StripeCacheBudget>,
    ) -> Self {
        Self {
            ra,
            reader,
            stripe_cache: Arc::new(SyncLock::new(None)),
            cache_budget,
        }
    }

    fn locate_stripe(&self, ord: u64) -> Result<(usize, usize), DbError> {
        let meta = self.reader.meta();
        ensure!(
            ord < meta.row_count(),
            DbError::CorruptIndex("RowLocator ordinal OOB")
        );
        let n_stripes = meta.stripe_count();
        if n_stripes == 1 {
            return Ok((0, ord as usize));
        }
        let mut lo = 0usize;
        let mut hi = n_stripes;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if meta.stripe_first_row(mid).unwrap_or(u64::MAX) <= ord {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let si = lo.saturating_sub(1);
        let first = meta.stripe_first_row(si).unwrap_or(0);
        Ok((si, (ord - first) as usize))
    }

    fn cached_stripe(
        &self,
        si: usize,
        num_table_cols: usize,
    ) -> Result<Option<Arc<OwnedBatch>>, DbError> {
        let meta = self.reader.meta();
        if meta.table_raw_bytes() > MAX_CACHED_STRIPE_BYTES
            || meta
                .stripe_row_count(si)
                .is_none_or(|rc| rc > MAX_CACHED_STRIPE_ROWS)
        {
            return Ok(None);
        }
        if let Some(batch) = self.stripe_cache.with(|c| {
            c.as_ref()
                .filter(|e| e.stripe_idx == si)
                .map(|e| Arc::clone(&e.batch))
        }) {
            return Ok(Some(batch));
        }
        let prev = self.stripe_cache.with(Option::take);
        drop(prev);
        let n_stripes = (meta.stripe_count().max(1)) as u64;
        let est_bytes = meta.table_raw_bytes().div_ceil(n_stripes).max(4096);
        let Some(guard) = self.cache_budget.try_reserve(est_bytes) else {
            return Ok(None);
        };
        let proj: Vec<usize> = (0..num_table_cols).collect();
        let batch = Arc::new(self.reader.read_stripe(
            si,
            Some(&proj),
            &StyReadOptions::default(),
            &NeverCancel,
        )?);
        self.stripe_cache.with(|c| {
            *c = Some(CachedStripe {
                stripe_idx: si,
                batch: Arc::clone(&batch),
                _guard: guard,
            });
        });
        Ok(Some(batch))
    }

    pub(super) fn fetch_single_row(
        &self,
        ord: u64,
        proj: Option<&[usize]>,
        num_table_cols: usize,
    ) -> Result<Vec<ScalarValue>, DbError> {
        let (si, local) = self.locate_stripe(ord)?;
        if let Some(batch) = self.cached_stripe(si, num_table_cols)? {
            return Ok(match proj {
                Some(p) => p
                    .iter()
                    .map(|&c| batch.columns[c].slice_row_typed_scalar(local))
                    .collect(),
                None => row_from_batch(&batch, local),
            });
        }
        let pv: Vec<usize> = proj.map_or_else(|| (0..num_table_cols).collect(), <[usize]>::to_vec);
        let b =
            self.reader
                .fetch_rows(&[ord], Some(&pv), &StyReadOptions::default(), &NeverCancel)?;
        ensure!(
            !b.is_empty(),
            DbError::CorruptIndex("RowLocator ordinal OOB")
        );
        Ok(row_from_batch(&b, 0))
    }

    pub(super) fn fetch_many_rows(
        &self,
        ords: &[u64],
        num_table_cols: usize,
    ) -> Result<Vec<Vec<ScalarValue>>, DbError> {
        if ords.is_empty() {
            return Ok(Vec::new());
        }
        let meta = self.reader.meta();
        if meta.stripe_count() == 1
            && let Some(batch) = self.cached_stripe(0, num_table_cols)?
        {
            let rc = meta.row_count();
            let mut out = Vec::with_capacity(ords.len());
            for &ord in ords {
                ensure!(ord < rc, DbError::CorruptIndex("RowLocator ordinal OOB"));
                out.push(row_from_batch(&batch, ord as usize));
            }
            return Ok(out);
        }
        let proj: Vec<usize> = (0..num_table_cols).collect();
        let b =
            self.reader
                .fetch_rows(ords, Some(&proj), &StyReadOptions::default(), &NeverCancel)?;
        ensure!(
            b.len() == ords.len(),
            DbError::CorruptIndex("RowLocator ordinal OOB")
        );
        Ok((0..ords.len()).map(|i| row_from_batch(&b, i)).collect())
    }
}

type VlogMap = BTreeMap<SegmentId, Arc<dyn ReadAt>>;
type FlorMap = BTreeMap<SegmentId, u64>;
#[cfg(feature = "query-core")]
type CachedSegTuple = (StySegmentMeta, Arc<dyn ReadAt>, Arc<StyFileMeta>);

const MAX_SNAPSHOTS: usize = 64;
const PIN_ACTIVE_BIT: u64 = 1u64 << 63;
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
    let ra = open_ro(vfs, &SegmentKind::Search.file_name(id))?;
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
fn open_sty(
    vfs: &dyn StoreVfs,
    id: SegmentId,
    def: Option<&TableDef>,
    cache_budget: Arc<StripeCacheBudget>,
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
    Ok(StyEntry::new(ra, sty, cache_budget))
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
        ensure!(!cancel.is_cancelled(), DbError::Cancelled);
        list.sort_unstable_by_key(|&(_, o)| o);
        let ords: Vec<u64> = list.iter().map(|&(_, o)| o).collect();
        let b = get_sty(sid)?.fetch_rows(&ords, Some(proj), &StyReadOptions::default(), cancel)?;
        ensure!(
            b.len() == list.len(),
            DbError::CorruptIndex("RowLocator ordinal OOB")
        );
        for (bi, &(slot, _)) in list.iter().enumerate() {
            rows[slot] = Some(row_from_batch(&b, bi));
        }
    }
    Ok(rows)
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

struct OwnedWritePermit(Arc<DbEngine>);
impl OwnedWritePermit {
    fn acquire(engine: &Arc<DbEngine>) -> Self {
        let _ = core::mem::ManuallyDrop::new(WritePermit::acquire(&engine.write_busy));
        Self(Arc::clone(engine))
    }
    fn try_acquire(engine: &Arc<DbEngine>) -> Option<Self> {
        engine
            .write_busy
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .ok()
            .map(|_| Self(Arc::clone(engine)))
    }
}
impl Drop for OwnedWritePermit {
    fn drop(&mut self) {
        self.0.write_busy.store(false, Ordering::Release);
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync + 'static>() {}
    assert_send_sync::<DbEngine>();
    assert_send_sync::<ReadTx>();
    assert_send_sync::<WriteTx>();
    assert_send_sync::<OptimisticTx>();
};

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
    fn can_gc(&self, gc_h: CommitSeq, ckpt_seq: CommitSeq) -> bool {
        self.dropped_seq.is_some_and(|d| d < gc_h && d <= ckpt_seq)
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
    if layers.is_empty() {
        return Ok(None);
    }
    let mut stack_buf = [0u8; 72];
    let heap_buf;
    let probe: &[u8] = if let Some(s) = mvcc_key_inline(uk, seq, &mut stack_buf) {
        s
    } else {
        heap_buf = mvcc_key(uk, seq)?;
        &heap_buf
    };
    Ok(layers
        .iter()
        .filter_map(|l| lookup_mvcc_map(l, probe, uk, seq))
        .max_by_key(|&(s, _)| s))
}

fn prefix_range<'m, V>(
    layer: &'m BTreeMap<Vec<u8>, V>,
    prefix: &[u8],
) -> btree_map::Range<'m, Vec<u8>, V> {
    let end = prefix_upper_bound(prefix);
    let hi = end.as_deref().map_or(Bound::Unbounded, Bound::Excluded);
    layer.range::<[u8], _>((Bound::Included(prefix), hi))
}

fn put_newest<R>(
    merged: &mut BTreeMap<Vec<u8>, (CommitSeq, R)>,
    uk: &[u8],
    s: CommitSeq,
    read_seq: CommitSeq,
    v: impl FnOnce() -> R,
) {
    if s <= read_seq && merged.get(uk).is_none_or(|(cs, _)| *cs < s) {
        merged.insert(uk.to_vec(), (s, v()));
    }
}

fn merge_mem_layers<'b, V: 'b, R>(
    merged: &mut BTreeMap<Vec<u8>, (CommitSeq, R)>,
    layers: impl IntoIterator<Item = &'b BTreeMap<Vec<u8>, V>>,
    prefix: &[u8],
    read_seq: CommitSeq,
    cancel: &dyn CancelToken,
    mut from_mem: impl FnMut(&V) -> R,
) -> Result<(), DbError> {
    for layer in layers {
        ensure!(!cancel.is_cancelled(), DbError::Cancelled);
        for (mk, v) in prefix_range(layer, prefix) {
            let (uk, s) = split_mvcc_key(mk)?;
            put_newest(merged, uk, s, read_seq, || from_mem(v));
        }
    }
    Ok(())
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
    fn get_sty(&self, id: SegmentId) -> Result<StyEntry, DbError> {
        self.sty.get(&id).cloned().map_or_else(
            || open_sty(self.vfs, id, None, StripeCacheBudget::new(0)),
            Ok,
        )
    }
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
        let r = self.roots.root(PageDomain::Pk.root_index());
        let b = if r.0 == 0 {
            None
        } else {
            seek_mvcc_pk_cached(self.idx, r, uk, seq)?
        };
        match (m, b) {
            (Some((ms, mv)), Some((bs, _))) if ms >= bs => Ok(Some(mv.to_row_src())),
            (Some((_, mv)), None) => Ok(Some(mv.to_row_src())),
            (_, Some((_, lv))) => Ok(Some(leaf_to_src(lv)?)),
            (None, None) => Ok(None),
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
                if let Some(entry) = self.sty.get(&sid) {
                    Ok(Some(entry.fetch_single_row(
                        u64::from(ord),
                        proj,
                        cols.len(),
                    )?))
                } else {
                    let entry = open_sty(self.vfs, sid, None, StripeCacheBudget::new(0))?;
                    Ok(Some(entry.fetch_single_row(
                        u64::from(ord),
                        proj,
                        cols.len(),
                    )?))
                }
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
        from_mem: impl FnMut(&V) -> R,
    ) -> Result<BTreeMap<Vec<u8>, (CommitSeq, R)>, DbError> {
        ensure!(!cancel.is_cancelled(), DbError::Cancelled);
        let (root, mut merged) = (self.roots.root(dom.root_index()), BTreeMap::new());
        if root.0 != 0 {
            for (mk, val) in scan_prefix_in(self.idx, self.exp, dom, root, prefix)? {
                ensure!(!cancel.is_cancelled(), DbError::Cancelled);
                let (uk, s) = split_mvcc_key(&mk)?;
                let v = from_bt(val)?;
                put_newest(&mut merged, uk, s, read_seq, || v);
            }
        }
        merge_mem_layers(&mut merged, layers, prefix, read_seq, cancel, from_mem)?;
        Ok(merged)
    }
    fn materialize_sources(
        &self,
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
            Ok(self.get_sty(sid)?.reader)
        })?;
        let mut out = Vec::with_capacity(surviving.len());
        for (i, (uk, src)) in surviving.into_iter().enumerate() {
            ensure!(!cancel.is_cancelled(), DbError::Cancelled);
            let row = match src {
                RowSrc::Sty(_, _) => rows[i].take().unwrap(),
                RowSrc::Delete => continue,
                other => self
                    .decode_row_src(&def.columns, &uk, other, Some(proj))?
                    .unwrap(),
            };
            out.push((uk, row));
        }
        Ok(out)
    }
    fn collect_rows<'b>(
        &self,
        layers: impl IntoIterator<Item = &'b BTreeMap<Vec<u8>, MemEntry>>,
        def: &TableDef,
        read_seq: CommitSeq,
        projection: Option<&[usize]>,
        cancel: &dyn CancelToken,
    ) -> Result<Vec<PkRow>, DbError> {
        let proj = resolve_proj(def, projection)?;
        let surviving: Vec<_> = self
            .merge_prefix(
                PageDomain::Pk,
                layers,
                &def.table_id.to_be_bytes(),
                read_seq,
                cancel,
                |v| leaf_to_src(LeafValue::decode(&v)?),
                MemEntry::to_row_src,
            )?
            .into_iter()
            .filter_map(|(uk, (_, src))| (!matches!(src, RowSrc::Delete)).then_some((uk, src)))
            .collect();
        self.materialize_sources(def, surviving, &proj, cancel)
    }
}

fn resolve_proj(def: &TableDef, projection: Option<&[usize]>) -> Result<Vec<usize>, DbError> {
    match projection {
        Some(p) if p.iter().any(|&c| c >= def.columns.len()) => {
            Err(DbError::InvalidArgument("projection OOB"))
        }
        Some(p) => Ok(p.to_vec()),
        None => Ok((0..def.columns.len()).collect()),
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
    let mut latest = BTreeMap::new();
    merge_mem_layers(
        &mut latest,
        layers,
        &def.table_id.to_be_bytes(),
        CommitSeq::MAX,
        &NeverCancel,
        MemEntry::to_row_src,
    )?;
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
    fn sty_reader(&self, sid: SegmentId) -> Result<Arc<StyReader>, DbError> {
        self.rt
            .sty_readers
            .get(&sid)
            .map(|e| Arc::clone(&e.reader))
            .ok_or_else(|| DbError::MissingLiveSegment(SegmentKind::Sty.file_name(sid)))
    }
    fn apply_vdead(&mut self, vdead: impl IntoIterator<Item = (SegmentId, u64)>) {
        for (vid, bytes) in vdead {
            if let Some(vm) = self.catalog.vlogs.get_mut(&vid) {
                vm.dead_bytes = vm.dead_bytes.saturating_add(bytes).min(vm.total_bytes);
            }
        }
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
    stripe_cache_budget: Arc<StripeCacheBudget>,
    state_flag: AtomicU8,
    published_commit_seq: AtomicU64,
    next_tx_id: AtomicU64,
    logical_clock: AtomicU64,
    write_busy: AtomicBool,
    snapshots: SnapshotTracker,
    published: SyncLock<Arc<PublishedView>>,
    writer: SyncLock<WriterState>,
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
        TxError::Busy => DbError::InvalidArgument("exclusive write transaction already active"),
        TxError::UniqueViolation { .. } => DbError::InvalidArgument("unique violation"),
    }
}
fn validate_pk_len(pk: &[ScalarValue], def: &TableDef) -> Result<(), DbError> {
    ensure!(
        pk.len() == def.pk_cols.len(),
        DbError::SchemaMismatch(format!("PK length {} != {}", pk.len(), def.pk_cols.len()))
    );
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

impl DbEngine {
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
    fn write_staged_file(
        &self,
        name: &str,
        write_body: impl FnOnce(&dyn StoreFile) -> Result<(), DbError>,
    ) -> Result<(), DbError> {
        let file = self.guard_write(self.vfs.create_file(name).map_err(DbError::from))?;
        let res = (|| {
            write_body(file.as_ref())?;
            self.guard_sync(file.sync_data().map_err(DbError::from))?;
            self.sync_dir()
        })();
        drop(file);
        if res.is_err() {
            self.cleanup_staged_if_ready(&[String::from(name)]);
        }
        res
    }

    fn write_and_sync_slot(&self, ws: &WriterState, next: &SuperblockSlot) -> Result<(), DbError> {
        let cur = ws
            .rt
            .current_file
            .as_ref()
            .ok_or(DbError::InvalidArgument("missing CURRENT"))?;
        self.guard_write(write_superblock_slot(cur.as_ref(), next))?;
        self.guard_sync(cur.sync_data().map_err(DbError::from))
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

    fn latest_view(&self) -> (CommitSeq, Arc<PublishedView>) {
        (
            self.published_commit_seq.load(Ordering::Acquire),
            self.published.with(|v| Arc::clone(v)),
        )
    }
    /// Returns all currently live tables in the catalog.
    #[must_use]
    pub fn list_tables(&self) -> Vec<TableDef> {
        let (s, v) = self.latest_view();
        vis(&v.tables, s).cloned().collect()
    }
    /// Looks up a currently live table schema by name.
    #[must_use]
    pub fn table_def(&self, name: &str) -> Option<TableDef> {
        let (s, v) = self.latest_view();
        v.table_by_name(name, s).cloned()
    }
    /// Returns all currently live secondary and search indexes across all tables.
    #[must_use]
    pub fn list_indexes(&self) -> Vec<IndexDef> {
        let (s, v) = self.latest_view();
        vis(&v.indexes, s).cloned().collect()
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
            let strict = self.opts.durability == Durability::Immediate;
            if strict || ws.rt.mem_bytes >= self.opts.memtable_flush_bytes {
                self.flush_locked_inner(ws)?;
            }
            self.drain_pending_free(ws)?;
            self.unlink_retired_inner(ws)?;
            if strict || !ws.rt.pending_maint_edits.is_empty() {
                self.persist_superblock_flip(
                    ws,
                    &[],
                    ws.roots,
                    ws.index_allocated_pages,
                    None,
                    strict,
                )?;
            } else {
                let next = self.build_next_superblock(
                    ws,
                    ws.roots,
                    ws.index_allocated_pages,
                    None,
                    false,
                    ws.current_slot.active_manifest_id,
                    ws.current_slot.active_manifest_valid_len,
                    ws.current_slot.active_manifest_crc32c_masked,
                )?;
                let cur = ws
                    .rt
                    .current_file
                    .as_ref()
                    .ok_or(DbError::InvalidArgument("missing CURRENT"))?;
                self.guard_write(write_superblock_slot(cur.as_ref(), &next))?;
                ws.btree.on_superblock_synced();
                ws.current_slot = next;
            }
            ws.rt._lock = None;
            Ok(())
        })?;
        self.state_flag.store(STATE_CLOSED, Ordering::Release);
        Ok(())
    }
}
