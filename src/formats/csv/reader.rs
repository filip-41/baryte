//! Morsel-driven parallel SIMD CSV/TSV readers (`CsvSource` and single-pass speculative
//! `CsvReadAtSource`) with projection, filter-before-parse pushdown, and chunk-level SIMD UTF-8
//! validation.
//!
//! Architecture:
//! - [`CsvSource`] (borrowed `&'src [u8]`) and [`CsvReadAtSource`] (bounded-RAM single-pass
//!   speculative [`ReadAt`] reader over [`crate::io::SlabPool`]) are `Send + Sync` and designed
//!   for a single outer `Executor::run_parallel` loop.
//! - [`CsvReadAtSource`] eliminates the 2× full-file I/O pass: `new()` performs zero file reads
//!   on multi-chunk inputs; workers read each chunk ONCE into a pooled slab, count quotes to
//!   publish chunk parity, speculatively decode assuming `in_quote = false` while earlier chunks'
//!   reads are in flight, reconcile against exact entry parity before emitting, and re-scan the
//!   already-loaded slab only on the rare chunk whose actual entry state is `in_quote = true`.
//! - UTF-8 is validated once per chunk/slab via SIMD [`crate::kern::utf8::validate_utf8_with_tier`]
//!   instead of scalar per-cell `core::str::from_utf8`.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

use crate::host::{CancelToken, Executor, IoError, ReadAt, SyncLock};
use crate::io::SlabPool;
use crate::kern::csv::scan_csv_quote_parity_clamped;
use crate::model::columnar::{BudgetAccount, LogicalType, OwnedBatch, ScanPredicate, VectorBatch};

use super::decode::CsvScanPlan;
pub use super::decode::CsvWorkerState;
use super::scan::{
    ChunkRange, LOOKAHEAD_STRIP_BYTES, PAR_CSV_MIN_BYTES, StreamBudgetGuard,
    extend_window_to_unquoted_nl_read_at, find_unquoted_nl_in_slice, plan_slice_chunks,
};
use super::sniffer::{sniff_csv, sniff_csv_read_at};
use super::{CsvError, CsvOptions, CsvSchema, DEFAULT_CHUNK_SIZE};

const CHUNK_UNREAD: u8 = 0;
const CHUNK_READING: u8 = 1;
const CHUNK_PARITY_EVEN: u8 = 2;
const CHUNK_PARITY_ODD: u8 = 3;

const ENTRY_UNKNOWN: u8 = 0;
const ENTRY_OUTSIDE: u8 = 1;
const ENTRY_INSIDE: u8 = 2;

/// One parallel work unit (chunk) claimed lock-free from a [`CsvSource`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CsvMorsel {
    chunk_idx: usize,
    cursor: usize,
    end: usize,
    has_quotes: bool,
    utf8_checked: bool,
    chunk_valid_utf8: bool,
    morsel_seq: u64,
    sub_batch: u32,
}

impl CsvMorsel {
    /// Returns the zero-based chunk index in input order.
    #[inline]
    #[must_use]
    pub const fn chunk_idx(&self) -> usize {
        self.chunk_idx
    }

    /// Returns `true` if any quote byte may appear inside this chunk.
    #[inline]
    #[must_use]
    pub const fn has_quotes(&self) -> bool {
        self.has_quotes
    }
}

/// Parallel morsel-driven CSV/TSV scan source (`Send + Sync`) borrowing an in-memory slice.
pub struct CsvSource<'src> {
    src: &'src [u8],
    plan: CsvScanPlan,
    chunks: Vec<ChunkRange>,
    next_chunk: AtomicUsize,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CsvSource<'static>>();
};

impl<'src> CsvSource<'src> {
    /// Constructs a parallel morsel CSV source over `src` with the given `schema`, `opts`,
    /// optional column `projection`, and pushed `predicates` (indexed by projected column).
    pub fn new(
        src: &'src [u8],
        schema: CsvSchema,
        opts: CsvOptions,
        projection: Option<&[usize]>,
        predicates: Vec<ScanPredicate>,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
    ) -> Result<Self, CsvError> {
        if cancel.is_cancelled() {
            return Err(CsvError::Cancelled);
        }

        let plan = CsvScanPlan::new(schema, opts, projection, predicates)?;
        let data_start = plan.schema.data_start.min(src.len());
        let chunks = plan_slice_chunks(
            src,
            data_start,
            &plan.opts,
            plan.schema.delimiter,
            plan.schema.quote,
            plan.tier,
            exec,
            cancel,
        )?;

        Ok(Self {
            src,
            plan,
            chunks,
            next_chunk: AtomicUsize::new(0),
        })
    }

    /// Returns the resolved [`CsvSchema`].
    #[inline]
    #[must_use]
    pub fn schema(&self) -> &CsvSchema {
        &self.plan.schema
    }

    /// Returns the logical types of the projected output columns.
    #[inline]
    #[must_use]
    pub fn projected_types(&self) -> &[LogicalType] {
        &self.plan.proj_types
    }

    /// Returns the total number of parallel chunks (morsels) planned for this source.
    #[inline]
    #[must_use]
    pub fn num_morsels(&self) -> usize {
        self.chunks.len()
    }

    /// Allocates a reusable [`VectorBatch`] sized for `BATCH_SIZE` rows of this source's projected
    /// schema.
    #[must_use]
    pub fn new_batch(&self) -> VectorBatch<'src> {
        self.plan.new_batch()
    }

    /// Allocates a reusable per-worker scratchpad sized for `BATCH_SIZE * num_needed` field spans.
    #[must_use]
    pub fn new_worker_state(&self) -> CsvWorkerState {
        self.plan.new_worker_state()
    }

    /// Lock-free claims the next [`CsvMorsel`], returning `None` once all chunks are claimed.
    #[inline]
    pub fn claim_morsel(&self) -> Option<CsvMorsel> {
        let idx = self.next_chunk.fetch_add(1, Ordering::Relaxed);
        let range = self.chunks.get(idx)?;
        Some(CsvMorsel {
            chunk_idx: idx,
            cursor: range.start,
            end: range.end,
            has_quotes: range.has_quotes,
            utf8_checked: false,
            chunk_valid_utf8: false,
            morsel_seq: (idx as u64) << 32,
            sub_batch: 0,
        })
    }

    /// Fills `out` with up to `BATCH_SIZE` (2,048) dense rows from `morsel`, reusing `out`'s
    /// existing column capacities and `state`'s scratch buffers.
    pub fn next_batch(
        &self,
        morsel: &mut CsvMorsel,
        state: &mut CsvWorkerState,
        out: &mut VectorBatch<'src>,
    ) -> Result<bool, CsvError> {
        if !morsel.utf8_checked {
            morsel.chunk_valid_utf8 = self
                .plan
                .validate_chunk_utf8(&self.src[morsel.cursor..morsel.end]);
            morsel.utf8_checked = true;
        }
        self.plan.decode_next_batch(
            self.src,
            Some(self.src),
            None,
            &mut morsel.cursor,
            morsel.end,
            morsel.has_quotes,
            morsel.chunk_valid_utf8,
            morsel.morsel_seq,
            &mut morsel.sub_batch,
            state,
            out,
        )
    }
}

/// One parallel work unit claimed lock-free from a [`CsvReadAtSource`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CsvReadAtMorsel {
    chunk_idx: usize,
    file_start: usize,
    file_end: usize,
    chunk_file_base: usize,
    local_cursor: usize,
    local_end: usize,
    has_quotes: bool,
    chunk_valid_utf8: bool,
    loaded: bool,
    morsel_seq: u64,
    sub_batch: u32,
}

impl CsvReadAtMorsel {
    /// Returns the zero-based chunk index in input order.
    #[inline]
    #[must_use]
    pub const fn chunk_idx(&self) -> usize {
        self.chunk_idx
    }
}

/// Reusable per-worker scratchpad for [`CsvReadAtSource::next_batch`].
///
/// Reuses the chunk slab buffer across morsels so numeric and inline-string (`<= 12 B`) CSV scans
/// allocate zero [`crate::model::columnar::TrackedBuf`]s per chunk.
pub struct CsvReadAtWorkerState {
    inner: CsvWorkerState,
    chunk_buf: Vec<u8>,
    slab_reserved: usize,
    slab_budget: Option<Arc<dyn BudgetAccount>>,
    tail_budget: StreamBudgetGuard,
}

impl core::fmt::Debug for CsvReadAtWorkerState {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CsvReadAtWorkerState")
            .field("inner", &self.inner)
            .field("chunk_buf_len", &self.chunk_buf.len())
            .field("slab_reserved", &self.slab_reserved)
            .field("has_slab_budget", &self.slab_budget.is_some())
            .field("tail_budget", &self.tail_budget)
            .finish()
    }
}

impl Drop for CsvReadAtWorkerState {
    fn drop(&mut self) {
        let res = core::mem::take(&mut self.slab_reserved);
        if res > 0
            && let Some(acct) = &self.slab_budget
        {
            acct.release(res);
        }
    }
}

struct PrefetchedChunk {
    chunk_idx: usize,
    slab: Vec<u8>,
    reserved: usize,
    q_cnt: u64,
}

/// Single-pass speculative multi-chunk coordination state over [`ReadAt`] + [`SlabPool`].
struct SpeculativeChunksState {
    data_start: usize,
    file_len: usize,
    num_chunks: usize,
    workers: usize,
    strip_cap: usize,
    slab_pool: SlabPool,
    chunk_states: Vec<AtomicU8>,
    resolved_entry: Vec<AtomicU8>,
    /// Populated only if a caller drains chunks out of order on a single thread; empty in normal
    /// parallel runs.
    prefetched: SyncLock<Vec<PrefetchedChunk>>,
}

impl Drop for SpeculativeChunksState {
    fn drop(&mut self) {
        let mut list = self.prefetched.with(core::mem::take);
        for item in list.drain(..) {
            self.slab_pool.release_raw(item.slab, item.reserved);
        }
    }
}

/// RAII guard resetting `chunk_states[c]` from `CHUNK_READING` back to `CHUNK_UNREAD` on error or
/// unwind so no concurrent worker can ever observe a stuck `CHUNK_READING` state.
struct ReadingGuard<'a> {
    slot: &'a AtomicU8,
    armed: bool,
}

impl<'a> ReadingGuard<'a> {
    #[inline]
    fn new(slot: &'a AtomicU8) -> Self {
        Self { slot, armed: true }
    }

    #[inline]
    fn finish(mut self, parity_state: u8) {
        self.slot.store(parity_state, Ordering::Release);
        self.armed = false;
    }
}

impl Drop for ReadingGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.slot.store(CHUNK_UNREAD, Ordering::Release);
        }
    }
}

enum ReadAtMode {
    /// In-memory `ReadAt::as_slice()` fast path (zero `chunk_buf` reads).
    Slice(Vec<ChunkRange>),
    /// Small non-slice file (`< 256 KiB` with default chunk size) loaded once into `buf`.
    SmallOwned {
        buf: Vec<u8>,
        data_start: usize,
        has_quotes: bool,
    },
    /// Single-threaded large non-slice file streamed in 1 pass with `O(eff_chunk)` RAM.
    StreamingSingle { start: usize, end: usize },
    /// Multi-chunk parallel single-pass speculative reader over `ReadAt` + `SlabPool`.
    Speculative(SpeculativeChunksState),
}

/// Bounded-RAM single-pass speculative parallel CSV/TSV scan source backed by [`ReadAt`]
/// (`Send + Sync`).
///
/// Emits `'static` [`OwnedBatch`]es while keeping peak memory `O(threads * chunk_size)` and
/// reading each byte of clean multi-chunk files ~1× from [`ReadAt`].
pub struct CsvReadAtSource {
    reader: Arc<dyn ReadAt>,
    plan: CsvScanPlan,
    budget: Option<Arc<dyn BudgetAccount>>,
    eff_chunk: usize,
    mode: ReadAtMode,
    next_chunk: AtomicUsize,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CsvReadAtSource>();
    assert_send_sync::<CsvReadAtMorsel>();
    assert_send_sync::<CsvReadAtWorkerState>();
};

impl core::fmt::Debug for CsvReadAtSource {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CsvReadAtSource")
            .field("schema", &self.plan.schema)
            .field("eff_chunk", &self.eff_chunk)
            .field("num_morsels", &self.num_morsels())
            .field("has_budget", &self.budget.is_some())
            .finish()
    }
}

impl CsvReadAtSource {
    /// Constructs a bounded-RAM single-pass speculative CSV source over `reader` with the given
    /// `schema`, `opts`, optional `projection`, and pushed `predicates`.
    pub fn new(
        reader: Arc<dyn ReadAt>,
        schema: CsvSchema,
        opts: CsvOptions,
        projection: Option<&[usize]>,
        predicates: Vec<ScanPredicate>,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
    ) -> Result<Self, CsvError> {
        if cancel.is_cancelled() {
            return Err(CsvError::Cancelled);
        }

        let plan = CsvScanPlan::new(schema, opts, projection, predicates)?;
        let file_len =
            usize::try_from(reader.len()).map_err(|_| CsvError::Io(IoError::InvalidInput))?;
        let data_start = plan.schema.data_start.min(file_len);
        let data_len = file_len - data_start;
        let req_chunk = plan.opts.chunk_size.max(64);
        let (delim, quote, tier) = (plan.schema.delimiter, plan.schema.quote, plan.tier);

        let mut eff_chunk = req_chunk;
        let mode = if data_len == 0 {
            ReadAtMode::Slice(Vec::new())
        } else if let Some(slice) = reader.as_slice() {
            let chunks = plan_slice_chunks(
                slice, data_start, &plan.opts, delim, quote, tier, exec, cancel,
            )?;
            ReadAtMode::Slice(chunks)
        } else {
            let is_small = if req_chunk >= PAR_CSV_MIN_BYTES {
                data_len < PAR_CSV_MIN_BYTES
            } else {
                data_len <= req_chunk
            };
            if is_small {
                let mut buf = vec![0u8; data_len];
                reader.read_exact_at(data_start as u64, &mut buf)?;
                let has_quotes = scan_csv_quote_parity_clamped(&buf, quote, tier) > 0;
                ReadAtMode::SmallOwned {
                    buf,
                    data_start,
                    has_quotes,
                }
            } else if req_chunk >= PAR_CSV_MIN_BYTES && exec.parallelism() <= 1 {
                ReadAtMode::StreamingSingle {
                    start: data_start,
                    end: file_len,
                }
            } else {
                eff_chunk = if req_chunk == DEFAULT_CHUNK_SIZE && data_len <= req_chunk {
                    data_len
                        .div_ceil(exec.parallelism().max(1))
                        .max(64 * 1024)
                        .next_multiple_of(64)
                } else {
                    req_chunk
                };
                let num_chunks = data_len.div_ceil(eff_chunk);
                let mut chunk_states = Vec::with_capacity(num_chunks);
                let mut resolved_entry = Vec::with_capacity(num_chunks);
                for i in 0..num_chunks {
                    chunk_states.push(AtomicU8::new(CHUNK_UNREAD));
                    resolved_entry.push(AtomicU8::new(if i == 0 {
                        ENTRY_OUTSIDE
                    } else {
                        ENTRY_UNKNOWN
                    }));
                }
                let workers = exec.parallelism();
                let strip_cap = (eff_chunk / 4).clamp(64, LOOKAHEAD_STRIP_BYTES);
                ReadAtMode::Speculative(SpeculativeChunksState {
                    data_start,
                    file_len,
                    num_chunks,
                    workers,
                    strip_cap,
                    slab_pool: SlabPool::new(workers, eff_chunk, None),
                    chunk_states,
                    resolved_entry,
                    prefetched: SyncLock::new(Vec::new()),
                })
            }
        };

        Ok(Self {
            reader,
            plan,
            budget: None,
            eff_chunk,
            mode,
            next_chunk: AtomicUsize::new(0),
        })
    }

    /// Attaches a [`BudgetAccount`] used to track pooled chunk slabs, tail lookahead extensions,
    /// and owned [`crate::model::columnar::TrackedBuf`] allocations for out-of-line (`> 12 B`)
    /// string values.
    #[inline]
    #[must_use]
    pub fn with_budget(mut self, budget: Arc<dyn BudgetAccount>) -> Self {
        if let ReadAtMode::Speculative(spec) = &mut self.mode {
            spec.slab_pool = SlabPool::new(spec.workers, self.eff_chunk, Some(Arc::clone(&budget)));
        }
        self.budget = Some(budget);
        self
    }

    /// Returns the resolved [`CsvSchema`].
    #[inline]
    #[must_use]
    pub fn schema(&self) -> &CsvSchema {
        &self.plan.schema
    }

    /// Returns the logical types of the projected output columns.
    #[inline]
    #[must_use]
    pub fn projected_types(&self) -> &[LogicalType] {
        &self.plan.proj_types
    }

    /// Returns the total number of parallel chunks (morsels) planned for this source.
    #[inline]
    #[must_use]
    pub fn num_morsels(&self) -> usize {
        match &self.mode {
            ReadAtMode::Slice(c) => c.len(),
            ReadAtMode::Speculative(s) => s.num_chunks,
            ReadAtMode::SmallOwned { .. } | ReadAtMode::StreamingSingle { .. } => 1,
        }
    }

    /// Allocates a reusable `'static` [`OwnedBatch`] sized for `BATCH_SIZE` rows of this source's
    /// projected schema.
    #[must_use]
    pub fn new_batch(&self) -> OwnedBatch {
        self.plan.new_batch()
    }

    /// Allocates a reusable per-worker scratchpad (including the reusable chunk slab buffer).
    #[must_use]
    pub fn new_worker_state(&self) -> CsvReadAtWorkerState {
        CsvReadAtWorkerState {
            inner: self.plan.new_worker_state(),
            chunk_buf: Vec::new(),
            slab_reserved: 0,
            slab_budget: self.budget.clone(),
            tail_budget: StreamBudgetGuard::new(self.budget.clone()),
        }
    }

    /// Lock-free claims the next [`CsvReadAtMorsel`], returning `None` once all chunks are claimed.
    #[inline]
    pub fn claim_morsel(&self) -> Option<CsvReadAtMorsel> {
        let idx = self.next_chunk.fetch_add(1, Ordering::Relaxed);
        match &self.mode {
            ReadAtMode::Slice(chunks) => {
                let range = chunks.get(idx)?;
                Some(CsvReadAtMorsel {
                    chunk_idx: idx,
                    file_start: range.start,
                    file_end: range.end,
                    chunk_file_base: 0,
                    local_cursor: range.start,
                    local_end: range.end,
                    has_quotes: range.has_quotes,
                    chunk_valid_utf8: false,
                    loaded: false,
                    morsel_seq: (idx as u64) << 32,
                    sub_batch: 0,
                })
            }
            ReadAtMode::SmallOwned {
                buf,
                data_start,
                has_quotes,
            } => {
                if idx > 0 {
                    return None;
                }
                Some(CsvReadAtMorsel {
                    chunk_idx: 0,
                    file_start: *data_start,
                    file_end: data_start + buf.len(),
                    chunk_file_base: *data_start,
                    local_cursor: 0,
                    local_end: buf.len(),
                    has_quotes: *has_quotes,
                    chunk_valid_utf8: false,
                    loaded: false,
                    morsel_seq: 0,
                    sub_batch: 0,
                })
            }
            ReadAtMode::StreamingSingle { start, end } => {
                if idx > 0 {
                    return None;
                }
                Some(CsvReadAtMorsel {
                    chunk_idx: 0,
                    file_start: *start,
                    file_end: *end,
                    chunk_file_base: *start,
                    local_cursor: 0,
                    local_end: 0,
                    has_quotes: false,
                    chunk_valid_utf8: false,
                    loaded: false,
                    morsel_seq: 0,
                    sub_batch: 0,
                })
            }
            ReadAtMode::Speculative(spec) => {
                if idx >= spec.num_chunks {
                    return None;
                }
                let raw_start = spec
                    .data_start
                    .saturating_add(idx.saturating_mul(self.eff_chunk));
                let raw_end = raw_start.saturating_add(self.eff_chunk).min(spec.file_len);
                Some(CsvReadAtMorsel {
                    chunk_idx: idx,
                    file_start: raw_start,
                    file_end: raw_end,
                    chunk_file_base: raw_start,
                    local_cursor: 0,
                    local_end: 0,
                    has_quotes: false,
                    chunk_valid_utf8: false,
                    loaded: false,
                    morsel_seq: (idx as u64) << 32,
                    sub_batch: 0,
                })
            }
        }
    }

    fn ensure_worker_slab(
        &self,
        spec: &SpeculativeChunksState,
        state: &mut CsvReadAtWorkerState,
        raw_len: usize,
    ) -> Result<(), CsvError> {
        state.tail_budget.release_all();
        let cap_limit = self.eff_chunk.saturating_mul(2);
        if state.chunk_buf.capacity() < raw_len || state.chunk_buf.capacity() > cap_limit {
            if state.chunk_buf.capacity() > 0 || state.slab_reserved > 0 {
                let old = core::mem::take(&mut state.chunk_buf);
                let old_res = core::mem::take(&mut state.slab_reserved);
                spec.slab_pool.release_raw(old, old_res);
            }
            let (slab, reserved) = spec.slab_pool.acquire_raw()?;
            state.chunk_buf = slab;
            state.slab_reserved = reserved;
        }
        Ok(())
    }

    fn replace_worker_slab(
        spec: &SpeculativeChunksState,
        state: &mut CsvReadAtWorkerState,
        slab: Vec<u8>,
        reserved: usize,
    ) {
        state.tail_budget.release_all();
        if state.chunk_buf.capacity() > 0 || state.slab_reserved > 0 {
            let old = core::mem::take(&mut state.chunk_buf);
            let old_res = core::mem::take(&mut state.slab_reserved);
            spec.slab_pool.release_raw(old, old_res);
        }
        state.chunk_buf = slab;
        state.slab_reserved = reserved;
    }

    /// Reads raw chunk `c` into `state.chunk_buf` ONCE and publishes its quote parity.
    fn load_raw_chunk(
        &self,
        spec: &SpeculativeChunksState,
        c: usize,
        state: &mut CsvReadAtWorkerState,
        cancel: &dyn CancelToken,
    ) -> Result<u64, CsvError> {
        let raw_start = spec
            .data_start
            .saturating_add(c.saturating_mul(self.eff_chunk));
        let raw_end = raw_start.saturating_add(self.eff_chunk).min(spec.file_len);
        let raw_len = raw_end - raw_start;

        loop {
            if cancel.is_cancelled() {
                return Err(CsvError::Cancelled);
            }
            match spec.chunk_states[c].compare_exchange(
                CHUNK_UNREAD,
                CHUNK_READING,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    let guard = ReadingGuard::new(&spec.chunk_states[c]);
                    self.ensure_worker_slab(spec, state, raw_len)?;
                    state.chunk_buf.resize(raw_len, 0);
                    self.reader
                        .read_exact_at(raw_start as u64, &mut state.chunk_buf)?;
                    let q_cnt = scan_csv_quote_parity_clamped(
                        &state.chunk_buf,
                        self.plan.schema.quote,
                        self.plan.tier,
                    );
                    let parity_state = if (q_cnt & 1) == 0 {
                        CHUNK_PARITY_EVEN
                    } else {
                        CHUNK_PARITY_ODD
                    };
                    guard.finish(parity_state);
                    return Ok(q_cnt);
                }
                Err(CHUNK_READING) => {
                    core::hint::spin_loop();
                }
                Err(_) => {
                    // Parity is already `>= CHUNK_PARITY_EVEN`. Take the prefetched slab if
                    // cached; otherwise fall back to reading without clobbering published parity.
                    let cached = spec.prefetched.with(|list| {
                        list.iter()
                            .position(|item| item.chunk_idx == c)
                            .map(|pos| list.swap_remove(pos))
                    });
                    if let Some(item) = cached {
                        Self::replace_worker_slab(spec, state, item.slab, item.reserved);
                        return Ok(item.q_cnt);
                    }
                    self.ensure_worker_slab(spec, state, raw_len)?;
                    state.chunk_buf.resize(raw_len, 0);
                    self.reader
                        .read_exact_at(raw_start as u64, &mut state.chunk_buf)?;
                    let q_cnt = scan_csv_quote_parity_clamped(
                        &state.chunk_buf,
                        self.plan.schema.quote,
                        self.plan.tier,
                    );
                    return Ok(q_cnt);
                }
            }
        }
    }

    /// Non-blocking propagation of already-published chunk parities up to `c`.
    fn try_entry_in_quote_fast(spec: &SpeculativeChunksState, c: usize) -> Option<bool> {
        let known = spec.resolved_entry[c].load(Ordering::Acquire);
        if known != ENTRY_UNKNOWN {
            return Some(known == ENTRY_INSIDE);
        }
        let mut base = c;
        while base > 0 && spec.resolved_entry[base].load(Ordering::Acquire) == ENTRY_UNKNOWN {
            base -= 1;
        }
        let mut parity = spec.resolved_entry[base].load(Ordering::Acquire) == ENTRY_INSIDE;
        for k in base..c {
            let st = spec.chunk_states[k].load(Ordering::Acquire);
            if st < CHUNK_PARITY_EVEN {
                return None;
            }
            parity ^= st == CHUNK_PARITY_ODD;
            spec.resolved_entry[k + 1].store(
                if parity { ENTRY_INSIDE } else { ENTRY_OUTSIDE },
                Ordering::Release,
            );
        }
        Some(parity)
    }

    /// Resolves exact quote-entry state for chunk `c` without inter-worker deadlocks:
    /// - Uses already-published parities immediately.
    /// - Spins briefly ONLY while an earlier chunk is actively inside `CHUNK_READING` (depth-1
    ///   wait-for graph, guaranteed acyclic and Drop-guarded).
    /// - If an earlier chunk is `CHUNK_UNREAD` (out-of-order single-thread caller), reads and
    ///   caches it in `spec.prefetched` so it is still read only once from `ReadAt`.
    fn resolve_entry_in_quote(
        &self,
        spec: &SpeculativeChunksState,
        c: usize,
        cancel: &dyn CancelToken,
    ) -> Result<bool, CsvError> {
        if let Some(v) = Self::try_entry_in_quote_fast(spec, c) {
            return Ok(v);
        }
        let mut base = c;
        while base > 0 && spec.resolved_entry[base].load(Ordering::Acquire) == ENTRY_UNKNOWN {
            base -= 1;
        }
        let mut parity = spec.resolved_entry[base].load(Ordering::Acquire) == ENTRY_INSIDE;
        let mut k = base;
        while k < c {
            if cancel.is_cancelled() {
                return Err(CsvError::Cancelled);
            }
            let st = spec.chunk_states[k].load(Ordering::Acquire);
            match st {
                CHUNK_PARITY_EVEN | CHUNK_PARITY_ODD => {
                    parity ^= st == CHUNK_PARITY_ODD;
                    spec.resolved_entry[k + 1].store(
                        if parity { ENTRY_INSIDE } else { ENTRY_OUTSIDE },
                        Ordering::Release,
                    );
                    k += 1;
                }
                CHUNK_READING => {
                    core::hint::spin_loop();
                }
                _ => {
                    // Out-of-order caller: claim `CHUNK_UNREAD -> CHUNK_READING`, read chunk `k`
                    // once into a pooled slab, and stash it in `prefetched` for chunk `k`'s owner.
                    if spec.chunk_states[k]
                        .compare_exchange(
                            CHUNK_UNREAD,
                            CHUNK_READING,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        let guard = ReadingGuard::new(&spec.chunk_states[k]);
                        let raw_start = spec
                            .data_start
                            .saturating_add(k.saturating_mul(self.eff_chunk));
                        let raw_end = raw_start.saturating_add(self.eff_chunk).min(spec.file_len);
                        let raw_len = raw_end - raw_start;
                        let (mut slab, reserved) = spec.slab_pool.acquire_raw()?;
                        slab.resize(raw_len, 0);
                        if let Err(e) = self.reader.read_exact_at(raw_start as u64, &mut slab) {
                            spec.slab_pool.release_raw(slab, reserved);
                            return Err(e.into());
                        }
                        let q_cnt = scan_csv_quote_parity_clamped(
                            &slab,
                            self.plan.schema.quote,
                            self.plan.tier,
                        );
                        let p_st = if (q_cnt & 1) == 0 {
                            CHUNK_PARITY_EVEN
                        } else {
                            CHUNK_PARITY_ODD
                        };
                        spec.prefetched.with(|list| {
                            list.push(PrefetchedChunk {
                                chunk_idx: k,
                                slab,
                                reserved,
                                q_cnt,
                            });
                        });
                        guard.finish(p_st);
                    }
                }
            }
        }
        Ok(parity)
    }

    /// Finalizes a loaded chunk's exact `[local_start..local_end)` slice given verified
    /// `actual_in_quote`, extending past `raw_end` to the next unquoted `\n` when needed.
    #[allow(clippy::too_many_arguments)]
    fn finalize_speculative_chunk(
        &self,
        spec: &SpeculativeChunksState,
        morsel: &mut CsvReadAtMorsel,
        state: &mut CsvReadAtWorkerState,
        raw_len: usize,
        q_cnt: u64,
        actual_in_quote: bool,
        cancel: &dyn CancelToken,
    ) -> Result<bool, CsvError> {
        let c = morsel.chunk_idx;
        let raw_start = morsel.file_start;
        let raw_end = morsel.file_end;
        let (delim, quote, tier) = (
            self.plan.schema.delimiter,
            self.plan.schema.quote,
            self.plan.tier,
        );

        let local_start = if c == 0 {
            0usize
        } else {
            let mut prev_in_q = if actual_in_quote { !0u64 } else { 0u64 };
            let mut saw_q = false;
            let Some(rel) = find_unquoted_nl_in_slice(
                &state.chunk_buf[..raw_len],
                delim,
                quote,
                tier,
                &mut prev_in_q,
                &mut saw_q,
            ) else {
                // No unquoted newline inside `[raw_start..raw_end)`: B_c == B_{c+1}, so chunk `c`
                // owns zero rows and requires zero lookahead I/O.
                morsel.local_cursor = 0;
                morsel.local_end = 0;
                morsel.loaded = true;
                return Ok(false);
            };
            rel
        };

        let exit_in_quote = actual_in_quote ^ ((q_cnt & 1) != 0);
        let mut has_quotes = q_cnt > 0;
        if c + 1 < spec.num_chunks {
            let tail_has_q = extend_window_to_unquoted_nl_read_at(
                self.reader.as_ref(),
                spec.file_len,
                raw_end,
                delim,
                quote,
                exit_in_quote,
                tier,
                spec.strip_cap,
                LOOKAHEAD_STRIP_BYTES,
                &mut state.tail_budget,
                &mut state.chunk_buf,
                cancel,
            )?;
            has_quotes |= tail_has_q;
        }

        let local_end = state.chunk_buf.len();
        morsel.chunk_file_base = raw_start;
        morsel.local_cursor = local_start;
        morsel.local_end = local_end;
        morsel.has_quotes = has_quotes;
        morsel.chunk_valid_utf8 = self
            .plan
            .validate_chunk_utf8(&state.chunk_buf[local_start..local_end]);
        morsel.loaded = true;
        Ok(local_start < local_end)
    }

    /// Fills `out` with up to `BATCH_SIZE` (2,048) dense owned rows from `morsel`, reusing `out`'s
    /// existing column capacities and `state`'s chunk/scratch buffers, while honoring `cancel`.
    pub fn next_batch(
        &self,
        morsel: &mut CsvReadAtMorsel,
        state: &mut CsvReadAtWorkerState,
        out: &mut OwnedBatch,
        cancel: &dyn CancelToken,
    ) -> Result<bool, CsvError> {
        if cancel.is_cancelled() {
            return Err(CsvError::Cancelled);
        }
        match &self.mode {
            ReadAtMode::Slice(_) => {
                let slice = self
                    .reader
                    .as_slice()
                    .expect("Slice mode requires ReadAt::as_slice()");
                if !morsel.loaded {
                    morsel.chunk_valid_utf8 = self
                        .plan
                        .validate_chunk_utf8(&slice[morsel.local_cursor..morsel.local_end]);
                    morsel.loaded = true;
                }
                self.plan.decode_next_batch(
                    slice,
                    None,
                    self.budget.as_ref(),
                    &mut morsel.local_cursor,
                    morsel.local_end,
                    morsel.has_quotes,
                    morsel.chunk_valid_utf8,
                    morsel.morsel_seq,
                    &mut morsel.sub_batch,
                    &mut state.inner,
                    out,
                )
            }
            ReadAtMode::SmallOwned {
                buf, data_start, ..
            } => {
                if !morsel.loaded {
                    morsel.chunk_valid_utf8 = self
                        .plan
                        .validate_chunk_utf8(&buf[morsel.local_cursor..morsel.local_end]);
                    morsel.loaded = true;
                }
                self.plan
                    .decode_next_batch(
                        buf,
                        None,
                        self.budget.as_ref(),
                        &mut morsel.local_cursor,
                        morsel.local_end,
                        morsel.has_quotes,
                        morsel.chunk_valid_utf8,
                        morsel.morsel_seq,
                        &mut morsel.sub_batch,
                        &mut state.inner,
                        out,
                    )
                    .map_err(|e| e.add_offset(*data_start))
            }
            ReadAtMode::Speculative(spec) => {
                if !morsel.loaded {
                    let c = morsel.chunk_idx;
                    let raw_start = morsel.file_start;
                    let raw_end = morsel.file_end;
                    let raw_len = raw_end - raw_start;
                    let q_cnt = self.load_raw_chunk(spec, c, state, cancel)?;

                    if let Some(actual_in_quote) = Self::try_entry_in_quote_fast(spec, c) {
                        if !self.finalize_speculative_chunk(
                            spec,
                            morsel,
                            state,
                            raw_len,
                            q_cnt,
                            actual_in_quote,
                            cancel,
                        )? {
                            out.clear_for_reuse();
                            return Ok(false);
                        }
                    } else if q_cnt == 0 {
                        // Speculative fast path: parse batch 0 assuming `in_quote = false` while
                        // earlier chunks finish their `read_exact_at`, then verify against exact
                        // entry parity before emitting.
                        let spec_start =
                            memchr::memchr(b'\n', &state.chunk_buf[..raw_len]).map(|r| r + 1);
                        let spec_safe_end = spec_start.and_then(|s| {
                            (s < raw_len)
                                .then(|| {
                                    memchr::memrchr(b'\n', &state.chunk_buf[s..raw_len])
                                        .map(|r| s + r + 1)
                                })
                                .flatten()
                        });

                        if let (Some(s), Some(safe_end)) = (spec_start, spec_safe_end)
                            && safe_end > s
                        {
                            let raw_utf8_ok =
                                self.plan.validate_chunk_utf8(&state.chunk_buf[s..raw_len]);
                            let mut spec_cursor = s;
                            let mut spec_sub = 0u32;
                            let spec_res = self.plan.decode_next_batch(
                                &state.chunk_buf[..raw_len],
                                None,
                                self.budget.as_ref(),
                                &mut spec_cursor,
                                safe_end,
                                false,
                                raw_utf8_ok,
                                morsel.morsel_seq,
                                &mut spec_sub,
                                &mut state.inner,
                                out,
                            );

                            // Reconcile against exact entry quote parity before emitting or
                            // surfacing any speculative error.
                            let actual_in_quote = self.resolve_entry_in_quote(spec, c, cancel)?;
                            if !actual_in_quote {
                                // Speculation HIT: return speculative error immediately without
                                // performing unnecessary tail lookahead I/O.
                                let got_batch = match spec_res {
                                    Ok(got) => got,
                                    Err(e) => return Err(e.add_offset(raw_start)),
                                };
                                // Extend tail past `raw_end` to `B_{c+1}`.
                                let mut has_quotes = false;
                                let mut tail_utf8_ok = true;
                                if c + 1 < spec.num_chunks {
                                    let tail_start = state.chunk_buf.len();
                                    let tail_has_q = extend_window_to_unquoted_nl_read_at(
                                        self.reader.as_ref(),
                                        spec.file_len,
                                        raw_end,
                                        self.plan.schema.delimiter,
                                        self.plan.schema.quote,
                                        false,
                                        self.plan.tier,
                                        spec.strip_cap,
                                        LOOKAHEAD_STRIP_BYTES,
                                        &mut state.tail_budget,
                                        &mut state.chunk_buf,
                                        cancel,
                                    )?;
                                    has_quotes = tail_has_q;
                                    tail_utf8_ok = self
                                        .plan
                                        .validate_chunk_utf8(&state.chunk_buf[tail_start..]);
                                }
                                morsel.chunk_file_base = raw_start;
                                morsel.local_cursor = spec_cursor;
                                morsel.local_end = state.chunk_buf.len();
                                morsel.has_quotes = has_quotes;
                                morsel.chunk_valid_utf8 = raw_utf8_ok && tail_utf8_ok;
                                morsel.sub_batch = spec_sub;
                                morsel.loaded = true;
                                if got_batch {
                                    return Ok(true);
                                }
                                // All rows in `s..safe_end` were filtered out; fall through to
                                // decode `[safe_end..local_end]`.
                            } else {
                                // Rare speculation MISS (`actual_in_quote == true`): discard
                                // speculative output and re-finalize using the already-loaded slab
                                // (zero extra ReadAt I/O for `[raw_start..raw_end)`).
                                out.clear_for_reuse();
                                if !self.finalize_speculative_chunk(
                                    spec, morsel, state, raw_len, q_cnt, true, cancel,
                                )? {
                                    return Ok(false);
                                }
                            }
                        } else {
                            let actual_in_quote = self.resolve_entry_in_quote(spec, c, cancel)?;
                            if !self.finalize_speculative_chunk(
                                spec,
                                morsel,
                                state,
                                raw_len,
                                q_cnt,
                                actual_in_quote,
                                cancel,
                            )? {
                                out.clear_for_reuse();
                                return Ok(false);
                            }
                        }
                    } else {
                        let actual_in_quote = self.resolve_entry_in_quote(spec, c, cancel)?;
                        if !self.finalize_speculative_chunk(
                            spec,
                            morsel,
                            state,
                            raw_len,
                            q_cnt,
                            actual_in_quote,
                            cancel,
                        )? {
                            out.clear_for_reuse();
                            return Ok(false);
                        }
                    }
                }

                self.plan
                    .decode_next_batch(
                        &state.chunk_buf[..morsel.local_end],
                        None,
                        self.budget.as_ref(),
                        &mut morsel.local_cursor,
                        morsel.local_end,
                        morsel.has_quotes,
                        morsel.chunk_valid_utf8,
                        morsel.morsel_seq,
                        &mut morsel.sub_batch,
                        &mut state.inner,
                        out,
                    )
                    .map_err(|e| e.add_offset(morsel.chunk_file_base))
            }
            ReadAtMode::StreamingSingle { .. } => loop {
                if cancel.is_cancelled() {
                    return Err(CsvError::Cancelled);
                }
                if morsel.loaded && morsel.local_cursor < morsel.local_end {
                    let got = self
                        .plan
                        .decode_next_batch(
                            &state.chunk_buf[..morsel.local_end],
                            None,
                            self.budget.as_ref(),
                            &mut morsel.local_cursor,
                            morsel.local_end,
                            morsel.has_quotes,
                            morsel.chunk_valid_utf8,
                            morsel.morsel_seq,
                            &mut morsel.sub_batch,
                            &mut state.inner,
                            out,
                        )
                        .map_err(|e| e.add_offset(morsel.chunk_file_base))?;
                    if got {
                        return Ok(true);
                    }
                }
                if morsel.file_start >= morsel.file_end {
                    state.tail_budget.release_all();
                    out.clear_for_reuse();
                    return Ok(false);
                }
                if cancel.is_cancelled() {
                    return Err(CsvError::Cancelled);
                }
                state.tail_budget.release_all();
                let win_start = morsel.file_start;
                let rem = morsel.file_end - win_start;
                let base_len = rem.min(self.eff_chunk);
                let cap_limit = self.eff_chunk.saturating_mul(4);
                if state.chunk_buf.capacity() > cap_limit && base_len <= self.eff_chunk {
                    state.chunk_buf = Vec::new();
                }
                state.chunk_buf.resize(base_len, 0);
                self.reader
                    .read_exact_at(win_start as u64, &mut state.chunk_buf)?;
                let q_cnt = scan_csv_quote_parity_clamped(
                    &state.chunk_buf,
                    self.plan.schema.quote,
                    self.plan.tier,
                );
                let mut has_quotes = q_cnt > 0;
                let ends_clean_nl =
                    (q_cnt & 1) == 0 && state.chunk_buf.last().copied() == Some(b'\n');
                if win_start + base_len < morsel.file_end && !ends_clean_nl {
                    let tail_has_q = extend_window_to_unquoted_nl_read_at(
                        self.reader.as_ref(),
                        morsel.file_end,
                        win_start + base_len,
                        self.plan.schema.delimiter,
                        self.plan.schema.quote,
                        (q_cnt & 1) != 0,
                        self.plan.tier,
                        LOOKAHEAD_STRIP_BYTES,
                        0,
                        &mut state.tail_budget,
                        &mut state.chunk_buf,
                        cancel,
                    )?;
                    has_quotes |= tail_has_q;
                }
                let win_len = state.chunk_buf.len();
                morsel.chunk_file_base = win_start;
                morsel.file_start = win_start + win_len;
                morsel.local_cursor = 0;
                morsel.local_end = win_len;
                morsel.has_quotes = has_quotes;
                morsel.chunk_valid_utf8 =
                    self.plan.validate_chunk_utf8(&state.chunk_buf[..win_len]);
                morsel.loaded = true;
            },
        }
    }
}

/// Sniffs `src` and reads all matching rows into deterministically ordered [`VectorBatch`]es in
/// parallel on `exec`.
pub fn read_csv_batches<'src>(
    src: &'src [u8],
    opts: CsvOptions,
    projection: Option<&[usize]>,
    predicates: Vec<ScanPredicate>,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<(CsvSchema, Vec<VectorBatch<'src>>), CsvError> {
    let schema = sniff_csv(src, &opts)?;
    let batches = read_csv_batches_with_schema(
        src,
        schema.clone(),
        opts,
        projection,
        predicates,
        exec,
        cancel,
    )?;
    Ok((schema, batches))
}

#[allow(clippy::too_many_arguments)]
fn run_parallel_csv_scan<M, S, B>(
    num_morsels: usize,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    new_state: impl Fn() -> S + Sync,
    new_batch: impl Fn() -> B + Sync,
    claim: impl Fn() -> Option<(usize, M)> + Sync,
    next_batch: impl Fn(&mut M, &mut S, &mut B) -> Result<bool, CsvError> + Sync,
    batch_seq: impl Fn(&B) -> u64,
) -> Result<Vec<B>, CsvError>
where
    B: Send,
{
    if cancel.is_cancelled() {
        return Err(CsvError::Cancelled);
    }
    if num_morsels == 0 {
        return Ok(Vec::new());
    }

    let workers = exec.parallelism().min(num_morsels).max(1);
    let collected: SyncLock<Vec<B>> = SyncLock::new(Vec::new());
    let first_err: SyncLock<Option<(usize, CsvError)>> = SyncLock::new(None);

    exec.run_parallel(workers, &|_wid, _active| {
        let mut state = new_state();
        let mut local_batches = Vec::new();
        while let Some((chunk_idx, mut morsel)) = claim() {
            loop {
                if cancel.is_cancelled() {
                    first_err.with(|slot| {
                        if slot.is_none() {
                            *slot = Some((chunk_idx, CsvError::Cancelled));
                        }
                    });
                    return;
                }
                let mut batch = new_batch();
                match next_batch(&mut morsel, &mut state, &mut batch) {
                    Ok(true) => local_batches.push(batch),
                    Ok(false) => break,
                    Err(err) => {
                        first_err.with(|slot| match slot {
                            Some((prev_idx, _)) if *prev_idx <= chunk_idx => {}
                            _ => *slot = Some((chunk_idx, err)),
                        });
                        return;
                    }
                }
            }
        }
        if !local_batches.is_empty() {
            collected.with(|all| all.append(&mut local_batches));
        }
    });

    if let Some((_, err)) = first_err.into_inner() {
        return Err(err);
    }
    if cancel.is_cancelled() {
        return Err(CsvError::Cancelled);
    }

    let mut batches = collected.into_inner();
    batches.sort_unstable_by_key(batch_seq);
    Ok(batches)
}

/// Reads all matching rows of `src` using an explicit [`CsvSchema`] into deterministically ordered
/// [`VectorBatch`]es in parallel on `exec`.
pub fn read_csv_batches_with_schema<'src>(
    src: &'src [u8],
    schema: CsvSchema,
    opts: CsvOptions,
    projection: Option<&[usize]>,
    predicates: Vec<ScanPredicate>,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<Vec<VectorBatch<'src>>, CsvError> {
    let source = CsvSource::new(src, schema, opts, projection, predicates, exec, cancel)?;
    run_parallel_csv_scan(
        source.num_morsels(),
        exec,
        cancel,
        || source.new_worker_state(),
        || source.new_batch(),
        || source.claim_morsel().map(|m| (m.chunk_idx, m)),
        |m, s, b| source.next_batch(m, s, b),
        |b| b.batch_seq,
    )
}

/// Sniffs `reader` (reading `<= 32 KiB`, or extending until row 0 closes) and reads all matching
/// rows into deterministically ordered `'static` [`OwnedBatch`]es in parallel on `exec` with
/// bounded `O(threads * chunk_size)` scan RAM and ~1× single-pass file I/O.
pub fn read_csv_read_at_batches(
    reader: Arc<dyn ReadAt>,
    opts: CsvOptions,
    projection: Option<&[usize]>,
    predicates: Vec<ScanPredicate>,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<(CsvSchema, Vec<OwnedBatch>), CsvError> {
    let schema = sniff_csv_read_at(reader.as_ref(), &opts)?;
    let source = CsvReadAtSource::new(
        reader,
        schema.clone(),
        opts,
        projection,
        predicates,
        exec,
        cancel,
    )?;
    let batches = run_parallel_csv_scan(
        source.num_morsels(),
        exec,
        cancel,
        || source.new_worker_state(),
        || source.new_batch(),
        || source.claim_morsel().map(|m| (m.chunk_idx, m)),
        |m, s, b| source.next_batch(m, s, b, cancel),
        |b| b.batch_seq,
    )?;
    Ok((schema, batches))
}
