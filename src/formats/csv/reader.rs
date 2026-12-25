//! Morsel-driven parallel SIMD CSV/TSV readers (`CsvSource` and single-pass speculative
//! `CsvReadAtSource`) with projection, filter-before-parse pushdown, raw-slice pre-filtering,
//! zero-copy slab sharing, and chunk-level SIMD UTF-8 validation.

use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

use crate::host::{CancelToken, Executor, IoError, NeverCancel, ReadAt, SyncLock};
use crate::io::SlabPool;
use crate::kern::csv::scan_csv_quote_parity_clamped;
use crate::model::columnar::{
    BudgetAccount, DynMorselSource, DynamicFilterSlot, LogicalType, OwnedBatch, ScanPredicate,
    TrackedBuf, VectorBatch,
};

pub use super::decode::CsvWorkerState;
use super::decode::{ChunkInput, CsvRawPrefilter, CsvScanPlan, WorkerChunkSlab};
use super::scan::{
    CHUNK_PARITY_ODD, CHUNK_PARITY_ZERO, CHUNK_UNREAD, ENTRY_INSIDE, ENTRY_OUTSIDE, ENTRY_UNKNOWN,
    LOOKAHEAD_STRIP_BYTES, PAR_CSV_MIN_BYTES, SlicePlan, SliceSpecState, StreamBudgetGuard,
    entry_to_state, extend_window_to_unquoted_nl_read_at, find_unquoted_nl_in_slice,
    plan_slice_chunks,
};
use super::sniffer::{sniff_csv, sniff_csv_read_at};
use super::{CsvError, CsvOptions, CsvSchema, DEFAULT_CHUNK_SIZE};

const CHUNK_PARITY_EVEN: u8 = 1;
const CHUNK_PARITY_ODD_RA: u8 = 2;

#[inline(always)]
const fn parity_to_state(q_cnt: u64) -> u8 {
    if (q_cnt & 1) == 0 {
        CHUNK_PARITY_EVEN
    } else {
        CHUNK_PARITY_ODD_RA
    }
}

struct CsvMorselCore {
    plan: CsvScanPlan,
    dynamic_filter: Option<Arc<DynamicFilterSlot>>,
    next_chunk: AtomicUsize,
}

impl CsvMorselCore {
    fn new(
        schema: CsvSchema,
        opts: CsvOptions,
        projection: Option<&[usize]>,
        predicates: Vec<ScanPredicate>,
        cancel: &dyn CancelToken,
    ) -> Result<Self, CsvError> {
        if cancel.is_cancelled() {
            return Err(CsvError::Cancelled);
        }
        Ok(Self {
            plan: CsvScanPlan::new(schema, opts, projection, predicates)?,
            dynamic_filter: None,
            next_chunk: AtomicUsize::new(0),
        })
    }

    #[inline]
    fn next_idx(&self) -> usize {
        self.next_chunk.fetch_add(1, Ordering::Relaxed)
    }

    #[inline]
    fn ensure_utf8(&self, slice: &[u8], cur: &mut DecodeCursor) {
        if !cur.loaded {
            cur.valid_utf8 = self.plan.validate_chunk_utf8(&slice[cur.pos..cur.end]);
            cur.loaded = true;
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn decode_batch<'a>(
        &self,
        input: ChunkInput<'a, '_>,
        budget: Option<&Arc<dyn BudgetAccount>>,
        cur: &mut DecodeCursor,
        state: &mut CsvWorkerState,
        out: &mut VectorBatch<'a>,
        err_base: usize,
    ) -> Result<bool, CsvError> {
        let res = self.plan.decode_next_batch(
            input,
            budget,
            self.dynamic_filter.as_ref(),
            &mut cur.pos,
            cur.end,
            cur.has_quotes,
            cur.valid_utf8,
            cur.morsel_seq,
            &mut cur.sub_batch,
            state,
            out,
        );
        if err_base == 0 {
            res
        } else {
            res.map_err(|e| e.add_offset(err_base))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn load_slice_spec_morsel<'a, 'b>(
        &self,
        spec: &SliceSpecState,
        src: &'b [u8],
        make_input: &impl Fn() -> ChunkInput<'a, 'b>,
        budget: Option<&Arc<dyn BudgetAccount>>,
        cur: &mut DecodeCursor,
        state: &mut CsvWorkerState,
        out: &mut VectorBatch<'a>,
        cancel: &dyn CancelToken,
    ) -> Result<Option<bool>, CsvError> {
        out.clear_for_reuse();
        let c = cur.chunk_idx;
        let (raw_start, raw_end) = spec.chunk_bounds(c, src.len());
        let p = &self.plan;
        let (delim, quote, tier) = (p.schema.delimiter, p.schema.quote, p.tier);

        let q_state = spec.load_chunk_state(src, c, quote, tier);
        let (k, fast_parity) = spec.propagate_known(c);
        let actual_in_quote = if k == c {
            fast_parity
        } else if q_state == CHUNK_PARITY_ZERO {
            let raw_slice = &src[raw_start..raw_end];
            let spec_start = memchr::memchr(b'\n', raw_slice).map(|r| raw_start + r + 1);
            let spec_safe_end = spec_start.and_then(|s| {
                (s < raw_end)
                    .then(|| memchr::memrchr(b'\n', &src[s..raw_end]).map(|r| s + r + 1))
                    .flatten()
            });
            if let (Some(s), Some(safe_end)) = (spec_start, spec_safe_end)
                && safe_end > s
            {
                let raw_utf8_ok = p.validate_chunk_utf8(&src[s..raw_end]);
                let mut spec_cur = DecodeCursor {
                    loaded: true,
                    valid_utf8: raw_utf8_ok,
                    ..DecodeCursor::new(c, s, safe_end, false)
                };
                let spec_res =
                    self.decode_batch(make_input(), budget, &mut spec_cur, state, out, 0);
                if !spec.resolve_entry_in_quote(src, c, quote, tier, cancel)? {
                    let got_batch = spec_res?;
                    let (chunk_end, tail_has_quotes, tail_utf8_ok) = if c + 1 < spec.num_chunks {
                        let (mut prev_in_q, mut saw_q) = (0u64, false);
                        let end = find_unquoted_nl_in_slice(
                            &src[raw_end..],
                            delim,
                            quote,
                            tier,
                            &mut prev_in_q,
                            &mut saw_q,
                        )
                        .map_or(src.len(), |rel| raw_end + rel);
                        let utf8_ok = p.validate_chunk_utf8(&src[raw_end..end]);
                        (end, saw_q, utf8_ok)
                    } else {
                        (src.len(), false, true)
                    };
                    *cur = DecodeCursor {
                        end: chunk_end,
                        has_quotes: tail_has_quotes,
                        valid_utf8: raw_utf8_ok && tail_utf8_ok,
                        ..spec_cur
                    };
                    return Ok(got_batch.then_some(true));
                }
                out.clear_for_reuse();
                true
            } else {
                spec.resolve_entry_in_quote(src, c, quote, tier, cancel)?
            }
        } else {
            spec.resolve_entry_in_quote(src, c, quote, tier, cancel)?
        };

        let chunk_start = if c == 0 {
            raw_start
        } else {
            let (mut prev_in_q, mut saw_q) = (if actual_in_quote { !0u64 } else { 0u64 }, false);
            let Some(rel) = find_unquoted_nl_in_slice(
                &src[raw_start..raw_end],
                delim,
                quote,
                tier,
                &mut prev_in_q,
                &mut saw_q,
            ) else {
                cur.set_window(raw_end, raw_end, false, true);
                out.clear_for_reuse();
                return Ok(Some(false));
            };
            raw_start + rel
        };

        let (chunk_end, tail_has_quotes) = if c + 1 < spec.num_chunks {
            let exit_in_quote = actual_in_quote ^ (q_state == CHUNK_PARITY_ODD);
            let (mut prev_in_q, mut saw_q) = (if exit_in_quote { !0u64 } else { 0u64 }, false);
            let end = find_unquoted_nl_in_slice(
                &src[raw_end..],
                delim,
                quote,
                tier,
                &mut prev_in_q,
                &mut saw_q,
            )
            .map_or(src.len(), |rel| raw_end + rel);
            (end, saw_q)
        } else {
            (src.len(), false)
        };

        let has_quotes = (q_state != CHUNK_PARITY_ZERO) || tail_has_quotes;
        cur.set_window(
            chunk_start,
            chunk_end,
            has_quotes,
            p.validate_chunk_utf8(&src[chunk_start..chunk_end]),
        );
        if chunk_start >= chunk_end {
            out.clear_for_reuse();
            return Ok(Some(false));
        }
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn next_slice_batch<'a, 'b>(
        &self,
        plan: &SlicePlan,
        src: &'b [u8],
        make_input: impl Fn() -> ChunkInput<'a, 'b>,
        budget: Option<&Arc<dyn BudgetAccount>>,
        cur: &mut DecodeCursor,
        state: &mut CsvWorkerState,
        out: &mut VectorBatch<'a>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, CsvError> {
        match plan {
            SlicePlan::Empty => {
                out.clear_for_reuse();
                Ok(false)
            }
            SlicePlan::Single(_) => {
                self.ensure_utf8(src, cur);
                self.decode_batch(make_input(), budget, cur, state, out, 0)
            }
            SlicePlan::Speculative(spec) => {
                if !cur.loaded
                    && let Some(early) = self.load_slice_spec_morsel(
                        spec,
                        src,
                        &make_input,
                        budget,
                        cur,
                        state,
                        out,
                        cancel,
                    )?
                {
                    return Ok(early);
                }
                self.decode_batch(make_input(), budget, cur, state, out, 0)
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DecodeCursor {
    chunk_idx: usize,
    pos: usize,
    end: usize,
    has_quotes: bool,
    loaded: bool,
    valid_utf8: bool,
    morsel_seq: u64,
    sub_batch: u32,
}

impl DecodeCursor {
    const fn new(chunk_idx: usize, pos: usize, end: usize, has_quotes: bool) -> Self {
        Self {
            chunk_idx,
            pos,
            end,
            has_quotes,
            loaded: false,
            valid_utf8: false,
            morsel_seq: (chunk_idx as u64) << 32,
            sub_batch: 0,
        }
    }

    #[inline]
    fn set_window(&mut self, pos: usize, end: usize, has_quotes: bool, valid_utf8: bool) {
        (
            self.pos,
            self.end,
            self.has_quotes,
            self.valid_utf8,
            self.loaded,
        ) = (pos, end, has_quotes, valid_utf8, true);
    }
}

macro_rules! csv_source_common_methods {
    ($batch_ty:ty) => {
        /// Attaches a runtime [`DynamicFilterSlot`] polled on each decoded batch without relocking
        /// when the published generation is unchanged.
        #[inline]
        #[must_use]
        pub fn with_dynamic_filter(mut self, slot: Arc<DynamicFilterSlot>) -> Self {
            self.core.dynamic_filter = Some(slot);
            self
        }

        /// Attaches a [`CsvRawPrefilter`] evaluated on scanned raw field slices before full decoding.
        pub fn with_raw_prefilter(
            mut self,
            prefilter: Arc<dyn CsvRawPrefilter>,
        ) -> Result<Self, CsvError> {
            self.core.plan.push_raw_prefilter(prefilter)?;
            Ok(self)
        }

        /// Attaches multiple [`CsvRawPrefilter`]s evaluated in order on scanned raw field slices.
        pub fn with_raw_prefilters(
            mut self,
            prefilters: Vec<Arc<dyn CsvRawPrefilter>>,
        ) -> Result<Self, CsvError> {
            for pf in prefilters {
                self.core.plan.push_raw_prefilter(pf)?;
            }
            Ok(self)
        }

        /// Returns the resolved [`CsvSchema`].
        #[inline]
        #[must_use]
        pub fn schema(&self) -> &CsvSchema {
            &self.core.plan.schema
        }

        /// Returns the logical types of the projected output columns.
        #[inline]
        #[must_use]
        pub fn projected_types(&self) -> &[LogicalType] {
            &self.core.plan.proj_types
        }

        /// Allocates a reusable batch sized for `BATCH_SIZE` rows of this source's projected schema.
        #[must_use]
        pub fn new_batch(&self) -> $batch_ty {
            self.core.plan.new_batch()
        }
    };
}

/// One parallel work unit (chunk) claimed lock-free from a [`CsvSource`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CsvMorsel(DecodeCursor);

impl CsvMorsel {
    /// Returns the zero-based chunk index in input order.
    #[inline]
    #[must_use]
    pub const fn chunk_idx(&self) -> usize {
        self.0.chunk_idx
    }

    /// Returns `true` if any quote byte may appear inside this chunk.
    #[inline]
    #[must_use]
    pub const fn has_quotes(&self) -> bool {
        self.0.has_quotes
    }
}

/// Parallel morsel-driven CSV/TSV scan source (`Send + Sync`) borrowing an in-memory slice.
pub struct CsvSource<'src> {
    src: &'src [u8],
    core: CsvMorselCore,
    slice_plan: SlicePlan,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CsvSource<'static>>();
};

impl<'src> CsvSource<'src> {
    /// Constructs a parallel morsel CSV source over `src`.
    pub fn new(
        src: &'src [u8],
        schema: CsvSchema,
        opts: CsvOptions,
        projection: Option<&[usize]>,
        predicates: Vec<ScanPredicate>,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
    ) -> Result<Self, CsvError> {
        let core = CsvMorselCore::new(schema, opts, projection, predicates, cancel)?;
        let p = &core.plan;
        let slice_plan = plan_slice_chunks(
            src,
            p.schema.data_start.min(src.len()),
            &p.opts,
            p.schema.quote,
            exec,
        );
        Ok(Self {
            src,
            core,
            slice_plan,
        })
    }

    csv_source_common_methods!(VectorBatch<'src>);

    /// Returns the total number of parallel chunks (morsels) planned for this source.
    #[inline]
    #[must_use]
    pub fn num_morsels(&self) -> usize {
        self.slice_plan.num_morsels()
    }

    /// Allocates a reusable per-worker scratchpad sized for `BATCH_SIZE * num_needed` field spans.
    #[must_use]
    pub fn new_worker_state(&self) -> CsvWorkerState {
        self.core.plan.new_worker_state()
    }

    /// Lock-free claims the next [`CsvMorsel`], returning `None` once all chunks are claimed.
    #[inline]
    pub fn claim_morsel(&self) -> Option<CsvMorsel> {
        let idx = self.core.next_idx();
        match &self.slice_plan {
            SlicePlan::Empty => None,
            SlicePlan::Single(r) if idx == 0 => Some(CsvMorsel(DecodeCursor::new(
                0,
                r.start,
                r.end,
                r.has_quotes,
            ))),
            SlicePlan::Speculative(spec) if idx < spec.num_chunks => {
                let (s, e) = spec.chunk_bounds(idx, self.src.len());
                Some(CsvMorsel(DecodeCursor::new(idx, s, e, false)))
            }
            _ => None,
        }
    }

    /// Fills `out` with up to `BATCH_SIZE` (2,048) dense rows from `morsel`.
    pub fn next_batch(
        &self,
        morsel: &mut CsvMorsel,
        state: &mut CsvWorkerState,
        out: &mut VectorBatch<'src>,
    ) -> Result<bool, CsvError> {
        self.core.next_slice_batch(
            &self.slice_plan,
            self.src,
            || ChunkInput::Borrowed(self.src),
            None,
            &mut morsel.0,
            state,
            out,
            &NeverCancel,
        )
    }
}

/// One parallel work unit claimed lock-free from a [`CsvReadAtSource`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CsvReadAtMorsel {
    cur: DecodeCursor,
    file_start: usize,
    file_end: usize,
    chunk_file_base: usize,
}

impl CsvReadAtMorsel {
    const fn new(
        chunk_idx: usize,
        file_start: usize,
        file_end: usize,
        chunk_file_base: usize,
        local_cursor: usize,
        local_end: usize,
        has_quotes: bool,
    ) -> Self {
        Self {
            cur: DecodeCursor::new(chunk_idx, local_cursor, local_end, has_quotes),
            file_start,
            file_end,
            chunk_file_base,
        }
    }

    const fn unloaded(chunk_idx: usize, start: usize, end: usize) -> Self {
        Self::new(chunk_idx, start, end, start, 0, 0, false)
    }

    /// Returns the zero-based chunk index in input order.
    #[inline]
    #[must_use]
    pub const fn chunk_idx(&self) -> usize {
        self.cur.chunk_idx
    }
}

/// Reusable per-worker scratchpad for [`CsvReadAtSource::next_batch`].
pub struct CsvReadAtWorkerState {
    inner: CsvWorkerState,
    chunk: WorkerChunkSlab,
    slab_budget: Option<Arc<dyn BudgetAccount>>,
    active_worker_slabs: Option<Arc<AtomicUsize>>,
    holds_active_slab: bool,
}

impl CsvReadAtWorkerState {
    #[inline]
    fn release_active_slot(&mut self) {
        if self.holds_active_slab {
            self.holds_active_slab = false;
            if let Some(counter) = &self.active_worker_slabs {
                counter.fetch_sub(1, Ordering::AcqRel);
            }
        }
    }

    fn empty_owned(budget: &Option<Arc<dyn BudgetAccount>>) -> WorkerChunkSlab {
        WorkerChunkSlab::Owned {
            buf: Vec::new(),
            slab_reserved: 0,
            tail_budget: StreamBudgetGuard::new(budget.clone()),
        }
    }

    #[inline]
    fn ensure_owned_parts(&mut self) -> (&mut Vec<u8>, &mut usize, &mut StreamBudgetGuard) {
        if !matches!(self.chunk, WorkerChunkSlab::Owned { .. }) {
            self.chunk = Self::empty_owned(&self.slab_budget);
        }
        match &mut self.chunk {
            WorkerChunkSlab::Owned {
                buf,
                slab_reserved,
                tail_budget,
            } => (buf, slab_reserved, tail_budget),
            WorkerChunkSlab::Shared(_) => unreachable!(),
        }
    }
}

impl core::fmt::Debug for CsvReadAtWorkerState {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("CsvReadAtWorkerState")
            .field("inner", &self.inner)
            .field("chunk_len", &self.chunk.as_slice().len())
            .field("chunk_shared", &self.chunk.is_shared())
            .field("has_slab_budget", &self.slab_budget.is_some())
            .finish()
    }
}

impl Drop for CsvReadAtWorkerState {
    fn drop(&mut self) {
        self.release_active_slot();
        if let WorkerChunkSlab::Owned { slab_reserved, .. } = &mut self.chunk {
            let res = core::mem::take(slab_reserved);
            if res > 0
                && let Some(acct) = &self.slab_budget
            {
                acct.release(res);
            }
        }
    }
}

struct PrefetchedChunk {
    chunk_idx: usize,
    slab: Vec<u8>,
    reserved: usize,
    q_cnt: u64,
}

struct SpeculativeChunksState {
    data_start: usize,
    file_len: usize,
    num_chunks: usize,
    workers: usize,
    strip_cap: usize,
    slab_pool: SlabPool,
    active_worker_slabs: Arc<AtomicUsize>,
    chunk_states: Vec<AtomicU8>,
    resolved_entry: Vec<AtomicU8>,
    prefetched: SyncLock<Vec<PrefetchedChunk>>,
}

impl SpeculativeChunksState {
    #[inline]
    fn chunk_bounds(&self, c: usize, eff_chunk: usize) -> (usize, usize, usize) {
        let start = self.data_start.saturating_add(c.saturating_mul(eff_chunk));
        let end = start.saturating_add(eff_chunk).min(self.file_len);
        (start, end, end - start)
    }

    #[inline]
    fn has_prefetch_room(&self) -> bool {
        let active = self.active_worker_slabs.load(Ordering::Acquire);
        let max_slabs = self.slab_pool.max_slabs();
        self.prefetched
            .with(|list| list.len().saturating_add(active) < max_slabs)
    }

    #[inline]
    fn take_prefetched(&self, chunk_idx: usize) -> Option<PrefetchedChunk> {
        self.prefetched.with(|list| {
            list.iter()
                .position(|item| item.chunk_idx == chunk_idx)
                .map(|pos| list.swap_remove(pos))
        })
    }

    fn release_worker_slab(&self, state: &mut CsvReadAtWorkerState) {
        match &mut state.chunk {
            WorkerChunkSlab::Shared(_) => {
                state.chunk = CsvReadAtWorkerState::empty_owned(&state.slab_budget);
            }
            WorkerChunkSlab::Owned {
                buf,
                slab_reserved,
                tail_budget,
            } => {
                tail_budget.release_all();
                if buf.capacity() > 0 || *slab_reserved > 0 {
                    self.slab_pool
                        .release_raw(core::mem::take(buf), core::mem::take(slab_reserved));
                    state.release_active_slot();
                }
            }
        }
    }

    fn install_worker_slab(
        &self,
        state: &mut CsvReadAtWorkerState,
        slab: Vec<u8>,
        reserved: usize,
    ) {
        self.release_worker_slab(state);
        state.chunk = WorkerChunkSlab::Owned {
            buf: slab,
            slab_reserved: reserved,
            tail_budget: StreamBudgetGuard::new(state.slab_budget.clone()),
        };
        if !state.holds_active_slab {
            state.holds_active_slab = true;
            self.active_worker_slabs.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Finds the nearest earlier resolved chunk and propagates already-published parities.
    /// Returns `(next_unresolved_idx, parity_at_next)` (if `next == c`, entry parity is resolved).
    fn propagate_known(&self, c: usize) -> (usize, bool) {
        let known = self.resolved_entry[c].load(Ordering::Acquire);
        if known != ENTRY_UNKNOWN {
            return (c, known == ENTRY_INSIDE);
        }
        let mut base = c;
        while base > 0 && self.resolved_entry[base].load(Ordering::Acquire) == ENTRY_UNKNOWN {
            base -= 1;
        }
        let mut parity = self.resolved_entry[base].load(Ordering::Acquire) == ENTRY_INSIDE;
        let mut k = base;
        while k < c {
            let st = self.chunk_states[k].load(Ordering::Acquire);
            if st < CHUNK_PARITY_EVEN {
                break;
            }
            parity ^= st == CHUNK_PARITY_ODD_RA;
            self.resolved_entry[k + 1].store(entry_to_state(parity), Ordering::Release);
            k += 1;
        }
        (k, parity)
    }
}

impl Drop for SpeculativeChunksState {
    fn drop(&mut self) {
        for item in self.prefetched.with(core::mem::take) {
            self.slab_pool.release_raw(item.slab, item.reserved);
        }
    }
}

enum ReadAtMode {
    Slice(SlicePlan),
    SmallOwned {
        buf: Arc<TrackedBuf>,
        data_start: usize,
        has_quotes: bool,
    },
    StreamingSingle {
        start: usize,
        end: usize,
    },
    Speculative(SpeculativeChunksState),
}

/// Bounded-RAM single-pass speculative parallel CSV/TSV scan source backed by [`ReadAt`].
pub struct CsvReadAtSource {
    reader: Arc<dyn ReadAt>,
    core: CsvMorselCore,
    budget: Option<Arc<dyn BudgetAccount>>,
    eff_chunk: usize,
    mode: ReadAtMode,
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
            .field("schema", &self.core.plan.schema)
            .field("eff_chunk", &self.eff_chunk)
            .field("num_morsels", &self.num_morsels())
            .field("has_budget", &self.budget.is_some())
            .finish()
    }
}

impl CsvReadAtSource {
    /// Constructs a bounded-RAM single-pass speculative CSV source over `reader`.
    pub fn new(
        reader: Arc<dyn ReadAt>,
        schema: CsvSchema,
        opts: CsvOptions,
        projection: Option<&[usize]>,
        predicates: Vec<ScanPredicate>,
        exec: &dyn Executor,
        cancel: &dyn CancelToken,
    ) -> Result<Self, CsvError> {
        let core = CsvMorselCore::new(schema, opts, projection, predicates, cancel)?;
        let p = &core.plan;
        let file_len =
            usize::try_from(reader.len()).map_err(|_| CsvError::Io(IoError::InvalidInput))?;
        let data_start = p.schema.data_start.min(file_len);
        let data_len = file_len - data_start;
        let req_chunk = p.opts.chunk_size.max(64);
        let (quote, tier) = (p.schema.quote, p.tier);

        let mut eff_chunk = req_chunk;
        let mode = if data_len == 0 {
            ReadAtMode::Slice(SlicePlan::Empty)
        } else if let Some(slice) = reader.as_slice() {
            ReadAtMode::Slice(plan_slice_chunks(slice, data_start, &p.opts, quote, exec))
        } else if (req_chunk >= PAR_CSV_MIN_BYTES && data_len < PAR_CSV_MIN_BYTES)
            || (req_chunk < PAR_CSV_MIN_BYTES && data_len <= req_chunk)
        {
            let mut buf = vec![0u8; data_len];
            reader.read_exact_at(data_start as u64, &mut buf)?;
            let has_quotes = scan_csv_quote_parity_clamped(&buf, quote, tier) > 0;
            ReadAtMode::SmallOwned {
                buf: Arc::new(TrackedBuf::new(buf)),
                data_start,
                has_quotes,
            }
        } else if req_chunk >= PAR_CSV_MIN_BYTES && exec.parallelism() <= 1 {
            ReadAtMode::StreamingSingle {
                start: data_start,
                end: file_len,
            }
        } else {
            if req_chunk == DEFAULT_CHUNK_SIZE && data_len <= req_chunk {
                eff_chunk = data_len
                    .div_ceil(exec.parallelism().max(1))
                    .max(64 * 1024)
                    .next_multiple_of(64);
            }
            let num_chunks = data_len.div_ceil(eff_chunk);
            let workers = exec.parallelism();
            ReadAtMode::Speculative(SpeculativeChunksState {
                data_start,
                file_len,
                num_chunks,
                workers,
                strip_cap: (eff_chunk / 4).clamp(64, LOOKAHEAD_STRIP_BYTES),
                slab_pool: SlabPool::new(workers, eff_chunk, None),
                active_worker_slabs: Arc::new(AtomicUsize::new(0)),
                chunk_states: (0..num_chunks)
                    .map(|_| AtomicU8::new(CHUNK_UNREAD))
                    .collect(),
                resolved_entry: (0..num_chunks)
                    .map(|i| AtomicU8::new(if i == 0 { ENTRY_OUTSIDE } else { ENTRY_UNKNOWN }))
                    .collect(),
                prefetched: SyncLock::new(Vec::new()),
            })
        };

        Ok(Self {
            reader,
            core,
            budget: None,
            eff_chunk,
            mode,
        })
    }

    /// Attaches a [`BudgetAccount`] for pooled chunk slabs, tail extensions, and string buffers.
    #[inline]
    #[must_use]
    pub fn with_budget(mut self, budget: Arc<dyn BudgetAccount>) -> Self {
        if let ReadAtMode::Speculative(spec) = &mut self.mode {
            spec.slab_pool = SlabPool::new(spec.workers, self.eff_chunk, Some(Arc::clone(&budget)));
        }
        self.budget = Some(budget);
        self
    }

    csv_source_common_methods!(OwnedBatch);

    /// Returns the total number of parallel chunks (morsels) planned for this source.
    #[inline]
    #[must_use]
    pub fn num_morsels(&self) -> usize {
        match &self.mode {
            ReadAtMode::Slice(plan) => plan.num_morsels(),
            ReadAtMode::Speculative(s) => s.num_chunks,
            ReadAtMode::SmallOwned { .. } | ReadAtMode::StreamingSingle { .. } => 1,
        }
    }

    /// Allocates a reusable per-worker scratchpad (including the reusable chunk slab buffer).
    #[must_use]
    pub fn new_worker_state(&self) -> CsvReadAtWorkerState {
        let active_worker_slabs = match &self.mode {
            ReadAtMode::Speculative(spec) => Some(Arc::clone(&spec.active_worker_slabs)),
            _ => None,
        };
        CsvReadAtWorkerState {
            inner: self.core.plan.new_worker_state(),
            chunk: CsvReadAtWorkerState::empty_owned(&self.budget),
            slab_budget: self.budget.clone(),
            active_worker_slabs,
            holds_active_slab: false,
        }
    }

    /// Lock-free claims the next [`CsvReadAtMorsel`], returning `None` once all chunks are claimed.
    #[inline]
    pub fn claim_morsel(&self) -> Option<CsvReadAtMorsel> {
        let idx = self.core.next_idx();
        match &self.mode {
            ReadAtMode::Slice(plan) => match plan {
                SlicePlan::Empty => None,
                SlicePlan::Single(r) if idx == 0 => Some(CsvReadAtMorsel::new(
                    0,
                    r.start,
                    r.end,
                    0,
                    r.start,
                    r.end,
                    r.has_quotes,
                )),
                SlicePlan::Speculative(spec) if idx < spec.num_chunks => {
                    let slice_len = self.reader.as_slice().map_or(0, <[u8]>::len);
                    let (s, e) = spec.chunk_bounds(idx, slice_len);
                    Some(CsvReadAtMorsel::new(idx, s, e, 0, s, e, false))
                }
                _ => None,
            },
            ReadAtMode::SmallOwned {
                buf,
                data_start,
                has_quotes,
            } if idx == 0 => Some(CsvReadAtMorsel::new(
                0,
                *data_start,
                data_start + buf.len(),
                *data_start,
                0,
                buf.len(),
                *has_quotes,
            )),
            ReadAtMode::StreamingSingle { start, end } if idx == 0 => {
                Some(CsvReadAtMorsel::unloaded(0, *start, *end))
            }
            ReadAtMode::Speculative(spec) if idx < spec.num_chunks => {
                let (s, e, _) = spec.chunk_bounds(idx, self.eff_chunk);
                Some(CsvReadAtMorsel::unloaded(idx, s, e))
            }
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn extend_tail(
        &self,
        file_end: usize,
        read_from: usize,
        exit_in_quote: bool,
        strip_cap: usize,
        lookahead: usize,
        tail_budget: &mut StreamBudgetGuard,
        chunk_buf: &mut Vec<u8>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, CsvError> {
        let p = &self.core.plan;
        extend_window_to_unquoted_nl_read_at(
            self.reader.as_ref(),
            file_end,
            read_from,
            p.schema.delimiter,
            p.schema.quote,
            exit_in_quote,
            p.tier,
            strip_cap,
            lookahead,
            tail_budget,
            chunk_buf,
            cancel,
        )
    }

    fn ensure_worker_slab(
        &self,
        spec: &SpeculativeChunksState,
        state: &mut CsvReadAtWorkerState,
        raw_len: usize,
    ) -> Result<(), CsvError> {
        let cap_limit = self.eff_chunk.saturating_mul(2);
        let need_new = match &mut state.chunk {
            WorkerChunkSlab::Shared(_) => true,
            WorkerChunkSlab::Owned {
                buf, tail_budget, ..
            } => {
                tail_budget.release_all();
                buf.capacity() < raw_len || buf.capacity() > cap_limit
            }
        };
        if need_new {
            spec.release_worker_slab(state);
            let (slab, reserved) = spec.slab_pool.acquire_raw()?;
            spec.install_worker_slab(state, slab, reserved);
        }
        Ok(())
    }

    fn load_raw_chunk(
        &self,
        spec: &SpeculativeChunksState,
        c: usize,
        state: &mut CsvReadAtWorkerState,
        cancel: &dyn CancelToken,
    ) -> Result<u64, CsvError> {
        if cancel.is_cancelled() {
            return Err(CsvError::Cancelled);
        }
        if let Some(item) = spec.take_prefetched(c) {
            spec.install_worker_slab(state, item.slab, item.reserved);
            return Ok(item.q_cnt);
        }
        let (raw_start, _, raw_len) = spec.chunk_bounds(c, self.eff_chunk);
        self.ensure_worker_slab(spec, state, raw_len)?;
        let (buf, _, _) = state.ensure_owned_parts();
        buf.resize(raw_len, 0);
        self.reader.read_exact_at(raw_start as u64, buf)?;
        let q_cnt =
            scan_csv_quote_parity_clamped(buf, self.core.plan.schema.quote, self.core.plan.tier);
        spec.chunk_states[c].store(parity_to_state(q_cnt), Ordering::Release);
        if let Some(dup) = spec.take_prefetched(c) {
            spec.slab_pool.release_raw(dup.slab, dup.reserved);
        }
        Ok(q_cnt)
    }

    fn scan_chunk_parity_stack(
        &self,
        raw_start: usize,
        raw_len: usize,
        cancel: &dyn CancelToken,
    ) -> Result<u64, CsvError> {
        let mut strip = [0u8; LOOKAHEAD_STRIP_BYTES];
        let (mut off, mut q_cnt) = (0usize, 0u64);
        while off < raw_len {
            if cancel.is_cancelled() {
                return Err(CsvError::Cancelled);
            }
            let n = (raw_len - off).min(LOOKAHEAD_STRIP_BYTES);
            self.reader
                .read_exact_at((raw_start + off) as u64, &mut strip[..n])?;
            q_cnt = q_cnt.wrapping_add(scan_csv_quote_parity_clamped(
                &strip[..n],
                self.core.plan.schema.quote,
                self.core.plan.tier,
            ));
            off += n;
        }
        Ok(q_cnt)
    }

    fn resolve_entry_in_quote(
        &self,
        spec: &SpeculativeChunksState,
        c: usize,
        cancel: &dyn CancelToken,
    ) -> Result<bool, CsvError> {
        let (mut k, mut parity) = spec.propagate_known(c);
        while k < c {
            if cancel.is_cancelled() {
                return Err(CsvError::Cancelled);
            }
            let st = spec.chunk_states[k].load(Ordering::Acquire);
            let p_st = if st >= CHUNK_PARITY_EVEN {
                st
            } else {
                let (raw_start, _, raw_len) = spec.chunk_bounds(k, self.eff_chunk);
                if spec.has_prefetch_room()
                    && let Ok((mut slab, reserved)) = spec.slab_pool.acquire_raw()
                {
                    slab.resize(raw_len, 0);
                    if let Err(e) = self.reader.read_exact_at(raw_start as u64, &mut slab) {
                        spec.slab_pool.release_raw(slab, reserved);
                        return Err(e.into());
                    }
                    let q_cnt = scan_csv_quote_parity_clamped(
                        &slab,
                        self.core.plan.schema.quote,
                        self.core.plan.tier,
                    );
                    let p_st = parity_to_state(q_cnt);
                    let mut uncached = Some((slab, reserved));
                    if spec.chunk_states[k].swap(p_st, Ordering::AcqRel) == CHUNK_UNREAD {
                        let max_slabs = spec.slab_pool.max_slabs();
                        let active = spec.active_worker_slabs.load(Ordering::Acquire);
                        spec.prefetched.with(|list| {
                            if list.len().saturating_add(active) < max_slabs
                                && !list.iter().any(|item| item.chunk_idx == k)
                                && let Some((s, r)) = uncached.take()
                            {
                                list.push(PrefetchedChunk {
                                    chunk_idx: k,
                                    slab: s,
                                    reserved: r,
                                    q_cnt,
                                });
                            }
                        });
                    }
                    if let Some((s, r)) = uncached {
                        spec.slab_pool.release_raw(s, r);
                    }
                    p_st
                } else {
                    let q_cnt = self.scan_chunk_parity_stack(raw_start, raw_len, cancel)?;
                    let p_st = parity_to_state(q_cnt);
                    spec.chunk_states[k].store(p_st, Ordering::Release);
                    p_st
                }
            };
            parity ^= p_st == CHUNK_PARITY_ODD_RA;
            spec.resolved_entry[k + 1].store(entry_to_state(parity), Ordering::Release);
            k += 1;
        }
        Ok(parity)
    }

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
        let (c, raw_start, raw_end) = (morsel.cur.chunk_idx, morsel.file_start, morsel.file_end);
        let p = &self.core.plan;
        let (chunk_buf, _, tail_budget) = state.ensure_owned_parts();

        let local_start = if c == 0 {
            0usize
        } else {
            let (mut prev_in_q, mut saw_q) = (if actual_in_quote { !0u64 } else { 0u64 }, false);
            let Some(rel) = find_unquoted_nl_in_slice(
                &chunk_buf[..raw_len],
                p.schema.delimiter,
                p.schema.quote,
                p.tier,
                &mut prev_in_q,
                &mut saw_q,
            ) else {
                (morsel.cur.pos, morsel.cur.end, morsel.cur.loaded) = (0, 0, true);
                return Ok(false);
            };
            rel
        };

        let mut has_quotes = q_cnt > 0;
        if c + 1 < spec.num_chunks {
            has_quotes |= self.extend_tail(
                spec.file_len,
                raw_end,
                actual_in_quote ^ ((q_cnt & 1) != 0),
                spec.strip_cap,
                LOOKAHEAD_STRIP_BYTES,
                tail_budget,
                chunk_buf,
                cancel,
            )?;
        }

        let local_end = chunk_buf.len();
        morsel.chunk_file_base = raw_start;
        morsel.cur.set_window(
            local_start,
            local_end,
            has_quotes,
            p.validate_chunk_utf8(&chunk_buf[local_start..local_end]),
        );
        Ok(local_start < local_end)
    }

    /// Loads an unloaded speculative morsel; returns `Ok(Some(true))` if speculative batch 0 was
    /// already produced into `out`, `Ok(Some(false))` if the chunk is empty, or `Ok(None)` to
    /// proceed to decoding.
    fn load_speculative_morsel(
        &self,
        spec: &SpeculativeChunksState,
        morsel: &mut CsvReadAtMorsel,
        state: &mut CsvReadAtWorkerState,
        out: &mut OwnedBatch,
        cancel: &dyn CancelToken,
    ) -> Result<Option<bool>, CsvError> {
        out.clear_for_reuse();
        let (c, raw_start, raw_end) = (morsel.cur.chunk_idx, morsel.file_start, morsel.file_end);
        let raw_len = raw_end - raw_start;
        let q_cnt = self.load_raw_chunk(spec, c, state, cancel)?;

        let (k, fast_parity) = spec.propagate_known(c);
        let actual_in_quote = if k == c {
            fast_parity
        } else if q_cnt == 0 {
            let raw_slice = &state.chunk.as_slice()[..raw_len];
            let spec_start = memchr::memchr(b'\n', raw_slice).map(|r| r + 1);
            let spec_safe_end = spec_start.and_then(|s| {
                (s < raw_len)
                    .then(|| memchr::memrchr(b'\n', &raw_slice[s..raw_len]).map(|r| s + r + 1))
                    .flatten()
            });
            if let (Some(s), Some(safe_end)) = (spec_start, spec_safe_end)
                && safe_end > s
            {
                let raw_utf8_ok = self.core.plan.validate_chunk_utf8(&raw_slice[s..raw_len]);
                let mut spec_cur = DecodeCursor {
                    loaded: true,
                    valid_utf8: raw_utf8_ok,
                    ..DecodeCursor::new(c, s, safe_end, false)
                };
                let spec_res = self.core.decode_batch(
                    ChunkInput::Plain(raw_slice),
                    self.budget.as_ref(),
                    &mut spec_cur,
                    &mut state.inner,
                    out,
                    raw_start,
                );
                if !self.resolve_entry_in_quote(spec, c, cancel)? {
                    let got_batch = spec_res?;
                    let (mut has_quotes, mut tail_utf8_ok) = (false, true);
                    let (chunk_buf, _, tail_budget) = state.ensure_owned_parts();
                    if c + 1 < spec.num_chunks {
                        let tail_start = chunk_buf.len();
                        has_quotes = self.extend_tail(
                            spec.file_len,
                            raw_end,
                            false,
                            spec.strip_cap,
                            LOOKAHEAD_STRIP_BYTES,
                            tail_budget,
                            chunk_buf,
                            cancel,
                        )?;
                        tail_utf8_ok = self.core.plan.validate_chunk_utf8(&chunk_buf[tail_start..]);
                    }
                    morsel.chunk_file_base = raw_start;
                    morsel.cur = DecodeCursor {
                        end: chunk_buf.len(),
                        has_quotes,
                        valid_utf8: raw_utf8_ok && tail_utf8_ok,
                        ..spec_cur
                    };
                    return Ok(got_batch.then_some(true));
                }
                out.clear_for_reuse();
                true
            } else {
                self.resolve_entry_in_quote(spec, c, cancel)?
            }
        } else {
            self.resolve_entry_in_quote(spec, c, cancel)?
        };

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
            return Ok(Some(false));
        }
        Ok(None)
    }

    #[inline]
    fn decode_promotable(
        &self,
        morsel: &mut CsvReadAtMorsel,
        state: &mut CsvReadAtWorkerState,
        out: &mut OwnedBatch,
        reserve_base_len: bool,
    ) -> Result<(bool, bool), CsvError> {
        let mut promoted = false;
        let got = self.core.decode_batch(
            ChunkInput::Promotable {
                slab: &mut state.chunk,
                reserve_base_len,
                promoted: &mut promoted,
            },
            self.budget.as_ref(),
            &mut morsel.cur,
            &mut state.inner,
            out,
            morsel.chunk_file_base,
        )?;
        Ok((got, promoted))
    }

    /// Fills `out` with up to `BATCH_SIZE` (2,048) dense owned rows from `morsel`.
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
            ReadAtMode::Slice(plan) => {
                let slice = self
                    .reader
                    .as_slice()
                    .expect("Slice mode requires ReadAt::as_slice()");
                self.core.next_slice_batch(
                    plan,
                    slice,
                    || ChunkInput::Plain(slice),
                    self.budget.as_ref(),
                    &mut morsel.cur,
                    &mut state.inner,
                    out,
                    cancel,
                )
            }
            ReadAtMode::SmallOwned {
                buf, data_start, ..
            } => {
                self.core.ensure_utf8(buf.as_slice(), &mut morsel.cur);
                let input = if self.budget.is_none() {
                    ChunkInput::Shared(buf)
                } else {
                    ChunkInput::Plain(buf.as_slice())
                };
                self.core.decode_batch(
                    input,
                    self.budget.as_ref(),
                    &mut morsel.cur,
                    &mut state.inner,
                    out,
                    *data_start,
                )
            }
            ReadAtMode::Speculative(spec) => {
                if !morsel.cur.loaded
                    && let Some(early) =
                        self.load_speculative_morsel(spec, morsel, state, out, cancel)?
                {
                    return Ok(early);
                }
                let (got, promoted) = self.decode_promotable(morsel, state, out, false)?;
                if promoted {
                    state.release_active_slot();
                }
                Ok(got)
            }
            ReadAtMode::StreamingSingle { .. } => loop {
                if cancel.is_cancelled() {
                    return Err(CsvError::Cancelled);
                }
                if morsel.cur.loaded
                    && morsel.cur.pos < morsel.cur.end
                    && self.decode_promotable(morsel, state, out, true)?.0
                {
                    return Ok(true);
                }
                if morsel.file_start >= morsel.file_end {
                    if let WorkerChunkSlab::Owned { tail_budget, .. } = &mut state.chunk {
                        tail_budget.release_all();
                    }
                    out.clear_for_reuse();
                    return Ok(false);
                }
                out.clear_for_reuse();
                let (chunk_buf, _, tail_budget) = state.ensure_owned_parts();
                tail_budget.release_all();
                let win_start = morsel.file_start;
                let base_len = (morsel.file_end - win_start).min(self.eff_chunk);
                if chunk_buf.capacity() > self.eff_chunk.saturating_mul(4)
                    && base_len <= self.eff_chunk
                {
                    *chunk_buf = Vec::new();
                }
                chunk_buf.resize(base_len, 0);
                self.reader.read_exact_at(win_start as u64, chunk_buf)?;
                let q_cnt = scan_csv_quote_parity_clamped(
                    chunk_buf,
                    self.core.plan.schema.quote,
                    self.core.plan.tier,
                );
                let mut has_quotes = q_cnt > 0;
                let ends_clean_nl = (q_cnt & 1) == 0 && chunk_buf.last().copied() == Some(b'\n');
                if win_start + base_len < morsel.file_end && !ends_clean_nl {
                    has_quotes |= self.extend_tail(
                        morsel.file_end,
                        win_start + base_len,
                        (q_cnt & 1) != 0,
                        LOOKAHEAD_STRIP_BYTES,
                        0,
                        tail_budget,
                        chunk_buf,
                        cancel,
                    )?;
                }
                let win_len = chunk_buf.len();
                (morsel.chunk_file_base, morsel.file_start) = (win_start, win_start + win_len);
                morsel.cur.set_window(
                    0,
                    win_len,
                    has_quotes,
                    self.core.plan.validate_chunk_utf8(&chunk_buf[..win_len]),
                );
            },
        }
    }
}

/// Sniffs `src` and reads all matching rows into deterministically ordered [`VectorBatch`]es.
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

macro_rules! run_csv_source {
    ($source:expr, $exec:expr, $cancel:expr, |$m:ident, $s:ident, $b:ident| $next:expr) => {
        <dyn DynMorselSource<'static>>::drain_parallel(
            $source.projected_types(),
            $source.num_morsels(),
            $exec,
            $cancel,
            || CsvError::Cancelled,
            || $source.new_worker_state(),
            || $source.claim_morsel().map(|m| (m.chunk_idx(), m)),
            |$m, $s, $b| $next,
        )
    };
}

/// Reads all matching rows of `src` using an explicit [`CsvSchema`] in parallel on `exec`.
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
    run_csv_source!(source, exec, cancel, |m, s, b| source.next_batch(m, s, b))
}

/// Sniffs `reader` and reads all matching rows into deterministically ordered [`OwnedBatch`]es
/// with bounded `O(threads * chunk_size)` scan RAM and ~1× single-pass file I/O.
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
    let batches = run_csv_source!(source, exec, cancel, |m, s, b| {
        source.next_batch(m, s, b, cancel)
    })?;
    Ok((schema, batches))
}
