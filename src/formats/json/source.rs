//! Lock-free parallel NDJSON / RFC 7464 morsel sources ([`NdjsonSource`], [`NdjsonReadAtSource`]).

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

use crate::formats::json::common::{CANCEL_CHECK_INTERVAL, ParseOptions};
use crate::formats::json::gaps::MemberGaps;
use crate::formats::json::ndjson::{
    DEFAULT_STREAM_CHUNK_SIZE, Framing, PrefilterMode, RFC7464_RS, StreamOptions,
    check_rfc7464_cut_number, is_all_ws, next_delimited_record, per_record_parse_options,
    prefilter_should_skip, snap_chunk_end, stream_start_offset,
};
use crate::formats::json::parser::{parse_with_gaps, parse_with_tier};
use crate::host::{CancelToken, NeverCancel, ReadAt, SyncLock};
use crate::io::SlabPool;
use crate::kern::{IsaTier, detect_tier, memchr_delim_with_tier};
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, BufferBacking, ColumnarProjectSink, ColumnarProjectState,
    LogicalType, MAX_BUFFER_CHUNK_BYTES, ProjectionPlan, TrackedBuf, VectorBatch,
};
use crate::model::{ParseError, ParseErrorKind, SourceError, SourceErrorKind};

/// Tail overhang read alongside each non-final `ReadAt` chunk so typical NDJSON lines terminate
/// inside the initial `pread` without a second syscall or buffer reallocation.
const READ_AT_TAIL_OVERHANG: usize = 4096;

/// Maximum buffered bytes for one snapped NDJSON / RFC 7464 stream chunk (`64 MiB`).
pub(crate) const MAX_STREAM_RECORD_BYTES: usize = 64 * 1024 * 1024;

/// Options governing [`NdjsonSource`] and [`NdjsonReadAtSource`].
#[derive(Debug, Clone, Copy)]
pub struct NdjsonScanOptions<'a> {
    /// Framing mode ([`Framing::Ndjson`] or [`Framing::Rfc7464`]).
    pub framing: Framing,
    /// Per-record RFC 8259 parsing options (`allow_bom` applies at offset 0 only).
    pub parse: ParseOptions,
    /// Target morsel byte size (`<= 1 GiB`, default `1 MiB`).
    pub chunk_size: usize,
    /// Byte-level prefiltering policy (defaults to [`PrefilterMode::Strict`]).
    pub prefilter: PrefilterMode<'a>,
}

impl Default for NdjsonScanOptions<'_> {
    #[inline]
    fn default() -> Self {
        Self {
            framing: Framing::Ndjson,
            parse: ParseOptions::default(),
            chunk_size: DEFAULT_STREAM_CHUNK_SIZE,
            prefilter: PrefilterMode::Strict,
        }
    }
}

struct NdjsonCommon {
    plan: ProjectionPlan,
    framing: Framing,
    record_opts: ParseOptions,
    tier: IsaTier,
}

struct BatchRun<'a> {
    file_off: u64,
    chunk_seq: u64,
    prefilter: PrefilterMode<'a>,
    budget: Option<&'a Arc<dyn BudgetAccount>>,
}

impl NdjsonCommon {
    fn new(plan: ProjectionPlan, opts: NdjsonScanOptions<'_>) -> Result<Self, SourceError> {
        if matches!(opts.framing, Framing::Concatenated) {
            return Err(SourceError::new(
                "json",
                SourceErrorKind::Unsupported,
                "parallel NDJSON source does not support Concatenated framing",
            ));
        }
        Ok(Self {
            plan,
            framing: opts.framing,
            record_opts: per_record_parse_options(StreamOptions {
                parse: opts.parse,
                ..Default::default()
            }),
            tier: detect_tier(),
        })
    }

    fn worker_state(&self) -> NdjsonWorkerState {
        NdjsonWorkerState {
            gaps: MemberGaps::new(),
            proj: ColumnarProjectState::new(&self.plan),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn project_batch<'src>(
        &self,
        chunk: &[u8],
        borrowed: Option<&'src [u8]>,
        chunk_buf: BufferBacking<'src>,
        pos: &mut usize,
        sub_batch: &mut u64,
        run: BatchRun<'_>,
        state: &mut NdjsonWorkerState,
        out: &mut VectorBatch<'src>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, ParseError> {
        out.clear_for_reuse();
        let schema = self.plan.schema();
        if out.columns.len() != schema.len()
            || out
                .columns
                .iter()
                .zip(schema)
                .any(|(c, t)| &c.logical_type != t)
        {
            *out = VectorBatch::new_with_schema(schema, BATCH_SIZE);
        }
        state.proj.reset_batch();
        let (is_rs, mut iters) = (self.framing == Framing::Rfc7464, 0u64);
        while *pos < chunk.len() && out.raw_len < BATCH_SIZE {
            if (iters & (CANCEL_CHECK_INTERVAL - 1)) == 0 && cancel.is_cancelled() {
                return Err(ParseError::from_u64(
                    run.file_off.saturating_add(*pos as u64),
                    ParseErrorKind::Cancelled,
                ));
            }
            iters += 1;
            let (rec_s, rec_e) = next_delimited_record(chunk, pos, is_rs, self.tier);
            let rec = &chunk[rec_s..rec_e];
            if is_all_ws(rec) || prefilter_should_skip(rec, run.prefilter, self.tier) {
                continue;
            }
            let abs_rec = run.file_off.saturating_add(rec_s as u64);
            if is_rs {
                check_rfc7464_cut_number(
                    rec,
                    abs_rec,
                    run.file_off.saturating_add(rec_e as u64),
                    self.tier,
                    self.record_opts,
                )?;
            }
            let (pslice, prec, bbase) = match borrowed {
                Some(bc) => (bc, &bc[rec_s..rec_e], Some(&bc[rec_s..rec_e])),
                None => (chunk, rec, None),
            };
            let mut sink = ColumnarProjectSink::new(
                &self.plan,
                out,
                &mut state.proj,
                prec,
                bbase,
                Some(&chunk_buf),
                u32::try_from(rec_s).unwrap_or(u32::MAX),
            );
            let res = if pslice.len() <= u32::MAX as usize {
                parse_with_gaps(
                    pslice,
                    rec_s,
                    rec_e,
                    &mut state.gaps,
                    &mut sink,
                    self.tier,
                    self.record_opts,
                )
            } else {
                parse_with_tier(prec, &mut sink, self.tier, self.record_opts)
            };
            res.map_err(|mut e| {
                e.offset = e.offset.saturating_add(abs_rec);
                e
            })?;
        }
        if out.raw_len == 0 {
            return Ok(false);
        }
        state
            .proj
            .finish_batch(out, run.budget)
            .map_err(|kind| ParseError::from_u64(run.file_off.saturating_add(*pos as u64), kind))?;
        out.batch_seq = (run.chunk_seq << 32) | *sub_batch;
        *sub_batch += 1;
        Ok(true)
    }
}

/// One claimed byte-range morsel in an [`NdjsonSource`].
#[derive(Debug, Clone, Copy)]
pub struct NdjsonMorsel {
    chunk_seq: u64,
    chunk_start: usize,
    chunk_end: usize,
    rel_pos: usize,
    sub_batch: u64,
}

/// Reusable worker-local scratch state shared by [`NdjsonSource`] and [`NdjsonReadAtSource`].
pub struct NdjsonWorkerState {
    gaps: MemberGaps,
    proj: ColumnarProjectState,
}

struct NdjsonCursor {
    next_offset: usize,
    next_seq: u64,
}

/// Parallel morsel source projecting an in-memory NDJSON / RFC 7464 byte slice into 2,048-row
/// [`VectorBatch`]es on demand via a guarded cursor.
pub struct NdjsonSource<'src> {
    src: &'src [u8],
    common: NdjsonCommon,
    prefilter: PrefilterMode<'src>,
    chunk_size: usize,
    start_offset: usize,
    cursor: SyncLock<NdjsonCursor>,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<NdjsonSource<'static>>();
    assert_send_sync::<NdjsonReadAtSource>();
};

macro_rules! impl_ndjson_accessors {
    ($ty:ident $(<$lt:lifetime>)?, $n_expr:expr) => {
        impl $(<$lt>)? $ty $(<$lt>)? {
            /// Returns the initial logical schema of batches produced by this source.
            #[inline] #[must_use]
            pub fn projected_types(&self) -> &[LogicalType] { self.common.plan.schema() }
            /// Returns the estimated total number of byte morsels.
            #[inline] #[must_use]
            pub fn num_morsels(&self) -> usize { ($n_expr)(self) }
            /// Allocates reusable worker-local scratch state.
            #[must_use]
            pub fn new_worker_state(&self) -> NdjsonWorkerState { self.common.worker_state() }
        }
    };
}

impl_ndjson_accessors!(NdjsonSource<'src>, |s: &Self| {
    s.src
        .len()
        .saturating_sub(s.start_offset)
        .div_ceil(s.chunk_size)
});
impl_ndjson_accessors!(NdjsonReadAtSource, |s: &Self| s.num_chunks);

impl<'src> NdjsonSource<'src> {
    /// Constructs a parallel NDJSON / RFC 7464 source. Rejects [`Framing::Concatenated`].
    pub fn new(
        src: &'src [u8],
        plan: ProjectionPlan,
        opts: NdjsonScanOptions<'src>,
    ) -> Result<Self, SourceError> {
        let common = NdjsonCommon::new(plan, opts)?;
        let so = StreamOptions {
            parse: opts.parse,
            chunk_size: opts.chunk_size,
            prefilter: opts.prefilter,
            ..Default::default()
        };
        let chunk_size = opts.chunk_size.clamp(1, MAX_BUFFER_CHUNK_BYTES);
        let start_offset =
            stream_start_offset(src, common.framing, so, &NeverCancel)?.unwrap_or(src.len());
        Ok(Self {
            src,
            common,
            prefilter: opts.prefilter,
            chunk_size,
            start_offset,
            cursor: SyncLock::new(NdjsonCursor {
                next_offset: start_offset,
                next_seq: 0,
            }),
        })
    }

    /// Claims the next `\n` / `0x1E`-snapped chunk morsel on demand.
    #[inline]
    pub fn claim_morsel(&self) -> Option<NdjsonMorsel> {
        self.cursor.with(|c| {
            if c.next_offset >= self.src.len() {
                return None;
            }
            let chunk_start = c.next_offset;
            let chunk_end =
                snap_chunk_end(self.src, chunk_start, self.chunk_size, self.common.framing);
            let chunk_seq = c.next_seq;
            (c.next_offset, c.next_seq) = (chunk_end, chunk_seq + 1);
            Some(NdjsonMorsel {
                chunk_seq,
                chunk_start,
                chunk_end,
                rel_pos: 0,
                sub_batch: 0,
            })
        })
    }

    /// Produces the next non-empty [`VectorBatch`] from `morsel`.
    pub fn next_batch(
        &self,
        morsel: &mut NdjsonMorsel,
        state: &mut NdjsonWorkerState,
        out: &mut VectorBatch<'src>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, ParseError> {
        let chunk = &self.src[morsel.chunk_start..morsel.chunk_end];
        if morsel.rel_pos >= chunk.len() {
            return Ok(false);
        }
        if morsel.rel_pos == 0 {
            state.gaps.reset();
        }
        let buf = BufferBacking::Borrowed(&chunk[..chunk.len().min(MAX_BUFFER_CHUNK_BYTES)]);
        let run = BatchRun {
            file_off: morsel.chunk_start as u64,
            chunk_seq: morsel.chunk_seq,
            prefilter: self.prefilter,
            budget: None,
        };
        self.common.project_batch(
            chunk,
            Some(chunk),
            buf,
            &mut morsel.rel_pos,
            &mut morsel.sub_batch,
            run,
            state,
            out,
            cancel,
        )
    }
}

/// One claimed file-chunk morsel in a bounded-RAM [`NdjsonReadAtSource`].
#[derive(Debug)]
pub struct NdjsonReadAtMorsel {
    chunk_seq: u64,
    raw_start: u64,
    raw_end: u64,
    file_off: u64,
    loaded: Option<Arc<TrackedBuf>>,
    pos: usize,
    sub_batch: u64,
    exhausted: bool,
}

struct SlabGuard<'a> {
    pool: &'a SlabPool,
    budget: Option<&'a Arc<dyn BudgetAccount>>,
    buf: Vec<u8>,
    slab_res: usize,
    extra_res: usize,
}

impl<'a> SlabGuard<'a> {
    fn acquire(
        pool: &'a SlabPool,
        budget: Option<&'a Arc<dyn BudgetAccount>>,
        use_pool: bool,
    ) -> Result<Self, SourceError> {
        let (buf, slab_res) = if use_pool {
            pool.acquire_raw().map_err(|_| {
                SourceError::new("json", SourceErrorKind::OutOfMemory, "NDJSON slab OOM")
            })?
        } else {
            (Vec::new(), 0)
        };
        Ok(Self {
            pool,
            budget,
            buf,
            slab_res,
            extra_res: 0,
        })
    }

    fn ensure(&mut self, target: usize) -> Result<(), SourceError> {
        let total = self.slab_res.saturating_add(self.extra_res);
        let Some(a) = self.budget.filter(|_| target > total) else {
            return Ok(());
        };
        let delta = target - total;
        if !a.try_reserve(delta) {
            return Err(SourceError::new(
                "json",
                SourceErrorKind::OutOfMemory,
                "NDJSON chunk OOM",
            ));
        }
        self.extra_res = self.extra_res.saturating_add(delta);
        Ok(())
    }

    fn commit(mut self) -> Arc<TrackedBuf> {
        let buf = core::mem::take(&mut self.buf);
        let len = buf.len();
        let total = core::mem::take(&mut self.slab_res)
            .saturating_add(core::mem::take(&mut self.extra_res));
        match self.budget {
            Some(a) => {
                if total > len {
                    a.release(total - len);
                }
                Arc::new(TrackedBuf::with_budget(buf, len, Arc::clone(a)))
            }
            None => Arc::new(TrackedBuf::new(buf)),
        }
    }
}

impl Drop for SlabGuard<'_> {
    fn drop(&mut self) {
        let extra = core::mem::take(&mut self.extra_res);
        if extra > 0
            && let Some(a) = self.budget
        {
            a.release(extra);
        }
        let (slab_res, buf) = (
            core::mem::take(&mut self.slab_res),
            core::mem::take(&mut self.buf),
        );
        if buf.capacity() > 0 || slab_res > 0 {
            self.pool.release_raw(buf, slab_res);
        }
    }
}

/// Bounded-RAM lock-free parallel NDJSON / RFC 7464 source streaming over any [`ReadAt`] backend.
pub struct NdjsonReadAtSource {
    reader: Arc<dyn ReadAt>,
    file_len: u64,
    common: NdjsonCommon,
    allow_bom: bool,
    prefilter_needles: Option<Vec<Box<[u8]>>>,
    chunk_bytes: u64,
    num_chunks: usize,
    next_chunk: AtomicUsize,
    slab_pool: SlabPool,
    budget: Option<Arc<dyn BudgetAccount>>,
}

impl NdjsonReadAtSource {
    /// Creates a bounded-RAM [`NdjsonReadAtSource`] over `reader`. Rejects [`Framing::Concatenated`].
    pub fn new(
        reader: Arc<dyn ReadAt>,
        plan: ProjectionPlan,
        opts: NdjsonScanOptions<'_>,
        budget: Option<Arc<dyn BudgetAccount>>,
    ) -> Result<Self, SourceError> {
        let common = NdjsonCommon::new(plan, opts)?;
        let file_len = reader.len();
        let chunk_bytes = if opts.chunk_size == DEFAULT_STREAM_CHUNK_SIZE && file_len > 128 * 1024 {
            // Keep default chunks + overhang strictly <= 128 KiB so multi-core scans stay
            // well-balanced and allocations stay below OS large-mmap/vm_allocate thresholds.
            (file_len / 180).clamp(64 * 1024, 124 * 1024 - 1)
        } else {
            opts.chunk_size.clamp(4096, MAX_BUFFER_CHUNK_BYTES) as u64
        };
        let prefilter_needles = match opts.prefilter {
            PrefilterMode::Strict => None,
            PrefilterMode::RelaxedSkip { needles } => {
                Some(needles.iter().map(|n| Box::<[u8]>::from(*n)).collect())
            }
        };
        let overhang = usize::from(chunk_bytes >= 64 * 1024) * READ_AT_TAIL_OVERHANG;
        let slab_pool = SlabPool::new(
            4,
            (chunk_bytes.min(file_len.max(64)) as usize)
                .saturating_add(overhang + 1)
                .max(64),
            budget.clone(),
        );
        let num_chunks = usize::try_from(file_len.div_ceil(chunk_bytes)).map_err(|_| {
            SourceError::new(
                "json",
                SourceErrorKind::OutOfMemory,
                "NDJSON chunk count exceeds addressable range",
            )
        })?;
        Ok(Self {
            reader,
            file_len,
            common,
            allow_bom: opts.parse.allow_bom,
            prefilter_needles,
            chunk_bytes,
            num_chunks,
            next_chunk: AtomicUsize::new(0),
            slab_pool,
            budget,
        })
    }

    /// Claims the next file-chunk morsel lock-free.
    #[inline]
    pub fn claim_morsel(&self) -> Option<NdjsonReadAtMorsel> {
        let idx = self.next_chunk.fetch_add(1, Ordering::Relaxed);
        if idx >= self.num_chunks {
            return None;
        }
        let raw_start = (idx as u64) * self.chunk_bytes;
        Some(NdjsonReadAtMorsel {
            chunk_seq: idx as u64,
            raw_start,
            raw_end: raw_start
                .saturating_add(self.chunk_bytes)
                .min(self.file_len),
            file_off: 0,
            loaded: None,
            pos: 0,
            sub_batch: 0,
            exhausted: false,
        })
    }

    fn load_snapped_chunk(
        &self,
        m: &NdjsonReadAtMorsel,
    ) -> Result<Option<(Arc<TrackedBuf>, u64, usize)>, SourceError> {
        if m.raw_start >= self.file_len {
            return Ok(None);
        }
        let is_rs = self.common.framing == Framing::Rfc7464;
        let (delim, skip) = (if is_rs { RFC7464_RS } else { b'\n' }, usize::from(!is_rs));
        let so = StreamOptions {
            parse: ParseOptions {
                allow_bom: self.allow_bom,
                ..self.common.record_opts
            },
            ..Default::default()
        };
        let tier = self.common.tier;
        let read_base = m.raw_start.saturating_sub(skip as u64);
        let (lead, want, max_avail) = (
            (m.raw_start - read_base) as usize,
            usize::try_from(m.raw_end.saturating_sub(m.raw_start)).unwrap_or(usize::MAX),
            usize::try_from(self.file_len.saturating_sub(read_base)).unwrap_or(usize::MAX),
        );
        let mut step = 8192usize;
        let mut grow = |g: &mut SlabGuard<'_>,
                        target: Option<usize>|
         -> Result<bool, SourceError> {
            let raw_next = target
                .unwrap_or_else(|| {
                    let n = g.buf.len().saturating_add(step);
                    step = step.saturating_mul(2);
                    n
                })
                .min(max_avail);
            if raw_next <= g.buf.len() {
                return Ok(false);
            }
            if raw_next > MAX_STREAM_RECORD_BYTES
                && (target.is_some() || g.buf.len() >= MAX_STREAM_RECORD_BYTES)
            {
                return Err(SourceError::new(
                    "json",
                    SourceErrorKind::OutOfMemory,
                    "NDJSON record exceeds MAX_STREAM_RECORD_BYTES",
                ));
            }
            let next = raw_next.min(MAX_STREAM_RECORD_BYTES);
            let old = g.buf.len();
            g.ensure(next)?;
            g.buf.try_reserve(next - old).map_err(|_| {
                SourceError::new("json", SourceErrorKind::OutOfMemory, "NDJSON chunk OOM")
            })?;
            g.buf.resize(next, 0);
            self.reader
                .read_exact_at(read_base + old as u64, &mut g.buf[old..next])
                .map_err(|e| SourceError::new("json", SourceErrorKind::Io(e), "ReadAt failed"))?;
            Ok(true)
        };

        let (slice_full, mut guard) = if let Some(full) = self.reader.as_slice() {
            let rb = usize::try_from(read_base).map_err(|_| {
                SourceError::new(
                    "json",
                    SourceErrorKind::OutOfMemory,
                    "NDJSON offset overflow",
                )
            })?;
            (
                Some(&full[rb..]),
                SlabGuard::acquire(&self.slab_pool, self.budget.as_ref(), false)?,
            )
        } else {
            let overhang =
                usize::from(m.raw_end < self.file_len && want >= 64 * 1024) * READ_AT_TAIL_OVERHANG;
            let init_len = lead
                .saturating_add(want)
                .saturating_add(overhang)
                .min(max_avail);
            let use_pool = self.budget.is_none() || init_len >= self.slab_pool.slab_size();
            let mut g = SlabGuard::acquire(&self.slab_pool, self.budget.as_ref(), use_pool)?;
            grow(&mut g, Some(init_len))?;
            (None, g)
        };

        let start_in = if m.raw_start == 0 {
            loop {
                let buf = slice_full.unwrap_or(&guard.buf);
                match stream_start_offset(buf, self.common.framing, so, &NeverCancel)? {
                    Some(s) => break s,
                    None if slice_full.is_none() && grow(&mut guard, None)? => {}
                    None => return Ok(None),
                }
            }
        } else {
            let buf = slice_full.unwrap_or(&guard.buf);
            let end = (if is_rs { lead + want } else { want }).min(buf.len());
            let Some(p) = memchr_delim_with_tier(&buf[..end], delim, tier) else {
                return Ok(None);
            };
            p + skip
        };

        let mut from = (lead + want).saturating_sub(skip);
        let end_in = if m.raw_end >= self.file_len {
            slice_full.map_or(guard.buf.len(), <[u8]>::len)
        } else {
            loop {
                let buf = slice_full.unwrap_or(&guard.buf);
                if let Some(rel) = memchr_delim_with_tier(&buf[from..], delim, tier) {
                    break from + rel + skip;
                }
                from = buf.len();
                if slice_full.is_some() || !grow(&mut guard, None)? {
                    break from;
                }
            }
        };
        if end_in <= start_in {
            return Ok(None);
        }
        if let Some(full) = slice_full {
            let s = &full[start_in..end_in];
            if s.len() > MAX_STREAM_RECORD_BYTES {
                return Err(SourceError::new(
                    "json",
                    SourceErrorKind::OutOfMemory,
                    "NDJSON record exceeds MAX_STREAM_RECORD_BYTES",
                ));
            }
            guard.ensure(s.len())?;
            guard
                .buf
                .try_reserve_exact(s.len())
                .map_err(|_| SourceError::new("json", SourceErrorKind::OutOfMemory, "OOM"))?;
            guard.buf.extend_from_slice(s);
            Ok(Some((guard.commit(), read_base + start_in as u64, 0)))
        } else {
            guard.buf.truncate(end_in);
            Ok(Some((guard.commit(), read_base, start_in)))
        }
    }

    /// Produces the next non-empty owned [`VectorBatch<'static>`] from `morsel`.
    pub fn next_batch(
        &self,
        morsel: &mut NdjsonReadAtMorsel,
        state: &mut NdjsonWorkerState,
        out: &mut VectorBatch<'static>,
        cancel: &dyn CancelToken,
    ) -> Result<bool, SourceError> {
        if morsel.exhausted {
            return Ok(false);
        }
        let tracked = if let Some(ex) = &morsel.loaded {
            Arc::clone(ex)
        } else {
            if cancel.is_cancelled() {
                return Err(SourceError::new(
                    "json",
                    SourceErrorKind::Cancelled,
                    "cancelled",
                ));
            }
            let Some((chunk, abs_base, start_pos)) = self.load_snapped_chunk(morsel)? else {
                morsel.exhausted = true;
                return Ok(false);
            };
            (morsel.file_off, morsel.pos) = (abs_base, start_pos);
            state.gaps.reset();
            morsel.loaded = Some(Arc::clone(&chunk));
            chunk
        };
        let chunk = tracked.as_slice();
        if morsel.pos >= chunk.len() {
            (morsel.loaded, morsel.exhausted) = (None, true);
            return Ok(false);
        }
        let needles: Vec<&[u8]> = self
            .prefilter_needles
            .as_deref()
            .map_or_else(Vec::new, |ns| ns.iter().map(Box::as_ref).collect());
        let prefilter = if self.prefilter_needles.is_some() {
            PrefilterMode::RelaxedSkip { needles: &needles }
        } else {
            PrefilterMode::Strict
        };
        let produced = self
            .common
            .project_batch(
                chunk,
                None,
                BufferBacking::from_tracked(Arc::clone(&tracked)),
                &mut morsel.pos,
                &mut morsel.sub_batch,
                BatchRun {
                    file_off: morsel.file_off,
                    chunk_seq: morsel.chunk_seq,
                    prefilter,
                    budget: self.budget.as_ref(),
                },
                state,
                out,
                cancel,
            )
            .map_err(SourceError::from)?;
        if morsel.pos >= chunk.len() {
            (morsel.loaded, morsel.exhausted) = (None, true);
        }
        Ok(produced)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::OwnedReadAt;
    use crate::model::columnar::{ColSpec, Duplicates, NumericDriftMode};

    #[test]
    fn miri_ndjson_and_readat_sources_agree() {
        let data = b"{\"u\":{\"a\":1,\"b\":\"ok\"},\"u\":{\"a\":2}}\n{\"u\":{\"a\":3,\"b\":\"hi\\nthere\"}}\nnull\n[1,2]\n";
        let plan = ProjectionPlan::compile(
            &[
                (&["u", "a"], ColSpec::AdaptiveNumeric),
                (&["u", "b"], ColSpec::Utf8),
            ],
            Duplicates::Last,
            NumericDriftMode::Sql3vl,
        )
        .unwrap();
        let src = NdjsonSource::new(data, plan.clone(), Default::default()).unwrap();
        let ra = NdjsonReadAtSource::new(
            Arc::new(OwnedReadAt::new(Arc::from(&data[..]))),
            plan,
            Default::default(),
            None,
        )
        .unwrap();
        let (mut ws, mut n1, mut n2) = (src.new_worker_state(), 0, 0);
        let mut b1 = VectorBatch::new_with_schema(src.projected_types(), 8);
        let mut b2 = VectorBatch::new_with_schema(ra.projected_types(), 8);
        while let Some(mut m) = src.claim_morsel() {
            while src
                .next_batch(&mut m, &mut ws, &mut b1, &NeverCancel)
                .unwrap()
            {
                n1 += b1.raw_len;
            }
        }
        while let Some(mut m) = ra.claim_morsel() {
            while ra
                .next_batch(&mut m, &mut ws, &mut b2, &NeverCancel)
                .unwrap()
            {
                n2 += b2.raw_len;
            }
        }
        assert_eq!((n1, n2), (4, 4));
    }

    #[test]
    fn read_at_non_slice_uses_slab_pool_and_releases_exact_budget() {
        use crate::host::IoError;
        use core::sync::atomic::AtomicUsize;

        struct NonSliceReadAt(Vec<u8>);
        impl ReadAt for NonSliceReadAt {
            fn len(&self) -> u64 {
                self.0.len() as u64
            }
            fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
                let s = usize::try_from(offset).map_err(|_| IoError::UnexpectedEof)?;
                let e = s.checked_add(buf.len()).ok_or(IoError::UnexpectedEof)?;
                buf.copy_from_slice(self.0.get(s..e).ok_or(IoError::UnexpectedEof)?);
                Ok(())
            }
        }
        struct TrackedBudget {
            used: AtomicUsize,
        }
        impl BudgetAccount for TrackedBudget {
            fn try_reserve(&self, bytes: usize) -> bool {
                self.used.fetch_add(bytes, Ordering::AcqRel);
                true
            }
            fn release(&self, bytes: usize) {
                self.used.fetch_sub(bytes, Ordering::AcqRel);
            }
        }

        let mut payload = Vec::new();
        for i in 0..400usize {
            payload.extend_from_slice(
                alloc::format!("{{\"id\":{i},\"msg\":\"long_payload_value_{i:05}\"}}\n").as_bytes(),
            );
        }
        let plan = ProjectionPlan::compile(
            &[
                (&["id"], ColSpec::AdaptiveNumeric),
                (&["msg"], ColSpec::Utf8),
            ],
            Duplicates::Last,
            NumericDriftMode::Sql3vl,
        )
        .unwrap();
        let budget = Arc::new(TrackedBudget {
            used: AtomicUsize::new(0),
        });
        let opts = NdjsonScanOptions {
            chunk_size: 4096,
            ..Default::default()
        };
        {
            let ra = NdjsonReadAtSource::new(
                Arc::new(NonSliceReadAt(payload.clone())),
                plan.clone(),
                opts,
                Some(Arc::clone(&budget) as Arc<dyn BudgetAccount>),
            )
            .unwrap();
            let mut ws = ra.new_worker_state();
            let mut batch = VectorBatch::new_with_schema(ra.projected_types(), 64);
            let mut rows = 0usize;
            while let Some(mut m) = ra.claim_morsel() {
                while ra
                    .next_batch(&mut m, &mut ws, &mut batch, &NeverCancel)
                    .unwrap()
                {
                    rows += batch.raw_len;
                }
            }
            assert_eq!(rows, 400);
        }
        assert_eq!(budget.used.load(Ordering::Acquire), 0);

        {
            let ra_slice = NdjsonReadAtSource::new(
                Arc::new(OwnedReadAt::from_vec(payload)),
                plan,
                opts,
                Some(Arc::clone(&budget) as Arc<dyn BudgetAccount>),
            )
            .unwrap();
            let mut ws = ra_slice.new_worker_state();
            let mut batch = VectorBatch::new_with_schema(ra_slice.projected_types(), 64);
            let mut rows = 0usize;
            while let Some(mut m) = ra_slice.claim_morsel() {
                while ra_slice
                    .next_batch(&mut m, &mut ws, &mut batch, &NeverCancel)
                    .unwrap()
                {
                    rows += batch.raw_len;
                }
            }
            assert_eq!(rows, 400);
        }
        assert_eq!(budget.used.load(Ordering::Acquire), 0);
    }

    fn run_ndjson_plan(plan: &ProjectionPlan, rows: &[&[u8]]) -> VectorBatch<'static> {
        use crate::formats::json::{ParseOptions, parse_with_options};
        let mut batch = VectorBatch::new_with_schema(plan.schema(), rows.len());
        let mut state = ColumnarProjectState::new(plan);
        for &rec in rows {
            let mut sink =
                ColumnarProjectSink::new(plan, &mut batch, &mut state, rec, None, None, 0);
            parse_with_options(rec, &mut sink, ParseOptions::default()).expect("valid json row");
        }
        state.finish_batch(&mut batch, None).expect("finish batch");
        batch.into_owned()
    }

    #[test]
    fn dynamic_column_streams_nested_objects_arrays_and_scalars_with_zero_outliers() {
        use crate::model::columnar::{ColumnData, ScalarValue, VariantRef};

        let plan = ProjectionPlan::compile(
            &[
                (&["id"], ColSpec::Int64),
                (&["tags"], ColSpec::Dynamic),
                (&["meta"], ColSpec::Dynamic),
            ],
            Duplicates::Last,
            NumericDriftMode::Sql3vl,
        )
        .expect("compile plan");

        let rows: &[&[u8]] = &[
            br#"{"id":1,"extra":{"skip":[1,2,3]},"tags":["rust","simd","columnar"],"meta":{"env":"prod","ver":2,"ok":true}}"#,
            br#"{"id":2,"tags":[10,20,{"k":"nested_long_string_payload"}],"meta":{"env":"stage","ver":3,"ok":false}}"#,
            br#"{"id":3,"tags":"scalar_string_longer_than_12_bytes","meta":{"env":"dev","extra_key":null}}"#,
            br#"{"id":4,"tags":null,"meta":{"a":1,"a":2}}"#,
            br#"{"id":5,"tags":{"overwritten":1},"tags":[7,8],"meta":42}"#,
        ];

        let batch = run_ndjson_plan(&plan, rows);
        assert_eq!(batch.raw_len, 5);
        assert!(batch.outlier_mask.is_none());
        assert!(batch.outlier_rows.is_none());
        assert_eq!(
            batch.columns[0].slice_row_typed_scalar(0),
            ScalarValue::Int64(1)
        );
        assert_eq!(
            batch.columns[0].slice_row_typed_scalar(4),
            ScalarValue::Int64(5)
        );

        let ColumnData::Variant(ref tags_vc) = batch.columns[1].data else {
            panic!("expected Variant column for tags");
        };
        let ColumnData::Variant(ref meta_vc) = batch.columns[2].data else {
            panic!("expected Variant column for meta");
        };

        let VariantRef::Array(arr0) = tags_vc.value_ref(0).expect("row0 tags") else {
            panic!("expected array");
        };
        assert_eq!(arr0.len(), 3);
        assert!(matches!(arr0.get(0), Some(VariantRef::Str(b"rust"))));
        assert!(matches!(arr0.get(2), Some(VariantRef::Str(b"columnar"))));
        let VariantRef::Object(obj0) = meta_vc.value_ref(0).expect("row0 meta") else {
            panic!("expected object");
        };
        assert!(matches!(obj0.get(b"env"), Some(VariantRef::Str(b"prod"))));
        assert!(matches!(obj0.get(b"ver"), Some(VariantRef::Int8(2))));
        assert!(matches!(obj0.get(b"ok"), Some(VariantRef::Bool(true))));

        let VariantRef::Array(arr1) = tags_vc.value_ref(1).expect("row1 tags") else {
            panic!("expected array");
        };
        assert!(matches!(arr1.get(0), Some(VariantRef::Int8(10))));
        let VariantRef::Object(inner1) = arr1.get(2).expect("inner obj") else {
            panic!("expected nested obj");
        };
        assert!(matches!(
            inner1.get(b"k"),
            Some(VariantRef::Str(b"nested_long_string_payload"))
        ));

        assert!(matches!(
            tags_vc.value_ref(2),
            Some(VariantRef::Str(b"scalar_string_longer_than_12_bytes"))
        ));
        assert!(!meta_vc.metadata.is_shared());
        let VariantRef::Object(obj2) = meta_vc.value_ref(2).expect("row2 meta") else {
            panic!("expected object");
        };
        assert!(matches!(obj2.get(b"env"), Some(VariantRef::Str(b"dev"))));
        assert!(matches!(obj2.get(b"extra_key"), Some(VariantRef::Null)));

        assert_eq!(
            batch.columns[1].slice_row_typed_scalar(3),
            ScalarValue::Null
        );
        let VariantRef::Object(obj3) = meta_vc.value_ref(3).expect("row3 meta") else {
            panic!("expected object");
        };
        assert!(matches!(obj3.get(b"a"), Some(VariantRef::Int8(2))));

        let VariantRef::Array(arr4) = tags_vc.value_ref(4).expect("row4 tags") else {
            panic!("expected array");
        };
        assert_eq!(arr4.len(), 2);
        assert!(matches!(arr4.get(1), Some(VariantRef::Int8(8))));
        assert!(matches!(meta_vc.value_ref(4), Some(VariantRef::Int64(42))));

        let uniform_plan = ProjectionPlan::compile(
            &[(&["meta"], ColSpec::Dynamic)],
            Duplicates::First,
            NumericDriftMode::StrictExact,
        )
        .unwrap();
        let uniform_batch = run_ndjson_plan(
            &uniform_plan,
            &[
                br#"{"meta":{"b":1,"a":2,"a":99}}"#,
                br#"{"meta":{"a":3,"b":4}}"#,
            ],
        );
        assert!(uniform_batch.outlier_mask.is_none());
        let ColumnData::Variant(ref uvc) = uniform_batch.columns[0].data else {
            panic!("expected Variant");
        };
        assert!(uvc.metadata.is_shared());
        let VariantRef::Object(u0) = uvc.value_ref(0).unwrap() else {
            panic!("expected object");
        };
        assert!(matches!(u0.get(b"a"), Some(VariantRef::Int8(2))));
        assert!(matches!(u0.get(b"b"), Some(VariantRef::Int8(1))));
    }

    #[test]
    fn native_date32_timestamp64_and_decimal128_projection() {
        use crate::model::columnar::{ColumnData, ScalarValue, TimeUnit};

        let plan = ProjectionPlan::compile(
            &[
                (&["d"], ColSpec::Date32),
                (
                    &["ts_us"],
                    ColSpec::Timestamp64 {
                        unit: TimeUnit::Microsecond,
                        tz_id: 1,
                    },
                ),
                (
                    &["ts_naive"],
                    ColSpec::Timestamp64 {
                        unit: TimeUnit::Second,
                        tz_id: 0,
                    },
                ),
                (
                    &["dec9"],
                    ColSpec::Decimal128 {
                        precision: 9,
                        scale: 2,
                    },
                ),
                (
                    &["dec18"],
                    ColSpec::Decimal128 {
                        precision: 18,
                        scale: 4,
                    },
                ),
                (
                    &["dec38"],
                    ColSpec::Decimal128 {
                        precision: 38,
                        scale: 6,
                    },
                ),
            ],
            Duplicates::Last,
            NumericDriftMode::Sql3vl,
        )
        .expect("compile temporal/decimal plan");

        let rows: &[&[u8]] = &[
            br#"{"d":"2024-02-29","ts_us":"2024-02-29T12:30:45.123456Z","ts_naive":"1970-01-01 00:01:00","dec9":12.34,"dec18":"-98765.4321","dec38":"12345678901234567890.123456"}"#,
            br#"{"d":null,"ts_us":"1969-12-31T23:59:59.500000+00:00","ts_naive":null,"dec9":"0.50","dec18":1.5e2,"dec38":null}"#,
            br#"{"d":"not-a-date","ts_us":"2024-02-29T12:00:00Z","ts_naive":"2024-01-01T00:00:00","dec9":1.234,"dec18":1,"dec38":1}"#,
        ];

        let batch = run_ndjson_plan(&plan, rows);
        assert_eq!(batch.raw_len, 3);
        assert!(matches!(batch.columns[0].data, ColumnData::FlatI32(_)));
        assert!(matches!(batch.columns[1].data, ColumnData::FlatI64(_)));
        assert!(matches!(batch.columns[3].data, ColumnData::FlatI32(_)));
        assert!(matches!(batch.columns[4].data, ColumnData::FlatI64(_)));
        assert!(matches!(batch.columns[5].data, ColumnData::FlatI128(_)));

        assert_eq!(
            batch.columns[0].slice_row_typed_scalar(0),
            ScalarValue::Date32(19782)
        );
        assert_eq!(
            batch.columns[1].slice_row_typed_scalar(0),
            ScalarValue::Timestamp64 {
                ticks: (19782i64 * 86_400 + 12 * 3600 + 30 * 60 + 45) * 1_000_000 + 123_456,
                tz_id: 1,
                unit: TimeUnit::Microsecond,
            }
        );
        assert_eq!(
            batch.columns[2].slice_row_typed_scalar(0),
            ScalarValue::Timestamp64 {
                ticks: 60,
                tz_id: 0,
                unit: TimeUnit::Second,
            }
        );
        assert_eq!(
            batch.columns[3].slice_row_typed_scalar(0),
            ScalarValue::Decimal128 {
                value: 1234,
                precision: 9,
                scale: 2,
            }
        );
        assert_eq!(
            batch.columns[4].slice_row_typed_scalar(0),
            ScalarValue::Decimal128 {
                value: -987_654_321,
                precision: 18,
                scale: 4,
            }
        );
        assert_eq!(
            batch.columns[5].slice_row_typed_scalar(0),
            ScalarValue::Decimal128 {
                value: 12_345_678_901_234_567_890_123_456,
                precision: 38,
                scale: 6,
            }
        );
        assert_eq!(
            batch.columns[0].slice_row_typed_scalar(1),
            ScalarValue::Null
        );
        assert_eq!(
            batch.columns[1].slice_row_typed_scalar(1),
            ScalarValue::Timestamp64 {
                ticks: -500_000,
                tz_id: 1,
                unit: TimeUnit::Microsecond,
            }
        );
        assert_eq!(
            batch.columns[3].slice_row_typed_scalar(1),
            ScalarValue::Decimal128 {
                value: 50,
                precision: 9,
                scale: 2,
            }
        );
        assert_eq!(
            batch.columns[4].slice_row_typed_scalar(1),
            ScalarValue::Decimal128 {
                value: 1_500_000,
                precision: 18,
                scale: 4,
            }
        );
        assert_eq!(batch.outlier_raw_bytes(0), None);
        assert_eq!(batch.outlier_raw_bytes(1), None);
        assert_eq!(batch.outlier_raw_bytes(2), Some(rows[2]));
    }

    #[test]
    fn interleaved_morsels_auto_reset_member_gaps() {
        // Under Miri, keep row count tiny (16) while padding `big` rows so `big.len()` still
        // crosses `NdjsonReadAtSource`'s 4096-byte minimum chunk clamp and yields 2 morsels.
        let n_rows = if cfg!(miri) { 16usize } else { 3_000usize };
        let mut big = Vec::new();
        for i in 0..n_rows {
            if cfg!(miri) {
                let pad = "x".repeat(256);
                big.extend_from_slice(
                    alloc::format!("{{\"a\":{i},\"b\":\"val_{i:05}_{pad}\",\"c\":true}}\n")
                        .as_bytes(),
                );
            } else {
                big.extend_from_slice(
                    alloc::format!("{{\"a\":{i},\"b\":\"val_{i:05}\",\"c\":true}}\n").as_bytes(),
                );
            }
        }
        let mut small = Vec::new();
        for i in 0..n_rows {
            small.extend_from_slice(alloc::format!("{{\"a\":{i},\"b\":\"s\"}}\n").as_bytes());
        }
        let mut combined = Vec::with_capacity(big.len() + small.len());
        combined.extend_from_slice(&big);
        combined.extend_from_slice(&small);

        let plan = ProjectionPlan::compile(
            &[(&["a"], ColSpec::Int64), (&["b"], ColSpec::Utf8)],
            Duplicates::Last,
            NumericDriftMode::Sql3vl,
        )
        .unwrap();
        let opts = NdjsonScanOptions {
            chunk_size: big.len(),
            ..Default::default()
        };

        // Interleave two morsels sharing one `NdjsonWorkerState` on `NdjsonSource`.
        let src = NdjsonSource::new(&combined, plan.clone(), opts).unwrap();
        let mut m1 = src.claim_morsel().expect("morsel 1");
        let mut m2 = src.claim_morsel().expect("morsel 2");
        let mut ws = src.new_worker_state();
        let mut batch = VectorBatch::new_with_schema(src.projected_types(), 128);
        let mut total = 0usize;
        let (mut d1, mut d2) = (false, false);
        while !d1 || !d2 {
            if !d1 {
                if src
                    .next_batch(&mut m1, &mut ws, &mut batch, &NeverCancel)
                    .unwrap()
                {
                    total += batch.raw_len;
                } else {
                    d1 = true;
                }
            }
            if !d2 {
                if src
                    .next_batch(&mut m2, &mut ws, &mut batch, &NeverCancel)
                    .unwrap()
                {
                    total += batch.raw_len;
                } else {
                    d2 = true;
                }
            }
        }
        assert_eq!(total, n_rows * 2);

        // Interleave two morsels sharing one `NdjsonWorkerState` on `NdjsonReadAtSource`.
        let ra =
            NdjsonReadAtSource::new(Arc::new(OwnedReadAt::from_vec(combined)), plan, opts, None)
                .unwrap();
        let mut rm1 = ra.claim_morsel().expect("readat morsel 1");
        let mut rm2 = ra.claim_morsel().expect("readat morsel 2");
        let mut rws = ra.new_worker_state();
        let mut rbatch = VectorBatch::new_with_schema(ra.projected_types(), 128);
        let mut rtotal = 0usize;
        let (mut rd1, mut rd2) = (false, false);
        while !rd1 || !rd2 {
            if !rd1 {
                if ra
                    .next_batch(&mut rm1, &mut rws, &mut rbatch, &NeverCancel)
                    .unwrap()
                {
                    rtotal += rbatch.raw_len;
                } else {
                    rd1 = true;
                }
            }
            if !rd2 {
                if ra
                    .next_batch(&mut rm2, &mut rws, &mut rbatch, &NeverCancel)
                    .unwrap()
                {
                    rtotal += rbatch.raw_len;
                } else {
                    rd2 = true;
                }
            }
        }
        assert_eq!(rtotal, n_rows * 2);
    }

    #[cfg(not(miri))]
    #[test]
    fn read_at_rejects_record_exceeding_max_stream_record_bytes() {
        use crate::host::IoError;

        struct GiantLineReadAt(u64);
        impl ReadAt for GiantLineReadAt {
            fn len(&self) -> u64 {
                self.0
            }
            fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<(), IoError> {
                if offset.saturating_add(buf.len() as u64) > self.0 {
                    return Err(IoError::UnexpectedEof);
                }
                buf.fill(b' ');
                if offset == 0 && !buf.is_empty() {
                    buf[0] = b'{';
                }
                Ok(())
            }
        }

        let plan = ProjectionPlan::compile(
            &[(&["a"], ColSpec::Int64)],
            Duplicates::Last,
            NumericDriftMode::Sql3vl,
        )
        .unwrap();
        let opts = NdjsonScanOptions {
            chunk_size: 4096,
            ..Default::default()
        };
        let ra = NdjsonReadAtSource::new(
            Arc::new(GiantLineReadAt(
                (MAX_STREAM_RECORD_BYTES + 1024 * 1024) as u64,
            )),
            plan,
            opts,
            None,
        )
        .unwrap();
        let mut m = ra.claim_morsel().expect("first morsel");
        let mut ws = ra.new_worker_state();
        let mut batch = VectorBatch::new_with_schema(ra.projected_types(), 16);
        let err = ra
            .next_batch(&mut m, &mut ws, &mut batch, &NeverCancel)
            .expect_err("oversized newline-free record must fail with OutOfMemory");
        assert_eq!(err.kind, SourceErrorKind::OutOfMemory);
    }
}
