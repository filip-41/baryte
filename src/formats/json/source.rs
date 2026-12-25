//! Lock-free parallel NDJSON / RFC 7464 morsel sources ([`NdjsonSource`], [`NdjsonReadAtSource`]).

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

use crate::formats::json::common::{CANCEL_CHECK_INTERVAL, ParseOptions};
use crate::formats::json::gaps::MemberGaps;
use crate::formats::json::ndjson::{
    DEFAULT_STREAM_CHUNK_SIZE, Framing, PrefilterMode, RFC7464_RS, StreamOptions, is_all_ws,
    looks_like_rfc7464_cut_number, per_record_parse_options, prefilter_should_skip, snap_chunk_end,
    stream_start_offset,
};
use crate::formats::json::parser::{parse_with_gaps, parse_with_tier};
use crate::formats::json::project::{ColumnarProjectSink, ColumnarProjectState, ProjectionPlan};
use crate::host::{CancelToken, NeverCancel, ReadAt};
use crate::kern::{IsaTier, detect_tier, memchr_delim_with_tier};
use crate::model::columnar::{
    BATCH_SIZE, BudgetAccount, BufferBacking, LogicalType, MAX_BUFFER_CHUNK_BYTES, TrackedBuf,
    VectorBatch,
};
use crate::model::{ParseError, ParseErrorKind, SourceError, SourceErrorKind, ValidateSink};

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
    next_chunk: AtomicUsize,
}

struct BatchRun<'a> {
    file_off: u64,
    chunk_seq: u64,
    prefilter: PrefilterMode<'a>,
    budget: Option<&'a Arc<dyn BudgetAccount>>,
}

impl NdjsonCommon {
    fn new(plan: ProjectionPlan, opts: NdjsonScanOptions<'_>) -> Self {
        let framing = if matches!(opts.framing, Framing::Concatenated) {
            Framing::Ndjson
        } else {
            opts.framing
        };
        let so = StreamOptions {
            parse: opts.parse,
            ..StreamOptions::default()
        };
        Self {
            plan,
            framing,
            record_opts: per_record_parse_options(so),
            tier: detect_tier(),
            next_chunk: AtomicUsize::new(0),
        }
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
        let schema = &self.plan.schema;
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
        let buf_idx = out.push_buffer(chunk_buf);
        let (is_rs, mut iters) = (self.framing == Framing::Rfc7464, 0u64);
        let delim = if is_rs { RFC7464_RS } else { b'\n' };
        while *pos < chunk.len() && out.raw_len < BATCH_SIZE {
            if (iters & (CANCEL_CHECK_INTERVAL - 1)) == 0 && cancel.is_cancelled() {
                return Err(ParseError::from_u64(
                    run.file_off.saturating_add(*pos as u64),
                    ParseErrorKind::Cancelled,
                ));
            }
            iters += 1;
            let (rec_s, rec_e, next) = if is_rs {
                let body = *pos + 1;
                let end = memchr_delim_with_tier(&chunk[body..], delim, self.tier)
                    .map_or(chunk.len(), |r| body + r);
                (body, end, end)
            } else if let Some(rel) = memchr_delim_with_tier(&chunk[*pos..], delim, self.tier) {
                let nl = *pos + rel;
                (
                    *pos,
                    nl - usize::from(nl > *pos && chunk[nl - 1] == b'\r'),
                    nl + 1,
                )
            } else {
                (*pos, chunk.len(), chunk.len())
            };
            *pos = next;
            let rec = &chunk[rec_s..rec_e];
            if is_all_ws(rec) || prefilter_should_skip(rec, run.prefilter, self.tier) {
                continue;
            }
            let abs_rec = run.file_off.saturating_add(rec_s as u64);
            let add_off = |mut e: ParseError| {
                e.offset = e.offset.saturating_add(abs_rec);
                e
            };
            if is_rs && looks_like_rfc7464_cut_number(rec) {
                return Err(
                    match parse_with_tier(rec, &mut ValidateSink, self.tier, self.record_opts) {
                        Ok(_) => ParseError::from_u64(
                            run.file_off.saturating_add(rec_e as u64),
                            ParseErrorKind::InvalidNumber,
                        ),
                        Err(e) => add_off(e),
                    },
                );
            }
            let base_off = u32::try_from(rec_s).unwrap_or(u32::MAX);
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
                buf_idx,
                base_off,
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
            res.map_err(add_off)?;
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

/// Lock-free parallel morsel source projecting an in-memory NDJSON / RFC 7464 byte slice into
/// 2,048-row [`VectorBatch`]es with zero nested `run_parallel`.
pub struct NdjsonSource<'src> {
    src: &'src [u8],
    common: NdjsonCommon,
    prefilter: PrefilterMode<'src>,
    chunks: Vec<(usize, usize)>,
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
            #[inline]
            #[must_use]
            pub fn projected_types(&self) -> &[LogicalType] {
                self.common.plan.schema()
            }
            /// Returns the total number of byte morsels.
            #[inline]
            #[must_use]
            pub fn num_morsels(&self) -> usize {
                ($n_expr)(self)
            }
            /// Allocates reusable worker-local scratch state.
            #[must_use]
            pub fn new_worker_state(&self) -> NdjsonWorkerState {
                self.common.worker_state()
            }
        }
    };
}

impl_ndjson_accessors!(NdjsonSource<'src>, |s: &Self| s.chunks.len());
impl_ndjson_accessors!(NdjsonReadAtSource, |s: &Self| s.num_chunks);

impl<'src> NdjsonSource<'src> {
    /// Pre-cuts `\n` / `0x1E`-snapped chunk boundaries in strictly O(N) time.
    pub fn new(
        src: &'src [u8],
        plan: ProjectionPlan,
        opts: NdjsonScanOptions<'src>,
    ) -> Result<Self, ParseError> {
        let common = NdjsonCommon::new(plan, opts);
        let so = StreamOptions {
            parse: opts.parse,
            chunk_size: opts.chunk_size,
            prefilter: opts.prefilter,
            ..StreamOptions::default()
        };
        let chunk_size = opts.chunk_size.clamp(1, MAX_BUFFER_CHUNK_BYTES);
        let mut chunks = Vec::new();
        if let Some(mut pos) = stream_start_offset(src, common.framing, so, &NeverCancel)? {
            while pos < src.len() {
                let end = snap_chunk_end(src, pos, chunk_size, common.framing);
                chunks.push((pos, end));
                pos = end;
            }
        }
        Ok(Self {
            src,
            common,
            prefilter: opts.prefilter,
            chunks,
        })
    }

    /// Claims the next chunk morsel lock-free.
    #[inline]
    pub fn claim_morsel(&self) -> Option<NdjsonMorsel> {
        let idx = self.common.next_chunk.fetch_add(1, Ordering::Relaxed);
        let &(chunk_start, chunk_end) = self.chunks.get(idx)?;
        Some(NdjsonMorsel {
            chunk_seq: idx as u64,
            chunk_start,
            chunk_end,
            rel_pos: 0,
            sub_batch: 0,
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

struct BudgetGuard<'a>(Option<&'a Arc<dyn BudgetAccount>>, usize);
impl BudgetGuard<'_> {
    fn ensure(&mut self, target: usize) -> Result<(), SourceError> {
        let Some(a) = self.0.filter(|_| target > self.1) else {
            return Ok(());
        };
        if !a.try_reserve(target - self.1) {
            return Err(SourceError::new(
                "json",
                SourceErrorKind::OutOfMemory,
                "NDJSON chunk exceeded memory budget",
            ));
        }
        self.1 = target;
        Ok(())
    }
    fn commit(mut self, buf: Vec<u8>) -> Arc<TrackedBuf> {
        let len = buf.len();
        match self.0 {
            Some(a) => {
                if self.1 > len {
                    a.release(self.1 - len);
                }
                self.1 = 0;
                Arc::new(TrackedBuf::with_budget(buf, len, Arc::clone(a)))
            }
            None => Arc::new(TrackedBuf::new(buf)),
        }
    }
}
impl Drop for BudgetGuard<'_> {
    fn drop(&mut self) {
        if let Some(a) = self.0.filter(|_| self.1 > 0) {
            a.release(self.1);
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
    budget: Option<Arc<dyn BudgetAccount>>,
}

impl NdjsonReadAtSource {
    /// Creates a bounded-RAM [`NdjsonReadAtSource`] over `reader`.
    #[must_use]
    pub fn new(
        reader: Arc<dyn ReadAt>,
        plan: ProjectionPlan,
        opts: NdjsonScanOptions<'_>,
        budget: Option<Arc<dyn BudgetAccount>>,
    ) -> Self {
        let file_len = reader.len();
        let chunk_bytes = opts.chunk_size.clamp(4096, MAX_BUFFER_CHUNK_BYTES) as u64;
        let prefilter_needles = match opts.prefilter {
            PrefilterMode::Strict => None,
            PrefilterMode::RelaxedSkip { needles } => {
                Some(needles.iter().map(|n| Box::<[u8]>::from(*n)).collect())
            }
        };
        Self {
            reader,
            file_len,
            common: NdjsonCommon::new(plan, opts),
            allow_bom: opts.parse.allow_bom,
            prefilter_needles,
            chunk_bytes,
            num_chunks: file_len.div_ceil(chunk_bytes) as usize,
            budget,
        }
    }

    /// Claims the next file-chunk morsel lock-free.
    #[inline]
    pub fn claim_morsel(&self) -> Option<NdjsonReadAtMorsel> {
        let idx = self.common.next_chunk.fetch_add(1, Ordering::Relaxed);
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
    ) -> Result<Option<(Arc<TrackedBuf>, u64)>, SourceError> {
        if m.raw_start >= self.file_len {
            return Ok(None);
        }
        let is_rs = self.common.framing == Framing::Rfc7464;
        let delim = if is_rs { RFC7464_RS } else { b'\n' };
        let read_base = if is_rs {
            m.raw_start
        } else {
            m.raw_start.saturating_sub(1)
        };
        let (lead, want, max_avail) = (
            (m.raw_start - read_base) as usize,
            (m.raw_end - m.raw_start) as usize,
            (self.file_len - read_base) as usize,
        );
        let (mut guard, mut buf, mut step) =
            (BudgetGuard(self.budget.as_ref(), 0), Vec::new(), 65536usize);
        let mut grow = |buf: &mut Vec<u8>,
                        g: &mut BudgetGuard<'_>,
                        target: Option<usize>|
         -> Result<bool, SourceError> {
            let t = target.unwrap_or_else(|| {
                let n = buf.len().saturating_add(step);
                step = step.saturating_mul(2);
                n
            });
            let next = t.min(max_avail);
            if next <= buf.len() {
                return Ok(false);
            }
            let old = buf.len();
            g.ensure(next)?;
            buf.resize(next, 0);
            self.reader
                .read_exact_at(read_base + old as u64, &mut buf[old..next])
                .map_err(|e| SourceError::new("json", SourceErrorKind::Io(e), "ReadAt failed"))?;
            Ok(true)
        };
        grow(&mut buf, &mut guard, Some(lead + want))?;

        let start_in = if m.raw_start == 0 {
            let so = StreamOptions {
                parse: ParseOptions {
                    allow_bom: self.allow_bom,
                    ..self.common.record_opts
                },
                ..StreamOptions::default()
            };
            loop {
                match stream_start_offset(&buf, self.common.framing, so, &NeverCancel)
                    .map_err(SourceError::from)?
                {
                    Some(s) => break s,
                    None if grow(&mut buf, &mut guard, None)? => continue,
                    None => return Ok(None),
                }
            }
        } else {
            let end = (if is_rs { lead + want } else { want }).min(buf.len());
            match memchr_delim_with_tier(&buf[..end], delim, self.common.tier) {
                Some(p) => p + usize::from(!is_rs),
                None => return Ok(None),
            }
        };

        let end_in = if m.raw_end >= self.file_len {
            buf.len()
        } else {
            let mut from = (lead + want).saturating_sub(usize::from(!is_rs));
            loop {
                if let Some(rel) = memchr_delim_with_tier(&buf[from..], delim, self.common.tier) {
                    break from + rel + usize::from(!is_rs);
                }
                from = buf.len();
                if !grow(&mut buf, &mut guard, None)? {
                    break buf.len();
                }
            }
        };
        if end_in <= start_in {
            return Ok(None);
        }
        let abs_start = read_base + start_in as u64;
        if start_in > 0 {
            buf.copy_within(start_in..end_in, 0);
        }
        buf.truncate(end_in - start_in);
        Ok(Some((guard.commit(buf), abs_start)))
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
            let Some((chunk, abs_start)) = self.load_snapped_chunk(morsel)? else {
                morsel.exhausted = true;
                return Ok(false);
            };
            (morsel.file_off, morsel.pos) = (abs_start, 0);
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
        let run = BatchRun {
            file_off: morsel.file_off,
            chunk_seq: morsel.chunk_seq,
            prefilter,
            budget: self.budget.as_ref(),
        };
        let produced = self
            .common
            .project_batch(
                chunk,
                None,
                BufferBacking::from_tracked(Arc::clone(&tracked)),
                &mut morsel.pos,
                &mut morsel.sub_batch,
                run,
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
    use crate::formats::json::project::{ColSpec, Duplicates};
    use crate::host::OwnedReadAt;
    use crate::model::columnar::NumericDriftMode;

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
        );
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
}
