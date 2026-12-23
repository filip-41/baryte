//! Parallel NDJSON, RFC 7464 (`0x1E`), and serial concatenated JSON streaming.
//!
//! Design invariants:
//! - Strictly O(N) delimiter snapping via pre-cut per-wave spans and lock-free
//!   `AtomicUsize::fetch_add` claiming (bypassed on single-worker runs) so giant single-line
//!   records never cause quadratic rescanning.
//! - Bounded wave-based parallelism drains completed chunks via `StreamVisitor::combine_chunk` in
//!   strict document order between waves so peak buffered `ChunkAcc` memory stays
//!   O(workers * chunk_size) even on multi-GB inputs, without requiring `V::Output: Send`.
//! - Deterministic earliest-error and ordered `limit` semantics: each chunk records any trailing
//!   error strictly after valid preceding records, lowers `stop_offset` immediately on error or
//!   when the contiguous prefix satisfies `limit`, and merges chunks in `chunk_seq = 0..` order.
//! - On error, valid records preceding the failure are combined into `out` consistently across
//!   `Ndjson`, `Rfc7464`, and `Concatenated`.
//! - File-level UTF-8 BOM is stripped strictly at offset 0 when `ParseOptions::allow_bom` is true;
//!   per-record parses always run with `allow_bom = false`.
//! - Worker-local `MemberGaps` lives on each worker's stack (zero heap allocations per chunk):
//!   reset per chunk in `process_delimited_chunk`, and kept warm across chunks via `prepare_chunk`
//!   in fast NDJSON validation for inputs `<= u32::MAX` bytes.

use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

use crate::formats::json::common::{CANCEL_CHECK_INTERVAL, ParseOptions, is_ws};
use crate::formats::json::gaps::MemberGaps;
use crate::formats::json::parser::{parse_with_gaps, parse_with_tier, validate_ndjson_chunk};
use crate::host::{CancelToken, Executor, SyncLock};
use crate::kern::{IsaTier, detect_tier, memchr_delim_with_tier};
use crate::model::{DemandSink, ParseError, ParseErrorKind, ValidateSink};

/// Default target chunk size (`1 MiB`) for parallel NDJSON / RFC 7464 streams.
///
/// When [`StreamOptions::chunk_size`] is left at this default on multi-worker runs, the stream
/// driver automatically scales chunk size down (down to `64 KiB`) so smaller inputs still spread
/// across all active workers.
pub const DEFAULT_STREAM_CHUNK_SIZE: usize = 1 << 20;

const RFC7464_RS: u8 = 0x1E;
const WAVE_CHUNKS_PER_WORKER: usize = 4;
const UNBOUNDED_VALIDATE_CHUNKS_PER_WORKER: usize = 12;

/// Multi-record JSON stream framing format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Framing {
    /// Newline-delimited JSON (NDJSON / JSON Lines): one JSON value per non-blank line.
    Ndjson,
    /// RFC 7464 JSON Text Sequences: each record is prefixed by `0x1E` (RS) and may span multiple
    /// lines. Cut top-level numbers without trailing whitespace before `0x1E`/EOF are rejected per
    /// RFC 7464 Section 2.2.
    Rfc7464,
    /// Whitespace- or delimiter-separated concatenated JSON values (processed serially).
    Concatenated,
}

/// Optional byte-level prefiltering policy for delimited streams ([`Framing::Ndjson`] and
/// [`Framing::Rfc7464`]).
///
/// [`Framing::Concatenated`] streams always parse strictly because record boundaries are not
/// pre-delimited.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PrefilterMode<'a> {
    /// Validate every record strictly according to RFC 8259 before visiting (default).
    #[default]
    Strict,
    /// Skip any raw record slice that contains none of `needles` and no `\` escape byte.
    ///
    /// Skipped records are not JSON-validated, so invalid JSON on non-matching records will not
    /// error. An empty `needles` slice disables prefiltering. Only use for literal string
    /// substring checks, never for numeric predicates.
    RelaxedSkip {
        /// Literal byte substrings that force a record to be parsed.
        needles: &'a [&'a [u8]],
    },
}

/// Configuration for streaming JSON validation and parallel chunk processing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamOptions<'a> {
    /// Per-record RFC 8259 parsing options (`allow_bom` applies strictly at byte offset `0`).
    pub parse: ParseOptions,
    /// Target byte chunk size for parallel [`Framing::Ndjson`] / [`Framing::Rfc7464`] framing
    /// (clamped to `>= 1`). Leave at [`DEFAULT_STREAM_CHUNK_SIZE`] for automatic sizing.
    pub chunk_size: usize,
    /// Optional maximum number of emitted records, enforced deterministically in document order.
    pub limit: Option<u64>,
    /// Maximum number of workers to use (`0` uses `executor.parallelism()`).
    pub max_workers: usize,
    /// Byte-level prefiltering policy (defaults to [`PrefilterMode::Strict`]).
    pub prefilter: PrefilterMode<'a>,
}

impl Default for StreamOptions<'_> {
    #[inline]
    fn default() -> Self {
        Self {
            parse: ParseOptions::default(),
            chunk_size: DEFAULT_STREAM_CHUNK_SIZE,
            limit: None,
            max_workers: 0,
            prefilter: PrefilterMode::Strict,
        }
    }
}

/// Summary counters returned by [`process_stream`] and [`validate_stream`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StreamStats {
    /// Number of emitted records accepted within [`StreamOptions::limit`].
    pub emitted: u64,
    /// Number of records bypassed by [`PrefilterMode::RelaxedSkip`] in combined chunks
    /// (may include records past a mid-chunk `limit` cutoff on parallel runs).
    pub skipped_prefilter: u64,
}

/// Per-chunk parser context passed to [`StreamVisitor::visit_record`].
///
/// Calling [`JsonChunkCtx::parse`] reuses per-worker learned object-schema state across repeated
/// records within a delimited chunk without allocating.
pub struct JsonChunkCtx<'a, 'src> {
    gaps: Option<&'a mut MemberGaps>,
    gap_slice: &'src [u8],
    chunk_start: usize,
}

impl<'src> JsonChunkCtx<'_, 'src> {
    /// Parses `rec` (starting at file offset `rec_lo`) into `sink`, reusing learned schema state
    /// when `rec` belongs to the current delimited chunk.
    #[inline]
    pub fn parse<S: DemandSink>(
        &mut self,
        rec: &'src [u8],
        rec_lo: u64,
        sink: &mut S,
        tier: IsaTier,
        opts: ParseOptions,
    ) -> Result<u64, ParseError> {
        if let Some(gaps) = self.gaps.as_deref_mut()
            && let Some(rel_lo) = usize::try_from(rec_lo)
                .ok()
                .and_then(|lo| lo.checked_sub(self.chunk_start))
            && let Some(rel_hi) = rel_lo.checked_add(rec.len())
            && rel_hi <= self.gap_slice.len()
            && core::ptr::eq(self.gap_slice[rel_lo..rel_hi].as_ptr(), rec.as_ptr())
        {
            return parse_with_gaps(self.gap_slice, rel_lo, rel_hi, gaps, sink, tier, opts);
        }
        parse_with_tier(rec, sink, tier, opts)
    }
}

/// Per-chunk visitor for parallel NDJSON, RFC 7464, and concatenated JSON streaming.
///
/// Each claimed chunk gets its own `ChunkAcc` (no cross-thread synchronization during parsing) and
/// may borrow zero-copy `&'src [u8]` slices. Completed chunks are merged into `Output` on the
/// calling thread in strict document order via [`combine_chunk`](Self::combine_chunk). If
/// [`StreamOptions::limit`] falls mid-chunk, [`truncate_chunk`](Self::truncate_chunk) trims the
/// accumulator before combining. On parse error, all valid records preceding the error are
/// combined into `out` before returning `Err`.
pub trait StreamVisitor<'src>: Sync {
    /// Per-chunk accumulator produced on worker threads and merged on the calling thread.
    type ChunkAcc: Send;
    /// Final output owned by the caller (does not need to be `Send`).
    type Output;

    /// Creates an empty accumulator for chunk `chunk_seq` covering `chunk_slice` at `chunk_start`.
    fn new_chunk(
        &self,
        chunk_seq: usize,
        chunk_start: usize,
        chunk_slice: &'src [u8],
    ) -> Self::ChunkAcc;

    /// Parses and visits one record slice `rec` starting at file offset `rec_lo`.
    ///
    /// Returns `Ok((consumed, emitted))` where `consumed` is the byte count consumed from `rec`
    /// (must be `> 0` for [`Framing::Concatenated`]) and `emitted` indicates whether the record
    /// counts toward [`StreamOptions::limit`]. Any returned [`ParseError`] offset is relative to
    /// `rec` and is rebased by `+ rec_lo` by the stream driver.
    fn visit_record(
        &self,
        acc: &mut Self::ChunkAcc,
        ctx: &mut JsonChunkCtx<'_, 'src>,
        rec: &'src [u8],
        rec_lo: u64,
        parse_opts: ParseOptions,
        tier: IsaTier,
    ) -> Result<(u64, bool), ParseError>;

    /// Trims `acc` to keep only its first `keep` emitted records.
    fn truncate_chunk(&self, acc: &mut Self::ChunkAcc, keep: usize);

    /// Merges one completed (and possibly truncated) chunk into `out` in document order.
    fn combine_chunk(&self, out: &mut Self::Output, acc: Self::ChunkAcc);
}

// --- Framing & Prefilter Helpers --------------------------------------------

#[inline]
fn is_all_ws(bytes: &[u8]) -> bool {
    bytes.iter().all(|&b| is_ws(b))
}

/// Fast pre-check for RFC 7464 Section 2.2: a top-level JSON number with no trailing whitespace
/// before `0x1E`/EOF is indistinguishable from a truncated number and must be rejected.
#[inline]
fn looks_like_rfc7464_cut_number(rec: &[u8]) -> bool {
    let Some(&last) = rec.last() else {
        return false;
    };
    if is_ws(last) {
        return false;
    }
    let Some(first_idx) = rec.iter().position(|&b| !is_ws(b)) else {
        return false;
    };
    let first = rec[first_idx];
    if first != b'-' && !first.is_ascii_digit() {
        return false;
    }
    rec[first_idx..]
        .iter()
        .all(|&b| b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E'))
}

#[inline]
fn slice_contains_needle(haystack: &[u8], needle: &[u8], tier: IsaTier) -> bool {
    if needle.is_empty() {
        return true;
    }
    if needle.len() > haystack.len() {
        return false;
    }
    let first = needle[0];
    let limit = haystack.len() - needle.len() + 1;
    let mut pos = 0usize;
    while pos < limit {
        let Some(rel) = memchr_delim_with_tier(&haystack[pos..limit], first, tier) else {
            return false;
        };
        let at = pos + rel;
        if haystack[at..at + needle.len()] == *needle {
            return true;
        }
        pos = at + 1;
    }
    false
}

/// Returns `true` iff `prefilter` allows skipping `rec` without parsing it.
/// Enforces the mandatory backslash-absence gate `!(has_any_needle || has_backslash)`.
#[inline]
fn prefilter_should_skip(rec: &[u8], prefilter: PrefilterMode<'_>, tier: IsaTier) -> bool {
    let PrefilterMode::RelaxedSkip { needles } = prefilter else {
        return false;
    };
    if needles.is_empty() {
        return false;
    }
    if memchr_delim_with_tier(rec, b'\\', tier).is_some() {
        return false;
    }
    !needles
        .iter()
        .any(|needle| slice_contains_needle(rec, needle, tier))
}

#[inline]
fn snap_chunk_end(
    src: &[u8],
    start: usize,
    chunk_size: usize,
    framing: Framing,
    tier: IsaTier,
) -> usize {
    let raw = start.saturating_add(chunk_size);
    if raw >= src.len() {
        return src.len();
    }
    match framing {
        Framing::Ndjson => match memchr_delim_with_tier(&src[raw - 1..], b'\n', tier) {
            Some(rel) => (raw - 1) + rel + 1,
            None => src.len(),
        },
        Framing::Rfc7464 => match memchr_delim_with_tier(&src[raw..], RFC7464_RS, tier) {
            Some(rel) => raw + rel,
            None => src.len(),
        },
        Framing::Concatenated => src.len(),
    }
}

struct ChunkOutcome<A> {
    chunk_seq: usize,
    end_offset: usize,
    acc: A,
    emitted: u64,
    skipped_prefilter: u64,
    trailing_error: Option<ParseError>,
}

struct PrefixTracker {
    done: Vec<Option<(u64, usize)>>,
    next_rel: usize,
    prefix_emitted: u64,
}

impl PrefixTracker {
    fn new(wave_cap: usize) -> Self {
        Self {
            done: alloc::vec![None; wave_cap],
            next_rel: 0,
            prefix_emitted: 0,
        }
    }

    /// Records chunk completion and returns `Some(cutoff_offset)` as soon as the contiguous
    /// completed wave prefix `0..=k` reaches `rem_limit`.
    fn record(
        &mut self,
        rel_seq: usize,
        emitted: u64,
        end_offset: usize,
        rem_limit: u64,
    ) -> Option<usize> {
        if rel_seq < self.done.len() {
            self.done[rel_seq] = Some((emitted, end_offset));
        }
        while let Some(Some((cnt, end_off))) = self.done.get(self.next_rel).copied() {
            self.prefix_emitted = self.prefix_emitted.saturating_add(cnt);
            self.next_rel += 1;
            if self.prefix_emitted >= rem_limit {
                return Some(end_off);
            }
        }
        None
    }
}

struct ChunkConfig<'a> {
    framing: Framing,
    record_opts: ParseOptions,
    limit: Option<u64>,
    prefilter: PrefilterMode<'a>,
    tier: IsaTier,
}

#[allow(clippy::too_many_arguments)]
fn process_delimited_chunk<'src, V: StreamVisitor<'src>>(
    src: &'src [u8],
    chunk_seq: usize,
    chunk_start: usize,
    chunk_end: usize,
    cfg: &ChunkConfig<'_>,
    gaps: &mut MemberGaps,
    cancel: &dyn CancelToken,
    visitor: &V,
) -> ChunkOutcome<V::ChunkAcc> {
    gaps.reset();
    let chunk_slice = &src[chunk_start..chunk_end];
    let mut acc = visitor.new_chunk(chunk_seq, chunk_start, chunk_slice);
    let mut ctx = JsonChunkCtx {
        gaps: Some(gaps),
        gap_slice: chunk_slice,
        chunk_start,
    };
    let mut emitted = 0u64;
    let mut skipped_prefilter = 0u64;
    let mut seen_iters = 0u64;
    let mut trailing_error = None;

    let mut pos = chunk_start;
    let delim = match cfg.framing {
        Framing::Ndjson => b'\n',
        Framing::Rfc7464 => RFC7464_RS,
        Framing::Concatenated => unreachable!("concatenated framing uses serial driver"),
    };

    while pos < chunk_end {
        if (seen_iters & (CANCEL_CHECK_INTERVAL - 1)) == 0 && cancel.is_cancelled() {
            trailing_error = Some(ParseError::new(pos, ParseErrorKind::Cancelled));
            break;
        }
        seen_iters += 1;

        let (rec_start, rec_end, next_pos) = match cfg.framing {
            Framing::Ndjson => {
                match memchr_delim_with_tier(&src[pos..chunk_end], delim, cfg.tier) {
                    Some(rel) => {
                        let nl = pos + rel;
                        let rec_end = if nl > pos && src[nl - 1] == b'\r' {
                            nl - 1
                        } else {
                            nl
                        };
                        (pos, rec_end, nl + 1)
                    }
                    None => (pos, chunk_end, chunk_end),
                }
            }
            Framing::Rfc7464 => {
                // Every RFC 7464 chunk begins on `0x1E` (verified at stream start and by snapping).
                debug_assert_eq!(src[pos], RFC7464_RS);
                let body_start = pos + 1;
                match memchr_delim_with_tier(&src[body_start..chunk_end], delim, cfg.tier) {
                    Some(rel) => (body_start, body_start + rel, body_start + rel),
                    None => (body_start, chunk_end, chunk_end),
                }
            }
            Framing::Concatenated => unreachable!(),
        };
        pos = next_pos;

        let rec = &src[rec_start..rec_end];
        if is_all_ws(rec) {
            continue;
        }
        if prefilter_should_skip(rec, cfg.prefilter, cfg.tier) {
            skipped_prefilter += 1;
            continue;
        }

        // Reject RFC 7464 Section 2.2 cut top-level numbers before invoking `visitor.visit_record`
        // so `acc` is never polluted by a truncated number.
        if cfg.framing == Framing::Rfc7464 && looks_like_rfc7464_cut_number(rec) {
            let mut vs = ValidateSink;
            let err = match parse_with_tier(rec, &mut vs, cfg.tier, cfg.record_opts) {
                Ok(_) => ParseError::new(rec_end, ParseErrorKind::InvalidNumber),
                Err(mut e) => {
                    e.offset = e.offset.saturating_add(rec_start as u64);
                    e
                }
            };
            trailing_error = Some(err);
            break;
        }

        match visitor.visit_record(
            &mut acc,
            &mut ctx,
            rec,
            rec_start as u64,
            cfg.record_opts,
            cfg.tier,
        ) {
            Ok((_consumed, did_emit)) => {
                if did_emit {
                    emitted += 1;
                    if let Some(lim) = cfg.limit
                        && emitted >= lim
                    {
                        break;
                    }
                }
            }
            Err(mut e) => {
                e.offset = e.offset.saturating_add(rec_start as u64);
                trailing_error = Some(e);
                break;
            }
        }
    }

    ChunkOutcome {
        chunk_seq,
        end_offset: chunk_end,
        acc,
        emitted,
        skipped_prefilter,
        trailing_error,
    }
}

fn process_concatenated<'src, V: StreamVisitor<'src>>(
    src: &'src [u8],
    start_off: usize,
    opts: StreamOptions<'_>,
    tier: IsaTier,
    cancel: &dyn CancelToken,
    visitor: &V,
    out: &mut V::Output,
) -> Result<StreamStats, ParseError> {
    let mut acc = visitor.new_chunk(0, start_off, &src[start_off..]);
    let mut ctx = JsonChunkCtx {
        gaps: None,
        gap_slice: &[],
        chunk_start: 0,
    };
    let mut emitted = 0u64;
    let mut iters = 0u64;
    let mut pos = start_off;
    let rec_opts = ParseOptions {
        max_depth: opts.parse.max_depth,
        allow_bom: false,
        allow_trailing: true,
    };

    while pos < src.len() {
        while pos < src.len() && is_ws(src[pos]) {
            pos += 1;
        }
        if pos >= src.len() {
            break;
        }
        if (iters & (CANCEL_CHECK_INTERVAL - 1)) == 0 && cancel.is_cancelled() {
            visitor.combine_chunk(out, acc);
            return Err(ParseError::new(pos, ParseErrorKind::Cancelled));
        }
        iters += 1;

        match visitor.visit_record(&mut acc, &mut ctx, &src[pos..], pos as u64, rec_opts, tier) {
            Ok((consumed, did_emit)) => {
                let Ok(step) = usize::try_from(consumed) else {
                    visitor.combine_chunk(out, acc);
                    return Err(ParseError::new(pos, ParseErrorKind::UnexpectedByte));
                };
                if step == 0 || step > src.len() - pos {
                    visitor.combine_chunk(out, acc);
                    return Err(ParseError::new(pos, ParseErrorKind::UnexpectedByte));
                }
                pos += step;
                if did_emit {
                    emitted += 1;
                    if let Some(lim) = opts.limit
                        && emitted >= lim
                    {
                        break;
                    }
                }
            }
            Err(mut e) => {
                visitor.combine_chunk(out, acc);
                e.offset = e.offset.saturating_add(pos as u64);
                return Err(e);
            }
        }
    }

    visitor.combine_chunk(out, acc);
    Ok(StreamStats {
        emitted,
        skipped_prefilter: 0,
    })
}

struct DelimitedConfig<'a> {
    framing: Framing,
    start_off: usize,
    opts: StreamOptions<'a>,
    tier: IsaTier,
    fast_ndjson_validate: bool,
}

/// Shared bounded-wave lock-free parallel driver for delimited framings (`Ndjson`, `Rfc7464`).
/// Pre-cuts each wave's chunk boundaries upfront so workers claim chunks via `AtomicUsize::fetch_add`
/// with zero cursor-lock contention while preserving strict earliest-error and `limit` ordering.
fn run_delimited_stream<A, R, C>(
    src: &[u8],
    cfg: &DelimitedConfig<'_>,
    executor: &dyn Executor,
    cancel: &dyn CancelToken,
    run_chunk: R,
    mut combine: C,
) -> Result<StreamStats, ParseError>
where
    A: Send,
    R: Fn(usize, usize, usize, Option<u64>, &mut MemberGaps, &mut usize) -> ChunkOutcome<A> + Sync,
    C: FnMut(A, Option<usize>),
{
    let base_chunk_size = cfg.opts.chunk_size.max(1);
    let avail_workers = executor.parallelism().max(1);
    let req_workers = if cfg.opts.max_workers == 0 {
        avail_workers
    } else {
        cfg.opts.max_workers.min(avail_workers).max(1)
    };
    let fine_steal = cfg.fast_ndjson_validate && cfg.opts.limit.is_none();
    let chunk_size = if req_workers > 1 && base_chunk_size == DEFAULT_STREAM_CHUNK_SIZE {
        let remaining = src.len().saturating_sub(cfg.start_off);
        let divisor = if fine_steal {
            req_workers.saturating_mul(UNBOUNDED_VALIDATE_CHUNKS_PER_WORKER)
        } else if cfg.opts.limit.is_some() {
            req_workers.saturating_mul(2)
        } else {
            req_workers
        };
        remaining
            .div_ceil(divisor)
            .clamp(64 * 1024, base_chunk_size)
    } else {
        base_chunk_size
    };

    let mut stats = StreamStats::default();
    let mut covered_end = cfg.start_off;

    let mut apply_outcome = |chunk: ChunkOutcome<A>,
                             stats: &mut StreamStats,
                             covered_end: &mut usize|
     -> Option<Result<StreamStats, ParseError>> {
        if let Some(lim) = cfg.opts.limit {
            let rem = lim.saturating_sub(stats.emitted);
            if chunk.emitted >= rem {
                let keep = (chunk.emitted > rem).then_some(rem as usize);
                stats.emitted += rem;
                stats.skipped_prefilter += chunk.skipped_prefilter;
                combine(chunk.acc, keep);
                return Some(Ok(*stats));
            }
        }
        stats.emitted += chunk.emitted;
        stats.skipped_prefilter += chunk.skipped_prefilter;
        *covered_end = chunk.end_offset;
        combine(chunk.acc, None);
        chunk.trailing_error.map(Err)
    };

    // Single-worker fast path: zero lock/atomic overhead when 1 worker or input fits in one chunk.
    if req_workers == 1 || src.len().saturating_sub(cfg.start_off) <= chunk_size {
        let mut gaps = MemberGaps::new();
        let mut prev_end = cfg.start_off;
        let mut pos = cfg.start_off;
        let mut seq = 0usize;
        while pos < src.len() {
            if cancel.is_cancelled() {
                return Err(ParseError::new(pos, ParseErrorKind::Cancelled));
            }
            let end = if cfg.fast_ndjson_validate && req_workers == 1 {
                src.len()
            } else {
                snap_chunk_end(src, pos, chunk_size, cfg.framing, cfg.tier)
            };
            let rem = cfg.opts.limit.map(|lim| lim.saturating_sub(stats.emitted));
            let outcome = run_chunk(seq, pos, end, rem, &mut gaps, &mut prev_end);
            if let Some(res) = apply_outcome(outcome, &mut stats, &mut covered_end) {
                return res;
            }
            pos = end;
            seq += 1;
        }
        return Ok(stats);
    }

    let chunks_per_worker = if fine_steal {
        UNBOUNDED_VALIDATE_CHUNKS_PER_WORKER
    } else {
        WAVE_CHUNKS_PER_WORKER
    };
    let wave_cap = req_workers.saturating_mul(chunks_per_worker).max(4);
    let mut wave_start = cfg.start_off;
    let mut wave_seq = 0usize;
    let mut wave_spans: Vec<(usize, usize)> = Vec::with_capacity(wave_cap);

    while wave_start < src.len() {
        if cancel.is_cancelled() {
            return Err(ParseError::new(covered_end, ParseErrorKind::Cancelled));
        }
        let rem_limit = cfg.opts.limit.map(|lim| lim.saturating_sub(stats.emitted));
        wave_spans.clear();
        let mut cut_pos = wave_start;
        while cut_pos < src.len() && wave_spans.len() < wave_cap {
            let cut_end = snap_chunk_end(src, cut_pos, chunk_size, cfg.framing, cfg.tier);
            wave_spans.push((cut_pos, cut_end));
            cut_pos = cut_end;
        }
        let next_start = cut_pos;
        let num_chunks = wave_spans.len();
        let next_idx = AtomicUsize::new(0);
        let stop_offset = AtomicUsize::new(usize::MAX);
        let prefix = rem_limit.map(|_| SyncLock::new(PrefixTracker::new(num_chunks)));
        let completed = SyncLock::new(Vec::with_capacity(num_chunks));
        let spans = wave_spans.as_slice();
        let active = req_workers.min(num_chunks);

        executor.run_parallel(active, &|_worker_id, _active_workers| {
            let mut gaps = MemberGaps::new();
            let mut prev_end = wave_start;
            let mut local = Vec::with_capacity(chunks_per_worker);
            loop {
                if cancel.is_cancelled() {
                    break;
                }
                let rel = next_idx.fetch_add(1, Ordering::Relaxed);
                if rel >= num_chunks {
                    break;
                }
                let (c_start, c_end) = spans[rel];
                if c_start >= stop_offset.load(Ordering::Relaxed) {
                    break;
                }
                let outcome = run_chunk(
                    wave_seq + rel,
                    c_start,
                    c_end,
                    rem_limit,
                    &mut gaps,
                    &mut prev_end,
                );
                if let Some(err) = outcome.trailing_error {
                    stop_offset.fetch_min(
                        usize::try_from(err.offset).unwrap_or(c_end),
                        Ordering::Relaxed,
                    );
                } else if let Some(rem_lim) = rem_limit {
                    if outcome.emitted >= rem_lim {
                        stop_offset.fetch_min(c_end, Ordering::Relaxed);
                    } else if let Some(ref tracker) = prefix
                        && let Some(cutoff) =
                            tracker.with(|t| t.record(rel, outcome.emitted, c_end, rem_lim))
                    {
                        stop_offset.fetch_min(cutoff, Ordering::Relaxed);
                    }
                }
                local.push(outcome);
            }
            if !local.is_empty() {
                completed.with(|all| all.extend(local));
            }
        });

        let mut chunks = completed.into_inner();
        if chunks.is_empty() {
            return Err(ParseError::new(covered_end, ParseErrorKind::Cancelled));
        }
        chunks.sort_unstable_by_key(|c| c.chunk_seq);

        for chunk in chunks {
            if let Some(res) = apply_outcome(chunk, &mut stats, &mut covered_end) {
                return res;
            }
        }
        if covered_end < next_start {
            return Err(ParseError::new(covered_end, ParseErrorKind::Cancelled));
        }
        wave_start = next_start;
        wave_seq += num_chunks;
    }

    Ok(stats)
}

#[inline]
fn stream_start_offset(
    src: &[u8],
    framing: Framing,
    opts: StreamOptions<'_>,
    cancel: &dyn CancelToken,
) -> Result<Option<usize>, ParseError> {
    if opts.limit == Some(0) {
        return Ok(None);
    }
    let mut start_off = if opts.parse.allow_bom && src.starts_with(&[0xEF, 0xBB, 0xBF]) {
        3
    } else {
        0
    };
    if start_off >= src.len() {
        return Ok(None);
    }
    if cancel.is_cancelled() {
        return Err(ParseError::new(start_off, ParseErrorKind::Cancelled));
    }
    if framing == Framing::Rfc7464 {
        while start_off < src.len() && is_ws(src[start_off]) {
            start_off += 1;
        }
        if start_off >= src.len() {
            return Ok(None);
        }
        if src[start_off] != RFC7464_RS {
            return Err(ParseError::new(start_off, ParseErrorKind::UnexpectedByte));
        }
    }
    Ok(Some(start_off))
}

#[inline]
fn per_record_parse_options(opts: StreamOptions<'_>) -> ParseOptions {
    ParseOptions {
        max_depth: opts.parse.max_depth,
        allow_bom: false,
        allow_trailing: false,
    }
}

/// Processes a framed JSON stream using an explicit [`IsaTier`].
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn process_stream_with_tier<'src, V: StreamVisitor<'src>>(
    src: &'src [u8],
    framing: Framing,
    opts: StreamOptions<'_>,
    tier: IsaTier,
    executor: &dyn Executor,
    cancel: &dyn CancelToken,
    visitor: &V,
    out: &mut V::Output,
) -> Result<StreamStats, ParseError> {
    let tier = tier.clamp_supported();
    let Some(start_off) = stream_start_offset(src, framing, opts, cancel)? else {
        return Ok(StreamStats::default());
    };
    if framing == Framing::Concatenated {
        return process_concatenated(src, start_off, opts, tier, cancel, visitor, out);
    }
    let record_opts = per_record_parse_options(opts);
    let cfg = DelimitedConfig {
        framing,
        start_off,
        opts,
        tier,
        fast_ndjson_validate: false,
    };
    run_delimited_stream(
        src,
        &cfg,
        executor,
        cancel,
        |chunk_seq, c_start, c_end, limit, gaps, _prev_end| {
            let chunk_cfg = ChunkConfig {
                framing,
                record_opts,
                limit,
                prefilter: opts.prefilter,
                tier,
            };
            process_delimited_chunk(
                src, chunk_seq, c_start, c_end, &chunk_cfg, gaps, cancel, visitor,
            )
        },
        |mut acc, keep| {
            if let Some(n) = keep {
                visitor.truncate_chunk(&mut acc, n);
            }
            visitor.combine_chunk(out, acc);
        },
    )
}

/// Processes a framed JSON stream (`Ndjson`, `Rfc7464`, or `Concatenated`) via `visitor`.
///
/// For [`Framing::Ndjson`] and [`Framing::Rfc7464`], chunks execute in parallel across `executor`
/// and merge into `out` in strict document order with deterministic earliest-error and `limit`
/// behavior.
#[inline]
pub fn process_stream<'src, V: StreamVisitor<'src>>(
    src: &'src [u8],
    framing: Framing,
    opts: StreamOptions<'_>,
    executor: &dyn Executor,
    cancel: &dyn CancelToken,
    visitor: &V,
    out: &mut V::Output,
) -> Result<StreamStats, ParseError> {
    process_stream_with_tier(
        src,
        framing,
        opts,
        detect_tier(),
        executor,
        cancel,
        visitor,
        out,
    )
}

struct ValidateVisitor;

impl<'src> StreamVisitor<'src> for ValidateVisitor {
    type ChunkAcc = ();
    type Output = ();

    #[inline]
    fn new_chunk(&self, _chunk_seq: usize, _chunk_start: usize, _chunk_slice: &'src [u8]) {}

    #[inline]
    fn visit_record(
        &self,
        _acc: &mut (),
        ctx: &mut JsonChunkCtx<'_, 'src>,
        rec: &'src [u8],
        rec_lo: u64,
        parse_opts: ParseOptions,
        tier: IsaTier,
    ) -> Result<(u64, bool), ParseError> {
        let mut sink = ValidateSink;
        let consumed = ctx.parse(rec, rec_lo, &mut sink, tier, parse_opts)?;
        Ok((consumed, true))
    }

    #[inline]
    fn truncate_chunk(&self, _acc: &mut (), _keep: usize) {}

    #[inline]
    fn combine_chunk(&self, _out: &mut (), _acc: ()) {}
}

/// Validates an NDJSON, RFC 7464, or concatenated JSON stream using an explicit [`IsaTier`].
#[doc(hidden)]
#[inline]
pub fn validate_stream_with_tier(
    src: &[u8],
    framing: Framing,
    opts: StreamOptions<'_>,
    tier: IsaTier,
    executor: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<StreamStats, ParseError> {
    let no_prefilter = matches!(
        opts.prefilter,
        PrefilterMode::Strict | PrefilterMode::RelaxedSkip { needles: &[] }
    );
    if framing == Framing::Ndjson && no_prefilter {
        let tier = tier.clamp_supported();
        let Some(start_off) = stream_start_offset(src, framing, opts, cancel)? else {
            return Ok(StreamStats::default());
        };
        let record_opts = per_record_parse_options(opts);
        let cfg = DelimitedConfig {
            framing: Framing::Ndjson,
            start_off,
            opts,
            tier,
            fast_ndjson_validate: true,
        };
        return run_delimited_stream(
            src,
            &cfg,
            executor,
            cancel,
            |chunk_seq, c_start, c_end, limit, gaps, prev_end| {
                // `GapSlot` stores 32-bit offsets from `gap_base`, so inputs <= 4 GiB share one
                // `src` base across chunks (keeping learned gaps warm), while > 4 GiB inputs
                // rebase `gap_base` to each chunk slice.
                let (emitted, trailing_error) = if src.len() <= u32::MAX as usize {
                    gaps.prepare_chunk(*prev_end, c_start);
                    *prev_end = c_end;
                    validate_ndjson_chunk(
                        src,
                        c_start..c_end,
                        0,
                        gaps,
                        tier,
                        record_opts,
                        limit,
                        cancel,
                    )
                } else {
                    gaps.reset();
                    validate_ndjson_chunk(
                        &src[c_start..c_end],
                        0..(c_end - c_start),
                        c_start,
                        gaps,
                        tier,
                        record_opts,
                        limit,
                        cancel,
                    )
                };
                ChunkOutcome {
                    chunk_seq,
                    end_offset: c_end,
                    acc: (),
                    emitted,
                    skipped_prefilter: 0,
                    trailing_error,
                }
            },
            |_acc, _keep| {},
        );
    }
    let mut out = ();
    process_stream_with_tier(
        src,
        framing,
        opts,
        tier,
        executor,
        cancel,
        &ValidateVisitor,
        &mut out,
    )
}

/// Validates an NDJSON, RFC 7464, or concatenated JSON stream according to strict RFC 8259.
///
/// Uses `executor` for parallel chunk validation on [`Framing::Ndjson`] and [`Framing::Rfc7464`],
/// returning the earliest error in document order if any record is invalid.
#[inline]
pub fn validate_stream(
    src: &[u8],
    framing: Framing,
    opts: StreamOptions<'_>,
    executor: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<StreamStats, ParseError> {
    validate_stream_with_tier(src, framing, opts, detect_tier(), executor, cancel)
}
