//! Parallel single-document strict RFC 8259 JSON validation and flat-tape construction.
//!
//! Uses deterministic two-phase algebraic chunking built on the reusable `host::parallel`
//! scheduler and `model::parallel` direct-to-tape buffer:
//! - Small inputs (`< 256 KiB`), narrow pools (`< 3` workers), and `allow_trailing` automatically
//!   run on the single-pass parser with zero overhead.
//! - Larger inputs run Phase 1A (parallel 64 B SIMD structural classification + UTF-8 + dual
//!   1-slot node counting), Phase 1B (`O(K)` exact prefix resolution & tape pre-sizing),
//!   Phase 2A (parallel token validation, local container folding & direct-to-tape writes),
//!   and Phase 2B (`O(K)` 10-state PDA reconciliation & cross-chunk patching).

mod boundary;
mod phase2a;
mod phase2b;

use alloc::vec::Vec;
use core::mem::MaybeUninit;
use core::ops::Range;

use crate::formats::json::common::{ParseOptions, is_ws};
use crate::formats::json::parser::{build_with_tier, validate_with_tier};
use crate::host::parallel::{DisjointBuf, parallel_chunks};
use crate::host::{CancelToken, Executor};
use crate::kern::json::{
    BlockMasks, ChunkSummary, SUM_ALL_DIGITS, SUM_ALL_SCALAR, SUM_ENDS_SCALAR_0, SUM_ENDS_SCALAR_1,
    SUM_HAS_BS_OR_CTRL, SUM_KL_UTF8_ERR, SUM_QUOTE_PARITY_0, SUM_STARTS_SCALAR_0,
    scan_parallel_chunk_with_tier,
};
use crate::kern::{IsaTier, detect_tier};
use crate::model::parallel::{DepthPeak, ParallelTapeBuf};
use crate::model::{ChildCount, ParseError, ParseErrorKind, TreeTape};

use boundary::NumDfaState;
use phase2a::process_chunk_phase2;
use phase2b::Phase2bState;

/// Minimum document size (256 KiB) for automatic two-phase parallel single-document JSON dispatch.
const PAR_MIN_BYTES: usize = 256 * 1024;

/// Minimum worker count (`Executor::parallelism()`) for automatic two-phase single-document JSON
/// dispatch. Below 3 threads the two-phase instruction overhead outweighs thread scaling.
const PAR_MIN_THREADS: usize = 3;

/// Maximum chunk size (256 MiB), keeping all chunk-relative offsets (`u32`) and signed depth
/// deltas (`i32`) safely bounded even on multi-gigabyte inputs.
const MAX_CHUNK_SIZE: usize = 256 * 1024 * 1024;

/// Chooses a chunk size balancing L1D/L2 locality with dynamic work-stealing across `workers`
/// heterogeneous cores (~4 chunks per worker, clamped to `[16 KiB, 64 KiB]`).
#[inline]
#[must_use]
const fn default_chunk_size(len: usize, workers: usize) -> usize {
    let w = if workers == 0 { 1 } else { workers };
    let target = len / (w * 4);
    if target < 16 * 1024 {
        16 * 1024
    } else if target > 64 * 1024 {
        64 * 1024
    } else {
        target.next_multiple_of(4096)
    }
}

/// 64-byte-block-aligned chunk geometry for the two-phase parallel JSON parser.
#[derive(Debug, Clone, Copy)]
struct ChunkPartition {
    doc_start: usize,
    chunk_size: usize,
    num_chunks: usize,
    blocks_per_full_chunk: usize,
    total_blocks: usize,
}

impl ChunkPartition {
    /// Partitions `src_len - doc_start` bytes into 64-byte-aligned chunks clamped safely to
    /// `[64, MAX_CHUNK_SIZE]` and capped to `payload_len` (rounded up to 64 B) so oversized
    /// `chunk_size` arguments never overflow or over-allocate metadata buffers.
    #[inline]
    #[must_use]
    fn new(src_len: usize, doc_start: usize, chunk_size: usize) -> Self {
        let payload_len = src_len - doc_start;
        let max_useful = payload_len.clamp(64, MAX_CHUNK_SIZE);
        let csize = chunk_size
            .clamp(64, MAX_CHUNK_SIZE)
            .min(max_useful)
            .next_multiple_of(64);
        let num_chunks = payload_len.div_ceil(csize);
        let blocks_per_full_chunk = csize / 64;
        let total_blocks = payload_len.div_ceil(64);
        Self {
            doc_start,
            chunk_size: csize,
            num_chunks,
            blocks_per_full_chunk,
            total_blocks,
        }
    }

    /// Returns `(chunk_start, chunk_end)` byte offsets in `src` for chunk `c`.
    #[inline(always)]
    #[must_use]
    const fn bounds(&self, c: usize, src_len: usize) -> (usize, usize) {
        let cs = self.doc_start + c * self.chunk_size;
        let ce = cs.saturating_add(self.chunk_size);
        let ce = if ce < src_len { ce } else { src_len };
        (cs, ce)
    }
}

/// Default wave byte budget for `validate_parallel` (`32 MiB` input -> `<= 16 MiB` `BlockMasks`),
/// keeping peak scratch heap bounded even on multi-gigabyte documents.
const VAL_WAVE_BYTES: usize = 32 << 20;

/// Lightweight inline-first buffer (`no_std + alloc`, zero heap allocation up to `N` elements).
enum SmallBuf<T: Copy, const N: usize> {
    Inline { len: u8, buf: [MaybeUninit<T>; N] },
    Heap(Vec<T>),
}

impl<T: Copy, const N: usize> SmallBuf<T, N> {
    #[inline(always)]
    const fn new() -> Self {
        const { assert!(N <= u8::MAX as usize) };
        Self::Inline {
            len: 0,
            buf: [const { MaybeUninit::uninit() }; N],
        }
    }

    #[inline(always)]
    fn clear(&mut self) {
        match self {
            Self::Inline { len, .. } => *len = 0,
            Self::Heap(v) => v.clear(),
        }
    }

    #[inline(always)]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Inline { len, buf } => {
                // SAFETY: `0..*len` were initialized via `try_push`, and `T: Copy`.
                unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<T>(), *len as usize) }
            }
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline(always)]
    fn try_push(&mut self, val: T) -> bool {
        match self {
            Self::Inline { len, buf } if (*len as usize) < N => {
                let idx = *len as usize;
                // SAFETY: Checked `idx < N`.
                unsafe {
                    buf.get_unchecked_mut(idx).write(val);
                }
                *len = (idx + 1) as u8;
                true
            }
            _ => self.push_spill_or_heap(val),
        }
    }

    #[cold]
    #[inline(never)]
    fn push_spill_or_heap(&mut self, val: T) -> bool {
        match self {
            Self::Inline { len, buf } => {
                let cur = *len as usize;
                let mut v = Vec::new();
                if v.try_reserve(cur.saturating_mul(2).max(16)).is_err() {
                    return false;
                }
                // SAFETY: `0..cur` were initialized via `try_push`, and `T: Copy`.
                let slice = unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<T>(), cur) };
                v.extend_from_slice(slice);
                v.push(val);
                *self = Self::Heap(v);
                true
            }
            Self::Heap(v) => {
                if v.try_reserve(1).is_err() {
                    return false;
                }
                v.push(val);
                true
            }
        }
    }
}

/// 10-state strict RFC 8259 pushdown automaton state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum PdaState {
    RootStart = 0,
    RootAfterVal = 1,
    ObjStart = 2,
    ObjAfterKey = 3,
    ObjAfterColon = 4,
    ObjAfterVal = 5,
    ObjAfterComma = 6,
    ArrStart = 7,
    ArrAfterVal = 8,
    ArrAfterComma = 9,
}

impl PdaState {
    #[inline(always)]
    const fn can_start_value(self) -> bool {
        matches!(
            self,
            Self::RootStart | Self::ObjAfterColon | Self::ArrStart | Self::ArrAfterComma
        )
    }

    #[inline(always)]
    const fn can_start_str(self) -> bool {
        self.can_start_value() || matches!(self, Self::ObjStart | Self::ObjAfterComma)
    }

    #[inline(always)]
    const fn can_close(self, is_obj: bool) -> bool {
        if is_obj {
            matches!(self, Self::ObjStart | Self::ObjAfterVal)
        } else {
            matches!(self, Self::ArrStart | Self::ArrAfterVal)
        }
    }
}

/// Resolved Phase 1B plan for a single chunk `c`.
#[derive(Clone, Copy, Debug)]
struct ChunkPlan {
    pub start: usize,
    pub end: usize,
    pub block_base: usize,
    pub bs_ctrl_word_base: usize,
    pub num_blocks: usize,
    pub tape_base: u32,
    pub node_count: u32,
    pub next_quote_after: usize,
    pub prev_quote_before: usize,
    pub esc_in: u8,
    pub str_in: bool,
    pub str_out: bool,
    pub prev_ends_scalar: bool,
    pub check_utf8: bool,
    pub has_bs_or_ctrl: bool,
    pub all_scalar: bool,
    pub all_digits: bool,
}

/// Outer-skeleton event emitted by Phase 2A for Phase 2B cross-chunk reconciliation.
#[derive(Clone, Copy, Debug)]
enum SkelEvent {
    Val {
        pos: usize,
        end: usize,
    },
    Str {
        open_pos: usize,
        end: usize,
        node_idx: u32,
    },
    Colon {
        pos: usize,
    },
    Comma {
        pos: usize,
    },
    UnmatchedCloseRun {
        pos: usize,
        count: u32,
        is_obj: bool,
        cur_node_idx: u32,
    },
    UnmatchedOpen {
        pos: usize,
        is_obj: bool,
        node_idx: u32,
        local_children: u32,
        from_depth_zero: bool,
    },
    /// Run-length-compressed consecutive `[` opens (byte offsets `pos + 0..count`, node indices
    /// `node_idx + 0..count`, `local_children = 1` for `0..count - 1` and `tail_children` for last).
    UnmatchedOpenRun {
        pos: usize,
        count: u32,
        node_idx: u32,
        tail_children: u32,
        from_depth_zero: bool,
    },
    FoldedRun {
        add_children: u32,
        end_state: PdaState,
    },
    SetState {
        state: PdaState,
    },
    StrErr {
        open_pos: usize,
        err_pos: usize,
        kind: ParseErrorKind,
    },
    ScalarErr {
        start_pos: usize,
        err_pos: usize,
        kind: ParseErrorKind,
    },
    StrUnclosed {
        open_pos: usize,
        is_locked: bool,
    },
    OpenContainerErr {
        open_pos: usize,
        err_pos: usize,
        kind: ParseErrorKind,
    },
    LocalErr {
        err_pos: usize,
        kind: ParseErrorKind,
    },
    GiantNumStart {
        start_pos: usize,
        node_idx: u32,
        dfa_state: NumDfaState,
        has_fe: bool,
        is_locked: bool,
    },
}

/// Per-chunk output produced by Phase 2A and reconciled serially by Phase 2B.
struct ChunkResult {
    pub skeleton: SmallBuf<SkelEvent, 16>,
    pub depth_peaks: SmallBuf<DepthPeak, 8>,
    pub local_counts: Vec<ChildCount>,
    pub head_str_err: Option<ParseError>,
    pub head_str_close_pos: usize,
    pub head_str_flags: u8,
    pub tail_str_node: Option<(u32, u8)>,
    pub written_nodes: u32,
    pub oom: bool,
}

impl Default for ChunkResult {
    #[inline]
    fn default() -> Self {
        Self {
            skeleton: SmallBuf::new(),
            depth_peaks: SmallBuf::new(),
            local_counts: Vec::new(),
            head_str_err: None,
            head_str_close_pos: usize::MAX,
            head_str_flags: 0,
            tail_str_node: None,
            written_nodes: 0,
            oom: false,
        }
    }
}

impl ChunkResult {
    #[inline]
    pub(super) fn reset(&mut self) {
        self.skeleton.clear();
        self.depth_peaks.clear();
        self.local_counts.clear();
        self.head_str_err = None;
        self.head_str_close_pos = usize::MAX;
        self.head_str_flags = 0;
        self.tail_str_node = None;
        self.written_nodes = 0;
        self.oom = false;
    }

    #[inline(always)]
    pub(super) fn push_skel(&mut self, ev: SkelEvent) -> bool {
        if !self.skeleton.try_push(ev) {
            self.oom = true;
            return false;
        }
        true
    }

    #[inline(always)]
    pub(super) fn push_peak(&mut self, pk: DepthPeak) -> bool {
        if !self.depth_peaks.try_push(pk) {
            self.oom = true;
            return false;
        }
        true
    }
}

/// Validates a single RFC 8259 JSON document in parallel across [`Executor`] `exec` with
/// cooperative [`CancelToken`] `cancel` and [`ParseOptions`] `opts`.
///
/// Produces the exact same [`ParseError`] byte offset and [`ParseErrorKind`] as
/// [`validate_with_options`](super::validate_with_options). Inputs smaller than `256 KiB`,
/// executors with `parallelism() < 3`, and `opts.allow_trailing == true` automatically fall back
/// to the single-pass parser.
///
/// # Errors
/// Returns [`ParseError`] on any RFC 8259 syntax/UTF-8 violation, depth overflow, cancellation
/// ([`ParseErrorKind::Cancelled`]), or allocation failure ([`ParseErrorKind::OutOfMemory`]).
pub fn validate_parallel(
    src: &[u8],
    opts: ParseOptions,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<(), ParseError> {
    if cancel.is_cancelled() {
        return Err(ParseError::new(0, ParseErrorKind::Cancelled));
    }
    let tier = detect_tier();
    if opts.allow_trailing || src.len() < PAR_MIN_BYTES || exec.parallelism() < PAR_MIN_THREADS {
        return validate_with_tier(src, tier, opts);
    }
    let csize = default_chunk_size(src.len(), exec.parallelism());
    par_core::<false>(src, opts, exec, cancel, tier, csize, VAL_WAVE_BYTES).map(|_| ())
}

/// Builds a zero-copy [`TreeTape`] for a single RFC 8259 JSON document in parallel across
/// [`Executor`] `exec` with cooperative [`CancelToken`] `cancel` and [`ParseOptions`] `opts`.
///
/// Produces a bit-for-bit identical [`TreeTape`] (and identical [`ParseError`] on invalid input)
/// to [`build_with_options`](super::build_with_options). Inputs smaller than `256 KiB`,
/// executors with `parallelism() < 3`, and `opts.allow_trailing == true` automatically fall back
/// to the single-pass builder.
///
/// # Errors
/// Returns [`ParseError`] on any RFC 8259 syntax/UTF-8 violation, depth/node-limit overflow
/// ([`ParseErrorKind::NodeLimitExceeded`]), cancellation ([`ParseErrorKind::Cancelled`]), or
/// allocation failure ([`ParseErrorKind::OutOfMemory`]).
pub fn build_parallel<'src>(
    src: &'src [u8],
    opts: ParseOptions,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
) -> Result<TreeTape<'src>, ParseError> {
    if cancel.is_cancelled() {
        return Err(ParseError::new(0, ParseErrorKind::Cancelled));
    }
    let tier = detect_tier();
    if opts.allow_trailing || src.len() < PAR_MIN_BYTES || exec.parallelism() < PAR_MIN_THREADS {
        return build_with_tier(src, tier, opts);
    }
    let csize = default_chunk_size(src.len(), exec.parallelism());
    par_core::<true>(src, opts, exec, cancel, tier, csize, usize::MAX).map(|opt| opt.unwrap())
}

/// Unconditionally runs parallel single-document validation with an explicit [`IsaTier`] and
/// `chunk_size` (for differential testing and crossover benchmarks).
#[doc(hidden)]
pub fn validate_parallel_with_tier_and_chunk(
    src: &[u8],
    opts: ParseOptions,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    tier: IsaTier,
    chunk_size: usize,
) -> Result<(), ParseError> {
    validate_parallel_with_tier_chunk_and_wave(
        src,
        opts,
        exec,
        cancel,
        tier,
        chunk_size,
        VAL_WAVE_BYTES,
    )
}

/// Unconditionally runs parallel single-document validation with explicit [`IsaTier`],
/// `chunk_size`, and `wave_bytes` budget (for multi-wave boundary differential testing).
#[doc(hidden)]
pub fn validate_parallel_with_tier_chunk_and_wave(
    src: &[u8],
    opts: ParseOptions,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    tier: IsaTier,
    chunk_size: usize,
    wave_bytes: usize,
) -> Result<(), ParseError> {
    if cancel.is_cancelled() {
        return Err(ParseError::new(0, ParseErrorKind::Cancelled));
    }
    if opts.allow_trailing {
        return validate_with_tier(src, tier, opts);
    }
    par_core::<false>(
        src,
        opts,
        exec,
        cancel,
        tier.clamp_supported(),
        chunk_size,
        wave_bytes,
    )
    .map(|_| ())
}

/// Unconditionally runs parallel single-document tape building with an explicit [`IsaTier`] and
/// `chunk_size` (for differential testing and crossover benchmarks).
#[doc(hidden)]
pub fn build_parallel_with_tier_and_chunk<'src>(
    src: &'src [u8],
    opts: ParseOptions,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    tier: IsaTier,
    chunk_size: usize,
) -> Result<TreeTape<'src>, ParseError> {
    if cancel.is_cancelled() {
        return Err(ParseError::new(0, ParseErrorKind::Cancelled));
    }
    if opts.allow_trailing {
        return build_with_tier(src, tier, opts);
    }
    par_core::<true>(
        src,
        opts,
        exec,
        cancel,
        tier.clamp_supported(),
        chunk_size,
        usize::MAX,
    )
    .map(|opt| opt.unwrap())
}

/// Splits a top-level JSON array (`[elem_0, elem_1, ...]`) into contiguous element-aligned byte
/// ranges of approximately `target_chunk_bytes` each using SIMD structural masks.
///
/// Each returned `Range<usize>` covers one or more complete top-level elements separated by `,`
/// (with no leading `[` or `,` and no trailing `,` or `]`), allowing `DemandSink` or
/// `ColumnarProjectSink` workers to process multi-GB root JSON arrays in parallel.
///
/// Returns:
/// - `Some(vec![])` for a valid empty root array (`[]`, optional BOM/whitespace).
/// - `Some(ranges)` for a non-empty root array with matched closing `]` and no trailing tokens.
/// - `None` if `src` is not a root JSON array, is unclosed, has mismatched root brackets, has a
///   leading/double/trailing comma at depth 1, or has trailing non-whitespace bytes after `]`.
#[must_use]
pub fn split_root_array_ranges(src: &[u8], target_chunk_bytes: usize) -> Option<Vec<Range<usize>>> {
    let doc_start = if src.starts_with(&[0xEF, 0xBB, 0xBF]) {
        3
    } else {
        0
    };
    let mut pos = doc_start;
    while pos < src.len() && is_ws(src[pos]) {
        pos += 1;
    }
    if pos >= src.len() || src[pos] != b'[' {
        return None;
    }
    pos += 1;
    while pos < src.len() && is_ws(src[pos]) {
        pos += 1;
    }
    if pos >= src.len() {
        return None;
    }
    if src[pos] == b']' {
        if src[pos + 1..].iter().all(|&b| is_ws(b)) {
            return Some(Vec::new());
        }
        return None;
    }

    const WIN_BLOCKS: usize = 64;
    const WIN_BYTES: usize = WIN_BLOCKS * 64;

    let tier = detect_tier().clamp_supported();
    let eff_target = target_chunk_bytes.max(1);
    let mut masks = [const { MaybeUninit::<BlockMasks>::uninit() }; WIN_BLOCKS];
    let mut bs_ctrl = [0u64; 1];

    let mut ranges = Vec::new();
    let mut depth = 1usize;
    let mut chunk_start = pos;
    let mut need_chunk_start = true;
    let mut expect_elem = true;
    let mut win_start = pos;
    let mut esc_in = 0u64;
    let mut win_in_str = false;

    while win_start < src.len() {
        let win_end = (win_start + WIN_BYTES).min(src.len());
        let win_len = win_end - win_start;
        let n_blk = win_len.div_ceil(64);
        bs_ctrl[0] = 0;

        let sum = scan_parallel_chunk_with_tier::<false>(
            tier,
            src,
            win_start,
            win_end,
            doc_start,
            win_end == src.len(),
            esc_in,
            &mut masks[..n_blk],
            &mut bs_ctrl,
        );

        for (b_idx, slot) in masks[..n_blk].iter().enumerate() {
            // SAFETY: `scan_parallel_chunk_with_tier` initialized `masks[..n_blk]`.
            let bm = unsafe { slot.assume_init() };
            let blk_abs = win_start + (b_idx << 6);
            let mut tok = if win_in_str { bm.tok1 } else { bm.tok0 };

            while tok != 0 {
                let bit = tok.trailing_zeros() as usize;
                tok &= tok - 1;
                let p = blk_abs + bit;
                if p >= win_end {
                    break;
                }
                let ch = src[p];
                match ch {
                    b'{' | b'[' => {
                        if depth == 1 && expect_elem {
                            expect_elem = false;
                            if need_chunk_start {
                                chunk_start = p;
                                need_chunk_start = false;
                            }
                        }
                        depth += 1;
                    }
                    b'}' | b']' => {
                        if depth == 1 {
                            if ch != b']' || expect_elem {
                                return None;
                            }
                            let mut end = p;
                            while end > chunk_start && is_ws(src[end - 1]) {
                                end -= 1;
                            }
                            if end > chunk_start {
                                ranges.push(chunk_start..end);
                            }
                            if src[p + 1..].iter().all(|&b| is_ws(b)) {
                                return Some(ranges);
                            }
                            return None;
                        }
                        depth -= 1;
                    }
                    b',' if depth == 1 => {
                        if expect_elem {
                            return None;
                        }
                        let mut end = p;
                        while end > chunk_start && is_ws(src[end - 1]) {
                            end -= 1;
                        }
                        if end == chunk_start {
                            return None;
                        }
                        if p - chunk_start >= eff_target {
                            ranges.push(chunk_start..end);
                            need_chunk_start = true;
                        }
                        expect_elem = true;
                    }
                    _ => {
                        if depth == 1 && expect_elem {
                            expect_elem = false;
                            if need_chunk_start {
                                chunk_start = p;
                                need_chunk_start = false;
                            }
                        }
                    }
                }
            }
        }

        win_in_str ^= (sum.flags & SUM_QUOTE_PARITY_0) != 0;
        let rs = sum.r_suffix as usize;
        esc_in = if rs == win_len {
            esc_in ^ ((rs & 1) as u64)
        } else {
            (rs & 1) as u64
        };
        win_start = win_end;
    }

    None
}

/// Prefix state carried across Phase 1B waves.
struct Phase1bCarry {
    esc_in: u8,
    str_in: bool,
    prev_ends_scalar: bool,
    prev_q: usize,
    tape_cursor: u64,
}

impl Phase1bCarry {
    const fn new() -> Self {
        Self {
            esc_in: 0,
            str_in: false,
            prev_ends_scalar: false,
            prev_q: usize::MAX,
            tape_cursor: 0,
        }
    }
}

/// Serial Phase 1B `O(K)` prefix resolution for one wave: computes exact escape carry, string
/// entry parity, `prev_quote_before` / `next_quote_after`, and exact per-chunk tape base offsets.
#[allow(clippy::too_many_arguments)]
fn resolve_phase1b<const BUILD: bool>(
    src: &[u8],
    part: ChunkPartition,
    w_start: usize,
    wave_len: usize,
    has_more_waves: bool,
    bs_words_per_chunk: usize,
    tier: IsaTier,
    cancel: &dyn CancelToken,
    carry: &mut Phase1bCarry,
    summaries: &mut [ChunkSummary],
    masks_buf: &mut [MaybeUninit<BlockMasks>],
    bs_ctrl_buf: &mut [u64],
    plans: &mut Vec<ChunkPlan>,
) -> Result<(), ParseError> {
    plans.clear();

    for (c_local, sum_slot) in summaries[..wave_len].iter_mut().enumerate() {
        if (c_local & 63) == 0 && cancel.is_cancelled() {
            return Err(ParseError::new(0, ParseErrorKind::Cancelled));
        }
        let c_global = w_start + c_local;
        let (cs, ce) = part.bounds(c_global, src.len());
        let clen = ce - cs;
        let blk_base = c_local * part.blocks_per_full_chunk;
        let w_base = c_local * bs_words_per_chunk;
        let mut sum = *sum_slot;

        // Exact single-bit escape-carry flip (`< 0.001%` of chunks): re-scan with `esc_in = 1`.
        if carry.esc_in == 1 && (sum.r_prefix as usize) < clen && sum.b_star == b'"' {
            let nblk = sum.num_blocks as usize;
            let w_cnt = nblk.div_ceil(64);
            sum = scan_parallel_chunk_with_tier::<BUILD>(
                tier,
                src,
                cs,
                ce,
                part.doc_start,
                c_global + 1 == part.num_chunks,
                1,
                &mut masks_buf[blk_base..blk_base + nblk],
                &mut bs_ctrl_buf[w_base..w_base + w_cnt],
            );
            *sum_slot = sum;
        }

        let quote_parity = (sum.flags & SUM_QUOTE_PARITY_0) != 0;
        let str_out = carry.str_in ^ quote_parity;
        let starts_scalar_0 = (sum.flags & SUM_STARTS_SCALAR_0) != 0;
        let ends_scalar = if carry.str_in {
            (sum.flags & SUM_ENDS_SCALAR_1) != 0
        } else {
            (sum.flags & SUM_ENDS_SCALAR_0) != 0
        };

        let node_count = if BUILD {
            if carry.str_in {
                sum.nodes_if_str1
            } else {
                let mut n = sum.nodes_if_str0;
                if carry.prev_ends_scalar && starts_scalar_0 {
                    n -= 1;
                }
                n
            }
        } else {
            0
        };

        let tape_base_u32 = if BUILD {
            if carry.tape_cursor > u64::from(u32::MAX) {
                return Err(ParseError::new(cs, ParseErrorKind::NodeLimitExceeded));
            }
            let tb = carry.tape_cursor as u32;
            carry.tape_cursor += u64::from(node_count);
            if carry.tape_cursor > u64::from(u32::MAX) {
                return Err(ParseError::new(cs, ParseErrorKind::NodeLimitExceeded));
            }
            tb
        } else {
            0
        };

        plans.push(ChunkPlan {
            start: cs,
            end: ce,
            block_base: blk_base,
            bs_ctrl_word_base: w_base,
            num_blocks: sum.num_blocks as usize,
            tape_base: tape_base_u32,
            node_count,
            next_quote_after: usize::MAX,
            prev_quote_before: carry.prev_q,
            esc_in: carry.esc_in,
            str_in: carry.str_in,
            str_out,
            prev_ends_scalar: carry.prev_ends_scalar,
            check_utf8: (sum.flags & SUM_KL_UTF8_ERR) != 0,
            has_bs_or_ctrl: (sum.flags & SUM_HAS_BS_OR_CTRL) != 0,
            all_scalar: (sum.flags & SUM_ALL_SCALAR) != 0,
            all_digits: (sum.flags & SUM_ALL_DIGITS) != 0,
        });

        if sum.last_quote_0 != u32::MAX {
            carry.prev_q = cs + sum.last_quote_0 as usize;
        }
        carry.esc_in = if (sum.r_prefix as usize) == clen {
            carry.esc_in ^ ((clen & 1) as u8)
        } else {
            (sum.r_suffix & 1) as u8
        };
        carry.str_in = str_out;
        carry.prev_ends_scalar = ends_scalar;
    }

    let mut next_q = usize::MAX;
    for c_local in (0..wave_len).rev() {
        plans[c_local].next_quote_after = next_q;
        if summaries[c_local].first_quote_0 != u32::MAX {
            next_q = plans[c_local].start + summaries[c_local].first_quote_0 as usize;
        }
        if c_local + 1 < wave_len && plans[c_local + 1].check_utf8 {
            plans[c_local].check_utf8 = true;
        }
    }
    // At a wave boundary, the next wave's Keiser-Lemire UTF-8 scan has not run yet; force exact
    // UTF-8 validation on the wave's final chunk only if its last 3 bytes contain any non-ASCII.
    if has_more_waves && let Some(last) = plans.last_mut() {
        let tail_lo = last.end.saturating_sub(3).max(last.start);
        if src[tail_lo..last.end].iter().any(|&b| b >= 0x80) {
            last.check_utf8 = true;
        }
    }

    Ok(())
}

#[inline]
fn try_vec_exact<T>(n: usize) -> Result<Vec<T>, ParseError> {
    let mut v = Vec::new();
    if v.try_reserve_exact(n).is_err() {
        return Err(ParseError::new(0, ParseErrorKind::OutOfMemory));
    }
    Ok(v)
}

fn par_core<'src, const BUILD: bool>(
    src: &'src [u8],
    opts: ParseOptions,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    tier: IsaTier,
    chunk_size: usize,
    wave_bytes: usize,
) -> Result<Option<TreeTape<'src>>, ParseError> {
    let doc_start = if opts.allow_bom && src.starts_with(&[0xEF, 0xBB, 0xBF]) {
        3
    } else {
        0
    };
    if doc_start == src.len() {
        return Err(ParseError::new(src.len(), ParseErrorKind::Empty));
    }

    let part = ChunkPartition::new(src.len(), doc_start, chunk_size);
    let wave_chunks = if BUILD {
        part.num_chunks
    } else {
        (wave_bytes / part.chunk_size).max(1).min(part.num_chunks)
    };
    let max_wave_blocks = if wave_chunks == part.num_chunks {
        part.total_blocks
    } else {
        wave_chunks * part.blocks_per_full_chunk
    };

    // Align per-chunk `bs_ctrl` stride to 16 `u64`s (128 B) to eliminate cross-core false sharing.
    let bs_words_per_chunk = part.blocks_per_full_chunk.div_ceil(64).next_multiple_of(16);
    let total_bs_words = wave_chunks * bs_words_per_chunk;

    // Uninitialized `BlockMasks` allocation so Phase 1A faults pages in parallel across cores.
    let mut masks_buf: Vec<MaybeUninit<BlockMasks>> = try_vec_exact(max_wave_blocks)?;
    // SAFETY: `MaybeUninit<BlockMasks>` requires no initialization; Phase 1A writes every active slot.
    unsafe {
        masks_buf.set_len(max_wave_blocks);
    }

    let mut bs_ctrl_buf: Vec<u64> = try_vec_exact(total_bs_words)?;
    bs_ctrl_buf.resize(total_bs_words, 0);

    let mut summaries: Vec<ChunkSummary> = try_vec_exact(wave_chunks)?;
    summaries.resize(wave_chunks, ChunkSummary::default());

    let mut plans: Vec<ChunkPlan> = try_vec_exact(wave_chunks)?;

    let mut results: Vec<ChunkResult> = try_vec_exact(wave_chunks)?;
    results.resize_with(wave_chunks, ChunkResult::default);

    let batch = if part.chunk_size < 4096 { 8 } else { 1 };
    let mut carry = Phase1bCarry::new();
    let mut prev_wave_last_plan: Option<ChunkPlan> = None;
    let mut pda = Phase2bState::new()?;
    let mut tape_buf = ParallelTapeBuf::empty();
    let mut counts = Vec::new();

    let mut w_start = 0usize;
    while w_start < part.num_chunks {
        let wave_len = (part.num_chunks - w_start).min(wave_chunks);
        let w_end = w_start + wave_len;
        let has_more_waves = w_end < part.num_chunks;

        // Phase 1A: Parallel SIMD structural classification & dual node popcount.
        {
            let masks_shared = DisjointBuf::from_slice(&mut masks_buf);
            let bs_shared = DisjointBuf::from_slice(&mut bs_ctrl_buf);
            let sum_shared = DisjointBuf::from_slice(&mut summaries[..wave_len]);

            if parallel_chunks(exec, cancel, wave_len, batch, |c_local| {
                let c_global = w_start + c_local;
                let (cs, ce) = part.bounds(c_global, src.len());
                let nblk = (ce - cs).div_ceil(64);
                let blk_base = c_local * part.blocks_per_full_chunk;
                let w_base = c_local * bs_words_per_chunk;
                let w_cnt = nblk.div_ceil(64);
                // SAFETY: Chunk index `c_local` is uniquely claimed by this worker.
                let out_m = unsafe { masks_shared.slice_mut(blk_base, nblk) };
                // SAFETY: Disjoint 128 B-aligned range per chunk `c_local`.
                let out_bc = unsafe { bs_shared.slice_mut(w_base, w_cnt) };
                let sum = scan_parallel_chunk_with_tier::<BUILD>(
                    tier,
                    src,
                    cs,
                    ce,
                    doc_start,
                    c_global + 1 == part.num_chunks,
                    0,
                    out_m,
                    out_bc,
                );
                // SAFETY: Unique chunk index `c_local`.
                unsafe {
                    *sum_shared.get_mut(c_local) = sum;
                }
            }) {
                return Err(ParseError::new(0, ParseErrorKind::Cancelled));
            }
        }

        // Phase 1B: Serial `O(K)` algebraic prefix resolution & exact tape pre-sizing.
        resolve_phase1b::<BUILD>(
            src,
            part,
            w_start,
            wave_len,
            has_more_waves,
            bs_words_per_chunk,
            tier,
            cancel,
            &mut carry,
            &mut summaries,
            &mut masks_buf,
            &mut bs_ctrl_buf,
            &mut plans,
        )?;

        let wave_blocks = plans
            .last()
            .map_or(0, |last| last.block_base + last.num_blocks);
        // SAFETY: Every element in `0..wave_blocks` was initialized by Phase 1A for this wave.
        let masks_init: &[BlockMasks] = unsafe {
            core::slice::from_raw_parts(masks_buf.as_ptr().cast::<BlockMasks>(), wave_blocks)
        };

        // Allocate exact pre-sized flat tape buffer on the single `BUILD` wave.
        if BUILD {
            tape_buf = ParallelTapeBuf::new(carry.tape_cursor as usize)
                .map_err(|k| ParseError::new(0, k))?;
        }

        // Phase 2A: Parallel token validation, L1D folding, and direct-to-tape writes.
        {
            let tape_shared = tape_buf.disjoint();
            let res_shared = DisjointBuf::from_slice(&mut results[..wave_len]);
            let plans_ref = &plans;
            let bs_ctrl_ref = &bs_ctrl_buf;
            let prev_wave_last = prev_wave_last_plan;
            let wave_has_giant_num = pda.has_giant_num();

            if parallel_chunks(exec, cancel, wave_len, batch, |c_local| {
                let slice = if BUILD {
                    // SAFETY: `[tape_base..tape_base + node_count]` is strictly disjoint per chunk.
                    unsafe {
                        tape_shared.slice_mut(
                            plans_ref[c_local].tape_base as usize,
                            plans_ref[c_local].node_count as usize,
                        )
                    }
                } else {
                    &mut []
                };
                // SAFETY: Unique chunk index `c_local`.
                let res = unsafe { res_shared.get_mut(c_local) };
                process_chunk_phase2::<BUILD>(
                    src,
                    plans_ref,
                    prev_wave_last,
                    wave_has_giant_num,
                    has_more_waves,
                    masks_init,
                    bs_ctrl_ref,
                    c_local,
                    slice,
                    res,
                );
            }) {
                return Err(ParseError::new(0, ParseErrorKind::Cancelled));
            }
        }

        // Phase 2B: Serial `O(K)` 10-state PDA, `max_depth`, first-error, and cross-chunk patching.
        pda.step_wave::<BUILD>(
            src,
            &plans,
            &results[..wave_len],
            opts.max_depth,
            cancel,
            tape_buf.as_mut_slice(),
            &mut counts,
        )?;

        prev_wave_last_plan = plans.last().copied();
        w_start = w_end;
    }

    let root_close = pda.finish::<BUILD>(src, tape_buf.as_mut_slice())?;

    if BUILD {
        // Unconditional `O(K)` safety guard verifying every pre-sized tape slot was initialized.
        for (c, (p, r)) in plans.iter().zip(results.iter()).enumerate() {
            assert_eq!(
                r.written_nodes, p.node_count,
                "chunk {c}: written_nodes={} != node_count={}",
                r.written_nodes, p.node_count
            );
        }
        // SAFETY: `pda.finish` proved strict validity and the loop above verified every slot
        // `0..tape_cursor` was initialized by Phase 2A.
        let tape = unsafe { tape_buf.finish(src, Vec::new(), counts, root_close) };
        Ok(Some(tape))
    } else {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::json::validate;
    use alloc::string::String;
    use alloc::vec;

    #[test]
    fn split_root_array_ranges_handles_nested_strings_escapes_and_non_arrays() {
        // Empty arrays (with whitespace and BOM).
        assert_eq!(split_root_array_ranges(b"[]", 64), Some(Vec::new()));
        assert_eq!(
            split_root_array_ranges(b"\xEF\xBB\xBF  [ \n\t ]  ", 64),
            Some(Vec::new())
        );

        // Non-array roots & malformed arrays return None.
        for bad in [
            b"".as_slice(),
            b"   ",
            b"{}",
            b"{\"a\":[1,2]}",
            b"\"[1,2]\"",
            b"42",
            b"true",
            b"[1, 2",
            b"[1, 2]", // wait: tested below as valid!
            b"[1, 2,]",
            b"[,1]",
            b"[1,,2]",
            b"[1, 2] trailing",
            b"[1, 2}",
        ] {
            if bad == b"[1, 2]" {
                continue;
            }
            assert_eq!(
                split_root_array_ranges(bad, 1),
                None,
                "expected None for {:?}",
                core::str::from_utf8(bad)
            );
        }

        // Single-element split (`target = 1`) with nested arrays/objects, strings containing
        // brackets/commas/escaped quotes, and UTF-8.
        let doc = br#" [
            {"id": 1, "s": "a,b[c]{d}\"e\\"},
            [10, [20, 30], "x,y"],
            "plain,string",
            true,
            null,
            -42.5e2
        ] "#;
        let single = split_root_array_ranges(doc, 1).expect("valid root array");
        let pieces: Vec<&[u8]> = single.iter().map(|r| &doc[r.clone()]).collect();
        assert_eq!(
            pieces,
            vec![
                br#"{"id": 1, "s": "a,b[c]{d}\"e\\"}"#.as_slice(),
                br#"[10, [20, 30], "x,y"]"#.as_slice(),
                br#""plain,string""#.as_slice(),
                b"true".as_slice(),
                b"null".as_slice(),
                b"-42.5e2".as_slice(),
            ]
        );

        // Coarser target groups multiple elements per chunk and each wrapped chunk is valid JSON.
        let grouped = split_root_array_ranges(doc, 45).expect("valid grouped split");
        assert!(grouped.len() >= 2 && grouped.len() < single.len());
        let mut reconstructed = Vec::new();
        reconstructed.push(b'[');
        for (i, r) in grouped.iter().enumerate() {
            let mut wrapped = Vec::with_capacity(r.len() + 2);
            wrapped.push(b'[');
            wrapped.extend_from_slice(&doc[r.clone()]);
            wrapped.push(b']');
            validate(&wrapped).expect("wrapped chunk must be valid JSON array");
            if i > 0 {
                reconstructed.push(b',');
            }
            reconstructed.extend_from_slice(&doc[r.clone()]);
        }
        reconstructed.push(b']');
        validate(&reconstructed).expect("reconstructed array must be valid JSON");
    }

    #[test]
    fn split_root_array_ranges_handles_multi_4k_window_escape_boundaries() {
        // Place `\"` and `\\"` right across the 4096-byte SIMD scan window boundary!
        for pad in [4088usize, 4089, 4090, 4091, 4092, 4093, 4094, 4095, 4096] {
            let mut s = String::with_capacity(pad + 256);
            s.push_str("[{\"a\":\"");
            for _ in 0..pad {
                s.push('x');
            }
            s.push_str("\\\",[1,2]\\\"\\\\\"},{\"b\":[1,2,3]},{\"c\":\"ok\"}]");
            let bytes = s.as_bytes();
            let ranges = split_root_array_ranges(bytes, 1).expect("valid multi-window array");
            assert_eq!(ranges.len(), 3, "expected 3 elements at pad={pad}");
            assert_eq!(&bytes[ranges[1].clone()], br#"{"b":[1,2,3]}"#);
            assert_eq!(&bytes[ranges[2].clone()], br#"{"c":"ok"}"#);
        }
    }
}
