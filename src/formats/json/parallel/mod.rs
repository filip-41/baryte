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

use crate::formats::json::common::ParseOptions;
use crate::formats::json::parser::{build_with_tier, validate_with_tier};
use crate::host::parallel::{
    ChunkPartition, DisjointBuf, PAR_MIN_BYTES, PAR_MIN_THREADS, default_chunk_size,
    parallel_chunks,
};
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
use phase2b::reconcile_phase2b;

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
#[derive(Default)]
struct ChunkResult {
    pub skeleton: Vec<SkelEvent>,
    pub depth_peaks: Vec<DepthPeak>,
    pub local_counts: Vec<ChildCount>,
    pub head_str_err: Option<ParseError>,
    pub head_str_flags: u8,
    pub head_str_closed: bool,
    pub tail_str_node: Option<(u32, u8)>,
    pub written_nodes: u32,
    pub oom: bool,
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
    par_core::<false>(src, opts, exec, cancel, tier, csize).map(|_| ())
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
    par_core::<true>(src, opts, exec, cancel, tier, csize).map(|opt| opt.unwrap())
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
    if cancel.is_cancelled() {
        return Err(ParseError::new(0, ParseErrorKind::Cancelled));
    }
    if opts.allow_trailing {
        return validate_with_tier(src, tier, opts);
    }
    par_core::<false>(src, opts, exec, cancel, tier.clamp_supported(), chunk_size).map(|_| ())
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
    par_core::<true>(src, opts, exec, cancel, tier.clamp_supported(), chunk_size)
        .map(|opt| opt.unwrap())
}

/// Serial Phase 1B `O(K)` prefix resolution: computes exact escape carry, string entry parity,
/// `prev_quote_before` / `next_quote_after`, and exact per-chunk tape base offsets.
#[allow(clippy::too_many_arguments)]
fn resolve_phase1b<const BUILD: bool>(
    src: &[u8],
    part: ChunkPartition,
    bs_words_per_chunk: usize,
    tier: IsaTier,
    cancel: &dyn CancelToken,
    summaries: &mut [ChunkSummary],
    masks_buf: &mut [MaybeUninit<BlockMasks>],
    bs_ctrl_buf: &mut [u64],
) -> Result<(Vec<ChunkPlan>, u64), ParseError> {
    let mut plans = Vec::new();
    if plans.try_reserve_exact(part.num_chunks).is_err() {
        return Err(ParseError::new(0, ParseErrorKind::OutOfMemory));
    }

    let mut esc_in = 0u8;
    let mut str_in = false;
    let mut prev_ends_scalar = false;
    let mut tape_cursor = 0u64;

    for (c, sum_slot) in summaries.iter_mut().enumerate() {
        if (c & 63) == 0 && cancel.is_cancelled() {
            return Err(ParseError::new(0, ParseErrorKind::Cancelled));
        }
        let (cs, ce) = part.bounds(c, src.len());
        let clen = ce - cs;
        let blk_base = c * part.blocks_per_full_chunk;
        let w_base = c * bs_words_per_chunk;
        let mut sum = *sum_slot;

        // Exact single-bit escape-carry flip (`< 0.001%` of chunks): re-scan with `esc_in = 1`.
        if esc_in == 1 && (sum.r_prefix as usize) < clen && sum.b_star == b'"' {
            let nblk = sum.num_blocks as usize;
            let w_cnt = nblk.div_ceil(64);
            bs_ctrl_buf[w_base..w_base + w_cnt].fill(0);
            sum = scan_parallel_chunk_with_tier::<BUILD>(
                tier,
                src,
                cs,
                ce,
                part.doc_start,
                c + 1 == part.num_chunks,
                1,
                &mut masks_buf[blk_base..blk_base + nblk],
                &mut bs_ctrl_buf[w_base..w_base + w_cnt],
            );
            *sum_slot = sum;
        }

        let quote_parity = (sum.flags & SUM_QUOTE_PARITY_0) != 0;
        let str_out = str_in ^ quote_parity;
        let starts_scalar_0 = (sum.flags & SUM_STARTS_SCALAR_0) != 0;
        let ends_scalar = if str_in {
            (sum.flags & SUM_ENDS_SCALAR_1) != 0
        } else {
            (sum.flags & SUM_ENDS_SCALAR_0) != 0
        };

        let node_count = if BUILD {
            if str_in {
                sum.nodes_if_str1
            } else {
                let mut n = sum.nodes_if_str0;
                if prev_ends_scalar && starts_scalar_0 {
                    n -= 1;
                }
                n
            }
        } else {
            0
        };

        let tape_base_u32 = if BUILD {
            if tape_cursor > u64::from(u32::MAX) {
                return Err(ParseError::new(cs, ParseErrorKind::NodeLimitExceeded));
            }
            let tb = tape_cursor as u32;
            tape_cursor += u64::from(node_count);
            if tape_cursor > u64::from(u32::MAX) {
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
            prev_quote_before: usize::MAX,
            esc_in,
            str_in,
            str_out,
            prev_ends_scalar,
            check_utf8: (sum.flags & SUM_KL_UTF8_ERR) != 0,
            has_bs_or_ctrl: (sum.flags & SUM_HAS_BS_OR_CTRL) != 0,
            all_scalar: (sum.flags & SUM_ALL_SCALAR) != 0,
            all_digits: (sum.flags & SUM_ALL_DIGITS) != 0,
        });

        esc_in = if (sum.r_prefix as usize) == clen {
            esc_in ^ ((clen & 1) as u8)
        } else {
            (sum.r_suffix & 1) as u8
        };
        str_in = str_out;
        prev_ends_scalar = ends_scalar;
    }

    let mut prev_q = usize::MAX;
    for c in 0..part.num_chunks {
        plans[c].prev_quote_before = prev_q;
        if summaries[c].last_quote_0 != u32::MAX {
            prev_q = plans[c].start + summaries[c].last_quote_0 as usize;
        }
    }
    let mut next_q = usize::MAX;
    for c in (0..part.num_chunks).rev() {
        plans[c].next_quote_after = next_q;
        if summaries[c].first_quote_0 != u32::MAX {
            next_q = plans[c].start + summaries[c].first_quote_0 as usize;
        }
        if c + 1 < part.num_chunks && plans[c + 1].check_utf8 {
            plans[c].check_utf8 = true;
        }
    }

    Ok((plans, tape_cursor))
}

fn par_core<'src, const BUILD: bool>(
    src: &'src [u8],
    opts: ParseOptions,
    exec: &dyn Executor,
    cancel: &dyn CancelToken,
    tier: IsaTier,
    chunk_size: usize,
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
    // Align per-chunk `bs_ctrl` stride to 16 `u64`s (128 B) to eliminate cross-core false sharing.
    let bs_words_per_chunk = part.blocks_per_full_chunk.div_ceil(64).next_multiple_of(16);
    let total_bs_words = part.num_chunks * bs_words_per_chunk;

    // Uninitialized `BlockMasks` allocation so Phase 1A faults pages in parallel across cores.
    let mut masks_buf: Vec<MaybeUninit<BlockMasks>> = Vec::new();
    if masks_buf.try_reserve_exact(part.total_blocks).is_err() {
        return Err(ParseError::new(0, ParseErrorKind::OutOfMemory));
    }
    // SAFETY: `MaybeUninit<BlockMasks>` requires no initialization; Phase 1A writes every slot.
    unsafe {
        masks_buf.set_len(part.total_blocks);
    }

    let mut bs_ctrl_buf: Vec<u64> = Vec::new();
    if bs_ctrl_buf.try_reserve_exact(total_bs_words).is_err() {
        return Err(ParseError::new(0, ParseErrorKind::OutOfMemory));
    }
    bs_ctrl_buf.resize(total_bs_words, 0);

    let mut summaries: Vec<ChunkSummary> = Vec::new();
    if summaries.try_reserve_exact(part.num_chunks).is_err() {
        return Err(ParseError::new(0, ParseErrorKind::OutOfMemory));
    }
    summaries.resize(part.num_chunks, ChunkSummary::default());

    // Phase 1A: Parallel SIMD structural classification & dual node popcount.
    let batch = if part.chunk_size < 4096 { 8 } else { 1 };
    {
        let masks_shared = DisjointBuf::from_slice(&mut masks_buf);
        let bs_shared = DisjointBuf::from_slice(&mut bs_ctrl_buf);
        let sum_shared = DisjointBuf::from_slice(&mut summaries);

        if parallel_chunks(exec, cancel, part.num_chunks, batch, |c| {
            let (cs, ce) = part.bounds(c, src.len());
            let nblk = (ce - cs).div_ceil(64);
            let blk_base = c * part.blocks_per_full_chunk;
            let w_base = c * bs_words_per_chunk;
            let w_cnt = nblk.div_ceil(64);
            // SAFETY: Chunk index `c` is uniquely claimed by this worker.
            let out_m = unsafe { masks_shared.slice_mut(blk_base, nblk) };
            // SAFETY: Disjoint 128 B-aligned range per chunk `c`.
            let out_bc = unsafe { bs_shared.slice_mut(w_base, w_cnt) };
            let sum = scan_parallel_chunk_with_tier::<BUILD>(
                tier,
                src,
                cs,
                ce,
                doc_start,
                c + 1 == part.num_chunks,
                0,
                out_m,
                out_bc,
            );
            // SAFETY: Unique chunk index `c`.
            unsafe {
                *sum_shared.get_mut(c) = sum;
            }
        }) {
            return Err(ParseError::new(0, ParseErrorKind::Cancelled));
        }
    }

    // Phase 1B: Serial `O(K)` algebraic prefix resolution & exact tape pre-sizing.
    let (plans, tape_cursor) = resolve_phase1b::<BUILD>(
        src,
        part,
        bs_words_per_chunk,
        tier,
        cancel,
        &mut summaries,
        &mut masks_buf,
        &mut bs_ctrl_buf,
    )?;

    // SAFETY: Every element of `masks_buf` was initialized by Phase 1A.
    let masks_init: &[BlockMasks] = unsafe {
        core::slice::from_raw_parts(masks_buf.as_ptr().cast::<BlockMasks>(), part.total_blocks)
    };

    // Allocate exact pre-sized flat tape buffer (parallel first-touch in Phase 2A).
    let mut tape_buf = if BUILD {
        ParallelTapeBuf::new(tape_cursor as usize).map_err(|k| ParseError::new(0, k))?
    } else {
        ParallelTapeBuf::empty()
    };
    let mut results: Vec<ChunkResult> = Vec::new();
    if results.try_reserve_exact(part.num_chunks).is_err() {
        return Err(ParseError::new(0, ParseErrorKind::OutOfMemory));
    }
    results.resize_with(part.num_chunks, ChunkResult::default);

    // Phase 2A: Parallel token validation, L1D folding, and direct-to-tape writes.
    {
        let tape_shared = tape_buf.disjoint();
        let res_shared = DisjointBuf::from_slice(&mut results);
        let plans_ref = &plans;
        let bs_ctrl_ref = &bs_ctrl_buf;

        if parallel_chunks(exec, cancel, part.num_chunks, batch, |c| {
            let slice = if BUILD {
                // SAFETY: `[tape_base..tape_base + node_count]` is strictly disjoint per chunk `c`.
                unsafe {
                    tape_shared.slice_mut(
                        plans_ref[c].tape_base as usize,
                        plans_ref[c].node_count as usize,
                    )
                }
            } else {
                &mut []
            };
            let r =
                process_chunk_phase2::<BUILD>(src, plans_ref, masks_init, bs_ctrl_ref, c, slice);
            // SAFETY: Unique chunk index `c`.
            unsafe {
                *res_shared.get_mut(c) = r;
            }
        }) {
            return Err(ParseError::new(0, ParseErrorKind::Cancelled));
        }
    }

    // Phase 2B: Serial `O(K)` 10-state PDA, `max_depth`, first-error, and cross-chunk patching.
    let mut counts = Vec::new();
    let root_close = reconcile_phase2b::<BUILD>(
        src,
        &plans,
        &results,
        opts.max_depth,
        cancel,
        tape_buf.as_mut_slice(),
        &mut counts,
    )?;

    if BUILD {
        // Unconditional `O(K)` safety guard verifying every pre-sized tape slot was initialized.
        for (c, (p, r)) in plans.iter().zip(results.iter()).enumerate() {
            assert_eq!(
                r.written_nodes, p.node_count,
                "chunk {c}: written_nodes={} != node_count={}",
                r.written_nodes, p.node_count
            );
        }
        // SAFETY: `reconcile_phase2b` proved strict validity and the loop above verified every
        // slot `0..tape_cursor` was initialized by Phase 2A.
        let tape = unsafe { tape_buf.finish(src, Vec::new(), counts, root_close) };
        Ok(Some(tape))
    } else {
        Ok(None)
    }
}
