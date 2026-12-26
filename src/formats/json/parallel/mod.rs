//! Parallel single-document strict RFC 8259 JSON validation and flat-tape construction.

mod boundary;
mod phase2a;
mod phase2b;

use alloc::vec::Vec;
use core::mem::MaybeUninit;
#[cfg(test)]
use core::ops::Range;
use core::sync::atomic::{AtomicUsize, Ordering};

use crate::formats::json::common::ParseOptions;
#[cfg(test)]
use crate::formats::json::common::is_ws;
use crate::formats::json::parser::{build_with_tier, validate_with_tier};
use crate::host::parallel::{DisjointBuf, parallel_chunks};
use crate::host::{CancelToken, Executor};
use crate::kern::json::{
    BlockMasks, ChunkSummary, SUM_ALL_DIGITS, SUM_ALL_SCALAR, SUM_ENDS_SCALAR_0, SUM_ENDS_SCALAR_1,
    SUM_HAS_BS_OR_CTRL, SUM_KL_UTF8_ERR, SUM_QUOTE_PARITY_0, SUM_STARTS_SCALAR_0,
    scan_parallel_chunk_with_tier,
};
use crate::kern::{IsaTier, detect_tier, prefix_xor_u64};
use crate::model::parallel::{DepthPeak, ParallelTapeBuf};
use crate::model::{ChildCount, ParseError, ParseErrorKind, TreeTape};

use boundary::NumDfaState;
use phase2a::process_chunk_phase2;
use phase2b::Phase2bState;

const PAR_MIN_BYTES: usize = 1024 * 1024;
const PAR_MIN_THREADS: usize = 3;
const DEFAULT_CHUNK_SIZE: usize = 64 * 1024;
const MAX_CHUNK_SIZE: usize = 256 * 1024 * 1024;
const VAL_WAVE_BYTES: usize = 32 << 20;

struct CappedExec<'a> {
    inner: &'a dyn Executor,
    max_workers: usize,
}

impl Executor for CappedExec<'_> {
    #[inline]
    fn parallelism(&self) -> usize {
        self.inner.parallelism().min(self.max_workers).max(1)
    }

    #[inline]
    fn run_parallel(&self, workers: usize, task: &(dyn Fn(usize, usize) + Sync)) {
        self.inner
            .run_parallel(workers.min(self.max_workers).max(1), task);
    }
}

#[derive(Debug, Clone, Copy)]
struct ChunkPartition {
    doc_start: usize,
    chunk_size: usize,
    num_chunks: usize,
    blocks_per_full_chunk: usize,
    total_blocks: usize,
}

impl ChunkPartition {
    #[inline]
    fn new(src_len: usize, doc_start: usize, chunk_size: usize) -> Self {
        let payload_len = src_len - doc_start;
        let csize = chunk_size
            .clamp(64, MAX_CHUNK_SIZE)
            .min(payload_len.clamp(64, MAX_CHUNK_SIZE))
            .next_multiple_of(64);
        Self {
            doc_start,
            chunk_size: csize,
            num_chunks: payload_len.div_ceil(csize),
            blocks_per_full_chunk: csize / 64,
            total_blocks: payload_len.div_ceil(64),
        }
    }

    #[inline(always)]
    const fn bounds(&self, c: usize, src_len: usize) -> (usize, usize) {
        let cs = self.doc_start + c * self.chunk_size;
        let ce = cs.saturating_add(self.chunk_size);
        (cs, if ce < src_len { ce } else { src_len })
    }
}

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
                unsafe { buf.get_unchecked_mut(idx).write(val) };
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
                v.extend_from_slice(unsafe {
                    core::slice::from_raw_parts(buf.as_ptr().cast::<T>(), cur)
                });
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

struct ChunkResult {
    pub skeleton: SmallBuf<SkelEvent, 64>,
    pub depth_peaks: SmallBuf<DepthPeak, 32>,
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
        let ok = self.skeleton.try_push(ev);
        if !ok {
            self.oom = true;
        }
        ok
    }

    #[inline(always)]
    pub(super) fn push_peak(&mut self, pk: DepthPeak) -> bool {
        let ok = self.depth_peaks.try_push(pk);
        if !ok {
            self.oom = true;
        }
        ok
    }
}

/// Validates a single RFC 8259 JSON document in parallel across [`Executor`] `exec`.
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
    let capped = CappedExec {
        inner: exec,
        max_workers: exec.parallelism().min((src.len() / (256 * 1024)).max(1)),
    };
    par_core::<false>(
        src,
        opts,
        &capped,
        cancel,
        tier,
        DEFAULT_CHUNK_SIZE,
        VAL_WAVE_BYTES,
    )
    .map(|_| ())
}

/// Builds a zero-copy [`TreeTape`] for a single RFC 8259 JSON document in parallel across `exec`.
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
    let capped = CappedExec {
        inner: exec,
        max_workers: exec.parallelism().min((src.len() / (256 * 1024)).max(1)),
    };
    par_core::<true>(
        src,
        opts,
        &capped,
        cancel,
        tier,
        DEFAULT_CHUNK_SIZE,
        usize::MAX,
    )
    .map(Option::unwrap)
}

/// Unconditionally runs parallel single-document validation with explicit `tier` and `chunk_size`.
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

/// Unconditionally runs parallel single-document validation with explicit `tier`, `chunk_size`,
/// and `wave_bytes`.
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

/// Unconditionally runs parallel single-document tape building with explicit `tier` and `chunk_size`.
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
    .map(Option::unwrap)
}

/// Splits a top-level JSON array (`[elem_0, elem_1, ...]`) into contiguous element-aligned byte
/// ranges of approximately `target_chunk_bytes` each using SIMD structural masks.
#[must_use]
#[cfg(test)]
fn split_root_array_ranges(
    src: &[u8],
    target_chunk_bytes: usize,
    allow_bom: bool,
) -> Option<Vec<Range<usize>>> {
    let doc_start = if allow_bom && src.starts_with(&[0xEF, 0xBB, 0xBF]) {
        3
    } else {
        0
    };
    let skip_ws = |mut i: usize| {
        while i < src.len() && is_ws(src[i]) {
            i += 1;
        }
        i
    };
    let pos = skip_ws(doc_start);
    if src.get(pos) != Some(&b'[') {
        return None;
    }
    let pos = skip_ws(pos + 1);
    if pos >= src.len() {
        return None;
    }
    if src[pos] == b']' {
        return src[pos + 1..].iter().all(|&b| is_ws(b)).then(Vec::new);
    }

    const WIN_BLOCKS: usize = 64;
    const WIN_BYTES: usize = WIN_BLOCKS * 64;
    let tier = detect_tier().clamp_supported();
    let eff_target = target_chunk_bytes.max(1);
    let mut masks = [const { MaybeUninit::<BlockMasks>::uninit() }; WIN_BLOCKS];
    let mut bs_ctrl = [0u64; 1];
    let (mut ranges, mut depth, mut chunk_start) = (Vec::new(), 1usize, pos);
    let (mut need_chunk_start, mut expect_elem) = (true, true);
    let (mut win_start, mut esc_in, mut win_in_str) = (pos, 0u64, false);

    let trim_end = |mut end: usize, lo: usize| {
        while end > lo && is_ws(src[end - 1]) {
            end -= 1;
        }
        end
    };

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
                let p = blk_abs + (tok.trailing_zeros() as usize);
                tok &= tok - 1;
                if p >= win_end {
                    break;
                }
                match src[p] {
                    b'}' | b']' if depth == 1 => {
                        if src[p] != b']' || expect_elem {
                            return None;
                        }
                        let end = trim_end(p, chunk_start);
                        if end > chunk_start {
                            ranges.push(chunk_start..end);
                        }
                        return src[p + 1..].iter().all(|&b| is_ws(b)).then_some(ranges);
                    }
                    b'}' | b']' => depth -= 1,
                    b',' if depth == 1 => {
                        if expect_elem {
                            return None;
                        }
                        let end = trim_end(p, chunk_start);
                        if end == chunk_start {
                            return None;
                        }
                        if p - chunk_start >= eff_target {
                            ranges.push(chunk_start..end);
                            need_chunk_start = true;
                        }
                        expect_elem = true;
                    }
                    ch => {
                        if depth == 1 && expect_elem {
                            expect_elem = false;
                            if need_chunk_start {
                                chunk_start = p;
                                need_chunk_start = false;
                            }
                        }
                        if matches!(ch, b'{' | b'[') {
                            depth += 1;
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

struct Phase1bCarry {
    esc_in: u8,
    str_in: bool,
    prev_ends_scalar: bool,
    prev_q: usize,
    tape_cursor: u64,
}

/// Rectifies a chunk scanned under `init_esc_in = 0` when Phase 1B discovers `carry.esc_in == 1`
/// and `b_star == b'"'` by flipping the single `q_unesc` bit at `r_prefix` in block `r_prefix >> 6`
/// and swapping `tok0 <-> tok1` on subsequent blocks, avoiding a full-chunk SIMD Phase 1A re-scan.
///
/// Returns `false` only on extreme edge cases (`(r_prefix & 63) == 63` with trailing blocks or
/// multi-block all-scalar escaped quote), signaling caller to fall back to full chunk rescan.
fn rectify_escaped_quote_chunk<const BUILD: bool>(
    src: &[u8],
    cs: usize,
    ce: usize,
    sum: &mut ChunkSummary,
    masks_chunk: &mut [MaybeUninit<BlockMasks>],
) -> bool {
    let nblk = sum.num_blocks as usize;
    let r = sum.r_prefix as usize;
    let b = r >> 6;
    let bit = r & 63;
    if b >= nblk || (bit == 63 && b + 1 < nblk) {
        return false;
    }

    let blk_abs = cs + (b << 6);
    let valid_len = (ce - blk_abs).min(64);
    let valid_mask = if valid_len == 64 {
        !0u64
    } else {
        (1u64 << valid_len) - 1
    };

    let (mut op, mut st_other, mut ws) = (0u64, 0u64, !valid_mask);
    for i in 0..valid_len {
        let m = 1u64 << i;
        match src[blk_abs + i] {
            b'{' | b'[' => op |= m,
            b'}' | b']' | b',' | b':' => st_other |= m,
            b' ' | b'\t' | b'\n' | b'\r' => ws |= m,
            _ => {}
        }
    }
    let struct_all = op | st_other;
    let struct_or_ws = struct_all | ws;
    let prev_sc0 = u64::from(b > 0);
    let prev_sc1 = 0u64;

    let eval_blk = |q_unesc: u64| {
        let m_str0 = prefix_xor_u64(q_unesc);
        let oq0 = q_unesc & m_str0;
        let out0 = !(m_str0 | q_unesc);
        let sc0 = out0 & !struct_or_ws;
        let scs0 = sc0 & !((sc0 << 1) | prev_sc0);
        let tok0 = oq0 | (struct_all & out0) | scs0;

        let m_str1 = !m_str0;
        let oq1 = q_unesc & m_str1;
        let out1 = !(m_str1 | q_unesc);
        let sc1 = out1 & !struct_or_ws;
        let scs1 = sc1 & !((sc1 << 1) | prev_sc1);
        let tok1 = oq1 | (struct_all & out1) | scs1;

        let (n0, n1) = if BUILD {
            (
                (oq0 | (op & out0) | scs0).count_ones(),
                (oq1 | (op & out1) | scs1).count_ones(),
            )
        } else {
            (0, 0)
        };
        (
            tok0,
            tok1,
            n0,
            n1,
            (sc0 >> 63) != 0,
            (sc1 >> 63) != 0,
            (sc0 & 1) != 0,
            (sc0 & valid_mask) == valid_mask,
        )
    };

    // SAFETY: Phase 1A initialized all `nblk` slots of `masks_chunk`.
    let q_old = unsafe { masks_chunk[b].assume_init_ref() }.q_unesc;
    let q_new = q_old ^ (1u64 << bit);
    let (_, _, old_n0, old_n1, _, _, _, _) = eval_blk(q_old);
    let (new_tok0, new_tok1, new_n0, new_n1, new_end_sc0, new_end_sc1, new_starts_sc0, new_all_sc) =
        eval_blk(q_new);

    if new_all_sc && b + 1 < nblk {
        return false;
    }

    // SAFETY: Phase 1A initialized `masks_chunk[b]`.
    let bm_b = unsafe { masks_chunk[b].assume_init_mut() };
    bm_b.q_unesc = q_new;
    bm_b.tok0 = new_tok0;
    bm_b.tok1 = new_tok1;

    for slot in &mut masks_chunk[b + 1..nblk] {
        // SAFETY: Phase 1A initialized every slot in `0..nblk`.
        let bm = unsafe { slot.assume_init_mut() };
        core::mem::swap(&mut bm.tok0, &mut bm.tok1);
    }

    if BUILD {
        let pre_n0 = u32::from(b > 0);
        let post_old0 = sum.nodes_if_str0 - pre_n0 - old_n0;
        let post_old1 = sum.nodes_if_str1 - old_n1;
        sum.nodes_if_str0 = pre_n0 + new_n0 + post_old1;
        sum.nodes_if_str1 = new_n1 + post_old0;
    }

    sum.flags ^= SUM_QUOTE_PARITY_0;
    if b + 1 < nblk {
        let e0 = (sum.flags & SUM_ENDS_SCALAR_0) != 0;
        let e1 = (sum.flags & SUM_ENDS_SCALAR_1) != 0;
        sum.flags &= !(SUM_ENDS_SCALAR_0 | SUM_ENDS_SCALAR_1 | SUM_ALL_SCALAR | SUM_ALL_DIGITS);
        if e1 {
            sum.flags |= SUM_ENDS_SCALAR_0;
        }
        if e0 {
            sum.flags |= SUM_ENDS_SCALAR_1;
        }
    } else {
        sum.flags &= !(SUM_ENDS_SCALAR_0 | SUM_ENDS_SCALAR_1 | SUM_ALL_SCALAR | SUM_ALL_DIGITS);
        if new_end_sc0 {
            sum.flags |= SUM_ENDS_SCALAR_0;
        }
        if new_end_sc1 {
            sum.flags |= SUM_ENDS_SCALAR_1;
        }
        if new_all_sc {
            sum.flags |= SUM_ALL_SCALAR;
        }
    }
    if b == 0 {
        if new_starts_sc0 {
            sum.flags |= SUM_STARTS_SCALAR_0;
        } else {
            sum.flags &= !SUM_STARTS_SCALAR_0;
        }
    }

    if (r & 1) == 1 {
        sum.first_quote_0 = r as u32;
        if sum.last_quote_0 == u32::MAX {
            sum.last_quote_0 = r as u32;
        }
    } else {
        let mut fq = u32::MAX;
        for (j, slot) in masks_chunk[b..nblk].iter().enumerate() {
            // SAFETY: Phase 1A initialized every slot in `0..nblk`.
            let q = unsafe { slot.assume_init_ref() }.q_unesc;
            if q != 0 {
                fq = (((b + j) as u32) << 6) + q.trailing_zeros();
                break;
            }
        }
        sum.first_quote_0 = fq;
        if fq == u32::MAX {
            sum.last_quote_0 = u32::MAX;
        }
    }
    true
}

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
        let (blk_base, w_base) = (
            c_local * part.blocks_per_full_chunk,
            c_local * bs_words_per_chunk,
        );
        let mut sum = *sum_slot;

        if carry.esc_in == 1 && (sum.r_prefix as usize) < clen && sum.b_star == b'"' {
            let nblk = sum.num_blocks as usize;
            if !rectify_escaped_quote_chunk::<BUILD>(
                src,
                cs,
                ce,
                &mut sum,
                &mut masks_buf[blk_base..blk_base + nblk],
            ) {
                sum = scan_parallel_chunk_with_tier::<BUILD>(
                    tier,
                    src,
                    cs,
                    ce,
                    part.doc_start,
                    c_global + 1 == part.num_chunks,
                    1,
                    &mut masks_buf[blk_base..blk_base + nblk],
                    &mut bs_ctrl_buf[w_base..w_base + nblk.div_ceil(64)],
                );
            }
            *sum_slot = sum;
        }

        let str_out = carry.str_in ^ ((sum.flags & SUM_QUOTE_PARITY_0) != 0);
        let ends_scalar = (sum.flags
            & if carry.str_in {
                SUM_ENDS_SCALAR_1
            } else {
                SUM_ENDS_SCALAR_0
            })
            != 0;
        let node_count = if !BUILD {
            0
        } else if carry.str_in {
            sum.nodes_if_str1
        } else {
            sum.nodes_if_str0
                - u32::from(carry.prev_ends_scalar && (sum.flags & SUM_STARTS_SCALAR_0) != 0)
        };

        let tape_base = if BUILD {
            let tb = u32::try_from(carry.tape_cursor)
                .map_err(|_| ParseError::new(cs, ParseErrorKind::NodeLimitExceeded))?;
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
            tape_base,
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
    v.try_reserve_exact(n)
        .map_err(|_| ParseError::new(0, ParseErrorKind::OutOfMemory))?;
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
    let bs_words_per_chunk = part.blocks_per_full_chunk.div_ceil(64).next_multiple_of(16);
    let total_bs_words = wave_chunks * bs_words_per_chunk;

    let mut masks_buf: Vec<MaybeUninit<BlockMasks>> = try_vec_exact(max_wave_blocks)?;
    // SAFETY: `MaybeUninit<BlockMasks>` requires no initialization; Phase 1A writes every active slot.
    unsafe { masks_buf.set_len(max_wave_blocks) };

    let mut bs_ctrl_buf: Vec<u64> = try_vec_exact(total_bs_words)?;
    bs_ctrl_buf.resize(total_bs_words, 0);
    let mut summaries: Vec<ChunkSummary> = try_vec_exact(wave_chunks)?;
    summaries.resize(wave_chunks, ChunkSummary::default());
    let mut plans: Vec<ChunkPlan> = try_vec_exact(wave_chunks)?;
    let mut results: Vec<ChunkResult> = try_vec_exact(wave_chunks)?;
    results.resize_with(wave_chunks, ChunkResult::default);

    let batch = if part.chunk_size < 4096 { 8 } else { 1 };
    let mut carry = Phase1bCarry {
        esc_in: 0,
        str_in: false,
        prev_ends_scalar: false,
        prev_q: usize::MAX,
        tape_cursor: 0,
    };
    let (mut prev_wave_last_plan, mut pda) = (None, Phase2bState::new()?);
    let (mut tape_buf, mut counts, mut w_start) = (ParallelTapeBuf::empty(), Vec::new(), 0usize);

    while w_start < part.num_chunks {
        let wave_len = (part.num_chunks - w_start).min(wave_chunks);
        let w_end = w_start + wave_len;
        let has_more_waves = w_end < part.num_chunks;

        let init_blocks = AtomicUsize::new(0);
        {
            let masks_shared = DisjointBuf::from_slice(&mut masks_buf);
            let bs_shared = DisjointBuf::from_slice(&mut bs_ctrl_buf);
            let sum_shared = DisjointBuf::from_slice(&mut summaries[..wave_len]);
            if parallel_chunks(exec, cancel, wave_len, batch, |c_local| {
                let c_global = w_start + c_local;
                let (cs, ce) = part.bounds(c_global, src.len());
                let nblk = (ce - cs).div_ceil(64);
                // SAFETY: Each chunk `c_local` maps to disjoint slices of all three buffers.
                let sum = scan_parallel_chunk_with_tier::<BUILD>(
                    tier,
                    src,
                    cs,
                    ce,
                    doc_start,
                    c_global + 1 == part.num_chunks,
                    0,
                    unsafe { masks_shared.slice_mut(c_local * part.blocks_per_full_chunk, nblk) },
                    unsafe { bs_shared.slice_mut(c_local * bs_words_per_chunk, nblk.div_ceil(64)) },
                );
                // SAFETY: Each chunk `c_local` maps to its own disjoint slot in `sum_shared`.
                unsafe { *sum_shared.get_mut(c_local) = sum };
                init_blocks.fetch_add(nblk, Ordering::Release);
            }) {
                return Err(ParseError::new(0, ParseErrorKind::Cancelled));
            }
        }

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
        assert!(
            wave_blocks <= masks_buf.len() && init_blocks.load(Ordering::Acquire) == wave_blocks,
            "Phase 1A did not initialize all wave BlockMasks slots"
        );
        // SAFETY: Every element in `0..wave_blocks` was initialized by Phase 1A for this wave.
        let masks_init: &[BlockMasks] = unsafe {
            core::slice::from_raw_parts(masks_buf.as_ptr().cast::<BlockMasks>(), wave_blocks)
        };
        if BUILD {
            tape_buf = ParallelTapeBuf::new(carry.tape_cursor as usize)
                .map_err(|k| ParseError::new(0, k))?;
        }

        {
            let tape_shared = tape_buf.disjoint();
            let res_shared = DisjointBuf::from_slice(&mut results[..wave_len]);
            let (plans_ref, bs_ctrl_ref, prev_wave_last, wave_has_giant_num) = (
                &plans,
                &bs_ctrl_buf,
                prev_wave_last_plan,
                pda.has_giant_num(),
            );
            if parallel_chunks(exec, cancel, wave_len, batch, |c_local| {
                let slice = if BUILD {
                    // SAFETY: `[tape_base..tape_base + node_count]` is disjoint per chunk.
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
                    unsafe { res_shared.get_mut(c_local) },
                );
            }) {
                return Err(ParseError::new(0, ParseErrorKind::Cancelled));
            }
        }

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
        for (c, (p, r)) in plans.iter().zip(results.iter()).enumerate() {
            assert_eq!(
                r.written_nodes, p.node_count,
                "chunk {c}: written_nodes={} != node_count={}",
                r.written_nodes, p.node_count
            );
        }
        // SAFETY: `pda.finish` proved strict validity and every tape slot was initialized.
        Ok(Some(unsafe {
            tape_buf.finish(src, Vec::new(), counts, root_close)
        }))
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
        // Empty arrays (with whitespace and explicit allow_bom handling).
        assert_eq!(split_root_array_ranges(b"[]", 64, false), Some(Vec::new()));
        assert_eq!(split_root_array_ranges(b"[]", 64, true), Some(Vec::new()));
        assert_eq!(
            split_root_array_ranges(b"\xEF\xBB\xBF  [ \n\t ]  ", 64, false),
            None
        );
        assert_eq!(
            split_root_array_ranges(b"\xEF\xBB\xBF  [ \n\t ]  ", 64, true),
            Some(Vec::new())
        );
        let bom_non_empty = b"\xEF\xBB\xBF[1, 2]";
        assert_eq!(split_root_array_ranges(bom_non_empty, 1, false), None);
        let bom_ranges = split_root_array_ranges(bom_non_empty, 1, true).expect("BOM allowed");
        assert_eq!(bom_ranges, vec![4..5, 7..8]);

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
                split_root_array_ranges(bad, 1, false),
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
        let single = split_root_array_ranges(doc, 1, false).expect("valid root array");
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
        let grouped = split_root_array_ranges(doc, 45, false).expect("valid grouped split");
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
            let ranges =
                split_root_array_ranges(bytes, 1, false).expect("valid multi-window array");
            assert_eq!(ranges.len(), 3, "expected 3 elements at pad={pad}");
            assert_eq!(&bytes[ranges[1].clone()], br#"{"b":[1,2,3]}"#);
            assert_eq!(&bytes[ranges[2].clone()], br#"{"c":"ok"}"#);
        }
    }

    #[test]
    fn rectify_escaped_quote_matches_full_rescan_bit_for_bit() {
        let tier = detect_tier().clamp_supported();
        let suffixes: &[&[u8]] = &[
            b"",
            b"abc",
            b"abc\"def",
            b"\", \"k\": [1, 2, 3], \"s\": \"hi\"}",
            b"\"1234567890123456789012345678901234567890123456789012345678901234567890",
            b"   {\"a\": [true, false, null, 42, \"x\\\"y\"]}   \"tail",
            b"\"\"\"\"\"\"\"\"\"\"",
        ];
        for r_prefix in [0usize, 1, 2, 3, 62, 63, 64, 65, 127, 128] {
            for &suf in suffixes {
                for repeat_tail in [0usize, 1, 2] {
                    let mut chunk = vec![b'\\'; r_prefix];
                    chunk.push(b'"');
                    chunk.extend_from_slice(suf);
                    for _ in 0..repeat_tail {
                        chunk.extend_from_slice(b",\"k\":[1,{\"x\":\"y\"},true]");
                    }
                    let nblk = chunk.len().div_ceil(64);
                    let wlen = nblk.div_ceil(64);

                    let check_mode = |is_build: bool| {
                        let mut m0 = vec![MaybeUninit::<BlockMasks>::uninit(); nblk];
                        let mut b0 = vec![0u64; wlen];
                        let mut m1 = vec![MaybeUninit::<BlockMasks>::uninit(); nblk];
                        let mut b1 = vec![0u64; wlen];
                        let (mut s0, s1) = if is_build {
                            (
                                scan_parallel_chunk_with_tier::<true>(
                                    tier,
                                    &chunk,
                                    0,
                                    chunk.len(),
                                    0,
                                    true,
                                    0,
                                    &mut m0,
                                    &mut b0,
                                ),
                                scan_parallel_chunk_with_tier::<true>(
                                    tier,
                                    &chunk,
                                    0,
                                    chunk.len(),
                                    0,
                                    true,
                                    1,
                                    &mut m1,
                                    &mut b1,
                                ),
                            )
                        } else {
                            (
                                scan_parallel_chunk_with_tier::<false>(
                                    tier,
                                    &chunk,
                                    0,
                                    chunk.len(),
                                    0,
                                    true,
                                    0,
                                    &mut m0,
                                    &mut b0,
                                ),
                                scan_parallel_chunk_with_tier::<false>(
                                    tier,
                                    &chunk,
                                    0,
                                    chunk.len(),
                                    0,
                                    true,
                                    1,
                                    &mut m1,
                                    &mut b1,
                                ),
                            )
                        };
                        let ok = if is_build {
                            rectify_escaped_quote_chunk::<true>(
                                &chunk,
                                0,
                                chunk.len(),
                                &mut s0,
                                &mut m0,
                            )
                        } else {
                            rectify_escaped_quote_chunk::<false>(
                                &chunk,
                                0,
                                chunk.len(),
                                &mut s0,
                                &mut m0,
                            )
                        };
                        if !ok {
                            return;
                        }
                        assert_eq!(
                            (
                                s0.nodes_if_str0,
                                s0.nodes_if_str1,
                                s0.r_prefix,
                                s0.r_suffix,
                                s0.first_quote_0,
                                s0.last_quote_0,
                                s0.num_blocks,
                                s0.b_star,
                                s0.flags,
                            ),
                            (
                                s1.nodes_if_str0,
                                s1.nodes_if_str1,
                                s1.r_prefix,
                                s1.r_suffix,
                                s1.first_quote_0,
                                s1.last_quote_0,
                                s1.num_blocks,
                                s1.b_star,
                                s1.flags,
                            ),
                            "ChunkSummary mismatch (build={is_build}, r={r_prefix}, len={})",
                            chunk.len()
                        );
                        for i in 0..nblk {
                            // SAFETY: Both buffers were initialized by `scan_parallel_chunk_with_tier`.
                            let (a, b) = unsafe { (m0[i].assume_init(), m1[i].assume_init()) };
                            assert_eq!(
                                (a.q_unesc, a.tok0, a.tok1, a.special),
                                (b.q_unesc, b.tok0, b.tok1, b.special),
                                "BlockMasks[{i}] mismatch (build={is_build}, r={r_prefix}, len={})",
                                chunk.len()
                            );
                        }
                    };
                    check_mode(false);
                    check_mode(true);
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "did not complete all chunks")]
    fn parallel_validate_panics_when_executor_skips_chunks() {
        use crate::host::NeverCancel;

        struct NoopExecutor;
        impl Executor for NoopExecutor {
            fn parallelism(&self) -> usize {
                4
            }
            fn run_parallel(&self, _workers: usize, _task: &(dyn Fn(usize, usize) + Sync)) {}
        }

        let src = b"[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32]";
        let _ = validate_parallel_with_tier_and_chunk(
            src,
            ParseOptions::default(),
            &NoopExecutor,
            &NeverCancel,
            detect_tier(),
            64,
        );
    }
}
