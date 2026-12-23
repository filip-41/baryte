//! Phase 2A parallel per-chunk token validation, L1D container folding, and direct-to-tape writes.

use alloc::vec::Vec;
use core::mem::MaybeUninit;

use crate::kern::json::BlockMasks;
use crate::model::parallel::{ChunkTapeWriter, DepthPeak};
use crate::model::{
    ChildCount, INLINE_DEPTH, MAX_SCALAR_LEN, Node, NodeKind, NodeRole, ParseError, ParseErrorKind,
    node_flags,
};

use super::boundary::{
    NumDfaState, find_close_quote_in_chunk, find_str_chunk_resume, is_scalar_byte_outside,
    node_flags_from_str_bits, num_dfa_run_slice, scan_literal_at, scan_number_at,
    validate_string_span_fast,
};
use super::{ChunkPlan, ChunkResult, PdaState, SkelEvent};

/// Fast branchless single-block or 2-block pure-ASCII string check (zero byte loads from `src`).
/// Returns `Some((close_blk, close_bit, byte_len))` when the string closes within `b_idx..=b_idx+1`
/// with zero escapes, control chars, or non-ASCII bytes.
#[inline(always)]
fn try_fast_ascii_string(
    masks: &[BlockMasks],
    b_idx: usize,
    bit: usize,
) -> Option<(usize, usize, u32)> {
    let bm = &masks[b_idx];
    if bit < 63 {
        let lo_mask = !0u64 << (bit + 1);
        let rem_q = bm.q_unesc & lo_mask;
        if rem_q != 0 {
            let span_mask = (rem_q.wrapping_sub(1) & !rem_q) & lo_mask;
            if (bm.special & span_mask) == 0 {
                let close_bit = rem_q.trailing_zeros() as usize;
                return Some((b_idx, close_bit, (close_bit - bit - 1) as u32));
            }
            return None;
        }
        if (bm.special & lo_mask) != 0 {
            return None;
        }
    }
    // Check next 64 B block for short pure-ASCII strings straddling a 64 B boundary.
    let nb = b_idx + 1;
    if nb < masks.len() {
        let nbm = &masks[nb];
        let nq = nbm.q_unesc;
        if nq != 0 {
            let span_mask = nq.wrapping_sub(1) & !nq;
            if (nbm.special & span_mask) == 0 {
                let close_bit = nq.trailing_zeros() as usize;
                return Some((nb, close_bit, (63 - bit + close_bit) as u32));
            }
        }
    }
    None
}

/// Counts consecutive bytes equal to `ch` starting at `src[start]` up to `end` using 8-byte SWAR.
#[inline(always)]
fn count_byte_run(src: &[u8], start: usize, end: usize, ch: u8) -> usize {
    let pat = u64::from_ne_bytes([ch; 8]);
    let base = src.as_ptr();
    let mut p = start;
    while end - p >= 8 {
        // SAFETY: `p + 8 <= end <= src.len()`.
        let w = unsafe { base.add(p).cast::<u64>().read_unaligned() };
        if w != pat {
            p += ((w ^ pat).trailing_zeros() >> 3) as usize;
            return p - start;
        }
        p += 8;
    }
    while p < end && src[p] == ch {
        p += 1;
    }
    p - start
}

/// Build-only per-frame metadata (8 bytes); zero-touched when `BUILD == false`.
#[derive(Clone, Copy)]
struct BuildFrame {
    open_node_idx: u32,
    children: u32,
}

/// Local L1D container stack with parallel 1-byte `kinds` (`b']'` / `b'}'`) for 8-byte SWAR
/// bracket-run compression and zero `BuildFrame` overhead in `!BUILD` (`validate`) mode.
struct LocalStack<const BUILD: bool> {
    kinds: [MaybeUninit<u8>; INLINE_DEPTH],
    open_rels: [MaybeUninit<u32>; INLINE_DEPTH],
    frames: [MaybeUninit<BuildFrame>; INLINE_DEPTH],
    kinds_ovf: Vec<u8>,
    open_rels_ovf: Vec<u32>,
    frames_ovf: Vec<BuildFrame>,
    len: usize,
    root_from_d0: bool,
}

impl<const BUILD: bool> LocalStack<BUILD> {
    #[inline(always)]
    fn new() -> Self {
        Self {
            kinds: [const { MaybeUninit::uninit() }; INLINE_DEPTH],
            open_rels: [const { MaybeUninit::uninit() }; INLINE_DEPTH],
            frames: [const { MaybeUninit::uninit() }; INLINE_DEPTH],
            kinds_ovf: Vec::new(),
            open_rels_ovf: Vec::new(),
            frames_ovf: Vec::new(),
            len: 0,
            root_from_d0: false,
        }
    }

    #[inline(always)]
    const fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    fn push(&mut self, open_rel: u32, open_node_idx: u32, is_obj: bool, from_d0: bool) -> bool {
        if self.len == 0 {
            self.root_from_d0 = from_d0;
        }
        let close_b = if is_obj { b'}' } else { b']' };
        if self.len < INLINE_DEPTH {
            // SAFETY: Checked `self.len < INLINE_DEPTH`.
            unsafe {
                self.kinds.get_unchecked_mut(self.len).write(close_b);
                self.open_rels.get_unchecked_mut(self.len).write(open_rel);
                if BUILD {
                    self.frames.get_unchecked_mut(self.len).write(BuildFrame {
                        open_node_idx,
                        children: 0,
                    });
                }
            }
        } else {
            if self.kinds_ovf.try_reserve(1).is_err()
                || self.open_rels_ovf.try_reserve(1).is_err()
                || (BUILD && self.frames_ovf.try_reserve(1).is_err())
            {
                return false;
            }
            self.kinds_ovf.push(close_b);
            self.open_rels_ovf.push(open_rel);
            if BUILD {
                self.frames_ovf.push(BuildFrame {
                    open_node_idx,
                    children: 0,
                });
            }
        }
        self.len += 1;
        true
    }

    /// Pushes `run_len` nested `Array` opens (`[`) starting at `start_rel`. Returns `false` on OOM.
    #[inline(always)]
    fn push_array_run(&mut self, start_rel: u32, first_node_idx: u32, run_len: usize) -> bool {
        if run_len == 0 {
            return true;
        }
        debug_assert!(self.len > 0);
        if BUILD {
            self.inc_top_children();
        }
        let cur_len = self.len;
        let end_len = cur_len + run_len;
        if end_len <= INLINE_DEPTH {
            // SAFETY: `cur_len + run_len <= INLINE_DEPTH`.
            unsafe {
                core::ptr::write_bytes(
                    self.kinds.as_mut_ptr().add(cur_len).cast::<u8>(),
                    b']',
                    run_len,
                );
                let rel_ptr = self.open_rels.as_mut_ptr().add(cur_len).cast::<u32>();
                let mut i = 0usize;
                while i + 4 <= run_len {
                    let r = start_rel + i as u32;
                    rel_ptr.add(i).write(r);
                    rel_ptr.add(i + 1).write(r + 1);
                    rel_ptr.add(i + 2).write(r + 2);
                    rel_ptr.add(i + 3).write(r + 3);
                    i += 4;
                }
                while i < run_len {
                    rel_ptr.add(i).write(start_rel + i as u32);
                    i += 1;
                }
                if BUILD {
                    let f_ptr = self.frames.as_mut_ptr().add(cur_len);
                    let last = run_len - 1;
                    let mut j = 0usize;
                    while j + 4 <= last {
                        let ni = first_node_idx + j as u32;
                        (*f_ptr.add(j)).write(BuildFrame {
                            open_node_idx: ni,
                            children: 1,
                        });
                        (*f_ptr.add(j + 1)).write(BuildFrame {
                            open_node_idx: ni + 1,
                            children: 1,
                        });
                        (*f_ptr.add(j + 2)).write(BuildFrame {
                            open_node_idx: ni + 2,
                            children: 1,
                        });
                        (*f_ptr.add(j + 3)).write(BuildFrame {
                            open_node_idx: ni + 3,
                            children: 1,
                        });
                        j += 4;
                    }
                    while j < last {
                        (*f_ptr.add(j)).write(BuildFrame {
                            open_node_idx: first_node_idx + j as u32,
                            children: 1,
                        });
                        j += 1;
                    }
                    (*f_ptr.add(last)).write(BuildFrame {
                        open_node_idx: first_node_idx + last as u32,
                        children: 0,
                    });
                }
            }
            self.len = end_len;
            return true;
        }
        let need = end_len - INLINE_DEPTH;
        if need > self.kinds_ovf.len() {
            let extra = need - self.kinds_ovf.len();
            if self.kinds_ovf.try_reserve(extra).is_err()
                || self.open_rels_ovf.try_reserve(extra).is_err()
                || (BUILD && self.frames_ovf.try_reserve(extra).is_err())
            {
                return false;
            }
        }
        let last = run_len - 1;
        for i in 0..run_len {
            let rel = start_rel + i as u32;
            let ni = first_node_idx + i as u32;
            let ch = u32::from(i < last);
            if self.len < INLINE_DEPTH {
                // SAFETY: Checked `self.len < INLINE_DEPTH`.
                unsafe {
                    self.kinds.get_unchecked_mut(self.len).write(b']');
                    self.open_rels.get_unchecked_mut(self.len).write(rel);
                    if BUILD {
                        self.frames.get_unchecked_mut(self.len).write(BuildFrame {
                            open_node_idx: ni,
                            children: ch,
                        });
                    }
                }
            } else {
                self.kinds_ovf.push(b']');
                self.open_rels_ovf.push(rel);
                if BUILD {
                    self.frames_ovf.push(BuildFrame {
                        open_node_idx: ni,
                        children: ch,
                    });
                }
            }
            self.len += 1;
        }
        true
    }

    #[inline(always)]
    fn top_close_byte(&self) -> u8 {
        debug_assert!(self.len > 0);
        let idx = self.len - 1;
        if idx < INLINE_DEPTH {
            // SAFETY: `idx < self.len` was initialized on push.
            unsafe { self.kinds.get_unchecked(idx).assume_init() }
        } else {
            self.kinds_ovf[idx - INLINE_DEPTH]
        }
    }

    #[inline(always)]
    fn top_is_obj(&self) -> bool {
        self.top_close_byte() == b'}'
    }

    #[inline(always)]
    fn inc_top_children(&mut self) {
        if BUILD {
            debug_assert!(self.len > 0);
            let idx = self.len - 1;
            if idx < INLINE_DEPTH {
                // SAFETY: `idx < self.len` was initialized on push when `BUILD`.
                unsafe {
                    self.frames
                        .get_unchecked_mut(idx)
                        .assume_init_mut()
                        .children += 1;
                }
            } else {
                self.frames_ovf[idx - INLINE_DEPTH].children += 1;
            }
        }
    }

    #[inline(always)]
    fn pop(&mut self) -> (u32, BuildFrame) {
        debug_assert!(self.len > 0);
        self.len -= 1;
        if self.len < INLINE_DEPTH {
            // SAFETY: `self.len` was initialized on push.
            unsafe {
                let rel = self.open_rels.get_unchecked(self.len).assume_init();
                let bf = if BUILD {
                    self.frames.get_unchecked(self.len).assume_init()
                } else {
                    BuildFrame {
                        open_node_idx: 0,
                        children: 0,
                    }
                };
                (rel, bf)
            }
        } else {
            let _ = self.kinds_ovf.pop();
            let rel = self.open_rels_ovf.pop().unwrap_or(0);
            let bf = if BUILD {
                self.frames_ovf.pop().unwrap_or(BuildFrame {
                    open_node_idx: 0,
                    children: 0,
                })
            } else {
                BuildFrame {
                    open_node_idx: 0,
                    children: 0,
                }
            };
            (rel, bf)
        }
    }

    /// Pops consecutive local closes (`]` / `}`), using 8-byte SWAR for pure `]` runs.
    /// Returns `(new_p, last_popped_open_rel, ok)` where `ok == false` signals OOM.
    #[inline(always)]
    fn pop_close_run(
        &mut self,
        src: &[u8],
        start_p: usize,
        e_c: usize,
        writer: &mut ChunkTapeWriter<'_>,
        local_counts: &mut Vec<ChildCount>,
    ) -> (usize, u32, bool) {
        const ALL_RBRACK: u64 = 0x5D5D_5D5D_5D5D_5D5D;
        let max_ch = u32::from(node_flags::CONTAINER_MAX_CHILDREN);
        let mut p = start_p;
        let mut last_rel = 0u32;

        if self.len <= INLINE_DEPTH && self.len > 8 && e_c - p >= 8 {
            let src_ptr = src.as_ptr();
            let kinds_ptr = self.kinds.as_ptr();
            while self.len > 8 && e_c - p >= 8 {
                // SAFETY: `p + 8 <= e_c <= src.len()` and `self.len - 8..self.len <= INLINE_DEPTH`.
                let (pw, kw) = unsafe {
                    (
                        src_ptr.add(p).cast::<u64>().read_unaligned(),
                        kinds_ptr.add(self.len - 8).cast::<u64>().read_unaligned(),
                    )
                };
                if (pw ^ ALL_RBRACK) | (kw ^ ALL_RBRACK) != 0 {
                    break;
                }
                if BUILD {
                    let base_i = self.len - 8;
                    // SAFETY: `base_i..base_i + 8 < INLINE_DEPTH` are initialized.
                    let fs = unsafe {
                        [
                            self.frames.get_unchecked(base_i + 7).assume_init(),
                            self.frames.get_unchecked(base_i + 6).assume_init(),
                            self.frames.get_unchecked(base_i + 5).assume_init(),
                            self.frames.get_unchecked(base_i + 4).assume_init(),
                            self.frames.get_unchecked(base_i + 3).assume_init(),
                            self.frames.get_unchecked(base_i + 2).assume_init(),
                            self.frames.get_unchecked(base_i + 1).assume_init(),
                            self.frames.get_unchecked(base_i).assume_init(),
                        ]
                    };
                    if (fs[0].children
                        | fs[1].children
                        | fs[2].children
                        | fs[3].children
                        | fs[4].children
                        | fs[5].children
                        | fs[6].children
                        | fs[7].children)
                        < max_ch
                    {
                        for f in fs {
                            writer.patch_local_array_small(f.open_node_idx, f.children);
                        }
                    } else {
                        for f in fs {
                            if !writer.patch_local_close(f.open_node_idx, f.children, local_counts)
                            {
                                return (p, last_rel, false);
                            }
                        }
                    }
                }
                self.len -= 8;
                p += 8;
            }
        }

        while self.len > 0 && p < e_c {
            if src[p] != self.top_close_byte() {
                break;
            }
            let (rel, bf) = self.pop();
            last_rel = rel;
            if BUILD && !writer.patch_local_close(bf.open_node_idx, bf.children, local_counts) {
                return (p, last_rel, false);
            }
            p += 1;
        }
        (p, last_rel, true)
    }

    #[inline(always)]
    fn get_open_rel(&self, idx: usize) -> u32 {
        debug_assert!(idx < self.len);
        if idx < INLINE_DEPTH {
            // SAFETY: `idx < self.len` was initialized on push.
            unsafe { self.open_rels.get_unchecked(idx).assume_init() }
        } else {
            self.open_rels_ovf[idx - INLINE_DEPTH]
        }
    }

    #[inline(always)]
    fn get_is_obj(&self, idx: usize) -> bool {
        debug_assert!(idx < self.len);
        let b = if idx < INLINE_DEPTH {
            // SAFETY: `idx < self.len` was initialized on push.
            unsafe { self.kinds.get_unchecked(idx).assume_init() }
        } else {
            self.kinds_ovf[idx - INLINE_DEPTH]
        };
        b == b'}'
    }

    #[inline(always)]
    fn get_build_frame(&self, idx: usize) -> BuildFrame {
        if !BUILD {
            return BuildFrame {
                open_node_idx: 0,
                children: 0,
            };
        }
        debug_assert!(idx < self.len);
        if idx < INLINE_DEPTH {
            // SAFETY: `idx < self.len` was initialized on push when `BUILD`.
            unsafe { self.frames.get_unchecked(idx).assume_init() }
        } else {
            self.frames_ovf[idx - INLINE_DEPTH]
        }
    }

    /// Flushes remaining open local frames into `skeleton`, run-length compressing consecutive
    /// `[` opens (`open_rel + 1`, `open_node_idx + 1`, `children == 1`) into `UnmatchedOpenRun`.
    /// Always emits `from_depth_zero: i == 0` so Phase 2B counts `lstack[0]` in its parent.
    fn flush_unmatched_opens(&self, s_c: usize, skeleton: &mut Vec<SkelEvent>) -> bool {
        let mut i = 0usize;
        while i < self.len {
            let from_d0 = i == 0;
            let is_obj = self.get_is_obj(i);
            let rel0 = self.get_open_rel(i);
            let bf0 = self.get_build_frame(i);
            if !is_obj && (!BUILD || bf0.children == 1) && i + 1 < self.len {
                let mut end = i + 1;
                while end < self.len {
                    if self.get_is_obj(end) {
                        break;
                    }
                    let delta = (end - i) as u32;
                    if self.get_open_rel(end) != rel0 + delta {
                        break;
                    }
                    let bf = self.get_build_frame(end);
                    if BUILD && bf.open_node_idx != bf0.open_node_idx + delta {
                        break;
                    }
                    end += 1;
                    if BUILD && bf.children != 1 {
                        break;
                    }
                }
                let cnt = end - i;
                if cnt >= 2 {
                    if skeleton.try_reserve(1).is_err() {
                        return false;
                    }
                    let tail_children = self.get_build_frame(end - 1).children;
                    skeleton.push(SkelEvent::UnmatchedOpenRun {
                        pos: s_c + rel0 as usize,
                        count: cnt as u32,
                        node_idx: bf0.open_node_idx,
                        tail_children,
                        from_depth_zero: from_d0,
                    });
                    i = end;
                    continue;
                }
            }
            if skeleton.try_reserve(1).is_err() {
                return false;
            }
            skeleton.push(SkelEvent::UnmatchedOpen {
                pos: s_c + rel0 as usize,
                is_obj,
                node_idx: bf0.open_node_idx,
                local_children: bf0.children,
                from_depth_zero: from_d0,
            });
            i += 1;
        }
        true
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OuterMode {
    Unknown,
    UnknownAfterComma,
    UnknownAfterCommaStr,
    LockedObj(PdaState),
    LockedArr(PdaState),
}

/// Tracks `local_depth == 0` outer-container context and folds locked `ObjRun`/`ArrRun` runs.
struct OuterCtx {
    mode: OuterMode,
    run_children: u32,
}

impl OuterCtx {
    #[inline(always)]
    const fn new() -> Self {
        Self {
            mode: OuterMode::Unknown,
            run_children: 0,
        }
    }

    #[inline(always)]
    fn flush(&mut self, skeleton: &mut Vec<SkelEvent>) {
        if let OuterMode::LockedObj(st) | OuterMode::LockedArr(st) = self.mode {
            skeleton.push(SkelEvent::FoldedRun {
                add_children: self.run_children,
                end_state: st,
            });
            self.run_children = 0;
        }
    }

    #[inline(always)]
    fn on_str(
        &mut self,
        open_pos: usize,
        end: usize,
        node_idx: u32,
        is_key: bool,
        skeleton: &mut Vec<SkelEvent>,
    ) {
        match self.mode {
            OuterMode::Unknown => skeleton.push(SkelEvent::Str {
                open_pos,
                end,
                node_idx,
            }),
            OuterMode::UnknownAfterComma => {
                skeleton.push(SkelEvent::Str {
                    open_pos,
                    end,
                    node_idx,
                });
                self.mode = OuterMode::UnknownAfterCommaStr;
            }
            OuterMode::UnknownAfterCommaStr => {
                skeleton.push(SkelEvent::Str {
                    open_pos,
                    end,
                    node_idx,
                });
                self.mode = OuterMode::Unknown;
            }
            OuterMode::LockedObj(_) => {
                if is_key {
                    self.mode = OuterMode::LockedObj(PdaState::ObjAfterKey);
                } else {
                    self.run_children += 1;
                    self.mode = OuterMode::LockedObj(PdaState::ObjAfterVal);
                }
            }
            OuterMode::LockedArr(_) => {
                self.run_children += 1;
                self.mode = OuterMode::LockedArr(PdaState::ArrAfterVal);
            }
        }
    }

    #[inline(always)]
    fn on_val(&mut self, pos: usize, end: usize, skeleton: &mut Vec<SkelEvent>) {
        match self.mode {
            OuterMode::Unknown => skeleton.push(SkelEvent::Val { pos, end }),
            OuterMode::UnknownAfterComma => {
                skeleton.push(SkelEvent::Val { pos, end });
                self.mode = OuterMode::LockedArr(PdaState::ArrAfterVal);
                self.run_children = 0;
            }
            OuterMode::UnknownAfterCommaStr => {
                skeleton.push(SkelEvent::Val { pos, end });
                self.mode = OuterMode::Unknown;
            }
            OuterMode::LockedObj(_) => {
                self.run_children += 1;
                self.mode = OuterMode::LockedObj(PdaState::ObjAfterVal);
            }
            OuterMode::LockedArr(_) => {
                self.run_children += 1;
                self.mode = OuterMode::LockedArr(PdaState::ArrAfterVal);
            }
        }
    }
}

/// Resolves boundary-straddling strings or unquoted scalars entering chunk `c`.
/// Returns `Some(start_pos)` inside `[s_c, e_c)` where token iteration should begin, or `None`
/// if chunk `c` is fully consumed (or encountered a head string error recorded in `res`).
fn resolve_chunk_head(
    src: &[u8],
    plans: &[ChunkPlan],
    masks: &[BlockMasks],
    bs_ctrl: &[u64],
    c: usize,
    res: &mut ChunkResult,
) -> Option<usize> {
    let plan = plans[c];
    let s_c = plan.start;
    let e_c = plan.end;
    if s_c >= e_c {
        return None;
    }

    // Interior `all_scalar` chunk of a multi-chunk number (only after a number head, never `true|123`).
    if c > 0 && !plan.str_in && plan.all_scalar && plan.prev_ends_scalar {
        let is_giant_cont = if plans[c - 1].all_scalar {
            true
        } else {
            let prev_start = plans[c - 1].start;
            let mut ts = s_c;
            while ts > prev_start && is_scalar_byte_outside(src[ts - 1]) {
                ts -= 1;
            }
            ts < s_c && (src[ts] == b'-' || src[ts].wrapping_sub(b'0') < 10)
        };
        if is_giant_cont {
            return None;
        }
    }

    // 1. Straddling string entering chunk `c`.
    if plan.str_in {
        let mut first_q = None;
        for (b_idx, bm) in masks.iter().enumerate() {
            if bm.q_unesc != 0 {
                first_q = Some(s_c + (b_idx << 6) + (bm.q_unesc.trailing_zeros() as usize));
                break;
            }
        }
        let seg_end = first_q.unwrap_or(e_c);
        let resume = find_str_chunk_resume(src, plans, c, seg_end);
        match validate_string_span_fast(
            src,
            s_c,
            masks,
            bs_ctrl,
            resume,
            seg_end,
            plan.check_utf8,
            plan.has_bs_or_ctrl,
        ) {
            Ok(seg_flags) => res.head_str_flags = seg_flags,
            Err(err) => {
                res.head_str_err = Some(err);
                return None;
            }
        }
        return match first_q {
            Some(close_q) if close_q + 1 < e_c => {
                res.head_str_closed = true;
                Some(close_q + 1)
            }
            Some(_) => {
                res.head_str_closed = true;
                None
            }
            None => None,
        };
    }

    // 2. Unquoted scalar straddling `s_c` from chunk `c - 1`.
    if plan.prev_ends_scalar && is_scalar_byte_outside(src[s_c]) {
        // Only skip giant-number tail when `GiantNumStart` was actually active in chunk `c - 1`
        // (i.e. `c >= 2 && plans[c - 1].all_scalar && plans[c - 1].prev_ends_scalar`).
        if c >= 2 && plans[c - 1].all_scalar && plans[c - 1].prev_ends_scalar {
            let mut q = s_c;
            while q < e_c && is_scalar_byte_outside(src[q]) {
                q += 1;
            }
            return (q < e_c).then_some(q);
        }
        // Scan back to `plans[c - 1].start` (bounded by `chunk_size`, never truncated at 64 B!).
        let prev_start = plans[c - 1].start;
        let mut tok_start = s_c;
        while tok_start > prev_start && is_scalar_byte_outside(src[tok_start - 1]) {
            tok_start -= 1;
        }
        let first = src[tok_start];
        let end_opt = if first == b'-' || first.wrapping_sub(b'0') < 10 {
            scan_number_at(src, tok_start).ok().map(|(e, _)| e)
        } else if first == b't' || first == b'f' || first == b'n' {
            scan_literal_at(src, tok_start).ok().map(|(e, _)| e)
        } else {
            None
        };
        return match end_opt {
            Some(tok_end) if tok_end >= s_c => (tok_end < e_c).then_some(tok_end),
            Some(_) => Some(s_c),
            None => None,
        };
    }

    Some(s_c)
}

/// Phase 2A parallel worker dispatch specialized on `STR_IN` to eliminate per-block branching.
pub(super) fn process_chunk_phase2<const BUILD: bool>(
    src: &[u8],
    plans: &[ChunkPlan],
    all_masks: &[BlockMasks],
    all_bs_ctrl: &[u64],
    c: usize,
    tape_slice: &mut [MaybeUninit<Node>],
) -> ChunkResult {
    if plans[c].str_in {
        process_chunk_phase2_inner::<BUILD, true>(src, plans, all_masks, all_bs_ctrl, c, tape_slice)
    } else {
        process_chunk_phase2_inner::<BUILD, false>(
            src,
            plans,
            all_masks,
            all_bs_ctrl,
            c,
            tape_slice,
        )
    }
}

#[inline(always)]
fn mask_word<const STR_IN: bool>(bm: &BlockMasks) -> u64 {
    if STR_IN { bm.tok1 } else { bm.tok0 }
}

enum StrAction {
    Continue(usize),
    BreakChunk,
    ReturnEarly,
}

/// Cold handler for multi-block, escaped, UTF-8, or cross-chunk strings.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn handle_general_string<const BUILD: bool>(
    src: &[u8],
    plan: ChunkPlan,
    masks: &[BlockMasks],
    bs_ctrl: &[u64],
    pos: usize,
    is_key: bool,
    needs_head_check: bool,
    is_locked_ctx: bool,
    lstack: &mut LocalStack<BUILD>,
    local_state: &mut PdaState,
    outer: &mut OuterCtx,
    writer: &mut ChunkTapeWriter<'_>,
    res: &mut ChunkResult,
) -> StrAction {
    let s_c = plan.start;
    let e_c = plan.end;

    let emit_str_err = |res: &mut ChunkResult,
                        lstack: &LocalStack<BUILD>,
                        outer: &mut OuterCtx,
                        err_pos: usize,
                        kind: ParseErrorKind| {
        if needs_head_check {
            res.skeleton.push(SkelEvent::StrErr {
                open_pos: pos,
                err_pos,
                kind,
            });
        } else if !lstack.is_empty() && lstack.root_from_d0 {
            res.skeleton.push(SkelEvent::OpenContainerErr {
                open_pos: s_c + lstack.get_open_rel(0) as usize,
                err_pos,
                kind,
            });
        } else {
            if lstack.is_empty() {
                outer.flush(&mut res.skeleton);
            }
            res.skeleton.push(SkelEvent::LocalErr { err_pos, kind });
        }
    };

    let (close_q, spans_next) = match find_close_quote_in_chunk(s_c, masks, pos) {
        Some(cq) => (cq, false),
        None => {
            if plan.next_quote_after == usize::MAX {
                let tail_res = validate_string_span_fast(
                    src,
                    s_c,
                    masks,
                    bs_ctrl,
                    pos + 1,
                    e_c,
                    plan.check_utf8,
                    plan.has_bs_or_ctrl,
                );
                if let Err(err) = tail_res {
                    emit_str_err(res, lstack, outer, err.offset as usize, err.kind);
                } else if !lstack.is_empty() && lstack.root_from_d0 {
                    if !lstack.flush_unmatched_opens(s_c, &mut res.skeleton) {
                        res.oom = true;
                        return StrAction::ReturnEarly;
                    }
                    res.skeleton.push(SkelEvent::SetState {
                        state: *local_state,
                    });
                    res.skeleton.push(SkelEvent::StrUnclosed {
                        open_pos: pos,
                        is_locked: true,
                    });
                } else {
                    if lstack.is_empty() && is_locked_ctx {
                        outer.flush(&mut res.skeleton);
                    }
                    res.skeleton.push(SkelEvent::StrUnclosed {
                        open_pos: pos,
                        is_locked: is_locked_ctx,
                    });
                }
                return StrAction::ReturnEarly;
            }
            (plan.next_quote_after, true)
        }
    };

    let seg_end = if spans_next { e_c } else { close_q };
    let seg_flags = match validate_string_span_fast(
        src,
        s_c,
        masks,
        bs_ctrl,
        pos + 1,
        seg_end,
        plan.check_utf8,
        plan.has_bs_or_ctrl,
    ) {
        Ok(fl) => fl,
        Err(err) => {
            emit_str_err(res, lstack, outer, err.offset as usize, err.kind);
            return StrAction::ReturnEarly;
        }
    };

    let slen = close_q - (pos + 1);
    if slen > MAX_SCALAR_LEN {
        emit_str_err(
            res,
            lstack,
            outer,
            pos + 1,
            ParseErrorKind::NodeLimitExceeded,
        );
        return StrAction::ReturnEarly;
    }

    let role = if is_key {
        NodeRole::Key
    } else {
        NodeRole::Value
    };
    let g_idx = if BUILD {
        writer.write(
            (pos + 1) as u64,
            slen as u32,
            NodeKind::String,
            role,
            node_flags_from_str_bits(seg_flags),
        )
    } else {
        0
    };
    if spans_next {
        res.tail_str_node = Some((g_idx, seg_flags));
    }

    if !lstack.is_empty() {
        if is_key {
            *local_state = PdaState::ObjAfterKey;
        } else {
            lstack.inc_top_children();
            *local_state = if lstack.top_is_obj() {
                PdaState::ObjAfterVal
            } else {
                PdaState::ArrAfterVal
            };
        }
    } else {
        outer.on_str(pos, close_q + 1, g_idx, is_key, &mut res.skeleton);
    }

    if spans_next {
        StrAction::BreakChunk
    } else {
        StrAction::Continue(close_q + 1)
    }
}

/// Cold handler for a giant multi-chunk number entering an `all_scalar` next chunk.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn handle_giant_num_start<const BUILD: bool>(
    src: &[u8],
    s_c: usize,
    e_c: usize,
    pos: usize,
    ch: u8,
    needs_head_check: bool,
    lstack: &LocalStack<BUILD>,
    local_state: PdaState,
    outer: &mut OuterCtx,
    writer: &mut ChunkTapeWriter<'_>,
    res: &mut ChunkResult,
) {
    let init_st = if ch == b'-' {
        NumDfaState::AfterMinus
    } else if ch == b'0' {
        NumDfaState::AfterZero
    } else {
        NumDfaState::IntDigits
    };
    let (end_st, prev_st, err_rel, has_fe) = num_dfa_run_slice(&src[pos + 1..e_c], init_st);
    if end_st == NumDfaState::Err {
        let err_pos = pos + 1 + err_rel;
        let is_follow = prev_st.is_follow_err(src[err_pos]);
        if is_follow && needs_head_check {
            res.skeleton.push(SkelEvent::Val { pos, end: err_pos });
            res.skeleton.push(SkelEvent::ScalarErr {
                start_pos: err_pos,
                err_pos,
                kind: ParseErrorKind::UnexpectedByte,
            });
        } else if !needs_head_check {
            let kind = if is_follow {
                ParseErrorKind::UnexpectedByte
            } else {
                ParseErrorKind::InvalidNumber
            };
            if !lstack.is_empty() && lstack.root_from_d0 {
                res.skeleton.push(SkelEvent::OpenContainerErr {
                    open_pos: s_c + lstack.get_open_rel(0) as usize,
                    err_pos,
                    kind,
                });
            } else {
                if lstack.is_empty() {
                    outer.flush(&mut res.skeleton);
                }
                res.skeleton.push(SkelEvent::LocalErr { err_pos, kind });
            }
        } else {
            res.skeleton.push(SkelEvent::ScalarErr {
                start_pos: pos,
                err_pos,
                kind: ParseErrorKind::InvalidNumber,
            });
        }
        return;
    }

    let g_idx = if BUILD {
        writer.write(pos as u64, 0, NodeKind::Number, NodeRole::Value, 0)
    } else {
        0
    };
    if !lstack.is_empty() {
        if !lstack.root_from_d0 {
            outer.flush(&mut res.skeleton);
        }
        if !lstack.flush_unmatched_opens(s_c, &mut res.skeleton) {
            res.oom = true;
            return;
        }
        res.skeleton
            .push(SkelEvent::SetState { state: local_state });
        res.skeleton.push(SkelEvent::GiantNumStart {
            start_pos: pos,
            node_idx: g_idx,
            dfa_state: end_st,
            has_fe,
            is_locked: true,
        });
    } else {
        if !needs_head_check {
            outer.flush(&mut res.skeleton);
        }
        res.skeleton.push(SkelEvent::GiantNumStart {
            start_pos: pos,
            node_idx: g_idx,
            dfa_state: end_st,
            has_fe,
            is_locked: !needs_head_check,
        });
    }
}

fn process_chunk_phase2_inner<const BUILD: bool, const STR_IN: bool>(
    src: &[u8],
    plans: &[ChunkPlan],
    all_masks: &[BlockMasks],
    all_bs_ctrl: &[u64],
    c: usize,
    tape_slice: &mut [MaybeUninit<Node>],
) -> ChunkResult {
    let plan = plans[c];
    let s_c = plan.start;
    let e_c = plan.end;
    let masks = &all_masks[plan.block_base..plan.block_base + plan.num_blocks];
    let bs_ctrl_words = plan.num_blocks.div_ceil(64);
    let bs_ctrl = &all_bs_ctrl[plan.bs_ctrl_word_base..plan.bs_ctrl_word_base + bs_ctrl_words];

    let mut res = ChunkResult::default();
    let Some(start_pos) = resolve_chunk_head(src, plans, masks, bs_ctrl, c, &mut res) else {
        return res;
    };

    let next_all_scalar = c + 1 < plans.len() && plans[c + 1].all_scalar;
    let mut writer = ChunkTapeWriter::new(tape_slice, plan.tape_base);
    let mut lstack = LocalStack::<BUILD>::new();
    let mut local_state = PdaState::RootStart;
    let mut outer = OuterCtx::new();
    let mut unmatched_closes = 0i32;
    let mut max_signed_rel_depth = 0i32;

    macro_rules! record_depth_peak {
        ($open_pos:expr) => {
            let signed_rel = (lstack.len() as i32) - unmatched_closes;
            if signed_rel > max_signed_rel_depth {
                max_signed_rel_depth = signed_rel;
                res.depth_peaks.push(DepthPeak {
                    open_pos: $open_pos,
                    count: 1,
                    start_rel_depth: signed_rel,
                });
            }
        };
    }

    macro_rules! emit_local_or_open_err {
        ($err_pos:expr, $kind:expr) => {{
            if !lstack.is_empty() && lstack.root_from_d0 {
                res.skeleton.push(SkelEvent::OpenContainerErr {
                    open_pos: s_c + lstack.get_open_rel(0) as usize,
                    err_pos: $err_pos,
                    kind: $kind,
                });
            } else {
                if lstack.is_empty() {
                    outer.flush(&mut res.skeleton);
                }
                res.skeleton.push(SkelEvent::LocalErr {
                    err_pos: $err_pos,
                    kind: $kind,
                });
            }
            res.written_nodes = writer.written();
            return res;
        }};
    }

    macro_rules! check_val_pos {
        ($pos:expr, $inc_local:expr) => {
            if !lstack.is_empty() {
                match local_state {
                    PdaState::ObjAfterColon | PdaState::ArrStart | PdaState::ArrAfterComma => {
                        if $inc_local {
                            lstack.inc_top_children();
                        }
                        false
                    }
                    _ => emit_local_or_open_err!($pos, ParseErrorKind::UnexpectedByte),
                }
            } else {
                match outer.mode {
                    OuterMode::Unknown
                    | OuterMode::UnknownAfterComma
                    | OuterMode::UnknownAfterCommaStr => true,
                    OuterMode::LockedObj(PdaState::ObjAfterColon)
                    | OuterMode::LockedArr(PdaState::ArrStart | PdaState::ArrAfterComma) => false,
                    OuterMode::LockedObj(_) | OuterMode::LockedArr(_) => {
                        emit_local_or_open_err!($pos, ParseErrorKind::UnexpectedByte)
                    }
                }
            }
        };
    }

    let mut b_idx = (start_pos - s_c) >> 6;
    let mut word_bits = {
        let bit = (start_pos - s_c) & 63;
        let mut wb = mask_word::<STR_IN>(&masks[b_idx]) & (!0u64 << bit);
        if start_pos > s_c && !STR_IN && is_scalar_byte_outside(src[start_pos]) {
            wb |= 1u64 << bit;
        }
        wb
    };

    macro_rules! seek_to {
        ($next_pos:expr) => {
            let np: usize = $next_pos;
            if np >= e_c {
                break;
            }
            b_idx = (np - s_c) >> 6;
            word_bits = mask_word::<STR_IN>(&masks[b_idx]) & (!0u64 << ((np - s_c) & 63));
        };
    }

    macro_rules! seek_if_crossed {
        ($next_pos:expr) => {
            let np: usize = $next_pos;
            let nb = (np - s_c) >> 6;
            if nb != b_idx {
                b_idx = nb;
                word_bits = mask_word::<STR_IN>(&masks[b_idx]) & (!0u64 << ((np - s_c) & 63));
            }
        };
    }

    macro_rules! refill_word_bits {
        () => {{
            while word_bits == 0 {
                b_idx += 1;
                if b_idx >= masks.len() {
                    break;
                }
                word_bits = mask_word::<STR_IN>(&masks[b_idx]);
            }
            word_bits != 0
        }};
    }

    let src_ptr = src.as_ptr();
    'tok_loop: loop {
        if !refill_word_bits!() {
            break 'tok_loop;
        }
        let tz = word_bits.trailing_zeros() as usize;
        word_bits &= word_bits - 1;
        let pos = s_c + (b_idx << 6) + tz;
        if pos >= e_c {
            break;
        }
        // SAFETY: Checked `pos < e_c <= src.len()`.
        let ch = unsafe { *src_ptr.add(pos) };

        match ch {
            b'"' => {
                let (is_key, needs_head_check, is_locked_ctx) = if !lstack.is_empty() {
                    match local_state {
                        PdaState::ObjStart | PdaState::ObjAfterComma => (true, false, true),
                        PdaState::ObjAfterColon | PdaState::ArrStart | PdaState::ArrAfterComma => {
                            (false, false, true)
                        }
                        _ => emit_local_or_open_err!(pos, ParseErrorKind::UnexpectedByte),
                    }
                } else {
                    match outer.mode {
                        OuterMode::Unknown
                        | OuterMode::UnknownAfterComma
                        | OuterMode::UnknownAfterCommaStr => (false, true, false),
                        OuterMode::LockedObj(st) => match st {
                            PdaState::ObjStart | PdaState::ObjAfterComma => (true, false, true),
                            PdaState::ObjAfterColon => (false, false, true),
                            _ => emit_local_or_open_err!(pos, ParseErrorKind::UnexpectedByte),
                        },
                        OuterMode::LockedArr(st) => match st {
                            PdaState::ArrStart | PdaState::ArrAfterComma => (false, false, true),
                            _ => emit_local_or_open_err!(pos, ParseErrorKind::UnexpectedByte),
                        },
                    }
                };

                // Fast 1-block or 2-block pure-ASCII string path (zero byte loads from `src`).
                if let Some((close_blk, close_bit, slen)) = try_fast_ascii_string(masks, b_idx, tz)
                {
                    let close_q = s_c + (close_blk << 6) + close_bit;
                    let role = if is_key {
                        NodeRole::Key
                    } else {
                        NodeRole::Value
                    };
                    let g_idx = if BUILD {
                        writer.write(
                            (pos + 1) as u64,
                            slen,
                            NodeKind::String,
                            role,
                            node_flags::PURE_ASCII,
                        )
                    } else {
                        0
                    };

                    if !lstack.is_empty() {
                        if is_key {
                            local_state = PdaState::ObjAfterKey;
                        } else {
                            lstack.inc_top_children();
                            local_state = if lstack.top_is_obj() {
                                PdaState::ObjAfterVal
                            } else {
                                PdaState::ArrAfterVal
                            };
                        }
                    } else {
                        outer.on_str(pos, close_q + 1, g_idx, is_key, &mut res.skeleton);
                    }
                    if close_blk != b_idx {
                        seek_to!(close_q + 1);
                    }

                    // Tight inline `"key": scalar, ...` member-run loop across 64-byte blocks.
                    if is_key {
                        let in_local = !lstack.is_empty();
                        'member_fast: loop {
                            if !refill_word_bits!() {
                                break;
                            }
                            let c_pos = s_c + (b_idx << 6) + (word_bits.trailing_zeros() as usize);
                            if c_pos >= e_c || src[c_pos] != b':' {
                                break;
                            }
                            word_bits &= word_bits - 1;
                            if in_local {
                                local_state = PdaState::ObjAfterColon;
                            } else {
                                outer.mode = OuterMode::LockedObj(PdaState::ObjAfterColon);
                            }
                            if !refill_word_bits!() {
                                break;
                            }
                            let v_tz = word_bits.trailing_zeros() as usize;
                            let v_pos = s_c + (b_idx << 6) + v_tz;
                            if v_pos >= e_c {
                                break;
                            }
                            let vb = src[v_pos];
                            if vb == b'"' {
                                let Some((vcb, vcbit, vlen)) =
                                    try_fast_ascii_string(masks, b_idx, v_tz)
                                else {
                                    break;
                                };
                                word_bits &= word_bits - 1;
                                if BUILD {
                                    writer.write(
                                        (v_pos + 1) as u64,
                                        vlen,
                                        NodeKind::String,
                                        NodeRole::Value,
                                        node_flags::PURE_ASCII,
                                    );
                                }
                                if vcb != b_idx {
                                    let v_next = s_c + (vcb << 6) + vcbit + 1;
                                    if v_next >= e_c {
                                        if in_local {
                                            lstack.inc_top_children();
                                            local_state = PdaState::ObjAfterVal;
                                        } else {
                                            outer.run_children += 1;
                                            outer.mode =
                                                OuterMode::LockedObj(PdaState::ObjAfterVal);
                                        }
                                        break 'tok_loop;
                                    }
                                    b_idx = (v_next - s_c) >> 6;
                                    word_bits = mask_word::<STR_IN>(&masks[b_idx])
                                        & (!0u64 << ((v_next - s_c) & 63));
                                }
                            } else if vb == b'-' || vb.wrapping_sub(b'0') < 10 {
                                let Ok((tok_end, nflags)) = scan_number_at(src, v_pos) else {
                                    break;
                                };
                                if tok_end >= e_c || is_scalar_byte_outside(src[tok_end]) {
                                    break;
                                }
                                word_bits &= word_bits - 1;
                                if BUILD {
                                    writer.write(
                                        v_pos as u64,
                                        (tok_end - v_pos) as u32,
                                        NodeKind::Number,
                                        NodeRole::Value,
                                        nflags,
                                    );
                                }
                                seek_if_crossed!(tok_end);
                            } else if vb == b't' || vb == b'f' || vb == b'n' {
                                let Ok((tok_end, lkind)) = scan_literal_at(src, v_pos) else {
                                    break;
                                };
                                if tok_end >= e_c || is_scalar_byte_outside(src[tok_end]) {
                                    break;
                                }
                                word_bits &= word_bits - 1;
                                if BUILD {
                                    writer.write(
                                        v_pos as u64,
                                        (tok_end - v_pos) as u32,
                                        lkind,
                                        NodeRole::Value,
                                        0,
                                    );
                                }
                                seek_if_crossed!(tok_end);
                            } else {
                                break;
                            }

                            if in_local {
                                lstack.inc_top_children();
                                local_state = PdaState::ObjAfterVal;
                            } else {
                                outer.run_children += 1;
                                outer.mode = OuterMode::LockedObj(PdaState::ObjAfterVal);
                            }

                            if !refill_word_bits!() {
                                break;
                            }
                            let sep_pos =
                                s_c + (b_idx << 6) + (word_bits.trailing_zeros() as usize);
                            if sep_pos >= e_c || src[sep_pos] != b',' {
                                break;
                            }
                            word_bits &= word_bits - 1;
                            if in_local {
                                local_state = PdaState::ObjAfterComma;
                            } else {
                                outer.mode = OuterMode::LockedObj(PdaState::ObjAfterComma);
                            }
                            if !refill_word_bits!() {
                                break;
                            }
                            let nk_tz = word_bits.trailing_zeros() as usize;
                            let nk_pos = s_c + (b_idx << 6) + nk_tz;
                            if nk_pos >= e_c || src[nk_pos] != b'"' {
                                break;
                            }
                            let Some((kcb, kcbit, klen)) =
                                try_fast_ascii_string(masks, b_idx, nk_tz)
                            else {
                                break 'member_fast;
                            };
                            word_bits &= word_bits - 1;
                            if BUILD {
                                writer.write(
                                    (nk_pos + 1) as u64,
                                    klen,
                                    NodeKind::String,
                                    NodeRole::Key,
                                    node_flags::PURE_ASCII,
                                );
                            }
                            if in_local {
                                local_state = PdaState::ObjAfterKey;
                            } else {
                                outer.mode = OuterMode::LockedObj(PdaState::ObjAfterKey);
                            }
                            if kcb != b_idx {
                                let k_next = s_c + (kcb << 6) + kcbit + 1;
                                if k_next >= e_c {
                                    break 'tok_loop;
                                }
                                b_idx = (k_next - s_c) >> 6;
                                word_bits = mask_word::<STR_IN>(&masks[b_idx])
                                    & (!0u64 << ((k_next - s_c) & 63));
                            }
                        }
                    }
                    continue 'tok_loop;
                }

                // Cold path: multi-block, escaped, UTF-8, or cross-chunk string.
                match handle_general_string(
                    src,
                    plan,
                    masks,
                    bs_ctrl,
                    pos,
                    is_key,
                    needs_head_check,
                    is_locked_ctx,
                    &mut lstack,
                    &mut local_state,
                    &mut outer,
                    &mut writer,
                    &mut res,
                ) {
                    StrAction::Continue(next_pos) => {
                        if next_pos >= e_c {
                            break;
                        }
                        seek_if_crossed!(next_pos);
                    }
                    StrAction::BreakChunk => break 'tok_loop,
                    StrAction::ReturnEarly => {
                        res.written_nodes = writer.written();
                        return res;
                    }
                }
            }

            b'{' | b'[' => {
                let is_obj = ch == b'{';
                let kind = if is_obj {
                    NodeKind::Object
                } else {
                    NodeKind::Array
                };
                let from_d0 = check_val_pos!(pos, true);

                let open_node_idx = if BUILD {
                    writer.write(pos as u64, 1, kind, NodeRole::Value, 0)
                } else {
                    0
                };
                if !lstack.push((pos - s_c) as u32, open_node_idx, is_obj, from_d0) {
                    res.oom = true;
                    return res;
                }
                record_depth_peak!(pos);
                local_state = if is_obj {
                    PdaState::ObjStart
                } else {
                    PdaState::ArrStart
                };

                // SWAR consecutive `[` run compression (`[[[[...` in `deep`/`nested`).
                if !is_obj && pos + 1 < e_c && src[pos + 1] == b'[' {
                    let run_start = pos + 1;
                    let run_len = count_byte_run(src, run_start, e_c, b'[');
                    let first_rel_depth = (lstack.len() as i32) + 1 - unmatched_closes;
                    let last_rel_depth = first_rel_depth + (run_len as i32) - 1;
                    if last_rel_depth > max_signed_rel_depth {
                        let skip = (max_signed_rel_depth + 1 - first_rel_depth).max(0) as usize;
                        res.depth_peaks.push(DepthPeak {
                            open_pos: run_start + skip,
                            count: (run_len - skip) as u32,
                            start_rel_depth: first_rel_depth + (skip as i32),
                        });
                        max_signed_rel_depth = last_rel_depth;
                    }
                    let first_ni = if BUILD {
                        writer.write_array_run(run_start as u64, run_len)
                    } else {
                        0
                    };
                    if !lstack.push_array_run((run_start - s_c) as u32, first_ni, run_len) {
                        res.oom = true;
                        return res;
                    }
                    seek_to!(run_start + run_len);
                }
            }

            b'}' | b']' => {
                let is_obj = ch == b'}';
                if !lstack.is_empty() {
                    if !local_state.can_close(is_obj) {
                        emit_local_or_open_err!(pos, ParseErrorKind::UnexpectedByte);
                    }
                    let (mut last_rel, bf) = lstack.pop();
                    if BUILD
                        && !writer.patch_local_close(
                            bf.open_node_idx,
                            bf.children,
                            &mut res.local_counts,
                        )
                    {
                        res.oom = true;
                        return res;
                    }
                    let mut close_end = pos + 1;
                    if !lstack.is_empty() && close_end < e_c {
                        let (np, lr, ok) = lstack.pop_close_run(
                            src,
                            close_end,
                            e_c,
                            &mut writer,
                            &mut res.local_counts,
                        );
                        if !ok {
                            res.oom = true;
                            return res;
                        }
                        if np > close_end {
                            close_end = np;
                            last_rel = lr;
                        }
                    }

                    if !lstack.is_empty() {
                        local_state = if lstack.top_is_obj() {
                            PdaState::ObjAfterVal
                        } else {
                            PdaState::ArrAfterVal
                        };
                    } else {
                        outer.on_val(s_c + last_rel as usize, close_end, &mut res.skeleton);
                    }
                    if close_end > pos + 1 {
                        seek_to!(close_end);
                    }
                } else {
                    match outer.mode {
                        OuterMode::LockedObj(st) => {
                            if !is_obj || !st.can_close(true) {
                                emit_local_or_open_err!(pos, ParseErrorKind::UnexpectedByte);
                            }
                            outer.flush(&mut res.skeleton);
                        }
                        OuterMode::LockedArr(st) => {
                            if is_obj || !st.can_close(false) {
                                emit_local_or_open_err!(pos, ParseErrorKind::UnexpectedByte);
                            }
                            outer.flush(&mut res.skeleton);
                        }
                        _ => {}
                    }
                    let extra = if pos + 1 < e_c && src[pos + 1] == ch {
                        count_byte_run(src, pos + 1, e_c, ch)
                    } else {
                        0
                    };
                    let total = 1 + extra;
                    res.skeleton.push(SkelEvent::UnmatchedCloseRun {
                        pos,
                        count: total as u32,
                        is_obj,
                        cur_node_idx: writer.cur_global_idx(),
                    });
                    unmatched_closes += total as i32;
                    outer.mode = OuterMode::Unknown;
                    if extra > 0 {
                        seek_to!(pos + total);
                    }
                }
            }

            b':' => {
                if !lstack.is_empty() {
                    if local_state != PdaState::ObjAfterKey {
                        emit_local_or_open_err!(pos, ParseErrorKind::UnexpectedByte);
                    }
                    local_state = PdaState::ObjAfterColon;
                } else {
                    match outer.mode {
                        OuterMode::Unknown | OuterMode::UnknownAfterCommaStr => {
                            res.skeleton.push(SkelEvent::Colon { pos });
                            outer.mode = OuterMode::LockedObj(PdaState::ObjAfterColon);
                            outer.run_children = 0;
                        }
                        OuterMode::UnknownAfterComma => {
                            res.skeleton.push(SkelEvent::Colon { pos });
                            outer.mode = OuterMode::Unknown;
                        }
                        OuterMode::LockedObj(PdaState::ObjAfterKey) => {
                            outer.mode = OuterMode::LockedObj(PdaState::ObjAfterColon);
                        }
                        OuterMode::LockedObj(_) | OuterMode::LockedArr(_) => {
                            emit_local_or_open_err!(pos, ParseErrorKind::UnexpectedByte);
                        }
                    }
                }
            }

            b',' => {
                if !lstack.is_empty() {
                    match local_state {
                        PdaState::ObjAfterVal => local_state = PdaState::ObjAfterComma,
                        PdaState::ArrAfterVal => local_state = PdaState::ArrAfterComma,
                        _ => emit_local_or_open_err!(pos, ParseErrorKind::UnexpectedByte),
                    }
                } else {
                    match outer.mode {
                        OuterMode::Unknown => {
                            res.skeleton.push(SkelEvent::Comma { pos });
                            outer.mode = OuterMode::UnknownAfterComma;
                        }
                        OuterMode::UnknownAfterComma => {
                            res.skeleton.push(SkelEvent::Comma { pos });
                            outer.mode = OuterMode::Unknown;
                        }
                        OuterMode::UnknownAfterCommaStr => {
                            res.skeleton.push(SkelEvent::Comma { pos });
                            outer.mode = OuterMode::LockedArr(PdaState::ArrAfterComma);
                            outer.run_children = 0;
                        }
                        OuterMode::LockedObj(PdaState::ObjAfterVal) => {
                            outer.mode = OuterMode::LockedObj(PdaState::ObjAfterComma);
                        }
                        OuterMode::LockedArr(PdaState::ArrAfterVal) => {
                            outer.mode = OuterMode::LockedArr(PdaState::ArrAfterComma);
                        }
                        OuterMode::LockedObj(_) | OuterMode::LockedArr(_) => {
                            emit_local_or_open_err!(pos, ParseErrorKind::UnexpectedByte);
                        }
                    }
                }
            }

            _ => {
                let needs_head_check = check_val_pos!(pos, false);
                let is_num_start = ch == b'-' || ch.wrapping_sub(b'0') < 10;

                if is_num_start
                    && next_all_scalar
                    && src[pos..e_c].iter().all(|&b| is_scalar_byte_outside(b))
                {
                    handle_giant_num_start(
                        src,
                        s_c,
                        e_c,
                        pos,
                        ch,
                        needs_head_check,
                        &lstack,
                        local_state,
                        &mut outer,
                        &mut writer,
                        &mut res,
                    );
                    res.written_nodes = writer.written();
                    return res;
                }

                let scan_res = if is_num_start {
                    scan_number_at(src, pos).map(|(end, fl)| (end, NodeKind::Number, fl))
                } else if ch == b't' || ch == b'f' || ch == b'n' {
                    scan_literal_at(src, pos).map(|(end, k)| (end, k, 0u16))
                } else {
                    Err(ParseError::new(pos, ParseErrorKind::UnexpectedByte))
                };

                let (tok_end, kind, flags) = match scan_res {
                    Ok(v) => v,
                    Err(err) => {
                        if needs_head_check {
                            res.skeleton.push(SkelEvent::ScalarErr {
                                start_pos: pos,
                                err_pos: err.offset as usize,
                                kind: err.kind,
                            });
                            res.written_nodes = writer.written();
                            return res;
                        }
                        emit_local_or_open_err!(err.offset as usize, err.kind);
                    }
                };

                let tlen = tok_end - pos;
                if tlen > MAX_SCALAR_LEN {
                    if needs_head_check {
                        res.skeleton.push(SkelEvent::ScalarErr {
                            start_pos: pos,
                            err_pos: pos,
                            kind: ParseErrorKind::NodeLimitExceeded,
                        });
                        res.written_nodes = writer.written();
                        return res;
                    }
                    emit_local_or_open_err!(pos, ParseErrorKind::NodeLimitExceeded);
                }

                if BUILD {
                    writer.write(pos as u64, tlen as u32, kind, NodeRole::Value, flags);
                }

                if !lstack.is_empty() {
                    lstack.inc_top_children();
                    local_state = if lstack.top_is_obj() {
                        PdaState::ObjAfterVal
                    } else {
                        PdaState::ArrAfterVal
                    };
                } else {
                    outer.on_val(pos, tok_end, &mut res.skeleton);
                }

                if tok_end < e_c && is_scalar_byte_outside(src[tok_end]) {
                    if !lstack.is_empty()
                        || matches!(
                            outer.mode,
                            OuterMode::LockedObj(_) | OuterMode::LockedArr(_)
                        )
                    {
                        emit_local_or_open_err!(tok_end, ParseErrorKind::UnexpectedByte);
                    }
                    res.skeleton.push(SkelEvent::ScalarErr {
                        start_pos: tok_end,
                        err_pos: tok_end,
                        kind: ParseErrorKind::UnexpectedByte,
                    });
                    res.written_nodes = writer.written();
                    return res;
                }

                if tok_end >= e_c {
                    break;
                }
                seek_if_crossed!(tok_end);

                // Tight inner loop for dense numeric arrays & coordinate pairs (`[lon, lat], [lon, lat]`).
                let in_arr_local = !lstack.is_empty() && !lstack.top_is_obj();
                let in_arr_locked =
                    lstack.is_empty() && matches!(outer.mode, OuterMode::LockedArr(_));
                if is_num_start && (in_arr_local || in_arr_locked) {
                    loop {
                        if !refill_word_bits!() {
                            break;
                        }
                        let sep_pos = s_c + (b_idx << 6) + (word_bits.trailing_zeros() as usize);
                        if sep_pos >= e_c {
                            break;
                        }
                        let sep_b = src[sep_pos];
                        if sep_b == b',' {
                            word_bits &= word_bits - 1;
                            if in_arr_local {
                                local_state = PdaState::ArrAfterComma;
                            } else {
                                outer.mode = OuterMode::LockedArr(PdaState::ArrAfterComma);
                            }
                        } else if sep_b == b']'
                            && in_arr_local
                            && lstack.len() >= 2
                            && !lstack.get_is_obj(lstack.len() - 2)
                        {
                            // Inline `],[` coordinate-pair hop (`canada.json`): close inner array,
                            // consume `,`, open next inner array at the exact same depth!
                            let saved_b = b_idx;
                            let saved_wb = word_bits;
                            word_bits &= word_bits - 1;
                            if !refill_word_bits!() {
                                b_idx = saved_b;
                                word_bits = saved_wb;
                                break;
                            }
                            let c_pos = s_c + (b_idx << 6) + (word_bits.trailing_zeros() as usize);
                            if c_pos >= e_c || src[c_pos] != b',' {
                                b_idx = saved_b;
                                word_bits = saved_wb;
                                break;
                            }
                            word_bits &= word_bits - 1;
                            if !refill_word_bits!() {
                                b_idx = saved_b;
                                word_bits = saved_wb;
                                break;
                            }
                            let o_pos = s_c + (b_idx << 6) + (word_bits.trailing_zeros() as usize);
                            if o_pos >= e_c || src[o_pos] != b'[' {
                                b_idx = saved_b;
                                word_bits = saved_wb;
                                break;
                            }
                            word_bits &= word_bits - 1;
                            let (_, bf) = lstack.pop();
                            if BUILD
                                && !writer.patch_local_close(
                                    bf.open_node_idx,
                                    bf.children,
                                    &mut res.local_counts,
                                )
                            {
                                res.oom = true;
                                return res;
                            }
                            lstack.inc_top_children();
                            let ni = if BUILD {
                                writer.write(o_pos as u64, 1, NodeKind::Array, NodeRole::Value, 0)
                            } else {
                                0
                            };
                            if !lstack.push((o_pos - s_c) as u32, ni, false, false) {
                                res.oom = true;
                                return res;
                            }
                            local_state = PdaState::ArrStart;
                        } else {
                            break;
                        }

                        if !refill_word_bits!() {
                            break;
                        }
                        let n_pos = s_c + (b_idx << 6) + (word_bits.trailing_zeros() as usize);
                        if n_pos >= e_c {
                            break;
                        }
                        let nb = src[n_pos];
                        if nb != b'-' && nb.wrapping_sub(b'0') >= 10 {
                            break;
                        }
                        let Ok((ne, nf)) = scan_number_at(src, n_pos) else {
                            break;
                        };
                        if ne >= e_c || is_scalar_byte_outside(src[ne]) {
                            break;
                        }
                        word_bits &= word_bits - 1;
                        if BUILD {
                            writer.write(
                                n_pos as u64,
                                (ne - n_pos) as u32,
                                NodeKind::Number,
                                NodeRole::Value,
                                nf,
                            );
                        }
                        if in_arr_local {
                            lstack.inc_top_children();
                            local_state = PdaState::ArrAfterVal;
                        } else {
                            outer.run_children += 1;
                            outer.mode = OuterMode::LockedArr(PdaState::ArrAfterVal);
                        }
                        seek_if_crossed!(ne);
                    }
                }
            }
        }
    }

    if !lstack.is_empty() {
        if !lstack.root_from_d0 {
            outer.flush(&mut res.skeleton);
        }
        if !lstack.flush_unmatched_opens(s_c, &mut res.skeleton) {
            res.oom = true;
            return res;
        }
        res.skeleton
            .push(SkelEvent::SetState { state: local_state });
    } else {
        outer.flush(&mut res.skeleton);
    }

    res.written_nodes = writer.written();
    res
}
