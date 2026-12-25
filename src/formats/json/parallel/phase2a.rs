//! Phase 2A parallel per-chunk token validation, L1D container folding, and direct-to-tape writes.

use alloc::vec::Vec;
use core::mem::MaybeUninit;

use crate::kern::json::BlockMasks;
use crate::model::parallel::{ChunkTapeWriter, DepthPeak};
use crate::model::{
    ChildCount, INLINE_DEPTH, MAX_SCALAR_LEN, Node, NodeKind, NodeRole, ParseErrorKind, node_flags,
};

use super::boundary::{
    NumDfaState, find_close_quote_in_chunk, find_str_chunk_resume, is_scalar_byte_outside,
    node_flags_from_str_bits, num_dfa_run_slice, scan_number_at, scan_unquoted_scalar_at,
    validate_string_span_fast,
};
use super::{ChunkPlan, ChunkResult, PdaState, SkelEvent};

/// Fast branchless 1-block or 2-block pure-ASCII string check (zero byte loads from `src`).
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
    let nb = b_idx + 1;
    if nb < masks.len() {
        let nbm = &masks[nb];
        let nq = nbm.q_unesc;
        if nq != 0 && (nbm.special & (nq.wrapping_sub(1) & !nq)) == 0 {
            let close_bit = nq.trailing_zeros() as usize;
            return Some((nb, close_bit, (63 - bit + close_bit) as u32));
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
            return p + ((w ^ pat).trailing_zeros() >> 3) as usize - start;
        }
        p += 8;
    }
    while p < end && src[p] == ch {
        p += 1;
    }
    p - start
}

#[derive(Clone, Copy)]
struct BuildFrame {
    open_node_idx: u32,
    children: u32,
}

impl BuildFrame {
    const ZERO: Self = Self {
        open_node_idx: 0,
        children: 0,
    };
}

/// Local L1D container stack with parallel 1-byte `kinds` (`b']'` / `b'}'`) for 8-byte SWAR runs.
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
        let bf = BuildFrame {
            open_node_idx,
            children: 0,
        };
        if self.len < INLINE_DEPTH {
            // SAFETY: Checked `self.len < INLINE_DEPTH`.
            unsafe {
                self.kinds.get_unchecked_mut(self.len).write(close_b);
                self.open_rels.get_unchecked_mut(self.len).write(open_rel);
                if BUILD {
                    self.frames.get_unchecked_mut(self.len).write(bf);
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
                self.frames_ovf.push(bf);
            }
        }
        self.len += 1;
        true
    }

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
                for i in 0..run_len {
                    rel_ptr.add(i).write(start_rel + i as u32);
                }
                if BUILD {
                    let f_ptr = self.frames.as_mut_ptr().add(cur_len);
                    for i in 0..run_len {
                        (*f_ptr.add(i)).write(BuildFrame {
                            open_node_idx: first_node_idx + i as u32,
                            children: u32::from(i + 1 < run_len),
                        });
                    }
                }
            }
            self.len = end_len;
            return true;
        }
        for i in 0..run_len {
            if !self.push(
                start_rel + i as u32,
                first_node_idx + i as u32,
                false,
                false,
            ) {
                return false;
            }
            if BUILD && i + 1 < run_len {
                self.inc_top_children();
            }
        }
        true
    }

    #[inline(always)]
    fn get_close_byte(&self, idx: usize) -> u8 {
        debug_assert!(idx < self.len);
        if idx < INLINE_DEPTH {
            // SAFETY: `idx < self.len` was initialized on push.
            unsafe { self.kinds.get_unchecked(idx).assume_init() }
        } else {
            self.kinds_ovf[idx - INLINE_DEPTH]
        }
    }

    #[inline(always)]
    fn top_is_obj(&self) -> bool {
        self.get_close_byte(self.len - 1) == b'}'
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
                        .children += 1
                };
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
                (
                    self.open_rels.get_unchecked(self.len).assume_init(),
                    if BUILD {
                        self.frames.get_unchecked(self.len).assume_init()
                    } else {
                        BuildFrame::ZERO
                    },
                )
            }
        } else {
            let _ = self.kinds_ovf.pop();
            (
                self.open_rels_ovf.pop().unwrap_or(0),
                if BUILD {
                    self.frames_ovf.pop().unwrap_or(BuildFrame::ZERO)
                } else {
                    BuildFrame::ZERO
                },
            )
        }
    }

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
        let (mut p, mut last_rel) = (start_p, 0u32);

        if self.len <= INLINE_DEPTH && self.len > 8 && e_c - p >= 8 {
            let (src_ptr, kinds_ptr) = (src.as_ptr(), self.kinds.as_ptr());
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
                    let fs: [BuildFrame; 8] = core::array::from_fn(|k| unsafe {
                        self.frames.get_unchecked(base_i + 7 - k).assume_init()
                    });
                    if fs.iter().fold(0u32, |acc, f| acc | f.children) < max_ch {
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

        while self.len > 0 && p < e_c && src[p] == self.get_close_byte(self.len - 1) {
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
        self.get_close_byte(idx) == b'}'
    }

    #[inline(always)]
    fn get_build_frame(&self, idx: usize) -> BuildFrame {
        if !BUILD {
            return BuildFrame::ZERO;
        }
        debug_assert!(idx < self.len);
        if idx < INLINE_DEPTH {
            // SAFETY: `idx < self.len` was initialized on push when `BUILD`.
            unsafe { self.frames.get_unchecked(idx).assume_init() }
        } else {
            self.frames_ovf[idx - INLINE_DEPTH]
        }
    }

    fn flush_unmatched_opens(&self, s_c: usize, res: &mut ChunkResult) -> bool {
        let mut i = 0usize;
        while i < self.len {
            let (from_d0, is_obj, rel0, bf0) = (
                i == 0,
                self.get_is_obj(i),
                self.get_open_rel(i),
                self.get_build_frame(i),
            );
            if !is_obj && (!BUILD || bf0.children == 1) && i + 1 < self.len {
                let mut end = i + 1;
                while end < self.len {
                    let delta = (end - i) as u32;
                    let bf = self.get_build_frame(end);
                    if self.get_is_obj(end)
                        || self.get_open_rel(end) != rel0 + delta
                        || (BUILD && bf.open_node_idx != bf0.open_node_idx + delta)
                    {
                        break;
                    }
                    end += 1;
                    if BUILD && bf.children != 1 {
                        break;
                    }
                }
                let cnt = end - i;
                if cnt >= 2 {
                    if !res.push_skel(SkelEvent::UnmatchedOpenRun {
                        pos: s_c + rel0 as usize,
                        count: cnt as u32,
                        node_idx: bf0.open_node_idx,
                        tail_children: self.get_build_frame(end - 1).children,
                        from_depth_zero: from_d0,
                    }) {
                        return false;
                    }
                    i = end;
                    continue;
                }
            }
            if !res.push_skel(SkelEvent::UnmatchedOpen {
                pos: s_c + rel0 as usize,
                is_obj,
                node_idx: bf0.open_node_idx,
                local_children: bf0.children,
                from_depth_zero: from_d0,
            }) {
                return false;
            }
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
    fn flush(&mut self, res: &mut ChunkResult) {
        if let OuterMode::LockedObj(st) | OuterMode::LockedArr(st) = self.mode {
            let _ = res.push_skel(SkelEvent::FoldedRun {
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
        res: &mut ChunkResult,
    ) {
        match self.mode {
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
            m => {
                let _ = res.push_skel(SkelEvent::Str {
                    open_pos,
                    end,
                    node_idx,
                });
                self.mode = if m == OuterMode::UnknownAfterComma {
                    OuterMode::UnknownAfterCommaStr
                } else {
                    OuterMode::Unknown
                };
            }
        }
    }

    #[inline(always)]
    fn on_val(&mut self, pos: usize, end: usize, res: &mut ChunkResult) {
        match self.mode {
            OuterMode::LockedObj(_) => {
                self.run_children += 1;
                self.mode = OuterMode::LockedObj(PdaState::ObjAfterVal);
            }
            OuterMode::LockedArr(_) => {
                self.run_children += 1;
                self.mode = OuterMode::LockedArr(PdaState::ArrAfterVal);
            }
            m => {
                let _ = res.push_skel(SkelEvent::Val { pos, end });
                if m == OuterMode::UnknownAfterComma {
                    self.mode = OuterMode::LockedArr(PdaState::ArrAfterVal);
                    self.run_children = 0;
                } else {
                    self.mode = OuterMode::Unknown;
                }
            }
        }
    }
}

#[inline]
fn skip_scalar_tail_in_chunk(src: &[u8], s_c: usize, e_c: usize) -> Option<usize> {
    let mut q = s_c;
    while q < e_c && is_scalar_byte_outside(src[q]) {
        q += 1;
    }
    (q < e_c).then_some(q)
}

#[cold]
#[inline(never)]
fn emit_local_or_open_err<const BUILD: bool>(
    s_c: usize,
    lstack: &LocalStack<BUILD>,
    outer: &mut OuterCtx,
    res: &mut ChunkResult,
    err_pos: usize,
    kind: ParseErrorKind,
) {
    if !lstack.is_empty() && lstack.root_from_d0 {
        let _ = res.push_skel(SkelEvent::OpenContainerErr {
            open_pos: s_c + lstack.get_open_rel(0) as usize,
            err_pos,
            kind,
        });
    } else {
        if lstack.is_empty() {
            outer.flush(res);
        }
        let _ = res.push_skel(SkelEvent::LocalErr { err_pos, kind });
    }
}

#[inline]
fn flush_open_state<const BUILD: bool>(
    s_c: usize,
    lstack: &LocalStack<BUILD>,
    local_state: PdaState,
    outer: &mut OuterCtx,
    res: &mut ChunkResult,
) -> bool {
    if !lstack.is_empty() {
        if !lstack.root_from_d0 {
            outer.flush(res);
        }
        lstack.flush_unmatched_opens(s_c, res)
            && res.push_skel(SkelEvent::SetState { state: local_state })
    } else {
        outer.flush(res);
        true
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_chunk_head(
    src: &[u8],
    plans: &[ChunkPlan],
    prev_wave_last_plan: Option<ChunkPlan>,
    wave_has_giant_num: bool,
    masks: &[BlockMasks],
    bs_ctrl: &[u64],
    c: usize,
    res: &mut ChunkResult,
) -> Option<usize> {
    let plan = plans[c];
    let (s_c, e_c) = (plan.start, plan.end);
    if s_c >= e_c {
        return None;
    }
    if c == 0 && wave_has_giant_num {
        return (!plan.all_scalar)
            .then(|| skip_scalar_tail_in_chunk(src, s_c, e_c))
            .flatten();
    }
    if c > 0 && !plan.str_in && plan.all_scalar && plan.prev_ends_scalar {
        let is_giant_cont = plans[c - 1].all_scalar || {
            let mut ts = s_c;
            while ts > plans[c - 1].start && is_scalar_byte_outside(src[ts - 1]) {
                ts -= 1;
            }
            ts < s_c && (src[ts] == b'-' || src[ts].is_ascii_digit())
        };
        if is_giant_cont {
            return None;
        }
    }

    if plan.str_in {
        let first_q = masks.iter().enumerate().find_map(|(b_idx, bm)| {
            (bm.q_unesc != 0).then(|| s_c + (b_idx << 6) + (bm.q_unesc.trailing_zeros() as usize))
        });
        let seg_end = first_q.unwrap_or(e_c);
        let resume = find_str_chunk_resume(src, plans, prev_wave_last_plan, c, seg_end);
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
        return first_q.and_then(|close_q| {
            res.head_str_close_pos = close_q;
            (close_q + 1 < e_c).then_some(close_q + 1)
        });
    }

    if plan.prev_ends_scalar && is_scalar_byte_outside(src[s_c]) {
        if (c >= 2 || (c == 1 && wave_has_giant_num))
            && plans[c - 1].all_scalar
            && plans[c - 1].prev_ends_scalar
        {
            return skip_scalar_tail_in_chunk(src, s_c, e_c);
        }
        let prev_start = if c > 0 {
            plans[c - 1].start
        } else {
            prev_wave_last_plan
                .expect("prev_ends_scalar at wave start requires prev wave plan")
                .start
        };
        let mut tok_start = s_c;
        while tok_start > prev_start && is_scalar_byte_outside(src[tok_start - 1]) {
            tok_start -= 1;
        }
        return match scan_unquoted_scalar_at(src, tok_start)
            .ok()
            .map(|(e, _, _)| e)
        {
            Some(tok_end) if tok_end >= s_c => (tok_end < e_c).then_some(tok_end),
            Some(_) => Some(s_c),
            None => None,
        };
    }
    Some(s_c)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn process_chunk_phase2<const BUILD: bool>(
    src: &[u8],
    plans: &[ChunkPlan],
    prev_wave_last_plan: Option<ChunkPlan>,
    wave_has_giant_num: bool,
    has_more_waves: bool,
    all_masks: &[BlockMasks],
    all_bs_ctrl: &[u64],
    c: usize,
    tape_slice: &mut [MaybeUninit<Node>],
    res: &mut ChunkResult,
) {
    let f = if plans[c].str_in {
        process_chunk_phase2_inner::<BUILD, true>
    } else {
        process_chunk_phase2_inner::<BUILD, false>
    };
    f(
        src,
        plans,
        prev_wave_last_plan,
        wave_has_giant_num,
        has_more_waves,
        all_masks,
        all_bs_ctrl,
        c,
        tape_slice,
        res,
    );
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
    let (s_c, e_c) = (plan.start, plan.end);
    let emit_str_err = |res: &mut ChunkResult,
                        lstack: &LocalStack<BUILD>,
                        outer: &mut OuterCtx,
                        err_pos: usize,
                        kind: ParseErrorKind| {
        if needs_head_check {
            let _ = res.push_skel(SkelEvent::StrErr {
                open_pos: pos,
                err_pos,
                kind,
            });
        } else {
            emit_local_or_open_err(s_c, lstack, outer, res, err_pos, kind);
        }
    };

    let (close_q, spans_next) = match find_close_quote_in_chunk(s_c, masks, pos) {
        Some(cq) => (cq, false),
        None if plan.next_quote_after == usize::MAX => {
            if let Err(err) = validate_string_span_fast(
                src,
                s_c,
                masks,
                bs_ctrl,
                pos + 1,
                e_c,
                plan.check_utf8,
                plan.has_bs_or_ctrl,
            ) {
                emit_str_err(res, lstack, outer, err.offset as usize, err.kind);
            } else {
                if !lstack.is_empty() {
                    if !flush_open_state(s_c, lstack, *local_state, outer, res) {
                        return StrAction::ReturnEarly;
                    }
                } else if is_locked_ctx {
                    outer.flush(res);
                }
                let _ = res.push_skel(SkelEvent::StrUnclosed {
                    open_pos: pos,
                    is_locked: !lstack.is_empty() || is_locked_ctx,
                });
            }
            return StrAction::ReturnEarly;
        }
        None => (plan.next_quote_after, true),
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
    let str_flags = node_flags_from_str_bits(seg_flags);
    let g_idx = if BUILD {
        writer.write(
            (pos + 1) as u64,
            slen as u32,
            NodeKind::String,
            role,
            str_flags,
        )
    } else {
        0
    };
    if BUILD && spans_next {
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
        outer.on_str(pos, close_q + 1, g_idx, is_key, res);
    }
    if spans_next {
        StrAction::BreakChunk
    } else {
        StrAction::Continue(close_q + 1)
    }
}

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
    let init_st = match ch {
        b'-' => NumDfaState::AfterMinus,
        b'0' => NumDfaState::AfterZero,
        _ => NumDfaState::IntDigits,
    };
    let (end_st, prev_st, err_rel, has_fe) = num_dfa_run_slice(&src[pos + 1..e_c], init_st);
    if end_st == NumDfaState::Err {
        let err_pos = pos + 1 + err_rel;
        let is_follow = prev_st.is_follow_err(src[err_pos]);
        let kind = if is_follow {
            ParseErrorKind::UnexpectedByte
        } else {
            ParseErrorKind::InvalidNumber
        };
        if !needs_head_check {
            emit_local_or_open_err(s_c, lstack, outer, res, err_pos, kind);
        } else if is_follow {
            let _ = res.push_skel(SkelEvent::Val { pos, end: err_pos });
            let _ = res.push_skel(SkelEvent::ScalarErr {
                start_pos: err_pos,
                err_pos,
                kind,
            });
        } else {
            let _ = res.push_skel(SkelEvent::ScalarErr {
                start_pos: pos,
                err_pos,
                kind,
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
        if !flush_open_state(s_c, lstack, local_state, outer, res) {
            return;
        }
    } else if !needs_head_check {
        outer.flush(res);
    }
    let _ = res.push_skel(SkelEvent::GiantNumStart {
        start_pos: pos,
        node_idx: g_idx,
        dfa_state: end_st,
        has_fe,
        is_locked: !lstack.is_empty() || !needs_head_check,
    });
}

#[allow(clippy::too_many_arguments)]
fn process_chunk_phase2_inner<const BUILD: bool, const STR_IN: bool>(
    src: &[u8],
    plans: &[ChunkPlan],
    prev_wave_last_plan: Option<ChunkPlan>,
    wave_has_giant_num: bool,
    has_more_waves: bool,
    all_masks: &[BlockMasks],
    all_bs_ctrl: &[u64],
    c: usize,
    tape_slice: &mut [MaybeUninit<Node>],
    res: &mut ChunkResult,
) {
    let plan = plans[c];
    let (s_c, e_c) = (plan.start, plan.end);
    let masks = &all_masks[plan.block_base..plan.block_base + plan.num_blocks];
    let bs_ctrl =
        &all_bs_ctrl[plan.bs_ctrl_word_base..plan.bs_ctrl_word_base + plan.num_blocks.div_ceil(64)];

    res.reset();
    let Some(start_pos) = resolve_chunk_head(
        src,
        plans,
        prev_wave_last_plan,
        wave_has_giant_num,
        masks,
        bs_ctrl,
        c,
        res,
    ) else {
        return;
    };

    let next_all_scalar = c + 1 < plans.len() && plans[c + 1].all_scalar;
    let at_wave_end = has_more_waves && c + 1 == plans.len();
    let mut writer = ChunkTapeWriter::new(tape_slice, plan.tape_base);
    let mut lstack = LocalStack::<BUILD>::new();
    let mut local_state = PdaState::RootStart;
    let mut outer = OuterCtx::new();
    let (mut unmatched_closes, mut max_signed_rel_depth) = (0i32, 0i32);

    macro_rules! emit_local_or_open_err {
        ($err_pos:expr, $kind:expr) => {{
            emit_local_or_open_err(s_c, &lstack, &mut outer, res, $err_pos, $kind);
            res.written_nodes = writer.written();
            return;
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

    macro_rules! peek_tok {
        () => {{
            if !refill_word_bits!() {
                break;
            }
            let tz = word_bits.trailing_zeros() as usize;
            let p = s_c + (b_idx << 6) + tz;
            if p >= e_c {
                break;
            }
            (tz, p)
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
                        OuterMode::LockedObj(PdaState::ObjStart | PdaState::ObjAfterComma) => {
                            (true, false, true)
                        }
                        OuterMode::LockedObj(PdaState::ObjAfterColon)
                        | OuterMode::LockedArr(PdaState::ArrStart | PdaState::ArrAfterComma) => {
                            (false, false, true)
                        }
                        OuterMode::LockedObj(_) | OuterMode::LockedArr(_) => {
                            emit_local_or_open_err!(pos, ParseErrorKind::UnexpectedByte)
                        }
                    }
                };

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
                        outer.on_str(pos, close_q + 1, g_idx, is_key, res);
                    }
                    if close_blk != b_idx {
                        seek_to!(close_q + 1);
                    }

                    if is_key {
                        let in_local = !lstack.is_empty();
                        macro_rules! set_obj_st {
                            ($st:expr) => {
                                if in_local {
                                    local_state = $st;
                                } else {
                                    outer.mode = OuterMode::LockedObj($st);
                                }
                            };
                        }
                        macro_rules! finish_obj_val {
                            () => {
                                if in_local {
                                    lstack.inc_top_children();
                                    local_state = PdaState::ObjAfterVal;
                                } else {
                                    outer.run_children += 1;
                                    outer.mode = OuterMode::LockedObj(PdaState::ObjAfterVal);
                                }
                            };
                        }
                        'member_fast: loop {
                            let (_, c_pos) = peek_tok!();
                            if src[c_pos] != b':' {
                                break;
                            }
                            word_bits &= word_bits - 1;
                            set_obj_st!(PdaState::ObjAfterColon);
                            let (v_tz, v_pos) = peek_tok!();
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
                                        finish_obj_val!();
                                        break 'tok_loop;
                                    }
                                    b_idx = (v_next - s_c) >> 6;
                                    word_bits = mask_word::<STR_IN>(&masks[b_idx])
                                        & (!0u64 << ((v_next - s_c) & 63));
                                }
                            } else if vb == b'-'
                                || vb.wrapping_sub(b'0') < 10
                                || matches!(vb, b't' | b'f' | b'n')
                            {
                                let Ok((tok_end, kind, flags)) =
                                    scan_unquoted_scalar_at(src, v_pos)
                                else {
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
                                        kind,
                                        NodeRole::Value,
                                        flags,
                                    );
                                }
                                seek_if_crossed!(tok_end);
                            } else {
                                break;
                            }
                            finish_obj_val!();

                            let (_, sep_pos) = peek_tok!();
                            if src[sep_pos] != b',' {
                                break;
                            }
                            word_bits &= word_bits - 1;
                            set_obj_st!(PdaState::ObjAfterComma);
                            let (nk_tz, nk_pos) = peek_tok!();
                            if src[nk_pos] != b'"' {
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
                            set_obj_st!(PdaState::ObjAfterKey);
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
                    res,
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
                        return;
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
                    return;
                }
                let signed_rel = (lstack.len() as i32) - unmatched_closes;
                if signed_rel > max_signed_rel_depth {
                    max_signed_rel_depth = signed_rel;
                    if !res.push_peak(DepthPeak {
                        open_pos: pos,
                        count: 1,
                        start_rel_depth: signed_rel,
                    }) {
                        return;
                    }
                }
                local_state = if is_obj {
                    PdaState::ObjStart
                } else {
                    PdaState::ArrStart
                };

                if !is_obj && pos + 1 < e_c && src[pos + 1] == b'[' {
                    let run_start = pos + 1;
                    let run_len = count_byte_run(src, run_start, e_c, b'[');
                    let first_rel_depth = (lstack.len() as i32) + 1 - unmatched_closes;
                    let last_rel_depth = first_rel_depth + (run_len as i32) - 1;
                    if last_rel_depth > max_signed_rel_depth {
                        let skip = (max_signed_rel_depth + 1 - first_rel_depth).max(0) as usize;
                        if !res.push_peak(DepthPeak {
                            open_pos: run_start + skip,
                            count: (run_len - skip) as u32,
                            start_rel_depth: first_rel_depth + (skip as i32),
                        }) {
                            return;
                        }
                        max_signed_rel_depth = last_rel_depth;
                    }
                    let first_ni = if BUILD {
                        writer.write_array_run(run_start as u64, run_len)
                    } else {
                        0
                    };
                    if !lstack.push_array_run((run_start - s_c) as u32, first_ni, run_len) {
                        res.oom = true;
                        return;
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
                        return;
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
                            return;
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
                        outer.on_val(s_c + last_rel as usize, close_end, res);
                    }
                    if close_end > pos + 1 {
                        seek_to!(close_end);
                    }
                } else {
                    match outer.mode {
                        OuterMode::LockedObj(st) if !is_obj || !st.can_close(true) => {
                            emit_local_or_open_err!(pos, ParseErrorKind::UnexpectedByte);
                        }
                        OuterMode::LockedArr(st) if is_obj || !st.can_close(false) => {
                            emit_local_or_open_err!(pos, ParseErrorKind::UnexpectedByte);
                        }
                        OuterMode::LockedObj(_) | OuterMode::LockedArr(_) => outer.flush(res),
                        _ => {}
                    }
                    let extra = if pos + 1 < e_c && src[pos + 1] == ch {
                        count_byte_run(src, pos + 1, e_c, ch)
                    } else {
                        0
                    };
                    let total = 1 + extra;
                    if !res.push_skel(SkelEvent::UnmatchedCloseRun {
                        pos,
                        count: total as u32,
                        is_obj,
                        cur_node_idx: writer.cur_global_idx(),
                    }) {
                        return;
                    }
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
                            if !res.push_skel(SkelEvent::Colon { pos }) {
                                return;
                            }
                            outer.mode = OuterMode::LockedObj(PdaState::ObjAfterColon);
                            outer.run_children = 0;
                        }
                        OuterMode::UnknownAfterComma => {
                            if !res.push_skel(SkelEvent::Colon { pos }) {
                                return;
                            }
                            outer.mode = OuterMode::Unknown;
                        }
                        OuterMode::LockedObj(PdaState::ObjAfterKey) => {
                            outer.mode = OuterMode::LockedObj(PdaState::ObjAfterColon);
                        }
                        _ => emit_local_or_open_err!(pos, ParseErrorKind::UnexpectedByte),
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
                        OuterMode::Unknown
                        | OuterMode::UnknownAfterComma
                        | OuterMode::UnknownAfterCommaStr => {
                            if !res.push_skel(SkelEvent::Comma { pos }) {
                                return;
                            }
                            outer.mode = match outer.mode {
                                OuterMode::Unknown => OuterMode::UnknownAfterComma,
                                OuterMode::UnknownAfterCommaStr => {
                                    outer.run_children = 0;
                                    OuterMode::LockedArr(PdaState::ArrAfterComma)
                                }
                                _ => OuterMode::Unknown,
                            };
                        }
                        OuterMode::LockedObj(PdaState::ObjAfterVal) => {
                            outer.mode = OuterMode::LockedObj(PdaState::ObjAfterComma);
                        }
                        OuterMode::LockedArr(PdaState::ArrAfterVal) => {
                            outer.mode = OuterMode::LockedArr(PdaState::ArrAfterComma);
                        }
                        _ => emit_local_or_open_err!(pos, ParseErrorKind::UnexpectedByte),
                    }
                }
            }

            _ => {
                let needs_head_check = check_val_pos!(pos, false);
                let is_num_start = ch == b'-' || ch.wrapping_sub(b'0') < 10;
                let handoff_giant = next_all_scalar
                    || (at_wave_end && e_c < src.len() && is_scalar_byte_outside(src[e_c]));
                if is_num_start
                    && handoff_giant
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
                        res,
                    );
                    res.written_nodes = writer.written();
                    return;
                }

                macro_rules! fail_scalar {
                    ($sp:expr, $ep:expr, $k:expr) => {{
                        if needs_head_check {
                            let _ = res.push_skel(SkelEvent::ScalarErr {
                                start_pos: $sp,
                                err_pos: $ep,
                                kind: $k,
                            });
                            res.written_nodes = writer.written();
                            return;
                        }
                        emit_local_or_open_err!($ep, $k);
                    }};
                }

                let (tok_end, kind, flags) = match scan_unquoted_scalar_at(src, pos) {
                    Ok(v) => v,
                    Err(err) => fail_scalar!(pos, err.offset as usize, err.kind),
                };
                let tlen = tok_end - pos;
                if tlen > MAX_SCALAR_LEN {
                    fail_scalar!(pos, pos, ParseErrorKind::NodeLimitExceeded);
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
                    outer.on_val(pos, tok_end, res);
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
                    let _ = res.push_skel(SkelEvent::ScalarErr {
                        start_pos: tok_end,
                        err_pos: tok_end,
                        kind: ParseErrorKind::UnexpectedByte,
                    });
                    res.written_nodes = writer.written();
                    return;
                }
                if tok_end >= e_c {
                    break;
                }
                seek_if_crossed!(tok_end);

                let in_arr_local = !lstack.is_empty() && !lstack.top_is_obj();
                let in_arr_locked =
                    lstack.is_empty() && matches!(outer.mode, OuterMode::LockedArr(_));
                if is_num_start && (in_arr_local || in_arr_locked) {
                    loop {
                        let (_, sep_pos) = peek_tok!();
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
                            let (saved_b, saved_wb) = (b_idx, word_bits);
                            word_bits &= word_bits - 1;
                            let mut hop_ok = false;
                            let mut o_pos = 0usize;
                            if refill_word_bits!() {
                                let c_pos =
                                    s_c + (b_idx << 6) + (word_bits.trailing_zeros() as usize);
                                if c_pos < e_c && src[c_pos] == b',' {
                                    word_bits &= word_bits - 1;
                                    if refill_word_bits!() {
                                        o_pos = s_c
                                            + (b_idx << 6)
                                            + (word_bits.trailing_zeros() as usize);
                                        if o_pos < e_c && src[o_pos] == b'[' {
                                            word_bits &= word_bits - 1;
                                            hop_ok = true;
                                        }
                                    }
                                }
                            }
                            if !hop_ok {
                                (b_idx, word_bits) = (saved_b, saved_wb);
                                break;
                            }
                            let (_, bf) = lstack.pop();
                            if BUILD
                                && !writer.patch_local_close(
                                    bf.open_node_idx,
                                    bf.children,
                                    &mut res.local_counts,
                                )
                            {
                                res.oom = true;
                                return;
                            }
                            lstack.inc_top_children();
                            let ni = if BUILD {
                                writer.write(o_pos as u64, 1, NodeKind::Array, NodeRole::Value, 0)
                            } else {
                                0
                            };
                            if !lstack.push((o_pos - s_c) as u32, ni, false, false) {
                                res.oom = true;
                                return;
                            }
                            local_state = PdaState::ArrStart;
                        } else {
                            break;
                        }

                        let (_, n_pos) = peek_tok!();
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

    if !flush_open_state(s_c, &lstack, local_state, &mut outer, res) {
        return;
    }
    res.written_nodes = writer.written();
}
