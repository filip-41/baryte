//! Phase 2B serial `O(K)` 10-state RFC 8259 PDA, cross-chunk `max_depth` enforcement,
//! deterministic first-error resolution, and cross-chunk tape patching.

use alloc::vec::Vec;
use core::mem::MaybeUninit;

use crate::host::CancelToken;
use crate::model::parallel::{
    GlobalContainerFrame, check_depth_peaks_before, patch_container_node,
};
use crate::model::{
    ChildCount, MAX_SCALAR_LEN, Node, NodeKind, NodeRole, ParseError, ParseErrorKind, node_flags,
};

use super::boundary::{
    NumDfaState, is_scalar_byte_outside, node_flags_from_str_bits, num_dfa_run_slice,
};
use super::{ChunkPlan, ChunkResult, PdaState, SkelEvent};

struct GiantNum {
    start_pos: usize,
    node_idx: u32,
    dfa_state: NumDfaState,
    has_fe: bool,
}

#[inline(always)]
const fn err_kind_for_state(state: PdaState) -> ParseErrorKind {
    if matches!(state, PdaState::RootAfterVal) {
        ParseErrorKind::TrailingBytes
    } else {
        ParseErrorKind::UnexpectedByte
    }
}

fn step_giant_num_slice(
    gn: &mut GiantNum,
    bytes: &[u8],
    base_off: usize,
    state: PdaState,
) -> Result<(), ParseError> {
    let (ns, prev_st, err_rel, fe) = num_dfa_run_slice(bytes, gn.dfa_state);
    gn.has_fe |= fe;
    if ns == NumDfaState::Err {
        let kind = if prev_st.is_follow_err(bytes[err_rel]) {
            if state == PdaState::RootStart {
                ParseErrorKind::TrailingBytes
            } else {
                ParseErrorKind::UnexpectedByte
            }
        } else {
            ParseErrorKind::InvalidNumber
        };
        return Err(ParseError::new(base_off + err_rel, kind));
    }
    gn.dfa_state = ns;
    Ok(())
}

/// Incremental Phase 2B reconciliation state carried across waves for bounded-memory validation.
pub(super) struct Phase2bState {
    state: PdaState,
    gstack: Vec<GlobalContainerFrame>,
    root_close: u64,
    pending_str_node: Option<(u32, u8)>,
    pending_wave_str: Option<usize>,
    giant_num: Option<GiantNum>,
}

impl Phase2bState {
    pub(super) fn new() -> Result<Self, ParseError> {
        let mut gstack = Vec::new();
        gstack
            .try_reserve(64)
            .map_err(|_| ParseError::new(0, ParseErrorKind::OutOfMemory))?;
        Ok(Self {
            state: PdaState::RootStart,
            gstack,
            root_close: 0,
            pending_str_node: None,
            pending_wave_str: None,
            giant_num: None,
        })
    }

    #[inline(always)]
    pub(super) const fn has_giant_num(&self) -> bool {
        self.giant_num.is_some()
    }

    #[inline(always)]
    fn parent_after_val_state(&self) -> PdaState {
        if self.gstack.last().unwrap().kind == NodeKind::Object {
            PdaState::ObjAfterVal
        } else {
            PdaState::ArrAfterVal
        }
    }

    #[inline(always)]
    fn commit_value(&mut self, end_pos: usize) -> Result<(), ParseErrorKind> {
        match self.state {
            PdaState::RootStart => {
                self.state = PdaState::RootAfterVal;
                self.root_close = end_pos as u64;
            }
            PdaState::ObjAfterColon => {
                self.gstack.last_mut().unwrap().children += 1;
                self.state = PdaState::ObjAfterVal;
            }
            PdaState::ArrStart | PdaState::ArrAfterComma => {
                self.gstack.last_mut().unwrap().children += 1;
                self.state = PdaState::ArrAfterVal;
            }
            _ => return Err(err_kind_for_state(self.state)),
        }
        Ok(())
    }

    #[inline(always)]
    fn commit_string<const BUILD: bool>(
        &mut self,
        end_pos: usize,
        node_idx: Option<u32>,
        tape: &mut [MaybeUninit<Node>],
    ) -> Result<(), ParseErrorKind> {
        match self.state {
            PdaState::ObjStart | PdaState::ObjAfterComma => {
                if BUILD && let Some(idx) = node_idx {
                    // SAFETY: `idx` was written by chunk `c`.
                    let node = unsafe { tape[idx as usize].assume_init_mut() };
                    node.role = NodeRole::Key as u8;
                }
                self.state = PdaState::ObjAfterKey;
                Ok(())
            }
            _ => self.commit_value(end_pos),
        }
    }

    #[inline(always)]
    fn enter_open_from_depth_zero(&mut self) -> Result<(), ParseErrorKind> {
        if !self.state.can_start_value() {
            return Err(err_kind_for_state(self.state));
        }
        if self.state != PdaState::RootStart {
            self.gstack.last_mut().unwrap().children += 1;
        }
        Ok(())
    }

    #[inline(always)]
    fn patch_frame<const BUILD: bool>(
        frame: GlobalContainerFrame,
        cur_node_idx: u32,
        tape: &mut [MaybeUninit<Node>],
        counts: &mut Vec<ChildCount>,
    ) -> bool {
        if !BUILD {
            return true;
        }
        // SAFETY: `frame.open_node_idx` was written by its opening chunk in Phase 2A.
        let node = unsafe { tape[frame.open_node_idx as usize].assume_init_mut() };
        patch_container_node(
            node,
            frame.open_node_idx,
            cur_node_idx,
            frame.children,
            counts,
        )
    }

    #[inline(always)]
    fn close_global_frame<const BUILD: bool>(
        &mut self,
        pos: usize,
        is_obj: bool,
        cur_node_idx: u32,
        tape: &mut [MaybeUninit<Node>],
        counts: &mut Vec<ChildCount>,
    ) -> Result<(), ParseErrorKind> {
        if !self.state.can_close(is_obj) {
            return Err(err_kind_for_state(self.state));
        }
        let frame = self.gstack.pop().unwrap();
        if !Self::patch_frame::<BUILD>(frame, cur_node_idx, tape, counts) {
            return Err(ParseErrorKind::OutOfMemory);
        }
        if self.gstack.is_empty() {
            self.state = PdaState::RootAfterVal;
            self.root_close = (pos + 1) as u64;
        } else {
            self.state = self.parent_after_val_state();
        }
        Ok(())
    }

    fn finish_giant_num<const BUILD: bool>(
        &mut self,
        src: &[u8],
        gn: GiantNum,
        end_pos: usize,
        tape: &mut [MaybeUninit<Node>],
    ) -> Result<(), ParseError> {
        if !gn.dfa_state.is_accepting() {
            let kind = if end_pos == src.len() {
                ParseErrorKind::UnexpectedEof
            } else {
                ParseErrorKind::InvalidNumber
            };
            return Err(ParseError::new(end_pos, kind));
        }
        let tlen = end_pos - gn.start_pos;
        if tlen > MAX_SCALAR_LEN {
            return Err(ParseError::new(
                gn.start_pos,
                ParseErrorKind::NodeLimitExceeded,
            ));
        }
        if BUILD {
            let int_digits = tlen - usize::from(src[gn.start_pos] == b'-');
            // SAFETY: `gn.node_idx` was written by its opening chunk in Phase 2A.
            let node = unsafe { tape[gn.node_idx as usize].assume_init_mut() };
            node.n = tlen as u32;
            node.flags = if gn.has_fe {
                node_flags::HAS_FRAC_OR_EXP
            } else if int_digits <= 18 {
                node_flags::INT_FAST
            } else {
                0
            };
        }
        self.commit_value(end_pos)
            .map_err(|k| ParseError::new(gn.start_pos, k))
    }

    fn step_giant_num_chunk<const BUILD: bool>(
        &mut self,
        src: &[u8],
        mut gn: GiantNum,
        plan: &ChunkPlan,
        tape: &mut [MaybeUninit<Node>],
    ) -> Result<Option<GiantNum>, ParseError> {
        if plan.all_scalar {
            if plan.all_digits {
                gn.dfa_state = match gn.dfa_state {
                    NumDfaState::AfterMinus if plan.end > plan.start && src[plan.start] == b'0' => {
                        if plan.end - plan.start > 1 {
                            return Err(ParseError::new(
                                plan.start + 1,
                                ParseErrorKind::InvalidNumber,
                            ));
                        }
                        NumDfaState::AfterZero
                    }
                    NumDfaState::AfterMinus | NumDfaState::IntDigits => NumDfaState::IntDigits,
                    NumDfaState::AfterDot | NumDfaState::FracDigits => NumDfaState::FracDigits,
                    NumDfaState::AfterExp | NumDfaState::AfterExpSign | NumDfaState::ExpDigits => {
                        NumDfaState::ExpDigits
                    }
                    NumDfaState::AfterZero | NumDfaState::Err => {
                        return Err(ParseError::new(plan.start, ParseErrorKind::InvalidNumber));
                    }
                };
            } else {
                step_giant_num_slice(&mut gn, &src[plan.start..plan.end], plan.start, self.state)?;
            }
            return Ok(Some(gn));
        }
        let mut end_pos = plan.start;
        while end_pos < plan.end && is_scalar_byte_outside(src[end_pos]) {
            end_pos += 1;
        }
        if end_pos > plan.start {
            step_giant_num_slice(&mut gn, &src[plan.start..end_pos], plan.start, self.state)?;
        }
        self.finish_giant_num::<BUILD>(src, gn, end_pos, tape)?;
        Ok(None)
    }

    /// Reconciles one wave's chunk skeletons through the 10-state RFC 8259 PDA.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_wave<const BUILD: bool>(
        &mut self,
        src: &[u8],
        plans: &[ChunkPlan],
        results: &[ChunkResult],
        max_depth: usize,
        cancel: &dyn CancelToken,
        tape: &mut [MaybeUninit<Node>],
        counts: &mut Vec<ChildCount>,
    ) -> Result<(), ParseError> {
        for (c, (plan, res)) in plans.iter().zip(results.iter()).enumerate() {
            if (c & 63) == 0 && cancel.is_cancelled() {
                return Err(ParseError::new(0, ParseErrorKind::Cancelled));
            }
            if res.oom {
                return Err(ParseError::new(plan.start, ParseErrorKind::OutOfMemory));
            }
            if let Some(gn) = self.giant_num.take() {
                self.giant_num = self.step_giant_num_chunk::<BUILD>(src, gn, plan, tape)?;
                if self.giant_num.is_some() {
                    continue;
                }
            }

            if plan.str_in {
                if let Some(err) = res.head_str_err {
                    return Err(err);
                }
                if BUILD && let Some((node_idx, ref mut acc_flags)) = self.pending_str_node {
                    *acc_flags |= res.head_str_flags;
                    if res.head_str_close_pos != usize::MAX {
                        // SAFETY: `node_idx` was written by the string's opening chunk.
                        let node = unsafe { tape[node_idx as usize].assume_init_mut() };
                        node.flags = node_flags_from_str_bits(*acc_flags);
                        self.pending_str_node = None;
                    }
                } else if !BUILD
                    && res.head_str_close_pos != usize::MAX
                    && let Some(open_pos) = self.pending_wave_str.take()
                {
                    if res.head_str_close_pos - (open_pos + 1) > MAX_SCALAR_LEN {
                        return Err(ParseError::new(
                            open_pos + 1,
                            ParseErrorKind::NodeLimitExceeded,
                        ));
                    }
                    self.commit_string::<false>(res.head_str_close_pos + 1, None, tape)
                        .map_err(|k| ParseError::new(open_pos, k))?;
                }
            }

            let base_depth = self.gstack.len();
            let peaks = res.depth_peaks.as_slice();
            let fail_at = |pos: usize, kind: ParseErrorKind| -> ParseError {
                check_depth_peaks_before(peaks, base_depth, max_depth, pos)
                    .err()
                    .unwrap_or_else(|| ParseError::new(pos, kind))
            };

            for &ev in res.skeleton.as_slice() {
                match ev {
                    SkelEvent::Val { pos, end } => {
                        self.commit_value(end).map_err(|k| fail_at(pos, k))?;
                    }
                    SkelEvent::Str {
                        open_pos,
                        end,
                        node_idx,
                    } => {
                        self.commit_string::<BUILD>(end, Some(node_idx), tape)
                            .map_err(|k| fail_at(open_pos, k))?;
                    }
                    SkelEvent::Colon { pos } => match self.state {
                        PdaState::ObjAfterKey => self.state = PdaState::ObjAfterColon,
                        _ => return Err(fail_at(pos, err_kind_for_state(self.state))),
                    },
                    SkelEvent::Comma { pos } => match self.state {
                        PdaState::ObjAfterVal => self.state = PdaState::ObjAfterComma,
                        PdaState::ArrAfterVal => self.state = PdaState::ArrAfterComma,
                        _ => return Err(fail_at(pos, err_kind_for_state(self.state))),
                    },
                    SkelEvent::FoldedRun {
                        add_children,
                        end_state,
                    } => {
                        if let Some(top) = self.gstack.last_mut() {
                            top.children += add_children;
                        }
                        self.state = end_state;
                    }
                    SkelEvent::UnmatchedCloseRun {
                        pos,
                        count,
                        is_obj,
                        cur_node_idx,
                    } => {
                        let want_kind = if is_obj {
                            NodeKind::Object
                        } else {
                            NodeKind::Array
                        };
                        let cnt = count as usize;
                        if cnt >= 2
                            && self.state.can_close(is_obj)
                            && self.gstack.len() > cnt
                            && self.gstack[self.gstack.len() - cnt..]
                                .iter()
                                .all(|f| f.kind == want_kind)
                        {
                            let keep = self.gstack.len() - cnt;
                            for &frame in self.gstack[keep..].iter().rev() {
                                if !Self::patch_frame::<BUILD>(frame, cur_node_idx, tape, counts) {
                                    return Err(ParseError::new(pos, ParseErrorKind::OutOfMemory));
                                }
                            }
                            self.gstack.truncate(keep);
                            self.state = self.parent_after_val_state();
                        } else {
                            for i in 0..cnt {
                                let p = pos + i;
                                self.close_global_frame::<BUILD>(
                                    p,
                                    is_obj,
                                    cur_node_idx,
                                    tape,
                                    counts,
                                )
                                .map_err(|k| fail_at(p, k))?;
                            }
                        }
                    }
                    SkelEvent::UnmatchedOpen {
                        pos,
                        is_obj,
                        node_idx,
                        local_children,
                        from_depth_zero,
                    } => {
                        if from_depth_zero {
                            self.enter_open_from_depth_zero()
                                .map_err(|k| fail_at(pos, k))?;
                        }
                        if self.gstack.len() >= max_depth {
                            return Err(fail_at(pos, ParseErrorKind::DepthExceeded));
                        }
                        self.gstack
                            .try_reserve(1)
                            .map_err(|_| ParseError::new(pos, ParseErrorKind::OutOfMemory))?;
                        self.gstack.push(GlobalContainerFrame {
                            kind: if is_obj {
                                NodeKind::Object
                            } else {
                                NodeKind::Array
                            },
                            open_node_idx: node_idx,
                            children: local_children,
                        });
                        self.state = if is_obj {
                            PdaState::ObjStart
                        } else {
                            PdaState::ArrStart
                        };
                    }
                    SkelEvent::UnmatchedOpenRun {
                        pos,
                        count,
                        node_idx,
                        tail_children,
                        from_depth_zero,
                    } => {
                        let cnt = count as usize;
                        if from_depth_zero {
                            self.enter_open_from_depth_zero()
                                .map_err(|k| fail_at(pos, k))?;
                        }
                        if self.gstack.len() + cnt > max_depth {
                            let ok = max_depth.saturating_sub(self.gstack.len());
                            return Err(fail_at(pos + ok, ParseErrorKind::DepthExceeded));
                        }
                        self.gstack
                            .try_reserve(cnt)
                            .map_err(|_| ParseError::new(pos, ParseErrorKind::OutOfMemory))?;
                        for i in 0..cnt {
                            self.gstack.push(GlobalContainerFrame {
                                kind: NodeKind::Array,
                                open_node_idx: node_idx + i as u32,
                                children: if i + 1 == cnt { tail_children } else { 1 },
                            });
                        }
                        self.state = PdaState::ArrStart;
                    }
                    SkelEvent::SetState { state: s } => self.state = s,
                    SkelEvent::StrErr {
                        open_pos,
                        err_pos,
                        kind,
                    } => {
                        return Err(if !self.state.can_start_str() {
                            fail_at(open_pos, err_kind_for_state(self.state))
                        } else {
                            fail_at(err_pos, kind)
                        });
                    }
                    SkelEvent::ScalarErr {
                        start_pos,
                        err_pos,
                        kind,
                    } => {
                        return Err(if !self.state.can_start_value() {
                            fail_at(start_pos, err_kind_for_state(self.state))
                        } else {
                            fail_at(err_pos, kind)
                        });
                    }
                    SkelEvent::StrUnclosed {
                        open_pos,
                        is_locked,
                    } => {
                        if !is_locked && !self.state.can_start_str() {
                            return Err(fail_at(open_pos, err_kind_for_state(self.state)));
                        }
                        self.pending_wave_str = Some(open_pos);
                        break;
                    }
                    SkelEvent::OpenContainerErr {
                        open_pos,
                        err_pos,
                        kind,
                    } => {
                        return Err(if !self.state.can_start_value() {
                            fail_at(open_pos, err_kind_for_state(self.state))
                        } else if self.gstack.len() >= max_depth {
                            fail_at(open_pos, ParseErrorKind::DepthExceeded)
                        } else {
                            fail_at(err_pos, kind)
                        });
                    }
                    SkelEvent::LocalErr { err_pos, kind } => return Err(fail_at(err_pos, kind)),
                    SkelEvent::GiantNumStart {
                        start_pos,
                        node_idx,
                        dfa_state,
                        has_fe,
                        is_locked,
                    } => {
                        if !is_locked && !self.state.can_start_value() {
                            return Err(fail_at(start_pos, err_kind_for_state(self.state)));
                        }
                        self.giant_num = Some(GiantNum {
                            start_pos,
                            node_idx,
                            dfa_state,
                            has_fe,
                        });
                    }
                }
            }

            check_depth_peaks_before(peaks, base_depth, max_depth, usize::MAX)?;
            if BUILD {
                if !res.local_counts.is_empty() {
                    counts
                        .try_reserve(res.local_counts.len())
                        .map_err(|_| ParseError::new(plan.start, ParseErrorKind::OutOfMemory))?;
                    counts.extend_from_slice(&res.local_counts);
                }
                if plan.str_out
                    && let Some(pair) = res.tail_str_node
                {
                    self.pending_str_node = Some(pair);
                }
            }
        }
        Ok(())
    }

    /// Finalizes EOF validation after all waves have been reconciled.
    pub(super) fn finish<const BUILD: bool>(
        mut self,
        src: &[u8],
        tape: &mut [MaybeUninit<Node>],
    ) -> Result<u64, ParseError> {
        if self.pending_wave_str.is_some() {
            return Err(ParseError::new(src.len(), ParseErrorKind::UnexpectedEof));
        }
        if let Some(gn) = self.giant_num.take() {
            self.finish_giant_num::<BUILD>(src, gn, src.len(), tape)?;
        }
        if self.state == PdaState::RootStart {
            return Err(ParseError::new(src.len(), ParseErrorKind::Empty));
        }
        if !self.gstack.is_empty() || self.state != PdaState::RootAfterVal {
            return Err(ParseError::new(src.len(), ParseErrorKind::UnexpectedEof));
        }
        Ok(self.root_close)
    }
}
