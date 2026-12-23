//! Phase 2B serial `O(K)` 10-state RFC 8259 PDA, cross-chunk `max_depth` enforcement,
//! 4-invariant deterministic first-error resolution, and cross-chunk tape patching.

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

/// Commits one completed value (scalar or balanced container) into PDA `state`.
#[inline(always)]
fn commit_value(
    end_pos: usize,
    state: &mut PdaState,
    root_close: &mut u64,
    gstack: &mut [GlobalContainerFrame],
) -> Result<(), ParseErrorKind> {
    match *state {
        PdaState::RootStart => {
            *state = PdaState::RootAfterVal;
            *root_close = end_pos as u64;
        }
        PdaState::ObjAfterColon => {
            gstack.last_mut().unwrap().children += 1;
            *state = PdaState::ObjAfterVal;
        }
        PdaState::ArrStart | PdaState::ArrAfterComma => {
            gstack.last_mut().unwrap().children += 1;
            *state = PdaState::ArrAfterVal;
        }
        _ => return Err(err_kind_for_state(*state)),
    }
    Ok(())
}

/// Closes one global container frame and updates PDA state / `root_close`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn close_global_frame<const BUILD: bool>(
    pos: usize,
    is_obj: bool,
    cur_node_idx: u32,
    state: &mut PdaState,
    root_close: &mut u64,
    gstack: &mut Vec<GlobalContainerFrame>,
    tape: &mut [MaybeUninit<Node>],
    counts: &mut Vec<ChildCount>,
) -> Result<(), ParseErrorKind> {
    if !state.can_close(is_obj) {
        return Err(err_kind_for_state(*state));
    }
    let frame = gstack.pop().unwrap();
    if BUILD {
        // SAFETY: `frame.open_node_idx` was written by its opening chunk in Phase 2A.
        let node = unsafe { tape[frame.open_node_idx as usize].assume_init_mut() };
        if !patch_container_node(
            node,
            frame.open_node_idx,
            cur_node_idx,
            frame.children,
            counts,
        ) {
            return Err(ParseErrorKind::OutOfMemory);
        }
    }
    if gstack.is_empty() {
        *state = PdaState::RootAfterVal;
        *root_close = (pos + 1) as u64;
    } else if gstack.last().unwrap().kind == NodeKind::Object {
        *state = PdaState::ObjAfterVal;
    } else {
        *state = PdaState::ArrAfterVal;
    }
    Ok(())
}

/// Steps `gn` through `bytes` starting at `base_off`, reporting exact follow/number errors.
fn step_giant_num_slice(
    gn: &mut GiantNum,
    bytes: &[u8],
    base_off: usize,
    state: PdaState,
) -> Result<(), ParseError> {
    let (ns, prev_st, err_rel, fe) = num_dfa_run_slice(bytes, gn.dfa_state);
    gn.has_fe |= fe;
    if ns == NumDfaState::Err {
        let err_pos = base_off + err_rel;
        let kind = if prev_st.is_follow_err(bytes[err_rel]) {
            if state == PdaState::RootStart {
                ParseErrorKind::TrailingBytes
            } else {
                ParseErrorKind::UnexpectedByte
            }
        } else {
            ParseErrorKind::InvalidNumber
        };
        return Err(ParseError::new(err_pos, kind));
    }
    gn.dfa_state = ns;
    Ok(())
}

/// Finalizes a completed giant number ending at `end_pos` (matching `build` flags bit-for-bit).
fn finish_giant_num<const BUILD: bool>(
    src: &[u8],
    gn: GiantNum,
    end_pos: usize,
    state: &mut PdaState,
    root_close: &mut u64,
    gstack: &mut [GlobalContainerFrame],
    tape: &mut [MaybeUninit<Node>],
) -> Result<(), ParseError> {
    if !gn.dfa_state.is_accepting() {
        if end_pos == src.len() {
            return Err(ParseError::new(src.len(), ParseErrorKind::UnexpectedEof));
        }
        return Err(ParseError::new(end_pos, ParseErrorKind::InvalidNumber));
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
    commit_value(end_pos, state, root_close, gstack).map_err(|k| ParseError::new(gn.start_pos, k))
}

/// Advances an active giant multi-chunk number through chunk `plan`.
/// Returns `Ok(Some(gn))` if the number continues into the next chunk, or `Ok(None)` if it closed.
fn step_giant_num_chunk<const BUILD: bool>(
    src: &[u8],
    mut gn: GiantNum,
    plan: &ChunkPlan,
    state: &mut PdaState,
    root_close: &mut u64,
    gstack: &mut [GlobalContainerFrame],
    tape: &mut [MaybeUninit<Node>],
) -> Result<Option<GiantNum>, ParseError> {
    if plan.all_scalar {
        if plan.all_digits {
            let ns = match gn.dfa_state {
                NumDfaState::AfterMinus | NumDfaState::IntDigits => NumDfaState::IntDigits,
                NumDfaState::AfterZero => {
                    return Err(ParseError::new(plan.start, ParseErrorKind::InvalidNumber));
                }
                NumDfaState::AfterDot | NumDfaState::FracDigits => NumDfaState::FracDigits,
                NumDfaState::AfterExp | NumDfaState::AfterExpSign | NumDfaState::ExpDigits => {
                    NumDfaState::ExpDigits
                }
                NumDfaState::Err => NumDfaState::Err,
            };
            if ns == NumDfaState::Err {
                return Err(ParseError::new(plan.start, ParseErrorKind::InvalidNumber));
            }
            gn.dfa_state = ns;
        } else {
            step_giant_num_slice(&mut gn, &src[plan.start..plan.end], plan.start, *state)?;
        }
        return Ok(Some(gn));
    }

    let mut end_pos = plan.start;
    while end_pos < plan.end && is_scalar_byte_outside(src[end_pos]) {
        end_pos += 1;
    }
    if end_pos > plan.start {
        step_giant_num_slice(&mut gn, &src[plan.start..end_pos], plan.start, *state)?;
    }
    finish_giant_num::<BUILD>(src, gn, end_pos, state, root_close, gstack, tape)?;
    Ok(None)
}

/// Serial Phase 2B reconciliation across all chunk skeletons.
#[allow(clippy::too_many_arguments)]
pub(super) fn reconcile_phase2b<const BUILD: bool>(
    src: &[u8],
    plans: &[ChunkPlan],
    results: &[ChunkResult],
    max_depth: usize,
    cancel: &dyn CancelToken,
    tape: &mut [MaybeUninit<Node>],
    counts: &mut Vec<ChildCount>,
) -> Result<u64, ParseError> {
    if cancel.is_cancelled() {
        return Err(ParseError::new(0, ParseErrorKind::Cancelled));
    }
    let mut state = PdaState::RootStart;
    let mut gstack: Vec<GlobalContainerFrame> = Vec::new();
    if gstack.try_reserve(64).is_err() {
        return Err(ParseError::new(0, ParseErrorKind::OutOfMemory));
    }
    let mut root_close = 0u64;
    let mut pending_str_node: Option<(u32, u8)> = None;
    let mut giant_num: Option<GiantNum> = None;

    for (c, (plan, res)) in plans.iter().zip(results.iter()).enumerate() {
        if (c & 63) == 0 && cancel.is_cancelled() {
            return Err(ParseError::new(0, ParseErrorKind::Cancelled));
        }
        if res.oom {
            return Err(ParseError::new(plan.start, ParseErrorKind::OutOfMemory));
        }

        // 1. Continue an active giant multi-chunk number.
        if let Some(gn) = giant_num.take() {
            giant_num = step_giant_num_chunk::<BUILD>(
                src,
                gn,
                plan,
                &mut state,
                &mut root_close,
                &mut gstack,
                tape,
            )?;
            if giant_num.is_some() {
                continue;
            }
        }

        // 2. Straddling string interior error and flag accumulation.
        if plan.str_in {
            if let Some(err) = res.head_str_err {
                return Err(err);
            }
            if let Some((node_idx, ref mut acc_flags)) = pending_str_node {
                *acc_flags |= res.head_str_flags;
                if res.head_str_closed {
                    if BUILD {
                        // SAFETY: `node_idx` was written by the string's opening chunk.
                        let node = unsafe { tape[node_idx as usize].assume_init_mut() };
                        node.flags = node_flags_from_str_bits(*acc_flags);
                    }
                    pending_str_node = None;
                }
            }
        }

        let base_depth = gstack.len();
        let peaks = &res.depth_peaks;
        let fail_at = |pos: usize, kind: ParseErrorKind| -> ParseError {
            if let Err(depth_err) = check_depth_peaks_before(peaks, base_depth, max_depth, pos) {
                return depth_err;
            }
            ParseError::new(pos, kind)
        };

        // 3. Replay chunk `c`'s compact skeleton through the 10-state RFC 8259 PDA.
        for &ev in &res.skeleton {
            match ev {
                SkelEvent::Val { pos, end } => {
                    if let Err(k) = commit_value(end, &mut state, &mut root_close, &mut gstack) {
                        return Err(fail_at(pos, k));
                    }
                }

                SkelEvent::Str {
                    open_pos,
                    end,
                    node_idx,
                } => match state {
                    PdaState::ObjStart | PdaState::ObjAfterComma => {
                        if BUILD {
                            // SAFETY: `node_idx` was written by chunk `c`.
                            let node = unsafe { tape[node_idx as usize].assume_init_mut() };
                            node.role = NodeRole::Key as u8;
                        }
                        state = PdaState::ObjAfterKey;
                    }
                    _ => {
                        if let Err(k) = commit_value(end, &mut state, &mut root_close, &mut gstack)
                        {
                            return Err(fail_at(open_pos, k));
                        }
                    }
                },

                SkelEvent::Colon { pos } => match state {
                    PdaState::ObjAfterKey => state = PdaState::ObjAfterColon,
                    _ => return Err(fail_at(pos, err_kind_for_state(state))),
                },

                SkelEvent::Comma { pos } => match state {
                    PdaState::ObjAfterVal => state = PdaState::ObjAfterComma,
                    PdaState::ArrAfterVal => state = PdaState::ArrAfterComma,
                    _ => return Err(fail_at(pos, err_kind_for_state(state))),
                },

                SkelEvent::FoldedRun {
                    add_children,
                    end_state,
                } => {
                    if let Some(top) = gstack.last_mut() {
                        top.children += add_children;
                    }
                    state = end_state;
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
                    // Fast batched close when every popped frame matches `want_kind` and stays
                    // inside an outer container (zero per-frame state branching on `deep.json`).
                    if cnt >= 2
                        && state.can_close(is_obj)
                        && gstack.len() > cnt
                        && gstack[gstack.len() - cnt..]
                            .iter()
                            .all(|f| f.kind == want_kind)
                    {
                        let keep = gstack.len() - cnt;
                        if BUILD {
                            for frame in gstack[keep..].iter().rev() {
                                // SAFETY: `frame.open_node_idx` was written by its opening chunk.
                                let node =
                                    unsafe { tape[frame.open_node_idx as usize].assume_init_mut() };
                                if !patch_container_node(
                                    node,
                                    frame.open_node_idx,
                                    cur_node_idx,
                                    frame.children,
                                    counts,
                                ) {
                                    return Err(ParseError::new(pos, ParseErrorKind::OutOfMemory));
                                }
                            }
                        }
                        gstack.truncate(keep);
                        state = if gstack.last().unwrap().kind == NodeKind::Object {
                            PdaState::ObjAfterVal
                        } else {
                            PdaState::ArrAfterVal
                        };
                    } else {
                        for i in 0..cnt {
                            let p = pos + i;
                            if let Err(k) = close_global_frame::<BUILD>(
                                p,
                                is_obj,
                                cur_node_idx,
                                &mut state,
                                &mut root_close,
                                &mut gstack,
                                tape,
                                counts,
                            ) {
                                return Err(fail_at(p, k));
                            }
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
                        if !state.can_start_value() {
                            return Err(fail_at(pos, err_kind_for_state(state)));
                        }
                        if state != PdaState::RootStart {
                            gstack.last_mut().unwrap().children += 1;
                        }
                    }
                    if gstack.len() >= max_depth {
                        return Err(fail_at(pos, ParseErrorKind::DepthExceeded));
                    }
                    if gstack.try_reserve(1).is_err() {
                        return Err(ParseError::new(pos, ParseErrorKind::OutOfMemory));
                    }
                    gstack.push(GlobalContainerFrame {
                        kind: if is_obj {
                            NodeKind::Object
                        } else {
                            NodeKind::Array
                        },
                        open_node_idx: node_idx,
                        children: local_children,
                    });
                    state = if is_obj {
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
                        if !state.can_start_value() {
                            return Err(fail_at(pos, err_kind_for_state(state)));
                        }
                        if state != PdaState::RootStart {
                            gstack.last_mut().unwrap().children += 1;
                        }
                    }
                    if gstack.len() + cnt > max_depth {
                        let ok = max_depth.saturating_sub(gstack.len());
                        return Err(fail_at(pos + ok, ParseErrorKind::DepthExceeded));
                    }
                    if gstack.try_reserve(cnt).is_err() {
                        return Err(ParseError::new(pos, ParseErrorKind::OutOfMemory));
                    }
                    let last = cnt - 1;
                    for i in 0..last {
                        gstack.push(GlobalContainerFrame {
                            kind: NodeKind::Array,
                            open_node_idx: node_idx + i as u32,
                            children: 1,
                        });
                    }
                    gstack.push(GlobalContainerFrame {
                        kind: NodeKind::Array,
                        open_node_idx: node_idx + last as u32,
                        children: tail_children,
                    });
                    state = PdaState::ArrStart;
                }

                SkelEvent::SetState { state: s } => state = s,

                SkelEvent::StrErr {
                    open_pos,
                    err_pos,
                    kind,
                } => {
                    if !state.can_start_str() {
                        return Err(fail_at(open_pos, err_kind_for_state(state)));
                    }
                    return Err(fail_at(err_pos, kind));
                }

                SkelEvent::ScalarErr {
                    start_pos,
                    err_pos,
                    kind,
                } => {
                    if !state.can_start_value() {
                        return Err(fail_at(start_pos, err_kind_for_state(state)));
                    }
                    return Err(fail_at(err_pos, kind));
                }

                SkelEvent::StrUnclosed {
                    open_pos,
                    is_locked,
                } => {
                    if !is_locked && !state.can_start_str() {
                        return Err(fail_at(open_pos, err_kind_for_state(state)));
                    }
                    check_depth_peaks_before(peaks, base_depth, max_depth, open_pos)?;
                    for res2 in &results[c + 1..] {
                        if let Some(err) = res2.head_str_err {
                            return Err(err);
                        }
                    }
                    return Err(ParseError::new(src.len(), ParseErrorKind::UnexpectedEof));
                }

                SkelEvent::OpenContainerErr {
                    open_pos,
                    err_pos,
                    kind,
                } => {
                    if !state.can_start_value() {
                        return Err(fail_at(open_pos, err_kind_for_state(state)));
                    }
                    if gstack.len() >= max_depth {
                        return Err(fail_at(open_pos, ParseErrorKind::DepthExceeded));
                    }
                    return Err(fail_at(err_pos, kind));
                }

                SkelEvent::LocalErr { err_pos, kind } => return Err(fail_at(err_pos, kind)),

                SkelEvent::GiantNumStart {
                    start_pos,
                    node_idx,
                    dfa_state,
                    has_fe,
                    is_locked,
                } => {
                    if !is_locked && !state.can_start_value() {
                        return Err(fail_at(start_pos, err_kind_for_state(state)));
                    }
                    giant_num = Some(GiantNum {
                        start_pos,
                        node_idx,
                        dfa_state,
                        has_fe,
                    });
                }
            }
        }

        check_depth_peaks_before(peaks, base_depth, max_depth, usize::MAX)?;

        if BUILD && !res.local_counts.is_empty() {
            if counts.try_reserve(res.local_counts.len()).is_err() {
                return Err(ParseError::new(plan.start, ParseErrorKind::OutOfMemory));
            }
            counts.extend_from_slice(&res.local_counts);
        }
        if plan.str_out
            && let Some(pair) = res.tail_str_node
        {
            pending_str_node = Some(pair);
        }
    }

    if let Some(gn) = giant_num {
        finish_giant_num::<BUILD>(
            src,
            gn,
            src.len(),
            &mut state,
            &mut root_close,
            &mut gstack,
            tape,
        )?;
    }

    if state == PdaState::RootStart {
        return Err(ParseError::new(src.len(), ParseErrorKind::Empty));
    }
    if !gstack.is_empty() || state != PdaState::RootAfterVal {
        return Err(ParseError::new(src.len(), ParseErrorKind::UnexpectedEof));
    }
    Ok(root_close)
}
